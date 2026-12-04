"""Multimodal & LLM classroom assessment engine (real AI APIs only, no mocks)."""

from __future__ import annotations

import base64
import io
import json
import re
import time
from pathlib import Path
from typing import List, Optional, Tuple

from audio_processor import AudioAnalysisResult
from config import (
    SUPPORTED_PROVIDERS,
    get_approved_providers,
    get_provider_api_key,
)
from prompts import SYSTEM_PROMPT, build_assessment_prompt
from scoring import FinalAssessmentReport, LLMAssessmentOutput, compute_weighted_report
from transcription import TranscriptionResult
from video_processor import VideoAnalysisResult


class ConfigurationRequiredError(RuntimeError):
    """Raised when an AI provider is unapproved, missing an API key, or not configured."""


class AssessmentEngineError(RuntimeError):
    """Raised when the AI provider call or structured JSON parsing fails."""


def _extract_json_object(raw_text: str) -> dict:
    """Parse JSON from model output, tolerating accidental markdown code fences."""
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)

    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if not match:
            raise AssessmentEngineError(
                "AI model response did not contain a valid JSON object."
            )
        try:
            return json.loads(match.group(0))
        except json.JSONDecodeError as exc:
            raise AssessmentEngineError(f"Failed to parse AI JSON output: {exc}") from exc


def validate_provider_authorization(
    provider_id: str,
    api_key_override: Optional[str] = None,
    user_confirmed_permission: bool = False,
) -> str:
    """Verify provider exists, is permitted by organiser rules, and has credentials configured."""
    if provider_id not in SUPPORTED_PROVIDERS:
        raise ConfigurationRequiredError(f"Unsupported AI provider '{provider_id}'.")

    spec = SUPPORTED_PROVIDERS[provider_id]
    approved_env = get_approved_providers()

    if spec.is_external:
        is_approved = (provider_id in approved_env) or user_confirmed_permission
        if not is_approved:
            raise ConfigurationRequiredError(
                f"External AI provider '{spec.label}' is not marked as permitted. "
                f"Confirm challenge organiser permission in the sidebar or set "
                f"APPROVED_AI_PROVIDERS={provider_id} in .env before sending recordings."
            )

    credential = get_provider_api_key(provider_id, api_key_override)
    if spec.is_external and not credential:
        raise ConfigurationRequiredError(
            f"Missing API key for '{spec.label}'. Set {spec.env_var} in .env or enter it in the sidebar."
        )

    return credential


def _collect_frame_bytes(
    frame_paths: List[Path],
    frame_bytes_list: Optional[List[bytes]] = None,
) -> List[bytes]:
    """Return JPEG frame bytes from memory cache or disk paths."""
    if frame_bytes_list:
        return [b for b in frame_bytes_list if b]
    return [p.read_bytes() for p in frame_paths if p.exists()]


def _is_transient_api_error(exc: Exception) -> bool:
    msg = str(exc).upper()
    return any(tok in msg for tok in ("503", "UNAVAILABLE", "429", "RESOURCE_EXHAUSTED", "TIMED OUT", "TIMEOUT"))


def _call_gemini(
    prompt: str,
    frame_bytes: List[bytes],
    api_key: str,
    model_name: str,
    audio_mp3_bytes: Optional[bytes] = None,
) -> Tuple[str, str]:
    from google import genai
    from google.genai import types
    from PIL import Image

    client = genai.Client(api_key=api_key)
    contents: list = [prompt]
    if audio_mp3_bytes:
        contents.append(
            types.Part.from_bytes(
                data=audio_mp3_bytes,
                mime_type="audio/mp3",
            )
        )
    for b in frame_bytes:
        contents.append(Image.open(io.BytesIO(b)))

    candidate_models = [model_name]
    if model_name != "gemini-3-flash-preview":
        candidate_models.append("gemini-3-flash-preview")

    last_exc: Optional[Exception] = None
    for candidate in candidate_models:
        attempts = 3 if candidate == model_name else 2
        for attempt in range(attempts):
            try:
                response = client.models.generate_content(
                    model=candidate,
                    contents=contents,
                    config=types.GenerateContentConfig(
                        system_instruction=SYSTEM_PROMPT,
                        temperature=0.2,
                        response_mime_type="application/json",
                    ),
                )
                if not response.text:
                    raise AssessmentEngineError(f"Gemini ({candidate}) returned an empty response.")
                return response.text, candidate
            except Exception as exc:
                last_exc = exc
                if _is_transient_api_error(exc):
                    if attempt < attempts - 1:
                        time.sleep(2.0 * (attempt + 1))
                        continue
                    # Exhausted retries on this candidate; move to fallback candidate
                    break
                raise

    raise last_exc if last_exc is not None else AssessmentEngineError("Gemini evaluation failed.")


def _call_openai(
    prompt: str,
    frame_bytes: List[bytes],
    api_key: str,
    model_name: str,
) -> str:
    from openai import OpenAI

    client = OpenAI(api_key=api_key)
    user_content: list = [{"type": "text", "text": prompt}]
    for img_bytes in frame_bytes:
        b64 = base64.b64encode(img_bytes).decode("ascii")
        user_content.append(
            {
                "type": "image_url",
                "image_url": {"url": f"data:image/jpeg;base64,{b64}", "detail": "low"},
            }
        )

    completion = client.chat.completions.create(
        model=model_name,
        temperature=0.2,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
        ],
    )
    content = completion.choices[0].message.content
    if not content:
        raise AssessmentEngineError("OpenAI returned an empty response.")
    return content


def _call_anthropic(
    prompt: str,
    frame_bytes: List[bytes],
    api_key: str,
    model_name: str,
) -> str:
    import anthropic

    client = anthropic.Anthropic(api_key=api_key)
    user_content: list = []
    for img_bytes in frame_bytes:
        user_content.append(
            {
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": "image/jpeg",
                    "data": base64.b64encode(img_bytes).decode("ascii"),
                },
            }
        )
    user_content.append({"type": "text", "text": prompt})

    message = client.messages.create(
        model=model_name,
        max_tokens=3000,
        temperature=0.2,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": user_content}],
    )
    text_blocks = [b.text for b in message.content if getattr(b, "type", "") == "text"]
    raw_text = "\n".join(text_blocks).strip()
    if not raw_text:
        raise AssessmentEngineError("Anthropic returned an empty response.")
    return raw_text


def _call_ollama(
    prompt: str,
    frame_bytes: List[bytes],
    host: str,
    model_name: str,
) -> str:
    import ollama

    client = ollama.Client(host=host)
    response = client.chat(
        model=model_name,
        format="json",
        options={"temperature": 0.2},
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt, "images": frame_bytes},
        ],
    )
    content = response.get("message", {}).get("content", "")
    if not content:
        raise AssessmentEngineError("Local Ollama returned an empty response.")
    return content


def run_classroom_assessment(
    video_result: VideoAnalysisResult,
    audio_result: AudioAnalysisResult,
    transcript: TranscriptionResult,
    provider_id: str,
    model_name: Optional[str] = None,
    api_key_override: Optional[str] = None,
    user_confirmed_permission: bool = False,
    audio_mp3_path: Optional[Path] = None,
    frame_bytes_list: Optional[List[bytes]] = None,
    audio_mp3_bytes: Optional[bytes] = None,
) -> FinalAssessmentReport:
    """Run real multimodal AI assessment and compute deterministic weighted rubric scores."""
    credential = validate_provider_authorization(
        provider_id=provider_id,
        api_key_override=api_key_override,
        user_confirmed_permission=user_confirmed_permission,
    )

    spec = SUPPORTED_PROVIDERS[provider_id]
    chosen_model = (model_name or spec.default_model).strip()
    prompt = build_assessment_prompt(video_result, audio_result, transcript)
    frame_paths = [
        f.image_path
        for f in video_result.representative_frames
        if f.image_path is not None and f.image_path.exists()
    ]
    resolved_frame_bytes = _collect_frame_bytes(frame_paths, frame_bytes_list)
    resolved_mp3_bytes = (
        audio_mp3_bytes
        if audio_mp3_bytes
        else (audio_mp3_path.read_bytes() if audio_mp3_path and audio_mp3_path.exists() else None)
    )
    actual_model_used = chosen_model

    try:
        if provider_id == "gemini":
            raw_json, actual_model_used = _call_gemini(
                prompt,
                resolved_frame_bytes,
                credential,
                chosen_model,
                audio_mp3_bytes=resolved_mp3_bytes,
            )
        elif provider_id == "openai":
            raw_json = _call_openai(prompt, resolved_frame_bytes, credential, chosen_model)
        elif provider_id == "anthropic":
            raw_json = _call_anthropic(prompt, resolved_frame_bytes, credential, chosen_model)
        elif provider_id == "ollama":
            raw_json = _call_ollama(prompt, resolved_frame_bytes, credential, chosen_model)
        else:
            raise ConfigurationRequiredError(f"Unsupported provider '{provider_id}'.")
    except (ConfigurationRequiredError, AssessmentEngineError):
        raise
    except Exception as exc:
        raise AssessmentEngineError(
            f"AI evaluation with {spec.label} ({chosen_model}) failed: {exc}"
        ) from exc

    parsed_dict = _extract_json_object(raw_json)
    try:
        llm_output = LLMAssessmentOutput.model_validate(parsed_dict)
    except Exception as exc:
        raise AssessmentEngineError(
            f"AI response did not match the required assessment schema: {exc}"
        ) from exc

    return compute_weighted_report(
        llm_output=llm_output,
        provider_used=spec.label,
        model_used=actual_model_used,
        has_audio=audio_result.has_audio,
        video_result=video_result,
        audio_result=audio_result,
    )
