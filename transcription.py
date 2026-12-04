"""Local speech-to-text transcription using OpenAI Whisper (no external audio upload)."""

from __future__ import annotations

import wave
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

from config import DEFAULT_WHISPER_MODEL
from video_processor import format_timestamp


class TranscriptionError(RuntimeError):
    """Raised when local speech transcription fails."""


@dataclass
class TranscriptSegment:
    """Single timestamped speech segment."""

    start_seconds: float
    end_seconds: float
    start_formatted: str
    end_formatted: str
    text: str


@dataclass
class TranscriptionResult:
    """Complete speech transcription output and derived linguistic metrics."""

    available: bool
    language: str = "unknown"
    model_name: str = DEFAULT_WHISPER_MODEL
    full_text: str = ""
    timestamped_text: str = ""
    segments: List[TranscriptSegment] = field(default_factory=list)
    word_count: int = 0
    words_per_minute: float = 0.0
    question_utterance_count: int = 0
    note: str = ""


@lru_cache(maxsize=2)
def _load_whisper_model(model_name: str):
    """Load and cache Whisper model locally."""
    import whisper

    return whisper.load_model(model_name)


def _load_wav_as_float32(wav_path: Path) -> np.ndarray:
    """Load 16 kHz mono PCM WAV directly into float32 array for Whisper (no PATH ffmpeg needed)."""
    with wave.open(str(wav_path), "rb") as wf:
        channels = wf.getnchannels()
        sample_width = wf.getsampwidth()
        framerate = wf.getframerate()
        n_frames = wf.getnframes()
        raw = wf.readframes(n_frames)

    if sample_width != 2:
        raise TranscriptionError(f"Expected 16-bit PCM WAV, got {sample_width * 8}-bit.")
    if framerate != 16000:
        raise TranscriptionError(f"Expected 16000 Hz WAV for Whisper, got {framerate} Hz.")

    audio = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if channels > 1:
        audio = audio.reshape(-1, channels).mean(axis=1)
    return audio


def build_balanced_windows(duration_seconds: float) -> List[Tuple[str, float, float]]:
    """Select 5 non-overlapping lesson windows (Intro, Early-Mid, Middle, Late-Mid, Conclusion)."""
    if duration_seconds <= 360.0:
        return [("Full Lesson", 0.0, duration_seconds)]

    intro_end = min(120.0, duration_seconds * 0.15)
    outro_start = max(intro_end + 10.0, duration_seconds - 120.0)

    mid_windows: List[Tuple[str, float, float]] = []
    for label, center_frac in (("Early-Mid", 0.28), ("Middle", 0.50), ("Late-Mid", 0.72)):
        half = 30.0
        start = max(intro_end, duration_seconds * center_frac - half)
        end = min(outro_start, start + 60.0)
        if end - start >= 15.0:
            if mid_windows and start < mid_windows[-1][2]:
                start = mid_windows[-1][2]
            if end - start >= 15.0:
                mid_windows.append((label, round(start, 2), round(end, 2)))

    windows: List[Tuple[str, float, float]] = [("Introduction", 0.0, round(intro_end, 2))]
    windows.extend(mid_windows)
    windows.append(("Conclusion", round(outro_start, 2), round(duration_seconds, 2)))
    return windows


def transcribe_audio(
    wav_path: Optional[Path],
    duration_seconds: float,
    model_name: str = DEFAULT_WHISPER_MODEL,
    language: Optional[str] = None,
    sampling_mode: str = "balanced",
) -> TranscriptionResult:
    """Transcribe local WAV audio with Whisper using full or balanced multi-window sampling."""
    if wav_path is None or not wav_path.exists():
        return TranscriptionResult(
            available=False,
            model_name=model_name,
            note="Transcription unavailable because the recording has no audio stream.",
        )

    try:
        audio_array = _load_wav_as_float32(wav_path)
        if audio_array.size == 0 or float(np.max(np.abs(audio_array))) < 1e-5:
            return TranscriptionResult(
                available=False,
                model_name=model_name,
                note="Audio track is silent; no intelligible speech detected for transcription.",
            )

        actual_duration = audio_array.size / 16000.0
        windows = (
            [("Full Lesson", 0.0, actual_duration)]
            if sampling_mode == "full" or actual_duration <= 360.0
            else build_balanced_windows(actual_duration)
        )

        model = _load_whisper_model(model_name)
        options = {"fp16": False, "task": "transcribe"}
        if language:
            options["language"] = language

        segments: List[TranscriptSegment] = []
        lines: List[str] = []
        full_chunks: List[str] = []
        detected_lang = "unknown"
        transcribed_seconds = 0.0

        for label, win_start, win_end in windows:
            s_idx = max(0, int(round(win_start * 16000)))
            e_idx = min(audio_array.size, int(round(win_end * 16000)))
            chunk = audio_array[s_idx:e_idx]
            if chunk.size < 1600:
                continue

            transcribed_seconds += chunk.size / 16000.0
            raw_result = model.transcribe(chunk, **options)
            if detected_lang == "unknown" and raw_result.get("language"):
                detected_lang = str(raw_result["language"])

            if len(windows) > 1:
                lines.append(
                    f"--- {label.upper()} [{format_timestamp(win_start)} - {format_timestamp(win_end)}] ---"
                )

            raw_segments = raw_result.get("segments") or []
            for seg in raw_segments:
                text = str(seg.get("text", "")).strip()
                if not text:
                    continue
                start_s = win_start + float(seg.get("start", 0.0))
                end_s = win_start + float(seg.get("end", 0.0))
                start_fmt = format_timestamp(start_s)
                end_fmt = format_timestamp(end_s)
                segments.append(
                    TranscriptSegment(
                        start_seconds=round(start_s, 2),
                        end_seconds=round(end_s, 2),
                        start_formatted=start_fmt,
                        end_formatted=end_fmt,
                        text=text,
                    )
                )
                lines.append(f"[{start_fmt} - {end_fmt}] {text}")
                full_chunks.append(text)

            chunk_text = str(raw_result.get("text", "")).strip()
            if not raw_segments and chunk_text:
                full_chunks.append(chunk_text)
                lines.append(
                    f"[{format_timestamp(win_start)} - {format_timestamp(win_end)}] {chunk_text}"
                )

    except Exception as exc:
        raise TranscriptionError(f"Local Whisper transcription failed: {exc}") from exc

    full_text = " ".join(full_chunks).strip()
    words = full_text.split()
    word_count = len(words)
    minutes = max(transcribed_seconds / 60.0, 1e-3)
    wpm = round(word_count / minutes, 1) if word_count > 0 else 0.0
    question_count = sum(1 for s in segments if "?" in s.text)

    if not segments and not full_text:
        return TranscriptionResult(
            available=False,
            language=detected_lang,
            model_name=model_name,
            note="Whisper completed but detected no spoken words in the sampled recording.",
        )

    coverage_desc = (
        "full recording"
        if len(windows) == 1
        else f"{transcribed_seconds / 60.0:.1f} min across {len(windows)} balanced windows (Intro, Early-Mid, Middle, Late-Mid, Conclusion)"
    )
    return TranscriptionResult(
        available=True,
        language=detected_lang,
        model_name=model_name,
        full_text=full_text,
        timestamped_text="\n".join(lines),
        segments=segments,
        word_count=word_count,
        words_per_minute=wpm,
        question_utterance_count=question_count,
        note=f"Transcribed {coverage_desc} locally with Whisper ({model_name}), language={detected_lang}.",
    )


def format_transcript_for_llm(
    transcript: TranscriptionResult,
    max_chars: int = 24000,
) -> str:
    """Return full transcript or balanced Intro + Middle + Conclusion excerpt if very long."""
    if not transcript.available:
        return f"[TRANSCRIPT UNAVAILABLE: {transcript.note}]"

    text = transcript.timestamped_text
    if len(text) <= max_chars:
        return text

    lines = text.splitlines()
    n = len(lines)
    if n <= 30:
        return text[:max_chars]

    intro_end = max(10, int(n * 0.2))
    outro_start = min(n - 10, int(n * 0.8))
    intro_lines = lines[:intro_end]
    outro_lines = lines[outro_start:]

    mid_lines = lines[intro_end:outro_start]
    step = max(2, len(mid_lines) // 80)
    sampled_mid = mid_lines[::step]

    combined = (
        ["--- LESSON OPENING (FULL) ---"]
        + intro_lines
        + ["--- LESSON MIDDLE (EVENLY SAMPLED EXCERPTS) ---"]
        + sampled_mid
        + ["--- LESSON CONCLUSION (FULL) ---"]
        + outro_lines
    )
    return "\n".join(combined)[:max_chars]
