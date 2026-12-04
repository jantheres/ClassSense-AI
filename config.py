"""Configuration, rubric definitions, and provider settings for ClassSense AI."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")


def reload_env() -> None:
    """Reload variables from .env (used by Streamlit UI on page reruns)."""
    env_path = BASE_DIR / ".env"
    if env_path.exists():
        load_dotenv(env_path, override=True)

APP_NAME = "ClassSense AI"
APP_SUBTITLE = "Online Classroom Quality Evaluator"

SUPPORTED_VIDEO_EXTENSIONS: Tuple[str, ...] = (".mp4", ".mov", ".avi", ".mkv")
MAX_UPLOAD_MB: int = int(os.getenv("CLASSSENSE_MAX_UPLOAD_MB", "500"))

# Sampling settings across the full lesson (intro, middle, conclusion)
DEFAULT_MAX_ANALYSIS_FRAMES: int = int(os.getenv("CLASSSENSE_MAX_FRAMES", "12"))
DEFAULT_VISIBILITY_SAMPLE_COUNT: int = int(os.getenv("CLASSSENSE_VISIBILITY_SAMPLES", "18"))
DEFAULT_WHISPER_MODEL: str = os.getenv("CLASSSENSE_WHISPER_MODEL", "tiny")

# Temp storage root (cleaned automatically after every run)
TEMP_WORK_DIR: Path = Path(os.getenv("CLASSSENSE_TEMP_DIR", str(BASE_DIR / ".tmp_processing")))


@dataclass(frozen=True)
class RubricCriterion:
    """Single weighted evaluation dimension in the ClassSense rubric."""

    key: str
    name: str
    weight: float
    category: str
    description: str


RUBRIC_CRITERIA: List[RubricCriterion] = [
    RubricCriterion(
        key="topic_explanation",
        name="Topic explanation and teaching effectiveness",
        weight=0.18,
        category="Pedagogy",
        description=(
            "Clarity of concept explanation, structured pacing, age-appropriate examples, "
            "visual/activity aids, and checks for student understanding."
        ),
    ),
    RubricCriterion(
        key="student_interaction",
        name="Student interaction and question asking",
        weight=0.16,
        category="Engagement",
        description=(
            "Frequency and quality of questions asked to students, encouraging participation, "
            "allowing wait-time for answers, and two-way dialogue."
        ),
    ),
    RubricCriterion(
        key="individual_attention",
        name="Individual attention to students",
        weight=0.14,
        category="Engagement",
        description=(
            "Addressing students by name, calling on individuals, checking each child's progress, "
            "and welcoming new joiners."
        ),
    ),
    RubricCriterion(
        key="communication_clarity",
        name="Communication clarity",
        weight=0.12,
        category="Delivery",
        description=(
            "Audibility, articulation, intelligible pacing, minimal audio/echo interference, "
            "and clear verbal instructions for children."
        ),
    ),
    RubricCriterion(
        key="rapport_building",
        name="Rapport building with students",
        weight=0.10,
        category="Engagement",
        description=(
            "Warmth, friendliness, building comfort before jumping into content, "
            "acknowledging student responses positively, and inclusive tone."
        ),
    ),
    RubricCriterion(
        key="teacher_energy",
        name="Teacher energy and pleasant communication",
        weight=0.10,
        category="Delivery",
        description=(
            "Enthusiasm, vocal expressiveness, smiling/encouraging demeanor, and keeping "
            "children engaged rather than monotonous delivery."
        ),
    ),
    RubricCriterion(
        key="intro_conclusion",
        name="Introduction and conclusion quality",
        weight=0.08,
        category="Structure",
        description=(
            "Clear opening/agenda or warm-up (including welcoming new students) and "
            "structured closing summary/wrap-up at the end."
        ),
    ),
    RubricCriterion(
        key="teacher_visibility",
        name="Teacher visibility and camera positioning",
        weight=0.05,
        category="Presentation",
        description=(
            "Teacher face clearly visible on camera, appropriate framing and lighting, "
            "and avoiding extended unexplained camera-off intervals while teaching."
        ),
    ),
    RubricCriterion(
        key="homework_followup",
        name="Homework and follow-up activities",
        weight=0.04,
        category="Structure",
        description=(
            "Assigning clear practice, homework, or next-step reinforcement activities; "
            "missing homework should only slightly affect the overall score."
        ),
    ),
    RubricCriterion(
        key="background_visuals",
        name="Background and visual presentation",
        weight=0.03,
        category="Presentation",
        description=(
            "Tidy/branded backdrop (e.g., 8x8 background), readable screen share, and "
            "absence of distracting visual clutter or severe clarity issues."
        ),
    ),
]

RUBRIC_BY_KEY: Dict[str, RubricCriterion] = {c.key: c for c in RUBRIC_CRITERIA}

# Sanity check at import time that weights sum to 1.0
if abs(sum(c.weight for c in RUBRIC_CRITERIA) - 1.0) > 1e-6:
    raise RuntimeError("Rubric criterion weights must sum to 1.0")


QUALITY_THRESHOLDS: List[Tuple[float, str]] = [
    (85.0, "Excellent"),
    (70.0, "Good"),
    (50.0, "Average"),
    (0.0, "Poor"),
]


@dataclass(frozen=True)
class ProviderSpec:
    """Metadata for supported multimodal/LLM assessment backends."""

    id: str
    label: str
    default_model: str
    env_var: str
    is_external: bool
    supports_vision: bool


SUPPORTED_PROVIDERS: Dict[str, ProviderSpec] = {
    "gemini": ProviderSpec(
        id="gemini",
        label="Google Gemini (Multimodal Vision + Transcript)",
        default_model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash"),
        env_var="GEMINI_API_KEY",
        is_external=True,
        supports_vision=True,
    ),
    "openai": ProviderSpec(
        id="openai",
        label="OpenAI (Vision + Transcript)",
        default_model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
        env_var="OPENAI_API_KEY",
        is_external=True,
        supports_vision=True,
    ),
    "anthropic": ProviderSpec(
        id="anthropic",
        label="Anthropic Claude (Vision + Transcript)",
        default_model=os.getenv("ANTHROPIC_MODEL", "claude-3-5-sonnet-latest"),
        env_var="ANTHROPIC_API_KEY",
        is_external=True,
        supports_vision=True,
    ),
    "ollama": ProviderSpec(
        id="ollama",
        label="Local Ollama (Offline / No External Upload)",
        default_model=os.getenv("OLLAMA_MODEL", "llava"),
        env_var="OLLAMA_HOST",
        is_external=False,
        supports_vision=True,
    ),
}


def _get_setting(key: str, default: str = "") -> str:
    """Read setting from environment first, falling back to Streamlit secrets if available."""
    val = os.getenv(key, "").strip()
    if val:
        return val
    try:
        import streamlit as st

        if key in st.secrets:
            return str(st.secrets[key]).strip()
    except Exception:
        pass
    return default


def get_approved_providers() -> List[str]:
    """Return provider IDs explicitly permitted via APPROVED_AI_PROVIDERS env var or secrets."""
    raw = _get_setting("APPROVED_AI_PROVIDERS", "")
    if not raw:
        return []
    return [item.strip().lower() for item in raw.split(",") if item.strip()]


def get_provider_api_key(provider_id: str, override_key: str | None = None) -> str:
    """Resolve API key or endpoint from session override, environment, or Streamlit secrets."""
    if override_key and override_key.strip():
        return override_key.strip()
    spec = SUPPORTED_PROVIDERS.get(provider_id)
    if not spec:
        return ""
    if provider_id == "ollama":
        return _get_setting(spec.env_var, "http://localhost:11434")
    return _get_setting(spec.env_var, "")
