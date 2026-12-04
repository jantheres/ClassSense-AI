"""Weighted rubric scoring, Pydantic schemas, and classification logic."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Dict, List, Literal, Optional

from pydantic import BaseModel, Field, model_validator

from config import QUALITY_THRESHOLDS, RUBRIC_BY_KEY, RUBRIC_CRITERIA

if TYPE_CHECKING:
    from audio_processor import AudioAnalysisResult
    from video_processor import VideoAnalysisResult


class CriterionAssessment(BaseModel):
    """Structured AI assessment for a single rubric dimension."""

    criterion_key: str
    status: Literal["evaluated", "unavailable"] = "evaluated"
    score: Optional[int] = Field(default=None, ge=1, le=5)
    observed_evidence: List[str] = Field(default_factory=list)
    inferred_observations: List[str] = Field(default_factory=list)
    unavailable_evidence: List[str] = Field(default_factory=list)
    explanation: str = ""

    @model_validator(mode="after")
    def _validate_status_and_score(self) -> "CriterionAssessment":
        if self.status == "evaluated" and self.score is None:
            self.status = "unavailable"
        if self.status == "unavailable":
            self.score = None
        return self


class LLMAssessmentOutput(BaseModel):
    """Structured JSON output expected from the multimodal/LLM evaluator."""

    lesson_overview: str = ""
    criteria: List[CriterionAssessment] = Field(default_factory=list)
    strengths: List[str] = Field(default_factory=list)
    areas_for_improvement: List[str] = Field(default_factory=list)
    recommendations: List[str] = Field(default_factory=list)
    unavailable_information: List[str] = Field(default_factory=list)
    evidence_notes: List[str] = Field(default_factory=list)


@dataclass
class CriterionScoreRow:
    """Computed rubric breakdown row for display and export."""

    key: str
    name: str
    category: str
    weight: float
    status: str
    raw_score_out_of_5: Optional[int]
    percentage_score: Optional[float]
    weighted_contribution: float
    observed_evidence: List[str] = field(default_factory=list)
    inferred_observations: List[str] = field(default_factory=list)
    unavailable_evidence: List[str] = field(default_factory=list)
    explanation: str = ""


@dataclass
class FinalAssessmentReport:
    """Complete deterministic report combining multimodal reasoning and weighted scoring."""

    classification: str
    weighted_score: float
    evaluated_weight_coverage: float
    provider_used: str
    model_used: str
    lesson_overview: str
    criterion_rows: List[CriterionScoreRow] = field(default_factory=list)
    strengths: List[str] = field(default_factory=list)
    areas_for_improvement: List[str] = field(default_factory=list)
    recommendations: List[str] = field(default_factory=list)
    unavailable_information: List[str] = field(default_factory=list)
    evidence_notes: List[str] = field(default_factory=list)
    rubric_notes: List[str] = field(default_factory=list)


def classify_score(weighted_score: float) -> str:
    """Map numeric weighted score [0, 100] to Excellent, Good, Average, or Poor."""
    for threshold, label in QUALITY_THRESHOLDS:
        if weighted_score >= threshold:
            return label
    return "Poor"


def _apply_telemetry_guardrails(
    by_key: Dict[str, CriterionAssessment],
    video_result: Optional["VideoAnalysisResult"],
    audio_result: Optional["AudioAnalysisResult"],
) -> List[str]:
    """Cap clearly contradicted scores using objective full-recording telemetry (never for minor HW/bg)."""
    notes: List[str] = []

    def _cap(key: str, max_score: int, reason: str) -> None:
        item = by_key.get(key)
        if item and item.status == "evaluated" and item.score is not None and item.score > max_score:
            item.score = max_score
            item.observed_evidence.append(f"[Telemetry Guardrail] {reason}")
            notes.append(f"Adjusted '{RUBRIC_BY_KEY[key].name}' cap to {max_score}/5: {reason}")

    if audio_result is not None and audio_result.has_audio:
        speech_ratio = audio_result.speech_active_ratio
        intro_speech = audio_result.phase_speech_ratios.get("Introduction", 1.0)
        if speech_ratio < 0.25:
            for k in ("topic_explanation", "student_interaction", "teacher_energy", "rapport_building"):
                _cap(k, 2, f"Very low full-class speech activity ({speech_ratio * 100:.0f}%).")
        elif speech_ratio < 0.38:
            for k in ("topic_explanation", "student_interaction", "teacher_energy"):
                _cap(k, 2, f"Sparse full-class speech activity ({speech_ratio * 100:.0f}% across the recording).")

        if intro_speech < 0.22:
            _cap(
                "intro_conclusion",
                2,
                f"Introduction phase had minimal speech activity ({intro_speech * 100:.0f}%).",
            )

    if video_result is not None:
        vis = video_result.teacher_visible_ratio
        luma = video_result.average_brightness
        if vis < 0.25:
            _cap("teacher_visibility", 1, f"Teacher face detected in only {vis * 100:.0f}% of sampled frames.")
        elif vis <= 0.50 or luma < 65.0:
            _cap(
                "teacher_visibility",
                2,
                f"Low visibility/lighting across lesson (face visible {vis * 100:.0f}%, mean brightness {luma}/255).",
            )

    return notes


def compute_weighted_report(
    llm_output: LLMAssessmentOutput,
    provider_used: str,
    model_used: str,
    has_audio: bool = True,
    video_result: Optional["VideoAnalysisResult"] = None,
    audio_result: Optional["AudioAnalysisResult"] = None,
) -> FinalAssessmentReport:
    """Compute final weighted score and classification deterministically from AI rubric scores."""
    by_key: Dict[str, CriterionAssessment] = {}
    for item in llm_output.criteria:
        if item.criterion_key in RUBRIC_BY_KEY:
            by_key[item.criterion_key] = item.model_copy(deep=True)

    rubric_notes = _apply_telemetry_guardrails(by_key, video_result, audio_result)

    rows: List[CriterionScoreRow] = []
    evaluated_weight_sum = 0.0
    evaluated_weighted_points = 0.0

    for spec in RUBRIC_CRITERIA:
        assessed = by_key.get(spec.key)
        if assessed is None:
            rows.append(
                CriterionScoreRow(
                    key=spec.key,
                    name=spec.name,
                    category=spec.category,
                    weight=spec.weight,
                    status="unavailable",
                    raw_score_out_of_5=None,
                    percentage_score=None,
                    weighted_contribution=0.0,
                    unavailable_evidence=["Criterion was not returned by the evaluator."],
                    explanation="Unavailable for scoring.",
                )
            )
            continue

        if assessed.status == "evaluated" and assessed.score is not None:
            pct = float(assessed.score) * 20.0
            contrib = pct * spec.weight
            evaluated_weight_sum += spec.weight
            evaluated_weighted_points += contrib
            rows.append(
                CriterionScoreRow(
                    key=spec.key,
                    name=spec.name,
                    category=spec.category,
                    weight=spec.weight,
                    status="evaluated",
                    raw_score_out_of_5=assessed.score,
                    percentage_score=round(pct, 1),
                    weighted_contribution=round(contrib, 2),
                    observed_evidence=assessed.observed_evidence,
                    inferred_observations=assessed.inferred_observations,
                    unavailable_evidence=assessed.unavailable_evidence,
                    explanation=assessed.explanation,
                )
            )
        else:
            rows.append(
                CriterionScoreRow(
                    key=spec.key,
                    name=spec.name,
                    category=spec.category,
                    weight=spec.weight,
                    status="unavailable",
                    raw_score_out_of_5=None,
                    percentage_score=None,
                    weighted_contribution=0.0,
                    observed_evidence=assessed.observed_evidence,
                    inferred_observations=assessed.inferred_observations,
                    unavailable_evidence=assessed.unavailable_evidence
                    or ["Insufficient observable evidence in the recording."],
                    explanation=assessed.explanation or "Marked unavailable due to missing evidence.",
                )
            )

    if evaluated_weight_sum > 0:
        # Normalize across evaluated dimensions so unavailable items do not act as automatic zeros
        normalized_score = round(evaluated_weighted_points / evaluated_weight_sum, 1)
    else:
        normalized_score = 0.0
        rubric_notes.append(
            "No rubric criteria had sufficient verifiable evidence; score defaulted to 0.0."
        )

    if not has_audio:
        rubric_notes.append(
            "Audio stream was unavailable; verbal and interaction criteria rely only on visible cues or are marked unavailable."
        )
    if evaluated_weight_sum < 0.70:
        rubric_notes.append(
            f"Partial rubric coverage ({evaluated_weight_sum * 100:.0f}% of total weight verified); interpret classification cautiously."
        )

    classification = classify_score(normalized_score)

    return FinalAssessmentReport(
        classification=classification,
        weighted_score=normalized_score,
        evaluated_weight_coverage=round(evaluated_weight_sum, 3),
        provider_used=provider_used,
        model_used=model_used,
        lesson_overview=llm_output.lesson_overview,
        criterion_rows=rows,
        strengths=llm_output.strengths,
        areas_for_improvement=llm_output.areas_for_improvement,
        recommendations=llm_output.recommendations,
        unavailable_information=llm_output.unavailable_information,
        evidence_notes=llm_output.evidence_notes,
        rubric_notes=rubric_notes,
    )
