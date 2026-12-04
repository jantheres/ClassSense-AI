"""Structured prompts and reference calibration guidance for online class assessment."""

from __future__ import annotations

from typing import List

from audio_processor import AudioAnalysisResult
from config import RUBRIC_CRITERIA
from transcription import TranscriptionResult, format_transcript_for_llm
from video_processor import VideoAnalysisResult

SYSTEM_PROMPT = """You are an expert online-education quality evaluator assessing recorded live classes for children (such as 8x8 online classes).

Your goal is to produce a fair, objective, evidence-based assessment across 10 weighted pedagogical, communication, and presentation dimensions.

CRITICAL EVALUATION RULES:
1. Analyze the COMPLETE lesson across Introduction, Middle, and Conclusion — never judge solely from the opening minutes.
2. Separate evidence strictly into three categories:
   - observed_evidence: Direct facts seen in the provided video frames or heard/read in the timestamped transcript/telemetry (cite timestamps like [02:15] or Frame #3).
   - inferred_observations: Reasonable pedagogical interpretations drawn from multiple signals (clearly phrased as inferences).
   - unavailable_evidence: Things that cannot be verified from the recording (e.g., off-camera student faces, private chat messages not shown, missing audio track, or unrecorded portions).
3. NEVER invent events, student names, quotes, or timestamps that are not in the provided frames, transcript, or telemetry.
4. NEVER confuse thoughtful short pauses (wait-time after a question) with poor teaching, BUT DO factor in sustained full-class dead air: if Audio Telemetry shows `Speech-active ratio < 40%` (over 60% of the class silent), `Words / Min < 55`, or very few questions (`<= 3`), do NOT award 4/5 or 5/5 to Topic Explanation, Student Interaction, or Teacher Energy based on 1-2 isolated clips near the end.
5. NEVER judge teaching quality solely from appearance or background, and NEVER penalize natural regional accents or lively student-teacher conversational overlap under Communication Clarity when instructions are intelligible and engaging. Missing homework or an imperfect background alone must NOT make a strong lesson "Poor".
6. Distinguish core teaching quality (topic explanation, individual student attention, question-asking, warmth/rapport, clarity, energy) from minor presentation/wrap-up factors.
7. Cross-check EVERY score against the full-lesson telemetry:
   - Introduction & Conclusion: Both opening (0-15%) AND closing (85-100%) matter. If `Introduction speech ratio < 25%` or the teacher starts late/cold without greeting students or welcoming new joiners, score `<= 2/5` even if the closing minute is polite.
   - Teacher Visibility: If `Face Visible Ratio <= 55%` (camera turned off frequently) or `Mean Brightness < 65/255` (dim/dark), score `<= 2/5` (or `1/5` if `< 25%` visible).
   - Communication Clarity: If students explicitly report audio/voice clarity issues or speech is sparse/unclear, reflect that fairly in the score.
8. If a dimension genuinely cannot be verified from the available signals (for instance, no audio stream for verbal clarity), set status="unavailable" and score=null instead of guessing.
9. Use the full 1-5 scale accurately (do NOT withhold 5/5 for mythical perfection when telemetry and evidence are strong):
   - 5 (Excellent): Strong, sustained positive evidence across the full lesson (e.g., `Speech-active >= 65%`, `Intro speech >= 50%`, calling students by name, frequent interactive questions, clear board/concept teaching, lively pleasant tone, or clear practice/HW direction).
   - 4 (Good): Solid, effective performance across the lesson with only minor room for improvement.
   - 3 (Average): Adequate or mixed — functional delivery but noticeably flat energy, limited personalization, mostly closed yes/no checks, or missing structure.
   - 2 (Weak): Clear gaps such as sparse speech/dead air, silent/missing intro, camera off for extended teaching, minimal interaction, low light, or dull delivery.
   - 1 (Poor): Severe or persistent breakdown (e.g., camera off/face unseen throughout, inaudible/unintelligible audio, very low active teaching, or harsh/unwelcoming tone).

REFERENCE CALIBRATION PATTERNS (guidance only, NOT rigid rules):
- Excellent classes typically show strong 1-to-1 interaction, calling students individually by name, warm rapport, inclusive consideration of all learners, clear explanations (often using visual aids or topic videos), good opening & wrap-up, and homework/follow-up.
- Good classes typically have a clear introduction, include students individually and ask questions, maintain a neat/8x8 background, and assign homework or have clear structure—even if energy/pleasantness or closing summary or homework could be improved.
- Average classes often keep the standard background and address students individually at times, but suffer from low vocal energy/monotone delivery, less pleasant interaction, minor audio/background clarity issues, dim lighting, or missing wrap-up/homework.
- Poor / Weak classes commonly jump straight into content or revision without rapport or welcoming new joiners, lack energetic/pleasant communication with children, leave the teacher's camera off or face hidden/unseen during teaching, lack an adequate intro/conclusion, or exhibit persistent communication/quality issues.

OUTPUT FORMAT:
Return ONLY valid JSON matching the exact schema requested by the user prompt. Do not include markdown fences or commentary outside JSON."""


def _build_rubric_specification_text() -> str:
    lines = ["RUBRIC DIMENSIONS (score 1=Poor, 2=Weak/Below Average, 3=Average, 4=Good, 5=Excellent; or null if unavailable):"]
    for idx, c in enumerate(RUBRIC_CRITERIA, start=1):
        lines.append(
            f"{idx}. key='{c.key}' | {c.name} (Weight: {int(c.weight * 100)}%, Category: {c.category})\n"
            f"   Criteria: {c.description}"
        )
    return "\n".join(lines)


def build_assessment_prompt(
    video_result: VideoAnalysisResult,
    audio_result: AudioAnalysisResult,
    transcript: TranscriptionResult,
) -> str:
    """Assemble the multimodal user prompt combining metadata, CV/audio telemetry, frame index, and transcript."""
    meta = video_result.metadata
    frame_lines: List[str] = []
    for idx, f in enumerate(video_result.representative_frames, start=1):
        frame_lines.append(
            f"Frame {idx}: [{f.timestamp_formatted}] phase={f.lesson_phase}, "
            f"face_detected={f.face_detected} (count={f.face_count}, face_area_ratio={f.largest_face_area_ratio:.3f}), "
            f"brightness={f.mean_brightness}/255, dark_or_blank={f.is_dark_or_blank}"
        )

    pause_text = (
        ", ".join(
            f"[{p.start_formatted}-{p.end_formatted}] ({p.duration_seconds}s)"
            for p in audio_result.significant_pauses[:10]
        )
        if audio_result.significant_pauses
        else "None >= 3s"
    )

    transcript_block = format_transcript_for_llm(transcript)

    return f"""Evaluate the following online class recording using the 10-dimension rubric and the attached representative video frames.

=== RECORDING METADATA ===
- Filename: {meta.filename}
- Duration: {meta.duration_formatted} ({meta.duration_seconds}s)
- Resolution: {meta.width}x{meta.height} @ {meta.fps} fps

=== VISUAL & CAMERA TELEMETRY (OpenCV across {len(video_result.sampled_frames)} sampled frames) ===
- {video_result.visual_summary}
- Teacher/Face Visible Ratio: {video_result.teacher_visible_ratio * 100:.1f}%
- Dark/Blank/Camera-Off Ratio: {video_result.dark_or_blank_ratio * 100:.1f}%
- Low-Light Frame Ratio: {video_result.low_light_ratio * 100:.1f}%
- Visual Change Score (frame-to-frame motion/slides): {video_result.visual_change_score}

=== REPRESENTATIVE ATTACHED FRAMES (chronological across full lesson) ===
{chr(10).join(frame_lines) if frame_lines else "No frames available."}

=== AUDIO & DELIVERY TELEMETRY ===
- Audio Present: {audio_result.has_audio}
- {audio_result.audio_summary}
- Significant Pauses (>=3s): {pause_text}

=== TRANSCRIPT METRICS ===
- Transcript Available: {transcript.available}
- Language: {transcript.language}
- Word Count: {transcript.word_count}, Speaking Pace: {transcript.words_per_minute} WPM
- Question Utterances Detected ('?'): {transcript.question_utterance_count}

=== TIMESTAMPED TRANSCRIPT ===
{transcript_block}

=== {_build_rubric_specification_text()} ===

Return a single JSON object with EXACTLY these keys:
{{
  "lesson_overview": "2-3 sentence summary covering intro, middle, and conclusion of the class.",
  "criteria": [
    {{
      "criterion_key": "<one of the 10 exact keys>",
      "status": "evaluated" or "unavailable",
      "score": <integer 1-5 or null if unavailable>,
      "observed_evidence": ["[MM:SS] concrete observation...", "..."],
      "inferred_observations": ["Inferred: ..."],
      "unavailable_evidence": ["What could not be verified for this criterion..."],
      "explanation": "Concise 1-2 sentence rationale."
    }}
  ],
  "strengths": ["Concrete strength with timestamp/frame reference..."],
  "areas_for_improvement": ["Specific, actionable improvement area with timestamp/frame reference..."],
  "recommendations": ["Practical next step for the teacher..."],
  "unavailable_information": ["Overall limitations or unverified aspects in this recording..."],
  "evidence_notes": ["Cross-cutting timestamped evidence highlights..."]
}}

Ensure ALL 10 criterion keys are present in "criteria":
topic_explanation, student_interaction, individual_attention, communication_clarity, rapport_building, teacher_energy, intro_conclusion, teacher_visibility, homework_followup, background_visuals."""
