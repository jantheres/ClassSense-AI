"""ClassSense AI — Streamlit Dashboard for Online Classroom Quality Evaluation."""

from __future__ import annotations

import json
import shutil
import uuid
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
import streamlit as st

from assessment_engine import (
    AssessmentEngineError,
    ConfigurationRequiredError,
    run_classroom_assessment,
    validate_provider_authorization,
)
from audio_processor import (
    AudioAnalysisResult,
    AudioProcessingError,
    analyze_audio_signals,
    export_compressed_mp3,
)
from config import (
    APP_NAME,
    APP_SUBTITLE,
    DEFAULT_MAX_ANALYSIS_FRAMES,
    DEFAULT_VISIBILITY_SAMPLE_COUNT,
    DEFAULT_WHISPER_MODEL,
    MAX_UPLOAD_MB,
    RUBRIC_CRITERIA,
    SUPPORTED_PROVIDERS,
    SUPPORTED_VIDEO_EXTENSIONS,
    TEMP_WORK_DIR,
    get_approved_providers,
    get_provider_api_key,
    reload_env,
)
from scoring import FinalAssessmentReport
from transcription import TranscriptionError, TranscriptionResult, transcribe_audio
from video_processor import VideoAnalysisResult, VideoValidationError, analyze_video_frames

st.set_page_config(
    page_title=f"{APP_NAME} — {APP_SUBTITLE}",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

CLASSIFICATION_COLORS = {
    "Excellent": ("#0f5132", "#d1e7dd", "#198754"),
    "Good": ("#084298", "#cfe2ff", "#0d6efd"),
    "Average": ("#664d03", "#fff3cd", "#ffc107"),
    "Poor": ("#842029", "#f8d7da", "#dc3545"),
}


def _cleanup_dir(path: Path) -> None:
    """Best-effort recursive cleanup of temporary recording artifacts."""
    if path.exists():
        shutil.rmtree(path, ignore_errors=True)


def _format_markdown_report(
    report: FinalAssessmentReport,
    video_res: VideoAnalysisResult,
    audio_res: AudioAnalysisResult,
    transcript: TranscriptionResult,
) -> str:
    """Create a human-readable Markdown summary report (no raw media included)."""
    lines: List[str] = [
        f"# {APP_NAME} - Classroom Quality Report",
        "",
        f"**CLASS QUALITY: {report.classification.upper()}**",
        f"- **Weighted Score:** {report.weighted_score:.1f} / 100",
        f"- **Rubric Coverage:** {report.evaluated_weight_coverage * 100:.0f}%",
        f"- **Evaluator:** {report.provider_used} (`{report.model_used}`)",
        f"- **Recording:** `{video_res.metadata.filename}` ({video_res.metadata.duration_formatted}, "
        f"{video_res.metadata.width}x{video_res.metadata.height} @ {video_res.metadata.fps} fps)",
        "",
        "## Lesson Overview",
        report.lesson_overview or "_No overview provided._",
        "",
        "## Strengths",
    ]
    lines.extend(f"- {s}" for s in (report.strengths or ["None noted."]))
    lines.extend(["", "## Areas for Improvement"])
    lines.extend(f"- {a}" for a in (report.areas_for_improvement or ["None noted."]))
    lines.extend(["", "## Specific Recommendations"])
    lines.extend(f"- {r}" for r in (report.recommendations or ["None noted."]))

    lines.extend(["", "## Unavailable / Unverified Information"])
    lines.extend(f"- {u}" for u in (report.unavailable_information or ["None reported."]))

    lines.extend(["", "## Weighted Rubric Breakdown"])
    for row in report.criterion_rows:
        score_str = f"{row.raw_score_out_of_5}/5 ({row.percentage_score:.0f}%)" if row.raw_score_out_of_5 else "Unavailable"
        lines.append(f"### {row.name} - Weight {row.weight * 100:.0f}% | Score: {score_str}")
        if row.explanation:
            lines.append(f"*{row.explanation}*")
        if row.observed_evidence:
            lines.append("- **Observed evidence:** " + "; ".join(row.observed_evidence))
        if row.inferred_observations:
            lines.append("- **Inferred observations:** " + "; ".join(row.inferred_observations))
        if row.unavailable_evidence:
            lines.append("- **Unavailable evidence:** " + "; ".join(row.unavailable_evidence))
        lines.append("")

    lines.extend(
        [
            "## Local Signal Telemetry",
            f"- **Visual:** {video_res.visual_summary}",
            f"- **Audio:** {audio_res.audio_summary}",
            f"- **Transcript:** {transcript.word_count} words, {transcript.words_per_minute} WPM, "
            f"{transcript.question_utterance_count} question utterances (language: {transcript.language})",
        ]
    )
    return "\n".join(lines)


def _build_json_export(
    report: FinalAssessmentReport,
    video_res: VideoAnalysisResult,
    audio_res: AudioAnalysisResult,
    transcript: TranscriptionResult,
) -> str:
    payload = {
        "classification": report.classification,
        "weighted_score": report.weighted_score,
        "evaluated_weight_coverage": report.evaluated_weight_coverage,
        "provider_used": report.provider_used,
        "model_used": report.model_used,
        "lesson_overview": report.lesson_overview,
        "strengths": report.strengths,
        "areas_for_improvement": report.areas_for_improvement,
        "recommendations": report.recommendations,
        "unavailable_information": report.unavailable_information,
        "evidence_notes": report.evidence_notes,
        "rubric_notes": report.rubric_notes,
        "criteria": [asdict(r) for r in report.criterion_rows],
        "metadata": asdict(video_res.metadata),
        "visual_telemetry": {
            "teacher_visible_ratio": video_res.teacher_visible_ratio,
            "dark_or_blank_ratio": video_res.dark_or_blank_ratio,
            "low_light_ratio": video_res.low_light_ratio,
            "average_brightness": video_res.average_brightness,
            "visual_change_score": video_res.visual_change_score,
            "camera_off_timestamps": video_res.camera_off_timestamps,
            "low_light_timestamps": video_res.low_light_timestamps,
        },
        "audio_telemetry": {
            "has_audio": audio_res.has_audio,
            "speech_active_ratio": audio_res.speech_active_ratio,
            "silence_ratio": audio_res.silence_ratio,
            "energy_mean_db": audio_res.energy_mean_db,
            "energy_std_db": audio_res.energy_std_db,
            "estimated_snr_db": audio_res.estimated_snr_db,
            "phase_speech_ratios": audio_res.phase_speech_ratios,
            "significant_pauses": [asdict(p) for p in audio_res.significant_pauses],
        },
        "transcript_metrics": {
            "available": transcript.available,
            "language": transcript.language,
            "word_count": transcript.word_count,
            "words_per_minute": transcript.words_per_minute,
            "question_utterance_count": transcript.question_utterance_count,
        },
    }
    return json.dumps(payload, indent=2)


def _render_sidebar() -> Dict[str, Any]:
    with st.sidebar:
        st.header("AI & Privacy Settings")
        st.caption(
            "Recordings may contain children. Local Whisper & OpenCV run on-device; "
            "external AI evaluation requires explicit organiser approval."
        )

        provider_ids = list(SUPPORTED_PROVIDERS.keys())
        provider_id = st.selectbox(
            "Assessment AI Provider",
            options=provider_ids,
            format_func=lambda pid: SUPPORTED_PROVIDERS[pid].label,
        )
        spec = SUPPORTED_PROVIDERS[provider_id]
        model_name = st.text_input("Model Name", value=spec.default_model)

        approved_env = get_approved_providers()
        env_key_present = bool(get_provider_api_key(provider_id))

        api_key_override = ""
        user_confirmed = False
        if spec.is_external:
            if env_key_present:
                st.success(f"`{spec.env_var}` loaded from environment / Secrets.")
            else:
                st.warning(f"`{spec.env_var}` is not set in `.env` or Streamlit Secrets.")
                api_key_override = st.text_input(
                    f"Session {spec.env_var} (in-memory only)",
                    type="password",
                    help="Used only for this session; never written to disk.",
                )

            if provider_id in approved_env:
                st.info("Permitted via `APPROVED_AI_PROVIDERS`.")
                user_confirmed = True
            else:
                user_confirmed = st.checkbox(
                    "I confirm this external AI provider is permitted by the challenge organiser.",
                    value=False,
                )
        else:
            st.info("Offline local Ollama mode — no frames or transcripts leave your machine.")
            user_confirmed = True

        st.divider()
        st.subheader("Processing Options")
        whisper_model = st.selectbox(
            "Local Whisper Model",
            options=["tiny", "base", "small"],
            index=["tiny", "base", "small"].index(
                DEFAULT_WHISPER_MODEL if DEFAULT_WHISPER_MODEL in ("tiny", "base", "small") else "tiny"
            ),
            help="Runs locally on CPU. 'tiny' is ~3-4x faster for long recordings.",
        )
        whisper_language = st.selectbox(
            "Class Speech Language",
            options=["en", "auto"],
            format_func=lambda x: "English (Recommended for 8x8 classes)" if x == "en" else "Auto-detect",
            index=0,
            help="Setting English prevents Whisper 'tiny' from misdetecting regional accents.",
        )
        transcription_mode = st.selectbox(
            "Transcription Coverage",
            options=["balanced", "full", "skip"],
            format_func=lambda m: {
                "balanced": "Balanced Sampling (Fast — Intro, Middle, Conclusion)",
                "full": "Full Recording (Slow on CPU for >15 min)",
                "skip": "Skip Local Whisper (Fastest — use Gemini Audio)",
            }[m],
            index=0,
            help="For recordings >6 min, Balanced Sampling transcribes 5 windows across the full lesson (~20-35s on CPU).",
        )
        attach_gemini_audio = False
        if provider_id == "gemini":
            attach_gemini_audio = st.checkbox(
                "Send compressed audio to Gemini (hears vocal energy & full class)",
                value=True,
                help="Encodes 24kbps mono MP3 (<15 MB) so Gemini evaluates tone, warmth, and full-lesson audio directly.",
            )
        max_frames = st.slider(
            "Representative Frames for AI Vision",
            min_value=6,
            max_value=20,
            value=DEFAULT_MAX_ANALYSIS_FRAMES,
        )

        with st.expander("Weighted Rubric Weights (100%)", expanded=False):
            for c in RUBRIC_CRITERIA:
                st.write(f"- **{c.name}**: {int(c.weight * 100)}%")

        if st.button("Clear Session & Results", use_container_width=True):
            for key in ("analysis_bundle",):
                st.session_state.pop(key, None)
            _cleanup_dir(TEMP_WORK_DIR)
            st.rerun()

    return {
        "provider_id": provider_id,
        "model_name": model_name,
        "api_key_override": api_key_override,
        "user_confirmed": user_confirmed,
        "whisper_model": whisper_model,
        "whisper_language": None if whisper_language == "auto" else whisper_language,
        "transcription_mode": transcription_mode,
        "attach_gemini_audio": attach_gemini_audio,
        "max_frames": max_frames,
    }


def _render_results(bundle: Dict[str, Any], sidebar_cfg: Dict[str, Any]) -> None:
    video_res: VideoAnalysisResult = bundle["video_res"]
    audio_res: AudioAnalysisResult = bundle["audio_res"]
    transcript: TranscriptionResult = bundle["transcript"]
    frame_previews: List[Dict[str, Any]] = bundle["frame_previews"]
    audio_mp3_bytes: Optional[bytes] = bundle.get("audio_mp3_bytes")
    report: Optional[FinalAssessmentReport] = bundle.get("report")
    ai_error: Optional[str] = bundle.get("ai_error")
    config_missing: Optional[str] = bundle.get("config_missing")

    meta = video_res.metadata
    st.subheader("Recording Overview & Extracted Signals")
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Duration", meta.duration_formatted)
    m2.metric("Resolution", f"{meta.width}x{meta.height}")
    m3.metric("Teacher/Face Visible", f"{video_res.teacher_visible_ratio * 100:.0f}%")
    m4.metric("Speech Active", f"{audio_res.speech_active_ratio * 100:.0f}%" if audio_res.has_audio else "No Audio")
    m5.metric("Words / Min", f"{transcript.words_per_minute}" if transcript.available else "N/A")

    if config_missing:
        st.warning(
            f"**AI Assessment Requires Configuration / Permission:** {config_missing}\n\n"
            "Local video, audio, visibility, and Whisper transcription completed genuinely above/below, "
            "and no mock AI scores were substituted."
        )
    elif ai_error:
        st.error(f"**AI Assessment Failed:** {ai_error}")

    if config_missing or ai_error:
        if st.button("Retry AI Assessment (Instant — Uses Cached Frames & Audio)", type="primary"):
            with st.spinner("Retrying multimodal AI evaluation..."):
                try:
                    new_report = run_classroom_assessment(
                        video_result=video_res,
                        audio_result=audio_res,
                        transcript=transcript,
                        provider_id=sidebar_cfg["provider_id"],
                        model_name=sidebar_cfg["model_name"],
                        api_key_override=sidebar_cfg["api_key_override"],
                        user_confirmed_permission=sidebar_cfg["user_confirmed"],
                        frame_bytes_list=[fp["bytes"] for fp in frame_previews],
                        audio_mp3_bytes=audio_mp3_bytes if sidebar_cfg["attach_gemini_audio"] else None,
                    )
                    bundle["report"] = new_report
                    bundle["config_missing"] = None
                    bundle["ai_error"] = None
                except ConfigurationRequiredError as exc:
                    bundle["config_missing"] = str(exc)
                    bundle["ai_error"] = None
                except AssessmentEngineError as exc:
                    bundle["ai_error"] = str(exc)
                st.rerun()

    if report is not None:
        text_color, bg_color, border_color = CLASSIFICATION_COLORS.get(
            report.classification, ("#1f2937", "#f3f4f6", "#6b7280")
        )
        st.markdown(
            f"""
            <div style="padding: 1.25rem 1.5rem; border-radius: 0.75rem; background-color: {bg_color};
                        border-left: 8px solid {border_color}; color: {text_color}; margin: 0.75rem 0 1.25rem 0;">
                <div style="font-size: 0.9rem; font-weight: 600; letter-spacing: 0.05em;">FINAL ASSESSMENT</div>
                <div style="font-size: 2rem; font-weight: 800; margin: 0.2rem 0;">
                    CLASS QUALITY: {report.classification.upper()}
                </div>
                <div style="font-size: 1rem;">
                    Weighted Score: <strong>{report.weighted_score:.1f} / 100</strong>
                    &nbsp;|&nbsp; Rubric Coverage: <strong>{report.evaluated_weight_coverage * 100:.0f}%</strong>
                    &nbsp;|&nbsp; Model: <code>{report.model_used}</code>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        for note in report.rubric_notes:
            st.info(note)

        if report.lesson_overview:
            st.markdown("### Lesson Overview")
            st.write(report.lesson_overview)

        col_s, col_i, col_r = st.columns(3)
        with col_s:
            st.markdown("### Strengths")
            for item in report.strengths or ["No specific strengths reported."]:
                st.markdown(f"- {item}")
        with col_i:
            st.markdown("### Areas for Improvement")
            for item in report.areas_for_improvement or ["No major gaps reported."]:
                st.markdown(f"- {item}")
        with col_r:
            st.markdown("### Recommendations")
            for item in report.recommendations or ["No additional recommendations."]:
                st.markdown(f"- {item}")

        if report.unavailable_information:
            with st.expander("Unavailable / Unverified Information", expanded=True):
                for item in report.unavailable_information:
                    st.markdown(f"- {item}")

        st.markdown("### Weighted Rubric Breakdown (10 Dimensions)")
        table_rows = []
        for row in report.criterion_rows:
            table_rows.append(
                {
                    "Dimension": row.name,
                    "Category": row.category,
                    "Weight": f"{row.weight * 100:.0f}%",
                    "Status": row.status.title(),
                    "Score (/5)": row.raw_score_out_of_5 if row.raw_score_out_of_5 is not None else "Unavailable",
                    "Weighted Pts": f"{row.weighted_contribution:.1f}" if row.status == "evaluated" else "—",
                }
            )
        st.dataframe(pd.DataFrame(table_rows), use_container_width=True, hide_index=True)

        for row in report.criterion_rows:
            score_badge = f"{row.raw_score_out_of_5}/5" if row.raw_score_out_of_5 is not None else "Unavailable"
            with st.expander(f"{row.name} — {score_badge} (Weight {row.weight * 100:.0f}%)"):
                if row.explanation:
                    st.write(row.explanation)
                c1, c2, c3 = st.columns(3)
                with c1:
                    st.markdown("**Observed Evidence**")
                    for ev in row.observed_evidence or ["None recorded."]:
                        st.markdown(f"- {ev}")
                with c2:
                    st.markdown("**Inferred Observations**")
                    for inf in row.inferred_observations or ["None."]:
                        st.markdown(f"- {inf}")
                with c3:
                    st.markdown("**Unavailable Evidence**")
                    for un in row.unavailable_evidence or ["None."]:
                        st.markdown(f"- {un}")

        dl1, dl2 = st.columns(2)
        with dl1:
            st.download_button(
                "Download Markdown Report",
                data=_format_markdown_report(report, video_res, audio_res, transcript),
                file_name=f"{Path(meta.filename).stem}_classsense_report.md",
                mime="text/markdown",
                use_container_width=True,
            )
        with dl2:
            st.download_button(
                "Download Structured JSON Report",
                data=_build_json_export(report, video_res, audio_res, transcript),
                file_name=f"{Path(meta.filename).stem}_classsense_report.json",
                mime="application/json",
                use_container_width=True,
            )

    tab_frames, tab_audio, tab_transcript = st.tabs(
        ["Representative Frames & Visibility", "Audio & Delivery Signals", "Timestamped Transcript"]
    )

    with tab_frames:
        st.write(video_res.visual_summary)
        if frame_previews:
            cols = st.columns(4)
            for idx, fp in enumerate(frame_previews):
                with cols[idx % 4]:
                    st.image(fp["bytes"], use_container_width=True)
                    face_txt = "Face visible" if fp["face_detected"] else "No face detected"
                    st.caption(
                        f"**[{fp['timestamp']}] {fp['phase']}** | {face_txt} | Luma {fp['brightness']}"
                    )
        else:
            st.info("No representative frames extracted.")

    with tab_audio:
        st.write(audio_res.audio_summary)
        if audio_res.has_audio:
            a1, a2, a3, a4 = st.columns(4)
            a1.metric("Mean Active Level", f"{audio_res.energy_mean_db} dBFS")
            a2.metric("Energy Variation (Std)", f"{audio_res.energy_std_db} dB")
            a3.metric("Estimated SNR", f"{audio_res.estimated_snr_db} dB")
            a4.metric("Pauses (>=3s)", str(len(audio_res.significant_pauses)))
            if audio_res.phase_speech_ratios:
                st.write("**Speech Activity by Lesson Phase:**", audio_res.phase_speech_ratios)
            if audio_res.significant_pauses:
                st.write("**Notable Pauses (may include student wait-time):**")
                st.dataframe(
                    pd.DataFrame([asdict(p) for p in audio_res.significant_pauses]),
                    use_container_width=True,
                    hide_index=True,
                )

    with tab_transcript:
        if transcript.available:
            st.caption(transcript.note)
            query = st.text_input("Filter transcript by keyword", placeholder="e.g. homework, welcome, question")
            lines = transcript.timestamped_text.splitlines()
            if query.strip():
                lines = [ln for ln in lines if query.lower() in ln.lower()]
            st.text_area(
                "Timestamped Transcript",
                value="\n".join(lines),
                height=320,
            )
        else:
            st.warning(transcript.note)


def main() -> None:
    reload_env()
    st.title(f"🎓 {APP_NAME} — {APP_SUBTITLE}")
    st.markdown(
        "Upload an online class recording to analyze teaching quality across 10 weighted pedagogical, "
        "interaction, communication, and visual presentation criteria with timestamped evidence."
    )

    sidebar_cfg = _render_sidebar()

    uploaded_file = st.file_uploader(
        f"Upload class recording ({', '.join(SUPPORTED_VIDEO_EXTENSIONS)}) — Max {MAX_UPLOAD_MB} MB",
        type=[ext.lstrip(".") for ext in SUPPORTED_VIDEO_EXTENSIONS],
    )

    if uploaded_file is not None:
        ext = Path(uploaded_file.name).suffix.lower()
        if ext not in SUPPORTED_VIDEO_EXTENSIONS:
            st.error(
                f"Unsupported file format '{ext}'. Please upload one of: {', '.join(SUPPORTED_VIDEO_EXTENSIONS)}."
            )
            return

        col_prev, col_meta = st.columns([3, 2])
        with col_prev:
            st.video(uploaded_file)
        with col_meta:
            size_mb = uploaded_file.size / (1024 * 1024)
            st.markdown("### Selected Recording")
            st.write(f"**Filename:** `{uploaded_file.name}`")
            st.write(f"**File Size:** {size_mb:.2f} MB")
            st.info(
                "Temporary files created during extraction (video, WAV audio, sampled frames) "
                "are automatically deleted immediately after analysis."
            )

            # Check provider readiness upfront (never blocks local signal extraction)
            auth_ok = True
            auth_msg = ""
            try:
                validate_provider_authorization(
                    provider_id=sidebar_cfg["provider_id"],
                    api_key_override=sidebar_cfg["api_key_override"],
                    user_confirmed_permission=sidebar_cfg["user_confirmed"],
                )
            except ConfigurationRequiredError as exc:
                auth_ok = False
                auth_msg = str(exc)

            if not auth_ok:
                st.warning(f"AI Evaluation Note: {auth_msg}")

            analyze_clicked = st.button(
                "Analyze Classroom Recording",
                type="primary",
                use_container_width=True,
            )

        if analyze_clicked:
            run_dir = TEMP_WORK_DIR / f"run_{uuid.uuid4().hex[:10]}"
            run_dir.mkdir(parents=True, exist_ok=True)
            temp_video_path = run_dir / f"recording{ext}"
            temp_wav_path = run_dir / "audio_16k.wav"
            frames_dir = run_dir / "frames"

            try:
                with st.status("Processing classroom recording...", expanded=True) as status:
                    status.write("1/5 Saving recording to isolated temporary workspace...")
                    temp_video_path.write_bytes(uploaded_file.getbuffer())

                    status.write("2/5 Extracting metadata, representative frames, and OpenCV visibility metrics...")
                    video_res = analyze_video_frames(
                        file_path=temp_video_path,
                        frames_output_dir=frames_dir,
                        max_analysis_frames=sidebar_cfg["max_frames"],
                        visibility_sample_count=DEFAULT_VISIBILITY_SAMPLE_COUNT,
                    )
                    video_res.metadata.filename = uploaded_file.name

                    # Buffer frame thumbnails in memory before temp dir cleanup
                    frame_previews: List[Dict[str, Any]] = []
                    for f in video_res.representative_frames:
                        if f.image_path and f.image_path.exists():
                            frame_previews.append(
                                {
                                    "bytes": f.image_path.read_bytes(),
                                    "timestamp": f.timestamp_formatted,
                                    "phase": f.lesson_phase,
                                    "face_detected": f.face_detected,
                                    "brightness": f.mean_brightness,
                                }
                            )

                    status.write("3/5 Extracting audio stream and computing speech delivery signals...")
                    audio_res = analyze_audio_signals(
                        video_path=temp_video_path,
                        output_wav_path=temp_wav_path,
                    )

                    if sidebar_cfg["transcription_mode"] == "skip":
                        status.write("4/5 Skipping local Whisper (using audio telemetry & multimodal Gemini audio)...")
                        transcript = TranscriptionResult(
                            available=False,
                            model_name=sidebar_cfg["whisper_model"],
                            note="Local Whisper transcription skipped by user for fastest turnaround.",
                        )
                    else:
                        mode_label = (
                            "balanced multi-window"
                            if sidebar_cfg["transcription_mode"] == "balanced"
                            else "full-recording"
                        )
                        status.write(
                            f"4/5 Transcribing audio locally ({mode_label}, Whisper {sidebar_cfg['whisper_model']})..."
                        )
                        transcript = transcribe_audio(
                            wav_path=audio_res.wav_path,
                            duration_seconds=video_res.metadata.duration_seconds,
                            model_name=sidebar_cfg["whisper_model"],
                            language=sidebar_cfg["whisper_language"],
                            sampling_mode=sidebar_cfg["transcription_mode"],
                        )

                    audio_mp3_path: Optional[Path] = None
                    audio_mp3_bytes: Optional[bytes] = None
                    if (
                        sidebar_cfg["provider_id"] == "gemini"
                        and sidebar_cfg["attach_gemini_audio"]
                        and audio_res.has_audio
                    ):
                        audio_mp3_path = export_compressed_mp3(
                            audio_res.wav_path,
                            run_dir / "audio_compressed.mp3",
                        )
                        if audio_mp3_path and audio_mp3_path.exists():
                            audio_mp3_bytes = audio_mp3_path.read_bytes()

                    report: Optional[FinalAssessmentReport] = None
                    config_missing: Optional[str] = None
                    ai_error: Optional[str] = None

                    status.write("5/5 Running multimodal AI rubric assessment & weighted scoring...")
                    try:
                        report = run_classroom_assessment(
                            video_result=video_res,
                            audio_result=audio_res,
                            transcript=transcript,
                            provider_id=sidebar_cfg["provider_id"],
                            model_name=sidebar_cfg["model_name"],
                            api_key_override=sidebar_cfg["api_key_override"],
                            user_confirmed_permission=sidebar_cfg["user_confirmed"],
                            frame_bytes_list=[fp["bytes"] for fp in frame_previews],
                            audio_mp3_bytes=audio_mp3_bytes,
                        )
                    except ConfigurationRequiredError as exc:
                        config_missing = str(exc)
                    except AssessmentEngineError as exc:
                        ai_error = str(exc)

                    status.update(
                        label="Analysis complete (temporary files cleaned up).",
                        state="complete",
                        expanded=False,
                    )

                st.session_state["analysis_bundle"] = {
                    "video_res": video_res,
                    "audio_res": audio_res,
                    "transcript": transcript,
                    "frame_previews": frame_previews,
                    "audio_mp3_bytes": audio_mp3_bytes,
                    "report": report,
                    "config_missing": config_missing,
                    "ai_error": ai_error,
                }

            except (VideoValidationError, AudioProcessingError, TranscriptionError) as exc:
                st.error(f"Processing error: {exc}")
            except Exception as exc:
                st.error(f"Unexpected error during analysis: {exc}")
            finally:
                # Guarantee zero uploaded media or extracted frames remain on disk
                _cleanup_dir(run_dir)

    if "analysis_bundle" in st.session_state:
        st.divider()
        _render_results(st.session_state["analysis_bundle"], sidebar_cfg)


if __name__ == "__main__":
    main()
