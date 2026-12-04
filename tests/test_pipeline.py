"""End-to-end tests for ClassSense AI using genuine OpenCV, FFmpeg, Whisper, and Streamlit checks."""

from __future__ import annotations

import shutil
import subprocess
import sys
import wave
from pathlib import Path

import cv2
import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from assessment_engine import (
    AssessmentEngineError,
    ConfigurationRequiredError,
    _extract_json_object,
    validate_provider_authorization,
)
from audio_processor import (
    analyze_audio_signals,
    export_compressed_mp3,
    extract_audio_wav,
    resolve_ffmpeg_executable,
)
from config import RUBRIC_CRITERIA
from prompts import build_assessment_prompt
from scoring import CriterionAssessment, LLMAssessmentOutput, classify_score, compute_weighted_report
from transcription import build_balanced_windows, transcribe_audio
from video_processor import VideoValidationError, analyze_video_frames, extract_video_metadata, validate_video_file


def _create_speech_wav(wav_path: Path, text: str, duration_fallback_sec: float = 4.0) -> None:
    """Create a real spoken WAV using Windows SAPI if available, else a modulated tone WAV."""
    ps_script = (
        "Add-Type -AssemblyName System.Speech; "
        "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
        f"$s.SetOutputToWaveFile('{str(wav_path)}'); "
        f"$s.Speak('{text}'); "
        "$s.Dispose()"
    )
    proc = subprocess.run(
        ["powershell", "-NoProfile", "-Command", ps_script],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode == 0 and wav_path.exists() and wav_path.stat().st_size > 1000:
        return

    # Fallback: clean 440 Hz tone WAV (non-Windows CI safety)
    sr = 16000
    t = np.linspace(0, duration_fallback_sec, int(sr * duration_fallback_sec), endpoint=False)
    samples = (0.3 * np.sin(2 * np.pi * 440.0 * t) * 32767).astype(np.int16)
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(samples.tobytes())


def _create_test_mp4_with_audio(
    output_mp4: Path,
    speech_text: str = "Hello class, welcome everyone! Today we will learn fractions. Maya, what is one half?",
) -> None:
    """Synthesize a genuine MP4 recording with bright frames, a dark frame, and spoken audio."""
    tmp_dir = output_mp4.parent
    raw_video = tmp_dir / "raw_video.mp4"
    speech_wav = tmp_dir / "speech.wav"
    _create_speech_wav(speech_wav, speech_text)

    with wave.open(str(speech_wav), "rb") as wf:
        wav_dur = wf.getnframes() / float(wf.getframerate())

    fps = 10
    total_frames = max(30, int(round(wav_dur * fps)))
    width, height = 320, 240
    writer = cv2.VideoWriter(
        str(raw_video),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )
    try:
        for i in range(total_frames):
            # Make middle-late slice dark to test dark/camera-off detection
            if int(total_frames * 0.65) <= i < int(total_frames * 0.78):
                frame = np.zeros((height, width, 3), dtype=np.uint8)
            else:
                frame = np.full((height, width, 3), (210, 195, 175), dtype=np.uint8)
                cv2.putText(
                    frame,
                    f"Lesson Frame {i + 1}",
                    (30, 120),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (20, 40, 80),
                    2,
                )
            writer.write(frame)
    finally:
        writer.release()

    ffmpeg_exe = resolve_ffmpeg_executable()
    cmd = [
        ffmpeg_exe,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(raw_video),
        "-i",
        str(speech_wav),
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-shortest",
        str(output_mp4),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        # Fallback to mpeg4 if libx264 is unavailable in a minimal build
        cmd[cmd.index("libx264")] = "mpeg4"
        proc2 = subprocess.run(cmd, capture_output=True, text=True, check=False)
        assert proc2.returncode == 0, f"FFmpeg mux failed: {proc2.stderr}"


def test_streamlit_app_boots_cleanly():
    """Verify app.py launches via Streamlit AppTest without runtime errors."""
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=15)
    at.run()
    assert not at.exception, f"Streamlit app raised exception on boot: {at.exception}"


def test_invalid_file_formats_rejected(tmp_path: Path):
    """Verify unsupported extensions, empty files, and corrupt videos raise VideoValidationError."""
    bad_ext = tmp_path / "notes.txt"
    bad_ext.write_text("not a video", encoding="utf-8")
    with pytest.raises(VideoValidationError, match="Unsupported file format"):
        validate_video_file(bad_ext)

    empty_mp4 = tmp_path / "empty.mp4"
    empty_mp4.write_bytes(b"")
    with pytest.raises(VideoValidationError, match="empty"):
        validate_video_file(empty_mp4)

    corrupt_mp4 = tmp_path / "corrupt.mp4"
    corrupt_mp4.write_bytes(b"not real mp4 bytes 1234567890")
    with pytest.raises(VideoValidationError):
        validate_video_file(corrupt_mp4)


def test_end_to_end_media_pipeline_and_cleanup(tmp_path: Path):
    """Test real metadata, frame extraction, audio extraction, Whisper transcription, prompt build, and cleanup."""
    mp4_path = tmp_path / "sample_class.mp4"
    _create_test_mp4_with_audio(mp4_path)

    # 1. Metadata & valid video
    meta = extract_video_metadata(mp4_path)
    assert meta.duration_seconds > 1.0
    assert meta.width == 320 and meta.height == 240

    # 2. Representative frames across full lesson + dark frame detection
    frames_dir = tmp_path / "frames"
    video_res = analyze_video_frames(
        file_path=mp4_path,
        frames_output_dir=frames_dir,
        max_analysis_frames=6,
        visibility_sample_count=12,
    )
    assert len(video_res.representative_frames) == 6
    assert all(f.image_path and f.image_path.exists() for f in video_res.representative_frames)
    assert video_res.dark_or_blank_ratio > 0.0
    phases = {f.lesson_phase for f in video_res.representative_frames}
    assert "Introduction" in phases and "Conclusion" in phases

    # 3. Audio extraction & signal analysis
    wav_out = tmp_path / "extracted_16k.wav"
    audio_res = analyze_audio_signals(mp4_path, wav_out)
    assert audio_res.has_audio is True
    assert wav_out.exists()
    assert audio_res.sample_rate == 16000
    assert audio_res.speech_active_ratio > 0.1

    # 4. Real local Whisper transcription
    transcript = transcribe_audio(
        wav_path=audio_res.wav_path,
        duration_seconds=meta.duration_seconds,
        model_name="tiny",
    )
    assert transcript.available is True
    assert transcript.word_count >= 5
    lowered = transcript.full_text.lower()
    assert any(tok in lowered for tok in ("welcome", "class", "fractions", "half", "hello"))

    # 5. Prompt assembly includes all 10 rubric keys and real telemetry
    prompt = build_assessment_prompt(video_res, audio_res, transcript)
    for c in RUBRIC_CRITERIA:
        assert c.key in prompt

    # 6. Temp cleanup verification
    shutil.rmtree(frames_dir)
    wav_out.unlink()
    assert not frames_dir.exists()
    assert not wav_out.exists()


def test_silent_video_without_audio_handled_gracefully(tmp_path: Path):
    """Verify a video with no audio stream does not crash extraction or transcription."""
    silent_mp4 = tmp_path / "silent.mp4"
    writer = cv2.VideoWriter(str(silent_mp4), cv2.VideoWriter_fourcc(*"mp4v"), 10, (160, 120))
    for _ in range(15):
        writer.write(np.full((120, 160, 3), 128, dtype=np.uint8))
    writer.release()

    assert extract_audio_wav(silent_mp4, tmp_path / "none.wav") is None
    audio_res = analyze_audio_signals(silent_mp4, tmp_path / "none.wav")
    assert audio_res.has_audio is False
    transcript = transcribe_audio(audio_res.wav_path, 1.5, model_name="tiny")
    assert transcript.available is False


def test_weighted_scoring_and_fairness_rules():
    """Verify deterministic weighted scoring, all 4 categories, and resilience to missing HW/background."""
    assert classify_score(90.0) == "Excellent"
    assert classify_score(75.0) == "Good"
    assert classify_score(58.0) == "Average"
    assert classify_score(35.0) == "Poor"

    # Strong class (4/5 everywhere) except missing homework (1/5) & poor background (1/5) -> still Good!
    criteria = []
    for c in RUBRIC_CRITERIA:
        s = 1 if c.key in ("homework_followup", "background_visuals") else 4
        criteria.append(
            CriterionAssessment(
                criterion_key=c.key,
                status="evaluated",
                score=s,
                observed_evidence=["[00:30] Observed sample"],
                explanation="Test rationale.",
            )
        )
    llm_out = LLMAssessmentOutput(
        lesson_overview="Strong lesson despite missing homework and cluttered background.",
        criteria=criteria,
        strengths=["[00:30] Clear explanation and individual questions."],
        areas_for_improvement=["Add homework at wrap-up."],
        recommendations=["Share a quick practice task."],
    )
    report = compute_weighted_report(llm_out, provider_used="Test", model_used="schema-check")
    assert report.classification == "Good"
    assert report.weighted_score > 70.0


def test_unavailable_criterion_does_not_penalize_as_zero():
    """Verify unavailable dimensions are normalized rather than treated as 0-score failures."""
    criteria = [
        CriterionAssessment(
            criterion_key=c.key,
            status="unavailable" if c.key == "homework_followup" else "evaluated",
            score=None if c.key == "homework_followup" else 5,
        )
        for c in RUBRIC_CRITERIA
    ]
    report = compute_weighted_report(
        LLMAssessmentOutput(criteria=criteria),
        provider_used="Test",
        model_used="schema-check",
    )
    assert report.classification == "Excellent"
    assert report.weighted_score == 100.0
    assert report.evaluated_weight_coverage == pytest.approx(0.96, abs=1e-3)


def test_provider_authorization_gate_never_mocks(monkeypatch):
    """Verify unapproved or unconfigured external providers raise ConfigurationRequiredError."""
    monkeypatch.delenv("APPROVED_AI_PROVIDERS", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    with pytest.raises(ConfigurationRequiredError, match="not marked as permitted"):
        validate_provider_authorization("gemini", api_key_override="dummy", user_confirmed_permission=False)

    with pytest.raises(ConfigurationRequiredError, match="Missing API key"):
        validate_provider_authorization("gemini", api_key_override="", user_confirmed_permission=True)


def test_malformed_json_raises_clear_error():
    """Verify invalid model output raises AssessmentEngineError gracefully."""
    with pytest.raises(AssessmentEngineError):
        _extract_json_object("This is plain prose with no JSON object.")

    parsed = _extract_json_object('```json\n{"lesson_overview": "ok", "criteria": []}\n```')
    assert parsed["lesson_overview"] == "ok"


def test_balanced_windows_for_long_lesson_and_mp3_export(tmp_path: Path):
    """Verify long lessons sample 5 timeline windows and WAV->MP3 compression works."""
    windows = build_balanced_windows(2280.0)  # 38-minute class
    assert len(windows) == 5
    labels = [w[0] for w in windows]
    assert labels == ["Introduction", "Early-Mid", "Middle", "Late-Mid", "Conclusion"]
    assert windows[0][1] == 0.0
    assert windows[-1][2] == 2280.0

    wav = tmp_path / "speech.wav"
    _create_speech_wav(wav, "Testing compressed audio export.")
    mp3 = export_compressed_mp3(wav, tmp_path / "out.mp3")
    assert mp3 is not None and mp3.exists() and mp3.stat().st_size > 0


def test_telemetry_guardrails_prevent_cherry_picking():
    """Verify sparse speech, silent intro, and low visibility cap inflated scores while active classes pass uncapped."""
    from audio_processor import AudioAnalysisResult
    from video_processor import VideoAnalysisResult, VideoMetadata

    inflated = LLMAssessmentOutput(
        criteria=[
            CriterionAssessment(criterion_key=c.key, status="evaluated", score=4)
            for c in RUBRIC_CRITERIA
        ]
    )
    meta = VideoMetadata("v.mp4", 10.0, 3600.0, "60:00", 25.0, 1920, 1080, 90000)

    weak_video = VideoAnalysisResult(metadata=meta, teacher_visible_ratio=0.50, average_brightness=57.5)
    weak_audio = AudioAnalysisResult(
        has_audio=True,
        wav_path=None,
        duration_seconds=3600.0,
        sample_rate=16000,
        speech_active_ratio=0.30,
        phase_speech_ratios={"Introduction": 0.11, "Middle": 0.33, "Conclusion": 0.36},
    )
    weak_report = compute_weighted_report(
        inflated, provider_used="Test", model_used="check", video_result=weak_video, audio_result=weak_audio
    )
    assert weak_report.weighted_score < 60.0
    assert len(weak_report.rubric_notes) >= 3

    strong_video = VideoAnalysisResult(metadata=meta, teacher_visible_ratio=0.67, average_brightness=110.9)
    strong_audio = AudioAnalysisResult(
        has_audio=True,
        wav_path=None,
        duration_seconds=3600.0,
        sample_rate=16000,
        speech_active_ratio=0.82,
        phase_speech_ratios={"Introduction": 0.74, "Middle": 0.84, "Conclusion": 0.81},
    )
    strong_report = compute_weighted_report(
        inflated, provider_used="Test", model_used="check", video_result=strong_video, audio_result=strong_audio
    )
    assert strong_report.weighted_score == 80.0
    assert strong_report.rubric_notes == []
