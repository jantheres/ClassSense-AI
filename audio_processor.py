"""FFmpeg audio extraction and acoustic communication signal analysis."""

from __future__ import annotations

import math
import shutil
import subprocess
import wave
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from video_processor import format_timestamp


class AudioProcessingError(RuntimeError):
    """Raised when FFmpeg fails unexpectedly during audio processing."""


@dataclass
class PauseSegment:
    """Contiguous low-energy / silence segment in the recording."""

    start_formatted: str
    end_formatted: str
    duration_seconds: float


@dataclass
class AudioAnalysisResult:
    """Acoustic telemetry extracted from the class recording audio stream."""

    has_audio: bool
    wav_path: Optional[Path]
    duration_seconds: float
    sample_rate: int
    speech_active_ratio: float = 0.0
    silence_ratio: float = 1.0
    energy_mean_db: float = -60.0
    energy_std_db: float = 0.0
    dynamic_range_db: float = 0.0
    estimated_snr_db: float = 0.0
    clipping_ratio: float = 0.0
    significant_pauses: List[PauseSegment] = field(default_factory=list)
    phase_speech_ratios: Dict[str, float] = field(default_factory=dict)
    audio_summary: str = ""


def resolve_ffmpeg_executable() -> str:
    """Locate FFmpeg via system PATH or imageio-ffmpeg bundled binary."""
    system_ffmpeg = shutil.which("ffmpeg")
    if system_ffmpeg:
        return system_ffmpeg

    try:
        import imageio_ffmpeg

        bundled = imageio_ffmpeg.get_ffmpeg_exe()
        if bundled and Path(bundled).exists():
            return bundled
    except Exception:
        pass

    raise AudioProcessingError(
        "FFmpeg executable not found. Install FFmpeg or `imageio-ffmpeg`."
    )


def _probe_audio_stream(video_path: Path, ffmpeg_exe: str) -> bool:
    """Check whether the video container contains an audio stream."""
    proc = subprocess.run(
        [ffmpeg_exe, "-hide_banner", "-i", str(video_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    stderr = proc.stderr or ""
    return "Audio:" in stderr


def extract_audio_wav(
    video_path: Path,
    output_wav_path: Path,
    sample_rate: int = 16000,
) -> Optional[Path]:
    """Extract 16 kHz mono 16-bit PCM WAV from a video file. Returns None if no audio track."""
    ffmpeg_exe = resolve_ffmpeg_executable()
    if not _probe_audio_stream(video_path, ffmpeg_exe):
        return None

    output_wav_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ffmpeg_exe,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(video_path),
        "-vn",
        "-ac",
        "1",
        "-ar",
        str(sample_rate),
        "-acodec",
        "pcm_s16le",
        str(output_wav_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0 or not output_wav_path.exists() or output_wav_path.stat().st_size == 0:
        err_msg = (proc.stderr or "").strip() or "Unknown FFmpeg error"
        raise AudioProcessingError(f"Audio extraction failed: {err_msg}")

    return output_wav_path


def analyze_audio_signals(
    video_path: Path,
    output_wav_path: Path,
    sample_rate: int = 16000,
) -> AudioAnalysisResult:
    """Extract audio and compute energy, dynamic range, SNR, pauses, and phase coverage."""
    wav_path = extract_audio_wav(video_path, output_wav_path, sample_rate=sample_rate)
    if wav_path is None:
        return AudioAnalysisResult(
            has_audio=False,
            wav_path=None,
            duration_seconds=0.0,
            sample_rate=sample_rate,
            audio_summary="No audio stream found in the uploaded recording.",
        )

    with wave.open(str(wav_path), "rb") as wf:
        sr = wf.getframerate()
        n_frames = wf.getnframes()
        raw_bytes = wf.readframes(n_frames)

    if n_frames == 0:
        return AudioAnalysisResult(
            has_audio=False,
            wav_path=wav_path,
            duration_seconds=0.0,
            sample_rate=sr,
            audio_summary="Audio stream exists but contains 0 samples.",
        )

    samples = np.frombuffer(raw_bytes, dtype=np.int16).astype(np.float32) / 32768.0
    duration_seconds = len(samples) / float(sr)

    clipping_ratio = float(np.mean(np.abs(samples) >= 0.99))

    # 0.5-second non-overlapping analysis windows
    win_size = max(1, int(sr * 0.5))
    trimmed_len = (len(samples) // win_size) * win_size
    if trimmed_len == 0:
        rms_windows = np.array([float(np.sqrt(np.mean(samples**2)) + 1e-9)])
    else:
        framed = samples[:trimmed_len].reshape(-1, win_size)
        rms_windows = np.sqrt(np.mean(framed**2, axis=1)) + 1e-9

    db_windows = 20.0 * np.log10(rms_windows)

    # Adaptive voice-activity threshold: 10 dB above 15th-percentile noise floor, bounded
    noise_floor_db = float(np.percentile(db_windows, 15))
    speech_thresh_db = max(-48.0, min(-22.0, noise_floor_db + 8.0))

    active_mask = db_windows > speech_thresh_db
    speech_active_ratio = float(np.mean(active_mask))
    silence_ratio = 1.0 - speech_active_ratio

    active_db = db_windows[active_mask] if np.any(active_mask) else db_windows
    energy_mean_db = float(np.mean(active_db))
    energy_std_db = float(np.std(active_db))
    dynamic_range_db = float(np.percentile(db_windows, 95) - np.percentile(db_windows, 10))
    estimated_snr_db = max(0.0, float(np.percentile(db_windows, 90) - noise_floor_db))

    # Identify contiguous pauses >= 3.0 seconds (reported neutrally; could be wait-time)
    significant_pauses: List[PauseSegment] = []
    win_dur = win_size / float(sr)
    pause_start_idx: Optional[int] = None
    for idx, is_active in enumerate(active_mask):
        if not is_active and pause_start_idx is None:
            pause_start_idx = idx
        elif is_active and pause_start_idx is not None:
            pause_dur = (idx - pause_start_idx) * win_dur
            if pause_dur >= 3.0:
                significant_pauses.append(
                    PauseSegment(
                        start_formatted=format_timestamp(pause_start_idx * win_dur),
                        end_formatted=format_timestamp(idx * win_dur),
                        duration_seconds=round(pause_dur, 1),
                    )
                )
            pause_start_idx = None
    if pause_start_idx is not None:
        pause_dur = (len(active_mask) - pause_start_idx) * win_dur
        if pause_dur >= 3.0:
            significant_pauses.append(
                PauseSegment(
                    start_formatted=format_timestamp(pause_start_idx * win_dur),
                    end_formatted=format_timestamp(len(active_mask) * win_dur),
                    duration_seconds=round(pause_dur, 1),
                )
            )

    # Phase breakdown: Introduction (0-15%), Middle (15-85%), Conclusion (85-100%)
    n_win = len(active_mask)
    i1 = max(1, int(n_win * 0.15))
    i2 = max(i1 + 1, int(n_win * 0.85))
    phase_speech_ratios = {
        "Introduction": round(float(np.mean(active_mask[:i1])), 3),
        "Middle": round(float(np.mean(active_mask[i1:i2])), 3),
        "Conclusion": round(float(np.mean(active_mask[i2:])) if i2 < n_win else float(active_mask[-1]), 3),
    }

    summary = (
        f"Audio duration {format_timestamp(duration_seconds)} @ {sr} Hz. "
        f"Speech-active ratio: {speech_active_ratio * 100:.0f}% "
        f"(Intro {phase_speech_ratios['Introduction'] * 100:.0f}%, "
        f"Middle {phase_speech_ratios['Middle'] * 100:.0f}%, "
        f"Conclusion {phase_speech_ratios['Conclusion'] * 100:.0f}%). "
        f"Active level: {energy_mean_db:.1f} dBFS (variation std: {energy_std_db:.1f} dB, "
        f"estimated SNR: {estimated_snr_db:.1f} dB). "
        f"Notable pauses (>=3s): {len(significant_pauses)} (note: pauses may reflect student wait-time or problem solving)."
    )

    return AudioAnalysisResult(
        has_audio=True,
        wav_path=wav_path,
        duration_seconds=round(duration_seconds, 2),
        sample_rate=sr,
        speech_active_ratio=round(speech_active_ratio, 3),
        silence_ratio=round(silence_ratio, 3),
        energy_mean_db=round(energy_mean_db, 1),
        energy_std_db=round(energy_std_db, 1),
        dynamic_range_db=round(dynamic_range_db, 1),
        estimated_snr_db=round(estimated_snr_db, 1),
        clipping_ratio=round(clipping_ratio, 5),
        significant_pauses=significant_pauses,
        phase_speech_ratios=phase_speech_ratios,
        audio_summary=summary,
    )


def export_compressed_mp3(
    wav_path: Optional[Path],
    output_mp3_path: Path,
    max_size_mb: float = 15.0,
) -> Optional[Path]:
    """Encode 16 kHz mono WAV to lightweight MP3 for multimodal audio APIs (within inline byte limit)."""
    if wav_path is None or not wav_path.exists():
        return None

    ffmpeg_exe = resolve_ffmpeg_executable()
    output_mp3_path.parent.mkdir(parents=True, exist_ok=True)

    for bitrate in ("24k", "16k"):
        cmd = [
            ffmpeg_exe,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(wav_path),
            "-ac",
            "1",
            "-ar",
            "16000",
            "-b:a",
            bitrate,
            str(output_mp3_path),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode == 0 and output_mp3_path.exists():
            size_mb = output_mp3_path.stat().st_size / (1024 * 1024)
            if size_mb <= max_size_mb:
                return output_mp3_path

    return None
