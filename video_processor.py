"""Video validation, metadata extraction, frame sampling, and CV visibility analysis."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

import cv2
import numpy as np

from config import (
    DEFAULT_MAX_ANALYSIS_FRAMES,
    DEFAULT_VISIBILITY_SAMPLE_COUNT,
    MAX_UPLOAD_MB,
    SUPPORTED_VIDEO_EXTENSIONS,
)


class VideoValidationError(ValueError):
    """Raised when an uploaded file fails format, size, or readability validation."""


@dataclass
class VideoMetadata:
    """Basic technical metadata extracted from a class recording."""

    filename: str
    file_size_mb: float
    duration_seconds: float
    duration_formatted: str
    fps: float
    width: int
    height: int
    frame_count: int


@dataclass
class FrameSample:
    """Single sampled video frame with OpenCV visual telemetry."""

    timestamp_seconds: float
    timestamp_formatted: str
    lesson_phase: str
    image_path: Optional[Path]
    face_detected: bool
    face_count: int
    largest_face_area_ratio: float
    mean_brightness: float
    sharpness_score: float
    is_dark_or_blank: bool


@dataclass
class VideoAnalysisResult:
    """Aggregated visual analysis across the full recording timeline."""

    metadata: VideoMetadata
    sampled_frames: List[FrameSample] = field(default_factory=list)
    representative_frames: List[FrameSample] = field(default_factory=list)
    teacher_visible_ratio: float = 0.0
    dark_or_blank_ratio: float = 0.0
    low_light_ratio: float = 0.0
    average_brightness: float = 0.0
    visual_change_score: float = 0.0
    camera_off_timestamps: List[str] = field(default_factory=list)
    low_light_timestamps: List[str] = field(default_factory=list)
    visual_summary: str = ""


def format_timestamp(seconds: float) -> str:
    """Format seconds as MM:SS (or HH:MM:SS for recordings >= 1 hour)."""
    total = max(0, int(round(seconds)))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    if hours > 0:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def _classify_lesson_phase(progress_ratio: float) -> str:
    """Map normalized lesson position [0, 1] to a pedagogical segment label."""
    if progress_ratio < 0.15:
        return "Introduction"
    if progress_ratio < 0.45:
        return "Early-Mid"
    if progress_ratio < 0.70:
        return "Middle"
    if progress_ratio < 0.85:
        return "Late-Mid"
    return "Conclusion"


def validate_video_file(file_path: Path, max_upload_mb: int = MAX_UPLOAD_MB) -> None:
    """Validate extension, non-empty size, size ceiling, and OpenCV readability."""
    if not file_path.exists() or not file_path.is_file():
        raise VideoValidationError("Uploaded video file could not be found on disk.")

    ext = file_path.suffix.lower()
    if ext not in SUPPORTED_VIDEO_EXTENSIONS:
        allowed = ", ".join(SUPPORTED_VIDEO_EXTENSIONS)
        raise VideoValidationError(
            f"Unsupported file format '{ext or 'unknown'}'. Allowed formats: {allowed}."
        )

    size_bytes = file_path.stat().st_size
    if size_bytes <= 0:
        raise VideoValidationError("The uploaded file is empty (0 bytes).")

    size_mb = size_bytes / (1024 * 1024)
    if size_mb > max_upload_mb:
        raise VideoValidationError(
            f"File size ({size_mb:.1f} MB) exceeds the {max_upload_mb} MB limit."
        )

    cap = cv2.VideoCapture(str(file_path))
    try:
        if not cap.isOpened():
            raise VideoValidationError(
                "Could not decode video stream. The file may be corrupted or use an unsupported codec."
            )
        ret, _ = cap.read()
        if not ret:
            raise VideoValidationError("Video file opened but contains no readable frames.")
    finally:
        cap.release()


def extract_video_metadata(file_path: Path) -> VideoMetadata:
    """Extract duration, FPS, resolution, and frame count using OpenCV."""
    validate_video_file(file_path)
    cap = cv2.VideoCapture(str(file_path))
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)

        if fps > 0 and frame_count > 0:
            duration_seconds = frame_count / fps
        else:
            # Fallback: seek to end if container metadata lacks FPS/frame count
            cap.set(cv2.CAP_PROP_POS_AVI_RATIO, 1.0)
            pos_msec = float(cap.get(cv2.CAP_PROP_POS_MSEC) or 0.0)
            duration_seconds = pos_msec / 1000.0 if pos_msec > 0 else 0.0
            fps = fps if fps > 0 else 25.0
            frame_count = frame_count if frame_count > 0 else max(1, int(duration_seconds * fps))

        size_mb = file_path.stat().st_size / (1024 * 1024)
        return VideoMetadata(
            filename=file_path.name,
            file_size_mb=round(size_mb, 2),
            duration_seconds=round(duration_seconds, 2),
            duration_formatted=format_timestamp(duration_seconds),
            fps=round(fps, 2),
            width=width,
            height=height,
            frame_count=frame_count,
        )
    finally:
        cap.release()


def _load_face_detector() -> Optional[object]:
    """Load OpenCV Haar frontal face cascade if available."""
    if not hasattr(cv2, "CascadeClassifier"):
        return None
    cascade_dir = getattr(getattr(cv2, "data", None), "haarcascades", "")
    if not cascade_dir:
        return None
    cascade_path = Path(cascade_dir) / "haarcascade_frontalface_default.xml"
    if not cascade_path.exists():
        return None
    detector = cv2.CascadeClassifier(str(cascade_path))
    return None if detector.empty() else detector


def _resize_for_multimodal(frame: np.ndarray, max_width: int = 960) -> np.ndarray:
    """Downscale frame proportionally for clean UI display and multimodal API limits."""
    h, w = frame.shape[:2]
    if w <= max_width or w == 0:
        return frame
    scale = max_width / float(w)
    new_size = (max_width, max(1, int(round(h * scale))))
    return cv2.resize(frame, new_size, interpolation=cv2.INTER_AREA)


def _select_representative_indices(samples: List[FrameSample], max_frames: int) -> List[int]:
    """Pick evenly distributed indices covering intro, body, and conclusion, plus edge events."""
    n = len(samples)
    if n <= max_frames:
        return list(range(n))

    # Evenly spaced backbone covering start -> end
    selected = {int(round(i * (n - 1) / (max_frames - 1))) for i in range(max_frames)}

    # Ensure at least one dark/camera-off frame is included if present (for evidence)
    for idx, s in enumerate(samples):
        if len(selected) >= max_frames:
            break
        if s.is_dark_or_blank:
            selected.add(idx)

    return sorted(selected)[:max_frames]


def analyze_video_frames(
    file_path: Path,
    frames_output_dir: Path,
    max_analysis_frames: int = DEFAULT_MAX_ANALYSIS_FRAMES,
    visibility_sample_count: int = DEFAULT_VISIBILITY_SAMPLE_COUNT,
) -> VideoAnalysisResult:
    """Sample frames across the entire lesson and compute OpenCV visibility & lighting signals."""
    metadata = extract_video_metadata(file_path)
    frames_output_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(file_path))
    detector = _load_face_detector()

    sampled_frames: List[FrameSample] = []
    raw_frames: List[np.ndarray] = []
    prev_gray_small: Optional[np.ndarray] = None
    frame_diffs: List[float] = []

    try:
        total_frames = max(1, metadata.frame_count)
        sample_total = min(max(4, visibility_sample_count), total_frames)

        # Sample from 1% to 98% of timeline so intro and closing wrap-up are always captured
        if sample_total == 1:
            target_indices = [0]
        else:
            start_idx = min(total_frames - 1, max(0, int(total_frames * 0.01)))
            end_idx = max(start_idx, int(total_frames * 0.98))
            target_indices = sorted(
                {
                    int(round(start_idx + i * (end_idx - start_idx) / (sample_total - 1)))
                    for i in range(sample_total)
                }
            )

        for frame_idx in target_indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ret, frame = cap.read()
            if not ret or frame is None:
                continue

            progress = frame_idx / float(max(1, total_frames - 1))
            timestamp_sec = (
                frame_idx / metadata.fps
                if metadata.fps > 0
                else progress * metadata.duration_seconds
            )
            ts_str = format_timestamp(timestamp_sec)
            phase = _classify_lesson_phase(progress)

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            mean_brightness = float(np.mean(gray))
            std_brightness = float(np.std(gray))
            sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
            is_dark_or_blank = mean_brightness < 20.0 and std_brightness < 12.0

            # Measure visual activity across consecutive sampled frames
            gray_small = cv2.resize(gray, (160, 90), interpolation=cv2.INTER_AREA)
            if prev_gray_small is not None:
                diff = float(np.mean(cv2.absdiff(gray_small, prev_gray_small)) / 255.0)
                frame_diffs.append(diff)
            prev_gray_small = gray_small

            # Face / visibility detection (teacher or active camera participants)
            face_count = 0
            largest_face_ratio = 0.0
            if detector is not None and not is_dark_or_blank:
                # Upscale very small frames slightly or equalize histogram for better low-light recall
                eq_gray = cv2.equalizeHist(gray)
                faces = detector.detectMultiScale(
                    eq_gray,
                    scaleFactor=1.1,
                    minNeighbors=4,
                    minSize=(28, 28),
                )
                face_count = len(faces)
                if face_count > 0:
                    frame_area = float(gray.shape[0] * gray.shape[1])
                    largest_face_ratio = max(
                        (w * h) / frame_area for (_, _, w, h) in faces
                    )

            sampled_frames.append(
                FrameSample(
                    timestamp_seconds=round(timestamp_sec, 2),
                    timestamp_formatted=ts_str,
                    lesson_phase=phase,
                    image_path=None,
                    face_detected=face_count > 0,
                    face_count=face_count,
                    largest_face_area_ratio=round(largest_face_ratio, 4),
                    mean_brightness=round(mean_brightness, 1),
                    sharpness_score=round(sharpness, 1),
                    is_dark_or_blank=is_dark_or_blank,
                )
            )
            raw_frames.append(frame)

    finally:
        cap.release()

    if not sampled_frames:
        raise VideoValidationError("Unable to sample any readable frames from the video.")

    rep_indices = _select_representative_indices(sampled_frames, max_analysis_frames)
    representative_frames: List[FrameSample] = []

    for order_idx, idx in enumerate(rep_indices):
        sample = sampled_frames[idx]
        resized = _resize_for_multimodal(raw_frames[idx])
        img_name = f"frame_{order_idx + 1:02d}_{sample.timestamp_formatted.replace(':', '-')}.jpg"
        img_path = frames_output_dir / img_name
        cv2.imwrite(str(img_path), resized, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        sample.image_path = img_path
        representative_frames.append(sample)

    total_sampled = len(sampled_frames)
    faces_visible = sum(1 for s in sampled_frames if s.face_detected)
    dark_frames = [s for s in sampled_frames if s.is_dark_or_blank]
    low_light_frames = [s for s in sampled_frames if not s.is_dark_or_blank and s.mean_brightness < 65.0]

    teacher_visible_ratio = round(faces_visible / total_sampled, 3)
    dark_ratio = round(len(dark_frames) / total_sampled, 3)
    low_light_ratio = round(len(low_light_frames) / total_sampled, 3)
    avg_brightness = round(sum(s.mean_brightness for s in sampled_frames) / total_sampled, 1)
    visual_change = round(sum(frame_diffs) / max(1, len(frame_diffs)), 4)

    summary_parts = [
        f"Sampled {total_sampled} frames across {metadata.duration_formatted} "
        f"({metadata.width}x{metadata.height} @ {metadata.fps} fps).",
        f"Face detected in {faces_visible}/{total_sampled} samples ({teacher_visible_ratio * 100:.0f}%).",
        f"Mean brightness: {avg_brightness}/255.",
    ]
    if dark_frames:
        ts_list = ", ".join(s.timestamp_formatted for s in dark_frames[:6])
        summary_parts.append(f"Dark/blank or camera-off frames detected at: {ts_list}.")
    if low_light_frames:
        ts_list = ", ".join(s.timestamp_formatted for s in low_light_frames[:6])
        summary_parts.append(f"Low-light frames (<65/255 luma) observed at: {ts_list}.")
    if math.isclose(visual_change, 0.0, abs_tol=0.002):
        summary_parts.append("Very low frame-to-frame visual change (mostly static screen).")

    return VideoAnalysisResult(
        metadata=metadata,
        sampled_frames=sampled_frames,
        representative_frames=representative_frames,
        teacher_visible_ratio=teacher_visible_ratio,
        dark_or_blank_ratio=dark_ratio,
        low_light_ratio=low_light_ratio,
        average_brightness=avg_brightness,
        visual_change_score=visual_change,
        camera_off_timestamps=[s.timestamp_formatted for s in dark_frames],
        low_light_timestamps=[s.timestamp_formatted for s in low_light_frames],
        visual_summary=" ".join(summary_parts),
    )
