# ClassSense AI — Online Classroom Quality Evaluator

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/UI-Streamlit-FF4B4B.svg)](https://streamlit.io/)
[![Tests](https://img.shields.io/badge/Tests-10%20Passing-brightgreen.svg)](#running-automated-tests)

**ClassSense AI** is an AI-powered multimodal classroom quality evaluation application built for the **Humaniti AI 24-Hour Build Challenge**. It processes recorded online classes for children (`.mp4`, `.mov`, `.avi`, `.mkv`), extracts real visual, acoustic, and speech signals across the entire lesson, and classifies teaching quality into **Excellent**, **Good**, **Average**, or **Poor** with timestamped, evidence-based explanations.

---

## Key Features

- **Full-Lesson Video & Visibility Analysis (`OpenCV`):** Samples frames across Introduction, Early-Mid, Middle, Late-Mid, and Conclusion; detects teacher face visibility ratio, low-light conditions, blank/camera-off intervals, and visual screen-share activity.
- **Acoustic & Delivery Telemetry (`FFmpeg` + `NumPy`):** Extracts 16 kHz mono WAV audio, measures speech-active ratio per lesson phase, dBFS dynamic variation, estimated SNR, and significant pauses (distinguishing student wait-time from sustained dead air).
- **Fast Local Speech Transcription (`OpenAI Whisper`):** Runs locally on-device (default `tiny`, with 5-window balanced timeline sampling for long recordings so 40–60 min classes transcribe in ~20–35s on CPU while preserving exact `[MM:SS - MM:SS]` timestamps).
- **Multimodal AI Reasoning (`Gemini` / `OpenAI` / `Anthropic` / `Ollama`):** Evaluates representative frames, timestamped transcript, acoustic telemetry, and optional compressed mono MP3 audio (`24 kbps`), with automatic `503`/`429` backoff retries, Gemini fallback (`gemini-3-flash-preview`), and an instant in-memory retry button.
- **Evidence Hygiene & Telemetry Guardrails:** Strictly separates **Observed Evidence**, **Inferred Observations**, and **Unavailable Evidence**, and enforces deterministic telemetry guardrails to prevent cherry-picking bias when full-class speech or visibility is severely lacking.
- **Exportable Reports:** Download clean **Markdown** and structured **JSON** evaluation reports (never exporting raw media).

---

## System Architecture

```text
Uploaded Video (.mp4 / .mov / .avi / .mkv)
   │
   ├──► video_processor.py   ──► OpenCV metadata, full-timeline frame sampling (Intro -> Conclusion),
   │                             Haar face/visibility detection, low-light & camera-off checks
   │
   ├──► audio_processor.py   ──► FFmpeg 16 kHz WAV extraction, phase speech ratios, dBFS energy,
   │                             SNR, pause detection, optional 24 kbps MP3 for multimodal audio
   │
   ├──► transcription.py     ──► Local Whisper STT (on-device audio; balanced 5-window or full mode)
   │                             Timestamped segments [MM:SS - MM:SS], WPM, question utterance count
   │
   ├──► prompts.py           ──► Structured multimodal rubric prompt enforcing observed vs.
   │                             inferred vs. unavailable evidence + full-lesson telemetry checks
   │
   ├──► assessment_engine.py ──► Permitted AI backend (Gemini / OpenAI / Anthropic / Ollama)
   │                             Retry/fallback handling + strict Pydantic JSON validation
   │
   └──► scoring.py           ──► Telemetry guardrails + deterministic 10-dimension weighted scoring
                                 -> Classification: Excellent / Good / Average / Poor
```

---

## Project Structure

```text
ClassSense-AI/
├── app.py                   # Streamlit dashboard, upload validation, instant retry, report export
├── assessment_engine.py     # Multimodal AI providers, authorization gate, retries & JSON parsing
├── audio_processor.py       # FFmpeg WAV extraction, acoustic metrics, compressed MP3 export
├── config.py                # Rubric weights, thresholds, provider definitions, .env/secrets loader
├── prompts.py               # Structured evaluation prompt & reference calibration guidance
├── scoring.py               # Pydantic schemas, telemetry guardrails, weighted rubric scoring
├── transcription.py         # Local Whisper STT with full & balanced 5-window timeline sampling
├── video_processor.py       # OpenCV video validation, metadata, frame sampling & face visibility
├── tests/
│   └── test_pipeline.py     # 10 end-to-end automated tests (OpenCV, FFmpeg, Whisper, scoring, UI)
├── .streamlit/
│   └── config.toml          # 500 MB upload ceiling & headless server configuration
├── packages.txt             # System ffmpeg package for Linux / Streamlit Cloud deployments
├── requirements.txt         # Pinned Python dependencies
├── .env.example             # Environment variable template (no real secrets)
├── .gitignore               # Excludes .env, recordings, audio files, and temporary folders
└── README.md
```

---

## Weighted 10-Dimension Rubric

| # | Evaluation Dimension | Weight | Category |
|---|---|---:|---|
| 1 | Topic explanation and teaching effectiveness | 18% | Pedagogy |
| 2 | Student interaction and question asking | 16% | Engagement |
| 3 | Individual attention to students | 14% | Engagement |
| 4 | Communication clarity | 12% | Delivery |
| 5 | Rapport building with students | 10% | Engagement |
| 6 | Teacher energy and pleasant communication | 10% | Delivery |
| 7 | Introduction and conclusion quality | 8% | Structure |
| 8 | Teacher visibility and camera positioning | 5% | Presentation |
| 9 | Homework and follow-up activities | 4% | Structure |
| 10 | Background and visual presentation | 3% | Presentation |

- **Classification Bands:** `Excellent` (≥ 85.0) · `Good` (70.0–84.9) · `Average` (50.0–69.9) · `Poor` (< 50.0)
- **Fairness Design:** Missing homework or an imperfect background (7% combined weight) cannot automatically downgrade an otherwise strong class to `Poor`. Dimensions with genuinely unverifiable evidence are marked `unavailable` and normalized out rather than treated as zeros.

---

## Privacy & Child-Safety Safeguards

- **On-device media extraction & STT:** OpenCV frame sampling, FFmpeg extraction, and Whisper transcription run locally—raw video files are never uploaded to external transcription APIs.
- **Explicit provider permission gate:** External AI providers require either `APPROVED_AI_PROVIDERS` in `.env` / secrets or explicit organiser-permission confirmation in the UI.
- **No mock classifications:** Missing API keys or unapproved providers fail transparently with clear setup guidance instead of returning fake scores.
- **Immediate temporary file cleanup:** All uploaded recordings, WAV/MP3 audio, and extracted frame thumbnails live inside an isolated run directory (`.tmp_processing/`) and are deleted inside a `finally:` block immediately after processing.
- **Repository hygiene:** `.gitignore` blocks `.env`, `.tmp_processing/`, `.mp4/.mov/.avi/.mkv`, and `.wav/.mp3` files.

---

## Local Installation & Running

### 1. Prerequisites
- Python `3.10+` (verified on Python `3.11.9`)
- FFmpeg (bundled automatically via `imageio-ffmpeg`, or system `ffmpeg` on `PATH`)

### 2. Clone & Install
```bash
git clone <your-repo-url>
cd "ClassSense AI"
python -m venv .venv

# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

pip install -r requirements.txt
```

### 3. Configure API Credentials
Copy `.env.example` to `.env` and fill in **only** the AI provider permitted by the challenge organiser:

```bash
cp .env.example .env
```

Example `.env` for Google Gemini:
```env
APPROVED_AI_PROVIDERS=gemini
GEMINI_API_KEY=your_api_key_here
GEMINI_MODEL=gemini-2.5-flash
```

*(Alternatively, select **Local Ollama** with e.g. `llava` for 100% offline evaluation.)*

### 4. Launch the Application
```bash
python -m streamlit run app.py
```
Open `http://localhost:8501` in your browser.

---

## Running Automated Tests

The test suite verifies app boot (`AppTest`), invalid format rejection, real OpenCV/FFmpeg/Whisper end-to-end processing, silent video handling, weighted rubric fairness, unavailable-dimension normalization, provider authorization gates, JSON error handling, balanced window sampling, and telemetry guardrails:

```bash
python -m pytest -v
```

---

## Deployment Guide (Approved Hosting)

### Option A: Streamlit Community Cloud
1. Push this repository to GitHub (verify `.env` and sample videos are **not** committed).
2. In Streamlit Community Cloud, create a new app pointing to `app.py` (uses `requirements.txt`, `packages.txt`, and `.streamlit/config.toml` automatically).
3. Add your permitted credentials in **App Settings → Secrets**:
   ```toml
   APPROVED_AI_PROVIDERS = "gemini"
   GEMINI_API_KEY = "your_api_key_here"
   GEMINI_MODEL = "gemini-2.5-flash"
   ```
4. Set app visibility/access according to challenge confidentiality requirements.

### Option B: Private Container (Hugging Face Spaces / Cloud Run / Render)
Run:
```bash
streamlit run app.py --server.port=8501 --server.address=0.0.0.0
```
Inject `APPROVED_AI_PROVIDERS` and the permitted API key as secret environment variables.

---

## Known Limitations

1. **Sampled Vision vs. Frame-by-Frame Video:** OpenCV inspects sampled frames across the timeline rather than every frame, so brief visual gestures between intervals may not appear.
2. **Haar Cascade Sensitivity:** OpenCV frontal Haar cascades can undercount faces under side angles or partial occlusion; the multimodal vision model inspects the actual representative frames directly to verify visibility.
3. **Single-Channel Audio Diarization:** Standard recordings mix teacher and student voices on one track, so speaker attribution relies on conversational context rather than hardware diarization.
4. **CPU Latency on Full Transcription:** Full-recording Whisper transcription of 45–60 minute classes on CPU is slow; **Balanced 5-Window Sampling** (`tiny`) + **Gemini compressed MP3 audio** resolves this while still evaluating the full recording.
5. **Unobservable Context:** Off-camera student reactions, private chat messages, and external LMS homework remain unverifiable and are explicitly surfaced under **Unavailable Evidence**.

---

## Brief Challenge Summary (< 300 Words)

**Approach & Why:** ClassSense AI evaluates online children's classes by combining local deterministic media extraction with structured multimodal AI reasoning and a weighted 10-dimension rubric. Rather than judging from transcripts or appearance alone, the system samples frames across the entire lesson via OpenCV (measuring face visibility, lighting, and camera-off gaps), computes acoustic speech-activity and energy telemetry via FFmpeg/NumPy, and transcribes speech locally with OpenAI Whisper so raw recordings remain protected. For long 40–60 minute classes on CPU, 5-window balanced Whisper sampling plus lightweight compressed MP3 audio (when Gemini is used) captures both accurate timestamps and vocal tone/energy across the full class.

**What Worked & Key Iterations:** Testing against real 8x8 classes revealed two critical failure modes that we solved iteratively: (1) local `base` Whisper on CPU timed out/lagged on 40+ minute videos, solved via `tiny` + 5-window balanced sampling and compressed MP3 audio attachment; and (2) LLMs cherry-picking 1–2 good moments near the end of an otherwise sparse/camera-off lesson, solved by adding explicit full-lesson telemetry cross-checks and deterministic scoring guardrails in Python. Weighting core pedagogy (~80%) far above homework (4%) and background (3%) also prevents minor omissions from unfairly causing a *Poor* rating.

**Main Limitations:** Frame sampling can miss brief visual events between intervals; mixed single-channel audio limits speaker separation; and unrecorded events (such as off-screen students or private chat) cannot be verified and are explicitly reported as unavailable evidence.
