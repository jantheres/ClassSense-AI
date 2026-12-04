# ClassSense AI — Online Classroom Quality Evaluator

An AI-powered multimodal application built for the **Humaniti AI 24-Hour Build Challenge** to evaluate recorded online classes for children and classify teaching quality as **Excellent**, **Good**, **Average**, or **Poor** with timestamped, evidence-based explanations.

---

## System Architecture

ClassSense AI separates media signal extraction, local transcription, AI reasoning, deterministic weighted scoring, and the Streamlit UI into modular components:

```
Uploaded Video (.mp4/.mov/.avi/.mkv)
   │
   ├──► video_processor.py ──► OpenCV metadata, full-timeline frame sampling (Intro/Mid/End),
   │                           Haar face/visibility detection, brightness & blank/camera-off check
   │
   ├──► audio_processor.py ──► FFmpeg 16kHz mono WAV extraction + acoustic telemetry
   │                           (speech ratio, energy variation, SNR, phase activity, pauses)
   │
   ├──► transcription.py   ──► Local OpenAI Whisper STT (audio stays on-device)
   │                           Timestamped segments [MM:SS - MM:SS], WPM, question count
   │
   ├──► prompts.py         ──► Calibration-aware multimodal prompt enforcing observed vs.
   │                           inferred vs. unavailable evidence separation
   │
   ├──► assessment_engine.py ► Real multimodal AI backend (Gemini / OpenAI / Anthropic / Ollama)
   │                           Strict Pydantic JSON schema validation (never mocks)
   │
   └──► scoring.py         ──► Deterministic weighted rubric calculation (10 dimensions)
                               & classification (Excellent / Good / Average / Poor)
```

---

## Weighted 10-Dimension Rubric

| # | Dimension | Weight | Category |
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

**Scoring Bands:** `Excellent` (≥ 85.0), `Good` (70.0–84.9), `Average` (50.0–69.9), `Poor` (< 50.0).
Missing homework or an imperfect background (7% combined weight) cannot automatically downgrade an otherwise strong class to `Poor`. Unavailable criteria are normalized out rather than treated as automatic zeros, with rubric coverage reported transparently.

---

## Privacy & Child-Safety Safeguards

- **Local-first media processing:** OpenCV frame analysis, FFmpeg audio extraction, and OpenAI Whisper speech-to-text run locally—raw video/audio files are never sent to third-party transcription endpoints.
- **Explicit provider permission gate:** External multimodal AI calls require `APPROVED_AI_PROVIDERS` in `.env` or explicit organiser-permission confirmation in the UI.
- **No mock fallbacks:** Missing API keys or unapproved providers fail cleanly with clear configuration instructions.
- **Automatic cleanup:** Uploaded recordings, WAV audio, and extracted frame thumbnails live in an isolated run folder inside `.tmp_processing/` and are deleted in a `finally:` block immediately after processing.
- **Git safety:** `.gitignore` blocks `.env`, recordings, audio files, and temporary folders.

---

## Local Installation & Running

### 1. Prerequisites
- Python 3.10+ (tested on Python 3.11.9)
- FFmpeg (bundled automatically via `imageio-ffmpeg`, or system `ffmpeg` on `PATH`)

### 2. Setup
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

### 3. Configure Environment Variables
Copy `.env.example` to `.env` and configure ONLY the AI provider permitted by the challenge organiser:

```bash
cp .env.example .env
```

Example `.env` for Google Gemini:
```env
APPROVED_AI_PROVIDERS=gemini
GEMINI_API_KEY=your_api_key_here
GEMINI_MODEL=gemini-2.5-flash
```

Or use **Local Ollama** (`ollama` provider) with e.g. `llava` for 100% offline evaluation.

### 4. Run the Streamlit App
```bash
streamlit run app.py
```

### 5. Run Automated Tests
```bash
pytest -v
```

---

## Deployment Guide (Approved Hosting)

### Option A: Streamlit Community Cloud (Quickest Public Test Link)
1. Push this repository (without `.env` or any recordings) to a GitHub repository.
2. Ensure `packages.txt` (included if needed on Linux: `ffmpeg`) and `requirements.txt` are present.
3. On Streamlit Community Cloud, connect the repo, set main file path to `app.py`, and add your permitted secrets (e.g. `APPROVED_AI_PROVIDERS`, `GEMINI_API_KEY`) under **App Settings → Secrets** (Streamlit maps secrets to env vars or you can set them in `.streamlit/secrets.toml` locally—never commit secrets).
4. Note: Use a **private/unlisted** deployment or password/access gate if required by organiser confidentiality rules.

### Option B: Private Hugging Face Space / Cloud Run / Render (Docker)
- Deploy as a private container running `streamlit run app.py --server.port=8501 --server.address=0.0.0.0` with `APPROVED_AI_PROVIDERS` and the permitted provider key injected as environment secrets.

---

## Limitations

1. **Sampled Vision vs. Continuous Video:** OpenCV analyzes uniformly sampled frames across the full timeline rather than every frame, so brief micro-gestures between sampled timestamps may be missed.
2. **Haar Face Detection Accuracy:** OpenCV Haar cascades can miss faces under extreme side angles, occlusion, or very low resolution; multimodal vision models inspect the actual representative frames to verify teacher presence.
3. **Single-Track Audio Diarization:** Standard 8x8 recordings mix teacher and student audio on one channel; speaker attribution relies on conversational context in the Whisper transcript rather than hardware-separated speaker tracks.
4. **Unobservable Classroom Context:** Private chat messages, off-camera student engagement, or pre/post-recording interactions cannot be verified and are explicitly marked as **Unavailable Evidence**.
5. **Latency on CPU:** Local Whisper (`base`) transcription of long 45–60 minute recordings takes noticeable CPU time compared to short clips.

---

## Brief Challenge Explanation (< 300 Words)

**Approach & Why:** ClassSense AI evaluates online children's classes by combining deterministic local media signal extraction with structured multimodal AI reasoning and a weighted 10-dimension rubric. Rather than judging solely from a transcript or appearance, the pipeline extracts representative frames across the entire lesson (Introduction, Middle, Conclusion) via OpenCV, detects face visibility, lighting, and camera-off gaps, measures acoustic energy variation and pauses via FFmpeg/NumPy, and transcribes speech locally using OpenAI Whisper so children's raw audio never leaves the host for STT. These grounded signals and timestamped frames are evaluated by a multimodal LLM (Gemini/OpenAI/Anthropic/Ollama) using a prompt that strictly separates *observed evidence*, *inferred observations*, and *unavailable evidence*, followed by deterministic Python weighted scoring.

**What Worked & Key Design Choices:** Weighting core pedagogy and student engagement (~80%) well above homework (4%) and background (3%) prevents minor issues like a missing homework slide from unfairly causing a *Poor* rating. Separating Whisper transcription via direct 16 kHz PCM NumPy loading also eliminated system-PATH FFmpeg dependency issues on Windows, and normalizing unavailable dimensions avoids false zeros.

**Main Limitations:** Uniform frame sampling can miss brief visual events between intervals; single-channel audio lacks hardware speaker diarization; long recordings incur CPU transcription latency; and unrecorded events (such as off-camera student engagement or hidden chat) remain unverifiable and are explicitly surfaced as unavailable evidence.
