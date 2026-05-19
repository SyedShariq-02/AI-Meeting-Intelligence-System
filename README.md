# 🎙️ TEYZIX CORE — AI Meeting Intelligence System

> **Transform raw meeting recordings into structured, actionable insights.**
> Transcription runs locally via Whisper. Summarization uses OpenRouter (free models available).

---

## 📋 Table of Contents

1. [Overview](#overview)
2. [Features](#features)
3. [Architecture](#architecture)
4. [Prerequisites](#prerequisites)
5. [Installation — Step by Step](#installation--step-by-step)
6. [Running the Application](#running-the-application)
7. [Getting Your OpenRouter API Key](#getting-your-openrouter-api-key)
8. [Usage Guide](#usage-guide)
9. [Available Free Models](#available-free-models)
10. [Speaker Diarization (Optional)](#speaker-diarization-optional)
11. [Troubleshooting](#troubleshooting)
12. [Project Structure](#project-structure)
13. [Tech Stack](#tech-stack)
14. [FAQ](#faq)

---

## Overview

TEYZIX CORE is an AI pipeline that:

1. **Accepts** audio or video meeting recordings (MP3, MP4, WAV, M4A, OGG, WEBM, MKV, AVI, FLAC)
2. **Transcribes** speech to text using OpenAI Whisper — runs **locally, no API needed**
3. **Optionally diarizes** speakers (who said what) using pyannote.audio
4. **Summarizes** and **extracts action items** via **OpenRouter** (free LLM API)
5. **Exports** a fully structured Markdown report

---

## Features

| Feature | Details |
|---------|---------|
| 🎙️ **Multi-format Upload** | MP3, MP4, WAV, M4A, OGG, WEBM, MKV, AVI, FLAC |
| 🤖 **Whisper Transcription** | Tiny / Base / Small / Medium / Large — runs locally |
| 👥 **Speaker Diarization** | Optional — pyannote.audio with HuggingFace token |
| 📊 **AI Summary** | Structured summary via OpenRouter LLM |
| ✅ **Action Item Extraction** | Task · Assignee · Deadline · Priority · Category |
| 📤 **Markdown Export** | Fully structured `.md` report |
| 🖥️ **Streamlit UI** | Dark-themed, tab-based interface with real-time progress |
| 💸 **Free LLMs** | Free models available on OpenRouter (no billing required) |

---

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                     Streamlit Frontend (app.py)                 │
│                                                                 │
│  ┌──────────┐   ┌────────────────┐   ┌──────────────────────┐  │
│  │  Upload  │──▶│ Whisper (local)│──▶│  OpenRouter LLM API  │  │
│  │  File    │   │  Transcription │   │  Summary + Actions   │  │
│  └──────────┘   └────────────────┘   └──────────────────────┘  │
│                        │ optional             │                 │
│                 ┌──────▼──────┐      ┌────────▼───────┐        │
│                 │  pyannote   │      │ Markdown Export │        │
│                 │ Diarization │      └────────────────┘        │
│                 └─────────────┘                                 │
└─────────────────────────────────────────────────────────────────┘

modules/
  transcriber.py   — Whisper speech-to-text (local)
  diarizer.py      — pyannote speaker diarization (optional)
  llm_processor.py — OpenRouter API: summary + action items
  exporter.py      — Markdown report builder
  utils.py         — File I/O, ffmpeg extraction, helpers
```

---

## Prerequisites

### 1. Python 3.10+
```bash
python --version    # must be 3.10 or higher
```

### 2. ffmpeg
Required to extract audio from video files.

**Linux (Ubuntu/Debian):**
```bash
sudo apt update && sudo apt install ffmpeg -y
```

**macOS:**
```bash
brew install ffmpeg
```

**Windows:**
Download from https://ffmpeg.org/download.html and add `ffmpeg.exe` to your PATH.

Verify:
```bash
ffmpeg -version
```

### 3. OpenRouter Account (free)
Sign up at **https://openrouter.ai** and generate a free API key.
No credit card required for free models.

---

## Installation — Step by Step

### Step 1 — Get the project files
Place all project files in a folder, e.g. `teyzix-core/`.

```
teyzix-core/
├── app.py
├── modules/
│   ├── __init__.py
│   ├── transcriber.py
│   ├── diarizer.py
│   ├── llm_processor.py
│   ├── exporter.py
│   └── utils.py
├── requirements.txt
└── README.md
```

### Step 2 — Create a virtual environment
```bash
# Linux / macOS
python3 -m venv venv
source venv/bin/activate

# Windows
python -m venv venv
venv\Scripts\activate
```

You should see `(venv)` in your terminal prompt.

### Step 3 — Install dependencies
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

> **Note:** `openai-whisper` installs PyTorch automatically. First install takes 5–10 minutes and ~2 GB disk space.

### Step 4 — (Optional) Pre-download the Whisper model
The first time you transcribe, Whisper downloads model weights. Do it now to avoid waiting later:

```bash
python -c "import whisper; whisper.load_model('base')"
```

Model sizes:
| Model | Download Size | RAM Required |
|-------|--------------|-------------|
| tiny  | 39 MB  | ~1 GB |
| base  | 142 MB | ~1 GB |
| small | 466 MB | ~2 GB |
| medium | 1.5 GB | ~5 GB |
| large  | 3.1 GB | ~10 GB |

---

## Running the Application

```bash
# Make sure your virtualenv is active
source venv/bin/activate   # Linux/macOS
# venv\Scripts\activate    # Windows

streamlit run app.py
```

Open **http://localhost:8501** in your browser.

To use a different port:
```bash
streamlit run app.py --server.port 8502
```

---

## Getting Your OpenRouter API Key

1. Go to **https://openrouter.ai** and click **Sign In**
2. After signing in, go to **https://openrouter.ai/keys**
3. Click **Create Key**
4. Copy the key (starts with `sk-or-v1-...`)
5. Paste it into the **API Key** field in the TEYZIX CORE sidebar

> Free-tier keys work with all models marked `:free`. No billing setup needed.

---

## Usage Guide

### 1. Enter your OpenRouter API key in the sidebar

### 2. Choose a model
Recommended: `meta-llama/llama-3-8b-instruct:free` (best free quality)

### 3. Configure Whisper
- **Model:** `base` is the best balance of speed and accuracy
- **Language:** `auto` for automatic detection, or set explicitly for better results

### 4. Upload a recording
Drag and drop or browse for an audio/video file.

### 5. Click "Process Meeting"
Live progress shows:
- 💾 Saving file
- 🎬 Extracting audio (video files only)
- 🎙️ Transcribing with Whisper
- 👥 Diarizing speakers (if enabled)
- 🤖 Generating summary via OpenRouter
- ✅ Extracting action items via OpenRouter

### 6. Review the 4 result tabs

| Tab | Content |
|-----|---------|
| **📝 Transcript** | Full timestamped transcript |
| **📊 Summary** | Structured AI summary with key points, decisions, next steps |
| **✅ Action Items** | Cards with task · assignee · deadline · priority · category |
| **📤 Export** | Download full Markdown report |

---

## Available Free Models

All of these are available on OpenRouter for free (no billing required):

| Model ID | Quality | Speed | Best For |
|----------|---------|-------|----------|
| `meta-llama/llama-3-8b-instruct:free` | ⭐⭐⭐⭐ | Fast | **Recommended** |
| `mistralai/mistral-7b-instruct:free` | ⭐⭐⭐⭐ | Fast | Good alternative |
| `meta-llama/llama-3.1-8b-instruct:free` | ⭐⭐⭐⭐ | Fast | Latest Llama |
| `google/gemma-2-9b-it:free` | ⭐⭐⭐ | Medium | Google model |
| `microsoft/phi-3-mini-128k-instruct:free` | ⭐⭐⭐ | Very fast | Low RAM |
| `nousresearch/hermes-3-llama-3.1-405b:free` | ⭐⭐⭐⭐⭐ | Slow | Best quality (large) |

---

## Speaker Diarization (Optional)

Speaker diarization identifies who spoke when and labels each segment (SPEAKER_00, SPEAKER_01, …).

### Setup

**Step 1 — Install additional packages:**
```bash
pip install pyannote.audio torch torchaudio
```

**Step 2 — Create a HuggingFace account:**
Go to https://huggingface.co and sign up (free).

**Step 3 — Accept model licenses:**
- https://huggingface.co/pyannote/speaker-diarization-3.1
- https://huggingface.co/pyannote/segmentation-3.0

**Step 4 — Generate a token:**
Go to https://huggingface.co/settings/tokens → New token → Read access.

**Step 5 — Enable in the app:**
Toggle **Speaker Diarization** ON in the sidebar and paste your token.

### Notes
- Diarization runs on CPU (slow). GPU speeds it up significantly.
- Processing time: roughly 1–3× the audio duration on CPU.

---

## Troubleshooting

### ❌ "Please enter your OpenRouter API key"
Enter your key (starts with `sk-or-v1-...`) in the sidebar API Key field.

---

### ❌ "OpenRouter API key is invalid or expired"
- Double-check the key at https://openrouter.ai/keys
- Make sure you copied it fully (they can be long)
- Generate a new key if needed

---

### ❌ "OpenRouter rate limit hit"
Free models have rate limits. Wait 30–60 seconds and try again, or switch to a different free model.

---

### ❌ "ffmpeg is not installed"
Install ffmpeg and make sure it's in your PATH. Verify with:
```bash
ffmpeg -version
```

---

### ❌ Whisper model download is very slow
Pre-download it manually:
```bash
python -c "import whisper; whisper.load_model('base')"
```

---

### ❌ Out of memory during transcription
Switch to the `tiny` Whisper model. On CPU with <4 GB RAM, avoid `medium` or `large`.

---

### ❌ Action items show as empty or garbled
Try switching to `meta-llama/llama-3-8b-instruct:free` which follows JSON instructions best.

---

### ❌ "No module named whisper"
```bash
pip install openai-whisper
```
Note: the package is `openai-whisper`, NOT `whisper`.

---

## Project Structure

```
teyzix-core/
│
├── app.py                     # Main Streamlit application
│
├── modules/
│   ├── __init__.py
│   ├── transcriber.py         # Whisper speech-to-text (local)
│   ├── diarizer.py            # pyannote speaker diarization (optional)
│   ├── llm_processor.py       # OpenRouter API — summary + action items
│   ├── exporter.py            # Markdown report generator
│   └── utils.py               # File I/O, ffmpeg, helpers
│
├── uploads/                   # Temp storage for uploads (auto-created)
├── requirements.txt
├── .env.example
└── README.md
```

---

## Tech Stack

| Component | Technology |
|-----------|------------|
| **UI** | [Streamlit](https://streamlit.io) ≥ 1.35 |
| **Speech-to-Text** | [openai-whisper](https://github.com/openai/whisper) — runs locally |
| **LLM API** | [OpenRouter](https://openrouter.ai) — free models available |
| **Speaker Diarization** | [pyannote.audio](https://github.com/pyannote/pyannote-audio) 3.1 (optional) |
| **Audio Extraction** | [ffmpeg](https://ffmpeg.org) |
| **Language** | Python 3.10+ |
| **Export** | Markdown (.md) |

---

## FAQ

**Q: Does transcription require internet?**
A: No. Whisper runs 100% locally on your machine. Only the summarization step uses OpenRouter (internet required).

**Q: Is OpenRouter really free?**
A: Yes — models marked `:free` cost nothing. You need an account but no credit card. Rate limits apply on free tier.

**Q: Which free OpenRouter model is best?**
A: `meta-llama/llama-3-8b-instruct:free` gives the best action item extraction. `mistral-7b-instruct:free` is a good backup.

**Q: Can I use a paid OpenRouter model for better results?**
A: Yes — just type the model ID into the selectbox (or add it to the list in `app.py`). Any model on https://openrouter.ai/models will work.

**Q: How do I process longer recordings accurately?**
A: Use `small` or `medium` Whisper model. The LLM step truncates transcripts to 12,000 characters by default — increase `max_chars` in `modules/llm_processor.py` if your model supports longer context.

---

*TEYZIX CORE · AI-Powered Meeting Intelligence · Whisper (local) + OpenRouter (free)*
