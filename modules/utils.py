"""
modules/utils.py
Shared helper utilities.
"""

from __future__ import annotations
import os
import subprocess
import tempfile
from pathlib import Path
from typing import Any


# ── File helpers ─────────────────────────────────────────────────────────────────

def save_uploaded_file(uploaded_file: Any, dest_dir: Path) -> Path:
    """
    Save a Streamlit UploadedFile to dest_dir.
    Returns the Path of the saved file.
    """
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / uploaded_file.name
    with open(dest, "wb") as f:
        f.write(uploaded_file.getbuffer())
    return dest


def get_file_info(uploaded_file: Any) -> dict[str, Any]:
    """Return a dict of useful metadata about an UploadedFile."""
    name = uploaded_file.name
    ext  = Path(name).suffix.lstrip(".").lower()
    size_bytes = uploaded_file.size if hasattr(uploaded_file, "size") else len(uploaded_file.getbuffer())
    size_mb    = round(size_bytes / (1024 * 1024), 2)
    return {
        "name":       name,
        "ext":        ext,
        "size_bytes": size_bytes,
        "size_mb":    size_mb,
    }


# ── Audio extraction ──────────────────────────────────────────────────────────────

def extract_audio_from_video(video_path: str | Path) -> Path:
    """
    Extract the audio stream from a video file and save as WAV.
    Requires ffmpeg to be installed on the system.

    Returns the Path to the extracted WAV file.
    """
    video_path = Path(video_path)
    wav_path   = video_path.with_suffix(".wav")

    cmd = [
        "ffmpeg", "-y",
        "-i", str(video_path),
        "-vn",               # no video
        "-acodec", "pcm_s16le",
        "-ar", "16000",      # Whisper prefers 16 kHz
        "-ac", "1",          # mono
        str(wav_path),
    ]

    try:
        subprocess.run(cmd, check=True, capture_output=True)
    except FileNotFoundError:
        raise EnvironmentError(
            "ffmpeg is not installed or not found in PATH.\n"
            "Install it:  sudo apt install ffmpeg   (Linux)\n"
            "             brew install ffmpeg        (macOS)\n"
            "             https://ffmpeg.org/download.html  (Windows)"
        )
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(
            f"ffmpeg failed to extract audio:\n{exc.stderr.decode()}"
        )

    return wav_path


# ── Formatting ────────────────────────────────────────────────────────────────────

def seconds_to_hhmmss(seconds: float) -> str:
    """Convert float seconds to HH:MM:SS string."""
    total = int(seconds)
    h = total // 3600
    m = (total % 3600) // 60
    s = total % 60
    return f"{h:02d}:{m:02d}:{s:02d}"


def truncate_text(text: str, max_chars: int = 500) -> str:
    """Return text truncated to max_chars with ellipsis."""
    if len(text) <= max_chars:
        return text
    return text[:max_chars] + "…"
