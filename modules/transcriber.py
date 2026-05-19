"""
modules/transcriber.py
Speech-to-text using openai-whisper (whisper-python).
"""

from __future__ import annotations
import os
import warnings
from pathlib import Path
from typing import Any

warnings.filterwarnings("ignore", message="FP16 is not supported on CPU")


def transcribe_audio(
    audio_path: str | Path,
    model_size: str = "base",
    language: str = "auto",
) -> tuple[str, list[dict]]:
    """
    Transcribe an audio file with Whisper.

    Returns
    -------
    transcript : str
        Full transcript as a single string.
    segments : list[dict]
        List of {start, end, text} dicts.
    """
    try:
        import whisper  # openai-whisper
    except ImportError as exc:
        raise ImportError(
            "openai-whisper is not installed. Run:  pip install openai-whisper"
        ) from exc

    audio_path = str(audio_path)
    if not os.path.exists(audio_path):
        raise FileNotFoundError(f"Audio file not found: {audio_path}")

    model = whisper.load_model(model_size)

    transcribe_kwargs: dict[str, Any] = {
        "verbose": False,
        "word_timestamps": False,
    }
    if language != "auto":
        transcribe_kwargs["language"] = language

    result = model.transcribe(audio_path, **transcribe_kwargs)

    transcript = result.get("text", "").strip()
    raw_segments = result.get("segments", [])

    segments = [
        {
            "start": float(seg.get("start", 0.0)),
            "end":   float(seg.get("end", 0.0)),
            "text":  seg.get("text", "").strip(),
        }
        for seg in raw_segments
    ]

    return transcript, segments
