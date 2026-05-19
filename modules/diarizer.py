"""
modules/diarizer.py
Optional speaker diarization using pyannote.audio.
Requires:  pip install pyannote.audio
           A HuggingFace token accepted for pyannote/speaker-diarization-3.1
"""

from __future__ import annotations
from pathlib import Path
from typing import Optional


def diarize_speakers(
    audio_path: str | Path,
    hf_token: str,
    segments: list[dict],
) -> list[dict]:
    """
    Assign speaker labels to transcript segments.

    Parameters
    ----------
    audio_path : path to WAV/MP3 file
    hf_token   : HuggingFace access token
    segments   : list of {start, end, text} dicts from Whisper

    Returns
    -------
    list of {start, end, text, speaker} dicts
    """
    try:
        from pyannote.audio import Pipeline
    except ImportError as exc:
        raise ImportError(
            "pyannote.audio is not installed. Run:  pip install pyannote.audio"
        ) from exc

    pipeline = Pipeline.from_pretrained(
        "pyannote/speaker-diarization-3.1",
        use_auth_token=hf_token,
    )

    diarization_result = pipeline(str(audio_path))

    # Build a speaker timeline: list of (start, end, speaker_label)
    speaker_timeline: list[tuple[float, float, str]] = [
        (turn.start, turn.end, speaker)
        for turn, _, speaker in diarization_result.itertracks(yield_label=True)
    ]

    def _find_speaker(start: float, end: float) -> str:
        """Return the speaker with most overlap in [start, end]."""
        mid = (start + end) / 2.0
        best_speaker = "Unknown"
        best_overlap = 0.0
        for t_start, t_end, label in speaker_timeline:
            overlap = max(0.0, min(end, t_end) - max(start, t_start))
            if overlap > best_overlap:
                best_overlap = overlap
                best_speaker = label
            # fast path: midpoint match
            if t_start <= mid <= t_end:
                return label
        return best_speaker

    labelled: list[dict] = []
    for seg in segments:
        labelled.append(
            {
                "start":   seg["start"],
                "end":     seg["end"],
                "text":    seg["text"],
                "speaker": _find_speaker(seg["start"], seg["end"]),
            }
        )

    return labelled
