"""Audio decoding with no heavy dependencies.

Deliberately free of torch/transformers so that decoding can be tested, and
used by the web server, in environments where the model stack is not installed.

Two decoders:
  1. `soundfile` (libsndfile) -- WAV, FLAC, OGG, AIFF. Fast and dependency-light.
  2. `ffmpeg` (optional) -- anything else, notably the WebM/Opus that browsers
     produce from MediaRecorder, and m4a on Safari.

Nothing here touches the filesystem for in-memory data. That matters on
Windows: writing an upload to a temp file and reading it back fails with
"PermissionError: [WinError 32] The process cannot access the file because it
is being used by another process" whenever antivirus, the search indexer, or a
leaked handle still holds it open.
"""

from __future__ import annotations

import io
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np

SAMPLE_RATE = 16000

# Containers a browser or phone can produce that libsndfile may not decode.
FFMPEG_EXTS = {".webm", ".m4a", ".mp4", ".mp3", ".opus", ".oga", ".aac", ".wma"}


def to_mono(y: np.ndarray) -> np.ndarray:
    y = np.asarray(y)
    if y.ndim == 2:
        axis = 1 if y.shape[1] <= y.shape[0] else 0
        y = y.mean(axis=axis)
    return np.ascontiguousarray(y, dtype=np.float32)


def ffmpeg_available() -> bool:
    return shutil.which("ffmpeg") is not None


def decode_via_ffmpeg(blob: bytes, ext: str = "") -> tuple[np.ndarray, int]:
    """Decode with the ffmpeg binary. Raises ValueError if it is absent/failed."""
    if not ffmpeg_available():
        raise ValueError("ffmpeg is not installed")
    with tempfile.TemporaryDirectory() as td:
        src = Path(td) / f"in{ext or '.bin'}"
        dst = Path(td) / "out.wav"
        src.write_bytes(blob)
        proc = subprocess.run(
            ["ffmpeg", "-v", "error", "-y", "-i", str(src),
             "-ac", "1", "-ar", str(SAMPLE_RATE), str(dst)],
            capture_output=True, timeout=120)
        if proc.returncode != 0 or not dst.is_file():
            detail = proc.stderr.decode("utf-8", "replace").strip()[-300:]
            raise ValueError(f"ffmpeg could not decode this file: {detail}")
        import soundfile as sf

        data, sr = sf.read(str(dst), dtype="float32", always_2d=False)
        return to_mono(data), int(sr)


def decode_audio_bytes(blob: bytes, ext: str = "") -> tuple[np.ndarray, int]:
    """Decode audio bytes to (mono float32, sample_rate 16 kHz).

    Raises ValueError carrying an actionable message when nothing can read it.
    """
    import soundfile as sf

    try:
        data, sr = sf.read(io.BytesIO(blob), dtype="float32", always_2d=False)
        return to_mono(data), int(sr)
    except Exception as sf_err:                            # noqa: BLE001
        try:
            return decode_via_ffmpeg(blob, (ext or "").lower())
        except Exception as ff_err:                        # noqa: BLE001
            raise ValueError(
                f"could not decode this audio ({type(sf_err).__name__}).\n"
                f"libsndfile reads WAV/FLAC/OGG/AIFF. Browser recordings are "
                f"WebM/Opus, which need FFmpeg: "
                f"Windows 'winget install Gyan.FFmpeg', "
                f"macOS 'brew install ffmpeg', Linux 'sudo apt install ffmpeg'.\n"
                f"Or convert the file to WAV first (Audacity, or "
                f"ffmpeg -i in.webm -ar 16000 -ac 1 out.wav).\n"
                f"Decoder said: {ff_err}") from ff_err
