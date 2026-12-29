"""Encode and decode a clip with a lossy codec (ffmpeg with libmp3lame or libopus).

ffmpeg removes the delay of the codec when it reads the file again. Thus the decoded clip has the same alignment, the
same sample rate and the same length as the original. If a codec does not permit the sample rate (Opus and 44.1 kHz),
ffmpeg resamples the clip.
"""

import subprocess
import tempfile
from pathlib import Path

import numpy as np

# codec -> encoder of ffmpeg and file extension. Both files store the delay, so the decoder can remove it.
CODECS = {"mp3": ("libmp3lame", "mp3"), "opus": ("libopus", "opus")}


def encode_decode(x: np.ndarray, sample_rate: int, codec: str, kbps: int) -> tuple[np.ndarray, float]:
    """The clip after the codec, and the real bit rate of the file in kbit/s.

    MP3 has a constant bit rate. Opus has a variable bit rate, and kbps is its target (the default of libopus).
    """
    encoder, extension = CODECS[codec]
    raw = ["-f", "f32le", "-ar", str(sample_rate), "-ac", "1"]
    with tempfile.TemporaryDirectory() as folder:
        file = Path(folder) / f"clip.{extension}"
        _ffmpeg([*raw, "-i", "pipe:0", "-c:a", encoder, "-b:a", f"{kbps}k", str(file)], x.astype("<f4").tobytes())
        decoded = np.frombuffer(_ffmpeg(["-i", str(file), *raw, "pipe:1"]), dtype="<f4").astype(float)
        bitrate = file.stat().st_size * 8 / 1000 / (len(x) / sample_rate)
    out = np.zeros(len(x))
    out[: len(decoded)] = decoded[: len(x)]
    return out, bitrate


def _ffmpeg(args: list[str], data: bytes = b"") -> bytes:
    result = subprocess.run(["ffmpeg", "-v", "error", *args], input=data, capture_output=True)
    if result.returncode:
        raise RuntimeError(f"ffmpeg {' '.join(args)}: {result.stderr.decode()}")
    return result.stdout
