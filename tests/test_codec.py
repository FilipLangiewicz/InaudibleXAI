import shutil

import numpy as np
import pytest
from scipy.signal import butter, correlate, sosfilt

from inaudible.codec import CODECS, encode_decode

pytestmark = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")


def speech_band_noise(sample_rate: int) -> np.ndarray:
    noise = np.random.default_rng(0).standard_normal(int(1.37 * sample_rate))
    return 0.1 * sosfilt(butter(4, [300, 3000], "bandpass", fs=sample_rate, output="sos"), noise)


# The sample rates of the clips: 16 kHz (speech) and 44.1 kHz (ESC-50).
@pytest.mark.parametrize("sample_rate", [16000, 44100])
@pytest.mark.parametrize(("codec", "kbps"), [("mp3", 128), ("mp3", 32), ("opus", 64), ("opus", 16)])
def test_codec_keeps_the_length_and_the_alignment(codec, kbps, sample_rate):
    x = speech_band_noise(sample_rate)
    y, bitrate = encode_decode(x, sample_rate, codec, kbps)
    assert len(y) == len(x)
    lag = correlate(y, x).argmax() - (len(x) - 1)
    assert abs(lag) <= 1
    assert np.corrcoef(x, y)[0, 1] > 0.7
    # The headers and the padding of a short file add a part to the bit rate.
    assert 0.7 * kbps < bitrate < 1.5 * kbps


def test_a_lower_bit_rate_has_a_larger_error():
    x = speech_band_noise(16000)
    for codec, rates in [("mp3", (128, 64, 32)), ("opus", (64, 32, 16))]:
        errors = [np.mean((encode_decode(x, 16000, codec, k)[0] - x) ** 2) for k in rates]
        assert errors == sorted(errors)


def test_an_ffmpeg_error_stops_the_job(monkeypatch):
    monkeypatch.setitem(CODECS, "mp3", ("no-such-encoder", "mp3"))
    with pytest.raises(RuntimeError, match="no-such-encoder"):
        encode_decode(np.zeros(16000), 16000, "mp3", 32)
