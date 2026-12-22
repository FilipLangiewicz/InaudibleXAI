"""The parts of the adapters that need no model weights. The Kaggle job checks the models."""

import hashlib

import numpy as np
import pytest

from inaudible.data import fetch
from inaudible.models import equal_length_batches


def test_batches_have_one_length_and_keep_the_order():
    waveforms = [np.full(n, i) for i, n in enumerate([4, 4, 4, 6, 4])]
    batches = list(equal_length_batches(waveforms, size=2))
    assert [b.shape for b in batches] == [(2, 4), (1, 4), (1, 6), (1, 4)]
    assert [int(row[0]) for b in batches for row in b] == [0, 1, 2, 3, 4]
    assert batches[0].dtype == np.float32


def test_fetch_checks_the_file(tmp_path):
    source = tmp_path / "model.bin"
    source.write_bytes(b"weights")
    digest = hashlib.sha256(b"weights").hexdigest()
    path = fetch(source.as_uri(), f"sha256:{digest}", tmp_path / "cache")
    assert path.read_bytes() == b"weights"
    # The second call uses the cache.
    source.unlink()
    assert fetch(source.as_uri(), f"sha256:{digest}", tmp_path / "cache") == path


def test_fetch_rejects_a_different_file(tmp_path):
    source = tmp_path / "model.bin"
    source.write_bytes(b"other")
    with pytest.raises(ValueError, match="expected"):
        fetch(source.as_uri(), "md5:0", tmp_path / "cache")
    assert not list((tmp_path / "cache").rglob("*.*"))


def test_cnn14_maps_a_clip_to_527_logits():
    torch = pytest.importorskip("torch")
    from inaudible.cnn14 import CNN14

    model = CNN14().eval()
    log_mel = model.log_mel(torch.randn(2, 32000))
    assert log_mel.shape == (2, 1, 101, 64)
    assert model(log_mel).shape == (2, 527)
