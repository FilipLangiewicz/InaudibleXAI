"""L-MAC with small networks and synthetic clips. The local machines have no PyTorch, so Kaggle runs these tests."""

import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import soundfile as sf

torch = pytest.importorskip("torch")

from inaudible import lmac as lmac_module  # noqa: E402
from inaudible.cnn14 import CNN14, HOP, MEL_BINS, WINDOW  # noqa: E402
from inaudible.lmac import LMAC, MaskDecoder, mix_noise, random_noise  # noqa: E402

DIM = 32
SR = 32000


class TwoBands(torch.nn.Module):
    """A classifier with two classes: class 0 is the log power below line 128, class 1 is the log power above it."""

    def power_to_log_mel(self, power):
        bands = torch.stack([power[..., :128].mean((1, 2)), power[..., 128:].mean((1, 2))], 1)
        self.shape = power.shape
        return torch.log10(bands + 1e-6)

    def forward_maps(self, log_mel):
        n, frames = self.shape[0], self.shape[1]
        # The first channel of each map gives the difference of the bands. The decoder needs no other information.
        shapes = [(DIM // 8, frames // 8, 8), (DIM // 4, frames // 16, 4), (DIM // 2, frames // 32, 2)]
        maps = [torch.ones(n, *s) * (log_mel[:, :1] - log_mel[:, 1:])[..., None, None] for s in shapes]
        return 5 * log_mel, [*maps, torch.ones(n, DIM, frames // 32, 2) * maps[0][:, :1, :1, :1]]


def tones(n: int, seed: int) -> "torch.Tensor":
    """Clips with a loud and a quiet tone. One tone is in the low band, the other tone is in the high band."""
    rng = np.random.default_rng(seed)
    t = np.arange(SR) / SR
    loud = rng.integers(2, size=n)
    low, high = rng.uniform(500, 3500, n), rng.uniform(4500, 12000, n)
    a = np.where(loud == 0, 0.3, 0.1)[:, None] * np.sin(2 * np.pi * low[:, None] * t)
    b = np.where(loud == 1, 0.3, 0.1)[:, None] * np.sin(2 * np.pi * high[:, None] * t)
    return torch.from_numpy((a + b).astype(np.float32))


def test_float16_only_in_the_part_that_uses_it():
    seen = {}

    class Decoder(torch.nn.Module):
        def forward(self, maps, shape):
            seen["map"] = maps[0].dtype
            seen["autocast"] = torch.is_autocast_enabled("cpu")
            return torch.zeros(len(maps[0]), *shape)

    maps = [torch.ones(1, 1, 2, 2, dtype=torch.float16)]
    for amp, amp_decoder, dtype in [(True, False, torch.float32), (True, None, torch.float16)]:
        LMAC(TwoBands(), Decoder(), WINDOW, HOP, amp, amp_decoder).mask(maps, (4, 4))
        assert seen == {"map": dtype, "autocast": amp_decoder is None}


def test_mask_is_finite_when_the_last_layer_is_too_large_for_float16():
    decoder = MaskDecoder(DIM)
    with torch.no_grad():
        decoder.head[-1].bias.fill_(1e5)  # The largest value of float16 is 65504.
    lmac = LMAC(TwoBands(), decoder, WINDOW, HOP, amp=True)
    assert (lmac_module.compute_masks(lmac, tones(2, 0).numpy(), 2) == 1).all()


def test_layer_ranges_finds_the_layer_with_too_large_outputs():
    decoder = MaskDecoder(DIM)
    waves = tones(3, 0).numpy()
    lmac = LMAC(TwoBands(), decoder, WINDOW, HOP)
    ranges = lmac_module.layer_ranges(lmac, waves, 2).set_index("layer")
    assert len(ranges) == 9
    assert (ranges["not_finite"] == 0).all()
    assert np.isfinite(lmac_module.compute_masks(lmac, waves, 2)).all()
    with torch.no_grad():
        decoder.main[1].bias.fill_(float("inf"))
    ranges = lmac_module.layer_ranges(lmac, waves, 2).set_index("layer")
    assert ranges.loc["decoder.main.0", "not_finite"] == 0
    assert ranges.loc["decoder.main.1", "not_finite"] == 1


def test_explain_clips_gives_the_explanation_and_a_random_control():
    waves = tones(3, 0).numpy()
    lmac = LMAC(TwoBands(), MaskDecoder(DIM), WINDOW, HOP)
    full, random = lmac_module.explain_clips(lmac, waves, 2, seed=0)
    assert full.shape == random.shape == waves.shape
    assert np.allclose(full[2], lmac.explain(torch.from_numpy(waves[2:]))[0].numpy(), atol=1e-5)
    assert not np.allclose(full, random, atol=1e-3)
    with torch.no_grad():
        lmac.decoder.head[-1].bias.fill_(float("nan"))
    with pytest.raises(ValueError, match="not finite"):
        lmac_module.explain_clips(lmac, waves, 2, seed=0)


@pytest.mark.parametrize("seconds", [1.0, 5.0])
def test_decoder_gives_one_value_for_each_bin(seconds):
    frames = int(seconds * SR) // HOP + 1
    shapes = [
        (DIM // 8, frames // 8, 8),
        (DIM // 4, frames // 16, 4),
        (DIM // 2, frames // 32, 2),
        (DIM, frames // 32, 2),
    ]
    mask = MaskDecoder(DIM)([torch.randn(2, *s) for s in shapes], (frames, WINDOW // 2 + 1))
    assert mask.shape == (2, frames, WINDOW // 2 + 1)


def test_cnn14_gives_the_maps_that_the_decoder_needs():
    model = CNN14().eval()
    logits, maps = model.forward_maps(torch.randn(1, 1, 501, MEL_BINS))
    assert [tuple(m.shape[1:]) for m in maps] == [(256, 62, 8), (512, 31, 4), (1024, 15, 2), (2048, 15, 2)]
    assert logits.shape == (1, 527)


def test_spectrum_is_the_spectrum_of_the_classifier():
    """The checkpoint of PANNs has the STFT as weights: a periodic Hann window times the Fourier matrix."""
    model = CNN14()
    n = np.arange(WINDOW)
    window = 0.5 - 0.5 * np.cos(2 * np.pi * n / WINDOW)
    angle = 2 * np.pi * np.outer(np.arange(WINDOW // 2 + 1), n) / WINDOW
    stft = model.spectrogram_extractor["stft"]
    for name, values in [("conv_real", np.cos(angle)), ("conv_imag", -np.sin(angle))]:
        stft[name].weight.data = torch.from_numpy((values * window)[:, None].astype(np.float32))
    waves = tones(2, 0)
    ours = LMAC(model, MaskDecoder(DIM), WINDOW, HOP).spectrum(waves).abs() ** 2
    assert torch.allclose(ours, model.power(waves), atol=1e-2, rtol=1e-3)


@pytest.mark.parametrize("value", [1.0, 0.0])
def test_a_full_mask_gives_the_clip_and_an_empty_mask_gives_silence(value):
    lmac = LMAC(TwoBands(), MaskDecoder(DIM), WINDOW, HOP)
    lmac.mask = lambda maps, shape: torch.full((2, *shape), value)
    waves = tones(2, 1)
    assert torch.allclose(lmac.explain(waves), value * waves, atol=1e-5)


def test_the_training_finds_the_band_of_the_decision():
    torch.manual_seed(0)
    lmac = LMAC(TwoBands(), MaskDecoder(DIM), WINDOW, HOP)
    optimizer = torch.optim.Adam(lmac.decoder.parameters(), lr=2e-3)
    weights = {"in": 4.0, "out": 0.2, "mask": 6.4}
    losses = []
    for step in range(60):
        loss = lmac.loss(lmac.outputs(tones(8, step)), weights)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    assert np.mean(losses[-5:]) < np.mean(losses[:5]) - 0.5
    with torch.no_grad():
        out = lmac.outputs(tones(32, 1000))
    label = out["logits"].argmax(1)
    assert set(label.tolist()) == {0, 1}
    p, p_in, p_out = (out[k].softmax(1)[torch.arange(32), label] for k in ("logits", "logits_in", "logits_out"))
    assert p_in.mean() > p_out.mean() + 0.1
    # The parameters of the classifier do not change, and the decoder has gradients.
    assert all(q.grad is not None for q in lmac.decoder.parameters())


def test_mix_has_the_noise_at_the_level_of_the_clip():
    rng = np.random.default_rng(0)
    clips = 0.02 * torch.from_numpy(rng.standard_normal((3, SR)).astype(np.float32))
    files = [rng.standard_normal(n).astype(np.float32) for n in (SR // 3, 4 * SR)]
    noise = torch.from_numpy(random_noise(files, 3, SR, rng))
    added = mix_noise(clips, noise) - clips
    assert torch.allclose(added.pow(2).mean(1).sqrt(), clips.pow(2).mean(1).sqrt(), rtol=1e-3)


def test_keep_clean_takes_the_given_share_of_the_clips():
    clips, mixed = torch.zeros(1000, 2), torch.ones(1000, 2)
    for share in (0.0, 0.5, 1.0):
        x = lmac_module.keep_clean(clips, mixed, share, np.random.default_rng(0))
        assert (x[:, 0] == x[:, 1]).all()
        assert x[:, 0].mean().item() == pytest.approx(share, abs=0.05)


@pytest.mark.parametrize("amp", [False, True])
def test_train_decoder_writes_all_results(tmp_path, monkeypatch, amp):
    def save(names, folder):
        folder.mkdir(exist_ok=True)
        for i, name in enumerate(names):
            sf.write(folder / name, tones(1, i)[0].numpy(), SR)
        return [folder / name for name in names]

    clips = pd.DataFrame({"filename": [f"{i}.wav" for i in range(10)], "category": list("aabbccddee")})
    clips["split"] = ["train"] * 6 + ["valid"] * 4
    clips.to_csv(tmp_path / "clips.csv", index=False)
    model = TwoBands()
    monkeypatch.setattr(lmac_module, "PROJECT_DIR", tmp_path)
    monkeypatch.setattr(lmac_module, "DOWNLOADS", {"esc50": save})
    monkeypatch.setattr(lmac_module, "download_wham_noise", lambda n, seed, d: save([f"n{i}.wav" for i in range(n)], d))
    monkeypatch.setattr(lmac_module, "MaskDecoder", lambda: MaskDecoder(DIM))
    classifier = SimpleNamespace(model=model, sample_rate=SR, name="two-bands")
    monkeypatch.setattr("inaudible.models.PANNsClassifier", lambda device, size: classifier)
    training = {"epochs": 2, "batch_size": 2, "lr": 2e-4, "weight_decay": 2e-6, "halve_from_epoch": 1, "amp": amp}
    training["loss_weights"] = {"in": 4.0, "out": 0.2, "mask": 6.4}
    data = {"clip_list": "clips.csv", "n_noise": 3, "noise_share": 0.5}
    evaluate = lmac_module.evaluate

    def evaluate_with_overflow(lmac, *args):
        return evaluate(lmac, *args) | ({"loss": float("nan")} if lmac.amp else {})

    monkeypatch.setattr(lmac_module, "evaluate", evaluate_with_overflow)
    cfg = {"codename": "smoke", "seed": 0, "data": data, "training": training, "n_listen": 2}
    metrics = lmac_module.train_decoder(cfg, tmp_path / "out", tmp_path / "cache", "cpu")
    history = pd.read_csv(tmp_path / "out" / "history.csv")
    assert history["epoch"].tolist() == [0, 1, 2] and metrics["steps_per_epoch"] == 3
    assert {"loss", "mask_mean", "fidelity_in", "fidelity_in_random", "fidelity_in_uniform"} <= set(history.columns)
    assert np.isfinite(history["loss"][1:]).all()
    assert metrics["loss"] == pytest.approx(history["loss"][1:].min())
    assert metrics["clean"]["loss"] != metrics["mix"]["loss"]
    assert json.loads((tmp_path / "out" / "metrics.json").read_text()) == metrics
    assert len(list((tmp_path / "out" / "listening").glob("*_explanation.wav"))) == 4
    weights = torch.load(tmp_path / "out" / "decoder.pt", weights_only=True)
    MaskDecoder(DIM).load_state_dict(weights)
