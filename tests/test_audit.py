"""The audit with tones that have a known audibility, and with a small classifier."""

import json

import numpy as np
import pandas as pd
import pytest
import soundfile as sf

from inaudible import audit
from inaudible.audit import SOUNDS, audit_clip, finish_audit, process_audit, summarize_audit
from inaudible.deletion import analyze, delete_subthreshold
from inaudible.masking import build_masking

SR = 16000
MASKING = {"model": "mpeg1", "n_fft": 512, "playback_db": 96.0, "rule": "band"}


def tone(hz: float, amplitude: float, seconds: float = 0.5, sr: int = SR) -> np.ndarray:
    return amplitude * np.sin(2 * np.pi * hz * np.arange(int(seconds * sr)) / sr)


LOUD, MASKED = tone(1000, 0.5), tone(1100, 0.0005)


@pytest.mark.parametrize("rule", ["bin", "band"])
def test_the_threshold_of_the_sound_itself_is_the_default(rule):
    model = build_masking("mpeg1", SR, 512, 96.0)
    x = LOUD + MASKED
    default = delete_subthreshold(x, model, rule)
    same = delete_subthreshold(x, model, rule, default.threshold_db)
    assert np.array_equal(default.audible, same.audible)
    assert np.array_equal(default.deleted, same.deleted)


@pytest.mark.parametrize("name", ["mpeg1", "lin_abdulla"])
def test_an_explanation_that_the_mix_masks_is_below_the_threshold(name):
    parts = {"masked": MASKED, "loud": LOUD}
    rows, sounds = audit_clip(LOUD + MASKED, parts, parts, SR, MASKING | {"model": name}, np.random.default_rng(0))
    assert rows["masked"]["share_below"] > 0.95
    assert rows["loud"]["share_below"] < 0.01
    assert rows["masked"]["energy_share_of_clip"] < 1e-4 < 0.99 < rows["loud"]["energy_share_of_clip"]
    assert np.abs(sounds["masked"]["audible"][512:-512]).max() < 0.1 * np.abs(MASKED).max()
    assert np.allclose(sounds["loud"]["audible"][512:-512], LOUD[512:-512], atol=5e-3)
    # The sudden start and end of the tone cause this part.
    assert rows["loud"]["removed_bands_audible"] < 0.1


def test_the_audit_uses_the_rule_of_the_config():
    rng = np.random.default_rng(0)
    x = 0.05 * rng.standard_normal(SR // 2) + LOUD
    share = {}
    for rule in ("bin", "band"):
        rows, sounds = audit_clip(x, {"a": 0.3 * x}, {"a": 0.3 * x}, SR, MASKING | {"rule": rule}, rng)
        share[rule] = rows["a"]["share_below"]
        removed = {s: np.abs(analyze(sounds["a"][s], 512)).mean() for s in ("audible", "random")}
        assert removed["random"] < removed["audible"]
    assert 0 < share["band"] < share["bin"]
    with pytest.raises(KeyError, match="rule"):
        audit_clip(x, {}, {}, SR, {k: v for k, v in MASKING.items() if k != "rule"}, rng)


@pytest.mark.parametrize(("extra", "verdict"), [(0.02, "more"), (0.0, "not more"), (-0.02, "not more")])
def test_the_verdict_compares_the_share_with_the_random_mask(extra, verdict):
    rng = np.random.default_rng(0)
    control = rng.uniform(0.05, 0.1, 200)
    stats = pd.DataFrame(
        {"share_below": control + extra + rng.normal(0, 0.01, 200), "share_below_random_mask": control}
    )
    logits = rng.standard_normal((200, 3))
    same = dict.fromkeys(SOUNDS, logits)
    _, summary = summarize_audit(stats, logits, same, same, rng, 200)
    rows = summary[summary["verdict"] != ""]
    assert rows[["measure", "verdict"]].to_numpy().tolist() == [
        ["share_below_minus_random_mask", f"{verdict} than random"]
    ]


class Bands:
    """Class 0 is the log power below 2 kHz, class 1 is the log power above it."""

    name, sample_rate, labels = "bands", 8000, ["low", "high"]

    def logits(self, waveforms):
        power = np.abs(np.fft.rfft(np.stack(waveforms), axis=1)) ** 2
        half = power.shape[1] // 2
        return np.log10(np.stack([power[:, :half].mean(1), power[:, half:].mean(1)], 1) + 1e-6)


def test_the_audit_writes_all_results(tmp_path, monkeypatch):
    files = [f"{i}.wav" for i in range(4)]
    mixes = [LOUD + tone(3000, 0.05 * (i + 1)) for i in range(4)]
    for name, x in zip(files, mixes, strict=True):
        sf.write(tmp_path / name, x, SR, subtype="FLOAT")
    pd.DataFrame({"filename": files, "listen": [1, 0, 0, 0]}).to_csv(tmp_path / "clips.csv", index=False)
    monkeypatch.setattr(audit, "PROJECT_DIR", tmp_path)
    monkeypatch.setattr(audit, "DOWNLOADS", {"esc50": lambda names, folder: [folder / n for n in names]})
    cfg = {
        "codename": "a",
        "seed": 0,
        "data": {"clip_list": "clips.csv"},
        "masking": MASKING,
        "metrics": {"n_boot": 100},
    }
    low = np.stack([tone(1000, 0.5, sr=8000)] * 4).astype(np.float32)
    stats, sounds = process_audit(cfg, {"s0": low, "s1": low}, {"s0": low, "s1": low}, 8000, tmp_path, tmp_path / "l")
    assert len(list((tmp_path / "l").glob("*.wav"))) == 7
    at_8k = np.stack([x[::2] for x in mixes]).astype(np.float32)
    metrics = finish_audit(cfg, stats["s1"], sounds["s1"], at_8k, Bands(), tmp_path / "out")
    assert json.loads((tmp_path / "out" / "metrics.json").read_text()) == metrics
    assert metrics["n_clips"] == 4 and metrics["full.fidelity_in"] == 1 and metrics["full.average_increase"] == 1
    assert abs(metrics["audible_minus_full.average_drop"]) < 0.01
    summary = pd.read_csv(tmp_path / "out" / "summary.csv")
    assert (summary["ci_low"] <= summary["mean"] + 1e-9).all() and (summary["mean"] <= summary["ci_high"] + 1e-9).all()
    assert len(pd.read_csv(tmp_path / "out" / "clips.csv")) == 4
    with pytest.raises(ValueError, match="not finite"):
        finish_audit(
            cfg,
            stats["s1"],
            {"full": low * np.nan} | sounds["s1"] | {"audible": low * np.nan},
            at_8k,
            Bands(),
            tmp_path,
        )
