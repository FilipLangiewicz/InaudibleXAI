import json
import re

import numpy as np
import pandas as pd
import pytest
import soundfile as sf

from inaudible.abx import CONTROL_MODEL, CONTROL_OFFSET_DB, delete_below, make, score, set_level
from inaudible.deletion import delete_subthreshold
from inaudible.experiment import playback_level
from inaudible.masking import build_masking

SR = 44100


def clip(seed: int, level: float = 0.05) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = np.arange(SR // 2) / SR
    return level * (np.sin(2 * np.pi * 500 * t) + 0.1 * rng.normal(size=len(t)))


@pytest.fixture
def paths(tmp_path):
    out = []
    for k in range(8):
        out.append(tmp_path / f"clip{k}.wav")
        sf.write(out[-1], clip(k, level=0.99 if k == 3 else 0.05), SR, subtype="FLOAT")
    return out


def test_zero_offset_is_the_deletion_of_the_project():
    x = clip(0)
    expected = delete_subthreshold(x, build_masking("mpeg1", SR, 512, 96.0)).deleted
    assert np.array_equal(delete_below(x, SR, "mpeg1", 96.0, 0.0), expected)


def test_make_gives_the_same_trials_for_each_listener(paths, tmp_path):
    first = make(paths, tmp_path / "one", 4, 2, seed=0, model="mpeg1", playback_db=96.0)
    second = make(paths, tmp_path / "two", 4, 2, seed=0, model="mpeg1", playback_db=96.0)
    assert first == second
    assert [t["condition"] for t in first].count("control") == 2
    names = [t["filename"] for t in first]
    assert len(set(names)) == 6
    assert "clip3.wav" not in names  # Too loud for the converter.
    page = (tmp_path / "one" / "index.html").read_text(encoding="utf-8")
    setup = json.loads(re.search(r"const setup = (.*);", page).group(1))
    assert setup["trials"] == first and setup["tone_db"] == 76.0
    for t in first:
        a, _ = sf.read(tmp_path / "one" / f"{t['trial']:02d}_a.wav")
        b, _ = sf.read(tmp_path / "one" / f"{t['trial']:02d}_b.wav")
        assert a.shape == b.shape and not np.array_equal(a, b)


def test_controls_do_not_depend_on_the_masking_model(paths, tmp_path):
    trials = make(paths, tmp_path / "out", 3, 3, seed=0, model="lin_abdulla", playback_db=96.0)
    for t in trials:
        x, _ = sf.read(tmp_path / t["filename"])
        y, _ = sf.read(tmp_path / "out" / f"{t['trial']:02d}_b.wav")
        control = t["condition"] == "control"
        model, offset = (CONTROL_MODEL, CONTROL_OFFSET_DB) if control else ("lin_abdulla", 0.0)
        assert np.allclose(y, delete_below(x, SR, model, 96.0, offset), atol=1e-6)


def test_set_level_gives_the_deletion_of_a_job_with_clip_level_db():
    x = clip(0, level=0.001)
    scaled = set_level(x, 96.0, 65.0)
    assert playback_level(scaled, {"playback_db": 96.0})[1] == pytest.approx(65.0)
    job_level, _ = playback_level(x, {"clip_level_db": 65.0})
    expected = delete_subthreshold(x, build_masking("lin_abdulla", SR, 512, job_level)).deleted
    actual = delete_below(scaled, SR, "lin_abdulla", 96.0, 0.0)
    assert np.allclose(actual, expected * scaled[1] / x[1])


def test_the_name_of_the_test_has_the_source_and_the_level(paths, tmp_path):
    names = {(None, "bin"): "hsn-mpeg1-96-seed0", (65.0, "band"): "hsn-mpeg1-clip65-band-seed0"}
    for (level, rule), name in names.items():
        make(paths, tmp_path / "out", 1, 0, 0, "mpeg1", 96.0, level, "hsn", rule)
        assert f'"test": "{name}"' in (tmp_path / "out" / "index.html").read_text(encoding="utf-8")


def test_make_needs_sufficient_clips(paths, tmp_path):
    with pytest.raises(ValueError, match="sufficient clips"):
        make(paths, tmp_path / "out", 8, 0, seed=0, model="mpeg1", playback_db=96.0)


def test_score_agrees_with_the_limits_of_the_issue():
    # 15 of 20 and 26 of 40 correct answers show a difference. One answer less does not.
    def answers(listener: str, n: int, correct: int) -> pd.DataFrame:
        return pd.DataFrame(
            {"test": "t", "condition": "deletion", "listener": listener, "correct": [1] * correct + [0] * (n - correct)}
        )

    parts = [answers("a", 20, 15), answers("b", 20, 14), answers("c", 40, 26), answers("d", 40, 25)]
    table = score(pd.concat(parts)).set_index("listener")
    assert (table.loc[["a", "c"], "p_value"] < 0.05).all()
    assert (table.loc[["b", "d"], "p_value"] > 0.05).all()
    assert table.loc["all", "trials"] == 120 and table.loc["all", "correct"] == 80
