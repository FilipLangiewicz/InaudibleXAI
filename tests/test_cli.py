import numpy as np
import pandas as pd
import pytest
import soundfile as sf
import yaml
from test_pipeline import BandEnergyModel, base_config

from inaudible import __version__, experiment
from inaudible.cli import main
from inaudible.deletion import Deletion


@pytest.fixture
def clip(tmp_path):
    t = np.arange(16000) / 16000
    x = 0.5 * np.sin(2 * np.pi * 1000 * t) + 1e-4 * np.random.default_rng(0).standard_normal(16000)
    sf.write(tmp_path / "clip.wav", x, 16000)
    return tmp_path / "clip.wav"


def test_delete_writes_the_audible_part(clip, capsys):
    target = clip.with_name("audible.wav")
    main(["delete", str(clip), str(target), "--model", "lin_abdulla"])
    x, y = sf.read(clip)[0], sf.read(target)[0]
    assert len(y) == len(x)
    assert 0 < np.mean((x - y) ** 2) < 1e-3 * np.mean(x**2)
    assert "energy deleted" in capsys.readouterr().out


def test_run_uses_a_config_and_clips_of_the_user(clip, monkeypatch):
    folder = clip.parent
    x = sf.read(clip)[0]
    sf.write(folder / "other.wav", x[::2], 16000)
    pd.DataFrame({"filename": ["clip.wav", "other.wav"], "listen": 0}).to_csv(folder / "my_clips.csv", index=False)
    cfg = base_config()
    del cfg["codename"]
    cfg["data"] = {"source": "local", "clip_list": "my_clips.csv"}
    cfg["masking"]["playback_db"] = 96.0
    cfg["grid"] = {"masking.model": ["lin_abdulla"]}
    (folder / "test.yaml").write_text(yaml.safe_dump(cfg))
    monkeypatch.setattr(experiment, "build_model", lambda *_: BandEnergyModel())
    # The paths in the config are relative to the current folder.
    monkeypatch.chdir(folder)
    main(["run", "test.yaml", "--audio", ".", "--out", "results", "--device", "cpu"])
    assert (folder / "results" / "test-lin_abdulla" / "summary.csv").exists()


def test_delete_keeps_samples_above_full_scale(clip, monkeypatch):
    level = np.zeros((1, 1))
    loud = Deletion(np.full(16000, 1.5), level == 0, level, level)
    monkeypatch.setattr("inaudible.cli.delete_subthreshold", lambda *_: loud)
    target = clip.with_name("loud.wav")
    main(["delete", str(clip), str(target)])
    assert sf.read(target)[0].max() == 1.5


def test_run_with_a_missing_clip(tmp_path):
    from inaudible.data import DOWNLOADS

    with pytest.raises(FileNotFoundError, match="missing.wav"):
        DOWNLOADS["local"](["missing.wav"], tmp_path)


def test_version(capsys):
    with pytest.raises(SystemExit):
        main(["--version"])
    assert capsys.readouterr().out.strip() == __version__
