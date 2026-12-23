import io
import zipfile

import numpy as np
import pandas as pd
import pytest
import soundfile as sf

from inaudible import data
from inaudible.experiment import PROJECT_DIR

SR = 32000


@pytest.fixture
def annotations(tmp_path):
    """Two recordings. Species "a" has many calls, species "b" has two."""
    rows = [(f"R{r}.flac", 5 * k + 1.0, 5 * k + 2.0, 1000, 2000, "a") for r in (1, 2) for k in range(10)]
    rows += [
        ("R1.flac", 51.0, 52.0, 1000, 2000, "b"),
        ("R2.flac", 54.5, 56.5, 1000, 2000, "b"),  # The centre is in the segment that starts at 55 s.
        ("R1.flac", 3.0, 4.0, 1000, 2000, "c"),  # Two species in one segment.
        ("R2.flac", 61.0, 62.0, 1000, 2000, "????"),
    ]
    path = tmp_path / "annotations.csv"
    pd.DataFrame(rows, columns=["Filename", "Start", "End", "Low", "High", "Species"]).to_csv(path, index=False)
    return path


def test_bird_list_is_balanced_and_has_one_species_per_clip(annotations):
    clips = data.make_bird_list(annotations, n_clips=8, n_listen=2, seed=0)
    assert clips["category"].value_counts().to_dict() == {"a": 6, "b": 2}
    assert clips[clips["category"] == "a"]["recording"].value_counts().to_dict() == {"R1.flac": 3, "R2.flac": 3}
    assert set(clips[clips["category"] == "b"]["filename"]) == {"R1_050.flac", "R2_055.flac"}
    assert not ((clips["recording"] == "R1.flac") & (clips["start_s"] == 0)).any()
    assert clips[clips["listen"] == 1]["category"].is_unique and clips["listen"].sum() == 2


def test_download_hsn_cuts_the_correct_samples(tmp_path, monkeypatch):
    x = np.random.default_rng(0).integers(-(2**15), 2**15, 20 * SR, dtype=np.int16)
    buffer = io.BytesIO()
    sf.write(buffer, x, SR, format="FLAC", subtype="PCM_16")
    with zipfile.ZipFile(tmp_path / "audio.zip", "w") as archive:
        archive.writestr("soundscape_data/R_1.flac", buffer.getvalue())
    monkeypatch.setattr(data, "fetch", lambda *args: tmp_path / "audio.zip")
    paths = data.download_hsn(["R_1_005.flac", "R_1_015.flac"], tmp_path / "clips")
    for path, start in zip(paths, [5, 15], strict=True):
        clip, sr = sf.read(path, dtype="int16")
        assert sr == SR and np.array_equal(clip, x[start * SR : (start + 5) * SR])


def test_the_clip_lists_of_t3():
    esc50 = pd.read_csv(PROJECT_DIR / "data/clips/esc50_t3.csv")
    assert len(esc50) == 300 and set(esc50["fold"]) == {4, 5} and set(esc50["category"].value_counts()) == {6}
    more = pd.read_csv(PROJECT_DIR / "data/clips/esc50_t3_800.csv")
    assert len(more) == 800 and more["filename"].is_unique and set(more["fold"]) == {4, 5}
    assert set(esc50["filename"]) < set(more["filename"])
    birds = pd.read_csv(PROJECT_DIR / "data/clips/hsn_t3.csv")
    assert len(birds) == 300 and birds["filename"].is_unique and birds["listen"].sum() == 10
    more = pd.read_csv(PROJECT_DIR / "data/clips/hsn_t3_800.csv")
    assert len(more) == 800 and more["filename"].is_unique
    assert set(birds["filename"]) < set(more["filename"])
