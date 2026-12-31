import io
import tarfile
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


def test_librispeech_list_and_download(tmp_path, monkeypatch):
    archive = tmp_path / "test.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:

        def add(name: str, content: bytes) -> None:
            info = tarfile.TarInfo(name)
            info.size = len(content)
            tar.addfile(info, io.BytesIO(content))

        for speaker, n_clips in [(11, 6), (22, 2), (33, 6)]:
            folder = f"LibriSpeech/test-clean/{speaker}/7"
            names = [f"{speaker}-7-{i:04d}" for i in range(n_clips)]
            add(f"{folder}/{speaker}-7.trans.txt", "".join(f"{n} TEXT OF {n}\n" for n in names).encode())
            for i, name in enumerate(names):
                audio = io.BytesIO()
                # The first clip of speaker 11 is longer than the window of Whisper.
                sf.write(audio, np.zeros(31 * 8000 if name == "11-7-0000" else 800 + i), 8000, format="FLAC")
                add(f"{folder}/{name}.flac", audio.getvalue())
    clips = data.make_librispeech_list(archive, 7, 3, seed=0)
    assert clips["speaker"].value_counts().sort_index().tolist() in ([3, 2, 2], [2, 2, 3])
    assert "11-7-0000.flac" not in set(clips["filename"])
    assert (clips["text"] == "TEXT OF " + clips["filename"].str.removesuffix(".flac")).all()
    assert clips[clips["listen"] == 1]["speaker"].tolist() == [11, 22, 33]
    assert set(clips["filename"]) <= set(data.make_librispeech_list(archive, 10, 0, seed=0)["filename"])

    monkeypatch.setattr(data, "fetch", lambda *_: archive)
    names = clips["filename"].tolist()[::-1]
    paths = data.download_librispeech(names, tmp_path / "clips")
    assert [p.name for p in paths] == names
    assert all(p.exists() for p in paths)
    with pytest.raises(ValueError, match="99-7-0000.flac"):
        data.download_librispeech([*names, "99-7-0000.flac"], tmp_path / "clips")


def asvspoof_protocol() -> str:
    """4 speakers, 8 bona fide clips and 3 clips of each of 3 attacks."""
    lines = [f"S{k % 4} LA_E_{k:03d} - - bonafide" for k in range(8)]
    lines += [f"S{k % 4} LA_E_{100 + 10 * a + k:03d} - A{a:02d} spoof" for a in (7, 8, 9) for k in range(3)]
    return "\n".join(lines) + "\n"


def test_asvspoof_list_is_balanced_and_nested():
    clips = data.make_asvspoof_list(asvspoof_protocol(), n_clips=8, n_listen=2, seed=0)
    assert clips["truth"].value_counts().to_dict() == {1: 4, 0: 4}
    spoof = clips[clips["truth"] == 0]["attack"].value_counts()
    assert set(spoof.index) == {"A07", "A08", "A09"} and spoof.max() - spoof.min() <= 1
    assert clips[clips["truth"] == 1]["speaker"].nunique() == 4
    assert (clips["attack"] == "bonafide").equals(clips["truth"] == 1)
    assert clips[clips["listen"] == 1]["truth"].tolist().count(1) == 1 and clips["listen"].sum() == 2
    longer = data.make_asvspoof_list(asvspoof_protocol(), n_clips=14, n_listen=0, seed=0)
    assert set(clips["filename"]) <= set(longer["filename"])


def test_download_asvspoof_copies_the_clips_from_the_zip(tmp_path, monkeypatch):
    with zipfile.ZipFile(tmp_path / "LA.zip", "w") as archive:
        for name in ("LA_E_001.flac", "LA_E_002.flac"):
            archive.writestr(f"{data.ASVSPOOF_AUDIO}/{name}", name.encode())
    monkeypatch.setattr(data, "asvspoof_zip", lambda: zipfile.ZipFile(tmp_path / "LA.zip"))
    paths = data.download_asvspoof(["LA_E_002.flac"], tmp_path / "clips")
    assert paths[0].read_bytes() == b"LA_E_002.flac"
    assert not list((tmp_path / "clips").glob("*.part"))


def test_remote_file_reads_ranges(monkeypatch):
    content = bytes(range(256)) * 10

    class Response(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return None

    def urlopen(request):
        start, end = map(int, request.get_header("Range").removeprefix("bytes=").split("-"))
        return Response(content[start : end + 1])

    monkeypatch.setattr(data.urllib.request, "urlopen", urlopen)
    f = io.BufferedReader(data.RemoteFile("http://example", len(content)), buffer_size=100)
    f.seek(250)
    assert f.read(20) == content[250:270]
    f.seek(-5, 2)
    assert f.read() == content[-5:]
