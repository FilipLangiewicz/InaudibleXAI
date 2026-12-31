"""Clip lists, the download of the clips and the download of model files.

"python -m inaudible.data" makes the clip lists of T3 again.
"""

import hashlib
import io
import os
import tarfile
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

# A fixed commit of the ESC-50 repository keeps the clips the same in every run.
ESC50_COMMIT = "33c8ce9eb2cf0b1c2f8bcf322eb349b6be34dbb6"
ESC50_URL = f"https://raw.githubusercontent.com/karolpiczak/ESC-50/{ESC50_COMMIT}"

LISTEN_CLASSES = (
    "dog rooster rain sea_waves chirping_birds crying_baby keyboard_typing clock_tick siren church_bells".split()
)

# The High Sierras set (HSN) of BirdSet: 100 soundscapes of 10 min, CC BY 4.0. BirdSet has OGG copies, and a lossy
# codec already removes masked energy. Thus we use the lossless FLAC files of the authors (Clapp et al., 2023).
HSN_URL = "https://zenodo.org/records/7525805/files"
HSN_ANNOTATIONS = (f"{HSN_URL}/annotations.csv?download=1", "md5:0f300f5536784cc34f51f9f42e80756e")
HSN_AUDIO = (f"{HSN_URL}/soundscape_data.zip?download=1", "md5:b7796e5e28d1f6b1a8bb16f0ba294c9d")
BIRD_CLIP_S = 5  # The segments of BirdSet, and the length of an ESC-50 clip.

# LibriSpeech test-clean (Panayotov et al., 2015): 40 speakers, 16 kHz FLAC, CC BY 4.0. No model has trained on it.
# The corpus comes from MP3 files of LibriVox. Thus a lossy codec already changed each clip.
LIBRISPEECH = ("https://www.openslr.org/resources/12/test-clean.tar.gz", "md5:32fa31d27d2e1cad72775fee3f4849a9")
WHISPER_WINDOW_S = 30  # Whisper cuts a longer clip.
# ASVspoof 2019 LA (ODC-By): one zip of 7.6 GB. The jobs read only the files that they need with HTTP range requests.
# The zip has a CRC for each file, and zipfile checks it. The MD5 of the full zip is 30c98f11d8b2bc21f2c257bfd78bb5c5.
ASVSPOOF_LA_URL = "https://datashare.ed.ac.uk/server/api/core/bitstreams/a9f87c35-f055-4015-80e2-2fdff0d46269/content"
ASVSPOOF_LA_SIZE = 7640952520
ASVSPOOF_PROTOCOL = "LA/ASVspoof2019_LA_cm_protocols/ASVspoof2019.LA.cm.eval.trl.txt"
ASVSPOOF_AUDIO = "LA/ASVspoof2019_LA_eval/flac"

CACHE_DIR = Path.home() / ".cache" / "inaudible"


def make_esc50_list(
    meta_csv: str | Path, per_class: int, listen_classes: list[str], seed: int, folds: tuple[int, ...] = (1, 2, 3, 4, 5)
) -> pd.DataFrame:
    """Select per_class clips of each class. Mark the first clip of each listen class for the listening test."""
    meta = pd.read_csv(meta_csv)
    meta = meta[meta["fold"].isin(folds)]
    rng = np.random.default_rng(seed)
    rows = []
    for _, group in meta.groupby("target", sort=True):
        rows.append(group.iloc[np.sort(rng.choice(len(group), size=per_class, replace=False))])
    clips = pd.concat(rows, ignore_index=True)[["filename", "fold", "target", "category"]]
    first = ~clips.duplicated("category")
    clips["listen"] = (first & clips["category"].isin(listen_classes)).astype(int)
    return clips


def make_bird_list(annotations_csv: str | Path, n_clips: int, n_listen: int, seed: int) -> pd.DataFrame:
    """Select segments of 5 s with the calls of exactly one known species.

    The species get the same number of clips, as far as the rare species permit. The clips of a species come from
    as many recordings as possible. One clip of n_listen species is marked for the listening test.
    """
    calls = pd.read_csv(annotations_csv)
    calls.columns = ["recording", "start", "end", "low_hz", "high_hz", "category"]
    # A call belongs to the segment that has its centre.
    calls["start_s"] = ((calls["start"] + calls["end"]) / 2 // BIRD_CLIP_S * BIRD_CLIP_S).astype(int)
    segments = calls.groupby(["recording", "start_s"])["category"].agg(["nunique", "first"]).reset_index()
    segments = segments[(segments["nunique"] == 1) & (segments["first"] != "????")]
    segments = segments.rename(columns={"first": "category"}).drop(columns="nunique")

    rng = np.random.default_rng(seed)
    segments = segments.iloc[rng.permutation(len(segments))]
    # First one clip of each recording, then the second clip of each recording, and the same for the species.
    for keys in [["category", "recording"], ["category"]]:
        segments = segments.iloc[np.argsort(segments.groupby(keys).cumcount(), kind="stable")]
    clips = segments.head(n_clips).sort_values(["recording", "start_s"], ignore_index=True)
    stems = clips["recording"].str.removesuffix(".flac")
    clips["filename"] = stems + "_" + clips["start_s"].map("{:03d}".format) + ".flac"
    species = rng.choice(np.unique(clips["category"]), size=n_listen, replace=False)
    clips["listen"] = (~clips.duplicated("category") & clips["category"].isin(species)).astype(int)
    return clips[["filename", "recording", "start_s", "category", "listen"]]


def make_librispeech_list(archive: Path, n_clips: int, n_listen: int, seed: int) -> pd.DataFrame:
    """Select clips of all speakers, with the same number of clips for each speaker if possible."""
    durations, texts = {}, {}
    with tarfile.open(archive) as tar:
        for member in tar:
            name = Path(member.name).name
            if name.endswith(".flac"):
                durations[name] = sf.info(io.BytesIO(tar.extractfile(member).read())).duration  # type: ignore[union-attr]
            elif name.endswith(".trans.txt"):
                for line in tar.extractfile(member).read().decode().splitlines():  # type: ignore[union-attr]
                    utterance, text = line.split(" ", 1)
                    texts[f"{utterance}.flac"] = text
    clips = pd.DataFrame({"filename": sorted(durations)})
    clips["speaker"] = clips["filename"].str.split("-").str[0].astype(int)
    clips["duration_s"] = clips["filename"].map(durations)
    clips["text"] = clips["filename"].map(texts)
    clips = clips[clips["duration_s"] <= WHISPER_WINDOW_S]

    rng = np.random.default_rng(seed)
    clips = clips.iloc[rng.permutation(len(clips))]
    # First one clip of each speaker, then the second clip of each speaker. Thus a longer list includes a shorter one.
    clips = clips.iloc[np.argsort(clips.groupby("speaker").cumcount(), kind="stable")]
    listen = clips["filename"].head(n_listen)
    clips = clips.head(n_clips).sort_values("filename", ignore_index=True)
    clips["listen"] = clips["filename"].isin(listen).astype(int)
    return clips


def make_asvspoof_list(protocol: str, n_clips: int, n_listen: int, seed: int) -> pd.DataFrame:
    """Select n_clips / 2 bona fide clips and n_clips / 2 spoofed clips of the evaluation partition.

    The spoofed clips have the same number of clips for each attack, as far as n_clips permits. The clips of each
    group come from as many speakers as possible. Thus a longer list includes a shorter one. truth is 1 for a bona fide
    clip, because the models give a high score to bona fide speech.
    """
    rows = [line.split() for line in protocol.splitlines() if line.strip()]
    clips = pd.DataFrame([(r[0], f"{r[1]}.flac", r[3]) for r in rows], columns=["speaker", "filename", "attack"])
    clips["attack"] = clips["attack"].replace("-", "bonafide")
    clips["truth"] = (clips["attack"] == "bonafide").astype(int)

    rng = np.random.default_rng(seed)
    clips = clips.iloc[rng.permutation(len(clips))]
    for keys in [["attack", "speaker"], ["attack"]]:
        clips = clips.iloc[np.argsort(clips.groupby(keys).cumcount(), kind="stable")]
    half = [clips[clips["truth"] == t].head(n_clips // 2) for t in (1, 0)]
    listen = pd.concat([h.head(n_listen // 2) for h in half])["filename"]
    clips = pd.concat(half).sort_values("filename", ignore_index=True)
    clips["listen"] = clips["filename"].isin(listen).astype(int)
    return clips[["filename", "speaker", "attack", "truth", "listen"]]


def download_esc50(filenames: list[str], dest: Path) -> list[Path]:
    """Download the clips into dest. A clip that exists already is not downloaded again."""
    dest.mkdir(parents=True, exist_ok=True)
    paths = []
    for name in filenames:
        path = dest / name
        if not path.exists():
            _download(f"{ESC50_URL}/audio/{name}", path)
        paths.append(path)
    return paths


def download_hsn(filenames: list[str], dest: Path) -> list[Path]:
    """Cut the clips of make_bird_list() from the recordings of the High Sierras set into dest."""
    dest.mkdir(parents=True, exist_ok=True)
    missing: dict[str, list[int]] = {}
    for name in filenames:
        if not (dest / name).exists():
            stem, start = Path(name).stem.rsplit("_", 1)
            missing.setdefault(stem, []).append(int(start))
    if missing:
        with zipfile.ZipFile(fetch(*HSN_AUDIO)) as archive:
            members = {Path(m).stem: m for m in archive.namelist() if m.endswith(".flac")}
            for stem, starts in missing.items():
                with archive.open(members[stem]) as f, sf.SoundFile(f) as recording:
                    for start in sorted(starts):
                        recording.seek(start * recording.samplerate)
                        x = recording.read(BIRD_CLIP_S * recording.samplerate, dtype="int32")
                        path = dest / f"{stem}_{start:03d}.flac"
                        sf.write(path, x, recording.samplerate, subtype=recording.subtype)
    return [dest / name for name in filenames]


def download_librispeech(filenames: list[str], dest: Path) -> list[Path]:
    """Copy the clips of make_librispeech_list() from the archive into dest."""
    dest.mkdir(parents=True, exist_ok=True)
    missing = {name for name in filenames if not (dest / name).exists()}
    if missing:
        with tarfile.open(fetch(*LIBRISPEECH)) as tar:
            for member in tar:
                name = Path(member.name).name
                if name in missing:
                    # If the copy stops, the next call must not find a part of the clip.
                    part = dest / f"{name}.{os.getpid()}.part"
                    part.write_bytes(tar.extractfile(member).read())  # type: ignore[union-attr]
                    part.replace(dest / name)
                    missing.remove(name)
        if missing:
            raise ValueError(f"the archive does not have these clips: {sorted(missing)}")
    return [dest / name for name in filenames]


class RemoteFile(io.RawIOBase):
    """A read-only file on a web server that permits HTTP range requests."""

    def __init__(self, url: str, size: int) -> None:
        self.url, self.size, self.pos = url, size, 0

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = 0) -> int:
        self.pos = {0: offset, 1: self.pos + offset, 2: self.size + offset}[whence]
        return self.pos

    def readinto(self, buffer: memoryview) -> int:  # type: ignore[override]
        end = min(self.pos + len(buffer), self.size)
        if end <= self.pos:
            return 0
        request = urllib.request.Request(self.url, headers={"Range": f"bytes={self.pos}-{end - 1}"})
        with urllib.request.urlopen(request) as response:
            data = response.read()
        if len(data) != end - self.pos:
            raise OSError(f"{self.url}: the server did not give the range {self.pos}-{end - 1}")
        buffer[: len(data)] = data
        self.pos = end
        return len(data)


def asvspoof_zip() -> zipfile.ZipFile:
    return zipfile.ZipFile(io.BufferedReader(RemoteFile(ASVSPOOF_LA_URL, ASVSPOOF_LA_SIZE), buffer_size=1 << 20))


def download_asvspoof(filenames: list[str], dest: Path) -> list[Path]:
    """Copy the clips of make_asvspoof_list() from the zip on the server into dest. The zip is not downloaded."""
    dest.mkdir(parents=True, exist_ok=True)
    missing = [name for name in filenames if not (dest / name).exists()]
    if missing:
        with asvspoof_zip() as archive:
            for name in missing:
                part = dest / f"{name}.{os.getpid()}.part"
                part.write_bytes(archive.read(f"{ASVSPOOF_AUDIO}/{name}"))
                part.replace(dest / name)
    return [dest / name for name in filenames]


def local_files(filenames: list[str], dest: Path) -> list[Path]:
    """The clips of the user. They must be in dest already."""
    paths = [dest / name for name in filenames]
    for path in paths:
        if not path.exists():
            raise FileNotFoundError(path)
    return paths


DOWNLOADS = {
    "local": local_files,
    "esc50": download_esc50,
    "hsn": download_hsn,
    "librispeech": download_librispeech,
    "asvspoof": download_asvspoof,
}


def _download(url: str, path: Path, attempts: int = 5) -> None:
    for attempt in range(attempts):
        try:
            urllib.request.urlretrieve(url, path)
            return
        except urllib.error.URLError:  # Zenodo sometimes gives a 504.
            if attempt == attempts - 1:
                raise
            time.sleep(10 * 2**attempt)


def fetch(url: str, checksum: str, cache: Path = CACHE_DIR) -> Path:
    """Download a model file into the cache and check it. The checksum is "<algorithm>:<hex digest>".

    The folder has the name of the digest of the URL without the file name. Thus the files of one source are together.
    """
    parent, _, name = urllib.parse.urlsplit(url).path.rpartition("/")
    path = cache / hashlib.sha256(parent.encode()).hexdigest()[:12] / urllib.parse.unquote(name)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        # Parallel processes can download the same file. Each one writes its own part file.
        part = path.with_name(f"{path.name}.{os.getpid()}.part")
        _download(url, part)
        algorithm, _, expected = checksum.partition(":")
        with part.open("rb") as f:
            actual = hashlib.file_digest(f, algorithm).hexdigest()
        if actual != expected:
            part.unlink()
            raise ValueError(f"{url}: {algorithm} is {actual}, expected {expected}")
        part.replace(path)
    return path


def read_audio(path: Path) -> tuple[np.ndarray, int]:
    """Read a clip as mono float64 with full scale 1.0."""
    x, sr = sf.read(path, dtype="float64", always_2d=True)
    return x.mean(axis=1), int(sr)


if __name__ == "__main__":
    lists = Path(__file__).resolve().parents[2] / "data" / "clips"
    # The decoders of the listenable maps (issue #25) can use folds 1 to 3 for the training.
    esc50 = make_esc50_list(f"{ESC50_URL}/meta/esc50.csv", 6, LISTEN_CLASSES, seed=0, folds=(4, 5))
    esc50.to_csv(lists / "esc50_t3.csv", index=False, lineterminator="\n")
    # All clips of folds 4 and 5, for a result that is not clear on 300 clips (docs/refuting_result.md).
    esc50 = make_esc50_list(f"{ESC50_URL}/meta/esc50.csv", 16, [], seed=0, folds=(4, 5))
    esc50.to_csv(lists / "esc50_t3_800.csv", index=False, lineterminator="\n")
    birds = make_bird_list(fetch(*HSN_ANNOTATIONS), 300, 10, seed=0)
    birds.to_csv(lists / "hsn_t3.csv", index=False, lineterminator="\n")
    # The same selection with more clips, for a result that is not clear on 300 clips. It includes the 300 clips.
    birds = make_bird_list(fetch(*HSN_ANNOTATIONS), 800, 0, seed=0)
    birds.to_csv(lists / "hsn_t3_800.csv", index=False, lineterminator="\n")
    speech = make_librispeech_list(fetch(*LIBRISPEECH), 300, 10, seed=0)
    speech.to_csv(lists / "librispeech_t3.csv", index=False, lineterminator="\n")
    # The same selection with more clips, for a result that is not clear on 300 clips. It includes the 300 clips.
    speech = make_librispeech_list(fetch(*LIBRISPEECH), 800, 0, seed=0)
    speech.to_csv(lists / "librispeech_t3_800.csv", index=False, lineterminator="\n")
    with asvspoof_zip() as archive:
        protocol = archive.read(ASVSPOOF_PROTOCOL).decode()
    spoof = make_asvspoof_list(protocol, 300, 10, seed=0)
    spoof.to_csv(lists / "asvspoof_t3.csv", index=False, lineterminator="\n")
    # The same selection with more clips, for a result that is not clear on 300 clips. It includes the 300 clips.
    spoof = make_asvspoof_list(protocol, 800, 0, seed=0)
    spoof.to_csv(lists / "asvspoof_t3_800.csv", index=False, lineterminator="\n")
