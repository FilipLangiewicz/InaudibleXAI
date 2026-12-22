"""Clip lists, the download of the clips and the download of model files.

"python -m inaudible.data" makes the clip lists of T3 again.
"""

import hashlib
import http.client
import io
import os
import time
import urllib.parse
import urllib.request
import zipfile
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, TypeVar

import numpy as np
import pandas as pd
import soundfile as sf

T = TypeVar("T")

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

# The noise of WHAM! (Wichern et al., 2019), CC BY-NC 4.0, 16 kHz. The archive has 18 GB. Thus we read only a part.
WHAM_URL = "https://my-bucket-a8b4b49c25c811ee9a7e8bba05fa24c7.s3.amazonaws.com/wham_noise.zip"
WHAM_ETAG = '"03385b2ed63d5db09252d04fe0889148-2170"'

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


def make_lmac_list(meta_csv: str | Path, n_valid: int, seed: int) -> pd.DataFrame:
    """All clips of folds 1 to 3 for the decoder of L-MAC, with at least n_valid clips for the validation.

    Many clips can come from one recording of Freesound (src_file). All clips of a recording are in the same split.
    """
    clips = pd.read_csv(meta_csv)
    clips = clips[clips["fold"].isin((1, 2, 3))].reset_index(drop=True)
    sizes = clips["src_file"].value_counts(sort=False)
    sizes = sizes.iloc[np.random.default_rng(seed).permutation(len(sizes))]
    valid = sizes.index[: int((sizes.cumsum() < n_valid).sum()) + 1]
    clips["split"] = np.where(clips["src_file"].isin(valid), "valid", "train")
    return clips[["filename", "fold", "target", "category", "src_file", "split"]]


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


def download_esc50(filenames: list[str], dest: Path) -> list[Path]:
    """Download the clips into dest. A clip that exists already is not downloaded again."""
    dest.mkdir(parents=True, exist_ok=True)

    def get(name: str) -> Path:
        if not (dest / name).exists():
            _download(f"{ESC50_URL}/audio/{name}", dest / name)
        return dest / name

    with ThreadPoolExecutor(16) as pool:
        return list(pool.map(get, filenames))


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


DOWNLOADS = {"esc50": download_esc50, "hsn": download_hsn}


def _retry(action: Callable[[], T], wait_s: float, attempts: int = 6) -> T:
    """Zenodo sometimes gives a 504, and S3 sometimes closes a connection."""
    for attempt in range(attempts - 1):
        try:
            return action()
        except (OSError, http.client.HTTPException):
            time.sleep(wait_s * 2**attempt)
    return action()


def _download(url: str, path: Path) -> None:
    _retry(lambda: urllib.request.urlretrieve(url, path), wait_s=5)


class RemoteFile(io.RawIOBase):
    """A file on a server that permits range requests. zipfile can read one member without the complete archive."""

    def __init__(self, url: str, etag: str) -> None:
        self.url, self.position = url, 0
        headers, _ = self._request(urllib.request.Request(url, method="HEAD"))
        if headers["ETag"] != etag:
            raise ValueError(f"{url} changed: the ETag is {headers['ETag']}, expected {etag}")
        self.size = int(headers["Content-Length"])

    @staticmethod
    def _request(request: urllib.request.Request) -> tuple[Any, bytes]:
        def send() -> tuple[Any, bytes]:
            with urllib.request.urlopen(request, timeout=60) as r:
                return r.headers, r.read()

        return _retry(send, wait_s=1)

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.position

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        self.position = offset + {io.SEEK_SET: 0, io.SEEK_CUR: self.position, io.SEEK_END: self.size}[whence]
        return self.position

    def readinto(self, buffer) -> int:  # type: ignore[no-untyped-def]
        end = min(self.position + len(buffer), self.size)
        if end <= self.position:
            return 0
        byte_range = {"Range": f"bytes={self.position}-{end - 1}"}
        _, data = self._request(urllib.request.Request(self.url, headers=byte_range))
        buffer[: len(data)] = data
        self.position += len(data)
        return len(data)


def download_wham_noise(n_files: int, seed: int, dest: Path, threads: int = 8) -> list[Path]:
    """Download n_files random files of the training part of WHAM!. zipfile checks the CRC of each file."""
    dest.mkdir(parents=True, exist_ok=True)

    def open_archive() -> zipfile.ZipFile:
        return zipfile.ZipFile(io.BufferedReader(RemoteFile(WHAM_URL, WHAM_ETAG), 1 << 20))

    names = sorted(m for m in open_archive().namelist() if "/tr/" in m and m.endswith(".wav"))
    chosen = [names[i] for i in np.sort(np.random.default_rng(seed).choice(len(names), n_files, replace=False))]

    def get(part: list[str]) -> None:
        # Each thread has its own archive, because the position in the file is not safe for threads.
        with open_archive() as archive:
            for name in part:
                path = dest / Path(name).name
                if not path.exists():
                    path.with_suffix(".part").write_bytes(archive.read(name))
                    path.with_suffix(".part").replace(path)

    with ThreadPoolExecutor(threads) as pool:
        list(pool.map(get, [chosen[i::threads] for i in range(threads)]))
    return [dest / Path(name).name for name in chosen]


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
    # The decoders of the listenable maps (issue #25) use folds 1 to 3 for the training.
    esc50 = make_esc50_list(f"{ESC50_URL}/meta/esc50.csv", 6, LISTEN_CLASSES, seed=0, folds=(4, 5))
    esc50.to_csv(lists / "esc50_t3.csv", index=False, lineterminator="\n")
    # All clips of folds 4 and 5, for a result that is not clear on 300 clips (docs/refuting_result.md).
    esc50 = make_esc50_list(f"{ESC50_URL}/meta/esc50.csv", 16, [], seed=0, folds=(4, 5))
    esc50.to_csv(lists / "esc50_t3_800.csv", index=False, lineterminator="\n")
    lmac = make_lmac_list(f"{ESC50_URL}/meta/esc50.csv", 120, seed=0)
    lmac.to_csv(lists / "esc50_lmac.csv", index=False, lineterminator="\n")
    birds = make_bird_list(fetch(*HSN_ANNOTATIONS), 300, 10, seed=0)
    birds.to_csv(lists / "hsn_t3.csv", index=False, lineterminator="\n")
