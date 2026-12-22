"""Clip lists, the download of ESC-50 clips and the download of model files."""

import hashlib
import os
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

# A fixed commit of the ESC-50 repository keeps the clips the same in every run.
ESC50_COMMIT = "33c8ce9eb2cf0b1c2f8bcf322eb349b6be34dbb6"
ESC50_URL = f"https://raw.githubusercontent.com/karolpiczak/ESC-50/{ESC50_COMMIT}"

CACHE_DIR = Path.home() / ".cache" / "inaudible"


def make_esc50_list(meta_csv: str | Path, per_class: int, listen_classes: list[str], seed: int) -> pd.DataFrame:
    """Select per_class clips of each class. Mark the first clip of each listen class for the listening test."""
    meta = pd.read_csv(meta_csv)
    rng = np.random.default_rng(seed)
    rows = []
    for _, group in meta.groupby("target", sort=True):
        rows.append(group.iloc[np.sort(rng.choice(len(group), size=per_class, replace=False))])
    clips = pd.concat(rows, ignore_index=True)[["filename", "fold", "target", "category"]]
    first = ~clips.duplicated("category")
    clips["listen"] = (first & clips["category"].isin(listen_classes)).astype(int)
    return clips


def download_esc50(filenames: list[str], dest: Path) -> list[Path]:
    """Download the clips into dest. A clip that exists already is not downloaded again."""
    dest.mkdir(parents=True, exist_ok=True)
    paths = []
    for name in filenames:
        path = dest / name
        if not path.exists():
            urllib.request.urlretrieve(f"{ESC50_URL}/audio/{name}", path)
        paths.append(path)
    return paths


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
        urllib.request.urlretrieve(url, part)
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
