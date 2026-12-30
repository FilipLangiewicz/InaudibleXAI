"""The attribution mass below the masking threshold (H2, issue #17) and the noise floor of the random map.

The measure of a map on the common grid is the share of its absolute mass in the bins that the deletion removes
(~Deletion.audible of the rule "band"). The absolute value treats signed maps (IG, LRP, occlusion) and positive
maps (Grad-CAM) the same way.

The noise floor: a random map is compared with the mean of other random maps of the same input type and the same
projection, with the same ratio and the same bootstrap as the real maps. These intervals show how far the ratio of
a map without information goes from 1. The check uses only random maps, so it does not depend on a model.

"python -m inaudible.mass" writes the check into data/checks/random_map_noise.csv.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from inaudible.data import DOWNLOADS, read_audio
from inaudible.deletion import analyze, delete_subthreshold
from inaudible.experiment import playback_level
from inaudible.grid import BandInput, Grid, mel_edges, project_bands, project_waveform
from inaudible.masking import build_masking
from inaudible.metrics import bootstrap_ratio_ci, within_control

PROJECT_DIR = Path(__file__).resolve().parents[2]
N_FFT = 512  # The value of all jobs.
MARGIN = 1.25  # The rule of H2 in docs/refuting_result.md.

# The inputs of the mel models of the project for a clip of 5 s (the values of tests/test_grid.py).
MEL_INPUTS: dict[str, tuple[BandInput, tuple[int, int]]] = {
    "ast": (BandInput(mel_edges(128, 20, 8000), 0.01, 0.0125), (128, 1024)),
    "panns": (BandInput(mel_edges(64, 50, 14000, "slaney"), 0.01), (64, 501)),
    "beats": (BandInput(mel_edges(128, 20, 8000), 0.01, 0.0125), (128, 498)),
    "ast-birdset": (BandInput(mel_edges(128, 0, 16000), 0.01), (128, 1024)),
}
INPUTS = [*MEL_INPUTS, "waveform"]


def inaudible_share(values: np.ndarray, audible: np.ndarray) -> float:
    """The share of the absolute mass of a map on the grid in the bins that the deletion removes."""
    mass = np.abs(values)
    total = mass.sum()
    return float(mass[~audible].sum() / total) if total > 0 else float("nan")


def compare_with_random(
    shares: np.ndarray, random_shares: np.ndarray, rng: np.random.Generator, margin: float = MARGIN
) -> dict[str, float | str]:
    """The rule of H2 for one map method, model and variant (docs/refuting_result.md).

    shares has one value for each clip. random_shares has the shape (clips, random maps), with the same input type
    and the same projection. The verdict is "outside" (H2), "within" (the refuting result) or "unclear".
    """
    ratio, lo, hi = bootstrap_ratio_ci(shares, np.asarray(random_shares).mean(axis=1), rng)
    return {"ratio": ratio, "ci_low": lo, "ci_high": hi, "verdict": within_control(lo, hi, margin)}


def random_map(kind: str, x: np.ndarray, grid: Grid, power: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """A map without information on the grid, with the projection of the input type.

    Mel input: random values for each band and frame. Waveform input: x times a random gradient for each sample.
    """
    if kind == "waveform":
        return project_waveform(x, rng.normal(size=len(x)), grid).values
    source, shape = MEL_INPUTS[kind]
    return project_bands(rng.normal(size=shape), source, grid, power).values


def clip_shares(
    x: np.ndarray, sr: int, n_maps: int, variants: list[tuple[str, float]], rng: np.random.Generator
) -> dict[tuple[str, float, str], np.ndarray]:
    """The share of n_maps random maps of each input type, for each (masking model, playback level)."""
    grid = Grid(N_FFT, sr, len(x))
    power = np.abs(analyze(x, N_FFT)) ** 2
    maps = {kind: [random_map(kind, x, grid, power, rng) for _ in range(n_maps)] for kind in INPUTS}
    out = {}
    for name, level in variants:
        playback_db, _ = playback_level(x, {"playback_db": level})
        audible = delete_subthreshold(x, build_masking(name, sr, N_FFT, playback_db), "band").audible
        for kind, values in maps.items():
            out[name, level, kind] = np.array([inaudible_share(v, audible) for v in values])
    return out


def noise_floor(shares: np.ndarray, n_reference: int, rng: np.random.Generator) -> pd.DataFrame:
    """Ratio and bootstrap interval of each test map against the mean of the reference maps.

    shares has the shape (clips, maps). The first n_reference maps are the reference, each other map is one test map.
    """
    reference = shares[:, :n_reference].mean(axis=1)
    rows = []
    for j in range(n_reference, shares.shape[1]):
        ratio, lo, hi = bootstrap_ratio_ci(shares[:, j], reference, rng)
        rows.append({"test_map": j - n_reference, "ratio": ratio, "ci_low": lo, "ci_high": hi})
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--clips", default="data/clips/esc50_t3.csv")
    parser.add_argument("--source", default="esc50", choices=sorted(DOWNLOADS))
    parser.add_argument("--n-reference", type=int, default=10)
    parser.add_argument("--n-test", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default="data/checks/random_map_noise.csv")
    args = parser.parse_args()

    clips = pd.read_csv(PROJECT_DIR / args.clips)
    paths = DOWNLOADS[args.source](clips["filename"].tolist(), Path.home() / ".cache" / "inaudible" / args.source)
    variants = [(m, level) for m in ("mpeg1", "lin_abdulla") for level in (96.0, 92.0)]
    rng = np.random.default_rng(args.seed)
    per_clip: dict[tuple[str, float, str], list[np.ndarray]] = {}
    for i, path in enumerate(paths):
        if i % 25 == 0:
            print(f"clip {i}/{len(paths)}", flush=True)
        x, sr = read_audio(path)
        for key, shares in clip_shares(x, sr, args.n_reference + args.n_test, variants, rng).items():
            per_clip.setdefault(key, []).append(shares)

    tables = []
    for (name, level, kind), rows in per_clip.items():
        table = noise_floor(np.array(rows), args.n_reference, rng)
        table.insert(0, "random_share", float(np.nanmean(np.array(rows)[:, : args.n_reference])))
        table.insert(0, "input", kind)
        table.insert(0, "playback_db", level)
        table.insert(0, "masking", name)
        tables.append(table)
    out = PROJECT_DIR / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    result = pd.concat(tables, ignore_index=True)
    result.insert(0, "n_clips", len(paths))
    result.insert(0, "clips", args.clips)
    result.to_csv(out, index=False, lineterminator="\n")
    summary = (
        result.assign(halfwidth=(result.ci_high - result.ci_low) / 2)
        .groupby(["masking", "playback_db", "input"])
        .agg(
            random_share=("random_share", "first"),
            min_low=("ci_low", "min"),
            max_high=("ci_high", "max"),
            mean_halfwidth=("halfwidth", "mean"),
        )
    )
    print(summary.round(3).to_string())


if __name__ == "__main__":
    main()
