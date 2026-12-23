"""ABX listening test of the sub-threshold deletion (issue #7).

make() writes a folder with a page and its audio files. The listener opens index.html in a browser, compares
A (original), B (deletion) and X (one of the two), and saves the answers as a CSV file.
score() applies the one-sided binomial test to the CSV files.

The order of the clips is the same for each listener. The page selects X at random for each listener.
Some trials are controls: they remove also the bins up to CONTROL_OFFSET_DB above the threshold of CONTROL_MODEL.
If a listener does not hear the controls, the result of this listener does not show that the deletion is inaudible.
The controls test the listener and the headphones. Thus they do not depend on the masking model of the test.
With 12 controls, 10 correct answers show that the listener hears them (p < 0.05).
"""

import argparse
import json
from importlib.resources import files
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
from scipy.signal import resample_poly
from scipy.stats import binomtest

from inaudible.data import CACHE_DIR, DOWNLOADS, read_audio
from inaudible.deletion import RULES, analyze, delete_subthreshold, synthesize
from inaudible.experiment import playback_level
from inaudible.masking import build_masking

CONTROL_MODEL = "mpeg1"
CONTROL_OFFSET_DB = 6.0
TONE_DBFS = -20.0
N_FFT = 512  # The value of all jobs.


def delete_below(x: np.ndarray, sample_rate: int, model: str, playback_db: float, offset_db: float) -> np.ndarray:
    """Remove all bins below the masking threshold plus offset_db."""
    masking = build_masking(model, sample_rate, N_FFT, playback_db)
    spec = analyze(x, N_FFT)
    x_db, threshold = masking.threshold(np.abs(spec) ** 2)
    return synthesize(np.where(x_db >= threshold + offset_db, spec, 0), N_FFT, len(x))


def set_level(x: np.ndarray, playback_db: float, clip_level_db: float) -> np.ndarray:
    """Scale the clip to the SPL clip_level_db. The deletion is then the same as in a job with masking.clip_level_db."""
    _, clip_db = playback_level(x, {"playback_db": playback_db})
    return np.asarray(x * 10 ** ((clip_level_db - clip_db) / 20))


def _true_peak(x: np.ndarray) -> float:
    """The peak between the samples (4x oversampling). The converter of the listener makes this peak."""
    return float(np.abs(resample_poly(x, 4, 1)).max())


def make(
    paths: list[Path],
    out_dir: Path,
    n_trials: int,
    n_controls: int,
    seed: int,
    model: str,
    playback_db: float,
    clip_level_db: float | None = None,
    source: str = "esc50",
    rule: str = "bin",
) -> list[dict]:
    """Write the page and the audio files. Returns the trials."""
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    offsets = np.array([0.0] * n_trials + [CONTROL_OFFSET_DB] * n_controls)
    rng.shuffle(offsets)
    order = iter(rng.permutation(len(paths)))
    trials: list[dict] = []
    for offset in offsets:
        while True:
            path = next(order, None)
            if path is None:
                raise ValueError(f"only {len(trials)} of {len(offsets)} trials: there are not sufficient clips")
            x, sr = read_audio(paths[path])
            if clip_level_db is not None:
                x = set_level(x, playback_db, clip_level_db)
            if offset:
                y = delete_below(x, sr, CONTROL_MODEL, playback_db, offset)
            else:
                y = delete_subthreshold(x, build_masking(model, sr, N_FFT, playback_db), rule).deleted
            # A clip that is too loud for the converter gets a distortion. This can be a cue.
            if max(_true_peak(x), _true_peak(y)) < 1:
                break
        k = len(trials) + 1
        for name, wave in [("a", x), ("b", y)]:
            sf.write(out_dir / f"{k:02d}_{name}.wav", wave, sr, subtype="PCM_24")
        trials.append(
            {"trial": k, "filename": paths[path].name, "condition": "control" if offset else "deletion"},
        )
    t = np.arange(10 * 44100) / 44100
    sf.write(out_dir / "tone.wav", 10 ** (TONE_DBFS / 20) * np.sin(2 * np.pi * 1000 * t), 44100, subtype="PCM_24")
    level = f"{playback_db:g}" if clip_level_db is None else f"clip{clip_level_db:g}"
    setup = {
        "test": f"{source}-{model}-{level}{'-band' if rule == 'band' else ''}-seed{seed}",
        "tone_db": playback_db + TONE_DBFS,
        "trials": trials,
    }
    page = files("inaudible").joinpath("abx.html").read_text(encoding="utf-8")
    (out_dir / "index.html").write_text(page.replace("__SETUP__", json.dumps(setup)), encoding="utf-8")
    return trials


def score(results: pd.DataFrame) -> pd.DataFrame:
    """The one-sided binomial test against 50 %, for each listener and for all listeners together."""
    rows = []
    for (test, condition), group in results.groupby(["test", "condition"]):
        parts = [*group.groupby("listener"), ("all", group)] if group["listener"].nunique() > 1 else []
        for listener, part in parts or group.groupby("listener"):
            n, correct = len(part), int(part["correct"].sum())
            result = binomtest(correct, n, 0.5, alternative="greater")
            rows.append(
                {
                    "test": test,
                    "condition": condition,
                    "listener": listener,
                    "trials": n,
                    "correct": correct,
                    "p_value": result.pvalue,
                    "ci_low": result.proportion_ci(0.95).low,
                }
            )
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="ABX listening test of the sub-threshold deletion")
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("make", help="write the page and the audio files")
    p.add_argument("--source", choices=sorted(DOWNLOADS), default="esc50", help="the source of the clips in --clips")
    p.add_argument("--clips", type=Path, default=Path("data/clips/esc50_t1.csv"))
    p.add_argument("--out", type=Path, default=Path("abx"))
    p.add_argument("--audio", type=Path, help="the folder of the audio files (default: the cache of the source)")
    p.add_argument("--trials", type=int, default=40)
    p.add_argument("--controls", type=int, default=12)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--model", default="mpeg1")
    p.add_argument("--rule", choices=RULES, default="band", help="the rule of delete_subthreshold")
    p.add_argument("--playback-db", type=float, default=96.0, help="SPL of a full-scale sine")
    p.add_argument("--clip-level-db", type=float, help="scale each clip to this SPL (default: keep the levels)")
    p = commands.add_parser("score", help="apply the binomial test to the saved answers")
    p.add_argument("results", type=Path, nargs="+")
    args = parser.parse_args()
    if args.command == "make":
        names = pd.read_csv(args.clips)["filename"].tolist()
        paths = DOWNLOADS[args.source](names, args.audio or CACHE_DIR / args.source)
        make(
            paths,
            args.out,
            args.trials,
            args.controls,
            args.seed,
            args.model,
            args.playback_db,
            args.clip_level_db,
            args.source,
            args.rule,
        )
        print(f"Open {(args.out / 'index.html').resolve()} in a browser.")
    else:
        results = pd.concat([pd.read_csv(f) for f in args.results], ignore_index=True)
        print(score(results).to_string(index=False, float_format="%.3f"))


if __name__ == "__main__":
    main()
