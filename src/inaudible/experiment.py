"""One experiment: sub-threshold deletion on a clip list, and the change of the model output.

Conditions, each compared with the output for the original clip:
- resynthesis: STFT and inverse STFT without a change (the effect of the resynthesis alone)
- deletion: all bins below the masking threshold removed
- random_deletion: the same number of bins per frame and critical band removed at random lines
- between_clips: the original output of a different clip (the between-clip control)

The rows "<condition>_vs_between" of summary.csv give the change as a ratio of the between-clip change,
with the verdict of the refuting rule (docs/refuting_result.md).
"""

import copy
import itertools
import json
import platform
import subprocess
import time
from dataclasses import dataclass
from math import gcd
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import yaml
from scipy.signal import resample_poly

from inaudible.data import DOWNLOADS, read_audio
from inaudible.deletion import delete_random, delete_subthreshold, noise_to_mask, resynthesize, visqol_mos
from inaudible.masking import build_masking
from inaudible.metrics import between_clip_pairs, bootstrap_ci, bootstrap_ratio_ci, output_change, within_control
from inaudible.models import AudioClassifier, build_model

PROJECT_DIR = Path(__file__).resolve().parents[2]
RUNS_DIR = PROJECT_DIR / "jobs" / "runs"
CONDITIONS = ["resynthesis", "deletion", "random_deletion"]


def load_config(codename: str) -> dict:
    matches = sorted(RUNS_DIR.glob(f"*/{codename}.yaml"))
    if len(matches) != 1:
        raise FileNotFoundError(f"need exactly one config for {codename}, found {matches}")
    cfg = yaml.safe_load(matches[0].read_text())
    cfg["codename"] = codename
    return cfg


def _variant_name(value) -> str:
    return f"{value:g}" if isinstance(value, float) else str(value)


def expand_grid(cfg: dict, grid: dict[str, list]) -> list[dict]:
    """Make one config for each combination of the grid values. The grid keys are dotted paths, e.g. masking.model.

    Each variant gets the codename "<codename>-<value>-<value>" and the key "variant" with its grid values.
    """
    variants = []
    for values in itertools.product(*grid.values()):
        variant = copy.deepcopy(cfg)
        for key, value in zip(grid, values, strict=True):
            *parents, leaf = key.split(".")
            section = variant
            for p in parents:
                section = section[p]
            # One source for each value: a key in the grid and in the job config is an error.
            if leaf in section:
                raise ValueError(f"{key} is in the grid and in the config of {cfg['codename']}")
            section[leaf] = value
        variant["job"] = cfg["codename"]
        variant["codename"] = "-".join([cfg["codename"], *map(_variant_name, values)])
        variant["variant"] = dict(zip(grid, values, strict=True))
        variants.append(variant)
    return variants


def load_variants(codename: str) -> list[dict]:
    """Load a job config. If it has the key "grid", return one config for each variant.

    The grid is a file in the project (jobs/grid.yaml). A check outside the shared grid has its values in the config.
    """
    cfg = load_config(codename)
    grid = cfg.pop("grid", None)
    if grid is None:
        return [cfg]
    if isinstance(grid, str):
        grid = yaml.safe_load((PROJECT_DIR / grid).read_text())
    return expand_grid(cfg, grid)


def _commit() -> str:
    out = subprocess.run(["git", "-C", str(PROJECT_DIR), "rev-parse", "HEAD"], capture_output=True, text=True)
    return out.stdout.strip() or "unknown"


def _versions() -> dict[str, str]:
    versions = {"python": platform.python_version()}
    for name in ["numpy", "scipy", "visqol", "torch", "transformers"]:
        try:
            versions[name] = __import__(name).__version__
        except ImportError:
            pass
    return versions


def _resample(x: np.ndarray, sr: int, target: int) -> np.ndarray:
    if sr == target:
        return x
    g = gcd(sr, target)
    return np.asarray(resample_poly(x, target // g, sr // g))


def playback_level(x: np.ndarray, masking: dict) -> tuple[float, float]:
    """The SPL of a full-scale sine and the SPL of the clip.

    playback_db gives one calibration for all clips. clip_level_db gives each clip the same SPL instead, as a listener
    who sets the volume for each clip. The samples do not change, thus the input of the models stays the same.
    """
    if ("playback_db" in masking) == ("clip_level_db" in masking):
        raise ValueError("the section masking needs playback_db or clip_level_db, but not the two")
    # A full-scale sine has a mean square of 0.5.
    level_dbfs = float(10 * np.log10(max(np.mean(x**2), 1e-20) / 0.5))
    playback_db = masking["playback_db"] if "playback_db" in masking else masking["clip_level_db"] - level_dbfs
    return playback_db, playback_db + level_dbfs


AUDIO_SECTIONS = ["seed", "data", "masking", "audibility"]


@dataclass
class ProcessedAudio:
    """The clips of one variant after all conditions. The models of one task can share it."""

    settings: dict  # The sections of the config that change the audio.
    clips: pd.DataFrame
    waves: dict[str, list[np.ndarray]]  # condition -> clips, at the sample rate of each clip
    sample_rates: list[int]
    stats: pd.DataFrame
    seconds: float


def process_clips(cfg: dict, out_dir: Path, audio_dir: Path) -> ProcessedAudio:
    """Apply all conditions to each clip, and write the files of the listening test into out_dir."""
    clips = pd.read_csv(PROJECT_DIR / cfg["data"]["clip_list"])
    if cfg["data"].get("n_clips"):
        clips = clips.iloc[: cfg["data"]["n_clips"]].reset_index(drop=True)
    paths = DOWNLOADS[cfg["data"].get("source", "esc50")](clips["filename"].tolist(), audio_dir)
    mcfg = cfg["masking"]
    use_visqol = cfg.get("audibility", {}).get("visqol", False)
    rng = np.random.default_rng(cfg["seed"])
    waves: dict[str, list[np.ndarray]] = {c: [] for c in ["original", *CONDITIONS]}
    sample_rates = []
    rows = []
    t0 = time.time()
    for i, (path, is_listen) in enumerate(zip(paths, clips["listen"].astype(bool), strict=True)):
        if i % 10 == 0:
            # The Kaggle log shows only the output that a process flushes.
            print(f"{cfg.get('codename', '')}: clip {i}/{len(paths)}, {time.time() - t0:.0f} s", flush=True)
        x, sr = read_audio(path)
        playback_db, clip_db = playback_level(x, mcfg)
        model = build_masking(mcfg["model"], sr, mcfg["n_fft"], playback_db)
        # The configs before 2026-12-23 have no rule. They used the rule "bin".
        res = delete_subthreshold(x, model, mcfg.get("rule", "bin"))
        versions = {
            "original": x,
            "resynthesis": resynthesize(x, mcfg["n_fft"]),
            "deletion": res.deleted,
            "random_deletion": delete_random(x, res.audible, model, rng),
        }
        row = {
            "filename": path.name,
            "playback_db": playback_db,
            "clip_spl_db": clip_db,
            "fraction_bins_deleted": res.fraction_bins_deleted,
            "fraction_energy_deleted": res.fraction_energy_deleted,
        }
        for c in CONDITIONS:
            for key, value in noise_to_mask(x, versions[c], res.threshold_db, model).items():
                row[f"{key}_{c}"] = value
            if use_visqol:
                row[f"visqol_{c}"] = visqol_mos(x, versions[c], sr)
        rows.append(row)
        for c, w in versions.items():
            waves[c].append(w)
        sample_rates.append(sr)
        if is_listen:
            ldir = out_dir / "listening"
            ldir.mkdir(parents=True, exist_ok=True)
            stem = path.stem
            for name, w in [
                ("original", x),
                ("deleted", res.deleted),
                ("residual", x - res.deleted),
                ("random", versions["random_deletion"]),
            ]:
                sf.write(ldir / f"{stem}_{name}.wav", w, sr, subtype="FLOAT")
    settings = {k: copy.deepcopy(cfg.get(k)) for k in AUDIO_SECTIONS}
    return ProcessedAudio(settings, clips, waves, sample_rates, pd.DataFrame(rows), time.time() - t0)


def run_experiment(
    cfg: dict,
    out_dir: Path,
    audio_dir: Path,
    device: str = "cuda",
    model: AudioClassifier | None = None,
    audio: ProcessedAudio | None = None,
) -> dict:
    """Run the full pipeline and write the results into out_dir. Returns the summary metrics.

    The deletion and ViSQOL take most of the time, and they do not depend on the model. Thus a job with many
    models can call process_clips() one time for each variant and give the result as audio.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    if audio is None:
        audio = process_clips(cfg, out_dir, audio_dir)
    if audio.settings != {k: cfg.get(k) for k in AUDIO_SECTIONS}:
        raise ValueError(f"the audio has different settings than the config of {cfg.get('codename')}")
    clips, audio_stats = audio.clips, audio.stats

    t0 = time.time()
    if model is None:
        model = build_model(cfg["model"], device)
    t_model_load = time.time() - t0

    t0 = time.time()
    logits = {
        c: model.logits([_resample(w, sr, model.sample_rate) for w, sr in zip(waves, audio.sample_rates, strict=True)])
        for c, waves in audio.waves.items()
    }
    t_inference = time.time() - t0

    rng = np.random.default_rng(cfg["seed"] + 1)
    partner = between_clip_pairs(len(clips), rng)
    changes = {c: output_change(logits["original"], logits[c]) for c in CONDITIONS}
    changes["between_clips"] = output_change(logits["original"], logits["original"][partner])

    table = clips.merge(audio_stats, on="filename")
    table["top1_original"] = [model.labels[i] for i in logits["original"].argmax(1)]
    table["top1_deletion"] = [model.labels[i] for i in logits["deletion"].argmax(1)]
    for c, measures in changes.items():
        for m, values in measures.items():
            table[f"{m}_{c}"] = values
    table.to_csv(out_dir / "clips.csv", index=False)

    rows = []
    for c, measures in changes.items():
        for m, values in measures.items():
            mean, lo, hi = bootstrap_ci(values, rng, cfg["metrics"]["n_boot"])
            rows.append({"condition": c, "measure": m, "mean": mean, "ci_low": lo, "ci_high": hi})
    for c in CONDITIONS:
        for m, values in changes[c].items():
            ratio, lo, hi = bootstrap_ratio_ci(values, changes["between_clips"][m], rng, cfg["metrics"]["n_boot"])
            verdict = within_control(lo, hi, cfg["metrics"]["within_margin"])
            rows.append(
                {
                    "condition": f"{c}_vs_between",
                    "measure": m,
                    "mean": ratio,
                    "ci_low": lo,
                    "ci_high": hi,
                    "verdict": verdict,
                }
            )
    for col in audio_stats.columns.drop("filename"):
        mean, lo, hi = bootstrap_ci(audio_stats[col].to_numpy(), rng, cfg["metrics"]["n_boot"])
        rows.append({"condition": "audio", "measure": col, "mean": mean, "ci_low": lo, "ci_high": hi})
    summary = pd.DataFrame(rows)
    summary.to_csv(out_dir / "summary.csv", index=False)

    metrics = {f"{r.condition}.{r.measure}": r.mean for r in summary.itertuples()}
    metrics.update(
        {
            "time.model_load_s": t_model_load,
            "time.deletion_s": audio.seconds,
            "time.inference_s": t_inference,
            "n_clips": len(clips),
        }
    )
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    (out_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    env = {"commit": _commit(), "device": device, "model": model.name, "versions": _versions()}
    (out_dir / "environment.json").write_text(json.dumps(env, indent=2))
    np.savez_compressed(out_dir / "logits.npz", partner=partner, **logits)
    return metrics


def log_to_mlflow(out_dir: Path, tracking_uri: str | None = None) -> str:
    """Record a downloaded run in the local MLflow store (default: mlflow.db in the project). Returns the run id."""
    import mlflow

    mlflow.set_tracking_uri(tracking_uri or f"sqlite:///{(PROJECT_DIR / 'mlflow.db').as_posix()}")
    cfg = yaml.safe_load((out_dir / "config.yaml").read_text())
    env = json.loads((out_dir / "environment.json").read_text())
    metrics = json.loads((out_dir / "metrics.json").read_text())
    mlflow.set_experiment(cfg.get("experiment", "inaudible"))
    tags = {"job": cfg.get("job", cfg["codename"])}
    if "variant" in cfg:
        tags["variant"] = ", ".join(f"{k}={v}" for k, v in cfg["variant"].items())
    with mlflow.start_run(run_name=cfg["codename"], tags=tags) as run:
        flat = pd.json_normalize(cfg, sep=".").iloc[0].to_dict()
        mlflow.log_params({**flat, "commit": env["commit"], **{f"version.{k}": v for k, v in env["versions"].items()}})
        mlflow.log_metrics(metrics)
        for name in ["clips.csv", "summary.csv", "config.yaml", "environment.json"]:
            mlflow.log_artifact(str(out_dir / name))
        return str(run.info.run_id)
