"""One experiment: sub-threshold deletion on a clip list, and the change of the model output.

Conditions, each compared with the output for the original clip:
- resynthesis: STFT and inverse STFT without a change (the effect of the resynthesis alone)
- deletion: all bins below the masking threshold removed
- random_deletion: the same number of bins per frame and critical band removed at random lines
- between_clips: the original output of a different clip (the between-clip control)

The rows "<condition>_vs_between" of summary.csv give the change as a ratio of the between-clip change,
with the verdict of the refuting rule (docs/refuting_result.md).

A config with the section "codecs" (codec -> bit rates in kbit/s) has one condition for each codec and bit rate
instead, for example mp3_64. The other steps are the same.

If the config has data.truth, the summary also has the error of the model against the truth: the top-1 error, the WER
or the EER. The rows "<condition>_minus_original" give the increase of this error. data.truth is a column of the clip
list: the class of the clip, its text, or 1 and 0 (target and non-target speaker, or bona fide and fake).

In speaker verification, each clip of the list is one trial. The column "enroll" of the list has the other recording
of the trial. It stays unchanged in all conditions, also in the between-clip control.
"""

import copy
import itertools
import json
import platform
import subprocess
import time
from collections.abc import Callable
from dataclasses import dataclass
from math import gcd
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import soundfile as sf
import yaml
from scipy.signal import resample_poly

from inaudible import __version__
from inaudible.codec import encode_decode
from inaudible.data import DOWNLOADS, read_audio
from inaudible.deletion import (
    analyze,
    delete_random,
    delete_subthreshold,
    noise_to_mask,
    resynthesize,
    visqol_mos,
)
from inaudible.masking import build_masking
from inaudible.metrics import (
    CHANGES,
    between_clip_pairs,
    bootstrap_ci,
    bootstrap_ratio_ci,
    bootstrap_statistic_ci,
    cosine_similarity,
    equal_error_rate,
    score_change,
    within_control,
    word_errors,
)
from inaudible.models import AudioModel, build_model

PROJECT_DIR = Path(__file__).resolve().parents[2]
RUNS_DIR = PROJECT_DIR / "jobs" / "runs"
CONDITIONS = ["resynthesis", "deletion", "random_deletion"]


def load_config(codename: str) -> dict:
    matches = sorted(RUNS_DIR.glob(f"*/{codename}.yaml"))
    if len(matches) != 1:
        raise FileNotFoundError(f"need exactly one config for {codename}, found {matches}")
    return read_config(matches[0])


def read_config(path: Path) -> dict:
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    cfg["codename"] = path.stem
    return cfg


def _find(path: str) -> Path:
    """A path of a config is relative to the current folder or to the project folder."""
    return Path(path) if Path(path).exists() else PROJECT_DIR / path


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


def load_variants(config: str) -> list[dict]:
    """Load a job config from its codename or its path. If it has the key "grid", return one config for each variant.

    The grid is a file in the project (jobs/grid.yaml). A check outside the shared grid has its values in the config.
    """
    cfg = read_config(Path(config)) if config.endswith((".yaml", ".yml")) else load_config(config)
    grid = cfg.pop("grid", None)
    if grid is None:
        return [cfg]
    if isinstance(grid, str):
        grid = yaml.safe_load(_find(grid).read_text())
    return expand_grid(cfg, grid)


def _commit() -> str:
    # An installed package is not in the repository, but its folder can be in a different repository of the user.
    if not (PROJECT_DIR / ".git").exists():
        return "unknown"
    out = subprocess.run(["git", "-C", str(PROJECT_DIR), "rev-parse", "HEAD"], capture_output=True, text=True)
    return out.stdout.strip() or "unknown"


def _versions() -> dict[str, str]:
    versions = {"inaudible": __version__, "python": platform.python_version()}
    for name in ["numpy", "scipy", "visqol", "torch", "transformers", "speechbrain"]:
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


AUDIO_SECTIONS = ["seed", "data", "masking", "audibility", "codecs"]


@dataclass
class ProcessedAudio:
    """The clips of one variant after all conditions. The models of one task can share it."""

    settings: dict  # The sections of the config that change the audio.
    clips: pd.DataFrame
    waves: dict[str, list[np.ndarray]]  # condition -> clips, at the sample rate of each clip
    sample_rates: list[int]
    stats: pd.DataFrame
    seconds: float
    enroll: list[tuple[np.ndarray, int]] | None = None  # The other recording of each trial and its sample rate.


def load_clips(cfg: dict, audio_dir: Path) -> tuple[pd.DataFrame, list[Path], list[tuple[np.ndarray, int]] | None]:
    """The clip list, the audio files and the enrollment audio of the trials."""
    # A text can be the word "null", so pandas must not change it to NaN.
    clips = pd.read_csv(_find(cfg["data"]["clip_list"]), keep_default_na=False)
    if clips["filename"].duplicated().any():
        raise ValueError("a clip is two times in the clip list, but the bootstrap needs independent clips")
    if cfg["data"].get("n_clips"):
        clips = clips.iloc[: cfg["data"]["n_clips"]].reset_index(drop=True)
    download = DOWNLOADS[cfg["data"].get("source", "esc50")]
    paths = download(clips["filename"].tolist(), audio_dir)
    enroll = None
    if "enroll" in clips:
        enroll = [read_audio(p) for p in download(clips["enroll"].tolist(), audio_dir)]
    return clips, paths, enroll


def process_clips(cfg: dict, out_dir: Path, audio_dir: Path) -> ProcessedAudio:
    """Apply all conditions to each clip, and write the files of the listening test into out_dir."""
    clips, paths, enroll = load_clips(cfg, audio_dir)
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
            # Clips in different folders can have the same name.
            stem = Path(clips["filename"][i]).with_suffix("").as_posix().replace("/", "_")
            for name, w in [
                ("original", x),
                ("deleted", res.deleted),
                ("residual", x - res.deleted),
                ("random", versions["random_deletion"]),
            ]:
                sf.write(ldir / f"{stem}_{name}.wav", w, sr, subtype="FLOAT")
    settings = {k: copy.deepcopy(cfg.get(k)) for k in AUDIO_SECTIONS}
    return ProcessedAudio(settings, clips, waves, sample_rates, pd.DataFrame(rows), time.time() - t0, enroll)


def process_codecs(cfg: dict, audio_dir: Path) -> ProcessedAudio:
    """Encode and decode each clip with each codec and bit rate.

    The statistics give the real bit rate and the noise of the codec against the masking threshold of the original.
    """
    clips, paths, enroll = load_clips(cfg, audio_dir)
    mcfg = cfg["masking"]
    settings = {f"{codec}_{kbps}": (codec, kbps) for codec, rates in cfg["codecs"].items() for kbps in rates}
    waves: dict[str, list[np.ndarray]] = {c: [] for c in ["original", *settings]}
    sample_rates = []
    rows = []
    t0 = time.time()
    for path in paths:
        x, sr = read_audio(path)
        playback_db, clip_db = playback_level(x, mcfg)
        model = build_masking(mcfg["model"], sr, mcfg["n_fft"], playback_db)
        _, threshold_db = model.threshold(np.abs(analyze(x, mcfg["n_fft"])) ** 2)
        row = {"filename": path.name, "playback_db": playback_db, "clip_spl_db": clip_db}
        waves["original"].append(x)
        for c, (codec, kbps) in settings.items():
            y, row[f"kbps_{c}"] = encode_decode(x, sr, codec, kbps)
            for key, value in noise_to_mask(x, y, threshold_db, model).items():
                row[f"{key}_{c}"] = value
            if cfg.get("audibility", {}).get("visqol", False):
                row[f"visqol_{c}"] = visqol_mos(x, y, sr)
            waves[c].append(y)
        rows.append(row)
        sample_rates.append(sr)
    sections = {k: copy.deepcopy(cfg.get(k)) for k in AUDIO_SECTIONS}
    return ProcessedAudio(sections, clips, waves, sample_rates, pd.DataFrame(rows), time.time() - t0, enroll)


def check_truth(output: str, truth: pd.Series, labels: list[str]) -> None:
    """Find an incorrect truth column before the inference, not after it."""
    if output == "logits" and not set(truth) <= set(labels):
        raise ValueError(f"the model does not have the classes {sorted(set(truth) - set(labels))}")
    if output == "transcripts" and not truth.astype(str).str.strip().all():
        raise ValueError("a clip has no reference text")
    if output in ("scores", "embeddings") and not set(truth) <= {0, 1}:
        raise ValueError("the truth of a score must be 1 or 0")


def error_statistic(output: str, values: Any, truth: pd.Series, labels: list[str]) -> Callable[[np.ndarray], float]:
    """The error rate of a model on a set of clips, as a function of the clip indices."""
    if output == "logits":
        # The model selects one of the classes of the clip list.
        classes = sorted(set(truth))
        top1 = np.array(classes)[values[:, [labels.index(c) for c in classes]].argmax(axis=1)]
        wrong = top1 != truth.to_numpy()
        return lambda idx: float(wrong[idx].mean())
    if output == "transcripts":
        # The WER of a set is the sum of the errors divided by the sum of the words, not the mean over the clips.
        errors, words = word_errors(truth.tolist(), values)
        return lambda idx: float(errors[idx].sum() / words[idx].sum())
    is_target = truth.to_numpy() == 1
    return lambda idx: equal_error_rate(values[idx], is_target[idx])


ERROR_NAMES = {"logits": "top1_error", "transcripts": "wer", "scores": "eer", "embeddings": "eer"}


def run_experiment(
    cfg: dict,
    out_dir: Path,
    audio_dir: Path,
    device: str = "cuda",
    model: AudioModel | None = None,
    audio: ProcessedAudio | None = None,
) -> dict:
    """Run the full pipeline and write the results into out_dir. Returns the summary metrics.

    The deletion and ViSQOL take most of the time, and they do not depend on the model. Thus a job with many
    models can call process_clips() one time for each variant and give the result as audio.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    if audio is None:
        audio = process_codecs(cfg, audio_dir) if "codecs" in cfg else process_clips(cfg, out_dir, audio_dir)
    if audio.settings != {k: cfg.get(k) for k in AUDIO_SECTIONS}:
        raise ValueError(f"the audio has different settings than the config of {cfg.get('codename')}")
    clips, audio_stats = audio.clips, audio.stats

    t0 = time.time()
    if model is None:
        model = build_model(cfg["model"], device)
    t_model_load = time.time() - t0

    t0 = time.time()
    kind = model.output
    predict = getattr(model, kind)
    labels = getattr(model, "labels", [])
    if "truth" in cfg["data"]:
        check_truth(kind, clips[cfg["data"]["truth"]], labels)

    def run_model(waves: list[np.ndarray], sample_rates: list[int]) -> np.ndarray:
        values = predict([_resample(w, sr, model.sample_rate) for w, sr in zip(waves, sample_rates, strict=True)])
        if kind == "transcripts":
            return np.array(values, dtype=object)
        if not np.isfinite(values).all():
            raise ValueError(f"the {kind} of {model.name} are not finite")
        return values

    outputs = {c: run_model(waves, audio.sample_rates) for c, waves in audio.waves.items()}
    texts, scores = {}, {}
    if kind == "transcripts":
        texts = outputs
        outputs = {c: np.array([model.normalize(t) for t in v], dtype=object) for c, v in texts.items()}
    elif kind == "scores":
        scores = outputs
    elif kind == "embeddings":
        if audio.enroll is None:
            raise ValueError("speaker verification needs the column enroll in the clip list")
        enroll = run_model(*map(list, zip(*audio.enroll, strict=True)))
        scores = {c: cosine_similarity(enroll, v) for c, v in outputs.items()}
    t_inference = time.time() - t0

    conditions = [c for c in audio.waves if c != "original"]
    rng = np.random.default_rng(cfg["seed"] + 1)
    partner = between_clip_pairs(len(clips), rng)

    def change(condition: str, order: np.ndarray) -> dict[str, np.ndarray]:
        measures = CHANGES[kind](outputs["original"], outputs[condition][order])
        if kind == "embeddings":
            other = cosine_similarity(enroll, outputs[condition][order])
            measures |= score_change(scores["original"], other)
        return measures

    same = np.arange(len(clips))
    changes = {c: change(c, same) for c in conditions}
    changes["between_clips"] = change("original", partner)

    # Each row of the statistics belongs to the same row of the clip list.
    table = pd.concat([clips, audio_stats.drop(columns="filename")], axis=1)
    if kind == "logits":
        for c in outputs:
            table[f"top1_{c}"] = [model.labels[i] for i in outputs[c].argmax(1)]
    for c, values in texts.items():
        table[f"text_{c}"] = values
    for c, values in scores.items():
        table[f"score_{c}"] = values
    for c, measures in changes.items():
        for m, values in measures.items():
            table[f"{m}_{c}"] = values
    table.to_csv(out_dir / "clips.csv", index=False)

    rows = []
    for c, measures in changes.items():
        for m, values in measures.items():
            mean, lo, hi = bootstrap_ci(values, rng, cfg["metrics"]["n_boot"])
            rows.append({"condition": c, "measure": m, "mean": mean, "ci_low": lo, "ci_high": hi})
    for c in conditions:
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
    if "truth" in cfg["data"]:
        truth = clips[cfg["data"]["truth"]]
        if kind == "transcripts":
            truth = truth.map(model.normalize)
        values_of = scores or outputs
        errors = {c: error_statistic(kind, values_of[c], truth, labels) for c in outputs}
        statistics = dict(errors)
        for c in conditions:
            statistics[f"{c}_minus_original"] = lambda idx, f=errors[c], g=errors["original"]: f(idx) - g(idx)
        for c, statistic in statistics.items():
            mean, lo, hi = bootstrap_statistic_ci(statistic, len(clips), rng, cfg["metrics"]["n_boot"])
            rows.append(
                {"condition": c, "measure": ERROR_NAMES[kind], "mean": mean, "ci_low": lo, "ci_high": hi},
            )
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
    if kind != "transcripts":  # clips.csv has the texts.
        np.savez_compressed(out_dir / f"{kind}.npz", partner=partner, **outputs)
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
