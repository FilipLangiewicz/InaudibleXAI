"""The audit of listenable explanations (issue #25).

A listenable explanation is a part of the clip, and the clip is the mix in which a listener hears this part.
The audit measures the share of the energy of the explanation below the masking threshold of the mix. It also makes
the audible variant (the explanation without this energy) and measures the cost of the variant in faithfulness.

The sounds of one explanation:
- full: the explanation of the method
- audible: only the bins of the explanation that a listener can hear in the mix
- random: control for the audible variant, with the same number of bins removed at random lines of the same bands
"""

import json
import time
from collections.abc import Mapping
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import yaml

from inaudible.data import DOWNLOADS, read_audio
from inaudible.deletion import analyze, delete_random, delete_subthreshold, noise_to_mask
from inaudible.experiment import PROJECT_DIR, _commit, _resample, _versions
from inaudible.masking import build_masking
from inaudible.metrics import bootstrap_ci, faithfulness_of_clips
from inaudible.models import AudioClassifier

SOUNDS = ("full", "audible", "random")


def audit_clip(
    mix: np.ndarray,
    explanations: Mapping[str, np.ndarray],
    random_masks: Mapping[str, np.ndarray],
    sample_rate: int,
    masking: dict,
    rng: np.random.Generator,
) -> tuple[dict[str, dict[str, float]], dict[str, dict[str, np.ndarray]]]:
    """The measures and the sounds of each explanation of one clip.

    explanations and random_masks have the same keys, one for each decoder. A random mask has the values of the mask
    of the decoder in random order. It is the control for the share of the energy.
    """
    model = build_masking(masking["model"], sample_rate, masking["n_fft"], masking["playback_db"])
    rule = masking["rule"]
    clip = delete_subthreshold(mix, model, rule)
    rows, sounds = {}, {}
    for key, y in explanations.items():
        res = delete_subthreshold(y, model, rule, clip.threshold_db)
        control = delete_subthreshold(random_masks[key], model, rule, clip.threshold_db)
        power = np.abs(analyze(y, model.n_fft)) ** 2
        rows[key] = {
            "energy_share_of_clip": float(power.sum() / (np.abs(analyze(mix, model.n_fft)) ** 2).sum()),
            "share_below": res.fraction_energy_deleted,
            # The same bins as for the attribution mass: the bins that the deletion removes from the clip.
            "share_in_deleted_bins": float(power[~clip.audible].sum() / max(power.sum(), 1e-30)),
            "share_below_random_mask": control.fraction_energy_deleted,
            "share_below_clip": clip.fraction_energy_deleted,
            "fraction_bins_removed": res.fraction_bins_deleted,
            # The rule "band" gives 0 on the STFT. The resynthesis adds a small part.
            "removed_bands_audible": noise_to_mask(y, res.deleted, clip.threshold_db, model)["fraction_bands_audible"],
        }
        sounds[key] = {"full": y, "audible": res.deleted, "random": delete_random(y, res.audible, model, rng)}
    return rows, sounds


def summarize_audit(
    stats: pd.DataFrame,
    original: np.ndarray,
    inside: Mapping[str, np.ndarray],
    outside: Mapping[str, np.ndarray],
    rng: np.random.Generator,
    n_boot: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The table of the clips and the summary with bootstrap intervals over the clips.

    original has the logits of the clips. For each sound, inside has the logits of the sound, and outside has the
    logits of the clip minus the sound. The cost is the value of a variant minus the value of the full explanation.
    """
    table = stats.copy()
    values: dict[tuple[str, str], np.ndarray] = {("audio", c): stats[c].to_numpy() for c in stats.columns}
    values["audio", "share_below_minus_random_mask"] = (
        stats["share_below"].to_numpy() - stats["share_below_random_mask"].to_numpy()
    )
    measures = {s: faithfulness_of_clips(original, inside[s], outside[s]) for s in SOUNDS}
    for sound, results in measures.items():
        for name, v in results.items():
            table[f"{name}_{sound}"] = v
            values[sound, name] = v
            if sound != "full":
                values[f"{sound}_minus_full", name] = v - measures["full"][name]
    for name in measures["audible"]:
        values["audible_minus_random", name] = measures["audible"][name] - measures["random"][name]
    rows = [
        dict(
            zip(
                ("condition", "measure", "mean", "ci_low", "ci_high"),
                (*key, *bootstrap_ci(v, rng, n_boot)),
                strict=True,
            )
        )
        for key, v in values.items()
    ]
    summary = pd.DataFrame(rows)
    # The rule is in docs/refuting_result.md. The other rows have no verdict.
    rule = summary["measure"] == "share_below_minus_random_mask"
    more = summary["ci_low"] > 0
    summary["verdict"] = np.where(rule, np.where(more, "more than random", "not more than random"), "")
    return table, summary


def process_audit(
    cfg: dict,
    explanations: Mapping[str, np.ndarray],
    random_masks: Mapping[str, np.ndarray],
    model_rate: int,
    audio_dir: Path,
    listening_dir: Path,
) -> tuple[dict[str, pd.DataFrame], dict[str, dict[str, np.ndarray]]]:
    """Run audit_clip() for all clips of one variant of the grid. This part needs no GPU.

    The arrays (clips, samples) of the explanations and of the results have the sample rate of the classifier. The
    threshold uses the sample rate of the clip, as the deletion of the other jobs.
    """
    clips = pd.read_csv(PROJECT_DIR / cfg["data"]["clip_list"])[: cfg["data"].get("n_clips")]
    paths = DOWNLOADS[cfg["data"].get("source", "esc50")](clips["filename"].tolist(), audio_dir)
    rng = np.random.default_rng(cfg["seed"])
    rows: dict[str, list[dict]] = {key: [] for key in explanations}
    sounds: dict[str, dict[str, list[np.ndarray]]] = {key: {s: [] for s in SOUNDS} for key in explanations}
    t0 = time.time()
    for i, (path, is_listen) in enumerate(zip(paths, clips["listen"].astype(bool), strict=True)):
        if i % 50 == 0:
            print(f"{cfg['codename']}: clip {i}/{len(paths)}, {time.time() - t0:.0f} s", flush=True)
        x, sr = read_audio(path)

        def at_clip_rate(waves: Mapping[str, np.ndarray], i: int = i, sr: int = sr, n: int = len(x)) -> dict:
            parts = {key: _resample(w[i].astype(float), model_rate, sr)[:n] for key, w in waves.items()}
            return {key: np.pad(y, (0, n - len(y))) for key, y in parts.items()}

        row, parts = audit_clip(x, at_clip_rate(explanations), at_clip_rate(random_masks), sr, cfg["masking"], rng)
        for key in explanations:
            rows[key].append({"filename": path.name} | row[key])
            for s in SOUNDS:
                sounds[key][s].append(_resample(parts[key][s], sr, model_rate).astype(np.float32))
                if is_listen:
                    listening_dir.mkdir(parents=True, exist_ok=True)
                    sf.write(listening_dir / f"{path.stem}_{key}_{s}.wav", parts[key][s], sr, subtype="FLOAT")
        if is_listen:
            sf.write(listening_dir / f"{path.stem}_mix.wav", x, sr, subtype="FLOAT")
    stats = {key: pd.DataFrame(r).set_index("filename") for key, r in rows.items()}
    return stats, {key: {s: np.stack(w) for s, w in by_sound.items()} for key, by_sound in sounds.items()}


def finish_audit(
    cfg: dict,
    stats: pd.DataFrame,
    sounds: Mapping[str, np.ndarray],
    mixes: np.ndarray,
    classifier: AudioClassifier,
    out_dir: Path,
) -> dict[str, float]:
    """Classify the sounds of one decoder and write the results into out_dir. Returns the means of the summary."""
    original = classifier.logits(list(mixes))
    inside = {s: classifier.logits(list(w)) for s, w in sounds.items()}
    outside = {s: classifier.logits(list(mixes - w)) for s, w in sounds.items()}
    if not all(np.isfinite(v).all() for v in (original, *inside.values(), *outside.values())):
        raise ValueError(f"the logits of {cfg['codename']} are not finite")
    rng = np.random.default_rng(cfg["seed"] + 1)
    table, summary = summarize_audit(stats, original, inside, outside, rng, cfg["metrics"]["n_boot"])
    out_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(out_dir / "clips.csv")
    summary.to_csv(out_dir / "summary.csv", index=False)
    metrics = {f"{r.condition}.{r.measure}": r.mean for r in summary.itertuples()} | {"n_clips": len(table)}
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    (out_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    env = {"commit": _commit(), "model": classifier.name, "versions": _versions()}
    (out_dir / "environment.json").write_text(json.dumps(env, indent=2))
    return metrics
