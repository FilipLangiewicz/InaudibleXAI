"""T3 (issue #14): a check of the bird adapters on the 300 clips of data/clips/hsn_t3.csv, on the CPU.

Each clip has the calls of one annotated species. The job measures how often a model finds this species.
A wrong preprocessing gives a low value. For BirdNET, the job also compares the adapter with the complete model
of the authors. The result is in adapters.json.
"""

import json
import subprocess
import sys
import time
from pathlib import Path

REPO = "https://github.com/FilipLangiewicz/InaudibleXAI.git"
BRANCH = "t3-tagging-birds"
CLONE = "/tmp/repo"  # Not in the output folder, so the clone is not an output.
NAMES = ["birdnet", "birdset_ast", "birdset_wav2vec2"]


def main() -> None:
    import numpy as np
    import pandas as pd

    from inaudible.data import download_hsn, read_audio
    from inaudible.experiment import _commit, _resample, _versions
    from inaudible.models import build_model

    clips = pd.read_csv(f"{CLONE}/data/clips/hsn_t3.csv")
    t0 = time.time()
    audio = [read_audio(p) for p in download_hsn(clips["filename"].tolist(), Path("/tmp/hsn"))]
    print(f"download: {time.time() - t0:.0f} s", flush=True)
    levels = np.array([10 * np.log10(np.mean(x**2) / 0.5) for x, _ in audio])
    results = {
        "commit": _commit(),
        "versions": _versions(),
        "sample_rates": sorted({sr for _, sr in audio}),
        "level_dbfs": dict(zip(["min", "median", "max"], np.percentile(levels, [0, 50, 100]).round(1), strict=True)),
    }
    species = sorted(set(clips["category"]))
    for name in NAMES:
        model = build_model({"name": name}, "cpu")
        waves = [_resample(x, sr, model.sample_rate) for x, sr in audio]
        t0 = time.time()
        logits = model.logits(waves)
        seconds = time.time() - t0
        assert np.isfinite(logits).all()
        known = [s for s in species if s in model.labels]
        rows = clips["category"].isin(known).to_numpy()
        truth = clips["category"][rows].to_numpy()
        index = [model.labels.index(s) for s in known]
        among_known = np.array(known)[logits[rows][:, index].argmax(1)]
        top1 = np.array(model.labels)[logits[rows].argmax(1)]
        r = {
            "model": model.name,
            "n_classes": logits.shape[1],
            "seconds_per_clip": seconds / len(waves),
            "unknown_species": sorted(set(species) - set(known)),
            "clips": int(rows.sum()),
            "top1_all_classes": float((top1 == truth).mean()),
            f"top1_of_{len(known)}_species": float((among_known == truth).mean()),
            "chance": 1 / len(known),
            "median_top1_probability": float(np.median(1 / (1 + np.exp(-logits.max(1))))),
            "max_difference_single_clip": float(np.abs(model.logits(waves[:1]) - logits[:1]).max()),
        }
        if name == "birdnet":
            import torch

            x = np.stack(waves[:20]).astype(np.float32)
            with torch.inference_mode():
                reference = model.model(torch.from_numpy(x))[0].numpy()
            r["max_difference_to_reference"] = float(np.abs(1 / (1 + np.exp(-logits[:20])) - reference).max())
        results[name] = r
        print(json.dumps(r, indent=2), flush=True)
        Path("/kaggle/working/adapters.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    subprocess.run(["git", "clone", "--depth", "1", "--branch", BRANCH, REPO, CLONE], check=True)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-e", CLONE], check=True)
    sys.path.insert(0, f"{CLONE}/src")
    main()
