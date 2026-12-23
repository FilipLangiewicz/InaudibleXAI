"""Issue #25: check the two decoders of lmac-panns-v1 before the audit.

The job compares float16 with float32 for clean clips and for clips with noise. It finds the layers with outputs
that are too large for float16, and it measures the time of a training step for each precision.
"""

import json
import subprocess
import sys
from pathlib import Path

REPO = "https://github.com/FilipLangiewicz/InaudibleXAI.git"
BRANCH = "t6-lmac"
CLONE = "/tmp/repo"  # Not in the output folder, so the clone is not an output.
CODENAME = "lmac-panns-check-v1"
CACHE = Path("/kaggle/temp/lmac")
OUT = Path("/kaggle/working") / CODENAME


def start(worker: int) -> tuple[dict, str]:
    import torch

    torch.set_num_threads(2)
    torch.cuda.set_device(worker)
    sys.path.insert(0, f"{CLONE}/src")
    from inaudible.experiment import load_config

    return load_config(CODENAME), f"cuda:{worker}"


def silent_share(waves):
    """The share of the frames that have only zeros."""
    frames = waves[:, : waves.shape[1] // 512 * 512].reshape(len(waves), -1, 512)
    return (frames == 0).all(2).mean(1)


def check(worker: int) -> dict:
    cfg, device = start(worker)
    import numpy as np
    import pandas as pd
    import soundfile as sf
    import torch

    from inaudible.cnn14 import HOP, WINDOW
    from inaudible.lmac import LMAC, compute_masks, evaluate, layer_ranges, load_data, load_decoder
    from inaudible.models import PANNsClassifier

    name = cfg["decoders"][worker]
    size, weights = cfg["training"]["batch_size"], cfg["training"]["loss_weights"]
    classifier = PANNsClassifier(device, size)
    parts, _, mix = load_data(cfg, classifier.sample_rate, CACHE)
    clean = parts["valid"]
    silent = silent_share(clean) > 0
    groups = {"mix": mix, "clean": clean, "clean_silent": clean[silent], "clean_not_silent": clean[~silent]}
    path = next(p for p in Path("/kaggle/input").rglob("decoder.pt") if p.parent.name == name)
    decoder = load_decoder(path, device)
    result: dict = {"decoder": name, "n_silent": int(silent.sum()), "n_clips": len(clean)}
    masks, ranges = {}, []
    for precision in ("float32", "float16"):
        lmac = LMAC(classifier.model, decoder, WINDOW, HOP, amp=precision == "float16")
        for group, waves in groups.items():
            if group != "clean":
                ranges.append(layer_ranges(lmac, waves, size).assign(group=group, precision=precision))
            m = compute_masks(lmac, waves, size)
            finite = np.isfinite(m).all((1, 2))
            row = {"n": len(waves), "not_finite": int((~finite).sum())}
            if precision == "float32":
                masks[group] = m
            else:
                difference = np.abs(m[finite] - masks[group][finite])
                row["mean_difference_to_float32"] = float(difference.mean())
                row["largest_difference_to_float32"] = float(difference.max())
            # The loss of "mix" with float16 must be the loss of the training job.
            row |= evaluate(lmac, waves, size, weights, cfg["data"]["seed"])
            result[f"{group}_{precision}"] = row
            print(name, group, precision, {k: round(v, 4) for k, v in row.items()}, flush=True)
    pd.concat(ranges).to_csv(OUT / f"layers_{name}.csv", index=False)
    np.save(CACHE / f"{name}.npy", masks["clean"].astype(np.float16))

    listening = OUT / "listening"
    listening.mkdir(exist_ok=True)
    lmac = LMAC(classifier.model, decoder, WINDOW, HOP)
    for i in [*np.flatnonzero(silent)[:5], *np.flatnonzero(~silent)[:5]]:
        y = lmac.explain(torch.from_numpy(clean[i : i + 1]).to(device))[0].cpu().numpy()
        sf.write(listening / f"clip{i:03d}.wav", clean[i], classifier.sample_rate, subtype="FLOAT")
        sf.write(listening / f"clip{i:03d}_{name}.wav", y, classifier.sample_rate, subtype="FLOAT")
    return result


def measure(worker: int, variant: dict) -> dict:
    """The time of a training step after the first epoch, and the largest memory."""
    cfg, device = start(worker)
    import pandas as pd
    import torch

    from inaudible.lmac import train_decoder

    torch.backends.cudnn.benchmark = variant["benchmark"]
    cfg["data"]["n_noise"] = cfg["timing"]["n_noise"]
    cfg["training"] |= {k: variant[k] for k in ("amp", "amp_decoder")}
    out = Path("/kaggle/temp") / "_".join(f"{k}-{v}" for k, v in variant.items())
    try:
        metrics = train_decoder(cfg, out, CACHE, device)
        seconds = pd.read_csv(out / "history.csv")["seconds"].iloc[-1] / cfg["training"]["steps_per_epoch"]
        result = variant | {"seconds_per_step": float(seconds), "max_memory_gb": metrics["max_memory_gb"]}
    except Exception as e:  # An error here must not delete the results of the check.
        result = variant | {"error": repr(e)[:300]}
    print(result, flush=True)
    return result


# A new process imports this file again, so the clone and the start must be only in the main process.
if __name__ == "__main__":
    import torch

    assert torch.cuda.device_count() == 2, "this job needs 2 GPUs (T4 x2)"
    subprocess.run(["git", "clone", "--depth", "1", "--branch", BRANCH, REPO, CLONE], check=True)
    head = subprocess.run(["git", "-C", CLONE, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    print("commit", head, flush=True)
    # Editable install: the package finds the clip lists and the configs in the clone.
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-e", CLONE, "pytest"], check=True)
    # The local machines have no PyTorch, so these tests run here.
    subprocess.run([sys.executable, "-m", "pytest", "-q", "tests/test_lmac.py"], cwd=CLONE, check=True)
    sys.path.insert(0, f"{CLONE}/src")
    import numpy as np
    import pandas as pd

    from inaudible.data import DOWNLOADS, download_wham_noise
    from inaudible.experiment import load_config
    from inaudible.lmac import load_waves
    from inaudible.models import build_model

    OUT.mkdir(parents=True, exist_ok=True)
    # One download, before the processes start.
    cfg = load_config(CODENAME)
    clips = pd.read_csv(f"{CLONE}/{cfg['data']['clip_list']}")
    DOWNLOADS["esc50"](clips["filename"].tolist(), CACHE)
    for n in (cfg["data"]["n_noise"], cfg["timing"]["n_noise"]):
        download_wham_noise(n, cfg["data"]["seed"], CACHE / "wham")
    build_model({"name": "panns", "batch_size": 16}, "cpu")
    print("the downloads are complete", flush=True)

    summary: dict = {"commit": head, "torch": torch.__version__}
    # A process keeps its GPU memory. Thus each run gets a new process.
    with torch.multiprocessing.get_context("spawn").Pool(2, maxtasksperchild=1) as pool:
        checks = pool.starmap_async(check, [(0,), (1,)], chunksize=1)
        audit = pd.read_csv(f"{CLONE}/{cfg['data']['audit_list']}")["filename"].tolist()
        share = silent_share(load_waves(audit, 44100, CACHE))
        summary["audit_silence"] = {
            "n": len(share),
            "with_silence": int((share > 0).sum()),
            "more_than_10_percent": int((share > 0.1).sum()),
            "more_than_50_percent": int((share > 0.5).sum()),
        }
        print(summary["audit_silence"], flush=True)
        summary["checks"] = checks.get()
        a, b = (np.load(CACHE / f"{name}.npy").astype(np.float32) for name in cfg["decoders"])
        r = [np.corrcoef(x.ravel(), y.ravel())[0, 1] for x, y in zip(a, b, strict=True)]
        summary["correlation_of_the_masks"] = {"median": float(np.median(r)), "smallest": float(np.min(r))}
        (OUT / "metrics.json").write_text(json.dumps(summary, indent=2))
        variants = cfg["timing"]["variants"]
        summary["timing"] = [
            row
            for i in range(0, len(variants), 2)
            for row in pool.starmap(measure, list(enumerate(variants[i : i + 2])), chunksize=1)
        ]
    (OUT / "metrics.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary["timing"], indent=2), flush=True)
