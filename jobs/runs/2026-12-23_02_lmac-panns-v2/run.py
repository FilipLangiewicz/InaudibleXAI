"""Issue #25: the L-MAC decoder for PANNs, 200 epochs, with two seeds. Each GPU trains one decoder.

Half of the clips are clean. The last layer of the decoder uses float32, because it was too large for float16 in v1.

The outputs have the weights (decoder.pt) for the audit. The job needs approximately 4 hours.
"""

import subprocess
import sys
from pathlib import Path

REPO = "https://github.com/FilipLangiewicz/InaudibleXAI.git"
BRANCH = "t6-lmac"
CLONE = "/tmp/repo"  # Not in the output folder, so the clone is not an output.
CODENAMES = ["lmac-panns-v2-s0", "lmac-panns-v2-s1"]
CACHE = Path("/kaggle/temp/lmac")


def run(worker: int, smoke: bool) -> None:
    import torch

    torch.set_num_threads(2)
    device = f"cuda:{worker}"
    torch.cuda.set_device(device)
    sys.path.insert(0, f"{CLONE}/src")
    from inaudible.experiment import load_config
    from inaudible.lmac import train_decoder

    cfg = load_config(CODENAMES[worker])
    out = Path("/kaggle/working")
    if smoke:
        cfg["training"].update({"epochs": 1, "steps_per_epoch": 2})
        out = Path("/kaggle/temp/smoke")
    print(cfg["codename"], train_decoder(cfg, out / cfg["codename"], CACHE, device), flush=True)


# A new process imports this file again, so the clone and the start must be only in the main process.
if __name__ == "__main__":
    import torch

    assert torch.cuda.device_count() == 2, "this job needs 2 GPUs (T4 x2)"
    subprocess.run(["git", "clone", "--depth", "1", "--branch", BRANCH, REPO, CLONE], check=True)
    head = subprocess.run(["git", "-C", CLONE, "rev-parse", "HEAD"], capture_output=True, text=True)
    print("commit", head.stdout.strip(), flush=True)
    # Editable install: the package finds the clip lists and the configs in the clone.
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-e", CLONE, "pytest"], check=True)
    # The local machines have no PyTorch, so these tests run here.
    subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "tests/test_lmac.py", "tests/test_models.py"], cwd=CLONE, check=True
    )
    sys.path.insert(0, f"{CLONE}/src")
    import pandas as pd

    from inaudible.data import DOWNLOADS, download_wham_noise
    from inaudible.experiment import load_config
    from inaudible.models import build_model

    # One download, before the processes start.
    cfg = load_config(CODENAMES[0])
    clips = pd.read_csv(f"{CLONE}/{cfg['data']['clip_list']}")
    DOWNLOADS["esc50"](clips["filename"].tolist(), CACHE)
    download_wham_noise(cfg["data"]["n_noise"], cfg["data"]["seed"], CACHE / "wham")
    panns = build_model({"name": "panns", "batch_size": 16}, "cpu")

    # The spectrum of L-MAC must give the same logits as the adapter of the T3 jobs.
    from inaudible.cnn14 import HOP, WINDOW
    from inaudible.lmac import LMAC, load_waves

    waves = load_waves(clips["filename"].tolist()[:8], panns.sample_rate, CACHE)
    with torch.inference_mode():
        lmac = LMAC(panns.model, torch.nn.Identity(), WINDOW, HOP)
        ours = lmac.classify(lmac.spectrum(torch.from_numpy(waves)).abs())[0]
    difference = float((ours - torch.from_numpy(panns.logits(list(waves)))).abs().max())
    print("largest difference of a logit:", difference, flush=True)
    assert difference < 0.01
    print("the downloads are complete", flush=True)
    # A process keeps its GPU memory. Thus each run gets a new process, or two processes can meet on one GPU.
    with torch.multiprocessing.get_context("spawn").Pool(2, maxtasksperchild=1) as pool:
        # A short run finds an error before the long run.
        pool.starmap(run, [(i, True) for i in range(2)], chunksize=1)
        print("the short run is complete", flush=True)
        pool.starmap(run, [(i, False) for i in range(2)], chunksize=1)
