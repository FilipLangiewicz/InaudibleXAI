"""T2 (issue #8): a check of the sound tagging adapters on the 10 listening clips of ESC-50, on the CPU.

For PANNs and BEATs, the job also runs the reference code of the authors on the same clips and compares the
probabilities. The result is in adapters.json.
"""

import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

REPO = "https://github.com/FilipLangiewicz/InaudibleXAI.git"
BRANCH = "t2-panns-beats"
CLONE = "/tmp/repo"  # Not in the output folder, so the clone is not an output.
PANNS_CODE = (
    "https://raw.githubusercontent.com/qiuqiangkong/audioset_tagging_cnn/"
    "d2f4b8c18eab44737fcc0de1248ae21eb43f6aa4/pytorch"
)
CONFIGS = [
    {"name": "ast", "checkpoint": "MIT/ast-finetuned-audioset-10-10-0.4593"},
    {"name": "panns"},
    {"name": "beats"},
]


def panns_reference(x):
    import torch

    from inaudible.data import fetch
    from inaudible.models import CNN14_WEIGHTS

    folder = Path("/tmp/panns")
    folder.mkdir(exist_ok=True)
    for name in ["models.py", "pytorch_utils.py"]:
        urllib.request.urlretrieve(f"{PANNS_CODE}/{name}", folder / name)
    sys.path.insert(0, str(folder))
    from models import Cnn14

    model = Cnn14(32000, 1024, 320, 64, 50, 14000, 527)
    model.load_state_dict(torch.load(fetch(*CNN14_WEIGHTS), map_location="cpu", weights_only=True)["model"])
    return model.eval()(x)["clipwise_output"].numpy()


def beats_reference(x, adapter):
    import torch

    return adapter.model.extract_features(x, padding_mask=torch.zeros(x.shape).bool())[0].numpy()


def main() -> None:
    import numpy as np
    import pandas as pd
    import torch

    from inaudible.data import download_esc50, read_audio
    from inaudible.experiment import _commit, _resample, _versions
    from inaudible.models import build_model

    clips = pd.read_csv(f"{CLONE}/data/clips/esc50_t1.csv").query("listen == 1")
    audio = [read_audio(p) for p in download_esc50(clips["filename"].tolist(), Path("/tmp/esc50"))]
    results = {"commit": _commit(), "versions": _versions()}
    for cfg in CONFIGS:
        model = build_model(cfg, "cpu")
        waves = [_resample(x, sr, model.sample_rate) for x, sr in audio]
        t0 = time.time()
        logits = model.logits(waves)
        seconds = time.time() - t0
        probs = 1 / (1 + np.exp(-logits.astype(np.float64)))
        assert logits.shape == (len(clips), 527) and np.isfinite(logits).all()
        r = {
            "model": model.name,
            "seconds_per_clip": seconds / len(waves),
            "top3": {
                c: [f"{model.labels[k]} {p[k]:.3f}" for k in np.argsort(-p)[:3]]
                for c, p in zip(clips["category"], probs, strict=True)
            },
        }
        if cfg["name"] != "ast":
            x = torch.from_numpy(np.stack(waves).astype(np.float32))
            with torch.inference_mode():
                reference = panns_reference(x) if cfg["name"] == "panns" else beats_reference(x, model)
            r["max_difference_to_reference"] = float(np.abs(probs - reference).max())
            # The result for one clip must not depend on the batch.
            r["max_difference_single_clip"] = float(np.abs(model.logits(waves[:1]) - logits[:1]).max())
        results[cfg["name"]] = r
        print(json.dumps(r, indent=2), flush=True)
        Path("/kaggle/working/adapters.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    subprocess.run(["git", "clone", "--depth", "1", "--branch", BRANCH, REPO, CLONE], check=True)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-e", CLONE], check=True)
    # Only for the reference code of PANNs. The adapter does not use it.
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "torchlibrosa==0.1.0"], check=True)
    sys.path.insert(0, f"{CLONE}/src")
    main()
