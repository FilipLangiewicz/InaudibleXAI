"""T3 (issue #14): BEATs with lin_abdulla at 92 dB SPL on the 800 clips of ESC-50 folds 4 and 5.
The verdict of this variant in the job tagging-esc50-v1 (300 clips) was "not clear".
"""

import subprocess
import sys
from pathlib import Path

REPO = "https://github.com/FilipLangiewicz/InaudibleXAI.git"
BRANCH = "t3-tagging-birds"
CLONE = "/tmp/repo"  # Not in the output folder, so the clone is not an output.
CODENAME = "beats-esc50-v2"
AUDIO = Path("/kaggle/temp/clips")

subprocess.run(["git", "clone", "--depth", "1", "--branch", BRANCH, REPO, CLONE], check=True)
head = subprocess.run(["git", "-C", CLONE, "rev-parse", "HEAD"], capture_output=True, text=True)
print("commit", head.stdout.strip(), flush=True)
# Editable install: the package finds the clip lists and the configs in the clone.
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-e", CLONE], check=True)
sys.path.insert(0, f"{CLONE}/src")

from inaudible.experiment import load_variants, run_experiment  # noqa: E402

# A short run finds an error before the long run.
for out, n_clips in [("/kaggle/temp/smoke", 4), ("/kaggle/working", None)]:
    for cfg in load_variants(CODENAME):
        if n_clips:
            cfg["data"]["n_clips"] = n_clips
        metrics = run_experiment(cfg, Path(out) / cfg["codename"], AUDIO, "cuda:0")
        print(cfg["codename"], metrics, flush=True)
