"""T3 (issue #14): the second run of two variants on 800 clips of the High Sierras set, with the deletion rule "band".
BirdNET with mpeg1 at 96 dB SPL, and AST-BirdSet with lin_abdulla at 96 dB SPL.
The verdict of these variants in the job birds-hsn-v2 (300 clips) was "not clear".
"""

import subprocess
import sys
from pathlib import Path

REPO = "https://github.com/FilipLangiewicz/InaudibleXAI.git"
BRANCH = "t3-birds-800"
CLONE = "/tmp/repo"  # Not in the output folder, so the clone is not an output.
CODENAMES = ["birdnet-hsn-v4", "birdset_ast-hsn-v4"]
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
    for cfg in [cfg for codename in CODENAMES for cfg in load_variants(codename)]:
        if n_clips:
            cfg["data"]["n_clips"] = n_clips
        metrics = run_experiment(cfg, Path(out) / cfg["codename"], AUDIO, "cuda:0")
        print(cfg["codename"], metrics, flush=True)
