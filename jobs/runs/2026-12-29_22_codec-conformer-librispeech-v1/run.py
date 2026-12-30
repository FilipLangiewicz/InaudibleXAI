# ruff: noqa: E402
"""T5 (issue #23). MP3 and Opus at 3 bit rates each: the Conformer on the 300 LibriSpeech clips of T3."""

import subprocess
import sys
from pathlib import Path

REPO = "https://github.com/FilipLangiewicz/InaudibleXAI.git"
BRANCH = "t5-codec-asr"
CLONE = "/tmp/repo"  # Not in the output folder, so the clone is not an output.
CODENAME = "codec-conformer-librispeech-v1"
AUDIO = Path("/kaggle/temp/clips")
MAX_HOURS = 10  # Kaggle stops a job after 12 hours and deletes its results.

import torch

assert torch.cuda.is_available(), "no GPU: check the phone verification of the account"
subprocess.run(["git", "clone", "--depth", "1", "--branch", BRANCH, REPO, CLONE], check=True)
head = subprocess.run(["git", "-C", CLONE, "rev-parse", "HEAD"], capture_output=True, text=True)
print("commit", head.stdout.strip(), flush=True)
print(subprocess.run(["ffmpeg", "-version"], capture_output=True, text=True, check=True).stdout.splitlines()[0])
# Kaggle does not have SpeechBrain. The version comes from poetry.lock.
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-e", CLONE, "speechbrain==1.1.2"], check=True)
sys.path.insert(0, f"{CLONE}/src")

from inaudible.experiment import load_config, run_experiment

# A short run finds an error, and shows if the full run is too long.
cfg = load_config(CODENAME)
cfg["data"]["n_clips"] = 4
hours = run_experiment(cfg, Path("/kaggle/temp/smoke"), AUDIO)["time.inference_s"] / 4 * 300 / 3600
print(f"the inference needs {hours:.1f} hours", flush=True)
assert hours < MAX_HOURS
print(run_experiment(load_config(CODENAME), Path("/kaggle/working") / CODENAME, AUDIO))
