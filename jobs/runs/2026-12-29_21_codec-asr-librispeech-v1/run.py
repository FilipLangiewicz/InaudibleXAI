"""T5 (issue #23). MP3 and Opus at 3 bit rates each: Whisper and wav2vec 2.0 on the 300 LibriSpeech clips of T3.

The job uses the CPU, with one process for each model. The Conformer needs a GPU, so it has its own job.
"""

import subprocess
import sys
from pathlib import Path

REPO = "https://github.com/FilipLangiewicz/InaudibleXAI.git"
BRANCH = "t5-codec-asr"
CLONE = "/tmp/repo"  # Not in the output folder, so the clone is not an output.
CODENAMES = ["codec-whisper-librispeech-v1", "codec-wav2vec2-librispeech-v1"]
AUDIO = Path("/kaggle/temp/clips")


def run(codename: str, n_clips: int | None, out: str) -> None:
    import torch

    torch.set_num_threads(2)
    sys.path.insert(0, f"{CLONE}/src")
    from inaudible.experiment import load_config, run_experiment

    cfg = load_config(codename)
    if n_clips:
        cfg["data"]["n_clips"] = n_clips
    print(codename, run_experiment(cfg, Path(out) / codename, AUDIO, "cpu"), flush=True)


# A new process imports this file again, so the clone and the start must be only in the main process.
if __name__ == "__main__":
    import torch

    subprocess.run(["git", "clone", "--depth", "1", "--branch", BRANCH, REPO, CLONE], check=True)
    head = subprocess.run(["git", "-C", CLONE, "rev-parse", "HEAD"], capture_output=True, text=True)
    print("commit", head.stdout.strip(), flush=True)
    print(subprocess.run(["ffmpeg", "-version"], capture_output=True, text=True, check=True).stdout.splitlines()[0])
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-e", CLONE], check=True)
    sys.path.insert(0, f"{CLONE}/src")
    import pandas as pd

    from inaudible.data import download_librispeech

    # One download of the clips, before the processes start.
    names = pd.read_csv(f"{CLONE}/data/clips/librispeech_t3.csv")["filename"].tolist()
    download_librispeech(names, AUDIO)
    with torch.multiprocessing.get_context("spawn").Pool(len(CODENAMES)) as pool:
        # A short run of all models finds an error before the long run.
        pool.starmap(run, [(c, 4, "/kaggle/temp/smoke") for c in CODENAMES])
        print("the short run is complete", flush=True)
        pool.starmap(run, [(c, None, "/kaggle/working") for c in CODENAMES])
