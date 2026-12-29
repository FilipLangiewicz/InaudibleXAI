"""T3 (issue #15), with the 4 variants of jobs/grid.yaml and the deletion rule "band".
ASR: Whisper and wav2vec 2.0 on 300 LibriSpeech clips, on the CPU. The Conformer needs a GPU, so it has its own job.

The deletion and ViSQOL use the CPU and take most of the time. Thus the job starts one process for each variant,
and the two models of a process share the processed clips.
"""

import subprocess
import sys
from pathlib import Path

REPO = "https://github.com/FilipLangiewicz/InaudibleXAI.git"
BRANCH = "t3-asr"
CLONE = "/tmp/repo"  # Not in the output folder, so the clone is not an output.
CODENAMES = ["whisper-librispeech-v1", "wav2vec2-librispeech-v1"]
AUDIO = Path("/kaggle/temp/clips")
N_VARIANTS = 4


def run(worker: int, n_clips: int | None, out: str) -> None:
    import torch

    # One process for each core: one thread for each process prevents oversubscription.
    torch.set_num_threads(1)
    device = "cpu"
    sys.path.insert(0, f"{CLONE}/src")
    from inaudible.experiment import load_variants, process_clips, run_experiment

    configs = [load_variants(codename)[worker] for codename in CODENAMES]
    for cfg in configs:
        if n_clips:
            cfg["data"]["n_clips"] = n_clips
    # The first model of a variant gets the files of the listening test.
    audio = process_clips(configs[0], Path(out) / configs[0]["codename"], AUDIO)
    for cfg in configs:
        metrics = run_experiment(cfg, Path(out) / cfg["codename"], AUDIO, device, audio=audio)
        print(cfg["codename"], metrics, flush=True)


# A new process imports this file again, so the clone and the start must be only in the main process.
if __name__ == "__main__":
    import torch

    subprocess.run(["git", "clone", "--depth", "1", "--branch", BRANCH, REPO, CLONE], check=True)
    head = subprocess.run(["git", "-C", CLONE, "rev-parse", "HEAD"], capture_output=True, text=True)
    print("commit", head.stdout.strip(), flush=True)
    # Editable install: the package finds the clip lists and the configs in the clone.
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-e", CLONE], check=True)
    sys.path.insert(0, f"{CLONE}/src")
    import pandas as pd

    from inaudible.data import DOWNLOADS
    from inaudible.experiment import load_variants
    from inaudible.models import build_model

    # One download of the clips and the weights, before the processes start.
    configs = [load_variants(codename)[0] for codename in CODENAMES]
    clips = pd.read_csv(f"{CLONE}/{configs[0]['data']['clip_list']}")
    DOWNLOADS[configs[0]["data"]["source"]](clips["filename"].tolist(), AUDIO)
    for cfg in configs:
        build_model(cfg["model"], "cpu")
    with torch.multiprocessing.get_context("spawn").Pool(N_VARIANTS) as pool:
        # A short run of all models finds an error before the long run.
        pool.starmap(run, [(i, 4, "/kaggle/temp/smoke") for i in range(N_VARIANTS)])
        print("the short run is complete", flush=True)
        pool.starmap(run, [(i, None, "/kaggle/working") for i in range(N_VARIANTS)])
