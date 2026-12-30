"""T3 (issue #15). A check of the adapters of Whisper, wav2vec 2.0 and the Conformer on the 300 LibriSpeech clips.

The WER of the original clips must be near the published WER on test-clean. The job also measures the time for one clip.
"""

import json
import subprocess
import sys
from pathlib import Path

REPO = "https://github.com/FilipLangiewicz/InaudibleXAI.git"
BRANCH = "t3-asr"
CLONE = "/tmp/repo"  # Not in the output folder, so the clone is not an output.
AUDIO = Path("/kaggle/temp/clips")
OUT = Path("/kaggle/working/adapters-librispeech-v1")
MODELS = [["whisper", "wav2vec2"], ["conformer"]]  # One list for each GPU.


def run(gpu: int) -> None:
    import time

    sys.path.insert(0, f"{CLONE}/src")
    import pandas as pd

    from inaudible.data import download_librispeech, read_audio
    from inaudible.metrics import word_errors
    from inaudible.models import build_model

    clips = pd.read_csv(f"{CLONE}/data/clips/librispeech_t3.csv", keep_default_na=False)
    waveforms = [read_audio(p)[0] for p in download_librispeech(clips["filename"].tolist(), AUDIO)]
    for name in MODELS[gpu]:
        model = build_model({"name": name}, f"cuda:{gpu}")
        texts, seconds = [], []
        for i, x in enumerate(waveforms):
            t0 = time.time()
            texts += model.transcripts([x])
            seconds.append(time.time() - t0)
            if i % 50 == 0:
                print(name, i, f"{sum(seconds):.0f} s", texts[-1], flush=True)
        # The same clip gives the same text again.
        assert model.transcripts(waveforms[:5]) == texts[:5]
        errors, words = word_errors([model.normalize(t) for t in clips["text"]], [model.normalize(t) for t in texts])
        table = clips.assign(transcript=texts, errors=errors, words=words, seconds=seconds)
        table.to_csv(OUT / f"{name}.csv", index=False)
        result = {"wer": errors.sum() / words.sum(), "seconds_per_clip": sum(seconds) / len(seconds)}
        (OUT / f"{name}.json").write_text(json.dumps(result, indent=2))
        print(name, result, flush=True)


# A new process imports this file again, so the clone and the start must be only in the main process.
if __name__ == "__main__":
    import torch

    assert torch.cuda.device_count() == 2, "this job needs 2 GPUs (T4 x2)"
    subprocess.run(["git", "clone", "--depth", "1", "--branch", BRANCH, REPO, CLONE], check=True)
    head = subprocess.run(["git", "-C", CLONE, "rev-parse", "HEAD"], capture_output=True, text=True)
    print("commit", head.stdout.strip(), flush=True)
    # Kaggle does not have SpeechBrain. The version comes from poetry.lock.
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-e", CLONE, "speechbrain==1.1.2"], check=True)
    sys.path.insert(0, f"{CLONE}/src")
    import pandas as pd

    from inaudible.data import download_librispeech

    OUT.mkdir(parents=True)
    names = pd.read_csv(f"{CLONE}/data/clips/librispeech_t3.csv")["filename"].tolist()
    download_librispeech(names, AUDIO)
    with torch.multiprocessing.get_context("spawn").Pool(2) as pool:
        pool.map(run, range(2))
