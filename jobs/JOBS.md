# Jobs on Kaggle

The procedure for a job is in `KAGGLE.md` (sections 6 and 8). In short:

1. Commit and push the branch.
2. Add a row to this table with the status `to run`.
3. Push the kernel: `bash jobs/kaggle.sh kernels push -p jobs/runs/<folder>`.
4. Follow it in the background: `bash jobs/wait.sh rozaliachojnacka/inaudiblexai-<job> <job>`.
5. Download the small outputs into `jobs/runs/<folder>/output` and commit them.

## The grid of T3

Each job of T3 to T6 runs the 4 variants of `jobs/grid.yaml`: 2 masking models and 2 playback levels. All variants use the deletion rule `band` (`docs/refuting_result.md`). To use the grid in a job, do these steps:

1. Add the line `grid: jobs/grid.yaml` to the job config.
2. Remove `masking.model`, `masking.playback_db` and `masking.rule` from the job config. The grid sets them.
3. In `run.py`, get the variants with `load_variants(<codename>)`. Use `cfg["codename"]` as the name of the output folder.

```python
from pathlib import Path

from inaudible.experiment import load_variants, run_experiment

for cfg in load_variants("ast-esc50-v5"):
    run_experiment(cfg, Path(f"/kaggle/working/{cfg['codename']}"), audio_dir, device)
```

A check outside the shared grid has its own values in the job config, for example `grid: {masking.model: [mpeg1, lin_abdulla]}`. The key `masking.clip_level_db` gives each clip the same SPL. It replaces `masking.playback_db`.

The codename of a variant is `<codename>-<model>-<level>-<rule>`, for example `ast-esc50-v6-lin_abdulla-92-band`. The jobs before 2026-12-23 used the rule `bin`, and their codenames have no rule. The `config.yaml` of each variant has the key `variant` with its grid values. `just fetch` records each variant as one MLflow run, with the tags `job` and `variant`.

## The codec jobs of T5

A codec job uses the same `run_experiment()`. These lines of the config replace the grid. `docs/refuting_result.md` gives the sources of the bit rates.

```yaml
data:
  truth: text  # the column with the truth, see the start of src/inaudible/experiment.py
masking:  # the reference for the noise of the codec
  n_fft: 512
  model: mpeg1
  playback_db: 96.0
codecs:  # kbit/s, for a mono clip
  mp3: [128, 64, 32]
  opus: [64, 32, 16]
```

`process_codecs()` gives the clips to all models of a job, as `process_clips()` does for the deletion. The machine needs ffmpeg with libmp3lame and libopus. Kaggle has it.

The truth of a sound tagging job must be a class name of the model. `esc50_t3.csv` has the names of ESC-50, so issue #22 needs a list with the AudioSet names.

## The commit of a job

`environment.json` has the commit of each run. On 2026-12-22, we removed an agent session with the text of papers from the history of the branch `t3-tagging-birds`. Thus two commits have a new hash. The folders `src`, `data` and `jobs` of the old and the new commit are the same.

| Job | Commit in `environment.json` | Commit in the repository |
|---|---|---|
| tagging-esc50-v1 | `4f07886` | `987b204` |
| birds-hsn-v1 | `10197af` | `8130b6e` |

## The jobs

Status values: to run, waiting for another job, queued, running, complete, failed, cancelled. The status cell has only one of these values, because `wait.sh` changes it. Put results into the comment.

| Date | Job | Folder | Link | Comment | Status |
|---|---|---|---|---|---|
| 2026-11-05 | ast-esc50-v1 | `2026-11-05_01_ast-esc50-v1` | [inaudiblexai-ast-esc50-v1](https://www.kaggle.com/code/rozaliachojnacka/inaudiblexai-ast-esc50-v1) | T1 prototype: AST on 100 ESC-50 clips, MPEG model 1 at 96 dB SPL. Deletion: top-1 change 0.33 [0.24, 0.42], JS 0.139 [0.107, 0.174]. Between clips: JS 0.893. Resynthesis: 0. 84 % of bins and 16 % of energy deleted, NMR -9.4 dB. 6 min on T4. | complete |
| 2026-11-06 | ast-esc50-v2 | `2026-11-06_02_ast-esc50-v2` | [inaudiblexai-ast-esc50-v2](https://www.kaggle.com/code/rozaliachojnacka/inaudiblexai-ast-esc50-v2) | T1 prototype, second run: the setup of ast-esc50-v1, plus the confidence drop, the band audibility check and the verdict (margin 5 %). Deletion vs between clips (JS): 15.5 % [11.9, 19.4], verdict outside. Confidence drop 0.117 [0.074, 0.162]. Band check: 44 % of cells audible (per bin: 0.5 %). 5 min on T4. | complete |
| 2026-11-16 | ast-esc50-v3abcd | `2026-11-16_03_ast-esc50-v3abcd` | [inaudiblexai-ast-esc50-v3abcd](https://www.kaggle.com/code/rozaliachojnacka/inaudiblexai-ast-esc50-v3abcd) | T2 (issues #9, #10, #11): AST on the 100 ESC-50 clips of T1. Four variants on the CPU: v3a mpeg1 96 dB, v3b mpeg1 92 dB, v3c lin_abdulla 96 dB, v3d lin_abdulla 92 dB. Each variant also measures ViSQOL. Deletion vs between clips (JS): v3a 15.5 % [11.9, 19.4] outside (the same as v2), v3b 16.0 % [12.3, 19.9] outside, v3c 1.3 % [0.6, 2.2] within, v3d 1.6 % [0.9, 2.6] within. Top-1 vs between clips: mpeg1 34 %, lin_abdulla 12 % [5, 19], both outside. ViSQOL of the deletion: v3a 3.26, v3b 3.20, v3c 3.69, v3d 3.58 (resynthesis 4.73). 80 min on 4 CPU cores. AST inference took 58 min, thus a GPU is better for the next job. The outputs record the commit d6395e1. This commit is not on the branch. The commit d880e19 has the same code. | complete |
| 2026-11-16 | ast-esc50-v4abcdef | `2026-11-16_04_ast-esc50-v4abcdef` | [inaudiblexai-ast-esc50-v4abcdef](https://www.kaggle.com/code/rozaliachojnacka/inaudiblexai-ast-esc50-v4abcdef) | T2: a sweep of lower playback levels on the 100 ESC-50 clips of T1, with AST and ViSQOL. v4a, v4b, v4c: mpeg1 at 86, 76, 66 dB. v4d, v4e, v4f: lin_abdulla at 86, 76, 66 dB. AST on 2 GPUs. Deletion vs between clips (JS): mpeg1 16.7 % (86 dB), 19.5 % (76 dB), 23.7 % (66 dB), all outside. lin_abdulla 2.4 % within (86 dB), 6.2 % [3.8, 9.0] unclear (76 dB), 12.0 % [8.1, 16.2] outside (66 dB). Median clip level: 65, 55 and 45 dB SPL. 25 min on T4 x2. AST inference took 1 min instead of 58 min on the CPU. | complete |
| 2026-12-22 | adapters-esc50-v1 | `2026-12-22_05_adapters-esc50-v1` | [inaudiblexai-adapters-esc50-v1](https://www.kaggle.com/code/rozaliachojnacka/inaudiblexai-adapters-esc50-v1) | T2 (issue #8): a check of the adapters of AST, PANNs and BEATs on 10 ESC-50 clips, on the CPU. The job compares PANNs and BEATs with the code of the authors: the largest difference of a probability is 3e-7. Time on the CPU for one clip: AST 2.8 s, PANNs 0.3 s, BEATs 0.5 s. Version 1 failed: the branch did not have the commit. | complete |
| 2026-12-22 | adapters-hsn-v1 | `2026-12-22_06_adapters-hsn-v1` | [inaudiblexai-adapters-hsn-v1](https://www.kaggle.com/code/rozaliachojnacka/inaudiblexai-adapters-hsn-v1) | T3 (issue #14): a check of the adapters of BirdNET, AST-BirdSet and Wav2Vec2-BirdSet on the 300 bird clips, on the CPU. The annotated species is the first of the species of the list in 72 % (BirdNET), 59 % (AST) and 52 % (Wav2Vec2) of the clips. Chance: 6 %. The BirdNET adapter agrees with the complete model (difference 2e-7). The clips are quiet: the median level is -56.5 dBFS. 26 min. | complete |
| 2026-12-22 | tagging-esc50-v1 | `2026-12-22_07_tagging-esc50-v1` | [inaudiblexai-tagging-esc50-v1](https://www.kaggle.com/code/rozaliachojnacka/inaudiblexai-tagging-esc50-v1) | T3 (issue #14). Sound tagging: AST, PANNs and BEATs on 300 ESC-50 clips, 4 variants, with ViSQOL. Deletion vs between clips (JS) at 96 / 92 dB. mpeg1: AST 14.0 / 14.4 %, PANNs 14.2 / 14.8 %, BEATs 22.4 / 23.3 %, all outside. lin_abdulla: AST 1.2 / 1.6 % within, PANNs 2.5 / 3.0 % within, BEATs 3.4 % within / 5.4 % [4.0, 7.0] not clear. Resynthesis: 0.0 %. 52 min on T4 x2. | complete |
| 2026-12-22 | birds-hsn-v1 | `2026-12-22_08_birds-hsn-v1` | [inaudiblexai-birds-hsn-v1](https://www.kaggle.com/code/rozaliachojnacka/inaudiblexai-birds-hsn-v1) | T3 (issue #14). Birds: BirdNET, AST-BirdSet and Wav2Vec2-BirdSet on 300 clips of the High Sierras set, 4 variants, with ViSQOL. Deletion vs between clips (JS) at 96 / 92 dB, all outside. mpeg1: BirdNET 35 / 36 %, AST 75 / 80 %, Wav2Vec2 81 / 91 %. lin_abdulla: BirdNET 9 / 14 %, AST 28 / 44 %, Wav2Vec2 13 / 35 %. The clips are quiet (mean level 42 dB SPL at 96 dB), thus the deletion removes 55 to 77 % of the energy. Resynthesis: 0.0 %. | complete |
| 2026-12-22 | birds-level-hsn-v1 | `2026-12-22_09_birds-level-hsn-v1` | [inaudiblexai-birds-level-hsn-v1](https://www.kaggle.com/code/rozaliachojnacka/inaudiblexai-birds-level-hsn-v1) | T3 (issue #14), sensitivity check: the birds of birds-hsn-v1, but each clip has the level 65 dB SPL. Two variants, with ViSQOL. Deletion vs between clips (JS). mpeg1: BirdNET 29 %, AST 67 %, Wav2Vec2 59 %, all outside. lin_abdulla: BirdNET 4.2 % [3.3, 5.2] not clear, AST 11 % and Wav2Vec2 7 % outside. Energy deleted: 68 % (mpeg1), 42 % (lin_abdulla). ViSQOL of the deletion: 2.8 and 4.1. Resynthesis: 0.0 %. 24 min for the deletion on T4 x2. | complete |
| 2026-12-22 | beats-esc50-v2 | `2026-12-22_10_beats-esc50-v2` | [inaudiblexai-beats-esc50-v2](https://www.kaggle.com/code/rozaliachojnacka/inaudiblexai-beats-esc50-v2) | T3 (issue #14): BEATs with lin_abdulla at 92 dB on 800 ESC-50 clips. The verdict on 300 clips was not clear (5.4 % [4.0, 7.0]). Deletion vs between clips (JS): 5.5 % [4.7, 6.4], not clear. This verdict is final. Top-1 vs between clips: 17 % [15, 20], outside. The 300 clips of tagging-esc50-v1 give the same values (difference 2e-7). No ViSQOL. 5 min for the deletion and the model. | complete |
| 2026-12-23 | tagging-esc50-v2 | `2026-12-23_14_tagging-esc50-v2` | [inaudiblexai-tagging-esc50-v2](https://www.kaggle.com/code/rozaliachojnacka/inaudiblexai-tagging-esc50-v2) | T3 (issue #14). The job tagging-esc50-v1 again with the deletion rule `band`: AST, PANNs and BEATs on 300 ESC-50 clips, 4 variants, with ViSQOL. Deletion vs between clips (JS) at 96 / 92 dB. mpeg1: AST 1.7 / 1.8 %, PANNs 2.3 / 2.7 %, BEATs 3.5 / 3.5 %. lin_abdulla: AST 0.2 / 0.3 %, PANNs 1.2 / 1.6 %, BEATs 1.6 / 1.5 %. All within. Resynthesis: 0.0 %. | complete |
| 2026-12-23 | birds-hsn-v2 | `2026-12-23_15_birds-hsn-v2` | [inaudiblexai-birds-hsn-v2](https://www.kaggle.com/code/rozaliachojnacka/inaudiblexai-birds-hsn-v2) | T3 (issue #14). The job birds-hsn-v1 again with the deletion rule `band`: BirdNET, AST-BirdSet and Wav2Vec2-BirdSet on 300 clips of the High Sierras set, 4 variants, with ViSQOL. Deletion vs between clips (JS) at 96 / 92 dB. mpeg1: BirdNET 4.3 % [3.6, 5.1] not clear / 10.5 % outside, AST 13.0 / 17.7 % outside, Wav2Vec2 9.4 / 14.8 % outside. lin_abdulla: BirdNET 1.9 % within / 8.4 % outside, AST 4.8 % [4.3, 5.3] not clear / 9.4 % outside, Wav2Vec2 1.3 / 4.3 % within. Resynthesis: 0.0 %. 50 min on T4 x2. | complete |
| 2026-12-23 | birds-hsn-v3 | `2026-12-23_16_birds-hsn-v3` | [inaudiblexai-birds-hsn-v3](https://www.kaggle.com/code/rozaliachojnacka/inaudiblexai-birds-hsn-v3) | T3 (issue #14). The second run of the two variants of birds-hsn-v2 with the verdict "not clear", on 800 clips: BirdNET with mpeg1 at 96 dB, AST-BirdSet with lin_abdulla at 96 dB. Without ViSQOL. Deletion vs between clips (JS): BirdNET 4.3 % [3.9, 4.8] within, AST 4.7 % [4.4, 5.02] not clear. These verdicts are final. Top-1 vs between clips: 18 % and 21 %, outside. The 300 clips of birds-hsn-v2 give the same values (difference 2e-6). 48 min on one T4 (22 min for the deletion with mpeg1). | complete |
| 2026-12-29 | adapters-librispeech-v1 | `2026-12-29_17_adapters-librispeech-v1` | [inaudiblexai-adapters-librispeech-v1](https://www.kaggle.com/code/combainsidm/inaudiblexai-adapters-librispeech-v1) | T3 (issue #15): a check of the adapters of Whisper, wav2vec 2.0 and the Conformer on the LibriSpeech clips, on a T4. WER of the originals: Whisper 2.99 %, wav2vec 2.0 3.08 %, Conformer 1.72 %. The Conformer needs 11 s for each clip. | complete |
| 2026-12-29 | asr-librispeech-v1 | `2026-12-29_18_asr-librispeech-v1` | [inaudiblexai-asr-librispeech-v1](https://www.kaggle.com/code/combainsidm/inaudiblexai-asr-librispeech-v1) | T3 (issue #15). ASR: Whisper and wav2vec 2.0 on 300 LibriSpeech clips, 4 variants, with ViSQOL, on the CPU. Deletion vs between clips (WER to the original transcript) at 96 / 92 dB. mpeg1: Whisper 0.25 / 0.19 %, wav2vec 2.0 0.32 / 0.44 %. lin_abdulla: Whisper 0.09 / 0.13 %, wav2vec 2.0 0.26 / 0.31 %. All within. Resynthesis: 0.0 %. The WER against the truth changes by less than 0.1 percentage points, and all intervals include zero. | complete |
| 2026-12-29 | adapters-librispeech-v2 | `2026-12-29_19_adapters-librispeech-v2` | [inaudiblexai-adapters-librispeech-v2](https://www.kaggle.com/code/combainsidm/inaudiblexai-adapters-librispeech-v2) | T3 (issue #15): the check of adapters-librispeech-v1 on the CPU, with 100 clips (Conformer: 40). WER of the originals: Whisper 3.26 %, wav2vec 2.0 3.40 %, Conformer 2.07 %. The Conformer needs 264 s for each clip on the CPU. | complete |
| 2026-12-29 | conformer-librispeech-v1 | `2026-12-29_20_conformer-librispeech-v1` | [inaudiblexai-conformer-librispeech-v1](https://www.kaggle.com/code/combainsidm/inaudiblexai-conformer-librispeech-v1) | T3 (issue #15). ASR: the Conformer on the clips and the variants of asr-librispeech-v1. Version 1 on this account stopped: two variants on one GPU used all of its memory. Version 2 runs one variant on each GPU. Deletion vs between clips (WER to the original transcript) at 96 / 92 dB: mpeg1 0.06 / 0.05 %, lin_abdulla 0.02 / 0.02 %. All within. Resynthesis: 0.0 %. WER of the originals: 1.72 %. It changes by 0.03 percentage points or less, and all intervals include zero. | complete |
| 2026-12-29 | codec-asr-librispeech-v1 | `2026-12-29_21_codec-asr-librispeech-v1` | [inaudiblexai-codec-asr-librispeech-v1](https://www.kaggle.com/code/combainsidm/inaudiblexai-codec-asr-librispeech-v1) | T5 (issue #23). MP3 and Opus at 3 bit rates each: Whisper and wav2vec 2.0 on the 300 LibriSpeech clips, on the CPU. Codec vs between clips (WER to the original transcript): Whisper 0.2 to 0.6 %, wav2vec 2.0 0.1 to 0.8 %, all within. Change of the WER against the truth: at most 0.3 percentage points. Only wav2vec 2.0 with MP3 at 32 kbit/s has an interval above zero (+0.28 [0.02, 0.54]). | complete |
| 2026-12-29 | codec-conformer-librispeech-v1 | `2026-12-29_22_codec-conformer-librispeech-v1` | [inaudiblexai-codec-conformer-librispeech-v1](https://www.kaggle.com/code/combainsidm/inaudiblexai-codec-conformer-librispeech-v1) | T5 (issue #23). MP3 and Opus at 3 bit rates each: the Conformer on the 300 LibriSpeech clips. Codec vs between clips (WER to the original transcript): 0.0 to 0.3 %, all within. Change of the WER against the truth: at most 0.15 percentage points, and no interval is above zero. 7.4 h on one T4. | complete |
