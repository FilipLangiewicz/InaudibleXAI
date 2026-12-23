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
| 2026-12-22 | lmac-panns-trial-v1 | `2026-12-22_11_lmac-panns-trial-v1` | [inaudiblexai-lmac-panns-trial-v1](https://www.kaggle.com/code/rozaliachojnacka/inaudiblexai-lmac-panns-trial-v1) | Issue #25, a trial: the L-MAC decoder for PANNs on ESC-50 folds 1 to 3 with WHAM! noise, 10 epochs. v1a uses float16, v1b uses float32. The job measures the time and the memory. Version 1 failed before the training: the server of WHAM! closed a connection. Version 2: an epoch with its validation takes 69 s and 7.7 GB with float16, and 267 s and 11.6 GB with float32. After 10 epochs, the validation loss is 2.1 (float16) and 2.2 (float32). It was 8.4 before the training. The decoder keeps the decision in 65 % of the clips, the random mask in 3 to 5 %. 51 min on T4 x2. | complete |
| 2026-12-22 | lmac-panns-v1 | `2026-12-22_12_lmac-panns-v1` | [inaudiblexai-lmac-panns-v1](https://www.kaggle.com/code/rozaliachojnacka/inaudiblexai-lmac-panns-v1) | Issue #25: the L-MAC decoder for PANNs, 200 epochs, float16, two seeds (one on each GPU). The weights are in the output of the kernel. Version 1 failed after 10 min: two processes used the same GPU, and its memory was full. Version 2: seed 0 trained 200 epochs, the best epoch is 134 (validation loss -2.96). Seed 1 stopped at epoch 101 because the loss was not finite, the best epoch is 95 (-3.08). The decoder keeps the decision in 75 % and 77 % of the clips, the uniform mask in 54 % and 60 %, the random mask in 22 % and 4 %. The explanation has values that are not finite for 2 of 10 clean clips. The two clips have digital silence. Do not use the weights with float16 in the audit. 4.1 h on T4 x2. | complete |
| 2026-12-23 | lmac-panns-check-v1 | `2026-12-23_01_lmac-panns-check-v1` | [inaudiblexai-lmac-panns-check-v1](https://www.kaggle.com/code/rozaliachojnacka/inaudiblexai-lmac-panns-check-v1) | Issue #25: a check of the two decoders of lmac-panns-v1 with float16 and float32, on clean clips and on clips with noise. The job finds the layers that are too large for float16, counts the ESC-50 clips with digital silence, and measures the time of a training step for each precision. With float32, all masks are finite. With float16, 23 and 26 of 121 clean clips have a mask that is not finite. 23 and 25 of them are from the 26 clips with digital silence. Only the last layer of the decoder is too large for float16 (largest output 431182, maximum of float16 65504). 160 of the 800 clips of folds 4 and 5 have digital silence. On clean clips, the decoder keeps the decision in 68 % and 72 % of the clips, the uniform mask in 67 % and 69 %. A training step takes 3.6 to 3.9 s with a float32 decoder and 1.1 s with a float16 decoder. 22 min on T4 x2. |
| 2026-12-23 | lmac-panns-v2 | `2026-12-23_02_lmac-panns-v2` | [inaudiblexai-lmac-panns-v2](https://www.kaggle.com/code/rozaliachojnacka/inaudiblexai-lmac-panns-v2) | Issue #25: the L-MAC decoder for PANNs again, 200 epochs, two seeds (one on each GPU). Different from v1: half of the clips are clean, and the last layer of the decoder uses float32. The weights are in the output of the kernel. | to run |
