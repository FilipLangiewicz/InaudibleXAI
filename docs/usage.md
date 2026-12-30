# User guide

## Remove the inaudible part of a file

```bash
inaudible delete clip.wav audible.wav --model mpeg1 --playback-db 96
```

The command writes the new file, and shows how many bins and how much energy it removed.

| Option | Values | Meaning |
|---|---|---|
| `--model` | `mpeg1`, `lin_abdulla` | The masking model. |
| `--playback-db` | for example 96 or 92 | The sound pressure level of a full-scale sine. A lower level makes more sound inaudible. |
| `--rule` | `band`, `bin` | `band` compares the sum of the removed bins in each critical band with the threshold. `bin` compares each bin alone, and its result can be audible. |

[Hypotheses and decision rules](refuting_result.md) gives the sources of these values.

## Run an experiment

One config file describes one experiment. This example tests AST on your files:

```yaml
seed: 0
data:
  source: local
  clip_list: my_clips.csv
masking:
  model: mpeg1
  playback_db: 96.0
  rule: band
  n_fft: 512
model:
  name: ast
  checkpoint: MIT/ast-finetuned-audioset-10-10-0.4593
metrics:
  n_boot: 10000
  within_margin: 0.05
```

Do these steps:

1. Write the clip list `my_clips.csv`. The column `filename` has the names of the files. The column `listen` has 1 for each clip that you want to hear, and 0 for the others.
2. Write the config, for example `my-test.yaml`.
3. Run the experiment:

    ```bash
    inaudible run my-test.yaml --audio folder/with/the/clips --out results --device cpu
    ```

The results are in `results/my-test/`.

- The path of the clip list is relative to the folder in which you run the command.
- Some models read only the start of a long clip: AST reads 10 s, and Whisper reads 30 s. Cut longer clips first.

### The parts of a config

| Key | Meaning |
|---|---|
| `data.source` | `local` for your files. `esc50`, `hsn` and `librispeech` download the clips of the project. |
| `data.clip_list` | The CSV file with the clips. Each clip can be only one time in the list. |
| `data.truth` | Optional: the column with the correct answer. Then the results also have the error of the model. |
| `masking` | The masking model, the playback level, the deletion rule and the STFT length. |
| `codecs` | Optional: codecs and bit rates, for example `{mp3: [128, 64], opus: [32]}`. They replace the deletion. |
| `audibility.visqol` | Optional: `true` also computes ViSQOL. This is slow. |
| `grid` | Optional: lists of values, for example `{masking.playback_db: [96.0, 92.0]}`. The command runs each combination. Remove these keys from the other sections. |
| `model.name` | `ast`, `panns`, `beats`, `birdnet`, `birdset_ast`, `birdset_wav2vec2`, `whisper`, `wav2vec2` or `conformer`. |
| `metrics` | The number of bootstrap samples and the margin of the verdict. |

## Read the results

| File | Content |
|---|---|
| `summary.csv` | The mean, the 95 % interval and the verdict of each measure. |
| `clips.csv` | The values of each clip. |
| `listening/` | The original, the result, the removed part and the random control of the clips with `listen` = 1. |
| `config.yaml`, `environment.json` | The settings, the commit and the versions of the packages. |
| `metrics.json` | The means of `summary.csv` and the run times. |

These rows of `summary.csv` are the most important:

| `condition` | Meaning |
|---|---|
| `deletion` | The change of the output after the deletion. |
| `random_deletion` | The control: the same number of bins, removed at random. |
| `resynthesis` | The control: the change that the STFT alone makes. It must be near 0. |
| `between_clips` | The control: the change between two different clips. |
| `deletion_vs_between` | The ratio of `deletion` to `between_clips`, with the verdict. |
| `deletion_minus_original` | The increase of the error, if the config has `data.truth`. |

The main measure is `js_divergence` for a classifier, `wer_to_original` for a speech recognizer and `score_change` for a detector or a speaker encoder.

| Verdict | Meaning |
|---|---|
| `within` | The interval is below the margin. The model does not depend on the removed sound. |
| `outside` | The interval is above the margin. The model uses sound below the threshold. |
| `unclear` | The margin is inside the interval. Use more clips. |

!!! warning
    Listen to the clips before you use the verdict. A masking model is not perfect, and the playback level changes the result.

## Run the experiments of the project again

`jobs/runs/` of the repository has one folder for each job, with its configs and its results. In a clone of the repository, give the codename of a config:

```bash
inaudible run wav2vec2-librispeech-v1 --device cuda
```

## Do a listening test

The repository has an ABX test. `just abx` makes the page, and `just abx-score` applies the binomial test to the answers.
