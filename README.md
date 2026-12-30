# InaudibleXAI

How much of the decision of an audio model, and of its explanation, uses sound that a human cannot hear?

The package `inaudible` removes the sound below the masking threshold from a clip, and measures how much the output of a model changes. It gives controls, bootstrap intervals and a verdict. It accepts classifiers, speech recognizers, detectors and speaker encoders.

## Install and use

```bash
pip install "inaudible @ git+https://github.com/FilipLangiewicz/InaudibleXAI.git"
inaudible delete clip.wav audible.wav
inaudible run my-test.yaml --audio folder/with/the/clips --device cpu
```

- [User guide](docs/usage.md): the config, the results and their meaning.
- [Your own model](docs/own-model.md): one short class for a new model.
- [Hypotheses and decision rules](docs/refuting_result.md)
- [Jobs and results](jobs/JOBS.md): one folder in `jobs/runs/` for each job.

## Results

The table gives the change after the deletion as a part of the change between two different clips. A result up to 5 % is within the margin. Each cell has the values at a playback level of 96 / 92 dB SPL.

| Task | Model | `mpeg1` | `lin_abdulla` |
|---|---|---|---|
| Sound tagging (ESC-50) | AST | 1.7 / 1.8 % | 0.2 / 0.3 % |
| | PANNs | 2.3 / 2.7 % | 1.2 / 1.6 % |
| | BEATs | 3.5 / 3.5 % | 1.6 / 1.5 % |
| Birds (High Sierras) | BirdNET | 4.3 / **10.5 %** | 1.9 / **8.4 %** |
| | AST-BirdSet | **13.0** / **17.7 %** | 4.7 % (not clear) / **9.4 %** |
| | Wav2Vec2-BirdSet | **9.4** / **14.8 %** | 1.3 / 4.3 % |
| Speech recognition (LibriSpeech) | Whisper small | 0.25 / 0.19 % | 0.09 / 0.13 % |
| | wav2vec 2.0 | 0.32 / 0.44 % | 0.26 / 0.31 % |
| | Conformer | 0.06 / 0.05 % | 0.02 / 0.02 % |

- **Bold** values are outside the margin: the 95 % interval is fully above 5 %. The verdict comes from the interval, not from the value alone.
- The measure is the Jensen-Shannon divergence for sound tagging and birds, and the word error rate to the original transcript for speech.
- The bird models use the sound below the threshold. The bird clips are quiet, so more of their sound is below the threshold.
- The speech recognizers also stay within the margin after MP3 and Opus (32 to 128 and 16 to 64 kbit/s). The largest ratio is 0.8 %.
- The ratio is small for speech, because two clips have different sentences. The deletion still changes 0.3 to 13 % of the transcripts.

The results for deepfake detection, speaker verification and the explanations are not complete.

## Develop

```bash
just install   # the environment (Poetry)
just test      # the tests
just tox       # the tests on Python 3.11, 3.12 and 3.13
just lint      # the format, the lint rules and the types
just docs      # the documentation in the browser
just build     # the package in dist/
```

`AGENTS.md` has the rules for the team. `KAGGLE.md` tells how to run a job.

## Team

Joanna Kiesiak, Mikołaj Rowicki, Filip Langiewicz

## Licence

The code has the MIT licence (`LICENSE`). The models and the datasets have their own licences.
