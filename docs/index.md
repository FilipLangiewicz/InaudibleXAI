# inaudible

This package measures how much the decision of an audio model uses sound that a human cannot hear.

It does these steps:

1. It computes the masking threshold of a clip. Sound below this threshold is inaudible, because louder sound masks it.
2. It removes the sound below the threshold.
3. It compares the output of the model before and after the deletion.
4. It divides this change by the change between two different clips, and gives a 95 % bootstrap interval.

The result is a verdict: the change is `within` or `outside` the margin, or it is `unclear`.

## Install

The package needs Python 3.11, 3.12 or 3.13:

```bash
pip install "inaudible @ git+https://github.com/FilipLangiewicz/InaudibleXAI.git"
```

Some functions need more software:

| Function | Software |
|---|---|
| The models of the project | `pip install torch torchaudio transformers` |
| The Conformer | `pip install speechbrain` |
| The codecs MP3 and Opus | ffmpeg with libmp3lame and libopus |

## First step

Remove the inaudible part of one file, then listen to the two files:

```bash
inaudible delete clip.wav audible.wav
```

The [user guide](usage.md) tells how to run an experiment. The page [Your own model](own-model.md) tells how to test your model.
