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
