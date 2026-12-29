# Your own model

A model needs one short class. The attribute `output` tells what the model returns. It is also the name of the method:

| `output` | The method returns | Example |
|---|---|---|
| `logits` | an array (clips, classes) | sound tagging |
| `transcripts` | a list of texts | speech recognition |
| `scores` | an array with one score for each clip | deepfake detection |
| `embeddings` | an array (clips, dimensions) | speaker verification |

The class gets a list of mono waveforms at its sample rate. This example is a classifier:

```python
import numpy as np


class MyClassifier:
    name = "my-classifier"
    sample_rate = 16000
    output = "logits"
    labels = ["quiet", "loud"]

    def logits(self, waveforms: list[np.ndarray]) -> np.ndarray:
        level = np.array([np.log10(np.mean(w**2) + 1e-12) for w in waveforms])
        return np.stack([-level, level], axis=1)
```

A classifier also needs `labels`. A speech recognizer also needs the method `normalize(text)`, for example to remove the punctuation.

Give the model to `run_experiment()`:

```python
from pathlib import Path

from inaudible.experiment import load_variants, run_experiment

for cfg in load_variants("my-test.yaml"):
    run_experiment(cfg, Path("results") / cfg["codename"], Path("folder/with/the/clips"), model=MyClassifier())
```

The config is the same as in the [user guide](usage.md). The section `model` is then only a record, for example `model: {name: my-classifier}`.

## Use only one part

```python
from inaudible.data import read_audio
from inaudible.deletion import delete_subthreshold
from inaudible.masking import build_masking

x, sample_rate = read_audio("clip.wav")
masking = build_masking("mpeg1", sample_rate, n_fft=512, playback_db=96.0)
result = delete_subthreshold(x, masking, rule="band")
print(result.fraction_energy_deleted)
```
