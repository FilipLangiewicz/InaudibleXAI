"""Adapters for the audio models. A new model needs one short class with the interface AudioClassifier."""

import itertools
import sys
from collections.abc import Iterator
from typing import Any, Protocol

import numpy as np
import pandas as pd

from inaudible.data import fetch

# The class list of AudioSet: index, mid, display name.
AUDIOSET_LABELS = (
    "https://raw.githubusercontent.com/qiuqiangkong/audioset_tagging_cnn/"
    "d2f4b8c18eab44737fcc0de1248ae21eb43f6aa4/metadata/class_labels_indices.csv",
    "sha256:cdd1049833c4b86127c2773ac0d14a2754b6a6d0d1798002ed5c66e699708429",
)
CNN14_WEIGHTS = (
    "https://zenodo.org/records/3987831/files/Cnn14_mAP%3D0.431.pth?download=1",
    "md5:541141fa2ee191a88f24a3219fff024e",
)
BEATS_CODE = "https://raw.githubusercontent.com/microsoft/unilm/732d834db70ee0fc3886b4bcbcfb4ce7fb829be2/beats"
BEATS_FILES = {
    "BEATs.py": "sha256:27f289db7c56ce26f2ceb50d3719854b91b2dec1c2830d8b1dd8de1bbee19eeb",
    "backbone.py": "sha256:31c0378379a7e0f1d1069f9da444fb86890fe1ea078959a2dcd39640cdcadbaa",
    "modules.py": "sha256:edeb6b6cd6a784da749f932c3e0783c0bce556fc768d0d23a4d53d4b819eb424",
}
# The official OneDrive link does not permit a download by a script. Two independent copies on Hugging Face
# (WeiChihChen/... and THUdyh/Ola_speech_encoders) have this hash.
BEATS_WEIGHTS = (
    "https://huggingface.co/WeiChihChen/BEATs_iter3_plus_AS2M_finetuned_on_AS2M_cpt2/resolve/"
    "172e4071a2912392d9151c70750b9a12f55fc54e/BEATs_iter3_plus_AS2M_finetuned_on_AS2M_cpt2.pt",
    "sha256:e5815275a04b6885e7b8af63d120b29bffae2cd2225cf4915e1ec6d819d3022c",
)


class AudioClassifier(Protocol):
    """A model that takes mono waveforms at its sample rate and returns one logit vector per clip."""

    name: str
    sample_rate: int
    labels: list[str]

    def logits(self, waveforms: list[np.ndarray]) -> np.ndarray: ...


def equal_length_batches(waveforms: list[np.ndarray], size: int) -> Iterator[np.ndarray]:
    """Batches of consecutive clips with the same length. The order of the clips stays the same."""
    for _, group in itertools.groupby(waveforms, key=len):
        clips = list(group)
        for i in range(0, len(clips), size):
            yield np.stack(clips[i : i + size]).astype(np.float32)


class TorchClassifier:
    """The common part of the PyTorch adapters.

    The model has two steps: features() makes the spectrogram that the network gets, and forward() makes the
    logits. The attribution methods explain forward() with respect to the features.
    """

    name: str
    sample_rate: int
    labels: list[str]

    def __init__(self, device: str, batch_size: int) -> None:
        import torch

        self.torch = torch
        self.device = device
        self.batch_size = batch_size

    def features(self, batch: np.ndarray) -> Any:
        raise NotImplementedError

    def forward(self, features: Any) -> Any:
        raise NotImplementedError

    def logits(self, waveforms: list[np.ndarray]) -> np.ndarray:
        out = []
        with self.torch.inference_mode():
            for batch in equal_length_batches(waveforms, self.batch_size):
                out.append(self.forward(self.features(batch)).float().cpu().numpy())
        return np.concatenate(out)


class ASTClassifier(TorchClassifier):
    """Audio Spectrogram Transformer from Hugging Face (AudioSet labels, 16 kHz)."""

    sample_rate = 16000

    def __init__(self, checkpoint: str, device: str = "cuda", batch_size: int = 16) -> None:
        from transformers import ASTFeatureExtractor, ASTForAudioClassification

        super().__init__(device, batch_size)
        self.name = checkpoint
        self.extractor = ASTFeatureExtractor.from_pretrained(checkpoint)
        self.model = ASTForAudioClassification.from_pretrained(checkpoint).to(device).eval()
        self.labels = [self.model.config.id2label[i] for i in range(self.model.config.num_labels)]

    def features(self, batch: np.ndarray) -> Any:
        feats = self.extractor(list(batch), sampling_rate=self.sample_rate, return_tensors="pt")
        return feats["input_values"].to(self.device)

    def forward(self, features: Any) -> Any:
        return self.model(features).logits


class PANNsClassifier(TorchClassifier):
    """CNN14 of PANNs (AudioSet labels, 32 kHz). The clip is not padded to 10 s."""

    name = "panns-cnn14-map0.431"
    sample_rate = 32000

    def __init__(self, device: str = "cuda", batch_size: int = 16) -> None:
        super().__init__(device, batch_size)
        from inaudible.cnn14 import CNN14

        self.labels = pd.read_csv(fetch(*AUDIOSET_LABELS))["display_name"].tolist()
        self.model = CNN14()
        self.model.load_state_dict(
            self.torch.load(fetch(*CNN14_WEIGHTS), map_location="cpu", weights_only=True)["model"]
        )
        self.model.to(device).eval()

    def features(self, batch: np.ndarray) -> Any:
        return self.model.log_mel(self.torch.from_numpy(batch).to(self.device))

    def forward(self, features: Any) -> Any:
        return self.model(features)


class BEATsClassifier(TorchClassifier):
    """BEATs iter3+ (AS2M), fine-tuned on AudioSet (16 kHz). The code comes from microsoft/unilm (MIT licence)."""

    name = "beats-iter3plus-as2m-finetuned-cpt2"
    sample_rate = 16000

    def __init__(self, device: str = "cuda", batch_size: int = 16) -> None:
        super().__init__(device, batch_size)
        code = [fetch(f"{BEATS_CODE}/{name}", checksum) for name, checksum in BEATS_FILES.items()]
        sys.path.insert(0, str(code[0].parent))
        from BEATs import BEATs, BEATsConfig

        checkpoint = self.torch.load(fetch(*BEATS_WEIGHTS), map_location="cpu", weights_only=True)
        self.model = BEATs(BEATsConfig(checkpoint["cfg"]))
        self.model.load_state_dict(checkpoint["model"])
        self.model.to(device).eval()
        # The class order of BEATs is different from the order of AudioSet, so the mid gives the name.
        names = pd.read_csv(fetch(*AUDIOSET_LABELS)).set_index("mid")["display_name"]
        self.labels = [names[checkpoint["label_dict"][i]] for i in range(len(names))]

    def features(self, batch: np.ndarray) -> Any:
        return self.model.preprocess(self.torch.from_numpy(batch).to(self.device))

    def forward(self, features: Any) -> Any:
        """The steps of BEATs.extract_features after the filter bank, without the last sigmoid."""
        x = self.model.patch_embedding(features.unsqueeze(1)).flatten(2).transpose(1, 2)
        x = self.model.post_extract_proj(self.model.layer_norm(x))
        x, _ = self.model.encoder(x, padding_mask=None)
        return self.model.predictor(x).mean(dim=1)


def build_model(cfg: dict, device: str) -> AudioClassifier:
    batch_size = cfg.get("batch_size", 16)
    if cfg["name"] == "ast":
        return ASTClassifier(cfg["checkpoint"], device, batch_size)
    if cfg["name"] == "panns":
        return PANNsClassifier(device, batch_size)
    if cfg["name"] == "beats":
        return BEATsClassifier(device, batch_size)
    raise ValueError(f"unknown model {cfg['name']}")
