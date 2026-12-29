"""Adapters for the audio models. A new model needs one short class with one of the interfaces.

The attribute "output" tells what the model returns. It is also the name of the method that returns it:
- "logits": AudioClassifier (sound tagging, birds)
- "transcripts": SpeechRecognizer
- "scores": ScoreModel (deepfake detection)
- "embeddings": SpeakerEncoder (speaker verification)
"""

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
BIRDNET_URL = "https://zenodo.org/records/24362980/files/BirdNET%2B_V3.0_Global_12K"
BIRDNET_WEIGHTS = (
    f"{BIRDNET_URL}_FP32.pt?download=1",
    "sha256:c9bb4b9a9626d88b4f4ba2b2ee615b7339a310f21855d2ee246507c718c1e35e",
)
BIRDNET_LABELS = (f"{BIRDNET_URL}_Labels.csv?download=1", "md5:bb25847af8a581e1382081382f01e762")
BIRDSET_AST = ("DBD-research-group/AST-BirdSet-XCL", "0424378a3439af32af24f9a208f015b9e3f3bcb5")
BIRDSET_WAV2VEC2 = ("DBD-research-group/Wav2Vec2-Base-BirdSet-XCL", "0fe3f770e04e9b54282d48347571dc69934c32ec")

WHISPER = ("openai/whisper-small", "973afd24965f72e36ca33b3055d56a652f456b4d")
WAV2VEC2 = ("facebook/wav2vec2-base-960h", "22aad52d435eb6dbaf354bdad9b0da84ce7d6156")
CONFORMER = ("speechbrain/asr-conformer-transformerlm-librispeech", "eb981701f2831dae595e6d55ab02ed6080cd38d2")


class AudioModel(Protocol):
    """A model that takes mono waveforms at its sample rate."""

    name: str
    sample_rate: int
    output: str


class AudioClassifier(AudioModel, Protocol):
    """Returns one logit vector for each clip."""

    labels: list[str]

    def logits(self, waveforms: list[np.ndarray]) -> np.ndarray: ...


class SpeechRecognizer(AudioModel, Protocol):
    """Returns one text for each clip. The measures compare the texts after normalize()."""

    def transcripts(self, waveforms: list[np.ndarray]) -> list[str]: ...

    def normalize(self, text: str) -> str: ...


class ScoreModel(AudioModel, Protocol):
    """Returns one score for each clip. A larger score is more evidence for the class 1 of the truth column."""

    def scores(self, waveforms: list[np.ndarray]) -> np.ndarray: ...


class SpeakerEncoder(AudioModel, Protocol):
    """Returns one embedding for each clip. The score of a trial is the cosine similarity of its two embeddings."""

    def embeddings(self, waveforms: list[np.ndarray]) -> np.ndarray: ...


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

    output = "logits"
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


def _zero_mean_unit_variance(x: Any) -> Any:
    """The normalization of each clip in BirdSet ("instance_normalization")."""
    return (x - x.mean(dim=1, keepdim=True)) / (x.var(dim=1, keepdim=True) + 1e-7).sqrt()


class BirdSetASTClassifier(TorchClassifier):
    """AST of BirdSet, trained on Xeno-Canto (XCL, 32 kHz).

    The checkpoint has no feature extractor. The values come from the configs of DBD-research-group/BirdSet
    (commit 86a0777c, configs/datamodule/transforms/preprocessing and birdset_neurips24/HSN/LT/ast.yaml).
    """

    sample_rate = 32000
    n_frames = 1024
    floor_db = 80.0
    mean, std = -4.268, 4.569

    def __init__(self, device: str = "cuda", batch_size: int = 16) -> None:
        from torchaudio.transforms import MelSpectrogram
        from transformers import ASTForAudioClassification

        super().__init__(device, batch_size)
        self.name, revision = BIRDSET_AST
        self.model = ASTForAudioClassification.from_pretrained(self.name, revision=revision).to(device).eval()
        self.labels = [self.model.config.id2label[i] for i in range(self.model.config.num_labels)]
        self.mel = MelSpectrogram(self.sample_rate, n_fft=1024, hop_length=320, n_mels=128).to(device)

    def features(self, batch: np.ndarray) -> Any:
        x = _zero_mean_unit_variance(self.torch.from_numpy(batch).to(self.device))
        db = 10 * self.mel(x).clamp(min=1e-10).log10()
        # The code of BirdSet uses the maximum of the batch. Here a clip does not depend on the other clips.
        db = self.torch.maximum(db, db.amax(dim=(1, 2), keepdim=True) - self.floor_db)
        db = self.torch.nn.functional.pad(db, (0, self.n_frames - db.shape[2]), value=-self.floor_db)
        return ((db - self.mean) / self.std).transpose(1, 2)

    def forward(self, features: Any) -> Any:
        return self.model(features).logits


class BirdSetWav2Vec2Classifier(TorchClassifier):
    """Wav2Vec2 of BirdSet, trained on Xeno-Canto (XCL, 16 kHz). The features are the normalized waveform."""

    sample_rate = 16000

    def __init__(self, device: str = "cuda", batch_size: int = 16) -> None:
        from transformers import Wav2Vec2ForSequenceClassification

        super().__init__(device, batch_size)
        self.name, revision = BIRDSET_WAV2VEC2
        self.model = Wav2Vec2ForSequenceClassification.from_pretrained(self.name, revision=revision).to(device).eval()
        self.labels = [self.model.config.id2label[i] for i in range(self.model.config.num_labels)]

    def features(self, batch: np.ndarray) -> Any:
        return _zero_mean_unit_variance(self.torch.from_numpy(batch).to(self.device))

    def forward(self, features: Any) -> Any:
        return self.model(features).logits


class BirdNETClassifier(TorchClassifier):
    """BirdNET+ V3.0 (32 kHz, each clip length), the TorchScript file of the authors (Apache 2.0)."""

    name = "birdnet-v3.0.1-global-12k"
    sample_rate = 32000

    def __init__(self, device: str = "cuda", batch_size: int = 16) -> None:
        super().__init__(device, batch_size)
        self.model = self.torch.jit.load(fetch(*BIRDNET_WEIGHTS), map_location=device).eval()
        # The codes are the same codes as in the annotations. The sound classes that are not animals have no code.
        labels = pd.read_csv(fetch(*BIRDNET_LABELS))
        self.labels = labels["ebird_code"].fillna(labels["common_name"]).tolist()

    def features(self, batch: np.ndarray) -> Any:
        return self.model.preprocess(self.torch.from_numpy(batch).to(self.device))

    def forward(self, features: Any) -> Any:
        """The steps of the authors after the spectrogram, without the last sigmoid: three heads and their weights."""
        m = self.model
        maps = m.encoder(features)
        logits = m.w0 * m.head(m.global_pool(maps))
        for weight, pool, fc, block in [
            (m.w1, m.gem_pool_time, m.fc1, m.att_block),
            (m.w2, m.gem_pool_freq, m.fc2, m.att_block2),
        ]:
            x = pool(maps)
            x = m._pool1d_max(x) + m._pool1d_avg(x)
            x = fc(x.transpose(1, 2)).relu().transpose(1, 2)
            attention, classes = block(x)
            logits = logits + weight * (attention * classes).sum(dim=2)
        return logits


class TorchRecognizer:
    """The common part of the speech recognizers (16 kHz).

    The model gets one clip at a time. Thus there is no padding, and a text does not depend on the other clips.
    """

    output = "transcripts"
    sample_rate = 16000
    name: str

    def __init__(self, device: str) -> None:
        import torch
        from transformers import WhisperTokenizer

        self.torch = torch
        self.device = device
        # The normalizer of Radford et al. (2023), appendix C. It makes the texts of the three models comparable:
        # for example, Whisper writes "Mr." and "25", but LibriSpeech has "MISTER" and "TWENTY FIVE".
        self.normalizer = WhisperTokenizer.from_pretrained(WHISPER[0], revision=WHISPER[1])

    def normalize(self, text: str) -> str:
        return self.normalizer.normalize(text)

    def transcribe(self, waveform: Any) -> str:
        """The text of one waveform, a float32 tensor on the CPU."""
        raise NotImplementedError

    def transcripts(self, waveforms: list[np.ndarray]) -> list[str]:
        with self.torch.inference_mode():
            return [self.transcribe(self.torch.from_numpy(w.astype(np.float32))) for w in waveforms]


class WhisperRecognizer(TorchRecognizer):
    """Whisper small with greedy search."""

    def __init__(self, device: str = "cuda") -> None:
        from transformers import WhisperFeatureExtractor, WhisperForConditionalGeneration

        super().__init__(device)
        self.name, revision = WHISPER
        self.extractor = WhisperFeatureExtractor.from_pretrained(self.name, revision=revision)
        self.model = WhisperForConditionalGeneration.from_pretrained(self.name, revision=revision).to(device).eval()

    def transcribe(self, waveform: Any) -> str:
        inputs = self.extractor(waveform.numpy(), sampling_rate=self.sample_rate, return_tensors="pt").to(self.device)
        tokens = self.model.generate(inputs["input_features"], language="en", task="transcribe", num_beams=1)
        return self.normalizer.decode(tokens[0], skip_special_tokens=True)


class Wav2Vec2Recognizer(TorchRecognizer):
    """wav2vec 2.0 base with a CTC head and greedy search."""

    def __init__(self, device: str = "cuda") -> None:
        from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor

        super().__init__(device)
        self.name, revision = WAV2VEC2
        self.processor = Wav2Vec2Processor.from_pretrained(self.name, revision=revision)
        self.model = Wav2Vec2ForCTC.from_pretrained(self.name, revision=revision).to(device).eval()

    def transcribe(self, waveform: Any) -> str:
        inputs = self.processor(waveform.numpy(), sampling_rate=self.sample_rate, return_tensors="pt")
        logits = self.model(inputs["input_values"].to(self.device)).logits
        return self.processor.decode(logits[0].argmax(dim=-1))


class ConformerRecognizer(TorchRecognizer):
    """The Conformer of SpeechBrain with its Transformer language model and the beam search of the authors."""

    def __init__(self, device: str = "cuda") -> None:
        from huggingface_hub import snapshot_download
        from speechbrain.inference.ASR import EncoderDecoderASR

        super().__init__(device)
        self.name, revision = CONFORMER
        folder = snapshot_download(self.name, revision=revision)
        self.model = EncoderDecoderASR.from_hparams(folder, savedir=folder, run_opts={"device": device})

    def transcribe(self, waveform: Any) -> str:
        texts, _ = self.model.transcribe_batch(waveform[None].to(self.device), self.torch.ones(1))
        return texts[0]


RECOGNIZERS = {"whisper": WhisperRecognizer, "wav2vec2": Wav2Vec2Recognizer, "conformer": ConformerRecognizer}
ADAPTERS = {
    "panns": PANNsClassifier,
    "beats": BEATsClassifier,
    "birdnet": BirdNETClassifier,
    "birdset_ast": BirdSetASTClassifier,
    "birdset_wav2vec2": BirdSetWav2Vec2Classifier,
}


def build_model(cfg: dict, device: str) -> AudioModel:
    batch_size = cfg.get("batch_size", 16)
    if cfg["name"] == "ast":
        return ASTClassifier(cfg["checkpoint"], device, batch_size)
    if cfg["name"] in ADAPTERS:
        return ADAPTERS[cfg["name"]](device, batch_size)
    if cfg["name"] in RECOGNIZERS:
        return RECOGNIZERS[cfg["name"]](device)
    raise ValueError(f"unknown model {cfg['name']}")
