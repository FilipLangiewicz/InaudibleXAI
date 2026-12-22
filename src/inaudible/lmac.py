"""L-MAC: a listenable explanation of a classifier (Paissan et al. 2024, arXiv 2403.13086).

A decoder gets the hidden maps of the frozen classifier and gives a mask for the linear spectrogram. The masked
spectrogram and the phase of the clip give the explanation as audio. The decoder is the only network that this
project trains.

The decoder and the loss follow the recipe of the authors (speechbrain, recipes/ESC50/interpret, commit c672b660,
Apache 2.0). These parts are different:
- The classifier has 64 mel bands, not 80. Thus the skip connections and the output are resized.
- The noise has the level of the clip, and the clip keeps its level. The recipe sets the peak of each mix to 1,
  but the audibility of an explanation depends on the level.
- The validation clips come from folds 1 to 3. The recipe uses fold 4, but we need folds 4 and 5 for the audit.
"""

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import soundfile as sf
import torch
import yaml
from torch import nn
from torch.nn import functional as F

from inaudible.data import DOWNLOADS, download_wham_noise, read_audio
from inaudible.experiment import PROJECT_DIR, _commit, _resample, _versions
from inaudible.metrics import faithfulness


def _resize(x: torch.Tensor, shape: tuple[int, int]) -> torch.Tensor:
    return x if x.shape[-2:] == shape else F.interpolate(x, size=shape, mode="bilinear", align_corners=False)


class MaskDecoder(nn.Module):
    """The decoder CNN14PSI_stft of the recipe. It gets the maps of the four deepest blocks of CNN14."""

    def __init__(self, dim: int = 2048) -> None:
        super().__init__()
        up = nn.ConvTranspose2d
        self.main = nn.ModuleList(
            [up(dim, dim, 3, (2, 4), 1), up(dim, dim, (7, 4), (2, 4), 1), up(dim, dim // 2, (3, 5), 2, 1)]
        )
        self.skip = nn.ModuleList(
            [
                up(dim // 2, dim, 3, (2, 4), 1),
                up(dim // 4, dim, (5, 4), (2, 4), 1),
                up(dim // 8, dim // 2, 3, (2, 4), 1),
            ]
        )
        self.head = nn.Sequential(
            up(dim // 2, dim // 4, (4, 3), 2, (0, 5)),
            nn.ReLU(),
            up(dim // 4, dim // 8, (3, 4), 2, (0, 2)),
            up(dim // 8, 1, (1, 5), (1, 4)),
        )

    def forward(self, maps: list[torch.Tensor], shape: tuple[int, int]) -> torch.Tensor:
        """Maps (clips, channels, frames, bands), the deepest one last -> logits of the mask (clips, *shape)."""
        *skips, h = maps
        for main, skip, m in zip(self.main, self.skip, reversed(skips), strict=True):
            h = F.relu(main(h))
            h = h + _resize(F.relu(skip(m)), h.shape[-2:])
        return _resize(self.head(h), shape)[:, 0]


class LMAC:
    """The frozen classifier and the decoder. All spectrograms have the shape (clips, frames, lines)."""

    def __init__(self, classifier: Any, decoder: nn.Module, n_fft: int, hop: int, amp: bool = False) -> None:
        self.classifier = classifier.eval().requires_grad_(False)
        self.decoder = decoder
        self.n_fft, self.hop, self.amp = n_fft, hop, amp

    def spectrum(self, waves: torch.Tensor) -> torch.Tensor:
        window = torch.hann_window(self.n_fft, device=waves.device)
        return torch.stft(waves, self.n_fft, self.hop, window=window, return_complex=True).transpose(1, 2)

    def _autocast(self, device: torch.device) -> torch.autocast:
        return torch.autocast(device.type, torch.float16, enabled=self.amp)

    def classify(self, magnitude: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        # The power of a loud line is larger than the maximum of float16, so autocast starts after the log.
        log_mel = self.classifier.power_to_log_mel(magnitude**2)
        with self._autocast(magnitude.device):
            logits, maps = self.classifier.forward_maps(log_mel)
        return logits.float(), maps

    def mask(self, maps: list[torch.Tensor], shape: tuple[int, int]) -> torch.Tensor:
        with self._autocast(maps[0].device):
            logits = self.decoder(maps, shape)
        return torch.sigmoid(logits.float())

    @staticmethod
    def masked(magnitude: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """The recipe applies the mask to log(1 + magnitude)."""
        return torch.expm1(mask * torch.log1p(magnitude))

    def outputs(self, waves: torch.Tensor) -> dict[str, torch.Tensor]:
        """The mask, and the logits for the clip, for the masked-in part and for the masked-out part."""
        with torch.no_grad():
            magnitude = self.spectrum(waves).abs()
            logits, maps = self.classify(magnitude)
        mask = self.mask(maps, magnitude.shape[1:])
        return {
            "mask": mask,
            "magnitude": magnitude,
            "logits": logits,
            "logits_in": self.classify(self.masked(magnitude, mask))[0],
            "logits_out": self.classify(self.masked(magnitude, 1 - mask))[0],
        }

    def loss(self, out: dict[str, torch.Tensor], weights: dict[str, float]) -> torch.Tensor:
        """Equation 2 of the paper. The label is the decision of the classifier, not the class of the clip."""
        label = out["logits"].argmax(1)
        loss_in = F.cross_entropy(out["logits_in"], label)
        loss_out = F.cross_entropy(out["logits_out"], label)
        return weights["in"] * loss_in - weights["out"] * loss_out + weights["mask"] * out["mask"].mean()

    @torch.no_grad()
    def explain(self, waves: torch.Tensor) -> torch.Tensor:
        """The explanation as audio (equation 3): the masked magnitude with the phase of the clip."""
        spectrum = self.spectrum(waves)
        magnitude = spectrum.abs()
        mask = self.mask(self.classify(magnitude)[1], magnitude.shape[1:])
        part = torch.polar(self.masked(magnitude, mask), spectrum.angle()).transpose(1, 2)
        window = torch.hann_window(self.n_fft, device=waves.device)
        return torch.istft(part, self.n_fft, self.hop, window=window, length=waves.shape[1])


def mix_noise(clips: torch.Tensor, noise: torch.Tensor) -> torch.Tensor:
    """Add noise at 0 dB SNR. The clip keeps its level."""

    def rms(x: torch.Tensor) -> torch.Tensor:
        return (x**2).mean(dim=1, keepdim=True).sqrt()

    return clips + noise * rms(clips) / rms(noise).clamp(min=1e-8)


def random_noise(noise: list[np.ndarray], n: int, length: int, rng: np.random.Generator) -> np.ndarray:
    """n random parts of random noise files. A file that is too short is repeated."""
    out = np.empty((n, length), dtype=np.float32)
    for row, i in zip(out, rng.integers(len(noise), size=n), strict=True):
        x = np.resize(noise[i], max(length, len(noise[i])))
        start = rng.integers(len(x) - length + 1)
        row[:] = x[start : start + length]
    return out


@torch.no_grad()
def evaluate(lmac: LMAC, waves: np.ndarray, batch_size: int, weights: dict[str, float], seed: int) -> dict[str, float]:
    """The loss and the faithfulness of the masks, and the same for two controls with the same mean of each mask.

    - random: the bins of the mask in random order.
    - uniform: one value for all bins. It only makes the clip quieter, thus it explains nothing.
    """
    device = next(lmac.decoder.parameters()).device
    lmac.decoder.eval()
    generator = torch.Generator(device).manual_seed(seed)
    logits: dict[str, list[np.ndarray]] = {}
    losses, means = [], []
    for i in range(0, len(waves), batch_size):
        out = lmac.outputs(torch.from_numpy(waves[i : i + batch_size]).to(device))
        flat = out["mask"].flatten(1)
        order = torch.rand(flat.shape, generator=generator, device=device).argsort(1)
        random = flat.gather(1, order).view_as(out["mask"])
        uniform = flat.mean(1)[:, None, None]
        for name, control in [("random", random), ("uniform", uniform)]:
            out[f"{name}_in"] = lmac.classify(lmac.masked(out["magnitude"], control))[0]
            out[f"{name}_out"] = lmac.classify(lmac.masked(out["magnitude"], 1 - control))[0]
        losses += [lmac.loss(out, weights).item()] * len(flat)
        means += flat.mean(1).tolist()
        for name in ["logits", *(f"{m}_{part}" for m in ("logits", "random", "uniform") for part in ("in", "out"))]:
            logits.setdefault(name, []).append(out[name].cpu().numpy())
    lmac.decoder.train()
    a = {name: np.concatenate(parts) for name, parts in logits.items()}
    result = {"loss": float(np.mean(losses)), "mask_mean": float(np.mean(means))}
    result |= faithfulness(a["logits"], a["logits_in"], a["logits_out"])
    for name in ("random", "uniform"):
        control = faithfulness(a["logits"], a[f"{name}_in"], a[f"{name}_out"])
        result |= {f"{k}_{name}": v for k, v in control.items()}
    return result


def load_waves(filenames: list[str], sample_rate: int, audio_dir: Path) -> np.ndarray:
    waves = []
    for path in DOWNLOADS["esc50"](filenames, audio_dir):
        x, sr = read_audio(path)
        waves.append(_resample(x, sr, sample_rate).astype(np.float32))
    return np.stack(waves)


def train_decoder(cfg: dict, out_dir: Path, cache_dir: Path, device: str = "cuda") -> dict[str, float]:
    """Train the decoder for PANNs and write the results into out_dir.

    decoder.pt has the weights of the epoch with the smallest validation loss, as in the recipe. metrics.json has the
    values of this epoch.
    """
    from inaudible.cnn14 import HOP, WINDOW
    from inaudible.models import PANNsClassifier

    out_dir.mkdir(parents=True, exist_ok=True)
    tcfg = cfg["training"]
    size, weights = tcfg["batch_size"], tcfg["loss_weights"]
    classifier = PANNsClassifier(device, size)
    clips = pd.read_csv(PROJECT_DIR / cfg["data"]["clip_list"])
    parts = {
        s: load_waves(g["filename"].tolist(), classifier.sample_rate, cache_dir) for s, g in clips.groupby("split")
    }
    # Two decoders with the same data seed differ only in the random start and in the order of the training.
    data_seed = cfg["data"].get("seed", cfg["seed"])
    noise = [
        _resample(*read_audio(p), classifier.sample_rate).astype(np.float32)  # type: ignore[call-arg]
        for p in download_wham_noise(cfg["data"]["n_noise"], data_seed, cache_dir / "wham")
    ]
    rng = np.random.default_rng(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    length = parts["train"].shape[1]
    # The validation noise is the same in each epoch.
    valid_noise = random_noise(noise, len(parts["valid"]), length, np.random.default_rng(data_seed))
    valid_waves = mix_noise(torch.from_numpy(parts["valid"]), torch.from_numpy(valid_noise)).numpy()

    lmac = LMAC(classifier.model, MaskDecoder().to(device), WINDOW, HOP, tcfg["amp"])
    optimizer = torch.optim.Adam(lmac.decoder.parameters(), lr=tcfg["lr"], weight_decay=tcfg["weight_decay"])
    schedule = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.5, patience=3)
    scaler = torch.amp.GradScaler("cuda", enabled=tcfg["amp"])
    history = [{"epoch": 0, "seconds": 0.0} | evaluate(lmac, valid_waves, size, weights, data_seed)]
    n_steps = tcfg.get("steps_per_epoch") or len(parts["train"]) // size
    for epoch in range(1, tcfg["epochs"] + 1):
        t0 = time.time()
        order = rng.permutation(len(parts["train"]))
        train_loss = 0.0
        for step in range(n_steps):
            batch = parts["train"][order[step * size : (step + 1) * size]]
            waves = mix_noise(
                torch.from_numpy(batch).to(device),
                torch.from_numpy(random_noise(noise, len(batch), length, rng)).to(device),
            )
            loss = lmac.loss(lmac.outputs(waves), weights)
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            train_loss += loss.item() / n_steps
        seconds = time.time() - t0
        row = {"epoch": epoch, "seconds": seconds, "train_loss": train_loss}
        row |= evaluate(lmac, valid_waves, size, weights, data_seed)
        history.append(row)
        if row["loss"] == min(h["loss"] for h in history[1:]):
            best = row
            torch.save({k: v.half() for k, v in lmac.decoder.state_dict().items()}, out_dir / "decoder.pt")
        if epoch >= tcfg["halve_from_epoch"]:
            schedule.step(row["loss"])
        print(cfg["codename"], {k: round(v, 4) for k, v in row.items()}, flush=True)
        pd.DataFrame(history).to_csv(out_dir / "history.csv", index=False)
        if not np.isfinite(row["loss"]):
            print(cfg["codename"], "stops: the loss is not finite", flush=True)
            break

    lmac.decoder.load_state_dict(torch.load(out_dir / "decoder.pt", map_location=device, weights_only=True))
    lmac.decoder.eval()
    listening = out_dir / "listening"
    listening.mkdir(exist_ok=True)
    chosen = (
        clips[clips["split"] == "valid"].reset_index(drop=True).drop_duplicates("category").index[: cfg["n_listen"]]
    )
    for i in chosen:
        name = Path(clips[clips["split"] == "valid"]["filename"].iloc[i]).stem
        for kind, x in [("clip", parts["valid"][i]), ("mix", valid_waves[i])]:
            y = lmac.explain(torch.from_numpy(x[None]).to(device))[0].cpu().numpy()
            sf.write(listening / f"{name}_{kind}.wav", x, classifier.sample_rate, subtype="FLOAT")
            sf.write(listening / f"{name}_{kind}_explanation.wav", y, classifier.sample_rate, subtype="FLOAT")
    metrics = {
        **{k: float(v) for k, v in best.items()},
        "seconds_per_epoch": float(np.median([h["seconds"] for h in history[1:]])),
        "steps_per_epoch": n_steps,
        "max_memory_gb": torch.cuda.max_memory_allocated(device) / 1e9 if device.startswith("cuda") else 0.0,
        "n_parameters": sum(p.numel() for p in lmac.decoder.parameters()),
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    (out_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    env = {"commit": _commit(), "device": device, "model": classifier.name, "versions": _versions()}
    (out_dir / "environment.json").write_text(json.dumps(env, indent=2))
    return metrics
