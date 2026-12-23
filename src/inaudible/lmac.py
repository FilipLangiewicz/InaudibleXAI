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
        h = self.head[:-1](h)
        # Only the outputs of the last layer are too large for float16 (job lmac-panns-check-v1).
        with torch.autocast(h.device.type, enabled=False):
            h = self.head[-1](h.float())
        return _resize(h, shape)[:, 0]


class LMAC:
    """The frozen classifier and the decoder. All spectrograms have the shape (clips, frames, lines)."""

    def __init__(
        self,
        classifier: Any,
        decoder: nn.Module,
        n_fft: int,
        hop: int,
        amp: bool = False,
        amp_decoder: bool | None = None,
    ) -> None:
        self.classifier = classifier.eval().requires_grad_(False)
        self.decoder = decoder
        self.n_fft, self.hop, self.amp = n_fft, hop, amp
        self.amp_decoder = amp if amp_decoder is None else amp_decoder

    def spectrum(self, waves: torch.Tensor) -> torch.Tensor:
        window = torch.hann_window(self.n_fft, device=waves.device)
        return torch.stft(waves, self.n_fft, self.hop, window=window, return_complex=True).transpose(1, 2)

    @staticmethod
    def _autocast(device: torch.device, enabled: bool) -> torch.autocast:
        return torch.autocast(device.type, torch.float16, enabled=enabled)

    def classify(self, magnitude: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        # The power of a loud line is larger than the maximum of float16, so autocast starts after the log.
        log_mel = self.classifier.power_to_log_mel(magnitude**2)
        with self._autocast(magnitude.device, self.amp):
            logits, maps = self.classifier.forward_maps(log_mel)
        return logits.float(), maps

    def mask(self, maps: list[torch.Tensor], shape: tuple[int, int]) -> torch.Tensor:
        if not self.amp_decoder:
            maps = [m.float() for m in maps]
        with self._autocast(maps[0].device, self.amp_decoder):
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
        magnitude = self.spectrum(waves).abs()
        return self.apply(waves, self.mask(self.classify(magnitude)[1], magnitude.shape[1:]))

    @torch.no_grad()
    def apply(self, waves: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """The part of the clips inside the mask, as audio."""
        spectrum = self.spectrum(waves)
        part = torch.polar(self.masked(spectrum.abs(), mask), spectrum.angle()).transpose(1, 2)
        window = torch.hann_window(self.n_fft, device=waves.device)
        return torch.istft(part, self.n_fft, self.hop, window=window, length=waves.shape[1])


def mix_noise(clips: torch.Tensor, noise: torch.Tensor) -> torch.Tensor:
    """Add noise at 0 dB SNR. The clip keeps its level."""

    def rms(x: torch.Tensor) -> torch.Tensor:
        return (x**2).mean(dim=1, keepdim=True).sqrt()

    return clips + noise * rms(clips) / rms(noise).clamp(min=1e-8)


def keep_clean(clips: torch.Tensor, mixed: torch.Tensor, noise_share: float, rng: np.random.Generator) -> torch.Tensor:
    """Take each clip with noise with the probability noise_share. Take the other clips clean."""
    with_noise = torch.from_numpy(rng.random(len(clips)) < noise_share).to(clips.device)
    return torch.where(with_noise[:, None], mixed, clips)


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


def load_data(
    cfg: dict, sample_rate: int, cache_dir: Path
) -> tuple[dict[str, np.ndarray], list[np.ndarray], np.ndarray]:
    """The clips of each split, the noise files, and the validation clips with noise."""
    clips = pd.read_csv(PROJECT_DIR / cfg["data"]["clip_list"])
    parts = {s: load_waves(g["filename"].tolist(), sample_rate, cache_dir) for s, g in clips.groupby("split")}
    # Two decoders with the same data seed differ only in the random start and in the order of the training.
    data_seed = cfg["data"].get("seed", cfg["seed"])
    noise = [
        _resample(*read_audio(p), sample_rate).astype(np.float32)  # type: ignore[call-arg]
        for p in download_wham_noise(cfg["data"]["n_noise"], data_seed, cache_dir / "wham")
    ]
    # The validation noise is the same in each epoch.
    valid = parts["valid"]
    valid_noise = random_noise(noise, len(valid), valid.shape[1], np.random.default_rng(data_seed))
    return parts, noise, mix_noise(torch.from_numpy(valid), torch.from_numpy(valid_noise)).numpy()


def load_decoder(path: Path, device: str) -> MaskDecoder:
    """The decoder with the weights of a training job. The weights in the file have float16, the decoder has float32."""
    decoder = MaskDecoder().to(device)
    decoder.load_state_dict(torch.load(path, map_location=device, weights_only=True))
    return decoder.eval().requires_grad_(False)


@torch.no_grad()
def compute_masks(lmac: LMAC, waves: np.ndarray, batch_size: int) -> np.ndarray:
    """The mask of each clip: (clips, frames, lines)"""
    device = next(lmac.decoder.parameters()).device
    masks = []
    for i in range(0, len(waves), batch_size):
        magnitude = lmac.spectrum(torch.from_numpy(waves[i : i + batch_size]).to(device)).abs()
        masks.append(lmac.mask(lmac.classify(magnitude)[1], magnitude.shape[1:]).cpu().numpy())
    return np.concatenate(masks)


@torch.no_grad()
def explain_clips(lmac: LMAC, waves: np.ndarray, batch_size: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """The explanation of each clip as audio, and a control: the same with the bins of the mask in random order."""
    device = next(lmac.decoder.parameters()).device
    generator = torch.Generator(device).manual_seed(seed)
    explanations, random_masks = [], []
    for i in range(0, len(waves), batch_size):
        x = torch.from_numpy(waves[i : i + batch_size]).to(device)
        magnitude = lmac.spectrum(x).abs()
        mask = lmac.mask(lmac.classify(magnitude)[1], magnitude.shape[1:])
        if not mask.isfinite().all():
            raise ValueError("a mask is not finite")
        flat = mask.flatten(1)
        order = torch.rand(flat.shape, generator=generator, device=device).argsort(1)
        explanations.append(lmac.apply(x, mask).cpu().numpy())
        random_masks.append(lmac.apply(x, flat.gather(1, order).view_as(mask)).cpu().numpy())
    return np.concatenate(explanations), np.concatenate(random_masks)


def layer_ranges(lmac: LMAC, waves: np.ndarray, batch_size: int) -> pd.DataFrame:
    """The largest absolute output of each convolution and the share of its outputs that are not finite."""
    rows: list[dict[str, Any]] = []

    def record(name: str) -> Any:
        def hook(module: nn.Module, inputs: Any, output: torch.Tensor) -> None:
            finite = output.isfinite()
            largest = output.abs().where(finite, 0).max().item()
            rows.append({"layer": name, "largest": largest, "not_finite": 1 - finite.float().mean().item()})

        return hook

    hooks = [
        layer.register_forward_hook(record(f"{part}.{name}"))
        for part, network in [("classifier", lmac.classifier), ("decoder", lmac.decoder)]
        for name, layer in network.named_modules()
        if isinstance(layer, (nn.Conv2d, nn.ConvTranspose2d))
    ]
    compute_masks(lmac, waves, batch_size)
    for h in hooks:
        h.remove()
    return pd.DataFrame(rows).groupby("layer", sort=False).agg({"largest": "max", "not_finite": "mean"}).reset_index()


def train_decoder(cfg: dict, out_dir: Path, cache_dir: Path, device: str = "cuda") -> dict[str, Any]:
    """Train the decoder for PANNs and write the results into out_dir.

    decoder.pt has the weights of the epoch with the smallest validation loss, as in the recipe. metrics.json has the
    values of this epoch, and the values with float32 for all validation clips without noise and with noise.
    """
    from inaudible.cnn14 import HOP, WINDOW
    from inaudible.models import PANNsClassifier

    out_dir.mkdir(parents=True, exist_ok=True)
    tcfg = cfg["training"]
    size, weights = tcfg["batch_size"], tcfg["loss_weights"]
    classifier = PANNsClassifier(device, size)
    clips = pd.read_csv(PROJECT_DIR / cfg["data"]["clip_list"])
    parts, noise, valid_mix = load_data(cfg, classifier.sample_rate, cache_dir)
    data_seed = cfg["data"].get("seed", cfg["seed"])
    noise_share = cfg["data"].get("noise_share", 1.0)
    # The validation has the same share of noise as the training, and the same clips have noise in each epoch.
    valid_waves = keep_clean(
        torch.from_numpy(parts["valid"]), torch.from_numpy(valid_mix), noise_share, np.random.default_rng(data_seed)
    ).numpy()
    rng = np.random.default_rng(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    length = parts["train"].shape[1]

    lmac = LMAC(classifier.model, MaskDecoder().to(device), WINDOW, HOP, tcfg["amp"], tcfg.get("amp_decoder"))
    optimizer = torch.optim.Adam(lmac.decoder.parameters(), lr=tcfg["lr"], weight_decay=tcfg["weight_decay"])
    schedule = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.5, patience=3)
    scaler = torch.amp.GradScaler("cuda", enabled=tcfg["amp"])
    history = [{"epoch": 0, "seconds": 0.0} | evaluate(lmac, valid_waves, size, weights, data_seed)]
    n_steps = tcfg.get("steps_per_epoch") or len(parts["train"]) // size
    for epoch in range(1, tcfg["epochs"] + 1):
        t0 = time.time()
        order = rng.permutation(len(parts["train"]))
        train_loss, bad_steps = 0.0, 0
        for step in range(n_steps):
            batch = torch.from_numpy(parts["train"][order[step * size : (step + 1) * size]]).to(device)
            mixed = mix_noise(batch, torch.from_numpy(random_noise(noise, len(batch), length, rng)).to(device))
            loss = lmac.loss(lmac.outputs(keep_clean(batch, mixed, noise_share, rng)), weights)
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            train_loss += loss.item() / n_steps
            bad_steps += not np.isfinite(loss.item())
        seconds = time.time() - t0
        row = {"epoch": epoch, "seconds": seconds, "train_loss": train_loss, "bad_steps": bad_steps}
        values = evaluate(lmac, valid_waves, size, weights, data_seed)
        if not np.isfinite(values["loss"]):  # One output that is too large for float16 must not stop the training.
            precision = lmac.amp, lmac.amp_decoder
            lmac.amp = lmac.amp_decoder = False
            values = evaluate(lmac, valid_waves, size, weights, data_seed)
            lmac.amp, lmac.amp_decoder = precision
        row |= values
        history.append(row)
        if row["loss"] == min(h["loss"] for h in history[1:]):
            best = row
            torch.save({k: v.half() for k, v in lmac.decoder.state_dict().items()}, out_dir / "decoder.pt")
        if epoch >= tcfg["halve_from_epoch"]:
            schedule.step(row["loss"])
        print(cfg["codename"], {k: round(v, 4) for k, v in row.items()}, flush=True)
        pd.DataFrame(history).to_csv(out_dir / "history.csv", index=False)
        if not np.isfinite(row["loss"]) or bad_steps == n_steps:
            print(cfg["codename"], "stops: the loss is not finite", flush=True)
            break

    lmac.decoder.load_state_dict(torch.load(out_dir / "decoder.pt", map_location=device, weights_only=True))
    lmac.decoder.eval()
    lmac.amp = lmac.amp_decoder = False  # As in the audit.
    listening = out_dir / "listening"
    listening.mkdir(exist_ok=True)
    chosen = (
        clips[clips["split"] == "valid"].reset_index(drop=True).drop_duplicates("category").index[: cfg["n_listen"]]
    )
    for i in chosen:
        name = Path(clips[clips["split"] == "valid"]["filename"].iloc[i]).stem
        for kind, x in [("clip", parts["valid"][i]), ("mix", valid_mix[i])]:
            y = lmac.explain(torch.from_numpy(x[None]).to(device))[0].cpu().numpy()
            sf.write(listening / f"{name}_{kind}.wav", x, classifier.sample_rate, subtype="FLOAT")
            sf.write(listening / f"{name}_{kind}_explanation.wav", y, classifier.sample_rate, subtype="FLOAT")
    metrics = {
        **{k: float(v) for k, v in best.items()},
        "clean": evaluate(lmac, parts["valid"], size, weights, data_seed),
        "mix": evaluate(lmac, valid_mix, size, weights, data_seed),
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
