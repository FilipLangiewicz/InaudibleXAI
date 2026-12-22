"""The common time-frequency grid of all attribution maps (issue #16).

The grid is the STFT grid of the deletion (deletion.analyze). Thus an attribution map, the masking threshold and
the audible mask have the same cells.

Each projection keeps the sum of the map. The part that has no cell on the grid (for example the padding after
the end of the clip) is in Projection.outside.

Input types:
- a spectrogram with mel bands (log-mel, fbank): project_bands()
- patches or a feature map on such a spectrogram: patches_to_bands(), then project_bands()
- a waveform: project_waveform()
"""

from dataclasses import dataclass

import numpy as np
from scipy.signal import get_window

from inaudible.deletion import analyze


@dataclass(frozen=True)
class Grid:
    """The STFT grid of one clip at its original sample rate."""

    n_fft: int
    sample_rate: int
    n_samples: int

    @property
    def hop(self) -> int:
        return self.n_fft // 2

    @property
    def shape(self) -> tuple[int, int]:
        """(lines, frames), as the output of analyze()."""
        return self.n_fft // 2 + 1, -(-self.n_samples // self.hop) + 1

    @property
    def line_edges_hz(self) -> np.ndarray:
        """The limits of the frequency cells. Each line is the centre of its cell."""
        return (np.arange(self.shape[0] + 1) - 0.5) * self.sample_rate / self.n_fft

    @property
    def frame_edges_s(self) -> np.ndarray:
        """The limits of the time cells. The first frame has its centre at 0 s."""
        return (np.arange(self.shape[1] + 1) - 0.5) * self.hop / self.sample_rate


@dataclass(frozen=True)
class BandInput:
    """The time-frequency geometry of a spectrogram that is the input of a model.

    band_edges_hz has n_bands + 2 values: band b is a triangle from edge b to edge b + 2 with its peak at edge b + 1.
    The nominal triangles are better than the filter weights of the model: at low frequencies, some mel filters
    are narrower than one FFT line and have no weight at all.
    """

    band_edges_hz: np.ndarray
    hop_s: float
    first_center_s: float = 0.0


@dataclass(frozen=True)
class Projection:
    """A map on the grid, and the attribution mass that has no cell on the grid."""

    values: np.ndarray
    outside: float


def mel_edges(n_bands: int, low_hz: float, high_hz: float, scale: str = "htk") -> np.ndarray:
    """The n_bands + 2 edges of a mel filter bank. Kaldi and torchaudio use "htk", librosa uses "slaney"."""
    if scale == "htk":
        return 700 * np.expm1(np.linspace(np.log1p(low_hz / 700), np.log1p(high_hz / 700), n_bands + 2))
    if scale == "slaney":
        # Linear below 1 kHz (200/3 Hz for each mel), then 27 mel for each factor of 6.4.
        step, knee, log_step = 200 / 3, 1000.0, np.log(6.4) / 27
        low, high = (f / step if f < knee else knee / step + np.log(f / knee) / log_step for f in (low_hz, high_hz))
        mel = np.linspace(low, high, n_bands + 2)
        return np.where(mel < knee / step, mel * step, knee * np.exp(log_step * (mel - knee / step)))
    raise ValueError(f"unknown mel scale: {scale}")


def _triangle_cdf(f: np.ndarray, low: np.ndarray, peak: np.ndarray, high: np.ndarray) -> np.ndarray:
    """The part of the area of each triangle below each frequency. Shape (bands, frequencies)."""
    low, peak, high = low[:, None], peak[:, None], high[:, None]
    rise = (np.clip(f, low, peak) - low) ** 2 / ((high - low) * (peak - low))
    fall = (high - np.clip(f, peak, high)) ** 2 / ((high - low) * (high - peak))
    return np.where(f <= peak, rise, 1 - fall)


def project_bands(values: np.ndarray, source: BandInput, grid: Grid, power: np.ndarray | None = None) -> Projection:
    """Project a map (bands, frames) onto the grid.

    Time: each frame of the model covers one hop around its centre. Its mass goes to the grid frames by overlap.
    A frame with its centre in the clip keeps all its mass in the clip. The mass of the other frames is outside.
    Frequency: the mass of a band goes to the lines by the triangle of the band. If power (the power spectrum of
    the clip on the grid) is given, the mass goes by triangle times power, thus by the part of each line in the
    energy of the band.
    """
    edges = np.asarray(source.band_edges_hz, dtype=float)
    lines = np.diff(_triangle_cdf(grid.line_edges_hz, edges[:-2], edges[1:-1], edges[2:]), axis=1)
    duration = grid.n_samples / grid.sample_rate
    centers = source.first_center_s + np.arange(values.shape[1])[:, None] * source.hop_s
    starts = np.maximum(centers - source.hop_s / 2, 0)
    ends = np.maximum(np.minimum(centers + source.hop_s / 2, duration), starts + 1e-9)
    frames = np.diff(np.clip((grid.frame_edges_s - starts) / (ends - starts), 0, 1), axis=1)
    frames[centers[:, 0] > duration + 1e-9] = 0

    bands = values @ frames
    if power is None:
        out = lines.T @ bands
    else:
        # A band with no line on the grid has no energy there. Its mass stays outside in the two cases.
        inside = lines.sum(axis=1, keepdims=True)
        # The small constant gives the division by the triangle alone where the clip has digital silence.
        weight = power + 1e-20
        energy = lines @ weight
        ratio = np.divide(bands * inside, energy, out=np.zeros_like(bands), where=energy > 0)
        out = weight * (lines.T @ ratio)
    return Projection(out, float(values.sum() - out.sum()))


def patches_to_bands(values: np.ndarray, shape: tuple[int, int], size: int, stride: int) -> np.ndarray:
    """Spread each value of a map of patches (rows, columns) evenly over its size x size cells of the spectrogram.

    This is also correct for a feature map of a CNN, with size and stride equal to the total pooling.
    """

    def cover(n_patches: int, n_cells: int) -> np.ndarray:
        offset = np.arange(n_cells) - stride * np.arange(n_patches)[:, None]
        inside = (offset >= 0) & (offset < size)
        if not inside.any(axis=1).all():
            raise ValueError(f"{n_patches} patches of size {size} and stride {stride} do not fit into {n_cells} cells")
        return inside / inside.sum(axis=1, keepdims=True)

    return np.asarray(cover(values.shape[0], shape[0]).T @ values @ cover(values.shape[1], shape[1]))


def project_waveform(x: np.ndarray, coefficient: np.ndarray, grid: Grid) -> Projection:
    """Project an attribution of the form x * coefficient (one value for each sample) onto the grid.

    x is the clip minus the baseline. For Integrated Gradients, the coefficient is the mean gradient on the path.
    The method is STDFT-LRP of Vielhaben et al. (2023), section 3.4 (arXiv 2303.06365), for the resynthesis of
    this project: the inverse STFT is linear, so the attribution of a bin is the bin times the gradient for the bin.
    """
    n = grid.n_fft
    window = get_window("hann", n)
    # The inverse STFT divides each sample by the sum of the squared windows that cover the sample.
    norm = np.resize(window[: grid.hop] ** 2 + window[grid.hop :] ** 2, len(x))
    # A one-sided spectrum has each line twice, but not the line at 0 Hz and the last line.
    twice = np.full((grid.shape[0], 1), 2.0)
    twice[[0, -1]] = 1.0
    product = np.conj(analyze(x, n)) * analyze(coefficient / norm, n)
    out = twice * product.real * window.sum() ** 2 / n
    return Projection(out, float(np.dot(x, coefficient) - out.sum()))
