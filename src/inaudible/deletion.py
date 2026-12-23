"""Sub-threshold deletion: remove every STFT bin below the masking threshold and resynthesize.

The deletion keeps the phase of the bins that stay. The same STFT gives the threshold,
the mask and the resynthesis, so the mask and the threshold have the same grid.
"""

from dataclasses import dataclass
from functools import cache
from math import gcd
from typing import Any

import numpy as np
from scipy.signal import istft, resample_poly, stft

from inaudible.masking import MaskingModel


def analyze(x: np.ndarray, n_fft: int) -> np.ndarray:
    """Complex STFT with a Hann window and 50 % overlap. Shape (lines, frames)."""
    _, _, spec = stft(x, window="hann", nperseg=n_fft, noverlap=n_fft // 2)
    return np.asarray(spec)


def synthesize(spec: np.ndarray, n_fft: int, length: int) -> np.ndarray:
    """Inverse of analyze(), cut to the original length."""
    _, x = istft(spec, window="hann", nperseg=n_fft, noverlap=n_fft // 2)
    out = np.zeros(length)
    out[: min(length, len(x))] = x[:length]
    return out


RULES = ("bin", "band")


@dataclass
class Deletion:
    """The result of a sub-threshold deletion of one clip."""

    deleted: np.ndarray
    audible: np.ndarray
    spectrum_db: np.ndarray
    threshold_db: np.ndarray

    @property
    def fraction_bins_deleted(self) -> float:
        return float(1 - self.audible.mean())

    @property
    def fraction_energy_deleted(self) -> float:
        power = 10 ** (self.spectrum_db / 10)
        return float(power[~self.audible].sum() / power.sum())


def softest_bins(x_db: np.ndarray, threshold_db: np.ndarray, model: MaskingModel) -> np.ndarray:
    """The softest bins of each frame and critical band, while their summed power is below the lowest threshold in it.

    The bins below the threshold are inaudible one by one, but their sum in a band can be audible. MPEG layer II also
    compares the noise summed over a subband with the minimum threshold in that subband.
    """
    power, thr = 10 ** (x_db / 10), 10 ** (threshold_db / 10)
    band = np.floor(model.z).astype(int)
    soft = np.zeros(x_db.shape, dtype=bool)
    for b in np.unique(band):
        lines = band == b
        order = power[lines].argsort(axis=0)
        total = np.take_along_axis(power[lines], order, axis=0).cumsum(axis=0)
        part = np.zeros(order.shape, dtype=bool)
        np.put_along_axis(part, order, total < thr[lines].min(axis=0), axis=0)
        soft[lines] = part
    return soft


def delete_subthreshold(
    x: np.ndarray, model: MaskingModel, rule: str = "bin", threshold_db: np.ndarray | None = None
) -> Deletion:
    """Remove the bins of x below the masking threshold of x.

    threshold_db gives the threshold of another sound instead, for example of the mix in which a listener hears x.

    The rule "bin" compares each bin with the threshold. The rule "band" compares the sum of the removed bins in each
    critical band with the threshold (see softest_bins).
    """
    if rule not in RULES:
        raise ValueError(f"the rule is {rule}, but it must be one of {RULES}")
    spec = analyze(x, model.n_fft)
    power = np.abs(spec) ** 2
    x_db, thr = model.threshold(power) if threshold_db is None else (model.to_db(power), threshold_db)
    audible = ~softest_bins(x_db, thr, model) if rule == "band" else x_db >= thr
    deleted = synthesize(np.where(audible, spec, 0), model.n_fft, len(x))
    return Deletion(deleted, audible, x_db, thr)


def resynthesize(x: np.ndarray, n_fft: int) -> np.ndarray:
    """STFT and inverse STFT without a change. It shows the effect of the resynthesis alone."""
    return synthesize(analyze(x, n_fft), n_fft, len(x))


def shuffle_in_bands(audible: np.ndarray, band: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Move the deleted bins to random lines of the same frame and the same critical band."""
    keep = np.empty_like(audible)
    for b in np.unique(band):
        lines = band == b
        rank = rng.random((lines.sum(), audible.shape[1])).argsort(axis=0).argsort(axis=0)
        keep[lines] = rank >= (~audible[lines]).sum(axis=0)
    return keep


def delete_random(x: np.ndarray, audible: np.ndarray, model: MaskingModel, rng: np.random.Generator) -> np.ndarray:
    """Control: in each frame and critical band, remove the same number of bins as the deletion, at random lines.

    The deletion removes most bins at high frequencies, and many audio models do not use these frequencies.
    Thus a random choice over all lines removes too many bins in the frequency range of the audio model.
    """
    keep = shuffle_in_bands(audible, np.floor(model.z).astype(int), rng)
    return synthesize(np.where(keep, analyze(x, model.n_fft), 0), model.n_fft, len(x))


def noise_to_mask(
    original: np.ndarray, processed: np.ndarray, threshold_db: np.ndarray, model: MaskingModel
) -> dict[str, float]:
    """Objective audibility check of a change, against the masking threshold of the original.

    The residual (original minus processed) is inaudible in a bin if its power is below the threshold.
    Returns the mean noise-to-mask ratio in dB, the fraction of bins with an audible residual, and the
    fraction of (frame, critical band) cells where the residual power summed over the band is above the
    minimum threshold in the band.
    """
    residual = analyze(original - processed, model.n_fft)
    thr = threshold_db
    res_db = model.to_db(np.abs(residual) ** 2)
    nmr = 10 ** ((res_db - thr) / 10)
    # MPEG layer II compares the noise summed over a subband with the minimum threshold in that subband.
    band = np.floor(model.z).astype(int)
    res_pow, thr_pow = 10 ** (res_db / 10), 10 ** (thr / 10)
    band_over = [res_pow[band == b].sum(axis=0) > thr_pow[band == b].min(axis=0) for b in np.unique(band)]
    return {
        "nmr_db": float(10 * np.log10(nmr.mean())),
        "fraction_bins_audible": float((res_db > thr).mean()),
        "fraction_bands_audible": float(np.mean(band_over)),
    }


VISQOL_SAMPLE_RATE = 48000


@cache
def _visqol_api() -> Any:
    from visqol import VisqolApi

    api = VisqolApi()
    api.create(mode="audio")
    return api


def visqol_mos(original: np.ndarray, processed: np.ndarray, sample_rate: int) -> float:
    """ViSQOL v3 in audio mode (MOS-LQO from 1 to 5, 4.73 for identical signals) of processed against original.

    The audio mode needs 48 kHz. Thus both signals are resampled first.
    """
    g = gcd(sample_rate, VISQOL_SAMPLE_RATE)
    up, down = VISQOL_SAMPLE_RATE // g, sample_rate // g
    ref, deg = (np.asarray(resample_poly(w, up, down)) for w in (original, processed))
    return float(_visqol_api().measure_from_arrays(ref, deg, VISQOL_SAMPLE_RATE).moslqo)
