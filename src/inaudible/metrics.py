"""Change of a model output, the between-clip control and bootstrap intervals."""

import numpy as np


def softmax(logits: np.ndarray) -> np.ndarray:
    z = logits - logits.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return np.asarray(e / e.sum(axis=-1, keepdims=True))


def js_divergence(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Jensen-Shannon divergence in bits between softmax(a) and softmax(b), row by row. Range [0, 1]."""
    p, q = softmax(a), softmax(b)
    m = (p + q) / 2

    def kl(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        return np.asarray(np.sum(x * (np.log2(np.maximum(x, 1e-30)) - np.log2(np.maximum(y, 1e-30))), axis=-1))

    return np.clip((kl(p, m) + kl(q, m)) / 2, 0.0, 1.0)


def confidence_drop(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Drop of the sigmoid probability of the top-1 class of a, from a to b, row by row. Range [-1, 1].

    The models are multi-label, so each class has its own sigmoid probability.
    """
    k = a.argmax(axis=-1)
    rows = np.arange(len(a))
    return np.asarray(1 / (1 + np.exp(-a[rows, k])) - 1 / (1 + np.exp(-b[rows, k])))


def output_change(a: np.ndarray, b: np.ndarray) -> dict[str, np.ndarray]:
    """All measures of the change between two logit arrays of shape (clips, classes)."""
    return {
        "top1_changed": (a.argmax(axis=-1) != b.argmax(axis=-1)).astype(float),
        "js_divergence": js_divergence(a, b),
        "confidence_drop": confidence_drop(a, b),
    }


def faithfulness_of_clips(logits: np.ndarray, masked_in: np.ndarray, masked_out: np.ndarray) -> dict[str, np.ndarray]:
    """The faithfulness of each explanation, as L-MAC reports it (Paissan et al. 2024, section 3.1).

    The three arrays (clips, classes) are the logits for the clip, for the part inside the mask and for the part
    outside the mask. c is the decision for the clip, and p is its softmax probability.
    - fidelity_in: the share of the clips with the same decision for the part inside. Larger is better.
    - average_increase: the share of the clips with a larger p for the part inside. Larger is better.
    - average_drop: the mean relative decrease of p for the part inside. Smaller is better.
    - average_gain: the mean increase of p for the part inside, relative to 1 - p. Larger is better.
    - faithfulness: the mean decrease of p for the part outside. Larger is better.
    """
    c = logits.argmax(axis=-1)
    rows = np.arange(len(c))
    p, p_in, p_out = (softmax(a)[rows, c] for a in (logits, masked_in, masked_out))
    return {
        "fidelity_in": (masked_in.argmax(axis=-1) == c).astype(float),
        "average_increase": (p_in > p).astype(float),
        "average_drop": np.maximum(p - p_in, 0) / p,
        "average_gain": np.maximum(p_in - p, 0) / np.maximum(1 - p, 1e-12),
        "faithfulness": p - p_out,
    }


def faithfulness(logits: np.ndarray, masked_in: np.ndarray, masked_out: np.ndarray) -> dict[str, float]:
    """The mean over the clips of faithfulness_of_clips()."""
    return {k: float(v.mean()) for k, v in faithfulness_of_clips(logits, masked_in, masked_out).items()}


def between_clip_pairs(n: int, rng: np.random.Generator) -> np.ndarray:
    """A partner for each clip, never the clip itself: the next clip in a random cyclic order."""
    order = rng.permutation(n)
    partner = np.empty(n, dtype=int)
    partner[order] = np.roll(order, -1)
    return partner


def bootstrap_ci(
    values: np.ndarray, rng: np.random.Generator, n_boot: int = 10000, level: float = 0.95
) -> tuple[float, float, float]:
    """Mean and the percentile bootstrap interval of the mean, with resampling over clips."""
    values = np.asarray(values, dtype=float)
    means = values[rng.integers(0, len(values), size=(n_boot, len(values)))].mean(axis=1)
    lo, hi = np.quantile(means, [(1 - level) / 2, (1 + level) / 2])
    return float(values.mean()), float(lo), float(hi)


def bootstrap_ratio_ci(
    num: np.ndarray, den: np.ndarray, rng: np.random.Generator, n_boot: int = 10000, level: float = 0.95
) -> tuple[float, float, float]:
    """Ratio of two means and its percentile bootstrap interval. Each resample uses the same clips for both means."""
    num, den = np.asarray(num, dtype=float), np.asarray(den, dtype=float)
    idx = rng.integers(0, len(num), size=(n_boot, len(num)))
    # A resample with a zero control (possible only with few clips) has no ratio, so it is left out.
    with np.errstate(invalid="ignore", divide="ignore"):
        ratios = num[idx].mean(axis=1) / den[idx].mean(axis=1)
    lo, hi = np.nanquantile(ratios, [(1 - level) / 2, (1 + level) / 2])
    return float(num.mean() / den.mean()), float(lo), float(hi)


def within_control(ci_low: float, ci_high: float, margin: float) -> str:
    """Verdict of the refuting rule in docs/refuting_result.md for an interval of the ratio to the control."""
    if ci_high < margin:
        return "within"
    if ci_low > margin:
        return "outside"
    return "unclear"
