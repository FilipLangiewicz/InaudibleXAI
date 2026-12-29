"""Change of a model output, the error against the truth, the between-clip control and bootstrap intervals."""

from collections.abc import Callable, Sequence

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


def edit_distance(a: Sequence[str], b: Sequence[str]) -> int:
    """Levenshtein distance: the smallest number of substitutions, deletions and insertions between two sequences."""
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, start=1):
        diagonal, row[0] = row[0], i
        for j, y in enumerate(b, start=1):
            diagonal, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, diagonal + (x != y))
    return row[-1]


def word_errors(reference: Sequence[str], hypothesis: Sequence[str]) -> tuple[np.ndarray, np.ndarray]:
    """The number of word errors and the number of reference words of each clip."""
    pairs = [(r.split(), h.split()) for r, h in zip(reference, hypothesis, strict=True)]
    return np.array([edit_distance(r, h) for r, h in pairs]), np.array([len(r) for r, _ in pairs])


def transcript_change(a: Sequence[str], b: Sequence[str]) -> dict[str, np.ndarray]:
    """All measures of the change between two lists of normalized transcripts.

    wer_to_original is the word error rate with a as the reference. It can be more than 1, because b can be longer.
    If a is empty and b is not, the value is 1: one clip without speech must not control the mean.
    word_distance divides the same errors by the length of the longer transcript. Thus its range is [0, 1].
    """
    errors, words = word_errors(a, b)
    longer = np.maximum(words, [len(t.split()) for t in b])
    return {
        "transcript_changed": (errors > 0).astype(float),
        "wer_to_original": np.where(words > 0, errors / np.maximum(words, 1), errors > 0),
        "word_distance": errors / np.maximum(longer, 1),
    }


def score_change(a: np.ndarray, b: np.ndarray) -> dict[str, np.ndarray]:
    return {"score_change": np.abs(a - b)}


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Cosine similarity between two arrays of embeddings, row by row."""
    return np.asarray((a * b).sum(axis=1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)))


def embedding_change(a: np.ndarray, b: np.ndarray) -> dict[str, np.ndarray]:
    return {"cosine_distance": 1 - cosine_similarity(a, b)}


CHANGES: dict[str, Callable[..., dict[str, np.ndarray]]] = {
    "logits": output_change,
    "transcripts": transcript_change,
    "scores": score_change,
    "embeddings": embedding_change,
}


def equal_error_rate(scores: np.ndarray, is_target: np.ndarray) -> float:
    """The error rate at the threshold where the false acceptance rate and the false rejection rate are equal.

    A target has a high score. With few clips the two rates do not meet, so the result is their mean at the nearest
    threshold. Without targets or without non-targets, the result is NaN.
    """
    targets, others = np.sort(scores[is_target]), np.sort(scores[~is_target])
    if not len(targets) or not len(others):
        return float("nan")
    thresholds = np.append(np.unique(scores), np.inf)
    rejected = np.searchsorted(targets, thresholds) / len(targets)
    accepted = 1 - np.searchsorted(others, thresholds) / len(others)
    i = np.abs(rejected - accepted).argmin()
    return float((rejected[i] + accepted[i]) / 2)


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


def bootstrap_statistic_ci(
    statistic: Callable[[np.ndarray], float], n: int, rng: np.random.Generator, n_boot: int = 10000, level: float = 0.95
) -> tuple[float, float, float]:
    """A statistic of a set of n clips and its percentile bootstrap interval. The statistic gets the clip indices.

    Some error rates are not a mean over clips, for example the EER. Thus each resample computes the statistic again.
    """
    values = [statistic(rng.integers(0, n, size=n)) for _ in range(n_boot)]
    lo, hi = np.nanquantile(values, [(1 - level) / 2, (1 + level) / 2])
    return float(statistic(np.arange(n))), float(lo), float(hi)


def within_control(ci_low: float, ci_high: float, margin: float) -> str:
    """Verdict of the refuting rule in docs/refuting_result.md for an interval of the ratio to the control."""
    if ci_high < margin:
        return "within"
    if ci_low > margin:
        return "outside"
    return "unclear"
