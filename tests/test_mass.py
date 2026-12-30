import numpy as np
import pytest

from inaudible.deletion import analyze, delete_subthreshold
from inaudible.grid import Grid
from inaudible.masking import build_masking
from inaudible.mass import INPUTS, clip_shares, compare_with_random, inaudible_share, noise_floor, random_map

SR = 44100
N_FFT = 512


def test_share_uses_the_absolute_mass_of_the_removed_bins():
    values = np.array([[1.0, -3.0], [-2.0, 4.0]])
    audible = np.array([[True, False], [True, True]])
    assert inaudible_share(values, audible) == pytest.approx(3 / 10)


def test_share_of_an_empty_map_is_nan():
    assert np.isnan(inaudible_share(np.zeros((2, 2)), np.ones((2, 2), dtype=bool)))


@pytest.mark.parametrize("kind", INPUTS)
def test_random_map_is_on_the_grid(kind):
    x = np.random.default_rng(0).normal(0, 0.1, 5 * SR)
    grid = Grid(N_FFT, SR, len(x))
    values = random_map(kind, x, grid, np.abs(analyze(x, N_FFT)) ** 2, np.random.default_rng(1))
    assert values.shape == grid.shape
    assert np.isfinite(values).all() and np.abs(values).sum() > 0


def test_clip_shares_use_the_bins_of_the_rule_band():
    rng = np.random.default_rng(0)
    x = rng.normal(0, 0.1, 5 * SR) * np.linspace(0, 1, 5 * SR)
    shares = clip_shares(x, SR, 3, [("mpeg1", 96.0)], np.random.default_rng(1))
    assert set(shares) == {("mpeg1", 96.0, kind) for kind in INPUTS}
    removed = 1 - delete_subthreshold(x, build_masking("mpeg1", SR, N_FFT, 96.0), "band").audible.mean()
    assert removed > 0
    for values in shares.values():
        assert values.shape == (3,) and ((values >= 0) & (values <= 1)).all()


def test_noise_floor_of_equal_maps_is_one():
    shares = np.tile(np.random.default_rng(0).uniform(0.1, 0.5, (50, 1)), (1, 4))
    table = noise_floor(shares, 2, np.random.default_rng(1))
    assert len(table) == 2
    assert np.allclose(table[["ratio", "ci_low", "ci_high"]], 1.0)


@pytest.mark.parametrize(("factor", "verdict"), [(2.0, "outside"), (1.0, "within"), (0.2, "within"), (1.25, "unclear")])
def test_compare_with_random_uses_the_margin(factor, verdict):
    random_shares = np.random.default_rng(0).uniform(0.2, 0.3, (300, 10))
    shares = factor * random_shares.mean(axis=1)
    assert compare_with_random(shares, random_shares, np.random.default_rng(1))["verdict"] == verdict
