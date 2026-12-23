import numpy as np
import pytest

from inaudible.deletion import (
    analyze,
    delete_random,
    delete_subthreshold,
    noise_to_mask,
    resynthesize,
    shuffle_in_bands,
    visqol_mos,
)
from inaudible.masking import MASKING_MODELS, Model1, Model2, absolute_threshold, bark, build_masking

SR = 44100
N_FFT = 512
T = np.arange(SR) / SR
# A tone at the centre of a line has no leakage beyond the next line of a Hann window.
LOUD_LINE, QUIET_LINE = 12, 15


def tone(line: int, amplitude: float) -> np.ndarray:
    return amplitude * np.sin(2 * np.pi * line * SR / N_FFT * T)


BOTH_MODELS = pytest.mark.parametrize("model_cls", [Model1, Model2], ids=lambda m: m.name)


def audible_share(x: np.ndarray, line: int, model) -> float:
    result = delete_subthreshold(x, model)
    frames = slice(2, -2)
    return float(result.audible[line, frames].mean())


def test_bark_and_quiet_threshold_reference_values():
    assert bark(np.array([1000.0]))[0] == pytest.approx(8.5, abs=0.1)
    assert absolute_threshold(np.array([3300.0]))[0] < -4
    assert absolute_threshold(np.array([100.0]))[0] > 20


def test_full_scale_sine_has_playback_level():
    model = Model1(SR, N_FFT, playback_db=96.0)
    x_db = model.to_db(np.abs(analyze(tone(LOUD_LINE, 1.0), N_FFT)) ** 2)
    power = 10 ** (x_db[LOUD_LINE - 1 : LOUD_LINE + 2, 10] / 10)
    assert 10 * np.log10(power.sum()) == pytest.approx(96.0, abs=0.01)


@BOTH_MODELS
def test_quiet_tone_near_loud_tone_is_masked(model_cls):
    model = model_cls(SR, N_FFT)
    assert audible_share(tone(QUIET_LINE, 0.005), QUIET_LINE, model) == 1.0
    assert audible_share(tone(LOUD_LINE, 0.5) + tone(QUIET_LINE, 0.005), QUIET_LINE, model) == 0.0
    assert audible_share(tone(LOUD_LINE, 0.5) + tone(QUIET_LINE, 0.005), LOUD_LINE, model) == 1.0


@BOTH_MODELS
def test_tone_below_threshold_in_quiet_is_deleted(model_cls):
    # 1e-5 of full scale is near 0 dB SPL at 96 dB playback, below the threshold in quiet at 1.3 kHz.
    model = model_cls(SR, N_FFT)
    assert audible_share(tone(QUIET_LINE, 1e-5), QUIET_LINE, model) == 0.0


@BOTH_MODELS
def test_lower_playback_level_deletes_more(model_cls):
    rng = np.random.default_rng(0)
    x = 0.05 * rng.standard_normal(SR // 2)
    loud = delete_subthreshold(x, model_cls(SR, N_FFT, playback_db=96.0))
    soft = delete_subthreshold(x, model_cls(SR, N_FFT, playback_db=60.0))
    assert soft.fraction_bins_deleted > loud.fraction_bins_deleted


@BOTH_MODELS
def test_threshold_is_not_below_threshold_in_quiet(model_cls):
    rng = np.random.default_rng(1)
    model = model_cls(SR, N_FFT)
    result = delete_subthreshold(0.1 * rng.standard_normal(SR // 4), model)
    assert np.all(result.threshold_db >= model.quiet_db[:, None] - 1e-9)


def test_resynthesis_without_change_is_exact():
    rng = np.random.default_rng(2)
    x = rng.standard_normal(SR // 4)
    assert np.allclose(resynthesize(x, N_FFT), x, atol=1e-10)


def test_deletion_removes_masked_tone_and_is_below_threshold():
    model = Model1(SR, N_FFT)
    x = tone(LOUD_LINE, 0.5) + tone(QUIET_LINE, 0.005)
    result = delete_subthreshold(x, model)
    spec = np.abs(analyze(result.deleted, N_FFT))[:, 4:-4]
    assert spec[QUIET_LINE].max() < 1e-6
    check = noise_to_mask(x, result.deleted, result.threshold_db, model)
    # The abrupt start and end of the tone leave a small audible residual in the edge frames.
    assert check["fraction_bins_audible"] < 0.01


def test_band_check_sums_the_residual_over_each_band():
    # In white noise, each deleted line is below the threshold, but the sum over a wide band is not.
    model = Model1(SR, N_FFT)
    x = 0.2 * np.random.default_rng(4).standard_normal(SR // 2)
    result = delete_subthreshold(x, model)
    check = noise_to_mask(x, result.deleted, result.threshold_db, model)
    assert check["fraction_bins_audible"] < 0.01
    assert check["fraction_bands_audible"] > 0.1
    assert noise_to_mask(x, resynthesize(x, N_FFT), result.threshold_db, model)["fraction_bands_audible"] == 0.0


@BOTH_MODELS
def test_band_rule_keeps_the_sum_of_the_removed_bins_below_the_threshold(model_cls):
    model = model_cls(SR, N_FFT)
    x = 0.01 * np.random.default_rng(0).normal(size=SR // 2)
    single, summed = delete_subthreshold(x, model), delete_subthreshold(x, model, rule="band")
    assert 0 < summed.fraction_bins_deleted < single.fraction_bins_deleted
    assert not (~summed.audible & single.audible).any()
    power, thr = 10 ** (summed.spectrum_db / 10), 10 ** (summed.threshold_db / 10)
    band = np.floor(model.z).astype(int)
    for b in np.unique(band):
        removed = np.where(summed.audible, 0, power)[band == b].sum(axis=0)
        assert (removed < thr[band == b].min(axis=0)).all()
    over = [noise_to_mask(x, d.deleted, d.threshold_db, model)["fraction_bands_audible"] for d in (single, summed)]
    assert over[1] < over[0] / 2


def test_unknown_deletion_rule_is_an_error():
    with pytest.raises(ValueError, match="the rule is sum"):
        delete_subthreshold(np.zeros(SR), Model1(SR, N_FFT), rule="sum")


@BOTH_MODELS
def test_random_deletion_has_the_same_count_in_each_band(model_cls):
    rng = np.random.default_rng(0)
    model = model_cls(SR, N_FFT)
    audible = delete_subthreshold(0.05 * rng.standard_normal(SR // 2), model).audible
    band = np.floor(model.z).astype(int)
    keep = shuffle_in_bands(audible, band, rng)
    for b in np.unique(band):
        np.testing.assert_array_equal(keep[band == b].sum(axis=0), audible[band == b].sum(axis=0))
    assert (keep != audible).any()


def test_random_deletion_is_audible():
    rng = np.random.default_rng(3)
    model = Model1(SR, N_FFT)
    x = 0.1 * rng.standard_normal(SR) + tone(LOUD_LINE, 0.3)
    result = delete_subthreshold(x, model)
    random = delete_random(x, result.audible, model, rng)
    nmr_deleted = noise_to_mask(x, result.deleted, result.threshold_db, model)["nmr_db"]
    nmr_random = noise_to_mask(x, random, result.threshold_db, model)["nmr_db"]
    # 3 dB is two times the power. The control stays in the critical bands of the deletion, so the margin is small.
    assert nmr_random > nmr_deleted + 3


def single_peak(model: Model2, line: int, level_db: float) -> np.ndarray:
    x_db = np.full(len(model.freqs), -50.0)
    x_db[line] = level_db
    return x_db


def test_model2_threshold_of_one_masker_follows_qin_equations():
    # Qin et al. (2019), section 4.1: offset -6.025 - 0.275 z, lower slope 27 dB/Bark,
    # upper slope -27 + 0.37 max(P - 40, 0) dB/Bark.
    model = Model2(SR, N_FFT)
    line, level = 40, 90.0
    idx, power = model.maskers(single_peak(model, line, level))
    assert list(idx) == [line]
    assert power[0] == pytest.approx(level, abs=1e-6)
    dz = model.z - model.z[line]
    slope = np.where(dz <= 0, 27.0, -27 + 0.37 * (level - 40))
    individual = level - 6.025 - 0.275 * model.z[line] + slope * dz
    expected = 10 * np.log10(10 ** (model.quiet_db / 10) + 10 ** (individual / 10))
    assert np.allclose(model.frame_threshold(single_peak(model, line, level)), expected)


def test_model2_upper_slope_is_flatter_for_a_louder_masker():
    model = Model2(SR, N_FFT)
    line, above = 40, 60
    soft = model.frame_threshold(single_peak(model, line, 60.0))
    loud = model.frame_threshold(single_peak(model, line, 90.0))
    assert loud[line] - loud[above] < soft[line] - soft[above]


def test_model2_keeps_only_the_strongest_masker_within_half_a_bark():
    model = Model2(SR, N_FFT)
    x_db = single_peak(model, 40, 80.0)
    near = 42
    assert abs(model.z[near] - model.z[40]) < 0.5
    x_db[near] = 70.0
    idx, _ = model.maskers(x_db)
    assert list(idx) == [40]
    x_db[near] = 85.0
    idx, _ = model.maskers(x_db)
    assert list(idx) == [near]
    # A peak more than 0.5 Bark away is a separate masker.
    far = 60
    assert model.z[far] - model.z[near] > 0.5
    x_db[far] = 50.0
    idx, _ = model.maskers(x_db)
    assert list(idx) == [near, far]


def test_model2_masker_below_threshold_in_quiet_is_ignored():
    model = Model2(SR, N_FFT)
    idx, _ = model.maskers(single_peak(model, 1, model.quiet_db[1] - 5))
    assert len(idx) == 0


def test_build_masking_selects_the_model_by_name():
    assert set(MASKING_MODELS) == {"mpeg1", "lin_abdulla"}
    model = build_masking("lin_abdulla", SR, N_FFT, 92.0)
    assert isinstance(model, Model2)
    assert model.playback_db == 92.0
    with pytest.raises(ValueError):
        build_masking("mpeg2", SR, N_FFT, 96.0)


def test_visqol_is_high_for_identical_and_lower_for_noisy_signals():
    rng = np.random.default_rng(5)
    x = tone(LOUD_LINE, 0.3)[:SR] + 0.01 * rng.standard_normal(SR)
    same = visqol_mos(x, x, SR)
    noisy = visqol_mos(x, x + 0.1 * rng.standard_normal(SR), SR)
    assert same > 4.5
    assert noisy < same - 0.5
