import numpy as np
import pytest

from inaudible.deletion import analyze, delete_subthreshold, synthesize
from inaudible.grid import BandInput, Grid, mel_edges, patches_to_bands, project_bands, project_waveform
from inaudible.masking import build_masking

SR = 44100
N_FFT = 512  # The value of all jobs.
GRID = Grid(N_FFT, SR, 5 * SR)

# The inputs of the models of the project (sample rate, FFT and hop come from the code of the authors).
INPUTS = {
    "ast": (BandInput(mel_edges(128, 20, 8000), 0.01, 0.0125), (128, 1024)),
    "panns": (BandInput(mel_edges(64, 50, 14000, "slaney"), 0.01), (64, 501)),
    "beats": (BandInput(mel_edges(128, 20, 8000), 0.01, 0.0125), (128, 498)),
    "ast-birdset": (BandInput(mel_edges(128, 0, 16000), 0.01), (128, 1024)),
}


def noise(n: int, seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).normal(0, 0.1, n)


POWER = np.abs(analyze(noise(GRID.n_samples), N_FFT)) ** 2
SILENCE = np.zeros(GRID.shape)


@pytest.mark.parametrize("n_samples", [5 * SR, 5 * SR + 1, 3 * 256, 32000])
def test_grid_has_the_shape_of_the_stft_and_of_the_audible_mask(n_samples):
    x = noise(n_samples)
    grid = Grid(N_FFT, SR, n_samples)
    assert analyze(x, N_FFT).shape == grid.shape
    assert delete_subthreshold(x, build_masking("mpeg1", SR, N_FFT, 96.0)).audible.shape == grid.shape
    assert len(grid.line_edges_hz) == grid.shape[0] + 1 and len(grid.frame_edges_s) == grid.shape[1] + 1


@pytest.mark.parametrize("name", INPUTS)
@pytest.mark.parametrize("power", [POWER, SILENCE], ids=["noise", "silence"])
def test_bands_keep_the_mass(name, power):
    source, shape = INPUTS[name]
    values = np.random.default_rng(1).normal(size=shape)  # A map with positive and negative values.
    values[:, source.first_center_s + np.arange(shape[1]) * source.hop_s > 5 + 1e-9] = 0  # The padding.
    p = project_bands(values, source, GRID, power)
    assert p.values.shape == GRID.shape
    assert p.values.sum() == pytest.approx(values.sum(), abs=1e-6)
    assert p.outside == pytest.approx(0, abs=1e-6)


def test_padding_is_outside():
    source, shape = INPUTS["ast"]
    values = np.zeros(shape)
    values[:, 900] = 1.0  # 9 s, in the padding of a clip of 5 s
    values[40, 100] = 5.0
    p = project_bands(values, source, GRID, POWER)
    assert p.outside == pytest.approx(shape[0])
    assert p.values.sum() == pytest.approx(5.0)


def test_bands_go_to_the_correct_cell():
    source, shape = INPUTS["ast"]
    values = np.zeros(shape)
    band, frame = 80, 200
    values[band, frame] = 1.0
    p = project_bands(values, source, GRID, np.ones(GRID.shape))
    line, t = np.unravel_index(p.values.argmax(), p.values.shape)
    assert abs(line * SR / N_FFT - source.band_edges_hz[band + 1]) <= SR / N_FFT
    assert abs(t * GRID.hop / SR - (0.0125 + frame * 0.01)) <= GRID.hop / SR


def test_power_moves_the_mass_to_the_strong_line():
    edges = np.array([500.0, 1000.0, 1500.0])
    line = round(1200 / (SR / N_FFT))
    power = np.full(GRID.shape, 1e-6)
    power[line] = 1.0
    values = np.zeros((1, 500))
    values[0, 100:200] = 1.0
    by_power = project_bands(values, BandInput(edges, 0.01), GRID, power).values.sum(axis=1)
    by_area = project_bands(values, BandInput(edges, 0.01), GRID, np.ones(GRID.shape)).values.sum(axis=1)
    assert by_power[line] > 0.99 * by_power.sum()
    assert by_area[line] < 0.5 * by_area.sum()


def test_digital_silence_gives_the_division_by_the_triangle():
    source, shape = INPUTS["panns"]
    p = project_bands(np.ones(shape), source, GRID, SILENCE)
    assert np.allclose(p.values, project_bands(np.ones(shape), source, GRID, np.ones(GRID.shape)).values)


@pytest.mark.parametrize(
    ("patches", "shape", "size", "stride"),
    [((12, 101), (128, 1024), 16, 10), ((8, 31), (128, 498), 16, 16), ((2, 15), (64, 501), 32, 32)],
    ids=["ast", "beats", "cnn14"],
)
def test_patches_keep_the_mass(patches, shape, size, stride):
    values = np.random.default_rng(2).normal(size=patches)
    bands = patches_to_bands(values, shape, size, stride)
    assert bands.shape == shape
    assert bands.sum() == pytest.approx(values.sum())
    one = np.zeros(patches)
    one[1, 2] = 1.0
    rows, columns = np.nonzero(patches_to_bands(one, shape, size, stride))
    assert (rows.min(), rows.max()) == (stride, stride + size - 1)
    assert (columns.min(), columns.max()) == (2 * stride, 2 * stride + size - 1)


def test_patches_outside_the_spectrogram_are_an_error():
    with pytest.raises(ValueError, match="do not fit"):
        patches_to_bands(np.ones((3, 3)), (128, 32), 16, 16)


@pytest.mark.parametrize("n_samples", [SR, SR + 7])
def test_waveform_keeps_the_mass(n_samples):
    x, c = noise(n_samples), noise(n_samples, 1)
    p = project_waveform(x, c, Grid(N_FFT, SR, n_samples))
    assert p.values.sum() == pytest.approx(np.dot(x, c))
    assert abs(p.outside) < 1e-9


def test_waveform_attribution_is_the_effect_of_the_deletion_of_the_bins():
    # For a linear model F(x) = c x, the attribution of a set of bins is the change of F after their deletion.
    x, c = noise(SR), noise(SR, 1)
    p = project_waveform(x, c, Grid(N_FFT, SR, len(x)))
    removed = np.random.default_rng(3).random(p.values.shape) < 0.3
    y = synthesize(np.where(removed, 0, analyze(x, N_FFT)), N_FFT, len(x))
    assert p.values[removed].sum() == pytest.approx(np.dot(c, x - y))


def test_mel_edges_agree_with_the_known_values():
    # The output of librosa.mel_frequencies(n_mels=5, fmin=0, fmax=11025), librosa 1.0.1.
    assert mel_edges(3, 0, 11025, "slaney") == pytest.approx([0, 831.84324134, 1982.6699184, 4675.35408823, 11025])
    # The HTK formula is 2595 log10(1 + f / 700).
    htk = 2595 * np.log10(1 + mel_edges(10, 20, 8000) / 700)
    assert np.allclose(np.diff(htk), np.diff(htk)[0])
