"""The complete pipeline on a few synthetic clips with a small model. It needs no network and no GPU."""

import json
import shutil

import numpy as np
import pandas as pd
import pytest
import soundfile as sf
import yaml

from inaudible import experiment


class BandEnergyModel:
    """A small fixed classifier: a random projection of the log energy in frequency bands."""

    name = "band-energy"
    output = "logits"
    sample_rate = 16000

    def __init__(self, n_classes: int = 8) -> None:
        self.weights = np.random.default_rng(0).standard_normal((32, n_classes))
        self.labels = [f"class_{i}" for i in range(n_classes)]

    def logits(self, waveforms: list[np.ndarray]) -> np.ndarray:
        feats = []
        for w in waveforms:
            spec = np.abs(np.fft.rfft(w)) ** 2
            feats.append(np.log10(np.array([b.sum() for b in np.array_split(spec, 32)]) + 1e-12))
        return np.array(feats) @ self.weights


def band_words(waveform: np.ndarray) -> list[str]:
    spec = np.abs(np.fft.rfft(waveform, 16000)) ** 2
    return [f"W{round(10 * np.log10(b.sum() + 1e-12))}" for b in np.array_split(spec[:4000], 8)]


class DummyRecognizer:
    """The words are the levels of 8 frequency bands."""

    name = "dummy-asr"
    sample_rate = 16000
    output = "transcripts"

    def transcripts(self, waveforms: list[np.ndarray]) -> list[str]:
        return [" ".join(band_words(w)) for w in waveforms]

    def normalize(self, text: str) -> str:
        return text.lower()


class DummyEncoder:
    """The embedding is the spectrum in 64 bands."""

    name = "dummy-speaker"
    sample_rate = 16000
    output = "embeddings"

    def embeddings(self, waveforms: list[np.ndarray]) -> np.ndarray:
        spectra = [np.abs(np.fft.rfft(w, 16000)) for w in waveforms]
        return np.array([[b.sum() for b in np.array_split(s, 64)] for s in spectra])


class DummyDetector:
    """The score is the level of the clip."""

    name = "dummy-detector"
    sample_rate = 16000
    output = "scores"

    def scores(self, waveforms: list[np.ndarray]) -> np.ndarray:
        return np.array([np.log10(np.mean(w**2)) for w in waveforms])


def base_config() -> dict:
    return {
        "codename": "smoke",
        "seed": 0,
        "data": {"clip_list": "clips.csv"},
        "masking": {"n_fft": 512},
        "audibility": {"visqol": False},
        "model": {"name": "band-energy"},
        "metrics": {"n_boot": 200, "within_margin": 0.05},
    }


@pytest.fixture
def audio_dir(tmp_path, monkeypatch):
    """Four synthetic clips and their clip list in a temporary project folder."""
    sr = 44100
    rng = np.random.default_rng(0)
    audio_dir = tmp_path / "audio"
    audio_dir.mkdir()
    names = []
    for i in range(4):
        t = np.arange(sr) / sr
        x = 0.3 * np.sin(2 * np.pi * (300 + 200 * i) * t) + 0.01 * rng.standard_normal(sr)
        names.append(f"clip{i}.wav")
        sf.write(audio_dir / names[-1], x, sr)
    clip_list = tmp_path / "clips.csv"
    pd.DataFrame({"filename": names, "category": "test", "listen": [1, 0, 0, 0]}).to_csv(clip_list, index=False)
    monkeypatch.setattr(experiment, "PROJECT_DIR", tmp_path)
    return audio_dir


# ViSQOL is slow, so only one masking model runs it.
@pytest.mark.parametrize(("masking", "visqol"), [("mpeg1", False), ("lin_abdulla", True)])
def test_pipeline_writes_all_results(tmp_path, audio_dir, masking, visqol):
    cfg = base_config()
    cfg["masking"].update({"model": masking, "playback_db": 96.0})
    cfg["audibility"]["visqol"] = visqol
    out = tmp_path / "out"
    metrics = experiment.run_experiment(cfg, out, audio_dir, device="cpu", model=BandEnergyModel())

    for name in ["clips.csv", "summary.csv", "metrics.json", "config.yaml", "environment.json", "logits.npz"]:
        assert (out / name).exists()
    assert len(list((out / "listening").glob("clip0_*.wav"))) == 4
    assert metrics["n_clips"] == 4
    assert metrics["resynthesis.js_divergence"] < 1e-6
    summary = pd.read_csv(out / "summary.csv").set_index(["condition", "measure"])
    assert summary.loc[("resynthesis_vs_between", "js_divergence"), "verdict"] == "within"
    assert json.loads((out / "metrics.json").read_text()) == metrics
    assert (("audio", "visqol_deletion") in summary.index) == visqol
    if visqol:
        assert summary.loc[("audio", "visqol_resynthesis"), "mean"] > 4.5


def run_with_truth(tmp_path, audio_dir, model, columns: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    clip_list = tmp_path / "clips.csv"
    pd.read_csv(clip_list).assign(**columns).to_csv(clip_list, index=False)
    cfg = base_config()
    cfg["data"] |= {"truth": "truth", "source": "esc50"}
    cfg["masking"].update({"model": "lin_abdulla", "playback_db": 96.0})
    experiment.run_experiment(cfg, tmp_path / "out", audio_dir, "cpu", model)
    summary = pd.read_csv(tmp_path / "out" / "summary.csv").set_index(["condition", "measure"])
    return summary, pd.read_csv(tmp_path / "out" / "clips.csv")


def test_pipeline_with_a_speech_recognizer(tmp_path, audio_dir):
    model = DummyRecognizer()
    truth = model.transcripts([sf.read(p)[0][::3] for p in sorted(audio_dir.glob("*.wav"))])
    summary, clips = run_with_truth(tmp_path, audio_dir, model, {"truth": truth})
    assert summary.loc[("resynthesis", "wer_to_original"), "mean"] == 0
    assert summary.loc[("resynthesis_vs_between", "wer_to_original"), "verdict"] == "within"
    assert summary.loc[("between_clips", "wer_to_original"), "mean"] > 0
    assert summary.loc[("resynthesis_minus_original", "wer"), "mean"] == 0
    increase = summary.loc[("deletion", "wer"), "mean"] - summary.loc[("original", "wer"), "mean"]
    assert summary.loc[("deletion_minus_original", "wer"), "mean"] == pytest.approx(increase)
    # The table keeps the text of the model, not the normalized text.
    assert clips["text_original"].str.startswith("W").all()


def test_pipeline_with_a_speaker_encoder(tmp_path, audio_dir):
    # Trial 0 and trial 1 have the same recording on the two sides.
    columns = {"enroll": ["clip0.wav", "clip1.wav", "clip0.wav", "clip0.wav"], "truth": [1, 1, 0, 0]}
    summary, clips = run_with_truth(tmp_path, audio_dir, DummyEncoder(), columns)
    assert clips["score_original"][:2].tolist() == pytest.approx([1, 1])
    assert (clips["score_deletion"][:2] < 1).all()
    assert summary.loc[("original", "eer"), "mean"] == 0
    assert summary.loc[("resynthesis_vs_between", "score_change"), "verdict"] == "within"
    assert summary.loc[("resynthesis_vs_between", "cosine_distance"), "verdict"] == "within"
    saved = np.load(tmp_path / "out" / "embeddings.npz")
    # The control replaces the clip of the trial, but not its enrollment recording (clip0 in the last trial).
    swapped = experiment.cosine_similarity(saved["original"][:1], saved["original"][saved["partner"]][3:])
    assert clips["score_change_between_clips"][3] == pytest.approx(abs(swapped[0] - clips["score_original"][3]))


def test_pipeline_with_a_detector(tmp_path, audio_dir):
    summary, _ = run_with_truth(tmp_path, audio_dir, DummyDetector(), {"truth": [1, 0, 1, 0]})
    assert ("deletion_minus_original", "eer") in summary.index
    assert summary.loc[("resynthesis", "score_change"), "mean"] == pytest.approx(0, abs=1e-9)


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")
def test_pipeline_with_codecs(tmp_path, audio_dir):
    cfg = base_config()
    cfg["data"]["truth"] = "category"
    cfg["masking"].update({"model": "lin_abdulla", "playback_db": 96.0})
    cfg["codecs"] = {"mp3": [128, 32], "opus": [16]}
    model = BandEnergyModel()
    model.labels[0] = "test"
    experiment.run_experiment(cfg, tmp_path / "out", audio_dir, "cpu", model)
    summary = pd.read_csv(tmp_path / "out" / "summary.csv").set_index(["condition", "measure"])
    for condition in ["mp3_128", "mp3_32", "opus_16"]:
        for suffix, measure in [
            ("", "js_divergence"),
            ("_vs_between", "js_divergence"),
            ("_minus_original", "top1_error"),
        ]:
            assert (condition + suffix, measure) in summary.index
    assert summary.loc[("audio", "kbps_mp3_32"), "mean"] == pytest.approx(32, rel=0.2)
    assert summary.loc[("audio", "nmr_db_mp3_128"), "mean"] < summary.loc[("audio", "nmr_db_mp3_32"), "mean"]
    assert "deletion" not in summary.index.get_level_values("condition")


def test_a_clip_can_be_only_one_time_in_the_list(tmp_path, audio_dir):
    with pytest.raises(ValueError, match="two times"):
        run_with_truth(tmp_path, audio_dir, DummyDetector(), {"filename": "clip0.wav", "truth": [1, 0, 1, 0]})


@pytest.mark.parametrize(
    ("output", "truth"), [("logits", ["a", "x"]), ("transcripts", ["a", ""]), ("scores", ["bonafide", "spoof"])]
)
def test_check_truth_rejects_an_incorrect_column(output, truth):
    with pytest.raises(ValueError):
        experiment.check_truth(output, pd.Series(truth), ["a", "b"])


def test_error_of_a_classifier_uses_only_the_classes_of_the_list():
    logits = np.array([[9.0, 2.0, 1.0], [9.0, 1.0, 2.0]])
    error = experiment.error_statistic("logits", logits, pd.Series(["b", "b"]), ["a", "b", "c"])
    assert error(np.arange(2)) == 0
    error = experiment.error_statistic("logits", logits, pd.Series(["b", "c"]), ["a", "b", "c"])
    assert error(np.arange(2)) == 0
    error = experiment.error_statistic("logits", logits, pd.Series(["c", "b"]), ["a", "b", "c"])
    assert error(np.arange(2)) == 1


GRID = {"masking.model": ["mpeg1", "lin_abdulla"], "masking.playback_db": [96.0, 92.0]}


def test_expand_grid_makes_all_variants():
    variants = experiment.expand_grid(base_config(), GRID)
    assert [v["codename"] for v in variants] == [
        "smoke-mpeg1-96",
        "smoke-mpeg1-92",
        "smoke-lin_abdulla-96",
        "smoke-lin_abdulla-92",
    ]
    assert variants[3]["masking"] == {"n_fft": 512, "model": "lin_abdulla", "playback_db": 92.0}
    assert variants[3]["variant"] == {"masking.model": "lin_abdulla", "masking.playback_db": 92.0}
    assert all(v["job"] == "smoke" for v in variants)
    # Each variant differs from the job config only in the grid keys.
    for v in variants:
        rest = {k: val for k, val in v.items() if k not in ("codename", "job", "variant")}
        del rest["masking"]["model"], rest["masking"]["playback_db"]
        assert rest == {k: val for k, val in base_config().items() if k != "codename"}


def test_expand_grid_rejects_a_value_in_two_places():
    cfg = base_config()
    cfg["masking"]["playback_db"] = 96.0
    with pytest.raises(ValueError, match="masking.playback_db"):
        experiment.expand_grid(cfg, GRID)


def test_shared_grid_is_the_grid_of_t3():
    grid = yaml.safe_load((experiment.PROJECT_DIR / "jobs" / "grid.yaml").read_text())
    assert grid == {**GRID, "masking.rule": ["band"]}


def test_load_variants(tmp_path, monkeypatch):
    job = tmp_path / "runs" / "2026-11-19_01_smoke"
    job.mkdir(parents=True)
    cfg = base_config()
    del cfg["codename"]
    (job / "smoke.yaml").write_text(yaml.safe_dump({**cfg, "grid": "jobs/grid.yaml"}))
    (job / "single.yaml").write_text(yaml.safe_dump(cfg))
    monkeypatch.setattr(experiment, "RUNS_DIR", tmp_path / "runs")
    assert len(experiment.load_variants("smoke")) == 4
    assert all("grid" not in v for v in experiment.load_variants("smoke"))
    assert experiment.load_variants("single") == [{**cfg, "codename": "single"}]
    (job / "check.yaml").write_text(yaml.safe_dump({**cfg, "grid": {"masking.model": ["mpeg1", "lin_abdulla"]}}))
    assert [v["codename"] for v in experiment.load_variants("check")] == ["check-mpeg1", "check-lin_abdulla"]


def test_clip_level_gives_each_clip_the_same_spl(tmp_path, audio_dir):
    x, sr = sf.read(audio_dir / "clip0.wav")
    sf.write(audio_dir / "clip0.wav", 0.01 * x, sr, subtype="FLOAT")
    cfg = base_config()
    cfg["masking"].update({"model": "mpeg1", "clip_level_db": 65.0})
    audio = experiment.process_clips(cfg, tmp_path / "out", audio_dir)
    assert np.allclose(audio.stats["clip_spl_db"], 65.0)
    # The models get the samples of the file. Only the masking threshold uses the level.
    assert np.array_equal(audio.waves["original"][0], sf.read(audio_dir / "clip0.wav")[0])
    # A sine with full scale has the level playback_db.
    sine = np.sin(2 * np.pi * 1000 * np.arange(sr) / sr)
    assert experiment.playback_level(sine, {"playback_db": 96.0}) == pytest.approx((96.0, 96.0), abs=1e-3)
    cfg["masking"]["playback_db"] = 96.0
    with pytest.raises(ValueError, match="playback_db or clip_level_db"):
        experiment.process_clips(cfg, tmp_path / "out", audio_dir)


def test_the_config_selects_the_deletion_rule(tmp_path, audio_dir):
    deleted = {}
    for rule in (None, "bin", "band"):
        cfg = base_config()
        cfg["masking"].update({"model": "mpeg1", "playback_db": 96.0} | ({"rule": rule} if rule else {}))
        audio = experiment.process_clips(cfg, tmp_path / "out", audio_dir)
        deleted[rule] = audio.stats["fraction_bins_deleted"]
    assert deleted[None].equals(deleted["bin"])
    assert (deleted["band"] < deleted["bin"]).all()


def test_clip_level_does_not_depend_on_the_gain_of_the_recorder():
    loud = 0.1 * np.random.default_rng(0).standard_normal(44100)
    audible = []
    for x in (loud, 0.01 * loud):
        playback_db, clip_db = experiment.playback_level(x, {"clip_level_db": 65.0})
        assert clip_db == pytest.approx(65.0)
        model = experiment.build_masking("mpeg1", 44100, 512, playback_db)
        audible.append(experiment.delete_subthreshold(x, model).audible)
    assert (audible[0] == audible[1]).mean() > 0.999


def test_mlflow_records_each_variant(tmp_path, audio_dir):
    import mlflow

    uri = f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"
    for cfg in experiment.expand_grid(base_config(), GRID):
        out = tmp_path / "output" / cfg["codename"]
        experiment.run_experiment(cfg, out, audio_dir, device="cpu", model=BandEnergyModel())
        assert yaml.safe_load((out / "config.yaml").read_text())["variant"] == cfg["variant"]
        experiment.log_to_mlflow(out, uri)
    mlflow.set_tracking_uri(uri)
    runs = mlflow.search_runs(experiment_names=["inaudible"])
    assert sorted(runs["tags.variant"]) == sorted(
        f"masking.model={m}, masking.playback_db={p}"
        for m in GRID["masking.model"]
        for p in GRID["masking.playback_db"]
    )
    assert set(runs["tags.job"]) == {"smoke"}
    assert set(runs["params.masking.playback_db"]) == {"96.0", "92.0"}


def test_models_can_share_the_processed_audio(tmp_path, audio_dir):
    cfg = base_config()
    cfg["masking"].update({"model": "lin_abdulla", "playback_db": 96.0})
    audio = experiment.process_clips(cfg, tmp_path / "audio_out", audio_dir)
    alone = experiment.run_experiment(cfg, tmp_path / "alone", audio_dir, "cpu", BandEnergyModel())
    shared = experiment.run_experiment(cfg, tmp_path / "shared", audio_dir, "cpu", BandEnergyModel(), audio)
    assert {k: v for k, v in alone.items() if "time" not in k} == {k: v for k, v in shared.items() if "time" not in k}
    cfg["masking"]["playback_db"] = 92.0
    with pytest.raises(ValueError, match="different settings"):
        experiment.run_experiment(cfg, tmp_path / "other", audio_dir, "cpu", BandEnergyModel(), audio)
