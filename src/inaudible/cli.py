"""The command "inaudible".

- "inaudible run <config>" runs an experiment and writes its results.
- "inaudible delete <input> <output>" removes the sound below the masking threshold from one audio file.
"""

import argparse
from pathlib import Path

import soundfile as sf

from inaudible import __version__
from inaudible.data import CACHE_DIR, read_audio
from inaudible.deletion import RULES, delete_subthreshold
from inaudible.experiment import load_variants, run_experiment
from inaudible.masking import MASKING_MODELS, build_masking


def run(config: str, out: Path, audio: Path | None, device: str) -> None:
    for cfg in load_variants(config):
        folder = out / cfg["codename"]
        run_experiment(cfg, folder, audio or CACHE_DIR / cfg["data"].get("source", "esc50"), device)
        print(f"{cfg['codename']}: the results are in {folder}")


def delete(source: Path, target: Path, model: str, playback_db: float, rule: str, n_fft: int) -> None:
    x, sample_rate = read_audio(source)
    result = delete_subthreshold(x, build_masking(model, sample_rate, n_fft, playback_db), rule)
    # A 16-bit file adds noise, and it clips a sample above full scale. Only WAV has float samples in all programs.
    sf.write(target, result.deleted, sample_rate, subtype="FLOAT" if target.suffix.lower() == ".wav" else None)
    print(f"bins deleted: {result.fraction_bins_deleted:.1%}, energy deleted: {result.fraction_energy_deleted:.2%}")


def main(argv: list[str] | None = None) -> None:
    show_defaults = argparse.ArgumentDefaultsHelpFormatter
    parser = argparse.ArgumentParser(prog="inaudible", description="How much an audio model uses inaudible sound.")
    parser.add_argument("--version", action="version", version=__version__)
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("run", help="run the experiment of a config file", formatter_class=show_defaults)
    p.add_argument("config", help="a YAML file, or the codename of a config in jobs/runs")
    p.add_argument("--out", type=Path, default=Path("output"), help="the folder for the results")
    p.add_argument("--audio", type=Path, help="the folder of the audio files (None: the cache of the source)")
    p.add_argument("--device", default="cuda", help="the PyTorch device")
    p = commands.add_parser("delete", help="remove the inaudible part of a file", formatter_class=show_defaults)
    p.add_argument("source", type=Path)
    p.add_argument("target", type=Path)
    p.add_argument("--model", choices=sorted(MASKING_MODELS), default="mpeg1", help="the masking model")
    p.add_argument("--playback-db", type=float, default=96.0, help="SPL of a full-scale sine")
    p.add_argument("--rule", choices=RULES, default="band", help="the deletion rule")
    p.add_argument("--n-fft", type=int, default=512, help="the length of the STFT window")
    args = vars(parser.parse_args(argv))
    {"run": run, "delete": delete}[args.pop("command")](**args)
