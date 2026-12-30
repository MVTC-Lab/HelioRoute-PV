"""One development run per command. No downloads or implicit training."""

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

import argparse
from pathlib import Path
from exp.protocol import MODELS, PLAN, policy


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("task", choices=("check", "train", "evaluate"))
    cli.add_argument(
        "--data", type=Path, required=True, help="Directory of original PVOD station CSVs"
    )
    cli.add_argument("--period", choices=("A", "B"), default="A")
    cli.add_argument("--horizon", type=int, choices=PLAN["horizons"], default=16)
    cli.add_argument("--seed", type=int, choices=PLAN["seeds"], default=371639)
    cli.add_argument("--model", choices=MODELS, default="D1")
    cli.add_argument(
        "--sfph",
        choices=("all", "post", "off"),
        help="Default is off for Crossformer and the three external baselines, all otherwise",
    )
    cli.add_argument("--device", default=None, help="Default: CUDA if available, else CPU")
    cli.add_argument(
        "--output", type=Path, help="A new directory, required for training or scoring"
    )
    cli.add_argument(
        "--checkpoint", type=Path, help="Local trusted weights from the same split and model"
    )
    a = cli.parse_args()
    if not __debug__:
        cli.error("Run Python with assertions enabled")
    if (a.task == "evaluate") != bool(a.checkpoint):
        cli.error("Use --checkpoint only with evaluate")
    if a.task != "check" and not a.output:
        cli.error("Training and evaluation require a new --output directory")
    try:
        a.sfph = policy(a.period, a.horizon, a.seed, a.model, a.sfph)
    except ValueError as error:
        cli.error(str(error))
    if a.output and a.output.exists() and a.task != "check":
        cli.error("Choose a new --output directory")
    if a.checkpoint and not a.checkpoint.is_file():
        cli.error("Checkpoint not found")
    missing = [site for site in PLAN["site_ids"] if not (a.data / (site + ".csv")).is_file()]
    if missing:
        cli.error("Missing PVOD files for " + ", ".join(missing) + ". See dataset/README.md")
    from exp.experiment import run_experiment

    run_experiment(a)


if __name__ == "__main__":
    main()
