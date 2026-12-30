"""Verify model files and replay initialization, without PVOD or fitting."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from exp.experiment import state_hash
from models.baselines import Baseline
from utils.runtime import reset


@torch.inference_mode()
def check(strict=False):
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    meta = json.loads((ROOT / "configs/baseline_reference.json").read_text(encoding="utf-8"))
    for name, expected in meta["packaged_sha256"].items():
        data = (ROOT / name).read_bytes().replace(b"\r\n", b"\n")
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError(f"Unexpected source content: {name}")
    if len(meta["runs"]) != 27:
        raise ValueError("Expected 27 archived fits")
    matches = 0
    x = torch.linspace(-1, 1, 2 * 96 * 7).view(2, 96, 7)
    for row in meta["runs"]:
        h = row["horizon"]
        reset(row["seed"])
        model = Baseline(row["model"], h).eval()
        matches += state_hash(model) == row["initial_sha256"]
        if sum(p.numel() for p in model.parameters()) != row["parameters"]:
            raise ValueError(f"Parameter mismatch for {row['model']}, H{h}")
        y = model(x)
        if y.shape != (2, h) or not torch.isfinite(y).all():
            raise ValueError("Invalid model output")
        z = torch.full((2, h, 5), float("nan"))
        torch.testing.assert_close(y, model(x, z, z, None), atol=0, rtol=0)
        torch.testing.assert_close(y, model.net(x, None, None, None)[..., 6], atol=0, rtol=0)
    print("Source files, shapes, parameter counts and power extraction verified for 27 configurations.")
    print(f"PyTorch {torch.__version__}: {matches}/27 initial states match the archived digests.")
    if matches != 27:
        message = "Initialization differs. Use the original PyTorch 2.2.2 environment for exact replay."
        if strict:
            raise SystemExit(message)
        print("WARNING:", message)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--strict-init", action="store_true", help="Fail on any historical initialization mismatch")
    check(cli.parse_args().strict_init)
