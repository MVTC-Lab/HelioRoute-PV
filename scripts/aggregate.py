"""Recompute Table 3 from a complete main run. Never overwrite the published files."""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean
import math

from experiments import ROOT, PLAN, plan

KEYS = {"mse": "day_mse", "mae": "day_mae", "all_mse": "all_mse", "all_mae": "all_mae"}


def table(root):
    cells = {}
    expected = json.loads((ROOT / "configs/expected.json").read_text(encoding="utf-8"))
    for job in plan("main"):
        folder = job.folder(root)
        rec = json.loads((folder / "run.json").read_text(encoding="utf-8"))
        for k in ("task", "period", "horizon", "model", "seed", "sfph"):
            if rec[k] != getattr(job, k):
                raise ValueError(f"{folder}: inconsistent {k}")
        reference = expected[f"{job.period}_{job.horizon}"]
        if rec["epoch_order"] != reference["order"][str(job.seed)] or rec["windows"] != reference["windows"]:
            raise ValueError(f"{folder}: input counts or sampling orders differ from the protocol")
        if job.source:
            original = json.loads((job.folder(root, job.source) / "run.json").read_text(encoding="utf-8"))
            if original["checkpoint_sha256"] != rec["checkpoint_sha256"]:
                raise ValueError(f"{folder}: the output control must reuse the original weights")
        elif rec["updates"] != PLAN["updates"]:
            raise ValueError(f"{folder}: incomplete trajectory")
        with (folder / "plant_scores.csv").open(encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        if sorted(row["site"] for row in rows) != sorted(PLAN["site_ids"]):
            raise ValueError(f"{folder}: unexpected or duplicate plant")
        name = "Crossformer_SFPH" if job.source else job.model
        for metric, key in KEYS.items():
            value = mean(float(row[key]) for row in rows)
            if not math.isfinite(value) or not math.isclose(value, rec["scores"][key], abs_tol=1e-12, rel_tol=0):
                raise ValueError(f"{folder}: inconsistent {metric}")
            cells.setdefault((name, job.horizon, metric), []).append(value)
    for (name, h, metric), values in cells.items():
        if len(values) != len(PLAN["seeds"]):
            raise ValueError("Incomplete seed set")
        yield name, h, metric, mean(values)
    for name in sorted({key[0] for key in cells}):
        for metric in KEYS:
            yield name, "Avg", metric, mean(mean(cells[name, h, metric]) for h in PLAN["horizons"])


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--runs", type=Path, default=ROOT / "runs" / "main")
    cli.add_argument("--out", type=Path)
    a = cli.parse_args()
    out = a.out or a.runs / "Table_3_recomputed.csv"
    rows = list(table(a.runs))
    if len(rows) != 96:
        raise ValueError("Incomplete benchmark")
    with out.open("x", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["model", "h", "metric", "capacity_loss"])
        writer.writerows(rows)
    print(f"Wrote {len(rows)} entries to {out}")


if __name__ == "__main__":
    main()
