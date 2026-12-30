"""Reconstruct all 96 Table 3 cells from fitted plant averages. No dependencies."""

import csv
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1] / "results"


def rows(name):
    with (ROOT / name).open(encoding="utf8", newline="") as file:
        yield from csv.DictReader(file)


def verify():
    models = {"D1": "D1_train", "Crossformer_SFPH": "CF_post"}
    metrics = ("mse", "mae", "all_mse", "all_mae")
    values = defaultdict(dict)
    for row in rows("by_plant_seed.csv"):
        for m in metrics:
            values[row["model"], row["h"], m][row["site"], row["seed"]] = float(row[m])

    def aggregate(model, h, m):
        pts = values[model, h, m]
        assert len(pts) == 24 and len(set(x[0] for x in pts)) == 8
        return mean(pts.values())

    count = 0
    for row in rows("Table_3.csv"):
        model = models.get(row["model"], row["model"])
        h, m = row["h"], row["metric"]
        horizons = ("16", "48", "96") if h == "Avg" else [h]
        score = mean(aggregate(model, x, m) for x in horizons)
        if not math.isclose(score, float(row["capacity_loss"]), rel_tol=0, abs_tol=1e-12):
            raise ValueError((row, score))
        count += 1
    assert count == 96
    print("All 96 Table 3 values agree at absolute tolerance 1e-12.")

    def avg(model):
        return mean(aggregate(model, h, "all_mae") for h in ("16", "48", "96"))

    for name, ref in [
        ("D1_train", "Crossformer"),
        ("CF_post", "Crossformer"),
        ("D1_train", "CF_post"),
    ]:
        print(f"{name} vs {ref}, mean all-hour MAE reduction {100*(1-avg(name)/avg(ref)):.2f}%")


if __name__ == "__main__":
    verify()
