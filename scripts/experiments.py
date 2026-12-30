"""List the study runs. Only --execute can launch a fitting or evaluation process."""
import argparse
from dataclasses import dataclass
from pathlib import Path
import shlex
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from exp.protocol import EXTERNAL, MAIN, PLAN, policy

SUITES = ("main", "baselines", "ablation", "timing", "cf_train", "period_b")


@dataclass(frozen=True)
class Job:
    period: str
    horizon: int
    seed: int
    model: str
    sfph: str
    source: str = ""

    @property
    def task(self):
        return "evaluate" if self.source else "train"

    def folder(self, root, rule=None):
        return root / f"{self.period}_H{self.horizon}_{self.seed}_{self.model}_{rule or self.sfph}"

    def command(self, root, data, device):
        cmd = [sys.executable, str(ROOT / "run.py"), self.task, "--data", str(data),
               "--period", self.period, "--horizon", str(self.horizon), "--seed", str(self.seed),
               "--model", self.model, "--sfph", self.sfph, "--output", str(self.folder(root))]
        if self.source:
            cmd += ["--checkpoint", str(self.folder(root, self.source) / "selected.pth")]
        if device:
            cmd += ["--device", device]
        return cmd


def plan(suite):
    if suite not in SUITES:
        raise ValueError("Unknown suite")
    period = "B" if suite == "period_b" else "A"
    horizons = PLAN["horizons"] if suite in ("main", "baselines", "timing") else (16,)
    for h in horizons:
        for seed in PLAN["seeds"]:
            def job(model, rule, source=""):
                return Job(period, h, seed, model, policy(period, h, seed, model, rule), source)

            if suite in ("main", "baselines"):
                for model in (MAIN if suite == "main" else EXTERNAL):
                    yield job(model, "all" if model == "D1" else "off")
                    if model == "Crossformer":
                        yield job(model, "post", "off")
            elif suite == "ablation":
                for model in ("D1", "no_SGCD", "no_AR_SPACA", "D0"):
                    yield job(model, "all")
                yield job("D1", "off")
            elif suite == "timing":
                for model in ("D0", "D1"):
                    yield job(model, "off")
                    yield job(model, "post", "off")
            elif suite == "cf_train":
                yield job("Crossformer", "all")
            elif suite == "period_b":
                for model in ("D0", "D1"):
                    yield job(model, "all")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("suite", choices=SUITES)
    cli.add_argument("--model", choices=MAIN + ("D0", "no_SGCD", "no_AR_SPACA"))
    cli.add_argument("--horizon", type=int, choices=PLAN["horizons"])
    cli.add_argument("--seed", type=int, choices=PLAN["seeds"])
    cli.add_argument("--data", type=Path, default=ROOT / "dataset" / "PVOD")
    cli.add_argument("--output", type=Path, help="Defaults to runs/<suite> under the repository")
    cli.add_argument("--device")
    cli.add_argument("--execute", action="store_true", help="Launch the listed commands sequentially")
    a = cli.parse_args()
    jobs = [j for j in plan(a.suite) if (not a.model or a.model == j.model)
            and (not a.seed or a.seed == j.seed) and (not a.horizon or a.horizon == j.horizon)]
    if not jobs:
        cli.error("No matching experiment in this suite")
    root = (a.output or ROOT / "runs" / a.suite).resolve()
    fits = sum(j.task == "train" for j in jobs)
    print(f"{fits} fits, {fits * PLAN['updates']} updates, {len(jobs)-fits} fixed-weight evaluations.")
    if not a.execute:
        print("Preview only. Add --execute to run these commands.")
    else:
        for j in jobs:
            if j.folder(root).exists():
                cli.error(f"Output exists: {j.folder(root)}. Use a fresh --output.")
    for j in jobs:
        cmd = j.command(root, a.data.resolve(), a.device)
        print(subprocess.list2cmdline(cmd) if sys.platform == "win32" else shlex.join(cmd), flush=True)
        if a.execute:
            subprocess.run(cmd, cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
