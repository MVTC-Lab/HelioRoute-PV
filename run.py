"""One development run per command. No downloads or implicit training."""

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

import argparse
import json
from pathlib import Path
import random
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Subset
from models import ARMS, HelioRoutePV
from pvod import PLAN, STATIONS, prepare, array_hash


def reset(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def batches(ds, device, order=None):
    if order is not None:
        ds = Subset(ds, order.tolist())
    for batch in DataLoader(ds, batch_size=32, shuffle=False, num_workers=0):
        yield tuple(t.to(device) for t in batch)


@torch.inference_mode()
def score(model, ds, info, device, project, dest=None):
    model.eval()
    pred, labels, sun = [], [], []
    for x, future, past, site, y in batches(ds, device):
        pred.append(model(x, future, past, site, project=project).cpu().numpy())
        labels.append(y.cpu().numpy())
        sun.append(future[..., 0].cpu().numpy())
    pred, labels, sun = map(np.concatenate, (pred, labels, sun))
    if not np.isfinite(pred).all():
        raise ValueError("Nonfinite prediction")
    valid = np.isfinite(labels)
    daylight = valid & (sun > np.sin(np.deg2rad(10)))
    # Convert power deviations in MW to kW before dividing by nameplate kW.
    scale = np.array([s["std"][-1] * 1000 / s["capacity_kw"] for s in info["sites"]])
    e = np.where(valid, pred - labels, 0.0).astype(np.float64) * scale[ds.sid, None]
    dates = ds.time.astype("datetime64[ns]").astype("datetime64[D]")
    frame = pd.DataFrame({"site": np.array(STATIONS)[ds.sid], "issue_date": dates})
    for name, mask in (("day", daylight), ("all", valid)):
        frame[name + "_n"] = mask.sum(axis=1)
        frame[name + "_sse"] = np.where(mask, e**2, 0).sum(axis=1)
        frame[name + "_sae"] = np.where(mask, np.abs(e), 0).sum(axis=1)
    grouped = frame.groupby(["site", "issue_date"]).sum()
    means = pd.DataFrame(index=grouped.index)
    for prefix in ("day", "all"):
        n = grouped[prefix + "_n"].replace(0, np.nan)
        means[prefix + "_mse"] = grouped[prefix + "_sse"] / n
        means[prefix + "_mae"] = grouped[prefix + "_sae"] / n
    sites = means.groupby(level=0).mean()
    if len(sites) != 8 or sites.isna().any().any():
        raise ValueError("No score for at least one plant")
    if dest:
        grouped.to_csv(dest / "daily.csv")
        sites.to_csv(dest / "plant_scores.csv")
    return sites.mean().to_dict()


def fit(model, data, orders, info, device, seed, projected, output):
    cfg = PLAN["optimizer"]
    opt = torch.optim.Adam(
        model.parameters(),
        lr=cfg["lr_by_epoch"][0],
        betas=tuple(cfg["betas"]),
        eps=cfg["epsilon"],
        weight_decay=0,
    )
    best = float("inf")
    records = []
    for ep, order in enumerate(orders, 1):
        lr = cfg["lr_by_epoch"][ep - 1]
        opt.param_groups[0]["lr"] = lr
        reset(seed + ep * 100003)
        model.train()
        loss_sum = torch.zeros((), device=device, dtype=torch.float64)
        for step, (x, future, past, ids, y) in enumerate(batches(data["fit"], device, order), 1):
            pred = model(x, future, past, ids, project=projected)
            loss = (pred - y).square().mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            loss_sum += loss.detach().double()
        if step != 576 or not torch.isfinite(loss_sum):
            raise RuntimeError("Invalid epoch")
        mse = score(model, data["select"], info, device, projected)["day_mse"]
        if mse < best:
            best, chosen = mse, ep
            weights = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        records.append(
            dict(
                epoch=ep,
                learning_rate=lr,
                order=array_hash(order),
                updates=step,
                train_mse=float(loss_sum) / step,
                selection_day_mse=mse,
            )
        )
        print(json.dumps(records[-1]), flush=True)
    torch.save(weights, output / "selected.pth")
    model.load_state_dict(weights, strict=True)
    return dict(selected_epoch=chosen, history=records)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("task", choices=("check", "train", "evaluate"))
    cli.add_argument(
        "--data", type=Path, required=True, help="Directory of original PVOD station CSVs"
    )
    cli.add_argument("--period", choices=("A", "B"), default="A")
    cli.add_argument("--horizon", type=int, choices=PLAN["horizons"], default=16)
    cli.add_argument("--seed", type=int, choices=PLAN["seeds"], default=371639)
    cli.add_argument("--model", choices=ARMS, default="D1")
    cli.add_argument(
        "--sfph",
        choices=("all", "post", "off"),
        help="Default is off for Crossformer, all otherwise",
    )
    cli.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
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
    if a.sfph is None:
        a.sfph = "off" if a.model == "Crossformer" else "all"
    if a.period == "B" and (a.horizon != 16 or a.model not in ("D0", "D1") or a.sfph != "all"):
        cli.error(
            "Independent sampling in B covers only four-hour D0 and D1 with SFPH throughout"
        )
    if a.horizon != 16 and (
        a.model not in ("D0", "D1", "Crossformer")
        or (a.model == "D0" and a.sfph == "all")
        or (a.model == "Crossformer" and a.sfph == "all")
    ):
        cli.error("Combination outside the 12 h and 24 h comparisons")
    if a.model in ("no_SGCD", "no_AR_SPACA", "Swap34") and a.sfph != "all":
        cli.error("These controls use SFPH throughout")
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    data, orders, info = prepare(a.data, a.period, a.horizon, a.seed, a.task == "check")
    print(info["windows"])
    if a.task == "check":
        print(
            "Window counts, history cutoffs, fitting controls and eight sampling orders verified."
        )
        return
    device = torch.device(a.device)
    reset(a.seed)
    model = HelioRoutePV(
        a.horizon,
        [s["zero"] for s in info["sites"]],
        [s["phase"]["strength"] for s in info["sites"]],
        a.model,
    ).to(device)
    run = dict(
        period=a.period,
        model=a.model,
        horizon=a.horizon,
        seed=a.seed,
        sfph=a.sfph,
        torch=torch.__version__,
        parameters=sum(p.numel() for p in model.parameters()),
    )
    if a.task == "evaluate":
        state = torch.load(a.checkpoint, map_location=device, weights_only=True)
        for key in ("zero_levels", "spaca_strengths"):
            if not torch.allclose(state[key], getattr(model, key), rtol=1e-6, atol=1e-6):
                raise ValueError("Checkpoint and fitted plant statistics disagree")
        model.load_state_dict(state, strict=True)
    a.output.mkdir(parents=True, exist_ok=False)
    if a.task == "train":
        run.update(fit(model, data, orders, info, device, a.seed, a.sfph == "all", a.output))
    run["scores"] = score(model, data["score"], info, device, a.sfph != "off", a.output)
    (a.output / "run.json").write_text(
        json.dumps(run, indent=2, allow_nan=False), encoding="utf-8"
    )
    print(run["scores"])


if __name__ == "__main__":
    main()
