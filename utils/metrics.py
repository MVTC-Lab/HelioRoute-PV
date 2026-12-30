"""Mean capacity losses by issue day, then plant. Daylight requires elevation above 10 degrees."""
import torch
import numpy as np
import pandas as pd
from data.data_loader import STATIONS
from utils.runtime import batches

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
