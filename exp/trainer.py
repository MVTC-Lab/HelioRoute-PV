"""Common Adam schedule and earliest minimum daylight selection loss."""
import json
import torch
from data.data_loader import PLAN, array_hash
from utils.metrics import score
from utils.runtime import reset, batches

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
