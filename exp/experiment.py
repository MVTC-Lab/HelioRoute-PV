"""Train once or evaluate an existing model with the common data and score protocol."""
import hashlib
import json

import torch

from data.data_loader import prepare
from exp.protocol import EXTERNAL, PLAN
from exp.trainer import fit
from models import HelioRoutePV
from models.baselines import Baseline
from utils.metrics import score
from utils.runtime import reset


def build_model(name, horizon, sites):
    if name in EXTERNAL:
        return Baseline(name, horizon)
    return HelioRoutePV(
        horizon,
        [s["zero"] for s in sites],
        [s["phase"]["strength"] for s in sites],
        name,
    )


def state_hash(model):
    digest = hashlib.sha256()
    for key, tensor in sorted(model.state_dict().items()):
        digest.update(key.encode())
        digest.update(tensor.detach().contiguous().cpu().numpy().tobytes())
    return digest.hexdigest()


def restore(model, path, run, device):
    # Plain state dicts from the study also load without a public runner sidecar.
    meta = path.with_name("run.json")
    if meta.exists():
        record = json.loads(meta.read_text(encoding="utf-8"))
        for key in ("seed", "period", "horizon", "model"):
            if key in record and record[key] != run[key]:
                raise ValueError(f"Checkpoint metadata mismatch for {key}")
        if "sfph" in record and (record["sfph"] == "all") != (run["sfph"] == "all"):
            raise ValueError("Checkpoint was fitted with a different SFPH policy")
        if record.get("checkpoint_sha256") and record["checkpoint_sha256"] != run["checkpoint_sha256"]:
            raise ValueError("Checkpoint checksum mismatch")
    state = torch.load(path, map_location=device, weights_only=True)
    if run["model"] not in EXTERNAL:
        for key in ("zero_levels", "spaca_strengths"):
            if not torch.allclose(state[key], getattr(model, key), rtol=1e-6, atol=1e-6):
                raise ValueError("Checkpoint and fitted plant statistics disagree")
    model.load_state_dict(state, strict=True)


def run_experiment(a):
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    data, orders, info = prepare(a.data, a.period, a.horizon, a.seed, a.task == "check")
    print(info["windows"])
    if a.task == "check":
        print("Window counts, cutoffs, fitting controls and eight sampling orders verified.")
        return
    device = torch.device(a.device or ("cuda:0" if torch.cuda.is_available() else "cpu"))
    reset(a.seed)
    model = build_model(a.model, a.horizon, info["sites"]).to(device)
    run = dict(
        task=a.task, period=a.period, model=a.model, horizon=a.horizon,
        seed=a.seed, sfph=a.sfph, torch=str(torch.__version__),
        parameters=sum(p.numel() for p in model.parameters()),
        windows=info["windows"], epoch_order=info["order"],
    )
    if a.task == "evaluate":
        run["checkpoint_sha256"] = hashlib.sha256(a.checkpoint.read_bytes()).hexdigest()
        restore(model, a.checkpoint, run, device)
    a.output.mkdir(parents=True, exist_ok=False)
    if a.task == "train":
        run["initial_sha256"] = state_hash(model)
        run.update(fit(model, data, orders, info, device, a.seed, a.sfph == "all", a.output))
        run["updates"] = sum(row["updates"] for row in run["history"])
        if run["updates"] != PLAN["updates"]:
            raise RuntimeError("Unexpected update budget")
        run["checkpoint_sha256"] = hashlib.sha256((a.output / "selected.pth").read_bytes()).hexdigest()
    run["scores"] = score(model, data["score"], info, device, a.sfph != "off", a.output)
    (a.output / "run.json").write_text(json.dumps(run, indent=2, allow_nan=False), encoding="utf-8")
    print(run["scores"])
