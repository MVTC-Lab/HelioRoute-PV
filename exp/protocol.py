"""Shared command-line restrictions. No dependency on torch or a local dataset."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PLAN = json.loads((ROOT / "configs" / "protocol.json").read_text(encoding="utf-8"))
EXTERNAL = ("DLinear", "PatchTST", "iTransformer")
MAIN = EXTERNAL + ("Crossformer", "D1")
CONTROLS = ("no_SGCD", "no_AR_SPACA", "Swap34")
MODELS = MAIN + ("D0",) + CONTROLS


def policy(period, horizon, seed, model, sfph=None):
    if model not in MODELS or period not in ("A", "B"):
        raise ValueError("Unsupported model or period")
    if horizon not in PLAN["horizons"] or seed not in PLAN["seeds"]:
        raise ValueError("Unsupported horizon or seed")
    if sfph is None:
        sfph = "off" if model in EXTERNAL + ("Crossformer",) else "all"
    if sfph not in ("off", "post", "all"):
        raise ValueError("Unknown SFPH policy")
    if period == "B" and (horizon != 16 or model not in ("D0", "D1") or sfph != "all"):
        raise ValueError("Period B covers only four-hour D0 and D1 with SFPH throughout")
    if model in EXTERNAL and sfph != "off":
        raise ValueError("DLinear, PatchTST and iTransformer require --sfph off")
    if model in CONTROLS and (horizon != 16 or sfph != "all"):
        raise ValueError("The specified control requires H16 with SFPH throughout")
    if horizon != 16 and model in ("D0", "Crossformer") and sfph == "all":
        raise ValueError("No such fit in the 12 h or 24 h study")
    return sfph
