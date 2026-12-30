"""Seven-channel benchmark models. Only power (index 6) contributes to loss."""
import json
from pathlib import Path
from types import SimpleNamespace

from torch import nn

from . import DLinear, PatchTST, iTransformer

_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "baselines.json"
CONFIGS = json.loads(_CONFIG.read_text(encoding="utf-8"))
MODELS = {"DLinear": DLinear.Model, "PatchTST": PatchTST.Model, "iTransformer": iTransformer.Model}


class Baseline(nn.Module):
    """Preserve the net.* checkpoint keys of the original experiment adapter."""

    def __init__(self, name, horizon):
        super().__init__()
        if name not in MODELS or horizon not in (16, 48, 96):
            raise ValueError("Unknown model or horizon")
        self.arm, self.horizon = name, horizon
        self.config = dict(CONFIGS[name], pred_len=horizon)
        # The archived runner passed the config as the ONLY argument. PatchTST
        # therefore uses its actual constructor defaults patch_len=16, stride=8.
        self.net = MODELS[name](SimpleNamespace(**self.config))
        if name == "PatchTST":
            patch = self.net.patch_embedding
            if (patch.patch_len, patch.stride) != (16, 8):
                raise RuntimeError("Unexpected PatchTST constructor")

    def forward(self, x, future=None, past=None, ids=None, *, project=False):
        if project:
            raise ValueError("External baselines use raw outputs throughout")
        if x.ndim != 3 or tuple(x.shape[1:]) != (96, 7):
            raise ValueError("Expected history [B,96,7]")
        y = self.net(x, None, None, None)
        if y.shape != (len(x), self.horizon, 7):
            raise RuntimeError(f"Unexpected baseline output shape {tuple(y.shape)}")
        return y[..., 6]
