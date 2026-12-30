"""Seven-channel HelioRoute-PV and paired controls. All outputs are standardized."""

import math

import torch
from torch import nn

from .backbone import DSW, WIDTH, Encoder, Decoder

ARMS = ("D1", "D0", "Crossformer", "no_SGCD", "no_AR_SPACA", "Swap34")


def block_mean(x, k):
    groups = x.reshape(*x.shape[:-1], -1, k)
    return groups.mean(dim=-1, keepdim=True).expand_as(groups).reshape_as(x)


def components(heads, swap=False):
    """MSOD assigns four complementary subspaces before the solar rule."""
    a, b, c, d = heads
    fine = a - block_mean(a, 4)
    hour = block_mean(b, 4) - block_mean(b, 8)
    if swap:
        return fine, hour, block_mean(c, 16), block_mean(d, 8) - block_mean(d, 16)
    return fine, hour, block_mean(c, 8) - block_mean(c, 16), block_mean(d, 16)


class SolarQueries(nn.Module):
    def __init__(self):
        super().__init__()
        self.condition_net = nn.Sequential(
            nn.LayerNorm(20), nn.Linear(20, 64), nn.GELU(), nn.Linear(64, WIDTH)
        )
        nn.init.normal_(self.condition_net[-1].weight, std=1e-3)
        nn.init.zeros_(self.condition_net[-1].bias)

    def forward(self, solar):
        return self.condition_net(solar.reshape(len(solar), -1, 20)).unsqueeze(1)


def phase_penalty(future, past, strength):
    """AR-SPACA at decoder layer two. Only the power channel receives a penalty."""
    batch = len(past)
    queries = future.reshape(batch, -1, 4, 5).mean(dim=2)
    keys = past.reshape(batch, 24, 4, 5).mean(dim=2)
    distance = (queries[:, :, None] - keys[:, None]).square().mean(dim=-1)
    bias = -strength[:, None, None] * distance
    mask = bias.new_zeros(1, 7, 1, 1)
    mask[:, 6] = 1
    return (bias[:, None] * mask).reshape(batch * 7, 1, queries.size(1), 24)


class Backbone(nn.Module):
    def __init__(self, horizon, arm):
        super().__init__()
        self.arm = arm
        self.enc_value_embedding = DSW()
        self.enc_pos_embedding = nn.Parameter(torch.randn(1, 7, 24, WIDTH))
        self.pre_norm = nn.LayerNorm(WIDTH)
        self.encoder = Encoder()
        self.dec_pos_embedding = nn.Parameter(torch.randn(1, 7, horizon // 4, WIDTH))
        self.decoder = Decoder(horizon // 4)
        self.solar_geometry_conditioner = SolarQueries()
        if arm in ("Crossformer", "no_SGCD"):
            self.solar_geometry_conditioner = None

    def forward(self, x, future, past, strengths):
        enc = self.pre_norm(self.enc_value_embedding(x) + self.enc_pos_embedding)
        memories = self.encoder(enc)
        q = self.dec_pos_embedding.expand(len(x), -1, -1, -1)
        if self.solar_geometry_conditioner is not None:
            q = q + self.solar_geometry_conditioner(future)
        bias = None
        if self.arm not in ("Crossformer", "no_AR_SPACA"):
            bias = phase_penalty(future, past, strengths)
        heads = self.decoder(q, memories, bias)
        if self.arm in ("Crossformer", "D0"):
            return tuple(heads)
        return components(heads, swap=self.arm == "Swap34")


class HelioRoutePV(nn.Module):
    def __init__(self, horizon, zero_levels, strengths, arm="D1"):
        super().__init__()
        if arm not in ARMS or horizon not in (16, 48, 96):
            raise ValueError("Unknown model or forecast horizon")
        self.horizon = horizon
        self.arm = arm
        self.register_buffer("zero_levels", torch.as_tensor(zero_levels, dtype=torch.float32))
        self.register_buffer("spaca_strengths", torch.as_tensor(strengths, dtype=torch.float32))
        if self.zero_levels.shape != (8,) or self.spaca_strengths.shape != (8,):
            raise ValueError("Eight plant-specific statistics required")
        self.backbone = Backbone(horizon, arm)

    def project(self, raw, future, ids):
        """SFPH is applied once to the complete reconstructed forecast."""
        zero = self.zero_levels.index_select(0, ids)[:, None]
        w = (future[..., 0] / math.sin(math.radians(10))).clamp(0, 1)
        return zero + w * (torch.maximum(raw, zero) - zero)

    def forward(self, x, future, past, ids, *, project=None, return_parts=False):
        if (
            x.shape[1:] != (96, 7)
            or future.shape != (len(x), self.horizon, 5)
            or past.shape != (len(x), 96, 5)
            or ids.shape != (len(x),)
        ):
            raise ValueError("Expected history [B,96,7], solar [B,H,5] and [B,96,5], ids [B]")
        if project is None:
            project = self.arm != "Crossformer"
        parts = self.backbone(x, future, past, self.spaca_strengths.index_select(0, ids))
        a, b, c, d = parts
        raw = ((a + b) + c) + d
        out = self.project(raw, future, ids) if project else raw
        return (out, raw, parts) if return_parts else out
