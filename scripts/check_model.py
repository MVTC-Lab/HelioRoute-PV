"""Offline checks using synthetic tensors and published training-window counts."""

import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from models import HelioRoutePV
from models.helioroute import components
from data.data_loader import EXPECTED, STATIONS, array_hash, starts, TICK
from utils.solar_geometry import solar_geometry_features


@torch.no_grad()
def check():
    torch.set_num_threads(2)
    torch.manual_seed(371639)
    ids = torch.tensor([1, 6])
    x = torch.randn(2, 96, 7)
    times = np.datetime64("2019-01-23T05:00") + np.arange(193) * np.timedelta64(15, "m")
    geometry = torch.tensor(solar_geometry_features(times, 38, 115)).expand(2, -1, -1)
    for h, count in [(16, 11292024), (48, 11388280), (96, 11532664)]:
        u = torch.randn(2, h, dtype=torch.float64)
        parts = components([u] * 4)
        torch.testing.assert_close(sum(parts), u)
        for i in range(4):
            for j in range(i):
                assert (parts[i] * parts[j]).sum(-1).abs().max() < 1e-12
        model = HelioRoutePV(h, [-0.6] * 8, [0.5] * 8).eval()
        assert sum(p.numel() for p in model.parameters()) == count
        future = geometry[:, 97 : 97 + h]
        y, raw, p = model(x, future, geometry[:, :96], ids, return_parts=True)
        assert y.shape == (2, h) and torch.isfinite(y).all()
        torch.testing.assert_close(sum(p), raw)
        torch.testing.assert_close(y, model.project(raw, future, ids))
        zero = model.zero_levels[ids, None]
        assert (y >= zero).all() and ((y - zero)[future[..., 0] <= 0] == 0).all()
        grid = np.arange(260, dtype=np.int64) * TICK
        ok = np.ones(len(grid), dtype=bool)
        ok[112] = False
        _, issues = starts(ok, grid, 0, len(grid) * TICK, False, h)
        assert 112 in issues and 120 not in issues
        assert (issues % 8 == 0).all() and (issues + h < len(grid)).all()
        print("Horizon", h, "parameters", count, "passed")
    n = 0
    for key, ref in EXPECTED.items():
        sizes = [ref["plants"][k]["fit"] for k in STATIONS]
        for seed, orders in ref["order"].items():
            for ep, digest in enumerate(orders):
                gen = np.random.default_rng(
                    np.random.SeedSequence([int(seed), ord(key[0]), ep, 101])
                )
                windows = np.concatenate(
                    [
                        gen.choice(size, 2304, replace=False) + offset
                        for size, offset in zip(sizes, np.r_[0, np.cumsum(sizes)])
                    ]
                )
                gen.shuffle(windows)
                assert array_hash(windows) == digest, (key, seed, ep)
                n += 1
    print(n, "epoch orders verified")


if __name__ == "__main__":
    check()
