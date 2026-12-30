"""Build a common-clock retrospective development dataset from bounded source prefixes."""

from pathlib import Path
import csv
import json
import hashlib
import itertools
from datetime import datetime

import numpy as np
from torch.utils.data import Dataset

from solar_geometry import solar_geometry_features

HERE = Path(__file__).resolve().parent

PLAN = json.loads((HERE / "configs" / "protocol.json").read_text(encoding="utf-8"))
EXPECTED = json.loads((HERE / "configs" / "expected.json").read_text(encoding="utf-8"))
TICK = 900_000_000_000
COLUMNS = [
    "lmd_totalirrad",
    "lmd_diffuseirrad",
    "lmd_temperature",
    "lmd_pressure",
    "lmd_winddirection",
    "lmd_windspeed",
    "power",
]
STATIONS = PLAN["site_ids"]
assert STATIONS == [
    "station00",
    "station01",
    "station02",
    "station04",
    "station06",
    "station07",
    "station08",
    "station09",
]
assert not PLAN["allow_archived_nwp"] and PLAN["target_index"] == 6


def fit_ar_spaca_strength(values, times, valid, fit_end):
    """Original PVOD 24-h persistence rule, restricted to fit-period rows."""
    x = np.asarray(values, dtype=np.float64)
    t = np.asarray(times, dtype="datetime64[ns]")
    v = np.asarray(valid, dtype=bool)
    if x.ndim != 2 or len(x) != len(t) or len(v) != len(t) or np.isnat(t).any():
        raise ValueError("invalid inputs for AR-SPACA")
    ns = t.astype("int64")
    if not np.all(np.diff(ns) > 0):
        raise ValueError("timestamps must increase")
    fit = ns < np.datetime64(fit_end, "ns").astype("int64")
    current = np.flatnonzero(fit)
    expected = ns[current] - 24 * 60 * 60 * 1_000_000_000
    previous = np.searchsorted(ns, expected)
    inside = previous < len(ns)
    current = current[inside]
    previous = previous[inside]
    expected = expected[inside]
    exact = ns[previous] == expected
    current = current[exact]
    previous = previous[exact]
    power = x[:, 6]
    ghi = x[:, 0]
    ok = (
        v[current]
        & v[previous]
        & fit[previous]
        & np.isfinite(power[current])
        & np.isfinite(power[previous])
    )
    ok &= (
        np.isfinite(ghi[current])
        & np.isfinite(ghi[previous])
        & (ghi[current] > 20.0)
        & (ghi[previous] > 20.0)
    )
    current = current[ok]
    previous = previous[ok]
    if len(current) < 2:
        raise ValueError("insufficient 24-hour daylight pairs")
    x1 = power[current] - power[current].mean()
    x2 = power[previous] - power[previous].mean()
    denominator = np.sqrt(np.sum(x1 * x1) * np.sum(x2 * x2))
    corr = float(np.sum(x1 * x2) / denominator) if denominator > 0 else float("nan")
    if not np.isfinite(corr):
        raise ValueError("nonfinite persistence correlation")
    return {
        "daily_persistence_correlation": corr,
        "strength": float(np.clip((0.70 - corr) / 0.10, 0.0, 1.0)),
        "daylight_pair_count": len(current),
        "fit_end_exclusive": str(np.datetime64(fit_end, "ns")),
    }


def array_hash(x):
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


def raw(site, stop, root):
    """Parse numeric fields only from authorized rows. A known clock outlier is quarantined."""
    assert site in STATIONS
    src = Path(root) / (site + ".csv")
    limit = PLAN["sites"][site]["prefix_limit"]
    times, values, rejects = [], [], []
    with src.open(newline="", encoding="utf-8-sig") as stream:
        rd = csv.reader(stream)
        header = next(rd)
        assert len(set(header)) == len(header)
        indices = [header.index(k) for k in COLUMNS]
        date_idx = header.index("date")
        extra = [k for k in header if not k.startswith("nwp_") and k not in COLUMNS + ["date"]]
        assert not extra, extra
        for index, row in enumerate(itertools.islice(rd, limit)):
            raw_stamp = row[date_idx].strip()
            if "/" in raw_stamp:
                fmt = "%Y/%m/%d %H:%M:%S" if raw_stamp.count(":") == 2 else "%Y/%m/%d %H:%M"
                utc = datetime.strptime(raw_stamp, fmt)
            else:
                utc = datetime.fromisoformat(raw_stamp)
            assert utc.tzinfo is None
            t = np.datetime64(utc, "ns").astype("int64") + 32 * TICK
            assert t % TICK == 0
            # Previously documented source anomaly. No replacement from a future neighbor.
            if site == "station00" and index == 13093:
                assert t == np.datetime64("2019-01-01T09:15", "ns").astype("int64")
                assert times and t - times[-1] == 97 * TICK
                rejects.append(
                    dict(index=index, reason="preidentified isolated forward clock jump")
                )
                continue
            if t >= stop:
                break
            if times and t <= times[-1]:
                raise ValueError((site, index, "unexpected non-increasing source time"))
            times.append(int(t))
            v = [
                float(row[i]) if row[i].strip() not in ("", "NA", "NULL", "null") else np.nan
                for i in indices
            ]
            values.append(v)
    t = np.asarray(times, dtype=np.int64)
    source = np.asarray(values, dtype=np.float64)
    assert len(t) > 2304 and t[-1] < stop and t[0] < t[-1]
    result = dict(
        source_rows=len(t),
        time_hash=array_hash(t),
        local_hash=array_hash(source),
        quarantine=rejects,
        finite_power=int(np.isfinite(source[:, 6]).sum()),
        original_header=header,
        authorized_prefix_limit=limit,
        operational_receipt="unverified",
    )
    return t, source, result


def local_matrix(source):
    values = source[:, :7].copy()
    direction = np.deg2rad(values[:, 4])
    speed = values[:, 5].copy()
    values[:, 4] = -speed * np.sin(direction)
    values[:, 5] = -speed * np.cos(direction)
    return values


def starts(valid, grid, first, end, fit, horizon):
    """Issue mask depends on calendar and history only, through t-1 inclusive."""
    i = np.flatnonzero((grid >= first + 96 * TICK) & (grid + horizon * TICK < end))
    if not fit:
        i = i[grid[i] % (8 * TICK) == 0]
    invalid = np.r_[0, np.cumsum(~valid)]
    issue = i[invalid[i] == invalid[i - 96]]
    return i, issue


def prepare_site(split, name, check, root, horizon):
    ends = PLAN["periods_exclusive_end"][split]
    a, b, c = [
        int(np.datetime64(ends[k], "ns").astype("int64"))
        for k in ("fit_end", "selection_end", "scoring_end")
    ]
    assert a < b < c <= np.datetime64("2019-02-26", "ns").astype("int64")
    timestamps, source, info = raw(name, c, root)
    grid = np.arange(timestamps[0], c, TICK, dtype=np.int64)
    row = (timestamps - grid[0]) // TICK
    assert np.array_equal(grid[row], timestamps)
    full = np.full((len(grid), 7), np.nan, dtype=np.float64)
    full[row] = local_matrix(source)
    assert np.array_equal(full[row, 6], source[:, 6], equal_nan=True)
    valid = np.isfinite(full).all(axis=1)
    fit = (grid < a) & valid
    mu = full[fit].mean(0)
    sigma = full[fit].std(0, ddof=0)
    sigma[sigma == 0] = 1
    values = ((full - mu) / sigma).astype("float32")
    dates = grid.astype("datetime64[ns]")
    prior = fit_ar_spaca_strength(full, dates, valid, ends["fit_end"])
    solar = solar_geometry_features(dates, *PLAN["sites"][name]["coordinates"])
    assert solar.shape == (len(grid), 5) and np.isfinite(solar).all()
    if check:
        # Any appended weather forecasts, including nonfinite data, are irrelevant.
        contaminated = np.column_stack([source, np.full_like(source, np.nan)])
        np.testing.assert_array_equal(local_matrix(contaminated), full[row])
        np.testing.assert_array_equal(
            local_matrix(np.column_stack([source, np.ones_like(source)])), full[row]
        )
        changed = full.copy()
        changed[grid >= a] = np.nan
        fit2 = np.isfinite(changed).all(axis=1) & (grid < a)
        np.testing.assert_array_equal(changed[fit2].mean(0), mu)
        sd2 = changed[fit2].std(0)
        sd2[sd2 == 0] = 1
        np.testing.assert_array_equal(sd2, sigma)
        assert fit_ar_spaca_strength(changed, dates, fit2, ends["fit_end"]) == prior
    record = dict(
        site=name,
        **info,
        first=str(dates[0]),
        last_record=str(dates[row[-1]]),
        grid_missing=len(grid) - len(row),
        fit_n=int(fit.sum()),
        last_fit=str(dates[fit][-1]),
        mean=mu.tolist(),
        std=sigma.tolist(),
        zero=float(-mu[-1] / sigma[-1]),
        phase=prior,
        capacity_kw=PLAN["sites"][name]["capacity_kw"],
        raw_negative=int((full[:, 6] < 0).sum()),
        raw_positive_night=int(((solar[:, 0] <= 0) & (full[:, 6] > 0)).sum()),
        roles={},
    )
    origins = {}
    for role, first, last in [("fit", grid[0], a), ("select", a, b), ("score", b, c)]:
        calendar, ix = starts(valid, grid, first, last, role == "fit", horizon)
        assert len(ix) > 0 and ix[0] >= 96
        indices = ix[:, None] + np.arange(1, horizon + 1)
        targets = np.isfinite(full[indices, 6])
        assert grid[ix[0] - 96] >= first and grid[indices[-1, -1]] < last
        assert np.isfinite(values[ix[:, None] + np.arange(-96, 0)]).all()
        if check:
            # Validate all issue decisions using only a 96-row history ending before each origin.
            direct = calendar[valid[calendar[:, None] + np.arange(-96, 0)].all(1)]
            np.testing.assert_array_equal(ix, direct)
            for pos in np.unique([0, len(ix) // 2, len(ix) - 1]):
                j = ix[pos]
                probe = full.copy()
                probe[j:, 0:6] = np.nan
                probe[j:, 6] = probe[j:, 6][::-1]
                only_past = starts(
                    np.isfinite(probe).all(1), grid, first, last, role == "fit", horizon
                )[1]
                np.testing.assert_array_equal(only_past[only_past <= j], ix[: pos + 1])
                np.testing.assert_array_equal(probe[j - 96 : j], full[j - 96 : j])
        kept = ix[targets.all(1)] if role == "fit" else ix
        origins[role] = kept
        record["roles"][role] = dict(
            nominal=len(calendar),
            history_eligible=len(ix),
            used=len(kept),
            first_issue=str(dates[ix[0]]),
            latest_target=str(dates[ix[-1] + horizon]),
            retained_power=int(targets.sum()),
            missing_per_lead=(~targets).sum(0).tolist(),
            origin_sha=array_hash(grid[kept]),
            score_mask_sha=array_hash(targets),
            day_n=int(((solar[indices, 0] > np.sin(np.deg2rad(10))) & targets).sum()),
        )
    assert len(origins["fit"]) >= 2304
    return dict(values=values, solar=solar, grid=grid, origins=origins, record=record)


class Windows(Dataset):
    def __init__(self, sites, role, horizon):
        self.horizon = horizon
        self.sites = sites
        self.role = role
        counts = [len(s["origins"][role]) for s in sites]
        self.offsets = np.r_[0, np.cumsum(counts)]
        self.sid = np.repeat(np.arange(8), counts)
        self.origin = np.concatenate([s["origins"][role] for s in sites])
        self.time = np.concatenate([s["grid"][s["origins"][role]] for s in sites])

    def __len__(self):
        return len(self.origin)

    def __getitem__(self, index):
        i = int(self.sid[index])
        t = self.origin[index]
        site = self.sites[i]
        return (
            site["values"][t - 96 : t],
            site["solar"][t + 1 : t + 1 + self.horizon],
            site["solar"][t - 96 : t],
            i,
            site["values"][t + 1 : t + 1 + self.horizon, 6],
        )


def prepare(root, split, horizon, seed, check=False):
    if seed not in PLAN["seeds"] or f"{split}_{horizon}" not in EXPECTED:
        raise ValueError("Unsupported split, horizon or seed")
    sites = [prepare_site(split, name, check, root, horizon) for name in STATIONS]
    data = {k: Windows(sites, k, horizon) for k in ["fit", "select", "score"]}
    assert data["fit"].time.max() + horizon * TICK < data["select"].time.min() - 96 * TICK
    assert data["select"].time.max() + horizon * TICK < data["score"].time.min() - 96 * TICK
    orders = []
    for epoch in range(8):
        gen = np.random.default_rng(np.random.SeedSequence([seed, ord(split), epoch, 101]))
        ids = np.concatenate(
            [
                gen.choice(len(site["origins"]["fit"]), 2304, replace=False)
                + data["fit"].offsets[i]
                for i, site in enumerate(sites)
            ]
        )
        gen.shuffle(ids)
        np.testing.assert_array_equal(np.bincount(data["fit"].sid[ids]), np.full(8, 2304))
        assert len(np.unique(ids)) == len(ids) == 18432
        orders.append(ids)
    report = dict(
        split=split,
        sites=[s["record"] for s in sites],
        order=[array_hash(o) for o in orders],
        windows={k: len(v) for k, v in data.items()},
        time_scale="UTC+8 record times only",
        first_score=str(np.datetime64(int(data["score"].time.min()), "ns")),
        latest_selection_target=str(
            np.datetime64(int(data["select"].time.max() + horizon * TICK), "ns")
        ),
    )
    reference = EXPECTED[f"{split}_{horizon}"]
    for row in report["sites"]:
        actual = {k: v["used"] for k, v in row["roles"].items()}
        if actual != reference["plants"][row["site"]]:
            raise ValueError("Input window counts differ at " + row["site"])
    if (
        report["windows"] != reference["windows"]
        or report["order"] != reference["order"][str(seed)]
    ):
        raise ValueError("Window counts or sampler order differ from the study")
    return data, orders, report
