"""E-OBS weather features for EO-WM-style conditioning (numpy, runs offline in scripts/build_stats.py).

Per cube, from the dense daily 80x80 mesoscale grid (rr, pp, tg, tn, tx):
  clim   (30, 5): per-tile monthly climatological mean at each satellite date (globally standardised)
  anom   (30, 5): anomaly a - clim, standardised by the per-tile monthly std, averaged over the
                  5 days ending at each satellite date and over space
  stress (30, 3): heat = cumsum ReLU(+z_tg), water = cumsum ReLU(-z_rr), compound = heat*water,
                  accumulated per pixel on the daily timeline, sampled at satellite dates,
                  spatially averaged, log1p-compressed
Tubelet aggregation (2 frames -> 1 token slot) happens in the model.
"""
from __future__ import annotations

import warnings

import numpy as np

from .cubes import N_DAYS, N_FRAMES, daily_dates, frame_day, parse_name

VARS = ["rr", "pp", "tg", "tn", "tx"]  # EN21 mesodynamic channel order
I_RR, I_TG = 0, 2
# EN21 stores (x + shift) / scale; invert to physical units (mm, hPa, degC).
_SHIFT = np.array([0.0, -900.0, 50.0, 50.0, 50.0], dtype=np.float32)
_SCALE = np.array([50.0, 200.0, 100.0, 100.0, 100.0], dtype=np.float32)

PP_MISSING_BELOW = 800.0  # EN21 encodes missing sea-level pressure as 0 hPa (raw -4.5)
MIN_COUNT = 30          # days needed for a tile-month entry; else fall back to the global month
STD_FLOOR_FRAC = 0.1    # per-tile std floored at this fraction of the global monthly std


def to_physical(meso: np.ndarray) -> np.ndarray:
    """(80, 80, 5, 150) normalised float16 -> (150, 5, 80, 80) float32 physical units."""
    x = meso.astype(np.float32).transpose(3, 2, 0, 1)
    x = x * _SCALE[None, :, None, None] - _SHIFT[None, :, None, None]
    pp = x[:, 1]
    pp[pp < PP_MISSING_BELOW] = np.nan  # missing -> NaN: excluded from climatology, zero anomaly
    return x


def day_months(path: str, start=None) -> np.ndarray:
    return np.array([d.month - 1 for d in daily_dates(path, start)], dtype=np.int64)


class ClimAccumulator:
    """Streaming sums for per-(tile, month, var) mean/std of the spatially averaged daily series."""

    def __init__(self):
        self.tiles: dict[str, np.ndarray] = {}  # tile -> (3, 12, 5): count, sum, sumsq

    def add(self, path: str, phys: np.ndarray):
        series = np.nanmean(phys, axis=(2, 3))  # (150, 5)
        acc = self.tiles.setdefault(parse_name(path)["tile"], np.zeros((3, 12, 5)))
        for m, row in zip(day_months(path), series):
            ok = np.isfinite(row)
            acc[0, m] += ok
            acc[1, m] += np.where(ok, row, 0)
            acc[2, m] += np.where(ok, row ** 2, 0)

    def merge(self, other: "ClimAccumulator"):
        for t, a in other.tiles.items():
            self.tiles[t] = self.tiles.get(t, 0) + a

    def finalize(self) -> dict:
        tiles = sorted(self.tiles)
        acc = np.stack([self.tiles[t] for t in tiles])  # (T, 3, 12, 5)
        g = acc.sum(0)
        g_mean = g[1] / np.maximum(g[0], 1)
        g_std = np.sqrt(np.maximum(g[2] / np.maximum(g[0], 1) - g_mean ** 2, 1e-6))
        n = acc[:, 0]
        mean = acc[:, 1] / np.maximum(n, 1)
        std = np.sqrt(np.maximum(acc[:, 2] / np.maximum(n, 1) - mean ** 2, 0))
        few = n < MIN_COUNT
        mean = np.where(few, g_mean[None], mean)
        std = np.where(few, g_std[None], std)
        std = np.maximum(std, STD_FLOOR_FRAC * g_std[None])
        # global per-var stats for putting climatology values on a unit scale
        v_mean = g[1].sum(0) / g[0].sum(0)
        v_std = np.sqrt(g[2].sum(0) / g[0].sum(0) - v_mean ** 2)
        return {"tiles": np.array(tiles), "mean": mean.astype(np.float32), "std": std.astype(np.float32),
                "g_mean": g_mean.astype(np.float32), "g_std": g_std.astype(np.float32),
                "var_mean": v_mean.astype(np.float32), "var_std": v_std.astype(np.float32),
                "count": n.astype(np.int32)}


def lookup_clim(clim: dict, tile: str) -> tuple[np.ndarray, np.ndarray]:
    """(12, 5) mean and std for a tile; global monthly climatology for unseen tiles."""
    idx = np.searchsorted(clim["tiles"], tile)
    if idx < len(clim["tiles"]) and clim["tiles"][idx] == tile:
        return clim["mean"][idx], clim["std"][idx]
    return clim["g_mean"], clim["g_std"]


def cube_features(path: str, phys: np.ndarray, clim: dict, start=None) -> dict[str, np.ndarray]:
    """start: first day of the 150-day window when it differs from the cube name (seasonal cubes)."""
    months = day_months(path, start)
    mean, std = lookup_clim(clim, parse_name(path)["tile"])
    c_day = mean[months]                                     # (150, 5)
    z = (phys - c_day[:, :, None, None]) / std[months][:, :, None, None]  # (150, 5, 80, 80)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN days
        z_sp = np.nan_to_num(np.nanmean(z, axis=(2, 3)))       # (150, 5); missing -> 0 anomaly
    z = np.nan_to_num(z)

    heat = np.cumsum(np.maximum(z[:, I_TG], 0), axis=0)      # (150, 80, 80)
    water = np.cumsum(np.maximum(-z[:, I_RR], 0), axis=0)
    compound = heat * water

    fd = np.array([frame_day(i) for i in range(N_FRAMES)])
    stress = np.stack([heat[fd], water[fd], compound[fd]], 1).mean((2, 3))  # (30, 3)
    stress = np.log1p(stress)

    anom = np.stack([z_sp[max(d - 4, 0):d + 1].mean(0) for d in fd])        # (30, 5)
    clim_f = (c_day[fd] - clim["var_mean"]) / clim["var_std"]               # (30, 5)
    assert phys.shape[0] == N_DAYS
    return {"clim": clim_f.astype(np.float32), "anom": anom.astype(np.float32),
            "stress": stress.astype(np.float32)}
