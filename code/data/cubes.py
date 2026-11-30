"""EarthNet2021 cube bookkeeping: file listing, name parsing, dates, location, train/val split."""
from __future__ import annotations

import datetime as dt
import hashlib
import importlib.util
from functools import lru_cache
from pathlib import Path

import numpy as np

EN21_ROOT = "/nfs-stor/diaa.abuhani/eojepa/data/earthnet2021"
COORDS_FILE = "/home/diaa.abuhani/geojepa/_diag/en/earthnet-0.3.11/earthnet/coords_dict.py"

N_FRAMES, N_CTX, N_DAYS = 30, 10, 150
TILE_PX = 5490  # 20 m pixels per 109.8 km MGRS tile


def frame_day(i: int) -> int:
    """Day index (0..149) of satellite frame i. Same convention as the toolkit's EN21x->EN21 conversion."""
    return 5 * i + 4


def list_cubes(split: str = "train", root: str = EN21_ROOT) -> list[str]:
    """Train: <split>/<tile>/<cube>.npz. Test splits: context files <split>/context/<tile>/context_<cube>.npz."""
    d = Path(root, split)
    if (d / "context").is_dir():
        d = d / "context"
    return sorted(str(p) for p in d.glob("*/*.npz"))


def target_path(context_path: str) -> str:
    p = Path(context_path)
    return str(p.parents[2] / "target" / p.parent.name / p.name.replace("context_", "target_", 1))


def cube_name(path: str) -> str:
    """Cube name without the context_/target_ prefix (the EarthNet toolkit's matching key)."""
    n = Path(path).name
    return n.split("_", 1)[1] if n.startswith(("context_", "target_")) else n


def is_val(path: str, frac: float = 0.02) -> bool:
    """Deterministic 2% hold-out keyed on the cube name (stable as the download grows)."""
    h = int(hashlib.md5(Path(path).name.encode()).hexdigest()[:8], 16)
    return h < frac * 0xFFFFFFFF


def train_val_split(root: str = EN21_ROOT, frac: float = 0.02):
    cubes = list_cubes("train", root)
    val = [c for c in cubes if is_val(c, frac)]
    tr = [c for c in cubes if not is_val(c, frac)]
    return tr, val


def parse_name(path: str) -> dict:
    """<tile>_<start>_<end>_<hrxmin>_<hrxmax>_<hrymin>_<hrymax>_<meso...>.npz"""
    parts = Path(cube_name(path)).stem.split("_")
    tile = parts[0]
    start = dt.date.fromisoformat(parts[1])
    hrx = (int(parts[3]) + int(parts[4])) / 2  # row from tile top
    hry = (int(parts[5]) + int(parts[6])) / 2  # column from tile left
    return {"tile": tile, "start": start, "hr_row": hrx, "hr_col": hry}


@lru_cache(maxsize=1)
def _coords() -> dict:
    spec = importlib.util.spec_from_file_location("coords_dict", COORDS_FILE)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.COORDS


def cube_latlon(path: str) -> tuple[float, float]:
    """Approximate cube-centre lat/lon by linear interpolation in the tile's lon/lat bbox (~0.02 deg)."""
    m = parse_name(path)
    c = _coords().get(m["tile"])
    if c is None:
        return float("nan"), float("nan")
    lat = c["MaxLat"] - m["hr_row"] / TILE_PX * (c["MaxLat"] - c["MinLat"])
    lon = c["MinLon"] + m["hr_col"] / TILE_PX * (c["MaxLon"] - c["MinLon"])
    return lat, lon


def daily_dates(path: str, start: dt.date | None = None) -> list[dt.date]:
    """The 150 days of a cube; start overrides the name's start date (windows inside longer cubes)."""
    start = start or parse_name(path)["start"]
    return [start + dt.timedelta(days=d) for d in range(N_DAYS)]


def frame_doy(path: str, start: dt.date | None = None) -> np.ndarray:
    """Day-of-year of each of the 30 satellite frames."""
    days = daily_dates(path, start)
    return np.array([days[frame_day(i)].timetuple().tm_yday for i in range(N_FRAMES)], dtype=np.float32)
