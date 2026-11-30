"""Window definitions for the EO-WM benchmarks (shared by eval_eowm.py and scripts/build_era5land.py)."""
from __future__ import annotations

import datetime as dt
import json

import pandas as pd

from data.cubes import cube_name, list_cubes, parse_name, target_path

EN21 = "/nfs-stor/diaa.abuhani/eojepa/data/earthnet2021"
SEASONAL_ROOT = f"{EN21}/seasonal_test_split"
CSV = {"seasonal": "/home/diaa.abuhani/eojepa/code/benchmark_csv/seasonal_pairs_benchmark.csv",
       "extreme": "/home/diaa.abuhani/eojepa/code/benchmark_csv/extreme_summer_benchmark.csv"}
FRAMES_PER_YEAR = 70                                    # reference convention (start_idx = year * 70 + s)


def windows_seasonal(pairs: pd.DataFrame) -> list[dict]:
    seen, out = set(), []
    for _, p in pairs.iterrows():
        for yr, uid in ((p.year_index_a, p.window_uid_a), (p.year_index_b, p.window_uid_b)):
            if uid in seen:
                continue
            seen.add(uid)
            out.append({"uid": uid, "cube": p.cube_id,
                        "ctx": f"{SEASONAL_ROOT}/context/{p.tile_id}/context_{p.cube_id}.npz",
                        "tgt": f"{SEASONAL_ROOT}/target/{p.tile_id}/target_{p.cube_id}.npz",
                        "start": int(yr) * FRAMES_PER_YEAR + int(p.window_start_frame_in_year)})
    return out


def windows_extreme(rows: pd.DataFrame) -> list[dict]:
    return [{"uid": r.sample_id, "cube": r.sample_id, "ctx": f"{EN21}/{r.path}", "tgt": f"{EN21}/{r.path_target}",
             "start": json.loads(r.in_indices)[0], "meta": r.benchmark_meta_json} for r in rows.itertuples()]


# Official EN21 long-horizon tracks: (split, context frames, target frames). The forecast is a chunked rollout:
# chunk k is a standard 150-day window starting at frame (n_ctx - 10) + 20 k (10 context + 20 forecast frames);
# chunk 0's context is the last 10 true context frames, later chunks take the previous chunk's last 5 predicted
# steps as context. Every chunk stays inside the trained window length, positions, weather window and dates.
LONG = {"extreme_long": ("extreme_test_split", 20, 40), "seasonal_long": ("seasonal_test_split", 70, 140)}
CHUNK = 20


def windows_long(bench: str) -> list[dict]:
    split, n_ctx, n_tgt = LONG[bench]
    out = []
    for p in list_cubes(split, EN21):
        cube = cube_name(p)[:-4]
        s0 = n_ctx - 10
        for k in range(n_tgt // CHUNK):
            # tessera_start: every chunk of a cube uses the Tessera year before the FIRST context frame, so no
            # chunk sees an annual embedding that covers frames forecast by an earlier chunk
            out.append({"uid": f"{cube}|c{k}", "cube": cube, "ctx": p, "tgt": target_path(p),
                        "start": s0 + CHUNK * k, "chunk": k, "tessera_start": s0})
    return out


def load_windows(bench: str) -> list[dict]:
    if bench in LONG:
        return windows_long(bench)
    df = pd.read_csv(CSV[bench])
    return windows_seasonal(df) if bench == "seasonal" else windows_extreme(df)


def window_path(w: dict, start_frame: int | None = None) -> str:
    """A cube file name carrying the window's own start date (cube start + 5 days per frame), so that dates,
    day-of-year, geolocation and weather follow the window. start_frame overrides the window's start."""
    parts = w["cube"].split("_")
    s = w["start"] if start_frame is None else start_frame
    start = parse_name(w["cube"] + ".npz")["start"] + dt.timedelta(days=5 * s)
    return "_".join([parts[0], start.isoformat(), (start + dt.timedelta(days=149)).isoformat()] + parts[3:]) + ".npz"
