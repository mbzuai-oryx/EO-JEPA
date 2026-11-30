"""Download ERA5-Land (hourly dataset, 00/06/12/18 UTC) over the EarthNet2021 region, one file per month.

Variables: 2 m temperature and dew point (-> vapour-pressure deficit, daily mean and max of the 4 times),
surface solar radiation downwards (accumulated since 00 UTC, so the 00 UTC value is the previous day's
total), volumetric soil water layers 1-4 (0-7, 7-28, 28-100, 100-289 cm). Region = extent of all
train/IID/OOD cube centres + 0.8 deg margin (> the 51 km half-width of the mesoscale window). Period
2016-01 .. 2020-06: every cube's 150 days, one day for the last radiation total, and at least one year of
antecedent conditions / local climatology before the earliest cube (2017-05-10). Credentials: ~/.cdsapirc.
"""
from __future__ import annotations

import argparse
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, "/nfs-stor/diaa.abuhani/eojepa/pylib")
import cdsapi  # noqa: E402

OUT = Path("/nfs-stor/diaa.abuhani/eojepa/era5land/raw")
AREA = [63.9, -9.8, 35.3, 25.9]                      # N, W, S, E: cube centres 36.17-63.09 N, -8.97-25.10 E
VARS = ["2m_temperature", "2m_dewpoint_temperature", "surface_solar_radiation_downwards",
        "volumetric_soil_water_layer_1", "volumetric_soil_water_layer_2", "volumetric_soil_water_layer_3",
        "volumetric_soil_water_layer_4"]
TIMES = ["00:00", "06:00", "12:00", "18:00"]
# second set (ERA5-only action, replacing E-OBS): precipitation and evaporation are accumulated from 00 UTC
# like ssrd, so their 00 UTC value is the previous day's total
VAR_SETS = {"base": VARS,
            "extra": ["total_precipitation", "10m_u_component_of_wind", "10m_v_component_of_wind",
                      "surface_pressure", "snow_depth_water_equivalent", "total_evaporation"]}


def months(first=(2016, 1), last=(2020, 6)):
    y, m = first
    while (y, m) <= last:
        yield y, m
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)


def get(job):
    (y, m), vset, out = job
    f = out / f"{y}-{m:02d}.nc"
    if f.exists() and f.stat().st_size > 0:
        return f"{f.name} exists"
    tmp = f.with_suffix(".part")
    fails = 0
    while True:
        try:
            t = time.time()
            cdsapi.Client(quiet=True).retrieve("reanalysis-era5-land", {
                "variable": VAR_SETS[vset], "year": str(y), "month": f"{m:02d}", "day": [f"{d:02d}" for d in range(1, 32)],
                "time": TIMES, "area": AREA, "data_format": "netcdf", "download_format": "unarchived",
            }, str(tmp))
            tmp.rename(f)
            return f"{f.name} {f.stat().st_size / 1e6:.0f} MB in {(time.time() - t) / 60:.1f} min"
        except Exception as e:
            err = " ".join(str(e).split())[:300]
            if "licence" in err.lower():
                return f"{f.name} FAILED: {err}"
            if "temporarily limited" in err.lower() or "rejected" in err.lower():
                # CDS caps the number of queued requests per dataset: wait and resubmit, never give up
                print(f"{f.name}: queue limit, retry in 5 min", flush=True)
                time.sleep(300)
                continue
            fails += 1
            if fails >= 4:
                return f"{f.name} FAILED after retries: {err}"
            time.sleep(120 * fails)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parallel", type=int, default=1, help="CDS limits queued requests per dataset")
    ap.add_argument("--only", default="", help="debug: YYYY-MM")
    ap.add_argument("--set", default="base", choices=list(VAR_SETS), help="variable set (extra -> raw_extra/)")
    ap.add_argument("--first", default="2016-01", help="YYYY-MM (2020-07 .. 2022-12 added for GreenEarthNet)")
    ap.add_argument("--last", default="2020-06")
    a = ap.parse_args()
    out = OUT if a.set == "base" else OUT.parent / f"raw_{a.set}"
    out.mkdir(parents=True, exist_ok=True)
    ym = lambda t: tuple(map(int, t.split("-")))
    ms = [ym(a.only)] if a.only else list(months(ym(a.first), ym(a.last)))
    print(f"{len(ms)} months, set {a.set} {VAR_SETS[a.set]}, area {AREA} -> {out}", flush=True)
    with ThreadPoolExecutor(a.parallel) as ex:
        for r in ex.map(get, [(ym, a.set, out) for ym in ms]):
            print(r, flush=True)


if __name__ == "__main__":
    main()
