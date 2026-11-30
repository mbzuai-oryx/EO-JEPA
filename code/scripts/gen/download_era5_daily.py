"""ERA5 (0.25 deg, hourly single levels) -> the 18 daily fields of the global benchmark (Open-Meteo "ERA5" daily
variables), over Europe for GreenEarthNet, one month at a time. Hourly files are deleted after conversion.

Daily fields (UTC day = hourly timestamps 00..23, as Open-Meteo aggregates; accumulations are "preceding hour"):
  0 t2m_mean  1 t2m_max  2 t2m_min  3 d2m_mean (deg C)   4 rh_mean (%, Magnus on hourly T/Td)   5 tcc_mean (%)
  6 tp_sum (mm)   7 sf_sum (cm; Open-Meteo convention cm = mm water equivalent x 0.7)
  8 wind_mean  9 wind_max (m/s, 10 m)   10 sp_mean (hPa)   11 ssrd_sum (MJ m-2)
  12-14 swvl1..3 mean (m3 m-3; 0-7, 7-28, 28-100 cm)   15-17 stl1..3 mean (deg C)
Output: <out>/daily/YYYY-MM.npz with x (days, 18, lat, lon) float32, lat (descending), lon. Credentials ~/.cdsapirc.
"""
from __future__ import annotations

import argparse
import sys
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, "/nfs-stor/diaa.abuhani/eojepa/pylib")
import cdsapi  # noqa: E402
import h5py  # noqa: E402

OUT = Path("/nfs-stor/diaa.abuhani/eojepa/era5")
AREA = [72, -25, 34, 45]                      # N, W, S, E: all of Europe (GreenEarthNet train + OOD regions)
VARS = ["2m_temperature", "2m_dewpoint_temperature", "total_cloud_cover", "total_precipitation", "snowfall",
        "10m_u_component_of_wind", "10m_v_component_of_wind", "surface_pressure", "surface_solar_radiation_downwards",
        "volumetric_soil_water_layer_1", "volumetric_soil_water_layer_2", "volumetric_soil_water_layer_3",
        "soil_temperature_level_1", "soil_temperature_level_2", "soil_temperature_level_3"]
FIELDS = ["t2m_mean", "t2m_max", "t2m_min", "d2m_mean", "rh_mean", "tcc_mean", "tp_sum", "sf_sum", "wind_mean",
          "wind_max", "sp_mean", "ssrd_sum", "swvl1", "swvl2", "swvl3", "stl1", "stl2", "stl3"]


def months(first=(2016, 10), last=(2022, 12)):
    y, m = first
    while (y, m) <= last:
        yield y, m
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)


def read_all(path: Path) -> tuple[dict, np.ndarray, np.ndarray]:
    """netCDF (or a zip of instant/accum netCDFs, as the new CDS returns) -> {short name: (T, lat, lon) float32}."""
    files = []
    if zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as z:
            for n in z.namelist():
                z.extract(n, path.parent / (path.stem + "_x"))
                files.append(path.parent / (path.stem + "_x") / n)
    else:
        files = [path]
    out, lat, lon = {}, None, None
    for f in files:
        with h5py.File(f) as h:
            lat, lon = np.asarray(h["latitude"]), np.asarray(h["longitude"])
            for k in h.keys():
                if k in ("latitude", "longitude", "valid_time", "time", "number", "expver") or h[k].ndim != 3:
                    continue
                x = np.asarray(h[k]).astype(np.float32)
                fv = h[k].attrs.get("_FillValue")
                if fv is not None:
                    x[x == np.float32(fv)] = np.nan
                out[k] = x
    for f in files:
        if f != path:
            f.unlink()
    return out, lat, lon


def daily(v: dict) -> np.ndarray:
    T = v["t2m"].shape[0]
    D = T // 24
    r = lambda x: x[: D * 24].reshape(D, 24, *x.shape[1:])
    t, td = r(v["t2m"]) - 273.15, r(v["d2m"]) - 273.15
    es = lambda c: 6.1078 * np.exp(17.27 * c / (c + 237.3))
    rh = np.clip(100 * es(td) / es(t), 0, 100)
    wind = np.sqrt(r(v["u10"]) ** 2 + r(v["v10"]) ** 2)
    f = [t.mean(1), t.max(1), t.min(1), td.mean(1), rh.mean(1), r(v["tcc"]).mean(1) * 100,
         r(v["tp"]).sum(1) * 1000, r(v["sf"]).sum(1) * 1000 * 0.7, wind.mean(1), wind.max(1), r(v["sp"]).mean(1) / 100,
         r(v["ssrd"]).sum(1) / 1e6, r(v["swvl1"]).mean(1), r(v["swvl2"]).mean(1), r(v["swvl3"]).mean(1),
         r(v["stl1"]).mean(1) - 273.15, r(v["stl2"]).mean(1) - 273.15, r(v["stl3"]).mean(1) - 273.15]
    return np.stack(f, 1).astype(np.float32)                              # (D, 18, lat, lon)


def job(ym):
    y, m = ym
    dst = OUT / "daily" / f"{y}-{m:02d}.npz"
    if dst.exists():
        return f"{dst.name} exists"
    raw = OUT / "raw" / f"{y}-{m:02d}.nc"
    raw.parent.mkdir(parents=True, exist_ok=True)
    fails = 0
    while not raw.exists():
        try:
            t0 = time.time()
            cdsapi.Client(quiet=True).retrieve("reanalysis-era5-single-levels", {
                "product_type": ["reanalysis"], "variable": VARS, "year": [str(y)], "month": [f"{m:02d}"],
                "day": [f"{d:02d}" for d in range(1, 32)], "time": [f"{h:02d}:00" for h in range(24)],
                "area": AREA, "data_format": "netcdf", "download_format": "unarchived"}, str(raw) + ".part")
            Path(str(raw) + ".part").rename(raw)
            print(f"{raw.name} downloaded {raw.stat().st_size / 1e9:.2f} GB in {(time.time() - t0) / 60:.1f} min", flush=True)
        except Exception as e:
            err = " ".join(str(e).split())[:300]
            if "licence" in err.lower() or "licence" in err.lower():
                return f"{raw.name} FAILED (licence not accepted?): {err}"
            if "temporarily limited" in err.lower() or "rejected" in err.lower():
                print(f"{raw.name}: queue limit, retry in 5 min", flush=True)
                time.sleep(300)
                continue
            fails += 1
            if fails >= 4:
                return f"{raw.name} FAILED after retries: {err}"
            time.sleep(120 * fails)
    v, lat, lon = read_all(raw)
    missing = [k for k in ("t2m", "d2m", "tcc", "tp", "sf", "u10", "v10", "sp", "ssrd", "swvl1", "swvl2", "swvl3",
                           "stl1", "stl2", "stl3") if k not in v]
    if missing:
        return f"{raw.name} FAILED: variables missing {missing} (found {sorted(v)})"
    x = daily(v)
    dst.parent.mkdir(parents=True, exist_ok=True)
    np.savez(dst, x=x, lat=lat, lon=lon, fields=np.array(FIELDS))
    raw.unlink()
    return f"{dst.name}: {x.shape}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parallel", type=int, default=2)
    ap.add_argument("--only", default="", help="debug: YYYY-MM")
    a = ap.parse_args()
    ms = [tuple(map(int, a.only.split("-")))] if a.only else list(months())
    print(f"{len(ms)} months, area {AREA}, {len(VARS)} hourly variables -> {OUT}/daily", flush=True)
    with ThreadPoolExecutor(a.parallel) as ex:
        for r in ex.map(job, ms):
            print(r, flush=True)


if __name__ == "__main__":
    main()
