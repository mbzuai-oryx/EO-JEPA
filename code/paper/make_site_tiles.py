"""Tiles for the project page's hero wall (docs/assets/tiles/): observed Sentinel-2 time-lapses of EarthNet2021
Seasonal-track cubes (context + target, July 2017 to 2020), one sprite per cube.

Each sprite is a horizontal strip of up to MAX_FRAMES cloud-free frames (>= CLEAR of the pixels valid) in date order:
greyscale surface reflectance with vegetation (NDVI >= 0.3) tinted in the page's green, the way the reference design
highlights one class in colour. Cubes are chosen for strong seasonal change (temporal NDVI spread of the clear
frames), at most PER_TILE per Sentinel-2 tile, and labelled with the nearest large town. Writes tiles/<i>.jpg and
tiles/tiles.json (frame dates included).
Run on a compute node: python paper/make_site_tiles.py
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data.cubes import cube_latlon, cube_name, parse_name, target_path  # noqa: E402

SEAS = Path("/nfs-stor/diaa.abuhani/eojepa/data/earthnet2021/seasonal_test_split")
OUT = Path(__file__).resolve().parents[2] / "docs/assets/tiles"
N_TILES, PER_TILE, PX, SAMPLE, CLEAR, MIN_FRAMES, MAX_FRAMES = 45, 3, 160, 60, 0.97, 16, 28
GREEN = np.array([58, 143, 92], np.float32)      # --m-eo
TEAL = np.array([26, 101, 153], np.float32)      # --tide (water)

TOWNS = [  # (name, country, lat, lon): large towns across the EarthNet2021 Seasonal tiles
    ("Lisbon", "Portugal", 38.72, -9.14), ("Évora", "Portugal", 38.57, -7.91), ("Badajoz", "Spain", 38.88, -6.97),
    ("Seville", "Spain", 37.39, -5.98), ("Córdoba", "Spain", 37.89, -4.78), ("Mérida", "Spain", 38.92, -6.34),
    ("Cáceres", "Spain", 39.47, -6.37), ("Salamanca", "Spain", 40.97, -5.66), ("Valladolid", "Spain", 41.65, -4.72),
    ("Burgos", "Spain", 42.34, -3.70), ("León", "Spain", 42.60, -5.57), ("Oviedo", "Spain", 43.36, -5.85),
    ("Santander", "Spain", 43.46, -3.80), ("Bilbao", "Spain", 43.26, -2.93), ("Pamplona", "Spain", 42.81, -1.65),
    ("Logroño", "Spain", 42.47, -2.45), ("Zaragoza", "Spain", 41.65, -0.88), ("Madrid", "Spain", 40.42, -3.70),
    ("Porto", "Portugal", 41.15, -8.61), ("Braga", "Portugal", 41.55, -8.42), ("Vigo", "Spain", 42.24, -8.72),
    ("Lugo", "Spain", 43.01, -7.56), ("Ourense", "Spain", 42.34, -7.86), ("Coimbra", "Portugal", 40.21, -8.43),
    ("Bordeaux", "France", 44.84, -0.58), ("Toulouse", "France", 43.60, 1.44), ("Limoges", "France", 45.83, 1.26),
    ("Poitiers", "France", 46.58, 0.34), ("Tours", "France", 47.39, 0.69), ("Orléans", "France", 47.90, 1.91),
    ("Nantes", "France", 47.22, -1.55), ("Rennes", "France", 48.11, -1.68), ("Le Mans", "France", 48.00, 0.20),
    ("Caen", "France", 49.18, -0.37), ("Rouen", "France", 49.44, 1.10), ("Amiens", "France", 49.89, 2.30),
    ("Lille", "France", 50.63, 3.06), ("Paris", "France", 48.86, 2.35), ("Reims", "France", 49.26, 4.03),
    ("Troyes", "France", 48.30, 4.08), ("Dijon", "France", 47.32, 5.04), ("Lyon", "France", 45.76, 4.84),
    ("Clermont-Ferrand", "France", 45.78, 3.08), ("Montpellier", "France", 43.61, 3.88), ("Marseille", "France", 43.30, 5.37),
    ("Grenoble", "France", 45.19, 5.72), ("Nancy", "France", 48.69, 6.18), ("Strasbourg", "France", 48.57, 7.75),
    ("Metz", "France", 49.12, 6.18), ("Besançon", "France", 47.24, 6.02), ("Brussels", "Belgium", 50.85, 4.35),
    ("Ghent", "Belgium", 51.05, 3.72), ("Liège", "Belgium", 50.63, 5.57), ("Namur", "Belgium", 50.47, 4.87),
    ("Luxembourg", "Luxembourg", 49.61, 6.13), ("Antwerp", "Belgium", 51.22, 4.40), ("Eindhoven", "Netherlands", 51.44, 5.47),
    ("Rotterdam", "Netherlands", 51.92, 4.48), ("Utrecht", "Netherlands", 52.09, 5.12), ("Amsterdam", "Netherlands", 52.37, 4.90),
    ("Groningen", "Netherlands", 53.22, 6.57), ("Bremen", "Germany", 53.08, 8.80), ("Hamburg", "Germany", 53.55, 9.99),
    ("Hanover", "Germany", 52.37, 9.73), ("Cologne", "Germany", 50.94, 6.96), ("Frankfurt", "Germany", 50.11, 8.68),
    ("Kassel", "Germany", 51.31, 9.48), ("Würzburg", "Germany", 49.79, 9.95), ("Stuttgart", "Germany", 48.78, 9.18),
    ("Freiburg", "Germany", 47.99, 7.85), ("Zurich", "Switzerland", 47.38, 8.54), ("Bern", "Switzerland", 46.95, 7.45),
    ("Geneva", "Switzerland", 46.20, 6.14), ("Munich", "Germany", 48.14, 11.58), ("Nuremberg", "Germany", 49.45, 11.08),
    ("Leipzig", "Germany", 51.34, 12.37), ("Berlin", "Germany", 52.52, 13.40), ("Dresden", "Germany", 51.05, 13.74),
    ("Innsbruck", "Austria", 47.27, 11.40), ("Salzburg", "Austria", 47.81, 13.04), ("Linz", "Austria", 48.31, 14.29),
    ("Vienna", "Austria", 48.21, 16.37), ("Graz", "Austria", 47.07, 15.44), ("Klagenfurt", "Austria", 46.62, 14.31),
    ("Ljubljana", "Slovenia", 46.06, 14.51), ("Trieste", "Italy", 45.65, 13.78), ("Udine", "Italy", 46.06, 13.24),
    ("Venice", "Italy", 45.44, 12.32), ("Padua", "Italy", 45.41, 11.88), ("Verona", "Italy", 45.44, 10.99),
    ("Trento", "Italy", 46.07, 11.12), ("Bolzano", "Italy", 46.50, 11.35), ("Milan", "Italy", 45.46, 9.19),
    ("Bologna", "Italy", 44.49, 11.34), ("Florence", "Italy", 43.77, 11.26), ("Zagreb", "Croatia", 45.81, 15.98),
    ("Rijeka", "Croatia", 45.33, 14.44), ("Prague", "Czechia", 50.08, 14.44), ("Brno", "Czechia", 49.20, 16.61),
    ("Oslo", "Norway", 59.91, 10.75), ("Hamar", "Norway", 60.79, 11.07), ("Lillehammer", "Norway", 61.12, 10.47),
    ("Trondheim", "Norway", 63.43, 10.40), ("Røros", "Norway", 62.57, 11.38), ("Bergen", "Norway", 60.39, 5.32),
    ("Drammen", "Norway", 59.74, 10.20), ("Kongsberg", "Norway", 59.66, 9.65), ("Gothenburg", "Sweden", 57.71, 11.97),
    ("Karlstad", "Sweden", 59.40, 13.50), ("Örebro", "Sweden", 59.27, 15.21), ("Stockholm", "Sweden", 59.33, 18.07),
    ("Uppsala", "Sweden", 59.86, 17.64), ("Falun", "Sweden", 60.61, 15.63), ("Östersund", "Sweden", 63.18, 14.64),
    ("Sundsvall", "Sweden", 62.39, 17.31), ("Copenhagen", "Denmark", 55.68, 12.57), ("Aarhus", "Denmark", 56.16, 10.20),
    ("Malmö", "Sweden", 55.60, 13.00), ("Szczecin", "Poland", 53.43, 14.55), ("Poznań", "Poland", 52.41, 16.93),
    ("Wrocław", "Poland", 51.11, 17.04), ("Bratislava", "Slovakia", 48.15, 17.11), ("Budapest", "Hungary", 47.50, 19.04),
    ("Toledo", "Spain", 39.86, -4.02), ("Albacete", "Spain", 38.99, -1.86), ("Valencia", "Spain", 39.47, -0.38),
    ("Granada", "Spain", 37.18, -3.60), ("Jaén", "Spain", 37.77, -3.79), ("Ciudad Real", "Spain", 38.99, -3.93),
    ("Castlebar", "Ireland", 53.86, -9.30), ("Westport", "Ireland", 53.80, -9.52), ("Galway", "Ireland", 53.27, -9.05),
    ("Claremorris", "Ireland", 53.72, -9.00), ("Ciudad Rodrigo", "Spain", 40.60, -6.53), ("Guarda", "Portugal", 40.54, -7.27),
    ("Tarragona", "Spain", 41.12, 1.25), ("Lleida", "Spain", 41.62, 0.62), ("Tortosa", "Spain", 40.81, 0.52),
    ("Igualada", "Spain", 41.58, 1.62), ("Montélimar", "France", 44.56, 4.75), ("Orange", "France", 44.14, 4.81),
    ("Avignon", "France", 43.95, 4.81), ("Valence", "France", 44.93, 4.89), ("Hastings", "England", 50.86, 0.57),
    ("Eastbourne", "England", 50.77, 0.28), ("Canterbury", "England", 51.28, 1.08), ("Dover", "England", 51.13, 1.31),
    ("Calais", "France", 50.95, 1.86), ("Ramsgate", "England", 51.33, 1.42), ("Enschede", "Netherlands", 52.22, 6.89),
    ("Emmen", "Netherlands", 52.78, 6.90), ("Lingen", "Germany", 52.52, 7.32), ("Meppen", "Germany", 52.69, 7.29),
    ("Szombathely", "Hungary", 47.23, 16.62), ("Sopron", "Hungary", 47.68, 16.59), ("Oberwart", "Austria", 47.29, 16.20),
    ("Härnösand", "Sweden", 62.63, 17.94), ("Örnsköldsvik", "Sweden", 63.29, 18.72), ("Elverum", "Norway", 60.88, 11.56),
    ("Kongsvinger", "Norway", 60.19, 12.00), ("Torsby", "Sweden", 60.14, 13.00),
]


def nearest_town(lat: float, lon: float) -> str:
    def km(t):
        dlat, dlon = math.radians(t[2] - lat), math.radians(t[3] - lon)
        a = math.sin(dlat / 2) ** 2 + math.cos(math.radians(lat)) * math.cos(math.radians(t[2])) * math.sin(dlon / 2) ** 2
        return 6371 * 2 * math.asin(math.sqrt(a))
    t = min(TOWNS, key=km)
    return f"{t[0]}, {t[1]}"


def frame_rgb(x: np.ndarray) -> np.ndarray:
    """x (128, 128, 4) B, G, R, NIR reflectance -> (PX, PX, 3) uint8: greyscale, vegetation tinted green."""
    b, g, r, nir = (x[..., i].astype(np.float32) for i in range(4))
    ndvi = (nir - r) / np.clip(nir + r, 1e-3, None)
    grey = np.clip((0.3 * r + 0.59 * g + 0.11 * b) * 3.6, 0, 1) ** 0.8
    base = (0.12 + 0.82 * grey)[..., None] * 255.0 * np.ones(3, np.float32)
    veg = np.clip((ndvi - 0.3) / 0.4, 0, 1)[..., None] * 0.78
    water = np.clip((-ndvi - 0.05) / 0.2, 0, 1)[..., None] * 0.55
    rgb = base * (1 - veg - water) + GREEN * veg * (0.55 + 0.45 * grey[..., None]) + TEAL * water
    im = Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8)).resize((PX, PX), Image.BICUBIC)
    return np.asarray(im)


def observed(ctx: Path):
    """Cloud-free frames of a cube: (indices into the 210 frames, (T, 128, 128, 4) B, G, R, NIR)."""
    x = np.concatenate([np.load(ctx)["highresdynamic"], np.load(target_path(str(ctx)))["highresdynamic"]], -1)
    ok = (x[:, :, 4] < 0.5) & ~np.isnan(x[:, :, :4]).any(2)                  # (128, 128, 210)
    idx = np.flatnonzero(ok.mean((0, 1)) >= CLEAR)
    return idx, np.nan_to_num(x[:, :, :4, idx]).transpose(3, 0, 1, 2)


def score(ctx: Path):
    idx, x = observed(ctx)
    if len(idx) < MIN_FRAMES:
        return -1.0, ctx
    r, nir = x[..., 2].astype(np.float32), x[..., 3].astype(np.float32)
    ndvi = (nir - r) / np.clip(nir + r, 1e-3, None)
    return float(ndvi.mean((1, 2)).std()) + 0.5 * float(ndvi.std((1, 2)).mean()) + 0.002 * len(idx), ctx


def main():
    from multiprocessing import Pool
    rng = np.random.default_rng(0)
    pool = []
    for d in sorted((SEAS / "context").iterdir()):                         # SAMPLE cubes per tile are scored
        fs = sorted(d.glob("*.npz"))
        pool += [fs[i] for i in rng.choice(len(fs), min(SAMPLE, len(fs)), replace=False)]
    with Pool(16) as p:
        cands = [c for c in p.map(score, pool, chunksize=2) if c[0] >= 0]
    cands.sort(key=lambda c: -c[0])
    OUT.mkdir(parents=True, exist_ok=True)
    chosen, per = [], {}
    for _, f in cands:
        tile = f.parent.name
        if per.get(tile, 0) >= PER_TILE:
            continue
        per[tile] = per.get(tile, 0) + 1
        chosen.append(f)
        if len(chosen) == N_TILES:
            break
    rng.shuffle(chosen)                                                    # mix regions across the wall
    meta = []
    for i, f in enumerate(chosen):
        idx, x = observed(f)
        keep = np.unique(np.linspace(0, len(idx) - 1, min(MAX_FRAMES, len(idx))).round().astype(int))
        frames = [frame_rgb(x[k]) for k in keep]
        Image.fromarray(np.concatenate(frames, 1)).save(OUT / f"{i:02d}.jpg", quality=80, optimize=True, progressive=True)
        name = cube_name(str(f))
        lat, lon = cube_latlon(name)
        start = parse_name(name)["start"]
        dates = [(start + __import__("datetime").timedelta(days=5 * int(idx[k]))).isoformat() for k in keep]
        meta.append({"src": f"assets/tiles/{i:02d}.jpg", "frames": len(frames), "dates": dates,
                     "place": nearest_town(lat, lon), "tile": f.parent.name, "lat": round(lat, 3), "lon": round(lon, 3)})
        print(i, f.parent.name, meta[-1]["place"], len(frames), "frames", flush=True)
    json.dump({"tiles": meta, "note": "Observed Sentinel-2 (EarthNet2021 Seasonal track), cloud-free frames only"},
              open(OUT / "tiles.json", "w"), indent=1, ensure_ascii=False)
    print("wrote", len(meta), "tiles to", OUT)


if __name__ == "__main__":
    main()
