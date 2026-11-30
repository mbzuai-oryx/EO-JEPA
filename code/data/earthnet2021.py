"""EarthNet2021 minicube dataset.

highresdynamic (128, 128, 7, 30): B, G, R, NIR, cloud prob [0-100], SCL, quality mask (1 = bad).
Returned sample:
  video  (30, 4, 128, 128) float  bands reordered to R, G, B, NIR, standardised per band
  valid  (30, 128, 128)    bool   False where cloud prob >= 20% OR quality mask == 1 OR NaN
  dem    (1, 128, 128)     float  standardised elevation
  clim/anom (30, 5), stress (30, 3)  cached weather features (data/weather.py)
  doy    (30,)  day of year of each frame;  latlon (2,)
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from .cubes import cube_latlon, frame_doy, parse_name, target_path
from .weather import to_physical

BAND_ORDER = [2, 1, 0, 3]  # EN21 B,G,R,NIR -> R,G,B,NIR (V-JEPA 2 filters are RGB)
CH_CLOUDPROB, CH_QUALITY = 4, 6
CLOUD_PROB_THRESH = 20.0   # spec: cloud probability >= 0.2 is invalid (EN21 stores percent)


def invalid_mask(hrd: np.ndarray) -> np.ndarray:
    """(H, W, 7, T) -> (H, W, T) bool. Spec rule combined with the official scoring mask."""
    bad = hrd[:, :, CH_CLOUDPROB, :] >= CLOUD_PROB_THRESH
    bad |= hrd[:, :, CH_QUALITY, :] >= 0.5
    bad |= np.isnan(hrd[:, :, :4, :]).any(2)
    return bad



def meso_tensor(phys: np.ndarray, era: np.ndarray | None, var_mean, var_std, era_mean=None, era_std=None,
                era_only: bool = False) -> torch.Tensor:
    """Raw daily meteorology around the cube, standardised per variable, on a 40 x 40 grid (2.56 km).
    phys: (150, 5, 80, 80) physical E-OBS (rr, pp, tg, tn, tx) for the 150 days of the cube or window.
    E-OBS only: (150, 5, 40, 40) (1.28 km grid pooled 2x; E-OBS is ~0.1 deg).
    With era (240, 7, 10, 10) raw ERA5-Land: (240, 13, 40, 40) = 90 antecedent days + the 150 days; channels
    [5 E-OBS (zero before day 0), 7 ERA5-Land (ssrd, vpd mean/max, soil water 1-4; 10 x 10 at 10.24 km,
    bilinear to 40 x 40), 1 flag = E-OBS present]. Missing values (pp, sea) -> 0.
    era_only (ERA5-only data folder era5land/full): (240, 15, 40, 40) ERA5-Land channels only, no E-OBS."""
    if era is not None:
        e = (np.asarray(era, dtype=np.float32) - era_mean) / era_std
        e = torch.nn.functional.interpolate(torch.from_numpy(np.nan_to_num(e)), size=(40, 40), mode="bilinear",
                                            align_corners=False)
        if era_only:                           # ERA5-only action (global source): (240, 15, 40, 40), no E-OBS
            return e.half()
    x = (phys - var_mean) / var_std
    x = np.nan_to_num(x).reshape(*x.shape[:2], 40, 2, 40, 2).mean((3, 5))
    if era is None:
        return torch.from_numpy(x.astype(np.float16))
    hist = e.size(0) - x.shape[0]
    eobs = torch.zeros(e.size(0), 5, 40, 40)
    eobs[hist:] = torch.from_numpy(x)
    flag = torch.zeros(e.size(0), 1, 40, 40)
    flag[hist:] = 1
    return torch.cat([eobs, e, flag], 1).half()

def anchor_item(anc: dict, j: int, pool) -> tuple[torch.Tensor, torch.Tensor]:
    """Prior-year anchor of query j (scripts/pair_anchors.py): EO-VAE tokens (30, 256, C) float16 read from the train
    latents `pool`, and per-token availability (30, 256) bool (False where no anchor)."""
    rows, fr = anc["row"][j], anc["frame"][j]
    ok = np.unpackbits(anc["ok"][j], axis=-1)[:, :256].astype(bool)
    has = rows >= 0
    tok = np.zeros((len(rows), 256, pool.shape[-1]), np.float16)
    if has.any():
        tok[has] = pool[rows[has], fr[has].astype(np.int64)]
    ok[~has] = False
    return torch.from_numpy(tok), torch.from_numpy(ok)


class EarthNet2021(Dataset):
    def __init__(self, paths: list[str], stats_path: str, weather_path: str, tessera_path: str | None = None,
                 meso: bool = False, era5land: str | None = None, split: str = "train", vae_latents: str | None = None,
                 anchors: str | None = None):
        self.paths, self.meso = paths, meso
        self.vae = None
        if vae_latents:                        # precomputed EO-VAE tokens (scripts/encode_vae_latents.py)
            names = np.load(f"{vae_latents}/{split}_names.npy")
            idx = {n: i for i, n in enumerate(names)}
            self.v_idx = [idx.get(Path(p).stem, -1) for p in paths]       # file stem (test: context_<cube>)
            if any(i < 0 for i in self.v_idx):
                raise ValueError(f"cubes missing from {vae_latents}/{split}.npy")
            self.vae = np.load(f"{vae_latents}/{split}.npy", mmap_mode="r")
        s = np.load(stats_path)
        self.band_mean = s["band_mean"][None, :, None, None]
        self.band_std = s["band_std"][None, :, None, None]
        self.dem_mean, self.dem_std = float(s["dem_mean"]), float(s["dem_std"])
        self.var_mean = s["var_mean"][None, :, None, None]
        self.var_std = s["var_std"][None, :, None, None]
        w = np.load(weather_path)
        idx = {n: i for i, n in enumerate(w["names"])}
        self.w_idx = [idx.get(p.rsplit("/", 1)[1][:-4], -1) for p in paths]
        missing = sum(i < 0 for i in self.w_idx)
        if missing:
            raise ValueError(f"{missing}/{len(paths)} cubes lack cached weather features; rerun build_stats")
        self.w = {k: w[k] for k in ("clim", "anom", "stress")}
        self.era = None
        if era5land:
            root = Path(era5land)
            names = np.load(root / f"{split}_names.npy")
            idx = {n: i for i, n in enumerate(names)}
            self.e_idx = [idx.get(Path(p).stem, -1) for p in paths]
            if any(i < 0 for i in self.e_idx):
                raise ValueError(f"cubes missing from {root / split}.npy")
            self.era = np.load(root / f"{split}.npy", mmap_mode="r")
            st = np.load(root / "stats.npz")
            self.era_mean = st["mean"][None, :, None, None]
            self.era_std = st["std"][None, :, None, None]
            self.era_only = root.name == "full"
        self.tes = None
        if tessera_path:
            z = np.load(tessera_path)
            idx = {n: i for i, n in enumerate(z["names"])}
            self.t_idx = [idx.get(Path(p).stem, -1) for p in paths]
            missing = sum(i < 0 for i in self.t_idx)
            if missing:
                raise ValueError(f"{missing}/{len(paths)} cubes lack Tessera embeddings in {tessera_path}")
            self.tes = {"emb": z["emb"], "valid": z["valid"]}
        self.anc = None
        if anchors:                            # prior-year anchors (scripts/pair_anchors.py), tokens from train latents
            z = np.load(f"{anchors}/{split}.npz")
            idx = {n: i for i, n in enumerate(z["names"])}
            self.a_idx = [idx.get(Path(p).stem, -1) for p in paths]
            if any(i < 0 for i in self.a_idx):
                raise ValueError(f"cubes missing from {anchors}/{split}.npz")
            self.anc = {k: z[k] for k in ("row", "frame", "ok")}
            self.vae_pool = np.load(f"{vae_latents}/train.npy", mmap_mode="r")    # anchor rows index train

    def meso_field(self, z, i: int) -> torch.Tensor:
        era = self.era[self.e_idx[i]] if self.era is not None else None
        return meso_tensor(to_physical(z["mesodynamic"]), era, self.var_mean, self.var_std,
                           *((self.era_mean, self.era_std) if era is not None else (None, None)),
                           era_only=era is not None and self.era_only)

    def extras(self, i: int, z=None) -> dict:
        """Start year (date token); if configured, the Tessera prefix ((256, 128) embedding, (256,) valid) and
        the raw meteorology field ("meso"). z is the already-open npz holding mesodynamic."""
        out = {"year": torch.tensor(float(parse_name(self.paths[i])["start"].year))}
        if self.meso:
            out["meso"] = self.meso_field(z, i)
        if self.vae is not None:
            out["vae"] = torch.from_numpy(np.ascontiguousarray(self.vae[self.v_idx[i]]))           # (30, 256, 128)
        if self.tes is not None:
            j = self.t_idx[i]
            out["tessera"] = torch.from_numpy(self.tes["emb"][j].astype(np.float32).reshape(-1, self.tes["emb"].shape[-1]))
            out["tessera_valid"] = torch.from_numpy(self.tes["valid"][j].astype(np.float32).reshape(-1))
        if self.anc is not None:
            j = self.a_idx[i]
            rows, fr = self.anc["row"][j], self.anc["frame"][j]
            ok = np.unpackbits(self.anc["ok"][j], axis=-1)[:, :256].astype(bool)
            has = rows >= 0
            tok = np.zeros((len(rows), 256, self.vae_pool.shape[-1]), np.float16)
            if has.any():
                tok[has] = self.vae_pool[rows[has], fr[has].astype(np.int64)]
            ok[~has] = False
            out["anchor"], out["anchor_ok"] = torch.from_numpy(tok), torch.from_numpy(ok)
        return out

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        p = self.paths[i]
        z = np.load(p)
        hrd = z["highresdynamic"]
        valid = ~invalid_mask(hrd)                                        # (H, W, T)
        video = hrd[:, :, BAND_ORDER, :].astype(np.float32).transpose(3, 2, 0, 1)  # (T, 4, H, W)
        video = np.nan_to_num((video - self.band_mean) / self.band_std)
        dem = z["highresstatic"][..., 0].astype(np.float32) * 4000 - 2000
        dem = np.nan_to_num((dem - self.dem_mean) / self.dem_std)[None]
        wi = self.w_idx[i]
        lat, lon = cube_latlon(p)
        return {
            "video": torch.from_numpy(video),
            "valid": torch.from_numpy(np.ascontiguousarray(valid.transpose(2, 0, 1))),
            "dem": torch.from_numpy(dem),
            "clim": torch.from_numpy(self.w["clim"][wi]),
            "anom": torch.from_numpy(self.w["anom"][wi]),
            "stress": torch.from_numpy(self.w["stress"][wi]),
            "doy": torch.from_numpy(frame_doy(p)),
            "latlon": torch.tensor([np.nan_to_num(lat), np.nan_to_num(lon)], dtype=torch.float32),
            **self.extras(i, z),
        }


class EarthNet2021Test(EarthNet2021):
    """IID/OOD test cubes: context file (10 frames) + target file (20 frames), 5 channels each
    (B, G, R, NIR, quality mask). No cloud-probability channel, so invalid = quality mask OR NaN, the
    official scoring rule. Same sample dict as EarthNet2021 (30 frames), plus
      ctx_raw (10, 4, H, W) raw reflectance in EN21 band order (for the persistence baseline)
      idx     position in self.paths (for naming prediction files)."""

    def __getitem__(self, i):
        p = self.paths[i]
        zc, zt = np.load(p), np.load(target_path(p))
        hrd = np.concatenate([zc["highresdynamic"], zt["highresdynamic"]], -1)   # (H, W, 5, 30)
        valid = ~((hrd[:, :, 4, :] >= 0.5) | np.isnan(hrd[:, :, :4, :]).any(2))
        video = hrd[:, :, BAND_ORDER, :].astype(np.float32).transpose(3, 2, 0, 1)
        video = np.nan_to_num((video - self.band_mean) / self.band_std)
        dem = zc["highresstatic"][..., 0].astype(np.float32) * 4000 - 2000
        dem = np.nan_to_num((dem - self.dem_mean) / self.dem_std)[None]
        wi = self.w_idx[i]
        lat, lon = cube_latlon(p)
        ctx_raw = zc["highresdynamic"][:, :, :4, :].astype(np.float32).transpose(3, 2, 0, 1)
        return {
            "video": torch.from_numpy(video),
            "valid": torch.from_numpy(np.ascontiguousarray(valid.transpose(2, 0, 1))),
            "dem": torch.from_numpy(dem),
            "clim": torch.from_numpy(self.w["clim"][wi]),
            "anom": torch.from_numpy(self.w["anom"][wi]),
            "stress": torch.from_numpy(self.w["stress"][wi]),
            "doy": torch.from_numpy(frame_doy(p)),
            "latlon": torch.tensor([np.nan_to_num(lat), np.nan_to_num(lon)], dtype=torch.float32),
            "ctx_raw": torch.from_numpy(ctx_raw),
            "idx": torch.tensor(i),
            **self.extras(i, zc),
        }
