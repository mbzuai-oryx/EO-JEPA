"""Real-data thumbnails for the architecture figure (paper/make_arch_figure.py), from one IID test cube:
context / target / forecast RGB, DEM, Tessera (PCA to RGB) and the ERA5-Land daily field (15 channels x 240 days).
Writes paper/figures/_arch_thumbs.npz. Run on a compute node (slurm/arch_figure.sbatch)."""
from __future__ import annotations

from pathlib import Path

import numpy as np

R = Path("/nfs-stor/diaa.abuhani/eojepa")
SPLIT = "iid_test_split"
CTX = R / "data/earthnet2021" / SPLIT / "context"
TGT = R / "data/earthnet2021" / SPLIT / "target"
PRED = R / "preds/readout_hybrid_aligned" / SPLIT / "cfg_0.50"
OUT = Path(__file__).resolve().parent / "figures" / "_arch_thumbs.npz"


def clear(hrd):
    """Per-frame clear fraction: mask channel (index 4) is 0 on clear pixels; NaN-free BGR."""
    m = hrd[:, :, 4] if hrd.shape[2] > 4 else np.zeros_like(hrd[:, :, 0])
    ok = (m == 0) & np.isfinite(hrd[:, :, :3]).all(2)
    return ok.mean((0, 1))


def rgb(x, lo, hi):
    return np.clip((x[..., [2, 1, 0]] - lo) / (hi - lo), 0, 1) ** 0.8


def main():
    era_names = list(np.load(R / "era5land/full" / f"{SPLIT}_names.npy"))
    era_idx = {n: i for i, n in enumerate(era_names)}
    tes = np.load(R / "tessera" / f"tessera_{SPLIT}_y-1.npz")
    tes_idx = {n: i for i, n in enumerate(tes["names"])}
    best = None
    files = sorted(CTX.glob("*/*.npz"))
    rng = np.random.default_rng(3)
    for p in rng.choice(files, size=min(600, len(files)), replace=False):
        cube = p.stem[len("context_"):]
        if p.stem not in era_idx or p.stem not in tes_idx:
            continue
        pp, tp = PRED / p.parent.name / f"{cube}.npz", TGT / p.parent.name / f"target_{cube}.npz"
        if not pp.exists() or not tp.exists():
            continue
        c = np.load(p)["highresdynamic"]
        t = np.load(tp)["highresdynamic"]
        cc, tc = clear(c), clear(t)
        if cc[-4:].min() < 0.98 or (tc > 0.98).sum() < 8:
            continue
        # prefer visible structure (fields, relief) and a visible seasonal change between context and target
        last = np.nan_to_num(c[:, :, :3, -1])
        lt = np.nan_to_num(t[:, :, :3, np.flatnonzero(tc > 0.98)[-1]])
        score = last.std() + 0.5 * np.abs(lt.mean((0, 1)) - last.mean((0, 1))).sum() + 0.02 * cc.sum()
        if best is None or score > best[0]:
            best = (score, p, tp, pp, cube)
    _, p, tp, pp, cube = best
    print("cube", cube)
    c, t = np.load(p)["highresdynamic"], np.load(tp)["highresdynamic"]
    f = np.load(pp)["highresdynamic"]
    stat = np.load(p)["highresstatic"]
    vals = np.nan_to_num(c[:, :, :3][..., clear(c) > 0.98]).ravel()
    lo, hi = np.percentile(vals, 1), np.percentile(vals, 99.3)
    ci = [i for i in range(c.shape[-1]) if clear(c)[i] > 0.98][-3:]
    tc = clear(t)
    ti = [min(range(len(tc)), key=lambda j: (tc[j] < 0.98, abs(j - k))) for k in (4, 11, 19)]
    ctx = np.stack([rgb(np.nan_to_num(c[:, :, :4, i]), lo, hi) for i in ci])
    tgt = np.stack([rgb(np.nan_to_num(t[:, :, :4, i]), lo, hi) for i in ti])
    fc = np.stack([rgb(np.nan_to_num(f[:, :, :4, i].astype(np.float32)), lo, hi) for i in ti])
    dem = np.nan_to_num(stat[:, :, 0])
    e = tes["emb"][tes_idx[p.stem]].astype(np.float32).reshape(-1, tes["emb"].shape[-1])
    g = int(round(np.sqrt(e.shape[0])))
    e = e - e.mean(0)
    u = np.linalg.svd(e, full_matrices=False)[0][:, :3]
    u = (u - np.percentile(u, 2, 0)) / (np.percentile(u, 98, 0) - np.percentile(u, 2, 0))
    tess = np.clip(u, 0, 1).reshape(g, g, 3)
    era = np.load(R / "era5land/full" / f"{SPLIT}.npy", mmap_mode="r")[era_idx[p.stem]].astype(np.float32)
    st = np.load(R / "era5land/full" / "stats.npz")
    era = (era - st["mean"][None, :, None, None]) / st["std"][None, :, None, None]
    era = np.nan_to_num(era).mean((2, 3)).T                          # (15, 240)
    np.savez_compressed(OUT, ctx=ctx.astype(np.float16), tgt=tgt.astype(np.float16), fc=fc.astype(np.float16),
                        dem=dem.astype(np.float32), tess=tess.astype(np.float16), era=era.astype(np.float16),
                        cube=cube, ci=np.array(ci), ti=np.array(ti))
    print("wrote", OUT, "ctx frames", ci, "target frames", ti)


if __name__ == "__main__":
    main()
