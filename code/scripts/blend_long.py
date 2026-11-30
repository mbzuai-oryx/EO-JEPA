"""Cross-fitted per-chunk forecast for the long-horizon tracks: rollout variant + anchors, chosen on held-out tiles.

For every chunk k (20 frames = one rolled-out window) the prediction is
    a * V_k  +  (1 - a) * (b * seasonal + (1 - b) * persistence)
where V is one of the rollout variants written by eval_long.py (full model, weather off, constant weather guidance
guide<w>, decaying guidance decay<gamma>), persistence is the last cloud-free pixel of the full official context,
and seasonal (seasonal track only, 70-frame = one-year context) is the observed pixel at the same time of year:
target frame t takes the context frame t mod 70 (one year earlier in year 1, two years earlier in year 2), or the
nearest cloud-free context frame within +-5 frames of it, else persistence.
(V, a, b) is chosen per chunk by grouped cross-fitting over MGRS tiles: for each fold, the combination with the
lowest reflectance MAE (cloud-free target pixels, 4 bands) on the other folds is applied to that fold's cubes, so
no cube's prediction depends on its own targets. The blended forecast is written as method blend_oof (score it with
scripts/score_ens.py); the choices go to blend_oof.json.

python scripts/blend_long.py --split seasonal_test_split --variants forecast no_weather guide0.00 guide0.50
"""
from __future__ import annotations

import argparse
import itertools
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np

PREDS = "/nfs-stor/diaa.abuhani/eojepa/preds/hybrid_frozen_long"
EN21 = "/nfs-stor/diaa.abuhani/eojepa/data/earthnet2021"
CHUNK, YEAR, SEARCH = 20, 70, 5
A = (0.0, 0.25, 0.5, 0.75, 1.0)


def combos(variants, seasonal: bool):
    """(variant, a, b) with duplicates removed: a = 1 ignores b, a = 0 ignores the variant."""
    bs = (0.0, 0.5, 1.0) if seasonal else (0.0,)
    out = [(v, 1.0, 0.0) for v in variants] + [(None, 0.0, b) for b in bs]
    out += [(v, a, b) for v, a, b in itertools.product(variants, A[1:-1], bs)]
    return out


def seasonal_anchor(ctx, persist, n_tgt):
    """ctx (H, W, 5, 70) EN21 context (B, G, R, NIR, mask) -> (H, W, 4, n_tgt): same-phase context pixel."""
    refl = np.clip(np.nan_to_num(ctx[:, :, :4].astype(np.float32)), 0, 1)
    ok = ~((ctx[:, :, 4] >= 0.5) | np.isnan(ctx[:, :, :4]).any(2))                     # (H, W, 70)
    offs = [0] + [s * o for o in range(1, SEARCH + 1) for s in (1, -1)]
    out = np.empty(refl.shape[:3] + (n_tgt,), np.float32)
    for t in range(n_tgt):
        p = t % YEAR
        frame, filled = persist.copy(), np.zeros(ok.shape[:2], bool)
        for o in offs:
            q = p + o
            if 0 <= q < ok.shape[-1]:
                m = ok[:, :, q] & ~filled
                frame[m] = refl[:, :, :, q][m]
                filled |= m
        out[..., t] = frame
    return out


def paths(split, method, cube_rel, preds):
    return Path(preds, split, method, cube_rel)


def load_cube(args):
    """Returns per-cube arrays: target (H, W, 4, T), valid (H, W, T), anchors and variant predictions."""
    split, rel, variants, preds = args
    tile, name = rel.split("/")
    t = np.load(f"{EN21}/{split}/target/{tile}/target_{name}")["highresdynamic"]
    tgt = np.clip(np.nan_to_num(t[:, :, :4].astype(np.float32)), 0, 1)
    valid = (1 - np.nan_to_num(t[:, :, 4].astype(np.float32))) > 0.5
    pers = np.load(paths(split, "persistence", rel, preds))["highresdynamic"].astype(np.float32)
    seas = None
    if split.startswith("seasonal"):
        ctx = np.load(f"{EN21}/{split}/context/{tile}/context_{name}")["highresdynamic"]
        seas = seasonal_anchor(ctx, pers[..., 0], tgt.shape[-1])
    V = {v: np.load(paths(split, v, rel, preds))["highresdynamic"].astype(np.float32) for v in variants}
    return tgt, valid, pers, seas, V


def blend(V, pers, seas, v, a, b, sl):
    anchor = pers[..., sl] if seas is None or b == 0 else (b * seas[..., sl] + (1 - b) * pers[..., sl])
    return anchor if a == 0 else (V[v][..., sl] if a == 1 else a * V[v][..., sl] + (1 - a) * anchor)


def errors(args):
    """Sum of |error| over valid pixels and the pixel count, per chunk and combination."""
    split, rel, variants, preds, cmb = args
    tgt, valid, pers, seas, V = load_cube((split, rel, variants, preds))
    n_chunks = tgt.shape[-1] // CHUNK
    err = np.zeros((n_chunks, len(cmb)))
    cnt = np.zeros(n_chunks)
    for k in range(n_chunks):
        sl = slice(k * CHUNK, (k + 1) * CHUNK)
        m = valid[..., sl][:, :, None, :]
        cnt[k] = m.sum() * 4
        for j, (v, a, b) in enumerate(cmb):
            err[k, j] = (np.abs(blend(V, pers, seas, v, a, b, sl) - tgt[..., sl]) * m).sum()
    return err, cnt


def write(args):
    split, rel, variants, preds, chosen, *method = args               # chosen: list of (v, a, b) per chunk
    tgt, valid, pers, seas, V = load_cube((split, rel, variants, preds))
    out = np.concatenate([blend(V, pers, seas, v, a, b, slice(k * CHUNK, (k + 1) * CHUNK))
                          for k, (v, a, b) in enumerate(chosen)], -1)
    f = paths(split, method[0] if method else "blend_oof", rel, preds)
    f.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(f, highresdynamic=out.astype(np.float16))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="seasonal_test_split")
    ap.add_argument("--variants", nargs="+", default=["forecast", "no_weather"])
    ap.add_argument("--preds", default=PREDS)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--anchor_only", action="store_true",
                    help="only write the seasonal-anchor baseline (a = 0, b = 1) as method seasonal_anchor")
    a = ap.parse_args()
    root = Path(a.preds, a.split, a.variants[0])
    rels = sorted(f"{p.parent.name}/{p.name}" for p in root.glob("*/*.npz"))
    if a.limit:                                    # debug: spread over tiles, so cross-fitting has folds
        rels = rels[:: max(1, len(rels) // a.limit)][: a.limit]
    if a.anchor_only:
        with Pool(a.workers) as pool:
            pool.map(write, [(a.split, r, [], a.preds, [(None, 0.0, 1.0)] * 7, "seasonal_anchor") for r in rels],
                     chunksize=4)
        print(f"wrote seasonal_anchor for {len(rels)} cubes", flush=True)
        return
    cmb = combos(a.variants, a.split.startswith("seasonal"))
    print(f"{a.split}: {len(rels)} cubes, variants {a.variants}, {len(cmb)} combinations per chunk", flush=True)
    with Pool(a.workers) as pool:
        res = pool.map(errors, [(a.split, r, a.variants, a.preds, cmb) for r in rels], chunksize=4)
    err = np.stack([r[0] for r in res]); cnt = np.stack([r[1] for r in res])            # (N, K, C), (N, K)
    tiles = sorted({r.split("/")[0] for r in rels})
    k = min(a.folds, len(tiles))
    assert k >= 2, f"cross-fitting needs cubes from >= 2 tiles, got {tiles}"
    fold = np.array([tiles.index(r.split("/")[0]) % k for r in rels])
    n_chunks = err.shape[1]
    choice = np.zeros((k, n_chunks), int)
    for f in range(k):
        tr = fold != f
        choice[f] = (err[tr].sum(0) / cnt[tr].sum(0)[:, None]).argmin(1)
    mae = lambda sel: float(sum(err[i, kk, sel[i][kk]] for i in range(len(rels)) for kk in range(n_chunks))
                            / cnt.sum())
    oof_sel = [choice[fold[i]] for i in range(len(rels))]
    ref = {v: mae([[cmb.index((v, 1.0, 0.0))] * n_chunks] * len(rels)) for v in a.variants}
    ref["persistence"] = mae([[cmb.index((None, 0.0, 0.0))] * n_chunks] * len(rels))
    summary = {"split": a.split, "n_cubes": len(rels), "folds": k, "variants": a.variants,
               "refl_mae_out_of_fold": mae(oof_sel), "refl_mae_reference": ref,
               "choices": {f"fold{f}": {"tiles": [t for t in tiles if tiles.index(t) % k == f],
                                        "per_chunk": [dict(zip(("variant", "a", "b"), cmb[c])) for c in choice[f]]}
                           for f in range(k)}}
    out = Path(a.preds, a.split, "blend_oof.json")
    json.dump(summary, open(out, "w"), indent=1)
    print(json.dumps({kk: v for kk, v in summary.items() if kk != "choices"}, indent=1), flush=True)
    for f in range(k):
        print(f"fold {f}: " + " | ".join(f"{cmb[c][0] or '-'} a={cmb[c][1]} b={cmb[c][2]}" for c in choice[f]))
    with Pool(a.workers) as pool:
        pool.map(write, [(a.split, r, a.variants, a.preds, [cmb[c] for c in oof_sel[i]]) for i, r in enumerate(rels)],
                 chunksize=4)
    print(f"wrote {len(rels)} blended cubes -> {Path(a.preds, a.split, 'blend_oof')}; choices -> {out}", flush=True)


if __name__ == "__main__":
    main()
