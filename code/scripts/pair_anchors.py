"""Prior-year anchors: for every frame of a cube, the same pixel window observed at the same time of year in another
year. EarthNet2021 train cubes repeat pixel windows at other dates (the leakage audit's positive control found 3,135
same-window train pairs), so a cube's seasonal reference can be read from its partners' precomputed EO-VAE tokens
(vae_latents/ft/train.npy) without new data.

For query frame t (date d) the anchor is the partner frame t' (date d') of the same tile + pixel window with
  |d - d'| >= 300 days (another seasonal cycle), circular day-of-year distance <= WIN days, clear-token fraction >= MIN_CLEAR,
choosing the clearest, then the closest in day of year, then a prior year (d' < d).
  train          pool = the other train cubes of the window, any other year (a climatological prior at training time)
  <test split>   pool = train cubes, only frames dated before the end of the test cube's context (no target-period data)
  --bench extreme|seasonal   the EO-WM benchmark windows (eval/windows.py), keyed by window uid, same rule as a test
                 split (window dates; pool frames dated <= the window's last context frame) -> anchors/<bench>_windows.npz

Writes anchors/<split>.npz: names (N,), row (N, 30) int32 row in train.npy (-1: none), frame (N, 30) int8,
ok (N, 30, 32) uint8 packed clear-token bits of the anchor frame, dday (N, 30) int16 (d - d'), and anchors/<split>.json
with coverage statistics. Token validity of every train frame is cached in anchors/train_tokens.npz."""
from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data.cubes import N_CTX, N_FRAMES, cube_name, frame_day, list_cubes  # noqa: E402
from data.earthnet2021 import invalid_mask  # noqa: E402
from models.masking import token_valid  # noqa: E402

R = Path("/nfs-stor/diaa.abuhani/eojepa")
VAE = R / "vae_latents/ft"
OUT = R / "anchors"
WIN, MIN_CLEAR, MIN_GAP = 15, 0.25, 300


def key_dates(path: str):
    """(tile, pixel window) and the ordinal date of each of the 30 frames."""
    parts = cube_name(path)[:-4].split("_")
    start = dt.date.fromisoformat(parts[1])
    return (parts[0], *parts[3:7]), np.array([(start + dt.timedelta(days=frame_day(i))).toordinal()
                                              for i in range(N_FRAMES)])


def train_tokens(path: str) -> np.ndarray:
    """(30, 256) clear tokens (>= 50% clear pixels per 8 x 8 patch, the training rule) of a train cube."""
    torch.set_num_threads(1)
    valid = ~invalid_mask(np.load(path)["highresdynamic"])                    # (H, W, T)
    v = torch.from_numpy(np.ascontiguousarray(valid.transpose(2, 0, 1)))[None]
    return token_valid(v, tubelet=1, min_frac=0.5).view(N_FRAMES, 256).numpy()


def doy(o: np.ndarray) -> np.ndarray:
    return np.array([dt.date.fromordinal(int(x)).timetuple().tm_yday for x in np.ravel(o)]).reshape(np.shape(o))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="train")
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--bench", default="", choices=["", "extreme", "seasonal"])
    a = ap.parse_args()
    OUT.mkdir(exist_ok=True)

    names = [str(n) for n in np.load(VAE / "train_names.npy")]
    row = {n: i for i, n in enumerate(names)}
    tr = [p for p in list_cubes("train") if Path(p).stem in row]
    cache = OUT / "train_tokens.npz"
    if cache.exists():
        c = np.load(cache)
        ok = np.unpackbits(c["ok"], axis=-1)[..., :256].astype(bool)
        assert list(c["names"]) == [Path(p).stem for p in tr]
    else:
        with ProcessPoolExecutor(a.workers) as ex:
            ok = np.stack(list(ex.map(train_tokens, tr, chunksize=16)))          # (N, 30, 256)
        np.savez(cache, names=np.array([Path(p).stem for p in tr]), ok=np.packbits(ok, axis=-1))
        print(f"token validity of {len(tr)} train cubes -> {cache}", flush=True)
    clear = ok.mean(-1)                                                         # (N, 30)
    kd = [key_dates(p) for p in tr]
    tdates = np.stack([d for _, d in kd])
    tdoy = doy(tdates)
    groups = {}
    for i, (k, _) in enumerate(kd):
        groups.setdefault(k, []).append(i)

    test = a.split != "train" or bool(a.bench)
    partners = {}
    if a.bench:                                     # benchmark windows: names = uids, dates = the window's own dates
        from eval.windows import CSV, load_windows, window_path
        import pandas as pd
        wins = load_windows(a.bench)
        qs = [window_path(w) for w in wins]
        qnames = [w["uid"] for w in wins]
        if a.bench == "seasonal":                   # the other window(s) of each window's pair, as date spans
            span = {w["uid"]: key_dates(window_path(w))[1] for w in wins}
            for r in pd.read_csv(CSV["seasonal"]).itertuples():
                partners.setdefault(r.window_uid_a, []).append(span[r.window_uid_b])
                partners.setdefault(r.window_uid_b, []).append(span[r.window_uid_a])
    else:
        qs = list_cubes(a.split) if test else tr
        qnames = [Path(p).stem for p in qs]
    out_row = np.full((len(qs), N_FRAMES), -1, np.int32)
    out_frame = np.zeros((len(qs), N_FRAMES), np.int8)
    out_ok = np.zeros((len(qs), N_FRAMES, 32), np.uint8)
    out_dday = np.zeros((len(qs), N_FRAMES), np.int16)
    for q, p in enumerate(qs):
        k, d = key_dates(p)
        cand = [j for j in groups.get(k, []) if test or j != q]
        if not cand:
            continue
        cand = np.array(cand)
        cd, cdoy, ccl = tdates[cand], tdoy[cand], clear[cand]                  # (C, 30)
        limit = d[N_CTX - 1] if test else None                                  # test: up to the last context frame
        for t in range(N_FRAMES):
            gap = d[t] - cd
            circ = np.abs(doy(d[t]) - cdoy)
            circ = np.minimum(circ, 365 - circ)
            m = (np.abs(gap) >= MIN_GAP) & (circ <= WIN) & (ccl >= MIN_CLEAR)
            if limit is not None:
                m &= cd <= limit
            if not m.any():
                continue
            score = np.where(m, ccl - 0.01 * circ + 0.001 * (gap > 0), -np.inf)
            ci, ct = np.unravel_index(np.argmax(score), score.shape)
            j = cand[ci]
            out_row[q, t] = row[Path(tr[j]).stem]
            out_frame[q, t] = ct
            out_ok[q, t] = np.packbits(ok[j, ct])
            out_dday[q, t] = gap[ci, ct]
    has = out_row >= 0
    qdates = np.stack([key_dates(p)[1] for p in qs])
    adate = qdates - out_dday                                                   # ordinal date of each anchor frame
    st = {"split": a.bench + "_windows" if a.bench else a.split, "n_cubes": len(qs), "frac_cubes_any_anchor": float(has.any(1).mean()),
          "frac_cubes_all_frames": float(has.all(1).mean()), "frac_frames_with_anchor": float(has.mean()),
          "frac_anchor_prior_year": float((out_dday[has] > 0).mean()) if has.any() else 0.0,
          "mean_anchor_clear_frac": float(np.unpackbits(out_ok[has], axis=-1)[:, :256].mean()) if has.any() else 0.0,
          "median_abs_gap_days": float(np.median(np.abs(out_dday[has]))) if has.any() else None,
          "window_groups_with_partner": int(sum(len(g) > 1 for g in groups.values())), "window_groups": len(groups)}
    if test:
        st["frac_target_frames_with_anchor"] = float(has[:, N_CTX:].mean())
        # leakage audit: anchors dated after the query frame, or after the end of the query's context (must be 0)
        st["frac_anchor_later_than_frame"] = float((out_dday[has] < 0).mean()) if has.any() else 0.0
        st["frac_anchor_after_context_end"] = float((adate[has] > np.broadcast_to(qdates[:, N_CTX - 1:N_CTX], has.shape)[has]).mean()) if has.any() else 0.0
        st["frac_windows_any_anchor_later_than_window_start"] = float(((adate > qdates[:, :1]) & has).any(1).mean())
    if partners:                                    # seasonal pairs: anchor frames inside the other window's dates
        ov = np.zeros_like(has)
        for q, n in enumerate(qnames):
            for d in partners.get(n, []):
                ov[q] |= has[q] & (adate[q] >= d[0]) & (adate[q] <= d[-1])
        st["frac_anchored_frames_in_pair_partner_window"] = float(ov[has].mean()) if has.any() else 0.0
        st["frac_windows_any_anchor_in_pair_partner_window"] = float(ov.any(1).mean())
        st["frac_anchored_windows_any_anchor_in_pair_partner_window"] = float(ov.any(1)[has.any(1)].mean()) if has.any() else 0.0
    tag = f"{a.bench}_windows" if a.bench else a.split
    np.savez(OUT / f"{tag}.npz", names=np.array(qnames), row=out_row, frame=out_frame, ok=out_ok, dday=out_dday)
    json.dump(st, open(OUT / f"{tag}.json", "w"), indent=1)
    print(json.dumps(st, indent=1), flush=True)


if __name__ == "__main__":
    main()
