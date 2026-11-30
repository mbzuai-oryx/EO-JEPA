"""Leakage audit of the prior-year anchors used at evaluation (scripts/pair_anchors.py outputs), read-only.

For every evaluation set (EN21 IID / OOD test cubes, EO-WM extreme-summer and seasonal-pair windows) and every query
frame with an anchor, the anchor's date and location are re-derived from the train cube it points to (row -> train
cube name -> frame date), independently of the stored day offsets, and checked:
  - same tile + pixel window as the query (the anchor is the same ground)
  - anchor date vs the query frame, the query window's start and its last context frame (10th frame)
  - seasonal pairs: anchor frames dated inside the other window of the query's own pair (and whether the anchor's
    train cube overlaps that window at all)
Writes results/experiments/leakage/anchor_audit.json.
"""
from __future__ import annotations

import datetime as dt
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data.cubes import N_CTX, N_FRAMES, cube_name, frame_day  # noqa: E402
from eval.windows import CSV, load_windows, window_path  # noqa: E402

R = Path("/nfs-stor/diaa.abuhani/eojepa")
ANC, VAE = R / "anchors", R / "vae_latents/ft"
OUT = Path(__file__).resolve().parents[2] / "results/experiments/leakage"


def key_dates(path: str):
    parts = cube_name(path)[:-4].split("_")
    start = dt.date.fromisoformat(parts[1])
    return (parts[0], *parts[3:7]), np.array([(start + dt.timedelta(days=frame_day(i))).toordinal()
                                              for i in range(N_FRAMES)])


def main():
    train = [str(n) for n in np.load(VAE / "train_names.npy")]
    tkey, tdate = zip(*[key_dates(n + ".npz") for n in train])
    tdate = np.stack(tdate)
    sets = {"iid_test_split": None, "ood_test_split": None, "extreme_windows": "extreme", "seasonal_windows": "seasonal"}
    res = {}
    for tag, bench in sets.items():
        f = ANC / f"{tag}.npz"
        if not f.exists():
            res[tag] = "missing"
            continue
        z = np.load(f)
        names = [str(n) for n in z["names"]]
        partners = {}
        if bench:
            wins = {w["uid"]: w for w in load_windows(bench)}
            q = [key_dates(window_path(wins[n])) for n in names]
            if bench == "seasonal":
                for r in pd.read_csv(CSV["seasonal"]).itertuples():
                    partners.setdefault(r.window_uid_a, []).append(r.window_uid_b)
                    partners.setdefault(r.window_uid_b, []).append(r.window_uid_a)
        else:
            q = [key_dates(n + ".npz") for n in names]
        row, frame = z["row"], z["frame"].astype(np.int64)
        has = row >= 0
        n_anch = int(has.sum())
        same_ground = later_frame = after_ctx = after_start = 0
        pair_frames = pair_win = pair_cube_overlap = 0
        gaps = []
        for i, (k, d) in enumerate(q):
            idx = np.flatnonzero(has[i])
            if not len(idx):
                continue
            rows = row[i, idx]
            ad = tdate[rows, frame[i, idx]]                                   # anchor dates from the train cube
            same_ground += sum(tkey[r] == k for r in rows)
            later_frame += int((ad > d[idx]).sum())
            after_ctx += int((ad > d[N_CTX - 1]).sum())
            after_start += int((ad > d[0]).sum())
            gaps += list(d[idx] - ad)
            if bench == "seasonal":
                hit = cube_hit = False
                for p in partners.get(names[i], []):
                    pd_ = key_dates(window_path(wins[p]))[1]
                    inside = (ad >= pd_[0]) & (ad <= pd_[-1])
                    pair_frames += int(inside.sum())
                    hit |= bool(inside.any())
                    cube_hit |= any(tdate[r, 0] <= pd_[-1] and tdate[r, -1] >= pd_[0] for r in set(rows))
                pair_win += hit
                pair_cube_overlap += cube_hit
        n_q, n_qa = len(names), int(has.any(1).sum())
        r = {"n_queries": n_q, "frac_queries_with_any_anchor": n_qa / n_q,
             "frac_frames_with_anchor": float(has.mean()), "frac_target_frames_with_anchor": float(has[:, N_CTX:].mean()),
             "n_anchored_frames": n_anch,
             "frac_anchors_same_ground": same_ground / max(n_anch, 1),
             "frac_anchors_later_than_query_frame": later_frame / max(n_anch, 1),
             "frac_anchors_after_window_start": after_start / max(n_anch, 1),
             "frac_anchors_after_last_context_frame": after_ctx / max(n_anch, 1),
             "frac_anchored_queries_from_later_year": 0.0,
             "median_gap_days": float(np.median(gaps)) if gaps else None, "min_gap_days": int(min(gaps)) if gaps else None}
        # "later year than the window": any anchor dated after the window's start
        later_q = 0
        for i, (k, d) in enumerate(q):
            idx = np.flatnonzero(has[i])
            if len(idx) and (tdate[row[i, idx], frame[i, idx]] > d[0]).any():
                later_q += 1
        r["frac_anchored_queries_from_later_year"] = later_q / max(n_qa, 1)
        if bench == "seasonal":
            r["frac_anchored_frames_in_pair_partner_window"] = pair_frames / max(n_anch, 1)
            r["frac_anchored_windows_with_anchor_in_partner_window"] = pair_win / max(n_qa, 1)
            r["frac_anchored_windows_whose_anchor_cube_overlaps_partner_window"] = pair_cube_overlap / max(n_qa, 1)
        res[tag] = r
        print(tag, json.dumps(r, indent=1), flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(OUT / "anchor_audit.json", "w"), indent=1)


if __name__ == "__main__":
    main()
