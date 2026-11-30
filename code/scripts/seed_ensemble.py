"""Mean of several EarthNet2021 forecast directories (e.g. independently trained world-model seeds).

python scripts/seed_ensemble.py --split iid_test_split --out preds/seedens_aligned \
    --members preds/readout_hybrid_aligned preds/ens_hybrid_aligned_s1 [--method forecast]
Reads <member>/<split>/<method>/<tile>/<cube>.npz (highresdynamic, H x W x 4 x T), writes their mean to
<out>/<split>/<method>/...; score with scripts/score_ens.py --preds <out>.
"""
from __future__ import annotations

import argparse
from multiprocessing import Pool
from pathlib import Path

import numpy as np


def mean_one(args):
    rel, members, split, method, out = args
    x = [np.load(Path(m, split, method, rel))["highresdynamic"].astype(np.float32) for m in members]
    f = Path(out, split, method, rel)
    f.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(f, highresdynamic=np.mean(x, 0).astype(np.float16))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True)
    ap.add_argument("--members", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--method", default="forecast")
    ap.add_argument("--workers", type=int, default=32)
    a = ap.parse_args()
    sets = [{f"{p.parent.name}/{p.name}" for p in Path(m, a.split, a.method).glob("*/*.npz")} for m in a.members]
    rels = sorted(set.intersection(*sets))
    assert all(len(s) == len(rels) for s in sets), f"members disagree on cubes: {[len(s) for s in sets]}"
    with Pool(a.workers) as pool:
        pool.map(mean_one, [(r, a.members, a.split, a.method, a.out) for r in rels], chunksize=16)
    print(f"{a.split}: averaged {len(a.members)} members over {len(rels)} cubes -> {a.out}", flush=True)


if __name__ == "__main__":
    main()
