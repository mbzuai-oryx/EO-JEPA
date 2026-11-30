"""Phase 0 audit for the paper revision (read-only; run on a compute node, /l is not mounted on the login node).

Writes results/experiments/audit/audit.json and prints a summary:
  1. provenance  headline numbers with the checkpoint step / config hash of the run that produced them
  4. hygiene     overlap between the cubes used for training (predictor, EO-VAE fine-tune, decoder alignment) and
                 the EarthNet2021 test tracks / EO-WM benchmark windows (same cube, same tile + location)
  3. tessera     which Tessera year each split / benchmark window received, and coverage
  5. PDC         the seasonal PDC of every evaluated variant, with its source file
"""
from __future__ import annotations

import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data.cubes import cube_name, list_cubes, parse_name, train_val_split  # noqa: E402
from eval.windows import load_windows  # noqa: E402

L = Path("/nfs-stor/diaa.abuhani/eojepa")
EN21 = L / "data" / "earthnet2021"
OUT = Path("/home/diaa.abuhani/eojepa/results/experiments/audit")


def ckpt_info(p):
    s = torch.load(p, map_location="cpu", weights_only=False)
    cfg = s.get("cfg", {})
    return {"path": str(p), "step": s.get("step"), "best": s.get("best"),
            "cfg_sha1": hashlib.sha1(json.dumps(cfg, sort_keys=True, default=str).encode()).hexdigest()[:12],
            "file_sha1_head": hashlib.sha1(open(p, "rb").read(1 << 20)).hexdigest()[:12]}


def jget(p, *k):
    try:
        d = json.load(open(p))
        for x in k:
            d = d[x]
        return d
    except Exception as e:
        return f"missing ({type(e).__name__})"


def provenance():
    out = {"checkpoints": {}}
    for name, p in {"hybrid_frozen (step 29000)": L / "runs/stage2_ac_hybrid_frozen/best.pt",
                    "hybrid_flow (step 10000)": L / "runs/stage2_ac_hybrid_flow/best.pt",
                    "decoder_align": L / "runs/decoder_align/best.pt",
                    "eovae_ft": L / "runs/eovae_ft/best.pt"}.items():
        out["checkpoints"][name] = ckpt_info(p) if p.exists() else "missing"
    keys = ("ENS", "ndvi_mae", "pixel_mae", "trough_ndvi_mae", "drop_amplitude_error")
    skeys = ("ENS", "per_window_ndvi_mae", "per_window_pixel_mae", "DRR_mean", "DHR", "PDC_spearman")
    rows = {}
    for label, d, m in [("EO-WM rows, hybrid_frozen ckpt + aligned decoder", "ens_hybrid_aligned", "forecast"),
                        ("EO-WM rows, hybrid_frozen ckpt + aligned decoder, w=0.5", "ens_hybrid_aligned", "cfg_0.50"),
                        ("EO-WM rows, hybrid_frozen ckpt + frozen decoder", "ens_hybrid_frozen", "forecast"),
                        ("EO-WM rows, FLOW ckpt deterministic head + aligned decoder", "flow_hybrid_aligned", "forecast")]:
        rows[label] = {"extreme": {k: jget(L / "eval" / d / "extreme_summer" / f"{m}.json", "overall", k) for k in keys},
                       "seasonal": {k: jget(L / "eval" / d / "seasonal_pairs" / f"{m}.json", "overall", k)
                                    for k in skeys},
                       "source": str(L / "eval" / d)}
    for label, d, m in [("EN21, hybrid_frozen ckpt + aligned decoder", "readout_hybrid_aligned", "forecast"),
                        ("EN21, hybrid_frozen ckpt + frozen decoder", "readout_hybrid_frozen", "forecast")]:
        rows[label] = {sp: jget(L / "preds" / d / sp / f"{m}_ens.json") for sp in ("iid_test_split", "ood_test_split")}
        rows[label]["source"] = str(L / "preds" / d)
    rows["PASTIS (hybrid_frozen ckpt, no decoder)"] = {
        "summary": jget(L / "eval/pastis/stage2_ac_hybrid_frozen_2019-03-01.json", "summary"),
        "ckpt_logged": jget(L / "eval/pastis/stage2_ac_hybrid_frozen_2019-03-01.json", "ckpt")}
    out["numbers"] = rows
    return out


def hygiene():
    tr, val = train_val_split(str(EN21), 0.02)
    train_names = {Path(p).stem for p in tr} | {Path(p).stem for p in val}
    key = lambda n: "_".join(n.split("_")[:1] + n.split("_")[3:7])          # tile + hr pixel box (location)
    train_locs = {key(n) for n in train_names}
    train_tiles = Counter(n.split("_")[0] for n in train_names)
    res = {"n_train_cubes": len(tr), "n_val_cubes": len(val), "val_rule": "md5(cube name) < 2% (random by cube)"}
    for split in ("iid_test_split", "ood_test_split"):
        names = {cube_name(p)[:-4] for p in list_cubes(split, str(EN21))}
        res[split] = {"n": len(names), "same_cube_as_train": len(names & train_names),
                      "same_location_as_train": sum(key(n) in train_locs for n in names),
                      "tiles_shared_with_train": len({n.split('_')[0] for n in names} & set(train_tiles))}
    for bench in ("extreme", "seasonal"):
        wins = load_windows(bench)
        cubes = {w["cube"] for w in wins}
        res[f"{bench}_windows"] = {"n_windows": len(wins), "n_cubes": len(cubes),
                                   "same_cube_as_train": len(cubes & train_names),
                                   "same_location_as_train": sum(key(c) in train_locs for c in cubes),
                                   "tiles_shared_with_train": len({c.split('_')[0] for c in cubes} & set(train_tiles)),
                                   "years": dict(Counter(parse_name(c + ".npz")["start"].year for c in cubes))}
    ft = L / "forecast_tokens/hybrid_frozen"
    for s in ("train", "val"):
        f = ft / f"{s}_names.npy"
        if f.exists():
            n = set(np.load(f).tolist())
            res[f"decoder_align_{s}_tokens"] = {"n": len(n), "all_in_en21_train": n <= train_names}
    res["pastis_used_in_training"] = "no: PASTIS files are read only by eval_pastis.py / build_pastis.py"
    return res


def tessera():
    t = {}
    for f in sorted((L / "tessera").glob("tessera_*.npz")):
        z = np.load(f)
        yrs = z["year"] if "year" in z.files else None
        v = z["valid"].reshape(len(z["valid"]), -1).astype(np.float32).mean(1)
        t[f.name] = {"n": int(len(v)), "years": dict(Counter(int(y) for y in yrs)) if yrs is not None else "n/a",
                     "covered_gt50pct": float((v > 0.5).mean())}
    f = L / "pastis/tessera_pastis_2018.npz"
    if f.exists():
        v = np.load(f)["valid"].reshape(-1, 256).astype(np.float32).mean(1)
        t[f.name] = {"n": int(len(v)), "years": {"2018": int(len(v))}, "covered_gt50pct": float((v > 0.5).mean())}
    return t


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    res = {"provenance": provenance(), "hygiene": hygiene(), "tessera": tessera()}
    (OUT / "audit.json").write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps(res, indent=1, default=str))


if __name__ == "__main__":
    main()
