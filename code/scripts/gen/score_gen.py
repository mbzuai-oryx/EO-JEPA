"""Official GreenEarthNet scoring (vendored eval.py, github.com/vitusbenson/greenearthnet a032963, MIT) of one
prediction directory per split: per-cube parquet scores + summary metrics JSON (R2, RMSE, NSE, |bias|, per land
cover, per 25-day horizon; outperformance vs climatology when --compare_dir is given). Runs in the baseline env.
  score_gen.py <pred_root> <score_root> [--splits ...] [--compare_root <climatology score root>]
pred_root/<split>/<season>/<cube>.nc  ->  score_root/<split>/scores_en21x_*.parquet + score_root/<split>/summary.json"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, "/home/diaa.abuhani/eojepa_third_party/greenearthnet")
from eval import score_over_dataset, summarize_scores  # noqa: E402

GEN = Path("/nfs-stor/diaa.abuhani/eojepa/data/greenearthnet")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pred_root")
    ap.add_argument("score_root")
    ap.add_argument("--splits", nargs="+", default=["val_chopped", "ood-t_chopped", "ood-s_chopped", "ood-st_chopped"])
    ap.add_argument("--compare_root", default="")
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    for s in a.splits:
        pd_, sd = Path(a.pred_root) / s, Path(a.score_root) / s
        if not pd_.exists():
            print(f"{s}: no predictions, skipped", flush=True)
            continue
        if not list(sd.glob("scores_en21x_*.parquet")):
            score_over_dataset(GEN / s, pd_, sd, verbose=False, num_workers=a.workers)
        cmp = Path(a.compare_root) / s if a.compare_root else None
        m = summarize_scores(sd, compare_dir=cmp if cmp and cmp.exists() else None, verbose=False)
        m = {k: float(v) for k, v in m.items()}
        (sd / "summary.json").write_text(json.dumps(m, indent=1))
        print(s, {k: round(m[k], 4) for k in ("R2", "rmse", "nse", "biasabs") if k in m}, flush=True)


if __name__ == "__main__":
    main()
