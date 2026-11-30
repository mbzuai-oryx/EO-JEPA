"""Phase 0 follow-up: do EO-WM benchmark windows at a training location also overlap a training cube in time?
And Tessera coverage per embedding year. Read-only."""
import sys, datetime as dt, json
from collections import defaultdict
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data.cubes import train_val_split
from eval.windows import load_windows

L = Path("/nfs-stor/diaa.abuhani/eojepa")
tr, val = train_val_split(str(L / "data/earthnet2021"), 0.02)
key = lambda n: "_".join(n.split("_")[:1] + n.split("_")[3:7])
span = lambda n: (dt.date.fromisoformat(n.split("_")[1]), dt.date.fromisoformat(n.split("_")[2]))
loc = defaultdict(list)
for p in tr + val:
    n = Path(p).stem
    loc[key(n)].append((*span(n), n))
res, full = {}, {}
for bench in ("extreme", "seasonal"):
    wins = load_windows(bench)
    same = ov = 0; ex = []
    for w in wins:
        k = key(w["cube"])
        if k not in loc:
            continue
        same += 1
        s, e = span(w["cube"])
        hits = [n for a, b, n in loc[k] if a <= e and s <= b]
        if hits:
            ov += 1; ex.append((w["cube"], hits[:2]))
    res[bench] = {"same_location": same, "time_overlap_with_train": ov, "examples": ex[:5]}
    full[f"{bench}_overlapping_windows"] = [c for c, _ in ex]
for f in ["tessera_train_y-1.npz", "tessera_iid_test_split_y-1.npz", "tessera_ood_test_split_y-1.npz",
          "tessera_extreme_windows_y-1.npz", "tessera_seasonal_windows_y-1.npz"]:
    z = np.load(L / "tessera" / f)
    v = z["valid"].reshape(len(z["valid"]), -1).astype(np.float32).mean(1)
    res[f] = {int(y): {"n": int((z["year"] == y).sum()), "covered_gt50pct": round(float((v[z["year"] == y] > 0.5).mean()), 3)}
              for y in np.unique(z["year"])}
print(json.dumps(res, indent=1, default=str))
Path("/home/diaa.abuhani/eojepa/results/experiments/audit/overlap.json").write_text(json.dumps(res, indent=1, default=str))
Path("/home/diaa.abuhani/eojepa/results/experiments/audit/overlap_full.json").write_text(json.dumps(full))
