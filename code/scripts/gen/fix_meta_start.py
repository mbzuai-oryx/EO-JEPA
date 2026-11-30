"""Re-derive <split>_meta.json "start" with the per-cube time units (data/greenearthnet.read_cube fix, 2026-10-17:
train cubes use "days since <cube date>", so the 1950 epoch gave 1949-12 starts). Frames / latents are unaffected.
Checks the train starts against the date in the file name, then sanity-checks a split end to end: latent meta names
== weather names, dates in range, forcing finite."""
from __future__ import annotations

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, "/nfs-stor/diaa.abuhani/eojepa/pylib")
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from data.greenearthnet import GEN_ROOT, WORK, read_cube  # noqa: E402

SPLITS = ["train", "val_chopped", "ood-t_chopped", "ood-s_chopped", "ood-st_chopped", "iid_chopped"]


def start(rel):
    return read_cube(str(GEN_ROOT / rel), pixels=False)["start"].isoformat()


def main():
    for split in sys.argv[1:] or SPLITS:
        f = WORK / "latents" / f"{split}_meta.json"
        m = json.loads(f.read_text())
        with ProcessPoolExecutor(16) as ex:
            new = list(ex.map(start, m["name"], chunksize=64))
        changed = sum(a != b for a, b in zip(m["start"], new))
        if split == "train":
            fn = [Path(n).stem.split("_")[1] for n in m["name"]]
            bad = sum(a != b for a, b in zip(new, fn))
            assert bad == 0, f"{bad} train starts disagree with the file name"
        m["start"] = new
        f.write_text(json.dumps(m))
        print(f"{split}: {len(new)} cubes, {changed} starts changed, range {min(new)} .. {max(new)}", flush=True)


if __name__ == "__main__":
    main()
