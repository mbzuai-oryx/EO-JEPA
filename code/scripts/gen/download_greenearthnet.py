"""Download GreenEarthNet (Benson et al., 2024; EarthNet2021x minicubes, CC-BY-NC-SA) from the public MPI-BGC S3,
as earthnet.download_v2 does, but resumable (skips files already present with the right size) and parallel.
Layout: <out>/<split>/<subdir>/<file>.nc. Also fetches the released baseline weights (Zenodo 10793870, MIT)."""
from __future__ import annotations

import argparse
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import s3fs

SPLITS = ["val_chopped", "train", "ood-t_chopped", "ood-s_chopped", "ood-st_chopped", "iid_chopped"]
WEIGHTS = "https://zenodo.org/records/10793870/files/model_weights.zip"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/nfs-stor/diaa.abuhani/eojepa/data/greenearthnet")
    ap.add_argument("--splits", nargs="+", default=SPLITS)
    ap.add_argument("--threads", type=int, default=16)
    a = ap.parse_args()
    out = Path(a.out)
    s3 = s3fs.S3FileSystem(anon=True, client_kwargs={"endpoint_url": "https://s3.bgc-jena.mpg.de:9000"})
    w = out.parent / "greenearthnet_weights" / "model_weights.zip"
    w.parent.mkdir(parents=True, exist_ok=True)
    # Zenodo is slow (~0.3 MB/s): fetch the weights in the background (resumable) while the dataset downloads
    wproc = subprocess.Popen(["curl", "-sSL", "-C", "-", "--retry", "5", "-o", str(w), WEIGHTS])
    for split in a.splits:
        files = s3.find(f"earthnet/earthnet2021x/{split}", detail=True)
        todo = []
        for key, info in files.items():
            dst = out / split / "/".join(key.split("/")[3:])
            if not (dst.exists() and dst.stat().st_size == info["size"]):
                todo.append((key, dst))
        print(f"{split}: {len(files)} files, {sum(v['size'] for v in files.values()) / 1e9:.1f} GB, {len(todo)} to fetch",
              flush=True)

        def get(kd):
            key, dst = kd
            dst.parent.mkdir(parents=True, exist_ok=True)
            tmp = dst.with_suffix(dst.suffix + ".part")
            s3.get(key, str(tmp))
            tmp.rename(dst)

        with ThreadPoolExecutor(a.threads) as ex:
            for k, _ in enumerate(ex.map(get, todo)):
                if k % 1000 == 0:
                    print(f"  {split} {k}/{len(todo)}", flush=True)
        print(f"{split} done", flush=True)
    rc = wproc.wait()
    print(f"weights: rc {rc}, {w.stat().st_size / 1e9:.2f} GB", flush=True)


if __name__ == "__main__":
    main()
