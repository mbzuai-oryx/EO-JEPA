"""Download the original EarthNet2021 (.npz minicubes) from GWDG ownCloud.

483 GB compressed across 476 tarballs (train/iid/ood/extreme/seasonal). Uses the
toolkit's own link + SHA256 table, but fetches several tarballs concurrently and
streams each one: download -> verify SHA -> extract -> delete tarball.

Resumable: a tarball is recorded in <out>/.done/<name> only after extraction
succeeds, so a job that hits walltime can simply be resubmitted.
"""
from __future__ import annotations

import argparse
import hashlib
import sys
import tarfile
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, "/home/diaa.abuhani/geojepa/_diag/en/earthnet-0.3.11/earthnet")
from download_links import DOWNLOAD_LINKS  # noqa: E402

SPLITS = ["train", "iid", "ood", "extreme", "seasonal"]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(64 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(name, url, sha, out: Path, tmpdir: Path):
    done = out / ".done" / name
    if done.exists():
        return name, "skip", 0
    tmp = tmpdir / (name + ".part")
    for attempt in range(1, 6):
        try:
            with urllib.request.urlopen(url, timeout=300) as r, open(tmp, "wb") as f:
                while chunk := r.read(8 << 20):
                    f.write(chunk)
            if sha256(tmp) != sha:
                raise IOError("SHA256 mismatch")
            break
        except Exception as e:
            print(f"  {name}: attempt {attempt} failed: {e}", flush=True)
            tmp.unlink(missing_ok=True)
            time.sleep(30 * attempt)
    else:
        return name, "FAILED", 0
    size = tmp.stat().st_size
    with tarfile.open(tmp, "r:gz") as tar:
        tar.extractall(out)
    tmp.unlink()
    done.touch()
    return name, "ok", size


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/nfs-stor/diaa.abuhani/eojepa/data/earthnet2021")
    ap.add_argument("--splits", nargs="+", default=SPLITS)
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    out = Path(args.out)
    (out / ".done").mkdir(parents=True, exist_ok=True)
    tmpdir = out / ".tmp"
    tmpdir.mkdir(exist_ok=True)

    failed = []
    for split in args.splits:
        items = DOWNLOAD_LINKS[split]
        print(f"\n===== {split}: {len(items)} tarballs =====", flush=True)
        t0, nbytes, n = time.time(), 0, 0
        with ThreadPoolExecutor(args.workers) as ex:
            futs = [ex.submit(fetch, nm, u, s, out, tmpdir) for nm, u, s in items]
            for fu in as_completed(futs):
                name, status, size = fu.result()
                n += 1
                nbytes += size
                if status == "FAILED":
                    failed.append(name)
                rate = nbytes / 1e6 / max(time.time() - t0, 1)
                print(f"  [{n}/{len(items)}] {name} {status}  ({rate:.0f} MB/s)", flush=True)
    print("\nFAILED:", failed if failed else "none", flush=True)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
