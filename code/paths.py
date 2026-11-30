"""/l -> /nfs-stor migration (2026-10-20/21): /l/users/diaa.abuhani went offline and its contents were copied to
/nfs-stor/diaa.abuhani with the same layout. Code and configs were switched by text replacement; this helper rewrites
the absolute paths stored *inside* checkpoints and saved configs (e.g. cfg["data"]["root"], stage1_ckpt).
Active only once the copy is complete (marker file) or /l is gone, so jobs started before the switch keep /l."""
from __future__ import annotations

import os
from pathlib import Path

OLD, NEW = "/l/users/diaa.abuhani", "/nfs-stor/diaa.abuhani"
MARKER = Path(NEW) / "eojepa" / ".MIGRATED_FROM_L"


def active() -> bool:
    return MARKER.exists() or not os.path.isdir(OLD)


PORT = os.environ.get("EOJ_ROOT")              # other clusters (cluster/README.md): data root replacing CSCC's
CSCC = "/nfs-stor/diaa.abuhani/eojepa"
# checkpoints trained on another cluster store that cluster's data root; $EOJ_SRC_ROOT (":"-separated) maps it to CSCC's
SRC = [r.rstrip("/") for r in os.environ.get("EOJ_SRC_ROOT", "").split(":") if r]


def remap(x):
    """Recursively replace the /l prefix by the /nfs-stor one in strings / Paths inside dicts, lists and tuples
    (and the CSCC root by $EOJ_ROOT, other clusters' roots in $EOJ_SRC_ROOT by the CSCC root, when set)."""
    if not active() and not PORT and not SRC:
        return x
    if isinstance(x, str):
        x = x.replace(OLD, NEW)
        for r in SRC:
            x = x.replace(r, CSCC)
        return x.replace(CSCC, PORT.rstrip("/")) if PORT else x
    if isinstance(x, Path):
        return Path(remap(str(x)))
    if isinstance(x, dict):
        return {k: remap(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return type(x)(remap(v) for v in x)
    return x
