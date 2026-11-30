"""Download the released EO-JEPA weights and the third-party weights they need into the data-root layout the code
expects ($EOJ_ROOT, see README.md):

  runs/stage2_ac_hybrid_frozen/best.pt   EO-JEPA predictor (hf: Diaa241/EO-JEPA eo_jepa_predictor.pt)
  runs/decoder_align/best.pt             EO-VAE, decoder aligned to the predictor (eovae_aligned.pt)
  runs/eovae_ft/best.pt                  EO-VAE fine-tuned on EarthNet2021, frozen decoder (eovae_finetuned.pt)
  weights/dofa/DOFA_ViT_base_e100.pth    DOFA ViT-B/16 (hf: earthflow/DOFA, CC-BY-4.0; not redistributed by us)
  weights/eo-vae/{eo-vae.ckpt, model_config.yaml}   EO-VAE base weights + config (hf: nilsleh/eo-vae, Apache-2.0)

python scripts/download_weights.py --root /path/to/data      (existing files are kept unless --force)
"""
from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path

from huggingface_hub import hf_hub_download

FILES = [
    ("Diaa241/EO-JEPA", "eo_jepa_predictor.pt", "runs/stage2_ac_hybrid_frozen/best.pt"),
    ("Diaa241/EO-JEPA", "eovae_aligned.pt", "runs/decoder_align/best.pt"),
    ("Diaa241/EO-JEPA", "eovae_finetuned.pt", "runs/eovae_ft/best.pt"),
    ("earthflow/DOFA", "DOFA_ViT_base_e100.pth", "weights/dofa/DOFA_ViT_base_e100.pth"),
    ("nilsleh/eo-vae", "eo-vae.ckpt", "weights/eo-vae/eo-vae.ckpt"),
    ("nilsleh/eo-vae", "model_config.yaml", "weights/eo-vae/model_config.yaml"),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.environ.get("EOJ_ROOT"), help="data root (default: $EOJ_ROOT)")
    ap.add_argument("--force", action="store_true", help="overwrite existing files")
    a = ap.parse_args()
    if not a.root:
        ap.error("give --root or set EOJ_ROOT")
    root = Path(a.root)
    for repo, name, rel in FILES:
        dst = root / rel
        if dst.exists() and not a.force:
            print(f"keep      {dst}")
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        src = hf_hub_download(repo_id=repo, filename=name)
        shutil.copyfile(src, dst)
        print(f"download  {repo}/{name} -> {dst}")


if __name__ == "__main__":
    main()
