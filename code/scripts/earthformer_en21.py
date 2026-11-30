"""Reproduce Earthformer (Gao et al., NeurIPS 2022) on the EarthNet2021 IID / OOD test tracks with its public checkpoint,
writing predictions in the official toolkit format so they are scored by scripts/score_ens.py exactly like ours.

Code: github.com/amazon-science/earth-forecasting-transformer (Apache-2.0, commit 7732b03), cloned to
/home/diaa.abuhani/eojepa_third_party/earth-forecasting-transformer. Model = CuboidTransformerAuxModel built from the
script defaults (train_cuboid_earthnet.py get_model_config) merged with earthformer_earthnet_v1.yaml, as their training
script does; checkpoint earthformer_earthnet2021.pt. PyTorch Lightning is not needed for inference and is not imported.

Inputs replicate EarthNet2021TestDataset.process_raw_data_from_npz: context + target highresdynamic concatenated
(B, G, R, NIR, mask), NaN -> 0, clipped to [0, 1], THWC; highresstatic / mesostatic CHW; mesodynamic THWC (NaN -> 0);
the aux tensor is [highresstatic, mesodynamic, mesostatic] interpolated (nearest) to (30, 128, 128), exactly as in
CuboidEarthNet2021PLModule.forward. The model sees only the 10 context frames of highresdynamic (+ aux of all 30 steps,
as in the original EarthNet2021 "guided" setting); targets are never used for prediction.
Output: <out>/earthformer/<tile>/<cube>.npz with highresdynamic (128, 128, 4, 20) float16, B, G, R, NIR.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

EF = Path("/home/diaa.abuhani/eojepa_third_party/earth-forecasting-transformer")
sys.path.insert(0, "/nfs-stor/diaa.abuhani/eojepa/pylib_eovae")                 # einops, omegaconf
sys.path.insert(0, str(EF / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from einops import rearrange  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402
from earthformer.cuboid_transformer.cuboid_transformer_unet_dec import CuboidTransformerAuxModel  # noqa: E402

from data.cubes import cube_name, list_cubes, target_path  # noqa: E402

CFG = EF / "scripts/cuboid_transformer/earthnet_w_meso/earthformer_earthnet_v1.yaml"
CKPT_URL = "https://earthformer.s3.amazonaws.com/pretrained_checkpoints/earthformer_earthnet2021.pt"


def model_config():
    """get_model_config() of train_cuboid_earthnet.py (copied verbatim as a dict), merged with the v1 yaml."""
    d = dict(data_channels=4, input_shape=(10, 128, 128, 4), target_shape=(20, 128, 128, 4), base_units=64,
             block_units=None, scale_alpha=1.0, enc_depth=[1, 1], dec_depth=[1, 1], enc_use_inter_ffn=True,
             dec_use_inter_ffn=True, dec_hierarchical_pos_embed=True, downsample=2, downsample_type="patch_merge",
             upsample_type="upsample", num_global_vectors=8, use_dec_self_global=True, dec_self_update_global=True,
             use_dec_cross_global=True, use_global_vector_ffn=True, use_global_self_attn=False,
             separate_global_qkv=False, global_dim_ratio=1, self_pattern="axial", cross_self_pattern="axial",
             cross_pattern="cross_1x1", dec_cross_last_n_frames=None, attn_drop=0.1, proj_drop=0.1, ffn_drop=0.1,
             num_heads=4, ffn_activation="gelu", gated_ffn=False, norm_layer="layer_norm", padding_type="zeros",
             pos_embed_type="t+hw", use_relative_pos=True, self_attn_use_final_proj=True, checkpoint_level=2,
             initial_downsample_type="stack_conv", initial_downsample_activation="leaky",
             initial_downsample_stack_conv_num_layers=3, initial_downsample_stack_conv_dim_list=[4, 16, 64],
             initial_downsample_stack_conv_downscale_list=[3, 2, 2], initial_downsample_stack_conv_num_conv_list=[2, 2, 2],
             attn_linear_init_mode="0", ffn_linear_init_mode="0", conv_init_mode="0", down_up_linear_init_mode="0",
             norm_init_mode="0", auxiliary_channels=7, unet_dec_cross_mode="up")
    oc = OmegaConf.merge(OmegaConf.create({"model": d}), OmegaConf.load(CFG))
    return OmegaConf.to_container(oc.model)


def build_model(m):
    n = len(m["enc_depth"])
    pat = lambda p: [p] * n if isinstance(p, str) else list(p)
    return CuboidTransformerAuxModel(
        input_shape=m["input_shape"], target_shape=m["target_shape"], base_units=m["base_units"],
        block_units=m["block_units"], scale_alpha=m["scale_alpha"], enc_depth=m["enc_depth"], dec_depth=m["dec_depth"],
        enc_use_inter_ffn=m["enc_use_inter_ffn"], dec_use_inter_ffn=m["dec_use_inter_ffn"],
        dec_hierarchical_pos_embed=m["dec_hierarchical_pos_embed"], downsample=m["downsample"],
        downsample_type=m["downsample_type"], enc_attn_patterns=pat(m["self_pattern"]),
        dec_self_attn_patterns=pat(m["cross_self_pattern"]), dec_cross_attn_patterns=pat(m["cross_pattern"]),
        dec_cross_last_n_frames=m["dec_cross_last_n_frames"], num_heads=m["num_heads"], attn_drop=m["attn_drop"],
        proj_drop=m["proj_drop"], ffn_drop=m["ffn_drop"], upsample_type=m["upsample_type"],
        ffn_activation=m["ffn_activation"], gated_ffn=m["gated_ffn"], norm_layer=m["norm_layer"],
        num_global_vectors=m["num_global_vectors"], use_dec_self_global=m["use_dec_self_global"],
        dec_self_update_global=m["dec_self_update_global"], use_dec_cross_global=m["use_dec_cross_global"],
        use_global_vector_ffn=m["use_global_vector_ffn"], use_global_self_attn=m["use_global_self_attn"],
        separate_global_qkv=m["separate_global_qkv"], global_dim_ratio=m["global_dim_ratio"],
        initial_downsample_type=m["initial_downsample_type"],
        initial_downsample_activation=m["initial_downsample_activation"],
        initial_downsample_stack_conv_num_layers=m["initial_downsample_stack_conv_num_layers"],
        initial_downsample_stack_conv_dim_list=m["initial_downsample_stack_conv_dim_list"],
        initial_downsample_stack_conv_downscale_list=m["initial_downsample_stack_conv_downscale_list"],
        initial_downsample_stack_conv_num_conv_list=m["initial_downsample_stack_conv_num_conv_list"],
        padding_type=m["padding_type"], checkpoint_level=m["checkpoint_level"], pos_embed_type=m["pos_embed_type"],
        use_relative_pos=m["use_relative_pos"], self_attn_use_final_proj=m["self_attn_use_final_proj"],
        attn_linear_init_mode=m["attn_linear_init_mode"], ffn_linear_init_mode=m["ffn_linear_init_mode"],
        conv_init_mode=m["conv_init_mode"], down_up_linear_init_mode=m["down_up_linear_init_mode"],
        norm_init_mode=m["norm_init_mode"], auxiliary_channels=m["auxiliary_channels"],
        unet_dec_cross_mode=m["unet_dec_cross_mode"])


def load_sample(ctx_path):
    c, t = np.load(ctx_path), np.load(target_path(ctx_path))
    hrd = np.concatenate([c["highresdynamic"], t["highresdynamic"]], -1).astype(np.float32)       # (H, W, 5, 30)
    hrd = np.clip(np.nan_to_num(hrd, nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0)
    return {"highresdynamic": torch.from_numpy(rearrange(hrd, "h w c t -> t h w c")),
            "highresstatic": torch.from_numpy(rearrange(np.nan_to_num(c["highresstatic"].astype(np.float32)), "h w c -> c h w")),
            "mesodynamic": torch.from_numpy(rearrange(np.nan_to_num(c["mesodynamic"].astype(np.float32)), "h w c t -> t h w c")),
            "mesostatic": torch.from_numpy(rearrange(np.nan_to_num(c["mesostatic"].astype(np.float32)), "h w c -> c h w"))}


def forward(model, b, in_len=10, out_len=20):
    """CuboidEarthNet2021PLModule.forward without the loss: (B, 20, 128, 128, 4)."""
    seq = b["highresdynamic"][..., :4]
    size = (in_len + out_len, 128, 128)
    up = lambda x: F.interpolate(x, size=size, mode="nearest")
    aux = torch.cat((up(rearrange(b["highresstatic"], "b c h w -> b c 1 h w")),
                     up(rearrange(b["mesodynamic"], "b t h w c -> b c t h w")),
                     up(rearrange(b["mesostatic"], "b c h w -> b c 1 h w"))), dim=1)
    aux = rearrange(aux, "b c t h w -> b t h w c")
    return model(seq[:, :in_len], aux[:, :in_len], aux[:, in_len:])


@torch.no_grad()
def predict(model, b, in_len=10, out_len=20):
    return forward(model, b, in_len, out_len)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="/home/diaa.abuhani/eojepa_third_party/ckpt/earthformer_earthnet2021.pt")
    ap.add_argument("--root", default="/nfs-stor/diaa.abuhani/eojepa/data/earthnet2021")
    ap.add_argument("--out", default="/nfs-stor/diaa.abuhani/eojepa/experiments/preds_earthformer")
    ap.add_argument("--splits", nargs="+", default=["iid_test_split", "ood_test_split"])
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    dev = torch.device("cuda")
    model = build_model(model_config())
    model.load_state_dict(torch.load(a.ckpt, map_location="cpu"), strict=True)
    model.to(dev).eval()
    print(f"Earthformer loaded from {a.ckpt}: {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M params", flush=True)
    for split in a.splits:
        paths = list_cubes(split, a.root)[: a.limit or None]
        t0 = time.time()
        for k in range(0, len(paths), a.batch_size):
            chunk = paths[k:k + a.batch_size]
            samples = [load_sample(p) for p in chunk]
            b = {key: torch.stack([s[key] for s in samples]).to(dev) for key in samples[0]}
            pred = predict(model, b).float().clamp(0, 1).cpu().numpy()                     # (B, 20, H, W, 4)
            for p, x in zip(chunk, pred):
                f = Path(a.out) / split / "earthformer" / Path(p).parent.name / cube_name(p)
                f.parent.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(f, highresdynamic=x.transpose(1, 2, 3, 0).astype(np.float16))  # (H, W, C, T)
            if (k // a.batch_size) % 50 == 0:
                print(f"{split} {k + len(chunk)}/{len(paths)} {(time.time() - t0) / 60:.1f} min", flush=True)
        print(f"{split} done in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
