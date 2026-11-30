"""CPU smoke test of the prior-year anchor path (configs/stage2_ac_hybrid_anchor.yaml): data loading with anchors,
predictor forward / training loss / backward / rollout, the residual identity, and the oversampling share.
Random DOFA latents stand in for the encoder (the anchor path only touches the EO-VAE stream)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
from transformers import VJEPA2Config

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from models.predictor_ac import ACPredictor  # noqa: E402
from train_stage2_ac import N_CTX, N_STEPS, step_loss, vae_targets  # noqa: E402
from train_utils import load_config, make_loaders  # noqa: E402

cfg = load_config("configs/stage2_ac_hybrid_anchor.yaml", ["data.workers=0", "optim.batch_size=2"])
dl_tr, dl_val = make_loaders(cfg)
ds = dl_tr.dataset
has = (ds.anc["row"][ds.a_idx] >= 0).any(1)
idx = list(iter(dl_tr.sampler))[:4000]
print(f"train cubes {len(ds)}, with anchor {has.mean():.3f}; sampled share with anchor {has[idx].mean():.3f}")
i = int(np.flatnonzero(has)[0])
b = {k: v[None] for k, v in ds[i].items()}
b2 = {k: v[None] for k, v in ds[int(np.flatnonzero(has)[1])].items()}
b = {k: torch.cat([b[k], b2[k]]) for k in b}
print("anchor", tuple(b["anchor"].shape), b["anchor"].dtype, "ok frac", b["anchor_ok"].float().mean().item())
# anchor tokens equal the partner's stored EO-VAE tokens
r, f = ds.anc["row"][ds.a_idx[i]], ds.anc["frame"][ds.a_idx[i]]
t = int(np.flatnonzero(r >= 0)[0])
assert torch.equal(b["anchor"][0, t], torch.from_numpy(np.asarray(ds.vae_pool[r[t], f[t]])))

ck = torch.load(cfg["model"]["stage1_ckpt"], map_location="cpu")
vcfg = VJEPA2Config.from_dict({**ck["vjepa_cfg"], "hidden_size": 2304}) if "vjepa_cfg" in ck else None
if vcfg is None:
    from train_stage2_ac import load_stage1
    _, _, vcfg = load_stage1(cfg["model"]["stage1_ckpt"])
    vcfg = VJEPA2Config.from_dict({**vcfg.to_dict(), "hidden_size": 2304})
vcfg._attn_implementation = "sdpa"
m = cfg["model"]
pred = ACPredictor(vcfg, None, cond=m["cond"], n_steps=N_STEPS, p_drop=m["p_drop"], latent=m["latent"],
                   meso_vars=m["meso_vars"], meso_hist_days=m["meso_hist_days"], grad_ckpt=False, vae_dim=m["vae_dim"],
                   use_location=m["use_location"], p_drop_static=m["p_drop_static"], anchor=m["anchor"],
                   p_drop_anchor=m["p_drop_anchor"])
print("pred params", sum(p.numel() for p in pred.parameters()) / 1e6, "M")
B = b["video"].size(0)
z = torch.randn(B, N_STEPS, 256, 2304)
tv = torch.ones(B, N_STEPS, 256, dtype=torch.bool)
vae = vae_targets(b, cfg["loss"]["token_valid_frac"])
pred.train()
out = step_loss(pred, z, tv, b, cfg["loss"]["latent_weight"], passes=2, vae=vae, vae_weight=1.0)
out["loss"].backward()
g = pred.anc_proj.weight.grad
print("loss", {k: round(v.item(), 4) for k, v in out.items()}, "anc_proj grad norm", g.norm().item())
assert torch.isfinite(out["loss"]) and g is not None and g.norm() > 0
# residual identity: with the anchor on, the EO-VAE output minus the head's own output is the (next-step) anchor
pred.eval()
with torch.no_grad():
    zin = vae[0]
    _, h, pv = pred(b, z[:, :-1], tv[:, :-1], zv=zin[:, :-1], use_anchor=True)
    an, aok = pred.anchor_next(b, N_STEPS - 1, True)
    assert torch.allclose(pv - pred.out_vae(h), an, atol=1e-4)
    _, _, pv0 = pred(b, z[:, :-1], tv[:, :-1], zv=zin[:, :-1], use_anchor=False)
    print("anchor on/off EO-VAE output differ:", (pv - pv0).abs().mean().item())
    fz, fv = pred.rollout(b, z[:, :N_CTX], tv[:, :N_CTX], N_STEPS - N_CTX, zv_ctx=zin[:, :N_CTX])
    print("rollout", tuple(fz.shape), tuple(fv.shape))
print("SMOKE OK")
