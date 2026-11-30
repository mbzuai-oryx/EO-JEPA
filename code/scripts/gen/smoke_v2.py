"""Smoke test of the v2 predictor + CRPS step and rollout on random tensors (shapes, memory, speed)."""
import sys, time
from pathlib import Path
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from models.predictor_v2 import ForcingPredictor
from train_stage2 import load_stage1
import train_v2 as T

dev = torch.device("cuda")
_, sd, vcfg = load_stage1("/nfs-stor/diaa.abuhani/eojepa/runs/stage1/best.pt")
pred = ForcingPredictor(vcfg, sd, forcing_dim=187).to(dev).train()
print("params (M)", sum(p.numel() for p in pred.parameters()) / 1e6)
B = int(sys.argv[1]) if len(sys.argv) > 1 else 8
b = {"vae": torch.randn(B, 30, 256, 128, device=dev).half(), "tok_valid": torch.rand(B, 30, 256, device=dev),
     "forcing": torch.randn(B, 15, 187, device=dev), "date": torch.randn(B, 15, 4, device=dev)}
opt = torch.optim.AdamW(pred.parameters(), 1e-4)
for passes in (2, 4):
    torch.cuda.reset_peak_memory_stats(); t = time.time()
    for _ in range(3):
        out = T.step_loss(pred, b, 2, passes, 0.5)
        opt.zero_grad(); out["loss"].backward(); opt.step()
    torch.cuda.synchronize()
    print(f"passes {passes}: {(time.time() - t) / 3:.2f} s/step, peak {torch.cuda.max_memory_allocated() / 1e9:.1f} GB",
          {k: round(v.item(), 4) for k, v in out.items()})
pred.eval()
x = b["vae"].float().view(B, 15, 2, 256, 128).permute(0, 1, 3, 2, 4).flatten(-2)
f = pred.rollout(x[:, :5], torch.ones(B, 5, 256, dtype=torch.bool, device=dev), b["forcing"], b["date"],
                 torch.randn(B, 15, 32, device=dev), 10, cfg_scale=1.5)
print("rollout", tuple(f.shape), "finite", bool(torch.isfinite(f).all()))
