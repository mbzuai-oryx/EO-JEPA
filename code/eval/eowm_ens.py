"""EarthNetScore on the EO-WM benchmark windows, computed the way the EO-WM reference evaluation does.

EO-WM's benchmark script (benchmark_csv/earthformer_eval_seasonal_bench.py) feeds every window's forecast to
Earthformer's EarthNet2021ScoreUpdateWithoutCompute (earthformer/datasets/earthnet/earthnet_scores.py, Apache-2.0):
per window, the official toolkit's CubeCalculator gives MAD (reflectance) and SSIM (reflectance) and OLS / EMD (NDVI),
on predictions clipped to [0, 1], targets with NaN -> 0 clipped to [0, 1], and the validity mask (1 = valid); NaN
components are skipped; each component is averaged over windows and ENS is the harmonic mean of the four means.
This module reproduces that accumulator with our toolkit copy (EarthNet 0.3.11, SSIM data_range = 2 as in
scripts/score_ens.py) so ENS on these benchmarks is comparable with the published EO-WM tables.
"""
from __future__ import annotations

import numpy as np
from scipy.stats import hmean

from scripts.score_ens import parallel_score  # toolkit with the SSIM data_range patch applied

CubeCalculator = parallel_score.CubeCalculator


class WindowENS:
    def __init__(self, eps: float = 1e-4):
        self.eps = eps
        self.sum = {k: 0.0 for k in ("MAD", "OLS", "EMD", "SSIM")}
        self.num = {k: 0 for k in self.sum}

    def update(self, pred, gt, valid):
        """pred, gt (C=4 [B, G, R, NIR], T, H, W) reflectance; valid (1, T, H, W), 1 = valid (torch or numpy)."""
        to_np = lambda x: x.detach().cpu().numpy() if hasattr(x, "detach") else np.asarray(x)
        preds = np.clip(to_np(pred).astype(np.float64).transpose(2, 3, 0, 1), 0, 1)        # (H, W, C, T)
        targs = np.nan_to_num(to_np(gt).astype(np.float64).transpose(2, 3, 0, 1)).clip(0, 1)
        m = to_np(valid).astype(np.float64).transpose(2, 3, 0, 1)                           # (H, W, 1, T)
        masks = np.repeat(m, 4, axis=2)
        nd = lambda x: ((x[:, :, 3, :] - x[:, :, 2, :]) / (x[:, :, 3, :] + x[:, :, 2, :] + 1e-6))[:, :, None, :]
        scores = {"MAD": CubeCalculator.MAD(preds, targs, masks)[0],
                  "OLS": CubeCalculator.OLS(nd(preds), nd(targs), masks[:, :, :1])[0],
                  "EMD": CubeCalculator.EMD(nd(preds), nd(targs), masks[:, :, :1])[0],
                  "SSIM": CubeCalculator.SSIM(preds, targs, masks)[0]}
        for k, v in scores.items():
            if v is not None and not np.isnan(v):
                self.sum[k] += float(v)
                self.num[k] += 1

    def compute(self) -> dict:
        means = {k: self.sum[k] / (self.num[k] + self.eps) for k in self.sum}
        return {**means, "EarthNetScore": float(hmean(list(means.values())))}
