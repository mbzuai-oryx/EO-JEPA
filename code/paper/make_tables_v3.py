"""Final result tables (paper/results_tables_v3.tex), built from the evaluation JSONs.

Our rows (one training seed each):
  EO-JEPA-AC (DOFA latent)   meteo + Tessera AC model on last-layer DOFA latents, residual read-out trained on forecasts
  EO-JEPA-AC hybrid          frozen multi-layer DOFA latents in, EO-VAE tokens out; pixels from the frozen EO-VAE decoder
  EO-JEPA-AC hybrid (ours)   same forecasts, EO-VAE decoder aligned to forecast tokens on training cubes (headline)
Bold / underline: best / second best over literature and our rows; persistence is not ranked.
"""
import json
from pathlib import Path

E, P = Path("/nfs-stor/diaa.abuhani/eojepa/eval"), Path("/nfs-stor/diaa.abuhani/eojepa/preds")
OUT = Path("/home/diaa.abuhani/eojepa/code/paper/results_tables_v3.tex")
N = None
OURS = [  # name, (eval dir, method) for the EO-WM benchmarks, (preds dir, method) for EarthNet2021
    ("EO-JEPA-AC (DOFA latent, trained read-out)", ("readout_ac_meteo_tessera_dofa_res", "decoder"),
     ("readout_ac_meteo_tessera_dofa_res", "decoder")),
    ("EO-JEPA-AC hybrid, frozen EO-VAE decoder", ("ens_hybrid_frozen", "forecast"), ("readout_hybrid_frozen", "forecast")),
    ("\\textbf{EO-JEPA-AC hybrid, aligned decoder (ours)}", ("ens_hybrid_aligned", "forecast"),
     ("readout_hybrid_aligned", "forecast")),
]
EXT_LIT = [("Deterministic", None), ("SimVP", [0.1177, 0.0686, 0.1846, 0.2142, 0.2857, 0.2275, 0.2844, 0.2247, 0.2896]),
           ("PhyDNet", [0.1157, 0.0918, 0.2639, 0.2733, 0.3317, 0.2761, 0.3464, 0.2458, 0.3458]),
           ("PredRNN", [0.0589, 0.1357, 0.3757, 0.3782, 0.3169, 0.3812, 0.3226, 0.3721, 0.3154]),
           ("PredRNN v2", [0.1435, 0.0655, 0.2358, 0.2643, 0.2961, 0.2874, 0.3098, 0.2749, 0.3073]),
           ("TAU", [0.1348, 0.0781, 0.2293, 0.2456, 0.3229, 0.2553, 0.3525, 0.2441, 0.3488]),
           ("Earthformer", [0.2539, 0.0355, 0.1099, 0.1271, 0.2227, 0.1348, 0.2801, 0.1338, 0.3084]),
           ("Generative", None), ("Wan2.1-Fun-InP*", [0.2028, 0.0434, 0.1345, 0.1371, 0.2176, 0.1447, 0.2538, 0.1426, 0.2694]),
           ("Latte", [0.1480, 0.0581, 0.1983, 0.1934, 0.2342, 0.1972, 0.2868, 0.2020, 0.3017]),
           ("EO-WM", [0.2543, 0.0332, 0.1106, 0.1266, 0.2192, 0.1296, 0.2427, 0.1281, 0.2372])]
SEA_LIT = [("Deterministic", None), ("SimVP", [0.2098, 0.0475, 0.1586, 1.4467, 0.4938, 0.1606]),
           ("PhyDNet", [0.0626, 0.1124, 0.3233, 1.5278, 0.5049, 0.0362]),
           ("PredRNN", [0.0312, 0.1325, 0.3936, 0.1619, 0.4436, -0.1503]),
           ("PredRNN v2", [0.1868, 0.1070, 0.3614, 0.3961, 0.5049, 0.1227]),
           ("TAU", [0.1735, 0.0482, 0.1512, 0.5183, 0.4948, 0.1386]),
           ("Earthformer", [0.2879, 0.0280, 0.1109, 0.6302, 0.5551, 0.1814]),
           ("Generative", None), ("Wan2.1-Fun-InP*", [0.2537, 0.0325, 0.1208, 0.7066, 0.6050, 0.2809]),
           ("Latte", [0.2050, 0.0455, 0.1680, 1.4021, 0.5613, 0.1882]),
           ("EO-WM", [0.3022, 0.0222, 0.1012, 0.6927, 0.6522, 0.2942])]
EN_LIT = [("Arcon", [0.2803, 0.2414, 0.3216, 0.2258, 0.3863, 0.2655, 0.2314, 0.3088, 0.2177, 0.3432]),
          ("Channel-U-Net", [0.2902, 0.2482, 0.3381, 0.2336, 0.3973, 0.2854, 0.2402, 0.3390, 0.2371, 0.3721]),
          ("ConvLSTM$^\\dagger$", [0.3266, 0.2638, 0.3513, 0.2623, 0.5565, 0.3204, 0.2541, 0.3522, 0.2660, 0.5125])]
PERS = {"ext": [0.1292, 0.0614, 0.1728, 0.1766, 0.2822, 0.1857, 0.4271, 0.1969, 0.4640],
        "sea": [0.2773, 0.0303, 0.1262, 0.6514, 0.5363, 0.2164],
        "en": [0.2708, 0.2360, 0.3239, 0.2213, 0.3419, 0.2649, 0.2279, 0.3236, 0.2234, 0.3177]}


def ext_row(d, m):
    x = json.load(open(E / d / "extreme_summer" / f"{m}.json"))["overall"]
    b = x["by_extreme_bin"]
    return [x.get("ENS"), x["pixel_mae"], x["ndvi_mae"]] + [b[k][q] for k in ("low", "mid", "high")
                                                         for q in ("trough_ndvi_mae", "drop_amplitude_error")]


def sea_row(d, m):
    s = json.load(open(E / d / "seasonal_pairs" / f"{m}.json"))["overall"]
    return [s.get("ENS"), s["per_window_pixel_mae"], s["per_window_ndvi_mae"], s["DRR_mean"], s["DHR"], s["PDC_spearman"]]


def en_row(d, m):
    r = []
    for sp in ("iid_test_split", "ood_test_split"):
        e = json.load(open(P / d / sp / f"{m}_ens.json"))
        r += [e[k] for k in ("EarthNetScore", "Value (MAD)", "Trend (OLS)", "Distribution (EMD)", "Perceptual (SSIM)")]
    return r


def fmt(v):
    return "--" if v is None else (f"$-${abs(v):.4f}" if v < 0 else f"{v:.4f}")


def ranked(lit, ours, modes, ncol):
    names = [n for n, v in lit if v] + [n for n, _ in ours]
    vals = [v for _, v in lit if v] + [v for _, v in ours]
    cells = [[fmt(v) for v in r] for r in vals]
    for c, m in enumerate(modes):
        key = lambda v: -v if m == "max" else v if m == "min" else abs(v - 1)
        ks = sorted({round(key(r[c]), 4) for r in vals if r[c] is not None})
        for i, r in enumerate(vals):
            if r[c] is None:
                continue
            k = round(key(r[c]), 4)
            cells[i][c] = (f"\\textbf{{{cells[i][c]}}}" if k == ks[0] else
                           f"\\underline{{{cells[i][c]}}}" if len(ks) > 1 and k == ks[1] else cells[i][c])
    M = dict(zip(names, cells))
    L = []
    for n, v in lit:
        if v is None:
            if L:
                L.append("\\midrule")
            L.append(f"\\multicolumn{{{ncol}}}{{l}}{{\\textit{{{n} models}}}} \\\\")
        else:
            L.append(f"{n} & " + " & ".join(M[n]) + " \\\\")
    L.append(f"\\midrule\n\\multicolumn{{{ncol}}}{{l}}{{\\textit{{Latent world models}}}} \\\\")
    L += [f"{n} & " + " & ".join(M[n]) + " \\\\" for n, _ in ours]
    return "\n".join(L)


def gray(name, vals, cols):
    return (f"\\midrule\n\\textcolor{{gray}}{{{name}}} & " +
            " & ".join(f"\\textcolor{{gray}}{{{fmt(v)}}}" for v in vals) + " \\\\")


def main():
    ext = ranked(EXT_LIT, [(n, ext_row(*b)) for n, b, _ in OURS], ["max"] + ["min"] * 8, 10)
    sea = ranked(SEA_LIT, [(n, sea_row(*b)) for n, b, _ in OURS], ["max", "min", "min", "one", "max", "max"], 7)
    en_lit = [("", None)][:0] + EN_LIT
    en = ranked([("Published", None)] + en_lit, [(n, en_row(*c)) for n, _, c in OURS], ["max"] * 10, 11)
    tex = r"""% Requires: booktabs, multirow, graphicx, xcolor. Generated by paper/make_tables_v3.py.
% Our rows: one training seed. ``Aligned decoder'': the EO-VAE decoder fine-tuned on the hybrid's forecast tokens
% of EarthNet2021 training cubes (train_decoder_align.py); it adds no inference cost.

\begin{table*}[t]
\centering
\caption{\textbf{Extreme Summer benchmark.} ENS computed with the EO-WM evaluation protocol (EarthNet toolkit per
window, components averaged over windows, harmonic mean). TN-MAE: trough-frame NDVI MAE; DAE: drop-amplitude error,
per drop-intensity tertile. ``*'': finetuned from pretrained weights. Latent world models: EO-JEPA-AC (DOFA latent)
uses a residual pixel read-out trained on its forecasts; the hybrid predicts EO-VAE tokens, decoded by the frozen
EO-VAE decoder or by the decoder aligned to forecast tokens on training cubes (ours). Bold: best; underline: second
best; persistence (last cloud-free pixel) not ranked.}
\label{tab:extreme_summer}
\setlength{\tabcolsep}{5pt}
\resizebox{\linewidth}{!}{%
\begin{tabular}{lccc|cc|cc|cc}
\toprule
\multirow{2}{*}{Model} & \multirow{2}{*}{ENS$\uparrow$} & \multirow{2}{*}{P-MAE$\downarrow$} & \multirow{2}{*}{N-MAE$\downarrow$}
 & \multicolumn{2}{c|}{Low bin} & \multicolumn{2}{c|}{Mid bin} & \multicolumn{2}{c}{High bin} \\
\cmidrule(lr){5-6}\cmidrule(lr){7-8}\cmidrule(lr){9-10}
 & & & & TN-MAE$\downarrow$ & DAE$\downarrow$ & TN-MAE$\downarrow$ & DAE$\downarrow$ & TN-MAE$\downarrow$ & DAE$\downarrow$ \\
\midrule
""" + ext + "\n" + gray("Persistence", PERS["ext"], 9) + r"""
\bottomrule
\end{tabular}}
\end{table*}

\begin{table*}[t]
\centering
\caption{\textbf{Seasonal Matched-Pair benchmark.} ENS as in Table~\ref{tab:extreme_summer}. DRR: divergence-response
ratio (ideal 1, ranked by distance to 1); DHR: directional hit rate; PDC: Spearman paired divergence correlation.
Bold: best; underline: second best; persistence not ranked.}
\label{tab:seasonal_pairs}
\setlength{\tabcolsep}{4pt}
\resizebox{\linewidth}{!}{%
\begin{tabular}{lcccccc}
\toprule
Model & ENS$\uparrow$ & Pixel-MAE$\downarrow$ & NDVI-MAE$\downarrow$ & DRR$\rightarrow\!1$ & DHR$\uparrow$ & PDC$\uparrow$ \\
\midrule
""" + sea + "\n" + gray("Persistence", PERS["sea"], 6) + r"""
\bottomrule
\end{tabular}}
\end{table*}

\begin{table*}[t]
\centering
\caption{\textbf{EarthNet2021 IID and OOD test tracks} (official EarthNetScore, toolkit v0.3.11; one deterministic
forecast per cube). Baselines from the EarthNet2021 paper; $^\dagger$ConvLSTM as reported in [cite]. Bold: best;
underline: second best; persistence (last cloud-free pixel) not ranked.}
\label{tab:en21}
\setlength{\tabcolsep}{4pt}
\resizebox{\linewidth}{!}{%
\begin{tabular}{l|ccccc|ccccc}
\toprule
\multirow{2}{*}{Model} & \multicolumn{5}{c|}{IID} & \multicolumn{5}{c}{OOD} \\
 & ENS$\uparrow$ & MAD$\uparrow$ & OLS$\uparrow$ & EMD$\uparrow$ & SSIM$\uparrow$ & ENS$\uparrow$ & MAD$\uparrow$ & OLS$\uparrow$ & EMD$\uparrow$ & SSIM$\uparrow$ \\
\midrule
""" + en + "\n" + gray("Persistence", PERS["en"], 10) + r"""
\bottomrule
\end{tabular}}
\end{table*}
"""
    OUT.write_text(tex + "\n" + STATIC)
    print(tex)


STATIC = r"""\begin{table*}[t]
\centering
\caption{\textbf{Input ablations on downstream tasks} (hybrid, frozen EO-VAE decoder). Each conditioning input is
dropped at random in training (15\% of clips) and switched off at evaluation. PASTIS: change in early-season
crop-mapping mIoU (\%, observed 50 days + forecast) relative to the full model, mean $\pm$ std over 3 seeds with
identical labelled subsets. Bold: best per column.}
\label{tab:ablations}
\setlength{\tabcolsep}{4pt}
\resizebox{\linewidth}{!}{%
\begin{tabular}{l|ccc|ccc|cc}
\toprule
\multirow{2}{*}{Input switched off} & \multicolumn{3}{c|}{Extreme Summer} & \multicolumn{3}{c|}{Seasonal pairs} & \multicolumn{2}{c}{PASTIS $\Delta$mIoU} \\
 & N-MAE$\downarrow$ & TN-MAE$\downarrow$ & DAE$\downarrow$ & DHR$\uparrow$ & PDC$\uparrow$ & $|$DRR$-1|\downarrow$ & 100\% labels & 10\% labels \\
\midrule
None (full model)         & 0.1316 & 0.1468 & 0.1565 & 0.7235 & 0.5517 & 0.0068 & 22.85 (abs.) & 15.94 (abs.) \\
Weather (ERA5 action)     & \textbf{0.1216} & \textbf{0.1329} & 0.2032 & 0.6408 & 0.4237 & 0.1361 & $+0.46 \pm 0.11$ & $-0.01 \pm 0.39$ \\
Land context (Tessera)    & 0.1385 & 0.1560 & \textbf{0.1387} & \textbf{0.7379} & \textbf{0.5525} & 0.0505 & $-0.79 \pm 0.44$ & $-0.88 \pm 0.12$ \\
Date (state)              & 0.1346 & 0.1519 & 0.1515 & 0.7285 & 0.5322 & 0.0063 & $+0.20 \pm 0.23$ & $-0.08 \pm 0.02$ \\
Terrain (DEM)             & 0.1315 & 0.1466 & 0.1584 & 0.7221 & 0.5487 & \textbf{0.0028} & $+0.50 \pm 0.15$ & $+0.08 \pm 0.22$ \\
Weather and Tessera       & 0.1267 & 0.1382 & 0.1866 & 0.6351 & 0.3820 & 0.1736 & $-0.82 \pm 0.19$ & $-0.98 \pm 0.38$ \\
\bottomrule
\end{tabular}}
\end{table*}

\begin{table*}[t]
\centering
\caption{\textbf{PASTIS early-season crop mapping} (mIoU \%, frozen features, trainable L-TAE + conv decoder; folds
1--3 train, 4 selection, 5 test; mean $\pm$ std over 3 seeds). The world model observes 50 days (from 1 March 2019)
and forecasts the next 100; the probe segments crops from observed + forecast latents; ``+ true'' uses the latents
of the true future (ceiling). Recovered: gain / (true $-$ observed). The DOFA-latent model forecasts without weather
(trained with E-OBS, unavailable for PASTIS); the hybrid uses ERA5-Land and Tessera.}
\label{tab:pastis}
\setlength{\tabcolsep}{4pt}
\resizebox{\linewidth}{!}{%
\begin{tabular}{l|ccccc|ccccc}
\toprule
\multirow{2}{*}{World model} & \multicolumn{5}{c|}{100\% labels} & \multicolumn{5}{c}{10\% labels} \\
 & Observed & + forecast & + true & Gain & Recovered & Observed & + forecast & + true & Gain & Recovered \\
\midrule
EO-JEPA-AC (DOFA latent)    & 16.86 & 18.95 & 30.47 & $+2.09 \pm 0.14$ & 15\% & 11.82 & 12.07 & 18.37 & $+0.25 \pm 0.43$ & 4\% \\
\textbf{EO-JEPA-AC hybrid}  & 17.97 & \textbf{22.85} & 30.39 & $\mathbf{+4.88 \pm 0.58}$ & \textbf{39\%} & 11.82 & \textbf{15.94} & 18.54 & $\mathbf{+4.12 \pm 0.45}$ & \textbf{61\%} \\
\bottomrule
\end{tabular}}
\end{table*}

\begin{table*}[t]
\centering
\caption{\textbf{Latent ceilings} (the true future encoded and read out / decoded; not a forecast). DOFA rows: token
decoder trained on true future latents; EO-VAE rows: encode--decode of the true future frames (released weights, or
fine-tuned for reconstruction on EarthNet2021 training frames). The EO-WM row is its forecast, for scale.}
\label{tab:ceilings}
\setlength{\tabcolsep}{4pt}
\resizebox{\linewidth}{!}{%
\begin{tabular}{l|ccc|cccc}
\toprule
\multirow{2}{*}{Latent (target)} & \multicolumn{3}{c|}{Extreme Summer} & \multicolumn{4}{c}{Seasonal pairs} \\
 & N-MAE$\downarrow$ & TN-MAE$\downarrow$ & P-MAE$\downarrow$ & N-MAE$\downarrow$ & P-MAE$\downarrow$ & DHR$\uparrow$ & PDC$\uparrow$ \\
\midrule
DOFA, last layer                            & 0.1617 & 0.1716 & 0.0395 & 0.0928 & 0.0230 & 0.7014 & 0.4628 \\
DOFA, blocks 4/8/12, cloud-weighted (used)  & 0.1402 & 0.1460 & 0.0349 & 0.0845 & 0.0213 & 0.7553 & 0.4588 \\
EO-VAE, released weights                    & 0.1161 & 0.1173 & 0.0218 & 0.0967 & 0.0176 & 0.9521 & 0.8687 \\
EO-VAE, fine-tuned (used)                   & \textbf{0.0036} & \textbf{0.0039} & \textbf{0.0017} & \textbf{0.0036} & \textbf{0.0018} & \textbf{0.9963} & \textbf{0.9905} \\
\midrule
\textcolor{gray}{EO-WM forecast (published)} & \textcolor{gray}{0.1106} & \textcolor{gray}{--} & \textcolor{gray}{0.0332} & \textcolor{gray}{0.1012} & \textcolor{gray}{0.0222} & \textcolor{gray}{0.6522} & \textcolor{gray}{0.2942} \\
\bottomrule
\end{tabular}}
\end{table*}
"""

if __name__ == "__main__":
    main()
