"""Build the LaTeX result tables (Extreme Summer, Seasonal pairs) from the evaluation JSONs, with bold / underline
for best / second best over all ranked rows (literature numbers as published in the EO-WM paper)."""
import json

R = "/nfs-stor/diaa.abuhani/eojepa/eval"
N = None
EXT_LIT = [("\\multicolumn{10}{l}{\\textit{Deterministic Models}} \\\\",),
           ("SimVP", [0.1177, 0.0686, 0.1846, 0.2142, 0.2857, 0.2275, 0.2844, 0.2247, 0.2896]),
           ("PhyDNet", [0.1157, 0.0918, 0.2639, 0.2733, 0.3317, 0.2761, 0.3464, 0.2458, 0.3458]),
           ("PredRNN", [0.0589, 0.1357, 0.3757, 0.3782, 0.3169, 0.3812, 0.3226, 0.3721, 0.3154]),
           ("PredRNN v2", [0.1435, 0.0655, 0.2358, 0.2643, 0.2961, 0.2874, 0.3098, 0.2749, 0.3073]),
           ("TAU", [0.1348, 0.0781, 0.2293, 0.2456, 0.3229, 0.2553, 0.3525, 0.2441, 0.3488]),
           ("Earthformer", [0.2539, 0.0355, 0.1099, 0.1271, 0.2227, 0.1348, 0.2801, 0.1338, 0.3084]),
           ("\\midrule\n\\multicolumn{10}{l}{\\textit{Generative Models}} \\\\",),
           ("Wan2.1-Fun-InP*", [0.2028, 0.0434, 0.1345, 0.1371, 0.2176, 0.1447, 0.2538, 0.1426, 0.2694]),
           ("Latte", [0.1480, 0.0581, 0.1983, 0.1934, 0.2342, 0.1972, 0.2868, 0.2020, 0.3017]),
           ("EO-WM", [0.2543, 0.0332, 0.1106, 0.1266, 0.2192, 0.1296, 0.2427, 0.1281, 0.2372])]
SEA_LIT = [("\\multicolumn{7}{l}{\\textit{Deterministic Models}} \\\\",),
           ("SimVP", [0.2098, 0.0475, 0.1586, 1.4467, 0.4938, 0.1606]),
           ("PhyDNet", [0.0626, 0.1124, 0.3233, 1.5278, 0.5049, 0.0362]),
           ("PredRNN", [0.0312, 0.1325, 0.3936, 0.1619, 0.4436, -0.1503]),
           ("PredRNN v2", [0.1868, 0.1070, 0.3614, 0.3961, 0.5049, 0.1227]),
           ("TAU", [0.1735, 0.0482, 0.1512, 0.5183, 0.4948, 0.1386]),
           ("Earthformer", [0.2879, 0.0280, 0.1109, 0.6302, 0.5551, 0.1814]),
           ("\\midrule\n\\multicolumn{7}{l}{\\textit{Generative Models}} \\\\",),
           ("Wan2.1-Fun-InP*", [0.2537, 0.0325, 0.1208, 0.7066, 0.6050, 0.2809]),
           ("Latte", [0.2050, 0.0455, 0.1680, 1.4021, 0.5613, 0.1882]),
           ("EO-WM", [0.3022, 0.0222, 0.1012, 0.6927, 0.6522, 0.2942])]
OURS = [("EO-JEPA (joint, hand-made weather)", ("readout_stage2_res", "decoder")),
        ("EO-JEPA-AC, hand-made weather", ("readout_ac_weather_res", "decoder")),
        ("EO-JEPA-AC, learned meteo (E-OBS)", ("readout_ac_meteo_res", "decoder")),
        ("EO-JEPA-AC, learned meteo + ERA5-Land", ("readout_ac_era5l_res", "decoder")),
        ("EO-JEPA-AC, learned meteo, DOFA", ("readout_ac_meteo_dofa_res", "decoder")),
        ("EO-JEPA-AC, learned meteo, DOFA + EN21 MAE", ("readout_ac_meteo_dofa_mae_res", "decoder")),
        ("EO-JEPA-AC, learned meteo + Tessera, DOFA", ("readout_ac_meteo_tessera_dofa_res", "decoder")),
        ("EO-JEPA-AC hybrid (EO-VAE target), $w{=}1$", ("readout_hybrid_frozen", "forecast")),
        ("EO-JEPA-AC hybrid (EO-VAE target), $w{=}0.5$", ("tradeoff_hybrid_frozen", "cfg_0.50"))]
PERSIST_EXT = ["--", "0.0614", "0.1728", "0.1766", "0.2822", "0.1857", "0.4271", "0.1969", "0.4640"]
PERSIST_SEA = ["--", "0.0303", "0.1262", "0.6514", "0.5363", "0.2164"]


def ours(run, method):
    x = json.load(open(f"{R}/{run}/extreme_summer/{method}.json"))["overall"]
    b = x["by_extreme_bin"]
    s = json.load(open(f"{R}/{run}/seasonal_pairs/{method}.json"))["overall"]
    ext = [N, x["pixel_mae"], x["ndvi_mae"]] + [b[k][m] for k in ("low", "mid", "high")
                                               for m in ("trough_ndvi_mae", "drop_amplitude_error")]
    return ext, [N, s["per_window_pixel_mae"], s["per_window_ndvi_mae"], s["DRR_mean"], s["DHR"], s["PDC_spearman"]]


def fmt(v):
    return "--" if v is None else (f"$-${abs(v):.4f}" if v < 0 else f"{v:.4f}")


def rows(lit, idx, modes, ncol):
    O = {nm: ours(*k) for nm, k in OURS}
    names = [t[0] for t in lit if len(t) > 1] + [nm for nm, _ in OURS]
    vals = [t[1] for t in lit if len(t) > 1] + [O[nm][idx] for nm, _ in OURS]
    out = [[fmt(v) for v in r] for r in vals]
    for c, m in enumerate(modes):
        key = lambda v: -v if m == "max" else v if m == "min" else abs(v - 1)
        ks = sorted({round(key(r[c]), 4) for r in vals if r[c] is not None})
        for i, r in enumerate(vals):
            if r[c] is None:
                continue
            k = round(key(r[c]), 4)
            if k == ks[0]:
                out[i][c] = f"\\textbf{{{out[i][c]}}}"
            elif len(ks) > 1 and k == ks[1]:
                out[i][c] = f"\\underline{{{out[i][c]}}}"
    M = dict(zip(names, out))
    L = [t[0] if len(t) == 1 else f"{t[0]:<16}& " + " & ".join(M[t[0]]) + " \\\\" for t in lit]
    L.append(f"\\midrule\n\\multicolumn{{{ncol}}}{{l}}{{\\textit{{Latent World Models (Ours)}}}} \\\\")
    for nm, _ in OURS:
        if "hybrid" in nm and "w{=}1" in nm:
            L.append(f"\\cdashline{{1-{ncol}}}")
        L.append(f"{nm:<48}& " + " & ".join(M[nm]) + " \\\\")
    return "\n".join(L)


def gray(cells):
    return " & ".join(f"\\textcolor{{gray}}{{{c}}}" for c in cells)


def main():
    ext = rows(EXT_LIT, 0, ["max"] + ["min"] * 8, 10)
    sea = rows(SEA_LIT, 1, ["max", "min", "min", "one", "max", "max"], 7)
    print(ext, "\n%%%%\n", sea)
    open("/home/diaa.abuhani/eojepa/code/paper/_ext_rows.tex", "w").write(
        ext + "\n\\midrule\n\\textcolor{gray}{Persistence (last cloud-free pixel)} & " + gray(PERSIST_EXT) + " \\\\")
    open("/home/diaa.abuhani/eojepa/code/paper/_sea_rows.tex", "w").write(
        sea + "\n\\midrule\n\\textcolor{gray}{Persistence (last cloud-free pixel)} & " + gray(PERSIST_SEA) + " \\\\")


if __name__ == "__main__":
    main()
