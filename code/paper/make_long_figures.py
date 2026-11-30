"""Figures and tables for the EarthNet2021 long-horizon tracks (extreme: 200 days, seasonal: 700 days).

Reads the official scores written by scripts/score_ens.py and scripts/blend_long.py under
preds/hybrid_frozen_long/<split>/ and writes to paper/figures/:
  tab_long.tex / tab_long.png        main results (official ENS and sub-scores) vs published baselines
  tab_gains.tex / tab_gains.png      paired ENS differences, 95% CI from a tile-cluster bootstrap
  fig_horizon.pdf / .png             reflectance MAE vs lead time, rollout chunks shaded
  fig_weather.pdf / .png             weather schedule over the rollout and per-chunk blend composition
Rows: "full weather" = weather in every chunk; "weather fade" = weather in chunk 0 only (fixed a priori, not chosen
on test); "+ anchor" = cross-fitted per-chunk blend with persistence / seasonal anchor (choices on held-out tiles).
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

RUNS = {"frozen": Path("/nfs-stor/diaa.abuhani/eojepa/preds/hybrid_frozen_long"),
        "aligned": Path("/nfs-stor/diaa.abuhani/eojepa/preds/hybrid_aligned_long")}
P = RUNS["frozen"]
OUT = Path(__file__).resolve().parent / "figures"
SPLITS = {"extreme": "extreme_test_split", "seasonal": "seasonal_test_split"}
# Published long-track scores (ENS, MAD, OLS, EMD, SSIM), verified against the primary sources:
# EarthNet2021 supplement Tab. 3 (Persistence = context mean, Channel-U-Net, Arcon);
# Diaconu et al. 2022 Tab. 4 (ConvLSTM, mean of 5 runs); Kladny et al. 2022 Tab. S3 (SGConvLSTM, SGEDConvLSTM).
# Earthformer and EO-WM report no long-horizon tracks.
PUBLISHED = {
    "Channel-U-Net": {"extreme": [0.2364, 0.2286, 0.2973, 0.2065, 0.2306],
                      "seasonal": [0.1955, 0.2169, 0.3811, 0.1903, 0.1255]},
    "Arcon": {"extreme": [0.2215, 0.2243, 0.2753, 0.1975, 0.2084],
              "seasonal": [0.1587, 0.2014, 0.3788, 0.1787, 0.0834]},
    "ConvLSTM": {"extreme": [0.2140, 0.2137, 0.2906, 0.1879, 0.1904],
                 "seasonal": [0.2193, 0.2146, 0.3778, 0.2003, 0.1685]},
    "SGConvLSTM": {"extreme": [0.2740, 0.2366, 0.3199, 0.2279, 0.3497],
                   "seasonal": [0.2162, 0.2207, 0.3756, 0.1723, 0.1817]},
    "SGEDConvLSTM": {"extreme": [0.2595, 0.2304, 0.3164, 0.2186, 0.2993],
                     "seasonal": [0.1790, 0.2056, 0.3585, 0.1543, 0.1218]}}
PERSIST_PUB = {"extreme": [0.1939, 0.2158, 0.2806, 0.1614, 0.1605],
               "seasonal": [0.2676, 0.2329, 0.3848, 0.2034, 0.3184]}
BEST_PUBLISHED = {s: max(v[s][0] for v in PUBLISHED.values()) for s in SPLITS}
SUB = ("EarthNetScore", "Value (MAD)", "Trend (OLS)", "Distribution (EMD)", "Perceptual (SSIM)")
KEYS = ("MAD", "OLS", "EMD", "SSIM")

NAVY, YELLOW = "#004179", "#F3C404"
SKY, SAND, SLATE, STONE, OCHRE = "#5E8DC1", "#F9E38A", "#3B3F45", "#9AA0A6", "#B58F00"

plt.rcParams.update({
    "font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 8, "axes.titlesize": 8.5,
    "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5,
    "ytick.major.size": 2.5, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42,
    "savefig.dpi": 400, "savefig.bbox": "tight", "savefig.pad_inches": 0.02})


def path(split, m, run="frozen"):
    return RUNS[run] / SPLITS[split]


def have(split, m, run="frozen"):
    return (path(split, m, run) / f"{m}_ens.json").exists()


def ens(split, m, run="frozen"):
    return json.load(open(path(split, m, run) / f"{m}_ens.json"))


def hz(split, m, run="frozen"):
    return json.load(open(path(split, m, run) / f"{m}_horizon.json"))


def cubes(split, m, run="frozen"):
    d = json.load(open(path(split, m, run) / f"{m}_data.json"))
    return {k: [np.nan if v[0][s] is None else float(v[0][s]) for s in KEYS] for k, v in d.items()}


def best_run():
    """Aligned decoder once its blends are scored, else the frozen decoder."""
    return "aligned" if all(have(s, "blend_oof", "aligned") for s in SPLITS) else "frozen"


def ens_rows(r):
    mu = np.nanmean(r, 0)
    mu = mu[np.isfinite(mu)]
    return float(min(1.0, len(mu) / np.sum(1.0 / (mu + 1e-8))))


# --------------------------------------------------------------------------------------------- rows
OURS = [  # (label, run, method per split)
    ("EO-JEPA-AC, frozen decoder", "frozen", {"extreme": "forecast", "seasonal": "forecast"}),
    ("\\quad + weather fade", "frozen", {"extreme": "guide0.00", "seasonal": "guide0.00"}),
    ("\\quad + anchor (cross-fit)", "frozen", {"extreme": "blend_oof", "seasonal": "blend_oof"}),
    ("EO-JEPA-AC, aligned decoder", "aligned", {"extreme": "guide1.00", "seasonal": "guide1.00"}),
    ("\\quad + weather fade", "aligned", {"extreme": "guide0.00", "seasonal": "guide0.00"}),
    ("\\quad + anchor (cross-fit)", "aligned", {"extreme": "blend_oof", "seasonal": "blend_oof"})]
REFS = [  # unranked reference rows (gray)
    ("Persistence (EarthNet2021, context mean)", None, None),
    ("Persistence (ours, last cloud-free pixel)", "frozen", {"extreme": "persistence", "seasonal": "persistence"}),
    ("Seasonal anchor (same time of year)", "frozen", {"seasonal": "seasonal_anchor"})]


def table_long():
    rows = []
    for lab, vals in PUBLISHED.items():
        rows.append((lab, {s: vals[s] for s in SPLITS}, "pub"))
    for lab, run, ms in OURS:
        rows.append((lab, {s: ([ens(s, ms[s], run)[k] for k in SUB] if s in ms and have(s, ms[s], run) else None)
                           for s in SPLITS}, "ours"))
    for lab, run, ms in REFS:
        v = ({s: PERSIST_PUB[s] for s in SPLITS} if ms is None else
             {s: ([ens(s, ms[s], run)[k] for k in SUB] if s in ms and have(s, ms[s], run) else None) for s in SPLITS})
        rows.append((lab, v, "ref"))
    # best / second best per column among ranked rows (published and ours; references are not ranked)
    rank = {}
    for s in SPLITS:
        for j in range(5):
            col = sorted({r[1][s][j] for r in rows if r[2] != "ref" and r[1][s] and r[1][s][j] is not None},
                         reverse=True)
            rank[(s, j)] = col[:2]

    def cell(v, s, j, tex, ref=False):
        if v is None:
            return "--"
        if ref:
            return f"\\textcolor{{gray}}{{{v:.3f}}}" if tex else ("g", f"{v:.3f}")
        t = f"{v:.3f}"
        if v == rank[(s, j)][0]:
            return f"\\textbf{{{t}}}" if tex else ("b", t)
        if len(rank[(s, j)]) > 1 and v == rank[(s, j)][1]:
            return f"\\underline{{{t}}}" if tex else ("u", t)
        return t if tex else ("", t)

    hdr = "ENS$\\uparrow$ & MAD$\\uparrow$ & OLS$\\uparrow$ & EMD$\\uparrow$ & SSIM$\\uparrow$"
    tex = ["\\begin{table*}[t]", "\\centering",
           "\\caption{\\textbf{EarthNet2021 long-horizon tracks} (official EarthNetScore, toolkit v0.3.11). "
           "Extreme: 20 context $\\rightarrow$ 40 target frames (200 days); Seasonal: 70 $\\rightarrow$ 140 (700 days). "
           "Published rows as reported (EarthNet2021; Diaconu et al.\\ 2022; Kladny et al.\\ 2022); Earthformer and "
           "EO-WM report no long-horizon tracks. Ours: chunked rollout of 150-day windows; weather fade: weather in the "
           "first chunk only; anchor: per-chunk blend with persistence / same-season context pixel, weights chosen on "
           "held-out tiles (on Extreme it selects the aligned model alone in every chunk). Gray rows are not ranked. Bold: best; underline: second best.}",
           "\\label{tab:long}", "\\setlength{\\tabcolsep}{4pt}", "\\resizebox{\\linewidth}{!}{%",
           "\\begin{tabular}{l|ccccc|ccccc}", "\\toprule",
           "\\multirow{2}{*}{Model} & \\multicolumn{5}{c|}{Extreme (200 days)} & \\multicolumn{5}{c}{Seasonal (700 days)} \\\\",
           f" & {hdr} & {hdr} \\\\", "\\midrule"]
    heads = {"pub": "\\multicolumn{11}{l}{\\textit{Published}} \\\\",
             "ours": "\\multicolumn{11}{l}{\\textit{Latent world models (ours)}} \\\\"}
    prev = None
    for lab, v, g in rows:
        if g != prev:
            if prev is not None:
                tex.append("\\midrule")
            if g in heads:
                tex.append(heads[g])
        prev = g
        cells = [cell(v[s][j] if v[s] else None, s, j, True, g == "ref") for s in SPLITS for j in range(5)]
        name = f"\\textcolor{{gray}}{{{lab}}}" if g == "ref" else lab
        tex.append(f"{name} & " + " & ".join(cells) + " \\\\")
    tex += ["\\bottomrule", "\\end{tabular}}", "\\end{table*}"]
    (OUT / "tab_long.tex").write_text("\n".join(tex) + "\n")

    # rendered preview (same rows, groups and ranking as the LaTeX table)
    items = []                                              # ("head", text) or ("row", label, values, group)
    prev = None
    for lab, v, g in rows:
        if g != prev and g in ("pub", "ours"):
            items.append(("head", {"pub": "Published", "ours": "Latent world models (ours)"}[g], g))
        prev = g
        items.append(("row", lab, v, g))
    n = len(items)
    dy = 1.0
    fig, ax = plt.subplots(figsize=(6.9, 0.205 * (n + 2.4)))
    ax.axis("off")
    xs = [0.0] + [0.37 + 0.062 * j for j in range(5)] + [0.70 + 0.062 * j for j in range(5)]
    W = 1.0
    y = 0.0
    ax.text(0.37 + 0.124, y, "Extreme (200 days)", ha="center", va="center", weight="bold", color=NAVY, fontsize=7.6)
    ax.text(0.70 + 0.124, y, "Seasonal (700 days)", ha="center", va="center", weight="bold", color=NAVY, fontsize=7.6)
    y += dy
    for j, nm in enumerate(["ENS\u2191", "MAD\u2191", "OLS\u2191", "EMD\u2191", "SSIM\u2191"] * 2):
        ax.text(xs[j + 1], y, nm, ha="center", va="center", fontsize=6.8, color=SLATE)
    ax.plot([0, W], [y + 0.55 * dy] * 2, color=SLATE, lw=0.7)
    y_top = y + 0.55 * dy
    prev_g = None
    for it in items:
        y += dy
        if it[0] == "head":
            if prev_g is not None:
                ax.plot([0, W], [y - 0.5 * dy] * 2, color=STONE, lw=0.4)
            ax.text(0.0, y, it[1], ha="left", va="center", fontsize=6.9, style="italic", color=SLATE)
            prev_g = it[2]
            continue
        _, lab, v, g = it
        if g == "ref" and prev_g != "ref":
            ax.plot([0, W], [y - 0.5 * dy] * 2, color=STONE, lw=0.4)
        prev_g = g
        name = lab.replace("\\quad ", "    ")
        is_anchor = g == "ours" and "anchor" in lab
        if g == "ours":
            ax.add_patch(plt.Rectangle((-0.005, y - 0.5 * dy), W + 0.01, dy, color=SAND if is_anchor else "#EEF3F9",
                                       zorder=0, lw=0))
        col = STONE if g == "ref" else (NAVY if g == "ours" else SLATE)
        ax.text(0.0, y, name, ha="left", va="center", fontsize=6.9, color=col, weight="bold" if is_anchor else "normal")
        for k, (s, j) in enumerate([(s, j) for s in SPLITS for j in range(5)]):
            val = v[s][j] if v[s] else None
            c = cell(val, s, j, False, g == "ref")
            if c == "--":
                ax.text(xs[k + 1], y, "\u2013", ha="center", va="center", fontsize=6.9, color=STONE)
                continue
            st, txt = c
            ax.text(xs[k + 1], y, txt, ha="center", va="center", fontsize=6.9,
                    weight="bold" if st == "b" else "normal",
                    color=STONE if st == "g" else (NAVY if st == "b" else SLATE))
            if st == "u":
                ax.plot([xs[k + 1] - 0.021, xs[k + 1] + 0.021], [y + 0.36 * dy] * 2, color=SLATE, lw=0.5)
    ax.plot([0, W], [y + 0.55 * dy] * 2, color=SLATE, lw=0.7)
    ax.plot([0.668, 0.668], [y_top, y + 0.55 * dy], color=STONE, lw=0.4)
    ax.set_xlim(0, W)
    ax.set_ylim(y + 0.6 * dy, -0.6 * dy)
    fig.savefig(OUT / "tab_long.png")
    plt.close(fig)


# ---------------------------------------------------------------------------------------- gains
def resolve(split, m):
    """(method, run): our forecast rows come from the best run (aligned decoder when available)."""
    run = best_run()
    if m == "forecast":
        return ("guide1.00" if run == "aligned" else "forecast"), run
    return m, (run if m in ("guide0.00", "blend_oof") else "frozen")


def cluster_boot(split, a, b, n=2000, seed=0):
    """ENS(a) - ENS(b) with a 95% CI. Seasonal: bootstrap over MGRS tiles (cluster); extreme has only 4 tiles, so
    cubes are resampled within each tile (stratified)."""
    A, B = cubes(split, *resolve(split, a)), cubes(split, *resolve(split, b))
    keys = sorted(set(A) & set(B))
    XA, XB = np.array([A[k] for k in keys]), np.array([B[k] for k in keys])
    tiles = np.array([k.split("_")[0] for k in keys])
    ut = np.unique(tiles)
    groups = [np.nonzero(tiles == t)[0] for t in ut]
    rng = np.random.default_rng(seed)
    d = []
    for _ in range(n):
        if len(ut) >= 10:
            idx = np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])
        else:
            idx = np.concatenate([g[rng.integers(0, len(g), len(g))] for g in groups])
        d.append(ens_rows(XA[idx]) - ens_rows(XB[idx]))
    return ens_rows(XA) - ens_rows(XB), np.percentile(d, [2.5, 97.5]), len(ut)


GAINS = [("Ours + anchor $-$ Persistence", "blend_oof", "persistence"),
         ("Ours + anchor $-$ Ours, full weather", "blend_oof", "forecast"),
         ("Ours + anchor $-$ Seasonal anchor", "blend_oof", "seasonal_anchor"),
         ("Ours, weather fade $-$ Ours, full weather", "guide0.00", "forecast")]


def table_gains():
    res = {}
    for lab, a, b in GAINS:
        for s in SPLITS:
            if have(s, *resolve(s, a)) and have(s, *resolve(s, b)):
                res[(lab, s)] = cluster_boot(s, a, b)
    fmt = lambda r: f"{r[0]:+.3f} [{r[1][0]:+.3f}, {r[1][1]:+.3f}]"
    tex = ["\\begin{table}[t]", "\\centering",
           "\\caption{\\textbf{Paired ENS differences} (95\\% CI). Seasonal: bootstrap over MGRS tiles; "
           "Extreme (4 tiles): cubes resampled within tiles.}", "\\label{tab:gains}", "\\setlength{\\tabcolsep}{3pt}",
           "\\resizebox{\\linewidth}{!}{%", "\\begin{tabular}{lcc}", "\\toprule",
           "Comparison & Extreme & Seasonal \\\\", "\\midrule"]
    for lab, _, _ in GAINS:
        tex.append(f"{lab} & " + " & ".join(fmt(res[(lab, s)]) if (lab, s) in res else "--" for s in SPLITS) + " \\\\")
    tex += ["\\bottomrule", "\\end{tabular}}", "\\end{table}"]
    (OUT / "tab_gains.tex").write_text("\n".join(tex) + "\n")

    # preview: forest plot
    fig, axes = plt.subplots(1, 2, figsize=(6.9, 1.55), sharey=True, gridspec_kw={"wspace": 0.08})
    labs = [g[0].replace("$-$", "−") for g in GAINS]
    for ax, s in zip(axes, SPLITS):
        for i, (lab, _, _) in enumerate(GAINS):
            if (lab, s) not in res:
                continue
            m, (lo, hi), _ = res[(lab, s)]
            col = NAVY if "anchor (" not in lab and "Ours + anchor" in lab else OCHRE
            ax.plot([lo, hi], [i, i], color=col, lw=2.2, solid_capstyle="butt")
            ax.plot(m, i, "o", ms=4.2, color=col, mec="white", mew=0.6, zorder=3)
            ax.text(hi + 0.004, i, f"{m:+.3f}", va="center", fontsize=7, color=col)
        ax.axvline(0, color=STONE, lw=0.6, ls=(0, (2, 2)))
        ax.set_title(f"{s.capitalize()}", color=NAVY, weight="bold")
        ax.set_xlabel("Δ ENS")
        ax.set_yticks(range(len(GAINS)), labs)
        ax.invert_yaxis()
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0)
        lo_all = min([res[k][1][0] for k in res if k[1] == s] + [0])
        hi_all = max([res[k][1][1] for k in res if k[1] == s] + [0])
        ax.set_xlim(lo_all - 0.01, hi_all + 0.03)
    fig.savefig(OUT / "tab_gains.png")
    plt.close(fig)
    return res


# -------------------------------------------------------------------------------------- horizon
def smooth(y, w=3):
    """Centred moving average for display; frames with no valid target pixel are linearly interpolated."""
    ok = np.isfinite(y)
    y = np.interp(np.arange(len(y)), np.flatnonzero(ok), y[ok])
    return np.array([y[max(0, i - w // 2): i + w // 2 + 1].mean() for i in range(len(y))])


def fig_horizon():
    fig, axes = plt.subplots(1, 2, figsize=(6.9, 2.05), gridspec_kw={"width_ratios": [1, 2.4], "wspace": 0.16})
    lines = [("persistence", "Persistence", STONE, (0, (1, 1.4)), 1.0),
             ("seasonal_anchor", "Seasonal anchor", SLATE, (0, (4, 1.5, 1, 1.5)), 0.9),
             ("forecast", "Ours, full weather", SKY, (0, (3, 1.6)), 1.1),
             ("guide0.00", "Ours, weather fade", YELLOW, "-", 1.4),
             ("blend_oof", "Ours + anchor", NAVY, "-", 1.6)]
    for ax, s in zip(axes, SPLITS):
        n = len(hz(s, "persistence")["mae"])
        for k in range(n // 20):
            if k % 2:
                ax.axvspan(5 * 20 * k, 5 * 20 * (k + 1), color="#EEF3F9", lw=0, zorder=0)
        run = best_run()
        full = "guide1.00" if run == "aligned" else "forecast"
        for m, lab, c, ls, lw in lines:
            mm, rr = (full if m == "forecast" else m), (run if m in ("forecast", "guide0.00", "blend_oof") else "frozen")
            if not (path(s, mm, rr) / f"{mm}_horizon.json").exists():
                continue
            h = hz(s, mm, rr)
            y = smooth(np.array(h["mae"], float))
            x = np.array(h["day"])
            ax.plot(x, y, color=c, ls=ls, lw=lw, label=lab, zorder=3 if m == "blend_oof" else 2,
                    path_effects=None)
        ax.set_xlim(0, 5 * n)
        ax.set_xlabel("Lead time (days)")
        ax.set_title(f"{s.capitalize()}  ({5 * n} days, {n // 20} chunks)", color=NAVY, weight="bold")
        ax.grid(axis="y", color="#E3E6EA", lw=0.5)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Reflectance MAE ↓")
    seen = {}
    for a_ in axes:
        for hh, ll in zip(*a_.get_legend_handles_labels()):
            seen.setdefault(ll, hh)
    order = [lab for _, lab, *_ in lines if lab in seen]
    h, l = [seen[o] for o in order], order
    fig.legend(h, l, ncol=5, loc="upper center", bbox_to_anchor=(0.5, 1.1), frameon=False, handlelength=2.4,
               columnspacing=1.4)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"fig_horizon.{ext}")
    plt.close(fig)


# -------------------------------------------------------------------------------------- weather
def fig_weather():
    fig, axes = plt.subplots(1, 3, figsize=(6.9, 1.95), gridspec_kw={"width_ratios": [1, 1.5, 1.4], "wspace": 0.42})
    # (a) extreme: weather weight in chunk 2
    ax = axes[0]
    ws = [0.0, 0.25, 0.5, 0.75, 1.0]
    ms = ["guide0.00", "guide0.25", "guide0.50", "guide0.75", "forecast"]
    ys = [ens("extreme", m)["EarthNetScore"] for m in ms if have("extreme", m)]
    ax.plot(ws[:len(ys)], ys, "-o", color=SKY, ms=3.4, lw=1.1, mfc="white", mec=SKY, mew=0.8, label="frozen dec.")
    al = [(w, ens("extreme", m, "aligned")["EarthNetScore"]) for w, m in ((0.0, "guide0.00"), (1.0, "guide1.00"))
          if have("extreme", m, "aligned")]
    if al:
        ax.plot(*zip(*al), "-o", color=NAVY, ms=3.8, lw=1.4, mfc=YELLOW, mec=NAVY, mew=0.8, label="aligned dec.")
    ax.axhline(BEST_PUBLISHED["extreme"], color=STONE, lw=0.7, ls=(0, (3, 2)))
    ax.text(0.5, BEST_PUBLISHED["extreme"] - 0.0008, "best published", ha="center", va="top",
            fontsize=6.3, color=STONE)
    ax.legend(loc="center left", bbox_to_anchor=(0.0, 0.42), frameon=False, fontsize=6.2, handlelength=1.6)
    ax.set_xlabel("Weather weight, chunk 2")
    ax.set_ylabel("ENS ↑")
    ax.set_title("(a) Extreme", color=NAVY, weight="bold", loc="left")
    ax.set_xticks(ws, ["0", ".25", ".5", ".75", "1"])
    ax.yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%.3f"))
    ax.locator_params(axis="y", nbins=4)
    ax.grid(axis="y", color="#E3E6EA", lw=0.5)

    # (b) seasonal, aligned decoder: weather and Tessera over the rollout
    ax = axes[1]
    variants = [("guide1.00", "Full", NAVY), ("guide0.00", "Weather\nfade", YELLOW),
                ("response", "Tessera\noff", SKY), ("response_fade", "Tessera off\n+ fade", SAND)]
    bars = [(m, lab, c) for m, lab, c in variants if have("seasonal", m, "aligned")]
    xs = list(range(len(bars)))
    vals = [ens("seasonal", m, "aligned")["EarthNetScore"] for m, _, _ in bars]
    ax.bar(xs, vals, color=[c for *_, c in bars], edgecolor=NAVY, lw=0.5, width=0.68)
    refs = [(BEST_PUBLISHED["seasonal"], "best published", (0, (3, 2)), STONE),
            (ens("seasonal", "persistence")["EarthNetScore"], "persistence", (0, (1, 1.2)), SLATE)]
    if have("seasonal", "seasonal_anchor"):
        refs.append((ens("seasonal", "seasonal_anchor")["EarthNetScore"], "seasonal anchor", (0, (4, 1.5, 1, 1.5)), SLATE))
    for v, lab, ls, c in refs:
        ax.axhline(v, color=c, lw=0.7, ls=ls)
        ax.text(len(bars) - 0.6, v, lab, ha="right", va="center", fontsize=5.8, color=c, zorder=5,
                bbox=dict(fc="white", ec="none", pad=0.4))
    ax.set_xticks(xs, [b[1] for b in bars], fontsize=6.0)
    allv = vals + [r[0] for r in refs]
    ax.set_ylim(min(allv) - 0.006, max(allv) + 0.006)
    ax.set_ylabel("ENS ↑")
    ax.set_title("(b) Seasonal: inputs over the rollout", color=NAVY, weight="bold", loc="left")
    ax.grid(axis="y", color="#E3E6EA", lw=0.5)
    ax.set_axisbelow(True)

    # (c) seasonal blend composition per chunk (mean over folds)
    ax = axes[2]
    bj = json.load(open(path("seasonal", "blend_oof", best_run()) / "blend_oof.json"))
    folds = list(bj["choices"].values())
    K = len(folds[0]["per_chunk"])
    model = np.zeros(K); anchor = np.zeros(K); pers = np.zeros(K); fade = np.zeros(K)
    for f in folds:
        for k, c in enumerate(f["per_chunk"]):
            a, b = c["a"], c["b"]
            model[k] += a; anchor[k] += (1 - a) * b; pers[k] += (1 - a) * (1 - b)
            fade[k] += a * (c["variant"] not in ("forecast", "guide1.00", None))
    model, anchor, pers, fade = (x / len(folds) for x in (model, anchor, pers, fade))
    x = np.arange(K)
    ax.bar(x, model - fade, color=NAVY, width=0.72, label="Model, full weather")
    ax.bar(x, fade, bottom=model - fade, color=SKY, width=0.72, label="Model, less weather")
    ax.bar(x, anchor, bottom=model, color=YELLOW, width=0.72, label="Seasonal anchor")
    ax.bar(x, pers, bottom=model + anchor, color=STONE, width=0.72, label="Persistence")
    ax.set_xticks(x, [f"{k + 1}" for k in x])
    ax.set_xlabel("Chunk (100 days each)")
    ax.set_ylabel("Blend weight")
    ax.set_ylim(0, 1)
    ax.set_title("(c) Seasonal: blend per chunk", color=NAVY, weight="bold", loc="left")
    ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.02), frameon=False, handlelength=1.0, fontsize=6.6)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"fig_weather.{ext}")
    plt.close(fig)


# ----------------------------------------------------------------------------------------- skill
def per_chunk(split, m, key, run="aligned"):
    """Per 100-day chunk mean of a per-frame horizon statistic (weighted by its valid-pixel counts)."""
    h = hz(split, m, run)
    v, n = np.array(h[key], float), np.array(h[f"n_{key}"], float)
    ok = np.isfinite(v) & (n > 0)
    return np.array([np.sum((v * n)[c][ok[c]]) / np.sum(n[c][ok[c]])
                     for c in (slice(20 * k, 20 * (k + 1)) for k in range(len(v) // 20))])


def fig_skill():
    """Skill vs lead time, aligned decoder, plain model (no blend): MAE skill over persistence and the seasonal
    anchor per 100-day chunk, and per-chunk SSIM; the model was trained to forecast 100 days."""
    if not all(have(s, m, "aligned") for s in SPLITS for m in ("guide1.00", "persistence")):
        return
    fig, axes = plt.subplots(1, 3, figsize=(6.9, 1.9), gridspec_kw={"wspace": 0.42})
    modes = [("guide1.00", "-", "o", "Tessera on"), ("response", (0, (3, 1.6)), "s", "Tessera off")]
    tracks = [("seasonal", NAVY), ("extreme", YELLOW)]
    lead = lambda n: 50 + 100 * np.arange(n)

    def trained(ax):
        ax.axvspan(0, 100, color="#EEF3F9", lw=0, zorder=0)
        ax.text(6, 0.03, "trained\nhorizon", transform=ax.get_xaxis_transform(), ha="left", va="bottom", clip_on=False,
                fontsize=5.4, color=SLATE, linespacing=0.9)

    ax = axes[0]                                                    # (a) skill over persistence
    trained(ax)
    for s, c in tracks:
        pm = per_chunk(s, "persistence", "mae")
        for m, ls, mk, _ in modes:
            if have(s, m, "aligned"):
                sk = 1 - per_chunk(s, m, "mae") / pm
                ax.plot(lead(len(sk)), sk, ls=ls, color=c, marker=mk, ms=3.2, lw=1.2, mec=NAVY, mew=0.5)
    ax.axhline(0, color=STONE, lw=0.6)
    ax.set_ylabel("MAE skill ↑")
    ax.set_title("(a) vs. persistence", color=NAVY, weight="bold", loc="left")

    ax = axes[1]                                                    # (b) skill over the seasonal anchor
    trained(ax)
    if have("seasonal", "seasonal_anchor", "aligned"):
        am = per_chunk("seasonal", "seasonal_anchor", "mae")
        for m, ls, mk, _ in modes:
            if have("seasonal", m, "aligned"):
                sk = 1 - per_chunk("seasonal", m, "mae") / am
                ax.plot(lead(len(sk)), sk, ls=ls, color=NAVY, marker=mk, ms=3.2, lw=1.2, mec=NAVY, mew=0.5)
    ax.axhline(0, color=STONE, lw=0.6)
    ax.set_title("(b) vs. same date last year", color=NAVY, weight="bold", loc="left")

    ax = axes[2]                                                    # (c) sharpness over the rollout
    trained(ax)
    for m, c, ls, mk in (("guide1.00", NAVY, "-", "o"), ("response", NAVY, (0, (3, 1.6)), "s"),
                         ("seasonal_anchor", SLATE, (0, (4, 1.5, 1, 1.5)), None),
                         ("persistence", STONE, (0, (1, 1.2)), None)):
        if have("seasonal", m, "aligned"):
            y = per_chunk("seasonal", m, "ssim")
            ax.plot(lead(len(y)), y, ls=ls, color=c, marker=mk, ms=3.2, lw=1.2, mec=NAVY, mew=0.5)
    ax.set_ylabel("SSIM ↑")
    ax.set_title("(c) Sharpness (Seasonal)", color=NAVY, weight="bold", loc="left")
    for a_ in axes:
        a_.set_xlim(0, 700)
        a_.set_xticks([0, 200, 400, 600])
        a_.set_xlabel("Lead time (days)")
        a_.grid(axis="y", color="#E3E6EA", lw=0.5)
        a_.set_axisbelow(True)
    h = [plt.Line2D([], [], color=NAVY, lw=1.2, label="Seasonal"),
         plt.Line2D([], [], color=YELLOW, lw=1.2, label="Extreme"),
         plt.Line2D([], [], color=SLATE, lw=1.2, marker="o", ms=3.2, label="Tessera on"),
         plt.Line2D([], [], color=SLATE, lw=1.2, ls=(0, (3, 1.6)), marker="s", ms=3.2, label="Tessera off"),
         plt.Line2D([], [], color=SLATE, lw=1.0, ls=(0, (4, 1.5, 1, 1.5)), label="Seasonal anchor"),
         plt.Line2D([], [], color=STONE, lw=1.0, ls=(0, (1, 1.2)), label="Persistence")]
    fig.legend(handles=h, ncol=6, loc="upper center", bbox_to_anchor=(0.5, 1.1), frameon=False, handlelength=2.2,
               columnspacing=1.2, fontsize=6.6)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"fig_skill.{ext}")
    plt.close(fig)


def main():
    OUT.mkdir(exist_ok=True)
    table_long()
    res = table_gains()
    fig_horizon()
    fig_weather()
    fig_skill()
    for k, v in res.items():
        print(k, f"{v[0]:+.4f} [{v[1][0]:+.4f}, {v[1][1]:+.4f}] tiles={v[2]}")
    print("wrote", sorted(p.name for p in OUT.iterdir()))


if __name__ == "__main__":
    main()
