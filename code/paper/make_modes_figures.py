"""Operating modes: one trained model, Tessera land prior on (forecast mode) or off (response mode).

Writes paper/figures/:
  tab_modes.tex / .png   every benchmark in both modes; the mode a benchmark's question calls for is shaded
                         (accuracy questions -> forecast mode; weather-response questions -> response mode)
  fig_modes.pdf / .png   the Tessera guidance dial b in {0, .25, .5, .75, 1}: forecast = response + b (forecast - response)
Missing results are skipped (the figure job reruns this when the evaluation chain finishes).
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402

R = Path("/nfs-stor/diaa.abuhani/eojepa")
EV, PR = R / "eval/modes_hybrid_aligned", R / "preds"
OUT = Path(__file__).resolve().parent / "figures"
NAVY, YELLOW, SKY, SAND, SLATE, STONE, ICE = "#004179", "#F3C404", "#5E8DC1", "#F9E38A", "#3B3F45", "#9AA0A6", "#EEF3F9"
plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 8, "axes.linewidth": 0.6,
                     "axes.spines.top": False, "axes.spines.right": False, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "pdf.fonttype": 42, "savefig.dpi": 400, "savefig.bbox": "tight", "savefig.pad_inches": 0.02})

# GreenEarthNet (fine-tuned hybrid, official scorer / response suite; logs/gv1-score-ft-331060.out,
# results/experiments/response/gv1_hybrid*.json). forecast = Tessera on, response = Tessera off.
GEN = {"forecast": {"r2": 0.6112, "pdc_s": 0.684}, "response": {"r2": 0.5691, "pdc_s": 0.728}}


def jget(p, *keys):
    try:
        d = json.load(open(p))
        for k in keys:
            d = d[k]
        return float(d)
    except Exception:
        return None


def bench(b, m, key):
    return jget(EV / b / f"{m}.json", "overall", key)


def ens_file(name, split, m):
    return jget(PR / name / split / f"{m}_ens.json", "EarthNetScore")


# (group, column label, higher better?, question type, getter(mode))
COLS = [
    ("EN21 (ENS)", "IID", True, "acc", lambda m: ens_file("modes_hybrid_aligned", "iid_test_split", m)),
    ("EN21 (ENS)", "OOD", True, "acc", lambda m: ens_file("modes_hybrid_aligned", "ood_test_split", m)),
    ("Extreme Summer", "N-MAE", False, "acc", lambda m: bench("extreme_summer", m, "ndvi_mae")),
    ("Extreme Summer", "DAE", False, "resp", lambda m: bench("extreme_summer", m, "drop_amplitude_error")),
    ("Seasonal pairs", "N-MAE", False, "acc", lambda m: bench("seasonal_pairs", m, "per_window_ndvi_mae")),
    ("Seasonal pairs", "DHR", True, "resp", lambda m: bench("seasonal_pairs", m, "DHR")),
    ("Seasonal pairs", "PDC", True, "resp", lambda m: bench("seasonal_pairs", m, "PDC_spearman")),
    ("GreenEarthNet", "R$^2$ (ood-t)", True, "acc", lambda m: GEN[m]["r2"]),
    ("GreenEarthNet", "PDC (ood-s)", True, "resp", lambda m: GEN[m]["pdc_s"]),
    ("Long horizon (ENS)", "Extreme", True, "acc",
     lambda m: ens_file("hybrid_aligned_long", "extreme_test_split", "guide1.00" if m == "forecast" else "response")),
    ("Long horizon (ENS)", "Seasonal", True, "acc",
     lambda m: ens_file("hybrid_aligned_long", "seasonal_test_split", "guide1.00" if m == "forecast" else "response")),
]
MODES = [("forecast", "Forecast mode (Tessera on)"), ("response", "Response mode (Tessera off)")]


def table():
    cols = [c for c in COLS if all(c[4](m) is not None for m, _ in MODES)]   # pending columns are left out
    vals = {m: [c[4](m) for c in cols] for m, _ in MODES}
    want = {"acc": "forecast", "resp": "response"}
    groups = []
    for g, *_ in cols:
        if not groups or groups[-1][0] != g:
            groups.append([g, 0])
        groups[-1][1] += 1
    arrow = lambda hb: "$\\uparrow$" if hb else "$\\downarrow$"
    tex = ["\\begin{table*}[t]", "\\centering",
           "\\caption{\\textbf{Operating modes of one model.} Forecast mode uses the Tessera land prior; response mode "
           "replaces it by the learned null token (Tessera was dropped at random in training). Shaded: the mode the "
           "benchmark's question calls for (accuracy $\\rightarrow$ forecast; weather response $\\rightarrow$ response), "
           "fixed before evaluation.}", "\\label{tab:modes}", "\\setlength{\\tabcolsep}{3.5pt}",
           "\\resizebox{\\linewidth}{!}{%", "\\begin{tabular}{l|" + "|".join("c" * n for _, n in groups) + "}",
           "\\toprule", " & " + " & ".join(f"\\multicolumn{{{n}}}{{c{'|' if i < len(groups) - 1 else ''}}}{{{g}}}"
                                          for i, (g, n) in enumerate(groups)) + " \\\\",
           "Mode & " + " & ".join(f"{c[1]}{arrow(c[2])}" for c in cols) + " \\\\", "\\midrule"]
    for m, lab in MODES:
        cells = []
        for c, v in zip(cols, vals[m]):
            t = "--" if v is None else f"{v:.3f}"
            cells.append(f"\\cellcolor{{gray!15}}{t}" if want[c[3]] == m else t)
        tex.append(f"{lab} & " + " & ".join(cells) + " \\\\")
    tex += ["\\bottomrule", "\\end{tabular}}", "\\end{table*}"]
    (OUT / "tab_modes.tex").write_text("\n".join(tex) + "\n")

    fig, ax = plt.subplots(figsize=(6.9, 1.05))
    ax.axis("off")
    x0, dx = 0.235, (1.0 - 0.235) / len(cols)
    xs = [x0 + dx * (i + 0.5) for i in range(len(cols))]
    gx = 0
    for g, n in groups:
        ax.text(x0 + dx * (gx + n / 2), 3.35, g, ha="center", va="center", fontsize=6.6, weight="bold", color=NAVY)
        ax.plot([x0 + dx * gx + 0.004, x0 + dx * (gx + n) - 0.004], [3.0, 3.0], color=STONE, lw=0.5)
        gx += n
    for x, c in zip(xs, cols):
        short = c[1].replace("R$^2$", "R²").replace(" (ood-t)", "").replace(" (ood-s)", "")
        ax.text(x, 2.55, short + ("↑" if c[2] else "↓"), ha="center", va="center", fontsize=6.4, color=SLATE)
    ax.plot([0, 1], [2.2, 2.2], color=SLATE, lw=0.6)
    for r, (m, lab) in enumerate(MODES):
        y = 1.65 - r * 0.85
        ax.text(0.0, y, lab, ha="left", va="center", fontsize=7, color=NAVY)
        for x, c, v in zip(xs, cols, vals[m]):
            if want[c[3]] == m:
                ax.add_patch(plt.Rectangle((x - dx / 2 + 0.002, y - 0.38), dx - 0.004, 0.76,
                                           color=SAND if m == "response" else ICE, lw=0, zorder=0))
            ax.text(x, y, "–" if v is None else f"{v:.3f}", ha="center", va="center", fontsize=7,
                    color=STONE if v is None else SLATE)
    ax.plot([0, 1], [0.4, 0.4], color=SLATE, lw=0.6)
    ax.set_xlim(0, 1); ax.set_ylim(0.35, 3.6)
    fig.savefig(OUT / "tab_modes.png")
    plt.close(fig)


def dial():
    bs = [("response", 0.0), ("tes_0.25", 0.25), ("tes_0.50", 0.5), ("tes_0.75", 0.75), ("forecast", 1.0)]
    panels = [("seasonal_pairs", "ENS", "DRR_mean", "Seasonal pairs", "|DRR $-$ 1| ↓"),
              ("extreme_summer", "ENS", "drop_amplitude_error", "Extreme Summer", "Drop-amplitude error ↓")]
    fig, axes = plt.subplots(1, 2, figsize=(4.8, 1.9), gridspec_kw={"wspace": 0.55})
    any_data = False
    for ax, (b, kx, ky, title, ylab) in zip(axes, panels):
        pts = [(bench(b, m, kx), bench(b, m, ky), w) for m, w in bs]
        pts = [p for p in pts if p[0] is not None and p[1] is not None]
        if ky == "DRR_mean":                                       # DRR is best at 1
            pts = [(x, abs(y - 1), w) for x, y, w in pts]
        if not pts:
            ax.text(0.5, 0.5, "pending", ha="center", va="center", transform=ax.transAxes, color=STONE)
            ax.set_title(title, color=NAVY, weight="bold", fontsize=8)
            continue
        any_data = True
        ax.plot([p[0] for p in pts], [p[1] for p in pts], "-", color=NAVY, lw=1.1, zorder=1)
        for x, y, w in pts:
            ax.scatter(x, y, s=22, color=YELLOW if 0 < w < 1 else (SAND if w == 0 else NAVY), edgecolor=NAVY,
                       lw=0.7, zorder=3)
            lab = "response" if w == 0 else ("forecast" if w == 1 else f"{w:g}")
            ax.annotate(lab, (x, y), textcoords="offset points", xytext=(5, -2) if w < 1 else (-4, 5),
                        ha="left" if w < 1 else "right", fontsize=6.2, color=NAVY if w in (0, 1) else SLATE)
        ax.margins(x=0.18, y=0.15)
        ax.xaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%.4f"))
        ax.locator_params(axis="x", nbins=3)
        ax.set_xlabel("ENS ↑", fontsize=7.5)
        ax.set_ylabel(ylab, fontsize=7.5)
        ax.set_title(title, color=NAVY, weight="bold", fontsize=8)
        ax.grid(color="#E3E6EA", lw=0.5)
        ax.set_axisbelow(True)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"fig_modes.{ext}")
    plt.close(fig)
    return any_data


def main():
    OUT.mkdir(exist_ok=True)
    table()
    print("tab_modes written; dial data:", dial())


if __name__ == "__main__":
    main()
