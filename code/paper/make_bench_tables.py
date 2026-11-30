"""Benchmark tables in the style of tab_long: EarthNet2021 IID/OOD, Extreme Summer, Seasonal pairs, GreenEarthNet.

Writes paper/figures/tab_<name>.tex (LaTeX) and tab_<name>.png (rendered preview) for
  en21      EarthNet2021 IID / OOD (official ENS, toolkit 0.3.11)
  extreme   EO-WM Extreme Summer benchmark (30-frame windows, by extreme bin)
  seasonal  EO-WM Seasonal matched-pair benchmark
  gen       GreenEarthNet (official NDVI scores + weather-response suite)
Published rows are as reported; GreenEarthNet baselines are the released weights re-scored with the same scripts as
ours (Contextformer: mean of the three released seeds). Ours: frozen / aligned EO-VAE decoder in forecast mode
(Tessera on) and the aligned model in response mode (Tessera off). Bold / underline: best / second best over published
and our rows; gray reference rows are not ranked.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import make_tables_v3 as T  # noqa: E402  (published EO-WM / EN21 numbers and our row readers)

R = Path("/nfs-stor/diaa.abuhani/eojepa")
LOGS = Path("/home/diaa.abuhani/eojepa/logs")
RESP = Path("/home/diaa.abuhani/eojepa/results/experiments/response")
SCORES = Path("/home/diaa.abuhani/eojepa/results/experiments/scores")
OUT = Path(__file__).resolve().parent / "figures"
NAVY, YELLOW, SKY, SAND, SLATE, STONE, ICE = "#004179", "#F3C404", "#5E8DC1", "#F9E38A", "#3B3F45", "#9AA0A6", "#EEF3F9"
plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 8,
                     "pdf.fonttype": 42, "savefig.dpi": 400, "savefig.bbox": "tight", "savefig.pad_inches": 0.02})
UP, DOWN, ONE = "max", "min", "one"                       # ranking direction; ONE = closest to 1
ARROW = {UP: ("$\\uparrow$", "↑"), DOWN: ("$\\downarrow$", "↓"), ONE: ("$\\rightarrow\\!1$", "→1")}
OURS_HEAD = "Latent world models (ours)"


def safe(f):
    try:
        return f()
    except (OSError, KeyError, ValueError):
        return None


# ------------------------------------------------------------------------------------------- data
def en21():
    sub = [("ENS", UP), ("MAD", UP), ("OLS", UP), ("EMD", UP), ("SSIM", UP)]
    groups = [("IID test", sub), ("OOD test", sub)]
    pub = [(n, v) for n, v in T.EN_LIT] + [
        ("Earthformer", [0.3425, 0.2749, 0.3619, 0.2701, 0.6350, 0.3252, 0.2541, 0.3580, 0.2732, 0.5269])]
    ours = [("EO-JEPA-AC, frozen decoder", safe(lambda: T.en_row("readout_hybrid_frozen", "forecast")), "ours"),
            ("EO-JEPA-AC, aligned decoder", safe(lambda: T.en_row("readout_hybrid_aligned", "forecast")), "hl"),
            ("\\quad response mode (Tessera off)", safe(lambda: T.en_row("modes_hybrid_aligned", "response")), "ours"),
            ("\\quad mean of 3 seeds (ensemble)", safe(lambda: T.en_row("seedens3_aligned", "forecast")), "ours")]
    return groups, [("Published", [(n, v, "pub") for n, v in pub]), (OURS_HEAD, ours),
                    (None, [("Persistence", T.PERS["en"], "ref")])]


def extreme():
    b = [("TN-MAE", DOWN), ("DAE", DOWN)]
    groups = [("Overall", [("ENS", UP), ("P-MAE", DOWN), ("N-MAE", DOWN)]),
              ("Low extremes", b), ("Mid extremes", b), ("High extremes", b)]
    row = lambda d, m: safe(lambda: T.ext_row(d, m))
    ours = [("EO-JEPA-AC, frozen decoder", row("ens_hybrid_frozen", "forecast"), "ours"),
            ("EO-JEPA-AC, aligned decoder", row("ens_hybrid_aligned", "forecast"), "hl"),
            ("\\quad response mode (Tessera off)", row("modes_hybrid_aligned", "response"), "ours")]
    return groups, lit_sections(T.EXT_LIT) + [(OURS_HEAD, ours), (None, [("Persistence", T.PERS["ext"], "ref")])]


def seasonal():
    groups = [("Accuracy", [("ENS", UP), ("P-MAE", DOWN), ("N-MAE", DOWN)]),
              ("Weather response", [("DRR", ONE), ("DHR", UP), ("PDC", UP)])]
    row = lambda d, m: safe(lambda: T.sea_row(d, m))
    ours = [("EO-JEPA-AC, frozen decoder", row("ens_hybrid_frozen", "forecast"), "ours"),
            ("EO-JEPA-AC, aligned decoder", row("ens_hybrid_aligned", "forecast"), "hl"),
            ("\\quad response mode (Tessera off)", row("modes_hybrid_aligned", "response"), "ours")]
    return groups, lit_sections(T.SEA_LIT) + [(OURS_HEAD, ours), (None, [("Persistence", T.PERS["sea"], "ref")])]


def lit_sections(lit):
    out = []
    for n, v in lit:
        if v is None:
            out.append((f"Published, {n.lower()}", []))
        else:
            out[-1][1].append((n, v, "pub"))
    return out


def gen_official(log, block=0):
    """ood-t / ood-s / ood-st official scores from a scoring log (block = which model in a multi-model log)."""
    rows = [json.loads(l.split(" ", 1)[1].replace("'", '"')) for l in open(log)
            if l.startswith(("ood-t_chopped {", "ood-s_chopped {", "ood-st_chopped {"))]
    t, s, st = rows[3 * block: 3 * block + 3]
    return t, s, st


def gen_resp(name):
    d = json.load(open(RESP / f"{name}.json"))
    return d["ood-t/pred/all/all_pairs"], d["ood-s/pred/all/all_pairs"]


def gen():
    groups = [("OOD-t", [("R$^2$", UP), ("RMSE", DOWN), ("NSE", UP), ("PDC", UP), ("DHR", UP)]),
              ("OOD-s", [("R$^2$", UP), ("PDC", UP), ("DHR", UP)]), ("OOD-st", [("R$^2$", UP)])]

    def row(off, resp):
        (t, s, st), (rt, rs) = off, gen_resp(resp)
        return [t["R2"], t["rmse"], t["nse"], rt["PDC"], rt["DHR"], s["R2"], rs["PDC"], rs["DHR"], st["R2"]]

    j6 = LOGS / "gen-j6s-323155.out"                    # CF s27, s42, s97, CF no weather, ConvLSTM, ConvLSTM no weather
    cf = [row(gen_official(j6, i), f"base_contextformer_contextformer6M_seed={s}") for i, s in enumerate((27, 42, 97))]
    pub = [("Contextformer (3 seeds)", [sum(c) / 3 for c in zip(*cf)], "pub"),
           ("PredRNN", row(gen_official(LOGS / "gen-j6s-predrnn_predrnn1M_seed=42-328107.out"),
                           "base_predrnn_predrnn1M_seed=42"), "pub"),
           ("SimVP", row(gen_official(LOGS / "gen-j6s-simvp_simvp6M_seed=42-328109.out"),
                         "base_simvp_simvp6M_seed=42"), "pub"),
           ("ConvLSTM", row(gen_official(j6, 4), "base_convlstm_convlstm1M_seed=42"), "pub"),
           ("Earthformer$^\\ddagger$", [0.52, 0.16, -0.13] + [None] * 6, "pub")]
    ft = LOGS / "gv1-score-ft-331060.out"                # blocks: forecast, no_tessera, no_weather, nocond
    def calibrated(m):                                   # scripts/gen/anchor_gen.py: level anchoring fitted on val
        f = lambda sp: json.load(open(SCORES / f"gv1_hybrid_{m}_anchor_{sp}_chopped.json"))
        t, s_, st = f("ood-t"), f("ood-s"), f("ood-st")
        return [t["R2"], t["rmse"], t["nse"], None, None, s_["R2"], None, None, st["R2"]]

    ours = [("EO-JEPA-AC, aligned decoder", row(gen_official(ft, 0), "gv1_hybrid"), "hl"),
            ("\\quad + level calibration (val-fitted)", safe(lambda: calibrated("forecast")), "ours"),
            ("\\quad response mode (Tessera off)", row(gen_official(ft, 1), "gv1_hybrid_weather_only"), "ours"),
            ("\\quad response mode + level calibration", safe(lambda: calibrated("no_tessera")), "ours")]
    return groups, [("Released weights, re-scored", pub), (OURS_HEAD, ours)]


TABLES = {
    "en21": (en21, "EarthNet2021 IID and OOD test tracks",
             "Official EarthNetScore and sub-scores (toolkit v0.3.11; 10 context $\\rightarrow$ 20 target frames). "
             "Published rows as reported (EarthNet2021; Diaconu et al.\\ 2022, $^\\dagger$; Earthformer, Gao et al.\\ 2022). "
             "Our single-model rows are seed 0; over 3 training seeds the aligned model scores IID $0.330 \\pm 0.001$, "
             "OOD $0.321 \\pm 0.001$; the ensemble row averages the 3 seeds' forecasts."),
    "extreme": (extreme, "Extreme Summer benchmark",
                "EO-WM benchmark (30-frame windows around summer extremes), published rows as reported by EO-WM. "
                "P-/N-MAE: pixel / NDVI MAE; TN-MAE: trough NDVI MAE; DAE: drop-amplitude error; bins by extreme severity."),
    "seasonal": (seasonal, "Seasonal matched-pair benchmark",
                 "EO-WM benchmark: same location, two years with different weather. DRR: divergence-response ratio "
                 "(best at 1); P-/N-MAE: pixel / NDVI MAE; DHR: direction hit rate; PDC: pair-difference Spearman correlation."),
    "gen": (gen, "GreenEarthNet",
            "Official NDVI scores on vegetation pixels (R$^2$, RMSE, NSE) and the weather-response suite (PDC, DHR on "
            "matched pairs). Baselines: released weights, re-scored with the same scripts as ours. $^\\ddagger$: as "
            "reported by Benson et al.\\ 2024 (ood-t only, two decimals). Ours: fine-tuned on GreenEarthNet. Level "
            "calibration: per-pixel shift towards the last clear context NDVI with one weight fitted on val\\_chopped "
            "(R$^2$ unchanged by construction; response metrics not recomputed)."),
}


# --------------------------------------------------------------------------------------- render
def ranks(groups, sections):
    cols = [d for _, sub in groups for _, d in sub]
    rows = [v for _, rs in sections for _, v, k in rs if k != "ref" and v]
    key = lambda d, x: -x if d == UP else (x if d == DOWN else abs(x - 1))
    out = []
    for j, d in enumerate(cols):
        ks = sorted({round(key(d, r[j]), 3) for r in rows if r[j] is not None})
        out.append((ks[:2], d))
    return out, key


def style(v, j, rk, key):
    if v is None:
        return None
    (best, d) = rk[j]
    k = round(key(d, v), 3)
    return "b" if best and k == best[0] else ("u" if len(best) > 1 and k == best[1] else "")


def num(v):
    return f"{v:.3f}" if v >= 0 else f"−{abs(v):.3f}"


def write_tex(name, groups, sections, title, cap, rk, key):
    ncol = 1 + sum(len(s) for _, s in groups)
    tex = ["\\begin{table*}[t]", "\\centering", f"\\caption{{\\textbf{{{title}.}} {cap} Bold: best; underline: "
           "second best; gray rows are not ranked.}", f"\\label{{tab:{name}}}", "\\setlength{\\tabcolsep}{4pt}",
           "\\resizebox{\\linewidth}{!}{%", "\\begin{tabular}{l|" + "|".join("c" * len(s) for _, s in groups) + "}",
           "\\toprule",
           "\\multirow{2}{*}{Model} & " + " & ".join(
               f"\\multicolumn{{{len(s)}}}{{c{'|' if i < len(groups) - 1 else ''}}}{{{g}}}"
               for i, (g, s) in enumerate(groups)) + " \\\\",
           " & " + " & ".join(f"{c}{ARROW[d][0]}" for _, s in groups for c, d in s) + " \\\\", "\\midrule"]
    first = True
    for head, rs in sections:
        if not first:
            tex.append("\\midrule")
        first = False
        if head:
            tex.append(f"\\multicolumn{{{ncol}}}{{l}}{{\\textit{{{head}}}}} \\\\")
        for lab, v, kind in rs:
            cells = []
            for j in range(ncol - 1):
                x = v[j] if v else None
                if x is None:
                    cells.append("--")
                    continue
                t = num(x).replace("−", "$-$")
                if kind == "ref":
                    cells.append(f"\\textcolor{{gray}}{{{t}}}")
                    continue
                st = style(x, j, rk, key)
                cells.append(f"\\textbf{{{t}}}" if st == "b" else (f"\\underline{{{t}}}" if st == "u" else t))
            nm = f"\\textcolor{{gray}}{{{lab}}}" if kind == "ref" else (f"\\textbf{{{lab}}}" if kind == "hl" else lab)
            tex.append(f"{nm} & " + " & ".join(cells) + " \\\\")
    tex += ["\\bottomrule", "\\end{tabular}}", "\\end{table*}"]
    (OUT / f"tab_{name}.tex").write_text("\n".join(tex) + "\n")


def write_png(name, groups, sections, rk, key):
    ncol = sum(len(s) for _, s in groups)
    x0 = 0.28 if ncol >= 9 else 0.36
    dx = (1.0 - x0) / ncol
    xs = [x0 + dx * (j + 0.5) for j in range(ncol)]
    n_rows = sum(len(rs) + (1 if h else 0) for h, rs in sections)
    fig, ax = plt.subplots(figsize=(6.9, 0.205 * (n_rows + 2.4)))
    ax.axis("off")
    fs = 6.9 if ncol <= 10 else 6.5
    y, j0 = 0.0, 0
    for g, s in groups:
        ax.text(x0 + dx * (j0 + len(s) / 2), y, g, ha="center", va="center", weight="bold", color=NAVY, fontsize=7.6)
        j0 += len(s)
    y += 1
    labels = [c.replace("R$^2$", "R²") + ARROW[d][1] for _, s in groups for c, d in s]
    for x, t in zip(xs, labels):
        ax.text(x, y, t, ha="center", va="center", fontsize=6.6, color=SLATE)
    ax.plot([0, 1], [y + 0.55] * 2, color=SLATE, lw=0.7)
    y_top = y + 0.55
    first = True
    for head, rs in sections:
        if not first:
            ax.plot([0, 1], [y + 0.5] * 2, color=STONE, lw=0.4)
        first = False
        if head:
            y += 1
            ax.text(0.0, y, head, ha="left", va="center", fontsize=6.9, style="italic", color=SLATE)
        for lab, v, kind in rs:
            y += 1
            if kind in ("ours", "hl"):
                ax.add_patch(plt.Rectangle((-0.005, y - 0.5), 1.01, 1.0, color=SAND if kind == "hl" else ICE,
                                           zorder=0, lw=0))
            col = STONE if kind == "ref" else (NAVY if kind in ("ours", "hl") else SLATE)
            ax.text(0.0, y, lab.replace("\\quad ", "    ").replace("$^\\ddagger$", "‡").replace("$^\\dagger$", "†"),
                    ha="left", va="center", fontsize=6.9, color=col, weight="bold" if kind == "hl" else "normal")
            for j, x in enumerate(xs):
                val = v[j] if v else None
                if val is None:
                    ax.text(x, y, "–", ha="center", va="center", fontsize=fs, color=STONE)
                    continue
                st = "g" if kind == "ref" else style(val, j, rk, key)
                ax.text(x, y, num(val), ha="center", va="center", fontsize=fs, weight="bold" if st == "b" else "normal",
                        color=STONE if st == "g" else (NAVY if st == "b" else SLATE))
                if st == "u":
                    ax.plot([x - dx * 0.36, x + dx * 0.36], [y + 0.36] * 2, color=SLATE, lw=0.5)
    ax.plot([0, 1], [y + 0.55] * 2, color=SLATE, lw=0.7)
    j0 = 0
    for g, s in groups[:-1]:
        j0 += len(s)
        ax.plot([x0 + dx * j0] * 2, [y_top, y + 0.55], color=STONE, lw=0.4)
    ax.set_xlim(0, 1)
    ax.set_ylim(y + 0.6, -0.6)
    fig.savefig(OUT / f"tab_{name}.png")
    plt.close(fig)


def main():
    OUT.mkdir(exist_ok=True)
    for name, (fn, title, cap) in TABLES.items():
        groups, sections = fn()
        rk, key = ranks(groups, sections)
        write_tex(name, groups, sections, title, cap, rk, key)
        write_png(name, groups, sections, rk, key)
        missing = [lab for _, rs in sections for lab, v, _ in rs if v is None]
        print(f"tab_{name}: written" + (f" (missing: {missing})" if missing else ""))


if __name__ == "__main__":
    main()
