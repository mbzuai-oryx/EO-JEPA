"""Methodology figure: (a) the action-conditioned latent world model, (b) long-horizon inference.
Writes paper/figures/fig_method.pdf / .png. Same palette and typography as make_long_figures.py."""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle  # noqa: E402

OUT = Path(__file__).resolve().parent / "figures"
NAVY, YELLOW = "#004179", "#F3C404"
SKY, SAND, SLATE, STONE, ICE = "#5E8DC1", "#F9E38A", "#3B3F45", "#9AA0A6", "#EEF3F9"

plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 7,
                     "pdf.fonttype": 42, "savefig.dpi": 400, "savefig.bbox": "tight", "savefig.pad_inches": 0.02})


def box(ax, x, y, w, h, text="", fc="white", ec=NAVY, tc=NAVY, ls="-", lw=0.9, fs=7, weight="normal", r=1.2,
        sub=None, z=2):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw,
                                ls=ls, zorder=z))
    if text:
        ax.text(x + w / 2, y + h / 2 + (0.9 if sub else 0), text, ha="center", va="center", color=tc, fontsize=fs,
                weight=weight, zorder=z + 1)
    if sub:
        ax.text(x + w / 2, y + h / 2 - 1.5, sub, ha="center", va="center", color=tc, fontsize=fs - 1.3,
                style="italic", zorder=z + 1)


def arrow(ax, p, q, c=SLATE, lw=0.8, ls="-", rad=0.0, head=4, z=1):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=f"-|>,head_length={head * 0.12},head_width={head * 0.07}",
                                 connectionstyle=f"arc3,rad={rad}", color=c, lw=lw, ls=ls, zorder=z,
                                 shrinkA=0, shrinkB=0))


def tok(ax, x, y, c, s=1.9, ec="white", z=3):
    ax.add_patch(Rectangle((x, y), s, s, fc=c, ec=ec, lw=0.4, zorder=z))


def stack(ax, x, y, w, h, fcs, n=3, d=1.1, ec=SLATE):
    for i in range(n):
        ax.add_patch(Rectangle((x + i * d, y + i * d), w, h, fc=fcs[i % len(fcs)], ec=ec, lw=0.5, zorder=2 + i))


def main():
    OUT.mkdir(exist_ok=True)
    fig = plt.figure(figsize=(6.9, 3.85))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 138); ax.set_ylim(0, 77); ax.axis("off")

    # ======================================================================= (a) world model
    ax.text(0.5, 75.2, "(a) Action-conditioned latent world model", fontsize=8.2, weight="bold", color=NAVY,
            va="center")
    # inputs
    stack(ax, 1.5, 61.5, 9, 6.5, ["#9DB8D9", "#7FA3CE", SKY])
    ax.text(7.2, 59.3, "Sentinel-2 context", ha="center", fontsize=6.5, color=SLATE)
    stack(ax, 1.5, 47.5, 9, 6.5, ["#FBEFB8", SAND, YELLOW])
    ax.text(7.2, 45.3, "ERA5-Land, daily", ha="center", fontsize=6.5, color=SLATE)
    for i, lab in enumerate(["DEM", "date"]):
        box(ax, 3.0 + i * 6.4, 38.4, 4.0, 4.0, "", fc="#DDE0E3", ec=STONE, r=0.6)
        ax.text(5.0 + i * 6.4, 36.5, lab, ha="center", fontsize=5.8, color=SLATE)

    # encoders
    box(ax, 19, 63.5, 16, 6.2, "DOFA ViT-B", fc="white", ls=(0, (2.5, 1.5)), sub="frozen")
    box(ax, 19, 55.5, 16, 6.2, "EO-VAE encoder", fc="white", ls=(0, (2.5, 1.5)), sub="frozen")
    box(ax, 19, 46.5, 16, 6.2, "Meteo encoder", fc=YELLOW, ec=NAVY, tc=NAVY, weight="bold", sub="dropped 15%")
    box(ax, 19, 38.2, 16, 4.6, "Embedding", fc=SAND, ec=NAVY, tc=NAVY)
    for y0 in (66.6, 58.6):
        arrow(ax, (13.8, 65.5 if y0 > 60 else 63.6), (19, y0))
    arrow(ax, (13.8, 51.0), (19, 49.6))
    arrow(ax, (13.6, 40.4), (19, 40.5))

    # token sequence: [a s z z v v] per step
    ax.text(51.0, 66.2, "one token group per 10-day step", ha="center", fontsize=6.1, color=SLATE, style="italic")
    x0, y0 = 42.0, 56.0
    box(ax, 36.6, 38.2, 2.4, 31.5, "", fc=ICE, ec=SKY, lw=0.6, r=0.8)
    ax.text(37.8, 53.9, "interleave", rotation=90, ha="center", va="center", fontsize=6.2, color=NAVY)
    arrow(ax, (39.0, 58.0), (x0 - 0.5, 58.0))
    x = x0 + 1.0
    for k, lab in enumerate(["$k{=}1$", "$k{=}2$", "$\\cdots$", "$k$"]):
        if lab == "$\\cdots$":
            ax.text(x + 1.6, y0 + 1.8, "$\\cdots$", ha="center", va="center", fontsize=8, color=SLATE)
            x += 4.4
            continue
        tok(ax, x, y0 + 2.0, YELLOW); tok(ax, x, y0, SAND)
        for j in range(2):
            tok(ax, x + 2.2 + j * 2.0, y0 + 2.0, SKY); tok(ax, x + 2.2 + j * 2.0, y0, NAVY)
        if k == 0:                                         # a cloudy token replaced by [CLD]
            tok(ax, x + 4.2, y0 + 2.0, "#D5D8DC")
        ax.text(x + 3.0, y0 + 5.3, lab, ha="center", fontsize=6.3, color=SLATE)
        ax.add_patch(Rectangle((x - 0.4, y0 - 0.4), 6.8, 4.8, fc="none", ec=STONE, lw=0.4, ls=(0, (1.5, 1)), zorder=2))
        x += 8.2
    seq_end = x - 1.4
    # legend for tokens
    leg = [(YELLOW, "action $a_k$", 43.0, 49.0), (SAND, "state", 56.0, 49.0), ("#D5D8DC", "[CLD]", 69.0, 49.0),
           (SKY, "DOFA latent $z_k$", 43.0, 45.6), (NAVY, "EO-VAE tokens $v_k$", 56.0, 45.6)]
    for c, lab, cx, cy in leg:
        tok(ax, cx, cy, c, s=1.6)
        ax.text(cx + 2.3, cy + 0.8, lab, va="center", fontsize=5.9, color=SLATE)
    # encoders -> interleave bar
    for yy in (66.6, 58.6, 49.6, 40.5):
        arrow(ax, (35, yy), (36.6, yy))

    # predictor
    px, py, pw, ph = 81, 45.5, 17, 22
    box(ax, px, py, pw, ph, "", fc=NAVY, ec=NAVY, r=1.6)
    ax.text(px + pw / 2, py + ph - 3.4, "Block-causal", ha="center", color="white", fontsize=7.4, weight="bold")
    ax.text(px + pw / 2, py + ph - 6.2, "predictor", ha="center", color="white", fontsize=7.4, weight="bold")
    g, s = 4, 1.55                                         # block-causal mask icon
    gx, gy = px + pw / 2 - g * s / 2, py + 4.2
    for r in range(g):
        for c in range(g):
            ax.add_patch(Rectangle((gx + c * s, gy + (g - 1 - r) * s), s, s, fc=YELLOW if c <= r else NAVY,
                                   ec="white", lw=0.4, zorder=4))
    ax.text(px + pw / 2, py + 2.2, "V-JEPA 2 init.", ha="center", color="#CFDCEB", fontsize=5.8, style="italic")
    arrow(ax, (seq_end, 58), (px, 58))

    # outputs
    ox, oy = 104, 57.0
    for j in range(2):
        tok(ax, ox + j * 2.0, oy + 2.0, SKY); tok(ax, ox + j * 2.0, oy, NAVY)
    ax.text(ox + 2.0, oy + 5.4, "step $k{+}1$", ha="center", fontsize=6.3, color=SLATE)
    arrow(ax, (px + pw, 58), (ox - 0.3, 58))
    # rollout loop
    ry, rx = 70.6, seq_end - 4.5                            # rollout: up, left above the predictor, down
    ax.plot([ox + 2.0, ox + 2.0, rx], [oy + 6.8, ry, ry], color=NAVY, lw=1.0, solid_capstyle="round", zorder=1)
    arrow(ax, (rx, ry), (rx, 62.6), c=NAVY, lw=1.0)
    ax.text((ox + 2.0 + rx) / 2, ry + 1.3, "autoregressive rollout", ha="center", fontsize=6.3, color=NAVY,
            style="italic")
    # loss
    box(ax, 100.5, 42.5, 15, 7.6, "L1, cloud-free", fc=ICE, ec=SKY, tc=NAVY, sub="teacher forcing + rollout", fs=6.6)
    arrow(ax, (ox + 2.0, oy - 0.3), (108, 50.1), c=SKY, ls=(0, (2, 1.5)))
    # decoder and output
    box(ax, 117, 55.5, 17.5, 6.2, "EO-VAE decoder", fc="white", ls=(0, (2.5, 1.5)), sub="frozen / aligned")
    arrow(ax, (ox + 4.2, 58), (117, 58.6))
    stack(ax, 120.5, 43.5, 8, 6, ["#B5CBE4", "#8DB0D6", SKY])
    ax.text(127.5, 40.6, "forecast frames", ha="center", fontsize=6.3, color=SLATE)
    arrow(ax, (125.7, 55.5), (125.7, 51.9))

    # separator
    ax.plot([0.5, 137.5], [33.4, 33.4], color="#D5D8DC", lw=0.6)

    # ======================================================================= (b) long horizon
    ax.text(0.5, 31.0, "(b) Long-horizon inference", fontsize=8.2, weight="bold", color=NAVY, va="center")
    ty = 18.0
    # context
    ax.add_patch(Rectangle((6, ty), 18, 6, fc="#C9D8EA", ec=SKY, lw=0.6, zorder=2))
    ax.add_patch(Rectangle((19, ty), 5, 6, fc=SKY, ec=SKY, lw=0.6, zorder=3))
    ax.text(15, ty + 3, "observed", ha="center", va="center", fontsize=6.5, color=NAVY)
    ax.text(15, ty - 2.2, "context", ha="center", fontsize=6.2, color=SLATE)
    # chunks
    cw, gap = 19.0, 4.2
    xs = [28.5 + i * (cw + gap) for i in range(4)]
    labels = ["chunk 1", "chunk 2", "$\\cdots$", "chunk $K$"]
    for i, (cx, lab) in enumerate(zip(xs, labels)):
        if lab == "$\\cdots$":
            ax.text(cx + cw / 2, ty + 3, "$\\cdots$", ha="center", va="center", fontsize=10, color=SLATE)
            continue
        box(ax, cx, ty, cw, 6, lab, fc=NAVY, ec=NAVY, tc="white", weight="bold", r=1.0)
        # weather strip (fade)
        ax.add_patch(Rectangle((cx, ty + 7.2), cw, 2.0, fc=YELLOW, ec="none", alpha=1.0 if i == 0 else 0.22,
                               zorder=2))
        # anchor blend node
        bx, by = cx + cw / 2, ty - 7.5
        ax.add_patch(Circle((bx, by), 1.9, fc="white", ec=NAVY, lw=0.8, zorder=4))
        ax.text(bx, by, "+", ha="center", va="center", fontsize=8, color=NAVY, zorder=5)
        arrow(ax, (bx, ty), (bx, by + 1.9), c=NAVY)
        tok(ax, bx - 6.6, by - 0.95, STONE, s=1.9)
        tok(ax, bx + 4.7, by - 0.95, SAND, s=1.9, ec=STONE)
        arrow(ax, (bx - 4.6, by), (bx - 1.9, by), c=STONE, head=3)
        arrow(ax, (bx + 4.6, by), (bx + 1.9, by), c=OCHRE, head=3)
        if i < 3 and labels[i + 1] != "$\\cdots$" or i == 0:
            pass
    for a_, b_ in ((24, xs[0]), (xs[0] + cw, xs[1]), (xs[1] + cw, xs[2] + 4.0), (xs[2] + cw - 4.0, xs[3])):
        arrow(ax, (a_ + 0.2, ty + 3), (b_ - 0.2, ty + 3), c=SLATE)
    ax.text(xs[0] - 0.8, ty + 8.2, "weather", ha="right", va="center", fontsize=6.2, color=NAVY)
    ax.text(xs[1] + cw / 2, ty + 11.0, "weather fade", ha="center", fontsize=6.3, color=NAVY, style="italic")
    # anchor legend
    lx, ly = 3.0, 6.5
    tok(ax, lx, ly + 1.6, STONE, s=1.7); ax.text(lx + 2.4, ly + 2.45, "persistence", va="center", fontsize=6.0, color=SLATE)
    tok(ax, lx, ly - 2.0, SAND, s=1.7, ec=STONE)
    ax.text(lx + 2.4, ly - 1.15, "seasonal anchor", va="center", fontsize=6.0, color=SLATE)
    ax.text(xs[3] + cw + 2.5, ty - 7.5, "blend weights\nfrom held-out tiles", va="center", fontsize=6.0,
            color=NAVY, style="italic", linespacing=1.1)
    # time axis
    arrow(ax, (6, 3.0), (136, 3.0), c=STONE, lw=0.6)
    ax.text(136, 1.0, "time", ha="right", fontsize=6.0, color=STONE)
    for cx in [24] + [x_ + cw for x_ in (xs[0], xs[1], xs[3])]:
        ax.plot([cx, cx], [2.3, 3.7], color=STONE, lw=0.6)
    ax.text(24, 0.6, "$t_0$", ha="center", fontsize=6.2, color=SLATE)
    ax.text(xs[0] + cw, 0.6, "+100 d", ha="center", fontsize=6.0, color=SLATE)
    ax.text(xs[1] + cw, 0.6, "+200 d", ha="center", fontsize=6.0, color=SLATE)
    ax.text(xs[3] + cw, 0.6, "+100$K$ d", ha="center", fontsize=6.0, color=SLATE)

    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"fig_method.{ext}")
    plt.close(fig)
    print("wrote", OUT / "fig_method.pdf")


OCHRE = "#B58F00"

if __name__ == "__main__":
    main()
