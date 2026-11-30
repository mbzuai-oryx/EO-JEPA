"""Architecture figure (panel style: Data | Encoders | World model | Inference), with real thumbnails from one IID test
cube (paper/make_arch_thumbs.py -> figures/_arch_thumbs.npz). Writes paper/figures/fig_arch.pdf / .png.
Flame = trained, snowflake = frozen."""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, PathPatch, Rectangle  # noqa: E402
from matplotlib.path import Path as MPath  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT = HERE / "figures"
for f in (HERE / "fonts").glob("*.ttf"):
    font_manager.fontManager.addfont(str(f))
plt.rcParams.update({"font.family": "Lato", "mathtext.fontset": "cm", "font.size": 6.3, "pdf.fonttype": 42,
                     "savefig.dpi": 400, "savefig.bbox": "tight", "savefig.pad_inches": 0.02})

NAVY, YELLOW, SKY, SAND = "#004179", "#F3C404", "#5E8DC1", "#F9E38A"
INK, GREY = "#2F3237", "#7A7F87"
OPT, MET, STAT, PRED = "#3D6FB6", "#C98712", "#4E9A6A", "#C0504D"       # stream colours (arrows)
GREEN_T = "#8CC59C"
PANELS = {"inf": ("#FFF7E3", "#EBCB7A", "#FCE9B4"), "wm": ("#F5EFF7", "#C7AFD6", "#E7DAF0"),
          "enc": ("#EEF3FA", "#9DB8D9", "#D4E2F3"), "data": ("#F5F5F5", "#BDBDBD", "#E6E6E6")}


# ----------------------------------------------------------------------------------------------- primitives
def rpoly(pts, r):
    """Closed path through pts with corners rounded by r (a number, or one radius per corner; 0 = sharp)."""
    pts = np.asarray(pts, float)
    n = len(pts)
    rs = np.broadcast_to(np.asarray(r, float), (n,))
    verts, codes = [], []
    for i in range(n):
        p, a, b = pts[i], pts[i - 1], pts[(i + 1) % n]
        ua, ub = (a - p) / np.linalg.norm(a - p), (b - p) / np.linalg.norm(b - p)
        A, B = p + rs[i] * ua, p + rs[i] * ub
        verts += [A, p, B]
        codes += [MPath.MOVETO if i == 0 else MPath.LINETO, MPath.CURVE3, MPath.CURVE3]
    verts.append(verts[0]); codes.append(MPath.CLOSEPOLY)
    return MPath(verts, codes)


def trap(ax, cx, cy, w, hl, hr, fc, ec, lw=1.1, z=3):
    pts = [(cx - w / 2, cy - hl / 2), (cx + w / 2, cy - hr / 2), (cx + w / 2, cy + hr / 2), (cx - w / 2, cy + hl / 2)]
    ax.add_patch(PathPatch(rpoly(pts, 1.6), fc=fc, ec=ec, lw=lw, zorder=z))


def rbox(ax, x, y, w, h, fc="white", ec=GREY, lw=0.9, r=1.0, ls="-", z=3):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw, ls=ls,
                                zorder=z))


def panel(ax, x0, y0, x1, y1, key, title):
    fc, ec, hfc = PANELS[key]
    w = len(title) * 1.55 + 3.4
    h = 5.6                                                   # title tab flush in the sharp top-right corner
    ax.add_patch(PathPatch(rpoly([(x0, y0), (x1, y0), (x1, y1), (x0, y1)], [2.6, 2.6, 0.0, 2.6]), fc=fc, ec=ec,
                           lw=0.8, zorder=0))
    ax.add_patch(PathPatch(rpoly([(x1 - w, y1 - h), (x1, y1 - h), (x1, y1), (x1 - w, y1)], [0.9, 0.0, 0.0, 0.0]),
                           fc=hfc, ec=ec, lw=0.8, zorder=1))
    ax.text(x1 - w / 2, y1 - h / 2, title, ha="center", va="center", fontsize=8, color=INK, zorder=2)


def arrow(ax, p, q, c=GREY, lw=1.0, ls="-", head=4.5, z=2, rad=0.0):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=f"-|>,head_length={head * 0.1},head_width={head * 0.06}",
                                 connectionstyle=f"arc3,rad={rad}", color=c, lw=lw, ls=ls, zorder=z,
                                 shrinkA=0, shrinkB=0, joinstyle="miter", capstyle="butt"))


def path_arrow(ax, pts, c=GREY, lw=1.0, ls="-", z=2):
    xs, ys = zip(*pts)
    ax.plot(xs[:-1], ys[:-1], color=c, lw=lw, ls=ls, zorder=z, solid_joinstyle="round", solid_capstyle="butt")
    arrow(ax, pts[-2], pts[-1], c=c, lw=lw, ls=ls, z=z)


def flame(ax, x, y, s=2.6, z=6):
    """Trained module: flame, bottom centre at (x, y), height s."""
    c4 = MPath.CURVE4
    outer = [(0, 0), (-.38, 0), (-.45, .32), (-.28, .58), (-.24, .45), (-.12, .42), (-.1, .5),
             (-.12, .72), (.02, .88), (.06, 1.0), (.3, .8), (.45, .5), (.38, .28), (.32, .08), (.18, 0), (0, 0)]
    codes = [MPath.MOVETO] + [c4] * 15
    for k, (sc, col) in enumerate(((1.0, "#F07A1E"), (0.55, "#FFD23F"))):
        v = np.array(outer) * sc * s + [x, y + (0.04 * s if k else 0)]
        ax.add_patch(PathPatch(MPath(v, codes), fc=col, ec="none", zorder=z + k))


def snow(ax, x, y, r=1.25, c="#4FA3D9", z=6):
    """Frozen module: snowflake centred at (x, y)."""
    kw = dict(color=c, lw=0.75, solid_capstyle="round", zorder=z)
    for ang in np.deg2rad([90, 150, 210, 270, 330, 30]):
        d = np.array([np.cos(ang), np.sin(ang)])
        ax.plot([x, x + r * d[0]], [y, y + r * d[1]], **kw)
        m = np.array([x, y]) + 0.55 * r * d
        for s_ in (+1, -1):
            b = np.array([np.cos(ang + s_ * 0.8), np.sin(ang + s_ * 0.8)])
            ax.plot([m[0], m[0] + 0.38 * r * b[0]], [m[1], m[1] + 0.38 * r * b[1]], **kw)


def thumb(ax, img, x, y, s, ec=OPT, lw=0.9, z=3, interp="bilinear", **kw):
    ax.imshow(img, extent=[x, x + s, y, y + s], zorder=z, interpolation=interp, **kw)
    ax.add_patch(Rectangle((x, y), s, s, fc="none", ec=ec, lw=lw, zorder=z + 0.5))


def stack(ax, imgs, x, y, s, d=1.3, ec=OPT, z=3):
    """imgs front-first; back copies offset up-right like a stack of frames."""
    for i in reversed(range(len(imgs))):
        thumb(ax, imgs[i], x + i * d, y + i * d, s, ec=ec, z=z + (len(imgs) - i))


def tok(ax, x, y, c, s=2.2, z=5, two=None):
    ax.add_patch(Rectangle((x, y), s, s, fc=c, ec="white", lw=0.4, zorder=z))
    if two:                                                     # lower half in a second colour
        ax.add_patch(Rectangle((x, y), s, s / 2, fc=two, ec="none", lw=0, zorder=z + 0.1))
        ax.add_patch(Rectangle((x, y), s, s, fc="none", ec="white", lw=0.4, zorder=z + 0.2))


def label(ax, x, y, t, fs=6.3, c=INK, **kw):
    ax.text(x, y, t, fontsize=fs, color=c, zorder=8, **kw)


# ----------------------------------------------------------------------------------------------- figure
def main():
    T = np.load(OUT / "_arch_thumbs.npz")
    ctx, tgt, fc = (T[k].astype(np.float32) for k in ("ctx", "tgt", "fc"))
    W, H = 200, 84
    fig = plt.figure(figsize=(7.0, 7.0 * H / W))
    ax = fig.add_axes([0, 0, 1, 1])

    # ============================================================== Data
    panel(ax, 1, 1, 35, 82, "data", "Data")
    stack(ax, list(ctx[::-1]), 3, 57, 12)                       # last context frame in front
    label(ax, 3, 53.2, "Sentinel-2 context $x_{1:K_c}$", fs=5.9)
    cm = LinearSegmentedColormap.from_list("wx", [NAVY, SKY, "#F4F4F4", SAND, MET])
    era = np.clip(T["era"].astype(np.float32), -2.5, 2.5)
    ax.imshow(era, extent=[3, 33, 38.5, 46], cmap=cm, vmin=-2.5, vmax=2.5, interpolation="nearest", zorder=3)
    ax.add_patch(Rectangle((3, 38.5), 30, 7.5, fc="none", ec=MET, lw=0.9, zorder=3.5))
    t0 = 3 + 30 * 90 / 240
    ax.plot([t0, t0], [38.5, 46], color=INK, lw=0.6, ls=(0, (1.5, 1)), zorder=4)
    label(ax, 3, 35.2, "Weather $w$: ERA5-Land", fs=5.9)
    CY = 22.0                                                   # context row
    thumb(ax, T["tess"].astype(np.float32), 3, CY - 4.5, 9.0, ec=STAT, interp="nearest")
    label(ax, 13.6, CY + 1.0, "Context $c$: Tessera", fs=5.9, va="bottom")

    # ============================================================== Encoders
    panel(ax, 37, 1, 72, 82, "enc", "Encoders")
    EX = 49
    rbox(ax, 39.2, 50.4, 19.6, 25.6, fc="none", ec=OPT, lw=0.6, ls=(0, (2, 1.4)), r=1.4, z=2)
    label(ax, 57.0, 52.4, "$E$", fs=7.2, ha="center", va="center", c=OPT)
    # icon inside the top-left corner, text below it (the trapezoid narrows to the right)
    for cy, name, sub, fcol, ec, frozen in ((69, "DOFA", "ViT-B", "#DCE8F6", OPT, True),
                                            (57, "EO-VAE", "encoder", "#DCE8F6", OPT, True),
                                            (42.2, "$g_\\phi$", "causal conv", "#FBEBC8", MET, False)):
        trap(ax, EX, cy, 14, 11, 6.5, fcol, ec)
        label(ax, EX - 1.0, cy - 0.4, name, fs=8.4 if name.startswith("$") else 7, ha="center", va="center",
              weight="bold")
        if frozen:
            snow(ax, EX - 5.3, cy + 3.6, r=0.9)
        else:
            flame(ax, EX - 5.3, cy + 2.6, s=2.2)
    rbox(ax, EX - 4.5, CY - 2.6, 9, 5.2, fc="#DDEFE2", ec=STAT, lw=1.0, r=1.0)
    label(ax, EX, CY, "$f_c$", fs=8.2, ha="center", va="center")
    flame(ax, EX + 4.5, CY + 1.3, s=2.2)
    snow(ax, 41.0, 7.6, r=0.9)
    label(ax, 42.6, 7.6, "frozen", fs=5.3, va="center")
    flame(ax, 54.0, 6.4, s=2.2)
    label(ax, 55.6, 7.6, "trained", fs=5.3, va="center")
    # data -> encoders, into the centre of each block
    ax.plot([17.9, 20.5], [63.0, 63.0], color=OPT, lw=1.0, zorder=2)
    ax.plot([20.5, 20.5], [57.0, 69.0], color=OPT, lw=1.0, zorder=2, solid_capstyle="butt")
    arrow(ax, (20.5, 69.0), (EX - 7, 69.0), c=OPT)
    arrow(ax, (20.5, 57.0), (EX - 7, 57.0), c=OPT)
    arrow(ax, (33, 42.2), (EX - 7, 42.2), c=MET)
    arrow(ax, (12.0, CY), (EX - 4.5, CY), c=STAT)

    # ============================================================== World model
    panel(ax, 74, 1, 150, 82, "wm", "World model")
    BX = 76.6
    rbox(ax, BX, 4, 2.6, 70, fc="white", ec="#C7AFD6", lw=0.8, r=1.2)
    label(ax, BX + 1.3, 39, "interleave per 10-day step", fs=5.4, ha="center", va="center", rotation=90, c=NAVY)
    outs = [(69, "$z_k$", OPT, EX + 7), (57, "$v_k$", OPT, EX + 7), (42.2, "$a_k$", MET, EX + 7),
            (CY, "$c$", STAT, EX + 4.5)]
    for y, t, c, x0 in outs:
        arrow(ax, (x0, y), (BX, y), c=c)
        label(ax, 64.5, y + 1.0, t, fs=7.2, ha="center", va="bottom")
    # token sequence, centred on the predictor
    PX, PY = 122.0, 52.0
    SY = PY - 1.1
    arrow(ax, (BX + 2.6, PY), (81.3, PY), c=NAVY)
    groups = [("$c$", [GREEN_T, GREEN_T, GREEN_T], 82.0), ("$k{=}1$", None, 90.0), ("$k$", None, 103.0)]
    for lab, cols, gx in groups:
        if cols:
            for j, c in enumerate(cols):
                tok(ax, gx + j * 2.2, SY, c)
        else:
            tok(ax, gx, SY, YELLOW)
            tok(ax, gx + 2.2, SY, SKY, two=NAVY)
            tok(ax, gx + 4.4, SY, "#D5D8DC" if lab == "$k{=}1$" else SKY, two=None if lab == "$k{=}1$" else NAVY)
        gw = 6.6
        ax.add_patch(Rectangle((gx - 0.5, SY - 0.5), gw + 1.0, 3.2, fc="none", ec=GREY, lw=0.45,
                               ls=(0, (1.6, 1)), zorder=4))
        label(ax, gx + gw / 2, SY + 3.6, lab, fs=6.6, ha="center", va="bottom")
    label(ax, 99.3, PY, "$\\cdots$", fs=8, ha="center", va="center", c=GREY)
    # legend
    leg = [(YELLOW, None, "action $a_k$", 82.0, 44.2), (SKY, NAVY, "state $s_k{=}(z_k, v_k)$, per patch", 82.0, 40.6),
           (GREEN_T, None, "context $c$", 82.0, 37.0), ("#D5D8DC", None, "[CLD]", 97.5, 37.0)]
    for c, c2, t, x, y in leg:
        tok(ax, x, y, c, s=1.8, two=c2)
        label(ax, x + 2.6, y + 0.9, t, fs=5.5, va="center")
    # predictor f_theta
    trap(ax, PX, PY, 13, 26, 17, "#F8DAD8", PRED, lw=1.2)
    label(ax, PX - 0.6, 59.0, "$f_\\theta$", fs=11, ha="center", va="center")
    label(ax, PX - 0.6, 52.6, "25M params", fs=5.3, ha="center", va="center", c=INK)
    g, s = 4, 1.25
    gx, gy = PX - 0.6 - g * s / 2, 43.6
    for r in range(g):
        for c in range(g):
            ax.add_patch(Rectangle((gx + c * s, gy + (g - 1 - r) * s), s, s, fc=PRED if c <= r else "white",
                                   ec="#E7A9A6", lw=0.35, zorder=5))
    flame(ax, PX - 4.4, 61.4, s=2.1)
    label(ax, PX - 0.6, 36.6, "V-JEPA 2-AC architecture", fs=5.0, ha="center", va="center", c=PRED, style="italic")
    arrow(ax, (110.6, PY), (PX - 6.5, PY), c=NAVY)
    # heads and outputs: s_hat_{k+1} = (z_hat, v_hat)
    for y, h, o in ((56.5, "$h_z$", "$\\hat z_{k{+}1}$"), (47.5, "$h_v$", "$\\hat v_{k{+}1}$")):
        arrow(ax, (PX + 6.5, y), (131.0, y), c=PRED)
        rbox(ax, 131.0, y - 2.4, 6.2, 4.8, fc="#F8DAD8", ec=PRED, lw=1.0, r=0.9)
        label(ax, 134.1, y, h, fs=7.8, ha="center", va="center")
        arrow(ax, (137.2, y), (139.6, y), c=PRED)
        label(ax, 140.0, y, o, fs=8.0, va="center")
    label(ax, 143.3, 52.0, "$\\hat s_{k{+}1}$", fs=6.4, ha="center", va="center", c=PRED)
    # rollout loop (into the top of the last step group)
    path_arrow(ax, [(143.3, 59.6), (143.3, 70.5), (108.9, 70.5), (108.9, SY + 2.9)], c=NAVY, lw=1.1)
    label(ax, 126.1, 71.6, "autoregressive rollout", fs=5.8, ha="center", va="bottom", c=NAVY, style="italic")
    # loss
    rbox(ax, 117.0, 15.5, 30.0, 9.0, fc="white", ec=PRED, lw=1.0, r=1.2)
    label(ax, 132.0, 20.0, "$\\mathcal{L}=\\|\\hat z-\\bar z\\|_1+\\|\\hat v-\\bar v\\|_1$", fs=6.8, ha="center",
          va="center")
    # both outputs feed the loss: collector right of the outputs, into the top of the loss box
    ax.plot([147.0, 148.6, 148.6, 132.0, 132.0], [56.5, 56.5, 31.0, 31.0, 29.4], color=PRED, lw=1.0,
            ls=(0, (2.4, 1.4)), zorder=2)
    arrow(ax, (132.0, 29.6), (132.0, 24.5), c=PRED, lw=1.1, head=6.5)               # solid head: a dashed one is not legible
    ax.plot([148.6], [47.5], marker="o", ms=2.4, color=PRED, zorder=3)
    # targets: frozen encoders E on the future frames (training only)
    stack(ax, list(tgt), 82.0, 15.8, 8.5, d=1.1)
    label(ax, 82.0, 12.5, "future frames $x_{k+1}$", fs=5.6)
    arrow(ax, (93.0, 20.0), (98.6, 20.0), c=OPT)
    trap(ax, 103.6, 20.0, 10, 8, 5, "#DCE8F6", OPT, lw=1.0)
    label(ax, 103.4, 19.8, "$E$", fs=7.6, ha="center", va="center", weight="bold")
    snow(ax, 100.3, 21.9, r=0.8)
    ax.plot([108.6, 114.4], [20.0, 20.0], color=GREY, lw=1.0, ls=(0, (2.4, 1.4)), zorder=2)
    arrow(ax, (114.2, 20.0), (117.0, 20.0), c=GREY, lw=1.1, head=6.5)
    label(ax, 112.8, 21.1, "$\\bar z, \\bar v$", fs=7.0, ha="center", va="bottom")
    label(ax, 112.8, 19.1, "sg", fs=5.0, ha="center", va="top", style="italic")

    # ============================================================== Inference
    panel(ax, 152, 1, 199, 82, "inf", "Inference")
    path_arrow(ax, [(147.2, 47.5), (153.0, 47.5), (153.0, 63.0), (154.6, 63.0)], c=PRED)
    trap(ax, 160.8, 63.0, 12.4, 8.0, 14.0, "#DCE8F6", OPT)
    label(ax, 161.6, 62.6, "EO-VAE", fs=5.9, ha="center", va="center", weight="bold")
    flame(ax, 157.0, 64.6, s=2.2)
    arrow(ax, (167.0, 63.0), (169.3, 63.0), c=OPT)
    S, xs = 8.2, [169.4, 178.2, 187.0]
    for i, x in enumerate(xs):
        thumb(ax, fc[i], x, 58.8, S, ec=NAVY)
        thumb(ax, tgt[i], x, 49.4, S, ec=GREY)
        label(ax, x + S / 2, 68.4, f"+{(int(T['ti'][i]) + 1) * 5} d", fs=5.4, ha="center", va="bottom")
    label(ax, 197.1, 62.9, "forecast", fs=4.8, ha="center", va="center", c=NAVY, rotation=-90)
    label(ax, 197.1, 53.3, "observed", fs=4.8, ha="center", va="center", rotation=-90)
    # long horizon
    ax.plot([154.5, 197], [45.2, 45.2], color="#D5D8DC", lw=0.6, zorder=1)
    label(ax, 154.5, 41.0, "Long horizon: chunked rollout", fs=6.2, va="center", weight="bold", c=NAVY)
    cx, cw = [154.8, 165.6, 183.4], 9.0
    for i, (x, t) in enumerate(zip(cx, ["chunk 1", "chunk 2", "chunk $K$"])):
        rbox(ax, x, 30.0, cw, 5.0, fc=NAVY, ec=NAVY, r=0.8)
        label(ax, x + cw / 2, 32.5, t, fs=5.3, ha="center", va="center", c="white")
        ax.add_patch(Rectangle((x, 35.8), cw, 1.2, fc=MET, ec="none", alpha=[1.0, 0.4, 0.12][i], zorder=3))
        arrow(ax, (x + cw / 2, 30.0), (x + cw / 2, 25.6), c=NAVY, lw=0.8)
    arrow(ax, (cx[0] + cw, 32.5), (cx[1], 32.5), c=NAVY, lw=0.8)
    arrow(ax, (cx[1] + cw, 32.5), (177.3, 32.5), c=NAVY, lw=0.8)
    label(ax, 179.4, 32.5, "$\\cdots$", fs=8, ha="center", va="center", c=GREY)
    arrow(ax, (181.4, 32.5), (cx[2], 32.5), c=NAVY, lw=0.8)
    label(ax, 179.4, 36.4, "weather", fs=4.8, ha="center", va="center", c=MET, style="italic")
    rbox(ax, 154.5, 13.6, 42.5, 11.8, fc="white", ec=NAVY, lw=0.8, r=1.0)
    label(ax, 175.75, 19.5, "$a\\,\\hat x+(1{-}a)\\,[\\,b\\,x^{\\mathrm{seas}}+(1{-}b)\\,x^{\\mathrm{pers}}]$",
          fs=6.9, ha="center", va="center")
    # time axis
    arrow(ax, (154.8, 8.0), (197.0, 8.0), c=GREY, lw=0.6, head=3.5)
    for x, t in ((154.8, "$t_0$"), (163.8, "+100 d"), (174.6, "+200 d"), (192.4, "+100$K$ d")):
        ax.plot([x, x], [7.3, 8.7], color=GREY, lw=0.6, zorder=2)
        label(ax, x, 5.9, t, fs=5.0, ha="center", va="top", c=GREY)

    ax.set_xlim(0, W); ax.set_ylim(0, H); ax.set_aspect("equal"); ax.axis("off")
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"fig_arch.{ext}")
    plt.close(fig)
    print("wrote", OUT / "fig_arch.pdf", "cube", str(T["cube"]))


if __name__ == "__main__":
    main()
