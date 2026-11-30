"""One-minute demo video for the project page (docs/assets/demo/eo_jepa_demo.mp4 + poster), for a general audience.

Story: satellites show how the land changed -> pixel forecasters imitate clouds and drift -> EO-JEPA predicts the
state of the land, with weather as the action -> that makes "what if?" a question you can ask (real example: one
place, two summers, the model's forecast with each summer's weather) -> what it unlocks beyond Earth observation ->
evidence -> MBZUAI. All imagery and curves are real: the page's observed tile sprites (docs/assets/tiles) and the
EO-WM Seasonal-pair forecasts saved by eval_hybrid.py --mode compose (forecast and weather-withheld runs).
1280 x 720, 24 fps, H.264. Run on a compute node with imageio-ffmpeg: python paper/make_demo_video.py
"""
from __future__ import annotations

import datetime as dt
import json
import sys
from pathlib import Path

import imageio.v2 as imageio
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from PIL import Image  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from data.cubes import cube_latlon, parse_name  # noqa: E402
from data.weather import to_physical  # noqa: E402
from eval.windows import CSV, load_windows, window_path  # noqa: E402
from paper.make_site_tiles import nearest_town  # noqa: E402

DOCS = HERE.parents[1] / "docs"
OUT = DOCS / "assets/demo"
COMPOSE = Path("/nfs-stor/diaa.abuhani/eojepa/eval/compose_hybrid_frozen/compose/seasonal")
W, H, FPS = 1280, 720, 24
NAVY = "#0a1a2f"
L, R = 0.07, 0.93                                                        # side margins of every scene
THEMES = {  # navy for the intro and end cards, light sky blue in between
    "dark": dict(BG=NAVY, FG="#ffffff", SUB="#9fb0c3", GREEN="#3a8f5c", LAGOON="#2aa1b3", TIDE="#1a6599",
                 SAND="#e3b05c", CORAL="#e5857d"),
    "light": dict(BG="#eaf4fb", FG="#12283f", SUB="#4f6378", GREEN="#2f7d4f", LAGOON="#16798a", TIDE="#1a6599",
                  SAND="#b4730f", CORAL="#c0544a"),
}
BG = FG = SUB = GREEN = LAGOON = TIDE = SAND = CORAL = None
WHITE, MUTED = "#ffffff", "#9fb0c3"


def theme(name):
    g = globals()
    g.update(THEMES[name])
    g["WHITE"], g["MUTED"] = g["FG"], g["SUB"]
    plt.rcParams.update({"text.color": g["FG"], "axes.edgecolor": g["SUB"], "axes.labelcolor": g["SUB"],
                         "xtick.color": g["SUB"], "ytick.color": g["SUB"], "axes.facecolor": g["BG"],
                         "figure.facecolor": g["BG"]})

for f in (HERE / "fonts").glob("Lato-*.ttf"):
    font_manager.fontManager.addfont(str(f))
plt.rcParams.update({"font.family": "Lato", "mathtext.fontset": "custom", "mathtext.rm": "Lato", "mathtext.it": "Lato", "text.color": WHITE, "axes.edgecolor": MUTED, "axes.labelcolor": MUTED,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.facecolor": NAVY, "figure.facecolor": NAVY})


def ease(x):
    x = min(max(x, 0.0), 1.0)
    return x * x * (3 - 2 * x)


def fade(i, n, inn=0.6, out=0.5):
    return ease(i / (FPS * inn)) * (1 - ease((i - n + FPS * out) / (FPS * out)))


def fig():
    f = plt.figure(figsize=(W / 100, H / 100), dpi=100)
    f.patch.set_facecolor(BG)
    return f


def heading(f, kicker, title, a):
    f.text(L, 0.865, kicker, fontsize=16, color=LAGOON, fontweight="bold", alpha=a)
    f.text(L, 0.79, title, fontsize=30, fontweight="bold", color=FG, alpha=a)


def grab(f):
    f.canvas.draw()
    a = np.asarray(f.canvas.buffer_rgba())[..., :3].copy()
    plt.close(f)
    return a


# ---------------------------------------------------------------- data
def load_tiles():
    meta = json.load(open(DOCS / "assets/tiles/tiles.json"))["tiles"]
    out = []
    for t in meta:
        im = np.asarray(Image.open(DOCS / t["src"]).convert("RGB"))
        h = im.shape[0]
        out.append(({"place": t["place"], "dates": t["dates"]}, [im[:, k * h:(k + 1) * h] for k in range(t["frames"])]))
    return out


def ndvi_curve(x, valid):
    """x (4, T, H, W) B, G, R, NIR; valid (T, H, W) -> mean NDVI over valid pixels per frame (NaN if < 30 % valid)."""
    r, nir = x[2].astype(np.float32), x[3].astype(np.float32)
    v = (nir - r) / np.clip(nir + r, 1e-3, None)
    out = np.full(v.shape[0], np.nan)
    for t in range(v.shape[0]):
        m = valid[t] > 0.5
        if m.mean() >= 0.3:
            out[t] = v[t][m].mean()
    return out


def pick_pair():
    """The Seasonal pair whose observed year-to-year NDVI difference is large and best matched by the forecast."""
    uids = json.load(open(COMPOSE / "uids.json"))
    idx = {u: i for i, u in enumerate(uids)}
    gt, gv = np.load(COMPOSE / "gt.npy", mmap_mode="r"), np.load(COMPOSE / "gt_valid.npy", mmap_mode="r")
    fc, nw = np.load(COMPOSE / "forecast.npy", mmap_mode="r"), np.load(COMPOSE / "no_weather.npy", mmap_mode="r")
    pairs = pd.read_csv(CSV["seasonal"])
    best = None
    for r in pairs.itertuples():
        a, b = idx[r.window_uid_a], idx[r.window_uid_b]
        cur = {}
        for k, i in (("a", a), ("b", b)):
            v = np.asarray(gv[i, 0])
            one = np.ones_like(v)
            cur[k] = (ndvi_curve(np.asarray(gt[i]), v), ndvi_curve(np.asarray(fc[i]), one), ndvi_curve(np.asarray(nw[i]), one))
        do, df, dn = (cur["a"][j] - cur["b"][j] for j in range(3))
        ok = np.isfinite(do) & np.isfinite(df) & np.isfinite(dn)
        if ok.sum() < 8 or np.abs(do[ok]).mean() < 0.08:
            continue
        err_f = np.abs(df[ok] - do[ok]).mean()
        err_n = np.abs(dn[ok] - do[ok]).mean()
        s = err_f - 0.5 * (err_n - err_f)                                    # forecast close, no-weather clearly worse
        if best is None or s < best[0]:
            best = (s, r, cur)
    print("pair", best[1].pair_id, "score", round(best[0], 4), flush=True)
    return best[1], best[2]


def window_weather(uid):
    """Total rain (mm) and mean temperature (deg C) over the window's 100 target days, cube-grid mean."""
    w = next(x for x in load_windows("seasonal") if x["uid"] == uid)
    phys = to_physical(np.load(w["ctx"])["mesodynamic"])[5 * w["start"]:5 * w["start"] + 150][50:]
    rain = float(np.nansum(np.nanmean(phys[:, 0], (1, 2))))
    temp = float(np.nanmean(phys[:, 2]))
    start = parse_name(window_path(w))["start"] + dt.timedelta(days=50)
    return rain, temp, start


# ---------------------------------------------------------------- scenes
def mosaic_axes(f, tiles, i, alpha=1.0, cols=8, rows=4, rect=(0.0, 0.0, 1.0, 1.0)):
    x0, y0, ww, hh = rect
    cw, ch = ww / cols, hh / rows
    for r in range(rows):
        for c in range(cols):
            k = (r * cols + c) % len(tiles)
            meta, frames = tiles[k]
            fr = frames[(i // 10 + 3 * k) % len(frames)]
            ax = f.add_axes([x0 + c * cw + cw * 0.06, y0 + r * ch + ch * 0.08, cw * 0.88, ch * 0.84])
            ax.imshow(fr, alpha=alpha)
            ax.axis("off")


# ---------------------------------------------------------------- intro: the website's hero, drawn with PIL
FONTS = HERE / "fonts"
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def font(name, size, weight):
    from PIL import ImageFont
    f = ImageFont.truetype(str(FONTS / name), size)
    axes = f.get_variation_axes()
    f.set_variation_by_axes([weight if ax["name"] == b"Weight" else ax["default"] for ax in axes])
    return f


class Wall:
    """The project page hero: a drifting grid of real tiles (rounded, NDVI badge, month chip, place) under the navy
    scrim; each tile steps to its next cloud-free date on its own schedule."""
    TS, GX, GY, LAB = 150, 24, 58, 30

    def __init__(self, tiles, seed=0):
        from PIL import ImageDraw
        self.tiles, rng = tiles, np.random.default_rng(seed)
        self.cols, self.rows = W // (self.TS + self.GX) + 4, H // (self.TS + self.GY) + 3
        n = self.cols * self.rows
        self.which = rng.permutation(n) % len(tiles)
        self.phase = rng.integers(0, 40, n)
        self.offset = rng.integers(0, 30, n)
        m = Image.new("L", (self.TS, self.TS), 0)
        ImageDraw.Draw(m).rounded_rectangle([0, 0, self.TS - 1, self.TS - 1], radius=18, fill=255)
        self.mask = m
        self.f_badge, self.f_date, self.f_place = font("Figtree-Variable.ttf", 11, 700), font(
            "Figtree-Variable.ttf", 11, 500), font("Figtree-Variable.ttf", 14, 500)
        yy, xx = np.mgrid[0:H, 0:W]
        r = np.sqrt(((xx - W / 2) / (0.60 * W)) ** 2 + ((yy - 0.46 * H) / (0.52 * H)) ** 2)
        rad = np.interp(r, [0, 0.62, 1.2], [0.82, 0.64, 0.72])
        lin = np.interp(yy / H, [0, 0.22, 0.78, 1], [0.55, 0, 0, 0.85])
        self.scrim = np.clip(1 - (1 - rad) * (1 - lin), 0, 1)[..., None]

    def frame(self, i):
        from PIL import ImageDraw
        im = Image.new("RGB", (W, H), NAVY)
        d = ImageDraw.Draw(im)
        dx, dy = -40 - 0.9 * i, -30 - 0.35 * i                               # slow drift, as on the page
        k = 0
        for r in range(self.rows):
            for c in range(self.cols):
                meta, frames = self.tiles[self.which[k]]
                f = (self.offset[k] + (i + self.phase[k]) // 26) % len(frames)
                x, y = int(dx + c * (self.TS + self.GX)), int(dy + r * (self.TS + self.GY))
                k += 1
                if x > W or y > H or x < -self.TS or y < -self.TS - self.LAB:
                    continue
                tile = Image.fromarray(frames[f]).resize((self.TS, self.TS), Image.BILINEAR)
                im.paste(tile, (x, y), self.mask)
                d.rounded_rectangle([x, y, x + self.TS - 1, y + self.TS - 1], radius=18, outline=(255, 255, 255), width=1)
                d.rounded_rectangle([x + 10, y + 10, x + 50, y + 26], radius=4, fill=(58, 143, 92))
                d.text((x + 15, y + 11), "NDVI", font=self.f_badge, fill="white")
                dt_ = meta["dates"][f]
                lbl = f"{MONTHS[int(dt_[5:7]) - 1]} {dt_[:4]}"
                tw = d.textlength(lbl, font=self.f_date)
                d.rounded_rectangle([x + self.TS - tw - 20, y + self.TS - 24, x + self.TS - 8, y + self.TS - 8], radius=8,
                                    fill=(10, 26, 47))
                d.text((x + self.TS - tw - 14, y + self.TS - 23), lbl, font=self.f_date, fill="white")
                pl = meta["place"]
                d.text((x + self.TS / 2 - d.textlength(pl, font=self.f_place) / 2, y + self.TS + 7), pl,
                       font=self.f_place, fill=(232, 238, 244))
        a = np.asarray(im).astype(np.float32)
        navy = np.array([10, 26, 47], np.float32)
        return Image.fromarray((a * (1 - self.scrim) + navy * self.scrim).astype(np.uint8))


def centred(d, y, text, f, fill, alpha=1.0, glow=None):
    w = d.textlength(text, font=f)
    col = tuple(int(c) for c in fill) + (int(255 * alpha),)
    d.text(((W - w) / 2, y), text, font=f, fill=col)


def text_layer(draw_fn):
    from PIL import ImageDraw
    layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    draw_fn(ImageDraw.Draw(layer))
    return layer


def scene_intro(n_title, n_hook, wall):
    """Title over the wall, then the hook over the same, still drifting wall."""
    f_title, f_sub = font("Doto-Variable.ttf", 128, 900), font("Figtree-Variable.ttf", 30, 600)
    f_auth, f_aff = font("Figtree-Variable.ttf", 16, 500), font("Figtree-Variable.ttf", 14, 400)
    f_hook, f_small = font("Figtree-Variable.ttf", 38, 700), font("Figtree-Variable.ttf", 15, 500)
    W_, G_, M_ = (255, 255, 255), (58, 143, 92), (190, 204, 218)
    out = []
    for i in range(n_title + n_hook):
        base = wall.frame(i).convert("RGBA")
        if i >= n_title:                                                     # darker band behind the hook text
            j = i - n_title
            band = Image.new("RGBA", (W, H), (0, 0, 0, 0))
            from PIL import ImageDraw
            ImageDraw.Draw(band).rounded_rectangle([170, 235, W - 170, 460], radius=22,
                                                   fill=(10, 26, 47, int(215 * fade(j, n_hook, 0.6, 0.6))))
            base = Image.alpha_composite(base, band)
        if i < n_title:
            a = fade(i, n_title, 1.0, 0.6)

            def draw(d, a=a):
                centred(d, 215, "EO-JEPA", f_title, W_, a)
                centred(d, 375, "Learning Long-Horizon Dynamics of Earth Observation", f_sub, W_, a)
        else:
            j = i - n_title
            a = fade(j, n_hook, 0.6, 0.6)
            a2 = ease((j - FPS * 1.6) / (FPS * 0.6)) * (1 - ease((j - n_hook + FPS * 0.6) / (FPS * 0.6)))

            def draw(d, a=a, a2=a2):
                centred(d, 270, "Satellites show how the land has changed.", f_hook, W_, a)
                centred(d, 335, "Can we ask how it will change, and why?", f_hook, G_, a2)
                centred(d, 420, "Real Sentinel-2 time-lapses across Europe, 2017–2020", f_small, M_, a)
        out.append(np.asarray(Image.alpha_composite(base, text_layer(draw)).convert("RGB")))
    return out


def raw_frames(tile="31UEQ", n_clear=3, n_cloudy=3):
    """Six raw context frames of one Seasonal cube in date order: clear ones and partly cloudy ones (RGB, clouds as
    recorded, missing pixels light grey), with their dates and cloud fractions."""
    from data.cubes import cube_name
    root = Path("/nfs-stor/diaa.abuhani/eojepa/data/earthnet2021/seasonal_test_split/context") / tile
    for f in sorted(root.glob("*.npz"))[:40]:
        x = np.load(f)["highresdynamic"]                                     # (128, 128, 5, 70)
        cloud = ((x[:, :, 4] >= 0.5) | np.isnan(x[:, :, :4]).any(2)).mean((0, 1))
        clear = [t for t in range(x.shape[-1]) if cloud[t] < 0.03]
        cloudy = [t for t in range(x.shape[-1]) if 0.3 <= cloud[t] <= 0.85]
        if len(clear) >= n_clear and len(cloudy) >= n_cloudy:
            pick = sorted([clear[i] for i in np.linspace(0, len(clear) - 1, n_clear).round().astype(int)] +
                          [cloudy[i] for i in np.linspace(0, len(cloudy) - 1, n_cloudy).round().astype(int)])
            start = parse_name(cube_name(str(f)))["start"]
            out = []
            for t in pick:
                rgb = np.stack([x[:, :, 2, t], x[:, :, 1, t], x[:, :, 0, t]], -1).astype(np.float32)
                miss = np.isnan(rgb).any(-1)
                rgb = np.clip(np.nan_to_num(rgb) * 3.2, 0, 1) ** 0.85
                rgb[miss] = 0.86
                out.append(((rgb * 255).astype(np.uint8), start + dt.timedelta(days=5 * t), float(cloud[t])))
            lat, lon = cube_latlon(cube_name(str(f)))
            return out, nearest_town(lat, lon)
    raise RuntimeError("no suitable cube")


def scene_problem(n, raw):
    frames, place = raw
    out = []
    lines = ["Clouds, haze, shadows and fine texture", "change from one image to the next.", "",
             "Forecasters that imitate pixels spend", "their effort on it. Over months, errors",
             "compound and forecasts drift towards", "an average year."]
    s_px = 168                                                               # ~1.3x native 128 px: no blocky pixels
    gw, gh, gap = s_px / W, s_px / H, 16 / W
    x0 = R - 3 * gw - 2 * gap                                                # grid flush with the right margin
    y0 = 0.17
    for i in range(n):
        a = fade(i, n)
        f = fig()
        heading(f, "The problem", "Much of what a satellite sees is unpredictable", a)
        for k, s_ in enumerate(lines):
            f.text(L, 0.64 - 0.058 * k, s_, fontsize=18, color=FG if k < 2 else SUB,
                   alpha=ease((i - FPS * (0.3 + 0.3 * k)) / (FPS * 0.4)) * a)
        for k, (img, date, cl) in enumerate(frames):
            r, c = divmod(k, 3)
            ak = ease((i - FPS * (0.5 + 0.25 * k)) / (FPS * 0.4)) * a
            ax = f.add_axes([x0 + c * (gw + gap), y0 + (1 - r) * (gh + 0.075), gw, gh])
            ax.imshow(img, interpolation="lanczos", alpha=ak)
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_edgecolor(SUB); sp.set_linewidth(0.8); sp.set_alpha(ak)
            f.text(x0 + c * (gw + gap), y0 + (1 - r) * (gh + 0.075) - 0.033,
                   f"{date.strftime('%d %b %Y')} · " + ("clear" if cl < 0.03 else f"{cl * 100:.0f}% cloud"),
                   fontsize=11.5, color=SUB, alpha=ak)
        f.text(R, y0 - 0.075, f"The same fields near {place}, {frames[0][1].year}–{frames[-1][1].year}", ha="right", fontsize=12, color=SUB, alpha=a)
        out.append(grab(f))
    return out


def scene_idea(n, tiles):
    meta, frames = tiles[3]
    img = frames[len(frames) // 2]
    tok = np.asarray(Image.fromarray(img).resize((16, 16), Image.BOX))           # one value per patch
    iw, gw, ag, gg = 0.15, 0.12, 0.06, 0.05                                  # image, state, arrow gap, state gap
    ih, gh = iw * W / H, gw * W / H
    yb = 0.22
    xs = [L + iw + ag + k * (gw + gg) for k in range(4)]
    span_l, span_r = xs[0], xs[-1] + gw
    out = []
    for i in range(n):
        a = fade(i, n)
        f = fig()
        heading(f, "The idea", "Predict the state of the land, not its pixels", a)
        p1 = ease((i - FPS * 0.8) / (FPS * 0.6))
        p2 = ease((i - FPS * 4.5) / (FPS * 0.6))
        f.text(L, 0.685, "A frozen foundation model compresses each image into a compact state;", fontsize=17, color=SUB,
               alpha=p1 * a)
        f.text(L, 0.635, "EO-JEPA learns how that state evolves under the weather.", fontsize=17, color=SUB, alpha=p1 * a)
        ax = f.add_axes([L, yb, iw, ih]); ax.imshow(img, interpolation="lanczos", alpha=a); ax.axis("off")
        f.text(L + iw / 2, yb - 0.05, "an image", ha="center", fontsize=13, color=SUB, alpha=a)
        f.text(L + iw + ag / 2, yb + ih / 2 - 0.02, "→", ha="center", fontsize=32, color=SUB, alpha=p1 * a)
        for k in range(4):
            ak = ease((i - FPS * (0.8 + 0.7 * k)) / (FPS * 0.5)) * a
            ax = f.add_axes([xs[k], yb + (ih - gh) / 2, gw, gh])
            g = np.clip(tok.astype(np.float32) * (1 + 0.06 * k) + np.array([0, 10, 0]) * k, 0, 255).astype(np.uint8)
            ax.imshow(g, interpolation="nearest", alpha=ak); ax.axis("off")
            if k < 3:
                f.text(xs[k] + gw + gg / 2, yb + ih / 2 - 0.02, "→", ha="center", fontsize=24, color=GREEN, alpha=ak)
            f.text(xs[k] + gw / 2, yb + (ih - gh) / 2 - 0.045, "weather", ha="center", fontsize=13, color=SAND,
                   fontweight="bold", alpha=p2 * ak)
        f.text((span_l + span_r) / 2, yb + ih + 0.03, "the state of the land, one step every 10 days", ha="center",
               fontsize=13.5, color=SUB, alpha=p1 * a)
        f.text((span_l + span_r) / 2, 0.08, "the weather of each step is the action that drives the next state",
               ha="center", fontsize=15, color=SAND, alpha=p2 * a)
        out.append(grab(f))
    return out


def scene_whatif(n, pair, cur, wa, wb):
    lat, lon = cube_latlon(pair.cube_id + ".npz")
    place = nearest_town(lat, lon)
    days = np.arange(20) * 5 + 5
    out = []
    for i in range(n):
        a = fade(i, n)
        u = ease((i - FPS * 3.0) / (FPS * 5.0))
        t = max(1, int(round(u * 20)))
        f = fig()
        heading(f, "What it unlocks", "Weather becomes a question you can ask: what if?", a)
        f.text(L, 0.735, f"The same place near {place} in two summers with different weather: the forecasts follow the weather.",
               fontsize=15, color=MUTED, alpha=a)
        for j, (k, (rain, temp, start), col) in enumerate((("a", wa, LAGOON), ("b", wb, SAND))):
            o, p, q = cur[k]
            ax = f.add_axes([L + 0.035 + j * 0.46, 0.20, 0.365, 0.40])
            ax.set_facecolor(BG)
            ok = np.isfinite(o)
            sel = np.arange(20) < t
            ax.plot(days[ok & sel], o[ok & sel], "o", ms=6, color=FG, label="observed")
            ax.plot(days[sel], p[sel], color=col, lw=3, label="EO-JEPA, with this summer's weather")
            ax.plot(days[sel], q[sel], color=MUTED, lw=1.8, ls="--", label="EO-JEPA, weather withheld")
            ax.set_xlim(0, 105); ax.set_ylim(0.0, 0.85)
            ax.set_xlabel("days ahead", fontsize=12); ax.set_ylabel("vegetation (NDVI)", fontsize=12)
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
            ax.tick_params(labelsize=11)
            ax.legend(loc="upper right", fontsize=11, frameon=False, labelcolor=FG)
            for item in [ax] + ax.get_lines():
                item.set_alpha(a)
            f.text(L + j * 0.46, 0.655, f"{start.strftime('%B %Y')}:  {rain:.0f} mm rain,  {temp:.1f} °C",
                   fontsize=17, color=col, fontweight="bold", alpha=a)
        fa = ease((i - FPS * 8.5) / (FPS * 0.6)) * a
        f.text(0.5, 0.075, "Across 422 such pairs, predicted year-to-year differences correlate 0.59 with the observed ones,",
               ha="center", fontsize=13.5, color=MUTED, alpha=fa)
        f.text(0.5, 0.035, "twice the best prior model. Withhold the weather and it drops to 0.43.",
               ha="center", fontsize=13.5, color=MUTED, alpha=fa)
        out.append(grab(f))
    return out


def scene_uses(n):
    uses = [("Food security", "crop outlooks driven by seasonal weather forecasts", GREEN),
            ("Drought & heat", "early warning of where vegetation will suffer, and when", SAND),
            ("Wildfire", "how dry the fuel will be under the weather to come", CORAL),
            ("Water & insurance", "stress-testing regions against wet and dry seasons", LAGOON),
            ("Climate adaptation", "running landscapes forward under future climates", TIDE)]
    out = []
    for i in range(n):
        a = fade(i, n)
        f = fig()
        heading(f, "Beyond Earth observation", "Any weather sequence can drive the land forward", a)
        for k, (ttl, sub, col) in enumerate(uses):
            ak = ease((i - FPS * (0.6 + 0.6 * k)) / (FPS * 0.5)) * a
            y = 0.62 - 0.105 * k
            f.add_artist(FancyBboxPatch((L, y - 0.035), 0.006, 0.07, boxstyle="square,pad=0", transform=f.transFigure,
                                        fc=col, ec="none", alpha=ak))
            f.text(L + 0.02, y + 0.008, ttl, fontsize=20, fontweight="bold", va="center", color=FG, alpha=ak)
            f.text(0.33, y + 0.008, sub, fontsize=17, color=MUTED, va="center", alpha=ak)
        f.text(L, 0.08, "In this work the model is tested with the weather that actually happened; seasonal forecasts or "
               "climate scenarios can be plugged in the same way.", fontsize=12.5, color=MUTED,
               alpha=ease((i - FPS * 4.0) / (FPS * 0.6)) * a)
        out.append(grab(f))
    return out


def scene_numbers(n):
    items = [("+4.4", "points", "forecasting 700 days ahead,", "over the best learned model"),
             ("+1.7", "points", "on summer extremes,", "heat waves and droughts"),
             ("2×", "", "the year-to-year weather", "response of prior models"),
             ("25M", "parameters", "trained; the image", "encoders stay frozen")]
    out = []
    for i in range(n):
        a = fade(i, n)
        f = fig()
        f.text(0.5, 0.79, "What we found", ha="center", fontsize=30, fontweight="bold", color=FG, alpha=a)
        for k, (big, unit, l1, l2) in enumerate(items):
            al = ease((i - FPS * 0.4 * k) / (FPS * 0.5)) * a
            x = L + 0.1075 + 0.215 * k
            f.text(x, 0.55, big, ha="center", fontsize=56, fontweight="bold", color=[GREEN, SAND, LAGOON, TIDE][k],
                   alpha=al)
            f.text(x, 0.45, unit, ha="center", fontsize=13, color=MUTED, alpha=al)
            f.text(x, 0.38, l1, ha="center", fontsize=15, color=FG, alpha=al)
            f.text(x, 0.335, l2, ha="center", fontsize=15, color=FG, alpha=al)
        f.text(0.5, 0.15, "EarthNetScore on the EarthNet2021 and EO-WM benchmarks; forecasts use observed weather.",
               ha="center", fontsize=12.5, color=MUTED, alpha=ease((i - FPS * 2.0) / (FPS * 0.5)) * a)
        out.append(grab(f))
    return out


def scene_end(n):
    """Authors and affiliations, then the MBZUAI logo (no links)."""
    logo = Image.open(DOCS / "assets/brand/mbzuai.png").convert("RGBA")
    rgba = np.asarray(logo).copy()
    rgba[..., :3] = 255                                                       # white logo on navy
    authors = [("Diaa Addeen Abuhani", "1,2"), ("Mohamed Atef Abouelhadid", "1"), ("Muhammad Akhtar Munir", "1"),
               ("Hiyam Debary", "3"), ("Fahad Shahbaz Khan", "1,4"), ("Salman Khan", "1,5")]
    affils = r"$^1$MBZUAI     $^2$MIT     $^3$IBM     $^4$Linköping University     $^5$Australian National University"
    out = []
    for i in range(n):
        a = ease(i / (FPS * 0.8))
        f = fig()
        f.text(0.5, 0.80, "EO-JEPA", ha="center", fontsize=46, fontweight="bold", color=FG, alpha=a)
        f.text(0.5, 0.72, "Learning Long-Horizon Dynamics of Earth Observation", ha="center", fontsize=18, color=MUTED,
               alpha=a)
        for k, (name, sup) in enumerate(authors):
            row, col = divmod(k, 3)
            ak = ease((i - FPS * (0.3 + 0.15 * k)) / (FPS * 0.5))
            f.text(0.5 + 0.29 * (col - 1), 0.585 - 0.075 * row, name + r"$^{" + sup + "}$", ha="center", fontsize=19,
                   fontweight="bold", color=FG, alpha=ak)
        f.text(0.5, 0.40, affils, ha="center", fontsize=13, color=MUTED, alpha=ease((i - FPS * 1.2) / (FPS * 0.5)))
        al = ease((i - FPS * 1.6) / (FPS * 0.6))
        ax = f.add_axes([0.39, 0.09, 0.22, 0.22 * rgba.shape[0] / rgba.shape[1] * W / H])
        ax.imshow(rgba, alpha=al); ax.axis("off")
        out.append(grab(f))
    return out


def crossfade(scenes, k=FPS // 2):
    """Join scenes, blending the last k frames of each with the first k of the next."""
    out = list(scenes[0])
    for nxt in scenes[1:]:
        tail, head = out[-k:], nxt[:k]
        out = out[:-k] + [((1 - (j + 1) / (k + 1)) * t.astype(np.float32) + (j + 1) / (k + 1) * h.astype(np.float32))
                          .astype(np.uint8) for j, (t, h) in enumerate(zip(tail, head))] + list(nxt[k:])
    return out


def main():
    tiles = load_tiles()
    pair, cur = pick_pair()
    wa, wb = window_weather(pair.window_uid_a), window_weather(pair.window_uid_b)
    raw = raw_frames()
    OUT.mkdir(parents=True, exist_ok=True)
    theme("dark")
    intro = scene_intro(5 * FPS, 6 * FPS, Wall(tiles))
    theme("light")
    mid = [("problem", scene_problem(9 * FPS, raw)), ("idea", scene_idea(10 * FPS, tiles)),
           ("whatif", scene_whatif(14 * FPS, pair, cur, wa, wb)), ("uses", scene_uses(11 * FPS)),
           ("numbers", scene_numbers(8 * FPS))]
    theme("dark")
    end = scene_end(6 * FPS)
    scenes = [("intro", intro)] + mid + [("end", end)]
    frames = crossfade([s for _, s in scenes])
    w = imageio.get_writer(OUT / "eo_jepa_demo.mp4", fps=FPS, codec="libx264", quality=None, pixelformat="yuv420p",
                           ffmpeg_params=["-crf", "22", "-preset", "slow", "-movflags", "+faststart"])
    for fr in frames:
        w.append_data(fr)
    w.close()
    t0 = len(intro) + len(mid[0][1]) + len(mid[1][1]) - 2 * (FPS // 2)
    Image.fromarray(frames[t0 + 12 * FPS]).save(OUT / "eo_jepa_demo_poster.jpg", quality=88)
    json.dump({"pair": str(pair.pair_id), "weather": {"a": wa[:2], "b": wb[:2]}, "frames": len(frames), "fps": FPS,
               "scenes": [[n, len(s) / FPS] for n, s in scenes]}, open(OUT / "demo.json", "w"), indent=1, default=str)
    print("wrote", OUT / "eo_jepa_demo.mp4", len(frames) / FPS, "s", flush=True)


if __name__ == "__main__":
    main()
