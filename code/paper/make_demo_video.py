"""One-minute demo video for the project page (docs/assets/demo/eo_jepa_demo.mp4 + poster), rendered from real data.

Scenes: title (5 s) -> idea + architecture (10 s) -> one EarthNet2021 Seasonal-track cube forecast 700 days ahead,
observed vs EO-JEPA NDVI maps and the mean-NDVI curve drawn through both seasonal cycles (30 s) -> headline numbers
(10 s) -> links (5 s). 1280 x 720, 24 fps, H.264. The demo cube is chosen automatically: among sampled cubes with a
clear seasonal cycle and enough cloud-free target frames, the one whose forecast tracks the observations best.
Run on a compute node with an env that has imageio-ffmpeg: python paper/make_demo_video.py [--cube <name>]
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path

import imageio.v2 as imageio
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from data.cubes import cube_latlon, parse_name, target_path  # noqa: E402
from paper.make_site_tiles import nearest_town  # noqa: E402

SEAS = Path("/nfs-stor/diaa.abuhani/eojepa/data/earthnet2021/seasonal_test_split")
PRED = Path("/nfs-stor/diaa.abuhani/eojepa/preds/hybrid_aligned_long/seasonal_test_split/guide1.00")
DOCS = HERE.parents[1] / "docs"
OUT = DOCS / "assets/demo"
W, H, FPS = 1280, 720, 24
NAVY, INK, WHITE, MUTED = "#0a1a2f", "#12283f", "#ffffff", "#9fb0c3"
GREEN, TIDE, LAGOON, GREY = "#3a8f5c", "#1a6599", "#2aa1b3", "#6b7f95"
NDVI_CMAP = LinearSegmentedColormap.from_list("ndvi", ["#6b4f2a", "#b59b63", "#e8e0b8", "#9cc47f", "#3a8f5c", "#1f5e3a"])
CLEAR = 0.9

for f in (HERE / "fonts").glob("Lato-*.ttf"):
    font_manager.fontManager.addfont(str(f))
plt.rcParams.update({"font.family": "Lato", "text.color": WHITE, "axes.edgecolor": MUTED, "axes.labelcolor": MUTED,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.facecolor": NAVY, "figure.facecolor": NAVY})


def ease(x):
    x = min(max(x, 0.0), 1.0)
    return x * x * (3 - 2 * x)


def ndvi(x):
    r, nir = x[..., 2].astype(np.float32), x[..., 3].astype(np.float32)
    return (nir - r) / np.clip(nir + r, 1e-3, None)


def load(ctx: Path):
    """Observed (210 frames) NDVI maps with NaN where invalid, per-frame clear fraction; forecast NDVI (140)."""
    x = np.concatenate([np.load(ctx)["highresdynamic"], np.load(target_path(str(ctx)))["highresdynamic"]], -1)
    ok = (x[:, :, 4] < 0.5) & ~np.isnan(x[:, :, :4]).any(2)
    obs = ndvi(np.nan_to_num(x[:, :, :4].transpose(3, 0, 1, 2)))
    obs[~ok.transpose(2, 0, 1)] = np.nan
    name = ctx.name.replace("context_", "")
    fc = ndvi(np.load(PRED / ctx.parent.name / name)["highresdynamic"].astype(np.float32).transpose(3, 0, 1, 2))
    return obs, ok.mean((0, 1)), fc, name


def pick(n_sample: int = 25) -> Path:
    rng = np.random.default_rng(1)
    best = None
    for d in sorted((SEAS / "context").iterdir()):
        fs = sorted(d.glob("*.npz"))
        for i in rng.choice(len(fs), min(n_sample, len(fs)), replace=False):
            obs, clear, fc, _ = load(fs[i])
            good = np.flatnonzero(clear[70:] >= CLEAR)
            if len(good) < 18:
                continue
            o = np.nanmean(obs[70:][good], (1, 2))
            p = fc[good].mean((1, 2))
            amp = o.max() - o.min()
            if amp < 0.2:
                continue
            err = np.abs(o - p).mean() - 0.1 * amp
            if best is None or err < best[0]:
                best = (err, fs[i])
    print("demo cube", best[1].name, "score", round(best[0], 4), flush=True)
    return best[1]


def fig():
    f = plt.figure(figsize=(W / 100, H / 100), dpi=100)
    f.patch.set_facecolor(NAVY)
    return f


def grab(f):
    f.canvas.draw()
    a = np.asarray(f.canvas.buffer_rgba())[..., :3].copy()
    plt.close(f)
    return a


def text_card(lines, alpha=1.0):
    """lines: (y, text, size, weight, colour)."""
    f = fig()
    for y, t, s, w, c in lines:
        f.text(0.5, y, t, ha="center", va="center", fontsize=s, fontweight=w, color=c, alpha=alpha)
    return grab(f)


def scene_title(n):
    out = []
    for i in range(n):
        a = ease(i / (FPS * 1.2)) * (1 - ease((i - n + FPS * 0.6) / (FPS * 0.6)))
        out.append(text_card([(0.60, "EO-JEPA", 76, "bold", WHITE),
                              (0.47, "Learning Long-Horizon Dynamics of Earth Observation", 26, "normal", WHITE),
                              (0.33, "Diaa Addeen Abuhani · Mohamed Atef Abouelhadid · Muhammad Akhtar Munir · Hiyam Debary · "
                                     "Fahad Shahbaz Khan · Salman Khan", 13, "normal", MUTED),
                              (0.27, "MBZUAI · MIT · IBM · Linköping University · Australian National University", 12, "normal",
                               MUTED)], a))
    return out


def scene_idea(n, arch):
    out, half = [], n // 2
    pts = ["Weather is the action", "The land surface is a latent state", "Pixels are decoded only at the output"]
    for i in range(n):
        f = fig()
        if i < half:
            out_a = 1 - ease((i - half + FPS * 0.5) / (FPS * 0.5))           # fade out before the figure
            f.text(0.5, 0.78, "Forecasting vegetation for months to years", ha="center", fontsize=30, fontweight="bold",
                   alpha=out_a)
            for k, p in enumerate(pts):
                a = ease((i - FPS * (0.4 + 0.9 * k)) / (FPS * 0.5)) * out_a
                f.text(0.5, 0.58 - 0.12 * k, p, ha="center", fontsize=24, color=[WHITE, LAGOON, GREEN][k], alpha=a)
            f.text(0.5, 0.16, "Clouds, haze and texture are unpredictable. EO-JEPA rolls the state forward in latent space.",
                   ha="center", fontsize=14, color=MUTED, alpha=ease((i - FPS * 3.2) / (FPS * 0.6)) * out_a)
        else:
            a = ease((i - half) / (FPS * 0.6))
            ax = f.add_axes([0.04, 0.16, 0.92, 0.70])
            ax.imshow(arch)
            ax.axis("off")
            for im in ax.get_images():
                im.set_alpha(a)
            f.text(0.5, 0.92, "Frozen encoders define the state · ERA5-Land weather is the action · a block-causal predictor "
                   "learns the dynamics", ha="center", fontsize=14, alpha=a)
            f.text(0.5, 0.08, "Long horizons chain 100-day chunks, each starting from the previous chunk's predicted states",
                   ha="center", fontsize=13, color=MUTED, alpha=a)
        out.append(grab(f))
    return out


def scene_demo(n, obs, clear, fc, name):
    start = parse_name(name)["start"]
    date = lambda k: start + dt.timedelta(days=5 * k)                       # frame k of 210
    lat, lon = cube_latlon(name)
    place, tile = nearest_town(lat, lon), name.split("_")[0]
    good = clear >= CLEAR
    o_mean = np.array([np.nanmean(obs[k]) if good[k] else np.nan for k in range(210)])
    p_mean = fc.mean((1, 2))
    days = np.arange(210) * 5 - 350                                         # days relative to the forecast start
    out = []
    for i in range(n):
        u = ease(i / (n - FPS * 2))                                         # forecast progress, holds at the end
        t = min(139, int(round(u * 139)))
        k = 70 + t
        last = max([j for j in range(k + 1) if good[j]], default=69)        # latest clear observation
        f = fig()
        f.text(0.05, 0.93, f"One cube, 700 days ahead · near {place} ({tile})", fontsize=20, fontweight="bold")
        f.text(0.05, 0.885, "Context: one observed year. Forecast: EO-JEPA, observed ERA5-Land weather, no further images. "
               "Example cube; results over all 4,000 cubes are in the paper.", fontsize=12.5, color=MUTED)
        for j, (img, ttl, sub) in enumerate([(obs[last], "Observed", date(last).strftime("%d %b %Y")),
                                             (fc[t], "EO-JEPA forecast", f"{date(k).strftime('%d %b %Y')} · +{5 * (t + 1)} d")]):
            ax = f.add_axes([0.05 + j * 0.235, 0.36, 0.215, 0.215 * W / H])
            ax.imshow(np.where(np.isnan(img), np.nan, img), cmap=NDVI_CMAP, vmin=0.0, vmax=0.9, interpolation="bilinear")
            ax.set_facecolor("#2b3b50")
            ax.set_xticks([]); ax.set_yticks([])
            for s in ax.spines.values():
                s.set_edgecolor([WHITE, GREEN][j]); s.set_linewidth(2)
            ax.set_title(ttl, fontsize=15, color=[WHITE, GREEN][j], loc="left", pad=6)
            ax.text(0, -0.06, sub, transform=ax.transAxes, fontsize=11.5, color=MUTED, va="top")
        side = f.add_axes([0.56, 0.36, 0.40, 0.48]); side.axis("off")
        side.text(0, 0.95, "What to watch", fontsize=15, fontweight="bold", va="top")
        notes = ["The forecast greens up and browns down with the seasons,",
                 "two years after the last image it saw.",
                 "",
                 "Each 100-day chunk starts only from the previous",
                 "chunk's predicted states: the rollout never returns",
                 "to observed imagery.",
                 "",
                 "Predicted maps are smoother than real ones:",
                 "fine texture is not predictable this far ahead."]
        for j, s in enumerate(notes):
            side.text(0, 0.82 - 0.085 * j, s, fontsize=12.5, color=WHITE if s and j < 2 else MUTED, va="top")
        ax = f.add_axes([0.06, 0.07, 0.90, 0.21])
        ax.set_facecolor(NAVY)
        for c in range(1, 7):
            ax.axvline(100 * c, color="#24384f", lw=1)
        ax.axvspan(-350, 0, color="#14263b")
        ax.text(-345, 0.86, "observed context", fontsize=10, color=MUTED, va="top")
        ax.text(5, 0.86, "forecast (7 chunks of 100 days)", fontsize=10, color=GREEN, va="top")
        sel = days <= 5 * (t + 1)
        ax.plot(days[sel & good], o_mean[sel & good], "o", ms=4.5, color=WHITE, label="observed (cloud-free frames)")
        ax.plot(days[70:70 + t + 1], p_mean[:t + 1], color=GREEN, lw=2.6, label="EO-JEPA")
        ax.axvline(5 * (t + 1), color=LAGOON, lw=1.2, alpha=.8)
        ax.set_xlim(-352, 702); ax.set_ylim(0.0, 0.9)
        ax.set_ylabel("mean NDVI", fontsize=11)
        ax.set_xlabel("days from the forecast start", fontsize=11)
        ax.tick_params(labelsize=10)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.legend(loc="upper right", fontsize=10, frameon=False, labelcolor=WHITE, ncol=2, bbox_to_anchor=(1.0, 1.18))
        out.append(grab(f))
    return out


def scene_numbers(n):
    items = [("+4.4", "ENS points at 700 days", "over the best learned model"),
             ("+0.8", "ENS points at 200 days", "through the 2018 drought"),
             ("+1.7", "ENS points on Extreme Summer", "0.271 vs. 0.254"),
             ("2×", "EO-WM's year-to-year correlation", "PDC 0.587 vs. 0.294")]
    out = []
    for i in range(n):
        f = fig()
        f.text(0.5, 0.82, "Results", ha="center", fontsize=30, fontweight="bold")
        for k, (big, a, b) in enumerate(items):
            al = ease((i - FPS * 0.5 * k) / (FPS * 0.5))
            x = 0.14 + 0.24 * k
            f.text(x, 0.55, big, ha="center", fontsize=54, fontweight="bold", color=[GREEN, GREEN, LAGOON, LAGOON][k], alpha=al)
            f.text(x, 0.42, a, ha="center", fontsize=13.5, alpha=al)
            f.text(x, 0.37, b, ha="center", fontsize=12, color=MUTED, alpha=al)
        f.text(0.5, 0.16, "EarthNet2021 and EO-WM benchmarks, official EarthNetScore. Forecasts use observed weather.",
               ha="center", fontsize=12.5, color=MUTED, alpha=ease((i - FPS * 2.5) / (FPS * 0.5)))
        out.append(grab(f))
    return out


def scene_end(n):
    return [text_card([(0.62, "EO-JEPA", 56, "bold", WHITE),
                       (0.48, "diaa340.github.io/EO-JEPA", 22, "normal", GREEN),
                       (0.40, "Code: github.com/Diaa340/EO-JEPA  ·  Weights: huggingface.co/Diaa241/EO-JEPA", 15, "normal",
                        MUTED)], ease(i / (FPS * 0.8))) for i in range(n)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cube", default="", help="context file name (default: chosen automatically)")
    a = ap.parse_args()
    ctx = next((SEAS / "context").glob(f"*/{a.cube}")) if a.cube else pick()
    obs, clear, fc, name = load(ctx)
    arch = np.asarray(Image.open(DOCS / "assets/figures/fig_arch.png").convert("RGB"))
    OUT.mkdir(parents=True, exist_ok=True)
    frames = scene_title(5 * FPS) + scene_idea(10 * FPS, arch) + scene_demo(30 * FPS, obs, clear, fc, name) \
        + scene_numbers(10 * FPS) + scene_end(5 * FPS)
    w = imageio.get_writer(OUT / "eo_jepa_demo.mp4", fps=FPS, codec="libx264", quality=None,
                           ffmpeg_params=["-crf", "22", "-preset", "slow", "-pix_fmt", "yuv420p", "-movflags", "+faststart"])
    for fr in frames:
        w.append_data(fr)
    w.close()
    Image.fromarray(frames[5 * FPS + 10 * FPS + 30 * FPS - 2 * FPS]).save(OUT / "eo_jepa_demo_poster.jpg", quality=88)
    json.dump({"cube": ctx.name, "frames": len(frames), "fps": FPS}, open(OUT / "demo.json", "w"), indent=1)
    print("wrote", OUT / "eo_jepa_demo.mp4", len(frames), "frames", flush=True)


if __name__ == "__main__":
    main()
