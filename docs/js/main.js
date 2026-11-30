/* EO-JEPA project page: header and section tracking, figure tabs, finding details, BibTeX copy and the wall of
   cubes behind the hero. Adapted from the EO-Jev project page (github.com/mbzuai-oryx/EO-Jev, MIT). */
(function () {
  "use strict";

  const $ = (s, el = document) => el.querySelector(s);
  const $$ = (s, el = document) => Array.from(el.querySelectorAll(s));
  const REDUCED = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  /* Header, section tracking, tabs ---------------------------------------- */
  function header() {
    const h = $("[data-header]");
    const onScroll = () => h.classList.toggle("is-scrolled", window.scrollY > 8);
    onScroll();
    window.addEventListener("scroll", onScroll, { passive: true });
    if (!("IntersectionObserver" in window)) return;
    const sections = $$(".side-nav a").map((a) => document.getElementById(a.getAttribute("href").slice(1))).filter(Boolean);
    const io = new IntersectionObserver((entries) => {
      for (const e of entries) {
        if (!e.isIntersecting) continue;
        $$(".side-nav a, .site-nav a").forEach((a) => a.classList.toggle("is-active", a.getAttribute("href") === "#" + e.target.id));
      }
    }, { rootMargin: "-40% 0px -55% 0px" });
    sections.forEach((s) => io.observe(s));
  }

  function tablists() {
    $$('[role="tablist"]').forEach((list) => {
      const tabs = $$('[role="tab"]', list);
      const select = (t, focus) => {
        tabs.forEach((x) => {
          const on = x === t;
          x.setAttribute("aria-selected", String(on));
          x.tabIndex = on ? 0 : -1;
          document.getElementById(x.getAttribute("aria-controls")).hidden = !on;
        });
        if (focus) t.focus();
      };
      tabs.forEach((t) => t.addEventListener("click", () => select(t)));
      list.addEventListener("keydown", (e) => {
        const i = tabs.indexOf(document.activeElement);
        if (i < 0 || (e.key !== "ArrowRight" && e.key !== "ArrowLeft")) return;
        e.preventDefault();
        select(tabs[(i + (e.key === "ArrowRight" ? 1 : tabs.length - 1)) % tabs.length], true);
      });
      select(tabs.find((t) => t.getAttribute("aria-selected") === "true") || tabs[0]);
    });
  }

  function findings() {
    $$(".finding .more-btn").forEach((b) => b.addEventListener("click", () => {
      const open = b.getAttribute("aria-expanded") !== "true";
      b.setAttribute("aria-expanded", String(open));
      b.textContent = open ? "Less" : "Details";
      b.nextElementSibling.hidden = !open;
    }));
  }

  /* BibTeX --------------------------------------------------------------- */
  function bibtex() {
    const btn = $("#copy-bib"), pre = $("#bibtex");
    btn.addEventListener("click", async () => {
      try {
        await navigator.clipboard.writeText(pre.textContent);
        btn.textContent = "Copied";
      } catch (err) {
        const range = document.createRange();
        range.selectNodeContents(pre);
        const sel = window.getSelection();
        sel.removeAllRanges();
        sel.addRange(range);
        btn.textContent = "Selected: press Ctrl+C";
      }
      setTimeout(() => { btn.textContent = "Copy"; }, 2000);
    });
  }

  /* Wall of cubes behind the hero ----------------------------------------------------------------------------
     A grid of real EarthNet2021 cubes (js/tiles.js), each a sprite of cloud-free Sentinel-2 frames in date order.
     Every tick a few tiles step to their next date, so the wall slowly changes with the seasons; the grid drifts
     (CSS). Static frames for reduced motion; ticks pause while the hero is off screen or the tab is hidden. */
  function wall() {
    const track = $("#wall"), T = window.EOJEPA_TILES;
    if (!track || !T || !T.length) return;
    const hero = track.closest(".hero");
    const MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
    const fmt = (d) => `${MONTHS[+d.slice(5, 7) - 1]} ${d.slice(0, 4)}`;
    const order = T.map((_, i) => i);
    for (let i = order.length - 1; i > 0; i--) { const j = Math.floor(Math.random() * (i + 1)); [order[i], order[j]] = [order[j], order[i]]; }
    let cells = [];
    const build = () => {
      const small = document.documentElement.clientWidth < 720;
      const cw = small ? 148 : 214, ch = small ? 190 : 262;
      const cols = Math.ceil((document.documentElement.clientWidth + 560) / cw) + 1;
      const rows = Math.ceil((hero.clientHeight + 260) / ch) + 1;
      track.style.setProperty("--cols", cols);
      track.textContent = "";
      cells = [];
      for (let k = 0; k < cols * rows; k++) {
        const t = T[order[k % order.length]];
        const cell = document.createElement("div");
        cell.className = "cell";
        const img = document.createElement("div");
        img.className = "img";
        img.style.backgroundImage = `url("${t.src}")`;
        img.style.backgroundSize = `${t.frames * 100}% 100%`;
        const badge = document.createElement("span");
        badge.className = "badge-ndvi";
        badge.textContent = "NDVI";
        const date = document.createElement("span");
        date.className = "date";
        img.append(badge, date);
        const place = document.createElement("div");
        place.className = "place";
        place.textContent = t.place;
        cell.append(img, place);
        track.append(cell);
        const c = { t, img, date, f: Math.floor(Math.random() * t.frames) };
        cells.push(c);
        show(c);
      }
    };
    const show = (c) => {
      c.img.style.backgroundPosition = `${c.t.frames > 1 ? (c.f / (c.t.frames - 1)) * 100 : 0}% 0`;
      c.date.textContent = fmt(c.t.dates[c.f]);
    };
    build();
    let w = document.documentElement.clientWidth;
    window.addEventListener("resize", () => { const v = document.documentElement.clientWidth; if (Math.abs(v - w) > 80) { w = v; build(); } });
    if (REDUCED) return;
    let onScreen = true;
    if ("IntersectionObserver" in window) new IntersectionObserver((es) => { onScreen = es[0].isIntersecting; }).observe(hero);
    setInterval(() => {
      if (!onScreen || document.hidden) return;
      const n = Math.max(1, Math.round(cells.length / 7));
      for (let i = 0; i < n; i++) {
        const c = cells[Math.floor(Math.random() * cells.length)];
        c.f = (c.f + 1) % c.t.frames;
        show(c);
      }
    }, 650);
  }

  header();
  tablists();
  findings();
  bibtex();
  wall();
})();
