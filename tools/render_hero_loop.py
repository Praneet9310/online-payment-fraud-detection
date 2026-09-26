"""
Cinematic seamless-loop background for an enterprise AI payment fraud platform.

Everything is procedural. Every animated quantity is a function of the loop
phase p = i / N built only from integer harmonics of 2*pi*p, or from frac()
along a CLOSED path, so frame N is identical to frame 0 and the loop is
mathematically seamless rather than eyeballed.

Performance notes (a 450-frame 1080p loop has to render in minutes, not hours):
  * shading happens on a 960x540 float buffer, upscaled once at the very end
  * the static base gradient is computed once and cached
  * isotropic blur commutes with a uniform affine transform, so all
    world-space layers are blurred, summed, and camera-transformed ONCE
  * wide glows come from downscale -> blur -> upscale, not huge-radius blurs
  * one ffmpeg pass emits every delivery format

Run:
    fraudenv\\Scripts\\python.exe tools\\render_hero_loop.py --preview
    fraudenv\\Scripts\\python.exe tools\\render_hero_loop.py --render
"""

import argparse
import math
import os
import subprocess
import time

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(ROOT, "frontend", "public", "background")
PREVIEW_DIR = os.path.join(ROOT, ".preview")

W, H = 1920, 1080
FPS = 30
DURATION = 15.0
NFRAMES = int(round(FPS * DURATION))          # 450 -> exactly 15.000 s
SS = 2.0                                       # shading buffer scale
CW, CH = int(W / SS), int(H / SS)             # 960 x 540

TAU = math.pi * 2.0

# ----------------------------------------------------------------- palette --
BG_TOP = (4, 9, 24)
BG_BOT = (5, 32, 42)
GLOW_TEAL = (10, 74, 86)
GLOW_BLUE = (18, 44, 96)

BLUE = (59, 130, 246)
BLUE_L = (125, 178, 255)
CYAN = (34, 211, 238)
CYAN_L = (150, 236, 250)
EMERALD = (16, 185, 129)
EMERALD_L = (110, 231, 183)
AMBER = (245, 158, 11)
RED = (239, 68, 68)

ZONE = (1398.0, 624.0)                 # analysis zone, kept off-centre
ZONE_RX, ZONE_RY = 272.0, 178.0

CLEAN_C = (W * 0.5, H * 0.5)          # centre-clean region for UI overlay
CLEAN_RX, CLEAN_RY = 700.0, 420.0


# ------------------------------------------------------------------ helpers --
def smoothstep(e0, e1, x):
    t = np.clip((np.asarray(x, dtype=np.float32) - e0) / (e1 - e0), 0.0, 1.0)
    t = t * t * (3.0 - 2.0 * t)
    return float(t) if np.ndim(x) == 0 else t


def event_u(p, p0, w):
    """0..1 progress inside an event window, else None. Seam-safe."""
    d = ((p - p0 + 0.5) % 1.0) - 0.5
    if abs(d) >= w:
        return None
    return (d + w) / (2.0 * w)


def lerp_rgb(a, b, t):
    t = max(0.0, min(1.0, t))
    return (a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t)


def catmull(pts, t):
    n = len(pts)
    t = t % 1.0
    f = t * n
    i = int(f)
    u = f - i
    p0, p1 = pts[(i - 1) % n], pts[i % n]
    p2, p3 = pts[(i + 1) % n], pts[(i + 2) % n]
    return 0.5 * (2 * p1 + (-p0 + p2) * u
                  + (2 * p0 - 5 * p1 + 4 * p2 - p3) * u * u
                  + (-p0 + 3 * p1 - 3 * p2 + p3) * u * u * u)


def polyline(pts, samples=380):
    arr = [np.asarray(pt, dtype=np.float64) for pt in pts]
    return [catmull(arr, j / samples) for j in range(samples)]


def new_layer():
    img = Image.new("RGB", (CW, CH), (0, 0, 0))
    return img, ImageDraw.Draw(img)


def blur_add(acc, layer, tight, gain, halo=0.0, halo_div=5, halo_blur=2.2):
    """Additive emissive: tight core plus an optional cheap wide halo."""
    acc += np.asarray(layer.filter(ImageFilter.GaussianBlur(tight)), np.float32) * gain
    if halo > 0.0:
        sm = layer.resize((max(8, CW // halo_div), max(8, CH // halo_div)), Image.BILINEAR)
        sm = sm.filter(ImageFilter.GaussianBlur(halo_blur)).resize((CW, CH), Image.BILINEAR)
        acc += np.asarray(sm, np.float32) * halo
    return acc


# ------------------------------------------------------------- static base --
_BASE = None
CLEAN_MASK = None
VIGNETTE = None
GRAIN = None


def base_field():
    global _BASE
    if _BASE is not None:
        return _BASE
    ys = np.linspace(0.0, 1.0, CH, dtype=np.float32)[:, None]
    top = np.array(BG_TOP, np.float32)
    bot = np.array(BG_BOT, np.float32)
    img = np.repeat(top[None, None, :] * (1 - ys)[..., None]
                    + bot[None, None, :] * ys[..., None], CW, axis=1)
    yy, xx = np.mgrid[0:CH, 0:CW].astype(np.float32)

    def radial(cx, cy, rx, ry):
        d = np.sqrt(((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2)
        return np.clip(1.0 - d, 0.0, 1.0) ** 2.1

    img += radial(CW * 0.16, CH * 1.03, CW * 0.62, CH * 0.80)[..., None] * np.array(GLOW_TEAL, np.float32) * 0.42
    img += radial(CW * 0.88, CH * -0.06, CW * 0.58, CH * 0.72)[..., None] * np.array(GLOW_BLUE, np.float32) * 0.36
    img += radial(ZONE[0] / SS, ZONE[1] / SS, 540, 410)[..., None] * np.array(CYAN, np.float32) * 0.06
    _BASE = img.astype(np.float32)
    return _BASE


def init_maps():
    global CLEAN_MASK, VIGNETTE, GRAIN
    yy, xx = np.mgrid[0:CH, 0:CW].astype(np.float32)
    d = np.sqrt(((xx - CLEAN_C[0] / SS) / (CLEAN_RX / SS)) ** 2
                + ((yy - CLEAN_C[1] / SS) / (CLEAN_RY / SS)) ** 2)
    CLEAN_MASK = (1.0 - smoothstep(0.55, 1.25, d)).astype(np.float32)
    dv = np.sqrt(((xx - CW * 0.5) / (CW * 0.78)) ** 2 + ((yy - CH * 0.5) / (CH * 0.86)) ** 2)
    VIGNETTE = (1.0 - 0.42 * smoothstep(0.55, 1.5, dv)).astype(np.float32)
    GRAIN = (np.random.default_rng(3).normal(0.0, 1.0, (CH, CW, 1)).astype(np.float32) * 1.5)


# ------------------------------------------------------------------- scene --
def camera(p):
    """Very subtle, exactly periodic camera drift plus a breathing zoom."""
    return (1.0 + 0.0075 * math.sin(TAU * p + 0.6),
            11.0 * math.sin(TAU * p),
            7.0 * math.cos(TAU * p))


def apply_camera(arr, s, dx, dy):
    """Single affine zoom/pan about frame centre, applied to the summed glow."""
    cx, cy = CW / 2.0, CH / 2.0
    a = 1.0 / s
    coeffs = (a, 0.0, cx - a * (cx + dx / SS),
              0.0, a, cy - a * (cy + dy / SS))
    img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    img = img.transform((CW, CH), Image.AFFINE, coeffs, resample=Image.BILINEAR)
    return np.asarray(img, np.float32)


NODES = [
    (168, 214), (352, 128), (556, 236), (742, 132),
    (150, 470), (296, 604), (498, 742), (700, 610),
    (208, 852), (470, 940), (742, 872), (1010, 946),
    (1180, 806), (1400, 900), (1610, 742), (1770, 566),
    (1848, 322), (1660, 176), (1420, 108), (1180, 214),
]


def node_links():
    links = []
    for i, a in enumerate(NODES):
        for dist, j in sorted((math.dist(a, b), j) for j, b in enumerate(NODES) if j != i)[:2]:
            key = (min(i, j), max(i, j))
            if key not in links and 120 < dist < 430:
                links.append(key)
    return links


LINKS = node_links()

LANE_CTRL = [
    [(120, 300), (470, 120), (980, 250), (1430, 150), (1790, 330),
     (1560, 640), (980, 520), (430, 700), (150, 620)],
    [(240, 940), (700, 830), (1180, 980), (1700, 800), (1830, 470),
     (1300, 690), (820, 700), (330, 800)],
    [(60, 520), (520, 430), (900, 640), (1398, 624), (1780, 560),
     (1200, 380), (640, 330)],
]
LANES = [polyline(c) for c in LANE_CTRL]
LANE_SPEED = [1, 1, 2]                 # integer -> closes exactly
LANE_COUNT = [7, 6, 6]
LANE_HEAD = [CYAN_L, BLUE_L, EMERALD_L]


def lane_pos(li, u):
    t = (u % 1.0) * len(LANES[li])
    i = int(t)
    f = t - i
    a, b = LANES[li][i % len(LANES[li])], LANES[li][(i + 1) % len(LANES[li])]
    return (a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f)


def lane_zone_param(li):
    best, bestd = 0.0, 1e18
    for j in range(480):
        u = j / 480.0
        x, y = lane_pos(li, u)
        dd = math.hypot(x - ZONE[0], y - ZONE[1])
        if dd < bestd:
            bestd, best = dd, u
    return best, bestd


def pick_suspicious():
    """The packet crossing the analysis zone nearest p=0.45."""
    best = None
    for li in range(3):
        uz, dist = lane_zone_param(li)
        if dist > 200:
            continue
        for j in range(LANE_COUNT[li]):
            cross = (uz - (j + 0.5) / LANE_COUNT[li] - li * 0.13) % 1.0
            if 0.22 < cross < 0.78:
                score = abs(cross - 0.45)
                if best is None or score < best[0]:
                    best = (score, li, j, cross)
    if best is None:
        li = 0
        return li, 0, (lane_zone_param(li)[0] - 0.5) % 1.0
    return best[1], best[2], best[3]


SUS_LANE, SUS_PACKET, SUS_P0 = pick_suspicious()
EVENT_W = 0.090


# ---------------------------------------------------- world-space layers ----
def layer_network(p):
    lay, d = new_layer()
    for i, j in LINKS:
        a, b = NODES[i], NODES[j]
        mx, my = (a[0] + b[0]) / 2, (a[1] + b[1]) / 2
        nx, ny = -(b[1] - a[1]), (b[0] - a[0])
        ln = math.hypot(nx, ny) or 1.0
        bow = 46 * math.sin(TAU * p + i * 0.7)
        pl = [(x / SS, y / SS) for x, y in
              polyline([a, (mx + nx / ln * bow, my + ny / ln * bow), b], 70)]
        fade = 0.35 + 0.28 * (0.5 + 0.5 * math.sin(TAU * p + i * 0.9))
        col = lerp_rgb(BLUE, CYAN, 0.5 + 0.5 * math.sin(TAU * p + j))
        d.line(pl, fill=tuple(int(v * fade * 0.62) for v in col), width=2, joint="curve")
    for idx, (nx_, ny_) in enumerate(NODES):
        x, y = nx_ / SS, ny_ / SS
        pulse = 0.5 + 0.5 * math.sin(TAU * p + idx * 0.55)
        r = 1.5 + 1.3 * pulse
        col = lerp_rgb(BLUE, EMERALD, 0.5 + 0.5 * math.sin(TAU * p + idx * 0.33))
        d.ellipse((x - r, y - r, x + r, y + r),
                  fill=tuple(int(v * (0.42 + 0.5 * pulse)) for v in col))
    return lay, 1.3, 0.62, 0.42


def layer_cards(p):
    lay, d = new_layer()
    for cx, cy, cw, ch, ph, sc in [
        (352, 300, 250, 156, 0.0, 1.00),
        (1630, 372, 214, 134, 0.35, 0.86),
        (886, 858, 196, 122, 0.70, 0.78),
        (1706, 700, 168, 105, 0.15, 0.68),
    ]:
        a = TAU * p + ph
        x = (cx + 30 * math.sin(a)) / SS
        y = (cy + 18 * math.cos(a)) / SS
        w, h = cw * sc / SS, ch * sc / SS
        edge = tuple(int(v * 0.46) for v in lerp_rgb(BLUE_L, CYAN, 0.5 + 0.5 * math.sin(a)))
        d.rectangle((x - w / 2, y - h / 2, x + w / 2, y + h / 2), outline=edge, width=2)
        d.rectangle((x - w / 2, y - h * 0.22, x + w / 2, y - h * 0.06),
                    fill=tuple(int(v * 0.32) for v in CYAN))
        d.rectangle((x - w * 0.40, y + h * 0.06, x - w * 0.24, y + h * 0.26),
                    fill=tuple(int(v * 0.36) for v in EMERALD))
        for k in range(3):
            d.line((x - w * 0.10 + k * w * 0.055, y + h * 0.16,
                    x - w * 0.10 + k * w * 0.055, y + h * 0.06),
                   fill=tuple(int(v * 0.26) for v in CYAN_L), width=2)
    return lay, 2.2, 0.46, 0.36


def layer_particles(p):
    lay, d = new_layer()
    rnd = np.random.default_rng(7)
    for band in range(3):
        depth = (band + 1) / 3.0
        for _ in range(40 + band * 26):
            fx, fy = float(rnd.uniform(0, 1)), float(rnd.uniform(0, 1))
            fk = int(rnd.integers(1, 3))
            x = (W * fx + (150 + 110 * band) * math.sin(TAU * p * fk + fx * TAU)) / SS
            y = (H * fy + (96 + 70 * band) * math.cos(TAU * p * fk + fy * TAU)) / SS
            r = (0.9 + 0.7 * depth) * 0.85
            tw = 0.30 + 0.70 * (0.5 + 0.5 * math.sin(TAU * p * (1 + band) + fx * 7.0 + fy * 3.0))
            col = lerp_rgb(CYAN, EMERALD, float(rnd.random()))
            d.ellipse((x - r, y - r, x + r, y + r),
                      fill=tuple(int(v * tw * (0.26 + 0.30 * depth)) for v in col))
    return lay, 0.9, 0.60, 0.30


def shield_path():
    cx, cy = W * 0.5 / SS, H * 0.53 / SS
    hw, hh = 356.0 / SS, 248.0 / SS
    left, right = [], []
    steps = 80
    for i in range(steps + 1):
        t = i / steps
        if t < 0.46:
            k = (0.46 - t) / 0.46
            wf = math.sqrt(max(0.0, 1.0 - k * k)) ** 0.55
        else:
            wf = (1.0 - (t - 0.46) / 0.54) ** 0.80
        y = float(cy - hh + 2 * hh * t)
        left.append((float(cx - hw * wf), y))
        right.append((float(cx + hw * wf), y))
    return left + right[::-1]


SHIELD_PTS = shield_path()


def layer_shield(p):
    lay, d = new_layer()
    breathe = 0.5 + 0.5 * math.sin(TAU * p)
    edge = lerp_rgb(BLUE, CYAN, 0.35 + 0.30 * breathe)
    d.line(SHIELD_PTS, fill=tuple(int(v * (0.36 + 0.16 * breathe)) for v in edge),
           width=2, joint="curve")
    return lay, 1.7, 0.60, 0.46


def layer_zone(p):
    lay, d = new_layer()
    zx, zy = ZONE[0] / SS, ZONE[1] / SS
    zrx, zry = ZONE_RX / SS, ZONE_RY / SS
    breathe = 0.5 + 0.5 * math.sin(TAU * p)
    d.ellipse((zx - zrx, zy - zry, zx + zrx, zy + zry),
              outline=(int(34 + 20 * breathe), int(96 + 36 * breathe),
                       int(118 + 40 * breathe)), width=2)
    for k in range(3):
        u = (p * 3.0 + k / 3.0) % 1.0
        r = 0.12 + 0.95 * u
        a = (1.0 - u) ** 1.7 * 0.62
        if a < 0.012:
            continue
        col = lerp_rgb(CYAN, BLUE_L, u)
        d.ellipse((zx - zrx * r, zy - zry * r, zx + zrx * r, zy + zry * r),
                  outline=tuple(int(v * a) for v in col), width=2)
    return lay, 1.7, 0.82, 0.62


def layer_event(p):
    u = event_u(p, SUS_P0, EVENT_W)
    lay, d = new_layer()
    if u is None:
        return None
    ev = math.sin(math.pi * u) ** 2
    zx, zy = ZONE[0] / SS, ZONE[1] / SS
    zrx, zry = ZONE_RX / SS, ZONE_RY / SS
    for off, gain in ((0.0, 0.90), (0.18, 0.62), (0.36, 0.38)):
        ru = max(0.0, u - off) / (1.0 - off)
        if ru <= 0:
            continue
        r = 0.16 + 1.42 * ru
        rise = min(ru / 0.16, 1.0)
        fall = min((1.0 - ru) / 0.32, 1.0)
        a = rise * fall * gain
        if a < 0.015:
            continue
        col = lerp_rgb(AMBER, RED, min(1.0, ru * 1.6))
        d.ellipse((zx - zrx * r, zy - zry * r, zx + zrx * r, zy + zry * r),
                  outline=tuple(int(v * a) for v in col), width=4)
    return lay, 1.5, 1.0 * ev, 1.0 * ev


def layer_streams(p):
    tail_img, tail = new_layer()
    core_img, core = new_layer()
    for li in range(3):
        count = LANE_COUNT[li]
        head = LANE_HEAD[li]
        for j in range(count):
            u = (p * LANE_SPEED[li] + (j + 0.5) / count + li * 0.13) % 1.0
            hot = (li == SUS_LANE and j == SUS_PACKET)
            eu = event_u(p, SUS_P0, EVENT_W) if hot else None
            if eu is None:
                col, gain = ((AMBER, 0.0) if hot else (head, 1.0))
            else:
                if eu < 0.34:
                    col = lerp_rgb(head, AMBER, smoothstep(0.0, 0.34, eu))
                elif eu < 0.62:
                    col = lerp_rgb(AMBER, RED, smoothstep(0.34, 0.62, eu))
                else:
                    col = lerp_rgb(RED, head, smoothstep(0.62, 1.0, eu))
                gain = 1.0 + 0.55 * math.sin(math.pi * eu)
            for k in range(9):
                x, y = lane_pos(li, (u - k * 0.0024) % 1.0)
                x, y = x / SS, y / SS
                f = (1.0 - k / 9.0) ** 2.1
                r = 0.9 + 1.5 * f
                tail.ellipse((x - r, y - r, x + r, y + r),
                             fill=tuple(int(v * f * gain) for v in col))
            hx, hy = lane_pos(li, u)
            hx, hy = hx / SS, hy / SS
            c = tuple(min(255, int(v * gain)) for v in col)
            core.ellipse((hx - 1.4, hy - 1.4, hx + 1.4, hy + 1.4), fill=c)
            core.ellipse((hx - 0.6, hy - 0.6, hx + 0.6, hy + 0.6), fill=(235, 250, 255))
    return tail_img, 1.1, 0.95, 0.55, core_img, 0.45, 1.05, 0.30


# -------------------------------------------------- screen-space ambience ----
def amb_volumetrics(p, acc):
    lay, d = new_layer()
    for i in range(3):
        base_a = 0.17 + 0.09 * i
        ang = -0.42 + 0.30 * i
        x0 = CW * (0.22 + 0.30 * i)
        length = CH * 1.9
        wdt = 200 + 70 * i
        breathe = 0.85 + 0.15 * math.sin(TAU * p + i * 1.3)
        ox = 26 * math.sin(TAU * p + i)
        d.polygon([(x0 - wdt / 2, -0.2), (x0 + wdt / 2, -0.2),
                   (x0 + math.cos(ang) * length + ox + wdt / 2.9, math.sin(ang) * length),
                   (x0 + math.cos(ang) * length + ox - wdt / 2.9, math.sin(ang) * length)],
                  fill=(int(74 * base_a * breathe), int(124 * base_a * breathe),
                        int(184 * base_a * breathe)))
    return blur_add(acc, lay, 8.0, 0.58, 0.55, 5, 2.6)


def amb_bokeh(p, acc):
    lay, d = new_layer()
    rnd = np.random.default_rng(21)
    for _ in range(9):
        fx, fy = float(rnd.uniform(0, 1)), float(rnd.uniform(0, 1))
        x = (W * fx + 60 * math.sin(TAU * p + fx * TAU)) / SS
        y = (H * fy + 40 * math.cos(TAU * p + fy * TAU)) / SS
        r = rnd.uniform(26, 74) / SS
        a = 0.06 + 0.05 * (0.5 + 0.5 * math.sin(TAU * p + fx * 5))
        col = lerp_rgb(BLUE_L, CYAN, fx)
        d.ellipse((x - r, y - r, x + r, y + r), outline=tuple(int(v * a) for v in col), width=3)
    return blur_add(acc, lay, 9.0, 0.85, 0.50, 4, 2.4)


def amb_shield_fill(p, acc):
    lay = Image.new("RGB", (CW, CH), (0, 0, 0))
    ImageDraw.Draw(lay).polygon(SHIELD_PTS, fill=(255, 255, 255))
    breathe = 0.5 + 0.5 * math.sin(TAU * p)
    acc += np.asarray(lay.filter(ImageFilter.GaussianBlur(13)), np.float32) / 255.0 \
        * 0.020 * np.array(CYAN, np.float32) * (0.85 + 0.30 * breathe)
    return acc


_GLOW_CACHE = {}


def event_falloff():
    """Normalised elliptical distance to the alert zone, cached per process."""
    if "d" not in _GLOW_CACHE:
        yy, xx = np.mgrid[0:CH, 0:CW].astype(np.float32)
        zx, zy = ZONE[0] / SS, ZONE[1] / SS
        zrx, zry = ZONE_RX / SS * 1.05, ZONE_RY / SS * 1.05
        _GLOW_CACHE["d"] = np.sqrt(((xx - zx) / zrx) ** 2 + ((yy - zy) / zry) ** 2)
    return _GLOW_CACHE["d"]


def amb_event_glow(p, acc):
    """Tight amber bloom around the suspicious flow.

    A tight Gaussian is used rather than a blurred fill so the alert reads as
    a local accent instead of lifting the whole frame and flashing the
    dashboard text that sits on top of it.
    """
    u = event_u(p, SUS_P0, EVENT_W)
    if u is None:
        return acc
    ev = math.sin(math.pi * u) ** 2
    fall = np.exp(-((event_falloff() / 0.34) ** 2)).astype(np.float32)
    acc += (fall * (0.17 * ev))[:, :, None] * np.asarray(AMBER, np.float32)
    return acc


# ------------------------------------------------------------------ frame --
def render_frame(i):
    p = i / NFRAMES
    acc = base_field().copy()

    acc = amb_volumetrics(p, acc)
    acc = amb_bokeh(p, acc)
    acc = amb_shield_fill(p, acc)
    acc = amb_event_glow(p, acc)

    # world space: blur + sum every layer, then one shared camera transform
    glow = np.zeros((CH, CW, 3), np.float32)
    for lay, tight, gain, halo in (layer_network(p), layer_cards(p),
                                   layer_particles(p), layer_shield(p), layer_zone(p)):
        glow = blur_add(glow, lay, tight, gain, halo, 5, 2.2)
    ev = layer_event(p)
    if ev is not None:
        glow = blur_add(glow, ev[0], ev[1], ev[2], ev[3], 5, 2.4)
    tail, t_tight, t_gain, t_halo, core, c_tight, c_gain, c_halo = layer_streams(p)
    glow = blur_add(glow, tail, t_tight, t_gain, t_halo, 5, 2.0)
    glow = blur_add(glow, core, c_tight, c_gain, c_halo, 5, 1.5)

    s, dx, dy = camera(p)
    acc += apply_camera(glow, s, dx, dy)
    return finish(acc, p)


def finish(acc, p):
    """Flatten + desaturate the centre so overlay UI stays readable, then grade."""
    img = Image.fromarray(np.clip(acc, 0, 255).astype(np.uint8))
    soft = img.resize((CW // 6, CH // 6), Image.BILINEAR)
    soft = soft.filter(ImageFilter.GaussianBlur(2.6)).resize((CW, CH), Image.BILINEAR)
    blurred = np.asarray(soft, np.float32)

    m = (CLEAN_MASK * 0.60)[..., None]
    out = acc * (1 - m) + blurred * m
    out *= (1.0 - 0.20 * CLEAN_MASK)[..., None]
    lum = out.mean(axis=2, keepdims=True)
    out = lum + (out - lum) * (1.0 - 0.32 * CLEAN_MASK)[..., None]
    out *= VIGNETTE[..., None]
    out += 0.35 * math.sin(TAU * p)
    out += GRAIN
    full = Image.fromarray(np.clip(out, 0, 255).astype(np.uint8)).resize((W, H), Image.BILINEAR)
    return np.asarray(full, np.uint8)


# ---------------------------------------------------------------- encoding --
def ffmpeg_exe():
    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


def ffmpeg_multi(out_dir):
    """One decode-free pass emitting 1080p MP4, 720p MP4 and VP9 WebM."""
    return [
        ffmpeg_exe(), "-y", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
        "-filter_complex", "[0:v]split=3[a][b][c];[b]scale=1280:720:flags=lanczos[b2]",
    "-map", "[a]",
    "-c:v", "libx264", "-preset", "slow", "-crf", "26", "-pix_fmt", "yuv420p",
    "-profile:v", "high", "-level", "4.1", "-g", str(FPS * 2), "-movflags", "+faststart",
    os.path.join(out_dir, "website-background.mp4"),
    "-map", "[b2]",
    "-c:v", "libx264", "-preset", "slow", "-crf", "27", "-pix_fmt", "yuv420p",
    "-profile:v", "high", "-level", "4.0", "-g", str(FPS * 2), "-movflags", "+faststart",
    os.path.join(out_dir, "website-background-720p.mp4"),
    "-map", "[c]",
    "-c:v", "libvpx-vp9", "-crf", "34", "-b:v", "0", "-row-mt", "1",
    "-cpu-used", "4", "-pix_fmt", "yuv420p",
    os.path.join(out_dir, "website-background.webm"),
    ]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preview", action="store_true")
    ap.add_argument("--render", action="store_true")
    ap.add_argument("--bench", action="store_true")
    args = ap.parse_args()
    os.makedirs(OUT_DIR, exist_ok=True)
    init_maps()
    base_field()

    if args.bench:
        t0 = time.time()
        for i in range(6):
            render_frame(200 + i)
        dt = (time.time() - t0) / 6
        print(f"{dt:.3f}s/frame -> 450 frames ~ {dt * 450 / 60:.1f} min")
        return

    if args.preview:
        os.makedirs(PREVIEW_DIR, exist_ok=True)
        picks = [0, 112, 225, 337, 449, NFRAMES,
                 int(((SUS_P0 - 0.10) % 1.0) * NFRAMES),
                 int((SUS_P0 % 1.0) * NFRAMES),
                 int(((SUS_P0 + 0.07) % 1.0) * NFRAMES)]
        for i in picks:
            Image.fromarray(render_frame(i)).save(os.path.join(PREVIEW_DIR, f"f{i:04d}.png"))
            print(f"  .preview/f{i:04d}.png  phase={i / NFRAMES:.4f}", flush=True)
        print(f"event: lane={SUS_LANE} packet={SUS_PACKET} p0={SUS_P0:.4f} +/-{EVENT_W}")
        return

    if args.render:
        t0 = time.time()
        proc = subprocess.Popen(ffmpeg_multi(OUT_DIR), stdin=subprocess.PIPE, cwd=OUT_DIR)
        for i in range(NFRAMES):
            proc.stdin.write(render_frame(i).tobytes())
            if i % 30 == 0:
                el = time.time() - t0
                print(f"  {i}/{NFRAMES}  {el / 60:.1f} min elapsed, "
                      f"eta {el / max(i, 1) * (NFRAMES - i) / 60:.1f} min", flush=True)
        proc.stdin.close()
        proc.wait()
        for name in ("fraud-network-loop-1920x1080.mp4", "fraud-network-loop-1280x720.mp4",
                     "fraud-network-loop-1920x1080.webm"):
            path = os.path.join(OUT_DIR, name)
            if os.path.exists(path):
                print(f"  {name}  {os.path.getsize(path) / 1e6:.2f} MB", flush=True)
        print(f"done in {(time.time() - t0) / 60:.1f} min", flush=True)
        return

    ap.print_help()


if __name__ == "__main__":
    main()
