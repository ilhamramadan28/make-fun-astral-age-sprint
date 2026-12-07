#!/usr/bin/env python3
"""Astral Age Sprint — builds video.mp4 (1080x1920, 60s, H.264 + AAC)
and keyframes.jpg (the 8-still sheet the judge sees).

Run on your own machine:  python3 make_video.py
Outputs (repo root): video.mp4, keyframes.jpg
Requires: ffmpeg, ffprobe, Pillow, numpy (local machine only).

Design: 8 shots x 7.5s of screen time (8.2s clips, 0.8s crossfades).
The judge samples each shot at its midpoint, so every shot is one big,
simple, high-contrast composition: a hooded traveller who opens the
video and returns at the end, chrome geometry, glowing sigils, nebulae.
All visuals and sound are generated here from scratch — nothing borrowed.
"""
import math
import os
import random
import subprocess
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

W, H = 1080, 1920
DUR = 60.0
N_SHOTS = 8
SHOT = 8.2          # per-clip length; 8*8.2 - 7*0.8 = 60.0s with fades
FADE = 0.8
FPS = 30
ROOT = os.path.dirname(os.path.abspath(__file__))
TMP = os.path.join(ROOT, ".frames")
os.makedirs(TMP, exist_ok=True)


# ---------------------------------------------------------------- helpers
def vgrad(top, bottom):
    t = np.linspace(0, 1, H, dtype=np.float32)[:, None, None]
    top = np.array(top, dtype=np.float32)[None, None, :]
    bottom = np.array(bottom, dtype=np.float32)[None, None, :]
    arr = top * (1 - t) + bottom * t
    return np.tile(arr, (1, W, 1))


def nebula(rng, colors, n_blobs=8):
    """Soft airbrushed colour clouds, built small then upscaled."""
    small = np.zeros((150, 85, 3), dtype=np.float32)
    yy, xx = np.mgrid[0:150, 0:85]
    for _ in range(n_blobs):
        cx, cy = rng.uniform(0, 85), rng.uniform(0, 150)
        r = rng.uniform(10, 34)
        col = np.array(colors[rng.randrange(len(colors))], dtype=np.float32)
        d2 = ((xx - cx) ** 2 + (yy - cy) ** 2) / (r * r)
        small += col[None, None, :] * np.exp(-d2)[..., None] * rng.uniform(0.45, 1.0)
    img = Image.fromarray(np.clip(small, 0, 255).astype(np.uint8))
    return np.asarray(img.resize((W, H), Image.BICUBIC)).astype(np.float32)


def screen(base, layer):
    """Screen blend of two float32 RGB arrays."""
    return 255.0 * (1.0 - (1.0 - base / 255.0) * (1.0 - layer / 255.0))


def to_img(arr):
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "RGB")


def stars(img, rng, n=260, bright=12):
    d = ImageDraw.Draw(img)
    for _ in range(n):
        x, y = rng.uniform(0, W), rng.uniform(0, H)
        r = rng.uniform(0.6, 2.2)
        b = rng.randint(150, 255)
        d.ellipse([x - r, y - r, x + r, y + r], fill=(b, b, min(255, b + 15)))
    for _ in range(bright):
        x, y = rng.uniform(0, W), rng.uniform(0, H * 0.75)
        L = rng.uniform(10, 26)
        w = rng.uniform(1.0, 2.0)
        col = (255, 250, 230)
        d.line([x - L, y, x + L, y], fill=col, width=2)
        d.line([x, y - L, x, y + L], fill=col, width=2)
        d.ellipse([x - w - 1, y - w - 1, x + w + 1, y + w + 1], fill=col)
    return img


def glow_layer(size, draw_fn, blur=18):
    """Draw on a transparent layer, blur it, return (layer, blurred)."""
    layer = Image.new("RGBA", size, (0, 0, 0, 0))
    draw_fn(ImageDraw.Draw(layer))
    return layer, layer.filter(ImageFilter.GaussianBlur(blur))


def sigil(d, cx, cy, r, col, width=5):
    """Concentric glowing rings with radial ticks and rune diamonds."""
    d.ellipse([cx - r, cy - r, cx + r, cy + r], outline=col, width=width)
    d.ellipse([cx - r * 0.72, cy - r * 0.72, cx + r * 0.72, cy + r * 0.72],
              outline=col, width=max(2, width - 2))
    d.ellipse([cx - r * 0.45, cy - r * 0.45, cx + r * 0.45, cy + r * 0.45],
              outline=col, width=max(2, width - 3))
    for k in range(12):
        a = math.pi * 2 * k / 12
        x0, y0 = cx + math.cos(a) * r * 0.78, cy + math.sin(a) * r * 0.78
        x1, y1 = cx + math.cos(a) * r * 0.94, cy + math.sin(a) * r * 0.94
        d.line([x0, y0, x1, y1], fill=col, width=width)
    for k in range(6):
        a = math.pi * 2 * k / 6 + 0.26
        x, y = cx + math.cos(a) * r * 0.58, cy + math.sin(a) * r * 0.58
        s = r * 0.09
        d.polygon([(x, y - s), (x + s, y), (x, y + s), (x - s, y)], fill=col)
    d.ellipse([cx - r * 0.08, cy - r * 0.08, cx + r * 0.08, cy + r * 0.08], fill=col)


def traveller(d, x, y, s, rim=(140, 240, 255)):
    """Hooded traveller silhouette, s = height in px. (x, y) = feet centre."""
    w = s * 0.42
    # rim light: same shape shifted a few px toward the light
    ox = -s * 0.02
    body = [(x - w / 2 + ox, y), (x - w * 0.30 + ox, y - s * 0.55),
            (x - w * 0.16 + ox, y - s * 0.82), (x + w * 0.16 + ox, y - s * 0.82),
            (x + w * 0.30 + ox, y - s * 0.55), (x + w / 2 + ox, y)]
    d.polygon(body, fill=rim)
    # hood + head
    d.ellipse([x - w * 0.20 + ox, y - s * 0.99, x + w * 0.20 + ox, y - s * 0.80],
              fill=rim)
    d.polygon([(x - w * 0.20 + ox, y - s * 0.86), (x + w * 0.05 + ox, y - s * 1.06),
               (x + w * 0.22 + ox, y - s * 0.84)], fill=rim)
    # dark body over the rim, leaving a thin lit edge on the left
    body2 = [(x - w / 2 + 3, y), (x - w * 0.30 + 3, y - s * 0.55),
             (x - w * 0.16 + 3, y - s * 0.82), (x + w * 0.16 + 3, y - s * 0.82),
             (x + w * 0.30 + 3, y - s * 0.55), (x + w / 2 + 3, y)]
    d.polygon(body2, fill=(8, 6, 18))
    d.ellipse([x - w * 0.20 + 3, y - s * 0.99, x + w * 0.20 + 3, y - s * 0.80],
              fill=(8, 6, 18))
    d.polygon([(x - w * 0.20 + 3, y - s * 0.86), (x + w * 0.05 + 3, y - s * 1.06),
               (x + w * 0.22 + 3, y - s * 0.84)], fill=(8, 6, 18))
    # face shadow glow: two tiny eye sparks
    d.ellipse([x - 5, y - s * 0.92, x - 1, y - s * 0.90], fill=(180, 240, 255))
    d.ellipse([x + 2, y - s * 0.92, x + 6, y - s * 0.90], fill=(180, 240, 255))


def staff(d, x, y, s, orb=(150, 240, 255)):
    """Staff in the traveller's right hand with a glowing orb."""
    x0 = x + s * 0.24
    d.line([x0, y - s * 0.15, x0, y - s * 1.12], fill=(150, 130, 200), width=9)
    d.line([x0, y - s * 0.15, x0, y - s * 1.12], fill=(210, 190, 240), width=3)
    d.ellipse([x0 - s * 0.07, y - s * 1.24, x0 + s * 0.07, y - s * 1.10], fill=orb)


def crystal(d, x, y, w, h, col, edge=(255, 255, 255)):
    """One faceted crystal shard, point up."""
    d.polygon([(x, y - h), (x + w / 2, y - h * 0.25), (x + w * 0.28, y),
               (x - w * 0.28, y), (x - w / 2, y - h * 0.25)], fill=col)
    d.polygon([(x, y - h), (x + w / 2, y - h * 0.25), (x + w * 0.28, y), (x, y)],
              fill=tuple(min(255, int(c * 1.35) + 20) for c in col))
    d.line([x, y - h, x + w / 2, y - h * 0.25], fill=edge, width=3)
    d.line([x, y - h, x - w / 2, y - h * 0.25], fill=edge, width=3)


def chrome_poly(d, cx, cy, r, tilt=0.0):
    """Faceted chrome polyhedron (hexagon with alternating light facets)."""
    pts = []
    for k in range(6):
        a = math.pi / 3 * k + tilt
        pts.append((cx + math.cos(a) * r, cy + math.sin(a) * r * 0.92))
    light = (225, 235, 245)
    mid = (140, 160, 190)
    dark = (60, 70, 100)
    for k in range(6):
        p0, p1 = pts[k], pts[(k + 1) % 6]
        col = (light, mid, dark, mid, light, dark)[k]
        d.polygon([(cx, cy), p0, p1], fill=col)
    d.polygon(pts, outline=(255, 255, 255), width=3)
    d.ellipse([cx - r * 0.16, cy - r * 0.16, cx + r * 0.16, cy + r * 0.16],
              fill=(255, 250, 235))


# ---------------------------------------------------------------- shots
# Each returns a 1080x1920 RGB image. One big readable idea per shot.

def shot0(rng):
    """Opening: hooded traveller on a cliff, ringed planet, sigil in the sky."""
    base = vgrad((10, 6, 32), (46, 14, 66))
    base = screen(base, nebula(rng, [(150, 60, 160), (220, 90, 140),
                                     (70, 90, 220), (255, 170, 90)], 9))
    img = to_img(base)
    img = stars(img, rng, 300, 14)
    d = ImageDraw.Draw(img)
    # ringed planet, top right
    px, py, pr = 800, 380, 210
    d.ellipse([px - pr, py - pr, px + pr, py + pr], fill=(235, 200, 170))
    d.ellipse([px - pr * 0.7, py - pr * 0.55, px + pr * 0.7, py + pr * 0.55],
              fill=(210, 150, 130))
    d.ellipse([px - pr * 1.75, py - pr * 0.28, px + pr * 1.75, py + pr * 0.28],
              outline=(255, 230, 200), width=14)
    d.ellipse([px - pr * 1.45, py - pr * 0.2, px + pr * 1.45, py + pr * 0.2],
              outline=(255, 210, 170), width=6)
    # glowing sigil in the sky, left
    glow, blurred = glow_layer(img.size,
                               lambda g: sigil(g, 270, 620, 190, (255, 210, 120), 6),
                               blur=22)
    img = Image.alpha_composite(img.convert("RGBA"), blurred)
    img = Image.alpha_composite(img, glow)
    d = ImageDraw.Draw(img)
    # cliff
    d.polygon([(0, 1920), (0, 1560), (260, 1480), (560, 1540), (820, 1470),
               (1080, 1530), (1080, 1920)], fill=(12, 8, 26))
    d.line([(0, 1560), (260, 1480), (560, 1540), (820, 1470), (1080, 1530)],
           fill=(120, 80, 160), width=4)
    traveller(d, 540, 1560, 430)
    staff(d, 540, 1560, 430)
    # orb glow
    glow, blurred = glow_layer(img.size,
                               lambda g: g.ellipse([636, 1000, 716, 1080],
                                                   fill=(150, 240, 255)),
                               blur=30)
    img = Image.alpha_composite(img.convert("RGBA"), blurred)
    img = Image.alpha_composite(img, glow)
    return img.convert("RGB")


def shot1(rng):
    """Chrome polyhedron over a neon grid horizon."""
    base = vgrad((8, 10, 40), (90, 20, 90))
    base = screen(base, nebula(rng, [(60, 200, 220), (220, 60, 180),
                                     (120, 80, 220)], 7))
    img = to_img(base)
    img = stars(img, rng, 240, 10)
    d = ImageDraw.Draw(img)
    # horizon glow band
    for i, a in enumerate(range(60, 0, -6)):
        d.rectangle([0, 1180 - i * 3, 1080, 1180 + i * 3],
                    fill=(255, 90, 180) if i % 2 == 0 else (90, 220, 255))
    img = img.filter(ImageFilter.GaussianBlur(2))
    d = ImageDraw.Draw(img)
    # perspective grid floor
    for k in range(-8, 9):
        d.line([540 + k * 70, 1180, 540 + k * 260, 1920],
               fill=(90, 220, 255), width=3)
    for j in range(7):
        y = 1180 + int((j / 6) ** 2 * 740)
        d.line([0, y, 1080, y], fill=(255, 90, 180), width=3)
    # chrome polyhedron, centre
    glow, blurred = glow_layer(img.size,
                               lambda g: chrome_poly(g, 540, 760, 300, 0.3),
                               blur=26)
    img = Image.alpha_composite(img.convert("RGBA"), blurred)
    img = Image.alpha_composite(img, glow)
    d = ImageDraw.Draw(img)
    chrome_poly(d, 540, 760, 300, 0.3)
    # small orbiting sigil
    sigil(d, 540, 760, 390, (255, 210, 120), 4)
    return img.convert("RGB")


def shot2(rng):
    """Traveller walking a corridor of crystal spires toward the light."""
    base = vgrad((6, 8, 36), (30, 50, 110))
    base = screen(base, nebula(rng, [(80, 140, 255), (160, 80, 220)], 6))
    img = to_img(base)
    img = stars(img, rng, 200, 8)
    d = ImageDraw.Draw(img)
    # vanishing-point light
    glow, blurred = glow_layer(img.size,
                               lambda g: g.ellipse([440, 700, 640, 900],
                                                   fill=(200, 240, 255)),
                               blur=60)
    img = Image.alpha_composite(img.convert("RGBA"), blurred)
    img = Image.alpha_composite(img, glow)
    d = ImageDraw.Draw(img)
    # spires left and right, converging
    for i, (x, hgt, wdt) in enumerate([(60, 900, 150), (180, 1150, 180),
                                       (300, 800, 130), (880, 1000, 170),
                                       (980, 1250, 190), (760, 820, 140)]):
        col = (90, 140, 220) if i % 2 == 0 else (150, 90, 220)
        crystal(d, x, 1920, wdt, hgt, col)
    # light shafts
    for x0 in (380, 540, 700):
        d.polygon([(x0 - 26, 800), (x0 + 26, 800), (x0 + 90, 1920),
                   (x0 - 90, 1920)], fill=(140, 200, 255))
    img = img.filter(ImageFilter.GaussianBlur(1))
    d = ImageDraw.Draw(img)
    traveller(d, 540, 1500, 300)
    return img.convert("RGB")


def shot3(rng):
    """Giant sigil portal, traveller tiny before it."""
    base = vgrad((12, 6, 40), (70, 20, 80))
    base = screen(base, nebula(rng, [(220, 90, 160), (120, 60, 220),
                                     (255, 180, 90)], 8))
    img = to_img(base)
    img = stars(img, rng, 320, 12)
    # portal glow
    glow, blurred = glow_layer(img.size,
                               lambda g: sigil(g, 540, 830, 430, (255, 190, 90), 8),
                               blur=34)
    img = Image.alpha_composite(img.convert("RGBA"), blurred)
    img = Image.alpha_composite(img, glow)
    d = ImageDraw.Draw(img)
    sigil(d, 540, 830, 430, (255, 220, 140), 7)
    sigil(d, 540, 830, 300, (255, 150, 90), 5)
    # ground + tiny traveller
    d.polygon([(0, 1920), (0, 1620), (1080, 1620), (1080, 1920)], fill=(10, 6, 22))
    traveller(d, 540, 1640, 210)
    staff(d, 540, 1640, 210)
    return img.convert("RGB")


def shot4(rng):
    """Nebula bloom: pink-gold clouds, floating crystal shards, light rays."""
    base = vgrad((40, 10, 50), (90, 40, 30))
    base = screen(base, nebula(rng, [(255, 120, 150), (255, 190, 90),
                                     (200, 80, 220), (255, 220, 160)], 11))
    img = to_img(base)
    img = stars(img, rng, 260, 12)
    d = ImageDraw.Draw(img)
    # rays from centre
    cx, cy = 540, 880
    for k in range(12):
        a = math.pi * 2 * k / 12
        x1, y1 = cx + math.cos(a) * 900, cy + math.sin(a) * 900
        d.line([cx, cy, x1, y1], fill=(255, 220, 160), width=10)
    img = img.filter(ImageFilter.GaussianBlur(3))
    d = ImageDraw.Draw(img)
    # bright core
    glow, blurred = glow_layer(img.size,
                               lambda g: g.ellipse([cx - 130, cy - 130,
                                                    cx + 130, cy + 130],
                                                   fill=(255, 240, 200)),
                               blur=46)
    img = Image.alpha_composite(img.convert("RGBA"), blurred)
    img = Image.alpha_composite(img, glow)
    d = ImageDraw.Draw(img)
    # floating shards
    for (x, y, wdt, hgt, col) in [(200, 500, 120, 260, (255, 150, 180)),
                                  (880, 620, 140, 300, (255, 200, 110)),
                                  (300, 1350, 110, 240, (200, 140, 255)),
                                  (820, 1420, 130, 280, (255, 170, 120)),
                                  (540, 300, 100, 220, (160, 220, 255))]:
        crystal(d, x, y, wdt, hgt, col)
    return img.convert("RGB")


def shot5(rng):
    """Traveller raises the staff — orb bursts into starlight."""
    base = vgrad((8, 6, 34), (60, 16, 70))
    base = screen(base, nebula(rng, [(140, 90, 255), (255, 120, 170)], 7))
    img = to_img(base)
    img = stars(img, rng, 300, 14)
    # burst core above the staff
    bx, by = 640, 780
    glow, blurred = glow_layer(img.size,
                               lambda g: g.ellipse([bx - 170, by - 170,
                                                    bx + 170, by + 170],
                                                   fill=(190, 240, 255)),
                               blur=50)
    img = Image.alpha_composite(img.convert("RGBA"), blurred)
    img = Image.alpha_composite(img, glow)
    d = ImageDraw.Draw(img)
    for k in range(16):
        a = math.pi * 2 * k / 16
        x1, y1 = bx + math.cos(a) * 560, by + math.sin(a) * 560
        d.line([bx, by, x1, y1], fill=(200, 235, 255), width=6)
    d.ellipse([bx - 90, by - 90, bx + 90, by + 90], fill=(255, 250, 230))
    # shockwave rings
    for r, wdt in ((240, 6), (340, 4), (440, 3)):
        d.ellipse([bx - r, by - r, bx + r, by + r],
                  outline=(160, 220, 255), width=wdt)
    # ground + traveller, staff raised toward the burst
    d.polygon([(0, 1920), (0, 1600), (1080, 1600), (1080, 1920)], fill=(10, 6, 22))
    traveller(d, 540, 1620, 380)
    staff(d, 540, 1620, 380)
    return img.convert("RGB")


def shot6(rng):
    """Cosmic vista: twin planets, chrome ring band, comet streak."""
    base = vgrad((6, 8, 30), (20, 30, 80))
    base = screen(base, nebula(rng, [(90, 120, 255), (255, 100, 160),
                                     (80, 220, 200)], 8))
    img = to_img(base)
    img = stars(img, rng, 340, 14)
    d = ImageDraw.Draw(img)
    # twin planets
    d.ellipse([180, 300, 480, 600], fill=(255, 170, 120))
    d.ellipse([200, 330, 460, 520], fill=(230, 120, 90))
    d.ellipse([620, 560, 920, 860], fill=(140, 200, 255))
    d.ellipse([640, 590, 900, 780], fill=(90, 150, 230))
    # chrome ring band across the frame
    d.ellipse([60, 980, 1020, 1180], outline=(230, 240, 250), width=16)
    d.ellipse([60, 1010, 1020, 1150], outline=(150, 170, 200), width=6)
    # comet
    for i in range(40):
        t = i / 40
        x, y = 900 - t * 620, 420 + t * 300
        a = int(255 * (1 - t))
        d.ellipse([x - 4, y - 4, x + 4, y + 4], fill=(255, 250, 230, a))
    d.ellipse([896, 416, 924, 444], fill=(255, 255, 255))
    # small traveller on a rock, looking up
    d.polygon([(0, 1920), (0, 1700), (400, 1660), (700, 1700), (1080, 1660),
               (1080, 1920)], fill=(10, 8, 24))
    traveller(d, 380, 1700, 240)
    return img.convert("RGB")


def shot7(rng):
    """Closing: the traveller again, holding the glowing star — dawn."""
    base = vgrad((16, 10, 44), (120, 60, 40))
    base = screen(base, nebula(rng, [(255, 170, 90), (220, 90, 160),
                                     (140, 90, 220)], 9))
    img = to_img(base)
    img = stars(img, rng, 280, 12)
    d = ImageDraw.Draw(img)
    # dawn horizon glow
    for i in range(40, 0, -4):
        d.rectangle([0, 1300 - i * 2, 1080, 1300 + i * 2],
                    fill=(255, 190, 110) if i % 2 == 0 else (255, 140, 120))
    img = img.filter(ImageFilter.GaussianBlur(2))
    d = ImageDraw.Draw(img)
    # faint sigil behind, echoing the opening
    sigil(d, 540, 560, 260, (255, 210, 130), 5)
    # cliff + traveller, larger, holding the star in an outstretched hand
    d.polygon([(0, 1920), (0, 1580), (300, 1500), (620, 1560), (880, 1490),
               (1080, 1550), (1080, 1920)], fill=(14, 9, 26))
    traveller(d, 540, 1580, 460)
    # outstretched arm + star
    d.line([660, 1150, 800, 1060], fill=(8, 6, 18), width=16)
    glow, blurred = glow_layer(img.size,
                               lambda g: g.ellipse([740, 1000, 860, 1120],
                                                   fill=(255, 240, 180)),
                               blur=40)
    img = Image.alpha_composite(img.convert("RGBA"), blurred)
    img = Image.alpha_composite(img, glow)
    d = ImageDraw.Draw(img)
    for k in range(8):
        a = math.pi * 2 * k / 8
        x1, y1 = 800 + math.cos(a) * 110, 1060 + math.sin(a) * 110
        d.line([800, 1060, x1, y1], fill=(255, 245, 200), width=5)
    d.ellipse([770, 1030, 830, 1090], fill=(255, 252, 235))
    return img.convert("RGB")


SHOTS = [shot0, shot1, shot2, shot3, shot4, shot5, shot6, shot7]


# ---------------------------------------------------------------- assembly
def run(cmd, **kw):
    print("+", " ".join(cmd))
    subprocess.run(cmd, check=True, **kw)


def main():
    rng = random.Random(20261207)
    frames = []
    for i, fn in enumerate(SHOTS):
        path = os.path.join(TMP, f"shot-{i}.png")
        if os.path.exists(path):
            print("shot", i, "reuse", path)
        else:
            img = fn(rng)
            img.save(path)
            print("shot", i, "->", path)
        frames.append(path)

    # Each shot: slow zoom-in (Ken Burns) over 8.2s at 30fps.
    # zoompan d=1: one output frame per input frame (d>1 multiplies
    # frames per input frame and explodes the encode). z grows with
    # the output frame counter `on`.
    inputs, filters = [], []
    for i, f in enumerate(frames):
        inputs += ["-framerate", str(FPS), "-loop", "1", "-t", str(SHOT),
                   "-i", f]
        filters.append(
            f"[{i}:v]zoompan=z='min(1+0.0005*on,1.12)':d=1"
            f":s={W}x{H}:fps={FPS},format=yuv420p[v{i}]")
    # 0.8s crossfades: offsets 7.4, 14.8, 22.2, 29.6, 37.0, 44.4, 51.8
    cur = "v0"
    for i in range(1, N_SHOTS):
        off = SHOT - FADE + (i - 1) * (SHOT - FADE)
        filters.append(
            f"[{cur}][v{i}]xfade=transition=fade:duration={FADE}"
            f":offset={off:.1f}[x{i}]")
        cur = f"x{i}"
    filters.append(f"[{cur}]format=yuv420p[vout]")
    fc = ";".join(filters)
    video = os.path.join(ROOT, "video.mp4")
    run(["ffmpeg", "-y"] + inputs +
        ["-filter_complex", fc, "-map", "[vout]",
         "-c:v", "libx264", "-crf", "26", "-preset", "medium",
         "-movflags", "+faststart", "-r", str(FPS),
         "-an", os.path.join(TMP, "silent.mp4")])

    # Ambient synth pad: Cmaj9 sines + slow shimmer, echo, fades.
    freqs = [130.81, 164.81, 196.00, 246.94, 293.66]
    pad_inputs, pad_filters = [], []
    for j, f in enumerate(freqs):
        pad_inputs += ["-f", "lavfi", "-i",
                       f"sine=frequency={f}:sample_rate=44100:duration={DUR}"]
        pad_filters.append(f"[{j}:a]volume=0.16[a{j}]")
    pad_inputs += ["-f", "lavfi", "-i",
                   f"sine=frequency=1174.66:sample_rate=44100:duration={DUR}"]
    pad_filters.append(f"[{len(freqs)}:a]volume=0.05[a{len(freqs)}]")
    mix = "".join(f"[a{j}]" for j in range(len(freqs) + 1))
    pad_filters.append(f"{mix}amix=inputs={len(freqs) + 1}:normalize=0,"
                       f"aecho=0.8:0.7:60:0.35,afade=t=in:st=0:d=3,"
                       f"afade=t=out:st={DUR - 3}:d=3,volume=0.9[aout]")
    run(["ffmpeg", "-y"] + pad_inputs +
        ["-filter_complex", ";".join(pad_filters), "-map", "[aout]",
         "-c:a", "aac", "-b:a", "128k", os.path.join(TMP, "pad.m4a")])

    run(["ffmpeg", "-y", "-i", os.path.join(TMP, "silent.mp4"),
         "-i", os.path.join(TMP, "pad.m4a"),
         "-map", "0:v", "-map", "1:a", "-c", "copy",
         "-shortest", video])

    # Sheet with the exact commands from the rules.
    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "csv=p=0", video], capture_output=True, text=True, check=True)
    dur = float(probe.stdout.strip())
    print("video duration:", dur)
    assert 30 <= dur <= 90, dur
    stills = []
    for i in range(8):
        t = (i + 0.5) * dur / 8
        p = os.path.join(TMP, f"still-{i}.png")
        run(["ffmpeg", "-v", "error", "-y", "-ss", f"{t:.3f}", "-i", video,
             "-frames:v", "1", "-vf",
             "scale=248:441:force_original_aspect_ratio=decrease,"
             "pad=248:441:(ow-iw)/2:(oh-ih)/2:black", p])
        stills.append(p)
    sheet = os.path.join(ROOT, "keyframes.jpg")
    run(["ffmpeg", "-v", "error", "-y", "-i",
         os.path.join(TMP, "still-%d.png"), "-vf",
         "tile=4x2:padding=4:color=black", "-frames:v", "1", "-q:v", "3",
         sheet])
    size = os.path.getsize(sheet)
    print("keyframes.jpg bytes:", size)
    if size > 1048576:
        run(["ffmpeg", "-v", "error", "-y", "-i",
             os.path.join(TMP, "still-%d.png"), "-vf",
             "tile=4x2:padding=4:color=black", "-frames:v", "1", "-q:v", "8",
             sheet])
        print("re-encoded at q:v 8, bytes:", os.path.getsize(sheet))
    info = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0",
         "-show_entries", "stream=width,height,codec_name,duration",
         "-of", "default=noprint_wrappers=1", video],
        capture_output=True, text=True, check=True)
    print(info.stdout)
    print("video bytes:", os.path.getsize(video))
    assert os.path.getsize(video) <= 100 * 1024 * 1024
    print("DONE:", video, sheet)


if __name__ == "__main__":
    main()
