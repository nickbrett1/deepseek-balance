#!/usr/bin/env python3
"""Generate the app icons for deepseek-balance (pure standard library).

The mark is the app's own metaphor: a balance gauge (a dim full ring with a
bright cyan-to-green arc) around a heartbeat pulse. The background is the app's
navy (`#0f172a`) with a soft accent glow.

Outputs (written to web/public/, copied into web/dist by Vite):
  apple-touch-icon.png  180x180  opaque, full-bleed — iOS applies its own mask
  icon-192.png          192x192
  icon-512.png          512x512
  favicon-32.png         32x32
  favicon.ico            32x32 (PNG-in-ICO)
  favicon.svg           vector version for browser tabs
  manifest.webmanifest  PWA manifest referencing the PNGs

Run from the repo root:  python3 scripts/make-icons.py
"""

from __future__ import annotations

import json
import math
import struct
import zlib
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "web" / "public"

# Palette (mirrors web/src/app.css).
BG_TOP = (0x12, 0x20, 0x3D)
BG_BOTTOM = (0x0A, 0x11, 0x20)
GLOW = (56, 189, 248)          # sky-400
RING_DIM = (148, 163, 184)     # slate-400
ARC_START = (56, 189, 248)     # sky-400
ARC_MID = (125, 211, 252)      # sky-300
ARC_END = (110, 231, 183)      # emerald-300
PULSE = (0xF1, 0xF5, 0xF9)     # slate-100

CENTER = (0.5, 0.5)
RING_R = 0.285
RING_HALF = 0.026
ARC_FROM = 135.0               # degrees, clockwise from east (y down)
ARC_SWEEP = 260.0
PULSE_HALF = 0.019
PULSE_POINTS = [
    (0.30, 0.520),
    (0.385, 0.520),
    (0.435, 0.395),
    (0.500, 0.645),
    (0.555, 0.425),
    (0.615, 0.520),
    (0.700, 0.520),
]


def _clamp(v: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return lo if v < lo else hi if v > hi else v


def _lerp(a: tuple[int, int, int], b: tuple[int, int, int], t: float) -> tuple[int, int, int]:
    return (
        round(a[0] + (b[0] - a[0]) * t),
        round(a[1] + (b[1] - a[1]) * t),
        round(a[2] + (b[2] - a[2]) * t),
    )


def _seg_dist(px: float, py: float, ax: float, ay: float, bx: float, by: float) -> float:
    dx, dy = bx - ax, by - ay
    denom = dx * dx + dy * dy
    t = 0.0 if denom == 0 else _clamp(((px - ax) * dx + (py - ay) * dy) / denom)
    cx, cy = ax + dx * t, ay + dy * t
    return math.hypot(px - cx, py - cy)


def _pulse_dist(px: float, py: float) -> float:
    return min(
        _seg_dist(px, py, *PULSE_POINTS[i], *PULSE_POINTS[i + 1])
        for i in range(len(PULSE_POINTS) - 1)
    )


def _ring_dist(px: float, py: float, radius: float, half: float) -> float:
    return abs(math.hypot(px - CENTER[0], py - CENTER[1]) - radius) - half


def _arc_dist(px: float, py: float) -> float:
    """SDF of the accent arc with round caps."""
    dx, dy = px - CENTER[0], py - CENTER[1]
    dist = math.hypot(dx, dy)
    angle = math.degrees(math.atan2(dy, dx))
    delta = (angle - ARC_FROM) % 360.0
    if delta <= ARC_SWEEP:
        return abs(dist - RING_R) - RING_HALF
    # Outside the sweep: nearest round cap.
    cap_dist = float("inf")
    for deg in (ARC_FROM, ARC_FROM + ARC_SWEEP):
        rad = math.radians(deg)
        cx = CENTER[0] + RING_R * math.cos(rad)
        cy = CENTER[1] + RING_R * math.sin(rad)
        cap_dist = min(cap_dist, math.hypot(px - cx, py - cy) - RING_HALF)
    return cap_dist


def render(size: int) -> bytes:
    """Render the icon at `size`×`size` as raw RGB bytes (analytic AA via SDF)."""
    scale = float(size)
    pixels = bytearray(size * size * 3)
    glow_r = 0.58

    for y in range(size):
        py = (y + 0.5) / scale
        for x in range(size):
            px = (x + 0.5) / scale

            # Background: vertical navy gradient + soft radial glow.
            r, g, b = (float(c) for c in _lerp(BG_TOP, BG_BOTTOM, py))
            gd = math.hypot(px - 0.5, (py - 0.40) * 1.08)
            gt = _clamp(1.0 - gd / glow_r)
            ga = 0.30 * gt * gt
            r, g, b = r + (GLOW[0] - r) * ga, g + (GLOW[1] - g) * ga, b + (GLOW[2] - b) * ga

            # Dim full ring.
            cov = _clamp(0.5 - _ring_dist(px, py, RING_R, RING_HALF) * scale)
            if cov > 0:
                a = 0.32 * cov
                r, g, b = (
                    r + (RING_DIM[0] - r) * a,
                    g + (RING_DIM[1] - g) * a,
                    b + (RING_DIM[2] - b) * a,
                )

            # Accent arc with a colour sweep along its length.
            cov = _clamp(0.5 - _arc_dist(px, py) * scale)
            if cov > 0:
                dx, dy = px - CENTER[0], py - CENTER[1]
                t = ((math.degrees(math.atan2(dy, dx)) - ARC_FROM) % 360.0) / ARC_SWEEP
                t = _clamp(t)
                if t < 0.5:
                    col = _lerp(ARC_START, ARC_MID, t * 2)
                else:
                    col = _lerp(ARC_MID, ARC_END, (t - 0.5) * 2)
                r, g, b = (
                    r + (col[0] - r) * cov,
                    g + (col[1] - g) * cov,
                    b + (col[2] - b) * cov,
                )

            # Heartbeat pulse.
            cov = _clamp(0.5 - (_pulse_dist(px, py) - PULSE_HALF) * scale)
            if cov > 0:
                r, g, b = (
                    r + (PULSE[0] - r) * cov,
                    g + (PULSE[1] - g) * cov,
                    b + (PULSE[2] - b) * cov,
                )

            i = (y * size + x) * 3
            pixels[i] = round(_clamp(r, 0, 255))
            pixels[i + 1] = round(_clamp(g, 0, 255))
            pixels[i + 2] = round(_clamp(b, 0, 255))
    return bytes(pixels)


def png_bytes(size: int, rgb: bytes) -> bytes:
    """Encode raw RGB pixels as an opaque PNG."""
    def chunk(tag: bytes, data: bytes) -> bytes:
        body = tag + data
        return struct.pack(">I", len(data)) + body + struct.pack(">I", zlib.crc32(body) & 0xFFFFFFFF)

    raw = bytearray()
    stride = size * 3
    for y in range(size):
        raw.append(0)  # filter: none
        raw.extend(rgb[y * stride : (y + 1) * stride])
    ihdr = struct.pack(">IIBBBBB", size, size, 8, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", ihdr)
        + chunk(b"IDAT", zlib.compress(bytes(raw), 9))
        + chunk(b"IEND", b"")
    )


def ico_bytes(png_32: bytes) -> bytes:
    """A one-image ICO that embeds a 32x32 PNG (supported by all modern browsers)."""
    header = struct.pack("<HHH", 0, 1, 1)
    entry = struct.pack("<BBBBHHII", 32, 32, 0, 0, 1, 32, len(png_32), 6 + 16)
    return header + entry + png_32


def svg_text() -> str:
    pts = " ".join(f"{x * 512:.1f},{y * 512:.1f}" for x, y in PULSE_POINTS)

    def pt(deg: float) -> tuple[float, float]:
        rad = math.radians(deg)
        return (
            256 + RING_R * 512 * math.cos(rad),
            256 + RING_R * 512 * math.sin(rad),
        )

    x0, y0 = pt(ARC_FROM)
    x1, y1 = pt(ARC_FROM + ARC_SWEEP)
    large = 1 if ARC_SWEEP > 180 else 0
    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 512 512">
  <defs>
    <linearGradient id="bg" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0" stop-color="#12203d"/>
      <stop offset="1" stop-color="#0a1120"/>
    </linearGradient>
    <radialGradient id="glow" cx="50%" cy="40%" r="58%">
      <stop offset="0" stop-color="#38bdf8" stop-opacity="0.30"/>
      <stop offset="1" stop-color="#38bdf8" stop-opacity="0"/>
    </radialGradient>
    <linearGradient id="arc" x1="0" y1="1" x2="1" y2="0">
      <stop offset="0" stop-color="#38bdf8"/>
      <stop offset="0.5" stop-color="#7dd3fc"/>
      <stop offset="1" stop-color="#6ee7b7"/>
    </linearGradient>
  </defs>
  <rect width="512" height="512" rx="112" fill="url(#bg)"/>
  <rect width="512" height="512" rx="112" fill="url(#glow)"/>
  <circle cx="256" cy="256" r="{RING_R * 512:.1f}" fill="none" stroke="#94a3b8" stroke-opacity="0.32" stroke-width="{RING_HALF * 1024:.1f}"/>
  <path d="M {x0:.1f} {y0:.1f} A {RING_R * 512:.1f} {RING_R * 512:.1f} 0 {large} 1 {x1:.1f} {y1:.1f}"
        fill="none" stroke="url(#arc)" stroke-width="{RING_HALF * 1024:.1f}" stroke-linecap="round"/>
  <polyline points="{pts}" fill="none" stroke="#f1f5f9" stroke-width="{PULSE_HALF * 1024:.1f}"
            stroke-linecap="round" stroke-linejoin="round"/>
</svg>
"""


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for name, size in (
        ("apple-touch-icon.png", 180),
        ("icon-192.png", 192),
        ("icon-512.png", 512),
        ("favicon-32.png", 32),
    ):
        (OUT / name).write_bytes(png_bytes(size, render(size)))
        print("wrote", OUT / name)
    (OUT / "favicon.ico").write_bytes(ico_bytes((OUT / "favicon-32.png").read_bytes()))
    print("wrote", OUT / "favicon.ico")
    (OUT / "favicon.svg").write_text(svg_text())
    print("wrote", OUT / "favicon.svg")
    manifest = {
        "name": "DeepSeek Balance",
        "short_name": "DeepSeek",
        "start_url": "/history",
        "display": "standalone",
        "background_color": "#0f172a",
        "theme_color": "#0f172a",
        "icons": [
            {"src": "/icon-192.png", "sizes": "192x192", "type": "image/png", "purpose": "any"},
            {"src": "/icon-512.png", "sizes": "512x512", "type": "image/png", "purpose": "any"},
            {"src": "/apple-touch-icon.png", "sizes": "180x180", "type": "image/png"},
        ],
    }
    (OUT / "manifest.webmanifest").write_text(json.dumps(manifest, indent=2) + "\n")
    print("wrote", OUT / "manifest.webmanifest")


if __name__ == "__main__":
    main()
