"""Generate the ASA Studio app icon (EEG snippet) — reproducible asset build.

Run with the project venv::

    python packaging/assets/make_icon.py

Writes ``asa-studio.ico`` (16-256 px) and ``asa-studio-256.png`` next to this
file.  The icon intentionally uses the app's accent blue (#2563eb family) and a
white EEG trace so it stays legible at 16 px in the taskbar/shortcut list.
"""
from __future__ import annotations

import math
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter

HERE = Path(__file__).resolve().parent
SIZE = 1024
BG_TOP = (37, 99, 235)      # #2563eb
BG_BOTTOM = (14, 165, 233)  # #0ea5e9
TRACE = (255, 255, 255)


def _bg() -> Image.Image:
    img = Image.new("RGBA", (SIZE, SIZE), (0, 0, 0, 0))
    grad = Image.new("RGBA", (SIZE, SIZE))
    px = grad.load()
    for y in range(SIZE):
        t = y / (SIZE - 1)
        r = round(BG_TOP[0] + (BG_BOTTOM[0] - BG_TOP[0]) * t)
        g = round(BG_TOP[1] + (BG_BOTTOM[1] - BG_TOP[1]) * t)
        b = round(BG_TOP[2] + (BG_BOTTOM[2] - BG_TOP[2]) * t)
        for x in range(SIZE):
            px[x, y] = (r, g, b, 255)
    mask = Image.new("L", (SIZE, SIZE), 0)
    ImageDraw.Draw(mask).rounded_rectangle(
        (0, 0, SIZE - 1, SIZE - 1), radius=int(SIZE * 0.22), fill=255)
    img.paste(grad, (0, 0), mask)
    # Subtle top highlight for depth.
    shine = Image.new("RGBA", (SIZE, SIZE), (0, 0, 0, 0))
    ImageDraw.Draw(shine).rounded_rectangle(
        (0, 0, SIZE - 1, int(SIZE * 0.55)), radius=int(SIZE * 0.22),
        fill=(255, 255, 255, 26))
    img = Image.alpha_composite(img, shine)
    img.putalpha(mask)
    return img


def _eeg_points() -> list[tuple[float, float]]:
    """A compact EEG snippet: baseline, alpha bursts, two sharp transients."""
    left, right = SIZE * 0.14, SIZE * 0.86
    mid = SIZE * 0.52
    amp = SIZE * 0.16
    n = 240
    pts = []
    for i in range(n + 1):
        t = i / n
        x = left + (right - left) * t
        # Background rhythm (mixed alpha/beta) + slowly drifting baseline.
        y = mid
        y -= amp * 0.35 * math.sin(2 * math.pi * 7.5 * t + 0.4)
        y -= amp * 0.16 * math.sin(2 * math.pi * 17 * t + 1.7)
        # Two transients that make the "EEG" read instantly.
        for center, height, width in ((0.30, 0.95, 0.020), (0.66, -0.80, 0.017)):
            d = (t - center) / width
            y -= amp * height * math.exp(-d * d)
        pts.append((x, y))
    return pts


def _draw_trace(img: Image.Image) -> Image.Image:
    pts = _eeg_points()
    width = int(SIZE * 0.062)
    # Soft cyan glow underneath the white trace.
    glow = Image.new("RGBA", (SIZE, SIZE), (0, 0, 0, 0))
    ImageDraw.Draw(glow).line(pts, fill=(125, 230, 255, 200), width=width * 2,
                              joint="curve")
    glow = glow.filter(ImageFilter.GaussianBlur(width * 0.9))
    img = Image.alpha_composite(img, glow)
    layer = Image.new("RGBA", (SIZE, SIZE), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    d.line(pts, fill=TRACE, width=width, joint="curve")
    # Rounded caps.
    for x, y in (pts[0], pts[-1]):
        d.ellipse((x - width / 2, y - width / 2, x + width / 2, y + width / 2),
                  fill=TRACE)
    # Three electrode dots along the baseline for the "recording" cue.
    dot = int(SIZE * 0.020)
    for fx in (0.20, 0.50, 0.80):
        x = SIZE * fx
        y = SIZE * 0.78
        d.ellipse((x - dot, y - dot, x + dot, y + dot), fill=(255, 255, 255, 235))
    return Image.alpha_composite(img, layer)


def main() -> int:
    img = _draw_trace(_bg())
    img.resize((256, 256), Image.LANCZOS).save(HERE / "asa-studio-256.png",
                                              optimize=True)
    sizes = [(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)]
    img.save(HERE / "asa-studio.ico", format="ICO", sizes=sizes)
    print("wrote", HERE / "asa-studio.ico", "and", HERE / "asa-studio-256.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
