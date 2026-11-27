"""Animated sign guides: looping MP4 (for the web app) + GIF (to share) for every featured sign.

* Illustrated signs: keyframed poses -> interpolated SVG frames -> one sprite sheet rendered by headless Chrome
  -> sliced -> ffmpeg.
* Signs that exist in INCLUDE: a short cropped loop of the real INCLUDE video (CC-BY-4.0, Sridhar et al. 2020).

Usage (from the project root, needs Google Chrome, ffmpeg and the venv's OpenCV):
    python -m scripts.make_sign_animations                      # all signs
    python -m scripts.make_sign_animations YES NO               # only some
Outputs: frontend/public/assets/signs/anim/<gloss>.mp4 and docs/sign_animations/<gloss>.gif
"""
from __future__ import annotations

import math
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

from scripts import make_sign_guides as d

ROOT = Path(__file__).resolve().parents[1]
APP_OUT = ROOT / "frontend" / "public" / "assets" / "signs" / "anim"
GIF_OUT = ROOT / "docs" / "sign_animations"
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
INCLUDE_DIR = Path(os.path.expanduser("~/LANG70_data/INCLUDE"))
FPS = 15
W, H = d.W, d.H
COLS = 8

# ------------------------------------------------------------------ hand shapes not in the static guide
SK, SKD = d.SKIN, d.SKIN_D


def thumbs_up(x, y, rot=0):
    """Fist seen from the side (curled fingers stacked) with a short, thick thumb pointing up."""
    curls = "".join(f'<rect x="-14" y="{-12 + 7 * k}" width="26" height="8" rx="4" fill="{SK}" stroke="{SKD}" stroke-width="1"/>'
                    for k in range(4))
    body = (f'<rect x="-16" y="-14" width="30" height="32" rx="10" fill="{SK}" stroke="{SKD}" stroke-width="1.2"/>' + curls
            + f'<rect x="-2" y="-40" width="13" height="30" rx="6.5" fill="{SK}" stroke="{SKD}" stroke-width="1.2"/>'
            + f'<path d="M1,-36 Q4.5,-39 8,-36" stroke="{SKD}" stroke-width="1" fill="none"/>')
    return d.g(x, y, rot, body)


def cup(x, y, rot=0):
    """C-shaped hand, as if holding a glass."""
    path = "M10,-24 Q-18,-28 -17,-6 Q-16,14 10,12"
    body = (f'<path d="{path}" stroke="{SKD}" stroke-width="14" fill="none" stroke-linecap="round"/>'
            f'<path d="{path}" stroke="{SK}" stroke-width="11" fill="none" stroke-linecap="round"/>')
    return d.g(x, y, rot, body)


def joined(x, y, rot=0):
    body = (f'<path d="M-10,28 Q-14,0 -8,-26 Q0,-46 8,-26 Q14,0 10,28 Z" fill="{SK}" stroke="{SKD}" stroke-width="1.4"/>'
            f'<path d="M0,-34 L0,28" stroke="{SKD}" stroke-width="1.4"/>')
    return d.g(x, y, rot, body)


def draw_hand(shape, x, y, rot, scale, left):
    if shape == "none":
        return ""
    if shape == "open":
        s = d.open_palm(x, y, rot, mirror=left)
    elif shape == "palm_up":
        s = d.palm_up(x, y, mirror=not left)
    else:
        s = {"fist": d.fist, "point": d.point, "flat_o": d.flat_o, "thumbs_up": thumbs_up, "cup": cup,
             "joined": joined}[shape](x, y, rot)
    if abs(scale - 1) > 1e-3:
        s = f'<g transform="translate({x:.1f},{y:.1f}) scale({scale:.3f}) translate({-x:.1f},{-y:.1f})">{s}</g>'
    return s


WRIST_OFFSET = {"open": 6, "fist": 12, "point": 12, "thumbs_up": 12, "cup": 12, "flat_o": 12, "palm_up": 0,
                "joined": 0, "none": 0}

# ------------------------------------------------------------------ poses
REST_R = {"r": ("fist", 92, 304, 0), "re": (96, 238)}
REST_L = {"l": ("fist", 268, 304, 0), "le": (264, 238)}
BASE = {**REST_R, **REST_L, "brows": "normal", "mouth": "smile", "head": (0, 0), "rw": None, "lw": None}


def P(**kw):
    p = dict(BASE)
    p.update(kw)
    return p


def lerp(a, b, t):
    return a + (b - a) * t


def blend(p, q, t):
    """Pose between keyframes p and q (t in 0..1). Numbers interpolate; shapes/faces switch half way."""
    out = {}
    for k in p:
        a, b = p[k], q[k]
        if isinstance(a, tuple) and isinstance(b, tuple):
            out[k] = tuple(lerp(x, y, t) if isinstance(x, (int, float)) and isinstance(y, (int, float))
                           else (x if t < 0.5 else y) for x, y in zip(a, b))
        elif isinstance(a, (int, float)):
            out[k] = lerp(a, b, t)
        else:
            out[k] = a if t < 0.5 else b
    return out


def render_pose(p, title):
    s = d.figure(brows=p["brows"], mouth=p["mouth"], head_dx=p["head"][0], head_dy=p["head"][1])
    parts_arms, parts_hands = [], []
    for side, shoulder in (("l", d.LS), ("r", d.RS)):
        shape, x, y, rot, *rest = p[side]
        scale = rest[0] if rest else 1.0
        off = WRIST_OFFSET[shape] * scale
        wrist = p.get(side + "w") or (x - off * math.sin(math.radians(rot)) * -1, y + off * math.cos(math.radians(rot)))
        parts_arms.append(d.arm(shoulder, tuple(round(v, 1) for v in p[side + "e"]), tuple(round(v, 1) for v in wrist)))
        parts_hands.append(draw_hand(shape, x, y, rot, scale, left=(side == "l")))
    return s + "".join(parts_arms) + "".join(parts_hands) + d.label(title)


def smooth(t):
    return t * t * (3 - 2 * t)


def frames_from(keys):
    """keys: [(pose, move_frames, hold_frames), ...]; the loop returns to the first pose."""
    frames = []
    prev = keys[0][0]
    for pose, move, hold in keys:
        for i in range(1, move + 1):
            frames.append(blend(prev, pose, smooth(i / move)))
        frames += [pose] * hold
        prev = pose
    return frames


# ------------------------------------------------------------------ the illustrated signs
def chest_fist(dy=0, rot=0):
    return ("fist", 150, 196 + dy, rot)


ILLUSTRATED = {
    "YES": [
        (P(), 1, 4),
        (P(r=chest_fist(), re=(100, 238)), 6, 2),
        (P(r=chest_fist(16, 25), re=(100, 242), head=(0, 6)), 4, 1),
        (P(r=chest_fist(), re=(100, 238)), 4, 1),
        (P(r=chest_fist(16, 25), re=(100, 242), head=(0, 6)), 4, 1),
        (P(r=chest_fist(), re=(100, 238)), 4, 4),
        (P(), 6, 3),
    ],
    "NO": [
        (P(mouth="flat"), 1, 4),
        (P(r=("point", 132, 156, 0), re=(96, 226), mouth="flat"), 6, 2),
        *[(P(r=("point", 124 + 16 * (i % 2), 156, -22 + 44 * (i % 2)), re=(96, 226), mouth="flat",
             head=(-5 + 10 * (i % 2), 0)), 4, 0) for i in range(5)],
        (P(r=("point", 132, 156, 0), re=(96, 226), mouth="flat"), 3, 3),
        (P(mouth="flat"), 6, 3),
    ],
    "GOOD": [
        (P(), 1, 4),
        (P(r=("thumbs_up", 156, 200, 0), re=(100, 238)), 7, 2),
        (P(r=("thumbs_up", 152, 178, 0, 1.25), re=(100, 230)), 5, 9),
        (P(), 7, 3),
    ],
    "BYE": [
        (P(), 1, 4),
        (P(r=("open", 110, 124, 0), re=(86, 200)), 7, 1),
        *[(P(r=("open", 104 + 14 * (i % 2), 124, -22 + 40 * (i % 2)), re=(86, 200)), 4, 0) for i in range(6)],
        (P(r=("open", 110, 124, 0), re=(86, 200)), 3, 2),
        (P(), 7, 3),
    ],
    "WATER": [
        (P(), 1, 4),
        (P(r=("cup", 156, 196, 0), re=(100, 236)), 6, 2),
        (P(r=("cup", 164, 112, -55), re=(104, 206), mouth="open"), 6, 3),
        (P(r=("cup", 156, 196, 0), re=(100, 236)), 5, 1),
        (P(r=("cup", 164, 112, -55), re=(104, 206), mouth="open"), 5, 3),
        (P(r=("cup", 156, 196, 0), re=(100, 236)), 5, 2),
        (P(), 6, 3),
    ],
    "SORRY": [
        (P(brows="sad", mouth="sad"), 1, 4),
        (P(r=("fist", 168, 184, 0), re=(104, 236), brows="sad", mouth="sad"), 7, 1),
        *[(P(r=("fist", 168 + dx, 196 + dy, 0), re=(104, 238), brows="sad", mouth="sad"), 3, 0)
          for _ in range(2) for dx, dy in ((12, 0), (0, 12), (-12, 0), (0, -12))],
        (P(r=("fist", 168, 184, 0), re=(104, 236), brows="sad", mouth="sad"), 2, 3),
        (P(brows="sad", mouth="sad"), 7, 3),
    ],
    "STOP": [
        (P(mouth="flat"), 1, 4),
        (P(r=("open", 150, 214, 0, 0.9), re=(98, 240), mouth="flat"), 6, 2),
        (P(r=("open", 140, 178, 0, 1.35), re=(96, 222), mouth="flat"), 4, 10),
        (P(mouth="flat"), 7, 3),
    ],
    "NAMASTE": [
        (P(), 1, 4),
        (P(r=("open", 150, 206, 8), l=("open", 210, 206, -8), re=(98, 232), le=(262, 232)), 7, 2),
        (P(r=("joined", 180, 186, 0), l=("none", 192, 206, 0), re=(98, 232), le=(262, 232), rw=(170, 208),
           lw=(190, 208)), 5, 4),
        (P(r=("joined", 180, 192, 0), l=("none", 192, 212, 0), re=(98, 236), le=(262, 236), rw=(170, 214),
           lw=(190, 214), head=(0, 9)), 5, 6),
        (P(r=("joined", 180, 186, 0), l=("none", 192, 206, 0), re=(98, 232), le=(262, 232), rw=(170, 208),
           lw=(190, 208)), 5, 4),
        (P(), 7, 3),
    ],
    "WHAT_ARE_YOU_DOING": [
        (P(), 1, 3),
        (P(r=("point", 156, 194, 60), re=(98, 230)), 6, 6),
        (P(r=("fist", 172, 186, 0), l=("fist", 188, 222, 0), re=(98, 226), le=(262, 236)), 6, 1),
        (P(r=("fist", 172, 198, 0), l=("fist", 188, 222, 0), re=(98, 228), le=(262, 236)), 3, 1),
        (P(r=("fist", 172, 186, 0), l=("fist", 188, 222, 0), re=(98, 226), le=(262, 236)), 3, 1),
        (P(r=("fist", 172, 198, 0), l=("fist", 188, 222, 0), re=(98, 228), le=(262, 236)), 3, 2),
        *[(P(r=("palm_up", 112 + 14 * (i % 2), 236, 0), l=("palm_up", 248 - 14 * (i % 2), 236, 0),
             re=(98, 226), le=(262, 226), brows="raised", mouth="open"), 5 if i == 0 else 3, 0) for i in range(5)],
        (P(r=("palm_up", 112, 236, 0), l=("palm_up", 248, 236, 0), re=(98, 226), le=(262, 226), brows="raised",
           mouth="open"), 2, 4),
        (P(), 6, 2),
    ],
}

TITLES = {"YES": "Yes", "NO": "No", "GOOD": "Good (thumbs up)", "BYE": "Bye", "WATER": "Water", "SORRY": "Sorry",
          "STOP": "Stop", "NAMASTE": "Namaste", "WHAT_ARE_YOU_DOING": "What are you doing?"}

# Real INCLUDE clips: folder, file, crop (y0, y1, x0, x1) in the 1920x1080 frame.
VIDEO_SIGNS = {
    "HELLO": ("Greetings/48. Hello", "MVI_0029.MOV", (0, 760, 440, 1400)),
    "HOW_ARE_YOU": ("Greetings/49. How are you", "MVI_0033.MOV", (0, 760, 480, 1440)),
    "THANK_YOU": ("Greetings/55. Thank you", "MVI_0006.MOV", (0, 760, 480, 1440)),
    "GOOD_MORNING": ("Greetings/51. Good Morning", "MVI_0042.MOV", (0, 760, 400, 1360)),
    "GOOD_NIGHT": ("Greetings/54. Good night", "MVI_0002.MOV", (0, 760, 480, 1440)),
}


# ------------------------------------------------------------------ rendering
def render_frames(svgs: list[str], scale: int = 2) -> list[np.ndarray]:
    rows = math.ceil(len(svgs) / COLS)
    cells = "".join(f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">{s}</svg>'
                    for s in svgs)
    html = (f'<!doctype html><html><head><style>html,body{{margin:0;background:#fff}}'
            f'.g{{display:grid;grid-template-columns:repeat({COLS},{W}px);width:{COLS * W}px}}'
            f'svg{{display:block}}</style></head><body><div class="g">{cells}</div></body></html>')
    with tempfile.TemporaryDirectory() as tmp:
        page, png = Path(tmp) / "sheet.html", Path(tmp) / "sheet.png"
        page.write_text(html)
        subprocess.run([CHROME, "--headless=new", "--disable-gpu", "--hide-scrollbars",
                        f"--user-data-dir={tmp}/profile", f"--force-device-scale-factor={scale}",
                        f"--window-size={COLS * W},{rows * H}", f"--screenshot={png}", page.as_uri()],
                       check=True, capture_output=True, timeout=120)
        sheet = cv2.imread(str(png))
    fw, fh = W * scale, H * scale
    return [sheet[(i // COLS) * fh:(i // COLS + 1) * fh, (i % COLS) * fw:(i % COLS + 1) * fw] for i in range(len(svgs))]


def video_frames(gloss: str) -> tuple[list[np.ndarray], int]:
    folder, name, (y0, y1, x0, x1) = VIDEO_SIGNS[gloss]
    cap = cv2.VideoCapture(str(INCLUDE_DIR / folder / name))
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 25
    step = max(1, round(src_fps / FPS))
    frames, i = [], 0
    while True:
        ok, im = cap.read()
        if not ok:
            break
        if i % step == 0:
            frames.append(cv2.resize(im[y0:y1, x0:x1], (W * 2, int(W * 2 * (y1 - y0) / (x1 - x0)) // 2 * 2)))
        i += 1
    if not frames:
        raise RuntimeError(f"Could not read {folder}/{name}")
    return frames, round(src_fps / step)   # play at the real speed


def encode(frames: list[np.ndarray], gloss: str, fps: int) -> None:
    APP_OUT.mkdir(parents=True, exist_ok=True)
    GIF_OUT.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        for i, f in enumerate(frames):
            cv2.imwrite(f"{tmp}/f{i:04d}.png", f)
        pat = f"{tmp}/f%04d.png"
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(fps), "-i", pat,
                        "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                        "-crf", "26", "-preset", "slow", "-movflags", "+faststart", "-an",
                        str(APP_OUT / f"{gloss.lower()}.mp4")], check=True)
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(fps), "-i", pat, "-vf",
                        f"scale={W}:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=96[p];[b][p]paletteuse",
                        "-loop", "0", str(GIF_OUT / f"{gloss.lower()}.gif")], check=True)
    print(f"{gloss}: {len(frames)} frames -> {gloss.lower()}.mp4 / .gif")


def main(only: list[str]) -> None:
    for tool in (CHROME, shutil.which("ffmpeg")):
        if not tool or not Path(tool).exists():
            sys.exit("Needs Google Chrome and ffmpeg (brew install ffmpeg).")
    for gloss, keys in ILLUSTRATED.items():
        if only and gloss not in only:
            continue
        poses = frames_from(keys)
        encode(render_frames([render_pose(p, TITLES[gloss]) for p in poses]), gloss, FPS)
    for gloss in VIDEO_SIGNS:
        if only and gloss not in only:
            continue
        frames, fps = video_frames(gloss)
        encode(frames, gloss, fps)


if __name__ == "__main__":
    main([a.upper() for a in sys.argv[1:]])
