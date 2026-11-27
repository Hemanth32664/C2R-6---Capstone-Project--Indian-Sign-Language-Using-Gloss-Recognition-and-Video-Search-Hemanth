"""Sign illustrations: 3-step strips (1092x286, same layout as the INCLUDE photo strips).

Usage: python scripts/make_sign_guides.py frontend/public/assets/signs
The drawing helpers are also used by scripts/make_sign_animations.py.
"""
import sys
from pathlib import Path

OUT = Path(".")
W, H, GAP = 360, 286, 6
SKIN, SKIN_D, SHIRT, SHIRT_D, HAIR = "#e8b98f", "#c98f63", "#7b9bd8", "#5577bb", "#2b2b2b"
ACC = "#e4572e"
RS, LS = (114, 160), (246, 160)  # signer's right shoulder (viewer left), left shoulder


def figure(brows="normal", mouth="smile", head_dx=0.0, head_dy=0.0):
    s = [f'<rect width="{W}" height="{H}" fill="#f4f5f7"/>',
         f'<path d="M104,{H} L106,180 Q110,146 136,142 L224,142 Q250,146 254,180 L256,{H} Z" fill="{SHIRT}"/>',
         '<path d="M166,142 L180,166 L194,142 Z" fill="#fff" opacity=".8"/>',
         f'<rect x="168" y="104" width="24" height="40" rx="8" fill="{SKIN_D}"/>',
         f'<g transform="translate({head_dx:.1f},{head_dy:.1f})">',
         f'<circle cx="180" cy="74" r="36" fill="{SKIN}"/>',
         f'<path d="M144,70 Q146,32 180,32 Q216,32 216,70 Q206,48 180,50 Q156,50 144,70 Z" fill="{HAIR}"/>',
         '<circle cx="167" cy="76" r="3.2" fill="#222"/><circle cx="193" cy="76" r="3.2" fill="#222"/>']
    if brows == "raised":
        s.append('<path d="M158,62 Q167,55 175,61" stroke="#222" stroke-width="2.6" fill="none" stroke-linecap="round"/>'
                 '<path d="M185,61 Q193,55 202,62" stroke="#222" stroke-width="2.6" fill="none" stroke-linecap="round"/>')
    elif brows == "sad":
        s.append('<path d="M159,67 L174,61" stroke="#222" stroke-width="2.6" stroke-linecap="round"/>'
                 '<path d="M186,61 L201,67" stroke="#222" stroke-width="2.6" stroke-linecap="round"/>')
    else:
        s.append('<path d="M159,66 L174,65" stroke="#222" stroke-width="2.6" stroke-linecap="round"/>'
                 '<path d="M186,65 L201,66" stroke="#222" stroke-width="2.6" stroke-linecap="round"/>')
    if mouth == "smile":
        s.append('<path d="M170,92 Q180,100 190,92" stroke="#8a4b3a" stroke-width="2.6" fill="none" stroke-linecap="round"/>')
    elif mouth == "open":
        s.append('<ellipse cx="180" cy="94" rx="6" ry="5" fill="#8a4b3a"/>')
    elif mouth == "sad":
        s.append('<path d="M171,97 Q180,90 189,97" stroke="#8a4b3a" stroke-width="2.6" fill="none" stroke-linecap="round"/>')
    elif mouth == "flat":
        s.append('<path d="M171,94 L189,94" stroke="#8a4b3a" stroke-width="2.6" stroke-linecap="round"/>')
    s.append("</g>")
    return "".join(s)


def arm(shoulder, elbow, wrist):
    (sx, sy), (ex, ey), (wx, wy) = shoulder, elbow, wrist
    return (f'<path d="M{sx},{sy} L{ex},{ey}" stroke="{SHIRT_D}" stroke-width="24" stroke-linecap="round"/>'
            f'<path d="M{ex},{ey} L{wx},{wy}" stroke="{SKIN_D}" stroke-width="16" stroke-linecap="round"/>')


def g(x, y, rot, body, scale=1.0):
    return f'<g transform="translate({x},{y}) rotate({rot}) scale({scale})">{body}</g>'


def open_palm(x, y, rot=0, mirror=False):
    sx = -1 if mirror else 1
    fingers = "".join(f'<rect x="{dx - 3.5}" y="{-46 + abs(dx) * 0.25}" width="7" height="{26 - abs(dx) * 0.3}" rx="3.5" fill="{SKIN}" stroke="{SKIN_D}" stroke-width="1"/>'
                      for dx in (-10, -3.5, 3.5, 10))
    body = (f'<g transform="scale({sx},1)">{fingers}'
            f'<rect x="-15" y="-24" width="30" height="30" rx="9" fill="{SKIN}" stroke="{SKIN_D}" stroke-width="1"/>'
            f'<rect x="12" y="-22" width="7" height="20" rx="3.5" transform="rotate(35 15 -10)" fill="{SKIN}" stroke="{SKIN_D}" stroke-width="1"/></g>')
    return g(x, y, rot, body)


def fist(x, y, rot=0):
    body = (f'<rect x="-15" y="-13" width="30" height="26" rx="9" fill="{SKIN}" stroke="{SKIN_D}" stroke-width="1.2"/>'
            + "".join(f'<path d="M{dx},-13 L{dx},-3" stroke="{SKIN_D}" stroke-width="1.2"/>' for dx in (-7, 0, 7)))
    return g(x, y, rot, body)


def point(x, y, rot=0):
    """Fist with the index finger extended upward (rotate to aim)."""
    body = (f'<rect x="-4" y="-38" width="8" height="28" rx="4" fill="{SKIN}" stroke="{SKIN_D}" stroke-width="1.2"/>'
            f'<rect x="-15" y="-13" width="30" height="26" rx="9" fill="{SKIN}" stroke="{SKIN_D}" stroke-width="1.2"/>')
    return g(x, y, rot, body)


def flat_o(x, y, rot=0):
    """All fingertips bunched together (pointing up before rotation)."""
    body = (f'<path d="M-14,8 Q-16,-10 -6,-26 Q0,-34 6,-26 Q16,-10 14,8 Z" fill="{SKIN}" stroke="{SKIN_D}" stroke-width="1.2"/>'
            f'<path d="M-6,-24 L-3,-4 M0,-30 L0,-4 M6,-24 L3,-4" stroke="{SKIN_D}" stroke-width="1"/>')
    return g(x, y, rot, body)


def palm_up(x, y, mirror=False):
    sx = -1 if mirror else 1
    body = (f'<g transform="scale({sx},1)"><ellipse cx="0" cy="0" rx="20" ry="9" fill="{SKIN}" stroke="{SKIN_D}" stroke-width="1.2"/>'
            + "".join(f'<rect x="{14 + i}" y="{-9 + i * 4.6}" width="20" height="6" rx="3" fill="{SKIN}" stroke="{SKIN_D}" stroke-width="1"/>' for i in range(4))
            + f'<rect x="-6" y="-16" width="18" height="6" rx="3" transform="rotate(-20)" fill="{SKIN}" stroke="{SKIN_D}" stroke-width="1"/></g>')
    return g(x, y, 0, body)


def arrow(d, dashed=False):
    dash = ' stroke-dasharray="6 5"' if dashed else ""
    return f'<path d="{d}" stroke="{ACC}" stroke-width="3.5" fill="none" stroke-linecap="round" marker-end="url(#ah)"{dash}/>'


def label(text, x=W / 2, y=H - 14):
    return (f'<rect x="{x - len(text) * 4.6 - 10}" y="{y - 18}" width="{len(text) * 9.2 + 20}" height="26" rx="13" fill="#fff" opacity=".92"/>'
            f'<text x="{x}" y="{y}" text-anchor="middle" font-family="Helvetica, Arial, sans-serif" font-size="15" font-weight="700" fill="#333">{text}</text>')


def badge(n):
    return (f'<circle cx="28" cy="28" r="20" fill="{ACC}"/>'
            f'<text x="28" y="35" text-anchor="middle" font-family="Helvetica, Arial, sans-serif" font-size="21" font-weight="700" fill="#fff">{n}</text>')


def rest_left():  # signer's left arm hanging down
    return arm(LS, (262, 222), (266, 268)) + fist(266, 272, 0)


def strip(name, panels, title):
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{3 * W + 2 * GAP}" height="{H}" viewBox="0 0 {3 * W + 2 * GAP} {H}" role="img" aria-label="{title}">',
           f'<defs><marker id="ah" viewBox="0 0 10 10" refX="6" refY="5" markerWidth="5" markerHeight="5" orient="auto-start-reverse">'
           f'<path d="M0,0 L10,5 L0,10 Z" fill="{ACC}"/></marker></defs>',
           '<rect width="100%" height="100%" fill="#fff"/>']
    for i, p in enumerate(panels):
        out.append(f'<g transform="translate({i * (W + GAP)},0)"><svg width="{W}" height="{H}" overflow="hidden">{p}{badge(i + 1)}</svg></g>')
    out.append("</svg>")
    (OUT / name).write_text("".join(out))
    print("wrote", OUT / name)


def main(out_dir):
    global OUT
    OUT = Path(out_dir)
    # ---------------------------------------------------------------- NAMASTE
    def namaste_join(close):
        gap = 0 if close else 16
        s = figure(mouth="smile")
        s += arm(RS, (98, 232), (168 - gap, 206)) + arm(LS, (262, 232), (192 + gap, 206))
        if close:
            s += (f'<path d="M170,214 Q166,186 172,160 Q180,140 188,160 Q194,186 190,214 Z" fill="{SKIN}" stroke="{SKIN_D}" stroke-width="1.4"/>'
                  f'<path d="M180,152 L180,214" stroke="{SKIN_D}" stroke-width="1.4"/>')
        else:
            s += open_palm(170 - gap, 206, 8) + open_palm(190 + gap, 206, -8, mirror=True)
            s += arrow("M116,166 Q132,162 140,166") + arrow("M244,166 Q228,162 220,166")
        return s


    p1 = namaste_join(False) + label("Bring both open palms up")
    p2 = namaste_join(True) + label("Press palms together at chest")
    p3 = namaste_join(True).replace('cy="74"', 'cy="80"').replace('cy="76"', 'cy="82"') + arrow("M268,40 Q290,80 268,112") + label("Small nod / bow")
    # p3: simple nod hint – shift head slightly down
    strip("namaste.svg", [p1, p2, p3], "Namaste sign in three steps")

    # ---------------------------------------------------------------- shared: YOU (point at the person)
    def you_panel(text="Point at the person: YOU", brows="normal"):
        s = figure(brows=brows) + rest_left()
        s += arm(RS, (98, 230), (150, 200)) + point(156, 194, 60)
        s += arrow("M196,172 L232,156")
        return s + label(text)


    # ---------------------------------------------------------------- WHAT ARE YOU DOING
    def do_panel():
        s = figure()
        s += arm(RS, (98, 226), (164, 200)) + arm(LS, (262, 236), (196, 226))
        s += fist(188, 222) + fist(172, 196)
        s += arrow("M136,170 Q150,186 156,190") + arrow("M206,176 Q200,186 196,190", dashed=True).replace("M206,176 Q200,186 196,190", "M150,166 Q160,170 162,178")
        return s + label("Fist taps on fist twice: DO")


    def what_panel():
        s = figure(brows="raised", mouth="open")
        s += arm(RS, (106, 220), (130, 232)) + arm(LS, (254, 220), (230, 232))
        s += palm_up(110, 240, mirror=True) + palm_up(250, 240)
        s += arrow("M100,262 L150,262") + arrow("M150,262 L100,262").replace("M150,262 L100,262", "M150,262 L100,262")
        s += arrow("M212,262 L262,262") + arrow("M262,262 L212,262")
        return s + label("Palms up, shake, eyebrows up: WHAT?", y=30 + 0).replace(f'y="{30 - 18}"', f'y="{30 - 18}"')


    # keep the WHAT label away from the shaking hands: put it at the top, right of the badge
    def what_panel_fixed():
        s = figure(brows="raised", mouth="open")
        s += arm(RS, (98, 226), (110, 238)) + arm(LS, (262, 226), (250, 238))
        s += palm_up(110, 240, mirror=True) + palm_up(250, 240)
        s += arrow("M76,206 L136,206") + arrow("M136,206 L76,206")
        s += arrow("M224,206 L284,206") + arrow("M284,206 L224,206")
        return s + label("Palms up + shake: WHAT?")


    strip("what_are_you_doing.svg", [you_panel(), do_panel(), what_panel_fixed()], "What are you doing sign in three steps")


if __name__ == "__main__":
    main(sys.argv[1])
