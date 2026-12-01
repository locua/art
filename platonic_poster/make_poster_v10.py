"""v10 "Colony": the dot globe of the earlier posters, but every dot is an ant.

A square grid of minimal ant silhouettes (three body ellipses, six bent legs,
two antennae) is drawn on a flat sheet and then pushed, point by point,
through the series lens: a smooth radial magnification that swells the
middle into a dome. Because each ant is warped as a whole, ants toward the rim
are foreshortened like figures painted on a globe, and ants that don't touch
on the flat sheet can't touch after warping (the lens never folds the sheet).

On top: a dodecahedron in the series style -- an exact orthographic
wireframe whose edges are visible only inside the ants' bodies, as if seen
through ant-shaped holes in the paper.

Optional Ouchi effect (--ouchi): inside the dodecahedron's outline the
ants are turned 90 degrees. A region defined only by a change of texture
orientation tends to float and slide against its surround when the eyes
move (Ouchi, 1977), so the solid gets a second, texture-defined outline.

  python make_poster_v10.py
"""
import argparse
import os

import numpy as np

from make_poster_v4 import A2_W, A2_H, compound
from make_poster_v5 import view_from

# ---------------------------------------------------------------- the ant
# local units: ant length ~ 1, head toward -y (page up)
BODY = [  # (cx, cy, rx, ry)
    (0.00, 0.27, 0.165, 0.225),     # gaster
    (0.00, -0.03, 0.075, 0.115),    # thorax
    (0.00, -0.26, 0.105, 0.095),    # head
]
_LEGS_R = [
    [(0.04, -0.07), (0.20, -0.17), (0.27, -0.31)],   # front
    [(0.05, -0.02), (0.24, -0.02), (0.34, 0.07)],    # middle
    [(0.04, 0.03), (0.20, 0.15), (0.27, 0.34)],      # hind
    [(0.03, -0.32), (0.10, -0.42), (0.19, -0.44)],   # antenna
]
LEGS = _LEGS_R + [[(-x, y) for x, y in leg] for leg in _LEGS_R]
LEG_W = [0.045, 0.045, 0.045, 0.03] * 2


def ellipse_pts(cx, cy, rx, ry, n=28):
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return np.column_stack([cx + rx * np.cos(t), cy + ry * np.sin(t)])


BODY_POLYS = [ellipse_pts(*b) for b in BODY]


def lens_map(P, centre, lens_r, magnify, profile):
    d = P - centre
    r = np.linalg.norm(d, axis=-1)
    u = np.clip(r / lens_r, 0, 1)
    bump = (1 - u ** profile) ** 2
    return centre + d * (1 + magnify * bump)[..., None], bump


def best_view(V3, E, rng, tries=20000, min_axis=12):
    """Orthographic view of the dodecahedron with the most clearance between
    corners and unrelated edges, kept away from every symmetry axis (where
    it collapses into a flat pentagon/decagon pattern). Rolled so the solid's
    lowest corner sits straight below its centre (a stable, upright pose)."""
    from solids import random_rotation
    from solids_v2 import symmetry_axes
    axes = symmetry_axes("dodecahedron")
    S = np.array(E)
    best = (-1, None)
    for _ in range(tries):
        R = random_rotation(rng)
        if np.degrees(np.arccos(min(1, np.abs(axes @ R[2]).max()))) < min_axis:
            continue
        P = V3 @ R[:2].T
        D = np.linalg.norm(P[:, None] - P[None], axis=-1)
        np.fill_diagonal(D, np.inf)
        A, B = P[S[:, 0]], P[S[:, 1]]
        AB = B - A
        t = np.clip(((P[None] - A[:, None]) * AB[:, None]).sum(-1) / (AB ** 2).sum(1)[:, None], 0, 1)
        dist = np.linalg.norm(A[:, None] + t[..., None] * AB[:, None] - P[None], axis=-1)
        dist[np.arange(len(S)), S[:, 0]] = np.inf
        dist[np.arange(len(S)), S[:, 1]] = np.inf
        sc = min(D.min(), 1.6 * dist.min())
        if sc > best[0]:
            best = (sc, R)
    R = best[1]
    P = V3 @ R[:2].T
    low = P[np.argmax(P[:, 1])]                    # page y grows down
    ang = np.arctan2(low[0], low[1])
    c, s = np.cos(ang), np.sin(ang)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]) @ R, best[0]


# ---------------------------------------------------------------- render
def poly_d(P):
    return "M" + "L".join(f"{x:.3f} {y:.3f}" for x, y in P) + "Z"


def render(ants, lines, colour, lw, out, title="Colony", layer="through"):
    """ants: list of (body_polys, legs [(pts, width)])."""
    body_d = "".join(poly_d(p) for b, _ in ants for p in b)
    legs = "\n".join(f'<polyline points="{" ".join(f"{x:.3f},{y:.3f}" for x, y in pts)}" '
                     f'stroke-width="{w:.3f}"/>' for _, L in ants for pts, w in L)
    segs = "\n".join(f'<line x1="{a[0]:.3f}" y1="{a[1]:.3f}" x2="{b[0]:.3f}" y2="{b[1]:.3f}"/>'
                     for a, b in lines)
    svg = f'''<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg" width="{A2_W}mm" height="{A2_H}mm" viewBox="0 0 {A2_W} {A2_H}">
  <title>{title}</title>
  <defs><clipPath id="bodies"><path d="{body_d}"/></clipPath></defs>
  <rect width="{A2_W}" height="{A2_H}" fill="#ffffff"/>
  <g fill="none" stroke="#000000" stroke-linecap="round" stroke-linejoin="round">
{legs}
  </g>
  <path d="{body_d}" fill="#000000"/>
  {{LINES}}
</svg>
'''
    line_g = (f'<g stroke="{colour}" stroke-width="{lw:.3f}" stroke-linecap="round"'
              + (' clip-path="url(#bodies)"' if layer == "through" else "") + f'>\n{segs}\n  </g>')
    if layer == "under":          # lines on the paper, ants walk over them
        svg = svg.replace('  <g fill="none" stroke="#000000"', line_g + '\n  <g fill="none" stroke="#000000"', 1)
        svg = svg.replace("  {LINES}\n", "")
    else:
        svg = svg.replace("{LINES}", line_g)
    open(out + ".svg", "w").write(svg)

    from reportlab.lib.colors import HexColor
    from reportlab.lib.units import mm
    from reportlab.pdfgen import canvas
    c = canvas.Canvas(out + ".pdf", pagesize=(A2_W * mm, A2_H * mm))
    c.setTitle(title)
    pt = lambda x, y: (x * mm, (A2_H - y) * mm)
    c.setFillColor(HexColor("#ffffff"))
    c.rect(0, 0, A2_W * mm, A2_H * mm, stroke=0, fill=1)
    def draw_lines():
        c.setStrokeColor(HexColor(colour))
        c.setLineWidth(lw * mm)
        c.setLineCap(1)
        for a, b in lines:
            c.line(*pt(*a), *pt(*b))
    if layer == "under":
        draw_lines()
    c.setStrokeColor(HexColor("#000000"))
    c.setLineCap(1)
    c.setLineJoin(1)
    for _, L in ants:
        for pts, w in L:
            c.setLineWidth(w * mm)
            p = c.beginPath()
            p.moveTo(*pt(*pts[0]))
            for q in pts[1:]:
                p.lineTo(*pt(*q))
            c.drawPath(p, stroke=1, fill=0)

    def bodies():
        p = c.beginPath()
        for b, _ in ants:
            for poly in b:
                p.moveTo(*pt(*poly[0]))
                for q in poly[1:]:
                    p.lineTo(*pt(*q))
                p.close()
        return p
    c.setFillColor(HexColor("#000000"))
    c.drawPath(bodies(), stroke=0, fill=1)
    if layer == "through":
        c.saveState()
        c.clipPath(bodies(), stroke=0, fill=0)
        draw_lines()
        c.restoreState()
    elif layer == "over":
        draw_lines()
    c.showPage()
    c.save()
    return svg


def inside_convex(P, hull):
    """Points inside a convex polygon of either winding."""
    s = np.array([(b[0] - a[0]) * (P[:, 1] - a[1]) - (b[1] - a[1]) * (P[:, 0] - a[0])
                  for a, b in zip(hull, np.roll(hull, -1, axis=0))])
    return (s >= 0).all(axis=0) | (s <= 0).all(axis=0)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cols", type=int, default=22, help="ants across")
    ap.add_argument("--ant", type=float, default=0.80, help="ant length / grid pitch at the edge")
    ap.add_argument("--ant-in", type=float, default=0.92, help="ant length / pitch at the centre")
    ap.add_argument("--magnify", type=float, default=0.45)
    ap.add_argument("--lens", type=float, default=1.3, help="lens radius / figure circumradius")
    ap.add_argument("--profile", type=float, default=3)
    ap.add_argument("--size", type=float, default=270, help="dodecahedron width, mm")
    ap.add_argument("--cy", type=float, default=0.47)
    ap.add_argument("--azim", type=float, default=None,
                    help="fixed camera azimuth (default: search for the cleanest view)")
    ap.add_argument("--elev", type=float, default=24)
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--colour", default="#33d34b")
    ap.add_argument("--line", type=float, default=2.4)
    ap.add_argument("--ouchi", action=argparse.BooleanOptionalAction, default=True,
                    help="turn the ants inside the solid's outline by 90 degrees")
    ap.add_argument("--no-solid", action="store_true")
    ap.add_argument("--layer", default="under", choices=["through", "under", "over"],
                    help="solid seen through the ant bodies, under the ants, or over everything")
    ap.add_argument("--out", default="output/v10/colony_A2")
    ap.add_argument("--dpi", type=int, default=300)
    ap.add_argument("--no-png", action="store_true")
    args = ap.parse_args()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)

    centre = np.array([A2_W / 2, A2_H * args.cy])
    pitch = A2_W / (args.cols + 1)

    # dodecahedron (circumradius sqrt 3 in compound()), exact orthographic view
    V3, E = compound()["dodecahedron"]
    if args.azim is None:
        R, clr = best_view(V3, E, np.random.default_rng(args.seed))
        print(f"dodecahedron view: min corner gap / edge clearance {clr / np.sqrt(3):.3f} "
              f"x circumradius")
    else:
        R = view_from(args.azim, args.elev)
    P2 = V3 @ R[:2].T
    k = args.size / np.ptp(P2[:, 0])
    P2 = centre + (P2 - (P2.max(0) + P2.min(0)) / 2) * k
    lens_r = min(args.lens * np.sqrt(3) * k, A2_W / 2 - 8)

    # outline of the solid on the page (for --ouchi); tested at each ant's
    # warped position, so the turned region matches the drawn solid
    hull = None
    if args.ouchi:
        import necker_field as nf
        hull = nf.hull(P2)

    nx = args.cols + 8
    ny = int(A2_H / pitch) + 8
    gx = (np.arange(nx) - (nx - 1) / 2) * pitch + A2_W / 2
    gy = (np.arange(ny) - (ny - 1) / 2) * pitch + A2_H / 2
    G = np.array([(x, y) for y in gy for x in gx])
    Gw, bump = lens_map(G, centre, lens_r, args.magnify, args.profile)
    turned = inside_convex(Gw, hull) if hull is not None else np.zeros(len(G), bool)

    ants = []
    m = pitch * 0.6
    for g, bmp, turn in zip(G, bump, turned):
        L = pitch * (args.ant + (args.ant_in - args.ant) * bmp)
        rot = np.array([[0, -1], [1, 0]]) if turn else np.eye(2)

        def place(local):
            flat = g + (np.asarray(local) @ rot.T) * L
            return lens_map(flat, centre, lens_r, args.magnify, args.profile)[0]
        body = [place(p) for p in BODY_POLYS]
        allp = np.vstack(body + [place(leg) for leg in LEGS])
        if (allp[:, 0].min() < m or allp[:, 0].max() > A2_W - m or
                allp[:, 1].min() < m or allp[:, 1].max() > A2_H - m):
            continue
        # leg width scales with the local magnification
        s = np.linalg.norm(place([0.01, 0]) - place([0, 0])) / 0.01 / L
        legs = [(place(leg), w * L * s) for leg, w in zip(LEGS, LEG_W)]
        ants.append((body, legs))

    lines = [] if args.no_solid else [(P2[i], P2[j]) for i, j in E]
    print(f"{len(ants)} ants, pitch {pitch:.1f} mm, ant length {args.ant * pitch:.1f}-"
          f"{args.ant_in * pitch * (1 + args.magnify):.1f} mm, "
          f"{'ouchi on' if args.ouchi else 'ouchi off'}")
    svg = render(ants, lines, args.colour, args.line, args.out, layer=args.layer)
    if not args.no_png:
        import cairosvg
        from PIL import Image
        Image.MAX_IMAGE_PIXELS = None
        cairosvg.svg2png(bytestring=svg.encode(), write_to=args.out + ".png",
                         output_width=round(A2_W / 25.4 * args.dpi))
        im = Image.open(args.out + ".png").convert("RGB")
        im.save(args.out + ".png", dpi=(args.dpi, args.dpi), optimize=True)
        im.resize((1240, 1754), Image.LANCZOS).save(
            os.path.join(os.path.dirname(args.out), "preview.png"))
    print("wrote", args.out)


if __name__ == "__main__":
    main()
