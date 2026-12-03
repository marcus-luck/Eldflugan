"""
Eldflugan (Modellflyg Nytt 3/88, 4/88, 5/88) - parametric reconstruction in build123d.

All dimensions in mm, read from the full-size (1:1) magazine plans.
World frame of the assembly:
    X  aft, 0 = front face of the fuselage sides (behind the 10 mm "Front" nose piece)
    Y  to the right (starboard)
    Z  up, 0 = underside of the fuselage at the cabin (bottom planking outer face)

Each part is exported flat/in its own local frame to step/parts/<group>/,
and every instance is placed into step/eldflugan_assembly.step.
"""
import csv
import math
import os
import sys

import numpy as np
from build123d import (Axis, Box, Color, Compound, Cylinder, Line, Location,
                       Plane, Polyline, Spline, ThreePointArc, export_step,
                       extrude, make_face)
from scipy.interpolate import CubicSpline

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(os.path.dirname(HERE), "step")

# --------------------------------------------------------------------------------------
# registry
# --------------------------------------------------------------------------------------
PARTS = []  # dicts: group, name, material, local, instances, note

MAT_COLORS = {
    "balsa": Color(0.93, 0.83, 0.62),
    "plywood": Color(0.78, 0.60, 0.38),
    "pine": Color(0.85, 0.55, 0.30),
    "hardwood": Color(0.60, 0.38, 0.20),
    "dural": Color(0.75, 0.77, 0.80),
    "steel": Color(0.45, 0.45, 0.48),
    "rubber": Color(0.12, 0.12, 0.12),
}


def add(group, name, material, local, instances, note=""):
    if not isinstance(instances, (list, tuple)):
        instances = [instances]
    PARTS.append(dict(group=group, name=name, material=material, local=local,
                      instances=list(instances), note=note))


def mirror_y(s):
    return s.mirror(Plane.XZ)


# --------------------------------------------------------------------------------------
# geometry helpers
# --------------------------------------------------------------------------------------
def poly_face(pts):
    return make_face(Polyline(*[tuple(p) for p in pts], close=True))


def path_face(segs):
    """segs: list of ('L', pts) / ('S', pts) / ('A', (p0, pmid, p1)); consecutive segments share end points."""
    curve = None
    for kind, pts in segs:
        pts = [tuple(float(v) for v in p) for p in pts]
        if kind == "L":
            e = Polyline(*pts)
        elif kind == "S":
            e = Spline(*pts)
        elif kind == "A":
            e = ThreePointArc(*pts)
        else:
            raise ValueError(kind)
        curve = e if curve is None else curve + e
    return make_face(curve)


def plate(face, t):
    return extrude(face, t, dir=(0, 0, 1))


def on_plane(solid, origin, x_dir, z_dir):
    return solid.moved(Location(Plane(origin=origin, x_dir=x_dir, z_dir=z_dir)))


def circle_pts(cx, cy, r, n=24):
    return [(cx + r * math.cos(2 * math.pi * i / n), cy + r * math.sin(2 * math.pi * i / n)) for i in range(n)]


def hole(cx, cy, d, depth=200, z0=-100):
    return Cylinder(d / 2, depth).moved(Location((cx, cy, z0 + depth / 2)))


def rounded_rect_pts(x0, y0, x1, y1, r, n=6):
    pts = []
    corners = [(x1 - r, y0 + r, -90), (x1 - r, y1 - r, 0), (x0 + r, y1 - r, 90), (x0 + r, y0 + r, 180)]
    for cx, cy, a0 in corners:
        for i in range(n + 1):
            a = math.radians(a0 + 90 * i / n)
            pts.append((cx + r * math.cos(a), cy + r * math.sin(a)))
    return pts


def norm(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def stick(p0, p1, section, up=(0, 0, 1)):
    """Prism from p0 to p1. section: 2D pts (u, v); u -> up x dir, v -> ~up."""
    p0 = np.asarray(p0, float)
    p1 = np.asarray(p1, float)
    d = norm(p1 - p0)
    xd = norm(np.cross(up, d))
    L = float(np.linalg.norm(p1 - p0))
    f = poly_face(section)
    s = extrude(f, L, dir=(0, 0, 1))
    return on_plane(s, tuple(p0), tuple(xd), tuple(d))


def thick_polyline(pts, t):
    """closed outline of a polyline with thickness t (mitred)."""
    pts = np.asarray(pts, float)
    n = len(pts)
    left, right = [], []
    for i in range(n):
        if i == 0:
            d = norm(pts[1] - pts[0]); nrm = np.array([-d[1], d[0]]); m = nrm
            left.append(pts[i] + nrm * t / 2); right.append(pts[i] - nrm * t / 2)
            continue
        if i == n - 1:
            d = norm(pts[i] - pts[i - 1]); nrm = np.array([-d[1], d[0]])
            left.append(pts[i] + nrm * t / 2); right.append(pts[i] - nrm * t / 2)
            continue
        d0 = norm(pts[i] - pts[i - 1]); d1 = norm(pts[i + 1] - pts[i])
        n0 = np.array([-d0[1], d0[0]]); n1 = np.array([-d1[1], d1[0]])
        m = norm(n0 + n1)
        k = (t / 2) / max(np.dot(m, n0), 1e-6)
        left.append(pts[i] + m * k); right.append(pts[i] - m * k)
    return [tuple(p) for p in left] + [tuple(p) for p in right[::-1]]


def line_intersect(p, dp, q, dq):
    """intersection of p + a*dp and q + b*dq (2D)."""
    A = np.array([[dp[0], -dq[0]], [dp[1], -dq[1]]], float)
    a, _ = np.linalg.solve(A, np.array(q, float) - np.array(p, float))
    return np.array(p, float) + a * np.array(dp, float)


# ======================================================================================
# FUSELAGE outline (read from side view, issue 3 pp. 25-28, pages stitched)
# ======================================================================================
FUS_LEN = 770.0


def z_bot(X):  # outer underside
    if X <= 152:
        return 10.6 * (1 - X / 152)
    if X <= 309:
        return 0.0
    return 0.0975 * (X - 309)


INC = math.atan((127.0 - 121.5) / (311.5 - 165.5))  # roof/wing seat slope from former heights


def z_roof(X):  # top of formers 2/4 = wing seat
    return 127.0 - math.tan(INC) * (X - 165.5)


def z_top_nose(X):  # outer top of the nose deck
    return 58.4 + 0.0767 * X


DECK_Z = 72.6  # outer top of rear deck
W_KNOTS = [(0, 64.5), (66, 64.5), (165, 74.5), (219, 75.0), (312, 80.0), (FUS_LEN, 5.0)]


def W(X):  # outer width over the side sheets
    xs, ws = zip(*W_KNOTS)
    return float(np.interp(X, xs, ws))


SIDE_T = 2.0
PLANK_T = 2.0
WS_BOT = (142.0, z_top_nose(142.0))       # windshield outer line, bottom
WS_TOP = (157.0, z_roof(157.0))           # windshield outer line, top
RW_TOP = (318.0, z_roof(318.0))           # rear window, top
RW_BOT = (353.0, DECK_Z)                  # rear window, bottom

# former stations (front face X, bottom Z, drawn height, width = outer width - 2 sides)
FORMERS = {
    1: dict(X=64.5, H=52.5),
    2: dict(X=164.0, H=125.0),
    3: dict(X=217.5, H=57.0),
    4: dict(X=310.0, H=119.5),
}
for k, f in FORMERS.items():
    f["Zb"] = z_bot(f["X"]) + PLANK_T
    f["Wd"] = round(W(f["X"] + 1.5) - 2 * SIDE_T, 1)

LONG_Z0, LONG_H = 28.0, 24.0         # lower long longerons
LONG_X0, LONG_X1 = 39.5, 315.0
UPPER_H = 22.0
UPPER_X0, UPPER_X1 = 150.0, 327.0


def side_outline():
    pts = []
    xs = [0, 60, 120, 152, 200, 309, 400, 500, 600, 700, FUS_LEN]
    for X in xs:
        pts.append((X, z_bot(X) + PLANK_T))
    pts += [(FUS_LEN, DECK_Z - PLANK_T), (353.0, DECK_Z - PLANK_T), (345.0, 60.0), (157.0, 60.0), (0.0, 45.0)]
    return pts


def side_top_edge_nose(X):
    return 45.0 + (60.0 - 45.0) * X / 157.0


def build_fuselage():
    g = "fuselage"
    # ---------------- side sheets -------------------------------------------------------
    f = poly_face(side_outline())
    side_local = plate(f, SIDE_T)  # local x=X, y=Z, z=thickness
    inst = []
    knots = W_KNOTS
    for (xa, wa), (xb, wb) in zip(knots[:-1], knots[1:]):
        piece = side_local & Box(xb - xa, 200, 20).moved(Location(((xa + xb) / 2, 100, 0)))
        s = (wb - wa) / 2 / (xb - xa)
        d = norm((1, s, 0))
        n = norm((s, -1, 0))
        origin = np.array((xa, wa / 2, 0.0)) - xa * d
        inst.append(on_plane(piece, tuple(origin), tuple(d), tuple(n)))
    right = Compound(inst)
    add(g, "side_sheet", "balsa", side_local, [right, mirror_y(right)],
        "2 mm balsa 'kroppsida', 1 left + 1 right (mirror). Flat pattern; bent inwards in plan when assembled.")

    # ---------------- formers ----------------------------------------------------------
    def former_base(k):
        fd = FORMERS[k]
        w, h = fd["Wd"], fd["H"]
        return w, h

    def corner_notches(w, h, top=False, leg=10.0):
        cuts = []
        for sx in (-1, 1):
            cuts.append(poly_face([(sx * w / 2, 0), (sx * (w / 2 - leg), 0), (sx * w / 2, leg)]))
            if top:
                cuts.append(poly_face([(sx * w / 2, h), (sx * (w / 2 - leg), h), (sx * w / 2, h - leg)]))
        return cuts

    def longeron_notches(k, w):
        fd = FORMERS[k]
        zc = LONG_Z0 + LONG_H / 2 - fd["Zb"]
        cuts = []
        for sx in (-1, 1):
            x0 = sx * w / 2
            cuts.append(poly_face([(x0, zc - 9), (x0 - sx * 3, zc - 9), (x0 - sx * 3, zc + 9), (x0, zc + 9)]))
        return cuts

    def finish_former(k, face, extra_cuts=(), holes=(), top_corners=False):
        w, h = former_base(k)
        solid = plate(face, 3.0)
        for c in list(corner_notches(w, h, top_corners)) + list(longeron_notches(k, w)) + list(extra_cuts):
            solid = solid - plate(c, 3.0).moved(Location((0, 0, 0)))
        for (hx, hy, d) in holes:
            solid = solid - hole(hx, hy, d)
        return solid

    # former 1 (motor former)
    w, h = former_base(1)
    f1 = poly_face([(-w / 2, 0), (w / 2, 0), (w / 2, h), (-w / 2, h)])
    mm_slot = poly_face([(-3.1, 3.0), (3.1, 3.0), (3.1, h + 1), (-3.1, h + 1)])
    sp1 = finish_former(1, f1, [mm_slot],
                        holes=[(-18.8, h / 2 + 17.2, 3.5), (-21.0, h / 2 - 0.8, 4.5), (-13.0, h / 2 - 0.8, 4.5)],
                        top_corners=True)
    # former 2
    w, h = former_base(2)
    f2 = poly_face([(-w / 2, 0), (w / 2, 0), (w / 2, h), (-w / 2, h)])
    cut2 = poly_face(rounded_rect_pts(-26, h / 2 + 3 - 48, 26, h / 2 + 3 + 48, 7))
    sp2 = finish_former(2, f2, [cut2])
    # former 3 (U-shaped)
    w, h = former_base(3)
    arm = 12.0
    u_in = rounded_rect_pts(-w / 2 + arm, 15.0, w / 2 - arm, h + 20, 6)
    f3 = poly_face([(-w / 2, 0), (w / 2, 0), (w / 2, h), (-w / 2, h)])
    sp3 = finish_former(3, f3, [poly_face(u_in)])
    # former 4
    w, h = former_base(4)
    f4 = poly_face([(-w / 2, 0), (w / 2, 0), (w / 2, h), (-w / 2, h)])
    cut4 = poly_face(rounded_rect_pts(-29, h - 58.1, 29, h - 10.1, 6))
    servo_z = 30.4 - FORMERS[4]["Zb"]
    slot4 = poly_face([(-16, servo_z), (16, servo_z), (16, servo_z + 3.4), (-16, servo_z + 3.4)])
    sp4 = finish_former(4, f4, [cut4, slot4])

    for k, solid in zip((1, 2, 3, 4), (sp1, sp2, sp3, sp4)):
        fd = FORMERS[k]
        world = on_plane(solid, (fd["X"], 0, fd["Zb"]), (0, 1, 0), (1, 0, 0))
        add(g, f"former_{k}", "plywood", solid, world, "3 mm plywood 'spant %d'" % k)

    # ---------------- lower long longerons (3 mm ply, 'halvt-i-halvt') ------------------
    L = LONG_X1 - LONG_X0
    lf = poly_face([(0, 0), (L, 0), (L, LONG_H), (0, LONG_H)])
    lon = plate(lf, 3.0)
    for k, fd in FORMERS.items():
        x = fd["X"] - LONG_X0
        for y0 in (0, LONG_H - 3):
            lon = lon - Box(3.0, 3.0, 10).moved(Location((x + 1.5, y0 + 1.5, 0)))
    inst = []
    ya = W(LONG_X0) / 2 - SIDE_T
    yb = W(LONG_X1) / 2 - SIDE_T
    d = norm((L, yb - ya, 0))
    n = norm((d[1], -d[0], 0))
    inst.append(on_plane(lon, (LONG_X0, ya, LONG_Z0), tuple(d), tuple(n)))
    add(g, "longeron_lower_long", "plywood", lon, [inst[0], mirror_y(inst[0])],
        "3 mm plywood, 2 pcs. Notched at every former.")

    # ---------------- upper short longerons ------------------------------------------------
    L = UPPER_X1 - UPPER_X0
    uf = poly_face([(0, 0), (L, 0), (L, UPPER_H), (0, UPPER_H)])
    up = plate(uf, 3.0)
    for x0 in (0, L - 15):
        up = up - Box(15, 6, 10).moved(Location((x0 + 7.5, UPPER_H / 2, 0)))
    up_len_dir = norm((math.cos(INC), 0, -math.sin(INC)))
    # wing-mount bit notches (top edge)
    WM_X = [175.2, 295.0]
    for xc in WM_X:
        x = (xc - UPPER_X0) / math.cos(INC)
        up = up - Box(16, 4, 10).moved(Location((x, UPPER_H - 2, 0)))
    ya = W(0.5 * (UPPER_X0 + UPPER_X1)) / 2 - SIDE_T
    world = on_plane(up, (UPPER_X0, ya, z_roof(UPPER_X0) - UPPER_H * math.cos(INC)),
                     tuple(up_len_dir), (0, -1, 0))
    add(g, "longeron_upper_short", "plywood", up, [world, mirror_y(world)],
        "3 mm plywood, 2 pcs. End forks as drawn; top notches take the wing-mount blocks.")

    # ---------------- servo plate -------------------------------------------------------------
    sp = [(-32.5, 0), (32.5, 0), (32.5, 91), (15.5, 91), (15.5, 95), (-15.5, 95), (-15.5, 91), (-32.5, 91)]
    servo = plate(poly_face(sp), 3.0)
    servo = servo - plate(poly_face([(-24, 10), (24, 10), (24, 87), (-24, 87)]), 3.0)
    for sx in (-1, 1):
        servo = servo - hole(sx * 29.0, 3.5, 3.0)
        for yy in (15.5, 25.5, 40.5, 50.5, 65.5, 75.5):
            servo = servo - hole(sx * 28.3, yy, 1.5)
    world = on_plane(servo, (220.5, 0, 30.4), (0, 1, 0), (0, 0, 1)).rotate(Axis.Z, 0)
    # local y points aft
    world = servo.rotate(Axis.Z, -90).moved(Location((220.5, 0, 30.4)))
    add(g, "servo_plate", "plywood", servo, world,
        "3 mm plywood, room for 3 servos (throttle, elevator, rudder). Rear tab fits slot in former 4, "
        "front screwed to the hardwood blocks on former 3.")

    # hardwood blocks on former 3
    hb = Box(10, 10, 10).moved(Location((5, 5, 5)))
    blocks = [hb.moved(Location((FORMERS[3]["X"] + 3.0, sx * 26 - 5, 30.4 - 10))) for sx in (-1, 1)]
    add(g, "hardwood_block_servo_plate", "hardwood", hb, blocks, "10x10 mm hardwood, 10 mm long, glued to former 3.")

    # ---------------- landing-gear block ----------------------------------------------------
    lgb = Box(68, 15, 15).moved(Location((0, 7.5, 7.5)))
    for sx in (-1, 1):
        lgb = lgb - Cylinder(1.25, 40).moved(Location((sx * 19, 7.5, 0)))
    world = lgb.moved(Location((0, 0, 0))).rotate(Axis.Z, 90)  # length along Y
    world = Box(15, 68, 15).moved(Location((FORMERS[2]["X"] - 7.5, 0, 2 + 7.5)))
    for sx in (-1, 1):
        world = world - Cylinder(1.25, 40).moved(Location((FORMERS[2]["X"] - 7.5, sx * 19, 0)))
    add(g, "landing_gear_block", "plywood", lgb, world,
        "15x15 mm (laminated) plywood, glued to the front of former 2; two wood screws hold the dural gear.")

    # ---------------- wing mounting blocks ----------------------------------------------------
    for i, xc in enumerate(WM_X):
        Lb = W(xc) - 2 * SIDE_T
        blk = Box(Lb, 16, 8).moved(Location((0, 8, 4)))
        for sx in (-1, 1):
            blk = blk - Box(3, 20, 4).moved(Location((sx * (Lb / 2 - 1.5), 8, 2)))
        holes_y = [0.0] if i == 0 else [-22.5, 22.5]
        for hy in holes_y:
            blk = blk - Cylinder(1.5, 40).moved(Location((hy, 8, 0)))
        ztop = z_roof(xc)
        world = blk.rotate(Axis.Z, 90).moved(Location((xc + 8, 0, ztop - 8)))
        add(g, f"wing_mount_block_{'front' if i == 0 else 'rear'}", "plywood", blk, world,
            "Plywood 'bit for vingfäste', half-lapped into the upper longerons; 3 mm nylon wing screws.")

    # ---------------- motor mount -------------------------------------------------------------
    def mmap(x, y):  # motor-mount drawing coords -> (X, Z)
        return (x - 38.5, 279.5 - y)
    outer = [mmap(*p) for p in [(37, 222), (106, 218), (106, 272), (38, 265), (37, 257), (83, 257), (83, 233), (37, 233)]]
    mmf = poly_face(outer)
    mm = plate(mmf, 6.0)
    for (x, y) in [(58, 229), (69, 229), (60, 262), (71, 262)]:
        X, Z = mmap(x, y)
        mm = mm - hole(X, Z, 3.5)
    world = on_plane(mm, (0, 3.0, 0), (1, 0, 0), (0, -1, 0))
    add(g, "motor_mount", "plywood", mm, world,
        "6-8 mm plywood (6 mm modelled). Slides down into the slot in former 1; side-mounted engine bolts "
        "to the arms. Drill engine holes to suit your engine.")

    # ---------------- nose: front + cheeks ---------------------------------------------------
    fr = [(0, 0), (81, 0), (81, 49), (0, 49), (0, 37.5), (42, 37.5)]
    frf = path_face([("L", [(0, 0), (81, 0), (81, 49), (0, 49), (0, 37.5), (42, 37.5)]),
                     ("A", [(42, 37.5), (55, 24.5), (42, 11.5)]),
                     ("L", [(42, 11.5), (0, 11.5), (0, 0)])])
    front = plate(frf, 10.0)
    world = on_plane(front, (0.0, 40.5, 34.5 - 24.5), (0, -1, 0), (-1, 0, 0))
    add(g, "nose_front", "balsa", front, world,
        "10 mm balsa 'Front' blank 81x49 with slot for the side-mounted engine; shape to the nose after gluing.")
    ck = plate(poly_face([(0, 0), (70, 0), (70, 33), (0, 33)]), 10.0)
    world = on_plane(ck, (0, W(0) / 2 + 10, 13.0), (1, 0, 0), (0, -1, 0))
    add(g, "nose_cheek", "balsa", ck, [world, mirror_y(world)],
        "10 mm balsa 'Kinder' blank, 2 pcs; glued outside the sides at the nose and carved round "
        "(engine-cylinder cut-out on the engine side made after fitting).")

    # ---------------- lists (10x10 balsa) ---------------------------------------------------
    xs = sorted(set([0, 66, 152, 165, 219, 309, 312, FUS_LEN]))
    tri = [(0, 0), (-10, 0), (0, 10)]
    segs = []
    total = 0.0
    for xa, xb in zip(xs[:-1], xs[1:]):
        p0 = (xa, W(xa) / 2 - SIDE_T, z_bot(xa) + PLANK_T)
        p1 = (xb, W(xb) / 2 - SIDE_T, z_bot(xb) + PLANK_T)
        segs.append(stick(p0, p1, tri))
        total += float(np.linalg.norm(np.subtract(p1, p0)))
    r = Compound(segs)
    local = extrude(poly_face([(0, 0), (10, 0), (0, 10)]), total, dir=(0, 0, 1))
    add(g, "list_bottom_triangular", "balsa", local, [r, mirror_y(r)],
        f"10x10 mm triangular balsa, 2 pcs x {total:.0f} mm, in the bottom corners.")

    sq = [(0, 0), (-10, 0), (-10, -10), (0, -10)]
    p0 = (353.0, W(353) / 2 - SIDE_T, DECK_Z - PLANK_T)
    p1 = (FUS_LEN - 8, W(FUS_LEN - 8) / 2 - SIDE_T, DECK_Z - PLANK_T)
    r = stick(p0, p1, sq)
    Lr = float(np.linalg.norm(np.subtract(p1, p0)))
    add(g, "list_rear_top_square", "balsa", Box(10, 10, Lr).moved(Location((5, 5, Lr / 2))), [r, mirror_y(r)],
        f"10x10 mm balsa, 2 pcs x {Lr:.0f} mm, under the rear deck.")

    sqn = [(0, 0), (-10, 0), (-10, 10), (0, 10)]
    segs = []
    total = 0.0
    for xa, xb in ((0, 66), (66, 142)):
        p0 = (xa, W(xa) / 2, side_top_edge_nose(xa))
        p1 = (xb, W(xb) / 2, side_top_edge_nose(xb))
        segs.append(stick(p0, p1, sqn))
        total += float(np.linalg.norm(np.subtract(p1, p0)))
    r = Compound(segs)
    add(g, "list_nose_top_square", "balsa", Box(10, 10, total).moved(Location((5, 5, total / 2))), [r, mirror_y(r)],
        f"10x10 mm balsa, 2 pcs x {total:.0f} mm, along the top of the nose sides.")

    ups = []
    for X in (415.0, 512.0):
        z0 = z_bot(X) + PLANK_T + 10
        z1 = DECK_Z - PLANK_T - 10
        ups.append(stick((X, W(X) / 2 - SIDE_T, z0), (X, W(X) / 2 - SIDE_T, z1),
                         [(0, -5), (10, -5), (10, 5), (0, 5)], up=(1, 0, 0)))
    Lu = z1 - z0
    r = Compound(ups)
    add(g, "list_rear_upright", "balsa", Box(10, 10, Lu).moved(Location((5, 5, Lu / 2))), [r, mirror_y(r)],
        "10x10 mm balsa uprights in the rear fuselage, 4 pcs (2 per side).")

    # windshield posts (behind the 8 mm windshield)
    A = np.array(WS_BOT)
    B = np.array(WS_TOP)
    dws = norm(B - A)
    nws = np.array([dws[1], -dws[0]])
    a8 = A + 8 * nws
    b8 = B + 8 * nws
    wy = W(155) / 2 - SIDE_T
    post = stick((a8[0], wy, a8[1]), (b8[0], wy, b8[1]), [(0, 0), (10, 0), (10, 10), (0, 10)],
                 up=(float(nws[0]), 0, float(nws[1])))
    post = post & Box(100, 200, 200).moved(Location((FORMERS[2]["X"] - 50, 0, 100)))  # stop at former 2
    Lp = float(np.linalg.norm(b8 - a8))
    add(g, "list_windshield_post", "balsa", Box(10, 10, Lp).moved(Location((5, 5, Lp / 2))), [post, mirror_y(post)],
        "10x10 mm balsa, 2 pcs, behind the 8 mm windshield planking.")

    # transverse triangular lists at the windshield and rear-window bases
    wb = W(150) - 2 * SIDE_T
    trw = stick((a8[0], -wb / 2, a8[1]), (a8[0], wb / 2, a8[1]),
                [(0, 0), (10, 0), (0, -10)], up=(0, 0, 1))
    add(g, "list_windshield_base_triangular", "balsa",
        extrude(poly_face([(0, 0), (10, 0), (0, 10)]), wb, dir=(0, 0, 1)), trw,
        "10x10 mm triangular balsa across the base of the windshield planking.")

    # ---------------- 8 mm windshield / rear-window planking --------------------------------
    def slope_plate(P0, P1, inward, name, note):
        P0 = np.asarray(P0, float); P1 = np.asarray(P1, float)
        d = norm(P1 - P0)
        L = float(np.linalg.norm(P1 - P0))
        wa, wb_ = W(P0[0]), W(P1[0])
        face = poly_face([(0, -wa / 2), (L, -wb_ / 2), (L, wb_ / 2), (0, wa / 2)])
        loc = plate(face, 8.0)
        world = on_plane(loc, (P0[0], 0, P0[1]), (d[0], 0, d[1]), (inward[0], 0, inward[1]))
        add(g, name, "balsa", loc, world, note)
    slope_plate(WS_BOT, WS_TOP, nws, "windshield_planking_8mm",
                "8 mm balsa sloping front deck of the cabin ('8 mm plankning').")
    C = np.array(RW_TOP); D = np.array(RW_BOT)
    drw = norm(D - C)
    nrw = np.array([-drw[1], drw[0]])
    if nrw[0] > 0:
        nrw = -nrw
    slope_plate(RW_TOP, RW_BOT, nrw, "rear_window_planking_8mm", "8 mm balsa sloping rear cabin deck.")
    c8 = C + 8 * nrw; d8 = D + 8 * nrw
    wb = W(345) - 2 * SIDE_T
    trr = stick((d8[0], -wb / 2, d8[1]), (d8[0], wb / 2, d8[1]), [(0, 0), (-10, 0), (0, -10)], up=(0, 0, 1))
    add(g, "list_rear_window_base_triangular", "balsa",
        extrude(poly_face([(0, 0), (10, 0), (0, 10)]), wb, dir=(0, 0, 1)), trr,
        "10x10 mm triangular balsa across the base of the rear-window planking.")

    # ---------------- 2 mm planking ---------------------------------------------------------
    def plank(xa, xb, zfun, name, note, inner=False):
        za, zb = zfun(xa), zfun(xb)
        L = math.hypot(xb - xa, zb - za)
        c = L / (xb - xa)
        xs_ = [x for x, _ in W_KNOTS if xa < x < xb]
        xs_ = [xa] + xs_ + [xb]
        pts = [((x - xa) * c, -W(x) / 2) for x in xs_] + [((x - xa) * c, W(x) / 2) for x in xs_[::-1]]
        loc = plate(poly_face(pts), PLANK_T)
        d = norm((xb - xa, 0, zb - za))
        n = np.array([-d[2], 0, d[0]])
        world = on_plane(loc, (xa, 0, za), tuple(d), tuple(n))
        add(g, name, "balsa", loc, world, note)
    plank(0, 152, z_bot, "bottom_planking_nose", "2 mm balsa, cross-grain strips (modelled as one sheet).")
    plank(152, 309, z_bot, "bottom_planking_mid", "2 mm balsa, cross-grain strips (modelled as one sheet).")
    plank(309, FUS_LEN, z_bot, "bottom_planking_rear", "2 mm balsa, cross-grain strips (modelled as one sheet).")
    plank(0, 142, lambda x: z_top_nose(x) - PLANK_T, "top_planking_nose",
          "2 mm balsa, cross-grain strips (modelled as one sheet).")
    plank(353, FUS_LEN, lambda x: DECK_Z - PLANK_T, "top_planking_rear_deck",
          "2 mm balsa, cross-grain strips (modelled as one sheet).")

    # ---------------- tail-wheel plate ----------------------------------------------------------
    twp = plate(poly_face([(0, -5.5), (25, -3), (25, 3), (0, 5.5)]), 1.0)
    twp = twp - Box(3, 2.5, 4).moved(Location((22.5, 0, 0.5)))
    world = twp.moved(Location((FUS_LEN - 25, 0, 0))).rotate(Axis.Y, 0)
    world = on_plane(twp, (FUS_LEN - 25, 0, z_bot(FUS_LEN - 25)), (1, 0, 0.0975), (-0.0975, 0, 1))
    world = world.moved(Location((0, 0, -1.0)))
    add(g, "tailwheel_plate_1mm", "plywood", twp, world, "1 mm plywood under the tail; holds the tail-wheel wire.")


# ======================================================================================
# LANDING GEAR
# ======================================================================================
def build_gear():
    g = "landing_gear"
    lgx = FORMERS[2]["X"] - 7.5
    ctr = [(-102.5, -72.5), (-29.5, -1.5), (29.5, -1.5), (102.5, -72.5)]
    face = poly_face(thick_polyline(ctr, 3.0))
    strip = plate(face, 20.0)  # local x=Y, y=Z, z=X
    for sx in (-1, 1):
        strip = strip - Cylinder(1.6, 20).rotate(Axis.X, 90).moved(Location((sx * 19, -1.5, 10)))
        strip = strip - Cylinder(1.6, 20).rotate(Axis.Y, 90).moved(Location((sx * 101.3, -71.3, 10)))
    world = on_plane(strip, (lgx - 10, 0, 0), (0, 1, 0), (1, 0, 0))
    add(g, "main_gear_dural", "dural", strip, world,
        "3 mm dural strip, 20 mm wide (width assumed), bent as drawn; 2 wood screws into the gear block.")
    wheel = Cylinder(22.5, 14) - Cylinder(1.6, 20)
    try:
        wheel = wheel.fillet(5.0, wheel.edges().filter_by(lambda e: abs(e.radius - 22.5) < 0.1 if e.geom_type == "CIRCLE" else False))
    except Exception:
        pass
    wheels = []
    for sx in (-1, 1):
        wheels.append(wheel.rotate(Axis.X, 90).moved(Location((lgx, sx * 111.0, -72.5))))
    add(g, "main_wheel_45", "rubber", wheel, wheels, "Ø45 mm wheel (bought), 3 mm axle.")
    axle = Cylinder(1.5, 30)
    axles = [axle.rotate(Axis.X, 90).moved(Location((lgx, sx * 108.0, -72.5))) for sx in (-1, 1)]
    add(g, "axle_M3x30", "steel", axle, axles, "M3 screw as axle, nut + washer + lock nut.")
    tw = Cylinder(9, 6) - Cylinder(0.8, 10)
    add(g, "tail_wheel_18", "rubber", tw, tw.rotate(Axis.X, 90).moved(Location((790, 0, 27))),
        "Ø18 mm tail wheel.")
    pts = [(FUS_LEN - 4, 0, z_bot(FUS_LEN - 4) + 3), (FUS_LEN - 2, 0, 33), (790, 0, 27)]
    segs = []
    for a, b in zip(pts[:-1], pts[1:]):
        L = float(np.linalg.norm(np.subtract(b, a)))
        segs.append(on_plane(Cylinder(0.75, L).moved(Location((0, 0, L / 2))), a, tuple(norm(np.cross((0, 1, 0), np.subtract(b, a)))) if abs(norm(np.subtract(b, a))[1]) < 0.9 else (1, 0, 0), tuple(norm(np.subtract(b, a)))))
    segs.append(Cylinder(0.75, 12).rotate(Axis.X, 90).moved(Location((790, 0, 27))))
    wire = Compound(segs)
    add(g, "tail_wheel_wire", "steel", wire, wire, "1.5 mm piano wire (dia. assumed), tail wheel leg.")


# ======================================================================================
# WING (issue 4, pp. 22-28)
# ======================================================================================
CHORD = 199.0
_UP = [(6, 12.0), (9.5, 14.9), (13.5, 16.7), (17.5, 18.1), (21.5, 19.7), (25.5, 20.8), (29.5, 21.9),
       (33.5, 22.6), (37.5, 23.1), (41.5, 23.5), (45.5, 23.5), (53.5, 23.3), (61.5, 23.1), (69.5, 22.9),
       (77.5, 22.2), (85.5, 21.3), (93.5, 20.4), (101.5, 19.4), (109.5, 18.1), (117.5, 16.9), (125.5, 15.5),
       (133.5, 14.1), (141.5, 12.8), (149.5, 11.4), (157.5, 9.9), (165.5, 8.4), (173.5, 6.9), (181.5, 5.4),
       (189.5, 3.9), (199.0, 2.0)]
_cs = CubicSpline([p[0] for p in _UP], [p[1] for p in _UP])


def h(x):
    x = float(x)
    if x < 6:
        return 6 + math.sqrt(max(0.0, 36 - (6 - x) ** 2))
    return float(_cs(x))


def upper(x0, x1, off=0.0, n=None):
    n = n or max(4, int(abs(x1 - x0) / 4) + 2)
    return [(x, h(x) + off) for x in np.linspace(x0, x1, n)]


RIB_S = [40.0 + 50.0 * k for k in range(12)]   # rib 1 (inner rib) .. rib 12
SEMI = 600.0
LE_X = 11.5          # back of the 8x15 leading edge
TE_X = 158.0         # front of the 40 mm trailing-edge stock
SPAR_TOP = (38.5, 41.5)   # 3x5 balsa, 5 deep
SPAR_BOT = (67.5, 72.5)   # 5x13 pine, 13 deep
FLAP = dict(s0=84.0, s1=332.0, c0=163.0)
AIL = dict(s0=335.0, s1=583.0, c0=167.0)
DIHEDRAL = math.degrees(math.atan(20.0 / 560.0))  # "20 mm under each tip"
WING_TX = 157.0 - 13.0 * math.cos(INC)
WING_TZ = z_roof(157.0) + 13.0 * math.sin(INC)


def rib_face():
    ts = SPAR_TOP
    segs = [("S", upper(LE_X, ts[0], -1.0)),
            ("L", [(ts[0], h(ts[0]) - 1.0), (ts[0], h(40) - 5), (ts[1], h(40) - 5), (ts[1], h(ts[1]))]),
            ("S", upper(ts[1], TE_X)),
            ("L", [(TE_X, h(TE_X)), (TE_X, 0), (SPAR_BOT[1], 0), (SPAR_BOT[1], 13), (SPAR_BOT[0], 13),
                   (SPAR_BOT[0], 0), (LE_X, 0), (LE_X, h(LE_X) - 1.0)])]
    return path_face(segs)


def inner_rib_face():
    ts = SPAR_TOP
    x0, x1 = 13.0, 150.0
    segs = [("S", upper(x0, ts[0], -1.0)),
            ("L", [(ts[0], h(ts[0]) - 1.0), (ts[0], h(40) - 5), (ts[1], h(40) - 5), (ts[1], h(ts[1]) - 1.0)]),
            ("S", upper(ts[1], x1, -1.0)),
            ("L", [(x1, h(x1) - 1.0), (x1, 1.5), (72.5, 1.5), (72.5, 13), (62.5, 13), (62.5, 1.5), (x0, 1.5),
                   (x0, h(x0) - 1.0)])]
    return path_face(segs)


def chord_plane_solid(face, s0, s1):
    """extrude a (chord, height) profile along span from s0 to s1 (wing-local frame)."""
    sol = extrude(face, s1 - s0, dir=(0, 0, 1))
    return on_plane(sol, (0, s1, 0), (1, 0, 0), (0, -1, 0))


def rib_world(solid2mm, s):
    return on_plane(solid2mm, (0, s + 1.0, 0), (1, 0, 0), (0, -1, 0))


def wing_half_to_world(sol, left=False):
    s = sol.rotate(Axis.X, DIHEDRAL)
    if left:
        s = mirror_y(s)
    return wing_center_to_world(s)


def wing_center_to_world(sol):
    return sol.rotate(Axis.Y, math.degrees(INC)).moved(Location((WING_TX, 0, WING_TZ)))


def build_wing():
    g = "wing"

    def both(local_half_solid):
        return [wing_half_to_world(local_half_solid), wing_half_to_world(local_half_solid, left=True)]

    # ribs
    rib = plate(rib_face(), 2.0)
    inst = []
    for s in RIB_S[1:]:
        r = rib_world(rib, s)
        inst += both(r)
    add(g, "rib_standard", "balsa", rib, inst,
        "2 mm balsa, ribs 2-12 (22 pcs + spares; plan says make 28-30). Top cut 1 mm down in front of the "
        "3x5 spar for the LE sheeting.")
    irib = plate(inner_rib_face(), 2.0)
    add(g, "rib_inner", "balsa", irib, both(rib_world(irib, RIB_S[0])),
        "2 mm balsa inner rib (rib 1), 2 pcs; lower - stands on the 1.5 mm ply centre plate, top planked.")

    # leading edge
    lef = path_face([("S", upper(LE_X, 6.0)), ("A", [(6, 12), (0, 6), (6, 0)]),
                     ("L", [(6, 0), (LE_X, 0), (LE_X, h(LE_X))])])
    le = chord_plane_solid(lef, 0, SEMI)
    add(g, "leading_edge_8x15", "balsa", le, both(le),
        "8x15 mm balsa, bevelled/sanded to the airfoil nose. 2 pcs x 600 mm.")

    # spars
    sb = chord_plane_solid(poly_face([(SPAR_BOT[0], 0), (SPAR_BOT[1], 0), (SPAR_BOT[1], 13), (SPAR_BOT[0], 13)]), 0, 590)
    add(g, "spar_pine_5x13", "pine", sb, both(sb), "5x13 mm pine main spar, bevelled at the centre for dihedral. 2 pcs.")
    st = chord_plane_solid(poly_face([(SPAR_TOP[0], h(40) - 5), (SPAR_TOP[1], h(40) - 5),
                                      (SPAR_TOP[1], h(40)), (SPAR_TOP[0], h(40))]), 0, 590)
    add(g, "spar_top_balsa_3x5", "balsa", st, both(st), "3x5 mm balsa upper spar. 2 pcs.")
    jn = chord_plane_solid(poly_face([(62.5, 1.5), (67.5, 1.5), (67.5, 13), (62.5, 13)]), 0, 80)
    add(g, "spar_joiner_pine", "pine", jn, both(jn),
        "Pine 'skarvförstärkning' in front of the main spars, through the inner ribs (80 mm each side).")

    # trailing edge stock (40 mm), with flap and aileron cut out of it
    tef = path_face([("L", [(TE_X, 0), (CHORD, 0), (CHORD, h(CHORD))]), ("S", upper(CHORD, TE_X)),
                     ("L", [(TE_X, h(TE_X)), (TE_X, 0)])])
    te_full = chord_plane_solid(tef, RIB_S[0], SEMI)
    # rounded root corner in plan (c, s)
    plan = [(TE_X - 1, RIB_S[0] - 1)]
    for t in np.linspace(0, math.pi / 2, 12):
        plan.append((TE_X + 41 * math.sin(t), 61 - 21 * math.cos(t)))
    plan += [(CHORD + 1, 61), (CHORD + 1, SEMI + 1), (TE_X - 1, SEMI + 1)]
    plan_prism = extrude(poly_face(plan), 40, dir=(0, 0, 1)).moved(Location((0, 0, -5)))
    te_full = te_full & plan_prism
    for s in RIB_S[1:]:
        te_full = te_full - Box(4, 2, 40).moved(Location((TE_X + 2, s, 10)))
    flap_box = Box(CHORD - FLAP["c0"] + 2, FLAP["s1"] - FLAP["s0"], 40).moved(
        Location(((CHORD + FLAP["c0"]) / 2 + 1, (FLAP["s0"] + FLAP["s1"]) / 2, 10)))
    ail_box = Box(CHORD - AIL["c0"] + 2, AIL["s1"] - AIL["s0"], 40).moved(
        Location(((CHORD + AIL["c0"]) / 2 + 1, (AIL["s0"] + AIL["s1"]) / 2, 10)))
    flap = te_full & flap_box
    ail = te_full & ail_box
    te = te_full - flap_box - ail_box
    add(g, "trailing_edge_40", "balsa", te, both(te),
        "40 mm balsa trailing-edge stock with rib notches; flap and aileron are cut from it. Left = mirror.")
    add(g, "flap", "balsa", flap, both(flap),
        "Flap cut from the trailing-edge stock (35 mm chord, 248 mm long), hinged on hardwood "
        "'glasspinne' arms. Left = mirror.")
    add(g, "aileron", "balsa", ail, both(ail),
        "Aileron cut from the trailing-edge stock (31 mm chord, 248 mm long), 3 hinges on 0.5 mm piano wire. "
        "Left = mirror.")

    # tip block
    tip = chord_plane_solid(path_face([("S", upper(LE_X, TE_X)), ("L", [(TE_X, h(TE_X)), (TE_X, 0), (LE_X, 0),
                                                                         (LE_X, h(LE_X))])]), RIB_S[-1] + 1, SEMI)
    add(g, "wing_tip_block", "balsa", tip, both(tip),
        "Triangular/square balsa list at the tip, sanded to the rib shape ('vingspets'). 2 pcs.")

    # LE sheeting (top, 1 mm)
    shf = path_face([("S", upper(LE_X, SPAR_TOP[0])),
                     ("L", [(SPAR_TOP[0], h(SPAR_TOP[0])), (SPAR_TOP[0], h(SPAR_TOP[0]) - 1)]),
                     ("S", upper(SPAR_TOP[0], LE_X, -1.0)),
                     ("L", [(LE_X, h(LE_X) - 1), (LE_X, h(LE_X))])])
    sh = chord_plane_solid(shf, RIB_S[0] + 1, RIB_S[-1] + 1)
    add(g, "le_sheeting_top_1mm", "balsa", sh, both(sh), "1 mm balsa sheeting, LE to upper spar, rib 1 - rib 12.")

    # corner reinforcement
    tri = plate(poly_face([(131, 0), (158, 0), (158, 25)]), 6.0)
    # local x=c, y=s-41, z=height
    world_tri = tri.moved(Location((0, RIB_S[0] + 1, 0)))
    add(g, "corner_gusset_6mm", "balsa", tri, both(world_tri),
        "5-8 mm balsa 'hörnförstärkning' at the root trailing edge (6 mm modelled).")

    # ---- centre section (not dihedralled) ----
    cp = plate(poly_face([(0, -36.5), (160, -36.5), (160, 36.5), (0, 36.5)]), 1.5)
    cp = cp - plate(poly_face([(70, -26), (132, -26), (132, 26), (70, 26)]), 1.5)
    for (x, y) in [(17, 0), (138, -22.5), (138, 22.5)]:
        cp = cp - hole(x, y, 3.2)
    add(g, "centre_plate_1.5mm", "plywood", cp, wing_center_to_world(cp.moved(Location((13, 0, 0)))),
        "1.5 mm plywood centre-section plate; servo opening and three 3 mm wing-screw holes.")
    wsp = plate(poly_face([(0, -31), (68, -31), (68, 31), (0, 31)]), 1.5)
    for y0 in (-23, 3):
        wsp = wsp - plate(poly_face([(14, y0), (54, y0), (54, y0 + 20), (14, y0 + 20)]), 1.5)
    for (x, y) in [(3, -28), (65, -28), (3, 28), (65, 28)]:
        wsp = wsp - hole(x, y, 2.5)
    for y0 in (-23, 3):
        for x in (9, 59):
            for dy in (5, 15):
                wsp = wsp - hole(x, y0 + dy, 1.5)
    add(g, "wing_servo_plate_1.5mm", "plywood", wsp,
        wing_center_to_world(wsp.moved(Location((80, 0, -1.5)))),
        "1.5 mm plywood plate for the flap and aileron servos, screwed under the centre plate.")
    csf = path_face([("S", upper(LE_X, 168.0)), ("L", [(168.0, h(168.0)), (168.0, h(168.0) - 1)]),
                     ("S", upper(168.0, LE_X, -1.0)), ("L", [(LE_X, h(LE_X) - 1), (LE_X, h(LE_X))])])
    cs = chord_plane_solid(csf, -41, 41)
    add(g, "centre_sheeting_top_1mm", "balsa", cs, wing_center_to_world(cs),
        "1 mm balsa planking over the centre section (between/over the inner ribs).")
    tff = path_face([("L", [(150.0, 1.5), (168.0, 1.5), (168.0, h(168.0) - 1)]), ("S", upper(168.0, 150.0, -1.0)),
                     ("L", [(150.0, h(150.0) - 1), (150.0, 1.5)])])
    tf = chord_plane_solid(tff, -39, 39)
    add(g, "centre_te_filler", "balsa", tf, wing_center_to_world(tf),
        "Balsa filler at the centre trailing edge, shaped to the inner rib and rounded ('balsautfyllnad').")


# ======================================================================================
# FIN + RUDDER (issue 3 p.23) - fin drawing coords (x, y down) -> world
# ======================================================================================
def fmap(x, y):
    return (x + 606.0, 259.6 - y)


def fin_plate(pts_fin, t=3.0):
    pts = [fmap(*p) for p in pts_fin]
    loc = plate(poly_face(pts), t)
    world = on_plane(loc, (0, t / 2, 0), (1, 0, 0), (0, -1, 0))
    return loc, world


def build_fin():
    g = "fin"
    xo = lambda y: 108.3 - 0.216 * (y - 17)
    xi = lambda y: xo(y) + 10.3
    xr = lambda y: 181.8 + 0.2 * (y - 15)
    YT, YB = 14.8, 187.1
    members = {
        "fin_leading_edge_3x10": [(xo(YT), YT), (xi(YT), YT), (xi(YB), YB), (xo(YB), YB)],
        "fin_top_3x10": [(xi(YT), YT), (xr(YT), YT), (xr(24.8), 24.8), (xi(24.8), 24.8)],
        "fin_post_3x10": [(152, 24.8), (162.5, 24.8), (162.5, 177.1), (152, 177.1)],
        "fin_bottom_3x10": [(xi(177.1), 177.1), (152, 177.1), (162.5, 177.1), (162.5, YB), (xi(YB), YB)],
        "fin_top_filler_3mm": [(xi(24.8), 24.8), (152, 24.8), (152, 51.5), (xi(51.5), 51.5)],
        "fin_rear_filler_3mm": [(162.5, 24.8), (xr(24.8), 24.8), (xr(62), 62), (162.5, 62)],
    }
    for i, (y0, y1) in enumerate([(51.5, 61.6), (91.5, 101.6), (125.9, 136.0)]):
        members[f"fin_cross_strip_{i + 1}_3x10"] = [(xi(y0), y0), (152, y0), (152, y1), (xi(y1), y1)]
    # dorsal strip
    m = (187.1 - 124.0) / (83.0 + 23.0)
    outer_p = (-23.0, YB); outer_d = (1.0, -m)
    le_p = (xo(YB), YB); le_d = (xo(0) - xo(YB), 0 - YB)
    B = line_intersect(outer_p, outer_d, le_p, le_d)
    off = 10.0 * math.sqrt(1 + m * m)
    inner_p = (-23.0, YB + off)
    Cc = line_intersect(inner_p, outer_d, le_p, le_d)
    Dd = (-23.0 + off / m, YB)
    members["fin_dorsal_3x10"] = [outer_p, tuple(B), tuple(Cc), Dd]
    for nm, pts in members.items():
        loc, world = fin_plate(pts)
        add(g, nm, "balsa", loc, world, "3 mm balsa (3x10 mm strip or 3 mm sheet), fin built flat on the board.")
    loc, world = fin_plate([(163.5, 62), (180.5, 62), (200, 206), (163.5, 206)])
    add(g, "rudder_3mm", "balsa", loc, world,
        "3 mm balsa rudder (5 mm if the fin is planked with 1 mm balsa).")
    dow = Cylinder(2.5, 56)
    dws = [dow.rotate(Axis.X, 90).moved(Location((fmap(x, 49)[0], 0, fmap(x, 49)[1]))) for x in (111, 167)]
    add(g, "stab_dowel_5mm", "hardwood", dow, dws, "5 mm hardwood dowels glued through the fin; the stab snaps onto them.")


# ======================================================================================
# STABILISER + ELEVATOR (issue 4 pp. 22-24)
# ======================================================================================
STAB_X, STAB_Z = fmap(100, 51.5)[0], fmap(100, 51.5)[1] - 0.4  # LE at centre, underside
STAB_HALF = 217.5


def st_le(y):
    return 25.5 * y / 176.5 if y <= 176.5 else 25.5 + 2.0 * (y - 176.5) / 41.0


def st_te(y):
    return 126.0 - 11.0 * y / STAB_HALF


def build_stab():
    g = "stabiliser"
    Y0 = 3.0
    ys = [Y0, 176.5, STAB_HALF]

    def band_le(y0, y1, w0, w1):
        yy = [y for y in ys if y0 < y < y1]
        yy = [y0] + yy + [y1]
        return [(st_le(y) + w0, y) for y in yy] + [(st_le(y) + w1, y) for y in yy[::-1]]

    slots = [11.0, 67.0]

    def cut_slots(sol, z0=0, t=3.0):
        for c in slots:
            sol = sol - Box(5.2, 28.0 - Y0 + 0.01, 20).moved(Location((c, (Y0 + 28.0) / 2, z0)))
        return sol

    mem = {
        "stab_leading_edge_3x10": band_le(Y0, STAB_HALF, 0, 10),
        "stab_trailing_strip_3x10": [(78.5, Y0), (89.2, Y0), (89.2, STAB_HALF), (78.5, STAB_HALF)],
        "stab_tip_filler_3mm": [(st_le(194.5) + 10, 194.5), (78.5, 194.5), (78.5, STAB_HALF),
                                (st_le(STAB_HALF) + 10, STAB_HALF)],
        "stab_centre_filler_3mm": [(st_le(Y0) + 10, Y0), (78.5, Y0), (78.5, 29), (st_le(29) + 10, 29)],
    }
    for i, yc in enumerate((80.0, 139.0)):
        mem[f"stab_rib_{i + 1}_3x10"] = [(st_le(yc - 5) + 10, yc - 5), (78.5, yc - 5), (78.5, yc + 5),
                                          (st_le(yc + 5) + 10, yc + 5)]
    for nm, pts in mem.items():
        loc = cut_slots(plate(poly_face(pts), 3.0))
        world = loc.moved(Location((STAB_X, 0, STAB_Z + 1.0)))
        add(g, nm, "balsa", loc, [world, mirror_y(world)], "3 mm balsa, stab core (drawing shows it unplanked).")
    yy = [Y0, 176.5, STAB_HALF]
    sheet_pts = [(st_le(y), y) for y in yy] + [(89.2, STAB_HALF), (89.2, Y0)]
    sheet = cut_slots(plate(poly_face(sheet_pts), 1.0))
    inst = []
    for z in (0.0, 4.0):
        w = sheet.moved(Location((STAB_X, 0, STAB_Z + z)))
        inst += [w, mirror_y(w)]
    add(g, "stab_sheeting_1mm", "balsa", sheet, inst, "1 mm balsa, top and bottom of each stab half (4 pcs).")
    ep = [(90.3, -STAB_HALF), (st_te(STAB_HALF), -STAB_HALF), (st_te(0), 0), (st_te(STAB_HALF), STAB_HALF),
          (90.3, STAB_HALF)]
    el = plate(poly_face(ep), 5.0)
    add(g, "elevator_5mm", "balsa", el, el.moved(Location((STAB_X, 0, STAB_Z))), "5 mm balsa elevator, one piece.")


# ======================================================================================
def main():
    build_fuselage()
    build_gear()
    build_wing()
    build_fin()
    build_stab()

    os.makedirs(OUT, exist_ok=True)
    rows = []
    asm_groups = {}
    for p in PARTS:
        d = os.path.join(OUT, "parts", p["group"])
        os.makedirs(d, exist_ok=True)
        local = p["local"]
        local.label = p["name"]
        col = MAT_COLORS.get(p["material"])
        if col is not None:
            local.color = col
        fn = os.path.join(d, p["name"] + ".step")
        export_step(local, fn)
        bb = local.bounding_box()
        dims = sorted([bb.size.X, bb.size.Y, bb.size.Z], reverse=True)
        rows.append(dict(group=p["group"], part=p["name"], qty=len(p["instances"]), material=p["material"],
                         size_mm="x".join(f"{v:.1f}" for v in dims),
                         file=os.path.relpath(fn, OUT), note=p["note"]))
        kids = []
        for i, inst in enumerate(p["instances"]):
            inst = inst if not isinstance(inst, Compound) else Compound(list(inst))
            inst.label = f"{p['name']}_{i + 1}"
            if col is not None:
                inst.color = col
            kids.append(inst)
        asm_groups.setdefault(p["group"], []).extend(kids)
    groups = []
    for gname, kids in asm_groups.items():
        c = Compound(children=kids)
        c.label = gname
        groups.append(c)
    asm = Compound(children=groups)
    asm.label = "Eldflugan"
    export_step(asm, os.path.join(OUT, "eldflugan_assembly.step"))
    with open(os.path.join(OUT, "parts_list.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"{len(PARTS)} part types, {sum(r['qty'] for r in rows)} pieces -> {OUT}")
    return asm


if __name__ == "__main__":
    main()
