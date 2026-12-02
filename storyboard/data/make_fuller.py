"""
make_fuller.py
--------------
Builds the base map for history.html in Fuller's real Dymaxion layout.
Run it from this folder with:   python3 make_fuller.py

WHERE THE MATH COMES FROM
    Robert W. Gray, graypr.c (the file in the storyboard folder), which holds
    Fuller's exact transformation equations (Gray 1995, Cartographica 32(3)).
    Gray's copyright note: not to be used in any for-profit project without
    his written permission. This is a student, non-profit project.
    This script is a line-by-line Python translation of his C functions.

WHAT GRAY'S CODE DOES (for one point on Earth)
    1. longitude/latitude -> a point on a sphere (x, y, z)
    2. find which of the 20 icosahedron triangles it falls in
       (= the triangle whose centre is nearest)
    3. also find which sixth of that triangle it is in (the "LCD" triangle);
       Fuller cut two triangles (9 and 16) in half, so this decides which half
    4. turn the point so its triangle sits in a standard "template" position
    5. Fuller's own formula flattens it (NOT the simpler gnomonic one)
    6. rotate and slide the flat triangle to its place on Fuller's map
       (that table of angles and offsets IS Fuller's layout)

WHAT IT SAVES
    fuller_land.js     - which squares of the map grid are land
    fuller_outline.js  - the triangle outlines, for drawing
"""
import re, json
import numpy as np

# =========================================================================
# 0. LAND: reuse the 0.5 degree land grid made earlier (from the QGIS map)
# =========================================================================
rows = re.findall(r'"([01]+)"', open("world_land_halfdeg.js").read())
LAND = np.array([[c == "1" for c in r] for r in rows])          # 360 x 720

# =========================================================================
# 1. GRAY'S CONSTANTS (copied from init_stuff in graypr.c)
# =========================================================================
V = np.array([   # the 12 icosahedron corners, x y z  (Gray numbers them 1..12)
    [0.420152426708710003, 0.078145249402782959, 0.904082550615019298],
    [0.995009439436241649, -0.091347795276427931, 0.040147175877166645],
    [0.518836730327364437, 0.835420380378235850, 0.181331837557262454],
    [-0.414682225320335218, 0.655962405434800777, 0.630675807891475371],
    [-0.515455959944041808, -0.381716898287133011, 0.767200992517747538],
    [0.355781402532944713, -0.843580002466178147, 0.402234226602925571],
    [0.414682225320335218, -0.655962405434800777, -0.630675807891475371],
    [0.515455959944041808, 0.381716898287133011, -0.767200992517747538],
    [-0.355781402532944713, 0.843580002466178147, -0.402234226602925571],
    [-0.995009439436241649, 0.091347795276427931, -0.040147175877166645],
    [-0.518836730327364437, -0.835420380378235850, -0.181331837557262454],
    [-0.420152426708710003, -0.078145249402782959, -0.904082550615019298]])
V = np.vstack([np.zeros(3), V])          # pad so we can use Gray's 1..12 numbers

# The 3 corners of each of the 20 triangles, in Gray's order (from s_tri_info)
TRI = {1: (1, 3, 2), 2: (1, 4, 3), 3: (1, 5, 4), 4: (1, 6, 5), 5: (1, 2, 6),
       6: (2, 3, 8), 7: (3, 9, 8), 8: (3, 4, 9), 9: (4, 10, 9), 10: (4, 5, 10),
       11: (5, 11, 10), 12: (5, 6, 11), 13: (6, 7, 11), 14: (2, 7, 6), 15: (2, 8, 7),
       16: (8, 9, 12), 17: (9, 10, 12), 18: (10, 11, 12), 19: (11, 7, 12), 20: (8, 12, 7)}
CENTER = {t: (lambda c: c / np.linalg.norm(c))(V[list(TRI[t])].mean(0)) for t in TRI}
# the corner used to line each triangle up (from dymax_point)
V1 = {1: 1, 2: 1, 3: 1, 4: 1, 5: 1, 6: 2, 7: 3, 8: 3, 9: 4, 10: 4, 11: 5, 12: 5,
      13: 6, 14: 2, 15: 2, 16: 8, 17: 9, 18: 10, 19: 11, 20: 8}

garc = 2.0 * np.arcsin(np.sqrt(5 - np.sqrt(5)) / np.sqrt(10))
gt = garc / 2.0
gdve = np.sqrt(3 + np.sqrt(5)) / np.sqrt(5 + np.sqrt(5))
gel = np.sqrt(8) / np.sqrt(5 + np.sqrt(5))
S3 = np.sqrt(3.0)

# Fuller's layout: for each triangle, (rotation in degrees, x offset, y offset).
# Triangles 9 and 16 are split; their two halves have two entries.
PLACE = {1: (240, 2.0, 7 / (2 * S3)), 2: (300, 2.0, 5 / (2 * S3)), 3: (0, 2.5, 2 / S3),
         4: (60, 3.0, 5 / (2 * S3)), 5: (180, 2.5, 4 * S3 / 3), 6: (300, 1.5, 4 * S3 / 3),
         7: (300, 1.0, 5 / (2 * S3)), 8: (0, 1.5, 2 / S3),
         "9a": (300, 1.5, 1 / S3), "9b": (0, 2.0, 1 / (2 * S3)),      # 9a: lcd > 2
         10: (60, 2.5, 1 / S3), 11: (60, 3.5, 1 / S3), 12: (120, 3.5, 2 / S3),
         13: (60, 4.0, 5 / (2 * S3)), 14: (0, 4.0, 7 / (2 * S3)), 15: (0, 5.0, 7 / (2 * S3)),
         "16a": (60, 0.5, 1 / S3), "16b": (0, 5.5, 2 / S3),          # 16a: lcd < 4
         17: (0, 1.0, 1 / (2 * S3)), 18: (120, 4.0, 1 / (2 * S3)),
         19: (120, 4.5, 2 / S3), 20: (300, 5.0, 5 / (2 * S3))}

# =========================================================================
# 2. GRAY'S FUNCTIONS, translated (they work on many points at once)
# =========================================================================
def lonlat_to_xyz(lon, lat):
    # conv_ll_t_sc + s_to_c: theta = angle from the north pole, phi = longitude
    theta, phi = np.radians(90.0 - lat), np.radians(np.where(lon < 0, lon + 360, lon))
    return np.stack([np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta)], -1)

def c_to_s(p):
    # returns (longitude-angle, angle-from-north-pole), both in radians
    return np.arctan2(p[..., 1], p[..., 0]) % (2 * np.pi), np.arccos(np.clip(p[..., 2], -1, 1))

def r2(axis, a, p):
    # rotate points around the z axis (3) or y axis (2), exactly as Gray's r2
    x, y, z = p[..., 0], p[..., 1], p[..., 2]
    a = np.asarray(a)
    if axis == 3:
        return np.stack([x * np.cos(a) + y * np.sin(a), y * np.cos(a) - x * np.sin(a), z], -1)
    return np.stack([x * np.cos(a) - z * np.sin(a), y, x * np.sin(a) + z * np.cos(a)], -1)

def which_triangle(p):
    # s_tri_info: nearest triangle centre, then the LCD (sixth) inside it
    C = np.array([CENTER[t] for t in range(1, 21)])
    tri = np.argmin(((p[:, None, :] - C[None]) ** 2).sum(-1), 1) + 1
    corners = np.array([TRI[t] for t in tri])
    d = [np.linalg.norm(p - V[corners[:, i]], axis=1) for i in range(3)]
    d1, d2, d3 = d
    lcd = np.zeros(len(p), int)
    lcd[(d1 <= d2) & (d2 <= d3)] = 1
    lcd[(d1 <= d3) & (d3 <= d2)] = 6
    lcd[(d2 <= d1) & (d1 <= d3)] = 2
    lcd[(d2 <= d3) & (d3 <= d1)] = 3
    lcd[(d3 <= d1) & (d1 <= d2)] = 5
    lcd[(d3 <= d2) & (d2 <= d1)] = 4
    return tri, lcd

def fuller(lon, lat):
    """lon/lat (degrees) -> (x, y) on Fuller's map. Also returns the piece name."""
    p = lonlat_to_xyz(np.asarray(lon, float), np.asarray(lat, float))
    tri, lcd = which_triangle(p)
    X, Y, piece = np.zeros(len(p)), np.zeros(len(p)), np.empty(len(p), object)
    for t in range(1, 21):
        m = tri == t
        if not m.any(): continue
        h0 = p[m]
        h1 = np.repeat(V[V1[t]][None], m.sum(), 0)
        hlng, hlat = c_to_s(CENTER[t])                  # turn the triangle to the template
        h0, h1 = r2(3, hlng, h0), r2(3, hlng, h1)
        h0, h1 = r2(2, hlat, h0), r2(2, hlat, h1)
        a, _ = c_to_s(h1)
        h0 = r2(3, a - np.radians(90.0), h0)
        # ---- Fuller's exact flattening (Gray's "exact transformation equations")
        gz = np.sqrt(np.clip(1 - h0[:, 0] ** 2 - h0[:, 1] ** 2, 0, None))
        gs = np.sqrt(5 + 2 * np.sqrt(5)) / (gz * np.sqrt(15))
        gxp, gyp = h0[:, 0] * gs, h0[:, 1] * gs
        ga1p = 2.0 * gyp / S3 + gel / 3.0
        ga2p = gxp - gyp / S3 + gel / 3.0
        ga3p = gel / 3.0 - gxp - gyp / S3
        ga1 = gt + np.arctan((ga1p - 0.5 * gel) / gdve)
        ga2 = gt + np.arctan((ga2p - 0.5 * gel) / gdve)
        ga3 = gt + np.arctan((ga3p - 0.5 * gel) / gdve)
        x = 0.5 * (ga2 - ga3) / garc
        y = (1.0 / (2.0 * S3)) * (2 * ga1 - ga2 - ga3) / garc
        # ---- place it on Fuller's map
        keys = np.full(m.sum(), t, object)
        if t == 9:  keys = np.where(lcd[m] > 2, "9a", "9b")
        if t == 16: keys = np.where(lcd[m] < 4, "16a", "16b")
        for k in set(keys):
            km = keys == k
            ang, ox, oy = PLACE[k]
            c, s = np.cos(np.radians(ang)), np.sin(np.radians(ang))
            idx = np.where(m)[0][km]
            X[idx] = x[km] * c - y[km] * s + ox
            Y[idx] = x[km] * s + y[km] * c + oy
            piece[idx] = str(k)
    return X, Y, piece

# =========================================================================
# 3. LAND SQUARES (+ which ones are in the NATIVE RANGE)
# =========================================================================
# Native range, as listed by Kew, Plants of the World Online (Pontederia crassipes):
#   Argentina, Bolivia, Brazil, Chile Central, Colombia, French Guiana, Guyana,
#   Paraguay, Peru, Suriname, Uruguay, Venezuela.
# "Chile Central" is a botanical region (WGSRPD), not all of Chile: the seven
# regions Coquimbo -> Araucania. Approximated here as Chile between 29 and 39.6 S.
# French Guiana is stored as part of France, so only France's South American part is used.
import sqlite3, struct
from matplotlib.path import Path
GPKG = "/Applications/QGIS-final-4_0_3.app/Contents/Resources/qgis/resources/data/world_map.gpkg"
import sys
if len(sys.argv) > 1: GPKG = sys.argv[1]

def read_wkb(buf, pos):
    order = '<' if buf[pos] == 1 else '>'
    gtype = struct.unpack_from(order + 'I', buf, pos + 1)[0] % 1000
    pos += 5
    if gtype == 3:
        nrings = struct.unpack_from(order + 'I', buf, pos)[0]; pos += 4
        rings = []
        for _ in range(nrings):
            n = struct.unpack_from(order + 'I', buf, pos)[0]; pos += 4
            rings.append(np.frombuffer(buf, dtype=order + 'f8', count=n * 2, offset=pos).reshape(n, 2))
            pos += n * 16
        return [rings], pos
    if gtype == 6:
        n = struct.unpack_from(order + 'I', buf, pos)[0]; pos += 4
        polys = []
        for _ in range(n):
            p, pos = read_wkb(buf, pos); polys += p
        return polys, pos
    return [], pos

NATIVE = ["ARG", "BOL", "BRA", "CHL", "COL", "FRA", "GUY", "PRY", "PER", "SUR", "URY", "VEN"]
con = sqlite3.connect(f"file:{GPKG}?mode=ro", uri=True)
native_polys = []
for iso, blob in con.execute("select ISO_A3, geom from countries where ISO_A3 in (%s)" % ",".join("?" * len(NATIVE)), NATIVE):
    env = {0: 0, 1: 32, 2: 48, 3: 48, 4: 64}[(blob[3] >> 1) & 7]
    for rings in read_wkb(blob, 8 + env)[0]:
        if iso == "FRA" and rings[0][:, 0].mean() > -40: continue   # keep only French Guiana
        native_polys.append((iso, rings))

CELLS_PER_EDGE = 64                      # one triangle edge = 64 squares
step = 0.25                              # sample every 0.25 degrees
lons = np.arange(-180 + step / 2, 180, step)
lats = np.arange(90 - step / 2, -90, -step)
LON, LAT = np.meshgrid(lons, lats)
r = ((90 - LAT) / 0.5).astype(int); c = ((LON + 180) / 0.5).astype(int)
on_land = LAND[r, c]
plon, plat = LON[on_land], LAT[on_land]
native = np.zeros(len(plon), bool)
pts = np.column_stack([plon, plat])
for iso, rings in native_polys:
    inside = Path(rings[0]).contains_points(pts)
    for hole in rings[1:]: inside &= ~Path(hole).contains_points(pts)
    if iso == "CHL": inside &= (plat <= -29.0) & (plat >= -39.6)
    native |= inside

X, Y, _ = fuller(plon, plat)
W, H = 5.5, 3 * S3 / 2                   # Fuller's map: 5.5 edges wide, 3 triangle-heights tall
Y = H - Y                                # screens count y downward, Gray counts upward
cellmap = {}
for x, y, n in zip(X, Y, native):
    k = (int(x * CELLS_PER_EDGE), int(y * CELLS_PER_EDGE))
    cellmap[k] = cellmap.get(k, False) or bool(n)    # native if any of its points is native
cells = [[k[0], k[1], int(v)] for k, v in sorted(cellmap.items())]
print("land squares:", len(cells), " native squares:", sum(c[2] for c in cells))

# =========================================================================
# 4. PIECE OUTLINES: the 22 flat pieces (20 triangles; 9 and 16 split in two)
# =========================================================================
# Project a dense net of points over the whole globe, group them by piece,
# and wrap each group in its tightest outline (a "convex hull").
def hull(pts):
    pts = sorted(set(map(tuple, pts)))
    cross = lambda o, a, b: (a[0]-o[0])*(b[1]-o[1]) - (a[1]-o[1])*(b[0]-o[0])
    lower, upper = [], []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0: lower.pop()
        lower.append(p)
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0: upper.pop()
        upper.append(p)
    return lower[:-1] + upper[:-1]

glon, glat = np.meshgrid(np.arange(-180, 180, 0.2), np.arange(-89.9, 90, 0.2))
gx, gy, gp = fuller(glon.ravel(), glat.ravel())
gy = H - gy
lines = []
for p in sorted(set(gp)):
    m = gp == p
    h = hull(np.round(np.column_stack([gx[m], gy[m]]), 3))
    # snap to Fuller's exact grid of corners (multiples of 1/2 across, sqrt3/6 down)
    snap = lambda x, y: [round(round(x * 2) / 2, 4) if abs(x * 2 - round(x * 2)) < 0.02 else round(x, 4),
                         round(round(y / (S3 / 6)) * (S3 / 6), 4) if abs(y / (S3 / 6) - round(y / (S3 / 6))) < 0.04 else round(y, 4)]
    ring = [snap(x, y) for x, y in h]
    lines.append(ring + [ring[0]])
print("pieces outlined:", len(lines))

with open("fuller_land.js", "w") as f:
    f.write("// Generated by make_fuller.py (Fuller's Dymaxion layout, Gray's exact equations).\n")
    f.write(f"// Map is {W} x {H:.5f} triangle edges. Each entry = [column, row, native] of a land square\n")
    f.write("// (native = 1 if it lies in the native range listed by Kew, Plants of the World Online);\n")
    f.write(f"// one square = 1/{CELLS_PER_EDGE} of a triangle edge.\n")
    f.write("window.FULLER_LAND = " + json.dumps({"cellsPerEdge": CELLS_PER_EDGE, "width": W,
            "height": round(H, 5), "cells": cells}, separators=(",", ":")) + ";\n")
with open("fuller_outline.js", "w") as f:
    f.write("// Generated by make_fuller.py. Polylines of the triangle edges, in map units.\n")
    f.write("window.FULLER_OUTLINE = " + json.dumps(lines, separators=(",", ":")) + ";\n")
print("saved fuller_land.js and fuller_outline.js")
