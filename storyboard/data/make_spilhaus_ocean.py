"""
make_spilhaus_ocean.py
----------------------
The base map for the Spilhaus view: the World Ocean as one smooth shape, saved as
a picture (spilhaus_ocean.png). White = ocean, transparent = land or outside the
map. history.html colours it; the land is simply the page background, as in
Spilhaus's own map, where the ocean is the figure and the land is the ground.

  Run:  python3 make_spilhaus_ocean.py  [path to world_map.gpkg]

How: for every pixel, go back from the map to the globe (spilhaus_proj.inverse)
and test that place against the country shapes of the QGIS world map (the same
shapes as make_world_land.py). Computed at twice the size, then averaged 2 x 2,
so the coastlines come out smooth instead of stepped.
"""
import sys
import numpy as np
from matplotlib.path import Path
from PIL import Image
import spilhaus_proj as SP

# the country shapes: reuse the reading code of make_world_land.py (its first part)
src = open("make_world_land.py").read().split("# ---- 2.")[0]
ns = {"__name__": "reader"}
exec(src, ns)                       # reads GPKG = sys.argv[1] if given; fills ns["polygons"]
polygons = ns["polygons"]

OUT = 1000                          # pixels across in the saved picture
S = 2 * OUT                         # computed at twice the size
HALF = 1.1
g = (np.arange(S) + 0.5) / S * 2 * HALF - HALF
X, Y = np.meshgrid(g * SP.EXTREME, -g * SP.EXTREME)          # row 0 = top
keep = SP.in_map(X, Y)
qx, qy = SP.to_square(X[keep], Y[keep])
lon, lat, ok = SP.inverse(qx, qy)
pts = np.column_stack([lon, lat])

land = np.zeros(len(pts), bool)
for rings in polygons:
    r0 = rings[0]
    box = (pts[:, 0] >= r0[:, 0].min()) & (pts[:, 0] <= r0[:, 0].max()) & \
          (pts[:, 1] >= r0[:, 1].min()) & (pts[:, 1] <= r0[:, 1].max())
    if not box.any(): continue
    idx = np.where(box)[0]
    inside = Path(r0).contains_points(pts[idx])
    for hole in rings[1:]:
        inside &= ~Path(hole).contains_points(pts[idx])
    land[idx[inside]] = True

ocean = np.zeros((S, S), float)
ocean[keep] = (~land).astype(float)
ocean = ocean.reshape(OUT, 2, OUT, 2).mean(axis=(1, 3))     # 2 x 2 average: smooth edges

rgba = np.zeros((OUT, OUT, 4), np.uint8)
rgba[..., :3] = 255
rgba[..., 3] = np.round(ocean * 255).astype(np.uint8)
Image.fromarray(rgba, "RGBA").save("spilhaus_ocean.png", optimize=True)
print("saved spilhaus_ocean.png", OUT, "x", OUT, "· ocean share", round(float(ocean.mean()), 3))
