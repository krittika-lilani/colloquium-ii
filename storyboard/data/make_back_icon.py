"""
make_back_icon.py — the little pixel water hyacinth on the "back to the flower" button.

It reads the 3D plant (flower3d.js, the same points the flower page draws), looks at it
from the front (the same angle the flower page opens on, with all 4 leaves showing),
and draws it as a small grid of squares, like the flower page does. It saves an SVG
(a picture made of shapes, so it stays sharp at any size): ../images/back_plant.svg

Run it again after changing the plant:   python3 make_back_icon.py
"""
import json, math

COLS, ROWS = 22, 30          # the grid: how many squares across and down
YAW, PITCH = 0.0, 0.12       # the viewing angle (the same as the flower page's opening view)
# the plant's colours (the same as on the flower page)
COLOURS = {"tepal": (201, 178, 238), "pollen": (236, 226, 250), "bud": (190, 214, 160), "plant": (120, 180, 95)}

# 1. Read the points: flower3d.js is "window.FLOWER3D = {...};", so take the part in braces
text = open("flower3d.js", encoding="utf-8").read()
data = json.loads(text[text.index("{"): text.rindex("}") + 1])
points = []                                     # (x, y, z, kind)
for f in data["flowers"]:
    for tepal in f["tepals"]:
        points += [(p[0], p[1], p[2], "tepal") for p in tepal]
for kind in ("pollen", "bud", "plant"):
    points += [(p[0], p[1], p[2], kind) for p in data[kind]]

# 2. Turn them to the viewing angle and flatten them onto the screen (x right, y up)
cy, sy, cp, sp = math.cos(YAW), math.sin(YAW), math.cos(PITCH), math.sin(PITCH)
flat = []
for x, y, z, kind in points:
    x1 = x * cy + z * sy
    z1 = -x * sy + z * cy
    y2 = y * cp - z1 * sp
    flat.append((x1, y2, kind))

# 3. Fit the plant into the grid (same scale across and down, so it is not stretched)
xs = [p[0] for p in flat]; ys = [p[1] for p in flat]
span = max((max(xs) - min(xs)) / COLS, (max(ys) - min(ys)) / ROWS)
x0 = (min(xs) + max(xs)) / 2 - span * COLS / 2
y1 = (min(ys) + max(ys)) / 2 + span * ROWS / 2

# 4. Count the points in each square, and mix their colours
count = [[0.0] * COLS for _ in range(ROWS)]
rgb = [[[0.0, 0.0, 0.0] for _ in range(COLS)] for _ in range(ROWS)]
for x, y, kind in flat:
    c, r = int((x - x0) / span), int((y1 - y) / span)
    if 0 <= c < COLS and 0 <= r < ROWS:
        w = 0.6 if kind == "plant" else 1.0       # the leaves count a little less (as on the flower page)
        count[r][c] += w
        for i in range(3):
            rgb[r][c][i] += COLOURS[kind][i] * w

# 5. Draw: a full square where there are many points, smaller where there are few
filled = [n for row in count for n in row if n > 0]
avg = sum(filled) / len(filled)
rects = []
for r in range(ROWS):
    for c in range(COLS):
        n = count[r][c]
        if n == 0:
            continue
        colour = "#%02x%02x%02x" % tuple(int(v / n) for v in rgb[r][c])
        dens = n / avg
        size = 0.9 if dens > 1.1 else 0.7 if dens > 0.5 else 0.45 if dens > 0.2 else 0.3
        pad = (1 - size) / 2
        rects.append(f'<rect x="{c + pad:.2f}" y="{r + pad:.2f}" width="{size}" height="{size}" fill="{colour}"/>')

svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {COLS} {ROWS}" width="{COLS}" height="{ROWS}">\n'
       f'<!-- made by data/make_back_icon.py from flower3d.js -->\n' + "\n".join(rects) + "\n</svg>\n")
open("../images/back_plant.svg", "w", encoding="utf-8").write(svg)
print("saved ../images/back_plant.svg with", len(rects), "squares")
