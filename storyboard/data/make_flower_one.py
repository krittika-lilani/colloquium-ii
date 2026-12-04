"""
make_flower_one.py
------------------
Builds the storyboard's flower from ONE flower of the 3D water hyacinth
(Water_Hyacinth.obj) and its texture (Hyacinth flower color.png).

  Run:   python3 make_flower_one.py  path/to/Water_Hyacinth.obj  path/to/"Hyacinth flower color.png"
  It writes flower_one.js, which index.html loads.

THE IDEA (after the Dataism reference)
  Every petal is a bundle of dotted lines ("strands") that leave the centre of
  the flower and run over the petal's real 3D surface to an end point. Each
  strand can hold one piece of data (coloured) or wait for future data (it then
  keeps the colour of the model's texture: lilac, and the violet patch with the
  yellow spot on the top petal). All six petals have the same number of strands.

HOW
  1. In the model, each tepal (petal) is a regular grid of 25 × 33 points, from
     its base to its tip. The grid is rebuilt from the faces (which points are
     joined to which).
  2. The 96 tepals are grouped into 16 flowers (tepals that touch); FLOWER picks one.
  3. The flower is turned to face us: the plane of its tepals becomes the screen,
     the tepal with the eye (found from the texture colours) points up.
  4. For each tepal: STRANDS lines. Line i runs along the grid at a fixed
     position across the petal (spread by the golden ratio, so no rows or gaps)
     from the base to a length that grows with i (more of them reach the tip),
     starting from the flower's centre (the throat). Each point of the line
     reads its colour from the texture.
  5. Everything is scaled to the storyboard's artboard (centre at 300, 330).
  Also saved for each tepal: its outline (for hovering) and its direction and
  length (for the label).
"""
import collections, json, math, sys
import numpy as np
from PIL import Image

OBJ = sys.argv[1] if len(sys.argv) > 1 else "Water_Hyacinth.obj"
TEX = sys.argv[2] if len(sys.argv) > 2 else "Hyacinth flower color.png"
FLOWER = 9            # which flower of the spike (0 = lowest; all 16 have the same shape)
STRANDS = 320         # lines per petal (the data petal holds 320 map cells)
STEPS = 28            # points along each line (plus the centre)
CX, CY, RADIUS = 300, 330, 215   # artboard: centre of the flower, and how far its farthest tip reaches
N_COLORS = 24         # the texture colours are rounded to this many, to keep the file small

# 1. Read the model --------------------------------------------------------------
V, VT, faces = [], [], {}
obj = mat = None
for line in open(OBJ, encoding="utf-8"):
    if line.startswith("v "):
        V.append(line[2:].split())
    elif line.startswith("vt "):
        VT.append(line[3:].split()[:2])
    elif line.startswith("o "):
        obj = line[2:].strip()
    elif line.startswith("usemtl "):
        mat = line[7:].strip()
    elif line.startswith("f ") and "w_flower" in obj:
        faces.setdefault(mat, []).append([[int(c.split("/")[0]) - 1, int(c.split("/")[1]) - 1] for c in line.split()[1:]])
V = np.array(V, dtype=np.float64)
VT = np.array(VT, dtype=np.float64)
faces = {m: np.array(f) for m, f in faces.items()}

def components(F):
    """Splits faces into separate pieces (faces that share points belong together)."""
    touch = collections.defaultdict(set)
    for i, f in enumerate(F[:, :, 0]):
        for v in f:
            touch[v].add(i)
    done, parts = set(), []
    for s in range(len(F)):
        if s in done:
            continue
        seen, stack = {s}, [s]
        while stack:
            i = stack.pop()
            for v in F[i, :, 0]:
                for j in touch[v]:
                    if j not in seen:
                        seen.add(j)
                        stack.append(j)
        done |= seen
        parts.append(F[sorted(seen)])
    return parts

def rebuild_grid(T):
    """A tepal's faces → its grid of points (33 × 25) and their texture coordinates."""
    nb, uv_of = collections.defaultdict(set), {}
    for q in T:
        for k in range(4):
            a, b = q[k][0], q[(k + 1) % 4][0]
            nb[a].add(b); nb[b].add(a)
            uv_of.setdefault(q[k][0], q[k][1])
    valence = collections.Counter(T[:, :, 0].ravel())          # corners belong to 1 face, edges to 2
    corner = [v for v, c in valence.items() if c == 1][0]
    def walk(a, b):                                            # follow an edge of the grid to the next corner
        path = [a, b]
        while valence[path[-1]] != 1:
            path.append([x for x in nb[path[-1]] if x != path[-2] and valence[x] in (1, 2)][0])
        return path
    side1, side2 = [walk(corner, n) for n in nb[corner]]
    G = [side1]
    for j in range(1, len(side2)):
        row = [side2[j]]
        for i in range(1, len(side1)):                         # the point joined to both the one above and the one before
            row.append(((nb[G[j - 1][i]] & nb[row[i - 1]]) - {G[j - 1][i - 1]}).pop())
        G.append(row)
    G = np.array(G)
    return V[G], VT[np.vectorize(uv_of.get)(G)]

tepal_faces = components(faces["Hyacinth_flower"])
grids = [rebuild_grid(T) for T in tepal_faces]
print(len(grids), "tepals, grid", grids[0][0].shape[:2])

# 2. Group the tepals into flowers ------------------------------------------------
P = [g.reshape(-1, 3) for g, _ in grids]
group = list(range(len(P)))
def root(a):
    while group[a] != a:
        a = group[a]
    return a
for i in range(len(P)):
    for j in range(i + 1, len(P)):
        if np.sqrt(((P[i][::4, None] - P[j][None, ::4]) ** 2).sum(-1)).min() < 0.005:
            group[root(i)] = root(j)
flowers = collections.defaultdict(list)
for i in range(len(P)):
    flowers[root(i)].append(i)
final = []
for members in flowers.values():
    if len(members) <= 6:
        final.append(members)
        continue
    cen = np.array([P[i].mean(0) for i in members])            # two touching flowers: split them in two
    d = cen - cen.mean(0)
    order = np.argsort(d @ np.linalg.svd(d)[2][0])
    final += [[members[i] for i in order[k:k + 6]] for k in range(0, len(members), 6)]
final.sort(key=lambda m: np.mean([P[i][:, 1].mean() for i in m]))   # bottom of the spike → top
mine = final[FLOWER]

# 3. Turn the flower to face us ---------------------------------------------------
tex = np.array(Image.open(TEX).convert("RGB"))
def colour(uv):
    h, w = tex.shape[:2]
    x = np.clip((uv[..., 0] % 1) * (w - 1), 0, w - 1).astype(int)
    y = np.clip((1 - uv[..., 1] % 1) * (h - 1), 0, h - 1).astype(int)   # v counts from the bottom
    return tex[y, x].astype(int)
def eye_like(c):
    r, g, b = c[..., 0], c[..., 1], c[..., 2]
    return ((b > r + 15) & (b > 120)) | ((r > 180) & (g > 90) & (b < 110))

centre = np.vstack([P[i] for i in mine]).mean(0)
tepals = []
for i in mine:
    g, uv = grids[i]
    if np.linalg.norm(g[-1].mean(0) - centre) < np.linalg.norm(g[0].mean(0) - centre):
        g, uv = g[::-1], uv[::-1]                                 # row 0 = the base of the tepal
    tepals.append((g, uv))
throat = np.mean([g[0].mean(0) for g, _ in tepals], axis=0)
eye = int(np.argmax([eye_like(colour(uv)).sum() for _, uv in tepals]))
allp = np.vstack([g.reshape(-1, 3) for g, _ in tepals])
normal = np.linalg.svd(allp - allp.mean(0))[2][2]               # the direction the flower faces
stamen_pts = V[np.unique(faces["Hyacinth_pollen"][:, :, 0])]
own_stamens = stamen_pts[np.linalg.norm(stamen_pts - centre, axis=1) < 0.12]
if (own_stamens.mean(0) - throat) @ normal < 0:                 # the stamens stick out toward the front
    normal = -normal
up = tepals[eye][0].mean((0, 1)) - throat
up -= (up @ normal) * normal
up /= np.linalg.norm(up)
right = np.cross(up, normal)
def flat(p):                                                    # 3D → (right, up), seen from the front
    d = p - throat
    return np.stack([d @ right, d @ up], -1)
scale = RADIUS / max(np.linalg.norm(flat(g.reshape(-1, 3)), axis=1).max() for g, _ in tepals)
def board(p):                                                   # → artboard (y downward, like the canvas)
    f = flat(p)
    return np.stack([CX + f[..., 0] * scale, CY - f[..., 1] * scale], -1)

# 4. The strands -------------------------------------------------------------------
def on_grid(g, s, t):
    """A point on the grid g at s (0–1 across) and t (0–1 from base to tip), between its points."""
    rows, cols = g.shape[0] - 1, g.shape[1] - 1
    T, S = t * rows, s * cols
    i = np.clip(np.floor(T).astype(int), 0, rows - 1); j = np.clip(np.floor(S).astype(int), 0, cols - 1)
    a, b = (T - i)[..., None], (S - j)[..., None]
    return (1 - a) * (1 - b) * g[i, j] + (1 - a) * b * g[i, j + 1] + a * (1 - b) * g[i + 1, j] + a * b * g[i + 1, j + 1]

lines = []                                                      # per tepal: list of (points, colours, length)
for g, uv in tepals:
    out = []
    for i in range(STRANDS):
        f = (i + 0.5) / STRANDS
        nudge = (math.sin((i + 1) * 12.9898) * 43758.5453) % 1   # a fixed "random" number
        t_end = min(0.99, 0.3 + 0.69 * f ** 0.7 + nudge * 0.03)  # how far along the petal it reaches
        s = ((i * 0.6180339887) % 1) * 0.96 + 0.02               # where across the petal (golden ratio)
        ts = np.linspace(0, t_end, STEPS)
        ss = np.full_like(ts, s)
        xy = np.vstack([[CX, CY], board(on_grid(g, ss, ts))])   # starts at the centre of the flower
        col = colour(on_grid(uv, ss, ts))
        col = np.vstack([col[:1], col])
        out.append((xy, col, t_end))
    lines.append(out)

# Round the colours to N_COLORS (simple k-means), so each point stores one small number
allc = np.vstack([c for out in lines for _, c, _ in out]).astype(float)
rng = np.random.default_rng(3)
pal = allc[rng.choice(len(allc), N_COLORS, replace=False)]
for _ in range(15):
    lab = np.argmin(((allc[:, None] - pal[None]) ** 2).sum(-1), 1)
    pal = np.array([allc[lab == k].mean(0) if (lab == k).any() else pal[k] for k in range(N_COLORS)])
def nearest(c):
    return np.argmin(((c[:, None].astype(float) - pal[None]) ** 2).sum(-1), 1)

# 5. Measure each tepal and save ----------------------------------------------------
def hull(pts):
    """The outline around a set of points (convex hull)."""
    pts = sorted(set(map(tuple, np.round(pts, 1))))
    def half(seq):
        h = []
        for p in seq:
            while len(h) >= 2 and (h[-1][0] - h[-2][0]) * (p[1] - h[-2][1]) - (h[-1][1] - h[-2][1]) * (p[0] - h[-2][0]) <= 0:
                h.pop()
            h.append(p)
        return h
    lo, hi = half(pts), half(pts[::-1])
    return lo[:-1] + hi[:-1]

out = {"eye": eye, "palette": np.round(pal).astype(int).tolist(), "tepals": [], "stamens": []}
for k, (g, _) in enumerate(tepals):
    tip = board(g[-1].mean(0))
    dx, dy = tip[0] - CX, tip[1] - CY
    out["tepals"].append({
        "a": round(math.degrees(math.atan2(dx, -dy)) % 360, 1),       # direction, clockwise from straight up
        "L": round(math.hypot(dx, dy), 1),
        "hull": [list(p) for p in hull(board(g.reshape(-1, 3)))],
        # each strand: its length along the petal (0–1), its points [x, y, x, y, ...] and a colour number per point
        "strands": [{"u": round(float(t_end), 3),
                     "p": np.round(xy, 1).ravel().tolist(),
                     "c": nearest(col).tolist()} for xy, col, t_end in lines[k]],
    })
for x, y in board(own_stamens[::max(1, len(own_stamens) // 700)]):
    out["stamens"].append([round(float(x), 1), round(float(y), 1)])

with open("flower_one.js", "w", encoding="utf-8") as f:
    f.write("// Generated by make_flower_one.py from Water_Hyacinth.obj and its texture. Do not edit by hand.\n")
    f.write(f"// Flower {FLOWER} of the spike, facing us; every petal = {STRANDS} strands from the centre.\n")
    f.write("window.FLOWER_ONE = " + json.dumps(out, separators=(",", ":")) + ";\n")
print("eye tepal:", eye, "| tepals (direction, length):", [(t["a"], t["L"]) for t in out["tepals"]])
print("saved flower_one.js")
