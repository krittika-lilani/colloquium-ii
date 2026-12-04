"""
make_flower3d.py
----------------
Turns the 3D model of the water hyacinth (Water_Hyacinth.obj, exported from
Blender) into a light "point cloud" the storyboard can draw: thousands of
points scattered over the surfaces of the petals, stamens, bud, leaves and
stem. (The model file itself is 40 MB, far too heavy for a web page; the
points are well under 1 MB.)

  Run:   python3 make_flower3d.py  path/to/Water_Hyacinth.obj
  It writes flower3d.js, which flower3d.html (and later index.html) loads.

WHAT IS IN THE MODEL (found by reading it)
  Two plants. We use the one with the flower ("Water_hyacinth_w_flower").
  Its parts are named by material:
    Hyacinth_flower  = 96 separate tepals (petals) = 16 flowers × 6 tepals
    Hyacinth_pollen  = the stamens and pistils
    Hyacinth_bud     = the bud at the top of the spike
    Water_hyacinth_  = leaves, floats and stem

HOW THE POINTS ARE MADE
  Every surface is made of small four-sided faces. Each face is split into two
  triangles, and points are dropped at random spots on the triangles, more
  points on bigger triangles, so the points are spread evenly over the surface.
  Each point keeps its texture coordinates (u, v), so the colours of the
  model's texture images can be read later.
  Tepals that touch at their base are grouped into one flower.
"""
import json, sys
import numpy as np

OBJ = sys.argv[1] if len(sys.argv) > 1 else "Water_Hyacinth.obj"
rng = np.random.default_rng(7)          # the same "random" points every time

# How many points per part
PER_TEPAL = 170
N_POLLEN, N_BUD, N_PLANT = 3500, 700, 7000

# ---------------------------------------------------------------------------
# 1. Read the model: vertex positions (v), texture coordinates (vt), and the
#    faces of the flowering plant, sorted by material
# ---------------------------------------------------------------------------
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
        corners = [p.split("/") for p in line.split()[1:]]
        faces.setdefault(mat, []).append([[int(c[0]) - 1, int(c[1]) - 1] for c in corners])
V = np.array(V, dtype=np.float64)
VT = np.array(VT, dtype=np.float64)
faces = {m: np.array(f) for m, f in faces.items()}     # shape: (faces, 4 corners, [vertex, uv])
print({m: len(f) for m, f in faces.items()}, "faces")

# ---------------------------------------------------------------------------
# 2. Scatter points over a set of faces
# ---------------------------------------------------------------------------
def scatter(F, n):
    """n random points on the faces F, evenly spread by area. Returns xyz (n×3) and uv (n×2)."""
    tri = np.concatenate([F[:, [0, 1, 2]], F[:, [0, 2, 3]]])          # quads → triangles
    A, B, C = (V[tri[:, k, 0]] for k in range(3))
    area = 0.5 * np.linalg.norm(np.cross(B - A, C - A), axis=1)
    pick = rng.choice(len(tri), size=n, p=area / area.sum())
    r1, r2 = rng.random(n), rng.random(n)
    s = np.sqrt(r1)
    a, b, c = 1 - s, s * (1 - r2), s * r2                              # random barycentric weights
    t = tri[pick]
    xyz = a[:, None] * V[t[:, 0, 0]] + b[:, None] * V[t[:, 1, 0]] + c[:, None] * V[t[:, 2, 0]]
    uv = a[:, None] * VT[t[:, 0, 1]] + b[:, None] * VT[t[:, 1, 1]] + c[:, None] * VT[t[:, 2, 1]]
    return xyz, uv

# ---------------------------------------------------------------------------
# 3. The tepals: split the flower faces into separate tepals (faces that share
#    vertices), then group the tepals into flowers (tepals that touch)
# ---------------------------------------------------------------------------
FF = faces["Hyacinth_flower"]
parent = {}
def root(a):
    while parent.get(a, a) != a:
        a = parent[a]
    return a
for f in FF[:, :, 0]:
    for k in f[1:]:
        ra, rb = root(f[0]), root(k)
        if ra != rb:
            parent[ra] = rb
tepal_of_face = np.array([root(f[0]) for f in FF[:, :, 0]])
tepal_ids = np.unique(tepal_of_face)
tepals = [FF[tepal_of_face == t] for t in tepal_ids]
print(len(tepals), "tepals")

# Group tepals into flowers: two tepals belong together if they come within 5 mm (0.005 units)
pts = [V[np.unique(t[:, :, 0])][::5] for t in tepals]
n = len(tepals)
group = list(range(n))
def g(a):
    while group[a] != a:
        a = group[a]
    return a
for i in range(n):
    for j in range(i + 1, n):
        if np.sqrt(((pts[i][:, None] - pts[j][None]) ** 2).sum(-1)).min() < 0.005:
            group[g(i)] = g(j)
flowers = {}
for i in range(n):
    flowers.setdefault(g(i), []).append(i)
# Some pairs of flowers touch each other: split any group of 12 tepals in two,
# by which side of the group's middle each tepal's centre lies (along the widest direction)
final = []
for members in flowers.values():
    if len(members) <= 6:
        final.append(members)
        continue
    cen = np.array([pts[i].mean(0) for i in members])
    d = cen - cen.mean(0)
    axis = np.linalg.svd(d)[2][0]                    # the direction the centres spread along most
    order = np.argsort(d @ axis)
    for k in range(0, len(members), 6):
        final.append([members[i] for i in order[k:k + 6]])
print(len(final), "flowers:", sorted(len(f) for f in final))

# Flowers sorted from the bottom of the spike to the top
final.sort(key=lambda m: np.mean([pts[i][:, 1].mean() for i in m]))

# ---------------------------------------------------------------------------
# 4. Scatter the points and save
#    Each point: [x, y, z, u, v] rounded to 4 decimals.
#    Tepal points also record which flower (0 = lowest) and which tepal of it.
# ---------------------------------------------------------------------------
def pack(xyz, uv):
    return np.round(np.hstack([xyz, uv]), 4).tolist()

out = {"flowers": []}
for fi, members in enumerate(final):
    fl = {"tepals": []}
    for ti in members:
        xyz, uv = scatter(tepals[ti], PER_TEPAL)
        fl["tepals"].append(pack(xyz, uv))
    # the flower's centre: the average of its tepals' innermost points (where they meet)
    allp = np.vstack([pts[i] for i in members])
    fl["center"] = np.round(allp.mean(0), 4).tolist()
    out["flowers"].append(fl)
for name, key, count in [("Hyacinth_pollen", "pollen", N_POLLEN), ("Hyacinth_bud", "bud", N_BUD), ("Water_hyacinth_", "plant", N_PLANT)]:
    out[key] = pack(*scatter(faces[name], count))

with open("flower3d.js", "w", encoding="utf-8") as f:
    f.write("// Generated by make_flower3d.py from Water_Hyacinth.obj. Do not edit by hand.\n")
    f.write("// Points [x, y, z, u, v] on the surfaces of the 3D water hyacinth (y = up).\n")
    f.write("window.FLOWER3D = " + json.dumps(out, separators=(",", ":")) + ";\n")
print("saved flower3d.js")
