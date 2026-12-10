"""
make_history_routes.py
----------------------
Turns the routes in historical_records.csv into arcs for history.html:
the back of the Dymaxion sheet, the folded globe, and (later) Spilhaus.

  Run (after make_history_records.py):   python3 make_history_routes.py
  It writes history_routes.js  →  window.HISTORY_ROUTES

TWO KINDS OF ROUTES (one line per place, so the map stays readable)
  PRIMARY    ONE arc per arrival region (the region squares of history.html), from
             one approximate point in Amazonia, the centre of origin given by the
             sources in our notes (Coetzee et al. 2009; FAO). It ends on the region's
             square. All the records of that region travel with the arc (for hover).
             Dashed only if EVERY record of the region is a claim / legend.
  SECONDARY  only where a source names where the plant was carried FROM, other than
             the native range (columns "secondary route (as stated)" and its from / to
             lat lon in the sheet). Each different route once; rows that state the
             same route are merged (for hover). Where the source names a place only
             vaguely ("Southeast Asia", "the surrounding parishes"), the sheet marks the
             points as approximate ("secondary points approximate?") and the arc is dashed.

HOW AN ARC IS DRAWN
  The shortest path over the globe between two places (a "great circle") is cut
  into 120 small steps. Each step is placed on Fuller's map with his exact
  equations (make_fuller.py).
  Where the path crosses a CUT in Fuller's map (the edge of the sheet), the line
  does NOT stop: it keeps going a little past the edge, off the paper, still drawn
  in the frame of the piece it was on (an "overhang", ext). The other side of the
  cut gets the same overhang backwards. When the sheet folds into a globe, the two
  overhangs meet, and the globe "laps them up".

THE DISTANCE ("how far it travelled")
  Counted ONE TRIP PER PLACE: the great-circle distance from Amazonia to each
  arrival region, plus each different secondary route once. Great-circle = the
  shortest path over the Earth, so the real journeys (by ship, by river) were
  longer: it is a minimum.
"""
import csv, json, math, re
import numpy as np

ns = {}
exec(open("make_fuller.py").read().split("# 3. LAND SQUARES")[0], ns)
fuller, S3 = ns["fuller"], ns["S3"]
H = 3 * S3 / 2                                   # height of Fuller's map (screen y counts down)
EARTH_KM = 6371.0
# The start of every primary route: the mouth of the Amazon (approx.). The native range
# is Amazonia (Coetzee et al. 2009; FAO); routes start where a ship could have left it.
ORIGIN = {"name": "Amazon river mouth (approx.)", "lon": -50.0, "lat": 0.0}

# ---------------------------------------------------------------------------
def great_circle(lon1, lat1, lon2, lat2, n=120):
    """n+1 points (lon, lat) along the shortest path over the globe."""
    def xyz(lon, lat):
        lo, la = math.radians(lon), math.radians(lat)
        return np.array([math.cos(la) * math.cos(lo), math.cos(la) * math.sin(lo), math.sin(la)])
    a, b = xyz(lon1, lat1), xyz(lon2, lat2)
    w = math.acos(max(-1, min(1, float(a @ b))))
    pts = []
    for k in np.linspace(0, 1, n + 1):
        p = a if w < 1e-9 else (math.sin((1 - k) * w) * a + math.sin(k * w) * b) / math.sin(w)
        pts.append((math.degrees(math.atan2(p[1], p[0])), math.degrees(math.asin(max(-1, min(1, p[2]))))))
    return pts, w * EARTH_KM

def on_fuller(lonlat):
    """Places the points on Fuller's map; breaks the line where it crosses a cut."""
    lon = np.array([p[0] for p in lonlat]); lat = np.array([p[1] for p in lonlat])
    X, Y, _ = fuller(lon, lat)
    Y = H - Y
    segs, cur = [], [[round(float(X[0]), 4), round(float(Y[0]), 4)]]
    for i in range(1, len(X)):
        if math.hypot(X[i] - X[i - 1], Y[i] - Y[i - 1]) > 0.15:   # a jump = a cut in the map
            if len(cur) > 1: segs.append(cur)
            cur = []
        cur.append([round(float(X[i]), 4), round(float(Y[i]), 4)])
    if len(cur) > 1: segs.append(cur)
    return segs

# ---------------------------------------------------------------------------
# PROJECTING ON ONE CHOSEN PIECE ("forced piece")
# fuller() picks the piece a point belongs to. For the overhangs we need the
# opposite: keep using the piece the line was on, even after the point has left it.
# These are the same equations as fuller(), with the piece given instead of found.
V, V1, CENTER, PLACE = ns["V"], ns["V1"], ns["CENTER"], ns["PLACE"]
r2, c_to_s, lonlat_to_xyz = ns["r2"], ns["c_to_s"], ns["lonlat_to_xyz"]
garc, gt, gdve, gel = ns["garc"], ns["gt"], ns["gdve"], ns["gel"]

def on_piece(lon, lat, key):
    """(x, y) on the map of ONE point, as if it lay on piece `key` ("7", "9a"...).
    Also returns z: how far 'in front of' that piece the point is (1 = its centre,
    0 = 90° away). Far from the piece the flattening blows up, so we stop early."""
    t = int("".join(ch for ch in key if ch.isdigit()))
    h0 = lonlat_to_xyz(np.array([lon]), np.array([lat]))
    h1 = V[V1[t]][None].copy()
    hlng, hlat = c_to_s(CENTER[t])
    h0, h1 = r2(3, hlng, h0), r2(3, hlng, h1)
    h0, h1 = r2(2, hlat, h0), r2(2, hlat, h1)
    a, _ = c_to_s(h1)
    h0 = r2(3, a - np.radians(90.0), h0)
    z = float(h0[0, 2])
    if z < 0.2: return None, None, z
    gs = np.sqrt(5 + 2 * np.sqrt(5)) / (z * np.sqrt(15))
    gxp, gyp = h0[0, 0] * gs, h0[0, 1] * gs
    ga = [gt + np.arctan((g - 0.5 * gel) / gdve) for g in
          (2.0 * gyp / S3 + gel / 3.0, gxp - gyp / S3 + gel / 3.0, gel / 3.0 - gxp - gyp / S3)]
    x = 0.5 * (ga[1] - ga[2]) / garc
    y = (1.0 / (2.0 * S3)) * (2 * ga[0] - ga[1] - ga[2]) / garc
    ang, ox, oy = PLACE[key if key in PLACE else t]
    c, s = np.cos(np.radians(ang)), np.sin(np.radians(ang))
    return float(x * c - y * s + ox), float(H - (x * s + y * c + oy)), z

EXT_MAX = 0.45            # longest overhang, in map units (one triangle edge = 1)

def on_fuller(lonlat):
    """Places the points on Fuller's map. Returns the drawn pieces of the line:
    {"p": [[x,y]...]} on the sheet, and {"p": [...], "ext": 1} overhangs past a cut
    (their points run from the cut outwards, so they can fade)."""
    lon = np.array([p[0] for p in lonlat]); lat = np.array([p[1] for p in lonlat])
    X, Y, piece = fuller(lon, lat)
    Y = H - Y
    r4 = lambda x, y: [round(float(x), 4), round(float(y), 4)]

    def overhang(i0, step, key):
        # from point i0 (still on `key`) walk along the line in direction `step`,
        # placing each point on `key`, until it is EXT_MAX long or leaves the piece's side
        pts, length = [r4(X[i0], Y[i0])], 0.0
        j = i0 + step
        while 0 <= j < len(X):
            x, y, z = on_piece(lon[j], lat[j], key)
            if x is None: break
            length += math.hypot(x - pts[-1][0], y - pts[-1][1])
            if length > EXT_MAX: break
            pts.append(r4(x, y))
            j += step
        return {"p": pts, "ext": 1} if len(pts) > 1 else None

    segs, cur = [], [r4(X[0], Y[0])]
    for i in range(1, len(X)):
        cut = False
        if piece[i] != piece[i - 1]:
            # is the next piece glued to this one on the sheet? Check where point i
            # would be on the previous piece: if that is where it is, no cut.
            x, y, _ = on_piece(lon[i], lat[i], piece[i - 1])
            cut = x is None or math.hypot(x - X[i], y - Y[i]) > 0.01
        if cut:
            if len(cur) > 1: segs.append({"p": cur})
            for o in (overhang(i - 1, +1, piece[i - 1]), overhang(i, -1, piece[i])):
                if o: segs.append(o)
            cur = []
        cur.append(r4(X[i], Y[i]))
    if len(cur) > 1: segs.append({"p": cur})
    return segs

def xy(lon, lat):
    X, Y, _ = fuller(np.array([lon]), np.array([lat]))
    return [round(float(X[0]), 4), round(float(H - Y[0]), 4)]

# ---------------------------------------------------------------------------
rows = list(csv.DictReader(open("historical_records.csv", encoding="utf-8")))
LAYER, LAT, LON = "map layer (ADDED BY CLAUDE)", "lat (approx, ADDED BY CLAUDE)", "lon (approx, ADDED BY CLAUDE)"

def load(name):
    text = open("history_records.js", encoding="utf-8").read()
    start = text.index("=", text.index("window." + name)) + 1
    return json.JSONDecoder().raw_decode(text[start:].lstrip())[0]
regions, records = load("HISTORY_REGIONS"), load("HISTORY_RECORDS")
uniq = lambda xs: list(dict.fromkeys(x for x in xs if x))

routes = []
# PRIMARY: one per region, to the region's square
for g in regions:
    recs = [records[k] for k in g["records"]]
    claims = sum("claim" in r["layer"] for r in recs)
    pts, km = great_circle(ORIGIN["lon"], ORIGIN["lat"], g["lon"], g["lat"])
    routes.append({"kind": "primary", "place": g["name"], "region": g["id"],
                   "from": "the Amazon mouth", "to": g["name"],
                   "a": [ORIGIN["lon"], ORIGIN["lat"]], "b": [g["lon"], g["lat"]],
                   # the year that decides which canals were open: the earliest account
                   # that is not a claim (or the earliest claim if all are claims)
                   "year": min((r["sortYear"] for r in recs if r["sortYear"] and "claim" not in r["layer"]),
                               default=min((r["sortYear"] for r in recs if r["sortYear"]), default=None)), "fromXY": xy(ORIGIN["lon"], ORIGIN["lat"]), "toXY": xy(g["lon"], g["lat"]),
                   "km": round(km), "records": len(recs), "claims": claims, "dashed": claims == len(recs),
                   "years": uniq(r["year"] for r in sorted(recs, key=lambda r: r["sortYear"] or 9999)),
                   "broughtBy": g["broughtText"], "brought": g["brought"], "sources": uniq(r["source"] for r in recs),
                   "segs": on_fuller(pts), "ll": [[round(a, 2), round(b, 2)] for a, b in pts[::4]]})

def group_of(b):
    """Colour group from the "brought by" column: British / French / Belgian / American,
    "other" when the source names someone else ("Siamese royal family - ..."), else None."""
    head = b.split(" -")[0]
    if head in ("British", "French", "Belgian", "American"): return head
    if " - " in b: return "other"
    return None

# SECONDARY: each different route once (rows stating the same route are merged)
by_route = {}
for i, r in enumerate(rows, start=1):
    if r.get("secondary from lat"):
        k = (r["secondary from lon"], r["secondary from lat"], r["secondary to lon"], r["secondary to lat"])
        by_route.setdefault(k, []).append((i, r))
for (flo, fla, tlo, tla), rs in by_route.items():
    f, t = (float(flo), float(fla)), (float(tlo), float(tla))
    pts, km = great_circle(f[0], f[1], t[0], t[1])
    name = rs[0][1]["secondary route (as stated)"]
    claims = sum("claim" in r[LAYER] for _, r in rs)
    approx = any(r.get("secondary points approximate?") == "yes" for _, r in rs)   # a start or end given only vaguely
    short = [re.sub(r"\s*\([^)]*\)", "", part).strip() for part in name.split("->")]   # drop the (notes)
    routes.append({"kind": "secondary", "place": name, "from": short[0], "to": short[1],
                   "fromXY": xy(*f), "toXY": xy(*t), "rows": [i for i, _ in rs],
                   "a": list(f), "b": list(t),
                   "year": min((float(r["sort year"]) for _, r in rs if r.get("sort year")), default=None),
                   "km": round(km), "records": len(rs), "claims": claims, "approx": approx, "dashed": claims == len(rs) or approx,
                   "years": uniq(r["year (as stated)"] for _, r in rs),
                   "broughtBy": "; ".join(uniq(r["brought by (as stated in source)"] for _, r in rs)),
                   # colour group, as for the region squares: the first word of "brought by",
                   # only when the source names someone ("British - ...", "American - ...").
                   # Someone else named ("Siamese royal family - ...", "Chinese - ...") → "other".
                   "brought": next((g for g in (group_of(r["brought by (as stated in source)"]) for _, r in rs) if g), "unknown"),
                   "sources": uniq(r["source"] for _, r in rs),
                   "segs": on_fuller(pts), "ll": [[round(a, 2), round(b, 2)] for a, b in pts[::4]]})

# ---- SEA PATHS (for Spilhaus) -------------------------------------------------------
# The model voyage of each route (see sea_routes.py): the shortest way by sea in the
# year of the route (Suez from 1869, Panama from 1914), plus short inland legs.
# Primary routes all cross an ocean. A secondary route goes by sea only if its two
# ends are on different landmasses (Australia -> Bengal) and both are named precisely;
# otherwise it stays a direct line (by land or river: Calcutta -> Dhaka).
import sea_routes, spilhaus_proj as SP

def densify(pts, step_km=60):
    """Great-circle points every ~60 km between consecutive (lat, lon) points."""
    out = [pts[0]]
    for p, q in zip(pts, pts[1:]):
        g, _ = great_circle(p[1], p[0], q[1], q[0], max(1, int(sea_routes.gc_km(*p, *q) / step_km)))
        out += [(la, lo) for lo, la in g[1:]]
    return out

def spilhaus_lines(pts):
    """(lat, lon) points -> lines on the prettified Spilhaus map, in units of the
    square's half side (x right, y DOWN for the screen). Each point can appear in 5
    places (the square or a copy round its edge); we pick, for the whole line, the
    places that keep it most continuous (a small shortest-path over the choices)."""
    lat = np.array([p[0] for p in pts]); lon = np.array([p[1] for p in pts])
    x, y = SP.spilhaus(lon, lat)
    cand = []
    for i in range(len(pts)):
        cs = [(cx, cy) for cx, cy in SP.copies(x[i], y[i]) if SP.in_map(cx, cy)] or [(x[i], y[i])]
        cand.append(cs)
    # dynamic programming: cost = length of the line on the map
    cost = [[0.0] * len(cand[0])]; back = [[None] * len(cand[0])]
    for i in range(1, len(cand)):
        row_c, row_b = [], []
        for cx, cy in cand[i]:
            best = min(range(len(cand[i - 1])), key=lambda k: cost[-1][k] + math.hypot(cx - cand[i - 1][k][0], cy - cand[i - 1][k][1]))
            row_c.append(cost[-1][best] + math.hypot(cx - cand[i - 1][best][0], cy - cand[i - 1][best][1])); row_b.append(best)
        cost.append(row_c); back.append(row_b)
    k = min(range(len(cand[-1])), key=lambda j: cost[-1][j]); chosen = []
    for i in range(len(cand) - 1, -1, -1):
        chosen.append(cand[i][k]); k = back[i][k] if back[i][k] is not None else 0
    chosen = chosen[::-1]
    # cut the line where it jumps across a cut, or leaves the map (rtlemos's
    # prettified map trims some land far from the ocean, e.g. inland Japan)
    inside = [bool(SP.in_map(px, py)) for px, py in chosen]
    lines, cur = [], []
    for i, q in enumerate(chosen):
        if not inside[i]:
            if len(cur) > 1: lines.append(cur)
            cur = []; continue
        if cur and math.hypot(q[0] - cur[-1][0], q[1] - cur[-1][1]) > 0.12 * SP.EXTREME:
            if len(cur) > 1: lines.append(cur)
            cur = []
        cur.append(q)
    if len(cur) > 1: lines.append(cur)
    E = SP.EXTREME
    return [[[round(px / E, 4), round(-py / E, 4)] for px, py in ln] for ln in lines]

for rt in routes:
    (lo1, la1), (lo2, la2) = rt["a"], rt["b"]
    # A secondary route whose ends are only vaguely named ("USA", "Java") gets no model voyage:
    # we don't know the port it left from, so it stays a direct line (dashed on the map).
    by_sea = rt["kind"] == "primary" or (not sea_routes.same_land(la1, lo1, la2, lo2) and not rt.get("approx"))
    if by_sea:
        sr = sea_routes.sea_route(la1, lo1, la2, lo2, rt["year"])
        legs = ([("inland", sr["inStart"])] if sr["inStart"] else []) + [("sea", sr["sea"])] + \
               ([("inland", sr["inEnd"])] if sr["inEnd"] else [])
        rt.update(seaKm=round(sr["seaKm"]), inlandKm=round(sr["inlandKm"]), via=sr["via"])
    else:
        legs = [("direct", [(la1, lo1), (la2, lo2)])]
        rt.update(seaKm=0, inlandKm=rt["km"], via=[])
    rt["tripKm"] = rt["seaKm"] + rt["inlandKm"]
    rt["path"] = []
    for kind, pts in legs:
        d = densify(pts)
        rt["path"].append({"kind": kind, "ll": [[round(lo, 2), round(la, 2)] for la, lo in d], "sp": spilhaus_lines(d)})
    print(f"  {rt['kind'][:3]} {rt['to'][:28]:28s} {rt['year']}  sea {rt['seaKm']:6d}  inland {rt['inlandKm']:5d}  via {rt['via']}")

# ---- The distance: one trip per place --------------------------------------------
# (by the model sea paths above: sea + inland legs; "at least", since real voyages wandered)
per_place = sorted(({"name": r["place"], "km": r["tripKm"], "greatCircleKm": r["km"]} for r in routes if r["kind"] == "primary"),
                   key=lambda p: -p["km"])
secondary = [r for r in routes if r["kind"] == "secondary"]
secondary_km = sum(r["tripKm"] for r in secondary)
total = sum(p["km"] for p in per_place) + secondary_km
x0, y0, _ = fuller(np.array([ORIGIN["lon"]]), np.array([ORIGIN["lat"]]))
out = {
    "origin": {**ORIGIN, "x": round(float(x0[0]), 4), "y": round(float(H - y0[0]), 4)},
    "routes": routes,
    "distance": {"places": len(per_place), "primaryKm": sum(p["km"] for p in per_place),
                 "secondaryRoutes": len(secondary), "secondaryKm": secondary_km, "totalKm": total,
                 "timesAroundEarth": round(total / 40075, 1), "farthest": per_place[0], "perPlace": per_place},
}
with open("history_routes.js", "w", encoding="utf-8") as f:
    f.write("// Generated by make_history_routes.py from historical_records.csv. Do not edit by hand.\n")
    f.write("// Route arcs on Fuller's map (segs, x/y in triangle edges) + their lon/lat (ll) for the globe and Spilhaus.\n")
    f.write("window.HISTORY_ROUTES = " + json.dumps(out, ensure_ascii=False, separators=(",", ":")) + ";\n")
print(sum(1 for r in routes if r["kind"] == "primary"), "primary arcs,", sum(1 for r in routes if r["kind"] == "secondary"),
      "secondary arcs,", sum(1 for r in routes if r["dashed"]), "dashed")
print("distance (one trip per place):", total, "km =", out["distance"]["timesAroundEarth"], "x around the Earth;",
      "farthest:", per_place[0])
