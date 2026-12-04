"""
sea_routes.py
-------------
The shortest path BY SEA between two places, used to draw the routes on the
Spilhaus map (make_history_routes.py imports this file).

THIS IS A MODEL, NOT A RECORDED ROUTE. The sources say where the plant went,
almost never how. So we draw the shortest way a ship could have gone, given
which canals were open in the year of the route:
    Suez Canal    opened 17 November 1869
    Panama Canal  opened 15 August 1914
(Before those years, ships went round the Cape of Good Hope or Cape Horn.)

HOW IT WORKS
  1. The sea: the 0.5° land grid (world_land_halfdeg.js). Every 0.5° cell that
     is not land is sea. Ships may move to any of the 8 neighbouring cells, but
     not diagonally between two land cells (that would slip through a coast).
  2. Narrow straits are thinner than 0.5°, so the grid closes some of them. We
     open the ones ships used (Gibraltar, Bab-el-Mandeb...). The isthmuses of
     Suez and Panama are closed by hand, and opened only after their canal year.
  3. The shortest path through the sea cells is found with Dijkstra's algorithm
     (a standard shortest-path search), counting the short straight trip from
     the place to the coast too. Then it is straightened: from each point we jump to
     the farthest later point we can reach in a straight line without touching
     land. That removes the zig-zag of the grid.
  4. Places inland (a region's centre, a lake) are reached by a short straight
     "inland leg" from the nearest sea cell. It is kept separate so it can be
     drawn differently.
"""
import re, math, heapq
import numpy as np

EARTH_KM = 6371.0
SUEZ_YEAR, PANAMA_YEAR = 1869, 1914

# ---- 1. the land grid ------------------------------------------------------------
_rows = re.findall(r'"([01]+)"', open("world_land_halfdeg.js").read())
LAND = np.array([[c == "1" for c in r] for r in _rows])          # 360 rows (89.75N → 89.75S) x 720 cols (179.75W → 179.75E)
NR, NC = LAND.shape

def cell(lat, lon):
    """The row, col of the 0.5° cell that holds this point."""
    return min(NR - 1, max(0, int(round((89.75 - lat) / 0.5)))), int(round((lon + 179.75) / 0.5)) % NC

def centre(r, c):
    """lat, lon of a cell's centre."""
    return 89.75 - 0.5 * r, -179.75 + 0.5 * c

def carve(mask, pts, value, thick=False):
    """Sets the cells along a line of (lat, lon) points to land (True) or sea (False).
    thick=True also sets the 4 neighbours, so the channel is never only diagonal."""
    for (la1, lo1), (la2, lo2) in zip(pts, pts[1:]):
        n = int(max(abs(la2 - la1), abs(lo2 - lo1)) / 0.1) + 1
        for k in np.linspace(0, 1, n + 1):
            r, c = cell(la1 + (la2 - la1) * k, lo1 + (lo2 - lo1) * k)
            for dr, dc in ([(0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)] if thick else [(0, 0)]):
                if 0 <= r + dr < NR: mask[r + dr, (c + dc) % NC] = value

# straits that ships used, opened because 0.5° is too coarse to see them (lat, lon)
STRAITS = {
    "Gibraltar":     [(35.95, -6.6), (35.95, -5.0), (36.1, -4.6)],
    "Bab-el-Mandeb": [(13.0, 42.9), (12.5, 43.4), (12.2, 43.9)],
    "Gulf of Suez":  [(29.9, 32.55), (28.8, 33.0), (27.7, 33.8)],    # (only used once Suez is open)
    "Singapore":     [(1.6, 103.3), (1.2, 103.8), (1.3, 104.4)],
}
ARCTIC_LAT = 66.5   # north of the Arctic Circle counts as land: the Northwest Passage was first
                    # sailed in 1903-06 and was never a trade route in this period
# the two isthmuses: closed until their canal opens (the 0.5° grid lets some water through)
SUEZ =   [(31.3, 32.3), (30.5, 32.35), (29.9, 32.55)]                 # Port Said → Suez
PANAMA = [(9.4, -79.9), (9.1, -79.7), (8.9, -79.5)]                   # Colón → Panama City

def _without_channels(land):
    """The land grid also has lakes and rivers as 'not land', and some of them link up
    into fake waterways (e.g. Baltic -> White Sea -> across Siberia). Water only 1-2
    cells wide is removed ("morphological opening": shrink the water by one cell, then
    grow it back). Real straits that narrow are put back by hand (STRAITS)."""
    water = ~land
    n = lambda a: [np.roll(a, 1, 0), np.roll(a, -1, 0), np.roll(a, 1, 1), np.roll(a, -1, 1)]
    core = water & np.logical_and.reduce(n(water))
    grown = core | np.logical_or.reduce(n(core))
    return ~(grown & water)

BASE = _without_channels(LAND)

def sea_mask(year):
    """Land grid for a given year: straits opened, canals open only after their year."""
    m = BASE.copy()
    m[:int((89.75 - ARCTIC_LAT) / 0.5) + 1, :] = True                  # no Arctic passages
    for pts in STRAITS.values(): carve(m, pts, False, thick=True)
    # close the isthmuses with a thick wall first, then open the canal if it existed
    for pts, y in ((SUEZ, SUEZ_YEAR), (PANAMA, PANAMA_YEAR)):
        for d in (-0.5, 0.0, 0.5):
            carve(m, [(la, lo + d) for la, lo in pts], True)
        if year is not None and year >= y:
            carve(m, pts, False, thick=True)
    return m

# ---- 2. shortest path ---------------------------------------------------------------
def gc_km(la1, lo1, la2, lo2):
    p1, p2, dl = math.radians(la1), math.radians(la2), math.radians(lo2 - lo1)
    a = math.sin((p2 - p1) / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * EARTH_KM * math.asin(min(1, math.sqrt(a)))

STEPS = [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)]

def neighbours(m, r, c):
    """The sea cells a ship can move to from (r, c)."""
    for dr, dc in STEPS:
        rr, cc = r + dr, (c + dc) % NC
        if not (0 <= rr < NR) or m[rr, cc]: continue
        if dr and dc and (m[r + dr, c] or m[r, (c + dc) % NC]): continue   # no slipping past a corner
        yield rr, cc

_ocean = {}
def ocean(m, key):
    """The cells of the open ocean (lakes and river cells cut off from it are left out)."""
    if key not in _ocean:
        from collections import deque
        o = np.zeros_like(m); start = cell(0.0, -30.0)              # mid-Atlantic
        o[start] = True; q = deque([start])
        while q:
            r, c = q.popleft()
            for rr, cc in neighbours(m, r, c):
                if not o[rr, cc]: o[rr, cc] = True; q.append((rr, cc))
        _ocean[key] = o
    return _ocean[key]

def coast_cells(o, lat, lon, reach_km):
    """Ocean cells within reach_km of a point, with their straight-line distance."""
    r0, c0 = cell(lat, lon)
    dr = int(reach_km / 55) + 1
    dc = min(NC // 2, int(dr / max(0.05, math.cos(math.radians(lat)))) + 1)
    out = []
    for r in range(max(0, r0 - dr), min(NR, r0 + dr + 1)):
        for c in range(c0 - dc, c0 + dc + 1):
            c %= NC
            if o[r, c]:
                d = gc_km(lat, lon, *centre(r, c))
                if d <= reach_km: out.append(((r, c), d))
    return out

_runs = {}
def dijkstra(m, o, key, lat, lon, reach_km):
    """Shortest distances over the ocean from a place. The ship may start from any
    ocean cell within reach_km; getting there costs the straight inland distance."""
    k = (key, round(lat, 3), round(lon, 3))
    if k in _runs: return _runs[k]
    dist = np.full(m.shape, np.inf); prev = {}
    q = []
    for rc, d in coast_cells(o, lat, lon, reach_km):
        d *= INLAND_COST
        dist[rc] = d; prev[rc] = None; heapq.heappush(q, (d, rc))
    while q:
        d, (r, c) = heapq.heappop(q)
        if d > dist[r, c]: continue
        for rr, cc in neighbours(m, r, c):
            nd = d + gc_km(*centre(r, c), *centre(rr, cc))
            if nd < dist[rr, cc]:
                dist[rr, cc] = nd; prev[(rr, cc)] = (r, c); heapq.heappush(q, (nd, (rr, cc)))
    _runs[k] = (dist, prev)
    return _runs[k]

def clear(m, p, q):
    """True if the great circle from p to q (lat, lon) stays on sea cells."""
    d = gc_km(*p, *q)
    n = max(2, int(d / 20))                                          # a check every ~20 km
    a, b = _xyz(*p), _xyz(*q)
    w = math.acos(max(-1, min(1, float(a @ b))))
    for k in np.linspace(0, 1, n + 1):
        v = a if w < 1e-9 else (math.sin((1 - k) * w) * a + math.sin(k * w) * b) / math.sin(w)
        if m[cell(*_latlon(v))]: return False
    return True

def _xyz(lat, lon):
    la, lo = math.radians(lat), math.radians(lon)
    return np.array([math.cos(la) * math.cos(lo), math.cos(la) * math.sin(lo), math.sin(la)])

def _latlon(v):
    return math.degrees(math.asin(max(-1, min(1, v[2])))), math.degrees(math.atan2(v[1], v[0]))

def straighten(m, pts):
    """Removes the grid's zig-zag: jump to the farthest point visible in a straight line."""
    out, i = [pts[0]], 0
    while i < len(pts) - 1:
        j = len(pts) - 1
        while j > i + 1 and not clear(m, pts[i], pts[j]): j -= 1
        out.append(pts[j]); i = j
    return out

REACH_KM = 1500        # how far inland a place may be from the sea it is reached from
INLAND_COST = 4        # in choosing the coast, 1 km over land "costs" as much as 4 km at sea
                       # (a model choice: without it the search would rather walk across a
                       # continent than sail round it). The km we report are real km.

def sea_route(lat1, lon1, lat2, lon2, year):
    """The model route. Returns a dict:
       sea      [(lat, lon), ...]   the voyage, between the two coastal points
       inStart  [(lat, lon), (lat, lon)] or None   inland leg at the start
       inEnd    [(lat, lon), (lat, lon)] or None   inland leg at the end
       seaKm, inlandKm, via (canals / capes passed)
    The coastal points are chosen so that the WHOLE trip (inland + sea + inland) is
    shortest, e.g. a place in Egypt is reached from whichever sea makes it shortest."""
    key = (year is not None and year >= SUEZ_YEAR, year is not None and year >= PANAMA_YEAR)
    m = sea_mask(year); o = ocean(m, key)
    dist, prev = dijkstra(m, o, key, lat1, lon1, REACH_KM)
    # the end: the ocean cell that makes sea + inland shortest
    b = min(coast_cells(o, lat2, lon2, REACH_KM), key=lambda t: dist[t[0]] + INLAND_COST * t[1])[0]
    cells, cur = [], b
    while cur is not None: cells.append(cur); cur = prev[cur]
    cells = cells[::-1]
    sea = straighten(m, [centre(*rc) for rc in cells])
    pa, pb = sea[0], sea[-1]
    in_start = [(lat1, lon1), pa] if gc_km(lat1, lon1, *pa) > 40 else None
    in_end = [pb, (lat2, lon2)] if gc_km(*pb, lat2, lon2) > 40 else None
    km = lambda pts: sum(gc_km(*p, *q) for p, q in zip(pts, pts[1:]))
    return {"sea": sea, "inStart": in_start, "inEnd": in_end, "seaKm": km(sea),
            "inlandKm": (km(in_start) if in_start else 0) + (km(in_end) if in_end else 0),
            "via": passed(cells)}

def passed(cells):
    """Which canals / capes the voyage went through (for the hover text)."""
    got = []
    pts = [centre(*c) for c in cells]
    def near(la, lo, km): return any(gc_km(la2, lo2, la, lo) < km for la2, lo2 in pts)
    def rounds(lon_line, south_of):
        # crosses a meridian while far south (lon goes from one side of it to the other)
        for (la1, lo1), (la2, lo2) in zip(pts, pts[1:]):
            if la1 < south_of and la2 < south_of and abs(lo2 - lo1) < 10 and (lo1 - lon_line) * (lo2 - lon_line) <= 0:
                return True
        return False
    if near(30.5, 32.4, 150): got.append("Suez Canal")
    if near(9.1, -79.7, 150): got.append("Panama Canal")
    if rounds(20.0, -30): got.append("Cape of Good Hope")
    if rounds(-67.0, -50): got.append("Cape Horn")
    return got

def same_land(lat1, lon1, lat2, lon2):
    """True if both places are on the same piece of land (connected land cells).
    Used for secondary routes: only routes between different landmasses go by sea."""
    from collections import deque
    m = LAND
    a, b = cell(lat1, lon1), cell(lat2, lon2)
    # snap to land if the point fell on a sea / lake cell
    def snap(rc):
        if m[rc]: return rc
        r0, c0 = rc
        for rad in range(1, 6):
            for r in range(r0 - rad, r0 + rad + 1):
                for c in range(c0 - rad, c0 + rad + 1):
                    if 0 <= r < NR and m[r, c % NC]: return (r, c % NC)
        return rc
    a, b = snap(a), snap(b)
    seen, q = {a}, deque([a])
    while q:
        r, c = q.popleft()
        if (r, c) == b: return True
        for dr, dc in STEPS:
            rr, cc = r + dr, (c + dc) % NC
            if 0 <= rr < NR and m[rr, cc] and (rr, cc) not in seen:
                seen.add((rr, cc)); q.append((rr, cc))
    return False
