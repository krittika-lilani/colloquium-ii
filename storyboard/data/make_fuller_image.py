"""
make_fuller_image.py
--------------------
Draws the land of Fuller's Dymaxion map as one smooth picture (no squares),
so the squares on the history page are free to hold the STORY, not the map.
Run it from this folder with:   python3 make_fuller_image.py

HOW
  1. Paint every country shape from the QGIS world map onto a flat
     longitude/latitude picture, 0.1 degree per pixel (very fast).
  2. Take every land pixel and send it through Fuller's equations
     (the fuller() function in make_fuller.py, from Gray's graypr.c).
  3. Paint where it lands on a picture of Fuller's map -> fuller_land.png
     (white land on a transparent background; the page colours it).
  The same is done for the two native-range versions (see the bottom).
"""
import sqlite3, struct, sys
import numpy as np
from PIL import Image, ImageDraw

GPKG = sys.argv[1] if len(sys.argv) > 1 else \
    "/Applications/QGIS-final-4_0_3.app/Contents/Resources/qgis/resources/data/world_map.gpkg"

# Borrow Fuller's equations from make_fuller.py (everything before its section 3)
ns = {}
exec(open("make_fuller.py").read().split("# 3. LAND SQUARES")[0], ns)
fuller, S3 = ns["fuller"], ns["S3"]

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

# ---- 1. paint country shapes on a flat lon/lat picture (10 pixels per degree)
RES = 10
con = sqlite3.connect(f"file:{GPKG}?mode=ro", uri=True)
COUNTRIES = []      # (ISO code, rings) for every country polygon
for iso, blob in con.execute("select ISO_A3, geom from countries where geom is not null"):
    env = {0: 0, 1: 32, 2: 48, 3: 48, 4: 64}[(blob[3] >> 1) & 7]
    for rings in read_wkb(blob, 8 + env)[0]:
        COUNTRIES.append((iso, rings))

def lonlat_mask(keep=None, chile_band=False):
    """keep = list of ISO codes to paint (None = all land).
    France counts only for its South American part (French Guiana).
    chile_band: paint only Chile between 29S and 39.6S (Kew's 'Chile Central')."""
    im = Image.new("L", (360 * RES, 180 * RES), 0)
    d = ImageDraw.Draw(im)
    for iso, rings in COUNTRIES:
        if keep is not None and iso not in keep: continue
        if keep is not None and iso == "FRA" and rings[0][:, 0].mean() > -40: continue
        to_px = lambda r: [((x + 180) * RES, (90 - y) * RES) for x, y in r]
        if keep is not None and iso == "CHL" and chile_band:
            sub = Image.new("L", im.size, 0); sd = ImageDraw.Draw(sub)
            sd.polygon(to_px(rings[0]), fill=255)
            for hole in rings[1:]: sd.polygon(to_px(hole), fill=0)
            arr = np.array(sub); arr[:int((90 - 29.0) * RES)] = 0; arr[int((90 + 39.6) * RES):] = 0
            im = Image.fromarray(np.maximum(np.array(im), arr)); d = ImageDraw.Draw(im)
            continue
        d.polygon(to_px(rings[0]), fill=255)
        for hole in rings[1:]: d.polygon(to_px(hole), fill=0)
    return np.array(im) > 0

PX = 800                                  # pixels per triangle edge
W, H = 5.5, 3 * S3 / 2

def to_fuller_png(mask, filename):
    """send every painted lon/lat pixel through Fuller's equations; save a PNG"""
    rows, cols = np.nonzero(mask)
    lon = (cols + 0.5) / RES - 180
    lat = 90 - (rows + 0.5) / RES
    out = np.zeros((int(H * PX) + 1, int(W * PX) + 1), np.uint8)
    for i in range(0, len(lon), 500000):  # in batches, to keep memory low
        X, Y, _ = fuller(lon[i:i + 500000], lat[i:i + 500000])
        cx = np.clip((X * PX).astype(int), 0, out.shape[1] - 1)
        cy = np.clip(((H - Y) * PX).astype(int), 0, out.shape[0] - 1)
        out[cy, cx] = 255
    from PIL import ImageFilter
    img = Image.fromarray(out).filter(ImageFilter.MaxFilter(3)).filter(ImageFilter.MinFilter(3))
    rgba = Image.new("RGBA", img.size, (255, 255, 255, 0)); rgba.putalpha(img)
    rgba.save(filename, optimize=True)
    print("saved", filename, len(lon), "points")

# all land
to_fuller_png(lonlat_mask(), "fuller_land.png")

# NATIVE RANGE, two versions (their disagreement is shown on purpose):
#  core = US Forest Service list, quoted in the USFWS Ecological Risk Screening
#         Summary (2025), p. 1: Brazil, French Guiana, Guyana, Suriname, Venezuela
#         (Coetzee et al. 2009 and FAO: centre of origin in Amazonia)
#  kew  = Kew, Plants of the World Online: Argentina, Bolivia, Brazil, Chile Central,
#         Colombia, French Guiana, Guyana, Paraguay, Peru, Suriname, Uruguay, Venezuela
to_fuller_png(lonlat_mask(["BRA", "FRA", "GUY", "SUR", "VEN"]), "fuller_native_core.png")
to_fuller_png(lonlat_mask(["ARG", "BOL", "BRA", "CHL", "COL", "FRA", "GUY", "PRY", "PER", "SUR", "URY", "VEN"],
                          chile_band=True), "fuller_native_kew.png")
