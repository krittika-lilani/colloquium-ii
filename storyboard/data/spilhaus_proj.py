"""
spilhaus_proj.py
----------------
The Spilhaus projection (Athelstan Spilhaus, 1942): the World Ocean as one body of
water, with the land pushed to the edges.

The maths is copied from github.com/rtlemos/spilhaus (spilhaus.py, GPL-3.0), which
my professor pointed me to. That code needs pyproj for one step, the "Adams World
in a Square II" projection. pyproj cannot be installed here, so that one step is
translated from PROJ's own source (src/projections/adams.cpp, by G. Evenden,
K. Evers, T. Wilkinson; MIT licence). Everything else is rtlemos's, line by line.

  spilhaus(lon, lat)   -> x, y in metres (the square is about ±11,825 km)
  inverse(x, y)        -> lon, lat
  in_map(x, y)         -> True where rtlemos's "prettified" map keeps the point
  copies(x, y)         -> the 5 places a point can appear on the prettified map
                          (the square, and 4 rotated copies round its edges that
                          make the ocean continuous)
"""
import numpy as np
from numpy import sin, cos, tan, arcsin, arctan, arctan2, pi

A = 6378137.0                       # Earth radius PROJ uses here (WGS84 a), metres
EXTREME = 11825474                  # half the side of the square (rtlemos)
RSQRT2 = 0.7071067811865476

# ---- rtlemos: the constants of Spilhaus's map (from github.com/OSGeo/PROJ/issues/1851)
e = np.sqrt(0.00669438)
lat_center_rad = np.radians(-49.56371678)
lon_center_rad = np.radians(66.94970198)
azimuth_rad = np.radians(40.17823482)
conformal_lat_center = -pi / 2 + 2 * arctan(
    tan(pi / 4 + lat_center_rad / 2) *
    ((1 - e * sin(lat_center_rad)) / (1 + e * sin(lat_center_rad))) ** (e / 2))
alpha = -arcsin(cos(conformal_lat_center) * cos(azimuth_rad))
lambda_0 = lon_center_rad + arctan2(tan(azimuth_rad), -sin(conformal_lat_center))
beta = pi + arctan2(-sin(azimuth_rad), -tan(conformal_lat_center))

# ---- PROJ adams.cpp: Adams World in a Square II (forward), for arrays ----------------
def _ell_int_5(phi):
    """Elliptic integral of the first kind, k^2 = 0.5 (Chebyshev series, PROJ)."""
    C0 = 2.19174570831038
    C = [-8.58691003636495e-07, 2.02692115653689e-07, 3.12960480765314e-05,
         5.30394739921063e-05, -0.0012804644680613, -0.00575574836830288, 0.0914203033408211]
    y = phi * 2 / pi
    y = 2. * y * y - 1.
    y2 = 2. * y
    d1 = np.zeros_like(phi); d2 = np.zeros_like(phi)
    for c in C:
        d1, d2 = y2 * d1 - d2 + c, d1
    return phi * (y * d1 - d2 + 0.5 * C0)

_aasin = lambda v: arcsin(np.clip(v, -1, 1))
_aacos = lambda v: np.arccos(np.clip(v, -1, 1))

def adams_ws2(lam, phi):
    """lam, phi in radians (lam in -pi..pi) -> x, y on the unit sphere."""
    spp = tan(0.5 * phi)
    a = cos(_aasin(spp)) * sin(0.5 * lam)
    sm = (spp + a) < 0.
    sn = (spp - a) < 0.
    b = _aacos(spp)
    a = _aacos(a)
    m = _aasin(np.sqrt(1. + np.minimum(0.0, cos(a + b))))
    m = np.where(sm, -m, m)
    n = _aasin(np.sqrt(np.abs(1. - np.maximum(0.0, cos(a - b)))))
    n = np.where(sn, -n, n)
    x, y = _ell_int_5(m), _ell_int_5(n)
    return RSQRT2 * (x - y), RSQRT2 * (x + y)                 # rotated by 45 degrees

# ---- rtlemos: from_lonlat_to_spilhaus_xy ------------------------------------------
def spilhaus(longitude, latitude):
    lon = np.radians(np.asarray(longitude, float)); lat = np.radians(np.asarray(latitude, float))
    lat_c = -pi / 2 + 2 * arctan(tan(pi / 4 + lat / 2) * ((1 - e * sin(lat)) / (1 + e * sin(lat))) ** (e / 2))
    lat_s = arcsin(sin(alpha) * sin(lat_c) - cos(alpha) * cos(lat_c) * cos(lon - lambda_0))
    lon_s = beta + arctan2(cos(lat_c) * sin(lon - lambda_0),
                           sin(alpha) * cos(lat_c) * cos(lon - lambda_0) + cos(alpha) * sin(lat_c))
    lon_s = (lon_s + pi) % (2 * pi) - pi                     # PROJ wraps longitude to -180..180
    ax, ay = adams_ws2(lon_s, lat_s)
    ax, ay = A * ax, A * ay
    return -(ax + ay) / np.sqrt(2), (ax - ay) / np.sqrt(2)

# ---- the inverse (rtlemos uses PROJ's, which solves the forward by Newton's method;
#      we do the same, for many points at once) -------------------------------------
def _adams_inverse(X, Y):
    X = np.asarray(X, float) / A; Y = np.asarray(Y, float) / A
    phi = np.clip(Y / 2.62181347, -1, 1) * pi / 2              # PROJ's first guess
    lam = np.where(np.abs(phi) >= pi / 2 - 1e-9, 0, np.clip(X / 2.62205760 / np.maximum(cos(phi), 1e-9), -1, 1) * pi)
    h = 1e-7
    for _ in range(40):
        fx, fy = adams_ws2(lam, phi)
        ex, ey = fx - X, fy - Y
        ax_, ay_ = adams_ws2(lam + h, phi); bx_, by_ = adams_ws2(lam, phi + h)
        j11, j21 = (ax_ - fx) / h, (ay_ - fy) / h
        j12, j22 = (bx_ - fx) / h, (by_ - fy) / h
        det = j11 * j22 - j12 * j21
        det = np.where(np.abs(det) < 1e-12, 1e-12, det)
        dl = (j22 * ex - j12 * ey) / det
        dp = (-j21 * ex + j11 * ey) / det
        lam = np.clip(lam - np.clip(dl, -0.3, 0.3), -pi, pi)
        phi = np.clip(phi - np.clip(dp, -0.3, 0.3), -pi / 2, pi / 2)
    fx, fy = adams_ws2(lam, phi)
    ok = np.hypot(fx - X, fy - Y) < 1e-6
    return lam, phi, ok

def inverse(spilhaus_x, spilhaus_y):
    """rtlemos: from_spilhaus_xy_to_lonlat. Returns lon, lat (degrees) and ok."""
    adams_x = (spilhaus_y - spilhaus_x) * np.sqrt(2) / 2
    adams_y = -(spilhaus_y + spilhaus_x) * np.sqrt(2) / 2
    lon_s, lat_s, ok = _adams_inverse(adams_x, adams_y)
    lat_c = arcsin(sin(alpha) * sin(lat_s) + cos(alpha) * cos(lat_s) * cos(lon_s - beta))
    lon = lambda_0 + arctan2(cos(lat_s) * sin(lon_s - beta),
                             sin(alpha) * cos(lat_s) * cos(lon_s - beta) - cos(alpha) * sin(lat_s))
    lat = lat_c
    for _ in range(10):
        lat = -0.5 * pi + 2 * arctan(tan(pi / 4 + lat_c / 2) * ((1 + e * sin(lat)) / (1 - e * sin(lat))) ** (e / 2))
    return ((np.degrees(lon) + 180) % 360) - 180, np.degrees(lat), ok

# ---- rtlemos: prettify_spilhaus_df, as geometry ------------------------------------
def in_map(x, y):
    """True where the prettified map keeps a point (rtlemos's cut lines)."""
    x = np.asarray(x, float); y = np.asarray(y, float)
    cut = 1.1 * EXTREME
    drop = ((x < -cut) | (x > cut) | (y < -cut) | (y > cut)
            | (y > 1.089e7 - 0.176 * x) | (y > 1.6e7 + 0.8333 * x) | (x < -0.984e7 - 0.565 * y)
            | (y < -1.378e7 + 0.46 * x) | (x > 1.274e7 + 0.172 * y) | (y > 1e7 - 0.5 * x)
            | (y > 2.3e7 + x)
            | ((y < 0.29e7) & (x < -1.114e7)) | ((y < 0.39e7) & (x < -1.17e7))
            | ((y < -1.21e7) & (x > 0.295e7)) | ((y < -1.2e7) & (x > 0.312e7))
            | ((y < -1.16e7) & (x > 0.4e7)) | ((y < -1.11e7) & (x > 0.45e7)))
    return ~drop

def copies(x, y):
    """The square's 4 neighbours repeat it, turned by 90 degrees (rtlemos builds them
    with np.flip on the grid). A point (x, y) of the square also appears at:"""
    E = EXTREME
    return [(x, y),                     # the square itself
            (-y - 2 * E, x),            # left copy
            (-y + 2 * E, x),            # right copy
            (y, -x - 2 * E),            # bottom copy
            (y, -x + 2 * E)]            # top copy

def to_square(x, y):
    """The opposite of copies(): a point of the prettified map -> the same point in the square."""
    E = EXTREME
    x = np.asarray(x, float); y = np.asarray(y, float)
    qx, qy = x.copy(), y.copy()
    L, R, B, T = x < -E, x > E, (y < -E) & (np.abs(x) <= E), (y > E) & (np.abs(x) <= E)
    qx[L], qy[L] = y[L], -(x[L] + 2 * E)
    qx[R], qy[R] = y[R], 2 * E - x[R]
    qx[B], qy[B] = -(y[B] + 2 * E), x[B]
    qx[T], qy[T] = 2 * E - y[T], x[T]
    return qx, qy
