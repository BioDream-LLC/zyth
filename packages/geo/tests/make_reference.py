"""Reference numbers for the geo package's tests, from independent libraries.

    python3 -m venv v && v/bin/pip install pyproj==3.8.0 geographiclib==2.1 pymap3d==3.2.0 \
        numpy mapbox-earcut mapbox-vector-tile mercantile
    v/bin/python packages/geo/tests/make_reference.py

with EARCUT_JS naming a folder where `npm i earcut@2.2.4` was run (node on the PATH);
writes packages/geo/tests/reference.zyth (the numbers as JSON inside a Zyth string) and
packages/geo/tests/data/*.mvt (vector tiles encoded by mapbox-vector-tile).
"""
import json
import math
import os
import random
import subprocess

import numpy as np
import pyproj
import pymap3d
from geographiclib.geodesic import Geodesic

HERE = os.path.dirname(os.path.abspath(__file__))
rnd = random.Random(20261203)
R = 6371008.8
out = {}


def pts(n, lat=(-89.0, 89.0), alt=(-500.0, 40000.0)):
    return [(rnd.uniform(*lat), rnd.uniform(-180.0, 180.0), rnd.uniform(*alt)) for _ in range(n)]


# ---------------------------------------------------------------- ECEF (PROJ)
to_ecef = pyproj.Transformer.from_crs("EPSG:4979", "EPSG:4978", always_xy=True)
cases = []
for lat, lon, h in pts(40) + [(90.0, 0.0, 0.0), (-90.0, 45.0, 100.0), (0.0, 0.0, 0.0), (0.0, 180.0, 0.0), (45.0, 90.0, 400000.0)]:
    x, y, z = to_ecef.transform(lon, lat, h)
    cases.append({"lat": lat, "lon": lon, "alt": h, "x": x, "y": y, "z": z})
out["ecef"] = cases

# ---------------------------------------------------------------- great circles (PROJ's geodesic on a sphere)
sph = pyproj.Geod(a=R, f=0.0)
cases = []
for _ in range(30):
    (la1, lo1, _a), (la2, lo2, _b) = pts(2)
    az12, az21, d = sph.inv(lo1, la1, lo2, la2)
    f = rnd.uniform(0.0, 1.0)
    mids = sph.npts(lo1, la1, lo2, la2, 3)  # 3 points strictly between: at 1/4, 2/4, 3/4
    brg = rnd.uniform(0.0, 360.0)
    dist = rnd.uniform(1.0, 15000e3)
    lo3, la3, _ = sph.fwd(lo1, la1, brg, dist)
    cases.append({"lat1": la1, "lon1": lo1, "lat2": la2, "lon2": lo2, "dist": d, "az1": az12 % 360.0,
                  "az2": (az21 + 180.0) % 360.0, "quarter": [mids[0][1], mids[0][0]], "half": [mids[1][1], mids[1][0]],
                  "brg": brg, "go": dist, "dest": [la3, lo3]})
out["sphere"] = cases

# cross-track / along-track: from the closest point on the great circle (independent: vectors)
cases = []
for _ in range(20):
    (la1, lo1, _a), (la2, lo2, _b), (la, lo, _c) = pts(3, lat=(-70.0, 70.0))
    def u(la, lo):
        p, l = math.radians(la), math.radians(lo)
        return np.array([math.cos(p) * math.cos(l), math.cos(p) * math.sin(l), math.sin(p)])
    a, b, c = u(la1, lo1), u(la2, lo2), u(la, lo)
    n = np.cross(a, b)
    n /= np.linalg.norm(n)
    xt = -math.asin(np.dot(c, n)) * R  # right of travel positive
    foot = c - np.dot(c, n) * n
    foot /= np.linalg.norm(foot)
    at = math.atan2(np.dot(np.cross(a, foot), n), np.dot(a, foot)) * R
    cases.append({"lat": la, "lon": lo, "lat1": la1, "lon1": lo1, "lat2": la2, "lon2": lo2, "xt": xt, "at": at})
out["track"] = cases

# ---------------------------------------------------------------- geodesics on WGS84 (GeographicLib)
g = Geodesic.WGS84
cases = []
for _ in range(30):
    (la1, lo1, _a), (la2, lo2, _b) = pts(2)
    r = g.Inverse(la1, lo1, la2, lo2)
    az = rnd.uniform(-180.0, 180.0)
    s = rnd.uniform(1.0, 19000e3)
    d = g.Direct(la1, lo1, az, s)
    cases.append({"lat1": la1, "lon1": lo1, "lat2": la2, "lon2": lo2, "s12": r["s12"], "azi1": r["azi1"], "azi2": r["azi2"],
                  "az": az, "s": s, "dlat": d["lat2"], "dlon": d["lon2"], "dazi": d["azi2"]})
# short, equatorial and meridional lines
for la1, lo1, la2, lo2 in [(0.0, 0.0, 0.0, 10.0), (10.0, 20.0, 10.0001, 20.0001), (-30.0, 5.0, 60.0, 5.0), (52.0, 4.0, 40.0, -74.0)]:
    r = g.Inverse(la1, lo1, la2, lo2)
    d = g.Direct(la1, lo1, r["azi1"], r["s12"])
    cases.append({"lat1": la1, "lon1": lo1, "lat2": la2, "lon2": lo2, "s12": r["s12"], "azi1": r["azi1"], "azi2": r["azi2"],
                  "az": r["azi1"], "s": r["s12"], "dlat": d["lat2"], "dlon": d["lon2"], "dazi": d["azi2"]})
out["geodesic"] = cases

# ---------------------------------------------------------------- ENU and AER (pymap3d)
cases = []
for _ in range(30):
    (la0, lo0, h0), = pts(1, alt=(-100.0, 3000.0))
    la, lo, h = la0 + rnd.uniform(-3, 3), lo0 + rnd.uniform(-3, 3), rnd.uniform(0.0, 12000.0)
    la = max(-89.9, min(89.9, la))
    e, n, u = pymap3d.geodetic2enu(la, lo, h, la0, lo0, h0)
    az, el, rng = pymap3d.geodetic2aer(la, lo, h, la0, lo0, h0)
    paz, pel, prng = rnd.uniform(0, 360), rnd.uniform(-5, 60), rnd.uniform(100, 300e3)
    bla, blo, bh = pymap3d.aer2geodetic(paz, pel, prng, la0, lo0, h0)
    cases.append({"lat0": la0, "lon0": lo0, "alt0": h0, "lat": la, "lon": lo, "alt": h, "enu": [e, n, u],
                  "aer": [az, el, rng], "paz": paz, "pel": pel, "prng": prng, "beam": [bla, blo, bh]})
out["enu"] = cases

# ---------------------------------------------------------------- aircraft attitude (numpy rotations, aerospace ZYX)
def rz(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])
def ry(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1.0, 0], [-s, 0, c]])
def rx(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[1.0, 0, 0], [0, c, -s], [0, s, c]])
cases = []
for _ in range(20):
    (la, lo, h), = pts(1, lat=(-80.0, 80.0), alt=(0.0, 12000.0))
    hd, pt, rl = rnd.uniform(0, 360), rnd.uniform(-60, 60), rnd.uniform(-80, 80)
    c_bn = rz(math.radians(hd)) @ ry(math.radians(pt)) @ rx(math.radians(rl))   # body -> NED
    p, l = math.radians(la), math.radians(lo)
    east = np.array([-math.sin(l), math.cos(l), 0.0])
    north = np.array([-math.sin(p) * math.cos(l), -math.sin(p) * math.sin(l), math.cos(p)])
    up = np.array([math.cos(p) * math.cos(l), math.cos(p) * math.sin(l), math.sin(p)])
    ned = np.stack([north, east, -up], axis=1)  # NED -> ECEF
    m = ned @ c_bn
    cases.append({"lat": la, "lon": lo, "alt": h, "heading": hd, "pitch": pt, "roll": rl,
                  "fwd": m[:, 0].tolist(), "right": m[:, 1].tolist(), "down": m[:, 2].tolist()})
out["attitude"] = cases

# ---------------------------------------------------------------- projections (PROJ)
projs = {
    "web_mercator": ("EPSG:3857", (-85.0, 85.0)),
    "plate_carree": ("+proj=eqc +lat_ts=0 +lon_0=0 +a=6378137 +b=6378137 +units=m", (-89.0, 89.0)),
    "plate_carree_ts": ("+proj=eqc +lat_ts=30 +lon_0=10 +a=6378137 +b=6378137 +units=m", (-89.0, 89.0)),
    "lcc_conus": ("+proj=lcc +lat_1=33 +lat_2=45 +lat_0=39 +lon_0=-96 +ellps=WGS84 +units=m", (10.0, 75.0)),
    "lcc_1sp": ("+proj=lcc +lat_1=25 +lat_2=25 +lat_0=25 +lon_0=-95 +ellps=WGS84 +units=m", (0.0, 70.0)),
    "lcc_south": ("+proj=lcc +lat_1=-30 +lat_2=-50 +lat_0=-40 +lon_0=140 +ellps=WGS84 +units=m", (-75.0, -5.0)),
    "stere_north": ("EPSG:3413", (30.0, 90.0)),
    "stere_south": ("EPSG:3031", (-90.0, -30.0)),
    "stere_k0": ("+proj=stere +lat_0=90 +lon_0=0 +k=0.994 +ellps=WGS84 +units=m", (40.0, 90.0)),
}
cases = {}
for name, (crs, (lo, hi)) in projs.items():
    t = pyproj.Transformer.from_crs("EPSG:4326", crs, always_xy=True)
    rows = []
    for _ in range(25):
        lat, lon = rnd.uniform(lo, hi), rnd.uniform(-180.0, 180.0)
        if name.startswith("lcc"):
            lon = rnd.uniform(-60.0, 60.0) + (-96.0 if "conus" in name else (-95.0 if "1sp" in name else 140.0))
        x, y = t.transform(lon, lat)
        rows.append([lat, lon, x, y])
    cases[name] = rows
out["proj"] = cases

# ---------------------------------------------------------------- tiles (mercantile)
import mercantile
cases = []
for _ in range(30):
    lat, lon, z = rnd.uniform(-85.0, 85.0), rnd.uniform(-180.0, 179.999), rnd.randint(0, 22)
    t = mercantile.tile(lon, lat, z)
    b = mercantile.bounds(t)
    cases.append({"lat": lat, "lon": lon, "z": z, "x": t.x, "y": t.y, "bounds": [b.west, b.south, b.east, b.north],
                  "quadkey": mercantile.quadkey(t)})
out["tiles"] = cases
box = [-10.5, 35.2, 30.1, 60.7]
out["covering"] = {"bbox": box, "z": 5, "tiles": sorted([[t.x, t.y] for t in mercantile.tiles(*box, zooms=5)])}

# ---------------------------------------------------------------- earcut (the C++ earcut through mapbox_earcut)
import mapbox_earcut

def star(n, cx, cy, r0, r1, ccw=True):
    pts = []
    for i in range(n):
        a = 2 * math.pi * i / n
        r = r0 if i % 2 == 0 else r1
        r *= rnd.uniform(0.85, 1.0)
        pts.append([round(cx + r * math.cos(a), 6), round(cy + r * math.sin(a), 6)])
    return pts if ccw else pts[::-1]

polys = {
    "square": [[[0, 0], [10, 0], [10, 10], [0, 10]]],
    "square_hole": [[[0, 0], [10, 0], [10, 10], [0, 10]], [[2, 2], [2, 8], [8, 8], [8, 2]]],
    "star12": [star(12, 0, 0, 10, 4)],
    "star200": [star(200, 5, 5, 100, 60)],
    "star200_cw_holes": [star(200, 0, 0, 100, 70, ccw=False), star(30, -20, 0, 15, 10), star(30, 25, 10, 12, 8), [[0, -40], [5, -40], [5, -35], [0, -35]]],
    # earcut's test/fixtures/dude.json (ISC, Mapbox)
    "dude": json.load(open(os.path.join(HERE, "data", "earcut-dude.json"))),
}
cases = {}
for name, rings in polys.items():
    verts = np.array([p for r in rings for p in r], dtype=np.float64)
    ends = np.cumsum([len(r) for r in rings]).astype(np.uint32)
    tris = mapbox_earcut.triangulate_float64(verts, ends).tolist()
    flat = [c for r in rings for p in r for c in p]
    holes = [int(x) for x in ends[:-1]]
    js = subprocess.run(["node", "-e", "const e=require('earcut');const a=JSON.parse(process.argv[1]);console.log(JSON.stringify(e(a[0],a[1])))",
                         json.dumps([flat, holes])], cwd=os.environ.get("EARCUT_JS", "."), capture_output=True, text=True, check=True)
    cases[name] = {"rings": rings, "tris": tris, "js": json.loads(js.stdout)}
out["earcut"] = cases

# ---------------------------------------------------------------- vector tiles (mapbox-vector-tile)
import base64
import mapbox_vector_tile
opts = {"y_coord_down": True, "extents": 4096, "quantize_bounds": None}
layers = [
    {"name": "water", "features": [
        {"geometry": "POLYGON ((100 100, 4000 100, 4000 4000, 100 4000, 100 100), (1000 1000, 1000 2000, 2000 2000, 2000 1000, 1000 1000))",
         "properties": {"class": "lake", "depth": -12, "area_km2": 3.25, "named": True}, "id": 7},
        {"geometry": "MULTIPOLYGON (((10 10, 50 10, 50 50, 10 50, 10 10)), ((3000 3000, 3100 3000, 3100 3100, 3000 3100, 3000 3000)))",
         "properties": {"class": "pond", "ratio": 0.1}, "id": 8},
    ]},
    {"name": "transportation", "features": [
        {"geometry": "LINESTRING (0 2048, 1024 1900, 2048 2048, 4096 2100)", "properties": {"class": "primary", "name": "Rue de l'\u00c9glise", "lanes": 4}, "id": 1},
        {"geometry": "MULTILINESTRING ((0 0, 100 100), (200 200, 300 250, 400 200))", "properties": {"class": "path", "oneway": False, "maxspeed": 20000000000}, "id": 2},
    ]},
    {"name": "poi", "features": [
        {"geometry": "POINT (2048 1024)", "properties": {"name": "Gare", "rank": 1}, "id": 3},
        {"geometry": "MULTIPOINT (10 20, 30 40)", "properties": {"name": "\u6771\u4eac"}, "id": 4},
    ]},
]
blob = mapbox_vector_tile.encode(layers, default_options=opts)
dec = mapbox_vector_tile.decode(blob, default_options={"y_coord_down": True})
with open(os.path.join(HERE, "data", "sample.mvt"), "wb") as fh:
    fh.write(blob)
out["mvt"] = {"bytes": base64.b64encode(blob).decode(), "decoded": dec}

with open(os.path.join(HERE, "reference.zyth"), "w") as f:
    f.write("// Made by make_reference.py from pyproj, GeographicLib, pymap3d and numpy: do not edit.\n")
    f.write("pub const DATA: str = r\"\"\"")
    json.dump(out, f, separators=(",", ":"))
    f.write("\"\"\"\n")
print("wrote", {k: len(v) for k, v in out.items()})
