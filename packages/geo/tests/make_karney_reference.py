"""Reference numbers for geo.geodesic (Karney's method), from GeographicLib 2.1.

    python3 -m venv v && v/bin/pip install geographiclib==2.1
    v/bin/python packages/geo/tests/make_karney_reference.py

writes packages/geo/tests/karney_reference.zyth. The cases are random pairs, nearly
antipodal pairs (within 0.001 to 1 degree of the point opposite, where Vincenty's method
does not converge), exactly antipodal points, meridians, the equator, the poles, very short
lines and lines of near half the Earth's circumference, on WGS84 and on two other ellipsoids.
"""
import json
import os
import random

from geographiclib.geodesic import Geodesic

HERE = os.path.dirname(os.path.abspath(__file__))
rnd = random.Random(20261205)
MASK = Geodesic.STANDARD | Geodesic.REDUCEDLENGTH


def case(g, name, lat1, lon1, lat2, lon2):
    r = g.Inverse(lat1, lon1, lat2, lon2, MASK)
    azi = rnd.uniform(-180.0, 180.0)
    s = rnd.uniform(0.0, 2.0e7)
    d = g.Direct(lat1, lon1, azi, s)
    return {"kind": name, "a": g.a, "f": g.f, "lat1": lat1, "lon1": lon1, "lat2": lat2, "lon2": lon2,
            "s12": r["s12"], "azi1": r["azi1"], "azi2": r["azi2"], "a12": r["a12"], "m12": r["m12"],
            "az": azi, "s": s, "dlat": d["lat2"], "dlon": d["lon2"], "dazi": d["azi2"]}


cases = []
w = Geodesic.WGS84
for _ in range(60):
    cases.append(case(w, "random", rnd.uniform(-90, 90), rnd.uniform(-180, 180), rnd.uniform(-90, 90), rnd.uniform(-180, 180)))
for k in range(60):
    # nearly antipodal: the opposite point moved by 0.001 to 1 degree
    lat1 = rnd.uniform(-60, 60)
    lon1 = rnd.uniform(-180, 180)
    off = 10 ** rnd.uniform(-3, 0)
    lat2 = -lat1 + rnd.uniform(-off, off)
    lon2 = lon1 + 180.0 + rnd.uniform(-off, off)
    if lon2 > 180.0:
        lon2 -= 360.0
    cases.append(case(w, "antipodal", lat1, lon1, lat2, lon2))
for lat1, lon1, lat2, lon2, kind in [
    (0.0, 0.0, 0.0, 180.0, "exact antipodes on the equator"),
    (30.0, 0.0, -30.0, 180.0, "exact antipodes"),
    (0.0, 0.0, 0.5, 179.5, "equatorial near antipodes"),
    (0.0, 0.0, 0.0, 179.0, "equator, 179 degrees"),
    (0.0, 0.0, 0.0, 90.0, "equator"),
    (10.0, 20.0, 80.0, 20.0, "meridian"),
    (-89.0, 0.0, 89.0, 180.0, "over a pole"),
    (90.0, 0.0, -90.0, 0.0, "pole to pole"),
    (90.0, 0.0, 45.0, 30.0, "from the north pole"),
    (45.0, 10.0, 45.0 + 1e-7, 10.0 + 1e-7, "a centimetre"),
    (0.0, 0.0, 1e-9, 0.0, "0.1 mm"),
    (-37.95103341666667, 144.42486788888888, -37.65282113888889, 143.92649552777777, "Flinders Peak to Buninyong"),
    (-41.32, 174.81, 40.96, -5.50, "Wellington to Salamanca (GeographicLib's example)"),
    (0.0, -179.9, 0.0, 179.9, "across the antimeridian"),
]:
    cases.append(case(w, kind, lat1, lon1, lat2, lon2))
for a, f in [(6378388.0, 1.0 / 297.0), (6378137.0, 1.0 / 150.0)]:
    g = Geodesic(a, f)
    for _ in range(10):
        cases.append(case(g, "random", rnd.uniform(-90, 90), rnd.uniform(-180, 180), rnd.uniform(-90, 90), rnd.uniform(-180, 180)))
    for _ in range(10):
        lat1 = rnd.uniform(-60, 60)
        lon1 = rnd.uniform(-180, 180)
        cases.append(case(g, "antipodal", lat1, lon1, -lat1 + rnd.uniform(-0.1, 0.1), lon1 + 179.9 + rnd.uniform(0, 0.1)))

with open(os.path.join(HERE, "karney_reference.zyth"), "w") as fh:
    fh.write("// Made by make_karney_reference.py from GeographicLib 2.1: do not edit.\n")
    fh.write('pub const KARNEY: str = r"""' + json.dumps(cases, separators=(",", ":")) + '"""\n')
print(len(cases), "cases")
