#!/usr/bin/env python3
"""Py-ART grid of the same radar data (STATUS item 201), for nexrad.grid's tests:
pyart.map.grid_from_radars (Py-ART 2.3.0) on the KATX and KLGX volumes, reflectivity, into
grid_reference.json: for each case the box, how many cells have a value on each level, their
mean on each level, a histogram of all values (5 dBZ bins from -30 to 80), and every 97th
cell's value (null where none), with the seconds Py-ART took.

    python3 make_grid_reference.py [scratch-dir]

Cases: "parts" (tests/data/katx_part.ar2v and klgx_part.ar2v: the lowest sweep's first 360
radials each), and with the whole volumes in scratch-dir, "full" (both whole volumes) and
"katx_full" (KATX alone). The box is centred between the radars at (47.66, -123.30): 150 x 150
cells of 2 km, heights from 500 m above sea level every 500 m (21 levels; 3 for "parts").
Py-ART: grid_origin_alt 0 (heights above sea level), Nearest weighting with its default
dist_beam radius of influence, and Barnes2 (its default) for "full".
"""
import json
import math
import os
import sys
import time

import numpy as np
import pyart

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
SCRATCH = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "../../../target/scratch/nexrad")
LAT, LON = 47.66, -123.30
NX = NY = 150
DX = 2000.0
Z0, DZ = 500.0, 500.0


def stats(grid, nz):
    a = np.ma.filled(grid.fields["reflectivity"]["data"].astype(np.float64), np.nan)
    flat = a.reshape(-1)
    ok = ~np.isnan(flat)
    hist, _ = np.histogram(flat[ok], bins=np.arange(-30.0, 85.0, 5.0))
    per = []
    for k in range(nz):
        lv = a[k].reshape(-1)
        o = ~np.isnan(lv)
        per.append({"count": int(o.sum()), "mean": float(lv[o].mean()) if o.any() else None})
    return {"count": int(ok.sum()), "mean": float(flat[ok].mean()) if ok.any() else None, "levels": per,
            "hist": [int(h) for h in hist], "every": 97,
            "values": [None if math.isnan(x) else float(x) for x in flat[::97]]}


def case(files, nz, weighting):
    radars = [pyart.io.read_nexrad_archive(f) for f in files]
    half = (NX - 1) / 2 * DX
    t0 = time.time()
    g = pyart.map.grid_from_radars(
        radars, grid_shape=(nz, NY, NX),
        grid_limits=((Z0, Z0 + (nz - 1) * DZ), (-half, half), (-half, half)),
        grid_origin=(LAT, LON), grid_origin_alt=0.0, fields=["reflectivity"],
        weighting_function=weighting)
    secs = time.time() - t0
    out = stats(g, nz)
    out.update({"lat": LAT, "lon": LON, "nx": NX, "ny": NY, "nz": nz, "dx": DX, "z0": Z0, "dz": DZ,
                "weighting": weighting, "seconds": secs,
                "altitudes": [float(r.altitude["data"][0]) for r in radars]})
    return out


def main():
    ref = {"parts": case([os.path.join(DATA, "katx_part.ar2v"), os.path.join(DATA, "klgx_part.ar2v")], 3, "Nearest")}
    a = os.path.join(SCRATCH, "KATX20261221_001245_V06")
    b = os.path.join(SCRATCH, "KLGX20261221_000932_V06")
    if os.path.exists(a) and os.path.exists(b):
        ref["full"] = case([a, b], 21, "Barnes2")
        ref["full_nearest"] = case([a, b], 21, "Nearest")
    with open(os.path.join(HERE, "grid_reference.json"), "w") as f:
        json.dump(ref, f, separators=(",", ":"))
    for k, v in ref.items():
        print(k, v["count"], "cells", v["mean"], "mean dBZ", round(v["seconds"], 1), "s", v["altitudes"])


if __name__ == "__main__":
    main()
