"""Reference answers for packages/storm's labelling and distance tests: made-up smooth random
fields (numpy's seeded generator, gaussian-smoothed, scaled to 0-75 "dBZ", stored as u8 in
tests/data/*.u8) labelled by scipy.ndimage (label with 6- and 26-connectivity, center_of_mass,
maximum, maximum_position, find_objects) and distance_transform_edt, written to
tests/reference.json. Run with a Python that has numpy and scipy:
    python3 tests/make_reference.py
"""
import json, os
import numpy as np
from scipy import ndimage as ndi

HERE = os.path.dirname(os.path.abspath(__file__))
FIELDS = [
    # name, shape, smoothing (cells), seed
    ("cube", (24, 40, 48), (1.5, 2.5, 2.5), 1),
    ("flat", (8, 64, 96), (1.0, 3.0, 3.0), 2),
    ("rough", (16, 32, 32), (0.6, 0.8, 0.8), 3),
    ("plane", (120, 160), (2.0, 2.0), 4),
]

def field(shape, sigma, seed):
    rng = np.random.default_rng(seed)
    f = ndi.gaussian_filter(rng.standard_normal(shape), sigma, mode="wrap")
    f = (f - f.mean()) / f.std()
    return np.clip(np.round(35 + 14 * f), 0, 75).astype(np.uint8)

def checksum(lab):
    flat = lab.ravel().astype(np.int64)
    idx = np.arange(flat.size, dtype=np.int64)
    return int(flat.sum()), int((flat * (idx % 9973)).sum())

ref = {}
for name, shape, sigma, seed in FIELDS:
    f = field(shape, sigma, seed)
    f.tofile(os.path.join(HERE, "data", f"{name}.u8"))
    v = f.astype(np.float64)
    out = {"shape": list(shape)}
    for conn in ("faces", "full"):
        rank = len(shape)
        st = ndi.generate_binary_structure(rank, 1 if conn == "faces" else rank)
        mask = v >= 50
        lab, n = ndi.label(mask, structure=st)
        idx = np.arange(1, n + 1)
        cells = np.bincount(lab.ravel(), minlength=n + 1)[1:]
        com = ndi.center_of_mass(np.ones_like(v), lab, idx)
        wcom = ndi.center_of_mass(v, lab, idx)
        mx = ndi.maximum(v, lab, idx)
        objs = ndi.find_objects(lab)
        s, w = checksum(lab)
        comps = []
        for k in range(n):
            comps.append({
                "cells": int(cells[k]),
                "centroid": [float(x) for x in com[k]],
                "mass_centroid": [float(x) for x in wcom[k]],
                "max": float(mx[k]),
                "lo": [int(sl.start) for sl in objs[k]],
                "hi": [int(sl.stop - 1) for sl in objs[k]],
            })
        out[conn] = {"n": int(n), "sum": s, "weighted": w, "components": comps}
    # distances to the nearest cell >= 60, with unequal spacing
    sampling = (0.5, 1.0, 1.0)[-len(shape):] if len(shape) == 3 else (1.0, 2.0)
    d = ndi.distance_transform_edt(~(v >= 60), sampling=sampling)
    out["distance"] = {"sampling": list(sampling), "sum": float(d.sum()), "max": float(d.max()),
                       "every_499th": [float(x) for x in d.ravel()[::499]]}
    ref[name] = out
with open(os.path.join(HERE, "reference.json"), "w") as fh:
    json.dump(ref, fh, separators=(",", ":"))
print({k: (v["faces"]["n"], v["full"]["n"]) for k, v in ref.items()})
