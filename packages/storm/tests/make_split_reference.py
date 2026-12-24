"""Reference answers for packages/storm's splitting and assignment tests (STATUS item 214):
scikit-image 0.26's `segmentation.watershed` on the made-up fields of tests/data/*.u8 (markers:
the components at or above 50 "dBZ", flooding -value through the cells at or above 40, faces
and full connectivity) and SciPy 1.18's `optimize.linear_sum_assignment` on seeded random cost
matrices (square, wide, tall, with forbidden pairs, maximized), written to
tests/split_reference.json. Run with a Python that has numpy, scipy and scikit-image:
    python3 tests/make_split_reference.py
"""
import json, os
import numpy as np
from scipy import ndimage as ndi
from scipy.optimize import linear_sum_assignment
from skimage.segmentation import watershed

HERE = os.path.dirname(os.path.abspath(__file__))
FIELDS = [("cube", (24, 40, 48)), ("flat", (8, 64, 96)), ("rough", (16, 32, 32)), ("plane", (120, 160))]

def checksum(lab):
    flat = lab.ravel().astype(np.int64)
    idx = np.arange(flat.size, dtype=np.int64)
    return [int(flat.sum()), int((flat * (idx % 9973)).sum())]

ref = {"watershed": {}, "assignment": []}
for name, shape in FIELDS:
    v = np.fromfile(os.path.join(HERE, "data", f"{name}.u8"), dtype=np.uint8).reshape(shape).astype(np.float64)
    rank = len(shape)
    out = {}
    for conn in ("faces", "full"):
        st = ndi.generate_binary_structure(rank, 1 if conn == "faces" else rank)
        markers, n = ndi.label(v >= 50, structure=st)
        # (the made-up fields are whole numbers: many ties between cells of one value; smooth
        # values with no ties are also compared, value + a tiny ramp by cell index)
        ramp = v + np.arange(v.size).reshape(shape) * 1e-7
        lab = watershed(-v, markers, mask=v >= 40, connectivity=1 if conn == "faces" else rank)
        lab2 = watershed(-ramp, markers, mask=v >= 40, connectivity=1 if conn == "faces" else rank)
        out[conn] = {"markers": int(n), "cells": int((lab > 0).sum()), "check": checksum(lab), "per_label": np.bincount(lab.ravel(), minlength=n + 1)[1:].tolist(), "ramp_check": checksum(lab2), "ramp_per_label": np.bincount(lab2.ravel(), minlength=n + 1)[1:].tolist()}
    ref["watershed"][name] = out

rng = np.random.default_rng(214)
for k, (n, m, forbid, maxi, ints) in enumerate([(5, 5, 0.0, False, False), (8, 8, 0.0, False, False), (6, 11, 0.0, False, False), (12, 4, 0.0, False, False), (30, 30, 0.0, False, False), (20, 25, 0.3, False, False), (25, 18, 0.3, False, False), (15, 15, 0.0, True, False), (40, 40, 0.0, False, True), (7, 9, 0.5, False, True)]):
    c = rng.random((n, m)) * 100.0
    if ints:
        c = np.floor(c / 10.0)
    if forbid:
        c[rng.random((n, m)) < forbid] = np.inf
    try:
        r, cc = linear_sum_assignment(c, maximize=maxi)
        total = float(c[r, cc].sum())
        ref["assignment"].append({"cost": [[None if not np.isfinite(x) else float(x) for x in row] for row in c], "maximize": maxi, "rows": r.tolist(), "cols": cc.tolist(), "total": total})
    except ValueError:
        ref["assignment"].append({"cost": [[None if not np.isfinite(x) else float(x) for x in row] for row in c], "maximize": maxi, "infeasible": True})
json.dump(ref, open(os.path.join(HERE, "split_reference.json"), "w"))
print({k: {c: (v[c]["markers"], v[c]["cells"]) for c in v} for k, v in ref["watershed"].items()}, [("infeasible" in a) for a in ref["assignment"]])
