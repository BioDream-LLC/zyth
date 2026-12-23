#!/usr/bin/env python3
"""Reference numbers for messages 15 and 13 (STATUS item 200), from MetPy 1.7.1's
Level2File (clutter_filter_map, clutter_filter_bypass_map), written to maps_reference.json.

    python3 make_maps_reference.py        (needs metpy and numpy)

Message 15: the map's time (UTC; MetPy's datetime has no zone), segments, zones per segment,
sums of the ends and codes, and a checksum over every zone (sum of (segment+1) (azimuth+1)
(zone+1) (3 end + code)). Message 13: its shape and, per segment, the first azimuth's set bits
and their weighted sum. (MetPy reads every azimuth of a segment from the first azimuth's 32
words, as its loop never moves on within a segment, so only the first azimuth is compared.)
"""
import calendar
import json
import os

import numpy as np
from metpy.io import Level2File

HERE = os.path.dirname(os.path.abspath(__file__))
out = {}
for name in ["katx_chunk_001_S", "katx_part.ar2v", "klgx_part.ar2v", "ktlx_2025.ar2v", "ktlx_1999.gz"]:
    f = Level2File(os.path.join(HERE, "data", name))
    r = {}
    cm = getattr(f, "clutter_filter_map", None)
    if cm:
        d = cm["data"]
        r["m15"] = {
            "time": calendar.timegm(cm["datetime"].utctimetuple()),
            "segments": len(d),
            "zones": [sum(len(a) for a in e) for e in d],
            "end_sum": [sum(x[0] for a in e for x in a) for e in d],
            "code_sum": [sum(x[1] for a in e for x in a) for e in d],
            "check": sum((s + 1) * (a + 1) * (k + 1) * (3 * z[0] + z[1]) for s, e in enumerate(d) for a, zs in enumerate(e) for k, z in enumerate(zs)),
        }
    bm = getattr(f, "clutter_filter_bypass_map", None)
    if bm:
        d = np.array(bm["data"], dtype=np.int64)
        r["m13"] = {
            "time": None if bm["datetime"] is None else calendar.timegm(bm["datetime"].utctimetuple()),
            "shape": list(d.shape),
            "first_set": [int(d[e][0].sum()) for e in range(d.shape[0])],
            "first_weighted": [int((d[e][0] * np.arange(d.shape[2])).sum()) for e in range(d.shape[0])],
        }
    out[name] = r
with open(os.path.join(HERE, "maps_reference.json"), "w") as fh:
    json.dump(out, fh, indent=1, sort_keys=True)
    fh.write("\n")
