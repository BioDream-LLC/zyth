#!/usr/bin/env python3
"""Reference values of message 18, RDA adaptation data (STATUS item 200), from MetPy 1.7.1's
Level2File (`rda`), written to adaptation_reference.json: every numeric field (floats as
Python floats, exact), every text field (NULs and trailing spaces taken off) and each VCP it
holds (number, cuts, each cut's elevation and waveform).

    python3 make_adaptation_reference.py        (needs metpy)
"""
import json
import os

from metpy.io import Level2File

HERE = os.path.dirname(os.path.abspath(__file__))
out = {}
for name in ["katx_chunk_001_S", "katx_part.ar2v", "klgx_part.ar2v", "ktlx_2025.ar2v", "ktlx_1999.gz"]:
    f = Level2File(os.path.join(HERE, "data", name))
    rda = getattr(f, "rda", None)
    if rda is None:
        out[name] = None
        continue
    values, texts, vcps = {}, {}, {}
    for k, v in rda.items():
        if isinstance(v, bytes):
            texts[k] = v.replace(b"\0", b"").decode("latin-1").rstrip()
        elif isinstance(v, (int, float)):
            values[k] = float(v)
        else:
            vcps[k] = {"number": v.num, "cuts": len(v.els), "elevations": [e.el_angle for e in v.els], "waveforms": [int(e.waveform) if not isinstance(e.waveform, str) else e.waveform for e in v.els]}
    out[name] = {"values": values, "texts": texts, "vcps": vcps}
json.dump(out, open(os.path.join(HERE, "adaptation_reference.json"), "w"), indent=0, sort_keys=True)
print({k: (None if v is None else (len(v["values"]), len(v["texts"]), sorted(v["vcps"]))) for k, v in out.items()})
