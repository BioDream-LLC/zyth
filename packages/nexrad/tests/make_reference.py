#!/usr/bin/env python3
"""Reference numbers for the nexrad package's tests (STATUS item 200), from MetPy's Level II
reader (metpy.io.Level2File, MetPy 1.7.1), field by field, written to reference.json.

    python3 make_reference.py [scratch-dir]     (needs metpy; run make_fixtures.py first)

For every file: the volume header, the VCP (message 5), the RDA status (message 2), and for
every sweep the radial count, elevation number, azimuths and elevations (sums, first, last),
and for every moment its gate count, first gate, gate spacing, word size, scale and offset,
how many gates hold a value, how many are below threshold (code 0) and range folded (code 1),
the sum, sum of squares, lowest and highest value, and every 1999th value of the sweep (19997th in the full volumes)
(radials one after another, NaN written as null). The full volumes in scratch-dir are
described too (the test reads them with ZYTH_TEST_NOAA=1), and the real-time chunks of
KATX volume 370 joined into one file.
"""
import json
import math
import os
import sys

import numpy as np
from metpy.io import Level2File

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
SCRATCH = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "../../../target/scratch/nexrad")


def num(x):
    x = float(x)
    return None if math.isnan(x) else x


def describe(path, chunks=None, every=1999):
    if chunks:
        import io
        f = Level2File(io.BytesIO(b"".join(open(c, "rb").read() for c in chunks)))
    else:
        f = Level2File(path)
    vh = f.vol_hdr
    out = {
        "version": vh.version.decode(), "volume": vh.vol_num.decode(), "date": vh.date, "time_ms": vh.time_ms,
        "site": vh.stid.decode(errors="replace"), "sweeps": [],
    }
    if getattr(f, "vcp_info", None):
        v = f.vcp_info
        out["vcp"] = {"number": v.num, "pattern_type": v.pattern_type, "cuts": v.num_el_cuts, "version": v.vcp_version,
                      "elevations": [e.el_angle for e in v.els], "waveforms": [e.waveform for e in v.els],
                      "az_rates": [e.az_rate for e in v.els], "ref_thresh": [e.ref_thresh for e in v.els],
                      "surv_prf": [e.surv_prf_num for e in v.els], "pulse_counts": [e.surv_pulse_count for e in v.els]}
    if f.rda_status:
        s = f.rda_status[0]
        out["status"] = {"vcp": s.vcp_num, "build": s.rda_build, "avg_tx_pwr": s.avg_tx_pwr,
                         "ref_calib_cor": s.ref_calib_cor}
    for k, sw in enumerate(f.sweeps):
        if not sw:
            continue
        first = sw[0]
        if isinstance(first, tuple) and hasattr(first, "moments"):
            hdrs = [r.header for r in sw]
            moms = [r.moments for r in sw]
            kind = 31
        else:
            hdrs = [r[0] for r in sw]
            moms = [r[1] for r in sw]
            kind = 1
        az = np.array([h.az_angle for h in hdrs], dtype=np.float64)
        el = np.array([h.el_angle for h in hdrs], dtype=np.float64)
        d = {"index": k, "message": kind, "radials": len(sw), "el_num": hdrs[0].el_num,
             "az_sum": float(az.sum()), "az_first": float(az[0]), "az_last": float(az[-1]),
             "el_sum": float(el.sum()), "el_first": float(el[0]), "time_first": hdrs[0].time_ms,
             "time_last": hdrs[-1].time_ms, "moments": {}}
        if kind == 31:
            vc = sw[0].vol_consts
            if vc is not None:
                d["lat"], d["lon"], d["site_amsl"], d["feedhorn"], d["vcp"] = vc.lat, vc.lon, vc.site_amsl, vc.feedhorn_agl, vc.vcp
            rc = sw[0].radial_consts
            if rc is not None:
                d["nyquist"], d["unamb_range"] = rc.nyq_vel, rc.unamb_range
        names = sorted(set(n for m in moms for n in m))
        for n in names:
            rows = [m.get(n) for m in moms]
            h = next(r[0] for r in rows if r is not None)
            gates = max(r[0].num_gates for r in rows if r is not None)
            a = np.full((len(rows), gates), np.nan)
            for i, r in enumerate(rows):
                if r is not None:
                    a[i, :len(r[1])] = r[1]
            flat = a.reshape(-1)
            ok = ~np.isnan(flat)
            m = {"gates": gates, "first": float(h.first_gate), "spacing": float(h.gate_width),
                 "scale": float(h.scale), "offset": float(h.offset), "radials": sum(r is not None for r in rows),
                 "count": int(ok.sum()), "sum": float(flat[ok].sum()), "sum2": float((flat[ok] ** 2).sum()),
                 "lo": num(flat[ok].min()) if ok.any() else None, "hi": num(flat[ok].max()) if ok.any() else None,
                 "every": every, "values": [num(x) for x in flat[::every]]}
            if kind == 31:
                m["word"] = h.data_size
            d["moments"][n.decode() if isinstance(n, bytes) else n] = m
        out["sweeps"].append(d)
    return out


def main():
    ref = {}
    for name in ["katx_part.ar2v", "klgx_part.ar2v", "ktlx_2025.ar2v", "ktlx_1999.gz"]:
        ref[name] = describe(os.path.join(DATA, name))
    ref["katx_chunks_4"] = describe(None, chunks=[os.path.join(DATA, n) for n in
                                                  ["katx_chunk_001_S", "katx_chunk_002_I", "katx_chunk_003_I", "katx_chunk_004_I"]])
    full = {}
    for name in ["KATX20261221_001245_V06", "KLGX20261221_000932_V06", "KATX20261220_002100_V06"]:
        p = os.path.join(SCRATCH, name)
        if os.path.exists(p):
            full[name] = describe(p, every=19997)
    cdir = os.path.join(SCRATCH, "chunks")
    if os.path.isdir(cdir):
        full["KATX_370_chunks"] = describe(None, chunks=[os.path.join(cdir, n) for n in sorted(os.listdir(cdir))], every=19997)
    with open(os.path.join(HERE, "reference.json"), "w") as f:
        json.dump(ref, f, separators=(",", ":"))
    with open(os.path.join(HERE, "reference_full.json"), "w") as f:
        json.dump(full, f, separators=(",", ":"))
    for k, v in list(ref.items()) + list(full.items()):
        print(k, v["site"], len(v["sweeps"]), "sweeps", sum(s["radials"] for s in v["sweeps"]), "radials",
              v.get("vcp", {}).get("number"))


if __name__ == "__main__":
    main()
