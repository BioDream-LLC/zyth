"""Make tests/real_reference.zyth from the real forecast files in tests/real (item 148).

The files are single GRIB2 messages cut out of real model runs with HTTP byte ranges taken from
the producers' own index files (.idx for NOAA, .index for ECMWF), kept as they came:

- hrrr_cfnsf.grib2: NOAA HRRR, run 2026-12-12 00 UTC, analysis, CONUS 3 km Lambert conformal grid
  (template 3.30, 1799 x 1059), complex packing with spatial differencing (5.3). Public domain
  (US government work), from the NOAA Open Data Dissemination bucket noaa-hrrr-bdp-pds.
- nam_tmp50.grib2: NOAA NAM 12 km (grid 218, Lambert conformal, 614 x 428), run 2026-11-03 00 UTC,
  temperature at 50 hPa, packing 5.3. Public domain, from noaa-nam-pds (the last NAM run kept
  there; NOMADS no longer serves NAM).
- ecmwf_r10.grib2: ECMWF IFS open data, run 2026-12-12 00 UTC, 0.25 degree global grid (3.0,
  1440 x 721), relative humidity at 10 hPa, CCSDS packing (5.42). Copyright ECMWF, licensed
  under CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/); source: ECMWF open data,
  https://data.ecmwf.int/forecasts/. Not changed.

Each is read with ecCodes, which gives the reference, in the format of make_reference.py.
Run with a Python that has `eccodes` and `numpy`:  python make_real_reference.py
"""
import os
import numpy as np
import eccodes as ec
from make_reference import KEYS, num

HERE = os.path.dirname(os.path.abspath(__file__))
REAL = os.path.join(HERE, "real")


def main():
    out = ["// Made by make_real_reference.py from the real forecast files in real/ with ecCodes " + ec.codes_get_api_version() + ".",
           "// Each message: header keys, the values' sum, sum of squares, lowest, highest and every 997th value, and the",
           "// same for the points' latitudes and longitudes (every 9973rd point, with their sums).", "",
           "pub fn cases() -> any[] = ["]
    for name in sorted(os.listdir(REAL)):
        with open(os.path.join(REAL, name), "rb") as f:
            h = ec.codes_grib_new_from_file(f)
        rec = {"edition": ec.codes_get(h, "edition")}
        for k, key in KEYS:
            try:
                rec[k] = ec.codes_get(h, key.split(":")[0], ktype={"l": int, "d": float}.get(key.split(":")[1]) if ":" in key else None)
            except ec.KeyValueNotFoundError:
                pass
        if rec["grid_template"] == 30:
            for k in ("di", "dj"):
                rec.pop(k, None)
            rec["nx"] = ec.codes_get(h, "Nx")
            rec["ny"] = ec.codes_get(h, "Ny")
        for k in ("di", "dj", "ni"):
            if k in rec and (rec[k] == -1e100 or rec[k] == 2147483647):
                rec.pop(k)
        rec["level"] = ec.codes_get(h, "level")
        lats = ec.codes_get_double_array(h, "latitudes")
        lons = ec.codes_get_double_array(h, "longitudes") % 360.0
        rec["lat_sum"] = repr(float(np.sum(lats)))
        rec["lon_sum"] = repr(float(np.sum(lons)))
        rec["lats_some"] = "[" + ", ".join(repr(float(lats[i])) for i in range(0, len(lats), 9973)) + "]"
        rec["lons_some"] = "[" + ", ".join(repr(float(lons[i])) for i in range(0, len(lons), 9973)) + "]"
        v = ec.codes_get_double_array(h, "values")
        assert not ec.codes_get(h, "bitmapPresent")
        rec["sum"] = repr(float(v.sum()))
        rec["sum2"] = repr(float((v * v).sum()))
        rec["lo"] = repr(float(v.min()))
        rec["hi"] = repr(float(v.max()))
        rec["every997"] = "[" + ", ".join(repr(float(v[i])) for i in range(0, len(v), 997)) + "]"
        ec.codes_release(h)
        parts = ['"file": "%s"' % name]
        for k, val in rec.items():
            parts.append('"%s": %s' % (k, val if isinstance(val, str) else num(val)))
        out.append("    {" + ", ".join(parts) + "},")
    out.append("]")
    with open(os.path.join(HERE, "real_reference.zyth"), "w") as f:
        f.write("\n".join(out) + "\n")


if __name__ == "__main__":
    main()
