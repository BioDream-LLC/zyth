"""Make tests/data/rotated.grib2 (rotated latitude/longitude grids, template 3.1, written by ecCodes)
and rotated_regrid_reference.zyth for rotated_regrid_test.zyth:

- every point's latitude and longitude as ecCodes gives them (`latitudes`, `longitudes`);
- for the grid-relative u/v pairs, the winds turned to east and north through PROJ's own
  directions (ob_tran: a step east along the true parallel, mapped into rotated longitude and
  latitude), not the grib package's formula;
- fields regridded onto a latitude/longitude box: each target point mapped into the source
  grid by PROJ (lcc, stere, merc from ecCodes' own `projString`; ob_tran for rotated grids), then
  bilinear between the four grid points around it (NaN outside the grid).

ecCodes applies a rotated grid's `angleOfRotation` by taking it off every longitude (a turn about
the Earth's axis); PROJ's ob_tran with lon_0 = the south pole's longitude minus the angle gives
the same points, and that is what the reference uses. Run with a Python that has eccodes, numpy
and pyproj:  python make_rotated_regrid.py
"""
import math, os
import numpy as np
import eccodes as ec
import pyproj

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
R = 6371229.0

# name, Ni, Nj, first lat/lon, last lat/lon (rotated degrees), increments, scanning, south pole, angle
ROTATED = [
    # a COSMO/ICON-D2 style grid over Europe (south pole at 40 S, 10 E), rows south to north
    ("europe", 14, 11, -10.0, 340.0, 10.0, 6.0, 2.0, 2.0, 64, -40.0, 10.0, 0.0),
    # rows north to south (j scanning negatively, as many files), pole at 30 S, 195 E
    ("pacific", 12, 9, 8.0, 350.0, -8.0, 12.0, 2.0, 2.0, 0, -30.0, 195.0, 0.0),
    # an angle of rotation (rare in real files)
    ("turned", 8, 6, -5.0, 355.0, 5.0, 9.0, 2.0, 2.0, 64, -35.0, 20.0, 7.5),
]


def wind(ni, nj, k):
    u = np.array([[12.0 * math.sin(0.3 * i + k) + 3.0 * math.cos(0.2 * j) for i in range(ni)] for j in range(nj)])
    v = np.array([[-8.0 * math.cos(0.25 * j - k) + 2.0 * math.sin(0.4 * i) for i in range(ni)] for j in range(nj)])
    return u, v


def rotated_message(g, values, number):
    name, ni, nj, la1, lo1, la2, lo2, di, dj, scan, splat, splon, angle = g
    h = ec.codes_grib_new_from_samples("GRIB2")
    ec.codes_set(h, "gridDefinitionTemplateNumber", 1)
    ec.codes_set(h, "shapeOfTheEarth", 6)
    for k, v in [("Ni", ni), ("Nj", nj), ("latitudeOfFirstGridPointInDegrees", la1), ("longitudeOfFirstGridPointInDegrees", lo1),
                 ("latitudeOfLastGridPointInDegrees", la2), ("longitudeOfLastGridPointInDegrees", lo2),
                 ("iDirectionIncrementInDegrees", di), ("jDirectionIncrementInDegrees", dj), ("scanningMode", scan),
                 ("latitudeOfSouthernPoleInDegrees", splat), ("longitudeOfSouthernPoleInDegrees", splon), ("angleOfRotationInDegrees", angle)]:
        ec.codes_set(h, k, v)
    ec.codes_set(h, "resolutionAndComponentFlags", ec.codes_get(h, "resolutionAndComponentFlags") | 8)
    ec.codes_set(h, "dataDate", 20261222)
    ec.codes_set(h, "parameterCategory", 2)
    ec.codes_set(h, "parameterNumber", number)
    ec.codes_set(h, "typeOfFirstFixedSurface", 103)
    ec.codes_set(h, "level", 10)
    ec.codes_set(h, "packingType", "grid_simple")
    ec.codes_set(h, "bitsPerValue", 16)
    ec.codes_set(h, "decimalScaleFactor", 2)
    ec.codes_set_values(h, values.reshape(-1))
    return h


def ob_tran(splat, splon, angle):
    crs = pyproj.CRS.from_proj4(f"+proj=ob_tran +o_proj=longlat +o_lat_p={-splat} +o_lon_p=0 +lon_0={splon - angle} +R={R} +no_defs")
    return pyproj.Transformer.from_crs(pyproj.CRS.from_proj4(f"+proj=longlat +R={R} +no_defs"), crs, always_xy=True)


def bilinear(vals, fi, fj):
    nj, ni = vals.shape
    out = np.full(fi.shape, np.nan)
    ok = (fi >= 0) & (fi <= ni - 1) & (fj >= 0) & (fj <= nj - 1)
    i0 = np.clip(np.floor(fi), 0, ni - 2).astype(int)
    j0 = np.clip(np.floor(fj), 0, nj - 2).astype(int)
    a = fi - i0
    b = fj - j0
    i0c, j0c = np.where(ok, i0, 0), np.where(ok, j0, 0)
    v = (vals[j0c, i0c] * (1 - a) * (1 - b) + vals[j0c, i0c + 1] * a * (1 - b) + vals[j0c + 1, i0c] * (1 - a) * b + vals[j0c + 1, i0c + 1] * a * b)
    out[ok] = v[ok]
    return out


def target(box, ni, nj):
    w, s, e, n = box
    lats = np.array([s + (n - s) * j / (nj - 1) for j in range(nj)])
    lons = np.array([w + (e - w) * i / (ni - 1) for i in range(ni)])
    return np.meshgrid(lons, lats)


def fmt(xs):
    return "[" + ", ".join("NAN" if np.isnan(x) else repr(float(x)) for x in np.asarray(xs).reshape(-1)) + "]"


def main():
    path = os.path.join(DATA, "rotated.grib2")
    with open(path, "wb") as f:
        for k, g in enumerate(ROTATED):
            u, v = wind(g[1], g[2], k)
            for h in (rotated_message(g, u, 2), rotated_message(g, v, 3)):
                ec.codes_write(h, f)
                ec.codes_release(h)
    lines = ["// Made by make_rotated_regrid.py (ecCodes 2.50 and PROJ through pyproj): see there.",
             "const NAN: f64 = 0.0 / 0.0", ""]
    cases = []
    with open(path, "rb") as f:
        for g in ROTATED:
            name, ni, nj = g[0], g[1], g[2]
            hu = ec.codes_grib_new_from_file(f)
            hv = ec.codes_grib_new_from_file(f)
            u = ec.codes_get_double_array(hu, "values")
            v = ec.codes_get_double_array(hv, "values")
            lats = ec.codes_get_double_array(hu, "latitudes")
            lons = ec.codes_get_double_array(hu, "longitudes")
            t = ob_tran(g[10], g[11], g[12])
            d = 1e-4
            x1, y1 = t.transform(lons + d, lats)
            x0, y0 = t.transform(lons - d, lats)
            # rotated longitude/latitude are a conformal pair once x is scaled by cos(rotated latitude)
            yr = t.transform(lons, lats)[1]
            dx = ((x1 - x0 + 180.0) % 360.0 - 180.0) * np.cos(np.radians(yr))
            a = np.arctan2(y1 - y0, dx)
            ue = u * np.cos(a) + v * np.sin(a)
            vn = -u * np.sin(a) + v * np.cos(a)
            # the points against PROJ too (ecCodes' coordinates are the expected ones)
            gx, gy = t.transform(lons, lats)
            print(f"{name}: {len(u)} points, angles {np.degrees(a).min():.3f} to {np.degrees(a).max():.3f} degrees")
            # regrid the turned winds onto a box inside the rotated grid's cover
            mid = (nj // 2) * ni + ni // 2
            la_c, lo_c = float(lats[mid]), float((lons[mid] + 180) % 360 - 180)
            box = [lo_c - 6.0, la_c - 4.0, lo_c + 6.0, la_c + 4.0]
            tlo, tla = target(box, 9, 7)
            rx, ry = t.transform(tlo.reshape(-1), tla.reshape(-1))
            la1, lo1, di, dj = g[3], g[4], g[7], g[8]
            east = (g[9] & 128) == 0
            north = (g[9] & 64) != 0
            fi = (((rx - lo1) % 360.0) if east else ((lo1 - rx) % 360.0)) / di
            fj = (ry - la1) / dj if north else (la1 - ry) / dj
            ug = bilinear(ue.reshape(nj, ni), fi.reshape(tla.shape), fj.reshape(tla.shape))
            vg = bilinear(vn.reshape(nj, ni), fi.reshape(tla.shape), fj.reshape(tla.shape))
            cases.append(f"    {{ name: \"{name}\", lats: {fmt(lats)}, lons: {fmt(lons)}, ue: {fmt(ue)}, vn: {fmt(vn)}, angles: {fmt(np.degrees(a))}, rlons: {fmt(gx)}, rlats: {fmt(gy)}, box: {fmt(box)}, ru: {fmt(ug)}, rv: {fmt(vg)} }},")
            ec.codes_release(hu)
            ec.codes_release(hv)
    lines.append("pub fn rotated_cases() -> any[] = [")
    lines += cases
    lines.append("]")
    lines.append("")
    # regridding projected grids (earth-relative temperature files already in tests/data)
    reg = []
    for fn in ["lambert.grib2", "polar.grib2", "mercator.grib2"]:
        with open(os.path.join(DATA, fn), "rb") as f:
            k = 0
            while True:
                h = ec.codes_grib_new_from_file(f)
                if h is None:
                    break
                ni, nj = ec.codes_get(h, "Nx"), ec.codes_get(h, "Ny")
                vals = ec.codes_get_double_array(h, "values").reshape(nj, ni)
                p = pyproj.Proj(ec.codes_get(h, "projString"))
                x0, y0 = p(ec.codes_get(h, "longitudeOfFirstGridPointInDegrees"), ec.codes_get(h, "latitudeOfFirstGridPointInDegrees"))
                dxm, dym = ec.codes_get(h, "DxInMetres"), ec.codes_get(h, "DyInMetres")
                scan = ec.codes_get(h, "scanningMode")
                sx = dxm if (scan & 128) == 0 else -dxm
                sy = dym if (scan & 64) != 0 else -dym
                # a box over the middle of the grid's cover (some corners fall outside it)
                gla = ec.codes_get_double_array(h, "latitudes")
                glo = (ec.codes_get_double_array(h, "longitudes") + 180.0) % 360.0 - 180.0
                box = [float(np.round(np.percentile(glo, q), 1)) if i % 2 == 0 else float(np.round(np.percentile(gla, q), 1)) for i, q in enumerate([10, 10, 90, 90])]
                tlo, tla = target(box, 11, 8)
                x, y = p(tlo, tla)
                out = bilinear(vals, (x - x0) / sx, (y - y0) / sy)
                print(f"{fn} #{k}: {np.isnan(out).sum()} of {out.size} outside")
                reg.append(f"    {{ file: \"{fn}\", message: {k}, box: {fmt(box)}, ni: 11, nj: 8, values: {fmt(out)} }},")
                ec.codes_release(h)
                k += 1
    lines.append("pub fn regrid_cases() -> any[] = [")
    lines += reg
    lines.append("]")
    with open(os.path.join(HERE, "rotated_regrid_reference.zyth"), "w") as f:
        f.write("\n".join(lines) + "\n")


main()
