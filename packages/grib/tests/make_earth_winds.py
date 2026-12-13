"""Make tests/data/grid_winds.grib2 (u and v along the grid's x and y on Lambert, polar
stereographic and Mercator grids, the way HRRR and NAM write them) and earth_winds_reference.zyth
(the same winds turned to east and north).

The files are written with ecCodes (resolution and component flag bit 5 set). The reference does not use the grib
package's formula: for every point PROJ (pyproj) maps a step east along the parallel
(+-1e-4 degrees, from ecCodes' own `latitudes` and `longitudes`) into the projection's x and y,
which gives the direction of east in the grid; the projections are conformal, so north is a
quarter turn further. The grid wind (u along x, v along y) is then projected on those two
directions. ecCodes' decoded values are the inputs. Run with a Python that has eccodes,
numpy and pyproj:  python make_earth_winds.py
"""
import math, os
import numpy as np
import eccodes as ec
import pyproj

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")


def on_grid(template, keys, values, shape, cat_num, bits=16):
    h = ec.codes_grib_new_from_samples("GRIB2")
    ec.codes_set(h, "gridDefinitionTemplateNumber", template)
    ec.codes_set(h, "shapeOfTheEarth", shape)
    if shape == 1:
        ec.codes_set(h, "scaleFactorOfRadiusOfSphericalEarth", 1)
        ec.codes_set(h, "scaledValueOfRadiusOfSphericalEarth", 63712290)
    for k, val in keys:
        ec.codes_set(h, k, val)
    # resolution and component flags, bit 5 (value 8): u and v along the grid
    ec.codes_set(h, "resolutionAndComponentFlags", ec.codes_get(h, "resolutionAndComponentFlags") | 8)
    ec.codes_set(h, "dataDate", 20261212)
    ec.codes_set(h, "parameterCategory", 2)
    ec.codes_set(h, "parameterNumber", cat_num)
    ec.codes_set(h, "typeOfFirstFixedSurface", 103)
    ec.codes_set(h, "level", 10)
    ec.codes_set(h, "packingType", "grid_simple")
    ec.codes_set(h, "bitsPerValue", bits)
    ec.codes_set(h, "decimalScaleFactor", 2)
    ec.codes_set_values(h, values.reshape(-1))
    return h


def wind(ni, nj, k):
    u = np.array([[12.0 * math.sin(0.3 * i + k) + 3.0 * math.cos(0.2 * j) for i in range(ni)] for j in range(nj)])
    v = np.array([[-8.0 * math.cos(0.25 * j - k) + 2.0 * math.sin(0.4 * i) for i in range(ni)] for j in range(nj)])
    return u, v


EARTH = {6: {"R": 6371229.0}, 1: {"R": 6371229.0}, 5: {"ellps": "WGS84"}}

# name, template, keys, Earth shape, PROJ parameters of the grid
GRIDS = [
    # HRRR's CONUS Lambert (one standard parallel at 38.5 N, LoV 262.5), coarsened to 3 km x 120
    ("lambert_hrrr", 30, [("Nx", 15), ("Ny", 9), ("latitudeOfFirstGridPointInDegrees", 21.138123), ("longitudeOfFirstGridPointInDegrees", 237.280472),
                          ("LaDInDegrees", 38.5), ("LoVInDegrees", 262.5), ("DxInMetres", 360000.0), ("DyInMetres", 360000.0),
                          ("Latin1InDegrees", 38.5), ("Latin2InDegrees", 38.5), ("jScansPositively", 1)], 6,
     dict(proj="lcc", lat_1=38.5, lat_2=38.5, lat_0=38.5, lon_0=262.5)),
    # two standard parallels on WGS84
    ("lambert_wgs84", 30, [("Nx", 13), ("Ny", 11), ("latitudeOfFirstGridPointInDegrees", 22.0), ("longitudeOfFirstGridPointInDegrees", 245.0), ("LaDInDegrees", 39.0),
                           ("LoVInDegrees", 264.0), ("DxInMetres", 250000.0), ("DyInMetres", 250000.0), ("Latin1InDegrees", 33.0), ("Latin2InDegrees", 45.0), ("jScansPositively", 1)], 5,
     dict(proj="lcc", lat_1=33.0, lat_2=45.0, lat_0=33.0, lon_0=264.0)),
    # southern hemisphere cone (negative cone constant), over Australia
    ("lambert_south", 30, [("Nx", 12), ("Ny", 10), ("latitudeOfFirstGridPointInDegrees", -45.0), ("longitudeOfFirstGridPointInDegrees", 110.0), ("LaDInDegrees", -30.0),
                           ("LoVInDegrees", 135.0), ("DxInMetres", 300000.0), ("DyInMetres", 300000.0), ("Latin1InDegrees", -20.0), ("Latin2InDegrees", -40.0),
                           ("projectionCentreFlag", 128), ("jScansPositively", 1)], 6,
     dict(proj="lcc", lat_1=-20.0, lat_2=-40.0, lat_0=-20.0, lon_0=135.0)),
    # NCEP's north polar stereographic (true at 60 N, LoV 255)
    ("polar_north", 20, [("Nx", 11), ("Ny", 9), ("latitudeOfFirstGridPointInDegrees", 30.0), ("longitudeOfFirstGridPointInDegrees", 240.0), ("LaDInDegrees", 60.0),
                         ("orientationOfTheGridInDegrees", 255.0), ("DxInMetres", 400000.0), ("DyInMetres", 400000.0), ("jScansPositively", 1)], 6,
     dict(proj="stere", lat_0=90.0, lat_ts=60.0, lon_0=255.0)),
    # south polar stereographic (true at 71 S, LoV 0), around Antarctica
    ("polar_south", 20, [("Nx", 10), ("Ny", 8), ("latitudeOfFirstGridPointInDegrees", -45.0), ("longitudeOfFirstGridPointInDegrees", 120.0), ("LaDInDegrees", -71.0),
                         ("orientationOfTheGridInDegrees", 0.0), ("projectionCentreFlag", 128), ("DxInMetres", 500000.0), ("DyInMetres", 500000.0), ("jScansPositively", 1)], 1,
     dict(proj="stere", lat_0=-90.0, lat_ts=-71.0, lon_0=0.0)),
]


def make():
    os.makedirs(DATA, exist_ok=True)
    path = os.path.join(DATA, "grid_winds.grib2")
    with open(path, "wb") as f:
        for k, (name, tpl, keys, shape, _) in enumerate(GRIDS):
            ni = dict(keys)["Nx"]
            nj = dict(keys)["Ny"]
            u, v = wind(ni, nj, k)
            for h in (on_grid(tpl, keys, u, shape, 2), on_grid(tpl, keys, v, shape, 3)):
                ec.codes_write(h, f)
                ec.codes_release(h)
    out = []
    with open(path, "rb") as f:
        for name, tpl, keys, shape, params in GRIDS:
            hu = ec.codes_grib_new_from_file(f)
            hv = ec.codes_grib_new_from_file(f)
            assert ec.codes_get(hu, "resolutionAndComponentFlags") & 8
            u = ec.codes_get_double_array(hu, "values")
            v = ec.codes_get_double_array(hv, "values")
            lats = ec.codes_get_double_array(hu, "latitudes")
            lons = ec.codes_get_double_array(hu, "longitudes")
            p = pyproj.Proj(**params, **EARTH[shape])
            d = 1e-4
            x1, y1 = p(lons + d, lats)
            x0, y0 = p(lons - d, lats)
            a = np.arctan2(y1 - y0, x1 - x0)
            ue = u * np.cos(a) + v * np.sin(a)
            vn = -u * np.sin(a) + v * np.cos(a)
            # pyproj's meridian convergence, for the record (degrees, grid north from true north)
            conv = np.array(p.get_factors(lons, lats).meridian_convergence)
            print(f"{name}: {len(u)} points, angles {np.degrees(a).min():.3f} to {np.degrees(a).max():.3f} degrees, "
                  f"largest |angle - convergence| {np.abs((np.degrees(a) - conv + 180.0) % 360.0 - 180.0).max():.2e} degrees")
            out.append((name, ue, vn, np.degrees(a)))
            ec.codes_release(hu)
            ec.codes_release(hv)
    fmt = lambda xs: "[" + ", ".join(repr(float(x)) for x in xs) + "]"
    with open(os.path.join(HERE, "earth_winds_reference.zyth"), "w") as f:
        f.write("// Made by make_earth_winds.py: for each u/v pair in data/grid_winds.grib2, the winds turned to east\n")
        f.write("// and north (through PROJ's directions, not the grib package's formula) and the angles in degrees.\n")
        f.write("pub fn cases() -> any[] = [\n")
        for name, ue, vn, ang in out:
            f.write(f'    {{"name": "{name}", "u": {fmt(ue)}, "v": {fmt(vn)}, "angles": {fmt(ang)}}},\n')
        f.write("]\n")


if __name__ == "__main__":
    make()
