"""Make the GRIB2 test files in tests/data and the reference numbers in tests/reference.zyth.

Most files are written with ecCodes (ECMWF's GRIB library, Apache 2.0) from its own GRIB2 sample,
with made-up fields. Two are real NOAA GFS analyses (public domain, US government work), fetched
from NOMADS on 2026-12-05 and kept as they came (not made here): gfs_wind850_1p00.grib2 (u and v at
850 hPa, global 1 degree, complex packing with spatial differencing, template 5.3, as NCEP writes
it) and gfs_north_america_1p00.grib2 (a part cut out by the NOMADS filter, which re-packs it with
simple packing). Every file is then read back with ecCodes, which gives the reference: the header
keys and the decoded values. Run with a Python that has `eccodes` and `numpy`
(pip install eccodes numpy):  python make_reference.py
"""
import math, os
import numpy as np
import eccodes as ec

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")


def field(ni, nj, f):
    return np.array([[f(i, j) for i in range(ni)] for j in range(nj)], dtype=float)


def message(values, ni, nj, lat1, lon1, lat2, lon2, packing="grid_simple", bits=12, decimal=0, scan=0,
            cat=0, num=0, level_type=1, level=0, missing=None, step=0, date=20261204, time=1200, order=0):
    h = ec.codes_grib_new_from_samples("regular_ll_sfc_grib2")
    ec.codes_set(h, "Ni", ni)
    ec.codes_set(h, "Nj", nj)
    ec.codes_set(h, "scanningMode", scan)
    ec.codes_set(h, "latitudeOfFirstGridPointInDegrees", lat1)
    ec.codes_set(h, "longitudeOfFirstGridPointInDegrees", lon1)
    ec.codes_set(h, "latitudeOfLastGridPointInDegrees", lat2)
    ec.codes_set(h, "longitudeOfLastGridPointInDegrees", lon2)
    ec.codes_set(h, "iDirectionIncrementInDegrees", abs(lon2 - lon1) / (ni - 1))
    ec.codes_set(h, "jDirectionIncrementInDegrees", abs(lat2 - lat1) / (nj - 1))
    ec.codes_set(h, "dataDate", date)
    ec.codes_set(h, "dataTime", time)
    ec.codes_set(h, "parameterCategory", cat)
    ec.codes_set(h, "parameterNumber", num)
    ec.codes_set(h, "typeOfFirstFixedSurface", level_type)
    if level_type == 100:
        ec.codes_set(h, "scaleFactorOfFirstFixedSurface", 0)
        ec.codes_set(h, "scaledValueOfFirstFixedSurface", level)
    elif level_type == 103:
        ec.codes_set(h, "scaleFactorOfFirstFixedSurface", 0)
        ec.codes_set(h, "scaledValueOfFirstFixedSurface", level)
    ec.codes_set(h, "forecastTime", step)
    v = values.reshape(-1).copy()
    if missing is not None:
        ec.codes_set(h, "bitmapPresent", 1)
        ec.codes_set(h, "missingValue", 9999.0)
        v[missing] = 9999.0
    ec.codes_set(h, "packingType", packing)
    if order:
        ec.codes_set(h, "orderOfSpatialDifferencing", order)
    if packing != "grid_ieee":
        ec.codes_set(h, "bitsPerValue", bits)
        ec.codes_set(h, "decimalScaleFactor", decimal)
    ec.codes_set_values(h, v)
    return h


def write(name, handles):
    with open(os.path.join(DATA, name), "wb") as f:
        for h in handles:
            ec.codes_write(h, f)
            ec.codes_release(h)


def make():
    os.makedirs(DATA, exist_ok=True)
    # temperature-like, 12 bits, one decimal kept
    t = field(10, 8, lambda i, j: 250.0 + 6.3 * math.sin(i * 0.7) + 4.1 * j + 0.01 * i * j)
    write("simple12.grib2", [message(t, 10, 8, 60.0, 0.0, 39.0, 27.0, bits=12, decimal=1)])
    # a constant field: no bits at all
    write("constant.grib2", [message(np.full((5, 4), 287.5), 4, 5, 10.0, 20.0, 6.0, 23.0, bits=0)])
    # missing values (a bitmap), 16 bits
    p = field(9, 7, lambda i, j: 101325.0 + 120.0 * math.cos(i * 0.5 + j * 0.3) - 37.0 * j)
    write("bitmap16.grib2", [message(p, 9, 7, 50.0, -10.0, 44.0, -2.0, bits=16, cat=3, num=1, level_type=101, missing=[0, 5, 6, 30, 62])])
    # odd widths that straddle bytes, negative numbers, two decimals, lon across 0
    w = field(11, 6, lambda i, j: -23.17 + 4.9 * i - 3.3 * j + 0.25 * math.sin(i * j))
    write("odd_widths.grib2", [message(w, 11, 6, 40.0, -5.0, 35.0, 5.0, bits=b, decimal=0, cat=2, num=2, level_type=100, level=85000) for b in (1, 7, 13, 23, 31)])
    # u and v at 850 hPa, rows from the south (scanning mode 64), a +6 h forecast
    u = field(12, 9, lambda i, j: 15.0 * math.cos((j - 4) * 0.35) + 0.1 * i)
    v = field(12, 9, lambda i, j: 5.0 * math.sin(i * 0.5) - 0.2 * j)
    write("wind850.grib2", [message(u, 12, 9, 20.0, 230.0, 36.0, 252.0, bits=14, decimal=2, scan=64, cat=2, num=2, level_type=100, level=85000, step=6),
                            message(v, 12, 9, 20.0, 230.0, 36.0, 252.0, bits=14, decimal=2, scan=64, cat=2, num=3, level_type=100, level=85000, step=6)])
    # IEEE floats (template 5.4)
    q = field(6, 4, lambda i, j: 1.0e-3 * (i + 1) / (j + 3) - 0.5)
    write("ieee.grib2", [message(q, 6, 4, 10.0, 10.0, 7.0, 15.0, packing="grid_ieee", cat=1, num=0)])
    # complex packing and spatial differencing (templates 5.2 and 5.3)
    c = field(20, 15, lambda i, j: 280.0 + 10.0 * math.sin(i * 0.3) * math.cos(j * 0.2) + 0.05 * i * j)
    write("complex.grib2", [message(c, 20, 15, 45.0, 0.0, 31.0, 19.0, packing="grid_complex", bits=12, decimal=1)])
    write("complex_sd.grib2", [message(c, 20, 15, 45.0, 0.0, 31.0, 19.0, packing="grid_complex_spatial_differencing", bits=12, decimal=1, order=1)])
    write("complex_sd2.grib2", [message(c, 20, 15, 45.0, 0.0, 31.0, 19.0, packing="grid_complex_spatial_differencing", bits=12, decimal=1, order=2),
                                message(c, 20, 15, 45.0, 0.0, 31.0, 19.0, packing="grid_complex_spatial_differencing", bits=16, decimal=2, order=2, missing=[3, 4, 5, 100, 299])])
    # a global 2.5 degree wind field (u, v at 10 m): a jet stream with waves, 16 bits
    lats = [90.0 - 2.5 * j for j in range(73)]
    lons = [2.5 * i for i in range(144)]
    gu = np.array([[30.0 * math.exp(-((la - 45.0) / 12.0) ** 2) + 25.0 * math.exp(-((la + 50.0) / 10.0) ** 2) - 6.0 * math.cos(math.radians(la)) ** 2 + 8.0 * math.sin(math.radians(4 * lo)) * math.exp(-((abs(la) - 45.0) / 15.0) ** 2) for lo in lons] for la in lats])
    gv = np.array([[10.0 * math.cos(math.radians(4 * lo + 30)) * math.exp(-((abs(la) - 45.0) / 15.0) ** 2) + 2.0 * math.sin(math.radians(la * 3)) for lo in lons] for la in lats])
    write("global_wind.grib2", [message(gu, 144, 73, 90.0, 0.0, -90.0, 357.5, bits=16, decimal=1, cat=2, num=2, level_type=103, level=10),
                                message(gv, 144, 73, 90.0, 0.0, -90.0, 357.5, bits=16, decimal=1, cat=2, num=3, level_type=103, level=10)])



# ------------------------------------------------------------------ gap-wind (2026-12-06): more
# packing (JPEG 2000, PNG, CCSDS), grids (Mercator, polar stereographic, Lambert, Gaussian) and
# GRIB edition 1, all written by ecCodes and read back by it as above. Run `--more-only` to write
# just these files (the ones above are left as they are).

def packed(values, ni, nj, packing, bits, decimal=1, missing=None, sample="regular_ll_sfc_grib2"):
    h = ec.codes_grib_new_from_samples(sample)
    ec.codes_set(h, "Ni", ni)
    ec.codes_set(h, "Nj", nj)
    ec.codes_set(h, "latitudeOfFirstGridPointInDegrees", 60.0)
    ec.codes_set(h, "longitudeOfFirstGridPointInDegrees", 10.0)
    ec.codes_set(h, "latitudeOfLastGridPointInDegrees", 60.0 - (nj - 1) * 0.5)
    ec.codes_set(h, "longitudeOfLastGridPointInDegrees", 10.0 + (ni - 1) * 0.5)
    ec.codes_set(h, "iDirectionIncrementInDegrees", 0.5)
    ec.codes_set(h, "jDirectionIncrementInDegrees", 0.5)
    ec.codes_set(h, "dataDate", 20261206)
    v = values.reshape(-1).copy()
    if missing is not None:
        ec.codes_set(h, "bitmapPresent", 1)
        ec.codes_set(h, "missingValue", 9999.0)
        v[missing] = 9999.0
    ec.codes_set(h, "packingType", packing)
    ec.codes_set(h, "bitsPerValue", bits)
    ec.codes_set(h, "decimalScaleFactor", decimal)
    ec.codes_set_values(h, v)
    return h


def on_grid(template, keys, values, shape=6, bits=12):
    """A GRIB2 message on grid template 3.<template> with the given geography keys (shape 1: a
    sphere of radius 6,370,000 m given in the file)."""
    h = ec.codes_grib_new_from_samples("GRIB2")
    ec.codes_set(h, "gridDefinitionTemplateNumber", template)
    ec.codes_set(h, "shapeOfTheEarth", shape)
    if shape == 1:
        ec.codes_set(h, "scaleFactorOfRadiusOfSphericalEarth", 1)
        ec.codes_set(h, "scaledValueOfRadiusOfSphericalEarth", 63700000)
    for k, val in keys:
        ec.codes_set(h, k, val)
    ec.codes_set(h, "dataDate", 20261206)
    ec.codes_set(h, "packingType", "grid_simple")
    ec.codes_set(h, "bitsPerValue", bits)
    ec.codes_set(h, "decimalScaleFactor", 1)
    ec.codes_set_values(h, values.reshape(-1))
    return h


def make_more():
    os.makedirs(DATA, exist_ok=True)
    f = field(23, 17, lambda i, j: 280.0 + 9.0 * math.sin(i * 0.4) * math.cos(j * 0.3) + 0.3 * i - 0.2 * j)
    big = field(23, 17, lambda i, j: 1000.0 * math.sin(i * 0.37 + j * 0.11) + 3.0 * i * j)
    holes = [0, 1, 40, 41, 42, 200, 390]
    # JPEG 2000 (5.40): lossless, as ecCodes writes it by default (OpenJPEG)
    write("jpeg2000.grib2", [packed(f, 23, 17, "grid_jpeg", b, decimal=d) for (b, d) in ((1, 0), (8, 1), (12, 1), (17, 3), (24, 4))]
          + [packed(big, 23, 17, "grid_jpeg", 16, decimal=1), packed(f, 23, 17, "grid_jpeg", 12, missing=holes),
             # (ecCodes picks the bits for JPEG 2000 from the range: these give 22 and 24)
             packed(big, 23, 17, "grid_jpeg", 24, decimal=3), packed(big * 5.0, 23, 17, "grid_jpeg", 24, decimal=3)])
    # PNG (5.41): grey 1/2/4/8/16-bit images, RGB for 24 bits, RGBA for 32
    # (ecCodes' PNG writer cannot write 16 bits and more for images as small as 23 x 17)
    f64 = field(64, 40, lambda i, j: 280.0 + 9.0 * math.sin(i * 0.2) * math.cos(j * 0.3) + 0.3 * i - 0.2 * j)
    write("png.grib2", [packed(f64, 64, 40, "grid_png", b, decimal=d) for (b, d) in ((1, 0), (2, 0), (4, 0), (8, 1), (12, 1), (16, 2), (24, 4), (32, 6))]
          + [packed(f, 23, 17, "grid_png", 12, missing=holes)])
    # CCSDS (5.42), libaec's adaptive entropy coding with ecCodes' default flags
    write("ccsds.grib2", [packed(f, 23, 17, "grid_ccsds", b, decimal=d) for (b, d) in ((1, 0), (8, 1), (12, 1), (16, 2), (20, 3), (24, 4), (32, 6))]
          + [packed(big, 23, 17, "grid_ccsds", 16, decimal=1), packed(f, 23, 17, "grid_ccsds", 12, missing=holes)])
    # projected grids: values do not matter here, the coordinates do
    g = lambda ni, nj: field(ni, nj, lambda i, j: 10.0 * i + j)
    import pyproj
    def merc_last(lat1, lon1, lad, di, dj, ni, nj, sphere):
        crs = pyproj.Proj(proj="merc", lat_ts=lad, lon_0=0, **({"R": 6371229.0} if sphere else {"ellps": "WGS84"}))
        x, y = crs(lon1, lat1)
        lon2, lat2 = crs(x + di * (ni - 1), y + dj * (nj - 1), inverse=True)
        return lat2, lon2 % 360.0
    msgs = []
    for (shape, sphere, lad, lat1, lon1) in ((6, True, 0.0, -10.0, 100.0), (5, False, 20.0, 15.0, 250.0)):
        lat2, lon2 = merc_last(lat1, lon1, lad, 150000.0, 120000.0, 12, 9, sphere)
        msgs.append(on_grid(10, [("Ni", 12), ("Nj", 9), ("latitudeOfFirstGridPointInDegrees", lat1), ("longitudeOfFirstGridPointInDegrees", lon1),
                                 ("LaDInDegrees", lad), ("latitudeOfLastGridPointInDegrees", round(lat2, 6)), ("longitudeOfLastGridPointInDegrees", round(lon2, 6)),
                                 ("DiInMetres", 150000.0), ("DjInMetres", 120000.0), ("jScansPositively", 1)], g(12, 9), shape=shape))
    write("mercator.grib2", msgs)
    # (ecCodes computes polar stereographic coordinates on a sphere only)
    write("polar.grib2", [
        on_grid(20, [("Nx", 11), ("Ny", 9), ("latitudeOfFirstGridPointInDegrees", 30.0), ("longitudeOfFirstGridPointInDegrees", 240.0), ("LaDInDegrees", 60.0),
                     ("orientationOfTheGridInDegrees", 255.0), ("DxInMetres", 400000.0), ("DyInMetres", 400000.0), ("jScansPositively", 1)], g(11, 9), shape=6),
        on_grid(20, [("Nx", 10), ("Ny", 8), ("latitudeOfFirstGridPointInDegrees", -45.0), ("longitudeOfFirstGridPointInDegrees", 120.0), ("LaDInDegrees", -71.0),
                     ("orientationOfTheGridInDegrees", 0.0), ("projectionCentreFlag", 128), ("DxInMetres", 500000.0), ("DyInMetres", 500000.0), ("jScansPositively", 1)], g(10, 8), shape=1),
    ])
    write("lambert.grib2", [
        # one standard parallel, NCEP's 25 N (as its CONUS grids), on NCEP's sphere
        on_grid(30, [("Nx", 15), ("Ny", 10), ("latitudeOfFirstGridPointInDegrees", 12.19), ("longitudeOfFirstGridPointInDegrees", 226.541), ("LaDInDegrees", 25.0),
                     ("LoVInDegrees", 265.0), ("DxInMetres", 300000.0), ("DyInMetres", 300000.0), ("Latin1InDegrees", 25.0), ("Latin2InDegrees", 25.0), ("jScansPositively", 1)], g(15, 10), shape=6),
        # two standard parallels on WGS84
        on_grid(30, [("Nx", 13), ("Ny", 11), ("latitudeOfFirstGridPointInDegrees", 22.0), ("longitudeOfFirstGridPointInDegrees", 245.0), ("LaDInDegrees", 39.0),
                     ("LoVInDegrees", 264.0), ("DxInMetres", 250000.0), ("DyInMetres", 250000.0), ("Latin1InDegrees", 33.0), ("Latin2InDegrees", 45.0), ("jScansPositively", 1)], g(13, 11), shape=5),
    ])
    # Rows from the north (scanning mode 0). ecCodes 2.50 computes Lambert coordinates going north
    # from the first point whatever the scanning mode says, so for this file the reference
    # coordinates come from PROJ (pyproj) stepping south as WMO's scanning mode 0 means; see
    # PROJ_FILES below.
    write("lambert_down_proj.grib2", [
        on_grid(30, [("Nx", 13), ("Ny", 11), ("latitudeOfFirstGridPointInDegrees", 52.0), ("longitudeOfFirstGridPointInDegrees", 245.0), ("LaDInDegrees", 39.0),
                     ("LoVInDegrees", 264.0), ("DxInMetres", 250000.0), ("DyInMetres", 250000.0), ("Latin1InDegrees", 33.0), ("Latin2InDegrees", 45.0), ("jScansPositively", 0)], g(13, 11), shape=5),
    ])
    # Gaussian grids (3.40): regular N32 and reduced N32, ecCodes' own samples
    gg = []
    for sample in ("regular_gg_pl_grib2", "reduced_gg_pl_32_grib2"):
        h = ec.codes_grib_new_from_samples(sample)
        lats = ec.codes_get_double_array(h, "latitudes")
        lons = ec.codes_get_double_array(h, "longitudes")
        ec.codes_set(h, "dataDate", 20261206)
        ec.codes_set(h, "packingType", "grid_simple")
        ec.codes_set(h, "bitsPerValue", 14)
        ec.codes_set(h, "decimalScaleFactor", 2)
        ec.codes_set_values(h, np.array([15.0 * math.cos(math.radians(la)) + 3.0 * math.sin(math.radians(2 * lo)) for la, lo in zip(lats, lons)]))
        gg.append(h)
    write("gaussian.grib2", gg)
    # GRIB edition 1: NCEP-style table 2 parameters, grid-point simple packing, IBM floats
    def grib1(sample, values, param, level_type, level, bits, decimal, keys=(), missing=None):
        h = ec.codes_grib_new_from_samples(sample)
        ec.codes_set(h, "centre", 7)
        ec.codes_set(h, "table2Version", 2)
        for k, val in keys:
            ec.codes_set(h, k, val)
        ec.codes_set(h, "indicatorOfParameter", param)
        ec.codes_set(h, "indicatorOfTypeOfLevel", level_type)
        ec.codes_set(h, "level", level)
        ec.codes_set(h, "dataDate", 20261206)
        ec.codes_set(h, "dataTime", 600)
        v = values.reshape(-1).copy()
        if missing is not None:
            ec.codes_set(h, "bitmapPresent", 1)
            ec.codes_set(h, "missingValue", 9999.0)
            v[missing] = 9999.0
        ec.codes_set(h, "bitsPerValue", bits)
        ec.codes_set(h, "decimalScaleFactor", decimal)
        ec.codes_set_values(h, v)
        return h
    ll = [("Ni", 16), ("Nj", 11), ("latitudeOfFirstGridPointInDegrees", 60.0), ("longitudeOfFirstGridPointInDegrees", -20.0),
          ("latitudeOfLastGridPointInDegrees", 40.0), ("longitudeOfLastGridPointInDegrees", 10.0), ("iDirectionIncrementInDegrees", 2.0), ("jDirectionIncrementInDegrees", 2.0)]
    u1 = field(16, 11, lambda i, j: 12.0 * math.cos(j * 0.4) + 0.5 * i - 3.0)
    v1 = field(16, 11, lambda i, j: 6.0 * math.sin(i * 0.3) - 0.4 * j)
    t1 = field(16, 11, lambda i, j: 270.0 + 0.8 * i - 1.5 * j)
    write("grib1_latlon.grib1", [grib1("GRIB1", u1, 33, 100, 850, 12, 1, ll), grib1("GRIB1", v1, 34, 100, 850, 12, 1, ll),
                                 grib1("GRIB1", t1, 11, 105, 2, 16, 2, ll, missing=[0, 17, 175]), grib1("GRIB1", t1 * 0.0 + 5.0, 11, 1, 0, 0, 0, ll)])
    out = []
    for sample, bits in (("regular_gg_pl_grib1", 12), ("reduced_gg_pl_32_grib1", 12)):
        h = ec.codes_grib_new_from_samples(sample)
        lats = ec.codes_get_double_array(h, "latitudes")
        lons = ec.codes_get_double_array(h, "longitudes")
        vals = np.array([20.0 * math.cos(math.radians(la)) + 2.0 * math.sin(math.radians(lo)) for la, lo in zip(lats, lons)])
        ec.codes_release(h)
        out.append(grib1(sample, vals, 33, 100, 500, bits, 1))
    # projected grids in edition 1 (on its sphere of 6,367,470 m)
    lat2, lon2 = (None, None)
    import pyproj
    crs = pyproj.Proj(proj="merc", lat_ts=22.5, lon_0=0, R=6367470.0)
    x, y = crs(110.0, 5.0)
    lon2, lat2 = crs(x + 90000.0 * 13, y + 80000.0 * 9, inverse=True)
    out.append(grib1("GRIB1", g(14, 10), 34, 100, 500, 12, 1, [("dataRepresentationType", 1), ("Ni", 14), ("Nj", 10), ("latitudeOfFirstGridPointInDegrees", 5.0),
                     ("longitudeOfFirstGridPointInDegrees", 110.0), ("latitudeOfLastGridPointInDegrees", round(lat2, 3)), ("longitudeOfLastGridPointInDegrees", round(lon2, 3)),
                     ("LaDInDegrees", 22.5), ("DiInMetres", 90000.0), ("DjInMetres", 80000.0), ("jScansPositively", 1)]))
    out.append(grib1("polar_stereographic_pl_grib1", g(16, 31), 11, 100, 500, 12, 1, [("Nx", 16), ("Ny", 31), ("latitudeOfFirstGridPointInDegrees", 25.0),
                     ("longitudeOfFirstGridPointInDegrees", 230.0), ("orientationOfTheGridInDegrees", 255.0), ("DxInMetres", 250000.0), ("DyInMetres", 200000.0), ("jScansPositively", 1)]))
    out.append(grib1("GRIB1", g(12, 9), 11, 100, 500, 12, 1, [("dataRepresentationType", 3), ("Nx", 12), ("Ny", 9), ("latitudeOfFirstGridPointInDegrees", 20.0),
                     ("longitudeOfFirstGridPointInDegrees", 235.0), ("LoVInDegrees", 262.5), ("DxInMetres", 320000.0), ("DyInMetres", 320000.0),
                     ("Latin1InDegrees", 30.0), ("Latin2InDegrees", 60.0), ("jScansPositively", 1)]))
    write("grib1_grids.grib1", out)
    # NCEP's GFS writes GRIB2 with grid 3.0; real GRIB2 Lambert output (HRRR, NAM) is too big to
    # keep here, so these grids are ecCodes-made only.


def lambert_down():
    import pyproj
    p = pyproj.Proj(proj="lcc", lat_1=33.0, lat_2=45.0, lat_0=33.0, lon_0=264.0 - 360.0, ellps="WGS84")
    x0, y0 = p(245.0 - 360.0, 52.0)
    lats, lons = [], []
    for j in range(11):
        for i in range(13):
            lo, la = p(x0 + 250000.0 * i, y0 - 250000.0 * j, inverse=True)
            lats.append(la)
            lons.append(lo % 360.0)
    return lats, lons


PROJ_FILES = {"lambert_down_proj.grib2": lambert_down}


KEYS = [("discipline", "discipline"), ("centre", "centre:l"), ("year", "year"), ("month", "month"), ("day", "day"), ("hour", "hour"),
        ("minute", "minute"), ("grid_template", "gridDefinitionTemplateNumber"), ("ni", "Ni"), ("nj", "Nj"), ("scan", "scanningMode"),
        ("lat1", "latitudeOfFirstGridPointInDegrees"), ("lon1", "longitudeOfFirstGridPointInDegrees"),
        ("lat2", "latitudeOfLastGridPointInDegrees"), ("lon2", "longitudeOfLastGridPointInDegrees"),
        ("di", "iDirectionIncrementInDegrees"), ("dj", "jDirectionIncrementInDegrees"),
        ("product_template", "productDefinitionTemplateNumber"), ("category", "parameterCategory"), ("number", "parameterNumber"),
        ("level_type", "typeOfFirstFixedSurface:l"), ("level", "level:d"), ("forecast_time", "forecastTime"),
        ("packing_template", "dataRepresentationTemplateNumber"), ("bits", "bitsPerValue"), ("points", "numberOfDataPoints"),
        ("values_count", "numberOfValues"), ("missing", "numberOfMissing")]


def num(x):
    if isinstance(x, float):
        if math.isnan(x):
            return "nan"
        return repr(x)
    return str(x)


def reference():
    out = ["// Made by make_reference.py from the files in data/ with ecCodes " + ec.codes_get_api_version() + " (the reference decoder).",
           "// Each message: header keys, then the decoded values (missing ones NaN) or, for big grids, their sum, sum of squares,",
           "// lowest and highest, and every 97th value; the same for the points' latitudes and longitudes.", "", "pub fn nan() -> f64 = 0.0 / 0.0", "", "pub fn cases() -> any[] = ["]
    for name in sorted(os.listdir(DATA)):
        msgs = []
        with open(os.path.join(DATA, name), "rb") as f:
            while True:
                h = ec.codes_grib_new_from_file(f)
                if h is None:
                    break
                rec = {"edition": ec.codes_get(h, "edition")}
                for k, key in KEYS:
                    try:
                        rec[k] = ec.codes_get(h, key.split(":")[0], ktype={"l": int, "d": float}.get(key.split(":")[1]) if ":" in key else None)
                    except ec.KeyValueNotFoundError:
                        pass
                if rec["edition"] == 1:
                    # (edition 1 has no template numbers: its grid type, named as GRIB2's templates)
                    rec["grid_template"] = {0: 0, 4: 40, 1: 10, 3: 30, 5: 20}[ec.codes_get(h, "dataRepresentationType")]
                    rec["param1"] = ec.codes_get(h, "indicatorOfParameter", ktype=int)
                    rec["level_type1"] = ec.codes_get(h, "indicatorOfTypeOfLevel", ktype=int)
                    for k in ("product_template", "packing_template", "category", "number", "level_type"):
                        rec.pop(k, None)
                if rec["grid_template"] in (10, 20, 30):
                    for k in ("di", "dj"):
                        rec.pop(k, None)
                for k in ("di", "dj", "ni"):
                    # (missing: a reduced grid has no Ni and no Di)
                    if k in rec and (rec[k] == -1e100 or rec[k] == 2147483647):
                        rec.pop(k)
                # where every point is (ecCodes' latitudes and longitudes, or PROJ's)
                if name in PROJ_FILES:
                    lats, lons = PROJ_FILES[name]()
                else:
                    lats = ec.codes_get_double_array(h, "latitudes")
                    lons = ec.codes_get_double_array(h, "longitudes")
                if len(lats) <= 400:
                    rec["lats"] = "[" + ", ".join(repr(float(x)) for x in lats) + "]"
                    rec["lons"] = "[" + ", ".join(repr(float(x)) for x in lons) + "]"
                else:
                    rec["lat_sum"] = repr(float(np.sum(lats)))
                    rec["lon_sum"] = repr(float(np.sum(lons)))
                    rec["lats97"] = "[" + ", ".join(repr(float(lats[i])) for i in range(0, len(lats), 97)) + "]"
                    rec["lons97"] = "[" + ", ".join(repr(float(lons[i])) for i in range(0, len(lons), 97)) + "]"
                vals = ec.codes_get_double_array(h, "values")
                miss = ec.codes_get(h, "missingValue") if ec.codes_get(h, "bitmapPresent") else None
                v = [float("nan") if (miss is not None and x == miss) else float(x) for x in vals]
                if name == "level" and False:
                    pass
                rec["level"] = ec.codes_get(h, "level")
                a = np.array([x for x in v if not math.isnan(x)])
                if len(v) <= 400:
                    rec["values"] = "[" + ", ".join("nan()" if math.isnan(x) else repr(x) for x in v) + "]"
                else:
                    rec["sum"] = repr(float(a.sum()))
                    rec["sum2"] = repr(float((a * a).sum()))
                    rec["lo"] = repr(float(a.min()))
                    rec["hi"] = repr(float(a.max()))
                    rec["every97"] = "[" + ", ".join(repr(v[i]) for i in range(0, len(v), 97)) + "]"
                msgs.append(rec)
                ec.codes_release(h)
        out.append('    {"file": "%s", "messages": [' % name)
        for r in msgs:
            parts = []
            for k, val in r.items():
                parts.append('"%s": %s' % (k, val if isinstance(val, str) and val.startswith("[") or k in ("sum", "sum2", "lo", "hi", "lat_sum", "lon_sum") else num(val)))
            out.append("        {" + ", ".join(parts) + "},")
        out.append("    ]},")
    out.append("]")
    with open(os.path.join(HERE, "reference.zyth"), "w") as f:
        f.write("\n".join(out) + "\n")


if __name__ == "__main__":
    import sys
    if "--more-only" in sys.argv:
        make_more()
    elif "--reference-only" not in sys.argv:
        make()
        make_more()
    reference()
