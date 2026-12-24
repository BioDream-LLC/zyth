"""Makes the GeoTIFF test files and their reference values (STATUS item 210).

Run with a Python that has NumPy, tifffile and imagecodecs: python make_geotiff.py
Writes tests/data/geotiff/*.tif (invented rasters, written by tifffile in the layouts GDAL
and the AWS elevation tiles use: tiles and strips, Deflate with predictors 2 and 3, PackBits,
none; both byte orders; integers and floats; one RGB) and geotiff_reference.zyth with the
values tifffile reads back from those files; and tests/data/normal.png, a normal tile of the
same invented land made as Tilezen's joerd makes the AWS `normal` tiles (normal.py: RGB
128 * (n + 1), alpha 255 - bisect_left(table, height)), with the normals and height bands
Pillow and NumPy read back from it.
"""
import bisect
from PIL import Image
import json, os
import numpy as np
import tifffile

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "data", "geotiff")
os.makedirs(OUT, exist_ok=True)
H, W = 29, 37
yy, xx = np.mgrid[0:H, 0:W].astype(np.float64)
land = 2400.0 * np.exp(-((xx - 25) ** 2 + (yy - 9) ** 2) / 40.0) - 180.0 * np.exp(-((xx - 8) ** 2 + (yy - 20) ** 2) / 20.0) + 3.1 * xx - 7.7 * yy

# EPSG:3857 tile 10/163/395's corner and pixel size (as the AWS tiles have), and EPSG:4326
geo3857 = [(33550, "d", 3, (152.87405657, 152.87405657, 0.0), False),
           (33922, "d", 6, (0.0, 0.0, 0.0, -13658341.491707431, 4578845.523881054, 0.0), False),
           (34735, "H", 16, (1, 1, 0, 3, 1024, 0, 1, 1, 1025, 0, 1, 1, 3072, 0, 1, 3857), False),
           (42113, "s", 0, "-32768", False)]
geo4326 = [(33550, "d", 3, (0.25, 0.25, 0.0), False),
           (33922, "d", 6, (0.0, 0.0, 0.0, -130.0, 55.0, 0.0), False),
           (34735, "H", 12, (1, 1, 0, 2, 1024, 0, 1, 2, 2048, 0, 1, 4326), False),
           (42113, "s", 0, "nan", False)]

i16 = np.round(land).astype(np.int16)
i16[3, 4] = -32768
f32 = (land / 7.0).astype(np.float32)
f32[0, 0] = np.nan
f32[1, 1] = np.float32(1e-40)  # a subnormal
f32[2, 2] = -0.0
files = {
    "int16_tiled_deflate_pred2": dict(data=i16, tile=(16, 16), compression="zlib", predictor=2, byteorder="<", extratags=geo3857),
    "float32_strips_deflate_pred3_be": dict(data=f32, rowsperstrip=7, compression="zlib", predictor=3, byteorder=">", extratags=geo4326),
    "uint16_packbits": dict(data=(np.round(land) + 500).astype(np.uint16), rowsperstrip=5, compression="packbits", byteorder="<"),
    "int32_strips_deflate_pred2_be": dict(data=(np.round(land * 1000)).astype(np.int32), rowsperstrip=10, compression="zlib", predictor=2, byteorder=">"),
    "float64_none": dict(data=(land / 3.0).astype(np.float64), rowsperstrip=29, byteorder="<"),
    "rgb8_none": dict(data=np.stack([(xx * 6) % 256, (yy * 8) % 256, (xx + yy) % 256], axis=2).astype(np.uint8), photometric="rgb", rowsperstrip=4, byteorder="<"),
}
ref = {}
for name, kw in files.items():
    data = kw.pop("data")
    bo = kw.pop("byteorder")
    tags = kw.pop("extratags", [])
    path = os.path.join(OUT, name + ".tif")
    with tifffile.TiffWriter(path, byteorder=bo) as tw:
        tw.write(data, extratags=tags, metadata=None, **kw)
    back = tifffile.imread(path).astype(np.float64)
    assert np.array_equal(back, data.astype(np.float64), equal_nan=True)
    vals = [None if np.isnan(v) else float(v) for v in back.ravel()]
    ref[name] = {"shape": list(back.shape), "values": vals}
# the normal tile: joerd's formulas (normal.py), pixel spacing 150 m
table = [-11000 + i * 1000 for i in range(11)] + [-100, -50, -20, -10, -1] + [20 * i for i in range(150)] + [3000 + 50 * i for i in range(60)] + [6000 + 100 * i for i in range(29)]
assert len(table) == 255
ygrad, xgrad = np.gradient(land, 2)
img = np.dstack((-xgrad / 150.0, ygrad / 150.0, np.ones((H, W))))
img = np.clip(128.0 * (img / np.sqrt(np.einsum("ijk,ijk->ij", img, img))[:, :, None] + 1.0), 0, 255)
alpha = np.vectorize(lambda h: 255 - bisect.bisect_left(table, h))(land).astype(np.uint8)
Image.fromarray(np.dstack((img.astype(np.uint8), alpha)), "RGBA").save(os.path.join(HERE, "data", "normal.png"))
px = np.asarray(Image.open(os.path.join(HERE, "data", "normal.png"))).astype(np.float64)
n = px[:, :, :3] / 128.0 - 1.0
n = n / np.sqrt((n * n).sum(axis=2))[:, :, None]
i = 255 - px[:, :, 3].astype(np.int64)
ext = [-np.inf] + table + [np.inf]
ref["normal"] = {"shape": [H, W], "normals": n.ravel().tolist(), "low": [float(ext[k]) for k in i.ravel()], "high": [float(ext[k + 1]) for k in i.ravel()],
                 "land": land.ravel().tolist()}
with open(os.path.join(HERE, "geotiff_reference.zyth"), "w") as f:
    f.write("// Made by make_geotiff.py from tifffile: do not edit.\n")
    f.write('pub const GEOTIFF: str = r"""' + json.dumps(ref, separators=(",", ":")).replace("-Infinity", "-1e999").replace("Infinity", "1e999") + '"""\n')
print({k: os.path.getsize(os.path.join(OUT, k + ".tif")) for k in files})
