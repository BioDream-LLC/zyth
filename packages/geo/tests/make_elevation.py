"""Makes the elevation test pictures and their reference heights (STATUS item 210).

Run with a Python that has Pillow and NumPy: python make_elevation.py
Writes tests/data/terrarium.png and terrain_rgb.png (an invented 48 x 40 landscape: a
Gaussian mountain of 4,321.5 m, a basin 412.25 m below sea level, a slope) and
elevation_reference.zyth with the heights Pillow + NumPy read back from those files.
"""
import json, os
import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
H, W = 40, 48
yy, xx = np.mgrid[0:H, 0:W].astype(np.float64)
h = 4321.5 * np.exp(-((xx - 30) ** 2 + (yy - 12) ** 2) / 60.0) - 412.25 * np.exp(-((xx - 10) ** 2 + (yy - 30) ** 2) / 30.0) + 3.7 * xx - 1.3 * yy

def terrarium(h):
    v = np.clip(np.round((h + 32768.0) * 256.0), 0, 16777215).astype(np.int64)
    return np.stack([v >> 16, (v >> 8) & 255, v & 255], axis=2).astype(np.uint8)

def terrain_rgb(h):
    v = np.clip(np.round((h + 10000.0) * 10.0), 0, 16777215).astype(np.int64)
    return np.stack([v >> 16, (v >> 8) & 255, v & 255], axis=2).astype(np.uint8)

Image.fromarray(terrarium(h), "RGB").save(os.path.join(HERE, "data", "terrarium.png"))
Image.fromarray(terrain_rgb(h), "RGB").save(os.path.join(HERE, "data", "terrain_rgb.png"))

def back(name, enc):
    a = np.asarray(Image.open(os.path.join(HERE, "data", name)).convert("RGB")).astype(np.float64)
    r, g, b = a[:, :, 0], a[:, :, 1], a[:, :, 2]
    if enc == "terrarium":
        return r * 256 + g + b / 256 - 32768
    return (r * 65536 + g * 256 + b) * 0.1 - 10000

ref = {"width": W, "height": H, "invented": h.round(6).ravel().tolist(),
       "terrarium": back("terrarium.png", "terrarium").ravel().tolist(),
       "terrain_rgb": back("terrain_rgb.png", "terrain-rgb").ravel().tolist()}
with open(os.path.join(HERE, "elevation_reference.zyth"), "w") as f:
    f.write("// Made by make_elevation.py from Pillow and NumPy: do not edit.\n")
    f.write('pub const ELEVATION: str = r"""' + json.dumps(ref, separators=(",", ":")) + '"""\n')
print(h.max(), h.min())
