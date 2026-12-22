"""Makes the PMTiles test archives and their reference readings (STATUS item 209).

Run with a Python that has pmtiles 3.8, mapbox-vector-tile 2.3 and Pillow:
    python make_pmtiles.py
Writes tests/data/vector.pmtiles, raster.pmtiles and leaves.pmtiles (all invented tiles,
written by the `pmtiles` package's Writer) and pmtiles_reference.zyth: each archive's header
as the package reads it, its metadata, and every tile (or a sample) with its CRC-32.
If tests/data/zyth_written.pmtiles exists (geo.pmtiles.build's output, written by
pmtiles_test.zyth), it is read here too and the reading goes into the reference.
"""
import gzip
import io
import json
import os
import random
import zlib

import mapbox_vector_tile
from PIL import Image
from pmtiles.reader import Reader, MemorySource, all_tiles
from pmtiles.tile import zxy_to_tileid, tileid_to_zxy, Compression, TileType
from pmtiles.writer import Writer

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")


def header_json(h):
    out = {}
    for k, v in h.items():
        out[k] = v.name.lower() if hasattr(v, "name") else v
    return out


def write(name, tiles, header, metadata):
    """tiles: [(z, x, y, bytes as stored)] in any order."""
    path = os.path.join(DATA, name)
    with open(path, "wb") as f:
        w = Writer(f)
        for z, x, y, b in sorted(tiles, key=lambda t: zxy_to_tileid(t[0], t[1], t[2])):
            w.write_tile(zxy_to_tileid(z, x, y), b)
        w.finalize(header, metadata)
    return path


def reading(path, sample=None, absent=()):
    buf = open(path, "rb").read()
    src = MemorySource(buf)
    r = Reader(src)
    h = r.header()
    tiles = [(z, x, y, zlib.crc32(b), len(b)) for (z, x, y), b in all_tiles(src)]
    picked = tiles if sample is None else random.Random(7).sample(tiles, sample)
    out = {
        "header": header_json(h),
        "metadata": r.metadata(),
        "count": len(tiles),
        "crc_sum": sum(t[3] for t in tiles),
        "tiles": [{"z": z, "x": x, "y": y, "crc": c, "len": n} for z, x, y, c, n in picked],
        "absent": [list(a) for a in absent if r.get(*a) is None],
    }
    # tile ids both ways
    out["ids"] = [{"z": z, "x": x, "y": y, "id": zxy_to_tileid(z, x, y)} for z, x, y, _, _ in picked[:60]]
    return out


random.seed(20261222)
ref = {}

# 1. vector tiles, gzip-compressed, z0 to z3 over an invented island
vt = []
for z in range(4):
    n = 1 << z
    for x in range(n):
        for y in range(n):
            if z == 3 and (x + y) % 3 == 0:
                continue
            layers = [
                {"name": "water", "features": [{"geometry": "POLYGON ((0 0, 4096 0, 4096 4096, 0 4096, 0 0), (1000 1000, 1000 2000, 2000 2000, 2000 1000, 1000 1000))", "properties": {"kind": "ocean", "z": z}}]},
                {"name": "places", "features": [{"geometry": f"POINT ({100 + 37 * x} {200 + 41 * y})", "properties": {"name": f"Isle {z}-{x}-{y}", "rank": x + y}, "id": 1 + x * n + y}]},
            ]
            raw = mapbox_vector_tile.encode(layers, default_options={"y_coord_down": True})
            vt.append((z, x, y, gzip.compress(raw, mtime=0)))
h = {"tile_type": TileType.MVT, "tile_compression": Compression.GZIP, "min_lon_e7": -1800000000, "min_lat_e7": -850511287, "max_lon_e7": 1800000000, "max_lat_e7": 850511287, "center_zoom": 1, "center_lon_e7": 0, "center_lat_e7": 0}
p = write("vector.pmtiles", vt, h, {"name": "invented island", "vector_layers": [{"id": "water"}, {"id": "places"}]})
ref["vector"] = reading(p, absent=[(3, 0, 0), (4, 1, 1), (3, 3, 0)])

# 2. raster tiles (PNG), stored as they are; four identical sea tiles make a run
rt = []
for z in range(3):
    n = 1 << z
    for x in range(n):
        for y in range(n):
            if z == 2 and y >= 2:
                col = (20, 60, 160)
            else:
                col = (40 * x + 30, 50 * y + 20, 10 * z + 5)
            im = Image.new("RGB", (64, 64), col)
            for i in range(64):
                im.putpixel((i, i), (255, 255, 255))
            b = io.BytesIO()
            im.save(b, "PNG")
            rt.append((z, x, y, b.getvalue()))
h = {"tile_type": TileType.PNG, "tile_compression": Compression.NONE, "min_lon_e7": -1800000000, "min_lat_e7": -850511287, "max_lon_e7": 1800000000, "max_lat_e7": 850511287, "center_zoom": 0, "center_lon_e7": 0, "center_lat_e7": 0}
p = write("raster.pmtiles", rt, h, {"name": "invented colours"})
ref["raster"] = reading(p, absent=[(3, 0, 0)])

# 3. many small tiles scattered over z12 to z14: the root directory does not fit 16 KiB, so
# the archive has leaf directories; runs of identical tiles here and there
lt = {}
for _ in range(6000):
    z = random.choice([12, 13, 14])
    n = 1 << z
    x = random.randrange(n)
    y = random.randrange(n)
    lt[(z, x, y)] = bytes(random.randrange(256) for _ in range(random.randrange(1, 9)))
same = b"\x01\x02\x03"
for x in range(100, 140):
    lt[(12, x, 7)] = same
tiles = [(z, x, y, b) for (z, x, y), b in lt.items()]
h = {"tile_type": TileType.UNKNOWN, "tile_compression": Compression.NONE, "min_lon_e7": -1800000000, "min_lat_e7": -850511287, "max_lon_e7": 1800000000, "max_lat_e7": 850511287, "center_zoom": 12, "center_lon_e7": 0, "center_lat_e7": 0}
p = write("leaves.pmtiles", tiles, h, {"name": "scattered"})
ref["leaves"] = reading(p, sample=400, absent=[(12, 0, 4095), (14, 1, 1)])
assert ref["leaves"]["header"]["leaf_directory_length"] > 0

# tile ids at the edges of zooms
ref["edge_ids"] = []
for z in [0, 1, 2, 5, 12, 20, 26]:
    n = 1 << z
    for x, y in [(0, 0), (n - 1, 0), (0, n - 1), (n - 1, n - 1), (n // 3, n // 5)]:
        i = zxy_to_tileid(z, x, y)
        assert tileid_to_zxy(i) == (z, x, y)
        ref["edge_ids"].append({"z": z, "x": x, "y": y, "id": i})

zw = os.path.join(DATA, "zyth_written.pmtiles")
if os.path.exists(zw):
    ref["zyth_written"] = reading(zw)

with open(os.path.join(HERE, "pmtiles_reference.zyth"), "w") as f:
    f.write("// Made by make_pmtiles.py from the pmtiles Python package 3.8: do not edit.\n")
    f.write('pub const PMTILES: str = r"""' + json.dumps(ref, separators=(",", ":")) + '"""\n')
print({k: (v["count"] if isinstance(v, dict) else len(v)) for k, v in ref.items()})
