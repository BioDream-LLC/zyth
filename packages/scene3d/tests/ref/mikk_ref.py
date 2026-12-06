"""Reference tangents for tests/tangents.zyth from the original MikkTSpace: Morten Mikkelsen's
mikktspace.c (zlib licence; github.com/mmikk/MikkTSpace at commit 3e895b49, fetched into a
temporary folder and checked by its SHA-256), compiled with tests/ref/mikk_harness.c.

It also writes tests/assets/made/seams.gltf, a UV sphere made here whose texture coordinates
wrap round (a seam) and are mirrored on one half (the tangent frame flips there), so that
MikkTSpace gives some vertices two tangents.

Meshes: Khronos's Avocado (glTF, CC0-1.0) and the made sphere. Writes
tests/ref/mikk_reference.json: for each mesh, the tangent of every triangle corner.
Run: python3 tests/ref/mikk_ref.py  (needs a C compiler, `cc`, and network access)"""
import base64
import hashlib
import json
import math
import os
import struct
import subprocess
import tempfile
import urllib.request

COMMIT = "3e895b49d05ea07e4c2133156cfa94369e19e409"
FILES = {
    "mikktspace.c": "de87e74107df766ce68108801262bd8d53899414236b59810509a8fc2a51e288",
    "mikktspace.h": "17fc433894f24c73753d548086cc4d8c5c0379f4a6edfb98b5da243e4f0bc3d0",
}
here = os.path.dirname(os.path.abspath(__file__))
assets = os.path.join(here, "..", "assets")


def seam_sphere():
    rings, segs = 12, 16
    pos, nor, uv = [], [], []
    for i in range(rings + 1):
        th = math.pi * i / rings
        for j in range(segs + 1):
            ph = 2 * math.pi * j / segs
            p = (math.sin(th) * math.cos(ph), math.cos(th), math.sin(th) * math.sin(ph))
            pos += p
            nor += p
            u = j / segs
            # the second half mirrored: u runs back from 1 to 0 there
            uv += [u * 2 if u <= 0.5 else (1 - u) * 2, i / rings]
    ix = []
    for i in range(rings):
        for j in range(segs):
            a = i * (segs + 1) + j
            b = a + segs + 1
            ix += [a, a + 1, b, a + 1, b + 1, b]
    buf = struct.pack("<%df" % len(pos), *pos) + struct.pack("<%df" % len(nor), *nor) + struct.pack("<%df" % len(uv), *uv)
    off = len(buf)
    buf += struct.pack("<%dH" % len(ix), *ix)
    n = len(pos) // 3
    doc = {
        "asset": {"version": "2.0", "generator": "scene3d tests/ref/mikk_ref.py"},
        "scenes": [{"nodes": [0]}], "scene": 0, "nodes": [{"mesh": 0}],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0, "NORMAL": 1, "TEXCOORD_0": 2}, "indices": 3, "material": 0}]}],
        "materials": [{"normalTexture": {"index": 0}}],
        "textures": [{"source": 0}],
        "images": [{"uri": "data:image/png;base64," + base64.b64encode(flat_normal_png()).decode()}],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": n, "type": "VEC3", "min": [-1, -1, -1], "max": [1, 1, 1]},
            {"bufferView": 1, "componentType": 5126, "count": n, "type": "VEC3"},
            {"bufferView": 2, "componentType": 5126, "count": n, "type": "VEC2"},
            {"bufferView": 3, "componentType": 5123, "count": len(ix), "type": "SCALAR"},
        ],
        "bufferViews": [
            {"buffer": 0, "byteOffset": 0, "byteLength": n * 12},
            {"buffer": 0, "byteOffset": n * 12, "byteLength": n * 12},
            {"buffer": 0, "byteOffset": n * 24, "byteLength": n * 8},
            {"buffer": 0, "byteOffset": off, "byteLength": len(ix) * 2},
        ],
        "buffers": [{"byteLength": len(buf), "uri": "data:application/octet-stream;base64," + base64.b64encode(buf).decode()}],
    }
    with open(os.path.join(assets, "made", "seams.gltf"), "w") as f:
        json.dump(doc, f, indent=1)
    return pos, nor, uv, ix


def flat_normal_png():
    import zlib
    raw = b"\x00" + bytes([128, 128, 255, 255])

    def chunk(t, d):
        return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xFFFFFFFF)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", 1, 1, 8, 6, 0, 0, 0)) + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b"")


def avocado():
    d = json.load(open(os.path.join(assets, "khronos/Avocado/glTF/Avocado.gltf")))
    b = open(os.path.join(assets, "khronos/Avocado/glTF/Avocado.bin"), "rb").read()

    def acc(i):
        a = d["accessors"][i]
        bv = d["bufferViews"][a["bufferView"]]
        n = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}[a["type"]]
        fmt = {5126: "f", 5123: "H", 5125: "I"}[a["componentType"]]
        size = struct.calcsize(fmt)
        stride = bv.get("byteStride", n * size)
        o = bv.get("byteOffset", 0) + a.get("byteOffset", 0)
        out = []
        for k in range(a["count"]):
            out += struct.unpack_from("<" + fmt * n, b, o + k * stride)
        return out
    pr = d["meshes"][0]["primitives"][0]
    at = pr["attributes"]
    return acc(at["POSITION"]), acc(at["NORMAL"]), acc(at["TEXCOORD_0"]), acc(pr["indices"])


def main():
    tmp = tempfile.mkdtemp()
    for name, sha in FILES.items():
        data = urllib.request.urlopen("https://raw.githubusercontent.com/mmikk/MikkTSpace/%s/%s" % (COMMIT, name)).read()
        assert hashlib.sha256(data).hexdigest() == sha, name
        open(os.path.join(tmp, name), "wb").write(data)
    exe = os.path.join(tmp, "mikk")
    subprocess.run(["cc", "-O2", "-o", exe, os.path.join(here, "mikk_harness.c"), os.path.join(tmp, "mikktspace.c"), "-I", tmp, "-lm"], check=True)
    out = {}
    for name, (p, n, uv, ix) in [("Avocado", avocado()), ("seams", seam_sphere())]:
        nv = len(p) // 3
        src = os.path.join(tmp, "in.bin")
        dst = os.path.join(tmp, "out.bin")
        with open(src, "wb") as f:
            f.write(struct.pack("<II", nv, len(ix)) + struct.pack("<%df" % (nv * 3), *p) + struct.pack("<%df" % (nv * 3), *n) + struct.pack("<%df" % (nv * 2), *uv) + struct.pack("<%dI" % len(ix), *ix))
        subprocess.run([exe, src, dst], check=True)
        t = struct.unpack("<%df" % (len(ix) * 4), open(dst, "rb").read())
        out[name] = [round(x, 6) for x in t]
    with open(os.path.join(here, "mikk_reference.json"), "w") as f:
        json.dump(out, f)
    print("wrote tests/ref/mikk_reference.json and tests/assets/made/seams.gltf")


main()
