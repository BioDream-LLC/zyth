"""Writes tests/assets/made/checker.gltf, a small glTF file made for tests/gltf.zyth (part of
this repository, no outside licence). Everything is embedded as data: URIs:

- a square from (-1, -1) to (1, 1) at z = 0, as a triangle strip (mode 5), whose positions
  are given as zeros plus a sparse accessor that fills in all four corners;
- texture coordinates quantized to normalized u8 (KHR_mesh_quantization);
- an unlit material (KHR_materials_unlit) with a 2 x 2 PNG texture sampled nearest: red top
  left, green top right, blue bottom left, white bottom right;
- a node with a translation, rotation and scale, child of a node with a matrix.

Run: python3 tests/ref/make_gltf.py"""
import base64
import json
import os
import struct
import zlib


def png(w, h, rgba):
    raw = b"".join(b"\x00" + bytes(rgba[y * w * 4:(y + 1) * w * 4]) for y in range(h))

    def chunk(t, d):
        return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xFFFFFFFF)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 6, 0, 0, 0)) + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b"")


def uri(b, mime="application/octet-stream"):
    return "data:%s;base64,%s" % (mime, base64.b64encode(b).decode())


# strip order: bottom left, bottom right, top left, top right
corners = [(-1.0, -1.0, 0.0), (1.0, -1.0, 0.0), (-1.0, 1.0, 0.0), (1.0, 1.0, 0.0)]
zeros = b"\x00" * (4 * 12)
sparse_idx = struct.pack("<4H", 0, 1, 2, 3)
sparse_val = b"".join(struct.pack("<3f", *c) for c in corners)
normals = b"".join(struct.pack("<3f", 0.0, 0.0, 1.0) for _ in corners)
# u8 normalized (with 4-byte alignment: 2 bytes then 2 of padding per vertex, stride 4)
uvs = b"".join(struct.pack("<2B2x", u, v) for (u, v) in [(0, 255), (255, 255), (0, 0), (255, 0)])
buf = zeros + sparse_idx + sparse_val + normals + uvs
off_idx = len(zeros)
off_val = off_idx + 8
off_nrm = off_val + len(sparse_val)
off_uv = off_nrm + len(normals)
image = png(2, 2, [255, 0, 0, 255, 0, 255, 0, 255, 0, 0, 255, 255, 255, 255, 255, 255])
doc = {
    "asset": {"version": "2.0", "generator": "scene3d tests/ref/make_gltf.py"},
    "extensionsUsed": ["KHR_materials_unlit", "KHR_mesh_quantization"],
    "extensionsRequired": ["KHR_mesh_quantization"],
    "scene": 0,
    "scenes": [{"nodes": [0]}],
    "nodes": [
        {"name": "holder", "matrix": [2, 0, 0, 0, 0, 2, 0, 0, 0, 0, 2, 0, 0, 0, -1, 1], "children": [1]},
        {"name": "square", "mesh": 0, "translation": [0.25, 0, 0], "rotation": [0, 0, 0, 1], "scale": [0.5, 0.5, 1]},
    ],
    "meshes": [{"name": "square", "primitives": [{"mode": 5, "material": 0, "attributes": {"POSITION": 0, "NORMAL": 1, "TEXCOORD_0": 2}}]}],
    "materials": [{"name": "checker", "pbrMetallicRoughness": {"baseColorTexture": {"index": 0}, "metallicFactor": 0.0}, "extensions": {"KHR_materials_unlit": {}}}],
    "textures": [{"sampler": 0, "source": 0}],
    "samplers": [{"magFilter": 9728, "minFilter": 9728, "wrapS": 33071, "wrapT": 33071}],
    "images": [{"uri": uri(image, "image/png")}],
    "accessors": [
        {"bufferView": 0, "componentType": 5126, "count": 4, "type": "VEC3", "min": [-1, -1, 0], "max": [1, 1, 0],
         "sparse": {"count": 4, "indices": {"bufferView": 1, "componentType": 5123}, "values": {"bufferView": 2}}},
        {"bufferView": 3, "componentType": 5126, "count": 4, "type": "VEC3"},
        {"bufferView": 4, "componentType": 5121, "normalized": True, "count": 4, "type": "VEC2"},
    ],
    "bufferViews": [
        {"buffer": 0, "byteOffset": 0, "byteLength": len(zeros)},
        {"buffer": 0, "byteOffset": off_idx, "byteLength": 8},
        {"buffer": 0, "byteOffset": off_val, "byteLength": len(sparse_val)},
        {"buffer": 0, "byteOffset": off_nrm, "byteLength": len(normals)},
        {"buffer": 0, "byteOffset": off_uv, "byteLength": len(uvs), "byteStride": 4},
    ],
    "buffers": [{"byteLength": len(buf), "uri": uri(buf)}],
}
here = os.path.dirname(os.path.abspath(__file__))
out = os.path.join(here, "..", "assets", "made")
os.makedirs(out, exist_ok=True)
with open(os.path.join(out, "checker.gltf"), "w") as f:
    json.dump(doc, f, indent=1)
print("wrote", os.path.normpath(os.path.join(out, "checker.gltf")))
