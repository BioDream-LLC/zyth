"""Writes tests/assets/made/lights.gltf, a small glTF file made for tests/gltf_ext.zyth (part of
this repository, no outside licence), everything embedded as data: URIs:

- a 4 x 4 square on the ground (y = 0, normals up) with two texture coordinate sets;
- one material with two textures of the same 4 x 4 checker image: the base colour texture
  through a NEAREST, clamping sampler, the emissive texture through a LINEAR, repeating one
  and a KHR_texture_transform (offset, rotation, scale) that also names texture coordinate set 1;
- KHR_lights_punctual: a point light (with a range), a spot light pointing down and a
  directional light, on nodes with translations and rotations;
- a perspective camera (with an aspect ratio and no far plane) and an orthographic one.

Run: python3 tests/ref/make_gltf_ext.py"""
import base64
import json
import math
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


def quat_axis(axis, angle):
    s = math.sin(angle / 2)
    return [axis[0] * s, axis[1] * s, axis[2] * s, math.cos(angle / 2)]


pos = [(-2.0, 0.0, -2.0), (2.0, 0.0, -2.0), (2.0, 0.0, 2.0), (-2.0, 0.0, 2.0)]
nrm = [(0.0, 1.0, 0.0)] * 4
uv0 = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
uv1 = [(0.0, 0.0), (2.0, 0.0), (2.0, 2.0), (0.0, 2.0)]
idx = [0, 2, 1, 0, 3, 2]
buf = b"".join(struct.pack("<3f", *p) for p in pos) + b"".join(struct.pack("<3f", *n) for n in nrm)
buf += b"".join(struct.pack("<2f", *t) for t in uv0) + b"".join(struct.pack("<2f", *t) for t in uv1)
off_idx = len(buf)
buf += struct.pack("<6H", *idx) + b"\x00\x00"
# a 4 x 4 checker: black and white texels
px = []
for y in range(4):
    for x in range(4):
        v = 255 if (x + y) % 2 == 0 else 0
        px += [v, v, v, 255]
image = png(4, 4, px)
doc = {
    "asset": {"version": "2.0", "generator": "scene3d tests/ref/make_gltf_ext.py"},
    "extensionsUsed": ["KHR_lights_punctual", "KHR_texture_transform"],
    "scene": 0,
    "scenes": [{"nodes": [0, 1, 2, 3, 4, 5]}],
    "nodes": [
        {"name": "ground", "mesh": 0},
        {"name": "point", "translation": [0.5, 1.0, 0.25], "extensions": {"KHR_lights_punctual": {"light": 0}}},
        # pointing down: -z turned to -y (a quarter turn about x)
        {"name": "spot", "translation": [-1.0, 2.0, 0.0], "rotation": quat_axis((1, 0, 0), -math.pi / 2), "extensions": {"KHR_lights_punctual": {"light": 1}}},
        {"name": "sun", "rotation": quat_axis((1, 0, 0), -math.pi / 3), "extensions": {"KHR_lights_punctual": {"light": 2}}},
        {"name": "eye", "translation": [0.0, 3.0, 5.0], "rotation": quat_axis((1, 0, 0), -0.5), "camera": 0},
        {"name": "map", "translation": [0.0, 10.0, 0.0], "rotation": quat_axis((1, 0, 0), -math.pi / 2), "camera": 1},
    ],
    "cameras": [
        {"name": "eye", "type": "perspective", "perspective": {"yfov": 0.7, "aspectRatio": 1.5, "znear": 0.1}},
        {"name": "map", "type": "orthographic", "orthographic": {"xmag": 2.5, "ymag": 2.0, "znear": 0.5, "zfar": 20.0}},
    ],
    "extensions": {"KHR_lights_punctual": {"lights": [
        {"name": "lamp", "type": "point", "color": [1.0, 0.5, 0.25], "intensity": 10.0, "range": 5.0},
        {"name": "torch", "type": "spot", "color": [0.2, 0.4, 1.0], "intensity": 20.0, "spot": {"innerConeAngle": 0.2, "outerConeAngle": 0.5}},
        {"name": "sky", "type": "directional", "color": [1.0, 1.0, 0.9], "intensity": 2.0},
    ]}},
    "meshes": [{"name": "ground", "primitives": [{"material": 0, "indices": 4, "attributes": {"POSITION": 0, "NORMAL": 1, "TEXCOORD_0": 2, "TEXCOORD_1": 3}}]}],
    "materials": [{
        "name": "two samplers",
        "pbrMetallicRoughness": {"baseColorTexture": {"index": 0}, "metallicFactor": 0.0, "roughnessFactor": 1.0},
        "emissiveFactor": [1.0, 1.0, 1.0],
        "emissiveTexture": {"index": 1, "extensions": {"KHR_texture_transform": {"offset": [0.25, -0.5], "rotation": 0.3, "scale": [2.0, 0.5], "texCoord": 1}}},
    }],
    "textures": [{"sampler": 0, "source": 0}, {"sampler": 1, "source": 0}],
    "samplers": [{"magFilter": 9728, "minFilter": 9728, "wrapS": 33071, "wrapT": 33071}, {"magFilter": 9729, "minFilter": 9729, "wrapS": 10497, "wrapT": 33648}],
    "images": [{"uri": uri(image, "image/png")}],
    "accessors": [
        {"bufferView": 0, "componentType": 5126, "count": 4, "type": "VEC3", "min": [-2, 0, -2], "max": [2, 0, 2]},
        {"bufferView": 1, "componentType": 5126, "count": 4, "type": "VEC3"},
        {"bufferView": 2, "componentType": 5126, "count": 4, "type": "VEC2"},
        {"bufferView": 3, "componentType": 5126, "count": 4, "type": "VEC2"},
        {"bufferView": 4, "componentType": 5123, "count": 6, "type": "SCALAR"},
    ],
    "bufferViews": [
        {"buffer": 0, "byteOffset": 0, "byteLength": 48},
        {"buffer": 0, "byteOffset": 48, "byteLength": 48},
        {"buffer": 0, "byteOffset": 96, "byteLength": 32},
        {"buffer": 0, "byteOffset": 128, "byteLength": 32},
        {"buffer": 0, "byteOffset": off_idx, "byteLength": 12},
    ],
    "buffers": [{"byteLength": len(buf), "uri": uri(buf)}],
}
here = os.path.dirname(os.path.abspath(__file__))
out = os.path.join(here, "..", "assets", "made")
os.makedirs(out, exist_ok=True)
with open(os.path.join(out, "lights.gltf"), "w") as f:
    json.dump(doc, f, indent=1)
print("wrote", os.path.normpath(os.path.join(out, "lights.gltf")))
