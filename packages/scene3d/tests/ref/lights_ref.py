"""Reference colours for the punctual lights of tests/gltf_ext.zyth (KHR_lights_punctual): the
sphere of tests/ref/pbr_ref.py (radius 1 at the origin, seen from (0, 0, 3), vertical field of
view 0.9, 64 x 64 pixels, white plastic: base colour 1, metallic 0, roughness 0.5), with no sun
and no environment, lit by

- a point light at (1.2, 1.5, 2.0), colour (1, 0.8, 0.6), intensity 8 candela, range 6;
- a spot light at (-1.5, 0.5, 2.5) aimed at the origin, colour (0.6, 0.8, 1), 15 candela,
  inner cone 0.15, outer cone 0.35 radians, no range.

Each pixel's ray is traced to the exact sphere and shaded with glTF 2.0's BRDF (appendix B), the
light falling off as KHR_lights_punctual says: intensity / d^2, times the range window
max(min(1 - (d / range)^4, 1), 0) when a range is given, and for the spot the smooth cone
factor t^2, t = clamp((cos(angle) - cos(outer)) / (cos(inner) - cos(outer)), 0, 1).
Written from the specifications, not from the shader. Run: python3 tests/ref/lights_ref.py"""
import math

W = H = 64
FOV = 0.9
BASE, METAL, ROUGH = (1.0, 1.0, 1.0), 0.0, 0.5
POINT = ((1.2, 1.5, 2.0), (1.0, 0.8, 0.6), 8.0, 6.0)
SPOT_AT = (-1.5, 0.5, 2.5)
SPOT = (SPOT_AT, (0.6, 0.8, 1.0), 15.0, 0.15, 0.35)
PIXELS = [(32, 32), (40, 22), (44, 30), (22, 36), (18, 30), (28, 44), (36, 14), (24, 24), (48, 36), (14, 40)]


def norm(v):
    n = math.sqrt(sum(x * x for x in v))
    return tuple(x / n for x in v)


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def brdf(n, v, l):
    nl = dot(n, l)
    if nl <= 0:
        return (0.0, 0.0, 0.0)
    nv = max(dot(n, v), 1e-4)
    hv = norm(tuple(l[i] + v[i] for i in range(3)))
    vh = max(dot(v, hv), 0.0)
    nh = max(dot(n, hv), 0.0)
    a = ROUGH * ROUGH
    a2 = a * a
    dd = a2 / (math.pi * (nh * nh * (a2 - 1) + 1) ** 2)
    vis = 0.5 / (nl * math.sqrt(nv * nv * (1 - a2) + a2) + nv * math.sqrt(nl * nl * (1 - a2) + a2))
    out = []
    for k in range(3):
        f0 = 0.04 + (BASE[k] - 0.04) * METAL
        cdiff = BASE[k] * (1 - METAL)
        f = f0 + (1 - f0) * (1 - vh) ** 5
        out.append(((1 - f) * cdiff / math.pi + f * dd * vis) * nl)
    return tuple(out)


def shade(px, py):
    t = math.tan(FOV / 2)
    d = norm((((px + 0.5) / W * 2 - 1) * t, (1 - (py + 0.5) / H * 2) * t, -1.0))
    o = (0.0, 0.0, 3.0)
    b = dot(o, d)
    h = b * b - (dot(o, o) - 1.0)
    if h < 0:
        return None
    s = -b - math.sqrt(h)
    p = tuple(o[i] + d[i] * s for i in range(3))
    n = norm(p)
    v = tuple(-x for x in d)
    out = [0.0, 0.0, 0.0]
    # point light
    at, col, inten, rng = POINT
    to = tuple(at[i] - p[i] for i in range(3))
    d2 = dot(to, to)
    win = max(min(1 - (math.sqrt(d2) / rng) ** 4, 1), 0)
    f = brdf(n, v, norm(to))
    for k in range(3):
        out[k] += f[k] * col[k] * inten / d2 * win
    # spot light, aimed at the origin
    at, col, inten, inner, outer = SPOT
    to = tuple(at[i] - p[i] for i in range(3))
    d2 = dot(to, to)
    l = norm(to)
    aim = norm(tuple(-x for x in at))
    cd = dot(aim, tuple(-x for x in l))
    tt = min(max((cd - math.cos(outer)) / (math.cos(inner) - math.cos(outer)), 0), 1)
    f = brdf(n, v, l)
    for k in range(3):
        out[k] += f[k] * col[k] * inten / d2 * tt * tt
    return tuple(out)


vals = []
for (x, y) in PIXELS:
    c = shade(x, y)
    vals.append("[%d, %d, %.5f, %.5f, %.5f]" % (x, y, c[0], c[1], c[2]))
print("[%s]" % ", ".join(vals))
