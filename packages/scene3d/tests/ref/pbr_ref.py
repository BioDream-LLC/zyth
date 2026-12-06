"""Reference colours for tests/pbr.zyth: a sphere of radius 1 at the origin, seen from (0, 0, 3)
(vertical field of view 0.9, 64 x 64 pixels), lit by a sun of illuminance 3 from direction
(0.5, 0.7, 0.6), no environment. Each pixel's ray is traced to the exact sphere and shaded with
the BRDF of glTF 2.0 appendix B (Schlick Fresnel, GGX distribution with alpha = roughness^2,
height-correlated Smith visibility, Lambert diffuse times 1 - F, diffuse colour
lerp(base, 0, metallic), F0 lerp(0.04, base, metallic)). Written from the specification, not
from the shader. Run: python3 tests/ref/pbr_ref.py"""
import math

W = H = 64
FOV = 0.9
SUN = (0.5, 0.7, 0.6)
E = 3.0
MATERIALS = {
    "white plastic": ((1.0, 1.0, 1.0), 0.0, 0.5),
    "gold": ((1.0, 0.766, 0.336), 1.0, 0.3),
    "red rough": ((0.8, 0.05, 0.05), 0.0, 0.9),
}
PIXELS = [(32, 32), (20, 24), (24, 40), (40, 24), (44, 40), (30, 18), (16, 32), (36, 46), (26, 30), (38, 34)]


def norm(v):
    n = math.sqrt(sum(x * x for x in v))
    return tuple(x / n for x in v)


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def shade(px, py, base, metal, rough):
    t = math.tan(FOV / 2)
    nx = ((px + 0.5) / W * 2 - 1) * t
    ny = (1 - (py + 0.5) / H * 2) * t
    d = norm((nx, ny, -1.0))
    o = (0.0, 0.0, 3.0)
    b = dot(o, d)
    c = dot(o, o) - 1.0
    h = b * b - c
    if h < 0:
        return None
    s = -b - math.sqrt(h)
    p = tuple(o[i] + d[i] * s for i in range(3))
    n = norm(p)
    v = tuple(-x for x in d)
    l = norm(SUN)
    nl = dot(n, l)
    nv = max(dot(n, v), 1e-4)
    if nl <= 0:
        return (0.0, 0.0, 0.0)
    hv = norm(tuple(l[i] + v[i] for i in range(3)))
    vh = max(dot(v, hv), 0.0)
    nh = max(dot(n, hv), 0.0)
    a = rough * rough
    a2 = a * a
    dd = a2 / (math.pi * (nh * nh * (a2 - 1) + 1) ** 2)
    vis = 0.5 / (nl * math.sqrt(nv * nv * (1 - a2) + a2) + nv * math.sqrt(nl * nl * (1 - a2) + a2))
    out = []
    for k in range(3):
        f0 = 0.04 + (base[k] - 0.04) * metal
        cdiff = base[k] * (1 - metal)
        f = f0 + (1 - f0) * (1 - vh) ** 5
        out.append(((1 - f) * cdiff / math.pi + f * dd * vis) * E * nl)
    return tuple(out)


for name, (base, metal, rough) in MATERIALS.items():
    vals = []
    for (x, y) in PIXELS:
        c = shade(x, y, base, metal, rough)
        vals.append("[%d, %d, %.5f, %.5f, %.5f]" % (x, y, c[0], c[1], c[2]))
    print('"%s": [%s],' % (name, ", ".join(vals)))
