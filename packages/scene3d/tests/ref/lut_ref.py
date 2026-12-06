"""Reference values of the split-sum BRDF table for tests/pbr.zyth, by a plain integral over the
hemisphere (a grid in the angles, not importance sampling as the shader does): for view angle
n.v and roughness r, A = integral of D Vis (1 - Fc) n.l and B = integral of D Vis Fc n.l, with
glTF's GGX D (alpha = r^2), height-correlated Smith Vis and Fc = (1 - v.h)^5.
Run: python3 tests/ref/lut_ref.py"""
import math


def lut(nv, r, steps=600):
    a = r * r
    a2 = a * a
    v = (math.sqrt(1 - nv * nv), 0.0, nv)
    A = B = 0.0
    dth = (math.pi / 2) / steps
    dph = (2 * math.pi) / (2 * steps)
    for i in range(steps):
        th = (i + 0.5) * dth
        st, ct = math.sin(th), math.cos(th)
        for j in range(2 * steps):
            ph = (j + 0.5) * dph
            l = (st * math.cos(ph), st * math.sin(ph), ct)
            h = (l[0] + v[0], l[1] + v[1], l[2] + v[2])
            hn = math.sqrt(sum(x * x for x in h))
            h = tuple(x / hn for x in h)
            nl, nh = ct, h[2]
            vh = max(sum(x * y for x, y in zip(v, h)), 0.0)
            d = a2 / (math.pi * (nh * nh * (a2 - 1) + 1) ** 2)
            vis = 0.5 / (nl * math.sqrt(nv * nv * (1 - a2) + a2) + nv * math.sqrt(nl * nl * (1 - a2) + a2))
            fc = (1 - vh) ** 5
            w = d * vis * nl * st * dth * dph
            A += w * (1 - fc)
            B += w * fc
    return A, B


for nv, r in [(0.3, 0.5), (0.7, 0.5), (0.95, 0.8), (0.5, 1.0), (0.2, 0.8)]:
    A, B = lut(nv, r)
    print("[%.2f, %.2f, %.4f, %.4f]," % (nv, r, A, B))
