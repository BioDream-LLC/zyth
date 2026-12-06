"""Reference values for tests/sky_ms.zyth: Hillaire's multiple scattering term psi_ms ("A
Scalable and Production Ready Sky and Atmosphere Rendering Technique", EGSR 2020, section 5.5,
equations 5 to 10) at six (sun zenith cosine, height) points, the centres of six texels of the 32 x 32 LUT, written here in Python from the
paper, not from the shader:

    L_2nd = (1 / 4 pi) * integral over directions of L'(x, v),
            L'(x, v) = integral of T(x, p) sigma_s(p) T_sun(p) / (4 pi) dt  (+ the ground's
                       albedo / pi times its lit cosine and transmittances where the ray meets it)
    f_ms  = (1 / 4 pi) * integral over directions of integral of T(x, p) sigma_s(p) dt
    psi_ms = L_2nd / (1 - f_ms)

with scene3d.sky's atmosphere (Rayleigh 5.802, 13.558, 33.1 per 1000 km, scale height 8 km;
Mie scattering 3.996, extinction 4.40 per 1000 km, scale height 1.2 km; ozone 0.650, 1.881,
0.085 per 1000 km in a 30 km layer at 25 km; ground radius 6360 km, top 6460 km, albedo 0.3).

"coarse": the sampling of Hillaire's reference code, which the shader also uses (8 x 8 directions,
20 steps along each, 8 towards the sun). "fine": 24 x 24 directions, 120 steps, 60 towards the
sun, close to the integral itself. Run: python3 tests/ref/sky_ms_ref.py"""
import math

RAY = (5.802e-3, 13.558e-3, 33.1e-3)
MIE_S, MIE_E = 3.996e-3, 4.40e-3
OZ = (0.650e-3, 1.881e-3, 0.085e-3)
RG, RA, ALBEDO = 6360.0, 6460.0, 0.3
# (mu, h from 0 at the ground to 1 at the top): centres of texels (x, y) of the 32 x 32 LUT,
# mu = x / 31 * 2 - 1, h = y / 31
TEXELS = [(31, 0), (23, 0), (16, 0), (14, 0), (23, 15), (16, 31)]
POINTS = [(x / 31 * 2 - 1, y / 31) for (x, y) in TEXELS]


def dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def hit(o, d, r):
    b = dot(o, d)
    c = dot(o, o) - r * r
    h = b * b - c
    if h < 0:
        return None
    s = math.sqrt(h)
    return (-b - s, -b + s)


def dens(p):
    h = max(math.sqrt(dot(p, p)) - RG, 0.0)
    return math.exp(-h / 8.0), math.exp(-h / 1.2), max(0.0, 1.0 - abs(h - 25.0) / 15.0)


def ext(dn):
    return [RAY[k] * dn[0] + MIE_E * dn[1] + OZ[k] * dn[2] for k in range(3)]


def sun_t(p, sun, steps):
    g = hit(p, sun, RG)
    if g is not None and g[0] > 0:
        return [0.0, 0.0, 0.0]
    t1 = hit(p, sun, RA)[1]
    dt = t1 / steps
    od = [0.0, 0.0, 0.0]
    for i in range(steps):
        q = [p[k] + sun[k] * (i + 0.5) * dt for k in range(3)]
        e = ext(dens(q))
        for k in range(3):
            od[k] += e[k] * dt
    return [math.exp(-x) for x in od]


def psi(mu, hf, ndir, steps, sun_steps):
    h = RG + max(hf * (RA - RG), 0.01)
    p = (0.0, h, 0.0)
    sun = (math.sqrt(max(1 - mu * mu, 0)), mu, 0.0)
    l2 = [0.0] * 3
    fm = [0.0] * 3
    iso = 1 / (4 * math.pi)
    for i in range(ndir):
        for j in range(ndir):
            th = 2 * math.pi * (i + 0.5) / ndir
            ph = math.acos(1 - 2 * (j + 0.5) / ndir)
            d = (math.cos(th) * math.sin(ph), math.cos(ph), math.sin(th) * math.sin(ph))
            t1 = hit(p, d, RA)[1]
            g = hit(p, d, RG)
            ground = g is not None and g[0] > 0
            if ground:
                t1 = g[0]
            dt = t1 / steps
            tr = [1.0] * 3
            l = [0.0] * 3
            f = [0.0] * 3
            for k in range(steps):
                q = [p[c] + d[c] * (k + 0.5) * dt for c in range(3)]
                dn = dens(q)
                e = [max(x, 1e-9) for x in ext(dn)]
                ts = sun_t(q, sun, sun_steps)
                for c in range(3):
                    sc = RAY[c] * dn[0] + MIE_S * dn[1]
                    st = math.exp(-e[c] * dt)
                    l[c] += tr[c] * sc * ts[c] * iso * (1 - st) / e[c]
                    f[c] += tr[c] * sc * (1 - st) / e[c]
                    tr[c] *= st
            if ground:
                hp = [p[c] + d[c] * t1 for c in range(3)]
                n = [x / math.sqrt(dot(hp, hp)) for x in hp]
                ts = sun_t([hp[c] + n[c] * 0.01 for c in range(3)], sun, sun_steps)
                for c in range(3):
                    l[c] += tr[c] * ts[c] * max(dot(n, sun), 0) * ALBEDO / math.pi
            for c in range(3):
                l2[c] += l[c]
                fm[c] += f[c]
    w = ndir * ndir
    return [l2[c] / w / (1 - fm[c] / w) for c in range(3)]


for name, args in [("coarse", (8, 20, 8)), ("fine", (24, 120, 60))]:
    vals = []
    for mu, hf in POINTS:
        v = psi(mu, hf, *args)
        x, y = TEXELS[POINTS.index((mu, hf))]
        vals.append("[%d, %d, %.6g, %.6g, %.6g]" % (x, y, v[0], v[1], v[2]))
    print("let %s = [%s]" % (name, ", ".join(vals)))
