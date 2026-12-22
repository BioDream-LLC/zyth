"""Khronos PBR Neutral tone mapping, as published in KhronosGroup/ToneMapping
(PBR_Neutral/pbrNeutral.glsl), at the inputs tests/post.zyth checks (section 6). The inputs
are rounded to half floats first, as the HDR surface (rgba16f) holds them. Prints the
Zyth lists the test compares with."""
import struct

def half(v):
    return struct.unpack('<e', struct.pack('<e', v))[0]

def neutral(c):
    start = 0.8 - 0.04
    x = min(c)
    offset = x - 6.25 * x * x if x < 0.08 else 0.04
    c = [v - offset for v in c]
    peak = max(c)
    if peak < start:
        return c
    d = 1.0 - start
    new_peak = 1.0 - d * d / (peak + d - start)
    c = [v * (new_peak / peak) for v in c]
    g = 1.0 - 1.0 / (0.15 * (peak - new_peak) + 1.0)
    return [v * (1.0 - g) + new_peak * g for v in c]

greys = [0.0, 0.001, 0.0025, 0.005, 0.01, 0.02, 0.04, 0.06, 0.079, 0.08, 0.1, 0.2, 0.5, 0.76, 0.8, 1.0, 2.0, 4.0, 16.0]
colours = [(0.01, 0.05, 0.2), (0.02, 0.3, 0.9), (1.5, 0.2, 0.05), (0.0, 0.0, 0.03), (0.004, 0.008, 0.002)]
ins = [(g, g, g) for g in greys] + colours
ins = [tuple(half(v) for v in c) for c in ins]
outs = [neutral(c) for c in ins]
fmt = lambda c: "[" + ", ".join(repr(float(v)) for v in c) + "]"
print("let tone_in = [" + ", ".join(fmt(c) for c in ins) + "]")
print("let tone_ref = [" + ", ".join(fmt(c) for c in outs) + "]")
