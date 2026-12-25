#!/usr/bin/env python3
"""Steadier timings than run.sh: each program N times per implementation, interleaved (one
run of each in turn, so a busy moment hits all of them), pinned to one CPU core when `taskset`
exists. Prints the median wall-clock time in ms and the spread (the middle 80% of runs, as a
percentage of the median), plus the machine's load before and after.

Usage: bench/baseline/measure.py [--runs 11] [--core 3] [--only fib,sort] [--md]
"""
import argparse
import os
import shutil
import statistics
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
PROGRAMS = ["fib", "words", "sieve", "text", "structs", "sort"]


def impls(zyth, node):
    out = [("zyth", [zyth, "run"], ".zyth"), ("zyth-aot", [zyth, "run", "--aot"], ".zyth"), ("python", [sys.executable], ".py")]
    if node:
        out.append(("node", [node], ".js"))
    return out


def one(cmd, pin):
    full = (["taskset", "-c", str(pin)] if pin is not None else []) + cmd
    t = time.perf_counter()
    r = subprocess.run(full, cwd=HERE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    ms = (time.perf_counter() - t) * 1000
    return ms if r.returncode == 0 else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=11)
    ap.add_argument("--core", type=int, default=3, help="CPU core to pin to (-1: none)")
    ap.add_argument("--only", default="")
    ap.add_argument("--zyth", default=os.environ.get("ZYTH", os.path.join(HERE, "..", "..", "target", "release", "zyth")))
    ap.add_argument("--node", default=os.environ.get("NODE", shutil.which("node") or ""))
    ap.add_argument("--md", action="store_true", help="print a Markdown table")
    a = ap.parse_args()
    pin = a.core if a.core >= 0 and shutil.which("taskset") else None
    progs = [p for p in PROGRAMS if not a.only or p in a.only.split(",")]
    ims = impls(os.path.abspath(a.zyth), a.node)
    load0 = os.getloadavg()[0] if hasattr(os, "getloadavg") else float("nan")
    times = {(p, n): [] for p in progs for n, _, _ in ims}
    for p in progs:
        # one warm-up run of each (file cache), not counted
        for n, cmd, ext in ims:
            one(cmd + [p + ext], pin)
        for _ in range(a.runs):
            for n, cmd, ext in ims:
                times[(p, n)].append(one(cmd + [p + ext], pin))
    load1 = os.getloadavg()[0] if hasattr(os, "getloadavg") else float("nan")

    def cell(xs):
        if any(x is None for x in xs):
            return "failed"
        xs = sorted(xs)
        med = statistics.median(xs)
        lo, hi = xs[len(xs) // 10], xs[-1 - len(xs) // 10]
        return f"{med:.0f} ±{(hi - lo) / 2 / med * 100:.0f}%"

    names = [n for n, _, _ in ims]
    if a.md:
        print("| program | " + " | ".join(names) + " |")
        print("|---|" + "---|" * len(names))
        for p in progs:
            print(f"| {p} | " + " | ".join(cell(times[(p, n)]) for n in names) + " |")
    else:
        print(f"{'program':<8}" + "".join(f"{n:>14}" for n in names))
        for p in progs:
            print(f"{p:<8}" + "".join(f"{cell(times[(p, n)]):>14}" for n in names))
    print(f"median of {a.runs} interleaved runs, ms; ± is half the range of the middle 80%; core {pin if pin is not None else 'any'}; load {load0:.2f} -> {load1:.2f}")


if __name__ == "__main__":
    main()
