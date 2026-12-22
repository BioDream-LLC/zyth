#!/usr/bin/env python3
"""Fetch the NEXRAD Level II test files (STATUS item 200) anonymously over HTTPS from NOAA's
open data on AWS (NOAA NEXRAD Level II, distributed by Unidata; public domain, US government
data) and cut the large ones down to their first records, so the committed fixtures stay small.

    python3 make_fixtures.py [scratch-dir]

Full files are kept in scratch-dir (default ../../../target/scratch/nexrad); the fixtures go
into tests/data:

- katx_part.ar2v: KATX (Seattle) 2026-12-21 00:12:45 UTC, rain, VCP 212: the 24-byte volume
  header, the metadata record (messages 15, 13, 18, 3, 5, 2) and the first 3 radial records
  (360 radials of the 0.5 degree surveillance cut), from unidata-nexrad-level2.
- klgx_part.ar2v: KLGX (Langley Hill) 2026-12-21 00:09:32 UTC, the same parts (it overlaps KATX).
- ktlx_2025.ar2v: KTLX (Oklahoma City) 2025-12-20 00:05:19 UTC, a whole clear-air volume.
- ktlx_1999.gz: KTLX 1999-05-03 00:03:21 UTC, a whole volume of the old format (ARCHIVE2,
  message 1 radials in 2432-byte frames, gzipped as the bucket holds it).
- katx_chunk_001_S, _002_I, _003_I, _004_I: the first four real-time chunks of KATX volume 370
  (2026-12-20 00:21:00 UTC) from unidata-nexrad-level2-chunks (a start chunk and three
  intermediate ones; the chunks bucket keeps only the last few days).
"""
import os
import re
import struct
import sys
import urllib.request

ARCHIVE = "https://unidata-nexrad-level2.s3.amazonaws.com/"
CHUNKS = "https://unidata-nexrad-level2-chunks.s3.amazonaws.com/"
HERE = os.path.dirname(os.path.abspath(__file__))
SCRATCH = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "../../../target/scratch/nexrad")


def get(url, path):
    if not os.path.exists(path):
        with urllib.request.urlopen(url) as r:
            data = r.read()
        with open(path, "wb") as f:
            f.write(data)
    return open(path, "rb").read()


def first_records(data, n):
    """The volume header and the first n LDM records (each a 4-byte size and a bzip2 stream)."""
    at = 24
    for _ in range(n):
        size = abs(struct.unpack(">i", data[at:at + 4])[0])
        at += 4 + size
    return data[:at]


def main():
    os.makedirs(SCRATCH, exist_ok=True)
    out = os.path.join(HERE, "data")
    os.makedirs(out, exist_ok=True)
    files = {
        "KATX20261221_001245_V06": "2026/12/21/KATX/",
        "KLGX20261221_000932_V06": "2026/12/21/KLGX/",
        "KTLX20251220_000519_V06": "2025/12/20/KTLX/",
        "KTLX19990503_000321.gz": "1999/05/03/KTLX/",
        "KATX20261220_002100_V06": "2026/12/20/KATX/",
    }
    raw = {k: get(ARCHIVE + p + k, os.path.join(SCRATCH, k)) for k, p in files.items()}
    open(os.path.join(out, "katx_part.ar2v"), "wb").write(first_records(raw["KATX20261221_001245_V06"], 4))
    open(os.path.join(out, "klgx_part.ar2v"), "wb").write(first_records(raw["KLGX20261221_000932_V06"], 4))
    open(os.path.join(out, "ktlx_2025.ar2v"), "wb").write(raw["KTLX20251220_000519_V06"])
    open(os.path.join(out, "ktlx_1999.gz"), "wb").write(raw["KTLX19990503_000321.gz"])
    # the real-time chunks of one volume (all of them into scratch, the first four committed)
    cdir = os.path.join(SCRATCH, "chunks")
    os.makedirs(cdir, exist_ok=True)
    listing = urllib.request.urlopen(CHUNKS + "?list-type=2&prefix=KATX/370/").read().decode()
    keys = re.findall(r"<Key>([^<]+)</Key>", listing)
    for k in keys:
        get(CHUNKS + k, os.path.join(cdir, k.split("/")[-1]))
    names = sorted(os.listdir(cdir))
    for name in names[:4]:
        num, kind = name.split("-")[2], name.split("-")[3]
        open(os.path.join(out, f"katx_chunk_{num}_{kind}"), "wb").write(open(os.path.join(cdir, name), "rb").read())
    print("fixtures in", out, "; full files and", len(names), "chunks in", SCRATCH)


if __name__ == "__main__":
    main()
