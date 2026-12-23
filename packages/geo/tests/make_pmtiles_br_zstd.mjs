// Writes data/vector_brotli.pmtiles and data/vector_zstd.pmtiles: data/vector.pmtiles (made by
// make_pmtiles.py) with its root directory and metadata compressed again with Node's own Brotli
// and zstd (zlib.brotliCompressSync, zlib.zstdCompressSync) and the header's internal
// compression set to 3 or 4; the tiles are the same bytes. Item 209: pmtiles_test.zyth reads
// them and must find the same header counts, metadata and tiles as in vector.pmtiles.
//   node make_pmtiles_br_zstd.mjs   (Node 22.15 or newer, for zstd)
import { readFileSync, writeFileSync } from "node:fs";
import zlib from "node:zlib";
const here = new URL("./data/", import.meta.url);
const src = readFileSync(new URL("vector.pmtiles", here));
const u64 = (o) => Number(src.readBigUInt64LE(o));
const [rootOff, rootLen, metaOff, metaLen, leafLen, dataOff, dataLen] = [u64(8), u64(16), u64(24), u64(32), u64(48), u64(56), u64(64)];
if (leafLen !== 0 || src[97] !== 2) throw new Error("expected no leaf directories and gzip directories");
const root = zlib.gunzipSync(src.subarray(rootOff, rootOff + rootLen));
const meta = zlib.gunzipSync(src.subarray(metaOff, metaOff + metaLen));
const data = src.subarray(dataOff, dataOff + dataLen);
for (const [name, code, pack] of [["brotli", 3, (b) => zlib.brotliCompressSync(b)], ["zstd", 4, (b) => zlib.zstdCompressSync(b)]]) {
  const r = pack(root), m = pack(meta);
  const head = Buffer.from(src.subarray(0, 127));
  const put = (o, v) => head.writeBigUInt64LE(BigInt(v), o);
  put(8, 127); put(16, r.length);
  put(24, 127 + r.length); put(32, m.length);
  put(40, 127 + r.length + m.length); put(48, 0);
  put(56, 127 + r.length + m.length); put(64, data.length);
  head[97] = code;
  writeFileSync(new URL(`vector_${name}.pmtiles`, here), Buffer.concat([head, r, m, data]));
  console.log(`vector_${name}.pmtiles: root ${r.length} bytes, metadata ${m.length}`);
}
