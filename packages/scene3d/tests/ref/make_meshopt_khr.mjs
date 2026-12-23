// Writes test files for tests/gltf_khr.zyth (made here, no outside licence) and their reference
// numbers, from independent encoders and decoders:
//
// - assets/made/meshopt/khr_v1.glb: KHR_meshopt_compression with the vertex codec's version 1
//   (meshoptimizer 1.3.0's own encoder, MIT): a wavy 12 x 12 grid (float positions with the
//   exponential filter, 8-bit octahedral normals, 8-bit YCoCg colours with the COLOR filter,
//   16-bit texture coordinates without a filter, triangles in mode TRIANGLES) and 40 points
//   (mode 0 primitive, indices in mode INDICES); the compressed views have no fallback data;
// - assets/made/draco_points.gltf: a Draco point cloud (Google's draco3d 1.5.7 encoder,
//   Apache-2.0) of 300 points with positions and colours, kd-tree coded (what the encoder does
//   at its default speed), as a mode 0 primitive with KHR_draco_mesh_compression;
// - assets/made/draco_points_sequential.drc: the same points coded sequentially;
// - ref/gltf_khr_reference.json: what meshoptimizer's decoder (not the encoder's input: the
//   filters lose precision) and draco3d's decoder give back, as numbers per attribute.
//
//   node tests/ref/make_meshopt_khr.mjs PATH_TO_NODE_MODULES   (with meshoptimizer and draco3d)
import fs from "node:fs";
import path from "node:path";
import { createRequire } from "node:module";

const modules = process.argv[2];
const req = createRequire(path.join(modules, "x.js"));
const { MeshoptEncoder, MeshoptDecoder } = await import(path.join(modules, "meshoptimizer/index.js"));
const draco3d = req("draco3d");
await MeshoptEncoder.ready;
await MeshoptDecoder.ready;
const here = path.dirname(new URL(import.meta.url).pathname);
const made = path.join(here, "../assets/made");

// ------------------------------------------------------------------ the meshopt file
const N = 12;
const pos = [], nrm = [], col = [], uv = [];
for (let j = 0; j < N; j++) {
  for (let i = 0; i < N; i++) {
    const x = i / (N - 1) * 4 - 2, z = j / (N - 1) * 4 - 2;
    const y = 0.3 * Math.sin(1.7 * x) * Math.cos(1.3 * z);
    pos.push(x, y, z);
    const dx = 0.3 * 1.7 * Math.cos(1.7 * x) * Math.cos(1.3 * z), dz = -0.3 * 1.3 * Math.sin(1.7 * x) * Math.sin(1.3 * z);
    const l = Math.hypot(dx, 1, dz);
    nrm.push(-dx / l, 1 / l, -dz / l, 0);
    col.push(i / (N - 1), j / (N - 1), 0.5 + 0.5 * Math.sin(i + j), 1 - 0.5 * (i / (N - 1)));
    uv.push(Math.round(i / (N - 1) * 65535), Math.round(j / (N - 1) * 65535));
  }
}
const idx = [];
for (let j = 0; j < N - 1; j++) {
  for (let i = 0; i < N - 1; i++) {
    const a = j * N + i;
    idx.push(a, a + N, a + 1, a + 1, a + N, a + N + 1);
  }
}
const P = 40;
const pts = [];
for (let k = 0; k < P; k++) pts.push(Math.cos(k * 0.7) * (1 + k / P), 1 + k / 20, Math.sin(k * 0.7) * (1 + k / P));
const pidx = [];
for (let k = 0; k < P; k++) pidx.push((k * 7) % P);

const V = N * N;
const views = [];   // { raw (decoded) bytes, enc bytes, count, stride, mode, filter, target }
function view(raw, count, stride, mode, filter, target) {
  const enc = MeshoptEncoder.encodeGltfBuffer(raw, count, stride, mode, 1);
  const back = new Uint8Array(count * stride);
  MeshoptDecoder.decodeGltfBuffer(back, count, stride, enc, mode, filter);
  views.push({ enc, back, count, stride, mode, filter, target });
  return views.length - 1;
}
const vPos = view(MeshoptEncoder.encodeFilterExp(new Float32Array(pos), V, 12, 15, "SharedVector"), V, 12, "ATTRIBUTES", "EXPONENTIAL", 34962);
const vNrm = view(MeshoptEncoder.encodeFilterOct(new Float32Array(nrm), V, 4, 8), V, 4, "ATTRIBUTES", "OCTAHEDRAL", 34962);
const vCol = view(MeshoptEncoder.encodeFilterColor(new Float32Array(col), V, 4, 8), V, 4, "ATTRIBUTES", "COLOR", 34962);
const vUv = view(new Uint8Array(new Uint16Array(uv).buffer), V, 4, "ATTRIBUTES", "NONE", 34962);
const vIdx = view(new Uint8Array(new Uint16Array(idx).buffer), idx.length, 2, "TRIANGLES", "NONE", 34963);
const vPts = view(MeshoptEncoder.encodeFilterExp(new Float32Array(pts), P, 12, 18, "Separate"), P, 12, "ATTRIBUTES", "EXPONENTIAL", 34962);
const vPidx = view(new Uint8Array(new Uint16Array(pidx).buffer), P, 2, "INDICES", "NONE", 34963);
const header = views.map(v => v.enc[0].toString(16));

let bin = [];
let off = 0;
const bufferViews = [];
let fallback = 0;
for (const v of views) {
  const pad = (4 - (v.enc.length % 4)) % 4;
  bufferViews.push({
    buffer: 1, byteOffset: fallback, byteLength: v.count * v.stride, byteStride: v.target === 34962 ? v.stride : undefined, target: v.target,
    extensions: { KHR_meshopt_compression: { buffer: 0, byteOffset: off, byteLength: v.enc.length, byteStride: v.stride, count: v.count, mode: v.mode, filter: v.filter === "NONE" ? undefined : v.filter } },
  });
  bin.push(Buffer.from(v.enc), Buffer.alloc(pad));
  off += v.enc.length + pad;
  fallback += v.count * v.stride + ((4 - ((v.count * v.stride) % 4)) % 4);
}
const mins = [0, 1, 2].map(c => Math.min(...pos.filter((_, k) => k % 3 === c)));
const maxs = [0, 1, 2].map(c => Math.max(...pos.filter((_, k) => k % 3 === c)));
const doc = {
  asset: { version: "2.0", generator: "scene3d tests/ref/make_meshopt_khr.mjs" },
  extensionsUsed: ["KHR_meshopt_compression", "KHR_mesh_quantization"],
  extensionsRequired: ["KHR_meshopt_compression", "KHR_mesh_quantization"],
  scene: 0, scenes: [{ nodes: [0] }], nodes: [{ mesh: 0 }],
  meshes: [{ primitives: [
    { attributes: { POSITION: 0, NORMAL: 1, COLOR_0: 2, TEXCOORD_0: 3 }, indices: 4 },
    { attributes: { POSITION: 5 }, indices: 6, mode: 0 },
  ] }],
  accessors: [
    { bufferView: vPos, componentType: 5126, count: V, type: "VEC3", min: mins, max: maxs },
    { bufferView: vNrm, componentType: 5120, normalized: true, count: V, type: "VEC3" },
    { bufferView: vCol, componentType: 5121, normalized: true, count: V, type: "VEC4" },
    { bufferView: vUv, componentType: 5123, normalized: true, count: V, type: "VEC2" },
    { bufferView: vIdx, componentType: 5123, count: idx.length, type: "SCALAR" },
    { bufferView: vPts, componentType: 5126, count: P, type: "VEC3" },
    { bufferView: vPidx, componentType: 5123, count: P, type: "SCALAR" },
  ],
  bufferViews,
  buffers: [{ byteLength: off }, { byteLength: fallback, extensions: { KHR_meshopt_compression: { fallback: true } } }],
};
const json = Buffer.from(JSON.stringify(doc));
const jpad = Buffer.alloc((4 - (json.length % 4)) % 4, 0x20);
const body = Buffer.concat(bin);
const glb = Buffer.concat([
  Buffer.from(new Uint32Array([0x46546c67, 2, 12 + 8 + json.length + jpad.length + 8 + body.length]).buffer),
  Buffer.from(new Uint32Array([json.length + jpad.length, 0x4e4f534a]).buffer), json, jpad,
  Buffer.from(new Uint32Array([body.length, 0x004e4942]).buffer), body,
]);
fs.mkdirSync(path.join(made, "meshopt"), { recursive: true });
fs.writeFileSync(path.join(made, "meshopt/khr_v1.glb"), glb);

// numbers as the accessors read them (normalized integers divided as glTF says)
function nums(v, type, norm) {
  const b = Buffer.from(views[v].back);
  const out = [];
  const n = views[v].count * views[v].stride;
  if (type === "f32") for (let k = 0; k < n; k += 4) out.push(b.readFloatLE(k));
  if (type === "i8") for (let k = 0; k < n; k++) out.push(Math.max(b.readInt8(k) / 127, -1));
  if (type === "u8") for (let k = 0; k < n; k++) out.push(b[k] / 255);
  if (type === "u16") for (let k = 0; k < n; k += 2) out.push(norm ? b.readUInt16LE(k) / 65535 : b.readUInt16LE(k));
  return out;
}
const normals = nums(vNrm, "i8").filter((_, k) => k % 4 !== 3);
const ref = {
  headers: header,
  positions: nums(vPos, "f32"), normals, colors: nums(vCol, "u8"), uvs: nums(vUv, "u16", true),
  indices: nums(vIdx, "u16"), points: nums(vPts, "f32"), point_indices: nums(vPidx, "u16"),
};

// ------------------------------------------------------------------ the Draco point clouds
const enc = await draco3d.createEncoderModule({});
const dec = await draco3d.createDecoderModule({});
const Q = 300;
const cp = [], cc = [];
for (let k = 0; k < Q; k++) {
  const t = k / Q * 12.0;
  cp.push(Math.cos(t) * (1 + 0.3 * Math.sin(5 * t)), t / 6 - 1, Math.sin(t) * (1 + 0.3 * Math.sin(5 * t)));
  cc.push((k * 37) % 256, (k * 91) % 256, (k * 13) % 256);
}
function cloud(method) {
  const pc = new enc.PointCloud();
  const b = new enc.PointCloudBuilder();
  b.AddFloatAttribute(pc, enc.POSITION, Q, 3, new Float32Array(cp));
  b.AddUInt8Attribute(pc, enc.COLOR, Q, 3, new Uint8Array(cc));
  const e = new enc.Encoder();
  e.SetAttributeQuantization(enc.POSITION, 14);
  e.SetEncodingMethod(method);
  const out = new enc.DracoInt8Array();
  const n = e.EncodePointCloudToDracoBuffer(pc, false, out);
  const bytes = Buffer.alloc(n);
  for (let k = 0; k < n; k++) bytes[k] = out.GetValue(k) & 255;
  enc.destroy(out); enc.destroy(e); enc.destroy(b); enc.destroy(pc);
  return bytes;
}
// (draco3d's JavaScript build has no names for the point cloud methods: 0 sequential, 1 kd-tree)
const kd = cloud(1);
const seq = cloud(0);
fs.writeFileSync(path.join(made, "draco_points_sequential.drc"), seq);
// decode the kd-tree one with draco3d: positions and colours, in the decoder's point order
{
  const buf = new dec.DecoderBuffer();
  buf.Init(new Int8Array(kd), kd.length);
  const d = new dec.Decoder();
  const pc = new dec.PointCloud();
  const st = d.DecodeBufferToPointCloud(buf, pc);
  if (!st.ok()) throw new Error(st.error_msg());
  const get = (kind, f) => {
    const a = d.GetAttribute(pc, d.GetAttributeId(pc, kind));
    const arr = new dec[f]();
    d[f === "DracoFloat32Array" ? "GetAttributeFloatForAllPoints" : "GetAttributeUInt8ForAllPoints"](pc, a, arr);
    const out = [];
    for (let k = 0; k < arr.size(); k++) out.push(arr.GetValue(k));
    return { out, id: a.unique_id() };
  };
  const p = get(dec.POSITION, "DracoFloat32Array");
  const c = get(dec.COLOR, "DracoUInt8Array");
  ref.draco_points = { count: pc.num_points(), positions: p.out, colors: c.out.map(v => v / 255) };
  const lo = [0, 1, 2].map(k => Math.min(...p.out.filter((_, i) => i % 3 === k)));
  const hi = [0, 1, 2].map(k => Math.max(...p.out.filter((_, i) => i % 3 === k)));
  const pad = Buffer.alloc((4 - (kd.length % 4)) % 4);
  const data = Buffer.concat([kd, pad]);
  const gdoc = {
    asset: { version: "2.0", generator: "scene3d tests/ref/make_meshopt_khr.mjs" },
    extensionsUsed: ["KHR_draco_mesh_compression"], extensionsRequired: ["KHR_draco_mesh_compression"],
    scene: 0, scenes: [{ nodes: [0] }], nodes: [{ mesh: 0 }],
    meshes: [{ primitives: [{ mode: 0, attributes: { POSITION: 0, COLOR_0: 1 }, extensions: { KHR_draco_mesh_compression: { bufferView: 0, attributes: { POSITION: p.id, COLOR_0: c.id } } } }] }],
    accessors: [
      { componentType: 5126, count: Q, type: "VEC3", min: lo, max: hi },
      { componentType: 5121, normalized: true, count: Q, type: "VEC3" },
    ],
    bufferViews: [{ buffer: 0, byteOffset: 0, byteLength: kd.length }],
    buffers: [{ byteLength: data.length, uri: "data:application/octet-stream;base64," + data.toString("base64") }],
  };
  fs.writeFileSync(path.join(made, "draco_points.gltf"), JSON.stringify(gdoc, null, 1) + "\n");
}
fs.writeFileSync(path.join(here, "gltf_khr_reference.json"), JSON.stringify(ref) + "\n");
console.log("headers", header.join(" "), "draco kd", kd.length, "bytes, sequential", seq.length, "bytes; method bytes", kd[8], seq[8]);
