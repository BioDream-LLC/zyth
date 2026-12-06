// Reference numbers for tests/gltf_ext.zyth from independent decoders: three.js's GLTFLoader
// (MIT) with meshoptimizer's MeshoptDecoder (the copy three ships), and Google's draco3d (the
// reference Draco decoder, Apache-2.0) for the Draco files, which are decoded with it first and
// then read by three.js as plain glTF. Writes tests/ref/gltf_ext_reference.json.
//   node tests/ref/gltf_ext_three.mjs PATH_TO_THREE_PACKAGE PATH_TO_NODE_MODULES_WITH_DRACO3D
// (three 0.187.0 and draco3d 1.5.7 were used.) Images are left out (Node has no image decoder):
// textures are stand-ins that still carry three.js's sampler and transform settings.
import fs from "node:fs";
import path from "node:path";
import { createRequire } from "node:module";
import { pathToFileURL } from "node:url";

const [three, modules] = process.argv.slice(2);
globalThis.ProgressEvent ??= class extends Event { constructor(t, o = {}) { super(t); Object.assign(this, o); } };
const T = await import(pathToFileURL(path.join(three, "build/three.module.js")));
const { GLTFLoader } = await import(pathToFileURL(path.join(three, "examples/jsm/loaders/GLTFLoader.js")));
const { MeshoptDecoder } = await import(pathToFileURL(path.join(three, "examples/jsm/libs/meshopt_decoder.module.js")));
const draco3d = createRequire(path.join(modules, "x.js"))("draco3d");
const here = path.dirname(new URL(import.meta.url).pathname);
const assets = path.join(here, "../assets");
await MeshoptDecoder.ready;
const dracoModule = await draco3d.createDecoderModule({});

// a .glb or .gltf as one JSON document with its buffers (bytes) and no images
function read(file) {
  const bytes = fs.readFileSync(file);
  let doc;
  const bufs = [];
  if (file.endsWith(".glb")) {
    const n = bytes.readUInt32LE(12);
    doc = JSON.parse(bytes.subarray(20, 20 + n).toString("utf8"));
    const m = bytes.readUInt32LE(20 + n);
    bufs.push(bytes.subarray(28 + n, 28 + n + m));
  } else {
    doc = JSON.parse(bytes.toString("utf8"));
  }
  doc.buffers = (doc.buffers || []).map((b, i) => {
    if (!b.uri) {
      if (i === 0 && bufs.length) return { byteLength: b.byteLength, data: bufs[0], extensions: b.extensions };
      return { byteLength: b.byteLength, data: Buffer.alloc(b.byteLength), extensions: b.extensions };
    }
    if (b.uri.startsWith("data:")) return { byteLength: b.byteLength, data: Buffer.from(b.uri.split(",")[1], "base64") };
    return { byteLength: b.byteLength, data: fs.readFileSync(path.join(path.dirname(file), decodeURIComponent(b.uri))) };
  });
  // (stand-in images: one white pixel)
  for (const im of doc.images || []) { delete im.bufferView; im.uri = "data:image/png;base64,"; im.mimeType = "image/png"; }
  return doc;
}

// Draco primitives decoded with draco3d and written back as plain accessors
function undraco(doc) {
  if (!(doc.extensionsUsed || []).includes("KHR_draco_mesh_compression")) return doc;
  const out = [];
  let size = 0;
  const add = (arr) => { const b = Buffer.from(arr.buffer, arr.byteOffset, arr.byteLength); out.push(b); const at = size; size += b.length; while (size % 4) { out.push(Buffer.alloc(1)); size++; } return at; };
  const views = [];
  for (const m of doc.meshes) for (const pr of m.primitives) {
    const e = pr.extensions && pr.extensions.KHR_draco_mesh_compression;
    if (!e) continue;
    const bv = doc.bufferViews[e.bufferView];
    const src = doc.buffers[bv.buffer || 0].data.subarray(bv.byteOffset || 0, (bv.byteOffset || 0) + bv.byteLength);
    const M = dracoModule, dec = new M.Decoder(), db = new M.DecoderBuffer(), mesh = new M.Mesh();
    db.Init(new Int8Array(src), src.length);
    const st = dec.DecodeBufferToMesh(db, mesh);
    if (!st.ok()) throw new Error(st.error_msg());
    const nf = mesh.num_faces(), np = mesh.num_points();
    const ia = new M.DracoInt32Array(), ix = new Uint32Array(nf * 3);
    for (let i = 0; i < nf; i++) { dec.GetFaceFromMesh(mesh, i, ia); ix[i * 3] = ia.GetValue(0); ix[i * 3 + 1] = ia.GetValue(1); ix[i * 3 + 2] = ia.GetValue(2); }
    views.push({ at: add(ix), len: ix.byteLength });
    doc.accessors[pr.indices] = { bufferView: doc.bufferViews.length + views.length - 1, componentType: 5125, count: nf * 3, type: "SCALAR" };
    for (const [name, id] of Object.entries(e.attributes)) {
      const a = dec.GetAttributeByUniqueId(mesh, id), n = a.num_components(), fa = new M.DracoFloat32Array();
      dec.GetAttributeFloatForAllPoints(mesh, a, fa);
      const v = new Float32Array(np * n);
      for (let k = 0; k < np * n; k++) v[k] = fa.GetValue(k);
      views.push({ at: add(v), len: v.byteLength });
      const old = doc.accessors[pr.attributes[name]];
      doc.accessors[pr.attributes[name]] = { bufferView: doc.bufferViews.length + views.length - 1, componentType: 5126, count: np, type: old.type, min: old.min, max: old.max };
    }
    delete pr.extensions.KHR_draco_mesh_compression;
  }
  const bi = doc.buffers.length;
  doc.buffers.push({ byteLength: size, data: Buffer.concat(out) });
  for (const v of views) doc.bufferViews.push({ buffer: bi, byteOffset: v.at, byteLength: v.len });
  doc.extensionsRequired = (doc.extensionsRequired || []).filter((x) => x !== "KHR_draco_mesh_compression");
  doc.extensionsUsed = doc.extensionsUsed.filter((x) => x !== "KHR_draco_mesh_compression");
  return doc;
}

function load(file) {
  const doc = undraco(read(file));
  doc.buffers = doc.buffers.map((b) => ({ byteLength: b.byteLength, uri: "data:application/octet-stream;base64," + b.data.toString("base64"), extensions: b.extensions }));
  const loader = new GLTFLoader();
  loader.setMeshoptDecoder(MeshoptDecoder);
  return new Promise((ok, fail) => {
    loader.parse(JSON.stringify(doc), "", ok, fail);
  });
}
// (textures: a stand-in instead of decoding the image)
{
  const { GLTFLoader: L } = await import(pathToFileURL(path.join(three, "examples/jsm/loaders/GLTFLoader.js")));
  const probe = new L();
  probe.register((parser) => {
    Object.getPrototypeOf(parser).loadImageSource = function () { return Promise.resolve(new T.Texture()); };
    return { name: "stand_in_images" };
  });
  await new Promise((ok) => probe.parse(JSON.stringify({ asset: { version: "2.0" } }), "", ok, ok));
}

const r = (x) => Math.round(x * 1e6) / 1e6;
const v3 = (v) => [r(v.x), r(v.y), r(v.z)];

// each primitive: its counts, three sample vertices (world position and normal) and moments
// of its triangles' corners (sums: over the first 3000 corners, or over all of them for Draco
// files, where they do not depend on how the decoder numbers points)
function prims(g, withSamples) {
  const out = [];
  g.scene.updateMatrixWorld(true);
  g.scene.traverse((o) => {
    if (!o.isMesh) return;
    const a = g.parser.associations.get(o) || {};
    const geo = o.geometry, pos = geo.attributes.position, nor = geo.attributes.normal, uv = geo.attributes.uv;
    const n = pos.count;
    const idx = geo.index ? Array.from(geo.index.array) : [...Array(n).keys()];
    const nm = new T.Matrix3().getNormalMatrix(o.matrixWorld);
    const P = (i) => new T.Vector3().fromBufferAttribute(pos, i).applyMatrix4(o.matrixWorld);
    const N = (i) => new T.Vector3().fromBufferAttribute(nor, i).applyMatrix3(nm).normalize();
    const m = { p: [0, 0, 0], pp: [0, 0, 0], n: [0, 0, 0], uv: [0, 0] };
    // (the first 3000 corners, or all of them where the order is the decoder's own: Draco)
    for (const i of withSamples ? idx.slice(0, 3000) : idx) {
      const p = P(i);
      m.p[0] += p.x; m.p[1] += p.y; m.p[2] += p.z;
      m.pp[0] += p.x * p.x; m.pp[1] += p.y * p.y; m.pp[2] += p.z * p.z;
      if (nor) { const q = N(i); m.n[0] += q.x; m.n[1] += q.y; m.n[2] += q.z; }
      if (uv) { m.uv[0] += uv.getX(i); m.uv[1] += uv.getY(i); }
    }
    const e = { mesh: a.meshes, prim: a.primitives ?? 0, vertices: n, corners: idx.length, moments: { p: m.p.map(r), pp: m.pp.map(r), n: m.n.map(r), uv: m.uv.map(r) } };
    if (withSamples) {
      e.samples = [0, Math.floor(n / 2), n - 1].map((i) => ({ i, p: v3(P(i)), n: nor ? v3(N(i)) : [] }));
    }
    out.push(e);
  });
  return out;
}

// animated node transforms (local TRS) of every animation at times
function anims(g, times) {
  const out = [];
  for (const [ai, clip] of g.animations.entries()) {
    for (const t of times) {
      const mixer = new T.AnimationMixer(g.scene);
      mixer.clipAction(clip).play();
      mixer.setTime(t);
      for (const track of clip.tracks) {
        const name = track.name.slice(0, track.name.lastIndexOf("."));
        const o = g.scene.getObjectByProperty("uuid", name) || g.scene.getObjectByName(name);
        const a = g.parser.associations.get(o) || {};
        if (track.name.endsWith(".morphTargetInfluences")) continue;
        const what = track.name.endsWith("quaternion") ? "rotation" : track.name.endsWith("scale") ? "scale" : "translation";
        const v = what === "rotation" ? o.quaternion.toArray() : what === "scale" ? o.scale.toArray() : o.position.toArray();
        out.push({ anim: ai, t, node: a.nodes, path: what, value: v.map(r) });
      }
      mixer.stopAllAction();
      mixer.uncacheRoot(g.scene);
    }
  }
  return out;
}

// morphed world positions of sample vertices, animation 0 at times
function morphs(g, times) {
  const out = [];
  for (const t of times) {
    const mixer = new T.AnimationMixer(g.scene);
    if (g.animations.length) { mixer.clipAction(g.animations[0]).play(); mixer.setTime(t); }
    g.scene.updateMatrixWorld(true);
    g.scene.traverse((o) => {
      if (!o.isMesh || !o.morphTargetInfluences) return;
      const a = g.parser.associations.get(o) || {};
      const n = o.geometry.attributes.position.count;
      const ps = [0, Math.floor(n / 3), Math.floor((2 * n) / 3), n - 1].map((i) => {
        const v = new T.Vector3();
        o.getVertexPosition(i, v);
        return { i, p: v3(v.applyMatrix4(o.matrixWorld)) };
      });
      out.push({ t, mesh: a.meshes, prim: a.primitives ?? 0, weights: o.morphTargetInfluences.map(r), samples: ps });
    });
    if (g.animations.length) { mixer.stopAllAction(); mixer.uncacheRoot(g.scene); }
  }
  return out;
}

function cameras(g) {
  g.scene.updateMatrixWorld(true);
  return g.cameras.map((c) => {
    const a = g.parser.associations.get(c) || {};
    const e = { node: a.nodes, kind: c.isOrthographicCamera ? "orthographic" : "perspective", position: v3(new T.Vector3().setFromMatrixPosition(c.matrixWorld)), direction: v3(c.getWorldDirection(new T.Vector3())), up: v3(new T.Vector3(0, 1, 0).transformDirection(c.matrixWorld)), near: c.near, far: c.far };
    if (c.isPerspectiveCamera) { e.yfov = r(T.MathUtils.degToRad(c.fov)); e.aspect = c.aspect; }
    else { e.xmag = c.right; e.ymag = c.top; }
    c.updateProjectionMatrix();
    e.projection = c.projectionMatrix.elements.map(r);
    return e;
  });
}

function lights(g) {
  g.scene.updateMatrixWorld(true);
  const out = [];
  g.scene.traverse((o) => {
    if (!o.isLight) return;
    const p = new T.Vector3().setFromMatrixPosition(o.matrixWorld);
    const e = { name: o.name, kind: o.isSpotLight ? "spot" : o.isPointLight ? "point" : "directional", color: o.color.toArray().map(r), intensity: o.intensity, position: v3(p) };
    if (o.target) { o.target.updateMatrixWorld(true); e.direction = v3(new T.Vector3().setFromMatrixPosition(o.target.matrixWorld).sub(p).normalize()); }
    if (o.isPointLight || o.isSpotLight) e.range = o.distance;
    if (o.isSpotLight) { e.outer = r(o.angle); e.inner = r(o.angle * (1 - o.penumbra)); }
    out.push(e);
  });
  return out;
}

async function textures(g) {
  const maps = ["map", "emissiveMap", "normalMap", "roughnessMap", "aoMap"];
  const out = [];
  const mats = await g.parser.getDependencies("material");
  for (const [mi, m] of mats.entries()) {
    for (const k of maps) {
      const t = m[k];
      if (!t) continue;
      t.updateMatrix();
      out.push({ material: mi, map: k, channel: t.channel, matrix: t.matrix.elements.map(r), wrapS: t.wrapS, wrapT: t.wrapT, magFilter: t.magFilter, minFilter: t.minFilter });
    }
  }
  return out;
}

const files = {
  "khronos/AnimatedMorphCube/glTF-Binary/AnimatedMorphCube.glb": { prims: true, morph: [0.3, 1.0, 2.7] },
  "khronos/AnimatedMorphCube/glTF-Quantized/AnimatedMorphCube.gltf": { prims: true, morph: [0.3, 1.0, 2.7] },
  "made/meshopt/AnimatedMorphCube.glb": { prims: true, morph: [0.3, 1.0, 2.7] },
  "khronos/SimpleMorph/glTF-Embedded/SimpleMorph.gltf": { prims: true, morph: [0.5, 1.5, 3.0] },
  "khronos/Cameras/glTF-Embedded/Cameras.gltf": { prims: true, cameras: true },
  "khronos/TextureTransformTest/glTF/TextureTransformTest.gltf": { textures: true },
  "made/lights.gltf": { prims: true, lights: true, cameras: true, textures: true },
  "khronos/Avocado/glTF-Draco/Avocado.gltf": { prims: true, draco: true },
  "khronos/Avocado/glTF-Quantized/Avocado.gltf": { prims: true },
  "khronos/BoomBox/glTF-Draco/BoomBox.gltf": { prims: true, draco: true },
  "made/meshopt/InterpolationTest.glb": { prims: true, anims: [0.4, 1.3, 1.85] },
  "made/meshopt/SimpleSkin.glb": { prims: true, anims: [0.5, 1.25, 3.6] },
  "made/meshopt/MetalRoughSpheresNoTextures.glb": { prims: true },
};
const result = {};
for (const [f, what] of Object.entries(files)) {
  const g = await load(path.join(assets, f));
  const e = {};
  if (what.prims) e.prims = prims(g, !what.draco);
  if (what.anims) e.anims = anims(g, what.anims);
  if (what.morph) e.morph = morphs(g, what.morph);
  if (what.cameras) e.cameras = cameras(g);
  if (what.lights) e.lights = lights(g);
  if (what.textures) e.textures = await textures(g);
  result[f] = e;
}
fs.writeFileSync(path.join(here, "gltf_ext_reference.json"), JSON.stringify(result, null, 1) + "\n");
console.log("wrote tests/ref/gltf_ext_reference.json:", Object.keys(result).length, "files");
