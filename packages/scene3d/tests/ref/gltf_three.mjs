// Reference numbers for tests/gltf.zyth from an independent glTF reader: three.js's GLTFLoader
// (MIT), run in Node. It prints the animated node transforms of InterpolationTest (step,
// linear and cubic-spline keys) and the skinned vertex positions of SimpleSkin at a few times.
//   node tests/ref/gltf_three.mjs PATH_TO_THREE_PACKAGE
// (PATH_TO_THREE_PACKAGE is an unpacked `three` npm package, e.g. three 0.187.0.)
import fs from "node:fs";
import path from "node:path";
import { pathToFileURL } from "node:url";

const three = process.argv[2];
// (FileLoader reports progress with a browser event)
globalThis.ProgressEvent ??= class extends Event { constructor(t, o = {}) { super(t); Object.assign(this, o); } };
const T = await import(pathToFileURL(path.join(three, "build/three.module.js")));
const { GLTFLoader } = await import(pathToFileURL(path.join(three, "examples/jsm/loaders/GLTFLoader.js")));
const here = path.dirname(new URL(import.meta.url).pathname);
const assets = path.join(here, "../assets/khronos");

// a .glb or .gltf as one self-contained .gltf JSON (buffers as data: URIs), images left out
// (Node has no image decoder; the transforms and vertices do not depend on them)
function selfContained(file) {
  const bytes = fs.readFileSync(file);
  let doc, bin = null;
  if (file.endsWith(".glb")) {
    const n = bytes.readUInt32LE(12);
    doc = JSON.parse(bytes.subarray(20, 20 + n).toString("utf8"));
    const m = bytes.readUInt32LE(20 + n);
    bin = bytes.subarray(28 + n, 28 + n + m);
  } else {
    doc = JSON.parse(bytes.toString("utf8"));
  }
  doc.buffers = doc.buffers.map((b) => {
    if (!b.uri) return { byteLength: b.byteLength, uri: "data:application/octet-stream;base64," + bin.toString("base64") };
    if (b.uri.startsWith("data:")) return b;
    return { byteLength: b.byteLength, uri: "data:application/octet-stream;base64," + fs.readFileSync(path.join(path.dirname(file), b.uri)).toString("base64") };
  });
  delete doc.images;
  delete doc.textures;
  delete doc.samplers;
  for (const m of doc.materials || []) {
    if (m.pbrMetallicRoughness) delete m.pbrMetallicRoughness.baseColorTexture;
  }
  return JSON.stringify(doc);
}

function load(file) {
  return new Promise((ok, fail) => new GLTFLoader().parse(selfContained(file), "", ok, fail));
}

const f = (x) => (Math.abs(x) < 5e-7 ? 0 : x).toFixed(4);

// InterpolationTest: animation i moves node i; its local translation, rotation, scale at times
{
  const g = await load(path.join(assets, "InterpolationTest/glTF-Binary/InterpolationTest.glb"));
  const nodes = [];
  g.scene.traverse((o) => nodes.push(o));
  for (const [i, clip] of g.animations.entries()) {
    for (const t of [0.4, 1.3, 1.85]) {
      const mixer = new T.AnimationMixer(g.scene);
      mixer.clipAction(clip).play();
      mixer.setTime(t);
      const track = clip.tracks[0];
      const name = track.name.split(".")[0];
      const o = g.scene.getObjectByName(name);
      const v = track.name.endsWith("quaternion") ? o.quaternion.toArray() : track.name.endsWith("scale") ? o.scale.toArray() : o.position.toArray();
      console.log(`${clip.name} t=${t}: ${v.map(f).join(" ")}`);
      mixer.stopAllAction();
      mixer.uncacheRoot(g.scene);
    }
  }
}

// SimpleSkin: the skinned positions of vertices 0, 5 and 9 (world space) at times
{
  const g = await load(path.join(assets, "SimpleSkin/glTF/SimpleSkin.gltf"));
  let mesh = null;
  g.scene.traverse((o) => { if (o.isSkinnedMesh) mesh = o; });
  for (const t of [0.0, 1.25, 3.6]) {
    const mixer = new T.AnimationMixer(g.scene);
    mixer.clipAction(g.animations[0]).play();
    mixer.setTime(t);
    g.scene.updateMatrixWorld(true);
    const out = [];
    for (const i of [0, 5, 9]) {
      const v = new T.Vector3().fromBufferAttribute(mesh.geometry.attributes.position, i);
      mesh.applyBoneTransform(i, v);
      v.applyMatrix4(mesh.matrixWorld);
      out.push(v.toArray().map(f).join(" "));
    }
    console.log(`SimpleSkin t=${t}: ${out.join(", ")}`);
    mixer.stopAllAction();
  }
}
