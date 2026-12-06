# Khronos glTF sample models used by tests/gltf.zyth, tests/gltf_ext.zyth and examples/gltf_bench.zyth

From https://github.com/KhronosGroup/glTF-Sample-Assets (Models/<name>), unchanged. The
models' files are under CC0-1.0 (public domain); each folder's metadata names the author:

| Model | Author | Licence of the model files |
|---|---|---|
| SimpleSkin (glTF and glTF-Embedded) | Marco Hutter | CC0-1.0 |
| InterpolationTest (glTF-Binary) | Khronos | CC0-1.0 |
| TextureCoordinateTest (glTF-Binary) | Ed Mackey | CC0-1.0 |
| BoxVertexColors (glTF-Binary) | Marco Hutter | CC0-1.0 |
| TriangleWithoutIndices (glTF-Embedded) | Marco Hutter | CC0-1.0 |
| AnimatedTriangle (glTF-Embedded) | Marco Hutter | CC0-1.0 |
| MetalRoughSpheresNoTextures (glTF-Binary) | Krill Gavrilov (made with Open CASCADE Technology) | CC0-1.0 |
| AnimatedMorphCube (glTF-Binary, glTF-Quantized) | Microsoft | CC0-1.0 |
| SimpleMorph (glTF-Embedded) | Marco Hutter | CC0-1.0 |
| Cameras (glTF-Embedded) | Marco Hutter | CC0-1.0 |
| TextureTransformTest (glTF) | Microsoft | CC0-1.0 |
| Avocado (glTF, glTF-Draco, glTF-Quantized) | Microsoft | CC0-1.0 |
| BoomBox (glTF-Draco) | Microsoft | CC0-1.0 |

The LICENSE.md files copied with two of them say the same (their own text is CC-BY-4.0
metadata). tests/assets/made/checker.gltf is made by tests/ref/make_gltf.py.

Changed copies: the .gltf files of Avocado (glTF, glTF-Draco, glTF-Quantized) and BoomBox (glTF-Draco)
have their images, textures and samplers taken out (the textures are several megabytes; the
tests read the geometry). Everything else is as downloaded.

tests/assets/made/lights.gltf is made by tests/ref/make_gltf_ext.py, tests/assets/made/seams.gltf by
tests/ref/mikk_ref.py. tests/assets/made/meshopt/
holds gltfpack 1.3.0 (npm `gltfpack`, MIT) outputs of CC0 models above, compressed with
EXT_meshopt_compression and KHR_mesh_quantization:

    gltfpack -i InterpolationTest.glb -o InterpolationTest.glb -cc -ce ext -kn
    gltfpack -i SimpleSkin.gltf -o SimpleSkin.glb -cc -ce ext
    gltfpack -i AnimatedMorphCube.glb -o AnimatedMorphCube.glb -c -ce ext
    gltfpack -i MetalRoughSpheresNoTextures.glb -o MetalRoughSpheresNoTextures.glb -cc -ce ext
