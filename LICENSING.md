# Licensing

Zyth is free to download and use. The parts you build on are open source; the compiler is not.

## Open source: Apache-2.0 or MIT, at your option

([LICENSE-APACHE](LICENSE-APACHE), [LICENSE-MIT](LICENSE-MIT))

| Part | Where |
|---|---|
| The language specification | `ZYTH-SPEC.md` |
| The language reference for AI models | `docs/llms.txt`, `docs/llms-topics.txt` |
| The standard library written in Zyth | `stdlib/` |
| Type definitions for Python and npm packages | `registry/types/` |
| The package tools: checksum log, auditor and witness, registry, package hashes | `crates/zyth-pkg/` |
| Editor support | `editors/` |
| Examples, samples and showcases | `examples/`, `samples/`, `showcases/`, `packages/` |

Contributions to these parts are accepted under the same terms.

## Proprietary: free to use, source closed

([LICENSE](LICENSE), the Zyth Binary License)

Everything else in this repository: the parser, checker, interpreter, compiler, tensor and GPU
runtimes, the `zyth` command, the runtimes built programs carry (`zyth-rt*`, `zyth.wasm`,
`libzyth_native`), the npm package `@biodream-llc/zyth-runtime`, and the internal documents
(`ZYTH-STRATEGY.md`, `docs/` other than `docs/llms.txt` and `docs/llms-topics.txt`).

The binaries are free for any use, including commercial, and the programs you make with them
are yours. The source code is confidential to BioDream LLC.

## Third-party code

`third_party/` and the dependencies in `Cargo.lock` keep their own licenses.
