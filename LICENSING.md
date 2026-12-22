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

### bzip2 (libbz2-rs-sys)

`zyth.bzip2` uses libbz2-rs-sys, a Rust port of libbzip2, under the bzip2-1.0.6 license, which asks binary distributions to carry its notice:

```

--------------------------------------------------------------------------

The original program, "bzip2", the associated library "libbzip2", and all
documentation, are

Copyright (C) 1996-2021 Julian R Seward.
Copyright (C) 2019-2020 Federico Mena Quintero
Copyright (C) 2021 Micah Snyder

This Rust translation, "libbzip2-rs" is a derived work based on "bzip2" and
"libbzip2", and is Copyright (C) 2024-2025 Trifecta Tech Foundation and contributors

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions
are met:

1. Redistributions of source code must retain the above copyright
   notice, this list of conditions and the following disclaimer.

2. The origin of this software must not be misrepresented; you must
   not claim that you wrote the original software.  If you use this
   software in a product, an acknowledgment in the product
   documentation would be appreciated but is not required.

3. Altered source versions must be plainly marked as such, and must
   not be misrepresented as being the original software.

4. The name of the author may not be used to endorse or promote
   products derived from this software without specific prior written
   permission.

THIS SOFTWARE IS PROVIDED BY THE AUTHOR ``AS IS'' AND ANY EXPRESS
OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED
WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
ARE DISCLAIMED.  IN NO EVENT SHALL THE AUTHOR BE LIABLE FOR ANY
DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE
GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY,
WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING
NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

Julian Seward, jseward@acm.org
bzip2/libbzip2 version 1.1.0 of 6 September 2010

--------------------------------------------------------------------------
```
