# Zyth Language Specification — v0.1

**Status:** Draft — authoritative implementation spec
**Date:** October 20, 2026
**Author:** BioDream Developer
**Companion documents:**
- `ZYTH-STRATEGY.md` — the original, long-term vision (includes deferred features) and the positioning and adoption plan

---

## Table of Contents

1. [Mission & The Master Plan](#1-mission--the-master-plan)
2. [Design Principles](#2-design-principles)
3. [Architecture](#3-architecture)
4. [Syntax](#4-syntax)
5. [Type System](#5-type-system)
6. [Tensors & Shape Checking](#6-tensors--shape-checking)
7. [Automatic Differentiation](#7-automatic-differentiation)
8. [Models](#8-models)
9. [Memory Model](#9-memory-model)
10. [Concurrency & Parallelism](#10-concurrency--parallelism)
11. [Compile-Time Features & Annotations](#11-compile-time-features--annotations)
12. [Script Mode, REPL & Debugging](#12-script-mode-repl--debugging)
13. [Targets & Deployment](#13-targets--deployment)
14. [Interop: C, Python, npm & Models](#14-interop-c-python-npm--models)
15. [Package Security & Permissions](#15-package-security--permissions)
16. [Built for AI Coding Assistants](#16-built-for-ai-coding-assistants)
17. [Developer Experience: Debugging, Testing, Profiling & Experiments](#17-developer-experience-debugging-testing-profiling--experiments)
18. [Stability & Editions](#18-stability--editions)
19. [Standard Library](#19-standard-library)
20. [The Flagship Demos](#20-the-flagship-demos)
21. [Tooling & CLI](#21-tooling--cli)
22. [Implementation Roadmap](#22-implementation-roadmap)
23. [Out of Scope for v0.1](#23-out-of-scope-for-v01)
24. [Decisions and Open Questions](#24-decisions-and-open-questions)
25. [Decision Points (AI Inside Programs)](#25-decision-points-ai-inside-programs)
26. [Appendix: Reserved Keywords](#appendix-reserved-keywords)

---

## 1. Mission & The Master Plan

**Mission:** Build the most advanced AI programming language — a small, powerful core with a comprehensive standard library and access to existing ecosystems.

**The master plan — four pillars, all in v0.1:**

| Pillar | v0.1 Commitment |
|---|---|
| **Runs in browsers** | Same Zyth source runs in the browser via Wasm + WebGPU |
| **Train a GPT in ~12 lines** | 12 lines of logic using the standard library (training time depends on hardware and model size) |
| **Uses npm and Python libraries** | Any npm package installs; pure-JS packages run everywhere, Node-API packages run natively after M13. Every Python library runs in native builds; Python does not run in the browser (Pyodide was dropped) |
| **Compiles to native programs** | Single self-contained executable; true ahead-of-time (AOT) compilation follows the interpreter |

**The headline differentiator:** tensor shape, dtype, and device errors are caught at compile time — before a training run starts.

---

## 2. Design Principles

1. **If a beginner can't guess what a line does, the syntax is wrong.**
2. **Small core, big library.** A feature belongs in the language only if it cannot be expressed well as a library. Training methods, servers, RAG, and agents are libraries.
3. **AI types are first-class.** Tensors, gradients, and devices are understood by the type checker.
4. **Safe by default, fast by default, escape hatches are loud.**
5. **Absorb ecosystems, don't fight them.** Use PyPI, npm, and C libraries instead of rewriting them.
6. **Honest claims.** No performance numbers in documentation until they are benchmarked.

---

## 3. Architecture

```
            Zyth source (.zyth)
                   │
        ┌──────────┴──────────┐
        │  Front end (Rust)   │  lexer → parser → AST → type & shape checker
        └──────────┬──────────┘
                   │  typed IR
     ┌─────────────┼──────────────────┐
     │             │                  │
 Interpreter   Wasm build of      AOT compiler (Cranelift):
               the interpreter    compiled functions call the
     │             │              interpreter's built-ins
     │        Browser runtime      Native binary on zyth-rt
     │             │
     └──────┬──────┘
            │  tensor ops
     ┌──────┴──────────────────────────┐
     │  Tensor runtime (Rust)          │
     │  CPU: SIMD kernels / BLAS       │
     │  GPU: wgpu (Vulkan/Metal/DX12   │
     │       natively, WebGPU in web)  │
     │  CUDA fast path: cuBLAS/cuDNN   │
     │       (optional, later)         │
     └─────────────────────────────────┘
```

**Key implementation decisions:**

- **Implementation language: Rust.** Strong LLVM bindings (`inkwell`), Wasm support, parser and diagnostics crates (`logos`, `chumsky`, `ariadne`), and memory safety for the compiler itself.
- **Interpreter first.** The fastest path to a usable language and a stable design. The AOT compiler (Cranelift) came next; it compiles what it can and hands the rest to the interpreter, so results are identical either way.
- **The browser target is the interpreter compiled to Wasm.** Because the interpreter and tensor runtime are Rust, they compile to Wasm with little extra work. This delivers the browser pillar early.
- **One GPU backend for v0.1: `wgpu`.** It runs on Vulkan, Metal, and DX12 natively and on WebGPU in browsers, so the same kernels serve both targets. A CUDA fast path (cuBLAS/cuDNN) is added later for peak NVIDIA performance.
- **Lazy graph capture, not one GPU call per op.** WebGPU validates every dispatch, and per-dispatch overhead is the main bottleneck for browser inference. The tensor runtime records operations lazily, fuses compatible element-wise chains (e.g. `x * w + b |> gelu`) into one kernel, and submits batches of work. Execution is forced only when a value is read (`print`, `.item()`, control flow on a tensor value) or at an explicit `sync()`. User code is unchanged; `zyth profile` shows dispatch counts. General-purpose fusion (matmul epilogues, attention) remains a v2 goal.
- **Drawing shares the GPU layer with tensors.** The GPU code that runs tensor math also draws: render pipelines, vertex and index buffers, textures and presenting to a window or a browser canvas sit next to compute, on the same device and the same buffers. 3D scenes (cameras, meshes, lighting, controls) are a library on top, not part of Zyth (Section 19.3).
- **Single-binary native output before AOT.** `zyth build` initially packages the runtime plus compiled bytecode into one executable (the approach used by `deno compile` and `bun build --compile`). True AOT replaces this later without changing user code.

### File Extensions

| Extension | Purpose |
|---|---|
| `.zyth` | Zyth source |
| `.zyth.model` | Serialized model (safetensors-based container) |
| `.zyi` | Type definitions for Python/npm packages (Section 14.6) |
| `zyth.toml` | Project manifest |

---

## 4. Syntax

### 4.1 Variables

```zyth
let name = "Zyth"              // not changed later, type inferred
let count: i32 = 42            // explicit type
var loss = 1.0                 // changes
const LEARNING_RATE = 3e-4     // compile-time constant
a, b = b, a                    // several at once (the right side first)
```

A `let` binding that the same function changes later (`let xs = []` then `xs.push(1)`, the habit of JavaScript and Python) is a `var`: the program runs, `zyth fmt` and `zyth fix` write `var`, and strict mode reports it (E0205). `let INF = 1_000_000` (a capitalized name) binds the name.

**A `let` named like a function (item 179, 2026-12-21).** Functions of a file are declared before its first statement runs, and a later `let` or `var` of the same name in the same scope gives the name that value from there on: `fn fill(x: f64) -> f64` then a top-level `let fill = 1.5` makes `fill` read as 1.5 in the code after it, in the top level and in function bodies alike. A number, text, a collection or a tensor cannot be called, so a call `fill(x)` (in the top level or inside another function, before or after the `let` ran) is to the function `fill`, as for a local number named like a function further out (`max = max(max, x)`, the base7 additions in §16.2). The checker follows the same rule. Before, a function calling `fill` stopped with `E0207 a float is not callable` once the `let` had run (and `zyth check` reported it), while compiled code called the function. A later `let` of a closure with the name is not covered: interpreted calls reach the closure, compiled (`--aot`) functions still call the function.

### 4.2 Functions

```zyth
fn add(a: f32, b: f32) -> f32 {
    return a + b
}

fn square(x: f32) -> f32 = x * x          // single-expression form

fn split(x: f32) -> (f32, f32) {          // tuple return
    return (x.floor(), x.fract())
}

fn dense(input: i32, output: i32, bias: bool = true) -> Linear { ... }

let layer = dense(784, 256)                // positional
let layer = dense(input: 784, output: 256) // named
```

### 4.3 Trailing Blocks

A function whose last parameter is a closure can take it as a trailing block. This lets the standard library provide constructs that read like keywords without growing the grammar:

```zyth
reproducible(seed: 42) {
    model.train(data)
}

server(port: 8080) { app ->
    app.get("/health") { _ -> { status: "ok" } }
}
```

### 4.4 Control Flow

```zyth
if loss < 0.01 {
    print("converged")
} else {
    print("training")
}

let status = if loss < 0.01 { "done" } else { "training" }   // if as expression

match activation {
    ReLU         => relu(x)
    LeakyReLU(s) => leaky_relu(x, slope: s)
    _            => x
}

for i in 0..100 { ... }        // exclusive range
for i in 0..=100 { ... }       // inclusive range
for (i, batch) in data.enumerate() { ... }
while loss > 0.01 { ... }
loop { ... }                   // infinite loop; exit with break
```

**Generators.** A `fn` whose body uses `yield` is a generator: calling it runs nothing yet and returns a lazy `stream<T>` (T is the type of the yielded values, checked against a declared `-> stream<T>`). Each request for a value runs the body to its next `yield`; `return` (without a value) or the end of the body ends the stream. Streams work in `for`, and with `.next()`, `.take(n)`, `.skip(n)`, `.map(f)`, `.filter(f)`, `.enumerate()`, `.batch(n)` and `.collect()`, so a generator can be infinite. A stream dropped early (a `break` out of its `for`) stops its generator. `yield` is allowed only directly in a `fn`, not in a closure or `go` block (E0217).

```zyth
fn batches(path: str, size: i64) -> stream<str[]> {
    var batch = []
    for line in fs.read_lines(path)? {
        batch.push(line)
        if batch.len() == size {
            yield batch
            batch = []
        }
    }
    if batch.len() > 0 { yield batch }
}
for b in batches("data.txt", 32) { train_step(b) }
```

Natively the body runs on its own thread, one value at a time, so memory stays flat. In the browser build (no threads) a generator runs to its end on the first request and its values are kept, so it must be finite there. Generators are interpreted under `--aot`; the functions that use them are compiled.

### 4.5 Strings

```zyth
let msg = "epoch {epoch}: loss {loss:.4f}"     // interpolation with format spec
let prompt = """
    You are a helpful assistant.
    Question: {question}
    """                                         // multi-line, indentation-trimmed
```

**Text that looks like JSON (2026-12-01).** In a string, `{` starts a fill-in except where what follows shows it is the text's own brace: `{{`; a `{` nothing closes on its line; JSON's first key, `{\"name\": ...}` in a one-line string (also after spaces) and `{"name": ...}` in a `"""` string; and in a `"""` string a `{` that ends its line. When such a string also has fill-ins, the checker warns (W0120) and its fix doubles each brace taken as text, so the string says what it means: `"{{\"name\": \"{name}\"}}"`. Raw strings (`r"..."`, `r"""..."""`) have no fill-ins at all.

**Cutting text from an end.** `s.trim()`, `s.trim_start()`, `s.trim_end()` remove spaces; with a text they cut that text, every copy of it, from that end: `"failed: x".trim_start("failed: ")` is `"x"`, `"0042".trim_start("0")` is `"42"` (as `trim_start_matches`; before 2026-12-01 the argument was dropped and the text came back unchanged). The argument is one text, not a set of characters (Python's `lstrip(" \t")` is two calls here). To cut exactly one copy, and learn whether it was there, use `s.strip_prefix(p)` / `s.strip_suffix(p)` (`?str`). Anything but one text or character is an error, from the checker and when it runs (E0201, E0202).

### 4.6 Operators

| Operator | Meaning |
|---|---|
| `+ - * /` | Arithmetic (element-wise on tensors, with broadcasting); `/` on integers truncates |
| `//` | Whole-number division rounding down, `a.floor_div(b)` (Python's `//`), when it comes between two operands on one line; otherwise `//` starts a comment |
| `??` | Default for a missing value; binds tighter than comparisons and looser than arithmetic (Swift's order): `xs.pop() ?? 0 == 1` is `(xs.pop() ?? 0) == 1` |
| `@` | Matrix multiplication |
| `**` | Power |
| `\|>` | Pipe: `x \|> f(a)` means `f(x, a)` |
| `?` | Propagate `Err` / `None` to caller |
| `== != < > <= >=` | Comparison |
| `&& \|\| !` | Logical |
| `& \| ^ << >> ~` | Bitwise on integers: and, or, exclusive or, shifts, and `~x` (every bit flipped, `-x - 1`) |
| `.. ..=` | Ranges |
| `∇` | Optional alias for `grad` |

Note: the vision document used separate `.*` and `.+` element-wise operators. v0.1 drops them — `*` and `+` are element-wise on tensors, and `@` is the only matrix product.

### 4.7 Statements & Comments

- Newline ends a statement. No semicolons.
- An expression continues to the next line when the line ends with an operator, comma, or open bracket, or the next line starts with `|>` or `.`.
- `//` line comments, `/* */` block comments, `///` doc comments.

---

## 5. Type System

### 5.1 Scalars

| Types | Notes |
|---|---|
| `i8 i16 i32 i64`, `u8 u16 u32 u64` | Integers |
| `f16 bf16 f32 f64` | Floats |
| `f8` | Storage/inference only; arithmetic upcasts |
| `bool`, `char`, `str` | `str` is UTF-8 |

No implicit numeric coercion. `"1" + 1` is a compile error; `x as f32` converts explicitly.

Whole numbers have every method floats have plus `mod`, `is_even`, `is_odd`, `bit_length`, `count_ones` (`bit_count`, `popcount`) and `reverse` (of an ordering); a float has none of these, and `zyth check` says so before running (E0103, item 176, 2026-12-21; before, `t.mod(4.0)` on a float passed the check and stopped the program): for `mod` it points to `%` (which keeps the sign of the left side; `((a % b) + b) % b` has the sign of `b`), for the others to `t.to_int()`. Other unknown methods and fields of numbers and bools are E0103 with the nearest name (`t.sqr()`: did you mean `sqrt`?; a bool has only `to_string`).

Defaults: an integer literal is `i64`; a float literal is `f64` (as in Python, Mojo and Julia, so `0.1 + 0.2` prints `0.30000000000000004` everywhere); tensor elements default to `f32` (as in PyTorch and JAX), so `tensor.from([1.0, 2.0])` is `f32`. A literal takes the type its context asks for: `let y: f32 = 0.1`, `w * 0.5` on an `f32` tensor. A single number declared `f32`, `f16` or `bf16` is checked as that type but computed and printed as `f64` (`let y: f32 = 0.1` prints `0.1`); its precision applies when it meets a tensor, whose element type it takes. A float meeting an integer or bool tensor is the exception: the result is `f32` (`tensor.from([1, 2, 3]) / 2.0` is `[0.5, 1.0, 1.5]`), as in JAX and PyTorch; an integer meeting an integer tensor keeps it integer (`/` divides as for two `i64` numbers). This is how JAX treats Python numbers ("weak types"); it keeps compiled and interpreted results identical and printed numbers readable.

### 5.2 Compound Types

```zyth
let t: (i32, str) = (1, "a")          // tuple
let a: i32[4] = [1, 2, 3, 4]          // fixed-size array
let v: i32[] = [1, 2, 3]              // growable list
let m: map<str, i32> = { "a": 1 }
let s: set<str> = set(["a", "b"])
```

### 5.3 Structs, Enums, Traits

```zyth
struct Point {
    x: f32
    y: f32
}

enum Activation {
    ReLU
    GELU
    LeakyReLU(slope: f32)
}

trait Trainable {
    fn forward(self, input: tensor) -> tensor
    fn params(self) -> tensor[]

    // Default methods
    fn param_count(self) -> i64 = self.params().map(|p| p.size()).sum()
}

impl Trainable for MyModel {
    fn forward(self, input: tensor) -> tensor { ... }
    fn params(self) -> tensor[] { ... }
}
```

No classes, no inheritance. Composition plus traits.

### 5.4 Generics

```zyth
fn normalize<T: Float>(x: tensor<T>) -> tensor<T> = (x - x.mean()) / x.std()

fn train<M: Trainable>(model: mut borrow M, data: stream<Batch>) { ... }

fn fit<M, O>(model: mut borrow M, opt: O) where M: Trainable, O: Optimizer { ... }

struct Pair<A, B> {
    first: A
    second: B
}
```

Supported in v0.1: type parameters, trait bounds, `where` clauses, associated types, const generics (dimensions — see Section 6), type aliases.

Not supported (by design): template metaprogramming, specialization, higher-kinded types, user-written variance annotations.

### 5.5 Optionals & Results

```zyth
let maybe: ?tensor = cache.get(key)             // no null
let value = maybe ?? tensor.zeros(10)           // default

fn load(path: str) -> Result<Model, IOError> {
    let bytes = fs.read(path)?                  // propagate error
    return Ok(Model.decode(bytes)?)
}

match load("m.zyth.model") {
    Ok(m)  => m.run(x)
    Err(e) => print("failed: {e}")
}
```

No exceptions. Unrecoverable bugs call `panic(...)`, which terminates the current task.

A `match` whose arms expect a Result (`Ok(..)`, `Err(..)`) also takes a function that gives its value directly and stops on failure, as `net.get` does: the value is the `Ok`, and when the matched expression is a method or module call (`net.get(u)`, `server.call(...)`), its failure is the `Err` with the error's text, instead of stopping the program.

**Catching any failure in a block: `try { ... }` (2026-12-01).** `let r = try { step(m) }` runs the block and gives a `Result`: `Ok(value)` with the block's value, or `Err(e)` with whatever made it fail, anywhere inside, however deep: a missing map key, an index out of range, a failed database call, `.unwrap()` on `None`, `panic(...)`. It is a value, not a throw: nothing unwinds past the `try`, and the rest of the program goes on. A block whose value is already a `Result` gives that `Result` (`try { load(p) }` is not `Ok(Ok(..))`), and `x?` inside the block ends the block with that `Err`, so `try { parse(a)? + parse(b)? }` gives the first failure. The block is a closure: `return v` ends the block with `Ok(v)`; `break` and `continue` cannot leave it (E0212); variables of the enclosing code can be read and changed in it. Three things are never caught, because they are not the block's failure: `exit(...)`, Ctrl-C inside `term.interruptible`, and a cancellation from outside (the task running the block, or a `scope` around it, was cancelled). `try` is a word only before `{` or `(`: a function or variable named `try` is still allowed.

```zyth
let r = try {
    let a = lookup(m, "a")
    let b = lookup(m, "b")      // m has no "b": the block stops here
    a + b
}
match r {
    Ok(v)  => print("sum {v}")
    Err(e) => print("{e.kind}: {e} at {e.place}")   // runtime panic: key "b" not found at main.zyth:2:14
}
```

**Every runtime failure can be caught (2026-12-04, checked by tests/app/catch/catch.zyth).** `try { }` and `match f()` (on any call: a method, a module's function or the program's own) give `Err` with `e.place` and `e.trace` for each of: an index out of range, a missing map key, a type fault in a callback given to a built-in, a failure inside a `go` task or a `task.detach` task (seen at `t.join()`; a detached task's failure is also printed when it happens, since nothing may join it), division or remainder by zero, integer overflow, `.unwrap()` on `None` or `Err`, a failing SQL statement, a send on a closed channel, a tensor shape mismatch, an index out of bounds in a `kernel fn`, recursion deeper than 3,000 calls, and a size too big for the computer's memory (`"ab".repeat(n)`, `[0] * n`, `xs.repeat(n)`, `pad_left`/`pad_right`, a format width or precision, the shape given to `tensor.zeros`/`ones`/`full`/`rand`/`randn`: refused before anything is made, since an allocation that fails ends the process without a way back). A crash inside Zyth's own code (a Rust panic in a built-in, a bug in Zyth) is turned into an error at the call, code E0905 "internal error in zyth", whose message names the Rust file and line; the program goes on. A GPU that runs out of memory in a tensor operation (fused element-wise chains included) is E1051 "out of GPU memory", naming the GPU and the sizes; a pending fused result stays pending and is computed by a later use once memory is free (2026-12-12; it was E0905 before). Not caught, by design: `exit(...)` (the program asked to end), Ctrl-C and other signals, a cancellation from outside the block, and the operating system ending the process (out of memory killed, `kill -9`). Times given to built-ins (`sleep`, `timeout:`, `scope(timeout:)`) that are negative, NaN or enormous no longer crash: they count as 0 or as 100 years.

**Errors that carry their place (2026-12-01).** An error value stays text (`print("failed: {e}")`, `e == "timed out"`, `e.contains("key")` work as before), and an error made while the program runs also knows where it was made:

| Field | Value |
|---|---|
| `e.message` | the text (`e` itself) |
| `e.kind` | what kind of failure, in words: the title of its code (`zyth explain`), such as `"index out of bounds"`, `"runtime panic"`, `"timed out"`; `"error"` for an `Err(...)` the program made |
| `e.code` | its code, such as `"E0411"` (`""` for an `Err(...)` the program made) |
| `e.file`, `e.line`, `e.column` | where it was made (line and column from 1) |
| `e.place` | the same as `"file:line:column"` |
| `e.trace` | the chain of calls, innermost first, each `"name at file:line:column"`: the function that failed and where it was called, out to the program's top level (the block of a `try` shows as `"try block"`) |

These errors know their place: what `try { }` catches (where it failed); what `match f() { Err(e) => .. }` turns into `Err` (§5.5 above); and every `Err(text)` a call gives, a built-in one (`"x".parse_int()`, `fs.read(p)`) or one written in the program (`return Err("empty name")`), at that call. An error passed on (`?`, `return Err(e)`, stored and returned later) keeps the place where it was made. A new text made from one (`"load failed: {e}"`) is plain text. Any text answers these fields (so code that reports an error never fails itself): text that is not such an error gives itself as `message`, `"error"` as `kind`, and `""`, `0` and `[]` for the place and trace. The checker knows the fields on `str` (`e.line` is `i64`, `e.trace` is `str[]`). How it works: a table next to the text, keyed by the text's memory (every copy of the value shares it), with entries dropped with the text; an `Err` made by a call costs one table entry, a value that is not an `Err` nothing.

An optional compares with a plain value of its kind: `Some(3) == 3` is true and `None == 3` false (Swift's rule), so `xs.pop() != "("` means what it says. Where a plain value is needed (arithmetic and orderings, `as`, an index, a field or method the optional does not have, unpacking with `let (a, b) = ...`, a function result or argument of a plain type), an optional or Result is unwrapped, and the program stops with an error if there is no value, as Python's exceptions do. In a function whose written result type is a plain value (`-> i64`, `-> str[]`, or none), `x?` stops with the error (as `x.unwrap()`). Strict mode wants each of these written (`?`, `.unwrap()`, `??`): E0223.

### 5.6 Type Aliases

```zyth
type Image = tensor<f32, [3, 224, 224]>
type Batch<B> = tensor<f32, [B, 3, 224, 224]>
type Matrix<T, M, N> = tensor<T, [M, N]>
type Vector<T, N> = tensor<T, [N]>
```

`Matrix` and `Vector` are aliases in the prelude, not separate types.

---

## 6. Tensors & Shape Checking

Zyth's headline feature.

### 6.1 The Tensor Type

```
tensor<DType, Shape> on Device
```

- **DType:** any float or integer scalar type.
- **Shape:** a list of dimensions. Each dimension is one of:
  - a literal: `784`
  - a symbolic dimension: `B`, `T` (unified across a function signature)
  - a runtime dimension: `_` (checked when the value is created or crosses a typed boundary)
- **Device:** `cpu`, `gpu`, `gpu(n)`, and `npu` (inference only; roadmap M12). Omitted means "inferred / any".

```zyth
let w: tensor<f32, [784, 256]> = tensor.randn(784, 256)
let x: tensor<f32, [B, 784]>                       // B is symbolic
let y: tensor<f32, [_, 784]> = data.load()         // runtime-sized
let g = tensor.zeros(1024, 1024) on gpu
let t = tensor<f32>([[1, 2], [3, 4]])              // shape [2, 2] inferred from literal
```

### 6.2 Shape Rules

The type checker knows the shape rules for every built-in operation:

| Operation | Rule |
|---|---|
| `a @ b` | `[..., M, K] @ [..., K, N] → [..., M, N]`; batch dims broadcast |
| `a + b`, `a * b` | NumPy broadcasting rules |
| `x.T` | Swaps the last two dims |
| `x.reshape(...)` | Element count must match (statically if known, else at runtime) |
| `x[0:3, :]` | Slicing computes the result shape |
| `concat([a, b], axis: n)` | All other dims must match |
| reductions (`sum`, `mean`, ...) | Remove or keep the reduced axis |
| `a < b`, `a == b`, ... | Element-wise on tensors (a bool tensor of the broadcast shape), whatever the static type: a tensor held as `any` compares element-wise too, and the checker types such a comparison (an `any` side meeting a number, a bool or another `any`) as unknown, not as one bool, so `(v >= 5.0).sum()` is taken (2026-12-22, STATUS item 224) |

```zyth
let a = tensor<f32, [3, 4]>.randn()
let b = tensor<f32, [5, 6]>.randn()
let c = a @ b
// error[E0401]: matmul dimension mismatch
//   a: [3, 4]
//   b: [5, 6]
//        ^ expected 4, found 5
```

### 6.3 Symbolic Dimensions

```zyth
fn forward(self, x: tensor<f32, [B, 784]>) -> tensor<f32, [B, 10]> {
    return relu(x @ self.w1) @ self.w2
}
// B is inferred at each call site; the checker proves the output is [B, 10].
```

### 6.4 Runtime Dimensions

When a shape cannot be known statically (data loaded from disk, user input), use `_`. The runtime checks it at the first typed boundary and reports where the mismatch came from:

```zyth
let batch: tensor<f32, [_, 784]> = data.next()
model.forward(batch)          // OK: [_, 784] matches [B, 784] with B = runtime value
```

Design rule: static checking must never reject a correct program. When a shape can't be proven, the checker inserts a runtime check — it does not raise an error.

### 6.5 Dtype & Device Checking

```zyth
let w: tensor<f16, [1024, 1024]> on gpu = ...
let x: tensor<f32, [1024]> on cpu = ...
let y = w @ x
// error[E0402]: dtype mismatch: f16 @ f32 — use x.to(f16)
// error[E0403]: device mismatch: gpu @ cpu — use x.to(gpu)
```

A model has a device too: a new one is on the CPU, and `m on gpu`, `m.to(d)`, `m.gpu()` and `m.cpu()` move its weights. A float tensor given to a model (calling it, `forward`, or its own methods) must be on the model's device, and what it returns is there (E0403 before running, with the move as a fix). Integer tensors (token ids, indexes) may stay on the CPU: the weights they pick are moved to them. A model whose own fields put weights on several devices (tensor- and expert-parallel layers) has no single device and is not checked this way. Batches from `zyth.data` (`stream.batches(n)`, text data) are stacked on the device their items were on, which for data read from files is the CPU.

**Devices.** `gpu` is the first GPU (`gpu(0)`), `gpu(i)` the i-th, `gpu("best")` the one with the most compute units, then the most memory; `gpu("nvidia")`, `gpu("amd", 1)`, `gpu("intel")`, `gpu("apple")` and `gpu("any", i)` pick by maker (E0901 names every GPU present when there is no such one). `gpu_count()` counts them and `zyth doctor` lists each with the backend that runs it. On Linux one program drives GPUs of several makers at once: NVIDIA GPUs through CUDA and AMD GPUs through HIP get the first numbers, then every other GPU through wgpu (Vulkan), so on a machine with an NVIDIA and an Intel GPU `gpu("nvidia", 0)` and `gpu("intel", 0)` both work in one program. Each backend is loaded at the first use of one of its GPUs, not at start. Operations need their operands on one device, whatever the backends (E0403, with the move as a fix); `x.to(gpu(1))` between GPUs of two backends, or between two wgpu devices, copies through host memory (between CUDA GPUs it is a direct copy). On a wgpu device the CUDA-only parts (fusion of element-wise chains, f16/bf16/fp8 storage, cuBLAS) are not used, so it computes as the wgpu build does. `ZYTH_GPU=0` puts every `gpu` tensor on the CPU. `WGPU_BACKEND` (wgpu's own variable: `vulkan`, `gl`, `dx12`, `metal`, or several separated by commas, in any case) limits the wgpu adapters to those backends, for `zyth.gfx` and for tensors on wgpu alike (CUDA and HIP GPUs are not affected: `ZYTH_CUDA=0` turns CUDA off); `WGPU_ADAPTER_NAME` keeps the adapters whose name contains it; a value naming no backend is warned about and every backend is tried. `zyth doctor` prints a `wgpu:` line with the backends tried and the adapter used, with its backend (`wgpu: backends gl (WGPU_BACKEND=gl); uses D3D12 (NVIDIA GeForce RTX 5080 Laptop GPU) through gl`).

**NVIDIA GPUs (CUDA 12 or 13).** The CUDA backend needs the NVIDIA driver (`libcuda.so.1`) and the cuBLAS, cuBLASLt and NVRTC libraries of CUDA 12 or CUDA 13; they are loaded when the first `gpu` tensor is made, so `zyth` itself has no CUDA dependency and runs on the CPU (or through wgpu) without them. For each library Zyth tries, in order, the directories in `ZYTH_CUDA_PATH` (separated by `:`), `$CUDA_HOME/lib64`, `$CUDA_PATH/lib64`, `/usr/local/cuda/lib64`, the system loader's path, and the NVIDIA wheels of the active Python environment (`$VIRTUAL_ENV`, then `$CONDA_PREFIX`: `lib/python3*/site-packages/nvidia/cu13/lib` and `.../cu12/lib` as PyTorch installs them, and `.../nvidia/cublas/lib`, `.../nvidia/cuda_nvrtc/lib`); in each directory `.so.13`, then `.so.12`, then the plain `.so`. CUDA 13 is skipped when the driver is older than CUDA 13.0 or the GPU's compute capability is below 7.5 (CUDA 13 dropped those GPUs); a plain `libcublas.so` or `libnvrtc.so` that links to a skipped version is skipped too, and when nothing else loads, `cuda: not used:` says where CUDA 13's library was found and why it is not used (for example `this GPU is compute capability 7.0 and CUDA 13 dropped GPUs below 7.5`). A CUDA 13 toolkit runs on an older driver through the toolkit's forward-compatibility `libcuda` (`/usr/local/cuda-13.0/compat`, which NVIDIA's CUDA images put on the loader path) where the GPU supports it. NVRTC's builtins library is loaded from beside NVRTC, so the libraries of a Python environment work without `LD_LIBRARY_PATH`. Kernels are compiled to PTX for an architecture NVRTC supports (`nvrtcGetSupportedArchs`): the built-in kernels for NVRTC's oldest (5.2 with CUDA 12, 7.5 with CUDA 13), tensor-core kernels and the LLM engine for the GPU's own or the newest NVRTC has below it; the driver compiles PTX for the GPU, so Blackwell GPUs (compute capability 12.0) run them. When a driver is there but a library is not found, `zyth doctor` prints `cuda: not used:` with the places it looked, and with `ZYTH_CUDA=1` a program prints the same note when it first uses the GPU; the note names `ZYTH_CUDA_PATH`.

Element-wise operations and comparisons on two different dtypes convert the narrower side (bool, then integers, then floats; narrower then wider), as NumPy and PyTorch do: `(p > 0.5) == y` with a float `y` compares in f32. `@`, `concat` and `where` need one dtype, and strict mode wants every conversion written: `x.to(bf16)`, or the `@mixed_precision` annotation (Section 11). Numbers of two kinds (`f32 * f64`) give the wider one; strict mode wants a cast.

### 6.6 Shape Error Provenance

Every shape error explains where each conflicting dimension came from:

```
error[E0401]: matmul dimension mismatch
  --> train.zyth:14:22
   |
14 |     let logits = h @ self.head
   |                  ^^^^^^^^^^^^^ [64, 512] @ [256, 10]
   |
   = note: 512 comes from `Linear(784 -> 512)`        at model.zyth:4
   = note: 256 comes from `Linear(256 -> 10)`         at model.zyth:6
   = note: 64  comes from `data.batch(64)`            at train.zyth:3
   = help: change line 6 to `Linear(512 -> 10)`
```

The same provenance is available to the editor (Section 17.1) and to AI tools (Section 16).

### 6.7 Tensor Operations (Prelude)

Creation: `zeros ones full randn rand arange linspace eye from`

`tensor.from(data)`, also written `tensor(data)` (PyTorch's `torch.tensor`), makes a tensor of a number, a bool, a range, a tensor, or lists and tuples of those nested to one depth with rows of one length (`[0..2, 2..4]` is `[[0, 1], [2, 3]]`; tensors among the items are stacked). Its dtype is f32 when a float is in it, bool when every item is a bool, otherwise i64 (`tensor.from(5)` is an i64 tensor, as `[5]` is); `dtype: f64`, or a dtype as the second argument (`tensor.from(xs, f64)`), chooses another. The checker and the program refuse the same things with the same codes: text, maps, sets (no order: `s.to_list().sorted()`), options and other values are E0201, items at different depths (`[1, [2]]`) or rows of different lengths are E0406, a second value is E0202, no value E0204 (2026-12-12; before, `tensor(xs)` passed the check and failed when run).
Math: `exp log sqrt sin cos tanh abs clamp pow`
Reductions: `sum mean std var min max argmin argmax`
Shape: `reshape view transpose permute squeeze unsqueeze flatten concat stack split`
Linear algebra: `@ matmul dot outer` (more in `zyth.math.linalg`)
NN functions: `relu gelu silu sigmoid softmax log_softmax layer_norm dropout cross_entropy mse attention`. `attention(qkv, heads: h, causal: true)` is multi-head scaled dot-product attention on a packed `[B, T, 3D]` projection, giving `[B, T, D]` (on an NVIDIA GPU of compute capability 8.0 or newer, a bf16 `qkv` with heads of 32, 64, 96, 128 or 256 values and no gradient wanted runs as one FlashAttention-2 style kernel: bf16 tensor cores, f32 softmax, the scores never written to memory; also an f32 `qkv` inside `@mixed_precision(compute: bf16)`, with an f32 result. On an H100 SXM it takes 0.074 ms for B 8, T 1,024, 12 heads of 64, causal, against 0.077 ms for FlashAttention-2 in PyTorch 2.4.1 on the same layout; across heads of 64 and 128, T 1,024-4,096, with and without the mask, 0.90-1.06x FlashAttention-2's speed; heads of 256 (B 2 T 4,096 8 heads) 0.521 / 0.838 ms causal / not against FlashAttention-2's 0.542 / 0.855, B 8 T 1,024 3 heads 0.079 / 0.102 against 0.081 / 0.096. With gradients (heads of 32 to 128 or 256 values) a FlashAttention-2 style backward kernel computes them: forward plus backward on the H100, B 8 T 1,024 12x64 causal 0.66 ms against 0.91 ms for PyTorch's FlashAttention-2, B 4 T 4,096 8x64 1.64 / 2.41 ms (causal / not) against 1.91 / 2.57, 8x128 3.13 / 4.71 against 3.39 / 4.58, B 2 T 4,096 8x256 3.36 / 5.11 against 3.63 / 5.09; B 8 T 1,024 3x256 0.84 / 1.97 ms not causal; on GPUs with 99 KB of shared memory a block (8.6, 8.9) heads of 256 use a 32 x 32 tile: B 4 T 1,024 8x256 on an RTX 3090 at 100 W 29 ms against 771 ms for the composite formula); `x.linear(w, bias: b)` is `x @ w + b` as one operation. Both are defined by their composite formulas; implementations may fuse them. Two recurrent operations for Gated DeltaNet layers, both differentiable: `x.causal_conv(w)` is a causal depthwise convolution of `x` `[B, T, C]` with `w` `[C, K]` (`y[t, c] = sum_j w[c, j] * x[t - K + 1 + j, c]`, zeros before the start); `q.delta_rule(k, v, g, beta)` is the gated delta rule from a zero state over q, k `[B, T, H, dk]`, v `[B, T, H, dv]`, log-decay g and beta `[B, T, H]`: per head, `S = exp(g_t) S`, `S += beta_t k_t (v_t - S^T k_t)^T`, `o_t = S^T q_t`, giving `[B, T, H, dv]`.
Element-wise chains are fused: on NVIDIA GPUs into one generated kernel (Section 3), and on the CPU a chain of `+ - * /` over f32 tensors of one shape (64K elements or more) and numbers, written with names and literals, runs as one pass over blocks of 2,048 elements; `y = x * 2.0 + b` writes into `y`'s memory when nothing else holds it. Each element gets the same f32 operations in the same order, so the values are those of the separate operations (measured on the M4, 16M elements: 3.66 → 2.56 ms; Mojo's hand-fused loop 2.05).
Named axes: `einsum("bhqd,bhkd->bhqk", q, k)` multiplies and sums over axes labeled by letters (a letter repeated in one operand takes its diagonal; without `->` the output is the letters used once, in alphabetical order; no `...`). The checker checks that each letter has one size wherever it is used (E0401), that each operand has one letter per axis (E0403), and gives the result's shape. It is built from `permute`, `reshape`, `matmul` and `sum`, so it has gradients and runs on GPUs.
Gather and scatter: `x.gather(axis, index)` (the result has the index's shape), `x.scatter(axis, index, src)`, `x.scatter_add(axis, index, src)`, `x.index_add(ids, rows)` (`out[ids[k]] += rows[k]`) and `x.index_select(ids)`, each with a gradient; together they route tokens to experts and back.

### 6.8 Sparse Tensors

`tensor.sparse_coo(indices, values, shape: [m, n])` (`indices` is `[2, nnz]`: rows, then columns), `tensor.sparse_csr(row_ptr, cols, values, shape:)`, and `x.to_sparse()` (the nonzero entries of a 2-D tensor) store only the nonzero entries. `s @ dense` (a vector or a matrix) and `s.to_dense()` are built from `index_select` and `index_add`, so they have gradients with respect to the values and the dense operand and run on GPUs; also `s.t()`, `s.csr()` (row pointers, columns and values sorted by row), `s.nnz`, `s.shape`, `s.values`, `s.indices`, `s.mul(k)`.

### 6.9 Low-Precision Types and Quantization

Besides `f16`, `bf16`, `f32`, `f64` and the integer types, tensors can be `fp8_e4m3` (also `f8`: 4 exponent and 3 mantissa bits, finite, up to 448), `fp8_e5m2` (5 and 2 bits, up to 57344; values past it saturate) and `i4` (also `int4`: -8 to 7; `int8` is `i8`). `x.to(fp8_e5m2)` rounds to the nearest value the type can hold. The fp8 types are storage types: arithmetic on them happens in f32, and the checker types the result as f32 (so `x.to(f8) * 2.0` is a `tensor<f32, ...>`). The exception is the product of two fp8 tensors (either format on each side, so E4M3 activations can multiply E5M2 gradients), which multiplies the fp8 values themselves and gives f32: on NVIDIA GPUs of compute capability 8.9 or newer (Ada, Hopper) on fp8 tensor cores through cuBLASLt, except E5M2 by E5M2, which those do not take; that one, and every fp8 product on older GPUs, runs on bf16 tensor cores (fp8 values are exact in bf16); on the CPU in f32. On the GPU both fp8 formats take one byte a value and are rounded there as on the CPU; slices and transposes stay on the GPU. Hopper's fp8 tensor cores add up with fewer bits than f32 (about 14), so products differ from f32 sums of the same values by up to about 3e-4 of the largest. Measured on an H100 SXM: 8192 x 8192 products at 1,276-1,323 TFLOP/s in fp8 E4M3 (PyTorch 2.4's `_scaled_mm`: 1,125), 1,341 for E4M3 x E5M2, 649 for E5M2 x E5M2 (on bf16 tensor cores), against 782-804 in bf16 and 52 in f32.

`x.quantize(int4 | int8 | fp8_e4m3 | fp8_e5m2, block: 32)` stores the tensor as values of that type plus one scale per run of `block` values along the last axis (the largest of them maps to the type's largest value; scales are kept in f16, as GGUF does). The result has `dequantize()`, `bytes` (the packed size: int4 two values a byte), `values`, `scales`, `block`; `x @ q` multiplies by the dequantized matrix, on the device of `x`. On an NVIDIA GPU, int4 weights `[k, n]` stay packed there (two values a byte, made at the first product) and multiply an f32 `x` of up to 16 rows without expanding them (no gradient through this path): a block of 256 threads reads 128 contiguous bytes of weights per row and adds its partial sums once. Measured with `[k, n] = [8192, 8192]` weights (37.7 MB in int4, 268 MB in f32), against the f32 product of the expanded weights already on the GPU: on an H100, 1 row 0.063 against 0.100 ms, 4 rows 0.069 against 0.101, 16 rows 0.206 against 0.142; on the RTX 3090, 0.56 against 1.01, 0.67 against 0.81, 1.87 against 1.99. Expanding the weights at each product, the way before, took 174 ms for `[4, 4096] @ [4096, 4096]`. Measured on 64 × 256 normal values, block 32: int4 9,216 bytes (f32: 65,536), relative error 9.6%; int8 17,408 bytes, 0.54%; fp8_e4m3 2.4%; fp8_e5m2 4.8%.

`@mixed_precision(compute: fp8)` rounds the inputs of f32 matrix products inside the function to fp8_e4m3 with one scale per tensor (so the largest value is 448) and adds up in f32; gradients pass straight through the rounding. On a GPU, products that need no gradient run on fp8 tensor cores (scaling and rounding on the GPU each time: 383 TFLOP/s at 8192 on the H100, 7x f32). Training products (`[..., K] @ [K, N]` with gradients, as in `Linear`, on an NVIDIA GPU) are trained in fp8 as torchao's float8 does: the forward product of E4M3 values, the backward products of the gradient in E5M2 with the saved E4M3 inputs, each tensor with its own scale from its largest value, found and applied on the GPU (on fp8 tensor cores where present, else the rounded values multiplied in f32); the backward pass keeps the fp8 copies (1 byte a value). `ZYTH_FP8_TRAIN=0` goes back to straight-through rounding. Other products with gradients, and the CPU, multiply the rounded values in f32 (the numbers of FP8 tensor cores, not their speed). Measured on an H100 SXM (feed-forward block 4096 -> 16384 -> 4096, batch 8,192): 11.9 ms a training step in fp8, 13.0 in bf16, 12.7 for torchao float8 with `torch.compile`; loss after 20 steps 0.40324 against bf16's 0.40268. `compute: bf16` uses bf16 tensor cores on GPUs that have them.

### 6.10 GPU Kernels (`kernel fn`)

A `kernel fn` is a GPU function written in Zyth. It runs once per thread, and `launch` starts it (`kernel` is a keyword only before `fn`):

```zyth
kernel fn total(x: tensor<f32>, out: mut tensor<f32>) {
    var buf = shared(f32, 256)          // memory shared by the threads of a block
    let t = thread.x
    let i = thread.global               // block.x * block_dim.x + thread.x
    buf[t] = if i < x.len() { x[i] } else { 0.0 }
    sync()                              // wait for every thread of the block
    var step = 128
    while step > 0 {
        if t < step { buf[t] += buf[t + step] }
        sync()
        step = step / 2
    }
    if t == 0 { atomic_add(out, 0, buf[0]) }
}
total.launch(x, out, threads: x.len(), block: 256)     // or grid: (gx, gy), block: (bx, by)
```

- **Parameters** are tensors (`mut` to write them; f32 or i64 elements), integers, floats and booleans. Tensors are passed whole: `x[i]` reads element i of the data, `x[i, j]` indexes by the tensor's shape at launch, `x.len()` is its number of elements. Writes change the tensor in place.
- **The body** uses `let`/`var`, arithmetic, comparisons, `as`, `if` (also as a value), `for i in a..b`, `while`, `loop`, `break`, `continue`, `return`; `thread`, `block`, `block_dim`, `grid_dim` (`.x`, `.y`, `.z`; `thread.global`, `.global_y`, `.global_z`); `shared(f32 | i64, n)`; `local(f32 | i64, n)` (a thread's own array, up to 256 elements, starting at zeros: in registers on a GPU when indexed by the variables of loops with written bounds of up to 64 steps, which are unrolled); `sync()`; `atomic_add(t, i, v)`; and `exp log sqrt abs min max pow floor ceil sin cos tanh asin acos atan atan2`. Anything else (text, collections, closures, calls of other functions, decisions) is E0250, reported by the checker before the program runs.
- **Where it runs.** On `gpu` tensors with an NVIDIA GPU it is compiled to CUDA C and run through NVRTC (compiled once per signature, and cached on disk like the fused kernels); on a Mac (Apple GPUs) it is compiled to Metal Shading Language and run as a Metal compute pipeline on the tensors' own Metal buffers, with bf16 tensors and the same bounds checks as on NVIDIA GPUs (`ZYTH_METAL_KERNELS=0` keeps WGSL; a kernel Metal cannot run, such as one with more than Metal's 32 KB of shared memory or an `atomic_add` on an i64 tensor, runs through WGSL, or on the CPU for bf16); in browsers and other `--features webgpu` builds it is compiled to WGSL; otherwise it runs on the CPU, thread after thread (with `sync()`, one OS thread per thread of a block), with bounds checks (E0411). The browser build has no threads, so there a kernel with `sync()` (or `shfl_xor`) on CPU tensors runs on WebGPU, its tensors copied there and the `mut` ones copied back; in a browser without WebGPU, or with bf16 tensors, that launch is E0901 saying so. On an NVIDIA GPU, tensor indices are checked too: the first index outside its tensor stops the launch's reads and writes there and is reported after the launch as E0411, pointing at the index (`launch(..., checked: false)` or `ZYTH_KERNEL_CHECKS=0` removes the checks, which cost nothing measurable in a 16M-element saxpy and about 50% in the FlashAttention example). On WebGPU (WGSL: Vulkan, DX12, GL, browsers) the checks work the same way and give the same E0411 (the smallest index at the first site found; an index inside the `if` value branch not taken does not count), for kernels of up to 6 tensors (the error words take one of the 8 storage buffers WebGPU promises; a kernel of more tensors runs there unchecked). Only the flat offset is checked on a GPU (`x[i, 3]` of a `[2, 3]` tensor is reported as index 6 of 6 elements; the CPU names the dimension). `shared` and `local` arrays, and the reads inside `mma`/`copy_async`, are not checked on a GPU; unchecked, WebGPU keeps out-of-range accesses inside the buffer (a read gives 0 or another element of it, depending on the driver). WGSL has no 64-bit integers, so on WebGPU an i64 tensor element is two 32-bit words (low word first, as the tensor holds it on the GPU) and a kernel's whole numbers are 32-bit (scalar arguments must fit, as before): a read takes the low word and a write stores the value with its sign word, so i64 tensors give the CPU's results wherever the values fit in 32 bits (2026-12-22, item 133; before, 8-byte elements were read as 32-bit words and the results were wrong). With checks on, reading an element that needs more than 32 bits stops the launch with E0901 naming the element and its value ("element 2 of `x` (5000000000) does not fit in 32 bits in kernel `copy` on WebGPU ..."); with `checked: false` it gives its low 32 bits. Arithmetic that overflows 32 bits wraps there (the CPU, CUDA and Metal compute in 64 bits). `k.cuda(args...)`, `k.wgsl(args...)` and `k.msl(args...)` return the generated code.
- **Measured** (RTX 3090 capped at 100 W, 16M-element `saxpy`): 0.44 ms per launch, 460 GB/s; the same `x * 2.0 + y` with built-in operations takes 3.9 ms, because it makes new tensors. Checked: the generated WGSL of the test kernels validates with naga, and runs in headless Chromium on SwiftShader's WebGPU with the same output as CUDA and the CPU.
- **Tensor cores.** A warp (32 threads, lane `thread.lane`) multiplies 16 x 16 tiles together: `let acc = mma_acc()` is its f32 accumulator (8 elements a thread, starting at zeros); `mma(acc, a, a_off, lda, b, b_off, ldb)` adds A @ B, where A is the 16 x 16 tile of `a` at flat offset `a_off` with rows `lda` apart (B likewise), with inputs rounded to tf32; `mma_bf16(...)` rounds them to bf16 instead (twice the speed on NVIDIA GPUs); `let qa = mma_a(a, off, ld)` (or `mma_a_bf16`) keeps an A tile in registers for `mma(acc, qa, b, b_off, ldb)`; `mma_store(acc, out, off, ld)` writes the tile; `acc[e]` is the element at row `mma_row(e)`, column `mma_col(e)` of the tile (the layout of NVIDIA's `mma.sync`), so a softmax or a scale can work on the accumulator. `a`, `b` and `out` are f32 tensor parameters or f32 shared or local arrays. Every thread of the warp takes part (blocks of a multiple of 32 threads). On NVIDIA GPUs of compute capability 8.0 or newer these are `mma.sync` instructions; on Apple GPUs they are `simdgroup_matrix` products (each 16 x 16 tile as four 8 x 8 ones; the accumulator keeps NVIDIA's layout, moved into Apple's and back by shuffles; on an M4 the 1024 x 1024 tile product of `bench/metal/kernels.zyth` runs at about 1,100 GFLOP/s, against 126 through WGSL); elsewhere each thread computes its own 8 elements with the same roundings, so the values agree up to the order of the additions. Measured (`examples/showcase/flash_attention_tc.zyth`, the attention below on tensor cores, 96 heads x 1,024 tokens, causal): on an H100 SXM 0.30 ms with tf32 and 0.32 ms with bf16, against 0.70 ms for the f32 kernel below, 0.62 ms for PyTorch 2.4's default f32 attention and 0.09 ms for its FlashAttention-2 in bf16 (written with `ldmatrix`, asynchronous copies and register-resident tiles, which `kernel fn` does not have); on the RTX 3090 (100 W, a busy desktop GPU, so ±20%) 3.1-6.0 ms with tf32 and 4.5-4.9 ms with bf16, against 8.2-10 ms for the f32 kernel.
- **bf16 data, asynchronous copies, shuffles** (what FlashAttention-2's speed needs). Tensors may be `bf16` (on NVIDIA GPUs their 16 bits; read as f32, written rounded to nearest even) and so may shared arrays (`shared(bf16, n)`). `copy_async(dst, dst_offset, src, src_offset, n)` copies `n` elements of a tensor into a shared array (zeros past the tensor's end); the copies are done once `copy_wait()` has run (`copy_commit()` closes a group, `copy_wait(k)` waits for all but the newest `k` groups, so the next tile can load during work on this one); on NVIDIA GPUs 8 bf16 or 4 f32 values are one `cp.async` of 16 bytes, on the CPU and WebGPU the copy happens at once. `mma_bf16` reads its operands from bf16 shared arrays with `ldmatrix` (offsets and row strides multiples of 8: checked kernels fall back to element reads otherwise), `mma_bf16_t(acc, a, ..., bt, offset, row_stride)` takes B transposed (rows of `bt` are B's columns: keys for `Q K^T`), `let p = mma_a_bf16(acc)` makes an accumulator the A operand of the next product (its layout already is; no data moves on the GPU), `let y = shfl_xor(x, m)` is the value of `x` in lane `thread.lane ^ m`, and `exp2(x)` is one instruction. `mma_a_bf16(acc)` and `shfl_xor` are run by all threads of the block together, like `sync()` (the CPU and WebGPU exchange the values through block memory). Example (`examples/showcase/flash_attention_fa2.zyth`): FlashAttention-2's forward pass in 200 lines of Zyth, the same values on the CPU and the GPU: on an H100 SXM 0.072 ms for 96 heads x 1,024 tokens of 64 (causal), against 0.073 ms for the built-in `attention` kernel written in CUDA C, 0.075-0.079 ms for FlashAttention-2 in PyTorch 2.4.1, and 0.30 ms for the tensor-core version without these operations.
- **Gradients.** A kernel writes in place and has no gradient of its own; a function that launches one gets one with `@custom_grad` (Section 7.1), typically a second kernel.
- **Example** (`examples/showcase/flash_attention.zyth`): FlashAttention's forward pass (causal, head size 64) in 110 lines: tiles of 64 queries and 32 keys in shared memory, each thread holding 8 rows x 4 dimensions of the output and the running softmax max and sum in `local` arrays. Measured on the RTX 3090 at 100 W, f32, 96 heads of 1,024 tokens: 8.2-9.3 ms, against 7.8 ms for PyTorch 2.4's default f32 attention, 11.1 ms for its memory-efficient kernel, 18.6 ms for its plain one, and 21.8 ms for the same attention from Zyth's built-in operations; FlashAttention-2 in fp16 on tensor cores takes 1.9 ms (kernels cannot use tensor cores yet).

### 6.11 Sharded Tensors

```zyth
let xs: tensor<f32, [B, 512]> on gpus(8) shard [B, _] = x.shard(gpus(8), axis: 0)
let ys = xs @ w                         // each piece times the whole w: still split on B
let loss = xs.map_shards(|p| model(p)).sum()      // data parallelism; gradients reach `model`
let whole = ys.gather()
```

A sharded tensor is split along one axis into pieces, one per device. Element-wise operations and products work piece by piece; a whole tensor on the other side is used by every piece (split the same way when it has the split axis in full). Where the pieces' results must be combined, they are added up: `sum()` and `mean()` over everything or over the split axis, and a product that contracts the split axis. `map_shards(f)` applies a function of one piece to every piece; `gather()` puts the whole tensor back; `shards` are the pieces. The checker follows the layout through operations: two tensors split differently (`gpus(4)` against `gpus(2)`, or other axes) are E0403, a reduction over the split axis gives a whole tensor, and `on gpus(n) shard [B, _]` names the split axis (one per tensor; the others are `_`).

**Several GPUs.** Piece `i` lives on `gpu(i % n)` for the `n` GPUs the computer has, of every backend (`ZYTH_GPUS=k` uses the first k); with one GPU, or none, all pieces are on it (or on the CPU), so a program written for eight GPUs runs, and computes the same numbers, on one. Work on different GPUs runs at the same time; a whole tensor used by every piece is copied to each GPU once while it is unchanged (directly between GPUs, over NVLink where there is one). Sums of the pieces' results go through NCCL when it is installed (`libnccl.so.2`, or the `nvidia-nccl-cu12` package PyTorch brings) and no gradient is needed; otherwise the results are copied and added. `s.all_reduce()` replaces every piece of a sharded tensor whose pieces have one shape (per-GPU partial results such as gradients) by their sum, each on its own GPU; `s.reduce_scatter(axis:)` adds such pieces and splits the sum again along `axis` (the split axis by default), part `i` on piece `i`'s GPU; `s.all_gather()` is a list with the whole tensor on each piece's GPU; `s.devices()` lists where the pieces are. Between GPUs of different backends, between wgpu devices (which share no memory), and between AMD GPUs (RCCL is not used) these collectives move the data through host memory or by copies between GPUs, adding the pieces in the same order, so the results are the numbers one GPU gives; `fit(..., gpus: n)` works the same on any mix of devices. Any tensor can be put on one GPU with `x on gpu(1)` or `x.gpu(1)`; operations need their operands on the same device (E0403). Measured on two H100 SXM GPUs (NVLink): `x [16384, 8192] @ w [8192, 8192]` in f32 with x split in two, 21.2 ms against 42.1 ms on one GPU; `all_reduce` of 256 MB, 0.81 ms (a bus bandwidth of 332 GB/s as nccl-tests counts it). One process drives all the GPUs of one machine; several machines are not supported.

---

## 7. Automatic Differentiation

### 7.1 API

```zyth
let loss = model.forward(x) |> cross_entropy(y)
let grads = grad(loss, wrt: model.params)     // or ∇(loss, wrt: model.params)
opt.step(grads)
```

`grad` returns a gradient value with the same structure (shapes, dtypes) as `wrt`. The checker verifies that `loss` is a scalar.

**Custom gradients.** `@custom_grad(g)` gives a function its own gradient, instead of the one of the operations inside it (for numerical stability, straight-through estimators, gradient clipping):

```zyth
fn softplus_grad(x: tensor<f32>, g: tensor<f32>) -> tensor<f32> = g * sigmoid(x)
@custom_grad(softplus_grad)
fn softplus(x: tensor<f32>) -> tensor<f32> = log(1.0 + exp(x))
```

The function runs without recording its operations, and its result is one step of the graph. In the backward pass `g` is called with the function's arguments, optionally its result, then the gradient of the result, and returns the gradient of each tensor argument: one tensor, or a tuple with one per tensor argument (`none` for one without). The checker checks that `g` exists and takes that many parameters (E0201); a gradient of the wrong shape is E0403 when it is used. The function returns one tensor; tensors it uses that are not arguments (a model's parameters, say) get no gradient through it.

### 7.2 Implementation (v0.1)

- **Reverse-mode autodiff using a tape.** Operations on tensors that require gradients are recorded; `grad` walks the tape backward. This is the proven approach (PyTorch, JAX's eager mode).
- Gradients are defined for every built-in differentiable op. User-defined ops can provide a custom gradient with `@custom_grad`.
- `no_grad { ... }` disables recording (inference, evaluation).
- Frozen parameters: `p.frozen = true` excludes a tensor from `grad`.
- Gradients of gradients (Hessian-vector products) are supported by recording the backward pass.

Compiling the gradient computation ahead of time (instead of building a tape at runtime) is a v2 optimization. User code doesn't change.

### 7.3 Function Transforms

- `vmap(f, in_axes: [0, None], out_axis: 0)`: `f` written for one example works on a batch: each argument with an axis is split along it (the others are passed to every call), `f` runs once per example (each call checks its arguments against `f`'s parameter types), and the results are stacked; tuples of results are stacked element by element. It runs the examples one after another (no fusion).
- `jacobian(f, x)`: the derivative of every element of `f(x)` with respect to every element of `x`, shape `f(x).shape + x.shape` (checked from `f`'s declared result).
- `hessian(f, x)`: the second derivatives of a function with one number as its result, shape `x.shape + x.shape`. Second derivatives go through indexing too: the gradient of a slice is itself differentiable.
- `@checkpoint` on a function: when gradients are recorded, only its result is kept; its activations are freed when it returns and computed again during the backward pass (the inputs of that step are the function's tensor arguments and every parameter it used). The gradients are the same as without it. The function returns one tensor.


---

## 8. Models

`model` is syntax sugar for a struct that automatically implements `Trainable`, collects its parameters, and supports save/load.

```zyth
model Classifier {
    fc1 = Linear(784 -> 256)
    fc2 = Linear(256 -> 10)

    fn forward(self, x: tensor<f32, [B, 784]>) -> tensor<f32, [B, 10]> {
        return x |> self.fc1 |> relu |> self.fc2
    }
}

let m = Classifier() on gpu
m.save("classifier.zyth.model")
let m2 = Classifier.load("classifier.zyth.model")?
```

- `784 -> 256` is layer shorthand meaning "in-features to out-features".
- Layers are callable: `self.fc1(x)` and `x |> self.fc1` are equivalent.
- If `forward` is omitted, the fields are applied in order (sequential model).

---

## 9. Memory Model

### 9.1 Ownership & Borrowing

- Every value has one owner. Assignment of non-copy types moves: `let b = move a`. `move` moves only when a name or `self` follows it (`move a`, `move self.items`); everywhere else it is an ordinary name (since 2026-12-21, item 175): `let move = 3`, a parameter, field, method or function named `move`, `move(x)` (a call), `w.move(1, 2)`, `|move| move + 1`, `for move in moves`. Before, `let move = ...` was `E0014 expected a pattern, found move`. `move(x)` or `move [1]` where nothing is named `move` is E0101 with a note that `move` moves only before a name.
- `borrow T` is a shared reference; `mut borrow T` is an exclusive one.
- A parameter declared `mut T` (or `mut borrow T`) changes the caller's value. A variable passed to it is lent as if written `mut borrow x`, for a function of the same file and (since 2026-12-01) for a function of an imported module (`acc.add(xs, 1)` with `pub fn add(xs: mut i64[], v: i64)` in `acc`; before, a copy went in and the change was lost without a word), and (since 2026-12-05) also for a function imported by name (`use acc.{add}` then `add(xs, 1)`), an associated function (`Model.new(r, g)`) and a method (`m.animate(r, 0, t)`, also through fields: `self.model.animate(r, 0, t)`), of the same file or imported (the receiver itself is not lent again), except a `let` binding (which cannot change) and a variable passed in two arguments of the call (an exclusive borrow is the only access). `mut xs` and `mut borrow xs` as written arguments mean the same. Where the value is copied instead, so the function's changes are lost, the checker warns (W0109) with an edit: a `let` copied into a `mut` parameter (of this file or an imported module), and a function that returns nothing and only changes a parameter that is not `mut` (the edit makes it `mut`).
- The compiler rejects use-after-move and aliasing a mutable borrow.
- **Lifetimes are inferred.** A function that returns a borrow says nothing about where it comes from; its body does. The compiler collects, over every `return` and branch (and through calls of other functions, recursive ones included), which borrowed parameters the result can borrow, and a call borrows exactly those arguments:

  ```zyth
  fn longer(a: borrow str[], b: borrow str[]) -> borrow str[] {
      if a.len() >= b.len() { borrow a } else { borrow b }
  }
  fn second(a: borrow i64[], b: borrow i64[]) -> borrow i64[] = borrow b

  let l = longer(borrow xs, borrow ys)   // l borrows xs and ys
  let s = second(borrow p, borrow q)     // s borrows q only: p can change
  ```

  A borrow is live until the last use of what holds it: a variable, a function's result, a struct field, a list or tuple element, or a collection it was pushed into. Changing the value while it is live is E0303, moving it E0304, returning a borrow of a local or by-value parameter E0305. Annotations remain valid and are checked (`fn first<'a>(x: borrow 'a T[], y: borrow T[]) -> borrow 'a T`); they are required only on signatures without a body (trait methods, extern functions), where there is nothing to infer from (E0306). Unlike Rust, an inferred signature can change when the body changes; `zyth doc` and hovers show the inferred origin.

### 9.2 Tensor Storage

Tensors are the exception that keeps ML code ergonomic:

- A tensor value is a handle to **reference-counted storage**.
- Passing a tensor to a function never copies its data.
- Mutation is copy-on-write: writing to a tensor whose storage is shared first copies it.
- In-place ops (`x.add_(y)`) require `mut borrow` and fail at compile time if the storage could be shared.

This means typical ML code never needs `move` or `borrow` on tensors, while non-tensor code gets full ownership checking.

### 9.3 Deterministic Cleanup

```zyth
struct GpuBuffer {
    handle: ptr<void>

    drop {
        gpu.free(self.handle)        // runs when the value goes out of scope
    }
}

region {
    let scratch = tensor.zeros(4096, 4096)
    ...
}   // everything allocated in the region is freed at once
```

### 9.4 Escape Hatch

```zyth
danger {
    let p = ptr.alloc<f32>(1000)
    p[500] = 3.14
    ptr.free(p)
}
```

Raw pointers, FFI calls, and unchecked indexing are only allowed inside `danger` blocks or `danger fn`. The compiler and `zyth lint` report every `danger` site.

**Inline assembly (2026-10-29).** For a hot loop nothing else makes fast enough, an `asm` block inside `danger` holds machine instructions for one processor:

```zyth
fn popcount(x: i64) -> i64 {
    var r = 0
    danger {
        asm "x86_64" {
            "popcnt {r}, {x}"
            in(reg) x
            out(reg) r
            clobber("cc")
        }
        asm "aarch64" {
            "fmov d0, {x}"
            "cnt v0.8b, v0.8b"
            "addv b0, v0.8b"
            "fmov {r}, d0"
            in(reg) x
            out(reg) r
            clobber("v0")
        }
    }
    return r
}
```

- **Operands** as in Rust's `asm!`: `in(reg) x`, `out(reg) r`, `inout(reg) acc` name local variables (`reg` for `i64`, `freg` for `f64`; outputs are changed, so they are `var`s); `{name}` in an instruction is that operand's register, `{{` and `}}` are braces. `clobber("cc", "memory", "rax")` lists what else the code changes. On x86-64 the instructions use Intel syntax, as in Rust.
- **Per processor.** `"x86_64"` or `"aarch64"`; a block for another processor than the one the code is for does nothing, so a function carries one block per processor it supports.
- **Only in release code.** The interpreter cannot run assembly and neither can Cranelift, so an `asm` block runs only in code LLVM makes (`zyth build --aot --release`, with zig or clang); anywhere else it stops with E0503. A release build whose LLVM step fails is not used for a program with assembly. Checked before running: `asm` outside `danger` (E0501), operands that are not `i64`/`f64` variables (E0201), and `{name}` that is not an operand (E0101). The assembly itself is not checked: it can do anything, which is why it needs `danger`, and `zyth lint` lists it with the other `danger` sites.
- Measured on Linux x86-64: `popcount` above and an `lea`-based multiply-add, called 1,000 times each, give the same results as the plain-code versions; the instructions appear unchanged in the machine code.

---

## 10. Concurrency & Parallelism

### 10.1 Tasks & Channels

```zyth
let ch = channel<Batch>(capacity: 8)

go {
    for batch in loader {
        ch.send(batch)
    }
    ch.close()
}

for batch in ch {
    model.step(batch)
}
```

- `go` starts a lightweight task on a work-stealing scheduler (no global interpreter lock).
- Data sent across a channel is moved; the borrow checker prevents data races.
- `async`/`await` is not part of v0.1; blocking calls inside `go` tasks yield to the scheduler.

### 10.2 Structured Concurrency (`scope`)

Every task belongs to a scope, so tasks can't leak and errors can't be lost:

```zyth
let (images, labels) = scope {
    let a = go { load_images("train/") }
    let b = go { load_labels("train.csv") }
    (a.join()?, b.join()?)
}
```

Rules:
- Each `go` belongs to the nearest enclosing `scope`. A function body is an implicit scope, so a function never returns while tasks it started are still running.
- If any task in a scope fails, the other tasks in that scope are cancelled and the error propagates out of the scope.
- Cancellation is cooperative: tasks are cancelled at their next blocking point (channel operation, I/O, `sync()`).
- `scope(timeout: 30.seconds) { ... }` cancels everything still running when the timeout hits.
- Tasks that must outlive their creator use `task.detach { ... }` (10.5); `zyth lint` reports every detached task.

**A time limit on any block or call: `try(timeout: s) { ... }` (2026-12-01).** `let r = try(timeout: 5.seconds) { fetch(url) }` is `try { }` (§5.5) with a limit: when the time is up, what runs inside is stopped where it is, and the block gives `Err("timed out")` (code E0604, kind `"timed out"`) whose `e.place` and `e.trace` say where it stopped. Stopped promptly: Zyth loops and function calls (each turn and call checks), `sleep`, waiting for a task (`t.join()`) and the tasks started inside the block, `process.run` (its program and what that started are killed), `net` requests (the wait is given up; the request's own thread finishes by itself) and SQLite statements (interrupted every 1,000 steps of SQLite's engine). Measured on Linux with a 0.3 s limit (tests/app/errors/timeout.zyth, three runs on a busy machine): an endless `while`, about 2^40 calls of a function, `sleep(5)`, an endless recursive SQL query, `process.run("sleep", ["5"])`, an HTTP request to a local server that answers after 5 s, and an endless task each ended 300 to 305 ms after the block started. Not stopped early: a wait for a locked SQLite database (its 5-second busy timeout), a compiled (`--aot`) function's own loop, a call into C or Python, and a PostgreSQL or MySQL query. `scope(timeout: s) { ... }` stops the same things (it now also reaches SQLite and `net`), and still ends with an error (E0601) instead of a value. Both need threads (the browser build runs the block without a limit).

### 10.3 `parallel for`

```zyth
let results = parallel for img in images {
    img |> preprocess |> model.forward
}
```

v0.1 semantics: iterations run concurrently on the CPU thread pool, and tensor operations inside them are batched and dispatched to the selected device. Generating custom GPU kernels from arbitrary loop bodies is deferred to v2.

### 10.4 `pipeline`

```zyth
pipeline {
    load:    loader.batches(64)
    prep:    load |> augment
    train:   prep |> model.step
}
```

Each stage runs as its own task, connected by bounded channels. Stages form one scope, so a failure in any stage stops the whole pipeline. Single machine in v0.1; multi-node stays a library concern (`zyth.dist`).

### 10.5 Detached Tasks (`task.detach`)

```zyth
fn start_heartbeat(ch: any) -> any {
    task.detach {                      // returns at once; the loop goes on
        loop { ch.send(now()); sleep(1.0) }
    }
}
let hb = start_heartbeat(beats)        // hb.join(), hb.cancel(), hb.is_done() as for `go`
```

`task.detach { ... }` (the prelude name `task`, or `use zyth.task`) runs its block as a task that belongs to no scope: the function that starts it does not wait for it, so a long-lived task can be started from anywhere, not only at the top level. It gives the same task value as `go`. Rules (implemented 2026-12-01):
- The program waits for its detached tasks at its end, as it does for tasks started at the top level (also ones detached meanwhile). An error or `exit()` at the top level cancels them; cancellation is cooperative, as for `go`.
- A failure in a detached task cancels nothing else and is not passed to the function that started it: it is printed to standard error when it happens (with the note "this error happened in a task started with `task.detach`; nothing else was stopped"), and `join()` gives it.
- Tasks started with `go` inside a detached task belong to it, as usual. A detached task keeps the effect frames (`uses`) of the code that started it.
- `zyth lint` reports every `task.detach` site (W0203) and counts them (`detached_tasks` in `--json`).
- Without threads (the browser build) the block runs to its end when it is started, as `go` does there.

---

## 11. Compile-Time Features & Annotations

### 11.1 `comptime`

```zyth
const SIN_TABLE: f32[256] = comptime {
    var t: f32[256]
    for i in 0..256 { t[i] = sin(i as f32 * PI / 128.0) }
    t
}
```

`comptime` blocks run in the interpreter during compilation. Inside an expression they compute a value and can't do I/O.

A `comptime` block written as a statement at the top of a file **makes declarations**: it runs when the file is read, before it is checked, and the Zyth source text it gives (a `str`, or a list of them) is added to the file. A library can so turn a database schema, a migration folder or an OpenAPI document into structs and functions the checker sees like hand-written ones:

```zyth
use sqltypes                       // a library: CREATE TABLE statements -> Zyth structs

comptime {
    sqltypes.structs("schema/orders.sql")    // "pub struct Order { id: i64  customer: str ... }"
}

let o = Order { id: 7, customer: "Ada", total: 12.5 }    // checked against the schema
```

- **Permission.** Such code may read files, use the network or run programs only as the list `comptime = [...]` in zyth.toml's `[permissions]` grants, with the capabilities of `allow` (§15.2): `comptime = ["fs:read:./schema", "net:localhost"]`. Without it, it can do nothing outside the program (E0236). The program's own `allow` does not apply to it, and a `[permissions]` table with only `comptime` does not limit the program.
- **What runs.** The file's imports and items are made for it (its other top-level code does not run); relative paths are the project's, wherever the command runs from; each block gets 10 seconds. It must give text that parses as declarations only (`fn`, `struct`, `enum`, `const`, `use` and the like): E0114 otherwise.
- **Where the declarations go.** The block is replaced by spaces (every other line and column stays where it was) and the declarations follow the file's last line, under a comment naming the block's line, so errors in them are shown there. `zyth check`, `run`, `test`, `build`, the language server and imports of the file all see the same text; a built program carries it and never runs the block again.

### 11.2 Contracts (Debug Checks)

```zyth
fn softmax(x: tensor<f32, [N]>) -> tensor<f32, [N]>
    requires N > 0
    ensures (result.sum() - 1.0).abs() < 1e-5
{
    let e = exp(x - x.max())
    return e / e.sum()
}
```

`requires` and `ensures` are checked at runtime in debug builds and removed in release builds. They are not formal proofs.

### 11.3 Annotations (v0.1 Set)

| Annotation | Effect |
|---|---|
| `@test` | Test function run by `zyth test` |
| `@bench` | Benchmark run by `zyth bench` |
| `@target(web)` / `@target(native)` | Include item only for that target |
| `@mixed_precision(compute: bf16)` | Run tensor ops in lower precision, accumulate in f32 (implemented for matrix products, the costly part: bf16 inputs, f32 accumulation and outputs, also in their gradients); `compute: fp8` gives FP8 products, on fp8 tensor cores on GPUs that have them (Section 6.9) |
| `@checkpoint` | Recompute the function's activations in the backward pass instead of keeping them (Section 7.3) |
| `@tool`, `@resource("uri")`, `@prompt` | Offer the function to AI agents through `mcp.serve()` (Section 16.6) |
| `@custom_grad(fn)` | Provide a gradient for a function (Section 7.1) |
| `@export` | Expose a function or model to Python and npm builds (Section 14.5) |
| `@deprecated("msg")` | Warn on use |
| `@inline` / `@noinline` | Hints for compiled code: calls of an `@inline` function are replaced by its body; small functions (up to 40 instructions) are inlined unless `@noinline`. Results never change, only speed (Section 13.5) |

**User-defined annotations.** A library declares its own annotations; they are data on items, not macros (they never rewrite code):

```zyth
/// Marks a function as the handler of a web route.
pub annotation route(path: str, method: str = "GET") on fn

@route("/items", method: "POST")
fn add_item() -> str = "added"

for r in annotated(route) {       // [{name, kind, owner, item, args: {path, method}}], in definition order
    let handler = r.item
    print(r.args.method, r.args.path, handler())
}
```

- `annotation NAME(params) on KINDS` declares one: its parameters are written like a function's (types, defaults), and `on` lists what it may be put on: items (`fn`, `struct`, `enum`, `trait`, `model`, `const`, `type`, `impl`), and inside them `method` (a function in a struct, enum, model, trait or impl), `field` (a struct's or model's field, on the lines above it) and `param` (a function's or method's parameter, in front of it: `fn show(@from_query("v") verbose: bool)`); without `on`, any. `fn` means top-level functions only, so an annotation meant for both says `on fn, method`. It is an item: `pub`, imported with `use`, documented by `zyth doc`.
- `zyth check` checks every `@NAME(...)` like a call (missing, unknown and mistyped arguments) and against `on` (E0111). An `@NAME` that is neither built in (the table above) nor declared is a warning, W0110, with a suggestion (`@tset`: did you mean `@test`?).
- `annotated(NAME)` lists what carries it: the items, methods, fields and parameters of the program and of every module it imports, in the order they are defined (an item, then its parameters, fields and methods), with the arguments evaluated (defaults filled in). `kind` says which (`fn`, `method`, `field`, `param`, ...), `owner` is the type a method or field is in or the function a parameter is of (`User.show` for a method's parameter; empty for items), and `item` is the function, the type (for a field), the function or method (for a parameter), or the method, which takes its receiver first (`r.item(user, true)`, as `User.show(user, true)` does). The checker knows the record's type, so `r.args.path` is a `str`. The list is filled while the items are defined, as `@test` functions are collected: there is no scan of files or packages and no reflection on values.

### 11.4 Effects (`uses`)

A function header may say what the function does besides computing its result:

```zyth
fn load(path: str) -> str uses files, fails {
    return fs.read(path).unwrap()
}
fn triage(email: str) -> Label uses ai(dollars: 0.01, decisions: 2) { ... }
fn area(r: f64) -> f64 uses nothing = PI * r * r
```

| Effect | The function (or anything it calls) |
|---|---|
| `net` | uses the network |
| `net.raw` | uses raw sockets, ICMP sockets or packet capture (`net.raw`, `net.icmp`, `net.packet`, §19.2); `net` does not cover it |
| `files` | reads or writes files |
| `gpu` | puts data on the GPU |
| `ai` | makes a decision (`decide`, `ai`, `ai.chat`, ...) |
| `process` | starts other programs |
| `ffi` | calls Python, npm, or C code |
| `fails` | can stop with an error on purpose: `panic`, `assert*`, `.unwrap()`, `.expect()` (not `?`, which returns the error, and not out-of-range indexing or division by zero) |

- **Rules.** The clause comes after the result type and before `requires`/`ensures`. `uses nothing` declares no effects. Names are written in the order above; `zyth fmt` reorders them and rewrites other spellings (`fs`, `network`, `panics`, `pure`, ...).
- **Checking.** The checker works out each function's effects from its body and the functions it calls; a callee with its own `uses` clause counts as what its clause says. A function with a clause that lacks one of its effects is E0230; the note shows the chain of calls (`count_words → load (main.zyth:8) → .unwrap() ... (main.zyth:4)`), and the fix adds the effect. An unknown name is E0231. An effect declared but certainly never done (every call in the body is known) is warning W0106, with a fix that removes it.
- **Functions without a clause** are not checked, so quick scripts need none. With `zyth check --effects`, and in strict mode, a missing clause means `uses nothing` (E0232, with a fix that writes the clause). `zyth fix --effects FILE` writes every clause.
- **While running.** Effects the checker cannot see (a function value passed in, Python code) are checked when they happen: a file, network, raw socket, GPU, process, foreign or AI use inside a running function whose clause does not allow it is E0233. Tasks started with `go` inside such a function keep its clause. A decider's own work (a cloud decider's network use, a local model's files) belongs to `ai`.
- **AI limits per call.** `ai(dollars: D, decisions: N, seconds: S)` caps what one call of the function may spend on decisions (estimated cost, number of decisions, time since the call started). They are checked before each decision, like `ai.limits` (§25.7), and a reached limit is E0804.

### 11.5 What the Checker Tells Libraries (`zyth.check`)

A library can add its own warnings and can learn which fields of what it returns a caller reads. Both are ordinary Zyth in the library (module `zyth.check`); nothing about any one library is built into the compiler.

```zyth
// db.zyth (a library)
use zyth.check.{lint, fields_used, Call}

pub fn query(table: str, @fields_used fields: ?[str] = None) -> [Row] { ... }

/// A query inside a loop runs once per item.
@lint(calls: "query")
fn query_in_loop(c: Call) -> ?str {
    if c.in_loop { return Some("query inside a loop (line {c.loop_line}): use `include`") }
    return None
}
```

- **Library warnings.** `@lint(calls: "query")` (or `"Db.query"` for a method) makes a function a warning of its library: `zyth check`, `zyth lint` and the language server (as you type) call it once for every call of `query` in the program's other files, and a `Some(message)` is warning W0111 at that call, with a note naming the lint (`db.query_in_loop`; the JSON form has `"lint"`). They run only when the program has no errors, never while it runs.
- **What a lint is told.** A `Call`: `name`, `file`, `line`, `col`; `in_fn` (the function or method the call is in, `""` at the top level); `in_loop` and `loop_line` (inside a `for`, `while` or `loop` of that function, or a closure given to a list's `map`, `filter`, `for_each` and the like); `args` (as written, named ones as `name: text`); `fields` (below).
- **Limits.** A lint takes one `Call` and returns `?str` (E0112 otherwise), and does nothing outside the program: one that reads files, uses the network, a GPU, an AI, other programs or foreign code is E0112, worked out like `uses` (§11.4). Only the library's items are made for it (its top-level code does not run), and all of a lint's calls together get 2 seconds. One that fails or runs out of time is a W0111 saying so; the check result is otherwise the same.
- **Fields read.** A parameter marked `@fields_used`, of type `?[str]` with a default (E0112 otherwise), is filled by `zyth run` when the caller leaves it out: the fields the code around the call reads from the result, sorted (`for u in users() { print(u.name) }` gives `Some(["name"])`; `users().len()` gives `Some([])`). The checker follows the result in the function the call is in: kept in a variable, looped over, indexed, given to `filter`, `sorted_by_key`, `take`, `first` and the like, and closures given to `map`, `for_each`, `any`, `fold` and the like, and fields read on the items. Any other use (passed to a function, returned, printed, put in a list, a method of an item called) means it cannot tell, and the parameter keeps its default (`None`): a library then fetches everything. The same set is `Call.fields` for a lint. `zyth run`, `zyth test`, the REPL and notebooks (for each input, also when the library was imported by an earlier one), built programs (`zyth build` records the calls) and JavaScript output (`--target npm-jsx`, for functions of the same file) fill it.

---

## 12. Script Mode, REPL & Debugging

### 12.1 Script Mode

Top-level statements run in order. `fn main()` is optional. A program that is only declarations (functions, types, `use` lines, constants) with a `fn main()` that takes nothing, written the way Rust, Go, C and Swift programs are, runs `main()` after them (`zyth run` and built programs); a program with any top-level statement runs those and never calls `main` itself.

**Exit codes.** A program that ends normally exits with 0, and one stopped by an error with 1. When `main` returns an `Err` (`fn main() -> Result<(), str>`, called by Zyth or by a last line `main()`), or `x?` at the top level gets one, the program prints `error: <the Err's value>` as one line on standard error and exits with 1. `exit(code)` (0 to 255; `exit()` is 0) ends the program at once with that code and prints nothing; `defer` blocks and `drop` still run as it unwinds. `panic(...)` is for bugs: it shows where it happened.

```zyth
// hello.zyth
print("Hello, Zyth!")
```

```bash
$ zyth run hello.zyth
```

### 12.2 REPL

```
$ zyth repl
zyth> let t = tensor.randn(3, 4)
zyth> t.shape
[3, 4]
zyth> t @ t.T
tensor<f32, [3, 3]> ...
```

The REPL runs the full type and shape checker on each input.

### 12.3 Notebooks

`zyth notebook` starts a local notebook server (cells, inline tensor/plot output). A Jupyter kernel (`zyth-kernel`) is also provided so existing Jupyter users can use Zyth without switching tools.

### 12.4 `inspect`

```zyth
inspect(w)
// tensor<f32, [784, 256]> on gpu
//   mean 0.0012  std 1.001  min -3.45  max 3.72
//   NaN 0  Inf 0  grad: yes  memory: 784 KB
```

### 12.5 Reproducibility

```zyth
reproducible(seed: 42) {
    let model = Classifier()
    model.fit(data, epochs: 3)
}
```

`reproducible` (a standard-library function with a trailing block) seeds every random source and selects deterministic kernels inside the block. Results are reproducible on the same hardware and backend; bit-identical results across different GPUs are not guaranteed.

---

## 13. Targets & Deployment

### 13.1 Targets

| Target | Command | Output |
|---|---|---|
| Native (Linux, macOS, Windows; x64 and arm64) | `zyth build --target <triple>` | Single executable |
| Web | `zyth build --target web` | `.wasm` + JS loader + `index.html` |
| Python module | `zyth build --target python` | Installable wheel (`pip install`) — Section 14.5 |
| npm package | `zyth build --target npm` | Package with `.d.ts` types, on the shared runtime package — Section 14.5 |
| React components | `zyth build --target npm-jsx` | Zyth compiled to JavaScript: components, `.d.ts` — Section 14.5 |
| Custom elements | `zyth build --target elements` | `zyth.web.ui` components as custom elements, `.d.ts`, `custom-elements.json` — Section 14.5 |
| Angular components | `zyth build --target angular` | An Angular library (standalone components, signal inputs), packaged by ng-packagr — Section 14.5 |
| A page | `zyth build --target page` | `index.html` + one `app.js` with the npm packages it uses; manifest and service worker when installable — Section 14.5 |
| AWS Lambda | `zyth build --target lambda` | `bootstrap`, `function.zip`, SAM `template.yaml` — Section 13.7 |
| Container image | `zyth build --target container` | `Dockerfile` and the image, built by Docker or Podman — Section 13.7 |
| Edge hosts (Cloudflare Workers, Deno, Bun) | `zyth build --target worker` | `worker.mjs`, `server.mjs`, `zyth.wasm` — Section 13.7 |

GPU code runs through `wgpu` on both targets: Vulkan/Metal/DX12 natively, WebGPU in the browser. When no GPU is available, tensors fall back to the CPU. On macOS the Metal device is also used directly (2026-10-30): tensor buffers are allocated in shared memory, which the CPU reads without a copy, and matrix products go to Metal Performance Shaders; `ZYTH_METAL=0` turns this off and `ZYTH_METAL_GEMM=0` only the products. Since 2026-11-12 also: `kernel fn` is compiled to Metal Shading Language (`ZYTH_METAL_KERNELS=0` keeps WGSL); the language-model engine (`llm.engine`, `ai.local`, `ai.chat`) runs its own MSL kernels, launched into shared Metal command buffers (`ZYTH_METAL_LLM=0` keeps the WGSL ones); and `conv2d` and `attention` on f32 `gpu` tensors run as Metal Performance Shaders Graph's convolution and scaled dot-product attention, with gradients from their composite formulas (`ZYTH_METAL_GRAPH=0` keeps im2col and the composite attention).

### 13.2 What a Native Binary Needs

| You use | Binary contains | Target machine needs |
|---|---|---|
| Pure Zyth | Runtime + your program | Nothing |
| Zyth on GPU | Same | GPU driver (Vulkan, Metal, or DX12) |
| Zyth + npm (pure JS) | Embedded JS engine + bundled packages | Nothing |
| Zyth + C libraries | Statically linked where licenses allow | Shared libraries if dynamically linked |
| Zyth + Python | Python bridge | The project's Python environment — bundled with `--bundle-python` or provisioned on first run (Section 14.2) |

### 13.3 What the Web Build Supports

| Feature | Web |
|---|---|
| Core language, tensors, autodiff | ✅ |
| GPU via WebGPU | ✅ (in browsers with WebGPU; CPU fallback otherwise) |
| npm packages that run in browsers | ✅ |
| DOM / browser APIs (`zyth.web`) | ✅ |
| Python interop | ❌ (Pyodide was dropped: `docs/DECISIONS.md`); web builds use Zyth and npm |
| C FFI | ❌ (unless the C library is compiled to Wasm) |
| File system, sockets (TCP, UDP, Unix and raw) | ❌ (browser sandbox) |

**Browsers without JSPI.** Reading GPU memory, compiling shaders, waiting for the next frame and on-demand downloads make the WebAssembly runtime wait for a JavaScript Promise; it does so with JSPI (`WebAssembly.Suspending`), which Safari has only from version 27 (so iPads and iPhones on iOS 26 have WebGPU but not JSPI). For those browsers `scripts/build-playground.sh` also makes `zyth-async.wasm`: the full runtime passed through binaryen's asyncify (`wasm-opt --asyncify -O1`, with every `zyth_gpu_*`, `zyth_gfx_*` and `zyth_fetch_*` import allowed to wait; 13.7 MB against 9.2 MB). `zyth build --target web` copies it beside `zyth.wasm` and names it in `manifest.json` (`async_wasm`; `--hash` renames it there too; left out when it is older than `zyth.wasm` or missing). A page in a browser with WebGPU and no JSPI loads it, and the loader stands in for `WebAssembly.Suspending` and `WebAssembly.promising` with asyncify's unwind and rewind, so the program runs unchanged; other browsers never download it. Checked: the solar system demo in headless Chromium with JSPI taken away flies as with it (119 against 157 frames a second on SwiftShader), and `crates/zyth-cli/tests/web_async.rs`. Without WebGPU, pages run on the CPU as before.

**A page in an iframe on another origin (2026-12-21, STATUS item 179f).** WebGPU is a policy-controlled feature (`webgpu`) whose default allowlist is `'self'` (gpuweb issue 3483): a page built with `zyth build --target web` and shown in an iframe of the same origin gets the GPU, but one embedded from another origin (a demo of zyth.io on someone else's site, or a site on `www.` embedding pages from `demos.`) finds no WebGPU (`navigator.gpu.requestAdapter()` gives null) and runs on the CPU, or reports "nogpu" where it needs the GPU, unless the embedding page delegates it: `<iframe src="https://zyth.io/demos/logo/?embed=1" allow="webgpu; fullscreen"></iframe>`. A server may still refuse it with its own `Permissions-Policy: webgpu=()` header; the iframe's page must be served over HTTPS (WebGPU needs a secure context). Seen while building the brain demo: in headless Chromium, the demo in an iframe of another origin without `allow="webgpu"` reported "nogpu" (deploy/www/demos/brain/NOTES.md). zyth.io's own iframes are same-origin and carry `allow="webgpu; fullscreen"` anyway, as the example to copy.

**A fast first load (2026-12-21, STATUS item 204).** What a `zyth build --target web` page downloads before its first frame, and how it starts:

- **Only the runtime parts the page uses.** The build reads the program and the local modules it imports (a word anywhere in their text counts, comments too, so a doubt keeps a part in): `gfx`, `media`, `ai`/`llm`/`decide`/`decider`, `onnx`/`stablehlo`/`mlir`/`gguf` (model formats), the module paths `zyth.term`/`zyth.tui`/`zyth.curses`, `zyth.code`, `zyth.hrr` and `zyth.vec`, and `comptime` (the parser). It copies the smallest built runtime with those parts as the page's `zyth.wasm`: `zyth-lite.wasm` (none), `zyth-page-gfx.wasm`, `zyth-page-gfx-media.wasm`, any other `zyth-page-<parts>.wasm` (parts sorted, joined by `-`; `PAGE_RUNTIMES="ai,gfx" scripts/build-playground.sh` makes one) or the full one, and its `-async.wasm` copy for browsers without JSPI. It says which (`zyth.wasm from zyth-page-gfx.wasm (with gfx; 6.5 MB, 1.63 MB with Brotli)`), notes when only the full one had them, and records `runtime: {from, parts, needs}` in manifest.json. `ZYTH_WASM` still forces one runtime; `ZYTH_WASM_DIR` names a folder of them (as `playground/`). Forced onto a runtime without a part, the program's `use` of it is E0106. **Where the runtimes come from (2026-12-22, STATUS item 228).** A release carries them: every archive has `rt/` beside `zyth` (zyth.wasm, zyth-lite.wasm, zyth-page-*.wasm and their `-simd` and `-async` builds, made from the release's commit, and `rt/BYTECODE`), the installers and `zyth upgrade` put that folder in `~/.zyth/bin/rt` (replaced as a whole), and `zyth build --target web` looks there after `ZYTH_WASM`/`ZYTH_WASM_DIR` and beside `zyth`, so a release install needs no `ZYTH_WASM_DIR`; Linux glibc archives also carry `zyth-webgpu`, the zyth that draws, which `zyth run`/`zyth test` hand zyth.gfx programs to. **Matching bytecode.** Checked bytecode starts with the Zyth version and a format mark, `zyth-bytecode-` and a hash of the files that define the tree and its encoding (`zyth_syntax::bin::FORMAT`), which every runtime carries as text. The build reads the mark in the runtime it picked (and in the `-simd`/`-async` ones): a runtime with another mark was built from other Zyth code and would not read the page's app.zyb, so it is left out where another fits and otherwise refused (`error: .../zyth-lite.wasm was built from other Zyth code: it reads bytecode zyth-bytecode-..., and this zyth 0.1.23 writes zyth-bytecode-...`, with where matching ones come from); a runtime without a mark (built before this) gets a note. A runtime given bytecode of another build of the same version says so (`bytecode written by another build of Zyth 0.1.23`) instead of "not in the page's checked bytecode". `scripts/release.sh` stops packing when any runtime's mark (or zyth-webgpu's or zyth-edge.wasm's) is not the archive's zyth's; `--prebuilt` packs already-built binaries without building. A page that loads plugins or changed code at run time (`zyth.runtime`) needs the parser: force the full runtime.
- **app.zyb.** The page's program and the local modules it imports, their texts and checked trees, in one file. The loader hands it to the runtime (`zyth_load_bundle`), which runs the trees without parsing (runtimes without the parser can run only such pages; a tree from another Zyth version is refused with a message to build again). Module files are no longer fetched one by one (they are still written to `files/` for reading).
- **Compressed copies.** A `.gz` or `.br` file with no file of its name without the extension beside it is a file of its own (a gzip data file the page fetches) and is kept and served as it is; a copy older than its file is made again (2026-12-22: such files were deleted as leftovers, so `zyth serve` gave 404). Every file worth it (over 1 KB, not already compressed, at least 5% smaller) gets `F.br` (Brotli, quality 11, 16 MB window; a runtime's is kept in Zyth's cache folder by content) and `F.gz` beside it. `app.files(dir)`, `zyth serve [DIR] [--port N] [--host H]` (a page folder on zyth.net's server; default `dist`, port 8000) and the share server send the copy a browser accepts (`Content-Encoding: br` before `gzip`; a copy older than its file is not used) with the file's own Content-Type (`application/wasm` for runtimes) and `Vary: Accept-Encoding`. `zyth precompress FILE|FOLDER...` makes the copies for other static files. CDNs: deploy/cloudfront/PRECOMPRESSED.md (CloudFront compresses only files under 10 MB itself).
- **Streaming start.** The loader asks for the manifest, the runtime and the GPU at once; the runtime is compiled while it downloads (`WebAssembly.compileStreaming`; with another Content-Type, after the download). Data files download beside it (files over 64 KB once the runtime is in, so they do not share its bandwidth). A program that can wait (JSPI, or the asyncify copy on WebGPU) starts without them: `zyth_file_coming` marks each, `fs.exists` is true for it, and the first read waits until it is in. Other pages start once every file has arrived, as before. When each step ended is on the page as `zythLoad` (`manifest`, `gpu`, `compiled`, `start`, ms) and as performance marks `zyth-...`.
- **The first frame.** When the first frame drawn on a canvas is on screen, `<html data-zyth-first-frame>` holds the time (ms since the page started loading), the document gets a `zyth-first-frame` event and there is a performance mark `zyth-first-frame`. A program shows its first frame before its data when it draws before it reads the data.
- **Measured** (tests/web/firstload/measure.mjs, crates/zyth-cli/tests/web_first_load.rs: headless Chromium, SwiftShader WebGPU, 20 Mbit/s, 40 ms, CPU 4x, cold cache): `packages/scene3d/examples/globe.zyth` 1.78 MB over the wire, first frame in about 1.6 s (before: 12.9 MB and 7.3 s); the test fails above 3 MB or 2 s. Runtimes, raw / Brotli: zyth.wasm 12.7 / 3.06 MB, zyth-page-gfx.wasm 6.50 / 1.63 MB, zyth-page-gfx-media.wasm 7.02 / 1.75 MB, zyth-lite.wasm 4.77 / 1.15 MB. binaryen's `wasm-opt -Oz` makes the gfx page runtime 10% smaller raw but 0.7% larger after Brotli, so it is not used; wasm-ld's `--gc-sections` (on by default) takes it from 8.64 to 6.50 MB.

**Shaders that work natively and fail in a page: WGSL's uniformity rule (2026-12-21, STATUS item 179g).** In a fragment shader, `textureSample` (and `textureSampleBias`, `textureSampleCompare`, `dpdx`, `dpdy`, `fwidth`: everything that needs the neighbouring pixels) must run in every pixel of a 2 x 2 block alike, so it may not sit inside an `if`, loop or `switch` decided by a value that differs between pixels (a vertex output, a texture value), nor after a `return` such a value decides. Browsers enforce the rule (Tint: "'textureSample' must only be called from uniform control flow", with notes naming the value); wgpu's compiler on the desktop (naga) does not, so such a shader draws natively and fails in a page. This was the ink demo's `textureSample` that failed where `textureSampleLevel` worked. `gfx.shader` errors that are this rule now say so, in browsers and natively, with the fix: sample before the branch and use the result inside it, or use `textureSampleLevel` (an explicit level) or `textureSampleGrad` there. Checked by crates/zyth-cli/tests/gfx_uniformity.rs: in headless Chromium (SwiftShader WebGPU) `textureSample` in a branch is refused and `textureSampleLevel` in the branch, sampling before it, after a `discard`, or in a loop over a fixed count compile; natively the refused shader draws; the message by zyth-tensor's `the_uniformity_rule_is_explained`.

### 13.4 Browser Model Delivery

Downloading and fitting the model is often the hardest part of browser AI: a 4-bit 1B-parameter LLM is roughly a 700 MB download and needs close to 900 MB of GPU memory. `zyth.web` handles this so every app doesn't reinvent it:

```zyth
@target(web)
use zyth.web.{models, dom}

let model = models.load("tiny-gpt", variants: [
        { file: "tiny-gpt-q4.zyth.model", min_gpu_mb: 600 },
        { file: "tiny-gpt-q8.zyth.model", min_gpu_mb: 1200 },
    ],
    on_progress: { p -> dom.set_text("#status", "loading {p.percent}%") }
)?
```

- **Persistent cache:** model files are stored in the Origin Private File System (OPFS), falling back to the Cache API, so they download once per origin.
- **Resumable downloads:** files are fetched in chunks; an interrupted download resumes where it stopped.
- **Integrity:** files are verified against content hashes from the build manifest.
- **Fit check:** the runtime queries WebGPU adapter limits and picks the largest variant that fits, or falls back to CPU (or fails with a clear error) when none do.
- **Quota check:** storage quota is checked before downloading; when it's too low, the app gets an error it can show the user instead of a silent failure.
- **Weights load as they arrive:** layers become usable as their weights finish downloading, so the app can show progress instead of a blank page.

Implemented so far, for the data and model files a `zyth build --target web` page uses: the persistent cache (files stored under their content hash from the build manifest), the quota check, persistent storage asked for, integrity (every file, downloaded or kept, checked against its SHA-256 in the manifest with `crypto.subtle`; a damaged kept copy is dropped and downloaded again), and resumable downloads (files over 8 MB come in 8 MB Range requests into an OPFS part file closed after each chunk; after an interruption the next page load asks only for the rest; servers without Range support get a whole download; progress as `zyth-progress` events on the document; checked in headless Chromium with a server that fails after one chunk), and since 2026-10-28 `models.load` (`zyth.web.models`, also in native programs): the first argument is the model type or a name (the type then comes from the file's metadata); variant files (records with `file:`) are left out of the page's start-up download and only the chosen one is fetched when `load` runs; the fit check takes the largest variant whose `min_gpu_mb` fits and loads it onto the GPU, else the smallest onto the CPU (`require_gpu: true` makes that an error); `models.choose(variants)` returns the pick. GPU memory: the driver's total on NVIDIA and AMD; in browsers, which do not tell it, an estimate (the adapter's largest buffer ×4, at most half of `navigator.deviceMemory`), set by `?zyth_gpu_mb=N` in the page's address or `gpu_mb:` in the call. `on_progress` gets `{ file, loaded, total, percent, layers_ready, layers_total, done }`, where a layer (tensors grouped by name up to their first number, as `blocks.3`) is ready once all its bytes are in. What "weights load as they arrive" means here: progress per layer while the file comes in; the model itself is returned when the whole file is in (running layers before the rest arrives is not done). Checked in headless Chromium with a 20.6 MB and a 1.5 KB variant: with `?zyth_gpu_mb=8000` only the large file is requested (three Range chunks, layers 1/3, 2/3, 3/3), with 100 only the small one.

**Language models in a page.** A web program that names a Hub model in `ai.chat("owner/model", format: "q4_0", device: gpu)` (or `ai.local(...)`) gets it bundled: `zyth build --target web` packs the weights for the engine's format into one GGUF file (`model.q4_0.gguf`; the token embedding at q8_0, norms and biases at f32; the engine reads back the same quantized weights it would have made itself, and since 2026-12-12 uploads the matrices to the GPU as they are stored instead of decoding and quantizing them again at each start: the engine is ready in 2.4 instead of 3.7 s for Qwen2.5-0.5B and 4.7 instead of 9.5 s for 1.5B, from the browser's cache, in Chrome 158 on an RTX 5080, with the same answers) and adds the config and tokenizer files, all fetched on demand. `chat.load(on_progress: f)` downloads them with progress (through the same cache, resumable chunks and SHA-256 check as `models.load`) and starts the engine on WebGPU; `chat.say(q, on_text: f)` calls `f` with the answer so far after each token. Measured 2026-11-13: Qwen2.5-0.5B-Instruct packs to 346 MB and writes about 120 tokens a second on an RTX 3090 in Chrome, 17 on a Pixel 8; Qwen2.5-1.5B-Instruct packs to 986 MB and writes about 85 (https://zyth.io/demos/assistant/).

### 13.5 Compiled Functions (`--aot`)

`zyth run --aot app.zyth` and `zyth build --aot app.zyth` compile functions to machine code (Cranelift; x86-64 and arm64 on Linux, macOS and Windows; Android phones as Linux arm64). The results are the same as interpreted, including error messages and the "in `f` called at" notes; this is checked by running every `tests/run` program both ways and by `scripts/aot_fuzz.py`, which compares random programs. Parts of a compiled function that the compiler does not handle run in the interpreter, with the variables they use passed back and forth. `--aot-report` lists the functions that stay interpreted, and inside compiled ones each line the interpreter still runs, with the reason:

```
aot: compiled 4 of 5 function(s) to native code (x86_64-sse4.2)
  native       area
  native       largest
  native       row_sums
  native       main
  interpreted  squares: parallel `for` is not compiled
```

The first line counts the main file's functions. The project's own modules are compiled too: with `zyth run --aot` each when it loads (at its `use`, or on its first use for a module that waits, spec 16.9), with a line of its own (``aot: compiled 2 of 2 function(s) of module `geom` to native code``); `zyth build --aot` compiles every bundled module and the built program uses that code for the module's text it was compiled from. Standard modules written in Zyth stay interpreted.

When the summary says "all of their code is native", no line of the compiled functions is run by the interpreter (they still call its built-in functions and methods). Compiled: closures (as functions, or as loops when written in place in `xs.map(|x| ...)`, `filter`, `for_each`, `any`, `all`, `sorted_by_key`), closures that capture a variable the function changes (the variable then lives in one shared slot that the function, the closure and interpreted parts all use), `mut self` methods, generic functions (a parameter of type `T` is any value; type parameters check nothing when the program runs), and functions whose types name dimensions (`tensor<f32, [N, D]>`: the caller checks the shapes as interpreted and passes `N` and `D` in). Also compiled: nested functions (lifted to top-level functions; one may call another declared after it in the same run of declarations, as recursive-descent parsers do; one that calls a function declared after other statements stays interpreted), `x |> f(a)`, `&mut` arguments (the borrowed variable lives in a shared slot), and tensor element reads and writes with several indices or slices (`x[i, j]`, `x[i, :]`, `x[i, j] += v`). What stays interpreted: functions with contracts, threads and `parallel for`, and decision points (`decide`, which always runs through the decision runtime). The top level of a program always runs in the interpreter; it is usually a few calls. Number code gains the most (`fib(30)`: 1.1 s interpreted, 16 ms compiled); code that works on text, lists and maps runs about as fast as CPython to 1.4 times faster on this machine (`docs/STATUS.md` has the measurements). Text gets some help: lists of text (from `split` and the like, or declared `str[]`) give elements known to be text, `for` over a value declared as a list, map, set or text runs without the interpreter's loop (a value of another type there is an error), and `split`, `len` and `parse_int() ?? d` on text are native.

**Data in place.** Local lists of numbers (`var xs = [0; n]`, `[1.5, 2.0]`, `var b: bool[] = []`) that are only indexed, measured, grown with `push` and iterated are kept by compiled code as plain memory (8 bytes an element, 1 for bools; any other use reads a copy as a value); `for x in xs` over a list reads its items where they are (the loop keeps the list); struct fields that are numbers are read in place, and a struct literal giving every field is made in one call. Local lists of tuples of numbers and bools (`var ps: (i64, i64)[] = []`) are kept the same way when they are only grown with `push((a, b))`, measured, read as `ps[i].0` or in `for p in ps`, and sorted with `ps.sort_by_key(|p| p.k)` (in place, by that item, in the interpreter's order); an integer pushed into a float item keeps the list as values, since the interpreter does not convert it. `xs += ys` and `xs = xs + ys` on a local list add the items at the end of the list itself when nothing else holds it, as the interpreter does (1,000,000 appends: 0.1 s). Since 2026-12-21 (item 163) the same holds for a list inside a variable: a struct field, a nested field, a list item or a map value (`g.items += [i]`, `g.items = g.items + [i]`, `o.g.items += [i]`, `rows[i] += [x]`, `m[k] = m[k] + [x]`; `g.items.push(i)` already was), interpreted and compiled; a struct, list or map another name also holds is copied first, so values stay values (`let h = g` then `g.items += [1]` leaves `h.items` as it was). `p = p + ys` counts when `p` is written the same way on both sides with keys that are names or literals and `ys` does not name the variable; errors are those of the plain sum, at the same places. 1,000,000 appends to a field: 0.20 s and 93 MB interpreted, 0.12 s and 98 MB compiled (before, 100,000 took 39 s interpreted and 41 s compiled, growing with the square of the count). Measured: the sieve benchmark 213 → 15 ms, the structs benchmark 60 → 33 ms, a loop summing a field of 1M structs 74 → 10 ns an item. The sort benchmark (300,000 numbers and 50,000 pairs) 17.4 → 8.9 ms.

**Release code.** `zyth build --aot --release` (and `zyth run --aot --release`) has LLVM optimize the compiled functions: their final Cranelift IR is translated to LLVM IR, optimized with `-O2` and linked into the same kind of position-independent block, so the runtime and results are the same. LLVM is used as an installed program (`zig`, or `clang` and `ld.lld`, on PATH; `ZYTH_LLVM_CC`/`ZYTH_LLVM_LD` name others); without it, or for targets other than Linux x86-64 for now, the build notes this and keeps Cranelift's code. Measured: sieve 11.4 → 6.6 ms, fib 6.7 → 5.9 ms; programs whose time goes to values and built-in functions change little.

**Reuse in place.** A function whose only use of a list parameter is `return xs.map(|x| ...)` takes the caller's list when the caller lets go of it (`xs = f(xs, ...)`); a `map` over a list that nothing else refers to then writes its results over the items, and a struct literal it returns overwrites the item (same type, nothing else refers to it) instead of making a new struct. This is the reuse of reference-counting compilers such as Koka's (Perceus); values that are shared are copied as before, so results do not change. Parameters and results with declared types are converted at the call, as the interpreter does, without going through it.

**Checks left out.** No overflow check where `if`/`while` conditions on an integer bound the operands so that the result fits; none for `x += 1` on a variable declared once as `var x = k` with |k| <= 2^62 and changed only that way (reaching an overflow would take more than 2^62 additions, over a century at one per nanosecond). List indexes are checked with one comparison; negative indexes take a slower path.

**Inlining.** Calls of compiled functions marked `@inline`, and of other compiled functions of up to 40 Cranelift instructions unless they are marked `@noinline`, are replaced by the callee's code (Cranelift's inliner; callees are compiled first, recursive calls stay calls). Errors inside inlined code report the callee's line. Measured: a loop of 30M iterations calling three small helpers takes 185 ms inlined and 278 ms with `@noinline` on them.

A built program starts with `zyth-rt`, the runtime without the compiler, checker and tools (11 MB; the whole `zyth` is 20 MB), when it sits next to `zyth`, or with `zyth-rt-lite` (7 MB: no JavaScript engine, HTTPS kept) when the program imports no npm package; `ZYTH_RUNTIME=path` names another. The runtime still contains the interpreter's library of values, built-in functions and methods: compiled code calls it for everything but arithmetic, comparisons and control flow, which is what keeps its results and error messages identical to interpreted runs.

### 13.6 Deployment

```bash
$ zyth build --release --target linux-x64 app.zyth
$ scp app server:/usr/local/bin/ && ssh server ./app

$ zyth build --target web app.zyth
$ npx netlify deploy --dir dist     # any static host works
```

### 13.7 More Places to Run: Lambda, Containers, Edge Hosts, Deno and Bun

One server program runs everywhere: `server(port: 8080) { app -> ... }` (Section 19.2) listens on its port with `zyth run` and as a built executable; on the hosts below the same routes, middleware, sessions and CSRF checks answer the requests the host hands over. (Implemented 2026-12-01, STATUS item 94.)

```bash
$ zyth build --target lambda app.zyth -o dist/lambda      # bootstrap, function.zip, template.yaml
$ zyth build --target container app.zyth --tag app:1      # Dockerfile, then docker build
$ zyth build --target worker app.zyth -o dist/edge        # worker.mjs, server.mjs, app.mjs, zyth.wasm
```

- **AWS Lambda** (custom runtime `provided.al2023`). The output is the program built as a Linux executable named `bootstrap` (on the static runtime when it can run the program), `function.zip` (deflated; the entry marked executable) and a SAM `template.yaml` with a function URL (`sam deploy --guided` deploys it; Zyth deploys nothing itself). When Lambda starts the program (`AWS_LAMBDA_RUNTIME_API` is set), `server(...)` asks Lambda's runtime API for each event instead of listening: API Gateway HTTP APIs and function URLs (payload 2.0: `rawPath`, `rawQueryString`, `cookies`, base64 bodies), REST APIs (payload 1.0, multi-value headers and query strings) and Application Load Balancers (with or without multi-value headers) become requests; the reply goes back in the event's own format (Set-Cookie as 2.0's `cookies`, 1.0's `multiValueHeaders`; bodies that are not text in base64; `statusDescription` for load balancers). `req.secure` is true and session cookies are `Secure`. Any other event (2026-12-22) is posted to the program as `POST /_events/{source}` with the event as its JSON body (and `X-Zyth-Event`): `sqs`, `sns`, `s3`, `dynamodb`, `kinesis` (from `Records[0].eventSource`), `schedule` (an EventBridge `Scheduled Event`), `eventbridge` (other events with a `detail-type`), else `invoke` (a direct invocation's own payload). A 2xx answer's body is the function's result (its JSON, text that is not JSON as a string, nothing for an empty body: SQS's `{batchItemFailures: [...]}` works so); another status is reported as an error (`Zyth.EventFailed`, or `Zyth.NoEventRoute` naming the route to add when none answers). A failing setup block is an init error. Not done: response streaming, arm64 without an arm64 runtime (`ZYTH_RUNTIME` names one).
- **Container image.** `--target container` builds the Linux executable as `app`, writes a `Dockerfile` (`FROM scratch` for a static executable, running as user 65532; otherwise `gcr.io/distroless/cc-debian12:nonroot`, or `ZYTH_CONTAINER_BASE`), `ENV ZYTH_HOST=0.0.0.0` and `EXPOSE` with the program's `port:` (or `--port N`), then runs `docker build` (or Podman; `ZYTH_CONTAINER_TOOL`; `--no-image` writes only the files). `ZYTH_HOST` is the address `server(...)` listens on when `host:` is not given, so a container's port mapping reaches it. Certificates for outgoing HTTPS are built in (webpki-roots), so the empty image needs no files.
- **Edge hosts.** `--target worker` writes `app.mjs` (the program's checked bytecode and a `fetch` handler), `worker.mjs` (Cloudflare Workers, workerd, `wrangler dev`: zyth.wasm is imported as a module; `wrangler.toml` and `workerd.capnp` are written too), `server.mjs` (`deno serve --allow-read --allow-env server.mjs`, `bun server.mjs`; `PORT`) and `zyth.wasm`: the edge runtime `zyth-edge.wasm` (the light runtime plus zyth.net's server; pages keep `zyth-lite.wasm` without it). The program starts on the first request; each request runs the routes (single-threaded, one at a time per isolate). A Worker's text `vars` and secrets, or the process environment under Deno and Bun, are what `process.env(name)` reads. `req.secure` follows the request URL's scheme. Not done: outgoing requests (`net.get` from an edge program fails: the host's `fetch` is not wired to zyth.net), WebSockets, Fastly Compute and other WASI hosts.
- **Deno and Bun** run `--target npm` packages as Node does (the shared runtime package is read from `node_modules`; Deno needs a `package.json` naming it, as for any npm package, and reads the package's types from `index.d.ts`).
- Checked (crates/zyth-cli/tests/web_ship.rs): the program's replies to the same requests are equal under `zyth run`, a stand-in Lambda runtime API (eight events: function URL, REST API, load balancer, an SQS event), AWS's own Lambda base image with its Runtime Interface Emulator (`public.ecr.aws/lambda/provided:al2023`, the zip unzipped as Lambda would), a container built and run by Docker, workerd 2026-11-29, Deno 2.9.8 and Bun 1.4.4 (also `wrangler dev`, by hand); an npm package prints the same lines under Node 24, Deno and Bun.

---

## 14. Interop: C, Python, npm & Models

### 14.1 C FFI

```zyth
extern "C" from "sqlite3" {
    fn sqlite3_libversion() -> ptr<u8>
}

danger {
    print(str.from_c(sqlite3_libversion()))
}
```

- FFI calls require `danger`.
- The standard library wraps common C libraries safely where useful (SQLite, zlib).
- Native targets only (unless the library is compiled to Wasm): Linux, macOS and Windows (x86-64 and ARM64), and Android with the `aarch64-linux-android` build (a static musl build has no `dlopen`: there the first call stops with E0502 "this zyth is a static musl build, which cannot load C libraries", naming the gnu build; before 2026-12-22 a call without `from` gave the internal error E0905). Without `from`, the functions come from the running program on Unix and from the C runtime (`ucrtbase.dll`) on Windows; `from "m"` and `from "c"` name the C runtime on Windows.
- Arguments and results are integers, floats, `bool`, strings, `ptr<T>`, and structs by value: a Zyth `struct` whose fields are C scalars is laid out as C lays it out. There is no limit on the number of parameters (calls go through libffi).
- Variadic functions end their parameter list with `...`; the extra arguments take C's default promotions (integers as `int` when they fit in 32 bits, else `long long`; floats as `double`; strings and pointers as pointers):

```zyth
struct DivT { quot: i32, rem: i32 }
extern "C" {
    fn div(n: i32, d: i32) -> DivT
    fn snprintf(buf: ptr<u8>, size: u64, fmt: str, ...) -> i32
}
```

- Structs may hold structs by value, fixed-size arrays (`scores: i32[3]`, a list of exactly that many values; read back as a list) and unions. A union is a struct marked `@c_union` whose fields are all optional: exactly one is set when it is passed to C, and a union returned by C has every field set, each reading the same bytes (it can be passed back unchanged; its bytes are kept):

```zyth
@c_union
struct Num { i: ?i64, d: ?f64 }
struct Tagged { kind: i32, value: Num }
struct Player { name: u8[12], scores: i32[3], level: u8 }
```

- A parameter of type `fn(A, B) -> C` (scalars and pointers) takes a Zyth function, which C may call while the call runs (`qsort`'s comparison, a numerical integrator's integrand). It is invalid after the call returns: C must not keep it. An error inside it cannot unwind through C: the callback returns zero to C, later calls of it during the same C call return zero at once, and the error is raised when the C call returns.
- `ptr` values read and write C memory: `p.read_i32(at)`, `p.write_f64(at, v)` (`at` in bytes; `i8` to `u64`, `f32`, `f64`, `bool`, `ptr`), `p.offset(n)`, `p.is_null()`, `p.addr()`. Nothing is checked, as in C; it needs the `ffi` permission.
- Not supported: bit fields, packed structs, `long double`, structs inside a union's or callback's parameters, and callbacks C keeps after the call.
- **A library chosen while the program runs** (implemented 2026-12-08): `ffi.open(name, path)` (`use zyth.ffi`) makes the functions of `extern "C" from "name"` blocks come from the file at `path`, which may be computed (a config file, a plugin folder). It opens the file at once and gives `Result<(), str>`: a file that cannot be opened is an `Err` there rather than at the first call; a path without an extension also tries `.so`, `.dylib` and `.dll`. Call it before the first call of a function from `name`; opening the same name again at the same file does nothing, at another file is an `Err` (one name is one library for the whole run). It is written inside `danger` (E0501 otherwise) and needs the `ffi` permission, as calls do. A static musl build cannot open libraries.

```zyth
use zyth.ffi
extern "C" from "codec" {
    fn codec_version() -> i32
}
fn main() {
    let path = config()["codec_library"]
    danger {
        ffi.open("codec", path)?
        print(codec_version())
    }
}
```

### 14.2 Python

```zyth
use python.pandas as pd
use python.matplotlib.pyplot as plt

let df = pd.read_csv("data.csv")
let x: tensor<f32, [_, 3]> = tensor.from(df[["age", "income", "score"]].to_numpy())

plt.plot(losses)
plt.savefig("loss.png")
```

**Native builds (v0.1):** every Python library works, including packages with compiled extensions (NumPy, pandas, PyTorch, scikit-learn, OpenCV).

- Implemented by embedding CPython (via PyO3).
- Python values are dynamically typed in Zyth (type `pyobject`); converting to Zyth types is explicit (`tensor.from`, `as str`, ...).
- NumPy arrays convert to tensors without copying where layouts allow.
- Python calls hold the Python GIL; Zyth tasks keep running in parallel outside Python calls.

#### Managed Python Environments

Zyth manages Python for each project, so users never create or activate a virtual environment:

```bash
$ zyth add py:pandas            # resolves, installs, and pins pandas
$ zyth add py:torch@2.5
```

```toml
# zyth.toml
[python]
version = "3.12"                # Zyth downloads this interpreter if it isn't installed

[dependencies]
pandas = { py = "2.2.3", allow = ["fs:read:./data"] }
torch  = { py = "2.5.1", allow = ["gpu"] }
```

- Each project gets its own environment in `.zyth/python/`, created and updated automatically by `zyth run`, `zyth test`, and `zyth build`.
- Built on `uv` (a fast Python package and interpreter manager): Zyth can download the requested Python version, so a Python installation isn't a prerequisite on development machines.
- Python packages are pinned with hashes in `zyth.lock`, alongside npm and Zyth packages — one lockfile for everything.
- `zyth run` on a fresh checkout recreates the exact environment from the lockfile.
- Deployed native binaries that use Python need the environment on the target machine: `zyth build --bundle-python` ships the interpreter and packages next to the binary (a directory, not a single file); otherwise the binary provisions it on first run.

#### Python in the Browser (dropped)

Web builds do not include Python. Pyodide (CPython compiled to WebAssembly) was planned as an opt-in and dropped: it adds 6-7 MB of CPython plus packages and takes seconds to start (`docs/DECISIONS.md`). In the browser, Zyth's own tensors and npm packages that run in browsers cover what Python would have been used for.

### 14.3 npm

```zyth
use npm.marked
use npm.zod as z
use npm."date-fns".{format}

print(marked.parse("# Hello"))
```

**v0.1 scope:**
- **Web target:** any npm package that runs in a browser. Zyth's Wasm module and JS packages are bundled together.
- **Native target:** packages run in one of two engines:
  - **The embedded engine**: QuickJS-ng 0.16 (through `rquickjs` 0.14) inside the Zyth binary, with Zyth's Node.js core modules (M13; Express runs). It is the only engine that holds each package to its own `allow` list (Section 15) and limits the network, so it is used whenever the project has `[permissions]` or per-package limits, and by built programs (`zyth build`), which then behave the same on every computer.
  - **The computer's own Node.js** (22 or newer, on the `PATH` or in `ZYTH_NODE`), as a separate process: everything else in `zyth run`. Calls, callbacks into Zyth, handles and printing cross a pipe (one JSON message per line); Node's event loop runs between calls, and a call's ticks and promise jobs run before it returns, as when Node calls a callback.
  - The choice: `ZYTH_NPM_ENGINE` (`auto`, `node`, `embedded`), else `[npm] engine = "..."` in `zyth.toml`, else `auto` (as above). `node` in a project with limits falls back to the embedded engine with a note.
  - Measured (this machine, `bench` of six pure-JavaScript loops, ms): QuickJS 0.11 → QuickJS-ng 0.16 → Node 24: recursion 88 → 85 → 9, JSON 265 → 219 → 46, sort 228 → 234 → 104, string building 500 → 30 → 8, regular expressions 51 → 17 → 5, `Map` 170 → 122 → 91. Starting Node adds about 55 ms to a run (27 → 81 ms for `tests/npm/app.zyth`).
- **Not in v0.1:** native addons in the embedded engine.

**Types:** if a package ships TypeScript declarations (or has `@types/*`), Zyth uses them to type-check calls. Otherwise its values have type `jsvalue` and the compiler emits a warning.

**Install:** `zyth add npm:marked` records the dependency in `zyth.toml` and a lockfile.

### 14.4 Models

```zyth
let m = hub.load("gpt2")                              // Hugging Face Hub
let m = hub.load("meta-llama/Llama-3.2-1B", dtype: bf16)
let m = import.safetensors("model.safetensors", arch: Llama)
let m = import.onnx("model.onnx")
let m = import.gguf("model.gguf")
```

- Native readers for safetensors, GGUF, and ONNX (weights + supported ops).
- PyTorch `.pt` files are pickled Python objects, so they load through the Python bridge (native only). Prefer safetensors.
- Architectures supported out of the box are those in `zyth.nn.arch` (GPT-2, Llama, BERT, ViT, Whisper encoder/decoder in v0.1; Qwen3.5's dense text models as `Qwen35`, so `hub.load("Qwen/Qwen3.5-0.8B")` gives a trainable model). Others need their architecture written in Zyth.

**Export (no lock-in):**

```zyth
model.export("model.safetensors")
model.export("model.onnx")              // supported ops only; errors list the unsupported ones
model.export("model.gguf", quant: q4_k) // for llama.cpp / Ollama
model.export("model.mlir", input: x)     // StableHLO: XLA (TPUs, through PJRT) and IREE
model.export("model.mlir", input: x, weights: "args")   // weights as arguments, in model.weights.safetensors
```

StableHLO export (2026-10-31) lowers the same operation trace as ONNX into StableHLO's MLIR text, with the example input's static shapes: the input that Google's TPUs take (XLA through PJRT: JAX, PyTorch/XLA, Cloud TPU VMs), and that IREE compiles for CPUs and other accelerators. Covered: element-wise and comparison operations with NumPy broadcasting, matrix products (batched and broadcast), reductions, softmax and log-softmax, layer norm, gather (embeddings), slices, concatenation, masks, convolutions and pooling. Checked by running the exports of an MLP, a CNN, Zyth's Transformer, Llama and GPT-2 in XLA's CPU compiler and in IREE (`scripts/stablehlo_check.py`): the largest difference from Zyth's own outputs is 8.3e-7. Not done: running on a TPU (none here), training steps (the export is of the forward pass), and AWS Trainium (its compiler, Neuron, also takes StableHLO; not tried).

### 14.5 Exporting Zyth to Python and npm

Interop works both ways. Zyth code can be packaged as a Python module or an npm package, so Python and JavaScript developers can use Zyth without switching languages. This is the main adoption path: write one fast, shape-safe component in Zyth and drop it into an existing project.

```zyth
// fastops.zyth
@export
fn rms_norm(x: tensor<f32, [B, D]>, weight: tensor<f32, [D]>) -> tensor<f32, [B, D]> {
    return x / (x ** 2).mean(axis: -1, keep: true).sqrt() * weight
}

@export
model TinyClassifier {
    fc = Linear(784 -> 10)
}
```

**Python:**

```bash
$ zyth build --target python fastops.zyth     # produces fastops-0.1.0-<platform>.whl
$ pip install dist/fastops-0.1.0-*.whl
```

```python
import numpy as np, fastops
y = fastops.rms_norm(np.random.randn(64, 512).astype("float32"),
                     np.ones(512, dtype="float32"))
# Wrong shapes raise a ZythShapeError naming the parameter and expected shape
```

- NumPy arrays and PyTorch CPU tensors convert without copying where layouts allow.
- Type stubs (`.pyi`) are generated so editors show shapes and types.

**npm:**

```bash
$ zyth build --target npm fastops.zyth        # produces a package with .d.ts
$ zyth build --target npm-runtime             # the shared runtime, dist/zyth-runtime (once per app)
$ npm install ./dist/fastops ./dist/zyth-runtime
```

```typescript
import { rmsNorm } from "fastops";
const y = await rmsNorm(x, weight);   // Float32Array or zyth Tensor; runs on WebGPU when available
```

- TypeScript declarations are generated from Zyth signatures.
- Works in browsers, Node.js, Deno, and Bun.
- **One runtime per app.** A package holds its Zyth program and its wrappers, not zyth.wasm: the runtime is the package `@biodream-llc/zyth-runtime` (npm scope of BioDream LLC), a peer dependency at exactly the version of `zyth` that built the package. It carries the full zyth.wasm and the light one, each named in a module of its own (`@biodream-llc/zyth-runtime/lite`, `/full`) that a package imports for the one it needs, so a bundler (Vite, webpack, esbuild) ships only the files the app's packages use; one instance runs the programs of all the app's Zyth packages (each loaded once, at its first call), so the app downloads one of the two once. Deno resolves the packages by name from a `package.json` that lists them (or with `--node-modules-dir=manual`), as for any npm package. It is the light one unless a package registered by the first call uses `zyth.gfx` or `zyth.media`, mentions ONNX, StableHLO or GGUF files, asks an AI (any mention of `ai`, `llm`, `decide` or `decider`), or uses the terminal, `zyth.code` or `zyth.hrr` (a `use` of `zyth.term`, `zyth.tui`, `zyth.curses`, `zyth.code` or `zyth.hrr`); a package needing the full one that arrives later (a lazy import) starts a full instance beside it. Tensors and errors are the same classes in every package; a model belongs to the package that made it (passing it to another is E0101). Calls into the runtime run one at a time.
- **Checked bytecode.** A package carries its program as checked bytecode (the syntax tree `zyth build` checked, in a compact binary form, `zyth_syntax::bin`) beside its source (kept for messages), so the runtime neither parses nor checks it again. The light runtime has no parser, no checker, no ONNX reader, no ONNX/StableHLO/GGUF writers, no loader for compiled native code and no AI parts (`decide`, `ai "..."`, deciders, `using`, zyth.ai, zyth.llm: 0.67 MB of 7.84, measured 2026-12-12; they stop with E1031, `use zyth.ai` with E0106, if the light runtime is forced on such a program; the full and edge runtimes keep them), no terminal (`zyth.term`, `zyth.tui`, `zyth.curses`: 2.05 MB), no `zyth.code` and no `zyth.hrr` (a `use` of one is E0106 there), and its regular expressions match without the engine's speed-ups (the same results; scanning long text is about 4 times slower: 0.35 MB); it runs bytecode from the same version of Zyth only (another version's is refused: build the package again). Its standard modules written in Zyth (`zyth.nn`, `zyth.train`, ...) are inside it as bytecode too. GGUF and safetensors weights still load in it.

**React components (`--target npm-jsx`).** Zyth compiled to JavaScript, so a component is a plain JavaScript function and renders never cross into WebAssembly. `@export` functions whose name is capitalized and that return `zyth.react.Element` become components; their parameters are the props (camelCase in JavaScript), checked by `zyth check` where the component is used. Elements are tag calls (all of HTML's elements but the document's own, and SVG's, `linear_gradient` for linearGradient) with props as named arguments and a trailing block of children; `for` and `if` in the block add children, and a component's `children: Element` parameter gets its block. React's hooks are there (`use_state`, `use_reducer` with a dispatch checked against the reducer's action type, `use_effect`, `use_layout_effect`, `use_memo`, `use_callback`, `use_ref`, `use_id`, `use_transition`, `use_deferred_value`), contexts (`create_context`, `provider(ctx, value:) { }`, `use_context`, typed by the default) and react-redux's `use_selector` and `use_dispatch` (react-redux becomes a peer dependency); `tests/jsxreact` renders them with React 19 and a Redux store:

```zyth
use zyth.react.{div, h1, button, ul, li, use_state, Element}

@export
fn Counter(label: str, start: i64 = 0) -> Element {
    let (count, set_count) = use_state(start)
    return div(class: "counter") {
        h1 { "{label}: {count}" }
        button(on_click: || set_count(count + 1)) { "+1" }
    }
}
```

The package is an ES module with `index.d.ts` and React as a peer dependency. Values: integers are JavaScript numbers, exact to 2^53 (docs/DECISIONS.md); lists and tuples are arrays, structs and records objects, `None` null. Lists and structs stay values: `xs.push(x)`, `p.x = 1` and `xs[i] = v` make a new value and store it back, as React state needs. Programs print what `zyth run` prints (`tests/jsx`). **Mixed packages.** Functions JavaScript output cannot write (tensors, models, modules other than `zyth.react`, anything else refused), and functions that call them, run in WebAssembly: the build lists each with the reason and writes `wasm.js`, which runs them on the shared runtime package (above; the full runtime when the source uses `zyth.gfx` or `zyth.media`), loaded at the first call. Their answers take time, so components call them in event handlers (which become `async`) or through `use_async(|| f(x), deps: [x])`, which is `None` until the value arrives; a call while rendering is E0130. Structs, enums (with or without fields), tuples, lists and options cross both ways (arguments are decoded by the parameter's type; tuples coming back keep their kind). A model a WebAssembly function returns is a handle JavaScript can keep and give back; its methods are called the same way as WebAssembly functions (in handlers or `use_async`), and it is freed when JavaScript lets go of it. State setters take the state's type; a state that starts as `None` with no type written (`use_state(None)`) takes its type from the first `set_x(Some(value))` after it in the component (`?Line` from `set_m(Some(fresh()))`), so a setter later given another type is E0201. Top-level values JavaScript cannot hold, and top-level statements of a mixed package, run in WebAssembly when it loads. Tested by `tests/jsxmix` (rendered in Node with a React stand-in). Components themselves always run in JavaScript. **3D:** `gfx.window(..., host: "id")` puts the window's canvas into the page element with that id (elsewhere `host:` is ignored); a component renders `div(id: "id")` and calls a drawing function from `use_frame(|t| draw(t))`, which runs once per animation frame, the next only after the last finished. Calls into a package's WebAssembly run one at a time (a frame waiting for the screen is never entered by a click's call).

**Tasks and `danger` (decided 2026-11-13, docs/DECISIONS.md).** JavaScript code has no tasks. A plain function that uses `go`, `scope`, `pipeline`, a channel or `parallel for` runs in WebAssembly (the build says "it uses tasks (`go`)"); there, without threads in a browser, each task runs to its end when it starts and `parallel for` runs its passes in order, so tasks that wait for each other stop with a deadlock error. A component or a struct's method that uses them is E0131. `danger` blocks, `danger fn`, `asm` and `extern "C"` are refused anywhere in the file (E0132): C libraries and inline assembly exist in neither half. Tested by `tests/jsxmix/tasks.zyth` and `tests/jsxbad`.

**Components without React (`zyth.web.ui`).** The same build writes Zyth's own components when a file uses `zyth.web.ui` instead of `zyth.react`: an `@export` function whose name is capitalized and that returns `View` is a component, a JavaScript function that builds its part of the page once and then changes only the DOM nodes whose values changed (fine-grained reactivity, as in Solid and Svelte 5: no virtual DOM, nothing rendered twice, no React in the package). Tags and props are those of `zyth.react` (with a trailing block of children; `for`, `if`, `if let` and `match` in the block). Each view becomes an HTML template parsed once and copied for each use; every spot that reads a followed value becomes a small computation that sets one node's text, attribute or property.

```zyth
use zyth.web.ui.{div, h1, button, state, View}

@export
fn Counter(label: str, start: i64 = 0) -> View {
    var count = state(start)
    return div(class: "counter") {
        h1 { "{label}: {count}" }
        button(on_click: || { count += 1 }) { "+1" }
    }
}
```

- `var x = state(v)` is a value the page follows; reading it in a view ties that spot to it, and any change (`x = ...`, `x += 1`, `x.push(...)`, `x[i].label = ...`) updates those spots only. The changes one event handler makes are applied together. `let y = derived(|| ...)` is computed from other values and recomputed when they change; `effect(|| ...)` runs now and after each change of what it read; `let r = resource(|| f(x))` is `None` until `f` gives a value (for calls into the package's WebAssembly half, which take time) and is computed again when what it reads changes.
- `for item in items { tr(key: item.id) { ... } }` keeps one block of nodes per item, matched by `key` (by the item itself without one): a changed item updates its own nodes, a removed one removes only its nodes, and moved ones are moved (the longest run already in order stays). `if`/`if let`/`match` build a branch again only when the branch changes. A new value bound by `if let` or a pattern for the same arm keeps the arm: the spots that read the bound name run again, and a keyed `for` inside keeps its rows (an arm with a statement before its view, `let n = xs.len()`, is built again instead, so the statement sees the new value). A live list (`live(...)`) gives the page the same value for each row the server did not change, so those rows are left alone.
- Events (`on_click`, `on_input`, ...) that bubble are handled by one listener per kind on the document (and on each shadow root a custom element of the package made, below); the others listen on their element.
- A component called as `Row(label: r.label)` follows the props it is given: when `r.label` changes, only the spots of `Row` that read `label` change. A `children: View` parameter gets the block the component is called with.
- Routing: `router("history")` (the default; paths are the page's address) or `router("hash")` (paths after `#`) once at the top of the file; `route()` is the current path, followed like a state; `navigate(to)` goes to a path; `link(to: "/about") { ... }` is a link that does, without loading the page again; `route_match("/users/:id", route())` gives `Some({"id": "7"})` or `None` (`*` matches the rest).
- From JavaScript, a component is called with its props and returns DOM nodes; every package exports `mount(Component, element, props)`, which puts it into the page and returns a function that takes it out and stops its computations. Mixed packages work as with React: handlers that call the WebAssembly half wait for it, and `resource` follows its answer.

`zyth run` refuses `zyth.web.ui` (it needs a page). Tested by `tests/webui` (built, mounted in jsdom, buttons clicked; the test also counts the elements made and removed at each step) and measured against Svelte 5 and React 19 in `bench/web`.

**Loading data (`resource`, `load`, `loading`/`failed` blocks; implemented 2026-12-22, STATUS item 188).** A component loads what it shows with a closure that may wait (server calls, the WebAssembly half, page tasks); the framework runs it, follows what it read, cancels it and keeps its state, so a component needs no effect, promise or `AbortController` of its own:

```zyth
use zyth.web.ui.{div, p, span, button, state, resource, load, loading, failed, retry, View}
use shop as api

@export
fn Orders(id: i64) -> View {
    // two requests at once: the first failure cancels the other
    let both = load(|| {
        scope {
            let a = go { api.user(id) }
            let b = go { api.orders(id) }
            (a.join(), b.join())
        }
    })
    return div {
        if both.loading { "loading (try {both.tries})" }
        if let Some((u, os)) = both.value { p { "{u.name}: {os.len()} orders" } }
        if let Some(e) = both.error { p { e } button(on_click: || both.retry()) { "again" } }
    }
}

@export
fn Page(id: i64) -> View {
    return div(class: "box") {
        Orders(id: id)
        Profile(id: id)
        loading { span { "loading..." } }
        failed { e ->
            span(class: "err") { "failed: {e}" }
            button(on_click: || retry()) { "retry" }
        }
    }
}
```

- **Cancelled when it no longer matters.** `resource(|| ...)` (the value, `None` until there is one) and `load(|| ...)` run their closure at once and again whenever a followed value it read before its first wait changes (`id` above). Each run gets a scope: when a new run starts, or the component that made the load is taken out of the page, the scope is cancelled: its server calls (`@api`, 19.6.5) are aborted (the page's `fetch` gets an `AbortSignal`), its page tasks end at their next wait, a `sleep` in it ends, and an answer that comes anyway is dropped. Only the newest run's answer is ever shown.
- **`load` gives the state too:** a record `{value: ?T, loading: bool, error: ?str, tries: i64}` followed as a whole: `value` is the last answer (kept while a new run loads), `loading` is true while a run is going, `error` the last run's failure as text (a server call's `ZythApiError` message, a `Result`-less failure), `tries` how many runs started; `r.retry()` runs it again. `resource` stays `?T` (its failures go to the console, or to a boundary).
- **Tasks, scopes and channels in a load.** Inside the closure of a `resource` or `load`, `go { ... }` starts a task on the page's own thread (loads wait on the network, so no Web Worker: elsewhere `go` still runs on a worker, 14.5 above), `t.join()` waits for it, `t.cancel()` and `t.is_done()` work as for other tasks; `scope { ... }` (and `scope(timeout: s)`) waits for every task started in it, and the first failure cancels the others and is the scope's failure (10.2). `channel<T>(capacity: n)` passes values between them: `ch.send(v)` waits while it is full, `ch.recv()` gives `None` once it is closed and empty, `for x in ch` reads until then. A task reads followed values when it starts, so they count as read by the load.
- **Boundaries.** An element's children may include `loading { ... }` and `failed { e -> ... }`. The other children are built at once (their loads start) but shown only when none of the loads made while building them, in any component below, is loading for the first time and none failed: until then the `loading` block is shown, and the `failed` block when one failed, with the error's text as `e`; `retry()` in it runs the failed loads again (the loading block shows while they run). Later runs (a changed `id`) keep the content shown with its last values. Boundaries nest: a load reports to the nearest one.
- **On the server.** `renderToString` (and `zyth build --target static`, `zyth.web.ssr`) runs no loads: a boundary renders its `loading` block, `resource` is `None` and `load` loading, as the browser's first view is; `hydrate` takes those nodes over (no warning) and the content replaces the loading block when its loads are done.
- Misuse: `retry()` outside a `failed` block, `loading`/`failed` written where no children are, and `load(...)`/`resource(...)` not given to a `let` are errors at their lines.

Tested by `tests/webui/load` (golden test `loads_cancel_retry_and_show_boundaries` in crates/zyth-cli/tests/web_framework.rs): in jsdom with a `fetch` of the test's own (fixed delays, failures on demand, a log of every request and abort): two quick changes of `id` abort the first change's requests; a failing call in a `scope` aborts the other task's request; the boundary shows `loading`, the content, `failed` with the server's message, `loading` again after `retry()`, and the content; `r.retry()` runs a load again; a component taken out while its request runs aborts it; the server's HTML shows the loading block and hydrating keeps all 8 elements with no warning. `loading_parts_misused` checks the errors. Not done: streaming HTML from the server (a boundary's content sent later in the same response; the server renders the loading block), and reads after a load's first wait are not followed.

**Forms from types (`form(T)`, field rules; implemented 2026-12-22, STATUS item 190).** A struct with rules on its fields is a form, checked in the page as the user types and again on the server, with the same messages:

```zyth
// shop.zyth (both halves use it)
use zyth.api.{api, min, max, email, pattern, one_of, label, hint, file}

pub enum Plan { Free, Pro, Team }

pub struct Signup {
    @label("Your name")
    @min(2)
    @max(20)
    name: str,
    @email
    @hint("you@example.com")
    email: str,
    @min(13)
    age: i64,
    plan: Plan = Plan.Free,
    @one_of(["red", "green", "blue"])
    color: str = "green",
    @pattern(r"^[A-Z]{2}$", message: "two capital letters")
    country: ?str = None,
    newsletter: bool = false,
    @file(accept: "image/*", max_bytes: 100000)
    avatar: ?str = None,
}

@api
pub fn signup(s: Signup) -> Result<str, str> { ... }

// page.zyth
use zyth.web.ui.{div, form, field, step, View}
use shop as api

@export
fn Join() -> View {
    return div {
        // every field, in order
        form(api.Signup, submit: "Sign up", on_submit: |s| api.signup(s), on_done: |r| { ... })
        // or written out, here in two steps
        form(api.Signup, submit: "Join", on_submit: |s| api.signup(s)) {
            step(title: "You") {
                field("name")
                field("email", label: "Mail")
            }
            step(title: "Plan") {
                field("age")
                field("plan")
            }
        }
    }
}
```

- **Rules** (annotations of `zyth.api` on fields): `@min(n)` and `@max(n)` (characters for text, the value for numbers, items for lists), `@email`, `@pattern(re)` (a regular expression the text must match somewhere: anchor it), `@one_of([...])`, `@file(accept:, max_bytes:)` (a `str`/`?str` field holding the file as a `data:` URL), each with `message:` to replace its text; `@label(text)` and `@hint(text)` are for the form. A field that is not `?T` and has no default is required (text must not be empty). Messages: `required`, `at least 2 characters`, `at most 120`, `not an email address`, `must match RE`, `one of: red, green, blue`, `larger than N bytes`, and in the page `not a whole number`/`not a number`.
- **On the server**, `app.api()` checks every struct argument (and structs inside it, lists of them) before the function runs; a value that breaks a rule is a 400 `{"error": "signup: email: not an email address; ...", "fields": {"email": "not an email address", ...}}` (field paths `address.zip`, `items.0.name`; with several parameters the parameter's name first). `validate(v)` (zyth.api) gives the same as a map, in any program.
- **In the page**, `form(T, ...)` (the `form` tag with a struct type first) builds the form: an input per field by its type (text, `email` for `@email`, number for whole numbers and numbers, a checkbox for `bool`, a choice for an enum without fields or `@one_of`, a file input for `@file`), its label, and a message under it (`role="alert"`, `aria-invalid`, `aria-describedby`). A field is checked as it is typed into (after the first change), all of them on submit (the first wrong one gets the focus; nothing is sent); then `on_submit` gets the value as a `T` (numbers as numbers, an empty optional field as `None`, an enum as its variant) and may wait (call the server). Its `Err(text)`, or a failure, is shown under the form, and the server's `fields` are shown at their fields until they change; otherwise `on_done` gets what `on_submit` gave. While it runs, the submit button is disabled and the form has the class `sending`; after, `done`.
- **Written out:** in the block, `field("name")` (and `label:`) puts one field where it is, among any other children; `step(title:) { ... }` blocks make a form of steps (Back and Next buttons; Next checks the step's fields; a server error at a field of an earlier step goes back to it). `steps: [["name", "email"], ["age"]]` does the same for a generated form. A required field the block does not show is an error when the form is built.
- **Checked when built:** a field name that the struct does not have (`field("emial")`: "`Signup` has no field `emial` (did you mean `email`?"), also in `steps:`; a field of a kind no input shows (a list, a struct) when it is shown; a form without `on_submit`; `field` outside a form; a rule argument that is not a literal.
- The page is drawn again (no warning) when hydrating a server-rendered form: its inputs are the page's own.

Tested by `tests/webui/forms` (crates/zyth-cli/tests/web_framework.rs): `forms_from_types_check_in_page_and_server` (rules.zyth through `zyth run`, and in jsdom the generated form and the stepped one: 211 lines of forms.out, with the values sent), `api_checks_field_rules_before_the_function_runs` (a Zyth server's 400 bodies), `forms_work_in_chromium_with_the_server` (Chromium against the real server: the page's messages and the server's 400 for the same values are equal, a value with a file sent, the server's `Err` shown), `forms_misused`. Not done: a struct field inside the form (an address as a group of inputs), lists of fields (several emails), a file field sent other than as a `data:` URL (no multipart), and JSON bodies that leave out fields with defaults (the page always sends every field; another client must too).

**3D scenes as components (`Scene`, `Mesh`, `Camera`, `Light`; implemented 2026-12-22, STATUS item 187).** A 3D view is part of a `zyth.web.ui` view: the objects are written in a `Scene` block with props that follow state, and the framework draws them with WebGL 2 (no WebGL or three.js code in the program):

```zyth
use zyth.web.ui.{div, button, state, Scene, Mesh, Camera, Light, View}

@export
fn Spinner() -> View {
    var x = state(0.0)
    var turn = state(0.0)
    return div {
        Scene(width: 320, height: 200, background: "#101018", on_frame: |dt| { turn += dt }) {
            Camera(position: [0.0, 1.0, 5.0], look_at: [0.0, 0.0, 0.0], fov: 60.0)
            Light(kind: "ambient", intensity: 0.3)
            Light(kind: "directional", direction: [-1.0, -1.0, -1.0], intensity: 0.8)
            Mesh(shape: "box", position: [x, 0.0, 0.0], rotation: [0.0, turn, 0.0], color: "#e04040")
            for p in planets {
                Mesh(key: p.id, shape: "sphere", position: p.at, scale: p.size, color: p.color)
            }
        }
        button(on_click: || { x += 1.0 }) { "move" }
    }
}
```

- **`Scene(width:, height:, background:, on_frame:)`** is a `<canvas>` (class `zyth-scene`). Without `width`/`height` it takes its parent's size and follows it (ResizeObserver). The drawing buffer is the CSS size times `devicePixelRatio`. It draws when a prop of the scene or of an object changes (once per frame at most), and every frame while `on_frame` is given (it gets the seconds since the last frame; changes it makes are drawn in the same frame). It draws only while the canvas is on screen (IntersectionObserver) and the page is visible; `on_frame` stops too. Taken out of the page, it stops, frees its buffers and program and loses its WebGL context.
- **`Mesh(shape:, position:, rotation:, scale:, color:, opacity:, visible:, unlit:, vertices:, indices:)`**: `"box"` (1 x 1 x 1), `"sphere"` (diameter 1) or `"plane"` (1 x 1, facing up), or a mesh of its own from `vertices` (x, y, z, ...) and `indices` (flat-shaded). Positions and scales are `[x, y, z]` (a number scales all three), rotations radians about x, then y, then z; colors `"#rrggbb"` or `[r, g, b]` from 0 to 1. Lambert shading; `unlit: true` draws the color as it is.
- **`Camera(position:, look_at:, up:, fov:, near:, far:)`** (degrees; default at `[0, 0, 5]` looking at the origin) and **`Light(kind:, position:, direction:, color:, intensity:)`** (`"ambient"`, `"directional"` (default) or `"point"`; up to 8 that are not ambient; a scene with no light gets a soft one from the camera).
- Objects are written in the Scene's block, also inside its `for` (with `key:`) and `if`: an object an `if` takes away, or a row a `for` removes, leaves the scene. Every prop is followed as an element's are. Misused: an object outside a Scene, a Scene inside a Scene, a prop the part does not have (the build names the props it has).
- `canvas.$zscene.pixel(x, y)` draws and reads one pixel (CSS pixels from the top left), for tests and devtools; `frames` counts the frames drawn.
- `zyth.gfx` and the scene3d package are separate (native, wgpu); this is the browser's own WebGL 2 for pages.

Tested by `scenes_follow_state_in_chromium` (tests/webui/scene, headless Chromium 151 with SwiftShader WebGL at device pixel ratio 2: a 400 x 200 drawing buffer for a 200 x 100 canvas; pixels show the box move, change color, a sphere appear and go; frames stop off screen and start again; the scene removed is disposed with its context lost and no objects, and shown again as the state left it) and `scenes_misused`. Not done: textures, shadows, glTF models, picking (`on_click` on a mesh), WebGPU (the canvas uses WebGL 2), and drawing in server-side rendering (a server renders the empty canvas).

**AI inside components (`decide` in a page, `stream`; implemented 2026-12-22, STATUS item 186).** A component can decide, run a model on the device and show a model's output as it is made, with no server:

```zyth
use zyth.web.ui.{div, p, state, load, stream, View}

fn nearest(q: str) -> str { ... tensors ... }       // runs in the page's WebAssembly half

@export
fn Assistant() -> View {
    var text = state("")
    let label = load(|| decide "Is this spam?" from text using ai.rules(|r| if r.text.contains("!!!") { "spam" } else { "ham" }) within(seconds: 1.0) {
        spam => "spam"
        ham => "ham"
        unsure => "not sure"
    })
    let answer = stream(|| {
        let ch = channel<str>(capacity: 1)
        go {
            for w in nearest(text).split(" ") { ch.send(w + " ") }
            ch.close()
        }
        ch
    })
    return div { p { label.value ?? "..." }  p { answer.text } }
}
```

- **`decide` in a component**, where the page may wait (an event handler, `resource`/`load`/`stream`, `effect`): the decider is named with `using`: `ai.rules(|r| ...)` (`r.text` the input as text, `r.question`, `r.labels`), a function or closure given the input's text (a function of the WebAssembly half such as a model's, an `@api` call of the server, page code), or `{decide: f, dollars: price}` for one that costs something. `within(seconds:)` gives up on an answer that takes longer, and `within(dollars:)` does not ask a decider whose price is over it: both, a decider that fails and an answer of `unsure` take the `unsure` arm (the fixed fallback); a label that is none of the arms' is an error, as is `unsure` without an `unsure` arm. In a decision in a load, a new run (what it read changed) asks again. The page's own deciders cost nothing; a server's `decide` keeps its own limits. A page decision without `using` is an error at build time. Plain functions keep their decisions in the WebAssembly half, with the program's deciders (§25).
- **Models on the device** are functions of the page's WebAssembly half (tensors, `zyth.nn`, `zyth.vec`, WebGPU, as before): `resource`/`load`/`stream` call them and wait, and the half is fetched at the first call (§14.5 above), then kept by the browser's cache (a service worker for an installable page).
- **`stream(|| ...)`**: the closure gives a channel (or anything JavaScript can `for await` over, or a list); the value is followed as items come: `{items, text, done, loading, error, retry}` (`text` the items joined). It starts again, and the old one is cancelled, when what the closure read changes.

Tested by `ai_runs_inside_components` (tests/webui/ai in jsdom with the page's WebAssembly half: the rules decision following `text`, a decider that sleeps past `within(seconds: 0.05)` and one priced over `within(dollars: 0.01)` both giving `unsure`, the nearest note found by 26-dimensional letter embeddings and their cosine in WebAssembly, the answer seen partly streamed and then done, again after a new question) and `page_decisions_name_their_decider`. Not done: a language model in the test (a real one is too large for a test; the stream's source here is the on-device search, word by word), LLM deciders called from the page (an API key would be in the page: call the server's `@api` function from the decider instead), and the diary/replay of §25.6 for page decisions.

**Sign-in in pages (`current_user()`, `guard`, `SignIn`; implemented 2026-12-22, STATUS item 192).** The server's sign-in (`zyth.net.auth`, 19.6.2) reaches the page with no code of its own:

```zyth
use zyth.web.ui.{div, p, button, current_user, has_role, sign_out, guard, SignIn, SignUp, ForgotPassword, ResetPassword, PasskeyButton, View}
use shop as api                                  // @api(auth: "admin") pub fn report() -> str

@export
fn App() -> View {
    return div {
        if let Some(u) = current_user() {
            p { "{u.name}" }
            button(on_click: || sign_out()) { "Sign out" }
        }
        guard(role: "admin") {                     // the block for admins only
            button(on_click: || { said = api.report() }) { "Report" }
        }
    }
}
```

- **`current_user()`** is followed like a state: `None` until the server has said and while nobody is signed in, else `{id, name, email: ?str, roles: str[], provider}` (the server's `req.user`). The page asks `GET /api/_session` once (served by `app.api()`; it also gives the session's CSRF token) and again after each sign-in or sign-out, so every spot that reads it changes then. `has_role("admin")` is a followed `bool`; `sign_out()` posts `/api/_signout` (the session keeps its CSRF token and loses its user). On the server (`renderToString`) nobody is signed in.
- **`guard(role: "admin", sign_in: true) { ... }`** among an element's children shows its block to a signed-in user with the role (without `role:`, to anyone signed in), the `SignIn` form to nobody signed in (nothing with `sign_in: false`), a short refusal (`.zyth-denied`, `role="alert"`) to a user without the role, and nothing until the server has answered. A route guard is a guard in a route's branch (`"/admin" => guard(role: "admin") { ... }`). The role is written out (the build checks the calls inside).
- **Checked by the compiler:** `@api(auth: "user")` (anyone signed in) and `@api(auth: "admin")` (a role) say who may call a function (19.6.5); the server refuses others (401 "sign in first", 403 'needs the role "admin"'). A page's call of such a function that is not inside a `guard` for that role, or an `if has_role("admin")` (for `"user"`: any guard, or `if let Some(u) = current_user()`), is W0998 at the call, with the guard to write. A component (or function) of the same file whose every use is inside such a guard (directly, or through the components that use it) counts as guarded; uses in other files are not seen.
- **Ready parts:** `SignIn(on_done: |u| ..., next: "/", passkey: true, forgot: "/forgot", signup: "/signup")`, `SignUp(on_done:, next:)`, `ForgotPassword()`, `ResetPassword(token:)` (default: the address's `?token=`), `PasskeyButton(register: false, name:, label:, on_done:)`; each also takes `title:` and `submit:` (PasskeyButton `label:`). They are forms with a `<label>` for every input, `autocomplete` values password managers know, the server's field errors at their fields (`aria-invalid`, `aria-describedby`), the form's error in a `role="alert"` region, focus on the first wrong field, and `aria-busy` while waiting. They talk to `auth.passwords` (`/auth/password/...`) and `auth.passkeys` (its `/auth/passkey.js`, loaded when first needed); `SignIn` shows the passkey button where the browser has passkeys. After a sign-in `on_done` gets the user, else the page goes to `next`. They are built in the browser (not drawn on the server).
- **CSRF with no setup:** the page sends the session's token (`X-CSRF-Token`) with every `@api` POST and sign-in request once it has it, and asks `/api/_session` for it when a server with `net.csrf()` first refuses a call for want of it. Without `net.csrf()`, `app.api()` and `auth.passwords` still refuse a POST that carries cookies and is not JSON (what a form on another site can send without asking) or that the browser marks `Sec-Fetch-Site: cross-site`.

Checked in headless Chromium (golden test `sign_in_is_part_of_the_page`, tests/webui/auth): sign-up with a short password then a good one, the user's name, email and roles shown, a call needing a user (401 signed out, answered signed in) and one needing `admin` (403 for others, its button not shown, the admin route refused), a passkey registered with Chromium's virtual authenticator and used to sign in after signing out, a wrong password, the admin's route and call, a reset link from `on_reset` used once, CSRF refused without the token and from another site, no page errors; `api_posts_with_cookies_must_be_json_from_this_site` and `sign_in_parts_misused` (W0998 and its three guarded forms, prop and placement errors). Not done: OpenID Connect sign-in buttons as parts (a link to `/auth/NAME/login` works), email verification, conditional passkey UI (autofill), and the parts in server rendering.

**Offline and sync (`state(v, stored:, sync:)`; implemented 2026-12-22, STATUS item 193).** A state can be kept on the device and shared by a person's devices:

```zyth
var notes: str[] = state([], stored: "notes", sync: "list")        // kept, merged in order
var profile = state(Profile { name: "", city: "" }, stored: "profile", sync: "fields")
var draft = state("", stored: "draft", sync: "text")
var theme = state("light", stored: "theme")                         // this device only
let st = sync_status()                    // {online, pending, conflicts, synced}, followed
```

- **`stored: "name"`** keeps the value in the browser's IndexedDB (database `zyth-state`) under that name, read when the page starts (the first value shows until then; a change made before is put on top of it) and written after each change. Without `sync:` it stays on this device.
- **`sync:`** also sends each change to the server's `app.sync()` and takes the other devices' changes; how changes made at the same time merge is the rule named: `"last_writer"` (the whole value), `"fields"` (each field of a struct or map on its own), `"list"` (items of both sides kept, in order; a changed item is removed and added) or `"text"` (the same, per character). A change is an operation with an id (the device, a random id kept in IndexedDB, and a counter) and a clock larger than every clock the device has seen and at least the time in milliseconds; the larger clock (then device id) wins for `"last_writer"` and `"fields"`, and lists and text are an RGA (each item is put after the item it followed; items put after the same item later come first). Operations commute, so every device that has the same operations shows the same value, whatever order they arrived in. A page change is turned into operations by comparing the old and new value (fields that differ; for lists and text, what lies between the common start and end).
- **Offline:** changes made without a network wait on the device (in IndexedDB, so a reload keeps them) and are sent when the page hears `online`, after each change, and every 5 seconds while the page is visible (`globalThis.ZYTH_SYNC_SECONDS`); `sync_now()` sends at once.
- **Conflicts:** when changes that waited meet a change of the same value or field made elsewhere, the rule decides and `sync_status().conflicts` gets `{key, field, mine, theirs, kept}` (the values as JSON, `kept` "mine" or "theirs"); `resolve_conflicts()` empties the list. Lists and text keep both sides, so they have none.
- **The server:** `app.sync(store: "memory", per_user: false, path: "/api/_sync")` (`store:` a `zyth.db` database keeps them in `zyth_sync`) keeps each name's operations once each (by id) in the order they came, and answers `{"key", "since", "ops"}` with the operations after `since`; it merges nothing. `per_user: true` keeps each signed-in user's states apart (401 without a user). It takes JSON only, and refuses requests with cookies from another site.
- **Installable from one setting:** zyth.toml's `[page]` `installable = true` (or `installable = "App name"`) gives `zyth build --target page` the manifest and service worker of `installable(...)` (zyth.web.browser), named after the program, with the `icon*.png`/`icon*.svg` files beside it as icons; the page registers the worker itself.

Checked in headless Chromium as two devices (two browser contexts, golden test `stored_state_works_offline_and_syncs`, tests/webui/offline): the manifest read with no errors (installability: only "in-incognito", Playwright's profiles), the service worker in control; B sees A's list and text, not A's device-only setting; A offline (its requests cut by a stand-in network): two changes waiting, the page reloaded from the worker with its states from IndexedDB; B adds an item, sets the name and city and edits the text; A edits the text; A back online: both show `milk, eggs, jam, bread`, `Ann in Oslo` and `">hello!"` (both edits of the text kept), A is told `name: mine "Bo", theirs "Ann", kept theirs`; a removal on B reaches A; no page errors. `stored_state_misused` (4 errors), unit test `ops_are_kept_once_in_order`. Not done: rich-text or tree CRDTs, moving list items (a move is a removal and an insertion), compaction of old operations on the server, conflicts for lists and text (both sides are kept, so none are reported), a service worker sending waiting changes when no page is open (Background Sync is used by `send_later`, not here).

**Components (`Button`, `Dialog`, `DataTable`, ...; implemented 2026-12-22, STATUS item 194).** `zyth.web.ui` has a library of components with keyboard and screen-reader behaviour built in, each written for this runtime (`kit_runtime.js`, added to a package that uses one; nothing ported) after its WAI-ARIA Authoring Practices pattern. Props are named; those that read followed values are followed; `on_...` props are handlers.

| Component | Props | Pattern and keys |
|---|---|---|
| `Button(variant:, disabled:, pressed:, label:, on_click:) { ... }` | variant "primary", "secondary", "danger", "ghost" | a `<button>`; `pressed:` makes a toggle (`aria-pressed`) |
| `TextField(label:, value:, on_input:, kind:, hint:, error:, required:, placeholder:)` | `on_input` gets the text | `<label for>`; hint and error tied by `aria-describedby`, `aria-invalid` while there is an error |
| `Select(label:, options:, value:, on_change:)` | | the browser's own `<select>` |
| `Combobox(label:, options:, value:, on_change:)` | | editable combobox with list autocomplete: typing filters, Down/Up move `aria-activedescendant`, Enter picks, Escape closes (then clears) |
| `Dialog(open:, title:, on_close:) { ... }` | `on_close` when Escape or its close button shut it | the browser's modal `<dialog>` (focus kept inside, the page inert), labelled by its title, focus back where it was |
| `Popover(label:) { ... }` | | disclosure: `aria-expanded`, `aria-controls`; Escape and a click outside close it |
| `Menu(label:, items:, on_select:)` | | menu button: Enter/Space/Down open on the first item, Up on the last; Up/Down wrap, Home/End, a letter jumps, Escape closes with focus back, Tab leaves |
| `Tabs(labels:, panels:, selected:, on_change:, label:)` | `panels`: a list of views | tabs with automatic activation: Left/Right (wrapping), Home/End; one tab stop; `tabpanel`s labelled by their tabs |
| `toast(text, kind: "info", seconds: 5)` | a function | a message in a `role="status"` live region (`"error"`: `role="alert"`), with a dismiss button |
| `Tooltip(text:) { ... }` | | `role="tooltip"` named by the child's `aria-describedby`; shown on hover and focus, Escape hides it |
| `DataTable(rows:, columns:, labels:, caption:, height:, row_height:, filter:)` | rows: structs or maps | a table in a labelled scroll region; header buttons sort (`aria-sort`), a labelled filter field, the row count in a status region; only the rows in view (and 5 to 10 more) are in the DOM, with `aria-rowcount`/`aria-rowindex` |
| `DatePicker(label:, value:, on_change:)` | value "YYYY-MM-DD" | a text field and the date picker dialog: a grid of days (Left/Right/Up/Down, Home/End, PageUp/PageDown months, with Shift years, Enter picks, Escape closes), today `aria-current="date"` |
| `CommandPalette(commands:, on_run:, shortcut: "k", placeholder:)` | | Ctrl/Cmd+K opens a modal dialog with a combobox over the commands (Up/Down, Enter, Escape) |

Themes: CSS custom properties (`--zk-bg`, `--zk-fg`, `--zk-accent`, `--zk-focus`, ...) for light and dark, chosen to meet WCAG AA contrast; `set_theme("dark" | "light" | "system")` (kept in localStorage, `data-theme` on `<html>`), `theme()` is followed; `"system"` follows `prefers-color-scheme`. Focus is always shown (`:focus-visible`). Styles go in as a constructed style sheet (allowed by the server's default CSP); no inline `style` attributes are written.

Checked in headless Chromium (golden test `components_follow_wai_aria_in_chromium`, tests/webui/kit, 33 lines: each component's roles, states and keys as listed, a 500-row table with 18 rows in the DOM, the dark theme kept after a reload) and, as an outside check, with axe-core 4.14.1 (from an npm install of the tester's own; not in the repo, MPL-2.0): no violations of its WCAG 2.2 A/AA rules in light and dark themes and with the dialog, menu, popover, combobox list, date picker and command palette open (`ZYTH_TEST_AXE`). `components_misused` (3 errors). Not done: a real screen reader (NVDA, VoiceOver, TalkBack) was not run; right-to-left keys; Firefox and Safari; virtual rows of varying height; the components in server rendering (they are built in the browser).

**Accessibility checks (implemented 2026-12-22, STATUS item 195).** `zyth check` (and so `zyth build`, which refuses errors) reads the views of a file that uses `zyth.web.ui` or `zyth.react` as the tree they make (elements inside elements, `for` bodies, `if`/`match` branches) and reports:

| Code | What | Fix (`zyth fix`) |
|---|---|---|
| W0880 | an `input` (not hidden, submit, button, reset or image), `select` or `textarea` that nothing names: no `label` around it, no `label(html_for:)` of its `id`, no `aria_label`/`aria_labelledby` | `aria_label:` from its placeholder or name |
| W0881 | an `img` with no `alt` (or `aria_label`, `aria_hidden`) | `alt: ""` (decorative; write what it shows otherwise) |
| W0882 | `on_click` on an element that cannot take focus (`div`, `span`, `li`, `p`, `td`, headings, ...) unless it has `role`, `tab_index` and a key handler | make it a `button` (when `button` is imported) |
| W0883 | a heading level skipped in one component (`h1` then `h3`); a component's first heading may be any level | the level after the one before |
| E0884 | a text colour and background both written out (one `style: { color:, background_color: }`, a `style: "..."` text, or one rule of a `style(...)` sheet: `#rgb`, `#rrggbb`, `rgb()`, basic names) with a WCAG 2.x contrast below 4.5:1, or 3:1 for large text (24px, or 18.66px bold) | the nearest text colour (darker or lighter) that passes |
| E0885 | an `id` written twice where both can be on the page (not in different branches of one `if`/`match`), or written inside a `for` | none (the help shows `id: "row-{item.id}"`) |

Colours that are not written out (variables, values computed at run time, transparency) are not judged. Checked by `accessibility_is_checked_when_built` (tests/webui/a11y/page.zyth: the nine problems at their lines and none of the correct forms beside them; `zyth fix` fixes seven and leaves the two id errors; the build refuses them) and, with axe-core as an outside check on the built `warned.zyth` in headless Chromium: before `zyth fix` axe finds `heading-order`, `image-alt` and `select-name` (the warnings it can see: it does not see click handlers, and counts a placeholder as a name), after it none; unit test `contrast_ratios` (WCAG's figures: 21:1, #777 4.48:1, #767676 4.54:1).

**Devtools (`--devtools`, tools/devtools; implemented 2026-12-22, STATUS item 196).** A browser extension (Chrome and other Chromium browsers; Firefox 128+ with `manifest.firefox.json`) adds a "Zyth" panel to the developer tools for pages built with `zyth build --devtools` (npm-jsx or page targets) or run by `zyth dev`, which always records. The panel shows:

- **Components:** the tree of component instances as the page has them now (taken-out ones leave it), each with its props and its states (`state`, `derived`, `resource`, `load`, `stream`, synced states), their values, and what reads each one: view spots, derived values or effects, and in which component (`count | state | 13 | derived in Counter, view in Counter`).
- **Events and what they changed:** each event a handler ran for (`click on button.inc "+1"`), its time and number of updates, and every state it changed with the old and new value; changes outside events (a server's answer, a timer) are listed too.
- **Updates:** each run of the page's updates with its time and number of computations, as a timeline.
- **`@api` calls:** the function, its arguments with their Zyth types (`total = 3: i64`), the answer or error (or "cancelled"), and the time taken; **live queries** with their arguments, number of updates and last value.

How: the recorder (`devtools_runtime.js`, about 8 KB, only in such builds) names each component and state; the runtime calls it at a state's change, a computation's creation, an update's end and an event's handler (`$dt`, a null check elsewhere). It records only when the extension's `hook.js` has put `__ZYTH_DEVTOOLS_HOOK__` on the page before its code ran; the panel asks it for a snapshot when the page says something changed (`window.postMessage` to the page's own window, the extension's background joining a tab's page and panels). The extension asks for no permissions beyond its content scripts on http(s) pages and sends nothing anywhere.

Checked by `devtools_panel_shows_the_page` (tests/webui/devtools: the extension loaded into headless Chromium 151, the page in one tab and the extension's panel page looking at that tab in another; 32-line golden: the tree with props, states, values and readers; two clicks and a server call with the states they changed; the typed call and its answer; a live query's two updates; the tree after a component is taken out; the updates' times; no errors) and that a build without `--devtools` has no recorder (57.7 KB against 65.7 KB with it for that page). Not done: the panel inside the developer tools window itself (headless Chromium has no developer tools window; the test opens the same panel page in a tab), Firefox (not run here), editing state from the panel, time travel, React pages (`zyth.react` components are React's: use React's devtools).

**Custom elements (`zyth build --target elements`, implemented 2026-12-21, STATUS item 181).** The same components for any framework, or none: `zyth build --target elements ui.zyth -o dist/ui` builds the file as `--target npm-jsx` does, and makes each `@export` component a custom element. Importing the package defines them (`customElements.define`, unless the tag is taken); the classes are exported too (`CounterElement`). One package serves Angular, Vue, Svelte, Lit and plain HTML.

```zyth
use zyth.web.ui.{div, h2, p, button, state, style, View}

/// A counter that says how far it got.
@export
fn Counter(label: str, start: i64 = 0, step: i64 = 1, on_count: fn(i64)) -> View {
    style(r""" .count { font-weight: bold } """)
    var count = state(start)
    return div {
        h2 { label }
        p(class: "count") { "{count}" }
        button(on_click: || { count += step  on_count(count) }) { "+{step}" }
    }
}
```

```html
<script type="module">import "ui";</script>
<zyth-counter label="Clicks" start="3" step="2"></zyth-counter>
<script type="module">
  document.querySelector("zyth-counter").addEventListener("count", (e) => console.log(e.detail));
</script>
```

- **Tags.** The component's name in kebab case after a prefix: `Counter` is `<zyth-counter>`, `DataTable` `<zyth-data-table>`. `--prefix acme` gives `<acme-counter>` (lowercase letters, digits and dashes, starting with a letter).
- **Props** are properties, camelCase (`el.startValue = 5`, any value: lists and structs as JavaScript arrays and objects), and attributes, kebab-case (`start-value="5"`). An attribute's text is turned into the prop's type: whole numbers (truncated) and numbers by `Number`, `bool` is true when the attribute is there unless it is `"false"`, `str` as it is, anything else (lists, structs, maps) as JSON. Text that is not of the type gives the prop's default, with a warning in the console; a removed attribute, or a property set to `undefined`, gives the default too. Text given to a property that is not `str` is read the same way (Vue sets a static `step="2"` as the property). A changed prop changes only what reads it, as when a Zyth parent passes it: `state(start)` reads `start` once, so a later `start` does not reset the count. Properties set on an element before the package defined it are kept. A prop named like one of HTMLElement's own properties (`title`, `hidden`, `id`, ...) hides it, and the build warns.
- **Events.** A callback prop (`on_count: fn(i64)`) is a `CustomEvent` named after it without `on_` in kebab case (`count`; `on_value_change` is `value-change`), with `bubbles` and `composed` set, so the page hears it outside the shadow root. Its `detail` is the value given (`null` for none, an array for several).
- **Slots.** `children: View` is the default slot, another `View` prop (`footer: View`) the named slot `footer`: `<zyth-card><p>body</p><b slot="footer">foot</b></zyth-card>`. A slot read where an `if` shows it again comes back with it.
- **Shadow DOM.** Each element has an open shadow root, and the package's scoped `style(...)` CSS is adopted into it (one constructed style sheet shared by all, a `<style>` element where the browser has none). Event handlers inside work as in the page: the shadow root gets its own listeners, also for events that do not leave it (`change`, `submit`). `--light-dom` builds them without a shadow root: the view goes into the element itself, the page's CSS reaches it, and the element's children are the slots' contents (by `slot="name"`).
- **Closed shadow roots and form controls (2026-12-22).** `--closed-shadow` attaches closed shadow roots (the page's scripts get `shadowRoot === null`; the element keeps its own reference and works the same). A component with a `value` prop is a form-associated element (`static formAssociated`, `attachInternals()`): inside a `<form>` its `name` attribute and value go into the form's data (text; lists and maps as JSON; `None` leaves it out), updated by its `change` and `input` events and by a `value` attribute or property set from outside (which also builds the control again from the new value), `form.reset()` brings back its `value` attribute, a disabled `<fieldset>` sets its `disabled` prop (when it has one) and leaves it out of the data; `el.form` and `el.validity` are the internals'. Tested by `elements_are_form_controls_and_take_closed_shadow_roots` (tests/elements/form, Chromium).
- **When it is built, and taken out.** An element is built at the end of the task it is put into the page in (after the task's microtasks), so a framework that makes the element, puts it in and then sets its properties (Angular does) builds it once, with those props. Taken out of the page and not put back by the end of the task, its view is removed and its computations stop (`effect`s run no more, nothing reads its props); moved within one task it is kept. Put back later, it is built again from its props.
- **Types and the manifest.** `index.d.ts` declares each class with its props and typed events (`addEventListener("count", (e) => e.detail)` is a `number`), and adds the tags to `HTMLElementTagNameMap` (`document.querySelector("zyth-counter")` is a `CounterElement`). `custom-elements.json` (the Custom Elements Manifest, schema 2.1.0; named by `package.json`'s `customElements`) lists each element's tag, attributes, fields with their types and defaults, events and slots, for editors and frameworks. `package.json` has `sideEffects: true` (importing defines the elements).
- **In frameworks.** Vue: `app.config.compilerOptions.isCustomElement = (t) => t.startsWith("zyth-")` (or the same in the Vue plugin of the bundler); Vue sets bound props (`:label="x"`) as properties and hears `@count`. Angular: `schemas: [CUSTOM_ELEMENTS_SCHEMA]`, `[label]="x"` and `(count)="f($any($event).detail)"`; for typed inputs use `--target angular` (below). Plain HTML: attributes, properties and `addEventListener`.
- A package with a WebAssembly half works as with `--target npm-jsx` (it needs the shared runtime package).

Tested by `tests/elements` (golden tests in `crates/zyth-cli/tests/web_elements.rs`): `jsdom.mjs` checks 23 things in jsdom with a shadow root and 22 with `--light-dom` (attributes and properties, typed values and bad text, the event, slots, a style in the shadow root, a moved element kept, a removed one whose effect no longer runs and whose props nothing reads, put back and built again); `browser.mjs` drives the same page made three ways in headless Chromium (Chrome for Testing 151, Playwright 1.55): plain HTML (`tests/elements/plain`, elements upgraded after properties were set on them), Vue 3.5 (`tests/elements/vue`, Vue's own browser build) and Angular 22 (`tests/elements/angular`, the `elements` app, zoneless): props set by attribute and by the framework's bindings, events heard by the framework, slotted children the framework changes, the scoped style applied, the element taken out by the framework with its computations stopped and put back. All three print the same `browser.out`. The package's declarations and manifest are checked by `elements_package_has_declarations_and_manifest`.

**Angular components (`zyth build --target angular`, implemented 2026-12-21, STATUS item 182).** `zyth build --target angular ui.zyth -o ui-angular` writes an Angular library: one standalone component per `@export` component (`src/lib/counter.ts`, the class named as the component, selector `zyth-counter`, `--prefix` as above), `src/lib/zyth.ts` (the compiled Zyth code and runtime, not type-checked by TypeScript: Zyth checked it), `src/public-api.ts`, `ng-package.json`, `tsconfig.lib.json` and `package.json` (`peerDependencies: {"@angular/core": ">=17.3.0"}`, the first version with `input()` and `output()`; `tslib` and the npm packages the file uses as dependencies). Run in an Angular workspace with ng-packagr in `node_modules`, `zyth build` also runs it, which writes the package in Angular Package Format (`ui-angular/dist`: `fesm2022/`, `types/`, partially compiled for any later Angular); elsewhere it says the command (`npx ng-packagr -p ui-angular/ng-package.json -c ui-angular/tsconfig.lib.json`).

```ts
import { Counter } from "ui-angular";

@Component({
  imports: [Counter],
  template: `<zyth-counter [label]="name()" [start]="3" (count)="heard($event)" />`,
})
export class App {
  name = signal("Clicks");
  heard(n: number) { ... }
}
```

- **Inputs** are signal inputs typed from the Zyth parameters: a parameter without a default is `input.required<T>()`, one with a default `input<T>()` (`undefined` gives Zyth's default). Angular's compiler checks the templates that use them: a wrong type is TS2322 and a missing required input NG8008. Each input is copied into the Zyth value the view follows (by an Angular `effect`), so a changed input changes only the DOM nodes that read it; the components are `OnPush` and need no zone.js.
- **Outputs.** A callback parameter is an `output()` named without `on` (`on_count: fn(i64)` is `count = output<number>()`; none for `fn()` is `output<void>()`, several values an array).
- **Content.** `<ng-content>` fills the slots: an element with `slot="footer"` goes to `footer: View`, the rest to `children`. Angular keeps the projected content up to date as usual.
- The view is built after the component's view (`ngAfterViewInit`) and removed, with its computations stopped, when Angular destroys the component (`ngOnDestroy`). No view encapsulation: Zyth scopes its `style(...)` CSS itself.
- Only components that run all in JavaScript: a file with a WebAssembly half (tensors, models, tasks) is refused, naming the functions (use `--target elements` for those).
- **Source maps** (2026-12-23). The package's maps (`dist/fesm2022/*.mjs.map`, made by ng-packagr) lead to the `.zyth` file, its text inside: `zyth build` carries the places they give in `src/lib/zyth.ts` on to the Zyth lines they came from (the runtime's lines keep pointing at `zyth.ts`). So devtools and Node's `--enable-source-maps` show Zyth lines through an Angular app's own maps. `--no-source-map` leaves the maps as ng-packagr wrote them; so does `--minify`.
- **Assets** (2026-12-23). An `assets/` folder beside the program goes into the package (`assets/`, and `dist/assets` through `ng-package.json`'s `assets`), processed as for the other targets. `asset("logo.svg")` is the URL `assets/PKG-angular/logo.HASH.svg` against the page's `<base href>`, Angular's convention for files an app serves; the app copies the package's files there in `angular.json` (`zyth build` prints the line: `{"glob": "**/*", "input": "node_modules/ui-angular/assets", "output": "assets/ui-angular"}`).

Tested by `angular_target_builds_type_checks_and_runs` with the workspace `tests/elements/angular` (Angular 22.3, ng-packagr 22.3, TypeScript 6.0): `zyth build` runs ng-packagr; `ng build components` builds an app using the package with strict templates; `ng build bad` must fail with TS2322 (text for a number input), TS2345 (an output's number taken as text) and NG8008 (no `label`); `ng test components` runs 4 TestBed tests (Vitest in jsdom, zoneless: inputs followed, the output and the component's own state, content in the slots with list and yes/no inputs, computations stopped when Angular destroys the component); and the app in headless Chromium prints the same `browser.out` as the custom elements; Node's source-map reader finds the `.zyth` line of a call in the package's map; and `tests/elements/logo/logo.zyth` (an `assets/` image) built as a package and used by the `logo` app shows its image (40x20) in headless Chromium. The same package, installed in the workspace `tests/elements/angular17` (Angular 17.3, its CLI and TypeScript 5.4, zone.js), builds the same app with strict templates and gives the same `browser.out` (the peer range starts at 17.3 because the package needs only `input()`, `output()`, `effect()` and `inject()`; its partially compiled components declare `minVersion: "17.1.0"`, and say `standalone: true`, which Angular before 19 needs). Not tested: Angular 18 to 21, and server-side rendering with Angular (the view is built in the browser only).

**Using Zyth in Next.js (and React Router / Remix; implemented 2026-12-21, STATUS item 183).** A `--target npm-jsx` React package works in Next.js (App Router and Pages Router), in React Router 7's framework mode (Remix's successor) and in Remix 2 as it is: install it (and, for a package with a WebAssembly half, the runtime package) and import it from pages, layouts, route handlers, server actions, loaders and actions.

- **Server and client components.** The package also writes `client.js`, which starts with `"use client"` and gives the components that need the browser: those that call a hook (`use_state`, `use_effect`, `use_context`, ...) or `provider`, have a closure (an event handler, an effect), take an `on_...` or `ref` prop, or use zyth.web.browser or WebAssembly. `server.js` gives those through `client.js` and everything else (components with none of these, plain functions, `@api` calls) as it is; `package.json`'s `exports` names it under the `"react-server"` condition, which Next.js's server-component graph reads, so a stateless component renders as a React Server Component (no JavaScript for it in the browser) and an interactive one is a client component. A package with no interactive components has no `client.js`. Elsewhere (`default`) the package is `index.js`, unchanged.
- **Rendering on the server.** Importing the package touches no browser globals (`window`, `document`, `localStorage`), so `next build`, `next start` and `react-router build` render the components to HTML; hydration in the browser gives the same tree (no mismatch warnings). `create_context` works under the `"react-server"` condition too (React's server build has no `createContext`: the context is then `null`, and only client components use it).
- **The WebAssembly half only in the browser.** `index.js` no longer imports `wasm.js` statically: it loads it with `import("./wasm.js")` (its own chunk in bundlers) at the first call, and a browser starts fetching it when the package is imported; a server never loads it. A component that calls a WebAssembly function in `use_async` therefore renders its `None` branch on the server (the placeholder, e.g. "loading..."), and the value appears after hydration. `wasm.js` names its source file without the `new URL("...", import.meta.url)` pattern, so bundlers do not copy the `.zyth` file as an asset. The functions the package exports from its WebAssembly half (and `load`) are async wrappers that load it first.
- **`@api` functions from the server.** A package's calls of the server's `@api` functions (full stack, 19.6.5) work from route handlers, server actions, server components, loaders and actions: with no page origin there, the environment variable `ZYTH_API_BASE` (or `globalThis.ZYTH_API_BASE`) names the Zyth server (`ZYTH_API_BASE=http://127.0.0.1:8080 next start`); without it the call fails with a message saying so.

```js
// app/page.jsx (a server component)
import { Badge, Counter, Learner, total } from "widgets";

export default async function Page() {
  const t = await total(20, 22);            // the Zyth server's `add`, called from the server
  return <main><Badge label="apples" n={3} /><Counter label="Clicks" start={2} /><Learner /><p>{t}</p></main>;
}
```

Tested by crates/zyth-cli/tests/web_react_ssr.rs with the apps of `tests/react-ssr` (Next.js 16.5, React Router 8.5 framework mode with Vite 7, React 19.3; `npm ci` in each): `next build` + `next start` and `react-router build` + `react-router-serve`, the server HTML checked (the stateless component as a server component: no client reference for it in the RSC payload; the WebAssembly placeholder; the server's `@api` call), a route handler / resource route calling `@api`, then headless Chromium: hydration, the WebAssembly value arriving, two clicks, a server action / action posted, and no console warnings or errors. The same checks pass (2026-12-23) for a Pages Router page of the Next.js app (`pages/old.jsx`: the server's call in `getServerSideProps`, API routes for the route and the "action"; every component is a client component there) and for a Remix 2 app (`tests/react-ssr/remix`: Remix 2.17 with Vite 6 and React 18.3, `remix vite:build` + `remix-serve`, loader, action and resource route; React 18 is inside the package's `react >=18` peer range). In Remix 2 a resource route answers with `json()` from `@remix-run/node`: `remix-serve` installs its own `Response`, which has no `Response.json`.

**React Native (`zyth.react.native`; implemented 2026-12-21, STATUS item 184).** `use zyth.react.native.{View, Text, Pressable, TextInput, ScrollView, FlatList, Image, StyleSheet}` gives React Native's components (also `SectionList`, `ImageBackground`, `SafeAreaView`, `Button`, `Switch`, `ActivityIndicator`, `Modal`, `KeyboardAvoidingView`, `TouchableOpacity`, `RefreshControl`, `StatusBar`), compiled by the same `--target npm-jsx` path as web React: hooks come from `zyth.react`, components return `Element`, and each React Native component is called like a tag (props as named arguments, children in a trailing block; `Text() { "Add" }` needs the `()` because a capitalized name before `{` is a struct literal). The package imports `react-native` and names it as a peer dependency (`>=0.74`).

- **Props** are camelCase (`on_press` -> onPress, `on_change_text` -> onChangeText, `key_extractor`, `render_item`, `accessibility_label`), with React Native's own `testID` and `nativeID` for `test_id` and `native_id`. Closures are passed as functions (`render_item: |info: { item: Item }| Text() { info.item.text }`).
- **Styles.** `let styles = StyleSheet.create({ title: { font_size: 20, font_weight: "bold" } })` keeps the style names and makes their properties camelCase; the checker types the result as the record it was given, so `styles.title` is checked. `style:` takes a record (camelCased), a style, or a list of styles (`style: [styles.row, styles.done]`). `StyleSheet.compose` and `StyleSheet.flatten` are there too.
- **No WebAssembly, no browser.** React Native runs JavaScript in Hermes, which has no WebAssembly: a file that uses `zyth.react.native` and has functions that would run in WebAssembly (tensors, models, tasks), uses zyth.web.browser or zyth.web.ui is refused at build time, naming each function and why, with the advice to keep those parts on a Zyth server (`@api` functions, called with `fetch`; set `ZYTH_API_BASE` in the app, as there is no page origin). `zyth run` refuses the module (E0106).

Tested by crates/zyth-cli/tests/web_react_native.rs: the package's code, the refusals, and the Expo app of `tests/react-native/app` (Expo 58, React Native 0.88, React 19.3; `npm ci`): Jest with jest-expo's react-native preset and @testing-library/react-native 14 renders the components, types into the `TextInput`, presses `Pressable`s and checks the `StyleSheet` styles (no console warnings), and `expo export --platform android` and `--platform ios` bundle the app with Metro into Hermes bytecode. Not run on an emulator or a phone; no native Android (Gradle) or iOS (Xcode) build was made.

**Browser APIs (`zyth.web.browser`, 2026-12-01).** The browser's own APIs, typed: the module is written in Zyth (`stdlib/web_browser.zyth`: its structs, functions and methods), so `zyth check` checks names, arguments and results, and closures given for its callbacks get typed parameters (`ws.on_message(|m| ...)` makes `m` a `str`). The JavaScript build turns each call into the browser call it stands for. Calls marked "waits" give their answer later (IndexedDB, the clipboard, a position, a file picker, `fetch`, an audio rendering, a WebRTC offer): they may be written where the page may wait (event handlers, `resource`, `effect`, `use_async`) and in plain functions, which then wait too (they become `async`, and the same rule applies to their callers); while a component is drawn they are E0130. `zyth run` refuses the module.

```zyth
use zyth.web.ui.{div, p, button, state, View}
use zyth.web.browser as b

@export
fn Notes() -> View {
    var shown = state("")
    return div {
        button(on_click: || {
            let db = b.open_db("notes", stores: ["notes"])
            db.put("notes", "first", { title: "Milk", done: false })
            shown = "{db.get("notes", "first")} ({db.count("notes")} kept)"
            b.local_storage().set("last", "first")
        }) { "keep" }
        p { shown }
    }
}
```

- Storage: `local_storage()`, `session_storage()` (`get` gives `?str`, `set`, `remove`, `keys`, `clear`, `len`). IndexedDB: `open_db(name, stores: [...], version:)` gives a `Db` with `put`, `get` (`?any`), `delete`, `keys`, `all`, `count`, `clear`, `close`; values are any Zyth value (structs, lists, maps, tuples keep their kind).
- `fetch(url, method:, body:, headers:)` gives an `Answer` (`status`, `ok`, `text`, `headers`, `url`); `connect(url)` a WebSocket (`Socket`: `send`, `send_bytes`, `on_open`, `on_message`, `on_bytes`, `on_close`, `on_error`, `close`, `state`; `http(s)` and paths become `ws(s)`); `listen(url)` an EventSource (`on_message`, `on(event, f)`, `on_open`, `on_error`, `last_id`, `close`).
- `copy_text`, `paste_text`; `ask_notifications`, `notifications_allowed`, `notify(title, body:, tag:, icon:)` (a `Notice`: `on_click`, `close`); `position(high_accuracy:, timeout:, max_age:)` (a `Position`: `latitude`, `longitude`, `accuracy`, `altitude`, `heading`, `speed`, `time`) and `watch_position(f)`; `pick_files(accept:, multiple:)` (`File`: `name`, `size`, `kind`, `modified`, `text()`, `bytes()`), `on_drop_files(id, f)` (the element gets the class `drop-over` while files are over it), `save_file(name, text)`.
- `canvas(id)`: the 2D context of a `<canvas>`, the Canvas API's calls in snake_case (`fill_style`, `fill_rect`, `begin_path`, `arc`, `fill_text`, `measure`, `draw_image` (waits), `pixels`, `put_pixels`, `to_data_url`, transforms). `audio()` and `offline_audio(seconds, rate:)`: oscillators, gains, filters, buffers of samples, sounds loaded from a URL, an analyser (`frequencies`, `waveform`); `render()` gives an offline context's samples. `peer(ice:)`: WebRTC (`channel(label)`, `on_channel`, `offer()`, `answer(offer)`, `accept(answer)`, `add_camera`, `on_track`, `on_state`); the offer and answer are text with every ICE candidate in them, so two pages need to pass only those two messages (by a WebSocket, say).
- **Tasks on Web Workers.** Where the page may wait (an event handler, `resource`, `effect`, `use_async`), `let t = go { ... }` runs the block on a Web Worker and `t.join()` waits for its value (`t.is_done()`, `t.cancel()`). The values the block uses are copied in (structured clone; tuples keep their kind); the block may call the file's plain JavaScript functions and the browser APIs workers have, and may wait itself. The package gets `worker.js` (its plain functions and each task's block); workers are kept and reused, at most one per core (`workers()`; `in_worker()` says where code runs). An error in the task is the error of `join()`. As in `zyth run`, a handler waits at its end for the tasks it started and did not join, and the first of them to fail is the handler's error. Where the page may wait, `channel<T>(capacity: n)` makes a channel on the page that its tasks may use: `ch.send(v)` waits while it is full, `ch.recv()` gives `None` once it is closed and empty, `for x in ch` reads until then, `ch.close()`. A task given the channel gets a stand-in on its worker whose calls go to the page's channel as messages; its `send` waits until the page's channel has taken the value, so a full channel holds the worker back, and it may also read from the page. Several tasks may share one channel. A channel goes to a task only as a value the block uses directly (not inside a list or struct). A task cannot make a channel itself (E0130). `sleep(s)` waits there too. A component's own body still may not start tasks or make channels (E0131), and plain functions with `go`, `scope`, channels or `parallel for` still run in the WebAssembly half.

Checked in headless Chromium (Chrome for Testing 151.0.7922.34, its new headless mode) by `tests/web/browser/apis.zyth` (golden test `browser_apis_work_in_chromium`), against Zyth's own server for the WebSocket echo and the event stream (`tests/web/browser/server.zyth`): every API above gives the expected value; two tasks of the same size on workers take about as long as one (in one run 411 ms for two, 388 and 394 ms for one), and the data kept in localStorage and IndexedDB is there after a reload; the canvas pixels are the colours drawn; the offline oscillator's samples match `0.5 sin(2π · 1000 t)` within 0.001; a WebRTC data channel between two peers in one page carries a message both ways. `tests/web/browser/node.zyth` (golden test `browser_apis_work_in_node`) calls `fetch`, `local_storage`, `connect` and `listen` in Node.js 24, which has them (`--experimental-webstorage`, `--experimental-eventsource`). Not checked: a real camera and microphone (`add_camera` is written but not driven: Chromium's fake devices only), notifications on a desktop (headless Chromium makes them; its separate headless shell does not), a real device's position (Chromium's emulated one), Firefox and Safari.

**A page (`zyth build --target page`, 2026-12-01).** `zyth build --target page app.zyth -o dist` writes a folder any static host can serve: `index.html`, which shows the `@export` component named `App` (else the first exported component; React's `createRoot` for React components), and `app.js`, one ES module with the compiled file and everything it imports: the npm packages it uses and theirs, React itself for React components, the WebAssembly half and its runtime package (with `zyth.wasm` copied next to it), `worker.js` for tasks. Files a package names with `new URL("./file", import.meta.url)` are copied into `assets/`, CSS files it imports go into `app.css`.

**A new web app (`zyth new web-app <dir>`, 2026-12-22, STATUS item 198)** starts a project with a page and its server: `app.zyth` (a `zyth.web.ui` page with a `guard`, a form from a struct and a live list), `api.zyth` (its `@api` functions), `server.zyth` (sessions, `net.csrf()`, `auth.passwords`, `app.api()`, the built page), zyth.toml (permissions `net`, `fs:read:./dist`, `env`) and a README: `zyth build --target page app.zyth -o dist && zyth run server.zyth`.

**npm packages in pages (2026-12-01).** A page (React or `zyth.web.ui`) may `use npm.X`: calls compile to calls of the package's own JavaScript (`use npm.marked` then `marked.parse(src, gfm: true)`: named arguments become one options object after the positional ones, as in §14.6; `Cls(args, new: true)` constructs; a module called as a function is its default export). Without a `.zyi` file, the calls are typed from the package's TypeScript declarations (§14.6, step 3). `--target npm-jsx` imports the packages by name and lists them in the package's `dependencies` (at the installed versions) for the app's bundler; `--target page` puts them into `app.js` itself, following `import`, `export ... from`, `import("...")` and `require("...")` through the project's `node_modules` as a browser bundler does: the `browser`, `import`, `module` and `default` conditions of `exports` (subpaths and `*` patterns), then the `browser` field (a file or a package swapped or left out), `module` and `main`; Node's own modules are left out. ES modules keep their export semantics except one: a name is read from the module that exports it once, when the importing file starts (an `export let` changed later is not seen); CommonJS files get `module`, `exports` and `require`, and importing one gives `module.exports` as the default export and its properties as named ones; JSON files are their value. `process.env.NODE_ENV` is `"production"`, and the files only the other branch of an `if (process.env.NODE_ENV === "production")` would load are left out (React's development builds: a React page went from 1,896 KB to 662 KB of JavaScript). Otherwise the code is copied as written (not minified or tree-shaken). Checked with React 19.3 too (golden test `react_pages_bundle_react`). A package that cannot be found or read is E0138. Checked in headless Chromium by `tests/web/browser/npm/page.zyth` (golden test `npm_packages_go_into_a_page`: an ES module with `exports` conditions, a `browser`-condition file, `export *`, a re-exported default, a class, a JSON import and a data file, importing a CommonJS package whose `browser` field swaps one file and leaves out `fs`; the browser asks for `/` and `/app.js` only), and by hand with real packages from the npm registry: a page using date-fns 4.4.0, nanoid 6.0.2 and marked 18.4.0 worked in Chromium (309 files, 763 KB of JavaScript, as date-fns's index imports every one of its functions and nothing is tree-shaken). With `--minify` (2026-12-22) the whole `app.js`, the packages' code included, is made smaller by the same minifier as the page's own code (white space and comments; names kept, nothing left out): the React page 677,696 -> 496,650 bytes, and it and the npm test page work the same (`react_pages_bundle_react`, `npm_packages_go_into_a_page`).

**Installable pages that work offline (2026-12-01).** A page that calls `installable(...)` (zyth.web.browser) at the top of the file gets, from `zyth build --target page`, a web manifest (`manifest.webmanifest`: name, short name, description, start URL, display, colours, and the `icons`, image files next to the source whose sizes the build reads) and a service worker (`sw.js`) that keeps the page's own files (and the `offline:` list) for use without a network and is registered when the page loads. `cache_route(pattern, strategy, max_age:, timeout:)` rules (first match wins; patterns `/api/*`, `*.png`, `/news/:id`) say how the worker answers other requests: "network-first" (the kept copy after `timeout` seconds or a failure), "cache-first" (kept copies older than `max_age` seconds are fetched again), "stale-while-revalidate", "network-only", "cache-only"; without a rule the page's own files are cache-first, other navigations go to the network with the kept `index.html` as the fallback (so history routing works offline), and the rest is left to the browser. The arguments are read by the build, so they are written out (E0139 otherwise).

- `send_later(url, body:, method:, content_type:)` sends a request now, or keeps it in IndexedDB when there is no network and gives `false`; the service worker sends what is kept on its Background Sync event (tag `zyth-queue`, where the browser has Background Sync) and when the page sees the network come back. `queued()`, `online()`, `on_online(f)`, `offline_ready()`, `install()` (the browser's install prompt, when it offered one).
- Web push: `push_subscribe(vapid_public)` subscribes (after asking for notifications) and gives the subscription as JSON for the server; the worker shows each message as a notification (a JSON message `{"title", "body", "tag", "url"}` gives its parts; a click opens `url`) and passes its text to the page's `on_push(f)`. The server sends with `zyth.web.push`: `push.keys()` makes the VAPID key pair (P-256, base64url; keep it), `push.send(subscription, payload, vapid: keys, subject: "mailto:...", ttl:, urgency:, topic:)` encrypts the message for that browser (RFC 8291: ECDH on P-256, HKDF-SHA-256, AES-128-GCM, the `aes128gcm` coding of RFC 8188), signs it for the push service (RFC 8292: an ES256 JWT, `Authorization: vapid t=..., k=...`), posts it, and gives `{status, body}` (201 taken; 404 or 410 when the subscription is gone). `push.encrypt` and `push.vapid` give the encrypted body and the header alone. No cryptography of Zyth's own: P-256 and ECDSA come from RustCrypto's `p256` (audited), HKDF, AES-GCM and random numbers from `ring`. Argument mistakes are E0659.

Checked: RFC 8291's Appendix A example gives the same bytes (a unit test and `tests/web/browser/push_send.zyth`); Node's own crypto decrypts what `push.send` posted to a stand-in push service and verifies its VAPID signature (`tests/web/browser/push_check.mjs`, golden test `web_push_is_sent_as_the_rfcs_say`). In headless Chromium (`tests/web/browser/offline/app.zyth`, golden test `installable_pages_work_offline`): Chromium reads the manifest with no errors and no installability errors; the worker takes over; with no network (the page reaches the server through a proxy that then refuses every connection, plus Playwright's offline mode) the page reloads from the worker, the network-first answer is the one kept, the stale-while-revalidate file is there; a note written offline is kept and reaches the server when the network is back (the test sends the page the `online` event, which headless Chromium does not fire when Playwright's offline mode ends); the worker's sync event (dispatched through the DevTools protocol) sends a kept request; a push message (delivered through the DevTools protocol) is shown as a notification and reaches the page. Not checked: a real push service (subscribing needs Chromium's, Google's, which this machine's tests do not use: in an incognito profile `push_subscribe` fails with "Registration failed - permission denied", in a normal one it got no answer in 15 s), the install prompt itself, installing on a phone, Firefox and Safari.

Not in JavaScript output yet, reported at build time (E0130) or moved to WebAssembly as above: `?`, `mut borrow`, sets, loops that change their items in place, generators, AI blocks, local modules, and methods not mapped yet.

**Server-side rendering, hydration and static sites (`zyth.web.ui`; implemented 2026-12-01).** A page's first view can arrive as HTML, made on a server or by the build, and the page then takes it over without drawing it again: hydrating runs the same view code, but each template takes the page's next node instead of a copy, each spot takes the nodes the server put there, and the computations tie themselves to those nodes. No node is replaced.

```sh
zyth build --target static site.zyth -o dist/site        # one HTML file per page
zyth build --target static site.zyth -o dist/site --route /users/7 --props '{"start": 5}' --shell page.html --entry App
```

```zyth
use zyth.net.{server}
use zyth.web.ssr

let site = ssr.load("dist/site")                         // the folder the build wrote
server(port: 8080) { app ->
    app.get("/*path") { req -> site.respond(req) }       // pages rendered per request, and _zyth/ files
}
```

- **`zyth build --target static FILE -o DIR`** builds the file's components as `--target npm-jsx` does (into `DIR/_zyth/app.js`), then renders the site's component (`App` if the file exports one, else the first exported component; `--entry Name` picks another) once per page: `/` first, then every path a rendered page links to inside the site (`link(to: "/about")`, `a(href: "/about")`; no query, fragment or file name with a dot), and the `--route` paths (for pages nothing links to, such as `/users/7`). `/` is written to `index.html`, `/a/b` to `a/b/index.html`, which static hosts serve at `/a/b` and `/a/b/` (`route()` reads `/a/b/` as `/a/b`). `--props '{...}'` (JSON) are the component's props on every page. Each page is the shell page (`--shell FILE`, with `<!--zyth-app-->` where the app goes; by default a plain HTML5 page titled after the file) with `<div id="zyth-app">` holding the first view, and a module script that calls `hydrate(App, element, props, { path })`. A mixed package (one with a WebAssembly half) also gets the shared runtime in `_zyth/runtime/` and an import map for it. With `router("hash")` only `index.html` is written (W0199): the path after `#` never reaches a server. Up to 10,000 pages. `404.html` is written too (history routing; unless a page is at `/404`): the view at `/404`, which is the router's last arm in most sites, hydrated at whatever path the browser shows (static hosts such as GitHub Pages, Netlify, Cloudflare Pages and S3 send it for a path with no file). `--base /docs` builds a site served below the host's root: the files are the same, the scripts are loaded from `/docs/_zyth/`, `link(to: "/about")` points at `/docs/about`, `navigate` goes there, `route()` is the path after the base (`hydrate`, `mount` and `renderToString` take the base as `{ base: "/docs" }` / a fourth argument; `site.json` keeps it and `site.respond` strips it from requests). A plain `a(href:)` is not changed. **The page's head:** `page_title(text)` and `page_meta(name, content)` in a component set `document.title` and a `<meta name=...>` tag in the browser, followed like any spot (a page that changes them changes the document's); on the server they go into each page's `<head>` (the shell's `<title>` is replaced, a meta tag of the same name replaced or added).
- **On the server** the page's code runs in the JavaScript engine npm packages use (QuickJS), with a small DOM of its own; the build and `zyth.web.ssr` use the same one. Effects (`effect(...)`) do not run there, `resource(...)` stays `None`, calls into the WebAssembly half are not made, and `route()` is the page's path; the browser does all of these after hydrating, as it would after mounting. A component that fails while rendering stops the build with E0199 and the JavaScript error (its lines are those of `_zyth/ssr.js`).
- **Spots in the HTML.** Every spot of a view that puts things before a mark (a changing text, a component, a branch of `if`/`match`, a list among other children) is written between `<!--[-->` and `<!--]-->`, two texts side by side are kept apart by `<!--,-->`, and a branch that shows nothing is `<!---->`. A list that is its element's only child needs no comments. Text and attribute values are escaped; an input's `value`, `checked` and the like are written as attributes, a textarea's value as its text, a select's as the `selected` option. Empty text cannot be sent in HTML: hydrating makes those text nodes (an element's only text, an empty spot), the only nodes it makes.
- **`hydrate(Component, element, props, { path })`** (exported by every package, next to `mount`) takes over `element`'s children and returns a function that takes the component out again. A page that is not the view (other props, HTML changed on its way, a component whose first view depends on the browser) is found as hydrating walks it: it is then drawn again with `mount` and a warning on the console (`zyth.web.ui: the page from the server is not this view (...); drawing it again`); text that differs is corrected in place. A page shown at another path than the server drew (`{ path }`; a hash-routed deep link) is drawn with `mount`, without a warning. `renderToString(Component, props, path)` gives the HTML of a first view in any JavaScript with a DOM (the build and `zyth.web.ssr` give theirs). A page that never calls `hydrate` does not download its code (bundlers drop it: 3,002 bytes gzipped for bench/web's table with Vite against 2,992 before; 3,754 with hydration).
- **`zyth.web.ssr`** (in `zyth` and the runtimes with npm support; `zyth build` picks one for a program that mentions it): `ssr.load(dir, engines:)` reads a folder the build wrote (E0198 when it is not one) into `engines` JavaScript engines (default one per core, at most 4) that render pages side by side; `site.render(path, props:)` gives the app's HTML, `site.page(path, props:)` the whole page, and `site.respond(req)` the answer to a request: a file of `_zyth/` (not the server's own `ssr.js` and `site.json`, nothing outside the folder; 404 otherwise) or the page for the request's path, rendered then (pages the build did not write too), a 500 with the reason when rendering fails. `props:` (a map or record, sent as JSON) replaces the build's props. `site.dir`, `site.entry`, `site.router`, `site.routes`. `zyth check` knows the members and the site's methods (stdlib/web_ssr.zyth); `ssr.load` reads files (effect `files`, `fs:read` under `[permissions]`).
- Checked (crates/zyth-cli/tests/web_ssr.rs, programs in tests/web/ssr): the pages of four sites against golden files; in headless Chromium every page keeps every node it arrived with (same node, same parent; none removed or added but the empty texts) and then equals the component drawn fresh by `mount`, also after each of its buttons is clicked in both; a site clicked, typed into and navigated (one page load), a page changed on its way drawn again with the warning, a mixed page answered by its WebAssembly half, a hash-routed deep link; a Zyth server giving the same HTML as the files, pages not written, other props, the page's code, and its pages hydrating. Speed in bench/web/ssr (the 1,000-row page renders in about 80-95 ms in QuickJS, 6 ms in Node; hydrating takes as long as mounting).

**Source maps.** `--target npm-jsx` (React and `zyth.web.ui`) and `--target npm` write `index.js.map` (and `wasm.js.map` for a package with a WebAssembly half) next to the JavaScript, which ends with `//# sourceMappingURL=index.js.map`. Each map is Source Map v3 with the Zyth file in `sourcesContent` and its path relative to the map in `sources`. Every statement, function, view child and element prop is mapped to its Zyth line and column, so browser devtools show the `.zyth` file, a breakpoint set on one of its lines stops there, and Node's stack traces (`node --enable-source-maps`) name Zyth lines:

```text
Error: index 5 is out of bounds for a list of length 3
    at pick (stack.zyth:6:5)
    at middle (stack.zyth:11:5)
```

An error from the WebAssembly half is a `ZythError` whose `stack` starts with the Zyth calls that led to it, innermost first (`at pick (file:///app/lib.zyth:4:15)`), and whose `zythTrace` lists them as `{ fn, file, line, column }`. `--no-source-map` writes no maps.

`--debug` also lets devtools stop on the lines of the WebAssembly half. That half is Zyth's interpreter running the program, so its machine code belongs to the interpreter, not to the program, and DWARF or a wasm source map would point at the interpreter's Rust. Instead the package gets a line table: one small JavaScript function per Zyth line, mapped to that line and named after the Zyth function (`total$L7`). The runtime calls the function before each statement of that line runs (`env.zyth_line`, turned on by `zyth_debug_lines`), so a breakpoint on the `.zyth` line stops in it, with the interpreter's frames under it in the call stack. The function's one parameter, `zyth`, is the stopped Zyth frame: in the Scope pane (or the console while paused) `zyth.locals` holds the statement's variables, nearest scope first (parameters, `let`s, a closure's captured names), `zyth.globals` the module's top-level ones and `zyth.types` each local's Zyth type. They are read from the interpreter when looked at (the export `zyth_debug_frame`, valid only while it is stopped there), as JavaScript values: numbers, text, lists, maps and structs as themselves, `None` as `null`, whole numbers past 2^53 as text, at most 100 items of a list, map or tensor. Functions, types and modules are left out. With "Enable custom formatters" on in the devtools' settings, `zyth` shows its variables without a click (`Zyth { t = [1.5,2], xs = [1.5,2] }`). The interpreter side (`zyth_interp::debug`: the frame of the statement a line hook was called for) is not tied to the browser. Without `--debug` the interpreter checks the same single flag per statement as before. With it, a loop of a million additions in Node took 1.3 times as long (276 ms against 213 ms, median of 7).

Errors (`ZythError`) carry `zythTrace` with or without maps. Tested by `tests/web/dev` (`crates/zyth-cli/tests/web_dev.rs`): Node's stack traces for `zyth.web.ui`, React (`react-dom/server`) and WebAssembly-half errors. Breakpoints were checked in headless Chromium over the DevTools protocol, with the maps read as the devtools read them, on a click handler's line and on a line of a function the WebAssembly half runs.

**`zyth dev`.** `zyth dev app.zyth` serves a `zyth.web.ui` page while you work on it (`http://127.0.0.1:8020/` by default; `--port N`, port 0 picks one; `--host ADDR`; `--mount NAME` picks the component, by default `App` or the first `@export` component; `-o DIR` the build folder). It builds the file as `zyth build --target npm-jsx --debug` does and checks it the same way. It then serves a page that mounts the component and watches the file. On each save it builds again and tells the page (Server-Sent Events):

- A good build reloads the page, and each `state` keeps its value. States are matched by component, name and type (`Counter:count:i64`), in the order they were made. A state whose name, component or type changed starts from its initial value, and so do values JSON cannot carry exactly (tuples, functions, page nodes, NaN). The address (routes) and the scroll position stay too.
- A build with errors leaves the page as it was and shows the errors over it with the Zyth file, line, column and code (`app.zyth:21:13  E0206 ...`) and the checker's excerpt. Fixing the file reloads the page.
- A run-time error in the page (an uncaught exception or a failed promise, in either half) is shown over the page at its Zyth line. The server turns the error's JavaScript places into Zyth ones with the build's maps, and also prints the error and its Zyth frames in the terminal.

The page loads the program's `.zyth` files at `/NAME.zyth` (the URL the maps give, so devtools show them), `style.css` beside the file if there is one, and other files of the program's folder. Any other path is the page, so `router("history")` works on reload. A package with a WebAssembly half gets the shared runtime at `/_zyth/runtime/`. `--once` builds once the way the server does and exits (1 when the build fails). A file written with `zyth.react` is rebuilt into `-o DIR` on each save, for the app's own dev server such as Vite's, with errors printed in the terminal. The page, the overlay and the kept states are for `zyth.web.ui`. Tested in headless Chromium over the DevTools protocol: an edit that reloads with states kept, a check error, its fix, and a run-time error in each half.
**Assets: styles, images, fonts, translations (implemented 2026-12-01, STATUS item 96).** For pages written with `zyth.web.ui`:

```zyth
use zyth.web.ui.{div, h1, p, img, state, style, asset, asset_set, t, set_locale, View}

@export
fn Cart(start: i64 = 0) -> View {
    style(r""" .card { border: 2px solid } h1:hover { color: blue } """)
    var n = state(start)
    return div(class: "card") {
        h1 { t("title") }
        p { t("items", count: n) }      // "{count, plural, =0 {No items} one {# item} other {# items}}"
        img(src: asset("scene.png"), srcset: asset_set("scene.png", "avif"))
    }
}
```

- `style(css)` in a component (text without fill-ins; a raw string is easiest) is scoped to that component: each of its elements gets an attribute `data-zs-<hash>` and each rule's selectors get `[data-zs-<hash>]` on their last part (before a pseudo-element), as Vue does; rules inside `@media`, `@supports`, `@container` and `@layer` are scoped too, `@keyframes` and `@font-face` are not, `:global(...)` is left unscoped. The CSS is put into the page once when the package loads (a `<style>`), and is also written as `style.css`. A child component's elements are not reached by its parent's rules. A style that does not parse is E0695.
- An `assets/` folder beside the program goes into the package as `assets/`, processed as `zyth assets` does (below); `asset("name")` is the URL of the written file (`new URL(..., import.meta.url)`, so bundlers copy it), `asset_set("name", "avif")` a `srcset` of the widths written in that format. A name the folder does not have is E0694, with the nearest name.
- `t(key, name: value)` is the message of `key` from the `locales/<locale>.json` files beside the program (nested objects give `a.b` keys) in ICU MessageFormat (Section 19.16), formatted with the browser's `Intl` (plural rules, numbers, dates); the locale is the first of the browser's languages that has messages (by language too: `fr-CA` takes `fr`), else `en`, else the first. `locale()` is it, followed like a state, and `set_locale("fr")` changes it: every text that used `t` changes. A missing message gives its key.
- `zyth assets DIR -o OUT [--widths 480,960] [--formats webp,avif|none] [--quality 80] [--text-from app.zyth] [--no-hash] [--no-minify]` processes a folder for any site: PNG and JPEG images are made smaller to each width below theirs (Lanczos-3 on premultiplied alpha) and written as AVIF (lossy, ravif and rav1e, quality 80) and, for PNG images, lossless WebP (image-webp; there is no pure-Rust lossy WebP encoder) and PNG, each only when smaller than the image's own type at that width; TrueType and OpenType fonts are cut to the characters of the folder's HTML, JSON and text files and of the programs' strings (`--text-from`) and written as WOFF2 (Brotli); CSS and JavaScript are made smaller; file names get the first 8 hex digits of their SHA-256 (`site.4409260a.css`), and references follow them (CSS `url()` and `@import`, a font's `format("truetype")` becoming `"woff2"`, HTML `src`/`href`/`poster`, JavaScript `import` and `new URL`). An `<img>` of an image written at several widths or formats gets a `srcset` of its widths (`sizes="100vw"` unless it has `sizes`), `width`/`height` when it has neither, and `<source>`s for AVIF and WebP in its `<picture>` (a new one around it if it is in none); an `<img>` with its own `srcset` is left alone. HTML is made smaller too: comments dropped (but `<!--[if`, hydration markers and `<!--zyth...-->`), white space outside `<pre>`, `<textarea>`, `<script>` and `<style>` collapsed to one space or line break, inline styles and scripts minified. Pages keep their names. `assets.json` lists what each file became (with image sizes and every width and format).
- Fonts are cut the way `pyftsubset --retain-gids` does: glyph numbers stay, the outlines of glyphs no kept character reaches are emptied, composite glyph parts and every glyph a GSUB substitution of the default features (`liga`, `calt`, `ccmp`, `locl`, the Arabic and Indic forms, ...) can make from kept glyphs are kept, the character map is written again, GPOS pair kerning of dropped glyphs is cleared, `kern` goes when GPOS is there, `post` loses glyph names, `name` keeps the Windows names and notices. CFF (`.otf` with PostScript outlines) fonts keep their outlines. Characters a font lacks are listed (the browser draws them with another font). Measured on Lato Regular (661,592 bytes) for a page's 42 characters: 29,172 bytes of WOFF2, 97 of 3,026 glyphs; `pyftsubset` makes 10,048 bytes with `--retain-gids` (it also rewrites GPOS and GSUB, which this does not).
- `zyth build --minify` makes the JavaScript of `--target npm-jsx` and `--target web` (and the CSS of `style`) smaller: comments and spaces go, strings, template literals, regular expressions and the comments bundlers read (`/*! */`, `@license`, `@vite-ignore`, `webpackIgnore`, `__PURE__`) stay, and a line break stays wherever leaving it out could join two statements. Names are not shortened. `zyth build --target web --hash` renames `zyth.wasm`, `zyth-gpu.js` and `zyth-app.js` by their content (and points the page and loader at them); an `assets/` folder beside a web program is processed into the output too.
- Checked (crates/zyth-cli/tests/web_ship.rs): in Chromium 151 the scoped rules reach the component's elements and not a child's, the image loads under its hashed name, `t` follows plural rules in English, French and Arabic as the locale changes; every image file `zyth assets` wrote (AVIF, PNG) decodes at its width; a page drawn with the cut WOFF2 is pixel for pixel the page drawn with the whole TTF (ligatures `ffi`, `fi`, `ffl` included); fontTools reads the WOFF2 and draws all 41 kept characters as the original font does; the 320-pixel image is within 0.054 on average (0.11% of samples off by more than 1) of Pillow's Lanczos resize; the tests/webui components built with `--minify` behave step by step as without it in jsdom, at 13,647 bytes against 21,539 (esbuild's `--minify-whitespace`: 13,332). Not done: lossy WebP, JPEG written again at other widths, HTML minifying, shortening names in JavaScript, cutting CFF outlines, rewriting `srcset` lists in HTML, GPOS/GSUB tables rewritten smaller.

### 14.6 Type Definitions for Python & npm Packages (`zyth-types`)

Calls into Python and npm are dynamically typed by default (`pyobject`, `jsvalue`), so they lose Zyth's shape checking. Type definition files fix that for the most-used libraries — the same approach TypeScript took with DefinitelyTyped, extended with tensor shapes.

#### Definition Files (`.zyi`)

```zyth
// zyth-types/python/numpy/2.1.zyi
declare module python.numpy {
    type ndarray<T, S> = tensor<T, S> on cpu       // NumPy arrays map to CPU tensors

    fn matmul<T: Numeric, M, K, N>(a: ndarray<T, [M, K]>, b: ndarray<T, [K, N]>) -> ndarray<T, [M, N]>
    fn zeros<T = f64>(shape: Shape) -> ndarray<T, shape>
    fn concatenate<T, A, B, R>(arrays: (ndarray<T, [A, R]>, ndarray<T, [B, R]>), axis: 0) -> ndarray<T, [A + B, R]>
}
```

```zyth
// zyth-types/npm/zod/3.23.zyi
declare module npm.zod {
    fn string() -> ZodString
    fn object<S: Schema>(shape: S) -> ZodObject<S>
}
```

`declare` is only valid in `.zyi` files. Definitions describe existing code; they contain no implementation.

#### Where Types Come From (in Order)

1. Definitions shipped inside the package itself.
2. The `zyth-types` community registry (https://types.zyth.io; sources in `registry/types` of the Zyth repository), matched to the installed package version: the same major.minor, else the newest earlier one with the same major version.
3. Auto-converted existing types: Python `.pyi` stubs and type hints, TypeScript `.d.ts` files. These provide argument and return types but no tensor shapes. For npm packages this happens by itself (2026-12-01): a `use npm.X` that no `.zyi` file declares is typed from the package's TypeScript declarations in the nearest `node_modules` above the program, read as `zyth types gen` reads them, each time the program is checked (`ZYTH_DTS=off` turns it off).
4. Otherwise dynamic (`pyobject` / `jsvalue`), with a compiler warning.

`zyth add py:<package>` and `zyth add npm:<package>` fetch the registry's definitions into the project's `zyth-types/` (checked against the SHA-256 in the registry's index and parsed before they are kept; a file the project wrote itself is never replaced), and `zyth types fetch` does the same for packages already installed. `ZYTH_TYPES_URL` points elsewhere; `off` stops fetching. `zyth types status` shows the type coverage of every dependency. `zyth types gen py:<package>` and `zyth types gen npm:<package>` write `zyth-types/python.<package>.zyi` / `zyth-types/npm.<package>.zyi` from the package's stubs, annotations or TypeScript declarations (step 3), to use as they are or as a start for hand-written shapes. TypeScript's `number` becomes `float`; classes are an opaque type plus a constructor (`Cls(args, new: true)`).

Named arguments to an npm function become one options object in the next parameter's place, as when the program runs (`marked.parse(src, gfm: true)` passes `{ gfm: true }`); a named argument where the declaration has a plain value (`count(text, unit: "chars")` with `unit: str`) is an error that says to pass it by position.

#### Keeping Definitions Honest

Hand-written definitions can be wrong. Zyth checks them:

- **Debug builds** validate values at the interop boundary against the declared types and shapes. A mismatch is reported as a definition bug (with the file and line of the `.zyi`), not as an error in the user's code.
- **Release builds** skip the boundary checks for speed.
- Registry definitions are versioned per package version and tested in CI against the real package.

#### Seeding the Registry

The project maintains first-party definitions for the libraries that matter most to Zyth's users, and the community covers the long tail:

| Ecosystem | First-party definitions (initial set) |
|---|---|
| Python | numpy, pandas, scikit-learn, torch (tensor-facing API), transformers (model I/O), matplotlib |
| npm | three, d3, zod, marked, date-fns |

Starter definitions are generated from existing `.pyi` / `.d.ts` files, so contributors mostly add shapes instead of writing definitions from scratch.

---

## 15. Package Security & Permissions

Zyth pulls code from npm, PyPI, and Git repositories of Zyth packages, so it inherits their supply-chain risks (OpenSSF reported 1.8 million malicious packages flagged in 2026 alone). Every dependency runs with explicit permissions.

### 15.1 Declaring Permissions

```toml
# zyth.toml
[permissions]                       # what YOUR program may do
allow = ["net:api.example.com", "fs:read:./data", "gpu"]

[dependencies]
marked   = { npm = "12.0.2", allow = [] }                     # pure compute
requests = { py = "2.32.3", allow = ["net"] }
tokenizer_utils = { zyth = "0.4.1", git = "https://github.com/someone/tokenizer_utils", allow = ["fs"] }
```

A Zyth package's `allow` is checked when the program is checked (Section 15.3), so it names capabilities, not paths: `fs` (or any `fs:read:`/`fs:write:` entry) for files, `net`, `gpu`, `subprocess`, `ffi`, `ai` (also given by `net`). Paths and hosts are still limited by the program's `[permissions]` while it runs.

### 15.2 Capabilities

| Capability | Grants |
|---|---|
| `net`, `net:<host>` | Network access (all hosts or one) |
| `net.raw` | Raw sockets, ICMP sockets and packet capture (§19.2); never granted by `net` |
| `fs:read:<path>`, `fs:write:<path>` | File access, scoped to a path |
| `env` | Environment variables |
| `gpu` | GPU device access |
| `subprocess` | Starting processes |
| `ffi` | Calling C code — this is full trust, and `zyth lint` flags it |

`zyth.email` and `zyth.ssh` need `net:<host>` for the server; `zyth.ssh` also reads its key and known_hosts (`fs:read`) and, with `accept_new: true`, writes known_hosts (`fs:write`); an email attachment given by `path:` is a file read. `zyth.crypto` needs no permission.

Missing permissions fail with a clear error at the call site: `permission denied: package `quiet` attempted reading `data/a.txt` without the `fs:read:./data` permission; add "fs:read:./data" to `allow` of `quiet` under [dependencies] in zyth.toml`.

For npm packages (enforced now): a dependency's `allow` also covers the packages it depends on (from their `package.json`; a package reached from two dependencies may do what either allows), and a package may always read installed packages' files. A dependency without `allow` is limited only by the program's `[permissions]`. Each file, socket and process call checks every limited package whose code is on the JavaScript stack, so a package cannot use another package's functions to do what it may not; callbacks a package schedules (timers, `process.nextTick`, `queueMicrotask`, promise reactions) keep its limits. This guards against careless or malicious updates; it is not a sandbox for hostile code, which could still reach the engine's internal functions.

### 15.3 How Each Kind of Package Is Enforced

| Package kind | Enforcement | Strength |
|---|---|---|
| Zyth packages | The checker infers the effects of all of a package's code (its functions, and its top-level code, which runs when it is imported), counting calls into other packages, a module function taken as a value (`let f = fs.read`) and a module passed as an argument; one its dependency's `allow` does not grant is error E0235 in `zyth check`, `run`, `build` and `test`. Not traced: calls through values whose type the checker does not know | Strong for direct calls |
| npm (embedded JS engine) | The engine has no built-in I/O; Zyth only injects the APIs a package is allowed to use | Strong |
| npm (web target) | Browser sandbox, plus the same injected-API rule | Strong |
| Python | Restricted packages run in a separate, OS-sandboxed process (Landlock/seccomp on Linux, sandbox profiles on macOS). In-process mode is faster but means full trust and is flagged as such | Medium — process isolation costs speed |

**Python modes.** In a project with `[permissions]` that does not grant `ffi`, `use python.X` starts a worker process (the project's `.venv/bin/python` or `.venv\Scripts\python.exe`, else `python3` or `python.exe`) and locks it in before any package is imported. It may read Python's own files and what the package's `allow` list under `[dependencies]` gives (`numpy = { py = "2.1.0", allow = ["fs:read:./data"] }`), write only a private temporary directory and its `fs:write` paths, and nothing else: on Linux Landlock (files, TCP ports, abstract sockets, signals) and seccomp (no ptrace, namespaces, kernel modules, BPF; no new programs without `subprocess`; no internet sockets without `net`), on macOS a sandbox-exec profile with the same rules, on Windows an AppContainer (the files Zyth names in access lists only; the network only with `net`, never this machine's loopback address) and a job object (no new programs without `subprocess`), one container per allow list. On Windows, Python's own folder must be one this user may grant access to (a Python installed by uv or for this user); a Python under `C:\` or `Program Files` needs a one-time grant from an administrator prompt, and the error gives the `icacls` command. Each `allow` entry must also be allowed to the program. The OS cannot limit `net:<host>` to that host: it allows TCP to ports 80 and 443 (or the port given). The environment is cleared unless the package has `env`. Python objects stay in the worker (`pyobject` handles; `obj.method(...)` is one round trip), and tensors travel as raw bytes. Without `[permissions]`, or with `ffi`, Python runs in-process (builds with `--features python`) or in a worker without the sandbox. `ZYTH_PYTHON=sandbox|process|inprocess` overrides the choice. Measured cost (`bench/python`, October 2026): the sandbox adds nothing measurable to a separate process; the process adds 12 µs per call on an Apple M4 and 65 µs on Linux under WSL2, about 2-4x the time of calls passing 64x64 to 256x256 tensors, and 0-2x for 1024x1024 tensors; calls that leave arrays in Python and compute on them cost the same in both modes. So the sandbox is the default only where the project restricts permissions.
| C FFI | Cannot be sandboxed; requires `ffi` | Full trust |

### 15.4 Supply-Chain Defaults

- Lockfile (`zyth.lock`) pins every package by version and content hash. For Zyth packages it holds the commit and a SHA-256 of the files; every `zyth run`, `check`, `build` and `test` compares the installed copies with it (a changed file is an error; `zyth install` restores it), a moved Git tag is reported and the locked commit used, and downloaded files that differ from the hash are refused.
- npm install scripts (`postinstall`) never run.
- `zyth audit` checks dependencies against public vulnerability advisories.
- New dependencies require `zyth add`, which shows the permissions requested before installing.
- **Minimum release age.** Most malicious versions are found and removed within hours of publishing, so Zyth does not pick a version younger than `[packages] min_age` (default `"1d"`; `"0"` turns it off; `ZYTH_MIN_AGE` overrides it; `--allow-new` on `zyth add` and `zyth update`), as pnpm 11 does by default. npm versions by the registry's publish time (for every package resolved, not only the one named), PyPI versions through `uv --exclude-newer` or pip 26's `--uploaded-prior-to` (older pip: a note, no limit), Zyth packages by the latest of three times: the tag's date (which its author writes), when this computer first saw the tag, and when the checksum log (Section 15.5) first saw the version, so a release that claims an old date is still counted from when it appeared, even on a computer reading the repository for the first time. The message names which of the three it counted from. A version asked for by number that is too young is refused with the reason. Without the log (unreachable, or `ZYTH_SUMDB=off`) a first install has only the tag's date; minimal version selection (Section 15.5) already never moves to a version nobody asked for. The log records a version when someone first asks for it, so a version nobody has asked the log about waits out the minimum age from that first request.
- **Names that do not exist.** AI models name packages that do not exist (open models in about 22% of samples, commercial ones in about 5%, in a 2025 study of 576,000 samples), and attackers register those names ("slopsquatting"). `zyth add npm:`/`py:` first asks the registry: a package that does not exist is an error that lists the existing names closest to it (npm's search; PyPI's 15,000 most downloaded projects), and one first published under 30 days ago, downloaded under 100 times last week, with a single release, or replaced by npm's security placeholder needs confirmation (`--yes`). `zyth vet <npm:|py:|git:...>` and the MCP tool `check_package` give the same verdict to agents before they write the import; `zyth make` reports a made-up or risky npm import to the model as a problem to fix. Offline, the check is skipped with a note.
- **What changed on update.** `zyth update` shows, for each package that moves, what the new version can do that the old one could not: for Zyth packages the effects the checker infers (exact for direct calls), with the function and line; for npm and Python packages a scan of their files for the modules and calls that reach the network, files, processes, environment variables, native code and code built from text (it reads names, so it can miss code and flag harmless code; it is meant for the difference). New permissions for a Zyth package are asked for and then written to its `allow` (`--yes` gives them); a declined npm or Python update puts the old version back.

### 15.5 Zyth Packages

A Zyth package is a Git repository with a `zyth.toml` whose `[project] name` is the package's name; its versions are its tags (`v0.4.1` or `0.4.1`). The registry (registry.zyth.io) maps names to repositories, so `zyth add geom` works without a URL; the code stays in Git.

```bash
$ zyth add git:github.com/someone/geom          # the newest version old enough, or @0.4.1
$ zyth install                                  # a fresh checkout: exactly what zyth.lock pins
$ zyth update [geom] [--major] [--yes]          # newer versions, with what they can now do
```

- **Versions are chosen as Go does (minimal version selection).** The version in `[dependencies]` is a minimum; a package's own `zyth.toml` lists its dependencies the same way. Of all the versions the project and its packages ask for, Zyth takes the highest for each package and never one nobody asked for, so a new release changes nothing until someone asks for it and the lock only adds the commit and hash. Two packages with the same name from different repositories, or two major versions (1.0 and later) of one package, are an error: a new major version is a new package with a new name (`geom2`).
- **Where they live.** Downloads go to a cache shared by projects (`~/.cache/zyth/git/`, `ZYTH_CACHE_DIR`) and are copied into `.zyth/pkg/<name>/` of the project. `use geom` loads the package's `lib.zyth` (or `src/lib.zyth`), `use geom.shapes` its `shapes.zyth`. Package names are unique in a project, so a package's files import each other by the package's name (`use geom.util`), and a project can import its own files by its `[project]` name (how a package is written and tested in its own repository). A package that imports a project file, or a project folder with a package's name, is error E0109. `zyth build` bundles the packages a program imports.
- **Path dependencies (2026-12-21, STATUS item 178).** A package on the same machine needs no install and no link: `scene3d = { path = "../../packages/scene3d" }` under `[dependencies]` (an entry with `path` and none of `zyth`, `git`, `npm`, `py`) makes `use scene3d` load that folder's `lib.zyth` (or `src/lib.zyth`) as if it were `.zyth/pkg/scene3d/`, for `zyth check`, `run`, `test`, `build` and `build --target web`. The path is relative to the zyth.toml that names it; a path package's own path dependencies are found from its zyth.toml (relative to it), the project's entry winning for a name given twice. Its files are a package's: they import each other by the package's name, a package file that imports the project's own files is E0109, and `zyth build` and the web build store them where an installed copy's would be (`.zyth/pkg/<name>/...`), so the built program and the page need nothing on the machine. A `.zyth/pkg/<name>` that exists (an installed copy, or a link made by hand) is used instead of the path. A path dependency is not in zyth.lock (it is not downloaded or hashed) and its `allow` list is not applied: its code is trusted as the project's own is. Checked by crates/zyth-cli/tests/path_deps.rs (a project using a package that uses another by its own relative path: checked, run, built and run from another folder, built for the web with the packages' files in the page; E0109; a link winning; scene3d by a path checked and built for the web).
- **Versions follow the API (as Elm's package tools enforce).** `zyth api` lists the public items of the project's modules with their types. `zyth bump` compares them with the newest version tag and sets `version` in zyth.toml to the smallest version the changes allow: a major version when an item, parameter, field or variant was removed or changed, a required parameter or a field without a default was added, or a variant was added (a `match` that lists every variant breaks); a minor version for additions; a patch otherwise. Before 1.0 the minor number counts as the major one. `zyth publish` refuses a version that is not new or is smaller than the changes need, uncommitted changes and code that does not check, then tags the commit `v<version>`; it does not push.
- **Updates that fix your code.** A package that renames an item keeps the old name for a release, marked `@deprecated("...", replace: "new_name")`; that is an addition, not a breaking change. When `zyth update` moves a project to that release it runs `zyth migrate`, which rewrites the project's uses of the old name. A following major release can then drop it.
- **Docs at the installed version.** `zyth doc --deps [package]` and the MCP tool `package_docs` print a compact reference for the packages a project has installed, at their versions: Zyth packages from their code and `///` comments, npm packages from their TypeScript declarations (or `zyth-types/npm.<name>.zyi`), Python packages from their `.zyi` definitions. A model's memory of a library is often of another version; this is the one the project runs.
- **Single-file scripts.** A script can list what it needs in a header, as PEP 723 does for Python; `zyth run`, `check`, `build` and `test` then make its project in the cache (packages, npm packages, a Python environment), keep its lock next to it (`tool.zyth.lock`), and use that project (`ZYTH_PROJECT`):

```zyth
// /// zyth
// [dependencies]
// geom = { zyth = "0.4.1", git = "https://github.com/someone/geom", allow = [] }
// marked = { npm = "18.0.14" }
// [permissions]
// allow = ["net"]
// ///
use geom
```

- **The registry.** `zyth register` (after `zyth publish` and pushing the tag) puts the project's name in the registry for its repository: the registry reads the newest version tag itself and takes the name only if that version's `zyth.toml` says it, and a name belongs to the publisher who first registered it (`zyth login --registry URL --token T`; tokens come from the registry's operator for now). `zyth add <name>[@version]` asks the registry for the repository, `zyth search <words>` searches names and descriptions. `ZYTH_REGISTRY` names another registry; `zyth registry-server` runs one.
- **The checksum log.** sum.zyth.io keeps a public, append-only log of every version's content hash, as Go's checksum database does, so a version's files cannot change unseen, even for a project installing it for the first time. The log computes each hash itself from the package's Git origin (never from a client, a proxy or the registry, which it does not share code paths or data with: the independence Go's database lacked in 2026), records `<repository> <version> <tag> <commit> <hash> <first seen>`, and signs the tree head with Ed25519 (the key is built into Zyth). Its tree is RFC 6962's Merkle tree: every lookup comes with an inclusion proof, and the client asks for a consistency proof from the last tree head it saw, so a log that rewrites its past is caught. `zyth add`, `install` and `update` check each version not yet in `zyth.lock` against it and refuse one whose commit or files differ (a moved tag), and the time the log first saw a version counts toward the minimum release age (Section 15.4); when the log cannot be reached they say so and rely on the lock. `ZYTH_SUMDB` names another log (`off`: no checks), `ZYTH_SUMDB_KEY` its key; `zyth sum-server` runs one. **Auditors and witnesses.** Anyone can check the log without trusting it: `zyth sum-audit --log URL --dir DIR` reads every record (`/records`), rebuilds the tree and compares it with each signed head (a log that changed its past, or signs a tree it does not show, is caught), refuses two hashes for one version, and works out each new version's hash from its Git origin itself (a log that lied about a hash is reported as a finding). Each head it has checked it cosigns with its own Ed25519 key and serves at `/cosigned` (findings at `/findings`), as a witness. A client given witnesses (`ZYTH_SUMDB_WITNESSES=URL=KEY,...`) requires the log's tree to extend, or be extended by, each witness's latest cosigned head, so the log cannot show one history to it and another to its auditors.

---

### 15.6 Run Limits from the Command Line

`[permissions]` limits a project; a script without it runs with full trust. To lock down a program from outside it (a trial copy of code an AI wrote, say), `zyth run` and `zyth test` take limits on the command line:

```bash
zyth run --deny net --deny spend --write-only /tmp/trial trial.zyth
zyth test --deny net --deny process --write-only /tmp/trial tests/
```

| Flag | Refuses |
|---|---|
| `--deny net` | every network connection (HTTP, WebSockets, databases over the network, MCP and agents, listening, raw sockets) |
| `--deny net.raw` | raw sockets, ICMP sockets and packet capture only |
| `--deny spend` | what costs money: cloud AI deciders and agents (except ones on this machine, `localhost`), and requests to the well-known paid AI services (`api.openai.com`, `api.anthropic.com`, `openrouter.ai`, `api.apimart.ai`, Google's, Mistral's, Groq's, DeepSeek's, Together's, Fireworks', xAI's, Cohere's, Perplexity's, Azure OpenAI, Bedrock, Replicate, Hugging Face inference) |
| `--deny ai` | every decision (`decide`, `ai "..."`) and agent step |
| `--deny files` / `read` / `write` | all file access / reading / writing (creating, removing and renaming count as writing) |
| `--deny process` | starting other programs |
| `--deny env`, `gpu`, `ffi` | what `[permissions]` would ask `env`, `gpu`, `ffi` for |
| `--write-only DIR` | writing anywhere but under DIR (repeatable) |
| `--read-only DIR` | reading anywhere but under DIR (the program's own `.zyth` files and Zyth's model cache stay readable) |
| `--net-only HOST` | connecting anywhere but HOST and its subdomains (repeatable; `listen` or `listen:PORT` allows serving) |

They are enforced by the same checks as `[permissions]` (both must allow a call), at the same places, with E0701: `permission denied: writing `../x.txt`: only /tmp/trial may be written (`--write-only` on the command line)`. Folders are compared after resolving symbolic links of the part that exists, so a link inside the folder that points outside it does not count as inside. The limits are passed to `zyth` programs the program starts (through `ZYTH_LIMITS`), so a child `zyth run` is held too; other programs it starts are not, so a locked-down run should also `--deny process` (and `--deny ffi`: C code and in-process Python run with full trust). `--deny spend` names hosts, so a paid service not in the list is held only by `--deny net` or `--net-only`. A request answered by a test's `net.fake` (Section 17.3.3) reaches no network and is not refused.

### 15.7 Permissions for page code

A page's npm packages (`use npm.x` in a page built with `zyth build --target page`, §14.5) run with what the project gives them, when its zyth.toml has a `[page.permissions]` table (implemented 2026-12-22, STATUS item 189):

```toml
[page.permissions]
"chart-lib" = []                                   # the page only (the default for a listed package)
"analytics" = ["net:https://stats.example.com"]
"editor" = ["storage", "clipboard"]
```

- **Capabilities:** `cookies` (`document.cookie`), `storage` (`localStorage`, `sessionStorage`, `indexedDB`, `caches`), `net` (any origin), `net:self` (the page's own origin), `net:https://host` (that origin; for `fetch`, `XMLHttpRequest`, `WebSocket`, `EventSource`, `navigator.sendBeacon`), `camera` and `microphone` (`getUserMedia`, `getDisplayMedia`), `clipboard`, `location` (geolocation), `eval` (`Function` from text). The page itself (the DOM: `document`, elements, events, timers) is always there. A package not in the table gets none of them. A capability that is not one is E0706 when the page is built.
- **What happens:** each of the package's files runs with `window`, `self`, `globalThis`, `global`, `document`, `navigator`, `localStorage`, `sessionStorage`, `indexedDB`, `caches`, `fetch`, `XMLHttpRequest`, `WebSocket`, `EventSource` and `Function` replaced by guarded ones (also through `window.x`, `globalThis.x`, `document.defaultView`). A use outside what it was given throws `ZythPermissionError` with the fix: `npm package "tracker" may not read cookies (document.cookie): give it "cookies" in zyth.toml ([page.permissions] "tracker" = ["cookies"])`, before anything is read or sent. The program's own Zyth code is not guarded.
- **What the build lists:** for each package, what its code uses (found by reading it), what its package.json asks for (`"zyth": {"permissions": [...]}`; a package's own request is shown, never granted by itself), and what zyth.toml gives; W0706 names what it uses or asks for and is not given. `permissions.json` beside `app.js` has the same.
- **A guard, not a wall.** This stops a package's ordinary use of the browser's APIs; code written to escape can (an indirect `eval`, an `<iframe>`'s `contentWindow`, a `<script>` element it adds). Untrusted code belongs in a sandboxed iframe or a Worker. Only `--target page` bundles packages; `--target npm-jsx` packages are bundled by the app's bundler, where this does not apply.

Tested by `page_packages_get_only_what_they_are_given` (crates/zyth-cli/tests/web_framework.rs, tests/web/perms with two invented packages): the build's list, W0706, permissions.json, E0706; in headless Chromium the denied calls (cookies read and set, localStorage directly and through `window`, `globalThis`, `document.defaultView`, another origin, the clipboard, `new Function`) throw with their fix and the request to the other origin is never made, while the page, `document.title`, `navigator.userAgent`, another package's DOM use and a same-origin fetch work.

## 16. Built for AI Coding Assistants

Most code is now written with AI help. Zyth is designed so AI assistants write correct Zyth, and the compiler catches their mistakes — especially tensor shape bugs — before code runs.

### 16.1 Machine-Readable Diagnostics

```bash
$ zyth check --json train.zyth
```

```json
{
  "code": "E0401",
  "message": "matmul dimension mismatch",
  "file": "train.zyth", "line": 14, "col": 22,
  "shapes": { "left": [64, 512], "right": [256, 10] },
  "provenance": [
    { "dim": 512, "from": "Linear(784 -> 512)", "file": "model.zyth", "line": 4 }
  ],
  "fixes": [
    { "file": "model.zyth", "line": 6,
      "replace": "Linear(256 -> 10)", "with": "Linear(512 -> 10)" }
  ]
}
```

Every error that has an unambiguous fix includes it as an edit an agent can apply directly.

### 16.2 `zyth mcp` — Compiler as an MCP Server

`zyth mcp` runs a Model Context Protocol server so AI agents can call the toolchain directly:

| Tool | Purpose |
|---|---|
| `check` | Type and shape check a file or project |
| `infer_shapes` | Return the inferred shape of every tensor expression in a range |
| `run_tests` | Run tests and return structured results |
| `explain` | Explain an error code with examples |
| `search_docs` | Search the standard library documentation |
| `type_at` | The type of the expression at a line and column, where its name is defined, and a function's header and effects |
| `find_uses` | The definition of a name and every place that uses it |
| `edit_impact` | Before an edit is made: the problems it adds and removes, and the callers of each function whose header or effects it changes |
| `fix` | Apply every machine-applicable fix, re-checking until none is left; returns the new source and what is left |
| `edit_function` | Replace, add, remove or rename one function (Section 16.2.1); the result is checked and written only when it brings no new error |

The same questions are on the command line as JSON (`zyth query type FILE:LINE:COL`, `zyth query uses FILE:LINE:COL`, `zyth query impact FILE --edit L:C-L:C TEXT` or `--new OTHER.zyth`, `zyth fix FILE`), and in the editor (`zyth lsp`: hover shows the type at any point, references, go to definition, quick fixes). Where the checker's own edits stop, `zyth fix --ai --decider SPEC [--run]` asks an AI to repair what is left (given the program, the reference and the problems; its answer is checked again, for up to three rounds), so an agent's loop gets a program that checks (and with `--run` runs) without writing the prompt itself. Every answer reports how long the check took (`ms`); a 70-line program checks in about 5 ms and a 560-line one in about 11 ms (measured with `zyth query`; the parse of the standard library is part of each check).

#### 16.2.1 Editing by Function (`zyth edit`)

An AI that changes one function should not have to send a diff of the whole file. `zyth edit` (and the MCP tool `edit_function`) takes one function:

```bash
zyth edit mind/recall.zyth --replace fn rank < new_rank.zyth   # or --text '...', --from FILE
zyth edit mind/recall.zyth --add fn score --after rank --text 'fn score(m: Memory) -> f64 = m.trust * 2.0'
zyth edit mind/recall.zyth --add fn Memory.age --text 'fn age(self) -> f64 = now() - self.created'
zyth edit mind/recall.zyth --remove fn old_rank
zyth edit mind/recall.zyth --rename fn rank rank_memories
```

- The new text must be exactly one function with the name given (methods are `Type.method`; their text is indented like the old). The old function's doc comment, annotations and `pub` stay unless the new text brings its own (`pub` stays even then, unless `--exact`).
- `--add` puts it after or before another function, at the end of the file, or (for `Type.method`) at the end of that type's `impl` block.
- `--rename` changes the declaration and every use the checker links to it, in the file and in the project's other files (`module.name(...)`, `use module.{name}`).
- The edited file and every project file that imports it and names the function are checked before and after. An edit that brings a new error is not written (exit code 1), and the errors are printed with their files and lines; `--force` writes it anyway, `--dry-run` checks and prints the new text without writing, `--json` answers `{ ok, written, message, files, new_problems, checked, ms }`.
- Measured on a copy of a 52-file project (1 December 2026): replacing a function used in two other files, checked in 1.0 s; renaming it with its uses in two other files, 1.4 s; adding a function (only its file is checked), 49 ms.

**Fixes.** Errors whose correction is clear carry an edit (`fixes` in the JSON): `let` that must be `var`, `?` in a function that cannot return an error (`.unwrap()`), casting a maybe-absent value (`.unwrap()`), comparing a maybe-absent value with a plain one (`Some(...)`), a result that is thrown away (`sort` for `sorted`), `//` used as division, a missing or wrong `uses` clause, misspelled names and methods, and tensor shape mismatches. On the programs AI models wrote while being tested (§16.5), 50% of the errors left have such an edit.

**Other spellings.** The parser also accepts these forms from other languages, and `zyth fmt` writes them the Zyth way: Rust macros `println!("{} {:?}", a, b)`, `format!`, `panic!`, `assert!`, `assert_eq!` (the `{}` holes take the arguments in order); `x!` (unwrap); `[]T`, `vec<T>`; `f(mut x)` and `mut T` parameters (a `mut borrow`); `var m = {}: map<str, i64>`; number suffixes (`10.0_f64`, `1u8`); a lone `{` in text (`"{"`); `{` on the line after `for`/`if`/`fn`; a line starting with `.method()`, `and`, `or`, `&&` or `||` continues the one above; `-> T, uses ...`.

**Habits accepted with one meaning (2026-10-28).** From the mistakes left in the 1,380 programs AI models wrote in the eval rounds (§16.5), these now run with the meaning the writer had, and `zyth fmt` writes the Zyth form: a `let` the code changes later (a `var`); `a, b = b, a` and `(a, b) = (b, a)`; `n // 2` (`n.floor_div(2)`); `xs.pop() ?? "" != "("` (Swift's `??` order); comparing an optional with a plain value; an optional or Result used as a plain value (unwrapped, §5.5); `x?` in a function with a plain result; `let INF = ...`; `i64::MAX`, `f64::INFINITY`, `u8::MAX`; `|&a, &b|` closure parameters; `x ^ 2` on floats (a power); character ranges (`'a'..='z'`, `c in '0'..='9'`); `[][]` (an empty list); `xs |> map(f)` (`xs.map(f)`); `find_map`, `filter_map`, `to_digit`, `is_ascii`, `x.str()`, `.unwrap()` on a value that is always there, `cmp(...).reverse()`, `x[i].cmp(x[j])` on single tensor elements; a list of strings returned where text is declared (joined); sizes computed in a tensor type (`tensor<i64, [n + 1, cap as usize + 1]>.zeros()`, also `::zeros()`); mixed tensor dtypes (§6.5); NumPy index lists (`probs[rows, targets]`) and new axes (`a[:, None]`); `x //= k`, `x >>= 1`, `x |= m` and the other bitwise assignments; `[]i64`, `[][]str`, `[]str::new()`, `map<str, i64>{}`, `set<T>()` (empty collections); `null`, `nil`, `undefined` (`None`); `m[k] == None` (whether `m` has no `k` or holds `None` there, as `(m.get(k) ?? None) == None`; also for lists, `xs[i] == None`); `for i, x in xs.enumerate()`; `assert x == y, "why"` as a statement (also `requires c` inside a body); `f64(i)`, `i64("42")` (conversions); `let r = xs.reverse()` and `a + b.sort()` (a used result means the reversed or sorted copy; as a statement they change the list); `reduce(init, f)`, `names.find("x")` (a position), `retain`, `split_at`, `transpose` of a list of lists, `argsort`; `-f32.inf`, `i64.min_value()`; `Some(var p)`; and Markdown code fences pasted with the code. Re-checked against those programs with the current `zyth`, 84.2% now pass (70.7% before), and none that passed fails. One of these was a silent error before: `x //= 10` read as `x` and a comment, so loops never ended. Strict mode turns the ones that hide a decision (a changed `let`, an unwrap, a dtype or number conversion) back into errors. Added 2026-10-29 from the first tries the eval re-judges (`eval/failures.py`): a loop variable changed in place (`for g in groups { g.sort() }`, also `for (k, v) in m.items()` and `.enumerate()`) is stored back into the collection after each pass, as in Python (strict mode: E0205); a priority queue orders structs and enums by their own `cmp`/`partial_cmp`/`compare` (Rust's `impl Ord`); `x?` in a function whose result is a struct or enum of the same file unwraps, and `x?` on a value that is always there is the value; `"row {}: {}".format(i, x)` and `"{1} {0}".format(a, b)`; `chars.collect::<String>()` and `String::from_iter(chars)` (the joined text); record types `{ title: str, day: str }` (also for `ai` answers); `mut` closure parameters; `var` as a name where no declaration can follow (`let var = x.var()`); `&mut x` on a `let` (a `var`); `xs.reverse().join("")` (the reversed copy) and `xs.sorted_by(f)` as a statement (sorts `xs`, except as a block's last expression, its value); a method taking `self` that changes it (directly or through a `mut self` method of the same type) is a `mut self` method; uppercase names in `let` patterns bind (`let (T, D) = x.shape()`); `decide` answers written as text (`"spam" => ...`; `"not spam"` is the answer `not_spam`); `if let v = optional` and `while let v = optional` (Swift) bind the value inside and skip `None`; prose around Markdown fences when the text as written does not parse; the tensor methods as functions of their first argument (`tensor.argsort(x, descending: true)`); `tensor<f32, [n, n]>.from_fn(|i, j| ...)` and `.fill(v)`; `pad_start`/`padStart`/`rjust`, `pad_end`/`ljust`, `is_alnum`, `as_str`. `a ?? b + c` is now an error in every mode (E0221, with an edit to `(a ?? b) + c`): all 11 eval programs with it meant the default first. Added 2026-10-30: `f(pos)` where `f` declares `pos: mut i64` lends `pos` (§9.1), and `~x` (bitwise not); blocks given by indentation alone (Python, with or without the trailing `:`) get their braces when the file then parses, and otherwise one error with an edit; two statements on one line whose newline was lost (`n += x     seen += 1`) are two statements; `inf` (as `INF`); `s.trim_start_matches(p)`, `trim_end_matches`, `trim_matches`, `replace_first`, `replacen`, `c.ord()`; `xs.concat(ys)` (a new list), `xs.resize(n, v)`; `.is_none()` / `.is_some()` on a value that is always there (false / true); `for i in a..b step k` (`(a..b).step_by(k)`). Added 2026-11-14, from small (8-9B) models' first tries: `use zyth.nn.functional as F` (PyTorch's `torch.nn.functional`; its members are the prelude's neural-network functions, so `F.relu(x)` is `relu(x)`); `let a = 1, b = 2` (several names in one `let`, when no value uses a name declared before it in the same `let`; otherwise E0010 with the advice to declare each on its own line); `[] // (op, index)` is a comment (a tuple is never a divisor); Python's f-strings (`f"{x:.2f}"` is `"{x:.2f}"`); `{"I" => 1, "V" => 5}` (a map); `{'a', 'e', 'i'}` (Python's set literal, `set(['a', 'e', 'i'])`); `fn f(r: f64): f64` (TypeScript's result type); `f(width=3)` (Python's keyword arguments, `f(width: 3)`); `json.dumps`/`json.loads` and `json.encode`/`json.decode` (`stringify`/`parse`); `s.encode()`, `s.as_bytes()` (`s.bytes()`); `(0..n).tolist()`.

**Added 2026-11-12 (eval first tries, Priority 1).** `xs[a..b]` (and `a..=b`, on lists, tuples and text) counts a negative bound from the end, as `xs[a:b]` does: `xs[-2..]` is the last two items, `xs[..-1]` all but the last (before, a negative start meant 0, so `xs[-k..] + xs[..-k]` silently returned the list unchanged). `for i in 0..n // 2 {` is whole-number division (the `{` that opens the block no longer makes `// 2 {` read as a comment). The mean, `std` and `var` of a bool or integer tensor are `f32` tensors and the sum of a bool tensor an `i64` one, in the checker as when the program runs. A value bound by `if let` may be changed, like a `let` the code changes later; it is a copy. Two silent wrong results are now reported: a function with a result whose last statement always finishes without a value (an assignment, a `let`, a call that gives nothing) or a `return` without a value (E0224; the fix returns the variable the last statement sets), and a copy of an element (`let row = table[k]`, `if let Some(g) = m.get(k)`, `let g = m.get(k) ?? []`) that is changed in place and never read again (W0109; the fix stores it back after the last change, `table[k] = row`). `region`, `scope`, `comptime` and `no_grad` are names where a block cannot start (`match region {`, `if scope {`), and a function may be named `go` (`fn go(...)`, `go(x)`; a task is `go { ... }`). Interop: a Python list, tuple or dict returned or bound where a Zyth list, tuple or map is declared is converted all the way down (`fn words(s: str) -> str[] = re.findall("[a-z]+", s)`; before, the result stayed a `pyobject` and could not be printed as JSON), Zyth list methods that Python's lists do not have (`map`, `filter`, `len`, `sorted`, `join`, ...) work on them, and an npm package's functions named like list methods (`semver.sort(xs)`, `pkg.reverse(s)`) are called as written instead of being read as the list habits. Tests: `tests/run/habits5.zyth`, `tests/check/ai_mistakes2.zyth`, `tests/pyconv`, `tests/npm/sorter.zyth` (`crates/zyth-cli/tests/eval_habits.rs`).

**Added 2026-12-07 (tensor habits from the base7 eval's first tries).** `var dp: tensor<i64, [n]> = tensor.zeros(n)`: `tensor.zeros`, `ones`, `full`, `rand` and `randn` written without a dtype take the dtype of the declared tensor type (random numbers only into a float dtype, and a float fill value only into a float dtype; otherwise the E0402 dtype mismatch stays); `zyth fmt` writes `dtype: i64` where it fits whatever the arguments are (zeros and ones, a float dtype, a whole-number literal fill; not f32, the default). `tensor.zeros([n, k], f32)` (NumPy's positional dtype): a dtype as the last positional argument is `dtype: f32`, and `zyth fmt` writes it so. `a @ b` of two vectors is their dot product, a tensor with no dimensions, as in NumPy and PyTorch (it failed when running); vectors of different lengths are E0401. On tensors, `ln` is `log`, `powf` and `powi` are `pow`, `clip` is `clamp`. `x.min(hi).max(lo)` with a float bound is element by element (`torch.minimum`); an integer argument is still an axis, as before (before, a float argument was ignored and the whole tensor was reduced). `tensor<f32, [n]>(0.0)`: one number fills the type's shape (the checker knows the shape when every size is a number). `t[mask] = v` with a bool tensor sets the items the mask chooses (masked fill): the mask has the shape of `t`'s first dimensions (or, for setting, the same number of dimensions and broadcasts to `t`'s shape), and `v` is one number or one value per chosen item; `t[mask]` reads the chosen items in order (`[count, rest...]`, a vector when the mask covers every dimension), so `t[mask] += v` works too; a mask that does not fit is E0404, before running when the shapes are known. Errors with an exact fix: `a.norm(2)` (PyTorch's `p`, NumPy's `ord`) where 2 is no axis of `a` is E0408 with the fix `a.norm()` (`norm(1)`: `abs().sum()`). Kept as errors (no single meaning): `x[ids]` with one integer tensor still picks rows (NumPy, PyTorch); when that runs out of bounds on a matrix the error notes `x[tensor.arange(ids.len()), ids]` for one item per row. Re-judged with `eval/failures.py` on the base7 run's 557 first tries of tuning tasks: 465 pass (453 before), 474 after `zyth fix` (462 before), and none that passed fails. Tests: `tests/run/tensors7.zyth`, `tests/check/tensor_habits7.zyth`, `crates/zyth-cli/tests/tensor_habits.rs`.

**Added 2026-12-08 (tensor8, tensor habits from the base8 eval's first tries).** Accepted with one meaning, the checker and the interpreter agreeing (compiled functions run them natively or run that line in the interpreter; `zyth build` gives the same output): PyTorch's `x.where(cond, other)` is `where(cond, x, other)`, and `x.where(cond, a, b)` with three arguments (NumPy's `np.where` written as a method; PyTorch's method takes two) is `where(cond, a, b)`; `a.cross(b)` and `tensor.cross(a, b)` are the cross product of 3-vectors along the last axis (`np.cross`, `torch.linalg.cross`; `dim:` names another axis; other sizes are E0404); `t.shape(i)` and `t.size(i)` are the size of dimension `i` (PyTorch; negative from the end, E0408 out of range), while `t.size()` is still the number of items; `n.to(f32)` and `n.to(i64)` on a plain number are `n as f32` and `n as i64`; `tensor.full_like(t, v)` (t's shape and dtype); `a.concat(b, axis: 1)`, `a.concat([b, c])` and PyTorch's `a.cat(..)` are `tensor.concat([a, b, ..])`; `t.nonzero()` and `tensor.nonzero(t)` (PyTorch: an i64 tensor `[count, rank]` of the indices of the items that are not 0, in order; `as_tuple: true` gives one index vector per dimension; NumPy's tuple form is not what a Zyth tensor method gives) and `t.argwhere()`; `tensor.searchsorted(sorted, values, side: "left")` and NumPy's `sorted.searchsorted(values)` (`side: "right"` or PyTorch's `right: true` place a value after equal items; one number gives one integer; the sorted tensor must be a vector, E0407); `tensor.clip(t, lo, hi)` (NumPy; `t.clamp(lo, hi)`); `t.expand([3, -1])`, where -1 keeps the tensor's own size (sizes matched from the right; -1 for a new dimension is E0404); `tensor.stack` and `tensor.concat` of integer (or bool) and float tensors give the float dtype, as arithmetic does (other dtype pairs stay E0402); `t // k` on a tensor is Python's floor division (integers stay integers and round down, also below zero; integer division by zero is E0901; floats are `floor(a / b)`); `pow(10000.0, t)`, `10000.0.pow(t)` and `tensor.pow(10000.0, t)` with a tensor are tensors, as `10000.0 ** t` (the checker typed them as a float before, so methods after them failed before running). A literal size 0 in the tensor type of a `let`/`var` with a value or of a parameter (`var dp: tensor<i64, [0, 0]> = tensor.zeros(n + 1, cap + 1)`, `visited: tensor<bool, [0, 0]>`) means "not known yet", as `_` (only an empty tensor fits it otherwise, and a tensor of size 0 still fits `_`); `zyth fmt` writes `_`. A bool tensor with no dimensions (`dp[target]` of a bool tensor `dp`) where a `bool` is declared (a result, a `let` type, a parameter) is its one item, as NumPy's and PyTorch's `bool(t)`; a bool tensor known to have dimensions is E0201 before running, and one with more than one item is E0406 when it runs, with the advice `.any()` or `.all()` (`if`, `while`, `&&` and `!` already took a one-item tensor). A tensor made by `tensor.zeros` (`ones`, `full`, `rand`, `randn`) with no dtype, in a `let`/`var` with no type at the top of a function body that returns it by name, takes the dtype of the function's declared result type (`fn lcs(..) -> tensor<i64> { let dp = tensor.zeros(m, n) ... return dp }`), by the rules for a declared `let` type above; `zyth fmt` writes `dtype: i64`. `json.stringify(x, allow_nan: true)` writes NaN and the infinities as `NaN`, `Infinity` and `-Infinity` (Python's `json.dumps` default; without it they are `null`, as before and as in JavaScript); the eval's Zyth test driver uses it, so feedback shows a NaN result as NaN. Not done: a size computed from a value inside a tensor type (`tensor<f32, [s.shape[0], s.shape[1]]>(..)`) still does not parse, since sizes in types are numbers, names and arithmetic on them. Re-judged with `eval/failures.py` (first tries on tuning tasks): base8 468 to 471 of 556, base8t5 296 to 305 of 447, and none that passed fails. Tests: `tests/run/tensor8.zyth` (interpreted and `--aot`), `crates/zyth-cli/tests/tensor8.rs`.

**Added 2026-12-22 (components and distances, STATUS items 214 and 215).** Tensor methods for 1-D, 2-D and 3-D tensors (crates/zyth-interp/src/tensor_cc.rs), with SciPy's answers: `t.label(threshold:, connectivity: 6 | 26, above: true)` gives i64 labels of the connected components of the cells at or above `threshold` (`above: false`: at or below; a bool tensor: its true cells; no threshold: cells not 0; NaN never counts), 0 elsewhere, numbered 1, 2, ... in raster order of each component's first cell, as `scipy.ndimage.label` numbers them; `connectivity` is 6 (faces) or 26 (faces, edges and corners) in 3-D, 4 or 8 in 2-D, or `"faces"` / `"full"` (default faces, SciPy's default). Union-find over the earlier half of the neighbours, one pass: 300 x 300 x 48 cells in 21 ms (6) and 38 ms (26). `labels.components(values, cell: [dz, dy, dx])` gives a record per label in order: `label`, `cells`, `volume` (cells times the cell's size), `centroid` (mean index per axis), `lo` and `hi` (bounding box, both ends included), and with `values`: `max`, `max_at`, `mean`, `mass_centroid` (weighted by the values; NaN values left out), as `center_of_mass`, `maximum`, `maximum_position` and `find_objects` give them. `mask.distance_transform(sampling: [dz, dy, dx], threshold:, index: false)` gives f64 Euclidean distances from every cell to the nearest cell of the mask (0 on it, infinity when there is none: `distance_transform_edt(~mask, sampling)`), exact (Felzenszwalb and Huttenlocher's lower envelope, one axis at a time, lines on every core natively); `index: true` gives a tuple (distances, i64 flat index of that nearest cell, -1 when none). Also `t.asin()`, `t.acos()`, `t.atan()` and `y.atan2(x)` (x a tensor of the same shape or a number), in f64, given back in the tensor's float dtype (integers give f64). Checked: packages/storm/tests/label_test.zyth against SciPy 1.18.1 (648 components of four made-up fields in 2-D and 3-D, both connectivities: the same labels, cells, boxes and maxima, centroids within 1e-9, distances within 1e-12), unit tests in tensor_cc.rs; the GPU versions are packages/storm (section 19.31).

**Added 2026-11-13 (eval set 3).** `use ledger` (a whole local module) also makes its public items reachable by bare name (`parse_tx(line)`) where the file has no item of that name and exactly one whole-module import has it, as Python's `from ledger import *`; `ledger.parse_tx` stays the written form. `json` without a `use`, and `use json`, are `zyth.json` (unless the project has its own `json` module). Text accepts `\uXXXX` escapes with four hex digits, a surrogate pair (`\ud83d\ude00`) being one character. `s.find(x, start)` (or `start:`) finds the first `x` at or after `start` (negative counts from the end). `a.cmp(b)` on text gives -1, 0 or 1 in the checker as when it runs, and `names.find("x")` with a value is `?i64`. `obj.contains(x)` on a Python object without a `contains` method is `x in obj`. Python's `None` and JavaScript's `null` (which arrive as `()`) are `None`: `re.match(p, s) == None`, `semver.valid(v) != None`, `?? default` and `if let Some(m) = re.search(p, s)` work on them (before, `()` was never equal to `None`, so a filter on `!= None` kept everything and `if let Some` never matched); `if let Some(x) = v` on any other plain value binds it. `xs.max_by(...)`, `min_by`, `max_by_key`, `min_by_key` are the element in the checker, as when the program runs. `use zyth.collections.PriorityQueue` (no such module) is dropped like `use std::...`, since the queues are in the prelude. A name the file never imported that another file of the project declares `pub` gets E0101 with that module named and a fix edit that adds `use module.{name}`. New fix edits: `import re` (Python's import, an error) is rewritten to `use python.re as re` (`import json` to `use json`, `import math` to `use zyth.math`), and text in single quotes (E0002) to the same text in double quotes, braces doubled (since 2026-12-08 such text is accepted as a string, see below). Tests: `tests/run/habits6.zyth`, `tests/pyconv/app.zyth`, `tests/npm/sorter.zyth`, `crates/zyth-cli/tests/eval_habits.rs`.

**Added 2026-12-01 (traps an AI model writing a long-running program hit, docs/STATUS.md items 114-116).** A project folder named `core` is a module like any other (`use core.util` loads `core/util.zyth`); only Rust's spelling `use core::...` (and `use std::...`, `use alloc::...`) is dropped as before, so before a folder `core` gave "unknown name" with no reason. A variable passed to a `mut` parameter of an imported module's function is lent, as within one file (§9.1). A `match` on a call (`match f() { ... }`, where a crash inside may have become the `Err`) whose `Err(e)` arm only prints or logs (`print`, `eprint`, `inspect`, `log.info`/`warn`/`error`/`debug`) is warning W0121, with the forms to write instead (`?`, ending the step in the arm, or `try { }` and recording `e.place`/`e.trace`); naming the error `_e` says going on is meant. Strings that look like JSON with fill-ins: W0120 (§4.5). `trim_start(x)`/`trim_end(x)`/`trim(x)` cut the text `x` (§4.5). Tests: `crates/zyth-cli/tests/app_errors.rs`, programs in `tests/app/errors/`.

**Added 2026-11-13 (whole numbers in other bases).** `int(s, 16)` and `int(s, base: 16)` read text as a whole number in that base (2 to 36), as Python does, giving `Ok(n)` or `Err(message)`; a `0x`, `0o` or `0b` prefix matching the base and `_` between digits are accepted. `s.parse_int(16)`, `s.parse_int(radix: 16)` and `s.parse_int(base: 16)` do the same (before, the radix was ignored, so `"20".parse_int(16)` gave 20). A base outside 2 to 36 is error E0201. `v.type_of()` is `type_of(v)` on any value.

**Added 2026-12-07 (base7 eval first tries).** Accepted with one meaning, the checker and the interpreter agreeing (compiled functions run them natively or run that line in the interpreter): C#'s `xs[^k]`, the k-th item from the end, only inside index brackets and also as a range bound (`xs[^2..]`, `xs[1..^1]`; `^0` as a range's end is the open end); `zyth fmt` writes `xs[-k]` for a whole number `k`, and `xs[xs.len() - n]` for any other `n` where `xs` is a name or a field (on an unnamed list such a bound is E0011, with the advice to name it). `if c then a else b` as an expression (OCaml, Haskell; `else if ... then` chains), written by `zyth fmt` as `if c { a } else { b }`. A tuple field through an optional or Result (`best.1` on a `?(i64, i64)`, `parts.0` on `s.split_once("=")`) is the field of the tuple inside, as `opt.name` reads a struct field (before, `Some(t).0` gave the whole tuple and `.1` stopped the program with "field index 1 out of range"); on `None` it stops with "there is no value here (None)"; strict mode wants it unwrapped (E0223, with a `.unwrap()` edit); and where the code says the value is `None` (`x == None && x.1`, `x != None || x.1`) it is error E0223 with the edit that turns the comparison around. `var seen: set<i64> = {}`: with a declared set type, `{}` is the empty set (`zyth fmt`: `set()`). `xs.reserve(n)` on a list (Rust, C++): nothing to do. `PriorityQueue<T>` and `BinaryHeap<T>` as types (not typed further, as their values). A local number, text or collection named like a function and then called (`max = max(max, x)`): such a value cannot be called, so the call is to the function of that name further out (the prelude's `max`); Python and Rust reject this, but no other reading exists. `let [name, value] = s.split_once("=") ?? ["", ""]`: a list pattern takes a tuple of the same length by position. `format("{name}: {total:.2f}")` (Rust's `format!` without the `!`) is the text itself, since a Zyth string has already put the values in (`{x:.2f}` gives two decimals, as in Python and Rust); `format("{} of {}", a, b)` fills the `{}` holes in order, as `format!` does; any other call of `format` is E0202. A `let` that a nested `fn` changes is a `var` of the function that declares it (`zyth fmt` writes `var`). `use ledger.parse_tx` written inside a function body loads the project's `ledger` module as one at the top of the file does (before, the module was never loaded and the `use` was E0106). New errors with exact fix edits (`zyth fix`): `!0 << k` on a whole number (E0206) becomes `~0 << k` where the `!` stands next to a bit operator or on a number literal (elsewhere only the help, since C reads `!x` as `x == 0`); `i64::max_value` not called (E0206) gets `()`; a Result given to a Python function (E0201, found before running where the checker knows the type) gets `.unwrap()`; an unknown name that is an npm package installed beside the program (`node_modules/semver`) gets `use npm.semver` at the top of the file. Re-judged with `eval/failures.py --runs base7` (557 first tries on tuning tasks): 453 to 462 pass, with `--autofix` 462 to 474, and none that passed fails. Tests: `tests/run/habits8.zyth` (interpreted and `--aot`), `crates/zyth-cli/tests/eval_habits7.rs`.

**Added 2026-12-08 (syntax8).** Parser and checker forms from the base8 and base8t5 first tries, each with one meaning, the checker, the interpreter and compiled code (`--aot`, which runs such a line in the interpreter where needed) agreeing, and `zyth fmt` writing the Zyth form. `xs[n // 2] as f64`: inside index brackets `//` followed by an operand and the `]` that closes them is whole-number division whatever follows the bracket (before, `as f64` after it made the line a comment, so the `]` was missing). `!a in b`, `!a not in b` and `not a in b` (no brackets round `!a`) are `!(a in b)`, Python's `not a in b` (`(!a) in b` keeps its brackets; no program in tests/, stdlib/, examples/ or the corpus wrote `!x in y`). Text of two or more characters in single quotes (`'day'`, Python and JavaScript) is a string as there: no fill-ins (`'{x}'` is the four characters), the escapes `\n \t \r \0 \\ \' \"` and any other backslash kept (`'\d'`); `r'\W+'` keeps every backslash; one character stays a `char` (before, E0002 with a fix edit). JavaScript's template strings `` `${a} and ${b}` `` (`${x}` a fill-in, other braces plain text, several lines allowed) and C#'s `$"{i}: {reason}"` are Zyth strings. `elif c {` after an `if` block is `else if c {`. Optional chaining: `x?.[i]` is `if let Some(v) = x { v[i] } else { None }` (JavaScript's only meaning), and `x?.f`, `x?.0`, `x?.m()` are the same when `??` follows the chain (`s.split_once(";")?.0 ?? s`: before, `?` returned None from the function and the default was never used); without `??`, `x?.f` keeps Zyth's own `?` (Rust's meaning). Rust's `let PATTERN = value else { ... }` is `let names = match value { PATTERN => names, _ => { ... } }`; the block must leave (`return`, `break`, `continue`, `panic`, `exit`), else E0010, and `let x = v? else { 0 }` gets the fix edit `let x = v ?? 0`; `let x = value? else { ... }` runs the block when the value is None or an error. Swift's `if let a = x, let b = y {` nests the `if let`s, each sharing the `else`. A `Some(x)` pattern on a Result matches `Ok(x)` and `None` matches `Err(_)`; an `Ok(x)` pattern on an optional matches `Some(x)` (before, such an arm never matched, with no warning; also in the exhaustiveness check). `fn` and `match` are variable names right after `let`/`var`/`let mut`/`for`, and where the keyword cannot stand: `fn` before anything but a name, `(`, `<` or a keyword (`tp + fn`), `match` before `=`, `+=`, `-=`, `{`, a closing bracket, `,`, a line end, `&&`, `||`, `==`, `!=`, `.`, `?` or `in` (`if match {`, Python's soft keyword); no program in tests/, stdlib/, examples/ or the corpus is changed. C's `c ? a : b` is `if c { a } else { b }`, only where Zyth's postfix `?` cannot be meant, so that no program that parsed before changes: the token after `?` cannot follow `x?` (a number, text, a character, a name other than `and`, `or`, `not`, `is`, `then`, `on`, `if`, `true`/`false`, `!`), or the `?` stands apart (spaces on both sides) before `-`, `(` or `[` outside index brackets; and a `:` follows on the same line outside brackets (`x? - 1` and `xs[a? - 1:b]` keep their meaning). With a declared whole-number type (`i64`, `u32`, lists and optionals of them), an exponent literal that is exactly a whole number fitting i64 (`1e18`, `2.5e3`) where it stands as an item of the value (`[1e18] * n`, `[x; n]`, `-x`) is that integer (Python's and C's float "infinity"; `1.5e0`, `1e-3`, `1e19` stay E0201); `zyth fmt` writes the integer. An integer overflow with `i64::MAX` or `i64::MIN` as an operand (`[i64::MAX; n]` then `dp[x] + 1`) keeps the error and adds the help to use a sentinel such as `i64::MAX / 2` or to skip the unreached value first, interpreted and compiled. Typed match arms (Scala, C#) on a JSON or `any` value: `n: f64 =>` is `n if type_of(n) == "float" =>` (`i64`/`int` "int", `str`/`String` "str", `bool`, lists and `list<T>` "list", `map<K, V>`/`dict` "map"); another type is E0010. TypeScript's union of one type, `(str | str)[]`, is `str[]`; different members are E0012 (no single meaning). `f(mut x)` on a `let` makes it a `var`, as `&mut x` does; `f(&mut [])` (Rust's `&mut vec![]`) lends a new value to the call. Rust's `!((1u32 << k) - 1)` (a whole-number literal with a Rust type suffix and a bit operator inside the operand) is `~(...)`; without the suffix it stays E0206 and now gets the `~` fix edit whenever a bit operator is inside the operand. `s.find(x) == -1`, `!= -1`, `< 0`, `>= 0` (any comparison of `find`, `rfind`, `index`, `indexOf`, `lastIndexOf`, `find_index` with a literal 0 or below, also through a name bound to such a call in the same function, `let k = s.find(";")`) compares `s.find(x) ?? -1`, Python's and JavaScript's "not found" (before, `None != -1` was true); a slice bound written `None` is the open end (`s[1:None]`, Python), and one that is None when the program runs (`s[0:s.find(";")]` with no `;`) stops with "a slice bound is None" (before, it was silently 0 and the slice empty). Kept as errors: `s || "default"` (truthiness of text has no single meaning). Re-judged with `eval/failures.py` (no model calls): base8 468 to 477 of 556 first tries on tuning tasks pass, base8t5 296 to 307 of 447, and none that passed fails. Tests: `tests/run/syntax8.zyth` (interpreted and `--aot`), `crates/zyth-cli/tests/syntax8.rs`.

**Added 2026-12-08 (stdx8).** Regular expressions and dates, which models reached for and Zyth did not have: the prelude module `re` with Python's names and syntax (Section 19.23) and `zyth.datetime` modelled on Python's datetime (Section 19.24), both checked line for line against Python 3.14. With them these spellings from other languages run with their one meaning: `s.matches(p)` (Java: the whole text matches), a JavaScript `/body/flags` literal where a value starts (`zyth fmt` writes `re.js(r"body", "flags")`), `s.split(pattern)` and `s.replace(pattern, r)` with a compiled pattern (a JavaScript one without `g` replaces the first match, with `$1` groups), `p.test(s)`, `if re.match(p, s)` and `!re.match(p, s)`, `use re` and `use datetime` (Python's imports), `re`, `datetime` and `time` without a `use` (as `json`), `datetime.parse(s, "YYYY-MM-DD")` and `parse_date` with moment.js/Java/C# format tokens (a doubled token is exactly two digits, as Java, C# and moment's strict mode), `d.format(fmt)`, `(b - a).days()` and `d.year()` (chrono), `from_unix(t)`, `time.date(y, m, d)`, `time.add_days(d, n)`, `time.format(d, fmt)`. New errors with an exact fix edit: a raw string with a pattern class given to `split`/`replace`/`replace_all` (E0662; `zyth fix` writes `re.split(...)` / `re.sub(...)`; before, `replace_all(r"\D", "")` gave the text back unchanged). Kept as errors (no single meaning): `d.weekday` without a call (E0102 naming Python's Monday-0 `weekday()` and the Sunday-0 `isoweekday() % 7`), look-around and backreferences (E0662), `zyth.datetime.from_unix(t)` with no `use` (the bare `zyth` path is not a name). Re-judged with `eval/failures.py` (no model calls): base8 468 to 469 of 556 tuning first tries, base8t5 296 to 301 of 447, none that passed fails. Tests: tests/run/stdx8_re.zyth, tests/run/stdx8_datetime.zyth (interpreted and `--aot`), crates/zyth-cli/tests/stdx8.rs.

**Added 2026-12-08 (lib8: methods, modules and the Python boundary, from the base8 and base8t5 eval first tries).** Accepted with one meaning, the checker and the interpreter agreeing (compiled code takes the same way): on lists `to_set()` (Kotlin, Scala; also `toSet`) is `set()`, now typed as a set; `remove_at(i)` is `remove(i)`; `rest()` (lodash, Clojure) is every item but the first; `take_while(f)` and `skip_while(f)` (also Kotlin's `drop_while`); Rust's `binary_search(x)` gives `Ok(index)` or `Err(where it would go)`, and `partition_point(f)` the first index where `f` is false; `map_with_index(|x, i| ..)` is `map(|x, i| ..)`, the item first (Ruby's `map.with_index`, and what the models wrote; Kotlin's `mapIndexed` puts the index first and is not accepted); `for b in xs.mut()` is `iter_mut()` (the loop's changes are kept). On numbers `to_radians()`/`to_degrees()` (also `radians`, `degrees`). On text `len_utf8()` is the UTF-8 byte count; `encode_utf8()` is `bytes()`; Python's `removeprefix`/`removesuffix` (also `remove_prefix`/`remove_suffix`), and a text method chained straight onto `strip_prefix`/`strip_suffix` (`s.strip_prefix("-").strip_suffix("-")`, `s.strip_prefix("> ").trim()`, which Rust's optional cannot take) reads every `strip_*` of the chain as `removeprefix`/`removesuffix`, the text unchanged when it is not there (`zyth fmt` writes those names). Methods called on a type with the value first: `f64.exp(x)`, `f64::max(a, b)`, `i64.abs(n)` (any number method), `i64::from_str_radix(s, 16)` (`s.parse_int(16)`), `str.from_utf8(bytes)` (`Ok(text)` or `Err(why)`), `str.from_utf8_lossy(bytes)`, `str.parse_int(s, 16)` and any text method (`str.upper(s)`); `str.format("{}: {}", a, b)` (Python, Java) is `format("{}: {}", a, b)`. Any other member of `str` or of a number type is E0103 before running (it had passed the checker and failed, or been made an `Err`, when it ran). `ln(x)` is `log(x)`. Rust paths: `std::f64::INFINITY` (any `std::`/`core::` before a type), `f64::consts::PI` and the other `consts` (with or without `std::`), `usize::MAX`/`isize::MAX` as `i64::MAX`; `u32::MAX` is now 4294967295 (it was i64's). `map<str, i64>::new()` and `set<T>::new()` (Rust's `HashMap::<K, V>::new()`) are the empty map or set. Named arguments of built-in methods: `desc:`/`descending:` on list sorting (`sorted`, `sort`, `sort_by`, ..., also the prelude `sorted`) is `reverse:`, and `desc:`/`reverse:` on a tensor's `argsort`/`sort`/`topk` is `descending:`; Python's `round(x, ndigits: 1)` (NumPy's `decimals:`) is `digits:`; any other named argument no built-in method of text, lists, maps, sets or numbers takes is E0203 before running and when running, as for a user function (it was ignored: `sorted(desc: true)` sorted ascending). A Result compared with `None` (`xs.binary_search(x) != None`) is E0219 with the exact edit `xs.binary_search(x).is_ok()` (`== None`: `.is_err()`). A method a built-in value does not have (E0103) and an unknown named argument (E0203) are mistakes in the program: `match` with an `Err` arm and `try { }` no longer turn them into `Err`. `x?` and `x.unwrap()` on a record (`r.json()?`) or on a built-in object without such a method (`net.get(url)?`, which stops by itself on failure) are the value itself, as for other values (it stopped with "record has no field unwrap"). A property of a built-in object called with nothing (`req.body()`, `req.method()`, Rust's getters) is the property. Modules: `ledger.parse_tx(x)` where the project has `ledger.zyth` (or `src/ledger.zyth`) and nothing named `ledger` is in scope is that module without a `use` line (the qualified path has one meaning; `zyth build` bundles it). A name the file binds anywhere (a parameter, `let`/`var`/`const`, a `for` or closure variable, a `match`/`if let` binding, a top-level item) is never taken for such a module: `fn fb(line: str) -> i64 = line.len()` with `line.zyth` in the project reads the parameter, and a module guessed this way that would close an import cycle is left out quietly (only a written `use` reports E0107; fixed 2026-12-08, it made 0.1.14 and 0.1.15 refuse programs that 0.1.13 ran); a prelude function of the same name has no members, so `clock.parse_hm(t)` is the project's `clock.zyth` when it has a `pub parse_hm`; a bare `parse_tx(x)` of a module never imported stays E0101 with its fix. `use zyth.net.{server}` then `net.response(..)`: `net` is the module where the file has no other `net`; `use zyth.net` then a bare `server(..)`: a standard module imported whole gives its members by bare name where the file and the prelude have no such name, as a project module does (not for zyth.nn, zyth.train, zyth.react, zyth.web.ui/browser/ssr, zyth.inject, zyth.api, zyth.check). Python: a list holding Python lists where `str[][]` (or another list of lists, maps or tuples) is declared converts at that typed boundary (a return, a typed `let`, a parameter), as a Python list given straight to a declared `str[]` does (the `push` itself keeps the Python object until then); a Zyth list of whole numbers 0 to 255 (`s.bytes()`, `s.encode()`) given to a Python function that answers "a bytes-like object is required, not 'list'" is passed again as `bytes` (`zlib.crc32(s.bytes())`); `obj[..k]`, `obj[a..b]` and `obj[a:b:c]` on a Python object are Python's slice. In a string, `{` followed by a key in single quotes and a colon (`"200 {'key':'" + k + "'}"`, Python's dict text) is a literal brace, as a JSON key in double quotes already was (W0120 otherwise). Re-judged with `eval/failures.py` (stored first tries of tuning tasks, no model calls): base8 468 to 472 of 556 pass, base8t5 296 to 313 of 447, and none that passed fails. Tests: `tests/run/lib8.zyth` (interpreted and `--aot`), `crates/zyth-cli/tests/lib8.rs`.

**Added 2026-12-08 (values8).** A `let` (or `let mut`) whose value comes straight from a place, an element (`xs[i]`, `m[k]`, `grid[i][j]`, `xs[xs.len() - 1]`), a field (`b.items`, `self.rows[i]`), or `xs.last()`, `xs.first()`, `m.get(k)` and Rust's `last_mut()`, `first_mut()`, `get_mut()` with `.unwrap()`, `.expect(..)` or `?`, and also `if let Some(g) = m.get(k)`, names that element when the code then changes it in place (an index or field assignment, `push`, `insert`, `pop`, `sort` and the other changing methods, `+=` on an item): each change reaches the element, as in Python and JavaScript and as Rust's `get_mut`/`last_mut` and `&mut xs[i]` do (`let last = merged.last().unwrap()` then `last[1] = 6` changes `merged`; before, only the copy changed). The parser takes the keys when the binding is made and stores the binding back into its place after each statement that changes it (inside the statement's blocks when the statement also reads the collection or jumps with `return`, `break`, `continue` or `?`); a name for an element of an element works the same way, and a loop variable that holds the collection is then stored back too. A whole new value given to the name (`last = [1, 2]`) only rebinds it, as in Python. `var x = xs[i]` stays a copy (Swift), and so does `Some(var g)`. When the meaning is not clear the binding stays a copy as before: the collection changes (other than by adding at the end of the list the element came from) while the name is still used, the name gets a new value before a later change, a closure, a task or a nested function uses it, or a change is mixed into one statement with a read of the collection or a jump. `zyth fmt` keeps the `let` and does not show the stores; strict mode reports these bindings (E0205). W0109 now also warns for a copy from `.last().unwrap()`, `.first()`, `.get(i)` and computed keys (`r[r.len() - 1]`), and when the copy is only read again after its change (`times[0] = ts` then `if ts > times[1]`); when the collection changed after the copy was made it gives no edit, since the element may have moved. `type_of` of an optional is the kind of the value inside it, or `"none"` (Python's `type(d.get(k))`; `type_of(m.get(k))` used to be `"Option"` whatever was there; `type_of(None)` is `"none"`). After `if v == None { return ... }` (also `continue`, `break`, `panic(..)`, `exit(..)`, and `v.is_none()` or `a == None || b == None`), and in the `else` branch (an `else if` chain too) of `if v == None` and the body of `if v != None`, `v` is the plain value: `"{v}"` is the value, not `Some(..)`, and the checker knows it is there; not when the rest of the block gives `v` a new value, changes it, or uses it as an optional (`match v`, `if let .. = v`, `v.map(..)` and the other optional methods). Tests: `tests/run/values8.zyth` (its output is what the same code prints in Python, except the two copies it shows), `tests/check/values8.zyth`, `tests/check/values8_strict.zyth`.

### 16.3 Documentation for Language Models

- `zyth.io/llms.txt` and `zyth doc --llm` provide a compact language reference sized for an LLM context window: the language and what most programs need (about 44 KB). The libraries few programs use (graphics, maps, terminal screens, web components, crypto, object storage) are topics in `docs/llms-topics.txt`: `zyth doc --llm --topic NAME` prints one, the MCP tool `reference` gives one, and `zyth doc --llm --full` (zyth.io/llms-full.txt) prints the whole reference. Split on 2026-12-07 when llms.txt had grown to 96 KB: on the eval's 253 tasks the smaller reference cost half as much per task and passed as many or more first tries (docs/STATUS.md, Priority 1).
- `zyth doc --deps` and the MCP tool `package_docs` give the API of the project's packages at the versions it has installed; `zyth vet` and `check_package` tell whether a package exists before an agent imports it (Section 15.4).
- The reference is generated from the same source as the human docs, so it never goes stale.
- `zyth explain E0401` prints the explanation offline.

### 16.4 Why This Matters

A deterministic formatter keeps AI diffs clean, and compile-time shape checking means AI-generated tensor code is verified before it runs. The pitch: **the language where AI-written ML code is checked before it trains.**

### 16.5 Measuring How Well AI Writes Zyth

`eval/run.py` asks AI models through OpenRouter to write 62 small programs (text, lists, maps, parsing, graphs, tensors, and decision points), checks and runs each one against expected results, and feeds the problems back for up to three more tries; the same tasks in Python are the comparison. `eval/compare.py` summarizes runs. Language changes are kept when they raise the share of programs right on the first try, and the results are in `docs/STATUS.md`.

### 16.6 MCP Servers and Clients in Zyth (`zyth.mcp`)

A Zyth program becomes an MCP server by marking functions; `zyth new mcp-server <dir>` starts one.

```zyth
use zyth.mcp

/// Add two numbers.
/// - a: the first number
@tool
fn add(a: i64, b: i64) -> i64 uses nothing = a + b

/// A note by id.
@resource("notes://{id}")
fn note(id: str) -> str = notes[id] ?? "no such note"

/// Ask for a code review.
@prompt
fn review(code: str) -> str = "Review this code:\n{code}"

mcp.serve(name: "notes")          // stdio; `http: 8080` for streamable HTTP at /mcp
```

- **Tools.** A `@tool` function's parameter types are its input schema (structs are objects, enums without fields are string choices, `?T` and parameters with defaults are optional, defaults are listed), its doc comment is the description (lines `- name: text` describe parameters), and its result type is the output schema (`structuredContent`; anything but an object is wrapped as `{"result": ...}`). An `Err` result or a run-time error is a tool error (`isError`) the model sees. `@tool("name", title:, read_only:, destructive:, idempotent:, open_world:)` sets the name and hints; without them the hints come from the `uses` clause (no `files`, `process`, `ffi` or `net`: read-only; `net` or `ai`: open world).
- **Resources and prompts.** `@resource("uri")` functions are resources; `{name}` in the URI is a template variable passed as the parameter of that name. `@prompt` functions are prompts: text is one user message; a list of `{role:, text:}` records is several.
- **Permissions.** The project's `[permissions]` are sent in the `initialize` result (`_meta["zyth/permissions"]`, `null` without a table) and each tool lists its `uses` clause (`_meta["zyth/uses"]`), so a client sees what the server may touch before it calls anything; the limits are enforced as for any program (Section 15).
- **Output.** Standard output carries the protocol, so in a program with `@tool`, `@resource` or `@prompt` functions `print` writes to standard error.
- **Protocol.** JSON-RPC 2.0, protocol versions 2025-06-18, 2025-03-26 and 2024-11-05 (the client's when it is one of them). Over HTTP the server answers `POST /mcp` with JSON (no server-sent events), checks the `Origin` header (local origins only), and listens on 127.0.0.1 unless `host:` is given. `requests: n` stops after n messages (tests).
- **One file.** `zyth build main.zyth` makes a single executable that is the server.

**Using other servers.** `use mcp."npx -y @modelcontextprotocol/server-everything" as ev` starts the command (it needs the `subprocess` permission) or, for an `http(s)://` URL, connects to it (`net`), and lists its tools. Tools are called like methods, with named or positional arguments (in schema order): `ev.echo(message: "hi")`; `get_sum` finds a tool named `get-sum`. A result with `structuredContent` comes back as a value (unwrapped from `{"result": ...}`), otherwise as text; a tool error is a run-time error. `ev.try_call(name, ...)` gives `Result` instead: `Err(why)` when the tool fails or the server cannot be reached. `ev.call(name, {"url": u})`: a map whose keys are the tool's parameters is the arguments, whatever their number; any other map is the one argument of a tool that takes one, and an empty map to a tool with no parameters is a call with no arguments. `ev.call_full(name, ...)` gives everything the tool answered: `{text, content, structured, is_error}`, with each part of `content` as the server sent it (`{type: "text", text}`, `{type: "image", data, mime}` with base64 `data`, ...), and a tool error as `is_error: true`; `try_call_full` gives it as a `Result`. Also: `ev.tools()`, `ev.call(name, ...)`, `ev.read(uri)`, `ev.resources()`, `ev.prompt(name, ...)`, `ev.server()`, `ev.permissions()`; `mcp.connect(command_or_url)` does the same at run time, with options: `headers: {"Authorization": "Bearer ..."}` for a server at a web address, `env: {"API_KEY": key}` for a server started as a program (set in its environment, not on its command line), and `stderr: "inherit"` (the default: its log lines go to this program's standard error), `"quiet"` or `"file:server.log"`. The server process ends with the program.

`zyth types gen mcp:ev "<command or URL>"` writes `zyth-types/mcp.ev.zyi` from the server's schemas; with it, the checker checks every call's argument types and reports tools the server does not have (E0102) before the program runs. Without it, calls are checked when they run.

### 16.7 Agents (`zyth.agent`)

An agent is a model that calls tools until it can answer; `zyth new agent <dir>` starts one.

```zyth
use zyth.agent
use mcp."npx -y @modelcontextprotocol/server-filesystem ./docs" as files

/// The weather in a city.
/// - city: the city's name
fn weather(city: str) -> str uses net { ... }

struct Trip { city: str, pack_umbrella: bool }

let planner = agent.new(
    model: "openrouter:openai/gpt-4o-mini",      // or any decider: ai.local(...), ai.scripted([...])
    instructions: "You plan trips.",
    tools: [weather, files],                     // functions, MCP servers, other agents
    max_steps: 10, max_seconds: 60, max_dollars: 0.05,
    approve: [weather],                          // a person allows each call (--approve all|none)
)
let r = planner.run("Plan a day in Lisbon", output: Trip)
print(r.value.pack_umbrella, r.steps.len(), r.dollars)
```

- **Models.** Cloud models with tool calling (OpenRouter, OpenAI-compatible servers such as Ollama and vLLM, Anthropic) get the tools natively, several calls per turn. Any other decider (`ai.local`, Bedrock, `ai.scripted` for tests, `ai.rules`, `ai.human()`) is asked step by step: which tool or `answer` (a choice), then the tool's arguments or the answer as typed JSON, which a local model writes under a grammar so it is always valid.
- **Tools.** A named `fn` is described by its name, doc comment and parameter types, as an MCP tool is (closures are refused: they have no name or description). An MCP server gives all of its tools; one whose name another tool has too (two servers with `read_file`, or a server's and one of the program's functions) is offered to the model as `<server>__<tool>` (the server's name from its `serverInfo`, `_2` after it for a second server of the same name), since model services refuse two tools of one name; the program's own functions keep their names. Another agent is a tool taking a `task`. `sandbox.tool(...)` is the tool `run_zyth` (below). A tool's error, or a call with wrong arguments, goes back to the model as text (`error: ...`) so it can correct itself.
- **Results.** `run(task, output: T)` returns a record: `text`, `value` (a `T` when `output:` is given, else the text), `ok`, `stopped` (`answer`, `max_steps`, `max_seconds` or `max_dollars`), `steps` (each with `n`, `text`, `calls` (`tool`, `args`, `result`, `error`, `approved`), `by`, `dollars`, `ms`, `final`), `tool_calls`, `dollars`. `ask(task)` returns just the value, and is an error (E0809) if the agent stopped before answering. `stream(task)` returns the steps as they happen.
- **Pictures.** The model sees the pictures a tool returns: an MCP tool's `image` parts, or a Zyth tool's `Image`, list of images or `call_full` answer. OpenAI-style models get them in a user message after that turn's tool results, Anthropic models inside the tool result; only the latest 4 are sent each turn (older ones are named in the text). A model that refuses pictures is asked again without them, once, with a note on standard error, and the agent goes on without them; `pictures: false` leaves them out from the start. Step-by-step deciders get only the text, which says how many pictures there were. The diary records how many pictures each call returned, not the pictures.
- **Memory.** An agent keeps its conversation across `run`s; `reset()` forgets it, `history()` shows it.
- **Diary and replay.** With `--diary`, each model turn is written before its tools run (`kind: "agent"`), and what the tools returned after (`agent_tools`). `--replay` takes the model's turns from the file and runs the tools again, so a run can be reproduced without the model; `zyth diary` counts turns, tool calls, failures and cost per agent.
- **Limits.** Each step needs the `ai` effect, and counts against `ai.limits(...)`, `--ai-max-dollars` and `uses ai(dollars:)` as decisions do.

**Agent to agent (A2A).** `planner.serve(port: 9000)` offers the agent over the A2A protocol (JSON-RPC 2.0 over HTTP): the agent card at `/.well-known/agent-card.json`, `SendMessage` (A2A 1.0) and `message/send` (0.3) at `/`, answered with a message (a failed task when the agent stops early); each conversation (`contextId`) has its own history. `agent.remote("http://host:9000")` reads a card and returns an agent with `ask(text)` that keeps the conversation, and that can be another agent's tool. Checked against the official A2A Python SDK 1.2.3 in both directions. Streaming, push notifications and long-running tasks are not supported.

### 16.8 Running Code an AI Wrote (`zyth.sandbox`)

```zyth
use zyth.sandbox
let r = sandbox.run(code, allow: ["fs:read:./data"], seconds: 5, memory_mb: 512)
```

The code is checked first; if it has errors they come back (`r.errors`: `code`, `message`, `line`, `col`, `help`, `fixes`, the same edits `zyth check --json` gives) and nothing runs. Otherwise it runs as a separate `zyth` process in a project whose `[permissions]` are exactly `allow` (each entry must also be allowed to the calling program, so code cannot get more than its caller), with no standard input, an environment cleared to `PATH`, `HOME` and the locale (unless `env` is allowed), output capped at 1 MB, a time limit (default 10 s) and a memory limit (default 1024 MB, on Linux and macOS: the process is stopped when its resident memory passes it). The result is a record: `ok`, `stage` (`check`, `run`, `timeout` or `memory`), `output`, `errors`, `ms`. Run-time errors are read from the error report (code, message, line). A built program finds `zyth` through `ZYTH_BIN` or the `PATH`.

`sandbox.tool(allow:, seconds:, memory_mb:)` is the same as an agent tool named `run_zyth`, whose description tells the model what the code may use; an agent writes a program, sees the checker's errors and fixes, corrects it and runs it again in one loop.

---

### 16.9 Start-up of Big Programs

**Requirement (2026-12-11, asked by zythbench, STATUS item 162).** Every job of an agent that runs other Zyth programs is a fresh process: `zyth run main.zyth --version` of zythbench (37,700 lines, 43 modules) took 0.27 s and 210 MB because Zyth read and checked the whole program first, and a built zythbench 0.12 s and 135 MB (its bundled sources parsed again at every start).

**Implemented (2026-12-11).** Three things, all on by default for `zyth run` and built executables:

- **Kept checks.** A program that passes the checker is not checked again while nothing the check looked at has changed. The checker reads files and asks whether paths exist through one place (`zyth_diag::deps`), which notes every question and a hash of its answer; the result (the warnings, printed again as they were, and the `@fields_used` facts) is kept in `<cache>/check/` under the program's path, the current folder, `ZYTH_STRICT`, `ZYTH_EFFECTS`, `ZYTH_PROJECT` and the Zyth that checked it (its version and executable). The next run asks the same questions again (reads the modules and lists the folders, about 2 ms for zythbench) and uses the result when every answer is the same; a changed, added or removed file means a full check. A check is not kept when a file's `comptime` blocks ran during it, or under `ZYTH_OVERLAY`.
- **Kept syntax trees.** A module's tree is kept as bytecode (the format of `zyth build --target npm`, Section 18) in `<cache>/ast/`, named by a 128-bit hash of the module's text, and read back when the text is the same: about 14 times faster than parsing (zythbench's session.zyth, 463 KB: 56 ms to parse, 4 ms to read back). The folder is kept under 256 MB (the oldest entries go first). `zyth build` puts the trees of all the program's modules into the executable, beside their text (the text stays for error messages).
- **Modules run on first use.** `use store` does not run `store.zyth` where it stands when the module only declares things: functions, types, `impl` blocks for its own types, constants, `let`/`var` at its top level, annotations that only mark (`@test`, `@deprecated`, `@inline` ...). The names it brings in wait in the importing module's scope, and the first lookup of any of them runs the module and defines them all; the module's top-level values are computed then, as Java computes a class's static fields on its first use. A module with statements that act at its top level (a `print`, a call, an assignment), an `impl` for another module's type, or an annotation that registers its item (`@tool`, user-defined annotations) runs where it is imported, as before. An error while such a module runs is reported where its name was first used. The order is the same on the first run (the module is parsed where it is imported, so its public names are known) and on later ones.

`ZYTH_NO_CACHE=1` turns the two caches off, `ZYTH_EAGER_MODULES=1` runs every module where it is imported; `ZYTH_CACHE_DIR` moves the cache folder (default `$XDG_CACHE_HOME/zyth`, `%LOCALAPPDATA%\zyth`, else `~/.cache/zyth`). `zyth test` loads modules on first use too, so tests run the way programs do (a clash that only first-use loading shows once passed a whole suite and broke the program under `zyth run`); they are off wherever a program runs compiled code (`--aot`, `--release` builds), where modules run as before.

**Measured (2026-12-11, i9-9900K, Linux):** zythbench's `--version`: `zyth run` 0.27 s and 210 MB before, 0.02 s and 36 MB with warm caches (the first run, which fills them, 0.31 s); a built zythbench 0.12 s and 135 MB before, 0.01 s and 37 MB. Its `--help`, `code`, `programs` and `trust` print exactly what they printed with the caches and modules on first use turned off. **Checked:** crates/zyth-cli/tests/app_tools.rs `startup_caches_and_modules_on_first_use` (tests/app/tools/startup/: a module imported for its effect runs at its `use`, one that only declares runs on first use, one that fails reports where it was used; the same output on the first and second run, without the caches and from a built executable; a module changed after its check was kept is checked again).

## 17. Developer Experience: Debugging, Testing, Profiling & Experiments

### 17.1 Shape-Aware Editor

Through `zyth lsp`, every tensor expression shows its inferred shape inline as you type, and hovering a dimension shows its provenance (Section 6.6).

```zyth
let h = x @ self.w1          // ▸ tensor<f32, [64, 512]> on gpu
let y = relu(h) @ self.w2    // ▸ tensor<f32, [64, 10]> on gpu
```

### 17.2 NaN/Inf Hunting

```bash
$ zyth run --nan-check train.zyth
```

```
NaN detected at step 41,233
  first produced by: log(x)            at model.zyth:22
  input stats: min 0.0  max 1.0  zeros 12 (log(0) = -inf, then -inf * 0 = NaN)
  hint: use log(x.clamp(min: 1e-8)) or log_softmax
```

Off by default (it slows training); also available as `nan_check { ... }` around part of a program.

### 17.3 ML-Aware Testing

```zyth
@test
fn softmax_sums_to_one() {
    let y = softmax(tensor.randn(10))
    assert_close(y.sum(), 1.0, tol: 1e-5)
}

@test
fn attention_gradients_are_correct() {
    gradcheck(attention, inputs: [q, k, v], tol: 1e-3)   // compares autodiff to finite differences
}
```

Standard-library helpers: `assert_close`, `assert_shape`, `gradcheck`, seeded random inputs (tests are reproducible by default).

**Contract tests.** `zyth test` also calls every top-level function that has `requires` or `ensures` with generated inputs (100 by default, `--cases N`; `--seed S`; `--no-contracts` turns them off):

- **Inputs** come from the parameter types: numbers (small values and edge cases such as 0, ±1, ±1000), text, lists, sets, maps, optionals, tuples, tensors of the declared dtype and shape (a symbolic dimension such as `N` has one size across all parameters of a call), structs of these, and enums without fields. Inputs grow over the run. Functions with other parameter types (functions, models, generics) are skipped with the reason.
- **Inputs that break the function's own `requires`** are skipped (an input is retried once with all numbers made non-negative). If more than half are skipped, a note says so.
- **A failure** is a false `ensures`, any runtime error (an index out of range, a division by zero, a `panic`, a `requires` of a function it calls), or a call that does not finish within 2 seconds. The failing input is shrunk (numbers toward 0, shorter text and lists, `None`) while it fails with the same error, and printed as a call with a ready `@test` that repeats it.
- **Effects.** Functions that use the network, files, the GPU, an AI decider, processes or foreign code (§11.4) are not called with made-up inputs; `fails` is allowed.
- `requires`/`ensures` failures name the condition, and `ensures` failures show the result: `` contract violated: `ensures` in `clamp01` is false: `result >= 0.0` with result = -0.301 ``.

#### 17.3.1 Tests That Reach a Change, and Tests in Parallel

`zyth test --affected` runs only the tests that reach a changed function:

```bash
zyth test tests --affected                 # changed since HEAD (also files Git does not track yet)
zyth test tests --affected --base main     # changed since another commit
zyth test tests --affected --changed mind/recall.zyth:rank,score   # FILE, FILE:NAME or NAME
zyth test tests --affected --list          # which tests, and the calls that reach the change
zyth test tests --jobs 8                   # every test, in 8 worker processes
```

- **What changed.** From `git diff BASE` (default `HEAD`: the working tree against the last commit), changed lines inside a function (its doc comment, annotations, header or body) change that function. Changed lines elsewhere (a struct, a constant, a `use`, top-level code, a deleted function) change the whole file; blank and comment lines between functions do not count. A changed `zyth.toml` or `zyth.lock`, or a deleted `.zyth` file, runs everything. Other changed files (data, JSON) are listed in a note and not followed.
- **What reaches it.** Each test file is checked with the call graph on (the checks run in parallel): the calls the checker resolved, every use of a function as a value, and, for a method called on a value of unknown type, every method of that name. Top-level code of the test file and of each module it imports counts as reached by every test (it runs on import). A test is affected when it reaches a changed function, or when its file or a module it imports changed outside functions. A test file that does not compile runs, so the error shows. `--list` (with `--json`, a report) gives each test with the chain of calls that reaches the change.
- **Workers.** `--jobs N` (or `auto`) runs the tests in N `zyth test --worker` processes. Each loads a test file once and runs its tests in their order, as without `--jobs` (a test may count on what the tests before it did); the files with the most work start first, by the times of the last run (kept in `.zyth/test-times.json` of the project). `--split-files` also shares one file's tests between workers when nothing else is left (faster when one file holds most of the time, for tests that do not depend on each other). Output is printed in the same order as without `--jobs`. A worker that dies in a test (a crash, a signal) fails that test and is replaced; a test running for a minute without a result is named on standard error. `--test-timeout S` fails a test that runs longer than S seconds (its worker is stopped and replaced; with it, the tests run in a worker even without `--jobs`). Each worker has `ZYTH_TEST_WORKER` set to its number, for tests that want a folder of their own. A worker keeps only the file it is running loaded, and a worker whose resident memory is above `ZYTH_TEST_WORKER_MB` (default 1024) when it finishes a file is replaced by a fresh process before the next file (never in the middle of a file, whose tests may count on each other); memory a file's run took is often not given back to the system, so this is what keeps a long run small. Measured on a copy of a 1,075-test suite with `--jobs 2` and no GPU: the largest worker 4,937 MB before, 1,133 MB after, the same results and time (52 s and 51 s). With a GPU, one of that suite's files loads local models and alone takes 5.2 GB; no limit between files helps there. On Unix a worker's requests do not come on its standard input, which is `/dev/null`.
- `--json` replaces the lines with one report (`passed`, `failed`, `total`, `seconds`, every test with `ok`, `ms` and `reason`, and with `--affected` what was selected and why). `--fail-fast` stops at the first failure.
- **Measured** (1 December 2026, a copy of a 1,026-test suite in 52 files, 16 hardware threads shared with other jobs (load average 10 to 14), through a lower-priority wrapper): every test one after another 130.6 s; a real one-function change, `--affected` picked 36 tests in 9 files and ran them in 14.4 s (finding them took 3.0 s); `--jobs 6` 45.7 s, `--jobs 10` 49.9 s, `--jobs 6 --split-files` 39.3 s, `--jobs 10 --split-files` 31.0 s. Without `--split-files` the time is bound by the largest file (45 s of tests). With `--split-files`, one of the suite's tests failed in some runs: it passes only after an earlier test of its file set a decider, and fails run alone too (`--filter`). To check that the selection misses nothing, five functions of that project were broken on purpose (`panic` at their start) one at a time: every test that failed was among the ones `--affected` picked (picked 105, 105, 122, 1 and 89; failed 23, 21, 33, 1 and 2). The selection errs on the side of running more.

The intended loop for a change that is tried several times: `--affected` each round, the whole suite (with `--jobs`) once at the end.

#### 17.3.2 Mutation Testing (`--mutate`)

A test that passes without checking anything proves nothing. `zyth test --mutate` makes small breakages ("mutants") in the changed functions (found as for `--affected`; `--changed` names them) and reports the ones no test notices:

```
$ zyth test tests --mutate --changed calc.zyth:double
mutate: 2 mutant(s) in 1 changed function(s)
  SURVIVED  calc.zyth:16:32 double: returns `0` at once  (2 test(s) reach it and all passed)
  SURVIVED  calc.zyth:16:36 double: `2` -> `3`  (2 test(s) reach it and all passed)

0 killed, 2 survived, 0 refused by the checker, 0 not run (0.13s)
```

- **Mutants** (one at a time; test functions are not mutated): a comparison flipped (`<` and `>=`, `>` and `<=`, `==` and `!=`, `&&` and `||`); a whole number one larger, a decimal number 1.0 larger, `true` and `false` swapped; one call or assignment statement dropped (not a `let`, not the value a block ends with); an early return at the start of the body (`0`, `0.0`, `false`, `""`, `[]`, `{}` or `None` by the declared result, a bare `return` for none; other result types get no such mutant). Text constants are not changed.
- **Verdicts.** `refused`: the checker rejects the mutant (it is noticed before any test). `killed`: a test failed (or the tests ran past three times their normal time plus 5 seconds). `SURVIVED`: every test that reaches the function passed; a function no test reaches has all its mutants survive. The tests of a function must pass without mutants first; if they do not, its mutants are `not run`.
- **How.** Each mutant runs only the tests that reach its function (from the call graph), the closest first, stopping at the first failure, in a child `zyth test` that reads the changed copy in place of the file (`ZYTH_OVERLAY`); the file on disk is never written. `--jobs N` runs N mutants at once; `--max-mutants N` keeps N, spread over the functions; `--json` gives every mutant with its verdict. The exit code is 1 when a mutant survived or was not run.
- Measured on the same copy of the 1,026-test suite: one changed function reached by 105 tests, 13 mutants with `--jobs 4`: 11 killed, 2 survived (the bounds of a `max(-1.0).min(1.0)` no test reaches), 159 s.

#### 17.3.3 A Stand-in Web Server in Tests (`net.fake`)

Code that talks to an LLM provider or a web API is tested without the network: `net.fake(routes)` answers every HTTP request of `zyth.net` (`get`, `post`, `put`, `delete`, `request`, `fetch`, with `on_line:` given the reply's lines) and of the AI deciders and agents (`ai.cloud(...)` of every provider, `zyth.agent`) with the first route that matches, until the test ends.

```zyth
@test
fn ask_retries_after_a_429() {
    let fake = net.fake([
        { host: "api.anthropic.com", path: "/v1/messages", status: 429, headers: { "retry-after": "1" }, times: 1 },
        { host: "api.anthropic.com", path: "/v1/messages", json: { content: [{ type: "text", text: "hello" }] } },
    ])
    assert_eq(ask("hi?"), "hello")
    assert_eq(fake.count(), 2)
    assert_eq(fake.calls()[1]["json"]["messages"][0]["content"], "hi?")
}
```

- **Matching** (all given keys must match): `method:`; `host:` (the host or a subdomain of it; `"*.x.com"`, `"*"`); `path:` (exact, or a prefix ending in `*`; the query is not part of it); `url:` (the whole address without its fragment, or a prefix ending in `*`); `body_has:` (text in the body); `json_has:` (fields the JSON body must have, nested maps compared field by field). `times: n` uses a route n times only, then the next matching route answers.
- **Replies:** `status:` (default 200), `json:` or `body:` (text or bytes), `headers:`; `fail: "cut"` (the connection closes without an answer), `"timeout"` (no answer in time), `"refused"` (nothing listens); `delay:` seconds (longer than the request's `timeout:`, it times out after that timeout); `reply: fn(req) { ... }` computes the reply from the request (a map like a route's reply part, text, a `net.response(...)`, or `()` for 204; for `zyth.net` calls only, since deciders give no place to run Zyth code). Failures are what the network gives: an `Err` from `net.fetch`, E0901 elsewhere, a decision error for a decider.
- **The handle:** `calls()` is every request in order as `{ method, url, host, path, query, headers, body, json }` (header names in lower case); `count()`, `last()` (an optional), `unmatched()`, `add(route)`, `stop()`.
- A request no route matches stops the test with E0950 (also inside `net.fetch`, so it cannot pass for a network error), naming the request and the routes. `net.fake` works only under `zyth test` (E0950 elsewhere), and the test runner removes the fake after each test. A faked request never reaches the network, so `--deny net` (Section 15.6) and `[permissions]` do not refuse it. Redirects are not followed from fake replies.

#### 17.3.4 Browser Tests (`zyth.web.test`)

Implemented 2026-12-01 (STATUS item 95). `zyth.web.test` drives Chrome or Chromium over the Chrome DevTools Protocol from Zyth's own code: no Node, Playwright or WebDriver.

```zyth
use zyth.web.test.{browser}

@test
fn the_counter_counts() {
    let b = browser()                                     // headless, its own empty profile
    let page = b.mount("counter.zyth", "Counter", props: { label: "Clicks" })
    page.click("button")
    page.wait("h1", text: "Clicks: 1")
    assert_eq(page.text("p"), "double: 2")
    page.screenshot("shots/counter.png")
}
```

- `browser(chrome:, width: 1280, height: 800, timeout: 15)` starts the browser: `chrome:` or `ZYTH_CHROME`, else chrome-headless-shell, chromium, google-chrome, chrome or msedge on the PATH, else the newest one Playwright downloaded (its cache folder; the headless shell first), else the usual install places on macOS and Windows; `chrome_path()` says which (`None`: none). No browser is E0690, and `zyth test` reports such a test as skipped. As root (containers) the browser starts without its sandbox (also with `ZYTH_CHROME_NO_SANDBOX`).
- `b.open(url)` (waits for the load event), `b.open_html(html)`, `b.mount(file, component, props: {...}, minify: false)` (builds the `zyth.web.ui` file with `zyth build --target npm-jsx`, with the shared runtime package when it has a WebAssembly half, serves it on 127.0.0.1 and mounts the component in `<div id="app">`), `b.serve(dir)` (a folder served on 127.0.0.1 while the browser runs: its URL), `b.close()`; `b.version`.
- A page: `click`, `dblclick`, `hover` (real mouse events at the element's centre, scrolled into view), `type(sel, text)` (key events per character), `fill(sel, text)` (empties it first), `press("Enter", selector:)` (`Control+a`, `Shift+Tab`, arrows, ...), `select(sel, value_or_text)`, `goto`, `reload`, `text(sel)` (what is shown: `innerText`), `texts(sel)`, `html(sel)`, `value(sel)`, `attr(sel, name) -> ?str`, `count(sel)`, `exists(sel)`, `visible(sel)`, `wait(sel, text:, gone: true)`, `wait_for(js)` (until truthy; promises are awaited), `eval(js)` (the value as Zyth data; a throw is E0692), `screenshot(path, selector:, full: true)` (PNG; without a path the bytes), `size(w, h)`, `close()`; `page.url`, `page.title`, `page.errors` (exceptions and `console.error` lines), `page.console`.
- Frames: a selector with `>>` looks inside a frame of the same origin (`page.click("#pay >> button")`, `"#a >> #b >> p"` two frames deep); clicks land at the element's place in the whole page. Frames of another origin are not reached.
- Files: `page.upload(sel, path_or_paths)` gives an `<input type=file>` those files as if a person picked them (`change` and `input` fire; reading needs the files permission).
- Requests: `page.route(pattern, body, status: 200, content_type:, headers: {...}, abort: false)` answers requests whose URL matches `pattern` (`*` any text, `?` one character) from the test (a map body is sent as JSON; `abort: true` makes the request fail as a lost connection does); the last route given for a URL wins; `page.unroute(pattern)`; `page.requests` lists the requests routes answered (`"GET http://..."`).
- Saved screenshots: `page.expect_screenshot(path, selector:, full:, max_diff: 0.0, threshold: 16)` compares the page (or one element) with the PNG at `path`. With no file there, or with `ZYTH_UPDATE_SCREENSHOTS=1`, it saves this one and goes on. A pixel differs when a channel differs by more than `threshold` (0-255); more than `max_diff` of the pixels differing (a fraction), or another size, is E0691 naming how many, with `NAME.actual.png` and `NAME.diff.png` (differences in red) written beside the saved one. Gives the fraction that differed.
- Actions wait for their element up to `timeout:` seconds (5); a wait polls every 20 ms. A failure (E0691) says what was asked and what the page showed (`page.wait("#t", text: "Goodbye"): after 0.3 s its text is "Hello"`).
- Under `zyth test` a browser lives until its test ends; when a test fails, each page it had open is saved as a PNG in the temporary folder (`zyth-test-shots/`) and the path is printed under the failure. Browsers still running when a program exits (even by `exit()`) are ended.
- Checked (crates/zyth-cli/tests/web_ship.rs, tests/web/ship/browser_test.zyth) with Chromium 151's headless shell: a component mounted and clicked, a page served by zyth.net typed into (keys, Enter, Control+A, Backspace, a select), element screenshots, page errors kept, a failing test's message and screenshot, and the skip without a browser; files picked, frames two deep, requests answered and failed by routes, and screenshots compared with saved ones (a 20-pixel-wider box: 1,200 of 60,000 pixels differ). Not done: Firefox and WebKit (Firefox no longer speaks the DevTools protocol: it needs WebDriver BiDi), frames of another origin.

### 17.4 Profiler

```bash
$ zyth profile train.zyth --steps 100
```

Reports time per operation (CPU and GPU), host↔device transfers, GPU dispatch counts, and a GPU memory timeline. Output is viewable in the terminal or exported to the Chrome trace format (`--trace out.json`).

The profiler also gives **suggestions**, ranked by estimated time saved:

```
Top suggestions (estimated savings per step):
  1. host↔device copy every step          train.zyth:30   ~41 ms
     `batch.to(gpu)` runs inside the loop on data already on the GPU; remove it
  2. matmul is memory-bound               model.zyth:12   ~18 ms
     inputs are f32; @mixed_precision(compute: bf16) would halve memory traffic
  3. 212 small GPU dispatches per step    model.zyth:20-34
     ops are not being fused because `.item()` at line 27 forces execution; move it after the loop
```

Suggestions are heuristics, labeled as estimates, and never applied automatically.

### 17.5 Built-In Experiment Tracking

Every `zyth run` records a run locally in `.zyth/runs/`: the config, git commit, dependency lockfile hash, hardware, logged metrics, and loss curves.

```zyth
track("loss", loss, step: step)        // one call records a metric
```

```bash
$ zyth runs                    # list runs
$ zyth runs show 15            # metrics, config, charts in the terminal
$ zyth runs compare 12 15      # diff configs and overlay curves
$ zyth runs ui                 # local web dashboard
```

Runs are stored only on your machine. Nothing is uploaded unless you explicitly export it.

**Data versioning:** each run also records a content hash of every dataset file it read (via `zyth.data` and `zyth.fs`), plus the source of remote data (URL or Hub revision). `zyth runs compare` flags when two runs used different data, so "the model got worse" can be traced to a data change instead of a code change. Large files are hashed once and cached by path, size, and modification time.

### 17.6 Toolchain Speed Targets

Fast feedback is a design goal, measured and tracked in CI:

| Operation | Target |
|---|---|
| REPL input → result (type + shape check included) | < 100 ms |
| `zyth check` on a 10,000-line project, incremental | < 1 s |
| Interpreter startup | < 50 ms |

The type checker is incremental (query-based, e.g. the `salsa` crate), so editing one function only rechecks what depends on it.

### 17.7 Memory Report (`zyth.runtime.memory()`, `zyth run --memory-report`)

```zyth
use zyth.runtime
let m = runtime.memory()
print(m["in_use"], m["peak"], m["by_module"], m["largest"][0])
// {bytes: 2412032, type: "list of 20000", at: "mneme.facts", declared: Some("mneme.zyth:4"), made: None}
```

`runtime.memory()` measures, when it is called, what the program holds; `zyth run --memory-report f.zyth` prints the same at the program's end on standard error (built programs: `ZYTH_MEMORY=report`). The map has:
- `in_use` and `peak`: the process's resident size now and the highest it reached (Linux: `/proc/self/statm` and `VmHWM`, the numbers the kernel's out-of-memory killer looks at; macOS and Windows: mimalloc's). `heap` and `heap_peak`: what mimalloc holds and the most it held (on Linux mimalloc estimates them from the memory it reserved). Each is `None` where unknown.
- `by_module`: the bytes reached from each file's top-level variables (the main file by its name without `.zyth`, modules by their `use` path), from a walk that measures every value with what it holds: text by its length, lists and tuples by their capacity, maps by their entries and index, structs and enum values by their fields, tensors by their elements (`numel × size of the dtype`, on any device). A value reached from two places is counted once, at the first (files in the order they started). Functions, natives (databases, servers) and modules count only their own small part. `reached` is the total; `other` is `in_use - reached` (the runtime itself, values only held by running functions and tasks, caches, freed memory the allocator keeps).
- `by_type`: bytes by type (`str`, `list`, `map`, `set`, `tuple`, `tensor`, `function`, a struct's or enum's name, a native type), each value counting only itself.
- `largest`: the 10 largest values (1 KiB or more) with what they hold, as `{bytes, type, at, declared, made}`: `at` is where the value is held (`mneme.facts`, `mneme.cache["k"][3]`, `state.recall.items`), `declared` the line of the top-level `let`/`var` holding it.
- `made` and `big_blocks` (a zyth built with `--features memory-sites`, with tracking on: `--memory-report` or `ZYTH_MEMORY=1` from the start): every block of 64 KiB or more remembers the Zyth line that was running when it was made (for a list, its last growth); `made` is that line for a largest value, and `big_blocks` lists the live big blocks by the line that made them (`{bytes, blocks, made}`). Code compiled with `--aot` notes no lines.
- `tracking`: whether those lines are being noted.

Cost. Nothing is counted while the program runs: the default `zyth` and the built-program runtimes use mimalloc as before (cachegrind on `bench/baseline`: within 0.1% of the instructions without the report). The walk takes time when asked: 1.4 ms for the 20,000 values of `tests/app/runtime/memory.zyth`, 0.28 s for 1 million strings and 100,000 small maps (113 MB reached, about 200 ns a value, i9-9900K), while the program keeps running (values changed during the walk may be counted as they were or as they are). With `--features memory-sites`, each allocation is checked (1 to 5% more instructions on `bench/baseline`, measured with cachegrind), which is why it is a build option. To see memory over time, call `runtime.memory()` from a task (for example every minute in a `task.detach` loop) and keep the numbers.

### 17.8 Counters and Timers (`zyth.metrics`)

```zyth
metrics.count("thoughts")                   // +1 (metrics.count("thoughts", 5): +5)
metrics.add("dollars", 0.012)               // + any number
let found = metrics.time("recall") { mneme.recall(q) }   // the block's value; its time is kept
let s = metrics.snapshot()                  // {counters: {...}, timers: {...}, uptime: seconds}
server(port: 8080, background: true) { app -> app.metrics() }   // GET /metrics
```

`metrics` is a prelude name (also `use zyth.metrics`). The counters and timers live in the running program; every task and server handler adds to the same ones. A counter stays an `int` while only whole numbers are added to it (`count` takes whole numbers, `add` any number). `metrics.time(name) { ... }` runs the block, gives its value (or its failure, after recording it), and keeps for the timer its count, errors (a failure or an `Err` result), total, smallest, largest and last time in seconds, and its latest 1,024 times, of which `p50`, `p90` and `p99` are computed (nearest rank). `metrics.snapshot()` gives `{counters: {name: n}, timers: {name: {count, errors, total, mean, min, max, last, p50, p90, p99}}, uptime}`; `metrics.prometheus()` the same as Prometheus text.

`app.metrics()` (or `app.metrics("/path")`) adds a route to a `zyth.net` server: `GET /metrics` answers in the Prometheus text format 0.0.4 (counters as `NAME_total`, timers as summaries `NAME_seconds` with quantiles 0.5, 0.9 and 0.99 of the recent times plus `NAME_errors_total`, and `zyth_uptime_seconds`), and `?format=json` gives the snapshot as JSON. In the Prometheus text, characters of a name other than letters, digits, `_` and `:` become `_`; each metric has a HELP line. The server's own request counts and durations come after the program's (Section 19.6.3). The route is added only when asked (the numbers may say things about the program); put it behind `app.use(auth.bearer(...))` when the server is reachable from outside. Checked: the text is read by `prometheus_client` 0.21.1's own parser. Not done: labels, histograms with buckets, gauges (a value that goes down).

### 17.9 Swapping a Module Without a Restart (`runtime.reload`)

```zyth
use zyth.runtime
match runtime.reload("mind.thinking") {
    Ok(r) => print("swapped", r["functions"], "kept", r["kept"], "added", r["added"]),
    Err(why) => print("not swapped:", why),      // the program goes on with the old code
}
```

`runtime.reload(path)` (implemented 2026-12-01, first step) reads the file of a module the program loaded with `use` (by the path the `use` names) again and puts the new code into the running program, keeping the module's state. It is all or nothing: nothing changes, and the result is `Err` saying why and what to write, unless
- the new text parses and `zyth check` finds no error in it;
- every top-level `let`/`var` the module keeps still fits: its current value matches the new declared type (`i64`, `str`, `T[]`, `?T`, `map<..>`, the module's own structs and enums, ...) or, without a declared type, the kind of the new initial value (a list for `[]`, a map for `{}`, text for `""`, a number, a bool, a struct for `P { .. }`);
- every `pub` function and type of the old module is still there (other code may call it);
- a struct whose fields, or an enum whose variants, changed has no values in the program's state (the top-level variables of every module and what they hold).

Then, in the module's own scope: functions, types, impls, `use`s and constants are defined again; kept variables keep their values (their initial values are not computed again; a `let` that became a `var` can now change); new variables are computed; the module's other top-level statements (a `print`, a call) do not run again. A struct or enum with the same fields keeps its type, so old values get the new methods. Every top-level name in any module that was bound to the module or one of its functions (`use mind.thinking`, `use mind.thinking.{think}`) is bound to the new one. Calls that started before the swap finish with the old code; calls after it, also those in the loops of running tasks that call the module's functions by name, run the new code. The result map has `module`, `file`, `functions`, `kept`, `added`, `types` and `rebound` (the names bound again, as `module.name`). Reloading a standard module, or one the program did not load, is an `Err`. The effect is `files`.

Not done yet: function values kept elsewhere (in a list, a map, a struct field, a closure's local, a server route given a function value) keep the old code; modules that `use` the reloaded one are not checked again against its new signatures (a `pub` function whose parameters changed is accepted, and old callers may then fail when they call it); a struct with a new field, or an enum with a new variant, is refused while values of it exist (there is no conversion function yet); in a built program (`zyth build`) the runtime has no checker, so the `zyth check` step is skipped, and the module's file must exist on disk under the program's root; each reload keeps the new text in memory (for error messages), so a program reloading a module thousands of times grows by that text each time. Checked: tests/app/runtime/reload.zyth and reload_kinds.zyth (golden tests in crates/zyth-cli/tests/app_runtime.rs).


### 17.10 Plugins and Type Information (`runtime.load`, `type_info`)

```zyth
use zyth.runtime

trait Greeter {
    fn greet(self, who: str) -> str
    fn loud(self, who: str) -> str = self.greet(who).upper()
}

fn main() {
    let g = runtime.load("plugins/hello.zyth", as: Greeter, allow: ["fs:read:./data"])?
    print(g.greet("Ann"), g.loud("Bo"))
}
```

```zyth
// plugins/hello.zyth: the program's trait is given to it, so it has no `use` for it
struct Hello {
    greeting: str
}
impl Greeter for Hello {
    fn greet(self, who: str) -> str = self.greeting + ", " + who
}
pub fn plugin() -> Hello = Hello { greeting: "hello" }
```

**Plugins** (implemented 2026-12-08). `runtime.load(path, as: Trait, allow: [...])` reads a `.zyth` file the program does not `use`, and gives `Result<T, str>`: `Ok` with the value its `pub fn plugin()` makes, or `Err` saying why it was not loaded. It is loaded only when all of this holds:
- the file parses, and `zyth check` finds no error in it, checked with the program's trait in scope as the program has it (a plugin that declares its own trait of that name is refused);
- it has a `pub fn plugin()` taking no arguments;
- the value `plugin()` gives is a struct or enum with `impl Trait for ...` and every method the trait requires.

The plugin's code (its top-level statements, `plugin()` and every method later called on its value, from any task) runs within its own rights: `allow:` takes the capabilities of a dependency's `allow` list in zyth.toml (§15.2: `net`, `net:host`, `fs:read:./folder`, `fs:write:...`, `subprocess`, `gpu`, `ffi`); without it a plugin may only compute. Doing more is E0237 where the plugin tries, naming what to add. Code of the program called from a plugin (a function value the program gave it) keeps the program's rights. Reading the plugin file is the `files` effect of the caller. Each call loads the file again (a new value; the old one keeps working). `as:` must name a trait (E0201 otherwise; leaving it out is E0204). In the checker a plugin's value is of unknown type, as any trait-typed value is: its methods are checked when they run.

**Type information** (implemented 2026-12-08). `type_info(T)` takes a struct, enum, model or trait by its name (a type, not a value: `type_info(3)` is E0201) and gives a record the checker types:

| Field | What |
|---|---|
| `name`, `kind` | the type's name; `"struct"`, `"enum"`, `"model"` or `"trait"` |
| `fields` | `{name, type, optional, annotations}` for each field in order: `type` as written (`?i64`, `map<str, any>`), `optional` when the field is `?T` or has a default, `annotations` the user-defined annotations on it (`{name, args}`, as `annotated` gives them, §11.3) |
| `variants` | `{name, fields, types}` for each enum variant (a position number for an unnamed field) |
| `methods` | the method names (for a trait, the methods it declares) |
| `traits` | the traits the type implements |

So serializers, form builders and table mappers can be ordinary Zyth code. It only reads what the program declared.

**Not provided, by decision** (2026-12-08): calling a method or function by a name made while the program runs, reading or writing private fields, and making types while the program runs. Each would hide calls from `zyth check`, make `uses` clauses untrue, and stop `--aot` from inlining and removing unused code. Checked: tests/app/plugins (golden tests in crates/zyth-cli/tests/app_plugins.rs: a plugin used through its trait with a default method, a plugin with a check error refused, a missing file, a plugin refused a file read and then allowed it, `type_info` of a struct with an annotated field, an enum and a trait, `--aot`, and the misuses the checker reports). Not done: a plugin's own `use` of the program's modules is checked from the plugin file's folder, which may differ from where the program finds them; a built program (`zyth build`) has no checker, so the check step is skipped there.

---

## 18. Stability & Editions

Mojo spent three years breaking users' code before reaching 1.0. Zyth makes its stability promise explicit from the start.

- **Before 1.0:** breaking changes are allowed, but each release ships migration notes and `zyth migrate` applies the changes automatically where possible.
- **From 1.0:** Rust-style **editions**. Each project declares an edition (`edition = "2028"` in `zyth.toml`). Code written for an old edition keeps compiling forever, and editions interoperate, so a 2028-edition project can use a 2030-edition library.
- **Standard library:** semantic versioning. Stable APIs are marked; experimental APIs live under `zyth.experimental` and are excluded from the promise.
- **Model files:** the `.zyth.model` format is versioned, and newer Zyth versions always read older files.

---

## 19. Standard Library

Everything below is ordinary Zyth code. Libraries can evolve faster than the language.

| Module | Contents |
|---|---|
| prelude | tensor, scalars, `print`, `inspect`, `grad`, common NN functions |
| `zyth.nn` | Linear, Conv1d/2d, Embedding, LayerNorm, RMSNorm, Dropout, MultiHeadAttention, TransformerBlock, Transformer, LSTM/GRU |
| `zyth.nn.arch` | GPT-2, Llama, BERT, ViT, Whisper, Qwen35 (Qwen3.5 dense: Gated DeltaNet and gated attention) |
| `zyth.optim` | SGD, Adam, AdamW, Lion; LR schedules; gradient clipping; quantization (int8/int4) |
| `zyth.data` | `stream`, batching, shuffling, `text` tokenizers (BPE, SentencePiece), CSV/JSONL/Parquet readers |
| `zyth.train` | `fit` loop, checkpointing, mixed precision, LoRA, **SFT, DPO, GRPO**, distillation |
| `zyth.media` | `image`, `audio`, `video` types; decode/encode; resize, crop, spectrogram, mel features. Implemented: `media.image(path)` (PNG, JPEG; also the file's bytes, a list or a u8 tensor) with `width`, `height`, `channels`, `resize`, `crop`, `gray`, `rgb`, `flip`, `pixel`, `tensor()` (`[H, W, C]` or `layout: "chw"`, 0..1), `save` (PNG); `media.image_from(t)`; `media.audio(path)` (WAV) with `rate`, `channels`, `frames`, `duration`, `mono`, `resample`, `slice`, `tensor()` (`[C, N]`), `save` (16-bit WAV); `media.audio_from(t, rate:)`; `media.spectrogram`, `media.mel`, `media.log_mel` (Whisper's features); `media.video_frames(path, fps:, width:, height:)` through ffmpeg; `media.video(path, fps: 2, width:, height:, max:)` (ffmpeg) and `media.video_from(images, fps: 2)` give a video with `frames`, `fps`, `duration`, `width`, `height`, which Qwen3.5 models watch (`say(video:)`, `decide ... from v`) |
| `zyth.ai` | Text generation (sampling, KV cache), embeddings, vector index, RAG helpers, eval harness |
| `zyth.net` | HTTP client and server, WebSocket (and live records in a compact binary format, `zyth.net.pack`, Section 19.2), model serving, cookies and signed sessions, security headers, CORS, rate limits, request logs, sign-in with OAuth 2/OpenID Connect, passkeys and JWTs (`zyth.net.auth`) (implemented; Sections 19.2, 19.6, 19.6.1-19.6.3) |
| `zyth.trace`, `zyth.api` | OpenTelemetry traces sent as OTLP/HTTP; `@api` functions served as routes and described as OpenAPI 3.1, typed TypeScript and Zyth clients (implemented; Sections 19.6.3, 19.6.4) |
| `zyth.db`, `zyth.template` | SQLite (built in), a PostgreSQL client, migrations; HTML templates escaped by default (implemented; Section 19.6) |
| `zyth.dist` | Processes that train together on one or many machines (Section 19.4): `rank`, `world`, `all_reduce`, `average`, `broadcast`, `barrier`, `part`, `share_dir`; federated averaging (`dist.fedavg(models, weights:)`) |
| `zyth.check` | What the checker tells libraries (Section 11.5): `@lint(calls:)` library warnings given a `Call`, `@fields_used` parameters |
| `zyth.inject` | Components wired together (Section 19.5): `@component` on functions (they provide what they return) and structs (their fields are filled in), `container(replace:)`, `.get(Type)`, `.call(handler)`, `.request()`, `.explain()` |
| `zyth.web` | DOM, canvas, camera, microphone (web target) |
| `zyth.math` | linalg, stats, random, fft |
| `zyth.fs`, `zyth.json`, `zyth.time` | Files (`fs.read_bytes(path, offset:, length:)` reads only part of a file; `fs.write`/`fs.append` take text, a list of bytes or a tensor, written as its elements' raw little-endian bytes in its own dtype, row-major: a u8 tensor gives its bytes, an f32 tensor 4 bytes a value), JSON, time; `time.resolve` and `time.find_dates`: English relative dates to real dates in a time zone (Section 19.22) |
| `zyth.datetime` | Python's `date`, `datetime`, `timedelta` and `timezone` (UTC and fixed offsets): ISO 8601, `strftime`/`strptime`, arithmetic, Unix times (Section 19.24) |
| `re` (`zyth.re`) | Regular expressions with Python's names and syntax, in the prelude: `search`, `match`, `fullmatch`, `findall`, `finditer`, `sub`, `split`, `compile`; no look-around or backreferences (Section 19.23) |
| `zyth.vec` | Sentence embeddings on the CPU (BERT, RoBERTa, XLM-RoBERTa and ModernBERT models, BAAI/bge-small-en-v1.5 by default, int8 or f32) and a memory-mapped int8 or 1-bit vector index with SIMD top-k, candidate re-scoring, file locks and a write-ahead log (Sections 19.19, 19.20) |
| `zyth.hrr` | HRR, FHRR, quantized-phase FHRR and HyPack bit planes (bind, unbind, bundle, similarity, cleanup memory, resonator networks) and modern Hopfield retrieval on CPU tensors (Section 19.21) |
| `zyth.term` | A terminal interface that stays in the scrollback (or, with `screen: true`, takes the whole screen: header, side panel, the line editor in a box, scrolling): footer, working line, line editor, `pick`, Ctrl-C that stops a job |
| `zyth.process` | Other programs: `run`, `which`, `env`, `os`, `cwd`, `pid`; `pty`, a program on a pseudo-terminal of its own (Section 19.11) |
| `zyth.curses` | Full-screen terminal programs: the ncurses API with its panel, menu and form libraries, soft labels and Python's `textpad` (Section 19.7) |
| `zyth.tui` | Widgets, layout and themes for terminal programs, and `tui.run`, an app framework of state, messages and a view function (Section 19.12) |
| `zyth.crypto` | SHA-256/384/512, HMAC, Ed25519, ECDSA on secp256k1, Argon2id password hashing, random bytes from the operating system, constant-time comparison (Sections 19.13, 19.6.2) |
| `zyth.email` | SMTP sending (STARTTLS, TLS, sign-in, attachments), IMAP reading (folders, search, fetch, flags, IDLE), MIME messages (Section 19.14) |
| `zyth.ssh` | An SSH client: commands, a shell, SFTP, key sign-in, host keys checked against known_hosts (Section 19.15) |
| `zyth.s3` | A client for S3-compatible object storage (AWS S3, OVH, MinIO, R2): objects, lists, multipart uploads, streams, ranges, presigned addresses, SigV4 (Section 19.17) |
| `zyth.zstd` | Zstandard compression in memory, file to file and as streams that feed `zyth.s3` uploads (Section 19.18) |
| `zyth.gzip`, `zyth.bzip2` | gzip, zlib, raw deflate and bzip2, whole or a piece at a time, in every runtime including the browser's (Section 19.29) |
| `nexrad` (packages/nexrad) | NEXRAD Level II radar volumes and real-time chunks into tensors; sweeps gridded into a 3D box on the GPU or the CPU (Section 19.30) |

### 19.1 Training Methods as Library Calls

```zyth
use zyth.train.{sft, dpo, lora}

let base  = hub.load("meta-llama/Llama-3.2-1B")
let tuned = sft(base,
    data: jsonl("instructions.jsonl", prompt: "instruction", response: "output"),
    adapter: lora(rank: 16, targets: [q_proj, v_proj]),
    lr: 2e-5, epochs: 3)

let aligned = dpo(tuned, reference: base,
    data: jsonl("prefs.jsonl", prompt: "q", chosen: "good", rejected: "bad"),
    beta: 0.1)

aligned.save("aligned.zyth.model")
```

### 19.2 Serving

```zyth
use zyth.net.{server}

let model = Classifier.load("classifier.zyth.model")?

server(port: 8080) { app ->
    app.get("/health") { _ -> { status: "ok" } }
    app.post("/predict") { req ->
        let x = tensor.from(req.json()["pixels"])
        { class: model.forward(x).argmax() }
    }
}
```

`zyth.net.server` has no authentication by default. Add `app.use(auth.bearer(...))` or put it behind a gateway before exposing it.

What `zyth.net` has (implemented): `net.get/post/put/delete(url, headers:, body:, json:, timeout:)` and `net.request(method, url, ...)` give a response (`status`, `ok`, `headers`, `url`; `text()`, `json()`, `bytes()`), following redirects; `server(port:, host: "127.0.0.1", requests:, background:) { app -> ... }` with `app.get/post/put/delete/patch/any(path) { req -> ... }` (`:name` and `*rest` path parameters; `req.method`, `path`, `query`, `params`, `headers`, `body`, `json()`, `form()`, `header(name)`), `app.use(auth.bearer(token))` or `app.use { req -> ... }` (a non-`()` result answers instead of the route), `app.ws(path) { ws -> ... }`, and `net.response(status:, body:, json:, html:, headers:, content_type:, cookies:, session:)`; `net.websocket(url)` (`send`, `recv() -> ?str`, `close`). `redirects: false` on a request gives a 3xx answer itself; `r.json(type: T)` checks the JSON against a type and gives a value of it (Section 19.6.4). HTTP/1.1 connections are kept open (several requests on one, also sent at once) and closed for HTTP/1.0 or `Connection: close`; replies carry `Date`. Each connection has its own interpreter. On Linux, macOS and Windows it runs as a coroutine (a stack of its own) on one of the server's event loops, one per core (`ZYTH_NET_LOOPS` sets how many), which wait for all their sockets at once with epoll (kqueue on macOS; on Windows an I/O completion port with an AFD poll per socket, implemented 2026-12-21, STATUS item 161): a handler is still straight code (`ws.recv()` waits for the next message), but waiting for its socket costs a switch of stacks, not a thread (implemented 2026-12-09, STATUS item 159a). A coroutine never moves to another thread. Code that may block in another way (a channel, a lock, a database query, `go` tasks joined) runs on a helper thread while the coroutine waits, so the loop goes on; `sleep` waits on the loop's timers; a handler that computes for more than 10 ms without stopping lets the loop's other connections run at its next loop turn or call. A call into native code that blocks without saying so (a C library through `ffi`, for instance) still holds up its loop. `io: "threads"` on `server` (or `ZYTH_NET_IO=threads`) gives each connection a task on the pool `go` uses instead, as before; that is how the browser runtime always serves; `io: "loop"` asks for the loops and is an error where there are none; `io: "auto"` is the default. On Linux the loops can use io_uring instead of epoll (implemented 2026-12-23, STATUS item 159b): `io: "uring"` (or `ZYTH_NET_IO=uring`) asks for it, `io: "epoll"` (or `ZYTH_NET_IO=epoll`) for epoll; one set of loops serves the whole process, so the first server that makes them decides. A loop with a ring hands the kernel a receive into the connection's buffer when its socket is empty (and a write when the socket is full) and waits for all of them in one `io_uring_enter` per turn. Where the kernel refuses io_uring (Docker's default seccomp profile, `kernel.io_uring_disabled`, kernels before 5.11) the loops use epoll, saying so on stderr when io_uring was asked for. `net.io()` gives `{kind:, loops:, note:}`: `kind` is `"uring"`, `"epoll"`, `"kqueue"`, `"iocp"` or `"threads"`, `note` why io_uring is not used, or `()`. The default stays epoll (bench/websocket/README.md, "io_uring"). Handlers that are named functions (`app.get("/json", hello)`) are compiled to native code by `zyth build --release`; closures written in the block run in the interpreter. A handler's map, list or number is sent as JSON, text as `text/plain`, `()` as 204; an error is a 500 with `{"error": message}`. The server listens on 127.0.0.1 unless `host:` says otherwise, and needs the `net:listen:<port>` permission (or `net`) when `[permissions]` is set. Bodies can also be read and written piece by piece (`stream: true`, `net.stream`, `net.events`; see "Streaming bodies" below).

**HTTPS, HTTP/2 and HTTP/3** (implemented 2026-11-17; HTTP/3 2026-12-21). `tls:` makes the server answer over TLS 1.2 and 1.3 (rustls):

```zyth
// certificate files (PEM; read again when they change, so a renewal needs no restart)
server(port: 443, host: "0.0.0.0", redirect: 80, tls: { cert: "cert.pem", key: "key.pem" }) { app -> ... }

// or a certificate from Let's Encrypt, got and renewed by the server itself
server(port: 443, host: "0.0.0.0", redirect: 80, tls: { domains: ["example.com", "www.example.com"], email: "you@example.com" }) { app -> ... }
```

- **Automatic certificates** use ACME (RFC 8555) with the tls-alpn-01 check (RFC 8737): the CA connects to the TLS port itself, so the server must be reachable on port 443 of every name in `domains` (DNS pointing at it). The account key, certificate and key are kept in `dir:` (default `certs`, keys readable by the owner only) and used again on the next start; a certificate is renewed two thirds into its life (30 days before the end of Let's Encrypt's 90), retried hourly after a failure, and swapped in without dropping connections. `acme:` names another ACME server's directory URL (default Let's Encrypt's production server; its staging server is `https://acme-staging-v02.api.letsencrypt.org/directory`). In a project with `[permissions]` the server needs `net:` for the ACME server's host. The server waits for its first certificate before `server(...)` returns (background) or serves; a failure is an error naming the CA's reason.
- **`redirect: 80`** also listens on that port and answers every plain-HTTP request with a 308 to the same address over HTTPS.
- **HTTP/2** (RFC 9113, HPACK RFC 7541, Zyth's own implementation) is offered by ALPN on TLS connections (`h2`, then `http/1.1`), and taken on plain connections that start with HTTP/2's preface (prior knowledge, as `curl --http2-prior-knowledge` does); `http2: false` turns it off. Streams of one connection are read as they come, with flow control both ways; each request runs its handler once its last frame has arrived, one at a time per connection, and replies are sent as the client's windows allow. A route with `stream: true`, a streamed reply and a WebSocket each get a task of their own beside the connection's reader instead ("Streaming bodies" below), so they never hold up the connection's other streams. No server push. WebSockets come over HTTP/2 by the extended CONNECT of RFC 8441 (below); a plain GET with `Upgrade` over HTTP/2 answers 400, since HTTP/2 has no upgrade.
- **HTTP/3** (RFC 9114 over QUIC, RFC 9000; implemented 2026-12-21, STATUS item 85): `http3: true` on a server with `tls:` also serves HTTP/3 on the same port number over UDP, with the same handlers, middleware, streamed bodies (`stream: true`, `net.stream`, `net.events`) and certificates (files or ACME; the QUIC handshake is TLS 1.3 with ALPN `h3`); its HTTP/1.1 and HTTP/2 replies say so with `Alt-Svc: h3=":PORT"; ma=86400` (RFC 7838), which browsers follow. `http3: true` without `tls:` is an error (E0204): QUIC is always encrypted. The QUIC transport is quinn-proto 0.11.19 (a state machine without I/O of its own; its TLS is the server's rustls); HTTP/3 framing and QPACK (RFC 9204) are Zyth's own, QPACK with its static table and literals only (the server allows the client no dynamic table, which RFC 9204 permits). One thread per server owns the UDP socket and every QUIC connection; each request runs as a task of its own once its headers (and, unless its route streams the body, its whole body, up to 64 MiB) have come, so a connection's requests run side by side (up to 100 streams at once per connection); replies go out as QUIC's flow control allows, and a handler with more than 1 MiB unsent waits for the client. `srv.stop()` closes HTTP/3 connections with `H3_NO_ERROR`. **WebSockets over HTTP/3** (RFC 9220, implemented 2026-12-22): the server's SETTINGS carry `SETTINGS_ENABLE_CONNECT_PROTOCOL`; an extended CONNECT with `:protocol websocket` to an `app.ws` route opens the WebSocket on that QUIC stream with the handler unchanged (routes and middleware see a GET; `ws.version` is `"3"`; pub/sub, permessage-deflate, keep-alive, `recv(timeout:)` and the request's details as over HTTP/1.1 and HTTP/2); to another path it gets 404, a plain GET to a WebSocket route 400, a CONNECT without `:protocol websocket` a stream error. Not over HTTP/3: other `CONNECT`s, server push, 0-RTT, the QPACK dynamic table.
- Requests say how they came: `req.secure` (TLS) and `req.version` (`"1.1"`, `"1.0"`, `"2"` or `"3"`). Session cookies set over TLS are marked `Secure`.
- Checked: h2spec 2.0 passes all 145 of its cases over TLS and over plain TCP; curl and Chromium use HTTP/2 over TLS (a 300 KB request body through flow control); Zyth's own HTTPS client and `curl --http2-prior-knowledge` against a plain port; certificates from Pebble (Let's Encrypt's test CA) by tls-alpn-01 for two names, kept, used again and renewed. Throughput with TLS (keep-alive, 64 connections, GET /json, server on 4 threads of an i9-9900K, loopback): Zyth built 241k requests/s against 277k without TLS; Go net/http 157k against 183k. HTTP/3 (crates/zyth-cli/tests/web_h3.rs, tests/web/http3, each with `io: "threads"` and `io: "loop"`): Python's aioquic 1.10.0 as an independent client sends 200 requests at once on one connection, downloads 16 MiB, echoes 3 MB, uploads 8 MiB to a handler that counts it as it comes, streams both ways and reads server-sent events; headless Chromium (QUIC forced for the origin) loads a page and 20 fetches at once over `h3`, 4 MiB down, 3 MiB up, events, HEAD, an 8 MiB reply read in pieces, and without forcing comes over HTTP/2 and gets the `Alt-Svc` header; curl over HTTP/1.1 and HTTP/2 sees `Alt-Svc`. The same aioquic client against the Windows build (both modes) gives the same answers. Not done: OCSP stapling.

**Several certificates, wildcard certificates, client certificates** (implemented 2026-12-12). One server can hold a certificate per host name, get wildcard certificates through the DNS check, and ask clients for certificates:

```zyth
server(port: 443, host: "0.0.0.0", tls: {
    email: "you@example.com",
    certs: [
        { cert: "shop.pem", key: "shop.key" },                                  // its names from the certificate
        { domains: ["api.example.org"] },                                       // tls-alpn-01, as above
        { domains: ["*.example.com", "example.com"], dns: "route53" },          // dns-01: wildcards too
        { domains: ["*.example.net"], dns: { provider: "cloudflare", token: cf_token } },
        { domains: ["*.example.io"], dns: { command: ["./dns-hook"] } },        // any other DNS host
    ],
    client: { ca: "clients-ca.pem", require: true },                           // mutual TLS
}) { app -> app.get("/") { req -> req.client_cert } }   // the client's certificate, as a map
```

- **SNI.** `certs:` is a list of certificates, each written as a single `tls:` certificate is (`cert:`/`key:` files, or `domains:` from an ACME CA); `email:`, `dir:`, `acme:` and `dns:` beside `certs:` are defaults for every entry. The server picks the certificate by the name the client asks for: the entry naming it exactly, then a wildcard for it (`*.example.com` covers `a.example.com`, not `a.b.example.com` nor `example.com`, RFC 6125), then the first entry (also for clients that name no host). A file entry serves the DNS names in its certificate's subjectAltName (read again with each new file) unless `names:` lists them. Each entry is watched or renewed on its own: a changed file swaps that certificate only, and each ACME certificate has its own cache files in `dir:` (named after its first domain, `*` written `_wildcard_`), renewal time and retry. A host name in two entries is E0954.
- **Wildcards (dns-01, RFC 8555 section 8.4).** With `dns:` the server proves each name by a TXT record at `_acme-challenge.<name>` instead of tls-alpn-01, so the server need not be reachable from the CA, and wildcard names can be asked for (without `dns:` they are E0951). The records are put up, the server waits `wait:` seconds if set, the CA is told to look, and the records are taken down afterwards (also when the check fails; a record that cannot be removed is named on stderr). `example.com` and `*.example.com` in one certificate put two values on one name. `dns:` is one of:
  - `"route53"` or `{ provider: "route53", zone:, key:, secret:, session_token:, ttl: 60, endpoint: }`: AWS Route 53's API, requests signed with SigV4 (the code Bedrock and `zyth.s3` use). Keys from `key:`/`secret:`, else AWS_ACCESS_KEY_ID and AWS_SECRET_ACCESS_KEY, else ~/.aws/credentials. The public hosted zone is found with `ListHostedZonesByName` (the longest zone the name falls in) unless `zone:` gives its id; records go up with one `ChangeResourceRecordSets` UPSERT, and the server waits (polling `GetChange`) until Route 53 says `INSYNC`.
  - `"cloudflare"` or `{ provider: "cloudflare", token:, zone:, ttl: 120, wait: 10, endpoint: }`: Cloudflare's API v4 with an API token that may edit the zone's DNS (`token:` or CLOUDFLARE_API_TOKEN); the zone is found by name, one TXT record made per value and deleted by its id. Cloudflare has no "in sync" call, so the server waits 10 seconds by default.
  - `{ command: "./hook" }` (or a list with the program's first arguments): any other DNS host, run as `hook set NAME VALUE` and `hook clear NAME VALUE` (names without the final dot), as lego's `exec` provider and certbot's manual hooks are; it must exit 0. In a project with `[permissions]` the program must be allowed (`subprocess:<program>`).
  - `{ set: fn(name, value) { ... }, clear: fn(name, value) { ... } }`: Zyth functions, run for each value; a failure or an `Err(...)` result fails the check with its text.
  The DNS APIs' hosts need `net:` permission as the ACME server's does. A refused request stops the check with the API's own reason (for example `Route 53 answered 403 ...: SignatureDoesNotMatch`). Bad `dns:` settings are E0952.
- **OCSP stapling** (implemented 2026-12-22, STATUS item 80). `ocsp: true` on a certificate (in `certs:`, a single `tls:` certificate, or beside `certs:` as the default for all) asks the OCSP responder the certificate names (its Authority Information Access) whether it is still good (RFC 6960, a POST without a nonce as RFC 5019 has it) and hands the signed answer to clients in the handshake (TLS 1.2 `status_request`, TLS 1.3 in the certificate entry), so they need not ask the responder themselves. The certificate file must have the issuer's certificate after the server's own (the request names the issuer by its name and key hashes). The answer is checked to be a successful one about this certificate (issuer hashes and serial) and before its `nextUpdate` (its signature is the client's to check); it is fetched again halfway through its validity (at least a minute, at most a day later), and when the certificate changes (new files, an ACME renewal). A failed fetch keeps the last answer until it runs out, tries again after a minute (doubling to an hour), and says why on stderr; an answer that ran out is no longer stapled; a responder that does not know the certificate gets nothing stapled. `ocsp: "answer.der"` staples a file instead (a DER OCSPResponse, as `openssl ocsp -respout` writes), read again when it changes; a file about another certificate keeps the last good one. Without `ocsp:` nothing is stapled (Let's Encrypt's certificates name no responder since 2025).
- **Client certificates (mutual TLS).** `client: { ca: "roots.pem", require: true }` (or `client: "roots.pem"`) makes the server ask each client for a certificate that chains to one of the PEM roots in the file; rustls checks the chain, signature, dates and key usage, and the server names the roots it trusts in its request. `require: true` (the default) refuses a client without one in the handshake; `require: false` lets it in with `req.client_cert` `None`. A certificate the roots do not vouch for is refused in both cases. `req.client_cert` is `?map` with `subject` and `issuer` (maps of `CN`, `O`, `OU`, ... ), `serial` (hex as openssl prints it), `not_before` and `not_after` (Unix seconds), `san` (a list such as `"DNS:a.test"`, `"email:x@y"`), `fingerprint` (SHA-256 of the certificate, `AB:CD:...`), `chain` (how many certificates the client sent) and `pem`. It works over HTTP/1.1 and HTTP/2, and applies to every certificate of the server. A roots file that cannot be read or has no certificate is E0953. **Revocation lists** (implemented 2026-12-22, STATUS item 82): `client: { ca: "roots.pem", crl: "revoked.pem" }` (or a list of files; PEM `X509 CRL` blocks or one DER list) refuses in the handshake a client certificate that a list revokes; it is checked for the client's own certificate (not for intermediate CAs), and a client certificate whose issuer has no list among them is refused too. The files are read again when they change (looked at every 5 s), so a new list takes effect without a restart; a list that fails to load keeps the one in use (with a note on stderr); a list that cannot be read at start is E0953. **Rules per route:** the handshake asks for a certificate before the route is known, so one `client:` covers the whole server; a route sets its own rule on top: `app.get(path, client_cert: true)` answers 403 `{"error": "this path needs a client certificate"}` to a client without one, and `client_cert: { c -> c["subject"]["O"] == "Example Ltd" }` lets in only certificates its function says `true` to (given the same map as `req.client_cert`; a 403 otherwise). With `require: false` on the server this gives open routes beside guarded ones. `app.ws` takes it too.
- Checked (crates/zyth-cli/tests/web_tls.rs, tests/web/tls/): `openssl s_client -servername` gets each name's own certificate (exact, wildcard one level, the first for other names and for none), and replacing one entry's files swaps that one only; `curl --cert` and `s_client -cert` reach the handler with the subject, serial and SHA-256 fingerprint openssl reads from the file, over HTTP/1.1 and HTTP/2; a client certificate from another CA is refused, and so is a client without one when required. Pebble (Let's Encrypt's test CA, with pebble-challtestsrv as its DNS server) gives one server five certificates: `*.r53.test` with `r53.test` through a stand-in of Route 53's API, `*.cf.test` through a stand-in of Cloudflare's, `*.fn.test` through Zyth functions, `*.cmd.test` through a shell hook and `alpn.test` by tls-alpn-01; each is renewed on its own and kept for the next start, and curl fetches a page over the wildcard trusting Pebble's root. The stand-ins (tests/web/tls/dns_standins.py) check every request as the real APIs would refuse a wrong one: the SigV4 signature, worked out in Python apart from Zyth's code (first checked against AWS's published example), the XML of each change, a DELETE matching the record set exactly, Cloudflare's bearer token and JSON bodies; a wrong AWS secret stops the server with the stand-in's `SignatureDoesNotMatch`. Not checked: no live DNS was changed on any real Route 53 or Cloudflare account, and no certificate came from the real Let's Encrypt (both need real domains and accounts).

**Streaming bodies and server-sent events** (implemented 2026-12-12, STATUS items 83 and 84). A handler can read a request's body as it comes and write its reply piece by piece, over HTTP/1.1 and HTTP/2, with `io: "loop"` and `io: "threads"` alike:

```zyth
server(port: 8080) { app ->
    // an upload of any size, read as it comes: never held whole in memory
    app.post("/upload", stream: true, max_body: 8 << 30) { req -> req.save("upload.bin")? }
    app.post("/count", stream: true) { req ->
        let mut n = 0
        while let Some(b) = req.read(1 << 20) { n += b.len() }
        "{n} bytes"
    }
    // a reply written piece by piece
    app.get("/numbers") { _ -> net.stream { out -> for i in 0..1000 { out.write("{i}\n") } } }
    app.get("/video") { _ -> net.stream(from: "big.mp4", content_type: "video/mp4") }
    // server-sent events (what a browser's EventSource reads)
    app.get("/prices") { req -> net.events(retry: 2000) { ev ->
        let mut n = 0
        while !ev.closed {
            n += 1
            ev.send({ price: latest_price() }, event: "price", id: "{n}")
            sleep(1.0)
        }
    } }
    // a WebSocket route: over HTTP/1.1 (Upgrade) and over HTTP/2 (extended CONNECT) alike
    app.ws("/chat") { ws -> ws.send("hello over HTTP/{ws.version}") }
}
```

- **Request bodies.** A route made with `stream: true` (`app.post(path, stream: true, max_body: n)`) starts its handler as soon as the request's head has come, before its body. `req.read(max)` gives the next piece as `?` bytes (at most `max`, 65,536 by default; `None` at the end), `req.read_text(max)` the next piece as `?str` (a character cut between pieces waits for the rest), `req.reader()` a `Reader` (Section 19.18: for `zstd.copy`, `s3` uploads and the like), and `req.save(path or Writer)` copies the rest to a file or a `Writer` and gives `Ok({path, bytes})` or `Err`. `req.text()`, `req.json()`, `req.bytes()`, `req.form()` and `req.body` read what is left whole (at most `max_body:`, or 64 MiB when it is not set). The body comes by `Content-Length` or `Transfer-Encoding: chunked` (chunk extensions are dropped; a chunk longer than its size is a 400 and closes the connection) on HTTP/1.1, and by DATA frames on HTTP/2 (each such stream has a 1 MiB window, given back as the handler reads, so a slow handler slows the client instead of filling memory). `Expect: 100-continue` is answered at the first read, or before a streamed reply's head; a route that reads its body whole answers it too. More than `max_body:` bytes stops the reading with E0973 and the client gets 413 unless the handler answers otherwise; an HTTP/2 body that does not match its `content-length` resets the stream. Whatever the handler leaves unread (up to 1 MiB) is read and dropped so the connection can carry the next request; past that the connection is closed. A route without `stream: true` gets its body whole, as before (at most 64 MiB). `req.read` and the rest also work there, over the body already read. **Trailers** (implemented 2026-12-22, STATUS item 83): `req.trailers` is a map of the trailer fields that came after the body (names in lower case; at most 64 KiB of them), from a chunked HTTP/1.1 body or an HTTP/2 trailing HEADERS block, on `stream: true` routes once the body was read to its end (empty before that and when none came).
- **Replies written piece by piece.** A handler that gives `net.stream(status: 200, headers:, content_type:, length:) { out -> ... }` has its status and headers sent at once, then the block runs: `out.write(text or bytes)` sends a piece straight away (on HTTP/2 as DATA frames as the client's windows allow, waiting while they are full), `out.closed` says whether the client went away, `out.written` counts bytes. Without `length:` an HTTP/1.1 reply is chunked (HTTP/1.0: ends when the connection closes); with it, `Content-Length` is sent and the block must write exactly that many bytes (fewer closes the connection). `net.stream(from: path or Reader)` sends a file (its size as the length; `application/octet-stream` unless `content_type:` says otherwise) or a `Reader`. The text type defaults to `text/plain; charset=utf-8`. A write after the client went away fails with E0972; a block that ends by that error is how a stream normally ends, so nothing is reported. Middleware, security headers, request logs and metrics see the reply's head as for any other reply; the log counts its bytes as 0.
- **Server-sent events** (the `text/event-stream` format of the WHATWG HTML standard, section 9.2). `net.events(retry: ms, headers:) { ev -> ... }` sends `Content-Type: text/event-stream`, `Cache-Control: no-cache` and `X-Accel-Buffering: no` (so nginx passes events on at once), then `retry:` if given. `ev.send(data, event:, id:, retry:)` sends one event: text as it is (each line on a `data:` line), any other value as JSON. `ev.comment(text)` sends a comment line, which browsers ignore and which keeps proxies from closing a quiet stream. `ev.last_id` is the `Last-Event-ID` a reconnecting browser sent (`?str`), `ev.sent` counts events, `ev.closed` and `ev.written` as for `out`. A field with a line break is refused (E0971).
- **WebSockets over HTTP/2** (RFC 8441). The server announces `SETTINGS_ENABLE_CONNECT_PROTOCOL`; a client's extended CONNECT (`:method CONNECT`, `:protocol websocket`) to an `app.ws` route opens the WebSocket on that HTTP/2 stream, beside the connection's other streams. The handler is the same as over HTTP/1.1 (pub/sub, back-pressure, keep-alive, `compress: true` with permessage-deflate, close codes); `ws.version` is `"2"` (`"1.1"` for an upgraded connection). Middleware sees the request as a `GET`. An extended CONNECT to a path that is not a WebSocket route gets 404, one for another protocol 501. Chromium uses this on its own for `wss://` URLs once a page's connection is HTTP/2 (checked; other browsers not tried). Zyth's own client `net.websocket` still connects over HTTP/1.1. Browsers use it on their own once the page's connection is HTTP/2: checked with Chromium and (since 2026-12-22) Firefox.
- Hosts that hand the server single requests and take whole replies (Lambda, edge runtimes) run the block to its end and send what it wrote in one reply (checked against a stand-in of Lambda's runtime API).
- Checked (crates/zyth-cli/tests/web_stream.rs, each server once with `io: "threads"` and once with `io: "loop"`): tests/web/stream/stream.zyth sees the bytes on the wire (chunked framing, a length, a file, HEAD, HTTP/1.0, events, bodies by length and chunked with an extension and a trailer, two pipelined requests, 100-continue, a chunk longer than its size, `max_body:`, a client gone, the mistakes); curl 8.18 uploads 5 MB chunked from a file and from a pipe, with a length, over h2c and over HTTP/2 with TLS (the saved files equal what was sent) and reads streamed replies and events over both versions; Node 24's http2 module opens WebSockets by extended CONNECT (an echo, a 300-byte message, the close, again with permessage-deflate), is refused for a non-WebSocket path and another protocol, resets an event stream (the handler sees the client gone), downloads 16 MiB and uploads 64 MiB over HTTP/2 and chunked HTTP/1.1, plain and TLS; 2 GiB uploads over each version while the server's peak memory (VmHWM) stayed at 48 MB (threads) and 58 MB (loop); Chromium (Playwright, over TLS) reads events with EventSource as they are sent, opens a WebSocket that the handler sees as `ws.version` `"2"`, and streams with `fetch`; h2spec 2.0 passes all 145 cases against a route that streams both ways, plain and TLS. Measured on this machine (loopback, Node as the client on the same cores): a 2 GiB upload counted by the handler in 3.7 s over HTTP/1.1 chunked (about 550 MiB/s) and 4.4 to 5.0 s over HTTP/2 (410 to 460 MiB/s). Zyth's own client streams too (implemented 2026-12-23, STATUS item 83): `net.post(url, from: path or Reader)` (also `put`, `request`) sends the body piece by piece, with a `Content-Length` for a file or when `length:` is given, chunked otherwise; `stream: true` on a request gives a `StreamedResponse` as soon as the head has come: `status`, `ok`, `headers`, `url`, `done`, `trailers` (a chunked answer's trailer fields, once the body was read), `r.read(max)` (bytes, `None` at the end), `r.read_text()`, `r.save(path or Writer)`, `r.reader()`, `r.text()`/`json()`/`bytes()` for the rest and `r.close()`. An answer that comes before the upload ended is returned. Redirects are followed when the body can be sent again (a 307/308 after a `from:` body is returned as it is). `stream:`/`from:` do not combine with `on_line:`, `cache:`, `auth:` or `net.fake`; the whole `from:` body is sent before the answer is read. Request trailers reach `stream: true` handlers as `req.trailers` over HTTP/1.1, HTTP/2 and HTTP/3. Not done: HTTP/2 priorities for streamed replies (streams share the connection in the order their pieces are made).

**Sockets (TCP, UDP, Unix)** (implemented 2026-12-08). For protocols other than HTTP, `zyth.net` has TCP (plain or TLS), UDP and Unix sockets with framing and codecs, written as plain code in tasks:

```zyth
use zyth.net

// a server: each connection runs the block in a task of its own (with its own interpreter)
let srv = net.listen_tcp(9000, framing: "u32", codec: "json", background: true) { conn ->
    while let Some(m) = conn.recv() {
        conn.send({ sum: m["a"] + m["b"] })
    }
}
let c = net.connect_tcp("127.0.0.1", srv.port, framing: "u32", codec: "json")
c.send({ a: 2, b: 40 })
print(c.recv())          // Some({"sum": 42})
```

- `net.listen_tcp(port, host: "127.0.0.1", tls: { cert:, key: }, framing:, codec:, connections: n, background: false) { conn -> ... }`: `background: true` gives a listener (`port`, `accepted`, `active`, `stop()`), else it serves until `connections:` connections were taken and finished. It needs `net:listen:<port>` (or `net`). `net.connect_tcp(host, port, tls: false, ca:, timeout: 10, framing:, codec:)` connects; `tls: true` checks the server's certificate against the public roots, or only against `ca:` (a PEM file). `net.listen_unix(path) { conn -> }` and `net.connect_unix(path)` take the same `framing:` and `codec:` (Unix systems; a socket file left by an earlier run is replaced, any other file is not; they need `files` rights for the path).
- **Framing** cuts the byte stream into messages: `"none"` (the default: whatever arrived), `"line"` (ending in `\n`, a `\r` before it dropped), `"u8"`, `"u16"`, `"u32"`, `"u64"` (a big-endian length before each message), `"u16le"`, `"u32le"`, `"u64le"`, or `delimiter: "\0"` (any text or bytes). `max_frame:` (16 MiB) bounds a message. **Codecs** turn messages into values: `"text"` (UTF-8; the default for lines and delimiters), `"bytes"` (a list of 0-255; the default otherwise), `"json"` (any value). Framing and codec together are a pipeline as Netty's handlers are, fixed per connection.
- A connection: `recv()` gives the next message as `?T` (`None` at the end of the stream; a peer gone from TLS without its close counts as the end), `send(v)` encodes and frames it, `write(text or bytes)` sends bytes as they are, `read(max)`, `read_exact(n)` (`None` if the stream ends first) and `read_line()` read below the framing, `set_timeout(seconds)` limits each read (a read past it fails; `()` waits for ever), `close_write()` (a half-close: the peer reads the end of the stream and can still answer; on TLS it sends TLS's close_notify; `send` after it fails), `close()`, `peer`, `local`, `closed`, `write_closed`. Reading and writing are separate: one task may wait in `recv` while others `send` on the same connection, on TLS too (the reader lets go of the TLS stream every 20 ms).
- UDP: `net.udp(port: 0, host: "127.0.0.1", codec: "bytes", reuse: false)` gives a socket (`port`); `u.send_to(msg, host, port)` sends a datagram, `u.recv_from(timeout: s)` gives `?{data, host, port}` (`None` when the time is up). `reuse: true` lets several sockets bind one port (SO_REUSEADDR, and SO_REUSEPORT on Unix).
- **Multicast** (implemented 2026-12-09): `u.join(group, iface:)` and `u.leave(group, iface:)` (IPv4: `iface:` is the interface's address, `"0.0.0.0"` by default, and `leave` needs the same one; IPv6: the interface number, 0 by default); `u.set_ttl(hops)` (how many routers a datagram sent to a group may cross; 1 by default), `u.set_loopback(on)` (whether this machine's own members get what this socket sends), `u.set_iface(addr or number)` (the interface multicast datagrams leave by), `u.set_broadcast(on)`. A group outside 224.0.0.0/4 and ff00::/8 is refused. On Linux a socket bound to 0.0.0.0 would get every group any socket on the machine joined; Zyth turns that off (IP_MULTICAST_ALL), so a socket gets only its own groups, as on macOS and Windows.

```zyth
let r = net.udp(5000, host: "0.0.0.0", codec: "text", reuse: true)
r.join("239.255.42.99")
let s = net.udp(codec: "text")
s.send_to("hello group", "239.255.42.99", 5000)
print(r.recv_from(timeout: 2.0))
```
- Checked by tests/app/sockets/halfclose.zyth (a half-close on plain TCP and on TLS where the server reads to the end and then answers, `send` after `close_write` refused; two sockets on one port in one group on the loopback interface, both get a datagram, one leaves and gets no more, a non-group refused) and by hand against Python 3.12's `socket` and `ssl` servers that read to the end before answering. Also tests/app/sockets/sockets.zyth (golden test in crates/zyth-cli/tests/app_sockets.rs): lines, length-prefixed JSON, raw reads, delimiters, little-endian lengths, read time limits, UDP, a Unix socket, a TLS server with a client that trusts only its certificate (and one that does not, refused) while another task pushes on the connection. By hand against Python 3.14's `socket` and `ssl` modules both ways (a verifying TLS client, a TLS server, a u32/JSON server, UDP). Not done: a TLS server certificate obtained by ACME for these sockets (files only), client certificates, socket options (TCP keep-alive, buffer sizes), multicast source filters (SSM), and io_uring (STATUS item 159).
- **More of it** (implemented 2026-12-22, STATUS item 157). `framing: "varint"`: an unsigned LEB128 length before each message (protobuf's delimited messages; 7 bits a byte, at most 10 bytes; `max_frame:` holds). **TCP options**: `options: { nodelay:, keepalive: seconds or false, send_buffer:, recv_buffer:, linger: seconds or false, ttl:, tos: (IPv4), user_timeout: (Linux) }` on `net.connect_tcp` and `net.listen_tcp` (each accepted connection), `conn.set_options(...)` with the same names, and `conn.options` reads them back from the socket (`nodelay`, `keepalive`, `send_buffer`, `recv_buffer`, `linger`, `ttl`); an unknown name is E0204. **TLS as `server` has it**: `net.listen_tcp(..., tls:)` takes the whole `tls:` of `server` (certificate files watched for changes, `certs:` picked by name, certificates from an ACME CA, also through dns-01, OCSP stapling, client certificates with `client:` and revocation lists); with an ACME certificate the listener answers first and `net.listen_tcp` returns once the certificate is in (the CA's tls-alpn-01 check reaches the listener's own port and never the block); no ALPN protocol is named otherwise. `conn.client_cert` is the client's certificate (`?map`, as `req.client_cert`). `net.connect_tcp(host, port, tls: true, ca:, cert: "me.pem", key: "me.key")` shows a client certificate; the handshake happens in the call, so a refused certificate is its error. **Source filters** for multicast: `u.join(group, iface:, source: "10.0.0.5")` and `u.leave(..., source:)` (source-specific multicast, RFC 4607; IPv4 everywhere, IPv6 on Linux and macOS), `u.block(group, source, iface:)` and `u.unblock(...)` leave out one sender of a group joined without a source (Linux and macOS).

**Raw sockets** (implemented 2026-12-21, STATUS item 160). Below TCP and UDP the program writes and reads the packet headers itself; `net.wire` builds and reads them:

```zyth
use zyth.net

let s = net.raw("icmp")                          // SOCK_RAW: root or CAP_NET_RAW
s.set_ttl(1)
s.send_to("10.1.0.9", net.wire.icmp(type: "echo_request", id: 7, seq: 1, payload: "hi"))
if let Some(g) = s.recv_from(timeout: 1.0) {
    let ip = net.wire.parse_ipv4(g["data"])      // an IPv4 raw socket gets the whole packet
    print(g["host"], net.wire.parse_icmp(ip["payload"])["type_name"])   // 10.1.0.1 time_exceeded
}
let p = net.icmp()                               // ping without root, where the system allows it
let cap = net.packet("eth0", protocol: "all")    // Linux: whole Ethernet frames
```

- `net.raw(protocol, family: "ipv4", header_included: false)`: `protocol` is `"icmp"`, `"icmpv6"`, `"tcp"`, `"udp"`, another IANA name (`igmp`, `gre`, `sctp`, ...) or a number 0-255 (`IPPROTO_*`); `family` `"ipv4"` or `"ipv6"`; `header_included: true` sets `IP_HDRINCL` (`IPV6_HDRINCL`): the program writes the IP header too (`s.set_header_included(on)` later). `s.send_to(addr, bytes)` (an address, or a name looked up in the socket's family) gives the bytes sent; `s.recv_from(timeout: s)` gives `?{data, host}` (`None` when the time is up). What arrives is the system's rule on every platform: an IPv4 raw socket gets the whole packet, IP header first; an IPv6 raw socket gets what follows the IPv6 header; a raw socket gets every packet of its protocol, also ones meant for other programs (on loopback, its own requests too). The kernel fills in the ICMPv6 checksum; TCP and UDP checksums are the program's (`net.wire` computes them). `s.set_ttl(hops)` (IPv4 TTL, IPv6 hop limit), `s.bind(addr)` (the source address), properties `family`, `protocol`, `header_included`, `kind` (`"raw"`).
- `net.icmp(family: "ipv4")`: ICMP echo without privileges, through an ICMP datagram socket (`SOCK_DGRAM` + `IPPROTO_ICMP`/`IPPROTO_ICMPV6`), with the same `send_to` and `recv_from`. It sends and receives ICMP messages only (no IP header either way). Linux allows it to the groups in `/proc/sys/net/ipv4/ping_group_range` (the error shows the range when it does not), replaces the echo identifier with the socket's own (`s.id`, after the first send; `s.bind(addr, id:)` picks it) and gives the socket only the replies to it. macOS allows it to everyone (its IPv4 header is taken off what arrives). Windows has no such socket, but gives raw ICMP and ICMPv6 sockets to every user (seen on Windows 11), so there `net.icmp` is one of those with the IPv4 header taken off; it then also sees other ICMP messages, as a raw socket does. Since 2026-12-22 (STATUS item 160) `recv_from` on Linux and macOS also gives `ttl` when the packet's own header is not in `data` (an IPv6 raw or ICMP socket: IPV6_RECVHOPLIMIT; an IPv4 ICMP socket: IP_RECVTTL), and a Linux ICMP socket hands over the ICMP errors about what it sent (IP_RECVERR, its error queue): such a result has `error` (`"time_exceeded"`, `"unreachable"`, ...), `type`, `code`, `host` (the router or host that sent it) and `data` (our own request), which is a traceroute without root.
- `net.packet(iface, protocol: "all", promiscuous: false)` (Linux, `AF_PACKET` + `SOCK_RAW`): whole Ethernet frames on one interface. `protocol` is an EtherType (`"all"`, `"ipv4"`, `"ipv6"`, `"arp"`, or a number); frames this machine sends are seen only with `"all"`, as tcpdump sees them. `promiscuous: true` asks the interface for every frame on the wire (`PACKET_MR_PROMISC`; the system takes it back when the socket closes). `p.recv(timeout:)` gives `?{data, kind, protocol}`, `kind` being `"host"` (to this machine), `"broadcast"`, `"multicast"`, `"other"` (to another machine) or `"outgoing"`; `p.send(frame)` sends a frame as written (from the destination MAC address on; the card adds the padding and the CRC). A socket does not see the frames it sends itself. Properties `iface`, `index`, `mac` (asked of the kernel), `protocol`, `promiscuous`. Elsewhere `net.packet` is an error naming the system's own way (BPF on macOS, Npcap on Windows; neither is built in).
- **Permission.** All three need `net.raw`, a permission and an effect of its own that `net` never grants: `allow = ["net.raw"]` under `[permissions]`, `uses net.raw` in a function header (§11.4; `uses net` does not cover it), refused by `--deny net.raw` and by `--deny net` (§15.6); `--net-only` also holds `send_to`. Without it: E0701 `permission denied: opening a raw socket (net.raw) needs the `net.raw` permission (`net` does not include it); add "net.raw" to `allow` ...`.
- **Privileges.** The system decides who gets a raw socket. Without them `net.raw` fails with E0901 saying what is needed: on Linux root or the `CAP_NET_RAW` capability (`sudo setcap cap_net_raw+ep` on the zyth binary, or a user and network namespace from `unshare -rn`, which gives the capability inside it), on macOS root, on Windows an administrator for anything but ICMP; each message points to `net.icmp()` for ping. Windows itself (since XP SP2) refuses raw TCP sends and raw packets whose source address is not the machine's own; Zyth refuses a raw TCP send on Windows with that explanation before trying.
- Not in WebAssembly: in the browser `zyth.net` has only `net.websocket` (the browser's WebSocket, "Live data" below), and in an edge host `net.raw`, `net.icmp` and `net.packet` are an error (E0106). `net.wire` is plain computation and works everywhere (`use zyth.net.wire` too).

**Packet headers** (`net.wire`, also `zyth.net.wire`). Bytes are lists of 0-255 (text is taken as its UTF-8 bytes), addresses text (`"192.0.2.1"`, `"2001:db8::1"`, MAC `"02:00:00:00:00:01"`). The builders fill in lengths and checksums; the parsers give maps with every field, `payload`, and `checksum_ok` where it can be checked.

| Build | Read | Notes |
|---|---|---|
| `checksum(bytes)` | | the Internet checksum (RFC 1071) |
| `ipv4(src:, dst:, protocol:, payload:, ttl: 64, id: 0, tos: 0, df:, mf:, fragment: 0, options: [])` | `parse_ipv4(b)` | `version`, `header_len`, `tos`, `length`, `id`, `df`, `mf`, `fragment`, `ttl`, `protocol`, `protocol_name`, `checksum`, `checksum_ok`, `src`, `dst`, `options`, `payload` (cut at `length`, so Ethernet padding is dropped) |
| `ipv6(src:, dst:, next_header:, payload:, hop_limit: 64, traffic_class: 0, flow: 0)` | `parse_ipv6(b)` | extension headers (hop-by-hop, routing, fragment, AH, destination options, mobility) are walked (implemented 2026-12-22): `extensions` lists them (`kind`, `next_header`, `length`; a fragment's `offset`, `more`, `id`; routing's `routing_type`, `segments_left`; AH's `spi`; the others' `options`), `protocol`/`protocol_name` and `data` are the upper layer and its bytes after them; `decode` goes on from there, and stops after a fragment that is not the first |
| `icmp(type:, code: 0, id:, seq:, payload:, rest:)` | `parse_icmp(b)` | `type` by name (`echo_request`, `echo_reply`, `unreachable`, `time_exceeded`, ...) or number; echo messages have `id` and `seq`, others `rest` (4 bytes); an error's `payload` is the start of the packet it is about |
| `icmpv6(type:, code:, id:, seq:, payload:, src:, dst:)` | `parse_icmpv6(b, src:, dst:)` | the checksum covers the addresses: without `src:`/`dst:` it is left 0 (a raw ICMPv6 socket's kernel fills it in) |
| `udp(src_port:, dst_port:, payload:, src:, dst:)` | `parse_udp(b, src:, dst:)` | checksum only with `src:` and `dst:` (IPv4 or IPv6 pseudo-header) |
| `tcp(src_port:, dst_port:, seq:, ack:, flags: ["syn"], window: 65535, urgent: 0, options: [], payload:, src:, dst:)` | `parse_tcp(b, src:, dst:)` | `flags` by name: fin, syn, rst, psh, ack, urg, ece, cwr, ns |
| `ethernet(dst:, src:, type:, payload:, vlan:)` | `parse_ethernet(b)` | `type` `"ipv4"`, `"ipv6"`, `"arp"` or a number; `vlan:` adds an 802.1Q tag |
| `arp(op: "request", sender_mac:, sender_ip:, target_mac: "00:00:00:00:00:00", target_ip:)` | `parse_arp(b)` | Ethernet/IPv4 ARP (RFC 826, 28 bytes; implemented 2026-12-22): `op`, `op_name`, `sender_mac`, `sender_ip`, `target_mac`, `target_ip`; `decode` reads it after an Ethernet header |
| | `decode(b, from: "ethernet")` | every layer it knows, outermost first, each map with `layer` (`from:` `"ip"`, `"ipv4"`, `"ipv6"`, ...) |

- Checked (crates/zyth-cli/tests/app_rawsock.rs, programs in tests/app/rawsock/): wire.zyth's packets (ICMP, IPv4, UDP, TCP with an MSS option, IPv6 + ICMPv6, UDP over IPv6, Ethernet) are byte for byte what Scapy 2.8.0 builds, and Scapy's own checksums over Zyth's bytes agree (scapy_check.py). Inside `unshare -rn` (netns.sh: three network namespaces joined by veth pairs, one a router, nothing leaving the machine): ping.zyth on a raw socket against 127.0.0.1, ::1 and a host behind the router gives the same replies as iputils `ping` (bytes, address, sequence, TTL 64 and 63); the ICMP datagram socket once `ping_group_range` lets the namespace's group in; traceroute.zyth gives the same hops as `traceroute -n -I` 2.1.6 (the router, then the host); a TCP SYN built by `net.wire.tcp` on a raw TCP socket is answered with a SYN-ACK (ack = seq + 1) by a listening socket, and an IPv4 + UDP packet sent with `header_included` reaches a UDP socket; capture.zyth on a veth sees the kernel's echo request (`outgoing`) and the reply, learns the peer's MAC address, sends an Ethernet frame built by hand that the peer answers, and the four frames are byte for byte the four tcpdump 4.99.6 wrote on the same interface (`ip -d link` shows the promiscuity count). Outside the namespace: ping.zyth over an ICMP socket without privileges (when `ping_group_range` includes the user's group), the privilege message without CAP_NET_RAW, the `net.raw` permission in zyth.toml, `uses`, `--deny net.raw` and `--deny net`. Each part that cannot run (no `unshare`, no tool, no Scapy) is skipped with the reason. Windows 11 (the x86_64-pc-windows-gnu build, from WSL, not as an administrator): raw ICMP and ICMPv6 sockets and `net.icmp` ping 127.0.0.1 and ::1 (TTL 128, as Windows' own `ping`), raw UDP, TCP, IGMP and `header_included` are refused with the administrator message, `net.packet` is refused, and wire.zyth prints the same as on Linux. macOS: see STATUS item 160.

**WebSocket pub/sub** (implemented 2026-12-08). A server's WebSockets can subscribe to topics, and anything in the program can publish to them:

```zyth
server(port: 8080) { app ->
    app.ws("/room", compress: true, max_buffer: 1 << 20, slow: "close") { ws ->
        ws.subscribe("room")
        while let Some(m) = ws.recv() {
            app.publish("room", m)
        }
    }
}
```

- `ws.subscribe(topic)`, `ws.unsubscribe(topic)`, `ws.topics`; a closed connection leaves its topics. `app.publish(topic, msg)` (and `srv.publish` on a background server) sends to every subscriber of that server and gives how many got it; `ws.publish(topic, msg)` sends to every subscriber but `ws`; `app.subscribers(topic)` counts them. The frame is built once per message (compressed once when a subscriber uses compression) and shared by all.
- **Back-pressure.** A subscribed connection gets a queue and a writer of its own (a coroutine on its loop; with `io: "threads"` a thread); published messages and its own `send`s wait there in order, so a publisher never waits for a slow client. The writer sends what has piled up in one write (up to 64 KiB). `ws.buffered` is the bytes waiting. When a message would take a connection past its route's `max_buffer` (1 MiB), the client is cut off (`slow: "close"`, the default: a 1008 close if it can be sent at once, then the connection is shut and its `recv` ends) or the message is left out for it (`slow: "drop"`, counted in `ws.dropped`), or its oldest waiting messages are thrown away until the new one fits (`slow: "drop_oldest"`, also counted in `ws.dropped`; implemented 2026-12-21, STATUS item 205: for live data, where the newest message matters most; whole messages go, so the stream stays valid). `send_buffer: n` on the route sets each connection's kernel send buffer (SO_SNDBUF, at least 4096 bytes; implemented 2026-12-21, item 205): by default Linux lets it grow to several MB, which a client that stopped reading keeps full, so with thousands of subscribers the kernel's own memory for stalled ones (not the program's queues, which share each message) is what grows, and `max_buffer` is reached only after the kernel's buffers are full.
- **permessage-deflate** (RFC 7692). `compress: true` on the route accepts a client's offer, without context takeover either way (each message compressed on its own, which is what lets one compressed frame go to every subscriber). An offer that limits the server's window (`server_max_window_bits`, 8 to 15) is taken: a message no longer than that window is compressed as usual (a back-reference never reaches before the message's start), a longer one goes uncompressed. Offers with unknown or repeated parameters are declined. `ws.compressed` says whether it was agreed. `net.websocket(url, compress: true)` offers it as a client (with `client_max_window_bits`, so a server may limit our window the same way). Messages under 32 bytes are sent uncompressed. Messages are sync-flushed and never end in a final deflate block, so a peer that keeps its decompressor across messages reads them too.
- **Keep-alive and idle limits** (implemented 2026-12-09). `ping: s` on the route (or on `net.websocket`) sends a ping every `s` seconds; `idle: s` closes a connection after `s` seconds with nothing received (pongs count, so a client that answers pings stays open): a 1001 close if it can be sent at once, then the connection is shut and the task waiting in `recv` gets `None`; `ws.timed_out` says that is why. A small coroutine beside the connection on its loop (with `io: "threads"`, a small thread) runs the timer, apart from the reader. `ws.ping(data)` sends one by hand (at most 125 bytes; the pong is handled by the reader). `ws.idle` is the seconds since something last came in. Pings that come in are answered whatever the settings.
- **Protocol rules** (RFC 6455, implemented 2026-12-09). A peer that breaks them gets a close with the right code and the connection is shut: 1002 for reserved bits not agreed, unknown opcodes, a control frame that is fragmented or over 125 bytes, a continuation with no message started or a new message inside another, a frame masked the wrong way (a client must mask, a server must not), a close with a 1-byte body or a code that may not be sent (below 1000, 1004-1006, 1015, 1016-2999, 5000 up); 1007 for text that is not UTF-8 (checked as fragments come, so a bad first fragment ends the message at once), a close reason that is not UTF-8, or a compressed message that does not inflate; 1009 for a message over 256 MiB. `ws.close_code` and `ws.close_reason` give how a connection ended (the peer's close, ours for a broken frame, 1001 for `idle:`), `None` while open or when it ended without a close. A server that stops (`srv.stop()`) closes its open WebSockets with 1001 first, so it does not wait for their handlers for ever.
- **Context takeover** (implemented 2026-12-22, STATUS item 158). `compress: "context"` (on `app.ws` or `net.websocket`) agrees permessage-deflate with context takeover where the other side allows it: each message may refer back to the ones before it (up to 32 KiB), which makes runs of similar messages much smaller. A server answers `server_no_context_takeover` or `client_no_context_takeover` only where the client asked for them; it keeps its own compressor's history only with the full 15-bit window, and keeps one decompressor for the connection when the client may keep its history. A client offers no `*_no_context_takeover` and follows the server's answer. `ws.context_takeover` (we keep our history) and `ws.peer_context_takeover` (the other side keeps its) say what was agreed. Published messages are then compressed for each such subscriber in its own order (one compression per subscriber instead of one per message); connections without it share the frame as before. Costs about 300 KB per connection with it (the compressor's state). `compress: true` stays without context takeover.
- **Waiting with a time limit** (implemented 2026-12-22, STATUS item 223). `ws.recv(timeout: s)` gives `None` when no whole message came in `s` seconds, as in pages; `timeout: 0` takes only what has come already. `ws.closed` tells a timeout (still `false`) from the end. A message whose first frames came before the time ran out is kept and given whole by a later `recv`. It works for `net.websocket` clients and server handlers alike, plain and TLS, with `io: "loop"` and `"threads"`, and over HTTP/2 (RFC 8441), where the stream's reader is told the time. Another task may send on the WebSocket meanwhile.
- **The request that opened it** (implemented 2026-12-22, STATUS item 226). A handler of `app.ws` reads the request as a route reads `req`: `ws.path`, `ws.params`, `ws.query`, `ws.headers`, `ws.cookies`, `ws.remote`, `ws.secure`, `ws.client_cert`, `ws.session`, `ws.user`, `ws.route`, `ws.request_id`, `ws.method` (`"GET"`, also for an HTTP/2 extended CONNECT), `ws.header(name)`, `ws.cookie(name)`, and the whole request as `ws.request`. Subprotocols (`Sec-WebSocket-Protocol`): `app.ws(path, protocols: ["v2", "v1"])` takes the first of its list (in its own order) that the client offered, and answers with it; `ws.protocol` is the one taken (`""` for none: then the answer names none). `net.websocket(url, protocols: [...])` offers them in that order, `ws.protocol` is the server's choice, and an answer naming a protocol that was not offered is an error (RFC 6455 4.1). Names must be tokens. The same for HTTP/1.1, HTTP/2, `zyth serve` and the pages' dev server (they share the server).
- **Speed against Netty and uWebSockets** (measured 2026-12-09, with the event loops and, for comparison, `io: "threads"`). Echo and fan-out of 32-byte messages over loopback, each server on the same 1 or 4 cores. The loops against a thread per connection: 1.3 to 2.0 times the echoes from 100 connections up (1,000 connections on 4 cores: 636k round trips/s against 318k) and a much shorter tail (10,000 connections on 1 core: p99 132 ms against 824 ms); 4.6 to 10 times the fan-out deliveries (a subscriber's writer sends what has piled up in one write). Against the others: in echo, on 1 core uWebSockets does 1.3 to 2.8 times Zyth's round trips and Netty 1.2 to 1.7 times; on 4 cores Netty 1.3 to 1.4 times, while Zyth's four loops pass uWebSockets' single thread from 100 connections up. In fan-out Zyth delivers 2.7 to 3.8 times what Netty does, 1.8 to 2.4 times uWebSockets on 4 cores, and uWebSockets 1.3 to 1.7 times Zyth on 1 core. What is left in echo is mostly the interpreter's work per message (WebSocket handlers are not compiled to native code yet). On Windows (measured 2026-12-21, IOCP through mio, bench/websocket/README.md): the loops deliver 1.9 to 7.3 times the thread server's fan-out; echo is even up to 100 connections and 0.7 to 0.9 times the threads' round trips from 1,000 up, because each wait for a socket there sends a new poll to the kernel.
- **Autobahn** (2026-12-09). The Autobahn test suite (crossbario/autobahn-testsuite, Autobahn 25.10.1, in Docker) passes in full both ways: its fuzzing client against a Zyth echo server (`app.ws("/", compress: true)`), all 517 cases, and its fuzzing server against Zyth's `net.websocket` client, all 517 cases with `compress: true` (301 without it; the other 216 test compression and are then not offered). Every case is OK, apart from 3 informational cases and 2 non-strict ones (6.4.3 and 6.4.4: bad UTF-8 in the middle of a frame is refused when the frame is complete, not at the bad byte). The first run found 103 failing server cases (bad UTF-8 accepted, close codes and reserved bits not checked, control-frame rules), 36 declined window offers, and a compression bug: messages ended in a final deflate block, which a peer keeping its decompressor across messages read as empty (60 client cases).
- Reading and writing are separate on plain connections; on TLS the reader lets go every 20 ms, so publishing reaches a connection whose task waits in `recv`. On Windows the plain reader polls every 20 ms as well, because shutting a socket from another handle does not wake a read waiting on it there (that is how `idle:`, a slow client's cut-off and `srv.stop()` end a `recv`). A connection reset by the peer (Windows sends one when a socket closes with data unread) is the end of the connection, as a plain close is.
- Checked by tests/app/sockets/pubsub.zyth (Zyth clients: compression agreed and not, a message to two subscribers, `ws.publish` to the others, a server publish of a map, a one-byte queue leaving messages out, topics left on close) and, with `ZYTH_TEST_WS_PYTHON`, against Python's `websockets` 17.4 (py_ws_client.py: its compression offer taken and declined, a 750-byte message to both, a client that stops reading cut off while a fast one gets all 20,000 messages of a flood). By hand: the same over TLS with `slow: "drop"` (30,000 messages, a paused client gets some, `ws.dropped` above 0), and Zyth's client with `compress: true` against Python's server. WebSockets over HTTP/2 (RFC 8441) are under "Streaming bodies" above. Not done: compression with context takeover. Also checked by tests/app/sockets/keepalive.zyth (a reading client kept open by pings, a silent one closed with 1001, the client's own `idle:` and `ping:`, `ws.ping`, a send from another task while one waits in `recv`), tests/app/sockets/protocol.zyth (16 hand-written broken or edge frames on a plain TCP connection and the close code each gets, and a server stop closing an open WebSocket), and py_ws_client.py's keep-alive part (Python's client with its own pings off: one that answers is kept, one that stops reading gets 1001, its ping gets a pong).

**Live data: `zyth.net.pack`** (implemented 2026-12-21, STATUS item 205, Hyper Radar HR7; crates/zyth-interp/src/pack.rs). A compact binary format for many records that change over time (thousands of aircraft), with an encoder on the server that keeps the state it last sent and a decoder in the page that keeps the state it was sent and gives each field as a tensor. It computes only, so it is in every runtime (the browser's light one too) and needs no permission.

```zyth
use zyth.net
use zyth.net.{server}
use zyth.net.pack

// the server
let e = pack.encoder(pack.aircraft(), compress: true)
let srv = server(port: 8090, background: true) { app ->
    app.ws("/live", max_buffer: 4 << 20, slow: "drop_oldest") { ws ->
        ws.subscribe("planes")
        ws.send(e.keyframe())                  // a page that joins gets the whole state first
        while let Some(_) = ws.recv() {}
    }
}
let msg = e.update(ids, {lat: lats, lon: lons, alt: alts, heading: tracks, speed: knots})
srv.publish("planes", msg)                     // encoded once, the same frame to every page

// the page (zyth build page.zyth --target web)
let ws = net.websocket("/live")
let d = pack.decoder(pack.aircraft())
while let Some(m) = ws.recv(bytes: true) {
    let r = d.apply(m)?                        // {applied, kind, seq, added, changed, removed, count, time, age, bytes}
    let lat = d.tensor("lat")                  // tensor<f32, [count]>, one per field
}
```

- **Schema.** `pack.schema(name, [{name, kind, step, offset, wrap, missing}, ...])`: up to 255 fields; `kind` is `i8`, `u8`, `i16`, `u16`, `i32`, `u32` (a value is stored as the whole number of `step`s from `offset`) or `f32` (stored as is); `wrap: true` for values that go round (stored modulo the kind's range); `missing: true` reserves one stored number (the smallest of a signed kind, the largest of an unsigned one) for "no value", which NaN (or `None` in a list) encodes and which decodes to NaN. Values outside the range are clamped (`e.clamped` counts them); NaN on a field without `missing:` is an error. Every record also has an `id` (u32: an ICAO 24-bit address fits). The schema's canonical text (`s.text`) has an FNV-1a hash (`s.id`) that every message carries: a decoder given a message of another schema refuses it. Properties `name`, `id`, `text`, `fields`, `record_bytes`.
- **`pack.aircraft()`**, 23 bytes a record with its id: `lat`, `lon` i32 in 1e-7 degree steps (about 1.1 cm; up to +-214.7 degrees); `alt` i16 in 25 ft steps (-819,175 to 819,175 ft, missing allowed); `heading` u16 in 360/65536 degree steps (about 0.0055 degrees, wraps, missing allowed: a heading that rounds to 65535 steps is stored one step on, as 0); `speed` u16 in 0.1 steps (knots or m/s, 0 to 6553.4, missing allowed); `vrate` i16 in 16 ft/min steps (missing allowed); `flags` u8 (the program's own bits, on the ground say); `age` u16 in 0.1 s steps (how old the position was when sent, missing allowed).
- **Encoder.** `pack.encoder(schema, compress: false, level: 6)`. `e.update(ids, fields, partial: false, time:)` takes ids (a list or tensor) and a map of field name to values (a list, a tensor, or one number for every id), quantizes them, and gives the delta from the state it last sent as one `Bytes` message: the ids no longer there (unless `partial: true`: then only the ids given change and none are removed), and the records added or changed (changed: one of its stored numbers differs; a field left out keeps its value, or is "no value"/0 for a new id). `e.remove(ids)` gives a delta that only removes. `e.keyframe(time:)` gives the whole state, made once per state and shared (1,000 pages joining between two updates cost one keyframe). `e.seq` (messages made), `e.count`, `e.ids`, `e.clamped`, `e.last_bytes`, `e.schema`. Encoders are safe to share between tasks (a server's handlers and its publisher).
- **Message** (little-endian, version 1): a 40-byte header (`ZPK` 1, kind 0 keyframe or 1 delta, flags, field count, schema id, sequence number, the sequence number a delta applies to, record count, removed count, body length, the time it was made in microseconds since 1970), then the removed ids (u32 each), the ids, and one column per field (each record's value in that field's width), each padded to 4 bytes: a struct of arrays, so each field decodes in one pass. With `compress: true` each column is split into byte planes (all values' low bytes, then the next byte, ...) and the body is deflated (miniz_oxide, in every runtime): neighbouring values share high bytes, which deflate then finds. `pack.info(msg)` reads a header (`Ok({kind, seq, base, count, removed, schema, compressed, body, bytes, time})`). `pack.bytes(data)` makes `Bytes` from text, a list of bytes or a u8 tensor.
- **Decoder.** `pack.decoder(schema)`; `d.apply(msg)` takes `Bytes`, a list of bytes or a u8 tensor and gives `Ok({applied, kind, seq, added, changed, removed, count, time, age, bytes})` (`age`: seconds since the message was made), or `Err` for data that is not such a message, is cut short, does not inflate, or is of another schema. A keyframe replaces the state (an older keyframe than the state is skipped); a delta applies only to the state of the message it follows: after a missed message, deltas give `applied: false` with `why` and `d.synced` is false until the next keyframe, so a server may leave messages out for a slow page (`slow: "drop_oldest"` or `"drop"`). Removed records leave their row to the last record (rows stay packed); `d.touched` (i64 tensor) lists the rows the last message wrote, `d.row(id)` gives a record's row. `d.tensor(field, dtype: f32)` gives the field as a tensor of one axis, one value per record in row order (`dtype: f64` for values in f64, `i64` for the stored whole numbers); `d.tensors()` gives every field and `id`. Tensors are made from the columns in one pass each and kept until the next message. Properties `seq`, `count`, `synced`, `skipped`, `time`, `ids`, `touched`, `schema`.
- **Bytes and WebSockets.** `Bytes` (`b.len`, `b.list()`, `b.tensor()` (u8), `b.text()`) is a block of bytes kept as one piece. `ws.send`, `app.publish`/`srv.publish` and `ws.publish` send it (and a u8 tensor) as one binary message; `ws.recv(bytes: true)` gives a binary message as `Bytes` instead of a list of numbers (text stays `str`); `base64_encode` and the other calls that take a list of bytes take `Bytes` too.
- **In a page** (`zyth build --target web`), `use zyth.net` has `net.websocket(url)`: the browser's WebSocket (a path or an `http(s)`/`ws(s)` URL; `http(s)` and paths become `ws(s)` on the page's host), with `send(text, Bytes, a list of bytes or any value as JSON)`, `recv(timeout:, bytes:)`, `close(code)` and `url`, `state`, `closed`, `close_code`. Messages wait in the page's loader until the program takes them; a binary one is copied once, whole, into the runtime's memory, where `d.apply` reads it. `recv` waits through JSPI (a `WebAssembly.Suspending` import, as on-demand files do): the loader now makes the entry points promising without a GPU too. In browsers without JSPI (Safari before 27 without WebGPU) `recv(timeout: 0)` takes what has come without waiting and a waiting `recv` is an error that says so; the asyncify build lists the wait among its imports (scripts/build-playground.sh), not tried in Safari. Since 2026-12-22 (STATUS item 209) a page also has `net.get`, `net.post`, `net.put`, `net.delete` and `net.fetch` (the same arguments natively: `headers:`, `body:` as text, `json:`, `timeout:`; `fetch` gives `Ok`/`Err` instead of stopping): the browser's own `fetch`, waited for through JSPI like `recv` (without JSPI the call is an error that says so). The answer has `status`, `ok`, `headers`, `url`, `text()`, `json()` and `bytes()`, its body copied once into the runtime's memory as raw bytes, so range reads work in a page: `geo.pmtiles.open("https://.../x.pmtiles")` and `grib.remote.fetch(url, [...])` run there unchanged (a relative URL is taken from the page's address; another site must allow the page by CORS, as NOAA's and Protomaps' buckets do, including the `Range` header). The browser sets `User-Agent` and refuses a few headers itself. Checked by crates/zyth-cli/tests/web_fetch.rs: three PMTiles archives read by range requests in headless Chromium, with and without WebGPU, print what `zyth run` prints. The rest of `zyth.net` (servers, sockets, mail) stays out of pages.
- **Zero copy, how far.** The message crosses from JavaScript into the runtime once (WebAssembly cannot read a JavaScript buffer in place); `d.apply` then reads every field's column in one pass into the decoder's state, and `d.tensor` fills the tensor's own buffer in one pass. There are no values per aircraft on the way (no list, map or number objects). Tensors cannot be a view over the message's bytes: their storage holds f32, f64, i64 or bool values (quantized i32/i16 fields have to be widened or scaled anyway).
- **Checked:** unit tests in pack.rs (quantizing at the stated precision, wrap and "no value", keyframes, deltas with additions, changes, removals and partial updates, a missed delta and the keyframe after it, another schema's message, cut-short data, byte planes, compressed and not); tests/app/sockets/live_pack.zyth (golden test `live_pack_keyframes_deltas_and_stalled_clients`, on the event loops and with `ZYTH_NET_IO=threads`): 15,000 invented aircraft decode within half a step of what was sent (lat/lon 0.5e-7 degrees, altitude 12.5 ft, speed 0.05), a delta of a tenth of them is under a fifth of the keyframe, and over one server a fast client applies all 100 deltas of 15,000 aircraft while a client that stopped reading stays open on `/live` (`slow: "drop_oldest"`: messages thrown away for it, at most `max_buffer` waiting) and is cut off on `/strict` (`slow: "close"`). crates/zyth-cli/tests/live_aircraft.rs runs examples/live-aircraft: an invented feed in OpenSky's `/states/all` shape (make_feed.zyth, 2,000 aircraft, 12 snapshots, some landing, some taking off, some without altitude) replayed by server.zyth as deltas and keyframes; Zyth's native client and the page (page.zyth, built `--target web`) in headless Chromium, with WebGPU (SwiftShader) and without it, print the same 16 lines (every message's kind, sequence number and counts, then the tensors' shapes and sums, tests/web/live/live.out).
- **Measured** (this machine, one thread): 15,000 aircraft make a keyframe of 345,040 bytes (116,569 with `compress: true`, 34%), a delta of a tenth of them 34,540 bytes (14,370 compressed); `e.update` of all 15,000 from tensors 3.4 to 4.4 ms (11 ms with compression, the deflate included), a keyframe 0.3 ms (7.5 ms compressed). Decoding a keyframe of 15,000 into the decoder: 0.9 ms natively, 1.1 ms in Chromium's WebAssembly (1.25 and 1.8 ms compressed); all nine tensors after it 0.15 to 0.2 ms; a delta of 1,500 0.1 to 0.3 ms. Fan-out: see the "Live aircraft" table in bench/websocket/README.md and STATUS item 205.
- **Varint deltas (2026-12-22).** `pack.encoder(schema, varint: true)` writes deltas with a change mask per record (one bit per field) and only the fields that changed, each as the LEB128 varint of its zigzag-coded difference from the value the decoder holds (a `wrap` field the shorter way round; an added record all its fields, from 0), flag bit 2 in the header (`pack.info(m).varint`). Keyframes stay in columns; any decoder reads both. Measured on examples/live-aircraft's invented feed (15,000 aircraft, a snapshot every 10 s, every aircraft moving): 11 deltas of 3,770,872 bytes in columns, 2,113,931 with varints (56%); compressed 1,461,494 and 1,165,107 (80%); decoding one 0.75 ms (1.5 compressed); the decoder ends in the same state as one fed the column deltas. On a unit test's second-by-second motion (1,500 aircraft, one in ten unchanged): 39% fewer bytes uncompressed, 4 times fewer compressed.
- **Not done:** ids are still 4 bytes each (not delta-coded), zstd (not in the browser build), a JavaScript-only decoder for `--target npm-jsx` pages (their tensors live in WebAssembly anyway), Safari's asyncify build not run.

### 19.6 Server pieces: templates, cookies and sessions, databases

```zyth
use zyth.net
use zyth.net.{server}
use zyth.db.{sqlite}
use zyth.template
use zyth.fs

let db = sqlite.open("app.db")
db.migrate("migrations")                      // 001_users.sql, 002_posts.sql, ... applied once each
server(port: 8080) { app ->
    app.use(net.sessions(secret: fs.read("session.key").unwrap()))
    app.get("/") { req ->
        let posts = db.query("select title, body from posts where user = ?", req.session.get("user") ?? "")
        net.response(html: template.file("views/home.html", { user: req.session.get("user"), posts: posts }))
    }
    app.post("/login") { req -> net.response(json: { ok: true }, session: { user: req.form()["name"] }) }
}
```

**Templates (`zyth.template`).** `template.render(text, values)` and `template.file(path, values)` (read once, and again when the file changes; `{% include "x.html" %}` is next to it) give text. `{{ name }}` and `{{ user.name }}` (fields of maps and structs, `items.0` of lists; `Some(x)` is `x`, `None` nothing) are escaped for HTML (`& < > " '`), so text from users cannot become markup; `{{ x | raw }}` is not. Filters: `raw`, `upper`, `lower`, `trim`, `len`, `json` (safe inside `<script>`), `url`. Blocks: `{% if x %}...{% else %}...{% end %}` (`if not x`; empty text, lists and maps, `0`, `false` and `None` are false), `{% for item in items %}` and `{% for key, value in map %}` with `loop.index` (from 1), `loop.first`, `loop.last`; `{# comments #}`. A template computes nothing: values are worked out in Zyth. A name the values do not have is an error, never empty text. Inline templates are raw strings (`r"<p>{{ name }}</p>"`), since `"{x}"` interpolates. When the template (its text, or its file next to the source) and the values (`{ title: t }`) are written in the call, `zyth check` reports a template that does not parse (E0260) and a name the values do not have (E0261, also in included files). `template.escape(text)` escapes text for other uses. Not handled: escaping for JavaScript code, CSS or URLs in attributes beyond `url` and `json`.

**Cookies and sessions (`zyth.net`).** `req.cookies` (a map) and `req.cookie(name)` (`?str`) read the request's cookies; `net.cookie(name, value, max_age:, path: "/", domain:, http_only: true, secure: false, same_site: "Lax")` makes a `Set-Cookie` value for `net.response(cookies: [...])` (names and values a cookie cannot hold are refused, as is `SameSite=None` without `secure`). `app.use(net.sessions(secret:, name: "zyth_session", max_age: 1209600, secure: false, same_site: "Lax"))` gives every request `req.session`, a map (`{}` without one); `net.response(..., session: {...})` stores a new session and `session: {}` ends it. Sessions live in the browser, as signed cookies: base64url of `{"d": data, "e": expiry}`, a dot, and its HMAC-SHA256 under the secret (RustCrypto's `hmac`, compared in constant time). A changed, expired or otherwise signed cookie gives `{}`. The secret must have 32 characters or more. Sessions are signed, not encrypted: keep ids in them, not secrets, and under about 4,000 bytes. `secret:` may be a list, newest first: the first signs, every one is accepted, and a session signed with an older one is signed again with the first on its next response, so a key can be replaced without signing anyone out (drop the old key after `max_age`). `store: "memory"` (this process; lost on restart) or `store: db` (a database from `zyth.db`; table `zyth_sessions` with id, data as JSON and expiry, made when missing; expired rows removed now and then) keeps the data on the server and only a signed random id (24 bytes from the operating system) in the cookie: `session: {}` deletes the row, so the session ends wherever its cookie is, and every new session gets a new id (a login cannot be fixed to an id chosen beforehand). `app.use(net.csrf(except: ["/hooks/"]))`, after `net.sessions`, protects against cross-site requests: `req.csrf_token` (`?str`) is the session's token (made the first time a handler reads it, and kept in the session under `_csrf`, also across a login); POST, PUT, PATCH and DELETE requests must send it back in the header `X-CSRF-Token` or the form field `_csrf` (urlencoded or multipart), compared in constant time, and a request the browser marks `Sec-Fetch-Site: cross-site` is refused even with it; a refusal is a 403 with the reason. Paths starting with an `except:` prefix are not checked (webhooks that prove themselves another way).

**Databases (`zyth.db`).** `sqlite.open(path)` (`":memory:"` for one in memory; SQLite is built into `zyth` and `zyth-rt-db`) and `postgres.connect("postgres://user:password@host:5432/db?sslmode=require", ca: pem_text)` (or `host:`, `port:`, `user:`, `password:`, `database:`, `tls:`), and `mysql.connect("mysql://user:password@host:3306/db?ssl-mode=REQUIRED", ca: pem_text)` (MySQL 5.7 and later, MariaDB; also `mariadb://`), give a database with `db.query(sql, params...)` (a list of maps from column to value), `db.first(...)` (`?` one row), `db.value(...)` (`?` the first column of the first row), `db.exec(...)` (rows changed), `db.batch(sql)` (several statements, no parameters), `db.transaction { tx -> ... }` (committed when the block ends; an error or an `Err(..)` result undoes it), `db.migrate(dir)`, `db.close()`, `db.last_id` (SQLite and MySQL), `db.kind` and `db.pool` (`{size, open, idle}`). **Pools.** `pool: n` on `postgres.connect`, `mysql.connect` and `sqlite.open` (a file; it is then put in WAL mode) keeps up to n connections, opened as they are needed (default 1). Each call takes a free connection for its duration and a task waits when none is free; a transaction keeps one connection for its block, and calls on the database from inside the block (by `tx` or by `db`) use that connection. A connection that was lost is dropped and a new one opened for the next call; one that waited more than a second in the pool is checked with a round trip first (a PostgreSQL Sync, a MySQL ping), so a server restart or an idle timeout does not fail the next call. **COPY (PostgreSQL).** `db.copy_in("COPY t (a, b) FROM STDIN", rows)` sends rows (a list of lists of values, written in COPY's text format with tabs, newlines and backslashes escaped and `None` as NULL; or COPY text itself) and gives the number copied; `db.copy_out("COPY (SELECT ...) TO STDOUT")` gives the rows as lists of `?str` (`text: true`: the COPY text). **LISTEN/NOTIFY (PostgreSQL).** `db.notify(channel, payload)` (text, or any value as JSON) and `let l = db.listen("jobs", ...)`, a listener on a connection of its own: `l.next(timeout: 5)` gives the next notification `{channel, payload, pid}` or `None` when the time passes (no timeout: it waits); `l.listen(ch)`, `l.unlisten(ch)`, `l.close()`, `l.channels`. When the listener's connection is lost it connects again and listens again on its next `next` (`l.reconnects` counts it; notifications sent meanwhile are lost, as PostgreSQL does not keep them). Channel names are quoted identifiers, so any text works and none is SQL. SQL takes values only as parameters: `?` (both; PostgreSQL also `$1`), given after the SQL (or as `args: [...]`); `int`, `float`, `bool`, `str`, `None`, `Some(x)`, and lists and maps as JSON text. A file that uses `zyth.db` and builds SQL text from values, by interpolation or `+`, gets W0120. Results: integers, floats, text, `None` for NULL, bytes as lists of bytes; PostgreSQL `json`/`jsonb` as values, `numeric` as floats, other types (dates, times, UUIDs, arrays) as their text. Database errors (a broken constraint, a syntax error) are run-time errors with the database's message and code (a 500 in a handler). The PostgreSQL client is Zyth's own blocking protocol code on postgres-protocol, rust-postgres's message and authentication crate: SCRAM-SHA-256 (SCRAM-SHA-256-PLUS with channel binding over TLS), MD5, and clear-text passwords only over TLS; TLS by rustls with certificates checked against Mozilla's roots or `ca:`. The MySQL client is Zyth's own code of the MySQL protocol: `caching_sha2_password` (MySQL 8's default: the cached fast path, else the password over TLS or encrypted with the server's RSA key, OAEP) and `mysql_native_password` (MariaDB's); parameters go as server-side prepared statements in the binary protocol (the 64 most used kept per connection), `db.batch` sends several statements at once, `LOAD DATA LOCAL` requests are refused. `ssl-mode=` (or `tls:`) `DISABLED`, `PREFERRED` (the default: TLS when offered, certificate checked), `REQUIRED` (checked against Mozilla's roots or `ca:`, with the host name), or `VERIFY_CA` (checked against `ca:` without the name, for the certificates MySQL generates for itself). MySQL results: integers, floats (DOUBLE, FLOAT, DECIMAL), text, bytes for BINARY/BLOB, `JSON` as values (MariaDB stores JSON as text), dates and times as text (`2026-11-15 10:20:30.123456`), BOOLEAN as 0/1, an unsigned 64-bit number above the largest `int` as text. `sslmode=prefer` (the default) uses TLS when the server offers it and checks its certificate then; `require` refuses a server without TLS; `disable` never uses it. A transaction keeps the connection for its task until it ends; other tasks wait. `sqlite.open` needs `fs:read` and `fs:write` for the file and `postgres.connect` `net:<host>` when the project has `[permissions]`; the effects are `files` and `net`. Not yet: binary results, MariaDB's own TLS check without a CA (its 11.4 default certificate), connection-oriented LISTEN on MySQL (it has none).

**One SQLite pool per file, and busy databases** (implemented 2026-12-01). Every `sqlite.open` of the same file in a program gives a handle on one pool (the file is found by its full path, links resolved): two parts of a program, or a task that opens the file again, share its connections instead of opening more, so they take turns instead of failing with "database is locked". The largest `pool:` asked wins (the pool then goes into WAL mode), and `db.pool["shared"]` says how many handles are open. `db.close()` closes that handle (using it afterwards is an error); the connections close with the last handle. The first open's `busy:` applies. `db.transaction` on SQLite starts with `BEGIN IMMEDIATE`, so two transactions that read and then write never meet halfway (where SQLite fails one at once, whatever its busy wait). A statement SQLite still answers "busy" or "locked" after its own wait (`busy_timeout`, up to 1 s) is tried again with backoff (10 ms doubling to 1 s, slept in slices of 50 ms) until `busy:` seconds have passed (`sqlite.open(path, busy: 30)`, the default; 0 to 86400), outside transactions only (a statement in the middle of one is not repeated); then the error says how long it waited and what to write. Checked: six tasks reading then writing in transactions through two `sqlite.open` values of one file (all 120 transactions pass; on e33dc89 one failed with "database is locked" every run), and Python's `sqlite3` holding the file for 6.5 s (the write waits and succeeds; e33dc89 failed after 5 s). Programs elsewhere (another process) still have their own connections; SQLite's file locks keep them apart.

**Migrations.** `db.migrate("migrations")` applies the folder's `.sql` files whose names start with their number (`001_users.sql`, `2_posts.sql`; by number, two with one number are an error) and are not yet in the table `zyth_migrations` (number, name, SHA-256 of the file, time), each in its own transaction with its row. A file changed after it was applied is an error (add a new file instead). It returns the names it applied. Two programs migrating one database at once take turns (PostgreSQL's advisory lock, MySQL's `GET_LOCK`, SQLite's `BEGIN IMMEDIATE`). On MySQL, statements such as `CREATE TABLE` commit by themselves, so a failing file can leave the tables it made before the failure (its row is not written, so it runs again once fixed). (`zyth migrate` is the package-update command of Section 15.5; migrations are a library call.)

**Built programs.** Only `zyth`, `zyth-rt-db` (the lite runtime with `zyth.db`), on Linux `zyth-rt-db-static` (the same, statically linked) and on macOS and Windows `zyth-rt-db-min` (the same without the GPU, so no Metal or DirectX libraries load at start-up) carry SQLite, PostgreSQL and MySQL. `zyth build` picks `zyth-rt-db` for a program that mentions `sqlite`, `postgres`, `mysql` or `zyth.db`, and on Linux `zyth-rt-db-static` (on macOS and Windows `zyth-rt-db-min`) when such a program also loads no libraries (the rule of the other static runtime; 13.1 MB instead of 18.3 MB, and an SQLite program starts in 1.26 ms instead of 1.85 ms on the i9-9900K; on Windows 8.5 ms instead of 64 ms, on an M4 1.67 ms instead of 3.36) (`zyth` itself as the runtime if it also imports an npm package); every other program keeps the runtime it had (`zyth-rt`, `zyth-rt-lite`, or on Linux the static one), so it is no larger and starts no slower. Templates, cookies and sessions are in every runtime.

**Online backup, `VACUUM INTO` and a row stream (SQLite, implemented 2026-12-04, STATUS item 126).** `db.backup("copy.db", pages: 1024, pause: 0.0, check: false)` copies the live database with SQLite's online backup API, `pages` pages per step and `pause` seconds between steps, and gives `{path, pages, bytes, steps, restarts, snapshot, seconds}`. It reads through a connection of its own, so the program's tasks and other programs go on using the database. In WAL mode the copy is one read transaction (`snapshot: true`): it is the database as it was when the copy started, and writers are never blocked by it (WAL readers do not block writers). Not in WAL mode, no read is held between steps; a write by another connection makes SQLite start the copy again (`restarts`), and after three restarts the rest is copied in one step, during which writers wait. The copy is written to `copy.db.part-<pid>` and renamed when complete, so a copy cut short (an error, a time limit) never looks finished; `check: true` runs `PRAGMA quick_check` on it first. Copying a database onto itself is refused. A database in memory is copied from its one connection. `db.backup` inside a transaction is refused (E0205). `VACUUM INTO` works as SQLite has it: `db.exec("vacuum into ?", "compact.db")` writes a compacted copy (a read transaction on the pool's connection, so with `pool: 1` other tasks' calls wait for it; `db.backup` does not hold the pool). `db.rows(sql, params...)` gives the rows of a `select` one at a time as a `stream<map<str, any>>` (`for r in db.rows(...)`, `.next()`, `.map`, `.take`, ...): a thread reads them through its own connection and hands them over 256 at a time, so at most about 1,000 rows are held whatever the size of the result, and a `break` ends the read. The stream sees the database as it was when it started; the loop may write to the database meanwhile. A database file not in WAL mode is switched to WAL by its first `db.rows` (as `pool:` does), because in rollback-journal mode an open read keeps every writer waiting. A statement that would change the database is refused (use `db.exec`). The other databases also read a batch of 256 rows at a time (crates/zyth-interp/src/db_rows.rs; added 2026-12-05): on PostgreSQL and MySQL outside a transaction, through a connection of the stream's own, opened for it and closed with it (not one of the pool's, so the loop's calls go on through the pool, even with `pool: 1`): PostgreSQL through a cursor (`DECLARE ... NO SCROLL CURSOR`, then `FETCH 256`) in a read-only transaction, MySQL by reading the result row by row off the connection as the stream asks, so the server sends rows as they are taken. Inside a transaction (`tx.rows(...)`, or `db.rows` in the block), the stream reads on the transaction's connection, sees the block's own changes, and the loop may use the transaction meanwhile: PostgreSQL through a cursor, MySQL through a read-only server-side cursor (`COM_STMT_EXECUTE` with a cursor, then `COM_STMT_FETCH`), SQLite through a statement stepped a batch at a time; the stream ends with the block (rows it already holds are given, then reading on is an error that says so). A SQLite database in memory has one connection: the stream steps a statement on it between the program's other calls (changes the loop makes to the table being read may or may not show up later in the stream, as SQLite defines it). An unfinished stream keeps its read until it is dropped (a `break` out of its `for`, or the end of the function that holds it); on PostgreSQL that read holds a lock on the table, so a `DROP TABLE` waits for it. Measured (tests/app/store/rows_memory.zyth, 350,000 rows of about 230 characters, 2 CPUs, `taskset -c 0,1`, peak memory by `/usr/bin/time`; an empty program 23 MB): `db.rows` peaks at 31 MB on a SQLite file and inside its transaction, 28 MB on PostgreSQL 17 (27-28 MB in a transaction), 27 MB on MySQL 8.4 (27 MB in a transaction), and on a database in memory at the database's own 130 MB; `db.query` peaks at 361-365 MB on each (463 MB in memory). Checked by tests/app/store/rows.zyth on SQLite (in memory and a file), PostgreSQL 17 and MySQL 8.4 (the golden test takes `ZYTH_TEST_POSTGRES` and `ZYTH_TEST_MYSQL`): every row once, parameters, writes inside the loop on a pool of one connection, `break` and then more calls, `next()`, a stream in a transaction that sees the block's ten new rows while the loop updates rows, a stream used after its block, a failed transaction, a refused `delete`, bad SQL. MariaDB was not run. Measured (tests/app/store/rows_memory.zyth, 350,000 rows of about 230 characters, 2 CPUs): a pass with `db.rows` peaks at 30 MB (30 MB for 35,000 rows; an empty program 24 MB) and takes 0.37 s, with `db.query` 364 MB and 0.54 s. Checked by tests/app/store/sqlite.zyth: a 9 MB database copied in 140 steps over 0.7 s while a task inserted a row every 2 ms (about 330 inserts during the copy, never more than 3 ms apart), the copy opening, passing `integrity_check` and matching the live rows; `VACUUM INTO`; streams with writes inside the loop, `break`, `next()`, errors.

### 19.6.1 Protection: security headers, CORS, rate limits (`zyth.net`)

```zyth
server(port: 8080) { app ->
    app.use(net.cors(origins: ["https://app.example.com", "https://*.example.org"], credentials: true))
    app.use(net.rate_limit(100, per: 60, paths: ["/api/"]))     // 100 requests a minute per client
    app.use(net.security(frame: "SAMEORIGIN"))                    // change a default header
    app.get("/") { req -> net.response(html: "<script nonce=\"{req.csp_nonce}\">start()</script>") }
}
```

**Security headers are on by default** (implemented 2026-12-01, item 91). Every reply gets `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY` and `Referrer-Policy: strict-origin-when-cross-origin`; HTML replies also get `Cross-Origin-Opener-Policy: same-origin` and a Content Security Policy, `default-src 'self'; script-src 'self' 'nonce-N' 'wasm-unsafe-eval'; style-src 'self' 'nonce-N'; img-src 'self' data:; object-src 'none'; base-uri 'self'; form-action 'self'; frame-ancestors 'none'`, where N is a fresh random value for each request (16 bytes from the operating system, base64url), given to the handler as `req.csp_nonce`. Scripts and styles from the server's own origin run; an inline `<script>` or `<style>` runs only when it carries `nonce="{req.csp_nonce}"`, so text that reaches the page by mistake cannot run as script. `'wasm-unsafe-eval'` lets pages compile WebAssembly (the WebAssembly half of `zyth.web.ui` and npm-jsx packages) without allowing `eval`. Pages Zyth writes work under this policy: `site.respond` of `zyth.web.ssr` puts the request's nonce on its scripts, and scoped `style(...)` CSS is added as a constructed style sheet, which the policy does not block. Over TLS replies also get `Strict-Transport-Security: max-age=31536000; includeSubDomains`. A header the handler sets itself is kept as it is. `app.use(net.security(csp:, hsts:, frame:, referrer:, nosniff:, coop:))` changes them: each is text or `false` (left out); `'nonce'` in a `csp:` text becomes this request's `'nonce-N'`. `net.security(false)` or `server(..., security: false)` sends none. The default CSP also limits `fetch` to the page's own origin (`connect-src` falls back to `default-src`): a page that calls another server says so, as `net.security(csp: "default-src 'self'; script-src 'nonce'; connect-src 'self' https://api.example.com")`.

**CORS.** `app.use(net.cors(origins:, methods:, headers:, expose:, credentials: false, max_age: 600))` says which other sites' pages may call the server from a browser. `origins` lists exact origins (`https://app.example.com`, no path), patterns with one `*` for any subdomain (`https://*.example.org`, not `example.org` itself), or `"*"` for any. A preflight (`OPTIONS` with `Origin` and `Access-Control-Request-Method`) is answered before any route: 204 with `Access-Control-Allow-Origin` (the origin itself, or `*` for any origin without credentials), `-Methods` (default GET, HEAD, POST, PUT, PATCH, DELETE), `-Headers` (the ones asked for, or only those in `headers:`), `-Credentials` and `-Max-Age`; an origin, method or header not allowed is a 403 saying which. Other replies to a listed origin get the same `Allow-Origin` and `Allow-Credentials` and `Access-Control-Expose-Headers` (`expose:`), with `Vary: Origin`. `origins: "*"` with `credentials: true` is refused (any site could then act as the signed-in user), at run time and by `zyth check` when written in the call (E0298).

**Rate limits.** `app.use(net.rate_limit(requests, per: 60, burst:, by: "ip", paths: [...]))` gives each client a token bucket: `requests` per `per` seconds, up to `burst` at once (default `requests`). `by:` is `"ip"` (the connection's address), `"x-forwarded-for"` (the last address in that header: what the nearest proxy saw; use it only behind a proxy that sets it), `"header:X-Api-Key"` (a header's value), or a function of the request giving text (a user id); a request with no key (no header, `None`) is not limited. `paths:` limits only paths with those prefixes. Answers carry `RateLimit-Limit`, `RateLimit-Remaining`, `RateLimit-Reset` (seconds until the bucket is full) and `RateLimit-Policy: N;w=S`; a request over the limit is a 429 with `Retry-After` (seconds until one token is back). Preflights are not counted. The buckets live in the process (one server; a restart forgets them); clients whose bucket is full again are forgotten when more than 10,000 are kept.

CSRF protection for forms and scripts is `net.csrf()` (Section 19.6). Checked: tests/web/server/protect.zyth (every header, CORS answer, limit and refusal above) and, in headless Chromium (Chrome for Testing 151; browser_rules.zyth with browser_rules.mjs): the inline script with the nonce runs and the one without it is blocked and reported by the browser; a page on `http://localhost:A` reads a JSON reply from `http://127.0.0.1:B` with a cookie and an allowed custom header (after a preflight) and is refused for a header not allowed and by a server that does not list it.

### 19.6.2 Sign-in: OAuth 2 and OpenID Connect, passkeys, tokens, passwords (`zyth.net.auth`, `zyth.crypto`)

```zyth
use zyth.net.{server, auth}

server(port: 443, host: "0.0.0.0", tls: { domains: ["shop.example"], email: "me@shop.example" }) { app ->
    app.use(net.sessions(secret: env("SESSION_SECRET").unwrap(), store: db))
    app.use(auth.oidc("google", client_id: gid, client_secret: gsecret, redirect: "https://shop.example/auth/google/callback"))
    app.use(auth.oidc("github", client_id: hid, client_secret: hsecret))
    app.use(auth.oidc("work", issuer: "https://login.example.com", client_id: wid, client_secret: wsecret,
        on_login: { u -> if u["email_verified"] == true { Ok(u) } else { Err("verify your email first") } }))
    app.use(auth.passkeys(rp_id: "shop.example", rp_name: "Shop", store: db))
    app.get("/") { req -> match req.user { Some(u) => "hello {u["name"]}", None => net.response(status: 302, headers: {"Location": "/auth/google/login?next=/"}) } }
}
```

**OAuth 2 and OpenID Connect** (implemented 2026-12-01, item 91). `auth.oidc(provider, client_id:, client_secret:, redirect:, scopes:, params:, on_login:, after: "/", name:)` signs people in with the authorization code flow and PKCE (RFC 7636, S256). `"google"`, `"microsoft"` (`tenant:`, default `"common"`) and `"github"` are known; any OpenID provider works with `issuer:` (its endpoints come from `{issuer}/.well-known/openid-configuration`, whose `issuer` must be the one given; https, or plain http on localhost for tests). The middleware answers `GET /auth/NAME/login` (`?next=/path` says where to go afterwards; only paths on this site), `GET /auth/NAME/callback` and `POST /auth/logout`. The login keeps `state`, `nonce` and the PKCE verifier in the session (so `net.sessions` must come before it: W0198), for 10 minutes and one use. The callback checks `state` (constant time), trades the code for tokens (the secret by HTTP Basic or in the form, as the provider says it takes it), and checks the ID token as OpenID Connect Core section 3.1.3.7 says: its signature with the provider's key (JWKS, fetched when first needed, again after an hour, and again when a token names an unknown key), `iss` (Microsoft's shared tenants: the `{tenantid}` of the token's `tid`), `aud` (this client), `azp`, `exp`, `nbf` and `iat` (60 s of clock skew), and `nonce`. GitHub has no ID tokens: the user comes from `api.github.com/user` (and `/user/emails` for a verified primary address). The session then holds the user, `req.user` (`?map`): `provider`, `sub`, `id` (`provider:sub`), `email`, `email_verified`, `name`, `picture`, `claims` (all of the ID token's claims, and userinfo's when the token lacks email or name; GitHub: its user object, and `login`). `on_login:` sees that map first and gives it back (changed, as from the program's own user table), or `Err(reason)` to refuse (403). Every session written gets a new id with a server-side store (Section 19.6), so a session id cannot be fixed before sign-in. `endpoints: {authorize:, token:, userinfo:, jwks:}` replaces endpoints (for providers without discovery, and for tests). Signatures are checked by `ring`: RS256/384/512, PS256/384/512, ES256, ES384 and EdDSA (`algorithms:` narrows them); `none` and critical header fields are refused. **Tokens and signing out at the provider** (2026-12-22): `keep_tokens: true` keeps the user's access, refresh and ID tokens on the server, in this process's memory under a random id that the session holds as `_tok` (never in the cookie, which the browser can read; lost when the server restarts); `auth.user_token(req)` gives `Ok(access_token)`, refreshed at the token endpoint with the refresh token when it expires within 30 s (a new refresh token replaces the old), or `Err(why)`. `provider_logout: true` (implies `keep_tokens`) makes `POST /auth/logout` also revoke the refresh token at the provider's `revocation_endpoint` (RFC 7009) and send the browser to its `end_session_endpoint` (OpenID Connect RP-Initiated Logout: `id_token_hint`, `client_id`, `post_logout_redirect_uri` = this site's `after`/`next`), both found by discovery or given as `endpoints: {end_session:, revocation:}`. With several providers set up, `/auth/logout` is answered by the one the user signed in with.

**Bearer tokens.** `app.use(auth.jwt(issuer:, audience:, jwks:, algorithms:, required: true, paths:))` checks `Authorization: Bearer` JWTs (from an OpenID provider, found by its discovery document, or `jwks:` as an address or the key set itself) on the paths given (default all): signature, `iss`, `aud`, `exp`, `nbf`, `iat`; `req.user` is then `{sub, claims, email?, name?, scope?}`. A missing or bad token is a 401 with `WWW-Authenticate: Bearer error="invalid_token", error_description="..."`; with `required: false` a request without a token passes with no user. `audience:` is required (E0299 when it is left out in the call).

**Passkeys (WebAuthn).** `app.use(auth.passkeys(rp_id:, rp_name:, origins:, store:, user_verification: "preferred", algorithms: ["ES256", "EdDSA", "RS256"], signup: true, timeout: 300, path: "/auth/passkey"))` registers passkeys and signs in with them (WebAuthn Level 2). It serves `/auth/passkey.js`, which gives pages `zythPasskey.register(name, displayName)` and `zythPasskey.login()` (it sends the CSRF token of a `<meta name="csrf-token">` tag when there is one), and the JSON routes behind them: `POST /auth/passkey/register/options`, `/register`, `/login/options`, `/login`. Registration adds a passkey to the signed-in user (`req.user`'s `id`), or with `signup: true` makes a new account named by the page (`passkey:` and 16 random bytes). The challenge (32 random bytes) is kept in the session for one use. The server checks what WebAuthn section 7 lists: `clientDataJSON`'s type, challenge, origin (one of `origins`, default `https://RP_ID`; plain http only on localhost) and `crossOrigin`; the RP id hash, user present and (when `"required"`) user verified; the algorithm offered; a passkey not registered before; on sign-in the signature over `authenticatorData` and the hash of `clientDataJSON`, the user handle, and the signature counter (a counter that did not grow means a copied authenticator: refused). Attestation is not asked for (`none`); a packed self-attestation is checked, other statements are not. `store:` is `"memory"` or a database (`zyth.db`; table `zyth_passkeys`). The middleware value has `credentials(user_id)` (each passkey's id, algorithm, counter, transports, times) and `remove(credential_id)`. Signatures are checked by `ring`; CBOR is read by a small reader of its own (definite lengths, 16 levels at most).

**Passwords.** `crypto.password_hash(password, memory: 19456, time: 2, parallel: 1)` hashes with Argon2id (RFC 9106; RustCrypto's `argon2` 0.6.0) and a random 16-byte salt and gives the PHC text (`$argon2id$v=19$m=19456,t=2,p=1$...`) to keep; the defaults are OWASP's first choice. `crypto.password_verify(password, hash)` gives `bool` (Argon2id, Argon2i or Argon2d hashes with the settings written in them); `crypto.password_needs_rehash(hash, memory:, time:, parallel:)` is `true` when the hash used another algorithm or weaker settings (hash again at the next sign-in). One hash with the defaults took 30 ms on the i9-9900K (argon2-cffi, the reference C code: 34 ms; both measured with other jobs running), and so does a check.

**Accounts with passwords** (implemented 2026-12-22, STATUS item 192). `let accounts = auth.passwords(store: "memory", path: "/auth/password", signup: true, min_length: 8, on_signup:, on_reset:, reset_minutes: 30, reset_url: "/reset")` then `app.use(accounts)` (after `net.sessions`) answers JSON `POST`s: `/signup` `{email, password, name}` (409 for an address that has an account; 400 with `fields` for a bad address or a short password), `/signin` `{email, password}` (401 "wrong email or password" either way: an unknown address costs the same Argon2id check as a wrong password), `/reset/request` `{email}` (the same answer for every address; for one with an account, `on_reset` gets `{email, name, token, link, expires}` to send, `link` being `reset_url?token=...`), `/reset` `{token, password}` (a token is 32 random bytes kept as its SHA-256 for one use and `reset_minutes`; using one ends the account's other links). A sign-in puts the user in the session (`req.user`: `provider: "password"`, `id: "password:..."`, `email`, `name`, `roles`). Passwords are Argon2id hashes (OWASP's settings, as `crypto.password_hash`). `on_signup:` sees a new account first and gives it back with `roles`, or `Err(reason)` (403). `store:` is `"memory"` or a database (`zyth.db`; tables `zyth_accounts`, `zyth_password_resets`). The value has `add(email, password, name:, roles:)` (accounts the program makes, such as the first admin), `grant(email, role)`, `revoke(email, role)` and `accounts()`. The routes take JSON only and refuse `Sec-Fetch-Site: cross-site`. Pages use them through `SignIn`, `SignUp`, `ForgotPassword` and `ResetPassword` (14.5 "Sign-in in pages"); `app.api()` serves `GET /api/_session` (the user and the CSRF token) and `POST /api/_signout` (left out of the OpenAPI description and the clients written from it: they are the pages' own plumbing), and `@api(auth: "user")` / `@api(auth: "admin")` refuse callers without a user (401) or the role (403).

Checked: RFC 9106's Argon2id vector, RFC 7515's RS256 and ES256 JWS examples, ID tokens made with ring (every claim rule above, a changed token, `alg: none`), clientDataJSON and flag rules, and CBOR from RFC 8949's examples, as unit tests; Python's argon2-cffi 25.1.0 verifies Zyth's hashes and Zyth verifies argon2-cffi's (passwords.zyth); against **Dex v2.41.1** in Docker (a real OpenID provider; containers.sh): the whole flow with PKCE with Python's requests in the browser's place (Dex's login form, its redirects, the callback, the session), the callback replayed and a forged state refused, sign-out, and Dex's ID tokens as bearer tokens for `auth.jwt` (a changed signature refused); the GitHub and Microsoft presets against stand-ins in signin_fakes.zyth (GitHub's code exchange and user API; EdDSA ID tokens from a `{tenantid}` issuer); passkeys with **Chromium's virtual authenticator** (Chrome for Testing 151, DevTools protocol, WebAuthn domain; passkeys.mjs): ES256, RS256 and EdDSA passkeys each registered, used to sign in after sign-out, refused when registered twice and when copied to another authenticator with an older counter. Not done: Google's and Microsoft's real endpoints were not used (no accounts; their discovery documents are the standard ones, and the `{tenantid}` rule is tested); refresh tokens are not kept (the session lasts as long as `net.sessions` says); front- or back-channel logout at the provider; attestation formats other than packed self-attestation; WebAuthn's conditional UI (`mediation: "conditional"`).

**Machine-to-machine tokens (added 2026-12-21, STATUS item 206, Hyper Radar HR8).** The sign-in above is for people; a program that calls an API in its own name uses the client credentials grant (RFC 6749 section 4.4). `auth.client_credentials(token_url, client_id:, client_secret:, env:, scope:, audience:, params:, send: "form", refresh_before: 60, timeout: 15)` gives a `Tokens` value; `net.get(url, auth: tokens)` (and `post`, `put`, `delete`, `request`, `fetch`) sends `Authorization: Bearer <token>`.

```zyth
use zyth.net
use zyth.net.{auth}

let opensky = auth.client_credentials("https://auth.opensky-network.org/auth/realms/opensky-network/protocol/openid-connect/token", env: "OPENSKY")
let r = net.get("https://opensky-network.org/api/states/all?lamin=30&lomin=-90&lamax=36&lomax=-82", auth: opensky)
print(r.headers["x-rate-limit-remaining"] ?? "?")
```

- **Credentials** come from `client_id:` and `client_secret:` (read from the environment or a secrets file by the program) or `env: "NAME"` (`NAME_CLIENT_ID` and `NAME_CLIENT_SECRET`); the token endpoint must be `https://` (plain `http` only on localhost, for tests). `send: "form"` (the default) puts the id and secret in the request body, as OpenSky's Keycloak and most providers take them; `send: "basic"` sends them as HTTP Basic (form-encoded first, RFC 6749 section 2.3.1). `scope:` (text or a list, joined by spaces), `audience:` (Auth0 and others) and `params:` (more form fields) go with the request. Neither the secret nor the token is ever shown: `print(tokens)` gives `<Tokens for ID from URL>`.
- **Caching and refresh:** the first call fetches a token; it is kept until `refresh_before` seconds (60) before its `expires_in` (a number, or text holding one; without `expires_in` it is kept until a 401), then fetched again. Callers waiting meanwhile share the one request (a lock around the fetch). If the server also gave a `refresh_token` (RFC 6749 says it should not for this grant, but some do), it is tried first, and the credentials again when it fails. A fetch that fails while the old token has not yet expired gives the old token (and keeps the error in `t.last_error`).
- **A 401:** when the API answers 401 to a request made with `auth:`, the token is dropped, a new one fetched, and the request sent once more; its answer, whatever it is, is the result (OpenSky's documentation: "A 401 Unauthorized response means the token has expired - request a new one and retry").
- **Errors:** a token endpoint's refusal is `Err` with its status and RFC 6749 section 5.2's `error` and `error_description` (`the token endpoint ... answered 401: invalid_client: ...`), as are an answer that is not JSON or has no `access_token`, and a server that cannot be reached; inside `net.get(..., auth:)` that error stops the request (E0901, so `net.fetch` gives it as an `Err`).
- **The value:** `t.token()` (`Result<str>`), `t.headers()` (`Result` of `{"Authorization": "Bearer ..."}` for other clients), `t.invalidate()`; properties `expires_at` and `expires_in` (`?float`, seconds since 1970 and seconds left), `fetched` (tokens fetched so far), `valid`, `scope` (`?str`, as granted), `token_type`, `last_error`, `client_id`, `token_url`. A `Tokens` value may be shared between tasks.
- **OpenSky** (its REST documentation, read 2026-12-22): only the client credentials flow is accepted (no more username and password); the token endpoint is `https://auth.opensky-network.org/auth/realms/opensky-network/protocol/openid-connect/token` with `grant_type=client_credentials`, `client_id` and `client_secret` in the form, which is this call's default; tokens last 30 minutes. Credits are the poller's business: each of `/states/*`, `/tracks/*` and `/flights/*` has a daily allowance (4,000 for a standard user, 8,000 for an active feeder, 400 anonymous), `/states/all` costs 1 to 4 credits by the box's area, `X-Rate-Limit-Remaining` says what is left, and an exhausted allowance is a 429 with `X-Rate-Limit-Retry-After-Seconds`.
- **Checked:** crates/zyth-cli/tests/datanet.rs `http_cache_and_client_credentials_against_stand_ins` (tests/app/net/cache_oauth.zyth) against a token endpoint and an API written in Zyth in the same program: the token fetched once and reused, the API's 401 after another client took a newer token followed by a new token and a successful retry, a new token 1 s before a 3-second expiry, `invalidate`, Basic sending and a scope list, `expires_in` as text, a wrong secret's `invalid_client` error, and a request whose token cannot be had. Not run against OpenSky itself (no account, and no credentials are made for tests).

### 19.6.3 Seeing what a server does: traces, request logs, metrics (`zyth.trace`, `zyth.net`)

```zyth
use zyth.trace
trace.setup(service: "shop", endpoint: "http://otel-collector:4318")    // OTLP/HTTP
server(port: 8080) { app ->
    app.use(net.log())                     // one JSON line per request on standard error
    app.get("/cart/:id") { req ->
        let items = trace.span("load cart", attrs: {"cart.id": req.params["id"]}) { db.query(...) }
        net.get("http://stock/check")     // a client span; `traceparent` goes with it
        items
    }
    app.metrics()                          // GET /metrics, with request counts and durations
}
```

**Traces** (implemented 2026-12-01, item 92). `trace.setup(service:, endpoint:, protocol: "http/protobuf", sample: 1.0, headers:, attributes:, interval: 1)` turns tracing on for the program. Then every request a `zyth.net` server answers is a SERVER span named `METHOD /route` (the route's pattern), with the OpenTelemetry HTTP attributes (`http.request.method`, `url.path`, `url.scheme`, `http.route`, `http.response.status_code`, `server.port`, `network.protocol.version`, `client.address`, `user_agent.original`; status error for 5xx). Its parent is the request's W3C `traceparent` (with `tracestate` passed on), so a trace goes on from another service. Every `net` request made inside is a CLIENT span (`url.full` without user and password, `server.address`, `server.port`, the status; error for 4xx, 5xx and failures) and sends `traceparent` (and `tracestate`) unless the program sets its own. `trace.span(name, attrs:) { ... }` is a span of its own around a block (its value is the block's; a failure or an `Err` value marks it an error); `trace.event(name, attrs)` and `trace.attr(name, value)` add to the current span; `trace.current()` gives `Some({trace_id, span_id, sampled, traceparent})`. Spans are sent in batches (512) by a thread of their own every `interval` seconds as OTLP/HTTP to `endpoint` + `/v1/traces`, protobuf (`"http/protobuf"`, written by Zyth's own code from opentelemetry-proto's field numbers) or JSON (`"http/json"`); 429, 502, 503 and 504 are tried again twice. `trace.flush()` sends what is waiting now (also done when the program ends); `trace.stats()` gives `{sent, failed, dropped, queued, last_error}` (at most 20,000 wait; more are dropped and counted). `sample:` keeps that share of new traces, chosen by trace id; a request's parent decides for it. Without `endpoint:` the variables `OTEL_EXPORTER_OTLP_TRACES_ENDPOINT`, `OTEL_EXPORTER_OTLP_ENDPOINT`, `OTEL_SERVICE_NAME`, `OTEL_EXPORTER_OTLP_PROTOCOL`, `OTEL_EXPORTER_OTLP_HEADERS` and `OTEL_RESOURCE_ATTRIBUTES` are used, then `http://localhost:4318`; `endpoint: false` keeps spans in the program (the latest 10,000), for `trace.finished()` (each `{name, kind, trace_id, span_id, parent_id, status, message, seconds, attrs, events}`). The current span is kept per thread: a handler, the spans it opens and the `net` calls it makes share it; a `go` task starts inside the span it was started in (its spans, `net` calls and their server spans are in that trace, under it). `trace.setup` has the `net` effect. `protocol: "grpc"` sends spans as OTLP/gRPC (unary `TraceService/Export` over HTTP/2 without TLS, written by Zyth's own code: `endpoint: "http://collector:4317"`; `grpc-status` other than 0 counts as failed). `metrics: true` also sends the request metrics as OTLP/HTTP JSON to `/v1/metrics` (`http.server.requests`, a cumulative monotonic sum by `http.request.method`, `http.route` and `http.response.status_code`; `http.server.request.duration`, a cumulative histogram in seconds with the buckets of `/metrics`; servers count requests then even without `app.metrics()`; sent when they changed), and `logs: true` sends log records to `/v1/logs`: each `trace.log(message, level: "info", attrs: {...})` (also printed to stderr as a JSON line) and each `net.log` request line, with the trace and span they were written in (`OTEL_EXPORTER_OTLP_METRICS_ENDPOINT`/`_LOGS_ENDPOINT` override the places). Metrics and logs are not sent over gRPC (an error to ask). `trace.stats()` also gives `metrics_sent` and `logs_sent`.

**Request logs.** `app.use(net.log(format: "json", to: "stderr", skip: ["/health"]))` writes a line per request: `time` (UTC, RFC 3339 with milliseconds), `level` (info, warn for 4xx, error for 5xx), `msg`, `method`, `path`, `route`, `status`, `duration_ms` (from the request's arrival to its reply, microsecond resolution), `bytes_in`, `bytes_out`, `remote`, `user_agent`, `http_version`, `request_id`, and `trace_id`/`span_id` when tracing. `format: "text"` gives one readable line; `to:` is `"stderr"`, `"stdout"` or a file (appended; `fs:write` permission). The request id is the client's `X-Request-Id` (printable, up to 200 characters) or 12 random bytes as hex; it is sent back as `X-Request-Id` and is `req.request_id`. `req.route` is the pattern of the route that answers.

**Metrics.** With `app.metrics()` (Section 17.8) the server also counts its requests: `http_server_requests_total{method, route, status}` and the histogram `http_server_request_duration_seconds{method, route}` (OpenTelemetry's default buckets from 5 ms to 10 s); requests no route answered have `route=""`. Counters, timers and the uptime now have HELP lines.

Checked: W3C Trace Context's examples, OTLP's protobuf encoding and sampling as unit tests; trace_server.zyth (two servers, a span around a call, an incoming traceparent, a 503; spans in memory) and the same spans sent to the **OpenTelemetry Collector** 0.115.1 (contrib, in Docker, its OTLP/HTTP receiver and file exporter) as protobuf and as JSON, read back from its file: 13 spans in 4 traces with the right kinds, names, parents and status, the incoming trace id kept; and to **Jaeger** 1.64.0 (all-in-one, OTLP/HTTP), read back from its query API; protect.zyth (the log lines); metrics_http.zyth, read by prometheus_client 0.26.0's parser and passed by **promtool** (`check metrics`, Prometheus 3.0.1). Not done: OTLP over gRPC, metrics and logs as OTLP (only traces), span links, the context carried into `go` tasks, exemplars.

### 19.6.4 API descriptions and clients (`zyth.api`, `zyth openapi`)

```zyth
use zyth.api.{api}

/// Places an order and gives it back with its total.
@api(tag: "orders")
fn place_order(items: Item[], note: ?str = None) -> Order { ... }

server(port: 8080) { app ->
    app.get("/items/:name", item, summary: "One item")         // a named handler: its result type
    app.get("/search", returns: [Item], query: {"q": "str", "limit": "?int"}) { req -> ... }
    app.api()                                                    // POST /api/place_order, ...
    app.openapi(title: "Shop", version: "1.2.0")                 // GET /openapi.json
}
```

```text
zyth openapi app.zyth -o openapi.json          the description, without serving
zyth openapi client openapi.json --ts client.ts --zyth client.zyth
zyth openapi types their-api.yaml -o types.zyth
```

**`@api` functions** (implemented 2026-12-01, item 93; a first part of item 31). `app.api()` serves every function marked `@api` (the annotation of `zyth.api`) as `POST /api/NAME` (`prefix:` puts a path in front; `@api(path:, method: "GET", summary:, tag:)`): the body is a JSON object of the arguments by name, each checked and turned into its parameter's type (structs, enums by variant name, lists, maps, `?T`; defaults for those left out); a wrong, missing or unknown argument is a 400 saying which. The check is strict, at every depth: an `int` is a JSON number with no fraction (`3` or `3.0`, never `3.5` or `"3"`), a `float` a JSON number, a `str` or `char` JSON text, a `bool` `true` or `false` (`{"error": "take: \"n\": expected integer, found \"3\""}`); the code a page is built with makes the same checks before it sends. The result is sent as JSON (enums by variant name), `()` as 204, `Err(e)` as a 400 `{"error": e}`. With `method: "GET"` the arguments come from the query. A parameter of type `Request` is given the request. `app.api(f, g)` serves only those.

**OpenAPI.** `app.openapi(path: "/openapi.json", title:, version:, description:, servers:)` serves an OpenAPI 3.1 description of the server's routes; `zyth openapi app.zyth` runs the program until its first server is set up and writes the same description without serving (the program's code before `server(...)` runs). Paths become `/items/{name}`; types come from `@api` signatures, from a named handler's result type, or from `returns:`, `body:`, `query:` and `params:` given to the route (a type, `[T]`, or a type's name as text such as `"?int"`), with `summary:`, `description:`, `tags:`, `status:`, `id:` (operationId) and `hidden:`. Structs go into `components/schemas` (fields with a default or a `?T` type are not required), enums without fields become string enums, `?T` allows `null`, `{str: T}` is an object of T. The `///` comment of an `@api` function gives the summary (its first line) and the description. Sign-in middleware adds its routes and `securitySchemes` (`openIdConnect`, OAuth 2 for GitHub, bearer JWT); `auth.bearer` adds a bearer scheme.

**Clients.** `zyth openapi client SPEC --ts FILE` writes a TypeScript client: an `interface` or `type` per schema, and a `Client` class (`new Client({ baseUrl, headers, fetch, credentials })`) with one typed async method per operation (path parameters in order, then a `query` object, then the `body`); errors throw `ApiError` (`status`, `body`). It uses `fetch` only (no packages). `--zyth FILE` writes a Zyth module: structs and enums, `client(base, headers:, timeout:)` and one function per operation giving `Result<T, str>` (path and required query parameters in order, optional ones as `?T = None`; an inline request object's fields as parameters, as `@api` functions take them). Answers are turned into the types by `r.json(type: T)`, so an answer that does not fit is an `Err` naming what is wrong. `zyth openapi types SPEC` writes only the types. SPEC may be anyone's OpenAPI 3.0 or 3.1 file, or a Swagger 2.0 one, JSON or YAML (read by yaml-rust2 0.13.2). A Swagger 2.0 file is read as the OpenAPI 3.0 it means: `definitions`, `parameters`, `responses` and `securityDefinitions` become `components` (`basic` is HTTP basic, an oauth2 `flow` becomes `flows`), `host` + `basePath` + `schemes` the servers, a `body` parameter the request body and `formData` ones a form (multipart when there is a file) with the operation's `consumes`, a response's `schema` its content with `produces`, a parameter's type and rules its `schema` (`collectionFormat: multi` is `explode: true`), `type: file` binary text, `x-nullable` `nullable`. In 3.x files, `$ref`s to `components/schemas` become named types, inline objects and enums are named after where they are (`PetStatus`), `allOf` objects are merged, `oneOf`/`anyOf` of several types are `any` (TypeScript: unions), properties that are not Zyth names are left out of the Zyth struct (with a note), enums whose values are not names are `str`. Names the clients use themselves (`Client`, `Error`, `Result`, ...) get `Schema` added.

Also new for this: `net.get(url, redirects: false)` gives a 3xx answer itself; `r.json(type: T)` (T a type, `[T]` or a built-in type's name as text) checks the JSON against the type and gives a value of it; `net.url_encode(text)` percent-encodes for a path segment or query value; replies and `net.post(json:)` write enums by their variant's name (they were an error).

Checked: api.zyth served and called; its description is the same from `zyth openapi` and from GET /openapi.json, is kept as api.openapi.json, and passes **openapi-spec-validator** 0.9.0; the Zyth client written from it passes `zyth check` and works against the server; the TypeScript client passes **tsc 5.9.3 `--strict`** and works in Node 24 (type stripping); the OAI's petstore-expanded.yaml and the Swagger Petstore's OpenAPI 3.0 JSON (tests/web/server/specs, Apache-2.0) give Zyth modules that pass `zyth check` and TypeScript that passes tsc, and the petstore-expanded Zyth client's four calls pass **Prism 5.16** (Stoplight's mock server, which checks each request against the file) and read its answers. Not done: request bodies other than JSON (forms, files), several response types per operation (the first 2xx JSON one is used), `oneOf` with a discriminator as Zyth enums, OpenAPI's `style`/`explode` beyond repeated query names, Swagger 2.0 files. (Pages that call `@api` functions as plain function calls: 19.6.5.)

### 19.6.5 Full-stack Zyth: pages call `@api` functions

A page and its server are one project. A page (`zyth build --target npm-jsx`, `page` or `static`; React or `zyth.web.ui`) may `use` a module of its own folder, and calls the module's `@api` functions (19.6.4) as ordinary functions:

```zyth
// shop.zyth: the server's half
use zyth.api.{api}
pub struct Order { id: int, total: float, note: ?str = None }
@api
pub fn place_order(items: Item[], note: ?str = None) -> Order { ... }

// server.zyth
use shop
server(port: 8080) { app ->
    app.api()            // POST /api/place_order, ...
    app.files("dist")    // the built page
}

// page.zyth
use zyth.react.{div, button, use_state, Element}
use shop as api
@export
fn App() -> Element {
    let (msg, set_msg) = use_state("")
    return div {
        button(on_click: || {
            let o = api.place_order(items, note: Some("gift"))
            set_msg("order {o.id}: {o.total}")
        }) { "order" }
    }
}
```

**Checked on both sides.** `zyth check page.zyth` types the page against the module itself, so a field renamed on the server (`Order.total` to `sum`), a parameter renamed or a type changed is an error at the page's line before anything is built. The module may be named whole (`use shop`, `use shop as api`, then `api.place_order(...)`) or by its members (`use shop.{Order, place_order}`); its structs and enums are the page's types too (`api.Shape.Circle(r: 1.0)`, `Item { ... }`).

**The generated call.** In the page's JavaScript a call becomes a request to the route `app.api()` serves for the function (`POST /api/NAME` with the arguments as one JSON object by parameter name, or for `@api(method: "GET")` the query; `@api(path:)` is followed), and the function's body is not in the page. Arguments are encoded by the parameter types (enums by variant name or `{"$enum", "fields"}`, as the server reads them); left-out arguments take the server's defaults. The answer is checked against the declared result type before the page sees it: every field of a struct must be there with the right kind of value (whole numbers must be exact in JavaScript, up to 2^53), and enum variants must be the page's. So a server that changed after the page was built is an error naming the field (`the answer has no field "total" (Order.total): the server's Order is not the page's`) instead of `undefined` later. A function that gives `Result<T, str>` gives the page `Ok(v)` or `Err(text)`: the function's own `Err` (a 400 `{"error": ...}`), any other failed status, a server that cannot be reached and an answer that does not fit all become `Err`. Other functions throw a `ZythApiError` (`status`: the HTTP status, 0 when there was no answer). Parameters of type `Request` are the server's own and are not sent. `globalThis.ZYTH_API_BASE` puts an origin or path before the routes (default: the page's own origin, so a page served by `app.files` needs nothing).

**Tensors and shapes.** A parameter `x: tensor<f32, [B, 3]>` takes nested lists (`[[1.0, 2.0, 3.0], ...]`) in the page. The generated code checks the shape before sending (number of dimensions, fixed sizes, rows of equal length, numbers only, whole numbers for integer dtypes), and a named dimension must have one size across the arguments of a call (`x: [N, 2]` and `w: [N]`); the server makes the same checks (`app.api()` turns the lists into a tensor of the declared dtype and gives a 400 naming the dimension). OpenAPI describes such a parameter as nested arrays of numbers, sized where the size is a number. A tensor as a result is E0992: give `x.tolist()` with a list type.

**Where calls may be.** A call takes time, so it may be written where the page may wait: event handlers, `resource(|| ...)`, `effect(|| ...)`, `use_async(|| ...)`, and plain functions, which then wait too (they become `async`, and their callers await them). While a component is drawn it is E0130. Only `@api` functions are reachable: any other function of the module is E0991. Types that JSON cannot carry (functions, `Self`, types the page does not know), tensor results, a `Result` whose error is not `str` and a trailing block are E0992. Functions of the page that run in its WebAssembly half (they use tensors or models) cannot call the server (E0993): call the server from JavaScript code and pass the answer in.

**Serving the page.** `app.files(dir, prefix: "/", fallback: "index.html")` serves a folder beside the routes: GET and HEAD under `prefix`, a folder as its `index.html`, a path with no file and no dot in its last part as `fallback` (history routing; `fallback: ""` turns it off). `.` and `..`, backslashes, NUL and links that lead out of the folder are 404; names starting with `.` are served (`.well-known/`, a page's `.zyth/pkg/` modules) except the ones that hold secrets or version control (`.git`, `.hg`, `.svn`, `.env` and `.env.*`, `.ssh`, `.aws`, `.gnupg`, `.docker`, `.kube`, `.npmrc`, `.netrc`, `.pypirc`, `.htpasswd`, `.htaccess`, `.git-credentials`, `.gitconfig`), and `dotfiles: false` refuses every name starting with `.`, `dotfiles: true` serves those too (2026-12-22; before, every name starting with `.` was 404). Files are read at each request (a new build is served without a restart); `index.html` and the fallback are sent with `Cache-Control: no-cache`, others with an ETag (size and time; `If-None-Match` gives 304). Routes added by `app.api()` and `app.get(...)` come first. The folder needs read permission (E0701).

**Showcase.** `deploy/www/fullstack`: a React page (an 8 x 8 grid to draw on) calling a Zyth server that trains a small model when it starts (zyth.nn on the CPU, 6,822 parameters, about 3.5 s for 400 steps, 98-99% on fresh drawings) and serves `classify(cells: tensor<f32, [8, 8]>) -> Guess`, `example(kind: Kind)`, `train(more: int) -> Result<Info, str>` and `info()`. One program trains, serves the model and serves the page; it also runs built (`zyth build --release --aot server.zyth`). It needs a running server, so it is not part of the static zyth.io site. `check.mjs` drives it in headless Chromium.

**Measured** (2026-12-12, `bench/server/run.sh --runs 5 --secs 10`, case `zyth-api`: bench/server/zyth/api.zyth serves the benchmark's /json and /order as `@api` functions with typed parameters and struct answers, against the hand-written Zyth handlers, Go 1.27.1 net/http with encoding/json and Node 24.21 http; Intel Core Ultra 9 290HX Plus under WSL2, each server pinned to CPUs 0-3, the load generator to 8-15, 64 keep-alive connections, median of 5 runs, while other build jobs ran on the machine, load average 5-12). Requests/s and p99: /json `@api` 535k (0.30 ms), Zyth handlers 561k (0.28 ms), Go 292k (1.27 ms), Node 94k (1.31 ms), Node cluster of 4 294k (0.58 ms); /order `@api` 351k (0.43 ms), Zyth handlers 366k (0.41 ms), Go 224k (1.56 ms), Node 71k (1.78 ms), Node cluster 256k (0.75 ms). Checking and typing the arguments costs `@api` about 4% against handlers that read the JSON untyped. One machine over loopback, with other work running: an earlier session of the same script gave the same order (`@api` /order 385k, Go 245k, Node cluster 286k).

**Tests.** `crates/zyth-cli/tests/web_fullstack.rs` with `tests/web/fullstack`: the same calls in Node over HTTP and with `zyth run` as plain calls print the same text (structs, enums with and without fields, `?T`, defaults, GET text that reads as JSON, `Result`, tensors, maps, tuples, `()`); the checks of wire.zyth in both directions, against a server changed after the build and without a server; a renamed field and parameter failing `zyth check` on the page; E0991-E0993 and E0130 at their lines; a `zyth.web.ui` component with `resource` and a handler; tensors in OpenAPI; `app.files` (fallback, ETag, HEAD, traversal and links refused); the showcase in Chromium. Not done: calls from the page's server-side rendering (`--target static` renders with resources as `None`, so pages render first and call after hydrating), streaming answers, sending files, batching several calls in one request, and the WebAssembly half calling the server.


**One program from the database to the page (implemented 2026-12-22, STATUS item 185).** `zyth check` follows the types from the database's tables through the `@api` functions to the pages that call them:

```zyth
// shop.zyth, beside migrations/001_users.sql: CREATE TABLE users (id INTEGER PRIMARY KEY, name TEXT NOT NULL, email TEXT NOT NULL, age INTEGER, note TEXT);
use zyth.api.{api, table}

@table("users")
pub struct User { id: i64, name: str, email: str, age: ?i64, note: ?str = None }

@api
pub fn user(id: i64) -> User = User { id: id, name: "user{id}", email: "u{id}@example.com", age: Some(30) }
```

- **Tables.** `@table("users")` (zyth.api; `migrations: "db/migrations"` for another folder than `migrations` beside the file) makes a struct a row of a table: `zyth check` reads the folder's `.sql` files in name order (`CREATE TABLE`, `ALTER TABLE ... ADD/DROP/RENAME COLUMN`, `ALTER COLUMN ... TYPE`, `RENAME TO`, `DROP TABLE`; `--` comments) and every field must be a column of the table as the last file leaves it (`@column("user_name")` for another name). A column a migration renamed is E0994 at the field, with the fix (`zyth fix` renames the field); after the rename every use of the old name is an error, in the server and in each page that uses the struct (19.6.5 types the page against the module). A column that is not there is E0994 naming the table's columns; a table renamed or dropped E0994 (with the new name); a column whose type the field cannot hold is E0995 with the type to write (INTEGER: whole numbers or `bool`; REAL and NUMERIC: numbers; TEXT: `str` or an enum; BOOLEAN: `bool`; BLOB: `u8[]`), saying which migration changed it; a column that may be NULL needs an optional field (E0995, with the fix). Fields may be a subset of the columns.
- **Sent and read.** For the `@api` functions the pages checked together call (`zyth check page.zyth` checks the page and the modules it uses; give several files to check several pages), `zyth check` compares what the function's result type sends with what the pages read (through variables, `if let`, loops, and the value of `resource(|| ...)`, `use_async`, `derived`): fields no page reads are W0996 at the function (they are sent for nothing); a field a page reads that is optional or defaulted and that no `T { ... }` the module writes sets is W0997 at the page's call (it is always `None` or its default). A page that passes the result whole to a function counts as reading every field.

Tested by `one_program_from_the_database_to_the_page` (crates/zyth-cli/tests/web_framework.rs, tests/web/whole): the warnings on the page as it is; a migration renaming `users.name`, `zyth fix` renaming the field, and then the page's read and the server's struct literal failing at their lines; a retyped column, a column that may be NULL, a field that is no column, a renamed table. Not done: the column types are read from migration files only (not from a live database); `db.query` results are not typed from the SQL text; W0996/W0997 do not follow a `load(|| ...)`'s `.value` (only `resource`, `use_async`, `derived`, and direct calls).

### 19.6.6 The HTTP client's cache and User-Agent (`net.http_cache`, `net.user_agent`)

**Requirement (2026-12-21, STATUS item 213, Hyper Radar HR15).** api.weather.gov asks clients to send a User-Agent that identifies them (it answers 403 without one) and to honour its caching headers; Open-Meteo and other JSON services are polled the same way. The client should keep answers and ask again only with conditional requests.

**Implemented (2026-12-21).** crates/zyth-interp/src/net_cache.rs and net.rs.

```zyth
use zyth.net

net.user_agent("hyper-radar/1.0 (ops@hyper-radar.example)")
let cache = net.http_cache(dir: "cache/http", max_bytes: 64 << 20, stale_if_error: 600)
let r = net.get("https://api.weather.gov/points/33.52,-86.81", cache: cache, headers: {"Accept": "application/geo+json"})
print(r.cached)                       // "miss", then "hit" while fresh, "revalidated" after a 304
```

- **User-Agent:** every request of `net.get`/`post`/`put`/`delete`/`request`/`fetch` and of `zyth.s3` carries exactly one: `zyth/<version>` by default (the environment's `ZYTH_USER_AGENT` replaces it), the text given to `net.user_agent(text)` from then on (one line of ASCII; `net.user_agent()` gives the one in use), and a `User-Agent` in a request's own `headers:` instead of either (before, Zyth always sent `User-Agent: zyth` and a program's own header went out as a second one).
- **`net.http_cache(dir:, max_bytes: 64 MiB, disk_bytes:, stale_if_error: 0)`** is a private cache (RFC 9111) for one program; give it to GET requests as `cache:`. A stored answer is fresh until `Cache-Control: max-age` (less the `Age` it came with), or else `Expires` minus `Date`, or else (no `Expires` at all) heuristically a tenth of `Date` minus `Last-Modified`, at most a day (RFC 9111 section 4.2.2; 2026-12-22); while fresh it is the answer, and no request is made (`r.cached == "hit"`). A stale answer with an `ETag` or `Last-Modified` is asked for again with `If-None-Match` / `If-Modified-Since`; a 304 gives the stored body with the 304's headers merged in and its freshness renewed (`"revalidated"`); anything else replaces it (`"miss"`). Answers with `no-cache` are always asked again, `no-store` answers are never kept (and remove a stored one), `Vary` is honoured (the request headers it names must match; `Vary: *` never matches), and statuses 200, 203, 204, 300, 301, 308, 404, 405, 410, 414 and 501 are kept when they have a validator or a freshness. A request with its own `If-None-Match`, `If-Modified-Since`, `Range` or `Cache-Control: no-store` bypasses the cache; `Cache-Control: no-cache` or `max-age=n` on the request asks for a fresher answer. `stale_if_error: s` lets a stored answer up to s seconds past its freshness stand in when the server cannot be reached or answers 5xx (`"stale"`, RFC 5861). Requests without `cache:` give `r.cached == ""`.
- **Memory and disk:** answers are kept in memory, least recently used first out past `max_bytes`; with `dir:` each is also written there (`<hash>.body`, then `<hash>.json` describing it, each through a temporary file and a rename), so a new cache value over the same folder, in a restarted program, finds them. `disk_bytes: n` keeps the disk copies to n bytes: after each answer is written, the least recently written pairs go until the folder's answers fit (the one just written stays; 2026-12-22); without it the disk copy has no limit (one pair of files per address). `c.stats()` (`{hits, revalidated, misses, stale, stored, entries, bytes}`), `c.clear()` (memory and disk), `c.remove(url)`; `c.entries`, `c.bytes`, `c.dir`. A cache value may be shared between tasks. Not with `on_line:` (those requests bypass it).
- **Checked:** crates/zyth-cli/tests/datanet.rs `http_cache_and_client_credentials_against_stand_ins` (tests/app/net/cache_oauth.zyth, against a Zyth server in the same program that writes every request it sees to a log): a max-age answer served from memory without a request, then asked again after it expired; a `no-cache` answer revalidated by its ETag (the server saw `If-None-Match`), a `Last-Modified` answer revalidated and then fresh by the 304's `max-age`, `no-store` asked every time, `Vary: Accept` kept apart per Accept value, the disk copy found by a second cache value, a stale answer standing in for a 503, `clear()` leaving no files; `every_request_has_one_user_agent` (a raw TCP listener reads the request heads): the default `zyth/0.1.22`, the set one, and a program's own header in either case of its name, one each time; `a_real_request_to_api_weather_gov` (with `ZYTH_TEST_NWS=1`; run on 2026-12-22): `/points/33.5186,-86.8104` answered 200 with `Cache-Control: public, max-age=86400` and the BMX office, and the second request came from the cache (that answer has no ETag or Last-Modified, so a later stale one is fetched whole). `curl` without a User-Agent got 403 from the same address. Unit tests: HTTP dates in all three forms, freshness from max-age, Age and Expires.
- **Not done:** `s-maxage` and `public`/`private` are ignored (this is a private cache); HEAD requests are not cached. Unit tests added 2026-12-22: heuristic freshness (a tenth, the day cap, Age, max-age winning, an unreadable Expires still expired) and the disk limit (five 1 KB answers under 2,500 bytes keep the newest two).

### 19.6.7 Live queries (`live`)

An `@api` function whose value comes from `live(|| ...)` can be followed by a page: the page shows its value and the value changes by itself when the rows do (implemented 2026-12-22, STATUS item 191):

```zyth
// shop.zyth
use zyth.api.{api, live}
@api
pub fn orders(req: net.Request) -> Order[] {
    let who = user_of(req)                     // the session, a header, a token: this request's user
    return live(|| db.query("select id, item, count from orders where owner = ? order by id", who).map(|r| Order { ... }))
}

// page.zyth
let orders = resource(|| api.orders())          // updates itself
```

- **On the server**, `live(f, poll: 2.0)` is `f()`; `app.api()` notes the tables `f`'s queries read (after FROM and JOIN). A request that asks for `text/event-stream` (what the page sends) gets server-sent events: the value, then, each time one of those tables changes, the function is run again for that request (its own `Request`, so its access rules: each user's query sees only what it may) and only what changed is sent: for a list, the keys of the rows in their new order and the rows that are new or changed (a row's key is its `id` or `key` field, else the whole row); any other value whole when it changed. A function that fails sends `{"t": "error"}` and keeps following.
- **Changes** are known from: this program's `exec`/`batch` writes (INSERT, UPDATE, DELETE, REPLACE, TRUNCATE; in a transaction when it commits); on PostgreSQL, a trigger the server puts on each table read (`zyth_live`, `pg_notify('zyth_live', table)`, PostgreSQL 14 or later) and a LISTEN on its own connection, so writes by any program are heard; and polling: the function is run again every `poll` seconds (sending nothing when nothing changed) for writes nobody reports, such as another program writing an SQLite file (`poll: 0` turns it off).
- **In the page**, a call of a live function in `resource(|| ...)` or `load(|| ...)` (19.6.5, 14.5 "Loading data") opens the stream (with the session's CSRF token, asked for at the first refusal, as other calls do: 14.5 "Sign-in in pages"); the first event is the call's answer (checked against the result type as any answer), later ones update the load's value. The stream ends when the load is cancelled (what it read changed, its component was taken out); a lost connection is opened again after a second. Called elsewhere (an event handler) it is an ordinary call.
- Called by `zyth run` or another server function, `live(f)` is just `f()`. A request for a stream of a function that gives no `live` is a 400.

Transport: one event-stream response per followed query, not the WebSocket of 19.2: the query must run with the request that asked (its cookies and session), which a WebSocket handler does not get; HTTP/2 carries many such streams on one connection.

Tested by `live_queries_update_the_page` (tests/web/live_query, headless Chromium against a Zyth server on an SQLite file, two users told apart by a header): Ann's list follows her adds, a change and a removal, Bo's order never reaches her, a row another program writes into the file is seen by polling, and the events after the first carry only the changed rows; `live_queries_hear_postgres_changes` (PostgreSQL 17 in Docker, polling off: a row inserted over another connection arrives in under 1.5 s, by the trigger and LISTEN); unit tests `tables_of_sql` and `only_changed_rows` in crates/zyth-interp/src/live.rs. Not done: MySQL (no LISTEN: polling only), joins whose other tables change through views or functions not named in the SQL, and diffs of nested lists (a changed row is sent whole).

### 19.4 Training on many processes and machines, and recovering from failures

`zyth launch` runs a program as one process per GPU (or `--nproc N` processes) on each machine, and starts them all again when one fails:

```
$ zyth launch train.zyth                                   # one machine, one process per GPU
$ zyth launch --nnodes 2 --node-rank 0 --master 10.0.0.5:29500 --max-restarts 3 train.zyth   # machine 0
$ zyth launch --nnodes 2 --node-rank 1 --master 10.0.0.5:29500 --max-restarts 3 train.zyth   # machine 1
$ srun --ntasks-per-node=1 zyth launch train.zyth          # Slurm: machines and machine 0 from its environment
```

- **Inside the program** nothing changes: `fit(model, batches, loss, checkpoint: "ck", resume: true)` sees `dist.world() > 1` and trains data-parallel across the processes. Each process takes its share of every batch (`dist.part`, cut along the first dimension, weighted by its rows), the gradients and the loss are averaged in one exchange (`dist.average`), and every process takes the same step, so the losses are those of one process training on the whole batches (checked to 5 decimal places for 1, 2, 3 and 4 processes, on one machine, two Slurm nodes and two Kubernetes pods). The weights start as rank 0's. Only rank 0 logs and writes checkpoints.
- **Collectives:** `dist.rank()`, `dist.world()`, `dist.local_rank()`, `dist.round()` (how many restarts so far), `dist.all_reduce(t, op: "sum" | "mean")`, `dist.average(tensors, weight:)`, `dist.broadcast(x, from: 0)` (a tensor, a list of tensors, a string or a number), `dist.barrier()`, `dist.backend()` (`"nccl"`, `"tcp"`, `"none"`). GPU tensors are summed by NCCL when every process has its own NVIDIA GPU (the launcher gives each process one through `CUDA_VISIBLE_DEVICES`; processes sharing a GPU use TCP); everything else goes over a ring of TCP connections (reduce-scatter then all-gather, the same result on every process). Without `zyth launch` a program is rank 0 of 1 and every collective returns its input.
- **Rendezvous:** the launcher of machine 0 runs a small key-value store on `--master`'s port; the launchers and the processes meet through it (addresses, the NCCL id, heartbeats). In each pair of neighbours in the ring the higher rank connects, so the machines given the highest ranks need not accept connections (machines behind NAT); `ZYTH_DIST_ADDR` sets the address a process gives the others.
- **Slurm and Kubernetes:** under Slurm the machine count, this machine's number and machine 0 (the first host of `SLURM_JOB_NODELIST`) come from Slurm's environment; in a Kubernetes Indexed Job the machine number is `JOB_COMPLETION_INDEX` and `--master` names pod 0 through a headless service (`train-0.svc:29500`). torchrun's `MASTER_ADDR`, `MASTER_PORT`, `NNODES` and `NODE_RANK` are read too.
- **Recovery:** a run goes in rounds. When a process exits with an error or is killed, or a machine sends no heartbeat for `--heartbeat` seconds (30 by default), every launcher stops its processes and, while `--max-restarts` allows, all start again in a new round; `fit(..., resume: true)` continues from the latest checkpoint. A machine that was lost rejoins by starting its launcher again (Slurm's requeue, a Job's replacement pod). A machine without rank 0's checkpoint (local disks) gets a copy over the ring (`dist.share_dir`). Not handled: the loss of machine 0 itself (its store holds the run), and changing the number of machines during a run.
- **Checkpoints that survive a crash:** `fit`, `fit_sharded` and `fit_pipeline` take `checkpoint:`, `every:`, `resume:` and `keep:` (2). A checkpoint is written into `ck/.step-N.tmp`, synced to disk, renamed to `ck/step-N` and then named in `ck/latest` (written and renamed the same way), so a crash at any moment leaves the previous checkpoint or the new one; it holds the weights, the optimizer state, the step and the random generator's state, so a resumed run gives the same losses as one that never stopped.

### 19.4.1 One model across the GPUs of one machine (round 9, 2026-12-12)

- **`fit_sharded(layers, data, loss, gpus: n, split: false, prefetch: true, stream: false, ...)`** (`zyth.train`) trains layers run one after another with their training state shared out. By default each layer belongs to one GPU (layers balanced by size) and is copied to the others when it runs. `split: true` cuts every trainable tensor of every layer by rows into `n` pieces (as equal as possible, the first ones longer; a scalar goes whole to GPU 0), GPU i keeping piece i with its gradient and its AdamW moments (FSDP2's per-parameter sharding): a layer is joined on each GPU when it runs and its gradients are reduce-scattered back onto the pieces (NCCL's reduce between NVIDIA GPUs), so no GPU holds any layer's whole state; a layer's weights and gradient must still fit on one GPU. `stream: true` (with `split`) never joins a `Linear` layer: each GPU multiplies its input by one row piece of the weight at a time (`x[..., rows of p] @ w_p`, summed; the bias joined, it is small) and each piece's gradient goes to its owner (made there from every GPU's inputs and output gradients when those are fewer numbers than the gradient, else reduced from each GPU's own), so a `Linear` layer larger than one GPU trains. In every mode the next layer (or piece) is fetched while this one computes, on a second stream per GPU (`prefetch: false` waits instead; `ZYTH_PREFETCH=0` copies at once); a layer's weights are not used before its copies are done, and memory freed by work queued before a copy is not reused by it early. Checkpoints (`checkpoint:`, `every:`, `resume:`) of a split run hold each piece (`layer-K-part-I.zyth.model`) and each GPU's optimizer state, and resume only with the same `gpus` and `split` (a clear panic otherwise). All modes give the losses of `fit` on one GPU (to 1e-4 relative; `tests/run/fit_split.zyth`, `tests/run/fit_sharded.zyth`). The native helpers are in `zyth.train.native`: `split_params(model, n)` gives `(skeleton, shards)`, `join_params(skeleton, shards, i)` gives `(model on gpu(i), handle)` (`i` negative: on the CPU), `join_wait(handle)`, `scatter_grads(grads, shards)`, `fetch_layer(model, i)`.
- **Tensor-parallel attention** (`zyth.nn`, Megatron-LM's split): `ParallelAttention(dim, heads, n: 2, causal: true, from: None)` gives GPU i heads `i·heads/n` to `(i+1)·heads/n` (its columns of q, k and v and its rows of the output projection) and adds the GPUs' partial outputs on GPU 0 with the bias; `ParallelMLP(dim, hidden, n:, from:)` splits the first layer by columns and the second by rows; `ParallelBlock(dim, heads, n:, causal:, from:)` is `TransformerBlock` built from them (layer norms and the residual stream on GPU 0). `from: Some(layer)` copies a `MultiHeadAttention`, `MLP` or `TransformerBlock` (the same outputs and, cut the same way, the same gradients; `tests/run/tensor_parallel_attn.zyth`); without it only each GPU's share is made. They train with `fit` (one process, no `gpus:`): an optimizer whose parameters are on several GPUs steps on each GPU, one launch per GPU, clipped by the norm over all of them. Data parallelism across groups of tensor-parallel GPUs (2-D parallelism) is not built.
- **Ring attention** (`zyth.nn.ring_attention(q, k, v, n:, causal:, balance: true)`): with `causal` and `balance` the sequence is cut into `2n` chunks and GPU i takes chunks i and 2n-1-i (the "zigzag" order of Megatron's context parallelism), so every GPU does the same share of the causal work (`T` a multiple of `2n`); each key and value block is sent once to each GPU that needs it. The row maxima of the running softmax (and every `max`/`min` over some axes of an f32 GPU tensor) are computed on the GPU, so the host is not stopped once a block. Measured on 2 H100 SXM (B 2, H 16, D 64, causal, f32, `bench/datacenter/ring.zyth`): T 4,096 forward 7.6 ms against 10.6 ms for the same attention on one GPU (1,124.5 ms as released in 0.1.21), forward and backward 19.4 against 24.7; T 8,192 forward 26.8 against 55.6. Waiting for every copy (`ZYTH_PEER_SYNC=1`) gives the same times: the copies are a small part of the time, the gain is the GPUs working at once and the skipped masked blocks. Each block still runs as separate products and a softmax (no fused per-block kernel), so on one GPU the bf16 FlashAttention kernel is faster than ring attention in f32.

### 19.5 Components (`zyth.inject`)

A small container, written as a library on user-defined annotations (Section 11.3). Components are matched by type: the last name with its type arguments (`Pool<Db>` and `Pool<Cache>` are different; `app.Settings` and `Settings` are the same). The wiring is checked by `zyth check` before the program runs.

```zyth
use zyth.inject.{component, container}

@component
fn settings() -> Settings = Settings { url: "sqlite::memory:" }

@component
struct Store { settings: Settings }            // fields of component types are filled in

@component(scope: "request")
fn session(store: Store) -> Session = ...      // a new one in every request

fn handler(store: Store, s: Session) -> str = ...

let app = container()
app.get(Store)                                  // made once for the app, in dependency order
app.request().call(handler)                     // the handler's parameters filled in
container(replace: { Mailer: FakeMailer() })    // tests replace pieces
container(test: true)                           // or use the components marked scope: "test"
```

- Before running: a need no component provides (E0820), a type several components provide without one marked `primary: true` (E0821), a cycle with its chain (E0822), an app component that needs a request one (E0823). The same checks apply where the program asks: `app.get(T)` and `app.call(handler)` (each of the handler's parameters), and `app.get(T)` has type `T`, so `app.get(Settings).port` is caught too. A container made with `replace:` may provide more than the components do, so for it a missing component waits until the program runs. `zyth explain components app.zyth` prints who gets what from where.
- Scopes: `"app"` (the default: one per container), `"request"` (one per `app.request()`) and `"test"` (used instead of the others for its type, only in `container(test: true)`; ignored by other containers). A request component asked of the app container is an error. Fields and parameters of other types need defaults.
- Left out on purpose: XML, profiles, proxies and aspects, post-processors, scanning of packages, automatic configuration. Components come only from the program and the modules it imports.

### 19.3 Graphics: Zyth draws, a library builds scenes

**Requirement (2026-10-29).** 3D graphics is two jobs, kept apart the way the web keeps them apart (the browser provides WebGPU; three.js, a library, builds scenes on it):

1. **Talking to the graphics card: in Zyth.** Only the runtime can reach the GPU (a program in a browser cannot reach it at all), and the code differs on macOS (Metal), Windows (DX12 or Vulkan), Linux (Vulkan) and browsers (WebGPU). Zyth provides it as a small built-in module next to the tensor GPU code it extends (`wgpu` natively, WebGPU in browsers):
   - a surface to draw on: a window in native programs, a `<canvas>` in `zyth build --target web` pages, or an off-screen texture (for tests, servers and image output);
   - GPU buffers (vertex, index, uniform) and textures, where **a tensor can be a buffer without a copy**: the GPU computes the numbers and draws them in place;
   - render pipelines with shaders (WGSL first; vertex and fragment shaders written in Zyth like `kernel` functions are a later step), depth testing and blending;
   - draw calls, render passes, and presenting a frame; a frame loop with timing;
   - input events from the surface: mouse, keyboard, touch, resize.
   
   It is kept small and stable: what the hardware does, no opinions about how scenes look. It follows Zyth's rules: errors before running where the types allow (buffer layouts against pipeline inputs), the `gpu` permission (Section 15), and the same program on every platform.
2. **The 3D itself: a separate library.** Cameras, meshes and shapes, lighting and materials, orbit and mouse controls, scene graphs, and helpers such as plotting a graph in 3D are ordinary Zyth code in a package on top of item 1, not part of the language or the standard library. It can change and be released on its own schedule.

Why the split: Zyth's purpose is AI and the 3D layer is a side line that must not grow the core; drawing next to the AI math lets one GPU compute and draw without moving data back and forth; and a library can improve quickly where the language must stay stable.

**Implemented (2026-10-30): `zyth.gfx` and the `scene3d` package.**

```zyth
use zyth.gfx

let s = gfx.window(title: "points", width: 640, height: 640)   // or gfx.surface(width:, height:) off screen
let shader = gfx.shader(r"""
@vertex fn vs(@location(0) p: vec2f) -> @builtin(position) vec4f { return vec4f(p, 0.0, 1.0); }
@fragment fn fs() -> @location(0) vec4f { return vec4f(1.0, 0.6, 0.2, 1.0); }
""")
let pipe = s.pipeline(shader, buffers: [["f32x2"]], topology: "points")
let pos = tensor.randn(4096, 2) * 0.3 on gpu          // drawn where it is: no copy
s.run { f -> f.draw(pipe, vertices: [pos]) }            // every frame until the window closes
```

- **Surfaces:** `gfx.surface(width:, height:)` (off screen), `gfx.window(title:, width:, height:, vsync:)` (a native window; a `<canvas>` on the page in `--target web` builds). `s.frame(clear:) { f -> ... }` draws one frame; `s.run(frames:, clear:) { f -> ... }` draws frames until the window closes, `f.stop()`, or `frames:`; in the browser each frame is shown at the next animation frame, the page running in between. `f.time`, `f.dt`, `f.index`, `f.width`, `f.height`, `f.aspect`, `f.events` (records: `mouse_move`, `mouse_down`/`mouse_up` with `button`, `wheel` with `dx`/`dy`, `key_down`/`key_up` with `key`, `resize`, `close`). `s.read()` gives the last frame as `tensor<u8, [H, W, 4]>`, `s.save("f.png")` writes it.
- **Resources:** `gfx.shader(wgsl)` (errors carry the WGSL compiler's message, E0420), `s.pipeline(shader, vertex: "vs", fragment: "fs", buffers: [[formats...], {attrs: [...], instance: true}], topology: "triangles" | "triangle_strip" | "lines" | "line_strip" | "points", blend: "none" | "alpha" | "add", depth:, cull:)`, `gfx.buffer(data, type: "f32" | "u32" | "u16" | "i32")` with `b.write(data, offset:)`, `gfx.texture(image or [H, W, 4] tensor)`, `gfx.sampler(filter:, wrap:)`. `f.draw(pipe, vertices: [...], indices:, count:, instances:, bind: [...])` binds group 0 in order (buffers, tensors as storage, textures, samplers). An entry the shader does not use (its variable declared and never read or written, or nothing declared at that number) is left out of the bind group and keeps its place, so the ones after it keep their numbers, for draws and dispatches alike; a note on stderr names it once per pipeline, with the WGSL variable declared there (2026-12-22, item 174: WebGPU makes the layout from what the entry points use, and such a draw failed with E0420 "Number of bindings in bind group descriptor (3) does not match ..."). Raw strings `r"""..."""` hold shader code as written.
- **Text and multisampling (2026-10-30):** `f.text("score {n}", x: 10, y: 10, size: 24, color: [1, 1, 1, 1], font: gfx.font("f.ttf"))` draws text with its top left at (x, y) pixels, over what the frame drew before it; `gfx.text_size(text, size:, font:)` gives its width and height. Glyphs are rasterized on the CPU into an atlas (whole-pixel positions), so text is the same on every system; the built-in font is a subset of DejaVu Sans (Latin, Greek, punctuation, arrows, math symbols, box drawing). `gfx.surface(..., samples: 4)` and `gfx.window(..., samples: 4)` draw with 4 samples per pixel (multisampling; 1 or 4, which every WebGPU device supports), resolved into the surface's image.
- **Tensors without copies:** buffers of `gpu` tensors are made usable as vertex, index and storage buffers, so the GPU draws what it computed. Checked: on Windows with an RTX 3090 (Vulkan) the drawn tensors are not copied (`ZYTH_GPU_DEBUG=1` reports any copy); where tensors stay on the CPU (a GPU that draws but cannot compute) they are copied once per frame.
- **Where it runs:** the WebGPU builds (macOS and Windows by default, `zyth-webgpu` on Linux, to which `zyth run` hands programs that use `zyth.gfx`) and browsers. Checked on 2026-10-30: the same triangle gives the same pixels on Linux (GL on D3D12, WSL), Windows (Vulkan, RTX 3090), macOS (Metal, M4) and headless Chromium (SwiftShader WebGPU, off screen and on a canvas); a window on Windows and macOS showed and read back the frames (`examples/gfx/points.zyth`).
- **The 3D library** (`packages/scene3d`, Zyth code on `zyth.gfx`): matrices (`perspective`, `look_at`, `translate`, `rotate_y`, ...), meshes (`cube`, `sphere`, `plane`), lit scenes (`Scene.new(surface)`, `scene.add(mesh, color:, at:, size:)`, `scene.points(positions, colors)` for 3D plots of tensors), and `Orbit` (drag and wheel). Its demo renders the same image on Linux and Windows (0 pixels differ).
- Text is put in display order by the Unicode bidirectional algorithm and shaped (rustybuzz, a port of HarfBuzz): right-to-left lines, joined and combining scripts, ligatures and kerning come out as the font defines them, when the font has the glyphs (the built-in font covers Latin; give another with `font: gfx.font(path)`).
- Render to texture: a surface can be bound like a texture (`f.draw(p, bind: [other_surface, gfx.sampler()])`); the draw samples that surface's last frame. A surface cannot be drawn from while it is drawn into (E0420).
- **Android:** the `aarch64-linux-android` build with `--features webgpu` draws off-screen surfaces and computes on the phone's GPU (Vulkan); it has no windows (`gfx.window` fails with E0420 and says to use surfaces or a web build), since an Android window belongs to an app's Activity. Pages built with `--target web` draw in Chrome on Android (WebGPU).
- Not done yet: compute passes written in Zyth for drawing (`kernel fn` writes into a tensor that is then drawn, which works today), and Android and iOS apps with a window.

**Implemented (2026-12-04): textures, formats, mip levels and compute in `zyth.gfx` (STATUS items 35, 39, 40, 46).**

```zyth
use zyth.gfx

let vol = gfx.texture3d(reflectivity, format: "r32f")        // tensor [D, H, W]: measured values
vol.write(new_sweep, z: 12)                                   // a block [d, h, w] at (x, y, z)
let map = gfx.texture(photo, mips: true)                      // rgba8srgb, full mip chain
let tiles = gfx.texture_array(tile_list, format: "rgba8")     // many tiles, one binding
let sky = gfx.cubemap([px, nx, py, ny, pz, nz])
let smp = gfx.sampler(filter: "linear", mipmap: "linear", anisotropy: 8, wrap: ["repeat", "clamp", "clamp"])
let hdr = gfx.surface(width: 800, height: 600, format: "rgba16f")

let regrid = gfx.compute(gfx.shader(src), entry: "main")
let grid = gfx.texture3d(256, 256, 64, format: "r32f", storage: true)
gfx.dispatch(regrid, groups: [32, 32, 64], bind: [sweep, grid])   // runs now
s.frame { f ->
    f.dispatch(cull, groups: [n / 64], bind: [aircraft, visible, args])  // before the draws
    f.draw(icons, indirect: args, bind: [visible])                       // counts from the buffer
}
```

- **Textures.** `gfx.texture(data, format:, mips:, storage:)` (2D), `gfx.texture3d(data, ...)` (3D; data `[D, H, W]` or `[D, H, W, C]`, or `gfx.texture3d(w, h, d)` / `width:, height:, depth:` for an empty one), `gfx.texture_array(layers, ...)` (a list of images or tensors of one size, or `[L, H, W, C]`; empty with `width:, height:, layers:`), `gfx.cubemap(faces, ...)` (6 square faces in the order +x, -x, +y, -y, +z, -z, or `[6, S, S, C]`). Data is an image, a tensor or a list of numbers; a tensor's last axis is the channels (it may be left out for one-channel formats; 3 channels get alpha 1 in 4-channel formats). `mips: true` makes the full chain (`mips: n`, n levels). `storage: true` lets shaders write the texture. Shaders bind them as `texture_3d<f32>`, `texture_2d_array<f32>` (index the layer with an `i32`), `texture_cube<f32>`, `texture_storage_2d<F, write>`, `texture_storage_3d<F, write>`, and (2026-12-05) also with `read` or `read_write` access: a `read_write` storage texture is read and written in place by the same shader; WebGPU allows it for `r32f` on every device, and natively (where the adapter has it; the device asks for the adapter's own format features except on wgpu's GL backend) or in browsers with `texture-formats-tier2`, also for `rgba8`, `rgba16f` and `rgba32f`. `gfx.format(name).read_write` tells; a shader using `read_write` on a format the device cannot is refused (E0420) with the formats that can.
- **Formats** (`format:`): `rgba8srgb` (the default for images and colour tensors: values are sRGB codes, sampled as linear light), `rgba8`, `rg8`, `r8` (0 to 1; integer tensors 0 to 255), `r16f`, `rg16f`, `rgba16f`, `r32f`, `rg32f`, `rgba32f` (stored as given, so measured values reach the shader as numbers), and compressed ones where the device has them: `bc1`, `bc3`, `bc4`, `bc5`, `bc6h`, `bc7`, `etc2_rgb8`, `etc2_rgba8`, `astc_4x4` (with `_srgb` variants for colour). One-channel float tensors default to `r32f`. Compressed data is the blocks as bytes, with `width:` and `height:` (multiples of 4); a list of byte blocks gives every mip level. **Encoding (2026-12-05):** an image or a tensor `[H, W(, C)]` (sides multiples of 4) with a compressed `format:` is encoded on the CPU and uploaded: `gfx.texture(photo, format: "bc7_srgb", mips: true)` (each mip level is made from the one above, 2 x 2 means, in linear light for sRGB formats, then encoded). `gfx.encode(picture, format:, mips:)` gives the blocks as a `u8` tensor (with `mips:`, a list, one per level, which `gfx.texture(..., width:, height:)` takes back), and `gfx.decode(blocks, format:, width:, height:)` the texels as a `u8` tensor `[H, W, 4]` as a GPU decodes them (BC4 red only, BC5 red and green). Encoders exist for `bc1`, `bc3`, `bc4`, `bc5`, `bc7`, `etc2_rgb8` and `etc2_rgba8` and their `_srgb` variants (not `bc6h` or `astc_4x4`: E0420 says so); they are plain Rust (crates/zyth-tensor/src/gfx_encode.rs), in the browser build too, and natively use every core (`ZYTH_THREADS`). BC1 uses 4- and 3-colour blocks and the transparent index for alpha below 128; BC4 both kinds of block; BC7 modes 1, 2, 3, 4, 5, 6 and 7 (partitions ranked by how well a line fits each subset); ETC2 individual, differential and planar blocks, with an EAC block for alpha. Checked (tests/gfx/tex/encode.zyth) against reference encoders on the same pictures (tests/gfx/tex/encode_reference.py: etcpak 0.9.15 and its bc7enc at the best level, rgbcx level 18 through quicktex 0.3.1), PSNR in dB, Zyth / best reference: bc1 37.90 / 38.13, bc3 39.07 / 39.25, bc4 49.52 / 48.57, bc5 64.94 / 59.82, bc7 44.97 / 43.90 (with alpha 42.42 / 41.83), etc2_rgb8 30.61 / 30.03, etc2_rgba8 31.84 / 31.25; texture2ddecoder, lavapipe and SwiftShader decode Zyth's blocks to within 1 of `gfx.decode`. Speed (bench/gfx/encode.zyth, 1024 x 1024, one thread on this machine): bc1 0.11 s, bc3 0.32 s, bc4 0.23 s, bc5 0.37 s, bc7 4.5 s, etc2_rgb8 2.4 s, etc2_rgba8 2.7 s; 4 threads about 3.5 to 4 times faster. `gfx.formats()` lists what this device has; `gfx.format(name)` tells `channels`, `bytes`, `block`, `compressed`, `srgb`, `filterable`, `storage`, `renderable`, `available`. Storage textures: `rgba8`, `rgba16f`, `r32f`, `rg32f`, `rgba32f`; 32-bit floats filter only where the device has `float32-filterable` (otherwise use `textureLoad` or `r16f`). Drawn into, `r32f`, `rg32f` and `rgba32f` surfaces and outputs blend (`blend:` other than `none`) only where the device has `float32-blendable` (in `gfx.features()`; lavapipe, SwiftShader and the RTX 5080 have it); elsewhere the pipeline is refused with E0420 saying so.
- **Texture methods:** `t.write(block, x:, y:, z:, level:)` replaces a block (`z` is the slice or layer; a tensor `[h, w(, C)]` in 2D, `[d, h, w(, C)]` otherwise), and remakes the mip levels below unless `mips: false`; `t.make_mips()` remakes them (after a compute pass wrote level 0); `t.read(level:)` gives a level as a tensor (`[H, W, C]` or `[D, H, W, C]`; f32 for float formats, u8 codes for 8-bit ones); `t.level(n)` binds one level on its own (a storage texture into level n). Properties `width`, `height`, `depth` (= `layers`), `kind`, `format`, `mips`, `storage`. Mip levels are made on the GPU, each texel the mean of the 2 x 2 (2 x 2 x 2 in 3D) texels above it, in linear values (sRGB textures average light, not codes).
- **Samplers:** `gfx.sampler(filter: "linear" | "nearest", mipmap: "linear" | "nearest" (default: as `filter`), wrap: "clamp" | "repeat" | "mirror" or [u, v, w], anisotropy: 1 to 16)`; anisotropy above 1 needs both filters linear (E0420 says so).
- **Surfaces in other formats:** `gfx.surface(width:, height:, format: "rgba16f")` (HDR: blending goes above 1) or another uncompressed format that can be drawn into; `s.read()` gives f32 values for float formats; `s.save()` clamps them to 0 to 1. Pipelines take the surface's format.
- **Compute:** `gfx.compute(shader, entry: "main")` makes a compute pipeline (its bindings are group 0, in order). `gfx.dispatch(cs, groups: [x, y, z], bind: [...])` runs now (after the tensor work before it); `f.dispatch(...)` runs in the frame, before its draws, on the same queue. `groups:` may be a gfx buffer of 3 u32 (an indirect dispatch, `offset:` in bytes). `f.draw(p, indirect: buf, indirect_offset:)` takes the counts from a buffer (4 u32: vertices, instances, first vertex, first instance; 5 with `indices:`: indices, instances, first index, base vertex, first instance), so a compute pass can decide what is drawn. One buffer can hold several records, each draw or dispatch taking its own at a byte offset (a multiple of 4; an offset whose record does not fit in the buffer is refused with the reason). A first instance other than 0 needs the device's `indirect-first-instance` feature (asked for where the adapter has it; without it WebGPU draws nothing). `gfx.features()` lists the device's features by their WebGPU names. Bindings: gfx buffers (as uniform or storage), `gpu` f32 tensors (their own storage), textures, `t.level(n)`, samplers, surfaces. `b.read()` gives a gfx buffer's contents as a 1-D tensor of its type. A `gpu` tensor a shader writes shows the writes everywhere it is read afterwards (`t.tolist()`, `t.item()`, other tensor operations): binding it in a draw or a dispatch drops its copy on the CPU, and a tensor sharing its GPU buffer with another (a one-element tensor shares one with every other of its value) gets a buffer of its own first, so the shader writes only that tensor (2026-12-05). On wgpu's GL backend a compute pipeline's read-only storage buffers (`var<storage, read>` and `var<storage>`) are declared `read_write`, so the barrier wgpu puts after each buffer a dispatch writes also follows the ones it reads, and a later pass of the same frame cannot write a buffer an earlier one still reads (the same as for `kernel fn` and tensor kernels; an indirect dispatch whose counts buffer is also one of its bindings runs the shader as written, as `read_write` and indirect use cannot share a buffer).
- **Where it runs:** natively through wgpu and in browsers (WebGPU), the same results in both. Checked on 2026-12-04 by `crates/zyth-cli/tests/gfx_tex.rs` (programs in `tests/gfx/tex`) on an RTX 5080 Laptop through GL on D3D12 (WSL) and on lavapipe (Mesa's software Vulkan), and in headless Chromium (SwiftShader WebGPU). wgpu's GL backend (WSL, old Linux drivers) cannot bind a 3D storage texture, and picks the wrong layer of a texture array for a `u32` layer index; there `storage: true` on 3D textures is refused with the reason (E0420), and textures it cannot read back directly are read through a compute shader. It draws into 32-bit float surfaces and outputs (`r32f`, `rg32f`, `rgba32f`, blended too) on desktop OpenGL 3.0 and newer, which Zyth's copy of wgpu-hal (third_party/wgpu-hal-30.0.1) accepts: upstream looked only for extension strings that core profiles do not list, so Mesa's llvmpipe and D3D12 drivers (the GPU under WSL) refused them (2026-12-22, item 145); on OpenGL ES without `EXT_color_buffer_float` they are still refused with the reason (E0420). Vulkan, Metal, DX12 and browsers have all of it.
- **Measured** (`bench/gfx/tex.zyth`, best of 5, 2026-12-04; RTX 5080 Laptop through GL on D3D12 in WSL / headless Chromium on SwiftShader, which runs on the CPU): a 512 x 512 x 64 r32f volume (64 MB) made from a tensor 15 / 56 ms, one 512 x 512 slice rewritten 0.25 / 0.5 ms; a 2048 x 2048 rgba8srgb mip chain (12 levels) remade 0.5 / 10 ms; a 1024 x 1024 slanted plane drawn with anisotropy 1 and 16: 0.34 and 0.38 ms (2.6 and 3.1 ms); 100,000 points culled by a compute pass into an indirect draw, one frame 0.46 / 229 ms; 64 radar sweeps regridded into 256 x 256 x 64 by a compute pass 29 ms in Chromium (GL cannot bind the 3D storage texture). Examples: `examples/gfx/storm.zyth` (sweeps regridded on the GPU into a 3D texture and ray-marched) and `examples/gfx/tiles.zyth` (mips, anisotropy, an array and a cube map).

**Implemented (2026-12-04): depth, several outputs, picking, transparency, touch, a globe camera, recording, big pictures and a lost GPU in `zyth.gfx` and scene3d (STATUS items 41, 42, 48, 57, 58, 59).** The same in both backends (native wgpu: `crates/zyth-tensor/src/gfx_pass.rs`, `gfx_plan.rs`; browsers: `gfx_web_pass.rs` and `zyth_gpu.js`; the interpreter: `crates/zyth-interp/src/gfx_pass.rs`; scene3d: `precise.zyth`, `pick.zyth`, `glass.zyth`, `globecam.zyth`, `tiled.zyth`).

- **Surfaces:** `gfx.surface(..., depth: "reversed", outputs: ["r32u", "rgba16f", ...])` (also `gfx.window`). Reversed depth clears to 0 and keeps what is greater; with a projection that has 1 at the near plane and 0 at infinity (scene3d's `reversed_perspective`) depth precision is even from the near plane to the horizon. Extra outputs are fragment locations 1, 2, ... in `rgba8`, `rgba16f`, `rgba32f`, `r16f`, `r32f` or `r32u`, cleared to 0 each frame (at most 7; `samples: 1`). `s.outputs`, `s.depth_mode`. `gfx.window(..., hidpi: true)`: width and height are points, the canvas or window has the screen's pixels; `s.scale` and `f.scale` give the pixels per point. `gfx.window(..., transparent: true)` (2026-12-22, item 177): what is behind the window shows through where the picture's alpha is below 1, its colours taken as premultiplied (as `blend: "alpha"` over a clear of alpha 0 leaves them; a shader writing alpha itself writes `rgb * a`). In pages the canvas is configured with premultiplied alpha (the CPU renderer's 2D canvas gets straight alpha, divided out), so a picture lies over the page's own background; without it canvases are opaque, the CPU renderer's too. Natively the window asks the window system for it (premultiplied where the system composes so, else straight alpha, else "inherit", as Vulkan on Wayland and X11 offers); where it cannot (Windows' DX12 swap chains show windows opaque) a note says so once and the window is opaque. `gfx.window(host: "id", fit: true)` (pages, item 227): the canvas fills its host element and takes its size in device pixels from it (`devicePixelContentBoxSize`, else the CSS size times `devicePixelRatio`), following it with a ResizeObserver as the page's layout, the browser window, zoom or the screen's pixel density (a move to another screen) change it; each new size comes as a `resize` event and the window has that size from the frame that reads it, as a native window does, with no page JavaScript. A host with a height of its own (from the page's CSS) is filled (the canvas sits over it, the host made `position: relative` if it was static); one without is filled across and the canvas keeps the window's proportions. Natively windows follow their own size anyway and `fit:` changes nothing.
- **Pipelines:** `blend: ["none", "sum", "coverage", "off", ...]` names the blend of each output, the image first (`off` leaves one out; a single name is the image's, the others off). New blends: `sum` (adds color and alpha), `coverage` (keeps 1 - (1 - a1)(1 - a2)... in red), `premultiplied`. `r32u` outputs cannot blend (`none`). `depth: "test"` tests depth without writing it (see-through things); `depth: true` tests and writes. On wgpu's GL backend an `off` output before one the pipeline writes is attached to the pass with nothing written (wgpu's GL backend numbers the blends without the left-out outputs, which gave Glass's sums the coverage blend before 2026-12-05), so such a draw cannot read that output either.
- **Passes:** the draws of a frame are split into render passes by what they write and read: consecutive draws that write the same outputs share a pass; a draw can bind an output (`s.output(1)`) or the depth (`s.depth()`, a `texture_depth_2d`) of its own surface when its pass does not write it, so a later draw in the same frame reads what earlier ones drew. A draw that reads the depth needs `depth: "test"` or `false` (E0420 otherwise). `groups: [[...], [...]]` binds groups 0, 1, 2, 3 (`bind:` is group 0).
- **Reading back:** `s.read(output: 1)` (a tensor, `[H, W]` for one channel), `s.read_pixel(x, y, output: 1)` (a list; `bits: "f32"` reads an `r32u` output's bits as floats, for distances written with `bitcast<u32>`), `s.read_depth()` (`[H, W]` f32) and `s.read_depth(x, y)`. wgpu's GL backend (OpenGL ES) cannot bind or read a depth buffer: there it is E0420 with the reason (write the distance into an `r32u` output instead); Vulkan, Metal, DX12 and browsers can.
- **Events:** `touch_start`, `touch_move`, `touch_end`, `touch_cancel` (with `id`, `x`, `y`), `pinch` (`scale`, above 1 spreads; `x`, `y`), `rotate` (`angle` in radians, counterclockwise; `x`, `y`), `scale` (`factor`, the screen's pixel density changed), `device_lost` (`reason`). In browsers fingers come from pointer events (`touch-action: none` on the canvas), touchpad pinches from Ctrl+wheel and Safari's gesture events; natively from winit's touch, pinch and rotation events.
- **Recording:** `s.record("flight.mp4", fps: 30, codec:)` puts every later frame into a video, `s.stop_recording()` finishes it and gives `{frames, path}`. Natively frames go to ffmpeg (`ZYTH_FFMPEG` or the PATH; `.mp4` is H.264 where ffmpeg has it, `.webm` VP8, else VP9); in browsers WebCodecs encodes VP8 (or `codec:`) into a WebM file kept in `globalThis.zythRecordings[name]` and offered as a download. Width and height must be even.
- **Big pictures:** `s.save_tiled("big.png", width: 20000, height: 10000, clear:) { f -> ... }` draws the picture one surface-sized tile at a time (up to 65535 a side) and writes the PNG a row of tiles at a time; `f.tile` says which part (`x`, `y`, `width`, `height`, `image_width`, `image_height`, `matrix` to apply after the projection) and `f.aspect` is the whole picture's. scene3d's `tiled(f, proj)` applies it; Scene and World do so themselves. In browsers the file goes into the page's files (as `s.save` does now too).
- **A lost GPU:** when the device is lost (driver reset, GPU switch, the browser dropping it) a new one is made before the next frame and everything the program made is made again with the same numbers: shaders, render and compute pipelines, buffers and textures with what was last written to them (3D textures, arrays, cube maps and every format too: their data, written blocks and mips are put in again in order; what shaders wrote is kept only when asked, below), samplers with all their settings (comparison samplers included), surfaces (blank; depth-only ones stay depth-only). Each surface's next frame gets a `device_lost` event. **What is kept (2026-12-05):** by default what the program put into buffers and textures from the CPU comes back, what shaders wrote does not, and `gpu` tensors come back as zeros (their buffers are made again with their sizes; a warning says so once), except a tensor read on the CPU since it last changed: it keeps those values, on the CPU and the GPU alike (each tensor buffer knows the device generation it was made in, and one made before the loss is filled from the tensor's CPU copy at its next use; 2026-12-22, item 136: `t.tolist()` used to show the CPU copy while GPU operations saw the new device's zeros). `keep: true` on `gfx.buffer` or any texture maker, or `gfx.keep(x)` for a gfx buffer, a texture or a `gpu` tensor (`gfx.keep(x, false)` stops), keeps what shaders wrote: the thing is copied back to the CPU when kept and after every frame and `gfx.dispatch` that binds it (every mip level of a texture), and the new device gets that copy. The copy waits for the GPU; `gfx.keep_stats()` gives `{copies, bytes, ms}`. Measured (bench/gfx/keep.zyth, extra ms a frame, lavapipe / Chromium on SwiftShader): a 64 KB buffer 0 / 2.4, 1 MB 0.2 to 0.3 / 3.2, 16 MB 5.5 / 23.6, a 512 x 512 rgba32f texture 0.5 / 7.1. `gfx.lose_device()` loses it on purpose (for tests); `gfx.device_resets()` counts.
- **scene3d.precise:** `World.new(surface)` keeps meshes (`add(mesh, at:, color:, size:, turn:)`, `place`) and points (`points(positions, colors)`) in f64 metres and draws them relative to the eye: `w.draw(f, eye, rotation, aspect:)` with a view `rotation` without translation (`view_rotation(forward, up)`). Meshes get their placement minus the eye worked out in f64; points are high/low f32 pairs (`split`) from which the GPU subtracts the eye's pair first. `reversed_perspective(fov, aspect, near)`, `projection_for(surface, ...)`, `relative(m, eye)`.
- **scene3d.pick:** `Scene.pick(x, y, view)` and `World.pick(x, y, eye, rotation)` give `?Hit` (`kind` "mesh" or "points", `item`, `index` of the point, `depth` along the view, `position`, `x`, `y`). A `Picker` draws the (2r+1)² pixels around the cursor (r = 4) through the same projection into id, point-number and distance outputs; a point within r pixels wins (the nearest), otherwise what is under the cursor. `Picker.begin/mesh/points/points_rte/finish` picks other drawings.
- **scene3d.glass:** `Glass.new(surface, first_output: 1, unit:)` on a surface with `outputs: GLASS_OUTPUTS` (`["rgba16f", "r16f"]`): weighted blended order-independent transparency (McGuire and Bavoil 2013, weight equation 7 with distances in `unit`s). `add(mesh, color: [r, g, b, a], at:, size:, turn:)`, `place`, `recolor`, `points(...)` and `lines(...)` (see-through points and lines, gap-vol), `draw(f, view_proj, eye:)` after the opaque draws. Volumes in the same order: scene3d.compose.
- **scene3d.globecam:** `GlobeCamera.new(lat:, lon:, range:, heading:, tilt:, radius:, fov:, flattening:)` looks at a point of the WGS84 ellipsoid (geodetic latitudes, as geo's `to_ecef`; since 2026-12-05, gap-map) from `range` metres; `radius:` alone makes the ground a sphere of that radius, with `flattening:` an ellipsoid; `surface_point(lat, lon, h)`, `geodetic_of(p)`, `ray_ellipsoid`, `cam.point(...)` and `cam.geodetic(p)` convert; `eye()`, `forward()`, `up()`, `rotation()`, `target()`, `altitude()`, `ray`/`hit`/`project` for pixels; `handle(events, w, h)` and `update(f)` steer it (left drag moves the ground under the cursor, right or Shift drag turns and tilts, the wheel zooms to the cursor, one finger moves, two pinch, turn and tilt, touchpad pinch and rotate); `zoom_at`, `drag`, `put(p, x, y)` (Newton's method on latitude and longitude: the ground under the cursor stays within 0.001 px), `turn`, `fly_to(lat, lon, range:, heading:, tilt:, seconds:)` (along the great circle, rising when far), `advance(dt)`, `flying()`. `Gestures.feed(events)` turns touches into `pan`, `pinch` and `rotate` records.
- Checked by `crates/zyth-cli/tests/gfx_pass.rs` (programs in tests/gfx/pass and packages/scene3d/tests/pass_*.zyth): the same lines natively and in headless Chromium (SwiftShader WebGPU, built with `--target web`, run by tests/gfx/pass/web.mjs, which also sends touches through the DevTools protocol, sets the pixel density, and plays recorded videos). Example: `packages/scene3d/examples/globe.zyth`; timings: `packages/scene3d/bench/pass.zyth`.
- scene3d's plain `Scene` (since 2026-12-05, gap-map) uses the reversed, infinite projection by itself on a `depth: "reversed"` surface (`Scene.near`, `Scene.far`; `scene_projection(surface, fov, aspect, near, far)`); tests/gfx/geo/scene_reversed.zyth.
- Not done: native touch and high-DPI windows were not run on a touch screen or a high-density display (the browser path was, with real touch events).

**Implemented (2026-12-04): the scene3d looks (STATUS items 43, 44, 49, 50, 51, 52).** Plain Zyth modules of `packages/scene3d/src` on a few additions to `zyth.gfx`.

- **`zyth.gfx` additions:** `gfx.interleave(columns, count)` (`columns` are `[data, width, default]`: flat lists of `width` numbers a vertex, or empty for `default`; gives `tensor<f32, [count, W]>`, the vertices for a buffer, built in Rust); `gfx.unpack(..., float: true)` (every number a float); `gfx.meshopt(bytes, count:, stride:, mode:, filter:)` (a buffer view of `EXT_meshopt_compression` or `KHR_meshopt_compression`: modes `"ATTRIBUTES"` (vertex codec versions 0 and 1: control modes per byte, channel modes per 4 bytes), `"TRIANGLES"`, `"INDICES"`, filters `"NONE"`, `"OCTAHEDRAL"`, `"QUATERNION"`, `"EXPONENTIAL"`, `"COLOR"`; gives the `count * stride` bytes; E0420 with what is wrong for damaged data); `gfx.draco(bytes)` (a `KHR_draco_mesh_compression` stream, through draco-oxide: `{ indices, count, points, attributes: { unique id: numbers }, components: { unique id: n } }`; a kd-tree point cloud gives no indices and `points: true`, a sequentially coded one is E0420 naming it); `gfx.tangents(positions, normals, uvs, indices)` (MikkTSpace, as mikktspace.c computes it: `{ tangents, indices, copies }`, one tangent (x, y, z, w) a vertex, vertices whose corners get different tangents copied, `copies` naming the vertex each added one copies). `gfx.surface(..., format: "rgba16f" | "rgba8" | "depth")` (HDR, linear 8-bit and depth-only surfaces; `s.format`; `s.read()` of an `rgba16f` surface gives f32 `[H, W, 4]`, of a depth surface `[H, W]`, read by `s.read_depth`'s code, through comparisons on wgpu's GL backend; `s.format` is the format's name, `rgba8srgb` by default; a depth surface bound in a draw is a `texture_depth_2d`; pipelines made for it have no fragment stage and test depth); `gfx.sampler(compare: "less_equal")` (a `sampler_comparison`); `gfx.texture(image, linear: true)` (data, not sRGB colours: the same as `format: "rgba8"`); `gfx.texture(bytes)` (a PNG or JPEG file's bytes; also with `mips:`); `blend: "premultiplied"`; `gfx.unpack(bytes, type, offset:, count:, components:, stride:, normalized:)` gives the little-endian numbers of binary data (`i8`, `u8`, `i16`, `u16`, `u32`, `f32`; `"utf8"` gives text), for glTF buffers.
- **Lines, sprites, labels (43):** `scene3d.lines.Lines.new(surface, joins: "miter" | "round")`, `l.add(points, color:, width:, closed:)`, `l.ring(center, r, normal:)`: lines of any width in pixels, anti-aliased, depth tested, cut at the near plane. `Sprites` (`add(at, size:, shape: "circle" | "square" | "triangle" | "diamond" | "aircraft" | "texture", heading:, world:)`, a texture atlas with `uv:`) face the camera, sized in pixels or world units. `Labels` (`add(text, at, size:, priority:)`, `occlude(center, r)`, `layout(view_proj, w, h, eye:)`, `draw(f, view_proj)`) put text by its 3D point, tried right, left, above and below, by priority, without overlaps, hidden behind a sphere (the Earth), with a dark halo. **Labels that glow (2026-12-21, STATUS item 179e):** labels drawn into `post.hdr`'s frame before `post.apply` are tone mapped with the scene and go into its bloom; `labels.brightness` (1.0) multiplies the text's colour (not its alpha or the halo), so above 1 (and the bloom threshold) they glow; drawn into the picture after `apply` they keep their colour as before. With TAA on, draw them with `camera.steady().view_proj()` (jittered text would blur). Checked by tests/post.zyth: "SUN" at brightness 8 with bloom 0.5 lights a pixel 6 px above its box (outside the halo), the same label drawn after tone mapping leaves it black.
- **glTF (44):** `scene3d.gltf.load(path)` / `parse(json, bin:, folder:)` / `parse_glb(bytes)` give a `Gltf` (needs no GPU): meshes (triangles, strips, fans; indexed or not; sparse and quantized accessors (`KHR_mesh_quantization`); meshes without normals made flat; morph targets with the mesh's and nodes' weights), compressed buffer views (`EXT_meshopt_compression` and `KHR_meshopt_compression`, the Khronos version with vertex codec version 1 and the COLOR filter; fallback and placeholder buffers left empty) and meshes and point clouds (`KHR_draco_mesh_compression`; primitives drawn as points, glTF mode 0, go to `mesh.points`, which `Model` does not draw; lines are left out), glTF's metal/roughness materials (with `KHR_materials_unlit`, `KHR_materials_emissive_strength`, `KHR_texture_transform` with its `texCoord`), textures each with its own sampler (wrap in u and v, magnification filter, the mip filter of `minFilter`), images, nodes (TRS or matrix), cameras (`GltfCamera`: perspective, with or without `zfar`, and orthographic; `c.projection(aspect)` is glTF's matrix), lights (`KHR_lights_punctual`: `Light` point, spot, directional), skins and animations (step, linear, cubic-spline; rotations by slerp; translation, rotation, scale and morph weights). Accessors are decoded in Rust. `g.pose(anim, time)` gives every node's world matrix, `g.joint_matrices(skin, node, pose)` the joints', `g.morph_weights(anim, time)` every node's weights, `g.morphed(prim, weights)` positions, normals and tangents with the targets applied, `g.placed_lights(pose)` each light with its place and direction, `g.camera_nodes()` the nodes with cameras. `scene3d.model.Model.new(r, g, at:)` puts a scene in a renderer, `m.animate(r, anim, time)` plays it (looping; a `var` renderer is lent to both, §9.1): normal-mapped primitives without tangents get MikkTSpace's (`with_tangents(prim, set:)`), morph targets are applied on the CPU when the weights change (through `r.morph`, so they have motion vectors), the file's lights are added to the renderer and follow their nodes; `m.camera(k, aspect:, far:)` is the file's camera `k` as a `Camera`. A file that requires another extension (for example `KHR_meshopt_compression`, whose vertex codec version 1 is not read) is refused with its name. Texture transforms follow glTF's order, translation * rotation * scale (three.js r187 scales after it rotates, which differs for non-uniform scales).
- **Sky and sun (49):** `scene3d.sky.sun_position(year, month, day, hour, minute, second, lat, lon)` (NOAA's algorithm: azimuth, elevation with refraction, declination, equation of time, the subsolar point), `sun_ecef(...)`, `sun_enu(az, el)`; `Sky.new(surface, km_per_unit:)` (a planet at the origin) or `Sky.local(surface)` (a flat scene, y up) draws the sky or space (`sky.draw(f, view_proj, eye, sun)`) and the haze over a globe (`sky.haze(...)`): Rayleigh, Mie and ozone, single scattering marched per pixel plus Hillaire's (2020) multiple scattering: `multiple_scattering(ground_albedo:)` draws his psi_ms LUT (32 x 32, by the sun's zenith cosine and the height; 64 directions, 20 steps, isotropic phase, the ground's bounce) once per `Sky`, and every step adds its scattering coefficient times psi_ms (`sky.multiple = false` and `Environment.from_sky(..., multiple: false)` leave it out). **Lookup tables (item 138, 2026-12-06):** `Sky` draws from Hillaire's transmittance and sky-view tables by default (`sky.tables = false` gives the per-pixel march): `transmittance_table()` (256 x 64 `rgba16f`, Bruneton's axes, the optical depth to the top of the atmosphere rather than its exponential, so f16 keeps grazing rays and the depth between two points is a difference of two reads; 100 steps a texel) is made once per `Sky`, a 192 x 108 sky-view table (`view_width`, `view_height`; Hillaire's non-linear zenith axis with the horizon at the middle, azimuth from the sun) is made again at `draw` and `haze` when the eye's height or the sun's angle changed (`view_tables_drawn()` counts), and each pixel then reads it, plus the transmittance table for the ground, the sun's disc and the haze's alpha. From space (the eye above the atmosphere) the march stays, with the sun's transmittance read from the table (8 steps a sample before). `sky.remake_tables()` after changing the radii or `ground_albedo`. Against a fine march (160 steps, 256 towards the sun) in 8 views the tables are within 8% (mean 0.06 to 0.34%); the old march is 1.1 to 12.5% off (mean 0.1 to 5.4%), mostly from its 8-step sun transmittance (tests/sky_tables.zyth). `Earth.new(surface, day:, night:)` lights a globe with a day/night line and city lights.
- **Materials, environment, shadows (50, 51):** `scene3d.pbr.Renderer.new(surface, cascades:, shadow_size:, shadow_distance:, exposure:)`; `r.sun(direction, color:, intensity:)`, `r.light(PunctualLight { kind: "point" | "spot" | "directional", position, direction, color, intensity, range, inner_cone, outer_cone })` (up to 8, KHR_lights_punctual's units and falloff; `shadow: true` makes a point or spot light cast shadows, below) and `r.move_light(i, position, direction)`, `r.planet(center, radius)` (its shadow: no sunlight on the night side, a penumbra `sun_angle` wide), `r.environment(Environment.uniform(color) | Environment.from_image(texture, rgbe:) | Environment.from_sky(sun))`, `r.add(geometry, material, model:)`, `r.place(i, model)`, `r.pose_joints(i, mats)`, `r.select(i)`, `r.morph(i, vertices, positions)` (item 140, 2026-12-06: new interleaved vertices for an object whose morph targets moved them, with the morphed positions; the positions shown at the `prepare` before go into a second vertex buffer that `motion()` reads, so TAA follows morphing meshes; weights held still give no motion at the next `prepare`; scene3d.model uses it), then `r.prepare(camera)` before the frame and `r.draw(f)` in it; `r.mask()`, `r.depth()` and `r.motion()` (how far each pixel's surface moved on screen since the frame before, from each object's model matrix, joints and morphed positions then and now) give what outlines and TAA need. `Camera { eye, target, up, fov, aspect, near, far, jitter }`. `geometry(positions, indices, normals:, uvs:, uvs1:, tangents:, colors:, joints:, weights:)`, `geometry_of(mesh)`. `Material` has glTF's fields (base colour, metallic, roughness, normal, occlusion and emissive textures and their texture coordinate sets, alpha mode and cut-off, two-sided, unlit; **mirrored objects (2026-12-21, STATUS item 179b):** a model matrix with a negative determinant (an odd number of negative scales) turns its triangles' winding round on screen, so the GPU's front face is the object's back (glTF 2.0 3.7.2.1): such objects are drawn with front faces culled when single-sided, and a two-sided one flips its normal (and normal-map frame) on the faces that are its back, not on the GPU's back faces, so a mirrored copy lights as the object it mirrors with no reversed copy of its mesh; `scene3d.mat.det3(m)` and `mirrored(m)`. Checked by tests/pbr.zyth: a quad mirrored in x, single- and two-sided, and one mirrored in z to face away (two-sided), light exactly as the plain quad (all were dark or not drawn before); a turned two-sided quad still lights from behind and a turned single-sided one is not drawn; the same on Mesa's software GL (llvmpipe) and Vulkan (lavapipe)), a sampler for all textures or one each (`samplers`), and a texture transform each (`uv_transforms`, two rows of a 2 x 3 matrix). Lighting is glTF's BRDF (appendix B); the environment gives an irradiance map and six roughness bands of GGX-prefiltered light (split sum with a BRDF table). Shadows: up to four cascades (practical splits, fitted to bounding spheres, moved in whole texels), 3 x 3 filtered comparisons, a normal offset against acne; the last `cascade_blend` (0.1) of each slice blended into the next cascade; MASK materials cut holes in their shadows (and in the depth TAA uses) by their base colour's alpha. `debug_cascades = true` colours pixels by cascade. **Point and spot light shadows (item 139, 2026-12-06):** lights with `shadow: true` cast shadows, at most `r.light_shadows` (4; up to 8) at once, those nearest the camera first (`r.casting` lists them after `prepare`). A point light gets a cube shadow map (six perspective faces; a cube rather than dual paraboloids, whose curved projection needs finely cut meshes for straight shadows), a spotlight one perspective map around its cone (wider spots than 1.2 rad a cube); all are tiles of one depth atlas (6 tiles of `light_shadow_size`, 512, across, a row a light), drawn with each face's clip space scaled into its tile and fragments outside the face left out, so the shader binds one texture. Each face is 4 texels wider on every side than it needs and taps stay inside their tile, so the sun's 3 x 3 filtered comparison works up to the faces' edges; the normal offset (`light_normal_offset`, 1.5 texels, more where the light grazes) and a push towards the light (`light_depth_bias`, 1 texel) keep surfaces from shadowing themselves; `light_near` (0.05) and the light's range (or `light_far`, 100) bound the maps. Objects are left out of faces and lights their bounding spheres miss; the maps are drawn again only when a casting light or an object (through `add`, `place`, `pose_joints`, `show`, `morph`) changed. Checked (tests/light_shadows.zyth, RTX 5080 GL, lavapipe and headless Chromium the same lines): every one of about 3,500 floor and ceiling points around a point light in a room of boxes is in shadow or lit as a ray test against the boxes says (all six faces have both), again after the light moves, and 370 points in a spotlight's cone; the edge rises over 2.3 to 2.5 of the map's texels (on the RTX's GL the comparison sampler does not filter linearly, so in 5 steps; smoothly on lavapipe); with a limit of 2 the farthest of three lights casts none. **More light shadows (2026-12-22, day-globe2, item 139):** a directional punctual light with `shadow: true` casts too, through one orthographic map in its atlas row over the sphere around every object that can cast (shown, not blended, bounded), with the same filter and offsets (its half width takes the place of a perspective map's tan); `Model.new(r, gltf, shadows: true)` makes a file's lights cast; `r.bounds(i)` gives an object's bounding sphere in the world, for a skinned object the sphere around its box's sphere carried by each joint matrix (every skinned vertex lies inside it), so shadow faces that cannot see a skinned object leave it out; `r.light_shadow_draws` counts the draws into the maps. Checked by tests/light_shadows.zyth (same lines on lavapipe, the RTX 5080 through GL and in headless Chromium): a directional light over four boxes, 1925 of 1925 floor points lit or in shadow as the boxes say (the test's neighbour check now includes the diagonal neighbours); lights.gltf's point, spot and directional lights cast with `shadows: true` and not without; SimpleSkin at 4 times inside its bound and drawn into 1 cube face of 6 (before, 6).
- **Effects (52):** `scene3d.post.Post.new(target)` gives `post.hdr` to draw the scene on; `post.apply(f, camera, depth:, mask:, motion:)` draws the picture: TAA (`taa`, `jitter()`, `reset()`; the history follows `motion:` where an object is seen, else the depth), bloom (`bloom`, `bloom_threshold`), tone mapping (`tonemap: "neutral" | "aces" | "reinhard" | "none"`, `exposure`), outlines (`outline_color`, `outline_width`), FXAA (`fxaa`). **TAA without a depth surface (2026-12-21, STATUS item 179d):** `depth:` and `motion:` are each optional: `depth:` may be any `depth` surface a plain pass drew the scene into (a scene drawn with its own shaders draws its geometry once more into `gfx.surface(width:, height:, format: "depth")` with a depth-only pipeline, as `Renderer.depth()` does), `motion:` any `rgba16f` surface with each pixel's change of texture coordinates since the frame before in xy and 1 in a where it holds one; with neither, the history is kept and reprojected as if everything were at the far plane (exact for a still or turning camera), with the colour clamp for the rest (before, TAA without `depth:` kept no history and only jittered the picture). Checked by tests/post.zyth: the turned square's error against 64 samples a pixel is 0.3 of the plain picture's with no depth and no motion, and with motion vectors only (1.8 before the change: jitter without history), and a move leaves no ghost pixels, the same as with depth. **Neutral against Khronos (2026-12-21, STATUS item 179c):** `"neutral"` (and `Renderer.new(exposure:)`) is Khronos PBR Neutral exactly as published (KhronosGroup/ToneMapping, PBR_Neutral/pbrNeutral.glsl): 24 colours (greys 0 to 16 with near-blacks 0.001 to 0.08, and colours) on a half-float picture agree with tests/ref/neutral_ref.py within 1/1000 (Post and the renderer). Its near-blacks are dark by design: below 0.08 the curve's toe gives 6.25 x^2 (0.01 becomes 0.000625, 0.04 becomes 0.01, 0.08 becomes 0.04), as the curve takes off the 4% that every dielectric surface reflects; a dark scene (space) that wants its shadows kept uses more `exposure`, or `"aces"` / `"reinhard"`. **Motion blur (2026-12-22, day-globe2, STATUS item 140):** `post.motion_blur` (the fraction of a frame the shutter is open; 0, the default, is off; 0.5 a film camera's 180-degree shutter), `motion_blur_max` (the longest blur, 32 px, also the tile size) and `motion_blur_samples` (15). After TAA and before bloom, three passes after McGuire, Hennessy, Bukowski and Osman 2012: each pixel's movement during the shutter (from `motion:` where an object is seen, else from `depth:` through this frame's and the last frame's camera, so a turning or moving camera blurs a still scene), the largest movement of each tile and of the tiles around it, then a gather along that movement where each sample is a time in the shutter: the surface at that place shows if its own movement reaches this pixel and it is not behind this pixel's surface, else the still surface behind (the paper's weights, tried first, left a moving edge too sharp: 0.55 of the sharp picture's error against a real shutter, against 0.09 now). Checked by packages/scene3d/tests/motion_blur.zyth against a shutter's picture (the frame drawn at 64 times over the shutter and averaged): a card sliding 7.9 px a frame 0.09 of the sharp picture's error with shutters 1 and 0.5, its streak as wide as the averaged one (26 and 22 pixels in a row); the camera turning 6 px a frame over a still scene without motion vectors 0.29; a still scene exactly unchanged.
- **Checked** (`crates/zyth-cli/tests/gfx_look.rs`, programs in `packages/scene3d/tests`; the same output in headless Chromium with `scripts/gfx-look-web-check.sh`): the sun against NOAA's code (8 places and dates, within 0.0001 degree), glTF animations and skinning against three.js's GLTFLoader (within 0.001), direct lighting against a ray-traced reference of glTF's BRDF (within 2%), the BRDF table against an integral (within 0.01), shadows where the geometry puts them, tone curves within 1/255 of their formulas, TAA against a supersampled picture. Since 2026-12-05 (gap-look): glTF geometry (plain, quantized, meshopt, Draco), morph targets, cameras, lights and texture transforms against three.js r187 with meshoptimizer's decoder and Google's draco3d (`tests/gltf_ext.zyth`), MikkTSpace tangents against mikktspace.c (`tests/tangents.zyth`), the multiple scattering LUT against the paper's equations (`tests/sky_ms.zyth`), masked, blended and planet shadows (`tests/shadows_more.zyth`), motion vectors and TAA on moving objects (`tests/motion.zyth`). Examples: `packages/scene3d/examples/looks.zyth`, `looks_bench.zyth`.
- glTF textures get a full mip chain (gfx-tex's `mips: true`, made on the GPU) and their samplers blend levels as they filter. The environment's roughness bands are still separate rows of one surface, not mip levels.

**Implemented (2026-12-04, items 36, 38, 45, 53, 54): maps and globes (the `geo` package and `scene3d.earth`, `scene3d.globe`, `scene3d.tilenet`, `scene3d.vector`).**

```zyth
use zyth.gfx
use zyth.fs
use geo.geojson.{parse}
use scene3d.globe.{Globe, GlobeControl, elevation}
use scene3d.tilenet.{url_tiles}
use scene3d.vector.{VectorLayer, rules}

let w = gfx.window(title: "globe", width: 1280, height: 800)
var globe = Globe.new(w, url_tiles(r"https://tiles.example.org/{z}/{x}/{y}.png", cache: "tiles"),
                      terrain: Some(elevation(url_tiles(r"https://dem.example.org/{z}/{x}/{y}.png"), encoding: "terrain-rgb")))
var areas = VectorLayer.new(w)
areas.add(parse(fs.read("warnings.geojson").unwrap()).unwrap(), globe, rules([{ fill: [1.0, 0.2, 0.1, 0.35], stroke: [1.0, 0.2, 0.1, 1.0] }]))
var control = GlobeControl { lat: 46.0, lon: 7.0, alt: 800000.0 }
w.run { f ->
    control.handle(f.events)
    let cam = control.camera_on(globe)     // follows globe.morph (0 globe .. 1 flat map)
    globe.update(cam, f.width, f.height)
    globe.draw(f, cam)
    areas.draw(f, cam, globe)
}
```

- **`geo` (packages/geo, plain Zyth, no GPU):** WGS84 (`Ellipsoid`, `WGS84`, `sphere_of`) and Earth-centred coordinates both ways (`to_ecef(lat, lon, h)`, `from_ecef(p)`, closed form after Vermeille); on the sphere `distance`, `central_angle`, `bearing`, `final_bearing`, `destination`, `intermediate`, `midpoint`, `great_circle(…, n)` (points along it), `cross_track`, `along_track`; on the ellipsoid Karney's `geodesic.inverse` / `direct` (a port of GeographicLib 2.1, MIT; converges everywhere, nearly antipodal points included; `inverse` also gives `arc` and the reduced length `m12`; checked against GeographicLib on 174 more lines, 80 nearly antipodal: within 7.5e-9 m; worked out by the built-ins `math.geodesic_inverse(lat1, lon1, lat2, lon2, a, f)` → `[distance, azi1, azi2, arc, m12]` and `math.geodesic_direct(lat, lon, azi, s, a, f)` → `[lat, lon, azi2]`, a Rust port of the Zyth code, which stays as `geodesic.zyth_inverse` / `zyth_direct` and gives the same bits on 6,348 answers: 1,000 lines take 2.2 ms instead of 330 ms in the interpreter, against 47 ms for Vincenty's method in Zyth); local frames `enu_axes`, `ecef_to_enu`, `enu_to_ecef`, `geodetic_to_enu`, `aer` (azimuth, elevation, range) and `aer_to_geodetic`; aircraft attitude `attitude_matrix(heading, pitch, roll)`, `body_axes`, `attitude_of` (back to the angles); radar beams with 4/3-Earth refraction `beam_height(range, elevation)`, `beam_ground_range`. `geo.proj`: `web_mercator()`, `plate_carree(lon0:, lat_ts:)`, `lambert_conformal(lat1, lat2, lat0, lon0)` (one or two standard parallels), `polar_stereographic(north:, lon0:, lat_ts: or k0:)`, each with `forward(lat, lon) -> [x, y]` metres, `inverse(x, y)` and `proj_string()`. `geo.tiles`: z/x/y tiles (`tile_at`, `tile_bounds`, `parent`, `children`, `quadkey`, `tile_url` with `{z} {x} {y} {-y} {q} {s}`, `tiles_covering(bbox, z)`, `ground_resolution`). `geo.geojson.parse(text)` gives `Feature`s (`points`, `lines`, `polygons` as rings of [lon, lat], `properties`, `id`) for every geometry type and collections; `geo.mvt.decode(bytes)` reads a Mapbox vector tile (layers, properties of every value type, geometry commands, rings into polygons with holes by winding) and `to_lonlat(layers, z, x, y)` places it in degrees; `geo.earcut.earcut(data, holes)` is a port of earcut 2.2.4 (`flatten(rings)` makes its input, `deviation` checks a result). Checked against pyproj 3.8 / PROJ 9.8, GeographicLib 2.1, pymap3d 3.2, numpy, mercantile, earcut.js 2.2.4, the C++ earcut (mapbox-earcut) and python mapbox-vector-tile (numbers in `packages/geo/tests/reference.zyth`, made by `make_reference.py`): ECEF both ways within 1e-6 m and 1e-11 degrees, projections within 1 mm forward and 1e-9 degrees back, geodesics within 1 mm, tiles and covers exactly, earcut the same triangles index for index as earcut.js. 21 tests, `zyth test` in packages/geo. Map data files (PMTiles, elevation tiles, NASA GIBS, shapefiles) and the aviation package: Section 19.30.
- **A whole Earth from one picture (`scene3d.earth`):** `Earth.new(surface, texture, mesh: "geodesic" | "latlon")` draws an equirectangular picture on the WGS84 ellipsoid in a scene3d camera (one unit = the equatorial radius, +y north, longitude 0 along +z). `latlon_globe(rings, segments)` has latitude/longitude texture coordinates; `geodesic_globe(level)` is a subdivided icosahedron (20 × 4^level nearly equal triangles, no crowded poles) whose texture coordinates are found per pixel, so it has no seam.
- **The tiled globe (`scene3d.globe`):** `Globe.new(surface, imagery, terrain:, segments: 16, tile_size: 256, atlas_slots: 16)`. Each `update(camera, width, height)` walks the tile tree from zoom 0 and splits a tile while one of its texels would cover more than `max_error` (1.5) pixels at its distance, skipping tiles outside the view or over the horizon; a tile goes down only when its four children's meshes exist, and a tile whose picture has not arrived shows the part of its nearest loaded parent. All pictures share one atlas texture (`t.write(image, x:, y:)`), least recently used slots are reused, and when more tiles are chosen than the atlas holds, `detail_scale` raises the error until they fit. Positions are kept relative to each tile's centre and the camera (metre precision at street level in f32). `settled()` says nothing more is loading. Cameras: `camera_at(lat, lon, alt, heading:, pitch:, fov:)`, `camera_looking(eye, target, up)`, `globe.camera_at(...)` (over the surface as drawn now, also on a flat map), `GlobeControl` (drag, right-drag, wheel; since 2026-12-22 (day-globe2) also touch through `scene3d.globecam.Gestures`: one finger drags the ground, two pinch to zoom, turn to change the heading and move together up or down to tilt, and the browser's own pinch and rotate events; checked in headless Chromium with touches sent through the DevTools protocol, tests/gfx/geo/touch_globe.zyth; `camera()`, `camera_on(globe)`). Sources: `made_tiles(f)` (a function of z, x, y giving an image or a tensor), in `scene3d.tilenet` (native only) `url_tiles(template, cache:, headers:, subdomains:)` (fetched in background tasks, kept in a folder) and `file_tiles(template)`, and in web pages `scene3d.pagetiles.page_tiles(template, cache:, headers:, subdomains:)`: `gfx.fetch_image(url, headers:, cache:, memory:)` fetches with the page's `fetch`, keeps the bytes in the page's memory and in the browser's Cache Storage named `cache`, and has the browser decode them (`gfx.fetch_counts()`: how many came from the network, memory and storage; natively it is E0420 and names url_tiles). Loading several at once (item 142): pictures from background sources (`url_tiles`, `file_tiles`, `page_tiles`) are started after each update's walk, nearest the place under the middle of the view first (a coarser tile that holds it before its children), at most `max_loading` (16) at once in all and `per_host` (6) from one server (the source's `host(z, x, y)`); a load whose tile was not chosen in this update or the one before, and is not over a chosen one, is dropped (`dropped` counts them; a task is cancelled, a page fetch aborted, and what arrives late is not drawn); elevation tiles of a background terrain source are loaded the same way, counted apart (`heights_dropped`, `stats.heights_queued`; `heights_arrived` counts those that came). `log_loads: true` keeps the order of the started loads in `load_log`. In pages, on WebGPU and on the CPU renderer alike (2026-12-22, item 225: the page's fetches were left out where there is no WebGPU, so globes drawn there had no pictures), `page_tiles` uses `gfx.fetch_start(url, headers:, cache:, memory:)` (an id, without waiting), `gfx.fetch_done(id)`, `gfx.fetch_take(id)` (the picture, or its failure as an error), `gfx.fetch_cancel(id)` and `gfx.fetch_wait(ms = 0)` (let the page run until a fetch ends or `ms` pass; the globe calls it once per update while loads run); `fetch_counts()` also gives `running`, `most_at_once` and `cancelled`. Measured in headless Chromium (SwiftShader WebGPU), tiles served 50 ms / 200 ms late: a 640 x 480 view from 3,000 km filled in 3.7 s / 5.6 s instead of 7.7 s / 22.8 s one at a time.
- **Terrain:** `terrain: elevation(source, encoding: "terrain-rgb" | "terrarium" | "metres")` raises each tile's grid by the heights of the finest loaded elevation tile over it (meshes are made again when finer heights arrive), with slope normals for `shading`, and `exaggeration`. Skirts hang below tile edges (`skirts: true`) and close the cracks between tiles of different detail. `height_at(lat, lon)` (bilinear), `line_of_sight(a, b)` (`(clear, where it hits)`) and `beam_blocked(radar, az, el, range)` (a radar beam bent by the 4/3 Earth, giving the range where the ground stops it) read the same heights. `terrain_rgb(heights)` makes Terrain-RGB test tiles.
- **Flat maps:** `globe.set_projection(p, origin:)` with any `geo.proj` projection and `globe.morph` from 0 (globe) to 1 (a flat map touching the globe at `origin`): every vertex carries both places and the shader blends them, so the change is smooth; tiles beyond Web Mercator's 85.05 degrees are polar caps in `base_color`, or drawn from a polar picture with `globe.set_polar(north, picture, projection, half_width)` (a picture in a `geo.proj.polar_stereographic` covering ±`half_width` metres, row 0 at +y). `place(lat, lon, h)`, `up_at`, `flat_point` give where a point is drawn now.
- **Vector data (`scene3d.vector`):** `VectorLayer.new(surface)`, `add(features, globe, style, layer:)` for GeoJSON and `add_tile(layers, globe, style)` for vector tiles, then `draw(f, cam, globe)` after the globe. A style is a function `(feature, layer) -> Style { fill, stroke, point, radius, lift }` or `rules([...])`, maps tried in order with `layer`, `where: {property: value}` and `has`. Polygons are cut into triangles by earcut, then cut along a grid of `step` degrees (0.5) and placed on each grid cell's surface, so pieces of all layers in a cell lie on one surface: fills, then lines, then points and discs draw over each other in that order and a layer with a higher `order` over a lower one, without fighting in depth; everything is lifted by how far a cell's diagonal dips below the curve (121 m for 0.5 degrees, so close views want a smaller `step`) and by what depth can tell apart at its distance. Since 2026-12-05 (gap-map) the cutting and placing is Rust (`gfx.vector_mesh(job)`, with `gfx.earcut(data, holes)`, a port giving earcut.js's triangles): features crossing the antimeridian are unwrapped and split at 180 degrees; lines are scene3d.lines' wide lines (`Style.width` pixels, default 2, miter joins, lifted by their half width so the ground beside them does not hide them); over terrain `drape` (default on) also cuts along the elevation data's grid (tile edges and sample rows and columns of every loaded zoom, at most `drape_cells` cells per feature) with each vertex lifted by a quarter of its sample cell's twist, so fills and lines follow the ground between their vertices, and `follow_tiles` lifts by how far the drawn tiles rise above their heights (`Globe.rise_per_metre`); features are draped on the heights loaded when they are added, and `refresh(globe)` (after `globe.update`) drapes them again when elevation tiles have arrived since (at once when none is loading, else at most every `refresh_seconds`); where `drape_cells` makes the cut follow a coarser zoom's sample lines, vertices are raised to the finer data's highest sample in their coarse cells. A polygon whose outer ring goes all the way round in longitude is closed over the pole it holds (Antarctica); with a hole that also goes round (a band, 60 to 70 S) the two rings are joined along a seam meridian instead; the seam is a longitude no other hole spans. Points can be discs of `radius` metres.
- **Where it runs:** natively (wgpu) and in browsers (WebGPU) alike, except `scene3d.tilenet`, which needs `zyth.net` and files (a page uses `scene3d.pagetiles`). Checked by `crates/zyth-cli/tests/gfx_geo.rs`: the programs in `tests/gfx/geo` (`earth`, `globe_lod`, `terrain`, `flat_maps`, `vector`; their `.out` files) print the same pixels and numbers on an RTX 5080 (GL on D3D12), on lavapipe (Mesa's software Vulkan) and in headless Chromium (SwiftShader WebGPU); `tile_sources` checks files, a local tile server and the cache natively. `packages/scene3d/examples/map_globe.zyth` is an interactive example (`--png` draws one view, `--map` as a flat map), `examples/geo_bench.zyth` the timings. scene3d's map files use the `geo` package, which must be installed beside it (`.zyth/pkg/geo`).

**Implemented (2026-12-04): volume rendering and isosurfaces in scene3d (STATUS items 37 and 55).**

```zyth
use zyth.gfx
use scene3d.{Scene, Orbit}
use scene3d.volume.{Volume, dbz_table}
use scene3d.iso.{Iso}
use scene3d.storms.{storm}

let dbz = storm(160, 160, 32)                     // a made-up storm [D, H, W] in dBZ
var vol = Volume.new(s, dbz, table: dbz_table(), size: [4.0, 4.0, 1.2], at: [0.0, 0.6, 0.0], z_up: true)
var shell = Iso.new(s, dbz, 50.0, color: [0.85, 0.15, 0.2], size: [4.0, 4.0, 1.2], at: [0.0, 0.6, 0.0], z_up: true)
let cloud = vol.points(s, threshold: 25.0, every: 2, size: 3.0)   // the lighter option
s.run { f ->
    scene.draw(f, view, aspect: f.aspect)          // opaque things first
    shell.draw(f, view, aspect: f.aspect)
    vol.draw(f, view, aspect: f.aspect, scene: scene, meshes: [shell])
}
```

Both are ordinary Zyth code in `packages/scene3d/src/volume.zyth`, `iso.zyth`, `mc.zyth` (marching cubes on the CPU, which needs no GPU) and `storms.zyth` on the `zyth.gfx` textures and compute passes above; nothing was added to the engine.

- **Placement.** A volume fills a box: the unit cube around the origin scaled by `size` (a number or [x, y, z]), turned by `turn`, moved to `at`, or placed by `model:` (`vol.place(m)`). Texture x (the tensor's last axis) runs along the box's x, y along y, z (the first axis) along z; `z_up: true` stands the box up (its z along the scene's y, its y toward -z), which is how a radar grid [height, north, east] is stored. An `Iso` takes the same placement and then lies exactly on the volume's values (grid point i of W at texture coordinate (i + 0.5) / W, as the sampler reads it).
- **Volume rendering** (`Volume.new(surface, data, table:, density:, step:, stop:, skip:, smooth:, filter:, ...)`; `data` a 3D texture, or a tensor made into an r16f one). The box's back faces are drawn, so the eye may be inside it. Each pixel's ray is clipped to the box and, when `scene:` (a `Scene` drawn earlier in the frame) or `meshes:` (isosurfaces) are given, to the distance of the nearest of them on that pixel, which an extra pass draws into an rgba16f surface the size of the frame from their own uniforms; so opaque things inside, in front of and behind the volume are placed right. Samples are `step` voxels apart (0.5) at whole multiples of the step. A sample at or above the colour table's first value adds `1 - exp(-density * alpha * length)` of its colour, `length` being the step in scene units, front to back (premultiplied, then blended over the frame); the ray stops at `stop` (0.99) coverage. Colour tables: `color_table(lo, step, colors)` (bins of `step` from `lo`, each [r, g, b, alpha], sRGB), `dbz_table()` (the US weather service's 5 to 75 dBZ colours), `smooth: true` blends neighbouring bins. Values are filtered linearly by the sampler, or by hand from 8 texels for formats the device cannot filter (`filter: "hand"` forces it).
- **Empty-space skipping** (`skip: true`, the default): a compute pass takes the largest value of each brick of 8 x 8 x 8 voxels and of the voxel around it (what linear filtering also reads) into a small r32f 3D texture (read back and uploaded, so no 3D storage texture is needed, which wgpu's GL backend lacks). A ray entering a brick whose largest value is below the table's first value jumps to the first sample past it. The skipped samples would have added nothing, so the picture is the same with and without it (checked: 0 values differ). `vol.refresh()` remakes the bricks after the texture changed.
- **Point clouds** (`vol.points(surface, threshold:, every:, size:, jitter:)`): a compute pass counts the voxels at or above `threshold` (every `every`-th along each axis), a second writes them into a buffer just big enough, and an indirect draw shows them in the table's colours with depth testing: round points of `size` pixels (squares of 6 vertices, instanced), or single pixels, one vertex each, for `size` 1. `jitter` (0 to 1) moves each inside its block by a fixed hash so they do not line up.
- **Isosurfaces** (`Iso.new(surface, data, level, color:, gpu:, ...)`, `iso.set_level(l)`, `iso.rebuild()`, `iso.mesh()`, `iso.triangles`): marching cubes with the classic case table of Lorensen and Cline (Paul Bourke's numbering), corner bits set above the level as scikit-image does, triangles facing the lower values. Vertices are where the values cross the level on cube edges (linear); normals are the gradient (central differences at the grid points, one-sided at the faces, interpolated the same way), so the surface is smooth. On the GPU (`gpu: true`): one compute pass counts the triangles, the count is read back, the buffer grows if needed (by half again), a second pass writes them. On the CPU, `scene3d.mc.marching_cubes(t, level)` uses whole-grid tensor operations (no loop over cells in Zyth) and gives `[3T, 6]` (x y z nx ny nz in grid units); `measure(m)` gives (triangles, area, volume). Both paths give the same triangles. Drawn lit on both sides (diffuse and a highlight), depth-tested.
- **Made-up storms**: `scene3d.storms.storm(w, h, d, cells:, melt:)` gives a grid of dBZ with convective cells (leaning with height) and a weak rain layer near the ground, for tests and examples.
- **Checked** (crates/zyth-cli/tests/gfx_vol.rs, programs in tests/gfx/vol; each natively on lavapipe and in headless Chromium on SwiftShader's WebGPU, with the same printed lines): marching cubes against scikit-image 0.26.0 `marching_cubes(method="lorensen")` (tests/gfx/vol/reference.py) on a sphere, a torus, hash noise (every ambiguous case) and a storm's 50 dBZ shell: the same triangle counts (15,528, 14,328, 18,818, 1,112), areas and volumes within 2e-6; the GPU gives the CPU's triangles; a slab of one value gives `1 - exp(-density alpha length)` of its colour within 2 of 255, also with the eye inside; the early stop, front-to-back order, skipping (no pixel changes), half the step (under 1% of values change by more than 4), filtering by hand (none by more than 2), cubes in front of and inside a volume; point counts equal the tensor's.
- **Measured** (`packages/scene3d/bench/vol.zyth`, 960 x 600, best of 5, 2026-12-05; lavapipe / headless Chromium on SwiftShader, both on the CPU, since the RTX 5080 was not reachable): a 256 x 256 x 64 storm over a ground plane, one frame 13.7 / 104 ms with skipping, 13.1 / 269 ms without; with only the cells (most of the box empty) 11.9 / 58 ms against 12.9 / 283 ms; its 50 dBZ shell (6,716 triangles) made on the GPU in 11 / 244 ms and on the CPU in 140 / 260 ms; 218,008 points made in 12 / 71 ms, drawn in 29 / 13 ms as single pixels and 64 / 2,357 ms as 3-pixel squares.
- **Lighting and jitter** (gap-vol, 2026-12-05): `Volume.new(..., shade: true, shadows: true, light: [x, y, z], ambient: 0.3, shadow_every: 1, jitter: 0.0)`, `vol.set_light(dir)`. `shade` lights each sample by the value's gradient (central differences, one voxel apart; the normal points to lower values and is turned into the scene by the box's inverse transpose; the shading fades in as the change per voxel rises to a tenth of the table's step, so flat regions stay unshaded). `shadows` dims each sample by the light the volume lets through to it: a compute pass marches from every voxel (every `shadow_every`-th) toward the light in half-voxel steps and keeps `exp(-sum of density * alpha * length)` in an r16f 3D texture (read back and uploaded, as the brick maxima are), made again by `set_light`, `place`, `refresh` and `set_table`. A sample's colour is multiplied by `ambient + (1 - ambient) * light let through * max(n . l, 0)`. `jitter` (0 to 1) moves each pixel's first sample by up to that part of a step (interleaved gradient noise on the pixel's place in the whole picture), so a large step gives fine noise instead of bands. Unlit volumes get no lighting code in their shader.
- **One marcher.** Each pixel's ray now comes from the pixel itself (the inverse of the projection and view), so the same shader marches one volume's box (`Volume.draw`) or several volumes over the whole frame (`scene3d.compose`). Volumes, points and isosurfaces apply scene3d's `tiled(f, proj)`, so `save_tiled` pictures match one big frame.
- **Exact order with see-through things** (`scene3d.compose`): `Composer.new(surface, layers: 4, stop:, jitter:)`, `comp.draw(f, view, aspect:, scene:, meshes:, volumes: [up to 3], glass: g)`. The see-through meshes, points and lines of a `Glass` (made with `blended: false` when it is only drawn this way) are depth-peeled into `layers` layers, nearer than the opaque things. A layer is one rgba16f surface (gl-compose, 2026-12-05: every backend draws into it; wgpu's GL backend then drew into no 32-bit float surfaces, which it does since item 145): the distance from the eye with 14 bits of mantissa (red as an f16, 4 more bits beside the colour) and the colour as 8-bit square roots of red, green and blue and an 8-bit alpha, packed as whole numbers that an f16 keeps exactly. The distance is rounded in the shader before it is compared and is also the depth each layer's nearest fragment is chosen by, so layers never repeat or skip a fragment, whatever the projection's depth precision. Against the rgba32f layers before (f32 distances, 12-bit colours), on lavapipe: at most 1 of 255 apart where the projection's depth told the fragments apart; where it did not (panes 0.02 apart 124 away, and points beside panes) the old layers lost fragments and the new ones do not. Two fragments of one pixel less than one step apart (a 16,384th to a 32,768th of their distance: 0.0039 at 124, 0.00098 at 30, 0.00012 at 3) may count as one; farther apart they are always two. Measured with two facing panes, the gap kept as two layers on lavapipe and the RTX 5080 (GL) alike: down to 0.0024 at 124, 0.00058 at 30 and 0.000015 at 3 (the f32 layers before: 4 to 5 hundred-millionths of the distance). One full-frame pass then marches all volumes along each pixel's ray: the step is the smallest of the volumes' on that ray, at each sample every volume there adds its extinction and colour (media at one place mix by extinction), and the layers are laid in, front to back, where they fall between samples. A pixel keeps its `layers` nearest see-through fragments; two at the same distance count as one. Up to 3 volumes, so that a shader reads at most 15 textures.
- **See-through points and lines in Glass** (item 48): `glass.points(positions, color:, colors:, size:)` (round, `size` pixels across) and `glass.lines(points, color:, width:, closed:)` (scene3d.lines' wide lines, `glass.joins` "miter" or "round") go into the same weighted sums as its meshes in `glass.draw`, and into the layers of a Composer.
- **r32f without float32-filterable**: checked on devices made without the feature (natively `ZYTH_GPU_HIDE=float32-filterable`, a test switch that leaves features out of the device; in Chromium a device requested without it): filtered sampling of r32f is refused there, and r32f volumes, their light pass, a Composer and isosurfaces filter by hand.
- **Checked** (gap-vol, crates/zyth-cli/tests/gfx_vol.rs: light, tiled, compose, r32f_by_hand; lavapipe and headless Chromium on SwiftShader, the same lines): gradient shading of a ramp within 0.02 of `ambient + (1 - ambient) max(n . l, 0)` lit from four directions, in a turned box and in a stretched box (where the model matrix itself would give 0.86 instead of 1); shadows in a cube lit from above within 0.02 of `0.3 + 0.7 exp(-0.5)`; jitter cuts the 4 x 4-blurred error of a 3-voxel step from 20.9 to 11.2; 3 x 3 tiles equal one frame (0 pixels differ on lavapipe and in Chromium, 4,833 when the volume ignores the tile); two overlapping volumes give the same picture in either order (at most 1 of 255; drawn one after the other they differ by more than 20); a volume cut in two is within 3 of the whole; a pane, a point and a line inside a slab are within 2 of front-to-back compositing (Glass's weighted sums put the volume over the pane, more than 10 off); three panes are exact in any order.
- **Measured** (`packages/scene3d/bench/vol_light.zyth`, 960 x 600, 256 x 256 x 64 storm over a ground plane; lavapipe / Chromium on SwiftShader, both on the CPU): a frame 20 / 132 ms; with jitter 20 / 133; gradient shading 37 / 530; shadows 21 / 236; both 39 / 567; the light let through made again 210 / 3,175 ms (every second voxel: 27 / 324 ms); a Composer with the volume 20 / 137, with two overlapping volumes 42 / 448, with the volume, 8 see-through spheres and 1,000 points in 4 layers 30 / 181 ms. The single marcher against the one before it, alternating runs: 15.7 and 16.6 ms against 15.3 and 14.7 on lavapipe, 112 and 119 ms against 112 and 106 in Chromium.
- **Not done**: the GL backend (WSL, old Linux drivers) was not reachable to test on; no timings on a real GPU.

**Implemented (2026-12-22, night-scene, items 202, 208, 218, 219, 220): big sparse volumes, aircraft, GPU time, clips with a watermark.**

- **Bricked volumes (`gfx.bricks`, `scene3d.sparse`, item 202):** `gfx.bricks(width, height, depth, brick: 8, format: "r8" | "r16f", lo: -32.0, step: 0.5, empty: lo, levels: 1)` is a field filled on the CPU by `b.add(block, x:, y:, z:, max: false)` (a tensor [D, H, W] or a slice [H, W] at an offset; `max: true` keeps the larger value where cells already hold one, which mosaics overlapping radar volumes); only bricks of `brick`³ cells that hold a value at or above `empty` are kept (r8 codes: 0 is nothing, `lo + (code - 1) * step` otherwise, so dBZ from -32 to 95 in 0.5 dB steps; r16f: the value). `b.value(x, y, z)` gives a cell (`?f64`), `b.count()` {bricks, of}. `b.finish()` makes, for each level of detail (each halves the cells along every axis, the largest of 2 x 2 x 2), an atlas (a 3D texture of the kept bricks, each with a one-cell apron copied from its neighbours, so linear filtering is seamless; at most 2048 cells a side) and an index (an rg32f 3D texture of one texel a brick: slot + 1, 0 for none, and the largest value over the brick and its apron); a brick with nothing itself is kept where its apron holds something. It gives {levels: [{atlas, index, dims, bricks, slots, count, bytes}], bytes, dense_bytes, brick, format, lo, step, seconds}. `SparseVolume.new(surface, field, table:, density:, step:, stop:, at:, size:, turn:, z_up:, model:, jitter:, lod: true, lod_bias: 0.0)` draws up to 4 levels like Volume (`draw(f, view, aspect:, scene:, meshes:, fov:)`): each sample picks the level whose cells are about a pixel at its distance (plus `lod_bias`), steps `step` cells of that level, jumps over bricks whose index says nothing or nothing above the table's first value, and reads the atlas filtered. A Composer still draws up to 3 volumes (16 textures a shader may read); more radars are mosaicked into one bricked field first.
- **Aircraft (`scene3d.aircraft`, item 208):** `Aircraft.new(surface, capacity: 20000, size: 12.0, ease: 2.0)`; `update(tensors, time:)` takes `lat`, `lon` (degrees), `alt` (m, NaN as 0), `heading` (degrees from north), `speed` (m/s), `vrate` (m/s), `flags` (1: on the ground) and `id` tensors, one value per aircraft in any row order (zyth.net.pack's `d.tensors()`); it matches ids with the last update (argsort and searchsorted of tensors, on the CPU) and writes one instance buffer of 16 floats an aircraft: the report shown before and the new one with the time it landed. `draw(f, cam, vp, time:)` is one instanced draw of a 9-vertex symbol: the vertex shader moves each report's normal to the WGS84 ellipsoid along a great circle of the sphere of 6,371 km + altitude for the time since the report (at most `max_coast`, 120 s), places it on the ellipsoid, eases from the old track to the new over `ease` seconds (smoothstep), turns the symbol along the projected track at `size` pixels, and hides aircraft behind the Earth. `pick(x, y, width, height, cam, vp, time:, radius: 4)` draws the same instances into a Picker (`Picker.custom(pipe, vertices, uniforms, id, count, instances)`, `pick_outputs()` are new in scene3d.pick) and gives a Hit with the aircraft's `id`, its row as `index`, `kind` "aircraft"; `selected` (a row) is drawn in `selected_color`; `position(row, time)` gives what the shader computes, in f64. Positions are f32 relative to the eye (about a metre).
- **GPU time (`zyth.gfx`, item 218):** `gfx.timing(on = true)` asks every frame's compute pass and render passes for timestamps at their start and end (wgpu's TIMESTAMP_QUERY, asked for where the adapter has it; WebGPU's `timestamp-query` in browsers) and gives whether that is available; the numbers are resolved into a buffer that is mapped after the frame is submitted and read when ready, so measuring never waits for the GPU. `gfx.gpu_times(wait: false)` gives each surface's latest measured frame, one record a pass {surface (`s.id`), frame, kind "compute" or "draw", index, ms}; `wait: true` waits for frames still on the GPU. `gfx.timing_status()` is {available, on, reason}; `ZYTH_GPU_HIDE=timestamp-query` leaves the feature out (for tests). Chrome rounds timestamps to 100 µs unless started with `--enable-webgpu-developer-features`. `gfx.adapter_info()` gives {name, backend ("vulkan", "metal", "dx12", "gl", "webgpu"), type, driver, path "gpu", timestamps}. Frame time is `f.dt` of `s.run`. `scene3d.readout.Readout` draws a small "built in Zyth" readout: frame time and fps, the adapter (on the CPU renderer of item 203 "CPU renderer, N threads, path cpu" instead; since 2026-12-22), GPU time per named pass (`hud.name(s.id, "sky")`) or "not available (why)", and the program's counts.
- **Clips with a watermark (item 219):** `s.record(path, fps:, watermark: "text", watermark_at: "bottom right", watermark_size: 16)` draws the text (white with a dark shadow, 8 px from the corner) into every frame while recording, natively (ffmpeg) and in browsers (WebCodecs into WebM); it shows on screen too. A frame after `stop_recording()` has none.
- **Checked:** crates/zyth-cli/tests gfx_pass (`timing`, `readout`, `recording_watermark`), gfx_geo (`aircraft`), gfx_vol (`sparse`), on lavapipe and in headless Chromium (SwiftShader WebGPU), the same lines; the watermarked clips of both are read by ffprobe (24 frames, 1 s) and ffmpeg (the mark in its corner). **Measured** on the RTX 5080 Laptop GPU in Chrome on Windows (WebGPU): 15,000 aircraft over a globe at 1280 x 720, 131 frames a second (as fast as the page loop ran), GPU 0.04 ms a frame (the globe alone 0.016 ms), an update of 15,000 reports 4 to 7 ms every 10 s; an invented 7000 x 3500 x 33 mosaic of 400 storm cells bricked and uploaded in 0.97 s into 52.5 MB (809 MB dense r8, 3.2 GB float32), drawn at 1280 x 720 at 134 fps, GPU 1.5 ms a frame with levels of detail and 3.8 ms with level 0 only.

**Implemented (2026-12-05, items 47 and 56): playback over time, streaming uploads, wind and flow fields, GRIB2.**

```zyth
use zyth.gfx
use scene3d.playback.{ScanLoop, TimelineBar}
use scene3d.wind.{WindField, Particles, Trails, Arrows, Streamlines, ortho}
use grib.{read, find}

var scans = ScanLoop.new(w, kind: "3d", width: 256, height: 256, depth: 80, capacity: 12)
scans.add(0.0, first_volume)?                         // written at once
scans.stream(gfx.uploader(bytes: 2 << 20, slots: 3))  // a ring of 3 staging buffers of 2 MB
scans.send(300.0, next_volume)?                       // streamed a block per frame
let msgs = read("gfs.grib2")?
let (u, v) = (find(msgs, "UGRD", level: 85000.0)?.south_up(), find(msgs, "VGRD", level: 85000.0)?.south_up())
let field = WindField.new(u[0], v[0], bounds: u[1], geographic: true, scale: 3000.0)
var parts = Particles.new(field, count: 65536, life: 6.0)
var trails = Trails.new(w, fade: 0.96)
w.run { f ->
    scans.update(f.dt, f.events, bar: [20.0, 680.0, 1240.0, 16.0])   // streaming, keys, scrubbing
    scans.draw(f, z: -1.0)                                            // the blended pair, composite
    parts.step(f.dt)
    trails.update(parts, ortho(field.bounds))
    trails.draw(f)
}
```

- **Streaming uploads (`zyth.gfx`):** `gfx.uploader(bytes:, slots: 3)` is a ring of staging buffers the CPU writes into directly (`MAP_WRITE`). `up.write(texture, block, x:, y:, z:, level:)` copies the block (a tensor `[h, w(, C)]` for 2D textures, `[d, h, w(, C)]` otherwise, as `t.write` takes it; rows padded to 256 bytes) into a free slot, submits the copy into the texture and maps the slot again; it gives `false` without doing anything when every slot is still busy, so a frame loop sends the rest next frame instead of stalling. `up.wait(all:)` waits for one slot (or all), `up.stats()` gives `slots`, `slot_bytes`, `free`, `uploads`, `bytes`, `refused`, `waits`, `wait_ms`. A block bigger than a slot and compressed formats are refused (E0420). Natively (`gfx_stream.rs`) and in browsers (`gfx_stream_web.rs`, `mapAsync`).
- **Playback (`scene3d.playback`):** `Timeline` (scan times in any unit; `play`, `pause`, `toggle`, `set_speed` (data time per second), `scrub(t)`, `seek(fraction)`, `step(n)`, `update(dt)`, a `dwell` on the last scan then `repeat`; `pair()` gives the two scans around now and the weight of the second, with `blend: "linear" | "smooth" | "nearest"`; `handle(events, bar:)`: space, arrows, + and -, Home, End, and dragging on the bar). `ScanLoop.new(surface, kind: "2d" | "3d", width:, height:, depth:, capacity:, format: "r32f", vmin:, vmax:, stops:)` keeps up to `capacity` scans on the GPU (a new one replaces the oldest, which leaves the timeline first, so a half-written texture is never drawn); `add(time, data)` writes at once, `stream(uploader, budget:)` and `send(time, data)` stream, `update(dt, events, bar:)` pumps and plays, `draw(f, rect:, z:)` draws the blended pair through a palette (2D; a slice `z` of a volume, blended between slices; or `z: -1` for the highest value of each column, the radar composite). Values are read with bilinear filtering done in the shader (`r32f` is not filterable everywhere); NaN is missing. `palette(stops, vmin, vmax, steps:)` makes the 256-entry colour table (`reflectivity_stops()`: the NWS dBZ colours); `SCAN_WGSL` holds the reading functions for other shaders (gfx-vol's ray marcher can blend two volumes with `pair_textures()`). `TimelineBar.new(surface).draw(f, timeline, x, y, w, h, label:)`.
- **Wind (`scene3d.wind`):** `WindField.new(u, v, bounds: [x0, y0, x1, y1], geographic:, scale:, flip:)` from tensors `[H, W]` (row 0 at y0; `geographic: true`: degrees, wind in m/s moved along a sphere of 6371.0088 km, east-west by 1/cos(latitude)). `Particles.new(field, count:, life:, drop:, method: "euler" | "rk2" | "rk4", seed:, respawn:, points:)` live in GPU buffers; `step(dt, steps:)` (or `step_in(f, ...)` inside a frame) runs a compute pass; particles that leave the field, meet NaN, outlive `life` or are picked at random (`drop`) start again at a random place (a hash of their number and the step, so every device makes the same ones). `Trails.new(surface, fade:, style: "lines" | "points", speeds:)` fades the last trails (two `rgba16f` surfaces, premultiplied, so the fade does not leave an 8-bit smear) and draws each particle's last move coloured by speed; `trails.draw(f)` lays them over a frame. `Arrows.new(surface, field, nx:, ny:, size:)` (instanced, length and colour by speed) and `Streamlines.new(surface, field, seeds: | nx:, ny:, steps:, h:, jitter:)` (RK4 along the unit direction, both ways, traced by a compute pass) draw with `draw(f, ...)`. `ortho(bounds, rect)` maps the field onto the surface. The same steps run on the CPU in f64: `advect(field, points, dt, steps, method:)`, `streamline(field, seed, h, steps)`, `field.at(x, y)`, `field.rate(x, y)`; `FIELD_WGSL` has `wind`, `rate` and `advance` for other shaders. Since gap-wind: `WindField.new(..., ellipsoid: true)` moves geographic particles on the WGS84 ellipsoid (metres to degrees through the radii of curvature along the meridian and the parallel; on the GPU with `sincos_q`, a sine and cosine of about 1e-7 on every device, since WGSL lets the built-in ones be off by 2^-11), and particles start again spread evenly over the ground (uniform in sin(latitude)); a field whose columns go all the way round in longitude (`wrap`, found from the bounds or given) is read across the seam and particles crossing it come in on the other side; `Arrows` of geographic fields are stretched east-west by 1/cos(latitude) so they point the right way on the globe.
- **Wind on the globe (`scene3d.globewind`, gap-wind):** `Drape.new(surface, bounds, wrap:, opacity:, premultiplied:, filter:)` lays a longitude/latitude picture (a texture or a surface; row 0 at the north edge) on a `scene3d.globe.Globe`: `drape.draw(f, cam, globe, picture)` after `globe.draw` draws the tiles the globe chose again with the same vertices (so terrain, skirts, the polar caps and `globe.morph` are followed; depth tested a few steps in front of the globe, not written) and reads the picture at each pixel's latitude and longitude, found from its place on the ellipsoid. `GlobeWind.new(surface, field, count:, life:, ..., width:, height:, fade:)` keeps a geographic field's particles and their `Trails` in such a picture (`latlon_view(bounds)`), so the trails stay where they are on the ground when the camera moves and are never redrawn for it; `wind.step(dt)` moves, fades and draws them, `wind.draw(f, cam, globe)` drapes them and draws each particle's head on the ellipsoid (`show_heads`, `head_size` pixels, `head_height` metres; since item 144 on flat maps too). Streamlines, arrows and barbs go on the globe the same way: drawn into a longitude/latitude picture, then draped. `screen_point(globe, cam, ecef, w, h)` gives where a point is drawn.
- **Wind fields, the rest (item 144):** `GlobeWind.new(...)` without `width`/`height` keeps the trails in a picture that follows the view: each `draw` measures, from the tiles the globe chose that are in view (a point of their grid facing the camera, in front of it, their box on the screen meeting the frame), the part of the field shown and the most pixels a degree east and north takes there; when the picture no longer covers that part, a new one would have texels more than 1.5 times smaller, or its texels are 2.5 times smaller than needed, the next `step` (or `wind.fit(globe, cam, w, h)` at once) makes a new picture over it, padded by `pad` (0.25 of its span) on each side, with `detail` (1.0) texels a pixel, at most `max_side` (4096) texels a side and `max_texels` (4,194,304) in all, carries the trails over (resampled) and keeps the particles in it (`Particles.set_region(bounds)`: particles that leave it or start again do so inside it). `wind.picture_size()` gives [width, height, west, south, east, north]; `wind.refits` counts pictures made. Seen from 300 km over 45 N a texel is about 1 km (a fixed 2048 x 1024 picture: 13.8 x 19.6 km there), and trails are 2 pixels thick instead of 36. With `width` and `height` the picture is fixed over the whole field, as before. A `Drape` with `wrap` takes longitudes round by 360 degrees, so a picture may cover part of a field that goes round and cross its seam ([300, 20, 420, 60]; `drape.set_bounds(b)`); `Trails.update(parts, view, also: [views])` draws the particles through more views (the same one 360 degrees east, for such a picture). The heads are drawn on flat maps and while the globe morphs too: the shader has `geo.proj`'s forward projections (Web Mercator, plate carrée, Mercator, Lambert conformal, polar stereographic, on the ellipsoid) in f32 (within a few metres) and mixes them with the place on the ellipsoid by `globe.morph`. `Streamlines` of a field that goes all the way round go on across its seam, in longitudes past it as `streamline` gives them (181, not -179), and are drawn three times 360 degrees apart, so a line shows on both sides of the 180 degree line. **Checked** (`crates/zyth-cli/tests/gfx_wind.rs`, `tests/gfx/flow/wind_rest.zyth`, the same lines on the RTX 5080 (D3D12, GL), llvmpipe and in headless Chromium): GPU streamlines from 168 E, 172.5 E and 170 W equal to the CPU's f64 lines within 1e-3 degrees, both ways across 180, and drawn at 98 of 98 checked points east of it and 75 of 75 west; heads at 300 of 300 particles (within a pixel) with the points between them bare on a Web Mercator and a Lambert conformal map and half way to the Lambert one; from 20,000 km a 525 x 242 picture over the whole Earth (about a texel a pixel), from 300 km a 1280 x 912 picture over 36.6 to 19.7 W, 41.6 to 50.4 N; trails carried over into the next picture for 5 of 5 rows; 4,096 of 4,096 particles inside the picture after 5 steps. **Measured** (RTX 5080, D3D12 GL, 1280 x 720, 65,536 particles, a frame with `globe.update`, `step`, `draw` and a one-pixel read-back, median of 60 while flying down from 3,000 to 300 km): fixed picture 18 ms; following the view 20 ms with the view measured every 6th frame (`measure_every`, the default), 33 ms measured every frame (measuring is Zyth code on the CPU, about 15 ms for 60 tiles); with a still camera nothing is measured again and both take the same time.
- **Evenly spaced streamlines and wind barbs (`scene3d.windmarks`, gap-wind):** `even_streamlines(field, dsep, dtest:, h:, seed:, max_points:, min_points:, split:)` (Jobard and Lefer 1997: lines traced both ways until they come within `dtest`, half of `dsep` by default, of another line or of themselves; new seeds `dsep` to either side of every point, in the order the lines were made, then the middle of every empty `dsep` cell; distances on the ground for geographic fields; lines cut at the seam unless `split: false`) and `EvenStreamlines.new(surface, field, dsep, color:, ...)`; `field_distance(field, a, b)`. Wind barbs as the WMO station model draws them: `barb_parts(knots)` gives (flags of 50, barbs of 10, a half barb of 5, calm below 2.5) after rounding to 5 knots (ties to even, as matplotlib); `barb_outline(u, v, length:, pivot:, flip:)` is matplotlib's barb polygon point for point; `Barbs.new(surface, field, nx:, ny:, at:, length:, line:, knots: KNOTS_PER_MS, color:, flip:)` draws them (the staff towards where the wind comes from, barbs on its left, on its right south of the equator for geographic fields), `draw(f, view)`.
- **GRIB (`packages/grib`, plain Zyth, editions 1 and 2):** `read(path)` / `parse(bytes)` give every field of every message (`Message`: centre, reference time, grid, `name` (NCEP abbreviations such as `UGRD`, `TMP`), `description`, `unit`, `level_type`, `level` (Pa for isobaric levels), `forecast_time`, `values` as f64 `[Nj, Ni]` in the file's row order with NaN where the bitmap says missing (`[1, points]` for reduced Gaussian grids, with `pl`); `read(path, dtype: f32)` / `parse(bytes, dtype: f32)` give the values in f32 (each the f64 value rounded), and `rows: [a, b]` only rows a to b - 1 in the file's order (`values` `[b - a, Ni]`, `first_row` a; refused for fields with a bitmap, reduced grids and grids scanned by columns), so a big field is worked through in bands of fixed memory (STATUS item 229: PNG, JPEG 2000, CCSDS and simple packing decode only the band, PNG stops reading the image after it; complex and IEEE packing decode the whole field first). Measured on a real MRMS 3 km reflectivity level (7000 x 3500, PNG packing, the `.grib2.gz` from mrms.ncep.noaa.gov) decoded and reduced 4 x 4 as Hyper Radar's server does: peak RSS 931 MB before, 739 MB in f64 now, 307 MB in f32, 128 MB in bands of 500 rows, all giving the same bytes (`crates/zyth-cli/tests/hr_rest.rs` `a_real_mrms_level_in_fixed_memory`); `lats()`, `lons()`, `latlons()`, `projection()`, `ellipsoid()`, `data()`, `south_up()`, `level_name()`; `edition`, and for edition 1 `parameter1` and `level_type1`); `find(msgs, name, level:)`; `gaussian_latitudes(n)`. Grids, with every point's latitude and longitude from `latlons()` on the grid's own Earth (code table 3.2): 3.0 (latitude/longitude), 3.10 (Mercator), 3.20 (polar stereographic), 3.30 (Lambert conformal, one or two standard parallels), 3.40 (Gaussian, regular, and reduced over the whole Earth), through `geo.proj` (which gained `mercator(lat_ts:, lon0:, e:)`); `grid_relative` says whether u and v follow the grid; `earth_winds(u, v)` turns such a pair to east and north (and clears `grid_relative`; winds already east/north come back as they are) by `m.turn_angles()`, the angle at each point from the grid's x axis to east: n (lon - LoV) for Lambert conformal (n the cone constant), lon - LoV for north and -(lon - LoV) for south polar stereographic, 0 for latitude/longitude, Gaussian and Mercator grids (exact for these conformal projections; checked against PROJ's directions at every point of five grids written by ecCodes with the grid-relative flag: angles within 6e-9 degrees, winds within 1.5e-9 m/s, `packages/grib/tests/earth_winds_test.zyth`). **Rotated grids and regridding (2026-12-22, day-globe2, STATUS items 144 and 220):** grid 3.1 (rotated latitude/longitude: COSMO, ICON-D2, HARMONIE) is read with its south pole and angle of rotation (`pole_lat`, `pole_lon`, `rotation`; `lats()`/`lons()` are then rotated coordinates, `latlons()` geographic ones, the angle taken off the longitudes as ecCodes does), `turn_angles()` gives its winds' turn (minus the bearing of the true north pole from rotated north), and `rotate(lat, lon, plat, plon, angle)` / `unrotate(...)` convert tensors of points. `regrid(m, [west, south, east, north], ni, nj)` puts any grid 3.0, 3.1, 3.10, 3.20 or 3.30 field on a latitude/longitude grid (rows south to north, scanning mode 64, what `south_up()` and `WindField` take): each point the bilinear blend of the four source points around where it falls (`grid_place(m, lat, lon)`, through `geo.proj`'s new tensor `forward_many`), NaN outside the grid; grid-relative winds are refused until turned. `earth_winds(u, v, along_scan: true)` takes grid-relative winds along the scanning directions (u along increasing i, v along increasing j) instead of the projection's x and y. Checked by packages/grib/tests/rotated_regrid_test.zyth against ecCodes 2.50 (points of three rotated grids written by it, one with an angle of rotation, within 1e-5 degrees) and PROJ (ob_tran directions for the turned winds, lcc/stere/merc forward projections plus a NumPy bilinear blend for the regridded values, within 1e-5 and 1e-6); live, today's HRRR 850 hPa wind turned and regridded to 1 degree equals the same steps in PROJ and NumPy (grib_remote_live). `wind_globe.zyth -- --hrrr` draws HRRR on the globe this way (0.05 degree, 1541 x 701). Products 4.0 to 4.15; data 5.0 (simple), 5.2 (complex), 5.3 (complex with spatial differencing of order 1 or 2), 5.4 (IEEE 32-bit), 5.40 (JPEG 2000), 5.41 (PNG, grey 1 to 16 bits, RGB for 24 and RGBA for 32) and 5.42 (CCSDS), bitmaps, scanning modes (direction, column order, alternating rows). Edition 1: sections 1 to 4, grids 0 (latitude/longitude), 1 (Mercator), 3 (Lambert), 4 (Gaussian, regular or reduced) and 5 (polar stereographic, true at 60 degrees), grid-point simple packing with IBM reference values, bitmaps; table 2 parameters named as GRIB2's, level types given as GRIB2's too. Values are scaled with ecCodes' step-by-step powers of ten (10^-6 is 1.0000000000000002e-06 there), so they are the same doubles. Refused with what they are: spectral data (5.50, 5.51), complex packing with missing values inside the groups, lossy JPEG 2000 samples wider than 24 bits (lossless ones, as GRIB2 writes them, are exact at any depth), edition 1 second-order and spherical harmonic packing, predefined grids and bitmaps. The bits are unpacked with tensor operations: two global 0.25-degree GFS fields (1,038,240 points each, template 5.3) read in 197 ms. The grib package needs `geo` installed beside it (`.zyth/pkg/geo`). **Parts of a file on a server (`grib.remote`, 2026-12-22, STATUS item 220):** `fetch(url, ["UGRD:850 mb", "VGRD:850 mb"], idx:, agent:, timeout:)` reads the `.idx` inventory beside the file (wgrib2's short inventory, as NOAA writes it for GFS, HRRR, NAM and the rest on its open-data buckets), takes only the wanted messages' bytes with `Range` requests (neighbours joined into one; a server that answers 200 with the whole file is an `Err`) and decodes them; `parse_idx(text)` and `ranges(entries, wanted)` are the steps on their own. The 850 hPa wind of a 0.25-degree GFS analysis (a 500 MB file) is 1.9 MB in one request, about 2.5 s here; GFS and HRRR (1799 x 1059 Lambert) winds fetched this way decode to the same numbers as ecCodes 2.50 on the same bytes (tests/app/geodata/grib_remote_live.zyth and .py, `ZYTH_TEST_GEODATA=1`). `packages/scene3d/examples/wind_globe.zyth -- --gfs` draws today's GFS run this way (`--url URL` any file with an inventory). ECMWF's open data (data.ecmwf.int, 2026-12-22, day-globe2) writes a JSON `.index` instead (one object a line with `param`, `levelist`, `levtype`, `step`, `_offset`, `_length`): `parse_idx` reads both kinds (an ECMWF entry's level is its `levelist`, or `levtype` such as `sfc`), and `fetch` asks for `.index` (the name with `.grib2` replaced) when the `.idx` is 404, so the IFS 850 hPa wind is `fetch(url, ["u:850", "v:850"])`; checked against ecCodes on today's IFS run (CCSDS packing) by the same live test, and `wind_globe.zyth -- --ecmwf` draws it.
- **Raw-sample decoders (`zyth.media`, for the grib package):** `media.decode_jpeg2000(bytes)` (a JPEG 2000 codestream or JP2 file; i64 `[H, W]` or `[H, W, C]`), `media.decode_png_samples(bytes)` (samples at their stored depth, not expanded or converted) and `media.decode_aec(bytes, count:, bits:, block:, rsi:, flags:)` (CCSDS 121.0-B adaptive entropy coding, with GRIB2's `ccsdsFlags`); `bytes` a u8 tensor or a list of bytes; `scale: [r, e, d]` with `dtype: f32` (or f64) gives the numbers GRIB means, (x 2^e + r) 10^-d in doubles then rounded to the dtype, made as the samples are decoded (8-bit RGB/RGBA channels joined first, the first highest), so no whole-number copy of a big field is held; `range: [first, count]` keeps only those values; the PNG decoder reads the image a row at a time; E0668 for data they cannot decode or settings they cannot use. Pure Rust, natively and in the browser runtime: hayro-jpeg2000 0.5.0 (Apache-2.0 OR MIT, without its SIMD and image-crate parts; vendored in third_party/hayro-jpeg2000-0.5.0 with a whole-number path, so reversible codestreams, the lossless kind GRIB2 writes, are decoded exactly at every depth up to 31 bits; lossy ones still go through its f32 path, exact to 24 bits, and wider lossy samples are refused) adds 312 KB to the native `zyth` (webgpu build) and 246 KB to `zyth.wasm`; rust-aec 0.1.1 (MIT) adds 12 KB and 10 KB; PNG uses the png crate already linked.
- **Checked** (`crates/zyth-cli/tests/gfx_flow.rs`, programs in `tests/gfx/flow`, each printing exactly its `.out` on lavapipe/llvmpipe (Mesa's software Vulkan) and in headless Chromium (SwiftShader WebGPU)): the timeline's arithmetic; blended colours of 2D scans, missing values, a 3D slice and composite, exactly; a scan streamed in five blocks with the old pair drawn until it arrived and the texture read back exactly; GPU particles within 2e-5 of the CPU's f64 steps in a solid-body rotation, and the radius growth of Euler, midpoint and RK4 equal to |R(i ω dt)|^n; trails fading by exactly 1/2 a frame (read from the float surface); arrows' direction and length; streamlines on their circles within 1e-4; a real GFS file. The grib package's tests compare 24 fields in 12 files with ecCodes 2.50 (`packages/grib/tests/make_reference.py`): all header keys equal and every value equal to 1e-15 relative (in practice the same doubles); two of the files are real NOAA GFS output (public domain). The RTX 5080 could not be reached on 2026-12-05 (WSL's GPU paravirtualization failed: `dxgvmb_send_create_process failed -75`), so no native GPU frame times are given.
- **Checked since gap-wind** (2026-12-06, lavapipe and headless Chromium on SwiftShader, the same lines but three counts of pixels at line edges): `packages/grib` (`zyth test`, 4 tests): 69 fields in 21 files equal to ecCodes 2.50 (values to 1e-15 relative; JPEG 2000 of 1 to 24 bits, PNG of 1 to 32 bits, CCSDS of 1 to 32 bits, with bitmaps; GRIB1 latitude/longitude, Gaussian, Mercator, polar stereographic and Lambert), the coordinates of every grid kind in both editions within 1e-9 degrees of ecCodes' `latitudes` and `longitudes` (ecCodes 2.50 ignores scanning mode 0 for Lambert coordinates, going north from the first point; for that file the reference is PROJ, stepping south as the WMO's scanning mode says); `tests/gfx/flow/grib_packing` the same numbers in the browser. `tests/gfx/flow/globe_wind`: 10 m/s north for 100,000 s gives 1,000,000.0 m along the WGS84 meridian (994,498.6 m with the sphere), east at 60 N within 1e-9 degrees, the GPU within 1e-4 degrees of the CPU for every method, the seam crossed without a restart; every checked cell centre of a draped 10-degree pattern shows its cell over Europe (152), the Pacific (67), the north pole (134) and at morph 0.5 (210) and 1 (84); from two cameras 273 and 275 of 278 particles sit on their trail (within a pixel) with every point between the trails bare, and 271 of 271 heads drawn. `tests/gfx/flow/marks`: barb parts as matplotlib 3.11.2 for 428 speeds and 48 outlines (592 points) within 1e-12; streamlines in a rotation, a jet and a global field never closer than 0.5 dsep (0.508, 0.5001, 0.5011), every probe point within dsep of a line (the farthest 0.80, 0.82, 0.80 dsep), circles within 1e-4; drawn, 1067 of 1067 sampled points lit, draped on the globe 314 of 334; a barb's staff, flag and bare sides; an arrow at 60 N pointing to 45 degrees on the ground.
- **Measured** (`packages/scene3d/examples/flow_bench.zyth`, each frame ending with a small read-back so its time includes the GPU's work; llvmpipe at 1280 x 720 / Chromium on SwiftShader at 640 x 360, both on the CPU; 256 x 256 x 80 r32f volumes, 21 MB): a slice of the blended pair, no uploads, median 4.3 / 7.2 ms; a frame with a whole volume written at once, worst 35 / 29 ms; frames streaming it through the uploader (2 MB slots x 3, ten frames per volume), worst 5.0 / 13.4 ms (median 4.0 / 8.3 ms). 65,536 particles with trails: 13.6 / 13.7 ms a frame.

---

**Implemented (2026-12-21, STATUS item 203): the CPU renderer behind `zyth.gfx`.** Where no GPU can draw (a browser without WebGPU, a machine without an adapter) `zyth.gfx` draws on the CPU instead, with the same program, the same calls and the program's own WGSL; nothing changes for the program except what it can ask:

```zyth
use zyth.gfx
let r = gfx.renderer()          // {path: "gpu" | "cpu", adapter: str, speed: f64, threads: i64}
let scale = if r["path"] == "cpu" { 0.5 } else { 1.0 }   // e.g. draw at half size and scale up
```

- **Choosing:** once, before the first surface, shader or buffer: `ZYTH_GFX=cpu` or `gpu` in the environment, or `gfx.renderer("cpu" | "gpu" | "auto")` (E0420 after something was made, or `gpu` where none can draw). Otherwise the GPU when one can draw, else the CPU renderer. `gfx.available()` is now true wherever something can draw (always). `speed` is millions of simple pixels a second with all the renderer's threads (measured once, on the CPU path; 0.0 on the GPU), so an app can choose its detail: a smaller surface scaled up, fewer ray-march steps. `ZYTH_GFX_THREADS=N` sets the threads natively (every core by default); pages draw on one thread.
- **Shaders:** the WGSL is parsed and validated by naga (the compiler inside wgpu) and each entry point is compiled when its pipeline is made into a register program run on batches of 16 invocations (fragments as 4 quads of 2 x 2 pixels, so derivatives and `textureSample`'s level work; a compute workgroup, up to 256, in one batch, so barriers and workgroup memory hold). Supported: vertex, fragment and compute stages; scalars, vectors, matrices, arrays, structs, function, private and workgroup variables, uniform and storage buffers (runtime-sized arrays, `arrayLength`, atomics), every control-flow statement and `discard`; the built-in functions except subgroup ones; textures 2D, 3D, 2D arrays and cubes (sampled, depth, storage), samplers and comparison samplers, `textureSample*`, `textureGather*`, `textureLoad`, `textureStore`, `textureDimensions`, `textureNumLevels`, `textureNumLayers`. Not yet (an E0420 error naming the feature when the pipeline is made, never a wrong picture): 64-bit numbers, subgroups, 1D and multisampled textures, texture atomics, ray queries, `override`s without a value.
- **Drawing:** triangles, triangle strips, 1-pixel lines and points; clipping, culling, the top-left rule; standard and reversed depth, read-only depth, `frag_depth`; the blends, extra outputs, depth-only and float surfaces, indexed, instanced and indirect draws; textures in every uncompressed format and BC1-5, BC7 and ETC2 (decoded when uploaded; not BC6H and ASTC, which `gfx.formats()` leaves out), mips, anisotropic filtering. Work is split by 64 x 64 screen tiles over threads. `samples: 4` is accepted and drawn with one sample per pixel (no smoothing yet). `gfx.lose_device()` pretends a loss (the events come, nothing is lost).
- **Where:** natively off screen (`gfx.surface`; `gfx.window` is E0420 on the CPU path) and in pages (a 2D `<canvas>` with the same events; frame loops wait for the browser's next frame, with JSPI or, in browsers without it such as Safari before 27, on the asyncify runtime `zyth-async.wasm`, which lists the CPU renderer's two waiting imports and which the loader also takes when the page has no WebGPU but the program draws; `gfx.renderer("cpu")` in a page that has WebGPU waits the same way). Not on this path: recording videos, binding `gpu` tensors.
- `ZYTH_GFX_DUMP=DIR` writes every surface's last frame (for comparing the two paths: `crates/zyth-cli/tests/gfx_cpu.rs`), `ZYTH_GFX_PROFILE=1` prints where the CPU renderer's frame time went.
- **Compiled shaders** (2026-12-22): each entry point's register program is compiled to machine code the first time it draws, with Cranelift (the code generator `zyth build --aot` uses) on x86-64 (Linux, macOS, Windows: the 16 lanes of a batch as four 128-bit vectors, SSE4.1 at least, AVX where the processor has it) and on AArch64 (Linux and macOS, NEON), and to a WebAssembly module with SIMD128 in pages (one module per program, sharing the runtime's memory; a batch runs quad by quad). Texture loads, linear lookups at level 0 of 2D and 3D textures and derivatives are machine code too; other texture lookups, atomics, storage writes and library functions (`exp`, `sin`, ...) call back into the interpreter for that one operation. A program the compiler cannot take, other processors and browsers without WebAssembly SIMD keep the interpreter; `ZYTH_GFX_JIT=0` asks for it, and the two give the same pictures (`compiled_shaders_draw_as_the_interpreter` in `crates/zyth-cli/tests/gfx_cpu.rs`; bit for bit in the unit test `gfx_cpu::tests::compiled_shaders_match_the_interpreter`, run on x86-64, Apple M4 and AArch64 Linux). Linear filtering is done as lerps along each axis, as GPUs do, so a constant field stays exactly constant.
- **Pages:** the full runtime and the page runtimes also come built with WebAssembly SIMD (`zyth-simd.wasm`, `NAME-simd.wasm`, made by `scripts/build-playground.sh`; `zyth build --target web` ships it beside the plain one, named in `manifest.json` as `simd_wasm`, and a page loads it where the browser has SIMD and JSPI). **Band workers** (2026-12-22, STATUS item 230): the page's runtime is one WebAssembly instance without shared memory (shared-memory threads need a standard library built with atomics, which stable Rust's prebuilt one is not, and pages served with COOP/COEP), so the page starts Web Workers, each with its own instance of the same runtime and so its own CPU renderer, and they draw strips of 16 rows of a frame (strip i by worker i % n). The page's renderer keeps a log of what is made (in order, so a worker makes the same numbers) and a version of every buffer's and image's contents; a frame goes to the workers as one message (the log since the last frame, the contents that changed, of a texture only the parts written, and the draws), their rows come back and go into the page's images, and the page shows a canvas's frame when every band is in. One frame is in flight: the program goes on with its next frame while the workers draw, and anything that reads or replaces a surface's images, draws or dispatches waits for it first. Frames under 65,536 pixels and frames whose shaders write buffers or storage textures are drawn by the page's own renderer. Each worker keeps its own copy of only the textures its frames sample, at most 384 MB of them; the one used longest ago is given back when more would be kept (and sent whole when used again), a texture made as zeros costs nothing to send (writes into it go as parts), and a frame whose own textures need more than 384 MB is drawn by the page's renderer. A whole level of 1 MB or more (a texture first kept, or given back and used again) and a surface's image of 1 MB or more do not go in the message: the page sends them in pieces of 4 MB copied straight out of its memory, transferred, one worker at a time, each written by the worker straight into its texture, so a big atlas is never cloned for every worker at once. Texels are kept as 4 bytes a channel, except textures of 8-bit formats (rgba8unorm, rgba8unorm-srgb, r8, rg8, bgra8, and compressed formats decoded to 8 bits) with at least 262,144 channel values (a 256 x 256 RGBA texture), which keep a byte a channel and are read as the same values (a 4096 x 4096 RGBA atlas: 67 MB instead of 268; sRGB alpha stays linear, as on GPUs); smaller ones stay 4 bytes a channel, where compiled shaders load texels directly (`ZYTH_CPU_BYTE_TEXELS=N` sets the threshold, 0 for every 8-bit texture). This holds natively too. `globalThis.zythCpuWorkers` sets how many (0: none; by default one fewer than the cores, at most 8, none with fewer than 3); `gfx.renderer()` then says e.g. `CPU renderer (8 page workers, WebAssembly)` with `threads` 8; `globalThis.zythBandStats` holds what the frames cost. Hyper Radar's Phase 0 view (globe, 2,000 aircraft, a 256 x 256 x 40 volume) at 640 x 360 in headless Chromium: 5.6 frames a second on one thread, 18 with 4 workers, 31 with 8.
- **Speed** (`packages/scene3d/bench/phase0.zyth`, Hyper Radar's view: globe, 2,000 aircraft, one 256 x 256 x 40 volume, 960 x 540, 30 frames each with a read-back; measured on a shared 24-core machine, before and after side by side): 4 threads 5.2 -> 17.5 frames a second, 24 threads 13.7 -> 44.3 (Mesa's lavapipe: 30.9), the volume alone on 4 threads 7.0 -> 28.8; in headless Chromium (1 thread) 0.7 -> 2.9. The 30 frames a second on a 4-core laptop are not reached yet; an app on the CPU path draws smaller and with fewer ray-march steps (`gfx.renderer()["speed"]`).

### 19.7 Full-screen terminal programs (`zyth.curses`)

**Requirement (2026-11-22).** Terminal support beyond `zyth.term`: the whole of ncurses, built into Zyth, so that full-screen programs (editors, dashboards, consoles, forms) are written in Zyth and programs written for ncurses or Python's `curses` carry over.

**Implemented (2026-11-22).** `use zyth.curses`, in Rust inside the runtime (no C library is loaded; Linux, macOS, Windows consoles in virtual-terminal mode):

- **Names and values are ncurses' own.** Window methods follow Python's `curses` (`win.addstr(y, x, s, attr)`, `getch`, `getmaxyx` as tuples); the C functions are module functions (`mvwaddstr(win, y, x, s)`, `wrefresh`, `keypad(win, true)`), with the same attribute bits, key codes (`KEY_UP` 259, extended keys such as `kUP5` numbered as ncurses numbers them from the terminal's entry), mouse masks, request codes and error codes. `curses.LINES`, `COLS`, `COLORS`, `COLOR_PAIRS` and `stdscr` follow the screen.
- **The screen.** Windows, sub-windows sharing their parent's cells (with ncurses' touch semantics), pads, `overlay`/`overwrite`/`copywin`, `putwin`/`getwin`, `scr_dump`/`scr_restore`; `wnoutrefresh` builds a virtual screen and `doupdate` sends only what changed (cursor moves, attribute changes, erase to end of line, the terminal's scrolling region for lines that moved), in one write with synchronized output. Wide and combining characters; line drawing as Unicode on UTF-8 terminals.
- **The terminal.** Its compiled terminfo entry is read (legacy and 32-bit number formats, extended capabilities) and its strings filled by `tparm`; without an entry (Windows, an unknown TERM) the ANSI sequences every terminal now understands. Modes (`cbreak`, `raw`, `echo`, `nl`, `halfdelay`, `nodelay`, `timeout`, `notimeout`, ESCDELAY), keys from the entry plus the sequences xterm-like terminals send, the mouse (SGR and X10 reports, clicks, double and triple clicks, wheel, motion), colors (8, 256, default colors, `init_color` through the terminal's palette or RGB), `KEY_RESIZE` on SIGWINCH, Ctrl-Z (the terminal restored, drawn again after `fg`), and the terminal given back when the program exits, fails (before the error is shown) or is killed.
- **The libraries.** Panels; menus (libmenu: formats, marks, one or many values, spacing, patterns, the mouse, hooks); forms (libform: pages, field navigation in order, sorted and by direction, the editing requests, word wrapping, scrolling and growing fields, justification, the field types ALPHA, ALNUM, ENUM, INTEGER, NUMERIC, REGEXP (POSIX extended, own matcher), IPV4 and types written in Zyth, hooks); soft labels (all four layouts); `ripoffline`; `filter`; Python's `Textbox` and `rectangle`.
- **Checked against ncurses itself** (`tests/curses/oracle.py`, golden test `curses_screens_match_ncurses`): the same programs run with ncurses 6.2 (Python's `curses`, and C programs linked with libmenu and libform) and with Zyth side by side in tmux, with the same keys, mouse reports and size changes; 34 screens compared cell by cell (characters, colors, attributes) and the cursor: all the same. Under a pseudo terminal (`tests/curses/pty_run.py`): the API, key decoding, a resize, dumps, field types.
- **Where it differs from ncurses, on purpose:** writing the last cell of a window is not an error; form fields check typed characters by their type (ncurses' wide-character build skips that check); one screen per program (no `newterm` on a second terminal; `newterm(type)` picks the terminal type); colors redefined with `init_color` on terminals without a palette are sent as RGB.

### 19.8 Terminal keys, text escapes, queries and characters (`zyth.term`)

**Requirement (2026-11-29, docs/STATUS.md items 63-66 and 79).** Programs see every key as the terminal knows it (every modifier, releases, Tab apart from Ctrl-I); write links, styled underlines, notifications and the task-bar mark; ask the terminal what it can do without ever hanging; measure text by grapheme clusters; set the cursor and tab; and the full-screen view moves smoothly unless motion is turned off.

**Implemented (2026-11-30)** in crates/zyth-interp/src/term_keys.rs (term.rs and term_screen.rs call into it at marked places):

- **Keys.** `term.key(timeout: SECONDS, release: false)` gives `Some({key, mods, kind, text})` or `None` when nothing came in time: `key` is the unshifted key (`"a"`, `"enter"`, `"tab"`, `"escape"`, `"up"`, `"f13"`, `"kp_enter"`, `"left_shift"`, `"media_play"`, `"paste"`, `"mouse"` with `x`, `y`, `button`), `mods` a list of `"shift"`, `"alt"`, `"ctrl"`, `"super"`, `"hyper"`, `"meta"` (lock keys in `locks`), `kind` `"press"`, `"repeat"` or `"release"`, `text` what the key types. Decoded from the kitty keyboard protocol (`CSI code:shifted;mods:kind;text u` and its classic-form keys), xterm's modifyOtherKeys (`CSI 27;mods;code ~`) and the classic bytes. `term.start` asks the terminal (see queries) and, where it answered `CSI ? u`, pushes a kitty entry (`CSI > 0 u`, inside the alternate screen when the full-screen view is on, since each screen has its own stack) and pops it at `term.stop`, `term.suspend`, Ctrl-Z and exit; elsewhere it uses modifyOtherKeys level 2. The enhanced keys are on only while the editor, `term.pick` or `term.key` reads (`CSI = 1 ; 1 u`, or `CSI > 4 ; 2 m`); while a job runs the keys are classic so that Ctrl-C stays a signal. `release: true` asks for flags 27 (event types, every key as an escape, the text) and keeps them between calls until the next working mode, so that releases between calls are not lost; Ctrl-C then comes as a key (it still counts toward the five that leave). `term.start(..., keys: false)` leaves the keyboard alone. Off a terminal `term.key` reads the next character of stdin.
- **The line editor** reads the same events: Shift+Enter, Alt+Enter and Ctrl+Enter add a new line; Ctrl-I, Ctrl-M, Ctrl-J and Ctrl-H keep their classic meaning (Tab, Enter, new line, Backspace) so habits still work; the Esc key in the kitty form needs no wait; Ctrl-Z while reading stops the program as a shell program does.
- **Richer text.** `term.link(text, url, id: "", force: false)` (OSC 8; the text alone when stdout is not a terminal; control characters are taken out of the address). `term.paint` style words `curly`, `dotted`, `dashed`, `double` (each written as `CSI 4 m` then `CSI 4:N m`, so a terminal without styles keeps a plain underline), `underline_color COLOUR` (`CSI 58:2::r:g:b m`) and `overline` (`CSI 53 m`); existing words write what they wrote before. The full-screen view keeps all of these and links per cell (its SGR reader now takes colon sub-parameters, so `4:3` is no longer read as underline plus italic). `term.notify(title, body)` writes OSC 99 in kitty, OSC 9 in iTerm2 and OSC 777 elsewhere (foot, WezTerm, Ghostty, urxvt; ignored by terminals without it), wrapped for tmux; it gives the way used, or false off a terminal. `term.progress_mark(percent | "error" | "busy" | "paused" | None)` writes OSC 9;4 (Windows Terminal, ConEmu, Ghostty, iTerm2 3.6), except in kitty, WezTerm, foot and older iTerm2, which would show OSC 9 as a notification; true when written.
- **Asking the terminal.** `term.caps(refresh: false)` gives `{tty, answers, da1, name (XTVERSION), fg, bg (Some("#rrggbb")), dark, cell (Some({w, h, from})), truecolor, kitty_keys, kitty_graphics, sixel, sync, graphemes, ms}`; `term.colors()` and `term.is_dark()` (dark when the terminal did not say). All questions are written at once, Primary Device Attributes last: terminals answer in order and every terminal answers DA1, so its answer ends the wait, usually after one round trip; a terminal that answers nothing costs 200 ms, never more. The questions: `CSI ? u`, `CSI > 0 q`, OSC 10 and 11, `CSI 16 t` (else the pixel size from TIOCGWINSZ), DECRQM 2026 and 2027, a kitty graphics query, and when `COLORTERM` does not say truecolor a 24-bit SGR followed by DECRQSS. Keys typed meanwhile are given back to the next read (the editor, `term.key`, curses). The answer is kept; `TERM=dumb` or no terminal asks nothing. Rust code in the interpreter uses `background_rgb()`, `cell_pixels()` and `supports(name)`.
- **Grapheme clusters.** `term.width`, `term.clip`, the line editor (cursor movement, Backspace, Delete) and the full-screen view's cells take an extended grapheme cluster (UAX 29, unicode-segmentation 1.13.3) as one unit: ZWJ emoji sequences, flags, skin tones, keycaps, variation selectors, Hangul jamo and letters with marks; its width (at most 2) comes from unicode-width 0.2.2, whose tables are Unicode 17.0. Mode 2027 is turned on when the terminal reports it recognized and off. Against Python's wcwidth 0.6.0 (Unicode 17) on 28 tricky strings, 25 agree; the other three on purpose: a lone regional indicator (1, East Asian Width N; wcwidth 2), a ZWJ between two letters (two clusters by UAX 29: 2; wcwidth 1), the soft hyphen (0; wcwidth 1).
- **Cursor and tab.** `term.cursor(shape: "block" | "bar" | "underline" | "default", blink: true, color: "#rrggbb" | "default")` (DECSCUSR, OSC 12 and 112). `term.title` already set the tab title (OSC 0); the title is now pushed on the terminal's title stack (`CSI 22;0 t`) at start and popped at the end. `term.tab_color(colour | None)` writes iTerm2's OSC 6 (only in iTerm2: Windows Terminal, kitty and WezTerm have no sequence for a tab's colour). Everything set (cursor, colours, the progress mark, the kitty entry, mode 2027, the title) is put back at `term.stop`, at exit, on Ctrl-Z (and set again after `fg`) and when the program is killed (SIGTERM, SIGHUP, SIGQUIT, SIGABRT; Unix).
- **Motion.** New spinner looks `dots`, `bounce`, `orbit`, `meter`, `moon` (every frame as wide as the others). In the full-screen view Page Up and Page Down scroll in six eased steps (16 ms apart), F2 slides the side panel in and out over six frames, and a pick box opens from a strip in the middle over five; `term.start(..., motion: false)` or `ZYTH_REDUCED_MOTION=1` (any value but 0) makes each a single frame.
- **zyth.curses.** The default stays ncurses' own (the oracle cases still match). `curses.kitty_keys(flags = 1)` pushes the kitty protocol (popped at `endwin` and Ctrl-Z, pushed again after; 0 turns it off) and gives whether the terminal said it has it; `getch` then still gives ncurses' codes (a release is skipped, `Shift+Enter` is 10) and `win.get_key()` / `curses.get_key()` give the event map above (none when the window's delay passed). `win.addstr(..., link: url)` and `addnstr` put a link on the cells written; `doupdate` opens OSC 8 at the first such cell and closes it before an erase, at the cells after, and at the end of every update. Combining marks and joiners join the cell before the cursor exactly as the wide ncurses does (checked by the oracle case `graphemes`): at most five characters a cell (CCHARW_MAX), at the start of a line the last cell of the line above, nothing at the window's first cell, and after a wide character the mark lands on its second half, which is never drawn. Cell widths in curses stay per character (`wcwidth` as ncurses uses it, from unicode-width), so a ZWJ sequence takes the cells ncurses gives it; menus and soft labels measure the same way.
- **Tested** (crates/zyth-cli/tests/term_keys.rs, programs in tests/term/keys/, driven by tests/term/keys/drive.py which plays the terminal): the events of real kitty, modifyOtherKeys and classic sequences; the exact bytes of every escape; the questions against a terminal that answers everything, one that answers only DA1, one that never answers (returns after the 200 ms time-out) and no terminal; Ctrl-Z as a signal and as a key, and SIGTERM, each followed by the bytes that put everything back; frame counts with motion on and off; widths against wcwidth; curses `kitty_keys`, `get_key`, `getch` and links. Unit tests in term_keys.rs cover the parser, the answers and a silent terminal's time-out.
- **Not done:** the full-screen view's motion runs inside the key handler (the keys typed during the 100 ms wait their turn); a terminal that answers queries later than 200 ms (a slow SSH link) leaves its answers to be read and skipped by the next key read, so `term.caps()` says less there; the pick box opens but does not fade (the view draws in the program's own colours, with no alpha to blend).

### 19.9 Terminal looks: colour depth, gradients, themes, boxes, progress bars, big text (`zyth.term`)

**Requirement (2026-11-29, docs/STATUS.md items 70-73, 77, 78).** Colour that fits the terminal, gradients and effects on any text, themes, boxes and rules in normal output, progress bars and big text, each falling back quietly where the terminal lacks it.

**Implemented (2026-11-30).** In `zyth.term` (crates/zyth-interp/src/term_looks.rs, term_color.rs, term_theme.rs, term_box.rs, term_progress.rs, term_figlet.rs):

```zyth
use zyth.term
term.theme("auto")                                        // light or dark from the terminal
print(term.banner("Zyth", font: "slant", style: "gradient #ff6b6b #4ecdc4"))
print(term.paint("done", "bold success"))                 // names by meaning come from the theme
print(term.box("Hello", title: "Box", note: "ok", border: "rounded"))
print(term.rule("Part 2"))
let b = term.progress(total: 100, label: "files", style: "smooth", taskbar: true)
for i in 0..100 { b.advance()  print("lines print above the bar") }
b.done()
term.effect("Saved", "shimmer", seconds: 1.0)
print(term.emojize("Ship it :rocket:") + " " + term.icon("check"))
```

- **Colour depth.** Every colour `zyth.term` writes (`paint`, `gradient`, boxes, bars, the footer, spinners, the full-screen view) passes through one rewrite that fits it to the output: **truecolor** as it is; **256**: the nearest xterm-256 colour as Python's Rich picks it (the grey ramp by lightness when the saturation is under 15%, else the 6x6x6 cube); **16**: the nearest of the 16 ANSI colours by Rich's "redmean" distance over Rich's standard palette; **none**: no colour, other styles (bold, underline ...) kept, as no-color.org asks; and **plain text, no escapes at all**, when the output is not a terminal. The depth is found as Node's supports-color (chalk) finds it: `FORCE_COLOR` (`0`/`false` plain; `1`/`true`/empty at least 16 colours; `2` at least 256; `3` truecolor; it also turns colour on in a pipe), then not a terminal (plain), `TERM=dumb`, Windows consoles (truecolor), CI services, `COLORTERM=truecolor` or `24bit`, `TERM` xterm-kitty/xterm-ghostty/wezterm, `TERM_PROGRAM` (iTerm.app 3+: truecolor; Apple_Terminal, which has no 24-bit colour: 256), the terminfo entry (`Tc`/`RGB` flags, `colors`), `TERM` ending in `-256color` (256), `TERM` xterm/screen/vt100/rxvt/linux/...color/ansi or any `COLORTERM` (16). `NO_COLOR` (set, not empty) then takes the colour away; it wins over `FORCE_COLOR`, as in Rich. **The terminal's answer (2026-12-06, STATUS item 152).** When this gives 16 or 256 colours and neither `FORCE_COLOR` nor `NO_COLOR` is set (SSH passes on neither COLORTERM nor TERM_PROGRAM, so Windows Terminal over SSH looks like `xterm-256color`), the terminal is asked and 24-bit colour is used when it shows it has it: a 24-bit test background (`CSI 48:2::1:2:3 m`) is set and read back with DECRQSS (`DCS $ q m ST`, then `CSI m`); an answer that keeps it (XTerm 407: `DCS 1 $ r 0;48:2::1:2:3 m ST`; also `48:2:1:2:3` and `48;2;1;2;3`) means truecolor, a palette colour or `0 $ r` means no. XTVERSION naming WezTerm, kitty, foot, Ghostty, iTerm2, contour, mintty or Rio counts too (WezTerm refuses DECRQSS for SGR). Inside tmux (`TMUX` set) tmux is asked instead, `tmux display-message -p -t $TMUX_PANE '#{client_termfeatures}'` (tmux 3.2 and newer): RGB in it is what makes tmux pass 24-bit colour on (else tmux turns it into the nearest of 256 itself), so that is the honest answer; asking the terminal around tmux through its passthrough would say what that terminal can do, not what tmux sends it. The question goes out with the other startup questions: the first `term.color_depth()` call and `term.start` use the batch of §19.8 (at most 200 ms, ended by the DA1 answer, so one round trip; measured under a pseudo terminal: 0 to 1 ms when answered, 200 to 201 ms when nothing answers, 153 ms for answers 150 ms late; answers later than 200 ms are not used), tmux answers in 2 to 4 ms; `tui.run` writes the question (DECRQSS and XTVERSION, without DA1) at start and does not wait: the first frame is drawn at once in the environment's depth and drawn again in 24-bit colour when the answer comes, however late. Writing colour never asks by itself; a pipe, a file, `TERM=dumb`, the Linux console, `color_depth(set:)`, or a depth already truecolor asks nothing. tmux 3.6 sets `COLORTERM=truecolor` in every pane, so there the environment already says truecolor (tmux converts for a terminal without RGB). `term.color_depth()` gives `"none"`, `"16"`, `"256"` or `"truecolor"`; `term.color_depth(set: "none" | "16" | "256" | "truecolor" | "plain" | "auto")` overrides (any but `"none"` and `"plain"` turns escapes on even in a pipe; `"auto"` goes back to what was found). Other escape sequences (cursor moves, OSC) are never changed. `auto` themes take the background colour the terminal reports (the OSC 11 answer of §19.8, through term_theme.rs `background_query()`; light when its luminance is at least half) and otherwise read `COLORFGBG`.
- **Gradients and effects.** `term.paint(text, style)` takes the words `bold dim italic underline blink reverse strike`, a colour (fixed names, theme names, `#rrggbb`, `#rgb`), `on COLOUR` for the background, `gradient C1 C2 ...` (two or more stops, any colour names; `on gradient ...` for the background; no stops: the theme's primary to accent) and `rainbow`. Painted text inside painted text keeps the outer style after its own reset. `term.effect(text, kind, seconds: 1.5, style:)` animates one line in place at about 30 frames a second, then prints it (in `style`, or the gradient of the theme's glow colours): `"shimmer"` (a band of light running across), `"pulse"` (brightness beating), `"fade_in"` (from the background colour), `"typewriter"` (letters appearing), `"rainbow"` (colours flowing). It blocks for `seconds` (run it in a `go` task to keep working). The animated line is a live row (as a progress bar is): in the normal view it sits above the footer and spinner, in the full-screen view above the input box, and the finished line goes into the transcript; when the output is not a terminal the line is printed at once. Ctrl-C inside `term.interruptible` ends it early.
- **Themes.** `term.theme(name)` sets a built-in theme: `default` (the colours zyth.term always had), `catppuccin-latte`, `catppuccin-frappe`, `catppuccin-macchiato`, `catppuccin-mocha` (`catppuccin` is mocha), `dracula`, `nord`, `gruvbox-dark`, `gruvbox-light` (`gruvbox` is dark), `solarized-dark`, `solarized-light`, `tokyo-night`; palettes are the published ones (sources cited in term_theme.rs). `term.theme("auto")` picks from the terminal's background (its OSC 11 answer, else `COLORFGBG`; dark when unknown): `default` on dark and `solarized-light` on light, or `family: "catppuccin" | "gruvbox" | "solarized"`, or `light:`/`dark:` theme names. `term.theme(file: "my.toml")` reads a theme (TOML: `key = "value"`, `[colors]`, `[palette]`; or JSON with the same fields): `base` (a built-in to start from), `name`, `dark`, colours by meaning, `glow` (the spinner's colours), and colours of its own in `[palette]`; an unknown field or a value that is not a colour is an error naming it. `term.theme()` gives `{name, dark, colors, palette, glow}`, `term.themes()` the names, `term.color(name)` the `"#rrggbb"` a name stands for now (`?str`). **Names by meaning**, usable wherever a colour is (paint, boxes, rules, bars, banners): `success warning error info muted accent primary secondary border title text background`, and for the full-screen view `surface panel status dialog selection shadow`. A theme's own colour names (`mauve`, `nord8`, `base03`) and its plain names (`red` is `nord11` under Nord) come before the fixed names; under `default` the fixed names are as before. The full-screen view (header, side panel, status line, input box, dialogs and their shadow, the selection, the scroll bar) and the spinner's colours come from the theme.
- **Boxes, rules and columns** return text (print it, or put it into other boxes and columns). `term.box(text_or_lines, border: "rounded" | "square" | "heavy" | "double" | "dashed" | "ascii" | "none", title:, title_align: "center", note:, note_align: "right", padding: 1 | [v, h] | [t, r, b, l] (default [0, 1]), align: "left" | "center" | "right", width: n | "full", max_width:, style: (the border), title_style: "bold")`: as wide as its widest line (and the title) unless `width:` is given, never wider than the terminal; long lines wrap on spaces. `term.rule(title, align:, chars: "─", style: "border", title_style:, width:)` across the terminal (the title cut with `…` when it does not fit). `term.columns(items, gap: 1, widths: [...], align:, width:)` puts texts (each may have several lines) side by side; without `widths:` as many columns as fit, each as wide as its widest item, the rest flowing into more rows (as Rich's `Columns`). Widths count terminal cells: wide characters take two, painted text's escapes none. The layouts are Rich's (Panel with `expand=False`, Rule, Columns): 22 cases compared with Rich 14.3.4 are the same character for character (tests/term/looks/rich_layouts.txt). Dialogs in the full-screen view (`term.pick`) have a shadow under their right and bottom edges, in the theme's shadow colour.
- **Progress bars.** `let b = term.progress(total:, label:, style: "smooth" | "blocks" | "dots" | "line" | "ascii" | custom, width: 30, color:, unit: "" | "B", taskbar: false, transient: false)`; `b.advance(n)` (1 when left out), `b.set(n)`, `b.update(label:, total:, color:)`, `b.done()`. A row shows the label, the bar, percent, count, rate and time left (the rate is an exponential average with a 3-second time constant, sampled at most every 0.1 s); with no total, a block moving to and fro, the count and the time. Custom styles are indicatif's `progress_chars`: first character full, last empty, those between the partly full states from most to least full (`"#>-"`, `"█▉▊▋▌▍▎▏ "`). Several bars show at once at the bottom, in the order they were made; `print` lines go above them (as Rich's Progress and indicatif's MultiProgress), together with `term.start`'s footer and spinner (bars above the working line) and in the full-screen view (above the input box). `done` moves the bar's last row above the others as a normal line (`transient: true`: it goes). Bars are safe to update from `go` tasks and threads; drawing is at most 20 times a second, and a ticker keeps the rate and time moving. `taskbar: true` also sends the task-bar mark OSC 9;4 (Windows Terminal, ConEmu, WezTerm, Ghostty ...: the overall percent of such bars; cleared when they are done). When the output is not a terminal nothing is drawn; `done` writes one plain line (`files 100% 120/120 in 1.2s`).
- **Big text, icons, emoji.** `term.banner(text, font: "standard", width:, align: "left" | "center" | "right", direction: "auto" | "left_to_right" | "right_to_left", style:)` writes FIGlet letters, as text (a `gradient`/`rainbow` style colours by column, so each letter keeps its colour). Bundled fonts (`term.fonts()`): standard, small, big, slant, banner, from FIGlet 2.2.5 (BSD 3-clause licence, kept in crates/zyth-interp/src/figlet/LICENSE); any `.flf` file loads by path (`font: "fonts/shadow.flf"`). Letters are joined as FIGlet does (full width, kerning, the six smushing rules and universal smushing, hardblanks, right-to-left fonts) and lines broken at `width:` (the terminal's width) on word breaks as FIGlet breaks them: the joining code is a port of figlet.c, and 44 cases (five bundled fonts, two loaded from files; several texts, wrapping, `-c`, `-r`, `-R`) are FIGlet 2.2.5's own output byte for byte. `term.icon(name)` gives an icon from a table of 82 names (folder, file, git, branch, check, cross, warning, error, info, star, gear, search, lock, user, clock, cloud, download, terminal, code, bug, rocket, database, python, rust, docker, linux ...; crates/zyth-interp/src/term_tables.rs) in the set `term.icons(set: "nerd" | "unicode" | "ascii" | "auto")` chooses: Nerd Font glyphs only when asked (`set: "nerd"` or `ZYTH_NERD_FONT=1`), since a font without them shows boxes; Unicode symbols by default; ASCII when the locale is not UTF-8. An unknown name is E0630 with near names. `term.emojize(text)` replaces `:short_code:` with the emoji from GitHub's gemoji list (1,913 codes, MIT licence; the codes GitHub and Slack share), leaving unknown codes and times such as `10:30` as they are.
- **Errors.** A border style, theme, theme file field, effect, font, icon, alignment or depth that does not exist is E0630 with what is accepted.
- **Tests.** The terminal's answer: crates/zyth-cli/tests/term_color.rs runs tests/term/color/ programs under a pretend terminal (answer.py: XTerm 407, a 256-colour terminal, WezTerm, DA1 only, silent, late answers; the exact question bytes and colour codes), a stand-in and a real tmux 3.6 (with and without `terminal-features ...:RGB`) and the built-in emulator, which answers DECRQSS as a 24-bit terminal; XTerm 407 (`-ti vt340`) and WezTerm 20260117, alone and with tmux 3.6 inside, were checked in Docker without COLORTERM and TERM_PROGRAM. Unit tests in the files above; golden tests in crates/zyth-cli/tests/term_looks.rs (programs and expected output in tests/term/looks/), in a pipe and under a pseudo terminal (tests/term/looks/pty_looks.py, which also emulates the screen) with TERM, COLORTERM, TERM_PROGRAM, NO_COLOR and FORCE_COLOR set: colour depth in nine settings, 800 colour conversions against Rich 14.3.4, the Rich layouts, the FIGlet banners, themes and theme files, icons and emoji, bars in a pipe, under a terminal (with the task-bar mark), with the footer and spinner, and in the full-screen view, effects.
- **Not done:** the OSC 11 answer for `auto` (asked by the keys work, §19.8; `background_query()` gives none until that is merged and wired in); a terminal whose DECRQSS answer comes later than 200 ms raises `term.color_depth()` only through `tui.run` (the late answer is skipped by the next key read); tmux before 3.2 prints nothing for `client_termfeatures` (the depth stays); GNU screen was not checked; Windows console colour depth is assumed truecolor without asking the console (Windows 10 1703 and later); bars when the terminal is narrower than label and numbers cut the row (the bar shrinks first, to 4 cells).

### 19.10 Markdown, syntax highlighting, pretty printing and pictures in the terminal (`zyth.term`)

**Requirement (2026-11-29, STATUS items 62, 74, 75, 76).** Rich output in normal (not full-screen) terminal programs, as Python's Rich gives it: Markdown drawn as text arrives (a streamed LLM answer), coloured code, pretty-printed values, trees, tables, diffs and pictures, each falling back quietly where the terminal lacks a feature.

**Implemented (2026-11-30).** All are members of `zyth.term` (crates/zyth-interp/src/term_rich.rs, term_md.rs, term_hl.rs, term_show.rs, term_image.rs). Every function but `term.image` returns text to `print`. Colour is on when standard output is a terminal; `NO_COLOR` turns it off, `FORCE_COLOR` on, and `color: true|false` decides for one call. Without colour the text is plain and still readable. The width is `width:` when given, else the terminal's (the print pane's in the full-screen view), else 80. All colours come from one table of roles (`md.h1`, `code.keyword`, `show.str`, `diff.ins_word`, ...), so a theme changes them in one place.

- **Markdown** (`term.markdown(text, width:, color:)`). Parsed by pulldown-cmark (CommonMark with GFM tables, strikethrough and task lists). Headings, emphasis, strong, strike, inline code, code blocks highlighted by language (below) on a background, block quotes with a bar, nested and numbered lists, task lists (☑/☐), tables (as `term.table`), rules, hard breaks, images as `[image: description]`, links as OSC 8 hyperlinks (the address after the text when it differs and colour is off). Paragraphs and list items wrap at the width; styles and links are closed at each line's end and opened again on the next. Raw HTML is shown as text, not applied.
- **Streaming** (`let m = term.markdown_stream(width:, color:, live:)`, then `m.feed(chunk)` as pieces arrive, `m.end()`, `m.text()` for the whole). Each feed parses what came so far. Top-level blocks before the last are final and printed once; the last one (still growing) is drawn below them and drawn again on the next feed: the cursor goes up over the lines that changed and the rest is rewritten inside synchronized output (mode 2026), so a half-written table or list already looks finished. Lines that scrolled above the top of the screen cannot be drawn again and are left as they were. To a pipe, a file or the full-screen view (`live: false`) only final blocks are printed, the last at `end()`.
- **Syntax highlighting** (`term.highlight(code, lang, line_numbers:, start:, highlight: [lines], color:)`, `term.highlight_file(path, lang:)`, `term.languages()`). Zyth is coloured from the compiler's own lexer (keywords, types, string interpolation with format specs, doc comments, attributes); Python, JavaScript, TypeScript, Rust, Go, C, C++, JSON, YAML, TOML, SQL, shell, HTML (with its `<script>` and `<style>`), CSS, Markdown and diffs by small lexers of our own. Names and file extensions (`py`, `rs`, `tsx`, `yml`, `Cargo.lock`, `.bashrc`) both work; `lang` "text" or none leaves the code plain; an unknown name is an error listing the known ones. Line numbers in a gutter and marked lines on a background.
- **Pretty printing** (`term.show(value, width:, max_items: 30, max_string:, depth:, guides: true)`, `term.show_json(text, ...)`). A value fits on one line or is broken up, one item per line, with indent guides (`│   `) and a comma after every item; lists, maps, sets, tuples, structs (`P { x: 1 }`), enums, options and results. Long lists fold (`… +10`), long strings cut (`"a very"… +19`), deep values stop at `depth` (`[[[…]]]`). Tensors print a type line (`tensor<f32, [2, 2]> cpu`) and then their values as PyTorch prints them (its number formats, `...` past 1000 values with three at each edge, its line breaks), without PyTorch's `tensor(` around them. `show_json` keeps JSON's spelling (`null`, `true`) and its key order.
- **Trees** (`term.tree(value, label:)`). Nested maps, lists and structs, or `{label:, children: [...]}` records, drawn with `├── `, `└── ` and `│   ` as the `tree` program draws them; `None` values are leaves, other values `key: value`.
- **Tables** (`term.table(rows, headers:, align:, border:, max_width:)`). Rows are lists, maps or structs (the keys or fields are the headers when none are given); numbers align right unless `align` (one for all or one per column: "left", "right", "center"). Borders "rounded" (default), "square", "heavy", "double", "ascii", "markdown" (a GFM table) and "none". Columns share `max_width` by their content; long cells wrap at spaces; wide characters count two columns.
- **Diffs** (`term.diff(a, b, context: 3, from: "a", to: "b", mode: "inline" | "side", width:)`). Texts or lists of lines; Myers' shortest edit script. "inline" is a unified diff exactly as `diff -u` prints it (hunk numbers, `\ No newline at end of file`); "side" puts the two versions in two columns with line numbers, long lines wrapped. With colour, changed words inside a changed line pair are marked. No difference gives "".
- **Pictures** (`term.image(src, protocol: "auto", width:, height:, cell: [w, h], color:, colors: 256, dither:, threshold:, id:)`, which writes the picture and gives `{protocol, cols, rows}`; `term.image_text(...)` gives what it would write; `term.image_clear(id:)` takes kitty pictures off the screen). `src` is an image file (PNG, JPEG through zyth.media), a media image, a tensor `[H, W]`, `[H, W, 3]` or `[H, W, 4]` (floats 0 to 1 or integers 0 to 255), or a `gfx` surface (read back from the GPU with its `read()`). Protocols: "kitty" (the kitty graphics protocol, RGBA in base64 chunks of 4096, answers turned off), "iterm2" (OSC 1337 with a PNG), "sixel" (a palette of at most `colors` by median cut, optional Floyd-Steinberg dithering, transparency kept), and drawings with characters: "blocks" (half blocks ▀, two colours per cell), "quadrants", "sextants", "braille" (2 x 4 dots) and "ascii". "auto" picks kitty for kitty, Ghostty and WezTerm, iTerm2 for iTerm2 and mintty, Sixel for foot, mlterm, contour or when the terminal's device attributes answer has 4 (asked once, waiting 200 ms at most; `ZYTH_TERM_QUERY=0` skips the question), half blocks otherwise; inside tmux or screen only Sixel or characters; in the full-screen view always characters (it keeps cells); to a pipe `[image WxH]`. The size keeps the picture's proportions inside `width`/`height` and the terminal's room, using the cell size in pixels from the terminal (its pixel size from TIOCGWINSZ when it gives one, else 10 x 20). Pixels are shrunk by averaging (box filter) and grown by linear interpolation; never more pixels are sent than the cells show.
- **Checked:** golden tests in crates/zyth-cli/tests/term_rich.rs run the programs in tests/term/rich and compare exact bytes, plain and with `FORCE_COLOR=1`, plus under a pseudo terminal (tests/term/rich/pty_run.py) the protocol picked for six kinds of terminal and a streamed answer redrawn in place. `term.diff` gives the same text as GNU `diff -U0/-U1/-U3` on 11 pairs; `term.tree` the same as the `tree` program. `term.show` breaks values where Python's Rich (rich.pretty) breaks them: 300 random values at 4 widths (tests/term/rich/rich_compare.py), every drawing the same except where Rich cuts a line wider than the console or counts the space after a comma (counted apart). Tensor values are the same as PyTorch 2.4.1's for 1000 random tensors (tests/term/rich/torch_compare.py). `term.markdown` gives the same text as the CommonMark 0.31.2 spec's HTML in 571 of 588 examples outside the HTML sections (tests/term/rich/commonmark_check.py; the rest are raw HTML shown as text and quirks of the check). Sixel output is decoded with libsixel and PNG output read back with ImageMagick to the same pixels (unit tests).
- **Where it differs from Python's Rich, on purpose:** `term.show` writes a comma after the last item of a broken-up value (as black and rustfmt) and never cuts an item in the middle; Markdown without colour stays Markdown-like text instead of plain words; tables size their columns by content and do not expand to the full width; syntax highlighting uses our own lexers instead of Pygments (fewer languages, no themes per language).

### 19.10.1 3D and moving pictures in the terminal (`gfx.terminal`, `tui.live`)

**Requirement (2026-12-04, docs/STATUS.md item 129).** A program that draws with `zyth.gfx` shows its frames in the terminal it runs in, as smoothly as the terminal allows: through shared memory where the terminal can read it, compressed where it is far away (SSH), and with characters where it shows no pictures; the same program works as it does in a window, and a 3D view can sit in a panel of a full-screen app beside other widgets.

**Implemented (2026-12-04)** in crates/zyth-interp/src/term_live.rs (the frames to bytes, no interpreter), gfx_term.rs (`gfx.terminal`), tui_live.rs (`tui.live`) and crates/zyth-tensor/src/gfx_read.rs (reading frames back into buffers kept between frames):

```zyth
use zyth.gfx
use scene3d.{Scene, Orbit, cube}
let s = gfx.terminal(fps: 30)                  // instead of gfx.window(...)
var scene = Scene.new(s)
scene.add(cube(), color: [1.0, 0.5, 0.2], at: [0.0, 0.5, 0.0])
var orbit = Orbit.new(distance: 5.0)
s.run(clear: [0.05, 0.05, 0.08, 1.0]) { f ->
    for e in f.events { if e["kind"] == "key_down" && e["key"] == "q" { f.stop() } }
    orbit.handle(f.events)                     // drag to turn, wheel to zoom
    scene.draw(f, orbit.view(), aspect: f.aspect)
}
```

- **`gfx.terminal(fps: 30, protocol: "auto", via: "auto", colors: "auto", scale: 1.0, adapt: true, compress: true, partial: auto, pipeline: true, supersample: 2, tolerance: 3, mouse: true, keys: true, ctrl_c: true, samples: 1)`** (`fps` up to 1000) gives a surface the size of the terminal's pixels (cells times the cell size the terminal reports with `CSI 16 t`, else from `TIOCGWINSZ`, else 10 x 20). Everything a surface has works (`pipeline`, `frame`, `run`, `read`, `save`, `size`, text); `run` and `frame` also take over the terminal (the other screen, no cursor, no line wrap, raw keys, the mouse) and give it back at the end, on Ctrl-Z (and again on `fg`) and when the program is killed. `f.events` are a window's events: `mouse_down`, `mouse_up` (with `button`), `mouse_move`, `wheel` (`dy` 1 for up), `key_down`, `key_up` (`key` as a window names it: `"a"`, `"A"`, `"ArrowUp"`, `"Enter"`, `"Escape"`, `"Space"`, `"F5"`; `mods`; `repeat`) and `resize` (the new size in pixels, after the window changed or `adapt` changed the frame size). Positions are in the surface's pixels: from the terminal's pixel mouse reports (mode 1016) where it has them, else the middle of the cell. Key releases come from the kitty keyboard protocol (flags 11: every key as an escape code, with its kind); a terminal without it gets each `key_up` one frame after its `key_down`. Ctrl-C ends `run` (`ctrl_c: false` gives it to the program as a key). `s.stats()` gives `{protocol, via, frames, same, bytes, bytes_total, encode_ms, write_ms, cells, partial, pipeline, scale, width, height, cols, rows, cell, remote, sync, pixel_mouse, key_releases}`; `s.protocol`, `s.via`, `s.cols`, `s.rows` too, and `s.colors` (`"24bit"`, `"256"`, `"16"` or `"none"`: the colours the character ways draw with). With `colors: "auto"` and 16 or 256 colours from the environment (SSH passes no COLORTERM) `gfx.terminal` asks itself (2026-12-22, item 152): the 24-bit DECRQSS test goes out first with the picture questions (which have XTVERSION; DA1 ends the wait), and a terminal that keeps the test colour or names itself as one with 24-bit colour (§19.9's list) gets 24-bit colour; inside tmux tmux is asked (`client_termfeatures`); NO_COLOR and FORCE_COLOR still decide. Off a terminal (a pipe, a test) frames are drawn and nothing is written (`protocol` is "none"). `ZYTH_GFX_WINDOW=terminal` makes every `gfx.window(...)` a terminal surface, so a program written for a window runs in the terminal unchanged: the window keeps the size it asked for (2026-12-22, item 180) and each frame is scaled into the terminal (into the cells in the character modes; a kitty picture covers the area, Sixel and iTerm2 ones keep their shape inside it); terminal resizes move the picture, not the window, and `adapt` makes the pictures sent smaller, not the window (a program drawing into surfaces of its own at the window's size and copying them in pixel by pixel, as scene3d's Post and the site's logo do, showed only their top left corner when the window took the terminal's size); `ZYTH_TERM_LIVE=KIND[,VIA]` picks the way without changing the program.
- **Asking the terminal**, once, at most 500 ms (`ZYTH_TERM_QUERY=0`: no questions): kitty graphics with the pixels in the code (`i=31`), in a POSIX shared memory object (`t=s`, `i=32`, a 3-byte object made for the question) and in a temporary file (`t=t`, `i=33`); the cell size; DECRQM 2026 (synchronized output) and 1016 (mouse in pixels); the kitty keyboard flags; XTVERSION (`CSI > q`, the terminal's name); device attributes last (4: Sixel). A terminal answers OK only for what it could read, so one on another machine (over SSH) says no to memory and files by itself; with `SSH_CONNECTION`, `SSH_CLIENT` or `SSH_TTY` set those two are not asked. Keys typed meanwhile are kept.
- **The ways**, chosen best first (`protocol:` forces one): `"kitty"` when it answered (or, without answers, `TERM`/`KITTY_WINDOW_ID`/`GHOSTTY_RESOURCES_DIR` say kitty or Ghostty), not inside screen (pictures there land in the wrong place); inside tmux when the terminal tmux runs in answered through tmux's passthrough and has kitty's Unicode placeholders (below); `"iterm2"` for iTerm2 and mintty; `"sixel"` when the attributes have 4 or `TERM` says foot, mlterm, contour or sixel (also inside tmux); else `"blocks"`. Character ways: `"blocks"` (▀ with two colours: two pixels per cell), `"quadrants"` (2 x 2), `"sextants"` (2 x 3), `"braille"` (2 x 4 dots, two colours), `"ascii"` (in colour a space in the pixel's colour; without colour a ramp of 10 characters by brightness). Where the locale is not UTF-8 (`LC_ALL`, `LC_CTYPE`, `LANG`), block and braille drawings become `"ascii"`.
- **kitty**: `via: "shm"` writes each frame (RGBA) into a new shared memory object `/zy<pid><n>`, which the terminal reads and removes (`a=T,f=32,t=s`); `"file"` into a temporary file named `tty-graphics-protocol-zyth-...` which it reads and deletes (`t=t`); `"direct"` sends the pixels in the escape code, as a PNG (png's fast deflate with adaptive filters: 3D frames are mostly smooth; `compress: false` for raw RGB), in base64 chunks of 4096. Objects and files the terminal has not taken after six frames are removed, and at the end (after waiting up to 200 ms for the terminal to read what it was sent). Two image ids take turns: the new frame is placed (`C=1`, over the area's cells) before the old one is deleted, all in one synchronized update (`CSI ? 2026 h ... l`), so nothing flickers in terminals with or without synchronized output. Ids are this program's own (0x5B000000 + a block per process), apart from backdrops' (§19.12).
- **kitty inside tmux** (tmux 3.3 or later with `set -g allow-passthrough on`; kitty 0.28 or later, Ghostty): the questions are asked twice over: the plain ones and the device attributes first (tmux answers those itself: its keys, the cell size, its own Sixel), then the kitty questions, a feature question `a=q,i=34,e=T,U=1` and a second device attributes question, wrapped in tmux's passthrough (`ESC P tmux; ... ESC \`, every ESC doubled) so the terminal around tmux answers them; the answers end at the second device attributes. kitty is used when it said OK to `i=31` and its feature answer has `U=1` (or, for one too old for feature questions, `KITTY_WINDOW_ID`/`GHOSTTY_RESOURCES_DIR` is set). Every graphics code then goes wrapped, each chunk on its own (tmux's input buffer is limited); the picture is a virtual placement of the area's size (`a=T,...,U=1,c=COLS,r=ROWS,q=2`), and the area's cells are filled once with kitty's placeholder character U+10EEEE, each with three combining marks from kitty's rowcolumn-diacritics list (its row, its column and the image id's top byte; all three in every cell so a cell tmux redraws alone is still the right piece), in the 256-colour foreground that is the id's low byte (16 to 255: tmux keeps 256 colours as they are, while it would turn 24-bit colours into 256 for a terminal without RGB). Each frame sends only the pixels again under the same id (shared memory, a file or PNGs, as outside tmux); the cells stay. tmux keeps those cells like any text: the picture stays inside its pane next to other panes, goes when another window is shown or the pane is hidden, and comes back with them. At most 297 columns and rows (the marks there are). The end deletes the one image (wrapped). With passthrough off nothing comes back from the wrapped questions: after 500 ms the way is chosen without them (Sixel when tmux has it, else characters).
- **Sixel**: a fixed palette of 6 x 7 x 6 colours (green gets the extra level) with 4 x 4 ordered dithering, so no colour is searched for per frame and the dots do not crawl between frames; each band of six rows is coded in one pass (each colour's run from its first to its last column). The picture keeps its shape inside the area and leaves the last row free (a picture that reaches the bottom row scrolls the screen). **iTerm2**: a PNG per frame (`doNotMoveCursor=1`).
- **Characters**: the frame is drawn at square pixels over the area's shape, `supersample` times the drawing's pieces across, averaged down to them; each cell gets the glyph whose lit pieces are brighter than the cell's mean, with the mean colour of the lit pieces in front and of the others behind. With 256 or 16 colours (`colors:`, else `COLORTERM`, terminfo, `NO_COLOR`, `FORCE_COLOR`) the pixels are dithered by about one palette step first. Only cells that changed since the last frame are written (a colour within `tolerance` of the one shown, per channel, counts as unchanged in 24-bit colour), with cursor moves between runs and colours set only when they change.
- **Only what changed (item 147)**: in kitty (its XTVERSION answer starts `kitty(`; `partial: true/false` or `ZYTH_TERM_PARTIAL=1/0` decide instead), a frame of which at most 60% differs from the last (the smallest rectangle holding every changed pixel) is sent as that rectangle only, written into the picture shown: `a=f,r=1,i=ID,x=X,y=Y,X=1` (frame editing on the root frame, replacing the pixels), by shared memory, a file or a PNG as the whole frames are; the placement stays and nothing is deleted. Ghostty, WezTerm and Konsole are not known to edit frames and get whole frames. `stats().partial` counts these frames. Not inside tmux (one id there; tmux answers XTVERSION itself). Changes far apart are sent as separate rectangles (2026-12-22): bands of changed rows, in each band runs of changed columns, parts closer than 16 pixels joined, at most 4 a frame (more, or parts that save less than a quarter of the one rectangle's pixels: the one rectangle), each its own `a=f` edit; a square moving 8 pixels goes as the 8 columns it left and the 8 it moved into, two objects at opposite sides as their own parts instead of everything between them. `tui.live` widgets in kitty (not inside tmux) send their frames the same way.
- **Reading back while writing (item 147)**: with `pipeline` (default; `ZYTH_TERM_PIPELINE=0` turns it off) a frame's copy from the GPU is queued behind its drawing into one of two staging buffers and not waited for; at the next frame the one before is taken (its copy is done by then: only that submission is waited for) and handed to a thread that turns it into bytes and writes it, while the program draws and reads back the next. The thread takes one frame at a time, in order, so the terminal shows each frame one frame later than without it; `frame { }` (one frame by itself), `stats()`, a resize and the end wait until everything drawn is written.
- **Speed**: a frame identical to the last is not sent (`same`); the pixels read back change places with the last frame (no copy); the staging buffer on the GPU is kept per surface. With `adapt` (pixel ways only) a frame that took longer than the frame rate allows three times in a row (turning it into bytes plus writing it, which waits while the terminal is behind) makes the frames 20% smaller (down to 20%); twenty frames in under half the time make them 15% bigger again (up to `scale`). Late frames do not pile up.
- **`tui.live(src, id:, fallback: "blocks", max_kbps:, max_fps:)`** (§19.12's widgets) shows a `gfx` surface (read straight from the GPU), a tensor or an image as it is each time the view is drawn. With kitty graphics (the same question as backdrops; `tui.run(graphics:)`, `ZYTH_GRAPHICS`) the frame is placed over the widget's cells, from shared memory once the terminal answered that it can read it (asked when the first live frame goes out; frames before the answer go as PNGs), else as PNGs; elsewhere it is drawn into the cells with `fallback`, and the view's renderer writes only what changed. Inside tmux the view asks the terminal around tmux (the same two kitty questions, `i=35` and `i=36`, wrapped) and, when it has placeholders, the widget's cells become placeholder cells in the view's own cells (so the renderer writes them once and tmux keeps them) and each frame goes through the passthrough under the widget's image id; backdrops stay with cells there. When the widget's size in pixels or its way changes the program gets `{kind: "live", id, width, height, way}` (draw at that size: `s.resize(width, height)`, new for surfaces made with `gfx.surface`; `way` is `"kitty"`, `"sixel"`, `"iterm2"` or the character drawing's name, and no message comes while the terminal is still being asked); mouse messages over it have `u` and `v` (0 to 1 across and down, the middle of the cell). packages/scene3d/examples/terminal_panel.zyth is a 3D view beside a list.
- **Sixel and iTerm2 in the full-screen view (items 150, 151; 2026-12-06).** The view decides with the same code as `gfx.terminal` (`term_live::choose`; backdrops too): the answers to its picture question (kitty graphics `a=q`, `CSI 16 t`, XTVERSION `CSI > 0 q`, the device attributes last; or what `term.caps()` already heard), kitty first, then iTerm2 (`TERM_PROGRAM=iTerm.app`/`mintty`, `LC_TERMINAL=iTerm2`), then Sixel (attributes with 4), else characters; the cell's size is the window's in pixels (TIOCGWINSZ), else the answer to `CSI 16 t`, else 10 x 20. With Sixel or iTerm2 the widget's visible cells are kept empty for the view's renderer (it never writes text there while the picture shows) and, after the text of each frame, the frame (fitted to the cells' pixels) is drawn into them as rectangles of whole cells, cursor saved and restored around them; Sixel with the fixed palette and 4 x 4 ordered dithering of `gfx.terminal`, dithered at the picture's own positions so the parts join without seams, each part setting only the colours it uses, before its first pixel. The picture is drawn again only when the frame differs from the last one taken or the widget's visible cells changed: it moved or changed size, a dialog came over part of it or went (the rectangles left free, then the whole picture again), it was scrolled partly out, the screen was drawn whole (a resize, back from Ctrl-Z); the cells it no longer covers are written by the renderer as usual, which takes the picture away there (Sixel and iTerm2 terminals keep a picture in the cells it covers). The screen's last row never gets a picture (one reaching it scrolls the screen in most terminals): a widget there gets one row less and the program is told the smaller size. Leaving the screen clears it, also in the bytes the signal handlers write. With kitty graphics a live picture over part of which something is drawn (a dialog) is placed under the cells (z -1073741825) until it is uncovered, and the old placement is deleted when the picture moves.
- **Inside tmux (item 151).** The view asks tmux's own cell size and device attributes, then, wrapped in tmux's passthrough, the terminal around tmux: kitty graphics (`i=35`), its placeholders (`i=36`) and its device attributes, which end the answers (with `allow-passthrough` off they never come and the choice is made after 500 ms from tmux's answers). kitty placeholders when the terminal around tmux has them; else Sixel when tmux's attributes have 4 (tmux 3.4 or later built with Sixel, which then draws the picture to the terminal around it itself, when that terminal has Sixel); else characters. Sixel passthrough (wrapping the Sixel for the outer terminal) is not used: tmux would not know the picture is there, so other panes, windows and tmux's own redraws would leave it in the wrong place or wipe it. Inside tmux each Sixel part carries the whole palette: tmux numbers each picture's colours anew when it draws it again, and in a terminal whose colour registers are shared between pictures (xterm) older pictures then showed wrong colours (seen in xterm 407 through tmux 3.6); with the same full palette in every picture the numbers stay the same. Backdrops stay with cells inside tmux and screen.
- **A byte budget for slow links (item 150).** `max_kbps:` (kilobits a second the link takes) and `max_fps:` (pictures a second at most). On a budget a picture is first made smaller: kitty and iTerm2 get fewer pixels (the terminal stretches them over the cells), Sixel gets blocks of pixels without dithering (a smooth 400 x 240 picture: 72 KB dithered, 15 KB at 3/4 size undithered, 12 KB at 1/4), each step while a picture costs more than 0.1 s of the link (down to 1/4 across and down; up again by 15% while under 40% of it); then less often: a changed frame waits until the link has taken the last picture (bytes / rate) and `1 / max_fps`, the newest frame going when it may (the view is drawn again then). And a Sixel or iTerm2 picture goes out one row of cells at a time, each piece at most 0.1 s of the link, written between the view's frames, so keys are read and answered between the pieces. Without `max_kbps` pictures go whole and as often as they change. Measured (tests/term/tui/slow_link.py: tests/term/tui/live_budget.zyth, a smooth 400 x 240 picture changing 5 times a second, under a pseudo terminal read at a fixed rate, a key every 0.7 s timed until its answer arrives; 15 s each): at 200 kbit/s (25,000 bytes a second) without a budget Sixel pictures are 73 KB, 0.33 a second, and keys wait 1.4 s (median) to 3.0 s; with `max_kbps: 100` 15 KB pictures, 0.8 a second, keys 0 ms median, 31 ms at most; `max_kbps: 150` 1.1 a second, 41 ms at most; `max_kbps: 200`, the link's full speed, 1.5 a second but keys 266 to 347 ms (the pseudo terminal's buffer fills: give a budget below the link's speed). At 1 Mbit/s without a budget 1.7 pictures a second and keys up to 634 ms; with `max_kbps: 800` all 5 a second (16 KB each) and keys at most 55 ms. iTerm2 at 200 kbit/s: 113 KB pictures, keys up to 4.4 s without; with `max_kbps: 100` 13 KB, 0.9 a second, keys at most 11 ms. Not measured over a real SSH link: there the TCP buffers between the program and the terminal also hold bytes, so the budget should be below the link's real speed.
- **`fallback: "auto"` and `term.caps()` (item 153).** `fallback: "auto"` draws with sextants (2 x 3 pieces a cell, Unicode 13's Symbols for Legacy Computing) where the terminal is known to draw them itself without a font that has them: kitty (`KITTY_WINDOW_ID`, `TERM` with kitty, XTVERSION `kitty(`), WezTerm (`TERM_PROGRAM=WezTerm`), foot (`TERM=foot*`), Ghostty, Windows Terminal (`WT_SESSION`: its own glyphs for block characters); else with half blocks, which every font with box drawing has. A program cannot ask the terminal which glyphs its font has, so this goes by names; XTVERSION comes back over SSH, where the variables do not (Windows Terminal over SSH is not recognised: half blocks); `ZYTH_SEXTANTS=1|0` decides instead. `term.caps()` has `picture` (`"kitty"`, `"sixel"`, `"iterm2"` or `"none"`: the way the view's live pictures take with its answers, `ZYTH_GRAPHICS` forcing one) and `picture_fallback` (`"sextants"` or `"blocks"`). Inside tmux `term.caps()` hears only tmux (its questions do not go through the passthrough), so kitty graphics around tmux show there as `"sixel"` (tmux with Sixel) or `"none"`.
- **Checked (items 150, 151, 153)** in crates/zyth-cli/tests/tui_live_cells.rs: tests/term/tui/live_cells.zyth (a 10 x 4 cell picture beside a text, drawn again 10 times a second with the same frame) under tests/term/tui/kitty_driver.py's pretend terminal: the exact Sixel bytes at each step (`live_cells_sixel.out`: once at the start and nothing more while the frame is the same, a new colour, a move, a dialog over part of it as a 10 x 3 and an 8 x 1 rectangle, whole again when it goes, after two resizes, one row less at 4 rows), iTerm2 (`live_cells_iterm2.out`), tmux with Sixel and passthrough off, kitty (the move deletes the old placement, the dialog puts it under the cells) and a plain terminal (half blocks) (`live_cells_ways.out`); the built-in emulator with `sixel: true` and as iTerm2 (`live_cells_emu.out`: which cells show the picture after each step, the text unchanged), and tmux 3.6 inside the emulator (`live_cells_tmux.out`: tmux answers 4, draws the program's Sixel into the emulator's cells, also around a dialog); a 200 kbit/s link (keys within 300 ms with `max_kbps: 100`, against seconds without); `fallback: "auto"` as Windows Terminal, WezTerm, kitty and others (`live_auto.out`); `term.caps()` under drive.py's pretend terminals (`caps_picture.out`). Unit tests: the budget's sizes and waits, the options. Real terminals, headless in Docker (tests/term/live/check-live-sixel.sh, zyth-termrig-live): xterm 407 `-ti vt340` chose Sixel by itself and showed tests/term/live/sixel_panel.zyth's moving picture beside a list, with a dialog over part of it (the dialog whole, the picture around it), after the picture moved (nothing left at the old place), and inside tmux 3.6 beside a second pane and with the dialog; the script measures speckles in the picture (pixels far from the picture blurred by 4 px: 0% in all five; 12% inside tmux before the whole palette was sent there).
- **Not done (items 150, 151, 153):** Windows Terminal, foot, mlterm, iTerm2 and mintty themselves were not run (the bytes are those xterm and the emulator show correctly); kitty passthrough inside tmux was not tried again here (unchanged code; term_live.rs's tmux test covers it); inside the emulator tmux takes a cell to be 16 x 32 (the emulator's pseudo terminal reports no size in pixels), so pictures there are 160 x 128 for 10 x 4 cells and tmux scales them, and after a resize tmux sometimes shows its "SIXEL IMAGE" text instead (resizes are not checked inside tmux); the budget is set by the program (nothing measures the link by itself); live widgets of the view still read and write frames on its own thread (no pipeline, no kitty partial frames there).
- **Checked** (crates/zyth-cli/tests/term_live.rs, `--features webgpu` on Linux; skipped without kitty or a GPU): tests/term/live/kitty_drive.py runs the program in a pseudo terminal whose other end is kitty 0.51.1's own Screen (headless: the C code kitty draws with), which reads the graphics protocol, the text and the colours and answers the questions as kitty does. For shared memory, files, PNGs in the stream and a program over SSH, kitty held pictures of exactly the colours drawn, at 400 x 240 for 40 x 12 cells, none left at the end and no shared memory left behind; every character way gives the expected glyph and 24-bit colours in every cell; a pipe gets no bytes; a drag and a key come as `mouse_down`/`mouse_move`/`mouse_up`/`key_down` at the pixel positions sent; `tui.live` in a panel gets 380 x 240 pictures through shared memory, and with pictures off half blocks at 76 x 48. Unit tests: the answers, the choice of way, shared memory, base64, resizing, the Sixel coder (palette, bands, runs; colours of a picture shown by xterm agree with kitty's to within 4 of 255), cells and changed-cells output, the two ids, removal of untaken objects, the frame size following slow writes. Real terminals, headless in Docker (tests/term/live/Dockerfile, shot.sh: Xvfb with software OpenGL and Vulkan): packages/scene3d/examples/terminal.zyth in kitty (shared memory) and xterm 407 (`-ti vt340`: Sixel, chosen from its attributes; half blocks in 24-bit, 16-colour and C-locale ASCII), and the panel example in kitty.
- **Speed** (RTX 3090 through WSL, GL on D3D12; packages/scene3d/examples/terminal.zyth `--fps 240`, 160 x 45 cells of 10 x 20, kitty's headless Screen reading; with a kitty window the terminal's own drawing comes on top): shared memory 220 frames a second at 1600 x 900 (1.6 ms a frame to turn into bytes: the copy into shared memory), a temporary file 215, PNGs in the stream 213 at 1280 x 720 (`adapt` brought it down from 1600 x 900; 62 KB a frame), Sixel 218 at 754 x 415 (188 KB a frame), iTerm2 225 at 1472 x 810, half blocks, quadrants, sextants and braille 240 (the frame rate asked; 0.1 to 0.5 ms and 350 to 800 bytes a frame for the changed cells of a turning cube).
- **Checked inside tmux** (tmux 3.6): crates/zyth-cli/tests/term_live.rs runs tmux with passthrough on inside kitty's headless Screen, with solid.zyth inside tmux, once with `KITTY_WINDOW_ID` and once without (kitty found only by its answers through tmux): the kitty way by shared memory, every frame under one image id at 400 x 240, the right colours, all 40 x 12 cells placeholders with the id's colour and marks, nothing left at the end. Real kitty 0.51.1 in Docker (tests/term/live, screenshots): scene3d's terminal.zyth in a tmux pane beside a text pane shows only in its pane; with another tmux window shown the picture is gone, and it is back on returning; terminal_panel.zyth's `tui.live` inside tmux is drawn sharp inside its frame next to the list. Not tried in Ghostty inside tmux, nor in tmux older than 3.6.
- **Speed with both (item 147)** (RTX 5080 Laptop through WSL, GL on D3D12; packages/scene3d/bench/term_live.zyth: the turning cube in front of a still scene, 300 frames, fps 1000, `adapt: false`, kitty 0.51.1's headless Screen reading, median of 3 runs), frames a second: shared memory at 1600 x 900 154 with whole frames written on the drawing thread (`ZYTH_TERM_PARTIAL=0 ZYTH_TERM_PIPELINE=0`, as before), 358 with the pipeline, 198 with changed parts only, 363 with both; at 1280 x 720 183, 405, 231, 398. PNGs in the stream (as over SSH) at 1600 x 900: 108, 125, 171, 325, with 77,391 bytes a frame for whole frames and 4,352 for changed parts; at 1280 x 720: 123, 197, 183, 401, with 61,536 and 3,434 bytes. Drawing alone (protocol `none`, nothing read back) runs at about 900 a second, so reading back and writing are still most of a frame's time.
- **Checked (item 147)**: tests/term/live/moving.zyth moves a square 8 pixels a frame; kitty_drive.py writes every picture kitty held (`KITTY_DRIVE_DUMP`), and term_live.rs `live_kitty_frames_send_only_what_changed` checks each pixel by pixel against the frame it should be, every frame seen in order, by shared memory, a file and the stream, with whole frames, and with the pipeline off. Unit tests: the rectangle, the `a=f` bytes, the read-back ring (frames in order).
- **Not done:** frame editing in Ghostty and WezTerm (whole frames there); several changed rectangles per frame (one around all changes); `tui.live` widgets still send whole frames on the view's thread (Sixel and iTerm2 there since items 150 and 151, above); Windows Terminal is expected to take the Sixel way (it has Sixel since 1.22) but was not tried; the iTerm2 way was not checked in iTerm2 or any other terminal that reads it (only the bytes it writes are known); macOS was not tried.

### 19.11 Pseudo-terminals, a terminal emulator, headless terminal tests and serving terminal programs

**Requirement (2026-11-29, docs/STATUS.md items 67-69).** A terminal inside a program (a pane that runs a shell, an editor or another program, as tmux and editor terminals do); terminal programs tested the way they are used, with keys, the mouse and size changes, against saved screens; and terminal programs served to people far away, in a web page and over SSH, one copy per visitor.

**Implemented (2026-11-30).** In Rust inside the runtime; not in the browser build (no processes there), where only `term.emulator` exists.

- **`process.pty(program, args, rows: 24, cols: 80, cwd:, env:)`** gives `Result` of a program started on a pseudo-terminal of its own (`Err` when it cannot start). Unix: `openpty`, the program in a session of its own with the terminal as its controlling terminal, so job control, Ctrl-C and SIGWINCH work as in a real terminal; `TERM` is `xterm-256color` unless `env` sets it. Windows: a pseudo console (ConPTY, Windows 10 1809 or newer). Methods: `read(timeout: 1.0)` (text, or bytes with `bytes: true`; a UTF-8 character split between two reads is kept for the next one; never waits longer than asked), `write(text_or_bytes)`, `resize(rows, cols)`, `wait(timeout:)` (the exit code), `kill()`; properties `pid`, `alive`, `done` (ended and everything read), `rows`, `cols`. A `.zyth` path runs as `zyth run` with its full path. The program needs the `process` permission and effect.
- **`term.emulator(rows, cols, scrollback: 10000)`**: the VT/xterm screen emulator by itself. `feed(text_or_bytes)` puts what a program wrote through it; `replies()` gives the answers to the program's questions (cursor position, device attributes, modes, size, colours, version), to be written back to it. The screen: `text()` (rows without trailing spaces, empty rows at the end left out), `lines()`, `cell(row, col)` gives `{ch, width, fg, bg, bold, dim, italic, underline, underline_style, underline_color, blink, reverse, hidden, strike, overline, link}` (colours as `default`, a name of the 16, the number of one of 256 as text, or `#rrggbb`), `cells()`, `cursor` (`{row, col, visible, shape}`), `ansi()` (the screen as escape sequences), `modes()`, `scrollback()`; properties `rows`, `cols`, `title`, `alt_screen`, `bells`, `notifications`, `clipboard` (OSC 52), `cwd` (OSC 7). What keys and the mouse send by the program's modes: `key("ctrl+up")`, `paste(text)` (bracketed when the program asked), `mouse(kind, row, col, button:, shift:, alt:, ctrl:)` (X10 or SGR reports; empty when the program does not listen). `resize(rows, cols)` cuts and pads rows as xterm does (no reflow). **Pictures (item 146):** Sixel (`DCS ... q`: raster attributes, RGB and HLS colours, repeats, `P2=1` transparency; pixels taken as square) and iTerm2 inline images (`OSC 1337 ; File=...:base64`, PNG; `width`/`height` in cells or `px`; `doNotMoveCursor=1`) land at the cursor in the cells they cover, at the emulator's cell size (`cell: [w, h]`, 8 x 16 by default, also what `CSI 16 t` answers). As in xterm, foot, WezTerm and iTerm2, a picture belongs to the cells: text written into a cell, an erase or a cleared screen takes it away from that cell only, and it scrolls with the text; a Sixel picture's all-transparent cells keep what they had, an iTerm2 picture replaces its cells. After a Sixel picture the cursor goes to the row below it at its left column (scrolling at the bottom; with DECSDM, mode 80, the picture goes to the top left and the cursor stays). `picture(row, col)` gives none or `{id, kind: "sixel"|"iterm2", color}` (the mean colour of the cell's part, `#rrggbb`). `sixel: true` makes the device attributes say 4 (pictures are shown either way). `term.headless` takes `sixel:` and `cell:` too and has `picture(row, col)`; with `cell:` its pseudo terminal also reports its size in pixels (`TIOCGWINSZ`'s pixel fields, cells times `cell:`, kept through resizes, Unix), as real terminals do, so a program or tmux inside knows a cell's pixels without asking.
  The emulator: the DEC parser state machine, UTF-8 with wide characters, combining marks and emoji sequences (ZWJ, flags, skin tones) in one cell, SGR (16, 256, 24-bit colours, every attribute, underline styles and colour), cursor movement, scrolling regions, insert and delete of lines and characters, erasing with the current background, tabs and tab stops, the alternate screen (47, 1047, 1049), cursor save and restore, origin mode, autowrap with the pending wrap of DEC STD-070, the line-drawing set, insert mode, bracketed paste, focus and mouse modes, application cursor and keypad modes, the kitty keyboard flags and modifyOtherKeys for key encoding, synchronized output, OSC titles, colours, links and notifications. Not done: left and right margins (DECSLRM), double-width and double-height lines, 132-column switching (ignored, as xterm does by default), Sixel.
- **`term.headless(program, args:, rows: 24, cols: 80, cwd:, env:)`**: a program on a pseudo-terminal whose output goes into an emulator, with the questions it asks answered. The same terminal on every machine: `LANG=C.UTF-8`, `COLORTERM=truecolor`, `TERM=xterm-256color`, and the variables that change programs' looks (`NO_COLOR`, `FORCE_COLOR`, `TMUX`, `TERM_PROGRAM`, ...) taken out. A relative `.zyth` path not found in the current folder is looked for next to the running program. Input: `type(text)` (a newline is Enter, a carriage return), `write(text_or_bytes)` (as is), `press("ctrl+c")` or several keys `press("down", "right right")`, `paste(text)`, `click(row, col, button:)` (press and release; `false` when the program does not listen to the mouse), `mouse(kind, row, col)`, `scroll(row, col, direction: "up")`, `focus(true)`, `resize(rows, cols)`. Waiting, never longer than `timeout:` (10 s): `wait_for(text)`, `wait_gone(text)`, `wait_idle(ms, timeout:)` (no output for `ms`), `wait()` (the exit code); `kill()`. Reading: every screen method of `term.emulator`, plus `alive`, `pid`, `exit_code`. A wait that fails says what the screen showed, row by row.
- **Snapshots.** `t.snapshot("name")` compares the screen with `__snapshots__/<test>/<name>.snap` next to the test file: the size, the cursor (place and whether shown), the title, the text row by row, and the styled runs (`row from-to fg=... bg=... bold`). A difference fails the test with a line diff; a missing snapshot is written (and reported) unless `CI` is set, where it fails. `zyth test --update-snapshots` writes them all again. Snapshots are plain text, meant to be committed and read in review.
- **`term.serve(program, args:, port:, host: "127.0.0.1", ssh:, host_key:, authorized_keys:, password:, token:, max_visitors: 16, title:, env:, cwd:, background: false)`**, and `zyth serve-term FILE [args] --port N --ssh N ...`. Each visitor gets a copy of the program of its own on a pseudo-terminal of the visitor's size, ended when the visitor leaves. Without `background: true` the call serves until Ctrl-C; with it, it gives a server with `stop()`, `port`, `ssh_port`, `visitors`, `served`. Port 0 picks a free port.
  - In a web page (port 7681 by default): the server keeps each copy's screen in the emulator and sends the cells that changed as JSON over a WebSocket; the page (our own renderer, about 250 lines, nothing loaded from elsewhere) draws the grid with colours, attributes and the cursor, and sends keys, pasted text, the mouse, focus and its size back. A WebSocket from a page of another origin is refused; `token:` makes every request need `?token=` (a server on an address other machines reach, without a token, prints a warning); `max_visitors` limits copies at once.
  - Over SSH (`ssh: 2222`; the russh library, Apache-2.0, no cryptography of our own): each session's copy gets the client's terminal size, type and `LANG`/`LC_*`/`COLORTERM`/`TZ`; window changes become size changes; the program's exit status goes back. Sign-in by public keys in an `authorized_keys` file and/or one password; with neither the SSH server does not start. The ed25519 host key is read from `host_key:` or made there (mode 0600) and its fingerprint printed.
- **Checked.** The emulator against tmux 3.0a, cell by cell (characters, colours, attributes, cursor; `tests/term/pty/vt_vs_tmux.py`): 25 escape-sequence cases, 8 `zyth.curses` programs, vim, less and bash run in both, top and htop recorded and replayed; 32 the same and 9 known differences, each one a place where tmux 3.0a is not xterm (no CHT, HPR, VPR; bright backgrounds dropped by `capture-pane`; reflow on resize; emoji sequences split; BS and EL with a pending wrap) or where vim asks for the background colour, which tmux 3.0a does not answer. The three pseudo-terminal tests of `tests/curses` written again as Zyth tests on `term.headless` give the same output as `pty_run.py`. `term.serve` driven by Chromium (Playwright: two visitors with copies of their own, keys, colours, a click, a resize, the program's end, nothing left running after they leave) and by the OpenSSH client under a pseudo-terminal (size, type, LANG, keys, a resize, exit status, a full-screen program, an unlisted key refused, the host key file private). On Windows 11 (`tests/term/pty/windows.zyth`, run by hand with a cross-built zyth.exe): `process.pty` and `term.headless` with cmd.exe (output, typing, a size change seen by `mode con`, the exit code) and with a `zyth.curses` program (keys, a click, a resize, colours) through ConPTY. On macOS 26.7 (Apple M4): `tests/term/pty/pty.zyth` and `emulator.zyth` print their `.out` files, `curses_test.zyth` passes with the snapshots saved on Linux, and the SSH serving checks pass with the OpenSSH client.

### 19.12 Widgets, layout and an app framework for terminal programs (`zyth.tui`)

**Requirement (2026-11-29, queue items 60 and 61).** Widgets and layout as Ratatui and Textual have them (rows, columns and grids with fixed, share and minimum sizes; tables, trees, lists, tabs, text areas, buttons, check boxes, dialogs, progress bars, gauges, sparklines, bar and line charts, scroll bars; keyboard focus, the mouse, themes), and an app framework in the way of Bubble Tea and Elm (state, messages, a view function; timers, `go` tasks and channels send messages; only changed cells are redrawn), so that small programs stay a few lines.

**Implemented (2026-11-30).** `use zyth.tui`, in Rust inside the runtime (crates/zyth-interp/src/tui*.rs; no C library, no new crate). A counter is four lines:

```zyth
use zyth.tui
tui.run(init: 0,
    update: fn(n, m) { return match m.key { "+" => n + 1, "-" => n - 1, "q" => tui.quit(), _ => n } },
    view: fn(n) { return tui.panel(tui.text("Count: {n}", align: "center"), title: "Counter") })
```

- **Widgets are values.** Each widget function gives a map with a `kind` (so views are plain functions, and widgets can be built, stored and compared like any value); a string or number where a widget goes is a text; `None` in a list of children is left out (`if s.open { tui.dialog(...) } else { None }`). An unknown option is an error that names the nearest real one. Every widget takes `id:` (needed for messages and for what the widget keeps), `size:`, `min:`, `max:`, `width:`/`height:` (with `min_width:` ... `max_height:`), `margin:`, `padding:` (one number, `[y, x]` or `[top, right, bottom, left]`), `border:` (`plain`, `rounded`, `double`, `heavy`, `dashed`, `ascii`, `block`, `blank`, `none`), `title:`, `title_align:`, `footer:`, `style:`, `focusable:`, `disabled:`, and in grids `col_span:`/`row_span:`.
- **Layout.** `tui.row(children, gap:, align:, valign:)` and `tui.column(...)` (children also one by one: `tui.row(a, b, c)`), `tui.grid(children, columns:, rows:, gap:)` (a count of tracks or a list of sizes; a track may be `{size: "1fr", min: 10, max: 30}`), `tui.split(first, second, at:, vertical:)` (the divider dragged with the mouse), `tui.panel(child)` (also `tui.block`), `tui.scroll(child)`, `tui.spacer(cells)`, `tui.rule(title)`. A size is a number of cells, a share (`"2fr"`, `tui.fr(2)`), a percent (`"30%"`, `tui.percent(30)`, or `0.3`) or `"auto"` (the widget's own size), each with a minimum and a maximum; when the room is too small, the last children lose first. Wide characters (CJK, emoji) take two cells and combining marks join their character.
- **Lists and tables.** `tui.list(items, selected:, multi:, marked:, marker:, scrollbar:)` (rows scroll to the chosen one; in a multi-select list Space marks a row and Shift+arrows or a drag mark a run), `tui.table(rows, columns:, sort:, sortable:, resizable:, zebra:, column_gap:)` (a column is a title or `{title:, width:, align:}`; widths are cells, shares or auto from the cells; `<` and `>` or a header click sort, a drag on a header's edge makes a column wider), `tui.tree(nodes, expanded:, guides:)` (nodes are `{label:, children:, expanded:, lazy:}`; Right/Left or a click on the marker open and close; a `lazy` node asks for its children with an `expand` message), `tui.tabs(titles, pages:, selected:)`, `tui.radio(options, horizontal:)`, `tui.select(options, placeholder:)` (a list that drops down; a letter jumps to the next choice starting with it).
- **Editing.** `tui.input(value:, placeholder:, password:, prompt:, history:, max_length:)` and `tui.textarea(value:, line_numbers:, tab_inserts:)`: the cursor, selections (Shift+arrows), words (Ctrl/Alt+arrows, Ctrl-W, Alt-Backspace), Emacs keys (Ctrl-A, E, K, U, D), undo and redo (Ctrl-Z; Ctrl-Shift-Z or Ctrl-Y), history (Up/Down in an input), bracketed paste, a click places the cursor. A given `value:` is shown as given (the program keeps the text from `change` messages), as React's controlled inputs are.
- **Others.** `tui.text(text, wrap:, align:, valign:, scroll:, follow:, scrollbar:)` (text or a list of `tui.span(text, style)` and strings; `follow:` stays at the end as lines come), `tui.button(label, variant:)`, `tui.checkbox(label, checked)`, `tui.dialog(child, width:, height:)` (drawn over the screen in the middle, what is behind it dimmed; it does not take room in its row or column), `tui.progress(value, max:, label:)` (smooth eighth blocks), `tui.gauge(value, label:)`, `tui.sparkline(data, min:, max:)`, `tui.bar_chart(data, bar_width:, horizontal:, values:)` (data as pairs or a map), `tui.line_chart(series, x_range:, y_range:, x_labels:, y_labels:, legend:)` (braille dots, two by four in a cell, with axes and a legend), `tui.canvas(shapes, x:, y:, marker:)` with `tui.draw_line`, `draw_rect`, `draw_circle`, `draw_points`, `draw_text` (braille dots or `marker: "half"` half blocks), `tui.scrollbar(position, total, visible, horizontal:)`, `tui.spinner(label, look:)`, `tui.status_bar(left:, center:, right:)`, `tui.key_hints([("q", "quit"), ...])`.
- **Styles and themes.** Style text is the same as `term.paint`'s (`"bold #ff79c6 on #1a1b26"`, colour names) plus theme names: `accent`, `muted`, `success`, `warning`, `error`, `info`, `border.focus`, `selected`, `header` and about forty more (`tui.theme(name)` gives a theme's names and styles). The themes are `dark`, `light` and `terminal` (the terminal's own ANSI colours and its default text and background), listed by `tui.themes()`; `theme: {base: "light", accent: "#123456"}` changes some names. Colours come down to what the terminal has (24-bit, 256, 16 or none, from COLORTERM, terminfo and `NO_COLOR`; `colors:` forces one).
- **The app.** `tui.run(init:, update:, view:)` gives the last state when the app quits. `init` is a state or a function giving one; `update(state, msg)` gives the next state, a command, or `(state, command)` (a list of commands for several); `view(state)` gives widgets. Commands: `tui.quit()`, `tui.after(seconds, msg)`, `tui.every(seconds, msg, name:)`, `tui.cancel(name)`, `tui.task(f, id:)` (runs `f` on a task and sends its result, or an `error` message), `tui.focus(id)`, `tui.set(id, value)` (what a widget holds), `tui.print(text)`, `tui.exec(program, args, msg)` (the terminal given to another program, such as an editor, then taken back; programs are checked as `process.run`'s are), `tui.title(text)`, `tui.none()`. From other tasks: `tui.send(msg)` from any `go` task, `messages: channel` (everything sent on it), `tick: seconds` (a `tick` message).
- **Messages** are maps with `kind` and `id` (the widget's): `key` (`key`, `text`; keys that the focused widget did not use), `mouse` (`action`, `button`, `x`, `y`, `clicks`, modifiers; motion only with `mouse: "all"`), `click`, `change` (`value`), `submit`, `select` (`index`, `value`), `sort` (`column`, `descending`), `expand`/`collapse`, `split`, `focus` (`previous`), `close` (Esc on a dialog), `paste`, `resize` (`width`, `height`), `tick`, `task`, `error`, `exec`, `resume` (after Ctrl-Z), `terminal_focus`.
- **What widgets keep** (an input's cursor, a list's scroll, open tree nodes, a table's sort and column widths) is kept by the runtime by widget id, so `view` stays a function of the state; two widgets with the same id are an error. Tab and Shift+Tab move the focus through focusable widgets in screen order; a click focuses; an open dialog keeps the focus inside it and clicks outside it do nothing; when it closes the focus goes back. The wheel scrolls what is under the pointer.
- **The terminal.** The alternate screen, or `inline: true` (or a number of lines) for a region below the cursor that stays in the scrollback (`print()` lines go above it; the last frame stays, `keep: false` erases it). Each frame is compared with the one before and only changed cells are written, in one write (measured: the counter's first frame at 80x24 is 4,179 bytes, each `+` after that 22 bytes; the to-do list 5,000 bytes, then 17 bytes a typed letter). Raw keys and SGR mouse reports (`mouse: false` turns it off), resizes (the layout is computed again), Ctrl-Z (the terminal given back; `fg` draws again), Ctrl-C quits (`ctrl_c: false` makes it a key), and the terminal is given back before an error in `update` or `view` is shown. Output that is not a terminal gets the first frame as plain text at its own height, and `run` ends. `tui.render(widget, width:, height:, ansi:, theme:)` draws widgets to text without a terminal (for tests and for printing a table in normal output). Windows consoles are driven in virtual-terminal mode (compiled; not run on a Windows machine). A cell's look is written as one escape sequence of at most 10 parameters (2026-12-22): with two 24-bit colours and the reset (11 or more), the background goes in a second sequence, because mlterm 3.9.4 ignores a whole SGR sequence with more than 10 parameters (seen in a real mlterm: every 24-bit cell kept the default colours, half blocks showed as stripes).
- **Checked** by unit tests in each tui*.rs file and the golden tests in crates/zyth-cli/tests/term_tui.rs: the examples and test programs in tests/term/tui/ run under a pseudo terminal (tests/term/tui/driver.py: keys, mouse reports, resizes, Ctrl-Z and SIGCONT, a small terminal emulator), and again inside tmux, whose screens must be the same text; `tui.render` of every widget against expected text and colours.
- **Pictures behind text (item 120).** `tui.backdrop(src, child, dim:, fit:, fallback:)` (children also one by one: a column), or `background_image: src` (or `{src:, dim:, fit:, fallback:}`) on any widget. `src` is what `term.image` takes: an image file, a tensor `[H, W, 3|4]` or a media image. A picture is read once and kept by its file (a changed file is read again) or by its value: make a tensor once and keep it in the state, because a new tensor each frame is a new picture. `dim:` (0 to 1, default 0) darkens it when it is loaded; `fit: "cover"` (default) fills the area, cut to its shape; `"contain"` shows all of it, centred. Where the terminal has the kitty graphics protocol, the picture is sent once (`a=t`, an image id of the program's own) and only placed after that (`a=p`, one placement id per area, the cursor kept with `C=1`, answers off with `q=2`) at z = -1073741825, sized to the area from the cell's size in pixels (TIOCGWINSZ, or the answer to `CSI 16 t`; else 10 x 20). In the area, cells that have the area's own background get the terminal's default background so the picture shows through; text stays on top, and cells with a colour of their own (a selected row, a button, a dialog) keep it. When an area moves, or the window is resized, its placement moves; a new picture is placed before the old one is deleted, in the same synchronized frame (no flicker); a placement is deleted (`a=d,d=i`) when its area leaves the view, and its picture kept (the last 8) to come back without being sent again; all pictures are deleted (`a=d,d=I`) when the app ends, fails, is suspended or is killed (SIGTERM, SIGHUP). The terminal is asked (`a=q` with the device attributes after it, 500 ms at most, the screen drawn in the meantime) the first time a view has a backdrop; inside tmux or screen, in inline mode, and when it does not say OK, pictures are drawn with cells: `fallback: "blocks"` (default; half blocks where there is no text, the picture's colour behind text) or `"none"` (the plain background). `tui.run(graphics: "kitty")` (or the environment variable `ZYTH_GRAPHICS=kitty`) uses kitty graphics without asking, for terminals whose answers do not come back (WezTerm on Windows through ConPTY); `graphics: "off"` never uses them. Checked in real terminals (tests/term/graphics, headless): kitty 0.51.1 and Ghostty 1.3.1 draw the picture under text and under cells with their own background; WezTerm (nightly 2026-11-29) draws it under text but over every cell background, because it has no layer under the backgrounds (it only looks at whether z is negative), so in WezTerm a selected row or a dialog over a backdrop shows the picture behind its text.
- **Backdrops with Sixel and iTerm2 pictures (item 146).** Where the terminal has no kitty graphics but its device attributes have 4 (Sixel), or it is iTerm2 or mintty (`TERM_PROGRAM=iTerm.app` or `mintty`, `LC_TERMINAL=iTerm2`: iTerm2's inline images), and the cell's size is known (TIOCGWINSZ, or its answer to `CSI 16 t`), backdrops are drawn into the cells. Those terminals have no layer under the text: a picture belongs to the cells it covers, and text written into a cell takes the picture away there (xterm, foot, mlterm, WezTerm, iTerm2, Windows Terminal). So in a backdrop's area the empty cells that have the area's background show the picture: the cell renderer writes them as blanks, then the picture is drawn over them, in rectangles of whole cells (runs on a row; rows with the same run in one), each the part of one picture made once for the area (Sixel: one palette of up to 256 colours with Floyd-Steinberg dithering for the whole area, so the parts match; iTerm2: PNGs, `preserveAspectRatio=0;doNotMoveCursor=1`), the cursor kept (`ESC 7` ... `ESC 8`). Cells with text get the picture's mean colour there as their background (the text stays text, in the terminal's font: it can be selected and copied); cells with a colour of their own keep it. Only cells that need it are sent again: a new picture, cells that became empty (a row unselected, a dialog closed), and everything after the screen was drawn whole (a resize, coming back from Ctrl-Z). The screen's last row never gets a picture (one that reaches it scrolls the screen in most terminals): it gets half blocks (`fallback: "blocks"`). The screen is cleared before it is given back (also in the bytes written when the program is killed). Baking the text into the picture was not done: the text would no longer be text, and its font would not be the terminal's. Inside tmux or screen, backdrops stay with cells. `tui.run(graphics: "sixel")` or `"iterm2"` (or `ZYTH_GRAPHICS=`) uses one without asking which (the cell's size is still asked for when it is not known; without an answer 10 x 20 is used).
- **Not done:** the kitty keyboard protocol (item 63) and terminal queries (item 65) are separate items; keys are read as classic escape sequences. Backdrops are not drawn with sixel or iTerm2 pictures.

### 19.13 Hashing, signing and secure random numbers (`zyth.crypto`)

**Requirement (2026-12-01, item 110).** SHA-256/512, HMAC, Ed25519 and ECDSA on secp256k1 (Bitcoin's curve), signing and checking, random bytes from the operating system and a constant-time comparison, as a Zyth module. Exchange APIs need signed requests. Built on proven crates pinned with `=`, never cryptography of our own.

**Implemented (2026-12-01).** `use zyth.crypto` (crates/zyth-interp/src/crypto.rs, feature `crypto`, on in `zyth`). The cryptography comes from libraries: SHA-2 and HMAC from RustCrypto's `sha2` and `hmac`, Ed25519 (RFC 8032) and the operating system's random numbers from `ring`, ECDSA on secp256k1 from RustCrypto's `k256` (deterministic nonces by RFC 6979), constant-time comparison from `subtle`.

```zyth
use zyth.crypto

// an exchange-style signed request: HMAC-SHA256 over timestamp + method + path + body
fn sign_request(secret: str, method: str, path: str, body: str, ts: str) -> str =
    crypto.hmac(secret, ts + method.upper() + path + body)

let k = crypto.ed25519_keypair()                  // { secret: hex, public: hex }
let sig = crypto.ed25519_sign(k.secret, "hello")
assert(crypto.ed25519_verify(k.public, "hello", sig))
```

- **Data** (messages, HMAC keys) is text (its UTF-8 bytes) or a list of bytes (whole numbers 0 to 255, as `fs.read_bytes` gives). **Keys and signatures** are hex text or a list of bytes. **Results** are lower-case hex text; `out: "bytes"`, `"base64"` or `"base64url"` asks for another form (`random_bytes` gives bytes unless asked).
- `crypto.sha256(data)`, `sha384`, `sha512`; `crypto.hmac(key, data, hash: "sha256")` (`"sha384"`, `"sha512"`).
- `crypto.random_bytes(n)`: `n` bytes (up to 1 MiB a call) from the operating system's random source, for keys, nonces and tokens.
- `crypto.equal(a, b)`: compares two secrets (an HMAC a client sent with the one computed) in time that does not depend on where they differ. `==` on secrets leaks that time.
- `crypto.hex(bytes)`, `crypto.from_hex(text)` (gives `Result`; spaces, `:` and a leading `0x` are ignored). Base64 is the prelude's `base64_encode` and `base64_decode`.
- **Passwords:** `crypto.password_hash(password)`, `crypto.password_verify(password, hash)`, `crypto.password_needs_rehash(hash)`: Argon2id, Section 19.6.2.
- **Ed25519:** `crypto.ed25519_keypair()` gives `{ secret, public }` (32 bytes each, as hex); `crypto.ed25519_public(secret)`; `crypto.ed25519_sign(secret, message)` (64 bytes); `crypto.ed25519_verify(public, message, signature)` gives `bool`. A secret is the 32-byte seed of RFC 8032, or 64 bytes with the public key after it (libsodium's form).
- **secp256k1:** `crypto.secp256k1_keypair(compressed: true)` gives `{ secret, public }` (public key 33 bytes, or 65 with `compressed: false`); `crypto.secp256k1_public(secret, compressed:)`; `crypto.secp256k1_sign(secret, message, hash: "sha256", format: "der")` signs SHA-256 of the message (`hash: "sha256d"`: SHA-256 twice, as Bitcoin does; `"none"`: the message is the 32-byte digest itself), DER-encoded (`format: "compact"`: r and s, 32 bytes each), always in low-S form (BIP 62/146); `crypto.secp256k1_verify(public, message, signature, hash:)` takes DER or compact signatures and high-S ones too (OpenSSL makes those half the time).
- **Mistakes stop the program with E0650** and say what to write (a key of the wrong length, a secret key that is not a valid scalar, an unknown `hash:`, `out:` or `format:`). `zyth check` reports those options when they are written as text, with a fix to the nearest value (`zyth fix` applies it), and knows the result types (`crypto.sha256(x)` is `str`, `ed25519_verify` `bool`, `from_hex` `Result<[int], str>`). A signature that does not match, or is not even well formed, is not an error: `verify` gives `false`.
- **Effects and permissions:** none. The module computes; random bytes come from the operating system like `seed`'s do.
- **Checked:** the FIPS 180-4 examples (including a million `a`s), RFC 4231 test cases 1, 2 and 6 and RFC 8032 tests 1 and 2 as unit tests; tests/app/libs/crypto_forms.zyth (every form of input and output, the vectors again through the Zyth layer, the error messages); 300 random cases both ways against Python's `cryptography` 46 (OpenSSL underneath): its digests, HMACs, Ed25519 signatures (byte for byte, since Ed25519 is deterministic) and secp256k1 signatures (89 of 200 in one run were high-S) checked by Zyth, and Zyth's Ed25519, DER, compact and double-SHA-256 signatures checked by it (tests/app/libs/crypto_oracle.py); digests and HMACs of a 200 KB file equal `openssl dgst`'s, and `openssl dgst -verify` takes Zyth's secp256k1 signature (OpenSSL 1.1.1 cannot check Ed25519 of a whole message; with OpenSSL 3 the test checks that too); examples/exchange_sign.zyth gives the signatures that Binance's and Kraken's API documentation publish for their examples.
- **Built programs:** only `zyth` has the module so far; the `zyth-rt*` runtimes that `zyth build` uses do not, and say so (E0106).

### 19.14 Email (`zyth.email`)

**Requirement (2026-12-01, item 111).** Sending over SMTP (STARTTLS, implicit TLS, login, attachments) and reading over IMAP (folders, search, fetch, flags, idle), plus MIME parsing.

**Implemented (2026-12-01).** `use zyth.email` (crates/zyth-interp/src/email.rs, feature `email`). SMTP and building messages come from `lettre`, IMAP from `imap` (with `imap-proto`'s parser), reading messages from Stalwart's `mail-parser`; TLS is rustls with Mozilla's roots plus any certificates given in `ca:`.

```zyth
use zyth.email

let smtp = email.smtp("smtp.example.com", user: "me@example.com", password: pw)    // port 587, STARTTLS
smtp.send(from: "Me <me@example.com>", to: "you@example.com", subject: "Report", text: "attached",
          attachments: [{ path: "report.pdf" }])?

let box = email.imap("imap.example.com", user: "me@example.com", password: pw)?    // port 993, TLS
box.select("INBOX")?
for m in box.fetch(box.search("UNSEEN")?)? {
    print(m.subject, m.from[0].address)
    box.flags(m.uid, add: ["seen"])?
}
```

- **Connections:** `email.smtp(host, port:, tls:, user:, password:, auth:, ca:, timeout: 30, hello:)` and `email.imap(host, port:, tls:, user:, password:, ca:, timeout: 30)`. `tls:` is `"starttls"` (plain, then upgraded; SMTP's default, port 587), `"tls"` (encrypted from the first byte; IMAP's default, ports 465 and 993) or `"none"` (only for a server on the same machine or a test server). `auth:` for SMTP is `"plain"` or `"login"` (both are tried when it is left out). `ca:` is PEM text or a PEM file of certificates to trust besides the public ones (a private server's CA). `email.smtp` checks its arguments only; it connects for each `send` (and `check()`). `email.imap` connects and signs in, giving `Result`.
- **Sending:** `smtp.send(from:, to:, cc:, bcc:, reply_to:, subject:, text:, html:, attachments:, headers:, message_id:, in_reply_to:)` gives `Result` of `{ id, recipients, code, reply }`. Addresses are `"a@b"` or `"Name <a@b>"`, one or a list; `bcc` recipients get the message but are not in its headers; `text` and `html` together make a multipart/alternative message. An attachment is `{ path: "file.pdf" }` (read when sending; `name:` and `type:` optional, the type guessed from the name) or `{ name: "a.txt", data: text_or_bytes, type: "text/plain" }`. Message-IDs are made on the sender's domain. `smtp.check()` connects, signs in and leaves.
- **Messages without sending:** `email.message(...)` (the same fields) gives the RFC 5322 text, `email.parse(raw)` reads one (text or bytes) into `{ subject, from, to, cc, reply_to, date, message_id, text, html, attachments, headers }`; addresses are `{ name: ?str, address }`, attachments `{ name, type, size, data }` (data as bytes), `headers` the first of each header by lower-case name, `date` RFC 3339 text.
- **IMAP:** `box.folders()` (`{ name, delimiter, selectable }`), `box.select(folder = "INBOX")` (`{ exists, recent, uid_next, uid_validity, flags }`), `box.search(query = "ALL")` gives message UIDs (IMAP search text: `"UNSEEN"`, `"FROM \"a@b\""`, `"SUBJECT \"report\" SINCE 1-Dec-2026"`), `box.fetch(uids, headers_only: false)` gives the parsed messages plus `uid`, `flags`, `size` and `raw` (fetching does not mark them seen), `box.flags(uids, add: [...], remove: [...])` (`"seen"`, `"answered"`, `"flagged"`, `"deleted"`, `"draft"`, or keywords such as `"$Done"`), `box.idle(seconds = 300)` waits until the folder changes (`true`) or the time is up (`false`), `box.append(folder, raw, flags:)` (gives the new UID when the server says it), `box.move(uids, folder)`, `box.copy(uids, folder)`, `box.expunge()`, `box.create(folder)`, `box.delete(folder)`, `box.noop()`, `box.logout()`. Everything that reaches the server gives `Result`.
- **Errors:** failures from outside (cannot connect, sign-in refused, a certificate not trusted, a bad address) are `Err` text that says what to do where it can ("give `ca:` with its CA certificate", "most servers offer sign-in only after TLS"). Mistakes in the program's own arguments stop it with E0651; `zyth check` reports a `tls:` or `auth:` written as text that is not one of the values, with the fix.
- **Effects and permissions:** `email.smtp` and `email.imap` are `net` (the host must be allowed, `net:smtp.example.com`); `email.message` and `email.parse` compute only, except that an attachment's `path:` is a file read (`fs:read`), checked when it runs.
- **Checked** (crates/zyth-cli/tests/app_libs.rs): sending to a local aiosmtpd 1.4.6 server (tests/app/libs/smtp_server.py) over STARTTLS with LOGIN and over implicit TLS with PLAIN, both with a test CA; a wrong password (535), an untrusted certificate, plain text where the server offers sign-in only after TLS, and a bad address come back as `Err`; Python's own `email` package reads what arrived (subject in UTF-8, From/To/Cc/Reply-To, no Bcc header, a custom header, the text and HTML parts, three attachments byte for byte). Reading from GreenMail 2.1.8 (its Java program; its Docker image when Java is missing): SMTPS and plain SMTP in, then over IMAPS: folders, select, search (ALL, SUBJECT, FROM, SEEN, UNSEEN, FLAGGED, KEYWORD), fetch with attachments and HTML, flags added and removed, peeking that leaves messages unseen, create, move, append with flags, copy, expunge, delete, IDLE that times out and IDLE that wakes when a message arrives, plain IMAP, a wrong password, an untrusted certificate, and STARTTLS through a small proxy in front of GreenMail (whose IMAP has no STARTTLS). Unit tests: a message with a UTF-8 subject, two parts and a binary attachment built and read back.
- **Not done:** OAuth2 sign-in (XOAUTH2; Gmail and Outlook want it for IMAP), DKIM signing, a connection pool for many sends. Only checked against the local servers above, not a real provider.

### 19.15 SSH client (`zyth.ssh`)

**Requirement (2026-12-01, item 112).** Run commands, open a shell, copy files (SFTP) on another machine with a key, checking the host key against `known_hosts`; on a proven Rust SSH library.

**Implemented (2026-12-01).** `use zyth.ssh` (crates/zyth-interp/src/ssh.rs, feature `ssh`): the russh library that `term.serve(ssh:)` already uses (its cryptography from ring and RustCrypto), and russh-sftp for SFTP. Each connection has a small runtime of its own (one thread), so it answers the server's keep-alives between calls.

```zyth
use zyth.ssh

let box = ssh.connect("build.example.com", user: "deploy", key: "~/.ssh/id_ed25519")?
let r = box.run("uname -a")?                 // { code, ok, stdout, stderr, signal, timed_out }
box.upload("dist/app.tar.gz", "/tmp/app.tar.gz")?
print(box.read("/etc/hostname")?)
box.close()
```

- **Connecting:** `ssh.connect(host, port: 22, user:, key:, passphrase:, password:, known_hosts: "~/.ssh/known_hosts", accept_new: false, timeout: 30)` gives `Result`. `"user@host"` works too; `user` defaults to the login name. `key:` is an OpenSSH private key file (Ed25519, ECDSA or RSA; `passphrase:` when it has one); without `key:` or `password:` the usual ~/.ssh/id_ed25519, id_ecdsa and id_rsa are tried.
- **The host key is checked before anything is sent.** It must be in the `known_hosts` file (OpenSSH's format, hashed names included). An unknown key is refused with an `Err` that names the key's fingerprint and says how to add it (`ssh-keyscan -p PORT HOST >> FILE`, after checking the fingerprint with the server's owner), unless `accept_new: true`, which adds it to the file, as OpenSSH's `StrictHostKeyChecking=accept-new` does. A key that differs from the one recorded is always refused (`CHANGED`, with the line number). `conn.host_key` is the key it accepted (`"ssh-ed25519 SHA256:..."`, the fingerprint as `ssh-keygen -l` prints it); `ssh.fingerprint(public_key_line)` gives one for a key.
- **Commands:** `conn.run(command, stdin:, timeout: 600, max_output: 16 MiB)` gives `{ code, ok, stdout, stderr, signal, timed_out }` (the command runs in the user's shell on the other machine, so quote arguments for it).
- **A shell:** `conn.shell(term: "xterm-256color", cols: 80, rows: 24)` opens one on a pseudo-terminal: `sh.send(text)`, `sh.read(timeout: 2, quiet: 0.2)` (what arrived until output pauses), `sh.expect(text, timeout: 10)` (everything up to and including `text`, or `Err` with the last output), `sh.resize(cols, rows)`, `sh.close()`.
- **Files over SFTP:** `conn.read(path)` (text), `conn.read_bytes(path)`, `conn.write(path, text_or_bytes)`, `conn.upload(local, remote)` and `conn.download(remote, local)` (give the byte count), `conn.list(dir)` (`{ name, size, dir, file, link, mode, modified }`, sorted by name), `conn.stat(path)`, `conn.exists(path)`, `conn.mkdir`, `conn.remove`, `conn.rmdir`, `conn.rename(from, to)`; all give `Result`. `conn.close()` ends the connection; `conn.closed` says whether it has ended.
- **Effects and permissions:** `ssh.connect` is `net` and `files` (it reads known_hosts and the key): the host needs `net:<host>`, the key and known_hosts `fs:read`, and `accept_new: true` `fs:write` on known_hosts; `upload` reads and `download` writes a local file. Mistakes in the arguments stop the program with E0652.
- **Checked** (crates/zyth-cli/tests/app_libs.rs) against OpenSSH's sshd started on a free port with throwaway keys in a temporary folder: commands with exit codes, stderr, stdin, 200,000 lines of output, a timeout and a signal; SFTP write, read, bytes, a 70 KB upload and download, mkdir, rename, list, stat, exists, remove, rmdir, and the server's `ls` agreeing; a shell whose `stty size` follows `cols:`/`rows:` and `resize`; an RSA key with a passphrase (refused without it), a key the server does not allow, an unknown host key (refused, then learned with `accept_new`; OpenSSH's own `ssh` then accepts the file zyth.ssh wrote), a changed host key (refused even with `accept_new`), and a hashed known_hosts file. The fingerprint equals `ssh-keygen -l`'s.
- **Not done:** the SSH agent, port forwarding, jump hosts, `~/.ssh/config`, host certificates (`@cert-authority` lines; a server certificate's key is checked as a plain key).

### 19.16 Text in Several Languages (`zyth.i18n`)

Implemented 2026-12-01 (STATUS item 96). Plural rules, numbers and dates by locale, and messages in ICU MessageFormat, for servers and other programs; pages use the same messages through `t` (Section 14.5, "Assets").

```zyth
use zyth.i18n

let tr = i18n.load("locales")                        // en.json, fr.json, ... (nested keys: "cart.title")
let lang = i18n.negotiate(req.header("accept-language").unwrap_or(""), tr.locales)
print(tr.t("items", locale: lang, count: 3))         // "3 articles"
print(i18n.format(r"{n, plural, one {# file} other {# files}}", "en", n: 1))
print(i18n.number(1234567.891, "de"))                 // "1.234.567,891"
print(i18n.date(1796083200, "fr", style: "long"))    // "1 décembre 2026"
print(i18n.plural(22, "ru"))                         // "few"
```

- Locales: en, en-GB, en-IN, fr, de, es, it, pt (Brazil), pt-PT, nl, sv, da, nb, fi, pl, cs, ru, uk, tr, el, hu, ro, ar, he, hi, ja, zh, ko, id, vi (`i18n.locales()`); a regional tag uses its language's data (`fr-CA` is `fr`). Another locale is E0693, which `zyth check` reports for a locale written as text, with the nearest one.
- `i18n.plural(n, locale)` gives CLDR's cardinal category (`zero`, `one`, `two`, `few`, `many`, `other`) for numbers written with up to 3 decimals, as `Intl.PluralRules` does; `type: "ordinal"` gives the ordinal category (`1st`, `2nd`: English one/two/few, Italian many, Hindi one/two/few/many, ...), and messages take `{n, selectordinal, one {#st} two {#nd} few {#rd} other {#th}}`. `i18n.currency(x, locale, code)` writes money as `Intl.NumberFormat` with `style: "currency"` does (the currency's decimals, the locale's symbol, its place and spacing, the minus; for USD, EUR, GBP, JPY, CNY, INR, CHF, CAD, AUD, BRL, RUB, KRW, SEK, PLN, TRY and MXN, data from scripts/gen-i18n-currency.mjs; another code is E0693). `i18n.number(x, locale, decimals:)` writes up to 3 decimals (exactly `decimals:`), rounding half away from zero, with the locale's grouping (Indian grouping for en-IN and hi; Spanish, Polish, Portuguese (Portugal) and Hungarian group only from five digits) and signs. `i18n.date(seconds, locale, style: "short"|"medium"|"long"|"full", offset: minutes)` and `i18n.time(seconds, locale, offset:)` write a moment (seconds since 1970) in UTC or at a fixed offset; there is no time-zone database (`offset:` is the caller's).
- Messages: `{name}` (numbers written as the locale writes them), `{n, number}`, `{d, date, short|medium|long|full}`, `{d, time}`, `{n, plural, offset:1 =0 {...} =1 {...} one {# x} other {# xs}}` (`#` is the number less the offset), `{g, select, f {...} m {...} other {...}}`, `''` for a quote and `'{...}'` for braces as text. Messages are checked when a catalog is made (`other` is needed). In code, write messages as raw strings (`r"..."`): `{` starts a fill-in in other strings.
- `i18n.load(dir, fallback:)` reads `<locale>.json` files; `i18n.messages({ "en": {...}, "fr": {...} })` takes them from the program; `tr.t(key, locale:, name: value, args: {...})` looks in the locale, its language, then the fallback (`en` when there is one); a key no locale has is E0693. `tr.has(key, locale:)`, `tr.locales`, `tr.fallback`. `i18n.negotiate(accept_language, available)` picks by q values, matching a language to its regional forms, else the first available.
- The number and date tables come from the Unicode CLDR through ICU (Node's `Intl`, ICU 78.3; `scripts/gen-i18n-data.mjs` writes `i18n_data.rs`; the data is under the Unicode License v3); the plural rules are written out from CLDR's. Checked (crates/zyth-cli/tests/web_ship.rs): for all 30 locales, the categories of 222 numbers, 19 numbers, fixed decimals, and 307 dates from 1901 to 2099 in the four styles and as times are exactly Node's `Intl` (240 lines). Pages use the browser's own `Intl`, whose ICU may be another version. Not done: ordinal rules (`selectordinal`), currencies, percent, compact numbers, relative times, other calendars, time zones by name.

### 19.17 Object storage (`zyth.s3`)

**Requirement (2026-12-04, STATUS item 121).** Backups and old logs off a small server, and shards of a library, on S3-compatible object storage (OVH Object Storage, AWS S3, MinIO, Cloudflare R2): put, get, head, list, delete, multipart uploads, files streamed up and down in a fixed amount of memory, ranged gets, presigned addresses; SigV4; endpoint, region and path-style addressing settable; keys from the environment or a file, never from code; retries on 5xx and 429.

**Implemented (2026-12-04).** `use zyth.s3` (crates/zyth-interp/src/s3.rs, with the `net` feature, so in `zyth run` and every runtime that has `zyth.net`; not in the browser). Requests are signed with SigV4 (crates/zyth-interp/src/sigv4.rs, the code `ai.cloud`'s Bedrock signing used before, moved there and shared) and sent over HTTP/1.1, TLS through rustls with Mozilla's roots, one connection per request. No AWS SDK.

```zyth
use zyth.s3
use zyth.zstd

let b = s3.bucket("my-backups", endpoint: "https://s3.gra.io.cloud.ovh.net", region: "gra", env: "OVH")
b.put("notes/today.txt", "hello", content_type: "text/plain", meta: {"made-by": "nightly"})?
print(b.get("notes/today.txt", text: true)?)
let up = b.put_file("db/app.db.zst", "backup.db", zstd: 3)?      // compressed on the way, in parts
b.get_file("db/app.db.zst", "restored.db", zstd: true)?
for o in b.list(prefix: "db/")? { print(o.key, o.size) }
let url = b.presign("notes/today.txt", expires: 600)?             // a GET anyone can use for 10 minutes
```

- **A bucket:** `s3.bucket(name, endpoint:, region:, path_style:, env: "AWS", keys:, profile:, retries: 4, timeout: 60, part_size: 16 MiB, parallel: 4, chunked: false)` (`parallel:` and `chunked:`: see "Added 2026-12-05" below). Without `endpoint:` it is AWS (`https://s3.<region>.amazonaws.com`, the bucket in the host name); `<ENV>_ENDPOINT_URL_S3` or `<ENV>_ENDPOINT_URL` give one too. With an endpoint the bucket goes in the path (`path_style: true`, what MinIO and most other services want); set `path_style: false` for a service's virtual-hosted addresses. `region:` defaults to `<ENV>_REGION`, `AWS_REGION`, `AWS_DEFAULT_REGION`, then `us-east-1` (R2 takes `"auto"`). `b.name`, `b.region`, `b.endpoint`, `b.path_style`.
- **Keys never come from the program's code.** In order: `keys: "path"` (a file of `access_key_id = ...` and `secret_access_key = ...` lines, `session_token` optional, `#` comments; an AWS credentials file with `[sections]` is read at `profile:` or `default`), the environment (`<ENV>_ACCESS_KEY_ID`, `<ENV>_SECRET_ACCESS_KEY`, `<ENV>_SESSION_TOKEN`, with `env: "AWS"` by default, so `env: "OVH"` reads `OVH_ACCESS_KEY_ID`), then `profile:` in `~/.aws/credentials` (or `AWS_SHARED_CREDENTIALS_FILE`). Giving `key:`, `secret:`, `token:` or the like is E0653. Missing keys are an `Err` at the first call that needs them, naming the variables to set.
- **Objects:** `b.put(key, text_or_bytes, content_type:, meta: {name: value})` gives `{key, etag, size, parts}`; `b.get(key, range:, text: false)` the bytes (or text); `b.head(key)` gives `Some({key, size, etag, modified, content_type, meta})` or `None`; `b.exists(key)`; `b.delete(key)` (deleting a key that is not there is not an error, as in S3); `b.create()` makes the bucket (already owning it is fine). `range: [first, last]` (bytes, both included), `[first]` (to the end) or `"bytes=..."`. Keys may hold any characters; each is encoded once, `/` kept.
- **Lists:** `b.list(prefix:, limit:)` gives every object under the prefix (`{key, size, etag, modified}`, in key order), following the pages; `b.list_page(prefix:, delimiter:, max: 1000, token:)` gives one page, `{items, prefixes, next}`, where `next` is `Some(token)` while there are more (pass it as `token:`) and `prefixes` are the "folders" a `delimiter: "/"` groups.
- **Big files in a fixed amount of memory:** `b.put_file(key, path, part_size:, zstd:)` reads the file in pieces and sends it as a multipart upload in parts of `part_size` (5 MiB to 5 GiB, at most 10,000 parts; a file smaller than one part is one PUT), gives `{key, etag, size, parts}`; `zstd: 3` (or `true`, or a level) compresses it on the way, giving `{read, written, seconds, to: {key, etag, size, parts}}`. `b.get_file(key, path, range:, zstd: false)` streams an object into a file (written to `path.part-<pid>`, renamed when complete) and gives `{key, size, path}`; `zstd: true` decompresses on the way. An upload that fails or is dropped unfinished is aborted, so no parts are left behind.
- **Streams:** `b.writer(key, part_size:, content_type:, meta:)` is a `Writer` (`w.write(data)?`, `w.close()?` completes the upload and gives `{key, etag, size, parts}`); `b.reader(key, range:)?` is a `Reader` (`r.read(n)?`, `r.read_all()?`, `r.read_text()?`, `r.close()`). They pass into `zyth.zstd` (Section 19.18): `zstd.compress_file("app.db", b.writer("app.db.zst"))` compresses a file straight into an upload, `zstd.decompress_file(b.reader("app.db.zst")?, "app.db")` the other way, with no file in between.
- **Presigned addresses:** `b.presign(key, method: "GET" | "PUT" | "HEAD" | "DELETE", expires: 3600)` gives an address that works without keys for `expires` seconds (1 to 604,800), signed in the query string as S3 defines.
- **Retries:** an answer of 5xx or 429 (and S3's `SlowDown` and `RequestTimeout`), a refused or lost connection and a timeout are tried again up to `retries:` times, waiting 0.25 s, 0.5 s, 1 s, ... (at most 8 s) or the server's `Retry-After`; each part of a multipart upload is tried on its own. The error after the last try says how many tries there were. Other answers (403 `SignatureDoesNotMatch`, 404 `NoSuchKey`, ...) are an `Err` at once with S3's code and message.
- **Errors, effects, permissions:** failures from outside are `Err` values; mistakes in the program's own arguments are E0653. Every call is `net` and needs `net:<host>` in zyth.toml's `allow` when the program has an allow list; `put_file` reads a file (`fs:read`), `get_file` writes one. A `Bucket` holds no connection, so it may be shared between tasks; each call blocks only its own task.
- **Checked** (crates/zyth-cli/tests/app_store.rs, programs in tests/app/store/) against a local MinIO started on a free port with throwaway keys (skipped with a message when MinIO is not installed): put, get, head, ranges, keys with spaces, `+`, `=`, `&`, `ü` and brackets, all 256 byte values, lists of 25 objects in pages of 10, a limit, a delimiter, delete, a 12 MB file in 3 parts and back, a 300,000-line `Writer` and a `Reader`, a SQLite backup compressed on its way up and restored, keys from a file, a wrong secret (`SignatureDoesNotMatch`), no keys, keys in the code (E0653), a server that is not there; presigned GET and PUT addresses fetched with curl and a forged signature refused with 403; and through tests/app/store/flaky_proxy.py, which answers every third request with 503 SlowDown and closes one connection in seven, every put, get, list and part succeeds. The signing has unit tests against AWS's SigV4 test suite (get-vanilla, query order) and the S3 documentation's examples (GET with a range, PUT, lifecycle, list, a presigned URL), which all give the published signatures. Measured with tests/app/store/s3_big.zyth (2 CPUs, `taskset -c 0,1`, `ZYTH_THREADS=2`, local MinIO, peak memory by `/usr/bin/time`; an empty program is 24 MB): 2 GiB of random bytes up in 128 parts 4.7 s, 43 MB; down 1.0 s, 29 MB; 2 GiB of text up with `zstd: 3` (513 MB stored) 6.4 s, 46 MB, down with `zstd: true` 2.3 s, 31 MB; `zstd.compress_file` into `b.writer` 6.4 s, 61 MB, `zstd.decompress_file` from `b.reader` 2.4 s, 31 MB; every file came back byte for byte.
- **Added 2026-12-05 (STATUS item 121's gaps).**
  - **Virtual-hosted addresses** (`path_style: false`, the bucket in the host name) are checked against MinIO with `MINIO_DOMAIN` set: put, get, list and a presigned address at `zyth-more.localhost`, resolved by the system.
  - **Downloads resume.** When a download breaks (a lost connection, an answer shorter than its length), the rest is asked for again from the byte reached, with `If-Match` on the ETag seen at first, so the pieces are of one object; up to `retries:` times in a row without progress, with the usual backoff. An object changed meanwhile is an `Err` ("the object changed while it was being read"). This covers `get`, `get_file`, `reader` and each parallel part; `get_file` gives `resumed`, the number of breaks.
  - **Parts at once:** `s3.bucket(..., parallel: 4)` (1 to 64). `put_file` of a plain file sends `parallel` parts at a time, each read from the file as it is sent (hashed, then sent, with a 1 MiB buffer), so no part is held in memory. `get_file` of a whole object bigger than one part fetches `parallel` ranged parts at a time, each written at its place in the `.part` file (with `zstd: true` or a `range:` it is one stream). A `Writer` (and `put_file(zstd:)`) hands each full part to a worker thread and waits while all are busy, so at most `parallel + 2` parts are in memory.
  - **Server-side copies:** `b.copy(from, to, from_bucket:, version:, meta:, content_type:, tags:, part_size:)` gives `{key, etag, size, parts, version}`. One CopyObject request (the type, metadata and tags copied, or replaced when given) up to 5 GiB; above it (or above `part_size:` when that is given) a multipart upload of UploadPartCopy parts, `parallel` at a time, guarded by `x-amz-copy-source-if-match`, whose upload carries the source's content type, metadata and tags. The bytes never pass through the program.
  - **Tags:** `tags: {name: value}` on `put`, `put_file`, `writer` and `copy` (at most 10, names up to 128 characters, values up to 256, else E0653); `b.tags(key, version:)` gives the map, `b.set_tags(key, {..})` replaces them, `b.delete_tags(key)`.
  - **Versions:** `b.versioning(true | false)` turns them on or suspends them, `b.versioning()` says `"Enabled"`, `"Suspended"` or `"Off"`; `put`, `put_file`, `writer.close()` and `copy` give `version` when the bucket keeps versions, `head` gives `version` (`Some` or `None`); `version:` on `get`, `head`, `delete`, `get_file`, `reader`, `copy` and the tag calls; `b.versions(prefix:, limit:)` lists `{key, version, latest, deleted, size, etag, modified}` newest first for each key, following the pages; deleting a key without a version leaves a delete marker (`delete` gives `{version, marker: true}`), and deleting that version brings the object back.
  - **Chunked signatures:** `s3.bucket(..., chunked: true)` sends every upload body as `aws-chunked` with `STREAMING-AWS4-HMAC-SHA256-PAYLOAD`: the request's signature seeds a chain, each 64 KiB chunk is signed with the one before, and a last empty chunk ends it, so a body is signed while it is sent instead of hashed first (sigv4.rs `ChunkSigner`). The unit test gives the seed and chunk signatures of AWS's published example (66,560 bytes in 64 KiB chunks). Off by default, since not every S3-compatible service takes it.
  - **Checked** against MinIO (tests/app/store/s3_more.zyth, s3_resume.zyth): virtual-hosted calls and their presigned address fetched with curl; a 23 MiB file up and down in 5 MiB parts 4 at a time and one at a time, and through a `Writer`, byte for byte; chunked put, put_file and writer (and a wrong secret refused); copies in one request and in 5 parts with type, metadata and tags kept or replaced, and from another bucket; tags set, replaced, removed and copied; versions listed, read, deleted, a delete marker and its removal; a seekable zstd file read in pieces from S3. Through tests/app/store/cut_proxy.py, which cuts every GET answer after 300,000 bytes, a 12 MB object comes back byte for byte in one stream (39 resumes), in 3 parallel parts (39), in memory, through a `Reader` and as a range; with `retries: 0` the break is an error at byte 300000; an object replaced while a `Reader` reads it is an error.
  - **Measured** (tests/app/store/s3_big.zyth, 2 GiB, `taskset -c 0,1` and `ZYTH_THREADS=2`, MinIO on other cores of the same machine, peak memory by `/usr/bin/time`): `put_file` of random bytes in 128 parts with `parallel:` 1, 2, 4, 8: 6.0 s, 3.2 s, 2.1 s, 1.5 s at 28, 29, 35, 50 MB; with `chunked: true` 4.8 s (1) and 1.9 s (4) at 27-29 MB; `get_file` 1.5 s, 1.1 s, 1.2 s, 1.2 s at 29-44 MB; `put_file(zstd: 3)` of text (379 MB stored) 4.4 s at 61 MB with `parallel: 1` and 3.6-3.7 s at 78 MB with 2 or 4 (compression is then the limit); `get_file(zstd: true)` 2.1 s at 31 MB. Every file came back byte for byte.
- **Anonymous reads of public buckets (added 2026-12-21, STATUS item 207, Hyper Radar HR9).** `s3.bucket(name, region:, anonymous: true)` sends every request unsigned (no `Authorization`, no `x-amz-*` signing headers), as public open-data buckets take them; no keys are looked for (`keys:` or `profile:` with it is E0653), and a request the bucket's policy does not allow is an `Err` with S3's `AccessDenied`. Everything that reads works as before: `get`, `head`, `exists`, `reader`, `get_file` (resumes and parallel parts included), `list`, `list_page`, `versions`; `presign` gives the object's plain address. `b.anonymous` says which kind a bucket is.
  - **Listing:** `start_after: key` on `list`, `list_page` and `newest` (ListObjectsV2's `start-after`) skips every key up to and including it, so a poller asks only for what came after the last file it saw; continuation tokens and `delimiter:` work as before. **`b.newest(prefix, suffix:, start_after:)`** lists everything under the prefix (all pages) and gives `Some({key, size, etag, modified})` of the object written last (`LastModified`, whole seconds; the larger key wins a tie), or `None`; `suffix: "_V06"` keeps only keys that end so (NEXRAD folders also hold `_MDM` files). NOAA keys hold the time, so a day's prefix is a page or two (MRMS writes about 720 objects a day per product).
  - **Bucket policies:** `b.set_policy(policy)` (a map or JSON text), `b.policy()` (`Some(json)` or `None`), `b.delete_policy()`: how a bucket is made public for anonymous readers (and how the test does it on MinIO).
  - **Checked:** crates/zyth-cli/tests/app_store.rs `s3_anonymous_reads_of_a_public_bucket` (tests/app/store/s3_anon.zyth) against a local MinIO: a signed client fills a bucket with 1,206 objects in NOAA-like folders and gives it a public-read policy; an anonymous one reads, heads, streams a gzip object through `gzip.reader`, lists 1,100 keys under a prefix (two pages), lists after `start_after` (528), lists folders with a delimiter, follows a continuation token, finds the newest object, gets `None` from `newest` on an empty prefix, is refused a write (`AccessDenied`) and, after the policy is removed, a read. Against the real NOAA buckets over HTTPS with no AWS account (`anonymous_reads_of_the_real_noaa_buckets` in crates/zyth-cli/tests/datanet.rs, run with `ZYTH_TEST_NOAA=1`; run on 2026-12-22): the newest Guam MRMS reflectivity file of the day in `noaa-mrms-pds`, downloaded (its size as listed) and gunzipped to a GRIB2 message; the newest KBMX volume of the day before in `unidata-nexrad-level2` (the archive moved there from `noaa-nexrad-level2`, which now answers AccessDenied), its first 32 bytes by a range (`AR2V` and the first record's `BZh`); the volume folders of `unidata-nexrad-level2-chunks`, the real-time bucket.
  - **New-object notifications (SNS): not built.** NOAA publishes SNS topics for new objects: `arn:aws:sns:us-east-1:123901341784:NewMRMSObject` (whose registry entry says only Lambda and SQS subscriptions are allowed), and for NEXRAD `arn:aws:sns:us-east-1:684042711724:NewNEXRADLevel2ObjectFilterable` (the real-time chunks, with filterable message fields), `...:NewNEXRADLevel2Archive` and `...:NewNEXRADLevel3Object` (from the AWS Open Data Registry entries noaa-mrms-pds and noaa-nexrad, read 2026-12-22). Subscribing needs an AWS account (an SQS queue or a Lambda function in it, subscribed with `sns:Subscribe`); then a program reads the queue (SQS's `ReceiveMessage`, signed SigV4 requests, which `zyth.s3`'s signing could make but which no Zyth module wraps yet) or the Lambda calls the program. Since the MRMS topic takes no HTTPS endpoints, an HTTPS handler for SNS messages (subscription confirmation and the message signature check) would serve only the NEXRAD topics, if they allow HTTPS, so it was left out; polling with `newest` and `start_after` costs one small list request per poll.
- **Not done:** not run against AWS S3, OVH, R2 or any other real service with keys (the test rule is a local server only; the anonymous reads above went to AWS S3 itself, without keys); virtual-hosted addresses and chunked signatures are checked against MinIO and AWS's published examples only. No lifecycle rules, bucket policies, SSE-C or object lock; presigned addresses of a version; with `zstd: true` downloads are one stream (not parallel parts).

**Lifecycle, object lock, SSE-C, private authorities, presigned versions (2026-12-22, day-store).** `b.set_lifecycle(rules)` replaces the bucket's lifecycle rules with a list of maps (one map for one rule): `id`, `prefix`, `tags` (a map; with a prefix or several tags they are joined by `And`), `enabled` (default true), and what the rule does: `expire_days` or `expire_date` or `expired_markers: true`, `noncurrent_days` (with `noncurrent_keep`, the newest old versions kept), `abort_days` (unfinished multipart uploads). A rule that does nothing, an unknown name or `noncurrent_keep` alone stops the program (E0653). `b.lifecycle()` reads them back as maps with the same names (`[]` without rules); `b.delete_lifecycle()` removes them. `b.create(object_lock: true)` makes a bucket whose objects can be locked (versions on). `b.object_lock()` is `Some({enabled, mode, days, years})` or `None`; `b.set_object_lock(mode: "governance" | "compliance", days: n | years: n)` sets the default retention of new objects, and `b.set_object_lock()` removes it. Per object (and per `version:`): `b.retention(key)` is `Some({mode, until})` or `None`, `b.set_retention(key, mode:, until:, bypass:)`, `b.legal_hold(key)` and `b.set_legal_hold(key, on)`; `put`, `put_file`, `writer` and `copy` take `lock_mode:` with `lock_until:`, and `legal_hold:`; `b.delete(key, version:, bypass: true)` removes a version under governance retention. Dates are ISO 8601 text ("2027-01-31" or "2027-01-31T12:00:00Z") or seconds since 1970. `head` adds `lock_mode`, `lock_until`, `legal_hold` and `encrypted` ("sse-c", or the server's own encryption). Requests that S3 wants with Content-MD5 (lifecycle, object lock, retention, legal hold) carry it. `sse_c: bytes` (32) or `sse_c_file: "path"` (32 raw bytes, 64 hex digits or base64) encrypts every object with the customer's key (SSE-C): its three headers go with every read, write, part and copy (both sides) and not with deletes, tags, retention or finishing an upload; the key may not be written in the code as text, and the endpoint must be https. `ca: "path" | pem text` trusts that certificate authority instead of the usual roots (a private MinIO, a test server). `b.presign(key, version: v)` gives an address of one version (GET, HEAD, DELETE; with PUT it stops the program); a client of an SSE-C object's address sends the three headers itself.

**Answers without bodies, profiles (2026-12-22, day-store, STATUS item 231).** An answer to HEAD, and a 1xx, 204 or 304, is read without a body whatever its Content-Length or Transfer-Encoding say (RFC 9112 section 6.3): AWS answers a HEAD of a missing key 404 with `Transfer-Encoding: chunked` and nothing after it, which made `head` and `exists` fail. Keys and region follow the AWS command line: `profile:`, else `<PREFIX>_PROFILE` (AWS_PROFILE), else for the AWS variables AWS_DEFAULT_PROFILE or `default`; keys from the credentials file (AWS_SHARED_CREDENTIALS_FILE) and then the config file (AWS_CONFIG_FILE, `[profile X]`); with no region given or in the environment, the profile's `region` in the config file. A profile named by the program or the environment that has no keys is an error that says so.

### 19.18 Zstandard compression and byte streams (`zyth.zstd`)

**Requirement (2026-12-04, STATUS item 122).** Compress and decompress file to file and as a stream that pipes into item 121's uploads, with a level setting, in the standard format the `zstd` command reads and writes.

**Implemented (2026-12-04).** `use zyth.zstd` (crates/zyth-interp/src/zstd_mod.rs, feature `zstd`, on in `zyth`; streams in crates/zyth-interp/src/bytestream.rs). The codec is the reference C library, libzstd 1.6.0, through the `zstd` crate 0.13.3 (MIT; libzstd BSD), built from its bundled source with its worker threads. It was chosen over the pure-Rust `ruzstd` because ruzstd's encoder has only its fastest levels and compresses less, while libzstd is the format's reference (every level, multithreaded, the same output as the command); it adds at most about 0.8 MB of code (the text of libzstd's archive) and needs a C compiler to build, as `ring` already does. It is not in the browser build (zyth-wasm): `use zyth.zstd` there is E0106, as in any runtime built without it.

```zyth
use zyth.zstd

let z = zstd.compress("text or bytes", level: 9)              // bytes
let back = zstd.decompress(z, text: true)?
zstd.compress_file("events.log", "events.log.zst", level: 3)?  // { read, written, seconds, to }
zstd.decompress_file("events.log.zst", "events.log")?
let w = zstd.writer("lines.zst", level: 6)                     // a Writer: write, close
w.write("a line\n")?
w.close()?
let r = zstd.reader("lines.zst")                               // a Reader: read, read_all, read_text
```

- `zstd.compress(data, level: 3, threads: 0)` and `zstd.decompress(data, text: false)` work in memory (data is text or a list of bytes); data that is not zstd or is cut short is an `Err`.
- `zstd.compress_file(from, to, level:, threads:)` and `zstd.decompress_file(from, to)` copy in pieces with a fixed amount of memory and give `{read, written, seconds, to}`. `from` is a path or a `Reader`, `to` a path or a `Writer` (an S3 upload: `b.writer(key)`, or another stream); a path is written to `path.part-<pid>` and renamed when complete, so a cut-short file never looks finished.
- `zstd.writer(to, level:, threads:)` is a `Writer` that compresses into `to` (a path or a `Writer`, which it takes over); `close()` ends the frame and closes `to`, giving `{read, written, to}`. A writer dropped without `close()` removes its half-written file or aborts its upload. `zstd.reader(from)` is a `Reader` over a path or another `Reader` (`b.reader(key)?`).
- `level:` is 1 (fast) to 22 (smallest), or -7 to -1 for zstd's fastest levels; 3 is the default, as the command's. `threads: n` compresses on n worker threads (libzstd's own, apart from the program's tasks); 0 compresses on the calling task's thread. Frames carry a content checksum, as the command writes by default.
- A `Writer` or `Reader` handed to another stream belongs to it: using it again is E0901. Arguments that make no sense (a level of 40) are E0654.
- **Checked** (crates/zyth-cli/tests/app_store.rs, tests/app/store/zstd.zyth): round trips in memory at levels -5, 1, 3 and 19, bytes, data that is not zstd and data cut short; a 4 MB log file to file, with 2 threads too; a `Writer` and a `Reader`; an unclosed writer leaving no file; and with the `zstd` command (1.5.7) both ways: `zstd -d` and `zstd -t` accept every file Zyth wrote, Zyth reads what `zstd -19` wrote. Measured (tests/app/store/s3_big.zyth, 2 CPUs, 2 GiB of log-like text): `compress_file` level 3 5.5 s, 30 MB peak, 513 MB out (the command `zstd -3 --single-thread` 5.6 s, the same size within one byte); `threads: 2` 3.1 s, 75 MB; `decompress_file` 2.0 s, 30 MB (the command 1.3 s to /dev/null).
- **Dictionaries, long-distance matching and seekable frames (added 2026-12-05, STATUS item 122's gaps).** The zstd crate's `zdict_builder` feature (part of the same bundled libzstd source) is now on.
  - `zstd.train(samples, size: 112640)` trains a dictionary (bytes) on a list of samples (texts or byte lists), as `zstd --train` does (libzstd's ZDICT, at least 8 samples, E0654 below that); `zstd.dictionary(bytes, level: 3)` prepares one for repeated use (`d.compress(data)`, `d.decompress(z, text:)`, `d.id`, `d.size`, `d.level`, `d.bytes`); `dict:` (bytes or a prepared dictionary) works on `compress`, `decompress`, `compress_file`, `decompress_file`, `writer`, `reader` and `seekable`. `zstd.dict_id(data)` gives the id in a dictionary's or a frame's header (`Some(0)` for a frame made without one, `None` for other bytes). Data that needs a dictionary it was not given is an `Err` that says so.
  - `long: true` (a 128 MiB window, 2^27) or `long: n` (10 to 31) turns on long-distance matching with that window, as `zstd --long=n`. Decompression accepts windows up to 2^27 by default and refuses larger ones (they take that much memory) with an `Err` that names `long:`; `long: n` on a decompressing call raises the limit, as `zstd -d --long=n`.
  - `seekable: n` (frame size in bytes, 1024 to 1 GiB; `true` for 1 MiB) on `compress_file` and `writer` writes zstd's seekable format (contrib/seekable_format): independent frames of n original bytes, then a skippable frame with the seek table (each frame's sizes and the low 32 bits of the XXH64 of its bytes). Any zstd decoder, `zstd.decompress_file` included, reads it whole. `zstd.seekable(path, dict:, long:)` or `zstd.seekable(bucket, key)` (ranged gets on an S3 object, with `If-Match` on its ETag) opens one: `k.read(at, n)` and `k.read_text(at, n)` decompress only the frames that hold those bytes (and check their checksums), `k.frame(i)` gives `{at, size, compressed_at, compressed}`, and `k.size`, `k.frames`, `k.compressed`. The format is written and read by Zyth's own code (crates/zyth-interp/src/zstd_seek.rs, XXH64 included, checked against its published values), so zstd's contrib code can check it.
  - **Checked** (tests/app/store/zstd_more.zyth; the golden test zstd_dictionaries_long_matching_and_seekable_frames): with the zstd 1.5.7 command (built from its release source into ~/.zyth-test/zstd/), `zstd -D` reads frames Zyth compressed with its trained dictionary, Zyth reads a frame made with `zstd --train`'s dictionary, `zstd -d` reads a 2^27-window file and refuses a 2^30 one without `--long=30` (and reads it with it), Zyth reads `zstd --long=29`; with contrib/seekable_format's example programs (built against the same source), `seekable_decompression` reads ranges of Zyth's seekable files (frame borders included) and Zyth reads `seekable_compression`'s file. A 12 MiB random block written three times compresses to over 90% of its size at level 3 and under 40% with `long: true`.
  - **Measured** (2 CPUs, `taskset -c 0,1`): 20,000 JSON records of about 113 bytes: 2,211,352 bytes compressed one by one without a dictionary (12.3 us each), 734,817 bytes with a 16 KiB dictionary trained on them in 0.09 s (2.0 us each with `zstd.dictionary`). 400 MiB (a 100 MiB random block four times): level 3 419,440,013 bytes in 0.39 s at 30 MB, `long: true` 104,924,861 bytes in 0.40 s at 168 MB (the 128 MiB window), decompressed in 0.38 s at 158 MB. 2 GiB of log text: `long: true` gains nothing there (380 MB against 379 MB) and takes 5.9 s against 3.7 s. The seekable format in 1 MiB frames: 2 GiB to 373 MB (the plain stream 379 MB) in 3.6 s at 29 MB; 1,000 reads of 4 KiB at scattered places took 0.51 s (each decompresses one 1 MiB frame).
- **Not done:** the seekable reader keeps one decompressed frame (no larger cache) and does not read frames in parallel; seekable files with a dictionary are Zyth's own use (contrib's tools take no dictionary); no `zstd --patch-from`.

**Patches and the seekable cache (2026-12-22, day-store).** `patch_from: old` (a path, or bytes) on `compress`, `decompress`, `compress_file` and `decompress_file` compresses against an older version of the data, as `zstd --patch-from=old`: the old data is a prefix the frame refers to, the window is set to cover both (two to the power of one bit above the larger size, at most 2^31) and long-distance matching is on above 2^27, as the command does; the frame is ordinary zstd that only decompresses with the same old data (`zstd -d --patch-from=old` reads Zyth's patches and Zyth reads the command's). Old and new data are read whole into memory, as the command reads them. It does not go with `dict:`, `long:` or `seekable:` (E0653), and the stream calls (`writer`, `reader`) do not take it. `zstd.seekable(path | bucket, key, cache: 8, threads:)` keeps the last `cache` frames decompressed (least recently used out; 0 keeps none, at most 4096); a read over several frames fetches the compressed bytes of all the missing ones in one read (one ranged GET from S3) and decompresses them on up to `threads` threads (the CPU count, at most 8, by default), 64 frames at a time; `s.cache` is `{frames, max, hits, misses, reads}`.

### 19.19 Sentence Embeddings on the CPU (`zyth.vec.embedder`)

**Requirement (2026-12-04, STATUS item 123).** A sentence-embedding model that runs on a CPU-only server: BAAI/bge-small-en-v1.5 (BERT, 33 million parameters, MIT licence) loaded from the Hugging Face Hub, `embed("text") -> vector` with the model's own tokenizer, CLS pooling, L2-normalized output, batches and int8 weights; about 10 ms per short sentence on 2 vCPUs, under 300 MB of memory, within about 1e-3 cosine of sentence-transformers.

**Implemented (2026-12-04; more model families, the `zyth build` runtimes and the browser build 2026-12-05).** `use zyth.vec` (crates/zyth-interp/src/vec.rs, wordpiece.rs and hftok.rs; the encoders are crates/zyth-tensor/src/bert.rs and modernbert.rs; feature `vec`, on in `zyth`, in every `zyth build` runtime and in the browser's zyth.wasm).

```zyth
use zyth.vec

let m = vec.embedder()                          // BAAI/bge-small-en-v1.5, int8 weights
let v = m.embed("I saw a Suzuki Hayabusa today")  // [float], 384 values, length 1
let vs = m.embed(["first text", "second text"])   // one vector per text, in batches
let t = m.embed(["one", "two", "three"], tensor: true)   // a tensor [3, 384]
print(vec.cosine(v, vs[0]))
```

- `vec.embedder(name = "BAAI/bge-small-en-v1.5", format: "int8" | "f32", pooling: "cls" | "mean", normalize: true, max_tokens:, batch: 32)`. Hugging Face checkpoints of four families load from `config.json`, the tokenizer files and `model.safetensors` (or a folder holding them: `vec.embedder("./my-model")`): BERT (`model_type` "bert"), RoBERTa and XLM-RoBERTa ("roberta", "xlm-roberta", "camembert": BERT's layers with positions counted from `pad_token_id + 1`), and ModernBERT ("modernbert"). The files are downloaded once into the hub cache (Section 14.4, `ZYTH_HUB_CACHE`). The pooling comes from the repository's sentence-transformers settings (`1_Pooling/config.json`; `[CLS]` for bge) unless `pooling:` says; `max_tokens` from `sentence_bert_config.json` (512 for bge). Another kind of model is E0655. `m.arch` says which layers run ("bert", "roberta", "modernbert").
- **ModernBERT** (modernbert.rs): pre-norm layers (the first without an attention norm), no position table but rotary positions on the two halves of each head (one base for the global layers, `global_rope_theta`, another for the local ones), local layers (all but every `global_attn_every_n_layers`-th, from the first) seeing only the tokens at most `local_attention / 2` away, a gated GELU block (`Wi` gives the input and the gate, `GELU(input) * gate`), norms and matrices without biases unless the config has them, and a final norm. BF16 weights are read as f32 (and as int8 for `format: "int8"`).
- **Tokenizers from tokenizer.json** (hftok.rs), for repositories without vocab.txt: byte-level BPE (RoBERTa, ModernBERT) with GPT-2's split (`'s|'t|...| ?\p{L}+| ?\p{N}+|...`, the Unicode classes from tables), and SentencePiece Unigram (XLM-RoBERTa and models with its tokenizer, such as multilingual-e5): the precompiled character map (a double-array trie, per grapheme then per character), words split at whitespace (as SentencePiece and transformers 5 do, so leading, trailing and repeated spaces give no pieces), each with "▁" in front, and the best-scoring cut by Viterbi with unknown characters joined into one `<unk>`; also NFC/NFKC/NFD normalizers, lowercase, strip, prepend, replace, added tokens (split out of the raw text, or of the normalized text when the token is marked `normalized`), and the template post-processors that put `<s>`/`</s>` or `[CLS]`/`[SEP]` around a text. Other tokenizer kinds are E0655 with the part named.
- **In the browser build** the embedder runs on one thread with f32 weights (there are no int8 kernels; `m.format` says "f32"); `zyth build --target web` bundles the files of every `vec.embedder("...")` (and of the default model for `vec.embedder()`).
- **The tokenizer** is BERT's WordPiece as Hugging Face `tokenizers` runs it (BertNormalizer: control characters removed, whitespace to spaces, spaces around CJK ideographs, NFD with accents removed and lower case when `do_lower_case`; BertPreTokenizer: split at whitespace and around each punctuation character; greedy longest-match WordPiece with `##`, `[UNK]` for words it cannot cut or longer than 100 characters), with `[CLS]` first and `[SEP]` last; longer text is cut to `max_tokens`. The Unicode classes come from tables made by scripts/wordpiece_tables.py. `m.tokens(text)` gives the pieces, `m.token_ids(text)` the ids.
- **The encoder** reads the safetensors file one tensor at a time (the whole file is never in memory) and keeps the weights in f32 or, with `format: "int8"` (the default), in q8_0: int8 values with one scale per 32, multiplied by the native LLM engine's AVX2 or NEON kernels with activations quantized the same way (plain code elsewhere). The word embeddings stay f16. All tokens of a batch go through each matrix product together; attention stays within each sentence; in the last layer only the `[CLS]` rows go through the feed-forward block. Threads: `ZYTH_THREADS`.
- `m.dims`, `m.name`, `m.format`, `m.pooling`, `m.max_tokens`, `m.bytes` (bytes the weights take).
- **Effects and permissions:** `vec.embedder` is `files, net` (it reads the model and downloads it the first time: `net:huggingface.co`); `embed` computes only.
- **Checked** (tests/app/vec): 251 sentences (100 written for the test: short, long, accents, ten scripts, emoji, numbers, code, SQL, odd spacing, one word, punctuation alone; 150 lines of this specification; one text of over 1,000 tokens, cut at 512) against sentence-transformers 6.3.0 (transformers 5.26.0, tokenizers 0.23.3, torch 2.15.0 on the CPU) with `normalize_embeddings=True` (st_reference.py, compare.py): the token ids are the same for all 251; f32 vectors: worst cosine 1.000000, 1 - mean cosine 3e-13; int8: worst cosine 0.99914, mean 0.99983. A tiny random BERT checks the encoder against a plain reference (batching, the last-layer shortcut, mean pooling); st_small.json keeps 12 of the reference vectors for the golden test, which runs without Python.
- **Measured** (embed_bench.zyth; `taskset -c 0,1`, `ZYTH_THREADS=2`, a Ryzen-class desktop shared with other builds; 100 short sentences of 12 tokens on average, one at a time after 10 warm-up calls): int8 median 5.8 ms, mean 6.2 ms, p90 9.6 ms; f32 median 9.8 ms. A batch of 100: int8 6.8 ms and f32 4.9 ms per sentence (for long batches the f32 GEMM is faster than the int8 kernels). Peak RSS of the whole program (zyth itself is about 24 MB): int8 147 MB, f32 184 MB; the int8 weights take 46 MB (23 MB of them the f16 word embeddings).
- **Checked, the other families** (2026-12-05; st_families.py, families_check.zyth, token_compare.py; sentence-transformers 6.3.0, transformers 5.26.0, tokenizers 0.23.3, torch 2.15.0, weights run in float32): sentence-transformers/all-distilroberta-v1 (RoBERTa, mean pooling), ibm-granite/granite-embedding-small-english-r2 (ModernBERT, CLS pooling, 8,192 positions), intfloat/multilingual-e5-small (BERT layers with the XLM-RoBERTa Unigram tokenizer) and sentence-transformers/paraphrase-xlm-r-multilingual-v1 (XLM-RoBERTa, mean pooling), on the 251 sentences of sentences.txt and the 44 lines of tokens_hard.txt (full-width text, ligatures, combining marks, ten scripts, emoji sequences, zero-width characters, special tokens written in the text, runs of spaces): token ids equal for every line of every model; f32 worst cosine 1.000000 for all four (1 - mean 2e-13 to 1.5e-12); int8 worst 0.99768 (RoBERTa), 0.99978 (ModernBERT), 0.99980 (e5), 0.99984 (XLM-R). A tiny random ModernBERT (local window smaller than the text) matches a plain reference in f32 and q8. In the browser build (zyth.wasm under Node and the page in headless Chromium, web_embed.zyth): bge-small's 12 saved vectors, worst cosine above 0.99999.
- **Measured, the other families** (2 CPUs as above; one short sentence at a time, median; the machine was shared, so two runs differed by up to 30%): all-distilroberta-v1 (82M parameters, 768 dims) 5.9 to 7.6 ms, 198 MB peak; granite small (47M) 4.6 ms, 221 MB; multilingual-e5-small 3.8 to 5.9 ms, 422 MB (its 250,037-token table is 192 MB of f16); paraphrase-xlm-r-multilingual-v1 (278M) 11 to 16 ms, 590 MB. The word-embedding table is read straight into f16 a few megabytes at a time (before, it passed through f32: XLM-R peaked at 1,700 MB).

**int8 in the browser build (2026-12-22, day-store).** zyth.wasm keeps the encoder's matrices in int8 too (q8_0: 32 codes and one scale a block; activations quantized per token the same way; products summed in i32, with SIMD128 in the SIMD build), so `format: "int8"` is the default there as well and `format: "f32"` keeps f32 weights; the word table is f16. One thread, as before.

### 19.20 A Vector Index (`zyth.vec.index`)

**Requirement (2026-12-04, STATUS item 124, ask Z4).** Vectors as int8 (with a scale) or 1 bit per dimension in a memory-mapped file; add, delete by id, top-k by cosine or dot product with SIMD on the CPU; re-score a given candidate list (ids from FTS5); Matryoshka truncation. 400,000 x 384 at int8 is about 150 MB; top-k over all in under 20 ms, 50 candidates re-scored in under 1 ms. Measure whether a flat scan is enough or HNSW is needed.

**Implemented (2026-12-04).** crates/zyth-interp/src/vec_index.rs.

```zyth
use zyth.vec

use zyth.db.{sqlite}

let m = vec.embedder()
let db = sqlite.open("memories.db")
let ix = vec.index("memories.zvec", dims: 384)        // made when missing, opened when there
for r in db.query("select rowid, text from memories") {
    ix.add(r["rowid"], m.embed(r["text"]))            // an id is a whole number (a SQLite rowid)
}
let question = "what did dad say about the Hayabusa?"
let best = ix.search(m.embed(question), k: 10)        // [{id, score}], best first
let ids = db.query("select rowid from fts where fts match ? limit 50", "hayabusa").map(|r| r["rowid"])
let ranked = ix.rescore(m.embed(question), ids)       // the FTS5 candidates by vector score
```

- `vec.index(path, dims:, kind: "int8" | "bit", metric: "cosine" | "dot", durable: true)`; without a path the index lives in memory (in the browser build every index does: a path there is E0655). An existing file keeps its own dims, kind and metric (giving others is E0655). `ix.add(id, v)` (a list of numbers or a 1-D tensor; an id already there is replaced), `ix.add_many(ids, vs)` (a list of vectors or a 2-D tensor), `ix.delete(id)` (bool), `ix.contains(id)`, `ix.get(id)` (the stored vector as the index holds it, or `None`), `ix.len()`, `ix.ids()`, `ix.flush()` (writes the header and syncs the file; also done when the index is dropped), `ix.compact()` (moves vectors over the places of deleted ones and shrinks the file; gives how many places were freed); properties `dims`, `kind`, `metric`, `path`, `bytes`.
- `ix.search(q, k: 10, dims:)` scans every vector and gives the best `k` as `{id, score}` (equal scores: the lower id first). `ix.rescore(q, ids, dims:)` scores only the ids given (unknown ids are left out, repeats once), best first. `dims: n` uses only the first n dimensions (Matryoshka models; cosine is then computed over those n).
- **int8:** each vector is stored with one scale (its largest magnitude / 127); with `metric: "cosine"` it is normalized first. The query is quantized the same way and the score is the cosine of the two code vectors (the codes' squared lengths are kept per vector) or, for `"dot"`, the product of codes times both scales. **bit:** one sign bit per dimension; `search` scores by agreement, 1 - 2 x Hamming distance / dims (POPCNT); `rescore` on a bit index uses the query's own values against the stored signs (more exact).
- **Kernels:** AVX2 on x86-64 CPUs that have it (signed bytes multiplied by `vpmaddubsw` on |a| and sign-moved b, summed by `vpmaddwd`), POPCNT for bits, NEON on aarch64, plain code elsewhere (`vec.simd()` says which; `ZYTH_VEC_PLAIN=1` forces the plain code, which the golden test also runs). The scan is cut into chunks over the tensor threads (`ZYTH_THREADS`), each keeping its own top k.
- **File (version 2, 2026-12-05):** a 64-byte header (`ZYTHVEC1`, version, kind, metric, dims, record size, 256 records per block, records used, capacity, a generation counted up by every change, a checkpoint counted up by every flush), then blocks of 256 records. A block holds the codes by segment: segment 0 (dimensions 0 to 31 as int8, or 0 to 63 as one 8-byte word of bits) of all 256 records, then segment 1 of all, and so on; then the 256 ids, and for int8 the 256 scales and the 256 squared code lengths. A record takes the same 400 bytes (int8, 384 dims) or 56 bytes (bits) as before. A search over the first n dimensions reads only the first ceil(n / 32) segments of each block, so Matryoshka truncation reads about n / dims of the memory. A deleted record keeps its place with an id that cannot be used; later adds take such places. The file grows by a quarter at a time. Version 1 files (one record after another) are rewritten as version 2 when opened.
- **Several processes and crashes (2026-12-05):** every change takes an exclusive lock on the file (`flock`, on Linux and macOS), every read a shared one; a process that finds a newer generation in the header maps the file again if it changed size and reads the ids again before it goes on (about 5 ms for 400,000). Within one process several tasks may search at once and adds wait for searches. With `durable: true` (the default for a file) every add and delete is first appended to `<path>.wal` (the record's slot, id, codes, scale and length, or the slot of a delete, each with its length and a CRC-32) and synced, then written to the mapped file; `flush()`, closing the index, the end of the program and a log grown past 64 MB (about 150,000 adds of 384 dimensions) sync the mapped file, count a checkpoint and remove the log. Opening a file whose log names its checkpoint replays the log (stopping at the first torn or damaged record), so every add that returned is there after a process is killed or the machine stops; a log of an older checkpoint is already in the file and is removed. `durable: false` keeps no log: what a killed process added stays (the pages are the system's), but a machine that stops can lose the adds since the last flush. On Windows there is no lock between processes (one process per file there).
- **Effects and permissions:** `vec.index` with a path is `files` and needs read and write permission for it.
- **Checked:** unit tests (the SIMD kernels against plain code for many lengths and extremes, and the strided kernels for every tail length; add, search, delete, re-use of places, rescore, Matryoshka scores against a plain computation, reopen, compaction, bits; two handles on one file seeing each other's adds and deletes; a log replayed over the file as the disk held it at the last flush, which brings back 400 adds, a delete and a replacement, and a torn last record left out); tests/app/vec/index.zyth (every call, a file reopened, the mistakes), run with and without AVX2; golden tests (crates/zyth-cli/tests/gap_vec.rs): two writer processes (1,500 adds each) and a reader process (300 searches) on one file at the same time, then all 3,000 vectors there and right and no log left; a writer killed with SIGKILL after 400 reported adds (2 ms apart), then every reported add there with its own vector after the log is replayed.
- **Measured, version 2** (2026-12-05, index_bench.zyth and index_open.zyth, 2 CPUs, the same data): int8 top-10 over all 400,000: median 4.0 ms (3.8 ms in a program that only opened the file), recall@10 98%; the first 64, 128 and 192 dimensions: 2.3, 2.7 and 3.0 ms (in version 1 the first 128 took longer than all 384); bits 2.0 ms (35%), bits top-200 then int8 2.5 ms (87%), 50 candidates re-scored 0.04 ms. Opening the saved file 17 ms (50 ms before: the ids of a block are together). One add at a time with the log: median 1.35 ms (the sync); without (`durable: false`): 0.002 ms; `add_many` of 400,000 into both indexes (10,000 a call, one sync each): 2.1 s.
- **Measured, version 1** (index_bench.zyth; 2 threads as above): 400,000 vectors of 384 dimensions (synthetic: 32 hidden factors plus noise, rows normalized; each query a stored row with noise added, 100 queries): `add_many` of both indexes 1.5 s; the int8 file 160 MB after `compact()` (177 MB while growing), the bit file 24 MB. int8 top-10 over all 400,000: median 6.2 ms (5.5 ms in a program that only opened the saved file and searched, index_open.zyth; peak RSS 209 MB, of which the mapped file is most), recall@10 against exact f32 cosine 98%. Bits (Hamming) top-10: 2.2 ms, recall@10 35%; bits top-200 then the int8 index re-scoring those 200: 2.6 ms, recall@10 88%. Re-scoring 50 candidates: median 0.03 ms. The first 128 dimensions only: 7.0 ms (the scan is bound by memory, and each record's 400 bytes are read whatever the dims). On real sentence vectors (15,400 lines of this repository's documents and comments embedded with bge-small, 200 other lines as queries, 4 threads): recall@10 int8 97%, bits 52%, bits top-200 then int8 re-scoring 95%, the first 192 dimensions 67% (bge-small was not trained for Matryoshka truncation, so `dims:` is for models that were). So a flat scan meets the goal (under 20 ms) at this size and HNSW is not needed; at about 1.2 million vectors on 2 threads a scan would pass 20 ms.

### 19.21 Holographic Reduced Representations and Hopfield Retrieval (`zyth.hrr`)

**Requirement (2026-12-04, STATUS item 125, ask Z5).** On CPU tensors: circular convolution (bind) and correlation (unbind) through a real FFT; phase vectors (FHRR) with bind = add phases, and phases quantized to 3-4 bits with integer maths (qFHRR, arXiv 2604.25939); bundling (sum and normalize); a cleanup memory (nearest stored item); a modern Hopfield retrieval step, softmax(beta X^T q), a few iterations. Checked against NumPy.

**Implemented (2026-12-04).** `use zyth.hrr` (crates/zyth-interp/src/hrr.rs; in every build, the browser's too: it only computes).

```zyth
use zyth.hrr

let s = hrr.space(1024, kind: "qfhrr", bits: 3, seed: 7)   // "hrr" (default), "fhrr", "qfhrr"
let roles = s.random(20)                                    // [20, 1024]
let fillers = s.random(20)
let record = s.bundle(s.bind(roles, fillers))               // 20 pairs in one vector
let clean = s.cleanup()
for i in 0..20 { clean.add(i, fillers[i]) }
print(clean.nearest(s.unbind(record, roles[3])).unwrap().name)   // 3
let net = hrr.hopfield(tensor.randn(100, 256), beta: 8.0)    // patterns: [n, d]
let back = net.retrieve(tensor.randn(256), steps: 3)
```

- `hrr.space(dims, kind:, bits: 3, seed:)` gives a space whose methods take one vector (`[dims]`) or many (`[n, dims]`, row by row; one vector pairs with each row of many), as tensors or lists: `random(n?, seed:)`, `bind(a, b)`, `unbind(c, a)` (a's part taken out of c), `inverse(a)`, `power(a, p)`, `bundle(vs)`, `sim(a, b)` (a float, or a tensor of one per row), `cleanup()`; qFHRR also `quantize(phases)` and `phases(q)`; properties `kind`, `dims`, `bits`, `levels`. Free functions `hrr.bind(a, b)` and `hrr.unbind(c, a)` do HRR's on any tensors.
- **HRR** (Plate): real vectors, random ones drawn from N(0, 1/dims). Bind is circular convolution, `irfft(rfft(a) * rfft(b))`; unbind is circular correlation, `irfft(conj(rfft(a)) * rfft(c))`; inverse is the involution a[-i mod n]; bundle sums and scales to length 1; sim is the cosine; `power(a, p)` multiplies the spectrum's phases by p (the DC and Nyquist bins count as real: angle 0 or pi). The FFT is ours (crates/zyth-interp/src/hrr.rs): radix-2 for powers of two and Bluestein's chirp z-transform for other lengths, in f64, plans cached per length; it was written rather than taken from rustfft because the sizes are small (a 1,024-point transform is microseconds either way), it adds nothing to the binary's dependencies and it runs unchanged in the browser build.
- **FHRR:** a vector is its phases in [-pi, pi) (random ones uniform), standing for unit phasors e^{i theta}. Bind adds phases, unbind subtracts, inverse negates (all wrapped to [-pi, pi)); bundle is the angle of the sum of phasors (0 where the sum is 0); sim is the mean cosine of the phase differences; `power(a, p)` is p times the phase.
- **qFHRR** (S. Snyder, H. Poursiami, M. Parsa, "How Much Precision Does FHRR Need? Hardware-Efficient Vector Symbolic Computing with Quantized Phases", arXiv:2604.25939, 2026, Section III-B): each value is an N-bit phase index q in 0..K-1, K = 2^N (`bits:`, 1 to 16; 3 or 4 keep retrieval within a few per cent of complex FP32 in the paper), standing for 2 pi q / K, held in an i64 tensor. Bind is (a + b) mod K, inverse (-a) mod K, unbind (c - a) mod K, all integer; sim is (1/D) sum C[(a - b) mod K] with the K-entry table C[j] = cos(2 pi j / K) (eq. 9); `power(a, p)` is round(p x centered(a)) mod K with the centered index in [-K/2, K/2) (eq. 10; rounding half to even); `quantize(theta)` is round(K theta / 2 pi) mod K (eq. 6). Bundling (eq. 4 with Pi followed by eq. 6) is done in integers: the summed phasor per dimension in fixed point (cos and sin tables times 2^30), then the bin with the largest projection on it; when bins tie within the rounding (two bins equally near the angle, or a sum of zero), the lowest index wins. qFHRR vectors are u8 tensors (u16 above 8 bits; i64 before 2026-12-05), and a cleanup memory keeps them in one byte a dimension.
- **HyPack** (2026-12-05; `kind: "hypack"`, the paper's section III-B): 2-bit qFHRR (K = 4) stored as two bit planes, Gray-coded: index 0, 1, 2, 3 is (high, low) = (0,0), (0,1), (1,1), (1,0), so that C[(a - b) mod 4] = (s1a s1b + s2a s2b) / 2 for the planes' signs. A vector is a u32 tensor of `s.width` = 2 x ceil(dims / 32) words (the high plane, then the low one; bit i of word i / 32; bits past `dims` are 0). Bind is bitwise logic on 64 dimensions at a time ((a + b) mod 4 written for Gray codes: a0 = ah ^ al, b0 = bh ^ bl, q1 = ah ^ bh ^ (a0 & b0), then high = q1, low = q1 ^ a0 ^ b0), inverse swaps the planes, unbind binds with the inverse, similarity is 1 - (popcount(ah ^ bh) + popcount(al ^ bl)) / dims; bundle and power go through the 2-bit indices (the same rules as qFHRR with K = 4). `s.pack(indices)` and `s.unpack(v)` convert from and to 2-bit indices (u8), `quantize` and `phases` as for qFHRR, `random` draws what a 2-bit qFHRR space with the same seed draws. A cleanup memory keeps HyPack items as their planes (2 bits a dimension) and compares by popcount.
- **Resonator networks** (2026-12-05; Frady, Kent, Olshausen and Sommer, "Resonator Networks", Neural Computation 2020): `s.resonator(codebooks)` (a list of at least two codebooks, each `[m, width]`) gives a network whose `factor(product, steps: 100)` finds one vector from each codebook whose binding is `product`: each factor's estimate starts as its codebook's superposition; in turn (the others' newest estimates first), the others are unbound from the product, the result is compared with every vector of the codebook, and the estimate becomes the codebook's superposition weighted by those similarities, projected back into the space (the angle of each sum of phasors for FHRR, the nearest phase index for qFHRR and HyPack, ties to the lowest, length 1 for HRR), until a sweep changes no estimate (by more than 1e-9 around the circle for FHRR). It gives `{indices, scores, steps, converged}`, the indices those of each codebook's vector most like its final estimate. `r.factors`, `r.sizes`.
- **Cleanup memory:** `s.cleanup()` gives a memory with `add(name, v)` (a name already there is replaced), `nearest(v)` (`Some({name, score})` by the space's similarity, or `None` when empty), `top(v, k)`, `get(name)`, `len()`, `names()`.
- **Modern Hopfield network** (Ramsauer et al., "Hopfield Networks is All You Need", 2020): `hrr.hopfield(patterns, beta: 8.0)` with patterns X as `[n, d]` (or a list of vectors); `net.retrieve(q, steps: 3)` repeats state <- X^T softmax(beta X state), stopping early when the state moves less than 1e-7, and gives the state (`info: true`: `{state, best, weight, steps}`, the pattern with the largest weight); `net.step(q)` is one step; `net.weights(q)` is softmax(beta X q). `beta:` on a call overrides the network's. The products run over the tensor threads.
- Mistakes (a vector of the wrong length, a qFHRR value that is not an index, `bits:` on another kind) are E0656.
- **Checked** against NumPy 2.5.5 (tests/app/vec/hrr_ref.py writes hrr_cases.json, 133 cases; hrr_check.zyth computes each and compares): bind, unbind, inverse, bundle, sim and power for HRR (16, 100 and 128 dimensions, and bind/unbind at 1,000 and 1,024 to use both FFT paths; batches), FHRR and qFHRR (3 and 4 bits; bundles of 2, 3 and 8 vectors, where NumPy computes the same rule from counts and checks that it equals the paper's formula except at exact ties), quantize, and Hopfield retrieval and weights at beta 4, 8 and 30. Every float result is within 2e-6 of NumPy's (results are stored as f32), every qFHRR index equal. Unit tests check the FFT against a plain DFT for 11 lengths and convolution and correlation by their definitions. hrr_api.zyth: key-value memories of 20 and 60 pairs in 1,024 dimensions for each kind, the cleanup memory, a Hopfield network finding pattern 42 of 100 from a noisy copy, and the mistakes.
- **Checked, HyPack and resonators** (2026-12-05; hrr_ref.py, 45 more cases, the first 133 unchanged): HyPack bind, unbind, inverse, sim, bundle (2, 3 and 8 vectors), power, pack and unpack at 16, 100, 128 and 1,000 dimensions equal NumPy's results on the 2-bit indices, packed by NumPy, word for word; NumPy checks that the popcount similarity equals the cosine table. Resonators: the factors and the number of sweeps equal NumPy's (the same iteration written in NumPy) for FHRR, qFHRR (3 bits) and HyPack at 256 dimensions with 3 codebooks of 8, and for two small cases (48 and 64 dimensions, 10 and 12 vectors) where both find the same wrong or right answer. hrr_more.zyth: HyPack agrees with 2-bit qFHRR for every operation, 20 key-value pairs recalled from a HyPack cleanup memory, resonators of every kind factor a product of three at 2,048 dimensions.
- **Measured** (2026-12-05; hrr_bench.zyth and resonator_bench.zyth, 2 CPUs): a cleanup memory of 2,000 vectors of 4,096 dimensions, one `nearest`: FHRR 91 ms (a cosine per value), qFHRR 2 bits 3.2 ms and 4 bits 3.3 ms (a table per value), HyPack 0.14 ms (popcounts), 24 times faster than 2-bit qFHRR; memory 32.8 MB (f32), 8.2 MB (bytes) and 2.0 MB (bit planes). Resonators with 3 codebooks of 20 at 1,024 dimensions, 30 products each: FHRR 30 of 30 factored (9.2 sweeps, 15 ms each), qFHRR 4 bits 29 (4.7 sweeps, 3.5 ms), 3 bits 27 (4.0, 2.9 ms), HyPack 28 (4.0, 2.2 ms): lower precision fails more often, as the paper reports.

**Packed nibbles (2026-12-22, day-store).** A qfhrr space of 1 to 4 bits keeps two phase indices to a byte in its cleanup memory (dimension 2i in the low nibble of byte i, 2i + 1 in the high one): half the memory of one byte each, and scored with one look-up per byte in a 256-entry table of cos(low difference) + cos(high difference) (a difference of nibbles mod 16 is one mod K too). `s.pack(v)` gives those bytes (a u8 tensor of ceil(d / 2), or [n, ceil(d / 2)]) and `s.unpack(b)` the indices back; spaces of 5 bits or more do not pack (E0653), and an unpacked index past K - 1 is refused.

### 19.22 Relative Dates (`time.resolve`, `time.find_dates`)

**Requirement (2026-12-04, STATUS item 127, ask Z7).** "yesterday", "last Tuesday", "two weeks ago", "next month", "on the 3rd" turned into a real date or range with a confidence, or no date, from a reference time and a time zone. English first; tested with a table of phrases and expected dates.

**Implemented (2026-12-04).** In `zyth.time` (crates/zyth-interp/src/reldate.rs, feature `dates`, on in `zyth`). Calendar arithmetic, IANA time zones and DST come from jiff 1.0.3 (the system's zoneinfo; a bundled copy where there is none, as on Windows); the phrases are ours.

```zyth
use zyth.time

let d = time.resolve("last Tuesday", now: "2026-12-03T10:00", zone: "Europe/London")   // now: defaults to now()
match d {
    Some(x) => print("{x.start} ({x.confidence})")             // "2026-12-01 (0.75)": a Tuesday in this week
    None => print("no date")
}
for m in time.find_dates("we met yesterday and meet again next Friday at 3pm", now: now(), zone: "Europe/London") {
    print("{m.text}: {m.start}..{m.end}")
}
```

- `time.resolve(text, now:, zone:, prefer: "past" | "future", week_start: "monday" | "sunday", order: "mdy" | "dmy", lang: "en" | "fr" | "de" | "es")` reads the whole text as one phrase and gives `Some(record)` or `None`. `time.find_dates(text, ...)` finds every phrase in running text, left to right and the longest at each place, each record with `at` and `until` (character offsets). In running text, "sat", "sun", "wed" and "mon" and a month name alone count only when written with a capital ("March", not "march on"); a bare number counts as a year only after "in", "since" and the like.
- `now:` is seconds since 1970 (what `now()` gives; the default), or text: "2026-12-04T02:00Z" or "...+01:00" is an instant, "2026-12-03T10:00" or "2026-12-03" a local time in `zone:`. `zone:` is an IANA name, "UTC" or a fixed offset ("+05:30"); the default is the system's zone. Another is E0657.
- **The record:** `text`, `kind` ("day", "week", "weekend", "month", "year", "quarter", "half", "range", "time", "recurring"), `start` and `end` (inclusive dates, "YYYY-MM-DD"), `date` (`Some(start)` for one day), `from` and `to` (seconds since 1970: the start of `start` in the zone and the start of the day after `end`, so DST days are 23 or 25 hours long; for a time of day, that time and one minute or the part of the day later), `from_iso`, `to_iso` (with the zone's offset), `confidence` (0 to 1), `zone`, `note` (which reading was chosen, for the ambiguous phrases below), `lang`, and for a recurrence `rule` (`Some` RFC 5545 RRULE text such as "FREQ=WEEKLY;INTERVAL=2;BYDAY=TU", else `None`) and `next` (its first 5 dates; `[]` otherwise); a recurrence's `start` is its first date on or after today.
- **Phrases:** today, tonight, now, yesterday, tomorrow, the day before yesterday, the day after tomorrow, last night, earlier/later today; N minutes/hours/days/weeks/fortnights/months/years ago (also "back", "earlier"), in N ..., N ... from now (also "later"), with N a digit, a number word up to sixty ("twenty one"), "a", "an", "a couple of" (2), "a few" (2 to 4, a range), "several" (3 to 7), "half an hour"; N units before/after a date ("two days before Christmas"); weekdays alone and with last, this, next, this past, this coming, the coming, previous, following, WD last/this/next week, WD before last, WD after next; this/last/next week, month, year, weekend, the week/month/year before last and after next, the past week (the last 7 days), earlier/later this week/month/year, the weekend; the beginning (first 10 days), middle (days 11 to 20) and end (last 10 days) of a month, early/mid/late March, the start/end of a year (first or last quarter) and of a week; month names (in March, last March, next March, this March, March 2025); years (in 2024); written dates (March 3, March 3rd, 2025, 3 March 2025, the 3rd of March, Tuesday, March 3, 2026, Dec 25, the 3rd, on the 3rd, 2026-12-01, 12/1/2026, 12/25); since X, until X, from X to Y, between X and Y; Christmas (Eve, Day), New Year's Eve and Day, Halloween, Valentine's Day, Independence Day, the fourth of July, Thanksgiving (the United States': the fourth Thursday of November), Easter (the Gregorian computus), Boxing Day, each also with last/next/this or a year; a time of day after or before a day: at 3pm, 3:30 pm, at 15:00, at noon, at midnight, in the morning (6-12), afternoon (12-18), evening (18-24), night (18 to 6 the next morning). Words such as recently, soon, a while ago give `None`.
- **More phrases (2026-12-05).** Recurrences: every Tuesday, each Monday and Thursday, every Monday, Wednesday and Friday, on Tuesdays, every other week / Tuesday, every second week / Tuesday (taken as every other), every 3 days, every two weeks, every day / week / month / year (on today's weekday, day or date), every weekday (Monday to Friday), every weekend, daily, weekly, fortnightly, biweekly (taken as every two weeks, confidence 0.6: it can mean twice a week), monthly, yearly, annually, every first Monday of the month, every last Friday, the first Monday of every / each month, the 15th of every month, every month on the 1st, every March 3 / every 3rd of March; each with a time ("every Tuesday at 3pm": BYHOUR and BYMINUTE). INTERVAL counts from the first date (weeks from its Monday). The n-th weekday of a month: the first / second / third / fourth / fifth / last Monday of (or in) March, March 2027, the month, this, next or last month; the first or last day, weekday or working day of a month. Quarters and halves: Q3, Q3 2025, in Q2 of 2027, Q1 next year, the third quarter (of 2025, of next year), this / last / next / the previous / the following quarter, the quarter before last or after next, the first or second half of 2026, H1, H2; a quarter or half without a year is the nearest in the `prefer:` direction, this one included; "last quarter" is the calendar quarter before this one ("the last quarter of 2025" is Q4). Clock times: quarter past 3, a quarter to 4 pm, half past six, ten to four, twenty five past 9, five thirty pm (with "at" or am/pm), 7 in the evening, 9 in the morning, 11 at night (7 to 11 at night are evening hours, 12 to 5 small hours), 3 o'clock in the afternoon; "half six" is 6:30, as British English says it (with a note: German "halb sechs" is 5:30); hours 1 to 6 without am/pm are afternoon hours as for "at 3".
- **French, German and Spanish (2026-12-05; `lang:`, crates/zyth-interp/src/reldate_lang.rs).** The words of the text are turned into the English phrase they stand for, each keeping the place of the words it came from (so `find_dates` gives offsets into the original text), and the English grammar reads it with the same choices; patterns cover the forms above in each language (il y a deux semaines, dans un mois, mardi dernier, mardi prochain, la semaine prochaine, le 3 mars 2025, le 1er mars, à 15h30, à 3 heures et quart, quatre heures moins le quart, tous les mardis, un mardi sur deux, le premier lundi de chaque mois, le troisième trimestre 2025, début mars, mi-mars, depuis lundi, jusqu'à vendredi, Noël, Pâques; vor zwei Wochen, in einer Woche, letzten / nächsten / diesen / übernächsten Dienstag, am 3. März 2025, am 5., um 15 Uhr, um 15:30, um halb vier, Viertel nach / vor, heute Morgen, morgen früh, jeden Dienstag, dienstags, alle zwei Wochen, jeden ersten Montag im Monat, der letzte Freitag im Monat, im dritten Quartal, Anfang / Mitte / Ende März, seit Montag, Weihnachten, Silvester; hace dos semanas, dentro de una semana, el martes pasado, el próximo martes, el martes que viene, la semana que viene, el 3 de marzo de 2025, el día 5, a las 3 de la tarde, a las tres y media, las cuatro menos cuarto, al mediodía, anoche, todos los martes, los martes, cada dos semanas, un martes sí y otro no, el primer lunes de cada mes, el último viernes del mes, el tercer trimestre de 2025, a principios / mediados / finales de marzo, desde el lunes, Navidad, Nochevieja). Where the languages differ from English the patterns say so: numeric dates are day first unless `order: "mdy"`; "mardi prochain", "nächsten Dienstag" and "el próximo martes" are the coming Tuesday (English "next Tuesday" is next week's); "halb vier" is 3:30. Unknown words make `resolve` give `None`, as in English.
- **Ambiguous phrases and the choices made** (each also lowers the confidence and fills `note`):
  - A weekday, a month, a day of the month or a date without a year means the nearest one in the `prefer:` direction, today (or this month) included: with `prefer: "past"` (the default, as memories are written about what happened) "Friday" on Thursday 2026-12-03 is 2026-11-27 and "Thursday" is today; "Dec 25" on December 3 is last year's; "the 5th" on the 3rd is last month's. "Feb 29" goes to the nearest leap year; "the 31st" skips months without one.
  - "last Friday" is the most recent Friday before today (on a Friday, a week ago); "this Friday" the next one, today included; "next Friday" the Friday of next week (on a Thursday, eight days later; some people mean tomorrow: "this coming Friday" says that); "this past Friday" and "this coming Friday" are the most recent before and the first after today.
  - Weeks start on Monday (ISO 8601) unless `week_start: "sunday"`; "next Sunday" depends on it.
  - "12/1/2026" is month first (`order: "mdy"`) unless `order: "dmy"`; when both numbers could be a month the confidence is 0.8.
  - "N weeks ago" and longer are exact dates with less confidence (0.85 for weeks, 0.75 months, 0.7 years); months and years are added as calendars do (January 31 plus a month is February 28).
  - "last night" is yesterday from 18:00 to 06:00 today; "at 3" without am/pm is read as 15:00 (hours 1 to 6 as afternoon), with confidence 0.7.
  - A time that does not exist on a DST day (2:30 when clocks jump from 2:00 to 3:00) is the time after the jump (3:30); one that happens twice is the first (jiff's "compatible" rule, as RFC 5545 says).
- **Checked:** tests/app/dates/table.txt, 150 phrases with their reference times, zones and expected dates, ranges or times (table.zyth): every reading above, the same weekday as today, "next Friday" against "this Friday", week starts, month ends, leap days, "the 3rd" when the 3rd has passed, the DST days of New York (2026-03-08, 23 hours; 2026-11-01, 25 hours, with a time that does not exist and one that happens twice) and London, one instant in four zones (another day in Los Angeles than in Tokyo), a fixed offset, phrases with no date, impossible dates. find.zyth: dates found in running text with their places, every field of a record, and the mistakes.
- **Checked (2026-12-05):** table.txt grows to 206 phrases (56 new: 23 recurrences with their rules, first dates and second dates, 8 n-th weekdays, 12 quarters and halves, 13 clock times in words), all as expected; table_fr.txt (60 phrases), table_de.txt (57) and table_es.txt (53), each with recurrences, quarters, times, holidays, ranges and phrases with no date, all as expected (golden `relative_dates_in_french_german_and_spanish`). Not done: other languages; fiscal years (their start differs by country and company); recurrences with an end ("until March", "10 times") and exceptions; French and Spanish number words past cinquante / cincuenta and German compound numbers ("einundzwanzig").

**Recurrence ends, fiscal years, number words (2026-12-22, day-store).** A recurrence may end: "until X", "till X", "through X", "up to X", "ending X" give UNTIL (the last day of X, read ahead: "until Friday" is the coming one; "until" a month or a longer span says in the note that it runs through its last day), "for N days / weeks / months / years" gives UNTIL the day before the same date N units after the first, and "N times" / "for N times" / "N occurrences" gives COUNT (counted from the first date). The result's `rule` carries `;COUNT=n` or `;UNTIL=YYYYMMDD`, `ends` is the last date (or `None`), `count` the count (or `None`), and `next` holds no dates past the end; an end before the first date makes the phrase no date. Fiscal years: "FY2027", "FY 27", "FY2026-27", "fiscal year 2027", "fiscal 2027", "this / next / last / the current / the previous fiscal year", "Q2 FY2027", "Q3 of fiscal 2027", "the second quarter of FY27", "H1 FY2027", "Q1 of this fiscal year", "fiscal Q4" (this fiscal year's), with kinds "fiscal year", "fiscal quarter" and "fiscal half". `fiscal_start:` is the first month (1 to 12; October, the US government's, when not given, and then the confidence is 0.85 and the note says so), `fiscal_name: "end"` (the default: FY2027 ends in 2027) or `"start"`. English counts go up to ninety-nine ("seventy two days ago"). French, German and Spanish number words past 50 and compounds become numbers before the patterns: "soixante et onze", "quatre-vingt-dix-sept", "septante", "nonante" (Belgian and Swiss), "cent vingt"; "einundzwanzig", "dreiundvierzig", "zweihundertfünfzig"; "setenta y cinco", "veintiún", "dieciséis", "ciento treinta y dos" ("las dos y diez" stays a time: "y" joins only a tens word and a unit).

### 19.23 Regular Expressions (`re`)

**Requirement (2026-12-08, round 8, err_analysis P05).** AI models reach for regular expressions (`s.matches(r"^-?\d+$")`, `split(/[^a-z]+/)`, `split(r'\W+')`, `replace_all(r"\D", "")`), and Zyth had none (only `use python.re`). Native ones, with Python's names and syntax.

**Implemented (2026-12-08).** The prelude module `re` (also `use zyth.re`, and `use re` as Python's `import re`; `use python.re as re` still runs Python's own module). crates/zyth-interp/src/re_mod.rs on the `regex` crate 1.13.2 (MIT or Apache-2.0; a finite automaton, so a search takes time in proportion to the text, never exponential time).

```zyth
if let Some(m) = re.search(r"(?P<user>\w+)@(?P<host>[\w.]+)", line) {
    print("{m.group("user")} at {m["host"]}, {m.start()}..{m.end()}")
}
let words = re.split(r"\W+", doc.lower())                  // Python's split, groups kept
let digits = re.sub(r"\D", "", phone)                       // `\1`, `\g<name>` in the replacement, or a function
let dates = re.findall(r"(\d{4})-(\d\d)", text)             // a list of tuples when there are 2+ groups
let p = re.compile(r"^\s*#", re.M | re.I)
```

- **Functions** (Python's, with the same arguments and named arguments): `re.search(p, s, flags)`, `re.match` (at the start), `re.fullmatch` (the whole text) give `Some(match)` or `None`; `re.findall` gives the matches' texts, one group's texts, or tuples of the groups ("" for a group that took no part); `re.finditer` a list of matches; `re.sub(p, repl, s, count:, flags:)` and `re.subn` (with the count); `re.split(p, s, maxsplit:)` with the groups' texts between the pieces (`None` for a group that took no part); `re.escape(s)`; `re.compile(p, flags)` a pattern with the methods `search`, `match`, `fullmatch` (each with `pos`, `endpos`), `findall`, `finditer`, `sub`, `subn`, `split` and the fields `pattern`, `flags`, `groups`, `groupindex`. Flags: `re.I`/`IGNORECASE`, `re.M`/`MULTILINE`, `re.S`/`DOTALL`, `re.X`/`VERBOSE`, `re.A`/`ASCII` (combined with `|`). A pattern compiled once is kept (512 at most), as Python does.
- **A match:** `m.group()`, `m.group(n)`, `m.group("name")`, `m.group(1, 2)` (a tuple), `m[1]`, `m["name"]`, `m.groups(default:)`, `m.groupdict()`, `m.start(g)`, `m.end(g)`, `m.span(g)`, `m.expand(template)`, the fields `string`, `re`, `pos`, `endpos`, `lastindex`, `lastgroup`; a group that took no part is `None`. Positions count characters, as Python's do, not bytes. `if re.match(p, s) { }` and `!re.match(p, s)` test whether there is a match (Python's `if re.match(...)`); `== None` / `!= None` do too.
- **Python's syntax:** groups, `(?P<name>...)`, `(?:...)`, inline flags `(?i)` and `(?i:...)`, classes (`\d`, `\w`, `\s` are Unicode as in Python; ASCII with `re.A`), `[]a]`, `{n,m}`, `{,m}` (`{0,m}`), a `{` that starts no repetition is the character, `\A`, `\Z`, `\b`, lazy repeats, `\uXXXX`, octal `\0`; empty matches as Python 3.7+ finds them (`re.sub("x*", "-", "abxd")` is `-a-b--d-`). Refused with E0662 and the reason, never run another way: look-around (`(?=`, `(?!`, `(?<=`, `(?<!`), backreferences (`\1`, `(?P=name)`), atomic groups, possessive repeats, conditional groups, `\N{...}`, `re.LOCALE`. Different from Python: without `re.M`, `$` matches only at the very end (Python also matches before a final "\n"); a repetition that prefers an empty match (`a??`) can step past a non-empty match at the same place after an empty one.
- **Other languages' spellings with one meaning:** `s.matches(p)` (Java's and Kotlin's String.matches: the whole text matches; Rust's `str::matches` returns an iterator, so `.count()` on it is a type error, not a wrong answer); a JavaScript literal `/body/flags` where a value starts (after `(`, `,`, `=`, `[`, `:`, `=>`, `return`) is `re.js(r"body", "flags")`, and `zyth fmt` writes that call; `s.split(pattern)` with such a pattern or a `re.compile` one splits at its matches; `s.replace(pattern, r)` replaces every match, except that a JavaScript pattern without `g` replaces the first only and takes `$1`, `$<name>`, `$&` in `r`, as JavaScript does; `p.test(s)` and `p.is_match(s)` (JavaScript, Rust) find a match anywhere.
- **Plain text that looks like a pattern:** `split`, `replace` (and `replace_all`, `replaceAll`, `replace_first`) take plain text. Given a raw string with a pattern class in it (`r"\W+"`, `r"\D"`, `r"\s*,"`), the checker gives E0662 with the edit to `re.split(r"\W+", s)` / `re.sub(r"\D", "", s)` (`zyth fix` applies it): Python's `re.split` and Java's `replaceAll` were meant, and the characters themselves are almost never in the text. For them, write a normal string (`"\\W+"`).
- **Checked:** tests/run/stdx8_re.zyth (83 lines, interpreted and `--aot`) prints exactly what tests/stdx8/re_oracle.py prints with Python 3.14 for the same calls (crates/zyth-cli/tests/stdx8.rs reruns the oracle and compares): groups, named groups, positions in non-ASCII text, Unicode `\w` and `\d`, findall with 0, 1 and 2+ groups and with groups that took no part, empty matches in findall, sub and split, `\g<name>` and function replacements, count and maxsplit, every flag, verbose patterns, pos and endpos, escape, `{` as a character, `{,2}`, `[]a]`. stdx8.rs also checks the refusals and their messages, the eval spellings above and that a `/` after a value is still division.

### 19.24 Dates and Times (`zyth.datetime`)

**Requirement (2026-12-08, round 8, err_analysis P04).** Models wrote `use zyth.datetime`, `datetime.parse(s, "YYYY-MM-DD")`, `(b - a).days()`, `time.date(y, m, d)` and `zyth.datetime.from_unix(t)`; Zyth had no date type. A module modelled on Python's `datetime`.

**Implemented (2026-12-08).** crates/zyth-interp/src/datetime.rs (no dependency; the calendar is the proleptic Gregorian one of Python, years 1 to 9999). `datetime` and `time` also work without a `use` (as `json` does), and `use datetime` is Python's `import datetime`.

```zyth
use zyth.datetime.{date, datetime, timedelta, timezone}

let d = date(2024, 2, 29)
print(d + timedelta(days: 1))                                // 2024-03-01
print((date(2024, 12, 25) - d).days)                         // 300
match datetime.strptime("05/01/2024 07:03", "%d/%m/%Y %H:%M") {
    Ok(t) => print(t.strftime("%A %-d %B %Y, %I:%M %p"))      // Friday 5 January 2024, 07:03 AM
    Err(e) => print(e)                                       // time data '...' does not match format '...'
}
let t = datetime.fromtimestamp(784111777, timezone.utc)
print(t.isoformat())                                         // 1994-11-06T08:49:37+00:00
```

- **Types (Python's):** `date(year, month, day)`, `datetime(year, month, day, hour, minute, second, microsecond, tzinfo:)`, `timedelta(days:, seconds:, microseconds:, milliseconds:, minutes:, hours:, weeks:)` (floats rounded to microseconds, half to even), `timezone(timedelta(...), name)` and `timezone.utc` (also `UTC`). Values out of range are E0663 with Python's message ("day 29 must be in range 1..28 for month 2 in year 2023"); an unknown named argument is E0203. The class names work as types (`fn f(d: date) -> timedelta`), not typed further.
- **Fields and methods:** `year`, `month`, `day`, `hour`, `minute`, `second`, `microsecond`, `tzinfo`; `weekday()` (Monday 0), `isoweekday()` (Monday 1), `isocalendar()` (a tuple), `isoformat(sep:, timespec:)`, `strftime(fmt)`, `ctime()`, `date()`, `replace(...)`, `toordinal()`, `timestamp()`, `utcoffset()`, `tzname()`, `astimezone(tz)`; timedelta `days`, `seconds`, `microseconds` (Python's normalized form: only `days` is negative), `total_seconds()`. Class methods: `date.today()`, `datetime.now(tz)`, `utcnow()`, `fromisoformat` (Python 3.11's forms: basic and extended dates, ISO weeks, any one-character separator, fractions, `Z` and offsets), `fromtimestamp(t, tz)`, `utcfromtimestamp`, `fromordinal`, `fromisocalendar`, `strptime`, `combine`, `min`, `max`, `resolution`. `str(d)` and `"{d}"` are Python's `str()`; `"{d:%d/%m/%Y}"` formats as Python's f-strings do.
- **Arithmetic and order:** date or datetime ± timedelta (a date takes the whole days, as Python), date − date and datetime − datetime give a timedelta; timedelta + − (unary too), × a number, ÷ a number or a timedelta; `==`, `<` and the rest, `sorted`, `min`, `max`. An aware and a naive datetime do not mix (Python's TypeError text), a date never equals a datetime. Dates are not map keys (use `d.isoformat()`).
- **strptime and strftime** follow Python on Linux (its _strptime.py and glibc's codes in the C locale): `%Y %y %m %d %e %H %I %p %M %S %f %j %a %A %b %B %z %Z (UTC, GMT) %U %W %w %u %G %V %C %c %x %X %D %F %T %R %%` and the flags `%-d` (no padding), `%_d` (spaces), `%^a` (capitals). strptime gives `Ok(datetime)` or `Err(Python's message)`: whitespace in the format matches any whitespace, letters any case, the whole text must be used ("unconverted data remains: x"). `date.strptime` (Python 3.14) gives a date.
- **Where it differs from Python:** no named time zones (`time.resolve` has those, Section 19.22) and no `time` type (`d.time()` is E0103 with the advice to read the fields); `now()`, `today()`, `fromtimestamp(t)` without a zone and `timestamp()` of a naive datetime use UTC where Python uses the machine's local zone (so the same program gives the same answer everywhere); `%s` is the Unix time of the value as UTC.
- **Other spellings with one meaning:** `datetime.parse(text, fmt)` and `datetime.parse_date(text, fmt)` (a date unless the format has a time in it), `d.format(fmt)` and `datetime.format(d, fmt)`, with a format in `%` codes or in the tokens of moment.js, dayjs, Java and C#: `YYYY`/`yyyy`, `YY`, `MM` (exactly two digits when parsing), `M` (one or two), `MMM`, `MMMM`, `DD`/`dd`, `D`/`d`, `ddd`, `dddd`, `HH`, `H`, `hh`, `h`, `mm`, `m`, `ss`, `s`, `SSS`, `A`, `Z`, `[text]` and `'text'` as written (another letter is an error naming the ones it knows; `dd` is the day of the month as in Java and C#, not moment's weekday); `from_unix(t)` (a UTC datetime); `(b - a).days()` and `d.year()` (the fields called, as Rust's chrono); chrono's `num_days()`, `num_hours()` and the like (whole units toward zero); `d.add_days(n)`; in `zyth.time`: `time.date(y, m, d)`, `time.datetime(...)`, `time.timedelta(...)`, `time.add_days(d, n)`, `time.format(d, fmt)` (either order), `time.strftime`, `time.strptime`. `d.weekday` without a call is E0102: Python's method is Monday 0, a C or JavaScript field is Sunday 0, so the error names `d.weekday()` and `d.isoweekday() % 7` instead of choosing.
- **Checked:** tests/run/stdx8_datetime.zyth (109 lines, interpreted and `--aot`) prints exactly what tests/stdx8/datetime_oracle.py prints with Python 3.14 (TZ=UTC): ISO weeks across year ends, years 1 and 9999, every strftime code above, isoformat timespecs, date and datetime arithmetic across months, leap days and negative differences, timedelta normalization, rounding and printing, comparisons and sorting, 20 strptime cases (12-hour clocks, `%y` at 68/69, `%j`, `%z` with `Z` and colons, `%W %w`, `%G %V %u`, the errors), 16 fromisoformat cases with their errors, fixed offsets, astimezone and Unix times. crates/zyth-cli/tests/stdx8.rs checks the errors and the eval spellings.

### 19.25 Walking Folders, Globs and Searching in Files (`fs.walk`, `fs.glob`, `fs.grep`)

**Requirement (2026-12-11, asked by zythbench, STATUS item 162).** Agents list folders, find files by name, see what changed since a mark and search inside files all the time; zythbench ran `find` and `grep` through bash for each (a shell start, prune lists copied into every call, GNU-only flags).

**Implemented (2026-12-11).** crates/zyth-interp/src/fs_walk.rs, no new dependency.

```zyth
use zyth.fs

for e in fs.walk("src", skip: [".git", "node_modules", "target"], name: "*.go", max: 500) {
    print("{e.path} {e.size} {e.modified} {e.is_dir}")
}
let changed = fs.walk(".", files_only: true, newer_than: ".mark")      // find -newer .mark
let go = fs.glob("src/**/*.go")                                       // ["src/a.go", "src/x/b.go"]
match fs.grep(r"fn (open|close)\(", ["src"], include: ["*.rs"], max: 150) {
    Ok(hits) => for h in hits { print("{h.path}:{h.line}:{h.column}: {h.text}") },
    Err(why) => print(why),                                           // not a regular expression
}
```

- **`fs.walk(root = ".", skip: [".git"], gitignore: true, max_depth:, max:, newer_than:, name:, ignore_case: false, files_only: false, dirs_only: false)`** gives `{path, size, modified, is_dir, is_link}` records (the root itself not included; `modified` in seconds since 1970). Order: each folder's entries sorted by name (bytes), a folder's contents right after it, so `max` stops a walk early with bounded memory; walks without a small `max` read folders on up to 8 threads. `skip` names (or globs of) entries left out with what is under them (find's `-prune`); `max_depth` as find's `-maxdepth` (the root's entries are depth 1); `name` a glob of the entry's name (find's `-name`, `-iname` with `ignore_case`); `newer_than` a time or a file's path (find's `-newer`); `files_only` plain files only (find's `-type f`: no folders, links, sockets); links are not followed.
- **`.gitignore`** as git reads it: the files of the repository's folders above the root, `.git/info/exclude`, each `.gitignore` met on the way, rules matched against paths from their own folder, `!` negation, `dir/` folders only, anchored and unanchored patterns, `**`, the last matching rule of the innermost file deciding, ignored folders not entered. Outside a repository only the `.gitignore` files under the root apply.
- **`fs.glob(pattern, skip:, gitignore:, max:, ignore_case:)`** gives the matching paths as strings, with git's wildmatch rules (`*` and `?` stop at `/`, `**` as a whole part crosses folders, `[a-z]`, `[!x]`), walking from the part of the pattern before its first wildcard.
- **`fs.grep(pattern, roots = ["."], regex: true, fixed: false, word: false, ignore_case: false, include:, skip:, gitignore: true, max:, context: 0)`** gives `Ok([{path, line, column, text}])` (`before` and `after` lists of lines too with `context`), or `Err(why)` when the pattern is not a regular expression (the caller may try it as `fixed: true`). The syntax is zyth.re's (Section 19.23); a match never crosses a line; `word` as `grep -w`; `include` globs of file names (`--include`); a file with a NUL byte in its first 32 KiB is binary and skipped, a NUL later ends that file's search (GNU grep's `-I`); files are searched on up to 8 threads and the first `max` hits in walk order are kept. `column` counts characters from 1.
- **Checked:** tests/app/tools/files.zyth (crates/zyth-cli/tests/app_tools.rs), and by hand against the programs: `fs.walk` gives the same files as `find ROOT \( -name .git -o -name node_modules -o -name target \) -prune -o -type f -print` on 47,697 files of Cargo's registry, the same as `git ls-files -co --exclude-standard` on three repositories (16,185 files; git also lists symbolic links, which `files_only` leaves out); `fs.grep` the same lines as `grep -rnIE`, `grep -rnwIF --include`, `grep -rnIiE` and anchored patterns. **Measured** (registry, 47,697 files, warm): `fs.walk` 34 ms against find's 50 ms (80 ms with `-printf '%s %T@'`, which reads what `fs.walk` gives); `fs.grep` of a regular expression 83 ms against `grep -rnIE`'s 420 ms.

### 19.26 Comparing Texts (`zyth.text`)

**Implemented (2026-12-11, STATUS item 162).** crates/zyth-interp/src/text_diff.rs.

```zyth
use zyth.text
print(text.diff(old, new, old_label: "a/x.txt", new_label: "b/x.txt"))   // what `diff -u --label` prints
for l in text.diff_lines(old, new) { print("{l.kind} {l.old_line} {l.new_line} {l.text}") }
```

- **`text.diff(old, new, context: 3, old_label: "", new_label: "", max_lines:)`** gives the unified diff `diff -u --label OLD --label NEW` prints ("" when the texts are equal; no `---`/`+++` lines when both labels are empty; `max_lines` cuts it as `| head -N` would). Texts may also be lists of lines.
- **`text.diff_lines(old, new)`** gives `[{kind: "same" | "add" | "remove", old_line, new_line, text}]` (line numbers from 1, 0 where the line is not in that text), removals before additions in a run.
- **How:** Myers' O(ND) comparison in linear space (the middle snake from both ends), on the lines left after setting aside those with no equal in the other text and, inside runs of those, the very common ones; the lines both texts start and end with stay out of it except `context` of them; then every run of changes slides up while it can merge with the run above and down while it can merge with the run below, and back to where it lines up with a change in the other text. Where several shortest edits exist (a moved block, repeated lines) this gives the one GNU diff prints. A last line without a newline differs from the same line with one and is marked `\ No newline at end of file`.
- **Checked:** crates/zyth-cli/tests/app_tools.rs `text_diff_matches_gnu_diff`: byte for byte what GNU diffutils 3.x `diff -u` prints on 606 pairs (empty texts, missing final newlines, insertions, deletions, changes, moved blocks of repeated lines) and a 20,000-line file with 21 changed lines, 100 removed and 50 inserted; by hand on 3,600 more generated pairs through a model of the same steps.

### 19.26.1 Fuzzy search over names (`text.index`)

**Requirement (2026-12-22, STATUS item 216, Hyper Radar HR18).** A search box over about 70,000 airports, cities and flight numbers that answers on every key press in a page, in under 10 ms, with typos and half-typed words. `re` matches patterns and `text.diff` compares texts; neither ranks near matches, so this is new.

**Implemented (2026-12-22).** crates/zyth-interp/src/text_search.rs (in every runtime, the light page one too).

```zyth
use zyth.text
let idx = text.index(names, weights: traffic)          // names: str[]; weights: popularity, any scale
for h in idx.search("seatle", limit: 10) { print("{h.text} {h.score:.2f} #{h.index}") }
```

- **`text.index(names, weights:)`** folds each name (lower case, Latin accents dropped: `São` is `sao`, `ß` is `ss`; anything but letters and digits is a space) into words and keeps each distinct word once with the names it is in, the words sorted, and each word's trigrams (with a mark at both ends). `idx.len`, `idx.words` (distinct words). `text.words(s)` gives the folded words.
- **`idx.search(query, limit: 10)`** gives `[{index, text, score}]`, best first. Each query word matches a name's words exactly (1), as their start (prefix boosting, more for the word being typed: the last one, unless the query ends with a space), within a Damerau-Levenshtein distance (adjacent swaps count one) of 1 for words of 3 to 5 letters and 2 above (found through shared trigrams), or within that distance of a longer word's start (`seatl` for `seattle`). A name's score is the mean of its query words' best matches, plus a little for the first word matching its first word, for its weight and for being short; names that miss a query word come after those that have them all. Words of 1 or 2 letters match exactly or as a start; a start shared by more than 4,000 words takes the 4,000 of the heaviest names.
- **Checked** (crates/zyth-cli/tests/text_search.rs, tests/app/text/search.zyth, natively and built with `zyth build --target web` in headless Chromium): on 70,000 invented names (tests/app/text/names.zyth: towns, their airports and fields, flight numbers; 39,514 distinct words) 14 of 14 queries find the name meant first (`seatle`, `chciago`, `ohare`, `o'hare airport`, `los ang`, `sao paulo`, `zurich`, `okla city`, `will rogers`, `sea isl`, `ual1342`, ...); unit tests in text_search.rs. By hand on OurAirports' public-domain airports.csv (86,592 airports as name, town, IATA and ICAO code; weights by size): `seatle` gives Seattle-Tacoma first, `londn` London Gatwick and Heathrow, `chciago ohare` O'Hare, `kjfk` JFK, `okla city` Will Rogers World, `new y` LaGuardia.
- **Measured** (every prefix of 8 queries typed letter by letter, 67 searches, limit 10): natively 0.22 ms a query on average, 0.87 ms at worst, index of 70,000 names 61 ms; in headless Chromium (WebAssembly, one thread) 0.33 ms on average, 1.4 ms at worst, index 69 ms. OurAirports natively: index 147 ms, queries 0.05 to 1.1 ms, a one-letter query (`s`) 2.0 ms.
- **Abbreviations, synonyms, sound-alikes, updates (2026-12-22).** `text.index(names, weights:, synonyms:, abbreviations: true, phonetic: false)`. A built-in list of place-name and aviation abbreviations matches both ways (`intl`/`int` international, `st` saint and street, `ste`, `ft` fort, `mt` mount and mountain, `pt` point and port, `rgnl`/`reg` regional, `muni`/`mun` municipal, `apt`/`arpt`/`aprt` airport, `fld` field, `co`/`cnty` county, `natl`, `metro`, `ctr` center and centre, `hts`, `lk`, `spgs`, `spg`, `jct`, `is`/`isl` island, `ave`, `hwy`, `univ`, `hosp`, `hp` heliport, `afb` air force base, `nas` naval air station): a query word matches the word it stands for exactly (0.95, or 0.84 while it is the word being typed, so `st` typed keeps its own starts first), a phrase through names holding all its words. `synonyms: {"bfi": "boeing field", "sfo": ["san francisco"]}` adds the program's own (both ways) to the built-in list (`abbreviations: false` leaves the list out); `synonyms: false` turns all of it off. `phonetic: true` also matches words that sound alike, by Metaphone key (0.66, between a typo of one letter and of two; words of 3 or more letters a-z): `filadelfia` finds Philadelphia, `sinsinati` Cincinnati. `text.metaphone(text)` gives the keys (each word's, joined by spaces): Lawrence Philips' Metaphone as the jellyfish package (MIT) writes it, the same keys as jellyfish 1.3.0 on all 67,774 distinct words of OurAirports' airport and town names. `idx.add(name, weight:)` adds a name in place and gives its number (the next one; the weight scaled as the first ones were, at most 1), `idx.remove(i)` takes one out (true if it was there; numbers are not reused), `idx.text(i)` gives a name (None when removed); `idx.len` counts the names in it. On OurAirports' 86,592 airports: the index with `phonetic: true` in 147 ms (128 without), 1,000 adds 5 ms; `filadelfia intl` gives Philadelphia International (El Cerrito Airport in the town of Filadelfia without), `mt pleasant rgnl` Mount Pleasant Regional, `sinsinati` Cincinnati/Northern Kentucky (nothing without), queries 0.17 to 0.96 ms.
- **Not done:** scripts other than Latin are matched as they are (no transliteration); phonetic keys are English Metaphone only (no Double Metaphone, no other languages' rules).

### 19.27 Code Outlines (`zyth.code`)

**Requirement (2026-12-11, asked by zythbench).** Coding agents need a file's classes, functions, methods and fields with their lines, and where a name is defined across a folder, without a language server; zythbench ran an embedded Perl script with a regular expression per language.

**Implemented (2026-12-11).** crates/zyth-interp/src/code_outline.rs.

```zyth
use zyth.code
for d in code.outline("src/server.go") { print("{d.kind} {d.name} {d.line}-{d.end_line} in {d.parent}") }
let defs = code.find("handleRequest", ["src", "lib"])        // [{path, kind, name, line, end_line, parent, text}]
let tree = code.outline_dir(["."])                           // [{path, language, items}] (top-level only)
```

- **`code.outline(path_or_text, language: "auto")`** gives `[{kind, name, line, end_line, parent, text}]` in source order (`text`: the first line, trimmed). The language comes from the file's extension, else its first line (`#!/usr/bin/env python3`, `<?php`); a text needs `language:`. Kinds: `class`, `struct`, `interface`, `enum`, `union`, `trait`, `record`, `module`, `namespace`, `function`, `method`, `constructor`, `field`, `property`, `constant`, `variable`, `type`, `macro`, `model`, `annotation`.
- **Zyth** from Zyth's own parser (exact). **Python, Go, Rust, JavaScript, JSX, TypeScript, TSX, Java, C, C++, C#, Ruby, PHP and shell** from a scanner of each language's tokens (its strings, raw strings, template literals, JSX, heredocs, comments, brackets and keywords), so a file that does not compile still has an outline. What it reports per language is what tree-sitter's syntax trees have for top-level and member definitions: Python classes, functions, methods (from their decorators) and class fields; Go functions, methods (with their receiver type), types, struct fields, constants and variables; Rust items with their doc comments and attributes, impl and trait methods, struct fields, associated types; JS/TS functions, classes with methods and fields, top-level `const`/`let`/`var` (functions when an arrow function or function is assigned), interfaces, types, enums; Java and C# types with methods, constructors, fields and (C#) properties, also inside `#if`; C and C++ functions, structs, classes, unions, enums, typedefs, namespaces, members; Ruby classes, modules and methods (`def self.x`, endless defs); PHP classes, interfaces, traits, enums, functions, methods, properties, constants; shell functions.
- **`code.outline_dir(roots, skip:, gitignore:, max:)`** and **`code.find(name, roots, contains: false, max: 500)`** (`contains`: names containing it, ignoring case) walk with `fs.walk`'s rules (default skip: .git, node_modules, target, dist, build, .venv, venv, __pycache__, vendor, .next) and read the files on up to 8 threads; `find` outlines only the files the name appears in. **`code.language(path)`** says which language a file is read as.
- **Checked:** tests/app/tools/code/sample.* (one per language) against tree-sitter-language-pack 2.1.1's trees (code/*.want), and by hand on 184 real files (Python's standard library and Twisted, Go from BitVoice, 25 Rust crates, React/TypeScript apps, npm packages, Android's Java, glibc and libstdc++ headers, Rails, Rack, Sinatra, Laravel, Symfony, Guzzle, .NET runtime and Newtonsoft.Json): of the 5,946 definitions tree-sitter has, 5,922 (99.6%) come out with the same kind, name, first and last line and parent (Python, Java, C#, PHP, JavaScript, TypeScript and shell all of them; Go and Rust 99.9%; C and C++ 99%; Ruby 96%), and 49 definitions more that tree-sitter misses or files under other nodes (mostly in libstdc++'s macro-built headers).

### 19.28 Reading a Git Repository (`zyth.git`)

**Requirement (2026-12-11, asked by zythbench).** zythbench ran `git rev-parse HEAD && git status --porcelain && git diff | sha256sum` at every chat turn only to tell whether anything changed, and over 70 other git commands, each a process.

**Implemented (2026-12-11).** crates/zyth-interp/src/git_read.rs reads the `.git` folder itself (read-only; writing stays with git): the index (versions 2, 3 and 4, extended flags, skip-worktree and assume-unchanged), loose objects, packs (index version 2 with 64-bit offsets, offset and reference deltas, read at the place of each object, so a gigabyte pack is not read whole), loose and packed refs, symbolic refs, linked worktrees (`gitdir:` and `commondir`), alternates, `core.fileMode`, `.gitignore`, `.git/info/exclude` and `core.excludesFile`.

```zyth
use zyth.git
if git.is_repo(".") {
    let h = git.head(".")                                    // {id, branch, detached}
    for s in git.status(".") { print("{s.code} {s.path}") }  // as `git status --porcelain`
    let fp = git.changed_hash(".")                           // equal while nothing changed
    print(git.diff("."))                                     // as `git diff`
    for c in git.log(".", 5) { print("{c.id} {c.author} {c.date} {c.subject}") }
}
```

- **`is_repo(dir)`**, **`root(dir)`** (the working tree's top folder, `Option`), **`head(dir)`** `{id, branch, detached}` (`id` "" before the first commit).
- **`status(dir)`** `[{path, staged, unstaged, untracked, code}]`: `staged` (index against HEAD) and `unstaged` (working tree against the index) are "M", "T" (a link that became a plain file, or back), "A", "D", "U" (unmerged) or ""; `code` the two letters of `git status --porcelain`; tracked changes first, then untracked paths (a folder with nothing tracked in it as `dir/`), each in path order. Files whose size and time match the index are not read; others (and racily clean ones) are hashed as git hashes them.
- **`changed_hash(dir)`** a SHA-1 of HEAD, the status and the contents of every changed and untracked file: equal while `git status` and `git diff` would show the same.
- **`diff(dir, path: "")`** the working tree against the index as `git diff` prints it (headers, `index` lines with 7-digit ids, new/deleted modes, mode changes, binary files, the hunk header's function context); the comparison is `text.diff`'s.
- **`log(dir, n = 10)`** `[{id, author, email, date, time, subject}]`, newest first by commit date as `git log` lists them; `date` as `%aI`.
- **Not done:** rename detection (a renamed file is a deletion and an addition, as `--no-renames` shows it), clean/smudge filters and line-ending conversion, split indexes (an error), SHA-256 repositories, submodules' own state, the combined diff of an unmerged file (left out of `diff`).
- **Checked:** crates/zyth-cli/tests/app_tools.rs `git_reading_matches_git` (tests/app/tools/gitrepos.sh: a fresh repository, one with 9 commits, a branch, a merge and a tag, the same after `gc --aggressive` and `pack-refs` (deltas, packed refs), a dirty one (staged, unstaged, deleted, untracked files and folders, ignored files, a negated rule, a mode change, a link become a plain file, a missing final newline), a detached HEAD, index version 4, a linked worktree, a merge conflict): status, head, log, diff and root the same as git's, 39 of 39, also on macOS; on Windows (Git for Windows' rules: no execute bit, links as plain files) head, log, walk and globs; by hand on zythbench, BitVoice and Zyth's own repository (status, head and the last 50 commits). On Zyth's repository (16,000 files) `head` takes 0.07 ms and `status` 11 ms.

### 19.29 gzip, zlib, deflate and bzip2 (`zyth.gzip`, `zyth.bzip2`)

**Requirement (2026-12-21, STATUS item 199, Hyper Radar HR1).** NOAA's MRMS radar mosaics are `.grib2.gz` files and every record of a NEXRAD Level II volume is a bzip2 stream. A Zyth program must read both natively and in the browser, a record at a time with a fixed amount of memory, with the same results as the zlib and bzip2 reference libraries.

**Implemented (2026-12-21).** crates/zyth-interp/src/compress.rs, in every runtime (the light browser one too; it adds 0.18 MB to zyth-lite.wasm, 4.73 MB to 4.91 MB). Deflate is miniz_oxide 0.9.1 (pure Rust, already used by `zyth.git` and the PNG reader); gzip's framing (RFC 1952: every header field, FHCRC checked, several members one after another as `gzip -d` reads them, zero padding after the end skipped, CRC-32 and length checked) and zlib's (RFC 1950, Adler-32 checked) are Zyth's own code over it, with crc32fast. bzip2 is the `bzip2` crate 0.6.1 (MIT/Apache-2.0) over libbz2-rs-sys 0.2.8, the Trifecta Tech Foundation's pure-Rust port of libbzip2 1.0.8 (the bzip2 licence, BSD-style), so no C code is built for wasm32; it was chosen over the decoder-only `bzip2-rs` because it also compresses and tells exactly how much input a stream used, which reading stream after stream needs.

```zyth
use zyth.gzip
use zyth.bzip2
use grib.{parse}

let msgs = parse(gzip.decompress(tensor.from_file("MRMS_ReflectivityAtLowestAltitude.grib2.gz", dtype: u8))?)?
let z = gzip.compress("text", level: 9, name: "notes.txt")      // gzip; format: "zlib" | "deflate"
let rec = bzip2.decompress(record_bytes)?                       // one NEXRAD LDM record
let d = gzip.decoder()                                          // a piece at a time
for piece in pieces { use_bytes(d.push(piece)?) }
d.finish()?
```

- **Data** is text, a list of bytes or a u8 tensor of one axis. What comes back is a list of bytes, or a u8 tensor when a tensor went in (or `tensor: true`), or text with `text: true`.
- **`gzip.decompress(data, format: "auto", multi: true, limit:)`** gives `Ok(bytes)` or `Err(why)`: `"auto"` tells gzip (1f 8b) from zlib (a valid CMF/FLG pair) by the first bytes; `"gzip"`, `"zlib"`, `"deflate"` (raw, RFC 1951) say which. `"brotli"` and `"zstd"` decompress a whole buffer in those formats where the runtime has the decoder (`zyth run` and the native runtimes with zyth.npm/zyth.zstd; not the browser runtimes, which give an `Err` saying so; 2026-12-22). `multi: false` reads only the first gzip member (bytes after it are an error here; use a decoder to keep them). `limit: n` stops with an `Err` once the output passes n bytes (data made to expand without end). Damaged data, a checksum that does not match, data cut short and bytes after the end are each an `Err` that says which. **`gzip.compress(data, level: 6, format: "gzip", name:, mtime:)`**: levels 0 (stored) to 9; `name:` and `mtime:` go into the gzip header (otherwise none and 0, so output is the same on every run); OS is 255 (unknown).
- **`bzip2.decompress(data, multi: true, limit:)`**: streams one after another are read as `bzip2 -d` reads them (pbzip2's output too). **`bzip2.compress(data, level: 9)`**: block sizes of 100k to 900k (1 to 9), work factor 30 as the command's.
- **Decoders:** `gzip.decoder(format:, multi:, limit:, tensor:, text:)` and `bzip2.decoder(multi:, limit:)` take the data in any pieces: `d.push(piece)` gives `Ok` of what that piece decoded to (only that: memory stays at one piece and the codec's window, 32 KiB for deflate, up to 3.6 MB for a bzip2 block), `d.finish()` gives `Ok` of nothing or `Err` when the data stopped before its end. `d.done` is true where the data so far ends at the end of a member or stream; with `multi: false` the decoder stops there and `d.rest` holds the bytes after it (the next NEXRAD record's size, for instance). `d.read`, `d.written`, `d.members` (gzip) / `d.streams` (bzip2), `d.format`, and gzip's `d.name` (`?str`) and `d.mtime`. A decoder that failed stays failed. **Encoders:** `gzip.encoder(level:, format:, name:, mtime:)` and `bzip2.encoder(level:)`: `e.push(piece)` gives the compressed bytes ready so far, `e.finish()` the rest.
- **Streams (natively):** `gzip.reader(from)`, `gzip.writer(to, level:, format:)`, `gzip.decompress_file(from, to)`, `gzip.compress_file(from, to)` and the same four for bzip2 work as zstd's (Section 19.18): `from` is a path or a `Reader` (`b.reader(key)?` streams an S3 object), `to` a path (written to `.part-<pid>`, renamed when complete) or a `Writer`; the file calls give `{read, written, seconds, to}`. They read 256 KiB at a time.
- **Checksums:** `gzip.crc32(data, start: 0)` (gzip's, PNG's and zip's CRC-32; `start:` continues one) and `gzip.adler32(data)`.
- **Errors and effects:** arguments that make no sense (a level of 12, `format: "lz4"`) are E0669; `compress`, `decompress`, decoders, encoders and checksums compute only, the file and stream calls are `files`.
- **Checked:** crates/zyth-cli/tests/datanet.rs `gzip_and_bzip2_on_real_noaa_files` with tests/app/compress/hr1.zyth on two real NOAA files fetched anonymously over HTTPS (mrms_guam.grib2.gz, 28,196 bytes, from noaa-mrms-pds; nexrad_kbmx_3records, the volume header and first three LDM records of a KBMX Level II volume from unidata-nexrad-level2): every length and CRC-32 is the one Python's zlib and bz2 modules (the C libraries) give (make_reference.py, reference.txt); the gunzipped MRMS file decodes with packages/grib (2000 x 1800 grid, values -999 to 48.5); in 1,000-byte pieces through a decoder, through a Reader and file to file the same; the gzip, zlib and raw deflate Zyth wrote are read by `gzip -d` and by Python, the bzip2 by `bzip2 -t` and Python; a cut-short, a damaged and a non-gzip input and `limit:` give the errors above. `gzip_and_bzip2_in_the_light_webassembly_runtime` builds tests/app/compress/web/hr1web.zyth as an npm package on the light runtime (zyth-lite.wasm, `--no-default-features`) and runs it in Node.js 22: the same lengths and CRCs for both files, and gzip, zlib and raw deflate both ways against Node's zlib, and bzip2 read by Python. Unit tests in compress.rs: every format and level round trip whole and in 1-, 7- and 4,096-byte pieces, gzip members, header fields (FEXTRA, FNAME, FCOMMENT, FHCRC), damage, cut-short data, `limit:`, bzip2 streams one after another.
- **Measured** (this machine, one thread): a CONUS MRMS file (1,807,960 bytes to 1,857,751) gunzips in 8.6 ms file to file and 17 ms into a tensor (the `gzip` command 6 ms); a whole KBMX Level II volume (67 bzip2 records, 2.2 MB to 60.8 MB) in 307 ms from Zyth, at 134 MB peak for the whole program (Python's bz2, the C libbzip2, 232 ms).
- **In a page (checked 2026-12-22):** a page streams a file it fetches the same way: `net.get` with a `Range` header for each piece, pushed into `decoder()` (tests/web/compress/page.zyth: the real MRMS `.grib2.gz` in 16 KiB requests, the NEXRAD records through `multi: false` and `d.rest`), and gives the same bytes in headless Chromium as natively.
- **Not done:** a `Reader` type over a `fetch` body (in the browser the data is decoded with `decoder()` pieces, by range requests or whole); no bzip2 small-memory mode; gzip's `FTEXT` flag is read and ignored.

### 19.30 NEXRAD Level II radar data and radar grids (`packages/nexrad`)

**Requirement (2026-12-21, STATUS items 200 and 201, Hyper Radar HR2 and HR3).** Read the US weather radars' Level II data (whole volumes, old and new formats, and the real-time chunks as they arrive) into tensors, field by field as MetPy or Py-ART read it; and turn one or more radars' sweeps (cones of azimuth x range at a few elevations) into a 3D box of cells, on the GPU with a CPU version giving the same grid, with the beam's height from the Earth's curvature and the 4/3 refraction model and blending where radars overlap.

**Implemented (2026-12-22).** A plain Zyth package, `packages/nexrad` (README there), using `zyth.bzip2`, `zyth.gzip`, `zyth.s3` (anonymous mode), `zyth.gfx` compute passes and the `geo` package (a path dependency). Nothing was added to the engine but one fix found on the way: `json.parse` now reads every float as the nearest double (serde_json's `float_roundtrip`); before, 99.07971860875395 came back one bit off (crates/zyth-interp/src/json.rs `floats_are_the_nearest_double`).

```zyth
use nexrad.{read, realtime}
use nexrad.grid.{box, to_grid_cpu}
use nexrad.gpu.{to_grid, texture}

let v = read("KATX20261221_001245_V06")?                  // also .gz, ARCHIVE2, a cut-short file
let z = v.sweeps[0].moment("REF")?                          // REF VEL SW ZDR PHI RHO CFP ...
let dbz = z.data()                                          // f64 [radials, gates], NaN: no value
var rt = realtime()
for c in chunks { rt.push(c)? }                             // S, I..., E chunks as they arrive
let g = box(47.66, -123.30, nx: 150, ny: 150, nz: 21, dx: 2000.0, dz: 500.0)
let grid = to_grid([v, other], "REF", g, method: "linear")? // f32 [nz, ny, nx]; to_grid_cpu: the same
let vol = texture(grid)                                     // r16f 3D texture for scene3d's Volume
```

- **Files:** the 24-byte volume header (`AR2V00nn.` with the volume number, date, time and site; the old `ARCHIVE2.`), then LDM records (a 4-byte size, negative for the last, and one bzip2 stream each; `records(bytes)` gives them decompressed) or, in old files, uncompressed 2432-byte frames; gzip and whole-file bzip2 are undone first. Messages: 12 bytes of CTM header and the 16-byte message header; 31 and 29 are as long as their header says (and 65535 means the segment fields hold the length), the rest 2432 bytes. Message 31 radials: azimuth, elevation, number, status, spacing, time, the volume block (latitude, longitude, site height, feedhorn height, VCP), the radial block (Nyquist velocity, unambiguous range) and every moment block (`D` and any name; gates, first gate, spacing, 8 or 16 bits, scale, offset, TOVER, SNR threshold). Message 1 radials (before 2008): reflectivity, velocity (0.5 or 1 m/s resolution) and spectrum width with their own gate counts, spacings and first gates. Message 5: the VCP and every cut (angle, waveform, super resolution flags, PRFs and pulse counts, azimuth rate, the six thresholds, the three Doppler sectors). Message 2: RDA status, operability, control, auxiliary power, average transmitter power, reflectivity calibration, data transmission, VCP, build, operational mode, super resolution, alarms and spot blanking. Message 15 (2026-12-22): `v.clutter_map` (`ClutterMap`: `time`, `segments`, `ends[segment][azimuth]` in km and `codes` per range zone: 0 bypass filter, 1 bypass map in control, 2 force filter; `code_at(segment, azimuth, range_km)`); message 13: `v.bypass_map` (`BypassMap`: `time` (None in the old format), `segments`, `azimuths` 360 or 256, `bypass` a u8 tensor `[segment, azimuth, 512]`, 1 where the filter is bypassed); both put together from their segments, also from real-time start chunks. Other messages (18, 3, 32, 29) are counted (`v.messages`) and skipped.
- **Values:** `Moment` keeps the codes as the radar sent them (u16 `[radials, gates]`, padded with 0) with each radial's scale and offset; `data()` is `(code - offset) / scale` in f64, NaN for code 0 (below threshold) and 1 (range folded); `valid()`, `folded()`, `ranges()` (metres), `data32()`. A sweep is a run of radials of one elevation number (a new one also where a radial says it starts an elevation); `sweeps_of(name)` keeps one sweep per angle (the first of split cuts and SAILS repeats). Radials are decoded with tensor gathers on the bytes held as f32 (gathers from u8 tensors copied the tensor: 62 ms each on 60 MB), a record at a time, so no loop runs over gates; each sweep takes its rows from the records it spans.
- **Real time:** `realtime()` gives a `Realtime`; `rt.push(chunk)?` takes the chunks of one volume in order (the S chunk holds the header and the metadata record, so an I chunk first is an `Err`) and gives how many radials came; `rt.volume()` is the volume as far as it has arrived; `rt.done` once a radial says the volume ended. `nexrad.live` (native programs): `fetch_volume(key)`, `newest_volume_key(site, day:)`, `newest_volume(site)` from `unidata-nexrad-level2`; `newest_chunk_volume(site, complete:)`, `chunk_keys`, `fetch_chunks(site, n, after:)` (the chunks since the last one seen) from `unidata-nexrad-level2-chunks`.
- **Gridding** (`nexrad.grid`, no GPU; `nexrad.gpu`, the same arguments): `box(lat, lon, nx:, ny:, nz:, dx:, dy:, dz:, z0:)` is a box of cells on the azimuthal equidistant plane around (lat, lon), heights above sea level. Each column's centre becomes latitude and longitude, and its ground distance s and bearing from each radar are taken on the sphere; with the effective radius kR (k = 4/3) and h the height above the antenna (site + feedhorn), phi = s / kR, x = (kR + h) sin phi, y = h cos phi - 2 kR sin^2(phi / 2) give the slant range sqrt(x^2 + y^2) and the elevation atan2(y, x) the radar sees the cell at (the exact inverse of `geo.beam_height` and `geo.beam_ground_range`; written so that nothing cancels in f32). In the two sweeps around that elevation the value is the nearest gate of the nearest radial (`method: "nearest"`) or bilinear in range and azimuth (`"linear"`; across a gap wider than two radial spacings only the nearer radial), then linear between the elevations; nothing below the lowest or above the highest sweep by more than half a beam width (`beam: 0.95` degrees). Gates without a value are missing: a cell has a value when the samples with one carry `min_weight` (0.5) of the weight. Radars are blended by 1 / (1 + (r / 1 km)^2) (`blend: "distance"`) or the nearest radar's value is taken (`"nearest"`). The GPU version is one compute dispatch a radar (storage buffers: the sweeps' values with radials sorted by azimuth, found by binary search; accumulated sums and weights), read back once; tensors have no `atan2` or `asin`, so the CPU version has its own on f64 tensors (`tatan`, `tatan2`, `tasin`: two angle halvings and 13 terms of the series, within 4e-15 of the scalar functions). `texture(grid, fill: -999.0, format: "r16f")` makes the 3D texture scene3d's `Volume` takes.
- **Checked** (`zyth test` in packages/nexrad, 11 tests, run by crates/zyth-cli/tests/nexrad.rs; the numbers from tests/make_reference.py and make_grid_reference.py): on real NOAA files fetched anonymously over HTTPS (tests/data, 3.9 MB: header, metadata and 360 radials of a KATX and a KLGX volume in rain, a whole KTLX clear-air volume, VCP 35, 12 sweeps, 6,480 radials, a whole 1999 KTLX volume in the old format, 2,569 message 1 radials, and the first four real-time chunks of a KATX volume), every sweep's radial count, elevation number, azimuths and elevations (sums and ends), times, Nyquist velocity and unambiguous range, and every moment's gate count, first gate, spacing, word size, scale and offset, how many gates have a value, their sum, sum of squares, lowest and highest value, and every 1,999th value equal to MetPy 1.7.1's (values exactly; sums to 1e-12), the VCP's cuts and the RDA status too. Chunks pushed one at a time: 0, 120, 120, 120 radials, the same as MetPy on the four joined. With `ZYTH_TEST_NOAA=1` also three whole volumes from `unidata-nexrad-level2` (KATX and KLGX, 20 and 21 sweeps, 10,080 and 11,160 radials, every 19,997th value) and the newest complete real-time volume of KATX, chunk by chunk against the same chunks joined (run 2026-12-22: 67 chunks). Once by hand (target/scratch, not repeatable: the chunks bucket keeps a few days): the 67 chunks of KATX volume 370 pushed one at a time equal MetPy on them joined and on the archived file of the same volume (KATX20261220_002100_V06). Gridding: the beam inverse undoes geo's forward formulas (1e-6 m, 1e-9 degrees, 2 to 460 km, 0.5 to 19.5 degrees); a made-up volume whose gate values are their gate numbers lands where the beam is (8,368 cells: the slant range read back within 8e-6 gates; no value outside the beams); KATX + KLGX against Py-ART 2.3.0's `grid_from_radars` (150 x 150 cells of 2 km, Nearest weighting with its default distance-dependent radius of influence): parts 20,800 cells with a value against Py-ART's 26,950 (its radius of influence reaches further above and below the beam), mean difference -0.09 dBZ and mean absolute difference 0.78 dBZ on the cells both have. tests/gpu_grid.zyth (in builds that draw, run on lavapipe): the GPU's grid against the CPU's for both methods and both blends: no cell with a value in one only, linear within 0.0024 dBZ, nearest within 0.01 dBZ but for 2 to 3 of 20,800 cells (a gate or radial boundary falls the other way in f32); on the whole volumes (231,368 cells) 3 (linear) and 8 (nearest) cells have a value in one only and 5 and 18 differ by more than 0.01 dBZ, mean difference 0.0002 and 0.0003 dBZ.
- **Measured** (this machine; the GPU is lavapipe, Mesa's software Vulkan on the CPU, since WSL gives no access to the RTX here): a whole KATX volume (13.98 MB, 85 records to 68.8 MB, 10,080 radials) read in 0.5 to 0.7 s on this machine's 24 cores (the records are decompressed and decoded by `parallel for`; bzip2 alone 0.3 s, 1.3 s on one core; 2.9 s before `parallel for`), MetPy 2.0 s, Py-ART 2.2 s; 67 real-time chunks pushed in 1.7 s (slowest 64 ms). Both whole volumes, 150 x 150 x 21 cells: CPU linear 1.4 s, nearest 0.9 s; GPU 0.23 s linear, 0.26 s nearest (with the CPU-side sorting and uploads; on lavapipe); Py-ART 26.4 s (Barnes2) and 16.8 s (Nearest). Against Py-ART on the whole volumes: 231,367 cells with a value against 309,354 (Barnes2) and 199,155 (Nearest); on the cells both have, mean difference -0.22 and -0.14 dBZ, mean absolute difference 1.3 and 1.7 dBZ (beam interpolation against Py-ART's weighting of the gates within a radius).
- **Not done:** compressed message 31 (the compression indicator is read, never seen set); message 29 and the clutter maps (13, 15) and adaptation data (18) are skipped; per-radial elevations are averaged per sweep for gridding (Py-ART uses each gate's own); the grid is one box on one plane (no bricked output: scene3d's sparse volumes, item 202, were being built at the same time and were not touched); no browser test of the GPU gridding (the WebGPU code is the same, not run in Chromium here; in a browser `parallel for` runs its passes one after another).
### 19.31 Storm cores, tracks and flight routes (`packages/storm`)

**Requirement (2026-12-22, STATUS items 214 and 215, Hyper Radar HR16 and HR17).** Follow each storm core (the blobs above 50 dBZ of a 3D radar grid) from scan to scan with an id, speed and direction, through splits and merges, on the GPU and the CPU; and tell, for thousands of flights, how close the next hour of each route comes to the storms where they will be.

**Implemented (2026-12-22).** The labelling and distance transform are tensor methods (section 16.2, "components and distances"); the rest is a plain Zyth package, `packages/storm` (README there; `geo` beside it), with `geo.routes` added to packages/geo.

```zyth
use storm.{grid_of, cores, tracker}
use storm.gpu.{label, field}
use storm.route.{points, hazards}
use geo.routes.{ahead}
var tr = tracker(grid_of(box))                          // a nexrad.grid box
tr.update(cores(dbz, g, threshold: 50.0, labels: Some(label(dbz))), t)   // each scan, oldest first
for s in tr.tracks { print("{s.id} {s.speed:.1f} m/s toward {s.heading:.0f}") }
let a = ahead(lat, lon, dest_lat, dest_lon, speed, alt, n: 60, step: 60.0)   // f64 [flights, 60]
let d = field(dbz, g).query(points(g, a), lab, tr.velocities())             // [P, 2] metres, label
```

- **GPU labels** (`storm.gpu.label`, `roots`): three compute passes, union-find after Playne and Hawick (2018): each cell at or above the threshold starts as its own root, joins its earlier neighbours by `atomicMin` on their roots (a larger root always points at a smaller one), then takes its root. A root is its component's first cell in raster order, so numbering roots in order gives the CPU's (SciPy's) labels exactly.
- **Cores and tracks** (`cores`, `tracker`, `Tracker.update`): components with cells, km³, centroid (metres east/north of the grid's centre, height; latitude and longitude), peak, top and box. Each previous core is moved by its track's motion over the time since the last scan, laid over the new labels, and linked to each new core it overlaps by at least `min_overlap` (5%) of the smaller one, or else to the new cores within `max_speed` (40 m/s) times the time of where it should be. Links are taken best first: the first for a track and a core continues the track; another core linked to a continued track splits off (a new track, `split_from`, with the parent's motion); another track linked to a taken core merges (`ended: "merged"`, `merged_into`, and `merged_from` on the other). Motion: the centroid's step over the time, smoothed (`alpha` 0.6), kept through splits and merges; `speed` (m/s), `heading` (degrees toward which it moves), `path`, `predict(dt)`, `velocities()` per label.
- **Distance field and query** (`storm.gpu.field`, `f.query`; on the CPU `storm.route.nearest_cpu` and `near_cpu`): jump flooding with one extra pass of step 1 (log2 of the largest side + 1 passes) gives every cell its nearest cell above the threshold; for each point (x, y, z metres in the grid's frame, t seconds ahead) the query takes the core nearest the point now, moves the point back by that core's motion over t, and gives the distance from there to the nearest core cell's box (0 inside) and that core's label. `hazards(d, a, within:)` gives each flight's first sample within reach.
- **Routes** (`geo.routes`): `distances`, `bearings`, `destinations` and `ahead` (n samples `step` seconds apart along each great circle at its speed, staying at the destination once there) on tensors, the formulas of `geo.distance`, `geo.bearing` and `geo.destination` (equal within 1e-12).
- **Checked:** labels, components and distances against SciPy (section 16.2); tracks of invented storms over six scans (packages/storm/tests/track_test.zyth: two tracks at 15 and 14.1 m/s measured within 1 m/s and 4 degrees, one split, one merge, a storm appearing late, the query inside a core only when the core has moved onto the point, a flight meeting a moving storm at the expected minute); with `ZYTH_TEST_NOAA=1`, KTLX 2013-05-20 20:08:11 and 20:12:29 UTC (the Moore supercell) fetched anonymously and gridded by nexrad.grid: 8 and 6 cores of 20 cells or more, the supercell followed at 9.5 m/s toward 63 degrees (its tornado moved about 10 m/s east-north-east), three merges of small cores. In builds that draw (crates/zyth-cli/tests/storm.rs): GPU labels equal the CPU's on the four fields and on 300 x 300 x 48 cells (lavapipe and the CPU renderer); jump flooding exact for 99.999% of 4.32 million cells, never nearer than exact, at most 362 m over; 15,000 flights x 60 samples against 38 moving cores (bench/flights.zyth): GPU and CPU answers within 1 m for 99.0% of the 900,000 points and within 1.5 km for 99.985% (they differ where a cell has two nearest core cells at the same distance and each side picks another, or, for 0.016%, cores of different motion), the same 3,395 flights entering a core.
- **Measured** (this machine; the GPU is lavapipe, Mesa's software Vulkan on 24 CPU cores, as WSL gives no access to the real GPU): labels of 300 x 300 x 48 cells 21 ms (6) and 38 ms (26) on the CPU, 210-260 ms through the GPU path including upload, read back and numbering; distance field of 400 x 400 x 24 cells 440 ms, query of 900,000 points 48 ms; on the CPU the exact nearest cells 108 ms and the query 120 ms; the 900,000 route samples on tensors 50 ms.
- **Not done:** a real GPU and a browser (not run); an optimal assignment of links (greedy here, TITAN uses one); the query takes the motion of the core nearest the point now; one threshold (no multi-threshold or watershed split of touching cores).


### 19.31 Map data files and aviation weather (`geo.pmtiles`, `geo.elevation`, `geo.gibs`, `geo.shapefile`, `packages/aviation`)

**Requirement (2026-12-21, STATUS items 209 to 212, Hyper Radar HR11 to HR14).** A weather-and-aviation site needs its base map from one static file (PMTiles), elevation tiles for the globe's terrain, satellite pictures with a time dimension, and aviation data: METAR and TAF text, SIGMET/AIRMET and TFR shapes, airspace boundaries (FAA shapefiles), all in Zyth and checked against the reference readers.

**Implemented (2026-12-22).** Plain Zyth modules of packages/geo (no GPU) and a new package packages/aviation (which needs geo beside it in `.zyth/pkg`); two new glue files in scene3d; two small runtime additions: `fs.read_bytes(path, offset:, length:)` reads only that part of a file (fewer bytes at its end), and `media.image(bytes)` decodes a PNG or JPEG from its bytes.

```zyth
use geo.pmtiles.{open}
use geo.elevation.{aws_terrarium}
use geo.gibs.{GOES_EAST_GEOCOLOR, template, latest_served}
use geo.shapefile.{select}
use aviation.metar.{parse}
use aviation.awc.{metars, sigmets}

var pm = open("https://example.org/basemap.pmtiles")?     // or a path: only the ranges needed are read
let layers = pm.vector(14, 8186, 5448)?                     // geo.mvt layers; pm.tile(z, x, y)? gives bytes
var dem = aws_terrarium(cache: ".zyth/dem")
let whitney = dem.height_at(36.578581, -118.291995, 14)?    // 4,412 m (surveyed 4,421)
let goes = template(GOES_EAST_GEOCOLOR, latest_served(GOES_EAST_GEOCOLOR)?)   // {z}/{y}/{x} for url_tiles
let bravo = select("Class_Airspace.shp", |p| p["CLASS"] == "B")?
let m = parse("METAR KJFK 220551Z 32012G18KT 10SM FEW250 05/M08 A3011")?
print(m.flight_category, m.wx.wind_gust_kt, m.ceiling_ft)   // VFR Some(18.0) None
```

- **`geo.pmtiles`** (PMTiles version 3): `open(path_or_url, headers:)` reads the first 16 KiB (header and root directory) in one request; `open_with(read, name:)` takes any `read(offset, length) -> Result<bytes>` (`file_reader`, `url_reader` with `Range` requests, `bytes_reader`). `pm.header` (offsets, counts, `clustered`, `internal_compression`, `tile_compression`, `tile_type` "mvt"/"png"/"jpeg"/"webp"/"avif"/"mlt", zooms, `bounds`, `center`), `pm.entry(z, x, y)`, `pm.tile_raw(z, x, y)` (as stored), `pm.tile(z, x, y)` (uncompressed; `Ok(None)` where there is no tile), `pm.vector(z, x, y)`, `pm.metadata()`, `pm.entries()` (every run, leaves followed), `pm.requests`. Leaf directories up to 3 deep; the last `max_directories` (64) are kept. `zxy_to_tileid`/`tileid_to_zxy` (Hilbert ids), `parse_header`, `parse_directory`, `directory_bytes`, `find_entry`. `build(tiles, tile_type:, compression: "gzip", metadata:, bounds:, center:)` writes an archive (identical tiles once, runs of consecutive ids, leaf directories when the root does not fit, gzip directories and metadata). gzip and uncompressed archives are read, and natively also brotli and zstd ones (2026-12-22, STATUS item 209: through `gzip.decompress(format: "brotli" | "zstd")`; the browser runtimes have neither decoder and give an `Err` that says so); writing is gzip or none. `scene3d.pmtiles_tiles.pmtiles_tiles(path_or_url)` is a globe `TileSource` for raster archives (also as terrain through `elevation(...)`); each load opens its own reader on the header and root read once.
- **`geo.elevation`**: `heights(picture, encoding: "terrarium" | "terrain-rgb")` (bytes, `media.image` or a `[H, W, 3|4]` tensor of 0..255) gives an f64 `[H, W]` tensor in metres (Terrarium `R*256 + G + B/256 - 32768`, Terrain-RGB `(R*65536 + G*256 + B)*0.1 - 10000`); `terrarium(h)`, `terrain_rgb(h)` the other way. `ElevationTiles` from `url_elevation(template, encoding:, cache:, headers:)`, `aws_terrarium(cache:)` (`TERRARIUM_URL`, the AWS open data bucket elevation-tiles-prod, zooms 0 to 15, no account), `file_elevation(template)` and `pmtiles_elevation(pm)`: `tile(z, x, y)` (a `HeightTile` with `sample(u, v)`, `at(row, col)`, `range()`), `height_at(lat, lon, z)` (bilinear between pixel centres, as the globe's terrain samples), `profile(lat1, lon1, lat2, lon2, n:, z:)`; the last `keep` (64) tiles are kept. scene3d's globe already reads both encodings (item 45): `elevation(url_tiles(TERRARIUM_URL), encoding: "terrarium")`.
- **`geo.gibs`** (NASA GIBS WMTS, Web Mercator): `Layer { id, matrix_set, max_zoom, format, timed, step_minutes }` and constants `GOES_EAST_GEOCOLOR`, `GOES_WEST_GEOCOLOR`, `GOES_EAST_IR`/`GOES_WEST_IR` (band 13), `GOES_EAST_VISIBLE`/`GOES_WEST_VISIBLE` (band 2), `GOES_EAST_AIR_MASS`/`GOES_WEST_AIR_MASS`, `GOES_EAST_DUST`, `GOES_EAST_FIRE`; `template(layer, time)` (with `{z}/{y}/{x}`), `tile_url(layer, time, tile)`, `snap(layer, time)`, `parse_time`, `format_time`, `period_seconds`, `expand_domain`, `domain_of`, `times(layer, start, end)` (GIBS's domains service), `latest(layer)` and `latest_served(layer, probe:)` (the newest time whose probe tile answers 200: GIBS lists new times before all their tiles are there). `scene3d.gibs_tiles.gibs_tiles(layer, time, cache:)`; in a page `page_tiles(template(...))` (GIBS sends `Access-Control-Allow-Origin: *`).
- **`geo.shapefile`**: `read(path, encoding:)` (`.shp` with `.dbf`, encoding from `encoding:`, else the `.cpg`, else Latin-1) gives `Feature`s as GeoJSON does: Point, MultiPoint, PolyLine, Polygon and their Z and M forms (`[x, y, z, m]`; M left out when all "no data"); polygon rings grouped by winding (clockwise outer, counter-clockwise holes, each hole with the smallest outer ring holding it; `group_rings`). `read_record(path, i)` and `select(path, keep)` read records through the `.shx` index with ranged reads; `header`, `count`, `fields`, `projection` (`.prj` text); `parse_shp`, `parse_shx`, `parse_dbf` on bytes (C text, N/F numbers as i64 or f64 or None, L as bool or None, D as "YYYY-MM-DD" or None; deleted rows are empty maps). MultiPatch is refused.
- **`aviation.metar`**: `parse(text)` gives a `Metar` (`kind`, `station`, `day`/`hour`/`minute`, `auto`, `corrected`, `nil`, `wx`: `Conditions` with `wind_dir` (None when VRB), `wind_variable`, `wind_speed_kt`, `wind_gust_kt` (m/s and km/h converted), `wind_from`/`wind_to`, `visibility_sm`, `visibility_m`, `visibility_more`/`visibility_less`, `cavok`, `weather` (`Weather`: intensity, descriptor, phenomena), `clouds` (`Cloud`: cover, `base_ft`, kind CB/TCU), `vertical_visibility_ft`, `unparsed`; `rvr`, `recent`, `temp_c`/`dewpoint_c` (the remarks' T group when there), `altimeter_hpa`/`altimeter_inhg`, `sea_level_hpa`, `trend`, `remarks`, `rmk`, `ceiling_ft`, `flight_category`). `m.rmk` (`Remarks`, also `remarks(text, hour:, minute:)` on its own, 2026-12-22) decodes the US coded remarks of FMH-1: `station_type` AO1/AO2, peak wind (`peak_wind_dir`, `peak_wind_kt`, `peak_wind_hour`, `peak_wind_minute`), wind shift (`wind_shift_hour`/`_minute`, `frontal_passage` for FROPA), the 6- and 24-hour maximum and minimum temperatures (1, 2 and 4 groups), the 3-hour pressure tendency (5appp: `pressure_tendency`, signed `pressure_change_hpa`), PRESRR/PRESFR, precipitation in inches (`precip_1h_in` from P, `precip_3h_in` or `precip_6h_in` from 6RRRR by the report's hour rounded, 00/06/12/18 UTC being 6 hours, `precip_24h_in` from 7; 0.0 for a trace, None for `////`), `snow_depth_in` (4/sss), `snow_water_in` (933RRR), `sunshine_minutes` (98mmm), `maintenance` ($), `missing` sensors (PWINO, TSNO, FZRANO, PNO, RVRNO, VISNO, CHINO, SLPNO) and `unparsed` for the rest; a time given as minutes only takes the report's hour, or the hour before when its minute is later than the report's. Checked against python-metar 2.0.2 (BSD) on 1,924 real US METARs of 2026-12-22 23:00 to 00:10 UTC from aviationweather.gov: every decoded group the same on all (149 peak winds, 26 wind shifts, 810 six-hour temperature pairs, 19 24-hour pairs, 261 hourly and 241 six-hour precipitation amounts, 4 snow depths). `category(ceiling_ft, visibility_sm)`: LIFR below 500 ft or 1 SM, IFR below 1,000 ft or 3 SM, MVFR to 3,000 ft or 5 SM inclusive, else VFR. **`aviation.taf`**: `parse(text)` gives a `Taf` (`station`, `amended`, `corrected`, `cancelled`, issue and validity times, `periods`: `Period` with `change` ("", FM, BECMG, TEMPO, PROB, PROB TEMPO, PROB BECMG), `probability`, from/to times (an FM period ends at the next FM), `wx` (the same `Conditions`, plus wind shear `shear_ft`/`shear_dir`/`shear_kt` and `no_weather` for NSW), `ceiling_ft`, `category`, `text`), `temps` (TX/TN), `remarks`). A change group's `wx` holds only what it changes (aviationweather.gov's JSON decoding gives the same: its TEMPO and PROB records have no wind when the group gives none, checked 2026-12-22); `full` (2026-12-22) is the weather in force during the period, with `full_ceiling_ft` and `full_category`: the prevailing conditions (the base or last FM forecast with every BECMG before applied for good) with the group's elements replacing theirs, by WMO No. 306 FM 51: wind with gusts and varying directions, visibility, weather (NSW ends it), clouds and vertical visibility, CAVOK (no weather or clouds), wind shear; TEMPO and PROB do not change what prevails, FM starts afresh; `taf.carried(before, change)` is the rule on its own. **`aviation.awc`**: `metars(ids:, bbox:, hours:, agent:)` and `tafs(...)` give `(parsed, AWC's JSON record)` pairs; `sigmets()`, `international_sigmets()`, `gairmets(product:)` and `tfrs()` give geo.geojson features; `agent:` is the User-Agent both services ask for.
- **Checked** (crates/zyth-cli/tests/geodata.rs, the packages' tests, make_pmtiles.py, make_elevation.py and make_shapefile.py): the `pmtiles` Python package 3.8 on three invented archives it wrote (with leaf directories) and on one written by `build`; Pillow and NumPy on Terrarium and Terrain-RGB pictures; pyshp 3.2 on five invented shapefiles; invented METARs and TAFs; the clients against `net.fake`. Live with `ZYTH_TEST_GEODATA=1` (run 2026-12-22): three public Protomaps archives over HTTPS (one of 30.5 GB with leaf directories) as the Python package reads them; AWS Terrarium tiles as Pillow decodes them and summit heights within 1.5% of the surveyed ones; GOES-East and GOES-West tiles from GIBS; 759 METARs whose flight category is aviationweather.gov's own on 747 of 747 and 612 TAFs period for period; and with `ZYTH_NASR_SHP` the FAA's 302 MB Class_Airspace shapefile: its 422 Class B records as pyshp reads them, in 4.0 s.
- **Since 2026-12-22 (night-weak):** PMTiles in a web page (pages have `net.get` through the browser's fetch, Section 19.2 "In a page"; crates/zyth-cli/tests/web_fetch.rs); TFRs live: the FAA's Akamai front refused a TLS 1.3 hello that names no ALPN protocol (403 "Access Denied", whatever the headers), and Zyth's HTTPS clients (`net.get` and the rest, downloads, S3) now offer `http/1.1` as curl and browsers do; 44 of 44 TFRs in force read on 2026-12-22.
- **Not done:** brotli/zstd PMTiles; Mapbox's own Terrain-RGB tiles (need a token); a netCDF4/HDF5 reader for GOES ABI files (GIBS pictures are used instead); OpenAIP (needs a key).

## 20. The Flagship Demos

### 20.1 Train a GPT in ~12 Lines

```zyth
use zyth.nn.Transformer
use zyth.data.text
use zyth.optim.AdamW

let tok   = text.tokenizer("gpt2")
let data  = text.stream("tinyshakespeare.txt", tokenizer: tok, context: 256).batch(32)
let model = Transformer(layers: 6, heads: 6, dim: 384, vocab: tok.vocab_size, context: 256) on gpu
let opt   = AdamW(model.params, lr: 3e-4)

for (step, batch) in data.take(5000).enumerate() {
    let loss = model(batch.x) |> cross_entropy(batch.y)
    opt.step(grad(loss, wrt: model.params))
    if step % 500 == 0 { print("step {step}: loss {loss:.3f}") }
}
model.save("tiny-gpt.zyth.model")
```

Twelve lines of logic plus three imports. This trains a GPT with ~10M parameters in its transformer blocks (~49M in total, most of them in the 50,257-token embedding and output layers); how long it takes depends on the GPU.

### 20.2 Run It in the Browser

```zyth
@target(web)
use zyth.web.{dom}
use zyth.nn.Transformer
use zyth.data.text

let tok   = text.tokenizer("gpt2")
let model = Transformer.load("tiny-gpt.zyth.model")?      // runs on WebGPU

dom.on("#go", "click") { _ ->
    let prompt = dom.value("#prompt")
    dom.set_text("#output", model.generate(tok.encode(prompt), max_tokens: 200) |> tok.decode)
}
```

```bash
$ zyth build --target web chat.zyth && npx serve dist
```

Training on a server and running in the browser use the same model definition and the same file format.

---

### 20.2.1 Shareable links (`zyth.web.url`)

**Requirement (2026-12-22, STATUS item 217, Hyper Radar HR19).** A page built with `zyth build --target web` keeps what it shows (camera, time, selected flight) in its address, so a link opens the same view; writing it must not reload the page, and the back and forward buttons must step through views. `zyth.web.dom` had no access to the address or the history.

**Implemented (2026-12-22).** crates/zyth-interp/src/web_url.rs, one loader import (`env.zyth_url`: the address, `history.pushState`, `replaceState`, `history.go`, and `popstate`/`hashchange` listeners; the playground, npm and edge hosts have stubs).

```zyth
use zyth.web.{url}
let v = url.params()                                   // {"cam": "47.6,-122.3,9000", "t": "..."}
let flight = url.hash().get("flight") ?? "none"        // #flight=UAL1271
url.push({"cam": "47.6,-120.8,9000"}, merge: true)    // a new history entry, no reload
url.replace({"t": "2026-12-22T02:00Z"}, merge: true)  // the same entry changed
url.push(hash: {"flight": "UAL1271"})                  // or hash: "" to drop it
url.on_change { e -> redraw(url.params()) }            // back, forward, hash changes
```

- **Reading:** `url.location()` gives `{href, origin, path, query, hash, fragment}` (query and hash as maps of text, `fragment` the hash as text); `url.href()`, `url.params()` (the query), `url.hash()` (the hash read as `a=1&b=2`).
- **Writing:** `url.push(query, hash:, path:, merge: false)` adds a history entry (`pushState`), `url.replace(...)` changes the current one (`replaceState`); each gives the new address. A part not given stays; a map replaces that part, or with `merge: true` changes only the keys it names (a `None` value removes a key); text is taken as written (`hash: ""` drops the hash). Values are written as text with `application/x-www-form-urlencoded` escapes (space as `+`), leaving `,`, `:` and `/` readable. `url.push` of the address already there adds nothing. `url.encode(map)` and `url.decode(text)` (also of a whole address) are the same rules on their own.
- **History:** `url.on_change { e -> ... }` runs on the back and forward buttons, `history.go`, links to another hash, with `e.type` `"popstate"` or `"hashchange"` and `e.value` the new address (a step that fires both runs it once); handlers run one at a time after the program's start, as `dom.on` handlers do. `url.back()`, `url.forward()`, `url.go(n)`.
- **State and title (2026-12-22):** `push` and `replace` take `state:` (any value JSON can hold: maps, lists, text, numbers, bools, None) kept with that history entry (`history.state`, as `{zyth: json}` so states written by other code are left alone) and `title:` (the page's `document.title`, which browsers show in the history list; a newline becomes a space). `url.state()` gives the state of the entry now shown (in an `on_change` handler the one just arrived at; None for an entry without one or a fresh load), `url.title()` the page's title. A push without `state:` gives the new entry none; a replace without it keeps the entry's own; a push to the address already there changes the current entry's state and title instead of adding one.
- **Outside a page** (natively, tests) the same calls work on a history kept in memory, starting at `ZYTH_PAGE_URL` (default `http://localhost/`); `back`/`forward`/`go` move in it and run the `on_change` handlers at once, so a program's link code can be tested without a browser.
- **Checked:** crates/zyth-cli/tests/web_url.rs: natively (tests/app/web/url.zyth: push, merge, replace, a removed key, a new path, back, forward, a push from the middle dropping the entries after it, the handlers' events, encoding); in headless Chromium (tests/web/url: page.zyth with its own index.html, driven by drive.mjs over the DevTools protocol): a link with camera, time and flight is read on load; pan, pan, a later time (replace), picking a flight (hash) each change the address without a reload (a mark set in the page stays) and add three history entries; back, back, forward and dropping the flight give the right views through `popstate`; the address left at the end, opened in a new load, shows the same view; a bare address gives the defaults. Since 2026-12-22 the page also keeps a state and a title on its replace step and shows them again after back and forward, and the same transcript comes from Firefox through Playwright (tests/web/url/drive_pw.mjs; WebKit there when its system libraries are present).
- **Not done:** not run in Safari itself (Playwright's WebKit needs system libraries this machine lacks); `zyth.web.browser` (the JavaScript-compiled pages of section 14.5) has its own router and was not changed.

## 21. Tooling & CLI

| Command | Purpose |
|---|---|
| `zyth run file.zyth` | Run a script (records an experiment run — Section 17.5) |
| `zyth run --nan-check` | Stop at the first operation that produces NaN/Inf |
| `zyth repl` | Interactive REPL |
| `zyth build [--release] [--target t]` | Build a native binary, web bundle, Python wheel, or npm package |
| `zyth check [--json]` | Type and shape check; `--json` for tools and AI agents |
| `zyth explain <code>` | Explain an error code |
| `zyth test` / `zyth bench` | Run `@test` / `@bench` functions; `--affected`, `--jobs N`, `--mutate` (Section 17.3) |
| `zyth edit FILE --replace fn NAME` | Change one function (also `--add`, `--remove`, `--rename`), checked before it is written (Section 16.2.1) |
| `zyth run --deny net --write-only DIR` | Run limits from the command line, also for `zyth test` (Section 15.6) |
| `zyth profile` | Per-op CPU/GPU timing and memory timeline |
| `zyth runs [show\|compare\|ui]` | Browse and compare experiment runs |
| `zyth fmt` / `zyth lint` | Format / lint (lint reports every `danger` and `ffi` site) |
| `zyth add git:<repo>` / `npm:<pkg>` / `py:<pkg>` | Add a dependency (checks the name exists, shows what it can do and the permissions it needs) |
| `zyth install` / `zyth update` | Install what zyth.lock pins / move to newer versions, showing new permissions |
| `zyth vet <pkg>` | Does a package exist; is it new or rarely used |
| `zyth api` / `zyth bump` / `zyth publish` | A package's API; the version its changes need; tag a release |
| `zyth audit` | Check dependencies against vulnerability advisories |
| `zyth types status` | Show type-definition coverage for every Python/npm dependency |
| `zyth migrate` | Apply automatic fixes for breaking changes / edition upgrades |
| `zyth share` | Publish a web build to `<name>.zyth.io` |
| `zyth notebook` | Local notebook server |
| `zyth lsp` | Language server for editors (inline shape hints) |
| `zyth mcp` | MCP server for AI agents |
| `zyth doc [--llm]` | Generate docs from `///` comments; `--llm` for a compact LLM reference |

Error messages are a feature: every error has a code, points at the source, explains where shapes came from, and suggests a fix (Sections 6.6 and 16.1).

### 21.1 `zyth share`

```bash
$ zyth login
$ zyth share chat.zyth
  built web target (2.1 MB + model 38 MB)
  published: https://yourname-chat.zyth.io  (unlisted — add --public to list it)
```

- Shares are static web builds: the model runs in the visitor's browser, so there is no server to secure or pay for per request.
- Unlisted by default. Size limits and abuse policy apply (to be defined before launch).

---

## 22. Implementation Roadmap

Milestones are ordered so each one produces something demoable. Durations are rough estimates for a solo developer and will change. The status of each milestone, and which parts of the implementation it lives in, is in `docs/STATUS.md`; decisions on what was dropped or changed are in `docs/DECISIONS.md`.

| Milestone | Deliverable | Pillar unlocked | Rough effort |
|---|---|---|---|
| **M1 — Core interpreter** | Lexer, parser, type checker (no tensors), tree-walking interpreter, REPL, `zyth run`, `zyth check --json`, incremental checking, `go`/`scope`/channels | — | 2–3 months |
| **M2 — Tensors + shape checking** | CPU tensor runtime, static/symbolic/runtime dims, E04xx diagnostics with provenance, LSP inline shape hints | Headline feature | 2–3 months |
| **M3 — Autodiff + `zyth.nn`** | Tape autodiff, Linear/Transformer, AdamW, MNIST and tiny-GPT on CPU, `assert_close`, `gradcheck`, `--nan-check` | 12-line GPT (CPU) | 2–3 months |
| **M4 — Browser** | Interpreter + runtime compiled to Wasm; web playground; `zyth build --target web`; browser model cache and variant selection; `zyth share` | Runs in browsers | 1–2 months |
| **M5 — GPU** | `wgpu` backend for core ops, native and WebGPU; lazy graph capture and element-wise fusion; `zyth profile` with suggestions | GPT on GPU, in browser | 3–4 months |
| **M6 — Single binary + C FFI** | `zyth build` produces one executable; `extern "C"`; `zyth mcp` | Native programs | 1–2 months |
| **M7 — Python both ways + model I/O** | PyO3 bridge, managed Python environments (uv), `.zyi` type definitions + first-party numpy/pandas/torch definitions, `--target python` wheels, safetensors/GGUF/ONNX import and export, `hub.load` | Python libraries | 2–3 months |
| **M8 — npm both ways + permissions** | Pure-JS packages (web + embedded QuickJS), TypeScript declarations → types, `zyth-types` registry, `--target npm`, permission system, lockfile, `zyth audit` | npm libraries | 3–4 months |
| **M9 — Training library + experiments** | `zyth.train`: checkpointing, LoRA, SFT, DPO, GRPO; experiment tracking (`zyth runs`) with dataset hashing | — | 2–3 months |
| **M10 — AOT compiler** | LLVM or Cranelift backend replacing bytecode in native builds | Faster native code | 4–6 months |
| **M11 — Mobile** | iOS and Android targets via `wgpu` (Metal / Vulkan) | On-device AI on phones | 2–3 months |
| **M12 — NPU inference** | `npu` device for inference: WebNN in browsers (once enabled by default), Core ML and Windows ML natively | Laptop/phone NPUs | 2–3 months |
| **M13 — Node compatibility** | Node built-ins (`fs`, `net`, `http`, `Buffer`, `process`, `stream`) for the native target, so packages like Express run | Full npm (native) | 4–6 months for the common APIs |

Realistic total to all four pillars (M1–M8): roughly 1.5–2 years solo. Speed claims wait until there are benchmarks against PyTorch. The stability policy (Section 18) applies from the first public release.

---

## 23. Out of Scope for v0.1

Kept in `ZYTH-STRATEGY.md`; may return in v2 if there is demand.

| Feature | Status |
|---|---|
| ZythScript transpiler layer | Cut — Zyth's syntax already fills that role |
| Separate `matrix`/`vector`/`graph` types | Cut — aliases of `tensor` |
| `chain`, `mesh`, `events` keywords | Cut — library patterns on channels and `zyth.net` |
| `pretrain`/`sft`/`align`/`serve`/`rag`/`agent`/`data` keywords | Moved to the standard library |
| Effect system | Partly done: optional `uses` clauses on functions, checked (Section 11.4), and package permissions checked against the effects of package code (Section 15.3); anything beyond that is deferred to v2 |
| Fully inferred lifetimes | Done (Section 9.1): inferred from function bodies; annotations only on signatures without a body |
| GPU kernel generation from arbitrary loops / general kernel fusion | Deferred to v2 (v0.1 fuses element-wise chains via lazy graph capture — Section 3; GPU code is written by hand with `kernel fn`, Section 6.10) |
| NPU training | Not planned; NPUs are inference-only (M12) |
| CUDA/ROCm native code generation | CUDA C generated for `kernel fn` (Section 6.10); ROCm deferred |
| npm packages needing Node.js built-ins (native target) | Done: the Node compatibility layer (M13), or the computer's own Node.js (Section 14.3) |
| `federation` as a language construct | Cut (2026-10-25): federated learning becomes a `zyth.dist` library (docs/DECISIONS.md, after the roadmap) |
| Formal proofs | Cut — contracts are runtime checks |
| Bundled generative models (image, video, music) | Use `hub.load` with open models |

---

## 24. Decisions and Open Questions

Decided in October 2026, each after looking at what comparable projects do:

1. **Braces, not indentation.** Indentation errors are one of the three error classes LlmFix (arXiv 2409.00676) had to repair in LLM-written Python, and models handle code without layout as well as with it (arXiv 2508.13666). Braces keep a program's structure in its tokens. Revisit only if user tests show a real problem.
2. **Number defaults:** integer literals are `i64`, float literals `f64`, tensor elements `f32` (Section 5.1). Mojo, Julia and Python use 64-bit floats for scalars; PyTorch and JAX use 32-bit floats for tensors to save memory and time. This is what the interpreter already did.
3. **Embedded JS engine: QuickJS** (through `rquickjs`), already used for npm. Boa passes about 90-96% of test262 against QuickJS's about 97% of the tests it runs, and Boa has had only patch releases since 0.21 (October 2025).
4. **Model files: plain safetensors.** A `.zyth.model` is a safetensors file whose Zyth configuration is stored as strings in the format's reserved `__metadata__` field (the same place Stability's ModelSpec and Kohya put theirs), so any safetensors reader opens it. No extra Zyth header.
5. **Packages: Git URLs first, a registry later.** As in Go and Gleam's Git dependencies, a package is a Git URL and a tag; the lockfile records the commit and a content hash. A hosted index (a mirror of those repositories, like Go's module proxy) comes when there are enough packages to need search. Built in October 2026 (Section 15.5), with Go's minimal version selection rather than a solver: the build is decided by what was asked for, needs no lockfile to be reproducible, and never moves to a new release by itself, which also keeps freshly published (possibly malicious) versions out.
6. **License (changed 2026-11-12):** the parts programs and tools build on are open source under Apache-2.0 OR MIT, the same as Rust (Apache's patent grant, and MIT for projects that cannot take Apache-2.0): this specification, the standard library, the type definitions, the package tools, editor support and the examples. The compiler, checker, interpreter and runtimes are proprietary to BioDream LLC and free to use (the Zyth Binary License); programs made with them belong to their authors. Mojo splits its parts the same way. `LICENSING.md` lists which part is which.
7. **`zyth-types` support window:** follow Scientific Python SPEC 0. Type definitions cover every minor release of numpy, pandas and torch from the last 24 months, and at least the three newest.
8. **`zyth share` hosting:** object storage without download fees (Cloudflare R2 charges nothing for egress), a 100 MB limit per shared app, and no model files stored: apps fetch models from Hugging Face with `hub.load`, so bandwidth for large models is not ours. Abuse: a report link on every page and takedown by name. Not deployed yet; it needs an account and an operator.
9. **Sandboxed Python by default only in restricted projects** (Section 15.3). Measured: the OS sandbox itself costs nothing beyond running Python in a separate process, but the process costs 12 µs (Apple M4) to 65 µs (Linux under WSL2) per call, 2-4x on calls that pass small tensors; NumPy's own guide warns that IPC overhead from serializing and moving data can be significant. Projects without `[permissions]` already trust their code fully, so they keep in-process Python.

10. **Generators run on their own thread** (October 2026): a `fn` that uses `yield` returns a `stream<T>`, the existing lazy type, so every stream method works on it. A tree-walking interpreter cannot suspend a function in the middle without rewriting it, and Python's and JavaScript's generators are coroutines; here the body runs on a thread that waits at each `yield`. It costs a thread switch per value (fine for data loading and token streams, the uses that motivated it) and keeps generators out of compiled code. In the browser (no threads) they run to their end first.
11. **`kernel fn` is SIMT, one call per thread, CUDA's model** rather than Triton's tile-level one (October 2026): it maps one to one onto CUDA C and WGSL, which every GPU programmer and model has seen, and needs no tile compiler. A tile-level form for FlashAttention-class kernels stays with Part 4. `kernel` is a keyword only before `fn`, so existing names stay valid.
12. **fp8 is a storage type** (October 2026): `fp8_e4m3` and `fp8_e5m2` round values when stored and compute in f32, as FP8 training does between its matrix products (cuBLASLt and Transformer Engine keep scales and accumulate in f32). `i4` is an integer type; block-quantized weights are a value of their own (`quantize`), not a dtype, because their scales travel with them.
13. **A sharded tensor names one split axis** (October 2026): `on gpus(n) shard [B, _]`, as JAX's sharding annotations name mesh axes per tensor axis. One axis covers data parallelism and tensor parallelism of a layer; several at once wait for a use.
14. **Agents are a library, MCP and A2A are protocols in it** (October 2026), following the principle "small core, big library": the only new syntax for agents is `@tool`, `@resource` and `@prompt`, which are annotations. Node.js runs npm packages only when nothing limits them, since the per-package permissions (Section 15) are enforced inside the embedded engine.

Still open:

1. **Name:** `zyth.io` is registered. A search in October 2026 found ZYTH at zyth.net, a terminal AI agent for cloud security teams (also on LinkedIn), and Zythsoft, a software outsourcing company. Both are software, so a conflict is possible. A USPTO wordmark search on 2026-10-25 found three filings containing "zyth", none for software: ZYTH (live, registered, class 4 fuels, serial 99246738), ZYTHBOX (live, class 20 furniture) and REVENGE OF THE ZYTH (dead, class 32 beer); none from zyth.net or Zythsoft, and nothing in class 9 or 42. Not checked: EU, UK, China and WIPO registers, and unregistered use. Decided (2026-10-25): no attorney's clearance before launch; Zyth launches under its name, accepting the risk of a rename or a dispute later.

---

## 25. Decision Points (AI Inside Programs)

A *decision point* is a place where a program stops and lets a decider choose what happens next. The programmer lists every possible outcome; the decider only picks among them (`decide`) or fills in a value of a declared type (`ai`). Who decides is an ordinary value chosen in the program (§25.4): a model in the cloud, a model on the machine, plain code, a person, or a combination. The same program can therefore take different paths under different deciders, and every path is one the programmer wrote.

This section is normative. The design rationale is in `ZYTH-STRATEGY.md` Section 33.

### 25.1 Syntax

```
decide_expr  = "decide" ai_spec "{" arm { sep arm } [ sep ] "}"
arm          = [ "approve" ] label [ STRING ] "=>" expr
label        = IDENT                       // `unsure` is a label with a fixed meaning
ai_expr      = "ai" ai_spec [ "as" type ]
ai_spec      = STRING { "from" unary | "key" ":" unary | "using" unary | "within" "(" limit { "," limit } ")" }   // each clause at most once, any order
limit        = ( "dollars" | "seconds" ) ":" NUMBER
using_expr   = "using" expr block
decider_stmt = "decider" expr
sep          = NEWLINE | ","
```

- **Contextual words.** None of these words is reserved. `decide` and `ai` start a decision only when the next token is a string literal; `using` and `decider` only when the next token is a name or `(`; `from`, `using` and `as` only inside an `ai_spec`, and `key` only there when `:` follows it; `approve` only when another name follows it in an arm. Everywhere else they are ordinary names (`let ai = 3`, `fn decide()`, the `ai` module and the `decide` module of §25.13 all still work).
- **The question** is a string literal and may contain interpolation (`"Is {name} spam?"`).
- **Inside an `ai_spec` before `{`**, the `from` and `using` operands are parsed without struct literals, as in `if` conditions; write `from (Point { x: 1 })` to pass one.
- **Arms.** A `decide` has at least two arms other than `unsure` (error E0010), and each label appears once.
  - A description, if present, is a plain string literal without interpolation. It must not change between runs, so the decider always sees the same text.
  - Each arm's body is one expression, usually on the same line as `=>`; use `{ ... }` for several statements.
- **Types for `ai`.** The type is given by `as T`, or by a `let` annotation directly on it (`let e: Event = ai "..." from text`). Without either, the type is `str`.

```zyth
let action = decide "What should happen to this email?" from email using triage {
    reply "a person wrote it and expects an answer" => draft_reply(email)
    archive "newsletters, receipts and notifications" => archive(email)
    approve delete "spam or scams" => delete(email)
    unsure => flag_for_me(email)
}
let when: ?Date = ai "When is the meeting?" from email
```

### 25.2 Static Rules (Checked Before Running)

| Rule | Error |
|---|---|
| A `decide` with an `approve` arm must have an `unsure` arm, which runs when the person says no | E0810 |
| `unsure` cannot be marked `approve` | E0810 |
| `ai` cannot fill in tensors, models, functions, maps with non-`str` keys, or enums whose variants have fields | E0811 |

**Fillable types:** `str`, `char`, `bool`, every integer and float type, `T[]`, `set<T>`, `?T`, tuples, records, `map<str, T>`, structs whose fields are fillable, and enums whose variants have no fields, all nested freely. A field without a type is filled with any JSON value.

**Types of the expressions:**
- A `decide` has the joined type of its arm bodies: the common type if they agree, otherwise a dynamic value.
- An `ai` has its declared type, or `str`.
- A `using` block has the type of its block, and `decider d` has `()`.

**Moves:** the checker treats the arms like `match` arms. A value moved in one arm counts as moved after the `decide`.

### 25.3 Evaluating a Decision

Each time a `decide` or `ai` is evaluated:

1. **Gather.** The question is evaluated, then the `from` input if present, then the `key:` if present (§25.12), then the decision's own `using` operand if present. All of them are evaluated every time, also when replaying (§25.6).
2. **Render the input** as text, the same way every run:
   - a `str` as it is;
   - no input or `()` as the empty string;
   - any other value as indented JSON in field order.

   The decider receives the rendered text, the original value (§25.4), the question, and the labels and descriptions, or the requested shape.
3. **Check the limits** (§25.7). A reached limit stops with E0804 before the decider is asked.
4. **Get the answer:** from the diary being replayed (§25.6), otherwise from the decider chosen by §25.4.
5. **Validate it.**
   - A `decide` answer must be one of the labels or `unsure`; any other label is E0803.
   - An `ai` answer must convert to the declared type; otherwise E0803. Enum variants match by name, ignoring case. Under `?T`, `null` means `None`.
6. **Ask for approval** if the chosen arm is marked `approve` (§25.8). A "no" turns the answer into `unsure`.
7. **Record** the decision in the diary, if one is being written (§25.6).
8. **Continue.**
   - `decide` evaluates the body of the chosen arm.
   - An `unsure` answer evaluates the `unsure` arm. Without one it is error E0802.
   - `ai` returns the converted value. An unsure fill returns `None` for `?T`, and is E0802 for any other type.

Decisions are numbered from 1 in the order they are evaluated in a run, across all tasks. A decision's *site* is `file:line:column` of the `decide` or `ai`, with the directories of an absolute path removed, so diaries stay valid on other machines.

### 25.4 Choosing the Decider

The decider for a decision is the first of:

1. the decision's own `using d`;
2. the innermost enclosing `using d { ... }` block;
3. `--decider SPEC` on the command line (`ZYTH_DECIDER`);
4. the last `decider d` statement executed.

If none applies, the error is E0800.

- **`using` is dynamic.** Its decider applies to everything evaluated inside the block, including functions it calls and tasks started with `go` inside it. Those tasks keep the decider even after the block ends.
- **`decider d` is a statement, not a declaration.** It takes effect when it runs, for the rest of the run and in every task.
- **`--decider` replaces `decider d`, but not `using`.** So a program can be run under another decider without editing it, while blocks that name their decider keep it.

A decider is a value made by the `ai` module. A plain function `|request| answer` used where a decider is expected acts like `ai.rules(f)`.

| Decider | Behavior |
|---|---|
| `ai.local(model, device:, system:, tokenizer:)` | A language model on this machine: a Hub name, a local folder, a saved `.zyth.model` (needs `tokenizer:`), or a model value. `decide` scores each label by probability instead of generating text, so the answer is always a listed label and has a confidence. `ai` writes JSON restricted to the requested shape. Models are loaded on first use. Models that read images (Qwen3.5) take an image or a video as the input: `decide "..." from media.image(path)` (or a list of images, or `media.video(path)`) shows it to the model; OpenAI, Anthropic and Bedrock deciders get it as PNG pictures (a video as up to 8 frames with their times); other deciders get its description text. |
| `ai.cloud("provider:model", key:, url:)` | A model behind a web API: `openrouter`, `openai` (and compatible servers through `url:`; `ollama` defaults to localhost), `anthropic`, `bedrock`. Keys come from the provider's usual environment variable (OpenRouter also reads `~/.config/zyth/openrouter.key`). A fill-in that does not convert is asked once more, with the problem explained, before E0803. Failures are E0808. Cost is estimated from a price table. |
| `ai.rules(f, name:)` | Plain code. `f` receives a record `{kind, question, choices, descriptions, input, text, shape, site, key, keyed, id, notes}` and returns a label (or the value to fill in), `None`/`()` for unsure, or `ai.answer(x, confidence:, why:)`. `key` is the rendered `key:` (§25.12), or the rendered input when the decision has none (`keyed` says which); `id` is the decision's id (§25.13). |
| `ai.human()` | Asks the person at the terminal; end of input means unsure. |
| `ai.scripted(answers)` | Gives the listed answers in order, for tests; running out is E0806. `null`/`()` means unsure. |
| `ai.first(deciders, below: 0.7)` | Asks each decider in turn and takes the first answer that is not unsure and whose confidence is unknown or at least `below`. If none qualifies, the last answer is used. |
| `ai.remember(d)` | Reuses the answer to an identical request made earlier in the run: same site, question, rendered input (or `key:`, §25.12) and shape. Unsure answers are not remembered. |
| `ai.review(d)` | Shows `d`'s answer to the person at the terminal, who may accept it or type a correction. A correction is recorded with the original answer (§25.6). Without a terminal the answer is accepted as it is. |
| `ai.verified(proposer, check, tries: 2)` | The proposer answers and the check judges it. The check is a function `|request, answer|` returning `true` (or `()`) to accept, or `false` or a reason to reject; or an `ai.argue` decider, which accepts an answer whose argument holds; or any other decider, which must give the same answer. A rejected answer is removed from the choices, and the proposer is asked again with the reason in a note, up to `tries` times; then the answer is unsure. The diary records the rejections (`verified`). |
| `ai.argue(framework, semantics: "grounded", mode: "skeptical", solver: "auto")` | Decides by argumentation. `framework(request)` returns `{arguments: [...], attacks: [(a, b), ...], choices: {label: argument}}` (without `choices`, labels name arguments). The answer is the one label whose argument holds: in the grounded extension, or under `"preferred"` or `"stable"` semantics in every extension (`mode: "credulous"`: in some). None or several holding is unsure, with the reason. Small frameworks (up to 16 arguments) are solved inside Zyth; larger ones by an external solver with the ICCMA 2023 command line (`solver:` its path, or the `ZYTH_ARGUE_SOLVER` setting; `"builtin"` never uses one), and E0809 without one or when its answer is not YES or NO. |
| `ai.cheaper(main, cheap, after: 20, agree: 0.95, check: 0.1, memory: path)` | Asks both at each decision site and uses `main`'s answer until `cheap` has agreed on at least `agree` of the last `after` decisions there; then asks only `cheap`, and also `main` on a `check` fraction of decisions (using `main`'s answer when they differ). Agreement falling below `agree` switches back. A bad outcome (§25.13) of an answer `cheap` gave alone counts as a disagreement. `memory:` keeps the counts in a JSON file between runs. |
| `ai.learned(d, path:, min: 3, agree: 0.9, check: 0.05, near: 0, embed:, confirm:, trust: 0, reward: 2, penalty: 3, keep: 50000)` | Answers cases it has learned, asks `d` for the others and learns from its answers and from outcomes (§25.14). |

Command-line specs: `human`, `scripted:a,b`, `local:MODEL[@gpu]`, `openrouter:MODEL`, `openai:MODEL`, `anthropic:MODEL`, `bedrock:MODEL`, `first:A|B`, `remember:SPEC`, `review:SPEC`, `cheaper:MAIN|CHEAP`.

**One decision's budget.** `within(dollars: D, seconds: S)` limits a single decision:
- before a cloud decider is asked, its cost is estimated from the prompt; if it is more than what is left of `D` (other deciders of an `ai.first` may already have spent some), it is not asked and its answer is unsure, with the reason;
- cloud requests time out when `S` runs out, a decider is not asked once it has, and an answer that arrives after `S` counts as unsure;
- the diary records the budget. With `ai.first([rules, model])`, rules answer what they can and the model is asked only within the budget.

Cost is the provider's reported cost where it reports one (OpenRouter), otherwise the estimate from a price table.

### 25.5 Determinism

Deciders are not required to be deterministic, and a program's output may depend on which decider ran. This is the purpose of the feature. Everything else is deterministic:

- the evaluation order of §25.3;
- the rendering of inputs;
- the numbering of decisions in single-task code;
- the prompts sent to local and cloud deciders (steady text first, the changing input last, so a model can reuse what it has already read).

Local deciders use greedy scoring and cloud requests use temperature 0, but neither is guaranteed to give the same answer twice. For repeatable runs, use a diary (§25.6).

### 25.6 Diaries and Replay

- **Writing a diary.** `zyth run --diary run.jsonl` (`ZYTH_DIARY`) writes one JSON line per decision, in order, even when the answer was then rejected (E0803). The fields are:
  - `n`, `id` (§25.13), `site`, `kind` (`choose` or `fill`), `question`, `input` (the rendered text), and `key` when the decision has a `key:` (§25.12);
  - `choices`, `descriptions` and `unsure` for `decide`; `shape` and `shape_text` for `ai`;
  - `answer` (a label, a JSON value, or `null` for unsure), `confidence`, `why`, `by` (which decider answered);
  - `ms`, `fresh`, `reused`, `cost`;
  - `approved` if approval was asked, and `ai_answer` with `corrected: true` if a person corrected the answer.
- **Replaying.** `zyth run --replay run.jsonl` (`ZYTH_REPLAY`) answers decision `n` with record `n` instead of asking a decider, and repeats the recorded approval.
  - The record must have the same site and question; otherwise E0805. The input is not compared, so a replay repeats the recorded choices even if the data changed.
  - A run that makes more decisions than the diary records stops with E0805.
  - Replay needs no decider. Programs whose tasks make decisions concurrently may be numbered differently between runs, and are not guaranteed to replay.
- **Outcomes.** `decide.outcome(id, good:, why:)` (§25.13) adds a line `{kind: "outcome", id, good, why, site, question, answer}` between the decisions. Replay skips these lines.
- **Lessons.** `ai.lessons(path, corrections_only:, good_only:)` reads a diary's decided, non-unsure records as lessons for `ai.teach` (§25.9), leaving out the decisions reported to have turned out badly; a lesson with an outcome has `good`. `good_only: true` keeps only the decisions reported good.

### 25.7 Limits and Cost

- **Setting limits.** `ai.limits(decisions:, seconds:, dollars:)` and the `--ai-max-decisions/seconds/dollars` flags cap:
  - the number of decisions in a run;
  - the time from the first decision on;
  - the estimated cost.
- **When they apply.** Limits are checked before each decision (E0804), so a run can exceed a cost limit by at most one decision. A limit set in the program replaces one from the command line.
- **Counters.** `ai.decisions()` and `ai.spent()` return the counts so far.

### 25.8 Approval

An `approve` arm runs only after a person allows it. The person is asked at the terminal (`[y/N]`).

- **No terminal** (for example, input redirected from a file) means *no*, with a note on the error stream.
- **Flags.** `--approve all` and `--approve none` (`ZYTH_APPROVE`) answer every approval without asking.
- **Replays** reuse the recorded approval.
- **A "no"** runs the `unsure` arm, which §25.2 guarantees exists.

### 25.9 Teaching a Local Decider

`ai.teach(local_decider, lessons, epochs:, lr:, rank:, batch:, max_len:)` fine-tunes a copy of a local decider's model with a LoRA adapter (§19.1) and returns a new local decider.

- **Same layout as at run time.** Every lesson is written in exactly the layout the decider sees when it runs: the same system text, the same question and answers block, the same input rendering. Only the answer tokens are trained on.
- **The lessons:**
  - diary records from `ai.lessons`;
  - `{kind: "chat", question, answer, system}` records, for teaching a model facts it can recall in `ai.chat`.
- **Saving.** `d.model()` returns the model, for example to save it as a `.zyth.model` and load it later with `ai.local(path, tokenizer:)`.
- **Command line.** `zyth teach` drives this from a diary or a folder of notes (§21).

### 25.10 Interaction with Other Features

- **AOT compilation.** Functions that contain decision points may be compiled. The decision itself always runs through the runtime's decision machinery, with the same results as interpreted code.
- **Browser builds.** These have no network client, so cloud deciders report E0808 there. `ai.rules` and `ai.scripted` work. Local deciders need their model files shipped with the page (§13.4), and have not been tested in a browser yet.
- **Permissions (§15).** In a project with `[permissions]`, a cloud decider needs `net:<host>` for its service (for example `net:openrouter.ai`), and a local decider needs `net:huggingface.co` to download a model. A refusal is E0701.

### 25.11 Tooling

- `zyth compare FILE --decider A --decider B [--approve]` runs a program under two deciders and shows where their decisions and outputs differ.
- `zyth diary run.jsonl... [--json]` summarizes a diary per decision site (answers, deciders, cost, time, and how each answer turned out when outcomes were reported: `outcomes` in the JSON) and suggests code where a decider is not needed: a site that gave one answer at least 95% of at least 10 times, and rules (a word in the input text, or a field's value in a record input) that give the recorded answer on every decision they cover, written as an `ai.rules` decider to put first in `ai.first([...])`. Sites that cost money with no such rule get a suggestion to try `ai.cheaper`.
- `zyth make TASK -o FILE --decider SPEC` writes a program. Each round's checker errors and run errors are fed back, for up to `--rounds` rounds.
- `zyth convert prog.py|prog.js --decider SPEC` rewrites a program in Zyth. The result is accepted only when it prints exactly what the original prints.
- `zyth teach` fine-tunes a local model (§25.9).
- The `scripted-files:a,b` spec answers these tools with whole files, for tests.
- `zyth explain E0800` through `E0811` describe every error of this section.

| Code | Meaning |
|---|---|
| E0800 | No decider, or not a valid decider |
| E0802 | The decider was unsure, and there is no `unsure` arm or optional type |
| E0803 | An answer not among the labels, or not of the requested type |
| E0804 | A limit was reached |
| E0805 | The replay does not match the program |
| E0806 | A scripted decider ran out of answers |
| E0807 | The diary file cannot be written or read |
| E0808 | A cloud request failed |
| E0809 | A local model problem |
| E0810 | `approve` without `unsure`, or `approve unsure` |
| E0811 | A type an AI cannot fill in |
| E0812 | A `key:` that is not plain data, or `decide.outcome` without an id or `good:` |
| W0801 | A `key:` with no names in it: every case would share one answer |

### 25.12 Keys: Which Parts of the Input Matter

`decide "..." from x key: k { ... }` (also on `ai`) names the parts of the input that decide the answer. Two cases with the same key are the same case for `ai.remember` and `ai.learned`, even when the rest of their input differs.

```zyth
let pick = decide "Which thought gets my attention?" from (a, b) key: [a.kind, b.kind, mood] using ladder {
    first => a
    second => b
}
```

- **Value.** A key is plain data: text, numbers, bools, lists, tuples, records, maps, structs and enums of those. A function, tensor, model or decider is E0812 (before running when the checker sees the type, otherwise when the decision runs).
- **Rendering.** A `str` key is used as it is; any other key as compact JSON with the fields of every record and map sorted by name, so `{mood: "low", hour: 3}` and `{hour: 3, mood: "low"}` are one key. Floats are compared as written: round them first (`round(x, 1)`) when nearby values should share a case.
- **Who uses it.** `ai.remember` matches requests by key instead of the whole input; `ai.learned` learns per key (§25.14); a `rules` decider gets it as `key` (with `keyed: true`). The decider still sees the whole input (`text`, `input`), so models answer from everything.
- **Diary.** The record has `key` besides `input`.
- **A key that never changes** (no names in it, such as `key: [1, "x"]`) is warning W0801: every case would share one answer.

### 25.13 Decision Ids and Outcomes

Every decision (`decide` and `ai`) gets an id: text `<run>-<n>`, where `n` is the decision's number in the run (§25.3) and `<run>` is made from the start time and process id, so ids from different runs differ (`ZYTH_RUN_ID` fixes it, for tests). A replayed decision has the id recorded in the diary.

- **`decide.last()`** gives the id of the last decision the current task made, as `?str` (`None` before any). Inside an arm's body it is that decision's id, until the body makes another decision. A task started with `go` starts with `None`. `decide` here is a module of the prelude; `decide "..."` followed by a string is still a decision.
- **`decide.outcome(id, good: true, why: "...")`** reports, at any later time and in any later run, how the decision turned out. It returns `true` when the decision is known (made in this run, or waiting in an `ai.learned` store, §25.14) and `false` otherwise. The outcome:
  - is written to the diary (§25.6);
  - goes to every `ai.learned` store holding the decision, which changes the weight of its answer (§25.14);
  - goes to `ai.cheaper`: a bad outcome of an answer its cheap decider gave alone counts as a disagreement, so it returns to the main decider sooner (in this run);
  - takes the decision out of `ai.lessons` when bad (§25.6).
- `id` must be text (an `Option` from `decide.last()` is unwrapped) and `good:` a bool (E0812). The second positional argument may be given instead of `good:`.

```zyth
let action = decide "What do I do with this thought?" from t key: t.kind using d {
    think => think_through(t)
    drop => ()
}
let id = decide.last()?
// ... later, maybe after a restart:
decide.outcome(id, good: value >= 0.25)
```

### 25.14 Learned Answers (`ai.learned`)

`ai.learned(d, path: "learned.jsonl")` is a decider that answers a case it has learned and asks `d` for the rest. A *case* is the decision's question and its list of answers (for `ai`: the type) together with its key, or its rendered input without `key:`. The site is not part of it, so learning survives edits that move the code.

- **Weights.** Each answer a case got has a weight. An answer of `d` with confidence at least `trust:` (default 0: every sure answer) adds 1; an outcome (§25.13) adds `reward:` (2) when good and takes away `penalty:` (3) when bad, so one bad outcome outweighs the answers that taught it.
- **Answering.** The store answers a case itself when its best answer has weight at least `min:` (3) and at least `agree:` (0.9) of the case's positive weight. Its confidence is that share, `by` is `learned(<d's name>)` and `why` gives the weight and counts. A case that is known but not settled goes to `d`. An answer the store gave does not add weight; its outcome does.
- **Spot checks.** Every `round(1 / check)`-th answer the store gives for a case (`check: 0.05`: every 20th) is also asked of `d`. When `d` differs, the stored answer loses 1, `d`'s answer gains 1 and is used.
- **Similar cases (`near:`).** With `near: s` (between 0 and 1), a case the store has not seen is answered from the 5 most similar learned cases of the same question, when their similarity is at least `s`: each case's weights count times its similarity, and the same `min:` (on the plain weights) and `agree:` rules apply. The confidence is the share times the closest similarity. Similarity is the cosine of word vectors (the words and pairs of neighbouring words of the key text, weighted by how rare they are among the question's cases) unless `embed: m` names a local decider (§25.4, `ai.local`): then it is the cosine of `m`'s model vectors (`m.embed(text)`, §25.15) after the mean of all the vectors the store holds for that model. Without `near:` only exact cases are answered.
- **A second opinion (`confirm:`).** With `confirm: c`, an answer from similar cases stands only when the decider `c` (for example a small model on the CPU) gives the same answer; otherwise `d` is asked. Exact cases are not confirmed.
- **Storage.** With `path:`, the store is a JSON-lines file: every change is one line, written when it happens, so a stopped program loses nothing; a line cut short is skipped when read. The file is rewritten as one line per case and per waiting decision when it has grown past twice that and 1,000 lines more. Model vectors go to `<path>.vectors`, one line per key (signed bytes and a scale), made once. Without `path:` the store lasts for the run. Two `ai.learned` with one path in a program share one store. The path needs `files` read and write permission (§15).
- **Waiting decisions.** The ids of the newest `keep:` (50,000) decisions it answered or learned from wait for an outcome; an outcome for an older one is not known (`false`).
- **Looking inside.** `d.stats()` gives `{cases, waiting}`; `d.case(question, answers, key)` gives `{weights, asked, served, good, bad}` of one case, or `None`.

### 25.15 Local Models on a CPU

`ai.local` runs Llama-family models on the CPU when there is no GPU or no `device: gpu`, on the native engine in `format: "f16"`, `"q8_0"` (8-bit) or `"q4_0"` (4-bit).

- **Memory.** `context:` (default 4096, or `ZYTH_LLM_CONTEXT`) is the longest prompt in tokens and `slots:` (default 8) how many decision sites keep their prompt start read; the engine keeps `slots × context` positions per layer in f32. A server with little memory wants `context: 1024, slots: 2` or 4; a prompt longer than `context` is E0809.
- **Model vectors.** `d.embed(text)` on a local decider gives the text's vector from its model: the mean over the text's tokens of the last layer's hidden states after the final norm, as a list of floats (the model's width long). It needs the CPU engine (E0809 on a GPU engine), uses a slot of its own (the decisions' cached prompts stay valid), and cuts text longer than the context.

---

## Appendix: Reserved Keywords

```
let var const fn return if else match for in while loop break continue
struct enum trait impl type model use as pub module where
borrow mut drop region danger extern
go scope parallel pipeline on comptime requires ensures no_grad
true false self Self
```

Contextual keyword (only in `.zyi` definition files): `declare`.

Contextual keyword `move` (§9.1): a move only before a name or `self` on the same line (`move xs`); an ordinary name everywhere else.

Contextual words of decision points (§25.1; ordinary names elsewhere): `decide`, `ai`, `using`, `decider`, `from`, `approve`, `unsure`.

Everything else in the original vision (`pretrain`, `sft`, `align`, `serve`, `server`, `worker`, `schedule`, `chain`, `federation`, `mesh`, `events`, `emit`, `rag`, `agent`, `eval`, `data`, `with`) is either a standard-library function or deferred.
