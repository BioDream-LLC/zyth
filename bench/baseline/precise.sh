#!/bin/sh
# The speed page's numbers (zyth.io/speed/, docs/STATUS.md item 34): the seven programs in Zyth,
# Rust and Go built for release, then each started directly by `timer` (no shell in what is
# timed), three rounds of 41 runs taken in turn, pinned to one core; Java on 4 cores.
#   ZIG=zig JDK=~/tools/jdk-25 bench/baseline/precise.sh
# Needs zyth, zig (for LLVM and the timer), rustc, go; JDK for the Java column.
set -e
cd "$(dirname "$0")"
Z=${ZYTH:-zyth}; B=${B:-$(mktemp -d)}
"${ZIG:-zig}" cc -O2 -o "$B/timer" timer.c
for p in empty fib words sieve text structs sort; do
    "$Z" build --aot --release "$p.zyth" -o "$B/$p.zyth" > /dev/null
    rustc -O -o "$B/$p.rust" "rust/$p.rs"
    go build -o "$B/$p.go" "go/$p.go"
done
# (fresh files run slower for a while on some systems: copies settle before timing)
sync; sleep 2
for p in empty fib words sieve text structs sort; do
    for r in 1 2 3; do taskset -c 3 "$B/timer" 41 "$B/$p.zyth" "$B/$p.rust" "$B/$p.go"; done
done
if [ -n "${JDK:-}" ]; then
    mkdir -p "$B/classes" && "$JDK/bin/javac" -d "$B/classes" java/*.java
    for p in empty fib words sieve text structs sort; do taskset -c 2-5 "$B/timer" 21 "$JDK/bin/java -cp $B/classes $p"; done
fi
