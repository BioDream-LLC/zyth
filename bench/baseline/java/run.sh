#!/bin/sh
# Java against Zyth, Go and Rust on the six baseline programs (STATUS item 34).
# Builds: zyth build --aot --release (LLVM via zig on PATH), go build, rustc -O, javac + JDK 25,
# GraalVM native-image -O3. Each built program best of 15 runs pinned to one core; Java also
# warmed up in one JVM (Warm.java). Also peak memory (max RSS) and an empty program.
#   JDK=~/tools/jdk-25 GRAAL=~/tools/graalvm-jdk-25 B=/tmp/bin bench/baseline/java/run.sh
set -e
cd "$(dirname "$0")"
J=${JDK:?set JDK}/bin
B=${B:?set B, the folder with the built programs (P.zyth, P.go, P.rust, P.native) and Java classes in $B/classes}
best() {
    b=999999
    for _ in $(seq 15); do
        s=$(date +%s%N); taskset -c 3 "$@" > /dev/null 2>&1 || { echo failed; return; }
        t=$(( ($(date +%s%N) - s) / 100000 )); [ "$t" -lt "$b" ] && b=$t
    done
    echo "$((b / 10)).$((b % 10))"
}
rss() { /usr/bin/time -f %M taskset -c 3 "$@" 2>&1 >/dev/null | tail -1; }
printf "%-8s %9s %9s %9s %9s %9s %9s\n" ms zyth go rust java java-1c native
for p in empty fib words sieve text structs sort; do
    printf "%-8s %9s %9s %9s %9s %9s %9s\n" "$p" "$(best "$B/$p.zyth")" "$(best "$B/$p.go")" "$(best "$B/$p.rust")" \
        "$(best taskset -c 2-5 "$J/java" -cp "$B/classes" "$p")" "$(best "$J/java" -cp "$B/classes" "$p")" "$(best "$B/$p.native")"
done
echo "peak memory, MB (max RSS)"
for p in empty fib words sieve text structs sort; do
    printf "%-8s %9s %9s %9s %9s %9s %9s\n" "$p" $(for c in "$B/$p.zyth" "$B/$p.go" "$B/$p.rust" "$J/java -cp $B/classes $p" "-" "$B/$p.native"; do [ "$c" = - ] && { echo -; continue; }; echo "$(( $(rss $c) / 1024 ))"; done)
done
echo "java warmed up in one JVM (best of 15 after 40 runs), ms, 1 core:"
taskset -c 3 "$J/java" -cp "$B/classes" Warm fib words sieve text structs sort
