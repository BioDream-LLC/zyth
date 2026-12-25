#!/bin/sh
# Baseline for compiler work: the same small programs in Zyth (interpreted and --aot), Python and Node.
# Usage: bench/baseline/run.sh   (runs at low priority; prints wall-clock milliseconds, best of 3)
cd "$(dirname "$0")"
Z=${ZYTH:-../../target/release/zyth}
NODE=${NODE:-node}
best() {
    b=999999
    for _ in 1 2 3; do
        s=$(date +%s%N); nice -n 19 "$@" > /dev/null 2>&1 || { echo "failed"; return; }
        t=$(( ($(date +%s%N) - s) / 1000000 )); [ "$t" -lt "$b" ] && b=$t
    done
    echo "$b"
}
printf "%-8s %10s %10s %10s %10s\n" program zyth "zyth-aot" python node
for p in fib words sieve text structs sort; do
    printf "%-8s %10s %10s %10s %10s\n" "$p" "$(best "$Z" run "$p.zyth")" "$(best "$Z" run --aot "$p.zyth")" "$(best python3 "$p.py")" "$(best "$NODE" "$p.js")"
done
