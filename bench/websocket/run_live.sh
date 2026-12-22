#!/bin/bash
# Live aircraft fan-out (STATUS item 205): live_server.zyth on cores 0-3 (or 0 with CORES=1),
# live_load on cores 8-15. Prints the load client's lines and the server's CPU time and memory
# over the measured run.
# usage: run_live.sh CONNS SECONDS SLOW_PERCENT   (env: ZT_SLOW, ZT_BUFFER, ZT_SNDBUF, ZT_COMPRESS, ZT_AIRCRAFT, CORES,
# RCVBUF: the stalled clients' receive buffer in bytes)
conns=$1 secs=$2 slow=${3:-5} cores=${CORES:-4}
set_=$([ "$cores" = 1 ] && echo 0 || echo 0-3)
cd "$(dirname "$0")"
ZT_PORT=9150 setsid taskset -c $set_ env ZYTH_THREADS=$cores ZYTH_TASK_THREADS=$cores ${ZYTH:-zyth} run live_server.zyth > live_srv.log 2>&1 &
echo $! > live_srv.pid
for i in $(seq 100); do (echo > /dev/tcp/127.0.0.1/9150) 2>/dev/null && break; sleep 0.1; done
if ! (echo > /dev/tcp/127.0.0.1/9150) 2>/dev/null; then cat live_srv.log; kill $(cat live_srv.pid) 2>/dev/null; exit 1; fi
pid=$(pgrep -P "$(cat live_srv.pid)" zyth || cat live_srv.pid)
ticks() { awk '{print $14 + $15}' /proc/$pid/stat; }
taskset -c 8-15 /usr/bin/time -f "  load client: %U s user, %S s system (8 threads), %M KB peak" -o live_time.txt ${LOAD:-./live_load} 127.0.0.1 9150 "$conns" "$secs" 8 "$slow" ${RCVBUF:-0} > live_load.out &
lp=$!
# the CPU time counts from when every client is connected (the client waits 0.5 s more)
for i in $(seq 1200); do [ "$(ls /proc/$pid/fd 2>/dev/null | wc -l)" -ge "$conns" ] && break; sleep 0.1; done
sleep 0.5
c0=$(ticks); w0=$(date +%s.%N)
# the kernel's TCP memory (pages) while the run goes: the highest seen
peak=0
while kill -0 $lp 2>/dev/null; do m=$(awk '/^TCP:/ {print $NF}' /proc/net/sockstat); [ "$m" -gt "$peak" ] && peak=$m; sleep 0.5; done
wait $lp
c1=$(ticks); w1=$(date +%s.%N)
rss=$(awk '/VmRSS/ {print $2}' /proc/$pid/status) hwm=$(awk '/VmHWM/ {print $2}' /proc/$pid/status)
cat live_load.out live_time.txt
echo "  kernel TCP memory: up to $((peak * 4 / 1024)) MB (tcp_mem pressure from $(awk '{print int($2 * 4 / 1024)}' /proc/sys/net/ipv4/tcp_mem) MB)"
awk -v c0="$c0" -v c1="$c1" -v w0="$w0" -v w1="$w1" -v rss="$rss" -v hwm="$hwm" -v cores="$cores" 'BEGIN { printf "  server: %.0f%% of one core (on %d), RSS %.0f MB, peak %.0f MB\n", (c1 - c0) / (w1 - w0), cores, rss / 1024, hwm / 1024 }'
grep -m3 "tick" live_srv.log | sed 's/^/  server log: /'
kill $(cat live_srv.pid) 2>/dev/null; sleep 1; kill -9 $(cat live_srv.pid) 2>/dev/null
rm -f live_srv.pid live_time.txt
