#!/bin/bash
# One comparison run: each server pinned to cores 0-3, the load client to cores 8-15.
# usage: run.sh echo|fanout CONNS SECONDS CORES (4: cores 0-3, 1: core 0)
# SERVERS: which to run (default "zyth netty uws"; "zyth-threads" is Zyth with a thread per
# connection, as before the event loops; "zyth-epoll" and "zyth-uring" pick the loops' kind on
# Linux, "zyth-uring-ring" also hands every write to the ring)
mode=$1 conns=$2 secs=$3 cores=${4:-4}
set_=$([ "$cores" = 1 ] && echo 0 || echo 0-3)
cd "$(dirname "$0")"
start() {
  case $1 in
    zyth)  ZT_PORT=9100 setsid taskset -c $set_ env ZYTH_THREADS=$cores ZYTH_TASK_THREADS=$cores ${ZYTH:-zyth} run zyth_server.zyth > srv.log 2>&1 & ;;
    zyth-epoll|zyth-uring) ZT_PORT=9100 ZYTH_NET_IO=${1#zyth-} setsid taskset -c $set_ env ZYTH_THREADS=$cores ZYTH_TASK_THREADS=$cores ${ZYTH:-zyth} run zyth_server.zyth > srv.log 2>&1 & ;;
    zyth-uring-ring) ZT_PORT=9100 ZYTH_NET_IO=uring ZYTH_NET_URING_SEND=ring setsid taskset -c $set_ env ZYTH_THREADS=$cores ZYTH_TASK_THREADS=$cores ${ZYTH:-zyth} run zyth_server.zyth > srv.log 2>&1 & ;;
    zyth-threads) ZT_PORT=9100 ZYTH_NET_IO=threads setsid taskset -c $set_ env ZYTH_THREADS=$cores ZYTH_TASK_THREADS=$cores ${ZYTH:-zyth} run zyth_server.zyth > srv.log 2>&1 & ;;
    netty) setsid taskset -c $set_ java -Xms1g -Xmx4g -jar netty/build/libs/nettybench.jar 9100 $cores > srv.log 2>&1 & ;;
    uws)   setsid taskset -c $set_ ./uws_server 9100 > srv.log 2>&1 & ;;
  esac
  echo $! > srv.pid
  for i in $(seq 100); do (echo > /dev/tcp/127.0.0.1/9100) 2>/dev/null && return; sleep 0.1; done
}
for s in ${SERVERS:-zyth netty uws}; do
  start $s
  sleep 1
  r=$(taskset -c 8-15 ${LOAD:-./load} $mode 127.0.0.1 9100 $conns $secs 8)
  printf "%-6s %-6s %6s conns %s cores  %s\n" $mode $s $conns $cores "$r"
  kill $(cat srv.pid) 2>/dev/null; sleep 1; kill -9 $(cat srv.pid) 2>/dev/null; sleep 0.5
done
