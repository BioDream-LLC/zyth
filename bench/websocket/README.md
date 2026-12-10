# WebSocket: Zyth against Netty and uWebSockets, and the Autobahn suite

Measured 2026-12-09 on one machine (Intel Core Ultra 9 290HX Plus, 24 cores, Linux 6.18 under WSL 2).
The servers ran on the same cores, the load client (`load.cpp`) on 8 other cores, over loopback.

- **Zyth loops**: Zyth 0.1.17 plus the event loops (STATUS item 159a; release build),
  `zyth_server.zyth`. One event loop per core given (epoll); each connection is a coroutine on
  one of them, each subscriber's writer a small coroutine beside it.
- **Zyth threads**: the same build with `ZYTH_NET_IO=threads`: each connection a thread of its
  own (a task on the pool `go` uses), each subscriber a writer thread, as in 0.1.17.
- **Netty** 4.2.22.Final, epoll transport, OpenJDK 17, `netty/`. Worker threads = the cores given.
- **uWebSockets** v20.74.0 (uSockets, epoll, no TLS, no compression), `uws_server.cpp`. One
  thread, by its design (a program runs one app per thread to use more cores); it is given the same cores.

No TLS, no compression, 32-byte text messages. Each run: 1 s warm-up, then 10 s measured, one
run per cell (runs on this machine vary by about 10%).

## Echo

Every connection keeps one message in flight: messages/s is round trips per second, latency is
one round trip.

| conns | cores | Zyth loops | Zyth threads | Netty | uWS | Zyth loops p50 / p99 | Zyth threads p50 / p99 | Netty p50 / p99 | uWS p50 / p99 |
|---:|---:|---:|---:|---:|---:|---|---|---|---|
| 10 | 1 | 215,034 | 181,115 | 258,208 | 280,981 | 44 / 80 µs | 52 / 124 µs | 36 / 91 µs | 32 / 79 µs |
| 100 | 1 | 248,768 | 156,887 | 361,301 | 459,807 | 395 / 595 µs | 0.63 / 1.31 ms | 265 / 558 µs | 207 / 428 µs |
| 1,000 | 1 | 170,769 | 90,248 | 297,928 | 484,490 | 5.79 / 7.16 ms | 11 / 21 ms | 3.33 / 10 ms | 2.03 / 2.85 ms |
| 10,000 | 1 | 105,553 | 65,372 | 145,696 | 238,265 | 89 / 132 ms | 147 / 824 ms | 68 / 180 ms | 42 / 45 ms |
| 10 | 4 | 201,148 | 210,109 | 213,472 | 219,564 | 49 / 87 µs | 45 / 97 µs | 46 / 80 µs | 42 / 94 µs |
| 100 | 4 | 787,406 | 596,524 | 1,089,119 | 431,774 | 109 / 240 µs | 148 / 450 µs | 86 / 233 µs | 221 / 457 µs |
| 1,000 | 4 | 636,300 | 318,073 | 852,194 | 449,890 | 1.39 / 2.53 ms | 2.79 / 8.10 ms | 1.08 / 1.96 ms | 2.19 / 2.84 ms |
| 10,000 | 4 | 383,999 | 224,638 | 543,538 | 238,979 | 24 / 33 ms | 40 / 105 ms | 16 / 38 ms | 42 / 53 ms |

## Fan-out

All connections subscribe to one topic; connection 0 publishes, keeping 4 messages in flight
(its own copies come back). Messages/s counts deliveries to all subscribers; latency is the
publisher's round trip.

| subscribers | cores | Zyth loops | Zyth threads | Netty | uWS | Zyth loops p50 / p99 | Zyth threads p50 / p99 | Netty p50 / p99 | uWS p50 / p99 |
|---:|---:|---:|---:|---:|---:|---|---|---|---|
| 100 | 1 | 1,161,316 | 250,904 | 373,983 | 1,562,165 | 333 / 612 µs | 408 / 813 µs | 254 / 620 µs | 214 / 553 µs |
| 1,000 | 1 | 1,114,470 | 188,083 | 373,667 | 1,867,125 | 3.44 / 6.13 ms | 5.09 / 9.38 ms | 2.59 / 7.11 ms | 2.13 / 2.61 ms |
| 5,000 | 1 | 771,828 | 117,683 | 216,807 | 1,192,868 | 26 / 33 ms | 42 / 59 ms | 24 / 75 ms | 17 / 21 ms |
| 100 | 4 | 3,174,003 | 503,897 | 1,185,496 | 1,772,836 | 114 / 239 µs | 202 / 658 µs | 76 / 257 µs | 220 / 403 µs |
| 1,000 | 4 | 3,841,382 | 401,038 | 1,117,711 | 1,676,194 | 0.98 / 1.53 ms | 2.44 / 3.32 ms | 0.80 / 2.02 ms | 2.35 / 2.99 ms |
| 5,000 | 4 | 2,532,604 | 252,667 | 674,266 | 1,066,046 | 7.35 / 13 ms | 19 / 25 ms | 6.73 / 16 ms | 19 / 24 ms |

## What it says

- The event loops against a thread per connection: 1.3 to 2.0 times the echoes from 100
  connections up (1,000 connections: 171k against 90k round trips/s on 1 core, 636k against
  318k on 4), and a much shorter tail (10,000 connections on 1 core: p99 132 ms against 824 ms).
  Fan-out delivers 4.6 to 10 times as many messages: a subscriber's writer is a coroutine woken
  on the publisher's loop, and it sends whatever has piled up in one write (up to 64 KiB) instead
  of a thread switch and a write per message.
- Echo is still behind the others when connections are many: on 1 core uWebSockets does 1.3 to
  2.8 times Zyth's round trips (10 to 10,000 connections), Netty 1.2 to 1.7 times; on 4 cores
  Netty does 1.3 to 1.4 times (100 connections and up), while Zyth's four loops pass
  uWebSockets' single thread from 100 connections up. What is left is mostly per-message work in
  the interpreter (the handlers here are closures; `zyth build --release` compiles named HTTP
  handlers to native code, not WebSocket handlers yet) and a copy or two per message.
- Fan-out: Zyth now delivers more than Netty (2.7 to 3.8 times; this Netty server writes and
  flushes each frame to each subscriber) and, on 4 cores, more than uWebSockets' one thread (1.8
  to 2.4 times); on 1 core uWebSockets delivers 1.3 to 1.7 times Zyth's.
- "Before" (0.1.17, a thread per connection) is the "Zyth threads" column; this morning's run of
  0.1.17 itself gave the same numbers within the variation above.

## Running it

```sh
# uWebSockets
git clone --depth 1 --branch v20.74.0 --recurse-submodules https://github.com/uNetworking/uWebSockets.git uws
(cd uws/uSockets && gcc -O2 -DLIBUS_NO_SSL -Isrc -c src/*.c src/eventing/*.c src/crypto/*.c)
g++ -O2 -std=c++20 -DLIBUS_NO_SSL -DUWS_NO_ZLIB -Iuws/src -Iuws/uSockets/src uws_server.cpp uws/uSockets/*.o -o uws_server
# Netty (gradle 7.5, Java 17)
(cd netty && gradle fatJar)
# the load client
g++ -O2 -std=c++20 -pthread load.cpp -o load
# echo or fanout, connections, seconds, cores (1 or 4); SERVERS picks some of
# "zyth zyth-threads netty uws"
ZYTH=path/to/release/zyth ./run.sh echo 1000 10 4
```

## Autobahn

`autobahn/` holds the echo server and the client driver used with the Autobahn test suite
(Docker image crossbario/autobahn-testsuite, Autobahn 25.10.1):

```sh
cd autobahn
zyth run echo.zyth &        # port 9001
docker run --rm --network host -v $PWD:/config -v $PWD/reports:/reports crossbario/autobahn-testsuite \
    wstest -m fuzzingclient -s /config/fuzzingclient.json
docker run --rm --network host -v $PWD:/config -v $PWD/reports:/reports crossbario/autobahn-testsuite \
    wstest -m fuzzingserver -s /config/fuzzingserver.json &
ZT_COMPRESS=1 zyth run client.zyth   # and again without ZT_COMPRESS
```

Result (2026-12-09): the server passes all 517 cases; the client passes all 517 with compression
(and the 301 that do not test compression without it). Every case is OK apart from 3
informational and 2 non-strict ones (6.4.3, 6.4.4: bad UTF-8 in the middle of a frame is found
when the frame is complete).
