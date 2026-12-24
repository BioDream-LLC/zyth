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

## io_uring (Linux, STATUS item 159b)

Measured 2026-12-23 with one build, `SERVERS="zyth-epoll zyth-uring zyth-uring-ring" ./run.sh ...`:
`zyth-epoll` is the loops as above (`ZYTH_NET_IO=epoll`), `zyth-uring` the loops on io_uring
(receives through the ring, writes tried at once and through the ring only when the socket is
full), `zyth-uring-ring` every write through the ring too (`ZYTH_NET_URING_SEND=ring`). Other
jobs kept the machine at a load of 21 to 33 (of 24 cores) throughout, so all numbers are well
below the tables above and cells vary up to 2 times between rounds; each cell has two rounds,
one after the other.

| test | conns | cores | epoll | uring | uring, writes through the ring | p99 (round 1/round 2): epoll ; uring ; ring |
|---|---:|---:|---:|---:|---:|---|
| echo | 100 | 1 | 88,979 / 70,370 | 136,118 / 92,658 | 138,744 / 145,643 | 5.9/7.7 ; 2.0/5.1 ; 1.6/3.1 ms |
| echo | 1,000 | 1 | 74,228 / 61,511 | 52,872 / 66,515 | 63,130 / 66,400 | 24/29 ; 41/35 ; 25/25 ms |
| echo | 10,000 | 1 | 67,024 / 68,071 | 60,975 / 58,752 | 57,522 / 60,026 | 186/213 ; 244/204 ; 203/186 ms |
| echo | 100 | 4 | 342,438 / 353,431 | 453,536 / 378,048 | 467,534 / 424,456 | 4.2/2.5 ; 0.7/2.5 ; 1.8/2.2 ms |
| echo | 1,000 | 4 | 271,842 / 264,810 | 270,514 / 340,426 | 306,764 / 335,376 | 12/12 ; 12/8.8 ; 12/8.3 ms |
| echo | 10,000 | 4 | 205,078 / 249,227 | 231,806 / 206,939 | 188,997 / 187,953 | 102/79 ; 85/106 ; 67/106 ms |
| fan-out | 100 | 1 | 496,012 / 567,587 | 237,432 / 327,614 | 570,208 / 558,915 | 3.0/2.6 ; 5.0/1.7 ; 3.2/2.4 ms |
| fan-out | 1,000 | 1 | 429,569 / 353,249 | 272,442 / 245,480 | 458,023 / 344,898 | 20/29 ; 20/27 ; 16/21 ms |
| fan-out | 5,000 | 1 | 382,437 / 384,377 | 287,545 / 210,080 | 260,012 / 341,284 | 96/92 ; 109/116 ; 67/115 ms |
| fan-out | 100 | 4 | 656,755 / 270,401 | 492,980 / 337,941 | 650,749 / 591,866 | 6.7/14 ; 6.0/9.0 ; 6.8/6.9 ms |
| fan-out | 1,000 | 4 | 897,783 / 870,307 | 454,408 / 466,362 | 1,095,044 / 793,848 | 15/18 ; 22/17 ; 16/19 ms |
| fan-out | 5,000 | 4 | 1,195,543 / 725,097 | 534,570 / 568,790 | 789,848 / 1,043,122 | 47/73 ; 68/73 ; 53/34 ms |

What it says: io_uring gives more echoes with 100 connections (1.3 to 2 times, with shorter
tails), about the same at 1,000 to 10,000, and with writes tried at once it loses fan-out
(a woken subscriber's writer waits for the loop's next turn, which is now a system call); with
every write through the ring fan-out is even or ahead up to 1,000 subscribers and behind at
5,000. No setting wins everywhere, so `io: "auto"` stays epoll and io_uring is there to be
asked for (`io: "uring"`, `ZYTH_NET_IO=uring`); to be measured again on a quiet machine.

## Windows (event loops on IOCP against a thread per connection)

Measured 2026-12-21 on the same machine's Windows 11 side (STATUS item 161): `zyth.exe` built
with `scripts/cross-build.sh x86_64-pc-windows-gnu`, the server pinned to cores 0 (1 core) or 0-3
(4 cores), the load client (`load.cpp` built for Windows: WSAPoll instead of epoll) on cores 8-15,
both on the Windows side over 127.0.0.1, started from WSL by `run_windows.sh`. **Zyth loops**:
one loop per core, each waiting on an I/O completion port with an AFD poll per socket (mio).
**Zyth threads**: `ZYTH_NET_IO=threads`. Other jobs were running on the machine: the same cell
varied by up to 40% between runs (fan-out, 5,000 subscribers on 4 cores: 464k, 743k and 804k
for the loops). Loops from the final build; threads from the run before it (the thread code did
not change), "failed" where the client connected but got no messages in 10 s.

Echo:

| conns | cores | Zyth loops | Zyth threads | loops p50 / p99 | threads p50 / p99 |
|---:|---:|---:|---:|---|---|
| 10 | 1 | 82,985 | 75,094 | 126 / 211 µs | 38 / 188 µs |
| 100 | 1 | 81,161 | 78,522 | 1.39 / 2.15 ms | 49 / 497 µs |
| 1,000 | 1 | 62,522 | 66,936 | 16 / 32 ms | 0.25 / 223 ms |
| 10,000 | 1 | 34,888 | failed (earlier run: 51,984) | 280 / 356 ms | (13 / 21 ms) |
| 10 | 4 | 200,899 | 200,872 | 46 / 99 µs | 45 / 121 µs |
| 100 | 4 | 214,794 | 225,685 | 475 / 911 µs | 62 / 537 µs |
| 1,000 | 4 | 187,236 | 211,615 | 5.9 / 10 ms | 0.17 / 13 ms |
| 10,000 | 4 | 146,722 | failed (earlier run: 168,787) | 66 / 84 ms | (1.5 / 88 ms) |

Fan-out:

| subscribers | cores | Zyth loops | Zyth threads | loops p50 / p99 | threads p50 / p99 |
|---:|---:|---:|---:|---|---|
| 100 | 1 | 470,319 | 250,465 | 0.84 / 1.29 ms | 1.10 / 1.83 ms |
| 1,000 | 1 | 380,248 | 54,351 | 9.9 / 25 ms | 17 / 30 ms |
| 5,000 | 1 | 258,801 | failed (both runs) | 73 / 151 ms | |
| 100 | 4 | 981,839 | 339,861 | 0.36 / 1.05 ms | 0.47 / 1.16 ms |
| 1,000 | 4 | 857,123 | 117,208 | 4.0 / 15 ms | 8.4 / 15 ms |
| 5,000 | 4 | 463,715 | 93,465 | 38 / 93 ms | 53 / 76 ms |

What it says:

- Fan-out: the loops deliver 1.9 to 7.3 times what threads do, and keep serving 5,000
  subscribers on 1 core where the thread server delivered nothing.
- Echo: even up to 100 connections; from 1,000 up the loops do 0.7 to 0.9 times the thread
  server's round trips (counting its earlier run at 10,000), with a much shorter tail at 1,000
  connections on 1 core (p99 32 ms against 223 ms: the thread server serves some connections
  far more often than others, hence its small p50). Why: mio's readiness on Windows is an AFD
  poll that ends with each event, so every wait for a socket sends a new poll to the kernel (one
  call more per message than a blocking `recv` on a thread). Running every task the last poll
  woke before polling again (so that no socket's poll is sent without the event its task waits
  for, then cancelled and sent again) raised 1,000 connections on 1 core from 47.6k to 62.5k (one run each, so within the noise above only roughly).
  A completion-based path (`WSARecv` into buffers the loop owns, STATUS item 161's second step)
  would save that call; it is not built.
- Windows' loopback is slower than Linux's here (the same cells on Linux: 2.5 to 4.5 times these
  numbers), so compare the columns of one table, not across tables.

Run it (from WSL; `zig c++ -O2 -target x86_64-windows-gnu load.cpp -lws2_32 -o load.exe`):

```sh
WIN=/mnt/c/Users/Public/zyth-test/bench ZYTH_EXE=zyth.exe LOAD_EXE=load.exe ./run_windows.sh echo 1000 10 4
```

## Live aircraft (STATUS item 205)

Measured 2026-12-21 on the same machine (other jobs were running on it; runs of one cell varied
by up to 2x in the tail). `live_server.zyth` (Zyth with the event loops) flies 15,000 invented
aircraft: every second a tenth of them report (a `zyth.net.pack` delta of 1,500 records, 14.3 kB
with `compress: true`), every ten seconds all of them (a delta of every change, 117 kB) and a
keyframe (117 kB; 345 kB without compression). Each message is encoded once and the same frame is
published to every subscriber of `/live`. `live_load.cpp` opens the connections; 5% of them do
the handshake and never read again ("stalled"), the others read everything and time each message
against the time the server wrote into its header (same machine, same clock). The server is on
cores 0-3 (or core 0), the client on cores 8-15 with 8 threads; each run measures 30 s (60 s where
it says so) after every client is connected, so each fast client gets 3 or 6 of the 10-second
bursts. "Server CPU" is the server process's user and system time over the run (the kernel's
copies of every frame to every socket included), per second of the run.

| conns | server | stalled clients | keyframes p50 / p99 | 10 s deltas p50 / p99 | 1 s deltas p50 / p99 | every fast client got all | server CPU | server RSS (peak) | kernel TCP memory (peak) |
|---:|---|---|---|---|---|---|---:|---:|---:|
| 1,000 | 4 cores, defaults | 50, kept (`drop_oldest`, 4 MiB) | 25 / 318 ms | 13 / 76 ms | 2.1 / 7.6 ms | yes (34 each) | 5% of a core | 42 MB (71) | 58 MB |
| 5,000 | 4 cores, defaults | 250, kept | 109 / 1,045 ms | 76 / 497 ms | 14 / 149 ms | yes (35) | 22% | 56 MB (225) | 718 MB |
| 5,000 | 1 core, defaults | 250, kept | 192 / 1,309 ms | 143 / 450 ms | 31 / 328 ms | 34 to 35 (a few dropped) | 16% | 157 MB (223) | 609 MB |
| 1,000 | 4 cores, `send_buffer: 256 KiB`, `slow: "close"`, 1 MiB, 60 s | 50, all cut off | 21 / 303 ms | 13 / 47 ms | 2.1 / 20 ms | yes (67) | 6% | 40 MB (70) | 39 MB |
| 5,000 | the same, 60 s | 250, all cut off | 70 / 934 ms | 49 / 287 ms | 9.7 / 190 ms | yes (68) | 20% | 52 MB (224) | 618 MB |
| 5,000 | `send_buffer: 256 KiB`, `drop_oldest`, 1 MiB | 250, kept | 86 / 1,175 ms | 53 / 342 ms | 7.9 / 240 ms | yes (35) | 18% | 50 MB (223) | 798 MB |
| 5,000 | defaults, no periodic keyframe (`ZT_KEYS=0`) | 250, kept | (joins only) | 30 / 81 ms | 8.9 / 44 ms | yes (32) | 14% | 64 MB (235) | 214 MB |
| 5,000 | defaults, `ZT_COMPRESS=0` (first client, see below) | 250, kept | 588 / 1,631 ms | 366 / 1,475 ms | 23 / 653 ms | 33 to 36 | 42% | 48 MB (523) | 1,601 MB |

(In the stalled-client runs the stalled clients' receive buffers were 64 KiB, `RCVBUF=65536`, as
a remote client's would not be in this machine's memory; with the defaults their buffers here
are this machine's too. The `ZT_COMPRESS=0` row is from the first version of the load client,
which kept up to 1 MiB of read buffer per connection; the other rows are from the final one.)

What it says:

- A stalled page does not hold up the others: in every run every fast client got its messages
  (all of them on 4 cores; on 1 core a few fast clients lost one or two to `drop_oldest` in the
  10-second bursts), and the stalled ones were left behind or cut off by the route's policy. Each
  subscriber has its own queue and writer, and a queue holds shared frames, so the server's own
  memory stays small (50 to 60 MB, peaks of about 225 MB at 5,000 while a burst is queued).
- The server's CPU is not the limit (5 to 22% of one core on average; a publish of 15,000
  aircraft to 5,000 subscribers takes 15 to 23 ms of the publisher's time, the encoding
  included). The tail is the 10-second burst itself: at 5,000 pages one full delta plus one
  keyframe is 1.17 GB to push through loopback; the keyframe waits behind the delta in each
  queue, hence its p99 of about 1 s. Sending keyframes only to pages that join (and to pages that
  missed a message) halves the burst: the 10-second deltas' p99 goes from 497 to 81 ms and the
  1-second ones' from 149 to 44 ms.
- What grows with stalled clients is the kernel's memory, not the program's: Linux lets a
  socket's send buffer grow to 4 MB here (`net.ipv4.tcp_wmem`), so `max_buffer` is reached only
  after that is full, and over loopback the stalled clients' receive buffers (up to 32 MB here)
  count too. Near `tcp_mem`'s pressure mark (1,495 MB on this machine) every socket slows:
  without compression the kernel's TCP memory passed the mark (1,601 MB) and the tail tripled.
  (One early 5,000-connection run, with the first load client and the kernel's memory not
  measured, had fast clients get 15 to 32 of 34 messages and 1-second deltas a p99 of 19.6 s; it
  did not happen again in four more runs, so its cause is not known for sure.) `send_buffer: 256 KiB` on the route
  caps the kernel's share per page; with it and `slow: "close"` all 250 stalled clients were cut
  off within the 60 s run and the fast ones kept their latency. Compression (`compress: true`,
  117 kB instead of 345 kB a keyframe) is what keeps 5,000 pages under the mark here.

Run it (`g++ -O2 -std=c++20 -pthread live_load.cpp -o live_load`):

```sh
# CONNS SECONDS STALLED_PERCENT; env ZT_SLOW, ZT_BUFFER, ZT_SNDBUF, ZT_COMPRESS, ZT_KEYS,
# ZT_AIRCRAFT, CORES (1 or 4), RCVBUF (the stalled clients' receive buffer)
ZYTH=path/to/release/zyth ./run_live.sh 5000 30 5
ZT_SNDBUF=262144 RCVBUF=65536 ZT_SLOW=close ZT_BUFFER=1048576 ./run_live.sh 5000 60 5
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
ZT_COMPRESS=1 zyth run client.zyth   # and again without ZT_COMPRESS, and with ZT_COMPRESS=context
# (echo.zyth takes ZT_COMPRESS=context too: context takeover, STATUS item 158)
```

Result (2026-12-09): the server passes all 517 cases; the client passes all 517 with compression
(and the 301 that do not test compression without it). Every case is OK apart from 3
informational and 2 non-strict ones (6.4.3, 6.4.4: bad UTF-8 in the middle of a frame is found
when the frame is complete). With context takeover (2026-12-22, `ZT_COMPRESS=context` for both
programs; the fuzzingserver run with `-p 127.0.0.1:9002:9002` instead of `--network host` when
port 8080 is taken here): the server 517 cases and the client 517 cases, each 512 OK, 3
informational, 2 non-strict. The Windows build's loop server (2026-12-21, run from WSL against
the Windows side) gives the same: 512 OK, 3 informational, 2 non-strict.

## Context takeover with small windows (STATUS item 158, 2026-12-23)

tests/app/sockets/py_window.py (Python's zlib, one decompressor per connection, so a
back-reference past the window fails) against tests/app/sockets/window.zyth (`compress:
"context"` echo): 300 messages of about 1.1 kB, much like each other, one connection per row,
the server's compressed answers counted on the wire. Before this, a window under 15 bits got no
context takeover from Zyth, and messages longer than the window went uncompressed.

| server window | context takeover | bytes for 300 answers | time for 300 round trips |
|---:|---|---:|---:|
| 9 bits | yes (zlib-rs) | 26,575 | 0.035 s |
| 10 bits | yes (zlib-rs) | 12,568 | 0.035 s |
| 12 bits | yes (zlib-rs) | 8,490 | 0.033 s |
| 15 bits | yes (miniz) | 9,768 | 0.038 s |
| 10 bits | no | 333,100 (messages longer than the window go plain) | 0.036 s |
| 15 bits | no | 15,767 | 0.042 s |

The echo and fan-out benchmarks above use no compression, and the live fan-out sends one frame
to every subscriber (no context), so they were not rerun for this.
