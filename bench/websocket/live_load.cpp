// Load client for live aircraft data (STATUS item 205): CONNS WebSocket subscribers of /live,
// SLOW percent of them stalled (they do the handshake and never read again), the others read
// every message and time it against the time the server wrote into it (zyth.net.pack's header,
// microseconds since 1970: server and client run on the same machine and clock).
//   live_load HOST PORT CONNS SECONDS THREADS SLOW_PERCENT [STALLED_RCVBUF]
// Prints one line per kind of message (keyframes, deltas of 5,000 records or more, smaller
// deltas): how many the fast clients got, p50 / p99 / max delivery latency; then how many fast
// clients got every message, and how many stalled ones the server cut off.
// Linux (epoll); built with `g++ -O2 -std=c++20 -pthread live_load.cpp -o live_load`.
#include <arpa/inet.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/epoll.h>
#include <sys/socket.h>
#include <unistd.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

static long now_us() { return std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::system_clock::now().time_since_epoch()).count(); }

struct C { int fd; std::string in; size_t at = 0; long msgs = 0; bool slow = false, gone = false; };
static std::atomic<int> connected{0}, slow_n{0};
static std::atomic<bool> stop{false};
static std::atomic<long> start_us{0};

static void wr(int fd, const std::string &s) { size_t o = 0; while (o < s.size()) { long r = write(fd, s.data() + o, s.size() - o); if (r <= 0) return; o += r; } }

// rcvbuf: a stalled client's receive buffer (0: the kernel's own). Over loopback a stalled
// client's buffer is this machine's memory too; a remote client's would not be.
static bool open_ws(const char *host, int port, int *out, int rcvbuf) {
    int fd = socket(AF_INET, SOCK_STREAM, 0);
    if (rcvbuf > 0) setsockopt(fd, SOL_SOCKET, SO_RCVBUF, &rcvbuf, sizeof rcvbuf);
    sockaddr_in a{}; a.sin_family = AF_INET; a.sin_port = htons(port); inet_pton(AF_INET, host, &a.sin_addr);
    if (connect(fd, (sockaddr *)&a, sizeof a) < 0) { close(fd); return false; }
    int one = 1; setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof one);
    char req[512];
    snprintf(req, sizeof req, "GET /live HTTP/1.1\r\nHost: %s:%d\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\nSec-WebSocket-Version: 13\r\n\r\n", host, port);
    wr(fd, req);
    std::string h; char b;
    while (h.size() < 4 || h.compare(h.size() - 4, 4, "\r\n\r\n")) { if (read(fd, &b, 1) != 1) { close(fd); return false; } h.push_back(b); }
    if (h.find(" 101 ") == std::string::npos) { close(fd); return false; }
    fcntl(fd, F_SETFL, O_NONBLOCK);
    *out = fd;
    return true;
}

// latencies by kind: 0 keyframe, 1 big delta, 2 small delta
struct Lat { std::vector<long> v[3]; };

static void take(C &c, Lat &l) {
    for (;;) {
        const unsigned char *p = (const unsigned char *)c.in.data() + c.at;
        size_t have = c.in.size() - c.at;
        if (have < 2) break;
        size_t len = p[1] & 127, at = 2;
        if (len == 126) { if (have < 4) break; len = (p[2] << 8) | p[3]; at = 4; }
        else if (len == 127) { if (have < 10) break; len = 0; for (int i = 2; i < 10; i++) len = len << 8 | p[i]; at = 10; }
        if (have < at + len) break;
        int op = p[0] & 15;
        const unsigned char *m = p + at;
        if (op == 8) c.gone = true;
        if (op == 2 && len >= 40 && m[0] == 'Z' && m[1] == 'P' && m[2] == 'K') {
            unsigned long t = 0; for (int i = 7; i >= 0; i--) t = t << 8 | m[32 + i];
            unsigned count = m[20] | m[21] << 8 | m[22] << 16 | (unsigned)m[23] << 24;
            if ((long)t >= start_us.load()) {
                int k = m[4] == 0 ? 0 : count >= 5000 ? 1 : 2;
                l.v[k].push_back(now_us() - (long)t);
                c.msgs++;
            }
        }
        c.at += at + len;
    }
    // keep only the part of a message not yet whole (thousands of connections: no big buffers)
    if (c.at == c.in.size()) { c.in.clear(); c.at = 0; if (c.in.capacity() > (256 << 10)) c.in.shrink_to_fit(); }
    else if (c.at > (64 << 10)) { c.in.erase(0, c.at); c.at = 0; }
}

int main(int argc, char **argv) {
    if (argc < 7) { fprintf(stderr, "live_load HOST PORT CONNS SECONDS THREADS SLOW_PERCENT\n"); return 2; }
    const char *host = argv[1]; int port = atoi(argv[2]), conns = atoi(argv[3]), secs = atoi(argv[4]), th = atoi(argv[5]);
    double slow_pct = atof(argv[6]);
    int stalled_rcvbuf = argc > 7 ? atoi(argv[7]) : 0;
    int every = slow_pct > 0 ? (int)(100.0 / slow_pct + 0.5) : 0;
    std::vector<Lat> lats(th);
    std::vector<std::vector<C *>> all(th);
    std::vector<std::thread> ts;
    for (int t = 0; t < th; t++) ts.emplace_back([&, t] {
        int ep = epoll_create1(0);
        std::vector<C *> &mine = all[t];
        for (int i = t; i < conns; i += th) {
            int fd;
            bool slow = every && i % every == every - 1;
            if (!open_ws(host, port, &fd, slow ? stalled_rcvbuf : 0)) continue;
            C *c = new C{fd};
            c->slow = slow;
            if (c->slow) slow_n++;
            else { epoll_event e{EPOLLIN, {.ptr = c}}; epoll_ctl(ep, EPOLL_CTL_ADD, fd, &e); }
            mine.push_back(c); connected++;
        }
        static thread_local char buf[1 << 16];
        epoll_event ev[256];
        while (!stop) {
            int n = epoll_wait(ep, ev, 256, 50);
            for (int i = 0; i < n; i++) {
                C *c = (C *)ev[i].data.ptr;
                for (;;) {
                    long r = read(c->fd, buf, sizeof buf);
                    if (r == 0) { c->gone = true; epoll_ctl(ep, EPOLL_CTL_DEL, c->fd, nullptr); break; }
                    if (r < 0) break;
                    c->in.append(buf, r);
                }
                take(*c, lats[t]);
            }
        }
    });
    long t0 = now_us();
    while (connected < conns && now_us() - t0 < 120000000) std::this_thread::sleep_for(std::chrono::milliseconds(100));
    // messages made from now on count (the join keyframes and earlier ones do not)
    std::this_thread::sleep_for(std::chrono::milliseconds(500));
    start_us = now_us();
    std::this_thread::sleep_for(std::chrono::seconds(secs));
    stop = true;
    for (auto &x : ts) x.join();
    // the stalled clients: did the server cut them off? (read what is there: an end or a close)
    int cut = 0, fast = 0, fast_gone = 0;
    long mn = -1, mx = 0;
    char buf[1 << 16];
    for (auto &v : all) for (C *c : v) {
        if (c->slow) {
            bool end = false;
            for (int k = 0; k < 100000; k++) {
                long r = read(c->fd, buf, sizeof buf);
                if (r == 0) { end = true; break; }
                if (r < 0) break;
            }
            if (end) cut++;
        } else {
            fast++;
            if (c->gone) fast_gone++;
            mn = mn < 0 ? c->msgs : std::min(mn, c->msgs);
            mx = std::max(mx, c->msgs);
        }
        close(c->fd);
    }
    const char *names[3] = {"keyframes", "deltas >= 5000", "deltas < 5000"};
    printf("connected %d (fast %d, stalled %d)\n", connected.load(), fast, slow_n.load());
    for (int k = 0; k < 3; k++) {
        std::vector<long> a; for (auto &l : lats) a.insert(a.end(), l.v[k].begin(), l.v[k].end());
        std::sort(a.begin(), a.end());
        if (a.empty()) { printf("  %-15s none\n", names[k]); continue; }
        printf("  %-15s %8zu delivered  p50 %7.2f ms  p99 %7.2f ms  max %7.2f ms\n", names[k], a.size(), a[a.size() / 2] / 1000.0, a[a.size() * 99 / 100] / 1000.0, a.back() / 1000.0);
    }
    printf("  fast clients: messages each %ld to %ld, closed by the server %d; stalled clients cut off %d of %d\n", mn, mx, fast_gone, cut, slow_n.load());
}
