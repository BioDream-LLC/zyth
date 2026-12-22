// WebSocket load client for the Zyth / Netty / uWebSockets comparison.
//   load echo   HOST PORT CONNS SECONDS THREADS   each connection keeps one 32-byte message in flight
//   load fanout HOST PORT CONNS SECONDS THREADS   CONNS subscribers on /room; connection 0 publishes,
//                                                  keeping 4 messages in flight (its own copies come back)
// Prints: connected, messages/s (echo: round trips; fanout: deliveries), p50/p99 latency in microseconds.
// Linux: epoll. Windows (for the Windows runs, run_windows.sh): WSAPoll over each thread's sockets;
// built with `zig c++ -O2 -target x86_64-windows-gnu load.cpp -lws2_32 -o load.exe`.
#ifdef _WIN32
#include <winsock2.h>
#include <ws2tcpip.h>
typedef SOCKET sock_t;
static long rd(sock_t fd, char *b, size_t n) { return recv(fd, b, (int)n, 0); }
static long wrs(sock_t fd, const char *b, size_t n) { return send(fd, b, (int)n, 0); }
static void cls(sock_t fd) { closesocket(fd); }
static void nonblock(sock_t fd) { u_long one = 1; ioctlsocket(fd, FIONBIO, &one); }
#else
#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/epoll.h>
#include <sys/socket.h>
#include <unistd.h>
#include <fcntl.h>
typedef int sock_t;
static long rd(sock_t fd, char *b, size_t n) { return read(fd, b, n); }
static long wrs(sock_t fd, const char *b, size_t n) { return write(fd, b, n); }
static void cls(sock_t fd) { close(fd); }
static void nonblock(sock_t fd) { fcntl(fd, F_SETFL, O_NONBLOCK); }
#endif
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>
using clk = std::chrono::steady_clock;
static long now_us() { return std::chrono::duration_cast<std::chrono::microseconds>(clk::now().time_since_epoch()).count(); }

struct C { sock_t fd; std::string in; long sent_at = 0; int inflight = 0; bool pub = false; };
static std::atomic<long> total{0};
static std::atomic<bool> stop{false}, go{false};
static std::atomic<int> connected{0};

static std::string frame(const char *p, size_t n) {
    std::string f; f.push_back((char)0x81); f.push_back((char)(0x80 | n));
    unsigned char k[4] = {1, 2, 3, 4}; f.append((char *)k, 4);
    for (size_t i = 0; i < n; i++) f.push_back(p[i] ^ k[i % 4]);
    return f;
}
static void wr(sock_t fd, const std::string &s) { size_t o = 0; while (o < s.size()) { long r = wrs(fd, s.data() + o, s.size() - o); if (r <= 0) return; o += r; } }

static bool open_ws(const char *host, int port, const char *path, sock_t *out) {
    sock_t fd = socket(AF_INET, SOCK_STREAM, 0);
    sockaddr_in a{}; a.sin_family = AF_INET; a.sin_port = htons(port); inet_pton(AF_INET, host, &a.sin_addr);
    if (connect(fd, (sockaddr *)&a, sizeof a) < 0) { cls(fd); return false; }
    int one = 1; setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, (const char *)&one, sizeof one);
    char req[512];
    snprintf(req, sizeof req, "GET %s HTTP/1.1\r\nHost: %s:%d\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\nSec-WebSocket-Version: 13\r\n\r\n", path, host, port);
    wr(fd, req);
    std::string h; char b;
    while (h.size() < 4 || h.compare(h.size() - 4, 4, "\r\n\r\n")) { if (rd(fd, &b, 1) != 1) { cls(fd); return false; } h.push_back(b); }
    if (h.find(" 101 ") == std::string::npos) { cls(fd); return false; }
    nonblock(fd);
    *out = fd;
    return true;
}

// whole messages in c.in: how many
static int take(C &c) {
    int n = 0;
    for (;;) {
        if (c.in.size() < 2) break;
        size_t len = (unsigned char)c.in[1] & 127, at = 2;
        if (len == 126) { if (c.in.size() < 4) break; len = ((unsigned char)c.in[2] << 8) | (unsigned char)c.in[3]; at = 4; }
        else if (len == 127) { if (c.in.size() < 10) break; len = 0; for (int i = 2; i < 10; i++) len = len << 8 | (unsigned char)c.in[i]; at = 10; }
        if (c.in.size() < at + len) break;
        int op = c.in[0] & 15;
        c.in.erase(0, at + len);
        if (op == 1 || op == 2) n++;
    }
    return n;
}

int main(int argc, char **argv) {
#ifdef _WIN32
    WSADATA wsa; WSAStartup(MAKEWORD(2, 2), &wsa);
#endif
    if (argc < 7) { fprintf(stderr, "load echo|fanout HOST PORT CONNS SECONDS THREADS\n"); return 2; }
    bool fan = !strcmp(argv[1], "fanout");
    const char *host = argv[2]; int port = atoi(argv[3]), conns = atoi(argv[4]), secs = atoi(argv[5]), th = atoi(argv[6]);
    const char msg[] = "0123456789abcdef0123456789abcdef";
    std::vector<std::vector<long>> lat(th);
    std::vector<std::thread> ts;
    for (int t = 0; t < th; t++) ts.emplace_back([&, t] {
#ifndef _WIN32
        int ep = epoll_create1(0);
#endif
        std::vector<C *> mine;
        for (int i = t; i < conns; i += th) {
            sock_t fd;
            if (!open_ws(host, port, fan ? "/room" : "/echo", &fd)) continue;
            C *c = new C{fd}; c->pub = fan && i == 0;
#ifndef _WIN32
            epoll_event e{EPOLLIN, {.ptr = c}}; epoll_ctl(ep, EPOLL_CTL_ADD, fd, &e);
#endif
            mine.push_back(c); connected++;
        }
        while (!go) std::this_thread::sleep_for(std::chrono::milliseconds(5));
        for (C *c : mine) {
            if (!fan) { c->sent_at = now_us(); wr(c->fd, frame(msg, 32)); }
            else if (c->pub) { for (int k = 0; k < 4; k++) wr(c->fd, frame(msg, 32)); c->inflight = 4; c->sent_at = now_us(); }
        }
        char buf[65536];
#ifdef _WIN32
        std::vector<WSAPOLLFD> pf(mine.size());
        for (size_t i = 0; i < mine.size(); i++) pf[i] = WSAPOLLFD{mine[i]->fd, POLLRDNORM, 0};
        std::vector<C *> ready;
#else
        epoll_event ev[256];
#endif
        while (!stop) {
#ifdef _WIN32
            ready.clear();
            if (WSAPoll(pf.data(), (ULONG)pf.size(), 50) > 0)
                for (size_t i = 0; i < pf.size(); i++) if (pf[i].revents) ready.push_back(mine[i]);
            int n = (int)ready.size();
#else
            int n = epoll_wait(ep, ev, 256, 50);
#endif
            for (int i = 0; i < n; i++) {
#ifdef _WIN32
                C *c = ready[i];
#else
                C *c = (C *)ev[i].data.ptr;
#endif
                for (;;) { long r = rd(c->fd, buf, sizeof buf); if (r <= 0) break; c->in.append(buf, r); }
                int got = take(*c);
                if (!got) continue;
                total += got;
                if (!fan) {
                    long t1 = now_us(); lat[t].push_back(t1 - c->sent_at);
                    c->sent_at = t1; wr(c->fd, frame(msg, 32));
                } else if (c->pub) {
                    long t1 = now_us();
                    for (int k = 0; k < got; k++) { lat[t].push_back(t1 - c->sent_at); wr(c->fd, frame(msg, 32)); }
                    c->sent_at = t1;
                }
            }
        }
        for (C *c : mine) cls(c->fd);
    });
    while (connected < conns) {
        static int waited = 0; std::this_thread::sleep_for(std::chrono::milliseconds(100));
        if (++waited > 600) break;
    }
    if (fan) std::this_thread::sleep_for(std::chrono::milliseconds(500));
    go = true;
    std::this_thread::sleep_for(std::chrono::seconds(1));  // warm up
    long t0 = total; std::this_thread::sleep_for(std::chrono::seconds(secs)); long t1 = total;
    stop = true;
    for (auto &x : ts) x.join();
    std::vector<long> all; for (auto &v : lat) all.insert(all.end(), v.begin(), v.end());
    std::sort(all.begin(), all.end());
    long p50 = all.empty() ? 0 : all[all.size() / 2], p99 = all.empty() ? 0 : all[all.size() * 99 / 100];
    printf("connected %d  msgs/s %.0f  p50 %ld us  p99 %ld us\n", connected.load(), (t1 - t0) / (double)secs, p50, p99);
}
