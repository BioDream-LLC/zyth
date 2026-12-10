// Benchmark peer: uWebSockets echo (/echo) and fan-out (/room) servers, no TLS, no compression.
#include "App.h"
#include <cstdlib>
struct D {};
int main(int argc, char **argv) {
    int port = argc > 1 ? atoi(argv[1]) : 9100;
    uWS::App *app = new uWS::App();
    app->ws<D>("/echo", {
        .compression = uWS::DISABLED, .maxPayloadLength = 16 * 1024 * 1024, .idleTimeout = 0,
        .maxBackpressure = 64 * 1024 * 1024,
        .message = [](auto *ws, std::string_view m, uWS::OpCode op) { ws->send(m, op); },
    }).ws<D>("/room", {
        .compression = uWS::DISABLED, .maxPayloadLength = 16 * 1024 * 1024, .idleTimeout = 0,
        .maxBackpressure = 64 * 1024 * 1024,
        .open = [](auto *ws) { ws->subscribe("room"); },
        .message = [app](auto *ws, std::string_view m, uWS::OpCode op) { app->publish("room", m, op); },
    }).listen(port, [port](auto *t) { if (!t) { fprintf(stderr, "cannot listen on %d\n", port); exit(1); } }).run();
}
