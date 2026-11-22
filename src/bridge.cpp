#include "bridge.h"

#include <winsock2.h>
#include <ws2tcpip.h>

#include <algorithm>
#include <cstdio>
#include <cstring>

static bool recvAll(SOCKET s, void* dst, size_t size, std::atomic<uint64_t>& counter) {
    char* p = (char*)dst;
    while (size > 0) {
        int chunk = (int)std::min<size_t>(size, 1 << 20);
        int r = recv(s, p, chunk, 0);
        if (r <= 0) return false;
        p += r;
        size -= (size_t)r;
        counter += (uint64_t)r;
    }
    return true;
}

bool Bridge::start(uint16_t port) {
    WSADATA wsa;
    if (WSAStartup(MAKEWORD(2, 2), &wsa) != 0) return false;
    SOCKET ls = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
    if (ls == INVALID_SOCKET) return false;
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(port);
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);  // local machine only
    if (bind(ls, (sockaddr*)&addr, sizeof(addr)) != 0 || listen(ls, 1) != 0) {
        fprintf(stderr, "Bridge: cannot listen on 127.0.0.1:%u\n", port);
        closesocket(ls);
        return false;
    }
    listenSock = (uintptr_t)ls;
    running = true;
    thread = std::thread([this] { run(); });
    printf("Bridge listening on 127.0.0.1:%u\n", port);
    return true;
}

void Bridge::stop() {
    if (!running) return;
    running = false;
    closesocket((SOCKET)listenSock);
    if (clientSock != ~uintptr_t(0)) closesocket((SOCKET)clientSock);
    if (thread.joinable()) thread.join();
    WSACleanup();
}

void Bridge::push(BridgeMessage&& m) {
    std::lock_guard lock(mtx);
    queue.push_back(std::move(m));
}

bool Bridge::poll(BridgeMessage& out) {
    std::lock_guard lock(mtx);
    if (queue.empty()) return false;
    out = std::move(queue.front());
    queue.pop_front();
    return true;
}

void Bridge::run() {
    while (running) {
        SOCKET cs = accept((SOCKET)listenSock, nullptr, nullptr);
        if (cs == INVALID_SOCKET) continue;
        int one = 1;
        setsockopt(cs, IPPROTO_TCP, TCP_NODELAY, (const char*)&one, sizeof(one));
        int bufSize = 8 << 20;
        setsockopt(cs, SOL_SOCKET, SO_RCVBUF, (const char*)&bufSize, sizeof(bufSize));
        clientSock = (uintptr_t)cs;
        clientConnected = true;
        push({MSG_CONNECTED, {}});
        printf("Bridge: Blender connected\n");
        for (;;) {
            struct {
                uint32_t magic, type;
                uint64_t size;
            } header;
            if (!recvAll(cs, &header, sizeof(header), bytes)) break;
            if (header.magic != kBridgeMagic || header.size > (4ull << 30)) {
                fprintf(stderr, "Bridge: bad message header, dropping connection\n");
                break;
            }
            BridgeMessage m;
            m.type = header.type;
            m.data.resize((size_t)header.size);
            if (header.size && !recvAll(cs, m.data.data(), m.data.size(), bytes)) break;
            push(std::move(m));
        }
        closesocket(cs);
        clientSock = ~uintptr_t(0);
        clientConnected = false;
        push({MSG_DISCONNECTED, {}});
        printf("Bridge: Blender disconnected\n");
    }
}
