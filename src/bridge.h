#pragma once
#include <atomic>
#include <cstdint>
#include <deque>
#include <mutex>
#include <thread>
#include <vector>

// Wire protocol (little endian). Every message: u32 magic 'BRT1', u32 type, u64 payload size, payload.
enum BridgeMsg : uint32_t {
    MSG_HELLO = 1,
    MSG_MESH = 2,         // u32 meshId, f32 baseColor[4], f32 metallic, f32 roughness, f32 emission[3], u32 flags,
                          // i32 texBase, texMetal, texRough, texNormal, texEmission, u32 texChannels, f32 normalStrength,
                          // u32 cornerCount, f32 pos[3*n], f32 nrm[3*n], [f32 uv[2*n] if flags & MESH_HAS_UV]
    MSG_REMOVE_MESH = 3,  // u32 meshId
    MSG_INSTANCES = 4,    // u32 count, then per instance: u32 id, u32 meshId, f32 model[16] (column major)
    MSG_CAMERA = 5,       // f32 view[16] (column major, world->view), f32 fovY, f32 clipStart, u32 flags
    MSG_LIGHTING = 6,     // f32 sunDir[3], f32 sunColor[3], f32 sunStrength, f32 ambient[3], f32 exposure, u32 hasSun,
                          // [i32 hdriTexture, f32 hdriStrength, f32 hdriRotation]
    MSG_CLEAR = 7,
    MSG_TEXTURE = 8,         // u32 id, u32 width, u32 height, u32 format (TextureFormat), pixels (bottom row first)
    MSG_REMOVE_TEXTURE = 9,  // u32 id
    MSG_LIGHTS = 10,  // u32 count; per light: u32 type, f32 pos[3], f32 dir[3], f32 color[3], f32 power, f32 radius,
                      // f32 spotSize, f32 spotBlend, f32 sizeX, f32 sizeY, u32 shadow, f32 cutoff, (protocol 9) f32 tangent[3]
    MSG_FOG = 11,       // u32 count; per volume: f32 min[3], f32 max[3], f32 density, f32 color[3], f32 anisotropy
    MSG_VIEW = 12,      // u32 viewTransform, u32 look, f32 exposure, f32 gamma
    MSG_EMITTERS = 13,  // u32 count; per rectangle: u32 mesh id, f32 center[3], normal[3], tangent[3], size[2], radiance[3]
    MSG_CONNECTED = 100,     // internal
    MSG_DISCONNECTED = 101,  // internal
};
constexpr uint32_t kBridgeMagic = 0x31545242;  // "BRT1"
constexpr uint32_t kBridgeProtocol = 9;        // add-on protocol this renderer expects

struct BridgeMessage {
    uint32_t type = 0;
    std::vector<uint8_t> data;
};

class Bridge {
public:
    bool start(uint16_t port);
    void stop();
    bool poll(BridgeMessage& out);
    bool connected() const { return clientConnected.load(); }
    uint64_t bytesReceived() const { return bytes.load(); }

private:
    void run();
    void push(BridgeMessage&& m);

    std::thread thread;
    std::atomic<bool> running{false};
    std::atomic<bool> clientConnected{false};
    std::atomic<uint64_t> bytes{0};
    uintptr_t listenSock = ~uintptr_t(0);
    uintptr_t clientSock = ~uintptr_t(0);
    std::mutex mtx;
    std::deque<BridgeMessage> queue;
};
