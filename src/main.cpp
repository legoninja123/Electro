#include "bridge.h"
#include "renderer.h"
#include "scene.h"
#include "vk_context.h"

#define GLFW_INCLUDE_NONE
#include <GLFW/glfw3.h>
#include <glm/gtc/matrix_transform.hpp>

#include <chrono>
#include <cmath>
#include <cstring>
#include <string>

void loadTestScene(Scene& scene, int grid, int subdiv);

struct Options {
    bool validation = false;
    bool testScene = true;
    int grid = 24;
    int subdiv = 6;
    int width = 1600, height = 900;
    uint16_t port = 52790;
    std::string capture;
    int captureFrames = 90;
    bool waitBridge = false;
    bool taa = true;
    VkPresentModeKHR present = VK_PRESENT_MODE_MAILBOX_KHR;
};

struct App {
    Options opt;
    GLFWwindow* window = nullptr;
    VkContext ctx;
    Scene scene;
    Renderer renderer;
    Bridge bridge;
    FrameInput frame;

    // free camera (Blender convention: Z up)
    glm::vec3 camPos{-14.0f, -16.0f, 7.0f};
    float yaw = 0.85f, pitch = -0.28f;
    float fovY = 0.75f;
    bool followBridge = true;
    bool hasBridgeCamera = false;
    glm::mat4 bridgeView{1.0f};
    float bridgeFov = 0.75f, bridgeNear = 0.05f;
    bool bridgeHasScene = false;
    double lastMouseX = 0, lastMouseY = 0;
    bool rightDown = false;
    bool swapchainDirty = false;
};

// ------------------------------------------------------------------ bridge messages
struct Reader {
    const uint8_t* p;
    size_t left;
    bool ok = true;
    template <typename T>
    T get() {
        T v{};
        if (left < sizeof(T)) {
            ok = false;
            return v;
        }
        memcpy(&v, p, sizeof(T));
        p += sizeof(T);
        left -= sizeof(T);
        return v;
    }
    void read(void* dst, size_t n) {
        if (left < n) {
            ok = false;
            return;
        }
        memcpy(dst, p, n);
        p += n;
        left -= n;
    }
};

static void handleMessage(App& app, BridgeMessage& m) {
    Reader r{m.data.data(), m.data.size()};
    switch (m.type) {
        case MSG_CONNECTED:
            break;
        case MSG_DISCONNECTED:
            app.hasBridgeCamera = false;
            break;
        case MSG_CLEAR:
            app.scene.clear();
            app.renderer.resetHistory();
            break;
        case MSG_MESH: {
            uint32_t id = r.get<uint32_t>();
            Material mat;
            r.read(&mat.baseColor, 16);
            mat.metallic = r.get<float>();
            mat.roughness = r.get<float>();
            r.read(&mat.emission, 12);
            mat.flags = r.get<uint32_t>();
            uint32_t n = r.get<uint32_t>();
            std::vector<float> pos((size_t)n * 3), nrm((size_t)n * 3);
            r.read(pos.data(), pos.size() * 4);
            r.read(nrm.data(), nrm.size() * 4);
            if (r.ok) app.scene.submitMesh(id, mat, std::move(pos), std::move(nrm));
            break;
        }
        case MSG_REMOVE_MESH:
            app.scene.removeMesh(r.get<uint32_t>());
            break;
        case MSG_INSTANCES: {
            uint32_t n = r.get<uint32_t>();
            std::vector<InstanceDesc> list(n);
            for (auto& i : list) {
                i.id = r.get<uint32_t>();
                i.meshId = r.get<uint32_t>();
                r.read(&i.model[0][0], 64);
            }
            if (r.ok) {
                app.scene.setInstances(std::move(list));
                app.bridgeHasScene = true;
            }
            break;
        }
        case MSG_CAMERA: {
            r.read(&app.bridgeView[0][0], 64);
            app.bridgeFov = r.get<float>();
            app.bridgeNear = std::max(r.get<float>(), 0.001f);
            app.hasBridgeCamera = r.ok;
            break;
        }
        case MSG_LIGHTING: {
            glm::vec3 dir, col, amb;
            r.read(&dir, 12);
            r.read(&col, 12);
            float strength = r.get<float>();
            r.read(&amb, 12);
            float exposure = r.get<float>();
            uint32_t hasSun = r.get<uint32_t>();
            if (!r.ok) break;
            if (hasSun) {
                app.frame.sunDir = dir;
                app.frame.sunColor = col;
                app.frame.sunIntensity = strength;
            } else {
                app.frame.sunIntensity = 0.0f;
            }
            app.frame.ambient = amb;
            app.frame.exposure = exposure;
            break;
        }
        default:
            break;
    }
}

// ------------------------------------------------------------------ input
static glm::vec3 forwardDir(const App& a) {
    return {std::cos(a.pitch) * std::cos(a.yaw), std::cos(a.pitch) * std::sin(a.yaw), std::sin(a.pitch)};
}

static void keyCallback(GLFWwindow* w, int key, int, int action, int) {
    App& a = *(App*)glfwGetWindowUserPointer(w);
    if (action != GLFW_PRESS) return;
    switch (key) {
        case GLFW_KEY_ESCAPE: glfwSetWindowShouldClose(w, 1); break;
        case GLFW_KEY_1: a.frame.debugMode = DEBUG_LIT; a.renderer.resetHistory(); break;
        case GLFW_KEY_2: a.frame.debugMode = DEBUG_MESHLETS; a.renderer.resetHistory(); break;
        case GLFW_KEY_3: a.frame.debugMode = DEBUG_NORMALS; a.renderer.resetHistory(); break;
        case GLFW_KEY_T: a.frame.taa = !a.frame.taa; break;
        case GLFW_KEY_C: a.frame.freezeCulling = !a.frame.freezeCulling; break;
        case GLFW_KEY_F: a.followBridge = !a.followBridge; break;
        case GLFW_KEY_V:
            a.opt.present = a.opt.present == VK_PRESENT_MODE_IMMEDIATE_KHR ? VK_PRESENT_MODE_MAILBOX_KHR
                            : a.opt.present == VK_PRESENT_MODE_MAILBOX_KHR ? VK_PRESENT_MODE_FIFO_KHR
                                                                           : VK_PRESENT_MODE_IMMEDIATE_KHR;
            a.swapchainDirty = true;
            break;
        default: break;
    }
}

static void updateFreeCamera(App& a, float dt) {
    GLFWwindow* w = a.window;
    double mx, my;
    glfwGetCursorPos(w, &mx, &my);
    bool rd = glfwGetMouseButton(w, GLFW_MOUSE_BUTTON_RIGHT) == GLFW_PRESS;
    if (rd && a.rightDown) {
        a.yaw -= (float)(mx - a.lastMouseX) * 0.0025f;
        a.pitch -= (float)(my - a.lastMouseY) * 0.0025f;
        a.pitch = glm::clamp(a.pitch, -1.55f, 1.55f);
    }
    if (rd) a.followBridge = false;
    a.rightDown = rd;
    a.lastMouseX = mx;
    a.lastMouseY = my;

    glm::vec3 f = forwardDir(a);
    glm::vec3 right = glm::normalize(glm::cross(f, glm::vec3(0, 0, 1)));
    glm::vec3 move(0.0f);
    if (glfwGetKey(w, GLFW_KEY_W) == GLFW_PRESS) move += f;
    if (glfwGetKey(w, GLFW_KEY_S) == GLFW_PRESS) move -= f;
    if (glfwGetKey(w, GLFW_KEY_D) == GLFW_PRESS) move += right;
    if (glfwGetKey(w, GLFW_KEY_A) == GLFW_PRESS) move -= right;
    if (glfwGetKey(w, GLFW_KEY_E) == GLFW_PRESS) move.z += 1;
    if (glfwGetKey(w, GLFW_KEY_Q) == GLFW_PRESS) move.z -= 1;
    if (glm::length(move) > 0) {
        a.followBridge = false;
        float speed = glfwGetKey(w, GLFW_KEY_LEFT_SHIFT) == GLFW_PRESS ? 40.0f : 8.0f;
        a.camPos += glm::normalize(move) * speed * dt;
    }
}

static bool recreateSwapchain(App& a) {
    int w = 0, h = 0;
    glfwGetFramebufferSize(a.window, &w, &h);
    if (w == 0 || h == 0) return false;
    vkDeviceWaitIdle(a.ctx.device);
    if (!a.ctx.createSwapchain((uint32_t)w, (uint32_t)h, a.opt.present)) return false;
    a.renderer.onSwapchainRecreated();
    return true;
}

static const char* presentName(VkPresentModeKHR m) {
    switch (m) {
        case VK_PRESENT_MODE_IMMEDIATE_KHR: return "immediate";
        case VK_PRESENT_MODE_MAILBOX_KHR: return "mailbox";
        default: return "vsync";
    }
}

static Options parseArgs(int argc, char** argv) {
    Options o;
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        auto next = [&]() -> const char* { return i + 1 < argc ? argv[++i] : ""; };
        if (a == "--validation") o.validation = true;
        else if (a == "--no-test-scene") o.testScene = false;
        else if (a == "--grid") o.grid = std::max(1, atoi(next()));
        else if (a == "--subdiv") o.subdiv = std::clamp(atoi(next()), 1, 8);
        else if (a == "--width") o.width = atoi(next());
        else if (a == "--height") o.height = atoi(next());
        else if (a == "--port") o.port = (uint16_t)atoi(next());
        else if (a == "--capture") o.capture = next();
        else if (a == "--capture-frames") o.captureFrames = atoi(next());
        else if (a == "--wait-bridge") o.waitBridge = true;
        else if (a == "--vsync") o.present = VK_PRESENT_MODE_FIFO_KHR;
        else if (a == "--uncapped") o.present = VK_PRESENT_MODE_IMMEDIATE_KHR;
        else if (a == "--no-taa") o.taa = false;
    }
    return o;
}

int main(int argc, char** argv) {
    App app;
    app.opt = parseArgs(argc, argv);
    app.frame.taa = app.opt.taa;

    if (!glfwInit()) return 1;
    glfwWindowHint(GLFW_CLIENT_API, GLFW_NO_API);
    app.window = glfwCreateWindow(app.opt.width, app.opt.height, "Blender RT", nullptr, nullptr);
    glfwSetWindowUserPointer(app.window, &app);
    glfwSetKeyCallback(app.window, keyCallback);

    if (!app.ctx.init(app.window, app.opt.validation)) return 1;
    int fbw, fbh;
    glfwGetFramebufferSize(app.window, &fbw, &fbh);
    app.ctx.createSwapchain((uint32_t)fbw, (uint32_t)fbh, app.opt.present);
    app.scene.init(&app.ctx);
    app.renderer.init(&app.ctx);
    app.bridge.start(app.opt.port);

    if (app.opt.testScene && !app.opt.waitBridge) loadTestScene(app.scene, app.opt.grid, app.opt.subdiv);

    auto last = std::chrono::high_resolution_clock::now();
    double titleTimer = 0;
    int frames = 0, readyFrames = 0;
    uint64_t frameIndex = 0;
    float cpuMsAccum = 0;

    while (!glfwWindowShouldClose(app.window)) {
        glfwPollEvents();
        auto now = std::chrono::high_resolution_clock::now();
        float dt = std::chrono::duration<float>(now - last).count();
        last = now;

        BridgeMessage msg;
        while (app.bridge.poll(msg)) handleMessage(app, msg);

        updateFreeCamera(app, dt);
        if (app.followBridge && app.hasBridgeCamera) {
            app.frame.view = app.bridgeView;
            app.frame.fovY = app.bridgeFov;
            app.frame.nearZ = app.bridgeNear;
        } else {
            app.frame.view = glm::lookAt(app.camPos, app.camPos + forwardDir(app), glm::vec3(0, 0, 1));
            app.frame.fovY = app.fovY;
            app.frame.nearZ = 0.05f;
        }

        if (app.swapchainDirty) {
            if (!recreateSwapchain(app)) {
                glfwWaitEvents();
                continue;
            }
            app.swapchainDirty = false;
        }

        auto cpuStart = std::chrono::high_resolution_clock::now();
        app.scene.update(frameIndex);
        bool ok = app.renderer.drawFrame(app.scene, app.frame);
        cpuMsAccum += std::chrono::duration<float, std::milli>(std::chrono::high_resolution_clock::now() - cpuStart).count();
        frameIndex++;
        if (!ok) app.swapchainDirty = true;

        int w, h;
        glfwGetFramebufferSize(app.window, &w, &h);
        if ((uint32_t)w != app.ctx.swapExtent.width || (uint32_t)h != app.ctx.swapExtent.height) app.swapchainDirty = true;

        // capture mode (used for automated testing)
        if (!app.opt.capture.empty()) {
            bool sceneReady = app.scene.pendingBuilds() == 0 && app.scene.instanceCount() > 0 &&
                              (!app.opt.waitBridge || app.bridgeHasScene);
            if (sceneReady) readyFrames++;
            if (readyFrames == app.opt.captureFrames) app.renderer.requestCapture(app.opt.capture);
            if (app.renderer.captureDone()) {
                printf("STATS gpu_ms=%.3f visible_meshlets=%u visible_tris=%u scene_tris=%llu instances=%zu meshes=%zu\n",
                       app.renderer.gpuMs, app.renderer.visibleMeshlets, app.renderer.visibleTriangles,
                       (unsigned long long)app.scene.totalTriangles(), app.scene.instanceCount(), app.scene.meshCount());
                fflush(stdout);
                break;
            }
        }

        frames++;
        titleTimer += dt;
        if (titleTimer > 0.5) {
            char title[512];
            snprintf(title, sizeof(title),
                     "Blender RT | %.0f fps | GPU %.2f ms | CPU %.2f ms | visible %.2fM tris / %u meshlets | scene %.1fM tris, "
                     "%zu inst | %s%s%s | %s",
                     frames / titleTimer, app.renderer.gpuMs, cpuMsAccum / frames, app.renderer.visibleTriangles / 1e6,
                     app.renderer.visibleMeshlets, app.scene.totalTriangles() / 1e6, app.scene.instanceCount(),
                     app.bridge.connected() ? "Blender connected" : "Blender not connected",
                     app.frame.taa ? " | TAA" : " | TAA off", app.frame.freezeCulling ? " | CULL FROZEN" : "",
                     presentName(app.ctx.presentMode));
            glfwSetWindowTitle(app.window, title);
            titleTimer = 0;
            frames = 0;
            cpuMsAccum = 0;
        }
    }

    vkDeviceWaitIdle(app.ctx.device);
    app.bridge.stop();
    app.scene.destroy();
    app.renderer.destroy();
    app.ctx.destroy();
    glfwDestroyWindow(app.window);
    glfwTerminate();
    return 0;
}
