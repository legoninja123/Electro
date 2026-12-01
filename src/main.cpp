#include "app.h"
#ifdef _WIN32
#include <nlohmann/json.hpp>
#include <windows.h>  // (GetStdHandle / AttachConsole)
#endif
#include "policy.h"
#include "gui.h"
#include "editor.h"
#include "paths.h"
#include "robot_profile.h"
#include "urdf_fix.h"
#include <imgui.h>
#include <imgui_internal.h>
#include <deque>
#include <functional>
#include "physics_app.h"
#include "settings.h"

#define GLFW_INCLUDE_NONE
#include <GLFW/glfw3.h>
#include <glm/gtc/matrix_transform.hpp>

#include <algorithm>
#include <chrono>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

void loadTestScene(Scene& scene, TextureManager& textures, int grid, int subdiv);

static constexpr float kDeg = 3.14159265f / 180.0f;

// ------------------------------------------------------------------ App helpers
LightingInput App::currentLighting() const {
    if (bridge.connected() && blenderHasLighting && useBlenderLighting) {
        LightingInput l = blenderLighting;
        l.fromBlender = true;
        if (settings.emitterLights) l.lights.insert(l.lights.end(), emitterLights.begin(), emitterLights.end());
        return l;
    }
    LightingInput l;
    float az = sunAzimuth * kDeg, el = sunElevation * kDeg;
    glm::vec3 toSun(std::cos(el) * std::cos(az), std::cos(el) * std::sin(az), std::sin(el));
    l.sunDir = -toSun;
    l.sunColor = sunColor;
    l.sunIntensity = sunElevation > -5.0f ? sunStrength : 0.0f;
    l.sunAngle = sunAngleDeg * kDeg;
    l.worldColor = worldColor;
    return l;
}

CameraInput App::currentCamera() const {
    CameraInput c;
    if (followBlender && hasBlenderCamera) {
        c.view = blenderView;
        c.ortho = blenderOrtho;
        c.fovY = blenderOrtho ? camera.fovY : blenderFov;
        c.orthoHalfHeight = blenderFov;  // for ortho views Blender sends the half height here
        c.nearZ = std::max(blenderNear, 0.001f);
        c.hasDof = blenderHasDof;
        c.dofFocusDistance = blenderDof[0];
        c.dofFStop = blenderDof[1];
        c.lensMM = blenderDof[2];
        c.sensorMM = blenderDof[3];
    } else {
        c.view = camera.view();
        c.fovY = camera.fovY;
        c.ortho = camera.ortho;
        c.orthoHalfHeight = camera.orthoHalfHeight();
        c.nearZ = std::max(0.01f, camera.distance * 0.001f);
        if (!camera.walking() && !camera.ortho) c.focusDistance = camera.distance;
    }
    return c;
}

void App::toast(const std::string& text) { toasts.push_back({text, (float)glfwGetTime()}); }

void App::frameAll() {
    glm::vec3 c;
    float r;
    if (scene.bounds(c, r)) {
        followBlender = false;
        camera.frame(c, r);
    }
}

// ------------------------------------------------------------------ bridge messages
struct Reader {
    const uint8_t* p;
    size_t left;
    bool ok = true;
    template <typename T>
    T get() {
        T v{};
        read(&v, sizeof(T));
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
        case MSG_HELLO:
            app.addonProtocol = r.get<uint32_t>();
            break;
        case MSG_CONNECTED:
            app.addonProtocol = 0;
            break;
        case MSG_DISCONNECTED:
            app.hasBlenderCamera = false;
            app.blenderHasLighting = false;
            break;
        case MSG_CLEAR:
            app.scene.clear();
            app.textures.clear(app.frameCounter);
            app.physTextures.clear();  // (robot / floor textures are uploaded again)
            app.blenderLighting.hdriTexture = -1;
            app.renderer.resetHistory();
            break;
        case MSG_MESH: {
            const uint32_t MESH_HAS_UV = 0x100;
            uint32_t id = r.get<uint32_t>();
            Material mat;
            r.read(&mat.baseColor, 16);
            mat.metallic = r.get<float>();
            mat.roughness = r.get<float>();
            r.read(&mat.emission, 12);
            mat.flags = r.get<uint32_t>();
            mat.texBase = r.get<int32_t>();
            mat.texMetal = r.get<int32_t>();
            mat.texRough = r.get<int32_t>();
            mat.texNormal = r.get<int32_t>();
            mat.texEmission = r.get<int32_t>();
            mat.texChannels = r.get<uint32_t>();
            mat.normalStrength = r.get<float>();
            if (app.addonProtocol >= 6) {  // glass / alpha
                mat.transmission = r.get<float>();
                mat.ior = r.get<float>();
                mat.alphaMode = r.get<uint32_t>();
                mat.alphaFromTexture = r.get<uint32_t>() != 0;
            }
            if (app.addonProtocol >= 7) {  // Color Ramp on roughness, Mapping node, flipped normal map
                r.read(&mat.roughRemap, 16);
                r.read(&mat.uvTransform, 16);
                mat.normalFlipY = r.get<uint32_t>() != 0;
            }
            if (app.addonProtocol >= 8) {  // alpha from any image / channel
                mat.texAlpha = r.get<int32_t>();
                mat.alphaChannel = r.get<uint32_t>();
            } else if (mat.alphaFromTexture) {
                mat.texAlpha = mat.texBase;
                mat.alphaChannel = 3;
            }
            uint32_t n = r.get<uint32_t>();
            std::vector<float> pos((size_t)n * 3), nrm((size_t)n * 3), uv;
            r.read(pos.data(), pos.size() * 4);
            r.read(nrm.data(), nrm.size() * 4);
            if (mat.flags & MESH_HAS_UV) {
                uv.resize((size_t)n * 2);
                r.read(uv.data(), uv.size() * 4);
            }
            if (r.ok) app.scene.submitMesh(id, mat, std::move(pos), std::move(nrm), std::move(uv));
            break;
        }
        case MSG_TEXTURE: {
            uint32_t id = r.get<uint32_t>(), w = r.get<uint32_t>(), h = r.get<uint32_t>(), fmt = r.get<uint32_t>();
            size_t bytes = (size_t)w * h * (fmt == TEX_RGBA16F ? 8 : 4);
            if (r.ok && r.left >= bytes) {
                app.textures.upload(id, w, h, fmt, r.p, app.frameCounter);
                app.scene.markDirty();  // materials now resolve to the new bindless slot
            }
            break;
        }
        case MSG_VIEW: {
            uint32_t vt = r.get<uint32_t>(), look = r.get<uint32_t>();
            float exposure = r.get<float>();
            if (r.ok) {
                app.blenderHasView = true;
                app.blenderViewTransform = vt;
                app.blenderLook = look;
                app.blenderExposure = exposure;
            }
            break;
        }
        case MSG_LIGHTS: {
            uint32_t n = r.get<uint32_t>();
            std::vector<LocalLight> lights;
            for (uint32_t i = 0; i < n && r.ok; i++) {
                LocalLight l;
                l.type = r.get<uint32_t>();
                r.read(&l.position, 12);
                r.read(&l.direction, 12);
                r.read(&l.color, 12);
                l.power = r.get<float>();
                l.radius = r.get<float>();
                l.spotSize = r.get<float>();
                l.spotBlend = r.get<float>();
                l.areaSize.x = r.get<float>();
                l.areaSize.y = r.get<float>();
                l.shadow = r.get<uint32_t>() != 0;
                l.cutoff = r.get<float>();
                if (app.addonProtocol >= 9) r.read(&l.tangent, 12);  // area light orientation
                lights.push_back(l);
            }
            if (r.ok) app.blenderLighting.lights = std::move(lights);
            break;
        }
        case MSG_EMITTERS: {
            // Emissive surfaces as rectangle lights (LTC): exact, noise-free, one-sided.
            uint32_t n = r.get<uint32_t>();
            std::vector<LocalLight> ls;
            std::vector<uint32_t> ids;
            for (uint32_t i = 0; i < n && r.ok; i++) {
                LocalLight l;
                l.type = LIGHT_AREA;
                uint32_t meshId = r.get<uint32_t>();
                r.read(&l.position, 12);
                r.read(&l.direction, 12);
                r.read(&l.tangent, 12);
                r.read(&l.areaSize, 8);
                glm::vec3 radiance;
                r.read(&radiance, 12);
                float lum = std::max(radiance.r, std::max(radiance.g, radiance.b));
                l.color = radiance / std::max(lum, 1e-6f);
                l.power = 3.14159265f * lum * l.areaSize.x * l.areaSize.y;  // -> intensity = radiance x area
                l.radius = 0.5f * std::max(l.areaSize.x, l.areaSize.y);
                l.shadow = true;
                ls.push_back(l);
                ids.push_back(meshId);
            }
            if (r.ok) {
                app.emitterLights = std::move(ls);
                app.emitterMeshIds = std::move(ids);
            }
            break;
        }
        case MSG_FOG: {
            uint32_t n = r.get<uint32_t>();
            std::vector<FogVolume> fogs;
            for (uint32_t i = 0; i < n && r.ok; i++) {
                FogVolume f;
                r.read(&f.min, 12);
                r.read(&f.max, 12);
                f.density = r.get<float>();
                r.read(&f.color, 12);
                f.anisotropy = r.get<float>();
                fogs.push_back(f);
            }
            if (r.ok) app.blenderLighting.fogs = std::move(fogs);
            break;
        }
        case MSG_REMOVE_TEXTURE:
            app.textures.remove(r.get<uint32_t>(), app.frameCounter);
            app.scene.markDirty();
            break;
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
                bool first = !app.bridgeHasScene;
                app.scene.setInstances(std::move(list));
                app.bridgeHasScene = true;
                (void)first;
            }
            break;
        }
        case MSG_CAMERA: {
            glm::mat4 view;
            r.read(&view[0][0], 64);
            float fov = r.get<float>();
            float clip = r.get<float>();
            uint32_t flags = r.get<uint32_t>();
            if (!r.ok) break;
            app.blenderView = view;
            app.blenderFov = fov;
            app.blenderNear = clip;
            app.blenderOrtho = (flags & 1u) != 0;
            glm::mat4 inv = glm::inverse(view);
            glm::vec3 eye(inv[3]), fwd = -glm::normalize(glm::vec3(inv[2]));
            app.blenderDistance = 10.0f;
            app.blenderPivot = eye + fwd * app.blenderDistance;
            if (r.left >= 16) {  // newer add-on: pivot + view distance
                r.read(&app.blenderPivot, 12);
                app.blenderDistance = r.get<float>();
            }
            if (r.left >= 20) {  // protocol 5: camera depth of field
                app.blenderHasDof = r.get<uint32_t>() != 0;
                r.read(app.blenderDof, 16);
            }
            app.hasBlenderCamera = true;
            if (app.followBlender) {
                app.camera.setFromView(view, app.blenderPivot, app.blenderDistance, app.blenderOrtho);
                if (!app.blenderOrtho) app.camera.fovY = fov;
                else app.camera.distance = fov / std::tan(app.camera.fovY * 0.5f);  // keep the ortho scale
            }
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
            app.blenderLighting.sunDir = dir;
            app.blenderLighting.sunColor = col;
            app.blenderLighting.sunIntensity = hasSun ? strength : 0.0f;
            app.blenderLighting.worldColor = amb;
            app.blenderLighting.hdriTexture = -1;
            if (r.left >= 12) {  // world environment texture (HDRI)
                app.blenderLighting.hdriTexture = r.get<int32_t>();
                app.blenderLighting.hdriStrength = r.get<float>();
                app.blenderLighting.hdriRotation = r.get<float>();
            }
            if (r.left >= 4) app.blenderLighting.sunAngle = r.get<float>();  // add-on 0.9+: sun angle (radians)
            if (!app.blenderHasView) app.settings.exposure = exposure;
            app.blenderHasLighting = true;
            break;
        }
        default:
            break;
    }
}

// ------------------------------------------------------------------ input
static void scrollCallback(GLFWwindow* w, double, double yoff) {
    App& a = *(App*)glfwGetWindowUserPointer(w);
    a.scrollAccum += (float)yoff;
}

static void toggleFullscreen(App& a) {
    static int wx, wy, ww, wh;
    GLFWmonitor* mon = glfwGetWindowMonitor(a.window);
    if (mon) {
        glfwSetWindowMonitor(a.window, nullptr, wx, wy, ww, wh, 0);
    } else {
        glfwGetWindowPos(a.window, &wx, &wy);
        glfwGetWindowSize(a.window, &ww, &wh);
        GLFWmonitor* m = glfwGetPrimaryMonitor();
        const GLFWvidmode* mode = glfwGetVideoMode(m);
        glfwSetWindowMonitor(a.window, m, 0, 0, mode->width, mode->height, mode->refreshRate);
    }
}

static void numpad(App& a, int n, bool ctrl) {
    OrbitCamera& c = a.camera;
    if (n != 0) a.followBlender = false;
    switch (n) {
        case 0: a.followBlender = true; a.renderer.resetHistory(); break;
        case 1: c.axisView(1, ctrl); break;
        case 3: c.axisView(3, ctrl); break;
        case 7: c.axisView(7, ctrl); break;
        case 5: c.toggleOrtho(); break;
        case 2: c.orbitStep(0.0f, ctrl ? 0.0f : -15.0f); break;
        case 8: c.orbitStep(0.0f, 15.0f); break;
        case 4: c.orbitStep(15.0f, 0.0f); break;
        case 6: c.orbitStep(-15.0f, 0.0f); break;
        case 9: c.orbitStep(180.0f, 0.0f); break;
        default: break;
    }
}

static void keyCallback(GLFWwindow* w, int key, int, int action, int mods) {
    App& a = *(App*)glfwGetWindowUserPointer(w);
    if (action != GLFW_PRESS && action != GLFW_REPEAT) return;
    bool ctrl = (mods & GLFW_MOD_CONTROL) != 0, shift = (mods & GLFW_MOD_SHIFT) != 0;

    if (a.camera.walking()) {
        if (key == GLFW_KEY_ESCAPE) {
            a.camera.endWalk(false);
            glfwSetInputMode(w, GLFW_CURSOR, GLFW_CURSOR_NORMAL);
        } else if (key == GLFW_KEY_ENTER || key == GLFW_KEY_SPACE || key == GLFW_KEY_KP_ENTER) {
            a.camera.endWalk(true);
            glfwSetInputMode(w, GLFW_CURSOR, GLFW_CURSOR_NORMAL);
        }
        return;
    }
    if (key == GLFW_KEY_SPACE && ctrl) { a.showUi = !a.showUi; return; }
    if (key == GLFW_KEY_F11) { toggleFullscreen(a); return; }
    if (a.fullscreenRequest) a.fullscreenRequest = false;
    if (key == GLFW_KEY_F12) { a.screenshotRequest = shift ? 2 : 1; return; }
    if (gui::wantKeyboard()) return;
    if (physapp::handleKey(a, key, mods)) return;

    if (key >= GLFW_KEY_KP_0 && key <= GLFW_KEY_KP_9) { numpad(a, key - GLFW_KEY_KP_0, ctrl); return; }
    if (a.emulateNumpad && key >= GLFW_KEY_0 && key <= GLFW_KEY_9) { numpad(a, key - GLFW_KEY_0, ctrl); return; }
    switch (key) {
        case GLFW_KEY_HOME:
        case GLFW_KEY_KP_DECIMAL: a.frameAll(); break;
        case GLFW_KEY_KP_ADD: a.followBlender = false; a.camera.zoom(1.0f); break;
        case GLFW_KEY_KP_SUBTRACT: a.followBlender = false; a.camera.zoom(-1.0f); break;
        case GLFW_KEY_N: a.showProperties = !a.showProperties; break;
        case GLFW_KEY_GRAVE_ACCENT:
            if (shift) {
                a.followBlender = false;
                a.camera.beginWalk();
                glfwSetInputMode(w, GLFW_CURSOR, GLFW_CURSOR_DISABLED);
                glfwGetCursorPos(w, &a.lastX, &a.lastY);
            }
            break;
        case GLFW_KEY_Q:
            if (ctrl) glfwSetWindowShouldClose(w, 1);
            break;
        default: break;
    }
}

static void updateInput(App& a, float dt) {
    GLFWwindow* w = a.window;
    double mx, my;
    glfwGetCursorPos(w, &mx, &my);
    float dx = (float)(mx - a.lastX), dy = (float)(my - a.lastY);
    a.lastX = mx;
    a.lastY = my;
    bool shift = glfwGetKey(w, GLFW_KEY_LEFT_SHIFT) == GLFW_PRESS || glfwGetKey(w, GLFW_KEY_RIGHT_SHIFT) == GLFW_PRESS;
    bool ctrl = glfwGetKey(w, GLFW_KEY_LEFT_CONTROL) == GLFW_PRESS || glfwGetKey(w, GLFW_KEY_RIGHT_CONTROL) == GLFW_PRESS;
    bool alt = glfwGetKey(w, GLFW_KEY_LEFT_ALT) == GLFW_PRESS || glfwGetKey(w, GLFW_KEY_RIGHT_ALT) == GLFW_PRESS;
    float scroll = a.scrollAccum;
    a.scrollAccum = 0.0f;

    // ---- walk mode
    if (a.camera.walking()) {
        a.camera.walkLook(dx, dy);
        glm::vec3 m(0.0f);
        if (glfwGetKey(w, GLFW_KEY_W) == GLFW_PRESS) m.y += 1;
        if (glfwGetKey(w, GLFW_KEY_S) == GLFW_PRESS) m.y -= 1;
        if (glfwGetKey(w, GLFW_KEY_D) == GLFW_PRESS) m.x += 1;
        if (glfwGetKey(w, GLFW_KEY_A) == GLFW_PRESS) m.x -= 1;
        if (glfwGetKey(w, GLFW_KEY_E) == GLFW_PRESS) m.z += 1;
        if (glfwGetKey(w, GLFW_KEY_Q) == GLFW_PRESS) m.z -= 1;
        a.camera.walkMove(m, dt, shift);
        if (scroll != 0.0f) a.camera.walkSpeed = std::clamp(a.camera.walkSpeed * std::pow(1.25f, scroll), 0.1f, 500.0f);
        bool lmb = glfwGetMouseButton(w, GLFW_MOUSE_BUTTON_LEFT) == GLFW_PRESS;
        bool rmb = glfwGetMouseButton(w, GLFW_MOUSE_BUTTON_RIGHT) == GLFW_PRESS;
        if (lmb || rmb) {
            a.camera.endWalk(lmb);
            glfwSetInputMode(w, GLFW_CURSOR, GLFW_CURSOR_NORMAL);
        }
        return;
    }

    // ---- physics: picking, dragging, walker (first person while simulating)
    if (physapp::handleInput(a, dt, dx, dy, scroll)) scroll = 0.0f;
    if (a.physics.walkerActive()) {
        a.nav = NavMode::None;
        return;
    }

    // ---- start / stop mouse navigation (Blender: MMB, or Alt+LMB when emulating 3 buttons)
    bool mmb = glfwGetMouseButton(w, GLFW_MOUSE_BUTTON_MIDDLE) == GLFW_PRESS;
    bool emu = a.emulate3Button && alt && glfwGetMouseButton(w, GLFW_MOUSE_BUTTON_LEFT) == GLFW_PRESS;
    bool navButton = mmb || emu;
    if (!navButton) {
        a.nav = NavMode::None;
    } else if (a.nav == NavMode::None && !gui::wantMouse()) {
        a.nav = shift ? NavMode::Pan : ctrl ? NavMode::Zoom : NavMode::Orbit;
        a.followBlender = false;
    }
    float vh = (float)a.ctx.swapExtent.height;
    switch (a.nav) {
        case NavMode::Orbit: a.camera.orbit(dx, dy); break;
        case NavMode::Pan: a.camera.pan(dx, dy, vh); break;
        case NavMode::Zoom: a.camera.dolly(dy); break;
        default: break;
    }

    if (scroll != 0.0f && !gui::wantMouse()) {
        a.followBlender = false;
        float step = 40.0f * scroll;
        if (ctrl) a.camera.pan(step, 0.0f, vh);
        else if (shift) a.camera.pan(0.0f, step, vh);
        else a.camera.zoom(scroll * a.zoomSpeed * (a.invertZoom ? -1.0f : 1.0f));
    }
    a.camera.update(dt);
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

static Options parseArgs(int argc, char** argv) {
    Options o;
    int testScene = -1;  // -1: only with --grid, 0 / 1: forced (--no-test-scene / --test-scene)
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        auto next = [&]() -> const char* { return i + 1 < argc ? argv[++i] : ""; };
        if (a == "--validation") o.validation = true;
        else if (a == "--no-test-scene") testScene = 0;
        else if (a == "--test-scene") testScene = 1;
        else if (a == "--grid") {
            o.grid = std::max(1, atoi(next()));
            if (testScene < 0) testScene = 1;
        }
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
        else if (a == "--no-ui") o.ui = false;
        else if (a == "--maximized") o.maximized = true;
        else if (a == "--view") o.view = next();
        else if (a == "--pivot") o.pivot = next();
        else if (a == "--train-test") o.trainTest = atoi(next());
        else if (a == "--policy") o.policy = next();
        else if (a == "--drive-run") o.driveRun = next();
        else if (a == "--tools-test") o.toolsTest = true;
        else if (a == "--editor-test") o.editorTest = next();
        else if (a == "--train-task") o.trainTask = next();
        else if (a == "--train-minutes") o.trainMinutes = (float)atof(next());
        else if (a == "--train-resume") o.trainResume = next();
        else if (a == "--eval-run") o.evalRun = next();
        else if (a == "--demo-test") o.demoTest = true;
        else if (a == "--train-cpu") o.trainCpu = atoi(next());
        else if (a == "--hw-test") o.hwTest = true;
        else if (a == "--debug") o.debugMode = atoi(next());
        else if (a == "--set") o.sets.push_back(next());
        else if (a == "--spin") o.spin = (float)atof(next());
        else if (a == "--phys-demo") o.physDemo = atoi(next());
        else if (a == "--phys-play") o.physPlay = atoi(next());
        else if (a == "--phys-script") o.physScript = next();
        else if (a == "--ultra") o.ultra = true;
        else if (a == "--robot") o.robots.push_back(next());
        else if (a == "--cheap-render") o.cheapRender = true;
        else if (a == "--phys-nosleep") o.physNoSleep = true;
        else if (a == "--phys-stress") o.physStress = atoi(next());
    }
    // Every launch starts with an empty floor (captures too); the procedural rock grid is a renderer test, loaded
    // only on request (--test-scene, --grid N, or Scene tab > Load test scene).
    o.testScene = testScene == 1;
    return o;
}

int main(int argc, char** argv) {
#ifdef _WIN32
    // A GUI program (no console window from the desktop icon); started from a terminal, print there.
    if (!GetStdHandle(STD_OUTPUT_HANDLE) && AttachConsole(ATTACH_PARENT_PROCESS)) {
        freopen("CONOUT$", "w", stdout);
        freopen("CONOUT$", "w", stderr);
    }
#endif
    App app;
    app.opt = parseArgs(argc, argv);
    {  // automated runs (captures, tests, unattended training) keep their settings apart from the user's last session
        const Options& o = app.opt;
        bool automated = !o.capture.empty() || !o.physScript.empty() || o.trainTest > 0 || !o.editorTest.empty() || o.demoTest ||
                         !o.evalRun.empty() || !o.trainTask.empty() || o.toolsTest || o.hwTest || !o.driveRun.empty();
        const char* tmp = getenv("TEMP");
        if (automated && !getenv("BRT_USER_DIR") && tmp) {
            std::filesystem::path dir = std::filesystem::path(tmp) / ("electro_run_" + std::to_string(GetCurrentProcessId()));
            std::error_code ec;
            std::filesystem::remove_all(dir, ec);
            std::filesystem::create_directories(dir, ec);
            setUserDir(dir.string());
        }
    }
    if (app.opt.physScript == "paths") {  // where this Electro finds its files (packaged app folder or the project)
        printf("PATHS root=%s python=%s models=%s portable=%d training.root=%s%c", paths::appRoot().c_str(),
               paths::python().empty() ? "(none)" : paths::python().c_str(), paths::mujocoModels().c_str(), paths::portable() ? 1 : 0,
               app.training.root.c_str(), 10);
        fflush(stdout);
        return 0;
    }
    // Saved settings from the last session (not for automated captures, which must start from defaults).
    if (app.opt.capture.empty()) {
        loadSettings(app, userFile("settings.ini"));
        app.physics.load(userFile("physics.txt"));  // the shapes of the last session
        if (!app.opt.hwTest) app.hardware.load(userFile("hardware.json"));  // serial port and joint mappings
    }
    if (!app.opt.taa) app.settings.taa = false;
    app.settings.debugMode = (uint32_t)app.opt.debugMode;
    for (const std::string& kv : app.opt.sets) {  // --set name=value[,value...] (testing / scripting)
        size_t eq = kv.find('=');
        if (eq == std::string::npos || !applySetting(app, kv.substr(0, eq), kv.substr(eq + 1)))
            fprintf(stderr, "Unknown setting: %s\n", kv.c_str());
    }
    app.showUi = app.opt.ui;
    if (app.opt.ultra) app.perfMode = app.physics.settings.maxSpeed = true;
    if (app.opt.cheapRender) app.perfMode = true;
    app.testGrid = app.opt.grid;

    if (!glfwInit()) return 1;
    glfwWindowHint(GLFW_CLIENT_API, GLFW_NO_API);
    if (app.opt.maximized) glfwWindowHint(GLFW_MAXIMIZED, GLFW_TRUE);
    app.window = glfwCreateWindow(app.opt.width, app.opt.height, "Electro", nullptr, nullptr);
    glfwSetWindowUserPointer(app.window, &app);
    // Install our callbacks first; ImGui's GLFW backend chains to them.
    glfwSetKeyCallback(app.window, keyCallback);
    glfwSetScrollCallback(app.window, scrollCallback);

    if (!app.ctx.init(app.window, app.opt.validation)) return 1;
    int fbw, fbh;
    glfwGetFramebufferSize(app.window, &fbw, &fbh);
    app.ctx.createSwapchain((uint32_t)fbw, (uint32_t)fbh, app.opt.present);
    app.textures.init(&app.ctx);
    app.scene.init(&app.ctx, &app.textures);
    app.renderer.init(&app.ctx, &app.textures);
    gui::init(app);
    // the robot cache: entries not used for 30 days go (on a worker thread; never in automated runs)
    if (app.opt.capture.empty()) std::thread([] { urdf::cleanCache(); }).detach();
    app.bridge.start(app.opt.port);

    bool framedTestScene = false;
    if (app.opt.testScene && !app.opt.waitBridge) loadTestScene(app.scene, app.textures, app.opt.grid, app.opt.subdiv);
    glfwGetCursorPos(app.window, &app.lastX, &app.lastY);

    auto last = std::chrono::high_resolution_clock::now();
    double fpsTimer = 0;
    int fpsFrames = 0, readyFrames = 0;
    uint64_t frameIndex = 0;
    uint64_t physStartFrame = 0, physPlayFrame = 0;
    RenderSettings perfSettings;
    glm::vec3 physWalkStart(0.0f), physGrabTarget(0.0f);
    float physMaxFrameMs = 0.0f;
    float cpuAccum = 0;

    // Physics on its own thread (fixed-size steps at real time, whatever the frame rate); the frame holds the world
    // except while it renders. BRT_PHYS_SYNC=1: step inside the frame instead (debugging).
    if (!getenv("BRT_PHYS_SYNC")) {
        app.physics.startThread();
        app.physics.lockFrame();
    }
    while (!glfwWindowShouldClose(app.window)) {
        if (app.training.busy() && app.training.lowViewportRate) {  // leave the CPU to the trainer
            // (60 fps costs the trainer nothing measurable; uncapped, ~500 fps, it slowed training about 6x)
            static const char* testFps = getenv("BRT_TRAIN_FPS");  // (tests: another cap)
            double cap = 1.0 / std::max(5.0, testFps ? atof(testFps) : (double)app.training.viewportFps);
            double el = std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - last).count();
            if (el < cap) std::this_thread::sleep_for(std::chrono::duration<double>(cap - el));
        }
        glfwPollEvents();
        auto now = std::chrono::high_resolution_clock::now();
        float dt = std::min(std::chrono::duration<float>(now - last).count(), 0.1f);
        last = now;
        auto cpuStart = now;

        BridgeMessage msg;
        while (app.bridge.poll(msg)) handleMessage(app, msg);
        if (app.requestClearScene) {
            app.scene.clear();
            app.requestClearScene = false;
        }
        if (app.requestTestScene) {
            app.scene.clear();
            loadTestScene(app.scene, app.textures, app.testGrid, app.opt.subdiv);
            app.requestTestScene = false;
            framedTestScene = false;
        }

        gui::newFrame();
        updateInput(app, dt);
        app.training.update(app);  // (before the physics update: it poses the live-view robots)
        app.hardware.update(app, dt);  // serial input -> mapped joints (before the physics update)
        app.demos.update(app, dt);     // demonstration recording / replay
        {
            static double hwSaveAt = 0.0;  // settings saved shortly after a change
            if (app.hardware.dirty() && hwSaveAt == 0.0) hwSaveAt = glfwGetTime() + 1.5;
            if (hwSaveAt > 0.0 && glfwGetTime() > hwSaveAt) {
                if (!app.opt.hwTest && app.opt.capture.empty()) app.hardware.save(userFile("hardware.json"));
                app.hardware.clearDirty();
                hwSaveAt = 0.0;
            }
        }
        if (app.fullscreenRequest) {  // (View > Fullscreen)
            app.fullscreenRequest = false;
            toggleFullscreen(app);
        }
        physapp::update(app, dt);
        gui::build(app);

        if (app.swapchainDirty) {
            if (!recreateSwapchain(app)) {
                glfwWaitEvents();
                continue;
            }
            app.swapchainDirty = false;
        }

        if (app.opt.spin != 0.0f && framedTestScene) {  // deterministic camera motion for tests
            app.camera.yaw += app.opt.spin * kDeg;
            app.camera.pivot += app.camera.right() * 0.05f;
        }
        bool physReady = app.opt.waitBridge ? app.bridgeHasScene && app.scene.pendingBuilds() == 0 : framedTestScene || !app.opt.testScene;
        if (physReady) {
            if (app.opt.physDemo > 0) {  // tests: a pyramid of boxes, a few shapes, then Play after N frames
                if (!app.opt.waitBridge) app.camera.pivot = glm::vec3(0, 0, 0.8f);
                app.physics.settings.walker = app.opt.physScript.rfind("walk", 0) == 0;
                physapp::addStack(app, app.opt.physDemo);
                const ShapeType shapes[3] = {ShapeType::Sphere, ShapeType::Capsule, ShapeType::Cylinder};
                for (int k = 0; k < 3; k++) {
                    uint32_t id = app.physics.add(shapes[k], glm::vec3(-1.5f + 1.5f * k, -1.2f, 2.0f + k));
                    app.physics.find(id)->rotation = glm::angleAxis(0.4f * (k + 1), glm::normalize(glm::vec3(1, 0.3f, 0)));
                }
                app.physics.changed();
                app.opt.physDemo = 0;
                physStartFrame = frameIndex;
            }
            if (!app.opt.robots.empty()) {  // tests: load robot files in front of the camera
                float off = 0.0f;
                for (const std::string& r : app.opt.robots) {
                    uint32_t id = physapp::importRobot(app, r);
                    if (RobotDesc* d = app.physics.findRobot(id)) d->position = glm::vec3(0.0f, -2.5f - off, d->position.z);  // fixed for tests (height: as lifted)
                    off += 4.0f;  // (2 m let a falling humanoid land on its neighbour)
                }
                app.opt.robots.clear();
                if (!app.opt.policy.empty() && !app.physics.robots().empty()) {  // tests: the first robot gets the policy
                    const RobotDesc& r0 = app.physics.robots().front();
                    std::string e;
                    bool ok = app.physics.setRobotPolicy(r0.id, app.opt.policy, &e);
                    printf("POLICY %s %s%c", ok ? "set" : "failed:", e.c_str(), 10);
                    app.selectedRobot = r0.id;
                }
                app.physics.settings.walker = false;
                if (app.opt.physNoSleep) app.physics.settings.sleep = false;
                if (!physStartFrame) physStartFrame = frameIndex;
            }
            if (app.opt.physStress > 0) {  // tests: a grid of small boxes raining down
                int n = app.opt.physStress, side = (int)std::ceil(std::sqrt((float)n));
                for (int k = 0; k < n; k++) {
                    uint32_t id = app.physics.add(ShapeType::Box, glm::vec3((k % side - side * 0.5f) * 0.3f, (k / side - side * 0.5f) * 0.3f,
                                                                            1.0f + 0.25f * (k % 7)));
                    app.physics.find(id)->size = glm::vec3(0.1f);
                }
                app.physics.settings.walker = false;
                if (app.opt.physNoSleep) app.physics.settings.sleep = false;
                app.physics.changed();
                app.opt.physStress = 0;
                physStartFrame = frameIndex;
            }
            // --train-test N: start a small training run from the Training tab code, capture after N iterations.
            if (app.opt.trainTest > 0) {
                static bool trainStarted = false, trainCaptured = false;
                if (!trainStarted) {
                    trainStarted = true;
                    std::string e;
                    app.training.scanTasks();
                    int walk = 0;  // (go2_walk: a task with pushes)
                    for (int i = 0; i < (int)app.training.taskFiles.size(); i++)
                        if (app.training.taskFiles[i] == "go2_walk.json") walk = i;
                    if (!app.training.loadTask(walk, e)) printf("TRAIN load failed: %s%c", e.c_str(), 10);
                    // Round trip: save the task under a new name (with an edit made as the task editor makes it: in
                    // the document), reload it, and train from that file.
                    float kp = app.training.task.kp;
                    size_t nw = app.training.task.rewardWeights.size();
                    for (auto& [k, a] : app.training.doc()["actions"].items())
                        if (a.value("type", k) == "joint_position") a["kp"] = kp + 1.0f;
                    app.training.markEdited(false);
                    if (!app.training.saveTask("_roundtrip_test.json", e)) printf("TRAIN save failed: %s%c", e.c_str(), 10);
                    int idx = -1;
                    for (int i = 0; i < (int)app.training.taskFiles.size(); i++)
                        if (app.training.taskFiles[i] == "_roundtrip_test.json") idx = i;
                    if (idx < 0 || !app.training.loadTask(idx, e)) printf("TRAIN reload failed: %s%c", e.c_str(), 10);
                    printf("TRAIN task roundtrip: kp %.2f -> %.2f, reward terms %zu -> %zu, name %s, format %d (%s)%c", kp,
                           app.training.task.kp, nw, app.training.task.rewardWeights.size(), app.training.task.name.c_str(),
                           app.training.task.format, app.training.task.blocks.c_str(), 10);
                    {  // random pushes off and on again (the editor removes the push event / adds it back)
                        train::TaskSettings& t = app.training.task;
                        float every = t.pushInterval[1];
                        auto& ev = app.training.doc()["events"];
                        nlohmann::ordered_json push = ev["push"];
                        ev.erase("push");
                        app.training.markEdited(false);
                        app.training.saveTask("_roundtrip_test.json", e);
                        app.training.loadTask(idx, e);
                        bool off = !app.training.task.pushes;
                        app.training.doc()["events"]["push"] = push;
                        app.training.markEdited(false);
                        app.training.saveTask("_roundtrip_test.json", e);
                        app.training.loadTask(idx, e);
                        printf("TRAIN pushes off %s, on again %s (every up to %.1f s)%c", off ? "ok" : "FAILED",
                               app.training.task.pushes && app.training.task.pushInterval[1] == every ? "ok" : "FAILED",
                               app.training.task.pushInterval[1], 10);
                    }
                    if (getenv("BRT_TRAIN_FULLRATE")) app.training.lowViewportRate = false;  // (measuring its cost)
                    if (getenv("BRT_VIEW_MODE")) app.training.viewMode = atoi(getenv("BRT_VIEW_MODE"));
                    app.training.envs = 256;
                    app.training.minutes = 3.0f;
                    app.training.viewRobots = 6;
                    app.camera.pivot = glm::vec3(app.camera.pivot.x, app.camera.pivot.y, 0.0f);
                    if (!app.training.start(app, e)) printf("TRAIN start failed: %s%c", e.c_str(), 10);
                }
                static double lastView = 0.0;  // once a second while training: the engine's frame rate (the live view's smoothness)
                if (app.training.state() == train::State::Training && glfwGetTime() - lastView > 1.0) {
                    lastView = glfwGetTime();
                    printf("TRAINVIEW fps=%.1f cpu_ms=%.2f view=%d sim_speed=%.3f lag_s=%.2f%c", app.fps, app.cpuMs, app.training.viewCount(),
                           app.training.viewSpeed(), app.training.viewLag(), 10);
                    fflush(stdout);
                }
                if (!trainCaptured && (int)app.training.stats().size() >= app.opt.trainTest && !app.opt.capture.empty()) {
                    trainCaptured = true;
                    app.renderer.requestCapture(app.opt.capture);
                }
                if (app.training.state() == train::State::Failed && !trainCaptured) {
                    trainCaptured = true;
                    printf("TRAIN failed: %s%c", app.training.statusText().c_str(), 10);
                    for (const std::string& l : app.training.logTail()) printf("  %s%c", l.c_str(), 10);
                    app.renderer.requestCapture(app.opt.capture);
                }
            }
            // --train-task: start the task as the Training tab's Start button does; quit when the run ends
            if (!app.opt.trainTask.empty()) {
                static int stage = 0;
                train::Training& tr = app.training;
                if (stage == 0) {
                    stage = 1;
                    std::string e;
                    tr.scanTasks();
                    int idx = -1;
                    for (int i = 0; i < (int)tr.taskFiles.size(); i++)
                        if (tr.taskFiles[i] == app.opt.trainTask) idx = i;
                    if (idx < 0 || !tr.loadTask(idx, e)) printf("TRAINTASK load failed: %s %s%c", app.opt.trainTask.c_str(), e.c_str(), 10);
                    tr.minutes = app.opt.trainMinutes;
                    tr.cpuUse = std::clamp(app.opt.trainCpu, 0, 2);
                    tr.resumeFrom = app.opt.trainResume;
                    if (!tr.start(app, e)) {
                        printf("TRAINTASK start failed: %s%c", e.c_str(), 10);
                        glfwSetWindowShouldClose(app.window, 1);
                    } else
                        printf("TRAINTASK started %s, %d robots, %.0f min%c", app.opt.trainTask.c_str(), tr.envs, tr.minutes, 10);
                    fflush(stdout);
                } else if (stage == 1 && !tr.busy()) {
                    stage = 2;
                    printf("TRAINTASK finished: %s run %s%c", tr.statusText().c_str(), tr.runDir().c_str(), 10);
                    for (const std::string& l : tr.logTail()) printf("  %s%c", l.c_str(), 10);
                    fflush(stdout);
                    glfwSetWindowShouldClose(app.window, 1);
                }
            }
            // --demo-test: records the selected robot for 6 s of simulation (as the Robot tab's Record button does),
            // saves it, stops the simulation and replays the file in the editor; prints what it saw
            if (app.opt.demoTest && app.selectedRobot) {
                static int stage = 0;
                static double t0 = 0.0;
                static std::string file;
                demo::Recorder& R = app.demos;
                PhysicsWorld& w = app.physics;
                if (stage == 0 && w.simulating() && w.simTime() > 2.5) {
                    std::string e;
                    if (!R.start(app, app.selectedRobot, e)) printf("DEMO start failed: %s%c", e.c_str(), 10);
                    stage = 1;
                } else if (stage == 1 && w.simTime() > 8.5) {
                    file = R.stop(app);
                    printf("DEMO %s%c", R.status.c_str(), 10);
                    w.reset();
                    stage = 2;
                } else if (stage == 2 && !w.simulating()) {
                    demo::Recording r;
                    std::string e;
                    if (file.empty() || !demo::load(file, r, e)) printf("DEMO load failed: %s%c", e.c_str(), 10);
                    else {
                        double moved = 0.0;
                        for (size_t i = 1; i < r.frames.size(); i++)
                            moved += std::hypot(r.frames[i].base[0] - r.frames[i - 1].base[0], r.frames[i].base[1] - r.frames[i - 1].base[1]);
                        printf("DEMO file: %zu frames over %.2f s (dt %.3f), %zu joints, base moved %.2f m, floating %d%c", r.frames.size(),
                               r.duration(), r.dt, r.joints.size(), moved, (int)r.floating, 10);
                    }
                    if (!R.play(app, file, app.selectedRobot, e)) printf("DEMO replay failed: %s%c", e.c_str(), 10);
                    t0 = glfwGetTime();
                    stage = 3;
                } else if (stage == 3 && glfwGetTime() - t0 > 2.0) {
                    glm::vec3 p;
                    glm::quat q;
                    printf("DEMO replaying=%d at %.2f / %.2f s%c", (int)R.playing(), R.playTime(), R.playDuration(), 10);
                    R.stopPlay();
                    std::error_code ec;
                    std::filesystem::remove(file, ec);  // (the test's own file)
                    stage = 4;
                    if (!app.opt.capture.empty()) app.renderer.requestCapture(app.opt.capture);
                    else glfwSetWindowShouldClose(app.window, 1);
                    (void)p, (void)q;
                }
            }
            // --eval-run: Evaluate as the Training tab's button does; print the result line and quit
            if (!app.opt.evalRun.empty()) {
                static int stage = 0;
                train::Training& tr = app.training;
                if (stage == 0) {
                    stage = 1;
                    tr.scanRuns();
                    std::string e = "no run folder contains " + app.opt.evalRun;
                    bool ok = false;
                    for (const train::Run& r : tr.runs)
                        if (r.dir.find(app.opt.evalRun) != std::string::npos) {
                            ok = tr.evaluate(r, e);
                            break;
                        }
                    if (!ok) {
                        printf("EVAL failed: %s%c", e.c_str(), 10);
                        glfwSetWindowShouldClose(app.window, 1);
                    }
                } else if (stage == 1 && !tr.evalBusy()) {
                    stage = 2;
                    printf("EVAL %s%c", tr.evalStatus.c_str(), 10);
                    fflush(stdout);
                    glfwSetWindowShouldClose(app.window, 1);
                }
            }
            // --editor-test <task file>: the Training tab's task editor without the mouse: a new blank task (checked),
            // then the given task: the catalogue, a check, a weight changed and a reward added (checked), a reward with
            // a mistake (the check names it), then a capture of the Training tab (BRT_PAGE=10, BRT_EDITOR_OPEN).
            if (!app.opt.editorTest.empty()) {
                static int stage = 0;
                static double t0 = 0.0;
                train::Training& tr = app.training;
                auto checked = [&]() { return !tr.checkRunning() && tr.checkResult().is_object(); };
                auto report = [&](const char* what) {
                    const auto& r = tr.checkResult();
                    printf("EDITOR %s: ok=%d %s (%.1f s)%c", what, (int)r.value("ok", false),
                           r.value("ok", false) ? r["sizes"].dump().c_str() : r.value("error", std::string("?")).c_str(), glfwGetTime() - t0, 10);
                    fflush(stdout);
                };
                std::string e;
                auto load = [&](const std::string& f) {
                    tr.scanTasks();
                    for (int i = 0; i < (int)tr.taskFiles.size(); i++)
                        if (tr.taskFiles[i] == f && !tr.loadTask(i, e)) printf("EDITOR load %s failed: %s%c", f.c_str(), e.c_str(), 10);
                    t0 = glfwGetTime();
                };
                if (stage == 0) {
                    if (!tr.newTask("_editor_test.json", "robots/electro_balancer.xml", "", e)) printf("EDITOR new task failed: %s%c", e.c_str(), 10);
                    t0 = glfwGetTime();
                    stage = 1;
                } else if (stage == 1 && checked()) {
                    report("new blank task (balancer)");
                    std::error_code ec;
                    std::filesystem::remove(std::filesystem::path(tr.root) / "tasks" / "_editor_test.json", ec);
                    load(app.opt.editorTest);
                    stage = 2;
                } else if (stage == 2 && checked() && tr.catalog().is_object()) {
                    const auto& c = tr.catalog();
                    int n = 0;
                    for (auto& [k, v] : c["kinds"].items()) n += (int)v.size();
                    printf("EDITOR catalogue: %d blocks, %d own; names %s%c", n, (int)c["custom"].size(),
                           tr.checkResult().contains("names") ? tr.checkResult()["names"]["parts"].dump().c_str() : "-", 10);
                    report("loaded");
                    auto& d = tr.doc();
                    auto& rw = d["rewards"];
                    std::string first = rw.begin().key();
                    float w = rw[first]["weight"].get<float>();
                    rw[first]["weight"] = w * 2.0f;
                    rw["stay_alive"] = {{"type", "alive"}, {"weight", 0.5}};
                    tr.markEdited();
                    tr.requestCheck();
                    printf("EDITOR edit: %s weight %.3g -> %.3g, added stay_alive; dirty=%d%c", first.c_str(), w,
                           rw[first]["weight"].get<float>(), (int)tr.taskDirty, 10);
                    t0 = glfwGetTime();
                    stage = 3;
                } else if (stage == 3 && checked()) {
                    report("after the edit");
                    tr.doc()["rewards"]["bad"] = {{"type", "on_object"}, {"part", "nope"}, {"object", "cube"}, {"weight", 1.0}};
                    tr.markEdited();
                    tr.requestCheck();
                    t0 = glfwGetTime();
                    stage = 4;
                } else if (stage == 4 && checked()) {
                    report("a reward with a mistake");
                    stage = 5;
                    t0 = glfwGetTime();
                } else if (stage == 5 && glfwGetTime() - t0 > 1.0) {
                    stage = 6;
                    if (!app.opt.capture.empty()) app.renderer.requestCapture(app.opt.capture);
                }
            }
            // --tools-test: the Training tab's Render clip (newest run with a policy) and TensorBoard, as the buttons do
            if (app.opt.toolsTest) {
                static int stage = 0;
                static double t0 = 0.0;
                static std::string gif;
                train::Training& tr = app.training;
                if (stage == 0) {
                    _putenv("BRT_NO_BROWSER=1");
                    tr.scanRuns();
                    const train::Run* run = nullptr;
                    for (const train::Run& r : tr.runs)
                        if (!run && !r.policy.empty()) run = &r;
                    std::string e;
                    if (!run || !tr.renderClip(run->latest, e)) printf("TOOLS clip start failed: %s%c", e.c_str(), 10);
                    else gif = std::filesystem::path(run->latest).replace_extension("").string() + "_play.gif";
                    tr.openTensorBoard();
                    t0 = glfwGetTime();
                    stage = 1;
                } else if (stage == 1 && !tr.clipBusy() && glfwGetTime() - t0 > 2.0) {
                    std::error_code ec;
                    auto age = std::filesystem::file_time_type::clock::now() - std::filesystem::last_write_time(gif, ec);
                    printf("TOOLS clip status='%s' gif=%s size=%lld written %.0f s ago, took %.0f s%c", tr.clipStatus.c_str(), gif.c_str(),
                           (long long)std::filesystem::file_size(gif, ec), std::chrono::duration<double>(age).count(), glfwGetTime() - t0, 10);
                    fflush(stdout);
                    stage = 2;
                } else if (stage == 2 && (tr.tbReady || glfwGetTime() - t0 > 90.0)) {
                    printf("TOOLS tensorboard ready=%d status='%s' s=%.0f%c", (int)tr.tbReady, tr.clipStatus.c_str(), glfwGetTime() - t0, 10);
                    fflush(stdout);
                    stage = 3;
                    if (!app.opt.capture.empty()) app.renderer.requestCapture(app.opt.capture);
                }
            }
            // --hw-test: the simulated device's pot1 / pot2 mapped onto the first two hinge joints of the first robot
            // (the editor pose follows), then Play (the servos follow); prints the joints against their targets
            if (app.opt.hwTest && !app.physics.robots().empty()) {
                static int stage = 0;
                static double t0 = 0.0;
                hw::Link& L = app.hardware;
                const RobotDesc& r0 = app.physics.robots().front();
                const RobotInfo* info = app.physics.robotInfo(r0.id);
                if (stage == 0 && info) {
                    L.port = hw::simulatedPortName();
                    std::string e;
                    L.open(e);
                    L.mappings.clear();
                    int n = 0;
                    for (const RobotJoint& j : info->joints)
                        if (j.type == 3 && n < 2) {
                            hw::Mapping m;
                            m.channel = n == 0 ? "pot1" : "pot2";
                            m.robot = r0.name;
                            m.joint = j.name;
                            m.outMin = j.limited ? j.lo : -1.0f;
                            m.outMax = j.limited ? j.hi : 1.0f;
                            m.smoothing = 0.0f;
                            L.mappings.push_back(m);
                            n++;
                        }
                    t0 = glfwGetTime();
                    stage = 1;
                }
                auto report = [&](const char* when) {
                    for (const hw::Mapping& m : L.mappings) {
                        const hw::Channel* c = L.findChannel(m.channel);
                        float q = 0.0f;
                        for (const RobotJoint& j : info->joints)
                            if (j.name == m.joint) q = app.physics.jointPosition(j);
                        printf("HW %s %s=%.0f -> %s target=%.3f joint=%.3f status='%s'%c", when, m.channel.c_str(), c ? c->value : -1.0f,
                               m.joint.c_str(), m.current, q, m.status.c_str(), 10);
                    }
                    fflush(stdout);
                };
                if (stage == 1 && glfwGetTime() - t0 > 1.5) {
                    printf("HW channels=%zu lines_per_s=%.0f status='%s'%c", L.channels.size(), L.linesPerSecond(), L.status().c_str(), 10);
                    report("editing");
                    physapp::play(app);
                    stage = 2;
                } else if (stage == 2 && app.physics.simTime() > 2.0) {
                    report("playing");
                    stage = 3;
                    if (!app.opt.capture.empty()) app.renderer.requestCapture(app.opt.capture);
                }
            }
            // --drive-run: the Training tab's "Drive in scene" with the newest run (use with --phys-script drive)
            if (!app.opt.driveRun.empty() && (framedTestScene || !app.opt.testScene)) {
                app.training.scanRuns();
                const train::Run* run = nullptr;
                for (const train::Run& r : app.training.runs)
                    if (!run && (app.opt.driveRun == "-" || r.dir.find(app.opt.driveRun) != std::string::npos)) run = &r;
                std::string e;
                uint32_t id = run ? app.training.driveInScene(app, *run, e) : 0;
                printf("DRIVE run %s -> robot %u %s / %s%c", run ? run->label.c_str() : "(none)", id, e.c_str(),
                       app.training.policyStatus.c_str(), 10);
                app.opt.driveRun.clear();
            }
            // "gears": a motor-driven gear train standing upright in front of the camera, then Play.
            if (app.opt.physScript == "gears" && !physStartFrame) {
                PhysicsWorld& w = app.physics;
                w.settings.walker = false;
                uint32_t a = w.add(ShapeType::Gear, glm::vec3(0.0f, -4.0f, 1.2f));
                PhysicsObject* A = w.find(a);
                A->rotation = glm::angleAxis(glm::radians(90.0f), glm::vec3(1, 0, 0));  // axle along -Y: faces the camera
                A->gear.motor = GearMotor::Speed;
                A->gear.motorRpm = 40.0f;
                A->color = glm::vec3(0.85f, 0.55f, 0.25f);
                A->name = "Driver";
                uint32_t b = w.addMeshingGear(a, 40, 0.15f);
                w.find(b)->gear.axleFriction = 1.0f;
                uint32_t c = w.addMeshingGear(b, 18, 2.2f);
                w.find(c)->color = glm::vec3(0.55f, 0.62f, 0.72f);
                w.addMeshingGear(a, 30, 3.6f);
                w.changed();
                app.camera.pivot = glm::vec3(0.35f, -4.0f, 1.2f);
                app.selectedBody = b;
                physStartFrame = frameIndex;
                if (app.opt.physPlay <= 0) app.opt.physPlay = 10;
            }
            // "gizmo": drag the move / rotate handles through the real input path and print the resulting poses.
            if (app.opt.physScript == "gizmo") {
                static uint64_t gizmoFrame = 0;
                static uint32_t gizmoBox = 0;
                if (!gizmoFrame) {
                    gizmoFrame = frameIndex;
                    gizmoBox = app.physics.add(ShapeType::Box, glm::vec3(0.0f, 0.0f, 1.0f));
                    app.physics.find(gizmoBox)->color = glm::vec3(0.85f, 0.45f, 0.2f);
                    app.physics.changed();
                    app.camera.pivot = glm::vec3(0, 0, 1);
                    app.selectedBody = gizmoBox;
                } else if (frameIndex == gizmoFrame + 10) {
                    auto report = [&](const char* what, bool ok) {
                        const PhysicsObject* o = app.physics.find(gizmoBox);
                        glm::vec3 e = glm::degrees(glm::eulerAngles(o->rotation));
                        printf("GIZMO %s ok=%d pos=(%.3f,%.3f,%.3f) rot_deg=(%.1f,%.1f,%.1f)%c", what, ok, o->position.x, o->position.y,
                               o->position.z, e.x, e.y, e.z, 10);
                    };
                    report("axisX+1", tgizmo::scriptedDrag(app, tgizmo::kAxis + 0, 1.0f));
                    report("axisZ+0.5", tgizmo::scriptedDrag(app, tgizmo::kAxis + 2, 0.5f));
                    report("planeXY+0.5,0.5", tgizmo::scriptedDrag(app, tgizmo::kPlane + 2, 0.70710678f));
                    report("ringZ+90", tgizmo::scriptedDrag(app, tgizmo::kRing + 2, 1.5707963f));
                    app.xgizmo.local = true;
                    report("local ringX+30", tgizmo::scriptedDrag(app, tgizmo::kRing + 0, 0.5235988f));
                    report("local axisX+1", tgizmo::scriptedDrag(app, tgizmo::kAxis + 0, 1.0f));
                    app.xgizmo.local = false;
                    for (const RobotDesc& r : app.physics.robots()) {
                        app.selectedBody = 0;
                        app.selectedRobot = r.id;
                        bool ok = tgizmo::scriptedDrag(app, tgizmo::kRing + 2, 0.5f);
                        bool ok2 = tgizmo::scriptedDrag(app, tgizmo::kAxis + 1, 1.0f);
                        const RobotDesc* d = app.physics.findRobot(r.id);
                        printf("GIZMO robot ok=%d,%d pos=(%.3f,%.3f,%.3f) yaw_deg=%.1f%c", ok, ok2, d->position.x, d->position.y, d->position.z,
                               glm::degrees(d->yaw), 10);
                        break;
                    }
                    app.selectedRobot = 0;
                    app.selectedBody = gizmoBox;
                    app.xgizmo.mode = std::getenv("BRT_GIZMO_ROTATE") ? tgizmo::Mode::Rotate : tgizmo::Mode::Move;
                }
            }
            // "outliner": the Outliner driven by injected mouse / keyboard input (ImGui events + the GLFW key
            // callback, like a user): eye buttons, row selection, Delete + Ctrl+Z, F2 rename.
            if (app.opt.physScript == "outliner") {
                static bool started = false;
                static uint64_t f0 = 0;
                static uint32_t A = 0, B = 0, R = 0;
                static int fails = 0;
                // one entry per frame of input. Every frame that clicks also sets the mouse position: while the window has
                // focus the GLFW backend queues the real cursor position each frame, which would move the click.
                static std::deque<std::function<void()>> frames;
                PhysicsWorld& w = app.physics;
                auto check = [&](const char* what, bool ok) {
                    printf("OUTLINER %-30s %s%c", what, ok ? "ok" : "FAIL", 10);
                    fails += !ok;
                };
                auto click = [&](int what, uint32_t id, int button) {
                    float x = 0, y = 0;
                    if (!gui::outlinerSpot(what, id, x, y)) {
                        printf("OUTLINER no spot %d %u%c", what, id, 10);
                        return;
                    }
                    frames.push_back([=] { ImGui::GetIO().AddMousePosEvent(x, y); });
                    frames.push_back([=] { ImGui::GetIO().AddMousePosEvent(x, y); ImGui::GetIO().AddMouseButtonEvent(button, true); });
                    frames.push_back([=] { ImGui::GetIO().AddMousePosEvent(x, y); ImGui::GetIO().AddMouseButtonEvent(button, false); });
                    frames.push_back([] {});
                };
                auto key = [&](int glfwKey, ImGuiKey ik, bool ctrl) {  // press + release: GLFW callback first, then ImGui
                    GLFWwindow* win = app.window;
                    frames.push_back([=] {
                        if (ctrl) ImGui::GetIO().AddKeyEvent(ImGuiMod_Ctrl, true);
                        keyCallback(win, glfwKey, 0, GLFW_PRESS, ctrl ? GLFW_MOD_CONTROL : 0);
                        ImGui::GetIO().AddKeyEvent(ik, true);
                    });
                    frames.push_back([=] {
                        ImGui::GetIO().AddKeyEvent(ik, false);
                        if (ctrl) ImGui::GetIO().AddKeyEvent(ImGuiMod_Ctrl, false);
                    });
                    frames.push_back([] {});
                };
                if (!started) {
                    started = true;
                    f0 = frameIndex;
                    w.settings.walker = false;
                    A = w.add(ShapeType::Box, glm::vec3(0.0f, 0.0f, 0.5f));
                    B = w.add(ShapeType::Box, glm::vec3(2.0f, 0.0f, 0.5f));
                    w.changed();
                    editor::clearSelection(app);
                    gui::setTestInput([] {
                        ImGuiIO& io = ImGui::GetIO();  // (the test's mouse stays where it was: not the real cursor)
                        if (io.MousePos.x > -1e30f) io.AddMousePosEvent(io.MousePos.x, io.MousePos.y);
                        if (frames.empty()) return;
                        auto f = std::move(frames.front());
                        frames.pop_front();
                        f();
                    });
                }
                uint64_t f = frameIndex - f0;
                if (f == 10) click(2, A, 0);
                else if (f == 20) {
                    check("eye hides", w.find(A)->hidden);
                    click(2, A, 0);
                } else if (f == 30) {
                    check("eye shows again", !w.find(A)->hidden);
                    click(0, B, 0);
                } else if (f == 40) {
                    check("row click selects", app.selectedBody == B && editor::selectionCount(app) == 1);
                    key(GLFW_KEY_DELETE, ImGuiKey_Delete, false);
                } else if (f == 50) {
                    check("Del deletes", w.find(B) == nullptr);
                    key(GLFW_KEY_Z, ImGuiKey_Z, true);
                } else if (f == 60) {
                    check("Ctrl+Z brings it back", w.find(B) != nullptr);
                    click(0, A, 0);
                } else if (f == 70) {
                    key(GLFW_KEY_F2, ImGuiKey_F2, false);
                } else if (f == 80) {
                    frames.push_back([] { for (char c : std::string("Zed")) ImGui::GetIO().AddInputCharacter(c); });
                    frames.push_back([] {});
                    frames.push_back([] { ImGui::GetIO().AddKeyEvent(ImGuiKey_Enter, true); });
                    frames.push_back([] { ImGui::GetIO().AddKeyEvent(ImGuiKey_Enter, false); });
                    frames.push_back([] {});
                } else if (f == 95) {
                    check("F2 rename", w.find(A)->name == "Zed");
                    click(0, A, 1);  // right-click: context menu
                } else if (f == 105) {
                    check("context menu opens", ImGui::IsPopupOpen("", ImGuiPopupFlags_AnyPopupId));
                    ImGui::GetCurrentContext()->OpenPopupStack.resize(0);  // (closed, as a click elsewhere would)
                } else if (f == 115) {
                    // ---- the same on the first robot (--robot), if any
                    R = w.robots().empty() ? 0 : w.robots().front().id;
                    if (R) click(3, R, 0);
                    else f0 -= 85;  // (no robot: skip to the next part)
                } else if (f == 125 && R) {
                    check("robot eye hides", w.findRobot(R) && w.findRobot(R)->hidden);
                    click(3, R, 0);
                } else if (f == 135 && R) {
                    check("robot eye shows again", w.findRobot(R) && !w.findRobot(R)->hidden);
                    click(1, R, 0);
                } else if (f == 145 && R) {
                    check("robot row selects", app.selectedRobot == R && editor::selectionCount(app) == 1);
                    key(GLFW_KEY_DELETE, ImGuiKey_Delete, false);
                } else if (f == 155 && R) {
                    check("robot Del deletes", w.findRobot(R) == nullptr);
                    key(GLFW_KEY_Z, ImGuiKey_Z, true);
                } else if (f == 165 && R) {
                    check("robot Ctrl+Z brings it back", w.findRobot(R) != nullptr);
                    click(1, R, 0);
                } else if (f == 175 && R) {
                    key(GLFW_KEY_F2, ImGuiKey_F2, false);
                } else if (f == 185 && R) {
                    frames.push_back([] { for (char c : std::string("Arm")) ImGui::GetIO().AddInputCharacter(c); });
                    frames.push_back([] {});
                    frames.push_back([] { ImGui::GetIO().AddKeyEvent(ImGuiKey_Enter, true); });
                    frames.push_back([] { ImGui::GetIO().AddKeyEvent(ImGuiKey_Enter, false); });
                    frames.push_back([] {});
                } else if (f == 200) {
                    if (R) check("robot F2 rename", w.findRobot(R) && w.findRobot(R)->name == "Arm");
                    click(0, B, 1);  // right-click B, then its menu's Delete
                } else if (f == 210) {
                    float x, y;
                    if (gui::outlinerSpot(5, 1, x, y)) {
                        frames.push_back([=] { ImGui::GetIO().AddMousePosEvent(x, y); });
                        frames.push_back([=] { ImGui::GetIO().AddMousePosEvent(x, y); ImGui::GetIO().AddMouseButtonEvent(0, true); });
                        frames.push_back([=] { ImGui::GetIO().AddMousePosEvent(x, y); ImGui::GetIO().AddMouseButtonEvent(0, false); });
                        frames.push_back([] {});
                    } else check("context menu Delete found", false);
                } else if (f == 220) {
                    check("context menu Delete", w.find(B) == nullptr);
                    key(GLFW_KEY_Z, ImGuiKey_Z, true);
                } else if (f == 230) {
                    check("Ctrl+Z after menu Delete", w.find(B) != nullptr);
                    float x, y;  // double-click A's name: rename
                    if (gui::outlinerSpot(0, A, x, y)) {
                        frames.push_back([=] { ImGui::GetIO().AddMousePosEvent(x, y); });
                        frames.push_back([=] { ImGui::GetIO().AddMousePosEvent(x, y); ImGui::GetIO().AddMouseButtonEvent(0, true); });
                        frames.push_back([=] { ImGui::GetIO().AddMousePosEvent(x, y); ImGui::GetIO().AddMouseButtonEvent(0, false); });
                        frames.push_back([=] { ImGui::GetIO().AddMousePosEvent(x, y); ImGui::GetIO().AddMouseButtonEvent(0, true); });
                        frames.push_back([=] { ImGui::GetIO().AddMousePosEvent(x, y); ImGui::GetIO().AddMouseButtonEvent(0, false); });
                        frames.push_back([] {});
                        frames.push_back([] { for (char c : std::string("Dbl")) ImGui::GetIO().AddInputCharacter(c); });
                        frames.push_back([] { ImGui::GetIO().AddKeyEvent(ImGuiKey_Enter, true); });
                        frames.push_back([] { ImGui::GetIO().AddKeyEvent(ImGuiKey_Enter, false); });
                        frames.push_back([] {});
                    }
                } else if (f == 245) {
                    check("double-click rename", w.find(A)->name == "Dbl");
                    editor::select(app, A, 0);
                    editor::select(app, B, 0, editor::Pick::Add);
                    key(GLFW_KEY_G, ImGuiKey_G, true);  // Ctrl+G
                } else if (f == 255) {
                    check("Ctrl+G groups", w.find(A)->folder == "Group 1" && w.find(B)->folder == "Group 1");
                    editor::clearSelection(app);
                    click(4, 0, 0);  // the group's row
                } else if (f == 265) {
                    check("group row selects its items", editor::isSelectedBody(app, A) && editor::isSelectedBody(app, B));
                    editor::clearSelection(app);
                    float x0, y0, x1, y1;  // drag A's row onto the empty space: out of the group
                    if (gui::outlinerSpot(0, A, x0, y0) && gui::outlinerSpot(6, 0, x1, y1)) {
                        frames.push_back([=] { ImGui::GetIO().AddMousePosEvent(x0, y0); });
                        frames.push_back([=] { ImGui::GetIO().AddMousePosEvent(x0, y0); ImGui::GetIO().AddMouseButtonEvent(0, true); });
                        for (int k = 1; k <= 8; k++)
                            frames.push_back([=] { ImGui::GetIO().AddMousePosEvent(x0 + (x1 - x0) * k / 8, y0 + (y1 - y0) * k / 8); });
                        frames.push_back([=] { ImGui::GetIO().AddMousePosEvent(x1, y1); ImGui::GetIO().AddMouseButtonEvent(0, false); });
                        frames.push_back([] {});
                    } else check("drag spots found", false);
                } else if (f == 285) {
                    check("drag out of the group", w.find(A)->folder.empty() && w.find(B)->folder == "Group 1");
                    key(GLFW_KEY_Z, ImGuiKey_Z, true);
                } else if (f == 295) {
                    check("undo the drag", w.find(A)->folder == "Group 1");
                    physapp::play(app);
                } else if (f == 305) {
                    editor::select(app, B, 0);
                    key(GLFW_KEY_DELETE, ImGuiKey_Delete, false);
                } else if (f == 315) {
                    check("Del while playing", w.find(B) == nullptr);
                    key(GLFW_KEY_Z, ImGuiKey_Z, true);
                } else if (f == 325) {
                    check("Ctrl+Z while playing", w.find(B) != nullptr && w.simulating());
                    physapp::stop(app);
                } else if (f == 335) {
                    printf("OUTLINER %s (%d failed)%c", fails ? "FAILED" : "PASSED", fails, 10);
                    fflush(stdout);
                    gui::setTestInput(nullptr);
                }
            }
            // "menu": opens a top-bar menu for a UI capture (BRT_MENU_X / BRT_MENU_Y: where to click, default File).
            // "scenefile": a scene saved and opened again keeps names, groups, hidden flags, robots and their poses.
            if (app.opt.physScript == "scenefile") {
                static bool done = false;
                PhysicsWorld& w = app.physics;
                if (!done && !w.robots().empty() && w.robotInfo(w.robots().front().id)) {
                    done = true;
                    uint32_t a = w.add(ShapeType::Sphere, glm::vec3(1, 2, 0.5f)), b = w.add(ShapeType::Box, glm::vec3(-1, 0, 0.5f));
                    w.find(a)->name = "Ball";
                    w.find(a)->folder = "Props";
                    w.find(b)->hidden = true;
                    RobotDesc* r = w.findRobot(w.robots().front().id);
                    r->name = "Dog";
                    r->folder = "Props";
                    r->initPose["FL_thigh_joint"] = 1.1f;
                    r->servoPreset = "MG996R (standard)";
                    r->jointServo["FL_hip"] = "Braccio SR311 (wrist, gripper)";
                    std::string path = (std::filesystem::temp_directory_path() / "electro_test.electro").string();
                    std::vector<PhysicsObject> o0;
                    std::vector<RobotDesc> r0;
                    w.editorState(o0, r0);
                    bool saved = w.save(path);
                    w.restoreEditorState({}, {});
                    bool loaded = w.load(path);
                    std::vector<PhysicsObject> o1;
                    std::vector<RobotDesc> r1;
                    w.editorState(o1, r1);
                    bool ok = saved && loaded && o1.size() == 2 && r1.size() == 1;
                    if (ok) {
                        ok &= o1[0].name == "Ball" && o1[0].folder == "Props" && !o1[0].hidden && o1[1].hidden;
                        ok &= r1[0].name == "Dog" && r1[0].folder == "Props" && std::fabs(r1[0].initPose["FL_thigh_joint"] - 1.1f) < 1e-5f;
                        ok &= glm::length(o1[0].position - o0[0].position) < 1e-5f;
                        ok &= r1[0].servoPreset == "MG996R (standard)" && r1[0].jointServo["FL_hip"] == "Braccio SR311 (wrist, gripper)";
                    }
                    // the view: camera, 3D cursor and render settings come back with the scene
                    app.camera.pivot = glm::vec3(1.5f, -2.25f, 0.75f), app.camera.distance = 3.5f, app.camera.yaw = 0.7f;
                    app.camera.pitch = -0.3f;
                    app.cursor3d = glm::vec3(0.25f, 0.5f, 0.0f);
                    app.settings.exposure = 1.75f, app.settings.bloom = false, app.sunElevation = 33.0f;
                    bool viewSaved = gui::saveSceneFile(app, path);
                    app.camera.pivot = glm::vec3(0.0f), app.camera.yaw = 0.0f, app.cursor3d = glm::vec3(9.0f);
                    app.settings.exposure = 1.0f, app.settings.bloom = true, app.sunElevation = 60.0f;
                    bool viewLoaded = gui::openSceneFile(app, path);
                    bool view = viewSaved && viewLoaded && glm::length(app.camera.pivot - glm::vec3(1.5f, -2.25f, 0.75f)) < 1e-5f &&
                                std::fabs(app.camera.yaw - 0.7f) < 1e-6f && std::fabs(app.camera.distance - 3.5f) < 1e-6f &&
                                glm::length(app.cursor3d - glm::vec3(0.25f, 0.5f, 0.0f)) < 1e-6f && app.settings.exposure == 1.75f &&
                                !app.settings.bloom && app.sunElevation == 33.0f && app.physics.objects().size() == 2;
                    ok &= view;
                    // multi-edit: a change to the active object goes to the other selected ones
                    {
                        std::vector<uint32_t> ids;
                        for (int i = 0; i < 3; i++) ids.push_back(w.add(ShapeType::Box, glm::vec3((float)i, 5.0f, 0.5f)));
                        float red[3];
                        for (int i = 0; i < 3; i++) w.find(ids[i])->mass = 1.0f + ids[i], red[i] = w.find(ids[i])->color.r;
                        editor::select(app, ids[0], 0, editor::Pick::Replace);
                        editor::select(app, ids[1], 0, editor::Pick::Toggle);
                        editor::select(app, ids[2], 0, editor::Pick::Toggle);
                        PhysicsObject was = *w.find(ids[2]), now = was;
                        now.friction = 0.33f, now.position.z += 1.0f, now.color.g = 0.1f;
                        *w.find(ids[2]) = now;
                        gui::multiEdit(app, was, now);
                        bool me = true;
                        for (int i = 0; i < 3; i++) {
                            const PhysicsObject* o = w.find(ids[i]);
                            me &= o->friction == 0.33f && std::fabs(o->position.z - 1.5f) < 1e-6f && o->position.x == (float)i &&
                                  o->color.g == 0.1f && o->color.r == red[i] && o->mass == 1.0f + ids[i];
                        }
                        printf("MULTIEDIT %s%c", me ? "PASSED" : "FAILED", 10);
                        ok &= me;
                    }
                    printf("SCENEFILE %s (%zu objects, %zu robots, view %s)%c", ok ? "PASSED" : "FAILED", o1.size(), r1.size(),
                           view ? "ok" : "FAILED", 10);
                    fflush(stdout);
                    std::filesystem::remove(path);
                }
            }
            // "select": selects the first object (or else the first robot) for UI captures (with BRT_PAGE).
            // "asyncload" (BRT_ROBOT_CACHE=<empty temp folder>, BRT_TEST_ROBOT=<urdf>): a robot imported from the UI is
            // prepared on a worker thread (frames keep coming, the progress shows the collision split), then appears;
            // the cache cleaner removes old entries and keeps fresh ones; a cached entry missing a piece file is
            // recomputed; Clear empties the cache.
            if (app.opt.physScript == "asyncload") {
                static int stage = 0, fails = 0;
                static uint64_t f0 = 0;
                static double worstMs = 0.0, last = 0.0;
                static bool sawSplit = false;
                static std::string file;
                PhysicsWorld& w = app.physics;
                auto check = [&](const char* what, bool ok, const std::string& more = "") {
                    printf("ASYNCLOAD %-48s %s %s%c", what, ok ? "ok" : "FAIL", more.c_str(), 10);
                    fails += !ok;
                };
                namespace fs = std::filesystem;
                double now = glfwGetTime();
                if (stage == 0 && frameIndex > 30) {
                    const char* t = std::getenv("BRT_TEST_ROBOT");
                    file = t ? t : "";
                    w.settings.collisionDetail = 3;
                    physapp::importRobotAsync(app, file);
                    check("import returns at once", w.robots().empty() && physapp::loadStatus().active);
                    f0 = frameIndex, last = now, stage = 1;
                } else if (stage == 1) {
                    worstMs = std::max(worstMs, (now - last) * 1000.0);
                    last = now;
                    physapp::LoadStatus st = physapp::loadStatus();
                    if (st.active && st.stage == "Splitting collision meshes" && st.total > 0) sawSplit = true;
                    if (st.active && (frameIndex - f0) % 15 == 0)
                        printf("ASYNCLOAD   %s: %s %d/%d (%.1f s)%c", st.label.c_str(), st.stage.c_str(), st.done, st.total, st.seconds, 10);
                    if (!st.active && !w.robots().empty()) {
                        char b[96];
                        snprintf(b, sizeof(b), "(%llu frames while loading, slowest %.0f ms)", (unsigned long long)(frameIndex - f0), worstMs);
                        check("robot appears when ready, frames keep coming", frameIndex - f0 > 3 && worstMs < 250.0, b);
                        check("progress showed the collision split", sawSplit);
                        stage = 2;
                    } else if (frameIndex - f0 > 6000) {
                        check("robot appears when ready", false, "(timeout)");
                        stage = 9;
                    }
                } else if (stage == 2 && w.robotInfo(w.robots().front().id) && !w.compiling()) {
                    int n = 0;
                    uint64_t bytes = urdf::cacheBytes(&n);
                    check("cache filled", n > 3, std::to_string(n) + " files");
                    // an old, unused entry goes; fresh ones stay
                    fs::path stale = fs::path(urdf::cacheFolder()) / "collision" / "old_part_0123456789abcdef.txt";
                    { std::ofstream(stale) << 1; }
                    std::error_code ec;
                    fs::last_write_time(stale, fs::file_time_type::clock::now() - std::chrono::hours(24 * 40), ec);
                    uint64_t freed = urdf::cleanCache(30);
                    int n2 = 0;
                    urdf::cacheBytes(&n2);
                    check("clean: 40-day-old entry removed, the rest kept", !fs::exists(stale) && n2 == n && freed > 0,
                          std::to_string(n2) + " files");
                    // a piece file lost: the entry is recomputed, the robot loads whole
                    fs::path piece;
                    for (const auto& e : fs::directory_iterator(fs::path(urdf::cacheFolder()) / "collision", ec))
                        if (e.path().extension() == ".obj") piece = e.path();
                    if (!piece.empty()) fs::remove(piece, ec);
                    std::string warn, err;
                    std::string out = urdf::prepare(file, warn, err);
                    check("missing piece recomputed", !piece.empty() && fs::exists(piece) && !out.empty(), piece.filename().string());
                    urdf::clearCache();
                    int n3 = 0;
                    check("clear empties the cache", urdf::cacheBytes(&n3) == 0 && n3 == 0, std::to_string(bytes) + " bytes before");
                    stage = 9;
                }
                if (stage == 9) {
                    printf("ASYNCLOAD %s (%d failed)%c", fails ? "FAILED" : "PASSED", fails, 10);
                    fflush(stdout);
                    stage = 10;
                }
            }
            if (app.opt.physScript == "select" && frameIndex == 20) {
                PhysicsWorld& w = app.physics;
                if (!w.objects().empty()) editor::select(app, w.objects().front().id, 0);
                else if (!w.robots().empty()) editor::select(app, 0, w.robots().front().id);
            }
            // "collision": the Collisions settings act. Collections (a box in another collection falls through the
            // block under it, onto the floor), rolling resistance (a ball stops), contact stiffness (a heavy box sinks
            // more when softer), save + open keeps them; with --robot, the robot's stiffness makes its feet sink less.
            if (app.opt.physScript == "collision") {
                static int stage = 0, fails = 0;
                static uint32_t B = 0, D = 0, E = 0, F = 0, G = 0, H = 0;
                static float robotDepth1 = 0.0f;
                PhysicsWorld& w = app.physics;
                auto check = [&](const char* what, bool ok, float a, float b) {
                    printf("COLLISION %-46s %s (%.4g, %.4g)%c", what, ok ? "ok" : "FAIL", a, b, 10);
                    fails += !ok;
                };
                auto depthOf = [&](uint32_t obj, uint32_t robot) {
                    std::vector<ContactInfo> cs;
                    w.contacts(cs);
                    float d = 0.0f;
                    for (const ContactInfo& c : cs)
                        if ((obj && (c.objectA == obj || c.objectB == obj)) || (robot && (c.robotA == robot || c.robotB == robot)))
                            d = std::max(d, c.depth);
                    return d;
                };
                bool robotReady = w.robots().empty() || (w.robotInfo(w.robots().front().id) && !w.compiling());
                if (stage == 0 && robotReady) {
                    auto box = [&](glm::vec3 p, float half, BodyType t) {
                        uint32_t id = w.add(ShapeType::Box, p);
                        PhysicsObject* o = w.find(id);
                        o->size = glm::vec3(half), o->type = t, o->position = p;
                        return id;
                    };
                    box(glm::vec3(0, -3, 0.25f), 0.25f, BodyType::Static);
                    B = box(glm::vec3(0, -3, 1.0f), 0.1f, BodyType::Dynamic);
                    box(glm::vec3(2, -3, 0.25f), 0.25f, BodyType::Static);
                    D = box(glm::vec3(2, -3, 1.0f), 0.1f, BodyType::Dynamic);
                    w.find(D)->collisionGroups = 2;
                    for (int i = 0; i < 2; i++) {
                        uint32_t id = w.add(ShapeType::Sphere, glm::vec3(-4, -6.0f - 2.0f * i, 0.1f));
                        PhysicsObject* o = w.find(id);
                        o->size = glm::vec3(0.1f), o->position = glm::vec3(-4, -6.0f - 2.0f * i, 0.1f);
                        o->initialVelocity = glm::vec3(2, 0, 0), o->damping = 0.0f;
                        o->rollingFriction = i ? 0.01f : 0.0f;
                        (i ? F : E) = id;
                    }
                    G = box(glm::vec3(4, -3, 0.1f), 0.1f, BodyType::Dynamic);
                    H = box(glm::vec3(4, -5, 0.1f), 0.1f, BodyType::Dynamic);
                    w.find(G)->mass = w.find(H)->mass = 500.0f;
                    w.find(H)->contactStiffness = 0.05f;
                    physapp::play(app);
                    stage = 1;
                } else if (stage == 1 && w.simulating() && w.simTime() >= 3.0) {
                    glm::vec3 p[6];
                    glm::quat q;
                    uint32_t ids[6] = {B, D, E, F, G, H};
                    for (int i = 0; i < 6; i++) w.pose(ids[i], p[i], q);
                    check("same collection: box rests on the block", std::fabs(p[0].z - 0.6f) < 0.02f, p[0].z, 0.6f);
                    check("other collection: box falls through, onto the floor", std::fabs(p[1].z - 0.1f) < 0.02f, p[1].z, 0.1f);
                    float rollE = p[2].x + 4.0f, rollF = p[3].x + 4.0f;
                    check("rolling resistance: the ball rolls less far", rollF < 0.6f * rollE && rollF > 0.05f, rollF, rollE);
                    // (resting boxes sleep: no contacts listed; how far they sank into the floor instead)
                    float dG = 0.1f - p[4].z, dH = 0.1f - p[5].z;
                    check("stiffness 0.05x: a box sinks deeper", dH > 4.0f * dG && dH > 1e-4f, dH * 1000.0f, dG * 1000.0f);
                    if (!w.robots().empty()) robotDepth1 = depthOf(0, w.robots().front().id);
                    physapp::stop(app);
                    stage = 2;
                } else if (stage == 2 && !w.simulating()) {
                    // save + open keeps the settings
                    RobotDesc* r = w.robots().empty() ? nullptr : w.findRobot(w.robots().front().id);
                    if (r) r->contactStiffness = 5.0f, r->collisionGroups = 1 | 4, r->frictionScale = 1.5f;
                    w.find(F)->spinFriction = 0.01f;
                    std::string path = (std::filesystem::temp_directory_path() / "electro_coll_test.electro").string();
                    std::vector<PhysicsObject> o0, o1;
                    std::vector<RobotDesc> r0, r1;
                    w.editorState(o0, r0);
                    bool io = w.save(path) && w.load(path);
                    w.editorState(o1, r1);
                    std::filesystem::remove(path);
                    bool same = io && o1.size() == o0.size();
                    for (size_t i = 0; same && i < o0.size(); i++)
                        same = o1[i].collisionGroups == o0[i].collisionGroups && o1[i].contactStiffness == o0[i].contactStiffness &&
                               o1[i].spinFriction == o0[i].spinFriction && o1[i].rollingFriction == o0[i].rollingFriction;
                    if (r)
                        same &= r1.size() == 1 && r1[0].contactStiffness == 5.0f && r1[0].collisionGroups == 5u && r1[0].frictionScale == 1.5f;
                    check("save + open keeps the settings", same, (float)o1.size(), (float)o0.size());
                    stage = r ? 3 : 5;
                } else if (stage == 3 && robotReady) {
                    physapp::play(app);
                    stage = 4;
                } else if (stage == 4 && w.simulating() && w.simTime() >= 3.0) {
                    float d5 = depthOf(0, w.robots().front().id);
                    std::vector<ContactInfo> cs;
                    w.contacts(cs);
                    float held = 0.0f;  // (still standing on the floor: its contacts carry its weight)
                    for (const ContactInfo& c : cs)
                        if (c.robotA == w.robots().front().id || c.robotB == w.robots().front().id) held += c.force;
                    const RobotInfo* ri = w.robotInfo(w.robots().front().id);
                    float weight = (ri ? ri->mass : 1.0f) * 9.81f;
                    check("robot stiffness 5x: its feet sink less", d5 < 0.7f * robotDepth1 && robotDepth1 > 0.0f && held > 0.5f * weight,
                          d5 * 1000.0f, robotDepth1 * 1000.0f);
                    printf("COLLISION   (robot contacts carry %.0f N of its %.0f N weight)%c", held, weight, 10);
                    physapp::stop(app);
                    stage = 5;
                } else if (stage == 5) {
                    printf("COLLISION %s (%d failed)%c", fails ? "FAILED" : "PASSED", fails, 10);
                    fflush(stdout);
                    stage = 6;
                }
            }
            // "robotcheck" (with --robot <file>): the robot test set's checks, one robot per run: it loads, every part is
            // found (urdf::report), its joints / motors / sensors, and 10 s of simulation without blowing up (no
            // "unstable" warning, nothing flies off or turns NaN). Prints ROBOTCHECK lines.
            // "profile": the first robot's training profile: guessed (printed), saved and read back (BRT_PROFILES=<temp
            // folder>), its parts found in the scene's model, and a ray at a foot picks that foot's shape
            if (app.opt.physScript == "profile") {
                static int stage = 0;
                static uint64_t f0 = 0;
                PhysicsWorld& w = app.physics;
                if (!f0) f0 = frameIndex;
                const RobotDesc* r = w.robots().empty() ? nullptr : &w.robots().front();
                const RobotInfo* info = r ? w.robotInfo(r->id) : nullptr;
                if (stage == 0 && info && !w.compiling()) {
                    stage = 1;
                    int fails = 0;
                    auto check = [&](bool ok, const std::string& what) {
                        if (!ok) fails++, printf("PROFILE FAIL: %s%c", what.c_str(), 10);
                    };
                    RobotProfile P;
                    std::string err;
                    check(w.guessProfile(r->path, P, err), "guess: " + err);
                    printf("PROFILE %s: base %s (%s), default pose %s%s%c", r->name.c_str(), P.baseBody.c_str(),
                           P.floating ? "floating" : "fixed", P.keyframe.empty() ? "joint values: " : "keyframe ",
                           P.keyframe.empty() ? std::to_string(P.poseJoints.size()).c_str() : P.keyframe.c_str(), 10);
                    for (const RobotProfile::Group& g : P.groups) {
                        std::string js;
                        for (const std::string& j : g.joints) js += " " + j;
                        printf("PROFILE group %s (%s, %zu):%s%c", g.name.c_str(), g.control.c_str(), g.joints.size(), js.c_str(), 10);
                    }
                    for (const RobotProfile::Part& pt : P.parts) {
                        std::string ls;
                        for (const std::string& b : pt.bodies) ls += " body:" + b;
                        for (const std::string& g : pt.geoms) ls += " " + g;
                        for (const std::string& e : pt.exclude) ls += " -" + e;
                        std::vector<int> gs;
                        w.profileShapes(r->id, pt, gs);
                        printf("PROFILE part %s: %zu shapes in the scene:%s%c", pt.name.c_str(), gs.size(), ls.c_str(), 10);
                        check(!gs.empty(), "part " + pt.name + " has no shapes in the scene");
                    }
                    std::string file, file2;
                    check(profiles::save(r->path, P, file, err), "save: " + err);
                    RobotProfile Q;
                    check(profiles::load(r->path, Q, file2, err) && file2 == file, "load back: " + err);
                    bool same = Q.floating == P.floating && Q.baseBody == P.baseBody && Q.keyframe == P.keyframe &&
                                Q.poseJoints.size() == P.poseJoints.size() && Q.groups.size() == P.groups.size() &&
                                Q.parts.size() == P.parts.size();
                    for (size_t i = 0; same && i < P.groups.size(); i++)
                        same = Q.groups[i].name == P.groups[i].name && Q.groups[i].control == P.groups[i].control &&
                               Q.groups[i].joints == P.groups[i].joints;
                    for (size_t i = 0; same && i < P.parts.size(); i++)
                        same = Q.parts[i].name == P.parts[i].name && Q.parts[i].bodies == P.parts[i].bodies &&
                               Q.parts[i].geoms == P.parts[i].geoms && Q.parts[i].exclude == P.parts[i].exclude;
                    check(same, "the saved profile reads back different");
                    printf("PROFILE saved %s, read back %s%c", file.c_str(), same ? "the same" : "DIFFERENT", 10);
                    for (const RobotProfile::Part& pt : P.parts) {  // a ray at a foot (from outside the robot) picks it
                        if (pt.name != "feet" || pt.geoms.empty()) continue;
                        std::vector<int> gs;
                        w.profileShapes(r->id, pt, gs);
                        glm::mat4 M;
                        glm::vec3 base, c;
                        glm::quat q;
                        if (gs.empty() || !w.geomPose(gs[0], M) || !w.robotBase(r->id, base, q)) continue;
                        c = glm::vec3(M[3]);
                        glm::vec3 out = c - base;
                        out.z = 0.0f;
                        out = glm::normalize(out);
                        int picked = w.pickShape(c + out * 2.0f, -out, r->id);
                        std::string want = w.shapeRef(gs[0]), got = picked >= 0 ? w.shapeRef(picked) : "nothing";
                        printf("PROFILE pick at foot %s: %s%c", want.c_str(), got.c_str(), 10);
                        check(got == want, "picking the foot gave " + got);
                    }
                    printf("PROFILE %s%c", fails ? "FAILED" : "PASSED", 10);
                    fflush(stdout);
                    if (!app.opt.capture.empty()) app.renderer.requestCapture(app.opt.capture);
                } else if (stage == 0 && frameIndex > f0 + 900) {
                    stage = 1;
                    printf("PROFILE FAILED: the robot did not load: %s%c", w.error().c_str(), 10);
                    if (!app.opt.capture.empty()) app.renderer.requestCapture(app.opt.capture);
                }
            }
            if (app.opt.physScript == "robotcheck") {
                static int stage = 0;
                static uint64_t f0 = 0;
                static bool unstable = false;
                static double maxDist = 0.0;
                PhysicsWorld& w = app.physics;
                if (!f0) f0 = frameIndex;
                const RobotDesc* r = w.robots().empty() ? nullptr : &w.robots().front();
                const RobotInfo* info = r ? w.robotInfo(r->id) : nullptr;
                if (stage == 0 && frameIndex > f0 + 600) {
                    printf("ROBOTCHECK load FAILED (no robot after 600 frames) %s%c", w.error().c_str(), 10);
                    fflush(stdout);
                    stage = 9;
                } else if (stage == 0 && info && !w.compiling()) {
                    urdf::Report rep = urdf::report(r->path);
                    std::string pk;
                    for (const std::string& p : rep.missingPackages) pk += " " + p;
                    printf("ROBOTCHECK load ok: %s, %d parts, %zu joints, %zu motors, %zu sensors, %.1f kg%c", r->name.c_str(), info->bodies,
                           info->joints.size(), info->actuators.size(), info->sensors.size(), info->mass, 10);
                    printf("ROBOTCHECK parts %s: %zu visual part(s) and %d collision shape(s) missing%s%s%c",
                           rep.missingParts.empty() && !rep.missingCollisions ? "ok" : "MISSING", rep.missingParts.size(),
                           rep.missingCollisions, pk.empty() ? "" : ", packages not found:", pk.c_str(), 10);
                    for (size_t i = 0; i < rep.missingParts.size() && i < 4; i++) printf("ROBOTCHECK   - %s%c", rep.missingParts[i].c_str(), 10);
                    physapp::play(app);
                    stage = 1;
                } else if (stage == 1 && w.simulating()) {
                    std::vector<PhysicsIssue> is;
                    w.health(is);
                    for (const PhysicsIssue& i : is)
                        if (i.kind == PhysicsIssue::Unstable) {
                            if (!unstable) printf("ROBOTCHECK   unstable at t=%.2f: %s%c", w.simTime(), i.text.c_str(), 10);
                            unstable = true;
                        }
                    glm::vec3 p;
                    glm::quat q;
                    if (r && w.robotBase(r->id, p, q)) {
                        double d = glm::length(p - r->position);
                        if (!std::isfinite(d)) d = 1e9;
                        maxDist = std::max(maxDist, d);
                    }
                    if (w.simTime() >= 10.0) {
                        // contacts: none should push with more than ~50x the robot's weight, or overlap by over 1 cm
                        std::vector<ContactInfo> cs;
                        w.contacts(cs);
                        float weight = std::max(info ? info->mass : 1.0f, 0.1f) * 9.81f, worst = 0.0f, deep = 0.0f;
                        const ContactInfo* wc = nullptr;
                        for (const ContactInfo& c : cs) {
                            if (c.force > worst) worst = c.force, wc = &c;
                            deep = std::max(deep, c.depth);
                        }
                        bool contactsOk = worst < 50.0f * weight && deep < 0.01f;
                        printf("ROBOTCHECK contacts %s: %zu contacts, strongest %.4g N (%.0fx weight)%s%s%s%s, deepest overlap %.1f mm%c",
                               contactsOk ? "ok" : "BAD", cs.size(), worst, worst / weight, wc ? " between " : "",
                               wc ? w.geomLabel(wc->geomA).c_str() : "", wc ? " and " : "", wc ? w.geomLabel(wc->geomB).c_str() : "", deep * 1000.0f, 10);
                        bool ok = !unstable && maxDist < 20.0 && w.error().empty() && contactsOk;
                        if (info) {  // where each joint ended up (deg / mm) and what it was asked for
                            std::string js;
                            char b2[96];
                            for (const RobotJoint& j : info->joints) {
                                float q = w.jointPosition(j);
                                snprintf(b2, sizeof(b2), " %s=%.0f", j.name.c_str(), j.type == 3 ? q * 57.2958f : q * 1000.0f);
                                js += b2;
                            }
                            printf("ROBOTCHECK joints:%s%c", js.c_str(), 10);
                        }
                        printf("ROBOTCHECK sim10 %s: unstable=%d, base moved up to %.2f m%s%s%c", ok ? "ok" : "FAILED", (int)unstable, maxDist,
                               w.error().empty() ? "" : ", error: ", w.error().c_str(), 10);
                        fflush(stdout);
                        physapp::pause(app);
                        stage = 2;
                    }
                }
            }
            // "rospkg": ROS package search on throwaway folders in %TEMP% (BRT_ROS_PACKAGES points the remembered packages
            // at a temp file): a package downloaded next to the robot, one somewhere else (found after Locate), the old
            // "above the file" case, a missing mesh file (loads anyway) and a xacro include from another package.
            if (app.opt.physScript == "rospkg") {
                static int stage = 0, fails = 0, waitFrames = 0;
                static uint32_t rid = 0;
                static std::filesystem::path tmp, urdfPath;
                PhysicsWorld& w = app.physics;
                auto check = [&](const char* what, bool ok) {
                    printf("ROSPKG %-52s %s%c", what, ok ? "ok" : "FAIL", 10);
                    fails += !ok;
                };
                auto put = [](const std::filesystem::path& p, const std::string& text) {
                    std::filesystem::create_directories(p.parent_path());
                    std::ofstream(p, std::ios::binary) << text;
                };
                const std::string cube =
                    "v -.1 -.1 -.1\nv .1 -.1 -.1\nv .1 .1 -.1\nv -.1 .1 -.1\nv -.1 -.1 .1\nv .1 -.1 .1\nv .1 .1 .1\nv -.1 .1 .1\n"
                    "f 1 3 2\nf 1 4 3\nf 5 6 7\nf 5 7 8\nf 1 2 6\nf 1 6 5\nf 2 3 7\nf 2 7 6\nf 3 4 8\nf 3 8 7\nf 4 1 5\nf 4 5 8\n";
                auto pkgXml = [](const char* name) { return std::string("<package format=\"3\"><name>") + name + "</name></package>\n"; };
                const char* inertial = "<inertial><mass value=\"1\"/><inertia ixx=\"0.01\" iyy=\"0.01\" izz=\"0.01\" ixy=\"0\" ixz=\"0\" iyz=\"0\"/></inertial>";
                if (stage == 0) {
                    tmp = std::filesystem::temp_directory_path() / "electro_rospkg_test";
                    std::error_code ec;
                    std::filesystem::remove_all(tmp, ec);
                    _putenv_s("BRT_ROS_PACKAGES", (tmp / "ros_packages.txt").string().c_str());
                    // downloaded separately: the URDF in one folder, its package in a repository folder beside it
                    put(tmp / "ws/Some_Repo-main/package.xml", pkgXml("split_desc"));
                    put(tmp / "ws/Some_Repo-main/meshes/cube.obj", cube);
                    put(tmp / "ws/Some_Repo-main/urdf/inc.xacro",
                        std::string("<robot xmlns:xacro=\"http://www.ros.org/wiki/xacro\"><link name=\"tip\"><visual><geometry><mesh "
                                    "filename=\"package://split_desc/meshes/cube.obj\"/></geometry></visual>") + inertial + "</link></robot>\n");
                    // somewhere else entirely
                    put(tmp / "far/deep/pkgs/far_desc/package.xml", pkgXml("far_desc"));
                    put(tmp / "far/deep/pkgs/far_desc/meshes/cube.obj", cube);
                    urdfPath = tmp / "ws/robot_sim/urdf/r.urdf";
                    put(urdfPath, std::string("<robot name=\"pkgtest\">\n") +
                                      "<link name=\"base\"><visual><geometry><mesh filename=\"package://split_desc/meshes/cube.obj\"/></geometry></visual>"
                                      "<collision><geometry><box size=\"0.2 0.2 0.2\"/></geometry></collision>" + inertial + "</link>\n"
                                      "<link name=\"arm\"><visual><origin xyz=\"0 0 0.3\"/><geometry><mesh filename=\"package://far_desc/meshes/cube.obj\"/></geometry></visual>" +
                                      inertial + "</link>\n"
                                      "<joint name=\"j1\" type=\"revolute\"><parent link=\"base\"/><child link=\"arm\"/><axis xyz=\"0 1 0\"/>"
                                      "<limit lower=\"-1\" upper=\"1\" effort=\"10\" velocity=\"2\"/></joint>\n</robot>\n");
                    std::vector<std::string> miss = urdf::missingPackages(urdfPath.string());
                    check("beside the file: found (split_desc)", miss.size() == 1 && miss[0] == "far_desc");
                    std::string err, warn;
                    rid = w.addRobot(urdfPath.string(), glm::vec3(0, 0, 0.3f), &err, &warn);
                    urdf::Report rep = urdf::report(urdfPath.string());
                    printf("ROSPKG   load: %s %s%c", err.c_str(), warn.c_str(), 10);
                    check("a package not found: the robot loads anyway", rid != 0);
                    check("... and lists what is missing", rep.missingPackages.size() == 1 && rep.missingPackages[0] == "far_desc" &&
                                                                rep.missingParts.size() == 1 && rep.missingParts[0].rfind("arm: ", 0) == 0);
                    std::string msg;
                    check("Locate: a folder holding the package", urdf::locatePackage("far_desc", (tmp / "far").string(), msg));
                    printf("ROSPKG   %s%c", msg.c_str(), 10);
                    std::string store;
                    {
                        std::ifstream f(tmp / "ros_packages.txt");
                        std::stringstream ss;
                        ss << f.rdbuf();
                        store = ss.str();
                    }
                    check("remembered (both packages)", store.find("package far_desc") != std::string::npos &&
                                                            store.find("package split_desc") != std::string::npos);
                    w.reloadRobotFiles();
                    stage = 1, waitFrames = 0;
                } else if (stage == 1 && ++waitFrames > 5 && !w.compiling()) {
                    urdf::Report rep = urdf::report(urdfPath.string());
                    check("after Locate the robot is read again, complete", rep.missingPackages.empty() && rep.missingParts.empty() && rid);
                    // the old case: the package folder above the file
                    put(tmp / "above/my_desc/package.xml", pkgXml("my_desc"));
                    put(tmp / "above/my_desc/meshes/cube.obj", cube);
                    std::filesystem::path a = tmp / "above/my_desc/urdf/a.urdf";
                    put(a, std::string("<robot name=\"a\"><link name=\"b\"><visual><geometry><mesh filename=\"package://my_desc/meshes/cube.obj\"/>"
                                       "</geometry></visual>") + inertial + "</link></robot>\n");
                    check("above the file: still found", urdf::missingPackages(a.string()).empty());
                    // a mesh file that is not there: loads anyway, listed
                    std::filesystem::path b = tmp / "above/my_desc/urdf/b.urdf";
                    put(b, std::string("<robot name=\"b\"><link name=\"b\"><visual><geometry><mesh filename=\"package://my_desc/meshes/gone.stl\"/>"
                                       "</geometry></visual>") + inertial + "</link></robot>\n");
                    std::string warn, err;
                    std::string out = urdf::prepare(b.string(), warn, err);
                    urdf::Report rb = urdf::report(b.string());
                    check("a missing mesh file: loads anyway, listed", !out.empty() && rb.missingParts.size() == 1 && rb.missingPackages.empty());
                    // xacro: $(find split_desc) from a package beside it (the script asks the engine's search)
                    std::filesystem::path x = tmp / "ws/robot_sim/urdf/x.urdf.xacro";
                    put(x, "<robot name=\"x\" xmlns:xacro=\"http://www.ros.org/wiki/xacro\">\n"
                           "  <xacro:include filename=\"$(find split_desc)/urdf/inc.xacro\"/>\n</robot>\n");
                    warn.clear(), err.clear();
                    out = urdf::prepare(x.string(), warn, err);
                    printf("ROSPKG   xacro: %s%c", err.c_str(), 10);
                    check("xacro $(find) of a package beside it", !out.empty() && urdf::report(x.string()).missingParts.empty());
                    printf("ROSPKG %s (%d failed)%c", fails ? "FAILED" : "PASSED", fails, 10);
                    fflush(stdout);
                    stage = 2;
                }
            }
            // "timeline": Blender-style playback of the recording (use with --phys-demo 4): Play on an earlier frame replays
            // the recording (unchanged), then simulating carries on live; reverse replay; Step through recorded frames;
            // Simulate from here.
            if (app.opt.physScript == "timeline") {
                static int stage = 0, fails = 0;
                static uint64_t hBefore = 0;
                static long long f15 = -1;
                static double tStage = 0.0, tLive = 0.0;
                PhysicsWorld& w = app.physics;
                auto check = [&](const char* what, bool ok) {
                    printf("TIMELINE %-50s %s%c", what, ok ? "ok" : "FAIL", 10);
                    fails += !ok;
                };
                auto frameAt = [&](double t) { return physapp::frameNear(w, t); };
                double now = glfwGetTime();
                if (stage == 0 && w.state() == SimState::Playing && w.simTime() > 2.5) {
                    f15 = (long long)frameAt(1.5);
                    hBefore = w.recordedHash((size_t)f15);
                    w.seek(frameAt(1.0));
                    check("seek pauses on that frame", w.state() == SimState::Paused && w.cursor() >= 0 &&
                                                           std::fabs(w.recordedTime((size_t)w.cursor()) - 1.0) < 0.02);
                    physapp::play(app);
                    check("Play there replays the recording", app.replayDir == 1 && w.state() == SimState::Paused);
                    tStage = now, stage = 1;
                } else if (stage == 1 && now - tStage > 0.7) {
                    double t = w.cursor() >= 0 ? w.recordedTime((size_t)w.cursor()) : -1.0;
                    printf("TIMELINE   (replaying at t = %.2f after 0.7 s)%c", t, 10);
                    check("the replay moves forward in real time", t > 1.3 && t < 2.0);
                    check("replaying leaves the recording as it was", w.recordedHash((size_t)f15) == hBefore);
                    stage = 2;
                } else if (stage == 2 && w.cursor() < 0) {
                    check("at its newest frame: simulating again (live)", w.state() == SimState::Playing && app.replayDir == 0);
                    tStage = now, stage = 3;
                } else if (stage == 3 && now - tStage > 0.5) {
                    tLive = w.simTime();
                    physapp::playReverse(app);
                    check("reverse replay starts at the newest frame",
                          app.replayDir == -1 && w.cursor() == (long long)w.recordedFrames() - 1);
                    tStage = now, stage = 4;
                } else if (stage == 4 && now - tStage > 0.6) {
                    double t = w.recordedTime((size_t)w.cursor());
                    check("the reverse replay goes back", t < tLive - 0.3);
                    physapp::pause(app);
                    long long c = w.cursor();
                    physapp::stepFrame(app);
                    check("Step: the next recorded frame", w.cursor() == c + 1);
                    size_t nBefore = w.recordedFrames();
                    physapp::simulateFromHere(app);
                    check("Simulate from here: live, later frames dropped",
                          w.state() == SimState::Playing && w.cursor() < 0 && w.recordedFrames() < nBefore);
                    printf("TIMELINE %s (%d failed)%c", fails ? "FAILED" : "PASSED", fails, 10);
                    fflush(stdout);
                    stage = 5;
                }
            }
            // "simjoint": joints held from the Robots page while simulating reach their targets (Go2: torque motors).
            // "collision": collision shapes shown (UI capture).
            if (app.opt.physScript == "collision") app.showCollision = true;
            // BRT_SHOW_CONTACTS=<distance>: contacts shown, the camera on the first robot (UI captures of the labels)
            if (const char* sc = std::getenv("BRT_SHOW_CONTACTS"); sc && !app.physics.robots().empty()) {
                app.showContacts = true;
                glm::vec3 p;
                glm::quat q;
                const RobotDesc& r0 = app.physics.robots().front();
                app.camera.pivot = (app.physics.robotBase(r0.id, p, q) ? p : r0.position) + glm::vec3(0, 0, 0.1f);
                app.camera.distance = (float)atof(sc);
                app.camera.yaw = 0.6f, app.camera.pitch = -0.6f;
            }
            if (std::getenv("BRT_SENSOR_NOISE")) app.physics.settings.sensorNoise = (float)atof(std::getenv("BRT_SENSOR_NOISE"));
            if (std::getenv("BRT_SENSOR_DELAY")) app.physics.settings.sensorDelayMs = (float)atof(std::getenv("BRT_SENSOR_DELAY"));
            // "grip": the first robot (tools/tests/grip_test.urdf) closes its fingers on a 5 cm, 0.2 kg cube and lifts it
            // 15 cm; prints where the cube ends up. BRT_GRIP_OFF=1: without grip assist (comparison).
            if (app.opt.physScript == "grip" && !app.physics.robots().empty()) {
                static uint64_t f0 = 0;
                static uint32_t cube = 0;
                PhysicsWorld& w = app.physics;
                RobotDesc* r = w.findRobot(w.robots().front().id);
                const RobotInfo* info = r ? w.robotInfo(r->id) : nullptr;
                if (info && !f0 && !w.compiling()) {
                    const char* off = std::getenv("BRT_GRIP_OFF");
                    w.settings.gripAssist = !(off && off[0] == '1');
                    r->initPose["finger_l"] = r->initPose["finger_r"] = r->initPose["lift"] = 0.0f;  // (open, down)
                    w.settings.walker = false;
                    bool sphere = std::getenv("BRT_GRIP_SPHERE") != nullptr;  // (a ball: rolls out of a weak grip)
                    cube = w.add(sphere ? ShapeType::Sphere : ShapeType::Box, r->position + glm::vec3(0.0f, 0.0f, 0.0255f));
                    PhysicsObject* o = w.find(cube);
                    o->size = glm::vec3(0.025f);
                    o->mass = std::getenv("BRT_GRIP_MASS") ? (float)atof(std::getenv("BRT_GRIP_MASS")) : 0.2f;
                    o->color = glm::vec3(0.9f, 0.4f, 0.2f);
                    w.changed();
                    app.camera.pivot = r->position + glm::vec3(0, 0, 0.15f);
                    f0 = frameIndex;
                } else if (f0 && frameIndex == f0 + 20) {
                    if (PhysicsObject* o = w.find(cube)) {  // (under the gripper where it is now: test hooks may move it)
                        o->position = r->position + glm::vec3(0.0f, 0.0f, 0.0255f);
                        w.changed();
                    }
                    physapp::play(app);
                } else if (f0 && w.simulating() && w.simTime() > 0.3 && !r->ctrl.count("finger_l")) {
                    r->ctrl["finger_l"] = 0.03f;  // close (the cube stops them at 0.01)
                } else if (f0 && std::getenv("BRT_GRIP_TRACE") && w.simulating() && cube) {
                    static double lastT = -1.0;
                    if (w.simTime() - lastT > 0.1) {
                        lastT = w.simTime();
                        glm::vec3 p;
                        glm::quat q;
                        w.pose(cube, p, q);
                        float fl = 0;
                        for (const RobotJoint& j : info->joints)
                            if (j.name == "finger_l") fl = w.jointPosition(j);
                        printf("TRACE t=%.2f cube=(%.3f %.3f %.3f) rel=(%.3f %.3f) finger_l=%.4f%c", w.simTime(), p.x, p.y, p.z, p.x - r->position.x,
                               p.y - r->position.y, fl, 10);
                    }
                }
                if (f0 && std::getenv("BRT_GRIP_STOP_AT") && w.simulating() && w.simTime() > atof(std::getenv("BRT_GRIP_STOP_AT")))
                    physapp::pause(app);  // (UI capture of a moment: e.g. the warnings during a slip)
                if (f0 && std::getenv("BRT_GRIP_VIEW")) {  // (UI capture: contacts shown, the robot's page open)
                    app.showContacts = true;
                    if (!app.selectedRobot) editor::select(app, 0, r->id);
                }
                static double healthAt = 0.95;
                if (f0 && w.simulating() && w.simTime() > healthAt && healthAt < 1.6) {
                    healthAt += 0.05;
                    std::vector<PhysicsIssue> is;
                    w.health(is);
                    std::vector<ContactInfo> cs;
                    w.contacts(cs);
                    float pressing = 0.0f;
                    for (const ContactInfo& c : cs)
                        if (c.robotA || c.robotB) pressing += c.force;
                    printf("HEALTH t=%.2f contacts=%zu robot_force=%.1fN issues=%zu%c", w.simTime(), cs.size(), pressing, is.size(), 10);
                    for (const PhysicsIssue& i : is) printf("HEALTH   [%d] %s%c", (int)i.kind, i.text.c_str(), 10);
                }
                if (f0 && w.simulating() && w.simTime() > 1.0 && !r->ctrl.count("lift")) {
                    r->ctrl["lift"] = 0.15f;
                } else if (f0 && w.simulating() && w.simTime() > 3.0 && info && cube) {
                    float fl = 0, fr = 0, lift = 0;
                    for (const RobotJoint& j : info->joints) {
                        if (j.name == "finger_l") fl = w.jointPosition(j);
                        if (j.name == "finger_r") fr = w.jointPosition(j);
                        if (j.name == "lift") lift = w.jointPosition(j);
                    }
                    glm::vec3 p;
                    glm::quat q;
                    w.pose(cube, p, q);
                    float rise = p.z - 0.025f - r->position.z;
                    printf("GRIP assist=%d lift=%.3f finger_l=%.4f finger_r=%.4f (mimic %s) cube_rise=%.3f -> %s%c", (int)w.settings.gripAssist,
                           lift, fl, fr, std::fabs(fl - fr) < 0.003f ? "ok" : "FAIL", rise, rise > 0.12f ? "HELD" : "DROPPED", 10);
                    fflush(stdout);
                    cube = 0;  // (once)
                }
            }
            // "perf": frame rate while editing, then while simulating (robots / objects from the command line).
            if (app.opt.physScript == "perf" && std::getenv("BRT_COLLISION")) app.showCollision = true;
            if (app.opt.physScript == "perf") {
                static uint64_t f0 = 0;
                static int stage = 0;
                uint64_t startAt = std::getenv("BRT_PERF_START") ? (uint64_t)atoi(std::getenv("BRT_PERF_START")) : 60;
                if (stage == 0 && frameIndex > startAt && !app.physics.compiling()) {
                    printf("PERF edit fps=%.1f cpu=%.2f gpu=%.2f%c", app.fps, app.cpuMs, app.renderer.gpuMs, 10);
                    printf("PERF edit passes");
                    for (uint32_t i = 0; i < Renderer::kTimers - 1; i++) printf(" %s=%.2f", Renderer::kTimerNames[i], app.renderer.passMs[i]);
                    printf("%c", 10);
                    physapp::play(app);
                    f0 = frameIndex, stage = 1;
                } else if (stage == 1 && frameIndex == f0 + 240) {
                    printf("PERF colliders=%zu%c", app.physics.sceneColliderCount(), 10);
                    printf("PERF sim passes");
                    for (uint32_t i = 0; i < Renderer::kTimers - 1; i++) printf(" %s=%.2f", Renderer::kTimerNames[i], app.renderer.passMs[i]);
                    printf("%c", 10);
                    for (const RobotDesc& rr : app.physics.robots())
                        if (const RobotInfo* ri = app.physics.robotInfo(rr.id))
                            for (const RobotJoint& j : ri->joints) {
                                auto ip = rr.initPose.find(j.name);
                                if (ip != rr.initPose.end())
                                    printf("PERF joint %s start=%.3f now=%.3f vel=%.3f%c", j.name.c_str(), ip->second, app.physics.jointPosition(j),
                                           app.physics.jointVelocity(j), 10);
                            }
                    printf("PERF sim fps=%.1f cpu=%.2f gpu=%.2f step_ms=%.2f steps/frame=%d contacts=%d rt=%.2f%c", app.fps, app.cpuMs,
                           app.renderer.gpuMs, app.physics.stepMs(), app.physics.stepsLastFrame(), app.physics.contactCount(),
                           app.physics.realtimeFactor(), 10);
                    fflush(stdout);
                    stage = 2;
                }
            }
            // "playview": Play keeps the view; Shift+P (first person) moves it and Stop brings it back.
            if (app.opt.physScript == "playview") {
                static int stage = 0;
                static uint64_t f1 = 0;
                static OrbitCamera before;
                auto same = [](const OrbitCamera& x, const OrbitCamera& y) {
                    return glm::length(x.pivot - y.pivot) < 1e-4f && std::fabs(x.yaw - y.yaw) < 1e-5f &&
                           std::fabs(x.pitch - y.pitch) < 1e-5f && std::fabs(x.distance - y.distance) < 1e-4f;
                };
                if (stage == 0 && frameIndex > 40) {
                    before = app.camera;
                    physapp::play(app);
                    f1 = frameIndex, stage = 1;
                } else if (stage == 1 && frameIndex == f1 + 30) {
                    printf("PLAYVIEW play keeps the view: %s, walker=%d%c", same(before, app.camera) ? "ok" : "FAIL",
                           (int)app.physics.walkerActive(), 10);
                    physapp::stop(app);
                    physapp::play(app, true);
                    f1 = frameIndex, stage = 2;
                } else if (stage == 2 && frameIndex == f1 + 30) {
                    printf("PLAYVIEW first person: walker=%d moved=%d%c", (int)app.physics.walkerActive(), (int)!same(before, app.camera), 10);
                    physapp::stop(app);
                    printf("PLAYVIEW stop restores the view: %s%c", same(before, app.camera) ? "ok" : "FAIL", 10);
                    fflush(stdout);
                    stage = 3;
                }
            }
            if (app.opt.physScript == "simjoint" && !app.physics.robots().empty()) {
                static uint64_t f0 = 0;
                PhysicsWorld& w = app.physics;
                RobotDesc* r = w.findRobot(w.robots().front().id);
                const RobotInfo* info = r ? w.robotInfo(r->id) : nullptr;
                if (info && !f0 && !w.simulating()) {
                    physapp::play(app);
                    f0 = frameIndex;
                } else if (info && f0 && frameIndex == f0 + 30) {
                    r->jointTarget["FL_hip_joint"] = 0.4f;
                    r->jointTarget["FR_thigh_joint"] = 1.6f;
                } else if (info && f0 && frameIndex == f0 + 150) {
                    for (const RobotJoint& j : info->joints)
                        if (r->jointTarget.count(j.name))
                            printf("SIMJOINT %s target=%.3f now=%.3f %s%c", j.name.c_str(), r->jointTarget[j.name], w.jointPosition(j),
                                   std::fabs(w.jointPosition(j) - r->jointTarget[j.name]) < 0.08f ? "ok" : "FAIL", 10);
                    fflush(stdout);
                }
            }
            // "export": the first robot written as Electro simulates it (BRT_EXPORT_OUT, default runs/_electro_models/test.xml).
            if (app.opt.physScript == "export" && !app.physics.robots().empty()) {
                static bool done = false;
                if (!done && app.physics.robotInfo(app.physics.robots().front().id)) {
                    done = true;
                    std::string out = std::getenv("BRT_EXPORT_OUT") ? std::getenv("BRT_EXPORT_OUT") : "runs/_electro_models/test.xml", e;
                    bool ok = app.physics.exportRobotModel(app.physics.robots().front().path, out, e);
                    printf("EXPORT %s %s %s%c", ok ? "ok" : "FAILED", out.c_str(), e.c_str(), 10);
                    fflush(stdout);
                }
            }
            // "servo": BRT_SERVO_PRESET on every motor of the first robot; at 0.5 s its first motor is sent 1 rad further;
            // prints the response (time to 50 % / 95 %, overshoot, final error) and the other joints' sag.
            if (app.opt.physScript == "servo2" && !app.physics.robots().empty()) {
                static int stage = 0;
                static std::vector<float> start;
                static double t50 = -1, t95 = -1, peak = 0;
                PhysicsWorld& w = app.physics;
                RobotDesc* r = w.findRobot(w.robots().front().id);
                const RobotInfo* info = r ? w.robotInfo(r->id) : nullptr;
                const RobotActuator* a0 = nullptr;
                if (info)
                    for (const RobotActuator& a : info->actuators)
                        if (!a0 && a.kind == ActuatorKind::Position && a.joint >= 0 && info->joints[a.joint].type == 3) a0 = &a;
                if (stage == 0 && info && a0 && !w.compiling()) {
                    if (const char* sp = std::getenv("BRT_SERVO_PRESET")) r->servoPreset = sp;
                    w.changed();
                    physapp::play(app);
                    stage = 1;
                } else if (stage == 1 && w.simulating() && w.simTime() > 0.5) {
                    start.clear();
                    for (const RobotJoint& j : info->joints) start.push_back(w.jointPosition(j));
                    r->ctrl[a0->name] = start[a0->joint] + 1.0f;
                    stage = 2;
                } else if (stage == 2) {
                    float q = w.jointPosition(info->joints[a0->joint]) - start[a0->joint];
                    double t = w.simTime() - 0.5;
                    peak = std::max(peak, (double)q);
                    if (t50 < 0 && q >= 0.5f) t50 = t;
                    if (t95 < 0 && q >= 0.95f) t95 = t;
                    if (t > 2.5) {
                        float sag = 0.0f;
                        std::string worst;
                        for (size_t k = 0; k < info->joints.size(); k++)
                            if ((int)k != a0->joint && info->joints[k].type == 3) {
                                float dq = std::fabs(w.jointPosition(info->joints[k]) - start[k]);
                                if (dq > sag) sag = dq, worst = info->joints[k].name;
                            }
                        printf("SERVO preset='%s' %s: 50%% at %.3f s, 95%% at %.3f s, overshoot %.1f deg, final error %.2f deg; "
                               "largest sag of the other joints %.1f deg (%s)%c",
                               r->servoPreset.c_str(), a0->name.c_str(), t50, t95, (peak - 1.0) * 57.2958, (q - 1.0f) * 57.2958f,
                               sag * 57.2958f, worst.c_str(), 10);
                        fflush(stdout);
                        stage = 3;
                    }
                }
            }
            // "determinism": the same start gives the same run, and a replay from the middle gives the same future.
            if (app.opt.physScript == "determinism" && !app.physics.robots().empty()) {
                static int stage = 0;
                static uint64_t hashA = 0, hashB = 0, hashC = 0;
                PhysicsWorld& w = app.physics;
                RobotDesc* r = w.findRobot(w.robots().front().id);
                auto frameAt = [&](double t) {  // first recorded frame at or after t
                    for (size_t i = 0; i < w.recordedFrames(); i++)
                        if (w.recordedTime(i) >= t - 1e-9) return (long long)i;
                    return -1LL;
                };
                if (stage == 0 && r && w.robotInfo(r->id) && !w.compiling()) {
                    editor::clearSelection(app);  // (no keyboard driving)
                    w.settings.walker = false;
                    r->command = glm::vec3(0.5f, 0.0f, 0.3f);
                    physapp::play(app);
                    stage = 1;
                } else if ((stage == 1 || stage == 3 || stage == 5) && w.simulating() && w.simTime() > 3.1 && frameAt(3.0) >= 0 && w.cursor() < 0) {
                    long long f = frameAt(3.0);
                    uint64_t h = f >= 0 ? w.recordedHash((size_t)f) : 0;
                    if (stage == 1) {
                        hashA = h;
                        printf("DETERMINISM run A: frame %lld t=%.4f hash %016llx (%zu frames, %.1f MB)%c", f, w.recordedTime((size_t)f),
                               (unsigned long long)h, w.recordedFrames(), w.recordingBytes() / 1e6, 10);
                        physapp::stop(app);
                        r->command = glm::vec3(0.5f, 0.0f, 0.3f);
                        physapp::play(app);
                        stage = 3;
                    } else if (stage == 3) {
                        hashB = h;
                        printf("DETERMINISM run B: frame %lld hash %016llx -> %s%c", f, (unsigned long long)h, hashA == hashB ? "same" : "DIFFERENT", 10);
                        long long f1 = frameAt(1.0);
                        bool ok = f1 >= 0 && w.seek((size_t)f1);
                        printf("DETERMINISM rewind to t=%.4f: %s%c", w.recordedTime((size_t)f1), ok ? "ok" : "FAIL", 10);
                        physapp::simulateFromHere(app);  // (simulates again from the shown moment)
                        stage = 5;
                    } else {
                        hashC = h;
                        printf("DETERMINISM replay from 1 s: frame %lld hash %016llx -> %s%c", f, (unsigned long long)h,
                               hashC == hashA ? "same" : "DIFFERENT", 10);
                        printf("DETERMINISM %s%c", hashA == hashB && hashA == hashC && hashA ? "PASSED" : "FAILED", 10);
                        fflush(stdout);
                        stage = 6;
                    }
                }
            }
            static bool menuArmed = false;
            if (app.opt.physScript == "menu" && frameIndex >= 30 && !menuArmed) {
                menuArmed = true;
                float mx = std::getenv("BRT_MENU_X") ? (float)atof(std::getenv("BRT_MENU_X")) : 57.0f;
                float my = std::getenv("BRT_MENU_Y") ? (float)atof(std::getenv("BRT_MENU_Y")) : 14.0f;
                static int step = 0;
                gui::setTestInput([mx, my] {
                    ImGuiIO& io = ImGui::GetIO();
                    io.AddMousePosEvent(mx, my);
                    if (step == 1) io.AddMouseButtonEvent(0, true);
                    if (step == 2) io.AddMouseButtonEvent(0, false);
                    step++;
                });
            }
            // "editor": undo / redo, multi-selection group moves, snapping, copy / paste, hide (stages a few frames
            // apart, so the history records each edit like it would after a mouse release).
            if (app.opt.physScript == "editor") {
                static uint64_t f0 = 0;
                static bool started = false;
                static uint32_t A = 0, B = 0;
                static int fails = 0;
                PhysicsWorld& w = app.physics;
                auto check = [&](const char* what, bool ok) {
                    printf("EDITOR %-34s %s%c", what, ok ? "ok" : "FAIL", 10);
                    fails += !ok;
                };
                auto approx = [](float a, float b) { return std::fabs(a - b) < 1e-3f; };
                if (!started) {
                    started = true;
                    f0 = frameIndex;
                    w.settings.walker = false;
                    A = w.add(ShapeType::Box, glm::vec3(0.0f, 0.0f, 0.5f));
                    B = w.add(ShapeType::Box, glm::vec3(2.0f, 0.0f, 0.5f));
                    w.find(B)->color = glm::vec3(0.3f, 0.6f, 0.9f);
                    w.changed();
                    app.camera.pivot = glm::vec3(1.5f, 0, 0.5f);
                    editor::select(app, A, 0);
                }
                uint64_t f = frameIndex - f0;
                if (f == 6) {
                    w.find(A)->position.x = 1.0f;  // an edit
                    w.changed();
                } else if (f == 12) {
                    editor::select(app, A, 0);
                    editor::select(app, B, 0, editor::Pick::Add);
                    editor::select(app, A, 0, editor::Pick::Add);  // (A active)
                    check("two selected", editor::selectionCount(app) == 2);
                    tgizmo::scriptedDrag(app, tgizmo::kAxis + 0, 1.0f);
                    check("group move +1 m", approx(w.find(A)->position.x, 2.0f) && approx(w.find(B)->position.x, 3.0f));
                } else if (f == 18) {
                    app.editor.snap = true;
                    app.editor.snapMove = 0.5f;
                    tgizmo::scriptedDrag(app, tgizmo::kAxis + 0, 0.3f);
                    app.editor.snap = false;
                    check("snap 2.3 -> 2.5 (group +0.5)", approx(w.find(A)->position.x, 2.5f) && approx(w.find(B)->position.x, 3.5f));
                } else if (f == 24) {
                    editor::copySelection(app);
                    editor::paste(app);
                    check("paste adds 2", w.objects().size() == 4 && editor::selectionCount(app) == 2);
                } else if (f == 30) {
                    editor::deleteSelection(app);
                    check("delete pasted", w.objects().size() == 2);
                } else if (f == 36) {
                    printf("EDITOR history:");
                    for (const editor::Snapshot& s : app.editor.undo) printf(" [%s]", s.label.c_str());
                    printf("%c", 10);
                    editor::undo(app);
                    check("undo delete", w.objects().size() == 4);
                    editor::undo(app);
                    check("undo paste", w.objects().size() == 2);
                    editor::undo(app);
                    check("undo snap move", w.find(A) && approx(w.find(A)->position.x, 2.0f) && approx(w.find(B)->position.x, 3.0f));
                    editor::undo(app);
                    check("undo group move", approx(w.find(A)->position.x, 1.0f) && approx(w.find(B)->position.x, 2.0f));
                    editor::undo(app);
                    check("undo edit", approx(w.find(A)->position.x, 0.0f));
                } else if (f == 42) {
                    for (int i = 0; i < 5; i++) editor::redo(app);
                    check("redo all", w.objects().size() == 2 && approx(w.find(A)->position.x, 2.5f));
                    check("redo list empty", app.editor.redo.empty());
                } else if (f == 48) {
                    editor::undo(app);  // (back to 4 objects)
                    w.find(A)->name = "Renamed";  // a new edit after an undo drops the redo list
                } else if (f == 54) {
                    check("new edit clears redo", app.editor.redo.empty() && editor::undoLabel(app) == "Edit Renamed");
                    editor::select(app, B, 0);
                    editor::setHidden(app, true);
                } else if (f == 60) {
                    check("hide is undoable", editor::undoLabel(app).rfind("Edit", 0) == 0);
                    editor::undo(app);
                    check("undo hide", !w.find(B)->hidden);
                    printf("EDITOR %s (%d failed)%c", fails ? "FAILED" : "PASSED", fails, 10);
                    fflush(stdout);
                }
            }
            if (app.opt.physPlay > 0 && frameIndex >= physStartFrame + (uint64_t)app.opt.physPlay) {
                physapp::play(app, app.physics.settings.walker && app.opt.physScript.rfind("walk", 0) == 0);
                app.opt.physPlay = 0;
                physPlayFrame = frameIndex;
            }
            // Scripted interaction tests (no mouse / keyboard needed).
            if (physPlayFrame && app.opt.physScript.rfind("walk", 0) == 0) {  // "walk": respawn mid-scene, "walkcam": spawn from the camera
                uint64_t f = frameIndex - physPlayFrame;
                app.physics.walkerInput(glm::normalize(glm::vec2(1.0f, 0.6f)), false, f == 200);  // walk diagonally, jump once
                if (f == 0 && app.opt.waitBridge && app.opt.physScript == "walk") {  // Blender scene: start in the middle of it, standing on its floor
                    glm::vec3 c;
                    float r;
                    app.scene.bounds(c, r);
                    RayHit h;
                    float feet = 0.0f;
                    if (app.physics.raycast(glm::vec3(c.x, c.y, c.z + 1.5f), glm::vec3(0, 0, -1), 50.0f, h)) feet = h.point.z;
                    app.physics.spawnWalker(glm::vec3(c.x, c.y, feet));
                }
                if (f == 2) physWalkStart = app.physics.walkerFeet();
            }
            // "drive": a policy-driven robot (--robot + --policy) follows a command sequence. Prints the speed it reaches
            // in each phase and writes what it saw and did to runs/_policy_probe.json (tools/train/parity_check.py).
            if ((physPlayFrame || app.physics.simulating()) && app.opt.physScript == "drive" && app.selectedRobot) {
                struct Phase {
                    const char* name;
                    glm::vec3 cmd;
                    float t1;
                };
                static const Phase phases[] = {{"stand", {0, 0, 0}, 2},           {"walk 0.5", {0.5f, 0, 0}, 7},
                                               {"run 1.0", {1.0f, 0, 0}, 11},     {"turn 1.0", {0, 0, 1.0f}, 15},
                                               {"sideways 0.4", {0, 0.4f, 0}, 19}, {"backward 0.5", {-0.5f, 0, 0}, 23}};
                const int nPhases = (int)(sizeof(phases) / sizeof(phases[0]));
                static int phase = 0, cnt = 0;
                static glm::vec3 sum(0.0f);
                static double nextProbe = 0.0;
                static std::string probes;
                static bool told = false;
                app.policyDrive = false;
                RobotDesc* rd = app.physics.findRobot(app.selectedRobot);
                double t = app.physics.simTime();
                if (!told && rd) {
                    if (auto P = app.physics.robotPolicy(rd->id)) {
                        told = true;
                        printf("POLICY %s: %d obs, %d actions, %zu layers, network check error %.2g, control %.0f Hz, physics dt %.4f%c",
                               P->checkpoint.c_str(), P->numObs, P->numActions, P->layers.size(), P->checkError, 1.0f / P->controlDt,
                               app.physics.settings.timestep, 10);
                    } else if (!app.physics.robotPolicyError(rd->id).empty()) {
                        told = true;
                        printf("POLICY error: %s%c", app.physics.robotPolicyError(rd->id).c_str(), 10);
                    }
                }
                if (rd && phase < nPhases) {
                    const Phase& ph = phases[phase];
                    rd->command = ph.cmd;
                    if (auto P = app.physics.robotPolicy(rd->id)) {  // (commands the policy was trained on)
                        if (P->command == policy::Cmd::Velocity) {
                            rd->command.x = std::clamp(rd->command.x, P->velX[0], P->velX[1]);
                            rd->command.y = std::clamp(rd->command.y, P->velY[0], P->velY[1]);
                            rd->command.z = std::clamp(rd->command.z, P->yawRate[0], P->yawRate[1]);
                        } else if (P->command == policy::Cmd::Target) {  // a point per phase, spread over the trained box
                            static const float f[6][3] = {{0.5f, 0.5f, 0.5f}, {0.9f, 0.2f, 0.3f}, {0.2f, 0.8f, 0.8f},
                                                          {0.5f, 0.1f, 0.6f}, {0.8f, 0.9f, 0.2f}, {0.3f, 0.5f, 0.9f}};
                            auto lerp = [](const float* r, float t) { return r[0] + (r[1] - r[0]) * t; };
                            rd->command = glm::vec3(lerp(P->targetX, f[phase][0]), lerp(P->targetY, f[phase][1]), lerp(P->targetZ, f[phase][2]));
                        } else
                            rd->command = glm::vec3(0.0f);
                    }
                    glm::vec3 p, v, av;
                    glm::quat q;
                    if (t > ph.t1 - 2.0 && app.physics.robotBase(rd->id, p, q, &v, &av)) {
                        sum += glm::vec3(v.x, v.y, av.z);
                        cnt++;
                    }
                    PolicyProbe pr;
                    if (t >= nextProbe && app.physics.robotPolicyProbe(rd->id, pr)) {
                        auto arr = [](const float* v, size_t n) {
                            std::string s = "[";
                            char b[32];
                            for (size_t i = 0; i < n; i++) {
                                snprintf(b, sizeof(b), "%s%.9g", i ? "," : "", v[i]);
                                s += b;
                            }
                            return s + "]";
                        };
                        char head[96];
                        snprintf(head, sizeof(head), "{\"time\":%.6f,\"step\":%d,\"command\":", pr.time, pr.steps);
                        probes += std::string(probes.empty() ? "" : ",\n") + head + arr(pr.command, 3) + ",\"obs\":" +
                                  arr(pr.obs.data(), pr.obs.size()) + ",\"action\":" + arr(pr.action.data(), pr.action.size()) +
                                  ",\"qpos\":" + arr(pr.qpos.data(), pr.qpos.size()) + ",\"qvel\":" + arr(pr.qvel.data(), pr.qvel.size()) +
                                  ",\"last\":" + arr(pr.last.data(), pr.last.size()) + ",\"objects\":{";
                        for (size_t oi = 0; oi < pr.objects.size(); oi++)
                            probes += std::string(oi ? "," : "") + "\"" + pr.objects[oi].name + "\":" + arr(pr.objects[oi].pose, 7);
                        probes += "}}";
                        nextProbe += 0.7;
                    }
                    if (t >= ph.t1) {
                        glm::vec3 avg = cnt ? sum / (float)cnt : glm::vec3(0.0f);
                        glm::vec3 bp(0.0f);
                        glm::quat bq;
                        app.physics.robotBase(rd->id, bp, bq);
                        printf("DRIVE %-13s cmd=(%+.2f %+.2f %+.2f) got=(%+.2f %+.2f %+.2f) base_z=%.3f t=%.2f%c", ph.name, rd->command.x, rd->command.y,
                               rd->command.z, avg.x, avg.y, avg.z, bp.z, t, 10);
                        phase++;
                        sum = glm::vec3(0.0f);
                        cnt = 0;
                        if (phase == nPhases) {
                            auto P = app.physics.robotPolicy(rd->id);
                            std::string fn = (std::filesystem::path(app.training.root) / "runs" / "_policy_probe.json").string();
                            if (FILE* f = fopen(fn.c_str(), "w")) {
                                fprintf(f, "{\"policy\":\"%s\",\"physics_dt\":%.9g,\"samples\":[\n%s\n]}\n", P ? P->checkpoint.c_str() : "",
                                        app.physics.settings.timestep, probes.c_str());
                                fclose(f);
                                printf("DRIVE probes written to %s%c", fn.c_str(), 10);
                            }
                            if (!app.opt.capture.empty()) app.renderer.requestCapture(app.opt.capture);
                        }
                    }
                }
            }
            // "servo": every motor of the first robot gets a command at 25% of its range; at 2 s each joint is printed
            if (physPlayFrame && app.opt.physScript == "servo" && !app.physics.robots().empty()) {
                static bool printed = false;
                RobotDesc* rd = app.physics.findRobot(app.physics.robots().front().id);
                const RobotInfo* ri = rd ? app.physics.robotInfo(rd->id) : nullptr;
                if (ri && !printed) {
                    for (const RobotActuator& a : ri->actuators) rd->ctrl[a.name] = a.lo + 0.25f * (a.hi - a.lo);
                    if (app.physics.simTime() > 2.0) {
                        printed = true;
                        for (const RobotActuator& a : ri->actuators)
                            if (a.joint >= 0)
                                printf("SERVO %s target=%.3f joint=%.3f force=%.2f%c", a.name.c_str(), rd->ctrl[a.name],
                                       app.physics.jointPosition(ri->joints[a.joint]), app.physics.actuatorForce(a.index), 10);
                    }
                }
            }
            // "wave": render-path stress (editor poses moved every frame, no physics)
            if (app.opt.physScript == "wave" && physStartFrame && frameIndex > physStartFrame + 5) {
                float t = (float)(frameIndex - physStartFrame) * 0.05f;
                int k = 0;
                for (const PhysicsObject& o : app.physics.objects()) {
                    PhysicsObject* po = app.physics.find(o.id);
                    po->position.z = 1.0f + 0.5f * std::sin(t + 0.37f * (float)k++);
                }
            }
            // "add": add shapes while playing; the worst frame time around it shows any hitch.
            if (physPlayFrame && app.opt.physScript == "add" && frameIndex >= physPlayFrame + 120 && frameIndex <= physPlayFrame + 180 &&
                (frameIndex - physPlayFrame) % 20 == 0)
                physapp::addShape(app, ShapeType::Box);
            if (physPlayFrame && app.opt.physScript.rfind("add", 0) == 0 && frameIndex > physPlayFrame + 110) physMaxFrameMs = std::max(physMaxFrameMs, dt * 1000.0f);
            if (physPlayFrame && app.opt.physScript == "grab" && frameIndex == physPlayFrame + 60 && app.selectedBody) {
                glm::vec3 p;
                glm::quat q;
                app.physics.pose(app.selectedBody, p, q);
                app.physics.beginGrab(app.selectedBody, p);
                app.physics.grabTarget(p + glm::vec3(0.0f, 2.0f, 1.0f));
                physGrabTarget = p + glm::vec3(0.0f, 2.0f, 1.0f);
            }
        }
        app.frameCounter = frameIndex;
        app.textures.collect(frameIndex);
        app.scene.update(frameIndex);
        // Frame the procedural test scene nicely once it has been built.
        if (!framedTestScene && !app.bridge.connected() && app.scene.pendingBuilds() == 0 &&
            (app.scene.instanceCount() > 0 || (!app.opt.testScene && !app.opt.waitBridge))) {
            bool empty = app.scene.instanceCount() == 0;  // (empty floor: a closer start, robot sized)
            app.camera.pivot = empty ? glm::vec3(0.0f, 0.0f, 0.4f) : glm::vec3(0.0f, 0.0f, 1.0f);
            if (glm::vec3 pv; !app.opt.pivot.empty() && sscanf(app.opt.pivot.c_str(), "%f,%f,%f", &pv.x, &pv.y, &pv.z) == 3) app.camera.pivot = pv;
            app.camera.distance = empty ? 4.0f : 26.0f;
            float yaw, pitch, dist;
            if (!app.opt.view.empty() && sscanf(app.opt.view.c_str(), "%f,%f,%f", &yaw, &pitch, &dist) == 3) {
                app.camera.yaw = yaw * kDeg;
                app.camera.pitch = pitch * kDeg;
                app.camera.distance = dist;
            }
            framedTestScene = true;
        }

        if (app.settings.useBlenderColor && app.blenderHasView && app.bridge.connected()) {
            app.settings.viewTransform = app.blenderViewTransform;
            app.settings.look = app.blenderLook;
            app.settings.exposure = app.blenderExposure;
        }
        app.renderer.frameDt = dt;
        if (app.screenshotRequest) {
            std::string dir = screenshotFolder(app);
            std::error_code ec;
            std::filesystem::create_directories(dir, ec);
            char name[64];
            time_t now = time(nullptr);
            strftime(name, sizeof(name), "Electro_%Y%m%d_%H%M%S.png", localtime(&now));
            app.renderer.requestScreenshot((std::filesystem::path(dir) / name).string(), app.screenshotRequest == 2);
            app.screenshotRequest = 0;
        }
        CameraInput cam = app.currentCamera();
        LightingInput light = app.currentLighting();
        // Emitters shaded as rectangle lights leave the GI (only while the conversion is on and in use).
        bool emittersOn = app.settings.emitterLights && light.fromBlender;
        app.scene.setEmitterMeshes(emittersOn ? app.emitterMeshIds : std::vector<uint32_t>{});
        if (app.perfMode) perfSettings = performanceSettings(app.settings);
        const RenderSettings& rsUsed = app.perfMode ? perfSettings : app.settings;
        physapp::stepBegin(app, dt);  // physics steps on a worker while the frame is recorded and submitted
        bool ok = app.renderer.drawFrame(app.scene, cam, light, rsUsed,
                                         [&](VkCommandBuffer cmd) { gui::render(cmd); });
        physapp::stepEnd(app);
        {
            std::string shot = app.renderer.takeScreenshotResult();
            if (!shot.empty()) app.toast("Saved " + shot);
        }
        cpuAccum += std::chrono::duration<float, std::milli>(std::chrono::high_resolution_clock::now() - cpuStart).count();
        frameIndex++;
        if (!ok) app.swapchainDirty = true;
        int w, h;
        glfwGetFramebufferSize(app.window, &w, &h);
        if ((uint32_t)w != app.ctx.swapExtent.width || (uint32_t)h != app.ctx.swapExtent.height) app.swapchainDirty = true;

        app.frameTimes[app.frameTimeIndex] = dt * 1000.0f;
        app.frameTimeIndex = (app.frameTimeIndex + 1) % 240;
        fpsFrames++;
        fpsTimer += dt;
        if (fpsTimer > 0.5) {
            app.fps = (float)(fpsFrames / fpsTimer);
            app.cpuMs = cpuAccum / fpsFrames;
            fpsTimer = 0;
            fpsFrames = 0;
            cpuAccum = 0;
        }

        // capture mode (automated testing)
        if (!app.opt.capture.empty()) {
            bool ready = app.scene.pendingBuilds() == 0 && (app.scene.instanceCount() > 0 || (!app.opt.testScene && !app.opt.waitBridge)) &&
                         (!app.opt.waitBridge || app.bridgeHasScene);
            if (ready) readyFrames++;
            if (readyFrames == app.opt.captureFrames) app.renderer.requestCapture(app.opt.capture);
            if (app.renderer.captureDone()) {
                printf("STATS gpu_ms=%.3f visible_meshlets=%u visible_tris=%u scene_tris=%llu instances=%zu meshes=%zu\n",
                       app.renderer.gpuMs, app.renderer.visibleMeshlets, app.renderer.visibleTriangles,
                       (unsigned long long)app.scene.totalTriangles(), app.scene.instanceCount(), app.scene.meshCount());
                {
                    float maxSpeed = 0.0f, minZ = 1e9f, maxZ = -1e9f;
                    for (const PhysicsObject& o : app.physics.objects()) {
                        glm::vec3 p;
                        glm::quat q;
                        app.physics.pose(o.id, p, q);
                        maxSpeed = std::max(maxSpeed, glm::length(app.physics.velocity(o.id)));
                        minZ = std::min(minZ, p.z);
                        maxZ = std::max(maxZ, p.z);
                    }
                    for (const RobotDesc& r : app.physics.robots()) {  // robots: how high their parts reach (fallen or standing)
                        float lo = 1e9f, hi = -1e9f;
                        int parts = 0;
                        for (const RobotVisual& v : app.physics.robotVisuals()) {
                            glm::mat4 m;
                            if (v.robotId != r.id || !app.physics.geomPose(v.geom, m)) continue;
                            parts++;
                            lo = std::min(lo, m[3].z);
                            hi = std::max(hi, m[3].z);
                        }
                        printf("ROBOT %s t=%.3f parts=%d parts_z=[%.3f %.3f]%c", r.name.c_str(), app.physics.simTime(), parts, lo, hi, 10);
                    }
                    if (!app.physics.objects().empty())
                        printf("PHYS objects=%zu t=%.3f contacts=%d max_speed=%.4f z=[%.3f %.3f] step_ms=%.3f steps=%d pieces=%zu compile_ms=%.1f err='%s'\n",
                               app.physics.objects().size(), app.physics.simTime(), app.physics.contactCount(), maxSpeed, minZ,
                               maxZ, app.physics.stepMs(), app.physics.stepsLastFrame(), app.physics.sceneColliderCount(), app.physics.compileMs(), app.physics.error().c_str());
                }
                if (app.physics.walkerActive()) {
                    glm::vec3 f = app.physics.walkerFeet();
                    printf("WALKER start=(%.2f %.2f %.2f) feet=(%.2f %.2f %.2f) grounded=%d\n", physWalkStart.x, physWalkStart.y,
                           physWalkStart.z, f.x, f.y, f.z, (int)app.physics.walkerGrounded());
                }
                if (app.opt.trainTest > 0) {
                    std::error_code ec;  // (the round-trip task file of the test)
                    std::filesystem::remove(std::filesystem::path(app.training.root) / "tasks" / "_roundtrip_test.json", ec);
                    const auto& st = app.training.stats();
                    if (!st.empty())
                        printf("TRAIN it=%d steps=%.0f sps=%.0f reward=%.4f speed_err=%.3f view=%d state=%d status='%s'%c", st.back().it,
                               st.back().steps, st.back().sps, st.back().reward, st.back().speedErr, app.training.viewCount(),
                               (int)app.training.state(), app.training.statusText().c_str(), 10);
                }
                if (app.opt.physScript == "gears") {
                    printf("GEARS t=%.2f", app.physics.simTime());
                    for (const PhysicsObject& o : app.physics.objects())
                        printf(" %s(%d)=%.2frpm", o.name.c_str(), o.gear.teeth, app.physics.gearRpm(o.id));
                    printf(" err='%s'%c", app.physics.error().c_str(), 10);
                }
                if (app.opt.physScript == "wave") printf("WAVE objects=%zu fps=%.1f cpu_ms=%.2f gpu_ms=%.2f scene_prepare_ms=%.3f%c", app.physics.objects().size(), app.fps, app.cpuMs, app.renderer.gpuMs, app.scene.prepareMs, 10);
                if (app.physics.simulating())
                    printf("SPEED steps_per_s=%.0f realtime_x=%.2f cpu_ms=%.2f physics_ms=%.2f fps=%.1f%c", app.physics.stepsPerSecond(),
                           app.physics.realtimeFactor(), app.cpuMs, app.physics.stepMs(), app.fps, 10);
                if (app.opt.physScript.rfind("add", 0) == 0) printf("HITCH max_frame_ms=%.1f compile_ms=%.1f objects=%zu%c", physMaxFrameMs,
                                                        app.physics.compileMs(), app.physics.objects().size(), 10);
                if (app.physics.grabbing()) {
                    glm::vec3 g = app.physics.grabPoint();
                    printf("GRAB target=(%.2f %.2f %.2f) point=(%.2f %.2f %.2f)\n", physGrabTarget.x, physGrabTarget.y,
                           physGrabTarget.z, g.x, g.y, g.z);
                }
                printf("PASSES");
                for (uint32_t i = 0; i < Renderer::kTimers - 1; i++)
                    printf(" %s=%.3f", Renderer::kTimerNames[i], app.renderer.passMs[i]);
                printf("\n");
                fflush(stdout);
                break;
            }
        }
    }

    if (app.physics.threaded()) {
        app.physics.unlockFrame();
        app.physics.stopThread();
    }
    vkDeviceWaitIdle(app.ctx.device);
    if (!app.opt.hwTest && app.opt.capture.empty()) app.hardware.save(userFile("hardware.json"));
    app.hardware.close();
    app.training.shutdown(&app);  // a running trainer saves its model and stops; view robots are not saved
    if (app.opt.capture.empty()) {
        saveSettings(app, userFile("settings.ini"));
        app.physics.save(userFile("physics.txt"));
    }
    app.bridge.stop();
    gui::shutdown();
    app.scene.destroy();
    app.renderer.destroy();
    app.textures.destroy();
    app.ctx.destroy();
    glfwDestroyWindow(app.window);
    glfwTerminate();
    return 0;
}
