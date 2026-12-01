#include "physics_app.h"
#include "policy.h"

#include "app.h"
#include "gui.h"
#include <filesystem>
#include "urdf_fix.h"

#define GLFW_INCLUDE_NONE
#include <GLFW/glfw3.h>
#include <glm/gtc/matrix_transform.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <chrono>
#include <deque>
#include <future>
#include <unordered_set>

namespace physapp {
namespace {

uint64_t fnv(const void* data, size_t n, uint64_t h = 1469598103934665603ull) {
    const uint8_t* p = (const uint8_t*)data;
    for (size_t i = 0; i < n; i++) h = (h ^ p[i]) * 1099511628211ull;
    return h;
}

// Everything that changes the render mesh of an object (its look is per instance).
uint64_t meshKey(const PhysicsObject& o) {
    struct K {
        uint32_t shape;
        float size[3];
    } k{(uint32_t)o.shape, {o.size.x, o.size.y, o.size.z}};
    if (o.shape == ShapeType::Sphere) k.size[1] = k.size[2] = 0.0f;
    if (o.shape == ShapeType::Capsule || o.shape == ShapeType::Cylinder) k.size[1] = 0.0f;
    uint64_t h = fnv(&k, sizeof(k));
    if (o.shape == ShapeType::Gear) {  // the tooth shape
        const GearParams& g = o.gear;
        float f[5] = {g.module, g.thickness, g.pressureAngle, g.bore, g.backlash};
        h = fnv(&g.teeth, sizeof(g.teeth), h);
        h = fnv(f, sizeof(f), h);
    }
    return h;
}

glm::vec3 halfExtent(const PhysicsObject& o) {
    switch (o.shape) {
        case ShapeType::Box: return o.size;
        case ShapeType::Sphere: return glm::vec3(o.size.x);
        case ShapeType::Capsule: return glm::vec3(o.size.x, o.size.x, o.size.z + o.size.x);
        case ShapeType::Cylinder: return glm::vec3(o.size.x, o.size.x, o.size.z);
        case ShapeType::Gear: return o.size;
    }
    return o.size;
}

bool keyDown(GLFWwindow* w, int k) { return glfwGetKey(w, k) == GLFW_PRESS; }

glm::vec3 viewForward(const App& a) {
    glm::mat4 inv = glm::inverse(a.currentCamera().view);
    return -glm::normalize(glm::vec3(inv[2]));
}

glm::vec3 viewEye(const App& a) { return glm::vec3(glm::inverse(a.currentCamera().view)[3]); }

// Horizontal forward / right of the camera (for walking and placing things).
void flatAxes(const App& a, glm::vec2& fwd, glm::vec2& right) {
    glm::vec3 f = viewForward(a);
    fwd = glm::vec2(f.x, f.y);
    if (glm::length(fwd) < 1e-4f) fwd = glm::vec2(std::cos(a.camera.yaw), std::sin(a.camera.yaw));
    fwd = glm::normalize(fwd);
    right = glm::vec2(fwd.y, -fwd.x);
}

float groundZ(const App& a) { return a.physics.settings.ground ? a.physics.settings.groundHeight : 0.0f; }

// Where new objects go: where the view centre hits something, else the orbit pivot / in front of the walker.
glm::vec3 spawnPoint(App& a, float halfHeight) {
    PhysicsWorld& w = a.physics;
    glm::vec3 p;
    glm::vec2 cs;
    bool cursorInView = !w.walkerActive() && project(a, a.cursor3d, cs) && cs.x >= 0 && cs.y >= 0;
    if (cursorInView) {  // (Blender: at the 3D cursor, resting on it)
        int ww = 0, wh = 0;
        glfwGetWindowSize(a.window, &ww, &wh);
        cursorInView = cs.x <= ww && cs.y <= wh;
    }
    if (cursorInView) {
        p = a.cursor3d + glm::vec3(0.0f, 0.0f, halfHeight + 0.001f);
    } else if (w.walkerActive()) {
        glm::vec2 f, r;
        flatAxes(a, f, r);
        p = w.walkerEye() + glm::vec3(f * 1.6f, 0.2f);
    } else {
        glm::vec3 o = viewEye(a), d = viewForward(a);
        RayHit h;
        if (w.raycast(o, d, 500.0f, h) && h.distance < 60.0f) p = h.point + h.normal * halfHeight + glm::vec3(0, 0, 0.8f);
        else p = a.camera.pivot + glm::vec3(0, 0, 0.8f);
    }
    if (w.settings.ground) p.z = std::max(p.z, w.settings.groundHeight + halfHeight + 0.01f);
    return p;
}

bool rayPlane(const glm::vec3& o, const glm::vec3& d, const glm::vec3& pp, const glm::vec3& pn, glm::vec3& out) {
    float den = glm::dot(d, pn);
    if (std::fabs(den) < 1e-4f) return false;
    float t = glm::dot(pp - o, pn) / den;
    if (t < 0.0f || t > 2000.0f) return false;
    out = o + d * t;
    return true;
}

void uploadMesh(App& a, uint32_t meshId, const PhysicsObject& o) {
    std::vector<float> p, n;
    if (o.shape == ShapeType::Gear) buildGearMesh(o.gear, p, n);
    else buildPrimitiveMesh(o.shape, o.size, p, n);
    Material m;  // white: each instance brings its own colour
    a.scene.submitMesh(meshId, m, std::move(p), std::move(n));
}
// A convex hull needs volume: flat pieces get thickness (pushed back along their plane normal), points and
// lines are dropped.
bool sanitizePiece(std::vector<glm::vec3>& pts, float thick) {
    if (pts.size() < 3) return false;
    size_t i0 = 0, i1 = 0;
    float best = 0.0f;
    for (size_t i = 1; i < pts.size(); i++) {
        float d = glm::length(pts[i] - pts[0]);
        if (d > best) best = d, i1 = i;
    }
    for (size_t i = 0; i < pts.size(); i++) {
        float d = glm::length(pts[i] - pts[i1]);
        if (d > best) best = d, i0 = i;
    }
    if (best < 1e-4f) return false;
    glm::vec3 a = pts[i0], ab = glm::normalize(pts[i1] - pts[i0]);
    size_t i2 = 0;
    best = 0.0f;
    for (size_t i = 0; i < pts.size(); i++) {
        glm::vec3 v = pts[i] - a;
        float d = glm::length(v - ab * glm::dot(v, ab));
        if (d > best) best = d, i2 = i;
    }
    if (best < 1e-4f) return false;  // a line
    glm::vec3 n = glm::normalize(glm::cross(pts[i1] - a, pts[i2] - a));
    float lo = 0.0f, hi = 0.0f;
    for (const glm::vec3& p : pts) {
        float d = glm::dot(p - a, n);
        lo = std::min(lo, d);
        hi = std::max(hi, d);
    }
    if (hi - lo < 1e-3f) {
        if (n.z < 0.0f) n = -n;
        size_t c = pts.size();
        for (size_t i = 0; i < c; i++) pts.push_back(pts[i] - n * thick);
    }
    return true;
}

// Static scene meshes -> convex pieces in world space (hulls of convex meshes, thin prisms under the triangles
// of the others).
std::vector<std::vector<glm::vec3>> buildScenePieces(const App& a, size_t limit) {
    std::vector<std::vector<glm::vec3>> pieces;
    for (const InstanceDesc& inst : a.scene.staticInstances()) {
        auto cs = a.scene.collision(inst.meshId);
        if (!cs) continue;
        glm::mat3 M3(inst.model);
        glm::mat3 N = glm::transpose(glm::inverse(M3));
        float s = std::max(glm::length(M3[0]), std::max(glm::length(M3[1]), glm::length(M3[2])));
        auto xf = [&](const glm::vec3& v) { return glm::vec3(inst.model * glm::vec4(v, 1.0f)); };
        for (const CollisionPart& part : cs->parts) {
            float size = part.diag * s;
            float thick = std::clamp(0.02f * size, 0.05f, 0.5f);
            // Small concave details (handles, greebles, fittings) are fine as hulls.
            bool hull = part.convex || size < 1.2f;
            if (hull) {
                std::vector<glm::vec3> piece;
                piece.reserve(part.verts.size() * 2);
                for (const glm::vec3& v : part.verts) piece.push_back(xf(v));
                glm::vec3 n = N * part.flatNormal;
                if (part.flat && glm::length(n) > 1e-12f) {
                    n = glm::normalize(n);
                    if (n.z < 0.0f) n = -n;  // floors / slabs: the thickness goes below the surface
                    size_t k = piece.size();
                    for (size_t i = 0; i < k; i++) piece.push_back(piece[i] - n * thick);
                }
                if (sanitizePiece(piece, thick)) pieces.push_back(std::move(piece));
            } else {
                // Slabs: each nearly flat patch with a copy pushed back along its normal (behind the surface).
                for (size_t k = 0; k < part.patches.size(); k++) {
                    glm::vec3 n = N * part.patchNormals[k];
                    if (glm::length(n) < 1e-12f) continue;
                    n = glm::normalize(n);
                    std::vector<glm::vec3> piece;
                    piece.reserve(part.patches[k].size() * 2);
                    for (uint32_t vi : part.patches[k]) piece.push_back(xf(part.verts[vi]));
                    size_t c = piece.size();
                    for (size_t i = 0; i < c; i++) piece.push_back(piece[i] - n * thick);
                    if (sanitizePiece(piece, thick)) pieces.push_back(std::move(piece));
                }
            }
        }
        if (pieces.size() >= limit) break;
    }
    return pieces;
}
}  // namespace

// ------------------------------------------------------------------ camera rays
bool cameraRay(const App& a, double mx, double my, glm::vec3& origin, glm::vec3& dir) {
    int ww, wh;
    glfwGetWindowSize(a.window, &ww, &wh);
    if (ww <= 0 || wh <= 0) return false;
    CameraInput c = a.currentCamera();
    float aspect = (float)a.ctx.swapExtent.width / std::max(1.0f, (float)a.ctx.swapExtent.height);
    float x = 2.0f * (float)mx / ww - 1.0f, y = 1.0f - 2.0f * (float)my / wh;
    glm::mat4 inv = glm::inverse(c.view);
    if (c.ortho) {
        dir = -glm::normalize(glm::vec3(inv[2]));
        origin = glm::vec3(inv * glm::vec4(x * c.orthoHalfHeight * aspect, y * c.orthoHalfHeight, 0.0f, 1.0f)) - dir * 1000.0f;
    } else {
        float t = std::tan(c.fovY * 0.5f);
        origin = glm::vec3(inv[3]);
        dir = glm::normalize(glm::mat3(inv) * glm::vec3(x * t * aspect, y * t, -1.0f));
    }
    return true;
}

bool project(const App& a, const glm::vec3& p, glm::vec2& out) {
    int ww, wh;
    glfwGetWindowSize(a.window, &ww, &wh);
    if (ww <= 0 || wh <= 0) return false;
    CameraInput c = a.currentCamera();
    float aspect = (float)a.ctx.swapExtent.width / std::max(1.0f, (float)a.ctx.swapExtent.height);
    glm::vec3 v = glm::vec3(c.view * glm::vec4(p, 1.0f));
    float x, y;
    if (c.ortho) {
        x = v.x / (c.orthoHalfHeight * aspect);
        y = v.y / c.orthoHalfHeight;
    } else {
        if (v.z > -1e-3f) return false;
        float t = std::tan(c.fovY * 0.5f);
        x = v.x / (-v.z * t * aspect);
        y = v.y / (-v.z * t);
    }
    out = glm::vec2((x + 1.0f) * 0.5f * ww, (1.0f - y) * 0.5f * wh);
    return true;
}

// ------------------------------------------------------------------ simulation control
// The recorded frame nearest simulation time t.
size_t frameNear(const PhysicsWorld& w, double t) {
    size_t n = w.recordedFrames(), lo = 0, hi = n ? n - 1 : 0;
    while (lo < hi) {
        size_t mid = (lo + hi) / 2;
        if (w.recordedTime(mid) < t) lo = mid + 1;
        else hi = mid;
    }
    if (lo > 0 && std::fabs(w.recordedTime(lo - 1) - t) <= std::fabs(w.recordedTime(lo) - t)) lo--;
    return lo;
}

bool isPlaying(const App& a) { return a.physics.state() == SimState::Playing || a.replayDir != 0; }

void playReverse(App& a) {
    PhysicsWorld& w = a.physics;
    size_t n = w.recordedFrames();
    if (!w.simulating() || n == 0) return;
    if (w.cursor() < 0) w.seek(n - 1);
    a.replayDir = -1;
    a.replayTime = w.recordedTime((size_t)std::max(w.cursor(), 0LL));
}

void simulateFromHere(App& a) {
    a.replayDir = 0;
    if (a.physics.state() == SimState::Paused) {
        a.physics.play();  // (paused after a seek: the recording after this moment is dropped)
        a.renderer.resetHistory();
    }
}

void play(App& a, bool firstPerson) {
    PhysicsWorld& w = a.physics;
    if (w.state() == SimState::Paused && w.cursor() >= 0 && !firstPerson) {  // an earlier moment: replay the recording
        a.replayDir = 1;
        a.replayTime = w.recordedTime((size_t)w.cursor());
        return;
    }
    a.replayDir = 0;
    if (w.state() == SimState::Edit) {
        if (firstPerson) {
            a.physSavedCamera = a.camera;
            a.physSavedFollow = a.followBlender;
            a.physCameraSaved = true;
            w.settings.walker = true;
            // Find a place to stand: a walkable floor under the point with head room above it. Tried in order:
            // under the camera (when it is not high up), in front of the orbit pivot, at the pivot, scene centre.
            w.waitIdle();  // ray casts below need the current scene colliders
            glm::vec3 eye = viewEye(a);
            glm::vec2 f, r;
            flatAxes(a, f, r);
            float hgt = w.settings.walkerHeight;
            auto stand = [&](const glm::vec3& from, glm::vec3& feet, bool sceneFloor) {
                RayHit h, up;
                up.distance = 0.0f;
                bool hit = w.raycast(from, glm::vec3(0, 0, -1), 60.0f, h);
                if (!hit || h.normal.z < 0.6f) return false;
                if (w.raycast(h.point + glm::vec3(0, 0, 0.05f), glm::vec3(0, 0, 1), 60.0f, up) && up.distance < hgt + 0.1f)
                    return false;  // no head room
                // First choice: indoors (a roof of the scene above), so you start inside rooms / tunnels.
                if (sceneFloor && !(up.distance > 0.0f && up.scene && up.distance < 40.0f)) return false;
                feet = h.point;
                return true;
            };
            glm::vec3 pv = a.camera.pivot, bc(0.0f);
            float br = 0.0f;
            std::vector<glm::vec3> tries;
            RayHit below;
            bool eyeLow = w.raycast(eye, glm::vec3(0, 0, -1), 60.0f, below) && below.distance < 6.0f;
            if (eyeLow) tries.push_back(eye);
            tries.push_back(glm::vec3(glm::vec2(pv) - f * 4.0f, pv.z + 1.5f));
            tries.push_back(pv + glm::vec3(0, 0, 1.5f));
            if (a.scene.bounds(bc, br)) tries.push_back(bc + glm::vec3(0, 0, 1.0f));
            if (!eyeLow) tries.push_back(eye);
            glm::vec3 feet(0.0f);
            bool found = false;
            for (int pass = 0; pass < 2 && !found; pass++)
                for (const glm::vec3& t : tries)
                    if ((found = stand(t, feet, pass == 0))) break;
            if (!found) feet = glm::vec3(eye.x, eye.y, w.settings.ground ? w.settings.groundHeight : eye.z - hgt);
            w.spawnWalker(feet);
            a.followBlender = false;
            OrbitCamera& c = a.camera;
            c.ortho = false;
            c.yaw = std::atan2(f.y, f.x);
            c.pitch = 0.0f;
            c.distance = 1.0f;
        }
    }
    w.play();
    a.renderer.resetHistory();
}

void pause(App& a) {
    a.replayDir = 0;
    a.physics.pause();
}

void stop(App& a) {
    a.replayDir = 0;
    a.physics.reset();
    for (const RobotDesc& r : a.physics.robots())  // (joints held from the Robots page let go)
        if (RobotDesc* d = a.physics.findRobot(r.id)) d->jointTarget.clear();
    a.physDrag = {};
    if (a.physCameraSaved) {
        a.camera = a.physSavedCamera;
        a.followBlender = a.physSavedFollow;
        a.physCameraSaved = false;
    }
    a.renderer.resetHistory();
}

void stepFrame(App& a) {
    PhysicsWorld& w = a.physics;
    if (w.cursor() >= 0) {  // in the recording: its next frame (the newest: back to live)
        a.replayDir = 0;
        if ((size_t)w.cursor() + 1 < w.recordedFrames()) w.seek((size_t)w.cursor() + 1);
        else w.live();
        return;
    }
    a.replayDir = 0;
    if (a.physics.state() == SimState::Edit) {
        play(a);
        a.physics.pause();
    }
    a.physics.stepOnce();
}

uint32_t addShape(App& a, ShapeType shape) {
    uint32_t id = a.physics.add(shape, glm::vec3(0.0f));
    PhysicsObject* o = a.physics.find(id);
    o->position = spawnPoint(a, halfExtent(*o).z);
    a.physics.changed();
    a.selectedBody = id;
    return id;
}

uint32_t addMeshingGear(App& a, int teeth) {
    PhysicsWorld& w = a.physics;
    const PhysicsObject* p = w.find(a.selectedBody);
    if (!p || p->shape != ShapeType::Gear) return 0;
    // On the side of the selected gear that faces the camera's right (in that gear's plane).
    CameraInput cam = a.currentCamera();
    glm::vec3 right = glm::vec3(glm::inverse(cam.view)[0]);
    glm::vec3 local = glm::inverse(glm::normalize(p->rotation)) * right;
    float angle = (std::fabs(local.x) + std::fabs(local.y) > 1e-3f) ? std::atan2(local.y, local.x) : 0.0f;
    GearParams pg = p->gear;
    uint32_t id = w.addMeshingGear(p->id, teeth, angle);
    if (id) a.selectedBody = id;
    if (const PhysicsObject* n = w.find(id); n && gearsInterfere(pg, n->gear))
        a.toast("These gears interfere (too few teeth on the small one): they may jam");
    return id;
}

void addStack(App& a, int rows) {
    PhysicsWorld& w = a.physics;
    const float h = 0.2f;  // half size of each box
    glm::vec3 base = spawnPoint(a, h);
    base.z = groundZ(a);
    if (!w.settings.ground) base.z = spawnPoint(a, h).z - 0.8f - h;
    glm::vec2 f, r;
    flatAxes(a, f, r);
    float yaw = std::atan2(r.y, r.x);
    glm::quat q = glm::angleAxis(yaw, glm::vec3(0, 0, 1));
    uint32_t last = 0;
    for (int row = 0; row < rows; row++) {
        int count = rows - row;
        for (int i = 0; i < count; i++) {
            float x = (i - (count - 1) * 0.5f) * (2.0f * h + 0.01f);
            uint32_t id = w.add(ShapeType::Box, glm::vec3(0.0f));
            PhysicsObject* o = w.find(id);
            o->size = glm::vec3(h);
            o->position = base + glm::vec3(r * x, h + row * (2.0f * h + 0.002f) + 0.001f);
            o->rotation = q;
            o->mass = 2.0f;
            last = id;
        }
    }
    w.changed();
    a.selectedBody = last;
}

// Where a new robot goes, and the ROS packages it needs that cannot be found (asked for once, remembered).
static glm::vec3 robotPlacement(App& a, const std::string& path) {
    PhysicsWorld& w = a.physics;
    // On the floor where the view centre points (the file's own origin height is kept above it).
    glm::vec3 pos = a.camera.pivot;
    pos.z = groundZ(a);
    glm::vec3 atCursor = spawnPoint(a, 0.0f);  // (the 3D cursor when it is in view)
    bool useCursor = glm::length(atCursor - a.cursor3d) < 0.01f;
    RayHit h;
    glm::vec3 o = viewEye(a), d = viewForward(a);
    if (w.walkerActive()) {
        glm::vec2 f, r;
        flatAxes(a, f, r);
        o = w.walkerEye() + glm::vec3(f * 2.0f, 0.5f);
        d = glm::vec3(0, 0, -1);
    }
    if (w.raycast(o, d, 500.0f, h) && h.distance < 80.0f && !h.robotId) pos = h.point;
    if (useCursor) pos = a.cursor3d;
    // ROS robots: packages the file names that cannot be found are asked for once (remembered); cancelled, the robot
    // loads without those parts (the Object tab lists them, with Locate)
    if ((urdf::isUrdf(path) || urdf::isXacro(path)) && a.opt.capture.empty() && a.opt.physScript.empty()) {
        for (const std::string& pkg : urdf::missingPackages(path)) {
            std::string folder = gui::pickFolder(a, "Where is the ROS package \"" + pkg + "\"? " +
                                                        std::filesystem::path(path).filename().string() +
                                                        " uses it. Pick its folder, or a folder that holds it");
            if (folder.empty()) continue;
            std::string msg;
            urdf::locatePackage(pkg, folder, msg);
            a.toast(msg);
        }
    }
    return pos;
}

static uint32_t addRobotAt(App& a, const std::string& path, const glm::vec3& pos) {
    PhysicsWorld& w = a.physics;
    std::string err, warn;
    uint32_t id = w.addRobot(path, pos, &err, &warn);
    if (!id) {
        a.toast("Could not load the robot: " + err.substr(0, 300));
        fprintf(stderr, "Robot %s: %s\n", path.c_str(), err.c_str());
        return 0;
    }
    a.selectedRobot = id;
    a.selectedBody = 0;
    a.toast("Loaded " + w.findRobot(id)->name + (warn.empty() ? "" : ". " + warn));
    if (!warn.empty()) printf("Robot %s: %s\n", path.c_str(), warn.c_str());
    return id;
}

uint32_t importRobot(App& a, const std::string& path) { return addRobotAt(a, path, robotPlacement(a, path)); }

// ---- robot files prepared on a worker thread
namespace {
struct LoadJob {
    std::vector<std::string> files;
    std::string label;
    std::function<void(App&)> then;
    std::future<void> work;
    std::chrono::steady_clock::time_point start;
};
std::deque<LoadJob> g_loads;

bool needsPreparing(const std::string& f) { return urdf::isUrdf(f) || urdf::isXacro(f); }

void pollLoads(App& a) {
    while (!g_loads.empty()) {
        LoadJob& j = g_loads.front();
        if (!j.work.valid()) {  // start it (the collision detail of now)
            urdf::setCollisionDetail(a.physics.settings.collisionDetail);
            j.start = std::chrono::steady_clock::now();
            std::vector<std::string> files = j.files;
            j.work = std::async(std::launch::async, [files] {
                for (const std::string& f : files) {
                    std::string warn, err;
                    urdf::prepare(f, warn, err);  // (errors are reported by the real load, from the cache)
                }
            });
        }
        if (j.work.wait_for(std::chrono::seconds(0)) != std::future_status::ready) return;
        j.work.get();
        std::function<void(App&)> then = std::move(j.then);
        g_loads.pop_front();
        then(a);
    }
}
}  // namespace

void afterRobotFilesReady(App& a, const std::vector<std::string>& files, const std::string& label, std::function<void(App&)> then) {
    std::vector<std::string> todo;
    for (const std::string& f : files)
        if (needsPreparing(f)) todo.push_back(f);
    if (todo.empty() && g_loads.empty()) {  // nothing slow to do (MJCF): now
        then(a);
        return;
    }
    LoadJob j;
    j.files = todo;
    j.label = label;
    j.then = std::move(then);
    g_loads.push_back(std::move(j));
    pollLoads(a);
}

void importRobotAsync(App& a, const std::string& path) {
    glm::vec3 pos = robotPlacement(a, path);  // (now: where you are looking, and the package questions)
    afterRobotFilesReady(a, {path}, std::filesystem::path(path).filename().string(),
                         [path, pos](App& app) { addRobotAt(app, path, pos); });
}

LoadStatus loadStatus() {
    LoadStatus s;
    if (g_loads.empty()) return s;
    const LoadJob& j = g_loads.front();
    s.active = true;
    s.label = j.label;
    s.queued = (int)g_loads.size() - 1;
    if (j.work.valid()) s.seconds = std::chrono::duration<float>(std::chrono::steady_clock::now() - j.start).count();
    urdf::Progress p = urdf::progress();
    s.stage = p.stage.empty() ? "Reading the robot file" : p.stage;
    s.done = p.done, s.total = p.total;
    return s;
}

void deleteSelected(App& a) { editor::deleteSelection(a); }

void duplicateSelected(App& a) { editor::duplicateSelection(a); }

// ------------------------------------------------------------------ per frame
void stepBegin(App& a, float dt) {
    static const bool sync = getenv("BRT_PHYS_SYNC") != nullptr;
    if (a.physics.threaded()) a.physics.unlockFrame();  // (the physics thread steps while the frame renders)
    else if (!sync) a.physics.beginUpdate(dt);
}

void stepEnd(App& a) {
    if (a.physics.threaded()) a.physics.lockFrame();
    else a.physics.finishUpdate();
}

void update(App& a, float dt) {
    pollLoads(a);     // (robots whose files are ready appear)
    editor::tick(a);  // (records an undo step when an edit has finished)
    PhysicsWorld& w = a.physics;

    // ---- timeline: replaying the recording (real time x the time scale), then live again at its newest moment
    if (a.replayDir != 0) {
        size_t n = w.recordedFrames();
        if (!w.simulating() || n == 0 || w.cursor() < 0) {
            a.replayDir = 0;
        } else {
            a.replayTime += a.replayDir * (double)std::min(dt, 0.1f) * std::max(w.settings.timeScale, 0.01f);
            double endT = a.frameEnd / 60.0, startT = std::max(a.frameStart / 60.0, w.recordedTime(0));
            if (a.replayDir > 0 && a.stopAtEnd && a.replayTime >= endT && w.recordedTime((size_t)w.cursor()) < endT) {
                w.seek(frameNear(w, endT));  // (the End frame: playback stops there, like Blender's)
                a.replayDir = 0;
            } else if (a.replayDir > 0 && a.replayTime >= w.recordedTime(n - 1)) {
                a.replayDir = 0;
                w.live();
                w.play();  // (the newest moment: simulating continues)
            } else if (a.replayDir < 0 && a.replayTime <= startT) {
                w.seek(frameNear(w, startT));
                a.replayDir = 0;
            } else {
                size_t i = frameNear(w, a.replayTime);
                if ((long long)i != w.cursor()) w.seek(i);
            }
        }
    }
    // ---- the End frame: live simulation pauses when it gets there (Play again carries on past it)
    {
        static double lastT = 0.0;
        double t = w.simulating() ? w.simTime() : 0.0, endT = a.frameEnd / 60.0;
        if (a.stopAtEnd && w.state() == SimState::Playing && w.cursor() < 0 && lastT < endT && t >= endT && a.opt.physScript.empty()) {
            w.pause();
            a.toast("End frame reached: the simulation paused (Play continues, Timeline > Playback to change it)");
        }
        lastT = t;
    }

    // ---- static scene colliders (rebuilt once the scene has stopped changing for a moment)
    double now = glfwGetTime();
    uint64_t cv = a.scene.collisionVersion();
    if (cv != a.physColSeen) {
        a.physColSeen = cv;
        a.physColTime = now;
    }
    bool want = w.settings.sceneCollision;
    if ((a.physColApplied != a.physColSeen || want != a.physColEnabled) && now - a.physColTime > 0.3) {
        a.physColApplied = a.physColSeen;
        a.physColEnabled = want;
        w.setSceneColliders(want ? buildScenePieces(a, 12000) : std::vector<std::vector<glm::vec3>>{});
    }

    static const bool sync = getenv("BRT_PHYS_SYNC") != nullptr;
    if (sync) w.update(dt);  // (else stepped during the previous frame's rendering: stepBegin / stepEnd)

    // ---- first-person camera on the walker
    if (w.walkerActive()) {
        OrbitCamera& c = a.camera;
        c.distance = 1.0f;
        c.pivot = w.walkerEye() + c.forward() * c.distance;
        a.followBlender = false;
    }

    // ---- render meshes: one per distinct shape + size, shared by every object using it (instancing);
    // the colour / roughness / metal travel with each instance.
    if (a.scene.clearCount() != a.physSceneEpoch) {  // the scene was cleared: our meshes are gone too
        a.physSceneEpoch = a.scene.clearCount();
        a.physShapeMeshes.clear();
        a.physGroundMesh = false;
        a.physLastInstances.clear();
    }
    std::vector<uint32_t> meshOf(w.objects().size());
    std::unordered_map<uint64_t, bool> used;
    used.reserve(a.physShapeMeshes.size() + 4);
    for (size_t i = 0; i < w.objects().size(); i++) {
        const PhysicsObject& o = w.objects()[i];
        uint64_t key = meshKey(o);
        auto it = a.physShapeMeshes.find(key);
        if (it == a.physShapeMeshes.end()) {
            uint32_t mid = kMeshBase + (a.physNextMesh++ & 0x00FFFFFFu);
            uploadMesh(a, mid, o);
            it = a.physShapeMeshes.emplace(key, mid).first;
        }
        meshOf[i] = it->second;
        used[key] = true;
    }
    // Robot parts: one mesh per distinct part (model mesh or primitive), shared by every robot using it.
    for (const RobotVisual& v : w.robotVisuals()) {
        used[v.meshKey] = true;
        if (a.physShapeMeshes.count(v.meshKey)) continue;
        std::vector<float> p, n, uv;
        Material m;
        if (v.kind == 5) {
            if (!w.geomMesh(v.geom, p, n, v.texture >= 0 ? &uv : nullptr)) continue;
            if (v.texture >= 0 && !uv.empty()) {  // its texture, uploaded once per (file, texture)
                auto t = a.physTextures.find(v.textureKey);
                if (t == a.physTextures.end()) {
                    int tw = 0, th = 0;
                    std::vector<uint8_t> px;
                    if (w.textureRGBA(v.texture, tw, th, px)) {
                        uint32_t tid = kRobotTextureBase + (uint32_t)a.physTextures.size();
                        a.textures.upload(tid, (uint32_t)tw, (uint32_t)th, TEX_SRGB8, px.data(), a.frameCounter);
                        t = a.physTextures.emplace(v.textureKey, tid).first;
                    }
                }
                if (t != a.physTextures.end()) {
                    m.texBase = (int32_t)t->second;  // (MuJoCo texcoords already address rows top-down)
                } else uv.clear();
            } else uv.clear();
        } else if (v.kind == 4) {  // ellipsoid: unit sphere stretched
            buildPrimitiveMesh(ShapeType::Sphere, glm::vec3(1.0f), p, n);
            for (size_t i = 0; i < p.size(); i += 3) {
                glm::vec3 nn = glm::normalize(glm::vec3(n[i], n[i + 1], n[i + 2]) / v.size);
                p[i] *= v.size.x, p[i + 1] *= v.size.y, p[i + 2] *= v.size.z;
                n[i] = nn.x, n[i + 1] = nn.y, n[i + 2] = nn.z;
            }
        } else {
            const ShapeType st[4] = {ShapeType::Box, ShapeType::Sphere, ShapeType::Capsule, ShapeType::Cylinder};
            glm::vec3 sz = v.kind == 0 ? v.size : v.kind == 1 ? glm::vec3(v.size.x) : glm::vec3(v.size.x, v.size.x, v.size.y);
            buildPrimitiveMesh(st[v.kind], sz, p, n);
        }
        uint32_t mid = kMeshBase + (a.physNextMesh++ & 0x00FFFFFFu);
        a.scene.submitMesh(mid, m, std::move(p), std::move(n), std::move(uv));
        a.physShapeMeshes.emplace(v.meshKey, mid);
    }
    for (auto it = a.physShapeMeshes.begin(); it != a.physShapeMeshes.end();) {
        if (!used.count(it->first)) {
            a.scene.removeMesh(it->second);
            it = a.physShapeMeshes.erase(it);
        } else {
            ++it;
        }
    }
    // The visual ground only stands in for a floor when the scene has nothing of its own.
    bool showGround = w.settings.ground && w.settings.showGround && a.scene.staticInstances().empty();
    if (showGround && !a.physGroundMesh) {
        std::vector<float> p, n, uv;
        buildPrimitiveMesh(ShapeType::Box, glm::vec3(60.0f, 60.0f, 0.05f), p, n);
        for (size_t i = 2; i < p.size(); i += 3) p[i] -= 0.05f;  // top face at z = 0
        for (size_t i = 0; i < p.size(); i += 3) uv.insert(uv.end(), {p[i], p[i + 1]});  // 1 texture tile per metre
        // grid texture (1 m tile): a line every metre, faint ones every 25 cm
        const uint64_t kGroundKey = 0x67726f756e64ull;
        if (!a.physTextures.count(kGroundKey)) {
            const int N = 512;
            std::vector<uint8_t> px((size_t)N * N * 4);
            auto srgb = [](float v) { return (uint8_t)std::clamp(std::pow(v, 1.0f / 2.2f) * 255.0f + 0.5f, 0.0f, 255.0f); };
            for (int y = 0; y < N; y++)
                for (int x = 0; x < N; x++) {
                    auto onLine = [&](int c, int period, int w) { int r = c % period; return r < w || r >= period - w; };
                    glm::vec3 c(0.42f, 0.43f, 0.45f);
                    if (onLine(x, N / 4, 1) || onLine(y, N / 4, 1)) c = glm::vec3(0.385f, 0.395f, 0.415f);
                    if (onLine(x, N, 2) || onLine(y, N, 2)) c = glm::vec3(0.31f, 0.32f, 0.34f);
                    uint8_t* q = &px[((size_t)y * N + x) * 4];
                    q[0] = srgb(c.r), q[1] = srgb(c.g), q[2] = srgb(c.b), q[3] = 255;
                }
            a.textures.upload(kGroundTexture, N, N, TEX_SRGB8, px.data(), a.frameCounter);
            a.physTextures[kGroundKey] = kGroundTexture;
        }
        Material m;
        m.baseColor = glm::vec4(1.0f);
        m.roughness = 0.85f;
        m.texBase = (int32_t)kGroundTexture;
        a.scene.submitMesh(kGroundMesh, m, std::move(p), std::move(n), std::move(uv));
        a.physGroundMesh = true;
    } else if (!showGround && a.physGroundMesh) {
        a.scene.removeMesh(kGroundMesh);
        a.physGroundMesh = false;
    }

    // ---- transforms
    std::vector<InstanceDesc> list;
    list.reserve(w.objects().size() + 1);
    for (size_t i = 0; i < w.objects().size(); i++) {
        const PhysicsObject& o = w.objects()[i];
        glm::vec3 p;
        glm::quat q;
        if (o.hidden || !w.pose(o.id, p, q)) continue;
        InstanceDesc d{kMeshBase + o.id, meshOf[i], glm::translate(glm::mat4(1.0f), p) * glm::mat4_cast(q)};
        d.hasMaterial = true;
        d.color = glm::vec4(o.color, 1.0f);
        d.roughness = o.roughness;
        d.metallic = o.metallic;
        list.push_back(d);
    }
    if (getenv("BRT_ROBOT_DEBUG")) {
        static uint64_t shown = ~0ull;
        if (shown != w.modelGeneration()) {
            shown = w.modelGeneration();
            for (const RobotVisual& v : w.robotVisuals()) {
                glm::mat4 m;
                w.geomPose(v.geom, m);
                fprintf(stderr, "robot %u geom %d kind %d size %.2f %.2f %.2f at %.2f %.2f %.2f mesh=%d rgba %.2f %.2f %.2f%c", v.robotId,
                        v.geom, v.kind, v.size.x, v.size.y, v.size.z, m[3].x, m[3].y, m[3].z, (int)a.physShapeMeshes.count(v.meshKey),
                        v.color.r, v.color.g, v.color.b, 10);
            }
        }
    }
    {
        uint32_t lastRobot = 0, local = 0;
        bool hiddenRobot = false;
        for (const RobotVisual& v : w.robotVisuals()) {
            auto mit = a.physShapeMeshes.find(v.meshKey);
            if (mit == a.physShapeMeshes.end()) continue;
            if (v.robotId != lastRobot) {
                lastRobot = v.robotId, local = 0;
                const RobotDesc* rd = w.findRobot(v.robotId);
                hiddenRobot = rd && rd->hidden;
            }
            if (hiddenRobot) continue;
            InstanceDesc d{0x7D000000u + (v.robotId << 12) + (local++ & 0xFFFu), mit->second, glm::mat4(1.0f)};
            if (!w.geomPose(v.geom, d.model)) continue;
            d.hasMaterial = true;
            d.color = v.color;
            d.roughness = v.roughness;
            d.metallic = v.metallic;
            list.push_back(d);
        }
    }
    if (showGround)
        list.push_back({kGroundMesh, kGroundMesh, glm::translate(glm::mat4(1.0f), glm::vec3(0, 0, w.settings.groundHeight))});
    // Things at rest still move by rounding noise every step (a robot holding its pose, a box on the floor). A move
    // smaller than 0.02 mm / 0.001 degrees keeps the last transform, so the renderer does not see a moving object and
    // keeps its cached shadows (re-rendering the static scene's shadows around a resting robot each frame halved
    // the frame rate in big scenes).
    if (list.size() == a.physLastInstances.size())
        for (size_t i = 0; i < list.size(); i++) {
            InstanceDesc& x = list[i];
            const InstanceDesc& y = a.physLastInstances[i];
            if (x.id != y.id) continue;
            float d = 0.0f;
            for (int c = 0; c < 4; c++)
                for (int r = 0; r < 3; r++) d = std::max(d, std::fabs(x.model[c][r] - y.model[c][r]));
            if (d < 2e-5f) x.model = y.model;
        }
    bool same = list.size() == a.physLastInstances.size();
    for (size_t i = 0; same && i < list.size(); i++) {
        const InstanceDesc &x = list[i], &y = a.physLastInstances[i];
        same = x.id == y.id && x.meshId == y.meshId && x.color == y.color && x.roughness == y.roughness &&
               x.metallic == y.metallic && memcmp(&x.model, &y.model, sizeof(glm::mat4)) == 0;
    }
    if (!same) {
        a.physLastInstances = list;
        a.scene.setDynamicInstances(std::move(list));
    }
}

// ------------------------------------------------------------------ input
bool handleKey(App& a, int key, int mods) {
    PhysicsWorld& w = a.physics;
    bool shift = (mods & GLFW_MOD_SHIFT) != 0, ctrl = (mods & GLFW_MOD_CONTROL) != 0;
    if (tgizmo::handleKey(a, key, ctrl)) return true;
    if (ctrl) {  // ---- editor shortcuts
        switch (key) {
            case GLFW_KEY_Z:
                if (shift) editor::redo(a);
                else editor::undo(a);
                return true;
            case GLFW_KEY_Y: editor::redo(a); return true;
            case GLFW_KEY_C: editor::copySelection(a); return true;
            case GLFW_KEY_N: a.fileRequest = 1; return true;
            case GLFW_KEY_O: a.fileRequest = 2; return true;
            case GLFW_KEY_S: a.fileRequest = shift ? 4 : 3; return true;
            case GLFW_KEY_G:
                if (shift) editor::moveToFolder(a, "");
                else if (editor::selectionCount(a)) a.toast("Grouped into " + editor::groupSelection(a));
                return true;
            case GLFW_KEY_V: editor::paste(a); return true;
            case GLFW_KEY_D: editor::duplicateSelection(a); return true;
            case GLFW_KEY_X:
                if (w.simulating()) return false;
                editor::copySelection(a);
                editor::deleteSelection(a);
                return true;
            case GLFW_KEY_A:
                if (w.simulating()) return false;
                editor::selectAll(a);
                return true;
            default: break;
        }
    }
    if (!w.simulating() && !ctrl) {
        bool alt = (mods & GLFW_MOD_ALT) != 0;
        if (key == GLFW_KEY_H) {  // H hides the selection, Alt+H shows everything again
            if (alt) {
                for (const PhysicsObject& o : w.objects())
                    if (PhysicsObject* p = w.find(o.id)) p->hidden = false;
                for (const RobotDesc& r : w.robots())
                    if (RobotDesc* p = w.findRobot(r.id)) p->hidden = false;
            } else if (editor::selectionCount(a)) {
                editor::setHidden(a, true);
                editor::clearSelection(a);
            } else return false;
            return true;
        }
        if (key == GLFW_KEY_F && editor::selectionCount(a)) {
            editor::focusSelection(a);
            return true;
        }
    }
    switch (key) {
        case GLFW_KEY_P:
            if (ctrl) return false;
            if (isPlaying(a)) pause(a);
            else play(a, shift && w.state() == SimState::Edit);  // (Shift+P: first person)
            return true;
        case GLFW_KEY_ESCAPE:
            if (!w.simulating()) {
                if (editor::selectionCount(a)) { editor::clearSelection(a); return true; }
                return false;
            }
            stop(a);
            return true;
        case GLFW_KEY_DELETE:
        case GLFW_KEY_X:
            if (key == GLFW_KEY_X && w.walkerActive()) return false;
            if (!editor::selectionCount(a)) return false;
            deleteSelected(a);
            return true;
        case GLFW_KEY_D:
            if (!shift || !editor::selectionCount(a)) return false;
            duplicateSelected(a);
            return true;
        default: return false;
    }
}

bool handleInput(App& a, float dt, float dx, float dy, float scroll) {
    PhysicsWorld& w = a.physics;
    GLFWwindow* win = a.window;
    // Keys only stay with the UI while a text field is being edited.
    bool uiMouse = gui::wantMouse(), uiKeys = gui::wantTextInput();
    bool lmb = glfwGetMouseButton(win, GLFW_MOUSE_BUTTON_LEFT) == GLFW_PRESS;
    bool rmb = glfwGetMouseButton(win, GLFW_MOUSE_BUTTON_RIGHT) == GLFW_PRESS;
    bool mmb = glfwGetMouseButton(win, GLFW_MOUSE_BUTTON_MIDDLE) == GLFW_PRESS;
    bool shift = keyDown(win, GLFW_KEY_LEFT_SHIFT) || keyDown(win, GLFW_KEY_RIGHT_SHIFT);
    bool ctrl = keyDown(win, GLFW_KEY_LEFT_CONTROL) || keyDown(win, GLFW_KEY_RIGHT_CONTROL);
    bool alt = keyDown(win, GLFW_KEY_LEFT_ALT) || keyDown(win, GLFW_KEY_RIGHT_ALT);
    bool pressed = lmb && !a.physLmbWasDown;
    a.physLmbWasDown = lmb;
    bool consumedScroll = false;

    // ---- policy-driven robot (selected, simulating): W/S forward / back, A/D turn, Q/E sideways, Shift faster.
    // The command eases toward the keys (training only saw smooth changes). The camera follows the robot.
    bool driving = false;
    if (w.simulating() && a.selectedRobot) {
        RobotDesc* r = w.findRobot(a.selectedRobot);
        std::shared_ptr<const policy::Policy> P = r ? w.robotPolicy(r->id) : nullptr;
        if (P && P->command == policy::Cmd::Target && a.policyDrive && a.hardware.pad.present && w.state() == SimState::Playing) {
            // a reach policy: the gamepad moves the target point (left stick forward / sideways, right stick up / down)
            const hw::Pad& pad = a.hardware.pad;
            glm::vec3 v(pad.ly(), -pad.lx(), pad.ry());
            r->command += v * 0.25f * dt;
            r->command = glm::clamp(r->command, glm::vec3(P->targetX[0], P->targetY[0], P->targetZ[0]),
                                    glm::vec3(P->targetX[1], P->targetY[1], P->targetZ[1]));
        }
        if (P && P->command != policy::Cmd::Velocity) P = nullptr;  // (the keys drive speeds; a target is set in the Robot tab)
        if (P && a.policyDrive) {
            driving = true;
            glm::vec3 want(0.0f);
            if (!uiKeys && !ctrl) {
                if (keyDown(win, GLFW_KEY_W)) want.x += P->velX[1] * (shift ? 1.0f : 0.5f);
                if (keyDown(win, GLFW_KEY_S)) want.x += P->velX[0] * (shift ? 1.0f : 0.7f);
                if (keyDown(win, GLFW_KEY_Q)) want.y += P->velY[1];
                if (keyDown(win, GLFW_KEY_E)) want.y += P->velY[0];
                if (keyDown(win, GLFW_KEY_A)) want.z += P->yawRate[1] * (shift ? 1.0f : 0.7f);
                if (keyDown(win, GLFW_KEY_D)) want.z += P->yawRate[0] * (shift ? 1.0f : 0.7f);
            }
            const hw::Pad& pad = a.hardware.pad;  // a gamepad: left stick forward / sideways, right stick turn
            if (pad.present) {
                auto span = [](const float* r, float v) { return v >= 0.0f ? v * r[1] : -v * r[0]; };
                want.x += span(P->velX, pad.ly());
                want.y += span(P->velY, -pad.lx());
                want.z += span(P->yawRate, -pad.rx());
            }
            if (w.state() == SimState::Playing) {
                glm::vec3 rate(1.5f, 1.5f, 3.0f);  // per second
                for (int i = 0; i < 3; i++)
                    r->command[i] += std::clamp(want[i] - r->command[i], -rate[i] * dt, rate[i] * dt);
            }
        }
        glm::vec3 p;
        glm::quat q;
        if (P && a.policyFollow && w.robotBase(r->id, p, q)) {
            if (a.followRobot == r->id) a.camera.pivot += glm::vec3(p.x - a.followLast.x, p.y - a.followLast.y, 0.0f);
            a.followRobot = r->id;
            a.followLast = p;
        } else a.followRobot = 0;
    } else a.followRobot = 0;

    // ---- walker: arrows / WASD walk, Shift runs, Space jumps, RMB or MMB drag looks around
    if (w.walkerActive() && !driving) {
        bool lookButton = rmb || mmb;
        if (lookButton && !a.physLooking && !uiMouse) a.physLooking = true;
        if (!lookButton) a.physLooking = false;
        OrbitCamera& c = a.camera;
        if (a.physLooking) {
            c.yaw -= dx * 0.0035f;
            c.pitch = std::clamp(c.pitch - dy * 0.0035f, -1.5f, 1.5f);
        }
        glm::vec2 move(0.0f);
        bool jump = false;
        if (!uiKeys) {
            if (keyDown(win, GLFW_KEY_UP) || keyDown(win, GLFW_KEY_W)) move.y += 1.0f;
            if (keyDown(win, GLFW_KEY_DOWN) || keyDown(win, GLFW_KEY_S)) move.y -= 1.0f;
            if (keyDown(win, GLFW_KEY_RIGHT) || keyDown(win, GLFW_KEY_D)) move.x += 1.0f;
            if (keyDown(win, GLFW_KEY_LEFT) || keyDown(win, GLFW_KEY_A)) move.x -= 1.0f;
            jump = keyDown(win, GLFW_KEY_SPACE) && !ctrl;
        }
        glm::vec2 fwd(std::cos(c.yaw), std::sin(c.yaw)), right(fwd.y, -fwd.x);
        if (a.opt.physScript.empty()) w.walkerInput(fwd * move.y + right * move.x, shift, jump);  // (tests drive it)
    } else if (!uiKeys && !gui::timelineHovered()) {  // (over the timeline the arrows step frames)
        // ---- editor camera: arrows fly (Shift faster), Page Up / Down rise and sink
        // Level with the ground (looking down does not dive into the floor), Page Up / Down rise and sink; the speed
        // follows the zoom (close up: slow) and builds up over a quarter of a second; Shift is 3x.
        glm::vec3 m(0.0f);
        if (keyDown(win, GLFW_KEY_UP)) m.y += 1;
        if (keyDown(win, GLFW_KEY_DOWN)) m.y -= 1;
        if (keyDown(win, GLFW_KEY_RIGHT)) m.x += 1;
        if (keyDown(win, GLFW_KEY_LEFT)) m.x -= 1;
        if (keyDown(win, GLFW_KEY_PAGE_UP)) m.z += 1;
        if (keyDown(win, GLFW_KEY_PAGE_DOWN)) m.z -= 1;
        if (m != glm::vec3(0.0f)) {
            a.followBlender = false;
            a.flyRamp = std::min(1.0f, a.flyRamp + dt / 0.25f);
            glm::vec2 f, r;
            flatAxes(a, f, r);
            glm::vec3 d = glm::vec3(f * m.y + r * m.x, m.z);
            float speed = std::clamp(a.camera.distance * 0.4f, 0.4f, 25.0f) * (shift ? 3.0f : 1.0f);
            float ramp = a.flyRamp * a.flyRamp * (3.0f - 2.0f * a.flyRamp);
            a.camera.pivot += glm::normalize(d) * speed * ramp * std::min(dt, 0.05f);
        } else {
            a.flyRamp = 0.0f;
        }
    }

    // ---- pick / grab with the left mouse button
    double mx, my;
    glfwGetCursorPos(win, &mx, &my);
    glm::vec3 ro, rd;
    bool haveRay = cameraRay(a, mx, my, ro, rd);
    PhysDrag& g = a.physDrag;
    // ---- right mouse (editor): a click opens the viewport menu; Shift+click places the 3D cursor
    if (!w.simulating() && haveRay) {
        bool rmbNow = rmb;
        if (rmbNow && !a.rmbWasDown) {
            a.rmbDownAt = glm::vec2((float)mx, (float)my);
            a.rmbValid = !uiMouse && a.xgizmo.active == tgizmo::kNone && !g.active && !a.boxSel.active;
        }
        if (!rmbNow && a.rmbWasDown && a.rmbValid && glm::length(glm::vec2((float)mx, (float)my) - a.rmbDownAt) < 5.0f) {
            RayHit h;
            glm::vec3 at;
            bool hit = w.raycast(ro, rd, 5000.0f, h);
            if (hit) at = h.point;
            else if (!rayPlane(ro, rd, glm::vec3(0, 0, groundZ(a)), glm::vec3(0, 0, 1), at)) at = a.camera.pivot;
            if (shift) {
                a.cursor3d = at;
            } else {
                // the menu acts on what was clicked: it joins the selection if it was not in it
                if (hit && h.objectId && !editor::isSelectedBody(a, h.objectId)) editor::select(a, h.objectId, 0);
                else if (hit && !h.objectId && h.robotId && !editor::isSelectedRobot(a, h.robotId)) editor::select(a, 0, h.robotId);
                a.contextPoint = at;
                a.contextMenu = true;
            }
        }
        a.rmbWasDown = rmbNow;
    }
    // ---- box selection: a left drag that started on empty space
    if (a.boxSel.active) {
        a.boxSel.b = glm::vec2((float)mx, (float)my);
        if (!lmb) {
            a.boxSel.active = false;
            glm::vec2 lo = glm::min(a.boxSel.a, a.boxSel.b), hi = glm::max(a.boxSel.a, a.boxSel.b);
            if (glm::length(hi - lo) < 4.0f) {  // (a plain click on nothing)
                if (a.boxSel.mode == 0) editor::clearSelection(a);
            } else {
                if (a.boxSel.mode == 0) editor::clearSelection(a);
                auto inside = [&](const glm::vec3& p) {
                    glm::vec2 s;
                    return project(a, p, s) && s.x >= lo.x && s.x <= hi.x && s.y >= lo.y && s.y <= hi.y;
                };
                for (const PhysicsObject& o : w.objects()) {
                    glm::vec3 p;
                    glm::quat q;
                    if (o.hidden || !w.pose(o.id, p, q) || !inside(p)) continue;
                    if (a.boxSel.mode == 2) {
                        if (editor::isSelectedBody(a, o.id)) editor::select(a, o.id, 0, editor::Pick::Toggle);
                    } else editor::select(a, o.id, 0, editor::Pick::Add);
                }
                for (const RobotDesc& r : w.robots()) {
                    if (r.transient || r.hidden || !inside(r.position)) continue;
                    if (a.boxSel.mode == 2) {
                        if (editor::isSelectedRobot(a, r.id)) editor::select(a, 0, r.id, editor::Pick::Toggle);
                    } else editor::select(a, 0, r.id, editor::Pick::Add);
                }
            }
        }
        return consumedScroll;
    }
    // The move / rotate gizmo gets the click first (editor only); a drag keeps going over the UI panels.
    if (!w.simulating() && haveRay && a.showUi && !g.active &&
        tgizmo::input(a, mx, my, ro, rd, pressed, lmb, rmb, ctrl, uiMouse))
        return consumedScroll;
    if (pressed && haveRay && !uiMouse && a.profilePick.active && !w.simulating() && !(a.emulate3Button && alt)) {
        int geom = w.pickShape(ro, rd, a.profilePick.robot);  // (training profile: a click picks a shape)
        if (geom >= 0) {
            a.profilePick.geom = geom;
            a.profilePick.wholeBody = shift;
            return consumedScroll;
        }
    }
    if (pressed && haveRay && !uiMouse && !(a.emulate3Button && alt)) {
        RayHit h;
        bool hit = w.raycast(ro, rd, 5000.0f, h);
        if (hit && h.objectId)  // (hidden items cannot be picked)
            if (const PhysicsObject* o = w.find(h.objectId); o && o->hidden) hit = false;
        if (hit && !h.objectId && h.robotId)
            if (const RobotDesc* r = w.findRobot(h.robotId); r && r->hidden) hit = false;
        // Shift+click adds to / removes from the selection; a plain click on a selected item keeps the group (to drag it).
        editor::Pick pick = w.simulating() ? editor::Pick::Replace : shift ? editor::Pick::Toggle : editor::Pick::KeepGroup;
        bool toggle = pick == editor::Pick::Toggle;  // (Shift+click only changes the selection: no drag)
        if (hit && !h.objectId && h.robotId) {
            editor::select(a, 0, h.robotId, pick);
            g = {};
            g.robot = h.robotId;
            g.planePoint = h.point;
            if (w.simulating()) {
                w.beginGrabBody(h.body, h.point);
                g.active = w.grabbing();
                g.sim = true;
            } else if (RobotDesc* r = w.findRobot(h.robotId); r && !toggle) {
                g.active = true;
                g.offset = r->position - h.point;
                g.startPos = r->position;
                g.vertical = ctrl;
                editor::beginGroup(a);
            }
        } else if (hit && h.objectId) {
            editor::select(a, h.objectId, 0, pick);
            const PhysicsObject* o = w.find(h.objectId);
            g = {};
            g.id = h.objectId;
            g.planePoint = h.point;
            if (w.simulating()) {
                if (o && o->type != BodyType::Static) {
                    w.beginGrab(h.objectId, h.point);
                    g.active = w.grabbing();
                    g.sim = true;
                }
            } else if (o && !toggle) {
                g.active = true;
                g.offset = o->position - h.point;
                g.startPos = o->position;
                g.vertical = ctrl;
                editor::beginGroup(a);
            }
        } else if (!w.simulating()) {  // nothing there: a box selection starts (a plain click clears on release)
            a.boxSel.active = true;
            a.boxSel.a = a.boxSel.b = glm::vec2((float)mx, (float)my);
            a.boxSel.mode = shift ? 1 : ctrl ? 2 : 0;
        } else if (!shift) {
            editor::clearSelection(a);
        }
    }
    if (g.active) {
        // What is being moved in the editor: an object's or a robot's placement.
        PhysicsObject* obj = g.robot ? nullptr : w.find(g.id);
        RobotDesc* rob = g.robot ? w.findRobot(g.robot) : nullptr;
        glm::vec3* target = obj ? &obj->position : rob ? &rob->position : nullptr;
        if (!lmb || !target) {
            if (g.sim) w.endGrab();
            g.active = false;
        } else if (haveRay) {
            glm::vec3 fwd = viewForward(a);
            if (scroll != 0.0f && !uiMouse) {  // wheel pushes the grabbed object away / pulls it closer
                float d = glm::length(g.planePoint - ro);
                g.planePoint += fwd * scroll * std::max(0.25f, d * 0.1f);
                consumedScroll = true;
            }
            glm::vec3 normal;
            if (g.sim) {
                normal = -fwd;  // lift and throw in the view plane
            } else {
                if (ctrl != g.vertical) {  // Ctrl switches between sliding on the floor and moving up / down
                    g.vertical = ctrl;
                    g.planePoint = *target - g.offset;
                }
                glm::vec3 hf(fwd.x, fwd.y, 0.0f);
                normal = g.vertical ? (glm::length(hf) > 1e-3f ? -glm::normalize(hf) : glm::vec3(1, 0, 0)) : glm::vec3(0, 0, 1);
            }
            glm::vec3 p;
            if (rayPlane(ro, rd, g.planePoint, normal, p)) {
                if (g.sim) {
                    w.grabTarget(p);
                } else {
                    glm::vec3 np = p + g.offset;
                    if (editor::snapping(a, false)) {  // onto the grid (height only when moving up / down)
                        float s = a.editor.snapMove;
                        if (g.vertical) np.z = editor::snapTo(np.z, s);
                        else np.x = editor::snapTo(np.x, s), np.y = editor::snapTo(np.y, s);
                    }
                    if (np != *target) {
                        *target = np;
                        w.changed();
                        editor::moveGroup(a, g.startPos, np - g.startPos, glm::quat(1, 0, 0, 0));
                    }
                }
            }
        }
    }
    return consumedScroll;
}

}  // namespace physapp
