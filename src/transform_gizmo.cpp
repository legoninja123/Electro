// Move / rotate gizmo for the selected physics object or robot.
//
// Works on the editor poses (PhysicsObject::position / rotation, RobotDesc::position / yaw), so it is only shown
// while the simulation is stopped. Everything is hit-tested in screen space; drags are solved in 3D against the
// mouse ray (closest point on the axis line, ray-plane for planes and rings).
#include "transform_gizmo.h"

#include "app.h"
#include "physics_app.h"

#include <vector>

#include <GLFW/glfw3.h>
#include <imgui.h>

#include <algorithm>
#include <cmath>
#include <cstdio>

namespace tgizmo {
namespace {

constexpr float kPi = 3.14159265358979f;

struct Target {
    PhysicsObject* obj = nullptr;
    RobotDesc* rob = nullptr;
    glm::vec3 pos{0.0f};
    glm::quat rot{1, 0, 0, 0};
};

bool getTarget(App& a, Target& t) {
    PhysicsWorld& w = a.physics;
    if (w.simulating() || a.camera.walking()) return false;
    if (a.xgizmo.mode == Mode::Scale && !a.selectedBody) return false;  // (robots cannot be scaled)
    if (a.selectedBody) {
        if (PhysicsObject* o = w.find(a.selectedBody)) {
            t.obj = o;
            t.pos = o->position;
            t.rot = o->rotation;
            return true;
        }
    }
    if (a.selectedRobot) {
        if (RobotDesc* r = w.findRobot(a.selectedRobot)) {
            t.rob = r;
            t.pos = r->position;
            t.rot = glm::angleAxis(r->yaw, glm::vec3(0, 0, 1));
            return true;
        }
    }
    return false;
}

// Screen-space layout of the gizmo for this frame.
struct Geo {
    glm::vec3 c{0.0f}, eye{0.0f}, toCam{0.0f}, viewFwd{0.0f};
    glm::vec2 pc{0.0f};
    float L = 1.0f;  // world length of an axis arrow
    glm::vec3 axes[3];
    bool showAxis[3] = {}, showPlane[3] = {}, showRing[3] = {};
    bool yawOnly = false;
};

bool proj(const App& a, const glm::vec3& p, glm::vec2& s) { return physapp::project(a, p, s); }

void ringBasis(const glm::vec3& n, glm::vec3& u, glm::vec3& v) {
    u = std::fabs(n.z) < 0.9f ? glm::normalize(glm::cross(n, glm::vec3(0, 0, 1))) : glm::normalize(glm::cross(n, glm::vec3(1, 0, 0)));
    v = glm::cross(n, u);
}

bool buildGeo(App& a, const Target& t, const State& st, Geo& g) {
    g.c = t.pos;
    CameraInput cam = a.currentCamera();
    glm::mat4 inv = glm::inverse(cam.view);
    g.eye = glm::vec3(inv[3]);
    g.viewFwd = -glm::normalize(glm::vec3(inv[2]));
    g.toCam = cam.ortho ? -g.viewFwd : glm::normalize(g.eye - g.c);
    if (!proj(a, g.c, g.pc)) return false;
    glm::vec2 p1;
    if (!proj(a, g.c + glm::vec3(inv[0]), p1)) return false;
    float ppm = glm::length(p1 - g.pc);  // pixels per metre at the centre
    if (ppm < 1e-4f) return false;
    float px = 92.0f * ImGui::GetStyle().FontScaleDpi;
    g.L = px / ppm;
    g.yawOnly = t.rob != nullptr;
    glm::quat q = st.local || st.mode == Mode::Scale ? t.rot : glm::quat(1, 0, 0, 0);
    if (st.active >= kRing && st.local && t.obj) q = st.startRot;  // keep the rings still while rotating
    for (int i = 0; i < 3; i++) {
        glm::vec3 e(0.0f);
        e[i] = 1.0f;
        g.axes[i] = glm::normalize(q * e);
    }
    for (int i = 0; i < 3; i++) {
        glm::vec2 s;
        g.showAxis[i] = proj(a, g.c + g.axes[i] * g.L, s) && glm::length(s - g.pc) > px * 0.22f;
        g.showPlane[i] = std::fabs(glm::dot(g.axes[i], g.toCam)) > 0.2f;
        g.showRing[i] = !g.yawOnly || i == 2;
    }
    return true;
}

float distSeg(glm::vec2 p, glm::vec2 a, glm::vec2 b) {
    glm::vec2 ab = b - a;
    float t = glm::clamp(glm::dot(p - a, ab) / std::max(1e-6f, glm::dot(ab, ab)), 0.0f, 1.0f);
    return glm::length(p - (a + ab * t));
}

float cross2(glm::vec2 a, glm::vec2 b) { return a.x * b.y - a.y * b.x; }

bool inQuad(glm::vec2 p, const glm::vec2 q[4]) {
    float s0 = 0.0f;
    for (int i = 0; i < 4; i++) {
        float s = cross2(q[(i + 1) % 4] - q[i], p - q[i]);
        if (i == 0) s0 = s;
        else if ((s > 0) != (s0 > 0)) return false;
    }
    return true;
}

// The two in-plane axes of the plane handle facing axis i.
void planeAxes(const Geo& g, int i, glm::vec3& u, glm::vec3& v) {
    u = g.axes[(i + 1) % 3];
    v = g.axes[(i + 2) % 3];
}

bool planeQuad(const App& a, const Geo& g, int i, glm::vec2 out[4]) {
    glm::vec3 u, v;
    planeAxes(g, i, u, v);
    const float lo = 0.22f, hi = 0.42f;
    glm::vec3 c[4] = {g.c + (u * lo + v * lo) * g.L, g.c + (u * hi + v * lo) * g.L, g.c + (u * hi + v * hi) * g.L, g.c + (u * lo + v * hi) * g.L};
    for (int k = 0; k < 4; k++)
        if (!proj(a, c[k], out[k])) return false;
    return true;
}

// Ring around axis i as screen points, with front / back flags.
constexpr int kRingSeg = 72;
bool ringPoints(const App& a, const Geo& g, const glm::vec3& n, glm::vec2* pts, bool* front) {
    glm::vec3 u, v;
    ringBasis(n, u, v);
    for (int k = 0; k <= kRingSeg; k++) {
        float th = 2.0f * kPi * k / kRingSeg;
        glm::vec3 d = u * std::cos(th) + v * std::sin(th);
        if (!proj(a, g.c + d * g.L, pts[k])) return false;
        front[k] = glm::dot(d, g.toCam) >= -0.05f;
    }
    return true;
}

int pick(App& a, const Geo& g, const State& st, glm::vec2 m) {
    const float tol = 8.0f * ImGui::GetStyle().FontScaleDpi;
    if (st.mode == Mode::Move) {
        if (glm::length(m - g.pc) < tol * 1.2f) return kCenter;
        int best = kNone;
        float bd = tol;
        for (int i = 0; i < 3; i++) {
            if (!g.showAxis[i]) continue;
            glm::vec2 s0, s1;
            if (!proj(a, g.c + g.axes[i] * g.L * 0.2f, s0) || !proj(a, g.c + g.axes[i] * g.L * 1.08f, s1)) continue;
            float d = distSeg(m, s0, s1);
            if (d < bd) { bd = d; best = kAxis + i; }
        }
        if (best != kNone) return best;
        for (int i = 0; i < 3; i++) {
            glm::vec2 q[4];
            if (g.showPlane[i] && planeQuad(a, g, i, q) && inQuad(m, q)) return kPlane + i;
        }
        return kNone;
    }
    if (st.mode == Mode::Scale) {
        if (glm::length(m - g.pc) < tol * 1.6f) return kScaleAll;
        int best = kNone;
        float bd = tol;
        for (int i = 0; i < 3; i++) {
            if (!g.showAxis[i]) continue;
            glm::vec2 s0, s1;
            if (!proj(a, g.c + g.axes[i] * g.L * 0.2f, s0) || !proj(a, g.c + g.axes[i] * g.L * 1.08f, s1)) continue;
            float d = distSeg(m, s0, s1);
            if (d < bd) { bd = d; best = kScale + i; }
        }
        return best;
    }
    if (st.mode == Mode::Rotate) {
        int best = kNone;
        float bd = tol;
        glm::vec2 pts[kRingSeg + 1];
        bool front[kRingSeg + 1];
        for (int i = 0; i < 3; i++) {
            if (!g.showRing[i] || !ringPoints(a, g, g.axes[i], pts, front)) continue;
            for (int k = 0; k < kRingSeg; k++) {
                if (!front[k] && !front[k + 1]) continue;
                float d = distSeg(m, pts[k], pts[k + 1]);
                if (d < bd) { bd = d; best = kRing + i; }
            }
        }
        return best;
    }
    return kNone;
}

// Parameter along the line p + s*axis closest to the mouse ray.
bool closestParam(const glm::vec3& ro, const glm::vec3& rd, const glm::vec3& p, const glm::vec3& axis, float& s) {
    glm::vec3 w0 = p - ro;
    float b = glm::dot(axis, rd);
    float den = 1.0f - b * b;
    if (den < 1e-5f) return false;
    s = (b * glm::dot(rd, w0) - glm::dot(axis, w0)) / den;
    return true;
}

bool rayPlane(const glm::vec3& o, const glm::vec3& d, const glm::vec3& pp, const glm::vec3& pn, glm::vec3& out) {
    float den = glm::dot(d, pn);
    if (std::fabs(den) < 1e-5f) return false;
    float t = glm::dot(pp - o, pn) / den;
    if (t < 0.0f || t > 1e5f) return false;
    out = o + d * t;
    return true;
}

float ringAngle(App& a, State& st, double mx, double my, const glm::vec3& ro, const glm::vec3& rd) {
    if (st.screenAngle) {
        glm::vec2 pc;
        if (!proj(a, st.center, pc)) return st.prevAngle;
        CameraInput cam = a.currentCamera();
        glm::mat4 inv = glm::inverse(cam.view);
        glm::vec3 toCam = cam.ortho ? glm::normalize(glm::vec3(inv[2])) : glm::normalize(glm::vec3(inv[3]) - st.center);
        float sgn = glm::dot(st.axis, toCam) >= 0.0f ? 1.0f : -1.0f;
        return sgn * std::atan2(-(float)(my - pc.y), (float)(mx - pc.x));
    }
    glm::vec3 hit;
    if (!rayPlane(ro, rd, st.center, st.axis, hit)) return st.prevAngle;
    glm::vec3 u, v, d = hit - st.center;
    ringBasis(st.axis, u, v);
    return std::atan2(glm::dot(d, v), glm::dot(d, u));
}

float snap(float x, float step) { return std::round(x / step) * step; }

void apply(App& a, const Target& t, const State& st, const glm::vec3& pos, const glm::quat& rot, float yaw) {
    bool changed = false;
    if (t.obj) {
        if (t.obj->position != pos) { t.obj->position = pos; changed = true; }
        glm::quat r = glm::normalize(rot);
        if (t.obj->rotation != r) { t.obj->rotation = r; changed = true; }
    } else if (t.rob) {
        if (t.rob->position != pos) { t.rob->position = pos; changed = true; }
        if (t.rob->yaw != yaw) { t.rob->yaw = yaw; changed = true; }
    }
    if (changed) a.physics.changed();
    // The rest of the selection follows (moved by the same amount, rotated around this item).
    glm::quat dq = t.obj ? glm::normalize(glm::normalize(rot) * glm::inverse(st.startRot))
                         : glm::angleAxis(yaw - st.startYaw, glm::vec3(0, 0, 1));
    editor::moveGroup(a, st.startPos, pos - st.startPos, dq);
}

void scaleApply(App& a, int axis, float f);

void cancel(App& a, State& st) {
    if (st.active >= kScale) {
        scaleApply(a, -1, 1.0f);  // (everything back as it started)
        st.active = kNone;
        st.factor = 1.0f;
        return;
    }
    Target t;
    if (st.active != kNone && getTarget(a, t)) apply(a, t, st, st.startPos, st.startRot, st.startYaw);
    st.active = kNone;
    st.angle = 0.0f;
    st.delta = glm::vec3(0.0f);
}

// ---- scale: every selected object's size (and its place around the active one) from where the drag started
std::vector<PhysicsObject> g_scaleStart;  // the selected objects as they were (active first)

void scaleBegin(App& a) {
    g_scaleStart.clear();
    if (const PhysicsObject* o = a.physics.find(a.selectedBody)) g_scaleStart.push_back(*o);
    for (uint32_t id : a.editor.bodies)
        if (id != a.selectedBody)
            if (const PhysicsObject* o = a.physics.find(id)) g_scaleStart.push_back(*o);
}

// axis: 0..2 (the active object's X / Y / Z) or -1 (uniform)
void scaleApply(App& a, int axis, float f) {
    if (g_scaleStart.empty()) return;
    const PhysicsObject& act = g_scaleStart[0];
    glm::quat ar = glm::normalize(act.rotation);
    for (const PhysicsObject& s0 : g_scaleStart) {
        PhysicsObject* o = a.physics.find(s0.id);
        if (!o) continue;
        // its own size: along its own axis matching the active object's (uniform: all)
        int ax = axis;
        if (axis >= 0 && s0.id != act.id) {  // (the axis of this object closest to the active one's)
            glm::vec3 wa = ar * glm::vec3(axis == 0, axis == 1, axis == 2);
            glm::quat r = glm::normalize(s0.rotation);
            float bd = -1.0f;
            for (int k = 0; k < 3; k++) {
                float d = std::fabs(glm::dot(wa, r * glm::vec3(k == 0, k == 1, k == 2)));
                if (d > bd) bd = d, ax = k;
            }
        }
        glm::vec3 sz = s0.size;
        GearParams gear = s0.gear;
        switch (s0.shape) {
            case ShapeType::Box:
                if (ax < 0) sz = s0.size * f;
                else sz[ax] = s0.size[ax] * f;
                break;
            case ShapeType::Sphere: sz = s0.size * f; break;
            case ShapeType::Capsule:
            case ShapeType::Cylinder:
                if (ax < 0 || ax == 2) sz.z = s0.size.z * f;
                if (ax < 0 || ax < 2) sz.x = sz.y = s0.size.x * f;
                break;
            case ShapeType::Gear:
                if (ax < 0 || ax < 2) gear.module = s0.gear.module * f, gear.bore = s0.gear.bore * f;
                if (ax < 0 || ax == 2) gear.thickness = s0.gear.thickness * f;
                break;
        }
        o->size = glm::max(sz, glm::vec3(0.002f));
        o->gear = gear;
        // its place: scaled around the active object along the same axis
        if (s0.id != act.id) {
            glm::vec3 rel = glm::inverse(ar) * (s0.position - act.position);
            if (axis < 0) rel *= f;
            else rel[axis] *= f;
            o->position = act.position + ar * rel;
        }
    }
    a.physics.changed();
}

bool beginDrag(App& a, State& st, const Target& t, const Geo& g, int h, double mx, double my, const glm::vec3& ro, const glm::vec3& rd) {
    if (h >= kScale) {  // scale: the drag's start distance is "1x"
        st.startPos = t.pos;
        st.factor = 1.0f;
        st.center = g.c;
        if (h == kScaleAll) {
            st.startParam = std::max(glm::length(glm::vec2((float)mx, (float)my) - g.pc), 4.0f);
        } else {
            st.axis = g.axes[h - kScale];
            if (!closestParam(ro, rd, g.c, st.axis, st.startParam) || std::fabs(st.startParam) < 1e-5f) return false;
        }
        scaleBegin(a);
        st.active = h;
        return true;
    }
    st.startPos = t.pos;
    st.startRot = t.rot;
    st.startYaw = t.rob ? t.rob->yaw : 0.0f;
    editor::beginGroup(a);
    st.center = g.c;
    st.delta = glm::vec3(0.0f);
    st.angle = 0.0f;
    if (h >= kAxis && h < kPlane) {
        st.axis = g.axes[h - kAxis];
        if (!closestParam(ro, rd, g.c, st.axis, st.startParam)) return false;
    } else if (h >= kPlane && h < kCenter) {
        st.axis = g.axes[h - kPlane];
        if (!rayPlane(ro, rd, g.c, st.axis, st.startHit)) return false;
    } else if (h == kCenter) {
        st.axis = -g.viewFwd;
        if (!rayPlane(ro, rd, g.c, st.axis, st.startHit)) return false;
    } else if (h >= kRing) {
        st.axis = g.axes[h - kRing];
        st.screenAngle = std::fabs(glm::dot(st.axis, g.toCam)) < 0.2f;
        st.prevAngle = st.startAngle = ringAngle(a, st, mx, my, ro, rd);
    } else {
        return false;
    }
    st.active = h;
    return true;
}

void updateDrag(App& a, State& st, const Target& t, double mx, double my, const glm::vec3& ro, const glm::vec3& rd, bool ctrl) {
    int h = st.active;
    if (h >= kScale) {
        float f;
        if (h == kScaleAll) {
            glm::vec2 pc;
            if (!proj(a, st.center, pc)) return;
            f = glm::length(glm::vec2((float)mx, (float)my) - pc) / st.startParam;
        } else {
            float s;
            if (!closestParam(ro, rd, st.center, st.axis, s)) return;
            f = s / st.startParam;
        }
        f = std::max(f, 0.02f);
        if (editor::snapping(a, ctrl)) f = std::max(0.1f, std::round(f * 10.0f) / 10.0f);  // (snaps to 0.1x)
        st.factor = f;
        scaleApply(a, h == kScaleAll ? -1 : h - kScale, f);
        (void)t;
        return;
    }
    // Snapping: the toolbar's magnet (Ctrl inverts it). World axes snap the position onto the grid; local axes
    // snap the distance moved.
    bool sn = editor::snapping(a, ctrl);
    const float kMoveSnap = a.editor.snapMove, kRotSnap = a.editor.snapRotDeg * kPi / 180.0f;
    if (h < kRing) {
        glm::vec3 d(0.0f);
        if (h < kPlane) {
            float s;
            if (!closestParam(ro, rd, st.center, st.axis, s)) return;
            float amount = s - st.startParam;
            if (sn && st.local) amount = snap(amount, kMoveSnap);
            d = st.axis * amount;
            if (sn && !st.local) {
                glm::vec3 p = st.startPos + d;
                p[h - kAxis] = snap(p[h - kAxis], kMoveSnap);
                d = p - st.startPos;
            }
        } else {
            glm::vec3 hit;
            if (!rayPlane(ro, rd, st.center, st.axis, hit)) return;
            d = hit - st.startHit;
            if (sn && !st.local) {
                glm::vec3 p = st.startPos + d;
                for (int k = 0; k < 3; k++)
                    if (h == kCenter || k != h - kPlane) p[k] = snap(p[k], kMoveSnap);
                d = p - st.startPos;
            } else if (sn) {
                if (h == kCenter) {
                    d = glm::vec3(snap(d.x, kMoveSnap), snap(d.y, kMoveSnap), snap(d.z, kMoveSnap));
                } else {  // snap in the plane's own axes
                    glm::quat q = st.local ? st.startRot : glm::quat(1, 0, 0, 0);
                    glm::vec3 l = glm::inverse(q) * d;
                    l = glm::vec3(snap(l.x, kMoveSnap), snap(l.y, kMoveSnap), snap(l.z, kMoveSnap));
                    l[h - kPlane] = 0.0f;
                    d = q * l;
                }
            }
        }
        // Keep placements finite if the ray grazes the plane.
        if (glm::length(d) > 1e4f) return;
        st.delta = d;
        apply(a, t, st, st.startPos + d, st.startRot, st.startYaw);
    } else {
        float cur = ringAngle(a, st, mx, my, ro, rd);
        float step = cur - st.prevAngle;
        while (step > kPi) step -= 2 * kPi;
        while (step < -kPi) step += 2 * kPi;
        st.angle += step;
        st.prevAngle = cur;
        float ang = sn ? snap(st.angle, kRotSnap) : st.angle;
        glm::quat r = glm::angleAxis(ang, st.axis) * st.startRot;
        float yaw = st.startYaw + ang * (st.axis.z >= 0.0f ? 1.0f : -1.0f);
        apply(a, t, st, st.startPos, r, yaw);
    }
}

ImU32 axisColor(int i, float alpha) {
    const ImVec4 c[3] = {ImVec4(0.93f, 0.28f, 0.33f, 1), ImVec4(0.50f, 0.80f, 0.22f, 1), ImVec4(0.27f, 0.52f, 0.96f, 1)};
    return ImGui::GetColorU32(ImVec4(c[i].x, c[i].y, c[i].z, alpha));
}
const ImU32 kHot = IM_COL32(255, 214, 70, 255);

ImVec2 iv(glm::vec2 p) { return ImVec2(p.x, p.y); }

void label(ImDrawList* dl, glm::vec2 at, const char* text) {
    ImVec2 ts = ImGui::CalcTextSize(text);
    ImVec2 p(at.x + 18, at.y + 14);
    dl->AddRectFilled(ImVec2(p.x - 6, p.y - 3), ImVec2(p.x + ts.x + 6, p.y + ts.y + 3), IM_COL32(16, 18, 24, 215), 5.0f);
    dl->AddText(p, IM_COL32(235, 238, 245, 255), text);
}

}  // namespace

bool visible(const App& a) {
    Target t;
    return a.xgizmo.mode != Mode::Select && getTarget(const_cast<App&>(a), t);
}

bool input(App& a, double mx, double my, const glm::vec3& ro, const glm::vec3& rd, bool pressed, bool lmb, bool rmb, bool ctrl,
           bool uiMouse) {
    State& st = a.xgizmo;
    Target t;
    Geo g;
    if (st.mode == Mode::Select || !getTarget(a, t) || !buildGeo(a, t, st, g)) {
        st.hot = kNone;
        st.active = kNone;
        return false;
    }
    if (st.active != kNone) {
        if (rmb) {  // right mouse cancels, like Blender
            cancel(a, st);
            return true;
        }
        if (!lmb) {
            st.active = kNone;
            return true;
        }
        updateDrag(a, st, t, mx, my, ro, rd, ctrl);
        return true;
    }
    st.hot = uiMouse ? kNone : pick(a, g, st, glm::vec2((float)mx, (float)my));
    if (pressed && st.hot != kNone) return beginDrag(a, st, t, g, st.hot, mx, my, ro, rd);
    return false;
}

bool handleKey(App& a, int key, bool ctrl) {
    State& st = a.xgizmo;
    if (key == GLFW_KEY_ESCAPE && st.active != kNone) {
        cancel(a, st);
        return true;
    }
    if (ctrl || a.physics.simulating()) return false;
    switch (key) {
        case GLFW_KEY_Q: st.mode = Mode::Select; return true;
        case GLFW_KEY_W: st.mode = Mode::Move; return true;
        case GLFW_KEY_E: st.mode = Mode::Rotate; return true;
        case GLFW_KEY_R: st.mode = Mode::Scale; return true;
        default: return false;
    }
}

void draw(App& a) {
    State& st = a.xgizmo;
    Target t;
    Geo g;
    if (st.mode == Mode::Select || !getTarget(a, t) || !buildGeo(a, t, st, g)) return;
    ImDrawList* dl = ImGui::GetBackgroundDrawList();
    float dpi = ImGui::GetStyle().FontScaleDpi;
    double mx, my;
    glfwGetCursorPos(a.window, &mx, &my);
    glm::vec2 mouse((float)mx, (float)my);
    auto handleCol = [&](int h, int i, float alpha) { return (st.active == h || (st.active == kNone && st.hot == h)) ? kHot : axisColor(i, alpha); };
    char buf[96];

    if (st.mode == Mode::Move) {
        if (st.active != kNone) {  // ghost of the start position
            glm::vec2 s0;
            if (proj(a, st.startPos, s0)) {
                dl->AddLine(iv(s0), iv(g.pc), IM_COL32(255, 255, 255, 90), 1.5f);
                dl->AddCircle(iv(s0), 4.0f * dpi, IM_COL32(255, 255, 255, 120), 0, 1.5f);
            }
        }
        for (int i = 0; i < 3; i++) {  // plane handles
            int h = kPlane + i;
            if (!g.showPlane[i] || (st.active != kNone && st.active != h)) continue;
            glm::vec2 q[4];
            if (!planeQuad(a, g, i, q)) continue;
            bool hot = st.active == h || (st.active == kNone && st.hot == h);
            dl->AddQuadFilled(iv(q[0]), iv(q[1]), iv(q[2]), iv(q[3]), hot ? IM_COL32(255, 214, 70, 150) : axisColor(i, 0.38f));
            dl->AddQuad(iv(q[0]), iv(q[1]), iv(q[2]), iv(q[3]), hot ? kHot : axisColor(i, 0.9f), 1.2f);
        }
        for (int i = 0; i < 3; i++) {  // axis arrows
            int h = kAxis + i;
            if (!g.showAxis[i] || (st.active != kNone && st.active != h)) continue;
            glm::vec2 tip;
            if (!proj(a, g.c + g.axes[i] * g.L, tip)) continue;
            glm::vec2 dir = tip - g.pc;
            float len = glm::length(dir);
            if (len < 1.0f) continue;
            dir /= len;
            glm::vec2 perp(-dir.y, dir.x);
            float head = 15.0f * dpi, hw = 5.5f * dpi;
            ImU32 col = handleCol(h, i, 1.0f);
            if (st.active == h) {  // the axis line through the whole view while dragging
                glm::vec2 f0, f1;
                if (proj(a, st.startPos - st.axis * g.L * 40.0f, f0) && proj(a, st.startPos + st.axis * g.L * 40.0f, f1))
                    dl->AddLine(iv(f0), iv(f1), axisColor(i, 0.45f), 1.0f);
            }
            dl->AddLine(iv(g.pc + dir * 10.0f * dpi), iv(tip - dir * head * 0.8f), col, 3.0f * dpi);
            dl->AddTriangleFilled(iv(tip), iv(tip - dir * head + perp * hw), iv(tip - dir * head - perp * hw), col);
        }
        if (st.active == kNone || st.active == kCenter) {  // centre: free move in the view plane
            bool hot = st.active == kCenter || st.hot == kCenter;
            if (hot) dl->AddCircleFilled(iv(g.pc), 7.0f * dpi, IM_COL32(255, 214, 70, 110));
            dl->AddCircle(iv(g.pc), 7.0f * dpi, hot ? kHot : IM_COL32(240, 240, 245, 230), 0, 2.0f * dpi);
        }
        if (st.active != kNone) {
            if (st.active < kPlane) {
                snprintf(buf, sizeof(buf), "%c  %+.3f m", "XYZ"[st.active - kAxis], glm::dot(st.delta, st.axis));
            } else {
                snprintf(buf, sizeof(buf), "D  %+.3f  %+.3f  %+.3f m", st.delta.x, st.delta.y, st.delta.z);
            }
            label(dl, mouse, buf);
        }
        return;
    }

    if (st.mode == Mode::Scale) {
        for (int i = 0; i < 3; i++) {  // axis lines ending in squares
            int h = kScale + i;
            if (!g.showAxis[i] || (st.active != kNone && st.active != h)) continue;
            float k = st.active == h ? std::clamp(st.factor, 0.2f, 3.0f) : 1.0f;
            glm::vec2 tip;
            if (!proj(a, g.c + g.axes[i] * g.L * k, tip)) continue;
            glm::vec2 dir = tip - g.pc;
            float len = glm::length(dir);
            if (len < 1.0f) continue;
            dir /= len;
            ImU32 col = handleCol(h, i, 1.0f);
            float hs = 5.5f * dpi;
            dl->AddLine(iv(g.pc + dir * 10.0f * dpi), iv(tip - dir * hs), col, 3.0f * dpi);
            dl->AddRectFilled(ImVec2(tip.x - hs, tip.y - hs), ImVec2(tip.x + hs, tip.y + hs), col);
        }
        if (st.active == kNone || st.active == kScaleAll) {  // centre ring: uniform
            bool hot = st.active == kScaleAll || st.hot == kScaleAll;
            float r = 11.0f * dpi * (st.active == kScaleAll ? std::clamp(st.factor, 0.3f, 3.0f) : 1.0f);
            dl->AddCircle(iv(g.pc), r, hot ? kHot : IM_COL32(240, 240, 245, 230), 0, 2.5f * dpi);
        }
        if (st.active != kNone) {
            if (st.active == kScaleAll) snprintf(buf, sizeof(buf), "Scale  %.2fx", st.factor);
            else snprintf(buf, sizeof(buf), "Scale %c  %.2fx", "XYZ"[st.active - kScale], st.factor);
            label(dl, mouse, buf);
        }
        return;
    }

    // Rotate
    glm::vec2 pts[kRingSeg + 1];
    bool front[kRingSeg + 1];
    for (int i = 0; i < 3; i++) {
        int h = kRing + i;
        if (!g.showRing[i] || (st.active != kNone && st.active != h)) continue;
        glm::vec3 n = st.active == h ? st.axis : g.axes[i];
        if (!ringPoints(a, g, n, pts, front)) continue;
        bool hot = st.active == h || (st.active == kNone && st.hot == h);
        for (int k = 0; k < kRingSeg; k++) {
            bool f = front[k] && front[k + 1];
            ImU32 col = hot ? kHot : axisColor(i, f ? 1.0f : 0.2f);
            dl->AddLine(iv(pts[k]), iv(pts[k + 1]), col, (f ? 2.6f : 1.4f) * dpi);
        }
    }
    if (st.active != kNone) {
        if (!st.screenAngle) {  // swept sector
            glm::vec3 u, v;
            ringBasis(st.axis, u, v);
            float ang = st.angle;
            int n = std::clamp((int)(std::fabs(ang) / (2 * kPi) * kRingSeg) + 1, 1, kRingSeg * 4);
            auto at = [&](float th) {
                glm::vec2 s(0.0f);
                proj(a, st.center + (u * std::cos(th) + v * std::sin(th)) * g.L, s);
                return s;
            };
            for (int k = 0; k < n; k++) {
                float t0 = st.startAngle + ang * k / n, t1 = st.startAngle + ang * (k + 1) / n;
                dl->AddTriangleFilled(iv(g.pc), iv(at(t0)), iv(at(t1)), IM_COL32(255, 214, 70, 60));
            }
            dl->AddLine(iv(g.pc), iv(at(st.startAngle)), IM_COL32(255, 255, 255, 140), 1.5f);
            dl->AddLine(iv(g.pc), iv(at(st.startAngle + ang)), kHot, 2.0f);
        }
        snprintf(buf, sizeof(buf), "%c  %+.1f°", "XYZ"[st.active - kRing], st.angle * 180.0f / kPi);
        label(dl, mouse, buf);
    }
    dl->AddCircleFilled(iv(g.pc), 3.0f * dpi, IM_COL32(240, 240, 245, 200));
}

bool scriptedDrag(App& a, int h, float amount) {
    State& st = a.xgizmo;
    Target t;
    Geo g;
    st.mode = h >= kRing ? Mode::Rotate : Mode::Move;
    if (!getTarget(a, t) || !buildGeo(a, t, st, g)) return false;
    // Start and end points of the drag in world space, then through the real screen -> ray -> drag path.
    glm::vec3 p0, p1;
    float th0 = 0.0f;
    if (h < kPlane) {
        glm::vec3 ax = g.axes[h - kAxis];
        p0 = g.c + ax * g.L * 0.7f;
        p1 = p0 + ax * amount;
    } else if (h < kCenter) {
        glm::vec3 u, v;
        planeAxes(g, h - kPlane, u, v);
        p0 = g.c + (u + v) * g.L * 0.32f;
        p1 = p0 + (u + v) * (amount / std::sqrt(2.0f));
    } else if (h == kCenter) {
        p0 = g.c;
        CameraInput cam = a.currentCamera();
        p1 = p0 + glm::vec3(glm::inverse(cam.view)[0]) * amount;
    } else {
        glm::vec3 u, v;
        ringBasis(g.axes[h - kRing], u, v);
        th0 = std::atan2(glm::dot(g.toCam, v), glm::dot(g.toCam, u));  // start on the side facing the camera
        p0 = g.c + (u * std::cos(th0) + v * std::sin(th0)) * g.L;
        p1 = g.c + (u * std::cos(th0 + amount) + v * std::sin(th0 + amount)) * g.L;
    }
    glm::vec2 s0, s1;
    glm::vec3 ro, rd;
    if (!proj(a, p0, s0) || !proj(a, p1, s1)) return false;
    if (!physapp::cameraRay(a, s0.x, s0.y, ro, rd)) return false;
    st.hot = pick(a, g, st, s0);
    if (st.hot != h) {
        printf("GIZMO pick mismatch: wanted %d got %d%c", h, st.hot, 10);
        return false;
    }
    if (!input(a, s0.x, s0.y, ro, rd, true, true, false, false, false)) return false;
    // Move in several steps, like a real mouse (the rotation unwraps between steps).
    const int steps = 12;
    for (int k = 1; k <= steps; k++) {
        glm::vec3 pk;
        if (h >= kRing) {
            glm::vec3 u, v;
            ringBasis(st.axis, u, v);
            float th = th0 + amount * k / steps;
            pk = st.center + (u * std::cos(th) + v * std::sin(th)) * g.L;
        } else {
            pk = p0 + (p1 - p0) * ((float)k / steps);
        }
        glm::vec2 sk;
        if (!proj(a, pk, sk) || !physapp::cameraRay(a, sk.x, sk.y, ro, rd)) return false;
        input(a, sk.x, sk.y, ro, rd, false, true, false, false, false);
    }
    (void)s1;
    input(a, s1.x, s1.y, ro, rd, false, false, false, false, false);  // release
    return st.active == kNone;
}

}  // namespace tgizmo
