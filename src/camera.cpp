#include "camera.h"

#include <algorithm>
#include <cmath>

static constexpr float kPi = 3.14159265358979f;
static constexpr float kPitchLimit = kPi * 0.5f - 1e-4f;

static float wrapAngle(float a) {
    while (a > kPi) a -= 2.0f * kPi;
    while (a < -kPi) a += 2.0f * kPi;
    return a;
}

OrbitCamera::OrbitCamera() {
    // Similar to Blender's startup view.
    yaw = 2.0f * kPi * (117.0f / 360.0f);
    pitch = -0.45f;
}

glm::vec3 OrbitCamera::forward() const {
    return {std::cos(pitch) * std::cos(yaw), std::cos(pitch) * std::sin(yaw), std::sin(pitch)};
}
glm::vec3 OrbitCamera::right() const { return {std::sin(yaw), -std::cos(yaw), 0.0f}; }
glm::vec3 OrbitCamera::up() const { return glm::cross(right(), forward()); }

glm::mat4 OrbitCamera::view() const {
    glm::vec3 f = forward(), r = right(), u = up(), e = eye();
    glm::mat4 v(1.0f);
    v[0][0] = r.x; v[1][0] = r.y; v[2][0] = r.z;
    v[0][1] = u.x; v[1][1] = u.y; v[2][1] = u.z;
    v[0][2] = -f.x; v[1][2] = -f.y; v[2][2] = -f.z;
    v[3][0] = -glm::dot(r, e);
    v[3][1] = -glm::dot(u, e);
    v[3][2] = glm::dot(f, e);
    return v;
}

float OrbitCamera::orthoHalfHeight() const { return distance * std::tan(fovY * 0.5f); }

void OrbitCamera::orbit(float dx, float dy) {
    animT = 1.0f;
    yaw = wrapAngle(yaw - dx * orbitSensitivity);
    pitch = std::clamp(pitch - dy * orbitSensitivity, -kPitchLimit, kPitchLimit);
    if (axisAligned && autoPerspective) ortho = false;
    axisAligned = false;
}

void OrbitCamera::pan(float dx, float dy, float viewportHeight) {
    animT = 1.0f;
    float worldPerPixel = 2.0f * orthoHalfHeight() / std::max(viewportHeight, 1.0f);
    pivot += (-right() * dx + up() * dy) * worldPerPixel;
}

void OrbitCamera::zoom(float steps) {
    animT = 1.0f;
    distance = std::clamp(distance / std::pow(1.2f, steps), 0.01f, 1e6f);
}

void OrbitCamera::dolly(float dy) {
    animT = 1.0f;
    distance = std::clamp(distance * std::exp(dy * 0.005f), 0.01f, 1e6f);
}

void OrbitCamera::orbitStep(float yawDeg, float pitchDeg) {
    State t = current();
    t.yaw = yaw + yawDeg * kPi / 180.0f;
    t.pitch = std::clamp(pitch + pitchDeg * kPi / 180.0f, -kPitchLimit, kPitchLimit);
    if (axisAligned && autoPerspective) ortho = false;
    axisAligned = false;
    animateTo(t);
}

void OrbitCamera::axisView(int axis, bool opposite) {
    State t = current();
    t.pitch = 0.0f;
    switch (axis) {
        case 1: t.yaw = opposite ? -kPi * 0.5f : kPi * 0.5f; break;   // front looks +Y, back looks -Y
        case 3: t.yaw = opposite ? 0.0f : kPi; break;                 // right looks -X, left looks +X
        case 7:                                                       // top looks down, bottom looks up
            t.yaw = kPi * 0.5f;
            t.pitch = opposite ? kPitchLimit : -kPitchLimit;
            break;
        default: return;
    }
    if (autoPerspective) ortho = true;
    axisAligned = true;
    animateTo(t);
}

void OrbitCamera::toggleOrtho() {
    ortho = !ortho;
    axisAligned = false;
}

void OrbitCamera::frame(const glm::vec3& center, float radius) {
    State t = current();
    t.pivot = center;
    t.distance = std::max(radius / std::sin(fovY * 0.5f) * 1.05f, 0.1f);
    animateTo(t);
}

void OrbitCamera::setFromView(const glm::mat4& v, const glm::vec3& pivotPoint, float pivotDistance, bool orthoView) {
    glm::mat4 inv = glm::inverse(v);
    glm::vec3 f = -glm::normalize(glm::vec3(inv[2]));
    yaw = std::atan2(f.y, f.x);
    pitch = std::asin(std::clamp(f.z, -1.0f, 1.0f));
    pitch = std::clamp(pitch, -kPitchLimit, kPitchLimit);
    distance = std::max(pivotDistance, 0.01f);
    pivot = pivotPoint;
    ortho = orthoView;
    animT = 1.0f;
}

void OrbitCamera::beginWalk() {
    if (walkActive) return;
    walkActive = true;
    walkSaved = current();
    walkSavedOrtho = ortho;
    ortho = false;
    animT = 1.0f;
}

void OrbitCamera::endWalk(bool confirm) {
    if (!walkActive) return;
    walkActive = false;
    if (!confirm) {
        apply(walkSaved);
        ortho = walkSavedOrtho;
    }
}

void OrbitCamera::walkLook(float dx, float dy) {
    glm::vec3 e = eye();
    yaw = wrapAngle(yaw - dx * 0.0025f);
    pitch = std::clamp(pitch - dy * 0.0025f, -kPitchLimit, kPitchLimit);
    pivot = e + forward() * distance;  // rotate around the eye, not the pivot
}

void OrbitCamera::walkMove(const glm::vec3& localDir, float dt, bool fast) {
    glm::vec3 d = right() * localDir.x + forward() * localDir.y + glm::vec3(0, 0, 1) * localDir.z;
    if (glm::length(d) < 1e-5f) return;
    pivot += glm::normalize(d) * walkSpeed * (fast ? 4.0f : 1.0f) * dt;
}

void OrbitCamera::apply(const State& s) {
    pivot = s.pivot;
    distance = s.distance;
    yaw = s.yaw;
    pitch = s.pitch;
}

void OrbitCamera::animateTo(const State& target) {
    animFrom = current();
    animTo = target;
    animTo.yaw = animFrom.yaw + wrapAngle(target.yaw - animFrom.yaw);  // shortest way round
    animT = 0.0f;
}

void OrbitCamera::update(float dt) {
    if (animT >= 1.0f) return;
    animT = std::min(1.0f, animT + dt / 0.22f);
    float t = animT * animT * (3.0f - 2.0f * animT);
    State s;
    s.pivot = glm::mix(animFrom.pivot, animTo.pivot, t);
    // Interpolate distance in log space so zoom-outs feel even.
    s.distance = std::exp(glm::mix(std::log(animFrom.distance), std::log(animTo.distance), t));
    s.yaw = glm::mix(animFrom.yaw, animTo.yaw, t);
    s.pitch = glm::mix(animFrom.pitch, animTo.pitch, t);
    apply(s);
    if (animT >= 1.0f) yaw = wrapAngle(yaw);
}
