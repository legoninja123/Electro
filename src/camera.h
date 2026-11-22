#pragma once
#include <glm/glm.hpp>

// Blender-style viewport camera: turntable orbit around a pivot (Z up), pan, dolly zoom,
// numpad axis views with auto-perspective, smooth view transitions, and walk mode.
class OrbitCamera {
public:
    glm::vec3 pivot{0.0f, 0.0f, 1.0f};
    float distance = 22.0f;
    float yaw = 0.0f;    // radians, direction of the view in the XY plane
    float pitch = 0.0f;  // radians, + looks up
    float fovY = 0.75f;  // ~ Blender's default 50mm viewport lens at 16:9
    bool ortho = false;
    bool autoPerspective = true;  // axis views switch to ortho, orbiting switches back (Blender default)
    float orbitSensitivity = 0.006f;

    OrbitCamera();

    glm::vec3 forward() const;
    glm::vec3 right() const;
    glm::vec3 up() const;
    glm::vec3 eye() const { return pivot - forward() * distance; }
    glm::mat4 view() const;
    float orthoHalfHeight() const;

    // Interactive input (pixels).
    void orbit(float dx, float dy);
    void pan(float dx, float dy, float viewportHeight);
    void zoom(float steps);           // mouse wheel steps (+ = in)
    void dolly(float dy);             // ctrl+MMB drag
    void orbitStep(float yawDeg, float pitchDeg);

    // Numpad views. axis: 1 = front, 3 = right, 7 = top; opposite = Ctrl.
    void axisView(int axis, bool opposite);
    void toggleOrtho();
    void frame(const glm::vec3& center, float radius);
    void setFromView(const glm::mat4& view, const glm::vec3& pivotPoint, float pivotDistance, bool orthoView);

    // Walk mode (Shift+`): mouse look + WASD.
    void beginWalk();
    void endWalk(bool confirm);
    bool walking() const { return walkActive; }
    void walkLook(float dx, float dy);
    void walkMove(const glm::vec3& localDir, float dt, bool fast);
    float walkSpeed = 6.0f;

    void update(float dt);  // smooth view animation
    bool animating() const { return animT < 1.0f; }

private:
    struct State {
        glm::vec3 pivot;
        float distance, yaw, pitch;
    };
    State current() const { return {pivot, distance, yaw, pitch}; }
    void apply(const State& s);
    void animateTo(const State& target);

    State animFrom{}, animTo{};
    float animT = 1.0f;
    bool axisAligned = false;
    bool walkActive = false;
    State walkSaved{};
    bool walkSavedOrtho = false;
};
