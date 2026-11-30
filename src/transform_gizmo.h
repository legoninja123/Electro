#pragma once
// Move / rotate gizmo for the selected physics object or robot (editor poses only).
#include <glm/glm.hpp>
#include <glm/gtc/quaternion.hpp>

struct App;

namespace tgizmo {
enum class Mode { Select, Move, Rotate, Scale };

// Handles: 0..2 move along X/Y/Z, 3..5 move in the plane facing X/Y/Z, 6 move in the view plane,
// 7..9 rotate around X/Y/Z, 10..12 scale along the object's X/Y/Z, 13 scale uniformly.
constexpr int kNone = -1, kAxis = 0, kPlane = 3, kCenter = 6, kRing = 7, kScale = 10, kScaleAll = 13;

struct State {
    Mode mode = Mode::Move;
    bool local = false;  // axes follow the object's rotation
    int hot = kNone;     // handle under the mouse
    int active = kNone;  // handle being dragged
    // Drag start
    glm::vec3 startPos{0.0f}, startHit{0.0f}, center{0.0f}, axis{0.0f};
    glm::quat startRot{1, 0, 0, 0};
    float startYaw = 0.0f, startParam = 0.0f, startAngle = 0.0f, prevAngle = 0.0f, angle = 0.0f;
    bool screenAngle = false;  // rotation measured around the projected centre (ring seen edge-on)
    glm::vec3 delta{0.0f};     // current move (for the readout)
    float factor = 1.0f;       // current scale (for the readout)
};

// Mouse handling; returns true while the gizmo owns the left button (hovered press or drag).
bool input(App& a, double mx, double my, const glm::vec3& ro, const glm::vec3& rd, bool pressed, bool lmb, bool rmb,
           bool ctrl, bool uiMouse);
bool handleKey(App& a, int key, bool ctrl);  // Q / W / E pick the tool, Esc cancels a drag
void draw(App& a);                           // into ImGui's background draw list
bool visible(const App& a);                  // a target is selected and the gizmo applies
// Test hook: drags handle h from its start point by "amount" (metres or radians) through the real input path.
bool scriptedDrag(App& a, int h, float amount);
}  // namespace tgizmo
