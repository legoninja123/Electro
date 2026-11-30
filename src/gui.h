#pragma once
#include <vulkan/vulkan.h>

#include <cstdint>
#include <functional>
#include <string>

struct App;
struct PhysicsObject;

namespace gui {
void init(App& app);
void shutdown();
void newFrame();
void build(App& app);  // builds all windows, ends with ImGui::Render()
void render(VkCommandBuffer cmd);
bool wantMouse();
bool wantKeyboard();
bool wantTextInput();
// Tests: a function that queues ImGui input events each frame (after the platform backend's, so it wins), and
// where the Outliner drew a row's name (what 0 object, 1 robot) or its eye button (2 object, 3 robot) last frame.
void setTestInput(std::function<void()> fn);
bool outlinerSpot(int what, uint32_t id, float& x, float& y);  // a text field is being edited
// Scene files (File > Save / Open): the scene plus the camera, the 3D cursor and the render settings.
bool saveSceneFile(App& app, const std::string& path);
bool openSceneFile(App& app, const std::string& path);
// Properties multi-edit: copies what changed between `was` and `now` (the active object) to the other selected objects.
bool multiEdit(App& app, const PhysicsObject& was, const PhysicsObject& now);
bool timelineHovered();
// Windows' folder picker ("" when cancelled).
std::string pickFolder(App& app, const std::string& title);  // the mouse is over the Timeline (its arrow keys step frames instead of flying the camera)
}  // namespace gui
