#pragma once
#include <vulkan/vulkan.h>

#include <cstdint>
#include <functional>

struct App;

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
}  // namespace gui
