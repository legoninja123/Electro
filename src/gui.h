#pragma once
#include <vulkan/vulkan.h>

struct App;

namespace gui {
void init(App& app);
void shutdown();
void newFrame();
void build(App& app);  // builds all windows, ends with ImGui::Render()
void render(VkCommandBuffer cmd);
bool wantMouse();
bool wantKeyboard();
}  // namespace gui
