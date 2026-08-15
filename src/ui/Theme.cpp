#include "ui/Panels.h"

#include <imgui.h>

namespace electro::ui {

void applyTheme() {
    ImGuiStyle& style = ImGui::GetStyle();
    style.WindowRounding = 6.0f;
    style.ChildRounding = 6.0f;
    style.FrameRounding = 5.0f;
    style.PopupRounding = 6.0f;
    style.GrabRounding = 5.0f;
    style.TabRounding = 5.0f;
    style.ScrollbarRounding = 8.0f;
    style.WindowPadding = ImVec2(12, 12);
    style.FramePadding = ImVec2(9, 5);
    style.ItemSpacing = ImVec2(9, 7);
    style.CellPadding = ImVec2(7, 4);
    style.WindowBorderSize = 0.0f;
    style.FrameBorderSize = 1.0f;
    style.WindowTitleAlign = ImVec2(0.02f, 0.5f);

    ImVec4* colors = style.Colors;
    const ImVec4 background = ImVec4(0.086f, 0.094f, 0.114f, 1.00f);
    const ImVec4 surface = ImVec4(0.121f, 0.133f, 0.161f, 1.00f);
    const ImVec4 surfaceHi = ImVec4(0.161f, 0.176f, 0.212f, 1.00f);
    const ImVec4 accent = ImVec4(0.204f, 0.596f, 0.859f, 1.00f);
    const ImVec4 accentDim = ImVec4(0.204f, 0.596f, 0.859f, 0.45f);
    const ImVec4 text = ImVec4(0.878f, 0.898f, 0.933f, 1.00f);

    colors[ImGuiCol_Text] = text;
    colors[ImGuiCol_TextDisabled] = ImVec4(0.49f, 0.53f, 0.60f, 1.00f);
    colors[ImGuiCol_WindowBg] = background;
    colors[ImGuiCol_ChildBg] = ImVec4(0.00f, 0.00f, 0.00f, 0.00f);
    colors[ImGuiCol_PopupBg] = surface;
    colors[ImGuiCol_Border] = ImVec4(0.22f, 0.24f, 0.29f, 1.00f);
    colors[ImGuiCol_FrameBg] = surface;
    colors[ImGuiCol_FrameBgHovered] = surfaceHi;
    colors[ImGuiCol_FrameBgActive] = surfaceHi;
    colors[ImGuiCol_TitleBg] = surface;
    colors[ImGuiCol_TitleBgActive] = surface;
    colors[ImGuiCol_TitleBgCollapsed] = surface;
    colors[ImGuiCol_MenuBarBg] = surface;
    colors[ImGuiCol_ScrollbarBg] = background;
    colors[ImGuiCol_ScrollbarGrab] = surfaceHi;
    colors[ImGuiCol_ScrollbarGrabHovered] = accentDim;
    colors[ImGuiCol_ScrollbarGrabActive] = accent;
    colors[ImGuiCol_CheckMark] = accent;
    colors[ImGuiCol_SliderGrab] = accent;
    colors[ImGuiCol_SliderGrabActive] = accent;
    colors[ImGuiCol_Button] = surfaceHi;
    colors[ImGuiCol_ButtonHovered] = accentDim;
    colors[ImGuiCol_ButtonActive] = accent;
    colors[ImGuiCol_Header] = surfaceHi;
    colors[ImGuiCol_HeaderHovered] = accentDim;
    colors[ImGuiCol_HeaderActive] = accent;
    colors[ImGuiCol_Separator] = ImVec4(0.22f, 0.24f, 0.29f, 1.00f);
    colors[ImGuiCol_SeparatorHovered] = accentDim;
    colors[ImGuiCol_SeparatorActive] = accent;
    colors[ImGuiCol_ResizeGrip] = surfaceHi;
    colors[ImGuiCol_ResizeGripHovered] = accentDim;
    colors[ImGuiCol_ResizeGripActive] = accent;
    colors[ImGuiCol_Tab] = surface;
    colors[ImGuiCol_TabHovered] = accentDim;
    colors[ImGuiCol_TabActive] = surfaceHi;
    colors[ImGuiCol_TabUnfocused] = surface;
    colors[ImGuiCol_TabUnfocusedActive] = surfaceHi;
    colors[ImGuiCol_DockingPreview] = accentDim;
    colors[ImGuiCol_TableHeaderBg] = surface;
    colors[ImGuiCol_TableBorderStrong] = ImVec4(0.22f, 0.24f, 0.29f, 1.00f);
    colors[ImGuiCol_TableBorderLight] = ImVec4(0.18f, 0.19f, 0.23f, 1.00f);
    colors[ImGuiCol_TextSelectedBg] = accentDim;
}

}  // namespace electro::ui
