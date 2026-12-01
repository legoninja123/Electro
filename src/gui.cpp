#include "gui.h"

#include "app.h"
#include "physics_app.h"
#include "policy.h"
#include "robot_profile.h"
#include "settings.h"
#include "servo_library.h"
#include "urdf_fix.h"

#define GLFW_INCLUDE_NONE
#include <GLFW/glfw3.h>
#define GLFW_EXPOSE_NATIVE_WIN32
#include <GLFW/glfw3native.h>
#include <windows.h>
#include <commdlg.h>
#include <shellapi.h>
#include <shobjidl.h>
#include <imgui.h>
#include <imgui_internal.h>
#include <imgui_impl_glfw.h>
#include <imgui_impl_vulkan.h>
#include <glm/gtc/quaternion.hpp>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <filesystem>
#include <map>
#include <fstream>
#include <sstream>
#include <thread>
#include <unordered_set>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <unordered_map>

#include "paths.h"

namespace {

VkFormat g_swapFormat = VK_FORMAT_UNDEFINED;
constexpr float kFontPx = 12.5f;  // interface text (Blender: Inter, capital letters 8 px at 1x)
// Theme colours (Preferences > Themes sets them; applyTheme pushes them into the ImGui style).
ImVec4 kAccent(0.278f, 0.447f, 0.702f, 1.00f);   // Blender's selection blue (#4772B3)
const ImVec4 kSection(0.56f, 0.56f, 0.56f, 1.00f);
ImVec4 kCardBg(0.239f, 0.239f, 0.239f, 1.00f);      // panels (#3D3D3D) on the editor background (#303030)
ImVec4 kCardHeader(0.239f, 0.239f, 0.239f, 1.00f);  // their header: the same grey, like Blender
ImVec4 kTopBar(0.094f, 0.094f, 0.094f, 1.00f);      // top bar (#181818)
ImVec4 kHeaderBg(0.188f, 0.188f, 0.188f, 1.00f);    // editor headers (#303030)
ImVec4 kOutlinerBg(0.157f, 0.157f, 0.157f, 1.00f);  // Outliner (#282828)
int g_theme = 0;                 // 0 Blender Dark, 1 Midnight, 2 Graphite
constexpr int kThemeCount = 3;
float g_dpiScale = 1.0f;         // Windows' display scale (the interface scale multiplies it)
ImVec4 accentHover() {           // the accent, a little lighter (hovered sliders, check boxes)
    return ImVec4(std::min(kAccent.x * 1.12f + 0.04f, 1.0f), std::min(kAccent.y * 1.12f + 0.04f, 1.0f),
                  std::min(kAccent.z * 1.12f + 0.04f, 1.0f), 1.0f);
}

// Blender's default dark theme (4.x): neutral greys, editors #303030 with lighter panels #3D3D3D, widgets #545454,
// a dark top bar and menus, the selection blue #4772B3, light grey text, rounded widgets.
void applyTheme(float scale) {
    ImGuiStyle& s = ImGui::GetStyle();
    {  // (from scratch: it is applied again when the theme or the interface scale changes)
        float fsb = s.FontSizeBase, fsd = s.FontScaleDpi;
        s = ImGuiStyle();
        s.FontSizeBase = fsb, s.FontScaleDpi = fsd;
    }
    struct Greys {
        ImVec4 editor, panel, widget, widgetHover, top, outliner, tab;
    };
    auto grey = [](float v) { return ImVec4(v, v, v, 1.0f); };
    const Greys themes[kThemeCount] = {
        {grey(0.188f), grey(0.239f), grey(0.329f), grey(0.396f), grey(0.094f), grey(0.157f), grey(0.137f)},  // Blender Dark
        {ImVec4(0.105f, 0.112f, 0.130f, 1), ImVec4(0.145f, 0.155f, 0.180f, 1), ImVec4(0.215f, 0.230f, 0.265f, 1),
         ImVec4(0.270f, 0.290f, 0.330f, 1), ImVec4(0.060f, 0.064f, 0.078f, 1), ImVec4(0.085f, 0.090f, 0.105f, 1),
         ImVec4(0.075f, 0.080f, 0.095f, 1)},                                                                  // Midnight
        {grey(0.255f), grey(0.305f), grey(0.400f), grey(0.470f), grey(0.160f), grey(0.225f), grey(0.200f)},  // Graphite
    };
    const Greys& T = themes[std::clamp(g_theme, 0, kThemeCount - 1)];
    kCardBg = kCardHeader = T.panel;
    kTopBar = T.top;
    kHeaderBg = T.editor;
    kOutlinerBg = T.outliner;
    s.WindowRounding = 4.0f;
    s.ChildRounding = 4.0f;
    s.FrameRounding = 4.0f;
    s.PopupRounding = 4.0f;
    s.GrabRounding = 3.0f;
    s.TabRounding = 4.0f;
    s.ScrollbarRounding = 4.0f;
    s.WindowBorderSize = 1.0f;
    s.ChildBorderSize = 0.0f;
    s.FrameBorderSize = 0.0f;  // (Blender's widget outline is the panel's grey: no visible edge)
    s.PopupBorderSize = 1.0f;
    s.WindowPadding = ImVec2(10, 8);
    s.FramePadding = ImVec2(7, 3);  // (19 px fields, like Blender's)
    s.ItemSpacing = ImVec2(5, 3);
    s.ItemInnerSpacing = ImVec2(5, 4);
    s.IndentSpacing = 14.0f;
    s.ScrollbarSize = 8.0f;
    s.GrabMinSize = 10.0f;
    s.WindowTitleAlign = ImVec2(0.0f, 0.5f);
    s.SeparatorTextBorderSize = 1.0f;
    s.DisabledAlpha = 0.45f;
    s.WindowMenuButtonPosition = ImGuiDir_None;
    s.DockingSeparatorSize = 3.0f;  // (the dark gaps between Blender's editors)
    s.DockingNodeHasCloseButton = false;  // (each tab has its own close button)

    auto g = [](float v, float a = 1.0f) { return ImVec4(v, v, v, a); };
    auto blue = [](float a) { return ImVec4(kAccent.x, kAccent.y, kAccent.z, a); };
    ImVec4* c = s.Colors;
    c[ImGuiCol_Text] = g(0.902f);              // #E6E6E6
    c[ImGuiCol_TextDisabled] = g(0.55f);
    c[ImGuiCol_WindowBg] = T.editor;           // #303030 editor background
    c[ImGuiCol_ChildBg] = g(0.0f, 0.0f);
    c[ImGuiCol_PopupBg] = ImVec4(T.top.x, T.top.y, T.top.z, 0.98f);  // #181818 menus
    c[ImGuiCol_Border] = g(0.09f, 0.75f);      // widget / panel outlines
    c[ImGuiCol_BorderShadow] = g(0.0f, 0.0f);
    c[ImGuiCol_FrameBg] = T.widget;            // #545454 widgets
    c[ImGuiCol_FrameBgHovered] = T.widgetHover;  // #656565
    c[ImGuiCol_FrameBgActive] = g(0.29f);
    c[ImGuiCol_TitleBg] = T.tab;               // #1D1D1D
    c[ImGuiCol_TitleBgActive] = T.tab;
    c[ImGuiCol_TitleBgCollapsed] = T.tab;
    c[ImGuiCol_MenuBarBg] = kTopBar;
    c[ImGuiCol_ScrollbarBg] = g(0.0f, 0.0f);
    c[ImGuiCol_ScrollbarGrab] = g(1.0f, 0.16f);
    c[ImGuiCol_ScrollbarGrabHovered] = g(1.0f, 0.26f);
    c[ImGuiCol_ScrollbarGrabActive] = g(1.0f, 0.34f);
    c[ImGuiCol_CheckMark] = g(1.0f);
    c[ImGuiCol_SliderGrab] = kAccent;
    c[ImGuiCol_SliderGrabActive] = accentHover();
    c[ImGuiCol_Button] = T.widget;             // #545454
    c[ImGuiCol_ButtonHovered] = T.widgetHover;
    c[ImGuiCol_ButtonActive] = kAccent;
    c[ImGuiCol_Header] = ImVec4(kAccent.x * 0.72f, kAccent.y * 0.68f, kAccent.z * 0.72f, 1.0f);  // #334D80 selected rows
    c[ImGuiCol_HeaderHovered] = g(1.0f, 0.07f);
    c[ImGuiCol_HeaderActive] = ImVec4(kAccent.x * 0.83f, kAccent.y * 0.75f, kAccent.z * 0.77f, 1.0f);  // #3B5689
    c[ImGuiCol_Separator] = g(0.086f);         // #161616
    c[ImGuiCol_SeparatorHovered] = blue(0.8f);
    c[ImGuiCol_SeparatorActive] = kAccent;
    c[ImGuiCol_ResizeGrip] = g(0.0f, 0.0f);
    c[ImGuiCol_ResizeGripHovered] = blue(0.5f);
    c[ImGuiCol_ResizeGripActive] = kAccent;
    c[ImGuiCol_Tab] = T.tab;                   // editor tabs: dark, the open one the editor's grey
    c[ImGuiCol_TabHovered] = T.panel;
    c[ImGuiCol_TabSelected] = T.editor;
    c[ImGuiCol_TabSelectedOverline] = g(0.0f, 0.0f);
    c[ImGuiCol_TabDimmed] = T.tab;
    c[ImGuiCol_TabDimmedSelected] = T.editor;
    c[ImGuiCol_TableHeaderBg] = g(0.16f);
    c[ImGuiCol_TableRowBgAlt] = g(1.0f, 0.02f);
    c[ImGuiCol_PlotLines] = kAccent;
    c[ImGuiCol_PlotHistogram] = kAccent;
    c[ImGuiCol_TextSelectedBg] = blue(0.55f);
    c[ImGuiCol_DockingPreview] = blue(0.4f);
    c[ImGuiCol_DockingEmptyBg] = g(0.0f, 0.0f);
    c[ImGuiCol_NavCursor] = kAccent;
    c[ImGuiCol_ModalWindowDimBg] = g(0.0f, 0.45f);
    s.ScaleAllSizes(scale);
}

namespace ui {
bool SliderFloat(const char* label, float* v, float lo, float hi, const char* fmt, ImGuiSliderFlags flags);
}
bool sliderDeg(const char* label, float* radians, float lo, float hi) {
    float deg = *radians * 57.29578f;
    bool changed = ui::SliderFloat(label, &deg, lo, hi, "%.1f°", 0);
    if (changed) *radians = deg / 57.29578f;
    return changed;
}

ImU32 col32(const ImVec4& c, float alphaMul) { return ImGui::GetColorU32(ImVec4(c.x, c.y, c.z, c.w * alphaMul)); }

// Help text: shown when hovering the control it follows (no "(?)" clutter).
void helpMarker(const char* text) {
    if (ImGui::IsItemHovered(ImGuiHoveredFlags_DelayNormal | ImGuiHoveredFlags_AllowWhenDisabled)) {
        ImGui::BeginTooltip();
        ImGui::PushTextWrapPos(ImGui::GetFontSize() * 26.0f);
        ImGui::TextUnformatted(text);
        ImGui::PopTextWrapPos();
        ImGui::EndTooltip();
    }
}

// ---- section cards
// Every page is a stack of cards. sectionLabel("Title (n)") closes the open card and opens the next one: a rounded
// panel with a header (chevron, title, count) that collapses it; endCard() closes the last one (the page frame
// calls it after each page). A collapsed card still runs its widgets, clipped away and not counted in its height.
struct CardState {
    bool open = false, collapsed = false;
    ImVec2 savedMax{0, 0};
    bool sliding = false;      // opening / closing: the content shows `amount` of its height
    float amount = 1.0f;
    float contentTop = 0.0f;
    ImGuiID heightKey = 0;     // where its content height is kept (the page's storage)
};
CardState g_card;
ImFont* g_headingFont = nullptr;  // semibold, for page titles

ImU32 col32(const ImVec4& c, float alphaMul = 1.0f);
void chevron(ImDrawList* dl, ImVec2 c, float r, bool down, ImU32 col);

// A sub-section inside a card (collapsible): a quiet tinted bar, not the accent colour.
bool subHeader(const char* label, ImGuiTreeNodeFlags flags = 0) {
    ImGui::PushStyleColor(ImGuiCol_Header, ImVec4(1.0f, 1.0f, 1.0f, 0.045f));
    ImGui::PushStyleColor(ImGuiCol_HeaderHovered, ImVec4(1.0f, 1.0f, 1.0f, 0.08f));
    ImGui::PushStyleColor(ImGuiCol_HeaderActive, ImVec4(1.0f, 1.0f, 1.0f, 0.11f));
    bool open = ImGui::CollapsingHeader(label, flags);
    ImGui::PopStyleColor(3);
    return open;
}

void endCard() {
    if (!g_card.open) return;
    g_card.open = false;
    ImGuiWindow* win = ImGui::GetCurrentWindow();
    if (g_card.collapsed) {
        ImGui::PopClipRect();
        win->DC.CursorMaxPos = g_card.savedMax;
    } else {
        ImGui::Dummy(ImVec2(0, 2));
        float h = win->DC.CursorMaxPos.y - g_card.contentTop;
        ImGui::GetStateStorage();  // (the child's own storage: the page's is reached through the parent below)
        if (ImGuiWindow* parent = win->ParentWindow) parent->StateStorage.SetFloat(g_card.heightKey, h);
        if (g_card.sliding) {  // (only part of the content shows: the card is that tall)
            ImGui::PopClipRect();
            win->DC.CursorMaxPos.y = g_card.contentTop + h * g_card.amount;
        }
    }
    ImGui::EndChild();
    ImGui::Dummy(ImVec2(0, ImGui::GetFontSize() * 0.25f));
}

void sectionLabel(const char* text, bool defaultOpen = true) {
    endCard();
    std::string full(text), title = full, count;
    size_t paren = full.rfind(" (");
    if (paren != std::string::npos && full.back() == ')') {
        title = full.substr(0, paren);
        count = full.substr(paren + 2, full.size() - paren - 3);
    }
    ImGuiStorage* storage = ImGui::GetStateStorage();  // the page's: survives the card child
    ImGuiID id = ImGui::GetID(("card/" + title).c_str());
    bool collapsed = storage->GetBool(id, !defaultOpen);
    // the slide: amount follows the open state over ~0.12 s (ease out)
    ImGuiID amountKey = id + 1, heightKey = id + 2;
    float amount = storage->GetFloat(amountKey, collapsed ? 0.0f : 1.0f);
    float lastHeight = storage->GetFloat(heightKey, 0.0f);
    float pad = ImGui::GetFontSize() * 0.8f;
    ImGui::PushStyleColor(ImGuiCol_ChildBg, kCardBg);
    ImGui::PushStyleColor(ImGuiCol_Border, ImVec4(0.0f, 0.0f, 0.0f, 0.0f));
    ImGui::PushStyleVar(ImGuiStyleVar_ChildRounding, 4.0f);
    ImGui::PushStyleVar(ImGuiStyleVar_ChildBorderSize, 0.0f);
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(pad, 0.0f));
    ImGui::BeginChild(id, ImVec2(0, 0), ImGuiChildFlags_AutoResizeY | ImGuiChildFlags_AlwaysUseWindowPadding,
                      ImGuiWindowFlags_NoScrollbar | ImGuiWindowFlags_NoScrollWithMouse);
    ImGui::PopStyleVar(3);
    ImGui::PopStyleColor(2);
    g_card.open = true;
    g_card.collapsed = collapsed;
    g_card.heightKey = heightKey;

    // header strip: the whole width of the card is the toggle
    ImGuiWindow* win = ImGui::GetCurrentWindow();
    ImDrawList* dl = ImGui::GetWindowDrawList();
    float hh = ImGui::GetFrameHeight() * 1.3f;  // (Blender: 26 px headers on 20 px rows)
    ImVec2 wp = win->Pos;
    float ww = win->Size.x;
    ImGui::SetCursorScreenPos(wp);
    bool clicked = ImGui::InvisibleButton("##cardhdr", ImVec2(ww, hh));
    bool hov = ImGui::IsItemHovered();
    if (clicked) {
        collapsed = !collapsed;
        storage->SetBool(id, collapsed);
    }
    {
        float target = collapsed ? 0.0f : 1.0f, rate = ImGui::GetIO().DeltaTime / 0.12f;
        amount = amount < target ? std::min(target, amount + rate * (1.15f - amount)) : std::max(target, amount - rate * (amount + 0.15f));
        storage->SetFloat(amountKey, amount);
        g_card.collapsed = amount <= 0.001f;  // (fully closed: the content is skipped from layout as before)
        g_card.sliding = !g_card.collapsed && amount < 0.999f && lastHeight > 0.0f;
        g_card.amount = amount;
    }
    // Blender's panel: header and body one grey (#3D3D3D), a lighter top edge, a thin chevron, the title in
    // regular text, the drag grip (::::) on the right; no line under the header
    if (hov) dl->AddRectFilled(wp, ImVec2(wp.x + ww, wp.y + hh), IM_COL32(255, 255, 255, 6), 4.0f,
                               collapsed ? ImDrawFlags_RoundCornersAll : ImDrawFlags_RoundCornersTop);
    dl->AddLine(ImVec2(wp.x + 3, wp.y + 0.5f), ImVec2(wp.x + ww - 3, wp.y + 0.5f), IM_COL32(74, 74, 74, 255));
    float fs = ImGui::GetFontSize();
    float cx = wp.x + pad + fs * 0.25f, cy = wp.y + hh * 0.5f;
    chevron(dl, ImVec2(cx, cy), fs * 0.22f, !collapsed, IM_COL32(205, 205, 205, 255));
    ImVec2 ts = ImGui::CalcTextSize(title.c_str());
    float tx = wp.x + pad + fs * 0.95f, ty = wp.y + (hh - ts.y) * 0.5f;
    dl->AddText(ImVec2(tx, ty), IM_COL32(229, 229, 229, 255), title.c_str());
    if (!count.empty()) {
        ImVec2 cs = ImGui::CalcTextSize(count.c_str());
        dl->AddText(ImVec2(tx + ts.x + fs * 0.45f, wp.y + (hh - cs.y) * 0.5f), IM_COL32(140, 140, 140, 255), count.c_str());
    }
    for (int gy = 0; gy < 2; gy++)  // grip
        for (int gx = 0; gx < 4; gx++)
            dl->AddRectFilled(ImVec2(wp.x + ww - pad - 10 + gx * 3.0f, cy - 2 + gy * 3.0f), ImVec2(wp.x + ww - pad - 9 + gx * 3.0f, cy - 1 + gy * 3.0f),
                              IM_COL32(110, 110, 110, 255));
    ImGui::SetCursorScreenPos(ImVec2(wp.x + pad, wp.y + hh));
    g_card.contentTop = wp.y + hh;
    if (g_card.collapsed) {
        g_card.savedMax = ImVec2(wp.x + pad, wp.y + hh);
        ImGui::PushClipRect(ImVec2(0, 0), ImVec2(0, 0), false);  // the content still runs, invisibly
    } else {
        if (g_card.sliding)
            ImGui::PushClipRect(ImVec2(wp.x, wp.y + hh), ImVec2(wp.x + ww, wp.y + hh + lastHeight * amount), true);
        ImGui::Dummy(ImVec2(0, fs * 0.15f));
    }
}

// Segmented control: one rounded track, the selected segment filled with the accent.
void segmented(const char* const* labels, int count, int* value) {
    ImDrawList* dl = ImGui::GetWindowDrawList();
    ImVec2 p = ImGui::GetCursorScreenPos();
    float w = ImGui::GetContentRegionAvail().x, h = ImGui::GetFrameHeight();
    float r = ImGui::GetStyle().FrameRounding;
    dl->AddRectFilled(p, ImVec2(p.x + w, p.y + h), ImGui::GetColorU32(ImGuiCol_FrameBg), r);
    float sw = w / count;
    for (int i = 0; i < count; i++) {
        ImGui::PushID(i);
        ImGui::SetCursorScreenPos(ImVec2(p.x + sw * i, p.y));
        bool pressed = ImGui::InvisibleButton("##seg", ImVec2(sw, h));
        bool hov = ImGui::IsItemHovered();
        ImVec2 a(p.x + sw * i + 2, p.y + 2), b(p.x + sw * (i + 1) - 2, p.y + h - 2);
        if (*value == i) dl->AddRectFilled(a, b, col32(kAccent), r - 1);
        else if (hov) dl->AddRectFilled(a, b, IM_COL32(255, 255, 255, 14), r - 1);
        ImVec2 ts = ImGui::CalcTextSize(labels[i], nullptr, true);
        ImVec4 tc = *value == i ? ImVec4(1, 1, 1, 1) : ImGui::GetStyleColorVec4(hov ? ImGuiCol_Text : ImGuiCol_TextDisabled);
        dl->PushClipRect(a, b, true);
        dl->AddText(ImVec2(p.x + sw * i + (sw - ts.x) * 0.5f, p.y + (h - ts.y) * 0.5f), col32(tc), labels[i],
                    ImGui::FindRenderedTextEnd(labels[i]));
        dl->PopClipRect();
        if (pressed) *value = i;
        ImGui::PopID();
    }
    ImGui::SetCursorScreenPos(ImVec2(p.x, p.y + h));
    ImGui::Dummy(ImVec2(w, 0));
}

// Blender's chevrons: thin strokes, > (closed / right) or v (open / down).
void chevron(ImDrawList* dl, ImVec2 c, float r, bool down, ImU32 col) {
    float t = std::max(1.2f, r * 0.32f);
    if (down) {
        ImVec2 pts[3] = {ImVec2(c.x - r, c.y - r * 0.45f), ImVec2(c.x, c.y + r * 0.55f), ImVec2(c.x + r, c.y - r * 0.45f)};
        dl->AddPolyline(pts, 3, col, 0, t);
    } else {
        ImVec2 pts[3] = {ImVec2(c.x - r * 0.45f, c.y - r), ImVec2(c.x + r * 0.55f, c.y), ImVec2(c.x - r * 0.45f, c.y + r)};
        dl->AddPolyline(pts, 3, col, 0, t);
    }
}

// Blender's drop-down menus: a dark field (#282828), the choice on the left, a small chevron on the right.
bool beginCombo(const char* id, const char* preview, ImGuiComboFlags flags = 0) {
    ImGui::PushStyleColor(ImGuiCol_FrameBg, ImVec4(0.157f, 0.157f, 0.157f, 1.0f));
    ImGui::PushStyleColor(ImGuiCol_FrameBgHovered, ImVec4(0.196f, 0.196f, 0.196f, 1.0f));
    ImGui::PushStyleColor(ImGuiCol_FrameBgActive, ImVec4(0.196f, 0.196f, 0.196f, 1.0f));
    bool open = ImGui::BeginCombo(id, preview, flags | ImGuiComboFlags_NoArrowButton);
    ImGui::PopStyleColor(3);
    ImVec2 a = ImGui::GetItemRectMin(), b = ImGui::GetItemRectMax();
    float h = b.y - a.y;
    chevron(ImGui::GetWindowDrawList(), ImVec2(b.x - h * 0.5f, (a.y + b.y) * 0.5f), h * 0.16f, true, IM_COL32(205, 205, 205, 255));
    return open;
}

// A number field drawn with only some corners rounded (Blender's joined X / Y / Z columns).
bool joinedDrag(const char* id, float* v, float speed, float lo, float hi, const char* fmt, ImDrawFlags corners) {
    ImDrawList* dl = ImGui::GetWindowDrawList();
    dl->ChannelsSplit(2);
    dl->ChannelsSetCurrent(1);
    ImGui::PushStyleColor(ImGuiCol_FrameBg, ImVec4(0, 0, 0, 0));
    ImGui::PushStyleColor(ImGuiCol_FrameBgHovered, ImVec4(0, 0, 0, 0));
    ImGui::PushStyleColor(ImGuiCol_FrameBgActive, ImVec4(0, 0, 0, 0));
    bool r = ImGui::DragFloat(id, v, speed, lo, hi, fmt);
    ImGui::PopStyleColor(3);
    ImVec2 a = ImGui::GetItemRectMin(), b = ImGui::GetItemRectMax();
    ImGuiCol c = ImGui::IsItemActive() ? ImGuiCol_FrameBgActive : ImGui::IsItemHovered() ? ImGuiCol_FrameBgHovered : ImGuiCol_FrameBg;
    dl->ChannelsSetCurrent(0);
    dl->AddRectFilled(a, b, ImGui::GetColorU32(c), ImGui::GetStyle().FrameRounding, corners);
    dl->ChannelsMerge();
    return r;
}

namespace ui {
// Property rows: label on the left (muted), control filling the right column.
float labelWidth() { return std::max(ImGui::GetContentRegionAvail().x * 0.40f, ImGui::GetFontSize() * 6.5f); }

bool g_noEmboss = false;  // (the upper fields of a joined X / Y / Z column)
void emboss() {
    if (g_noEmboss) return;
    ImVec2 a = ImGui::GetItemRectMin(), b = ImGui::GetItemRectMax();
    float r = ImGui::GetStyle().FrameRounding;
    ImGui::GetWindowDrawList()->AddLine(ImVec2(a.x + r, b.y + 0.5f), ImVec2(b.x - r, b.y + 0.5f), IM_COL32(255, 255, 255, 13));
}

template <typename F>
bool row(const char* label, F&& control) {
    const char* end = ImGui::FindRenderedTextEnd(label);
    if (end == label) {  // no visible label: full width (unless the caller set a width)
        if (!(ImGui::GetCurrentContext()->NextItemData.HasFlags & ImGuiNextItemDataFlags_HasWidth)) ImGui::SetNextItemWidth(-FLT_MIN);
        return control(label);
    }
    ImGui::PushID(label);
    float lw = labelWidth();
    ImVec2 p = ImGui::GetCursorScreenPos();
    float h = ImGui::GetFrameHeight();
    ImVec4 tc = ImGui::GetStyleColorVec4(ImGuiCol_Text);
    ImDrawList* dl = ImGui::GetWindowDrawList();
    ImVec2 ts = ImGui::CalcTextSize(label, end);
    float ty = p.y + (h - ts.y) * 0.5f;
    ImGui::PushStyleColor(ImGuiCol_Text, tc);
    float tx = std::max(p.x, p.x + lw - 10 - ts.x);  // (right-aligned against the field, like Blender)
    ImGui::RenderTextEllipsis(dl, ImVec2(tx, ty), ImVec2(p.x + lw - 10, ty + ts.y), p.x + lw - 10, label, end, &ts);
    ImGui::PopStyleColor();
    ImGui::SetCursorScreenPos(ImVec2(p.x + lw, p.y));
    ImGui::SetNextItemWidth(-FLT_MIN);
    bool r = control("##v");
    emboss();
    ImGui::PopID();
    return r;
}

float sliderFraction(float v, float lo, float hi, ImGuiSliderFlags flags) {
    if (hi == lo) return 0.0f;
    if ((flags & ImGuiSliderFlags_Logarithmic) && lo > 0.0f && hi > 0.0f && v > 0.0f)
        return std::clamp(std::log(v / lo) / std::log(hi / lo), 0.0f, 1.0f);
    return std::clamp((v - lo) / (hi - lo), 0.0f, 1.0f);
}

// Slider drawn as a filled bar (value text on top), like Blender / modern design tools.
template <typename T>
bool filledSlider(const char* id, ImGuiDataType type, T* v, T lo, T hi, const char* fmt, ImGuiSliderFlags flags) {
    ImDrawList* dl = ImGui::GetWindowDrawList();
    dl->ChannelsSplit(2);
    dl->ChannelsSetCurrent(1);
    ImGui::PushStyleColor(ImGuiCol_FrameBg, ImVec4(0, 0, 0, 0));
    ImGui::PushStyleColor(ImGuiCol_FrameBgHovered, ImVec4(0, 0, 0, 0));
    ImGui::PushStyleColor(ImGuiCol_FrameBgActive, ImVec4(0, 0, 0, 0));
    ImGui::PushStyleColor(ImGuiCol_SliderGrab, ImVec4(0, 0, 0, 0));
    ImGui::PushStyleColor(ImGuiCol_SliderGrabActive, ImVec4(0, 0, 0, 0));
    bool r = ImGui::SliderScalar(id, type, v, &lo, &hi, fmt, flags);
    ImGui::PopStyleColor(5);
    ImVec2 a = ImGui::GetItemRectMin(), b = ImGui::GetItemRectMax();
    bool hov = ImGui::IsItemHovered(), act = ImGui::IsItemActive();
    dl->ChannelsSetCurrent(0);
    float rr = ImGui::GetStyle().FrameRounding;
    dl->AddRectFilled(a, b, ImGui::GetColorU32(act ? ImGuiCol_FrameBgActive : hov ? ImGuiCol_FrameBgHovered : ImGuiCol_FrameBg), rr);
    float t = sliderFraction((float)*v, (float)lo, (float)hi, flags);
    if (t > 0.0f) {
        float x = a.x + (b.x - a.x) * t;
        ImVec4 fill = act || hov ? accentHover() : kAccent;
        dl->AddRectFilled(a, ImVec2(std::max(x, a.x + rr * 2.0f), b.y), col32(fill), rr);
    }
    dl->ChannelsMerge();
    return r;
}

bool SliderFloat(const char* label, float* v, float lo, float hi, const char* fmt, ImGuiSliderFlags flags) {
    return row(label, [&](const char* id) { return filledSlider<float>(id, ImGuiDataType_Float, v, lo, hi, fmt, flags); });
}
bool SliderFloat(const char* label, float* v, float lo, float hi, const char* fmt = "%.3f") {
    return SliderFloat(label, v, lo, hi, fmt, 0);
}
bool SliderInt(const char* label, int* v, int lo, int hi, const char* fmt = "%d", ImGuiSliderFlags flags = 0) {
    return row(label, [&](const char* id) { return filledSlider<int>(id, ImGuiDataType_S32, v, lo, hi, fmt, flags); });
}
bool DragFloat(const char* label, float* v, float speed = 1.0f, float lo = 0.0f, float hi = 0.0f, const char* fmt = "%.3f",
               ImGuiSliderFlags flags = 0) {
    return row(label, [&](const char* id) { return ImGui::DragFloat(id, v, speed, lo, hi, fmt, flags); });
}
// Vectors stacked like Blender's: "Location X", "Y", "Z", one field each, joined into one column.
bool DragFloat3(const char* label, float* v, float speed = 1.0f, float lo = 0.0f, float hi = 0.0f, const char* fmt = "%.3f",
                ImGuiSliderFlags flags = 0) {
    const char* end = ImGui::FindRenderedTextEnd(label);
    if (end == label) return row(label, [&](const char* id) { return ImGui::DragFloat3(id, v, speed, lo, hi, fmt, flags); });
    std::string base(label, end);
    bool changed = false;
    ImGui::PushID(label);
    ImGui::PushStyleVar(ImGuiStyleVar_ItemSpacing, ImVec2(ImGui::GetStyle().ItemSpacing.x, 1.0f));
    static const char* axes[3] = {"X", "Y", "Z"};
    for (int i = 0; i < 3; i++) {
        ImGui::PushID(i);
        std::string l = i == 0 ? base + " X" : axes[i];
        ImDrawFlags corners = i == 0 ? ImDrawFlags_RoundCornersTop : i == 2 ? ImDrawFlags_RoundCornersBottom : ImDrawFlags_RoundCornersNone;
        if (i == 2) ImGui::PopStyleVar();  // (the usual gap after the last one)
        g_noEmboss = i < 2;
        changed |= row(l.c_str(), [&](const char* id) { return joinedDrag(id, &v[i], speed, lo, hi, fmt, corners); });
        g_noEmboss = false;
        ImGui::PopID();
    }
    ImGui::PopID();
    return changed;
}
bool DragFloat2(const char* label, float* v, float speed = 1.0f, float lo = 0.0f, float hi = 0.0f, const char* fmt = "%.3f") {
    return row(label, [&](const char* id) { return ImGui::DragFloat2(id, v, speed, lo, hi, fmt); });
}
bool Combo(const char* label, int* current, const char* const items[], int count, int popupMax = -1) {
    (void)popupMax;
    return row(label, [&](const char* id) {
        bool ch = false;
        if (beginCombo(id, *current >= 0 && *current < count ? items[*current] : "")) {
            for (int i = 0; i < count; i++)
                if (ImGui::Selectable(items[i], i == *current)) *current = i, ch = true;
            ImGui::EndCombo();
        }
        return ch;
    });
}
bool InputText(const char* label, char* buf, size_t size) {
    return row(label, [&](const char* id) { return ImGui::InputText(id, buf, size); });
}
// Colour: a wide swatch that opens a picker.
bool ColorEdit3(const char* label, float* c, ImGuiColorEditFlags flags = 0) {
    return row(label, [&](const char* id) {
        bool changed = false;
        ImVec4 col(c[0], c[1], c[2], 1.0f);
        if (ImGui::ColorButton(id, col, ImGuiColorEditFlags_NoTooltip | (flags & ImGuiColorEditFlags_HDR),
                               ImVec2(ImGui::GetContentRegionAvail().x, ImGui::GetFrameHeight())))
            ImGui::OpenPopup("##picker");
        if (ImGui::BeginPopup("##picker")) {
            ImGui::SetNextItemWidth(ImGui::GetFontSize() * 13.0f);
            changed = ImGui::ColorPicker3("##p", c, (flags & (ImGuiColorEditFlags_HDR | ImGuiColorEditFlags_Float)) |
                                                        ImGuiColorEditFlags_PickerHueWheel | ImGuiColorEditFlags_DisplayRGB);
            ImGui::EndPopup();
        }
        return changed;
    });
}

// Check box row like Blender's: a rounded square (blue with a white tick when on), the label after it; the whole
// row is clickable.
bool Checkbox(const char* label, bool* v) {
    const char* end = ImGui::FindRenderedTextEnd(label);
    ImGui::PushID(label);
    ImVec2 p = ImGui::GetCursorScreenPos();
    float w = ImGui::GetContentRegionAvail().x, h = ImGui::GetFrameHeight();
    bool pressed = ImGui::InvisibleButton("##check", ImVec2(w, h));
    if (pressed) *v = !*v;
    bool hov = ImGui::IsItemHovered();
    ImDrawList* dl = ImGui::GetWindowDrawList();
    float bs = std::floor(ImGui::GetFontSize() * 0.95f);
    float lw = ui::labelWidth();
    // (in the field column, like Blender; a label too long for it starts the row at the left instead of being cut)
    if (lw + bs + 7 + ImGui::CalcTextSize(label, end).x > w) lw = 0.0f;
    ImVec2 a(p.x + lw, p.y + std::floor((h - bs) * 0.5f)), b(a.x + bs, a.y + bs);
    ImVec4 fill = *v ? (hov ? accentHover() : kAccent) : ImGui::GetStyleColorVec4(hov ? ImGuiCol_FrameBgHovered : ImGuiCol_FrameBg);
    dl->AddRectFilled(a, b, col32(fill), 3.0f);
    dl->AddRect(a, b, IM_COL32(0, 0, 0, 90), 3.0f);
    if (*v) {
        float t = std::max(1.5f, bs * 0.13f);
        ImVec2 p1(a.x + bs * 0.22f, a.y + bs * 0.52f), p2(a.x + bs * 0.42f, a.y + bs * 0.72f), p3(a.x + bs * 0.78f, a.y + bs * 0.28f);
        dl->AddLine(p1, p2, IM_COL32(255, 255, 255, 255), t);
        dl->AddLine(p2, p3, IM_COL32(255, 255, 255, 255), t);
    }
    ImVec2 ts = ImGui::CalcTextSize(label, end);
    dl->AddText(ImVec2(b.x + 7, p.y + (h - ts.y) * 0.5f), ImGui::GetColorU32(ImGuiCol_Text), label, end);
    ImGui::PopID();
    return pressed;
}

bool RadioButton(const char* label, bool active) { return ImGui::RadioButton(label, active); }
}  // namespace ui

// ------------------------------------------------------------------ viewport gizmo
void drawGizmo(App& app, ImVec2 center, float radius) {
    ImGui::SetNextWindowPos(ImVec2(center.x - radius - 6, center.y - radius - 6));
    ImGui::SetNextWindowSize(ImVec2(radius * 2 + 12, radius * 2 + 12));
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(0, 0));
    ImGui::Begin("##gizmo", nullptr,
                 ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoBackground | ImGuiWindowFlags_NoMove |
                     ImGuiWindowFlags_NoSavedSettings | ImGuiWindowFlags_NoFocusOnAppearing | ImGuiWindowFlags_NoNav);
    ImGui::PopStyleVar();
    ImGui::InvisibleButton("##gizmo_area", ImGui::GetContentRegionAvail());
    bool hovered = ImGui::IsItemHovered();
    bool dragging = ImGui::IsItemActive() && ImGui::IsMouseDragging(ImGuiMouseButton_Left, 2.0f);
    if (dragging) {
        ImVec2 d = ImGui::GetIO().MouseDelta;
        app.camera.orbit(d.x, d.y);
        app.followBlender = false;
    }

    ImDrawList* dl = ImGui::GetWindowDrawList();
    if (hovered || dragging) dl->AddCircleFilled(center, radius + 4, IM_COL32(255, 255, 255, 22), 48);

    glm::vec3 r = app.camera.right(), u = app.camera.up(), f = app.camera.forward();
    if (app.followBlender && app.hasBlenderCamera) {
        glm::mat4 inv = glm::inverse(app.blenderView);
        r = glm::normalize(glm::vec3(inv[0]));
        u = glm::normalize(glm::vec3(inv[1]));
        f = -glm::normalize(glm::vec3(inv[2]));
    }
    struct Axis {
        glm::vec3 dir;
        ImU32 color;
        const char* label;
        int view;
        bool opposite;
    };
    const ImU32 cx = IM_COL32(245, 54, 82, 255), cy = IM_COL32(138, 219, 0, 255), cz = IM_COL32(44, 143, 255, 255);
    Axis axes[6] = {{{1, 0, 0}, cx, "X", 3, false},  {{0, 1, 0}, cy, "Y", 1, true},  {{0, 0, 1}, cz, "Z", 7, false},
                    {{-1, 0, 0}, cx, nullptr, 3, true}, {{0, -1, 0}, cy, nullptr, 1, false}, {{0, 0, -1}, cz, nullptr, 7, true}};
    int order[6] = {0, 1, 2, 3, 4, 5};
    std::sort(order, order + 6, [&](int a, int b) { return glm::dot(axes[a].dir, f) > glm::dot(axes[b].dir, f); });

    float bubble = radius * 0.22f;
    ImVec2 mouse = ImGui::GetIO().MousePos;
    int hit = -1;
    for (int k = 5; k >= 0; k--) {
        const Axis& a = axes[order[k]];
        ImVec2 p(center.x + glm::dot(a.dir, r) * (radius - bubble), center.y - glm::dot(a.dir, u) * (radius - bubble));
        float dx = mouse.x - p.x, dy = mouse.y - p.y;
        if (hovered && dx * dx + dy * dy < bubble * bubble) {
            hit = order[k];
            break;
        }
    }
    for (int k = 0; k < 6; k++) {
        const Axis& a = axes[order[k]];
        ImVec2 p(center.x + glm::dot(a.dir, r) * (radius - bubble), center.y - glm::dot(a.dir, u) * (radius - bubble));
        bool back = glm::dot(a.dir, f) > 0.0f;
        ImU32 col = a.color;
        if (a.label) {
            dl->AddLine(center, p, col, 2.5f);
            dl->AddCircleFilled(p, bubble, col, 24);
            ImVec2 ts = ImGui::CalcTextSize(a.label);
            dl->AddText(ImVec2(p.x - ts.x * 0.5f, p.y - ts.y * 0.5f), IM_COL32(20, 20, 24, 255), a.label);
        } else {
            ImU32 fill = (col & 0x00FFFFFF) | ((back ? 60u : 110u) << 24);
            dl->AddCircleFilled(p, bubble * 0.85f, fill, 24);
            dl->AddCircle(p, bubble * 0.85f, col, 24, 1.5f);
        }
        if (order[k] == hit) dl->AddCircle(p, bubble + 2.0f, IM_COL32(255, 255, 255, 220), 24, 2.0f);
    }
    if (hit >= 0 && ImGui::IsMouseReleased(ImGuiMouseButton_Left) && !ImGui::IsMouseDragPastThreshold(ImGuiMouseButton_Left, 2.0f)) {
        app.camera.axisView(axes[hit].view, axes[hit].opposite);
        app.followBlender = false;
    }
    ImGui::End();
}

// ------------------------------------------------------------------ panels
std::string icon(uint32_t cp) {  // UTF-8 for an icon font code point (Phosphor, see ic::)
    char b[4] = {(char)(0xE0 | (cp >> 12)), (char)(0x80 | ((cp >> 6) & 0x3F)), (char)(0x80 | (cp & 0x3F)), 0};
    return b;
}

// Phosphor icons, Fill weight (assets/fonts/phosphor, MIT license; names as on phosphoricons.com, code points from
// style.css). Solid glyphs, in the spirit of Unreal Engine 5's editor icons.
namespace ic {
constexpr uint32_t Render = 0xe32e /*monitor*/, Camera = 0xe10e, Light = 0xe472 /*sun*/, GI = 0xe2dc /*lightbulb*/,
                   Shadows = 0xe18c /*circle-half*/, Fog = 0xe53c /*cloud-fog*/, Effects = 0xe6b6 /*magic-wand*/,
                   Color = 0xe6c8 /*palette*/, Geometry = 0xec5e /*shapes*/, Scene = 0xe466 /*stack*/,
                   Performance = 0xe628 /*gauge*/, Physics = 0xe5e4 /*atom*/, Robots = 0xe762 /*robot*/,
                   Training = 0xe74e /*brain*/, Hardware = 0xe610 /*cpu*/;
constexpr uint32_t Play = 0xe3d0, Pause = 0xe39e, Step = 0xe5a6 /*skip-forward*/, Stop = 0xe46c, Ultra = 0xe2de /*lightning*/,
                   Close = 0xe4f6 /*x*/, Add = 0xe3d4 /*plus*/, Delete = 0xe4a6 /*trash*/, Refresh = 0xe094 /*arrows-clockwise*/,
                   Arrow = 0xe06c /*arrow-right*/, Import = 0xe20c /*download-simple*/, Connect = 0xeb5a /*plugs-connected*/,
                   Disconnect = 0xeb56 /*plugs*/, Pointer = 0xe1dc /*cursor*/, Move = 0xe0a4 /*arrows-out-cardinal*/,
                   Rotate = 0xe036 /*arrow-clockwise*/, World = 0xe288 /*globe*/, Local = 0xe1da /*cube*/;
constexpr uint32_t Magnet = 0xe680, Eye = 0xe220, EyeSlash = 0xe224, PopOut = 0xe5de /*arrow-square-out*/,
                   Outliner = 0xe67c /*tree-structure*/, Undo = 0xe038 /*arrow-counter-clockwise*/,
                   Search = 0xe30c /*magnifying-glass*/, WorldTab = 0xe28c /*globe-hemisphere-west*/,
                   RigidBody = 0xe724 /*basketball*/, Folder = 0xe24a /*folder*/, Check = 0xe184 /*check-circle*/,
                   Warning = 0xe4e0 /*warning*/;
}  // namespace ic

// Draws an icon centred on `center` by its actual glyph bounds (not the font's advance and line height, which
// leave icons visibly off-centre in square buttons).
ImU32 shade(ImU32 c, float f, float a = 1.0f) {  // the colour lighter (f > 1) or darker (f < 1)
    ImVec4 v = ImGui::ColorConvertU32ToFloat4(c);
    return ImGui::ColorConvertFloat4ToU32(ImVec4(std::min(v.x * f, 1.0f), std::min(v.y * f, 1.0f), std::min(v.z * f, 1.0f), v.w * a));
}

// An object's shape as a small lit solid (centre c, size sz): box, sphere, capsule, cylinder; a gear falls back to
// the font icon. alpha: hidden items are faint.
void shapeGlyph(ImDrawList* dl, ImVec2 c, float sz, ShapeType t, ImU32 base, float alpha = 1.0f) {
    c = ImVec2(std::floor(c.x) + 0.5f, std::floor(c.y) + 0.5f);
    ImU32 light = shade(base, 1.22f, alpha), mid = shade(base, 1.0f, alpha), dark = shade(base, 0.68f, alpha);
    ImU32 edge = IM_COL32(20, 14, 8, (int)(170 * alpha));
    float h = sz * 0.5f;
    switch (t) {
        case ShapeType::Box: {
            ImVec2 T(c.x, c.y - h * 0.92f), R(c.x + h * 0.84f, c.y - h * 0.44f), C(c.x, c.y + h * 0.02f), L(c.x - h * 0.84f, c.y - h * 0.44f);
            ImVec2 B(c.x, c.y + h * 0.96f), RB(c.x + h * 0.84f, c.y + h * 0.5f), LB(c.x - h * 0.84f, c.y + h * 0.5f);
            ImVec2 top[4] = {T, R, C, L}, left[4] = {L, C, B, LB}, right[4] = {C, R, RB, B};
            dl->AddConvexPolyFilled(top, 4, light);
            dl->AddConvexPolyFilled(left, 4, mid);
            dl->AddConvexPolyFilled(right, 4, dark);
            ImVec2 hull[6] = {T, R, RB, B, LB, L};
            dl->AddPolyline(hull, 6, edge, ImDrawFlags_Closed, 1.0f);
            break;
        }
        case ShapeType::Sphere: {
            float r = h * 0.86f;
            dl->AddCircleFilled(c, r, dark, 20);
            dl->AddCircleFilled(ImVec2(c.x - r * 0.12f, c.y - r * 0.12f), r * 0.84f, mid, 20);
            dl->AddCircleFilled(ImVec2(c.x - r * 0.34f, c.y - r * 0.36f), r * 0.34f, light, 12);
            dl->AddCircle(c, r, edge, 20, 1.0f);
            break;
        }
        case ShapeType::Capsule: {
            ImVec2 a(c.x - h * 0.46f, c.y - h * 0.92f), b(c.x + h * 0.46f, c.y + h * 0.92f);
            dl->AddRectFilled(a, b, dark, h * 0.46f);
            dl->AddRectFilled(a, ImVec2(c.x + h * 0.14f, b.y), mid, h * 0.46f, ImDrawFlags_RoundCornersLeft);
            dl->AddRectFilled(ImVec2(a.x + h * 0.16f, a.y + h * 0.3f), ImVec2(a.x + h * 0.38f, b.y - h * 0.3f), light, h * 0.12f);
            dl->AddRect(a, b, edge, h * 0.46f, 0, 1.0f);
            break;
        }
        case ShapeType::Cylinder: {
            float rx = h * 0.78f, ry = h * 0.3f, top = c.y - h * 0.62f, bot = c.y + h * 0.62f;
            dl->AddEllipseFilled(ImVec2(c.x, bot), ImVec2(rx, ry), dark);
            dl->AddRectFilled(ImVec2(c.x - rx, top), ImVec2(c.x + rx, bot), dark);
            dl->AddRectFilled(ImVec2(c.x - rx, top), ImVec2(c.x + rx * 0.1f, bot), mid);
            dl->AddEllipseFilled(ImVec2(c.x, top), ImVec2(rx, ry), light);
            dl->AddEllipse(ImVec2(c.x, top), ImVec2(rx, ry), edge, 0.0f, 0, 1.0f);
            dl->AddLine(ImVec2(c.x - rx, top), ImVec2(c.x - rx, bot), edge);
            dl->AddLine(ImVec2(c.x + rx, top), ImVec2(c.x + rx, bot), edge);
            dl->PathArcTo(ImVec2(c.x, bot), rx, 0.0f, 3.14159f, 12);  // (approximate: the lower rim)
            dl->PathStroke(edge, 0, 1.0f);
            break;
        }
        default: break;
    }
}

// A robot: a small green head with two eyes and an antenna.
void robotGlyph(ImDrawList* dl, ImVec2 c, float sz, ImU32 base, float alpha = 1.0f) {
    c = ImVec2(std::floor(c.x) + 0.5f, std::floor(c.y) + 0.5f);
    float h = sz * 0.5f;
    ImU32 mid = shade(base, 1.0f, alpha), light = shade(base, 1.25f, alpha), eye = IM_COL32(20, 28, 26, (int)(230 * alpha));
    ImVec2 a(c.x - h * 0.82f, c.y - h * 0.42f), b(c.x + h * 0.82f, c.y + h * 0.9f);
    dl->AddLine(ImVec2(c.x, a.y), ImVec2(c.x, c.y - h * 0.86f), mid, 1.2f);
    dl->AddCircleFilled(ImVec2(c.x, c.y - h * 0.9f), h * 0.16f, light, 8);
    dl->AddRectFilled(a, b, mid, h * 0.3f);
    dl->AddRectFilled(a, ImVec2(b.x, a.y + h * 0.32f), light, h * 0.3f, ImDrawFlags_RoundCornersTop);
    dl->AddCircleFilled(ImVec2(c.x - h * 0.36f, c.y + h * 0.22f), h * 0.17f, eye, 8);
    dl->AddCircleFilled(ImVec2(c.x + h * 0.36f, c.y + h * 0.22f), h * 0.17f, eye, 8);
    dl->AddRect(a, b, IM_COL32(8, 30, 24, (int)(170 * alpha)), h * 0.3f, 0, 1.0f);
}

// Blender's eye toggle: an open almond with a pupil, or a closed lid with lashes.
void eyeGlyph(ImDrawList* dl, ImVec2 c, float sz, bool open, ImU32 col) {
    c = ImVec2(std::floor(c.x) + 0.5f, std::floor(c.y) + 0.5f);
    float w = sz * 0.5f, t = std::max(1.2f, sz * 0.085f);
    if (open) {
        dl->PathArcTo(ImVec2(c.x, c.y + w * 0.95f), w * 1.37f, -2.33f, -0.81f, 12);
        dl->PathArcTo(ImVec2(c.x, c.y - w * 0.95f), w * 1.37f, 0.81f, 2.33f, 12);
        dl->PathStroke(col, ImDrawFlags_Closed, t);
        dl->AddCircleFilled(c, w * 0.36f, col, 12);
    } else {
        dl->PathArcTo(ImVec2(c.x, c.y - w * 1.0f), w * 1.37f, 0.81f, 2.33f, 12);
        dl->PathStroke(col, 0, t);
        for (int k = -1; k <= 1; k++) {
            float x = c.x + k * w * 0.52f, y = c.y + w * 0.3f + (k == 0 ? w * 0.08f : 0.0f);
            dl->AddLine(ImVec2(x, y), ImVec2(x + k * w * 0.18f, y + w * 0.32f), col, t * 0.85f);
        }
    }
}

uint32_t shapeIcon(ShapeType s) {  // Phosphor: cube, sphere, pill (capsule), cylinder, gear
    switch (s) {
        case ShapeType::Sphere: return 0xee66;
        case ShapeType::Capsule: return 0xe700;
        case ShapeType::Cylinder: return 0xe8fc;
        case ShapeType::Gear: return 0xe270;
        default: return 0xe1da;
    }
}

void drawIcon(ImDrawList* dl, ImVec2 center, uint32_t cp, ImU32 col, float size = 0.0f) {
    ImFont* f = ImGui::GetFont();
    if (size <= 0.0f) size = ImGui::GetFontSize() * 1.06f;
    if (cp == ic::Close || cp == ic::Add) {  // (Phosphor's Fill weight boxes these two: plain strokes read better)
        float r = size * 0.30f, t = std::max(1.5f, size * 0.10f);
        if (cp == ic::Close) {
            dl->AddLine(ImVec2(center.x - r, center.y - r), ImVec2(center.x + r, center.y + r), col, t);
            dl->AddLine(ImVec2(center.x - r, center.y + r), ImVec2(center.x + r, center.y - r), col, t);
        } else {
            dl->AddLine(ImVec2(center.x - r * 1.15f, center.y), ImVec2(center.x + r * 1.15f, center.y), col, t);
            dl->AddLine(ImVec2(center.x, center.y - r * 1.15f), ImVec2(center.x, center.y + r * 1.15f), col, t);
        }
        return;
    }
    ImFontBaked* baked = f->GetFontBaked(size);
    const ImFontGlyph* g = baked ? baked->FindGlyph((ImWchar)cp) : nullptr;
    std::string t = icon(cp);
    if (!g) {
        ImVec2 ts = ImGui::CalcTextSize(t.c_str());
        dl->AddText(f, size, ImVec2(center.x - ts.x * 0.5f, center.y - ts.y * 0.5f), col, t.c_str());
        return;
    }
    ImVec2 pos(std::floor(center.x - (g->X0 + g->X1) * 0.5f + 0.5f), std::floor(center.y - (g->Y0 + g->Y1) * 0.5f + 0.5f));
    dl->AddText(f, size, pos, col, t.c_str());
}

// Square (or given size) button showing only an icon, centred.
bool iconButton(const char* id, uint32_t cp, ImVec2 size = ImVec2(0, 0), const char* tip = nullptr, bool flat = false) {
    if (size.x <= 0.0f) size.x = ImGui::GetFrameHeight();
    if (size.y <= 0.0f) size.y = ImGui::GetFrameHeight();
    ImVec2 p = ImGui::GetCursorScreenPos();
    bool pressed = ImGui::InvisibleButton(id, size);
    bool hov = ImGui::IsItemHovered(), held = ImGui::IsItemActive();
    bool disabled = (ImGui::GetItemFlags() & ImGuiItemFlags_Disabled) != 0;
    ImDrawList* dl = ImGui::GetWindowDrawList();
    ImGuiCol bg = held ? ImGuiCol_ButtonActive : hov ? ImGuiCol_ButtonHovered : ImGuiCol_Button;
    if (!flat || hov || held) dl->AddRectFilled(p, ImVec2(p.x + size.x, p.y + size.y), ImGui::GetColorU32(bg), ImGui::GetStyle().FrameRounding);
    ImVec4 tc = ImGui::GetStyleColorVec4(ImGuiCol_Text);
    if (flat && !hov) tc = ImVec4(0.64f, 0.64f, 0.64f, 1.0f);
    if (disabled) tc.w *= ImGui::GetStyle().DisabledAlpha;
    drawIcon(dl, ImVec2(p.x + size.x * 0.5f, p.y + size.y * 0.5f), cp, ImGui::GetColorU32(tc));
    if (tip && ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled)) ImGui::SetTooltip("%s", tip);
    return pressed;
}

// Properties tabs, grouped like Blender's Properties editor: the scene (how it looks, then what it is), the
// selection (only while something is selected: its object, physics and robot settings), then the tools.
enum Category { CAT_RENDER, CAT_VIEW, CAT_WORLD, CAT_LIGHTING, CAT_COLOR, CAT_SCENE, CAT_SIM,
                CAT_OBJECT, CAT_PHYSICS, CAT_ROBOT, CAT_TRAIN, CAT_HW, CAT_COUNT };
struct CategoryInfo {
    uint32_t icon;
    const char* name;
};
const CategoryInfo kCategories[CAT_COUNT] = {
    {ic::Render, "Render"},     {ic::Camera, "View"},          {ic::WorldTab, "World"},   {ic::GI, "Lighting"},
    {ic::Color, "Color"},       {ic::Scene, "Scene"},          {ic::Physics, "Simulation"},
    {ic::Local, "Object"},      {ic::RigidBody, "Physics"},    {ic::Robots, "Robot"},
    {ic::Training, "Training"}, {ic::Hardware, "Hardware"}};
int g_category = CAT_RENDER;
bool isSelectionTab(int cat) { return cat == CAT_OBJECT || cat == CAT_PHYSICS || cat == CAT_ROBOT; }
bool startsGroup(int cat) { return cat == CAT_SCENE || cat == CAT_OBJECT || cat == CAT_TRAIN; }

// A read-only property row: muted label on the left, the value text in the field column.
void infoRow(const char* label, const char* fmt, ...) {
    char buf[256];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(buf, sizeof(buf), fmt, ap);
    va_end(ap);
    float lw = ui::labelWidth();
    ImVec2 p = ImGui::GetCursorScreenPos();
    ImVec2 ts = ImGui::CalcTextSize(label);
    ImDrawList* dl = ImGui::GetWindowDrawList();
    float y = p.y + (ImGui::GetFrameHeight() - ts.y) * 0.5f;
    dl->AddText(ImVec2(std::max(p.x, p.x + lw - 10 - ts.x), y), ImGui::GetColorU32(ImGuiCol_TextDisabled), label);
    dl->AddText(ImVec2(p.x + lw, y), ImGui::GetColorU32(ImGuiCol_Text), buf);
    ImGui::Dummy(ImVec2(ImGui::GetContentRegionAvail().x, ImGui::GetFrameHeight()));
}

// A short note under the controls of a card (wrapped, muted).
void note(const char* text) {
    ImGui::PushStyleColor(ImGuiCol_Text, ImGui::GetStyleColorVec4(ImGuiCol_TextDisabled));
    ImGui::TextWrapped("%s", text);
    ImGui::PopStyleColor();
}

// ---- scene tabs

void renderPage(App& app) {
    RenderSettings& rs = app.settings;
    sectionLabel("Quality");
    const char* presets[] = {"Low", "Medium", "High", "Epic"};
    static int preset = PRESET_HIGH;
    int before = preset;
    segmented(presets, 4, &preset);
    if (preset != before) {
        applyQualityPreset(app, preset);
        app.toast(std::string("Quality: ") + presets[preset]);
    }
    helpMarker("Sets every render setting at once (lighting, shadows, effects); change single settings afterwards.");
    if (ui::Checkbox("Cheap rendering", &app.perfMode)) app.renderer.resetHistory();
    helpMarker("Drops every expensive effect (GI, reflections, soft and local shadows, AO, fog, bloom; half resolution) "
               "while simulating heavy scenes. Physics is not affected. Your settings come back when it is off.");

    sectionLabel("Anti-aliasing");
    ui::Checkbox("Temporal anti-aliasing", &rs.taa);
    ImGui::BeginDisabled(!rs.taa);
    const char* ups[] = {"Native", "Quality (1.5x)", "Balanced (1.7x)", "Performance (2x)", "Ultra Performance (3x)"};
    int um = (int)rs.upscaleMode;
    if (ui::Combo("Upscaling", &um, ups, IM_ARRAYSIZE(ups))) rs.upscaleMode = (uint32_t)um;
    helpMarker("Temporal upscaling (FSR 2-style): the scene is rendered at a lower resolution and rebuilt at full "
               "resolution from the jittered samples of several frames. Big speed-up; Quality is close to native.");
    ImGui::EndDisabled();
    if (rs.taa && rs.upscaleMode > 0) infoRow("Internal", "%u x %u", app.renderer.renderExtent.width, app.renderer.renderExtent.height);
    ui::SliderFloat("Sharpen", &rs.sharpen, 0.0f, 1.0f, "%.2f", 0);

    sectionLabel("Geometry");
    ui::Checkbox("Cluster LOD", &rs.lod);
    helpMarker("Nanite-style: far geometry automatically uses coarser clusters, the error kept under the pixel threshold.");
    ImGui::BeginDisabled(!rs.lod);
    ui::SliderFloat("Max error", &rs.lodPixels, 0.25f, 8.0f, "%.2f px", ImGuiSliderFlags_Logarithmic);
    ImGui::EndDisabled();
    ui::Checkbox("Occlusion culling", &rs.occlusionCulling);
    helpMarker("Hi-Z: clusters hidden behind others are not drawn.");
    infoRow("Scene", "%.2f M triangles, %.2f M clusters", app.scene.totalTriangles() / 1e6, app.scene.totalClusters() / 1e6);

    sectionLabel("Display");
    const char* pm[] = {"Mailbox", "V-Sync", "Uncapped"};
    int cur = app.opt.present == VK_PRESENT_MODE_FIFO_KHR ? 1 : app.opt.present == VK_PRESENT_MODE_IMMEDIATE_KHR ? 2 : 0;
    int was = cur;
    ui::row("Present", [&](const char*) {
        segmented(pm, 3, &cur);
        return false;
    });
    helpMarker("Mailbox: smooth and low latency. V-Sync: capped at the monitor's refresh rate (less power). Uncapped: as "
               "fast as possible (may tear).");
    if (cur != was) {
        const VkPresentModeKHR modes[] = {VK_PRESENT_MODE_MAILBOX_KHR, VK_PRESENT_MODE_FIFO_KHR, VK_PRESENT_MODE_IMMEDIATE_KHR};
        app.opt.present = modes[cur];
        app.swapchainDirty = true;
    }
    const char* modes[] = {"Lit", "Meshlets", "Normals", "Base Color", "Ambient Occlusion", "Shadows", "Lighting Only",
                           "Shadow Cascades", "LOD Levels", "Indirect Light (GI)", "GI Voxels"};
    int mode = (int)rs.debugMode;
    if (ui::Combo("View mode", &mode, modes, IM_ARRAYSIZE(modes))) {
        rs.debugMode = (uint32_t)mode;
        app.renderer.resetHistory();
    }
    helpMarker("What the viewport shows: the final image (Lit) or one ingredient of it, to check normals, shadows, LODs...");

    sectionLabel("Statistics", false);
    infoRow("Frame", "%.2f ms GPU   %.0f fps", app.renderer.gpuMs, app.fps);
    for (uint32_t i = 0; i < Renderer::kTimers - 1; i++) {
        float ms = app.renderer.passMs[i];
        char buf[32];
        snprintf(buf, sizeof(buf), "%.2f ms", ms);
        ui::row(Renderer::kTimerNames[i], [&](const char*) {
            ImGui::PushStyleColor(ImGuiCol_PlotHistogram, kAccent);
            ImGui::ProgressBar(std::min(ms / std::max(app.renderer.gpuMs, 0.01f), 1.0f), ImVec2(-FLT_MIN, 0), buf);
            ImGui::PopStyleColor();
            return false;
        });
    }
    ui::Checkbox("Freeze culling", &rs.freezeCulling);
    helpMarker("Keeps the current culling result; fly around to see what is not drawn.");
}

void viewPage(App& app) {
    RenderSettings& rs = app.settings;
    sectionLabel("Lens");
    const char* proj[] = {"Perspective", "Orthographic"};
    int pj = app.camera.ortho ? 1 : 0;
    ui::row("Projection", [&](const char*) {
        segmented(proj, 2, &pj);
        return false;
    });
    app.camera.ortho = pj == 1;
    sliderDeg("Field of view", &app.camera.fovY, 10.0f, 120.0f);
    if (app.bridge.connected()) {
        if (ui::Checkbox("Follow Blender camera", &app.followBlender)) app.renderer.resetHistory();
        helpMarker("Mirror Blender's 3D viewport (or scene camera). Navigating here turns it off; Numpad 0 turns it back on.");
    }

    sectionLabel("Depth of field");
    bool blenderDof = rs.dofFromBlender && app.followBlender && app.hasBlenderCamera && app.blenderHasDof;
    ui::Checkbox("Enabled##dof", &rs.dof);
    ImGui::BeginDisabled(!rs.dof);
    if (app.bridge.connected()) {
        ui::Checkbox("Use Blender camera", &rs.dofFromBlender);
        helpMarker("When you look through a Blender camera that has Depth of Field enabled, its focus distance, f-stop and lens are used.");
        if (blenderDof) infoRow("Blender", "f/%.1f, focus %.2f m", app.blenderDof[1], app.blenderDof[0]);
    }
    ImGui::BeginDisabled(blenderDof);
    ui::Checkbox("Auto focus", &rs.dofAutoFocus);
    helpMarker("Focus on whatever is in the middle of the screen.");
    ImGui::BeginDisabled(rs.dofAutoFocus);
    ui::SliderFloat("Focus distance", &rs.dofFocusDistance, 0.1f, 500.0f, "%.2f m", ImGuiSliderFlags_Logarithmic);
    ImGui::EndDisabled();
    ui::SliderFloat("F-stop", &rs.dofFStop, 0.7f, 22.0f, "f/%.1f", ImGuiSliderFlags_Logarithmic);
    ImGui::EndDisabled();
    ui::SliderFloat("Max blur", &rs.dofMaxRadius, 4.0f, 48.0f, "%.0f px");
    ImGui::EndDisabled();

    sectionLabel("Motion blur");
    ui::Checkbox("Enabled##mb", &rs.motionBlur);
    ImGui::BeginDisabled(!rs.motionBlur);
    ui::SliderFloat("Shutter", &rs.motionBlurShutter, 0.05f, 1.0f, "%.2f frames");
    helpMarker("0.5 = 180 degree shutter (film look).");
    ImGui::EndDisabled();

}

void worldPage(App& app) {
    RenderSettings& rs = app.settings;
    bool blenderLit = app.bridge.connected() && app.blenderHasLighting;
    sectionLabel("Sun");
    if (blenderLit) ui::Checkbox("Use Blender lights & world", &app.useBlenderLighting);
    bool manual = !(blenderLit && app.useBlenderLighting);
    ImGui::BeginDisabled(!manual);
    ui::SliderFloat("Azimuth", &app.sunAzimuth, -180.0f, 180.0f, "%.0f°");
    ui::SliderFloat("Elevation", &app.sunElevation, -10.0f, 90.0f, "%.1f°");
    ui::SliderFloat("Strength", &app.sunStrength, 0.0f, 20.0f, "%.2f");
    ui::ColorEdit3("Color", &app.sunColor.x, ImGuiColorEditFlags_Float);
    ui::SliderFloat("Angle", &app.sunAngleDeg, 0.0f, 20.0f, "%.2f°");
    helpMarker("Apparent size of the sun (Blender's Sun Angle): larger = softer shadows. The real sun is 0.53°.");
    ImGui::EndDisabled();
    if (blenderLit && app.useBlenderLighting) {
        infoRow("From Blender", "%zu lights, %zu fog volumes", app.blenderLighting.lights.size(), app.blenderLighting.fogs.size());
        ui::Checkbox("Emissive surfaces as lights", &rs.emitterLights);
        helpMarker("Bright, flat emissive surfaces (light panels, strips) are shaded as exact rectangle lights (LTC) "
                   "with soft shadows instead of through the GI: no noise, no leaks. Costs more with many of them.");
        if (!app.emitterLights.empty()) infoRow("Emissive", "%zu rectangles", app.emitterLights.size());
    }

    sectionLabel("Sky");
    if (blenderLit && app.useBlenderLighting) {
        ui::Checkbox("Override Blender world", &rs.overrideBlenderWorld);
        helpMarker("Use the procedural sky instead of Blender's world colour / HDRI.");
    }
    ui::Checkbox("Procedural sky", &rs.proceduralSky);
    helpMarker("Physically based atmosphere (Rayleigh + Mie scattering) that follows the sun.");
    if (rs.proceduralSky) ui::SliderFloat("Sky strength", &rs.skyIntensity, 0.0f, 4.0f, "%.2f");
    else if (manual) ui::ColorEdit3("World color", &app.worldColor.x, ImGuiColorEditFlags_Float | ImGuiColorEditFlags_HDR);
    ui::SliderFloat("Ambient light", &rs.iblIntensity, 0.0f, 4.0f, "%.2f");
    helpMarker("How much the sky lights the scene (image-based lighting).");
    if (app.currentLighting().hdriTexture >= 0) infoRow("World", "Blender HDRI");

    sectionLabel("Fog");
    ui::Checkbox("Volumetric fog", &rs.fog);
    helpMarker("Froxel fog lit by the sun, all lights and GI, with shadows (light beams). Uses Blender Principled Volume "
               "boxes or the fog below.");
    ImGui::BeginDisabled(!rs.fog);
    ui::SliderFloat("Density scale", &rs.fogDensityScale, 0.0f, 5.0f, "%.2f");
    ui::SliderFloat("Distance", &rs.fogDistance, 20.0f, 2000.0f, "%.0f m", ImGuiSliderFlags_Logarithmic);
    ui::Checkbox("Uniform fog", &rs.manualFog);
    helpMarker("Fog everywhere (not only inside Blender's volume boxes), of this density and colour.");
    ImGui::BeginDisabled(!rs.manualFog);
    ui::SliderFloat("Density", &rs.manualFogDensity, 0.0001f, 0.2f, "%.4f", ImGuiSliderFlags_Logarithmic);
    ui::ColorEdit3("Color##fog", &rs.manualFogColor.x, ImGuiColorEditFlags_Float);
    ImGui::EndDisabled();
    ImGui::EndDisabled();
}

void lightingPage(App& app) {
    RenderSettings& rs = app.settings;
    sectionLabel("Global illumination");
    ui::Checkbox("Bounce light", &rs.gi);
    helpMarker("Voxel GI: light bounces between surfaces (colour bleeding) and enclosed areas get darker. No noise, no flicker.");
    ImGui::BeginDisabled(!rs.gi && !rs.giSpecular);
    ui::SliderFloat("Intensity", &rs.giIntensity, 0.0f, 4.0f, "%.2f");
    ui::Checkbox("Screen traces", &rs.screenGI);
    helpMarker("Lumen-style: GI rays first trace the screen (exact contact bounce and occlusion, no light through "
               "walls you can see), then continue in the voxel volume. Needs TAA.");
    ui::Checkbox("Multi-bounce", &rs.giMultiBounce);
    helpMarker("Bounced light lights the scene again (infinite bounces, built up over a few frames). Brighter, more natural interiors.");
    ui::SliderFloat("Coverage", &rs.giRange, 32.0f, 2048.0f, "%.0f m", ImGuiSliderFlags_Logarithmic);
    helpMarker("Size of the largest of the 4 nested GI volumes around the camera. The finest one is 1/8 of it: smaller "
               "coverage = finer detail near you.");
    infoRow("Finest voxel", "%.0f cm", rs.giRange / 8.0f / 128.0f * 100.0f);
    ImGui::EndDisabled();

    sectionLabel("Reflections");
    ui::Checkbox("Glossy reflections", &rs.giSpecular);
    helpMarker("Shiny surfaces reflect the scene (from the GI volume).");
    ui::Checkbox("Traced reflections", &rs.ssr);
    helpMarker("Lumen-style reflections: rays sampled from each surface's roughness (GGX), traced on screen, then in "
               "the voxel scene, then the sky; shared between pixels and accumulated over frames. Needs TAA.");
    ImGui::BeginDisabled(!rs.ssr);
    ui::SliderFloat("Max roughness", &rs.ssrMaxRoughness, 0.05f, 1.0f, "%.2f");
    helpMarker("Surfaces rougher than this use a cheaper blurred voxel reflection (Unreal Lumen default: 0.4).");
    ImGui::EndDisabled();

    sectionLabel("Ambient occlusion");
    ui::Checkbox("Enabled##ao", &rs.ao);
    ImGui::BeginDisabled(!rs.ao);
    ui::SliderFloat("Radius", &rs.aoRadius, 0.05f, 5.0f, "%.2f m", ImGuiSliderFlags_Logarithmic);
    ui::SliderFloat("Strength", &rs.aoStrength, 0.0f, 3.0f, "%.2f");
    ImGui::EndDisabled();

    sectionLabel("Shadows");
    ui::Checkbox("Sun shadows", &rs.shadows);
    ImGui::BeginDisabled(!rs.shadows);
    const char* res[] = {"1024", "2048", "4096"};
    int ri = rs.shadowResolution >= 4096 ? 2 : rs.shadowResolution >= 2048 ? 1 : 0;
    ui::row("Resolution", [&](const char*) {
        segmented(res, 3, &ri);
        return false;
    });
    rs.shadowResolution = 1024u << ri;
    ui::SliderFloat("Distance", &rs.shadowDistance, 10.0f, 1000.0f, "%.0f m", ImGuiSliderFlags_Logarithmic);
    ui::SliderFloat("Softness", &rs.shadowSoftness, 0.5f, 4.0f, "%.2f");
    helpMarker("Minimum blur of shadow edges (anti-aliasing). The real penumbra comes from the light size.");
    ImGui::EndDisabled();
    ui::Checkbox("Light shadows", &rs.localShadows);
    helpMarker("Point, spot and area lights cast shadows.");
    ui::Checkbox("Soft shadows", &rs.softShadows);
    helpMarker("Contact-hardening penumbrae sized by the light: Blender's Sun Angle and each light's Radius / Size. "
               "Sharp where objects touch, softer further away (like Unreal's shadow-map ray tracing).");
    ui::Checkbox("Contact shadows", &rs.contactShadows);
    helpMarker("Short screen-space rays towards each light add the fine contact detail shadow maps cannot resolve.");

    sectionLabel("Shadow bias", false);
    ui::SliderFloat("Normal bias", &rs.shadowBias, 0.0f, 4.0f, "%.2f");
    ui::SliderFloat("Slope bias", &rs.shadowSlopeBias, 0.0f, 6.0f, "%.2f");
    ui::SliderFloat("Cascade split", &rs.cascadeLambda, 0.0f, 1.0f, "%.2f");
    helpMarker("How the sun's shadow cascades share the distance: 0 = even, 1 = more detail near the camera.");
    ui::Checkbox("Cull back faces", &rs.shadowSingleSided);
    helpMarker("Faster. Correct for closed meshes; turn off if thin open surfaces let light through.");
    ui::Checkbox("Cache far cascades", &rs.shadowCache);
}

void colorPage(App& app) {
    RenderSettings& rs = app.settings;
    bool blender = app.blenderHasView && app.bridge.connected();
    sectionLabel("Exposure");
    ui::Checkbox("Auto exposure", &rs.autoExposure);
    helpMarker("Eye adaptation: the exposure follows the scene's brightness.");
    if (rs.autoExposure) {
        ui::SliderFloat("Compensation", &rs.exposureCompensation, -5.0f, 5.0f, "%+.2f EV");
        ui::SliderFloat("Min EV", &rs.aeMinEV, -12.0f, 0.0f, "%.1f");
        ui::SliderFloat("Max EV", &rs.aeMaxEV, 0.0f, 16.0f, "%.1f");
        ui::SliderFloat("Adapt to bright", &rs.aeSpeedUp, 0.2f, 10.0f, "%.1f");
        ui::SliderFloat("Adapt to dark", &rs.aeSpeedDown, 0.2f, 10.0f, "%.1f");
        infoRow("Current", "%+.2f EV", app.renderer.currentEV);
    }
    ImGui::BeginDisabled(rs.useBlenderColor && blender);
    ui::SliderFloat("Exposure", &rs.exposure, -10.0f, 10.0f, "%+.2f EV");
    ImGui::EndDisabled();

    sectionLabel("Color management");
    if (blender) ui::Checkbox("Use Blender's", &rs.useBlenderColor);
    ImGui::BeginDisabled(blender && rs.useBlenderColor);
    const char* vts[] = {"AgX", "Filmic", "Standard", "Khronos PBR Neutral"};
    int vt = (int)rs.viewTransform;
    if (ui::Combo("View transform", &vt, vts, 4)) rs.viewTransform = (uint32_t)vt;
    const char* looks[] = {"None", "Punchy", "Golden", "Greyscale", "Very High Contrast", "High Contrast",
                           "Medium High Contrast", "Medium Low Contrast", "Low Contrast", "Very Low Contrast"};
    int lk = (int)rs.look;
    ImGui::BeginDisabled(rs.viewTransform != 0);
    if (ui::Combo("Look", &lk, looks, IM_ARRAYSIZE(looks))) rs.look = (uint32_t)lk;
    ImGui::EndDisabled();
    ImGui::EndDisabled();
    ui::SliderFloat("Temperature", &rs.temperature, -100.0f, 100.0f, "%.0f");
    ui::SliderFloat("Tint", &rs.tint, -100.0f, 100.0f, "%.0f");

    sectionLabel("Grading", false);
    ui::SliderFloat("Contrast", &rs.contrast, 0.5f, 2.0f, "%.2f");
    ui::SliderFloat("Saturation", &rs.saturation, 0.0f, 2.0f, "%.2f");
    ui::ColorEdit3("Lift", &rs.lift.x, ImGuiColorEditFlags_Float);
    ui::SliderFloat("Lift amount", &rs.lift.w, -0.2f, 0.2f, "%.3f");
    ui::ColorEdit3("Gamma", &rs.gammaGrade.x, ImGuiColorEditFlags_Float);
    ui::SliderFloat("Gamma amount", &rs.gammaGrade.w, 0.5f, 2.0f, "%.2f");
    ui::ColorEdit3("Gain", &rs.gain.x, ImGuiColorEditFlags_Float);
    ui::SliderFloat("Gain amount", &rs.gain.w, 0.5f, 2.0f, "%.2f");
    if (ImGui::Button("Reset grading", ImVec2(-FLT_MIN, 0))) {
        RenderSettings d;
        rs.temperature = d.temperature, rs.tint = d.tint, rs.contrast = d.contrast, rs.saturation = d.saturation;
        rs.lift = d.lift, rs.gammaGrade = d.gammaGrade, rs.gain = d.gain;
    }

    sectionLabel("Bloom");
    ui::Checkbox("Enabled##bloom", &rs.bloom);
    ImGui::BeginDisabled(!rs.bloom);
    ui::SliderFloat("Intensity", &rs.bloomIntensity, 0.0f, 0.4f, "%.3f");
    ui::ColorEdit3("Tint", &rs.bloomTint.x, ImGuiColorEditFlags_Float | ImGuiColorEditFlags_HDR);
    ui::SliderFloat("Lens dirt", &rs.lensDirt, 0.0f, 4.0f, "%.2f");
    ImGui::EndDisabled();

    sectionLabel("Lens effects", false);
    ui::SliderFloat("Vignette", &rs.vignette, 0.0f, 1.0f, "%.2f");
    ui::SliderFloat("Chromatic aberration", &rs.chromaticAberration, 0.0f, 2.0f, "%.2f");
    ui::SliderFloat("Film grain", &rs.filmGrain, 0.0f, 1.0f, "%.2f");
    helpMarker("Animated grain is intentional noise; leave at 0 for a perfectly stable image.");
}

void scenePage(App& app) {
    bool conn = app.bridge.connected();
    sectionLabel("Contents");
    PhysicsWorld& w = app.physics;
    infoRow("Objects", "%zu", w.objects().size());
    infoRow("Robots", "%zu", w.robots().size());
    infoRow("Meshes", "%zu (%zu instances)", app.scene.meshCount(), app.scene.instanceCount());
    infoRow("Triangles", "%.2f M", app.scene.totalTriangles() / 1e6);
    infoRow("Textures", "%zu (%.0f MB)", app.textures.count(), app.textures.bytes() / 1048576.0);
    if (app.scene.pendingBuilds() > 0) infoRow("Building", "%d meshes...", app.scene.pendingBuilds());

    sectionLabel("Blender link");
    {
        ImVec2 p = ImGui::GetCursorScreenPos();
        float h = ImGui::GetFrameHeight(), lw = ui::labelWidth(), r = ImGui::GetFontSize() * 0.26f;
        ImVec2 ts = ImGui::CalcTextSize("Status");
        ImDrawList* dl = ImGui::GetWindowDrawList();
        dl->AddText(ImVec2(p.x + lw - 10 - ts.x, p.y + (h - ts.y) * 0.5f), ImGui::GetColorU32(ImGuiCol_TextDisabled), "Status");
        dl->AddCircleFilled(ImVec2(p.x + lw + r, p.y + h * 0.5f), r, conn ? IM_COL32(80, 220, 120, 255) : IM_COL32(120, 125, 135, 255));
        char s[96];
        if (conn) snprintf(s, sizeof(s), "Connected (%.1f MB received)", app.bridge.bytesReceived() / 1e6);
        else snprintf(s, sizeof(s), "Not connected (port %u)", app.opt.port);
        dl->AddText(ImVec2(p.x + lw + r * 2 + 8, p.y + (h - ts.y) * 0.5f), ImGui::GetColorU32(ImGuiCol_Text), s);
        ImGui::Dummy(ImVec2(ImGui::GetContentRegionAvail().x, h));
    }
    if (conn && app.addonProtocol < kBridgeProtocol) {
        ImGui::PushStyleColor(ImGuiCol_Text, ImVec4(1.0f, 0.35f, 0.3f, 1.0f));
        ImGui::TextWrapped("Blender is running an outdated Electro add-on (protocol %u, need %u). Install the latest "
                           "add-on and restart Blender.", app.addonProtocol, kBridgeProtocol);
        ImGui::PopStyleColor();
    }
    if (conn) {
        if (ui::Checkbox("Follow Blender camera", &app.followBlender)) app.renderer.resetHistory();
        if (app.blenderHasLighting) ui::Checkbox("Use Blender lights & world", &app.useBlenderLighting);
        if (app.blenderHasView) ui::Checkbox("Use Blender color management", &app.settings.useBlenderColor);
    } else {
        note("Optional: install the Electro add-on in Blender (Help > Blender add-on folder) to render and simulate a "
             "Blender scene here live.");
    }
}

// ------------------------------------------------------------------ physics
// Snapping options (the magnet's menu in the viewport header, Edit > Snapping).
void snapMenuItems(App& app) {
    editor::State& e = app.editor;
    ImGui::MenuItem("Snap to grid", nullptr, &e.snap);
    ImGui::Separator();
    ImGui::TextDisabled("Grid");
    const float moves[] = {0.05f, 0.1f, 0.25f, 0.5f, 1.0f};
    for (float m : moves) {
        char b[32];
        snprintf(b, sizeof(b), "%g m", m);
        if (ImGui::MenuItem(b, nullptr, e.snapMove == m)) e.snapMove = m;
    }
    ImGui::Separator();
    ImGui::TextDisabled("Rotation");
    const float rots[] = {5.0f, 10.0f, 15.0f, 45.0f, 90.0f};
    for (float r : rots) {
        char b[32];
        snprintf(b, sizeof(b), "%g°", r);
        if (ImGui::MenuItem(b, nullptr, e.snapRotDeg == r)) e.snapRotDeg = r;
    }
}

void simButtons(App& app, bool compact) {
    PhysicsWorld& w = app.physics;
    SimState st = w.state();
    if (compact) {  // toolbar in the menu bar: flat icon buttons in a pill
        float bh = ImGui::GetWindowHeight(), bw2 = bh * 1.3f;
        ImVec2 p(ImGui::GetCursorScreenPos().x, ImGui::GetWindowPos().y);
        ImDrawList* dl = ImGui::GetWindowDrawList();
        dl->AddRectFilled(ImVec2(p.x, p.y + 3), ImVec2(p.x + bw2 * 5, p.y + bh - 3), IM_COL32(255, 255, 255, 12), bh);
        bool ultra = app.perfMode;
        struct B { uint32_t ic; const char* tip; bool on; ImVec4 col; int action; } bs[5] = {
            {ic::Play, "Play from this view (P)   ·   Shift+P: play in first person", st == SimState::Playing || app.replayDir > 0,
             ImVec4(0.40f, 0.90f, 0.55f, 1), 0},
            {ic::Pause, "Pause (P)", st == SimState::Paused, ImVec4(1.0f, 0.78f, 0.30f, 1), 1},
            {ic::Step, "Step one frame", false, ImVec4(), 2},
            {ic::Stop, "Stop and reset (Esc)", false, ImVec4(), 3},
            {ic::Ultra, "Ultra performance: cheap rendering (no GI, reflections, soft shadows, AO, fog; half resolution). "
                        "Physics stays real time", ultra,
             ImVec4(1.0f, 0.82f, 0.25f, 1), 4}};
        for (int i = 0; i < 5; i++) {
            ImGui::PushID(i);
            ImVec2 a(p.x + bw2 * i, p.y);
            ImGui::SetCursorScreenPos(a);
            bool pressed = ImGui::InvisibleButton("##tb", ImVec2(bw2, bh));
            bool hov = ImGui::IsItemHovered();
            if (bs[i].on) dl->AddRectFilled(ImVec2(a.x + 2, a.y + 5), ImVec2(a.x + bw2 - 2, a.y + bh - 5), col32(bs[i].col, 0.18f), bh);
            else if (hov) dl->AddRectFilled(ImVec2(a.x + 2, a.y + 5), ImVec2(a.x + bw2 - 2, a.y + bh - 5), IM_COL32(255, 255, 255, 18), bh);
            ImVec4 tc = bs[i].on ? bs[i].col : hov ? ImVec4(1, 1, 1, 1) : ImVec4(0.76f, 0.76f, 0.76f, 1);
            drawIcon(dl, ImVec2(a.x + bw2 * 0.5f, a.y + bh * 0.5f), bs[i].ic, col32(tc));
            if (hov) ImGui::SetTooltip("%s", bs[i].tip);
            if (pressed) {
                if (bs[i].action == 0) physapp::play(app);
                else if (bs[i].action == 1) physapp::pause(app);
                else if (bs[i].action == 2) physapp::stepFrame(app);
                else if (bs[i].action == 3) physapp::stop(app);
                else {
                    app.perfMode = !ultra;
                    app.renderer.resetHistory();
                    app.toast(!ultra ? "Ultra performance on (cheap rendering)" : "Ultra performance off");
                }
            }
            ImGui::PopID();
        }
        ImGui::SetCursorScreenPos(ImVec2(p.x + bw2 * 5 + 8, ImGui::GetCursorScreenPos().y));
        return;
    }
    ImVec2 sz = compact ? ImVec2(ImGui::GetFrameHeight() * 1.35f, ImGui::GetFrameHeight() - 4)
                        : ImVec2((ImGui::GetContentRegionAvail().x - ImGui::GetStyle().ItemSpacing.x * 3) / 4, ImGui::GetFrameHeight() * 1.15f);
    auto button = [&](uint32_t ic, const char* label, const char* tip, bool on, ImVec4 col) {
        std::string t = icon(ic) + (compact ? std::string("##") + label : std::string(" ") + label);
        if (on) ImGui::PushStyleColor(ImGuiCol_Button, col);
        bool r = ImGui::Button(t.c_str(), sz);
        if (on) ImGui::PopStyleColor();
        if (ImGui::IsItemHovered()) ImGui::SetTooltip("%s", tip);
        return r;
    };
    if (button(ic::Play, "Play", "Play the physics simulation from this view (P)", st == SimState::Playing, ImVec4(0.18f, 0.55f, 0.30f, 1)))
        physapp::play(app);
    ImGui::SameLine();
    if (button(ic::Pause, "Pause", "Pause (P)", st == SimState::Paused, ImVec4(0.65f, 0.50f, 0.15f, 1))) physapp::pause(app);
    ImGui::SameLine();
    if (button(ic::Step, "Step", "Advance one frame (1/60 s)", false, ImVec4())) physapp::stepFrame(app);
    ImGui::SameLine();
    if (button(ic::Stop, "Stop", "Stop and reset to the editor poses (Esc)", false, ImVec4())) physapp::stop(app);
}

// Gear shape, axle, motor, meshing and live readouts. Returns true when a model parameter changed.
bool gearSection(App& app, PhysicsObject& o) {
    PhysicsWorld& w = app.physics;
    GearParams& g = o.gear;
    bool changed = false;
    if (g.meshWith) {
        const PhysicsObject* p = w.find(g.meshWith);
        ImGui::TextDisabled("Meshes with %s", p ? p->name.c_str() : "?");
        helpMarker("It stays in mesh: dragging it (or the gizmo) slides it around that gear. Detach to place it freely.");
        ImGui::SameLine();
        if (ImGui::SmallButton("Detach")) {
            g.meshWith = 0;
            changed = true;
        }
    }
    changed |= ui::SliderInt("Teeth", &g.teeth, 6, 150);
    float moduleMm = g.module * 1000.0f;
    ImGui::BeginDisabled(g.meshWith != 0);
    if (ui::DragFloat("Module", &moduleMm, 0.1f, 1.0f, 1000.0f, "%.1f mm", ImGuiSliderFlags_Logarithmic)) {
        g.module = moduleMm / 1000.0f;
        changed = true;
    }
    ImGui::EndDisabled();
    helpMarker("Tooth size. Gears only mesh with gears of the same module. Pitch diameter = module x teeth.");
    changed |= ui::DragFloat("Thickness", &g.thickness, 0.002f, 0.002f, 2.0f, "%.3f m");
    changed |= ui::SliderFloat("Pressure angle", &g.pressureAngle, 14.5f, 30.0f, "%.1f°");
    changed |= ui::DragFloat("Bore radius", &g.bore, 0.001f, 0.0f, 5.0f, "%.3f m");
    changed |= ui::SliderFloat("Backlash", &g.backlash, 0.0f, 0.3f, "%.2f x module");
    helpMarker("Play between meshing teeth. A little avoids jamming; unloaded gears rattle inside it, like real ones.");
    ImGui::TextDisabled("Pitch diameter %.3f m · outer %.3f m", 2.0f * gearPitchRadius(g), 2.0f * gearOuterRadius(g));
    for (const PhysicsObject& p : w.objects()) {  // partners it meshes with
        if (p.shape != ShapeType::Gear || p.id == o.id || !(p.gear.meshWith == o.id || g.meshWith == p.id)) continue;
        if (gearsInterfere(g, p.gear))
            ImGui::TextColored(ImVec4(1.0f, 0.75f, 0.3f, 1), "With %s the teeth interfere and may jam: use more teeth on the small gear",
                               p.name.c_str());
    }

    if (o.type == BodyType::Dynamic) {
        int axle = (int)g.axle, before = axle;
        const char* an[] = {"Fixed axle", "Free"};
        segmented(an, 2, &axle);
        if (axle != before) {
            g.axle = (GearAxle)axle;
            changed = true;
        }
        helpMarker("Fixed axle: the gear spins in place around its own axis (like on a shaft). Free: a loose part that can "
                   "fall, roll and be thrown.");
        if (g.axle == GearAxle::Fixed) {
            changed |= ui::SliderFloat("Axle friction", &g.axleFriction, 0.0f, 50.0f, "%.2f N·m", ImGuiSliderFlags_Logarithmic);
            int motor = (int)g.motor, mb = motor;
            const char* mn[] = {"No motor", "Speed", "Torque"};
            segmented(mn, 3, &motor);
            if (motor != mb) {
                g.motor = (GearMotor)motor;
                changed = true;
            }
            float safe = gearSafeRpm(g, w.settings.timestep);
            if (g.motor == GearMotor::Speed) {
                changed |= ui::SliderFloat("Speed", &g.motorRpm, -600.0f, 600.0f, "%.0f rpm");
                changed |= ui::SliderFloat("Max torque", &g.motorTorque, 0.1f, 2000.0f, "%.1f N·m", ImGuiSliderFlags_Logarithmic);
                if (std::fabs(g.motorRpm) > safe)
                    ImGui::TextColored(ImVec4(1.0f, 0.75f, 0.3f, 1), "Above %.0f rpm the teeth may skip: raise the solver rate (World)",
                                       safe);
            } else if (g.motor == GearMotor::Torque) {
                changed |= ui::SliderFloat("Torque", &g.motorTorque, -500.0f, 500.0f, "%.1f N·m");
            }
        }
    }
    if (w.simulating()) {
        float rpm = w.gearRpm(o.id);
        ImGui::Text("Speed  %.1f rpm", rpm);
        if (g.motor != GearMotor::Off) {
            ImGui::SameLine();
            ImGui::TextDisabled("  motor %.2f N·m", w.gearTorque(o.id));
        }
        if (const PhysicsObject* p = g.meshWith ? w.find(g.meshWith) : nullptr) {
            float pr = w.gearRpm(p->id);
            float ideal = -(float)p->gear.teeth / (float)g.teeth;
            if (std::fabs(pr) > 0.5f)
                ImGui::TextDisabled("Ratio to %s  %.3f (teeth give %.3f)", p->name.c_str(), rpm / pr, ideal);
        }
    }

    // Add a gear in mesh with this one
    static int newTeeth = 30;
    ImGui::SetNextItemWidth(ImGui::GetFontSize() * 6);
    ImGui::BeginDisabled(w.simulating());
    if (ImGui::Button("Add meshing gear")) physapp::addMeshingGear(app, newTeeth);
    ImGui::SameLine();
    ImGui::SetNextItemWidth(ImGui::GetFontSize() * 6);
    ui::SliderInt("##newteeth", &newTeeth, 6, 150, "%d teeth");
    ImGui::EndDisabled();
    helpMarker("Places a new gear exactly at the right distance, turned so its teeth fall into this gear's gaps. Drag it "
               "(or move it with the gizmo) to slide it around this gear; it stays in mesh. Teeth push each other only through "
               "their contacts; the gear's Friction acts between sliding teeth.");
    return changed;
}

// Collision collections: 20 toggles in two rows of ten (blocks of five), like Blender's rigid body Collisions panel.
// Click: only this collection. Shift+click: add or remove it (one always stays on).
bool collectionsGrid(const char* label, uint32_t& bits) {
    return ui::row(label, [&](const char* id) {
        ImGui::PushID(id);
        bool changed = false;
        float w = ImGui::GetContentRegionAvail().x, gap = 2.0f, block = 5.0f;
        float cell = std::floor((w - 9 * gap - block) / 10.0f), h = ImGui::GetFrameHeight() * 0.8f;
        ImVec2 p0 = ImGui::GetCursorScreenPos();
        ImDrawList* dl = ImGui::GetWindowDrawList();
        for (int i = 0; i < 20; i++) {
            int r = i / 10, c = i % 10;
            ImVec2 a(p0.x + c * (cell + gap) + (c >= 5 ? block : 0.0f), p0.y + r * (h + gap));
            ImGui::SetCursorScreenPos(a);
            ImGui::PushID(i);
            bool on = bits & (1u << i);
            if (ImGui::InvisibleButton("##c", ImVec2(cell, h))) {
                uint32_t nb = ImGui::GetIO().KeyShift ? bits ^ (1u << i) : (1u << i);
                if (nb & kAllCollisionGroups) changed |= nb != bits, bits = nb;
            }
            bool hov = ImGui::IsItemHovered();
            if (hov)
                ImGui::SetTooltip("Collection %d%s\nClick: only this one. Shift+click: add / remove it.\nThings collide when they "
                                  "share a collection; the floor and the scene collide with all of them.",
                                  i + 1, on ? " (on)" : "");
            ImVec4 bg = on ? kAccent : ImGui::GetStyleColorVec4(ImGuiCol_FrameBg);
            if (hov) bg = ImVec4(bg.x + 0.06f, bg.y + 0.06f, bg.z + 0.06f, bg.w);
            dl->AddRectFilled(a, ImVec2(a.x + cell, a.y + h), ImGui::GetColorU32(bg), 2.0f);
            char n[4];
            snprintf(n, sizeof(n), "%d", i + 1);
            ImVec2 ts = ImGui::CalcTextSize(n);
            if (ts.x < cell - 2)
                dl->AddText(ImVec2(a.x + (cell - ts.x) * 0.5f, a.y + (h - ts.y) * 0.5f),
                            ImGui::GetColorU32(on ? ImGuiCol_Text : ImGuiCol_TextDisabled), n);
            ImGui::PopID();
        }
        ImGui::SetCursorScreenPos(ImVec2(p0.x, p0.y + 2 * h + gap));
        ImGui::Dummy(ImVec2(w, 0));
        ImGui::PopID();
        return changed;
    });
}

// An object's Collisions sub-panel (Physics page): on/off, collections, surface response, contact stiffness.
bool collisionSettings(PhysicsObject& o) {
    bool changed = ui::Checkbox("Enabled##coll", &o.collide);
    if (!o.collide) {
        ImGui::TextDisabled("Passes through everything (the floor too).");
        return changed;
    }
    changed |= collectionsGrid("Collections", o.collisionGroups);
    helpMarker("Things collide only when they share a collection (blue). Everything starts in collection 1, robots too; "
               "the floor and the scene collide with all of them. Put a tool and its holder in different collections "
               "to let one pass through the other.");
    changed |= ui::SliderFloat("Friction", &o.friction, 0.0f, 2.0f, "%.2f");
    if (o.shape == ShapeType::Gear) {  // (gear teeth use a stiff, non-bouncy contact)
        return changed;
    }
    changed |= ui::SliderFloat("Bounciness", &o.bounciness, 0.0f, 1.0f, "%.2f");
    changed |= ui::SliderFloat("Stiffness", &o.contactStiffness, 0.05f, 20.0f, "%.2fx", ImGuiSliderFlags_Logarithmic);
    helpMarker("How hard its contacts are (1x: Electro's default). Higher: it sinks less into what it touches (heavy "
               "objects, hard plastic and metal). Lower: soft, cushioned contacts (rubber, foam).");
    changed |= ui::SliderFloat("Spin friction", &o.spinFriction, 0.0f, 0.05f, o.spinFriction > 0.0f ? "%.4f m" : "none");
    helpMarker("Resists turning in place on a contact (a coin or a top spinning down; grip on a twisted object). About "
               "the size of the contact patch.");
    changed |= ui::SliderFloat("Rolling resistance", &o.rollingFriction, 0.0f, 0.02f,
                               o.rollingFriction > 0.0f ? "%.4f m" : "none");
    helpMarker("Slows rolling (balls, wheels, cylinders): without it a ball rolls forever on a flat floor. Rubber on "
               "concrete: about 0.001-0.005 m.");
    return changed;
}

// A robot's Collisions section (Robots page): collections, contact stiffness and friction for all its parts.
bool robotCollisionSection(RobotDesc& rd) {
    sectionLabel("Collisions");
    bool changed = collectionsGrid("Collections", rd.collisionGroups);
    helpMarker("Which collision collections its parts are in (blue): it collides with objects that share one. "
               "Collection 1 alone keeps the file's own collision rules.");
    changed |= ui::SliderFloat("Stiffness", &rd.contactStiffness, 0.05f, 20.0f, "%.2fx", ImGuiSliderFlags_Logarithmic);
    helpMarker("How hard its parts' contacts are, x what the file says. Raise it when a heavy robot sinks into the floor "
               "(its feet look buried); lower it for soft pads or tyres.");
    changed |= ui::SliderFloat("Friction", &rd.frictionScale, 0.0f, 4.0f, "%.2fx");
    helpMarker("Friction of all its parts, x what the file says (grip assist may raise it on grippers): raise it when feet "
               "slip or grasped objects slide out.");
    return changed;
}

// Simulation tab: how robots grasp and move.
void graspSettings(App& app) {
    PhysicsSettings& ps = app.physics.settings;
    sectionLabel("Robots");
    bool changed = ui::Checkbox("Grip assist", &ps.gripAssist);
    helpMarker("For robot arms picking things up: a no-slip solver pass and grasp-friendly friction (held objects "
               "do not creep out of the grip), torsional friction and stiffer contacts on the arm's parts. Applies to "
               "robots fixed to the ground; legged robots keep the contacts they were trained with.");
    ImGui::BeginDisabled(!ps.gripAssist);
    changed |= ui::SliderInt("No-slip passes", &ps.noslipIterations, 0, 20);
    ImGui::EndDisabled();
    helpMarker("More passes: less slip in a grip, a little more physics time. 4 is plenty for most grasps.");
    ui::SliderFloat("Servo speed", &ps.servoSpeed, 0.0f, 5.0f, ps.servoSpeed > 0.0f ? "%.2fx" : "instant");
    helpMarker("How fast position servos move to a new command: 1x = 2 rad/s (115 deg/s) on hinges, 0.3 m/s on slides. "
               "Real servos have a top speed; jumping instantly throws the arm and tears held objects out of the grip. "
               "0 = instant. Trained policies are not affected.");
    note("Imported robots without motors get servos sized for their load; the last joint of a chain (a finger) squeezes ~15 N.");
    if (changed) app.physics.changed();
}

// Multi-edit: what was just changed on the active object goes to every other selected object (Blender's Alt-edit,
// always on). Position and rotation move them all by the same amount; other fields are copied, and only the fields
// that changed, so each object keeps its own values for the rest. Returns true when something was changed.
bool propagateEdits(App& app, const PhysicsObject& was, const PhysicsObject& now) {
    if (was == now || editor::selectionCount(app) < 2) return false;
    bool any = false;
    auto copy3 = [](glm::vec3& t, const glm::vec3& a, const glm::vec3& b) {  // only the components that changed
        for (int k = 0; k < 3; k++)
            if (a[k] != b[k]) t[k] = b[k];
    };
    for (uint32_t id : app.editor.bodies) {
        if (id == now.id) continue;
        PhysicsObject* t = app.physics.find(id);
        if (!t) continue;
        PhysicsObject keep = *t;
        if (now.shape != was.shape) t->shape = now.shape;
        if (now.type != was.type) t->type = now.type;
        if (now.size != was.size && t->shape == now.shape && now.shape != ShapeType::Gear) copy3(t->size, was.size, now.size);
        if (now.gear != was.gear && t->shape == ShapeType::Gear && now.shape == ShapeType::Gear) {
            const GearParams &a = was.gear, &b = now.gear;
            GearParams& g = t->gear;  // (not meshWith: each gear keeps its own partner)
            if (a.teeth != b.teeth) g.teeth = b.teeth;
            if (a.module != b.module && !g.meshWith) g.module = b.module;
            if (a.thickness != b.thickness) g.thickness = b.thickness;
            if (a.pressureAngle != b.pressureAngle) g.pressureAngle = b.pressureAngle;
            if (a.bore != b.bore) g.bore = b.bore;
            if (a.backlash != b.backlash) g.backlash = b.backlash;
            if (a.axle != b.axle) g.axle = b.axle;
            if (a.axleFriction != b.axleFriction) g.axleFriction = b.axleFriction;
            if (a.motor != b.motor) g.motor = b.motor;
            if (a.motorRpm != b.motorRpm) g.motorRpm = b.motorRpm;
            if (a.motorTorque != b.motorTorque) g.motorTorque = b.motorTorque;
        }
        if (now.position != was.position) t->position += now.position - was.position;
        if (now.rotation != was.rotation) t->rotation = glm::normalize(now.rotation * glm::inverse(was.rotation) * t->rotation);
        if (now.initialVelocity != was.initialVelocity) copy3(t->initialVelocity, was.initialVelocity, now.initialVelocity);
        if (now.mass != was.mass) t->mass = now.mass;
        if (now.friction != was.friction) t->friction = now.friction;
        if (now.bounciness != was.bounciness) t->bounciness = now.bounciness;
        if (now.damping != was.damping) t->damping = now.damping;
        if (now.collide != was.collide) t->collide = now.collide;
        if (now.collisionGroups != was.collisionGroups) t->collisionGroups = now.collisionGroups;
        if (now.contactStiffness != was.contactStiffness) t->contactStiffness = now.contactStiffness;
        if (now.spinFriction != was.spinFriction) t->spinFriction = now.spinFriction;
        if (now.rollingFriction != was.rollingFriction) t->rollingFriction = now.rollingFriction;
        if (now.color != was.color) copy3(t->color, was.color, now.color);
        if (now.roughness != was.roughness) t->roughness = now.roughness;
        if (now.metallic != was.metallic) t->metallic = now.metallic;
        any |= !(keep == *t);
    }
    return any;
}

// ------------------------------------------------------------------ robots
// Windows open / save dialog; "" when cancelled. filter: pairs of "name\0pattern\0", ending "\0".
std::string fileDialog(GLFWwindow* window, bool save, const wchar_t* filter, const wchar_t* title, const wchar_t* defExt = nullptr,
                       const std::string& initial = "") {
    wchar_t file[1024] = L"";
    if (!initial.empty()) MultiByteToWideChar(CP_UTF8, 0, initial.c_str(), -1, file, 1024);
    OPENFILENAMEW ofn{};
    ofn.lStructSize = sizeof(ofn);
    ofn.hwndOwner = glfwGetWin32Window(window);
    ofn.lpstrFilter = filter;
    ofn.lpstrFile = file;
    ofn.nMaxFile = 1024;
    ofn.lpstrTitle = title;
    ofn.lpstrDefExt = defExt;
    ofn.Flags = OFN_PATHMUSTEXIST | OFN_NOCHANGEDIR | (save ? OFN_OVERWRITEPROMPT : OFN_FILEMUSTEXIST);
    if (!(save ? GetSaveFileNameW(&ofn) : GetOpenFileNameW(&ofn))) return {};
    int n = WideCharToMultiByte(CP_UTF8, 0, file, -1, nullptr, 0, nullptr, nullptr);
    std::string out(n > 0 ? n - 1 : 0, '\0');
    if (n > 1) WideCharToMultiByte(CP_UTF8, 0, file, -1, out.data(), n, nullptr, nullptr);
    return out;
}

// Windows' folder picker (IFileOpenDialog in folder mode); "" when cancelled.
std::string folderDialog(GLFWwindow* window, const std::string& title) {
    HRESULT init = CoInitializeEx(nullptr, COINIT_APARTMENTTHREADED | COINIT_DISABLE_OLE1DDE);
    std::string out;
    IFileOpenDialog* dlg = nullptr;
    if (SUCCEEDED(CoCreateInstance(CLSID_FileOpenDialog, nullptr, CLSCTX_INPROC_SERVER, IID_PPV_ARGS(&dlg)))) {
        DWORD opts = 0;
        dlg->GetOptions(&opts);
        dlg->SetOptions(opts | FOS_PICKFOLDERS | FOS_FORCEFILESYSTEM | FOS_PATHMUSTEXIST);
        int wn = MultiByteToWideChar(CP_UTF8, 0, title.c_str(), -1, nullptr, 0);
        std::wstring wt(wn > 0 ? wn : 1, L'\0');
        MultiByteToWideChar(CP_UTF8, 0, title.c_str(), -1, wt.data(), wn);
        dlg->SetTitle(wt.c_str());
        if (SUCCEEDED(dlg->Show(glfwGetWin32Window(window)))) {
            IShellItem* item = nullptr;
            if (SUCCEEDED(dlg->GetResult(&item))) {
                PWSTR p = nullptr;
                if (SUCCEEDED(item->GetDisplayName(SIGDN_FILESYSPATH, &p)) && p) {
                    int n = WideCharToMultiByte(CP_UTF8, 0, p, -1, nullptr, 0, nullptr, nullptr);
                    out.assign(n > 1 ? n - 1 : 0, '\0');
                    if (n > 1) WideCharToMultiByte(CP_UTF8, 0, p, -1, out.data(), n, nullptr, nullptr);
                    CoTaskMemFree(p);
                }
                item->Release();
            }
        }
        dlg->Release();
    }
    if (SUCCEEDED(init)) CoUninitialize();
    return out;
}

// "Locate" a ROS package: pick its folder (or one holding it); the robots are read again.
void locatePackageUi(App& app, const std::string& pkg) {
    std::string folder = folderDialog(app.window, "Where is the ROS package \"" + pkg + "\"? Pick its folder, or a folder that holds it");
    if (folder.empty()) return;
    std::string msg;
    bool ok = urdf::locatePackage(pkg, folder, msg);
    app.toast(msg);
    if (ok) app.physics.reloadRobotFiles();
}

std::string openRobotFileDialog(GLFWwindow* window) {
    return fileDialog(window, false, L"Robot files (MJCF, URDF, xacro)\0*.xml;*.urdf;*.mjcf;*.xacro\0All files\0*.*\0", L"Import robot");
}

struct RobotPlot {
    uint32_t robot = 0;
    int joint = -1;
    float values[300] = {};
    int head = 0, count = 0;
};
RobotPlot g_plot;
bool g_showGains = false;

// ------------------------------------------------------------------ servos (sim-to-real)
bool g_showServoLib = false;
int g_servoSel = 0;

std::string servoSummary(const ServoPreset& p) {
    char b[160];
    snprintf(b, sizeof(b), "%.1f kg*cm (%.2f N*m), %.2f s/60 deg, deadband %.1f deg, backlash %.1f deg, delay %.0f ms",
             servolib::nmToKgcm(p.torque), p.torque, servolib::radSToSecPer60(p.speed), p.deadband * 57.2958f,
             p.backlash * 57.2958f, p.delay * 1000.0f);
    return b;
}

// A combo of the presets; "" = the first entry (`none`). Returns true when changed.
bool presetCombo(const char* id, std::string& value, const char* none) {
    std::string shown = value.empty() ? none : value;
    bool changed = false;
    ImGui::SetNextItemWidth(-FLT_MIN);
    if (beginCombo(id, shown.c_str())) {
        if (ImGui::Selectable(none, value.empty())) value.clear(), changed = true;
        for (const ServoPreset& p : servolib::all()) {
            if (ImGui::Selectable(p.name.c_str(), value == p.name)) value = p.name, changed = true;
            if (ImGui::IsItemHovered()) ImGui::SetTooltip("%s%s%s", servoSummary(p).c_str(), p.note.empty() ? "" : "\n", p.note.c_str());
        }
        ImGui::EndCombo();
    }
    return changed;
}

void servoSection(App& app, RobotDesc& rd, const RobotInfo* info) {
    sectionLabel("Servos (real-world behaviour)");
    bool changed = ui::row("Whole robot", [&](const char*) { return presetCombo("##robotservo", rd.servoPreset, "Ideal (no limits)"); });
    helpMarker("Make the simulated servos behave like the real ones: their stall torque (falling with speed), speed, "
               "deadband, gear backlash and command delay. Pick one for the whole robot, then change single motors "
               "below. Ideal: Electro's own strong servos. Applies to position servos on rotating joints.");
    if (info && ImGui::TreeNodeEx("Per motor", ImGuiTreeNodeFlags_SpanAvailWidth)) {
        for (const RobotActuator& a : info->actuators) {
            if (a.kind != ActuatorKind::Position || a.joint < 0 || info->joints[a.joint].type != 3) continue;
            ImGui::PushID(a.index);
            std::string v;
            if (auto it = rd.jointServo.find(a.name); it != rd.jointServo.end()) v = it->second;
            if (ui::row(a.name.c_str(), [&](const char*) { return presetCombo("##j", v, "(as the whole robot)"); })) {
                if (v.empty()) rd.jointServo.erase(a.name);
                else rd.jointServo[a.name] = v;
                changed = true;
            }
            const ServoPreset* sp = app.physics.servoPresetFor(rd, a);
            if (!sp && (a.urdfEffort > 0.0f || a.urdfVelocity > 0.0f) && app.physics.settings.urdfLimits)
                ImGui::TextDisabled("    URDF limits: %.2f N*m, %.2f rad/s", a.urdfEffort, a.urdfVelocity);
            ImGui::PopID();
        }
        ImGui::TreePop();
    }
    if (ImGui::Button((icon(ic::Add) + "  Servo library...").c_str())) g_showServoLib = true;
    ImGui::SameLine();
    ImGui::TextDisabled("built-in presets and your own");
    if (changed) app.physics.changed();
}

// The library: built-in presets (read only: duplicate to change one) and the user's own, saved in their profile.
void servoLibraryWindow(App& app) {
    if (!g_showServoLib) return;
    float scale = ImGui::GetStyle().FontScaleDpi;
    ImGui::SetNextWindowSize(ImVec2(640 * scale, 430 * scale), ImGuiCond_FirstUseEver);
    ImGui::SetNextWindowPos(ImGui::GetMainViewport()->GetCenter(), ImGuiCond_FirstUseEver, ImVec2(0.5f, 0.5f));
    if (!ImGui::Begin("Servo Library", &g_showServoLib, ImGuiWindowFlags_NoCollapse)) {
        ImGui::End();
        return;
    }
    const auto& all = servolib::all();
    auto& user = servolib::user();
    int nb = (int)all.size() - (int)user.size();
    g_servoSel = std::clamp(g_servoSel, 0, std::max(0, (int)all.size() - 1));
    ImGui::BeginChild("##list", ImVec2(ImGui::GetFontSize() * 15, 0), ImGuiChildFlags_Borders);
    ImGui::TextDisabled("Built-in");
    for (int i = 0; i < (int)all.size(); i++) {
        if (i == nb) {
            ImGui::Separator();
            ImGui::TextDisabled("Yours");
        }
        if (ImGui::Selectable((all[i].name + "##s" + std::to_string(i)).c_str(), g_servoSel == i)) g_servoSel = i;
    }
    if (user.empty()) ImGui::TextDisabled("  (none yet: New or Duplicate)");
    ImGui::EndChild();
    ImGui::SameLine();
    ImGui::BeginChild("##edit", ImVec2(0, 0));
    auto rename = [&](const std::string& from, const std::string& to) {  // (robots keep using a renamed preset)
        for (const RobotDesc& r : app.physics.robots())
            if (RobotDesc* d = app.physics.findRobot(r.id)) {
                if (d->servoPreset == from) d->servoPreset = to;
                for (auto& [k, v] : d->jointServo)
                    if (v == from) v = to;
            }
    };
    if (ImGui::Button((icon(ic::Add) + "  New").c_str())) {
        ServoPreset p;
        p.name = servolib::uniqueName("My servo");
        p.torque = servolib::kgcmToNm(10.0f), p.speed = servolib::secPer60ToRadS(0.15f);
        p.deadband = 0.5f * 0.0174533f, p.backlash = 1.0f * 0.0174533f, p.delay = 0.02f;
        user.push_back(p);
        servolib::save();
        g_servoSel = (int)servolib::all().size() - 1;
    }
    ImGui::SameLine();
    if (ImGui::Button("Duplicate") && g_servoSel < (int)all.size()) {
        ServoPreset p = all[g_servoSel];
        p.builtin = false;
        p.name = servolib::uniqueName(p.name + " (copy)");
        user.push_back(p);
        servolib::save();
        g_servoSel = (int)servolib::all().size() - 1;
    }
    bool mine = g_servoSel >= nb && g_servoSel < (int)all.size();
    ImGui::SameLine();
    ImGui::BeginDisabled(!mine);
    if (ImGui::Button("Delete") && mine) {
        rename(user[g_servoSel - nb].name, "");
        user.erase(user.begin() + (g_servoSel - nb));
        servolib::save();
        g_servoSel = std::max(0, g_servoSel - 1);
        app.physics.changed();
    }
    ImGui::EndDisabled();
    ImGui::Separator();
    if (g_servoSel < (int)servolib::all().size()) {
        bool edit = g_servoSel >= nb;
        ServoPreset p = servolib::all()[g_servoSel];
        ImGui::BeginDisabled(!edit);
        char name[96];
        snprintf(name, sizeof(name), "%s", p.name.c_str());
        bool ch = false;
        if (ui::InputText("Name", name, sizeof(name)) && name[0] && !servolib::find(name)) {
            rename(p.name, name);
            p.name = name, ch = true;
        }
        float kgcm = servolib::nmToKgcm(p.torque), s60 = servolib::radSToSecPer60(p.speed);
        float db = p.deadband * 57.2958f, bl = p.backlash * 57.2958f, dl = p.delay * 1000.0f;
        if (ui::DragFloat("Stall torque", &kgcm, 0.1f, 0.0f, 500.0f, "%.1f kg*cm")) p.torque = servolib::kgcmToNm(kgcm), ch = true;
        if (ui::DragFloat("Speed", &s60, 0.005f, 0.01f, 3.0f, "%.3f s / 60 deg")) p.speed = servolib::secPer60ToRadS(s60), ch = true;
        if (ui::DragFloat("Deadband", &db, 0.05f, 0.0f, 10.0f, "%.2f deg")) p.deadband = db * 0.0174533f, ch = true;
        if (ui::DragFloat("Backlash", &bl, 0.05f, 0.0f, 15.0f, "%.2f deg")) p.backlash = bl * 0.0174533f, ch = true;
        if (ui::DragFloat("Delay", &dl, 0.5f, 0.0f, 500.0f, "%.0f ms")) p.delay = dl * 0.001f, ch = true;
        char note[160];
        snprintf(note, sizeof(note), "%s", p.note.c_str());
        if (ui::InputText("Note", note, sizeof(note))) p.note = note, ch = true;
        ImGui::EndDisabled();
        ImGui::TextDisabled("= %.3f N*m, %.2f rad/s (%.0f deg/s)", p.torque, p.speed, p.speed * 57.2958f);
        if (!edit) ImGui::TextDisabled("Built-in (typical datasheet values): Duplicate it to make your own version.");
        else ImGui::TextDisabled("Saved automatically to %s", servolib::libraryPath().c_str());
        if (ch && edit) {
            user[g_servoSel - nb] = p;
            servolib::save();
            app.physics.changed();
        }
    }
    ImGui::EndChild();
    ImGui::End();
}

// Demonstrations: record this robot's motion while you drive it (gamepad / sensor board mappings, keyboard, sliders,
// a policy), replay recordings in the editor. Files: recordings/*.json (demo.h), for learning from them later.
void demoSection(App& app, RobotDesc& rd) {
    PhysicsWorld& w = app.physics;
    demo::Recorder& R = app.demos;
    std::vector<std::string> files = R.files(app.training.root, rd.path);
    char title[48];
    snprintf(title, sizeof(title), "Demonstrations (%zu)", files.size());
    sectionLabel(title);
    float bw = ImGui::GetContentRegionAvail().x;
    if (R.recording() && R.robot() == rd.id) {
        ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.60f, 0.20f, 0.20f, 1));
        if (ImGui::Button((icon(ic::Stop) + "  Stop and save").c_str(), ImVec2(bw, ImGui::GetFrameHeight() * 1.2f))) R.stop(app);
        ImGui::PopStyleColor();
    } else {
        ImGui::BeginDisabled(R.recording() || !w.simulating());
        if (ImGui::Button("Record a demonstration", ImVec2(bw, ImGui::GetFrameHeight() * 1.2f))) {
            std::string err;
            if (!R.start(app, rd.id, err)) R.status = err;
        }
        ImGui::EndDisabled();
        helpMarker("While the simulation runs, records this robot's motion 50 times a second (its base, every joint's "
                   "position and speed, its command) as you drive it: a gamepad or sensor board (Hardware tab), the "
                   "keyboard, the motor sliders or a policy. Stop saves it in recordings\. Training will be able to "
                   "learn from these (next phase).");
        if (!w.simulating() && !R.recording()) ImGui::TextDisabled("Press Play to record.");
    }
    if (!R.status.empty()) ImGui::TextDisabled("%s", R.status.c_str());
    static std::string confirmDelete;
    for (const std::string& f : files) {
        ImGui::PushID(f.c_str());
        std::string name = std::filesystem::path(f).stem().string();
        bool mine = R.playing() && R.playingPath() == f;
        float sp = ImGui::GetStyle().ItemSpacing.x, side = ImGui::GetFrameHeight();
        ImGui::BeginDisabled(w.simulating() || R.recording());
        if (iconButton("##play", mine ? ic::Stop : ic::Play, ImVec2(side, side), mine ? "Stop the replay" : "Replay it on this robot (in the editor, looping)")) {
            if (mine) R.stopPlay();
            else {
                std::string err;
                if (!R.play(app, f, rd.id, err)) R.status = err;
            }
        }
        ImGui::EndDisabled();
        ImGui::SameLine();
        ImGui::TextUnformatted(name.c_str());
        if (mine) {
            ImGui::SameLine();
            ImGui::TextDisabled("%.1f / %.1f s", R.playTime(), R.playDuration());
        }
        ImGui::SameLine(ImGui::GetContentRegionMax().x - side);
        if (iconButton("##del", ic::Delete, ImVec2(side, side), "Delete this recording", true)) confirmDelete = f;
        (void)sp;
        ImGui::PopID();
    }
    if (!confirmDelete.empty()) ImGui::OpenPopup("Delete recording?");
    if (ImGui::BeginPopupModal("Delete recording?", nullptr, ImGuiWindowFlags_AlwaysAutoResize)) {
        ImGui::Text("Delete %s? This cannot be undone.", std::filesystem::path(confirmDelete).filename().string().c_str());
        if (ImGui::Button("Delete")) {
            if (R.playingPath() == confirmDelete) R.stopPlay();
            std::error_code ec;
            std::filesystem::remove(confirmDelete, ec);
            confirmDelete.clear();
            ImGui::CloseCurrentPopup();
        }
        ImGui::SameLine();
        if (ImGui::Button("Cancel")) {
            confirmDelete.clear();
            ImGui::CloseCurrentPopup();
        }
        ImGui::EndPopup();
    }
}

// A trained policy driving the robot: pick a training run, drive it with the keyboard or the command sliders.
void policySection(App& app, RobotDesc& rd) {
    PhysicsWorld& w = app.physics;
    train::Training& tr = app.training;
    sectionLabel("Policy");
    std::shared_ptr<const policy::Policy> P = w.robotPolicy(rd.id);
    std::string perr = w.robotPolicyError(rd.id);
    if (P) {
        ImGui::TextWrapped("Driven by %s", P->checkpoint.c_str());
        helpMarker("A trained policy moves this robot while the simulation runs: 50 times a second it reads the robot's "
                   "sensors (body rotation and spin, joint angles and speeds, the command) and sets the joint targets; "
                   "the motors follow them with the gains it was trained with. The motor sliders below have no effect.");
        if (P->command == policy::Cmd::Velocity) {
            ui::Checkbox("Drive with keyboard / gamepad", &app.policyDrive);
            helpMarker("While simulating, with this robot selected: W / S forward and back, A / D turn, Q / E sideways, "
                       "Shift for full speed. A gamepad: left stick forward and sideways, right stick turn.");
            ui::Checkbox("Camera follows", &app.policyFollow);
            ImGui::BeginDisabled(app.policyDrive && w.simulating());
            if (P->velX[0] < P->velX[1]) ui::SliderFloat("Forward m/s", &rd.command.x, P->velX[0], P->velX[1], "%.2f");
            if (P->velY[0] < P->velY[1]) ui::SliderFloat("Sideways m/s", &rd.command.y, P->velY[0], P->velY[1], "%.2f");
            if (P->yawRate[0] < P->yawRate[1]) ui::SliderFloat("Turn rad/s", &rd.command.z, P->yawRate[0], P->yawRate[1], "%.2f");
            ImGui::EndDisabled();
            glm::vec3 p, v, av;
            glm::quat q;
            if (w.simulating() && w.robotBase(rd.id, p, q, &v, &av))
                ImGui::TextDisabled("Now: forward %+.2f, sideways %+.2f m/s, turn %+.2f rad/s", v.x, v.y, av.z);
            else if (app.policyDrive)
                ImGui::TextDisabled("Press Play, then W A S D (Q / E sideways, Shift faster).");
        } else if (P->command == policy::Cmd::Target) {  // a point to reach, in the robot's frame
            ui::Checkbox("Move it with a gamepad", &app.policyDrive);
            helpMarker("While simulating, with this robot selected: left stick moves the target forward / back and "
                       "sideways, right stick up / down.");
            ui::SliderFloat("Target x (forward)", &rd.command.x, P->targetX[0], P->targetX[1], "%.2f m");
            ui::SliderFloat("Target y (left)", &rd.command.y, P->targetY[0], P->targetY[1], "%.2f m");
            ui::SliderFloat("Target z (up)", &rd.command.z, P->targetZ[0], P->targetZ[1], "%.2f m");
            helpMarker(("Where the robot's " + std::string(P->targetBody.empty() ? "hand" : P->targetBody) +
                        " should go, from its base (the ranges it was trained on). Drawn as a red ball.").c_str());
        } else {
            ImGui::TextDisabled("No command: the task's own goal (%zu object%s in its scene).", P->objects.size(), P->objects.size() == 1 ? "" : "s");
        }
        if (ImGui::Button("Remove policy")) w.setRobotPolicy(rd.id, "");
    } else if (!rd.policy.empty() && !perr.empty()) {
        ImGui::TextColored(ImVec4(1.0f, 0.45f, 0.4f, 1.0f), "%s", perr.c_str());
        if (ImGui::Button("Remove policy")) w.setRobotPolicy(rd.id, "");
    } else {
        ImGui::TextDisabled("None: the motors follow the sliders below.");
    }
    // pick a trained run
    static int pick = -1;
    static bool scanned = false;
    if (!scanned) {
        tr.scanRuns();
        scanned = true;
    }
    if (pick < 0) {  // the run driving this robot, else the newest
        pick = 0;
        for (int i = 0; i < (int)tr.runs.size(); i++)
            if (!rd.policy.empty() && !tr.runs[i].policy.empty() && rd.policy == tr.runs[i].policy) pick = i;
    }
    if (tr.runs.empty()) {
        ImGui::TextDisabled("No trained runs yet (Training tab).");
    } else {
        pick = std::clamp(pick, 0, (int)tr.runs.size() - 1);
        auto runLabel = [](const train::Run& r) {
            return r.label + "   it " + std::to_string(r.latestIt) + (r.policy.empty() ? "   (export)" : "");
        };
        ImGui::SetNextItemWidth(-FLT_MIN);
        if (beginCombo("##polrun", runLabel(tr.runs[pick]).c_str())) {
            for (int i = 0; i < (int)tr.runs.size(); i++)
                if (ImGui::Selectable(runLabel(tr.runs[i]).c_str(), i == pick)) pick = i;
            ImGui::EndCombo();
        }
        ImGui::BeginDisabled(tr.exportBusy());
        if (ImGui::Button(P ? "Use this run instead" : "Use this policy", ImVec2(-FLT_MIN, 0))) {
            std::string e;
            if (!tr.usePolicy(app, tr.runs[pick], rd.id, e)) tr.policyStatus = e;
        }
        ImGui::EndDisabled();
        helpMarker("The run's latest checkpoint. It is exported for the engine the first time (a few seconds). "
                   "The robot must have the joints the policy was trained on.");
    }
    if (!tr.policyStatus.empty()) ImGui::TextDisabled("%s", tr.policyStatus.c_str());
}

// Scene > Simulation (Blender's Scene properties: Gravity, Rigid Body World): the physics world itself.
void simulationPage(App& app) {
    PhysicsWorld& w = app.physics;
    PhysicsSettings& ps = w.settings;
    bool changed = false;
    sectionLabel("World");
    const char* stName = w.state() == SimState::Playing ? "Playing" : w.state() == SimState::Paused ? "Paused" : "Editing";
    infoRow("Status", "%s, t = %.2f s, %d contacts", stName, w.simTime(), w.contactCount());
    if (w.compiling()) infoRow("", "Updating the physics model...");
    if (!w.error().empty()) {
        ImGui::PushStyleColor(ImGuiCol_Text, ImVec4(1, 0.45f, 0.4f, 1));
        ImGui::TextWrapped("%s", w.error().c_str());
        ImGui::PopStyleColor();
    }
    changed |= ui::DragFloat3("Gravity", &ps.gravity.x, 0.05f, -100.0f, 100.0f, "%.2f");
    ui::SliderFloat("Time scale", &ps.timeScale, 0.05f, 4.0f, "%.2fx", ImGuiSliderFlags_Logarithmic);
    helpMarker("Slow motion (below 1x) or fast motion, still real-time paced.");
    float hz = 1.0f / ps.timestep;
    if (ui::SliderFloat("Solver rate", &hz, 100.0f, 2000.0f, "%.0f Hz", ImGuiSliderFlags_Logarithmic)) {
        ps.timestep = 1.0f / hz;
        changed = true;
    }
    helpMarker("Physics steps per simulated second. Higher: stiffer, more accurate contacts (gears, fast robots), more CPU.");
    changed |= ui::SliderInt("Iterations", &ps.iterations, 4, 200);
    helpMarker("Constraint solver iterations per step: more = contacts and joints settle more exactly.");
    infoRow("Engine", "%s, %.2f ms per frame", w.backendName().c_str(), w.stepMs());

    sectionLabel("Ground");
    changed |= ui::Checkbox("Ground plane", &ps.ground);
    ImGui::BeginDisabled(!ps.ground);
    ui::Checkbox("Visible", &ps.showGround);
    helpMarker("Draw the grid floor (only while the scene has no geometry of its own).");
    changed |= ui::DragFloat("Height", &ps.groundHeight, 0.01f, -1000.0f, 1000.0f, "%.2f m");
    changed |= ui::SliderFloat("Friction", &ps.groundFriction, 0.0f, 2.0f, "%.2f");
    ImGui::EndDisabled();
    changed |= ui::Checkbox("Scene meshes collide", &ps.sceneCollision);
    helpMarker("The Blender scene's meshes are solid, static obstacles.");

    sectionLabel("Speed");
    ui::Checkbox("Fast-forward", &ps.maxSpeed);
    helpMarker("Not real time: the window is redrawn a few times a second and all the time in between steps physics, "
               "so the simulation runs several times faster than real time. For long unattended runs. While you grab "
               "something with the mouse it runs in real time.");
    ImGui::BeginDisabled(!ps.maxSpeed);
    ui::SliderFloat("Redraw rate", &ps.renderHz, 5.0f, 120.0f, "%.0f Hz", ImGuiSliderFlags_Logarithmic);
    ImGui::EndDisabled();
    if (w.simulating()) infoRow("Running", "%.0f steps/s, %.1fx real time", w.stepsPerSecond(), w.realtimeFactor());

    graspSettings(app);

    sectionLabel("Robot import");
    const char* detail[] = {"Single hull", "Fast", "Balanced", "Detailed"};
    changed |= ui::Combo("Collision shapes", &ps.collisionDetail, detail, 4);
    helpMarker("How imported robots' (URDF) parts collide. Single hull: one convex shape per part, which fills every gap "
               "(a gripper jaw, a hook). Fast / Balanced / Detailed: each part is split into a few convex pieces that "
               "follow its shape, computed once per robot and cached. View > Collision shapes shows them.");
    changed |= ui::Checkbox("Honour URDF limits", &ps.urdfLimits);
    helpMarker("A URDF's <limit effort velocity>: the servos Electro adds give at most that torque / force and move at most "
               "that speed. Servo presets (Robot tab) override them per motor.");
    note("ROS package folders and the robot cache: Edit > Preferences > Robots.");

    sectionLabel("Sim-to-real");
    ui::SliderFloat("Sensor noise", &ps.sensorNoise, 0.0f, 3.0f, ps.sensorNoise > 0.0f ? "%.2fx training" : "off");
    helpMarker("Trained policies see their sensors (joint angles, speeds, IMU) with this much random noise: 1x = the noise "
               "they were trained with. Use it to check a policy copes with real, imperfect sensors.");
    ui::SliderFloat("Sensor delay", &ps.sensorDelayMs, 0.0f, 100.0f, ps.sensorDelayMs > 0.0f ? "%.0f ms" : "none");
    helpMarker("Trained policies see their sensors this late (a real robot's readings arrive a few ms old).");

    sectionLabel("First person", false);
    ImGui::BeginDisabled(w.simulating());
    if (ImGui::Button("Play in first person  (Shift+P)", ImVec2(-FLT_MIN, 0))) physapp::play(app, true);
    ImGui::EndDisabled();
    helpMarker("Play with you in the scene as a capsule body: arrows / WASD walk, Shift runs, Space jumps, right or "
               "middle mouse drag looks around, left mouse grabs objects, the wheel pushes / pulls them. Esc stops.");
    changed |= ui::SliderFloat("Height", &ps.walkerHeight, 0.5f, 3.0f, "%.2f m");
    changed |= ui::SliderFloat("Radius", &ps.walkerRadius, 0.1f, 0.8f, "%.2f m");
    changed |= ui::SliderFloat("Body mass", &ps.walkerMass, 10.0f, 300.0f, "%.0f kg");
    ui::SliderFloat("Walk speed", &ps.walkSpeed, 0.5f, 12.0f, "%.1f m/s");
    ui::SliderFloat("Jump speed", &ps.jumpSpeed, 0.0f, 12.0f, "%.1f m/s");
    ui::SliderFloat("Push strength", &ps.pushStrength, 0.0f, 1.0f, "%.2f");
    ui::SliderFloat("Grab stiffness", &ps.dragStiffness, 2.0f, 60.0f, "%.0f");
    if (changed) w.changed();
}

// "3 items selected": multi-edit applies to all of them.
void multiNote(App& app, const char* active) {
    int n = editor::selectionCount(app);
    if (n < 2) return;
    char s[128];
    snprintf(s, sizeof(s), "Editing %d items (active: %s): a change applies to all of them.", n, active);
    note(s);
}

// Selection > Object, for a robot: its name, placement, missing parts and file actions.
void robotObjectPage(App& app, RobotDesc* rd) {
    PhysicsWorld& w = app.physics;
    const RobotInfo* info = w.robotInfo(rd->id);
    sectionLabel("Robot");
    multiNote(app, rd->name.c_str());
    char name[96];
    snprintf(name, sizeof(name), "%s", rd->name.c_str());
    if (ui::InputText("Name", name, sizeof(name))) rd->name = name;
    infoRow("File", "%s", std::filesystem::path(rd->path).filename().string().c_str());
    if (ImGui::IsItemHovered()) ImGui::SetTooltip("%s", rd->path.c_str());
    if (info) {
        infoRow("Parts", "%d (%.1f kg)", info->bodies, info->mass);
        infoRow("Joints", "%zu, %zu motors, %zu sensors", info->joints.size(), info->actuators.size(), info->sensors.size());
    } else {
        infoRow("", "%s", w.compiling() || w.error().empty() ? "Loading..." : "Failed to load");
    }
    if (!w.compiling() && w.error().find("Robot: ") != std::string::npos) {
        ImGui::PushStyleColor(ImGuiCol_Text, ImVec4(1.0f, 0.45f, 0.4f, 1.0f));
        ImGui::TextWrapped("%s", w.error().c_str());
        ImGui::PopStyleColor();
    }

    sectionLabel("Transform");
    const glm::vec3 posWas = rd->position;
    const float yawWas = rd->yaw;
    bool changed = ui::DragFloat3("Location", &rd->position.x, 0.01f, -1e4f, 1e4f, "%.2f m");
    float yawDeg = glm::degrees(rd->yaw);
    if (ui::SliderFloat("Heading", &yawDeg, -180.0f, 180.0f, "%.0f°")) {
        rd->yaw = glm::radians(yawDeg);
        changed = true;
    }
    if (changed && editor::selectionCount(app) > 1) {  // multi-edit: everything selected moves by the same amount
        uint32_t active = rd->id;
        glm::vec3 dp = rd->position - posWas;
        float dy = rd->yaw - yawWas;
        for (uint32_t id : std::vector<uint32_t>(app.editor.robots.begin(), app.editor.robots.end()))
            if (RobotDesc* o = id != active ? w.findRobot(id) : nullptr) o->position += dp, o->yaw += dy;
        for (uint32_t id : app.editor.bodies)
            if (PhysicsObject* o = w.find(id)) {
                o->position += dp;
                if (dy != 0.0f) o->rotation = glm::normalize(glm::angleAxis(dy, glm::vec3(0, 0, 1)) * o->rotation);
            }
        rd = w.findRobot(active);
    }
    if (changed) w.changed();
    if (w.simulating()) note("Placement and starting pose apply on Stop.");
    ImGui::BeginDisabled(!w.simulating());
    if (ImGui::Button("Reset pose", ImVec2(-FLT_MIN, 0))) w.resetRobotPose(rd->id);
    ImGui::EndDisabled();
    if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled))
        ImGui::SetTooltip("While simulating: put the robot back in its starting pose and place");

    {  // parts the robot file names but Electro could not find (the robot loaded without them)
        urdf::Report rep = urdf::report(rd->path);
        if (!rep.missingPackages.empty() || !rep.missingParts.empty() || rep.missingCollisions) {
            sectionLabel("Missing parts");
            ImGui::PushStyleColor(ImGuiCol_Text, ImVec4(1.0f, 0.47f, 0.42f, 1.0f));
            ImGui::TextWrapped("%zu visible part(s)%s left out: the robot works without them, but looks incomplete and may weigh "
                               "less.", rep.missingParts.size(), rep.missingCollisions ? " and collision shapes" : "");
            ImGui::PopStyleColor();
            for (const std::string& pkg : rep.missingPackages) {
                ImGui::PushID(pkg.c_str());
                ImGui::AlignTextToFramePadding();
                ImGui::Text("ROS package '%s' not found", pkg.c_str());
                ImGui::SameLine();
                if (ImGui::Button("Locate...")) locatePackageUi(app, pkg);
                if (ImGui::IsItemHovered()) ImGui::SetTooltip("Pick the package's folder (or a folder holding it): Electro remembers it");
                ImGui::PopID();
            }
            if (rep.missingPackages.empty()) note("The mesh files are not where the robot file says.");
            for (size_t i = 0; i < rep.missingParts.size() && i < 8; i++) ImGui::BulletText("%s", rep.missingParts[i].c_str());
            if (rep.missingParts.size() > 8) note(("... and " + std::to_string(rep.missingParts.size() - 8) + " more").c_str());
        }
    }

    sectionLabel("Visibility", false);
    bool shown = !rd->hidden;
    if (ui::Checkbox("Show in viewport", &shown)) rd->hidden = !shown;
    helpMarker("Hidden robots are still simulated (H hides, Alt+H shows all).");

    sectionLabel("Export", false);
    if (ImGui::Button("Export as Electro simulates it...", ImVec2(-FLT_MIN, 0))) {
        std::string out = fileDialog(app.window, true, L"MuJoCo model (*.xml)\0*.xml\0", L"Export robot model", L"xml", rd->name + "_electro.xml");
        std::string e;
        if (!out.empty()) app.toast(app.physics.exportRobotModel(rd->path, out, e) ? "Exported " + out : "Export failed: " + e);
    }
    helpMarker("A MuJoCo file of this robot with everything Electro adds (URDF fixes, servos, collision pieces) and "
               "Electro's floor, time step and solver: open it in MuJoCo or train with it for the same physics.");
}

// Selection > Object: name, shape, transform, material, visibility.
void objectPage(App& app) {
    PhysicsWorld& w = app.physics;
    PhysicsObject* o = w.find(app.selectedBody);
    if (!o) {
        if (RobotDesc* rd = w.findRobot(app.selectedRobot)) robotObjectPage(app, rd);
        return;
    }
    const PhysicsObject objWas = *o;
    bool changed = false;
    sectionLabel("Object");
    multiNote(app, o->name.c_str());
    char name[64];
    snprintf(name, sizeof(name), "%s", o->name.c_str());
    if (ui::InputText("Name", name, sizeof(name))) o->name = name;
    int shape = (int)o->shape;
    const char* sn[] = {"Box", "Sphere", "Capsule", "Cylinder", "Gear"};
    if (ui::Combo("Shape", &shape, sn, 5)) {
        o->shape = (ShapeType)shape;
        changed = true;
    }

    sectionLabel("Transform");
    changed |= ui::DragFloat3("Location", &o->position.x, 0.01f, -1e4f, 1e4f, "%.2f m");
    glm::vec3 e = glm::degrees(glm::eulerAngles(o->rotation));
    if (ui::DragFloat3("Rotation", &e.x, 0.5f, -360.0f, 360.0f, "%.1f°")) {
        o->rotation = glm::quat(glm::radians(e));
        changed = true;
    }
    switch (o->shape) {  // (sizes as Blender shows them: whole dimensions, not half extents)
        case ShapeType::Gear: break;
        case ShapeType::Box: {
            glm::vec3 d = o->size * 2.0f;
            if (ui::DragFloat3("Dimensions", &d.x, 0.01f, 0.02f, 100.0f, "%.3f m")) o->size = d * 0.5f, changed = true;
            break;
        }
        case ShapeType::Sphere: changed |= ui::DragFloat("Radius", &o->size.x, 0.005f, 0.01f, 50.0f, "%.3f m"); break;
        default: {
            changed |= ui::DragFloat("Radius", &o->size.x, 0.005f, 0.01f, 50.0f, "%.3f m");
            float len = o->size.z * 2.0f;
            if (ui::DragFloat("Length", &len, 0.01f, 0.02f, 100.0f, "%.3f m")) o->size.z = len * 0.5f, changed = true;
            break;
        }
    }
    if (w.simulating()) note("Location and rotation edits apply on Stop.");

    if (o->shape == ShapeType::Gear) {
        sectionLabel("Gear");
        changed |= gearSection(app, *o);
    }

    sectionLabel("Material");
    ui::ColorEdit3("Base color", &o->color.x, ImGuiColorEditFlags_NoInputs);
    ui::SliderFloat("Roughness", &o->roughness, 0.02f, 1.0f, "%.2f");
    ui::SliderFloat("Metallic", &o->metallic, 0.0f, 1.0f, "%.2f");

    sectionLabel("Visibility", false);
    bool shown = !o->hidden;
    if (ui::Checkbox("Show in viewport", &shown)) o->hidden = !shown;
    helpMarker("Hidden objects are still simulated (H hides, Alt+H shows all).");

    PhysicsObject now = *o;
    now.name = objWas.name;  // (the name is never copied)
    changed |= propagateEdits(app, objWas, now);
    if (changed) w.changed();
}

// Selection > Physics (Blender's Physics tab: Rigid Body, Collisions).
void physicsPage(App& app) {
    PhysicsWorld& w = app.physics;
    PhysicsObject* o = w.find(app.selectedBody);
    if (!o) {
        RobotDesc* rd = w.findRobot(app.selectedRobot);
        if (!rd) return;
        multiNote(app, rd->name.c_str());
        const RobotDesc was = *rd;
        if (robotCollisionSection(*rd)) {
            for (uint32_t id : app.editor.robots)  // multi-edit: the changed setting
                if (RobotDesc* r = id != rd->id && editor::selectionCount(app) > 1 ? w.findRobot(id) : nullptr) {
                    if (rd->collisionGroups != was.collisionGroups) r->collisionGroups = rd->collisionGroups;
                    if (rd->contactStiffness != was.contactStiffness) r->contactStiffness = rd->contactStiffness;
                    if (rd->frictionScale != was.frictionScale) r->frictionScale = rd->frictionScale;
                }
            w.changed();
        }
        note("Grip assist, servo speed and how imported parts collide: Simulation tab.");
        return;
    }
    const PhysicsObject objWas = *o;
    bool changed = false;
    sectionLabel("Rigid body");
    multiNote(app, o->name.c_str());
    int type = (int)o->type;
    const char* tn[] = {"Dynamic", "Static", "Kinematic"};
    ui::row("Type", [&](const char*) {
        segmented(tn, 3, &type);
        return false;
    });
    helpMarker("Dynamic: moved by gravity, forces and collisions.  Static: never moves.  Kinematic: moved only by "
               "you (drag it during Play) and pushes everything with unlimited strength.");
    if (type != (int)o->type) {
        o->type = (BodyType)type;
        changed = true;
    }
    if (o->type == BodyType::Dynamic) {
        changed |= ui::DragFloat("Mass", &o->mass, 0.05f, 0.01f, 10000.0f, "%.2f kg", ImGuiSliderFlags_Logarithmic);
        changed |= ui::SliderFloat("Damping", &o->damping, 0.0f, 2.0f, "%.3f");
        helpMarker("Air drag: how quickly it loses speed on its own.");
        if (o->shape != ShapeType::Gear || o->gear.axle == GearAxle::Free)
            changed |= ui::DragFloat3("Start velocity", &o->initialVelocity.x, 0.05f, -100.0f, 100.0f, "%.2f");
    } else {
        note(o->type == BodyType::Static ? "Static: it never moves, things rest on it." : "Kinematic: move it by dragging it during Play.");
    }

    sectionLabel("Collisions");
    changed |= collisionSettings(*o);

    PhysicsObject now = *o;
    now.name = objWas.name;
    changed |= propagateEdits(app, objWas, now);
    if (changed) w.changed();
}

// ------------------------------------------------------------------ training profile (Robot tab)
// What the robot is for training (profiles/*.json): guessed from its file the first time its card is opened, edited
// here, saved for the trainer. Parts are picked by clicking the robot in the viewport (App::profilePick).
struct ProfileEdit {
    RobotProfile p;
    std::string file, status;  // file: where it is saved ("" = only guessed)
    bool loaded = false, dirty = false;
    int pickPart = -1;         // part whose shapes viewport clicks add / remove
};
std::unordered_map<std::string, ProfileEdit> g_profiles;  // by robot file (profiles::robotKey)
struct ProfileHighlight {
    uint32_t robot = 0;
    RobotProfile profile;
    int part = -1;
    int frame = -1;
} g_profileHi;

const char* kControls[] = {"position", "velocity", "torque", "gripper"};
const char* kControlNames[] = {"Position", "Speed", "Torque", "Gripper (open / close)"};

ProfileEdit& profileFor(App& app, const RobotDesc& rd) {
    ProfileEdit& E = g_profiles[profiles::robotKey(rd.path)];
    if (!E.loaded) {
        E.loaded = true;
        std::string err;
        if (!app.physics.guessProfile(rd.path, E.p, err)) E.status = "Could not read the robot file: " + err;
        std::string lerr;
        if (profiles::load(rd.path, E.p, E.file, lerr)) E.status.clear();
        else if (!lerr.empty()) E.status = lerr;
    }
    return E;
}

void toggleIn(std::vector<std::string>& v, const std::string& s) {
    auto it = std::find(v.begin(), v.end(), s);
    if (it != v.end()) v.erase(it);
    else v.push_back(s);
}

void profileSection(App& app, RobotDesc& rd, const RobotInfo* info) {
    static const char* openPart = std::getenv("BRT_PROFILE_OPEN");  // (UI captures: the card open, this part shown)
    sectionLabel("Training profile", openPart != nullptr);
    if (g_card.collapsed) {
        if (app.profilePick.robot == rd.id) app.profilePick = {};
        return;
    }
    PhysicsWorld& w = app.physics;
    ProfileEdit& E = profileFor(app, rd);
    RobotProfile& P = E.p;
    // a shape clicked in the viewport (physics_app): into the part being picked
    if (app.profilePick.robot == rd.id && app.profilePick.geom >= 0) {
        if (E.pickPart >= 0 && E.pickPart < (int)P.parts.size()) {
            std::string body, ref = w.shapeRef(app.profilePick.geom, &body);
            RobotProfile::Part& pt = P.parts[E.pickPart];
            if (app.profilePick.wholeBody && !body.empty()) toggleIn(pt.bodies, body);
            else if (!ref.empty()) toggleIn(pt.geoms, ref);
            E.dirty = true;
        }
        app.profilePick.geom = -1;
    }
    bool picking = app.profilePick.active && app.profilePick.robot == rd.id && E.pickPart >= 0;
    if (picking && (w.simulating() || ImGui::IsKeyPressed(ImGuiKey_Escape))) app.profilePick = {}, picking = false;

    if (!E.status.empty()) {
        ImGui::PushStyleColor(ImGuiCol_Text, ImVec4(1.0f, 0.6f, 0.4f, 1.0f));
        ImGui::TextWrapped("%s", E.status.c_str());
        ImGui::PopStyleColor();
    }
    if (E.file.empty()) note("Guessed from the robot file. Check it, then Save: training tasks use the saved profile.");
    else infoRow("Saved in", "%s%s", std::filesystem::path(E.file).filename().string().c_str(), E.dirty ? " (changed)" : "");
    helpMarker("What this robot is, for training: its base, its motors in groups (legs, arm, wheels, gripper) with how "
               "each is best driven, named parts (feet, hand, base: groups of collision shapes) and the pose it starts "
               "in. Tasks then name a group or a part instead of joints and shapes, so they work for any robot.");
    bool ch = false;

    // ---- base and default pose
    infoRow("Base", "%s", P.floating ? "Moves freely (legs or wheels)" : "Fixed to the world (arm)");
    if (P.floating || P.bodies.empty()) infoRow("Base part", "%s", P.baseBody.c_str());
    else {
        int sel = 0;
        std::vector<const char*> names;
        for (size_t i = 0; i < P.bodies.size(); i++) {
            names.push_back(P.bodies[i].c_str());
            if (P.bodies[i] == P.baseBody) sel = (int)i;
        }
        if (ui::Combo("Base part", &sel, names.data(), (int)names.size())) P.baseBody = P.bodies[sel], ch = true;
        helpMarker("The part the task measures the robot from (its frame).");
    }
    {
        std::vector<std::string> items = P.keyframes;
        char jv[64];
        snprintf(jv, sizeof(jv), "Joint values (%zu set)", P.poseJoints.size());
        items.push_back(jv);
        int sel = (int)items.size() - 1;
        for (size_t i = 0; i < P.keyframes.size(); i++)
            if (P.keyframes[i] == P.keyframe) sel = (int)i;
        std::vector<const char*> names;
        for (const std::string& s : items) names.push_back(s.c_str());
        if (ui::Combo("Default pose", &sel, names.data(), (int)names.size())) {
            P.keyframe = sel < (int)P.keyframes.size() ? P.keyframes[sel] : "";
            ch = true;
        }
        helpMarker("The pose every training episode starts from, and the one joint-position actions move around: a "
                   "keyframe of the robot file, or joint values (Use the current pose).");
        if (ImGui::Button("Use the current pose", ImVec2(-FLT_MIN, 0)) && info) {
            P.keyframe.clear();
            P.poseJoints.clear();
            for (const RobotJoint& j : info->joints)
                if (j.type == 2 || j.type == 3) P.poseJoints.push_back({j.name, w.jointPosition(j)});
            ch = true;
        }
        if (ImGui::IsItemHovered()) ImGui::SetTooltip("The joint values the robot has now (pose it with the Robot tab's joints)");
    }

    // ---- joint groups
    ImGui::Spacing();
    ImGui::TextDisabled("Motor groups");
    int removeGroup = -1;
    for (size_t gi = 0; gi < P.groups.size(); gi++) {
        RobotProfile::Group& g = P.groups[gi];
        int ci = 0;
        for (int k = 0; k < 4; k++)
            if (g.control == kControls[k]) ci = k;
        char label[160];
        snprintf(label, sizeof(label), "%s  (%zu, %s)###group%zu", g.name.c_str(), g.joints.size(), kControlNames[ci], gi);
        if (!subHeader(label)) continue;
        ImGui::PushID((int)gi);
        char nm[64];
        snprintf(nm, sizeof(nm), "%s", g.name.c_str());
        if (ui::InputText("Name", nm, sizeof(nm)) && nm[0]) g.name = nm, ch = true;
        if (ui::Combo("Driven by", &ci, kControlNames, 4)) g.control = kControls[ci], ch = true;
        helpMarker("How the policy drives these motors: Position (servo targets: legs, arms), Speed (wheels), Torque "
                   "(direct force), Gripper (open / close).");
        for (const std::string& j : P.actuatedJoints) {
            bool in = std::find(g.joints.begin(), g.joints.end(), j) != g.joints.end();
            if (ImGui::Checkbox(j.c_str(), &in)) {
                for (RobotProfile::Group& o : P.groups)  // (a motor is in one group)
                    o.joints.erase(std::remove(o.joints.begin(), o.joints.end(), j), o.joints.end());
                if (in) g.joints.push_back(j);
                ch = true;
            }
        }
        if (ImGui::SmallButton("Remove group")) removeGroup = (int)gi;
        ImGui::PopID();
    }
    if (removeGroup >= 0) P.groups.erase(P.groups.begin() + removeGroup), ch = true;
    if (ImGui::Button("Add group")) {
        RobotProfile::Group g;
        g.name = "group" + std::to_string(P.groups.size() + 1);
        P.groups.push_back(g);
        ch = true;
    }
    {
        size_t grouped = 0;
        for (const RobotProfile::Group& g : P.groups) grouped += g.joints.size();
        if (grouped < P.actuatedJoints.size()) {
            ImGui::SameLine();
            ImGui::TextDisabled("%zu motor(s) in no group", P.actuatedJoints.size() - grouped);
        }
    }

    // ---- parts
    ImGui::Spacing();
    ImGui::TextDisabled("Parts");
    int removePart = -1, shownPart = -1;
    for (size_t pi = 0; pi < P.parts.size(); pi++) {
        RobotProfile::Part& pt = P.parts[pi];
        std::vector<int> geoms;
        w.profileShapes(rd.id, pt, geoms);
        char label[160];
        snprintf(label, sizeof(label), "%s  (%zu shape%s)###part%zu", pt.name.c_str(), geoms.size(), geoms.size() == 1 ? "" : "s", pi);
        static bool partOpened = false;
        if (openPart && pt.name == openPart && !partOpened) ImGui::SetNextItemOpen(true), partOpened = true;
        if (!subHeader(label)) {
            if (E.pickPart == (int)pi && picking) app.profilePick = {}, picking = false;
            continue;
        }
        shownPart = (int)pi;
        ImGui::PushID(1000 + (int)pi);
        char nm[64];
        snprintf(nm, sizeof(nm), "%s", pt.name.c_str());
        if (ui::InputText("Name", nm, sizeof(nm)) && nm[0]) {
            for (RobotProfile::Part& o : P.parts)  // (other parts' exclusions follow the rename)
                for (std::string& e : o.exclude)
                    if (e == pt.name) e = nm;
            pt.name = nm, ch = true;
        }
        bool active = picking && E.pickPart == (int)pi;
        if (active) ImGui::PushStyleColor(ImGuiCol_Button, kAccent);
        if (ImGui::Button(active ? "Picking: click the robot (Esc stops)" : "Pick in the viewport", ImVec2(-FLT_MIN, 0))) {
            if (active) app.profilePick = {};
            else {
                app.profilePick = {};
                app.profilePick.robot = rd.id;
                app.profilePick.active = true;
                E.pickPart = (int)pi;
            }
        }
        if (active) ImGui::PopStyleColor();
        if (ImGui::IsItemHovered())
            ImGui::SetTooltip("Click a shape on the robot to add or remove it; Shift+click adds or removes its whole body.\n"
                              "The part's shapes are outlined in orange.");
        int removeBody = -1, removeGeom = -1;
        for (size_t k = 0; k < pt.bodies.size(); k++) {
            ImGui::PushID((int)k);
            if (ImGui::SmallButton("x")) removeBody = (int)k;
            ImGui::SameLine();
            ImGui::Text("%s (whole body)", pt.bodies[k].c_str());
            ImGui::PopID();
        }
        for (size_t k = 0; k < pt.geoms.size(); k++) {
            ImGui::PushID(500 + (int)k);
            if (ImGui::SmallButton("x")) removeGeom = (int)k;
            ImGui::SameLine();
            ImGui::Text("%s", pt.geoms[k].c_str());
            ImGui::PopID();
        }
        if (!pt.bodiesPattern.empty()) ImGui::TextDisabled("bodies matching %s", pt.bodiesPattern.c_str());
        if (!pt.geomsPattern.empty()) ImGui::TextDisabled("shapes matching %s", pt.geomsPattern.c_str());
        if (removeBody >= 0) pt.bodies.erase(pt.bodies.begin() + removeBody), ch = true;
        if (removeGeom >= 0) pt.geoms.erase(pt.geoms.begin() + removeGeom), ch = true;
        if (P.parts.size() > 1) {
            ImGui::TextDisabled("Leave out the shapes of");
            for (size_t o = 0; o < P.parts.size(); o++) {
                if (o == pi) continue;
                bool ex = std::find(pt.exclude.begin(), pt.exclude.end(), P.parts[o].name) != pt.exclude.end();
                if (ImGui::Checkbox(P.parts[o].name.c_str(), &ex)) toggleIn(pt.exclude, P.parts[o].name), ch = true;
                ImGui::SameLine();
            }
            ImGui::NewLine();
        }
        if (ImGui::SmallButton("Remove part")) removePart = (int)pi;
        ImGui::PopID();
    }
    if (removePart >= 0) {
        if (E.pickPart == removePart) app.profilePick = {};
        for (RobotProfile::Part& o : P.parts)
            o.exclude.erase(std::remove(o.exclude.begin(), o.exclude.end(), P.parts[removePart].name), o.exclude.end());
        P.parts.erase(P.parts.begin() + removePart);
        E.pickPart = -1;
        ch = true;
        shownPart = -1;
    }
    if (ImGui::Button("Add part")) {
        RobotProfile::Part pt;
        pt.name = "part" + std::to_string(P.parts.size() + 1);
        P.parts.push_back(pt);
        ch = true;
    }
    // outline: the part being picked, else the open one
    int hi = picking ? E.pickPart : shownPart;
    if (hi >= 0 && hi < (int)P.parts.size()) {
        g_profileHi.robot = rd.id;
        g_profileHi.profile = P;
        g_profileHi.part = hi;
        g_profileHi.frame = ImGui::GetFrameCount();
    }

    // ---- save / guess again
    ImGui::Spacing();
    if (ch) E.dirty = true;
    ImGui::BeginDisabled(!E.dirty && !E.file.empty());
    if (ImGui::Button(E.file.empty() ? "Save profile" : E.dirty ? "Save changes" : "Saved")) {
        std::string err;
        if (profiles::save(rd.path, P, E.file, err)) {
            E.dirty = false;
            E.status.clear();
            app.toast("Saved the training profile: " + std::filesystem::path(E.file).filename().string());
        } else E.status = err;
    }
    ImGui::EndDisabled();
    ImGui::SameLine();
    if (ImGui::Button("Guess again")) {
        std::string err;
        RobotProfile q;
        if (w.guessProfile(rd.path, q, err)) P = q, E.dirty = true, E.pickPart = -1, app.profilePick = {};
        else E.status = err;
    }
    if (ImGui::IsItemHovered()) ImGui::SetTooltip("Replace the profile with a new guess from the robot file (Save keeps it)");
}

// Selection > Robot: its servos, policy, motors, joints, loads and sensors.
void robotPage(App& app) {
    PhysicsWorld& w = app.physics;
    RobotDesc* rd = w.findRobot(app.selectedRobot);
    if (!rd) return;
    const RobotInfo* info = w.robotInfo(rd->id);
    if (!info) {
        sectionLabel("Robot");
        note(w.compiling() || w.error().empty() ? "Loading the robot..." : "The robot failed to load (Object tab: why).");
        return;
    }
    {
        const std::string presetWas = rd->servoPreset;
        servoSection(app, *rd, info);
        if (rd->servoPreset != presetWas && editor::selectionCount(app) > 1) {  // multi-edit
            for (uint32_t id : app.editor.robots)
                if (RobotDesc* o = id != rd->id ? w.findRobot(id) : nullptr) o->servoPreset = rd->servoPreset;
            w.changed();
        }
    }
    policySection(app, *rd);
    demoSection(app, *rd);

    // ---- motors
    char title[64];
    snprintf(title, sizeof(title), "Motors (%zu)", info->actuators.size());
    sectionLabel(title);
    if (info->actuators.empty()) ImGui::TextDisabled("This robot has no actuators.");
    else {
        if (ImGui::Button("Release all")) rd->ctrl.clear();
        helpMarker("Back to no commands: motors give no torque, servos hold the starting pose.");
        ImGui::SameLine();
        ui::Checkbox("Servo gains", &g_showGains);
    }
    for (const RobotActuator& a : info->actuators) {
        ImGui::PushID("act");  // (URDF motors are named after their joints, which have sliders below)
        ImGui::PushID(a.index);
        auto c = rd->ctrl.find(a.name);
        float v = c != rd->ctrl.end() ? c->second : 0.0f;
        if (c == rd->ctrl.end() && a.kind == ActuatorKind::Position && a.joint >= 0) v = w.jointPosition(info->joints[a.joint]);
        float lo = a.limited ? a.lo : -1.0f, hi = a.limited ? a.hi : 1.0f;
        char fmtBuf[64];
        if (w.simulating()) snprintf(fmtBuf, sizeof(fmtBuf), "%%.2f    %.1f", w.actuatorForce(a.index));
        else snprintf(fmtBuf, sizeof(fmtBuf), "%%.2f");  // (forces only mean something while simulating)
        if (ui::SliderFloat(a.name.c_str(), &v, lo, hi, fmtBuf, 0)) {
            rd->ctrl[a.name] = v;
            if (!w.simulating() && a.kind == ActuatorKind::Position && a.joint >= 0) {  // editing: the arm goes there now
                rd->initPose[info->joints[a.joint].name] = v;
                w.changed();
            }
        }
        if (ImGui::IsItemHovered())
            ImGui::SetTooltip("%s\nCommand range %.2f .. %.2f   (right number: force / torque now)", actuatorKindName(a.kind), lo, hi);
        if (g_showGains && (a.kind == ActuatorKind::Position || a.kind == ActuatorKind::Velocity)) {
            glm::vec2 gk(a.kp, a.kv);
            auto g = rd->gains.find(a.name);
            if (g != rd->gains.end()) gk = g->second;
            bool gc = false;
            ImGui::Indent();
            if (a.kind == ActuatorKind::Position) gc |= ui::DragFloat("Stiffness kp", &gk.x, 0.5f, 0.0f, 1e5f, "%.1f");
            gc |= ui::DragFloat("Damping kv", &gk.y, 0.05f, 0.0f, 1e4f, "%.2f");
            ImGui::Unindent();
            if (gc) {
                rd->gains[a.name] = gk;
                w.changed();
            }
        }
        ImGui::PopID();
        ImGui::PopID();
    }

    // ---- joints
    snprintf(title, sizeof(title), "Joints (%zu)", info->joints.size());
    sectionLabel(title);
    for (size_t k = 0; k < info->joints.size(); k++) {
        const RobotJoint& j = info->joints[k];
        ImGui::PushID((int)k);
        if (j.type == 0 || j.type == 1) {
            ImGui::TextDisabled("%s   %s", j.name.c_str(), j.type == 0 ? "floating base (6 DOF)" : "ball joint (3 DOF)");
            ImGui::PopID();
            continue;
        }
        bool hinge = j.type == 3;
        float scale = hinge ? 57.29578f : 1.0f;
        float lo = j.limited ? j.lo : (hinge ? -3.14159f : -1.0f), hi = j.limited ? j.hi : (hinge ? 3.14159f : 1.0f);
        float val = w.jointPosition(j);
        if (!w.simulating()) {
            // editor: set the starting pose
            float d = val * scale;
            if (ui::SliderFloat(j.name.c_str(), &d, lo * scale, hi * scale, hinge ? "%.1f°" : "%.3f m", 0)) {
                rd->initPose[j.name] = d / scale;
                w.changed();
            }
        } else {
            // simulating: drag to move the joint (its servo / motor drives it there, pushing what is in the way);
            // shows the target, and where the joint is now. A trained policy keeps control of its robot.
            const RobotActuator* servo = nullptr;
            for (const RobotActuator& a : info->actuators)
                if (a.joint == (int)k && a.kind == ActuatorKind::Position && !servo) servo = &a;
            float target = val;
            bool held = false;
            if (auto t = rd->jointTarget.find(j.name); t != rd->jointTarget.end()) target = t->second, held = true;
            else if (servo)
                if (auto c = rd->ctrl.find(servo->name); c != rd->ctrl.end()) target = c->second, held = true;
            bool policyDriven = (bool)w.robotPolicy(rd->id);
            ImGui::BeginDisabled(policyDriven);
            float d = target * scale;
            char fb[64];
            if (held) snprintf(fb, sizeof(fb), hinge ? "%%.1f°   now %.1f°" : "%%.3f m   now %.3f m", val * scale);
            else snprintf(fb, sizeof(fb), hinge ? "%%.1f°" : "%%.3f m");
            if (ui::SliderFloat(j.name.c_str(), &d, lo * scale, hi * scale, fb, 0)) {
                if (servo) rd->ctrl[servo->name] = d / scale;
                else rd->jointTarget[j.name] = d / scale;
            }
            ImGui::EndDisabled();
        }
        if (ImGui::IsItemClicked(ImGuiMouseButton_Right) || (ImGui::IsItemHovered() && ImGui::IsMouseDoubleClicked(0))) {
            g_plot = {};
            g_plot.robot = rd->id;
            g_plot.joint = (int)k;
        }
        if (ImGui::IsItemHovered()) ImGui::SetTooltip("Right-click: plot this joint");
        ImGui::PopID();
    }
    if (!w.simulating()) ImGui::TextDisabled("Sliders set the starting pose (right-click a joint to plot it).");
    else if (w.robotPolicy(rd->id)) ImGui::TextDisabled("A trained policy drives this robot: the sliders show its joints.");
    else {
        ImGui::TextDisabled("Drag a joint to move it while simulating.");
        ImGui::SameLine();
        if (ImGui::SmallButton("Let go")) {  // (back to the starting-pose hold)
            rd->jointTarget.clear();
            for (const RobotActuator& a : info->actuators)
                if (a.kind == ActuatorKind::Position) rd->ctrl.erase(a.name);
        }
        if (ImGui::IsItemHovered()) ImGui::SetTooltip("Release the joints you moved: servos go back to holding the starting pose");
    }

    // ---- joint loads: how hard each motor works, against what it can give
    if (w.simulating() && !info->actuators.empty()) {
        sectionLabel("Joint loads");
        for (const RobotActuator& a : info->actuators) {
            const RobotJoint* j = a.joint >= 0 ? &info->joints[a.joint] : nullptr;
            bool slide = j && j->type == 2;
            float f = std::fabs(w.actuatorForce(a.index)), fmax = a.maxForce();
            bool limit = j && w.jointLimitActive(*j), full = fmax > 0.0f && f >= 0.98f * fmax;
            ImGui::PushID(a.index);
            float lw = ui::labelWidth();
            ImVec2 p = ImGui::GetCursorScreenPos();
            ImGui::TextUnformatted(a.name.c_str());
            ImGui::SameLine(lw);
            char ov[96];
            const char* unit = slide ? "N" : "N*m";
            if (fmax > 0.0f) snprintf(ov, sizeof(ov), "%.2f / %.1f %s%s", f, fmax, unit, limit ? "   AT LIMIT" : "");
            else snprintf(ov, sizeof(ov), "%.2f %s%s", f, unit, limit ? "   AT LIMIT" : "");
            ImVec4 bar = full ? ImVec4(0.85f, 0.25f, 0.2f, 1) : limit ? ImVec4(0.9f, 0.6f, 0.15f, 1) : kAccent;
            ImGui::PushStyleColor(ImGuiCol_PlotHistogram, bar);
            ImGui::ProgressBar(fmax > 0.0f ? std::min(f / fmax, 1.0f) : 0.0f, ImVec2(-FLT_MIN, ImGui::GetTextLineHeight() + 4), ov);
            ImGui::PopStyleColor();
            if (ImGui::IsItemHovered())
                ImGui::SetTooltip("%s now gives %.3f %s%s%s", a.name.c_str(), f, unit,
                                  fmax > 0.0f ? "" : " (its model sets no maximum)",
                                  limit ? "\nIts joint is pressed against a limit" : "");
            (void)p;
            ImGui::PopID();
        }
        ImGui::TextDisabled("Torque (N*m) or force (N) each motor gives now, out of its maximum.");
    }

    // ---- plot
    if (g_plot.robot == rd->id && g_plot.joint >= 0 && g_plot.joint < (int)info->joints.size()) {
        const RobotJoint& j = info->joints[g_plot.joint];
        float s = j.type == 3 ? 57.29578f : 1.0f;
        if (w.state() == SimState::Playing) {
            g_plot.values[g_plot.head] = w.jointPosition(j) * s;
            g_plot.head = (g_plot.head + 1) % 300;
            g_plot.count = std::min(g_plot.count + 1, 300);
        }
        snprintf(title, sizeof(title), "Plot: %s", j.name.c_str());
        sectionLabel(title);
        char ov[32];
        snprintf(ov, sizeof(ov), j.type == 3 ? "%.1f°" : "%.3f m", w.jointPosition(j) * s);
        ImGui::PlotLines("##plot", g_plot.values, 300, g_plot.head, ov, FLT_MAX, FLT_MAX,
                         ImVec2(ImGui::GetContentRegionAvail().x, ImGui::GetFontSize() * 4.5f));
    }

    // ---- sensors
    if (!info->sensors.empty()) {
        snprintf(title, sizeof(title), "Sensors (%zu)", info->sensors.size());
        sectionLabel(title);
        for (const RobotSensor& sn : info->sensors) {
            float vals[16];
            int n = w.sensorValues(sn, vals, 16);
            char buf[160];
            int p = 0;
            for (int k = 0; k < n && k < 6 && p < 140; k++) p += snprintf(buf + p, sizeof(buf) - p, "%s%.3f", k ? "  " : "", vals[k]);
            if (n > 6) snprintf(buf + p, sizeof(buf) - p, "  ...");
            if (n == 0) snprintf(buf, sizeof(buf), "-");
            ImGui::TextDisabled("%s", sn.name.c_str());
            ImGui::SameLine(ui::labelWidth());
            ImGui::TextUnformatted(buf);
        }
    }
    profileSection(app, *rd, info);
}

// ------------------------------------------------------------------ training
// A small line chart of one statistic over the run (downsampled to the width).
void statPlot(const char* name, const std::vector<train::Stat>& st, float (*get)(const train::Stat&), const char* fmt) {
    std::vector<float> v;
    if (!st.empty()) {
        size_t n = st.size(), step = std::max<size_t>(1, n / 300);
        for (size_t i = 0; i < n; i += step) v.push_back(get(st[i]));
        v.push_back(get(st.back()));
    }
    char overlay[96];
    if (v.empty()) snprintf(overlay, sizeof(overlay), "%s", name);
    else {
        char val[32];
        snprintf(val, sizeof(val), fmt, v.back());
        snprintf(overlay, sizeof(overlay), "%s  %s", name, val);
    }
    ImGui::PushStyleColor(ImGuiCol_PlotLines, kAccent);
    ImGui::PlotLines((std::string("##") + name).c_str(), v.empty() ? nullptr : v.data(), (int)v.size(), 0, overlay, FLT_MAX, FLT_MAX,
                     ImVec2(ImGui::GetContentRegionAvail().x, ImGui::GetFontSize() * 3.6f));
    ImGui::PopStyleColor();
}

// Microcontroller input: serial connection, the channels it sends (renamable), channel -> joint mappings.
void hardwarePage(App& app) {
    hw::Link& L = app.hardware;
    PhysicsWorld& w = app.physics;

    sectionLabel("Gamepad");
    if (ui::Checkbox("Read a gamepad", &L.gamepad)) L.markDirty();
    helpMarker("A connected game controller gives channels pad.lx / ly / rx / ry (sticks), pad.lt / rt (triggers) and "
               "pad.a, pad.b... (buttons): map them onto joints below like a sensor board's. A robot driven by a trained "
               "policy follows the sticks directly (Robot tab > Policy).");
    if (L.gamepad) {
        if (L.pad.present)
            ImGui::TextColored(ImVec4(0.45f, 0.85f, 0.55f, 1), "%s", (L.pad.name + ": sticks " + std::to_string((int)std::lround(L.pad.lx() * 100)) + " " +
                                                                    std::to_string((int)std::lround(L.pad.ly() * 100)) + " / " +
                                                                    std::to_string((int)std::lround(L.pad.rx() * 100)) + " " +
                                                                    std::to_string((int)std::lround(L.pad.ry() * 100)))
                                                                       .c_str());
        else
            ImGui::TextDisabled("No gamepad found (plug one in: it is picked up at once).");
    }

    sectionLabel("Connection");
    {
        float bw = ImGui::GetFrameHeight();
        ImGui::BeginDisabled(L.connected());
        float full = ImGui::GetContentRegionAvail().x;
        ImGui::SetNextItemWidth(full - bw - ImGui::GetStyle().ItemSpacing.x);
        if (beginCombo("##port", L.port.c_str())) {
            for (const std::string& p : L.ports)
                if (ImGui::Selectable(p.c_str(), p == L.port)) {
                    L.port = p;
                    L.markDirty();
                }
            ImGui::EndCombo();
        }
        ImGui::SameLine();
        if (iconButton("##refresh", ic::Refresh, ImVec2(bw, bw), "Look for serial ports again (after plugging a board in)")) L.refreshPorts();
        const int bauds[] = {9600, 19200, 38400, 57600, 115200, 230400, 460800, 921600};
        int bi = 4;
        for (int i = 0; i < 8; i++)
            if (bauds[i] == L.baud) bi = i;
        const char* names[] = {"9600", "19200", "38400", "57600", "115200", "230400", "460800", "921600"};
        if (ui::Combo("Baud rate", &bi, names, 8)) {
            L.baud = bauds[bi];
            L.markDirty();
        }
        helpMarker("Must match Serial.begin(...) in your sketch.");
        if (ui::Checkbox("DTR", &L.dtr)) L.markDirty();
        helpMarker("Data Terminal Ready. On: boards with native USB (ESP32-S2/S3, Leonardo) send only when it is on. Classic "
                   "ESP32 dev boards use DTR / RTS to reset or enter the boot loader.");
        if (ui::Checkbox("RTS", &L.rts)) L.markDirty();
        helpMarker("Request To Send. Leave off for ESP32 dev boards (on can hold the chip in reset).");
        ImGui::EndDisabled();
        if (!L.connected()) {
            if (ImGui::Button((icon(ic::Connect) + "  Connect").c_str(), ImVec2(-FLT_MIN, ImGui::GetFrameHeight() * 1.15f))) {
                std::string e;
                L.open(e);
            }
        } else if (ImGui::Button((icon(ic::Disconnect) + "  Disconnect").c_str(), ImVec2(-FLT_MIN, ImGui::GetFrameHeight() * 1.15f))) {
            L.close();
        }
        if (!L.status().empty()) {
            bool bad = !L.connected() && L.status() != "Disconnected";
            ImGui::PushStyleColor(ImGuiCol_Text, bad ? ImVec4(1.0f, 0.5f, 0.45f, 1.0f) : ImGui::GetStyleColorVec4(ImGuiCol_TextDisabled));
            ImGui::TextWrapped("%s", L.status().c_str());
            ImGui::PopStyleColor();
        }
        if (L.connected()) {
            ImGui::TextDisabled("%.0f lines / s", L.linesPerSecond());
            for (const std::string& line : L.recentLines()) {
                ImGui::PushStyleColor(ImGuiCol_Text, ImVec4(0.64f, 0.64f, 0.64f, 1.0f));
                ImGui::TextUnformatted(line.size() > 70 ? (line.substr(0, 70) + "...").c_str() : line.c_str());
                ImGui::PopStyleColor();
            }
        }
    }

    char title[64];
    snprintf(title, sizeof(title), "Incoming data (%zu)", L.channels.size());
    sectionLabel(title);
    if (L.channels.empty()) {
        ImGui::TextWrapped("No data yet. Print one line per reading from your board, for example:");
        ImGui::PushStyleColor(ImGuiCol_Text, ImVec4(0.64f, 0.64f, 0.64f, 1.0f));
        ImGui::TextUnformatted("  Serial.printf(\"pot1:%d,pot2:%d\\n\", a, b);");
        ImGui::TextUnformatted("  Serial.println(String(a) + \" \" + b);");
        ImGui::PopStyleColor();
        ImGui::TextDisabled("Named values become channels with those names; plain numbers become ch1, ch2...");
    }
    int removeChannel = -1;
    for (size_t i = 0; i < L.channels.size(); i++) {
        hw::Channel& c = L.channels[i];
        ImGui::PushID((int)i);
        float avail = ImGui::GetContentRegionAvail().x;
        char buf[64];
        snprintf(buf, sizeof(buf), "%s", c.name.c_str());
        ImGui::SetNextItemWidth(avail * 0.38f);
        if (ImGui::InputText("##name", buf, sizeof(buf))) {
            c.name = buf;
            L.markDirty();
        }
        if (ImGui::IsItemHovered()) ImGui::SetTooltip("Name for \"%s\" (as the board sends it)", c.key.c_str());
        ImGui::SameLine();
        float frac = c.hi > c.lo ? (c.value - c.lo) / (c.hi - c.lo) : 0.5f;
        char ov[48];
        if (c.seen) snprintf(ov, sizeof(ov), "%g", c.value);
        else snprintf(ov, sizeof(ov), "no data");
        ImGui::PushStyleColor(ImGuiCol_PlotHistogram, c.seen ? kAccent : ImVec4(0.32f, 0.32f, 0.32f, 1.0f));
        ImGui::ProgressBar(c.seen ? frac : 0.0f, ImVec2(avail * 0.62f - ImGui::GetFrameHeight() - ImGui::GetStyle().ItemSpacing.x * 2, 0), ov);
        ImGui::PopStyleColor();
        if (ImGui::IsItemHovered() && c.seen) ImGui::SetTooltip("Seen since connecting: %g .. %g", c.lo, c.hi);
        ImGui::SameLine();
        if (iconButton("##rm", ic::Close, ImVec2(0, 0), "Forget this channel")) removeChannel = (int)i;
        ImGui::PopID();
    }
    if (removeChannel >= 0) {
        L.channels.erase(L.channels.begin() + removeChannel);
        L.markDirty();
    }

    snprintf(title, sizeof(title), "Joint mapping (%zu)", L.mappings.size());
    sectionLabel(title);
    auto channelLabel = [&](const std::string& key) {
        hw::Channel* c = L.findChannel(key);
        return c && c->name != c->key ? c->name + "  (" + c->key + ")" : key;
    };
    int removeMapping = -1;
    for (size_t i = 0; i < L.mappings.size(); i++) {
        hw::Mapping& m = L.mappings[i];
        ImGui::PushID(1000 + (int)i);
        if (i) {
            ImGui::Dummy(ImVec2(0, 2));
            ImGui::Separator();
            ImGui::Dummy(ImVec2(0, 2));
        }
        if (ImGui::Checkbox("##on", &m.enabled)) L.markDirty();
        ImGui::SameLine();
        ImGui::TextUnformatted((channelLabel(m.channel) + "   " + icon(ic::Arrow) + "   " + (m.joint.empty() ? "(choose a joint)" : m.joint)).c_str());
        ImGui::SameLine(ImGui::GetContentRegionAvail().x + ImGui::GetCursorPosX() - ImGui::GetFrameHeight());
        if (iconButton("##del", ic::Delete, ImVec2(0, 0), "Delete this mapping", true)) removeMapping = (int)i;
        // channel
        if (ui::row("Channel", [&](const char*) {
                bool ch = false;
                if (beginCombo("##ch", channelLabel(m.channel).c_str())) {
                    for (const hw::Channel& c : L.channels)
                        if (ImGui::Selectable(channelLabel(c.key).c_str(), c.key == m.channel)) m.channel = c.key, ch = true;
                    ImGui::EndCombo();
                }
                return ch;
            })) {
            m.started = false;
            L.markDirty();
        }
        // robot and joint
        if (ui::row("Robot", [&](const char*) {
                bool ch = false;
                if (beginCombo("##rb", m.robot.empty() ? "(choose)" : m.robot.c_str())) {
                    for (const RobotDesc& r : w.robots())
                        if (!r.transient && ImGui::Selectable(r.name.c_str(), r.name == m.robot)) m.robot = r.name, ch = true;
                    ImGui::EndCombo();
                }
                return ch;
            }))
            L.markDirty();
        const RobotInfo* info = nullptr;
        for (const RobotDesc& r : w.robots())
            if (r.name == m.robot && !r.transient) info = w.robotInfo(r.id);
        if (ui::row("Joint", [&](const char*) {
                bool ch = false;
                if (beginCombo("##jt", m.joint.empty() ? "(choose)" : m.joint.c_str())) {
                    if (info)
                        for (const RobotJoint& j : info->joints)
                            if ((j.type == 2 || j.type == 3) && ImGui::Selectable(j.name.c_str(), j.name == m.joint)) {
                                m.joint = j.name;
                                m.outMin = j.limited ? j.lo : (j.type == 3 ? -3.14159f : -0.5f);
                                m.outMax = j.limited ? j.hi : (j.type == 3 ? 3.14159f : 0.5f);
                                m.started = false;
                                ch = true;
                            }
                    ImGui::EndCombo();
                }
                return ch;
            }))
            L.markDirty();
        bool slide = false;
        if (info)
            for (const RobotJoint& j : info->joints)
                if (j.name == m.joint) slide = j.type == 2;
        // ranges
        if (ui::DragFloat2("Input range", &m.inMin, 1.0f, -1e6f, 1e6f, "%.0f")) L.markDirty();
        helpMarker("Channel values that map to the two ends of the joint range (e.g. 0 and 4095 for an ESP32 ADC).");
        ImGui::BeginDisabled(m.learning);
        ImGui::EndDisabled();
        {
            float bwid = (ImGui::GetContentRegionAvail().x - ImGui::GetStyle().ItemSpacing.x) * 0.5f;
            ImGui::Dummy(ImVec2(ui::labelWidth() - ImGui::GetStyle().ItemSpacing.x, 0));
            ImGui::SameLine();
            bwid = (ImGui::GetContentRegionAvail().x - ImGui::GetStyle().ItemSpacing.x) * 0.5f;
            if (m.learning) ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(kAccent.x, kAccent.y, kAccent.z, 0.55f));
            if (ImGui::Button(m.learning ? "Learning... (stop)" : "Learn range", ImVec2(bwid, 0))) {
                m.learning = !m.learning;
                m.started = false;
                L.markDirty();
            }
            if (m.learning) ImGui::PopStyleColor();
            if (ImGui::IsItemHovered()) ImGui::SetTooltip("Move the input through its whole range, then stop: the input range follows.");
            ImGui::SameLine();
            if (ImGui::Checkbox("Invert", &m.invert)) L.markDirty();
        }
        float sc = slide ? 1.0f : 57.29578f;
        float out[2] = {m.outMin * sc, m.outMax * sc};
        if (ui::DragFloat2(slide ? "Joint range (m)" : "Joint range (deg)", out, slide ? 0.001f : 0.5f, -1e4f, 1e4f, slide ? "%.3f" : "%.1f")) {
            m.outMin = out[0] / sc;
            m.outMax = out[1] / sc;
            L.markDirty();
        }
        helpMarker("Joint position at the low and high end of the input range (limited to the joint's own limits).");
        if (ui::Checkbox("Rate mode (hold to move)", &m.rate)) {
            m.started = false;
            L.markDirty();
        }
        helpMarker("Off: the input sets the joint's position (a potentiometer, a slider). On: the input's offset from the "
                   "middle of its range moves the joint, faster the further it is (a gamepad stick: hold to move, let "
                   "go and the joint stays).");
        if (m.rate) {
            float sp = m.rateSpeed * sc;
            if (ui::SliderFloat("Speed", &sp, 0.01f * sc, 4.0f * sc, slide ? "%.3f m/s" : "%.0f deg/s", ImGuiSliderFlags_Logarithmic)) {
                m.rateSpeed = sp / sc;
                L.markDirty();
            }
        } else if (ui::SliderFloat("Smoothing", &m.smoothing, 0.0f, 0.5f, "%.2f s", 0))
            L.markDirty();
        if (!m.rate) helpMarker("Filters jitter from the sensor; larger is smoother but lags.");
        if (!m.status.empty() && m.status != "off") {
            ImGui::PushStyleColor(ImGuiCol_Text, ImVec4(1.0f, 0.62f, 0.38f, 1.0f));
            ImGui::TextWrapped("%s", m.status.c_str());
            ImGui::PopStyleColor();
        } else if (m.started) {
            ImGui::TextDisabled("Now: %.1f %s", m.current * sc, slide ? "m" : "deg");
        }
        ImGui::PopID();
    }
    if (removeMapping >= 0) {
        L.mappings.erase(L.mappings.begin() + removeMapping);
        L.markDirty();
    }
    if (ImGui::Button(std::string("+  Add mapping").c_str(), ImVec2(-FLT_MIN, 0))) {
        hw::Mapping m;
        for (const hw::Channel& c : L.channels) {  // first channel not mapped yet
            bool used = false;
            for (const hw::Mapping& o : L.mappings) used |= o.channel == c.key;
            if (!used) {
                m.channel = c.key;
                break;
            }
        }
        if (m.channel.empty() && !L.channels.empty()) m.channel = L.channels.front().key;
        const RobotDesc* rd = w.findRobot(app.selectedRobot);
        if (!rd)
            for (const RobotDesc& r : w.robots())
                if (!r.transient) rd = &r;
        if (rd) m.robot = rd->name;
        if (hw::Channel* c = L.findChannel(m.channel); c && c->hi > c->lo) m.inMin = c->lo, m.inMax = c->hi;
        if (m.channel.rfind("pad.", 0) == 0) {  // a gamepad: sticks -1..1 in rate mode, triggers / buttons 0..1
            bool stick = m.channel == "pad.lx" || m.channel == "pad.ly" || m.channel == "pad.rx" || m.channel == "pad.ry";
            m.inMin = stick ? -1.0f : 0.0f, m.inMax = 1.0f, m.rate = stick, m.smoothing = 0.0f;
        }
        L.mappings.push_back(m);
        L.markDirty();
    }
    helpMarker("Map a channel onto a robot joint. While editing, the joint's starting pose follows the input; while "
               "simulating, its position motor does.");
}

#include "gui_task_editor.inc"

void trainingPage(App& app) {
    train::Training& tr = app.training;
    static bool scanned = false;
    static std::string message;
    static char saveName[64] = "";
    if (!scanned) {
        scanned = true;
        tr.scanTasks();
        tr.scanRuns();
        std::string err;
        if (!tr.taskFiles.empty() && tr.taskIndex < 0 && !tr.loadTask(0, err)) message = err;
    }
    bool busy = tr.busy();
    train::TaskSettings& t = tr.task;

    // ---- task
    sectionLabel("Task");
    if (tr.taskFiles.empty()) {
        ImGui::TextDisabled("No task files in %s\\tasks", tr.root.c_str());
        return;
    }
    std::vector<const char*> names;
    for (const std::string& f : tr.taskFiles) names.push_back(f.c_str());
    int sel = tr.taskIndex;
    ImGui::BeginDisabled(busy);
    if (ui::Combo("Task", &sel, names.data(), (int)names.size()) && sel != tr.taskIndex) {
        std::string err;
        if (!tr.loadTask(sel, err)) message = err;
        snprintf(saveName, sizeof(saveName), "%s", tr.task.name.c_str());
    }
    ImGui::EndDisabled();
    {  // a new task: blank or a copy of another, for a robot of the scene or a robot file
        static char newName[64] = "";
        static int robotPick = 0, fromPick = 0;
        ImGui::BeginDisabled(busy);
        if (ImGui::Button("+  New task", ImVec2(-FLT_MIN, 0))) {
            ImGui::OpenPopup("newtask");
            snprintf(newName, sizeof(newName), "my_task");
        }
        ImGui::EndDisabled();
        helpMarker("Make a task for any robot: start blank or from a copy of another task, then shape its behaviour below.");
        if (ImGui::BeginPopup("newtask")) {
            std::vector<std::string> robots;  // robot files: the scene's, the tasks', the project's robots folder
            auto addRobot = [&](std::string r) {
                std::error_code ec;
                std::filesystem::path rel = std::filesystem::relative(r, tr.root, ec);
                if (!ec && !rel.empty() && rel.string().rfind("..", 0) != 0) r = rel.string();
                std::replace(r.begin(), r.end(), '\\', '/');
                if (!r.empty() && std::find(robots.begin(), robots.end(), r) == robots.end()) robots.push_back(r);
            };
            for (const RobotDesc& r : app.physics.robots())
                if (!r.transient && !r.path.empty()) addRobot(r.path);
            if (!t.robot.empty()) addRobot(t.robot);
            std::error_code ec;
            for (const auto& e : std::filesystem::directory_iterator(std::filesystem::path(tr.root) / "robots", ec))
                if (e.path().extension() == ".xml" || e.path().extension() == ".urdf") addRobot(e.path().string());
            std::vector<const char*> rn, fn{"Blank"};
            for (const std::string& r : robots) rn.push_back(r.c_str());
            for (const std::string& f : tr.taskFiles) fn.push_back(f.c_str());
            robotPick = std::clamp(robotPick, 0, std::max(0, (int)rn.size() - 1));
            fromPick = std::clamp(fromPick, 0, (int)fn.size() - 1);
            ImGui::SetNextItemWidth(ImGui::GetFontSize() * 22);
            ImGui::InputText("Name", newName, sizeof(newName));
            ImGui::SetNextItemWidth(ImGui::GetFontSize() * 22);
            if (!rn.empty()) ImGui::Combo("Robot", &robotPick, rn.data(), (int)rn.size());
            else ImGui::TextDisabled("No robot: add one to the scene first.");
            ImGui::SetNextItemWidth(ImGui::GetFontSize() * 22);
            ImGui::Combo("Start from", &fromPick, fn.data(), (int)fn.size());
            if (ImGui::IsItemHovered())
                ImGui::SetTooltip("Blank: the robot's motors as position servos, its basic senses and a smoothness penalty.\n"
                                  "A task: a copy of its rewards, goals and settings for this robot (parts and groups the "
                                  "robot does not have show as errors to fix).");
            ImGui::BeginDisabled(rn.empty() || !newName[0]);
            if (ImGui::Button("Create", ImVec2(ImGui::GetFontSize() * 8, 0))) {
                std::string err;
                if (tr.newTask(std::string(newName) + ".json", robots[robotPick], fromPick ? tr.taskFiles[fromPick - 1] : "", err)) {
                    snprintf(saveName, sizeof(saveName), "%s", tr.task.name.c_str());
                    message = "Made tasks/" + std::string(newName) + ".json";
                    ImGui::CloseCurrentPopup();
                } else
                    message = err;
            }
            ImGui::EndDisabled();
            ImGui::EndPopup();
        }
    }
    if (!t.description.empty() && t.format < 2) ImGui::TextWrapped("%s", t.description.c_str());
    ImGui::TextDisabled("Robot: %s", t.robot.c_str());
    if (!t.blocks.empty()) {
        ImGui::PushStyleColor(ImGuiCol_Text, ImGui::GetStyleColorVec4(ImGuiCol_TextDisabled));
        ImGui::TextWrapped("Building blocks: %s", t.blocks.c_str());
        ImGui::PopStyleColor();
        helpMarker("The task is made of building blocks (observations, actions, commands, rewards, end conditions, "
                   "randomization events), all editable below in Task settings.");
    }

    // ---- run
    sectionLabel("Run");
    ImGui::BeginDisabled(busy);
    ui::SliderInt("Robots training", &tr.envs, 64, 4096, "%d", ImGuiSliderFlags_Logarithmic);
    helpMarker("How many copies learn at once. More gives smoother learning per iteration; your 6 cores step about "
               "8,000 robot-steps per second in total either way.");
    ui::SliderFloat("Time limit", &tr.minutes, 0.0f, 240.0f, tr.minutes <= 0.0f ? "until Stop" : "%.0f min", ImGuiSliderFlags_Logarithmic);
    ui::SliderInt("Robots shown live", &tr.viewRobots, 0, 16);
    ImGui::EndDisabled();
    {
        const char* modes[] = {"Smooth slow motion", "Real speed (replay)"};
        ui::Combo("Live view", &tr.viewMode, modes, 2);
        helpMarker("Training steps every robot at once, so each one moves slower than real time and pauses while the "
                   "network learns. Smooth: an even slow motion, a moment behind, without the pauses. Real speed: the "
                   "last seconds of motion replayed at real time, over and over (a few seconds old).");
        if (busy && tr.viewCount() > 0 && tr.viewSpeed() > 0.0f) {
            if (tr.viewMode == 0)
                ImGui::TextDisabled("Each robot learns at %.2fx real time (%.0fx slow motion)", tr.viewSpeed(), 1.0f / tr.viewSpeed());
            else
                ImGui::TextDisabled("Replaying at real time, %.1f s behind the newest step", tr.viewLag());
        }
    }
    ui::Checkbox("Keep them in place", &tr.viewInPlace);
    helpMarker("On: the shown robots stay on their spot like on a treadmill, so you can watch their gait. Off: they walk "
               "around as they do in training. (Training runs every robot at once, so they move in slow motion.)");
    ui::Checkbox("Train with Electro's physics", &tr.engineModel);
    helpMarker("The trainer uses the robot exactly as Electro simulates it (Electro's floor, time step, solver and "
               "contact settings, URDF fixes, servos and collision shapes), so a policy behaves the same when you play it "
               "here. Off: the robot file with the task's own physics settings (older runs).");
    {
        const char* uses[] = {"All cores (fastest)", "All but one core", "Half the cores (coolest)"};
        ui::Combo("CPU use", &tr.cpuUse, uses, 3);
        helpMarker("How many CPU cores step the training robots. All cores trains fastest but keeps the CPU at full load "
                   "and heat. All but one (default) leaves a core to Windows and Electro. Half the cores: much less heat, "
                   "for a PC that overheats or crashes under full load. The trainer always runs at below-normal priority, "
                   "so the rest of the PC stays responsive.");
    }
    ui::Checkbox("Cap the viewport at 60 fps", &tr.lowViewportRate);
    helpMarker("While training, redraw at most 60 times a second so the CPU cores go to the training robots (an "
               "uncapped viewport slowed training about 6x; 60 fps costs it nothing measurable).");
    float bw = ImGui::GetContentRegionAvail().x;
    if (!busy) {
        ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.18f, 0.55f, 0.30f, 1));
        if (ImGui::Button((icon(ic::Play) + "  Start training").c_str(), ImVec2(bw, ImGui::GetFrameHeight() * 1.3f))) {
            std::string err;
            message = tr.start(app, err) ? "" : err;
        }
        ImGui::PopStyleColor();
    } else {
        ImGui::BeginDisabled(tr.state() == train::State::Stopping);
        ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.60f, 0.24f, 0.20f, 1));
        if (ImGui::Button((icon(ic::Stop) + "  Stop and save").c_str(), ImVec2(bw, ImGui::GetFrameHeight() * 1.3f))) tr.stop();
        ImGui::PopStyleColor();
        ImGui::EndDisabled();
    }
    if (!message.empty()) ImGui::TextColored(ImVec4(1.0f, 0.75f, 0.3f, 1), "%s", message.c_str());
    if (!tr.statusText().empty()) {
        ImVec4 col = tr.state() == train::State::Failed ? ImVec4(1, 0.45f, 0.4f, 1)
                     : busy                           ? ImVec4(0.4f, 0.9f, 0.55f, 1)
                                                      : ImVec4(0.78f, 0.78f, 0.78f, 1);
        ImGui::PushStyleColor(ImGuiCol_Text, col);
        ImGui::TextWrapped("%s", tr.statusText().c_str());
        ImGui::PopStyleColor();
    }
    const auto& st = tr.stats();
    if (!st.empty()) {
        const train::Stat& s = st.back();
        int sec = (int)s.elapsed;
        ImGui::TextDisabled("Iteration %d · %.2f M steps · %.0f steps/s · %d:%02d", s.it, s.steps / 1e6, s.sps, sec / 60, sec % 60);
        statPlot("Reward per step", st, [](const train::Stat& x) { return x.reward; }, "%.3f");
        statPlot("Episode length", st, [](const train::Stat& x) { return x.eplen; }, "%.1f s");
        if (s.success >= 0.0f) statPlot("Success", st, [](const train::Stat& x) { return std::max(x.success, 0.0f) * 100.0f; }, "%.0f %%");
        if (t.hasVelocity) statPlot("Speed error", st, [](const train::Stat& x) { return x.speedErr; }, "%.2f m/s");
        statPlot("Falls", st, [](const train::Stat& x) { return x.falls * 100.0f; }, "%.0f %%");
        for (const auto& [k, v] : tr.curriculum()) {
            ImGui::TextDisabled("Curriculum: %s", k.c_str());
            ImGui::SameLine(ui::labelWidth());
            ImGui::Text("%.3g", v);
        }
        if (!tr.curriculum().empty())
            helpMarker("Settings the curriculum changes as the robots get better (the task's \"curriculum\"): their value now.");
        if (!tr.terms().empty() && ImGui::TreeNode("Reward terms (per second)")) {
            for (const auto& [k, v] : tr.terms()) {
                ImGui::TextDisabled("%s", k.c_str());
                ImGui::SameLine(ui::labelWidth());
                ImGui::TextColored(v >= 0 ? ImVec4(0.55f, 0.85f, 0.6f, 1) : ImVec4(0.95f, 0.6f, 0.5f, 1), "%+.4f", v);
            }
            ImGui::TreePop();
        }
    }
    bool showLog = tr.state() == train::State::Failed || tr.state() == train::State::Starting;
    if (!tr.logTail().empty() && (showLog || ImGui::TreeNode("Trainer output"))) {
        for (const std::string& l : tr.logTail()) ImGui::TextDisabled("%s", l.c_str());
        if (!showLog) ImGui::TreePop();
    }
    if (!busy && tr.viewCount() > 0) {
        if (ImGui::Button("Remove the shown robots")) tr.removeViewRobots(app);
    }

    // ---- task settings (collapsible; locked while training)
    sectionLabel(tr.taskDirty ? "Task settings (changed)" : "Task settings");
    bool ch = false;
    if (t.format >= 2) {
        taskEditor(app, busy);
        ImGui::BeginDisabled(busy);
    } else {
    ImGui::BeginDisabled(busy);
    if (t.hasVelocity && subHeader("Commands")) {
        helpMarker("What the robot is asked to do. Every few seconds each robot gets a new random target speed from these "
                   "ranges; it learns to follow any of them.");
        ch |= ui::DragFloat2("Forward speed", t.velX, 0.01f, -3.0f, 3.0f, "%.2f m/s");
        ch |= ui::DragFloat2("Sideways speed", t.velY, 0.01f, -2.0f, 2.0f, "%.2f m/s");
        ch |= ui::DragFloat2("Turning speed", t.yawRate, 0.01f, -4.0f, 4.0f, "%.2f rad/s");
        ch |= ui::SliderFloat("Standing share", &t.zeroProb, 0.0f, 1.0f, "%.2f");
        helpMarker("Share of targets that ask the robot to stand still.");
        ch |= ui::SliderFloat("New target every", &t.resampleS, 1.0f, 30.0f, "%.1f s");
    }
    if (subHeader("Rewards")) {
        helpMarker("Each term is scored every step and multiplied by its weight. Positive weights are goals, negative ones "
                   "are penalties. Raise a weight to make that behaviour matter more.");
        for (auto& [name, w] : t.rewardWeights) {
            float speed = std::max(std::fabs(w) * 0.02f, 1e-6f);
            ch |= ui::DragFloat(name.c_str(), &w, speed, -100.0f, 100.0f, std::fabs(w) < 0.001f && w != 0.0f ? "%.2e" : "%.3f");
        }
    }
    if (subHeader("Control")) {
        if (t.hasJointAction) {
            ch |= ui::DragFloat("Motor stiffness (kp)", &t.kp, 0.2f, 1.0f, 500.0f, "%.1f");
            ch |= ui::DragFloat("Motor damping (kd)", &t.kd, 0.01f, 0.0f, 20.0f, "%.2f");
            ch |= ui::DragFloat("Action scale", &t.actionScale, 0.005f, 0.01f, 2.0f, "%.3f rad");
            helpMarker("How far one unit of the network's output moves a joint target from the standing pose.");
        }
        float hz = 1.0f / std::max(t.controlDt, 1e-4f), ms = t.physicsDt * 1000.0f;
        if (ui::SliderFloat("Control rate", &hz, 10.0f, 200.0f, "%.0f Hz")) {
            t.controlDt = 1.0f / hz;
            ch = true;
        }
        if (ui::SliderFloat("Physics step", &ms, 0.5f, 8.0f, "%.1f ms")) {
            t.physicsDt = ms / 1000.0f;
            ch = true;
        }
    }
    if (subHeader("Episodes and robustness")) {
        ch |= ui::DragFloat("Episode length", &t.episodeS, 0.5f, 2.0f, 120.0f, "%.0f s");
        if (t.hasTilt) ch |= ui::DragFloat("Fall when tilted over", &t.maxTiltDeg, 1.0f, 10.0f, 180.0f, "%.0f°");
        if (t.hasFriction) ch |= ui::DragFloat2("Ground friction", t.friction, 0.01f, 0.0f, 3.0f, "%.2f");
        if (t.hasMass) ch |= ui::DragFloat2("Extra body mass", t.addedMass, 0.05f, -10.0f, 20.0f, "%.1f kg");
        ch |= ui::Checkbox("Random pushes", &t.pushes);
        if (t.pushes) {
            ch |= ui::DragFloat2("Push every", t.pushInterval, 0.1f, 0.5f, 60.0f, "%.1f s");
            ch |= ui::DragFloat("Push strength", &t.pushSpeed, 0.01f, 0.0f, 3.0f, "%.2f m/s");
        }
    }
    }  // (format 1)
    if (ch) tr.taskDirty = true;
    if (saveName[0] == 0) snprintf(saveName, sizeof(saveName), "%s", t.name.c_str());
    ImGui::BeginDisabled(!tr.taskDirty);
    if (ImGui::Button(tr.taskDirty ? "Save changes" : "Saved")) {
        std::string err;
        message = tr.saveTask(tr.taskFiles[tr.taskIndex], err) ? "Saved " + tr.taskFiles[tr.taskIndex] : err;
    }
    ImGui::EndDisabled();
    ImGui::SameLine();
    ImGui::SetNextItemWidth(ImGui::GetFontSize() * 7);
    ImGui::InputText("##saveas", saveName, sizeof(saveName));
    ImGui::SameLine();
    ImGui::BeginDisabled(saveName[0] == 0);
    if (ImGui::Button("Save as new task")) {
        std::string err;
        message = tr.saveTask(std::string(saveName) + ".json", err) ? std::string("Saved tasks/") + saveName + ".json" : err;
    }
    ImGui::EndDisabled();
    ImGui::EndDisabled();
    if (tr.taskDirty && !busy) ImGui::TextDisabled("Start saves the changes into the task file.");

    // ---- runs
    sectionLabel("Runs");
    if (ImGui::Button("Refresh")) tr.scanRuns();
    ImGui::SameLine();
    if (ImGui::Button("TensorBoard")) tr.openTensorBoard();
    helpMarker("Opens TensorBoard in your browser with every run's curves (it takes a few seconds to start).");
    if (!tr.clipStatus.empty()) ImGui::TextDisabled("%s", tr.clipStatus.c_str());
    if (!tr.policyStatus.empty()) ImGui::TextDisabled("%s", tr.policyStatus.c_str());
    if (!tr.evalStatus.empty()) ImGui::TextDisabled("%s", tr.evalStatus.c_str());
    if (tr.runs.empty()) ImGui::TextDisabled("No runs yet.");
    int shown = 0;
    for (const train::Run& r : tr.runs) {
        if (shown >= 12) break;
        ImGui::PushID(r.dir.c_str());
        if (shown++) {  // one block per run, divided by a rule
            ImGui::Dummy(ImVec2(0, 1));
            ImGui::Separator();
            ImGui::Dummy(ImVec2(0, 1));
        }
        {  // title line: task, date, then the iteration as a badge on the right
            size_t gap = r.label.find("   ");
            std::string task = gap == std::string::npos ? r.label : r.label.substr(0, gap);
            std::string date = gap == std::string::npos ? "" : r.label.substr(gap + 3);
            ImGui::TextUnformatted(task.c_str());
            ImGui::SameLine();
            ImGui::TextDisabled("%s", date.c_str());
            char badge[32];
            snprintf(badge, sizeof(badge), "it %d", r.latestIt);
            float bw = ImGui::CalcTextSize(badge).x;
            ImGui::SameLine(ImGui::GetContentRegionMax().x - bw);
            ImGui::TextColored(r.policy.empty() ? ImVec4(0.58f, 0.58f, 0.58f, 1) : ImVec4(0.95f, 0.95f, 0.95f, 1.0f), "%s", badge);
            if (ImGui::IsItemHovered()) ImGui::SetTooltip(r.policy.empty() ? "Latest checkpoint (not exported for the engine yet)" : "Latest checkpoint (ready to drive)");
        }
        float sp = ImGui::GetStyle().ItemSpacing.x;
        float qw = (ImGui::GetContentRegionAvail().x - sp * 3) / 4;
        ImGui::BeginDisabled(tr.exportBusy() || tr.busy());
        if (ImGui::Button("Drive", ImVec2(qw, 0))) {
            std::string err;
            if (!tr.driveInScene(app, r, err)) message = err;
        }
        ImGui::EndDisabled();
        if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled))
            ImGui::SetTooltip("Adds the robot where you are looking, driven by this run's policy, and plays.\nW / S forward and back, A / D turn, Q / E sideways, Shift faster.");
        ImGui::SameLine();
        ImGui::BeginDisabled(tr.clipBusy());
        if (ImGui::Button("Clip", ImVec2(qw, 0))) {
            std::string err;
            if (!tr.renderClip(r.latest, err)) message = err;
        }
        ImGui::EndDisabled();
        if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled)) ImGui::SetTooltip("Render a labelled clip of six robots (play.py)");
        ImGui::SameLine();
        ImGui::BeginDisabled(!r.hasClip);
        if (ImGui::Button("Open clip", ImVec2(qw, 0))) tr.openPath(r.clip);
        ImGui::EndDisabled();
        ImGui::SameLine();
        if (ImGui::Button("Folder", ImVec2(qw, 0))) tr.openPath(r.dir);
        float hw = (ImGui::GetContentRegionAvail().x - sp) / 2;
        ImGui::BeginDisabled(tr.busy());
        if (ImGui::Button("Continue training", ImVec2(hw, 0))) {
            std::string err;
            message = tr.continueRun(app, r, err) ? "" : err;
        }
        ImGui::EndDisabled();
        if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled))
            ImGui::SetTooltip("Train this run's task further from its latest checkpoint, with the task as it is now (changed "
                              "rewards apply); a curriculum goes on from the level it reached.");
        ImGui::SameLine();
        ImGui::BeginDisabled(tr.evalBusy());
        if (ImGui::Button("Evaluate", ImVec2(hw, 0))) {
            std::string err;
            if (!tr.evaluate(r, err)) message = err;
        }
        ImGui::EndDisabled();
        if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled))
            ImGui::SetTooltip("Run the latest checkpoint on 64 robots for 30 s: how often they succeed, fail or run out of time, "
                              "and how well they follow their commands.");
        if (!r.evaluation.empty()) {
            ImGui::PushStyleColor(ImGuiCol_Text, ImVec4(0.72f, 0.78f, 0.72f, 1));
            ImGui::TextWrapped("%s", r.evaluation.c_str());
            ImGui::PopStyleColor();
        }
        ImGui::PopID();
    }
}

// ------------------------------------------------------------------ outliner
// Every object and robot, in groups (folders) or loose; robots open to their joints. Click selects (Ctrl+click
// adds / removes, Shift+click a range), double-click or F2 renames, the eye hides, dragging rows onto a group
// moves them into it (onto a loose row or the empty space below: out of it), right-click for the rest.
std::unordered_map<uint64_t, ImVec2> g_spots;  // tests: where rows / buttons were drawn last frame
// what: 0 object row, 1 robot row, 2 object eye, 3 robot eye, 4 group row (id = its index), 5 context menu
// item (id 0 Rename, 1 Delete, 2 Group), 6 the empty space below the rows
void spot(int what, uint32_t id) {
    ImVec2 a = ImGui::GetItemRectMin(), b = ImGui::GetItemRectMax();
    float x = what == 0 ? a.x + 40 : what == 1 || what == 4 ? a.x + 100 : (a.x + b.x) * 0.5f;  // (names: past the arrow)
    g_spots[((uint64_t)what << 32) | id] = ImVec2(x, (a.y + b.y) * 0.5f);
}

struct OutlinerState {
    char filter[64] = "";
    uint32_t renameBody = 0, renameRobot = 0;
    bool renamingFolder = false;
    std::string renameFolderName;
    char renameBuf[128] = "";
    bool renameFocus = false;
    uint32_t anchorBody = 0, anchorRobot = 0;  // Shift+click ranges start here
};
OutlinerState g_out;
struct OutItem {
    uint32_t body = 0, robot = 0;
};
constexpr const char* kOutDrag = "ELECTRO_OUTLINER_ITEM";

size_t nRobotsShown(const App& app) {
    size_t n = 0;
    for (const RobotDesc& r : app.physics.robots()) n += !r.transient;
    return n;
}

bool filterMatch(const std::string& name) {
    if (!g_out.filter[0]) return true;
    std::string a = name, b = g_out.filter;
    for (char& c : a) c = (char)tolower((unsigned char)c);
    for (char& c : b) c = (char)tolower((unsigned char)c);
    return a.find(b) != std::string::npos;
}

bool itemSelected(const App& app, uint32_t body, uint32_t robot) {
    return body ? editor::isSelectedBody(app, body) : editor::isSelectedRobot(app, robot);
}

void beginRename(App& app, uint32_t body, uint32_t robot) {
    PhysicsWorld& w = app.physics;
    const std::string* name = nullptr;
    if (const PhysicsObject* o = body ? w.find(body) : nullptr) name = &o->name;
    else if (const RobotDesc* r = robot ? w.findRobot(robot) : nullptr) name = &r->name;
    if (!name) return;
    g_out.renamingFolder = false;
    g_out.renameBody = body;
    g_out.renameRobot = body ? 0 : robot;
    snprintf(g_out.renameBuf, sizeof(g_out.renameBuf), "%s", name->c_str());
    g_out.renameFocus = true;
}

void beginRenameFolder(const std::string& folder) {
    g_out.renamingFolder = true;
    g_out.renameFolderName = folder;
    g_out.renameBody = g_out.renameRobot = 0;
    snprintf(g_out.renameBuf, sizeof(g_out.renameBuf), "%s", folder.c_str());
    g_out.renameFocus = true;
}

// The inline name field of the row being renamed (an item, or a group when `folder` is given); true while shown.
bool renameField(App& app, uint32_t body, uint32_t robot, const std::string* folder = nullptr) {
    bool mine = folder ? g_out.renamingFolder && g_out.renameFolderName == *folder
                       : !g_out.renamingFolder && (body ? g_out.renameBody == body : robot && g_out.renameRobot == robot && !g_out.renameBody);
    if (!mine) return false;
    ImGui::SetNextItemWidth(-FLT_MIN);
    if (g_out.renameFocus) ImGui::SetKeyboardFocusHere();
    g_out.renameFocus = false;
    ImGui::InputText("##rename", g_out.renameBuf, sizeof(g_out.renameBuf), ImGuiInputTextFlags_AutoSelectAll);
    if (ImGui::IsItemDeactivated()) {
        if (!ImGui::IsKeyPressed(ImGuiKey_Escape) && g_out.renameBuf[0]) {
            if (folder) editor::renameFolder(app, *folder, g_out.renameBuf);
            else if (PhysicsObject* o = body ? app.physics.find(body) : nullptr) o->name = g_out.renameBuf;
            else if (RobotDesc* r = robot ? app.physics.findRobot(robot) : nullptr) r->name = g_out.renameBuf;
        }
        g_out.renameBody = g_out.renameRobot = 0;
        g_out.renamingFolder = false;
    }
    return true;
}

// Dragging rows: the dragged row (and, if it is selected, the rest of the selection) goes into `folder`.
void dragSource(const App& app, uint32_t body, uint32_t robot, const std::string& name) {
    if (!ImGui::BeginDragDropSource()) return;
    OutItem it{body, robot};
    ImGui::SetDragDropPayload(kOutDrag, &it, sizeof(it));
    int n = itemSelected(app, body, robot) ? editor::selectionCount(app) : 1;
    if (n > 1) ImGui::Text("%d items", n);
    else ImGui::TextUnformatted(name.c_str());
    ImGui::EndDragDropSource();
}
void dropInto(App& app, const std::string& folder) {
    if (!ImGui::BeginDragDropTarget()) return;
    if (const ImGuiPayload* p = ImGui::AcceptDragDropPayload(kOutDrag)) {
        OutItem it = *(const OutItem*)p->Data;
        if (!itemSelected(app, it.body, it.robot)) editor::select(app, it.body, it.robot);
        editor::moveToFolder(app, folder);
    }
    ImGui::EndDragDropTarget();
}

// Right-click menu of an item row (the item joins the selection first).
void outlinerContext(App& app, uint32_t body, uint32_t robot, bool hidden, const std::string& folder) {
    if (!ImGui::BeginPopupContextItem("##ctx")) return;
    if (!itemSelected(app, body, robot)) editor::select(app, body, robot);
    bool sim = app.physics.simulating();
    if (ImGui::MenuItem("Rename", "F2")) beginRename(app, body, robot);
    spot(5, 0);
    if (ImGui::MenuItem("Focus", "F")) editor::focusSelection(app);
    ImGui::Separator();
    if (ImGui::MenuItem("Group", "Ctrl+G")) editor::groupSelection(app);
    spot(5, 2);
    if (!folder.empty() && ImGui::MenuItem("Remove from group", "Ctrl+Shift+G")) editor::moveToFolder(app, "");
    std::vector<std::string> fs = editor::folders(app);
    if (!fs.empty() && ImGui::BeginMenu("Move to group")) {
        for (const std::string& f : fs)
            if (ImGui::MenuItem(f.c_str(), nullptr, f == folder)) editor::moveToFolder(app, f);
        ImGui::EndMenu();
    }
    ImGui::Separator();
    if (ImGui::MenuItem("Duplicate", "Ctrl+D", false, !sim)) editor::duplicateSelection(app);
    if (ImGui::MenuItem("Copy", "Ctrl+C")) editor::copySelection(app);
    if (ImGui::MenuItem("Paste", "Ctrl+V", false, !sim && (!app.editor.clipObjects.empty() || !app.editor.clipRobots.empty()))) editor::paste(app);
    if (ImGui::MenuItem(hidden ? "Show" : "Hide", "H")) editor::setHidden(app, !hidden);
    ImGui::Separator();
    if (ImGui::MenuItem("Delete", "Del")) editor::deleteSelection(app);
    spot(5, 1);
    ImGui::EndPopup();
}

// The eye toggle in the last column (on a selected row: the whole selection). The rows under it ignore clicks
// while the mouse is on an eye (their row spans the eye's column).
bool g_eyeHoverPrev = false, g_eyeHoverNow = false;
bool rowClickable() { return !g_eyeHoverPrev && !g_eyeHoverNow; }
bool eyeButton(const char* id, bool hidden) {
    float h = ImGui::GetTextLineHeight();
    bool pressed = ImGui::InvisibleButton(id, ImVec2(h * 1.3f, h));
    bool hov = ImGui::IsItemHovered();
    ImVec2 a = ImGui::GetItemRectMin(), b = ImGui::GetItemRectMax();
    if (hov) ImGui::GetWindowDrawList()->AddRectFilled(a, b, IM_COL32(255, 255, 255, 18), 3.0f);
    eyeGlyph(ImGui::GetWindowDrawList(), ImVec2((a.x + b.x) * 0.5f, (a.y + b.y) * 0.5f), h * 0.92f, !hidden,
             hidden ? IM_COL32(150, 150, 150, 200) : hov ? IM_COL32(255, 255, 255, 255) : IM_COL32(220, 220, 220, 255));
    if (hov) ImGui::SetTooltip("%s", hidden ? "Show (Alt+H shows all)" : "Hide (H)");
    g_eyeHoverNow |= hov;
    return pressed;
}
void itemEye(App& app, uint32_t body, uint32_t robot, bool hidden) {
    bool pressed = eyeButton("##eye", hidden);
    spot(body ? 2 : 3, body ? body : robot);
    if (!pressed) return;
    if (itemSelected(app, body, robot)) editor::setHidden(app, !hidden);
    else if (PhysicsObject* o = body ? app.physics.find(body) : nullptr) o->hidden = !hidden;
    else if (RobotDesc* r = robot ? app.physics.findRobot(robot) : nullptr) r->hidden = !hidden;
}

struct OutFrame {  // what one Outliner frame collects
    std::vector<OutItem> rows;  // in display order (Shift+click ranges)
    bool clicked = false;
    OutItem hit;
};

const ImGuiSelectableFlags kRowSel = ImGuiSelectableFlags_SpanAllColumns | ImGuiSelectableFlags_AllowOverlap | ImGuiSelectableFlags_AllowDoubleClick;

// Outliner rows like Blender's: text #C2C2C2, the active item's name orange, object type icons orange, robots green,
// groups (collections) white; rows alternate #282828 / #2B2B2B.
const ImVec4 kOutText(0.761f, 0.761f, 0.761f, 1.0f), kOutActive(1.0f, 0.686f, 0.161f, 1.0f);
void outIcon(uint32_t cp, ImU32 col) {
    ImVec2 cp0 = ImGui::GetCursorScreenPos();
    float h = ImGui::GetTextLineHeight();
    drawIcon(ImGui::GetWindowDrawList(), ImVec2(cp0.x + h * 0.5f, cp0.y + h * 0.5f), cp, col, h * 0.95f);
}

void objectRow(App& app, const PhysicsObject& o, OutFrame& fr, float indent) {
    fr.rows.push_back({o.id, 0});
    ImGui::PushID((int)o.id);
    ImGui::TableNextRow();
    ImGui::TableNextColumn();
    ImGui::Indent(indent);
    if (!renameField(app, o.id, 0)) {
        float ih = ImGui::GetTextLineHeight() + 6;
        if (o.shape == ShapeType::Gear) outIcon(shapeIcon(o.shape), o.hidden ? IM_COL32(196, 136, 87, 110) : IM_COL32(196, 136, 87, 255));
        else {
            ImVec2 cp0 = ImGui::GetCursorScreenPos();
            float lh = ImGui::GetTextLineHeight();
            shapeGlyph(ImGui::GetWindowDrawList(), ImVec2(cp0.x + lh * 0.5f, cp0.y + lh * 0.5f), lh * 1.05f, o.shape, IM_COL32(214, 138, 74, 255),
                       o.hidden ? 0.45f : 1.0f);
        }
        ImGui::Indent(ih);
        ImVec4 tcol = o.id == app.selectedBody ? kOutActive : kOutText;
        if (o.hidden) tcol.w = 0.5f;
        ImGui::PushStyleColor(ImGuiCol_Text, tcol);
        if (ImGui::Selectable(o.name.c_str(), editor::isSelectedBody(app, o.id), kRowSel)) {
            fr.clicked = true;
            fr.hit = {o.id, 0};
        }
        ImGui::PopStyleColor();
        spot(0, o.id);
        if (ImGui::IsItemHovered() && ImGui::IsMouseDoubleClicked(0) && rowClickable()) beginRename(app, o.id, 0);
        dragSource(app, o.id, 0, o.name);
        dropInto(app, o.folder);
        outlinerContext(app, o.id, 0, o.hidden, o.folder);
        ImGui::Unindent(ih);
    }
    ImGui::Unindent(indent);
    ImGui::TableNextColumn();
    itemEye(app, o.id, 0, o.hidden);
    ImGui::PopID();
}

void robotRow(App& app, const RobotDesc& r, OutFrame& fr, float indent) {
    PhysicsWorld& w = app.physics;
    fr.rows.push_back({0, r.id});
    ImGui::PushID((int)(0x40000000u + r.id));
    const RobotInfo* info = w.robotInfo(r.id);
    ImGui::TableNextRow();
    ImGui::TableNextColumn();
    ImGui::Indent(indent);
    bool open = false;
    if (!renameField(app, 0, r.id)) {
        ImGuiTreeNodeFlags nf = ImGuiTreeNodeFlags_OpenOnArrow | ImGuiTreeNodeFlags_SpanAllColumns | ImGuiTreeNodeFlags_AllowOverlap |
                                (editor::isSelectedRobot(app, r.id) ? ImGuiTreeNodeFlags_Selected : 0) |
                                (info && !info->joints.empty() ? 0 : ImGuiTreeNodeFlags_Leaf);
        ImVec4 tcol = r.id == app.selectedRobot && !app.selectedBody ? kOutActive : kOutText;
        if (r.hidden) tcol.w = 0.5f;
        ImGui::PushStyleColor(ImGuiCol_Text, tcol);
        open = ImGui::TreeNodeEx("##robot", nf, "      %s", r.name.c_str());
        ImGui::PopStyleColor();
        {  // its icon (green, like Blender's object data), drawn after the arrow
            ImVec2 a = ImGui::GetItemRectMin();
            float h = ImGui::GetTextLineHeight();
            robotGlyph(ImGui::GetWindowDrawList(), ImVec2(a.x + ImGui::GetTreeNodeToLabelSpacing() + h * 0.75f, a.y + ImGui::GetItemRectSize().y * 0.5f),
                       h * 1.05f, IM_COL32(9, 178, 139, 255), r.hidden ? 0.45f : 1.0f);
        }
        spot(1, r.id);
        if (ImGui::IsItemClicked(ImGuiMouseButton_Left) && !ImGui::IsItemToggledOpen() && rowClickable()) {
            fr.clicked = true;
            fr.hit = {0, r.id};
            if (ImGui::IsMouseDoubleClicked(0)) beginRename(app, 0, r.id);
        }
        dragSource(app, 0, r.id, r.name);
        dropInto(app, r.folder);
        outlinerContext(app, 0, r.id, r.hidden, r.folder);
    }
    ImGui::Unindent(indent);
    if (!info && ImGui::IsItemHovered()) ImGui::SetTooltip("%s", w.compiling() || w.error().empty() ? "Loading" : "Failed to load");
    ImGui::TableNextColumn();
    itemEye(app, 0, r.id, r.hidden);
    if (open) {
        if (info)
            for (size_t k = 0; k < info->joints.size(); k++) {
                const RobotJoint& j = info->joints[k];
                ImGui::TableNextRow();
                ImGui::TableNextColumn();
                ImGui::Indent(indent);
                ImGui::PushID((int)k);
                bool plotted = g_plot.robot == r.id && g_plot.joint == (int)k;
                ImGui::PushStyleColor(ImGuiCol_Text, kOutText);
                ImGui::TreeNodeEx("##joint", ImGuiTreeNodeFlags_Leaf | ImGuiTreeNodeFlags_NoTreePushOnOpen | ImGuiTreeNodeFlags_SpanAllColumns |
                                                 (plotted ? ImGuiTreeNodeFlags_Selected : 0), "%s", j.name.c_str());
                ImGui::PopStyleColor();
                if (ImGui::IsItemClicked()) {  // selects the robot and plots this joint on the Robots page
                    editor::select(app, 0, r.id);
                    if (j.type >= 2) {
                        g_plot = {};
                        g_plot.robot = r.id;
                        g_plot.joint = (int)k;
                    }
                }
                if (ImGui::IsItemHovered() && j.type >= 2) ImGui::SetTooltip("Click: plot it on the Robots page");
                ImGui::PopID();
                if (ImGui::IsItemHovered() && j.type < 2) {
                    const char* jt[] = {"free joint", "ball joint"};
                    ImGui::SetTooltip("%s", jt[std::clamp(j.type, 0, 1)]);
                }
                ImGui::Unindent(indent);
                ImGui::TableNextColumn();
            }
        ImGui::TreePop();
    }
    ImGui::PopID();
}

// A group: its row (click selects everything in it, double-click renames, drop rows onto it) and its items.
void folderRows(App& app, const std::string& folder, int index, OutFrame& fr) {
    PhysicsWorld& w = app.physics;
    bool folderMatch = filterMatch(folder);
    int count = 0, selected = 0, hidden = 0;
    bool anyMatch = folderMatch;
    for (const PhysicsObject& o : w.objects())
        if (o.folder == folder) {
            count++, selected += editor::isSelectedBody(app, o.id), hidden += o.hidden;
            anyMatch |= filterMatch(o.name);
        }
    for (const RobotDesc& r : w.robots())
        if (!r.transient && r.folder == folder) {
            count++, selected += editor::isSelectedRobot(app, r.id), hidden += r.hidden;
            anyMatch |= filterMatch(r.name);
        }
    if (!anyMatch) return;
    ImGui::PushID(("folder/" + folder).c_str());
    ImGui::TableNextRow();
    ImGui::TableNextColumn();
    bool open = true;
    bool allHidden = count > 0 && hidden == count;
    if (!renameField(app, 0, 0, &folder)) {
        ImGuiTreeNodeFlags nf = ImGuiTreeNodeFlags_DefaultOpen | ImGuiTreeNodeFlags_OpenOnArrow | ImGuiTreeNodeFlags_SpanAllColumns |
                                ImGuiTreeNodeFlags_AllowOverlap | (count && selected == count ? ImGuiTreeNodeFlags_Selected : 0);
        bool isOpen = ImGui::TreeNodeGetOpen(ImGui::GetID("##folder"));
        ImGui::PushStyleColor(ImGuiCol_Text, ImVec4(0.86f, 0.86f, 0.86f, allHidden ? 0.5f : 1.0f));  // (Blender's white collection icon)
        open = ImGui::TreeNodeEx("##folder", nf, "%s", icon(isOpen ? 0xe256 : 0xe24a).c_str());
        ImGui::PopStyleColor();
        spot(4, (uint32_t)index);
        if (ImGui::IsItemClicked(ImGuiMouseButton_Left) && !ImGui::IsItemToggledOpen() && rowClickable()) {
            editor::selectFolder(app, folder, ImGui::GetIO().KeyCtrl);
            if (ImGui::IsMouseDoubleClicked(0)) beginRenameFolder(folder);
        }
        dropInto(app, folder);
        if (ImGui::BeginPopupContextItem("##fctx")) {
            if (ImGui::MenuItem("Rename", "F2")) beginRenameFolder(folder);
            if (ImGui::MenuItem("Select contents")) editor::selectFolder(app, folder, false);
            if (ImGui::MenuItem(allHidden ? "Show contents" : "Hide contents")) {
                editor::selectFolder(app, folder, false);
                editor::setHidden(app, !allHidden);
            }
            ImGui::Separator();
            if (ImGui::MenuItem("Ungroup")) editor::ungroup(app, folder);
            if (ImGui::MenuItem("Delete group and contents")) editor::deleteFolder(app, folder);
            ImGui::EndPopup();
        }
        ImGui::SameLine(0, 4);  // (the name after the folder icon)
        ImGui::TextColored(kOutText, "%s", folder.c_str());
    }
    ImGui::TableNextColumn();
    if (eyeButton("##feye", allHidden)) {
        for (const PhysicsObject& o : w.objects())
            if (o.folder == folder) w.find(o.id)->hidden = !allHidden;
        for (const RobotDesc& r : w.robots())
            if (r.folder == folder) w.findRobot(r.id)->hidden = !allHidden;
    }
    if (open) {
        float ind = ImGui::GetStyle().IndentSpacing * 0.0f;  // (the tree node already indents its children)
        for (const PhysicsObject& o : w.objects())
            if (o.folder == folder && (folderMatch || filterMatch(o.name))) objectRow(app, o, fr, ind);
        for (const RobotDesc& r : w.robots())
            if (!r.transient && r.folder == folder && (folderMatch || filterMatch(r.name))) robotRow(app, r, fr, ind);
        ImGui::TreePop();
    }
    ImGui::PopID();
}

// Blender's editor header: a bar across the top of the editor in its own grey, the editor-type button on the left
// (the editor's icon and a chevron; its menu opens and closes editors, in place of a tab's close button). After it,
// the cursor is on the bar for the editor's own header items (SameLine); editorHeaderEnd() puts it under the bar.
extern bool g_showTimeline, g_showCurves;
float g_headerBottom = 0.0f;
void editorHeader(App& app, uint32_t editorIcon, ImU32 bg, bool* open) {
    ImGuiWindow* win = ImGui::GetCurrentWindow();
    ImDrawList* dl = ImGui::GetWindowDrawList();
    float fh = ImGui::GetFrameHeight(), pad = std::round(fh * 0.22f), fs = ImGui::GetFontSize();
    float h = fh + pad * 2;
    ImVec2 wp = win->Pos;
    dl->AddRectFilled(wp, ImVec2(wp.x + win->Size.x, wp.y + h), bg);
    ImGui::SetCursorScreenPos(ImVec2(wp.x + pad + 2, wp.y + pad));
    bool clicked = ImGui::InvisibleButton("##edtype", ImVec2(std::round(fh * 1.8f), fh));
    bool hov = ImGui::IsItemHovered() || ImGui::IsPopupOpen("##edmenu");
    ImVec2 a = ImGui::GetItemRectMin(), b = ImGui::GetItemRectMax();
    dl->AddRectFilled(a, b, hov ? IM_COL32(78, 78, 78, 255) : IM_COL32(61, 61, 61, 255), 4.0f);
    drawIcon(dl, ImVec2(a.x + fh * 0.55f, (a.y + b.y) * 0.5f), editorIcon, IM_COL32(220, 220, 220, 255), fs * 1.15f);
    chevron(dl, ImVec2(b.x - fh * 0.36f, (a.y + b.y) * 0.5f), fs * 0.2f, true, IM_COL32(200, 200, 200, 255));
    if (clicked) ImGui::OpenPopup("##edmenu");
    if (ImGui::BeginPopup("##edmenu")) {
        ImGui::TextDisabled("Editors");
        ImGui::MenuItem("Outliner", nullptr, &app.showOutliner);
        ImGui::MenuItem("Properties", "N", &app.showProperties);
        ImGui::MenuItem("Timeline", nullptr, &g_showTimeline);
        ImGui::MenuItem("Training Curves", nullptr, &g_showCurves);
        ImGui::Separator();
        if (ImGui::MenuItem("Close this editor")) *open = false;
        ImGui::EndPopup();
    }
    g_headerBottom = wp.y + h;
    ImGui::SameLine(0, 8);
}
void editorHeaderEnd(float gap) {
    ImGuiWindow* win = ImGui::GetCurrentWindow();
    ImGui::SetCursorScreenPos(ImVec2(win->Pos.x + ImGui::GetStyle().WindowPadding.x, g_headerBottom + gap));
}
// Outliner and Properties have their header instead of a tab: the tab bar shows only when editors share an area.
void editorWindowClass() {
    ImGuiWindowClass wc;
    wc.DockNodeFlagsOverrideSet = ImGuiDockNodeFlags_AutoHideTabBar;
    ImGui::SetNextWindowClass(&wc);
}

void outlinerWindow(App& app) {
    float scale = ImGui::GetStyle().FontScaleDpi;
    ImGui::SetNextWindowSize(ImVec2(330 * scale, 300 * scale), ImGuiCond_FirstUseEver);
    ImGui::PushStyleColor(ImGuiCol_WindowBg, kOutlinerBg);
    editorWindowClass();
    bool shown = ImGui::Begin("Outliner", &app.showOutliner);
    ImGui::PopStyleColor();
    if (!shown) {
        ImGui::End();
        return;
    }
    PhysicsWorld& w = app.physics;
    float fh = ImGui::GetFrameHeight();
    float sp = ImGui::GetStyle().ItemSpacing.x;
    editorHeader(app, ic::Outliner, ImGui::GetColorU32(kOutlinerBg), &app.showOutliner);
    {  // Blender's header search: a rounded field with a magnifier
        float right = ImGui::GetCurrentWindow()->Pos.x + ImGui::GetWindowWidth() - ImGui::GetStyle().WindowPadding.x;
        ImGui::SetNextItemWidth(right - ImGui::GetCursorScreenPos().x - fh * 2 - sp * 2);
        ImGui::PushStyleColor(ImGuiCol_FrameBg, ImVec4(0.247f, 0.247f, 0.247f, 1.0f));
        ImGui::PushStyleVar(ImGuiStyleVar_FramePadding, ImVec2(fh * 1.2f, ImGui::GetStyle().FramePadding.y));
        ImGui::InputTextWithHint("##filter", "Search", g_out.filter, sizeof(g_out.filter));
        ImGui::PopStyleVar();
        ImGui::PopStyleColor();
        ImVec2 a = ImGui::GetItemRectMin();
        drawIcon(ImGui::GetWindowDrawList(), ImVec2(a.x + fh * 0.6f, a.y + fh * 0.5f), ic::Search, IM_COL32(170, 170, 170, 255), ImGui::GetFontSize() * 0.9f);
    }
    ImGui::SameLine();
    ImGui::BeginDisabled(editor::selectionCount(app) == 0);
    if (iconButton("##group", 0xe24a, ImVec2(fh, fh), "Group the selection (Ctrl+G)")) editor::groupSelection(app);
    ImGui::EndDisabled();
    ImGui::SameLine();
    if (iconButton("##add", ic::Add, ImVec2(fh, fh), "Add an object or a robot")) ImGui::OpenPopup("##addmenu");
    if (ImGui::BeginPopup("##addmenu")) {
        const ShapeType shapes[5] = {ShapeType::Box, ShapeType::Sphere, ShapeType::Capsule, ShapeType::Cylinder, ShapeType::Gear};
        for (ShapeType sh : shapes)
            if (ImGui::MenuItem(shapeName(sh))) physapp::addShape(app, sh);
        ImGui::Separator();
        if (ImGui::MenuItem("Robot file...")) {
            std::string path = openRobotFileDialog(app.window);
            if (!path.empty()) physapp::importRobotAsync(app, path);
        }
        ImGui::EndPopup();
    }
    editorHeaderEnd(2.0f);

    OutFrame fr;
    g_eyeHoverPrev = g_eyeHoverNow;
    g_eyeHoverNow = false;
    const ImGuiTableFlags tf = ImGuiTableFlags_RowBg | ImGuiTableFlags_ScrollY;
    ImGui::PushStyleColor(ImGuiCol_TableRowBg, ImVec4(0.157f, 0.157f, 0.157f, 1.0f));     // #282828
    ImGui::PushStyleColor(ImGuiCol_TableRowBgAlt, ImVec4(0.169f, 0.169f, 0.169f, 1.0f));  // #2B2B2B
    ImGui::PushStyleVar(ImGuiStyleVar_CellPadding, ImVec2(4.0f, std::floor((20.0f * ImGui::GetStyle().FontScaleDpi - ImGui::GetTextLineHeight()) * 0.5f)));
    if (ImGui::BeginTable("##outliner", 2, tf, ImVec2(0, 0))) {
        ImGui::TableSetupColumn("Name", ImGuiTableColumnFlags_WidthStretch);
        ImGui::TableSetupColumn("##vis", ImGuiTableColumnFlags_WidthFixed | ImGuiTableColumnFlags_NoResize, ImGui::GetFontSize() * 1.4f);

        std::vector<std::string> fs = editor::folders(app);
        for (int i = 0; i < (int)fs.size(); i++) folderRows(app, fs[i], i, fr);
        for (const PhysicsObject& o : w.objects())
            if (o.folder.empty() && filterMatch(o.name)) objectRow(app, o, fr, 0.0f);
        for (const RobotDesc& r : w.robots())
            if (!r.transient && r.folder.empty() && filterMatch(r.name)) robotRow(app, r, fr, 0.0f);

        // ---- the Blender / test scene (read-only here)
        size_t sceneN = app.scene.staticInstances().size();
        if (sceneN) {
            ImGui::TableNextRow();
            ImGui::TableNextColumn();
            ImGui::TextDisabled("   Scene meshes  (%zu, %s)", sceneN, app.bridge.connected() ? "Blender" : "static");
            ImGui::TableNextColumn();
        }
        if (w.objects().empty() && nRobotsShown(app) == 0) {
            ImGui::TableNextRow();
            ImGui::TableNextColumn();
            ImGui::TextDisabled("Empty: add objects with + or import a robot.");
        }
        // ---- the space below the rows: dropping there takes items out of their group; Blender's stripes go on
        ImGui::TableNextRow();
        ImGui::TableNextColumn();
        {
            ImVec2 a = ImGui::GetCursorScreenPos();
            float rh = ImGui::GetTextLineHeight() + 2.0f * ImGui::GetStyle().CellPadding.y, ww = ImGui::GetWindowWidth(),
                  wy1 = ImGui::GetWindowPos().y + ImGui::GetWindowHeight();
            ImDrawList* dl = ImGui::GetWindowDrawList();
            dl->PushClipRect(ImGui::GetWindowPos(), ImVec2(ImGui::GetWindowPos().x + ww, wy1), false);
            int k = (int)fr.rows.size() + 1;
            for (float y = a.y - 2; y < wy1; y += rh, k++)
                if (k % 2) dl->AddRectFilled(ImVec2(ImGui::GetWindowPos().x, y), ImVec2(ImGui::GetWindowPos().x + ww, y + rh), IM_COL32(43, 43, 43, 255));
            dl->PopClipRect();
        }
        ImGui::Dummy(ImVec2(ImGui::GetContentRegionAvail().x, std::max(ImGui::GetContentRegionAvail().y, ImGui::GetFrameHeight() * 2)));
        spot(6, 0);
        dropInto(app, "");
        ImGui::EndTable();
    }
    ImGui::PopStyleVar();
    ImGui::PopStyleColor(2);

    if (fr.clicked) {
        ImGuiIO& io = ImGui::GetIO();
        bool inRange = false;
        if (io.KeyShift && (g_out.anchorBody || g_out.anchorRobot)) {
            int ia = -1, ib = -1;
            for (int i = 0; i < (int)fr.rows.size(); i++) {
                if (fr.rows[i].body == g_out.anchorBody && fr.rows[i].robot == g_out.anchorRobot) ia = i;
                if (fr.rows[i].body == fr.hit.body && fr.rows[i].robot == fr.hit.robot) ib = i;
            }
            if (ia >= 0 && ib >= 0) {
                inRange = true;
                if (!io.KeyCtrl) editor::clearSelection(app);
                for (int i = std::min(ia, ib); i <= std::max(ia, ib); i++)
                    if (i != ib) editor::select(app, fr.rows[i].body, fr.rows[i].robot, editor::Pick::Add);
                editor::select(app, fr.hit.body, fr.hit.robot, editor::Pick::Add);
            }
        }
        if (!inRange) {
            editor::select(app, fr.hit.body, fr.hit.robot, io.KeyCtrl ? editor::Pick::Toggle : editor::Pick::Replace);
            g_out.anchorBody = fr.hit.body;
            g_out.anchorRobot = fr.hit.robot;
        }
    }
    // F2 renames the active item; a click on the empty space below the rows clears the selection.
    if (ImGui::IsWindowFocused(ImGuiFocusedFlags_RootAndChildWindows) && !ImGui::IsAnyItemActive() && ImGui::IsKeyPressed(ImGuiKey_F2))
        beginRename(app, app.selectedBody, app.selectedRobot);
    if (ImGui::IsWindowHovered(ImGuiHoveredFlags_ChildWindows) && ImGui::IsMouseClicked(0) && !ImGui::IsAnyItemActive() &&
        !ImGui::IsAnyItemHovered())
        editor::clearSelection(app);
    ImGui::End();
}

// Training curves on their own (dock it under the viewport while a run trains).
bool g_showCurves = false;
bool g_showTimeline = true;  // the Timeline area under the viewport
int g_layoutVersion = 0;     // ui.ini's layout: older ones (no Timeline) are laid out again
void curvesWindow(App& app) {
    float scale = ImGui::GetStyle().FontScaleDpi;
    ImGui::SetNextWindowSize(ImVec2(420 * scale, 520 * scale), ImGuiCond_FirstUseEver);
    if (!ImGui::Begin("Training Curves", &g_showCurves)) {
        ImGui::End();
        return;
    }
    train::Training& tr = app.training;
    const auto& st = tr.stats();
    if (st.empty()) {
        ImGui::TextDisabled("No training run yet: start one on the Training page.");
    } else {
        const train::Stat& x = st.back();
        int sec = (int)x.elapsed;
        ImGui::TextDisabled("Iteration %d · %.2f M steps · %.0f steps/s · %d:%02d", x.it, x.steps / 1e6, x.sps, sec / 60, sec % 60);
        statPlot("Reward per step", st, [](const train::Stat& v) { return v.reward; }, "%.3f");
        statPlot("Episode length", st, [](const train::Stat& v) { return v.eplen; }, "%.1f s");
        statPlot("Speed error", st, [](const train::Stat& v) { return v.speedErr; }, "%.2f m/s");
        statPlot("Falls", st, [](const train::Stat& v) { return v.falls * 100.0f; }, "%.0f %%");
    }
    ImGui::End();
}

ImVec2 g_viewMin(0, 0), g_viewMax(0, 0);  // the free viewport area (the dock's central node)

// Collision shapes of everything that collides, as outlines over the viewport (toolbar toggle, View menu).
void collisionOverlay(App& app) {
    if (!app.showCollision) return;
    PhysicsWorld& w = app.physics;
    static uint64_t gen = ~0ull;
    static std::vector<PhysicsWorld::CollisionGeom> geoms;
    static std::unordered_map<int, std::vector<glm::vec3>> meshWires;  // (meshes: built once per model)
    if (gen != w.modelGeneration()) {
        gen = w.modelGeneration();
        meshWires.clear();
    }
    w.collisionGeoms(geoms);  // (primitives are rebuilt every frame: their sizes change while editing)
    ImDrawList* dl = ImGui::GetBackgroundDrawList();
    dl->PushClipRect(g_viewMin, g_viewMax, true);
    const ImU32 col = IM_COL32(80, 235, 140, 200);
    std::vector<glm::vec3> wire;
    size_t budget = 400000;  // line segments a frame at most (huge scene colliders)
    for (const PhysicsWorld::CollisionGeom& cg : geoms) {
        const std::vector<glm::vec3>* segs = &wire;
        if (cg.mesh) {
            auto it = meshWires.find(cg.geom);
            if (it == meshWires.end()) {
                std::vector<glm::vec3> v;
                w.geomWire(cg.geom, v);
                it = meshWires.emplace(cg.geom, std::move(v)).first;
            }
            segs = &it->second;
        } else if (!w.geomWire(cg.geom, wire)) continue;
        glm::mat4 M;
        if (!w.geomPose(cg.geom, M)) continue;
        for (size_t i = 0; i + 1 < segs->size() && budget; i += 2, budget--) {
            glm::vec2 a, b;
            if (physapp::project(app, glm::vec3(M * glm::vec4((*segs)[i], 1.0f)), a) &&
                physapp::project(app, glm::vec3(M * glm::vec4((*segs)[i + 1], 1.0f)), b))
                dl->AddLine(ImVec2(a.x, a.y), ImVec2(b.x, b.y), col, 1.0f);
        }
    }
    dl->PopClipRect();
}

// The shapes of the training-profile part being edited, outlined in orange over the viewport.
// A policy's target point (a reach task's command, in the robot's base frame): a red ball where the hand should go.
void policyTargetOverlay(App& app) {
    PhysicsWorld& w = app.physics;
    ImDrawList* dl = ImGui::GetBackgroundDrawList();
    for (const RobotDesc& rd : w.robots()) {
        if (rd.transient) continue;
        std::shared_ptr<const policy::Policy> P = w.robotPolicy(rd.id);
        if (!P || P->command != policy::Cmd::Target) continue;
        glm::vec3 p;
        glm::quat q;
        if (!w.robotBase(rd.id, p, q)) p = rd.position, q = glm::angleAxis(rd.yaw, glm::vec3(0, 0, 1));  // (a fixed base)
        glm::vec2 s;
        if (!physapp::project(app, p + q * rd.command, s)) continue;
        dl->AddCircleFilled(ImVec2(s.x, s.y), 7.0f, IM_COL32(235, 60, 45, 230));
        dl->AddCircle(ImVec2(s.x, s.y), 7.0f, IM_COL32(0, 0, 0, 160), 0, 1.5f);
    }
}

void profileOverlay(App& app) {
    if (g_profileHi.frame < ImGui::GetFrameCount() - 1 || g_profileHi.part < 0) return;
    PhysicsWorld& w = app.physics;
    const RobotProfile& P = g_profileHi.profile;
    const RobotProfile::Part& pt = P.parts[g_profileHi.part];
    std::vector<int> geoms, ex;
    w.profileShapes(g_profileHi.robot, pt, geoms);
    for (const std::string& e : pt.exclude)
        for (const RobotProfile::Part& o : P.parts)
            if (o.name == e) {
                w.profileShapes(g_profileHi.robot, o, ex);
                for (int g : ex) geoms.erase(std::remove(geoms.begin(), geoms.end(), g), geoms.end());
            }
    ImDrawList* dl = ImGui::GetBackgroundDrawList();
    dl->PushClipRect(g_viewMin, g_viewMax, true);
    const ImU32 col = IM_COL32(255, 150, 40, 235);
    static uint64_t gen = ~0ull;
    static std::unordered_map<int, std::vector<glm::vec3>> wires;  // (mesh outlines are slow: once per model)
    if (gen != w.modelGeneration()) gen = w.modelGeneration(), wires.clear();
    for (int g : geoms) {
        glm::mat4 M;
        auto it = wires.find(g);
        if (it == wires.end()) {
            std::vector<glm::vec3> v;
            w.geomWire(g, v);
            it = wires.emplace(g, std::move(v)).first;
        }
        const std::vector<glm::vec3>& wire = it->second;
        if (wire.empty() || !w.geomPose(g, M)) continue;
        for (size_t i = 0; i + 1 < wire.size(); i += 2) {
            glm::vec2 a, b;
            if (physapp::project(app, glm::vec3(M * glm::vec4(wire[i], 1.0f)), a) &&
                physapp::project(app, glm::vec3(M * glm::vec4(wire[i + 1], 1.0f)), b))
                dl->AddLine(ImVec2(a.x, a.y), ImVec2(b.x, b.y), col, 1.6f);
        }
    }
    dl->PopClipRect();
}

// Contacts while simulating: a dot at each contact and an arrow along the push (on the thing a robot presses, or on
// the second body), its length growing with the force; robot contacts orange with their force in newtons on a dark tag,
// others blue, overlaps deeper than 6 mm red. Everything has a dark outline so it reads on any background.
// Contacts: a dot per contact, an arrow for its force and, on robot contacts, the newtons. Contacts that fall on the
// same spot on screen are merged into one (their forces added), and the labels are placed after everything else, the
// strongest first, each where it covers no other label, dot or arrow (else it is left out), so they never stack.
void contactOverlay(App& app) {
    if (!app.showContacts || !app.physics.simulating()) return;
    static std::vector<ContactInfo> cs;
    app.physics.contacts(cs);
    ImDrawList* dl = ImGui::GetBackgroundDrawList();
    dl->PushClipRect(g_viewMin, g_viewMax, true);
    const ImU32 dark = IM_COL32(10, 10, 10, 220);
    struct Mark {
        glm::vec2 a{0.0f};       // screen position (force-weighted)
        glm::vec3 pos{0.0f}, dir{0.0f};
        float force = 0.0f, depth = 0.0f, w = 0.0f;
        int kind = 0;             // 0 object, 1 robot, 2 deep (overlap)
        glm::vec2 tip{0.0f};
        bool arrow = false;
        glm::vec2 back{-1.0f, 0.0f};  // where the label goes: away from the arrow
    };
    static std::vector<Mark> marks;
    marks.clear();
    for (const ContactInfo& c : cs) {
        glm::vec2 a;
        if (!physapp::project(app, c.pos, a)) continue;
        bool robot = c.robotA || c.robotB;
        int kind = c.depth > 0.006f ? 2 : robot ? 1 : 0;
        glm::vec3 dir = (c.robotB && !c.robotA) ? -c.normal : c.normal;  // (the push on what the robot touches)
        float f = std::max(c.force, 0.0f), wgt = f + 1e-3f;
        Mark* m = nullptr;
        for (Mark& k : marks)
            if (k.kind == kind && glm::length(k.a - a) < 16.0f) m = &k;
        if (!m) {
            marks.push_back({});
            m = &marks.back();
            m->kind = kind;
        }
        m->a = (m->a * m->w + a * wgt) / (m->w + wgt);
        m->pos = (m->pos * m->w + c.pos * wgt) / (m->w + wgt);
        m->dir += dir * wgt;
        m->w += wgt;
        m->force += f;
        m->depth = std::max(m->depth, c.depth);
    }
    auto colOf = [](int kind) {
        return kind == 2 ? IM_COL32(255, 60, 50, 255) : kind == 1 ? IM_COL32(255, 175, 30, 255) : IM_COL32(80, 190, 255, 255);
    };
    // ---- arrows and dots
    for (Mark& m : marks) {
        ImU32 col = colOf(m.kind);
        ImVec2 pa(m.a.x, m.a.y);
        float dl3 = glm::length(m.dir);
        glm::vec3 dir = dl3 > 1e-6f ? m.dir / dl3 : glm::vec3(0, 0, 1);
        float len = std::min(0.011f * std::cbrt(m.force), 0.25f);
        glm::vec2 b;
        if (len > 0.003f && physapp::project(app, m.pos + dir * len, b)) {
            ImVec2 pb(b.x, b.y);
            glm::vec2 d = b - m.a;
            float l = glm::length(d);
            ImVec2 h1 = pb, h2 = pb, tip = pb;
            bool head = l > 8.0f;
            if (head) {  // arrow head: a filled triangle, the shaft stops at its base
                d /= l;
                glm::vec2 side(-d.y, d.x), base = b - d * 11.0f;
                h1 = ImVec2(base.x + side.x * 6.0f, base.y + side.y * 6.0f);
                h2 = ImVec2(base.x - side.x * 6.0f, base.y - side.y * 6.0f);
                pb = ImVec2(base.x, base.y);
                m.back = -d;
            }
            dl->AddLine(pa, pb, dark, 6.0f);
            if (head) dl->AddTriangleFilled(ImVec2(tip.x + d.x * 2, tip.y + d.y * 2), ImVec2(h1.x - d.x * 2, h1.y - d.y * 2),
                                            ImVec2(h2.x - d.x * 2, h2.y - d.y * 2), dark);
            dl->AddLine(pa, pb, col, 3.0f);
            if (head) dl->AddTriangleFilled(tip, h1, h2, col);
            m.tip = b;
            m.arrow = l > 1.0f;
        }
        dl->AddCircleFilled(pa, 6.0f, dark);
        dl->AddCircleFilled(pa, 4.5f, col);
    }
    // ---- labels (robot contacts): strongest first, in a stable order (forces as shown, then screen position)
    static std::vector<int> order;
    order.clear();
    for (int i = 0; i < (int)marks.size(); i++)
        if (marks[i].kind != 0 && marks[i].force > 0.3f) order.push_back(i);
    std::sort(order.begin(), order.end(), [&](int x, int y) {
        int fx = (int)std::lround(marks[x].force * 10.0f), fy = (int)std::lround(marks[y].force * 10.0f);
        if (fx != fy) return fx > fy;
        if (std::fabs(marks[x].a.x - marks[y].a.x) > 0.5f) return marks[x].a.x < marks[y].a.x;
        return marks[x].a.y < marks[y].a.y;
    });
    struct Box {
        ImVec2 lo, hi;
    };
    static std::vector<Box> placed;
    placed.clear();
    auto overlaps = [&](const Box& r) {
        for (const Box& p : placed)
            if (r.lo.x < p.hi.x + 2 && r.hi.x > p.lo.x - 2 && r.lo.y < p.hi.y + 2 && r.hi.y > p.lo.y - 2) return true;
        auto inside = [&](glm::vec2 q, float pad) {
            return q.x > r.lo.x - pad && q.x < r.hi.x + pad && q.y > r.lo.y - pad && q.y < r.hi.y + pad;
        };
        for (const Mark& m : marks) {
            if (inside(m.a, 6.0f)) return true;
            if (m.arrow)
                for (int k = 1; k <= 6; k++)
                    if (inside(m.a + (m.tip - m.a) * (k / 6.0f), 3.0f)) return true;
        }
        return false;
    };
    for (int i : order) {
        const Mark& m = marks[i];
        char t[32];
        snprintf(t, sizeof(t), "%.1f N", m.force);
        ImVec2 ts = ImGui::CalcTextSize(t);
        // candidates: just behind the dot (away from the arrow), then above, below, left, right
        glm::vec2 anchor = m.a + m.back * 12.0f;
        ImVec2 cand[5] = {
            ImVec2(m.back.x >= 0.0f ? anchor.x : anchor.x - ts.x, anchor.y + m.back.y * (ts.y * 0.5f + 2.0f) - ts.y * 0.5f),
            ImVec2(m.a.x - ts.x * 0.5f, m.a.y - 12.0f - ts.y), ImVec2(m.a.x - ts.x * 0.5f, m.a.y + 12.0f),
            ImVec2(m.a.x - 14.0f - ts.x, m.a.y - ts.y * 0.5f), ImVec2(m.a.x + 14.0f, m.a.y - ts.y * 0.5f)};
        for (const ImVec2& tp : cand) {
            Box r{ImVec2(tp.x - 4, tp.y - 2), ImVec2(tp.x + ts.x + 4, tp.y + ts.y + 2)};
            if (overlaps(r)) continue;
            placed.push_back(r);
            dl->AddRectFilled(r.lo, r.hi, IM_COL32(15, 15, 15, 215), 4.0f);
            dl->AddText(tp, colOf(m.kind), t);
            break;
        }
    }
    dl->PopClipRect();
}

// Selection box, grab line and crosshair drawn over the viewport.
void physicsOverlay(App& app) {
    PhysicsWorld& w = app.physics;
    {  // 3D cursor (Blender's red / white ring) and the box selection
        ImDrawList* bl = ImGui::GetBackgroundDrawList();
        glm::vec2 c;
        if (physapp::project(app, app.cursor3d, c)) {
            const int seg = 16;
            float r = 11.0f;
            for (int k = 0; k < seg; k++) {
                float a0 = 6.2831853f * k / seg, a1 = 6.2831853f * (k + 1) / seg;
                bl->PathArcTo(ImVec2(c.x, c.y), r, a0, a1, 3);
                bl->PathStroke(k % 2 ? IM_COL32(255, 255, 255, 230) : IM_COL32(230, 40, 40, 230), 2.0f);
            }
            for (int k = 0; k < 4; k++) {
                glm::vec2 d(k == 0 ? 1 : k == 1 ? -1 : 0, k == 2 ? 1 : k == 3 ? -1 : 0);
                bl->AddLine(ImVec2(c.x + d.x * (r + 3), c.y + d.y * (r + 3)), ImVec2(c.x + d.x * (r + 9), c.y + d.y * (r + 9)),
                            IM_COL32(20, 20, 20, 220), 1.5f);
            }
        }
        if (app.boxSel.active) {
            glm::vec2 lo = glm::min(app.boxSel.a, app.boxSel.b), hi = glm::max(app.boxSel.a, app.boxSel.b);
            bl->AddRectFilled(ImVec2(lo.x, lo.y), ImVec2(hi.x, hi.y), col32(kAccent, 0.15f));
            bl->AddRect(ImVec2(lo.x, lo.y), ImVec2(hi.x, hi.y), col32(kAccent, 0.9f), 0.0f, 1.5f);
        }
    }
    collisionOverlay(app);
    profileOverlay(app);
    policyTargetOverlay(app);
    contactOverlay(app);
    tgizmo::draw(app);
    ImDrawList* dl = ImGui::GetBackgroundDrawList();  // (under the panels)
    for (uint32_t sid : app.editor.bodies) {
        const PhysicsObject* o = w.find(sid);
        glm::vec3 p;
        glm::quat q;
        if (o && !o->hidden && w.pose(o->id, p, q)) {
            glm::vec3 h = o->size;
            if (o->shape == ShapeType::Sphere) h = glm::vec3(o->size.x);
            else if (o->shape == ShapeType::Capsule) h = glm::vec3(o->size.x, o->size.x, o->size.z + o->size.x);
            else if (o->shape == ShapeType::Cylinder) h = glm::vec3(o->size.x, o->size.x, o->size.z);
            h *= 1.02f;
            glm::vec2 s[8];
            bool ok[8];
            for (int i = 0; i < 8; i++) {
                glm::vec3 c((i & 1) ? h.x : -h.x, (i & 2) ? h.y : -h.y, (i & 4) ? h.z : -h.z);
                ok[i] = physapp::project(app, p + q * c, s[i]);
            }
            ImU32 col = sid == app.selectedBody ? IM_COL32(255, 160, 40, 230) : IM_COL32(230, 120, 30, 150);  // active / others
            for (int i = 0; i < 8; i++)
                for (int b = 1; b < 8; b <<= 1)
                    if (!(i & b) && ok[i] && ok[i | b]) dl->AddLine(ImVec2(s[i].x, s[i].y), ImVec2(s[i | b].x, s[i | b].y), col, 1.5f);
        }
    }
    if (w.grabbing()) {
        glm::vec2 a;
        if (physapp::project(app, w.grabPoint(), a)) {
            double mx, my;
            glfwGetCursorPos(app.window, &mx, &my);
            dl->AddLine(ImVec2(a.x, a.y), ImVec2((float)mx, (float)my), IM_COL32(255, 200, 80, 200), 2.0f);
            dl->AddCircleFilled(ImVec2(a.x, a.y), 4.0f, IM_COL32(255, 200, 80, 255));
        }
    }
    if (w.walkerActive()) {  // crosshair
        ImGuiViewport* vp = ImGui::GetMainViewport();
        ImVec2 c(vp->Pos.x + vp->Size.x * 0.5f, vp->Pos.y + vp->Size.y * 0.5f);
        dl->AddCircleFilled(c, 2.5f, IM_COL32(255, 255, 255, 200));
    }
}

bool g_popped[CAT_COUNT] = {};  // pages open in their own panel
// Tab icons in Blender's colours.
ImU32 categoryColor(int cat, bool bright) {
    switch (cat) {
        case CAT_WORLD: return IM_COL32(168, 87, 95, 255);
        case CAT_OBJECT: return IM_COL32(225, 150, 88, 255);
        case CAT_SIM:
        case CAT_PHYSICS:
        case CAT_TRAIN: return IM_COL32(99, 135, 210, 255);
        case CAT_ROBOT: return IM_COL32(6, 175, 136, 255);
        default: return bright ? IM_COL32(220, 220, 220, 255) : IM_COL32(169, 169, 169, 255);
    }
}

std::string pageTitle(int cat) { return std::string(kCategories[cat].name) + "###page" + std::to_string(cat); }

// Selection tabs show only while something is selected (the Robot tab: a robot), like Blender's object tabs.
bool tabShown(App& app, int cat) {
    if (!isSelectionTab(cat)) return true;
    bool body = app.physics.find(app.selectedBody) != nullptr, robot = app.physics.findRobot(app.selectedRobot) != nullptr;
    return cat == CAT_ROBOT ? robot && !body : body || robot;
}

// Under a selection tab's title: what it edits (Blender's breadcrumb), e.g. "● Box.001  + 2 more".
void selectionContext(App& app, int cat) {
    if (!isSelectionTab(cat)) return;
    PhysicsWorld& w = app.physics;
    const PhysicsObject* o = w.find(app.selectedBody);
    const RobotDesc* r = o ? nullptr : w.findRobot(app.selectedRobot);
    if (!o && !r) return;
    ImDrawList* dl = ImGui::GetWindowDrawList();
    ImVec2 p = ImGui::GetCursorScreenPos();
    float fs = ImGui::GetFontSize(), h = ImGui::GetFrameHeight();
    std::string name = o ? o->name : r->name, kind = o ? std::string(shapeName(o->shape)) + (o->type == BodyType::Dynamic ? "" : std::string(", ") + bodyTypeName(o->type)) : "Robot";
    float w0 = ImGui::GetContentRegionAvail().x;
    dl->AddRectFilled(p, ImVec2(p.x + w0, p.y + h), IM_COL32(29, 29, 29, 255), 4.0f);
    float x = p.x + fs * 0.6f, cy = p.y + h * 0.5f;
    if (o && o->shape != ShapeType::Gear) shapeGlyph(dl, ImVec2(x + fs * 0.35f, cy), fs * 1.05f, o->shape, IM_COL32(214, 138, 74, 255));
    else if (o) drawIcon(dl, ImVec2(x + fs * 0.3f, cy), shapeIcon(o->shape), IM_COL32(225, 150, 88, 255), fs);
    else robotGlyph(dl, ImVec2(x + fs * 0.35f, cy), fs * 1.05f, IM_COL32(9, 178, 139, 255));
    x += fs * 1.35f;
    float ty = p.y + (h - ImGui::GetTextLineHeight()) * 0.5f;
    dl->AddText(ImVec2(x, ty), ImGui::GetColorU32(ImGuiCol_Text), name.c_str());
    x += ImGui::CalcTextSize(name.c_str()).x + fs * 0.6f;
    std::string extra;
    int n = editor::selectionCount(app);
    if (n > 1) extra = "+ " + std::to_string(n - 1) + " more";
    (void)kind;
    dl->AddText(ImVec2(x, ty), ImGui::GetColorU32(ImGuiCol_TextDisabled), extra.c_str());
    ImGui::Dummy(ImVec2(w0, h));
}

void drawPage(App& app, int cat) {
    static const char* scroll = std::getenv("BRT_SCROLL");  // (UI captures: scroll the page down this far, px)
    if (scroll) ImGui::SetScrollY((float)atof(scroll));
    if (!tabShown(app, cat)) {
        note(cat == CAT_ROBOT ? "Select a robot to see its motors, joints and sensors." : "Select an object or a robot to see its properties.");
        return;
    }
    switch (cat) {
        case CAT_RENDER: renderPage(app); break;
        case CAT_VIEW: viewPage(app); break;
        case CAT_WORLD: worldPage(app); break;
        case CAT_LIGHTING: lightingPage(app); break;
        case CAT_COLOR: colorPage(app); break;
        case CAT_SCENE: scenePage(app); break;
        case CAT_SIM: simulationPage(app); break;
        case CAT_OBJECT: objectPage(app); break;
        case CAT_PHYSICS: physicsPage(app); break;
        case CAT_ROBOT: robotPage(app); break;
        case CAT_TRAIN: trainingPage(app); break;
        case CAT_HW: hardwarePage(app); break;
        default: break;
    }
    endCard();  // (the page's last card)
    ImGui::Dummy(ImVec2(0, 12));
}

// The settings panel: an icon rail of pages on the left, the current page on the right. A dockable window
// (drag its tab anywhere); any page can also be popped out into a panel of its own.
void propertiesPanel(App& app) {
    float scale = ImGui::GetStyle().FontScaleDpi;
    ImGui::SetNextWindowSize(ImVec2(420 * scale, 640 * scale), ImGuiCond_FirstUseEver);
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(0, 0));
    editorWindowClass();
    bool open = ImGui::Begin("Properties", &app.showProperties, ImGuiWindowFlags_NoScrollbar | ImGuiWindowFlags_NoCollapse);
    ImGui::PopStyleVar();
    if (!open) {
        ImGui::End();
        return;
    }
    editorHeader(app, 0xe434 /*sliders-horizontal*/, ImGui::GetColorU32(ImGuiCol_WindowBg), &app.showProperties);
    editorHeaderEnd(0.0f);
    if (g_popped[g_category])  // (the current page went to its own panel: show another one here)
        for (int i = 0; i < CAT_COUNT; i++)
            if (!g_popped[i]) { g_category = i; break; }
    // a selection tab with nothing selected (or the Robot tab for an object): its nearest shown neighbour; the
    // choice comes back when something is selected again
    static int wanted = -1;
    if (wanted >= 0 && tabShown(app, wanted) && !g_popped[wanted]) g_category = wanted, wanted = -1;
    if (!tabShown(app, g_category)) {
        wanted = g_category;
        g_category = g_category == CAT_ROBOT && tabShown(app, CAT_PHYSICS) ? CAT_PHYSICS : CAT_SIM;
    }
    ImVec2 wp = ImGui::GetCursorScreenPos(), avail = ImGui::GetContentRegionAvail();

    // ---- vertical icon rail
    // Blender's tab strip: dark (#181818), the open tab a block of the editor's grey joined to the page, the icons
    // in Blender's colours (object orange, world red, physics blue, data green, the rest grey)
    float tabW = std::round(ImGui::GetFontSize() * 2.75f);
    ImDrawList* wdl = ImGui::GetWindowDrawList();
    wdl->AddRectFilled(wp, ImVec2(wp.x + tabW, wp.y + avail.y), IM_COL32(24, 24, 24, 255));
    ImGui::BeginChild("##tabs", ImVec2(tabW, 0), ImGuiChildFlags_None, ImGuiWindowFlags_NoScrollbar | ImGuiWindowFlags_NoBackground);
    ImGui::Dummy(ImVec2(0, 8));
    ImDrawList* dl = ImGui::GetWindowDrawList();
    float bs = tabW - 8;
    for (int i = 0; i < CAT_COUNT; i++) {
        if (!tabShown(app, i)) continue;
        bool active = g_category == i && !g_popped[i];
        if (startsGroup(i)) {  // group separators
            ImVec2 sp = ImGui::GetCursorScreenPos();
            dl->AddLine(ImVec2(sp.x + 14, sp.y + 3), ImVec2(sp.x + tabW - 14, sp.y + 3), IM_COL32(255, 255, 255, 22));
            ImGui::Dummy(ImVec2(0, 8));
        }
        ImGui::SetCursorPosX(5);
        ImGui::PushID(i);
        ImVec2 p = ImGui::GetCursorScreenPos();
        if (ImGui::InvisibleButton("##cat", ImVec2(bs, bs))) {
            if (g_popped[i]) ImGui::SetWindowFocus(pageTitle(i).c_str());  // (open in its own panel: bring it forward)
            else g_category = i;
        }
        bool hov = ImGui::IsItemHovered();
        if (active)  // (reaches past the strip's edge into the page, like Blender's)
            wdl->AddRectFilled(ImVec2(p.x, p.y), ImVec2(wp.x + tabW + 1, p.y + bs), ImGui::GetColorU32(ImGuiCol_WindowBg), 4.0f,
                               ImDrawFlags_RoundCornersLeft);
        else if (hov) dl->AddRectFilled(p, ImVec2(p.x + bs, p.y + bs), IM_COL32(255, 255, 255, 14), 4.0f);
        ImU32 tc = categoryColor(i, active || hov);
        drawIcon(dl, ImVec2(p.x + bs * 0.5f, p.y + bs * 0.5f), kCategories[i].icon, tc, ImGui::GetFontSize() * 1.4f);
        if (g_popped[i]) dl->AddCircleFilled(ImVec2(p.x + bs - 5, p.y + 5), 2.5f, col32(kAccent));  // (has its own panel)
        if (hov) {
            ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(8, 5));
            ImGui::SetTooltip("%s%s", kCategories[i].name, g_popped[i] ? "  (in its own panel)" : "");
            ImGui::PopStyleVar();
        }
        ImGui::PopID();
    }
    ImGui::EndChild();
    ImGui::SameLine(0, 0);

    // ---- page
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(18, 14));
    ImGui::BeginChild("##page", ImVec2(0, 0), ImGuiChildFlags_AlwaysUseWindowPadding, ImGuiWindowFlags_NoScrollWithMouse);
    {  // smooth scrolling: the wheel sets a target, the page glides to it (a drag on the scroll bar takes over)
        static float target = 0.0f, lastSet = 0.0f;
        float cur = ImGui::GetScrollY(), maxY = ImGui::GetScrollMaxY();
        if (std::fabs(cur - lastSet) > 0.5f) target = cur;  // (moved by something else)
        if (ImGui::IsWindowHovered(ImGuiHoveredFlags_ChildWindows) && ImGui::GetIO().MouseWheel != 0.0f && !ImGui::GetIO().KeyCtrl)
            target = std::clamp(target - ImGui::GetIO().MouseWheel * ImGui::GetFontSize() * 6.0f, 0.0f, maxY);
        target = std::clamp(target, 0.0f, maxY);
        float next = std::fabs(target - cur) < 0.5f ? target : cur + (target - cur) * std::min(1.0f, ImGui::GetIO().DeltaTime * 16.0f);
        if (next != cur) ImGui::SetScrollY(next);
        lastSet = next;
    }
    {
        // Blender's context line: the page's icon and name in regular text
        float th = ImGui::GetFrameHeight();
        ImVec2 ip = ImGui::GetCursorScreenPos();
        drawIcon(ImGui::GetWindowDrawList(), ImVec2(ip.x + th * 0.5f, ip.y + th * 0.5f), kCategories[g_category].icon,
                 categoryColor(g_category, true), ImGui::GetFontSize() * 1.05f);
        ImGui::Dummy(ImVec2(th, th));
        ImGui::SameLine(0, 6);
        ImGui::AlignTextToFramePadding();
        std::string ctx = kCategories[g_category].name;  // (Blender names what the page is about: the selected item)
        if (isSelectionTab(g_category)) {
            if (const PhysicsObject* o = app.physics.find(app.selectedBody)) ctx = o->name;
            else if (const RobotDesc* r = app.physics.findRobot(app.selectedRobot)) ctx = r->name;
        }
        ImGui::TextUnformatted(ctx.c_str());
        float bsz = ImGui::GetFrameHeight();
        ImGui::SameLine(ImGui::GetContentRegionMax().x - bsz + 4);
        if (iconButton("##popout", ic::PopOut, ImVec2(bsz, bsz), "Open this page in its own panel (dock it anywhere)", true))
            g_popped[g_category] = true;
        selectionContext(app, g_category);
        ImGui::Dummy(ImVec2(0, 2));
    }
    drawPage(app, g_category);
    ImGui::EndChild();
    ImGui::PopStyleVar();
    ImGui::End();
}

// Pages popped out of the Properties panel.
void pageWindows(App& app) {
    float scale = ImGui::GetStyle().FontScaleDpi;
    for (int i = 0; i < CAT_COUNT; i++) {
        if (!g_popped[i]) continue;
        ImGui::SetNextWindowSize(ImVec2(400 * scale, 560 * scale), ImGuiCond_FirstUseEver);
        ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(16, 12));
        bool open = ImGui::Begin(pageTitle(i).c_str(), &g_popped[i]);
        ImGui::PopStyleVar();
        if (open) {
            selectionContext(app, i);
            drawPage(app, i);
        }
        ImGui::End();
    }
}

// ---- docking: the panels dock around the viewport (its middle stays see-through); the first time (or after
// View > Reset layout) the Outliner and Properties are docked on the right, UE5-style.

void dockLayout(App& app, ImGuiID id, ImVec2 pos, ImVec2 size) {
    ImGui::DockBuilderRemoveNode(id);
    ImGui::DockBuilderAddNode(id, ImGuiDockNodeFlags_DockSpace | ImGuiDockNodeFlags_PassthruCentralNode);
    ImGui::DockBuilderSetNodePos(id, pos);
    ImGui::DockBuilderSetNodeSize(id, size);
    ImGuiID main = id, rightTop = 0;
    float frac = std::clamp(430.0f * ImGui::GetStyle().FontScaleDpi / std::max(size.x, 1.0f), 0.18f, 0.45f);
    ImGuiID right = ImGui::DockBuilderSplitNode(main, ImGuiDir_Right, frac, nullptr, &main);
    ImGuiID rightBottom = ImGui::DockBuilderSplitNode(right, ImGuiDir_Down, 0.68f, nullptr, &rightTop);
    ImGui::DockBuilderDockWindow("Outliner", rightTop);
    ImGui::DockBuilderDockWindow("Properties", rightBottom);
    for (int i = 0; i < CAT_COUNT; i++) ImGui::DockBuilderDockWindow(pageTitle(i).c_str(), rightBottom);
    ImGui::DockBuilderDockWindow("Training Curves", rightBottom);
    // the Timeline under the viewport (Blender's Layout workspace): header + scrubbing strip + a few rows
    float tlFrac = std::clamp(ImGui::GetFrameHeight() * 5.4f / std::max(size.y, 1.0f), 0.06f, 0.3f);
    ImGuiID bottom = ImGui::DockBuilderSplitNode(main, ImGuiDir_Down, tlFrac, nullptr, &main);
    ImGui::DockBuilderDockWindow("Timeline", bottom);
    ImGui::DockBuilderFinish(id);
    g_layoutVersion = 2;
    (void)app;
}

void dockHost(App& app) {
    ImGuiViewport* vp = ImGui::GetMainViewport();
    ImVec2 size(vp->WorkSize.x, vp->WorkSize.y - ImGui::GetFrameHeight());  // (above the status bar)
    ImGui::SetNextWindowPos(vp->WorkPos);
    ImGui::SetNextWindowSize(size);
    ImGui::SetNextWindowViewport(vp->ID);
    ImGui::PushStyleVar(ImGuiStyleVar_WindowRounding, 0.0f);
    ImGui::PushStyleVar(ImGuiStyleVar_WindowBorderSize, 0.0f);
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(0, 0));
    ImGui::Begin("##dockhost", nullptr,
                 ImGuiWindowFlags_NoTitleBar | ImGuiWindowFlags_NoCollapse | ImGuiWindowFlags_NoResize | ImGuiWindowFlags_NoMove |
                     ImGuiWindowFlags_NoBringToFrontOnFocus | ImGuiWindowFlags_NoNavFocus | ImGuiWindowFlags_NoBackground |
                     ImGuiWindowFlags_NoDocking | ImGuiWindowFlags_NoScrollbar);
    ImGui::PopStyleVar(3);
    ImGuiID id = ImGui::GetID("ElectroDock");
    if (app.resetLayout || !ImGui::DockBuilderGetNode(id) || g_layoutVersion < 2) {
        if (app.resetLayout) app.showOutliner = app.showProperties = g_showTimeline = true;
        dockLayout(app, id, vp->WorkPos, size);
        app.resetLayout = false;
    }
    ImGui::DockSpace(id, ImVec2(0, 0), ImGuiDockNodeFlags_PassthruCentralNode);
    ImGui::End();
    g_viewMin = vp->WorkPos;
    g_viewMax = ImVec2(vp->WorkPos.x + size.x, vp->WorkPos.y + size.y);
    if (ImGuiDockNode* c = ImGui::DockBuilderGetCentralNode(id)) {
        g_viewMin = c->Pos;
        g_viewMax = ImVec2(c->Pos.x + c->Size.x, c->Pos.y + c->Size.y);
    }
}

int g_workspace = 0;  // top bar tab (Layout, Rendering, Robots, Training, Hardware)

// Which panels are open, saved in ui.ini with the window layout.
void* panelsReadOpen(ImGuiContext*, ImGuiSettingsHandler*, const char*) { return (void*)1; }
void panelsReadLine(ImGuiContext*, ImGuiSettingsHandler* h, void*, const char* line) {
    App& app = *(App*)h->UserData;
    int i = 0, v = 0;
    if (sscanf(line, "Outliner=%d", &v) == 1) app.showOutliner = v != 0;
    else if (sscanf(line, "Properties=%d", &v) == 1) app.showProperties = v != 0;
    else if (sscanf(line, "Curves=%d", &v) == 1) g_showCurves = v != 0;
    else if (sscanf(line, "Timeline=%d", &v) == 1) g_showTimeline = v != 0;
    else if (sscanf(line, "Layout=%d", &v) == 1) g_layoutVersion = v;
    else if (sscanf(line, "Page=%d", &v) == 1) g_category = std::clamp(v, 0, (int)CAT_COUNT - 1);
    else if (sscanf(line, "Workspace=%d", &v) == 1) g_workspace = std::clamp(v, 0, 4);
    else if (sscanf(line, "Popped%d=%d", &i, &v) == 2 && i >= 0 && i < CAT_COUNT) g_popped[i] = v != 0;
}
void panelsWriteAll(ImGuiContext*, ImGuiSettingsHandler* h, ImGuiTextBuffer* buf) {
    App& app = *(App*)h->UserData;
    buf->appendf("[Electro][Panels]\nOutliner=%d\nProperties=%d\nCurves=%d\nPage=%d\nWorkspace=%d\nTimeline=%d\nLayout=%d\n",
                 (int)app.showOutliner, (int)app.showProperties, (int)g_showCurves, g_category, g_workspace, (int)g_showTimeline,
                 g_layoutVersion);
    for (int i = 0; i < CAT_COUNT; i++)
        if (g_popped[i]) buf->appendf("Popped%d=1\n", i);
    buf->append("\n");
}

void toasts(App& app) {
    ImGuiViewport* vp = ImGui::GetMainViewport();
    float now = (float)ImGui::GetTime();
    float y = g_viewMax.y > g_viewMin.y ? g_viewMax.y - ImGui::GetFrameHeight() * 1.2f : vp->WorkPos.y + vp->WorkSize.y - ImGui::GetFrameHeight() * 2.2f;
    float cx = g_viewMax.x > g_viewMin.x ? (g_viewMin.x + g_viewMax.x) * 0.5f : vp->WorkPos.x + vp->WorkSize.x * 0.5f;
    for (int i = (int)app.toasts.size() - 1; i >= 0; i--) {
        float age = now - app.toasts[i].second;
        if (age > 3.0f) continue;
        float alpha = std::clamp(std::min(age * 6.0f, (3.0f - age) * 2.0f), 0.0f, 1.0f);
        ImVec2 ts = ImGui::CalcTextSize(app.toasts[i].first.c_str());
        ImVec2 pad(14, 8);
        ImVec2 p1(cx - ts.x * 0.5f - pad.x, y - ts.y - pad.y * 2);
        ImVec2 p2(p1.x + ts.x + pad.x * 2, y);
        ImDrawList* dl = ImGui::GetForegroundDrawList();
        dl->AddRectFilled(p1, p2, IM_COL32(25, 28, 36, (int)(235 * alpha)), 8.0f);
        dl->AddRect(p1, p2, IM_COL32(75, 143, 255, (int)(200 * alpha)), 8.0f, 1.5f);
        dl->AddText(ImVec2(p1.x + pad.x, p1.y + pad.y), IM_COL32(235, 238, 245, (int)(255 * alpha)), app.toasts[i].first.c_str());
        y = p1.y - 6;
    }
    while (!app.toasts.empty() && now - app.toasts.front().second > 3.0f) app.toasts.erase(app.toasts.begin());
}

// While robot files are prepared in the background: a card at the top of the viewport with what it is doing.
void loadingCard(App& app) {
    physapp::LoadStatus st = physapp::loadStatus();
    if (!st.active) return;
    (void)app;
    ImGuiViewport* vp = ImGui::GetMainViewport();
    float cx = g_viewMax.x > g_viewMin.x ? (g_viewMin.x + g_viewMax.x) * 0.5f : vp->WorkPos.x + vp->WorkSize.x * 0.5f;
    float top = (g_viewMax.y > g_viewMin.y ? g_viewMin.y : vp->WorkPos.y) + ImGui::GetFrameHeight() * 2.6f;  // (under the header)
    float fs = ImGui::GetFontSize(), w = fs * 22.0f, pad = fs * 0.8f;
    char title[160], detail[160];
    snprintf(title, sizeof(title), "Loading %s", st.label.c_str());
    if (st.total > 0) snprintf(detail, sizeof(detail), "%s  %d / %d", st.stage.c_str(), st.done, st.total);
    else snprintf(detail, sizeof(detail), "%s...", st.stage.c_str());
    char right[64];
    snprintf(right, sizeof(right), st.queued ? "%.0f s  (+%d waiting)" : "%.0f s", st.seconds, st.queued);
    ImDrawList* dl = ImGui::GetForegroundDrawList();
    float lh = ImGui::GetTextLineHeight(), h = pad * 2 + lh * 2 + fs * 0.9f;
    ImVec2 a(cx - w * 0.5f, top), b(cx + w * 0.5f, top + h);
    dl->AddRectFilled(a, b, IM_COL32(32, 32, 32, 240), 6.0f);
    dl->AddRect(a, b, IM_COL32(0, 0, 0, 120), 6.0f);
    ImGui::PushFont(g_headingFont, 0.0f);
    dl->AddText(ImVec2(a.x + pad, a.y + pad), IM_COL32(235, 235, 235, 255), title);
    ImGui::PopFont();
    ImVec2 rs = ImGui::CalcTextSize(right);
    dl->AddText(ImVec2(b.x - pad - rs.x, a.y + pad), IM_COL32(150, 150, 150, 255), right);
    dl->AddText(ImVec2(a.x + pad, a.y + pad + lh + 2), IM_COL32(170, 170, 170, 255), detail);
    // the bar: the stage's share done, or a sliding segment when it has no count
    ImVec2 ba(a.x + pad, b.y - pad - fs * 0.35f), bb(b.x - pad, b.y - pad);
    dl->AddRectFilled(ba, bb, IM_COL32(70, 70, 70, 255), 3.0f);
    float bw = bb.x - ba.x;
    if (st.total > 0) {
        float t = std::clamp((float)st.done / (float)st.total, 0.0f, 1.0f);
        if (t > 0.0f) dl->AddRectFilled(ba, ImVec2(ba.x + std::max(bw * t, 6.0f), bb.y), col32(kAccent), 3.0f);
    } else {
        float t = std::fmod((float)ImGui::GetTime() * 0.6f, 1.0f), seg = bw * 0.3f;
        float x0 = ba.x + (bw + seg) * t - seg;
        dl->AddRectFilled(ImVec2(std::max(x0, ba.x), ba.y), ImVec2(std::min(x0 + seg, bb.x), bb.y), col32(kAccent), 3.0f);
    }
}

void statsOverlay(App& app, ImVec2 pos) {
    ImGui::SetNextWindowPos(pos);
    ImGui::SetNextWindowBgAlpha(0.72f);
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(12, 9));
    ImGui::Begin("##stats", nullptr,
                 ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_AlwaysAutoResize | ImGuiWindowFlags_NoSavedSettings |
                     ImGuiWindowFlags_NoFocusOnAppearing | ImGuiWindowFlags_NoNav | ImGuiWindowFlags_NoMove);
    ImGui::PushFont(g_headingFont, 0.0f);
    ImGui::TextColored(app.fps >= 55 ? ImVec4(0.45f, 0.92f, 0.6f, 1) : app.fps >= 28 ? ImVec4(1.0f, 0.8f, 0.35f, 1) : ImVec4(1.0f, 0.42f, 0.38f, 1),
                       "%.0f FPS", app.fps);
    ImGui::PopFont();
    ImGui::SameLine();
    ImGui::TextDisabled("  GPU %.2f ms   CPU %.2f ms", app.renderer.gpuMs, app.cpuMs);
    ImGui::PushStyleColor(ImGuiCol_FrameBg, ImVec4(1, 1, 1, 0.04f));
    ImGui::PlotLines("##ft", app.frameTimes, IM_ARRAYSIZE(app.frameTimes), app.frameTimeIndex, nullptr, 0.0f, 33.3f,
                     ImVec2(ImGui::GetFontSize() * 15.0f, ImGui::GetFontSize() * 2.2f));
    ImGui::PopStyleColor();
    ImGui::TextDisabled("%.2f M tris drawn   %u meshlets", app.renderer.visibleTriangles / 1e6, app.renderer.visibleMeshlets);
    ImGui::End();
    ImGui::PopStyleVar();
}

void helpWindow(App& app) {
    ImGui::SetNextWindowSize(ImVec2(ImGui::GetFontSize() * 30, 0), ImGuiCond_FirstUseEver);
    if (!ImGui::Begin("Controls", &app.showHelp, ImGuiWindowFlags_AlwaysAutoResize)) {
        ImGui::End();
        return;
    }
    auto row = [](const char* k, const char* v) {
        ImGui::TableNextRow();
        ImGui::TableNextColumn();
        ImGui::TextColored(kAccent, "%s", k);
        ImGui::TableNextColumn();
        ImGui::TextUnformatted(v);
    };
    if (ImGui::BeginTable("keys", 2, ImGuiTableFlags_SizingFixedFit)) {
        row("Middle mouse", "Orbit");
        row("Shift + Middle mouse", "Pan");
        row("Ctrl + Middle mouse / Wheel", "Zoom");
        row("Ctrl / Shift + Wheel", "Pan horizontally / vertically");
        row("Numpad 1 / 3 / 7", "Front / Right / Top  (Ctrl = opposite)");
        row("Numpad 2 4 6 8", "Orbit in 15° steps");
        row("Numpad 5", "Perspective / Orthographic");
        row("Numpad 9", "Opposite side");
        row("Numpad 0", "Follow Blender camera");
        row("Home / Numpad .", "Frame all");
        row("Numpad + / -", "Zoom");
        row("Shift + `", "Walk mode (WASD, Q/E, Shift fast, wheel speed)");
        row("Arrow keys / Page Up, Down", "Fly the camera (Shift faster)");
        row("Left mouse", "Select / move physics objects (Ctrl: up / down, Shift: add to the selection)");
        row("Q / W / E", "Select / Move / Rotate gizmo (Ctrl: snapping on / off, RMB or Esc: cancel)");
        row("P / Esc", "Play-pause physics / stop and reset");
        row("Ctrl+Z / Ctrl+Y", "Undo / redo (also Ctrl+Shift+Z)");
        row("Ctrl+C / X / V / D", "Copy / cut / paste / duplicate the selection");
        row("Ctrl+A / Esc", "Select all / nothing");
        row("Del", "Delete the selection");
        row("H / Alt+H", "Hide the selection / show everything");
        row("F", "Frame the selection");
        row("F2 / double-click", "Rename (in the Outliner)");
        row("Robots page during Play", "Drag a joint slider to move that joint (Let go releases it)");
        row("Ctrl+G / Ctrl+Shift+G", "Group the selection / take it out of its group");
        row("During Play", "Arrows/WASD walk, Space jump, RMB look, LMB grab, wheel push/pull");
        row("N", "Toggle properties");
        row("Ctrl + Space", "Hide / show the whole UI");
        row("F11", "Fullscreen");
        row("F12 / Shift+F12", "Screenshot (PNG) / with UI");
        ImGui::EndTable();
    }
    ImGui::End();
}


// ------------------------------------------------------------------ scene files
// .electro files hold the editable scene (objects, robots with their poses / policies, groups, world settings).
// The last session is also kept in %APPDATA%\Electro\physics.txt (restored at start).
std::vector<std::string> g_recent;  // most recent first
bool g_recentLoaded = false;
enum class FileOp { None, New, OpenDialog, OpenPath };
FileOp g_askOp = FileOp::None;  // waiting for "Save changes?"
std::string g_askPath;
bool g_askOpen = false, g_showAbout = false;

std::string baseName(const std::string& path) {
    size_t a = path.find_last_of("/\\");
    return a == std::string::npos ? path : path.substr(a + 1);
}
bool sceneDirty(const App& app) { return app.editor.version != app.sceneSavedVersion; }
std::string sceneName(const App& app) { return app.scenePath.empty() ? "untitled.electro" : baseName(app.scenePath); }

void saveRecent(const App& app) {
    FILE* f = fopen(userFile("recent.txt").c_str(), "w");
    if (!f) return;
    fprintf(f, "current %s\n", app.scenePath.c_str());
    for (const std::string& r : g_recent) fprintf(f, "%s\n", r.c_str());
    fclose(f);
}
void loadRecent(App& app) {
    g_recentLoaded = true;
    if (!app.opt.capture.empty()) return;  // (tests: no user files)
    std::ifstream in(userFile("recent.txt"));
    std::string line;
    while (std::getline(in, line)) {
        if (line.rfind("current ", 0) == 0) {  // the scene that was open last time (its content is the restored session)
            std::string cur = line.substr(8);
            if (!cur.empty() && std::filesystem::exists(cur)) app.scenePath = cur;
        } else if (!line.empty() && std::filesystem::exists(line) && g_recent.size() < 10) g_recent.push_back(line);
    }
}
void addRecent(App& app, const std::string& path) {
    g_recent.erase(std::remove(g_recent.begin(), g_recent.end(), path), g_recent.end());
    g_recent.insert(g_recent.begin(), path);
    if (g_recent.size() > 10) g_recent.resize(10);
    if (app.opt.capture.empty()) saveRecent(app);
}

void resetHistory(App& app) {
    app.editor.undo.clear();
    app.editor.redo.clear();
    app.editor.haveLast = false;  // (the next frame takes the scene as it is)
    app.sceneSavedVersion = app.editor.version;
}

// A scene file also keeps the view: the camera, the 3D cursor and the render settings (lines the physics loader
// skips, so the file stays readable by older builds and by the physics-only tools).
bool saveSceneView(App& app, const std::string& path) {
    std::ofstream f(path, std::ios::app);
    if (!f) return false;
    const OrbitCamera& c = app.camera;
    char b[256];
    snprintf(b, sizeof(b), "camera %.9g %.9g %.9g %.9g %.9g %.9g %.9g %d\n", c.pivot.x, c.pivot.y, c.pivot.z, c.distance, c.yaw,
             c.pitch, c.fovY, c.ortho ? 1 : 0);
    f << b;
    snprintf(b, sizeof(b), "cursor3d %.9g %.9g %.9g\n", app.cursor3d.x, app.cursor3d.y, app.cursor3d.z);
    f << b;
    f << "timeline " << app.frameStart << " " << app.frameEnd << " " << (app.stopAtEnd ? 1 : 0) << "\n";
    for (const SettingRef& s : settingRegistry(app)) f << "render " << s.key << " " << formatSetting(s) << "\n";
    return (bool)f;
}
void loadSceneView(App& app, const std::string& path) {
    std::ifstream f(path);
    std::string line;
    bool render = false;
    while (std::getline(f, line)) {
        std::istringstream ls(line);
        std::string tag;
        ls >> tag;
        if (tag == "camera") {
            OrbitCamera& c = app.camera;
            glm::vec3 p;
            float dist, yaw, pitch, fov;
            int ortho = 0;
            if (ls >> p.x >> p.y >> p.z >> dist >> yaw >> pitch >> fov >> ortho) {
                if (c.walking()) c.endWalk(true);
                c.pivot = p, c.distance = dist, c.yaw = yaw, c.pitch = pitch, c.fovY = fov, c.ortho = ortho != 0;
            }
        } else if (tag == "timeline") {
            int s0 = 0, s1 = 0, stop = 1;
            if (ls >> s0 >> s1 >> stop && s1 > s0) app.frameStart = s0, app.frameEnd = s1, app.stopAtEnd = stop != 0;
        } else if (tag == "cursor3d") {
            glm::vec3 p;
            if (ls >> p.x >> p.y >> p.z) app.cursor3d = p;
        } else if (tag == "render") {
            std::string key, value;
            if (ls >> key >> value) render |= applySetting(app, key, value);
        }
    }
    if (render) app.renderer.resetHistory();
}

bool saveSceneTo(App& app, std::string path) {
    if (path.empty()) return false;
    if (path.find('.', path.find_last_of("/\\") + 1) == std::string::npos) path += ".electro";
    if (!app.physics.save(path) || !saveSceneView(app, path)) {
        app.toast("Could not save " + path);
        return false;
    }
    app.scenePath = path;
    app.sceneSavedVersion = app.editor.version;
    addRecent(app, path);
    app.toast("Saved " + baseName(path));
    return true;
}
bool saveSceneAs(App& app) {
    std::string path = fileDialog(app.window, true, L"Electro scene (*.electro)\0*.electro\0All files\0*.*\0", L"Save scene as", L"electro",
                                  app.scenePath.empty() ? "untitled.electro" : app.scenePath);
    return saveSceneTo(app, path);
}
bool saveScene(App& app) { return app.scenePath.empty() ? saveSceneAs(app) : saveSceneTo(app, app.scenePath); }

void newScene(App& app) {
    physapp::stop(app);
    app.physics.restoreEditorState({}, {});
    editor::clearSelection(app);
    app.scenePath.clear();
    resetHistory(app);
    if (app.opt.capture.empty()) saveRecent(app);
    app.toast("New scene");
}
void openSceneFile(App& app, const std::string& path) {
    physapp::stop(app);
    editor::clearSelection(app);
    if (!app.physics.load(path)) {
        app.toast("Could not open " + path);
        g_recent.erase(std::remove(g_recent.begin(), g_recent.end(), path), g_recent.end());
        return;
    }
    loadSceneView(app, path);
    app.scenePath = path;
    resetHistory(app);
    addRecent(app, path);
    app.toast("Opened " + baseName(path));
}
// The UI's Open: the scene's robot files are prepared on a worker thread first (a first load can take seconds), then
// it opens (physapp::afterRobotFilesReady; the progress card shows meanwhile).
void openSceneFileAsync(App& app, const std::string& path) {
    std::vector<std::string> robots;
    std::ifstream in(path);
    std::string line;
    while (std::getline(in, line)) {
        if (line.rfind("robot ", 0) != 0) continue;
        std::istringstream ls(line.substr(6));
        float v;
        for (int k = 0; k < 4; k++) ls >> v;
        std::string f;
        std::getline(ls >> std::ws, f);
        if (!f.empty() && f.back() == 13) f.pop_back();  // (CR)
        if (!f.empty()) robots.push_back(f);
    }
    physapp::afterRobotFilesReady(app, robots, baseName(path), [path](App& a) { openSceneFile(a, path); });
}
std::string openSceneDialog(App& app) {
    return fileDialog(app.window, false, L"Electro scene (*.electro)\0*.electro\0Physics scene (*.txt)\0*.txt\0All files\0*.*\0", L"Open scene");
}

// New / Open replace the scene: with unsaved changes, ask first (Save / Don't Save / Cancel).
void doFileOp(App& app, FileOp op, const std::string& path) {
    if (op == FileOp::New) newScene(app);
    else if (op == FileOp::OpenPath) openSceneFileAsync(app, path);
    else if (op == FileOp::OpenDialog) {
        std::string p = openSceneDialog(app);
        if (!p.empty()) openSceneFileAsync(app, p);
    }
}
void requestFileOp(App& app, FileOp op, const std::string& path = "") {
    if (sceneDirty(app) && !app.opt.capture.size()) {
        g_askOp = op;
        g_askPath = path;
        g_askOpen = true;
        return;
    }
    doFileOp(app, op, path);
}
void unsavedModal(App& app) {
    if (g_askOpen) {
        ImGui::OpenPopup("Unsaved changes");
        g_askOpen = false;
    }
    ImGui::SetNextWindowPos(ImGui::GetMainViewport()->GetCenter(), ImGuiCond_Appearing, ImVec2(0.5f, 0.5f));
    if (!ImGui::BeginPopupModal("Unsaved changes", nullptr, ImGuiWindowFlags_AlwaysAutoResize | ImGuiWindowFlags_NoSavedSettings)) return;
    ImGui::Text("Save changes to \"%s\" before closing it?", sceneName(app).c_str());
    ImGui::Dummy(ImVec2(0, 6));
    float bw = ImGui::GetFontSize() * 7;
    ImGui::PushStyleColor(ImGuiCol_Button, kAccent);
    bool save = ImGui::Button("Save", ImVec2(bw, 0));
    ImGui::PopStyleColor();
    ImGui::SameLine();
    bool discard = ImGui::Button("Don't Save", ImVec2(bw, 0));
    ImGui::SameLine();
    bool cancel = ImGui::Button("Cancel", ImVec2(bw, 0)) || ImGui::IsKeyPressed(ImGuiKey_Escape);
    if (save || discard || cancel) {
        ImGui::CloseCurrentPopup();
        FileOp op = g_askOp;
        g_askOp = FileOp::None;
        if (!cancel && (discard || saveScene(app))) doFileOp(app, op, g_askPath);
    }
    ImGui::EndPopup();
}

// Shortcuts (Ctrl+N / O / S, Ctrl+Shift+S) arrive from the key callback; dialogs open here, in the frame.
void fileRequests(App& app) {
    int r = app.fileRequest;
    app.fileRequest = 0;
    if (r == 1) requestFileOp(app, FileOp::New);
    else if (r == 2) requestFileOp(app, FileOp::OpenDialog);
    else if (r == 3) saveScene(app);
    else if (r == 4) saveSceneAs(app);
}

void updateTitle(App& app) {
    static std::string shown;
    std::string t = sceneName(app) + (sceneDirty(app) ? " *" : "") + "  -  Electro";
    if (t != shown) {
        shown = t;
        glfwSetWindowTitle(app.window, t.c_str());
    }
}

void exportMjcf(App& app) {
    std::string path = fileDialog(app.window, true, L"MuJoCo model (*.xml)\0*.xml\0", L"Export MuJoCo model", L"xml", "scene_mjcf.xml");
    if (path.empty()) return;
    std::string xml = app.physics.modelXml();
    FILE* f = fopen(path.c_str(), "wb");
    if (f && !xml.empty()) {
        fwrite(xml.data(), 1, xml.size(), f);
        app.toast("Exported " + baseName(path));
    } else {
        app.toast(xml.empty() ? "No physics model yet" : "Could not write " + path);
    }
    if (f) fclose(f);
}

void openPath(const std::string& path) { ShellExecuteA(nullptr, "open", path.c_str(), nullptr, nullptr, SW_SHOWNORMAL); }

// ------------------------------------------------------------------ top bar (Blender's): menus, workspace tabs, scene
struct RobotExample {
    const char* label;
    std::string path;
};
std::vector<RobotExample> robotExamples() {
    std::vector<RobotExample> ex = {{"Humanoid", paths::mujocoModels() + "/humanoid/humanoid.xml"},
                                    {"Car", paths::mujocoModels() + "/car/car.xml"},
                                    {"Tendon arm", paths::mujocoModels() + "/tendon_arm/arm26.xml"},
                                    {"Unitree Go2 (quadruped)", paths::appRoot() + "/third_party/menagerie/unitree_go2/scene.xml"},
                                    {"Unitree H1 (humanoid)", paths::appRoot() + "/third_party/menagerie/unitree_h1/scene.xml"}};
    ex.erase(std::remove_if(ex.begin(), ex.end(), [](const RobotExample& e) { return !std::filesystem::exists(e.path); }), ex.end());
    return ex;
}

void addMenuItems(App& app) {
    const ShapeType shapes[5] = {ShapeType::Box, ShapeType::Sphere, ShapeType::Capsule, ShapeType::Cylinder, ShapeType::Gear};
    for (ShapeType sh : shapes)
        if (ImGui::MenuItem(shapeName(sh))) physapp::addShape(app, sh);
    const PhysicsObject* sel = app.physics.find(app.selectedBody);
    if (ImGui::MenuItem("Gear in mesh with the selected one", nullptr, false, sel && sel->shape == ShapeType::Gear)) physapp::addMeshingGear(app, 20);
    if (ImGui::MenuItem("Box pyramid")) physapp::addStack(app, 5);
    ImGui::Separator();
    if (ImGui::MenuItem("Robot from file...")) {
        std::string path = openRobotFileDialog(app.window);
        if (!path.empty()) physapp::importRobotAsync(app, path);
    }
    if (ImGui::BeginMenu("Robot examples")) {
        for (const RobotExample& e : robotExamples())
            if (ImGui::MenuItem(e.label)) physapp::importRobotAsync(app, e.path);
        ImGui::EndMenu();
    }
}

void viewMenuItems(App& app) {
    bool any = editor::selectionCount(app) > 0;
    if (ImGui::MenuItem("Frame selected", "F", false, any)) editor::focusSelection(app);
    if (ImGui::MenuItem("Frame all", "Home")) app.frameAll();
    if (ImGui::BeginMenu("Viewpoint")) {
        if (ImGui::MenuItem("Front", "Numpad 1")) app.camera.axisView(1, false);
        if (ImGui::MenuItem("Back", "Ctrl Numpad 1")) app.camera.axisView(1, true);
        if (ImGui::MenuItem("Right", "Numpad 3")) app.camera.axisView(3, false);
        if (ImGui::MenuItem("Left", "Ctrl Numpad 3")) app.camera.axisView(3, true);
        if (ImGui::MenuItem("Top", "Numpad 7")) app.camera.axisView(7, false);
        if (ImGui::MenuItem("Bottom", "Ctrl Numpad 7")) app.camera.axisView(7, true);
        ImGui::EndMenu();
    }
    if (ImGui::MenuItem("Perspective / Orthographic", "Numpad 5")) app.camera.toggleOrtho();
    ImGui::MenuItem("Follow Blender camera", "Numpad 0", &app.followBlender);
}

// ------------------------------------------------------------------ preferences (Blender's Preferences window)
// Per user, not per scene: saved by themselves to %APPDATA%\Electro\preferences.ini whenever one changes (like
// Blender's auto-save preferences). Automated runs (captures, tests) neither read nor write them.
bool g_showPrefs = false;
int g_prefsSection = 0;
float g_uiScale = 1.0f;
std::string g_prefsSaved;  // the file's text as last written (saved again when the values differ)

const ImVec4 kAccentPresets[] = {{0.278f, 0.447f, 0.702f, 1}, {0.902f, 0.475f, 0.188f, 1}, {0.302f, 0.639f, 0.373f, 1},
                                 {0.533f, 0.388f, 0.776f, 1}, {0.180f, 0.588f, 0.627f, 1}, {0.769f, 0.282f, 0.302f, 1}};
const char* kAccentNames[] = {"Blender blue", "Orange", "Green", "Purple", "Teal", "Red"};

std::string prefsText(App& app) {
    char b[2048];
    snprintf(b, sizeof(b),
             "# Electro preferences\nuiscale = %.3g\ntheme = %d\naccent = %.4g,%.4g,%.4g\norbitspeed = %.4g\nzoomspeed = %.4g\n"
             "invertzoom = %d\nautoperspective = %d\nemulate3button = %d\nemulatenumpad = %d\nstats = %d\ngizmo = %d\n"
             "health = %d\nscreenshots = %s\n",
             g_uiScale, g_theme, kAccent.x, kAccent.y, kAccent.z, app.camera.orbitSensitivity / 0.006f, app.zoomSpeed,
             (int)app.invertZoom, (int)app.camera.autoPerspective, (int)app.emulate3Button, (int)app.emulateNumpad,
             (int)app.showStats, (int)app.showGizmo, (int)app.showHealth, app.screenshotDir.c_str());
    return b;
}

// The interface scale and the theme, applied to the ImGui style (fonts scale with it).
void applyInterface() {
    ImGui::GetStyle().FontScaleDpi = g_dpiScale * g_uiScale;
    applyTheme(g_dpiScale * g_uiScale);
}

void loadPrefs(App& app) {
    std::ifstream in(userFile("preferences.ini"));
    std::string line;
    while (std::getline(in, line)) {
        size_t eq = line.find('=');
        if (line.empty() || line[0] == '#' || eq == std::string::npos) continue;
        std::string k = line.substr(0, line.find_last_not_of(" \t", eq - 1) + 1), v = line.substr(eq + 1);
        v.erase(0, v.find_first_not_of(" \t"));
        while (!v.empty() && (v.back() == '\r' || v.back() == ' ')) v.pop_back();
        float f = (float)atof(v.c_str());
        if (k == "uiscale") g_uiScale = std::clamp(f, 0.75f, 2.0f);
        else if (k == "theme") g_theme = std::clamp((int)f, 0, kThemeCount - 1);
        else if (k == "accent") sscanf(v.c_str(), "%f,%f,%f", &kAccent.x, &kAccent.y, &kAccent.z);
        else if (k == "orbitspeed") app.camera.orbitSensitivity = 0.006f * std::clamp(f, 0.2f, 4.0f);
        else if (k == "zoomspeed") app.zoomSpeed = std::clamp(f, 0.2f, 4.0f);
        else if (k == "invertzoom") app.invertZoom = f != 0.0f;
        else if (k == "autoperspective") app.camera.autoPerspective = f != 0.0f;
        else if (k == "emulate3button") app.emulate3Button = f != 0.0f;
        else if (k == "emulatenumpad") app.emulateNumpad = f != 0.0f;
        else if (k == "stats") app.showStats = f != 0.0f;
        else if (k == "gizmo") app.showGizmo = f != 0.0f;
        else if (k == "health") app.showHealth = f != 0.0f;
        else if (k == "screenshots") app.screenshotDir = v;
    }
    applyInterface();
    g_prefsSaved = prefsText(app);
}

void savePrefsIfChanged(App& app) {
    if (!app.opt.capture.empty() || ImGui::IsMouseDown(ImGuiMouseButton_Left)) return;  // (not while dragging a slider)
    std::string t = prefsText(app);
    if (t == g_prefsSaved) return;
    std::ofstream(userFile("preferences.ini")) << t;
    g_prefsSaved = t;
}

// A folder row: the path (shortened from the left when long), then Browse / Open buttons as asked.
void pathRow(App& app, const char* label, std::string& path, const std::string& shown, bool browse, const char* tip) {
    ui::row(label, [&](const char*) {
        float bw = ImGui::GetFrameHeight();
        int buttons = browse ? 2 : 1;
        float tw = ImGui::GetContentRegionAvail().x - (bw + ImGui::GetStyle().ItemSpacing.x) * buttons;
        std::string s = shown;
        while (s.size() > 4 && ImGui::CalcTextSize(s.c_str()).x > tw - 12) s = "..." + s.substr(4);
        ImVec2 p = ImGui::GetCursorScreenPos();
        ImGui::GetWindowDrawList()->AddRectFilled(p, ImVec2(p.x + tw, p.y + ImGui::GetFrameHeight()),
                                                  ImGui::GetColorU32(ImGuiCol_FrameBg, 0.55f), ImGui::GetStyle().FrameRounding);
        ImGui::SetCursorScreenPos(ImVec2(p.x + 8, p.y));
        ImGui::AlignTextToFramePadding();
        ImGui::TextUnformatted(s.c_str());
        if (ImGui::IsItemHovered()) ImGui::SetTooltip("%s\n%s", shown.c_str(), tip);
        ImGui::SameLine(0, 0);
        ImGui::SetCursorScreenPos(ImVec2(p.x + tw + ImGui::GetStyle().ItemSpacing.x, p.y));
        if (browse) {
            if (iconButton("##browse", ic::Folder, ImVec2(bw, bw), "Choose a folder")) {
                std::string f = folderDialog(app.window, std::string("Choose: ") + label);
                if (!f.empty()) path = f;
            }
            ImGui::SameLine();
        }
        if (iconButton("##open", ic::PopOut, ImVec2(bw, bw), "Open in Explorer")) {
            std::error_code ec;
            std::filesystem::create_directories(shown, ec);
            openPath(shown);
        }
        return false;
    });
}

void prefsInterface(App& app) {
    sectionLabel("Display");
    float s = g_uiScale;
    if (ui::SliderFloat("Resolution scale", &s, 0.75f, 2.0f, "%.2fx")) g_uiScale = s;
    helpMarker("Size of all text and controls (on top of Windows' display scaling). Applied when you let go.");
    if (!ImGui::IsItemActive() && g_uiScale != ImGui::GetStyle().FontScaleDpi / g_dpiScale) applyInterface();
    sectionLabel("Viewport overlays");
    ui::Checkbox("Statistics", &app.showStats);
    helpMarker("Frame rate, GPU and CPU time in the viewport's corner.");
    ui::Checkbox("Navigation gizmo", &app.showGizmo);
    ui::Checkbox("Physics warnings", &app.showHealth);
    helpMarker("Plain-words warnings while simulating: overlaps, slipping grips, joints forced on limits, servos that cannot reach.");
}

void prefsThemes(App& app) {
    (void)app;
    sectionLabel("Theme");
    const char* names[kThemeCount] = {"Blender Dark", "Midnight", "Graphite"};
    int t = g_theme;
    ui::row("Preset", [&](const char*) {
        segmented(names, kThemeCount, &t);
        return false;
    });
    helpMarker("Blender Dark: Blender's default greys. Midnight: darker, slightly blue. Graphite: lighter greys.");
    if (t != g_theme) {
        g_theme = t;
        applyInterface();
    }
    sectionLabel("Accent color");
    ui::row("Presets", [&](const char*) {
        float sz = ImGui::GetFrameHeight();
        for (int i = 0; i < IM_ARRAYSIZE(kAccentPresets); i++) {
            if (i) ImGui::SameLine();
            ImGui::PushID(i);
            ImVec4 c = kAccentPresets[i];
            bool on = std::fabs(c.x - kAccent.x) + std::fabs(c.y - kAccent.y) + std::fabs(c.z - kAccent.z) < 0.01f;
            ImVec2 p = ImGui::GetCursorScreenPos();
            if (ImGui::InvisibleButton("##ac", ImVec2(sz, sz))) {
                kAccent = c;
                applyInterface();
            }
            ImDrawList* dl = ImGui::GetWindowDrawList();
            dl->AddRectFilled(p, ImVec2(p.x + sz, p.y + sz), col32(c), 4.0f);
            if (on || ImGui::IsItemHovered()) dl->AddRect(ImVec2(p.x - 2, p.y - 2), ImVec2(p.x + sz + 2, p.y + sz + 2), IM_COL32(255, 255, 255, on ? 230 : 110), 5.0f, 0, 2.0f);
            if (ImGui::IsItemHovered()) ImGui::SetTooltip("%s", kAccentNames[i]);
            ImGui::PopID();
        }
        return false;
    });
    float c[3] = {kAccent.x, kAccent.y, kAccent.z};
    if (ui::ColorEdit3("Custom", c)) {
        kAccent = ImVec4(c[0], c[1], c[2], 1.0f);
        applyInterface();
    }
    note("Selections, sliders, check boxes and active buttons use the accent color.");
}

void prefsNavigation(App& app) {
    sectionLabel("Orbit & pan");
    float orbit = app.camera.orbitSensitivity / 0.006f;
    if (ui::SliderFloat("Orbit speed", &orbit, 0.2f, 4.0f, "%.2fx", ImGuiSliderFlags_Logarithmic))
        app.camera.orbitSensitivity = 0.006f * orbit;
    ui::Checkbox("Auto perspective", &app.camera.autoPerspective);
    helpMarker("Like Blender: axis views (numpad 1 / 3 / 7) switch to orthographic, orbiting switches back.");
    sectionLabel("Zoom");
    ui::SliderFloat("Zoom speed", &app.zoomSpeed, 0.2f, 4.0f, "%.2fx", ImGuiSliderFlags_Logarithmic);
    ui::Checkbox("Invert wheel direction", &app.invertZoom);
    sectionLabel("Mouse & keyboard");
    ui::Checkbox("Emulate 3 button mouse", &app.emulate3Button);
    helpMarker("Alt + left mouse orbits (Shift: pan, Ctrl: zoom). For laptops and trackpads.");
    ui::Checkbox("Emulate numpad", &app.emulateNumpad);
    helpMarker("The number keys above the letters act as the numpad (1 / 3 / 7 views, 5 ortho, 0 camera...).");
}

void prefsRobots(App& app) {
    sectionLabel("ROS package folders");
    note("ROS robots name their meshes by package (package://ur_description/...). Electro looks above and near the "
         "robot file, in these folders (a few levels down) and in ROS_PACKAGE_PATH; when it cannot find one it asks "
         "once and remembers your answer here.");
    std::vector<std::string> folders = urdf::robotFolders();
    if (folders.empty()) infoRow("", "None yet");
    for (size_t i = 0; i < folders.size(); i++) {
        ImGui::PushID((int)i);
        std::string shown = folders[i];
        ui::row(std::filesystem::path(shown).filename().string().c_str(), [&](const char*) {
            float bw = ImGui::GetFrameHeight();
            float tw = ImGui::GetContentRegionAvail().x - bw - ImGui::GetStyle().ItemSpacing.x;
            std::string s = shown;
            while (s.size() > 4 && ImGui::CalcTextSize(s.c_str()).x > tw - 8) s = "..." + s.substr(4);
            ImGui::AlignTextToFramePadding();
            ImGui::TextUnformatted(s.c_str());
            if (ImGui::IsItemHovered()) ImGui::SetTooltip("%s", shown.c_str());
            ImGui::SameLine(ImGui::GetContentRegionMax().x - bw);
            if (iconButton("##rm", ic::Delete, ImVec2(bw, bw), "Remove this folder", true)) urdf::removeRobotFolder(folders[i]);
            return false;
        });
        ImGui::PopID();
    }
    if (ImGui::Button("Add folder...", ImVec2(-FLT_MIN, 0))) {
        std::string f = folderDialog(app.window, "A folder with ROS robot packages (searched a few levels down)");
        if (!f.empty()) {
            urdf::addRobotFolder(f);
            app.physics.reloadRobotFiles();
        }
    }

    sectionLabel("Robot cache");
    static uint64_t bytes = 0;
    static int files = 0;
    static double when = -10.0;
    if (ImGui::GetTime() - when > 2.0) bytes = urdf::cacheBytes(&files), when = ImGui::GetTime();  // (every 2 s)
    infoRow("Size", "%.1f MB in %d files", bytes / 1048576.0, files);
    note("Prepared robot files: expanded xacro, converted COLLADA meshes and the convex pieces of collision meshes, "
         "computed on a robot's first load. Entries not used for 30 days are removed when Electro starts.");
    float hb = (ImGui::GetContentRegionAvail().x - ImGui::GetStyle().ItemSpacing.x) * 0.5f;
    if (ImGui::Button("Open folder", ImVec2(hb, 0))) openPath(urdf::cacheFolder());
    ImGui::SameLine();
    if (ImGui::Button("Clear cache", ImVec2(hb, 0))) {
        uint64_t freed = urdf::clearCache();
        when = -10.0;
        char b[96];
        snprintf(b, sizeof(b), "Robot cache cleared (%.1f MB)", freed / 1048576.0);
        app.toast(b);
    }
    helpMarker("Frees the space now; robots are prepared again the next time they load (a few seconds each).");
}

void prefsPaths(App& app) {
    sectionLabel("Output");
    std::string shot = screenshotFolder(app);
    pathRow(app, "Screenshots", app.screenshotDir, shot, true, "F12 / Shift+F12 save here.");
    if (!app.screenshotDir.empty() && ImGui::SmallButton("Use the default (Pictures\\Electro)")) app.screenshotDir.clear();
    sectionLabel("Data");
    std::string none;
    pathRow(app, "User data", none, std::filesystem::path(userFile("settings.ini")).parent_path().string(), false,
            "Render settings, preferences, recent files, ROS package folders, the servo library.");
    pathRow(app, "Robot cache", none, urdf::cacheFolder(), false, "Prepared robot files (Preferences > Robots).");
    pathRow(app, "Robot examples", none, paths::mujocoModels(), false, "MuJoCo's bundled models (Add > Robot examples).");
    sectionLabel("Programs");
    pathRow(app, "Electro", none, paths::appRoot(), false, "The app folder (shaders, assets, tools, docs).");
    std::string py = paths::python();
    if (!py.empty()) pathRow(app, "Python", none, std::filesystem::path(py).parent_path().string(), false,
                             "Runs training, xacro and COLLADA conversion (portable Python or the project's .venv).");
    else infoRow("Python", "not found (training and xacro need it)");
}

void prefsSystem(App& app) {
    sectionLabel("Graphics");
    const VkPhysicalDeviceProperties& p = app.ctx.props;
    infoRow("GPU", "%s", p.deviceName);
    infoRow("Vulkan", "%u.%u.%u", VK_API_VERSION_MAJOR(p.apiVersion), VK_API_VERSION_MINOR(p.apiVersion), VK_API_VERSION_PATCH(p.apiVersion));
    infoRow("Driver", "%u.%u", p.driverVersion >> 22, (p.driverVersion >> 14) & 0xFF);
    sectionLabel("Physics");
    infoRow("Engine", "%s", app.physics.backendName().c_str());
    infoRow("Worker threads", "%u", std::max(1u, std::thread::hardware_concurrency()));
    sectionLabel("Defaults");
    if (ImGui::Button("Reset render settings", ImVec2(-FLT_MIN, 0))) {
        resetSettings(app);
        app.toast("Render settings reset to defaults");
    }
    helpMarker("Every setting of the Render, View, World, Lighting and Color tabs back to its default.");
    if (ImGui::Button("Reset preferences", ImVec2(-FLT_MIN, 0))) {
        g_uiScale = 1.0f, g_theme = 0, kAccent = kAccentPresets[0];
        app.camera.orbitSensitivity = 0.006f, app.zoomSpeed = 1.0f, app.invertZoom = false;
        app.camera.autoPerspective = true, app.emulate3Button = false, app.emulateNumpad = false;
        app.showStats = app.showGizmo = app.showHealth = true;
        app.screenshotDir.clear();
        applyInterface();
        app.toast("Preferences reset");
    }
}

void preferencesWindow(App& app) {
    savePrefsIfChanged(app);
    if (!g_showPrefs) return;
    float fs = ImGui::GetFontSize();
    ImGuiViewport* vp = ImGui::GetMainViewport();
    ImGui::SetNextWindowSize(ImVec2(fs * 46, fs * 34), ImGuiCond_FirstUseEver);
    ImGui::SetNextWindowPos(ImVec2(vp->WorkPos.x + vp->WorkSize.x * 0.5f, vp->WorkPos.y + vp->WorkSize.y * 0.5f), ImGuiCond_FirstUseEver,
                            ImVec2(0.5f, 0.5f));
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(0, 0));
    bool open = ImGui::Begin("Preferences", &g_showPrefs, ImGuiWindowFlags_NoCollapse | ImGuiWindowFlags_NoDocking);
    ImGui::PopStyleVar();
    if (!open) {
        ImGui::End();
        return;
    }
    struct Sec {
        uint32_t icon;
        const char* name;
        void (*draw)(App&);
    };
    static const Sec secs[] = {{ic::Render, "Interface", prefsInterface},  {ic::Color, "Themes", prefsThemes},
                               {ic::Camera, "Navigation", prefsNavigation}, {ic::Robots, "Robots", prefsRobots},
                               {ic::Folder, "File Paths", prefsPaths},      {ic::Hardware, "System", prefsSystem}};
    // ---- section list (left)
    float lw = fs * 10.5f;
    ImVec2 wp = ImGui::GetCursorScreenPos();
    ImGui::GetWindowDrawList()->AddRectFilled(wp, ImVec2(wp.x + lw, wp.y + ImGui::GetContentRegionAvail().y), col32(kTopBar, 0.6f));
    ImGui::BeginChild("##prefnav", ImVec2(lw, 0), ImGuiChildFlags_None, ImGuiWindowFlags_NoBackground);
    ImGui::Dummy(ImVec2(0, fs * 0.6f));
    ImDrawList* dl = ImGui::GetWindowDrawList();
    for (int i = 0; i < IM_ARRAYSIZE(secs); i++) {
        ImGui::SetCursorPosX(fs * 0.5f);
        ImVec2 p = ImGui::GetCursorScreenPos();
        float w = lw - fs, h = ImGui::GetFrameHeight() * 1.15f;
        ImGui::PushID(i);
        if (ImGui::InvisibleButton("##sec", ImVec2(w, h))) g_prefsSection = i;
        bool hov = ImGui::IsItemHovered(), on = g_prefsSection == i;
        ImGui::PopID();
        if (on) dl->AddRectFilled(p, ImVec2(p.x + w, p.y + h), col32(kAccent), 4.0f);
        else if (hov) dl->AddRectFilled(p, ImVec2(p.x + w, p.y + h), IM_COL32(255, 255, 255, 16), 4.0f);
        ImU32 tc = on ? IM_COL32(255, 255, 255, 255) : ImGui::GetColorU32(hov ? ImGuiCol_Text : ImGuiCol_TextDisabled);
        drawIcon(dl, ImVec2(p.x + fs * 0.9f, p.y + h * 0.5f), secs[i].icon, tc, fs);
        dl->AddText(ImVec2(p.x + fs * 1.9f, p.y + (h - ImGui::GetTextLineHeight()) * 0.5f), tc, secs[i].name);
        ImGui::Dummy(ImVec2(0, 1));
    }
    ImGui::SetCursorPosY(ImGui::GetWindowHeight() - ImGui::GetTextLineHeight() * 2.2f);
    ImGui::SetCursorPosX(fs * 0.8f);
    ImGui::TextDisabled("Saved automatically");
    ImGui::EndChild();
    ImGui::SameLine(0, 0);
    // ---- the section (right)
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(18, 14));
    ImGui::BeginChild("##prefpage", ImVec2(0, 0), ImGuiChildFlags_AlwaysUseWindowPadding);
    ImGui::PushFont(g_headingFont, ImGui::GetStyle().FontSizeBase * 1.3f);
    ImGui::TextUnformatted(secs[g_prefsSection].name);
    ImGui::PopFont();
    ImGui::Dummy(ImVec2(0, 2));
    secs[g_prefsSection].draw(app);
    endCard();
    ImGui::Dummy(ImVec2(0, 8));
    ImGui::EndChild();
    ImGui::PopStyleVar();
    ImGui::End();
}

// Shows a Properties tab (or brings its own panel forward when it was popped out).
void openPage(App& app, int cat) {
    app.showProperties = true;
    if (g_popped[cat]) ImGui::SetWindowFocus(pageTitle(cat).c_str());
    else g_category = cat;
}

void applyWorkspace(App& app, int i) {
    g_workspace = i;
    PhysicsWorld& w = app.physics;
    bool sel = w.find(app.selectedBody) || w.findRobot(app.selectedRobot);
    if (i == 2 && !w.findRobot(app.selectedRobot) && !w.robots().empty()) {  // Robots: the first robot when none is picked
        editor::select(app, 0, w.robots().front().id);
        sel = true;
    }
    const int cat[5] = {sel ? CAT_OBJECT : CAT_SIM, CAT_RENDER, w.findRobot(app.selectedRobot) ? CAT_ROBOT : CAT_SIM, CAT_TRAIN, CAT_HW};
    openPage(app, cat[i]);
    if (i == 3) g_showCurves = true;
}

void topBar(App& app) {
    PhysicsWorld& w = app.physics;
    bool sim = w.simulating();
    ImGui::PushStyleColor(ImGuiCol_HeaderHovered, kAccent);  // (menus highlight in blue)
    ImGui::PushStyleColor(ImGuiCol_Header, kAccent);
    ImGui::PushStyleVar(ImGuiStyleVar_FramePadding, ImVec2(9, 6));
    ImGui::PushStyleVar(ImGuiStyleVar_ItemSpacing, ImVec2(8, 6));
    if (!ImGui::BeginMainMenuBar()) {
        ImGui::PopStyleVar(2);
        ImGui::PopStyleColor(2);
        return;
    }
    {  // logo
        float h = ImGui::GetWindowHeight();
        ImVec2 p = ImGui::GetCursorScreenPos();
        drawIcon(ImGui::GetWindowDrawList(), ImVec2(p.x + h * 0.45f, ImGui::GetWindowPos().y + h * 0.5f), ic::Ultra,
                 col32(ImVec4(0.95f, 0.62f, 0.22f, 1.0f)), ImGui::GetFontSize() * 1.15f);
        ImGui::Dummy(ImVec2(h * 0.9f, 1));
    }
    ImGui::PushStyleVar(ImGuiStyleVar_ItemSpacing, ImVec2(8, 7));
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(6, 6));
    if (ImGui::BeginMenu("File")) {
        if (ImGui::MenuItem("New Scene", "Ctrl+N")) requestFileOp(app, FileOp::New);
        if (ImGui::MenuItem("Open...", "Ctrl+O")) requestFileOp(app, FileOp::OpenDialog);
        if (ImGui::BeginMenu("Open Recent", !g_recent.empty())) {
            for (const std::string& r : g_recent) {
                if (ImGui::MenuItem(baseName(r).c_str())) requestFileOp(app, FileOp::OpenPath, r);
                if (ImGui::IsItemHovered()) ImGui::SetTooltip("%s", r.c_str());
            }
            ImGui::Separator();
            if (ImGui::MenuItem("Clear list")) {
                g_recent.clear();
                saveRecent(app);
            }
            ImGui::EndMenu();
        }
        if (ImGui::MenuItem("Revert", nullptr, false, !app.scenePath.empty() && sceneDirty(app))) openSceneFileAsync(app, app.scenePath);
        ImGui::Separator();
        if (ImGui::MenuItem("Save", "Ctrl+S")) saveScene(app);
        if (ImGui::MenuItem("Save As...", "Ctrl+Shift+S")) saveSceneAs(app);
        ImGui::Separator();
        if (ImGui::BeginMenu("Import")) {
            if (ImGui::MenuItem("Robot (URDF, MJCF, xacro)...")) {
                std::string path = openRobotFileDialog(app.window);
                if (!path.empty()) physapp::importRobotAsync(app, path);
            }
            if (ImGui::MenuItem("Scene objects from a file (merge)...")) {
                std::string path = openSceneDialog(app);
                if (!path.empty()) {  // (loads it, then puts the current scene's items back next to it)
                    std::vector<PhysicsObject> objs;
                    std::vector<RobotDesc> robs;
                    app.physics.editorState(objs, robs);
                    if (app.physics.load(path)) {
                        for (const PhysicsObject& o : objs) app.physics.addObject(o);
                        for (const RobotDesc& r : robs) app.physics.addRobotCopy(r);
                        app.toast("Merged " + baseName(path));
                    } else app.toast("Could not open " + path);
                }
            }
            ImGui::EndMenu();
        }
        if (ImGui::BeginMenu("Export")) {
            if (ImGui::MenuItem("MuJoCo model (.xml)...")) exportMjcf(app);
            if (ImGui::MenuItem("Screenshot", "F12")) app.screenshotRequest = 1;
            if (ImGui::MenuItem("Screenshot with UI", "Shift+F12")) app.screenshotRequest = 2;
            ImGui::EndMenu();
        }
        ImGui::Separator();
        if (ImGui::MenuItem("Open screenshots folder")) {
            std::error_code ec;
            std::filesystem::create_directories(screenshotFolder(app), ec);
            openPath(screenshotFolder(app));
        }
        if (ImGui::MenuItem("Open user data folder")) openPath(std::filesystem::path(userFile("settings.ini")).parent_path().string());
        ImGui::Separator();
        if (ImGui::MenuItem("Quit", "Ctrl+Q")) glfwSetWindowShouldClose(app.window, 1);
        ImGui::EndMenu();
    }
    if (ImGui::BeginMenu("Edit")) {
        std::string u = editor::undoLabel(app), r = editor::redoLabel(app);
        if (ImGui::MenuItem(u.empty() ? "Undo" : ("Undo " + u).c_str(), "Ctrl+Z", false, !u.empty())) editor::undo(app);
        if (ImGui::MenuItem(r.empty() ? "Redo" : ("Redo " + r).c_str(), "Ctrl+Shift+Z", false, !r.empty())) editor::redo(app);
        if (ImGui::BeginMenu("Undo History", !app.editor.undo.empty())) {
            int n = (int)app.editor.undo.size();
            for (int i = n - 1; i >= std::max(0, n - 20); i--) {
                char b[160];
                snprintf(b, sizeof(b), "%s##h%d", app.editor.undo[i].label.c_str(), i);
                if (ImGui::MenuItem(b))  // back to before this step
                    for (int k = n - 1; k >= i; k--) editor::undo(app);
            }
            ImGui::EndMenu();
        }
        ImGui::Separator();
        bool any = editor::selectionCount(app) > 0;
        bool clip = !app.editor.clipObjects.empty() || !app.editor.clipRobots.empty();
        if (ImGui::MenuItem("Cut", "Ctrl+X", false, any && !sim)) {
            editor::copySelection(app);
            editor::deleteSelection(app);
        }
        if (ImGui::MenuItem("Copy", "Ctrl+C", false, any)) editor::copySelection(app);
        if (ImGui::MenuItem("Paste", "Ctrl+V", false, clip && !sim)) editor::paste(app);
        if (ImGui::MenuItem("Duplicate", "Ctrl+D", false, any && !sim)) editor::duplicateSelection(app);
        if (ImGui::MenuItem("Delete", "Del", false, any)) editor::deleteSelection(app);
        ImGui::Separator();
        if (ImGui::MenuItem("Select All", "Ctrl+A", false, !sim)) editor::selectAll(app);
        if (ImGui::MenuItem("Select None", "Esc", false, any)) editor::clearSelection(app);
        if (ImGui::MenuItem("Group", "Ctrl+G", false, any)) editor::groupSelection(app);
        if (ImGui::MenuItem("Ungroup", "Ctrl+Shift+G", false, any)) editor::moveToFolder(app, "");
        if (ImGui::MenuItem("Hide Selected", "H", false, any)) {
            editor::setHidden(app, true);
            editor::clearSelection(app);
        }
        if (ImGui::MenuItem("Show All", "Alt+H")) {
            for (const PhysicsObject& o : w.objects()) w.find(o.id)->hidden = false;
            for (const RobotDesc& rr : w.robots()) w.findRobot(rr.id)->hidden = false;
        }
        ImGui::Separator();
        if (ImGui::BeginMenu("Snapping")) {
            snapMenuItems(app);
            ImGui::EndMenu();
        }
        ImGui::Separator();
        if (ImGui::MenuItem("Preferences...", "Ctrl+,")) g_showPrefs = true;
        ImGui::EndMenu();
    }
    if (ImGui::BeginMenu("Add")) {
        addMenuItems(app);
        ImGui::EndMenu();
    }
    if (ImGui::BeginMenu("Simulation")) {
        bool playing = physapp::isPlaying(app);
        if (ImGui::MenuItem(playing ? "Pause" : "Play", "P")) {
            if (playing) physapp::pause(app);
            else physapp::play(app);
        }
        if (ImGui::MenuItem("Step one frame")) physapp::stepFrame(app);
        if (ImGui::MenuItem("Stop and reset", "Esc", false, sim)) physapp::stop(app);
        if (ImGui::MenuItem("Reset robot pose", nullptr, false, sim && app.selectedRobot)) w.resetRobotPose(app.selectedRobot);
        ImGui::Separator();
        if (ImGui::MenuItem("Ultra performance (cheap rendering)", nullptr, &app.perfMode)) app.renderer.resetHistory();
        ImGui::MenuItem("Fast-forward physics (training)", nullptr, &w.settings.maxSpeed);
        if (ImGui::MenuItem("Robot grasping settings...")) openPage(app, CAT_SIM);
        if (ImGui::MenuItem("Play in first person", "Shift+P", false, !sim)) physapp::play(app, true);
        bool changed = ImGui::MenuItem("Ground plane", nullptr, &w.settings.ground);
        changed |= ImGui::MenuItem("Scene meshes collide", nullptr, &w.settings.sceneCollision);
        if (changed) w.changed();
        ImGui::Separator();
        if (ImGui::MenuItem("Physics settings...")) openPage(app, CAT_SIM);
        if (ImGui::MenuItem("Training...")) applyWorkspace(app, 3);
        if (ImGui::MenuItem("Hardware input...")) applyWorkspace(app, 4);
        ImGui::EndMenu();
    }
    if (ImGui::BeginMenu("Render")) {
        const char* names[] = {"Low", "Medium", "High", "Epic"};
        ImGui::TextDisabled("Quality");
        for (int q = 0; q < 4; q++)
            if (ImGui::MenuItem(names[q])) {
                applyQualityPreset(app, q);
                app.toast(std::string("Quality: ") + names[q]);
            }
        ImGui::Separator();
        if (ImGui::MenuItem("Cheap rendering", nullptr, &app.perfMode)) app.renderer.resetHistory();
        if (ImGui::MenuItem("Render settings...")) applyWorkspace(app, 1);
        ImGui::Separator();
        if (ImGui::MenuItem("Screenshot", "F12")) app.screenshotRequest = 1;
        if (ImGui::MenuItem("Screenshot with UI", "Shift+F12")) app.screenshotRequest = 2;
        ImGui::EndMenu();
    }
    if (ImGui::BeginMenu("View")) {
        ImGui::MenuItem("Outliner", nullptr, &app.showOutliner);
        ImGui::MenuItem("Timeline", nullptr, &g_showTimeline);
        ImGui::MenuItem("Properties", "N", &app.showProperties);
        ImGui::MenuItem("Training Curves", nullptr, &g_showCurves);
        if (ImGui::BeginMenu("Pages as panels")) {
            for (int i = 0; i < CAT_COUNT; i++) ImGui::MenuItem(kCategories[i].name, nullptr, &g_popped[i]);
            ImGui::EndMenu();
        }
        ImGui::MenuItem("Statistics", nullptr, &app.showStats);
        ImGui::MenuItem("Navigation gizmo", nullptr, &app.showGizmo);
        ImGui::MenuItem("Collision shapes", nullptr, &app.showCollision);
        ImGui::MenuItem("Contacts and forces", nullptr, &app.showContacts);
        ImGui::MenuItem("Physics warnings", nullptr, &app.showHealth);
        ImGui::Separator();
        viewMenuItems(app);
        ImGui::Separator();
        if (ImGui::MenuItem("Toggle Fullscreen", "F11")) app.fullscreenRequest = true;
        if (ImGui::MenuItem("Hide UI", "Ctrl+Space")) app.showUi = false;
        if (ImGui::MenuItem("Reset layout")) app.resetLayout = true;
        ImGui::EndMenu();
    }
    if (ImGui::BeginMenu("Help")) {
        ImGui::MenuItem("Keyboard and mouse", nullptr, &app.showHelp);
        if (ImGui::MenuItem("Project guide")) openPath(paths::appRoot() + "/docs/PROJECT_GUIDE.md");
        if (ImGui::MenuItem("Blender add-on folder")) openPath(paths::appRoot() + "/blender_addon");
        ImGui::Separator();
        if (ImGui::MenuItem("About Electro")) g_showAbout = true;
        ImGui::EndMenu();
    }
    ImGui::PopStyleVar(2);

    // ---- workspace tabs (Blender's top bar): each opens the matching page
    {
        static const char* kWs[5] = {"Layout", "Rendering", "Robots", "Training", "Hardware"};
        float h = ImGui::GetWindowHeight();
        ImDrawList* dl = ImGui::GetWindowDrawList();
        float x = ImGui::GetCursorScreenPos().x + 14, y = ImGui::GetWindowPos().y;
        for (int i = 0; i < 5; i++) {
            ImVec2 ts = ImGui::CalcTextSize(kWs[i]);
            float tw = ts.x + 20;
            ImGui::SetCursorScreenPos(ImVec2(x, y));
            ImGui::PushID(i);
            if (ImGui::InvisibleButton("##ws", ImVec2(tw, h))) applyWorkspace(app, i);
            bool hov = ImGui::IsItemHovered(), on = g_workspace == i;
            ImGui::PopID();
            if (on) dl->AddRectFilled(ImVec2(x, y + 3), ImVec2(x + tw, y + h), col32(kHeaderBg), 5.0f, ImDrawFlags_RoundCornersTop);
            else if (hov) dl->AddRectFilled(ImVec2(x, y + 3), ImVec2(x + tw, y + h), IM_COL32(255, 255, 255, 14), 5.0f, ImDrawFlags_RoundCornersTop);
            dl->AddText(ImVec2(x + 10, y + (h - ts.y) * 0.5f + 1),
                        col32(on || hov ? ImVec4(0.95f, 0.95f, 0.95f, 1) : ImVec4(0.65f, 0.65f, 0.65f, 1)), kWs[i]);
            x += tw + 2;
        }
        ImGui::SetCursorScreenPos(ImVec2(x, y));
        ImGui::Dummy(ImVec2(1, h));
    }

    // ---- right: the scene file and the Blender link
    {
        std::string scene = sceneName(app) + (sceneDirty(app) ? "  *" : "");
        char status[96];
        snprintf(status, sizeof(status), "%s Blender", app.bridge.connected() ? "●" : "○");
        bool linked = app.bridge.connected();
        float ws = ImGui::CalcTextSize(scene.c_str()).x, wb = linked ? ImGui::CalcTextSize(status).x : -20.0f;
        float right = ImGui::GetWindowWidth() - ImGui::GetStyle().WindowPadding.x - 6;
        ImGui::SameLine(right - wb - ws - 28);
        ImGui::TextColored(sceneDirty(app) ? ImVec4(0.95f, 0.75f, 0.40f, 1) : ImVec4(0.72f, 0.72f, 0.72f, 1), "%s", scene.c_str());
        if (ImGui::IsItemHovered()) ImGui::SetTooltip("%s", app.scenePath.empty() ? "Not saved yet (Ctrl+S)" : app.scenePath.c_str());
        if (linked) ImGui::SameLine(right - wb);
        if (!linked) {
        } else if (app.addonProtocol < kBridgeProtocol) ImGui::TextColored(ImVec4(1.0f, 0.35f, 0.3f, 1), "%s", status);
        else ImGui::TextColored(ImVec4(0.4f, 0.9f, 0.55f, 1), "%s", status);
        if (linked && ImGui::IsItemHovered())
            ImGui::SetTooltip(app.addonProtocol < kBridgeProtocol ? "Update the add-on and restart Blender" : "Blender is streaming its scene");
    }
    ImGui::EndMainMenuBar();
    ImGui::PopStyleVar(2);
    ImGui::PopStyleColor(2);
}

// ------------------------------------------------------------------ viewport header + toolbar (Blender's 3D view)
float g_vpHeaderH = 0.0f, g_toolbarW = 0.0f;

// A flat header button that opens a menu (View / Select / Add).
void headerMenu(const char* label, App& app, void (*items)(App&)) {
    ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0, 0, 0, 0));
    ImGui::PushStyleColor(ImGuiCol_ButtonHovered, ImVec4(1, 1, 1, 0.08f));
    ImGui::PushStyleVar(ImGuiStyleVar_FrameBorderSize, 0.0f);
    std::string id = std::string("##hm") + label;
    if (ImGui::Button(label)) ImGui::OpenPopup(id.c_str());
    ImGui::PopStyleVar();
    ImGui::PopStyleColor(2);
    ImGui::PushStyleColor(ImGuiCol_HeaderHovered, kAccent);
    ImGui::PushStyleVar(ImGuiStyleVar_ItemSpacing, ImVec2(8, 7));
    if (ImGui::BeginPopup(id.c_str())) {
        items(app);
        ImGui::EndPopup();
    }
    ImGui::PopStyleVar();
    ImGui::PopStyleColor();
}

void selectMenuItems(App& app) {
    bool sim = app.physics.simulating();
    if (ImGui::MenuItem("All", "Ctrl+A", false, !sim)) editor::selectAll(app);
    if (ImGui::MenuItem("None", "Esc")) editor::clearSelection(app);
    if (ImGui::MenuItem("Invert")) {
        std::unordered_set<uint32_t> b = app.editor.bodies, r = app.editor.robots;
        editor::clearSelection(app);
        for (const PhysicsObject& o : app.physics.objects())
            if (!b.count(o.id) && !o.hidden) editor::select(app, o.id, 0, editor::Pick::Add);
        for (const RobotDesc& rd : app.physics.robots())
            if (!rd.transient && !r.count(rd.id) && !rd.hidden) editor::select(app, 0, rd.id, editor::Pick::Add);
    }
    ImGui::Separator();
    if (ImGui::MenuItem("All objects")) {
        editor::clearSelection(app);
        for (const PhysicsObject& o : app.physics.objects())
            if (!o.hidden) editor::select(app, o.id, 0, editor::Pick::Add);
    }
    if (ImGui::MenuItem("All robots")) {
        editor::clearSelection(app);
        for (const RobotDesc& rd : app.physics.robots())
            if (!rd.transient && !rd.hidden) editor::select(app, 0, rd.id, editor::Pick::Add);
    }
    std::vector<std::string> fs = editor::folders(app);
    if (!fs.empty() && ImGui::BeginMenu("Group")) {
        for (const std::string& f : fs)
            if (ImGui::MenuItem(f.c_str())) editor::selectFolder(app, f, false);
        ImGui::EndMenu();
    }
}

void viewportHeader(App& app) {
    PhysicsWorld& w = app.physics;
    float h = ImGui::GetFrameHeight() + 8;
    g_vpHeaderH = h;
    ImGui::SetNextWindowPos(g_viewMin);
    ImGui::SetNextWindowSize(ImVec2(g_viewMax.x - g_viewMin.x, h));
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(8, 4));
    ImGui::PushStyleVar(ImGuiStyleVar_WindowRounding, 0.0f);
    ImGui::PushStyleVar(ImGuiStyleVar_WindowBorderSize, 0.0f);
    ImGui::PushStyleVar(ImGuiStyleVar_FrameBorderSize, 0.0f);
    ImGui::PushStyleColor(ImGuiCol_WindowBg, ImVec4(kHeaderBg.x, kHeaderBg.y, kHeaderBg.z, 0.94f));
    ImGui::Begin("##vpheader", nullptr,
                 ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoSavedSettings | ImGuiWindowFlags_NoDocking |
                     ImGuiWindowFlags_NoFocusOnAppearing | ImGuiWindowFlags_NoBringToFrontOnFocus | ImGuiWindowFlags_NoNav |
                     ImGuiWindowFlags_NoScrollbar);
    ImGui::PopStyleColor();
    ImGui::PopStyleVar(3);

    // ---- left: menus
    headerMenu("View", app, viewMenuItems);
    ImGui::SameLine(0, 2);
    headerMenu("Select", app, selectMenuItems);
    ImGui::SameLine(0, 2);
    headerMenu("Add", app, addMenuItems);

    // ---- middle: transform orientation, snapping, playback
    float fh = ImGui::GetFrameHeight();
    float midW = fh * 4.6f + fh * 2.2f + 16 + fh * 1.3f * 5;
    ImGui::SameLine(std::max(ImGui::GetCursorPosX() + 20, (g_viewMax.x - g_viewMin.x) * 0.5f - midW * 0.5f));
    {
        tgizmo::State& st = app.xgizmo;
        ImGui::SetNextItemWidth(fh * 4.6f);
        const char* orient[2] = {"Global", "Local"};
        int o = st.local ? 1 : 0;
        std::string preview = icon(st.local ? ic::Local : ic::World) + "  " + orient[o];
        if (beginCombo("##orient", preview.c_str())) {
            for (int i = 0; i < 2; i++)
                if (ImGui::Selectable(orient[i], o == i)) st.local = i == 1;
            ImGui::EndCombo();
        }
        if (ImGui::IsItemHovered()) ImGui::SetTooltip("Transform orientation: the gizmo's axes follow the world or the object");
        ImGui::SameLine(0, 10);
        bool on = app.editor.snap;
        if (on) ImGui::PushStyleColor(ImGuiCol_Button, kAccent);
        char tip[160];
        snprintf(tip, sizeof(tip), "Snapping %s (%g m, %g°). Ctrl while dragging inverts it", on ? "on" : "off", app.editor.snapMove,
                 app.editor.snapRotDeg);
        if (iconButton("##snap", ic::Magnet, ImVec2(fh * 1.2f, fh), tip, !on)) app.editor.snap = !on;
        if (on) ImGui::PopStyleColor();
        ImGui::SameLine(0, 1);
        if (ImGui::ArrowButton("##snapmenu", ImGuiDir_Down)) ImGui::OpenPopup("##snapopts");
        if (ImGui::BeginPopup("##snapopts")) {
            snapMenuItems(app);
            ImGui::EndPopup();
        }
        ImGui::SameLine(0, 16);
        simButtons(app, true);
        if (w.simulating()) {
            ImGui::SameLine();
            bool playing = w.state() == SimState::Playing;
            ImGui::TextColored(playing ? ImVec4(0.4f, 0.9f, 0.55f, 1) : ImVec4(1, 0.8f, 0.3f, 1), "%s %.1f s",
                               w.starting() ? "STARTING" : playing ? "PLAYING" : "PAUSED", w.simTime());
        }
    }

    // ---- right: frame rate
    {
        char fps[96];
        bool fast = w.settings.maxSpeed && w.simulating();  // (the redraw rate is capped on purpose: say so)
        if (fast) snprintf(fps, sizeof(fps), "Fast physics: redraw %.0f Hz   %.0f fps", w.settings.renderHz, app.fps);
        else snprintf(fps, sizeof(fps), "%.0f fps", app.fps);
        float tw = ImGui::CalcTextSize(fps).x;
        ImGui::SameLine(std::max(ImGui::GetCursorPosX() + 10, ImGui::GetWindowWidth() - tw - 14));
        if (fast) ImGui::TextColored(ImVec4(1.0f, 0.82f, 0.25f, 1), "%s", fps);
        else ImGui::TextDisabled("%s", fps);
        if (fast && ImGui::IsItemHovered())
            ImGui::SetTooltip("Ultra performance / Physics as fast as possible: the window is redrawn %.0f times a second and the "
                              "rest of the time goes to physics. Turn it off (lightning button) for a smooth view.", w.settings.renderHz);
    }
    ImGui::End();
    ImGui::PopStyleVar();
}

// The tool shelf on the left of the viewport (Blender's toolbar): Select, Move, Rotate.
void viewportToolbar(App& app) {
    tgizmo::State& st = app.xgizmo;
    float bs = ImGui::GetFrameHeight() * 1.45f;
    g_toolbarW = bs + 10;
    ImGui::SetNextWindowPos(ImVec2(g_viewMin.x + 6, g_viewMin.y + g_vpHeaderH + 6));
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(4, 4));
    ImGui::PushStyleVar(ImGuiStyleVar_ItemSpacing, ImVec2(0, 2));
    ImGui::PushStyleVar(ImGuiStyleVar_WindowRounding, 6.0f);
    ImGui::PushStyleColor(ImGuiCol_WindowBg, ImVec4(0.16f, 0.16f, 0.16f, 0.92f));
    ImGui::Begin("##toolbar", nullptr,
                 ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoSavedSettings | ImGuiWindowFlags_NoDocking |
                     ImGuiWindowFlags_NoFocusOnAppearing | ImGuiWindowFlags_NoNav | ImGuiWindowFlags_AlwaysAutoResize);
    ImGui::PopStyleColor();
    bool editing = !app.physics.simulating();
    struct Tool {
        uint32_t icon;
        const char* tip;
    } tools[4] = {{ic::Pointer, "Select (Q)\nClick picks, Shift+click adds, drag on empty space: box select"},
                  {ic::Move, "Move (W)\nDrag an arrow, a square or the centre"},
                  {ic::Rotate, "Rotate (E)\nDrag a ring"},
                  {0xe0a2 /*arrows-out*/, "Scale (R)\nDrag an axis square, or the centre ring for all axes (Ctrl: 0.1x steps)"}};
    ImDrawList* dl = ImGui::GetWindowDrawList();
    for (int i = 0; i < 4; i++) {
        ImGui::PushID(i);
        ImVec2 p = ImGui::GetCursorScreenPos();
        if (ImGui::InvisibleButton("##tool", ImVec2(bs, bs))) st.mode = (tgizmo::Mode)i;
        bool hov = ImGui::IsItemHovered(), on = (int)st.mode == i;
        if (on) dl->AddRectFilled(p, ImVec2(p.x + bs, p.y + bs), col32(kAccent), 5.0f);
        else if (hov) dl->AddRectFilled(p, ImVec2(p.x + bs, p.y + bs), IM_COL32(255, 255, 255, 22), 5.0f);
        ImU32 c = !editing ? IM_COL32(120, 120, 120, 255) : on || hov ? IM_COL32(255, 255, 255, 255) : IM_COL32(200, 200, 200, 255);
        drawIcon(dl, ImVec2(p.x + bs * 0.5f, p.y + bs * 0.5f), tools[i].icon, c, ImGui::GetFontSize() * 1.2f);
        if (hov) ImGui::SetTooltip("%s", tools[i].tip);
        ImGui::PopID();
    }
    {  // ---- display toggles
        ImVec2 sp = ImGui::GetCursorScreenPos();
        ImGui::Dummy(ImVec2(bs, 6));
        dl->AddLine(ImVec2(sp.x + 4, sp.y + 3), ImVec2(sp.x + bs - 4, sp.y + 3), IM_COL32(255, 255, 255, 30));
        ImVec2 p = ImGui::GetCursorScreenPos();
        if (ImGui::InvisibleButton("##collision", ImVec2(bs, bs))) app.showCollision = !app.showCollision;
        bool hov = ImGui::IsItemHovered(), on = app.showCollision;
        if (on) dl->AddRectFilled(p, ImVec2(p.x + bs, p.y + bs), col32(kAccent), 5.0f);
        else if (hov) dl->AddRectFilled(p, ImVec2(p.x + bs, p.y + bs), IM_COL32(255, 255, 255, 22), 5.0f);
        drawIcon(dl, ImVec2(p.x + bs * 0.5f, p.y + bs * 0.5f), 0xec7c /*cube-transparent*/,
                 on || hov ? IM_COL32(255, 255, 255, 255) : IM_COL32(200, 200, 200, 255), ImGui::GetFontSize() * 1.2f);
        if (hov) ImGui::SetTooltip("Show collision shapes (%s)\nThe shapes physics uses for every object and robot", on ? "on" : "off");
        p = ImGui::GetCursorScreenPos();
        if (ImGui::InvisibleButton("##contacts", ImVec2(bs, bs))) app.showContacts = !app.showContacts;
        hov = ImGui::IsItemHovered(), on = app.showContacts;
        if (on) dl->AddRectFilled(p, ImVec2(p.x + bs, p.y + bs), col32(kAccent), 5.0f);
        else if (hov) dl->AddRectFilled(p, ImVec2(p.x + bs, p.y + bs), IM_COL32(255, 255, 255, 22), 5.0f);
        drawIcon(dl, ImVec2(p.x + bs * 0.5f, p.y + bs * 0.5f), 0xe09a /*arrows-in*/,
                 on || hov ? IM_COL32(255, 255, 255, 255) : IM_COL32(200, 200, 200, 255), ImGui::GetFontSize() * 1.2f);
        if (hov)
            ImGui::SetTooltip("Show contacts (%s)\nWhile simulating: where things touch and how hard they push (arrows, newtons on "
                              "robot contacts; red = overlapping)", on ? "on" : "off");
    }
    ImGui::End();
    ImGui::PopStyleVar(3);
}

// Physics warnings in plain words (bottom left of the viewport while simulating). Events (a slip, an overlap,
// instability) go into a log that stays until Clear or Stop, with when they last happened and how often; states (a
// joint on its limit, a blocked servo, a motor at full force) are listed while they last. Click one to select it.
struct HealthEntry {
    PhysicsIssue issue;
    double firstReal = 0.0, lastReal = 0.0;  // ImGui time
    double simTime = 0.0;                    // simulation time it last happened
    int count = 0;
    bool active = false;  // seen in the last check
};
std::map<std::string, HealthEntry> g_healthLog;
std::vector<std::pair<double, PhysicsIssue::Kind>> g_healthMarks;  // events on the timeline (sim time)
float g_timelineH = 0.0f;

void healthPanel(App& app) {
    using Entry = HealthEntry;
    auto& log = g_healthLog;
    static bool collapsed = false;
    PhysicsWorld& w = app.physics;
    double now = ImGui::GetTime();
    if (!w.simulating()) {
        log.clear();
        g_healthMarks.clear();
        return;
    }
    if (w.state() == SimState::Playing)  // (after a rewind the old future is replaced: its marks go)
        while (!g_healthMarks.empty() && g_healthMarks.back().first > w.simTime() + 1e-6) g_healthMarks.pop_back();
    auto isEvent = [](const PhysicsIssue& i) {
        return i.kind == PhysicsIssue::Slipping || i.kind == PhysicsIssue::Overlap || i.kind == PhysicsIssue::Unstable;
    };
    if (w.state() == SimState::Playing) {  // (paused: the list stays as it was)
        static std::vector<PhysicsIssue> issues;
        w.health(issues);
        for (auto& [k, e] : log) e.active = false;
        for (const PhysicsIssue& is : issues) {
            std::string key;  // (without the numbers: a value that changes is the same warning)
            for (char ch : is.text)
                if (!(ch >= '0' && ch <= '9') && ch != '.' && ch != '-') key += ch;
            Entry& e = log[key];
            bool fresh = e.count == 0 || (now - e.lastReal) > 0.5;  // (a new occurrence, not the same one going on)
            if (e.count == 0) e.firstReal = now;
            if (fresh) e.count++;
            if (fresh && isEvent(is)) g_healthMarks.push_back({w.simTime(), is.kind});
            e.issue = is, e.lastReal = now, e.simTime = w.simTime(), e.active = true;
        }
        for (auto it = log.begin(); it != log.end();) {  // states disappear 1.5 s after they end; events stay
            bool drop = !isEvent(it->second.issue) && !it->second.active && now - it->second.lastReal > 1.5;
            it = drop ? log.erase(it) : std::next(it);
        }
    }
    std::vector<const Entry*> show;
    for (auto& [k, e] : log)
        if (isEvent(e.issue) || e.active ? (isEvent(e.issue) || e.lastReal - e.firstReal >= 0.3) : true) show.push_back(&e);
    if (!app.showHealth || show.empty()) return;
    std::sort(show.begin(), show.end(), [](const Entry* a, const Entry* b) {
        if (a->active != b->active) return a->active;
        return a->lastReal > b->lastReal;
    });
    float wrap = ImGui::GetFontSize() * 28.0f;
    ImGui::SetNextWindowPos(ImVec2(g_viewMin.x + g_toolbarW + 14, g_viewMax.y - g_timelineH - 12), ImGuiCond_Always, ImVec2(0.0f, 1.0f));
    ImGui::SetNextWindowBgAlpha(0.94f);
    ImGui::PushStyleColor(ImGuiCol_Border, ImVec4(0.95f, 0.65f, 0.2f, 0.8f));
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(10, 8));
    ImGui::PushStyleVar(ImGuiStyleVar_WindowBorderSize, 1.5f);
    ImGui::Begin("##health", nullptr,
                 ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_AlwaysAutoResize | ImGuiWindowFlags_NoSavedSettings |
                     ImGuiWindowFlags_NoFocusOnAppearing | ImGuiWindowFlags_NoNav | ImGuiWindowFlags_NoDocking);
    ImGui::TextColored(ImVec4(1.0f, 0.75f, 0.3f, 1), "%s  Physics warnings (%zu)", icon(0xe4e0).c_str(), show.size());
    ImGui::SameLine(0, 16);
    if (ImGui::SmallButton(collapsed ? "Show" : "Hide")) collapsed = !collapsed;
    ImGui::SameLine();
    if (ImGui::SmallButton("Clear")) log.clear(), g_healthMarks.clear();
    if (!collapsed) {
        int n = 0;
        for (const Entry* e : show) {
            if (n++ == 8) {
                ImGui::TextDisabled("... and %zu more", show.size() - 8);
                break;
            }
            const PhysicsIssue& is = e->issue;
            ImVec4 col = is.kind == PhysicsIssue::Unstable || is.kind == PhysicsIssue::Overlap ? ImVec4(1.0f, 0.45f, 0.4f, 1)
                         : is.kind == PhysicsIssue::Slipping || is.kind == PhysicsIssue::ForceLimit ? ImVec4(1.0f, 0.75f, 0.3f, 1)
                                                                                                      : ImVec4(0.9f, 0.9f, 0.9f, 1);
            if (!e->active) col.w = 0.6f;  // (over: kept in the log)
            ImGui::PushStyleColor(ImGuiCol_Text, col);
            ImGui::PushTextWrapPos(ImGui::GetCursorPosX() + wrap);
            char when[64];
            if (e->active) snprintf(when, sizeof(when), "now%s", e->count > 1 ? "" : "");
            else snprintf(when, sizeof(when), "t = %.1f s", e->simTime);
            if (e->count > 1) snprintf(when + strlen(when), sizeof(when) - strlen(when), "  x%d", e->count);
            ImGui::Bullet();
            ImGui::SameLine();
            ImGui::TextWrapped("%s   (%s)", is.text.c_str(), when);
            ImGui::PopTextWrapPos();
            ImGui::PopStyleColor();
            if (ImGui::IsItemHovered()) ImGui::SetMouseCursor(ImGuiMouseCursor_Hand);
            if (ImGui::IsItemClicked()) {
                if (is.object) editor::select(app, is.object, 0);
                else if (is.robot) {
                    editor::select(app, 0, is.robot);
                    openPage(app, CAT_ROBOT);
                }
            }
        }
    }
    ImGui::End();
    ImGui::PopStyleVar(2);
    ImGui::PopStyleColor();
}

// ---------------------------------------------------------------- Timeline (Blender's Timeline editor)
// An area docked under the viewport, laid out and coloured like Blender 5.2's (its factory theme): a header (editor
// type, Playback / Recording / View / Marker menus, the record toggle, the six transport buttons, the current frame,
// Start / End) over the region: the frame numbers on the dark scrubbing strip, the playhead (blue box + line), the
// darkened outside of the frame range, physics warnings as markers and the recording as a cache strip (rigid-body
// orange). Frames are 1/60 s of simulation time. Click / drag scrubs, the wheel zooms, Ctrl+wheel or the middle
// button pans, Home frames all; over it: arrows step frames, Shift+arrows jump to the ends, Up / Down to markers,
// Space plays, Shift+Ctrl+Space plays backwards.
namespace tl {
const ImU32 kScrub = IM_COL32(0x1D, 0x1D, 0x1D, 255);      // regions.scrubbing.back
const ImU32 kScrubText = IM_COL32(0x80, 0x80, 0x80, 255);  // regions.scrubbing.text
const ImU32 kGridMajor = IM_COL32(0x16, 0x16, 0x16, 150);  // dopesheet grid
const ImU32 kGridMinor = IM_COL32(0x16, 0x16, 0x16, 60);
const ImU32 kPlayhead = IM_COL32(0x47, 0x72, 0xB3, 255);   // common.anim.playhead
const ImU32 kOutside = IM_COL32(0x17, 0x17, 0x17, 155);    // outside the frame range (back -25, alpha -100)
const ImU32 kMarkerText = IM_COL32(255, 255, 255, 128);    // scrubbing.time_marker
const ImU32 kWidget = IM_COL32(0x54, 0x54, 0x54, 255), kWidgetHover = IM_COL32(0x65, 0x65, 0x65, 255);
const ImU32 kWidgetText = IM_COL32(0xE6, 0xE6, 0xE6, 255), kOutline = IM_COL32(0x3D, 0x3D, 0x3D, 255);
const ImU32 kSel = IM_COL32(0x47, 0x72, 0xB3, 255);       // wcol inner_sel
constexpr double kFps = 60.0;
struct State {
    double v0 = -25.0, v1 = 625.0;  // visible frames
    double fitHi = 600.0, fitLo = 0.0, lastStep = 0.0;  // (the fitted view's end, the label spacing last drawn)
    bool autoFit = true;            // until the view is zoomed / panned (Home: back)
    bool seconds = false, markers = true, cache = true, follow = true;
    bool hovered = false, scrubbing = false, wasPlaying = false;
    int selMarker = -1;
};
State g;

int frameOfTime(double t) { return (int)std::lround(t * kFps); }
double currentFrame(App& app) {
    PhysicsWorld& w = app.physics;
    if (!w.simulating()) return 0.0;
    return (w.cursor() >= 0 ? w.recordedTime((size_t)w.cursor()) : w.simTime()) * kFps;
}
void seekFrame(App& app, double f) {
    PhysicsWorld& w = app.physics;
    if (!w.simulating() || w.recordedFrames() == 0) return;
    app.replayDir = 0;
    w.seek(physapp::frameNear(w, f / kFps));
}
void stepFrames(App& app, int d) {
    PhysicsWorld& w = app.physics;
    size_t n = w.recordedFrames();
    if (!w.simulating() || n == 0) return;
    app.replayDir = 0;
    long long i = w.cursor() >= 0 ? w.cursor() : (long long)n - 1;
    if (d > 0 && (w.cursor() < 0 || i + 1 >= (long long)n)) {  // past the newest: simulate one more frame
        if (w.state() != SimState::Playing) physapp::stepFrame(app);
        return;
    }
    w.seek((size_t)std::clamp(i + d, 0LL, (long long)n - 1));
}
void jumpStart(App& app) { seekFrame(app, std::max((double)app.frameStart, app.physics.recordedFrames() ? app.physics.recordedTime(0) * kFps : 0.0)); }
void jumpEnd(App& app) {
    PhysicsWorld& w = app.physics;
    size_t n = w.recordedFrames();
    if (!w.simulating() || n == 0) return;
    app.replayDir = 0;
    if (app.frameEnd < w.recordedTime(n - 1) * kFps) seekFrame(app, app.frameEnd);
    else w.live();  // (the newest moment, paused)
}
void jumpMarker(App& app, int dir) {
    double cur = currentFrame(app);
    double best = dir > 0 ? 1e18 : -1e18;
    for (auto& [t, kind] : g_healthMarks) {
        double f = t * kFps;
        if (dir > 0 && f > cur + 0.5 && f < best) best = f;
        if (dir < 0 && f < cur - 0.5 && f > best) best = f;
    }
    if (std::fabs(best) < 1e17) seekFrame(app, best);
}
void togglePlay(App& app) {
    if (physapp::isPlaying(app)) physapp::pause(app);
    else physapp::play(app);
}
void frameAll() { g.autoFit = true; }
const char* markerName(PhysicsIssue::Kind k) {
    switch (k) {
        case PhysicsIssue::Overlap: return "overlap";
        case PhysicsIssue::Slipping: return "slip";
        case PhysicsIssue::JointLimit: return "joint limit";
        case PhysicsIssue::ServoBlocked: return "servo blocked";
        case PhysicsIssue::ForceLimit: return "full force";
        default: return "unstable";
    }
}
ImU32 markerColor(PhysicsIssue::Kind k) { return k == PhysicsIssue::Slipping || k == PhysicsIssue::ForceLimit ? IM_COL32(255, 180, 60, 255) : IM_COL32(255, 85, 70, 255); }

// Blender's transport icons, drawn: 0 jump to start, 1 previous marker, 2 play reverse, 3 play, 4 next marker,
// 5 jump to end, 6 pause.
void transportIcon(ImDrawList* dl, ImVec2 c, int kind, ImU32 col, float s) {
    float h = s * 0.5f;  // triangle half height
    auto triR = [&](float x, float y, float hh) { dl->AddTriangleFilled(ImVec2(x - hh * 0.85f, y - hh), ImVec2(x - hh * 0.85f, y + hh), ImVec2(x + hh * 0.85f, y), col); };
    auto triL = [&](float x, float y, float hh) { dl->AddTriangleFilled(ImVec2(x + hh * 0.85f, y - hh), ImVec2(x - hh * 0.85f, y), ImVec2(x + hh * 0.85f, y + hh), col); };
    auto diamond = [&](float x, float y, float r) {
        dl->AddQuadFilled(ImVec2(x, y - r), ImVec2(x + r, y), ImVec2(x, y + r), ImVec2(x - r, y), col);
    };
    switch (kind) {
        case 0: dl->AddRectFilled(ImVec2(c.x - h * 1.1f, c.y - h), ImVec2(c.x - h * 0.7f, c.y + h), col); triL(c.x + h * 0.25f, c.y, h); break;
        case 5: dl->AddRectFilled(ImVec2(c.x + h * 0.7f, c.y - h), ImVec2(c.x + h * 1.1f, c.y + h), col); triR(c.x - h * 0.25f, c.y, h); break;
        case 1: triL(c.x - h * 0.75f, c.y, h * 0.6f); diamond(c.x + h * 0.55f, c.y, h * 0.72f); break;
        case 4: diamond(c.x - h * 0.55f, c.y, h * 0.72f); triR(c.x + h * 0.75f, c.y, h * 0.6f); break;
        case 2: triL(c.x, c.y, h); break;
        case 3: triR(c.x, c.y, h); break;
        default:
            dl->AddRectFilled(ImVec2(c.x - h * 0.75f, c.y - h), ImVec2(c.x - h * 0.2f, c.y + h), col);
            dl->AddRectFilled(ImVec2(c.x + h * 0.2f, c.y - h), ImVec2(c.x + h * 0.75f, c.y + h), col);
    }
}

// A Blender widget background (wcol: inner #545454, outline #3D3D3D, roundness 0.4); corners: ImDrawFlags.
void widgetBg(ImDrawList* dl, ImVec2 a, ImVec2 b, bool hov, bool on, ImDrawFlags corners) {
    float r = (b.y - a.y) * 0.2f;
    dl->AddRectFilled(a, b, on ? kSel : hov ? kWidgetHover : kWidget, r, corners);
    dl->AddRect(a, b, kOutline, r, 1.0f, corners);  // (1.92.8: thickness before flags)
}

// One button of a joined row (Blender's aligned buttons). Returns true when clicked.
bool joinedButton(const char* id, ImVec2 size, ImDrawFlags corners, int iconKind, const char* tip, bool on = false) {
    ImVec2 p = ImGui::GetCursorScreenPos();
    bool pressed = ImGui::InvisibleButton(id, size);
    bool hov = ImGui::IsItemHovered();
    ImDrawList* dl = ImGui::GetWindowDrawList();
    widgetBg(dl, p, ImVec2(p.x + size.x, p.y + size.y), hov, on, corners);
    transportIcon(dl, ImVec2(p.x + size.x * 0.5f, p.y + size.y * 0.5f), iconKind, hov ? IM_COL32_WHITE : kWidgetText, size.y * 0.52f);
    if (hov && tip) ImGui::SetTooltip("%s", tip);
    return pressed;
}

// Blender's number field: grey box, the value centred (or a label on the left and the value on the right),
// arrows at both ends on hover (click: -1 / +1), drag to change, double-click to type.
bool numberField(const char* id, const char* label, int* v, int lo, int hi, float width, ImDrawFlags corners, const char* tip) {
    ImVec2 p = ImGui::GetCursorScreenPos();
    float fh = ImGui::GetFrameHeight();
    ImGuiID gid = ImGui::GetID(id);
    bool typing = ImGui::TempInputIsActive(gid);
    ImGui::PushStyleColor(ImGuiCol_FrameBg, ImVec4(0, 0, 0, 0));
    ImGui::PushStyleColor(ImGuiCol_FrameBgHovered, ImVec4(0, 0, 0, 0));
    ImGui::PushStyleColor(ImGuiCol_FrameBgActive, ImVec4(0, 0, 0, 0));
    if (!typing) ImGui::PushStyleColor(ImGuiCol_Text, ImVec4(0, 0, 0, 0));
    ImGui::PushStyleVar(ImGuiStyleVar_FrameBorderSize, 0.0f);
    ImDrawList* dl = ImGui::GetWindowDrawList();
    // (the background goes under the widget: drawn first, with the hover state of the last frame)
    static ImGuiID lastHov = 0;
    bool hovPrev = lastHov == gid;
    if (!typing) widgetBg(dl, p, ImVec2(p.x + width, p.y + fh), hovPrev, false, corners);
    ImGui::SetNextItemWidth(width);
    int before = *v;
    bool changed = ImGui::DragInt(id, v, 0.25f, lo, hi, "%d", ImGuiSliderFlags_AlwaysClamp);
    bool hov = ImGui::IsItemHovered();
    if (hov) lastHov = gid;
    else if (lastHov == gid) lastHov = 0;
    if (ImGui::IsItemDeactivated() && !typing && ImGui::GetIO().MouseDragMaxDistanceSqr[0] < 9.0f) {  // a click on an arrow
        float mx = ImGui::GetIO().MousePos.x;
        if (mx < p.x + 14) *v = std::max(lo, *v - 1);
        else if (mx > p.x + width - 14) *v = std::min(hi, *v + 1);
    }
    changed |= *v != before;
    ImGui::PopStyleVar();
    ImGui::PopStyleColor(typing ? 3 : 4);
    if (!typing) {
        char val[32];
        snprintf(val, sizeof(val), "%d", *v);
        ImVec2 vs = ImGui::CalcTextSize(val);
        float ty = p.y + (fh - vs.y) * 0.5f;
        if (label) {
            dl->AddText(ImVec2(p.x + (hov ? 16 : 8), ty), kWidgetText, label);
            dl->AddText(ImVec2(p.x + width - vs.x - (hov ? 16 : 8), ty), kWidgetText, val);
        } else {
            dl->AddText(ImVec2(p.x + (width - vs.x) * 0.5f, ty), kWidgetText, val);
        }
        if (hov) {  // ◂ ▸
            float cy = p.y + fh * 0.5f, ah = fh * 0.17f;
            ImU32 ac = IM_COL32(0xE6, 0xE6, 0xE6, 200);
            dl->AddTriangleFilled(ImVec2(p.x + 5, cy), ImVec2(p.x + 5 + ah * 1.2f, cy - ah), ImVec2(p.x + 5 + ah * 1.2f, cy + ah), ac);
            float rx = p.x + width - 5;
            dl->AddTriangleFilled(ImVec2(rx, cy), ImVec2(rx - ah * 1.2f, cy + ah), ImVec2(rx - ah * 1.2f, cy - ah), ac);
            if (tip) ImGui::SetTooltip("%s", tip);
        }
    }
    return changed;
}
}  // namespace tl

void timelinePlaybackMenu(App& app) {
    PhysicsWorld& w = app.physics;
    ImGui::TextDisabled("Playback");
    bool past = w.state() == SimState::Paused && w.cursor() >= 0;
    if (ImGui::MenuItem("Simulate from this frame", nullptr, false, past)) physapp::simulateFromHere(app);
    if (ImGui::IsItemHovered())
        ImGui::SetTooltip("Paused on an earlier frame: simulate again from it (change a setting first to compare). What was "
                          "recorded after this frame is replaced. Play only replays the recording.");
    ImGui::MenuItem("Stop at End frame", nullptr, &app.stopAtEnd);
    ImGui::MenuItem("Follow current frame", nullptr, &tl::g.follow);
    ImGui::SetNextItemWidth(ImGui::GetFontSize() * 9);
    ui::SliderFloat("Speed", &w.settings.timeScale, 0.05f, 4.0f, "%.2fx", ImGuiSliderFlags_Logarithmic);
}
void timelineRecordingMenu(App& app) {
    PhysicsWorld& w = app.physics;
    ImGui::TextDisabled("Recording");
    ImGui::MenuItem("Record the simulation", nullptr, &w.settings.record);
    ImGui::SetNextItemWidth(ImGui::GetFontSize() * 9);
    ui::SliderFloat("Keep last", &w.settings.recordSeconds, 10.0f, 600.0f, "%.0f s", ImGuiSliderFlags_Logarithmic);
    ImGui::TextDisabled("%zu frames, %.1f MB", w.recordedFrames(), w.recordingBytes() / 1e6);
}
void timelineViewMenu(App& app) {
    (void)app;
    if (ImGui::MenuItem("Frame All", "Home")) tl::frameAll();
    if (ImGui::MenuItem("Go to Current Frame", "Numpad .")) {
        double f = tl::currentFrame(app), half = (tl::g.v1 - tl::g.v0) * 0.5;
        tl::g.v0 = f - half, tl::g.v1 = f + half, tl::g.autoFit = false;
    }
    ImGui::Separator();
    ImGui::MenuItem("Show Seconds", "Ctrl+T", &tl::g.seconds);
    ImGui::MenuItem("Show Markers", nullptr, &tl::g.markers);
    ImGui::MenuItem("Show Cache", nullptr, &tl::g.cache);
    ImGui::Separator();
    ImGui::MenuItem("Timeline", nullptr, &g_showTimeline);
}
void timelineMarkerMenu(App& app) {
    if (ImGui::MenuItem("Jump to Next Marker", "Up")) tl::jumpMarker(app, 1);
    if (ImGui::MenuItem("Jump to Previous Marker", "Down")) tl::jumpMarker(app, -1);
    ImGui::Separator();
    if (ImGui::MenuItem("Clear Markers", nullptr, false, !g_healthMarks.empty())) g_healthMarks.clear();
    ImGui::TextDisabled("Markers are the physics warnings of this run.");
}

void timelineArea(App& app) {
    tl::g.hovered = false;
    if (!g_showTimeline) return;
    PhysicsWorld& w = app.physics;
    using namespace tl;
    ImGuiWindowClass wc;
    wc.DockNodeFlagsOverrideSet = ImGuiDockNodeFlags_NoTabBar;
    ImGui::SetNextWindowClass(&wc);
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(0, 0));
    ImGui::PushStyleColor(ImGuiCol_WindowBg, kHeaderBg);
    bool open = ImGui::Begin("Timeline", &g_showTimeline,
                             ImGuiWindowFlags_NoScrollbar | ImGuiWindowFlags_NoScrollWithMouse | ImGuiWindowFlags_NoCollapse);
    ImGui::PopStyleColor();
    ImGui::PopStyleVar();
    if (!open) {
        ImGui::End();
        return;
    }
    ImGuiIO& io = ImGui::GetIO();
    ImDrawList* dl = ImGui::GetWindowDrawList();
    float fh = ImGui::GetFrameHeight();
    ImVec2 wp = ImGui::GetWindowPos(), ws = ImGui::GetWindowSize();
    float hh = fh + 8;  // header height (as the viewport's)
    size_t n = w.recordedFrames();
    bool sim = w.simulating();
    double cur = currentFrame(app);

    // ================= header
    ImGui::SetCursorPos(ImVec2(6, 4));
    {  // editor type (Blender's dropdown: here only the Timeline)
        ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0, 0, 0, 0));
        ImGui::PushStyleColor(ImGuiCol_ButtonHovered, ImVec4(1, 1, 1, 0.08f));
        if (ImGui::Button((icon(0xe19a) + " " + icon(0xe136)).c_str())) ImGui::OpenPopup("##tltype");
        ImGui::PopStyleColor(2);
        if (ImGui::IsItemHovered()) ImGui::SetTooltip("Timeline");
        if (ImGui::BeginPopup("##tltype")) {
            ImGui::TextDisabled("Editor type");
            ImGui::MenuItem("Timeline", nullptr, true);
            if (ImGui::MenuItem("Hide the Timeline")) g_showTimeline = false;
            ImGui::EndPopup();
        }
    }
    ImGui::SameLine(0, 4);
    headerMenu((std::string("Playback ") + icon(0xe136)).c_str(), app, timelinePlaybackMenu);
    ImGui::SameLine(0, 2);
    headerMenu((std::string("Recording ") + icon(0xe136)).c_str(), app, timelineRecordingMenu);
    ImGui::SameLine(0, 2);
    headerMenu("View", app, timelineViewMenu);
    ImGui::SameLine(0, 2);
    headerMenu("Marker", app, timelineMarkerMenu);
    float menusEnd = ImGui::GetCursorPosX() + ImGui::GetItemRectSize().x;
    menusEnd = ImGui::GetItemRectMax().x - wp.x;

    // ---- centre: record toggle, then the transport (joined)
    float bw = fh * 1.2f, recW = fh * 1.2f;
    float groupW = recW + 12 + bw * 6;
    float gx = std::max(menusEnd + 16, ws.x * 0.5f - groupW * 0.5f);
    ImGui::SetCursorPos(ImVec2(gx, 4));
    {
        ImVec2 p = ImGui::GetCursorScreenPos();
        bool rec = w.settings.record;
        if (ImGui::InvisibleButton("##tlrec", ImVec2(recW, fh))) w.settings.record = !rec;
        bool hov = ImGui::IsItemHovered();
        widgetBg(dl, p, ImVec2(p.x + recW, p.y + fh), hov, rec, ImDrawFlags_RoundCornersAll);
        dl->AddCircleFilled(ImVec2(p.x + recW * 0.5f, p.y + fh * 0.5f), fh * 0.22f, rec ? IM_COL32(232, 77, 77, 255) : kWidgetText);
        if (hov)
            ImGui::SetTooltip(rec ? "Recording the simulation (the timeline can replay any moment). Click: stop recording"
                                  : "Not recording. Click: record the simulation for the timeline");
    }
    ImGui::SameLine(0, 12);
    {
        bool playing = physapp::isPlaying(app);
        bool rev = app.replayDir < 0, fwd = playing && !rev;
        ImGui::PushStyleVar(ImGuiStyleVar_ItemSpacing, ImVec2(0, 0));
        if (joinedButton("##tl0", ImVec2(bw, fh), ImDrawFlags_RoundCornersLeft, 0, "Jump to Endpoint: the start of the frame range (Shift+Left)"))
            jumpStart(app);
        ImGui::SameLine();
        if (joinedButton("##tl1", ImVec2(bw, fh), ImDrawFlags_RoundCornersNone, 1, "Jump to the previous marker: physics warning (Down)"))
            jumpMarker(app, -1);
        ImGui::SameLine();
        if (joinedButton("##tl2", ImVec2(bw, fh), ImDrawFlags_RoundCornersNone, rev ? 6 : 2,
                         rev ? "Pause" : "Play Animation in reverse: replays the recording backwards (Shift+Ctrl+Space)")) {
            if (rev) physapp::pause(app);
            else physapp::playReverse(app);
        }
        ImGui::SameLine();
        if (joinedButton("##tl3", ImVec2(bw, fh), ImDrawFlags_RoundCornersNone, fwd ? 6 : 3,
                         fwd ? "Pause (Space)"
                             : w.cursor() >= 0 ? "Play: replays the recording from here, then simulates on from its newest frame (Space)"
                                               : "Play the simulation (Space)")) {
            if (fwd) physapp::pause(app);
            else physapp::play(app);
        }
        ImGui::SameLine();
        if (joinedButton("##tl4", ImVec2(bw, fh), ImDrawFlags_RoundCornersNone, 4, "Jump to the next marker: physics warning (Up)"))
            jumpMarker(app, 1);
        ImGui::SameLine();
        if (joinedButton("##tl5", ImVec2(bw, fh), ImDrawFlags_RoundCornersRight, 5,
                         "Jump to Endpoint: the End frame, or the newest recorded frame (Shift+Right)"))
            jumpEnd(app);
        ImGui::PopStyleVar();
    }

    // ---- right: current frame, Start / End
    {
        float fw = fh * 2.9f, sw = fh * 4.6f;
        float rx = ws.x - 8 - sw * 2 - 10 - fw;
        ImGui::SetCursorPos(ImVec2(std::max(rx, gx + groupW + 16), 4));
        int cf = (int)std::lround(cur);
        int lo = n ? frameOfTime(w.recordedTime(0)) : 0, hi = n ? frameOfTime(w.recordedTime(n - 1)) : 0;
        if (numberField("##tlcur", nullptr, &cf, std::min(lo, cf), std::max(hi, cf), fw, ImDrawFlags_RoundCornersAll,
                        "Current frame (1/60 s of simulation). Drag or type to go to a recorded frame"))
            seekFrame(app, cf);
        ImGui::SameLine(0, 10);
        ImGui::PushStyleVar(ImGuiStyleVar_ItemSpacing, ImVec2(0, 0));
        numberField("##tlstart", "Start", &app.frameStart, 0, std::max(app.frameEnd - 1, 0), sw, ImDrawFlags_RoundCornersLeft,
                    "First frame of the range: replaying backwards stops here");
        ImGui::SameLine();
        numberField("##tlend", "End", &app.frameEnd, app.frameStart + 1, 1000000, sw, ImDrawFlags_RoundCornersRight,
                     "Last frame of the range: playing stops here (Timeline > Playback > Stop at End frame)");
        ImGui::PopStyleVar();
    }

    // ================= region
    float x0 = wp.x, x1 = wp.x + ws.x, y0 = wp.y + hh, y1 = wp.y + ws.y;
    if (y1 - y0 < 8.0f) {
        ImGui::End();
        return;
    }
    float scrubH = fh + 2;
    float ys = y0 + scrubH;  // main area starts under the scrubbing strip
    // view: everything recorded (or 10 s), until zoomed / panned
    double newest = n ? w.recordedTime(n - 1) * kFps : 0.0, first = n ? w.recordedTime(0) * kFps : 0.0;
    if (g.autoFit) {
        // The fitted view grows in jumps (25 % of headroom when the recording passes its end), not every frame: a
        // view that stretched a little each frame moved every frame number by a fraction of a pixel, and the labels
        // flickered as they rounded to different pixels.
        double lo = std::min((double)app.frameStart, first), hi = std::max({newest, cur, 600.0});
        if (hi > g.fitHi || hi < g.fitHi * 0.4 || lo != g.fitLo) g.fitHi = std::max(600.0, lo + (hi - lo) * 1.25), g.fitLo = lo;
        double pad = (g.fitHi - lo) * 0.04 + 5.0;
        g.v0 = lo - pad, g.v1 = g.fitHi + pad;
    } else if (g.follow && physapp::isPlaying(app) && (cur > g.v1 || cur < g.v0)) {  // (page on: Follow current frame)
        double span = g.v1 - g.v0;
        g.v0 = app.replayDir < 0 ? cur - span * 0.9 : cur - span * 0.1;
        g.v1 = g.v0 + span;
    }
    double span = std::max(g.v1 - g.v0, 1.0);
    float W = x1 - x0;
    auto X = [&](double f) { return x0 + (float)((f - g.v0) / span) * W; };
    auto F = [&](float x) { return g.v0 + (double)(x - x0) / std::max(W, 1.0f) * span; };

    dl->PushClipRect(ImVec2(x0, y0), ImVec2(x1, y1), true);
    // frame range: outside darkened (main area only)
    if (app.frameStart > g.v0) dl->AddRectFilled(ImVec2(x0, ys), ImVec2(X(app.frameStart), y1), kOutside);
    if (app.frameEnd < g.v1) dl->AddRectFilled(ImVec2(X(app.frameEnd), ys), ImVec2(x1, y1), kOutside);
    // grid + frame numbers
    double ppf = W / span;
    char sample[32];
    snprintf(sample, sizeof(sample), g.seconds ? "88:88" : "%d", (int)std::max(std::fabs(g.v0), std::fabs(g.v1)));
    float minPx = ImGui::CalcTextSize(sample).x + 28.0f;
    static const double framesSteps[] = {1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000, 10000, 20000, 50000, 100000, 200000, 500000};
    static const double secSteps[] = {6, 15, 30, 60, 120, 300, 600, 1800, 3600, 7200, 18000, 36000, 108000, 216000};
    double step = 0.0;
    for (double s : g.seconds ? std::vector<double>(std::begin(secSteps), std::end(secSteps))
                              : std::vector<double>(std::begin(framesSteps), std::end(framesSteps)))
        if (s * ppf >= minPx) {
            step = s;
            break;
        }
    if (step == 0.0) step = 1e6;
    // keep the last spacing while it still fits (no flip-flopping between two spacings at the boundary)
    if (g.lastStep > 0.0 && g.lastStep != step && g.lastStep * ppf >= minPx * 0.9 && g.lastStep * ppf <= minPx * 2.8) step = g.lastStep;
    g.lastStep = step;
    dl->AddRectFilled(ImVec2(x0, y0), ImVec2(x1, ys), kScrub);
    if (step * 0.5 * ppf >= 16.0 && step >= 2.0)
        for (double f = std::floor(g.v0 / (step * 0.5)) * step * 0.5; f <= g.v1; f += step * 0.5)
            dl->AddLine(ImVec2(X(f), ys), ImVec2(X(f), y1), kGridMinor);
    for (double f = std::floor(g.v0 / step) * step; f <= g.v1; f += step) {
        float x = std::floor(X(f)) + 0.5f;
        dl->AddLine(ImVec2(x, ys), ImVec2(x, y1), kGridMajor);
        char t[32];
        if (g.seconds) {
            double sec = f / kFps;
            if (std::fabs(sec) < 60.0) snprintf(t, sizeof(t), "%gs", std::round(sec * 10.0) / 10.0);
            else snprintf(t, sizeof(t), "%d:%02d", (int)(sec / 60.0), (int)std::fmod(std::fabs(sec), 60.0));
        } else snprintf(t, sizeof(t), "%d", (int)f);
        ImVec2 ts = ImGui::CalcTextSize(t);
        dl->AddText(ImVec2(std::round(x - ts.x * 0.5f), std::round(y0 + (scrubH - ts.y) * 0.5f)), kScrubText, t);
    }
    // cache strip: the recording (rigid-body cache orange), the frame range faint behind it
    float cacheH = 4.0f;
    if (g.cache) {
        dl->AddRectFilled(ImVec2(X(app.frameStart), y1 - cacheH - 2), ImVec2(X(app.frameEnd), y1 - 2), IM_COL32(255, 153, 0, 26));
        if (n) dl->AddRectFilled(ImVec2(X(first), y1 - cacheH - 2), ImVec2(std::max(X(newest), X(first) + 1), y1 - 2), IM_COL32(255, 153, 0, 150));
    }
    // markers: physics warnings (Blender's marker shape at the bottom, the name beside it, a dashed line up)
    int hoverMarker = -1;
    if (g.markers) {
        float yb = y1 - cacheH - 5, lastRight = -1e9f;
        for (int k = 0; k < (int)g_healthMarks.size(); k++) {
            auto& [t, kind] = g_healthMarks[k];
            double f = t * kFps;
            if (f < g.v0 || f > g.v1) continue;
            float x = std::floor(X(f)) + 0.5f;
            bool sel = k == g.selMarker;
            for (float y = ys + 2; y < yb - 12; y += 6) dl->AddLine(ImVec2(x, y), ImVec2(x, std::min(y + 3, yb - 12)), sel ? IM_COL32(255, 255, 255, 160) : IM_COL32(255, 255, 255, 55));
            ImVec2 pts[5] = {ImVec2(x - 4.5f, yb - 11), ImVec2(x + 4.5f, yb - 11), ImVec2(x + 4.5f, yb - 4), ImVec2(x, yb), ImVec2(x - 4.5f, yb - 4)};
            dl->AddConvexPolyFilled(pts, 5, markerColor(kind));
            dl->AddPolyline(pts, 5, sel ? IM_COL32_WHITE : IM_COL32(0, 0, 0, 200), 1.0f, ImDrawFlags_Closed);
            const char* nm = markerName(kind);
            ImVec2 ts = ImGui::CalcTextSize(nm);
            bool room = x + 7 > lastRight + 6;  // (the name only where it covers no other marker)
            for (auto& [t2, k2] : g_healthMarks) {
                float x2 = X(t2 * kFps);
                if (x2 > x + 1.0f && x2 - 6.0f < x + 7 + ts.x) room = false;
            }
            if (room) {
                dl->AddText(ImVec2(x + 7, yb - 6 - ts.y), sel ? IM_COL32_WHITE : kMarkerText, nm);
                lastRight = x + 7 + ts.x;
            }
            if (std::fabs(io.MousePos.x - x) < 6 && io.MousePos.y > yb - 16 && io.MousePos.y < y1) hoverMarker = k;
        }
    }
    // playhead: line through the region, the frame number in a blue box on the scrubbing strip
    if (cur >= g.v0 - 1 && cur <= g.v1 + 1) {
        float x = std::floor(X(cur)) + 0.5f;
        dl->AddLine(ImVec2(x, ys), ImVec2(x, y1), kPlayhead, 2.0f);
        char t[32];
        if (g.seconds) snprintf(t, sizeof(t), "%.2fs", cur / kFps);
        else snprintf(t, sizeof(t), "%d", (int)std::lround(cur));
        ImVec2 ts = ImGui::CalcTextSize(t);
        float bwid = std::max(ts.x + 12.0f, scrubH * 1.2f);
        dl->AddRectFilled(ImVec2(x - bwid * 0.5f, y0 + 2), ImVec2(x + bwid * 0.5f, ys - 2), kPlayhead, 4.0f);
        dl->AddText(ImVec2(std::round(x - ts.x * 0.5f), std::round(y0 + (scrubH - ts.y) * 0.5f)), IM_COL32_WHITE, t);
    }
    dl->PopClipRect();

    // ================= input
    ImGui::SetCursorScreenPos(ImVec2(x0, y0));
    ImGui::InvisibleButton("##tlregion", ImVec2(W, y1 - y0),
                           ImGuiButtonFlags_MouseButtonLeft | ImGuiButtonFlags_MouseButtonMiddle | ImGuiButtonFlags_MouseButtonRight);
    bool regionHov = ImGui::IsItemHovered();
    if (ImGui::IsItemActivated() && ImGui::IsMouseClicked(ImGuiMouseButton_Left)) {
        g.scrubbing = true;
        g.wasPlaying = physapp::isPlaying(app);
        g.selMarker = hoverMarker;
        if (hoverMarker >= 0) seekFrame(app, g_healthMarks[hoverMarker].first * kFps);
    }
    if (g.scrubbing && ImGui::IsMouseDown(ImGuiMouseButton_Left) && hoverMarker < 0) {
        double f = F(io.MousePos.x);
        if (n) f = std::clamp(f, first, newest);
        if (std::fabs(f - currentFrame(app)) >= 0.5 || w.cursor() < 0 || app.replayDir) seekFrame(app, f);
    }
    if (g.scrubbing && !ImGui::IsMouseDown(ImGuiMouseButton_Left)) {
        g.scrubbing = false;
        if (g.wasPlaying) physapp::play(app);  // (Blender: playing carries on from the frame let go on)
    }
    if (ImGui::IsItemActive() && ImGui::IsMouseDragging(ImGuiMouseButton_Middle, 0.0f) && io.MouseDelta.x != 0.0f) {
        if (io.KeyCtrl) {  // zoom around the middle
            double c = (g.v0 + g.v1) * 0.5, s = span * std::exp(-io.MouseDelta.x * 0.01);
            g.v0 = c - s * 0.5, g.v1 = c + s * 0.5;
        } else {
            double d = io.MouseDelta.x / ppf;
            g.v0 -= d, g.v1 -= d;
        }
        g.autoFit = false;
    }
    if (ImGui::IsItemClicked(ImGuiMouseButton_Right)) ImGui::OpenPopup("##tlctx");
    if (regionHov && hoverMarker >= 0) {
        std::string text;
        for (auto& [key, e] : g_healthLog)
            if (e.issue.kind == g_healthMarks[hoverMarker].second) text = e.issue.text;
        ImGui::SetTooltip("Frame %d: %s%s%s", frameOfTime(g_healthMarks[hoverMarker].first), markerName(g_healthMarks[hoverMarker].second),
                          text.empty() ? "" : "\n", text.c_str());
    }
    g.hovered = ImGui::IsWindowHovered(ImGuiHoveredFlags_ChildWindows);
    if (g.hovered && io.MouseWheel != 0.0f) {
        if (io.KeyCtrl) {
            double d = span * 0.1 * io.MouseWheel;
            g.v0 -= d, g.v1 -= d;
        } else {
            double c = F(io.MousePos.x), s = std::pow(1.2, -io.MouseWheel);
            g.v0 = c - (c - g.v0) * s, g.v1 = c + (g.v1 - c) * s;
        }
        g.autoFit = false;
    }
    ImGui::PushStyleColor(ImGuiCol_HeaderHovered, kAccent);
    ImGui::PushStyleVar(ImGuiStyleVar_ItemSpacing, ImVec2(8, 7));
    if (ImGui::BeginPopup("##tlctx")) {
        bool past = w.state() == SimState::Paused && w.cursor() >= 0;
        if (ImGui::MenuItem("Simulate from this frame", nullptr, false, past)) physapp::simulateFromHere(app);
        ImGui::Separator();
        if (ImGui::MenuItem("Jump to Start", "Shift+Left", false, sim)) jumpStart(app);
        if (ImGui::MenuItem("Jump to End", "Shift+Right", false, sim)) jumpEnd(app);
        if (ImGui::MenuItem("Frame All", "Home")) frameAll();
        ImGui::EndPopup();
    }
    ImGui::PopStyleVar();
    ImGui::PopStyleColor();
    // keys over the timeline (Blender's frame keys)
    if (g.hovered && !io.WantTextInput) {
        bool shift = io.KeyShift, ctrl = io.KeyCtrl;
        if (ImGui::IsKeyPressed(ImGuiKey_LeftArrow, true)) shift ? jumpStart(app) : stepFrames(app, -1);
        if (ImGui::IsKeyPressed(ImGuiKey_RightArrow, true)) shift ? jumpEnd(app) : stepFrames(app, 1);
        if (ImGui::IsKeyPressed(ImGuiKey_UpArrow, false)) jumpMarker(app, 1);
        if (ImGui::IsKeyPressed(ImGuiKey_DownArrow, false)) jumpMarker(app, -1);
        if (ImGui::IsKeyPressed(ImGuiKey_Home, false)) frameAll();
        if (ctrl && ImGui::IsKeyPressed(ImGuiKey_T, false)) g.seconds = !g.seconds;
        if (ImGui::IsKeyPressed(ImGuiKey_Space, false) && !(ctrl && !shift)) {
            if (ctrl && shift) {
                if (app.replayDir < 0) physapp::pause(app);
                else physapp::playReverse(app);
            } else togglePlay(app);
        }
    }
    ImGui::End();
}

void aboutWindow() {
    if (!g_showAbout) return;
    ImGui::SetNextWindowPos(ImGui::GetMainViewport()->GetCenter(), ImGuiCond_Appearing, ImVec2(0.5f, 0.5f));
    if (ImGui::Begin("About Electro", &g_showAbout, ImGuiWindowFlags_AlwaysAutoResize | ImGuiWindowFlags_NoDocking | ImGuiWindowFlags_NoCollapse)) {
        ImGui::PushFont(g_headingFont, ImGui::GetStyle().FontSizeBase * 1.6f);
        ImGui::TextColored(ImVec4(0.95f, 0.62f, 0.22f, 1.0f), "Electro");
        ImGui::PopFont();
        ImGui::TextUnformatted("Version 1.0");
        ImGui::TextDisabled("Real-time renderer, robot simulation and training");
        ImGui::Separator();
        ImGui::TextDisabled("Vulkan renderer · MuJoCo 4.0.1 physics · Dear ImGui " IMGUI_VERSION);
        ImGui::TextDisabled("Icons: Phosphor (MIT)");
    }
    ImGui::End();
}

void statusBar(App& app) {
    ImGuiViewport* vp = ImGui::GetMainViewport();
    ImGui::SetNextWindowPos(ImVec2(vp->WorkPos.x, vp->WorkPos.y + vp->WorkSize.y - ImGui::GetFrameHeight()));
    ImGui::SetNextWindowSize(ImVec2(vp->WorkSize.x, ImGui::GetFrameHeight()));
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(10, 3));
    ImGui::PushStyleVar(ImGuiStyleVar_WindowRounding, 0.0f);
    ImGui::PushStyleVar(ImGuiStyleVar_WindowBorderSize, 0.0f);
    ImGui::PushStyleColor(ImGuiCol_WindowBg, kHeaderBg);
    ImGui::Begin("##statusbar", nullptr,
                 ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoSavedSettings | ImGuiWindowFlags_NoDocking |
                     ImGuiWindowFlags_NoFocusOnAppearing | ImGuiWindowFlags_NoNav | ImGuiWindowFlags_NoMove);
    ImGui::PopStyleColor();
    if (app.physics.walkerActive())
        ImGui::TextColored(ImVec4(0.4f, 0.9f, 0.55f, 1), "PLAY   Arrows/WASD walk · Shift run · Space jump · RMB look · LMB grab (wheel push/pull) · P pause · Esc stop");
    else if (app.physics.simulating())
        ImGui::TextColored(ImVec4(0.4f, 0.9f, 0.55f, 1), "PLAY   LMB grab and throw objects (wheel push/pull) · MMB orbit · P pause · Esc stop");
    else if (app.camera.walking())
        ImGui::TextColored(kAccent, "WALK   WASD move · Q/E down/up · Shift fast · Wheel speed · LMB/Enter confirm · RMB/Esc cancel");
    else
        ImGui::TextDisabled("LMB select / move (Shift add)   ·   MMB orbit   ·   Shift+MMB pan   ·   Wheel zoom   ·   Ctrl+Z undo   ·   Ctrl+S save   ·   F frame   ·   P play");
    // right: scene counts
    char counts[96];
    snprintf(counts, sizeof(counts), "Objects %zu  |  Robots %zu  |  Selected %d", app.physics.objects().size(), nRobotsShown(app),
             editor::selectionCount(app));
    float tw = ImGui::CalcTextSize(counts).x;
    ImGui::SameLine(std::max(ImGui::GetCursorPosX() + 20, ImGui::GetWindowWidth() - tw - 14));
    ImGui::TextDisabled("%s", counts);
    ImGui::End();
    ImGui::PopStyleVar(3);
}
}  // namespace

namespace gui {
bool saveSceneFile(App& app, const std::string& path) { return saveSceneTo(app, path); }
bool openSceneFile(App& app, const std::string& path) {
    ::openSceneFile(app, path);
    return app.scenePath == path;
}
bool multiEdit(App& app, const PhysicsObject& was, const PhysicsObject& now) { return propagateEdits(app, was, now); }
bool timelineHovered() { return tl::g.hovered; }
std::string pickFolder(App& app, const std::string& title) { return folderDialog(app.window, title); }

void init(App& app) {
    IMGUI_CHECKVERSION();
    ImGui::CreateContext();
    ImGuiIO& io = ImGui::GetIO();
    io.ConfigFlags |= ImGuiConfigFlags_DockingEnable;
    static std::string uiIni = userFile("ui.ini");  // (window layout; automated captures keep none)
    io.IniFilename = app.opt.capture.empty() ? uiIni.c_str() : nullptr;
    {
        ImGuiSettingsHandler h;
        h.TypeName = "Electro";
        h.TypeHash = ImHashStr("Electro");
        h.ReadOpenFn = panelsReadOpen;
        h.ReadLineFn = panelsReadLine;
        h.WriteAllFn = panelsWriteAll;
        h.UserData = &app;
        ImGui::AddSettingsHandler(&h);
    }

    float xs = 1.0f, ys = 1.0f;
    glfwGetWindowContentScale(app.window, &xs, &ys);
    float scale = std::max(1.0f, xs);
    auto addIcons = [&]() {  // Phosphor Fill icons (project assets), merged into the previous font
        static const ImWchar range[] = {0xE000, 0xEFFF, 0};
        ImFontConfig iconCfg;
        iconCfg.MergeMode = true;
        iconCfg.GlyphOffset = ImVec2(0, 1.8f);  // (icons next to text: their middle on the text's middle)
        iconCfg.GlyphRanges = range;
        std::string fontFiles[] = {paths::appRoot() + "/assets/fonts/phosphor/Phosphor-Fill.ttf", "assets/fonts/phosphor/Phosphor-Fill.ttf"};
        for (const std::string& f : fontFiles)
            if (std::filesystem::exists(f) && io.Fonts->AddFontFromFileTTF(f.c_str(), kFontPx * 1.08f, &iconCfg)) break;
    };
    // Inter (assets/fonts/inter, OFL), Blender's interface font, at Blender's size; Segoe UI if it is missing.
    auto fontFile = [](const char* name) {
        for (std::string f : {paths::appRoot() + "/assets/fonts/inter/" + name, std::string("assets/fonts/inter/") + name})
            if (std::filesystem::exists(f)) return f;
        return std::string();
    };
    ImFontConfig textCfg;
    textCfg.OversampleH = 3, textCfg.OversampleV = 2;  // (small text: smoother glyph edges)
    static const ImWchar noPrivateUse[] = {0xE000, 0xF8FF, 0};  // (Inter has symbols there: the icons must win)
    textCfg.GlyphExcludeRanges = noPrivateUse;
    ImFont* font = nullptr;
    std::string regular = fontFile("Inter-Regular.ttf"), semibold = fontFile("Inter-SemiBold.ttf");
    if (!regular.empty()) font = io.Fonts->AddFontFromFileTTF(regular.c_str(), kFontPx, &textCfg);
    const char* textFonts[] = {"C:/Windows/Fonts/SegUIVar.ttf", "C:/Windows/Fonts/segoeui.ttf"};
    for (const char* f : textFonts)
        if (!font && (font = io.Fonts->AddFontFromFileTTF(f, kFontPx))) break;
    if (!font) font = io.Fonts->AddFontDefault();
    addIcons();
    g_headingFont = !semibold.empty() ? io.Fonts->AddFontFromFileTTF(semibold.c_str(), kFontPx, &textCfg)
                                      : io.Fonts->AddFontFromFileTTF("C:/Windows/Fonts/seguisb.ttf", kFontPx);
    if (g_headingFont) addIcons();
    else g_headingFont = font;
    ImGuiStyle& style = ImGui::GetStyle();
    style.FontSizeBase = kFontPx;
    style.FontScaleDpi = scale;
    g_dpiScale = scale;
    applyTheme(scale);
    if (app.opt.capture.empty()) loadPrefs(app);  // (automated runs: the defaults)
    if (const char* pg = getenv("BLENDER_RT_PAGE")) g_category = std::clamp(atoi(pg), 0, (int)CAT_COUNT - 1);  // for UI captures
    if (getenv("BRT_SERVOLIB")) g_showServoLib = true;  // (UI captures)
    servolib::setReadOnly(!app.opt.capture.empty());  // (tests never write the user's library)

    ImGui_ImplGlfw_InitForVulkan(app.window, true);
    g_swapFormat = app.ctx.swapFormat;
    ImGui_ImplVulkan_InitInfo ii{};
    ii.ApiVersion = VK_API_VERSION_1_3;
    ii.Instance = app.ctx.instance;
    ii.PhysicalDevice = app.ctx.gpu;
    ii.Device = app.ctx.device;
    ii.QueueFamily = app.ctx.queueFamily;
    ii.Queue = app.ctx.queue;
    ii.DescriptorPoolSize = 64;
    ii.MinImageCount = 2;
    ii.ImageCount = (uint32_t)app.ctx.swapImages.size();
    ii.UseDynamicRendering = true;
    ii.PipelineInfoMain.MSAASamples = VK_SAMPLE_COUNT_1_BIT;
    ii.PipelineInfoMain.PipelineRenderingCreateInfo = {VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO};
    ii.PipelineInfoMain.PipelineRenderingCreateInfo.colorAttachmentCount = 1;
    ii.PipelineInfoMain.PipelineRenderingCreateInfo.pColorAttachmentFormats = &g_swapFormat;
    ImGui_ImplVulkan_Init(&ii);
}

void shutdown() {
    ImGui_ImplVulkan_Shutdown();
    ImGui_ImplGlfw_Shutdown();
    ImGui::DestroyContext();
}

std::function<void()> g_testInput;
void setTestInput(std::function<void()> fn) { g_testInput = std::move(fn); }
bool outlinerSpot(int what, uint32_t id, float& x, float& y) {
    auto it = g_spots.find(((uint64_t)what << 32) | id);
    if (it == g_spots.end()) return false;
    x = it->second.x, y = it->second.y;
    return true;
}

void newFrame() {
    ImGui_ImplVulkan_NewFrame();
    ImGui_ImplGlfw_NewFrame();
    if (g_testInput) g_testInput();
    ImGui::NewFrame();
}

void build(App& app) {
    if (!g_recentLoaded) loadRecent(app);
    if (ImGui::IsKeyChordPressed(ImGuiMod_Ctrl | ImGuiKey_Comma)) g_showPrefs = !g_showPrefs;
    if (ImGui::GetFrameCount() == 3) {  // (UI captures: BRT_PREFS=<section> opens Preferences, BRT_THEME=<n> a theme)
        if (const char* ps = std::getenv("BRT_PREFS")) g_showPrefs = true, g_prefsSection = std::clamp(atoi(ps), 0, 5);
        if (const char* th = std::getenv("BRT_THEME")) g_theme = std::clamp(atoi(th), 0, kThemeCount - 1), applyInterface();
    }
    if (const char* pg = std::getenv("BRT_PAGE"); pg && ImGui::GetFrameCount() < 5)  // (UI captures: open a Properties page)
        g_category = std::clamp(atoi(pg), 0, (int)CAT_COUNT - 1);
    {  // (the physics world resolves preset names: give it the library whenever it changes)
        static size_t sig = 0;
        size_t h = servolib::all().size();
        for (const ServoPreset& p : servolib::all())
            h = h * 31 + std::hash<std::string>()(p.name) + (size_t)(p.torque * 1000) + (size_t)(p.speed * 1000) +
                (size_t)(p.deadband * 1e5) + (size_t)(p.backlash * 1e5) + (size_t)(p.delay * 1e5);
        if (h != sig) {
            sig = h;
            app.physics.setServoPresets(servolib::all());
        }
    }
    fileRequests(app);
    updateTitle(app);
    if (app.showUi) {
        topBar(app);
        dockHost(app);
        statusBar(app);
        physicsOverlay(app);
        if (app.showOutliner) outlinerWindow(app);
        if (app.showProperties) propertiesPanel(app);
        pageWindows(app);
        if (g_showCurves) curvesWindow(app);
        viewportHeader(app);
        viewportToolbar(app);
        timelineArea(app);
        healthPanel(app);
        servoLibraryWindow(app);
        if (app.showHelp) helpWindow(app);
        aboutWindow();
        preferencesWindow(app);
        toasts(app);
        loadingCard(app);
        if (app.showStats) statsOverlay(app, ImVec2(g_viewMin.x + g_toolbarW + 14, g_viewMin.y + g_vpHeaderH + 8));
        if (app.showGizmo) {  // (top right of the free viewport area, under its header)
            float radius = 46.0f * ImGui::GetStyle().FontScaleDpi;
            drawGizmo(app, ImVec2(g_viewMax.x - radius - 22, g_viewMin.y + g_vpHeaderH + radius + 16), radius);
        }
    }
    // ---- the viewport's right-click menu
    if (app.contextMenu) {
        ImGui::OpenPopup("##vpctx");
        app.contextMenu = false;
    }
    ImGui::PushStyleColor(ImGuiCol_HeaderHovered, kAccent);
    ImGui::PushStyleVar(ImGuiStyleVar_ItemSpacing, ImVec2(8, 7));
    if (ImGui::BeginPopup("##vpctx")) {
        bool any = editor::selectionCount(app) > 0;
        bool clip = !app.editor.clipObjects.empty() || !app.editor.clipRobots.empty();
        if (any) ImGui::TextDisabled("%d selected", editor::selectionCount(app));
        if (ImGui::BeginMenu("Add")) {
            glm::vec3 keep = app.cursor3d;
            app.cursor3d = app.contextPoint;  // (added where the menu was opened)
            addMenuItems(app);
            app.cursor3d = keep;
            ImGui::EndMenu();
        }
        if (ImGui::MenuItem("Paste", "Ctrl+V", false, clip)) editor::paste(app);
        ImGui::Separator();
        if (ImGui::MenuItem("Duplicate", "Ctrl+D", false, any)) editor::duplicateSelection(app);
        if (ImGui::MenuItem("Copy", "Ctrl+C", false, any)) editor::copySelection(app);
        if (ImGui::MenuItem("Group", "Ctrl+G", false, any)) editor::groupSelection(app);
        if (ImGui::MenuItem("Hide", "H", false, any)) {
            editor::setHidden(app, true);
            editor::clearSelection(app);
        }
        if (ImGui::MenuItem("Frame selected", "F", false, any)) editor::focusSelection(app);
        if (ImGui::MenuItem("Delete", "Del", false, any)) editor::deleteSelection(app);
        ImGui::Separator();
        if (ImGui::MenuItem("Place 3D cursor here", "Shift+RMB")) app.cursor3d = app.contextPoint;
        if (ImGui::MenuItem("Cursor to selected", nullptr, false, any)) {
            glm::vec3 c(0.0f);
            int n = 0;
            for (uint32_t id : app.editor.bodies)
                if (const PhysicsObject* o = app.physics.find(id)) c += o->position, n++;
            for (uint32_t id : app.editor.robots)
                if (const RobotDesc* r = app.physics.findRobot(id)) c += r->position, n++;
            if (n) app.cursor3d = c / (float)n;
        }
        if (ImGui::MenuItem("Selection to cursor", nullptr, false, any)) {
            editor::beginGroup(app);
            glm::vec3 from = app.physics.find(app.selectedBody) ? app.physics.find(app.selectedBody)->position
                             : app.physics.findRobot(app.selectedRobot) ? app.physics.findRobot(app.selectedRobot)->position : app.cursor3d;
            if (PhysicsObject* o = app.physics.find(app.selectedBody)) o->position = app.cursor3d;
            else if (RobotDesc* r = app.physics.findRobot(app.selectedRobot)) r->position = app.cursor3d;
            editor::moveGroup(app, from, app.cursor3d - from, glm::quat(1, 0, 0, 0));
            app.physics.changed();
        }
        if (ImGui::MenuItem("Cursor to world origin")) app.cursor3d = glm::vec3(0.0f);
        ImGui::Separator();
        if (ImGui::MenuItem("Select all", "Ctrl+A")) editor::selectAll(app);
        if (ImGui::MenuItem("Select none", "Esc", false, any)) editor::clearSelection(app);
        ImGui::EndPopup();
    }
    ImGui::PopStyleVar();
    ImGui::PopStyleColor();
    unsavedModal(app);
    ImGui::Render();
}

void render(VkCommandBuffer cmd) { ImGui_ImplVulkan_RenderDrawData(ImGui::GetDrawData(), cmd); }
bool wantMouse() { return ImGui::GetIO().WantCaptureMouse; }
bool wantKeyboard() { return ImGui::GetIO().WantCaptureKeyboard; }
bool wantTextInput() { return ImGui::GetIO().WantTextInput || ImGui::GetIO().WantCaptureKeyboard && ImGui::GetCurrentContext()->ActiveIdUsingAllKeyboardKeys; }

}  // namespace gui
