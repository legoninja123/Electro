#include "gui.h"

#include "app.h"
#include "physics_app.h"
#include "settings.h"

#define GLFW_INCLUDE_NONE
#include <GLFW/glfw3.h>
#include <imgui.h>
#include <imgui_internal.h>
#include <imgui_impl_glfw.h>
#include <imgui_impl_vulkan.h>
#include <glm/gtc/quaternion.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>

namespace {

VkFormat g_swapFormat = VK_FORMAT_UNDEFINED;
const ImVec4 kAccent(0.29f, 0.56f, 1.00f, 1.00f);

void applyTheme(float scale) {
    ImGuiStyle& s = ImGui::GetStyle();
    s.WindowRounding = 10.0f;
    s.ChildRounding = 8.0f;
    s.FrameRounding = 6.0f;
    s.PopupRounding = 8.0f;
    s.GrabRounding = 6.0f;
    s.TabRounding = 6.0f;
    s.ScrollbarRounding = 8.0f;
    s.WindowBorderSize = 1.0f;
    s.FrameBorderSize = 0.0f;
    s.PopupBorderSize = 1.0f;
    s.WindowPadding = ImVec2(14, 12);
    s.FramePadding = ImVec2(9, 5);
    s.ItemSpacing = ImVec2(8, 7);
    s.ItemInnerSpacing = ImVec2(7, 5);
    s.IndentSpacing = 14.0f;
    s.ScrollbarSize = 11.0f;
    s.GrabMinSize = 10.0f;
    s.WindowTitleAlign = ImVec2(0.0f, 0.5f);
    s.SeparatorTextBorderSize = 1.0f;

    ImVec4* c = s.Colors;
    c[ImGuiCol_Text] = ImVec4(0.92f, 0.93f, 0.95f, 1.00f);
    c[ImGuiCol_TextDisabled] = ImVec4(0.52f, 0.55f, 0.61f, 1.00f);
    c[ImGuiCol_WindowBg] = ImVec4(0.085f, 0.09f, 0.11f, 0.94f);
    c[ImGuiCol_ChildBg] = ImVec4(0.0f, 0.0f, 0.0f, 0.0f);
    c[ImGuiCol_PopupBg] = ImVec4(0.10f, 0.11f, 0.13f, 0.98f);
    c[ImGuiCol_Border] = ImVec4(1.0f, 1.0f, 1.0f, 0.07f);
    c[ImGuiCol_FrameBg] = ImVec4(0.15f, 0.16f, 0.19f, 1.00f);
    c[ImGuiCol_FrameBgHovered] = ImVec4(0.19f, 0.21f, 0.25f, 1.00f);
    c[ImGuiCol_FrameBgActive] = ImVec4(0.23f, 0.26f, 0.31f, 1.00f);
    c[ImGuiCol_TitleBg] = ImVec4(0.07f, 0.075f, 0.09f, 1.00f);
    c[ImGuiCol_TitleBgActive] = ImVec4(0.09f, 0.10f, 0.12f, 1.00f);
    c[ImGuiCol_MenuBarBg] = ImVec4(0.07f, 0.075f, 0.09f, 0.97f);
    c[ImGuiCol_ScrollbarBg] = ImVec4(0.0f, 0.0f, 0.0f, 0.0f);
    c[ImGuiCol_ScrollbarGrab] = ImVec4(0.25f, 0.27f, 0.32f, 1.00f);
    c[ImGuiCol_CheckMark] = kAccent;
    c[ImGuiCol_SliderGrab] = kAccent;
    c[ImGuiCol_SliderGrabActive] = ImVec4(0.45f, 0.67f, 1.00f, 1.00f);
    c[ImGuiCol_Button] = ImVec4(0.18f, 0.20f, 0.24f, 1.00f);
    c[ImGuiCol_ButtonHovered] = ImVec4(0.25f, 0.28f, 0.34f, 1.00f);
    c[ImGuiCol_ButtonActive] = ImVec4(0.22f, 0.42f, 0.80f, 1.00f);
    c[ImGuiCol_Header] = ImVec4(0.15f, 0.165f, 0.20f, 1.00f);
    c[ImGuiCol_HeaderHovered] = ImVec4(0.21f, 0.23f, 0.28f, 1.00f);
    c[ImGuiCol_HeaderActive] = ImVec4(0.24f, 0.27f, 0.33f, 1.00f);
    c[ImGuiCol_Separator] = ImVec4(1.0f, 1.0f, 1.0f, 0.08f);
    c[ImGuiCol_ResizeGrip] = ImVec4(0.29f, 0.56f, 1.00f, 0.15f);
    c[ImGuiCol_ResizeGripHovered] = ImVec4(0.29f, 0.56f, 1.00f, 0.6f);
    c[ImGuiCol_Tab] = ImVec4(0.12f, 0.13f, 0.16f, 1.00f);
    c[ImGuiCol_TabHovered] = ImVec4(0.25f, 0.28f, 0.34f, 1.00f);
    c[ImGuiCol_TabSelected] = ImVec4(0.18f, 0.20f, 0.25f, 1.00f);
    c[ImGuiCol_PlotLines] = kAccent;
    c[ImGuiCol_PlotHistogram] = kAccent;
    c[ImGuiCol_DockingPreview] = ImVec4(0.29f, 0.56f, 1.00f, 0.5f);
    c[ImGuiCol_NavHighlight] = kAccent;
    s.ScaleAllSizes(scale);
}

bool sliderDeg(const char* label, float* radians, float lo, float hi) {
    float deg = *radians * 57.29578f;
    bool changed = ImGui::SliderFloat(label, &deg, lo, hi, "%.1f°");
    if (changed) *radians = deg / 57.29578f;
    return changed;
}

void helpMarker(const char* text) {
    ImGui::SameLine();
    ImGui::TextDisabled("(?)");
    if (ImGui::BeginItemTooltip()) {
        ImGui::PushTextWrapPos(ImGui::GetFontSize() * 28.0f);
        ImGui::TextUnformatted(text);
        ImGui::PopTextWrapPos();
        ImGui::EndTooltip();
    }
}

void sectionLabel(const char* text) {
    ImGui::Spacing();
    ImGui::PushStyleColor(ImGuiCol_Text, ImVec4(0.55f, 0.62f, 0.75f, 1.0f));
    ImGui::SeparatorText(text);
    ImGui::PopStyleColor();
}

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
std::string icon(uint32_t cp) {  // UTF-8 for a Segoe Fluent Icons / MDL2 code point
    char b[4] = {(char)(0xE0 | (cp >> 12)), (char)(0x80 | ((cp >> 6) & 0x3F)), (char)(0x80 | (cp & 0x3F)), 0};
    return b;
}

enum Category { CAT_RENDER, CAT_CAMERA, CAT_LIGHT, CAT_GI, CAT_SHADOWS, CAT_FOG, CAT_EFFECTS, CAT_COLOR, CAT_GEOMETRY,
                CAT_SCENE, CAT_PERF, CAT_PHYSICS, CAT_COUNT };
struct CategoryInfo {
    uint32_t icon;
    const char* name;
};
const CategoryInfo kCategories[CAT_COUNT] = {
    {0xE7F4, "Render"},  {0xE722, "Camera"},  {0xE706, "Light"},    {0xE82F, "Global Illumination"},
    {0xE708, "Shadows"}, {0xE753, "Fog"},     {0xE9E9, "Effects"},  {0xE790, "Color"},
    {0xE81E, "Geometry"}, {0xE80F, "Scene"},  {0xE9D9, "Performance"},
    {0xE7FC, "Physics"}};
int g_category = CAT_RENDER;

void segmented(const char* const* labels, int count, int* value) {
    float w = (ImGui::GetContentRegionAvail().x - ImGui::GetStyle().ItemSpacing.x * (count - 1)) / count;
    for (int i = 0; i < count; i++) {
        if (i) ImGui::SameLine();
        bool on = *value == i;
        if (on) ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.22f, 0.42f, 0.80f, 1.0f));
        if (ImGui::Button(labels[i], ImVec2(w, 0))) *value = i;
        if (on) ImGui::PopStyleColor();
    }
}

void renderPage(App& app) {
    RenderSettings& rs = app.settings;
    sectionLabel("Quality preset");
    const char* presets[] = {"Low", "Medium", "High", "Epic"};
    static int preset = PRESET_HIGH;
    int before = preset;
    segmented(presets, 4, &preset);
    if (preset != before) {
        applyQualityPreset(app, preset);
        app.toast(std::string("Quality: ") + presets[preset]);
    }
    sectionLabel("View");
    const char* modes[] = {"Lit", "Meshlets", "Normals", "Base Color", "Ambient Occlusion", "Shadows", "Lighting Only",
                           "Shadow Cascades", "LOD Levels", "Indirect Light (GI)", "GI Voxels"};
    int mode = (int)rs.debugMode;
    if (ImGui::Combo("Debug view", &mode, modes, IM_ARRAYSIZE(modes))) {
        rs.debugMode = (uint32_t)mode;
        app.renderer.resetHistory();
    }
    sectionLabel("Anti-aliasing & upscaling");
    ImGui::Checkbox("Temporal anti-aliasing", &rs.taa);
    ImGui::BeginDisabled(!rs.taa);
    const char* ups[] = {"Native (TAA)", "Quality (1.5x)", "Balanced (1.7x)", "Performance (2x)", "Ultra Performance (3x)"};
    int um = (int)rs.upscaleMode;
    if (ImGui::Combo("Upscaling", &um, ups, IM_ARRAYSIZE(ups))) rs.upscaleMode = (uint32_t)um;
    ImGui::EndDisabled();
    helpMarker("Temporal upscaling (FSR 2-style): the scene is rendered at a lower resolution and rebuilt at full "
               "resolution from the jittered samples of several frames. Big speed-up; Quality is close to native.");
    if (rs.taa && rs.upscaleMode > 0)
        ImGui::TextDisabled("Rendering at %u x %u", app.renderer.renderExtent.width, app.renderer.renderExtent.height);
    ImGui::SliderFloat("Sharpen", &rs.sharpen, 0.0f, 1.0f, "%.2f");
    sectionLabel("Settings");
    if (ImGui::Button("Save settings")) {
        saveSettings(app, "blender_rt_settings.ini");
        app.toast("Settings saved");
    }
    ImGui::SameLine();
    if (ImGui::Button("Reset to defaults")) {
        resetSettings(app);
        preset = PRESET_HIGH;
        app.toast("Settings reset");
    }
    ImGui::TextDisabled("Settings are also saved automatically on exit.");
}

void cameraPage(App& app) {
    RenderSettings& rs = app.settings;
    sectionLabel("Projection");
    bool persp = !app.camera.ortho;
    if (ImGui::RadioButton("Perspective", persp)) app.camera.ortho = false;
    ImGui::SameLine();
    if (ImGui::RadioButton("Orthographic", !persp)) app.camera.ortho = true;
    sliderDeg("Field of View", &app.camera.fovY, 10.0f, 120.0f);
    sectionLabel("Navigation");
    if (ImGui::Checkbox("Follow Blender camera", &app.followBlender)) app.renderer.resetHistory();
    helpMarker("Mirror Blender's 3D viewport (or scene camera). Navigating here turns it off; Numpad 0 turns it back on.");
    ImGui::Checkbox("Auto perspective", &app.camera.autoPerspective);
    helpMarker("Like Blender: axis views switch to orthographic, orbiting switches back.");
    ImGui::Checkbox("Emulate 3 button mouse", &app.emulate3Button);
    helpMarker("Alt + Left mouse = orbit (Shift = pan, Ctrl = zoom). For laptops/trackpads.");
    ImGui::Checkbox("Emulate numpad", &app.emulateNumpad);
    helpMarker("Top-row number keys act as the numpad (1/3/7 views, 5 ortho, 0 camera...).");
    if (ImGui::Button("Frame All")) app.frameAll();
    ImGui::SameLine();
    if (ImGui::Button("Front")) app.camera.axisView(1, false);
    ImGui::SameLine();
    if (ImGui::Button("Right")) app.camera.axisView(3, false);
    ImGui::SameLine();
    if (ImGui::Button("Top")) app.camera.axisView(7, false);

    sectionLabel("Depth of field");
    bool blenderDof = rs.dofFromBlender && app.followBlender && app.hasBlenderCamera && app.blenderHasDof;
    ImGui::Checkbox("Enabled##dof", &rs.dof);
    ImGui::Checkbox("Use Blender camera DOF", &rs.dofFromBlender);
    helpMarker("When you look through a Blender camera that has Depth of Field enabled, its focus distance, f-stop and lens are used.");
    if (blenderDof) ImGui::TextColored(kAccent, "Blender camera: f/%.1f, focus %.2f m", app.blenderDof[1], app.blenderDof[0]);
    ImGui::BeginDisabled(blenderDof);
    ImGui::Checkbox("Auto focus (screen centre)", &rs.dofAutoFocus);
    ImGui::BeginDisabled(rs.dofAutoFocus);
    ImGui::SliderFloat("Focus distance", &rs.dofFocusDistance, 0.1f, 500.0f, "%.2f m", ImGuiSliderFlags_Logarithmic);
    ImGui::EndDisabled();
    ImGui::SliderFloat("F-stop", &rs.dofFStop, 0.7f, 22.0f, "f/%.1f", ImGuiSliderFlags_Logarithmic);
    ImGui::EndDisabled();
    ImGui::SliderFloat("Max blur radius", &rs.dofMaxRadius, 4.0f, 48.0f, "%.0f px");

    sectionLabel("Motion blur");
    ImGui::Checkbox("Enabled##mb", &rs.motionBlur);
    ImGui::BeginDisabled(!rs.motionBlur);
    ImGui::SliderFloat("Shutter", &rs.motionBlurShutter, 0.05f, 1.0f, "%.2f frames");
    helpMarker("0.5 = 180 degree shutter (film look).");
    ImGui::EndDisabled();
}

void lightPage(App& app) {
    RenderSettings& rs = app.settings;
    bool blenderLit = app.bridge.connected() && app.blenderHasLighting;
    sectionLabel("Sun");
    if (blenderLit) ImGui::Checkbox("Use Blender sun, lights & world", &app.useBlenderLighting);
    bool manual = !(blenderLit && app.useBlenderLighting);
    ImGui::BeginDisabled(!manual);
    ImGui::SliderFloat("Azimuth", &app.sunAzimuth, -180.0f, 180.0f, "%.0f°");
    ImGui::SliderFloat("Elevation", &app.sunElevation, -10.0f, 90.0f, "%.1f°");
    ImGui::SliderFloat("Angle", &app.sunAngleDeg, 0.0f, 20.0f, "%.2f°");
    helpMarker("Apparent size of the sun (Blender's Sun Angle): larger = softer shadows. The real sun is 0.53°.");
    ImGui::SliderFloat("Strength", &app.sunStrength, 0.0f, 20.0f, "%.2f");
    ImGui::ColorEdit3("Color", &app.sunColor.x, ImGuiColorEditFlags_Float);
    ImGui::EndDisabled();
    if (blenderLit && app.useBlenderLighting) {
        ImGui::TextDisabled("%zu lights, %zu fog volumes from Blender", app.blenderLighting.lights.size(),
                            app.blenderLighting.fogs.size());
        ImGui::Checkbox("Emissive surfaces as lights", &rs.emitterLights);
        helpMarker("Bright, flat emissive surfaces (light panels, strips) are shaded as exact rectangle lights (LTC) "
                   "with soft shadows instead of through the GI: no noise, no leaks. Costs more with many of them.");
        if (!app.emitterLights.empty()) ImGui::TextDisabled("%zu emissive rectangles", app.emitterLights.size());
    }
    sectionLabel("Sky & world");
    if (blenderLit && app.useBlenderLighting) {
        ImGui::Checkbox("Override Blender world", &rs.overrideBlenderWorld);
        helpMarker("Use the procedural sky instead of Blender's world colour / HDRI.");
    }
    ImGui::Checkbox("Procedural sky", &rs.proceduralSky);
    helpMarker("Physically based atmosphere (Rayleigh + Mie).");
    if (rs.proceduralSky) ImGui::SliderFloat("Sky strength", &rs.skyIntensity, 0.0f, 4.0f, "%.2f");
    else if (manual) ImGui::ColorEdit3("World color", &app.worldColor.x, ImGuiColorEditFlags_Float | ImGuiColorEditFlags_HDR);
    ImGui::SliderFloat("Environment light", &rs.iblIntensity, 0.0f, 4.0f, "%.2f");
    if (app.currentLighting().hdriTexture >= 0) ImGui::TextColored(kAccent, "World: Blender HDRI");
}

void giPage(App& app) {
    RenderSettings& rs = app.settings;
    sectionLabel("Global illumination");
    ImGui::Checkbox("Bounce light (voxel GI)", &rs.gi);
    helpMarker("Light bounces between surfaces (colour bleeding) and enclosed areas get darker. No noise, no flicker.");
    ImGui::Checkbox("Scene reflections (glossy)", &rs.giSpecular);
    ImGui::Checkbox("Traced reflections", &rs.ssr);
    helpMarker("Lumen-style reflections: rays sampled from each surface's roughness (GGX), traced on screen, then in "
               "the voxel scene, then the sky; shared between pixels and accumulated over frames. Needs TAA.");
    ImGui::BeginDisabled(!rs.gi && !rs.giSpecular);
    ImGui::SliderFloat("Intensity", &rs.giIntensity, 0.0f, 4.0f, "%.2f");
    ImGui::Checkbox("Screen traces", &rs.screenGI);
    helpMarker("Lumen-style: GI rays first trace the screen (exact contact bounce and occlusion, no light through "
               "walls you can see), then continue in the voxel volume. Needs TAA.");
    ImGui::Checkbox("Multi-bounce", &rs.giMultiBounce);
    helpMarker("Bounced light lights the scene again (infinite bounces, built up over a few frames). Brighter, more natural interiors.");
    ImGui::SliderFloat("Coverage", &rs.giRange, 32.0f, 2048.0f, "%.0f m", ImGuiSliderFlags_Logarithmic);
    helpMarker("Size of the largest of the 4 nested GI volumes around the camera. The finest one is 1/8 of it "
               "(voxel = coverage / 1024): smaller coverage = finer detail near you.");
    ImGui::TextDisabled("Finest voxel: %.0f cm", rs.giRange / 8.0f / 128.0f * 100.0f);
    ImGui::EndDisabled();
    ImGui::BeginDisabled(!rs.ssr);
    ImGui::SliderFloat("Max roughness to trace", &rs.ssrMaxRoughness, 0.05f, 1.0f, "%.2f");
    helpMarker("Surfaces rougher than this use a cheaper blurred voxel reflection (Unreal Lumen default: 0.4).");
    ImGui::EndDisabled();
    sectionLabel("Ambient occlusion");
    ImGui::Checkbox("Enabled##ao", &rs.ao);
    ImGui::BeginDisabled(!rs.ao);
    ImGui::SliderFloat("Radius", &rs.aoRadius, 0.05f, 5.0f, "%.2f m", ImGuiSliderFlags_Logarithmic);
    ImGui::SliderFloat("Strength", &rs.aoStrength, 0.0f, 3.0f, "%.2f");
    ImGui::EndDisabled();
}

void shadowsPage(App& app) {
    RenderSettings& rs = app.settings;
    sectionLabel("Lights");
    ImGui::Checkbox("Point / spot / area shadows", &rs.localShadows);
    ImGui::Checkbox("Soft shadows (light size)", &rs.softShadows);
    helpMarker("Contact-hardening penumbrae sized by the light: Blender's Sun Angle and each light's Radius / Size. "
               "Sharp where objects touch, softer further away (like Unreal's shadow-map ray tracing).");
    ImGui::Checkbox("Contact shadows", &rs.contactShadows);
    helpMarker("Short screen-space rays towards each light add the fine contact detail shadow maps cannot resolve.");
    sectionLabel("Sun");
    ImGui::Checkbox("Sun shadows", &rs.shadows);
    ImGui::BeginDisabled(!rs.shadows);
    const char* res[] = {"1024", "2048", "4096"};
    int ri = rs.shadowResolution >= 4096 ? 2 : rs.shadowResolution >= 2048 ? 1 : 0;
    segmented(res, 3, &ri);
    rs.shadowResolution = 1024u << ri;
    ImGui::SliderFloat("Distance", &rs.shadowDistance, 10.0f, 1000.0f, "%.0f m", ImGuiSliderFlags_Logarithmic);
    ImGui::SliderFloat("Softness", &rs.shadowSoftness, 0.5f, 4.0f, "%.2f");
    helpMarker("Minimum blur of shadow edges (anti-aliasing). The real penumbra comes from the light size.");
    ImGui::SliderFloat("Cascade split", &rs.cascadeLambda, 0.0f, 1.0f, "%.2f");
    ImGui::EndDisabled();
    sectionLabel("Bias & optimisation");
    ImGui::SliderFloat("Normal bias", &rs.shadowBias, 0.0f, 4.0f, "%.2f");
    ImGui::SliderFloat("Slope bias", &rs.shadowSlopeBias, 0.0f, 6.0f, "%.2f");
    ImGui::Checkbox("Cull caster backfaces", &rs.shadowSingleSided);
    helpMarker("Faster. Correct for closed meshes; turn off if thin open surfaces let light through.");
    ImGui::Checkbox("Cache far cascades", &rs.shadowCache);
}

void fogPage(App& app) {
    RenderSettings& rs = app.settings;
    sectionLabel("Volumetric fog");
    ImGui::Checkbox("Enabled##fog", &rs.fog);
    helpMarker("Froxel fog lit by the sun, all lights and GI, with shadows (light beams). Uses Blender Principled Volume boxes or the manual fog.");
    ImGui::BeginDisabled(!rs.fog);
    ImGui::SliderFloat("Density scale", &rs.fogDensityScale, 0.0f, 5.0f, "%.2f");
    ImGui::SliderFloat("Distance", &rs.fogDistance, 20.0f, 2000.0f, "%.0f m", ImGuiSliderFlags_Logarithmic);
    ImGui::Checkbox("Manual fog", &rs.manualFog);
    ImGui::BeginDisabled(!rs.manualFog);
    ImGui::SliderFloat("Density", &rs.manualFogDensity, 0.0001f, 0.2f, "%.4f", ImGuiSliderFlags_Logarithmic);
    ImGui::ColorEdit3("Color##fog", &rs.manualFogColor.x, ImGuiColorEditFlags_Float);
    ImGui::EndDisabled();
    ImGui::EndDisabled();
}

void effectsPage(App& app) {
    RenderSettings& rs = app.settings;
    sectionLabel("Exposure");
    ImGui::Checkbox("Auto exposure (eye adaptation)", &rs.autoExposure);
    if (rs.autoExposure) {
        ImGui::SliderFloat("Compensation", &rs.exposureCompensation, -5.0f, 5.0f, "%+.2f EV");
        ImGui::SliderFloat("Min EV", &rs.aeMinEV, -12.0f, 0.0f, "%.1f");
        ImGui::SliderFloat("Max EV", &rs.aeMaxEV, 0.0f, 16.0f, "%.1f");
        ImGui::SliderFloat("Adapt to bright", &rs.aeSpeedUp, 0.2f, 10.0f, "%.1f");
        ImGui::SliderFloat("Adapt to dark", &rs.aeSpeedDown, 0.2f, 10.0f, "%.1f");
        ImGui::TextDisabled("Current exposure: %+.2f EV", app.renderer.currentEV);
    }
    ImGui::BeginDisabled(rs.useBlenderColor && app.blenderHasView && app.bridge.connected());
    ImGui::SliderFloat("Exposure", &rs.exposure, -10.0f, 10.0f, "%+.2f EV");
    ImGui::EndDisabled();
    sectionLabel("Bloom");
    ImGui::Checkbox("Enabled##bloom", &rs.bloom);
    ImGui::BeginDisabled(!rs.bloom);
    ImGui::SliderFloat("Intensity", &rs.bloomIntensity, 0.0f, 0.4f, "%.3f");
    ImGui::ColorEdit3("Tint", &rs.bloomTint.x, ImGuiColorEditFlags_Float | ImGuiColorEditFlags_HDR);
    ImGui::SliderFloat("Lens dirt", &rs.lensDirt, 0.0f, 4.0f, "%.2f");
    ImGui::EndDisabled();
    sectionLabel("Lens");
    ImGui::SliderFloat("Vignette", &rs.vignette, 0.0f, 1.0f, "%.2f");
    ImGui::SliderFloat("Chromatic aberration", &rs.chromaticAberration, 0.0f, 2.0f, "%.2f");
    ImGui::SliderFloat("Film grain", &rs.filmGrain, 0.0f, 1.0f, "%.2f");
    helpMarker("Animated grain is intentional noise; leave at 0 for a perfectly stable image.");
}

void colorPage(App& app) {
    RenderSettings& rs = app.settings;
    bool blender = app.blenderHasView && app.bridge.connected();
    sectionLabel("Color management");
    if (blender) ImGui::Checkbox("Use Blender color management", &rs.useBlenderColor);
    ImGui::BeginDisabled(blender && rs.useBlenderColor);
    const char* vts[] = {"AgX", "Filmic", "Standard", "Khronos PBR Neutral"};
    int vt = (int)rs.viewTransform;
    if (ImGui::Combo("View transform", &vt, vts, 4)) rs.viewTransform = (uint32_t)vt;
    const char* looks[] = {"None", "Punchy", "Golden", "Greyscale", "Very High Contrast", "High Contrast",
                           "Medium High Contrast", "Medium Low Contrast", "Low Contrast", "Very Low Contrast"};
    int lk = (int)rs.look;
    ImGui::BeginDisabled(rs.viewTransform != 0);
    if (ImGui::Combo("Look", &lk, looks, IM_ARRAYSIZE(looks))) rs.look = (uint32_t)lk;
    ImGui::EndDisabled();
    ImGui::EndDisabled();
    sectionLabel("White balance");
    ImGui::SliderFloat("Temperature", &rs.temperature, -100.0f, 100.0f, "%.0f");
    ImGui::SliderFloat("Tint", &rs.tint, -100.0f, 100.0f, "%.0f");
    sectionLabel("Grading");
    ImGui::SliderFloat("Contrast", &rs.contrast, 0.5f, 2.0f, "%.2f");
    ImGui::SliderFloat("Saturation", &rs.saturation, 0.0f, 2.0f, "%.2f");
    ImGui::ColorEdit3("Lift", &rs.lift.x, ImGuiColorEditFlags_Float);
    ImGui::SliderFloat("Lift amount", &rs.lift.w, -0.2f, 0.2f, "%.3f");
    ImGui::ColorEdit3("Gamma", &rs.gammaGrade.x, ImGuiColorEditFlags_Float);
    ImGui::SliderFloat("Gamma amount", &rs.gammaGrade.w, 0.5f, 2.0f, "%.2f");
    ImGui::ColorEdit3("Gain", &rs.gain.x, ImGuiColorEditFlags_Float);
    ImGui::SliderFloat("Gain amount", &rs.gain.w, 0.5f, 2.0f, "%.2f");
    if (ImGui::Button("Reset grading")) {
        RenderSettings d;
        rs.temperature = d.temperature; rs.tint = d.tint; rs.contrast = d.contrast; rs.saturation = d.saturation;
        rs.lift = d.lift; rs.gammaGrade = d.gammaGrade; rs.gain = d.gain;
    }
}

void geometryPage(App& app) {
    RenderSettings& rs = app.settings;
    sectionLabel("Nanite-style geometry");
    ImGui::Checkbox("Cluster LOD", &rs.lod);
    helpMarker("Far geometry automatically uses coarser clusters with the error kept under the pixel threshold.");
    ImGui::BeginDisabled(!rs.lod);
    ImGui::SliderFloat("Max error", &rs.lodPixels, 0.25f, 8.0f, "%.2f px", ImGuiSliderFlags_Logarithmic);
    ImGui::EndDisabled();
    ImGui::Checkbox("Occlusion culling (Hi-Z)", &rs.occlusionCulling);
    ImGui::Text("%.2f M clusters, %.2f M triangles", app.scene.totalClusters() / 1e6, app.scene.totalTriangles() / 1e6);
}

void scenePage(App& app) {
    bool conn = app.bridge.connected();
    sectionLabel("Blender");
    ImVec2 p = ImGui::GetCursorScreenPos();
    float r = ImGui::GetFontSize() * 0.28f;
    ImGui::GetWindowDrawList()->AddCircleFilled(ImVec2(p.x + r + 2, p.y + ImGui::GetFontSize() * 0.55f), r,
                                                conn ? IM_COL32(80, 220, 120, 255) : IM_COL32(120, 125, 135, 255));
    ImGui::Dummy(ImVec2(r * 2 + 6, 0));
    ImGui::SameLine();
    if (conn) ImGui::Text("Connected  (%.1f MB received)", app.bridge.bytesReceived() / 1e6);
    else ImGui::Text("Waiting for Blender on port %u", app.opt.port);
    if (conn && app.addonProtocol < kBridgeProtocol) {
        ImGui::PushStyleColor(ImGuiCol_Text, ImVec4(1.0f, 0.35f, 0.3f, 1.0f));
        ImGui::TextWrapped("Blender is running an outdated Blender RT add-on (protocol %u, need %u). Install the latest "
                           "add-on and RESTART Blender.", app.addonProtocol, kBridgeProtocol);
        ImGui::PopStyleColor();
    }
    sectionLabel("Content");
    ImGui::Text("%zu meshes   %zu instances", app.scene.meshCount(), app.scene.instanceCount());
    ImGui::Text("%.2f M triangles", app.scene.totalTriangles() / 1e6);
    ImGui::Text("%zu textures   %.0f MB", app.textures.count(), app.textures.bytes() / 1048576.0);
    if (app.scene.pendingBuilds() > 0) ImGui::TextColored(kAccent, "Building %d meshes...", app.scene.pendingBuilds());
    sectionLabel("Test scene");
    ImGui::SliderInt("Grid", &app.testGrid, 1, 64);
    if (ImGui::Button("Load test scene")) app.requestTestScene = true;
    ImGui::SameLine();
    if (ImGui::Button("Clear")) app.requestClearScene = true;
}

void perfPage(App& app) {
    RenderSettings& rs = app.settings;
    sectionLabel("Presentation");
    const char* pm[] = {"Mailbox", "V-Sync", "Uncapped"};
    int cur = app.opt.present == VK_PRESENT_MODE_FIFO_KHR ? 1 : app.opt.present == VK_PRESENT_MODE_IMMEDIATE_KHR ? 2 : 0;
    int before = cur;
    segmented(pm, 3, &cur);
    if (cur != before) {
        const VkPresentModeKHR modes[] = {VK_PRESENT_MODE_MAILBOX_KHR, VK_PRESENT_MODE_FIFO_KHR, VK_PRESENT_MODE_IMMEDIATE_KHR};
        app.opt.present = modes[cur];
        app.swapchainDirty = true;
    }
    ImGui::Checkbox("Freeze culling", &rs.freezeCulling);
    helpMarker("Keeps the current culling result; fly around to see what is not drawn.");
    sectionLabel("GPU time per pass");
    ImGui::Text("%.2f ms total   (%.0f fps)", app.renderer.gpuMs, app.fps);
    if (ImGui::BeginTable("timings", 2, ImGuiTableFlags_SizingStretchProp)) {
        for (uint32_t i = 0; i < Renderer::kTimers - 1; i++) {
            ImGui::TableNextRow();
            ImGui::TableNextColumn();
            ImGui::TextUnformatted(Renderer::kTimerNames[i]);
            ImGui::TableNextColumn();
            float ms = app.renderer.passMs[i];
            char buf[32];
            snprintf(buf, sizeof(buf), "%.2f ms", ms);
            ImGui::ProgressBar(std::min(ms / std::max(app.renderer.gpuMs, 0.01f), 1.0f), ImVec2(-1, 0), buf);
        }
        ImGui::EndTable();
    }
}

// ------------------------------------------------------------------ physics
void simButtons(App& app, bool compact) {
    PhysicsWorld& w = app.physics;
    SimState st = w.state();
    ImVec2 sz = compact ? ImVec2(0, 0) : ImVec2((ImGui::GetContentRegionAvail().x - ImGui::GetStyle().ItemSpacing.x * 3) / 4, 0);
    auto button = [&](uint32_t ic, const char* label, const char* tip, bool on, ImVec4 col) {
        std::string t = icon(ic) + (compact ? std::string("##") + label : std::string(" ") + label);
        if (on) ImGui::PushStyleColor(ImGuiCol_Button, col);
        bool r = ImGui::Button(t.c_str(), sz);
        if (on) ImGui::PopStyleColor();
        if (ImGui::IsItemHovered()) ImGui::SetTooltip("%s", tip);
        return r;
    };
    if (button(0xE768, "Play", "Play the physics simulation (P)", st == SimState::Playing, ImVec4(0.18f, 0.55f, 0.30f, 1)))
        physapp::play(app);
    ImGui::SameLine();
    if (button(0xE769, "Pause", "Pause (P)", st == SimState::Paused, ImVec4(0.65f, 0.50f, 0.15f, 1))) physapp::pause(app);
    ImGui::SameLine();
    if (button(0xE893, "Step", "Advance one frame (1/60 s)", false, ImVec4())) physapp::stepFrame(app);
    ImGui::SameLine();
    if (button(0xE71A, "Stop", "Stop and reset to the editor poses (Esc)", false, ImVec4())) physapp::stop(app);
}

void physicsPage(App& app) {
    PhysicsWorld& w = app.physics;
    PhysicsSettings& ps = w.settings;
    bool changed = false;
    sectionLabel("Simulation");
    simButtons(app, false);
    const char* stName = w.state() == SimState::Playing ? "Playing" : w.state() == SimState::Paused ? "Paused" : "Editing";
    ImGui::TextDisabled("%s   t = %.2f s   %d contacts   %.2f ms / frame", stName, w.simTime(), w.contactCount(), w.stepMs());
    if (!w.error().empty()) ImGui::TextColored(ImVec4(1, 0.4f, 0.35f, 1), "%s", w.error().c_str());

    sectionLabel("Add");
    float bw = (ImGui::GetContentRegionAvail().x - ImGui::GetStyle().ItemSpacing.x * 3) / 4;
    const ShapeType shapes[4] = {ShapeType::Box, ShapeType::Sphere, ShapeType::Capsule, ShapeType::Cylinder};
    for (int i = 0; i < 4; i++) {
        if (i) ImGui::SameLine();
        if (ImGui::Button(shapeName(shapes[i]), ImVec2(bw, 0))) physapp::addShape(app, shapes[i]);
    }
    static int stackRows = 5;
    if (ImGui::Button("Box pyramid")) physapp::addStack(app, stackRows);
    ImGui::SameLine();
    ImGui::SetNextItemWidth(ImGui::GetFontSize() * 5);
    ImGui::SliderInt("##rows", &stackRows, 2, 12, "%d rows");
    ImGui::SameLine();
    if (ImGui::Button("Clear all")) {
        w.clear();
        app.selectedBody = 0;
    }

    sectionLabel("Objects");
    float rows = std::clamp((float)w.objects().size(), 2.0f, 7.0f);
    if (ImGui::BeginListBox("##objects", ImVec2(-1, ImGui::GetTextLineHeightWithSpacing() * rows + 6))) {
        for (const PhysicsObject& o : w.objects()) {
            char label[96];
            snprintf(label, sizeof(label), "%s   %s##%u", o.name.c_str(), o.type == BodyType::Dynamic ? "" : bodyTypeName(o.type), o.id);
            ImVec2 p = ImGui::GetCursorScreenPos();
            float r = ImGui::GetFontSize() * 0.3f;
            ImGui::GetWindowDrawList()->AddCircleFilled(ImVec2(p.x + r + 2, p.y + ImGui::GetFontSize() * 0.55f), r,
                                                        ImGui::ColorConvertFloat4ToU32(ImVec4(o.color.r, o.color.g, o.color.b, 1)));
            ImGui::Dummy(ImVec2(r * 2 + 6, 0));
            ImGui::SameLine();
            if (ImGui::Selectable(label, app.selectedBody == o.id)) app.selectedBody = o.id;
        }
        ImGui::EndListBox();
    }
    if (w.objects().empty()) ImGui::TextDisabled("Add shapes above, then press Play (P).");

    if (PhysicsObject* o = w.find(app.selectedBody)) {
        sectionLabel("Selected");
        char name[64];
        snprintf(name, sizeof(name), "%s", o->name.c_str());
        if (ImGui::InputText("Name", name, sizeof(name))) o->name = name;
        int shape = (int)o->shape;
        const char* sn[] = {"Box", "Sphere", "Capsule", "Cylinder"};
        if (ImGui::Combo("Shape", &shape, sn, 4)) {
            o->shape = (ShapeType)shape;
            changed = true;
        }
        int type = (int)o->type;
        const char* tn[] = {"Dynamic", "Static", "Kinematic"};
        int before = type;
        segmented(tn, 3, &type);
        if (type != before) {
            o->type = (BodyType)type;
            changed = true;
        }
        helpMarker("Dynamic: moved by gravity, forces and collisions.  Static: never moves.  Kinematic: moved only by "
                   "you (drag it during Play) and pushes everything with unlimited strength.");
        switch (o->shape) {
            case ShapeType::Box: changed |= ImGui::DragFloat3("Half size", &o->size.x, 0.01f, 0.01f, 50.0f, "%.3f m"); break;
            case ShapeType::Sphere: changed |= ImGui::DragFloat("Radius", &o->size.x, 0.01f, 0.01f, 50.0f, "%.3f m"); break;
            default:
                changed |= ImGui::DragFloat("Radius", &o->size.x, 0.01f, 0.01f, 50.0f, "%.3f m");
                changed |= ImGui::DragFloat("Half length", &o->size.z, 0.01f, 0.01f, 50.0f, "%.3f m");
                break;
        }
        changed |= ImGui::DragFloat3("Position", &o->position.x, 0.01f, -1e4f, 1e4f, "%.2f");
        glm::vec3 e = glm::degrees(glm::eulerAngles(o->rotation));
        if (ImGui::DragFloat3("Rotation", &e.x, 0.5f, -360.0f, 360.0f, "%.1f°")) {
            o->rotation = glm::quat(glm::radians(e));
            changed = true;
        }
        if (w.simulating()) ImGui::TextDisabled("Position / rotation edits apply on Stop.");
        if (o->type == BodyType::Dynamic) {
            changed |= ImGui::DragFloat("Mass", &o->mass, 0.05f, 0.01f, 10000.0f, "%.2f kg", ImGuiSliderFlags_Logarithmic);
            changed |= ImGui::DragFloat3("Start velocity", &o->initialVelocity.x, 0.05f, -100.0f, 100.0f, "%.2f");
            changed |= ImGui::SliderFloat("Damping", &o->damping, 0.0f, 2.0f, "%.3f");
        }
        changed |= ImGui::SliderFloat("Friction", &o->friction, 0.0f, 2.0f, "%.2f");
        changed |= ImGui::SliderFloat("Bounciness", &o->bounciness, 0.0f, 1.0f, "%.2f");
        changed |= ImGui::Checkbox("Collisions", &o->collide);
        ImGui::ColorEdit3("Color", &o->color.x, ImGuiColorEditFlags_NoInputs);
        ImGui::SliderFloat("Roughness", &o->roughness, 0.02f, 1.0f, "%.2f");
        ImGui::SliderFloat("Metallic", &o->metallic, 0.0f, 1.0f, "%.2f");
        if (ImGui::Button("Duplicate  (Shift+D)")) physapp::duplicateSelected(app);
        ImGui::SameLine();
        if (ImGui::Button("Delete  (Del)")) physapp::deleteSelected(app);
    }

    sectionLabel("World");
    changed |= ImGui::DragFloat3("Gravity", &ps.gravity.x, 0.05f, -100.0f, 100.0f, "%.2f");
    ImGui::SliderFloat("Time scale", &ps.timeScale, 0.05f, 4.0f, "%.2fx", ImGuiSliderFlags_Logarithmic);
    float hz = 1.0f / ps.timestep;
    if (ImGui::SliderFloat("Solver rate", &hz, 100.0f, 2000.0f, "%.0f Hz", ImGuiSliderFlags_Logarithmic)) {
        ps.timestep = 1.0f / hz;
        changed = true;
    }
    changed |= ImGui::SliderInt("Iterations", &ps.iterations, 4, 200);
    changed |= ImGui::Checkbox("Ground plane", &ps.ground);
    if (ps.ground) {
        ImGui::SameLine();
        ImGui::Checkbox("Visible", &ps.showGround);
        changed |= ImGui::DragFloat("Ground height", &ps.groundHeight, 0.01f, -1000.0f, 1000.0f, "%.2f m");
        changed |= ImGui::SliderFloat("Ground friction", &ps.groundFriction, 0.0f, 2.0f, "%.2f");
    }

    sectionLabel("Player");
    ImGui::Checkbox("Walk during Play", &ps.walker);
    helpMarker("Play puts you in the scene as a capsule body: arrows / WASD walk, Shift runs, Space jumps, right or "
               "middle mouse drag looks around, left mouse grabs objects, the wheel pushes / pulls them. Esc stops.");
    if (ps.walker) {
        changed |= ImGui::SliderFloat("Height", &ps.walkerHeight, 0.5f, 3.0f, "%.2f m");
        changed |= ImGui::SliderFloat("Radius", &ps.walkerRadius, 0.1f, 0.8f, "%.2f m");
        changed |= ImGui::SliderFloat("Body mass", &ps.walkerMass, 10.0f, 300.0f, "%.0f kg");
        ImGui::SliderFloat("Walk speed", &ps.walkSpeed, 0.5f, 12.0f, "%.1f m/s");
        ImGui::SliderFloat("Jump speed", &ps.jumpSpeed, 0.0f, 12.0f, "%.1f m/s");
        ImGui::SliderFloat("Push strength", &ps.pushStrength, 0.0f, 1.0f, "%.2f");
    }
    ImGui::SliderFloat("Grab stiffness", &ps.dragStiffness, 2.0f, 60.0f, "%.0f");
    sectionLabel("Backend");
    ImGui::TextDisabled("%s, %.0f Hz fixed step, %d steps last frame", w.backendName().c_str(), 1.0f / ps.timestep,
                        w.stepsLastFrame());
    if (changed) w.changed();
}

// Selection box, grab line and crosshair drawn over the viewport.
void physicsOverlay(App& app) {
    PhysicsWorld& w = app.physics;
    ImDrawList* dl = ImGui::GetForegroundDrawList();
    if (const PhysicsObject* o = w.find(app.selectedBody)) {
        glm::vec3 p;
        glm::quat q;
        if (w.pose(o->id, p, q)) {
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
            ImU32 col = IM_COL32(255, 160, 40, 230);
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

void propertiesPanel(App& app) {
    ImGuiViewport* vp = ImGui::GetMainViewport();
    float scale = ImGui::GetStyle().FontScaleDpi;
    float width = 400.0f * scale;
    float top = ImGui::GetFrameHeight();
    ImGui::SetNextWindowPos(ImVec2(vp->WorkPos.x + vp->WorkSize.x - width - 10, vp->WorkPos.y + 10), ImGuiCond_FirstUseEver);
    ImGui::SetNextWindowSize(ImVec2(width, vp->WorkSize.y - 20 - top), ImGuiCond_FirstUseEver);
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(0, 0));
    bool open = ImGui::Begin("Properties", &app.showProperties, ImGuiWindowFlags_NoScrollbar);
    ImGui::PopStyleVar();
    if (!open) {
        ImGui::End();
        return;
    }
    // ---- vertical icon tab strip (like Blender's Properties editor)
    float tabW = ImGui::GetFontSize() * 2.6f;
    ImGui::PushStyleColor(ImGuiCol_ChildBg, ImVec4(0.06f, 0.065f, 0.08f, 1.0f));
    ImGui::BeginChild("##tabs", ImVec2(tabW, 0), ImGuiChildFlags_None, ImGuiWindowFlags_NoScrollbar);
    ImGui::Dummy(ImVec2(0, 6));
    for (int i = 0; i < CAT_COUNT; i++) {
        bool active = g_category == i;
        ImVec2 cp = ImGui::GetCursorScreenPos();
        ImGui::SetCursorPosX(4);
        ImGui::PushID(i);
        ImGui::PushStyleColor(ImGuiCol_Button, active ? ImVec4(0.22f, 0.42f, 0.80f, 1.0f) : ImVec4(0, 0, 0, 0));
        ImGui::PushStyleColor(ImGuiCol_Text, active ? ImVec4(1, 1, 1, 1) : ImVec4(0.65f, 0.68f, 0.75f, 1));
        std::string label = icon(kCategories[i].icon);
        if (ImGui::Button(label.c_str(), ImVec2(tabW - 8, tabW - 8))) g_category = i;
        ImGui::PopStyleColor(2);
        if (ImGui::IsItemHovered()) ImGui::SetTooltip("%s", kCategories[i].name);
        ImGui::PopID();
        (void)cp;
    }
    ImGui::EndChild();
    ImGui::PopStyleColor();
    ImGui::SameLine(0, 0);
    // ---- page content
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(14, 10));
    ImGui::BeginChild("##page", ImVec2(0, 0), ImGuiChildFlags_AlwaysUseWindowPadding);
    ImGui::PushFont(nullptr, ImGui::GetStyle().FontSizeBase * 1.25f);
    ImGui::TextUnformatted(kCategories[g_category].name);
    ImGui::PopFont();
    ImGui::PushItemWidth(-ImGui::GetFontSize() * 8.5f);
    switch (g_category) {
        case CAT_RENDER: renderPage(app); break;
        case CAT_CAMERA: cameraPage(app); break;
        case CAT_LIGHT: lightPage(app); break;
        case CAT_GI: giPage(app); break;
        case CAT_SHADOWS: shadowsPage(app); break;
        case CAT_FOG: fogPage(app); break;
        case CAT_EFFECTS: effectsPage(app); break;
        case CAT_COLOR: colorPage(app); break;
        case CAT_GEOMETRY: geometryPage(app); break;
        case CAT_SCENE: scenePage(app); break;
        case CAT_PERF: perfPage(app); break;
        case CAT_PHYSICS: physicsPage(app); break;
        default: break;
    }
    ImGui::PopItemWidth();
    ImGui::EndChild();
    ImGui::PopStyleVar();
    ImGui::End();
}

void toasts(App& app) {
    ImGuiViewport* vp = ImGui::GetMainViewport();
    float now = (float)ImGui::GetTime();
    float y = vp->WorkPos.y + vp->WorkSize.y - ImGui::GetFrameHeight() * 2.2f;
    for (int i = (int)app.toasts.size() - 1; i >= 0; i--) {
        float age = now - app.toasts[i].second;
        if (age > 3.0f) continue;
        float alpha = std::clamp(std::min(age * 6.0f, (3.0f - age) * 2.0f), 0.0f, 1.0f);
        ImVec2 ts = ImGui::CalcTextSize(app.toasts[i].first.c_str());
        ImVec2 pad(14, 8);
        ImVec2 p1(vp->WorkPos.x + vp->WorkSize.x * 0.5f - ts.x * 0.5f - pad.x, y - ts.y - pad.y * 2);
        ImVec2 p2(p1.x + ts.x + pad.x * 2, y);
        ImDrawList* dl = ImGui::GetForegroundDrawList();
        dl->AddRectFilled(p1, p2, IM_COL32(25, 28, 36, (int)(235 * alpha)), 8.0f);
        dl->AddRect(p1, p2, IM_COL32(75, 143, 255, (int)(200 * alpha)), 8.0f, 0, 1.5f);
        dl->AddText(ImVec2(p1.x + pad.x, p1.y + pad.y), IM_COL32(235, 238, 245, (int)(255 * alpha)), app.toasts[i].first.c_str());
        y = p1.y - 6;
    }
    while (!app.toasts.empty() && now - app.toasts.front().second > 3.0f) app.toasts.erase(app.toasts.begin());
}

void statsOverlay(App& app, ImVec2 pos) {
    ImGui::SetNextWindowPos(pos);
    ImGui::SetNextWindowBgAlpha(0.55f);
    ImGui::Begin("##stats", nullptr,
                 ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_AlwaysAutoResize | ImGuiWindowFlags_NoSavedSettings |
                     ImGuiWindowFlags_NoFocusOnAppearing | ImGuiWindowFlags_NoNav | ImGuiWindowFlags_NoMove);
    ImGui::PushStyleColor(ImGuiCol_Text, ImVec4(1, 1, 1, 1));
    ImGui::Text("%.0f FPS", app.fps);
    ImGui::PopStyleColor();
    ImGui::SameLine();
    ImGui::TextDisabled("  GPU %.2f ms   CPU %.2f ms", app.renderer.gpuMs, app.cpuMs);
    ImGui::PlotLines("##ft", app.frameTimes, IM_ARRAYSIZE(app.frameTimes), app.frameTimeIndex, nullptr, 0.0f, 33.3f,
                     ImVec2(ImGui::GetFontSize() * 15.0f, ImGui::GetFontSize() * 2.2f));
    ImGui::TextDisabled("%.2f M tris drawn   %u meshlets", app.renderer.visibleTriangles / 1e6, app.renderer.visibleMeshlets);
    ImGui::End();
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
        row("Left mouse", "Select / move physics objects (Ctrl: up / down)");
        row("P / Esc", "Play-pause physics / stop and reset");
        row("Del, Shift+D", "Delete / duplicate the selected object");
        row("During Play", "Arrows/WASD walk, Space jump, RMB look, LMB grab, wheel push/pull");
        row("N", "Toggle properties");
        row("Ctrl + Space", "Hide / show the whole UI");
        row("F11", "Fullscreen");
        row("F12 / Shift+F12", "Screenshot (PNG) / with UI");
        ImGui::EndTable();
    }
    ImGui::End();
}

}  // namespace

namespace gui {

void init(App& app) {
    IMGUI_CHECKVERSION();
    ImGui::CreateContext();
    ImGuiIO& io = ImGui::GetIO();
    io.ConfigFlags |= ImGuiConfigFlags_DockingEnable;
    io.IniFilename = "blender_rt_ui.ini";

    float xs = 1.0f, ys = 1.0f;
    glfwGetWindowContentScale(app.window, &xs, &ys);
    float scale = std::max(1.0f, xs);
    ImFont* font = io.Fonts->AddFontFromFileTTF("C:\\Windows\\Fonts\\segoeui.ttf", 17.0f);
    if (!font) io.Fonts->AddFontDefault();
    // Windows 11 / 10 icon fonts for the properties tabs (merged into the UI font).
    ImFontConfig iconCfg;
    iconCfg.MergeMode = true;
    iconCfg.GlyphOffset = ImVec2(0, 3);
    const char* iconFonts[] = {"C:/Windows/Fonts/SegoeIcons.ttf", "C:/Windows/Fonts/segmdl2.ttf"};
    for (const char* f : iconFonts)
        if (io.Fonts->AddFontFromFileTTF(f, 18.0f, &iconCfg)) break;
    ImGuiStyle& style = ImGui::GetStyle();
    style.FontSizeBase = 17.0f;
    style.FontScaleDpi = scale;
    applyTheme(scale);
    if (const char* pg = getenv("BLENDER_RT_PAGE")) g_category = std::clamp(atoi(pg), 0, (int)CAT_COUNT - 1);  // for UI captures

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

void newFrame() {
    ImGui_ImplVulkan_NewFrame();
    ImGui_ImplGlfw_NewFrame();
    ImGui::NewFrame();
}

void build(App& app) {
    if (app.showUi) {
        // ---- menu bar
        if (ImGui::BeginMainMenuBar()) {
            ImGui::TextColored(kAccent, "Blender RT");
            ImGui::Separator();
            if (ImGui::BeginMenu("File")) {
                if (ImGui::MenuItem("Screenshot", "F12")) app.screenshotRequest = 1;
                if (ImGui::MenuItem("Screenshot with UI", "Shift+F12")) app.screenshotRequest = 2;
                ImGui::Separator();
                if (ImGui::MenuItem("Save settings")) { saveSettings(app, "blender_rt_settings.ini"); app.toast("Settings saved"); }
                if (ImGui::MenuItem("Save physics scene")) {
                    app.toast(app.physics.save("blender_rt_physics.txt") ? "Physics scene saved" : "Could not save the physics scene");
                }
                if (ImGui::MenuItem("Reload physics scene")) {
                    physapp::stop(app);
                    app.selectedBody = 0;
                    app.toast(app.physics.load("blender_rt_physics.txt") ? "Physics scene loaded" : "No saved physics scene");
                }
                if (ImGui::MenuItem("Reset settings")) { resetSettings(app); app.toast("Settings reset"); }
                ImGui::Separator();
                if (ImGui::MenuItem("Quit", "Ctrl+Q")) glfwSetWindowShouldClose(app.window, 1);
                ImGui::EndMenu();
            }
            if (ImGui::BeginMenu("Quality")) {
                const char* names[] = {"Low", "Medium", "High", "Epic"};
                for (int q = 0; q < 4; q++)
                    if (ImGui::MenuItem(names[q])) { applyQualityPreset(app, q); app.toast(std::string("Quality: ") + names[q]); }
                ImGui::EndMenu();
            }
            if (ImGui::BeginMenu("View")) {
                ImGui::MenuItem("Properties", "N", &app.showProperties);
                ImGui::MenuItem("Statistics", nullptr, &app.showStats);
                ImGui::MenuItem("Navigation Gizmo", nullptr, &app.showGizmo);
                ImGui::Separator();
                if (ImGui::MenuItem("Hide UI", "Ctrl+Space")) app.showUi = false;
                ImGui::EndMenu();
            }
            if (ImGui::BeginMenu("Camera")) {
                if (ImGui::MenuItem("Front", "Numpad 1")) app.camera.axisView(1, false);
                if (ImGui::MenuItem("Back", "Ctrl Numpad 1")) app.camera.axisView(1, true);
                if (ImGui::MenuItem("Right", "Numpad 3")) app.camera.axisView(3, false);
                if (ImGui::MenuItem("Left", "Ctrl Numpad 3")) app.camera.axisView(3, true);
                if (ImGui::MenuItem("Top", "Numpad 7")) app.camera.axisView(7, false);
                if (ImGui::MenuItem("Bottom", "Ctrl Numpad 7")) app.camera.axisView(7, true);
                ImGui::Separator();
                if (ImGui::MenuItem("Perspective / Orthographic", "Numpad 5")) app.camera.toggleOrtho();
                if (ImGui::MenuItem("Frame All", "Home")) app.frameAll();
                ImGui::MenuItem("Follow Blender Camera", "Numpad 0", &app.followBlender);
                ImGui::EndMenu();
            }
            if (ImGui::BeginMenu("Help")) {
                ImGui::MenuItem("Controls", nullptr, &app.showHelp);
                ImGui::EndMenu();
            }
            // simulation controls in the middle of the menu bar
            {
                float bw = ImGui::GetFrameHeight() * 4.6f;
                ImGui::SameLine(ImGui::GetWindowWidth() * 0.5f - bw * 0.5f);
                ImGui::PushStyleVar(ImGuiStyleVar_FramePadding, ImVec2(8, 0));
                simButtons(app, true);
                ImGui::PopStyleVar();
                if (app.physics.simulating()) {
                    ImGui::SameLine();
                    bool playing = app.physics.state() == SimState::Playing;
                    ImGui::TextColored(playing ? ImVec4(0.4f, 0.9f, 0.55f, 1) : ImVec4(1, 0.8f, 0.3f, 1), "%s %.1f s",
                                       playing ? "SIMULATING" : "PAUSED", app.physics.simTime());
                }
            }
            // right-aligned status
            char status[128];
            snprintf(status, sizeof(status), "%s   %.0f fps", app.bridge.connected() ? "● Blender" : "○ Blender", app.fps);
            float w = ImGui::CalcTextSize(status).x;
            ImGui::SameLine(ImGui::GetWindowWidth() - w - ImGui::GetStyle().WindowPadding.x * 2);
            if (app.bridge.connected() && app.addonProtocol < kBridgeProtocol)
                ImGui::TextColored(ImVec4(1.0f, 0.35f, 0.3f, 1), "%s  (update add-on + restart Blender)", status);
            else if (app.bridge.connected()) ImGui::TextColored(ImVec4(0.4f, 0.9f, 0.55f, 1), "%s", status);
            else ImGui::TextDisabled("%s", status);
            ImGui::EndMainMenuBar();
        }

        ImGuiViewport* vp = ImGui::GetMainViewport();
        ImGui::DockSpaceOverViewport(0, vp, ImGuiDockNodeFlags_PassthruCentralNode);

        // ---- status bar
        ImGui::SetNextWindowPos(ImVec2(vp->WorkPos.x, vp->WorkPos.y + vp->WorkSize.y - ImGui::GetFrameHeight()));
        ImGui::SetNextWindowSize(ImVec2(vp->WorkSize.x, ImGui::GetFrameHeight()));
        ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(10, 3));
        ImGui::PushStyleVar(ImGuiStyleVar_WindowRounding, 0.0f);
        ImGui::SetNextWindowBgAlpha(0.85f);
        ImGui::Begin("##statusbar", nullptr,
                     ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoSavedSettings | ImGuiWindowFlags_NoDocking |
                         ImGuiWindowFlags_NoFocusOnAppearing | ImGuiWindowFlags_NoNav | ImGuiWindowFlags_NoMove);
        if (app.physics.walkerActive())
            ImGui::TextColored(ImVec4(0.4f, 0.9f, 0.55f, 1), "PLAY   Arrows/WASD walk · Shift run · Space jump · RMB look · LMB grab (wheel push/pull) · P pause · Esc stop");
        else if (app.physics.simulating())
            ImGui::TextColored(ImVec4(0.4f, 0.9f, 0.55f, 1), "PLAY   LMB grab and throw objects (wheel push/pull) · MMB orbit · P pause · Esc stop");
        else if (app.camera.walking())
            ImGui::TextColored(kAccent, "WALK   WASD move · Q/E down/up · Shift fast · Wheel speed · LMB/Enter confirm · RMB/Esc cancel");
        else
            ImGui::TextDisabled("MMB orbit · Shift+MMB pan · Wheel zoom · Arrows fly · LMB select/move (Ctrl up/down) · P play · Shift+` walk · N properties");
        ImGui::End();
        ImGui::PopStyleVar(2);

        physicsOverlay(app);
        if (app.showProperties) propertiesPanel(app);
        if (app.showHelp) helpWindow(app);
        toasts(app);
        float menuH = ImGui::GetFrameHeight();
        if (app.showStats) statsOverlay(app, ImVec2(vp->WorkPos.x + 12, vp->WorkPos.y + 12));
        if (app.showGizmo) {
            float radius = 46.0f * ImGui::GetStyle().FontScaleDpi;
            float rightEdge = vp->WorkPos.x + vp->WorkSize.x;
            if (app.showProperties) {
                ImGuiWindow* props = ImGui::FindWindowByName("Properties");
                if (props && !props->Hidden && props->Pos.x > vp->WorkPos.x + vp->WorkSize.x * 0.5f) rightEdge = props->Pos.x;
            }
            drawGizmo(app, ImVec2(rightEdge - radius - 22, vp->WorkPos.y + radius + 22), radius);
        }
        (void)menuH;
    }
    ImGui::Render();
}

void render(VkCommandBuffer cmd) { ImGui_ImplVulkan_RenderDrawData(ImGui::GetDrawData(), cmd); }
bool wantMouse() { return ImGui::GetIO().WantCaptureMouse; }
bool wantKeyboard() { return ImGui::GetIO().WantCaptureKeyboard; }

}  // namespace gui
