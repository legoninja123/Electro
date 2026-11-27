#include "gui.h"

#include "app.h"

#define GLFW_INCLUDE_NONE
#include <GLFW/glfw3.h>
#include <imgui.h>
#include <imgui_internal.h>
#include <imgui_impl_glfw.h>
#include <imgui_impl_vulkan.h>

#include <algorithm>
#include <cmath>
#include <cstdio>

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
void propertiesPanel(App& app) {
    ImGuiViewport* vp = ImGui::GetMainViewport();
    float width = 360.0f * ImGui::GetStyle().FontScaleDpi;
    float top = ImGui::GetFrameHeight();
    ImGui::SetNextWindowPos(ImVec2(vp->WorkPos.x + vp->WorkSize.x - width - 10, vp->WorkPos.y + 10), ImGuiCond_FirstUseEver);
    ImGui::SetNextWindowSize(ImVec2(width, vp->WorkSize.y - 20 - top), ImGuiCond_FirstUseEver);
    if (!ImGui::Begin("Properties", &app.showProperties)) {
        ImGui::End();
        return;
    }
    RenderSettings& rs = app.settings;
    ImGui::PushItemWidth(-ImGui::GetFontSize() * 9.5f);

    if (ImGui::CollapsingHeader("Viewport", ImGuiTreeNodeFlags_DefaultOpen)) {
        const char* modes[] = {"Lit", "Meshlets", "Normals", "Base Color", "Ambient Occlusion", "Shadows", "Lighting Only", "Shadow Cascades", "LOD Levels", "Indirect Light (GI)", "GI Voxels"};
        int mode = (int)rs.debugMode;
        if (ImGui::Combo("View", &mode, modes, IM_ARRAYSIZE(modes))) {
            rs.debugMode = (uint32_t)mode;
            app.renderer.resetHistory();
        }
        ImGui::SliderFloat("Exposure", &rs.exposure, -6.0f, 6.0f, "%.2f EV");
        bool persp = !app.camera.ortho;
        if (ImGui::RadioButton("Perspective", persp)) app.camera.ortho = false;
        ImGui::SameLine();
        if (ImGui::RadioButton("Orthographic", !persp)) app.camera.ortho = true;
        sliderDeg("Field of View", &app.camera.fovY, 10.0f, 120.0f);
        if (ImGui::Checkbox("Follow Blender camera", &app.followBlender)) app.renderer.resetHistory();
        helpMarker("Mirror Blender's 3D viewport (or scene camera). Navigating here turns it off; Numpad 0 turns it back on.");
        ImGui::Checkbox("Auto perspective", &app.camera.autoPerspective);
        helpMarker("Like Blender: axis views switch to orthographic, orbiting switches back.");
        ImGui::Checkbox("Emulate 3 button mouse", &app.emulate3Button);
        helpMarker("Alt + Left mouse = orbit (Shift = pan, Ctrl = zoom). For laptops/trackpads.");
        ImGui::Checkbox("Emulate numpad", &app.emulateNumpad);
        helpMarker("Top-row number keys act as the numpad (1/3/7 views, 5 ortho, 0 camera...).");
        if (ImGui::Button("Frame All  (Home)")) app.frameAll();
        ImGui::SameLine();
        if (ImGui::Button("Front")) app.camera.axisView(1, false);
        ImGui::SameLine();
        if (ImGui::Button("Right")) app.camera.axisView(3, false);
        ImGui::SameLine();
        if (ImGui::Button("Top")) app.camera.axisView(7, false);
    }

    if (ImGui::CollapsingHeader("Geometry", ImGuiTreeNodeFlags_DefaultOpen)) {
        ImGui::Checkbox("Cluster LOD (Nanite-style)", &rs.lod);
        helpMarker("Each mesh is a hierarchy of clusters. Far geometry automatically uses coarser clusters, with the error kept under the pixel threshold, so the switch is invisible.");
        ImGui::BeginDisabled(!rs.lod);
        ImGui::SliderFloat("Max error", &rs.lodPixels, 0.25f, 8.0f, "%.2f px", ImGuiSliderFlags_Logarithmic);
        ImGui::EndDisabled();
        ImGui::Checkbox("Occlusion culling (Hi-Z)", &rs.occlusionCulling);
        helpMarker("Two-pass: draw what was visible last frame, build a depth pyramid, then draw only what became visible. Hidden clusters cost almost nothing.");
        ImGui::Text("%.1f M clusters in scene", app.scene.totalClusters() / 1e6);
    }

    if (ImGui::CollapsingHeader("Sun & Sky", ImGuiTreeNodeFlags_DefaultOpen)) {
        bool blenderLit = app.bridge.connected() && app.blenderHasLighting;
        if (blenderLit) {
            ImGui::Checkbox("Use Blender sun & world", &app.useBlenderLighting);
        }
        bool manual = !(blenderLit && app.useBlenderLighting);
        ImGui::BeginDisabled(!manual);
        ImGui::SliderFloat("Sun Azimuth", &app.sunAzimuth, -180.0f, 180.0f, "%.0f°");
        ImGui::SliderFloat("Sun Elevation", &app.sunElevation, -10.0f, 90.0f, "%.1f°");
        ImGui::SliderFloat("Sun Strength", &app.sunStrength, 0.0f, 20.0f, "%.2f");
        ImGui::ColorEdit3("Sun Color", &app.sunColor.x, ImGuiColorEditFlags_Float);
        ImGui::EndDisabled();
        if (blenderLit && app.useBlenderLighting) {
            ImGui::TextDisabled("%zu lights, %zu fog volumes from Blender", app.blenderLighting.lights.size(),
                                app.blenderLighting.fogs.size());
            ImGui::Checkbox("Override Blender world", &rs.overrideBlenderWorld);
            helpMarker("Use the procedural sky instead of Blender's world colour / HDRI.");
        }
        ImGui::Checkbox("Procedural sky", &rs.proceduralSky);
        helpMarker("Physically based atmosphere (Rayleigh + Mie). Off = Blender's world colour as a uniform environment.");
        if (rs.proceduralSky) ImGui::SliderFloat("Sky Strength", &rs.skyIntensity, 0.0f, 4.0f, "%.2f");
        else if (manual) ImGui::ColorEdit3("World Color", &app.worldColor.x, ImGuiColorEditFlags_Float | ImGuiColorEditFlags_HDR);
        ImGui::SliderFloat("Environment Light", &rs.iblIntensity, 0.0f, 4.0f, "%.2f");
    }

    if (ImGui::CollapsingHeader("Global Illumination", ImGuiTreeNodeFlags_DefaultOpen)) {
        ImGui::Checkbox("Bounce light (voxel GI)", &rs.gi);
        helpMarker("Light bounces between surfaces (colour bleeding) and enclosed areas get darker, from cone tracing a voxelized copy of the scene around the camera. No noise, no flicker.");
        ImGui::Checkbox("Scene reflections (glossy)", &rs.giSpecular);
        helpMarker("Reflections of other objects from the voxel volume, blurred by roughness. Falls back to the sky.");
        ImGui::Checkbox("Screen-space reflections", &rs.ssr);
        helpMarker("Sharp reflections of what is on screen. Needs temporal anti-aliasing.");
        ImGui::BeginDisabled(!rs.gi && !rs.giSpecular);
        ImGui::SliderFloat("GI Intensity", &rs.giIntensity, 0.0f, 4.0f, "%.2f");
        ImGui::SliderFloat("GI Range", &rs.giRange, 8.0f, 256.0f, "%.0f m", ImGuiSliderFlags_Logarithmic);
        helpMarker("Size of the voxel volume around the camera. Smaller = finer detail.");
        ImGui::EndDisabled();
        ImGui::BeginDisabled(!rs.ssr);
        ImGui::SliderFloat("SSR max roughness", &rs.ssrMaxRoughness, 0.05f, 1.0f, "%.2f");
        ImGui::EndDisabled();
    }

    if (ImGui::CollapsingHeader("Volumetric Fog", ImGuiTreeNodeFlags_DefaultOpen)) {
        ImGui::Checkbox("Enabled##fog", &rs.fog);
        helpMarker("Froxel volumetric fog lit by the sun and all lights, with shadows (light beams). Uses Blender Principled Volume boxes, or the manual fog below.");
        ImGui::BeginDisabled(!rs.fog);
        ImGui::SliderFloat("Density scale", &rs.fogDensityScale, 0.0f, 5.0f, "%.2f");
        ImGui::SliderFloat("Fog distance", &rs.fogDistance, 20.0f, 2000.0f, "%.0f m", ImGuiSliderFlags_Logarithmic);
        ImGui::Checkbox("Manual fog", &rs.manualFog);
        if (rs.manualFog) {
            ImGui::SliderFloat("Fog density", &rs.manualFogDensity, 0.0001f, 0.2f, "%.4f", ImGuiSliderFlags_Logarithmic);
            ImGui::ColorEdit3("Fog color", &rs.manualFogColor.x, ImGuiColorEditFlags_Float);
        }
        ImGui::EndDisabled();
    }

    if (ImGui::CollapsingHeader("Shadows", ImGuiTreeNodeFlags_DefaultOpen)) {
        ImGui::Checkbox("Light shadows (point/spot/area)", &rs.localShadows);
        ImGui::Checkbox("Sun shadows", &rs.shadows);
        ImGui::BeginDisabled(!rs.shadows);
        const char* res[] = {"1024", "2048", "4096"};
        int ri = rs.shadowResolution >= 4096 ? 2 : rs.shadowResolution >= 2048 ? 1 : 0;
        if (ImGui::Combo("Resolution", &ri, res, 3)) rs.shadowResolution = 1024u << ri;
        ImGui::SliderFloat("Distance", &rs.shadowDistance, 10.0f, 1000.0f, "%.0f m", ImGuiSliderFlags_Logarithmic);
        ImGui::SliderFloat("Softness", &rs.shadowSoftness, 0.5f, 4.0f, "%.2f");
        ImGui::SliderFloat("Normal Bias", &rs.shadowBias, 0.0f, 4.0f, "%.2f");
        ImGui::SliderFloat("Slope Bias", &rs.shadowSlopeBias, 0.0f, 6.0f, "%.2f");
        ImGui::Checkbox("Cull caster backfaces", &rs.shadowSingleSided);
        helpMarker("Faster. Correct for closed meshes; turn off if thin open surfaces (single planes) let light through.");
        ImGui::Checkbox("Cache far cascades", &rs.shadowCache);
        helpMarker("Far cascades refresh every 2nd / 4th frame. Big speed-up, invisible for static lighting.");
        ImGui::SliderFloat("Cascade Split", &rs.cascadeLambda, 0.0f, 1.0f, "%.2f");
        helpMarker("0 = even splits, 1 = logarithmic (more detail near the camera).");
        ImGui::EndDisabled();
    }

    if (ImGui::CollapsingHeader("Ambient Occlusion", ImGuiTreeNodeFlags_DefaultOpen)) {
        ImGui::Checkbox("Enabled##ao", &rs.ao);
        ImGui::BeginDisabled(!rs.ao);
        ImGui::SliderFloat("Radius", &rs.aoRadius, 0.05f, 5.0f, "%.2f m", ImGuiSliderFlags_Logarithmic);
        ImGui::SliderFloat("Strength", &rs.aoStrength, 0.0f, 3.0f, "%.2f");
        ImGui::EndDisabled();
    }

    if (ImGui::CollapsingHeader("Post Processing", ImGuiTreeNodeFlags_DefaultOpen)) {
        ImGui::Checkbox("Temporal anti-aliasing", &rs.taa);
        ImGui::SliderFloat("Sharpen", &rs.sharpen, 0.0f, 1.0f, "%.2f");
        ImGui::Checkbox("Bloom", &rs.bloom);
        ImGui::BeginDisabled(!rs.bloom);
        ImGui::SliderFloat("Bloom Intensity", &rs.bloomIntensity, 0.0f, 0.3f, "%.3f");
        ImGui::EndDisabled();
    }

    if (ImGui::CollapsingHeader("Performance")) {
        const char* pm[] = {"Mailbox (no tearing)", "V-Sync", "Uncapped"};
        int cur = app.opt.present == VK_PRESENT_MODE_FIFO_KHR ? 1 : app.opt.present == VK_PRESENT_MODE_IMMEDIATE_KHR ? 2 : 0;
        if (ImGui::Combo("Present", &cur, pm, 3)) {
            const VkPresentModeKHR modes[] = {VK_PRESENT_MODE_MAILBOX_KHR, VK_PRESENT_MODE_FIFO_KHR, VK_PRESENT_MODE_IMMEDIATE_KHR};
            app.opt.present = modes[cur];
            app.swapchainDirty = true;
        }
        ImGui::Checkbox("Freeze culling", &rs.freezeCulling);
        helpMarker("Keeps the current culling result; fly around to see what is not drawn.");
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

    if (ImGui::CollapsingHeader("Scene", ImGuiTreeNodeFlags_DefaultOpen)) {
        bool conn = app.bridge.connected();
        ImVec2 p = ImGui::GetCursorScreenPos();
        float r = ImGui::GetFontSize() * 0.28f;
        ImGui::GetWindowDrawList()->AddCircleFilled(ImVec2(p.x + r + 2, p.y + ImGui::GetFontSize() * 0.55f), r,
                                                    conn ? IM_COL32(80, 220, 120, 255) : IM_COL32(120, 125, 135, 255));
        ImGui::Dummy(ImVec2(r * 2 + 6, 0));
        ImGui::SameLine();
        if (conn) ImGui::Text("Blender connected  (%.1f MB received)", app.bridge.bytesReceived() / 1e6);
        if (conn && app.addonProtocol < kBridgeProtocol) {
            ImGui::PushStyleColor(ImGuiCol_Text, ImVec4(1.0f, 0.35f, 0.3f, 1.0f));
            ImGui::TextWrapped("Blender is running an outdated Blender RT add-on (protocol %u, need %u). "
                               "Install the latest add-on and RESTART Blender: lights, fog and emission need it.",
                               app.addonProtocol, kBridgeProtocol);
            ImGui::PopStyleColor();
        }
        else ImGui::Text("Waiting for Blender on port %u", app.opt.port);
        ImGui::Text("%zu meshes   %zu instances   %.2f M triangles", app.scene.meshCount(), app.scene.instanceCount(),
                    app.scene.totalTriangles() / 1e6);
        ImGui::Text("%zu textures   %.0f MB", app.textures.count(), app.textures.bytes() / 1048576.0);
        if (app.currentLighting().hdriTexture >= 0) ImGui::TextColored(kAccent, "World: Blender HDRI");
        if (app.scene.pendingBuilds() > 0) ImGui::TextColored(kAccent, "Building %d meshes...", app.scene.pendingBuilds());
        ImGui::SliderInt("Test grid", &app.testGrid, 1, 64);
        if (ImGui::Button("Load test scene")) app.requestTestScene = true;
        ImGui::SameLine();
        if (ImGui::Button("Clear")) app.requestClearScene = true;
    }
    ImGui::PopItemWidth();
    ImGui::End();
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
        row("N", "Toggle properties");
        row("Ctrl + Space", "Hide / show the whole UI");
        row("F11", "Fullscreen");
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
    ImGuiStyle& style = ImGui::GetStyle();
    style.FontSizeBase = 17.0f;
    style.FontScaleDpi = scale;
    applyTheme(scale);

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
        if (app.camera.walking())
            ImGui::TextColored(kAccent, "WALK   WASD move · Q/E down/up · Shift fast · Wheel speed · LMB/Enter confirm · RMB/Esc cancel");
        else
            ImGui::TextDisabled("MMB orbit · Shift+MMB pan · Wheel zoom · Numpad views · Home frame all · Shift+` walk · N properties");
        ImGui::End();
        ImGui::PopStyleVar(2);

        if (app.showProperties) propertiesPanel(app);
        if (app.showHelp) helpWindow(app);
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
