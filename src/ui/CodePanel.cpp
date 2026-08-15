#include "ui/Panels.h"

#include <string>
#include <vector>

#include <imgui.h>
#include <imgui_stdlib.h>

namespace electro::ui {

void drawCodePanel(AppState& state) {
    if (ImGui::Begin("Generated code")) {
        if (ImGui::Button("Copy")) ImGui::SetClipboardText(state.sketch.code.c_str());
        ImGui::SameLine();
        ImGui::TextDisabled("%s", state.toolchain.sketchPath().c_str());

        for (const auto& error : state.sketch.errors) {
            ImGui::PushStyleColor(ImGuiCol_Text, ImVec4(0.92f, 0.42f, 0.42f, 1.0f));
            ImGui::TextWrapped("error: %s", error.c_str());
            ImGui::PopStyleColor();
        }
        for (const auto& warning : state.sketch.warnings) {
            ImGui::PushStyleColor(ImGuiCol_Text, ImVec4(0.92f, 0.76f, 0.42f, 1.0f));
            ImGui::TextWrapped("warning: %s", warning.c_str());
            ImGui::PopStyleColor();
        }

        ImGui::Separator();
        std::string code = state.sketch.code;
        ImGui::InputTextMultiline("##code", &code, ImVec2(-FLT_MIN, -FLT_MIN), ImGuiInputTextFlags_ReadOnly);
    }
    ImGui::End();

    if (ImGui::Begin("Build log")) {
        const std::string step = state.toolchain.currentStep();
        switch (state.toolchain.state()) {
            case TaskState::Running:
                ImGui::TextColored(ImVec4(0.42f, 0.72f, 0.95f, 1.0f), "%s...", step.c_str());
                break;
            case TaskState::Success:
                ImGui::TextColored(ImVec4(0.45f, 0.83f, 0.55f, 1.0f), "%s", step.c_str());
                break;
            case TaskState::Failed:
                ImGui::TextColored(ImVec4(0.92f, 0.42f, 0.42f, 1.0f), "%s", step.c_str());
                break;
            case TaskState::Idle:
                ImGui::TextDisabled("Idle");
                break;
        }
        ImGui::SameLine();
        if (ImGui::SmallButton("Clear log")) state.toolchain.clearLog();

        if (ImGui::BeginChild("build-log", ImVec2(0.0f, 0.0f), true, ImGuiWindowFlags_HorizontalScrollbar)) {
            const std::vector<std::string> lines = state.toolchain.log();
            ImGuiListClipper clipper;
            clipper.Begin(static_cast<int>(lines.size()));
            while (clipper.Step()) {
                for (int i = clipper.DisplayStart; i < clipper.DisplayEnd; ++i) {
                    ImGui::TextUnformatted(lines[static_cast<size_t>(i)].c_str());
                }
            }
            clipper.End();
            if (state.toolchain.busy() && ImGui::GetScrollY() >= ImGui::GetScrollMaxY() - 1.0f) {
                ImGui::SetScrollHereY(1.0f);
            }
        }
        ImGui::EndChild();
    }
    ImGui::End();
}

}  // namespace electro::ui
