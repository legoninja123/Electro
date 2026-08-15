#include "ui/Panels.h"

#include <string>
#include <vector>

#include <imgui.h>
#include <imgui_stdlib.h>

namespace electro::ui {

void drawSerialMonitorPanel(AppState& state) {
    if (!ImGui::Begin("Serial monitor")) {
        ImGui::End();
        return;
    }

    const bool connected = state.monitor.isConnected();
    if (ImGui::Button(connected ? "Disconnect" : "Connect")) state.toggleSerialMonitor();
    ImGui::SameLine();
    ImGui::TextDisabled("%s @ %d baud",
                        state.project.board.port.empty() ? "no port" : state.project.board.port.c_str(),
                        state.project.board.serialBaud);
    ImGui::SameLine();
    if (ImGui::Button("Clear")) state.monitor.clear();
    ImGui::SameLine();
    ImGui::Checkbox("Auto scroll", &state.serialAutoScroll);

    const std::string error = state.monitor.lastError();
    if (!error.empty()) {
        ImGui::PushStyleColor(ImGuiCol_Text, ImVec4(0.90f, 0.45f, 0.45f, 1.0f));
        ImGui::TextWrapped("%s", error.c_str());
        ImGui::PopStyleColor();
    }

    const float inputHeight = ImGui::GetFrameHeightWithSpacing() + ImGui::GetStyle().ItemSpacing.y;
    if (ImGui::BeginChild("serial-output", ImVec2(0.0f, -inputHeight), true,
                          ImGuiWindowFlags_HorizontalScrollbar)) {
        ImGui::PushFont(nullptr);
        const std::vector<std::string> lines = state.monitor.lines();
        ImGuiListClipper clipper;
        clipper.Begin(static_cast<int>(lines.size()));
        while (clipper.Step()) {
            for (int i = clipper.DisplayStart; i < clipper.DisplayEnd; ++i) {
                const std::string& line = lines[static_cast<size_t>(i)];
                if (!line.empty() && line[0] == '>') {
                    ImGui::PushStyleColor(ImGuiCol_Text, ImVec4(0.50f, 0.75f, 1.00f, 1.0f));
                    ImGui::TextUnformatted(line.c_str());
                    ImGui::PopStyleColor();
                } else if (line.rfind("---", 0) == 0) {
                    ImGui::TextDisabled("%s", line.c_str());
                } else {
                    ImGui::TextUnformatted(line.c_str());
                }
            }
        }
        clipper.End();
        ImGui::PopFont();
        if (state.serialAutoScroll && ImGui::GetScrollY() >= ImGui::GetScrollMaxY() - 1.0f) {
            ImGui::SetScrollHereY(1.0f);
        }
    }
    ImGui::EndChild();

    ImGui::PushItemWidth(-190.0f);
    const bool submitted =
        ImGui::InputText("##serial-input", &state.serialInput, ImGuiInputTextFlags_EnterReturnsTrue);
    ImGui::PopItemWidth();
    ImGui::SameLine();
    const bool sendClicked = ImGui::Button("Send");
    ImGui::SameLine();
    ImGui::Checkbox("CR/LF", &state.serialAppendNewline);

    if ((submitted || sendClicked) && !state.serialInput.empty()) {
        state.monitor.send(state.serialInput, state.serialAppendNewline);
        state.serialInput.clear();
        ImGui::SetKeyboardFocusHere(-1);
    }

    ImGui::End();
}

}  // namespace electro::ui
