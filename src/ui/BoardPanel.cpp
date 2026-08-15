#include "ui/Panels.h"

#include <string>
#include <vector>

#include <imgui.h>
#include <imgui_stdlib.h>

#include "core/Boards.h"

namespace electro::ui {
namespace {

const char* confidenceLabel(DetectionConfidence confidence) {
    switch (confidence) {
        case DetectionConfidence::ChipProbe: return "chip probe";
        case DetectionConfidence::UsbDescriptor: return "usb id";
        case DetectionConfidence::Unknown: return "unknown";
    }
    return "";
}

void drawDetectionSection(AppState& state) {
    ImGui::TextUnformatted("Connected boards");
    ImGui::SameLine();
    if (ImGui::SmallButton("Rescan")) state.detector.refreshNow();
    ImGui::SameLine();
    if (ImGui::Checkbox("Auto assign", &state.autoAssignBoard) && state.autoAssignBoard) {
        state.syncDetectedBoard();
    }

    const std::vector<DetectedBoard> detected = state.detector.boards();
    if (detected.empty()) {
        ImGui::TextDisabled("No serial device found. Plug in an ESP32 over USB.");
    }

    if (ImGui::BeginTable("detected", 4,
                          ImGuiTableFlags_RowBg | ImGuiTableFlags_BordersInnerH | ImGuiTableFlags_SizingStretchProp)) {
        ImGui::TableSetupColumn("Port", ImGuiTableColumnFlags_WidthStretch, 0.30f);
        ImGui::TableSetupColumn("Device", ImGuiTableColumnFlags_WidthStretch, 0.40f);
        ImGui::TableSetupColumn("Source", ImGuiTableColumnFlags_WidthStretch, 0.15f);
        ImGui::TableSetupColumn("", ImGuiTableColumnFlags_WidthStretch, 0.15f);
        ImGui::TableHeadersRow();

        for (const auto& board : detected) {
            ImGui::TableNextRow();
            ImGui::PushID(board.port.path.c_str());

            ImGui::TableNextColumn();
            const bool active = board.port.path == state.project.board.port;
            if (ImGui::Selectable(board.port.path.c_str(), active, ImGuiSelectableFlags_SpanAllColumns)) {
                state.assignBoard(board);
            }

            ImGui::TableNextColumn();
            ImGui::TextUnformatted(board.boardId.empty() ? board.bridge.c_str()
                                                         : boardById(board.boardId).chip.c_str());
            if (!board.bridge.empty() && !board.boardId.empty() && ImGui::IsItemHovered()) {
                ImGui::SetTooltip("%s", board.bridge.c_str());
            }

            ImGui::TableNextColumn();
            ImGui::TextDisabled("%s", confidenceLabel(board.confidence));

            ImGui::TableNextColumn();
            if (ImGui::SmallButton("Identify")) {
                std::string chip;
                std::string log;
                if (state.detector.probeChip(board.port.path, chip, log)) {
                    state.setStatus("Detected " + chip + " on " + board.port.path);
                    state.syncDetectedBoard();
                } else {
                    state.setStatus("Chip probe failed on " + board.port.path, true, log);
                }
            }
            if (ImGui::IsItemHovered()) {
                ImGui::SetTooltip("Runs esptool to read the chip id. Resets the board.");
            }

            ImGui::PopID();
        }
        ImGui::EndTable();
    }
}

void drawBoardSettings(AppState& state) {
    BoardConfig& config = state.project.board;
    const BoardDefinition& definition = boardById(config.boardId);

    ImGui::PushItemWidth(-160.0f);

    if (ImGui::BeginCombo("Target chip", definition.name.c_str())) {
        for (const auto& board : boards()) {
            if (ImGui::Selectable(board.name.c_str(), board.id == config.boardId)) {
                config.boardId = board.id;
                config.uploadSpeed = board.defaultUploadSpeed;
                config.cpuFrequency = board.cpuFrequencies.back();
                config.flashSize = board.flashSizes.front();
                config.pruneUnavailablePins();
                state.markDirty();
            }
        }
        ImGui::EndCombo();
    }

    std::string port = config.port;
    if (ImGui::InputText("Serial port", &port)) {
        config.port = port;
        config.autoAssigned = false;
        state.markDirty();
    }

    const std::string cpuLabel = std::to_string(config.cpuFrequency) + " MHz";
    if (ImGui::BeginCombo("CPU frequency", cpuLabel.c_str())) {
        for (int frequency : definition.cpuFrequencies) {
            const std::string label = std::to_string(frequency) + " MHz";
            if (ImGui::Selectable(label.c_str(), frequency == config.cpuFrequency)) {
                config.cpuFrequency = frequency;
                state.markDirty();
            }
        }
        ImGui::EndCombo();
    }

    if (ImGui::BeginCombo("Flash size", config.flashSize.c_str())) {
        for (const auto& size : definition.flashSizes) {
            if (ImGui::Selectable(size.c_str(), size == config.flashSize)) {
                config.flashSize = size;
                state.markDirty();
            }
        }
        ImGui::EndCombo();
    }

    const std::string uploadLabel = std::to_string(config.uploadSpeed) + " baud";
    if (ImGui::BeginCombo("Upload speed", uploadLabel.c_str())) {
        for (int speed : definition.uploadSpeeds) {
            const std::string label = std::to_string(speed) + " baud";
            if (ImGui::Selectable(label.c_str(), speed == config.uploadSpeed)) {
                config.uploadSpeed = speed;
                state.markDirty();
            }
        }
        ImGui::EndCombo();
    }

    static const int kMonitorBauds[] = {9600, 19200, 38400, 57600, 115200, 230400, 460800, 921600};
    const std::string monitorLabel = std::to_string(config.serialBaud) + " baud";
    if (ImGui::BeginCombo("Monitor baud", monitorLabel.c_str())) {
        for (int speed : kMonitorBauds) {
            const std::string label = std::to_string(speed) + " baud";
            if (ImGui::Selectable(label.c_str(), speed == config.serialBaud)) {
                config.serialBaud = speed;
                state.markDirty();
            }
        }
        ImGui::EndCombo();
    }

    ImGui::PopItemWidth();
}

void drawPinTable(AppState& state) {
    BoardConfig& config = state.project.board;
    const BoardDefinition& definition = boardById(config.boardId);

    static bool onlyConfigured = false;
    ImGui::Checkbox("Show only configured pins", &onlyConfigured);

    const ImGuiTableFlags flags = ImGuiTableFlags_RowBg | ImGuiTableFlags_Borders | ImGuiTableFlags_ScrollY |
                                  ImGuiTableFlags_SizingStretchProp;
    if (!ImGui::BeginTable("pins", 5, flags, ImVec2(0.0f, 260.0f))) return;

    ImGui::TableSetupScrollFreeze(0, 1);
    ImGui::TableSetupColumn("GPIO", ImGuiTableColumnFlags_WidthStretch, 0.12f);
    ImGui::TableSetupColumn("Mode", ImGuiTableColumnFlags_WidthStretch, 0.26f);
    ImGui::TableSetupColumn("Label", ImGuiTableColumnFlags_WidthStretch, 0.24f);
    ImGui::TableSetupColumn("Options", ImGuiTableColumnFlags_WidthStretch, 0.24f);
    ImGui::TableSetupColumn("Capabilities", ImGuiTableColumnFlags_WidthStretch, 0.14f);
    ImGui::TableHeadersRow();

    for (const auto& pin : definition.pins) {
        PinConfig* existing = config.findPin(pin.gpio);
        const PinMode mode = existing ? existing->mode : PinMode::Unused;
        if (onlyConfigured && mode == PinMode::Unused) continue;

        ImGui::TableNextRow();
        ImGui::PushID(pin.gpio);

        ImGui::TableNextColumn();
        ImGui::Text("%d", pin.gpio);
        if (!pin.note.empty() && ImGui::IsItemHovered()) ImGui::SetTooltip("%s", pin.note.c_str());

        ImGui::TableNextColumn();
        ImGui::SetNextItemWidth(-FLT_MIN);
        if (ImGui::BeginCombo("##mode", pinModeName(mode))) {
            for (PinMode candidate : allPinModes()) {
                const bool needsAdc = candidate == PinMode::AnalogInput;
                const bool needsPwm = candidate == PinMode::Pwm;
                const bool isOutput = candidate == PinMode::Output || candidate == PinMode::Pwm;
                bool allowed = true;
                if (needsAdc && !pin.has(PinCapability::Adc)) allowed = false;
                if (needsPwm && !pin.has(PinCapability::Pwm)) allowed = false;
                if (isOutput && pin.has(PinCapability::InputOnly)) allowed = false;
                if (ImGui::Selectable(pinModeName(candidate), candidate == mode, allowed ? 0
                                                                                         : ImGuiSelectableFlags_Disabled)) {
                    config.pinFor(pin.gpio).mode = candidate;
                    state.markDirty();
                }
            }
            ImGui::EndCombo();
        }

        ImGui::TableNextColumn();
        std::string label = existing ? existing->label : std::string();
        ImGui::SetNextItemWidth(-FLT_MIN);
        if (ImGui::InputText("##label", &label)) {
            config.pinFor(pin.gpio).label = label;
            state.markDirty();
        }

        ImGui::TableNextColumn();
        if (mode == PinMode::Pwm && existing != nullptr) {
            ImGui::SetNextItemWidth(70.0f);
            if (ImGui::DragInt("Hz", &existing->pwmFrequency, 50.0f, 1, 40000)) state.markDirty();
            ImGui::SameLine();
            ImGui::SetNextItemWidth(60.0f);
            if (ImGui::DragInt("bits", &existing->pwmResolution, 0.1f, 1, 16)) state.markDirty();
        } else if (mode == PinMode::Output && existing != nullptr) {
            bool high = existing->initialHigh;
            if (ImGui::Checkbox("start HIGH", &high)) {
                existing->initialHigh = high;
                state.markDirty();
            }
        } else {
            ImGui::TextDisabled("-");
        }

        ImGui::TableNextColumn();
        std::string capabilities;
        for (auto capability : pin.capabilities) {
            if (capability == PinCapability::Digital) continue;
            if (!capabilities.empty()) capabilities += " ";
            capabilities += capabilityName(capability);
        }
        ImGui::TextDisabled("%s", capabilities.c_str());

        ImGui::PopID();
    }
    ImGui::EndTable();
}

}  // namespace

void drawBoardPanel(AppState& state) {
    if (!ImGui::Begin("Board")) {
        ImGui::End();
        return;
    }

    drawDetectionSection(state);
    ImGui::Separator();
    drawBoardSettings(state);
    ImGui::Separator();
    ImGui::TextUnformatted("GPIO configuration");
    drawPinTable(state);

    ImGui::End();
}

}  // namespace electro::ui
