#include "ui/Panels.h"

#include <algorithm>
#include <cmath>
#include <string>
#include <vector>

#include <imgui.h>
#include <imgui_stdlib.h>

#include "core/Boards.h"
#include "core/NodeCatalog.h"

namespace electro::ui {
namespace {

/// A parameter is only editable when no link drives the matching input port.
bool drivenByLink(const Project& project, const Node& node, const NodeSpec& spec, const std::string& paramId) {
    if (spec.findInput(paramId) == nullptr) return false;
    return project.linkIntoInput(node.id, paramId) != nullptr;
}

void drawPinCombo(AppState& state, Node& node, const ParamSpec& param) {
    const BoardDefinition& definition = boardById(state.project.board.boardId);
    const int current = static_cast<int>(node.numberParam(param.id, param.numberDefault));
    std::string preview = "GPIO " + std::to_string(current);
    if (const PinConfig* config = state.project.board.findPin(current)) {
        preview += std::string(" (") + pinModeName(config->mode) + ")";
    }

    if (ImGui::BeginCombo(param.label.c_str(), preview.c_str())) {
        for (const auto& pin : definition.pins) {
            std::string label = "GPIO " + std::to_string(pin.gpio);
            if (const PinConfig* config = state.project.board.findPin(pin.gpio)) {
                if (config->mode != PinMode::Unused) {
                    label += std::string("  -  ") + pinModeName(config->mode);
                    if (!config->label.empty()) label += " (" + config->label + ")";
                }
            }
            if (pin.has(PinCapability::InputOnly)) label += "  [input only]";
            if (ImGui::Selectable(label.c_str(), pin.gpio == current)) {
                node.params[param.id].number = pin.gpio;
                state.markDirty();
            }
        }
        ImGui::EndCombo();
    }
}

void drawParam(AppState& state, Node& node, const NodeSpec& spec, const ParamSpec& param) {
    ImGui::PushID(param.id.c_str());
    const bool linked = drivenByLink(state.project, node, spec, param.id);
    if (linked) ImGui::BeginDisabled();

    switch (param.type) {
        case ParamType::Pin:
            drawPinCombo(state, node, param);
            break;
        case ParamType::Number: {
            float value = static_cast<float>(node.numberParam(param.id, param.numberDefault));
            const float speed = std::max(1.0f, std::fabs(value) * 0.02f);
            if (ImGui::DragFloat(param.label.c_str(), &value, speed, static_cast<float>(param.minValue),
                                 param.maxValue > param.minValue ? static_cast<float>(param.maxValue) : 0.0f,
                                 "%.0f")) {
                node.params[param.id].number = value;
                state.markDirty();
            }
            break;
        }
        case ParamType::Boolean: {
            bool value = node.boolParam(param.id, param.boolDefault);
            if (ImGui::Checkbox(param.label.c_str(), &value)) {
                node.params[param.id].boolean = value;
                state.markDirty();
            }
            break;
        }
        case ParamType::Select: {
            const std::string current = node.textParam(param.id, param.textDefault);
            if (ImGui::BeginCombo(param.label.c_str(), current.c_str())) {
                for (const auto& option : param.options) {
                    if (ImGui::Selectable(option.c_str(), option == current)) {
                        node.params[param.id].text = option;
                        state.markDirty();
                    }
                }
                ImGui::EndCombo();
            }
            break;
        }
        case ParamType::Code: {
            std::string value = node.textParam(param.id, param.textDefault);
            ImGui::TextUnformatted(param.label.c_str());
            if (ImGui::InputTextMultiline("##code", &value, ImVec2(-FLT_MIN, 120.0f))) {
                node.params[param.id].text = value;
                state.markDirty();
            }
            break;
        }
        case ParamType::Text: {
            std::string value = node.textParam(param.id, param.textDefault);
            if (ImGui::InputText(param.label.c_str(), &value)) {
                node.params[param.id].text = value;
                state.markDirty();
            }
            break;
        }
    }

    if (linked) {
        ImGui::EndDisabled();
        ImGui::SameLine();
        ImGui::TextDisabled("(driven by link)");
    }
    ImGui::PopID();
}

}  // namespace

void drawInspectorPanel(AppState& state) {
    if (!ImGui::Begin("Inspector")) {
        ImGui::End();
        return;
    }

    if (state.selectedNode == kBoardNodeId) {
        ImGui::TextWrapped("The master node holds the target chip and its GPIO configuration.");
        ImGui::Spacing();
        ImGui::TextDisabled("Edit it in the Board panel.");
        ImGui::End();
        return;
    }

    Node* node = state.project.findNode(state.selectedNode);
    if (node == nullptr) {
        ImGui::TextDisabled("Select a node to edit its parameters.");
        ImGui::End();
        return;
    }
    const NodeSpec* spec = nodeSpec(node->type);
    if (spec == nullptr) {
        ImGui::TextDisabled("Unknown node type '%s'.", node->type.c_str());
        ImGui::End();
        return;
    }

    ImGui::TextUnformatted(spec->label.c_str());
    ImGui::SameLine();
    ImGui::TextDisabled("#%d", node->id);
    ImGui::TextWrapped("%s", spec->description.c_str());
    ImGui::Separator();

    if (spec->params.empty()) {
        ImGui::TextDisabled("This node has no parameters.");
    } else {
        ImGui::PushItemWidth(-140.0f);
        for (const auto& param : spec->params) drawParam(state, *node, *spec, param);
        ImGui::PopItemWidth();
    }

    ImGui::Separator();
    if (ImGui::Button("Delete node")) {
        state.project.removeNode(node->id);
        state.selectedNode = kBoardNodeId;
        state.markDirty();
    }

    ImGui::End();
}

}  // namespace electro::ui
