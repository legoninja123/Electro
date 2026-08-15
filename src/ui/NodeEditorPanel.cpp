#include "ui/Panels.h"

#include <algorithm>
#include <cmath>
#include <string>
#include <unordered_set>

#include <imgui.h>
#include <imgui_internal.h>
#include <imgui_node_editor.h>

#include "core/Boards.h"
#include "core/NodeCatalog.h"

namespace ed = ax::NodeEditor;

namespace electro::ui {
namespace {

ImU32 categoryColor(const std::string& category) {
    if (category == "Events") return IM_COL32(214, 92, 92, 255);
    if (category == "GPIO") return IM_COL32(72, 150, 214, 255);
    if (category == "Logic") return IM_COL32(153, 106, 208, 255);
    if (category == "Math") return IM_COL32(74, 172, 130, 255);
    if (category == "Time") return IM_COL32(206, 154, 66, 255);
    if (category == "Serial") return IM_COL32(90, 165, 168, 255);
    if (category == "Variables") return IM_COL32(180, 118, 84, 255);
    return IM_COL32(120, 126, 140, 255);
}

ImU32 portColor(PortKind kind) {
    switch (kind) {
        case PortKind::Exec: return IM_COL32(236, 240, 245, 255);
        case PortKind::Number: return IM_COL32(120, 200, 140, 255);
        case PortKind::Boolean: return IM_COL32(215, 110, 110, 255);
        case PortKind::String: return IM_COL32(205, 170, 105, 255);
    }
    return IM_COL32(200, 200, 200, 255);
}

void drawPortIcon(PortKind kind, bool filled) {
    const float size = ImGui::GetTextLineHeight() * 0.75f;
    ImDrawList* drawList = ImGui::GetWindowDrawList();
    const ImVec2 cursor = ImGui::GetCursorScreenPos();
    const ImVec2 center = ImVec2(cursor.x + size * 0.5f, cursor.y + ImGui::GetTextLineHeight() * 0.5f);
    const ImU32 color = portColor(kind);

    if (kind == PortKind::Exec) {
        const ImVec2 a = ImVec2(center.x - size * 0.45f, center.y - size * 0.55f);
        const ImVec2 b = ImVec2(center.x + size * 0.55f, center.y);
        const ImVec2 c = ImVec2(center.x - size * 0.45f, center.y + size * 0.55f);
        if (filled) {
            drawList->AddTriangleFilled(a, b, c, color);
        } else {
            drawList->AddTriangle(a, b, c, color, 1.6f);
        }
    } else {
        if (filled) {
            drawList->AddCircleFilled(center, size * 0.5f, color, 12);
        } else {
            drawList->AddCircle(center, size * 0.5f, color, 12, 1.6f);
        }
    }
    ImGui::Dummy(ImVec2(size, ImGui::GetTextLineHeight()));
}

std::string paramSummary(const Node& node, const NodeSpec& spec) {
    std::string summary;
    for (const auto& param : spec.params) {
        if (param.type == ParamType::Code) continue;
        std::string value;
        switch (param.type) {
            case ParamType::Number:
                value = std::to_string(static_cast<long long>(std::llround(node.numberParam(param.id))));
                break;
            case ParamType::Pin:
                value = "GPIO " + std::to_string(static_cast<int>(node.numberParam(param.id)));
                break;
            case ParamType::Boolean:
                value = node.boolParam(param.id) ? "on" : "off";
                break;
            default:
                value = node.textParam(param.id);
                break;
        }
        if (value.empty()) continue;
        if (!summary.empty()) summary += "   ";
        summary += param.label + ": " + value;
    }
    return summary;
}

void drawBoardNode(AppState& state) {
    const BoardDefinition& definition = boardById(state.project.board.boardId);
    const ImU32 headerColor = IM_COL32(52, 122, 196, 255);

    ed::BeginNode(ed::NodeId(kBoardNodeId));
    ImGui::PushID(kBoardNodeId);

    ImGui::BeginGroup();
    ImGui::TextUnformatted("MASTER");
    ImGui::SameLine();
    ImGui::TextUnformatted(definition.name.c_str());
    ImGui::EndGroup();
    const ImVec2 headerMin = ImGui::GetItemRectMin();
    const ImVec2 headerMax = ImGui::GetItemRectMax();

    ImGui::Dummy(ImVec2(240.0f, 2.0f));
    ImGui::Separator();

    const std::string port = state.project.board.port.empty() ? "no board connected" : state.project.board.port;
    ImGui::Text("Port: %s", port.c_str());
    ImGui::Text("Chip: %s @ %d MHz", definition.chip.c_str(), state.project.board.cpuFrequency);
    ImGui::Text("Flash: %s   Upload: %d baud", state.project.board.flashSize.c_str(),
                state.project.board.uploadSpeed);
    ImGui::Text("Serial monitor: %d baud", state.project.board.serialBaud);

    int configured = 0;
    for (const auto& pin : state.project.board.pins) {
        if (pin.mode != PinMode::Unused) ++configured;
    }
    ImGui::Text("Configured GPIOs: %d", configured);
    for (const auto& pin : state.project.board.pins) {
        if (pin.mode == PinMode::Unused) continue;
        ImGui::BulletText("GPIO %d - %s%s%s", pin.gpio, pinModeName(pin.mode), pin.label.empty() ? "" : " - ",
                          pin.label.c_str());
    }

    ImGui::PopID();
    ed::EndNode();

    ImDrawList* drawList = ImGui::GetWindowDrawList();
    drawList->AddRectFilled(ImVec2(headerMin.x - 8.0f, headerMin.y - 6.0f),
                            ImVec2(headerMax.x + 8.0f, headerMax.y + 4.0f), headerColor, 4.0f);
    drawList->AddText(headerMin, IM_COL32_WHITE, "MASTER");
}

void drawGraphNode(AppState& state, Node& node, const NodeSpec& spec) {
    ed::BeginNode(ed::NodeId(node.id));
    ImGui::PushID(node.id);

    ImGui::BeginGroup();
    ImGui::TextUnformatted(spec.label.c_str());
    ImGui::EndGroup();
    const ImVec2 headerMin = ImGui::GetItemRectMin();
    const ImVec2 headerMax = ImGui::GetItemRectMax();

    ImGui::Dummy(ImVec2(150.0f, 2.0f));

    const size_t rows = std::max(spec.inputs.size(), spec.outputs.size());
    for (size_t row = 0; row < rows; ++row) {
        ImGui::BeginGroup();
        if (row < spec.inputs.size()) {
            const PortSpec& input = spec.inputs[row];
            const bool connected = state.project.linkIntoInput(node.id, input.id) != nullptr;
            ed::BeginPin(ed::PinId(makePinId(node.id, true, static_cast<int>(row))), ed::PinKind::Input);
            drawPortIcon(input.kind, connected);
            ImGui::SameLine();
            ImGui::TextUnformatted(input.label.empty() ? "" : input.label.c_str());
            ed::EndPin();
        } else {
            ImGui::Dummy(ImVec2(60.0f, ImGui::GetTextLineHeight()));
        }
        ImGui::EndGroup();

        if (row < spec.outputs.size()) {
            ImGui::SameLine();
            const PortSpec& output = spec.outputs[row];
            const bool connected = state.project.linkFromOutput(node.id, output.id) != nullptr;
            const float labelWidth = ImGui::CalcTextSize(output.label.c_str()).x + 30.0f;
            const float offset = std::max(90.0f, 160.0f - labelWidth);
            ImGui::Dummy(ImVec2(offset, 1.0f));
            ImGui::SameLine();
            ed::BeginPin(ed::PinId(makePinId(node.id, false, static_cast<int>(row))), ed::PinKind::Output);
            ImGui::TextUnformatted(output.label.empty() ? "" : output.label.c_str());
            ImGui::SameLine();
            drawPortIcon(output.kind, connected);
            ed::EndPin();
        }
    }

    const std::string summary = paramSummary(node, spec);
    if (!summary.empty()) {
        ImGui::PushStyleColor(ImGuiCol_Text, ImVec4(0.62f, 0.67f, 0.75f, 1.0f));
        ImGui::TextUnformatted(summary.c_str());
        ImGui::PopStyleColor();
    }

    ImGui::PopID();
    ed::EndNode();

    ImDrawList* drawList = ImGui::GetWindowDrawList();
    drawList->AddRectFilled(ImVec2(headerMin.x - 8.0f, headerMin.y - 6.0f),
                            ImVec2(headerMax.x + 200.0f, headerMax.y + 4.0f), categoryColor(spec.category), 4.0f);
    drawList->AddText(headerMin, IM_COL32_WHITE, spec.label.c_str());
}

bool resolvePin(const Project& project, ed::PinId pinId, int& nodeId, bool& input, std::string& portId) {
    int portIndex = 0;
    if (!decodePinId(static_cast<int>(pinId.Get()), nodeId, input, portIndex)) return false;
    const Node* node = project.findNode(nodeId);
    if (node == nullptr) return false;
    const NodeSpec* spec = nodeSpec(node->type);
    if (spec == nullptr) return false;
    const auto& ports = input ? spec->inputs : spec->outputs;
    if (portIndex < 0 || portIndex >= static_cast<int>(ports.size())) return false;
    portId = ports[static_cast<size_t>(portIndex)].id;
    return true;
}

void handleLinkCreation(AppState& state) {
    if (!ed::BeginCreate()) {
        ed::EndCreate();
        return;
    }
    ed::PinId startPin;
    ed::PinId endPin;
    if (ed::QueryNewLink(&startPin, &endPin) && startPin && endPin) {
        int startNode = 0;
        int endNode = 0;
        bool startIsInput = false;
        bool endIsInput = false;
        std::string startPort;
        std::string endPort;
        const bool resolved = resolvePin(state.project, startPin, startNode, startIsInput, startPort) &&
                              resolvePin(state.project, endPin, endNode, endIsInput, endPort);

        if (!resolved || startIsInput == endIsInput) {
            ed::RejectNewItem(ImColor(220, 80, 80), 2.0f);
        } else {
            if (startIsInput) {
                std::swap(startNode, endNode);
                std::swap(startPort, endPort);
            }
            const std::string problem = state.project.validateLink(startNode, startPort, endNode, endPort);
            if (!problem.empty()) {
                ed::RejectNewItem(ImColor(220, 80, 80), 2.0f);
                ImGui::SetTooltip("%s", problem.c_str());
            } else if (ed::AcceptNewItem(ImColor(120, 200, 140), 3.0f)) {
                state.project.addLink(startNode, startPort, endNode, endPort);
                state.markDirty();
            }
        }
    }
    ed::EndCreate();
}

void handleDeletion(AppState& state) {
    if (!ed::BeginDelete()) {
        ed::EndDelete();
        return;
    }
    ed::LinkId linkId;
    while (ed::QueryDeletedLink(&linkId)) {
        if (ed::AcceptDeletedItem()) {
            state.project.removeLink(static_cast<int>(linkId.Get()));
            state.markDirty();
        }
    }
    ed::NodeId nodeId;
    while (ed::QueryDeletedNode(&nodeId)) {
        const int id = static_cast<int>(nodeId.Get());
        if (id == kBoardNodeId) {
            ed::RejectDeletedItem();
            continue;
        }
        if (ed::AcceptDeletedItem()) {
            state.project.removeNode(id);
            if (state.selectedNode == id) state.selectedNode = kBoardNodeId;
            state.markDirty();
        }
    }
    ed::EndDelete();
}

void drawPalettePopup(AppState& state, const ImVec2& canvasPosition) {
    if (!ImGui::BeginPopup("AddNodePopup")) return;
    ImGui::TextUnformatted("Add node");
    ImGui::Separator();
    for (const auto& category : nodeCategories()) {
        if (!ImGui::BeginMenu(category.c_str())) continue;
        for (const auto& spec : nodeSpecs()) {
            if (spec.category != category) continue;
            const bool blocked = spec.singleton && state.project.hasNodeOfType(spec.type);
            if (ImGui::MenuItem(spec.label.c_str(), nullptr, false, !blocked)) {
                Node& node = state.project.addNode(spec.type, canvasPosition.x, canvasPosition.y);
                ed::SetNodePosition(ed::NodeId(node.id), ImVec2(node.x, node.y));
                state.selectedNode = node.id;
                state.markDirty();
            }
            if (ImGui::IsItemHovered()) ImGui::SetTooltip("%s", spec.description.c_str());
        }
        ImGui::EndMenu();
    }
    ImGui::EndPopup();
}

}  // namespace

void drawNodeEditorPanel(AppState& state) {
    static std::unordered_set<int> placedNodes;
    static ImVec2 pendingPalettePosition(0.0f, 0.0f);

    if (ImGui::Begin("Graph")) {
        ed::SetCurrentEditor(state.editor);
        ed::Begin("ElectroCanvas", ImVec2(0.0f, 0.0f));

        if (placedNodes.find(kBoardNodeId) == placedNodes.end()) {
            ed::SetNodePosition(ed::NodeId(kBoardNodeId), ImVec2(state.project.boardNodeX, state.project.boardNodeY));
            placedNodes.insert(kBoardNodeId);
        }
        drawBoardNode(state);

        for (auto& node : state.project.nodes) {
            const NodeSpec* spec = nodeSpec(node.type);
            if (spec == nullptr) continue;
            if (placedNodes.find(node.id) == placedNodes.end()) {
                ed::SetNodePosition(ed::NodeId(node.id), ImVec2(node.x, node.y));
                placedNodes.insert(node.id);
            }
            drawGraphNode(state, node, *spec);
        }

        for (const auto& link : state.project.links) {
            const Node* source = state.project.findNode(link.sourceNode);
            const Node* target = state.project.findNode(link.targetNode);
            if (source == nullptr || target == nullptr) continue;
            const NodeSpec* sourceSpec = nodeSpec(source->type);
            const NodeSpec* targetSpec = nodeSpec(target->type);
            if (sourceSpec == nullptr || targetSpec == nullptr) continue;
            const int outIndex = sourceSpec->outputIndex(link.sourcePort);
            const int inIndex = targetSpec->inputIndex(link.targetPort);
            if (outIndex < 0 || inIndex < 0) continue;
            const PortKind kind = sourceSpec->outputs[static_cast<size_t>(outIndex)].kind;
            ed::Link(ed::LinkId(link.id), ed::PinId(makePinId(link.sourceNode, false, outIndex)),
                     ed::PinId(makePinId(link.targetNode, true, inIndex)), ImColor(portColor(kind)),
                     kind == PortKind::Exec ? 2.5f : 1.8f);
        }

        handleLinkCreation(state);
        handleDeletion(state);

        ed::Suspend();
        if (ed::ShowBackgroundContextMenu()) {
            pendingPalettePosition = ed::ScreenToCanvas(ImGui::GetMousePos());
            ImGui::OpenPopup("AddNodePopup");
        }
        drawPalettePopup(state, pendingPalettePosition);
        ed::Resume();

        // Keep the project in sync with node positions and the current selection.
        const ImVec2 boardPosition = ed::GetNodePosition(ed::NodeId(kBoardNodeId));
        state.project.boardNodeX = boardPosition.x;
        state.project.boardNodeY = boardPosition.y;
        for (auto& node : state.project.nodes) {
            const ImVec2 position = ed::GetNodePosition(ed::NodeId(node.id));
            if (std::fabs(position.x - node.x) > 0.5f || std::fabs(position.y - node.y) > 0.5f) {
                node.x = position.x;
                node.y = position.y;
                state.dirty = true;
            }
        }

        if (ed::GetSelectedObjectCount() > 0) {
            ed::NodeId selected;
            if (ed::GetSelectedNodes(&selected, 1) == 1) state.selectedNode = static_cast<int>(selected.Get());
        }

        ed::End();
        ed::SetCurrentEditor(nullptr);
    }
    ImGui::End();

    // Nodes deleted elsewhere must be re-placed if they come back (undo, project load).
    if (placedNodes.size() > state.project.nodes.size() + 1) {
        placedNodes.clear();
    }
}

}  // namespace electro::ui
