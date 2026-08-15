#include "core/Graph.h"

#include <algorithm>
#include <fstream>
#include <sstream>

#include <nlohmann/json.hpp>

#include "core/Boards.h"
#include "core/NodeCatalog.h"

namespace electro {
namespace {

using json = nlohmann::json;

ParamValue defaultValue(const ParamSpec& spec) {
    ParamValue value;
    value.number = spec.numberDefault;
    value.text = spec.textDefault;
    value.boolean = spec.boolDefault;
    return value;
}

}  // namespace

const char* pinModeName(PinMode mode) {
    switch (mode) {
        case PinMode::Unused: return "unused";
        case PinMode::Output: return "output";
        case PinMode::Input: return "input";
        case PinMode::InputPullup: return "input_pullup";
        case PinMode::InputPulldown: return "input_pulldown";
        case PinMode::AnalogInput: return "analog_input";
        case PinMode::Pwm: return "pwm";
    }
    return "unused";
}

PinMode pinModeFromName(const std::string& name) {
    for (PinMode mode : allPinModes()) {
        if (name == pinModeName(mode)) return mode;
    }
    return PinMode::Unused;
}

const std::vector<PinMode>& allPinModes() {
    static const std::vector<PinMode> kModes = {PinMode::Unused,        PinMode::Output,      PinMode::Input,
                                                PinMode::InputPullup,   PinMode::InputPulldown,
                                                PinMode::AnalogInput,   PinMode::Pwm};
    return kModes;
}

PinConfig* BoardConfig::findPin(int gpio) {
    auto it = std::find_if(pins.begin(), pins.end(), [gpio](const PinConfig& p) { return p.gpio == gpio; });
    return it == pins.end() ? nullptr : &*it;
}

const PinConfig* BoardConfig::findPin(int gpio) const {
    return const_cast<BoardConfig*>(this)->findPin(gpio);
}

PinConfig& BoardConfig::pinFor(int gpio) {
    if (PinConfig* existing = findPin(gpio)) return *existing;
    PinConfig config;
    config.gpio = gpio;
    pins.push_back(config);
    std::sort(pins.begin(), pins.end(), [](const PinConfig& a, const PinConfig& b) { return a.gpio < b.gpio; });
    return *findPin(gpio);
}

void BoardConfig::pruneUnavailablePins() {
    const BoardDefinition& definition = boardById(boardId);
    pins.erase(std::remove_if(pins.begin(), pins.end(),
                              [&definition](const PinConfig& pin) { return definition.findPin(pin.gpio) == nullptr; }),
               pins.end());
}

double Node::numberParam(const std::string& id, double fallback) const {
    auto it = params.find(id);
    return it == params.end() ? fallback : it->second.number;
}

std::string Node::textParam(const std::string& id, const std::string& fallback) const {
    auto it = params.find(id);
    return it == params.end() ? fallback : it->second.text;
}

bool Node::boolParam(const std::string& id, bool fallback) const {
    auto it = params.find(id);
    return it == params.end() ? fallback : it->second.boolean;
}

Project::Project() { reset(); }

Node* Project::findNode(int id) {
    auto it = std::find_if(nodes.begin(), nodes.end(), [id](const Node& n) { return n.id == id; });
    return it == nodes.end() ? nullptr : &*it;
}

const Node* Project::findNode(int id) const { return const_cast<Project*>(this)->findNode(id); }

Node& Project::addNode(const std::string& type, float x, float y) {
    Node node;
    node.id = nextId();
    node.type = type;
    node.x = x;
    node.y = y;
    if (const NodeSpec* spec = nodeSpec(type)) {
        for (const auto& param : spec->params) node.params[param.id] = defaultValue(param);
    }
    nodes.push_back(std::move(node));
    return nodes.back();
}

void Project::removeNode(int id) {
    if (id == kBoardNodeId) return;
    nodes.erase(std::remove_if(nodes.begin(), nodes.end(), [id](const Node& n) { return n.id == id; }), nodes.end());
    links.erase(std::remove_if(links.begin(), links.end(),
                               [id](const Link& l) { return l.sourceNode == id || l.targetNode == id; }),
                links.end());
}

bool Project::hasNodeOfType(const std::string& type) const {
    return std::any_of(nodes.begin(), nodes.end(), [&type](const Node& n) { return n.type == type; });
}

Link* Project::findLink(int id) {
    auto it = std::find_if(links.begin(), links.end(), [id](const Link& l) { return l.id == id; });
    return it == links.end() ? nullptr : &*it;
}

std::string Project::validateLink(int sourceNode, const std::string& sourcePort, int targetNode,
                                  const std::string& targetPort) const {
    if (sourceNode == targetNode) return "A node cannot be linked to itself";
    const Node* from = findNode(sourceNode);
    const Node* to = findNode(targetNode);
    if (from == nullptr || to == nullptr) return "Unknown node";
    const NodeSpec* fromSpec = nodeSpec(from->type);
    const NodeSpec* toSpec = nodeSpec(to->type);
    if (fromSpec == nullptr || toSpec == nullptr) return "Unknown node type";
    const PortSpec* output = fromSpec->findOutput(sourcePort);
    const PortSpec* input = toSpec->findInput(targetPort);
    if (output == nullptr || input == nullptr) return "Unknown port";
    if (output->kind != input->kind) {
        return std::string("Cannot connect ") + portKindName(output->kind) + " to " + portKindName(input->kind);
    }
    return {};
}

Link* Project::addLink(int sourceNode, const std::string& sourcePort, int targetNode,
                       const std::string& targetPort) {
    if (!validateLink(sourceNode, sourcePort, targetNode, targetPort).empty()) return nullptr;

    // A data input accepts a single source, and an exec output triggers a single chain.
    links.erase(std::remove_if(links.begin(), links.end(),
                               [&](const Link& l) {
                                   return l.targetNode == targetNode && l.targetPort == targetPort;
                               }),
                links.end());
    const NodeSpec* fromSpec = nodeSpec(findNode(sourceNode)->type);
    if (fromSpec->findOutput(sourcePort)->kind == PortKind::Exec) {
        links.erase(std::remove_if(links.begin(), links.end(),
                                   [&](const Link& l) {
                                       return l.sourceNode == sourceNode && l.sourcePort == sourcePort;
                                   }),
                    links.end());
    }

    Link link;
    link.id = nextId();
    link.sourceNode = sourceNode;
    link.sourcePort = sourcePort;
    link.targetNode = targetNode;
    link.targetPort = targetPort;
    links.push_back(link);
    return &links.back();
}

void Project::removeLink(int id) {
    links.erase(std::remove_if(links.begin(), links.end(), [id](const Link& l) { return l.id == id; }), links.end());
}

const Link* Project::linkIntoInput(int nodeId, const std::string& portId) const {
    auto it = std::find_if(links.begin(), links.end(), [&](const Link& l) {
        return l.targetNode == nodeId && l.targetPort == portId;
    });
    return it == links.end() ? nullptr : &*it;
}

const Link* Project::linkFromOutput(int nodeId, const std::string& portId) const {
    auto it = std::find_if(links.begin(), links.end(), [&](const Link& l) {
        return l.sourceNode == nodeId && l.sourcePort == portId;
    });
    return it == links.end() ? nullptr : &*it;
}

void Project::reset() {
    nodes.clear();
    links.clear();
    nextId_ = kBoardNodeId + 1;
    board = BoardConfig{};
    boardNodeX = 40.0f;
    boardNodeY = 40.0f;

    Node& setup = addNode("onSetup", 420.0f, 60.0f);
    Node& loop = addNode("onLoop", 420.0f, 260.0f);
    (void)setup;
    (void)loop;
}

void Project::ensureIdAbove(int id) { nextId_ = std::max(nextId_, id + 1); }

std::string Project::toJson() const {
    json root;
    root["version"] = 1;

    json boardJson;
    boardJson["boardId"] = board.boardId;
    boardJson["cpuFrequency"] = board.cpuFrequency;
    boardJson["flashSize"] = board.flashSize;
    boardJson["uploadSpeed"] = board.uploadSpeed;
    boardJson["serialBaud"] = board.serialBaud;
    boardJson["port"] = board.port;
    boardJson["position"] = {{"x", boardNodeX}, {"y", boardNodeY}};
    boardJson["pins"] = json::array();
    for (const auto& pin : board.pins) {
        boardJson["pins"].push_back({{"gpio", pin.gpio},
                                     {"mode", pinModeName(pin.mode)},
                                     {"label", pin.label},
                                     {"pwmFrequency", pin.pwmFrequency},
                                     {"pwmResolution", pin.pwmResolution},
                                     {"initialHigh", pin.initialHigh}});
    }
    root["board"] = boardJson;

    root["nodes"] = json::array();
    for (const auto& node : nodes) {
        json params = json::object();
        for (const auto& [id, value] : node.params) {
            params[id] = {{"number", value.number}, {"text", value.text}, {"boolean", value.boolean}};
        }
        root["nodes"].push_back({{"id", node.id},
                                 {"type", node.type},
                                 {"position", {{"x", node.x}, {"y", node.y}}},
                                 {"params", params}});
    }

    root["links"] = json::array();
    for (const auto& link : links) {
        root["links"].push_back({{"id", link.id},
                                 {"sourceNode", link.sourceNode},
                                 {"sourcePort", link.sourcePort},
                                 {"targetNode", link.targetNode},
                                 {"targetPort", link.targetPort}});
    }
    return root.dump(2);
}

bool Project::loadFromJson(const std::string& text, std::string& error) {
    json root = json::parse(text, nullptr, false);
    if (root.is_discarded() || !root.is_object()) {
        error = "File is not valid Electro JSON";
        return false;
    }

    Project loaded;
    loaded.nodes.clear();
    loaded.links.clear();
    loaded.nextId_ = kBoardNodeId + 1;

    if (root.contains("board") && root["board"].is_object()) {
        const json& boardJson = root["board"];
        BoardConfig config;
        config.boardId = boardJson.value("boardId", std::string(kDefaultBoardId));
        config.cpuFrequency = boardJson.value("cpuFrequency", 240);
        config.flashSize = boardJson.value("flashSize", std::string("4MB"));
        config.uploadSpeed = boardJson.value("uploadSpeed", 921600);
        config.serialBaud = boardJson.value("serialBaud", 115200);
        config.port = boardJson.value("port", std::string());
        if (boardJson.contains("pins") && boardJson["pins"].is_array()) {
            for (const auto& pinJson : boardJson["pins"]) {
                PinConfig pin;
                pin.gpio = pinJson.value("gpio", 0);
                pin.mode = pinModeFromName(pinJson.value("mode", std::string("unused")));
                pin.label = pinJson.value("label", std::string());
                pin.pwmFrequency = pinJson.value("pwmFrequency", 5000);
                pin.pwmResolution = pinJson.value("pwmResolution", 8);
                pin.initialHigh = pinJson.value("initialHigh", false);
                config.pins.push_back(pin);
            }
        }
        loaded.board = config;
        if (boardJson.contains("position")) {
            loaded.boardNodeX = boardJson["position"].value("x", 40.0f);
            loaded.boardNodeY = boardJson["position"].value("y", 40.0f);
        }
    }

    if (root.contains("nodes") && root["nodes"].is_array()) {
        for (const auto& nodeJson : root["nodes"]) {
            Node node;
            node.id = nodeJson.value("id", 0);
            node.type = nodeJson.value("type", std::string());
            if (node.id <= kBoardNodeId || nodeSpec(node.type) == nullptr) continue;
            if (nodeJson.contains("position")) {
                node.x = nodeJson["position"].value("x", 0.0f);
                node.y = nodeJson["position"].value("y", 0.0f);
            }
            const NodeSpec* spec = nodeSpec(node.type);
            for (const auto& param : spec->params) node.params[param.id] = defaultValue(param);
            if (nodeJson.contains("params") && nodeJson["params"].is_object()) {
                for (const auto& [id, valueJson] : nodeJson["params"].items()) {
                    if (spec->findParam(id) == nullptr) continue;
                    ParamValue value;
                    value.number = valueJson.value("number", 0.0);
                    value.text = valueJson.value("text", std::string());
                    value.boolean = valueJson.value("boolean", false);
                    node.params[id] = value;
                }
            }
            loaded.ensureIdAbove(node.id);
            loaded.nodes.push_back(std::move(node));
        }
    }

    if (root.contains("links") && root["links"].is_array()) {
        for (const auto& linkJson : root["links"]) {
            Link link;
            link.id = linkJson.value("id", 0);
            link.sourceNode = linkJson.value("sourceNode", 0);
            link.sourcePort = linkJson.value("sourcePort", std::string());
            link.targetNode = linkJson.value("targetNode", 0);
            link.targetPort = linkJson.value("targetPort", std::string());
            if (!loaded.validateLink(link.sourceNode, link.sourcePort, link.targetNode, link.targetPort).empty()) {
                continue;
            }
            loaded.ensureIdAbove(link.id);
            loaded.links.push_back(link);
        }
    }

    loaded.board.pruneUnavailablePins();
    *this = std::move(loaded);
    return true;
}

bool Project::saveToFile(const std::string& path, std::string& error) const {
    std::ofstream file(path, std::ios::binary);
    if (!file) {
        error = "Cannot write " + path;
        return false;
    }
    file << toJson();
    return true;
}

bool Project::loadFromFile(const std::string& path, std::string& error) {
    std::ifstream file(path, std::ios::binary);
    if (!file) {
        error = "Cannot read " + path;
        return false;
    }
    std::stringstream buffer;
    buffer << file.rdbuf();
    return loadFromJson(buffer.str(), error);
}

int makePinId(int nodeId, bool input, int portIndex) {
    return nodeId * (kMaxPortsPerSide * 2) + (input ? 0 : kMaxPortsPerSide) + portIndex + 1;
}

bool decodePinId(int pinId, int& nodeId, bool& input, int& portIndex) {
    if (pinId <= 0) return false;
    const int stride = kMaxPortsPerSide * 2;
    nodeId = pinId / stride;
    int offset = pinId % stride - 1;
    if (offset < 0) {
        nodeId -= 1;
        offset += stride;
    }
    input = offset < kMaxPortsPerSide;
    portIndex = input ? offset : offset - kMaxPortsPerSide;
    return nodeId > 0;
}

}  // namespace electro
