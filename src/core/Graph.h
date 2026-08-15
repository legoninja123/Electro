#pragma once

#include <map>
#include <string>
#include <vector>

namespace electro {

enum class PinMode { Unused, Output, Input, InputPullup, InputPulldown, AnalogInput, Pwm };

const char* pinModeName(PinMode mode);
PinMode pinModeFromName(const std::string& name);
const std::vector<PinMode>& allPinModes();

struct PinConfig {
    int gpio = 0;
    PinMode mode = PinMode::Unused;
    std::string label;
    int pwmFrequency = 5000;
    int pwmResolution = 8;
    bool initialHigh = false;
};

struct BoardConfig {
    std::string boardId = "esp32";
    int cpuFrequency = 240;
    std::string flashSize = "4MB";
    int uploadSpeed = 921600;
    int serialBaud = 115200;
    /// Serial port path (/dev/ttyUSB0, COM3, ...). Empty when nothing is selected.
    std::string port;
    /// Set when the port was picked by auto-detection rather than by the user.
    bool autoAssigned = false;
    std::vector<PinConfig> pins;

    PinConfig* findPin(int gpio);
    const PinConfig* findPin(int gpio) const;
    PinConfig& pinFor(int gpio);
    /// Drops configuration for pins the current board does not expose.
    void pruneUnavailablePins();
};

struct ParamValue {
    double number = 0.0;
    std::string text;
    bool boolean = false;
};

struct Node {
    int id = 0;
    std::string type;
    float x = 0.0f;
    float y = 0.0f;
    std::map<std::string, ParamValue> params;

    double numberParam(const std::string& id, double fallback = 0.0) const;
    std::string textParam(const std::string& id, const std::string& fallback = {}) const;
    bool boolParam(const std::string& id, bool fallback = false) const;
};

struct Link {
    int id = 0;
    int sourceNode = 0;
    std::string sourcePort;
    int targetNode = 0;
    std::string targetPort;
};

/// Canvas id of the always-present master (board) node.
constexpr int kBoardNodeId = 1;

class Project {
public:
    Project();

    BoardConfig board;
    std::vector<Node> nodes;
    std::vector<Link> links;
    float boardNodeX = 40.0f;
    float boardNodeY = 40.0f;

    Node* findNode(int id);
    const Node* findNode(int id) const;
    Node& addNode(const std::string& type, float x, float y);
    void removeNode(int id);
    bool hasNodeOfType(const std::string& type) const;

    Link* findLink(int id);
    /// Adds a link, replacing any conflicting one. Returns nullptr when invalid.
    Link* addLink(int sourceNode, const std::string& sourcePort, int targetNode, const std::string& targetPort);
    void removeLink(int id);
    /// Explains why a link would be rejected; empty when the link is valid.
    std::string validateLink(int sourceNode, const std::string& sourcePort, int targetNode,
                             const std::string& targetPort) const;

    const Link* linkIntoInput(int nodeId, const std::string& portId) const;
    const Link* linkFromOutput(int nodeId, const std::string& portId) const;

    void reset();
    std::string toJson() const;
    bool loadFromJson(const std::string& json, std::string& error);
    bool saveToFile(const std::string& path, std::string& error) const;
    bool loadFromFile(const std::string& path, std::string& error);

    int nextId() { return nextId_++; }

private:
    void ensureIdAbove(int id);
    int nextId_ = kBoardNodeId + 1;
};

// Node editor ids: node ids and pin ids share one id space, so pins are derived
// from the owning node id.
constexpr int kMaxPortsPerSide = 32;
int makePinId(int nodeId, bool input, int portIndex);
bool decodePinId(int pinId, int& nodeId, bool& input, int& portIndex);

}  // namespace electro
