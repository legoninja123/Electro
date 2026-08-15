#pragma once

#include <string>
#include <vector>

namespace electro {

enum class PortKind { Exec, Number, Boolean, String };

enum class ParamType { Number, Text, Boolean, Select, Pin, Code };

struct ParamSpec {
    std::string id;
    std::string label;
    ParamType type = ParamType::Number;
    std::vector<std::string> options;  ///< Select only
    double numberDefault = 0.0;
    std::string textDefault;
    bool boolDefault = false;
    double minValue = 0.0;
    double maxValue = 0.0;  ///< 0/0 means unbounded
};

struct PortSpec {
    std::string id;
    std::string label;
    PortKind kind = PortKind::Exec;
};

struct NodeSpec {
    std::string type;
    std::string label;
    std::string category;
    std::string description;
    bool singleton = false;
    std::vector<PortSpec> inputs;
    std::vector<PortSpec> outputs;
    std::vector<ParamSpec> params;

    const PortSpec* findInput(const std::string& id) const;
    const PortSpec* findOutput(const std::string& id) const;
    int inputIndex(const std::string& id) const;
    int outputIndex(const std::string& id) const;
    const ParamSpec* findParam(const std::string& id) const;
};

const std::vector<NodeSpec>& nodeSpecs();
const NodeSpec* nodeSpec(const std::string& type);
const std::vector<std::string>& nodeCategories();

const char* portKindName(PortKind kind);

}  // namespace electro
