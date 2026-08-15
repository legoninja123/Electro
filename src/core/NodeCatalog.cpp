#include "core/NodeCatalog.h"

#include <algorithm>

namespace electro {
namespace {

PortSpec port(std::string id, std::string label, PortKind kind) {
    return PortSpec{std::move(id), std::move(label), kind};
}

PortSpec execPort(std::string id, std::string label = "") {
    return port(std::move(id), std::move(label), PortKind::Exec);
}

ParamSpec numberParam(std::string id, std::string label, double value, double minValue = 0.0,
                      double maxValue = 0.0) {
    ParamSpec spec;
    spec.id = std::move(id);
    spec.label = std::move(label);
    spec.type = ParamType::Number;
    spec.numberDefault = value;
    spec.minValue = minValue;
    spec.maxValue = maxValue;
    return spec;
}

ParamSpec pinParam(std::string id, std::string label, double gpio) {
    ParamSpec spec = numberParam(std::move(id), std::move(label), gpio);
    spec.type = ParamType::Pin;
    return spec;
}

ParamSpec textParam(std::string id, std::string label, std::string value, bool code = false) {
    ParamSpec spec;
    spec.id = std::move(id);
    spec.label = std::move(label);
    spec.type = code ? ParamType::Code : ParamType::Text;
    spec.textDefault = std::move(value);
    return spec;
}

ParamSpec boolParam(std::string id, std::string label, bool value) {
    ParamSpec spec;
    spec.id = std::move(id);
    spec.label = std::move(label);
    spec.type = ParamType::Boolean;
    spec.boolDefault = value;
    return spec;
}

ParamSpec selectParam(std::string id, std::string label, std::vector<std::string> options, std::string value) {
    ParamSpec spec;
    spec.id = std::move(id);
    spec.label = std::move(label);
    spec.type = ParamType::Select;
    spec.options = std::move(options);
    spec.textDefault = std::move(value);
    return spec;
}

NodeSpec makeSpec(std::string type, std::string label, std::string category, std::string description,
                  std::vector<PortSpec> inputs, std::vector<PortSpec> outputs, std::vector<ParamSpec> params,
                  bool singleton = false) {
    NodeSpec spec;
    spec.type = std::move(type);
    spec.label = std::move(label);
    spec.category = std::move(category);
    spec.description = std::move(description);
    spec.inputs = std::move(inputs);
    spec.outputs = std::move(outputs);
    spec.params = std::move(params);
    spec.singleton = singleton;
    return spec;
}

std::vector<NodeSpec> buildSpecs() {
    std::vector<NodeSpec> specs;

    specs.push_back(makeSpec("onSetup", "On Setup", "Events", "Runs once when the board boots.", {},
                             {execPort("out")}, {}, true));
    specs.push_back(makeSpec("onLoop", "On Loop", "Events", "Runs continuously after setup.", {},
                             {execPort("out")}, {}, true));
    specs.push_back(makeSpec("onInterval", "Every N ms", "Events",
                             "Runs the connected chain on a non-blocking timer.", {}, {execPort("out")},
                             {numberParam("interval", "Interval (ms)", 1000, 1, 3600000)}));

    specs.push_back(makeSpec("digitalWrite", "Digital Write", "GPIO", "Drives a GPIO high or low.",
                             {execPort("in"), port("value", "Value", PortKind::Boolean)}, {execPort("out")},
                             {pinParam("pin", "Pin", 2), selectParam("state", "State", {"HIGH", "LOW"}, "HIGH")}));
    specs.push_back(makeSpec("digitalRead", "Digital Read", "GPIO", "Reads the logic level of a GPIO.", {},
                             {port("value", "Value", PortKind::Boolean)}, {pinParam("pin", "Pin", 4)}));
    specs.push_back(makeSpec("analogRead", "Analog Read", "GPIO", "Reads the ADC value of a GPIO.", {},
                             {port("value", "Value", PortKind::Number)}, {pinParam("pin", "Pin", 34)}));
    specs.push_back(makeSpec("pwmWrite", "PWM Write", "GPIO", "Writes a duty cycle to a PWM pin.",
                             {execPort("in"), port("duty", "Duty", PortKind::Number)}, {execPort("out")},
                             {pinParam("pin", "Pin", 2), numberParam("duty", "Duty", 128, 0, 65535)}));
    specs.push_back(makeSpec("togglePin", "Toggle Pin", "GPIO", "Inverts the output level of a pin.",
                             {execPort("in")}, {execPort("out")}, {pinParam("pin", "Pin", 2)}));

    specs.push_back(makeSpec("delay", "Delay", "Time", "Blocks execution for the given duration.",
                             {execPort("in"), port("ms", "ms", PortKind::Number)}, {execPort("out")},
                             {numberParam("ms", "Duration (ms)", 500, 0, 3600000)}));
    specs.push_back(makeSpec("millis", "Millis", "Time", "Milliseconds elapsed since boot.", {},
                             {port("value", "ms", PortKind::Number)}, {}));

    specs.push_back(makeSpec("ifElse", "If / Else", "Logic", "Branches the execution flow on a condition.",
                             {execPort("in"), port("condition", "Condition", PortKind::Boolean)},
                             {execPort("then", "Then"), execPort("else", "Else")}, {}));
    specs.push_back(makeSpec("compare", "Compare", "Logic", "Compares two numbers.",
                             {port("a", "A", PortKind::Number), port("b", "B", PortKind::Number)},
                             {port("result", "Result", PortKind::Boolean)},
                             {selectParam("operator", "Operator", {">", ">=", "<", "<=", "==", "!="}, ">"),
                              numberParam("a", "A", 0), numberParam("b", "B", 0)}));
    specs.push_back(makeSpec("logic", "Logic Gate", "Logic", "Combines two boolean values.",
                             {port("a", "A", PortKind::Boolean), port("b", "B", PortKind::Boolean)},
                             {port("result", "Result", PortKind::Boolean)},
                             {selectParam("operator", "Operator", {"AND", "OR", "XOR"}, "AND")}));
    specs.push_back(makeSpec("notGate", "Not", "Logic", "Inverts a boolean value.",
                             {port("value", "Value", PortKind::Boolean)},
                             {port("result", "Result", PortKind::Boolean)}, {}));
    specs.push_back(makeSpec("booleanConst", "Boolean", "Logic", "A constant boolean.", {},
                             {port("value", "Value", PortKind::Boolean)},
                             {boolParam("value", "Value", true)}));

    specs.push_back(makeSpec("math", "Math", "Math", "Arithmetic on two numbers.",
                             {port("a", "A", PortKind::Number), port("b", "B", PortKind::Number)},
                             {port("result", "Result", PortKind::Number)},
                             {selectParam("operator", "Operator", {"+", "-", "*", "/", "%"}, "+"),
                              numberParam("a", "A", 0), numberParam("b", "B", 0)}));
    specs.push_back(makeSpec("mapRange", "Map Range", "Math", "Re-maps a number from one range to another.",
                             {port("value", "Value", PortKind::Number)},
                             {port("result", "Result", PortKind::Number)},
                             {numberParam("inMin", "In min", 0), numberParam("inMax", "In max", 4095),
                              numberParam("outMin", "Out min", 0), numberParam("outMax", "Out max", 255)}));
    specs.push_back(makeSpec("numberConst", "Number", "Math", "A constant number.", {},
                             {port("value", "Value", PortKind::Number)}, {numberParam("value", "Value", 0)}));

    specs.push_back(makeSpec("variableSet", "Set Variable", "Variables", "Stores a number in a global variable.",
                             {execPort("in"), port("value", "Value", PortKind::Number)}, {execPort("out")},
                             {textParam("name", "Name", "counter"), numberParam("value", "Value", 0)}));
    specs.push_back(makeSpec("variableGet", "Get Variable", "Variables", "Reads a global variable.", {},
                             {port("value", "Value", PortKind::Number)}, {textParam("name", "Name", "counter")}));
    specs.push_back(makeSpec("stringConst", "Text", "Variables", "A constant string.", {},
                             {port("value", "Value", PortKind::String)}, {textParam("value", "Value", "hello")}));
    specs.push_back(makeSpec("customCode", "Custom Code", "Variables",
                             "Inlines raw Arduino C++ statements into the sketch.", {execPort("in")},
                             {execPort("out")}, {textParam("code", "C++", "// your code here", true)}));

    specs.push_back(makeSpec("serialPrint", "Serial Print", "Serial", "Prints a value to the serial monitor.",
                             {execPort("in"), port("value", "Value", PortKind::String)}, {execPort("out")},
                             {textParam("text", "Text", "hello"), boolParam("newline", "Newline", true)}));

    return specs;
}

}  // namespace

const PortSpec* NodeSpec::findInput(const std::string& id) const {
    auto it = std::find_if(inputs.begin(), inputs.end(), [&id](const PortSpec& p) { return p.id == id; });
    return it == inputs.end() ? nullptr : &*it;
}

const PortSpec* NodeSpec::findOutput(const std::string& id) const {
    auto it = std::find_if(outputs.begin(), outputs.end(), [&id](const PortSpec& p) { return p.id == id; });
    return it == outputs.end() ? nullptr : &*it;
}

int NodeSpec::inputIndex(const std::string& id) const {
    for (size_t i = 0; i < inputs.size(); ++i) {
        if (inputs[i].id == id) return static_cast<int>(i);
    }
    return -1;
}

int NodeSpec::outputIndex(const std::string& id) const {
    for (size_t i = 0; i < outputs.size(); ++i) {
        if (outputs[i].id == id) return static_cast<int>(i);
    }
    return -1;
}

const ParamSpec* NodeSpec::findParam(const std::string& id) const {
    auto it = std::find_if(params.begin(), params.end(), [&id](const ParamSpec& p) { return p.id == id; });
    return it == params.end() ? nullptr : &*it;
}

const std::vector<NodeSpec>& nodeSpecs() {
    static const std::vector<NodeSpec> kSpecs = buildSpecs();
    return kSpecs;
}

const NodeSpec* nodeSpec(const std::string& type) {
    for (const auto& spec : nodeSpecs()) {
        if (spec.type == type) return &spec;
    }
    return nullptr;
}

const std::vector<std::string>& nodeCategories() {
    static const std::vector<std::string> kCategories = [] {
        std::vector<std::string> categories;
        for (const auto& spec : nodeSpecs()) {
            if (std::find(categories.begin(), categories.end(), spec.category) == categories.end()) {
                categories.push_back(spec.category);
            }
        }
        return categories;
    }();
    return kCategories;
}

const char* portKindName(PortKind kind) {
    switch (kind) {
        case PortKind::Exec: return "exec";
        case PortKind::Number: return "number";
        case PortKind::Boolean: return "boolean";
        case PortKind::String: return "string";
    }
    return "";
}

}  // namespace electro
