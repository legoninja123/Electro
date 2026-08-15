#include "core/Boards.h"

#include <algorithm>
#include <cctype>

namespace electro {
namespace {

using Caps = std::vector<PinCapability>;

Caps pwm() { return {PinCapability::Digital, PinCapability::Pwm}; }

Caps with(Caps base, std::initializer_list<PinCapability> extra) {
    base.insert(base.end(), extra);
    return base;
}

PinDefinition pin(int gpio, Caps caps, std::string note = {}) {
    return PinDefinition{gpio, std::move(caps), std::move(note)};
}

std::vector<PinDefinition> range(int first, int last, const Caps& caps) {
    std::vector<PinDefinition> result;
    for (int gpio = first; gpio <= last; ++gpio) result.push_back(pin(gpio, caps));
    return result;
}

void append(std::vector<PinDefinition>& target, std::vector<PinDefinition> extra) {
    target.insert(target.end(), extra.begin(), extra.end());
}

std::string normalizeChip(const std::string& value) {
    std::string out;
    for (char c : value) {
        if (std::isalnum(static_cast<unsigned char>(c))) out.push_back(static_cast<char>(std::toupper(c)));
    }
    return out;
}

std::string lower(const std::string& value) {
    std::string out = value;
    std::transform(out.begin(), out.end(), out.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return out;
}

std::vector<BoardDefinition> buildBoards() {
    std::vector<BoardDefinition> list;

    BoardDefinition esp32;
    esp32.id = "esp32";
    esp32.name = "ESP32 Dev Module";
    esp32.chip = "ESP32";
    esp32.fqbn = "esp32:esp32:esp32";
    esp32.uploadSpeeds = {115200, 230400, 460800, 921600};
    esp32.cpuFrequencies = {80, 160, 240};
    esp32.flashSizes = {"2MB", "4MB", "8MB", "16MB"};
    esp32.pins = {
        pin(0, with(pwm(), {PinCapability::Adc, PinCapability::Touch, PinCapability::Strapping}), "Boot strapping pin"),
        pin(2, with(pwm(), {PinCapability::Adc, PinCapability::Touch, PinCapability::Strapping}), "On-board LED"),
        pin(4, with(pwm(), {PinCapability::Adc, PinCapability::Touch})),
        pin(5, with(pwm(), {PinCapability::Strapping})),
        pin(12, with(pwm(), {PinCapability::Adc, PinCapability::Touch, PinCapability::Strapping}),
            "Must stay LOW at boot"),
        pin(13, with(pwm(), {PinCapability::Adc, PinCapability::Touch})),
        pin(14, with(pwm(), {PinCapability::Adc, PinCapability::Touch})),
        pin(15, with(pwm(), {PinCapability::Adc, PinCapability::Touch, PinCapability::Strapping})),
        pin(16, pwm()),
        pin(17, pwm()),
        pin(18, pwm()),
        pin(19, pwm()),
        pin(21, pwm(), "Default I2C SDA"),
        pin(22, pwm(), "Default I2C SCL"),
        pin(23, pwm()),
        pin(25, with(pwm(), {PinCapability::Adc, PinCapability::Dac})),
        pin(26, with(pwm(), {PinCapability::Adc, PinCapability::Dac})),
        pin(27, with(pwm(), {PinCapability::Adc, PinCapability::Touch})),
        pin(32, with(pwm(), {PinCapability::Adc, PinCapability::Touch})),
        pin(33, with(pwm(), {PinCapability::Adc, PinCapability::Touch})),
        pin(34, {PinCapability::Digital, PinCapability::Adc, PinCapability::InputOnly}),
        pin(35, {PinCapability::Digital, PinCapability::Adc, PinCapability::InputOnly}),
        pin(36, {PinCapability::Digital, PinCapability::Adc, PinCapability::InputOnly}),
        pin(39, {PinCapability::Digital, PinCapability::Adc, PinCapability::InputOnly}),
    };
    list.push_back(esp32);

    BoardDefinition s2;
    s2.id = "esp32s2";
    s2.name = "ESP32-S2 Dev Module";
    s2.chip = "ESP32-S2";
    s2.fqbn = "esp32:esp32:esp32s2";
    s2.uploadSpeeds = {115200, 460800, 921600};
    s2.cpuFrequencies = {80, 160, 240};
    s2.flashSizes = {"2MB", "4MB", "8MB", "16MB"};
    s2.pins = range(1, 18, with(pwm(), {PinCapability::Adc}));
    append(s2.pins, range(21, 21, pwm()));
    append(s2.pins, range(33, 42, pwm()));
    list.push_back(s2);

    BoardDefinition s3;
    s3.id = "esp32s3";
    s3.name = "ESP32-S3 Dev Module";
    s3.chip = "ESP32-S3";
    s3.fqbn = "esp32:esp32:esp32s3";
    s3.uploadSpeeds = {115200, 460800, 921600};
    s3.cpuFrequencies = {80, 160, 240};
    s3.flashSizes = {"4MB", "8MB", "16MB", "32MB"};
    s3.pins = range(0, 20, with(pwm(), {PinCapability::Adc}));
    append(s3.pins, range(35, 42, pwm()));
    append(s3.pins, {pin(45, with(pwm(), {PinCapability::Strapping})),
                     pin(46, with(pwm(), {PinCapability::Strapping})),
                     pin(47, pwm()),
                     pin(48, pwm(), "On-board RGB LED on many dev boards")});
    list.push_back(s3);

    BoardDefinition c3;
    c3.id = "esp32c3";
    c3.name = "ESP32-C3 Dev Module";
    c3.chip = "ESP32-C3";
    c3.fqbn = "esp32:esp32:esp32c3";
    c3.uploadSpeeds = {115200, 460800, 921600};
    c3.cpuFrequencies = {80, 160};
    c3.flashSizes = {"2MB", "4MB", "8MB"};
    c3.pins = range(0, 1, with(pwm(), {PinCapability::Adc}));
    append(c3.pins, {pin(2, with(pwm(), {PinCapability::Adc, PinCapability::Strapping}))});
    append(c3.pins, range(3, 5, with(pwm(), {PinCapability::Adc})));
    append(c3.pins, range(6, 7, pwm()));
    append(c3.pins, {pin(8, with(pwm(), {PinCapability::Strapping})),
                     pin(9, with(pwm(), {PinCapability::Strapping})),
                     pin(10, pwm())});
    append(c3.pins, range(18, 21, pwm()));
    list.push_back(c3);

    BoardDefinition c6;
    c6.id = "esp32c6";
    c6.name = "ESP32-C6 Dev Module";
    c6.chip = "ESP32-C6";
    c6.fqbn = "esp32:esp32:esp32c6";
    c6.uploadSpeeds = {115200, 460800, 921600};
    c6.cpuFrequencies = {80, 160};
    c6.flashSizes = {"4MB", "8MB", "16MB"};
    c6.pins = range(0, 7, with(pwm(), {PinCapability::Adc}));
    append(c6.pins, range(8, 23, pwm()));
    list.push_back(c6);

    for (auto& board : list) board.defaultUploadSpeed = board.uploadSpeeds.back();
    return list;
}

struct UsbSignature {
    const char* vendorId;
    const char* productId;  ///< nullptr matches any product of the vendor
    const char* description;
    const char* boardId;    ///< nullptr when the bridge does not identify the chip
};

const UsbSignature kUsbSignatures[] = {
    {"303a", "1001", "Espressif USB JTAG/serial", "esp32s3"},
    {"303a", "0002", "Espressif ESP32-S2 native USB", "esp32s2"},
    {"303a", nullptr, "Espressif native USB", nullptr},
    {"10c4", "ea60", "Silicon Labs CP210x UART bridge", "esp32"},
    {"1a86", "7523", "WCH CH340 UART bridge", "esp32"},
    {"1a86", "55d4", "WCH CH9102 UART bridge", "esp32"},
    {"0403", "6001", "FTDI FT232 UART bridge", "esp32"},
};

}  // namespace

const char* const kDefaultBoardId = "esp32";

bool PinDefinition::has(PinCapability capability) const {
    return std::find(capabilities.begin(), capabilities.end(), capability) != capabilities.end();
}

const PinDefinition* BoardDefinition::findPin(int gpio) const {
    auto it = std::find_if(pins.begin(), pins.end(), [gpio](const PinDefinition& p) { return p.gpio == gpio; });
    return it == pins.end() ? nullptr : &*it;
}

const std::vector<BoardDefinition>& boards() {
    static const std::vector<BoardDefinition> kBoards = buildBoards();
    return kBoards;
}

const BoardDefinition& boardById(const std::string& id) {
    const auto& all = boards();
    auto it = std::find_if(all.begin(), all.end(), [&id](const BoardDefinition& b) { return b.id == id; });
    return it == all.end() ? all.front() : *it;
}

std::optional<UsbMatch> matchUsbSignature(const std::string& vendorId, const std::string& productId) {
    if (vendorId.empty()) return std::nullopt;
    const std::string vid = lower(vendorId);
    const std::string pid = lower(productId);
    const UsbSignature* generic = nullptr;
    for (const auto& signature : kUsbSignatures) {
        if (vid != signature.vendorId) continue;
        if (signature.productId == nullptr) {
            if (generic == nullptr) generic = &signature;
            continue;
        }
        if (pid == signature.productId) {
            return UsbMatch{signature.description, signature.boardId ? signature.boardId : ""};
        }
    }
    if (generic != nullptr) return UsbMatch{generic->description, generic->boardId ? generic->boardId : ""};
    return std::nullopt;
}

std::optional<std::string> boardIdFromChipName(const std::string& chipName) {
    const std::string needle = normalizeChip(chipName);
    if (needle.empty()) return std::nullopt;
    for (const auto& board : boards()) {
        if (normalizeChip(board.chip) == needle) return board.id;
    }
    return std::nullopt;
}

const char* capabilityName(PinCapability capability) {
    switch (capability) {
        case PinCapability::Digital: return "digital";
        case PinCapability::Adc: return "adc";
        case PinCapability::Dac: return "dac";
        case PinCapability::Touch: return "touch";
        case PinCapability::Pwm: return "pwm";
        case PinCapability::Strapping: return "strapping";
        case PinCapability::InputOnly: return "input-only";
    }
    return "";
}

}  // namespace electro
