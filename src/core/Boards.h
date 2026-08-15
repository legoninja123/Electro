#pragma once

#include <optional>
#include <string>
#include <vector>

namespace electro {

enum class PinCapability { Digital, Adc, Dac, Touch, Pwm, Strapping, InputOnly };

struct PinDefinition {
    int gpio = 0;
    std::vector<PinCapability> capabilities;
    std::string note;

    bool has(PinCapability capability) const;
};

struct BoardDefinition {
    std::string id;
    std::string name;
    std::string chip;
    /// Fully qualified board name understood by arduino-cli.
    std::string fqbn;
    int defaultUploadSpeed = 921600;
    std::vector<int> uploadSpeeds;
    std::vector<int> cpuFrequencies;
    std::vector<std::string> flashSizes;
    std::vector<PinDefinition> pins;

    const PinDefinition* findPin(int gpio) const;
};

/// Every ESP32 variant the app can target, in menu order.
const std::vector<BoardDefinition>& boards();
const BoardDefinition& boardById(const std::string& id);
extern const char* const kDefaultBoardId;

/// USB descriptor of a board, resolved to a chip when the descriptor is specific enough.
struct UsbMatch {
    std::string description;
    std::string boardId;  ///< empty when the bridge is generic
};

std::optional<UsbMatch> matchUsbSignature(const std::string& vendorId, const std::string& productId);

/// Maps a chip name reported by esptool/arduino-cli ("ESP32-C3") to a board id.
std::optional<std::string> boardIdFromChipName(const std::string& chipName);

const char* capabilityName(PinCapability capability);

}  // namespace electro
