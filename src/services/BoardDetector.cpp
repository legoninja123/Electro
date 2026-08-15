#include "services/BoardDetector.h"

#include <chrono>
#include <regex>

#include "core/Boards.h"
#include "platform/Process.h"

namespace electro {
namespace {

constexpr auto kPollInterval = std::chrono::milliseconds(1000);

DetectedBoard identify(const SerialPortInfo& port) {
    DetectedBoard board;
    board.port = port;
    if (auto match = matchUsbSignature(port.vendorId, port.productId)) {
        board.bridge = match->description;
        board.boardId = match->boardId;
        board.confidence = match->boardId.empty() ? DetectionConfidence::Unknown : DetectionConfidence::UsbDescriptor;
    } else {
        board.bridge = port.description.empty() ? "Serial port" : port.description;
    }
    return board;
}

bool sameBoards(const std::vector<DetectedBoard>& a, const std::vector<DetectedBoard>& b) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i) {
        if (a[i].port.path != b[i].port.path || a[i].boardId != b[i].boardId) return false;
    }
    return true;
}

/// esptool is shipped both as `esptool` and `esptool.py` depending on the install.
std::string findEsptool() {
    for (const char* name : {"esptool", "esptool.py"}) {
        const std::string path = findExecutable(name);
        if (!path.empty()) return path;
    }
    return {};
}

}  // namespace

std::string DetectedBoard::displayName() const {
    std::string name = port.path;
    if (!boardId.empty()) {
        name += "  -  " + boardById(boardId).chip;
    } else if (!bridge.empty()) {
        name += "  -  " + bridge;
    }
    return name;
}

BoardDetector::BoardDetector() = default;

BoardDetector::~BoardDetector() { stop(); }

void BoardDetector::start() {
    if (running_.exchange(true)) return;
    thread_ = std::thread([this] { run(); });
}

void BoardDetector::stop() {
    if (!running_.exchange(false)) return;
    if (thread_.joinable()) thread_.join();
}

void BoardDetector::refreshNow() { rescanRequested_.store(true); }

std::vector<DetectedBoard> BoardDetector::boards() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return boards_;
}

void BoardDetector::run() {
    scanOnce();
    auto nextScan = std::chrono::steady_clock::now() + kPollInterval;
    while (running_.load()) {
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
        const bool forced = rescanRequested_.exchange(false);
        if (!forced && std::chrono::steady_clock::now() < nextScan) continue;
        scanOnce();
        nextScan = std::chrono::steady_clock::now() + kPollInterval;
    }
}

void BoardDetector::scanOnce() {
    std::vector<DetectedBoard> found;
    for (const auto& port : enumerateSerialPorts()) found.push_back(identify(port));

    std::lock_guard<std::mutex> lock(mutex_);
    if (sameBoards(found, boards_)) return;
    boards_ = std::move(found);
    revision_.fetch_add(1);
}

bool BoardDetector::probeChip(const std::string& portPath, std::string& chipName, std::string& log) {
    const std::string esptool = findEsptool();
    if (esptool.empty()) {
        log = "esptool was not found in PATH; install it with `pip install esptool` for exact chip detection.";
        return false;
    }

    std::string output;
    const ProcessResult result = runProcessCapture(esptool, {"--port", portPath, "chip_id"}, output);
    log = output;
    if (!result.started) {
        log += "\n" + result.error;
        return false;
    }

    const std::regex chipPattern(R"(Chip is (ESP32[A-Za-z0-9\-]*))");
    std::smatch match;
    if (std::regex_search(output, match, chipPattern)) {
        chipName = match[1].str();
        // "ESP32-S3 (QFN56)" style suffixes are stripped by the pattern already.
        const size_t space = chipName.find(' ');
        if (space != std::string::npos) chipName = chipName.substr(0, space);

        if (auto boardId = boardIdFromChipName(chipName)) {
            std::lock_guard<std::mutex> lock(mutex_);
            for (auto& board : boards_) {
                if (board.port.path != portPath) continue;
                board.boardId = *boardId;
                board.bridge = chipName;
                board.confidence = DetectionConfidence::ChipProbe;
                revision_.fetch_add(1);
            }
        }
        return true;
    }
    return false;
}

}  // namespace electro
