#pragma once

#include <atomic>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "platform/Serial.h"

namespace electro {

enum class DetectionConfidence { Unknown, UsbDescriptor, ChipProbe };

struct DetectedBoard {
    SerialPortInfo port;
    std::string bridge;   ///< human readable USB bridge/chip description
    std::string boardId;  ///< best guess board definition id, empty when unknown
    DetectionConfidence confidence = DetectionConfidence::Unknown;

    bool isEsp32() const { return !boardId.empty(); }
    std::string displayName() const;
};

/// Polls the OS serial ports in the background and identifies ESP32 boards.
class BoardDetector {
public:
    BoardDetector();
    ~BoardDetector();
    BoardDetector(const BoardDetector&) = delete;
    BoardDetector& operator=(const BoardDetector&) = delete;

    void start();
    void stop();
    /// Triggers an immediate rescan instead of waiting for the poll interval.
    void refreshNow();

    std::vector<DetectedBoard> boards() const;
    /// Monotonic counter bumped whenever the port list changes.
    uint64_t revision() const { return revision_.load(); }

    /// Runs `esptool` (when available) to read the real chip id of a port.
    /// Blocking: resets the board into bootloader mode.
    bool probeChip(const std::string& portPath, std::string& chipName, std::string& log);

private:
    void run();
    void scanOnce();

    mutable std::mutex mutex_;
    std::vector<DetectedBoard> boards_;
    std::atomic<bool> running_{false};
    std::atomic<bool> rescanRequested_{false};
    std::atomic<uint64_t> revision_{0};
    std::thread thread_;
};

}  // namespace electro
