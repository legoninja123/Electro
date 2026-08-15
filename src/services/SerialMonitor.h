#pragma once

#include <atomic>
#include <deque>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "platform/Serial.h"

namespace electro {

/// Background reader that keeps a bounded scrollback of serial lines.
class SerialMonitor {
public:
    SerialMonitor() = default;
    ~SerialMonitor();
    SerialMonitor(const SerialMonitor&) = delete;
    SerialMonitor& operator=(const SerialMonitor&) = delete;

    bool connect(const std::string& portPath, int baudRate);
    void disconnect();
    bool isConnected() const { return connected_.load(); }
    const std::string& portPath() const { return portPath_; }
    int baudRate() const { return baudRate_; }

    bool send(const std::string& text, bool appendNewline);

    std::vector<std::string> lines() const;
    size_t lineCount() const;
    void clear();

    std::string lastError() const;
    /// Bumped on every appended line so the UI knows when to auto-scroll.
    uint64_t revision() const { return revision_.load(); }

    void setMaxLines(size_t maxLines) { maxLines_ = maxLines; }

private:
    void run();
    void append(std::string line);
    void setError(const std::string& error);

    mutable std::mutex mutex_;
    std::deque<std::string> lines_;
    std::string pending_;
    std::string error_;
    std::string portPath_;
    int baudRate_ = 115200;
    size_t maxLines_ = 5000;
    SerialConnection connection_;
    std::atomic<bool> connected_{false};
    std::atomic<bool> running_{false};
    std::atomic<uint64_t> revision_{0};
    std::thread thread_;
};

}  // namespace electro
