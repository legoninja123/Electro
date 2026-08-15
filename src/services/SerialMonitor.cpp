#include "services/SerialMonitor.h"

#include <array>

namespace electro {

SerialMonitor::~SerialMonitor() { disconnect(); }

bool SerialMonitor::connect(const std::string& portPath, int baudRate) {
    disconnect();
    std::string error;
    if (!connection_.open(portPath, baudRate, error)) {
        setError(error);
        return false;
    }
    portPath_ = portPath;
    baudRate_ = baudRate;
    setError({});
    connected_.store(true);
    running_.store(true);
    thread_ = std::thread([this] { run(); });
    append("--- connected to " + portPath + " @ " + std::to_string(baudRate) + " baud ---");
    return true;
}

void SerialMonitor::disconnect() {
    if (!running_.exchange(false)) {
        connection_.close();
        connected_.store(false);
        return;
    }
    if (thread_.joinable()) thread_.join();
    connection_.close();
    connected_.store(false);
    append("--- disconnected ---");
}

bool SerialMonitor::send(const std::string& text, bool appendNewline) {
    if (!connected_.load()) {
        setError("Not connected");
        return false;
    }
    std::string error;
    if (!connection_.write(appendNewline ? text + "\r\n" : text, error)) {
        setError(error);
        return false;
    }
    append("> " + text);
    return true;
}

std::vector<std::string> SerialMonitor::lines() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return {lines_.begin(), lines_.end()};
}

size_t SerialMonitor::lineCount() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return lines_.size();
}

void SerialMonitor::clear() {
    std::lock_guard<std::mutex> lock(mutex_);
    lines_.clear();
    revision_.fetch_add(1);
}

std::string SerialMonitor::lastError() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return error_;
}

void SerialMonitor::run() {
    std::array<char, 2048> buffer{};
    while (running_.load()) {
        const int count = connection_.read(buffer.data(), buffer.size(), 100);
        if (count < 0) {
            setError("Serial read failed, the board may have been unplugged");
            running_.store(false);
            connected_.store(false);
            break;
        }
        if (count == 0) continue;

        std::lock_guard<std::mutex> lock(mutex_);
        pending_.append(buffer.data(), static_cast<size_t>(count));
        size_t start = 0;
        while (true) {
            const size_t newline = pending_.find('\n', start);
            if (newline == std::string::npos) break;
            std::string line = pending_.substr(start, newline - start);
            if (!line.empty() && line.back() == '\r') line.pop_back();
            lines_.push_back(std::move(line));
            start = newline + 1;
        }
        pending_.erase(0, start);
        while (lines_.size() > maxLines_) lines_.pop_front();
        revision_.fetch_add(1);
    }
}

void SerialMonitor::append(std::string line) {
    std::lock_guard<std::mutex> lock(mutex_);
    lines_.push_back(std::move(line));
    while (lines_.size() > maxLines_) lines_.pop_front();
    revision_.fetch_add(1);
}

void SerialMonitor::setError(const std::string& error) {
    std::lock_guard<std::mutex> lock(mutex_);
    error_ = error;
}

}  // namespace electro
