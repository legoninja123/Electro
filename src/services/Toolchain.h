#pragma once

#include <atomic>
#include <functional>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "core/Graph.h"

namespace electro {

enum class TaskState { Idle, Running, Success, Failed };

/// Wraps arduino-cli: writes the generated sketch to disk, compiles it and
/// uploads it to the board. Long running work happens on a worker thread.
class Toolchain {
public:
    Toolchain();
    ~Toolchain();
    Toolchain(const Toolchain&) = delete;
    Toolchain& operator=(const Toolchain&) = delete;

    /// Locates arduino-cli and reads its version plus the installed esp32 core.
    void detect();
    bool available() const { return !cliPath_.empty(); }
    std::string cliPath() const;
    void setCliPath(const std::string& path);
    std::string version() const;
    bool esp32CoreInstalled() const { return coreInstalled_.load(); }

    /// arduino-cli core install esp32:esp32 (downloads ~1GB on first run).
    bool installEsp32Core();
    /// Writes the sketch, compiles it and optionally uploads it.
    bool buildAndUpload(const Project& project, const std::string& sketchCode, bool upload);

    bool busy() const { return state_.load() == TaskState::Running; }
    TaskState state() const { return state_.load(); }
    std::string currentStep() const;
    std::vector<std::string> log() const;
    void clearLog();
    uint64_t revision() const { return revision_.load(); }

    std::string sketchPath() const;
    /// arduino-cli board options string for the configured board.
    static std::string fqbnWithOptions(const BoardConfig& board);

private:
    bool startTask(const std::string& name, std::function<void()> work);
    void appendLine(const std::string& line);
    void setStep(const std::string& step);
    void finish(bool success);
    bool writeSketch(const std::string& code, std::string& error);

    mutable std::mutex mutex_;
    std::string cliPath_;
    std::string version_;
    std::string step_;
    std::vector<std::string> log_;
    std::atomic<bool> coreInstalled_{false};
    std::atomic<TaskState> state_{TaskState::Idle};
    std::atomic<uint64_t> revision_{0};
    std::thread worker_;
};

}  // namespace electro
