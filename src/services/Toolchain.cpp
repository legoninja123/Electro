#include "services/Toolchain.h"

#include <filesystem>
#include <fstream>
#include <functional>

#include "core/Boards.h"
#include "platform/Process.h"

namespace electro {
namespace {

namespace fs = std::filesystem;

constexpr const char* kSketchName = "ElectroSketch";
constexpr const char* kEsp32CoreUrl = "https://espressif.github.io/arduino-esp32/package_esp32_index.json";

fs::path workspaceRoot() {
    std::error_code ec;
    fs::path root = fs::temp_directory_path(ec);
    if (ec) root = fs::current_path();
    return root / "Electro";
}

/// arduino-cli spells flash sizes "4M" where the board definitions use "4MB".
std::string flashSizeOption(const std::string& flashSize) {
    if (flashSize.size() > 2 && flashSize.compare(flashSize.size() - 2, 2, "MB") == 0) {
        return flashSize.substr(0, flashSize.size() - 2) + "M";
    }
    return flashSize;
}

}  // namespace

Toolchain::Toolchain() = default;

Toolchain::~Toolchain() {
    if (worker_.joinable()) worker_.join();
}

std::string Toolchain::cliPath() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return cliPath_;
}

void Toolchain::setCliPath(const std::string& path) {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        cliPath_ = path;
    }
    detect();
}

std::string Toolchain::version() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return version_;
}

std::string Toolchain::currentStep() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return step_;
}

std::vector<std::string> Toolchain::log() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return log_;
}

void Toolchain::clearLog() {
    std::lock_guard<std::mutex> lock(mutex_);
    log_.clear();
    revision_.fetch_add(1);
}

std::string Toolchain::sketchPath() const {
    return (workspaceRoot() / kSketchName / (std::string(kSketchName) + ".ino")).string();
}

void Toolchain::detect() {
    std::string path;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        path = cliPath_;
    }
    if (path.empty()) path = findExecutable("arduino-cli");
    if (path.empty()) {
        std::lock_guard<std::mutex> lock(mutex_);
        cliPath_.clear();
        version_.clear();
        coreInstalled_.store(false);
        return;
    }

    std::string output;
    const ProcessResult result = runProcessCapture(path, {"version"}, output);
    if (!result.ok()) {
        std::lock_guard<std::mutex> lock(mutex_);
        cliPath_.clear();
        version_.clear();
        return;
    }
    if (!output.empty() && output.back() == '\n') output.pop_back();

    std::string cores;
    runProcessCapture(path, {"core", "list"}, cores);
    coreInstalled_.store(cores.find("esp32:esp32") != std::string::npos);

    std::lock_guard<std::mutex> lock(mutex_);
    cliPath_ = path;
    version_ = output;
}

std::string Toolchain::fqbnWithOptions(const BoardConfig& board) {
    const BoardDefinition& definition = boardById(board.boardId);
    std::string fqbn = definition.fqbn;
    fqbn += ":CPUFreq=" + std::to_string(board.cpuFrequency);
    fqbn += ",FlashSize=" + flashSizeOption(board.flashSize);
    fqbn += ",UploadSpeed=" + std::to_string(board.uploadSpeed);
    return fqbn;
}

bool Toolchain::startTask(const std::string& name, std::function<void()> work) {
    if (state_.load() == TaskState::Running) return false;
    if (worker_.joinable()) worker_.join();
    state_.store(TaskState::Running);
    setStep(name);
    worker_ = std::thread(std::move(work));
    return true;
}

void Toolchain::appendLine(const std::string& line) {
    std::lock_guard<std::mutex> lock(mutex_);
    log_.push_back(line);
    if (log_.size() > 4000) log_.erase(log_.begin(), log_.begin() + 1000);
    revision_.fetch_add(1);
}

void Toolchain::setStep(const std::string& step) {
    std::lock_guard<std::mutex> lock(mutex_);
    step_ = step;
    revision_.fetch_add(1);
}

void Toolchain::finish(bool success) {
    state_.store(success ? TaskState::Success : TaskState::Failed);
    revision_.fetch_add(1);
}

bool Toolchain::writeSketch(const std::string& code, std::string& error) {
    const fs::path directory = workspaceRoot() / kSketchName;
    std::error_code ec;
    fs::create_directories(directory, ec);
    if (ec) {
        error = "Cannot create " + directory.string() + ": " + ec.message();
        return false;
    }
    const fs::path file = directory / (std::string(kSketchName) + ".ino");
    std::ofstream stream(file, std::ios::binary);
    if (!stream) {
        error = "Cannot write " + file.string();
        return false;
    }
    stream << code;
    return true;
}

bool Toolchain::installEsp32Core() {
    const std::string cli = cliPath();
    if (cli.empty()) return false;
    return startTask("Installing esp32 core", [this, cli] {
        appendLine("$ arduino-cli core update-index");
        auto forward = [this](const std::string& line) { appendLine(line); };
        ProcessResult result = runProcess(
            cli, {"core", "update-index", "--additional-urls", kEsp32CoreUrl}, forward);
        if (result.ok()) {
            appendLine("$ arduino-cli core install esp32:esp32");
            result = runProcess(cli, {"core", "install", "esp32:esp32", "--additional-urls", kEsp32CoreUrl},
                                forward);
        }
        if (result.ok()) {
            coreInstalled_.store(true);
            appendLine("esp32 core installed");
        } else {
            appendLine("core installation failed");
        }
        setStep(result.ok() ? "esp32 core ready" : "Core installation failed");
        finish(result.ok());
    });
}

bool Toolchain::buildAndUpload(const Project& project, const std::string& sketchCode, bool upload) {
    const std::string cli = cliPath();
    if (cli.empty()) return false;
    if (upload && project.board.port.empty()) return false;

    const BoardConfig board = project.board;
    const std::string fqbn = fqbnWithOptions(board);
    const fs::path sketchDir = workspaceRoot() / kSketchName;

    return startTask(upload ? "Compiling and uploading" : "Compiling", [this, cli, sketchCode, fqbn, sketchDir,
                                                                        board, upload] {
        std::string error;
        if (!writeSketch(sketchCode, error)) {
            appendLine(error);
            setStep("Failed");
            finish(false);
            return;
        }
        appendLine("Sketch written to " + (sketchDir / (std::string(kSketchName) + ".ino")).string());

        auto forward = [this](const std::string& line) { appendLine(line); };
        setStep("Compiling for " + fqbn);
        appendLine("$ arduino-cli compile --fqbn " + fqbn + " " + sketchDir.string());
        ProcessResult result = runProcess(
            cli, {"compile", "--fqbn", fqbn, "--warnings", "default", sketchDir.string()}, forward);

        if (result.ok() && upload) {
            setStep("Uploading to " + board.port);
            appendLine("$ arduino-cli upload -p " + board.port + " --fqbn " + fqbn);
            result = runProcess(
                cli, {"upload", "-p", board.port, "--fqbn", fqbn, sketchDir.string()}, forward);
        }

        if (!result.started) appendLine(result.error);
        appendLine(result.ok() ? (upload ? "Upload finished" : "Compilation finished")
                               : "Failed with exit code " + std::to_string(result.exitCode));
        setStep(result.ok() ? (upload ? "Upload finished" : "Compiled") : "Failed");
        finish(result.ok());
    });
}

}  // namespace electro
