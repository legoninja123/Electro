#pragma once

#include <functional>
#include <string>
#include <vector>

namespace electro {

struct ProcessResult {
    int exitCode = -1;
    bool started = false;
    std::string error;

    bool ok() const { return started && exitCode == 0; }
};

/// Runs a command, forwarding stdout/stderr line by line to `onLine`.
/// Blocks until the process exits, so callers should use a worker thread.
ProcessResult runProcess(const std::string& executable, const std::vector<std::string>& arguments,
                         const std::function<void(const std::string&)>& onLine);

/// Runs a command and returns its combined output.
ProcessResult runProcessCapture(const std::string& executable, const std::vector<std::string>& arguments,
                                std::string& output);

/// Resolves an executable through PATH; returns an empty string when missing.
std::string findExecutable(const std::string& name);

}  // namespace electro
