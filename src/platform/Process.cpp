#include "platform/Process.h"

#include <array>
#include <cstdio>
#include <cstdlib>
#include <sstream>

#ifdef _WIN32
#include <windows.h>
#else
#include <sys/stat.h>
#include <unistd.h>
#include <cstdio>
#endif

namespace electro {
namespace {

#ifdef _WIN32
std::string quoteArgument(const std::string& argument) {
    if (!argument.empty() && argument.find_first_of(" \t\"") == std::string::npos) return argument;
    std::string quoted = "\"";
    for (size_t i = 0; i < argument.size(); ++i) {
        size_t backslashes = 0;
        while (i < argument.size() && argument[i] == '\\') {
            ++backslashes;
            ++i;
        }
        if (i == argument.size()) {
            quoted.append(backslashes * 2, '\\');
            break;
        }
        if (argument[i] == '"') {
            quoted.append(backslashes * 2 + 1, '\\');
        } else {
            quoted.append(backslashes, '\\');
        }
        quoted.push_back(argument[i]);
    }
    quoted.push_back('"');
    return quoted;
}
#else
std::string quoteArgument(const std::string& argument) {
    std::string quoted = "'";
    for (char c : argument) {
        if (c == '\'') {
            quoted += "'\\''";
        } else {
            quoted.push_back(c);
        }
    }
    quoted.push_back('\'');
    return quoted;
}
#endif

std::string buildCommandLine(const std::string& executable, const std::vector<std::string>& arguments) {
    std::string command = quoteArgument(executable);
    for (const auto& argument : arguments) {
        command.push_back(' ');
        command += quoteArgument(argument);
    }
    return command;
}

void emitLines(std::string& pending, const char* data, size_t size,
               const std::function<void(const std::string&)>& onLine) {
    pending.append(data, size);
    size_t start = 0;
    while (true) {
        const size_t newline = pending.find('\n', start);
        if (newline == std::string::npos) break;
        std::string line = pending.substr(start, newline - start);
        if (!line.empty() && line.back() == '\r') line.pop_back();
        onLine(line);
        start = newline + 1;
    }
    pending.erase(0, start);
}

}  // namespace

ProcessResult runProcess(const std::string& executable, const std::vector<std::string>& arguments,
                         const std::function<void(const std::string&)>& onLine) {
    ProcessResult result;
    std::string command = buildCommandLine(executable, arguments) + " 2>&1";

#ifdef _WIN32
    FILE* pipe = _popen(command.c_str(), "r");
#else
    FILE* pipe = ::popen(command.c_str(), "r");
#endif
    if (pipe == nullptr) {
        result.error = "Cannot start " + executable;
        return result;
    }
    result.started = true;

    std::array<char, 4096> buffer{};
    std::string pending;
    while (size_t count = std::fread(buffer.data(), 1, buffer.size(), pipe)) {
        if (onLine) emitLines(pending, buffer.data(), count, onLine);
    }
    if (!pending.empty() && onLine) onLine(pending);

#ifdef _WIN32
    const int status = _pclose(pipe);
    result.exitCode = status;
#else
    const int status = ::pclose(pipe);
    result.exitCode = WIFEXITED(status) ? WEXITSTATUS(status) : status;
#endif
    return result;
}

ProcessResult runProcessCapture(const std::string& executable, const std::vector<std::string>& arguments,
                                std::string& output) {
    std::ostringstream collected;
    ProcessResult result = runProcess(executable, arguments, [&collected](const std::string& line) {
        collected << line << '\n';
    });
    output = collected.str();
    return result;
}

std::string findExecutable(const std::string& name) {
#ifdef _WIN32
    const char separator = ';';
    const std::vector<std::string> extensions = {".exe", ".cmd", ".bat", ""};
#else
    const char separator = ':';
    const std::vector<std::string> extensions = {""};
#endif
    if (name.find('/') != std::string::npos || name.find('\\') != std::string::npos) return name;

    const char* pathEnv = std::getenv("PATH");
    if (pathEnv == nullptr) return {};
    std::stringstream paths(pathEnv);
    std::string directory;
    while (std::getline(paths, directory, separator)) {
        if (directory.empty()) continue;
        for (const auto& extension : extensions) {
#ifdef _WIN32
            const std::string candidate = directory + "\\" + name + extension;
            const DWORD attributes = GetFileAttributesA(candidate.c_str());
            if (attributes != INVALID_FILE_ATTRIBUTES && !(attributes & FILE_ATTRIBUTE_DIRECTORY)) {
                return candidate;
            }
#else
            const std::string candidate = directory + "/" + name + extension;
            if (::access(candidate.c_str(), X_OK) == 0) return candidate;
#endif
        }
    }
    return {};
}

}  // namespace electro
