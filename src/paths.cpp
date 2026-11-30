#include "paths.h"

#include <windows.h>

#include <filesystem>
#include <vector>

#ifndef BRT_PROJECT_ROOT
#define BRT_PROJECT_ROOT ""
#endif

namespace fs = std::filesystem;

namespace paths {

std::string exeDir() {
    static std::string dir = [] {
        std::vector<wchar_t> buf(MAX_PATH);
        for (;;) {
            DWORD n = GetModuleFileNameW(nullptr, buf.data(), (DWORD)buf.size());
            if (n == 0) return std::string(".");
            if (n < buf.size()) break;
            buf.resize(buf.size() * 2);
        }
        return fs::path(buf.data()).parent_path().string();
    }();
    return dir;
}

std::string appRoot() {
    static std::string root = [] {
        std::error_code ec;
        fs::path exe(exeDir());
        for (fs::path p : {exe, exe.parent_path()})
            if (fs::exists(p / "tools" / "train" / "train.py", ec)) return p.lexically_normal().string();
        // (a build folder outside the project: the project it was built from, if it is still there)
        if (BRT_PROJECT_ROOT[0] && fs::exists(fs::path(BRT_PROJECT_ROOT) / "tools", ec))
            return fs::path(BRT_PROJECT_ROOT).lexically_normal().string();
        return exe.string();
    }();
    return root;
}

bool portable() {
    std::error_code ec;
    return fs::exists(fs::path(appRoot()) / "python" / "python.exe", ec) || !fs::exists(fs::path(appRoot()) / ".venv", ec);
}

std::string mujocoModels() { return (fs::path(appRoot()) / "third_party" / "mujoco" / "model").string(); }

std::string python() {
    std::error_code ec;
    fs::path root(appRoot());
    for (fs::path p : {root / "python" / "python.exe", root / ".venv" / "Scripts" / "python.exe"})
        if (fs::exists(p, ec)) return p.string();
    return {};
}

}  // namespace paths
