#include "urdf_fix.h"

#include "convex_decomp.h"

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cctype>
#include <future>
#include <thread>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <mutex>
#include <set>
#include <sstream>
#include <vector>

#include "paths.h"
#include "settings.h"

namespace fs = std::filesystem;

namespace urdf {
namespace {

std::string lower(std::string s) {
    for (char& c : s) c = (char)std::tolower((unsigned char)c);
    return s;
}

bool endsWith(const std::string& s, const std::string& e) { return s.size() >= e.size() && s.compare(s.size() - e.size(), e.size(), e) == 0; }

std::string readFile(const fs::path& p) {
    std::ifstream f(p, std::ios::binary);
    std::stringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

std::wstring widen(const std::string& s) {
    int n = MultiByteToWideChar(CP_UTF8, 0, s.c_str(), (int)s.size(), nullptr, 0);
    std::wstring w(n, L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.c_str(), (int)s.size(), w.data(), n);
    return w;
}

std::string quote(const std::string& s) { return "\"" + s + "\""; }

fs::path cacheDir() {
    std::error_code ec;
    const char* env = std::getenv("BRT_ROBOT_CACHE");  // (tests: a throwaway cache)
    fs::path c = env && env[0] ? fs::path(env) : fs::temp_directory_path(ec) / "blender_rt_urdf";
    fs::create_directories(c, ec);
    return c;
}

// Marks a cache file as used now (cleanCache removes what was not used for a while).
void touch(const fs::path& p) {
    std::error_code ec;
    fs::last_write_time(p, fs::file_time_type::clock::now(), ec);
}

// ---- progress of prepare()
std::mutex g_progMx;
Progress g_prog;
void setProgress(const std::string& robot, const std::string& stage, int done = 0, int total = 0) {
    std::lock_guard<std::mutex> lk(g_progMx);
    if (!robot.empty()) g_prog.robot = robot;
    g_prog.stage = stage, g_prog.done = done, g_prog.total = total;
}

// A tag for cached results: the file's path, size and time stamp.
std::string fileTag(const fs::path& p) {
    std::error_code ec;
    auto t = fs::last_write_time(p, ec).time_since_epoch().count();
    auto sz = fs::file_size(p, ec);
    size_t h = std::hash<std::string>{}(fs::absolute(p).string() + "|" + std::to_string((long long)t) + "|" + std::to_string((unsigned long long)sz));
    char tag[24];
    snprintf(tag, sizeof(tag), "%08zx", h & 0xffffffffu);
    return tag;
}

// Runs one of the project's Python tools (tools/<script>) with the project's .venv, hidden, and waits.
// stdout + stderr go to `outFile`. False (err set) if Python is missing, it fails or takes over 3 minutes.
bool runTool(const std::string& script, const std::string& args, const fs::path& outFile, std::string& err) {
    fs::path root = fs::path(paths::appRoot());
    fs::path py = paths::python();
    if (py.empty() || !fs::exists(py)) {
        err = "Electro's Python (python\\ in the app folder, or the project's .venv) is missing, needed for " + script;
        return false;
    }
    SECURITY_ATTRIBUTES sa{sizeof(sa), nullptr, TRUE};
    HANDLE out = CreateFileW(outFile.wstring().c_str(), GENERIC_WRITE, FILE_SHARE_READ, &sa, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (out == INVALID_HANDLE_VALUE) {
        err = "cannot write " + outFile.string();
        return false;
    }
    SIZE_T size = 0;
    InitializeProcThreadAttributeList(nullptr, 1, 0, &size);
    std::vector<char> buf(size);
    auto* attrs = reinterpret_cast<LPPROC_THREAD_ATTRIBUTE_LIST>(buf.data());
    InitializeProcThreadAttributeList(attrs, 1, 0, &size);
    HANDLE inherit[1] = {out};
    UpdateProcThreadAttribute(attrs, 0, PROC_THREAD_ATTRIBUTE_HANDLE_LIST, inherit, sizeof(inherit), nullptr, nullptr);
    STARTUPINFOEXW si{};
    si.StartupInfo.cb = sizeof(si);
    si.StartupInfo.dwFlags = STARTF_USESTDHANDLES;
    si.StartupInfo.hStdOutput = out;
    si.StartupInfo.hStdError = out;
    si.lpAttributeList = attrs;
    PROCESS_INFORMATION pi{};
    std::wstring cmd = widen(quote(py.string()) + " -I " + quote((root / "tools" / script).string()) + " " + args);
    BOOL ok = CreateProcessW(nullptr, cmd.data(), nullptr, nullptr, TRUE, CREATE_NO_WINDOW | EXTENDED_STARTUPINFO_PRESENT, nullptr,
                             root.wstring().c_str(), &si.StartupInfo, &pi);
    DeleteProcThreadAttributeList(attrs);
    CloseHandle(out);
    if (!ok) {
        err = "could not start Python for " + script;
        return false;
    }
    DWORD code = 1;
    if (WaitForSingleObject(pi.hProcess, 180000) != WAIT_OBJECT_0) {
        TerminateProcess(pi.hProcess, 1);
        err = script + " took too long";
    } else GetExitCodeProcess(pi.hProcess, &code);
    CloseHandle(pi.hProcess);
    CloseHandle(pi.hThread);
    if (code != 0 && err.empty()) {
        std::string o = readFile(outFile);
        while (!o.empty() && (o.back() == '\n' || o.back() == '\r')) o.pop_back();
        size_t nl = o.rfind('\n');
        err = nl == std::string::npos ? o : o.substr(nl + 1);
        if (err.empty()) err = script + " failed";
    }
    return code == 0;
}

// The folder of ROS package `name` above `start`: walking up, a folder with a package.xml naming it (or named like
// it, or <name>-master / -main), or a child folder with that name.
fs::path findPackageAbove(const fs::path& start, const std::string& name) {
    std::error_code ec;
    for (fs::path p = start; !p.empty(); p = p.parent_path()) {
        fs::path px = p / "package.xml";
        if (fs::exists(px, ec)) {
            std::string fn = p.filename().string();
            if (fn == name || fn.rfind(name + "-", 0) == 0 || readFile(px).find("<name>" + name + "</name>") != std::string::npos) return p;
        }
        if (fs::is_directory(p / name, ec)) return p / name;
        if (p == p.parent_path()) break;
    }
    return {};
}

// ---- ROS package search: remembered packages, robot folders, scans of folders for package.xml files
std::mutex g_pkgMx;
struct PkgStore {
    bool loaded = false;
    std::map<std::string, std::string> packages;  // name -> folder
    std::vector<std::string> folders;             // robot folders
};
PkgStore g_store;
std::map<std::string, std::map<std::string, std::string>> g_scans;  // scanned root|depth -> (name -> folder)
std::map<std::string, Report> g_reports;                              // robot file -> what was missing

fs::path storeFile() {
    const char* e = std::getenv("BRT_ROS_PACKAGES");
    return e && e[0] ? fs::path(e) : fs::path(userFile("ros_packages.txt"));
}
void loadStoreLocked() {
    if (g_store.loaded) return;
    g_store.loaded = true;
    std::ifstream f(storeFile());
    std::string line;
    while (std::getline(f, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.rfind("package ", 0) == 0) {
            size_t sp = line.find(' ', 8);
            if (sp != std::string::npos) g_store.packages[line.substr(8, sp - 8)] = line.substr(sp + 1);
        } else if (line.rfind("folder ", 0) == 0) {
            g_store.folders.push_back(line.substr(7));
        }
    }
}
void saveStoreLocked() {
    std::ofstream f(storeFile());
    f << "# Electro: ROS packages (package <name> <folder>) and robot folders (folder <path>)\n";
    for (const auto& [n, p] : g_store.packages) f << "package " << n << " " << p << "\n";
    for (const std::string& d : g_store.folders) f << "folder " << d << "\n";
}

// The <name> in a folder's package.xml ("" if none).
std::string packageNameOf(const fs::path& dir) {
    std::error_code ec;
    fs::path px = dir / "package.xml";
    if (!fs::exists(px, ec)) return "";
    std::string t = readFile(px);
    size_t a = t.find("<name>");
    size_t b = a == std::string::npos ? a : t.find("</name>", a);
    if (b == std::string::npos) return "";
    std::string n = t.substr(a + 6, b - a - 6);
    size_t s0 = n.find_first_not_of(" \t\r\n"), s1 = n.find_last_not_of(" \t\r\n");
    return s0 == std::string::npos ? "" : n.substr(s0, s1 - s0 + 1);
}

// Every package.xml under `root` (at most `depth` folders down, a bounded number of entries), cached.
const std::map<std::string, std::string>& scanRootLocked(const fs::path& root, int depth) {
    std::string key = root.lexically_normal().string() + "|" + std::to_string(depth);
    auto it = g_scans.find(key);
    if (it != g_scans.end()) return it->second;
    std::map<std::string, std::string>& found = g_scans[key];
    std::error_code ec;
    if (!fs::is_directory(root, ec)) return found;
    if (std::string n = packageNameOf(root); !n.empty()) found.emplace(n, root.string());
    static const std::set<std::string> skip = {"node_modules", "__pycache__", ".git", "build", "log", "AppData", "$RECYCLE.BIN",
                                               "Windows", "Program Files", "Program Files (x86)", "ProgramData"};
    int budget = 40000;
    for (fs::recursive_directory_iterator d(root, fs::directory_options::skip_permission_denied, ec), end; d != end && budget-- > 0;
         d.increment(ec)) {
        if (ec) break;
        const fs::directory_entry& e = *d;
        std::string fn = e.path().filename().string();
        if (!e.is_directory(ec)) continue;
        if (fn.empty() || fn[0] == '.' || skip.count(fn)) {
            d.disable_recursion_pending();
            continue;
        }
        if (std::string n = packageNameOf(e.path()); !n.empty()) found.emplace(n, e.path().string());
        if (d.depth() + 1 >= depth) d.disable_recursion_pending();
    }
    return found;
}

std::string lookupLocked(const std::string& name, const fs::path& root, int depth) {
    const auto& m = scanRootLocked(root, depth);
    auto it = m.find(name);
    return it == m.end() ? "" : it->second;
}

bool samePath(const fs::path& a, const fs::path& b) {
    std::error_code ec;
    return fs::equivalent(a, b, ec);
}

// [begin, end) of the next element <tag ...>...</tag> (or self-closing) at or after `from`; false if none.
bool nextElement(const std::string& s, const std::string& tag, size_t from, size_t& begin, size_t& end, bool& selfClosing) {
    size_t p = from;
    while ((p = s.find("<" + tag, p)) != std::string::npos) {
        char c = p + tag.size() + 1 < s.size() ? s[p + tag.size() + 1] : '>';
        if (c == ' ' || c == '>' || c == '/' || c == '\t' || c == '\n' || c == '\r') break;
        p += tag.size() + 1;
    }
    if (p == std::string::npos) return false;
    size_t gt = s.find('>', p);
    if (gt == std::string::npos) return false;
    begin = p;
    selfClosing = s[gt - 1] == '/';
    if (selfClosing) {
        end = gt + 1;
        return true;
    }
    size_t close = s.find("</" + tag, gt);
    if (close == std::string::npos) return false;
    end = s.find('>', close);
    if (end == std::string::npos) return false;
    end++;
    return true;
}

std::string attr(const std::string& elem, const std::string& name) {
    size_t p = elem.find(name + "=\"");
    if (p == std::string::npos) return "";
    p += name.size() + 2;
    size_t q = elem.find('"', p);
    return q == std::string::npos ? "" : elem.substr(p, q - p);
}

std::string ext(const std::string& file) { return lower(fs::path(file).extension().string()); }
bool meshSupported(const std::string& file) {
    std::string e = ext(file);
    return e == ".stl" || e == ".obj" || e == ".msh";
}

// The mesh element of a <visual> / <collision> block, or "".
std::string meshOf(const std::string& block) {
    size_t b, e;
    bool sc;
    return nextElement(block, "mesh", 0, b, e, sc) ? block.substr(b, e - b) : "";
}

struct Converted {
    std::string all, error;
    std::vector<std::pair<std::string, std::string>> parts;  // (obj, "r g b a")
};

// Converts the COLLADA files with tools/dae_to_obj.py (one process for all of them; it caches by time stamp).
std::map<std::string, Converted> convertDae(const std::vector<std::string>& files, std::string& err) {
    std::map<std::string, Converted> res;
    if (files.empty()) return res;
    fs::path out = cacheDir() / "dae";
    std::string args = quote(out.string());
    for (const std::string& f : files) args += " " + quote(f);
    fs::path log = cacheDir() / "dae_to_obj.log";
    if (!runTool("dae_to_obj.py", args, log, err)) return res;
    std::istringstream in(readFile(log));
    std::string line;
    while (std::getline(in, line)) {
        // one JSON object per line: {"dae": ..., "all": ..., "parts": [{"obj": ..., "rgba": [..]}]} or {"dae", "error"}
        auto str = [&](const std::string& key, size_t from) -> std::pair<std::string, size_t> {
            size_t k = line.find("\"" + key + "\": \"", from);
            if (k == std::string::npos) return {"", std::string::npos};
            k += key.size() + 5;
            std::string v;
            for (; k < line.size() && line[k] != '"'; k++) {
                if (line[k] == '\\' && k + 1 < line.size()) k++;
                v += line[k];
            }
            return {v, k};
        };
        auto dae = str("dae", 0);
        if (dae.second == std::string::npos) continue;
        Converted c;
        c.error = str("error", 0).first;
        c.all = str("all", 0).first;
        size_t p = 0;
        while (true) {
            auto o = str("obj", p);
            if (o.second == std::string::npos) break;
            size_t r = line.find("\"rgba\": [", o.second);
            size_t re = r == std::string::npos ? r : line.find(']', r);
            std::string rgba = r == std::string::npos ? "0.75 0.75 0.75 1" : line.substr(r + 9, re - r - 9);
            std::replace(rgba.begin(), rgba.end(), ',', ' ');
            c.parts.emplace_back(o.first, rgba);
            p = re == std::string::npos ? o.second : re;
        }
        if (!c.all.empty()) touch(c.all);
        for (const auto& part : c.parts) touch(part.first);
        res[fs::path(dae.first).lexically_normal().generic_string()] = c;
    }
    return res;
}

}  // namespace

bool isUrdf(const std::string& path) { return endsWith(lower(path), ".urdf"); }

Progress progress() {
    std::lock_guard<std::mutex> lk(g_progMx);
    return g_prog;
}

std::string cacheFolder() { return cacheDir().string(); }

uint64_t cacheBytes(int* files) {
    std::error_code ec;
    uint64_t total = 0;
    int n = 0;
    for (auto it = fs::recursive_directory_iterator(cacheDir(), ec); !ec && it != fs::recursive_directory_iterator(); it.increment(ec))
        if (it->is_regular_file(ec)) total += it->file_size(ec), n++;
    if (files) *files = n;
    return total;
}

uint64_t cleanCache(int maxAgeDays, uint64_t maxBytes) {
    std::error_code ec;
    struct Entry {
        fs::path p;
        fs::file_time_type t;
        uint64_t size;
    };
    std::vector<Entry> all;
    for (auto it = fs::recursive_directory_iterator(cacheDir(), ec); !ec && it != fs::recursive_directory_iterator(); it.increment(ec))
        if (it->is_regular_file(ec)) all.push_back({it->path(), it->last_write_time(ec), it->file_size(ec)});
    std::sort(all.begin(), all.end(), [](const Entry& a, const Entry& b) { return a.t < b.t; });  // oldest first
    uint64_t total = 0, freed = 0;
    for (const Entry& e : all) total += e.size;
    auto cutoff = fs::file_time_type::clock::now() - std::chrono::hours(24 * std::max(maxAgeDays, 1));
    for (const Entry& e : all) {
        if (e.t >= cutoff && total <= maxBytes) break;
        if (fs::remove(e.p, ec)) total -= e.size, freed += e.size;
    }
    return freed;
}

uint64_t clearCache() {
    uint64_t before = cacheBytes();
    std::error_code ec;
    for (const auto& e : fs::directory_iterator(cacheDir(), ec)) fs::remove_all(e.path(), ec);
    return before - std::min(before, cacheBytes());
}
bool isXacro(const std::string& path) { return endsWith(lower(path), ".xacro"); }

std::atomic<int> g_collisionDetail{2};
void setCollisionDetail(int detail) { g_collisionDetail = std::clamp(detail, 0, 3); }

std::string findPackage(const std::string& name, const std::string& fromDir) {
    if (name.empty()) return "";
    std::error_code ec;
    std::lock_guard<std::mutex> lk(g_pkgMx);
    loadStoreLocked();
    auto remember = [&](const std::string& folder) {
        g_store.packages[name] = folder;
        saveStoreLocked();
        return folder;
    };
    // 1. remembered (still there)
    if (auto it = g_store.packages.find(name); it != g_store.packages.end() && fs::is_directory(it->second, ec)) return it->second;
    fs::path from = fs::absolute(fs::path(fromDir), ec);
    // 2. above the file
    if (fs::path p = findPackageAbove(from, name); !p.empty()) return p.string();
    // 3. near it: the folder two levels above (not the drive's root or the home folder itself), a few levels down
    {
        const char* home = std::getenv("USERPROFILE");
        fs::path top = from;
        for (int i = 0; i < 2; i++) {
            fs::path up = top.parent_path();
            if (up.empty() || up == up.root_path() || (home && samePath(up, home)) || up == top) break;
            top = up;
        }
        if (!(home && samePath(top, home)) && top != top.root_path())
            if (std::string f = lookupLocked(name, top, 4); !f.empty()) return remember(f);
    }
    // 4. robot folders, then ROS's package paths
    for (const std::string& d : g_store.folders)
        if (std::string f = lookupLocked(name, d, 5); !f.empty()) return remember(f);
    auto split = [](const char* v) {
        std::vector<std::string> out;
        std::string s = v ? v : "", cur;
        for (char c : s) {
            if (c == ';') {
                if (!cur.empty()) out.push_back(cur);
                cur.clear();
            } else cur += c;
        }
        if (!cur.empty()) out.push_back(cur);
        return out;
    };
    for (const std::string& d : split(std::getenv("ROS_PACKAGE_PATH")))
        if (std::string f = lookupLocked(name, d, 3); !f.empty()) return remember(f);
    for (const std::string& d : split(std::getenv("AMENT_PREFIX_PATH")))
        if (fs::path f = fs::path(d) / "share" / name; fs::exists(f / "package.xml", ec)) return remember(f.string());
    return "";
}

std::vector<std::string> missingPackages(const std::string& robotFile) {
    std::string t = readFile(robotFile);
    std::set<std::string> names;
    for (const char* key : {"package://", "$(find "}) {
        size_t p = 0, kl = strlen(key);
        while ((p = t.find(key, p)) != std::string::npos) {
            p += kl;
            size_t e = p;
            while (e < t.size() && t[e] != '/' && t[e] != ')' && t[e] != '"' && t[e] != '\\' && !isspace((unsigned char)t[e])) e++;
            if (e > p && t.find("$(", p) != p) names.insert(t.substr(p, e - p));  // (skip $(find $(arg x)))
            p = e;
        }
    }
    std::vector<std::string> out;
    std::string dir = fs::absolute(fs::path(robotFile)).parent_path().string();
    for (const std::string& n : names)
        if (findPackage(n, dir).empty()) out.push_back(n);
    return out;
}

bool locatePackage(const std::string& name, const std::string& folder, std::string& msg) {
    std::error_code ec;
    if (folder.empty() || !fs::is_directory(folder, ec)) {
        msg = "not a folder: " + folder;
        return false;
    }
    std::lock_guard<std::mutex> lk(g_pkgMx);
    loadStoreLocked();
    std::string found;
    if (packageNameOf(folder) == name || fs::path(folder).filename().string() == name) found = folder;
    else {
        g_scans.erase(fs::path(folder).lexically_normal().string() + "|6");  // (rescan: the user may have just unpacked it)
        found = lookupLocked(name, folder, 6);
    }
    if (std::find(g_store.folders.begin(), g_store.folders.end(), folder) == g_store.folders.end() && found != folder)
        g_store.folders.push_back(folder);
    if (found.empty()) {
        saveStoreLocked();
        msg = "No package.xml in " + folder + " names the package '" + name + "'";
        return false;
    }
    g_store.packages[name] = found;
    saveStoreLocked();
    msg = "ROS package '" + name + "' is " + found;
    return true;
}

std::vector<std::string> robotFolders() {
    std::lock_guard<std::mutex> lk(g_pkgMx);
    loadStoreLocked();
    return g_store.folders;
}
void addRobotFolder(const std::string& folder) {
    std::lock_guard<std::mutex> lk(g_pkgMx);
    loadStoreLocked();
    if (std::find(g_store.folders.begin(), g_store.folders.end(), folder) == g_store.folders.end()) g_store.folders.push_back(folder);
    saveStoreLocked();
}
void removeRobotFolder(const std::string& folder) {
    std::lock_guard<std::mutex> lk(g_pkgMx);
    loadStoreLocked();
    g_store.folders.erase(std::remove(g_store.folders.begin(), g_store.folders.end(), folder), g_store.folders.end());
    saveStoreLocked();
}

Report report(const std::string& robotFile) {
    std::lock_guard<std::mutex> lk(g_pkgMx);
    auto it = g_reports.find(fs::absolute(fs::path(robotFile)).lexically_normal().generic_string());
    return it == g_reports.end() ? Report{} : it->second;
}

std::string prepare(const std::string& path, std::string& warnings, std::string& err) {
    if (!fs::exists(path)) {
        err = "cannot open " + path;
        return "";
    }
    fs::path dir = fs::absolute(fs::path(path)).parent_path();
    std::string reportKey = fs::absolute(fs::path(path)).lexically_normal().generic_string();
    Report rep;
    auto storeReport = [&] {
        std::lock_guard<std::mutex> lk(g_pkgMx);
        g_reports[reportKey] = rep;
    };
    std::string stem = fs::path(path).stem().string();
    if (endsWith(lower(stem), ".urdf")) stem.resize(stem.size() - 5);
    std::string s;
    if (isXacro(path)) {
        // ROS xacro template -> plain URDF (tools/xacro_expand.py, cached per file version)
        // xacro arguments: BRT_XACRO_ARGS="name:=value ..." (tests, until the import lets you choose them)
        std::string xargs;
        if (const char* xa = std::getenv("BRT_XACRO_ARGS")) {
            std::istringstream in(xa);
            std::string a;
            while (in >> a) xargs += " " + quote(a);
        }
        char argTag[16];
        snprintf(argTag, sizeof(argTag), "%08zx", std::hash<std::string>{}(xargs) & 0xffffffffu);
        fs::path expanded = cacheDir() / (stem + "_" + fileTag(path) + "_" + argTag + "_xacro.urdf");
        if (fs::exists(expanded)) touch(expanded);
        else {
            setProgress(fs::path(path).filename().string(), "Expanding xacro");
            // $(find <pkg>): the script looks above the file itself; packages it cannot find there are looked up here
            // (the full search) and passed to it, then it runs again
            fs::path log = cacheDir() / "xacro.log";
            std::string pkgArgs;
            for (int attempt = 0;; attempt++) {
                std::string e;
                if (runTool("xacro_expand.py", quote(path) + " " + quote(expanded.string()) + xargs + pkgArgs, log, e)) break;
                size_t a = e.find("ROS package '");
                size_t b = a == std::string::npos ? a : e.find('\'', a + 13);
                std::string pkg = b == std::string::npos ? "" : e.substr(a + 13, b - a - 13);
                std::string where = pkg.empty() || attempt >= 8 ? "" : findPackage(pkg, dir.string());
                if (where.empty()) {
                    if (!pkg.empty()) rep.missingPackages.push_back(pkg), storeReport();
                    err = pkg.empty() ? "xacro: " + e
                                      : "the ROS package '" + pkg + "' (needed by this xacro file) was not found. Import it again "
                                        "and pick the package's folder when Electro asks, or add its folder to your robot folders";
                    return "";
                }
                pkgArgs += " " + quote("--pkg=" + pkg + "=" + where);
            }
        }
        s = readFile(expanded);
        warnings += xargs.empty() ? "Expanded from xacro (default arguments). " : "Expanded from xacro (arguments:" + xargs + "). ";
    } else {
        s = readFile(path);
    }
    int droppedVisuals = 0, addedCollisions = 0, converted = 0;
    std::set<std::string> missingPkgs;

    // ---- mesh paths -> absolute
    size_t p = 0;
    while ((p = s.find("filename=\"", p)) != std::string::npos) {
        size_t a = p + 10, b = s.find('"', a);
        if (b == std::string::npos) break;
        std::string f = s.substr(a, b - a);
        fs::path abs;
        if (f.rfind("package://", 0) == 0) {
            std::string rest = f.substr(10);
            size_t slash = rest.find('/');
            std::string pkg = rest.substr(0, slash);
            std::string root = findPackage(pkg, dir.string());
            if (root.empty()) missingPkgs.insert(pkg);
            else abs = fs::path(root) / (slash == std::string::npos ? "" : rest.substr(slash + 1));
        } else if (f.rfind("file://", 0) == 0) {
            abs = f.substr(7);
        } else {
            abs = fs::path(f).is_absolute() ? fs::path(f) : dir / f;
        }
        std::string nf = abs.empty() ? f : abs.lexically_normal().generic_string();
        s.replace(a, b - a, nf);
        p = a + nf.size();
    }
    // ---- parts whose mesh file is missing (package not found, or the file is not there) are left out: the robot
    // still loads, and report() lists them
    {
        std::string kept;
        size_t pos0 = 0, b0, e0;
        bool sc0;
        while (nextElement(s, "link", pos0, b0, e0, sc0)) {
            kept += s.substr(pos0, b0 - pos0);
            std::string blk = s.substr(b0, e0 - b0);
            pos0 = e0;
            std::string linkName = attr(blk.substr(0, blk.find('>')), "name");
            for (const char* tag : {"visual", "collision"}) {
                size_t vp = 0, vb, ve;
                bool vsc;
                while (nextElement(blk, tag, vp, vb, ve, vsc)) {
                    std::string mesh = meshOf(blk.substr(vb, ve - vb));
                    std::string f = mesh.empty() ? "" : attr(mesh, "filename");
                    std::error_code ec;
                    if (!f.empty() && !fs::exists(fs::path(f), ec)) {
                        if (tag[0] == 'v') rep.missingParts.push_back(linkName + ": " + f);
                        else rep.missingCollisions++;
                        blk.erase(vb, ve - vb);
                        vp = vb;
                    } else vp = ve;
                }
            }
            kept += blk;
        }
        kept += s.substr(pos0);
        s.swap(kept);
        rep.missingPackages.assign(missingPkgs.begin(), missingPkgs.end());
        if (!rep.missingParts.empty() || rep.missingCollisions) {
            warnings += std::to_string(rep.missingParts.size()) + " part(s) left out: ";
            if (!missingPkgs.empty()) {
                warnings += "ROS package";
                for (const std::string& n : missingPkgs) warnings += " '" + n + "'";
                warnings += " not found (Robots page: Locate). ";
            } else warnings += "mesh file(s) not found. ";
        }
        storeReport();
    }

    // ---- COLLADA meshes -> OBJ (one per material, plus one with everything for collisions)
    std::vector<std::string> daes;
    p = 0;
    while ((p = s.find("filename=\"", p)) != std::string::npos) {
        size_t a = p + 10, b = s.find('"', a);
        std::string f = s.substr(a, b - a);
        if (ext(f) == ".dae" && fs::exists(f) && std::find(daes.begin(), daes.end(), f) == daes.end()) daes.push_back(f);
        p = b;
    }
    std::string daeErr;
    if (!daes.empty()) setProgress(fs::path(path).filename().string(), "Converting COLLADA meshes", 0, (int)daes.size());
    std::map<std::string, Converted> conv = convertDae(daes, daeErr);
    auto convOf = [&](const std::string& file) -> const Converted* {
        auto it = conv.find(fs::path(file).lexically_normal().generic_string());
        return it != conv.end() && it->second.error.empty() && !it->second.parts.empty() ? &it->second : nullptr;
    };

    // ---- links: collisions for links without any, converted COLLADA visuals, unreadable meshes dropped
    std::string out;
    size_t pos = 0, lb, le;
    bool sc;
    while (nextElement(s, "link", pos, lb, le, sc)) {
        out += s.substr(pos, lb - pos);
        std::string blk = s.substr(lb, le - lb);
        pos = le;
        if (!sc) {
            size_t vp, vb, ve;
            bool vsc;
            // (a) collisions copied from the visuals (COLLADA: its all-in-one OBJ)
            if (blk.find("<collision") == std::string::npos) {
                std::string cols;
                vp = 0;
                while (nextElement(blk, "visual", vp, vb, ve, vsc)) {
                    std::string v = blk.substr(vb, ve - vb);
                    vp = ve;
                    size_t gb, ge, ob, oe;
                    bool gsc, osc;
                    if (!nextElement(v, "geometry", 0, gb, ge, gsc)) continue;
                    std::string g = v.substr(gb, ge - gb), mesh = meshOf(g);
                    if (!mesh.empty() && !meshSupported(attr(mesh, "filename"))) {
                        const Converted* c = convOf(attr(mesh, "filename"));
                        if (!c) continue;
                        size_t fp = g.find(attr(mesh, "filename"));
                        g.replace(fp, attr(mesh, "filename").size(), c->all);
                    }
                    std::string c = "<collision>";
                    if (nextElement(v, "origin", 0, ob, oe, osc)) c += v.substr(ob, oe - ob);
                    cols += c + g + "</collision>\n";
                    addedCollisions++;
                }
                size_t close = blk.rfind("</link");
                if (!cols.empty() && close != std::string::npos) blk.insert(close, cols);
            }
            // (b) COLLADA visuals -> one visual per material, with its color
            vp = 0;
            while (nextElement(blk, "visual", vp, vb, ve, vsc)) {
                std::string v = blk.substr(vb, ve - vb), mesh = meshOf(v);
                std::string file = mesh.empty() ? "" : attr(mesh, "filename");
                if (mesh.empty() || meshSupported(file)) {
                    vp = ve;
                    continue;
                }
                std::string rep;
                if (const Converted* c = convOf(file)) {
                    size_t ob, oe;
                    bool osc;
                    std::string origin = nextElement(v, "origin", 0, ob, oe, osc) ? v.substr(ob, oe - ob) : "";
                    std::string scale = attr(mesh, "scale");
                    for (const auto& [obj, rgba] : c->parts)
                        rep += "<visual>" + origin + "<geometry><mesh filename=\"" + obj + "\"" +
                               (scale.empty() ? "" : " scale=\"" + scale + "\"") + "/></geometry><material name=\"dae" +
                               std::to_string(converted++) + "\"><color rgba=\"" + rgba + "\"/></material></visual>\n";
                } else droppedVisuals++;
                blk.replace(vb, ve - vb, rep);
                vp = vb + rep.size();
            }
            // (c) COLLADA collisions -> the all-in-one OBJ; other unreadable ones dropped
            vp = 0;
            while (nextElement(blk, "collision", vp, vb, ve, vsc)) {
                std::string v = blk.substr(vb, ve - vb), mesh = meshOf(v);
                std::string file = mesh.empty() ? "" : attr(mesh, "filename");
                if (mesh.empty() || meshSupported(file)) {
                    vp = ve;
                    continue;
                }
                if (const Converted* c = convOf(file)) {
                    v.replace(v.find(file), file.size(), c->all);
                    blk.replace(vb, ve - vb, v);
                    vp = vb + v.size();
                } else {
                    blk.erase(vb, ve - vb);
                    vp = vb;
                }
            }
        }
        out += blk;
    }
    out += s.substr(pos);
    s.swap(out);

    // ---- collision meshes -> optimized convex pieces (all parts in parallel; cached per mesh file and detail)
    if (int detail = g_collisionDetail.load(); detail > 0) {
        std::vector<std::string> files;
        size_t cp = 0, cb, ce;
        bool csc;
        while (nextElement(s, "collision", cp, cb, ce, csc)) {
            std::string mesh = meshOf(s.substr(cb, ce - cb));
            cp = ce;
            std::string f = mesh.empty() ? "" : attr(mesh, "filename");
            if (!f.empty() && (ext(f) == ".stl" || ext(f) == ".obj") && std::find(files.begin(), files.end(), f) == files.end())
                files.push_back(f);
        }
        std::map<std::string, std::vector<std::string>> pieces;
        cdecomp::Params prm = cdecomp::preset(detail);
        std::string dir = (cacheDir() / "collision").string();
        size_t threads = std::max(1u, std::thread::hardware_concurrency());
        std::atomic<int> doneMeshes{0};
        std::string robotName = fs::path(path).filename().string();
        if (!files.empty()) setProgress(robotName, "Splitting collision meshes", 0, (int)files.size());
        for (size_t i = 0; i < files.size(); i += threads) {
            std::vector<std::future<std::vector<std::string>>> jobs;
            for (size_t k = i; k < std::min(files.size(), i + threads); k++)
                jobs.push_back(std::async(std::launch::async, [&, k] {
                    std::string e;
                    auto r = cdecomp::decomposeFile(files[k], prm, dir, e);
                    setProgress("", "Splitting collision meshes", ++doneMeshes, (int)files.size());
                    return r;
                }));
            for (size_t k = i; k < std::min(files.size(), i + threads); k++) pieces[files[k]] = jobs[k - i].get();
        }
        int split = 0, total = 0;
        std::string rebuilt;
        size_t pos2 = 0;
        cp = 0;
        while (nextElement(s, "collision", cp, cb, ce, csc)) {
            std::string blk = s.substr(cb, ce - cb), mesh = meshOf(blk);
            cp = ce;
            std::string f = mesh.empty() ? "" : attr(mesh, "filename");
            auto it = f.empty() ? pieces.end() : pieces.find(f);
            if (it == pieces.end() || it->second.empty()) continue;
            size_t ob, oe;
            bool osc;
            std::string origin = nextElement(blk, "origin", 0, ob, oe, osc) ? blk.substr(ob, oe - ob) : "";
            std::string scale = attr(mesh, "scale"), rep;
            for (const std::string& piece : it->second)
                rep += "<collision>" + origin + "<geometry><mesh filename=\"" + piece + "\"" +
                       (scale.empty() ? "" : " scale=\"" + scale + "\"") + "/></geometry></collision>\n";
            rebuilt += s.substr(pos2, cb - pos2) + rep;
            pos2 = ce;
            split++, total += (int)it->second.size();
        }
        if (split) {
            rebuilt += s.substr(pos2);
            s.swap(rebuilt);
            warnings += std::to_string(split) + " collision mesh(es) split into " + std::to_string(total) + " convex pieces. ";
        }
    }

    // ---- compiler options right after <robot ...>
    size_t rb, re;
    bool rsc;
    if (!nextElement(s, "robot", 0, rb, re, rsc) || rsc) {
        err = "no <robot> element: not a URDF file";
        return "";
    }
    size_t gt = s.find('>', rb);
    s.insert(gt + 1, "\n  <mujoco><compiler strippath=\"false\" discardvisual=\"false\" fusestatic=\"false\" "
                     "boundmass=\"0.001\" boundinertia=\"1e-6\"/></mujoco>\n");

    if (!daes.empty() && daeErr.empty())
        warnings += std::to_string(daes.size()) + " COLLADA mesh(es) converted to OBJ. ";
    if (!daeErr.empty()) warnings += "COLLADA conversion failed (" + daeErr + "). ";
    if (droppedVisuals)
        warnings += std::to_string(droppedVisuals) + " visual mesh(es) skipped (format MuJoCo cannot read). ";
    if (addedCollisions) warnings += std::to_string(addedCollisions) + " collision shape(s) made from the visuals. ";

    fs::path outPath = cacheDir() / (stem + "_" + fileTag(path) + ".urdf");
    {  // earlier prepared copies of a file of this name (an older version of it): stale (an hour old: not in use)
        std::error_code ec;
        auto hourAgo = fs::file_time_type::clock::now() - std::chrono::hours(1);
        for (const auto& e : fs::directory_iterator(cacheDir(), ec)) {
            std::string n = e.path().filename().string();
            bool same = n.size() == stem.size() + 14 && n.rfind(stem + "_", 0) == 0 && endsWith(n, ".urdf") &&
                        n.find("_xacro") == std::string::npos;
            if (same && e.path() != outPath && e.last_write_time(ec) < hourAgo) fs::remove(e.path(), ec);
        }
    }
    setProgress("", "", 0, 0);
    std::ofstream o(outPath, std::ios::binary);
    if (!o) {
        err = "cannot write " + outPath.string();
        return "";
    }
    o << s;
    return outPath.string();
}

}  // namespace urdf
