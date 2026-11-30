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
#include <cctype>
#include <future>
#include <thread>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <map>
#include <sstream>
#include <vector>

#ifndef BRT_PROJECT_ROOT
#define BRT_PROJECT_ROOT "."
#endif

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
    fs::path c = fs::temp_directory_path(ec) / "blender_rt_urdf";
    fs::create_directories(c, ec);
    return c;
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
    fs::path root = fs::path(BRT_PROJECT_ROOT);
    fs::path py = root / ".venv" / "Scripts" / "python.exe";
    if (!fs::exists(py)) {
        err = "the project's Python (.venv) is missing, needed for " + script;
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

// The folder of ROS package `name`: walking up from `start`, a folder with a package.xml naming it (or named like
// it, or <name>-master / -main), or a child folder with that name.
fs::path findPackage(const fs::path& start, const std::string& name) {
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
        res[fs::path(dae.first).lexically_normal().generic_string()] = c;
    }
    return res;
}

}  // namespace

bool isUrdf(const std::string& path) { return endsWith(lower(path), ".urdf"); }
bool isXacro(const std::string& path) { return endsWith(lower(path), ".xacro"); }

std::atomic<int> g_collisionDetail{2};
void setCollisionDetail(int detail) { g_collisionDetail = std::clamp(detail, 0, 3); }

std::string prepare(const std::string& path, std::string& warnings, std::string& err) {
    if (!fs::exists(path)) {
        err = "cannot open " + path;
        return "";
    }
    fs::path dir = fs::absolute(fs::path(path)).parent_path();
    std::string stem = fs::path(path).stem().string();
    if (endsWith(lower(stem), ".urdf")) stem.resize(stem.size() - 5);
    std::string s;
    if (isXacro(path)) {
        // ROS xacro template -> plain URDF (tools/xacro_expand.py, cached per file version)
        fs::path expanded = cacheDir() / (stem + "_" + fileTag(path) + "_xacro.urdf");
        if (!fs::exists(expanded)) {
            fs::path log = cacheDir() / "xacro.log";
            std::string e;
            if (!runTool("xacro_expand.py", quote(path) + " " + quote(expanded.string()), log, e)) {
                err = "xacro: " + e;
                return "";
            }
        }
        s = readFile(expanded);
        warnings += "Expanded from xacro (default arguments). ";
    } else {
        s = readFile(path);
    }
    int droppedVisuals = 0, addedCollisions = 0, converted = 0;
    std::string missingPkg;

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
            fs::path root = findPackage(dir, pkg);
            if (root.empty()) missingPkg = pkg;
            else abs = root / (slash == std::string::npos ? "" : rest.substr(slash + 1));
        } else if (f.rfind("file://", 0) == 0) {
            abs = f.substr(7);
        } else {
            abs = fs::path(f).is_absolute() ? fs::path(f) : dir / f;
        }
        std::string nf = abs.empty() ? f : abs.lexically_normal().generic_string();
        s.replace(a, b - a, nf);
        p = a + nf.size();
    }
    if (!missingPkg.empty()) {
        err = "mesh paths use package://" + missingPkg + "/, and no folder of that ROS package was found above the file";
        return "";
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
        for (size_t i = 0; i < files.size(); i += threads) {
            std::vector<std::future<std::vector<std::string>>> jobs;
            for (size_t k = i; k < std::min(files.size(), i + threads); k++)
                jobs.push_back(std::async(std::launch::async, [&, k] {
                    std::string e;
                    return cdecomp::decomposeFile(files[k], prm, dir, e);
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
    std::ofstream o(outPath, std::ios::binary);
    if (!o) {
        err = "cannot write " + outPath.string();
        return "";
    }
    o << s;
    return outPath.string();
}

}  // namespace urdf
