#include "urdf_fix.h"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <vector>

namespace fs = std::filesystem;

namespace urdf {
namespace {

std::string lower(std::string s) {
    for (char& c : s) c = (char)std::tolower((unsigned char)c);
    return s;
}

bool endsWith(const std::string& s, const std::string& e) { return s.size() >= e.size() && s.compare(s.size() - e.size(), e.size(), e) == 0; }

// The folder of ROS package `name`: walking up from `start`, a folder with a package.xml naming it (or named like
// it), or a child folder with that name.
fs::path findPackage(const fs::path& start, const std::string& name) {
    std::error_code ec;
    for (fs::path p = start; !p.empty(); p = p.parent_path()) {
        fs::path px = p / "package.xml";
        if (fs::exists(px, ec)) {
            std::ifstream f(px);
            std::stringstream ss;
            ss << f.rdbuf();
            if (p.filename() == name || ss.str().find("<name>" + name + "</name>") != std::string::npos) return p;
        }
        if (fs::is_directory(p / name, ec)) return p / name;
        // ROS 1 repositories are often checked out as <name>-master / <name>-main
        std::string fn = p.filename().string();
        if (fn.rfind(name + "-", 0) == 0 && fs::exists(px, ec)) return p;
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

bool meshSupported(const std::string& file) {
    std::string e = lower(fs::path(file).extension().string());
    return e == ".stl" || e == ".obj" || e == ".msh";
}

}  // namespace

bool isUrdf(const std::string& path) { return endsWith(lower(path), ".urdf"); }
bool isXacro(const std::string& path) { return endsWith(lower(path), ".xacro"); }

std::string prepare(const std::string& path, std::string& warnings, std::string& err) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        err = "cannot open " + path;
        return "";
    }
    std::stringstream ss;
    ss << in.rdbuf();
    std::string s = ss.str();
    fs::path dir = fs::absolute(fs::path(path)).parent_path();
    int unresolved = 0, droppedVisuals = 0, addedCollisions = 0;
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
            if (root.empty()) {
                unresolved++;
                missingPkg = pkg;
            } else abs = root / (slash == std::string::npos ? "" : rest.substr(slash + 1));
        } else if (f.rfind("file://", 0) == 0) {
            abs = f.substr(7);
        } else {
            abs = fs::path(f).is_absolute() ? fs::path(f) : dir / f;
        }
        std::string nf = abs.empty() ? f : abs.lexically_normal().generic_string();
        s.replace(a, b - a, nf);
        p = a + nf.size();
    }
    if (unresolved) {
        err = "mesh paths use package://" + missingPkg + "/, and no folder of that ROS package was found above the file";
        return "";
    }

    // ---- links: drop unreadable visual meshes, add collision copies of visuals
    std::string out;
    size_t pos = 0, lb, le;
    bool sc;
    while (nextElement(s, "link", pos, lb, le, sc)) {
        out += s.substr(pos, lb - pos);
        std::string blk = s.substr(lb, le - lb);
        pos = le;
        if (!sc) {
            // visuals with meshes MuJoCo cannot load
            size_t vp = 0, vb, ve;
            bool vsc;
            while (nextElement(blk, "visual", vp, vb, ve, vsc)) {
                std::string v = blk.substr(vb, ve - vb);
                size_t mb, me;
                bool msc;
                if (nextElement(v, "mesh", 0, mb, me, msc) && !meshSupported(attr(v.substr(mb, me - mb), "filename"))) {
                    blk.erase(vb, ve - vb);
                    droppedVisuals++;
                    vp = vb;
                } else vp = ve;
            }
            bool hasCollision = blk.find("<collision") != std::string::npos;
            if (!hasCollision) {
                std::string cols;
                vp = 0;
                while (nextElement(blk, "visual", vp, vb, ve, vsc)) {
                    std::string v = blk.substr(vb, ve - vb);
                    vp = ve;
                    size_t gb, ge, ob, oe;
                    bool gsc, osc;
                    if (!nextElement(v, "geometry", 0, gb, ge, gsc)) continue;
                    std::string c = "<collision>";
                    if (nextElement(v, "origin", 0, ob, oe, osc)) c += v.substr(ob, oe - ob);
                    c += v.substr(gb, ge - gb) + "</collision>\n";
                    cols += c;
                    addedCollisions++;
                }
                size_t close = blk.rfind("</link");
                if (!cols.empty() && close != std::string::npos) blk.insert(close, cols);
            }
        }
        out += blk;
    }
    out += s.substr(pos);
    s.swap(out);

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

    if (droppedVisuals)
        warnings += std::to_string(droppedVisuals) + " visual mesh(es) skipped (MuJoCo reads STL / OBJ, not COLLADA .dae). ";
    if (addedCollisions) warnings += std::to_string(addedCollisions) + " collision shape(s) made from the visuals. ";

    std::error_code ec;
    fs::path cache = fs::temp_directory_path(ec) / "blender_rt_urdf";
    fs::create_directories(cache, ec);
    size_t h = std::hash<std::string>{}(fs::absolute(fs::path(path)).string());
    char tag[24];
    snprintf(tag, sizeof(tag), "_%08zx", h & 0xffffffffu);
    fs::path outPath = cache / (fs::path(path).stem().string() + tag + ".urdf");
    std::ofstream o(outPath, std::ios::binary);
    if (!o) {
        err = "cannot write " + outPath.string();
        return "";
    }
    o << s;
    return outPath.string();
}

}  // namespace urdf
