#include "robot_profile.h"

#include "paths.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>

namespace fs = std::filesystem;
using json = nlohmann::ordered_json;

namespace profiles {

std::string folder() {
    const char* env = std::getenv("BRT_PROFILES");
    if (env && env[0]) return env;
    return (fs::path(paths::appRoot()) / "profiles").string();
}

std::string robotKey(const std::string& robotPath) {
    std::error_code ec;
    fs::path root = fs::weakly_canonical(fs::path(paths::appRoot()), ec);
    fs::path p = fs::path(robotPath);
    if (p.is_relative()) p = fs::path(paths::appRoot()) / p;
    p = fs::weakly_canonical(p, ec).lexically_normal();
    fs::path rel = p.lexically_relative(root);
    std::string s = (!rel.empty() && rel.native()[0] != '.') ? rel.generic_string() : p.generic_string();
    for (char& c : s) c = (char)std::tolower((unsigned char)c);
    return s;
}

namespace {

// The "robot" value written to a new profile: relative to the project when inside it.
std::string robotField(const std::string& robotPath) {
    std::error_code ec;
    fs::path root = fs::weakly_canonical(fs::path(paths::appRoot()), ec);
    fs::path p = fs::path(robotPath);
    if (p.is_relative()) p = fs::path(paths::appRoot()) / p;
    p = fs::weakly_canonical(p, ec).lexically_normal();
    fs::path rel = p.lexically_relative(root);
    return (!rel.empty() && rel.native()[0] != '.') ? rel.generic_string() : p.generic_string();
}

std::vector<std::string> strings(const json& j) {
    std::vector<std::string> out;
    if (j.is_array())
        for (const auto& v : j)
            if (v.is_string()) out.push_back(v.get<std::string>());
    return out;
}

}  // namespace

std::string fileFor(const std::string& robotPath) {
    std::string key = robotKey(robotPath);
    std::error_code ec;
    std::vector<fs::path> files;
    for (const auto& e : fs::directory_iterator(folder(), ec))
        if (e.is_regular_file() && e.path().extension() == ".json") files.push_back(e.path());
    std::sort(files.begin(), files.end());
    for (const fs::path& f : files) {
        try {
            std::ifstream in(f);
            json d = json::parse(in);
            if (d.contains("robot") && d["robot"].is_string() && robotKey(d["robot"].get<std::string>()) == key)
                return f.string();
        } catch (...) {
        }
    }
    return "";
}

bool load(const std::string& robotPath, RobotProfile& p, std::string& file, std::string& err) {
    file = fileFor(robotPath);
    if (file.empty()) return false;
    json d;
    try {
        std::ifstream in(file);
        d = json::parse(in);
    } catch (const std::exception& e) {
        err = fs::path(file).filename().string() + ": " + e.what();
        return false;
    }
    RobotProfile q;
    if (d.contains("base") && d["base"].is_object()) {
        q.floating = d["base"].value("floating", true);
        q.baseBody = d["base"].value("body", "");
    }
    if (d.contains("default_pose") && d["default_pose"].is_object()) {
        const json& dp = d["default_pose"];
        q.keyframe = dp.value("keyframe", "");
        if (dp.contains("joints") && dp["joints"].is_object())
            for (auto& [k, v] : dp["joints"].items())
                if (v.is_number()) q.poseJoints.push_back({k, v.get<float>()});
    }
    if (d.contains("groups") && d["groups"].is_object())
        for (auto& [k, v] : d["groups"].items()) {
            if (!v.is_object()) continue;
            RobotProfile::Group g;
            g.name = k;
            g.control = v.value("control", "position");
            if (v.contains("joints")) g.joints = strings(v["joints"]);
            q.groups.push_back(g);
        }
    if (d.contains("parts") && d["parts"].is_object())
        for (auto& [k, v] : d["parts"].items()) {
            if (!v.is_object()) continue;
            RobotProfile::Part pt;
            pt.name = k;
            if (v.contains("bodies")) {
                if (v["bodies"].is_string()) pt.bodiesPattern = v["bodies"].get<std::string>();
                else pt.bodies = strings(v["bodies"]);
            }
            if (v.contains("geoms")) {
                if (v["geoms"].is_string()) pt.geomsPattern = v["geoms"].get<std::string>();
                else pt.geoms = strings(v["geoms"]);
            }
            if (v.contains("exclude")) pt.exclude = strings(v["exclude"]);
            q.parts.push_back(pt);
        }
    // (what the file offers comes from a guess: kept)
    q.keyframes = p.keyframes, q.bodies = p.bodies, q.actuatedJoints = p.actuatedJoints;
    p = std::move(q);
    return true;
}

bool save(const std::string& robotPath, const RobotProfile& p, std::string& file, std::string& err) {
    std::error_code ec;
    fs::create_directories(folder(), ec);
    file = fileFor(robotPath);
    json d;
    if (!file.empty()) {  // (keeps what this editor does not know about: comments...)
        try {
            std::ifstream in(file);
            d = json::parse(in);
        } catch (...) {
            d = json::object();
        }
    } else {
        fs::path rp(robotPath);
        std::string stem = rp.parent_path().filename().string() + "_" + rp.stem().string();
        for (char& c : stem)
            if (!std::isalnum((unsigned char)c) && c != '-' && c != '_') c = '_';
        fs::path f = fs::path(folder()) / (stem + ".json");
        for (int k = 2; fs::exists(f, ec); k++) f = fs::path(folder()) / (stem + "_" + std::to_string(k) + ".json");
        file = f.string();
        d = json::object();
    }
    d["format"] = 1;
    if (!d.contains("robot")) d["robot"] = robotField(robotPath);
    d["base"] = json{{"body", p.baseBody}, {"floating", p.floating}};
    json pose = json::object();
    if (!p.keyframe.empty()) pose["keyframe"] = p.keyframe;
    else {
        json js = json::object();
        for (const auto& [k, v] : p.poseJoints) js[k] = std::round(v * 1e5) / 1e5;
        pose["joints"] = js;
    }
    d["default_pose"] = pose;
    json groups = json::object();
    for (const RobotProfile::Group& g : p.groups) groups[g.name] = json{{"control", g.control}, {"joints", g.joints}};
    d["groups"] = groups;
    json parts = json::object();
    for (const RobotProfile::Part& pt : p.parts) {
        json j = json::object();
        if (!pt.bodiesPattern.empty()) j["bodies"] = pt.bodiesPattern;
        else if (!pt.bodies.empty()) j["bodies"] = pt.bodies;
        if (!pt.geomsPattern.empty()) j["geoms"] = pt.geomsPattern;
        else if (!pt.geoms.empty()) j["geoms"] = pt.geoms;
        if (!pt.exclude.empty()) j["exclude"] = pt.exclude;
        parts[pt.name] = j;
    }
    d["parts"] = parts;
    std::ofstream out(file);
    if (!out) {
        err = "cannot write " + file;
        return false;
    }
    out << d.dump(2) << "\n";
    return true;
}

}  // namespace profiles
