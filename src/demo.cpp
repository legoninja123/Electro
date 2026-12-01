// Demonstrations: record a robot's motion while simulating, save it, replay it in the editor (see demo.h).
#include "demo.h"

#include "app.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <ctime>
#include <filesystem>
#include <fstream>

namespace fs = std::filesystem;
using json = nlohmann::ordered_json;

namespace demo {
namespace {

std::string relative(const std::string& root, const std::string& path) {
    std::error_code ec;
    fs::path r = fs::relative(path, root, ec);
    std::string s = (!ec && !r.empty() && r.string().rfind("..", 0) != 0) ? r.string() : path;
    std::replace(s.begin(), s.end(), '\\', '/');
    return s;
}

double r6(double v) {
    char b[32];
    snprintf(b, sizeof(b), "%.6g", v);
    return atof(b);
}

}  // namespace

bool save(const Recording& r, const std::string& path, std::string& err) {
    json j;
    j["format"] = 1;
    j["robot"] = r.robot;
    j["robot_name"] = r.robotName;
    j["floating"] = r.floating;
    j["dt"] = r.dt;
    j["joints"] = r.joints;
    json frames = json::array();
    for (const Frame& f : r.frames) {
        json fr;
        fr["t"] = r6(f.t);
        fr["base"] = json::array();
        for (float v : f.base) fr["base"].push_back(r6(v));
        fr["q"] = json::array();
        for (float v : f.q) fr["q"].push_back(r6(v));
        fr["qd"] = json::array();
        for (float v : f.qd) fr["qd"].push_back(r6(v));
        fr["command"] = {r6(f.command[0]), r6(f.command[1]), r6(f.command[2])};
        frames.push_back(std::move(fr));
    }
    j["frames"] = std::move(frames);
    std::error_code ec;
    fs::create_directories(fs::path(path).parent_path(), ec);
    std::ofstream f(path);
    if (!f) {
        err = "cannot write " + path;
        return false;
    }
    f << j.dump() << "\n";
    return true;
}

bool load(const std::string& path, Recording& r, std::string& err) {
    try {
        std::ifstream f(path);
        json j = json::parse(f);
        r = {};
        r.path = path;
        r.robot = j.value("robot", "");
        r.robotName = j.value("robot_name", "");
        r.floating = j.value("floating", true);
        r.dt = j.value("dt", 0.02);
        r.joints = j.at("joints").get<std::vector<std::string>>();
        for (const json& fr : j.at("frames")) {
            Frame x;
            x.t = fr.at("t");
            for (int i = 0; i < 7; i++) x.base[i] = fr.at("base")[i];
            x.q = fr.at("q").get<std::vector<float>>();
            x.qd = fr.value("qd", json::array()).get<std::vector<float>>();
            if (fr.contains("command"))
                for (int i = 0; i < 3; i++) x.command[i] = fr["command"][i];
            r.frames.push_back(std::move(x));
        }
        return true;
    } catch (const std::exception& e) {
        err = path + ": " + e.what();
        return false;
    }
}

bool Recorder::start(App& app, uint32_t robotId, std::string& err) {
    PhysicsWorld& w = app.physics;
    const RobotDesc* rd = w.findRobot(robotId);
    const RobotInfo* info = rd ? w.robotInfo(robotId) : nullptr;
    if (!info) {
        err = "select a robot first";
        return false;
    }
    if (!w.simulating()) {
        err = "press Play first: a demonstration is recorded while the simulation runs";
        return false;
    }
    stopPlay();
    rec_ = {};
    rec_.robot = relative(app.training.root, rd->path);
    rec_.robotName = rd->name;
    rec_.floating = false;
    for (const RobotJoint& j : info->joints) {
        if (j.type == 0) rec_.floating = true;
        if (j.type == 2 || j.type == 3) rec_.joints.push_back(j.name);
    }
    robotId_ = robotId;
    nextT_ = w.simTime();
    t0_ = w.simTime();
    recording_ = true;
    status = "Recording " + rd->name + "...";
    return true;
}

std::string Recorder::stop(App& app) {
    if (!recording_) return {};
    recording_ = false;
    if (rec_.frames.size() < 2) {
        status = "Nothing recorded (the simulation did not run).";
        return {};
    }
    std::time_t now = std::time(nullptr);
    char stamp[32];
    std::strftime(stamp, sizeof(stamp), "%Y%m%d_%H%M%S", std::localtime(&now));
    std::string name = rec_.robotName;
    for (char& c : name)
        if (!isalnum((unsigned char)c) && c != '_' && c != '-') c = '_';
    std::string path = (fs::path(app.training.root) / "recordings" / (name + "_" + stamp + ".json")).string();
    std::string err;
    if (!save(rec_, path, err)) {
        status = err;
        return {};
    }
    char b[160];
    snprintf(b, sizeof(b), "Saved %.1f s (%zu frames): recordings/%s", rec_.duration(), rec_.frames.size(),
             fs::path(path).filename().string().c_str());
    status = b;
    return path;
}

bool Recorder::play(App& app, const std::string& path, uint32_t robotId, std::string& err) {
    if (recording_) {
        err = "stop recording first";
        return false;
    }
    if (app.physics.simulating()) {
        err = "stop the simulation first: a recording replays in the editor";
        return false;
    }
    if (!load(path, play_, err)) return false;
    if (play_.frames.empty()) {
        err = "the recording is empty";
        return false;
    }
    playing_ = true;
    playRobot_ = robotId;
    playPath_ = path;
    playT_ = 0.0;
    status = "Replaying " + fs::path(path).filename().string();
    return true;
}

void Recorder::stopPlay() {
    playing_ = false;
    playPath_.clear();
}

std::vector<std::string> Recorder::files(const std::string& root, const std::string& robotFile) const {
    // (scanned at most every 2 s: the Robot tab asks every frame)
    static std::vector<std::pair<std::string, std::string>> cache;  // (file, robot)
    static auto last = std::chrono::steady_clock::time_point{};
    auto now = std::chrono::steady_clock::now();
    if (now - last > std::chrono::seconds(2)) {
        last = now;
        cache.clear();
        std::error_code ec;
        for (const auto& e : fs::directory_iterator(fs::path(root) / "recordings", ec)) {
            if (e.path().extension() != ".json") continue;
            std::ifstream f(e.path());
            std::string head(400, '\0');  // ("robot" is near the start: no need to parse the frames)
            f.read(head.data(), (std::streamsize)head.size());
            size_t a = head.find("\"robot\":\"");
            if (a == std::string::npos) continue;
            size_t b = head.find('"', a + 9);
            cache.push_back({e.path().string(), head.substr(a + 9, b - a - 9)});
        }
        std::sort(cache.begin(), cache.end(), [](const auto& x, const auto& y) { return x.first > y.first; });
    }
    std::string want = relative(root, robotFile);
    std::vector<std::string> out;
    for (const auto& [file, robot] : cache)
        if (robot == want) out.push_back(file);
    return out;
}

void Recorder::update(App& app, float dt) {
    PhysicsWorld& w = app.physics;
    if (recording_) {
        const RobotDesc* rd = w.findRobot(robotId_);
        const RobotInfo* info = rd ? w.robotInfo(robotId_) : nullptr;
        double t = w.simTime();
        if (!info || !w.simulating() || t < t0_ - 1e-9) {  // robot gone, simulation stopped or reset: save what there is
            stop(app);
            return;
        }
        if (t >= nextT_) {
            Frame f;
            f.t = t - t0_;
            glm::vec3 p;
            glm::quat q;
            if (rec_.floating && w.robotBase(robotId_, p, q)) {
                f.base[0] = p.x, f.base[1] = p.y, f.base[2] = p.z, f.base[3] = q.w, f.base[4] = q.x, f.base[5] = q.y, f.base[6] = q.z;
            } else {  // a fixed base: where it is placed
                glm::quat r = glm::angleAxis(rd->yaw, glm::vec3(0, 0, 1));
                f.base[0] = rd->position.x, f.base[1] = rd->position.y, f.base[2] = rd->position.z;
                f.base[3] = r.w, f.base[4] = r.x, f.base[5] = r.y, f.base[6] = r.z;
            }
            for (const std::string& name : rec_.joints)
                for (const RobotJoint& j : info->joints)
                    if (j.name == name) {
                        f.q.push_back(w.jointPosition(j));
                        f.qd.push_back(w.jointVelocity(j));
                        break;
                    }
            f.command[0] = rd->command.x, f.command[1] = rd->command.y, f.command[2] = rd->command.z;
            rec_.frames.push_back(std::move(f));
            nextT_ = std::max(nextT_ + rec_.dt, t);  // (a slow frame: the next sample at the next step, not a burst)
        }
        char b[96];
        snprintf(b, sizeof(b), "Recording %s: %.1f s", rec_.robotName.c_str(), rec_.duration());
        status = b;
    }
    if (playing_) {
        const RobotInfo* info = w.robotInfo(playRobot_);
        if (!info || w.simulating()) {
            stopPlay();
            return;
        }
        double dur = std::max(play_.duration(), 1e-3);
        playT_ = std::fmod(playT_ + dt, dur);  // (loops)
        double t = play_.frames.front().t + playT_;
        auto it = std::lower_bound(play_.frames.begin(), play_.frames.end(), t, [](const Frame& f, double x) { return f.t < x; });
        const Frame& f = it == play_.frames.end() ? play_.frames.back() : *it;
        std::vector<std::pair<int, float>> joints;
        for (size_t i = 0; i < play_.joints.size() && i < f.q.size(); i++)
            for (size_t k = 0; k < info->joints.size(); k++)
                if (info->joints[k].name == play_.joints[i]) {
                    joints.push_back({(int)k, f.q[i]});
                    break;
                }
        w.setRobotPose(playRobot_, glm::vec3(f.base[0], f.base[1], f.base[2]), glm::quat(f.base[3], f.base[4], f.base[5], f.base[6]), joints);
    }
}

}  // namespace demo
