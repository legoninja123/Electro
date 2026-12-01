// Robot training from inside Blender RT (see training.h).
#include "training.h"

#include "app.h"
#include "physics_app.h"

#include <winsock2.h>
#include <ws2tcpip.h>
#include <windows.h>
#include <shellapi.h>

#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <thread>

#include "paths.h"

namespace fs = std::filesystem;
using json = nlohmann::ordered_json;  // (keeps the file's key order)

namespace train {
namespace {

std::wstring widen(const std::string& s) {
    if (s.empty()) return {};
    int n = MultiByteToWideChar(CP_UTF8, 0, s.data(), (int)s.size(), nullptr, 0);
    std::wstring w(n, L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.data(), (int)s.size(), w.data(), n);
    return w;
}

double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

// Something listens on 127.0.0.1:port (a quick blocking connect: local, refused at once when nothing is there).
bool portOpen(int port) {
    SOCKET s = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
    if (s == INVALID_SOCKET) return false;
    sockaddr_in a{};
    a.sin_family = AF_INET;
    a.sin_port = htons((u_short)port);
    a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    bool ok = connect(s, (sockaddr*)&a, sizeof(a)) == 0;
    closesocket(s);
    return ok;
}

std::string stripAnsi(const std::string& s) {
    std::string o;
    for (size_t i = 0; i < s.size(); i++) {
        if (s[i] == '\x1b') {
            while (i < s.size() && !isalpha((unsigned char)s[i])) i++;
            continue;
        }
        if (s[i] != '\r') o += s[i];
    }
    return o;
}

// Starts a hidden process with stdout / stderr going to logPath. Only the log handle is inherited (not the engine's
// sockets, which would otherwise keep its ports busy after it exits).
HANDLE launch(const std::string& cmdline, const std::string& cwd, const std::string& logPath, std::string& err, bool lowPriority = false) {
    SECURITY_ATTRIBUTES sa{sizeof(sa), nullptr, TRUE};
    HANDLE log = CreateFileW(widen(logPath).c_str(), GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE, &sa, CREATE_ALWAYS,
                             FILE_ATTRIBUTE_NORMAL, nullptr);
    if (log == INVALID_HANDLE_VALUE) {
        err = "cannot create " + logPath;
        return nullptr;
    }
    SIZE_T size = 0;
    InitializeProcThreadAttributeList(nullptr, 1, 0, &size);
    std::vector<char> attrBuf(size);
    auto* attrs = reinterpret_cast<LPPROC_THREAD_ATTRIBUTE_LIST>(attrBuf.data());
    InitializeProcThreadAttributeList(attrs, 1, 0, &size);
    HANDLE inherit[1] = {log};
    UpdateProcThreadAttribute(attrs, 0, PROC_THREAD_ATTRIBUTE_HANDLE_LIST, inherit, sizeof(inherit), nullptr, nullptr);
    STARTUPINFOEXW si{};
    si.StartupInfo.cb = sizeof(si);
    si.StartupInfo.dwFlags = STARTF_USESTDHANDLES;
    si.StartupInfo.hStdOutput = log;
    si.StartupInfo.hStdError = log;
    si.StartupInfo.hStdInput = nullptr;
    si.lpAttributeList = attrs;
    PROCESS_INFORMATION pi{};
    std::wstring cmd = widen(cmdline);
    DWORD flags = CREATE_NO_WINDOW | EXTENDED_STARTUPINFO_PRESENT | (lowPriority ? BELOW_NORMAL_PRIORITY_CLASS : 0);
    BOOL ok = CreateProcessW(nullptr, cmd.data(), nullptr, nullptr, TRUE, flags,
                             nullptr, widen(cwd).c_str(), &si.StartupInfo, &pi);
    DeleteProcThreadAttributeList(attrs);
    CloseHandle(log);
    if (!ok) {
        err = "could not start: " + cmdline + " (error " + std::to_string(GetLastError()) + ")";
        return nullptr;
    }
    CloseHandle(pi.hThread);
    return pi.hProcess;
}

bool exited(HANDLE h, DWORD* code = nullptr) {
    if (!h) return true;
    if (WaitForSingleObject(h, 0) != WAIT_OBJECT_0) return false;
    if (code) GetExitCodeProcess(h, code);
    return true;
}

std::string quote(const std::string& s) { return "\"" + s + "\""; }

// Float -> double with 6 significant digits (so 0.6f is written as 0.6, not 0.6000000238418579).
double r6(float v) {
    char b[32];
    snprintf(b, sizeof(b), "%.6g", v);
    return atof(b);
}

float jf(const json& j, const char* k, float def) { return j.contains(k) && j[k].is_number() ? j[k].get<float>() : def; }
void jr(const json& j, const char* k, float* out) {
    if (j.contains(k) && j[k].is_array() && j[k].size() == 2) out[0] = j[k][0].get<float>(), out[1] = j[k][1].get<float>();
}

// Format 2: the first term of a building-block type in a section ({key: {"type": ..., settings}}; the type
// defaults to the key). nullptr when the task has none.
json* findTerm(json& d, const char* section, const char* type) {
    if (!d.contains(section) || !d[section].is_object()) return nullptr;
    for (auto& [k, v] : d[section].items())
        if (v.is_object() && v.value("type", k) == type) return &v;
    return nullptr;
}

int countTerms(const json& d, const char* section) {
    int n = 0;
    if (d.contains(section) && d[section].is_object())
        for (auto& [k, v] : d[section].items()) n += v.is_object();
    return n;
}

// An evaluation.json (tools/train/evaluate.py --json) in one line.
std::string evaluationLine(const std::string& path) {
    try {
        std::ifstream f(path);
        json e = json::parse(f);
        int n = std::max(1, e.value("episodes", 0));
        char b[400];
        int k = e.value("has_success", false)
                    ? snprintf(b, sizeof(b), "success %.0f%%, failed %.0f%%, out of time %.0f%%", 100.0 * e.value("success", 0) / n,
                               100.0 * e.value("failed", 0) / n, 100.0 * e.value("timeout", 0) / n)
                    : snprintf(b, sizeof(b), "failed %.0f%% of %d episodes", 100.0 * e.value("failed", 0) / n, e.value("episodes", 0));
        json metrics = e.value("metrics", json::object()), curriculum = e.value("curriculum", json::object());  // (kept alive)
        for (auto& [m, v] : metrics.items())
            k += snprintf(b + k, sizeof(b) - std::min<size_t>(k, sizeof(b)), ", %s %.3g", m.c_str(), v.get<double>());
        for (auto& [m, v] : curriculum.items())
            k += snprintf(b + k, sizeof(b) - std::min<size_t>(k, sizeof(b)), ", %s %.3g", m.c_str(), v.get<double>());
        return b;
    } catch (...) {
        return "";
    }
}

}  // namespace

struct Training::Impl {
    json doc;  // the loaded task file (fields not edited here are kept)
    json catalog, check;                     // tools/train/catalog.py's outputs
    HANDLE catalogProc = nullptr, checkProc = nullptr;
    std::string catalogFor;                  // the task file the catalogue was made for
    double checkAt = 0.0;                    // when to run the next check (0: none scheduled)
    SOCKET listenSock = INVALID_SOCKET, client = INVALID_SOCKET;
    std::string rx;
    HANDLE proc = nullptr, clipProc = nullptr, tbProc = nullptr, exportProc = nullptr, evalProc = nullptr;
    std::string evalRun;  // the run being evaluated
    std::string exportOut;      // .policy being written
    uint32_t exportRobot = 0;   // robot that gets it
    bool exportPlay = false;    // then start the simulation
    double stopAskedAt = 0.0, nextLogRead = 0.0, tbOpenAt = 0.0, tbDeadline = 0.0;
    std::string logPath, clipOut;
    bool wsa = false;

    void closeSockets() {
        if (client != INVALID_SOCKET) closesocket(client);
        if (listenSock != INVALID_SOCKET) closesocket(listenSock);
        client = listenSock = INVALID_SOCKET;
        rx.clear();
    }
    void send(const char* text) {
        if (client != INVALID_SOCKET) ::send(client, text, (int)strlen(text), 0);
    }
};

Training::Training() : impl_(new Impl) {
    root = paths::appRoot();
    WSADATA wd;
    impl_->wsa = WSAStartup(MAKEWORD(2, 2), &wd) == 0;
}

Training::~Training() {
    shutdown(nullptr);
    if (impl_->wsa) WSACleanup();
    delete impl_;
}

// ------------------------------------------------------------------ tasks
TaskSettings parseTask(const json& d, const std::string& fallbackName);

void Training::scanTasks() {
    taskFiles.clear();
    std::error_code ec;
    for (const auto& e : fs::directory_iterator(fs::path(root) / "tasks", ec))
        if (e.is_regular_file() && e.path().extension() == ".json") taskFiles.push_back(e.path().filename().string());
    std::sort(taskFiles.begin(), taskFiles.end());
}

std::string Training::taskPath() const {
    if (taskIndex < 0 || taskIndex >= (int)taskFiles.size()) return {};
    return (fs::path(root) / "tasks" / taskFiles[taskIndex]).string();
}

bool Training::loadTask(int index, std::string& err) {
    if (index < 0 || index >= (int)taskFiles.size()) return false;
    std::ifstream f(fs::path(root) / "tasks" / taskFiles[index]);
    if (!f) {
        err = "cannot open " + taskFiles[index];
        return false;
    }
    json d;
    try {
        d = json::parse(f);
    } catch (const std::exception& e) {
        err = taskFiles[index] + ": " + e.what();
        return false;
    }
    TaskSettings t = parseTask(d, fs::path(taskFiles[index]).stem().string());
    impl_->doc = std::move(d);
    task = std::move(t);
    if (task.learningEnvs > 0) envs = task.learningEnvs;  // (the task's own robot count; the slider still changes it)
    taskIndex = index;
    taskDirty = false;
    impl_->check = json();
    if (impl_->catalogFor != taskPath()) impl_->catalog = json();  // (its own code may add blocks)
    requestCheck();
    return true;
}

TaskSettings parseTask(const json& dIn, const std::string& fallbackName) {
    json d = dIn;  // (findTerm takes a mutable document)
    TaskSettings t;
    t.name = d.value("name", fallbackName);
    t.description = d.value("description", "");
    t.robot = d.value("robot", "");
    if (d.contains("physics")) t.physicsDt = jf(d["physics"], "timestep", t.physicsDt);
    t.format = d.value("format", 1);
    if (t.format >= 2) {
        if (d.contains("control")) t.controlDt = jf(d["control"], "dt", t.controlDt);
        t.episodeS = jf(d, "episode_s", t.episodeS);
        if (json* a = findTerm(d, "actions", "joint_position")) {
            t.kp = jf(*a, "kp", t.kp);
            t.kd = jf(*a, "kd", t.kd);
            t.actionScale = jf(*a, "scale", t.actionScale);
        }
        if (json* c = findTerm(d, "commands", "base_velocity")) {
            jr(*c, "lin_vel_x", t.velX);
            jr(*c, "lin_vel_y", t.velY);
            jr(*c, "ang_vel_z", t.yawRate);
            t.zeroProb = jf(*c, "zero_prob", t.zeroProb);
            t.resampleS = jf(*c, "resample_s", t.resampleS);
        }
        if (json* c = findTerm(d, "terminations", "bad_orientation")) t.maxTiltDeg = jf(*c, "max_deg", t.maxTiltDeg);
        if (json* c = findTerm(d, "terminations", "base_height_below")) t.minBaseHeight = jf(*c, "min_height", t.minBaseHeight);
        if (json* c = findTerm(d, "events", "friction")) jr(*c, "range", t.friction);
        if (json* c = findTerm(d, "events", "add_mass")) jr(*c, "range", t.addedMass);
        json* push = findTerm(d, "events", "push");
        t.pushes = push != nullptr;
        if (push) {
            jr(*push, "interval_s", t.pushInterval);
            t.pushSpeed = jf(*push, "speed", t.pushSpeed);
        }
        t.hasVelocity = findTerm(d, "commands", "base_velocity");
        t.hasJointAction = findTerm(d, "actions", "joint_position");
        t.hasTilt = findTerm(d, "terminations", "bad_orientation");
        t.hasFriction = findTerm(d, "events", "friction");
        t.hasMass = findTerm(d, "events", "add_mass");
        int nobs = 0;
        if (d.contains("observations") && d["observations"].is_object())
            for (auto& [g, v] : d["observations"].items()) nobs += v.is_object() ? countTerms(d["observations"], g.c_str()) : 0;
        int na = countTerms(d, "actions"), nc = countTerms(d, "commands");
        char b[300];
        int n = snprintf(b, sizeof(b), "%d observations, %d action group%s, %d command%s, %d rewards, %d end conditions, %d events",
                         nobs, na, na == 1 ? "" : "s", nc, nc == 1 ? "" : "s", countTerms(d, "rewards"),
                         countTerms(d, "terminations"), countTerms(d, "events"));
        if (int no = countTerms(d, "objects")) n += snprintf(b + n, sizeof(b) - n, ", %d object%s", no, no == 1 ? "" : "s");
        if (int nk = countTerms(d, "curriculum")) n += snprintf(b + n, sizeof(b) - n, ", %d curriculum step%s", nk, nk == 1 ? "" : "s");
        if (d.contains("code") && !d["code"].empty()) n += snprintf(b + n, sizeof(b) - n, ", its own code");
        t.blocks = b;
        if (d.contains("learning") && d["learning"].is_object()) t.learningEnvs = (int)jf(d["learning"], "envs", 0.0f);
    }
    if (t.format < 2 && d.contains("control")) {
        const json& c = d["control"];
        t.controlDt = jf(c, "dt", t.controlDt);
        t.kp = jf(c, "kp", t.kp);
        t.kd = jf(c, "kd", t.kd);
        t.actionScale = jf(c, "action_scale", t.actionScale);
    }
    if (t.format < 2 && d.contains("commands")) {
        const json& c = d["commands"];
        jr(c, "lin_vel_x", t.velX);
        jr(c, "lin_vel_y", t.velY);
        jr(c, "ang_vel_z", t.yawRate);
        t.zeroProb = jf(c, "zero_prob", t.zeroProb);
        t.resampleS = jf(c, "resample_s", t.resampleS);
    }
    if (d.contains("rewards"))
        for (auto& [k, v] : d["rewards"].items())
            if (v.is_object() && v.contains("weight")) t.rewardWeights.push_back({k, v["weight"].get<float>()});
    if (t.format < 2 && d.contains("termination")) {
        const json& c = d["termination"];
        t.episodeS = jf(c, "episode_s", t.episodeS);
        t.maxTiltDeg = jf(c, "max_tilt_deg", t.maxTiltDeg);
        t.minBaseHeight = jf(c, "min_base_height", t.minBaseHeight);
    }
    if (t.format < 2 && d.contains("randomization")) {
        const json& c = d["randomization"];
        jr(c, "friction", t.friction);
        jr(c, "added_base_mass", t.addedMass);
        t.pushes = c.contains("push_interval_s");
        jr(c, "push_interval_s", t.pushInterval);
        t.pushSpeed = jf(c, "push_speed", t.pushSpeed);
    }
    return t;
}

bool Training::saveTask(const std::string& fileName, std::string& err) {
    json& d = impl_->doc;
    const TaskSettings& t = task;
    std::string stem = fs::path(fileName).stem().string();
    d["name"] = stem;
    if (t.format >= 2) {
        // The task editor changed the document itself: nothing to copy in.
    } else {  // format 1
        d["physics"]["timestep"] = r6(t.physicsDt);
        d["control"]["dt"] = r6(t.controlDt);
        for (const auto& [k, w] : t.rewardWeights) d["rewards"][k]["weight"] = r6(w);
        d["control"]["kp"] = r6(t.kp);
        d["control"]["kd"] = r6(t.kd);
        d["control"]["action_scale"] = r6(t.actionScale);
        d["commands"]["lin_vel_x"] = {r6(t.velX[0]), r6(t.velX[1])};
        d["commands"]["lin_vel_y"] = {r6(t.velY[0]), r6(t.velY[1])};
        d["commands"]["ang_vel_z"] = {r6(t.yawRate[0]), r6(t.yawRate[1])};
        d["commands"]["zero_prob"] = r6(t.zeroProb);
        d["commands"]["resample_s"] = r6(t.resampleS);
        d["termination"]["episode_s"] = r6(t.episodeS);
        d["termination"]["max_tilt_deg"] = r6(t.maxTiltDeg);
        d["termination"]["min_base_height"] = r6(t.minBaseHeight);
        d["randomization"]["friction"] = {r6(t.friction[0]), r6(t.friction[1])};
        d["randomization"]["added_base_mass"] = {r6(t.addedMass[0]), r6(t.addedMass[1])};
        if (t.pushes) {
            d["randomization"]["push_interval_s"] = {r6(t.pushInterval[0]), r6(t.pushInterval[1])};
            d["randomization"]["push_speed"] = r6(t.pushSpeed);
        } else {
            d["randomization"].erase("push_interval_s");
        }
    }
    fs::path path = fs::path(root) / "tasks" / (stem + ".json");
    std::ofstream f(path);
    if (!f) {
        err = "cannot write " + path.string();
        return false;
    }
    f << d.dump(2) << "\n";
    f.close();
    task.name = stem;
    scanTasks();
    for (int i = 0; i < (int)taskFiles.size(); i++)
        if (taskFiles[i] == stem + ".json") taskIndex = i;
    taskDirty = false;
    return true;
}

// ------------------------------------------------------------------ task editor
json& Training::doc() { return impl_->doc; }
const json& Training::catalog() const { return impl_->catalog; }
const json& Training::checkResult() const { return impl_->check; }
bool Training::checkRunning() const { return impl_->checkProc != nullptr || impl_->checkAt > 0.0; }

void Training::markEdited(bool check) {
    taskDirty = true;
    std::string name = task.name;
    task = parseTask(impl_->doc, name);
    task.name = name;
    if (check) requestCheck(1.2);  // (a moment after the last change)
}

void Training::requestCheck(double delayS) { impl_->checkAt = now() + delayS; }

bool Training::sendWeight(const std::string& key, float weight) {
    if (impl_->client == INVALID_SOCKET) return false;
    char line[160];
    snprintf(line, sizeof(line), "WEIGHT %s %.6g\n", key.c_str(), weight);
    impl_->send(line);
    return true;
}

bool Training::newTask(const std::string& fileName, const std::string& robot, const std::string& templateFile, std::string& err) {
    std::string stem = fs::path(fileName).stem().string();
    if (stem.empty()) {
        err = "give the task a name";
        return false;
    }
    if (fs::exists(fs::path(root) / "tasks" / (stem + ".json"))) {
        err = "tasks/" + stem + ".json already exists";
        return false;
    }
    json d;
    if (!templateFile.empty()) {
        std::ifstream f(fs::path(root) / "tasks" / templateFile);
        try {
            d = json::parse(f);
        } catch (const std::exception& e) {
            err = templateFile + ": " + e.what();
            return false;
        }
        if (d.value("format", 1) < 2) {
            err = templateFile + " is an old-format task: start from another one";
            return false;
        }
        d.erase("model");
    } else {  // a blank task: the robot's motors driven as position servos, a few senses, a smoothness penalty
        d = json::parse(R"({
  "format": 2, "name": "", "description": "", "robot": "", "profile": "auto",
  "control": {"dt": 0.02}, "episode_s": 10.0,
  "actions": {"joints": {"type": "joint_position", "scale": 0.25}},
  "commands": {},
  "observations": {
    "policy": {"base_ang_vel": {"scale": 0.25, "noise": 0.2}, "projected_gravity": {"noise": 0.05},
               "joint_pos": {"noise": 0.01}, "joint_vel": {"scale": 0.05, "noise": 1.5}, "last_action": {}},
    "critic": {}
  },
  "rewards": {"action_rate": {"type": "action_rate_l2", "weight": -0.01}},
  "terminations": {},
  "events": {"start_pose": {"type": "reset_joints_offset", "range": 0.1}}
})");
    }
    d["name"] = stem;
    d["robot"] = robot;
    if (!templateFile.empty()) d["description"] = "Made from " + templateFile + ": " + d.value("description", std::string());
    std::error_code ec;
    fs::create_directories(fs::path(root) / "tasks", ec);
    std::ofstream f(fs::path(root) / "tasks" / (stem + ".json"));
    if (!f) {
        err = "cannot write tasks/" + stem + ".json";
        return false;
    }
    f << d.dump(2) << "\n";
    f.close();
    scanTasks();
    for (int i = 0; i < (int)taskFiles.size(); i++)
        if (taskFiles[i] == stem + ".json") return loadTask(i, err);
    return false;
}

// ------------------------------------------------------------------ training run
int Training::trainingThreads() const {
    int cores = (int)std::max(1u, std::thread::hardware_concurrency());
    return cpuUse == 0 ? cores : cpuUse == 2 ? std::max(1, cores / 2) : std::max(1, cores - 1);
}


bool Training::start(App& app, std::string& err) {
    Impl& I = *impl_;
    if (busy()) {
        err = "a training run is already going";
        return false;
    }
    if (taskIndex < 0) {
        err = "no task selected";
        return false;
    }
    if (taskDirty && !saveTask(taskFiles[taskIndex], err)) return false;
    fs::path py = paths::python();
    if (py.empty() || !fs::exists(py)) {
        err = "Python for training not found: expected " + (fs::path(root) / "python" / "python.exe").string() + " (packaged app) or " +
              (fs::path(root) / ".venv").string() + " (developer)";
        return false;
    }
    // Link: the engine listens on a free local port, the trainer connects to it.
    I.closeSockets();
    I.listenSock = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    addr.sin_port = 0;
    int alen = sizeof(addr);
    if (I.listenSock == INVALID_SOCKET || bind(I.listenSock, (sockaddr*)&addr, sizeof(addr)) != 0 ||
        listen(I.listenSock, 1) != 0 || getsockname(I.listenSock, (sockaddr*)&addr, &alen) != 0) {
        err = "could not open the training link";
        I.closeSockets();
        return false;
    }
    u_long nb = 1;
    ioctlsocket(I.listenSock, FIONBIO, &nb);
    SetHandleInformation((HANDLE)I.listenSock, HANDLE_FLAG_INHERIT, 0);
    int port = ntohs(addr.sin_port);

    std::error_code ec;
    fs::create_directories(fs::path(root) / "runs", ec);
    I.logPath = (fs::path(root) / "runs" / "_trainer.log").string();
    char extra[160];
    if (minutes > 0.0f) snprintf(extra, sizeof(extra), "--minutes %.2f", minutes);
    else snprintf(extra, sizeof(extra), "--iterations 100000000");
    std::string model;  // the robot as Electro simulates it: the trainer uses this exact model (same physics)
    if (engineModel && impl_->doc.contains("robot")) {
        std::string robot = impl_->doc["robot"].get<std::string>(), merr;
        fs::path out = fs::path(root) / "runs" / "_electro_models" / (task.name + ".xml");
        if (app.physics.exportRobotModel((fs::path(root) / robot).string(), out.string(), merr))
            model = " --model " + quote(fs::relative(out, root).string());
        else {
            err = "could not write the robot as Electro simulates it: " + merr;
            return false;
        }
    }
    std::string cmd = quote(py.string()) + " -u -I tools\\train\\train.py --task " + quote("tasks\\" + taskFiles[taskIndex]) +
                      " --envs " + std::to_string(envs) + " " + extra + " --stream 127.0.0.1:" + std::to_string(port) +
                      " --view " + std::to_string(std::clamp(viewRobots, 0, 16)) + model + " --threads " + std::to_string(trainingThreads()) +
                      (resumeFrom.empty() ? "" : " --resume " + quote(resumeFrom));
    I.proc = launch(cmd, root, I.logPath, err, true);  // (below-normal priority: Windows and Electro come first)
    if (!I.proc) {
        I.closeSockets();
        return false;
    }
    removeViewRobots(app);
    stats_.clear();
    terms_.clear();
    curriculum_.clear();
    playT_ = -1.0, prodRate_ = 0.0, rateWall0_ = 0.0, lastDrive_ = 0.0;
    logTail_.clear();
    runDir_.clear();
    // The live view stands where the view centre is, on the ground.
    viewOrigin_ = app.camera.pivot;
    viewOrigin_.z = app.physics.settings.ground ? app.physics.settings.groundHeight : 0.0f;
    state_ = State::Starting;
    status_ = "Starting the trainer (loading PyTorch and building " + std::to_string(envs) + " robots)...";
    return true;
}

void Training::stop() {
    if (state_ != State::Starting && state_ != State::Training) return;
    impl_->send("STOP\n");
    impl_->stopAskedAt = now();
    state_ = State::Stopping;
    status_ = "Stopping: saving the model...";
}

void Training::shutdown(App* app) {
    Impl& I = *impl_;
    if (I.proc && !exited(I.proc)) {
        I.send("STOP\n");
        if (WaitForSingleObject(I.proc, 15000) != WAIT_OBJECT_0) TerminateProcess(I.proc, 1);
    }
    for (HANDLE* h : {&I.proc, &I.clipProc, &I.tbProc, &I.exportProc, &I.catalogProc, &I.checkProc, &I.evalProc}) {
        if (*h) {
            if (h != &I.proc && !exited(*h)) TerminateProcess(*h, 0);
            CloseHandle(*h);
            *h = nullptr;
        }
    }
    I.closeSockets();
    if (app) removeViewRobots(*app);
}

void Training::update(App& app) {
    Impl& I = *impl_;
    double t = now();
    // ---- link
    if (I.listenSock != INVALID_SOCKET && I.client == INVALID_SOCKET) {
        SOCKET c = accept(I.listenSock, nullptr, nullptr);
        if (c != INVALID_SOCKET) {
            u_long nb = 1;
            ioctlsocket(c, FIONBIO, &nb);
            SetHandleInformation((HANDLE)c, HANDLE_FLAG_INHERIT, 0);
            I.client = c;
        }
    }
    if (I.client != INVALID_SOCKET) {
        char buf[65536];
        for (;;) {
            int n = recv(I.client, buf, sizeof(buf), 0);
            if (n > 0) {
                I.rx.append(buf, n);
                continue;
            }
            if (n == 0 || WSAGetLastError() != WSAEWOULDBLOCK) {
                closesocket(I.client);
                I.client = INVALID_SOCKET;
            }
            break;
        }
        size_t pos;
        while ((pos = I.rx.find('\n')) != std::string::npos) {
            std::string line = I.rx.substr(0, pos);
            I.rx.erase(0, pos + 1);
            handleLine(app, line);
        }
    }
    // ---- trainer process
    if (I.proc) {
        DWORD code = 0;
        if (exited(I.proc, &code)) {
            CloseHandle(I.proc);
            I.proc = nullptr;
            I.closeSockets();
            if (code == 0) {
                state_ = State::Finished;
                if (status_.rfind("Saved", 0) != 0) status_ = "Training finished.";
            } else {
                state_ = State::Failed;
                status_ = "The trainer stopped with an error (exit code " + std::to_string(code) + "): see the log below.";
            }
            I.nextLogRead = 0.0;
            scanRuns();
        } else if (state_ == State::Stopping && t - I.stopAskedAt > 30.0) {
            TerminateProcess(I.proc, 2);
        }
    }
    // ---- log tail (the trainer's console output)
    if (!I.logPath.empty() && t >= I.nextLogRead) {
        I.nextLogRead = t + 0.5;
        std::ifstream f(I.logPath, std::ios::binary);
        if (f) {
            f.seekg(0, std::ios::end);
            std::streamoff size = f.tellg();
            std::streamoff from = std::max<std::streamoff>(0, size - 6000);
            f.seekg(from);
            std::string text((size_t)(size - from), '\0');
            f.read(text.data(), size - from);
            std::deque<std::string> lines;
            std::istringstream ss(stripAnsi(text));
            std::string ln;
            while (std::getline(ss, ln)) {
                size_t a = ln.find_first_not_of(" \t");
                if (a == std::string::npos) continue;
                lines.push_back(ln.substr(a));
                if (lines.size() > 8) lines.pop_front();
            }
            logTail_ = std::move(lines);
        }
    }
    // ---- task editor: the building-block catalogue (once per task) and checks of the edited task
    fs::path py = paths::python();
    bool havePy = !py.empty() && fs::exists(py);
    if (I.catalogProc && exited(I.catalogProc)) {
        CloseHandle(I.catalogProc);
        I.catalogProc = nullptr;
        std::ifstream f(fs::path(root) / "runs" / "_catalog.json");
        try {
            I.catalog = json::parse(f);
        } catch (const std::exception&) {
            I.catalog = json::object();  // (an empty catalogue: the editor still shows the task's settings)
        }
    }
    if (havePy && !I.catalogProc && taskIndex >= 0 && I.catalog.is_null()) {
        std::string err;
        I.catalogFor = taskPath();
        std::error_code ec;
        fs::create_directories(fs::path(root) / "runs", ec);
        I.catalogProc = launch(quote(py.string()) + " -I tools\\train\\catalog.py --task " + quote(I.catalogFor) +
                                   " --out " + quote((fs::path(root) / "runs" / "_catalog.json").string()),
                               root, (fs::path(root) / "runs" / "_catalog.log").string(), err);
        if (!I.catalogProc) I.catalog = json::object();
    }
    if (I.checkProc && exited(I.checkProc)) {
        CloseHandle(I.checkProc);
        I.checkProc = nullptr;
        std::ifstream f(fs::path(root) / "runs" / "_check.json");
        try {
            I.check = json::parse(f);
        } catch (const std::exception&) {
            I.check = json{{"ok", false}, {"error", "the check did not finish (runs/_check.log)"}};
        }
    }
    if (havePy && I.checkAt > 0.0 && t >= I.checkAt && !I.checkProc && taskIndex >= 0) {
        I.checkAt = 0.0;
        fs::path tmp = fs::path(root) / "tasks" / ".editor_check.tmp";  // (next to the task: its code files resolve)
        std::ofstream f(tmp);
        f << I.doc.dump(2);
        f.close();
        std::string err;
        I.checkProc = launch(quote(py.string()) + " -I tools\\train\\catalog.py --check " + quote(tmp.string()) + " --out " +
                                 quote((fs::path(root) / "runs" / "_check.json").string()),
                             root, (fs::path(root) / "runs" / "_check.log").string(), err);
        if (!I.checkProc) I.check = json{{"ok", false}, {"error", err}};
    }
    // ---- clip rendering, TensorBoard
    if (I.evalProc && exited(I.evalProc)) {
        CloseHandle(I.evalProc);
        I.evalProc = nullptr;
        fs::path out = fs::path(I.evalRun) / "evaluation.json";
        evalStatus = fs::exists(out) ? "Evaluated: " + evaluationLine(out.string()) : "Evaluation failed (runs/_evaluate.log).";
        scanRuns();
    }
    if (I.clipProc && exited(I.clipProc)) {
        CloseHandle(I.clipProc);
        I.clipProc = nullptr;
        clipStatus = fs::exists(I.clipOut) ? "Clip ready." : "Clip rendering failed (runs/_clip.log).";
        scanRuns();
    }
    if (I.exportProc && exited(I.exportProc)) {
        CloseHandle(I.exportProc);
        I.exportProc = nullptr;
        scanRuns();
        std::string e;
        if (!fs::exists(I.exportOut)) policyStatus = "Policy export failed (runs/_export.log).";
        else if (!app.physics.findRobot(I.exportRobot)) policyStatus = "Policy exported (the robot was removed).";
        else if (!app.physics.setRobotPolicy(I.exportRobot, I.exportOut, &e)) policyStatus = e;
        else {
            policyStatus = "Policy loaded.";
            if (I.exportPlay && !app.physics.simulating()) physapp::play(app);
        }
        I.exportPlay = false;
    }
    if (I.tbOpenAt > 0.0 && t >= I.tbOpenAt) {  // waiting for TensorBoard to listen, then the browser
        if (I.tbProc && exited(I.tbProc)) {
            I.tbOpenAt = 0.0;
            clipStatus = "TensorBoard stopped right away (runs/_tensorboard.log).";
        } else if (portOpen(6006)) {
            I.tbOpenAt = 0.0;
            tbReady = true;
            clipStatus = "TensorBoard: http://localhost:6006";
            if (!std::getenv("BRT_NO_BROWSER")) ShellExecuteW(nullptr, L"open", L"http://localhost:6006", nullptr, nullptr, SW_SHOWNORMAL);
        } else if (t > I.tbDeadline) {
            I.tbOpenAt = 0.0;
            clipStatus = "TensorBoard did not start within a minute (runs/_tensorboard.log).";
        } else I.tbOpenAt = t + 0.5;
    }
    driveViewRobots(app);
}

void Training::handleLine(App& app, const std::string& line) {
    std::istringstream ss(line);
    std::string kind;
    ss >> kind;
    auto kv = [](const std::string& tok, std::string& k, std::string& v) {
        size_t e = tok.find('=');
        if (e == std::string::npos) return false;
        k = tok.substr(0, e);
        v = tok.substr(e + 1);
        return true;
    };
    if (kind == "HELLO") {
        std::string tok, k, v, robot;
        int view = 0;
        while (ss >> tok)
            if (kv(tok, k, v)) {
                if (k == "view") view = atoi(v.c_str());
                else if (k == "robot") robot = v;
                else if (k == "dt") streamDt_ = std::max(1e-4, atof(v.c_str()));
            }
        if (state_ == State::Starting) state_ = State::Training;
        status_ = "Training.";
        streamRobot_ = (fs::path(root) / robot).lexically_normal().string();
        createViewRobots(app, view, streamRobot_);
    } else if (kind == "JOINTS") {
        streamJoints_.clear();
        streamFreeAdr_ = -1;
        std::string tok;
        while (ss >> tok) {
            size_t a = tok.find(':'), b = tok.rfind(':');
            if (a == std::string::npos || b == a) continue;
            std::string name = tok.substr(0, a), type = tok.substr(b + 1);
            int adr = atoi(tok.substr(a + 1, b - a - 1).c_str());
            if (type == "free") streamFreeAdr_ = adr;
            else if (type == "hinge" || type == "slide") streamJoints_.push_back({name, adr});
        }
        for (ViewRobot& v : view_) v.mapped = false;
    } else if (kind == "STAT") {
        Stat s;
        std::string tok, k, v;
        while (ss >> tok) {
            if (!kv(tok, k, v)) continue;
            double x = atof(v.c_str());
            if (k == "it") s.it = (int)x;
            else if (k == "steps") s.steps = x;
            else if (k == "sps") s.sps = x;
            else if (k == "elapsed") s.elapsed = x;
            else if (k == "reward") s.reward = (float)x;
            else if (k == "eplen") s.eplen = (float)x, s.hasEpisodes = true;
            else if (k == "speed_err") s.speedErr = (float)x;
            else if (k == "turn_err") s.turnErr = (float)x;
            else if (k == "falls") s.falls = (float)x;
            else if (k == "success") s.success = (float)x;
            else if (k.rfind("term:", 0) == 0) terms_[k.substr(5)] = (float)x;
            else if (k.rfind("curr:", 0) == 0) curriculum_[k.substr(5)] = (float)x;
        }
        if (!s.hasEpisodes && !stats_.empty()) {  // (no episode ended in this iteration: keep the last values)
            s.eplen = stats_.back().eplen;
            s.falls = stats_.back().falls;
            s.success = stats_.back().success;
        }
        stats_.push_back(s);
        if (stats_.size() > 20000) stats_.erase(stats_.begin(), stats_.begin() + 10000);
    } else if (kind == "POSE") {
        int k = -1;
        ss >> k;
        if (k < 0 || k >= (int)view_.size()) return;
        ViewRobot& v = view_[k];
        std::vector<float> q;
        float x;
        while (ss >> x) q.push_back(x);
        v.simT += streamDt_;
        v.samples.push_back({v.simT, std::move(q)});
        while (v.samples.size() > 2 && v.samples.front().first < v.simT - 40.0) v.samples.pop_front();
        if (k == 0) {  // how fast the stream advances: simulated seconds per wall second, over windows of 2 s
            double t = now();
            if (rateWall0_ <= 0.0) rateWall0_ = t, rateSim0_ = v.simT;
            else if (t - rateWall0_ >= 2.0) {
                double r = (v.simT - rateSim0_) / (t - rateWall0_);
                prodRate_ = prodRate_ > 0.0 ? prodRate_ * 0.6 + r * 0.4 : r;
                rateWall0_ = t, rateSim0_ = v.simT;
            }
        }
    } else if (kind == "LOG") {
        std::string rest;
        std::getline(ss, rest);
        if (rest.rfind(" run ", 0) == 0) runDir_ = rest.substr(5);
    } else if (kind == "DONE") {
        std::string path;
        std::getline(ss, path);
        if (!path.empty() && path[0] == ' ') path.erase(0, 1);
        status_ = "Saved " + fs::path(path).filename().string() + " in " + fs::path(path).parent_path().filename().string() + ".";
    }
}

// ------------------------------------------------------------------ live view
void Training::createViewRobots(App& app, int count, const std::string& robotPath) {
    removeViewRobots(app);
    count = std::clamp(count, 0, 16);
    if (count == 0 || !fs::exists(robotPath)) return;
    int cols = (int)std::ceil(std::sqrt((float)count)), rows = (count + cols - 1) / cols;
    const float spacing = 1.1f;
    for (int k = 0; k < count; k++) {
        ViewRobot v;
        int c = k % cols, r = k / cols;
        v.cell = viewOrigin_ + glm::vec3((c - (cols - 1) * 0.5f) * spacing, ((rows - 1) * 0.5f - r) * spacing, 0.0f);
        std::string err;
        v.robotId = app.physics.addRobot(robotPath, v.cell, &err);
        if (!v.robotId) {
            status_ += "  (live view: " + err.substr(0, 120) + ")";
            break;
        }
        if (RobotDesc* d = app.physics.findRobot(v.robotId)) {
            d->transient = true;
            d->name = "Training view " + std::to_string(k + 1);
        }
        view_.push_back(std::move(v));
    }
    app.physics.changed();
}

void Training::removeViewRobots(App& app) {
    for (const ViewRobot& v : view_) {
        if (app.selectedRobot == v.robotId) app.selectedRobot = 0;
        app.physics.removeRobot(v.robotId);
    }
    if (!view_.empty()) app.physics.changed();
    view_.clear();
}

void Training::driveViewRobots(App& app) {
    PhysicsWorld& w = app.physics;
    if (view_.empty() || w.simulating()) return;
    double t = now();
    double frame = lastDrive_ > 0.0 ? std::clamp(t - lastDrive_, 0.0, 0.1) : 0.0;
    lastDrive_ = t;
    // ---- the shown time: one clock for every shown robot (they are stepped together)
    double head = view_[0].simT;
    if (head <= 0.0 || view_[0].samples.empty()) return;
    double oldest = view_[0].samples.front().first;
    if (viewMode == 1) {  // real speed: replay the last seconds at real time; when caught up, start them again
        const double replay = 6.0;
        if (playT_ < 0.0 || playT_ >= head) playT_ = std::max(oldest, head - replay);
        else playT_ += frame;
    } else {  // smooth: the measured stream speed, held about 1.5 s of stream behind (bridges the network updates)
        double rate = prodRate_ > 0.0 ? prodRate_ : 0.0;
        double target = std::max(3.0 * streamDt_, rate * 1.5);
        if (playT_ < 0.0 || head - playT_ > target * 4.0 + 1.0) playT_ = std::max(oldest, head - target);
        double lag = head - playT_;
        double speed = rate * std::clamp(1.0 + 0.5 * (lag - target) / std::max(target, 1e-3), 0.25, 2.0);
        if (rate <= 0.0) speed = lag > target ? 1.0 : 0.0;  // (before the first measurement)
        playT_ = std::min(head, playT_ + frame * speed);
    }
    for (ViewRobot& v : view_) {
        if (v.samples.empty()) continue;
        if (!v.mapped) {
            const RobotInfo* info = w.robotInfo(v.robotId);
            if (!info) continue;  // (still compiling)
            v.jointMap.clear();
            for (const auto& [name, adr] : streamJoints_)
                for (int k = 0; k < (int)info->joints.size(); k++)
                    if (info->joints[k].name == name) v.jointMap.push_back({k, adr});
            v.mapped = true;
        }
        // the pose at the shown time: blended between the two samples around it (not across an episode reset)
        auto it = std::lower_bound(v.samples.begin(), v.samples.end(), playT_,
                                   [](const std::pair<double, std::vector<float>>& s, double x) { return s.first < x; });
        std::vector<float> q;
        if (it == v.samples.begin()) q = it->second;
        else if (it == v.samples.end()) q = v.samples.back().second;
        else {
            const auto& [t1, q1] = *it;
            const auto& [t0, q0] = *std::prev(it);
            q = q1;
            float a = (float)std::clamp((playT_ - t0) / std::max(t1 - t0, 1e-6), 0.0, 1.0);
            bool reset = streamFreeAdr_ >= 0 && streamFreeAdr_ + 1 < (int)q1.size() && q0.size() == q1.size() &&
                         glm::length(glm::vec2(q1[streamFreeAdr_] - q0[streamFreeAdr_], q1[streamFreeAdr_ + 1] - q0[streamFreeAdr_ + 1])) > 0.3f;
            if (q0.size() == q1.size() && !reset)
                for (size_t i = 0; i < q.size(); i++) q[i] = q0[i] + (q1[i] - q0[i]) * a;
            else if (a < 0.5f)
                q = q0;
        }
        glm::vec3 pos = v.cell;
        glm::quat rot(1, 0, 0, 0);
        if (streamFreeAdr_ >= 0 && streamFreeAdr_ + 7 <= (int)q.size()) {
            const float* f = q.data() + streamFreeAdr_;
            pos += viewInPlace ? glm::vec3(0.0f, 0.0f, f[2]) : glm::vec3(f[0], f[1], f[2]);
            rot = glm::normalize(glm::quat(f[3], f[4], f[5], f[6]));
        }
        std::vector<std::pair<int, float>> joints;
        joints.reserve(v.jointMap.size());
        for (const auto& [k, adr] : v.jointMap)
            if (adr < (int)q.size()) joints.push_back({k, q[adr]});
        w.setRobotPose(v.robotId, pos, rot, joints);
    }
}

// ------------------------------------------------------------------ runs and tools
void Training::scanRuns() {
    runs.clear();
    std::error_code ec;
    fs::path base = fs::path(root) / "runs";
    for (const auto& td : fs::directory_iterator(base, ec)) {
        if (!td.is_directory()) continue;
        for (const auto& rd : fs::directory_iterator(td.path(), ec)) {
            if (!rd.is_directory()) continue;
            Run r;
            r.dir = rd.path().string();
            std::string stamp = rd.path().filename().string();  // 20261129_114707
            if (stamp.size() == 15)
                stamp = stamp.substr(0, 4) + "-" + stamp.substr(4, 2) + "-" + stamp.substr(6, 2) + " " + stamp.substr(9, 2) + ":" +
                        stamp.substr(11, 2);
            r.label = td.path().filename().string() + "   " + stamp;
            std::vector<std::pair<int, std::string>> ck;
            fs::file_time_type clipTime{};
            for (const auto& f : fs::directory_iterator(rd.path(), ec)) {
                std::string fn = f.path().filename().string();
                if (fn.rfind("model_", 0) == 0 && f.path().extension() == ".pt")
                    ck.push_back({atoi(fn.c_str() + 6), f.path().string()});
                if (f.path().extension() == ".gif" && (!r.hasClip || f.last_write_time() > clipTime)) {
                    r.hasClip = true;
                    r.clip = f.path().string();
                    clipTime = f.last_write_time();
                }
            }
            std::sort(ck.begin(), ck.end());
            for (auto& c : ck) r.checkpoints.push_back(c.second);
            if (!ck.empty()) r.latest = ck.back().second, r.latestIt = ck.back().first;
            if (!ck.empty()) {
                fs::path pol = fs::path(r.latest).replace_extension(".policy");
                if (fs::exists(pol, ec) && fs::last_write_time(pol, ec) >= fs::last_write_time(r.latest, ec)) r.policy = pol.string();
                try {
                    std::ifstream tf(rd.path() / "task.json");
                    json tj = json::parse(tf);
                    r.robot = (fs::path(root) / tj.value("robot", "")).lexically_normal().string();
                    r.task = tj.value("name", td.path().filename().string());
                } catch (...) {
                }
            }
            if (fs::exists(rd.path() / "evaluation.json", ec)) r.evaluation = evaluationLine((rd.path() / "evaluation.json").string());
            if (!ck.empty()) runs.push_back(std::move(r));
        }
    }
    std::sort(runs.begin(), runs.end(), [](const Run& a, const Run& b) {
        return fs::path(a.dir).filename() > fs::path(b.dir).filename();
    });
}

bool Training::exportBusy() const { return impl_->exportProc && !exited(impl_->exportProc); }

bool Training::usePolicy(App& app, const Run& run, uint32_t robotId, std::string& err) {
    Impl& I = *impl_;
    if (!run.policy.empty()) {
        if (!app.physics.setRobotPolicy(robotId, run.policy, &err)) return false;
        policyStatus = "Policy loaded.";
        return true;
    }
    if (exportBusy()) {
        err = "a policy is already being exported";
        return false;
    }
    fs::path py = paths::python();
    I.exportOut = fs::path(run.latest).replace_extension(".policy").string();
    std::string cmd = quote(py.string()) + " -u -I tools\\train\\export_policy.py " + quote(run.latest) + " " + quote(I.exportOut);
    I.exportProc = launch(cmd, root, (fs::path(root) / "runs" / "_export.log").string(), err);
    if (!I.exportProc) return false;
    I.exportRobot = robotId;
    I.exportPlay = false;
    policyStatus = "Exporting " + fs::path(run.latest).filename().string() + " for the engine...";
    return true;
}

uint32_t Training::driveInScene(App& app, const Run& run, std::string& err) {
    if (run.robot.empty() || !fs::exists(run.robot)) {
        err = "the run's robot file is missing: " + run.robot;
        return 0;
    }
    PhysicsWorld& w = app.physics;
    if (w.simulating()) physapp::stop(app);
    glm::vec3 at = app.camera.pivot;
    RayHit h;
    if (w.raycast(at + glm::vec3(0, 0, 2.0f), glm::vec3(0, 0, -1), 50.0f, h)) at.z = h.point.z;
    else at.z = w.settings.ground ? w.settings.groundHeight : 0.0f;
    uint32_t id = w.addRobot(run.robot, at, &err);
    if (!id) return 0;
    if (RobotDesc* d = w.findRobot(id)) d->name += " (policy)";
    if (!usePolicy(app, run, id, err)) {
        w.removeRobot(id);
        return 0;
    }
    app.selectedRobot = id;
    app.selectedBody = 0;
    w.settings.walker = false;  // the camera stays free (and follows the robot) instead of first person
    app.camera.pivot = at + glm::vec3(0, 0, 0.3f);
    app.camera.distance = std::min(app.camera.distance, 3.0f);
    if (exportBusy()) impl_->exportPlay = true;
    else physapp::play(app);
    return id;
}

bool Training::clipBusy() const { return impl_->clipProc && !exited(impl_->clipProc); }

bool Training::renderClip(const std::string& checkpoint, std::string& err) {
    Impl& I = *impl_;
    if (clipBusy()) {
        err = "a clip is already being rendered";
        return false;
    }
    fs::path py = paths::python();
    fs::path ck(checkpoint);
    I.clipOut = (ck.parent_path() / (ck.stem().string() + "_play.gif")).string();
    std::string cmd = quote(py.string()) + " -u -I tools\\train\\play.py " + quote(checkpoint) + " " + quote(I.clipOut);
    I.clipProc = launch(cmd, root, (fs::path(root) / "runs" / "_clip.log").string(), err);
    if (!I.clipProc) return false;
    clipStatus = "Rendering a clip of " + ck.filename().string() + "...";
    return true;
}

bool Training::evalBusy() const { return impl_->evalProc != nullptr; }

bool Training::evaluate(const Run& run, std::string& err) {
    Impl& I = *impl_;
    if (evalBusy()) {
        err = "an evaluation is already running";
        return false;
    }
    fs::path py = paths::python();
    I.evalRun = run.dir;
    std::string cmd = quote(py.string()) + " -u -I tools\\train\\evaluate.py " + quote(run.latest) + " --envs 64 --seconds 30 --json " +
                      quote((fs::path(run.dir) / "evaluation.json").string());
    I.evalProc = launch(cmd, root, (fs::path(root) / "runs" / "_evaluate.log").string(), err, true);
    if (!I.evalProc) return false;
    evalStatus = "Evaluating " + fs::path(run.latest).filename().string() + " (64 robots, 30 s)...";
    return true;
}

bool Training::continueRun(App& app, const Run& run, std::string& err) {
    int idx = -1;
    scanTasks();
    for (int i = 0; i < (int)taskFiles.size(); i++)
        if (taskFiles[i] == run.task + ".json") idx = i;
    if (idx < 0) {
        err = "tasks/" + run.task + ".json is gone: nothing to continue";
        return false;
    }
    if (idx != taskIndex && !loadTask(idx, err)) return false;
    resumeFrom = run.latest;
    bool ok = start(app, err);
    resumeFrom.clear();
    if (ok) status_ = "Continuing " + run.task + " from " + fs::path(run.latest).filename().string() + "...";
    return ok;
}

void Training::openPath(const std::string& path) {
    ShellExecuteW(nullptr, L"open", widen(path).c_str(), nullptr, nullptr, SW_SHOWNORMAL);
}

void Training::openTensorBoard() {
    Impl& I = *impl_;
    if (I.tbProc && !exited(I.tbProc)) {
        ShellExecuteW(nullptr, L"open", L"http://localhost:6006", nullptr, nullptr, SW_SHOWNORMAL);
        return;
    }
    if (I.tbProc) CloseHandle(I.tbProc);
    I.tbProc = nullptr;
    tbReady = false;
    std::string err;
    fs::path py = paths::python();  // (python -m tensorboard: works in the portable Python too, unlike Scripts\tensorboard.exe)
    if (portOpen(6006)) {  // (one started earlier, e.g. by hand)
        tbReady = true;
        if (!std::getenv("BRT_NO_BROWSER")) ShellExecuteW(nullptr, L"open", L"http://localhost:6006", nullptr, nullptr, SW_SHOWNORMAL);
        return;
    }
    std::error_code ec;
    if (py.empty() || !fs::exists(fs::path(py).parent_path() / (py.parent_path().filename() == "Scripts" ? "../Lib" : "Lib") / "site-packages" / "tensorboard", ec)) {
        clipStatus = "TensorBoard is not installed in Electro's Python.";
        return;
    }
    I.tbProc = launch(quote(py.string()) + " -I -m tensorboard.main --logdir runs --port 6006", root, (fs::path(root) / "runs" / "_tensorboard.log").string(), err);
    if (!I.tbProc) {
        clipStatus = err;
        return;
    }
    clipStatus = "Starting TensorBoard...";
    I.tbOpenAt = now() + 1.0;  // then checked twice a second until it listens
    I.tbDeadline = now() + 60.0;
}

}  // namespace train
