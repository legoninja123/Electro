#include "hardware.h"

#include "app.h"

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <GLFW/glfw3.h>
#include <windows.h>

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>

namespace hw {

const char* simulatedPortName() { return "Simulated device"; }

namespace {
double nowSeconds() {
    static LARGE_INTEGER f{};
    if (!f.QuadPart) QueryPerformanceFrequency(&f);
    LARGE_INTEGER c;
    QueryPerformanceCounter(&c);
    return (double)c.QuadPart / (double)f.QuadPart;
}
}  // namespace

Link::Link() { refreshPorts(); }
Link::~Link() { close(); }

void Link::refreshPorts() {
    ports.clear();
    HKEY key;
    if (RegOpenKeyExA(HKEY_LOCAL_MACHINE, "HARDWARE\\DEVICEMAP\\SERIALCOMM", 0, KEY_READ, &key) == ERROR_SUCCESS) {
        for (DWORD i = 0;; i++) {
            char name[256], data[64];
            DWORD nl = sizeof(name), dl = sizeof(data), type = 0;
            if (RegEnumValueA(key, i, name, &nl, nullptr, &type, (BYTE*)data, &dl) != ERROR_SUCCESS) break;
            if (type == REG_SZ) ports.emplace_back(data, strnlen(data, dl));
        }
        RegCloseKey(key);
    }
    std::sort(ports.begin(), ports.end(), [](const std::string& a, const std::string& b) {
        return a.size() != b.size() ? a.size() < b.size() : a < b;  // COM2 before COM10
    });
    ports.push_back(simulatedPortName());
    if (port.empty()) port = ports.size() > 1 ? ports.front() : ports.back();  // (a saved port stays, even unplugged)
}

bool Link::connected() const { return handle_ != nullptr || simulated_; }

bool Link::open(std::string& err) {
    close();
    for (Channel& c : channels) c.seen = false, c.lo = c.hi = 0.0f;
    if (port == simulatedPortName()) {
        simulated_ = true;
        simTime_ = 0.0;
        status_ = "Simulated device: pot1-pot4 (0-4095) and btn, 50 lines a second";
        return true;
    }
    std::string path = "\\\\.\\" + port;
    HANDLE h = CreateFileA(path.c_str(), GENERIC_READ | GENERIC_WRITE, 0, nullptr, OPEN_EXISTING, 0, nullptr);
    if (h == INVALID_HANDLE_VALUE) {
        DWORD e = GetLastError();
        err = port + ": " + (e == ERROR_ACCESS_DENIED ? "in use by another program (serial monitor, IDE...)"
                             : e == ERROR_FILE_NOT_FOUND ? "not found (unplugged?)"
                                                         : "cannot open (error " + std::to_string(e) + ")");
        status_ = err;
        return false;
    }
    DCB dcb{};
    dcb.DCBlength = sizeof(dcb);
    GetCommState(h, &dcb);
    dcb.BaudRate = (DWORD)baud;
    dcb.ByteSize = 8;
    dcb.Parity = NOPARITY;
    dcb.StopBits = ONESTOPBIT;
    dcb.fBinary = TRUE;
    dcb.fParity = FALSE;
    dcb.fOutxCtsFlow = FALSE;
    dcb.fOutxDsrFlow = FALSE;
    dcb.fDtrControl = dtr ? DTR_CONTROL_ENABLE : DTR_CONTROL_DISABLE;
    dcb.fRtsControl = rts ? RTS_CONTROL_ENABLE : RTS_CONTROL_DISABLE;
    dcb.fOutX = dcb.fInX = FALSE;
    if (!SetCommState(h, &dcb)) {
        CloseHandle(h);
        err = port + ": baud rate " + std::to_string(baud) + " not accepted";
        status_ = err;
        return false;
    }
    COMMTIMEOUTS to{};
    to.ReadIntervalTimeout = MAXDWORD;  // ReadFile returns at once with what has arrived
    SetCommTimeouts(h, &to);
    PurgeComm(h, PURGE_RXCLEAR | PURGE_TXCLEAR);
    handle_ = h;
    rx_.clear();
    status_ = "Connected to " + port + " at " + std::to_string(baud) + " baud, waiting for data...";
    return true;
}

void Link::close() {
    if (handle_) CloseHandle((HANDLE)handle_);
    handle_ = nullptr;
    simulated_ = false;
    lps_ = 0.0f;
    if (status_.rfind("Connected", 0) == 0 || status_.rfind("Receiving", 0) == 0 || status_.rfind("Simulated", 0) == 0)
        status_ = "Disconnected";
}

Channel* Link::findChannel(const std::string& key) {
    for (Channel& c : channels)
        if (c.key == key) return &c;
    return nullptr;
}

void Link::feedLine(const std::string& raw, double time) {
    std::string line = raw;
    while (!line.empty() && (line.back() == '\r' || line.back() == '\n' || line.back() == ' ')) line.pop_back();
    if (line.empty() || line[0] == '#') return;
    recent_.push_back(line);
    if (recent_.size() > 6) recent_.pop_front();
    lineCount_++;
    // tokens split on , ; tab space; a token is name:value, name=value or a bare number
    std::vector<std::string> tokens;
    std::string cur;
    for (char ch : line) {
        if (ch == ',' || ch == ';' || ch == '\t' || ch == ' ') {
            if (!cur.empty()) tokens.push_back(cur), cur.clear();
        } else cur += ch;
    }
    if (!cur.empty()) tokens.push_back(cur);
    int index = 0;
    for (const std::string& t : tokens) {
        std::string key, num;
        size_t sep = t.find_first_of(":=");
        if (sep != std::string::npos) key = t.substr(0, sep), num = t.substr(sep + 1);
        else {
            num = t;
            key = "ch" + std::to_string(++index);
        }
        if (key.empty() || num.empty()) continue;
        char* end = nullptr;
        double v = strtod(num.c_str(), &end);
        if (end == num.c_str() || !std::isfinite(v)) continue;  // not a number: ignored
        Channel* c = findChannel(key);
        if (!c) {
            channels.push_back({key, key});
            c = &channels.back();
            dirty_ = true;
        }
        c->value = (float)v;
        if (!c->seen) c->lo = c->hi = (float)v;
        c->lo = std::min(c->lo, (float)v);
        c->hi = std::max(c->hi, (float)v);
        c->seen = true;
        c->lastTime = time;
    }
}

static float deadZone(float v) { return std::fabs(v) < 0.12f ? 0.0f : (v - std::copysign(0.12f, v)) / 0.88f; }
float Pad::lx() const { return present ? deadZone(axes[GLFW_GAMEPAD_AXIS_LEFT_X]) : 0.0f; }
float Pad::ly() const { return present ? -deadZone(axes[GLFW_GAMEPAD_AXIS_LEFT_Y]) : 0.0f; }
float Pad::rx() const { return present ? deadZone(axes[GLFW_GAMEPAD_AXIS_RIGHT_X]) : 0.0f; }
float Pad::ry() const { return present ? -deadZone(axes[GLFW_GAMEPAD_AXIS_RIGHT_Y]) : 0.0f; }

void Link::setChannel(const std::string& key, float v, double time) {
    Channel* c = findChannel(key);
    if (!c) {
        channels.push_back({key, key});
        c = &channels.back();
        markDirty();
    }
    c->value = v;
    if (!c->seen) c->lo = c->hi = v;
    c->lo = std::min(c->lo, v), c->hi = std::max(c->hi, v);
    c->seen = true;
    c->lastTime = time;
}

void Link::pollGamepad(double time) {
    pad.present = false;
    if (!gamepad) return;
    for (int jid = GLFW_JOYSTICK_1; jid <= GLFW_JOYSTICK_LAST; jid++) {
        GLFWgamepadstate st;
        if (!glfwJoystickIsGamepad(jid) || !glfwGetGamepadState(jid, &st)) continue;
        pad.present = true;
        const char* n = glfwGetGamepadName(jid);
        pad.name = n ? n : "Gamepad";
        for (int i = 0; i < 6; i++) pad.axes[i] = st.axes[i];
        for (int i = 0; i < 15; i++) pad.buttons[i] = st.buttons[i];
        break;
    }
    if (!pad.present) return;
    setChannel("pad.lx", pad.lx(), time), setChannel("pad.ly", pad.ly(), time);
    setChannel("pad.rx", pad.rx(), time), setChannel("pad.ry", pad.ry(), time);
    setChannel("pad.lt", (pad.axes[GLFW_GAMEPAD_AXIS_LEFT_TRIGGER] + 1.0f) * 0.5f, time);
    setChannel("pad.rt", (pad.axes[GLFW_GAMEPAD_AXIS_RIGHT_TRIGGER] + 1.0f) * 0.5f, time);
    static const std::pair<const char*, int> B[] = {{"pad.a", GLFW_GAMEPAD_BUTTON_A}, {"pad.b", GLFW_GAMEPAD_BUTTON_B},
                                                     {"pad.x", GLFW_GAMEPAD_BUTTON_X}, {"pad.y", GLFW_GAMEPAD_BUTTON_Y},
                                                     {"pad.lb", GLFW_GAMEPAD_BUTTON_LEFT_BUMPER}, {"pad.rb", GLFW_GAMEPAD_BUTTON_RIGHT_BUMPER},
                                                     {"pad.back", GLFW_GAMEPAD_BUTTON_BACK}, {"pad.start", GLFW_GAMEPAD_BUTTON_START},
                                                     {"pad.up", GLFW_GAMEPAD_BUTTON_DPAD_UP}, {"pad.down", GLFW_GAMEPAD_BUTTON_DPAD_DOWN},
                                                     {"pad.left", GLFW_GAMEPAD_BUTTON_DPAD_LEFT}, {"pad.right", GLFW_GAMEPAD_BUTTON_DPAD_RIGHT}};
    for (const auto& [k, b] : B) setChannel(k, pad.buttons[b] ? 1.0f : 0.0f, time);
}

void Link::update(App& app, float dt) {
    double t = nowSeconds();
    pollGamepad(t);
    if (simulated_) {
        simTime_ += dt;
        while (simNext_ <= simTime_) {  // 50 lines a second, like a microcontroller loop
            double s = simNext_;
            char line[160];
            int btn = std::fmod(s, 4.0) < 2.0 ? 0 : 1;
            snprintf(line, sizeof(line), "pot1:%d,pot2:%d,pot3:%d,pot4:%d,btn:%d", (int)(2047 + 1800 * std::sin(s * 0.9)),
                     (int)(2047 + 1500 * std::sin(s * 0.6 + 1.0)), (int)(2047 + 1200 * std::sin(s * 1.3 + 2.0)),
                     (int)(2047 + 1800 * std::sin(s * 0.4 + 0.5)), btn);
            feedLine(line, t);
            simNext_ += 0.02;
        }
    } else if (handle_) {
        char buf[4096];
        for (int guard = 0; guard < 16; guard++) {
            DWORD n = 0;
            if (!ReadFile((HANDLE)handle_, buf, sizeof(buf), &n, nullptr)) {
                status_ = port + " stopped responding (unplugged?)";
                close();
                status_ = port + " stopped responding (unplugged?)";
                break;
            }
            if (n == 0) break;
            rx_.append(buf, n);
        }
        size_t nl;
        while ((nl = rx_.find('\n')) != std::string::npos) {
            feedLine(rx_.substr(0, nl), t);
            rx_.erase(0, nl + 1);
        }
        if (rx_.size() > 4096) rx_.clear();  // no line ends: not text data
    }
    if (t - lpsTime_ >= 0.5) {
        lps_ = (float)(lineCount_ / std::max(t - lpsTime_, 1e-3));
        lineCount_ = 0;
        lpsTime_ = t;
        if (handle_ && lps_ > 0.0f) status_ = "Receiving from " + port + " at " + std::to_string(baud) + " baud";
    }
    apply(app, dt);
}

void Link::apply(App& app, float dt) {
    PhysicsWorld& w = app.physics;
    for (Mapping& m : mappings) {
        m.status.clear();
        if (!m.enabled) {
            m.status = "off";
            continue;
        }
        Channel* c = findChannel(m.channel);
        if (!c || !c->seen) {
            m.status = "no data on this channel";
            continue;
        }
        if (m.learning) {
            if (!m.started) m.inMin = m.inMax = c->value;
            m.inMin = std::min(m.inMin, c->value);
            m.inMax = std::max(m.inMax, c->value);
        }
        RobotDesc* rd = nullptr;
        for (const RobotDesc& r : w.robots())
            if (r.name == m.robot && !r.transient) rd = w.findRobot(r.id);
        const RobotInfo* info = rd ? w.robotInfo(rd->id) : nullptr;
        if (!info) {
            m.status = rd ? "robot loading" : "robot not in the scene";
            continue;
        }
        const RobotJoint* j = nullptr;
        int ji = -1;
        for (size_t k = 0; k < info->joints.size(); k++)
            if (info->joints[k].name == m.joint) j = &info->joints[k], ji = (int)k;
        if (!j) {
            m.status = "no joint named " + m.joint;
            continue;
        }
        float span = m.inMax - m.inMin;
        float u = std::fabs(span) > 1e-9f ? (c->value - m.inMin) / span : 0.5f;
        u = std::clamp(u, 0.0f, 1.0f);
        if (m.invert) u = 1.0f - u;
        float lo = std::min(m.outMin, m.outMax), hi = std::max(m.outMin, m.outMax);
        if (j->limited) lo = std::max(lo, std::min(j->lo, j->hi)), hi = std::min(hi, std::max(j->lo, j->hi));
        if (m.rate) {  // the input's offset from its centre moves the joint (from where it is when it starts)
            if (!m.started) m.current = std::clamp(w.jointPosition(*j), lo, hi);
            float v = 2.0f * u - 1.0f;
            v = std::fabs(v) < 0.08f ? 0.0f : v;
            m.current = std::clamp(m.current + v * m.rateSpeed * dt, lo, hi);
        } else {
            float target = m.outMin + u * (m.outMax - m.outMin);
            if (j->limited) target = std::clamp(target, std::min(j->lo, j->hi), std::max(j->lo, j->hi));
            if (!m.started || m.smoothing <= 0.0f) m.current = target;
            else m.current += (target - m.current) * (1.0f - std::exp(-dt / m.smoothing));
        }
        m.started = true;
        // its position servo
        const RobotActuator* act = nullptr;
        for (const RobotActuator& a : info->actuators)
            if (a.joint == ji && a.kind == ActuatorKind::Position) act = &a;
        if (w.simulating()) {
            if (!act) {
                m.status = "this joint has no position motor (only works while editing)";
                continue;
            }
            rd->ctrl[act->name] = m.current;
        } else {
            auto ip = rd->initPose.find(m.joint);
            if (ip == rd->initPose.end() || std::fabs(ip->second - m.current) > 1e-4f) {
                rd->initPose[m.joint] = m.current;
                if (act) rd->ctrl[act->name] = m.current;
                w.changed();
            }
        }
    }
}

bool Link::save(const std::string& path) const {
    nlohmann::ordered_json j;
    j["port"] = port;
    j["baud"] = baud;
    j["dtr"] = dtr;
    j["rts"] = rts;
    j["gamepad"] = gamepad;
    for (const Channel& c : channels) j["channels"].push_back({{"key", c.key}, {"name", c.name}});
    for (const Mapping& m : mappings)
        j["mappings"].push_back({{"enabled", m.enabled}, {"channel", m.channel}, {"robot", m.robot}, {"joint", m.joint},
                                 {"in", {m.inMin, m.inMax}}, {"out", {m.outMin, m.outMax}}, {"invert", m.invert},
                                 {"smoothing", m.smoothing}, {"rate", m.rate}, {"rate_speed", m.rateSpeed}});
    std::ofstream f(path);
    if (!f) return false;
    f << j.dump(2);
    return true;
}

bool Link::load(const std::string& path) {
    std::ifstream f(path);
    if (!f) return false;
    try {
        nlohmann::json j = nlohmann::json::parse(f);
        port = j.value("port", port);
        gamepad = j.value("gamepad", gamepad);
        baud = j.value("baud", baud);
        dtr = j.value("dtr", dtr);
        rts = j.value("rts", rts);
        channels.clear();
        for (const auto& c : j.value("channels", nlohmann::json::array())) {
            Channel ch;
            ch.key = c.value("key", "");
            ch.name = c.value("name", ch.key);
            if (!ch.key.empty()) channels.push_back(ch);
        }
        mappings.clear();
        for (const auto& m : j.value("mappings", nlohmann::json::array())) {
            Mapping mp;
            mp.enabled = m.value("enabled", true);
            mp.channel = m.value("channel", "");
            mp.robot = m.value("robot", "");
            mp.joint = m.value("joint", "");
            if (m.contains("in")) mp.inMin = m["in"][0], mp.inMax = m["in"][1];
            if (m.contains("out")) mp.outMin = m["out"][0], mp.outMax = m["out"][1];
            mp.invert = m.value("invert", false);
            mp.smoothing = m.value("smoothing", 0.05f);
            mp.rate = m.value("rate", false);
            mp.rateSpeed = m.value("rate_speed", 1.0f);
            mappings.push_back(mp);
        }
    } catch (...) {
        return false;
    }
    return true;
}

}  // namespace hw
