#include "servo_library.h"

#include "settings.h"

#include <algorithm>
#include <cstdio>
#include <fstream>
#include <sstream>

namespace servolib {
namespace {
std::vector<ServoPreset> g_user, g_all;
bool g_loaded = false, g_readOnly = false;

ServoPreset make(const char* name, float kgcm, float secPer60, float deadbandDeg, float backlashDeg, float delayMs, const char* note) {
    ServoPreset p;
    p.name = name;
    p.torque = kgcmToNm(kgcm);
    p.speed = secPer60ToRadS(secPer60);
    p.deadband = deadbandDeg * 0.0174533f;
    p.backlash = backlashDeg * 0.0174533f;
    p.delay = delayMs * 0.001f;
    p.builtin = true;
    p.note = note;
    return p;
}

void load() {
    g_loaded = true;
    g_user.clear();
    if (g_readOnly) {  // (tests: only the built-ins, whatever the user has made)
        rebuild();
        return;
    }
    std::ifstream in(libraryPath());
    std::string line;
    while (std::getline(in, line)) {
        std::istringstream ls(line);
        std::string tag;
        ls >> tag;
        if (tag == "preset") {
            ServoPreset p;
            ls >> p.torque >> p.speed >> p.deadband >> p.backlash >> p.delay;
            if (!ls) continue;
            std::getline(ls >> std::ws, p.name);
            if (!p.name.empty()) g_user.push_back(p);
        } else if (tag == "note" && !g_user.empty()) {
            std::getline(ls >> std::ws, g_user.back().note);
        }
    }
    rebuild();
}
}  // namespace

std::vector<ServoPreset> builtins() {
    // Typical datasheet values (stall torque and speed at ~5-6 V; deadband from the pulse-width deadband, 1 us ~ 0.1 deg;
    // backlash of the gear train; delay: the 50 Hz PWM frame plus the servo's own reaction). Check your servo's sheet.
    return {
        make("SG90 (9 g micro)", 1.8f, 0.10f, 1.0f, 1.5f, 20.0f, "Plastic gears, 4.8 V. Common on small kits."),
        make("MG90S (metal micro)", 2.2f, 0.10f, 1.0f, 1.0f, 20.0f, "Metal gears, 4.8-6 V."),
        make("MG996R (standard)", 11.0f, 0.15f, 0.5f, 1.0f, 20.0f, "Metal gears, 6 V. Hobby arms, grippers."),
        make("DS3218 (20 kg)", 20.0f, 0.14f, 0.3f, 0.5f, 20.0f, "Digital, metal gears, 6.8 V."),
        make("Braccio SR431 (base, shoulder, elbow)", 12.2f, 0.20f, 0.5f, 1.0f, 20.0f,
             "Arduino Braccio M1-M3, 4.8 V."),
        make("Braccio SR311 (wrist, gripper)", 3.1f, 0.14f, 1.0f, 1.5f, 20.0f, "Arduino Braccio M4-M6, 4.8 V."),
        make("Dynamixel XL430-W250", 14.3f, 0.175f, 0.1f, 0.25f, 2.0f, "Smart servo, 11.1 V, position control at 1 kHz."),
    };
}

std::string libraryPath() { return userFile("servo_presets.txt"); }

void rebuild() {
    g_all = builtins();
    g_all.insert(g_all.end(), g_user.begin(), g_user.end());
}

const std::vector<ServoPreset>& all() {
    if (!g_loaded) load();
    return g_all;
}

std::vector<ServoPreset>& user() {
    if (!g_loaded) load();
    return g_user;
}

void setReadOnly(bool ro) { g_readOnly = ro; }

bool save() {
    if (g_readOnly) {
        rebuild();
        return true;
    }
    FILE* f = fopen(libraryPath().c_str(), "w");
    if (!f) return false;
    fprintf(f, "# Electro servo presets: preset <stall torque N*m> <speed rad/s> <deadband rad> <backlash rad> <delay s> <name>\n");
    for (const ServoPreset& p : g_user) {
        fprintf(f, "preset %.9g %.9g %.9g %.9g %.9g %s\n", p.torque, p.speed, p.deadband, p.backlash, p.delay, p.name.c_str());
        if (!p.note.empty()) fprintf(f, "note %s\n", p.note.c_str());
    }
    fclose(f);
    rebuild();
    return true;
}

const ServoPreset* find(const std::string& name) {
    for (const ServoPreset& p : all())
        if (p.name == name) return &p;
    return nullptr;
}

std::string uniqueName(const std::string& base) {
    std::string n = base;
    for (int k = 2; find(n); k++) n = base + " " + std::to_string(k);
    return n;
}

}  // namespace servolib
