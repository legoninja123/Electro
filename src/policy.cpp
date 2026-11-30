#include "policy.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>

namespace policy {

void Policy::run(const float* obs, float* action) const {
    thread_local std::vector<float> a, b;
    a.resize(numObs);
    for (int i = 0; i < numObs; i++) a[i] = (obs[i] - obsMean[i]) / obsDen[i];
    for (const Layer& L : layers) {
        b.assign(L.out, 0.0f);
        for (int o = 0; o < L.out; o++) {
            const float* w = L.w.data() + (size_t)o * L.in;
            float s = L.b[o];
            for (int i = 0; i < L.in; i++) s += w[i] * a[i];
            b[o] = L.act == 1 ? (s > 0.0f ? s : std::expm1(s)) : L.act == 2 ? std::max(s, 0.0f) : L.act == 3 ? std::tanh(s) : s;
        }
        a.swap(b);
    }
    std::memcpy(action, a.data(), sizeof(float) * numActions);
}

std::shared_ptr<const Policy> load(const std::string& path, std::string& err) {
    using nlohmann::json;
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        err = "cannot open " + path;
        return nullptr;
    }
    std::string magic, line;
    std::getline(f, magic);
    if (magic.rfind("BRTPOLICY 1", 0) != 0) {
        err = path + " is not a policy file (export it with tools/train/export_policy.py)";
        return nullptr;
    }
    std::getline(f, line);
    auto P = std::make_shared<Policy>();
    try {
        json h = json::parse(line);
        P->path = path;
        P->task = h.value("task", "");
        P->robot = h.value("robot", "");
        P->checkpoint = h.value("checkpoint", "");
        P->joints = h.at("joints").get<std::vector<std::string>>();
        P->defaultPos = h.at("default_joint_pos").get<std::vector<float>>();
        P->torqueLimit = h.at("torque_limit").get<std::vector<float>>();
        P->kp = h.at("kp");
        P->kd = h.at("kd");
        P->actionScale = h.at("action_scale");
        P->actionClip = h.at("action_clip");
        P->controlDt = h.at("control_dt");
        P->physicsDt = h.value("physics_dt", 0.004f);
        P->baseHeight = h.value("base_height", 0.3f);
        const json& c = h.at("commands");
        for (int k = 0; k < 2; k++) {
            P->velX[k] = c.at("lin_vel_x")[k];
            P->velY[k] = c.at("lin_vel_y")[k];
            P->yawRate[k] = c.at("ang_vel_z")[k];
        }
        P->numActions = (int)P->joints.size();
        for (const json& t : h.at("observations")) {
            std::string n = t.at("term");
            Policy::Term term{Obs::BaseAngVel, t.at("size"), t.value("noise", -1.0f)};
            if (n == "base_ang_vel") term.kind = Obs::BaseAngVel;
            else if (n == "base_lin_vel") term.kind = Obs::BaseLinVel;
            else if (n == "projected_gravity") term.kind = Obs::ProjectedGravity;
            else if (n == "command") term.kind = Obs::Command;
            else if (n == "joint_pos") term.kind = Obs::JointPos;
            else if (n == "joint_vel") term.kind = Obs::JointVel;
            else if (n == "last_action") term.kind = Obs::LastAction;
            else throw std::runtime_error("unknown observation " + n);
            P->obs.push_back(term);
            P->numObs += term.size;
        }
        P->obsScale = h.at("obs_scale").get<std::vector<float>>();
        // arrays (float32, in the header's order)
        std::vector<std::pair<std::string, std::vector<float>>> arrays;
        for (const json& a : h.at("arrays")) {
            std::vector<float> v((size_t)a.at("count").get<int64_t>());
            f.read(reinterpret_cast<char*>(v.data()), (std::streamsize)(v.size() * sizeof(float)));
            if (!f) throw std::runtime_error("file is truncated");
            arrays.emplace_back(a.at("name").get<std::string>(), std::move(v));
        }
        auto take = [&](const std::string& n) {
            for (auto& [k, v] : arrays)
                if (k == n) return std::move(v);
            throw std::runtime_error("missing array " + n);
        };
        P->obsMean = take("obs_mean");
        P->obsDen = take("obs_den");
        int k = 0;
        for (const json& l : h.at("layers")) {
            Policy::Layer L;
            L.in = l.at("in");
            L.out = l.at("out");
            std::string a = l.value("activation", "linear");
            L.act = a == "elu" ? 1 : a == "relu" ? 2 : a == "tanh" ? 3 : 0;
            if (L.act == 0 && a != "linear") throw std::runtime_error("unknown activation " + a);
            L.w = take("w" + std::to_string(k));
            L.b = take("b" + std::to_string(k));
            if ((int)L.w.size() != L.in * L.out || (int)L.b.size() != L.out) throw std::runtime_error("bad layer size");
            P->layers.push_back(std::move(L));
            k++;
        }
        if (P->layers.empty() || P->layers.front().in != P->numObs || P->layers.back().out != P->numActions ||
            (int)P->obsScale.size() != P->numObs || (int)P->obsMean.size() != P->numObs || (int)P->defaultPos.size() != P->numActions ||
            (int)P->torqueLimit.size() != P->numActions)
            throw std::runtime_error("sizes do not match");
        for (size_t i = 1; i < P->layers.size(); i++)
            if (P->layers[i].in != P->layers[i - 1].out) throw std::runtime_error("layers do not chain");
        // check: the exporter's samples must give the same actions here
        std::vector<float> act(P->numActions);
        for (const json& s : h.value("check", json::array())) {
            std::vector<float> o = s.at("obs").get<std::vector<float>>(), want = s.at("action").get<std::vector<float>>();
            if ((int)o.size() != P->numObs || (int)want.size() != P->numActions) continue;
            P->run(o.data(), act.data());
            for (int i = 0; i < P->numActions; i++) P->checkError = std::max(P->checkError, std::fabs(act[i] - want[i]));
        }
        if (P->checkError > 1e-3f) {
            char b[160];
            snprintf(b, sizeof(b), "network check failed (action error %.3g)", P->checkError);
            throw std::runtime_error(b);
        }
    } catch (const std::exception& e) {
        err = path + ": " + e.what();
        return nullptr;
    }
    return P;
}

}  // namespace policy
