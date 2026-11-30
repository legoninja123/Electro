#pragma once
// A trained robot policy (the actor network from training) loaded from a .policy file written by
// tools/train/export_policy.py. It holds everything needed to drive the robot the way it was trained: the joint
// order, keyframe pose, PD gains, torque limits, action scale, control rate, the observation layout and the network.
// The physics world builds the observations and applies the actions (physics.cpp); this part has no MuJoCo.
#include <memory>
#include <string>
#include <vector>

namespace policy {

enum class Obs { BaseAngVel, BaseLinVel, ProjectedGravity, Command, JointPos, JointVel, LastAction };

struct Policy {
    std::string path, task, robot, checkpoint;  // robot: file relative to the project folder
    std::vector<std::string> joints;            // in action order
    std::vector<float> defaultPos, torqueLimit;
    float kp = 0, kd = 0, actionScale = 1, actionClip = 100, controlDt = 0.02f, physicsDt = 0.004f, baseHeight = 0.3f;
    float velX[2] = {0, 0}, velY[2] = {0, 0}, yawRate[2] = {0, 0};  // command ranges seen in training
    struct Term {
        Obs kind;
        int size;
        float noise = -1.0f;  // the uniform noise it was trained with (physical units; -1: not in the file)
    };
    std::vector<Term> obs;
    std::vector<float> obsScale, obsMean, obsDen;  // network input = (value * scale - mean) / den
    struct Layer {
        int in = 0, out = 0;
        int act = 0;  // after the layer: 0 none (last layer), 1 ELU, 2 ReLU, 3 tanh
        std::vector<float> w, b;  // w: out x in, row major
    };
    std::vector<Layer> layers;
    int numObs = 0, numActions = 0;
    float checkError = 0;  // largest action difference against the samples stored by the exporter

    // obs: numObs values (already scaled), action: numActions values (before clipping).
    void run(const float* obs, float* action) const;
};

std::shared_ptr<const Policy> load(const std::string& path, std::string& err);

}  // namespace policy
