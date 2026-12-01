#pragma once
// A trained robot policy (the actor network from training) loaded from a .policy file written by
// tools/train/export_policy.py. It holds everything needed to drive the robot the way it was trained: its action
// groups (which joints, driven how: position servos, speed servos or torques, with their gains and force limits),
// its observations (which senses, in order, with their scales), its command (speeds to follow or a point to reach),
// the objects of the scene it was trained in, the control rate and the network.
// The physics world builds the observations and applies the actions (physics.cpp); this part has no MuJoCo.
// Files of format 1 (the first Go2 walk exports: one position group, a velocity command) load as format 2.
#include <memory>
#include <string>
#include <vector>

namespace policy {

enum class Obs { BaseAngVel, BaseLinVel, ProjectedGravity, Command, JointPos, JointVel, LastAction, BaseHeight, BodyPosition,
                 ObjectPosition };
enum class Act { Position, Velocity, Torque };
enum class Cmd { None, Velocity, Target };

struct Policy {
    std::string path, task, robot, checkpoint;  // robot: file relative to the project folder
    bool floating = true;                       // free-moving base (else fixed to the world, e.g. an arm)
    std::vector<std::string> joints;            // every action group's joints, in action order
    std::vector<float> defaultPos;              // their starting pose
    struct Group {
        Act type = Act::Position;
        int start = 0, size = 0;                // its slice of the action vector
        std::vector<std::string> joints;
        std::vector<float> offset, torqueLimit; // per joint: target offset (position), force limit
        float scale = 1, clip = 100, kp = 0, kd = 0, kv = 0;
    };
    std::vector<Group> groups;
    std::vector<std::pair<std::string, float>> idle;  // motors no group drives (by joint): the control training gave them
    std::vector<std::string> obsJoints;         // joint_pos / joint_vel: every actuated joint of training
    std::vector<float> obsDefault;
    Cmd command = Cmd::None;
    float velX[2] = {0, 0}, velY[2] = {0, 0}, yawRate[2] = {0, 0}, minSpeed = 0.1f;  // velocity command ranges
    float targetX[2] = {0, 0}, targetY[2] = {0, 0}, targetZ[2] = {0, 0};             // target point ranges (base frame)
    std::string targetBody;                     // what should reach the target (shown, and in the probe)
    struct Object {
        std::string name, shape;                // box, sphere, cylinder, capsule
        float halfSize[3] = {0.1f, 0.1f, 0.1f};
        float pos[3] = {0, 0, 0};               // centre, relative to where the robot starts
        float yawDeg = 0, mass = 1, friction = 1;
        float color[3] = {0.85f, 0.55f, 0.25f};
        bool fixed = true;
    };
    std::vector<Object> objects;                // the scene it was trained in (at the curriculum's level)
    float controlDt = 0.02f, physicsDt = 0.004f, baseHeight = 0.3f;
    struct Term {
        Obs kind;
        int size;
        float noise = -1.0f;  // the uniform noise it was trained with (physical units; -1: not in the file)
        std::string name;     // body (body_position) or object (object_position)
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
