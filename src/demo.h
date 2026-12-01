#pragma once
// Demonstrations: a robot's motion recorded while you drive it (gamepad, sensor board, keyboard, sliders or a
// policy), saved to recordings/<robot>_<date>.json and replayed in the editor. Phase 3 (learning from them) reads the
// same files from Python.
//
// File: {"format": 1, "robot": <robot file, relative to the project>, "robot_name", "floating", "dt": 0.02,
//        "joints": [names of the robot's hinge / slide joints], "frames": [{"t", "base": [x y z qw qx qy qz],
//        "q": [...], "qd": [...], "command": [3]}]}. Frames are taken every dt of simulated time while it runs.
#include <cstdint>
#include <string>
#include <vector>

struct App;

namespace demo {

struct Frame {
    double t = 0.0;
    float base[7] = {0, 0, 0, 1, 0, 0, 0};
    std::vector<float> q, qd;
    float command[3] = {0, 0, 0};
};

struct Recording {
    std::string path, robot, robotName;
    bool floating = true;
    double dt = 0.02;
    std::vector<std::string> joints;
    std::vector<Frame> frames;
    double duration() const { return frames.empty() ? 0.0 : frames.back().t - frames.front().t; }
};

bool save(const Recording& r, const std::string& path, std::string& err);
bool load(const std::string& path, Recording& r, std::string& err);

class Recorder {
public:
    // ---- recording (while simulating)
    bool start(App& app, uint32_t robotId, std::string& err);
    std::string stop(App& app);  // saves; returns the file ("" when nothing was recorded)
    bool recording() const { return recording_; }
    uint32_t robot() const { return robotId_; }
    double seconds() const { return rec_.duration(); }

    // ---- replay (in the editor: the robot follows the recording, looping)
    bool play(App& app, const std::string& path, uint32_t robotId, std::string& err);
    void stopPlay();
    bool playing() const { return playing_; }
    const std::string& playingPath() const { return playPath_; }
    double playTime() const { return playT_; }
    double playDuration() const { return play_.duration(); }

    // ---- files for a robot file (newest first)
    std::vector<std::string> files(const std::string& root, const std::string& robotFile) const;

    void update(App& app, float dt);  // once per frame
    std::string status;

private:
    bool recording_ = false, playing_ = false;
    uint32_t robotId_ = 0, playRobot_ = 0;
    Recording rec_, play_;
    double nextT_ = 0.0, t0_ = -1.0, playT_ = 0.0;
    std::string playPath_;
};

}  // namespace demo
