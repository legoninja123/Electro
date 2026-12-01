#pragma once
// Robot training from inside Blender RT: edits task files (tasks/*.json), runs the Python trainer
// (tools/train/train.py in the project's .venv) as a background process, receives its live stats and robot poses
// over a local TCP link (protocol in tools/train/stream.py) and shows a few of the training robots in the scene.
#include <glm/glm.hpp>
#include <glm/gtc/quaternion.hpp>
#include <nlohmann/json_fwd.hpp>

#include <cstdint>
#include <deque>
#include <map>
#include <string>
#include <vector>

struct App;

namespace train {

// The editable part of a task file (the rest of the file is kept as it is).
struct TaskSettings {
    std::string name, description, robot;
    float physicsDt = 0.004f, controlDt = 0.02f, kp = 35.0f, kd = 0.5f, actionScale = 0.25f;
    float velX[2] = {-0.6f, 1.0f}, velY[2] = {-0.4f, 0.4f}, yawRate[2] = {-1.0f, 1.0f};
    float zeroProb = 0.1f, resampleS = 10.0f;
    std::vector<std::pair<std::string, float>> rewardWeights;
    float episodeS = 20.0f, maxTiltDeg = 70.0f, minBaseHeight = 0.12f;
    float friction[2] = {0.4f, 1.25f}, addedMass[2] = {-1.0f, 2.0f}, pushInterval[2] = {5.0f, 8.0f}, pushSpeed = 0.5f;
    bool pushes = true;
    // Format 2 (building blocks, tools/train/task_format.py): which of the blocks edited here the task has (the
    // others' settings are hidden), and a one-line summary of all its blocks. Format 1 files have them all.
    int format = 1;
    bool hasVelocity = true, hasJointAction = true, hasTilt = true, hasFriction = true, hasMass = true;
    std::string blocks;
    int learningEnvs = 0;  // the task's learning.envs (0: none)
};

// One iteration's numbers from the trainer.
struct Stat {
    int it = 0;
    double steps = 0, sps = 0, elapsed = 0;
    float reward = 0, eplen = 0, speedErr = 0, turnErr = 0, falls = 0;
    float success = -1.0f;  // share of episodes ended by success (-1: the task has no success condition)
    bool hasEpisodes = false;
};

struct Run {
    std::string dir, label;                  // folder; "task  date time"
    std::vector<std::string> checkpoints;    // model_<it>.pt, by iteration
    std::string latest;                      // newest checkpoint path
    int latestIt = -1;
    bool hasClip = false;
    std::string clip;
    std::string policy;  // exported policy of the latest checkpoint (model_<it>.policy), "" if not exported yet
    std::string robot;   // the task's robot file (absolute)
    std::string task;    // the task's name (tasks/<task>.json is what Continue trains further)
    std::string evaluation;  // the last Evaluate's results in one line ("" = not evaluated yet)
};

enum class State { Idle, Starting, Training, Stopping, Finished, Failed };

class Training {
public:
    Training();
    ~Training();
    Training(const Training&) = delete;
    Training& operator=(const Training&) = delete;

    std::string root;  // project folder (tasks/, runs/, tools/, .venv/)

    // ---- tasks
    std::vector<std::string> taskFiles;  // file names in tasks/
    int taskIndex = -1;
    TaskSettings task;
    bool taskDirty = false;
    void scanTasks();
    bool loadTask(int index, std::string& err);
    bool saveTask(const std::string& fileName, std::string& err);  // writes tasks/<fileName> (name = its stem)
    std::string taskPath() const;

    // ---- task editor (format-2 tasks): the task file as JSON, the building-block catalogue, checks
    // The editor changes doc() and calls markEdited(); Save / Start write it. The catalogue (every block with its
    // settings, tools/train/catalog.py) is read once per task in the background; a check builds the edited task for
    // two robots the same way (also in the background, a moment after the last edit) and gives the names its
    // settings can refer to (parts, groups, bodies, objects, commands...).
    nlohmann::ordered_json& doc();
    void markEdited(bool check = true);
    const nlohmann::ordered_json& catalog() const;  // null until ready
    const nlohmann::ordered_json& checkResult() const;  // {"ok", "error" | "names", "sizes"}; null before the first
    bool checkRunning() const;
    void requestCheck(double delayS = 0.0);
    // A new format-2 task: blank (templateFile empty) or a copy of a task file with its robot replaced.
    bool newTask(const std::string& fileName, const std::string& robot, const std::string& templateFile, std::string& err);
    // While training: a reward's weight from now on (the trainer applies it at once; the run's task.json keeps the
    // last value). False when there is no live link.
    bool sendWeight(const std::string& key, float weight);

    // ---- run settings
    int envs = 1024;
    std::string resumeFrom;  // a checkpoint to continue from ("" = a new run); its curriculum level carries over
    float minutes = 10.0f;  // 0 = until Stop
    int viewRobots = 6;
    bool viewInPlace = true;  // keep viewed robots on their spot (treadmill) instead of walking off
    // The live view's speed. Training steps every robot at once, so each moves slower than real time (viewSpeed()
    // tells how much) and pauses while the network updates. 0 smooth: an even slow motion, a little behind, that
    // bridges the pauses; 1 real speed: the last seconds of motion replayed at real time, again and again.
    int viewMode = 0;
    float viewSpeed() const { return (float)prodRate_; }  // simulated seconds per second each shown robot advances
    float viewLag() const { return view_.empty() ? 0.0f : (float)(view_[0].simT - playT_); }  // shown behind newest (s)
    bool lowViewportRate = true;  // redraw at viewportFps while training (CPU cores go to the trainer)
    int viewportFps = 60;
    // CPU cores the trainer steps robots on: 0 all (fastest), 1 all but one (default: Windows and Electro keep one),
    // 2 half (coolest, for a PC that overheats or crashes under full load). The trainer also runs at below-normal
    // priority.
    int cpuUse = 1;
    int trainingThreads() const;
    bool engineModel = true;      // train on the model exactly as Electro simulates it (PhysicsWorld::exportRobotModel)

    // ---- training run
    bool start(App& app, std::string& err);
    void stop();  // asks the trainer to save and stop
    void update(App& app);  // once per frame: process, link, live view
    void shutdown(App* app);  // stops processes (app exit)
    State state() const { return state_; }
    bool busy() const { return state_ == State::Starting || state_ == State::Training || state_ == State::Stopping; }
    const std::string& statusText() const { return status_; }
    const std::vector<Stat>& stats() const { return stats_; }
    const std::map<std::string, float>& terms() const { return terms_; }
    const std::map<std::string, float>& curriculum() const { return curriculum_; }  // its settings' current values
    const std::deque<std::string>& logTail() const { return logTail_; }
    const std::string& runDir() const { return runDir_; }
    int viewCount() const { return (int)view_.size(); }
    void removeViewRobots(App& app);

    // ---- runs and tools
    std::vector<Run> runs;
    void scanRuns();
    bool renderClip(const std::string& checkpoint, std::string& err);
    // Evaluate: the run's latest checkpoint on 64 robots for 30 s (tools/train/evaluate.py, in the background):
    // success / failure / time-out shares and the commands' errors, kept in the run's evaluation.json.
    bool evaluate(const Run& run, std::string& err);
    bool evalBusy() const;
    std::string evalStatus;
    // Continue: trains the run's task further from its latest checkpoint (its curriculum level too), with the task
    // file as it is now (tuned settings apply).
    bool continueRun(App& app, const Run& run, std::string& err);
    bool clipBusy() const;
    std::string clipStatus;
    void openPath(const std::string& path);  // file or folder with the shell
    void openTensorBoard();  // starts it if needed, opens the browser once it listens (BRT_NO_BROWSER: not)
    bool tbReady = false;
    // Trained policies in the scene: a robot driven by the run's latest checkpoint (exported to .policy first if
    // needed, in the background). driveInScene adds the run's robot where the camera looks, selects it and plays.
    bool usePolicy(App& app, const Run& run, uint32_t robotId, std::string& err);
    uint32_t driveInScene(App& app, const Run& run, std::string& err);
    bool exportBusy() const;
    std::string policyStatus;

private:
    struct Impl;
    Impl* impl_;
    State state_ = State::Idle;
    std::string status_, runDir_;
    std::vector<Stat> stats_;
    std::map<std::string, float> terms_, curriculum_;
    std::deque<std::string> logTail_;
    struct ViewRobot {
        uint32_t robotId = 0;
        glm::vec3 cell{0.0f};
        std::deque<std::pair<double, std::vector<float>>> samples;  // (simulated time, streamed qpos), the last 40 s
        double simT = 0.0;                                           // simulated time of the newest
        std::vector<std::pair<int, int>> jointMap;  // (RobotInfo joint index, qpos address in the stream)
        bool mapped = false;
    };
    std::vector<ViewRobot> view_;
    std::vector<std::pair<std::string, int>> streamJoints_;  // (name, qpos address) of the hinge / slide joints
    int streamFreeAdr_ = -1;
    std::string streamRobot_;
    glm::vec3 viewOrigin_{0.0f};
    double streamDt_ = 0.02;          // control step of the streamed robots (HELLO)
    double playT_ = -1.0;             // simulated time shown now
    double lastDrive_ = 0.0;          // wall time of the last driveViewRobots
    double prodRate_ = 0.0, rateWall0_ = 0.0, rateSim0_ = 0.0;  // how fast the stream advances (measured)
    void handleLine(App& app, const std::string& line);
    void createViewRobots(App& app, int count, const std::string& robotPath);
    void driveViewRobots(App& app);
};

}  // namespace train
