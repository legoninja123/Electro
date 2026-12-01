#pragma once
// Rigid body physics behind our own interface. The backend is MuJoCo (the robotics standard: joints, actuators,
// contacts), hidden in physics.cpp so it can be swapped for a GPU solver later without touching the app.
//
// Units and frames: metres, kilograms, seconds, Z up (same as Blender and the renderer).
#include <glm/glm.hpp>
#include <glm/gtc/quaternion.hpp>

#include <cstdint>
#include <unordered_map>
#include <memory>
#include <string>
#include <vector>

enum class ShapeType : uint32_t { Box, Sphere, Capsule, Cylinder, Gear };
enum class BodyType : uint32_t { Dynamic, Static, Kinematic };

const char* shapeName(ShapeType s);
const char* bodyTypeName(BodyType t);

// Spur gear with involute teeth. Every tooth is its own convex collision piece, so gears drive each other only
// through real tooth contacts (no hidden ratio constraint). The gear's axis is its local Z; tooth 0 points along
// local +X.
enum class GearAxle : uint32_t { Fixed, Free };  // Fixed: spins on a hinge at its editor pose. Free: loose rigid body
enum class GearMotor : uint32_t { Off, Speed, Torque };
struct GearParams {
    int teeth = 20;
    float module = 0.05f;         // tooth size (m): pitch diameter = module * teeth
    float thickness = 0.1f;       // face width (m)
    float pressureAngle = 20.0f;  // degrees
    float bore = 0.04f;           // radius of the shaft hole (m)
    float backlash = 0.05f;       // play between meshing teeth, as a fraction of the module
    GearAxle axle = GearAxle::Fixed;
    float axleFriction = 0.0f;    // N*m of dry friction in the bearing
    GearMotor motor = GearMotor::Off;
    float motorRpm = 30.0f;       // Speed: target speed (signed)
    float motorTorque = 20.0f;    // Torque: applied torque. Speed: the most torque the motor may use (N*m)
    // Placed in mesh with another gear: kept at the right distance and tooth phase while editing (dragging it
    // moves it around that gear). 0 = placed freely.
    uint32_t meshWith = 0;
    bool operator==(const GearParams&) const = default;
};
float gearPitchRadius(const GearParams& g);
float gearOuterRadius(const GearParams& g);
float gearRootRadius(const GearParams& g);
float gearSafeRpm(const GearParams& g, float timestep);  // above this, teeth may skip through each other
void gearClamp(GearParams& g);                           // keeps the parameters buildable
// True when the tips of one gear dig into the other's flank below its base circle (too few teeth on the small
// gear for the pair: real gears need an undercut root there; ours would jam).
bool gearsInterfere(const GearParams& a, const GearParams& b);

struct PhysicsObject {
    uint32_t id = 0;
    std::string name;
    ShapeType shape = ShapeType::Box;
    BodyType type = BodyType::Dynamic;
    // Box: half extents. Sphere: x = radius. Capsule / cylinder: x = radius, z = half length (along local Z).
    glm::vec3 size{0.5f};
    // Pose in the editor (the simulation starts from it and Reset returns to it).
    glm::vec3 position{0.0f};
    glm::quat rotation{1.0f, 0.0f, 0.0f, 0.0f};
    glm::vec3 initialVelocity{0.0f};

    float mass = 1.0f;          // kg (dynamic bodies)
    float friction = 0.8f;      // sliding friction coefficient
    float bounciness = 0.1f;    // 0 = dead, 1 = very bouncy
    float damping = 0.02f;      // velocity damping (air drag)
    bool collide = true;
    // Collisions (like Blender's rigid body Collisions panel). collisionGroups: the collision collections it is in
    // (bit i = collection i + 1); two things collide only when they share a collection, the floor and the scene
    // collide with all of them. contactStiffness: x Electro's default (higher sinks less into what it touches,
    // lower is cushioned). spinFriction / rollingFriction (m): resist turning in place and rolling (0 = none).
    uint32_t collisionGroups = 1;
    float contactStiffness = 1.0f;
    float spinFriction = 0.0f;
    float rollingFriction = 0.0f;

    GearParams gear;  // shape == Gear (size is then derived: outer radius, outer radius, half thickness)

    // Look
    glm::vec3 color{0.8f, 0.8f, 0.8f};
    float roughness = 0.45f;
    float metallic = 0.0f;
    bool hidden = false;  // editor: not drawn and not pickable (still simulated)
    std::string folder;   // editor: Outliner group ("" = none)
    bool operator==(const PhysicsObject&) const = default;
};

struct PhysicsSettings {
    glm::vec3 gravity{0.0f, 0.0f, -9.81f};
    float timestep = 0.002f;    // seconds per solver step
    float timeScale = 1.0f;     // slow motion / fast forward
    int iterations = 50;        // constraint solver iterations
    bool ground = true;         // infinite ground plane
    float groundHeight = 0.0f;
    bool showGround = true;      // drawn when the scene is empty
    float groundFriction = 1.0f;
    bool sceneCollision = true;  // the Blender / test scene meshes are static colliders
    // First-person walker used during Play.
    bool walker = true;
    float walkerHeight = 1.75f;
    float walkerRadius = 0.3f;
    float walkerMass = 70.0f;
    float walkSpeed = 3.0f;      // m/s (x2.2 with Shift)
    float jumpSpeed = 4.5f;      // m/s upwards
    float pushStrength = 1.0f;   // how hard the walker pushes objects (0..1)
    float dragStiffness = 15.0f; // mouse drag spring (natural frequency, 1/s)
    // Training: physics runs as fast as the CPU allows (not real time); the window is redrawn renderHz times a
    // second and every millisecond in between goes to physics.
    // Grasping (scenes with a fixed-base robot, e.g. an arm): MuJoCo's no-slip pass and a high friction impedance
    // ratio (held objects do not creep out of a grip), torsional friction and stiffer contacts on the robot's parts
    // (a pinched object does not spin or sink in). Legged robots are left as trained.
    bool gripAssist = true;
    int noslipIterations = 4;
    // Position servos move toward their command at a limited joint speed (x 2 rad/s on hinges, x 0.3 m/s on
    // slides) instead of jumping: a step command no longer throws the arm (and tears a held object out of the
    // grip). 0 = instant.
    float servoSpeed = 1.0f;
    // URDF <limit effort velocity>: the servos Electro adds give at most `effort` and move at most `velocity`.
    bool urdfLimits = true;
    // Sensors as a trained policy sees them: noise (x the noise it was trained with; 0 = exact) and delay (ms).
    float sensorNoise = 0.0f;
    float sensorDelayMs = 0.0f;
    // Collision shapes of imported URDF robots: 0 one convex hull per mesh, 1 fast, 2 balanced, 3 detailed
    // (optimized convex pieces that follow each part's shape, see convex_decomp.h).
    int collisionDetail = 2;
    bool sleep = true;            // bodies at rest stop costing solver time
    bool maxSpeed = false;
    float renderHz = 30.0f;
    // Recording: the full simulation state ~60 times a simulated second while simulating, for the timeline (scrub,
    // replay, continue from any moment). Kept for the last `recordSeconds` (oldest dropped first).
    bool record = true;
    float recordSeconds = 180.0f;
};

enum class SimState { Edit, Playing, Paused };

// A real servo's behaviour (sim-to-real; library in servo_library.h). Applied to position servos on hinge joints.
struct ServoPreset {
    std::string name;
    float torque = 0.0f;    // stall torque, N*m (0: no limit). The torque falls linearly to 0 at full speed.
    float speed = 0.0f;     // no-load speed, rad/s (0: the default servo speed)
    float deadband = 0.0f;  // rad: a new command closer than this to the last one is ignored
    float backlash = 0.0f;  // rad: free play in the gears (the joint moves this much with no resistance)
    float delay = 0.0f;     // s: from command to the servo reacting
    bool builtin = false;
    std::string note;
};

// ---- robots: MJCF / URDF files attached into the world (MuJoCo Menagerie, ROS URDFs...)
struct RobotDesc {
    uint32_t id = 0;
    std::string name, path;
    glm::vec3 position{0.0f};  // where the file's origin is placed
    float yaw = 0.0f;          // radians around Z
    std::unordered_map<std::string, float> initPose;   // joint -> starting value (hinge: rad, slide: m)
    std::unordered_map<std::string, float> ctrl;       // actuator -> control input (target / torque / speed)
    std::unordered_map<std::string, glm::vec2> gains;  // servo actuator -> (kp, kv) overrides
    bool transient = false;  // shown only (e.g. the training view): never saved with the physics scene
    // A trained policy (.policy file from tools/train/export_policy.py) drives the robot while simulating; "" = the
    // control panel does. command: what it is asked to do (forward, sideways m/s; turn rad/s, in the robot's frame).
    std::string policy;
    glm::vec3 command{0.0f};
    bool hidden = false;  // editor: not drawn and not pickable (still simulated)
    std::string folder;   // editor: Outliner group ("" = none)
    // Servo presets (ServoPreset names, "" = ideal): one for the whole robot, and per motor overrides.
    std::string servoPreset;
    std::unordered_map<std::string, std::string> jointServo;
    // While simulating: joints the Robots page holds at a value (rad / m). Joints with a position servo use its
    // command instead (ctrl); torque motors get a PD torque; joints without a motor are set directly. Not saved.
    std::unordered_map<std::string, float> jointTarget;
    // Collisions of all its parts: collision collections (as PhysicsObject; 1 = as the file says), contact stiffness
    // and friction (x the file's).
    uint32_t collisionGroups = 1;
    float contactStiffness = 1.0f;
    float frictionScale = 1.0f;
};
constexpr uint32_t kAllCollisionGroups = (1u << 20) - 1;  // (20 collections, as Blender)
enum class ActuatorKind { Motor, Position, Velocity, Other };
const char* actuatorKindName(ActuatorKind k);
struct RobotJoint {
    std::string name;
    int type = 0;  // 0 free, 1 ball, 2 slide, 3 hinge
    int qpos = -1, dof = -1;
    bool limited = false;
    float lo = 0.0f, hi = 0.0f;
};
struct RobotActuator {
    std::string name;
    ActuatorKind kind = ActuatorKind::Other;
    int index = -1;  // in the model
    int joint = -1;  // index into RobotInfo::joints (-1: tendon / site transmission)
    bool limited = false;
    float lo = -1.0f, hi = 1.0f;  // control range
    float kp = 0.0f, kv = 0.0f;   // servo gains (position: kp, kv; velocity: kv)
    bool forceLimited = false;    // the model caps its force (forcerange)
    float forceLo = 0.0f, forceHi = 0.0f;
    float gear = 1.0f;
    float urdfEffort = 0.0f, urdfVelocity = 0.0f;  // the URDF's <limit> for its joint (0: none)
    // The most force / torque it can give (0: no limit known): forcerange, else a torque motor's control range x gear.
    float maxForce() const;
};
struct RobotSensor {
    std::string name;
    int type = 0, adr = 0, dim = 0;
};
struct RobotInfo {
    uint32_t id = 0;
    int bodies = 0;
    float mass = 0.0f;
    std::vector<RobotJoint> joints;
    std::vector<RobotActuator> actuators;
    std::vector<RobotSensor> sensors;
};
// What a robot is, for training (profiles/*.json, read by tools/train/robot_profile.py): its base, its actuated
// joints in groups with how they are best driven, named parts (groups of collision shapes) and its default pose.
// PhysicsWorld::guessProfile makes one from the robot file; the Robot tab edits it; robot_profile.h saves it.
// Shapes: "<geom name>", or "<body>#<k>" for the k-th collision shape of a body (geoms without a name).
struct RobotProfile {
    bool floating = true;                 // moves freely (free joint on the base) or fixed to the world
    std::string baseBody;
    std::string keyframe;                 // default pose: a keyframe of the file ("": the joint values below)
    std::vector<std::pair<std::string, float>> poseJoints;
    struct Group {
        std::string name, control = "position";  // position, velocity, torque, gripper
        std::vector<std::string> joints;
    };
    struct Part {
        std::string name;
        std::vector<std::string> bodies, geoms, exclude;
        std::string bodiesPattern, geomsPattern;  // (hand-written regular expressions, kept as they are)
    };
    std::vector<Group> groups;
    std::vector<Part> parts;
    // From the file (not saved): what the editor offers.
    std::vector<std::string> keyframes, bodies, actuatedJoints;
};

namespace policy { struct Policy; }
// What a policy-driven robot saw and did at its last control step (debugging, Python/C++ parity tests).
struct PolicyProbe {
    double time = 0.0;
    int steps = 0;                    // control steps since the start
    float command[3] = {0, 0, 0};     // RobotDesc::command at that step
    std::vector<float> obs, action;   // network input (scaled) and output (before clipping)
    std::vector<float> last;          // the previous action (clipped), as last_action saw it
    std::vector<float> qpos, qvel;    // the base (position, quaternion / linear, angular velocity) then the policy's
                                      // observed joints (Policy::obsJoints), in its order
    struct Thing {
        std::string name;
        float pose[7] = {0, 0, 0, 1, 0, 0, 0};  // position, quaternion (w x y z)
    };
    std::vector<Thing> objects;       // the scene objects the policy was trained with
};
// A robot part to draw (its visual geoms: MuJoCo groups 0-2).
struct RobotVisual {
    uint32_t robotId = 0;
    int geom = -1;
    int kind = 0;  // 0 box, 1 sphere, 2 capsule, 3 cylinder, 4 ellipsoid, 5 mesh
    glm::vec3 size{0.0f};
    uint64_t meshKey = 0;
    glm::vec4 color{0.7f};
    float roughness = 0.5f, metallic = 0.0f;
    int texture = -1;            // MuJoCo 2D base-color texture (meshes with texture coordinates only), -1 = none
    uint64_t textureKey = 0;     // identifies it across model recompiles (file + texture name)
};

// ---- what the physics is doing (debug views, health warnings)
struct ContactInfo {
    glm::vec3 pos{0.0f}, normal{0.0f, 0.0f, 1.0f};  // normal: from A towards B
    float force = 0.0f;     // pressing force (N)
    float friction = 0.0f;  // sideways (friction) force (N)
    float depth = 0.0f;     // overlap (m)
    float slip = 0.0f;      // sliding speed at the contact (m/s)
    int geomA = -1, geomB = -1, bodyA = -1, bodyB = -1;
    uint32_t objectA = 0, objectB = 0, robotA = 0, robotB = 0;  // ours (0: floor / scene / other)
};
struct PhysicsIssue {
    enum Kind { Overlap, Slipping, JointLimit, ServoBlocked, ForceLimit, Unstable };
    Kind kind = Overlap;
    std::string text;     // in plain words
    uint32_t object = 0, robot = 0;  // what to select
};

struct RayHit {
    uint32_t objectId = 0;   // 0 = ground / nothing we own
    uint32_t robotId = 0;    // a robot part
    int body = -1;           // MuJoCo body that was hit
    int geom = -1;           // and geom
    bool ground = false;
    bool scene = false;      // static scene geometry
    float distance = 0.0f;
    glm::vec3 point{0.0f}, normal{0.0f, 0.0f, 1.0f};
};

class PhysicsWorld {
public:
    PhysicsWorld();
    ~PhysicsWorld();
    PhysicsWorld(const PhysicsWorld&) = delete;
    PhysicsWorld& operator=(const PhysicsWorld&) = delete;

    PhysicsSettings settings;

    // ---- objects (editing)
    uint32_t add(ShapeType shape, const glm::vec3& position);
    uint32_t duplicate(uint32_t id);
    void remove(uint32_t id);
    void clear();
    PhysicsObject* find(uint32_t id);
    // Adds a copy of an object under a new id (paste / duplicate); returns the id.
    uint32_t addObject(PhysicsObject o);
    // Undo / redo: the editable scene (objects and the robots that are saved, in their editor poses) and putting it
    // back exactly (ids included). Transient robots are left alone.
    void editorState(std::vector<PhysicsObject>& objects, std::vector<RobotDesc>& robots) const;
    void restoreEditorState(const std::vector<PhysicsObject>& objects, const std::vector<RobotDesc>& robots);
    // Editing: derived values (gear sizes, gears kept in mesh) updated now instead of with the next model build.
    void prepareEdits() { if (dirty_ && !simulating()) prepareGears(); }
    const std::vector<PhysicsObject>& objects() const { return objects_; }
    // Call after changing any object field or the settings. Applied live during the simulation
    // (the current motion is kept); poses edited while simulating apply on Reset.
    void changed() { dirty_ = true; }
    // Robot files are read again at the next rebuild (e.g. a ROS package was just located).
    void reloadRobotFiles() { robotFilesVersion_++, dirty_ = true; }

    // Static scene geometry as convex pieces (world-space points; each piece is replaced by its convex hull).
    void setSceneColliders(std::vector<std::vector<glm::vec3>> pieces);
    size_t sceneColliderCount() const { return scenePieces_ ? scenePieces_->size() : 0; }
    float compileMs() const { return compileMs_; }

    // ---- simulation
    void play();
    void pause();
    void reset();       // back to the editor poses
    void stepOnce();    // one rendered frame (1/60 s) while paused
    SimState state() const { return state_; }
    bool simulating() const { return state_ != SimState::Edit; }
    void update(float dt);  // advances the simulation by real time
    // The same on a worker thread, overlapping the renderer: nothing may touch the world between beginUpdate and
    // finishUpdate (the frame loop starts it right before recording the frame and waits right after).
    void beginUpdate(float dt);
    void finishUpdate();
    // Physics on its own thread at a fixed rate: it wakes about every millisecond and runs the fixed-size steps
    // real time asks for, whatever the frame rate. The frame holds the world while it edits / reads it
    // (lockFrame ... unlockFrame); the thread steps in between (while the frame renders).
    void startThread();
    void stopThread();
    bool threaded() const;
    void lockFrame();
    void unlockFrame();

    // ---- recording (timeline): while simulating; cleared by Play from the editor, Stop and model rebuilds
    size_t recordedFrames() const;
    double recordedTime(size_t i) const;
    long long cursor() const { return cursor_; }  // frame being shown after a seek (-1: live)
    bool seek(size_t i);        // pauses and shows that moment (the exact state)
    void live();                // back to the newest moment
    size_t recordingBytes() const;
    uint64_t recordedHash(size_t i) const;  // (tests: two runs / replays give the same states)
    double simTime() const;
    int stepsLastFrame() const { return stepsLastFrame_; }
    float stepMs() const { return stepMs_; }
    float stepsPerSecond() const { return stepsPerSec_; }   // solver steps per real second
    float realtimeFactor() const { return realtimeFactor_; } // simulated seconds per real second
    int contactCount() const;
    bool compiling() const;
    bool starting() const { return startPending_; }  // Play pressed, its model is still compiling  // a model is being compiled in the background
    void waitIdle();         // finishes any background compile now

    // ---- gears
    // Adds a gear in mesh with gear `id` (same module and plane), on the side `angle` (radians, in that gear's
    // frame). Returns its id (0 if `id` is not a gear).
    uint32_t addMeshingGear(uint32_t id, int teeth, float angle);
    float gearRpm(uint32_t id) const;      // current spin about the gear's own axis (0 while editing)
    float gearTorque(uint32_t id) const;   // torque its motor applies right now (N*m)

    // Current pose of an object (the editor pose while editing, the simulated pose otherwise).
    bool pose(uint32_t id, glm::vec3& pos, glm::quat& rot) const;
    glm::vec3 velocity(uint32_t id) const;

    // ---- queries
    bool raycast(const glm::vec3& origin, const glm::vec3& dir, float maxDist, RayHit& hit);

    // ---- mouse interaction during the simulation: a spring pulls the grabbed point to the target
    // (so the object pushes the others and is blocked by them). Kinematic bodies follow it directly.
    void beginGrab(uint32_t id, const glm::vec3& worldPoint);
    void grabTarget(const glm::vec3& worldTarget) { grabTarget_ = worldTarget; }
    void endGrab();
    bool grabbing() const { return grabId_ != 0; }
    uint32_t grabbedId() const { return grabId_; }
    glm::vec3 grabPoint() const;  // current world position of the grabbed point

    // ---- robots
    // MJCF (.xml) or URDF (fixed up for simulation, see urdf_fix.h). Loads and checks it right away: 0 + error if it
    // cannot be simulated; warnings: what was guessed (masses, motors) or dropped.
    uint32_t addRobot(const std::string& path, const glm::vec3& position, std::string* error = nullptr, std::string* warnings = nullptr);
    void removeRobot(uint32_t id);
    // A robot already loaded once (paste / duplicate): its description under a new id, no file check. Returns the id.
    uint32_t addRobotCopy(RobotDesc rd);
    RobotDesc* findRobot(uint32_t id);
    const std::vector<RobotDesc>& robots() const { return robots_; }
    const RobotInfo* robotInfo(uint32_t id) const;  // from the current model (null until it is compiled)
    float jointPosition(const RobotJoint& j) const;
    float jointVelocity(const RobotJoint& j) const;
    float actuatorForce(int index) const;
    int sensorValues(const RobotSensor& s, float* out, int maxCount) const;
    void resetRobotPose(uint32_t id);  // back to the starting pose while simulating
    // Poses a robot from outside (editor only, no simulation): its first root body's world pose and joint values
    // (index into RobotInfo::joints -> value). False until the robot is in the compiled model.
    bool setRobotPose(uint32_t id, const glm::vec3& rootPos, const glm::quat& rootRot, const std::vector<std::pair<int, float>>& joints);
    // Trained policy driving a robot ("" removes it). Loads and checks the file; sets the robot's starting pose to the
    // policy's (keyframe joints, standing on its position).
    bool setRobotPolicy(uint32_t id, const std::string& path, std::string* error = nullptr);
    std::shared_ptr<const policy::Policy> robotPolicy(uint32_t id) const;  // null: none or it failed
    std::string robotPolicyError(uint32_t id) const;
    bool robotPolicyProbe(uint32_t id, PolicyProbe& out) const;
    // World pose and body-frame velocity (linear, angular) of a free-floating robot's root body, now.
    bool robotBase(uint32_t id, glm::vec3& pos, glm::quat& rot, glm::vec3* linVel = nullptr, glm::vec3* angVel = nullptr) const;
    // Grab a robot part (body from a RayHit) during the simulation.
    void beginGrabBody(int body, const glm::vec3& worldPoint);
    // Rendering of robot parts: the list changes when the model is recompiled (modelGeneration()).
    uint64_t modelGeneration() const { return generation_; }
    const std::vector<RobotVisual>& robotVisuals() const { return robotVisuals_; }
    bool geomPose(int geom, glm::mat4& m) const;
    // ---- contacts and health (while simulating; between frames)
    void contacts(std::vector<ContactInfo>& out) const;
    void health(std::vector<PhysicsIssue>& out) const;
    std::string geomLabel(int geom) const;               // "Box.003", "Braccio: gripper_movable", "the floor", "the scene"
    bool jointLimitActive(const RobotJoint& j) const;    // the joint is pressed against its limit right now
    // ---- sim-to-real
    void setServoPresets(std::vector<ServoPreset> presets) { servoPresets_ = std::move(presets); }
    const ServoPreset* servoPresetFor(const RobotDesc& rd, const RobotActuator& a) const;  // null: ideal
    // The robot file as Electro simulates it (its fixes, servos and collision pieces; Electro's floor, time step,
    // solver and contact settings) written as MJCF for the trainer: the same physics in both.
    bool exportRobotModel(const std::string& robotPath, const std::string& outPath, std::string& err) const;
    // ---- training profiles (RobotProfile)
    // A profile guessed from the robot file (loaded and compiled on its own, at its default pose): base, joint groups
    // (wheels, gripper, legs: the branches reaching the ground, arm / upper body), feet (each leg's lowest shapes),
    // hand, default pose.
    bool guessProfile(const std::string& robotPath, RobotProfile& out, std::string& err) const;
    // A robot's collision shape in profile terms: "<geom name>" or "<body>#<k>" ("" if not a robot's collision shape)
    // and its body's name.
    std::string shapeRef(int geom, std::string* body = nullptr) const;
    // The geoms of a robot (in the current model) that a profile part names (its bodies' and its shapes').
    void profileShapes(uint32_t robotId, const RobotProfile::Part& part, std::vector<int>& geoms) const;
    // The collision shape under a ray on a robot: the hit shape, or when the ray hits a visual part, the collision
    // shape of that body nearest to the hit point. -1: none.
    int pickShape(const glm::vec3& origin, const glm::vec3& dir, uint32_t robotId);
    // Collision shapes (debug view): the geoms that collide (not the ground plane or the walker), and one geom's
    // outline as line segments (pairs of points) in its own frame (place it with geomPose). Meshes: the convex hull
    // MuJoCo collides with, only its sharp edges.
    struct CollisionGeom {
        int geom = -1;
        bool mesh = false;
    };
    void collisionGeoms(std::vector<CollisionGeom>& out) const;
    bool geomWire(int geom, std::vector<glm::vec3>& segments) const;
    bool geomMesh(int geom, std::vector<float>& positions, std::vector<float>& normals, std::vector<float>* uvs = nullptr) const;
    // Pixels of a MuJoCo texture as RGBA8 (rows top to bottom); false if it is not a 2D texture.
    bool textureRGBA(int texture, int& width, int& height, std::vector<uint8_t>& rgba) const;

    // ---- first-person walker (exists while simulating with settings.walker)
    bool walkerActive() const;
    void spawnWalker(const glm::vec3& feet);
    // move: desired horizontal direction in world XY (length <= 1); run: x2.2 speed.
    void walkerInput(const glm::vec2& move, bool run, bool jump);
    glm::vec3 walkerEye() const;
    glm::vec3 walkerFeet() const;
    bool walkerGrounded() const { return walkerGrounded_; }

    // Objects (editor poses) and settings as a small text file.
    bool save(const std::string& path) const;
    bool load(const std::string& path);

    const std::string& error() const { return error_; }
    std::string modelXml() const;  // the MJCF the backend runs (debugging / export)
    std::string backendName() const;

private:
    struct Impl;
    Impl* impl_;
    std::vector<PhysicsObject> objects_;
    mutable std::unordered_map<uint32_t, size_t> index_;  // id -> position in objects_ (rebuilt when stale)
    mutable bool indexDirty_ = true;
    const PhysicsObject* lookup(uint32_t id) const;
    void solveGearMeshes();  // editor: gears placed in mesh follow their partner
    void prepareGears();     // clamps gear parameters, derives their size, solves the meshing (editor)
    std::string gearXml(const PhysicsObject& o, std::string& assets, std::string& actuators) const;
    bool patchGear(const PhysicsObject& o, const void* map);
    uint32_t nextId_ = 1;
    bool dirty_ = true;
    SimState state_ = SimState::Edit;
    double accumulator_ = 0.0;
    int stepsLastFrame_ = 0;
    float stepMs_ = 0.0f;
    float stepsPerSec_ = 0.0f, realtimeFactor_ = 0.0f;
    double statReal_ = 0.0, statSim_ = 0.0;
    long long statSteps_ = 0;
    std::string error_;
    std::shared_ptr<const std::vector<std::vector<glm::vec3>>> scenePieces_;
    float compileMs_ = 0.0f;

    uint32_t grabId_ = 0;
    glm::vec3 grabLocal_{0.0f};
    glm::vec3 grabTarget_{0.0f};

    bool walkerWanted_ = false;
    bool walkerFresh_ = false;  // just (re)spawned: do not carry the old walker motion over
    glm::vec3 walkerSpawn_{0.0f};
    glm::vec2 walkMove_{0.0f};
    bool walkRun_ = false, walkJump_ = false;
    bool walkerGrounded_ = false;
    float jumpCooldown_ = 0.0f;

    uint64_t sceneVersion_ = 1;
    uint64_t robotFilesVersion_ = 0;
    long long cursor_ = -1;
    void recordFrame();       // after a step: keeps a frame every ~1/60 s of simulated time
    void truncateAtCursor();  // Play after a seek: the recording continues from the shown moment
    bool startPending_ = false;  // Play pressed, waiting for its model
    void requestCompile(bool fresh);  // background compile; fresh = start from the editor poses
    bool pollCompile(bool wait);      // swaps in a finished model; true if one was handled
    void applyModel(void* result);
    uint64_t structureKey(bool withWalker) const;
    bool patchModel();  // applies parameter / editor pose edits in place (no recompile); false if structural  // (re)compiles the model; keepState carries the motion over
    void ensureModel();
    void applyControls();
    void stepPhysics();
    std::string buildXml(bool withWalker) const;
    std::vector<RobotDesc> robots_;
    std::vector<ServoPreset> servoPresets_;
    uint32_t nextRobotId_ = 1;
    uint64_t generation_ = 0;
    std::vector<RobotVisual> robotVisuals_;
    int grabBody_ = -1;  // robot part being grabbed (grabId_ == kGrabRobot)
    std::string grabBodyName_;
    void mapRobots();
    void applyRobotParams(bool poses);
    void bindPolicy(void* robotRt, const RobotDesc& rd);  // (Impl::RobotRt)
    void runPolicy(void* robotRt, const RobotDesc& rd);
    static constexpr uint32_t kGrabRobot = 0xFFFFFFFFu;
};

// Render mesh of a primitive in its local frame (unindexed triangle corners: 3 floats each), smooth normals.
void buildPrimitiveMesh(ShapeType shape, const glm::vec3& size, std::vector<float>& positions, std::vector<float>& normals);
// Render mesh of a gear (axis Z, centred on the origin) and the convex outline of one tooth (tooth 0, pointing
// along +X; points in the XY plane, from slightly inside the root circle to the tip).
void buildGearMesh(const GearParams& g, std::vector<float>& positions, std::vector<float>& normals);
void gearToothOutline(const GearParams& g, std::vector<glm::vec2>& outline);

// Simplified static collision geometry of a render mesh (mesh space), built on the mesh worker threads.
// The mesh is split into its connected parts; convex (or lumpy but solid) parts become one convex hull each,
// the others a set of thin triangle prisms.
struct CollisionPart {
    std::vector<glm::vec3> verts;
    std::vector<uint32_t> tris;
    bool convex = false;
    bool flat = false;        // convex but (nearly) planar: extruded along flatNormal
    glm::vec3 flatNormal{0.0f, 0.0f, 1.0f};
    float diag = 0.0f;        // bounding box diagonal
    // Concave parts: groups of neighbouring, nearly coplanar triangles (vertex indices + average normal).
    // Each becomes one slab (hull of the patch and its copy pushed back along the normal).
    std::vector<std::vector<uint32_t>> patches;
    std::vector<glm::vec3> patchNormals;
};
struct CollisionShape {
    std::vector<CollisionPart> parts;
    float diag = 0.0f;
};
void buildCollisionShape(const std::vector<float>& cornerPositions, CollisionShape& out);
