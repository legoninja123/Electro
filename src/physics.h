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

enum class ShapeType : uint32_t { Box, Sphere, Capsule, Cylinder };
enum class BodyType : uint32_t { Dynamic, Static, Kinematic };

const char* shapeName(ShapeType s);
const char* bodyTypeName(BodyType t);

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

    // Look
    glm::vec3 color{0.8f, 0.8f, 0.8f};
    float roughness = 0.45f;
    float metallic = 0.0f;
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
    bool sleep = true;            // bodies at rest stop costing solver time
    bool maxSpeed = false;
    float renderHz = 30.0f;
};

enum class SimState { Edit, Playing, Paused };

struct RayHit {
    uint32_t objectId = 0;   // 0 = ground / nothing we own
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
    const std::vector<PhysicsObject>& objects() const { return objects_; }
    // Call after changing any object field or the settings. Applied live during the simulation
    // (the current motion is kept); poses edited while simulating apply on Reset.
    void changed() { dirty_ = true; }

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
    double simTime() const;
    int stepsLastFrame() const { return stepsLastFrame_; }
    float stepMs() const { return stepMs_; }
    float stepsPerSecond() const { return stepsPerSec_; }   // solver steps per real second
    float realtimeFactor() const { return realtimeFactor_; } // simulated seconds per real second
    int contactCount() const;
    bool compiling() const;
    bool starting() const { return startPending_; }  // Play pressed, its model is still compiling  // a model is being compiled in the background
    void waitIdle();         // finishes any background compile now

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
};

// Render mesh of a primitive in its local frame (unindexed triangle corners: 3 floats each), smooth normals.
void buildPrimitiveMesh(ShapeType shape, const glm::vec3& size, std::vector<float>& positions, std::vector<float>& normals);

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
