#pragma once
#include "bridge.h"
#include "camera.h"
#include "editor.h"
#include "physics.h"
#include "renderer.h"
#include "scene.h"
#include "textures.h"
#include "training.h"
#include "hardware.h"
#include "demo.h"
#include "transform_gizmo.h"
#include "vk_context.h"

#include <glm/glm.hpp>

#include <string>
#include <unordered_map>
#include <vector>

struct GLFWwindow;

struct Options {
    bool validation = false;
    bool testScene = true;
    int grid = 24;
    int subdiv = 6;
    int width = 1600, height = 900;
    uint16_t port = 52790;
    std::string capture;
    int captureFrames = 90;
    bool waitBridge = false;
    bool taa = true;
    bool ui = true;
    bool maximized = false;
    std::string view;  // "yaw,pitch,distance" in degrees/meters (test captures)
    std::string pivot;  // "x,y,z": orbit pivot for test captures (default 0,0,1)
    int trainTest = 0;  // test: start a small training run, capture after this many training iterations
    bool toolsTest = false;
    std::string editorTest;
    // --train-task <file> [--train-minutes N] [--train-resume <checkpoint>]: the Training tab's Start on that task
    // (Electro's physics, its settings), then quit when the run finishes (unattended training through Electro).
    std::string trainTask, trainResume;
    float trainMinutes = 10.0f;
    std::string evalRun;  // --eval-run <part of a run folder>: the Training tab's Evaluate on that run, then quit
    int trainCpu = 1;     // --train-cpu 0/1/2: the Training tab's CPU use for --train-task
    bool demoTest = false;  // --demo-test: with --robot, --policy, --phys-script drive, --phys-play: record 6 s, replay  // test: the Training tab's task editor on this task file (see main.cpp)
    bool hwTest = false;      // test: hardware input (simulated device) mapped onto the first robot  // test: Training tab's Render clip + TensorBoard (no windows opened)
    std::string driveRun;  // test: Training::driveInScene with the newest run whose folder contains this ("-": any)
    std::string policy;  // tests: .policy file for the first --robot ("drive" script: a command sequence)
    int debugMode = 0;
    std::vector<std::string> sets;
    float spin = 0.0f;  // degrees per frame (tests)
    int physDemo = 0;   // tests: rows of the box pyramid to add
    int physPlay = 0;   // tests: start the simulation after this many frames
    std::string physScript;
    bool ultra = false;  // start in ultra performance mode
    bool cheapRender = false;  // only its rendering part
    int physStress = 0;
    std::vector<std::string> robots;  // tests: robot files to load
    bool physNoSleep = false;  // tests: number of small boxes to drop  // tests: "walk" / "grab" scripted interaction
    VkPresentModeKHR present = VK_PRESENT_MODE_MAILBOX_KHR;
};

enum class NavMode { None, Orbit, Pan, Zoom };

struct PhysDrag {
    bool active = false;
    bool sim = false;       // spring grab during the simulation (else: moving the editor pose)
    bool vertical = false;  // editor: move up / down (Ctrl) instead of sliding on the floor
    uint32_t id = 0;
    uint32_t robot = 0;     // dragging a robot (editor: its placement; simulation: one of its parts)
    glm::vec3 planePoint{0.0f}, offset{0.0f};
    glm::vec3 startPos{0.0f};  // editor: where the dragged item started (the rest of the selection follows)
};

struct App {
    Options opt;
    GLFWwindow* window = nullptr;
    VkContext ctx;
    Scene scene;
    TextureManager textures;
    Renderer renderer;
    Bridge bridge;

    OrbitCamera camera;
    RenderSettings settings;

    // Standalone sun / world (used when Blender isn't driving the lighting)
    float sunAzimuth = 35.0f;    // degrees
    float sunElevation = 38.0f;  // degrees
    glm::vec3 sunColor{1.0f, 0.96f, 0.9f};
    std::vector<LocalLight> emitterLights;  // emissive surfaces from Blender, as rectangle lights
    std::vector<uint32_t> emitterMeshIds;   // their meshes (emission removed from the GI while converted)
    float sunAngleDeg = 0.526f;  // apparent size of the sun (soft shadows), like Blender's Sun "Angle"
    float sunStrength = 3.2f;
    glm::vec3 worldColor{0.05f, 0.05f, 0.05f};

    // Blender state
    bool useBlenderLighting = true;
    bool blenderHasLighting = false;
    LightingInput blenderLighting;
    bool followBlender = true;
    bool hasBlenderCamera = false;
    glm::mat4 blenderView{1.0f};
    float blenderFov = 0.75f, blenderNear = 0.01f;
    bool blenderOrtho = false;
    glm::vec3 blenderPivot{0.0f};
    float blenderDistance = 10.0f;
    bool bridgeHasScene = false;
    bool blenderHasDof = false;
    float blenderDof[4] = {10.0f, 2.8f, 50.0f, 36.0f};  // focus distance, f-stop, lens mm, sensor mm
    bool blenderHasView = false;
    uint32_t blenderViewTransform = 0, blenderLook = 0;
    float blenderExposure = 0.0f;
    uint32_t addonProtocol = 0;  // 0 = add-on too old to announce itself

    // Physics
    PhysicsWorld physics;
    bool perfMode = false;  // ultra performance rendering (see performanceSettings)
    uint32_t selectedBody = 0;
    uint32_t selectedRobot = 0;
    uint64_t physRobotGen = ~0ull;
    PhysDrag physDrag;
    editor::State editor;   // undo / redo, multi-selection, clipboard, snapping
    tgizmo::State xgizmo;  // move / rotate gizmo (editor)
    train::Training training;  // robot training runs (Training tab)
    hw::Link hardware;          // microcontroller over a serial port -> named channels -> robot joints (Hardware tab)
    demo::Recorder demos;       // demonstrations: a robot's motion recorded while driving it, replayed (Robot tab)
    // Policy-driven robots: WASD drives the selected one while simulating, the camera can follow it.
    bool policyDrive = true, policyFollow = true;
    uint32_t followRobot = 0;
    glm::vec3 followLast{0.0f};
    bool physLmbWasDown = false, physLooking = false;
    std::unordered_map<uint64_t, uint32_t> physShapeMeshes;  // shape + size -> shared mesh id
    std::unordered_map<uint64_t, uint32_t> physTextures;     // robot texture (file + name) -> texture id (kept)
    uint32_t physNextMesh = 0;
    bool physGroundMesh = false;
    uint64_t physSceneEpoch = ~0ull;
    std::vector<InstanceDesc> physLastInstances;
    bool physCameraSaved = false, physSavedFollow = false;
    OrbitCamera physSavedCamera;
    uint64_t physColSeen = 0, physColApplied = 0;  // scene collision version seen / turned into colliders
    double physColTime = 0.0;
    bool physColEnabled = false;

    // Input
    NavMode nav = NavMode::None;
    double lastX = 0.0, lastY = 0.0;
    float scrollAccum = 0.0f;
    float flyRamp = 0.0f;  // arrow-key flight: 0..1 while the keys are held (smooth start)
    bool emulate3Button = false;
    bool emulateNumpad = false;
    // Robot tab > Training profile > Pick in the viewport: clicks on that robot pick a collision shape (geom, read
    // and cleared by the tab; wholeBody: Shift+click) instead of selecting.
    struct ProfilePick {
        uint32_t robot = 0;
        bool active = false;
        int geom = -1;
        bool wholeBody = false;
    } profilePick;
    float zoomSpeed = 1.0f;          // Preferences > Navigation
    bool invertZoom = false;
    std::string screenshotDir;       // Preferences > File Paths ("" = Pictures\Electro)

    // UI
    bool showUi = true;
    bool showProperties = true;
    bool showOutliner = true;
    bool resetLayout = false;  // View > Reset layout: dock the panels back where they start
    // Scene files (.electro: objects, robots, world settings). Dirty = edits since the last save / open.
    std::string scenePath;
    uint64_t sceneSavedVersion = 0;
    int fileRequest = 0;            // shortcuts -> the GUI: 1 new, 2 open, 3 save, 4 save as
    bool fullscreenRequest = false;
    bool showStats = true;
    bool showGizmo = true;
    bool showCollision = false;  // collision shapes of every object and robot drawn as outlines
    bool showContacts = false;   // contact points and force arrows while simulating
    // Timeline (Blender's): frames are 1/60 s of simulation time. Playing from a moment in the recording replays it
    // (like Blender's physics cache) in either direction, then simulating continues from the newest moment.
    int replayDir = 0;          // +1 replaying forward, -1 in reverse, 0 not replaying
    double replayTime = 0.0;    // simulation time being shown while replaying
    int frameStart = 0, frameEnd = 10800;  // the scene's frame range (End: 3 min)
    bool stopAtEnd = true;      // live simulation pauses when it reaches the End frame
    // Blender's 3D cursor: Shift+right-click places it; new objects / robots go there while it is in view.
    glm::vec3 cursor3d{0.0f};
    // Viewport mouse: box selection (left drag on empty space) and the right-click menu.
    struct BoxSelect {
        bool active = false;
        glm::vec2 a{0.0f}, b{0.0f};
        int mode = 0;  // 0 replace, 1 add (Shift), 2 remove (Ctrl)
    } boxSel;
    bool rmbWasDown = false, rmbValid = false;
    glm::vec2 rmbDownAt{0.0f};
    bool contextMenu = false;     // open the viewport's right-click menu this frame
    glm::vec3 contextPoint{0.0f};  // where it was opened (surface or floor)
    bool showHealth = true;      // plain-words physics warnings in the viewport while simulating
    bool showHelp = false;
    float frameTimes[240] = {};
    int frameTimeIndex = 0;
    float fps = 0.0f, cpuMs = 0.0f;
    int testGrid = 24;
    bool requestTestScene = false;
    bool requestClearScene = false;
    bool swapchainDirty = false;
    int screenshotRequest = 0;  // 1 = without UI, 2 = with UI
    std::vector<std::pair<std::string, float>> toasts;
    void toast(const std::string& text);
    uint64_t frameCounter = 0;

    LightingInput currentLighting() const;
    CameraInput currentCamera() const;
    void frameAll();
};
