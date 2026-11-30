#pragma once
// Glue between the app (input, camera, renderer) and PhysicsWorld.
#include "physics.h"

#include <glm/glm.hpp>

#include <functional>
#include <string>
#include <vector>

struct App;

namespace physapp {
// Mesh / instance ids of physics objects in the renderer (above anything the bridge sends).
constexpr uint32_t kMeshBase = 0x7F000000u;
constexpr uint32_t kGroundMesh = 0x7EFFFFFFu;
constexpr uint32_t kRobotTextureBase = 0x7C000000u;  // robot part textures (TextureManager ids)
constexpr uint32_t kGroundTexture = 0x7BFFFFF0u;     // the physics floor grid

void update(App& app, float dt);
// Physics stepping overlaps the renderer: stepBegin right before drawFrame, stepEnd right after (until then the
// world is off limits). update() uses the state of the previous step. BRT_PHYS_SYNC=1 steps inline in update().
void stepBegin(App& app, float dt);
void stepEnd(App& app);  // steps the simulation, uploads meshes and transforms
// Mouse picking / dragging and the walker. Returns true when it consumed the scroll wheel.
bool handleInput(App& app, float dt, float dx, float dy, float scroll);
bool handleKey(App& app, int key, int mods);  // true if consumed

// Starts (or resumes) the simulation from the current view. firstPerson: you join the scene as a walking body
// (the camera goes to its eyes; Stop brings the editor view back).
// Paused on an earlier moment of the recording (the timeline): Play replays the recording from there (Blender's
// cache playback), then simulating continues from the newest moment.
void play(App& app, bool firstPerson = false);
void playReverse(App& app);       // replays the recording backwards from the moment shown
void simulateFromHere(App& app);  // paused on an earlier moment: simulate again from it (what was recorded after goes)
bool isPlaying(const App& app);   // simulating or replaying
size_t frameNear(const PhysicsWorld& w, double t);  // the recorded frame nearest simulation time t
void pause(App& app);
void stop(App& app);  // back to the editor poses (and the editor camera)
void stepFrame(App& app);
uint32_t addShape(App& app, ShapeType shape);
void addStack(App& app, int rows);  // demo: a pyramid of boxes in front of the camera
uint32_t addMeshingGear(App& app, int teeth);  // a gear in mesh with the selected one (selects it)
void deleteSelected(App& app);
// Loads an MJCF / URDF robot file onto the floor in front of the camera; returns its id (0 + toast on failure).
// Prepares the file on this thread (a first load can take seconds): tests. The UI uses importRobotAsync.
uint32_t importRobot(App& app, const std::string& path);
// The same, with the slow part (xacro, COLLADA meshes, splitting collision meshes; cached) on a worker thread: the
// robot appears when its file is ready, a progress card shows meanwhile (loadStatus).
void importRobotAsync(App& app, const std::string& path);
// Prepares robot files on a worker thread, then runs `then` on the main thread. Batches run one at a time, in order.
void afterRobotFilesReady(App& app, const std::vector<std::string>& files, const std::string& label, std::function<void(App&)> then);
struct LoadStatus {
    bool active = false;
    std::string label, stage;  // what is loading, what it does now
    int done = 0, total = 0;   // items of the stage (total 0: no count)
    float seconds = 0.0f;
    int queued = 0;            // batches waiting after this one
};
LoadStatus loadStatus();
void duplicateSelected(App& app);

// Mouse ray through window coordinates (pixels). False when the window has no size.
bool cameraRay(const App& app, double mx, double my, glm::vec3& origin, glm::vec3& dir);
// World -> window coordinates (pixels). False when behind the camera.
bool project(const App& app, const glm::vec3& p, glm::vec2& out);
}  // namespace physapp
