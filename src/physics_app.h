#pragma once
// Glue between the app (input, camera, renderer) and PhysicsWorld.
#include "physics.h"

#include <glm/glm.hpp>

#include <string>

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
void play(App& app, bool firstPerson = false);
void pause(App& app);
void stop(App& app);  // back to the editor poses (and the editor camera)
void stepFrame(App& app);
uint32_t addShape(App& app, ShapeType shape);
void addStack(App& app, int rows);  // demo: a pyramid of boxes in front of the camera
uint32_t addMeshingGear(App& app, int teeth);  // a gear in mesh with the selected one (selects it)
void deleteSelected(App& app);
// Loads an MJCF / URDF robot file onto the floor in front of the camera; returns its id (0 + toast on failure).
uint32_t importRobot(App& app, const std::string& path);
void duplicateSelected(App& app);

// Mouse ray through window coordinates (pixels). False when the window has no size.
bool cameraRay(const App& app, double mx, double my, glm::vec3& origin, glm::vec3& dir);
// World -> window coordinates (pixels). False when behind the camera.
bool project(const App& app, const glm::vec3& p, glm::vec2& out);
}  // namespace physapp
