#pragma once
// ROS URDF files are often written for display (RViz) rather than simulation. Before MuJoCo loads one, prepare()
// writes a fixed copy to the temp folder:
//   - mesh paths: package://<pkg>/... resolved by finding the package folder (package.xml) above the file,
//     relative paths made absolute (MuJoCo would otherwise strip the folders)
//   - .xacro templates expanded first (tools/xacro_expand.py); COLLADA .dae meshes converted to OBJ
//     (tools/dae_to_obj.py: one visual per material with its color, one all-in-one OBJ for collisions); both run
//     with the project .venv and are cached in %TEMP%\blender_rt_urdf; other unreadable meshes are dropped
//   - links with visuals but no collision get collision copies of their visual shapes
//   - a <mujoco><compiler> block: keep visuals, minimum mass / inertia so links without <inertial> still simulate
// The physics world then gives the robot position motors if it has none (physics.cpp).
// Plain text work, no MuJoCo.
#include <string>

namespace urdf {

bool isUrdf(const std::string& path);   // .urdf (any case)
bool isXacro(const std::string& path);  // a ROS xacro template: expanded with tools/xacro_expand.py (project .venv)
// Returns the path of the fixed copy, or "" (err set). warnings: things dropped or guessed, for the user.
std::string prepare(const std::string& path, std::string& warnings, std::string& err);
// Collision meshes are split into optimized convex pieces (convex_decomp.h) at this detail: 0 off (MuJoCo takes one
// hull of each mesh), 1 fast, 2 balanced (default), 3 detailed. Set by the physics world from its settings.
void setCollisionDetail(int detail);

}  // namespace urdf
