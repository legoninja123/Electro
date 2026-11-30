#pragma once
// ROS URDF files are often written for display (RViz) rather than simulation. Before MuJoCo loads one, prepare()
// writes a fixed copy to the temp folder:
//   - mesh paths: package://<pkg>/... resolved by finding the package folder (package.xml) above the file,
//     relative paths made absolute (MuJoCo would otherwise strip the folders)
//   - visual meshes MuJoCo cannot read (.dae...) are dropped, with a warning
//   - links with visuals but no collision get collision copies of their visual shapes
//   - a <mujoco><compiler> block: keep visuals, minimum mass / inertia so links without <inertial> still simulate
// The physics world then gives the robot position motors if it has none (physics.cpp).
// Plain text work, no MuJoCo.
#include <string>

namespace urdf {

bool isUrdf(const std::string& path);   // .urdf (any case)
bool isXacro(const std::string& path);  // a xacro template (must be expanded by ROS's xacro first)
// Returns the path of the fixed copy, or "" (err set). warnings: things dropped or guessed, for the user.
std::string prepare(const std::string& path, std::string& warnings, std::string& err);

}  // namespace urdf
