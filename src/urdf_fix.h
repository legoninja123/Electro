#pragma once
// ROS URDF files are often written for display (RViz) rather than simulation. Before MuJoCo loads one, prepare()
// writes a fixed copy to the temp folder:
//   - mesh paths: package://<pkg>/... resolved by finding the ROS package's folder (findPackage below), relative
//     paths made absolute (MuJoCo would otherwise strip the folders)
//   - parts whose mesh file cannot be found are left out, so the robot still loads; report() lists them
//   - .xacro templates expanded first (tools/xacro_expand.py); COLLADA .dae meshes converted to OBJ
//     (tools/dae_to_obj.py: one visual per material with its color, one all-in-one OBJ for collisions); both run
//     with the project .venv and are cached in %TEMP%\blender_rt_urdf; other unreadable meshes are dropped
//   - links with visuals but no collision get collision copies of their visual shapes
//   - a <mujoco><compiler> block: keep visuals, minimum mass / inertia so links without <inertial> still simulate
// The physics world then gives the robot position motors if it has none (physics.cpp).
// Plain text work, no MuJoCo.
#include <string>
#include <vector>

namespace urdf {

bool isUrdf(const std::string& path);   // .urdf (any case)
bool isXacro(const std::string& path);  // a ROS xacro template: expanded with tools/xacro_expand.py (project .venv)
// Returns the path of the fixed copy, or "" (err set). warnings: things dropped or guessed, for the user.
std::string prepare(const std::string& path, std::string& warnings, std::string& err);
// What prepare() is doing now, for a progress bar (any thread): the robot file's name, a stage ("Expanding xacro",
// "Converting COLLADA meshes", "Splitting collision meshes") and done / total of its items (total 0: one step).
struct Progress {
    std::string robot, stage;
    int done = 0, total = 0;
};
Progress progress();

// ---- the robot cache (expanded xacro files, converted COLLADA meshes, collision pieces, prepared URDFs)
std::string cacheFolder();
uint64_t cacheBytes(int* files = nullptr);
// Removes what was not used for maxAgeDays (entries are touched when reused), then the oldest entries while the
// cache is over maxBytes. Returns the bytes freed. Electro runs it at start on a worker thread.
uint64_t cleanCache(int maxAgeDays = 30, uint64_t maxBytes = 2ull << 30);
uint64_t clearCache();  // everything (recomputed on the next robot load)

// Collision meshes are split into optimized convex pieces (convex_decomp.h) at this detail: 0 off (MuJoCo takes one
// hull of each mesh), 1 fast, 2 balanced (default), 3 detailed. Set by the physics world from its settings.
void setCollisionDetail(int detail);

// ---- ROS packages (package://<name>/... and $(find <name>))
// A package is a folder with a package.xml giving its <name>. It is looked for, in order: where it was found or
// located before (remembered in %APPDATA%\Electro\ros_packages.txt; BRT_ROS_PACKAGES=<file> for tests), the folders
// above the robot file, the folders near it (up to two levels above it, a few levels down, by each package.xml's
// name), your robot folders (the same file) and ROS_PACKAGE_PATH / AMENT_PREFIX_PATH. Found by a search: remembered.
std::string findPackage(const std::string& name, const std::string& fromDir);  // "" if not found
// The packages a robot file names (a quick look at its text) that cannot be found.
std::vector<std::string> missingPackages(const std::string& robotFile);
// The user points at a folder for package `name`: the package itself, or a folder holding it somewhere inside. The
// folder also becomes a robot folder. False (msg says why) if no package.xml in it names `name`.
bool locatePackage(const std::string& name, const std::string& folder, std::string& msg);
std::vector<std::string> robotFolders();
void addRobotFolder(const std::string& folder);
void removeRobotFolder(const std::string& folder);

// What the last prepare() of a robot file could not find (the Robots page lists it with a Locate button).
struct Report {
    std::vector<std::string> missingPackages;  // ROS packages not found
    std::vector<std::string> missingParts;     // "link: file" of the visual parts left out
    int missingCollisions = 0;                 // collision shapes left out
};
Report report(const std::string& robotFile);

}  // namespace urdf
