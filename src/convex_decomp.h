#pragma once
// Optimized collision shapes: approximate convex decomposition of a mesh (no MuJoCo, no Python).
//
// A single convex hull fills every gap of a part (a gripper jaw, a hook, a cup); the raw mesh is far too detailed
// to collide with. This splits the part into a few convex pieces that follow its shape, each capped at a number of
// points (Hierarchical voxel splitting, in the spirit of V-HACD):
//   1. the mesh is voxelized as a solid (surface voxels from dense triangle samples, the inside flood-filled)
//   2. the piece with the most concavity (empty space between it and its convex hull) is split by the axis-aligned
//      plane that removes the most of it; repeated until every piece fits its hull or the piece budget is used up
//   3. each piece's hull is built from the mesh's own surface points inside it (exact where the surface is; the cut
//      faces from voxel centres) and reduced to its most extreme points in evenly spread directions.
// Hulls are exact (quickhull on integer coordinates). Results are cached as OBJ files (decomposeFile).
#include <glm/glm.hpp>

#include <cstdint>
#include <string>
#include <vector>

namespace cdecomp {

struct Params {
    int resolution = 48;        // voxels along the part's longest side
    float concavity = 0.015f;   // stop splitting a piece below this much empty hull volume (fraction of the part's hull)
    int maxPieces = 16;
    int maxVerts = 32;          // points per piece hull
};
// Detail presets: 0 off (one hull), 1 fast, 2 balanced, 3 detailed.
Params preset(int detail);

struct Piece {
    std::vector<glm::vec3> verts;
    std::vector<uint32_t> tris;  // outward triangles
};

bool loadMesh(const std::string& path, std::vector<glm::vec3>& verts, std::vector<uint32_t>& tris, std::string& err);
std::vector<Piece> decompose(const std::vector<glm::vec3>& verts, const std::vector<uint32_t>& tris, const Params& p);

// The pieces of a mesh file as OBJ files in cacheDir (computed once per file version and settings, then reused).
// Returns their paths; empty if the mesh cannot be read or does not need splitting (one piece: use the file as is).
std::vector<std::string> decomposeFile(const std::string& meshPath, const Params& p, const std::string& cacheDir, std::string& err);

// Convex hull of integer points (exact); outward triangles into `tris` (indices into pts). False if flat / too few.
bool quickhull(const std::vector<glm::ivec3>& pts, std::vector<uint32_t>& tris);

}  // namespace cdecomp
