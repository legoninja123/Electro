// Collision decomposition benchmark: time, piece count, how well the pieces cover the mesh and how much of the
// single hull's empty space they remove.
//   clang++ -O2 -std=c++20 -I../../src -I../../build/_deps/glm-src decomp_bench.cpp ../../src/convex_decomp.cpp -o decomp_bench.exe
//   decomp_bench.exe <mesh.stl|obj>...
#include "convex_decomp.h"

#include <chrono>
#include <cstdio>
#include <cmath>

using namespace cdecomp;

static double volume(const std::vector<glm::vec3>& v, const std::vector<uint32_t>& t) {
    double s = 0.0;
    for (size_t i = 0; i + 2 < t.size(); i += 3) s += glm::dot(glm::dvec3(v[t[i]]), glm::cross(glm::dvec3(v[t[i + 1]]), glm::dvec3(v[t[i + 2]])));
    return s / 6.0;
}

// Distance outside a convex piece (0 inside): max over its face planes.
static float outside(const Piece& p, const glm::vec3& x) {
    float d = -1e30f;
    for (size_t i = 0; i + 2 < p.tris.size(); i += 3) {
        glm::vec3 a = p.verts[p.tris[i]], b = p.verts[p.tris[i + 1]], c = p.verts[p.tris[i + 2]];
        glm::vec3 n = glm::cross(b - a, c - a);
        float l = glm::length(n);
        if (l < 1e-20f) continue;
        d = std::max(d, glm::dot(n / l, x - a));
    }
    return std::max(d, 0.0f);
}

int main(int argc, char** argv) {
    for (int a = 1; a < argc; a++) {
        std::vector<glm::vec3> V;
        std::vector<uint32_t> T;
        std::string err;
        if (!loadMesh(argv[a], V, T, err)) {
            printf("%s: %s\n", argv[a], err.c_str());
            continue;
        }
        glm::vec3 lo(1e30f), hi(-1e30f);
        for (auto& p : V) lo = glm::min(lo, p), hi = glm::max(hi, p);
        float L = glm::length(hi - lo);
        Params one;
        one.maxPieces = 1;
        auto single = decompose(V, T, one);
        double singleVol = single.empty() ? 0.0 : volume(single[0].verts, single[0].tris);
        for (int detail = 1; detail <= 3; detail++) {
            auto t0 = std::chrono::steady_clock::now();
            auto pieces = decompose(V, T, preset(detail));
            double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            double vol = 0.0;
            size_t verts = 0;
            for (auto& p : pieces) vol += volume(p.verts, p.tris), verts += p.verts.size();
            // surface coverage: mesh vertices within 1% of the part size of some piece
            int covered = 0, n = 0;
            for (size_t i = 0; i < V.size(); i += std::max<size_t>(1, V.size() / 2000), n++) {
                float best = 1e30f;
                for (auto& p : pieces) best = std::min(best, outside(p, V[i]));
                covered += best < 0.01f * L;
            }
            const char* name[] = {"", "fast", "balanced", "detailed"};
            printf("%-28s %-9s %2zu pieces %4zu points  %6.0f ms   covers %5.1f%% of the surface   volume %5.1f%% of one hull\n",
                   argv[a] + std::string(argv[a]).find_last_of("/\\") + 1, name[detail], pieces.size(), verts, ms,
                   100.0 * covered / std::max(n, 1), singleVol > 0 ? 100.0 * vol / singleVol : 0.0);
        }
    }
    return 0;
}
