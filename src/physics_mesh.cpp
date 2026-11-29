// Render meshes of the physics primitives (exactly the collision shapes MuJoCo uses).
#include "physics.h"

#include <cmath>
#include <unordered_map>

namespace {
constexpr float kPi = 3.14159265358979f;

struct Ring {
    float r, z, nr, nz;  // radius, height, normal (radial, vertical)
};

void push(std::vector<float>& v, float x, float y, float z) {
    v.push_back(x);
    v.push_back(y);
    v.push_back(z);
}

// Surface of revolution around Z: triangles between consecutive rings of each strip (CCW, outward).
void revolve(const std::vector<std::vector<Ring>>& strips, int segments, std::vector<float>& P, std::vector<float>& N) {
    for (const auto& strip : strips) {
        for (size_t i = 0; i + 1 < strip.size(); i++) {
            const Ring &a = strip[i], &b = strip[i + 1];
            for (int s = 0; s < segments; s++) {
                float p0 = 2.0f * kPi * s / segments, p1 = 2.0f * kPi * (s + 1) / segments;
                float c0 = std::cos(p0), s0 = std::sin(p0), c1 = std::cos(p1), s1 = std::sin(p1);
                auto corner = [&](const Ring& g, float c, float sn) {
                    push(P, g.r * c, g.r * sn, g.z);
                    push(N, g.nr * c, g.nr * sn, g.nz);
                };
                // (a0, b0, b1) collapses when b is a pole, (a0, b1, a1) when a is one.
                if (b.r > 1e-7f) corner(a, c0, s0), corner(b, c0, s0), corner(b, c1, s1);
                if (a.r > 1e-7f) corner(a, c0, s0), corner(b, c1, s1), corner(a, c1, s1);
            }
        }
    }
}

std::vector<Ring> hemisphere(float r, float zc, bool top, int rings) {
    std::vector<Ring> out;
    for (int i = 0; i <= rings; i++) {
        float t = (top ? 0.0f : 0.5f * kPi) + 0.5f * kPi * i / rings;  // polar angle from +Z
        float sn = std::sin(t), cs = std::cos(t);
        out.push_back({r * sn, zc + r * cs, sn, cs});
    }
    return out;
}
}  // namespace

void buildPrimitiveMesh(ShapeType shape, const glm::vec3& size, std::vector<float>& P, std::vector<float>& N) {
    P.clear();
    N.clear();
    switch (shape) {
        case ShapeType::Box: {
            glm::vec3 h = glm::max(size, glm::vec3(1e-3f));
            for (int axis = 0; axis < 3; axis++)
                for (int sgn = -1; sgn <= 1; sgn += 2) {
                    glm::vec3 n(0.0f);
                    n[axis] = (float)sgn;
                    int u = (axis + 1) % 3, v = (axis + 2) % 3;
                    if (sgn < 0) std::swap(u, v);  // keep CCW seen from outside
                    glm::vec3 c = n * h[axis], du(0.0f), dv(0.0f);
                    du[u] = h[u];
                    dv[v] = h[v];
                    glm::vec3 q[4] = {c - du - dv, c + du - dv, c + du + dv, c - du + dv};
                    const int idx[6] = {0, 1, 2, 0, 2, 3};
                    for (int k : idx) {
                        push(P, q[k].x, q[k].y, q[k].z);
                        push(N, n.x, n.y, n.z);
                    }
                }
            break;
        }
        case ShapeType::Sphere: {
            std::vector<Ring> s = hemisphere(size.x, 0.0f, true, 16);
            std::vector<Ring> b = hemisphere(size.x, 0.0f, false, 16);
            s.insert(s.end(), b.begin() + 1, b.end());
            revolve({s}, 48, P, N);
            break;
        }
        case ShapeType::Capsule: {
            std::vector<Ring> s = hemisphere(size.x, size.z, true, 12);
            std::vector<Ring> b = hemisphere(size.x, -size.z, false, 12);
            s.insert(s.end(), b.begin(), b.end());  // the straight part joins the equators
            revolve({s}, 40, P, N);
            break;
        }
        case ShapeType::Cylinder: {
            float r = size.x, h = size.z;
            revolve({{{0.0f, h, 0.0f, 1.0f}, {r, h, 0.0f, 1.0f}},
                     {{r, h, 1.0f, 0.0f}, {r, -h, 1.0f, 0.0f}},
                     {{r, -h, 0.0f, -1.0f}, {0.0f, -h, 0.0f, -1.0f}}},
                    48, P, N);
            break;
        }
    }
}

// ------------------------------------------------------------------ static collision shapes
#include <meshoptimizer.h>

#include <algorithm>
#include <numeric>

namespace {
// Simplifies and classifies one connected part (indices into the shared vertex array).
void buildPart(const std::vector<float>& verts, std::vector<unsigned> idx, CollisionPart& out) {
    size_t vcount = verts.size() / 3;
    const size_t target = 192 * 3;
    if (idx.size() > target) {
        std::vector<unsigned> dst(idx.size());
        size_t n = meshopt_simplify(dst.data(), idx.data(), idx.size(), verts.data(), vcount, 12, target, 0.02f, 0, nullptr);
        if (n > target * 2)
            n = meshopt_simplifySloppy(dst.data(), idx.data(), idx.size(), verts.data(), vcount, 12, target, 0.05f, nullptr);
        if (n >= 3) {
            dst.resize(n);
            idx.swap(dst);
        }
    }
    std::unordered_map<unsigned, uint32_t> used;
    glm::vec3 lo(1e30f), hi(-1e30f);
    for (unsigned& i : idx) {
        auto it = used.find(i);
        if (it == used.end()) {
            glm::vec3 p(verts[i * 3], verts[i * 3 + 1], verts[i * 3 + 2]);
            it = used.emplace(i, (uint32_t)out.verts.size()).first;
            out.verts.push_back(p);
            lo = glm::min(lo, p);
            hi = glm::max(hi, p);
        }
        i = it->second;
    }
    out.tris.assign(idx.begin(), idx.end());
    glm::vec3 ext = hi - lo;
    out.diag = glm::length(ext);
    if (!(out.diag > 1e-6f)) return;

    // Closed parts wound inside out (negative volume) are flipped so face normals point outwards.
    double vol = 0.0;
    for (size_t t = 0; t + 2 < out.tris.size(); t += 3)
        vol += glm::dot(out.verts[out.tris[t]] - lo, glm::cross(out.verts[out.tris[t + 1]] - lo, out.verts[out.tris[t + 2]] - lo));
    double boxVol = std::max((double)ext.x * ext.y * ext.z, 1e-18);
    if (vol < 0.0 && -vol / 6.0 > 1e-3 * boxVol) {
        for (size_t t = 0; t + 2 < out.tris.size(); t += 3) std::swap(out.tris[t + 1], out.tris[t + 2]);
        vol = -vol;
    }

    // Concavity depth: for each face, how far the rest of the part reaches through its plane on the smaller side.
    float depth = 0.0f, bestArea = 0.0f;
    for (size_t t = 0; t + 2 < out.tris.size(); t += 3) {
        glm::vec3 a = out.verts[out.tris[t]], b = out.verts[out.tris[t + 1]], c = out.verts[out.tris[t + 2]];
        glm::vec3 n = glm::cross(b - a, c - a);
        float area = glm::length(n);
        if (area < 1e-14f) continue;
        n /= area;
        if (area > bestArea) {
            bestArea = area;
            out.flatNormal = n;
        }
        float front = 0.0f, back = 0.0f;
        for (const glm::vec3& v : out.verts) {
            float d = glm::dot(v - a, n);
            front = std::max(front, d);
            back = std::max(back, -d);
        }
        depth = std::max(depth, std::min(front, back));
    }
    depth /= out.diag;
    // One hull for convex parts and lumpy solids (rocks, bevelled furniture: closed and filling their box).
    // Rooms (wound inwards), arches, L shapes and open surfaces become triangle prisms.
    double fill = vol / 6.0 / boxVol;
    out.convex = depth < 0.08f || (fill > 0.25 && depth < 0.35f);
    if (out.convex) {
        float dmin = 1e30f, dmax = -1e30f;
        for (const glm::vec3& v : out.verts) {
            float d = glm::dot(v, out.flatNormal);
            dmin = std::min(dmin, d);
            dmax = std::max(dmax, d);
        }
        out.flat = dmax - dmin < 0.01f * out.diag + 1e-4f;
        return;
    }

    // ---- concave: grow patches of edge-connected triangles whose normals stay within ~23 degrees of the seed.
    size_t nt = out.tris.size() / 3;
    std::vector<glm::vec3> tn(nt);
    std::vector<float> ta(nt);
    for (size_t t = 0; t < nt; t++) {
        glm::vec3 a = out.verts[out.tris[3 * t]], b = out.verts[out.tris[3 * t + 1]], c = out.verts[out.tris[3 * t + 2]];
        glm::vec3 n = glm::cross(b - a, c - a);
        ta[t] = glm::length(n);
        tn[t] = ta[t] > 1e-14f ? n / ta[t] : glm::vec3(0.0f);
    }
    std::unordered_map<uint64_t, std::vector<uint32_t>> edges;
    auto ekey = [](uint32_t a, uint32_t b) { return a < b ? (uint64_t)a << 32 | b : (uint64_t)b << 32 | a; };
    for (size_t t = 0; t < nt; t++)
        for (int k = 0; k < 3; k++) edges[ekey(out.tris[3 * t + k], out.tris[3 * t + (k + 1) % 3])].push_back((uint32_t)t);
    std::vector<int> owner(nt, -1);
    std::vector<size_t> order(nt);
    std::iota(order.begin(), order.end(), size_t(0));
    std::sort(order.begin(), order.end(), [&](size_t x, size_t y) { return ta[x] > ta[y]; });  // big faces seed first
    const float kCos = 0.92f;
    for (size_t seed : order) {
        if (owner[seed] >= 0 || ta[seed] <= 1e-14f) continue;
        int pid = (int)out.patches.size();
        glm::vec3 n0 = tn[seed], nsum(0.0f);
        std::vector<uint32_t> stack = {(uint32_t)seed}, tris;
        owner[seed] = pid;
        while (!stack.empty() && tris.size() < 96) {
            uint32_t t = stack.back();
            stack.pop_back();
            tris.push_back(t);
            nsum += tn[t] * ta[t];
            for (int k = 0; k < 3; k++)
                for (uint32_t u : edges[ekey(out.tris[3 * t + k], out.tris[3 * t + (k + 1) % 3])])
                    if (owner[u] < 0 && ta[u] > 1e-14f && glm::dot(tn[u], n0) > kCos) {
                        owner[u] = pid;
                        stack.push_back(u);
                    }
        }
        for (uint32_t t : stack) owner[t] = -1;  // patch full: leftovers seed their own patches
        std::vector<uint32_t> vs;
        for (uint32_t t : tris)
            for (int k = 0; k < 3; k++) vs.push_back(out.tris[3 * t + k]);
        std::sort(vs.begin(), vs.end());
        vs.erase(std::unique(vs.begin(), vs.end()), vs.end());
        out.patches.push_back(std::move(vs));
        out.patchNormals.push_back(glm::length(nsum) > 0.0f ? glm::normalize(nsum) : n0);
    }
}

unsigned findRoot(std::vector<unsigned>& parent, unsigned x) {
    while (parent[x] != x) x = parent[x] = parent[parent[x]];
    return x;
}
}  // namespace

void buildCollisionShape(const std::vector<float>& pos, CollisionShape& out) {
    out = CollisionShape{};
    size_t corners = pos.size() / 3;
    if (corners < 3) return;
    std::vector<unsigned> remap(corners);
    size_t unique = meshopt_generateVertexRemap(remap.data(), (const unsigned*)nullptr, corners, pos.data(), corners, 12);
    std::vector<float> verts(unique * 3);
    meshopt_remapVertexBuffer(verts.data(), pos.data(), corners, 12, remap.data());
    std::vector<unsigned> idx(corners);
    meshopt_remapIndexBuffer(idx.data(), (const unsigned*)nullptr, corners, remap.data());
    glm::vec3 lo(1e30f), hi(-1e30f);
    for (size_t i = 0; i < unique; i++) {
        glm::vec3 p(verts[i * 3], verts[i * 3 + 1], verts[i * 3 + 2]);
        lo = glm::min(lo, p);
        hi = glm::max(hi, p);
    }
    out.diag = glm::length(hi - lo);
    if (!(out.diag > 1e-5f)) return;

    // Connected parts (triangles sharing welded vertices).
    std::vector<unsigned> parent(unique);
    std::iota(parent.begin(), parent.end(), 0u);
    for (size_t t = 0; t + 2 < idx.size(); t += 3) {
        unsigned a = findRoot(parent, idx[t]);
        for (int k = 1; k < 3; k++) {
            unsigned b = findRoot(parent, idx[t + k]);
            if (a != b) parent[b] = a;
        }
    }
    std::unordered_map<unsigned, std::vector<unsigned>> groups;
    for (size_t t = 0; t + 2 < idx.size(); t += 3) {
        auto& g = groups[findRoot(parent, idx[t])];
        g.insert(g.end(), {idx[t], idx[t + 1], idx[t + 2]});
    }
    // Too many little pieces (bolts, rivets, grating bars): the mesh is handled as one part instead.
    const size_t kMaxParts = 96;
    if (groups.size() > kMaxParts) {
        out.parts.resize(1);
        buildPart(verts, std::move(idx), out.parts[0]);
        return;
    }
    for (auto& [root, g] : groups) {
        CollisionPart part;
        buildPart(verts, std::move(g), part);
        if (part.verts.size() >= 3 && part.diag > 1e-4f) out.parts.push_back(std::move(part));
    }
}
