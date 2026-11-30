#include "convex_decomp.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <sstream>
#include <unordered_map>

namespace fs = std::filesystem;

namespace cdecomp {

Params preset(int detail) {
    Params p;
    switch (detail) {
        case 1: p.resolution = 32, p.concavity = 0.03f, p.maxPieces = 8, p.maxVerts = 24; break;
        case 3: p.resolution = 72, p.concavity = 0.008f, p.maxPieces = 32, p.maxVerts = 48; break;
        default: break;  // 2: balanced (the defaults)
    }
    return p;
}

// ------------------------------------------------------------------ exact convex hull (quickhull, integer points)
namespace {
using I64 = long long;
struct L3 {
    I64 x, y, z;
};
inline L3 sub(const glm::ivec3& a, const glm::ivec3& b) { return {(I64)a.x - b.x, (I64)a.y - b.y, (I64)a.z - b.z}; }
inline L3 cross(const L3& a, const L3& b) { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }
inline I64 dot(const L3& a, const glm::ivec3& p) { return a.x * p.x + a.y * p.y + a.z * p.z; }
inline double dotd(const L3& a, const L3& b) { return (double)a.x * b.x + (double)a.y * b.y + (double)a.z * b.z; }

struct HFace {
    int v[3];
    int nb[3];  // face across edge v[i] -> v[i+1]
    L3 n;
    I64 d;
    std::vector<int> out;  // points above it
    bool alive = true;
    unsigned visit = 0;
};
}  // namespace

bool quickhull(const std::vector<glm::ivec3>& P, std::vector<uint32_t>& out) {
    out.clear();
    int n = (int)P.size();
    if (n < 4) return false;
    // ---- initial tetrahedron from extreme points
    int i0 = 0;
    for (int i = 1; i < n; i++)
        if (P[i].x < P[i0].x || (P[i].x == P[i0].x && (P[i].y < P[i0].y || (P[i].y == P[i0].y && P[i].z < P[i0].z)))) i0 = i;
    int i1 = -1;
    double best = 0.0;
    for (int i = 0; i < n; i++) {
        L3 d = sub(P[i], P[i0]);
        double l = dotd(d, d);
        if (l > best) best = l, i1 = i;
    }
    if (i1 < 0) return false;
    int i2 = -1;
    best = 0.0;
    L3 e1 = sub(P[i1], P[i0]);
    for (int i = 0; i < n; i++) {
        L3 c = cross(e1, sub(P[i], P[i0]));
        double l = dotd(c, c);
        if (l > best) best = l, i2 = i;
    }
    if (i2 < 0) return false;
    L3 nrm = cross(e1, sub(P[i2], P[i0]));
    int i3 = -1;
    best = 0.0;
    for (int i = 0; i < n; i++) {
        double d = std::fabs((double)(dot(nrm, P[i]) - dot(nrm, P[i0])));
        if (d > best) best = d, i3 = i;
    }
    if (i3 < 0) return false;  // flat

    std::vector<HFace> F;
    F.reserve(64);
    auto make = [&](int a, int b, int c) {
        HFace f;
        f.v[0] = a, f.v[1] = b, f.v[2] = c;
        f.nb[0] = f.nb[1] = f.nb[2] = -1;
        f.n = cross(sub(P[b], P[a]), sub(P[c], P[a]));
        f.d = dot(f.n, P[a]);
        F.push_back(std::move(f));
        return (int)F.size() - 1;
    };
    auto above = [&](const HFace& f, int p) { return dot(f.n, P[p]) > f.d; };
    // orient the four faces outward (the centroid, times 4, below each)
    glm::ivec3 c4 = P[i0] + P[i1] + P[i2] + P[i3];
    int tet[4][3] = {{i0, i1, i2}, {i0, i1, i3}, {i0, i2, i3}, {i1, i2, i3}};
    for (auto& t : tet) {
        int f = make(t[0], t[1], t[2]);
        L3 nn = F[f].n;
        if ((double)nn.x * c4.x + (double)nn.y * c4.y + (double)nn.z * c4.z > 4.0 * (double)F[f].d) {  // centroid above: flip
            F.pop_back();
            make(t[0], t[2], t[1]);
        }
    }
    auto ekey = [](int a, int b) { return ((uint64_t)(uint32_t)a << 32) | (uint32_t)b; };
    {
        std::unordered_map<uint64_t, int> edges;
        for (int f = 0; f < 4; f++)
            for (int k = 0; k < 3; k++) edges[ekey(F[f].v[k], F[f].v[(k + 1) % 3])] = f;
        for (int f = 0; f < 4; f++)
            for (int k = 0; k < 3; k++) {
                auto it = edges.find(ekey(F[f].v[(k + 1) % 3], F[f].v[k]));
                if (it == edges.end()) return false;
                F[f].nb[k] = it->second;
            }
    }
    for (int i = 0; i < n; i++) {
        if (i == i0 || i == i1 || i == i2 || i == i3) continue;
        for (int f = 0; f < 4; f++)
            if (above(F[f], i)) {
                F[f].out.push_back(i);
                break;
            }
    }

    std::vector<int> queue = {0, 1, 2, 3}, visible, stack, newFaces;
    std::vector<std::array<int, 3>> horizon;  // (a, b, outer face)
    std::unordered_map<uint64_t, int> nedge;
    unsigned mark = 0;
    int guard = 0;
    while (!queue.empty()) {
        if (++guard > 4 * n + 1000) break;  // (cannot happen with exact arithmetic; a safety net)
        int f = queue.back();
        queue.pop_back();
        if (!F[f].alive || F[f].out.empty()) continue;
        // farthest point above this face
        int p = -1;
        double far = -1.0, len = std::sqrt(dotd(F[f].n, F[f].n));
        for (int q : F[f].out) {
            double dist = (double)(dot(F[f].n, P[q]) - F[f].d) / len;
            if (dist > far) far = dist, p = q;
        }
        // faces that see it
        mark++;
        visible.clear();
        stack.assign(1, f);
        F[f].visit = mark;
        while (!stack.empty()) {
            int g = stack.back();
            stack.pop_back();
            visible.push_back(g);
            for (int k = 0; k < 3; k++) {
                int h = F[g].nb[k];
                if (F[h].visit == mark) continue;
                if (above(F[h], p)) {
                    F[h].visit = mark;
                    stack.push_back(h);
                }
            }
        }
        horizon.clear();
        for (int g : visible)
            for (int k = 0; k < 3; k++) {
                int h = F[g].nb[k];
                if (F[h].visit != mark) horizon.push_back({F[g].v[k], F[g].v[(k + 1) % 3], h});
            }
        // a cone of new faces from the horizon to p
        newFaces.clear();
        nedge.clear();
        for (auto& e : horizon) {
            int nf = make(e[0], e[1], p);
            F[nf].nb[0] = e[2];
            HFace& outer = F[e[2]];
            for (int k = 0; k < 3; k++)
                if (outer.v[k] == e[1] && outer.v[(k + 1) % 3] == e[0]) outer.nb[k] = nf;
            nedge[ekey(e[1], p)] = nf;
            nedge[ekey(p, e[0])] = nf;
            newFaces.push_back(nf);
        }
        for (int nf : newFaces) {
            auto i1t = nedge.find(ekey(p, F[nf].v[1]));
            auto i2t = nedge.find(ekey(F[nf].v[0], p));
            if (i1t == nedge.end() || i2t == nedge.end()) return false;
            F[nf].nb[1] = i1t->second;
            F[nf].nb[2] = i2t->second;
        }
        // points above the removed faces go to the new ones (or were inside)
        for (int g : visible) {
            F[g].alive = false;
            for (int q : F[g].out) {
                if (q == p) continue;
                for (int nf : newFaces)
                    if (above(F[nf], q)) {
                        F[nf].out.push_back(q);
                        break;
                    }
            }
            F[g].out.clear();
            F[g].out.shrink_to_fit();
        }
        for (int nf : newFaces) queue.push_back(nf);
    }
    for (const HFace& f : F)
        if (f.alive) out.insert(out.end(), {(uint32_t)f.v[0], (uint32_t)f.v[1], (uint32_t)f.v[2]});
    return out.size() >= 12;
}

namespace {

double hullVolume(const std::vector<glm::ivec3>& P, const std::vector<uint32_t>& tris) {
    double v = 0.0;
    for (size_t i = 0; i + 2 < tris.size(); i += 3) {
        glm::dvec3 a(P[tris[i]]), b(P[tris[i + 1]]), c(P[tris[i + 2]]);
        v += glm::dot(a, glm::cross(b, c));
    }
    return v / 6.0;
}

// ------------------------------------------------------------------ voxels
struct Grid {
    int nx = 0, ny = 0, nz = 0;
    glm::vec3 org{0.0f};
    float h = 1.0f;
    std::vector<uint8_t> state;  // 0 unknown, 1 surface, 2 inside, 3 outside
    std::vector<int16_t> label;  // piece of a solid voxel (-1: none)
    int idx(int x, int y, int z) const { return (z * ny + y) * nx + x; }
    glm::ivec3 xyz(int i) const { return glm::ivec3(i % nx, (i / nx) % ny, i / (nx * ny)); }
    bool solid(int i) const { return state[i] == 1 || state[i] == 2; }
};

struct PieceV {
    std::vector<int> vox;
    glm::ivec3 lo{0}, hi{0};
    double conc = 0.0, hull = 0.0;
    bool done = false;
};

const int kN[6][3] = {{1, 0, 0}, {-1, 0, 0}, {0, 1, 0}, {0, -1, 0}, {0, 0, 1}, {0, 0, -1}};

// Concavity of the voxels of piece `id` that pass `keep` (empty hull volume, voxel units^3 x 8: doubled coordinates).
template <class Keep>
double concavity(const Grid& g, const std::vector<int>& vox, int id, Keep keep, double* hullOut, std::vector<glm::ivec3>& pts,
                 std::vector<uint32_t>& tris) {
    pts.clear();
    size_t count = 0, boundary = 0;
    for (int v : vox) {
        glm::ivec3 c = g.xyz(v);
        if (!keep(c)) continue;
        count++;
        bool edge = false;
        for (auto& d : kN) {
            glm::ivec3 q(c.x + d[0], c.y + d[1], c.z + d[2]);
            if (q.x < 0 || q.y < 0 || q.z < 0 || q.x >= g.nx || q.y >= g.ny || q.z >= g.nz) {
                edge = true;
                break;
            }
            int qi = g.idx(q.x, q.y, q.z);
            if (!g.solid(qi) || g.label[qi] != id || !keep(q)) {
                edge = true;
                break;
            }
        }
        if (edge) {
            boundary++;
            pts.push_back(c * 2 + 1);
        }
    }
    if (count == 0) {
        if (hullOut) *hullOut = 0.0;
        return 0.0;
    }
    double hv;
    if (quickhull(pts, tris)) {
        hv = hullVolume(pts, tris);
        double vol = 8.0 * ((double)count - 0.5 * (double)boundary);  // (the centres' hull misses half the outer voxels)
        if (hullOut) *hullOut = std::max(hv, 8.0 * count);
        return std::max(0.0, hv - vol);
    }
    // flat (one voxel thick): no concavity worth splitting
    if (hullOut) *hullOut = 8.0 * count;
    return 0.0;
}

}  // namespace

// ------------------------------------------------------------------ decomposition
std::vector<Piece> decompose(const std::vector<glm::vec3>& V, const std::vector<uint32_t>& T, const Params& prm) {
    std::vector<Piece> result;
    if (V.size() < 4 || T.size() < 3) return result;
    glm::vec3 lo(1e30f), hi(-1e30f);
    for (const glm::vec3& p : V) lo = glm::min(lo, p), hi = glm::max(hi, p);
    glm::vec3 ext = hi - lo;
    float L = std::max(ext.x, std::max(ext.y, ext.z));
    if (!(L > 0.0f)) return result;
    Grid g;
    int res = std::clamp(prm.resolution, 8, 160);
    g.h = L / res;
    g.org = lo - glm::vec3(1.5f * g.h);  // (1.5: a point on the box edge must not round into the padding layer)
    g.nx = (int)std::ceil(ext.x / g.h) + 4, g.ny = (int)std::ceil(ext.y / g.h) + 4, g.nz = (int)std::ceil(ext.z / g.h) + 4;
    size_t cells = (size_t)g.nx * g.ny * g.nz;
    g.state.assign(cells, 0);
    g.label.assign(cells, -1);
    auto cellOf = [&](const glm::vec3& p) {
        glm::ivec3 c = glm::ivec3(glm::floor((p - g.org) / g.h));
        c = glm::clamp(c, glm::ivec3(0), glm::ivec3(g.nx - 1, g.ny - 1, g.nz - 1));
        return g.idx(c.x, c.y, c.z);
    };
    // ---- surface: dense samples of every triangle (kept: they are the pieces' hull points later)
    std::vector<glm::vec3> samples;
    std::vector<int> sampleCell;
    for (size_t t = 0; t + 2 < T.size(); t += 3) {
        if (T[t] >= V.size() || T[t + 1] >= V.size() || T[t + 2] >= V.size()) continue;
        glm::vec3 a = V[T[t]], b = V[T[t + 1]], c = V[T[t + 2]];
        float e = std::max(glm::length(b - a), std::max(glm::length(c - a), glm::length(c - b)));
        int n = std::clamp((int)std::ceil(e / (0.5f * g.h)), 1, 4000);
        for (int i = 0; i <= n; i++)
            for (int j = 0; i + j <= n; j++) {
                glm::vec3 p = a + (b - a) * ((float)i / n) + (c - a) * ((float)j / n);
                int ci = cellOf(p);
                g.state[ci] = 1;
                samples.push_back(p);
                sampleCell.push_back(ci);
            }
    }
    // ---- inside: everything the outside cannot reach (flood fill from the padded corner)
    {
        std::vector<int> st = {0};
        g.state[0] = 3;
        while (!st.empty()) {
            int i = st.back();
            st.pop_back();
            glm::ivec3 c = g.xyz(i);
            for (auto& d : kN) {
                glm::ivec3 q(c.x + d[0], c.y + d[1], c.z + d[2]);
                if (q.x < 0 || q.y < 0 || q.z < 0 || q.x >= g.nx || q.y >= g.ny || q.z >= g.nz) continue;
                int qi = g.idx(q.x, q.y, q.z);
                if (g.state[qi] == 0) {
                    g.state[qi] = 3;
                    st.push_back(qi);
                }
            }
        }
        for (uint8_t& s : g.state)
            if (s == 0) s = 2;
    }
    std::vector<PieceV> pieces(1);
    for (int i = 0; i < (int)cells; i++)
        if (g.solid(i)) {
            g.label[i] = 0;
            pieces[0].vox.push_back(i);
        }
    if (pieces[0].vox.empty()) return result;
    auto bounds = [&](PieceV& pc) {
        pc.lo = glm::ivec3(1 << 30), pc.hi = glm::ivec3(-1);
        for (int v : pc.vox) {
            glm::ivec3 c = g.xyz(v);
            pc.lo = glm::min(pc.lo, c), pc.hi = glm::max(pc.hi, c);
        }
    };
    std::vector<glm::ivec3> pts;
    std::vector<uint32_t> tris;
    auto all = [](const glm::ivec3&) { return true; };
    bounds(pieces[0]);
    pieces[0].conc = concavity(g, pieces[0].vox, 0, all, &pieces[0].hull, pts, tris);
    double total = std::max(pieces[0].hull, 1.0);

    // ---- split the most concave piece by its best axis-aligned plane, until it is good enough
    while ((int)pieces.size() < std::max(1, prm.maxPieces)) {
        int w = -1;
        for (int i = 0; i < (int)pieces.size(); i++)
            if (!pieces[i].done && (w < 0 || pieces[i].conc > pieces[w].conc)) w = i;
        if (w < 0 || pieces[w].conc / total < prm.concavity) break;
        PieceV& S = pieces[w];
        double bestCost = 1e300;
        int bestAxis = -1, bestCut = 0;
        for (int ax = 0; ax < 3; ax++) {
            int ext2 = S.hi[ax] - S.lo[ax] + 1;
            if (ext2 < 2) continue;
            int K = std::min(ext2 - 1, 12);
            for (int k = 0; k < K; k++) {
                int cut = S.lo[ax] + (int)std::lround((k + 1) * (double)ext2 / (K + 1));
                if (cut <= S.lo[ax] || cut > S.hi[ax]) continue;
                auto left = [&](const glm::ivec3& c) { return c[ax] < cut; };
                auto right = [&](const glm::ivec3& c) { return c[ax] >= cut; };
                double cost = concavity(g, S.vox, w, left, nullptr, pts, tris) + concavity(g, S.vox, w, right, nullptr, pts, tris);
                // (a slight preference for cuts near the middle: balanced pieces split better later)
                double mid = std::fabs((cut - S.lo[ax]) / (double)ext2 - 0.5);
                cost *= 1.0 + 0.05 * mid;
                if (cost < bestCost) bestCost = cost, bestAxis = ax, bestCut = cut;
            }
        }
        if (bestAxis < 0 || bestCost > S.conc * 0.97) {  // no cut helps: keep it whole
            S.done = true;
            continue;
        }
        PieceV R;
        std::vector<int> keepL;
        int rid = (int)pieces.size();
        for (int v : S.vox) {
            if (g.xyz(v)[bestAxis] >= bestCut) {
                g.label[v] = (int16_t)rid;
                R.vox.push_back(v);
            } else keepL.push_back(v);
        }
        S.vox.swap(keepL);
        bounds(S);
        bounds(R);
        S.conc = concavity(g, S.vox, w, all, &S.hull, pts, tris);
        R.conc = concavity(g, R.vox, rid, all, &R.hull, pts, tris);
        pieces.push_back(std::move(R));
    }

    // ---- each piece's hull from the real surface inside it plus its cut faces, reduced to its extreme points
    std::vector<std::vector<glm::vec3>> pp(pieces.size());
    for (size_t s = 0; s < samples.size(); s++) {
        int id = g.label[sampleCell[s]];
        if (id >= 0) pp[id].push_back(samples[s]);
    }
    for (int id = 0; id < (int)pieces.size(); id++)
        for (int v : pieces[id].vox) {
            glm::ivec3 c = g.xyz(v);
            for (auto& d : kN) {
                glm::ivec3 q(c.x + d[0], c.y + d[1], c.z + d[2]);
                if (q.x < 0 || q.y < 0 || q.z < 0 || q.x >= g.nx || q.y >= g.ny || q.z >= g.nz) continue;
                int qi = g.idx(q.x, q.y, q.z);
                if (g.solid(qi) && g.label[qi] >= 0 && g.label[qi] != id)  // a cut face: the point on the plane
                    pp[id].push_back(g.org + (glm::vec3(c) + 0.5f + 0.5f * glm::vec3(d[0], d[1], d[2])) * g.h);
            }
        }
    const float Q = 262143.0f;  // quantization of the part's box for the exact hull (2^18: ~4 micrometres on 1 m)
    glm::vec3 qlo = lo - glm::vec3(g.h), qext = ext + glm::vec3(2.0f * g.h);
    float qs = Q / std::max(qext.x, std::max(qext.y, qext.z));
    for (auto& ptsF : pp) {
        if (ptsF.size() < 4) continue;
        std::vector<glm::ivec3> qp;
        qp.reserve(ptsF.size());
        for (const glm::vec3& p : ptsF) qp.push_back(glm::ivec3(glm::round((p - qlo) * qs)));
        std::vector<uint32_t> ht;
        if (!quickhull(qp, ht)) continue;
        std::vector<uint32_t> hv(ht.begin(), ht.end());
        std::sort(hv.begin(), hv.end());
        hv.erase(std::unique(hv.begin(), hv.end()), hv.end());
        std::vector<glm::ivec3> keep;
        if ((int)hv.size() > prm.maxVerts) {
            // progressive hull: from the axis extremes, keep adding the hull point that sticks out farthest from the
            // shape so far, until the point budget is used (most volume kept per point)
            int want = std::max(prm.maxVerts, 8);
            std::vector<char> taken(hv.size(), 0);
            auto take = [&](size_t i) {
                if (!taken[i]) taken[i] = 1, keep.push_back(qp[hv[i]]);
            };
            for (int ax = 0; ax < 3; ax++) {
                size_t a = 0, b = 0;
                for (size_t i = 1; i < hv.size(); i++) {
                    if (qp[hv[i]][ax] < qp[hv[a]][ax]) a = i;
                    if (qp[hv[i]][ax] > qp[hv[b]][ax]) b = i;
                }
                take(a), take(b);
            }
            std::vector<uint32_t> kt;
            while ((int)keep.size() < want) {
                size_t bi = SIZE_MAX;
                double bd = 0.0;
                if (!quickhull(keep, kt)) {  // (still flat: the point farthest from the plane / line so far)
                    glm::dvec3 c(0.0);
                    for (auto& k : keep) c += glm::dvec3(k);
                    c /= (double)keep.size();
                    for (size_t i = 0; i < hv.size(); i++)
                        if (!taken[i]) {
                            double d = glm::length(glm::dvec3(qp[hv[i]]) - c);
                            if (d > bd) bd = d, bi = i;
                        }
                } else {
                    for (size_t i = 0; i < hv.size(); i++) {
                        if (taken[i]) continue;
                        glm::dvec3 x(qp[hv[i]]);
                        double out = -1e300;
                        for (size_t t = 0; t + 2 < kt.size(); t += 3) {
                            glm::dvec3 a(keep[kt[t]]), b(keep[kt[t + 1]]), c(keep[kt[t + 2]]);
                            glm::dvec3 n = glm::cross(b - a, c - a);
                            double l = glm::length(n);
                            if (l > 0.0) out = std::max(out, glm::dot(n, x - a) / l);
                        }
                        if (out > bd) bd = out, bi = i;
                    }
                }
                if (bi == SIZE_MAX || bd <= 0.5) break;  // (nothing sticks out any more)
                take(bi);
            }
        } else {
            for (uint32_t i : hv) keep.push_back(qp[i]);
        }
        std::vector<uint32_t> ft;
        if (!quickhull(keep, ft)) continue;
        // compact to the vertices the final hull uses
        Piece pc;
        std::unordered_map<uint32_t, uint32_t> remap;
        for (uint32_t i : ft) {
            auto it = remap.find(i);
            if (it == remap.end()) {
                it = remap.emplace(i, (uint32_t)pc.verts.size()).first;
                pc.verts.push_back(qlo + glm::vec3(keep[i]) / qs);
            }
            pc.tris.push_back(it->second);
        }
        result.push_back(std::move(pc));
    }
    return result;
}

// ------------------------------------------------------------------ files
bool loadMesh(const std::string& path, std::vector<glm::vec3>& V, std::vector<uint32_t>& T, std::string& err) {
    V.clear();
    T.clear();
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        err = "cannot open " + path;
        return false;
    }
    std::string data((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    std::string ext = fs::path(path).extension().string();
    for (char& c : ext) c = (char)tolower((unsigned char)c);
    if (ext == ".stl") {
        if (data.size() >= 84) {
            uint32_t n = 0;
            memcpy(&n, data.data() + 80, 4);
            if (84 + (size_t)n * 50 == data.size()) {  // binary
                V.reserve((size_t)n * 3);
                for (uint32_t i = 0; i < n; i++) {
                    const char* r = data.data() + 84 + (size_t)i * 50 + 12;
                    for (int k = 0; k < 3; k++) {
                        float p[3];
                        memcpy(p, r + 12 * k, 12);
                        V.push_back(glm::vec3(p[0], p[1], p[2]));
                        T.push_back((uint32_t)V.size() - 1);
                    }
                }
                return !T.empty();
            }
        }
        std::istringstream ss(data);  // ASCII
        std::string w;
        while (ss >> w)
            if (w == "vertex") {
                glm::vec3 p;
                ss >> p.x >> p.y >> p.z;
                V.push_back(p);
                T.push_back((uint32_t)V.size() - 1);
            }
        T.resize(T.size() / 3 * 3);
        if (T.empty()) err = "no triangles in " + path;
        return !T.empty();
    }
    if (ext == ".obj") {
        std::istringstream ss(data);
        std::string line;
        while (std::getline(ss, line)) {
            if (line.size() < 2) continue;
            if (line[0] == 'v' && line[1] == ' ') {
                glm::vec3 p;
                if (sscanf(line.c_str() + 2, "%f %f %f", &p.x, &p.y, &p.z) == 3) V.push_back(p);
            } else if (line[0] == 'f' && line[1] == ' ') {
                std::istringstream ls(line.substr(2));
                std::string tok;
                std::vector<int> idx;
                while (ls >> tok) {
                    int i = atoi(tok.c_str());
                    idx.push_back(i > 0 ? i - 1 : (int)V.size() + i);
                }
                for (size_t k = 1; k + 1 < idx.size(); k++) T.insert(T.end(), {(uint32_t)idx[0], (uint32_t)idx[k], (uint32_t)idx[k + 1]});
            }
        }
        if (T.empty()) err = "no faces in " + path;
        return !T.empty();
    }
    err = "unsupported mesh format: " + path;
    return false;
}

std::vector<std::string> decomposeFile(const std::string& meshPath, const Params& p, const std::string& cacheDir, std::string& err) {
    static std::mutex lock;  // (one writer per cache entry: imports may run on the main thread and the compile worker)
    std::error_code ec;
    fs::path src = fs::path(meshPath);
    auto size = fs::file_size(src, ec);
    auto mtime = fs::last_write_time(src, ec).time_since_epoch().count();
    char key[64];
    uint64_t h = 1469598103934665603ull;
    auto mix = [&](const void* d, size_t n) {
        for (size_t i = 0; i < n; i++) h = (h ^ ((const uint8_t*)d)[i]) * 1099511628211ull;
    };
    std::string norm = src.lexically_normal().generic_string();
    mix(norm.data(), norm.size());
    mix(&size, sizeof(size));
    mix(&mtime, sizeof(mtime));
    mix(&p, sizeof(p));
    const int kVersion = 1;
    mix(&kVersion, sizeof(kVersion));
    snprintf(key, sizeof(key), "%016llx", (unsigned long long)h);
    fs::path dir = fs::path(cacheDir);
    fs::create_directories(dir, ec);
    fs::path stem = dir / (src.stem().string() + "_" + key);
    auto listing = [&](int n) {
        std::vector<std::string> files;
        for (int i = 0; i < n; i++) files.push_back(stem.string() + "_" + std::to_string(i) + ".obj");
        return files;
    };
    {
        std::lock_guard<std::mutex> g(lock);
        std::ifstream done(stem.string() + ".txt");
        int n = -1;
        if (done >> n) {
            done.close();
            std::vector<std::string> files = n > 1 ? listing(n) : std::vector<std::string>{};
            bool complete = true;  // (the cache cleaner removes old files one by one: all pieces must be there)
            for (const std::string& f : files) complete &= fs::exists(f, ec);
            if (complete) {
                auto now = fs::file_time_type::clock::now();  // used now: kept by the cache cleaner
                fs::last_write_time(stem.string() + ".txt", now, ec);
                for (const std::string& f : files) fs::last_write_time(f, now, ec);
                return files;
            }
        }
    }
    // (computed outside the lock: parts decompose in parallel; two threads on the same file write the same result)
    std::vector<glm::vec3> V;
    std::vector<uint32_t> T;
    if (!loadMesh(meshPath, V, T, err)) return {};
    auto t0 = std::chrono::steady_clock::now();
    std::vector<Piece> pieces = decompose(V, T, p);
    std::lock_guard<std::mutex> g(lock);
    for (size_t i = 0; i < pieces.size() && pieces.size() > 1; i++) {
        std::ofstream o(stem.string() + "_" + std::to_string(i) + ".obj");
        for (const glm::vec3& v : pieces[i].verts) o << "v " << v.x << " " << v.y << " " << v.z << "\n";
        for (size_t t = 0; t + 2 < pieces[i].tris.size(); t += 3)
            o << "f " << pieces[i].tris[t] + 1 << " " << pieces[i].tris[t + 1] + 1 << " " << pieces[i].tris[t + 2] + 1 << "\n";
    }
    std::ofstream(stem.string() + ".txt") << pieces.size() << "\n";  // (last: marks the entry complete)
    float ms = std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - t0).count();
    printf("Collision: %s -> %zu convex piece(s) in %.0f ms\n", src.filename().string().c_str(), pieces.size(), ms);
    return pieces.size() > 1 ? listing((int)pieces.size()) : std::vector<std::string>{};
}

}  // namespace cdecomp
