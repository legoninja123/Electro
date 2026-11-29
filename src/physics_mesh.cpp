// Render meshes of the physics primitives (exactly the collision shapes MuJoCo uses).
#include "physics.h"

#include <algorithm>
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
        case ShapeType::Gear:  // (gears have their own mesh: buildGearMesh; this is the bounding cylinder)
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

// ------------------------------------------------------------------ gears
// Involute spur gear: pitch radius r = m z / 2, base radius rb = r cos(alpha), tip r + m, root r - 1.25 m.
// The tooth's half angle at radius rho (polar angle of its flank, measured from the tooth centre line) is
// psi + inv(alpha) - inv(acos(rb / rho)), where psi is half the tooth's angular thickness on the pitch circle
// (made a little thinner by the backlash) and inv(a) = tan(a) - a.
float gearPitchRadius(const GearParams& g) { return 0.5f * g.module * (float)g.teeth; }
float gearOuterRadius(const GearParams& g) { return gearPitchRadius(g) + g.module; }
float gearRootRadius(const GearParams& g) { return std::max(gearPitchRadius(g) - 1.25f * g.module, 0.3f * gearPitchRadius(g)); }
float gearSafeRpm(const GearParams& g, float timestep) {
    // At most a fifth of a tooth pitch per solver step.
    float perStep = 0.2f * 2.0f * kPi / (float)std::max(g.teeth, 1);
    return perStep / std::max(timestep, 1e-5f) * 60.0f / (2.0f * kPi);
}
bool gearsInterfere(const GearParams& a, const GearParams& b) {
    // Contact runs along the line of action between the two base-circle tangent points; a tip circle that
    // reaches past the other gear's tangent point touches it below its base circle.
    float alpha = 0.5f * (a.pressureAngle + b.pressureAngle) * kPi / 180.0f;
    float ra = gearPitchRadius(a), rb = gearPitchRadius(b);
    float lineLen = (ra + rb) * std::sin(alpha);
    auto reach = [&](const GearParams& g) {
        float r = gearPitchRadius(g), base = r * std::cos(alpha), tip = gearOuterRadius(g);
        return std::sqrt(std::max(tip * tip - base * base, 0.0f));
    };
    return reach(a) > lineLen + 1e-6f || reach(b) > lineLen + 1e-6f;
}

void gearClamp(GearParams& g) {
    g.teeth = std::clamp(g.teeth, 6, 300);
    g.module = std::clamp(g.module, 0.001f, 1.0f);
    g.thickness = std::clamp(g.thickness, 0.001f, 5.0f);
    g.pressureAngle = std::clamp(g.pressureAngle, 14.5f, 30.0f);
    g.backlash = std::clamp(g.backlash, 0.0f, 0.5f);
    g.bore = std::clamp(g.bore, 0.0f, gearRootRadius(g) * 0.8f);
    g.axleFriction = std::max(g.axleFriction, 0.0f);
}

namespace {
struct GearProfile {
    float r, rb, ra, rf, psi, invAlpha;
    float half(float rho) const {  // half angle of the tooth at radius rho (rho >= rb)
        float a = std::acos(std::clamp(rb / std::max(rho, 1e-9f), -1.0f, 1.0f));
        return psi + invAlpha - (std::tan(a) - a);
    }
};

GearProfile gearProfile(const GearParams& g) {
    GearProfile p;
    float alpha = g.pressureAngle * kPi / 180.0f;
    p.r = gearPitchRadius(g);
    p.rb = p.r * std::cos(alpha);
    p.rf = gearRootRadius(g);
    p.invAlpha = std::tan(alpha) - alpha;
    p.psi = kPi / (2.0f * g.teeth) - g.backlash * g.module / (4.0f * p.r);
    p.ra = gearOuterRadius(g);
    // Small tooth counts get pointed teeth: stop the tip where the tooth is still a little wide.
    float minHalf = 0.04f * kPi / g.teeth;
    if (p.half(p.ra) < minHalf) {
        float lo = std::max(p.rb, p.r), hi = p.ra;
        for (int i = 0; i < 40; i++) {
            float mid = 0.5f * (lo + hi);
            if (p.half(mid) < minHalf) hi = mid;
            else lo = mid;
        }
        p.ra = lo;
    }
    return p;
}

glm::vec2 polar(float rho, float ang) { return {rho * std::cos(ang), rho * std::sin(ang)}; }

// One tooth from radius rStart up to the tip, centred on angle c: the right flank going out, the tip arc, the
// left flank coming back (counter-clockwise around the gear).
void toothPoints(const GearProfile& p, float c, float rStart, int flankSamples, int tipSamples, std::vector<glm::vec2>& out,
                 std::vector<char>* corner) {
    float r0 = std::max(p.rb, rStart);
    auto add = [&](glm::vec2 v, bool sharp) {
        out.push_back(v);
        if (corner) corner->push_back(sharp);
    };
    if (rStart < p.rb) add(polar(rStart, c - p.half(p.rb)), true);  // radial part below the base circle
    for (int i = 0; i <= flankSamples; i++) {
        float rho = r0 + (p.ra - r0) * i / flankSamples;
        add(polar(rho, c - p.half(rho)), i == 0 || i == flankSamples);
    }
    float th = p.half(p.ra);
    for (int i = 1; i < tipSamples; i++) add(polar(p.ra, c - th + 2.0f * th * i / tipSamples), false);
    for (int i = flankSamples; i >= 0; i--) {
        float rho = r0 + (p.ra - r0) * i / flankSamples;
        add(polar(rho, c + p.half(rho)), i == 0 || i == flankSamples);
    }
    if (rStart < p.rb) add(polar(rStart, c + p.half(p.rb)), true);
}
}  // namespace

void gearToothOutline(const GearParams& g, std::vector<glm::vec2>& outline) {
    GearProfile p = gearProfile(g);
    outline.clear();
    // Reaches below the root circle so the tooth overlaps the hub cylinder (radius = root radius).
    float rIn = std::max(p.rf - 0.35f * g.module, p.rf * 0.75f);
    toothPoints(p, 0.0f, rIn, 7, 3, outline, nullptr);
}

void buildGearMesh(const GearParams& g, std::vector<float>& P, std::vector<float>& N) {
    P.clear();
    N.clear();
    GearProfile p = gearProfile(g);
    int z = g.teeth;
    float pitchAng = 2.0f * kPi / z;
    float h = 0.5f * g.thickness;
    // ---- outline: teeth joined by root arcs (star-shaped around the centre, polar angle increasing)
    std::vector<glm::vec2> o;
    std::vector<char> sharp;
    float rootStart = std::max(p.rb, p.rf);
    for (int k = 0; k < z; k++) {
        float c = pitchAng * k;
        toothPoints(p, c, p.rf, 8, 4, o, &sharp);
        float a0 = c + p.half(rootStart), a1 = c + pitchAng - p.half(rootStart);
        for (int i = 1; i < 4; i++) {
            o.push_back(polar(p.rf, a0 + (a1 - a0) * i / 4));
            sharp.push_back(false);
        }
    }
    size_t n = o.size();
    // ---- caps: each outline point joined to the bore circle at the same polar angle
    float bore = g.bore;
    auto boreAt = [&](glm::vec2 v) { return bore > 1e-5f ? glm::normalize(v) * bore : glm::vec2(0.0f); };
    for (int side = -1; side <= 1; side += 2) {
        float zz = side * h;
        for (size_t i = 0; i < n; i++) {
            glm::vec2 a = o[i], b = o[(i + 1) % n], ia = boreAt(a), ib = boreAt(b);
            glm::vec2 tri[2][3] = {{ia, a, b}, {ia, b, ib}};
            for (int t = 0; t < 2; t++) {
                if (t == 1 && bore <= 1e-5f) break;
                glm::vec2* q = tri[t];
                if (side < 0) std::swap(q[1], q[2]);  // CCW seen from below
                for (int k = 0; k < 3; k++) {
                    push(P, q[k].x, q[k].y, zz);
                    push(N, 0.0f, 0.0f, (float)side);
                }
            }
        }
    }
    // ---- outer wall: smooth along the flanks, sharp at the tip / root corners
    std::vector<glm::vec2> segN(n);
    for (size_t i = 0; i < n; i++) {
        glm::vec2 d = o[(i + 1) % n] - o[i];
        float l = glm::length(d);
        segN[i] = l > 1e-9f ? glm::vec2(d.y, -d.x) / l : glm::vec2(0.0f);
    }
    auto vertexN = [&](size_t i, size_t seg) {  // normal at corner i for segment seg (seg is i or i - 1)
        size_t prev = (i + n - 1) % n;
        glm::vec2 other = seg == i ? segN[prev] : segN[i];
        glm::vec2 own = segN[seg];
        if (!sharp[i] && glm::dot(own, other) > 0.85f) {
            glm::vec2 s = own + other;
            float l = glm::length(s);
            if (l > 1e-6f) return s / l;
        }
        return own;
    };
    for (size_t i = 0; i < n; i++) {
        size_t j = (i + 1) % n;
        glm::vec2 ni = vertexN(i, i), nj = vertexN(j, i);
        glm::vec3 a(o[i], -h), b(o[j], -h), c(o[j], h), d(o[i], h);
        glm::vec3 na(ni, 0.0f), nb(nj, 0.0f);
        const glm::vec3 vs[6] = {a, b, c, a, c, d}, ns[6] = {na, nb, nb, na, nb, na};
        for (int k = 0; k < 6; k++) {
            push(P, vs[k].x, vs[k].y, vs[k].z);
            push(N, ns[k].x, ns[k].y, ns[k].z);
        }
    }
    // ---- bore wall (facing the axis)
    if (bore > 1e-5f) {
        const int seg = 32;
        for (int s = 0; s < seg; s++) {
            float t0 = 2.0f * kPi * s / seg, t1 = 2.0f * kPi * (s + 1) / seg;
            glm::vec2 u0(std::cos(t0), std::sin(t0)), u1(std::cos(t1), std::sin(t1));
            glm::vec3 a(u0 * bore, -h), b(u1 * bore, -h), c(u1 * bore, h), d(u0 * bore, h);
            const glm::vec3 vs[6] = {a, c, b, a, d, c};
            const glm::vec2 ns[6] = {-u0, -u1, -u1, -u0, -u0, -u1};
            for (int k = 0; k < 6; k++) {
                push(P, vs[k].x, vs[k].y, vs[k].z);
                push(N, ns[k].x, ns[k].y, 0.0f);
            }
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
