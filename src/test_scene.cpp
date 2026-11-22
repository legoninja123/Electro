// Procedural benchmark scene: a grid of displaced high-poly rocks on a ground plane.
#include "scene.h"
#include "textures.h"

#include <glm/gtc/matrix_transform.hpp>

#include <algorithm>
#include <cmath>
#include <map>

static float hash3(int x, int y, int z, int seed) {
    uint32_t h = (uint32_t)(x * 73856093) ^ (uint32_t)(y * 19349663) ^ (uint32_t)(z * 83492791) ^ (uint32_t)(seed * 2654435761u);
    h ^= h >> 13;
    h *= 0x5bd1e995;
    h ^= h >> 15;
    return (float)(h & 0xffffff) / (float)0xffffff;
}

static float valueNoise(glm::vec3 p, int seed) {
    glm::vec3 i = glm::floor(p), f = p - i;
    glm::vec3 u = f * f * (3.0f - 2.0f * f);
    int x = (int)i.x, y = (int)i.y, z = (int)i.z;
    float r = 0;
    for (int dz = 0; dz < 2; dz++)
        for (int dy = 0; dy < 2; dy++)
            for (int dx = 0; dx < 2; dx++) {
                float w = (dx ? u.x : 1 - u.x) * (dy ? u.y : 1 - u.y) * (dz ? u.z : 1 - u.z);
                r += w * hash3(x + dx, y + dy, z + dz, seed);
            }
    return r * 2.0f - 1.0f;
}

static void makeRock(int subdiv, int seed, std::vector<float>& outPos, std::vector<float>& outNrm) {
    const float t = (1.0f + std::sqrt(5.0f)) / 2.0f;
    std::vector<glm::vec3> v = {{-1, t, 0}, {1, t, 0}, {-1, -t, 0}, {1, -t, 0}, {0, -1, t}, {0, 1, t},
                                {0, -1, -t}, {0, 1, -t}, {t, 0, -1}, {t, 0, 1}, {-t, 0, -1}, {-t, 0, 1}};
    std::vector<glm::uvec3> f = {{0, 11, 5}, {0, 5, 1},  {0, 1, 7},   {0, 7, 10}, {0, 10, 11}, {1, 5, 9}, {5, 11, 4},
                                 {11, 10, 2}, {10, 7, 6}, {7, 1, 8},  {3, 9, 4},  {3, 4, 2},   {3, 2, 6}, {3, 6, 8},
                                 {3, 8, 9},  {4, 9, 5},  {2, 4, 11}, {6, 2, 10}, {8, 6, 7},   {9, 8, 1}};
    for (auto& p : v) p = glm::normalize(p);
    for (int s = 0; s < subdiv; s++) {
        std::map<uint64_t, uint32_t> mid;
        auto midpoint = [&](uint32_t a, uint32_t b) {
            uint64_t key = a < b ? ((uint64_t)a << 32 | b) : ((uint64_t)b << 32 | a);
            auto it = mid.find(key);
            if (it != mid.end()) return it->second;
            v.push_back(glm::normalize(v[a] + v[b]));
            return mid[key] = (uint32_t)v.size() - 1;
        };
        std::vector<glm::uvec3> nf;
        nf.reserve(f.size() * 4);
        for (auto& tri : f) {
            uint32_t a = midpoint(tri.x, tri.y), b = midpoint(tri.y, tri.z), c = midpoint(tri.z, tri.x);
            nf.push_back({tri.x, a, c});
            nf.push_back({tri.y, b, a});
            nf.push_back({tri.z, c, b});
            nf.push_back({a, b, c});
        }
        f.swap(nf);
    }
    for (auto& p : v) {
        float d = 0.18f * valueNoise(p * 1.7f, seed) + 0.07f * valueNoise(p * 5.0f, seed + 1) +
                  0.025f * valueNoise(p * 14.0f, seed + 2);
        p *= 1.0f + d;
    }
    std::vector<glm::vec3> n(v.size(), glm::vec3(0));
    for (auto& tri : f) {
        glm::vec3 fn = glm::cross(v[tri.y] - v[tri.x], v[tri.z] - v[tri.x]);
        n[tri.x] += fn;
        n[tri.y] += fn;
        n[tri.z] += fn;
    }
    outPos.clear();
    outNrm.clear();
    outPos.reserve(f.size() * 9);
    outNrm.reserve(f.size() * 9);
    for (auto& tri : f)
        for (uint32_t idx : {tri.x, tri.y, tri.z}) {
            glm::vec3 nn = glm::normalize(n[idx]);
            outPos.insert(outPos.end(), {v[idx].x, v[idx].y, v[idx].z});
            outNrm.insert(outNrm.end(), {nn.x, nn.y, nn.z});
        }
}

static void makeGround(float size, int cells, std::vector<float>& pos, std::vector<float>& nrm, std::vector<float>& uv) {
    for (int y = 0; y < cells; y++)
        for (int x = 0; x < cells; x++) {
            float x0 = -size + 2 * size * x / cells, x1 = -size + 2 * size * (x + 1) / cells;
            float y0 = -size + 2 * size * y / cells, y1 = -size + 2 * size * (y + 1) / cells;
            float quad[6][3] = {{x0, y0, 0}, {x1, y0, 0}, {x1, y1, 0}, {x0, y0, 0}, {x1, y1, 0}, {x0, y1, 0}};
            for (auto& q : quad) {
                pos.insert(pos.end(), {q[0], q[1], q[2]});
                nrm.insert(nrm.end(), {0.0f, 0.0f, 1.0f});
                uv.insert(uv.end(), {q[0] / 4.0f, q[1] / 4.0f});  // one tile texture per 4 m
            }
        }
}

// Stone tiles with grout: colour + normal map, generated so the renderer can be tested without Blender.
static void makeTileTextures(TextureManager& textures) {
    const uint32_t N = 512;
    std::vector<uint8_t> color(N * N * 4), normal(N * N * 4);
    std::vector<float> height(N * N);
    for (uint32_t y = 0; y < N; y++)
        for (uint32_t x = 0; x < N; x++) {
            float u = (float)x / N * 4.0f, v = (float)y / N * 4.0f;  // 4x4 tiles per texture
            float fu = u - std::floor(u), fv = v - std::floor(v);
            float edge = std::min(std::min(fu, 1.0f - fu), std::min(fv, 1.0f - fv));
            float grout = 1.0f - std::clamp((edge - 0.02f) / 0.03f, 0.0f, 1.0f);
            int tx = (int)u, ty = (int)v;
            float tone = 0.85f + 0.3f * hash3(tx, ty, 0, 77) + 0.08f * valueNoise(glm::vec3(u * 6, v * 6, 0), 5);
            height[y * N + x] = (1.0f - grout) * (0.6f + 0.05f * valueNoise(glm::vec3(u * 10, v * 10, 1), 9));
            glm::vec3 c = glm::mix(glm::vec3(0.46f, 0.43f, 0.40f) * tone, glm::vec3(0.18f, 0.17f, 0.16f), grout);
            uint8_t* p = &color[(y * N + x) * 4];
            for (int k = 0; k < 3; k++) p[k] = (uint8_t)std::clamp(std::pow(c[k], 1.0f / 2.2f) * 255.0f, 0.0f, 255.0f);
            p[3] = 255;
        }
    for (uint32_t y = 0; y < N; y++)
        for (uint32_t x = 0; x < N; x++) {
            float hx = height[y * N + (x + 1) % N] - height[y * N + (x + N - 1) % N];
            float hy = height[((y + 1) % N) * N + x] - height[((y + N - 1) % N) * N + x];
            glm::vec3 n = glm::normalize(glm::vec3(-hx * 6.0f, -hy * 6.0f, 1.0f));
            uint8_t* p = &normal[(y * N + x) * 4];
            for (int k = 0; k < 3; k++) p[k] = (uint8_t)((n[k] * 0.5f + 0.5f) * 255.0f);
            p[3] = 255;
        }
    textures.upload(1000, N, N, TEX_SRGB8, color.data(), 0);
    textures.upload(1001, N, N, TEX_UNORM8, normal.data(), 0);
}

void loadTestScene(Scene& scene, TextureManager& textures, int grid, int subdiv) {
    makeTileTextures(textures);
    const Material mats[4] = {
        {{0.55f, 0.45f, 0.38f, 1}, 0.0f, 0.75f, {0, 0, 0}, 0},
        {{0.90f, 0.62f, 0.25f, 1}, 1.0f, 0.30f, {0, 0, 0}, 0},
        {{0.30f, 0.42f, 0.55f, 1}, 0.0f, 0.45f, {0, 0, 0}, 0},
        {{0.85f, 0.85f, 0.88f, 1}, 1.0f, 0.12f, {0, 0, 0}, 0},
    };
    for (uint32_t i = 0; i < 4; i++) {
        std::vector<float> p, n;
        makeRock(subdiv, (int)i * 7 + 3, p, n);
        scene.submitMesh(1 + i, mats[i], std::move(p), std::move(n));
    }
    {
        std::vector<float> p, n, uv;
        makeGround(400.0f, 96, p, n, uv);
        Material ground{{1.0f, 1.0f, 1.0f, 1}, 0.0f, 0.75f, {0, 0, 0}, 0};
        ground.texBase = 1000;
        ground.texNormal = 1001;
        scene.submitMesh(100, ground, std::move(p), std::move(n), std::move(uv));
    }
    std::vector<InstanceDesc> inst;
    inst.push_back({0, 100, glm::mat4(1.0f)});
    uint32_t id = 1;
    for (int y = 0; y < grid; y++)
        for (int x = 0; x < grid; x++) {
            float s = 0.7f + 0.6f * hash3(x, y, 0, 11);
            glm::mat4 m = glm::translate(glm::mat4(1.0f), glm::vec3((x - grid / 2) * 3.2f, (y - grid / 2) * 3.2f, s * 0.9f));
            m = glm::rotate(m, hash3(x, y, 1, 5) * 6.283f, glm::normalize(glm::vec3(0.3f, 0.2f, 1.0f)));
            m = glm::scale(m, glm::vec3(s));
            inst.push_back({id++, 1u + (uint32_t)((x * 7 + y * 3) % 4), m});
        }
    scene.setInstances(std::move(inst));
}
