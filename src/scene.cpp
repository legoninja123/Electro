#include "scene.h"

#include "textures.h"

#include <meshoptimizer.h>
#include "clusterlod.h"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>

// ------------------------------------------------------------------ thread pool
void ThreadPool::start(unsigned count) {
    for (unsigned i = 0; i < count; i++) {
        workers.emplace_back([this] {
            for (;;) {
                std::function<void()> job;
                {
                    std::unique_lock lock(mtx);
                    cv.wait(lock, [this] { return quit || !jobs.empty(); });
                    if (quit && jobs.empty()) return;
                    job = std::move(jobs.front());
                    jobs.pop_front();
                }
                job();
            }
        });
    }
}

void ThreadPool::stop() {
    {
        std::lock_guard lock(mtx);
        quit = true;
    }
    cv.notify_all();
    for (auto& t : workers) t.join();
    workers.clear();
}

void ThreadPool::push(std::function<void()> job) {
    {
        std::lock_guard lock(mtx);
        jobs.push_back(std::move(job));
    }
    cv.notify_one();
}

// ------------------------------------------------------------------ scene
static constexpr size_t kMaxVertices = 64;
static constexpr size_t kMaxTriangles = 124;

void Scene::init(VkContext* c, TextureManager* t) {
    ctx = c;
    textures = t;
    unsigned n = std::max(1u, std::thread::hardware_concurrency() - 1);
    pool.start(n);
}

void Scene::destroy() {
    pool.stop();
    for (auto& [id, m] : meshes) {
        ctx->destroyBuffer(m.vertices);
        ctx->destroyBuffer(m.meshletVertices);
        ctx->destroyBuffer(m.meshletTriangles);
        ctx->destroyBuffer(m.meshlets);
    }
    meshes.clear();
    for (auto& g : garbage) ctx->destroyBuffer(g.second);
    garbage.clear();
    for (auto& s : slots) {
        ctx->destroyBuffer(s.meshes);
        ctx->destroyBuffer(s.instances);
        ctx->destroyBuffer(s.tasks);
        ctx->destroyBuffer(s.transTasks);
        ctx->destroyBuffer(s.maskTasks);
    }
}

void Scene::buildMesh(BuiltMesh& out, const std::vector<float>& pos, const std::vector<float>& nrm,
                      const std::vector<float>& uv) {
    size_t corners = pos.size() / 3;
    if (corners < 3) return;
    std::vector<GpuVertex> stream(corners);
    for (size_t i = 0; i < corners; i++) {
        memcpy(stream[i].pos, &pos[i * 3], 12);
        memcpy(stream[i].nrm, &nrm[i * 3], 12);
        if (uv.size() >= (i + 1) * 2) memcpy(stream[i].uv, &uv[i * 2], 8);
        else stream[i].uv[0] = stream[i].uv[1] = 0.0f;
    }
    // Weld identical corners (same position + normal) into shared vertices.
    std::vector<unsigned> remap(corners);
    size_t unique = meshopt_generateVertexRemap(remap.data(), nullptr, corners, stream.data(), corners, sizeof(GpuVertex));
    std::vector<GpuVertex> verts(unique);
    meshopt_remapVertexBuffer(verts.data(), stream.data(), corners, sizeof(GpuVertex), remap.data());
    std::vector<unsigned> indices(corners);
    meshopt_remapIndexBuffer(indices.data(), nullptr, corners, remap.data());
    meshopt_optimizeVertexCache(indices.data(), indices.data(), corners, unique);
    meshopt_optimizeVertexFetch(verts.data(), indices.data(), corners, verts.data(), unique, sizeof(GpuVertex));

    // ---- Nanite-style cluster LOD DAG (meshoptimizer clusterlod)
    clodConfig config = clodDefaultConfig(kMaxTriangles);
    config.max_vertices = kMaxVertices;
    config.min_triangles = kMaxTriangles / 3;
    // Count normal deviation fully in the LOD error: shading (highlights on shiny metals) must not change
    // when a coarser cluster is chosen, not just the silhouette.
    config.simplify_error_clamped = false;
    static const float attributeWeights[5] = {1.0f, 1.0f, 1.0f, 0.5f, 0.5f};  // normal xyz, uv
    clodMesh mesh{};
    mesh.indices = indices.data();
    mesh.index_count = indices.size();
    mesh.vertex_count = unique;
    mesh.vertex_positions = &verts[0].pos[0];
    mesh.vertex_positions_stride = sizeof(GpuVertex);
    mesh.vertex_attributes = &verts[0].nrm[0];
    mesh.vertex_attributes_stride = sizeof(GpuVertex);
    mesh.attribute_weights = attributeWeights;
    mesh.attribute_count = 5;
    mesh.attribute_protect_mask = 31;  // keep hard-edge normal seams and UV seams intact

    struct PendingCluster {
        int refined;
        uint32_t level;
        clodBounds parent;
    };
    std::vector<clodGroup> groups;
    std::vector<PendingCluster> pending;
    std::vector<unsigned> mlVerts;
    std::vector<unsigned char> mlTris;
    unsigned localVerts[256];
    unsigned char localTris[kMaxTriangles * 3];
    uint32_t maxLevel = 0;

    clodBuild(config, mesh, [&](clodGroup group, const clodCluster* clusters, size_t count) -> int {
        int groupId = (int)groups.size();
        groups.push_back(group);
        maxLevel = std::max(maxLevel, (uint32_t)group.depth);
        for (size_t i = 0; i < count; i++) {
            const clodCluster& c = clusters[i];
            size_t triCount = c.index_count / 3;
            size_t vc = clodLocalIndices(localVerts, localTris, c.indices, c.index_count);
            meshopt_Bounds b = meshopt_computeMeshletBounds(localVerts, localTris, triCount, &verts[0].pos[0], unique,
                                                            sizeof(GpuVertex));
            GpuMeshlet g{};
            memcpy(g.center, b.center, 12);
            g.radius = b.radius;
            memcpy(g.coneApex, b.cone_apex, 12);
            g.coneCutoff = b.cone_cutoff;
            memcpy(g.coneAxis, b.cone_axis, 12);
            g.vertexOffset = (uint32_t)mlVerts.size();
            g.triangleOffset = (uint32_t)mlTris.size();
            g.counts = (uint32_t)vc | ((uint32_t)triCount << 8) | ((uint32_t)group.depth << 16);
            mlVerts.insert(mlVerts.end(), localVerts, localVerts + vc);
            mlTris.insert(mlTris.end(), localTris, localTris + triCount * 3);
            while (mlTris.size() % 4) mlTris.push_back(0);  // keep every meshlet 4-byte aligned
            out.meshlets.push_back(g);
            pending.push_back({c.refined, (uint32_t)group.depth, group.simplified});
        }
        return groupId;
    });

    // Resolve LOD bounds now that every group is known.
    for (size_t i = 0; i < out.meshlets.size(); i++) {
        GpuMeshlet& g = out.meshlets[i];
        const PendingCluster& p = pending[i];
        memcpy(g.parentSphere, p.parent.center, 12);
        g.parentSphere[3] = p.parent.radius;
        g.parentError = p.parent.error;
        if (p.refined < 0) {
            memcpy(g.selfSphere, g.center, 12);
            g.selfSphere[3] = g.radius;
            g.selfError = 0.0f;
        } else {
            const clodBounds& sb = groups[p.refined].simplified;
            memcpy(g.selfSphere, sb.center, 12);
            g.selfSphere[3] = sb.radius;
            g.selfError = sb.error;
        }
    }

    glm::vec3 bmin(1e30f), bmax(-1e30f);
    for (auto& v : verts) {
        glm::vec3 p(v.pos[0], v.pos[1], v.pos[2]);
        bmin = glm::min(bmin, p);
        bmax = glm::max(bmax, p);
    }
    out.sphere = glm::vec4((bmin + bmax) * 0.5f, glm::length(bmax - bmin) * 0.5f);
    out.vertices = std::move(verts);
    out.meshletVertices = std::move(mlVerts);
    out.meshletTriangles.resize((mlTris.size() + 3) / 4);
    memcpy(out.meshletTriangles.data(), mlTris.data(), mlTris.size());
    out.triangleCount = (uint32_t)(corners / 3);
    out.lodLevels = maxLevel + 1;
}

void Scene::submitMesh(uint32_t meshId, const Material& mat, std::vector<float> positions, std::vector<float> normals,
                       std::vector<float> uvs) {
    uint64_t gen = ++generations[meshId];
    pending++;
    pool.push([this, meshId, gen, mat, p = std::move(positions), n = std::move(normals), u = std::move(uvs)]() {
        BuiltMesh bm;
        bm.meshId = meshId;
        bm.generation = gen;
        bm.mat = mat;
        buildMesh(bm, p, n, u);
        if (meshId < kAppMeshBase) {
            bm.collision = std::make_shared<CollisionShape>();
            buildCollisionShape(p, *bm.collision);
        }
        std::lock_guard lock(doneMtx);
        done.push_back(std::move(bm));
    });
}

void Scene::retire(MeshGpu& m) {
    garbage.push_back({currentFrame, m.vertices});
    garbage.push_back({currentFrame, m.meshletVertices});
    garbage.push_back({currentFrame, m.meshletTriangles});
    garbage.push_back({currentFrame, m.meshlets});
    m = MeshGpu{};
}

void Scene::removeMesh(uint32_t meshId) {
    generations[meshId]++;  // drop in-flight builds
    auto it = meshes.find(meshId);
    if (it != meshes.end()) {
        retire(it->second);
        meshes.erase(it);
        bump();
    }
    if (collisions.erase(meshId)) collisionVersion_++;
}

void Scene::setInstances(std::vector<InstanceDesc> list) {
    // Blender re-sends the full list on many edits: nothing to do when it did not change.
    if (list.size() == instances.size()) {
        bool same = true;
        for (size_t i = 0; same && i < list.size(); i++)
            same = list[i].id == instances[i].id && list[i].meshId == instances[i].meshId &&
                   memcmp(&list[i].model, &instances[i].model, sizeof(glm::mat4)) == 0;
        if (same) return;
    }
    prevModels.clear();
    for (auto& i : instances) prevModels[i.id] = i.model;
    instances = std::move(list);
    collisionVersion_++;
    motionSettleFrames = 2;  // update() of this frame -> 1 (render with prev), next frame -> 0 (settle)
    bump();
}

glm::vec4 Scene::worldSphere(const InstanceDesc& i) const {
    auto it = meshes.find(i.meshId);
    if (it == meshes.end()) return glm::vec4(glm::vec3(i.model[3]), 1.0f);
    glm::vec4 sp = it->second.sphere;
    glm::mat3 m3(i.model);
    float s = std::max(glm::length(m3[0]), std::max(glm::length(m3[1]), glm::length(m3[2])));
    return glm::vec4(glm::vec3(i.model * glm::vec4(glm::vec3(sp), 1.0f)), std::max(sp.w * s, 0.01f));
}

void Scene::setDynamicInstances(std::vector<InstanceDesc> list) {
    bool sameSet = list.size() == dynInstances.size();
    for (size_t i = 0; sameSet && i < list.size(); i++) {
        const InstanceDesc &a = list[i], &b = dynInstances[i];
        sameSet = a.id == b.id && a.meshId == b.meshId && a.hasMaterial == b.hasMaterial && a.color == b.color &&
                  a.roughness == b.roughness && a.metallic == b.metallic;  // a new look needs the full rebuild
    }
    static const bool forceFull = getenv("BRT_FULL_REBUILD") != nullptr;  // A/B testing of the fast path
    if (sameSet && !forceFull) {
        // Transforms only: the GPU arrays are patched in place (no rebuild), shadow / culling caches stay valid.
        for (size_t i = 0; i < list.size(); i++) {
            dynPrevModels[i] = dynInstances[i].model;
            if (memcmp(&dynInstances[i].model, &list[i].model, sizeof(glm::mat4)) != 0) {
                movedSpheres.push_back(worldSphere(dynInstances[i]));
                movedSpheres.push_back(worldSphere(list[i]));
            }
        }
        dynInstances = std::move(list);
        dynSettleFrames = 2;
        xformVersion_++;
        return;
    }
    if (sameSet) {  // (A/B testing only) the previous path: rebuild + re-upload every instance
        for (size_t i = 0; i < list.size(); i++) dynPrevModels[i] = dynInstances[i].model;
        dynInstances = std::move(list);
        dynSettleFrames = 2;
        version_++;
        return;
    }
    for (const InstanceDesc& i : dynInstances) movedSpheres.push_back(worldSphere(i));
    for (const InstanceDesc& i : list) movedSpheres.push_back(worldSphere(i));
    dynInstances = std::move(list);
    dynPrevModels.resize(dynInstances.size());
    for (size_t i = 0; i < dynInstances.size(); i++) dynPrevModels[i] = dynInstances[i].model;
    dynSettleFrames = 2;
    bump();
}

void Scene::updateDynamicGpu() {
    for (size_t i = 0; i < dynInstances.size() && i < dynGpuIndex.size(); i++) {
        int32_t gi = dynGpuIndex[i];
        if (gi < 0) continue;
        const InstanceDesc& inst = dynInstances[i];
        auto mit = meshes.find(inst.meshId);
        if (mit == meshes.end()) continue;
        GpuInstance& g = cpuInstances[gi];
        g.model = inst.model;
        g.prevModel = dynPrevModels[i];
        glm::mat3 m3(inst.model);
        glm::mat3 nm = glm::transpose(glm::inverse(m3));
        memcpy(g.normalMatrix, &nm[0][0], sizeof(g.normalMatrix));
        float sx = glm::length(m3[0]), sy = glm::length(m3[1]), sz = glm::length(m3[2]);
        float smax = std::max(sx, std::max(sy, sz)), smin = std::min(sx, std::min(sy, sz));
        g.maxScale = smax;
        g.flags &= ~(INST_MIRRORED | INST_NONUNIFORM);
        if (glm::determinant(m3) < 0.0f) g.flags |= INST_MIRRORED;
        if (smin <= 0.0f || smax / smin > 1.001f) g.flags |= INST_NONUNIFORM;
        const glm::vec4& sp = mit->second.sphere;
        g.boundsSphere = glm::vec4(glm::vec3(inst.model * glm::vec4(glm::vec3(sp), 1.0f)), sp.w * smax);
        if (i < dynTransGroup.size() && dynTransGroup[i] >= 0) transGroups[dynTransGroup[i]].center = glm::vec3(g.boundsSphere);
    }
    cpuXformVersion = xformVersion_;
}

void Scene::clear() {
    for (auto& [id, m] : meshes) retire(m);
    meshes.clear();
    for (auto& [id, g] : generations) g++;
    instances.clear();
    prevModels.clear();
    dynInstances.clear();
    dynPrevModels.clear();
    collisions.clear();
    collisionVersion_++;
    clears_++;
    bump();
}

void Scene::update(uint64_t frameIndex) {
    currentFrame = frameIndex;

    // After one frame with motion vectors for moved objects, settle prev = current.
    if (motionSettleFrames > 0 && --motionSettleFrames == 0) {
        prevModels.clear();
        version_++;
    }
    if (dynSettleFrames > 0 && --dynSettleFrames == 0) {
        for (size_t i = 0; i < dynInstances.size(); i++) dynPrevModels[i] = dynInstances[i].model;
        xformVersion_++;
    }

    std::vector<BuiltMesh> ready;
    {
        std::lock_guard lock(doneMtx);
        ready.swap(done);
    }
    for (auto& bm : ready) {
        pending--;
        if (generations[bm.meshId] != bm.generation) continue;  // stale
        auto it = meshes.find(bm.meshId);
        if (it != meshes.end()) retire(it->second);
        MeshGpu& m = meshes[bm.meshId];
        m.mat = bm.mat;
        if (bm.collision) {
            collisions[bm.meshId] = bm.collision;
            collisionVersion_++;
        }
        if (bm.meshlets.empty()) {
            bump();
            continue;
        }
        const VkBufferUsageFlags u = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
        std::vector<UploadRequest> reqs = {
            {bm.vertices.data(), bm.vertices.size() * sizeof(GpuVertex), u, &m.vertices},
            {bm.meshletVertices.data(), bm.meshletVertices.size() * 4, u, &m.meshletVertices},
            {bm.meshletTriangles.data(), bm.meshletTriangles.size() * 4, u, &m.meshletTriangles},
            {bm.meshlets.data(), bm.meshlets.size() * sizeof(GpuMeshlet), u, &m.meshlets},
        };
        ctx->uploadBuffers(reqs);
        m.meshletCount = (uint32_t)bm.meshlets.size();
        m.sphere = bm.sphere;
        m.triangleCount = bm.triangleCount;
        bump();
    }

    // Free buffers no frame in flight can still reference.
    auto it = std::remove_if(garbage.begin(), garbage.end(), [&](auto& g) {
        if (g.first + kSlots + 1 <= frameIndex) {
            ctx->destroyBuffer(g.second);
            return true;
        }
        return false;
    });
    garbage.erase(it, garbage.end());
}

void Scene::rebuildCpuArrays() {
    cpuMeshes.clear();
    cpuInstances.clear();
    cpuTasks.clear();
    transGroups.clear();
    cpuMaskTasks.clear();
    totalTris = 0;
    totalClusterCount = 0;
    std::unordered_map<uint32_t, uint32_t> tableIndex;
    glm::vec3 wmin(1e30f), wmax(-1e30f);
    for (auto& [id, m] : meshes) {
        if (m.meshletCount == 0) continue;
        tableIndex[id] = (uint32_t)cpuMeshes.size();
        cpuMeshes.push_back({m.vertices.address, m.meshletVertices.address, m.meshletTriangles.address,
                             m.meshlets.address, m.meshletCount, m.triangleCount});
    }
    size_t staticCount = instances.size();
    dynGpuIndex.assign(dynInstances.size(), -1);
    dynTransGroup.assign(dynInstances.size(), -1);
    dynFirstGpu = -1;
    for (size_t ii = 0; ii < staticCount + dynInstances.size(); ii++) {
        bool dyn = ii >= staticCount;
        const InstanceDesc& inst = dyn ? dynInstances[ii - staticCount] : instances[ii];
        auto ti = tableIndex.find(inst.meshId);
        if (ti == tableIndex.end()) continue;
        const MeshGpu& m = meshes[inst.meshId];
        GpuInstance g{};
        g.model = inst.model;
        if (dyn) {
            g.prevModel = dynPrevModels[ii - staticCount];
        } else {
            auto pm = prevModels.find(inst.id);
            g.prevModel = pm != prevModels.end() ? pm->second : inst.model;
        }
        glm::mat3 m3(inst.model);
        glm::mat3 nm = glm::transpose(glm::inverse(m3));
        memcpy(g.normalMatrix, &nm[0][0], sizeof(g.normalMatrix));
        float sx = glm::length(m3[0]), sy = glm::length(m3[1]), sz = glm::length(m3[2]);
        float smax = std::max(sx, std::max(sy, sz)), smin = std::min(sx, std::min(sy, sz));
        g.maxScale = smax;
        g.flags = 0;
        if (glm::determinant(m3) < 0.0f) g.flags |= INST_MIRRORED;
        if (smin <= 0.0f || smax / smin > 1.001f) g.flags |= INST_NONUNIFORM;
        if (m.mat.flags & MAT_DOUBLE_SIDED) g.flags |= INST_DOUBLE_SIDED;
        g.baseColor = inst.hasMaterial ? inst.color : m.mat.baseColor;
        g.metallic = inst.hasMaterial ? inst.metallic : m.mat.metallic;
        g.roughness = inst.hasMaterial ? inst.roughness : m.mat.roughness;
        g.emission = m.mat.emission;
        g.texBase = textures->slot(m.mat.texBase);
        g.texMetal = textures->slot(m.mat.texMetal);
        g.texRough = textures->slot(m.mat.texRough);
        g.texNormal = textures->slot(m.mat.texNormal);
        g.texEmission = textures->slot(m.mat.texEmission);
        g.texChannels = m.mat.texChannels;
        g.normalStrength = m.mat.normalStrength;
        g.transmission = std::clamp(m.mat.transmission, 0.0f, 1.0f);
        g.ior = std::max(m.mat.ior, 1.0f);
        g.alphaCutoff = m.mat.alphaMode == ALPHA_CLIP ? 0.5f : 0.0f;
        if (m.mat.alphaFromTexture) g.flags |= INST_ALPHA_TEX;
        if (g.alphaCutoff > 0.0f) g.flags |= INST_ALPHA_CLIP;
        if (m.mat.normalFlipY) g.flags |= INST_NORMAL_FLIP_Y;
        g.roughRemap = m.mat.roughRemap;
        g.uvTransform = m.mat.uvTransform;
        if (std::binary_search(emitterMeshes.begin(), emitterMeshes.end(), inst.meshId)) g.flags |= INST_EMITTER_LIGHT;
        g.texAlpha = m.mat.alphaFromTexture ? textures->slot(m.mat.texAlpha) : -1;
        g.alphaChannel = std::min(m.mat.alphaChannel, 3u);
        if (m.mat.transparent()) g.flags |= INST_TRANSPARENT;
        g.meshIndex = ti->second;
        g.boundsSphere = glm::vec4(glm::vec3(inst.model * glm::vec4(glm::vec3(m.sphere), 1.0f)), m.sphere.w * smax);
        uint32_t gi = (uint32_t)cpuInstances.size();
        cpuInstances.push_back(g);
        if (dyn) {
            dynGpuIndex[ii - staticCount] = (int32_t)gi;
            if (dynFirstGpu < 0) dynFirstGpu = (int32_t)gi;
            if (g.flags & INST_TRANSPARENT) dynTransGroup[ii - staticCount] = (int32_t)transGroups.size();
        }
        if (g.flags & (INST_TRANSPARENT | INST_ALPHA_CLIP))
            for (uint32_t s = 0; s < m.meshletCount; s += 32) cpuMaskTasks.push_back({gi, s});
        if (g.flags & INST_TRANSPARENT) {
            // Drawn separately after lighting (sorted every frame); not in shadows / GI voxels.
            transGroups.push_back({gi, m.meshletCount, glm::vec3(g.boundsSphere)});
        } else {
            for (uint32_t s = 0; s < m.meshletCount; s += 32) cpuTasks.push_back({gi, s});
        }
        totalTris += m.triangleCount;
        totalClusterCount += m.meshletCount;
        if (dyn) continue;  // physics objects (and their ground) stay out of the scene bounds
        glm::vec3 c = glm::vec3(inst.model * glm::vec4(glm::vec3(m.sphere), 1.0f));
        float r = m.sphere.w * smax;
        wmin = glm::min(wmin, c - r);
        wmax = glm::max(wmax, c + r);
    }
    if (wmax.x >= wmin.x) {
        boundsCenter = (wmin + wmax) * 0.5f;
        boundsRadius = std::max(glm::length(wmax - wmin) * 0.5f, 0.01f);
    } else {
        boundsRadius = 0.0f;
    }
    cpuVersion = version_;
    cpuXformVersion = xformVersion_;
}

void Scene::ensure(Buffer& b, size_t bytes) {
    bytes = std::max<size_t>(bytes, 256);
    if (b.buffer && b.size >= bytes) return;
    ctx->destroyBuffer(b);  // safe: this slot's previous frame has completed
    b = ctx->createBuffer(bytes + bytes / 2, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, MemType::Upload);
}

void Scene::setEmitterMeshes(std::vector<uint32_t> ids) {
    std::sort(ids.begin(), ids.end());
    if (ids == emitterMeshes) return;
    emitterMeshes = std::move(ids);
    markDirty();
}

SceneGpuView Scene::prepare(uint32_t slot, const glm::vec3& camPos) {
    auto tPrep = std::chrono::high_resolution_clock::now();
    struct PrepTimer {
        float& out;
        std::chrono::high_resolution_clock::time_point t;
        ~PrepTimer() { out = std::chrono::duration<float, std::milli>(std::chrono::high_resolution_clock::now() - t).count(); }
    } prepTimer{prepareMs, tPrep};
    SlotBuffers& s = slots[slot];
    if (s.version != version_) {
        if (cpuVersion != version_) rebuildCpuArrays();
        if (cpuXformVersion != xformVersion_) updateDynamicGpu();
        size_t mb = cpuMeshes.size() * sizeof(GpuMesh);
        size_t ib = cpuInstances.size() * sizeof(GpuInstance);
        size_t tb = cpuTasks.size() * sizeof(glm::uvec2);
        ensure(s.meshes, mb);
        ensure(s.instances, ib);
        ensure(s.tasks, tb);
        if (mb) memcpy(s.meshes.mapped, cpuMeshes.data(), mb);
        if (ib) memcpy(s.instances.mapped, cpuInstances.data(), ib);
        if (tb) memcpy(s.tasks.mapped, cpuTasks.data(), tb);
        ctx->flush(s.meshes);
        ctx->flush(s.instances);
        ctx->flush(s.tasks);
        s.taskCount = (uint32_t)cpuTasks.size();
        size_t kb = cpuMaskTasks.size() * sizeof(glm::uvec2);
        ensure(s.maskTasks, kb);
        if (kb) memcpy(s.maskTasks.mapped, cpuMaskTasks.data(), kb);
        ctx->flush(s.maskTasks);
        s.maskTaskCount = (uint32_t)cpuMaskTasks.size();
        s.version = version_;
        s.xformVersion = xformVersion_;
    } else if (s.xformVersion != xformVersion_) {
        // Only moving objects changed: patch their transforms and upload just that tail of the instance array.
        if (cpuXformVersion != xformVersion_) updateDynamicGpu();
        if (dynFirstGpu >= 0 && (size_t)dynFirstGpu < cpuInstances.size()) {
            size_t off = (size_t)dynFirstGpu * sizeof(GpuInstance);
            memcpy((uint8_t*)s.instances.mapped + off, cpuInstances.data() + dynFirstGpu,
                   (cpuInstances.size() - dynFirstGpu) * sizeof(GpuInstance));
            ctx->flush(s.instances);
        }
        s.xformVersion = xformVersion_;
    }
    // Transparent objects back to front (rebuilt every frame: the camera moves).
    uint32_t transCount = 0;
    if (!transGroups.empty()) {
        std::vector<uint32_t> order(transGroups.size());
        for (uint32_t i = 0; i < order.size(); i++) order[i] = i;
        std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
            glm::vec3 da = transGroups[a].center - camPos, db = transGroups[b].center - camPos;
            return glm::dot(da, da) > glm::dot(db, db);
        });
        cpuTransTasks.clear();
        for (uint32_t i : order)
            for (uint32_t c = 0; c < transGroups[i].meshletCount; c += 32) cpuTransTasks.push_back({transGroups[i].instance, c});
        size_t bytes = cpuTransTasks.size() * sizeof(glm::uvec2);
        ensure(s.transTasks, bytes);
        memcpy(s.transTasks.mapped, cpuTransTasks.data(), bytes);
        ctx->flush(s.transTasks);
        transCount = (uint32_t)cpuTransTasks.size();
    }
    return {s.meshes.address, s.instances.address, s.tasks.address, s.taskCount,
            transCount ? s.transTasks.address : 0, transCount, s.maskTaskCount ? s.maskTasks.address : 0, s.maskTaskCount};
}
