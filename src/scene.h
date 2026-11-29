#pragma once
#include "physics.h"
#include "vk_context.h"

#include <glm/glm.hpp>

#include <condition_variable>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <vector>

// ---- GPU layouts (must match shaders/common.glsl, scalar block layout)
struct GpuVertex {
    float pos[3];
    float nrm[3];
    float uv[2];
};
struct GpuMeshlet {
    float center[3];
    float radius;
    float coneApex[3];
    float coneCutoff;
    float coneAxis[3];
    uint32_t vertexOffset;
    uint32_t triangleOffset;  // in bytes
    uint32_t counts;          // vertexCount | triangleCount << 8 | lodLevel << 16
    // Cluster LOD (mesh space). Draw the cluster when parent error is visible and self error is not.
    float selfSphere[4];      // bounds of the group this cluster was simplified from (error 0 for original geometry)
    float selfError;
    float parentSphere[4];    // bounds of the simplified version of this cluster's group (FLT_MAX error at the root)
    float parentError;
};
struct GpuMesh {
    uint64_t vertices;
    uint64_t meshletVertices;
    uint64_t meshletTriangles;
    uint64_t meshlets;
    uint32_t meshletCount;
    uint32_t triangleCount;
};
struct GpuInstance {
    glm::mat4 model;
    glm::mat4 prevModel;
    float normalMatrix[9];
    glm::vec4 baseColor;
    float metallic;
    float roughness;
    uint32_t meshIndex;
    float maxScale;
    glm::vec3 emission;
    uint32_t flags;
    glm::vec4 boundsSphere;  // world space, for per-object culling
    int32_t texBase, texMetal, texRough, texNormal, texEmission;  // bindless slots, -1 = none
    uint32_t texChannels;    // roughness channel (bits 0-1), metallic channel (bits 2-3)
    float normalStrength;
    float transmission;      // 0 = opaque, 1 = glass
    float ior;
    float alphaCutoff;       // alpha clip threshold (0 = no clipping); alpha = baseColor.a (x texture alpha)
    glm::vec4 roughRemap;    // roughness texture through a Color Ramp: pos0, pos1, value0, value1
    glm::vec4 uvTransform;   // Mapping node: uv * xy + zw
    int32_t texAlpha;        // alpha texture slot (-1 = constant baseColor.a)
    uint32_t alphaChannel;   // its channel
};
static_assert(sizeof(GpuVertex) == 32);
static_assert(sizeof(GpuMeshlet) == 96);
static_assert(sizeof(GpuMesh) == 40);
static_assert(sizeof(GpuInstance) == 308);

enum : uint32_t { MAT_DOUBLE_SIDED = 1u };
enum : uint32_t { INST_MIRRORED = 1u, INST_NONUNIFORM = 2u, INST_DOUBLE_SIDED = 4u, INST_TRANSPARENT = 8u, INST_ALPHA_TEX = 16u, INST_ALPHA_CLIP = 32u, INST_NORMAL_FLIP_Y = 64u, INST_EMITTER_LIGHT = 128u };
enum : uint32_t { ALPHA_OPAQUE = 0u, ALPHA_CLIP = 1u, ALPHA_BLEND = 2u };

struct Material {
    glm::vec4 baseColor{0.8f, 0.8f, 0.8f, 1.0f};
    float metallic = 0.0f;
    float roughness = 0.5f;
    glm::vec3 emission{0.0f};
    uint32_t flags = 0;
    // Texture ids as sent by the bridge (-1 = constant value).
    int32_t texBase = -1, texMetal = -1, texRough = -1, texNormal = -1, texEmission = -1;
    uint32_t texChannels = 0;
    float normalStrength = 1.0f;
    float transmission = 0.0f;  // glass
    float ior = 1.45f;
    uint32_t alphaMode = ALPHA_OPAQUE;
    bool alphaFromTexture = false;
    glm::vec4 roughRemap{0.0f, 1.0f, 0.0f, 1.0f};
    glm::vec4 uvTransform{1.0f, 1.0f, 0.0f, 0.0f};
    bool normalFlipY = false;
    int32_t texAlpha = -1;
    uint32_t alphaChannel = 3;
    bool transparent() const { return transmission > 0.001f || alphaMode == ALPHA_BLEND; }
};

class TextureManager;

struct InstanceDesc {
    uint32_t id;      // stable id (for motion vectors)
    uint32_t meshId;
    glm::mat4 model;
    // Optional per-instance look (instanced meshes: many objects share one mesh, each with its own colour).
    bool hasMaterial = false;
    glm::vec4 color{1.0f};
    float roughness = 0.5f, metallic = 0.0f;
};

struct SceneGpuView {
    VkDeviceAddress meshes = 0;
    VkDeviceAddress instances = 0;
    VkDeviceAddress tasks = 0;
    uint32_t taskCount = 0;
    VkDeviceAddress transTasks = 0;  // glass / alpha-blended objects, sorted back to front
    uint32_t transTaskCount = 0;
    VkDeviceAddress maskTasks = 0;   // shadow casters that are cut out or partially transparent
    uint32_t maskTaskCount = 0;
};

class ThreadPool {
public:
    void start(unsigned count);
    void stop();
    void push(std::function<void()> job);

private:
    std::vector<std::thread> workers;
    std::deque<std::function<void()>> jobs;
    std::mutex mtx;
    std::condition_variable cv;
    bool quit = false;
};

class Scene {
public:
    static constexpr uint32_t kSlots = 2;

    void init(VkContext* ctx, TextureManager* textures);
    void destroy();

    // Corner (unindexed triangle list) positions and normals: 3 floats per corner.
    void submitMesh(uint32_t meshId, const Material& mat, std::vector<float> positions, std::vector<float> normals,
                    std::vector<float> uvs = {});
    void markDirty() { bump(); }
    void removeMesh(uint32_t meshId);
    void setInstances(std::vector<InstanceDesc> instances);
    // App-owned objects (physics bodies) moving every frame, drawn on top of the bridge instances.
    // Not part of bounds() / instanceCount(). Ids must not collide with the bridge's instance ids.
    void setDynamicInstances(std::vector<InstanceDesc> instances);
    void clear();

    // Called once per frame on the main thread: uploads finished meshes, frees old buffers.
    void update(uint64_t frameIndex);
    // camPos: transparent objects are sorted back to front from it every frame.
    SceneGpuView prepare(uint32_t slot, const glm::vec3& camPos);
    // Meshes whose emission is shaded as LTC rectangle lights (removed from the GI to avoid counting it twice).
    void setEmitterMeshes(std::vector<uint32_t> ids);

    uint64_t totalTriangles() const { return totalTris; }
    uint64_t totalClusters() const { return totalClusterCount; }
    // World-space bounding sphere of all instances (false if the scene is empty).
    bool bounds(glm::vec3& center, float& radius) const {
        center = boundsCenter;
        radius = boundsRadius;
        return boundsRadius > 0.0f;
    }
    size_t meshCount() const { return meshes.size(); }
    size_t instanceCount() const { return instances.size(); }
    int pendingBuilds() const { return pending; }
    // Changes of what is in the scene (meshes, materials, static instances, the set of moving objects). Moving
    // objects that only change their transforms do not count: see takeMovedSpheres().
    uint64_t version() const { return structVersion_; }
    // World bounding spheres (old and new positions) of app objects that moved since the last call.
    std::vector<glm::vec4> takeMovedSpheres() {
        std::vector<glm::vec4> out;
        out.swap(movedSpheres);
        if (out.size() > 64) {  // many moving objects (robot clusters): one sphere around all of them
            glm::vec3 lo(1e30f), hi(-1e30f);
            for (const glm::vec4& s : out) {
                lo = glm::min(lo, glm::vec3(s) - s.w);
                hi = glm::max(hi, glm::vec3(s) + s.w);
            }
            out.assign(1, glm::vec4((lo + hi) * 0.5f, glm::length(hi - lo) * 0.5f));
        }
        return out;
    }
    uint64_t clearCount() const { return clears_; }
    float prepareMs = 0.0f;  // CPU time of the last prepare() (instance arrays + upload)

    // Static collision geometry (simplified, built with the meshes). Ids >= kAppMeshBase are app-owned and skipped.
    static constexpr uint32_t kAppMeshBase = 0x7E000000u;
    uint64_t collisionVersion() const { return collisionVersion_; }
    const std::vector<InstanceDesc>& staticInstances() const { return instances; }
    std::shared_ptr<const CollisionShape> collision(uint32_t meshId) const {
        auto it = collisions.find(meshId);
        return it == collisions.end() ? nullptr : it->second;
    }

private:
    struct BuiltMesh {
        uint32_t meshId;
        uint64_t generation;
        Material mat;
        std::vector<GpuVertex> vertices;
        std::vector<uint32_t> meshletVertices;
        std::vector<uint32_t> meshletTriangles;
        std::vector<GpuMeshlet> meshlets;
        uint32_t triangleCount = 0;
        uint32_t lodLevels = 0;
        glm::vec4 sphere{0.0f};
        std::shared_ptr<CollisionShape> collision;
    };
    struct MeshGpu {
        Buffer vertices, meshletVertices, meshletTriangles, meshlets;
        uint32_t meshletCount = 0;
        uint32_t triangleCount = 0;
        Material mat;
        glm::vec4 sphere{0.0f};
    };
    struct SlotBuffers {
        Buffer meshes, instances, tasks, transTasks, maskTasks;
        uint32_t maskTaskCount = 0;
        uint64_t version = ~0ull;
        uint64_t xformVersion = ~0ull;
        uint32_t taskCount = 0;
    };

    static void buildMesh(BuiltMesh& out, const std::vector<float>& pos, const std::vector<float>& nrm,
                          const std::vector<float>& uv);
    void retire(MeshGpu& m);
    void rebuildCpuArrays();
    void ensure(Buffer& b, size_t bytes);

    VkContext* ctx = nullptr;
    TextureManager* textures = nullptr;
    ThreadPool pool;

    std::mutex doneMtx;
    std::vector<BuiltMesh> done;
    int pending = 0;
    std::unordered_map<uint32_t, uint64_t> generations;

    std::unordered_map<uint32_t, MeshGpu> meshes;
    std::vector<InstanceDesc> instances;
    std::unordered_map<uint32_t, glm::mat4> prevModels;
    int motionSettleFrames = 0;
    std::vector<InstanceDesc> dynInstances;
    std::vector<glm::mat4> dynPrevModels;  // previous transform of each moving object (motion vectors)
    std::vector<int32_t> dynGpuIndex;      // its GpuInstance index (-1 = mesh not built yet)
    std::vector<int32_t> dynTransGroup;    // its transparent group (-1 = opaque)
    int32_t dynFirstGpu = -1;              // moving objects are the tail of the instance array
    uint64_t xformVersion_ = 1, cpuXformVersion = 0;
    void updateDynamicGpu();
    int dynSettleFrames = 0;

    std::vector<std::pair<uint64_t, Buffer>> garbage;
    uint64_t currentFrame = 0;

    uint64_t version_ = 1;        // anything that needs the GPU arrays rebuilt
    uint64_t structVersion_ = 1;  // see version()
    std::vector<glm::vec4> movedSpheres;
    void bump() {
        version_++;
        structVersion_++;
    }
    glm::vec4 worldSphere(const InstanceDesc& i) const;
    uint64_t clears_ = 0;
    uint64_t collisionVersion_ = 1;
    std::unordered_map<uint32_t, std::shared_ptr<const CollisionShape>> collisions;
    uint64_t cpuVersion = 0;
    std::vector<GpuMesh> cpuMeshes;
    std::vector<GpuInstance> cpuInstances;
    std::vector<glm::uvec2> cpuTasks;      // opaque (and alpha-clipped) objects
    struct TransGroup {
        uint32_t instance, meshletCount;
        glm::vec3 center;
    };
    std::vector<TransGroup> transGroups;   // glass / alpha-blended objects
    std::vector<glm::uvec2> cpuTransTasks;
    std::vector<glm::uvec2> cpuMaskTasks;
    std::vector<uint32_t> emitterMeshes;  // sorted  // alpha-clipped + transparent (shadow mask pass)
    uint64_t totalTris = 0;
    uint64_t totalClusterCount = 0;
    glm::vec3 boundsCenter{0.0f};
    float boundsRadius = 0.0f;
    SlotBuffers slots[kSlots];
};
