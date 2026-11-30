#pragma once
#include "scene.h"
#include "textures.h"
#include "vk_context.h"

#include <glm/glm.hpp>

#include <functional>
#include <string>
#include <vector>

enum DebugMode : uint32_t {
    DEBUG_LIT = 0,
    DEBUG_MESHLETS = 1,
    DEBUG_NORMALS = 2,
    DEBUG_BASECOLOR = 3,
    DEBUG_AO = 4,
    DEBUG_SHADOWS = 5,
    DEBUG_LIGHTING = 6,
    DEBUG_CASCADES = 7,
    DEBUG_LOD = 8,
    DEBUG_GI = 9,
    DEBUG_VOXELS = 10,
};

struct RenderSettings {
    uint32_t debugMode = DEBUG_LIT;
    float exposure = 0.0f;  // stops, like Blender
    bool taa = true;
    uint32_t upscaleMode = 0;      // temporal upscaling (needs TAA): 0 native, 1 quality, 2 balanced, 3 performance, 4 ultra performance
    float sharpen = 0.2f;
    bool shadows = true;
    uint32_t shadowResolution = 2048;
    float shadowDistance = 120.0f;
    float cascadeLambda = 0.82f;
    float shadowSoftness = 1.2f;
    bool softShadows = true;       // contact-hardening penumbrae from the real light size (sun angle, light radius)
    bool contactShadows = true;    // screen-space contact shadows for detail the shadow maps cannot resolve
    bool emitterLights = true;     // bright emissive surfaces from Blender become LTC rectangle lights
    float shadowBias = 1.0f;
    float shadowSlopeBias = 2.0f;
    bool shadowSingleSided = true;  // cull caster backfaces (fast; correct for closed meshes)
    bool shadowCache = true;        // far cascades update every 2nd/4th frame
    bool ao = true;
    float aoRadius = 0.8f;
    float aoStrength = 1.0f;
    bool bloom = true;
    float bloomIntensity = 0.05f;
    bool proceduralSky = true;
    float skyIntensity = 1.0f;
    float iblIntensity = 1.0f;
    bool freezeCulling = false;
    bool lod = true;               // Nanite-style cluster LOD
    float lodPixels = 1.0f;        // max screen-space error in pixels
    bool occlusionCulling = true;  // two-pass Hi-Z occlusion culling
    bool gi = true;                // voxel cone traced diffuse bounce light + sky occlusion
    bool giSpecular = true;        // glossy reflections of the scene from the voxel volume
    bool ssr = true;               // sharp screen-space reflections (needs TAA history)
    float giIntensity = 1.0f;
    float giRange = 256.0f;        // GI clipmap coverage: size of the coarsest level (meters); finest = 1/8 of it
    bool giMultiBounce = true;     // voxels are lit by the previous GI too (infinite bounces over time)
    bool screenGI = true;          // Lumen-style screen traces for diffuse GI (voxels continue the rays; needs TAA)
    float ssrMaxRoughness = 0.4f;   // max roughness to trace reflection rays (Lumen default 0.4)
    bool localShadows = true;          // shadows for point / spot / area lights
    bool fog = true;                   // volumetric fog from Blender volumes (or manual fog)
    float fogDensityScale = 1.0f;
    float fogDistance = 400.0f;        // how far the froxel grid reaches (meters)
    bool manualFog = false;            // uniform fog without a Blender volume
    float manualFogDensity = 0.01f;
    glm::vec3 manualFogColor{0.65f, 0.7f, 0.8f};
    bool overrideBlenderWorld = false; // use the procedural sky even when Blender provides a world

    // ---- post processing
    bool autoExposure = false;         // eye adaptation
    float exposureCompensation = 0.0f; // EV added on top of auto exposure
    float aeMinEV = -8.0f, aeMaxEV = 10.0f;
    float aeSpeedUp = 3.0f, aeSpeedDown = 1.5f;
    glm::vec3 bloomTint{1.0f};
    float lensDirt = 0.0f;
    uint32_t viewTransform = 0;        // 0 AgX, 1 Filmic, 2 Standard, 3 Khronos PBR Neutral
    uint32_t look = 0;                 // AgX looks: 0 None, 1 Punchy, 2 Golden, 3 Greyscale, 4..9 contrast
    bool useBlenderColor = true;       // follow Blender's view transform / look / exposure
    float contrast = 1.0f, saturation = 1.0f;
    float temperature = 0.0f, tint = 0.0f;  // -100..100 (white balance)
    glm::vec4 lift{1.0f, 1.0f, 1.0f, 0.0f}, gammaGrade{1.0f}, gain{1.0f};
    float vignette = 0.0f, chromaticAberration = 0.0f, filmGrain = 0.0f;
    bool dof = false;
    bool dofFromBlender = true;        // use the Blender camera's depth of field when it has one
    bool dofAutoFocus = false;         // focus on whatever is at the centre of the screen
    float dofFocusDistance = 10.0f, dofFStop = 2.8f, dofMaxRadius = 24.0f;
    bool motionBlur = false;
    float motionBlurShutter = 0.5f;    // fraction of a frame (0.5 = 180 degree shutter)
};

// Matches PostData in shaders/post.glsl.
struct GpuPostData {
    float exposureMul; uint32_t autoExposure; float exposureComp; float sharpen;
    float bloomIntensity; float lensDirt; uint32_t viewTransform; uint32_t look;
    glm::vec3 bloomTint; float contrast;
    float saturation; float vignette; float chromatic; float grain;
    glm::vec3 wbCoeffs; uint32_t frameIndex;
    glm::vec4 lift, gammaG, gain;
    float aeMinEV, aeMaxEV, aeSpeedUp, aeSpeedDown;
    float aeLowPct, aeHighPct, dt; uint32_t raw;
    float focusDistance, fstop, focalLength, sensorWidth;
    float maxCoc; uint32_t dof; uint32_t autoFocus; float znear;
    float shutter; uint32_t motionBlur; glm::vec2 resolution;
};

enum LightType : uint32_t { LIGHT_POINT = 0, LIGHT_SPOT = 1, LIGHT_AREA = 2 };

// A Blender point / spot / area light in Blender units (power in watts).
struct LocalLight {
    uint32_t type = LIGHT_POINT;
    glm::vec3 position{0.0f};
    glm::vec3 direction{0.0f, 0.0f, -1.0f};
    glm::vec3 color{1.0f};
    float power = 1000.0f;
    float radius = 0.1f;
    float spotSize = 0.785f;   // full cone angle (radians)
    float spotBlend = 0.15f;
    glm::vec2 areaSize{1.0f};
    glm::vec3 tangent{1.0f, 0.0f, 0.0f};  // area lights: direction of areaSize.x
    bool shadow = true;
    float cutoff = 0.0f;       // custom distance, 0 = automatic
};

// Principled Volume box (world-space bounds).
struct FogVolume {
    glm::vec3 min{0.0f}, max{0.0f};
    float density = 0.01f;
    glm::vec3 color{1.0f};
    float anisotropy = 0.0f;
};

struct CameraInput {
    glm::mat4 view{1.0f};
    float fovY = 0.75f;
    float nearZ = 0.05f;
    float focusDistance = 0.0f;  // orbit distance to what is being looked at (0: unknown); tightens the first cascade
    bool ortho = false;
    float orthoHalfHeight = 10.0f;
    // Blender camera depth of field (only used when hasDof)
    bool hasDof = false;
    float dofFocusDistance = 10.0f, dofFStop = 2.8f, lensMM = 50.0f, sensorMM = 36.0f;
};

struct LightingInput {
    glm::vec3 sunDir{-0.45f, -0.35f, -0.82f};  // direction the light travels
    glm::vec3 sunColor{1.0f, 0.96f, 0.9f};
    float sunIntensity = 4.0f;
    float sunAngle = 0.00918f;  // radians: apparent diameter of the sun (penumbra size)
    glm::vec3 worldColor{0.05f, 0.05f, 0.05f};
    int32_t hdriTexture = -1;  // bridge texture id of the world's environment map
    float hdriStrength = 1.0f;
    float hdriRotation = 0.0f;
    bool fromBlender = false;  // world comes from Blender (respect it instead of the procedural sky)
    std::vector<LocalLight> lights;
    std::vector<FogVolume> fogs;
};

// Matches Light / ShadowView in shaders/common.glsl.
struct GpuLight {
    glm::vec3 position;
    float range;
    glm::vec3 direction;
    uint32_t type;
    glm::vec3 intensity;
    float radius;
    float spotCos;
    float spotBlend;
    glm::vec2 areaSize;
    int32_t shadowIndex;
    uint32_t flags;
    float pad0, pad1;
};
struct GpuShadowView {
    glm::mat4 viewProj;
    glm::vec4 rect;
    glm::vec4 params;  // near, far, light radius (world), unused
};
static_assert(sizeof(GpuLight) == 80 && sizeof(GpuShadowView) == 96);

// Matches FrameData in shaders/common.glsl (scalar layout).
struct GpuFrameData {
    glm::mat4 viewProj;
    glm::mat4 viewProjNoJitter;
    glm::mat4 prevViewProjNoJitter;
    glm::mat4 invViewProj;
    glm::mat4 shadowMatrices[4];
    glm::vec4 cascadeSplits;
    glm::vec4 cascadeTexel;
    glm::vec3 camPos;
    float exposure;
    glm::vec3 camForward;
    uint32_t flags;
    glm::vec3 sunDir;
    float sunIntensity;
    glm::vec3 sunColor;
    uint32_t debugMode;
    glm::vec3 worldColor;
    float iblIntensity;
    glm::vec2 resolution;
    uint32_t taskDispatchX;
    uint32_t taskCount;
    float shadowSoftness, shadowBias, aoRadius, aoStrength;
    uint32_t frameIndex;
    float projScale;
    float envMips;
    float shadowMapSize;
    glm::vec3 lodCamPos;
    float lodScale;
    float lodThreshold;
    float znear;
    float lodBias, contactShadows;
    uint32_t voxLevels;
    float voxPad0, voxPad1, voxPad2;
    float voxelRes;
    float giIntensity;
    uint32_t giFlags;
    float ssrMaxRoughness;
    float hdriStrength;
    float hdriRotation;
    uint32_t hdriEnabled;
    float sunTanHalfAngle;
    uint32_t lightCount;
    uint32_t fogCount;
    float fogNear;
    float fogFar;
    glm::vec4 fogMin[4];
    glm::vec4 fogMax[4];
    glm::vec4 fogColor[4];
    glm::vec3 fogGrid;
    float pad3;
    glm::vec4 voxLevel[4];
    glm::vec4 voxPrev[4];
};

// Matches ViewData in shaders/common.glsl.
struct GpuViewData {
    glm::mat4 viewProj;
    glm::mat4 view;
    glm::vec4 frustum[5];
    glm::vec3 camPos;
    uint32_t flags;
    glm::vec3 viewDir;
    float p00;
    glm::vec2 resolution;
    float p11;
    float znear;
    glm::vec2 hzbSize;
    float pad0, pad1;
    uint32_t taskCount, taskDispatchX;  // non-zero: this view draws its own task list (transparent objects)
    float pad2, pad3;
};
static_assert(sizeof(GpuViewData) == 288);

class Renderer {
public:
    static constexpr uint32_t kFrames = Scene::kSlots;
    static constexpr uint32_t kCascades = 4;
    static constexpr uint32_t kShadowGrid = 8;          // 8x8 tiles of 512^2 in a 4096^2 atlas
    static constexpr uint32_t kShadowTiles = kShadowGrid * kShadowGrid;
    static constexpr uint32_t kShadowTileSize = 512;
    static constexpr uint32_t kMaxLights = 256;
    static constexpr uint32_t kViewVoxel0 = 2 + kCascades;
    static constexpr uint32_t kVoxLevels = 4;  // GI clipmap levels (each twice the size of the previous)
    static constexpr uint32_t kViewTile0 = kViewVoxel0 + 3 * kVoxLevels;
    static constexpr uint32_t kViewTrans0 = kViewTile0 + kShadowTiles;  // transparent: back faces, front
    static constexpr uint32_t kViewMask0 = kViewTrans0 + 2;  // sun cascades for the shadow mask pass
    static constexpr uint32_t kViews = kViewMask0 + kCascades;  // main early/late, cascades, voxel X/Y/Z per level, light tiles, transparent
    static constexpr uint32_t kVoxelRes = 128;
    static constexpr uint32_t kFogW = 160, kFogH = 90, kFogD = 128;
    static constexpr uint32_t kTimers = 14;
    static constexpr const char* kTimerNames[kTimers - 1] = {"Shadows",  "G-buffer early", "Hi-Z", "G-buffer late", "Voxel GI", "Fog", "AO",
                                                              "Lighting", "Glass & transparency", "TAA", "DOF + Motion blur",
                                                              "Bloom + Exposure", "Tonemap + UI"};

    void init(VkContext* ctx, TextureManager* textures);
    void destroy();
    void onSwapchainRecreated();
    void resetHistory() { historyValid = false; }
    void requestCapture(const std::string& path) { capturePath = path; }
    bool captureDone() const { return captured; }
    // Screenshot of the next frame (PNG or BMP by extension); includeUi = keep the overlay.
    void requestScreenshot(const std::string& path, bool includeUi) { screenshotPath = path; screenshotUi = includeUi; }
    std::string takeScreenshotResult() { std::string r = screenshotResult; screenshotResult.clear(); return r; }
    float frameDt = 1.0f / 60.0f;  // set by the app each frame (eye adaptation speed)
    float currentEV = 0.0f;        // read back for the UI
    float renderScale = 1.0f;      // output / render resolution (temporal upscaling)
    VkExtent2D renderExtent{};     // resolution the scene is rendered at
    static float upscaleFactor(uint32_t mode) {
        const float f[5] = {1.0f, 1.5f, 1.7f, 2.0f, 3.0f};
        return f[mode < 5 ? mode : 0];
    }

    // Returns false if the swapchain is out of date and must be recreated.
    // `drawUi` is called inside the final swapchain render pass.
    bool drawFrame(Scene& scene, const CameraInput& cam, const LightingInput& light, const RenderSettings& rs,
                   const std::function<void(VkCommandBuffer)>& drawUi);

    float gpuMs = 0.0f;
    float passMs[kTimers - 1] = {};
    uint32_t visibleMeshlets = 0;
    uint32_t visibleTriangles = 0;

private:
    struct FrameSlot {
        VkCommandPool pool = VK_NULL_HANDLE;
        VkCommandBuffer cmd = VK_NULL_HANDLE;
        VkFence fence = VK_NULL_HANDLE;
        VkSemaphore acquired = VK_NULL_HANDLE;
        Buffer frameData;
        Buffer viewData;  // main view + cascades
        Buffer lights;
        Buffer shadowViews;
        Buffer postData;
        Buffer statsReadback;
        VkQueryPool queries = VK_NULL_HANDLE;
        bool submitted = false;
    };
    struct ComputePass {
        VkPipeline pipeline = VK_NULL_HANDLE;
        VkPipelineLayout layout = VK_NULL_HANDLE;
        VkDescriptorSetLayout setLayout = VK_NULL_HANDLE;
        std::vector<VkDescriptorType> types;
    };
    struct Binding {
        VkSampler sampler;
        VkImageView view;
        VkImageLayout layout;
    };

    ComputePass makeCompute(const char* spv, std::vector<VkDescriptorType> types, uint32_t pushSize);
    void destroyCompute(ComputePass& p);
    void dispatch(VkCommandBuffer cmd, ComputePass& p, std::initializer_list<Binding> bindings, const void* push,
                  uint32_t pushSize, uint32_t x, uint32_t y, uint32_t z = 1);

    void createPipelines();
    void createShadowMap(uint32_t size);
    void destroyShadowMap();
    void createEnvironment();
    void createTargets();
    void destroyTargets();
    void bakeEnvironment(VkCommandBuffer cmd, const LightingInput& light, const RenderSettings& rs);
    void computeCascades(const CameraInput& cam, const glm::vec3& sunDir, const RenderSettings& rs, GpuFrameData& fd,
                         GpuViewData* views);
    void writeCapture(uint32_t width, uint32_t height);

    VkContext* ctx = nullptr;
    TextureManager* textures = nullptr;
    FrameSlot slots[kFrames];
    std::vector<VkSemaphore> renderDone;
    uint64_t frameIndex = 0;

    // render targets
    Image gBase, gNormal, gEmission, velocity, depth, hdr, aoRaw, ao, history[2];
    Image giHalf;  // half-resolution diffuse GI (raw screen-trace GI, or the voxel-only gather)
    Image giHist[2];  // screen GI filtered + accumulated (half resolution)
    uint32_t giIndex = 0;
    bool giValid = false;
    // glass / transparency
    Image sceneColor, opaqueDepth, backDepth, backNormal;
    // Lumen-style traced reflections: half-res rays, full-res resolved history (double buffered)
    Image reflRay, reflRayDir, reflHist[2];
    uint32_t reflIndex = 0;
    bool reflValid = false;
    Image brdfLut;  // split-sum specular BRDF (64x64, computed at start-up)
    Image ltcLut;   // LTC table for rectangle lights (tools/ltc_fit.cpp)
    std::vector<VkImageView> sceneColorMipViews;
    VkDescriptorSetLayout transSetLayout = VK_NULL_HANDLE;
    VkPipelineLayout transLayout = VK_NULL_HANDLE;
    VkPipeline transBackPipeline = VK_NULL_HANDLE, glassPipeline = VK_NULL_HANDLE, shadowMaskPipeline = VK_NULL_HANDLE;
    Image bloom;
    std::vector<VkImageView> bloomMipViews;
    uint32_t historyIndex = 0;
    bool historyValid = false;

    // shadows
    Image shadowMap;
    std::vector<VkImageView> shadowLayerViews;
    uint32_t shadowSize = 0;

    // environment
    Image skyCube, envSpec, envIrr;
    VkImageView skyStorageView = VK_NULL_HANDLE, irrStorageView = VK_NULL_HANDLE;
    std::vector<VkImageView> envSpecMipViews;
    bool envValid = false;
    glm::vec4 envKey[4] = {};

    Buffer stats;
    Buffer visibility;  // one bit per (task, lane): cluster visible last frame
    uint64_t visibilityVersion = ~0ull;
    Image hzb;
    std::vector<VkImageView> hzbMipViews;
    VkExtent2D hzbSize{};
    VkDescriptorSetLayout drawSetLayout = VK_NULL_HANDLE;
    Buffer captureBuffer;
    std::string capturePath;
    bool captured = false;
    std::string screenshotPath, screenshotResult;
    bool screenshotUi = false;
    void writeImage(const std::string& path, uint32_t width, uint32_t height);
    // post processing
    Image post[2], dofHalf[2];
    Buffer exposureBuf, histogramBuf, exposureReadback;
    ComputePass histogramPass, adaptPass, dofPass, motionBlurPass;

    VkSampler linearSampler = VK_NULL_HANDLE, pointSampler = VK_NULL_HANDLE, shadowSampler = VK_NULL_HANDLE,
              cubeSampler = VK_NULL_HANDLE;
    VkPipelineLayout drawLayout = VK_NULL_HANDLE, tonemapLayout = VK_NULL_HANDLE;
    VkDescriptorSetLayout tonemapSetLayout = VK_NULL_HANDLE;
    VkPipeline gbufferPipeline = VK_NULL_HANDLE, shadowPipeline = VK_NULL_HANDLE, tonemapPipeline = VK_NULL_HANDLE,
               voxelPipeline = VK_NULL_HANDLE, localShadowPipeline = VK_NULL_HANDLE;
    // local light shadows
    Image shadowAtlas;
    uint64_t atlasKey = 0;
    std::vector<glm::vec4> movedSpheres;  // moving objects this frame (old + new bounds)
    std::vector<glm::vec4> tileSpheres;   // light range of each shadow atlas tile
    // volumetric fog
    Image fogScatter[2], fogIntegrated;
    uint32_t fogIndex = 0;
    bool fogValid = false;
    std::vector<GpuLight> cpuLights;
    std::vector<GpuShadowView> cpuShadowViews;
    // voxel GI
    Image voxAlbedo, voxNormal, voxEmission, voxRadiance;
    std::vector<VkImageView> voxRadianceMipViews;  // one view per mip (all levels)
    VkImageView voxRadianceUpper = VK_NULL_HANDLE;  // mips 1+ (multi-bounce reads them while mip 0 is written)
    Image voxNormalVol;                              // average surface orientation per voxel (directional GI)
    std::vector<VkImageView> voxNormalMipViews;
    VkImageView voxNormalUpper = VK_NULL_HANDLE;
    glm::vec4 voxLevelBox[kVoxLevels]{};  // where each level's stored data is (min corner, extent)
    bool voxLevelValid[kVoxLevels]{};
    float voxExtent0 = 0.0f;
    uint32_t voxRound = 0;
    VkSampler volumeSampler = VK_NULL_HANDLE;
    VkFormat tonemapFormat = VK_FORMAT_UNDEFINED;
    ComputePass sgiTracePass, sgiFilterPass, reflTracePass, reflResolvePass, brdfLutPass, scenePyramidPass, giDiffusePass, fogInjectPass, fogIntegratePass, voxelInjectPass, voxelMipPass, hzbPass, lightingPass, aoPass, aoBlurPass, taaPass, skyPass, prefilterPass, irradiancePass, bloomDownPass,
        bloomUpPass;

    // Last rendered state of each cascade (far cascades are refreshed less often).
    glm::mat4 cascadeMatrix[kCascades]{};
    float cascadeTexelSize[kCascades]{};
    GpuViewData cascadeView[kCascades]{};
    bool cascadeValid[kCascades]{};
    bool cascadeRender[kCascades]{};
    glm::vec3 lastSunDir{0.0f};
    uint64_t lastSceneVersion = 0;
    float lastShadowSettings[6]{};
    glm::mat4 prevViewProj{1.0f};
    bool hasPrev = false;
    GpuViewData frozenView{};
};
