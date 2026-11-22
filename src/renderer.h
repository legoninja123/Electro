#pragma once
#include "scene.h"
#include "vk_context.h"

#include <glm/glm.hpp>

#include <string>

enum DebugMode : uint32_t { DEBUG_LIT = 0, DEBUG_MESHLETS = 1, DEBUG_NORMALS = 2 };

struct FrameInput {
    glm::mat4 view{1.0f};
    float fovY = 0.8f;
    float nearZ = 0.05f;
    glm::vec3 sunDir{-0.4f, -0.3f, -0.85f};  // direction the light travels
    glm::vec3 sunColor{1.0f};
    float sunIntensity = 4.0f;
    glm::vec3 ambient{0.2f, 0.25f, 0.32f};
    float exposure = 0.0f;  // stops, like Blender
    uint32_t debugMode = DEBUG_LIT;
    bool taa = true;
    bool freezeCulling = false;
    float sharpen = 0.25f;
};

// Matches FrameData in shaders/common.glsl (scalar layout).
struct GpuFrameData {
    glm::mat4 viewProj;
    glm::mat4 viewProjNoJitter;
    glm::mat4 prevViewProjNoJitter;
    glm::vec4 frustum[5];
    glm::vec3 camPos;
    float exposure;
    glm::vec3 sunDir;
    float sunIntensity;
    glm::vec3 sunColor;
    uint32_t debugMode;
    glm::vec3 ambientColor;
    uint32_t taskCount;
    glm::vec2 resolution;
    uint32_t taskDispatchX;
    uint32_t cullFlags;
};

class Renderer {
public:
    static constexpr uint32_t kFrames = Scene::kSlots;

    void init(VkContext* ctx);
    void destroy();
    void onSwapchainRecreated();
    void resetHistory() { historyValid = false; }
    void requestCapture(const std::string& path) { capturePath = path; }
    bool captureDone() const { return captured; }

    // Returns false if the swapchain is out of date and must be recreated.
    bool drawFrame(Scene& scene, const FrameInput& in);

    float gpuMs = 0.0f;
    uint32_t visibleMeshlets = 0;
    uint32_t visibleTriangles = 0;

private:
    struct FrameSlot {
        VkCommandPool pool = VK_NULL_HANDLE;
        VkCommandBuffer cmd = VK_NULL_HANDLE;
        VkFence fence = VK_NULL_HANDLE;
        VkSemaphore acquired = VK_NULL_HANDLE;
        Buffer frameData;
        Buffer statsReadback;
        VkQueryPool queries = VK_NULL_HANDLE;
        bool submitted = false;
    };

    void createPipelines();
    void createTargets();
    void destroyTargets();
    void writeCapture(uint32_t width, uint32_t height);

    VkContext* ctx = nullptr;
    FrameSlot slots[kFrames];
    std::vector<VkSemaphore> renderDone;  // one per swapchain image
    uint64_t frameIndex = 0;

    Image hdr, velocity, depth, history[2];
    uint32_t historyIndex = 0;
    bool historyValid = false;
    Buffer stats;
    Buffer captureBuffer;
    std::string capturePath;
    bool captured = false;

    VkSampler linearSampler = VK_NULL_HANDLE, pointSampler = VK_NULL_HANDLE;
    VkPipelineLayout meshLayout = VK_NULL_HANDLE, taaLayout = VK_NULL_HANDLE, tonemapLayout = VK_NULL_HANDLE;
    VkDescriptorSetLayout taaSetLayout = VK_NULL_HANDLE, tonemapSetLayout = VK_NULL_HANDLE;
    VkPipeline meshPipeline = VK_NULL_HANDLE, taaPipeline = VK_NULL_HANDLE, tonemapPipeline = VK_NULL_HANDLE;
    VkFormat tonemapFormat = VK_FORMAT_UNDEFINED;

    glm::mat4 prevViewProj{1.0f};
    bool hasPrev = false;
    glm::vec4 frozenFrustum[5]{};
    glm::vec3 frozenCamPos{0.0f};
};
