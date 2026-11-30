#include "renderer.h"
#include "ltc_table.inc"

#include <cassert>
#include <glm/gtc/matrix_transform.hpp>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>

static constexpr VkFormat kBaseFormat = VK_FORMAT_R8G8B8A8_SRGB;
static constexpr VkFormat kNormalFormat = VK_FORMAT_R16G16B16A16_SFLOAT;
static constexpr VkFormat kVelocityFormat = VK_FORMAT_R16G16_SFLOAT;
static constexpr VkFormat kEmissionFormat = VK_FORMAT_R16G16B16A16_SFLOAT;
static constexpr VkFormat kHdrFormat = VK_FORMAT_R16G16B16A16_SFLOAT;
static constexpr VkFormat kAoFormat = VK_FORMAT_R16_SFLOAT;
static constexpr VkFormat kDepthFormat = VK_FORMAT_D32_SFLOAT;
static constexpr VkFormat kShadowFormat = VK_FORMAT_D32_SFLOAT;
static constexpr uint32_t kSkySize = 256, kSkyMips = 9;
static constexpr uint32_t kSpecSize = 128, kSpecMips = 6;
static constexpr uint32_t kIrrSize = 16;

static constexpr uint32_t FRAME_ORTHO = 1u, FRAME_SHADOWS = 2u, FRAME_AO = 4u, FRAME_LOD = 8u;
static constexpr uint32_t VIEW_ORTHO = 1u, VIEW_SHADOW = 2u, VIEW_SINGLE_SIDED = 4u, VIEW_EARLY = 8u, VIEW_LATE = 16u,
                          VIEW_VOXEL = 32u;
static constexpr uint32_t VIEW_BACKFACES = 64u;
static constexpr uint32_t GI_DIFFUSE = 1u, GI_SPECULAR = 2u, GI_SSR = 4u, GI_MULTIBOUNCE = 8u;
struct VoxelMipPush {
    int32_t dstSize;
    int32_t level;
};

struct DrawPush {
    VkDeviceAddress frame, view, meshes, instances, tasks, stats, visibility;
};
struct GlassPush {  // DrawPush + what the glass shader needs for lights
    DrawPush d;
    VkDeviceAddress lights, shadowViews;
};
struct HzbPush {
    int32_t srcW, srcH, dstW, dstH;
};
struct FramePush {
    VkDeviceAddress frame, lights, shadowViews;
    float historyWeight;
    float pad;
};
struct TaaPush {
    glm::vec2 outRes;
    glm::vec2 inRes;
    glm::vec2 jitter;
    float reset;
    float scale;
};
struct TonemapPush {
    VkDeviceAddress post, exposure;
};
struct HistogramPush {
    VkDeviceAddress post, exposure, histogram;
};
struct PostPassPush {
    VkDeviceAddress frame, post;
    uint32_t mode;
    uint32_t pad;
};

// Unity-style white balance: temperature / tint (-100..100) -> LMS channel gains.
static glm::vec3 whiteBalance(float temperature, float tint) {
    float t1 = temperature / 65.0f, t2 = tint / 65.0f;
    float x = 0.31271f - t1 * (t1 < 0.0f ? 0.1f : 0.05f);
    float y = 2.87f * x - 3.0f * x * x - 0.27509507f + t2 * 0.05f;
    auto xyToLMS = [](float x, float y) {
        float X = x / y, Y = 1.0f, Z = (1.0f - x - y) / y;
        return glm::vec3(0.7328f * X + 0.4296f * Y - 0.1624f * Z, -0.7036f * X + 1.6975f * Y + 0.0061f * Z,
                         0.0030f * X + 0.0136f * Y + 0.9834f * Z);
    };
    glm::vec3 w1(0.949237f, 1.03542f, 1.08728f);
    return w1 / xyToLMS(x, y);
}
struct SkyPush {
    glm::vec3 sunDir;
    float sunIntensity;
    glm::vec3 sunColor;
    uint32_t procedural;
    glm::vec3 worldColor;
    uint32_t size;
    float skyIntensity, hdriStrength, hdriRotation;
    uint32_t hdriEnabled;
};
struct PrefilterPush {
    float roughness;
    uint32_t size;
    float srcSize;
    uint32_t samples;
};
struct IrradiancePush {
    uint32_t size;
    float srcMip;
};
struct BloomDownPush {
    glm::vec2 srcTexel;
    glm::vec2 dstSize;
    uint32_t firstPass;
};
struct BloomUpPush {
    glm::vec2 lowerTexel;
    glm::vec2 dstSize;
};

// ------------------------------------------------------------------ helpers
static void imageBarrier(VkCommandBuffer cmd, VkImage image, VkImageAspectFlags aspect, VkPipelineStageFlags2 srcStage,
                         VkAccessFlags2 srcAccess, VkPipelineStageFlags2 dstStage, VkAccessFlags2 dstAccess,
                         VkImageLayout oldLayout, VkImageLayout newLayout) {
    VkImageMemoryBarrier2 b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
    b.srcStageMask = srcStage;
    b.srcAccessMask = srcAccess;
    b.dstStageMask = dstStage;
    b.dstAccessMask = dstAccess;
    b.oldLayout = oldLayout;
    b.newLayout = newLayout;
    b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.image = image;
    b.subresourceRange = {aspect, 0, VK_REMAINING_MIP_LEVELS, 0, VK_REMAINING_ARRAY_LAYERS};
    VkDependencyInfo di{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    di.imageMemoryBarrierCount = 1;
    di.pImageMemoryBarriers = &b;
    vkCmdPipelineBarrier2(cmd, &di);
}

static void memoryBarrier(VkCommandBuffer cmd, VkPipelineStageFlags2 srcStage, VkAccessFlags2 srcAccess,
                          VkPipelineStageFlags2 dstStage, VkAccessFlags2 dstAccess) {
    VkMemoryBarrier2 b{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
    b.srcStageMask = srcStage;
    b.srcAccessMask = srcAccess;
    b.dstStageMask = dstStage;
    b.dstAccessMask = dstAccess;
    VkDependencyInfo di{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    di.memoryBarrierCount = 1;
    di.pMemoryBarriers = &b;
    vkCmdPipelineBarrier2(cmd, &di);
}

static void computeToCompute(VkCommandBuffer cmd) {
    memoryBarrier(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_WRITE_BIT,
                  VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT);
}

static float halton(uint32_t index, uint32_t base) {
    float f = 1.0f, r = 0.0f;
    while (index > 0) {
        f /= (float)base;
        r += f * (float)(index % base);
        index /= base;
    }
    return r;
}

static glm::mat4 projection(const CameraInput& cam, float aspect) {
    glm::mat4 p(0.0f);
    if (cam.ortho) {
        const float F = 5000.0f;  // depth range +-F around the eye
        p[0][0] = 1.0f / (cam.orthoHalfHeight * aspect);
        p[1][1] = -1.0f / cam.orthoHalfHeight;
        p[2][2] = 1.0f / (2.0f * F);
        p[3][2] = 0.5f;
        p[3][3] = 1.0f;
    } else {
        // Reverse-Z, infinite far plane, Vulkan clip space (y down), view space -Z forward.
        float f = 1.0f / std::tan(cam.fovY * 0.5f);
        p[0][0] = f / aspect;
        p[1][1] = -f;
        p[2][3] = -1.0f;
        p[3][2] = cam.nearZ;
    }
    return p;
}

static void extractFrustum(const glm::mat4& m, glm::vec4 planes[5], bool farInsteadOfNear) {
    glm::vec4 r0(m[0][0], m[1][0], m[2][0], m[3][0]);
    glm::vec4 r1(m[0][1], m[1][1], m[2][1], m[3][1]);
    glm::vec4 r2(m[0][2], m[1][2], m[2][2], m[3][2]);
    glm::vec4 r3(m[0][3], m[1][3], m[2][3], m[3][3]);
    planes[0] = r3 + r0;
    planes[1] = r3 - r0;
    planes[2] = r3 + r1;
    planes[3] = r3 - r1;
    // camera (reverse-Z): near plane is z <= w. shadow (standard Z, depth clamp): only the far plane z <= w.
    planes[4] = r3 - r2;
    (void)farInsteadOfNear;
    for (int i = 0; i < 5; i++) planes[i] /= glm::length(glm::vec3(planes[i]));
}

// ------------------------------------------------------------------ compute pass helper
Renderer::ComputePass Renderer::makeCompute(const char* spv, std::vector<VkDescriptorType> types, uint32_t pushSize) {
    ComputePass p;
    p.types = types;
    std::vector<VkDescriptorSetLayoutBinding> b(types.size());
    for (uint32_t i = 0; i < types.size(); i++) b[i] = {i, types[i], 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    VkDescriptorSetLayoutCreateInfo sci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    sci.flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR;
    sci.bindingCount = (uint32_t)b.size();
    sci.pBindings = b.data();
    VK_CHECK(vkCreateDescriptorSetLayout(ctx->device, &sci, nullptr, &p.setLayout));
    VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, pushSize};
    VkPipelineLayoutCreateInfo lci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    lci.setLayoutCount = 1;
    lci.pSetLayouts = &p.setLayout;
    lci.pushConstantRangeCount = pushSize ? 1 : 0;
    lci.pPushConstantRanges = &pcr;
    VK_CHECK(vkCreatePipelineLayout(ctx->device, &lci, nullptr, &p.layout));
    VkShaderModule cs = ctx->loadShader(spv);
    VkComputePipelineCreateInfo cci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    cci.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_COMPUTE_BIT, cs, "main"};
    cci.layout = p.layout;
    VK_CHECK(vkCreateComputePipelines(ctx->device, VK_NULL_HANDLE, 1, &cci, nullptr, &p.pipeline));
    vkDestroyShaderModule(ctx->device, cs, nullptr);
    return p;
}

void Renderer::destroyCompute(ComputePass& p) {
    vkDestroyPipeline(ctx->device, p.pipeline, nullptr);
    vkDestroyPipelineLayout(ctx->device, p.layout, nullptr);
    vkDestroyDescriptorSetLayout(ctx->device, p.setLayout, nullptr);
    p = ComputePass{};
}

void Renderer::dispatch(VkCommandBuffer cmd, ComputePass& p, std::initializer_list<Binding> bindings, const void* push,
                        uint32_t pushSize, uint32_t x, uint32_t y, uint32_t z) {
    VkDescriptorImageInfo infos[32];
    VkWriteDescriptorSet writes[32];
    assert(bindings.size() <= 32);
    uint32_t i = 0;
    for (const Binding& b : bindings) {
        infos[i] = {b.sampler, b.view, b.layout};
        writes[i] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
        writes[i].dstBinding = i;
        writes[i].descriptorCount = 1;
        writes[i].descriptorType = p.types[i];
        writes[i].pImageInfo = &infos[i];
        i++;
    }
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p.pipeline);
    if (i > 0) ctx->cmdPushDescriptorSet(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p.layout, 0, i, writes);
    if (pushSize) vkCmdPushConstants(cmd, p.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, pushSize, push);
    vkCmdDispatch(cmd, x, y, z);
}

// ------------------------------------------------------------------ setup
void Renderer::init(VkContext* c, TextureManager* t) {
    ctx = c;
    textures = t;
    VkDevice dev = ctx->device;

    VkSamplerCreateInfo sci{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
    sci.magFilter = sci.minFilter = VK_FILTER_LINEAR;
    sci.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
    sci.addressModeU = sci.addressModeV = sci.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    sci.maxLod = VK_LOD_CLAMP_NONE;
    VK_CHECK(vkCreateSampler(dev, &sci, nullptr, &linearSampler));
    sci.mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR;
    VK_CHECK(vkCreateSampler(dev, &sci, nullptr, &cubeSampler));
    sci.magFilter = sci.minFilter = VK_FILTER_NEAREST;
    sci.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
    VK_CHECK(vkCreateSampler(dev, &sci, nullptr, &pointSampler));
    VkSamplerCreateInfo ssi{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
    ssi.magFilter = ssi.minFilter = VK_FILTER_LINEAR;
    ssi.addressModeU = ssi.addressModeV = ssi.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER;
    ssi.borderColor = VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE;
    ssi.compareEnable = VK_TRUE;
    ssi.compareOp = VK_COMPARE_OP_LESS_OR_EQUAL;
    VK_CHECK(vkCreateSampler(dev, &ssi, nullptr, &shadowSampler));

    for (auto& s : slots) {
        VkCommandPoolCreateInfo pci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
        pci.queueFamilyIndex = ctx->queueFamily;
        VK_CHECK(vkCreateCommandPool(dev, &pci, nullptr, &s.pool));
        VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        ai.commandPool = s.pool;
        ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        ai.commandBufferCount = 1;
        VK_CHECK(vkAllocateCommandBuffers(dev, &ai, &s.cmd));
        VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        fci.flags = VK_FENCE_CREATE_SIGNALED_BIT;
        VK_CHECK(vkCreateFence(dev, &fci, nullptr, &s.fence));
        VkSemaphoreCreateInfo semi{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
        VK_CHECK(vkCreateSemaphore(dev, &semi, nullptr, &s.acquired));
        s.frameData = ctx->createBuffer(sizeof(GpuFrameData), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, MemType::Upload);
        s.viewData = ctx->createBuffer(sizeof(GpuViewData) * kViews, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                                       MemType::Upload);
        s.statsReadback = ctx->createBuffer(16, VK_BUFFER_USAGE_TRANSFER_DST_BIT, MemType::Readback);
        s.lights = ctx->createBuffer(sizeof(GpuLight) * kMaxLights, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, MemType::Upload);
        s.shadowViews = ctx->createBuffer(sizeof(GpuShadowView) * kShadowTiles, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, MemType::Upload);
        s.postData = ctx->createBuffer(sizeof(GpuPostData), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, MemType::Upload);
        VkQueryPoolCreateInfo qci{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
        qci.queryType = VK_QUERY_TYPE_TIMESTAMP;
        qci.queryCount = kTimers;
        VK_CHECK(vkCreateQueryPool(dev, &qci, nullptr, &s.queries));
        vkResetQueryPool(dev, s.queries, 0, kTimers);
    }
    exposureBuf = ctx->createBuffer(16, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                                            VK_BUFFER_USAGE_TRANSFER_DST_BIT, MemType::GpuOnly);
    histogramBuf = ctx->createBuffer(256 * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                     MemType::GpuOnly);
    exposureReadback = ctx->createBuffer(16, VK_BUFFER_USAGE_TRANSFER_DST_BIT, MemType::Readback);
    ctx->immediateSubmit([&](VkCommandBuffer cmd) {
        vkCmdFillBuffer(cmd, exposureBuf.buffer, 0, VK_WHOLE_SIZE, 0);
        vkCmdFillBuffer(cmd, histogramBuf.buffer, 0, VK_WHOLE_SIZE, 0);
    });
    stats = ctx->createBuffer(16, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                                      VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                              MemType::GpuOnly);
    createPipelines();
    createEnvironment();
    {
        // Split-sum specular BRDF table (like Unreal's EnvBRDF), integrated once on the GPU.
        brdfLut = ctx->createImage(VK_FORMAT_R16G16_SFLOAT, {64, 64}, VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
                                   VK_IMAGE_ASPECT_COLOR_BIT);
        ctx->immediateSubmit([&](VkCommandBuffer cmd) {
            imageBarrier(cmd, brdfLut.image, VK_IMAGE_ASPECT_COLOR_BIT, VK_PIPELINE_STAGE_2_NONE, 0,
                         VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_WRITE_BIT, VK_IMAGE_LAYOUT_UNDEFINED,
                         VK_IMAGE_LAYOUT_GENERAL);
            dispatch(cmd, brdfLutPass, {{VK_NULL_HANDLE, brdfLut.view, VK_IMAGE_LAYOUT_GENERAL}}, nullptr, 0, 8, 8);
        });
        // LTC table (rectangle lights).
        ltcLut = ctx->createImage(VK_FORMAT_R32G32B32A32_SFLOAT, {64, 64}, VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                                  VK_IMAGE_ASPECT_COLOR_BIT);
        Buffer staging = ctx->createBuffer(sizeof(kLtcTable), VK_BUFFER_USAGE_TRANSFER_SRC_BIT, MemType::Upload);
        memcpy(staging.mapped, kLtcTable, sizeof(kLtcTable));
        ctx->flush(staging);
        ctx->immediateSubmit([&](VkCommandBuffer cmd) {
            imageBarrier(cmd, ltcLut.image, VK_IMAGE_ASPECT_COLOR_BIT, VK_PIPELINE_STAGE_2_NONE, 0, VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                         VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
            VkBufferImageCopy bic{};
            bic.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            bic.imageExtent = {64, 64, 1};
            vkCmdCopyBufferToImage(cmd, staging.buffer, ltcLut.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &bic);
            imageBarrier(cmd, ltcLut.image, VK_IMAGE_ASPECT_COLOR_BIT, VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                         VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                         VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        });
        ctx->destroyBuffer(staging);
    }
    createShadowMap(2048);
    {
        const uint32_t atlas = kShadowTileSize * kShadowGrid;
        shadowAtlas = ctx->createImageEx(VK_FORMAT_D32_SFLOAT, atlas, atlas, 1, 1,
                                         VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
                                         VK_IMAGE_ASPECT_DEPTH_BIT, false);
        auto make3D = [&](uint32_t w, uint32_t h, uint32_t d) {
            Image img;
            img.format = VK_FORMAT_R16G16B16A16_SFLOAT;
            img.extent = {w, h};
            VkImageCreateInfo ici{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
            ici.imageType = VK_IMAGE_TYPE_3D;
            ici.format = img.format;
            ici.extent = {w, h, d};
            ici.mipLevels = 1;
            ici.arrayLayers = 1;
            ici.samples = VK_SAMPLE_COUNT_1_BIT;
            ici.usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
            VmaAllocationCreateInfo aci{};
            aci.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
            VK_CHECK(vmaCreateImage(ctx->vma, &ici, &aci, &img.image, &img.alloc, nullptr));
            img.view = ctx->createView(img.image, img.format, VK_IMAGE_VIEW_TYPE_3D, VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1);
            return img;
        };
        for (auto& f : fogScatter) f = make3D(kFogW, kFogH, kFogD);
        fogIntegrated = make3D(kFogW, kFogH, kFogD);
        ctx->immediateSubmit([&](VkCommandBuffer cmd) {
            imageBarrier(cmd, shadowAtlas.image, VK_IMAGE_ASPECT_DEPTH_BIT, VK_PIPELINE_STAGE_2_NONE, 0,
                         VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT, VK_IMAGE_LAYOUT_UNDEFINED,
                         VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
            for (VkImage img : {fogScatter[0].image, fogScatter[1].image, fogIntegrated.image}) {
                imageBarrier(cmd, img, VK_IMAGE_ASPECT_COLOR_BIT, VK_PIPELINE_STAGE_2_NONE, 0, VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                             VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL);
                VkClearColorValue clear{{0, 0, 0, 1}};
                VkImageSubresourceRange r{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
                vkCmdClearColorImage(cmd, img, VK_IMAGE_LAYOUT_GENERAL, &clear, 1, &r);
            }
        });
    }
    {
        const VkImageUsageFlags u = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        voxAlbedo = ctx->createImage3D(VK_FORMAT_R32_UINT, kVoxelRes, 1, u);
        voxNormal = ctx->createImage3D(VK_FORMAT_R32_UINT, kVoxelRes, 1, u);
        voxEmission = ctx->createImage3D(VK_FORMAT_R32_UINT, kVoxelRes, 1, u);
        uint32_t mips = 1;
        while ((kVoxelRes >> mips) > 0) mips++;
        // All clipmap levels stacked along Z (128 x 128 x 128*levels): one binding, mips stay per level.
        voxRadiance = ctx->createImage3D(VK_FORMAT_R16G16B16A16_SFLOAT, kVoxelRes, mips,
                                         VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                                         kVoxelRes * kVoxLevels);
        voxRadianceUpper = ctx->createView(voxRadiance.image, VK_FORMAT_R16G16B16A16_SFLOAT, VK_IMAGE_VIEW_TYPE_3D,
                                           VK_IMAGE_ASPECT_COLOR_BIT, 1, mips - 1, 0, 1);
        voxNormalVol = ctx->createImage3D(VK_FORMAT_R8G8B8A8_SNORM, kVoxelRes, mips,
                                          VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                                          kVoxelRes * kVoxLevels);
        voxNormalUpper = ctx->createView(voxNormalVol.image, VK_FORMAT_R8G8B8A8_SNORM, VK_IMAGE_VIEW_TYPE_3D,
                                         VK_IMAGE_ASPECT_COLOR_BIT, 1, mips - 1, 0, 1);
        for (uint32_t m = 0; m < mips; m++)
            voxNormalMipViews.push_back(ctx->createView(voxNormalVol.image, VK_FORMAT_R8G8B8A8_SNORM, VK_IMAGE_VIEW_TYPE_3D,
                                                        VK_IMAGE_ASPECT_COLOR_BIT, m, 1, 0, 1));
        for (uint32_t m = 0; m < mips; m++)
            voxRadianceMipViews.push_back(ctx->createView(voxRadiance.image, VK_FORMAT_R16G16B16A16_SFLOAT,
                                                          VK_IMAGE_VIEW_TYPE_3D, VK_IMAGE_ASPECT_COLOR_BIT, m, 1, 0, 1));
        ctx->immediateSubmit([&](VkCommandBuffer cmd) {
            for (VkImage img : {voxAlbedo.image, voxNormal.image, voxEmission.image, voxRadiance.image, voxNormalVol.image}) {
                imageBarrier(cmd, img, VK_IMAGE_ASPECT_COLOR_BIT, VK_PIPELINE_STAGE_2_NONE, 0, VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                             VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL);
                VkClearColorValue zero{};
                VkImageSubresourceRange range{VK_IMAGE_ASPECT_COLOR_BIT, 0, VK_REMAINING_MIP_LEVELS, 0, 1};
                vkCmdClearColorImage(cmd, img, VK_IMAGE_LAYOUT_GENERAL, &zero, 1, &range);
            }
        });
        VkSamplerCreateInfo vs{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
        vs.magFilter = vs.minFilter = VK_FILTER_LINEAR;
        vs.mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR;
        vs.addressModeU = vs.addressModeV = vs.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER;
        vs.borderColor = VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK;  // outside the volume = empty space
        vs.maxLod = VK_LOD_CLAMP_NONE;
        VK_CHECK(vkCreateSampler(ctx->device, &vs, nullptr, &volumeSampler));
    }
    onSwapchainRecreated();
}

void Renderer::createPipelines() {
    VkDevice dev = ctx->device;
    const VkShaderStageFlags drawStages =
        VK_SHADER_STAGE_TASK_BIT_EXT | VK_SHADER_STAGE_MESH_BIT_EXT | VK_SHADER_STAGE_FRAGMENT_BIT;
    {
        VkDescriptorSetLayoutBinding b[4] = {
            {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_TASK_BIT_EXT, nullptr},
            {1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
            {2, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
            {3, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr}};
        VkDescriptorSetLayoutCreateInfo sci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        sci.flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR;
        sci.bindingCount = 4;
        sci.pBindings = b;
        VK_CHECK(vkCreateDescriptorSetLayout(dev, &sci, nullptr, &drawSetLayout));
        VkPushConstantRange pcr{drawStages, 0, sizeof(DrawPush)};
        VkPipelineLayoutCreateInfo lci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        VkDescriptorSetLayout layouts[2] = {drawSetLayout, textures->setLayout};
        lci.setLayoutCount = 2;
        lci.pSetLayouts = layouts;
        lci.pushConstantRangeCount = 1;
        lci.pPushConstantRanges = &pcr;
        VK_CHECK(vkCreatePipelineLayout(dev, &lci, nullptr, &drawLayout));
    }

    auto stage = [](VkShaderStageFlagBits s, VkShaderModule m) {
        return VkPipelineShaderStageCreateInfo{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, s, m, "main"};
    };
    VkPipelineViewportStateCreateInfo vp{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
    vp.viewportCount = 1;
    vp.scissorCount = 1;
    VkPipelineMultisampleStateCreateInfo msaa{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
    msaa.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;

    // ---- G-buffer (task -> mesh -> fragment)
    {
        VkShaderModule task = ctx->loadShader("meshlet.task.spv");
        VkShaderModule mesh = ctx->loadShader("meshlet.mesh.spv");
        VkShaderModule frag = ctx->loadShader("gbuffer.frag.spv");
        VkPipelineShaderStageCreateInfo stages[3] = {stage(VK_SHADER_STAGE_TASK_BIT_EXT, task),
                                                     stage(VK_SHADER_STAGE_MESH_BIT_EXT, mesh),
                                                     stage(VK_SHADER_STAGE_FRAGMENT_BIT, frag)};
        VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
        rs.polygonMode = VK_POLYGON_MODE_FILL;
        rs.cullMode = VK_CULL_MODE_NONE;  // culled per primitive in the mesh shader
        rs.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
        rs.lineWidth = 1.0f;
        VkPipelineDepthStencilStateCreateInfo ds{VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
        ds.depthTestEnable = VK_TRUE;
        ds.depthWriteEnable = VK_TRUE;
        ds.depthCompareOp = VK_COMPARE_OP_GREATER;
        VkPipelineColorBlendAttachmentState att[4]{};
        for (auto& a : att) a.colorWriteMask = 0xF;
        VkPipelineColorBlendStateCreateInfo cb{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
        cb.attachmentCount = 4;
        cb.pAttachments = att;
        VkDynamicState dyn[] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
        VkPipelineDynamicStateCreateInfo dsi{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};
        dsi.dynamicStateCount = 2;
        dsi.pDynamicStates = dyn;
        VkFormat formats[4] = {kBaseFormat, kNormalFormat, kVelocityFormat, kEmissionFormat};
        VkPipelineRenderingCreateInfo ri{VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO};
        ri.colorAttachmentCount = 4;
        ri.pColorAttachmentFormats = formats;
        ri.depthAttachmentFormat = kDepthFormat;
        VkGraphicsPipelineCreateInfo gci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, &ri};
        gci.stageCount = 3;
        gci.pStages = stages;
        gci.pViewportState = &vp;
        gci.pRasterizationState = &rs;
        gci.pMultisampleState = &msaa;
        gci.pDepthStencilState = &ds;
        gci.pColorBlendState = &cb;
        gci.pDynamicState = &dsi;
        gci.layout = drawLayout;
        VK_CHECK(vkCreateGraphicsPipelines(dev, VK_NULL_HANDLE, 1, &gci, nullptr, &gbufferPipeline));
        vkDestroyShaderModule(dev, task, nullptr);
        vkDestroyShaderModule(dev, mesh, nullptr);
        vkDestroyShaderModule(dev, frag, nullptr);
    }

    // ---- glass / transparency: back-face thickness pass + forward shading (blended)
    {
        VkDescriptorSetLayoutBinding b[11];
        for (uint32_t i = 0; i < 11; i++)
            b[i] = {i, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1,
                    i == 0 ? (VkShaderStageFlags)VK_SHADER_STAGE_TASK_BIT_EXT : (VkShaderStageFlags)VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};
        VkDescriptorSetLayoutCreateInfo sci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        sci.flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR;
        sci.bindingCount = 11;
        sci.pBindings = b;
        VK_CHECK(vkCreateDescriptorSetLayout(dev, &sci, nullptr, &transSetLayout));
        VkPushConstantRange pcr{drawStages, 0, sizeof(GlassPush)};
        VkPipelineLayoutCreateInfo lci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        VkDescriptorSetLayout layouts[2] = {transSetLayout, textures->setLayout};
        lci.setLayoutCount = 2;
        lci.pSetLayouts = layouts;
        lci.pushConstantRangeCount = 1;
        lci.pPushConstantRanges = &pcr;
        VK_CHECK(vkCreatePipelineLayout(dev, &lci, nullptr, &transLayout));

        VkShaderModule task = ctx->loadShader("meshlet.task.spv");
        VkShaderModule mesh = ctx->loadShader("meshlet.mesh.spv");
        VkShaderModule backFrag = ctx->loadShader("trans_back.frag.spv");
        VkShaderModule glassFrag = ctx->loadShader("glass.frag.spv");
        VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
        rs.polygonMode = VK_POLYGON_MODE_FILL;
        rs.cullMode = VK_CULL_MODE_NONE;  // culled per primitive in the mesh shader
        rs.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
        rs.lineWidth = 1.0f;
        VkPipelineDepthStencilStateCreateInfo ds{VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
        ds.depthTestEnable = VK_TRUE;
        ds.depthWriteEnable = VK_TRUE;
        ds.depthCompareOp = VK_COMPARE_OP_GREATER;
        VkDynamicState dyn[] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
        VkPipelineDynamicStateCreateInfo dsi{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};
        dsi.dynamicStateCount = 2;
        dsi.pDynamicStates = dyn;

        // back faces: outward normal + depth of the nearest back face
        {
            VkPipelineShaderStageCreateInfo stages[3] = {stage(VK_SHADER_STAGE_TASK_BIT_EXT, task),
                                                         stage(VK_SHADER_STAGE_MESH_BIT_EXT, mesh),
                                                         stage(VK_SHADER_STAGE_FRAGMENT_BIT, backFrag)};
            VkPipelineColorBlendAttachmentState att{};
            att.colorWriteMask = 0xF;
            VkPipelineColorBlendStateCreateInfo cb{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
            cb.attachmentCount = 1;
            cb.pAttachments = &att;
            VkFormat fmt = VK_FORMAT_R16G16B16A16_SFLOAT;
            VkPipelineRenderingCreateInfo ri{VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO};
            ri.colorAttachmentCount = 1;
            ri.pColorAttachmentFormats = &fmt;
            ri.depthAttachmentFormat = kDepthFormat;
            VkGraphicsPipelineCreateInfo gci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, &ri};
            gci.stageCount = 3;
            gci.pStages = stages;
            gci.pViewportState = &vp;
            gci.pRasterizationState = &rs;
            gci.pMultisampleState = &msaa;
            gci.pDepthStencilState = &ds;
            gci.pColorBlendState = &cb;
            gci.pDynamicState = &dsi;
            gci.layout = transLayout;
            VK_CHECK(vkCreateGraphicsPipelines(dev, VK_NULL_HANDLE, 1, &gci, nullptr, &transBackPipeline));
        }
        // glass / alpha: HDR colour + velocity, blended with the shader's alpha, depth tested and written
        {
            VkPipelineShaderStageCreateInfo stages[3] = {stage(VK_SHADER_STAGE_TASK_BIT_EXT, task),
                                                         stage(VK_SHADER_STAGE_MESH_BIT_EXT, mesh),
                                                         stage(VK_SHADER_STAGE_FRAGMENT_BIT, glassFrag)};
            VkPipelineColorBlendAttachmentState att[2]{};
            for (auto& a : att) {
                a.blendEnable = VK_TRUE;
                a.srcColorBlendFactor = VK_BLEND_FACTOR_SRC_ALPHA;
                a.dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
                a.colorBlendOp = VK_BLEND_OP_ADD;
                a.srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
                a.dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
                a.alphaBlendOp = VK_BLEND_OP_ADD;
                a.colorWriteMask = 0xF;
            }
            VkPipelineColorBlendStateCreateInfo cb{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
            cb.attachmentCount = 2;
            cb.pAttachments = att;
            VkFormat fmts[2] = {kHdrFormat, kVelocityFormat};
            VkPipelineRenderingCreateInfo ri{VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO};
            ri.colorAttachmentCount = 2;
            ri.pColorAttachmentFormats = fmts;
            ri.depthAttachmentFormat = kDepthFormat;
            VkGraphicsPipelineCreateInfo gci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, &ri};
            gci.stageCount = 3;
            gci.pStages = stages;
            gci.pViewportState = &vp;
            gci.pRasterizationState = &rs;
            gci.pMultisampleState = &msaa;
            gci.pDepthStencilState = &ds;
            gci.pColorBlendState = &cb;
            gci.pDynamicState = &dsi;
            gci.layout = transLayout;
            VK_CHECK(vkCreateGraphicsPipelines(dev, VK_NULL_HANDLE, 1, &gci, nullptr, &glassPipeline));
        }
        for (VkShaderModule m : {task, mesh, backFrag, glassFrag}) vkDestroyShaderModule(dev, m, nullptr);
    }

    // ---- shadow depth (task -> mesh, no fragment shader)
    {
        VkShaderModule task = ctx->loadShader("meshlet.task.spv");
        VkShaderModule mesh = ctx->loadShader("meshlet_shadow.mesh.spv");
        VkPipelineShaderStageCreateInfo stages[2] = {stage(VK_SHADER_STAGE_TASK_BIT_EXT, task),
                                                     stage(VK_SHADER_STAGE_MESH_BIT_EXT, mesh)};
        VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
        rs.depthClampEnable = VK_TRUE;  // casters between the light and the near plane still cast
        rs.polygonMode = VK_POLYGON_MODE_FILL;
        rs.cullMode = VK_CULL_MODE_NONE;
        rs.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
        rs.depthBiasEnable = VK_TRUE;
        rs.lineWidth = 1.0f;
        VkPipelineDepthStencilStateCreateInfo ds{VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
        ds.depthTestEnable = VK_TRUE;
        ds.depthWriteEnable = VK_TRUE;
        ds.depthCompareOp = VK_COMPARE_OP_LESS;
        VkPipelineColorBlendStateCreateInfo cb{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
        VkDynamicState dyn[] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR, VK_DYNAMIC_STATE_DEPTH_BIAS};
        VkPipelineDynamicStateCreateInfo dsi{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};
        dsi.dynamicStateCount = 3;
        dsi.pDynamicStates = dyn;
        VkPipelineRenderingCreateInfo ri{VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO};
        ri.depthAttachmentFormat = kShadowFormat;
        VkGraphicsPipelineCreateInfo gci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, &ri};
        gci.stageCount = 2;
        gci.pStages = stages;
        gci.pViewportState = &vp;
        gci.pRasterizationState = &rs;
        gci.pMultisampleState = &msaa;
        gci.pDepthStencilState = &ds;
        gci.pColorBlendState = &cb;
        gci.pDynamicState = &dsi;
        gci.layout = drawLayout;
        VK_CHECK(vkCreateGraphicsPipelines(dev, VK_NULL_HANDLE, 1, &gci, nullptr, &shadowPipeline));
        rs.depthClampEnable = VK_FALSE;  // perspective light views clip normally
        VK_CHECK(vkCreateGraphicsPipelines(dev, VK_NULL_HANDLE, 1, &gci, nullptr, &localShadowPipeline));
        // Cut-out / partially transparent casters (sun cascades): + fragment shader that discards.
        rs.depthClampEnable = VK_TRUE;
        VkShaderModule maskMesh = ctx->loadShader("meshlet_shadowmask.mesh.spv");
        VkShaderModule maskFrag = ctx->loadShader("shadow_mask.frag.spv");
        VkPipelineShaderStageCreateInfo maskStages[3] = {stage(VK_SHADER_STAGE_TASK_BIT_EXT, task),
                                                         stage(VK_SHADER_STAGE_MESH_BIT_EXT, maskMesh),
                                                         stage(VK_SHADER_STAGE_FRAGMENT_BIT, maskFrag)};
        gci.stageCount = 3;
        gci.pStages = maskStages;
        VK_CHECK(vkCreateGraphicsPipelines(dev, VK_NULL_HANDLE, 1, &gci, nullptr, &shadowMaskPipeline));
        vkDestroyShaderModule(dev, maskMesh, nullptr);
        vkDestroyShaderModule(dev, maskFrag, nullptr);
        vkDestroyShaderModule(dev, task, nullptr);
        vkDestroyShaderModule(dev, mesh, nullptr);
    }

    // ---- voxelization (no attachments; fragments write into 3D images)
    {
        VkShaderModule task = ctx->loadShader("meshlet.task.spv");
        VkShaderModule mesh = ctx->loadShader("meshlet.mesh.spv");
        VkShaderModule frag = ctx->loadShader("voxelize.frag.spv");
        VkPipelineShaderStageCreateInfo stages[3] = {stage(VK_SHADER_STAGE_TASK_BIT_EXT, task),
                                                     stage(VK_SHADER_STAGE_MESH_BIT_EXT, mesh),
                                                     stage(VK_SHADER_STAGE_FRAGMENT_BIT, frag)};
        VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
        rs.polygonMode = VK_POLYGON_MODE_FILL;
        rs.cullMode = VK_CULL_MODE_NONE;
        rs.lineWidth = 1.0f;
        VkPipelineDepthStencilStateCreateInfo ds{VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
        VkPipelineColorBlendStateCreateInfo cb{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
        VkDynamicState dyn[] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
        VkPipelineDynamicStateCreateInfo dsi{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};
        dsi.dynamicStateCount = 2;
        dsi.pDynamicStates = dyn;
        VkPipelineRenderingCreateInfo ri{VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO};
        VkGraphicsPipelineCreateInfo gci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, &ri};
        gci.stageCount = 3;
        gci.pStages = stages;
        gci.pViewportState = &vp;
        gci.pRasterizationState = &rs;
        gci.pMultisampleState = &msaa;
        gci.pDepthStencilState = &ds;
        gci.pColorBlendState = &cb;
        gci.pDynamicState = &dsi;
        gci.layout = drawLayout;
        VK_CHECK(vkCreateGraphicsPipelines(dev, VK_NULL_HANDLE, 1, &gci, nullptr, &voxelPipeline));
        vkDestroyShaderModule(dev, task, nullptr);
        vkDestroyShaderModule(dev, mesh, nullptr);
        vkDestroyShaderModule(dev, frag, nullptr);
    }

    // ---- compute passes
    const VkDescriptorType S = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, I = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    lightingPass = makeCompute("lighting.comp.spv", {S, S, S, S, S, S, S, S, S, I, S, S, S, S, S, S, S, S, S, S, S, S, S}, sizeof(FramePush));
    sgiTracePass = makeCompute("sgi_trace.comp.spv", {S, S, S, S, S, S, S, I, S}, sizeof(FramePush));
    sgiFilterPass = makeCompute("sgi_filter.comp.spv", {S, S, S, S, S, I}, sizeof(FramePush));
    reflTracePass = makeCompute("refl_trace.comp.spv", {S, S, S, S, S, S, S, S, I, I, S}, sizeof(FramePush));
    reflResolvePass = makeCompute("refl_resolve.comp.spv", {S, S, S, S, S, S, S, I}, sizeof(FramePush));
    brdfLutPass = makeCompute("brdf_lut.comp.spv", {I}, 0);
    giDiffusePass = makeCompute("gi_diffuse.comp.spv", {S, S, S, S, I, S}, sizeof(FramePush));
    scenePyramidPass = makeCompute("scene_pyramid.comp.spv", {S, I, S, I}, sizeof(int32_t));
    voxelInjectPass = makeCompute("voxel_inject.comp.spv", {I, I, I, S, I, S, S, S, I, S}, sizeof(FramePush));
    fogInjectPass = makeCompute("fog_inject.comp.spv", {S, S, S, I, S, S}, sizeof(FramePush));
    fogIntegratePass = makeCompute("fog_integrate.comp.spv", {S, I}, sizeof(FramePush));
    voxelMipPass = makeCompute("voxel_mip.comp.spv", {S, I, S, I}, sizeof(VoxelMipPush));
    aoPass = makeCompute("ao.comp.spv", {S, S, I}, sizeof(FramePush));
    aoBlurPass = makeCompute("ao_blur.comp.spv", {S, S, S, I}, sizeof(FramePush));
    taaPass = makeCompute("taa.comp.spv", {S, S, S, S, I}, sizeof(TaaPush));
    histogramPass = makeCompute("exposure_histogram.comp.spv", {S}, sizeof(HistogramPush));
    adaptPass = makeCompute("exposure_adapt.comp.spv", {}, sizeof(HistogramPush));
    dofPass = makeCompute("dof.comp.spv", {S, S, S, I}, sizeof(PostPassPush));
    motionBlurPass = makeCompute("motion_blur.comp.spv", {S, S, S, I}, sizeof(PostPassPush));
    skyPass = makeCompute("sky.comp.spv", {I, S}, sizeof(SkyPush));
    prefilterPass = makeCompute("prefilter.comp.spv", {S, I}, sizeof(PrefilterPush));
    irradiancePass = makeCompute("irradiance.comp.spv", {S, I}, sizeof(IrradiancePush));
    bloomDownPass = makeCompute("bloom_down.comp.spv", {S, I}, sizeof(BloomDownPush));
    bloomUpPass = makeCompute("bloom_up.comp.spv", {S, I}, sizeof(BloomUpPush));
    hzbPass = makeCompute("hzb.comp.spv", {S, I}, sizeof(HzbPush));

    // ---- tonemap layout (pipeline depends on the swapchain format)
    {
        VkDescriptorSetLayoutBinding b[2] = {
            {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
            {1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr}};
        VkDescriptorSetLayoutCreateInfo sci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        sci.flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR;
        sci.bindingCount = 2;
        sci.pBindings = b;
        VK_CHECK(vkCreateDescriptorSetLayout(dev, &sci, nullptr, &tonemapSetLayout));
        VkPushConstantRange pcr{VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(TonemapPush)};
        VkPipelineLayoutCreateInfo lci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        lci.setLayoutCount = 1;
        lci.pSetLayouts = &tonemapSetLayout;
        lci.pushConstantRangeCount = 1;
        lci.pPushConstantRanges = &pcr;
        VK_CHECK(vkCreatePipelineLayout(dev, &lci, nullptr, &tonemapLayout));
    }
}

void Renderer::createShadowMap(uint32_t size) {
    shadowSize = size;
    shadowMap = ctx->createImageEx(kShadowFormat, size, size, 1, kCascades,
                                   VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
                                   VK_IMAGE_ASPECT_DEPTH_BIT, false);
    for (uint32_t i = 0; i < kCascades; i++)
        shadowLayerViews.push_back(
            ctx->createView(shadowMap.image, kShadowFormat, VK_IMAGE_VIEW_TYPE_2D, VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, i, 1));
    ctx->immediateSubmit([&](VkCommandBuffer cmd) {
        imageBarrier(cmd, shadowMap.image, VK_IMAGE_ASPECT_DEPTH_BIT, VK_PIPELINE_STAGE_2_NONE, 0,
                     VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                     VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    });
}

void Renderer::destroyShadowMap() {
    for (auto v : shadowLayerViews) vkDestroyImageView(ctx->device, v, nullptr);
    shadowLayerViews.clear();
    ctx->destroyImage(shadowMap);
}

void Renderer::createEnvironment() {
    const VkImageUsageFlags u = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
    skyCube = ctx->createImageEx(kHdrFormat, kSkySize, kSkySize, kSkyMips, 6,
                                 u | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                                 VK_IMAGE_ASPECT_COLOR_BIT, true);
    skyStorageView = ctx->createView(skyCube.image, kHdrFormat, VK_IMAGE_VIEW_TYPE_2D_ARRAY, VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 6);
    envSpec = ctx->createImageEx(kHdrFormat, kSpecSize, kSpecSize, kSpecMips, 6, u, VK_IMAGE_ASPECT_COLOR_BIT, true);
    for (uint32_t m = 0; m < kSpecMips; m++)
        envSpecMipViews.push_back(
            ctx->createView(envSpec.image, kHdrFormat, VK_IMAGE_VIEW_TYPE_2D_ARRAY, VK_IMAGE_ASPECT_COLOR_BIT, m, 1, 0, 6));
    envIrr = ctx->createImageEx(kHdrFormat, kIrrSize, kIrrSize, 1, 6, u, VK_IMAGE_ASPECT_COLOR_BIT, true);
    irrStorageView = ctx->createView(envIrr.image, kHdrFormat, VK_IMAGE_VIEW_TYPE_2D_ARRAY, VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 6);
    ctx->immediateSubmit([&](VkCommandBuffer cmd) {
        for (VkImage img : {skyCube.image, envSpec.image, envIrr.image})
            imageBarrier(cmd, img, VK_IMAGE_ASPECT_COLOR_BIT, VK_PIPELINE_STAGE_2_NONE, 0,
                         VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT,
                         VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL);
    });
    envValid = false;
}

void Renderer::createTargets() {
    VkExtent2D e = ctx->swapExtent;  // output resolution: TAA history and everything after it
    // Scene resolution (G-buffer, lighting, AO, GI, Hi-Z): lower than the output when upscaling.
    VkExtent2D r{std::max(1u, (uint32_t)std::lround(e.width / renderScale)), std::max(1u, (uint32_t)std::lround(e.height / renderScale))};
    renderExtent = r;
    const VkImageUsageFlags att = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
    const VkImageUsageFlags st = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
    gBase = ctx->createImage(kBaseFormat, r, att, VK_IMAGE_ASPECT_COLOR_BIT);
    gNormal = ctx->createImage(kNormalFormat, r, att, VK_IMAGE_ASPECT_COLOR_BIT);
    gEmission = ctx->createImage(kEmissionFormat, r, att, VK_IMAGE_ASPECT_COLOR_BIT);
    velocity = ctx->createImage(kVelocityFormat, r, att, VK_IMAGE_ASPECT_COLOR_BIT);
    depth = ctx->createImage(kDepthFormat, r, VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
                             VK_IMAGE_ASPECT_DEPTH_BIT);
    hdr = ctx->createImage(kHdrFormat, r, st | VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT, VK_IMAGE_ASPECT_COLOR_BIT);  // + glass pass
    {
        uint32_t mips = 1;
        while (mips < 7 && std::min(r.width >> mips, r.height >> mips) >= 4) mips++;
        sceneColor = ctx->createImageEx(kHdrFormat, r.width, r.height, mips, 1, st, VK_IMAGE_ASPECT_COLOR_BIT, false);
        for (uint32_t m = 0; m < mips; m++)
            sceneColorMipViews.push_back(
                ctx->createView(sceneColor.image, kHdrFormat, VK_IMAGE_VIEW_TYPE_2D, VK_IMAGE_ASPECT_COLOR_BIT, m, 1, 0, 1));
        opaqueDepth = ctx->createImage(VK_FORMAT_R32_SFLOAT, r, st, VK_IMAGE_ASPECT_COLOR_BIT);
        backDepth = ctx->createImage(kDepthFormat, r, VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
                                     VK_IMAGE_ASPECT_DEPTH_BIT);
        backNormal = ctx->createImage(VK_FORMAT_R16G16B16A16_SFLOAT, r, att, VK_IMAGE_ASPECT_COLOR_BIT);
    }
    for (auto& pi : post) pi = ctx->createImage(kHdrFormat, e, st, VK_IMAGE_ASPECT_COLOR_BIT);
    for (auto& d : dofHalf)
        d = ctx->createImage(kHdrFormat, {std::max(1u, e.width / 2), std::max(1u, e.height / 2)}, st, VK_IMAGE_ASPECT_COLOR_BIT);
    auto prevPow2 = [](uint32_t v) { uint32_t r = 1; while (r * 2 <= v) r *= 2; return r; };
    hzbSize = {prevPow2(r.width), prevPow2(r.height)};
    uint32_t hzbMips = 1;
    while ((std::max(hzbSize.width, hzbSize.height) >> hzbMips) > 0) hzbMips++;
    hzb = ctx->createImageEx(VK_FORMAT_R32_SFLOAT, hzbSize.width, hzbSize.height, hzbMips, 1, st,
                             VK_IMAGE_ASPECT_COLOR_BIT, false);
    for (uint32_t m = 0; m < hzbMips; m++)
        hzbMipViews.push_back(
            ctx->createView(hzb.image, VK_FORMAT_R32_SFLOAT, VK_IMAGE_VIEW_TYPE_2D, VK_IMAGE_ASPECT_COLOR_BIT, m, 1, 0, 1));
    aoRaw = ctx->createImage(kAoFormat, r, st, VK_IMAGE_ASPECT_COLOR_BIT);
    giHalf = ctx->createImage(kHdrFormat, {(r.width + 1) / 2, (r.height + 1) / 2}, st, VK_IMAGE_ASPECT_COLOR_BIT);
    for (auto& g : giHist)
        g = ctx->createImage(kHdrFormat, {(r.width + 1) / 2, (r.height + 1) / 2}, st | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                             VK_IMAGE_ASPECT_COLOR_BIT);
    giValid = false;
    ao = ctx->createImage(kAoFormat, r, st, VK_IMAGE_ASPECT_COLOR_BIT);
    for (auto& h : history) h = ctx->createImage(kHdrFormat, e, st | VK_IMAGE_USAGE_TRANSFER_DST_BIT, VK_IMAGE_ASPECT_COLOR_BIT);
    {
        VkExtent2D rh{std::max(1u, (r.width + 1) / 2), std::max(1u, (r.height + 1) / 2)};
        reflRay = ctx->createImage(kHdrFormat, rh, st, VK_IMAGE_ASPECT_COLOR_BIT);
        reflRayDir = ctx->createImage(kHdrFormat, rh, st, VK_IMAGE_ASPECT_COLOR_BIT);
        for (auto& h : reflHist) h = ctx->createImage(kHdrFormat, r, st | VK_IMAGE_USAGE_TRANSFER_DST_BIT, VK_IMAGE_ASPECT_COLOR_BIT);
        reflValid = false;
    }

    uint32_t bw = std::max(1u, e.width / 2), bh = std::max(1u, e.height / 2);
    uint32_t mips = 1;
    while (mips < 6 && std::min(bw >> mips, bh >> mips) >= 8) mips++;
    bloom = ctx->createImageEx(kHdrFormat, bw, bh, mips, 1, st, VK_IMAGE_ASPECT_COLOR_BIT, false);
    for (uint32_t m = 0; m < mips; m++)
        bloomMipViews.push_back(
            ctx->createView(bloom.image, kHdrFormat, VK_IMAGE_VIEW_TYPE_2D, VK_IMAGE_ASPECT_COLOR_BIT, m, 1, 0, 1));

    // Compute-written images live in GENERAL for their whole life.
    ctx->immediateSubmit([&](VkCommandBuffer cmd) {
        for (VkImage img : {hdr.image, giHist[0].image, giHist[1].image, reflRay.image, reflRayDir.image, reflHist[0].image, reflHist[1].image, sceneColor.image, opaqueDepth.image, giHalf.image, aoRaw.image, ao.image, history[0].image, history[1].image, bloom.image, hzb.image,
                            post[0].image, post[1].image, dofHalf[0].image, dofHalf[1].image})
            imageBarrier(cmd, img, VK_IMAGE_ASPECT_COLOR_BIT, VK_PIPELINE_STAGE_2_NONE, 0,
                         VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT,
                         VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL);
        VkClearColorValue zero{};
        VkImageSubresourceRange range{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        for (VkImage img : {history[0].image, history[1].image})
            vkCmdClearColorImage(cmd, img, VK_IMAGE_LAYOUT_GENERAL, &zero, 1, &range);
        for (VkImage img : {reflHist[0].image, reflHist[1].image, giHist[0].image, giHist[1].image})
            vkCmdClearColorImage(cmd, img, VK_IMAGE_LAYOUT_GENERAL, &zero, 1, &range);
    });
    captureBuffer = ctx->createBuffer((VkDeviceSize)e.width * e.height * 4, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                      MemType::Readback);
    historyValid = false;
}

void Renderer::destroyTargets() {
    for (Image* img : {&gBase, &gNormal, &gEmission, &velocity, &depth, &hdr, &giHist[0], &giHist[1], &reflRay, &reflRayDir, &reflHist[0], &reflHist[1], &sceneColor, &opaqueDepth, &backDepth, &backNormal, &giHalf, &aoRaw, &ao, &history[0], &history[1], &bloom, &hzb,
                       &post[0], &post[1], &dofHalf[0], &dofHalf[1]})
        ctx->destroyImage(*img);
    for (auto v : hzbMipViews) vkDestroyImageView(ctx->device, v, nullptr);
    hzbMipViews.clear();
    for (auto v : bloomMipViews) vkDestroyImageView(ctx->device, v, nullptr);
    bloomMipViews.clear();
    for (auto v : sceneColorMipViews) vkDestroyImageView(ctx->device, v, nullptr);
    sceneColorMipViews.clear();

    ctx->destroyBuffer(captureBuffer);
}

void Renderer::onSwapchainRecreated() {
    VkDevice dev = ctx->device;
    destroyTargets();
    createTargets();

    for (auto s : renderDone) vkDestroySemaphore(dev, s, nullptr);
    renderDone.resize(ctx->swapImages.size());
    for (auto& s : renderDone) {
        VkSemaphoreCreateInfo sci{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
        VK_CHECK(vkCreateSemaphore(dev, &sci, nullptr, &s));
    }

    if (tonemapPipeline && tonemapFormat == ctx->swapFormat) return;
    if (tonemapPipeline) vkDestroyPipeline(dev, tonemapPipeline, nullptr);
    VkShaderModule vs = ctx->loadShader("fullscreen.vert.spv");
    VkShaderModule fs = ctx->loadShader("tonemap.frag.spv");
    VkPipelineShaderStageCreateInfo stages[2] = {
        {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_VERTEX_BIT, vs, "main"},
        {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_FRAGMENT_BIT, fs, "main"}};
    VkPipelineVertexInputStateCreateInfo vi{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
    VkPipelineInputAssemblyStateCreateInfo ia{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
    ia.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    VkPipelineViewportStateCreateInfo vp{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
    vp.viewportCount = 1;
    vp.scissorCount = 1;
    VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
    rs.polygonMode = VK_POLYGON_MODE_FILL;
    rs.cullMode = VK_CULL_MODE_NONE;
    rs.lineWidth = 1.0f;
    VkPipelineMultisampleStateCreateInfo msaa{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
    msaa.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
    VkPipelineDepthStencilStateCreateInfo ds{VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
    VkPipelineColorBlendAttachmentState att{};
    att.colorWriteMask = 0xF;
    VkPipelineColorBlendStateCreateInfo cb{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
    cb.attachmentCount = 1;
    cb.pAttachments = &att;
    VkDynamicState dyn[] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
    VkPipelineDynamicStateCreateInfo dsi{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};
    dsi.dynamicStateCount = 2;
    dsi.pDynamicStates = dyn;
    VkPipelineRenderingCreateInfo ri{VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO};
    ri.colorAttachmentCount = 1;
    ri.pColorAttachmentFormats = &ctx->swapFormat;
    VkGraphicsPipelineCreateInfo gci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, &ri};
    gci.stageCount = 2;
    gci.pStages = stages;
    gci.pVertexInputState = &vi;
    gci.pInputAssemblyState = &ia;
    gci.pViewportState = &vp;
    gci.pRasterizationState = &rs;
    gci.pMultisampleState = &msaa;
    gci.pDepthStencilState = &ds;
    gci.pColorBlendState = &cb;
    gci.pDynamicState = &dsi;
    gci.layout = tonemapLayout;
    VK_CHECK(vkCreateGraphicsPipelines(dev, VK_NULL_HANDLE, 1, &gci, nullptr, &tonemapPipeline));
    tonemapFormat = ctx->swapFormat;
    vkDestroyShaderModule(dev, vs, nullptr);
    vkDestroyShaderModule(dev, fs, nullptr);
}

void Renderer::destroy() {
    VkDevice dev = ctx->device;
    vkDeviceWaitIdle(dev);
    destroyTargets();
    destroyShadowMap();
    ctx->destroyImage(skyCube);
    ctx->destroyImage(envSpec);
    ctx->destroyImage(envIrr);
    vkDestroyImageView(dev, skyStorageView, nullptr);
    vkDestroyImageView(dev, irrStorageView, nullptr);
    for (auto v : envSpecMipViews) vkDestroyImageView(dev, v, nullptr);
    for (auto& s : slots) {
        vkDestroyCommandPool(dev, s.pool, nullptr);
        vkDestroyFence(dev, s.fence, nullptr);
        vkDestroySemaphore(dev, s.acquired, nullptr);
        vkDestroyQueryPool(dev, s.queries, nullptr);
        ctx->destroyBuffer(s.frameData);
        ctx->destroyBuffer(s.viewData);
        ctx->destroyBuffer(s.statsReadback);
        ctx->destroyBuffer(s.lights);
        ctx->destroyBuffer(s.shadowViews);
        ctx->destroyBuffer(s.postData);
    }
    for (auto s : renderDone) vkDestroySemaphore(dev, s, nullptr);
    ctx->destroyBuffer(stats);
    ctx->destroyBuffer(exposureBuf);
    ctx->destroyBuffer(histogramBuf);
    ctx->destroyBuffer(exposureReadback);
    ctx->destroyBuffer(visibility);
    vkDestroyDescriptorSetLayout(dev, drawSetLayout, nullptr);
    for (ComputePass* p : {&sgiTracePass, &sgiFilterPass, &reflTracePass, &reflResolvePass, &brdfLutPass, &scenePyramidPass, &giDiffusePass, &histogramPass, &adaptPass, &dofPass, &motionBlurPass, &fogInjectPass, &fogIntegratePass, &voxelInjectPass, &voxelMipPass, &hzbPass, &lightingPass, &aoPass, &aoBlurPass, &taaPass, &skyPass, &prefilterPass, &irradiancePass,
                           &bloomDownPass, &bloomUpPass})
        destroyCompute(*p);
    vkDestroyPipeline(dev, gbufferPipeline, nullptr);
    vkDestroyPipeline(dev, transBackPipeline, nullptr);
    vkDestroyPipeline(dev, shadowMaskPipeline, nullptr);
    vkDestroyPipeline(dev, glassPipeline, nullptr);
    vkDestroyPipelineLayout(dev, transLayout, nullptr);
    vkDestroyDescriptorSetLayout(dev, transSetLayout, nullptr);
    vkDestroyPipeline(dev, shadowPipeline, nullptr);
    vkDestroyPipeline(dev, voxelPipeline, nullptr);
    vkDestroyPipeline(dev, localShadowPipeline, nullptr);
    for (Image* img : {&shadowAtlas, &fogScatter[0], &fogScatter[1], &fogIntegrated, &brdfLut, &ltcLut}) ctx->destroyImage(*img);
    for (Image* img : {&voxAlbedo, &voxNormal, &voxEmission, &voxRadiance, &voxNormalVol}) ctx->destroyImage(*img);
    for (auto v : voxNormalMipViews) vkDestroyImageView(dev, v, nullptr);
    vkDestroyImageView(dev, voxNormalUpper, nullptr);
    for (auto v : voxRadianceMipViews) vkDestroyImageView(dev, v, nullptr);
    vkDestroyImageView(dev, voxRadianceUpper, nullptr);
    vkDestroySampler(dev, volumeSampler, nullptr);
    vkDestroyPipeline(dev, tonemapPipeline, nullptr);
    vkDestroyPipelineLayout(dev, drawLayout, nullptr);
    vkDestroyPipelineLayout(dev, tonemapLayout, nullptr);
    vkDestroyDescriptorSetLayout(dev, tonemapSetLayout, nullptr);
    for (VkSampler s : {linearSampler, pointSampler, shadowSampler, cubeSampler}) vkDestroySampler(dev, s, nullptr);
}

// ------------------------------------------------------------------ environment + shadows
void Renderer::bakeEnvironment(VkCommandBuffer cmd, const LightingInput& light, const RenderSettings& rs) {
    memoryBarrier(cmd, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT,
                  VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_WRITE_BIT);
    bool hdri = textures->slot(light.hdriTexture) >= 0;
    SkyPush sp{glm::normalize(light.sunDir), light.sunIntensity, light.sunColor, (rs.proceduralSky && (!light.fromBlender || rs.overrideBlenderWorld)) ? 1u : 0u,
               light.worldColor, kSkySize, rs.skyIntensity, light.hdriStrength, light.hdriRotation, hdri ? 1u : 0u};
    dispatch(cmd, skyPass,
             {{VK_NULL_HANDLE, skyStorageView, VK_IMAGE_LAYOUT_GENERAL},
              {textures->sampler, textures->view(light.hdriTexture), VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL}},
             &sp, sizeof(sp), kSkySize / 8, kSkySize / 8, 6);
    // Mip chain for filtered importance sampling.
    for (uint32_t m = 1; m < kSkyMips; m++) {
        memoryBarrier(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                      VK_ACCESS_2_SHADER_WRITE_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                      VK_ACCESS_2_TRANSFER_READ_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT);
        int32_t s = (int32_t)(kSkySize >> (m - 1)), d = (int32_t)(kSkySize >> m);
        VkImageBlit blit{};
        blit.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, m - 1, 0, 6};
        blit.srcOffsets[1] = {s, s, 1};
        blit.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, m, 0, 6};
        blit.dstOffsets[1] = {d, d, 1};
        vkCmdBlitImage(cmd, skyCube.image, VK_IMAGE_LAYOUT_GENERAL, skyCube.image, VK_IMAGE_LAYOUT_GENERAL, 1, &blit,
                       VK_FILTER_LINEAR);
    }
    memoryBarrier(cmd, VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                  VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_READ_BIT);
    for (uint32_t m = 0; m < kSpecMips; m++) {
        uint32_t size = kSpecSize >> m;
        PrefilterPush pp{(float)m / (float)(kSpecMips - 1), size, (float)kSkySize, m == 0 ? 1u : 96u};
        dispatch(cmd, prefilterPass,
                 {{cubeSampler, skyCube.view, VK_IMAGE_LAYOUT_GENERAL},
                  {VK_NULL_HANDLE, envSpecMipViews[m], VK_IMAGE_LAYOUT_GENERAL}},
                 &pp, sizeof(pp), (size + 7) / 8, (size + 7) / 8, 6);
    }
    IrradiancePush ip{kIrrSize, 4.0f};
    dispatch(cmd, irradiancePass,
             {{cubeSampler, skyCube.view, VK_IMAGE_LAYOUT_GENERAL}, {VK_NULL_HANDLE, irrStorageView, VK_IMAGE_LAYOUT_GENERAL}},
             &ip, sizeof(ip), kIrrSize / 8, kIrrSize / 8, 6);
    memoryBarrier(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_WRITE_BIT,
                  VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_READ_BIT);
    envValid = true;
}

void Renderer::computeCascades(const CameraInput& cam, const glm::vec3& sunDir, const RenderSettings& rs,
                               GpuFrameData& fd, GpuViewData* views) {
    VkExtent2D e = ctx->swapExtent;
    float aspect = (float)e.width / (float)e.height;
    glm::mat4 invView = glm::inverse(cam.view);
    float nearZ = cam.ortho ? 0.0f : std::max(cam.nearZ, 0.01f);
    float D = std::max(rs.shadowDistance, nearZ + 1.0f);
    float splits[kCascades];
    for (uint32_t i = 0; i < kCascades; i++) {
        float p = (float)(i + 1) / kCascades;
        float lg = std::max(nearZ, 0.05f) * std::pow(D / std::max(nearZ, 0.05f), p);
        float un = nearZ + (D - nearZ) * p;
        splits[i] = un + (lg - un) * rs.cascadeLambda;
    }
    // Looking at something close (a robot part): the first cascade ends just past it, so its texels are small
    // (with the usual splits it covers ~6 m: 6 mm texels, visibly stepped on centimetre parts).
    if (cam.focusDistance > 0.0f && !cam.ortho) {
        splits[0] = std::min(splits[0], std::max(1.0f, cam.focusDistance * 1.6f));
        for (uint32_t i = 1; i < kCascades; i++) splits[i] = std::max(splits[i], splits[i - 1] * 1.5f);
        splits[kCascades - 1] = std::max(splits[kCascades - 1], D);
    }
    glm::vec3 L = glm::normalize(sunDir);
    glm::vec3 up = std::fabs(L.z) > 0.99f ? glm::vec3(0, 1, 0) : glm::vec3(0, 0, 1);
    glm::mat4 lightView = glm::lookAt(glm::vec3(0.0f), L, up);
    float tanH = std::tan(cam.fovY * 0.5f);
    bool sunMoved = glm::length(L - lastSunDir) > 1e-5f;
    lastSunDir = L;
    glm::vec3 camPos(invView[3]), camFwd = -glm::normalize(glm::vec3(invView[2]));
    for (uint32_t c = 0; c < kCascades; c++) {
        // Cascades 0-1 every frame, 2 every 2nd frame, 3 every 4th frame (different phases).
        bool due = c < 2 || !rs.shadowCache || (c == 2 && (frameIndex & 1) == 0) || (c == 3 && (frameIndex & 3) == 1);
        // A moving object refreshes the cached cascades whose depth slice it is in (plus a margin for its shadow).
        bool moved = false;
        float lo = c == 0 ? 0.0f : splits[c - 1], hi = splits[c];
        for (const glm::vec4& sp : movedSpheres) {
            float d = glm::dot(glm::vec3(sp) - camPos, camFwd), m = sp.w + 3.0f;
            if (d + m >= lo && d - m <= hi) {
                moved = true;
                break;
            }
        }
        cascadeRender[c] = due || !cascadeValid[c] || sunMoved || moved;
        fd.cascadeSplits[c] = splits[c];
        if (!cascadeRender[c]) {
            fd.shadowMatrices[c] = cascadeMatrix[c];
            fd.cascadeTexel[c] = cascadeTexelSize[c];
            views[2 + c] = cascadeView[c];
            continue;
        }
        float margin = (c >= 2 && rs.shadowCache) ? 1.15f : 1.0f;  // cached cascades must still cover the view
        float zn = c == 0 ? nearZ : splits[c - 1];
        float zf = splits[c];
        glm::vec3 corners[8];
        int k = 0;
        for (float z : {zn, zf}) {
            float hy = cam.ortho ? cam.orthoHalfHeight : z * tanH;
            float hx = hy * aspect;
            for (float sx : {-1.0f, 1.0f})
                for (float sy : {-1.0f, 1.0f}) corners[k++] = {sx * hx, sy * hy, -z};
        }
        glm::vec3 center(0.0f);
        for (auto& p : corners) center += p;
        center /= 8.0f;
        float radius = 0.0f;
        for (auto& p : corners) radius = std::max(radius, glm::length(p - center));
        radius = std::ceil(radius * margin * 16.0f) / 16.0f;  // constant while the camera only moves/rotates
        glm::vec3 cw = glm::vec3(invView * glm::vec4(center, 1.0f));
        float texel = 2.0f * radius / (float)shadowSize;
        glm::vec3 cl = glm::vec3(lightView * glm::vec4(cw, 1.0f));
        // Snap to whole shadow texels -> shadow edges never crawl when the camera moves.
        cl.x = std::floor(cl.x / texel) * texel;
        cl.y = std::floor(cl.y / texel) * texel;
        glm::mat4 P(0.0f);
        P[0][0] = 1.0f / radius;
        P[3][0] = -cl.x / radius;
        P[1][1] = -1.0f / radius;
        P[3][1] = cl.y / radius;
        P[2][2] = -1.0f / (2.0f * radius);
        P[3][2] = (cl.z + radius) / (2.0f * radius);
        P[3][3] = 1.0f;
        glm::mat4 M = P * lightView;
        fd.shadowMatrices[c] = M;
        fd.cascadeTexel[c] = texel;
        GpuViewData& v = views[2 + c];
        v.viewProj = M;
        extractFrustum(M, v.frustum, true);
        v.camPos = cw - L * radius;
        v.flags = VIEW_ORTHO | VIEW_SHADOW | (rs.shadowSingleSided ? VIEW_SINGLE_SIDED : 0u);
        v.viewDir = L;
        v.resolution = {(float)shadowSize, (float)shadowSize};
        cascadeMatrix[c] = M;
        cascadeTexelSize[c] = texel;
        cascadeView[c] = v;
        cascadeValid[c] = true;
    }
}

// ------------------------------------------------------------------ frame
bool Renderer::drawFrame(Scene& scene, const CameraInput& cam, const LightingInput& light, const RenderSettings& rs,
                         const std::function<void(VkCommandBuffer)>& drawUi) {
    VkDevice dev = ctx->device;
    uint32_t slotIndex = (uint32_t)(frameIndex % kFrames);
    FrameSlot& fs = slots[slotIndex];
    VK_CHECK(vkWaitForFences(dev, 1, &fs.fence, VK_TRUE, UINT64_MAX));

    if (fs.submitted) {
        uint64_t ts[kTimers] = {};
        if (vkGetQueryPoolResults(dev, fs.queries, 0, kTimers, sizeof(ts), ts, 8, VK_QUERY_RESULT_64_BIT) == VK_SUCCESS) {
            double period = (double)ctx->props.limits.timestampPeriod * 1e-6;
            gpuMs = (float)((ts[kTimers - 1] - ts[0]) * period);
            for (uint32_t i = 0; i + 1 < kTimers; i++) passMs[i] = (float)((ts[i + 1] - ts[i]) * period);
        }
        ctx->invalidate(exposureReadback);
        currentEV = *(const float*)exposureReadback.mapped;
        ctx->invalidate(fs.statsReadback);
        const uint32_t* s = (const uint32_t*)fs.statsReadback.mapped;
        visibleMeshlets = s[0];
        visibleTriangles = s[1];
    }

    if (rs.shadowResolution != shadowSize) {
        vkDeviceWaitIdle(dev);
        destroyShadowMap();
        createShadowMap(rs.shadowResolution);
        for (auto& v : cascadeValid) v = false;
    }
    // Any change of the scene or shadow settings refreshes every cascade.
    float curSettings[6] = {rs.shadowDistance, rs.cascadeLambda, rs.shadowSingleSided ? 1.0f : 0.0f,
                            rs.shadowSlopeBias, cam.ortho ? 1.0f : 0.0f, cam.fovY};
    if (scene.version() != lastSceneVersion || memcmp(curSettings, lastShadowSettings, sizeof(curSettings)) != 0 ||
        !rs.shadows) {
        for (auto& v : cascadeValid) v = false;
        lastSceneVersion = scene.version();
        memcpy(lastShadowSettings, curSettings, sizeof(curSettings));
    }

    movedSpheres = scene.takeMovedSpheres();

    float wantScale = rs.taa ? upscaleFactor(rs.upscaleMode) : 1.0f;
    if (wantScale != renderScale) {
        vkDeviceWaitIdle(dev);
        renderScale = wantScale;
        destroyTargets();
        createTargets();
    }

    uint32_t imageIndex = 0;
    VkResult acq = vkAcquireNextImageKHR(dev, ctx->swapchain, UINT64_MAX, fs.acquired, VK_NULL_HANDLE, &imageIndex);
    if (acq == VK_ERROR_OUT_OF_DATE_KHR) return false;
    if (acq != VK_SUCCESS && acq != VK_SUBOPTIMAL_KHR) VK_CHECK(acq);
    VK_CHECK(vkResetFences(dev, 1, &fs.fence));

    // ---- per-frame constants
    VkExtent2D ext = ctx->swapExtent;  // output resolution
    VkExtent2D rext = renderExtent;    // scene resolution
    float w = (float)ext.width, h = (float)ext.height;
    float rw = (float)rext.width, rh = (float)rext.height;
    glm::mat4 proj = projection(cam, w / h);
    glm::mat4 projJ = proj;
    glm::vec2 taaJitter(0.0f);
    if (rs.taa) {
        // Sub-pixel jitter (Halton 2,3) in render pixels; a longer sequence when upscaling so every output
        // pixel gets samples close to it.
        uint32_t len = std::max(16u, (uint32_t)std::ceil(8.0f * renderScale * renderScale));
        uint32_t j = (uint32_t)(frameIndex % len) + 1;
        float jx = (halton(j, 2) - 0.5f) * 2.0f / rw, jy = (halton(j, 3) - 0.5f) * 2.0f / rh;
        if (cam.ortho) {
            projJ[3][0] += jx;
            projJ[3][1] += jy;
        } else {
            projJ[2][0] += jx;
            projJ[2][1] += jy;
        }
    }
    {
        // Measure the image shift the jitter causes (sign conventions differ between projections).
        glm::vec4 a = proj * glm::vec4(0.0f, 0.0f, -10.0f, 1.0f), b = projJ * glm::vec4(0.0f, 0.0f, -10.0f, 1.0f);
        taaJitter = (glm::vec2(b) / b.w - glm::vec2(a) / a.w) * 0.5f * glm::vec2(rw, rh);
    }
    glm::mat4 viewProj = proj * cam.view;
    glm::mat4 viewProjJ = projJ * cam.view;
    if (!hasPrev) prevViewProj = viewProj;
    glm::mat4 invView = glm::inverse(cam.view);
    glm::vec3 camPos = glm::vec3(invView[3]);
    glm::vec3 camFwd = -glm::normalize(glm::vec3(invView[2]));

    SceneGpuView sv = scene.prepare(slotIndex, camPos);
    bool doShadows = rs.shadows && light.sunIntensity > 0.0f;

    GpuFrameData fd{};
    GpuViewData views[kViews]{};
    fd.viewProj = viewProjJ;
    fd.viewProjNoJitter = viewProj;
    fd.prevViewProjNoJitter = prevViewProj;
    fd.invViewProj = glm::inverse(viewProjJ);
    fd.camPos = camPos;
    fd.camForward = camFwd;
    fd.exposure = std::exp2(rs.exposure);
    fd.flags = (cam.ortho ? FRAME_ORTHO : 0u) | (doShadows ? FRAME_SHADOWS : 0u) | (rs.ao ? FRAME_AO : 0u);
    fd.sunDir = glm::normalize(light.sunDir);
    fd.sunIntensity = light.sunIntensity;
    fd.sunTanHalfAngle = rs.softShadows ? std::tan(std::clamp(light.sunAngle, 0.0f, 0.5f) * 0.5f) : 0.0f;
    fd.contactShadows = rs.contactShadows ? 1.0f : 0.0f;
    fd.sunColor = light.sunColor;
    fd.debugMode = rs.debugMode;
    fd.worldColor = light.worldColor;
    fd.iblIntensity = rs.iblIntensity;
    fd.resolution = {rw, rh};
    fd.lodBias = renderScale > 1.0f ? -std::log2(renderScale) : 0.0f;
    uint32_t maxX = ctx->meshProps.maxTaskWorkGroupCount[0];
    uint32_t groupsX = std::max(1u, std::min(sv.taskCount, maxX));
    uint32_t groupsY = (sv.taskCount + groupsX - 1) / groupsX;
    fd.taskDispatchX = groupsX;
    fd.taskCount = sv.taskCount;
    fd.shadowSoftness = rs.shadowSoftness;
    fd.shadowBias = rs.shadowBias;
    fd.aoRadius = rs.aoRadius;
    fd.aoStrength = rs.aoStrength;
    fd.frameIndex = (uint32_t)frameIndex;
    fd.projScale = cam.ortho ? 0.5f * rh / cam.orthoHalfHeight : 0.5f * rh / std::tan(cam.fovY * 0.5f);
    fd.envMips = (float)kSpecMips;
    fd.shadowMapSize = (float)shadowSize;
    fd.lodCamPos = camPos;
    fd.lodScale = cam.ortho ? 0.5f / cam.orthoHalfHeight : 0.5f / std::tan(cam.fovY * 0.5f);
    fd.lodThreshold = rs.lodPixels / h;
    fd.znear = cam.nearZ;
    if (rs.lod) fd.flags |= FRAME_LOD;
    computeCascades(cam, fd.sunDir, rs, fd, views);

    // ---- GI clipmap around the camera: kVoxLevels nested volumes, each snapped to 8 of its voxels so
    // the grid (and the GI) never swims. Level 0 is rebuilt every frame, the coarser ones take turns.
    bool doGi = rs.gi || rs.giSpecular;
    bool giUpdate[kVoxLevels] = {};
    {
        float extent0 = std::max(rs.giRange, 16.0f) / (float)(1u << (kVoxLevels - 1));
        if (extent0 != voxExtent0) {
            voxExtent0 = extent0;
            for (bool& v : voxLevelValid) v = false;
        }
        if (doGi) voxRound = voxRound % (kVoxLevels - 1) + 1;
        for (uint32_t k = 0; k < kVoxLevels; k++) {
            giUpdate[k] = doGi && (k == 0 || k == voxRound || !voxLevelValid[k]);
            fd.voxPrev[k] = voxLevelBox[k];
            if (giUpdate[k]) {
                float extent = extent0 * (float)(1u << k);
                float snap = extent / (float)kVoxelRes * 8.0f;
                // Centred a little ahead of the camera: what is behind you matters less for GI.
                glm::vec3 ahead = camPos + camFwd * (extent * 0.25f);
                glm::vec3 center = glm::floor(ahead / snap + 0.5f) * snap;
                voxLevelBox[k] = glm::vec4(center - glm::vec3(extent * 0.5f), extent);
            }
            fd.voxLevel[k] = voxLevelBox[k];
        }
        fd.voxLevels = kVoxLevels;
        fd.voxelRes = (float)kVoxelRes;
        fd.giIntensity = rs.giIntensity;
        fd.giFlags = (rs.gi ? GI_DIFFUSE : 0u) | (rs.giSpecular ? GI_SPECULAR : 0u) | (rs.ssr && rs.taa ? GI_SSR : 0u) |
                     (rs.giMultiBounce ? GI_MULTIBOUNCE : 0u);
        fd.ssrMaxRoughness = rs.ssrMaxRoughness;
        fd.hdriEnabled = textures->slot(light.hdriTexture) >= 0 ? 1u : 0u;
        fd.hdriStrength = light.hdriStrength;
        fd.hdriRotation = light.hdriRotation;
    }

    // ---- local lights (Blender units -> W/sr) and their shadow tiles
    cpuLights.clear();
    cpuShadowViews.clear();
    tileSpheres.clear();
    uint32_t tilesUsed = 0;
    std::vector<uint32_t> tileLight;  // which light each tile belongs to (for culling flags)
    for (const LocalLight& ll : light.lights) {
        if (cpuLights.size() >= kMaxLights) break;
        GpuLight g{};
        g.position = ll.position;
        g.direction = glm::length(ll.direction) > 0.0f ? glm::normalize(ll.direction) : glm::vec3(0, 0, -1);
        g.type = ll.type;
        // Point & spot: power spread over the sphere (P / 4pi). Area: lambertian one-sided (P / pi).
        g.intensity = ll.color * ll.power / (ll.type == LIGHT_AREA ? 3.14159265f : 12.5663706f);
        float imax = std::max(g.intensity.r, std::max(g.intensity.g, g.intensity.b));
        g.range = ll.cutoff > 0.0f ? ll.cutoff : std::clamp(std::sqrt(imax / 0.002f), 1.0f, 3000.0f);
        g.radius = ll.radius;
        float halfAngle = std::min(ll.spotSize * 0.5f, 3.1f);
        g.spotCos = std::cos(halfAngle);
        g.spotBlend = std::max((1.0f - g.spotCos) * ll.spotBlend, 1e-4f);
        g.areaSize = ll.areaSize;
        if (ll.type == LIGHT_AREA) {  // rectangle orientation (spot fields are unused for area lights)
            glm::vec3 t = ll.tangent - g.direction * glm::dot(ll.tangent, g.direction);
            t = glm::length(t) > 1e-6f ? glm::normalize(t) : glm::normalize(glm::cross(g.direction, std::fabs(g.direction.z) < 0.9f ? glm::vec3(0, 0, 1) : glm::vec3(1, 0, 0)));
            g.spotCos = t.x;
            g.spotBlend = t.y;
            g.pad0 = t.z;
        }
        g.shadowIndex = -1;
        uint32_t need = ll.type == LIGHT_POINT ? 6u : 1u;
        if (rs.localShadows && ll.shadow && tilesUsed + need <= kShadowTiles && imax > 0.0f) {
            g.shadowIndex = (int32_t)tilesUsed;
            // Area lights: a close near plane, or the fixture around the light (its housing, a lip) would not
            // shadow it. Point / spot: keep the light's own sphere out of its shadow map.
            float nearZ = ll.type == LIGHT_AREA ? 0.03f : std::max(0.05f, std::min(ll.radius, 0.5f));
            static const glm::vec3 cubeDirs[6] = {{1, 0, 0}, {-1, 0, 0}, {0, 1, 0}, {0, -1, 0}, {0, 0, 1}, {0, 0, -1}};
            for (uint32_t f = 0; f < need; f++) {
                glm::vec3 dir = ll.type == LIGHT_POINT ? cubeDirs[f] : g.direction;
                float fov = ll.type == LIGHT_POINT ? glm::radians(90.0f)
                          : ll.type == LIGHT_SPOT  ? std::min(ll.spotSize * 1.05f + 0.02f, glm::radians(170.0f))
                                                   : glm::radians(160.0f);  // area: almost the whole half-space
                glm::vec3 up = std::fabs(dir.z) > 0.99f ? glm::vec3(0, 1, 0) : glm::vec3(0, 0, 1);
                glm::mat4 P = glm::perspectiveRH_ZO(fov, 1.0f, nearZ, g.range);
                P[1][1] *= -1.0f;
                glm::mat4 M = P * glm::lookAt(ll.position, ll.position + dir, up);
                uint32_t t = tilesUsed + f;
                GpuShadowView sv;
                sv.viewProj = M;
                sv.rect = glm::vec4((float)(t % kShadowGrid) / kShadowGrid, (float)(t / kShadowGrid) / kShadowGrid, 1.0f / kShadowGrid,
                                    2.0f * std::tan(fov * 0.5f) / (float)kShadowTileSize);
                float lightSize = ll.type == LIGHT_AREA ? 0.5f * std::max(ll.areaSize.x, ll.areaSize.y) : ll.radius;
                sv.params = glm::vec4(nearZ, g.range, rs.softShadows ? lightSize : 0.0f, 0.0f);
                cpuShadowViews.push_back(sv);
                tileSpheres.push_back(glm::vec4(ll.position, g.range));
                GpuViewData& v = views[kViewTile0 + t];
                v.viewProj = M;
                extractFrustum(M, v.frustum, true);
                v.camPos = ll.position;
                v.flags = VIEW_SHADOW | (rs.shadowSingleSided ? VIEW_SINGLE_SIDED : 0u);
                v.viewDir = dir;
                v.resolution = {(float)kShadowTileSize, (float)kShadowTileSize};
            }
            tilesUsed += need;
        }
        cpuLights.push_back(g);
    }
    fd.lightCount = (uint32_t)cpuLights.size();
    if (!cpuLights.empty()) memcpy(fs.lights.mapped, cpuLights.data(), cpuLights.size() * sizeof(GpuLight));
    if (!cpuShadowViews.empty())
        memcpy(fs.shadowViews.mapped, cpuShadowViews.data(), cpuShadowViews.size() * sizeof(GpuShadowView));
    ctx->flush(fs.lights);
    ctx->flush(fs.shadowViews);
    // The atlas is only re-rendered when a shadowed light or the scene changes.
    uint64_t atlasHash = 1469598103934665603ull ^ scene.version() ^ (rs.shadowSingleSided ? 0x9e37ull : 0ull);
    for (const GpuShadowView& sv : cpuShadowViews) {
        const uint32_t* w = (const uint32_t*)&sv;
        for (size_t i = 0; i < sizeof(sv) / 4; i++) atlasHash = (atlasHash ^ w[i]) * 1099511628211ull;
    }
    bool renderAtlas = tilesUsed > 0 && atlasHash != atlasKey;  // everything changed: all tiles
    atlasKey = atlasHash;
    // Otherwise only the tiles of lights whose range a moving object touched.
    std::vector<uint8_t> tileDirty(tilesUsed, renderAtlas ? 1 : 0);
    bool anyTile = renderAtlas;
    if (!renderAtlas)
        for (uint32_t t = 0; t < tilesUsed; t++)
            for (const glm::vec4& sp : movedSpheres)
                if (glm::length(glm::vec3(sp) - glm::vec3(tileSpheres[t])) < sp.w + tileSpheres[t].w) {
                    tileDirty[t] = 1;
                    anyTile = true;
                    break;
                }

    // ---- volumetric fog parameters
    std::vector<FogVolume> fogs = rs.fog ? light.fogs : std::vector<FogVolume>{};
    if (rs.fog && rs.manualFog) {
        FogVolume mf;
        mf.min = camPos - glm::vec3(1e5f);
        mf.max = camPos + glm::vec3(1e5f);
        mf.density = rs.manualFogDensity;
        mf.color = rs.manualFogColor;
        fogs.push_back(mf);
    }
    fd.fogCount = 0;
    for (const FogVolume& f : fogs) {
        if (fd.fogCount >= 4) break;
        fd.fogMin[fd.fogCount] = glm::vec4(f.min, f.density * rs.fogDensityScale);
        fd.fogMax[fd.fogCount] = glm::vec4(f.max, std::clamp(f.anisotropy, -0.95f, 0.95f));
        fd.fogColor[fd.fogCount] = glm::vec4(f.color, 0.0f);
        fd.fogCount++;
    }
    fd.fogNear = std::max(0.3f, cam.nearZ);
    fd.fogFar = std::max(rs.fogDistance, fd.fogNear * 4.0f);
    fd.fogGrid = {(float)kFogW, (float)kFogH, (float)kFogD};
    bool doFog = fd.fogCount > 0;
    {
        // Voxel views: three orthographic projections per clipmap level.
        for (uint32_t k = 0; k < kVoxLevels; k++) {
            const glm::vec3 o = glm::vec3(voxLevelBox[k]);
            const float E = std::max(voxLevelBox[k].w, 1e-3f);
            const float voxel = E / (float)kVoxelRes;
            for (int axis = 0; axis < 3; axis++) {
                // (u, v) -> clip xy, w -> depth.
                int u = (axis + 1) % 3, v = (axis + 2) % 3, wAxis = axis;
                glm::mat4 M(0.0f);
                M[u][0] = 2.0f / E;
                M[3][0] = -o[u] * 2.0f / E - 1.0f;
                M[v][1] = 2.0f / E;
                M[3][1] = -o[v] * 2.0f / E - 1.0f;
                M[wAxis][2] = 1.0f / E;
                M[3][2] = -o[wAxis] / E;
                M[3][3] = 1.0f;
                GpuViewData& vv = views[kViewVoxel0 + k * 3 + axis];
                vv.viewProj = M;
                vv.flags = VIEW_ORTHO | VIEW_VOXEL;
                vv.resolution = {(float)kVoxelRes, (float)kVoxelRes};
                vv.frustum[0] = voxLevelBox[k];  // the level's box (box culling, voxelization)
                vv.pad0 = 1.0f / voxel;  // LOD: cluster error measured in voxels
                vv.pad1 = 0.5f;          // keep clusters within half a voxel of the true surface
            }
        }
    }

    bool occlusion = rs.occlusionCulling && !rs.freezeCulling;
    GpuViewData& mv = views[0];
    if (rs.freezeCulling) {
        mv = frozenView;
    } else {
        extractFrustum(viewProj, mv.frustum, false);
        mv.camPos = camPos;
        mv.flags = cam.ortho ? VIEW_ORTHO : 0u;
        mv.viewDir = camFwd;
        frozenView = mv;
    }
    mv.viewProj = viewProjJ;
    mv.view = cam.view;
    mv.p00 = proj[0][0];
    mv.p11 = std::fabs(proj[1][1]);
    mv.znear = cam.nearZ;
    mv.resolution = {rw, rh};
    mv.hzbSize = {(float)hzbSize.width, (float)hzbSize.height};
    views[1] = mv;
    if (occlusion) {
        views[0].flags |= VIEW_EARLY;
        views[1].flags |= VIEW_LATE;
    }
    // Transparent objects: their own (sorted) task list, frustum culling only.
    uint32_t transGroupsX = std::max(1u, std::min(sv.transTaskCount, maxX));
    uint32_t transGroupsY = (sv.transTaskCount + transGroupsX - 1) / transGroupsX;
    for (uint32_t i = 0; i < 2; i++) {
        GpuViewData& tv = views[kViewTrans0 + i];
        tv = mv;
        tv.flags = (mv.flags & VIEW_ORTHO) | (i == 0 ? VIEW_BACKFACES : 0u);
        tv.taskCount = sv.transTaskCount;
        tv.taskDispatchX = transGroupsX;
    }
    uint32_t maskGroupsX = std::max(1u, std::min(sv.maskTaskCount, maxX));
    uint32_t maskGroupsY = (sv.maskTaskCount + maskGroupsX - 1) / maskGroupsX;
    for (uint32_t c = 0; c < kCascades; c++) {
        views[kViewMask0 + c] = views[2 + c];
        views[kViewMask0 + c].taskCount = sv.maskTaskCount;
        views[kViewMask0 + c].taskDispatchX = maskGroupsX;
    }

    // Per-cluster visibility bits (one uint per task). Reset when the task list changes.
    size_t visBytes = std::max<size_t>((size_t)sv.taskCount * 4, 256);
    bool resetVisibility = scene.version() != visibilityVersion;
    if (!visibility.buffer || visibility.size < visBytes) {
        vkDeviceWaitIdle(dev);
        ctx->destroyBuffer(visibility);
        visibility = ctx->createBuffer(visBytes * 2, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                       MemType::GpuOnly);
        resetVisibility = true;
    }
    visibilityVersion = scene.version();
    memcpy(fs.frameData.mapped, &fd, sizeof(fd));
    memcpy(fs.viewData.mapped, views, sizeof(views));
    ctx->flush(fs.frameData);
    ctx->flush(fs.viewData);

    // ---- record
    VkCommandBuffer cmd = fs.cmd;
    VK_CHECK(vkResetCommandPool(dev, fs.pool, 0));
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    VK_CHECK(vkBeginCommandBuffer(cmd, &bi));
    vkCmdResetQueryPool(cmd, fs.queries, 0, kTimers);
    vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, fs.queries, 0);
    auto stamp = [&](uint32_t i) { vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, fs.queries, i); };

    // Previous frame's reads of GENERAL images must finish before we overwrite them.
    memoryBarrier(cmd, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT,
                  VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT);

    glm::vec4 key[4] = {glm::vec4(light.sunDir, light.sunIntensity), glm::vec4(light.sunColor, (rs.proceduralSky && (!light.fromBlender || rs.overrideBlenderWorld)) ? 1.0f : 0.0f),
                        glm::vec4(light.worldColor, rs.skyIntensity),
                        glm::vec4((float)light.hdriTexture, light.hdriStrength, light.hdriRotation,
                                  (float)textures->generation(light.hdriTexture))};
    if (!envValid || memcmp(key, envKey, sizeof(key)) != 0) {
        memcpy(envKey, key, sizeof(key));
        bakeEnvironment(cmd, light, rs);
    }

    vkCmdFillBuffer(cmd, stats.buffer, 0, 16, 0);
    if (resetVisibility) vkCmdFillBuffer(cmd, visibility.buffer, 0, VK_WHOLE_SIZE, 0);
    memoryBarrier(cmd, VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                  VK_PIPELINE_STAGE_2_TASK_SHADER_BIT_EXT | VK_PIPELINE_STAGE_2_MESH_SHADER_BIT_EXT,
                  VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);

    const VkShaderStageFlags drawStages =
        VK_SHADER_STAGE_TASK_BIT_EXT | VK_SHADER_STAGE_MESH_BIT_EXT | VK_SHADER_STAGE_FRAGMENT_BIT;
    const VkPipelineStageFlags2 kFragCompute = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    const VkPipelineStageFlags2 kDepthStages =
        VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT;
    const VkAccessFlags2 kDepthRW = VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;

    auto pushHzb = [&]() {
        VkDescriptorImageInfo ii[4] = {{pointSampler, hzb.view, VK_IMAGE_LAYOUT_GENERAL},
                                       {VK_NULL_HANDLE, voxAlbedo.view, VK_IMAGE_LAYOUT_GENERAL},
                                       {VK_NULL_HANDLE, voxNormal.view, VK_IMAGE_LAYOUT_GENERAL},
                                       {VK_NULL_HANDLE, voxEmission.view, VK_IMAGE_LAYOUT_GENERAL}};
        VkWriteDescriptorSet wr[4]{};
        for (uint32_t i = 0; i < 4; i++) {
            wr[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            wr[i].dstBinding = i;
            wr[i].descriptorCount = 1;
            wr[i].descriptorType = i == 0 ? VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER : VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
            wr[i].pImageInfo = &ii[i];
        }
        ctx->cmdPushDescriptorSet(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, drawLayout, 0, 4, wr);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, drawLayout, 1, 1, &textures->set, 0, nullptr);
    };

    // ---- 1. cascaded shadow maps
    if (doShadows && sv.taskCount > 0) {
        imageBarrier(cmd, shadowMap.image, VK_IMAGE_ASPECT_DEPTH_BIT, kFragCompute, 0, kDepthStages, kDepthRW,
                     VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL);
        pushHzb();
        VkViewport vp{0, 0, (float)shadowSize, (float)shadowSize, 0, 1};
        VkRect2D sc{{0, 0}, {shadowSize, shadowSize}};
        for (uint32_t c = 0; c < kCascades; c++) {
            if (!cascadeRender[c]) continue;
            VkRenderingAttachmentInfo da{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
            da.imageView = shadowLayerViews[c];
            da.imageLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL;
            da.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
            da.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
            da.clearValue.depthStencil = {1.0f, 0};
            VkRenderingInfo ri{VK_STRUCTURE_TYPE_RENDERING_INFO};
            ri.renderArea = sc;
            ri.layerCount = 1;
            ri.pDepthAttachment = &da;
            vkCmdBeginRendering(cmd, &ri);
            vkCmdSetViewport(cmd, 0, 1, &vp);
            vkCmdSetScissor(cmd, 0, 1, &sc);
            vkCmdSetDepthBias(cmd, 0.0f, 0.0f, rs.shadowSlopeBias);
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, shadowPipeline);
            DrawPush push{fs.frameData.address, fs.viewData.address + sizeof(GpuViewData) * (2 + c), sv.meshes,
                          sv.instances, sv.tasks, stats.address, visibility.address};
            vkCmdPushConstants(cmd, drawLayout, drawStages, 0, sizeof(push), &push);
            ctx->cmdDrawMeshTasks(cmd, groupsX, groupsY, 1);
            if (sv.maskTaskCount > 0) {  // cut-out and glass shadows
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, shadowMaskPipeline);
                DrawPush mp{fs.frameData.address, fs.viewData.address + sizeof(GpuViewData) * (kViewMask0 + c), sv.meshes,
                            sv.instances, sv.maskTasks, stats.address, visibility.address};
                vkCmdPushConstants(cmd, drawLayout, drawStages, 0, sizeof(mp), &mp);
                ctx->cmdDrawMeshTasks(cmd, maskGroupsX, maskGroupsY, 1);
            }
            vkCmdEndRendering(cmd);
        }
        imageBarrier(cmd, shadowMap.image, VK_IMAGE_ASPECT_DEPTH_BIT, kDepthStages,
                     VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                     VK_ACCESS_2_SHADER_SAMPLED_READ_BIT, VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
                     VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    }
    if (anyTile && sv.taskCount > 0) {
        imageBarrier(cmd, shadowAtlas.image, VK_IMAGE_ASPECT_DEPTH_BIT, kFragCompute, 0, kDepthStages, kDepthRW,
                     VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL);
        const uint32_t atlasSize = kShadowTileSize * kShadowGrid;
        VkRenderingAttachmentInfo da{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
        da.imageView = shadowAtlas.view;
        da.imageLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL;
        da.loadOp = renderAtlas ? VK_ATTACHMENT_LOAD_OP_CLEAR : VK_ATTACHMENT_LOAD_OP_LOAD;
        da.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        da.clearValue.depthStencil = {1.0f, 0};
        VkRenderingInfo ri{VK_STRUCTURE_TYPE_RENDERING_INFO};
        ri.renderArea = {{0, 0}, {atlasSize, atlasSize}};
        ri.layerCount = 1;
        ri.pDepthAttachment = &da;
        vkCmdBeginRendering(cmd, &ri);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, localShadowPipeline);
        pushHzb();
        for (uint32_t t = 0; t < tilesUsed; t++) {
            if (!tileDirty[t]) continue;
            float x = (float)((t % kShadowGrid) * kShadowTileSize), y = (float)((t / kShadowGrid) * kShadowTileSize);
            if (!renderAtlas) {  // partial update: clear just this tile
                VkClearAttachment ca{VK_IMAGE_ASPECT_DEPTH_BIT, 0, {}};
                ca.clearValue.depthStencil = {1.0f, 0};
                VkClearRect cr{{{(int32_t)x, (int32_t)y}, {kShadowTileSize, kShadowTileSize}}, 0, 1};
                vkCmdClearAttachments(cmd, 1, &ca, 1, &cr);
            }
            VkViewport vp{x, y, (float)kShadowTileSize, (float)kShadowTileSize, 0, 1};
            VkRect2D sc{{(int32_t)x, (int32_t)y}, {kShadowTileSize, kShadowTileSize}};
            vkCmdSetViewport(cmd, 0, 1, &vp);
            vkCmdSetScissor(cmd, 0, 1, &sc);
            vkCmdSetDepthBias(cmd, 0.0f, 0.0f, rs.shadowSlopeBias);
            DrawPush push{fs.frameData.address, fs.viewData.address + sizeof(GpuViewData) * (kViewTile0 + t), sv.meshes,
                          sv.instances, sv.tasks, stats.address, visibility.address};
            vkCmdPushConstants(cmd, drawLayout, drawStages, 0, sizeof(push), &push);
            ctx->cmdDrawMeshTasks(cmd, groupsX, groupsY, 1);
        }
        vkCmdEndRendering(cmd);
        imageBarrier(cmd, shadowAtlas.image, VK_IMAGE_ASPECT_DEPTH_BIT, kDepthStages,
                     VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                     VK_ACCESS_2_SHADER_SAMPLED_READ_BIT, VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
                     VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    }
    stamp(1);

    // ---- 2. G-buffer: early pass (visible last frame) -> Hi-Z -> late pass (newly visible)
    for (VkImage img : {gBase.image, gNormal.image, velocity.image, gEmission.image})
        imageBarrier(cmd, img, VK_IMAGE_ASPECT_COLOR_BIT, kFragCompute, 0, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                     VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT, VK_IMAGE_LAYOUT_UNDEFINED,
                     VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
    imageBarrier(cmd, depth.image, VK_IMAGE_ASPECT_DEPTH_BIT, kFragCompute, 0, kDepthStages, kDepthRW,
                 VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL);
    auto gbufferPass = [&](uint32_t viewIndex, bool clear) {
        VkRenderingAttachmentInfo color[4]{};
        Image* targets[4] = {&gBase, &gNormal, &velocity, &gEmission};
        for (int i = 0; i < 4; i++) {
            color[i].sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
            color[i].imageView = targets[i]->view;
            color[i].imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
            color[i].loadOp = clear ? VK_ATTACHMENT_LOAD_OP_CLEAR : VK_ATTACHMENT_LOAD_OP_LOAD;
            color[i].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
            color[i].clearValue.color = {{0, 0, 0, 0}};
        }
        VkRenderingAttachmentInfo da{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
        da.imageView = depth.view;
        da.imageLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL;
        da.loadOp = clear ? VK_ATTACHMENT_LOAD_OP_CLEAR : VK_ATTACHMENT_LOAD_OP_LOAD;
        da.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        da.clearValue.depthStencil = {0.0f, 0};
        VkRenderingInfo ri{VK_STRUCTURE_TYPE_RENDERING_INFO};
        ri.renderArea = {{0, 0}, rext};
        ri.layerCount = 1;
        ri.colorAttachmentCount = 4;
        ri.pColorAttachments = color;
        ri.pDepthAttachment = &da;
        vkCmdBeginRendering(cmd, &ri);
        VkViewport vp{0, 0, rw, rh, 0, 1};
        VkRect2D sc{{0, 0}, rext};
        vkCmdSetViewport(cmd, 0, 1, &vp);
        vkCmdSetScissor(cmd, 0, 1, &sc);
        if (sv.taskCount > 0) {
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, gbufferPipeline);
            pushHzb();
            DrawPush push{fs.frameData.address, fs.viewData.address + sizeof(GpuViewData) * viewIndex, sv.meshes,
                          sv.instances, sv.tasks, stats.address, visibility.address};
            vkCmdPushConstants(cmd, drawLayout, drawStages, 0, sizeof(push), &push);
            ctx->cmdDrawMeshTasks(cmd, groupsX, groupsY, 1);
        }
        vkCmdEndRendering(cmd);
    };
    gbufferPass(0, true);
    stamp(2);

    if (occlusion) {
        // Hi-Z pyramid from the early-pass depth.
        imageBarrier(cmd, depth.image, VK_IMAGE_ASPECT_DEPTH_BIT, kDepthStages, VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
                     VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                     VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        int32_t sw = (int32_t)rext.width, sh = (int32_t)rext.height;
        for (uint32_t m = 0; m < (uint32_t)hzbMipViews.size(); m++) {
            int32_t dw = std::max(1, (int32_t)hzbSize.width >> m), dh = std::max(1, (int32_t)hzbSize.height >> m);
            HzbPush hp{sw, sh, dw, dh};
            VkImageView src = m == 0 ? depth.view : hzbMipViews[m - 1];
            VkImageLayout srcLayout = m == 0 ? VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL : VK_IMAGE_LAYOUT_GENERAL;
            dispatch(cmd, hzbPass, {{pointSampler, src, srcLayout}, {VK_NULL_HANDLE, hzbMipViews[m], VK_IMAGE_LAYOUT_GENERAL}},
                     &hp, sizeof(hp), (dw + 7) / 8, (dh + 7) / 8);
            computeToCompute(cmd);
            sw = dw;
            sh = dh;
        }
        memoryBarrier(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_WRITE_BIT,
                      VK_PIPELINE_STAGE_2_TASK_SHADER_BIT_EXT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
        imageBarrier(cmd, depth.image, VK_IMAGE_ASPECT_DEPTH_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, 0, kDepthStages,
                     kDepthRW, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL);
        stamp(3);
        gbufferPass(1, false);
    } else {
        stamp(3);
    }
    stamp(4);
    memoryBarrier(cmd, VK_PIPELINE_STAGE_2_TASK_SHADER_BIT_EXT | VK_PIPELINE_STAGE_2_MESH_SHADER_BIT_EXT,
                  VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_READ_BIT);
    VkBufferCopy bc{0, 0, 16};
    vkCmdCopyBuffer(cmd, stats.buffer, fs.statsReadback.buffer, 1, &bc);
    for (VkImage img : {gBase.image, gNormal.image, velocity.image, gEmission.image})
        imageBarrier(cmd, img, VK_IMAGE_ASPECT_COLOR_BIT, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                     VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                     VK_ACCESS_2_SHADER_SAMPLED_READ_BIT, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                     VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    imageBarrier(cmd, depth.image, VK_IMAGE_ASPECT_DEPTH_BIT, VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
                 VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                 VK_ACCESS_2_SHADER_SAMPLED_READ_BIT, VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
                 VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);

    const VkImageLayout RO = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, GEN = VK_IMAGE_LAYOUT_GENERAL;
    uint32_t gx = (rext.width + 7) / 8, gy = (rext.height + 7) / 8;     // scene-resolution passes
    uint32_t ogx = (ext.width + 7) / 8, ogy = (ext.height + 7) / 8;     // output-resolution passes
    FramePush fp{fs.frameData.address, fs.lights.address, fs.shadowViews.address, 0.0f, 0.0f};

    // ---- 2b. voxel GI clipmap, per updated level: voxelize (coarse LOD) -> inject light -> 3D mips
    if (doGi && sv.taskCount > 0) {
        VkClearColorValue zero{};
        VkImageSubresourceRange range{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        for (uint32_t k = 0; k < kVoxLevels; k++) {
            if (!giUpdate[k]) continue;
            // The previous level's inject (or last frame's) still reads the scratch volumes.
            memoryBarrier(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT,
                          VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);
            for (VkImage img : {voxAlbedo.image, voxNormal.image, voxEmission.image})
                vkCmdClearColorImage(cmd, img, VK_IMAGE_LAYOUT_GENERAL, &zero, 1, &range);
            memoryBarrier(cmd, VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                          VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
            VkRenderingInfo ri{VK_STRUCTURE_TYPE_RENDERING_INFO};
            ri.renderArea = {{0, 0}, {kVoxelRes, kVoxelRes}};
            ri.layerCount = 1;
            vkCmdBeginRendering(cmd, &ri);
            VkViewport vvp{0, 0, (float)kVoxelRes, (float)kVoxelRes, 0, 1};
            VkRect2D vsc{{0, 0}, {kVoxelRes, kVoxelRes}};
            vkCmdSetViewport(cmd, 0, 1, &vvp);
            vkCmdSetScissor(cmd, 0, 1, &vsc);
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, voxelPipeline);
            pushHzb();
            {
                // One draw per level: the mesh shader rasterizes each selected cluster along X, Y and Z.
                DrawPush push{fs.frameData.address, fs.viewData.address + sizeof(GpuViewData) * (kViewVoxel0 + k * 3),
                              sv.meshes, sv.instances, sv.tasks, stats.address, visibility.address};
                vkCmdPushConstants(cmd, drawLayout, drawStages, 0, sizeof(push), &push);
                ctx->cmdDrawMeshTasks(cmd, groupsX, groupsY, 1);
            }
            vkCmdEndRendering(cmd);
            memoryBarrier(cmd, VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                          VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT);
            FramePush ip = fp;
            ip.historyWeight = (float)k;  // level index
            uint32_t vg = (kVoxelRes + 3) / 4;
            dispatch(cmd, voxelInjectPass,
                     {{VK_NULL_HANDLE, voxAlbedo.view, GEN},
                      {VK_NULL_HANDLE, voxNormal.view, GEN},
                      {VK_NULL_HANDLE, voxEmission.view, GEN},
                      {shadowSampler, shadowMap.view, RO},
                      {VK_NULL_HANDLE, voxRadianceMipViews[0], GEN},
                      {shadowSampler, shadowAtlas.view, RO},
                      {cubeSampler, envSpec.view, GEN},
                      {volumeSampler, voxRadianceUpper, GEN},
                      {VK_NULL_HANDLE, voxNormalMipViews[0], GEN},
                      {volumeSampler, voxNormalUpper, GEN}},
                     &ip, sizeof(ip), vg, vg, vg);
            computeToCompute(cmd);
            for (uint32_t m = 1; m < (uint32_t)voxRadianceMipViews.size(); m++) {
                int32_t size = (int32_t)(kVoxelRes >> m);
                VoxelMipPush mp{size, (int32_t)k};
                uint32_t g = (uint32_t)(size + 3) / 4;
                dispatch(cmd, voxelMipPass,
                         {{pointSampler, voxRadianceMipViews[m - 1], GEN}, {VK_NULL_HANDLE, voxRadianceMipViews[m], GEN},
                          {pointSampler, voxNormalMipViews[m - 1], GEN}, {VK_NULL_HANDLE, voxNormalMipViews[m], GEN}}, &mp,
                         sizeof(mp), g, g, g);
                computeToCompute(cmd);
            }
            voxLevelValid[k] = true;
        }
    }
    stamp(5);

    // ---- 2c. volumetric fog: inject (with temporal reprojection) -> integrate
    if (doFog) {
        FramePush fogPush = fp;
        fogPush.historyWeight = fogValid ? 0.95f : 0.0f;
        Image& cur = fogScatter[fogIndex];
        Image& prev = fogScatter[fogIndex ^ 1];
        dispatch(cmd, fogInjectPass,
                 {{shadowSampler, shadowMap.view, RO},
                  {shadowSampler, shadowAtlas.view, RO},
                  {linearSampler, prev.view, GEN},
                  {VK_NULL_HANDLE, cur.view, GEN},
                  {cubeSampler, envIrr.view, GEN},
                  {volumeSampler, voxRadiance.view, GEN}},
                 &fogPush, sizeof(fogPush), (kFogW + 7) / 8, (kFogH + 7) / 8, kFogD);
        computeToCompute(cmd);
        dispatch(cmd, fogIntegratePass, {{pointSampler, cur.view, GEN}, {VK_NULL_HANDLE, fogIntegrated.view, GEN}}, &fp,
                 sizeof(fp), (kFogW + 7) / 8, (kFogH + 7) / 8, 1);
        computeToCompute(cmd);
        fogIndex ^= 1;
        fogValid = true;
    } else {
        fogValid = false;
    }
    stamp(6);

    // ---- 3. ambient occlusion
    if (rs.ao) {
        dispatch(cmd, aoPass, {{pointSampler, depth.view, RO}, {pointSampler, gNormal.view, RO}, {VK_NULL_HANDLE, aoRaw.view, GEN}},
                 &fp, sizeof(fp), gx, gy);
        computeToCompute(cmd);
        dispatch(cmd, aoBlurPass,
                 {{pointSampler, aoRaw.view, GEN},
                  {pointSampler, depth.view, RO},
                  {pointSampler, gNormal.view, RO},
                  {VK_NULL_HANDLE, ao.view, GEN}},
                 &fp, sizeof(fp), gx, gy);
        computeToCompute(cmd);
    }
    stamp(7);

    // ---- 3b. Lumen-style reflections: GGX rays (half res) -> spatial reuse + temporal accumulation
    if (rs.ssr && rs.taa) {
        FramePush rp = fp;
        rp.historyWeight = rs.ssrMaxRoughness;
        rp.pad = (reflValid && historyValid) ? 0.0f : 1.0f;
        dispatch(cmd, reflTracePass,
                 {{pointSampler, depth.view, RO},
                  {pointSampler, gNormal.view, RO},
                  {pointSampler, gBase.view, RO},
                  {linearSampler, history[historyIndex].view, GEN},
                  {pointSampler, velocity.view, RO},
                  {cubeSampler, envSpec.view, GEN},
                  {volumeSampler, voxRadiance.view, GEN},
                  {volumeSampler, voxNormalVol.view, GEN},
                  {VK_NULL_HANDLE, reflRay.view, GEN},
                  {VK_NULL_HANDLE, reflRayDir.view, GEN},
                  {pointSampler, gEmission.view, RO}},
                 &rp, sizeof(rp), (reflRay.extent.width + 7) / 8, (reflRay.extent.height + 7) / 8);
        computeToCompute(cmd);
        reflIndex ^= 1;
        dispatch(cmd, reflResolvePass,
                 {{pointSampler, depth.view, RO},
                  {pointSampler, gNormal.view, RO},
                  {pointSampler, gBase.view, RO},
                  {pointSampler, reflRay.view, GEN},
                  {pointSampler, reflRayDir.view, GEN},
                  {linearSampler, reflHist[reflIndex ^ 1].view, GEN},
                  {pointSampler, velocity.view, RO},
                  {VK_NULL_HANDLE, reflHist[reflIndex].view, GEN}},
                 &rp, sizeof(rp), gx, gy);
        computeToCompute(cmd);
        reflValid = true;
    } else {
        reflValid = false;
    }

    // ---- 4. deferred lighting (diffuse GI traced at half resolution first)
    // Diffuse GI: Lumen-style screen traces + voxel continuation, filtered over space and time (needs the
    // previous frame: TAA); otherwise the voxel-only 6-cone gather.
    bool screenGi = rs.gi && rs.screenGI && rs.taa;
    if (screenGi) {
        dispatch(cmd, sgiTracePass,
                 {{pointSampler, depth.view, RO},
                  {pointSampler, gNormal.view, RO},
                  {linearSampler, history[historyIndex].view, GEN},
                  {pointSampler, velocity.view, RO},
                  {cubeSampler, envSpec.view, GEN},
                  {volumeSampler, voxRadiance.view, GEN},
                  {volumeSampler, voxNormalVol.view, GEN},
                  {VK_NULL_HANDLE, giHalf.view, GEN},
                  {pointSampler, gEmission.view, RO}},
                 &fp, sizeof(fp), (giHalf.extent.width + 7) / 8, (giHalf.extent.height + 7) / 8);
        computeToCompute(cmd);
        FramePush gp = fp;
        gp.historyWeight = (giValid && historyValid) ? 0.0f : 1.0f;
        giIndex ^= 1;
        dispatch(cmd, sgiFilterPass,
                 {{pointSampler, giHalf.view, GEN},
                  {pointSampler, giHist[giIndex ^ 1].view, GEN},
                  {pointSampler, depth.view, RO},
                  {pointSampler, gNormal.view, RO},
                  {pointSampler, velocity.view, RO},
                  {VK_NULL_HANDLE, giHist[giIndex].view, GEN}},
                 &gp, sizeof(gp), (giHalf.extent.width + 7) / 8, (giHalf.extent.height + 7) / 8);
        computeToCompute(cmd);
        giValid = true;
    } else if (rs.gi) {
        giValid = false;
        dispatch(cmd, giDiffusePass,
                 {{pointSampler, depth.view, RO},
                  {pointSampler, gNormal.view, RO},
                  {cubeSampler, envSpec.view, GEN},
                  {volumeSampler, voxRadiance.view, GEN},
                  {VK_NULL_HANDLE, giHalf.view, GEN},
                  {volumeSampler, voxNormalVol.view, GEN}},
                 &fp, sizeof(fp), (giHalf.extent.width + 7) / 8, (giHalf.extent.height + 7) / 8);
        computeToCompute(cmd);
    }
    dispatch(cmd, lightingPass,
             {{pointSampler, depth.view, RO},
              {pointSampler, gBase.view, RO},
              {pointSampler, gNormal.view, RO},
              {pointSampler, gEmission.view, RO},
              {pointSampler, ao.view, GEN},
              {shadowSampler, shadowMap.view, RO},
              {cubeSampler, envSpec.view, GEN},
              {cubeSampler, envIrr.view, GEN},
              {cubeSampler, skyCube.view, GEN},
              {VK_NULL_HANDLE, hdr.view, GEN},
              {volumeSampler, voxRadiance.view, GEN},
              {linearSampler, history[historyIndex].view, GEN},
              {pointSampler, velocity.view, RO},
              {textures->sampler, textures->view(light.hdriTexture), RO},
              {shadowSampler, shadowAtlas.view, RO},
              {linearSampler, fogIntegrated.view, GEN},
              {pointSampler, screenGi ? giHist[giIndex].view : giHalf.view, GEN},
              {volumeSampler, voxNormalVol.view, GEN},
              {pointSampler, reflHist[reflIndex].view, GEN},
              {linearSampler, brdfLut.view, GEN},
              {pointSampler, shadowMap.view, RO},
              {pointSampler, shadowAtlas.view, RO},
              {linearSampler, ltcLut.view, RO}},
             &fp, sizeof(fp), gx, gy);
    computeToCompute(cmd);
    stamp(8);

    // ---- 4b. glass & transparency (forward, back to front) on top of the lit opaque scene
    bool litView = rs.debugMode == DEBUG_LIT || rs.debugMode == DEBUG_LIGHTING;
    if (sv.transTaskCount > 0 && litView) {
        // Copies of the opaque scene: colour (mipmapped, for frosted glass) and depth.
        int32_t mode = 0;
        dispatch(cmd, scenePyramidPass,
                 {{pointSampler, hdr.view, GEN}, {VK_NULL_HANDLE, sceneColorMipViews[0], GEN},
                  {pointSampler, depth.view, RO}, {VK_NULL_HANDLE, opaqueDepth.view, GEN}},
                 &mode, sizeof(mode), gx, gy);
        computeToCompute(cmd);
        mode = 1;
        for (uint32_t m = 1; m < (uint32_t)sceneColorMipViews.size(); m++) {
            uint32_t mw = std::max(1u, rext.width >> m), mh = std::max(1u, rext.height >> m);
            dispatch(cmd, scenePyramidPass,
                     {{pointSampler, sceneColorMipViews[m - 1], GEN}, {VK_NULL_HANDLE, sceneColorMipViews[m], GEN},
                      {pointSampler, depth.view, RO}, {VK_NULL_HANDLE, opaqueDepth.view, GEN}},
                     &mode, sizeof(mode), (mw + 7) / 8, (mh + 7) / 8);
            computeToCompute(cmd);
        }
        auto pushTrans = [&](bool full) {
            VkDescriptorImageInfo ii[11] = {{pointSampler, hzb.view, GEN},
                                            {cubeSampler, sceneColor.view, GEN},
                                            {pointSampler, opaqueDepth.view, GEN},
                                            {pointSampler, backDepth.view, RO},
                                            {pointSampler, backNormal.view, RO},
                                            {cubeSampler, envSpec.view, GEN},
                                            {volumeSampler, voxRadiance.view, GEN},
                                            {shadowSampler, shadowMap.view, RO},
                                            {shadowSampler, shadowAtlas.view, RO},
                                            {linearSampler, fogIntegrated.view, GEN},
                                            {volumeSampler, voxNormalVol.view, GEN}};
            VkWriteDescriptorSet wr[11]{};
            uint32_t n = full ? 11u : 1u;
            for (uint32_t i = 0; i < n; i++) {
                wr[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                wr[i].dstBinding = i;
                wr[i].descriptorCount = 1;
                wr[i].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
                wr[i].pImageInfo = &ii[i];
            }
            ctx->cmdPushDescriptorSet(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, transLayout, 0, n, wr);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, transLayout, 1, 1, &textures->set, 0, nullptr);
        };
        auto transPush = [&](uint32_t viewIndex) {
            GlassPush gp{{fs.frameData.address, fs.viewData.address + sizeof(GpuViewData) * viewIndex, sv.meshes, sv.instances,
                          sv.transTasks, stats.address, visibility.address},
                         fs.lights.address, fs.shadowViews.address};
            vkCmdPushConstants(cmd, transLayout, drawStages, 0, sizeof(gp), &gp);
        };
        VkViewport tvp{0, 0, rw, rh, 0, 1};
        VkRect2D tsc{{0, 0}, rext};

        // Thickness: nearest back faces (depth + outward normal).
        imageBarrier(cmd, backDepth.image, VK_IMAGE_ASPECT_DEPTH_BIT, VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, 0, kDepthStages,
                     kDepthRW, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL);
        imageBarrier(cmd, backNormal.image, VK_IMAGE_ASPECT_COLOR_BIT, VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, 0,
                     VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                     VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
        {
            VkRenderingAttachmentInfo ca{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
            ca.imageView = backNormal.view;
            ca.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
            ca.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
            ca.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
            VkRenderingAttachmentInfo da{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
            da.imageView = backDepth.view;
            da.imageLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL;
            da.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
            da.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
            da.clearValue.depthStencil = {0.0f, 0};
            VkRenderingInfo ri{VK_STRUCTURE_TYPE_RENDERING_INFO};
            ri.renderArea = {{0, 0}, rext};
            ri.layerCount = 1;
            ri.colorAttachmentCount = 1;
            ri.pColorAttachments = &ca;
            ri.pDepthAttachment = &da;
            vkCmdBeginRendering(cmd, &ri);
            vkCmdSetViewport(cmd, 0, 1, &tvp);
            vkCmdSetScissor(cmd, 0, 1, &tsc);
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, transBackPipeline);
            pushTrans(false);
            transPush(kViewTrans0);
            ctx->cmdDrawMeshTasks(cmd, transGroupsX, transGroupsY, 1);
            vkCmdEndRendering(cmd);
        }
        imageBarrier(cmd, backDepth.image, VK_IMAGE_ASPECT_DEPTH_BIT, kDepthStages, VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
                     VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                     VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        imageBarrier(cmd, backNormal.image, VK_IMAGE_ASPECT_COLOR_BIT, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                     VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT, VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
                     VK_ACCESS_2_SHADER_SAMPLED_READ_BIT, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                     VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        // Forward pass into the HDR image, velocity and the real depth buffer.
        memoryBarrier(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_WRITE_BIT | VK_ACCESS_2_SHADER_READ_BIT,
                      VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                      VK_ACCESS_2_SHADER_SAMPLED_READ_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
        imageBarrier(cmd, velocity.image, VK_IMAGE_ASPECT_COLOR_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                     VK_ACCESS_2_SHADER_SAMPLED_READ_BIT, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                     VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                     VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
        imageBarrier(cmd, depth.image, VK_IMAGE_ASPECT_DEPTH_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                     VK_ACCESS_2_SHADER_SAMPLED_READ_BIT, kDepthStages, kDepthRW, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                     VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL);
        {
            VkRenderingAttachmentInfo ca[2]{};
            Image* targets[2] = {&hdr, &velocity};
            VkImageLayout layouts[2] = {VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
            for (int i = 0; i < 2; i++) {
                ca[i].sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
                ca[i].imageView = targets[i]->view;
                ca[i].imageLayout = layouts[i];
                ca[i].loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
                ca[i].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
            }
            VkRenderingAttachmentInfo da{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
            da.imageView = depth.view;
            da.imageLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL;
            da.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
            da.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
            VkRenderingInfo ri{VK_STRUCTURE_TYPE_RENDERING_INFO};
            ri.renderArea = {{0, 0}, rext};
            ri.layerCount = 1;
            ri.colorAttachmentCount = 2;
            ri.pColorAttachments = ca;
            ri.pDepthAttachment = &da;
            vkCmdBeginRendering(cmd, &ri);
            vkCmdSetViewport(cmd, 0, 1, &tvp);
            vkCmdSetScissor(cmd, 0, 1, &tsc);
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, glassPipeline);
            pushTrans(true);
            transPush(kViewTrans0 + 1);
            ctx->cmdDrawMeshTasks(cmd, transGroupsX, transGroupsY, 1);
            vkCmdEndRendering(cmd);
        }
        imageBarrier(cmd, velocity.image, VK_IMAGE_ASPECT_COLOR_BIT, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                     VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                     VK_ACCESS_2_SHADER_SAMPLED_READ_BIT, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                     VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        imageBarrier(cmd, depth.image, VK_IMAGE_ASPECT_DEPTH_BIT, kDepthStages, VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
                     VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                     VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        memoryBarrier(cmd, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                      VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_READ_BIT);
    }
    stamp(9);

    // ---- 5. TAA
    Image* finalImage = &hdr;
    if (rs.taa) {
        Image& prevH = history[historyIndex];
        Image& curH = history[historyIndex ^ 1];
        TaaPush tp{{w, h}, {rw, rh}, taaJitter, historyValid ? 0.0f : 1.0f, renderScale};
        dispatch(cmd, taaPass,
                 {{pointSampler, hdr.view, GEN},
                  {pointSampler, depth.view, RO},
                  {pointSampler, velocity.view, RO},
                  {linearSampler, prevH.view, GEN},
                  {VK_NULL_HANDLE, curH.view, GEN}},
                 &tp, sizeof(tp), ogx, ogy);
        computeToCompute(cmd);
        historyIndex ^= 1;
        historyValid = true;
        finalImage = &curH;
    } else {
        historyValid = false;
    }
    stamp(10);

    bool lit = rs.debugMode == DEBUG_LIT || rs.debugMode == DEBUG_LIGHTING || rs.debugMode == DEBUG_CASCADES;
    // ---- post data for this frame
    GpuPostData pd{};
    {
        bool useCamDof = rs.dofFromBlender && cam.hasDof;
        float sensor = useCamDof ? cam.sensorMM : 36.0f;
        float aspect = w / h;
        float focal = useCamDof ? cam.lensMM / 1000.0f
                                : (sensor / 1000.0f) * 0.5f / std::tan(std::atan(std::tan(cam.fovY * 0.5f) * aspect));
        pd.exposureMul = fd.exposure;
        pd.autoExposure = rs.autoExposure ? 1u : 0u;
        pd.exposureComp = rs.exposure + rs.exposureCompensation;
        // Upscaled images are a little softer: sharpen more (like FSR's RCAS), still clamped and halo-free.
        pd.sharpen = lit ? std::min(1.0f, rs.sharpen + 0.3f * (renderScale - 1.0f)) : 0.0f;
        pd.bloomIntensity = (rs.bloom && lit) ? rs.bloomIntensity : 0.0f;
        pd.lensDirt = rs.lensDirt;
        pd.viewTransform = rs.viewTransform;
        pd.look = rs.look;
        pd.bloomTint = rs.bloomTint;
        pd.contrast = rs.contrast;
        pd.saturation = rs.saturation;
        pd.vignette = rs.vignette;
        pd.chromatic = rs.chromaticAberration;
        pd.grain = rs.filmGrain;
        pd.wbCoeffs = whiteBalance(rs.temperature, rs.tint);
        pd.frameIndex = (uint32_t)frameIndex;
        pd.lift = glm::vec4(glm::vec3(rs.lift), rs.lift.w);
        pd.gammaG = rs.gammaGrade;
        pd.gain = rs.gain;
        pd.aeMinEV = rs.aeMinEV;
        pd.aeMaxEV = rs.aeMaxEV;
        pd.aeSpeedUp = rs.aeSpeedUp;
        pd.aeSpeedDown = rs.aeSpeedDown;
        pd.aeLowPct = 0.1f;
        pd.aeHighPct = 0.9f;
        pd.dt = std::clamp(frameDt, 0.0f, 0.25f);
        pd.raw = (!lit && rs.debugMode != DEBUG_MESHLETS) ? 1u : 0u;
        pd.focusDistance = useCamDof ? cam.dofFocusDistance : rs.dofFocusDistance;
        pd.fstop = useCamDof ? cam.dofFStop : rs.dofFStop;
        pd.focalLength = std::max(focal, 0.001f);
        pd.sensorWidth = sensor;
        pd.maxCoc = rs.dofMaxRadius * (h / 1080.0f);
        pd.dof = (rs.dof || useCamDof) && lit && !cam.ortho ? 1u : 0u;
        pd.autoFocus = rs.dofAutoFocus ? 1u : 0u;
        pd.znear = cam.nearZ;
        pd.shutter = rs.motionBlurShutter;
        pd.motionBlur = rs.motionBlur && lit ? 1u : 0u;
        pd.resolution = {w, h};
        memcpy(fs.postData.mapped, &pd, sizeof(pd));
        ctx->flush(fs.postData);
    }
    uint32_t postIndex = 0;
    if (pd.dof) {
        PostPassPush pp{fs.frameData.address, fs.postData.address, 0u, 0u};
        uint32_t hw = dofHalf[0].extent.width, hh = dofHalf[0].extent.height;
        dispatch(cmd, dofPass, {{pointSampler, finalImage->view, GEN}, {pointSampler, depth.view, RO},
                                {linearSampler, dofHalf[1].view, GEN}, {VK_NULL_HANDLE, dofHalf[0].view, GEN}},
                 &pp, sizeof(pp), (hw + 7) / 8, (hh + 7) / 8);
        computeToCompute(cmd);
        pp.mode = 1u;
        dispatch(cmd, dofPass, {{pointSampler, finalImage->view, GEN}, {pointSampler, depth.view, RO},
                                {pointSampler, dofHalf[0].view, GEN}, {VK_NULL_HANDLE, dofHalf[1].view, GEN}},
                 &pp, sizeof(pp), (hw + 7) / 8, (hh + 7) / 8);
        computeToCompute(cmd);
        pp.mode = 2u;
        dispatch(cmd, dofPass, {{pointSampler, finalImage->view, GEN}, {pointSampler, depth.view, RO},
                                {linearSampler, dofHalf[1].view, GEN}, {VK_NULL_HANDLE, post[postIndex].view, GEN}},
                 &pp, sizeof(pp), ogx, ogy);
        computeToCompute(cmd);
        finalImage = &post[postIndex];
        postIndex ^= 1;
    }
    if (pd.motionBlur) {
        PostPassPush pp{fs.frameData.address, fs.postData.address, 0u, 0u};
        dispatch(cmd, motionBlurPass, {{pointSampler, finalImage->view, GEN}, {pointSampler, velocity.view, RO},
                                       {pointSampler, depth.view, RO}, {VK_NULL_HANDLE, post[postIndex].view, GEN}},
                 &pp, sizeof(pp), ogx, ogy);
        computeToCompute(cmd);
        finalImage = &post[postIndex];
        postIndex ^= 1;
    }
    stamp(11);

    // ---- 6. bloom
    bool doBloom = rs.bloom && lit;
    // ---- eye adaptation: histogram of the final HDR image, then smooth adaptation
    if (rs.autoExposure && lit) {
        HistogramPush hp{fs.postData.address, exposureBuf.address, histogramBuf.address};
        dispatch(cmd, histogramPass, {{pointSampler, finalImage->view, GEN}}, &hp, sizeof(hp), (ext.width / 2 + 15) / 16,
                 (ext.height / 2 + 15) / 16);
        memoryBarrier(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_WRITE_BIT,
                      VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT);
        dispatch(cmd, adaptPass, {}, &hp, sizeof(hp), 1, 1);
        memoryBarrier(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_WRITE_BIT,
                      VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                      VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_TRANSFER_READ_BIT);
        VkBufferCopy ec{0, 0, 16};
        vkCmdCopyBuffer(cmd, exposureBuf.buffer, exposureReadback.buffer, 1, &ec);
    }
    if (doBloom) {
        uint32_t mips = (uint32_t)bloomMipViews.size();
        for (uint32_t m = 0; m < mips; m++) {
            uint32_t dw = std::max(1u, bloom.extent.width >> m), dh = std::max(1u, bloom.extent.height >> m);
            glm::vec2 srcTexel = m == 0 ? glm::vec2(1.0f / w, 1.0f / h)
                                        : glm::vec2(1.0f / (float)std::max(1u, bloom.extent.width >> (m - 1)),
                                                    1.0f / (float)std::max(1u, bloom.extent.height >> (m - 1)));
            BloomDownPush bp{srcTexel, {(float)dw, (float)dh}, m == 0 ? 1u : 0u};
            VkImageView src = m == 0 ? finalImage->view : bloomMipViews[m - 1];
            dispatch(cmd, bloomDownPass, {{linearSampler, src, GEN}, {VK_NULL_HANDLE, bloomMipViews[m], GEN}}, &bp,
                     sizeof(bp), (dw + 7) / 8, (dh + 7) / 8);
            computeToCompute(cmd);
        }
        for (int m = (int)mips - 2; m >= 0; m--) {
            uint32_t dw = std::max(1u, bloom.extent.width >> m), dh = std::max(1u, bloom.extent.height >> m);
            glm::vec2 lowerTexel(1.0f / (float)std::max(1u, bloom.extent.width >> (m + 1)),
                                 1.0f / (float)std::max(1u, bloom.extent.height >> (m + 1)));
            BloomUpPush up{lowerTexel, {(float)dw, (float)dh}};
            dispatch(cmd, bloomUpPass, {{linearSampler, bloomMipViews[m + 1], GEN}, {VK_NULL_HANDLE, bloomMipViews[m], GEN}},
                     &up, sizeof(up), (dw + 7) / 8, (dh + 7) / 8);
            computeToCompute(cmd);
        }
    }
    memoryBarrier(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_WRITE_BIT,
                  VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
    stamp(12);

    // ---- 7. tonemap + UI into the swapchain
    VkImage swapImage = ctx->swapImages[imageIndex];
    imageBarrier(cmd, swapImage, VK_IMAGE_ASPECT_COLOR_BIT, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, 0,
                 VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                 VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
    {
        VkRenderingAttachmentInfo ca{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
        ca.imageView = ctx->swapViews[imageIndex];
        ca.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        ca.loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        ca.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        VkRenderingInfo ri{VK_STRUCTURE_TYPE_RENDERING_INFO};
        ri.renderArea = {{0, 0}, ext};
        ri.layerCount = 1;
        ri.colorAttachmentCount = 1;
        ri.pColorAttachments = &ca;
        vkCmdBeginRendering(cmd, &ri);
        VkViewport vp{0, 0, w, h, 0, 1};
        VkRect2D sc{{0, 0}, ext};
        vkCmdSetViewport(cmd, 0, 1, &vp);
        vkCmdSetScissor(cmd, 0, 1, &sc);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, tonemapPipeline);
        VkDescriptorImageInfo ii[2] = {{pointSampler, finalImage->view, GEN}, {linearSampler, bloomMipViews[0], GEN}};
        VkWriteDescriptorSet wr[2]{};
        for (uint32_t i = 0; i < 2; i++) {
            wr[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            wr[i].dstBinding = i;
            wr[i].descriptorCount = 1;
            wr[i].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
            wr[i].pImageInfo = &ii[i];
        }
        ctx->cmdPushDescriptorSet(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, tonemapLayout, 0, 2, wr);
        TonemapPush tp{fs.postData.address, exposureBuf.address};
        vkCmdPushConstants(cmd, tonemapLayout, VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(tp), &tp);
        vkCmdDraw(cmd, 3, 1, 0, 0);
        bool shotWithoutUi = !screenshotPath.empty() && !screenshotUi;
        if (drawUi && !shotWithoutUi) drawUi(cmd);
        vkCmdEndRendering(cmd);
    }

    bool screenshot = !screenshotPath.empty();
    bool capturing = (!capturePath.empty() && !captured) || screenshot;
    if (capturing) {
        imageBarrier(cmd, swapImage, VK_IMAGE_ASPECT_COLOR_BIT, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                     VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT, VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                     VK_ACCESS_2_TRANSFER_READ_BIT, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                     VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
        VkBufferImageCopy copy{};
        copy.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        copy.imageExtent = {ext.width, ext.height, 1};
        vkCmdCopyImageToBuffer(cmd, swapImage, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, captureBuffer.buffer, 1, &copy);
        imageBarrier(cmd, swapImage, VK_IMAGE_ASPECT_COLOR_BIT, VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                     VK_ACCESS_2_TRANSFER_READ_BIT, VK_PIPELINE_STAGE_2_NONE, 0, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                     VK_IMAGE_LAYOUT_PRESENT_SRC_KHR);
    } else {
        imageBarrier(cmd, swapImage, VK_IMAGE_ASPECT_COLOR_BIT, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                     VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT, VK_PIPELINE_STAGE_2_NONE, 0,
                     VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR);
    }
    stamp(13);
    VK_CHECK(vkEndCommandBuffer(cmd));

    // ---- submit + present
    VkSemaphoreSubmitInfo waitInfo{VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO};
    waitInfo.semaphore = fs.acquired;
    waitInfo.stageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
    VkSemaphoreSubmitInfo signalInfo{VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO};
    signalInfo.semaphore = renderDone[imageIndex];
    signalInfo.stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    VkCommandBufferSubmitInfo cbi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO};
    cbi.commandBuffer = cmd;
    VkSubmitInfo2 si{VK_STRUCTURE_TYPE_SUBMIT_INFO_2};
    si.waitSemaphoreInfoCount = 1;
    si.pWaitSemaphoreInfos = &waitInfo;
    si.commandBufferInfoCount = 1;
    si.pCommandBufferInfos = &cbi;
    si.signalSemaphoreInfoCount = 1;
    si.pSignalSemaphoreInfos = &signalInfo;
    VK_CHECK(vkQueueSubmit2(ctx->queue, 1, &si, fs.fence));
    fs.submitted = true;

    VkPresentInfoKHR pi{VK_STRUCTURE_TYPE_PRESENT_INFO_KHR};
    pi.waitSemaphoreCount = 1;
    pi.pWaitSemaphores = &renderDone[imageIndex];
    pi.swapchainCount = 1;
    pi.pSwapchains = &ctx->swapchain;
    pi.pImageIndices = &imageIndex;
    VkResult pr = vkQueuePresentKHR(ctx->queue, &pi);

    if (capturing) {
        VK_CHECK(vkWaitForFences(dev, 1, &fs.fence, VK_TRUE, UINT64_MAX));
        if (screenshot) {
            writeImage(screenshotPath, ext.width, ext.height);
            screenshotResult = screenshotPath;
            screenshotPath.clear();
        } else {
            writeCapture(ext.width, ext.height);
        }
    }

    prevViewProj = viewProj;
    hasPrev = true;
    frameIndex++;
    if (pr == VK_ERROR_OUT_OF_DATE_KHR || pr == VK_SUBOPTIMAL_KHR) return false;
    if (pr != VK_SUCCESS) VK_CHECK(pr);
    return true;
}

// Minimal PNG writer (stored deflate blocks; no external dependency).
static uint32_t crc32Of(const uint8_t* d, size_t n, uint32_t c = 0xFFFFFFFFu) {
    static uint32_t table[256];
    static bool init = false;
    if (!init) {
        for (uint32_t i = 0; i < 256; i++) {
            uint32_t v = i;
            for (int k = 0; k < 8; k++) v = (v & 1) ? 0xEDB88320u ^ (v >> 1) : v >> 1;
            table[i] = v;
        }
        init = true;
    }
    for (size_t i = 0; i < n; i++) c = table[(c ^ d[i]) & 0xFF] ^ (c >> 8);
    return c;
}
static void writePng(const std::string& path, const std::vector<uint8_t>& rgb, uint32_t w, uint32_t h) {
    std::vector<uint8_t> raw;
    raw.reserve((size_t)(w * 3 + 1) * h);
    for (uint32_t y = 0; y < h; y++) {
        raw.push_back(0);
        raw.insert(raw.end(), rgb.begin() + (size_t)y * w * 3, rgb.begin() + (size_t)(y + 1) * w * 3);
    }
    std::vector<uint8_t> z = {0x78, 0x01};
    for (size_t off = 0; off < raw.size(); off += 65535) {
        size_t n = std::min<size_t>(65535, raw.size() - off);
        z.push_back(off + n == raw.size() ? 1 : 0);
        z.push_back(n & 0xFF); z.push_back(n >> 8); z.push_back(~n & 0xFF); z.push_back((~n >> 8) & 0xFF);
        z.insert(z.end(), raw.begin() + off, raw.begin() + off + n);
    }
    uint32_t a = 1, b = 0;
    for (uint8_t v : raw) { a = (a + v) % 65521; b = (b + a) % 65521; }
    uint32_t adler = (b << 16) | a;
    for (int i = 3; i >= 0; i--) z.push_back((adler >> (i * 8)) & 0xFF);
    std::ofstream f(path, std::ios::binary);
    auto be32 = [&](uint32_t v) { uint8_t q[4] = {uint8_t(v >> 24), uint8_t(v >> 16), uint8_t(v >> 8), uint8_t(v)}; f.write((char*)q, 4); };
    auto chunk = [&](const char* type, const std::vector<uint8_t>& data) {
        be32((uint32_t)data.size());
        std::vector<uint8_t> td(type, type + 4);
        td.insert(td.end(), data.begin(), data.end());
        f.write((const char*)td.data(), td.size());
        be32(crc32Of(td.data(), td.size()) ^ 0xFFFFFFFFu);
    };
    const uint8_t sig[8] = {137, 80, 78, 71, 13, 10, 26, 10};
    f.write((const char*)sig, 8);
    std::vector<uint8_t> ihdr = {uint8_t(w >> 24), uint8_t(w >> 16), uint8_t(w >> 8), uint8_t(w),
                                 uint8_t(h >> 24), uint8_t(h >> 16), uint8_t(h >> 8), uint8_t(h), 8, 2, 0, 0, 0};
    chunk("IHDR", ihdr);
    chunk("IDAT", z);
    chunk("IEND", {});
}

void Renderer::writeImage(const std::string& path, uint32_t width, uint32_t height) {
    if (path.size() > 4 && path.substr(path.size() - 4) == ".bmp") {
        std::string keep = capturePath;
        capturePath = path;
        bool wasCaptured = captured;
        writeCapture(width, height);
        captured = wasCaptured;
        capturePath = keep;
        return;
    }
    ctx->invalidate(captureBuffer);
    const uint8_t* src = (const uint8_t*)captureBuffer.mapped;
    bool rgba = ctx->swapFormat == VK_FORMAT_R8G8B8A8_SRGB || ctx->swapFormat == VK_FORMAT_R8G8B8A8_UNORM;
    std::vector<uint8_t> rgb((size_t)width * height * 3);
    for (size_t i = 0; i < (size_t)width * height; i++) {
        rgb[i * 3 + 0] = rgba ? src[i * 4 + 0] : src[i * 4 + 2];
        rgb[i * 3 + 1] = src[i * 4 + 1];
        rgb[i * 3 + 2] = rgba ? src[i * 4 + 2] : src[i * 4 + 0];
    }
    writePng(path, rgb, width, height);
}

void Renderer::writeCapture(uint32_t width, uint32_t height) {
    ctx->invalidate(captureBuffer);
    const uint8_t* src = (const uint8_t*)captureBuffer.mapped;
    bool rgba = ctx->swapFormat == VK_FORMAT_R8G8B8A8_SRGB || ctx->swapFormat == VK_FORMAT_R8G8B8A8_UNORM;
    std::ofstream f(capturePath, std::ios::binary);
    uint32_t dataSize = width * height * 4;
    uint8_t header[54] = {'B', 'M'};
    auto put32 = [&](int off, uint32_t v) { memcpy(header + off, &v, 4); };
    put32(2, 54 + dataSize);
    put32(10, 54);
    put32(14, 40);
    put32(18, width);
    put32(22, (uint32_t)(-(int32_t)height));  // top-down
    header[26] = 1;
    header[28] = 32;
    put32(34, dataSize);
    f.write((const char*)header, 54);
    std::vector<uint8_t> row(width * 4);
    for (uint32_t y = 0; y < height; y++) {
        const uint8_t* s = src + (size_t)y * width * 4;
        for (uint32_t x = 0; x < width; x++) {
            row[x * 4 + 0] = rgba ? s[x * 4 + 2] : s[x * 4 + 0];
            row[x * 4 + 1] = s[x * 4 + 1];
            row[x * 4 + 2] = rgba ? s[x * 4 + 0] : s[x * 4 + 2];
            row[x * 4 + 3] = 255;
        }
        f.write((const char*)row.data(), row.size());
    }
    captured = true;
    printf("Captured %ux%u frame to %s\n", width, height, capturePath.c_str());
}
