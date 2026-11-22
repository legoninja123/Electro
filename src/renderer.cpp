#include "renderer.h"

#include <glm/gtc/matrix_transform.hpp>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>

static constexpr VkFormat kHdrFormat = VK_FORMAT_R16G16B16A16_SFLOAT;
static constexpr VkFormat kVelocityFormat = VK_FORMAT_R16G16_SFLOAT;
static constexpr VkFormat kDepthFormat = VK_FORMAT_D32_SFLOAT;

struct DrawPush {
    VkDeviceAddress frame, meshes, instances, tasks, stats;
};
struct TaaPush {
    glm::vec2 resolution;
    float reset;
    float pad;
};
struct TonemapPush {
    float exposure;
    float sharpen;
};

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
    b.subresourceRange = {aspect, 0, 1, 0, 1};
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

static float halton(uint32_t index, uint32_t base) {
    float f = 1.0f, r = 0.0f;
    while (index > 0) {
        f /= (float)base;
        r += f * (float)(index % base);
        index /= base;
    }
    return r;
}

// Reverse-Z, infinite far plane, Vulkan clip space (y down), OpenGL-style view space (-Z forward).
static glm::mat4 perspectiveReverseZ(float fovY, float aspect, float nearZ) {
    float f = 1.0f / std::tan(fovY * 0.5f);
    glm::mat4 p(0.0f);
    p[0][0] = f / aspect;
    p[1][1] = -f;
    p[2][3] = -1.0f;
    p[3][2] = nearZ;
    return p;
}

static void extractFrustum(const glm::mat4& m, glm::vec4 planes[5]) {
    glm::vec4 r0(m[0][0], m[1][0], m[2][0], m[3][0]);
    glm::vec4 r1(m[0][1], m[1][1], m[2][1], m[3][1]);
    glm::vec4 r2(m[0][2], m[1][2], m[2][2], m[3][2]);
    glm::vec4 r3(m[0][3], m[1][3], m[2][3], m[3][3]);
    planes[0] = r3 + r0;  // left
    planes[1] = r3 - r0;  // right
    planes[2] = r3 + r1;  // top/bottom
    planes[3] = r3 - r1;
    planes[4] = r3 - r2;  // near (reverse-Z: z <= w)
    for (int i = 0; i < 5; i++) planes[i] /= glm::length(glm::vec3(planes[i]));
}

// ------------------------------------------------------------------ setup
void Renderer::init(VkContext* c) {
    ctx = c;
    VkDevice dev = ctx->device;

    VkSamplerCreateInfo sci{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
    sci.magFilter = sci.minFilter = VK_FILTER_LINEAR;
    sci.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
    sci.addressModeU = sci.addressModeV = sci.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    sci.maxLod = 0.0f;
    VK_CHECK(vkCreateSampler(dev, &sci, nullptr, &linearSampler));
    sci.magFilter = sci.minFilter = VK_FILTER_NEAREST;
    VK_CHECK(vkCreateSampler(dev, &sci, nullptr, &pointSampler));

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
        s.statsReadback = ctx->createBuffer(16, VK_BUFFER_USAGE_TRANSFER_DST_BIT, MemType::Readback);
        VkQueryPoolCreateInfo qci{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
        qci.queryType = VK_QUERY_TYPE_TIMESTAMP;
        qci.queryCount = 2;
        VK_CHECK(vkCreateQueryPool(dev, &qci, nullptr, &s.queries));
        vkResetQueryPool(dev, s.queries, 0, 2);
    }
    stats = ctx->createBuffer(16, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                                      VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                              MemType::GpuOnly);
    createPipelines();
    onSwapchainRecreated();
}

void Renderer::createPipelines() {
    VkDevice dev = ctx->device;

    // ---- meshlet raster pipeline (task -> mesh -> fragment)
    {
        VkPushConstantRange pcr{VK_SHADER_STAGE_TASK_BIT_EXT | VK_SHADER_STAGE_MESH_BIT_EXT | VK_SHADER_STAGE_FRAGMENT_BIT,
                                0, sizeof(DrawPush)};
        VkPipelineLayoutCreateInfo lci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        lci.pushConstantRangeCount = 1;
        lci.pPushConstantRanges = &pcr;
        VK_CHECK(vkCreatePipelineLayout(dev, &lci, nullptr, &meshLayout));

        VkShaderModule task = ctx->loadShader("meshlet.task.spv");
        VkShaderModule mesh = ctx->loadShader("meshlet.mesh.spv");
        VkShaderModule frag = ctx->loadShader("shade.frag.spv");
        VkPipelineShaderStageCreateInfo stages[3]{};
        VkShaderStageFlagBits st[3] = {VK_SHADER_STAGE_TASK_BIT_EXT, VK_SHADER_STAGE_MESH_BIT_EXT, VK_SHADER_STAGE_FRAGMENT_BIT};
        VkShaderModule mods[3] = {task, mesh, frag};
        for (int i = 0; i < 3; i++) {
            stages[i].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
            stages[i].stage = st[i];
            stages[i].module = mods[i];
            stages[i].pName = "main";
        }
        VkPipelineViewportStateCreateInfo vp{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
        vp.viewportCount = 1;
        vp.scissorCount = 1;
        VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
        rs.polygonMode = VK_POLYGON_MODE_FILL;
        rs.cullMode = VK_CULL_MODE_NONE;  // culling is done per primitive in the mesh shader
        rs.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
        rs.lineWidth = 1.0f;
        VkPipelineMultisampleStateCreateInfo msaa{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
        msaa.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
        VkPipelineDepthStencilStateCreateInfo ds{VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
        ds.depthTestEnable = VK_TRUE;
        ds.depthWriteEnable = VK_TRUE;
        ds.depthCompareOp = VK_COMPARE_OP_GREATER;
        VkPipelineColorBlendAttachmentState att[2]{};
        att[0].colorWriteMask = 0xF;
        att[1].colorWriteMask = 0xF;  // must match att[0] (independentBlend off); RG16 ignores B/A
        VkPipelineColorBlendStateCreateInfo cb{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
        cb.attachmentCount = 2;
        cb.pAttachments = att;
        VkDynamicState dyn[] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
        VkPipelineDynamicStateCreateInfo dsi{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};
        dsi.dynamicStateCount = 2;
        dsi.pDynamicStates = dyn;
        VkFormat colorFormats[2] = {kHdrFormat, kVelocityFormat};
        VkPipelineRenderingCreateInfo ri{VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO};
        ri.colorAttachmentCount = 2;
        ri.pColorAttachmentFormats = colorFormats;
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
        gci.layout = meshLayout;
        VK_CHECK(vkCreateGraphicsPipelines(dev, VK_NULL_HANDLE, 1, &gci, nullptr, &meshPipeline));
        for (auto m : mods) vkDestroyShaderModule(dev, m, nullptr);
    }

    // ---- TAA compute
    {
        VkDescriptorSetLayoutBinding b[5]{};
        for (uint32_t i = 0; i < 5; i++) {
            b[i].binding = i;
            b[i].descriptorCount = 1;
            b[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
            b[i].descriptorType = i < 4 ? VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER : VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
        }
        VkDescriptorSetLayoutCreateInfo sci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        sci.flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR;
        sci.bindingCount = 5;
        sci.pBindings = b;
        VK_CHECK(vkCreateDescriptorSetLayout(dev, &sci, nullptr, &taaSetLayout));
        VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(TaaPush)};
        VkPipelineLayoutCreateInfo lci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        lci.setLayoutCount = 1;
        lci.pSetLayouts = &taaSetLayout;
        lci.pushConstantRangeCount = 1;
        lci.pPushConstantRanges = &pcr;
        VK_CHECK(vkCreatePipelineLayout(dev, &lci, nullptr, &taaLayout));
        VkShaderModule cs = ctx->loadShader("taa.comp.spv");
        VkComputePipelineCreateInfo cci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        cci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        cci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        cci.stage.module = cs;
        cci.stage.pName = "main";
        cci.layout = taaLayout;
        VK_CHECK(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cci, nullptr, &taaPipeline));
        vkDestroyShaderModule(dev, cs, nullptr);
    }

    // ---- tonemap layout (pipeline depends on swapchain format, built in onSwapchainRecreated)
    {
        VkDescriptorSetLayoutBinding b{};
        b.binding = 0;
        b.descriptorCount = 1;
        b.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        b.stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
        VkDescriptorSetLayoutCreateInfo sci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        sci.flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR;
        sci.bindingCount = 1;
        sci.pBindings = &b;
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

void Renderer::createTargets() {
    VkExtent2D e = ctx->swapExtent;
    hdr = ctx->createImage(kHdrFormat, e, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
                           VK_IMAGE_ASPECT_COLOR_BIT);
    velocity = ctx->createImage(kVelocityFormat, e, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
                                VK_IMAGE_ASPECT_COLOR_BIT);
    depth = ctx->createImage(kDepthFormat, e, VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
                             VK_IMAGE_ASPECT_DEPTH_BIT);
    for (auto& h : history)
        h = ctx->createImage(kHdrFormat, e, VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
                             VK_IMAGE_ASPECT_COLOR_BIT);
    // Put both history images in SHADER_READ_ONLY so per-frame transitions are uniform.
    ctx->immediateSubmit([&](VkCommandBuffer cmd) {
        for (auto& h : history)
            imageBarrier(cmd, h.image, VK_IMAGE_ASPECT_COLOR_BIT, VK_PIPELINE_STAGE_2_NONE, 0,
                         VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_READ_BIT, VK_IMAGE_LAYOUT_UNDEFINED,
                         VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    });
    captureBuffer = ctx->createBuffer((VkDeviceSize)e.width * e.height * 4, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                      MemType::Readback);
    historyValid = false;
}

void Renderer::destroyTargets() {
    ctx->destroyImage(hdr);
    ctx->destroyImage(velocity);
    ctx->destroyImage(depth);
    for (auto& h : history) ctx->destroyImage(h);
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
    VkPipelineShaderStageCreateInfo stages[2]{};
    stages[0] = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_VERTEX_BIT, vs, "main"};
    stages[1] = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_FRAGMENT_BIT, fs, "main"};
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
    for (auto& s : slots) {
        vkDestroyCommandPool(dev, s.pool, nullptr);
        vkDestroyFence(dev, s.fence, nullptr);
        vkDestroySemaphore(dev, s.acquired, nullptr);
        vkDestroyQueryPool(dev, s.queries, nullptr);
        ctx->destroyBuffer(s.frameData);
        ctx->destroyBuffer(s.statsReadback);
    }
    for (auto s : renderDone) vkDestroySemaphore(dev, s, nullptr);
    ctx->destroyBuffer(stats);
    vkDestroyPipeline(dev, meshPipeline, nullptr);
    vkDestroyPipeline(dev, taaPipeline, nullptr);
    vkDestroyPipeline(dev, tonemapPipeline, nullptr);
    vkDestroyPipelineLayout(dev, meshLayout, nullptr);
    vkDestroyPipelineLayout(dev, taaLayout, nullptr);
    vkDestroyPipelineLayout(dev, tonemapLayout, nullptr);
    vkDestroyDescriptorSetLayout(dev, taaSetLayout, nullptr);
    vkDestroyDescriptorSetLayout(dev, tonemapSetLayout, nullptr);
    vkDestroySampler(dev, linearSampler, nullptr);
    vkDestroySampler(dev, pointSampler, nullptr);
}

// ------------------------------------------------------------------ frame
bool Renderer::drawFrame(Scene& scene, const FrameInput& in) {
    VkDevice dev = ctx->device;
    uint32_t slotIndex = (uint32_t)(frameIndex % kFrames);
    FrameSlot& fs = slots[slotIndex];
    VK_CHECK(vkWaitForFences(dev, 1, &fs.fence, VK_TRUE, UINT64_MAX));

    if (fs.submitted) {
        uint64_t ts[2] = {0, 0};
        if (vkGetQueryPoolResults(dev, fs.queries, 0, 2, sizeof(ts), ts, 8, VK_QUERY_RESULT_64_BIT) == VK_SUCCESS)
            gpuMs = (float)((ts[1] - ts[0]) * (double)ctx->props.limits.timestampPeriod * 1e-6);
        ctx->invalidate(fs.statsReadback);
        const uint32_t* s = (const uint32_t*)fs.statsReadback.mapped;
        visibleMeshlets = s[0];
        visibleTriangles = s[1];
    }

    uint32_t imageIndex = 0;
    VkResult acq = vkAcquireNextImageKHR(dev, ctx->swapchain, UINT64_MAX, fs.acquired, VK_NULL_HANDLE, &imageIndex);
    if (acq == VK_ERROR_OUT_OF_DATE_KHR) return false;
    if (acq != VK_SUCCESS && acq != VK_SUBOPTIMAL_KHR) VK_CHECK(acq);
    VK_CHECK(vkResetFences(dev, 1, &fs.fence));

    // ---- per-frame constants
    VkExtent2D ext = ctx->swapExtent;
    float w = (float)ext.width, h = (float)ext.height;
    glm::mat4 proj = perspectiveReverseZ(in.fovY, w / h, in.nearZ);
    glm::mat4 projJ = proj;
    if (in.taa) {
        uint32_t j = (uint32_t)(frameIndex % 16) + 1;
        projJ[2][0] += (halton(j, 2) - 0.5f) * 2.0f / w;
        projJ[2][1] += (halton(j, 3) - 0.5f) * 2.0f / h;
    }
    glm::mat4 viewProj = proj * in.view;
    if (!hasPrev) prevViewProj = viewProj;

    SceneGpuView sv = scene.prepare(slotIndex);

    GpuFrameData fd{};
    fd.viewProj = projJ * in.view;
    fd.viewProjNoJitter = viewProj;
    fd.prevViewProjNoJitter = prevViewProj;
    glm::vec3 camPos = glm::vec3(glm::inverse(in.view)[3]);
    if (in.freezeCulling) {
        for (int i = 0; i < 5; i++) fd.frustum[i] = frozenFrustum[i];
        fd.camPos = frozenCamPos;
    } else {
        extractFrustum(viewProj, fd.frustum);
        for (int i = 0; i < 5; i++) frozenFrustum[i] = fd.frustum[i];
        frozenCamPos = camPos;
        fd.camPos = camPos;
    }
    fd.exposure = std::exp2(in.exposure);
    fd.sunDir = glm::normalize(in.sunDir);
    fd.sunIntensity = in.sunIntensity;
    fd.sunColor = in.sunColor;
    fd.debugMode = in.debugMode;
    fd.ambientColor = in.ambient;
    fd.taskCount = sv.taskCount;
    fd.resolution = {w, h};
    uint32_t maxX = ctx->meshProps.maxTaskWorkGroupCount[0];
    uint32_t groupsX = std::max(1u, std::min(sv.taskCount, maxX));
    uint32_t groupsY = (sv.taskCount + groupsX - 1) / groupsX;
    fd.taskDispatchX = groupsX;
    fd.cullFlags = 0;
    memcpy(fs.frameData.mapped, &fd, sizeof(fd));
    ctx->flush(fs.frameData);

    // ---- record
    VkCommandBuffer cmd = fs.cmd;
    VK_CHECK(vkResetCommandPool(dev, fs.pool, 0));
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    VK_CHECK(vkBeginCommandBuffer(cmd, &bi));
    vkCmdResetQueryPool(cmd, fs.queries, 0, 2);
    vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, fs.queries, 0);

    vkCmdFillBuffer(cmd, stats.buffer, 0, 16, 0);
    memoryBarrier(cmd, VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                  VK_PIPELINE_STAGE_2_TASK_SHADER_BIT_EXT | VK_PIPELINE_STAGE_2_MESH_SHADER_BIT_EXT,
                  VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);

    const VkPipelineStageFlags2 kFragCompute = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    imageBarrier(cmd, hdr.image, VK_IMAGE_ASPECT_COLOR_BIT, kFragCompute, 0,
                 VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                 VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
    imageBarrier(cmd, velocity.image, VK_IMAGE_ASPECT_COLOR_BIT, kFragCompute, 0,
                 VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                 VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
    imageBarrier(cmd, depth.image, VK_IMAGE_ASPECT_DEPTH_BIT, kFragCompute, 0,
                 VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
                 VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
                 VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL);

    // ---- geometry pass
    {
        VkRenderingAttachmentInfo color[2]{};
        color[0].sType = color[1].sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
        color[0].imageView = hdr.view;
        color[0].imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        color[0].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        color[0].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        color[0].clearValue.color = {{in.ambient.r, in.ambient.g, in.ambient.b, 1.0f}};
        color[1] = color[0];
        color[1].imageView = velocity.view;
        color[1].clearValue.color = {{0, 0, 0, 0}};
        VkRenderingAttachmentInfo da{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
        da.imageView = depth.view;
        da.imageLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL;
        da.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        da.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        da.clearValue.depthStencil = {0.0f, 0};
        VkRenderingInfo ri{VK_STRUCTURE_TYPE_RENDERING_INFO};
        ri.renderArea = {{0, 0}, ext};
        ri.layerCount = 1;
        ri.colorAttachmentCount = 2;
        ri.pColorAttachments = color;
        ri.pDepthAttachment = &da;
        vkCmdBeginRendering(cmd, &ri);
        VkViewport vp{0, 0, w, h, 0, 1};
        VkRect2D sc{{0, 0}, ext};
        vkCmdSetViewport(cmd, 0, 1, &vp);
        vkCmdSetScissor(cmd, 0, 1, &sc);
        if (sv.taskCount > 0) {
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, meshPipeline);
            DrawPush push{fs.frameData.address, sv.meshes, sv.instances, sv.tasks, stats.address};
            vkCmdPushConstants(cmd, meshLayout,
                               VK_SHADER_STAGE_TASK_BIT_EXT | VK_SHADER_STAGE_MESH_BIT_EXT | VK_SHADER_STAGE_FRAGMENT_BIT,
                               0, sizeof(push), &push);
            ctx->cmdDrawMeshTasks(cmd, groupsX, groupsY, 1);
        }
        vkCmdEndRendering(cmd);
    }

    // stats -> readback
    memoryBarrier(cmd, VK_PIPELINE_STAGE_2_TASK_SHADER_BIT_EXT | VK_PIPELINE_STAGE_2_MESH_SHADER_BIT_EXT,
                  VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_READ_BIT);
    VkBufferCopy bc{0, 0, 16};
    vkCmdCopyBuffer(cmd, stats.buffer, fs.statsReadback.buffer, 1, &bc);

    imageBarrier(cmd, hdr.image, VK_IMAGE_ASPECT_COLOR_BIT, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                 VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT, kFragCompute, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                 VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    imageBarrier(cmd, velocity.image, VK_IMAGE_ASPECT_COLOR_BIT, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                 VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                 VK_ACCESS_2_SHADER_SAMPLED_READ_BIT, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                 VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    imageBarrier(cmd, depth.image, VK_IMAGE_ASPECT_DEPTH_BIT, VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
                 VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                 VK_ACCESS_2_SHADER_SAMPLED_READ_BIT, VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
                 VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);

    // ---- TAA resolve
    Image* finalImage = &hdr;
    if (in.taa) {
        Image& prevH = history[historyIndex];
        Image& curH = history[historyIndex ^ 1];
        imageBarrier(cmd, curH.image, VK_IMAGE_ASPECT_COLOR_BIT, kFragCompute, 0, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                     VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL);
        VkDescriptorImageInfo ii[5] = {
            {pointSampler, hdr.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
            {pointSampler, depth.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
            {pointSampler, velocity.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
            {linearSampler, prevH.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
            {VK_NULL_HANDLE, curH.view, VK_IMAGE_LAYOUT_GENERAL},
        };
        VkWriteDescriptorSet wr[5]{};
        for (uint32_t i = 0; i < 5; i++) {
            wr[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            wr[i].dstBinding = i;
            wr[i].descriptorCount = 1;
            wr[i].descriptorType = i < 4 ? VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER : VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
            wr[i].pImageInfo = &ii[i];
        }
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, taaPipeline);
        ctx->cmdPushDescriptorSet(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, taaLayout, 0, 5, wr);
        TaaPush tp{{w, h}, historyValid ? 0.0f : 1.0f, 0.0f};
        vkCmdPushConstants(cmd, taaLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(tp), &tp);
        vkCmdDispatch(cmd, (ext.width + 7) / 8, (ext.height + 7) / 8, 1);
        imageBarrier(cmd, curH.image, VK_IMAGE_ASPECT_COLOR_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                     VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, kFragCompute, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                     VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        historyIndex ^= 1;
        historyValid = true;
        finalImage = &curH;
    } else {
        historyValid = false;
    }

    // ---- tonemap to swapchain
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
        VkDescriptorImageInfo ii{pointSampler, finalImage->view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
        VkWriteDescriptorSet wr{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
        wr.dstBinding = 0;
        wr.descriptorCount = 1;
        wr.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        wr.pImageInfo = &ii;
        ctx->cmdPushDescriptorSet(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, tonemapLayout, 0, 1, &wr);
        TonemapPush tp{fd.exposure, in.debugMode == DEBUG_LIT ? in.sharpen : 0.0f};
        vkCmdPushConstants(cmd, tonemapLayout, VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(tp), &tp);
        vkCmdDraw(cmd, 3, 1, 0, 0);
        vkCmdEndRendering(cmd);
    }

    bool capturing = !capturePath.empty() && !captured;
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
    vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, fs.queries, 1);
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
        writeCapture(ext.width, ext.height);
    }

    prevViewProj = viewProj;
    hasPrev = true;
    frameIndex++;
    if (pr == VK_ERROR_OUT_OF_DATE_KHR || pr == VK_SUBOPTIMAL_KHR) return false;
    if (pr != VK_SUCCESS) VK_CHECK(pr);
    return true;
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
