#include "textures.h"

#include <algorithm>
#include <cstring>

static void barrier(VkCommandBuffer cmd, VkImage image, uint32_t mip, uint32_t mipCount, VkPipelineStageFlags2 srcStage,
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
    b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, mip, mipCount, 0, 1};
    VkDependencyInfo di{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    di.imageMemoryBarrierCount = 1;
    di.pImageMemoryBarriers = &b;
    vkCmdPipelineBarrier2(cmd, &di);
}

static VkFormat vkFormat(uint32_t f) {
    switch (f) {
        case TEX_SRGB8: return VK_FORMAT_R8G8B8A8_SRGB;
        case TEX_RGBA16F: return VK_FORMAT_R16G16B16A16_SFLOAT;
        default: return VK_FORMAT_R8G8B8A8_UNORM;
    }
}

void TextureManager::init(VkContext* c) {
    ctx = c;
    VkDevice dev = ctx->device;

    VkDescriptorSetLayoutBinding b{0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, kMaxTextures,
                                   VK_SHADER_STAGE_FRAGMENT_BIT | VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    VkDescriptorBindingFlags bf = VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT | VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT |
                                  VK_DESCRIPTOR_BINDING_UPDATE_UNUSED_WHILE_PENDING_BIT;
    VkDescriptorSetLayoutBindingFlagsCreateInfo bfi{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO};
    bfi.bindingCount = 1;
    bfi.pBindingFlags = &bf;
    VkDescriptorSetLayoutCreateInfo lci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, &bfi};
    lci.flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_UPDATE_AFTER_BIND_POOL_BIT;
    lci.bindingCount = 1;
    lci.pBindings = &b;
    VK_CHECK(vkCreateDescriptorSetLayout(dev, &lci, nullptr, &setLayout));

    VkDescriptorPoolSize ps{VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, kMaxTextures};
    VkDescriptorPoolCreateInfo pci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    pci.flags = VK_DESCRIPTOR_POOL_CREATE_UPDATE_AFTER_BIND_BIT;
    pci.maxSets = 1;
    pci.poolSizeCount = 1;
    pci.pPoolSizes = &ps;
    VK_CHECK(vkCreateDescriptorPool(dev, &pci, nullptr, &pool));
    VkDescriptorSetAllocateInfo ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    ai.descriptorPool = pool;
    ai.descriptorSetCount = 1;
    ai.pSetLayouts = &setLayout;
    VK_CHECK(vkAllocateDescriptorSets(dev, &ai, &set));

    VkSamplerCreateInfo sci{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
    sci.magFilter = sci.minFilter = VK_FILTER_LINEAR;
    sci.mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR;
    sci.addressModeU = sci.addressModeV = sci.addressModeW = VK_SAMPLER_ADDRESS_MODE_REPEAT;
    sci.anisotropyEnable = VK_TRUE;
    sci.maxAnisotropy = std::min(8.0f, ctx->props.limits.maxSamplerAnisotropy);
    sci.maxLod = VK_LOD_CLAMP_NONE;
    VK_CHECK(vkCreateSampler(dev, &sci, nullptr, &sampler));

    // Slot 0: 1x1 white, also used as the placeholder for "no HDRI".
    dummy = ctx->createImageEx(VK_FORMAT_R8G8B8A8_UNORM, 1, 1, 1, 1, VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                               VK_IMAGE_ASPECT_COLOR_BIT, false);
    ctx->immediateSubmit([&](VkCommandBuffer cmd) {
        barrier(cmd, dummy.image, 0, 1, VK_PIPELINE_STAGE_2_NONE, 0, VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
        VkClearColorValue white{{1, 1, 1, 1}};
        VkImageSubresourceRange r{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        vkCmdClearColorImage(cmd, dummy.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &white, 1, &r);
        barrier(cmd, dummy.image, 0, 1, VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    });
    writeSlot(0, dummy.view);
    for (uint32_t s = kMaxTextures - 1; s >= 1; s--) freeSlots.push_back(s);
}

void TextureManager::destroy() {
    for (auto& [id, t] : textures) ctx->destroyImage(t.image);
    textures.clear();
    for (auto& g : garbage) ctx->destroyImage(g.image);
    garbage.clear();
    ctx->destroyImage(dummy);
    vkDestroySampler(ctx->device, sampler, nullptr);
    vkDestroyDescriptorPool(ctx->device, pool, nullptr);
    vkDestroyDescriptorSetLayout(ctx->device, setLayout, nullptr);
}

void TextureManager::writeSlot(uint32_t slot, VkImageView view) {
    VkDescriptorImageInfo ii{sampler, view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    VkWriteDescriptorSet w{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
    w.dstSet = set;
    w.dstBinding = 0;
    w.dstArrayElement = slot;
    w.descriptorCount = 1;
    w.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    w.pImageInfo = &ii;
    vkUpdateDescriptorSets(ctx->device, 1, &w, 0, nullptr);
}

void TextureManager::retire(Texture& t, uint64_t frameIndex) {
    totalBytes -= t.bytes;
    garbage.push_back({frameIndex, t.image, t.slot});
}

void TextureManager::upload(uint32_t id, uint32_t width, uint32_t height, uint32_t format, const void* pixels,
                            uint64_t frameIndex) {
    if (width == 0 || height == 0 || freeSlots.empty()) return;
    VkFormat fmt = vkFormat(format);
    size_t texel = format == TEX_RGBA16F ? 8 : 4;
    size_t srcBytes = (size_t)width * height * texel;

    uint32_t w = width, h = height;
    while (std::max(w, h) > maxSize) {
        w = std::max(1u, w / 2);
        h = std::max(1u, h / 2);
    }
    uint32_t mips = 1;
    while ((std::max(w, h) >> mips) > 0) mips++;

    Buffer staging = ctx->createBuffer(srcBytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, MemType::Upload);
    memcpy(staging.mapped, pixels, srcBytes);
    ctx->flush(staging);
    const VkImageUsageFlags usage =
        VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
    Image img = ctx->createImageEx(fmt, w, h, mips, 1, usage, VK_IMAGE_ASPECT_COLOR_BIT, false);
    bool downscale = w != width || h != height;
    Image full;
    if (downscale) full = ctx->createImageEx(fmt, width, height, 1, 1, usage, VK_IMAGE_ASPECT_COLOR_BIT, false);

    ctx->immediateSubmit([&](VkCommandBuffer cmd) {
        const auto T = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
        const auto W = VK_ACCESS_2_TRANSFER_WRITE_BIT, R = VK_ACCESS_2_TRANSFER_READ_BIT;
        const auto DST = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, SRC = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        barrier(cmd, img.image, 0, mips, VK_PIPELINE_STAGE_2_NONE, 0, T, W, VK_IMAGE_LAYOUT_UNDEFINED, DST);
        VkImage copyTarget = downscale ? full.image : img.image;
        if (downscale) barrier(cmd, full.image, 0, 1, VK_PIPELINE_STAGE_2_NONE, 0, T, W, VK_IMAGE_LAYOUT_UNDEFINED, DST);
        VkBufferImageCopy bic{};
        bic.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        bic.imageExtent = {width, height, 1};
        vkCmdCopyBufferToImage(cmd, staging.buffer, copyTarget, DST, 1, &bic);
        if (downscale) {
            barrier(cmd, full.image, 0, 1, T, W, T, R, DST, SRC);
            VkImageBlit blit{};
            blit.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            blit.srcOffsets[1] = {(int32_t)width, (int32_t)height, 1};
            blit.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            blit.dstOffsets[1] = {(int32_t)w, (int32_t)h, 1};
            vkCmdBlitImage(cmd, full.image, SRC, img.image, DST, 1, &blit, VK_FILTER_LINEAR);
        }
        // Mip chain by successive linear blits.
        for (uint32_t m = 1; m < mips; m++) {
            barrier(cmd, img.image, m - 1, 1, T, W, T, R, DST, SRC);
            VkImageBlit blit{};
            blit.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, m - 1, 0, 1};
            blit.srcOffsets[1] = {(int32_t)std::max(1u, w >> (m - 1)), (int32_t)std::max(1u, h >> (m - 1)), 1};
            blit.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, m, 0, 1};
            blit.dstOffsets[1] = {(int32_t)std::max(1u, w >> m), (int32_t)std::max(1u, h >> m), 1};
            vkCmdBlitImage(cmd, img.image, SRC, img.image, DST, 1, &blit, VK_FILTER_LINEAR);
        }
        if (mips > 1)
            barrier(cmd, img.image, 0, mips - 1, T, R, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                    SRC, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        barrier(cmd, img.image, mips - 1, 1, T, W, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                DST, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    });
    ctx->destroyBuffer(staging);
    if (downscale) ctx->destroyImage(full);

    auto it = textures.find(id);
    if (it != textures.end()) retire(it->second, frameIndex);
    Texture t;
    t.image = img;
    t.slot = freeSlots.back();
    freeSlots.pop_back();
    t.bytes = (size_t)w * h * texel * 4 / 3;
    t.generation = nextGeneration++;
    writeSlot(t.slot, img.view);
    totalBytes += t.bytes;
    textures[id] = t;
}

void TextureManager::remove(uint32_t id, uint64_t frameIndex) {
    auto it = textures.find(id);
    if (it == textures.end()) return;
    retire(it->second, frameIndex);
    textures.erase(it);
}

void TextureManager::clear(uint64_t frameIndex) {
    for (auto& [id, t] : textures) retire(t, frameIndex);
    textures.clear();
}

void TextureManager::collect(uint64_t frameIndex) {
    auto it = std::remove_if(garbage.begin(), garbage.end(), [&](Garbage& g) {
        if (g.frame + 3 <= frameIndex) {
            writeSlot(g.slot, dummy.view);
            freeSlots.push_back(g.slot);
            ctx->destroyImage(g.image);
            return true;
        }
        return false;
    });
    garbage.erase(it, garbage.end());
}

int32_t TextureManager::slot(int32_t id) const {
    if (id < 0) return -1;
    auto it = textures.find((uint32_t)id);
    return it == textures.end() ? -1 : (int32_t)it->second.slot;
}

VkImageView TextureManager::view(int32_t id) const {
    if (id >= 0) {
        auto it = textures.find((uint32_t)id);
        if (it != textures.end()) return it->second.image.view;
    }
    return dummy.view;
}

uint32_t TextureManager::generation(int32_t id) const {
    if (id < 0) return 0;
    auto it = textures.find((uint32_t)id);
    return it == textures.end() ? 0 : it->second.generation;
}
