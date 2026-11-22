#pragma once
#include "vk_context.h"

#include <unordered_map>
#include <vector>

enum TextureFormat : uint32_t {
    TEX_SRGB8 = 0,   // colour data (base colour, emission)
    TEX_UNORM8 = 1,  // non-colour data (roughness, metallic, normal maps)
    TEX_RGBA16F = 2, // HDR (environment maps)
};

// Bindless textures: one descriptor array (set 1) indexed by a slot stored in each material.
class TextureManager {
public:
    static constexpr uint32_t kMaxTextures = 4096;

    void init(VkContext* ctx);
    void destroy();

    // Replaces any texture with the same id. Pixels are tightly packed RGBA (8 bit or half float),
    // bottom row first (Blender order, which matches UV v pointing up).
    void upload(uint32_t id, uint32_t width, uint32_t height, uint32_t format, const void* pixels, uint64_t frameIndex);
    void remove(uint32_t id, uint64_t frameIndex);
    void clear(uint64_t frameIndex);
    void collect(uint64_t frameIndex);  // frees textures no frame in flight can still use

    int32_t slot(int32_t id) const;      // bindless slot or -1
    VkImageView view(int32_t id) const;  // image view, or a 1x1 white texture
    uint32_t generation(int32_t id) const;
    size_t count() const { return textures.size(); }
    size_t bytes() const { return totalBytes; }

    uint32_t maxSize = 4096;
    VkDescriptorSetLayout setLayout = VK_NULL_HANDLE;
    VkDescriptorSet set = VK_NULL_HANDLE;
    VkSampler sampler = VK_NULL_HANDLE;

private:
    struct Texture {
        Image image;
        uint32_t slot = 0;
        size_t bytes = 0;
        uint32_t generation = 0;
    };
    void writeSlot(uint32_t slot, VkImageView view);
    void retire(Texture& t, uint64_t frameIndex);

    VkContext* ctx = nullptr;
    VkDescriptorPool pool = VK_NULL_HANDLE;
    Image dummy;
    std::unordered_map<uint32_t, Texture> textures;
    std::vector<uint32_t> freeSlots;
    struct Garbage {
        uint64_t frame;
        Image image;
        uint32_t slot;
    };
    std::vector<Garbage> garbage;
    size_t totalBytes = 0;
    uint32_t nextGeneration = 1;
};
