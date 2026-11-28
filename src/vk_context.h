#pragma once
#include <vulkan/vulkan.h>
#include <vk_mem_alloc.h>

#include <cstdio>
#include <cstdlib>
#include <functional>
#include <string>
#include <vector>

#define VK_CHECK(x)                                                                         \
    do {                                                                                    \
        VkResult r_ = (x);                                                                  \
        if (r_ != VK_SUCCESS) {                                                             \
            fprintf(stderr, "Vulkan error %d at %s:%d: %s\n", (int)r_, __FILE__, __LINE__, #x); \
            abort();                                                                        \
        }                                                                                   \
    } while (0)

struct GLFWwindow;

enum class MemType { GpuOnly, Upload, Readback };

struct Buffer {
    VkBuffer buffer = VK_NULL_HANDLE;
    VmaAllocation alloc = nullptr;
    VkDeviceAddress address = 0;
    void* mapped = nullptr;
    VkDeviceSize size = 0;
};

struct Image {
    VkImage image = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;
    VmaAllocation alloc = nullptr;
    VkFormat format = VK_FORMAT_UNDEFINED;
    VkExtent2D extent{};
    uint32_t mips = 1;
    uint32_t layers = 1;
};

struct UploadRequest {
    const void* data;
    VkDeviceSize size;
    VkBufferUsageFlags usage;
    Buffer* out;
};

class VkContext {
public:
    bool init(GLFWwindow* window, bool validation);
    void destroy();

    bool createSwapchain(uint32_t width, uint32_t height, VkPresentModeKHR preferred);
    void destroySwapchain();

    Buffer createBuffer(VkDeviceSize size, VkBufferUsageFlags usage, MemType mem);
    void destroyBuffer(Buffer& b);
    void flush(const Buffer& b, VkDeviceSize size = VK_WHOLE_SIZE);
    void invalidate(const Buffer& b);

    Image createImage(VkFormat format, VkExtent2D extent, VkImageUsageFlags usage, VkImageAspectFlags aspect);
    // Generic image: mips/layers/cube. Returns image with a default view of all mips/layers.
    Image createImageEx(VkFormat format, uint32_t width, uint32_t height, uint32_t mips, uint32_t layers,
                        VkImageUsageFlags usage, VkImageAspectFlags aspect, bool cube);
    Image createImage3D(VkFormat format, uint32_t size, uint32_t mips, VkImageUsageFlags usage, uint32_t depth = 0);  // depth 0 = cube
    VkImageView createView(VkImage image, VkFormat format, VkImageViewType type, VkImageAspectFlags aspect,
                           uint32_t baseMip, uint32_t mipCount, uint32_t baseLayer, uint32_t layerCount);
    void destroyImage(Image& img);

    // Uploads several buffers to device-local memory with a single submit.
    void uploadBuffers(std::vector<UploadRequest>& reqs);
    void immediateSubmit(const std::function<void(VkCommandBuffer)>& fn);

    VkShaderModule loadShader(const char* name);

    VkInstance instance = VK_NULL_HANDLE;
    VkDebugUtilsMessengerEXT messenger = VK_NULL_HANDLE;
    VkSurfaceKHR surface = VK_NULL_HANDLE;
    VkPhysicalDevice gpu = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    uint32_t queueFamily = 0;
    VkQueue queue = VK_NULL_HANDLE;
    VmaAllocator vma = nullptr;

    VkSwapchainKHR swapchain = VK_NULL_HANDLE;
    VkFormat swapFormat = VK_FORMAT_UNDEFINED;
    VkExtent2D swapExtent{};
    VkPresentModeKHR presentMode = VK_PRESENT_MODE_FIFO_KHR;
    std::vector<VkImage> swapImages;
    std::vector<VkImageView> swapViews;

    VkPhysicalDeviceProperties props{};
    VkPhysicalDeviceMeshShaderPropertiesEXT meshProps{};
    std::vector<VkPresentModeKHR> presentModes;

    PFN_vkCmdDrawMeshTasksEXT cmdDrawMeshTasks = nullptr;
    PFN_vkCmdPushDescriptorSetKHR cmdPushDescriptorSet = nullptr;

private:
    VkCommandPool uploadPool = VK_NULL_HANDLE;
    VkFence uploadFence = VK_NULL_HANDLE;
    std::string shaderDir;
};
