#pragma once

#define VK_NO_PROTOTYPES
#include <volk.h>

#include <array>
#include <cstdint>
#include <cstring>
#include <functional>
#include <initializer_list>
#include <memory>
#include <span>
#include <string>
#include <vector>

// A thin compute-only layer over Vulkan: one queue, push descriptors, dedicated
// allocations and one command buffer at a time. Every image stays in the
// general layout, and every dispatch is followed by a full compute barrier.
namespace sierra::smoke {

struct Device {
    VkInstance instance{};
    VkPhysicalDevice physical{};
    VkDevice handle{};
    VkQueue queue{};
    uint32_t family = 0;
    VkCommandPool pool{};
    VkCommandBuffer commands{};
    VkFence fence{};
    VkSampler linear{}, periodic{};
    VkPhysicalDeviceMemoryProperties memory{};
    std::string name;
    bool software = false;
    VolkDeviceTable vk{};

    // Picks the device with the most free memory, preferring real GPUs. The
    // environment variable SIERRA_GPU selects one by a part of its name.
    static std::shared_ptr<Device> open();
    ~Device();

    uint64_t free_bytes() const;
    VkDeviceMemory allocate(const VkMemoryRequirements& need, VkMemoryPropertyFlags wanted) const;
};
using DevicePtr = std::shared_ptr<Device>;

class Buffer {
    DevicePtr device;
    VkDeviceMemory memory{};
public:
    VkBuffer handle{};
    size_t bytes = 0;
    void* mapped = nullptr; // Host-visible buffers only

    Buffer() = default;
    Buffer(DevicePtr device, size_t bytes, bool host = false);
    ~Buffer();
    Buffer(Buffer&& b) noexcept { *this = std::move(b); }
    Buffer& operator=(Buffer&& b) noexcept;
    explicit operator bool() const { return handle; }
    template<class T> T* as() const { return static_cast<T*>(mapped); }
};

class Image {
    DevicePtr device;
    VkDeviceMemory memory{};
public:
    VkImage handle{};
    VkImageView view{};
    std::array<uint32_t,3> size{};
    bool fresh = true; // Not yet moved to the general layout

    Image() = default;
    // A depth of zero makes a 2D image.
    Image(DevicePtr device, std::array<uint32_t,3> size, VkFormat format);
    ~Image();
    Image(Image&& b) noexcept { *this = std::move(b); }
    Image& operator=(Image&& b) noexcept;
    explicit operator bool() const { return handle; }
};

// Bindings in declaration order. The layout string has one letter for each:
// b storage buffer, i storage image, t texture clamped at its edge, r repeated.
struct Binding {
    const Buffer* buffer = nullptr;
    Image* image = nullptr;
    size_t offset = 0, range = VK_WHOLE_SIZE;
    Binding(const Buffer& b, size_t offset = 0, size_t range = VK_WHOLE_SIZE)
        : buffer(&b), offset(offset), range(range) {}
    Binding(Image& i) : image(&i) {}
};

class Pipeline {
    DevicePtr device;
public:
    std::string layout;
    VkDescriptorSetLayout set{};
    VkPipelineLayout pipe{};
    VkPipeline handle{};
    uint32_t push_bytes = 0;

    Pipeline() = default;
    Pipeline(DevicePtr device, std::span<const uint32_t> spirv, std::string layout, uint32_t push_bytes,
             std::initializer_list<uint32_t> constants = {});
    ~Pipeline();
    Pipeline(Pipeline&& b) noexcept { *this = std::move(b); }
    Pipeline& operator=(Pipeline&& b) noexcept;
};

// Records work, then runs it and waits.
class Commands {
    Device& d;
    VkCommandBuffer cb;
public:
    explicit Commands(const DevicePtr& device);
    Commands(const Commands&) = delete;

    void dispatch(const Pipeline& p, std::initializer_list<Binding> bindings, const void* push,
                  std::array<uint32_t,3> groups, bool wait = true);
    template<class Push>
    void run(const Pipeline& p, std::initializer_list<Binding> bindings, const Push& push,
             std::array<uint32_t,3> groups, bool wait = true) {
        static_assert(sizeof(Push)%4==0);
        if (sizeof(Push)!=p.push_bytes) mismatch();
        dispatch(p,bindings,&push,groups,wait);
    }
    // Takes the number of groups from the start of a buffer.
    template<class Push>
    void run(const Pipeline& p, std::initializer_list<Binding> bindings, const Push& push, const Buffer& groups,
             bool wait = true) {
        if (sizeof(Push)!=p.push_bytes) mismatch();
        bind(p,bindings,&push);
        indirect(groups,wait);
    }
    void barrier();
    void clear(Image& image);
    void fill(const Buffer& buffer, uint32_t value, size_t offset = 0, size_t bytes = VK_WHOLE_SIZE);
    void copy(const Buffer& from, const Buffer& to, size_t bytes, size_t from_offset = 0, size_t to_offset = 0);
    void copy(const Buffer& from, Image& to);
    void submit();
private:
    void bind(const Pipeline& p, std::initializer_list<Binding> bindings, const void* push);
    void indirect(const Buffer& groups, bool wait);
    void ready(Image& image);
    [[noreturn]] static void mismatch();
};

inline std::array<uint32_t,3> groups(std::array<int,3> cells, std::array<int,3> local) {
    return {uint32_t((cells[0]+local[0]-1)/local[0]),uint32_t((cells[1]+local[1]-1)/local[1]),
            uint32_t((cells[2]+local[2]-1)/local[2])};
}

// Copies host data into a device-local resource.
template<class T, class Target>
void upload(const DevicePtr& device, const std::vector<T>& data, Target& target) {
    Buffer staging(device,data.size()*sizeof(T),true);
    std::memcpy(staging.mapped,data.data(),staging.bytes);
    Commands c(device);
    if constexpr (std::is_same_v<Target,Image>) c.copy(staging,target);
    else c.copy(staging,target,staging.bytes);
    c.submit();
}

} // namespace sierra::smoke
