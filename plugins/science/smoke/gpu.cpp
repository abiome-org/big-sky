#define VOLK_IMPLEMENTATION
#include "gpu.hpp"

#include <algorithm>
#include <cstdlib>
#include <stdexcept>
#include <utility>

namespace sierra::smoke {
namespace {

void check(VkResult r, const char* what) {
    if (r>=0) return;
    throw std::runtime_error(std::string("Vulkan: ")+what+" failed ("+std::to_string(int(r))+")"+
        (r==VK_ERROR_OUT_OF_DEVICE_MEMORY ? ", out of GPU memory" : ""));
}

constexpr std::array device_extensions{VK_KHR_PUSH_DESCRIPTOR_EXTENSION_NAME};

// Device-local heap space the driver says this process can still use.
uint64_t budget(VkPhysicalDevice p) {
    uint32_t n = 0;
    vkEnumerateDeviceExtensionProperties(p,nullptr,&n,nullptr);
    std::vector<VkExtensionProperties> list(n);
    vkEnumerateDeviceExtensionProperties(p,nullptr,&n,list.data());
    bool known = std::any_of(list.begin(),list.end(),[](auto& e) {
        return !std::strcmp(e.extensionName,VK_EXT_MEMORY_BUDGET_EXTENSION_NAME);
    });
    VkPhysicalDeviceMemoryBudgetPropertiesEXT room{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT};
    VkPhysicalDeviceMemoryProperties2 props{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2};
    if (known) props.pNext = &room;
    vkGetPhysicalDeviceMemoryProperties2(p,&props);
    uint64_t best = 0;
    for (uint32_t i=0; i<props.memoryProperties.memoryHeapCount; ++i) {
        if (!(props.memoryProperties.memoryHeaps[i].flags&VK_MEMORY_HEAP_DEVICE_LOCAL_BIT)) continue;
        uint64_t size = props.memoryProperties.memoryHeaps[i].size;
        if (known) size = room.heapBudget[i]>room.heapUsage[i] ? room.heapBudget[i]-room.heapUsage[i] : 0;
        best = std::max(best,size);
    }
    return best;
}

} // namespace

bool available() {
    try {
        return Device::open() != nullptr;
    } catch (...) {
        return false;
    }
}

DevicePtr Device::open() {
    static const VkResult loader = volkInitialize();
    if (loader!=VK_SUCCESS) throw std::runtime_error("Smoke needs a Vulkan 1.3 driver, and libvulkan.so.1 was not found");
    auto d = std::make_shared<Device>();
    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app.apiVersion = VK_API_VERSION_1_3;
    VkInstanceCreateInfo info{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    info.pApplicationInfo = &app;
    check(vkCreateInstance(&info,nullptr,&d->instance),"vkCreateInstance");
    volkLoadInstanceOnly(d->instance);

    uint32_t n = 0;
    vkEnumeratePhysicalDevices(d->instance,&n,nullptr);
    std::vector<VkPhysicalDevice> all(n);
    vkEnumeratePhysicalDevices(d->instance,&n,all.data());
    const char* wanted = std::getenv("SIERRA_GPU");
    std::string names;
    double best = -1;
    for (auto p : all) {
        VkPhysicalDeviceProperties props;
        vkGetPhysicalDeviceProperties(p,&props);
        names += std::string(names.empty() ? "" : ", ")+props.deviceName;
        if (props.apiVersion<VK_API_VERSION_1_3) continue;
        if (wanted && *wanted && !std::strstr(props.deviceName,wanted)) continue;
        double score = double(budget(p));
        if (props.deviceType==VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) score += 1e15;
        else if (props.deviceType!=VK_PHYSICAL_DEVICE_TYPE_CPU) score += 1e14;
        if (score<=best) continue;
        best = score;
        d->physical = p;
        d->name = props.deviceName;
        d->software = props.deviceType==VK_PHYSICAL_DEVICE_TYPE_CPU;
    }
    if (!d->physical) throw std::runtime_error("No Vulkan 1.3 device"+(wanted ? " matches SIERRA_GPU="+std::string(wanted)
        : std::string())+(names.empty() ? "" : " among "+names));

    vkGetPhysicalDeviceQueueFamilyProperties(d->physical,&n,nullptr);
    std::vector<VkQueueFamilyProperties> families(n);
    vkGetPhysicalDeviceQueueFamilyProperties(d->physical,&n,families.data());
    // A family without graphics leaves a desktop on the same card responsive.
    int family = -1;
    for (uint32_t i=0; i<n; ++i)
        if (families[i].queueFlags&VK_QUEUE_COMPUTE_BIT)
            if (family<0 || !(families[i].queueFlags&VK_QUEUE_GRAPHICS_BIT)) family = int(i);
    if (family<0) throw std::runtime_error("Vulkan device has no compute queue");
    d->family = uint32_t(family);
    float priority = 1;
    VkDeviceQueueCreateInfo queue{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    queue.queueFamilyIndex = d->family;
    queue.queueCount = 1;
    queue.pQueuePriorities = &priority;
    VkPhysicalDeviceVulkan13Features modern{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
    modern.synchronization2 = modern.maintenance4 = VK_TRUE;
    VkPhysicalDeviceFeatures2 features{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
    features.pNext = &modern;
    features.features.shaderStorageImageExtendedFormats = VK_TRUE;
    VkDeviceCreateInfo create{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    create.pNext = &features;
    create.queueCreateInfoCount = 1;
    create.pQueueCreateInfos = &queue;
    create.enabledExtensionCount = uint32_t(device_extensions.size());
    create.ppEnabledExtensionNames = device_extensions.data();
    check(vkCreateDevice(d->physical,&create,nullptr,&d->handle),"vkCreateDevice");
    volkLoadDeviceTable(&d->vk,d->handle);
    auto& vk = d->vk;
    vk.vkGetDeviceQueue(d->handle,d->family,0,&d->queue);
    vkGetPhysicalDeviceMemoryProperties(d->physical,&d->memory);

    VkCommandPoolCreateInfo pool{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    pool.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    pool.queueFamilyIndex = d->family;
    check(vk.vkCreateCommandPool(d->handle,&pool,nullptr,&d->pool),"vkCreateCommandPool");
    VkCommandBufferAllocateInfo cb{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    cb.commandPool = d->pool;
    cb.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cb.commandBufferCount = 1;
    check(vk.vkAllocateCommandBuffers(d->handle,&cb,&d->commands),"vkAllocateCommandBuffers");
    VkFenceCreateInfo fence{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    check(vk.vkCreateFence(d->handle,&fence,nullptr,&d->fence),"vkCreateFence");
    VkSamplerCreateInfo s{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
    s.magFilter = s.minFilter = VK_FILTER_LINEAR;
    s.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
    s.addressModeU = s.addressModeV = s.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    check(vk.vkCreateSampler(d->handle,&s,nullptr,&d->linear),"vkCreateSampler");
    s.addressModeU = s.addressModeV = s.addressModeW = VK_SAMPLER_ADDRESS_MODE_REPEAT;
    check(vk.vkCreateSampler(d->handle,&s,nullptr,&d->periodic),"vkCreateSampler");
    return d;
}

Device::~Device() {
    if (handle) {
        vk.vkDeviceWaitIdle(handle);
        vk.vkDestroySampler(handle,linear,nullptr);
        vk.vkDestroySampler(handle,periodic,nullptr);
        vk.vkDestroyFence(handle,fence,nullptr);
        vk.vkDestroyCommandPool(handle,pool,nullptr);
        vk.vkDestroyDevice(handle,nullptr);
    }
    if (instance) vkDestroyInstance(instance,nullptr);
}

uint64_t Device::free_bytes() const { return budget(physical); }

VkDeviceMemory Device::allocate(const VkMemoryRequirements& need, VkMemoryPropertyFlags wanted) const {
    // Read-back through uncached memory is an order of magnitude slower.
    for (VkMemoryPropertyFlags extra : {wanted&VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT
                                            ? VkMemoryPropertyFlags(VK_MEMORY_PROPERTY_HOST_CACHED_BIT) : 0u, 0u})
        for (uint32_t i=0; i<memory.memoryTypeCount; ++i) {
            auto flags = memory.memoryTypes[i].propertyFlags;
            if (!(need.memoryTypeBits>>i&1) || (flags&(wanted|extra))!=(wanted|extra)) continue;
            VkMemoryAllocateInfo info{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
            info.allocationSize = need.size;
            info.memoryTypeIndex = i;
            VkDeviceMemory out{};
            check(vk.vkAllocateMemory(handle,&info,nullptr,&out),
                  (std::to_string(need.size>>20)+" MiB allocation on "+name).c_str());
            return out;
        }
    throw std::runtime_error("Vulkan: no suitable memory type");
}

Buffer::Buffer(DevicePtr dev, size_t n, bool host) : device(std::move(dev)), bytes(std::max<size_t>(16,(n+3)&~size_t(3))) {
    VkBufferCreateInfo info{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    info.size = bytes;
    info.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT|VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT|
                 VK_BUFFER_USAGE_TRANSFER_SRC_BIT|VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    auto& d = *device;
    check(d.vk.vkCreateBuffer(d.handle,&info,nullptr,&handle),"vkCreateBuffer");
    VkMemoryRequirements need;
    d.vk.vkGetBufferMemoryRequirements(d.handle,handle,&need);
    memory = d.allocate(need,host ? VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT|VK_MEMORY_PROPERTY_HOST_COHERENT_BIT
                                  : VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    check(d.vk.vkBindBufferMemory(d.handle,handle,memory,0),"vkBindBufferMemory");
    if (host) check(d.vk.vkMapMemory(d.handle,memory,0,VK_WHOLE_SIZE,0,&mapped),"vkMapMemory");
}

Buffer::~Buffer() {
    if (!device) return;
    device->vk.vkDestroyBuffer(device->handle,handle,nullptr);
    device->vk.vkFreeMemory(device->handle,memory,nullptr);
}

Buffer& Buffer::operator=(Buffer&& b) noexcept {
    std::swap(device,b.device);
    std::swap(memory,b.memory);
    std::swap(handle,b.handle);
    std::swap(bytes,b.bytes);
    std::swap(mapped,b.mapped);
    return *this;
}

Image::Image(DevicePtr dev, std::array<uint32_t,3> n, VkFormat format) : device(std::move(dev)), size(n) {
    auto& d = *device;
    bool flat = n[2]==0;
    size[2] = std::max(1u,n[2]);
    VkImageCreateInfo info{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    info.imageType = flat ? VK_IMAGE_TYPE_2D : VK_IMAGE_TYPE_3D;
    info.format = format;
    info.extent = {size[0],size[1],size[2]};
    info.mipLevels = info.arrayLayers = 1;
    info.samples = VK_SAMPLE_COUNT_1_BIT;
    info.tiling = VK_IMAGE_TILING_OPTIMAL;
    info.usage = VK_IMAGE_USAGE_STORAGE_BIT|VK_IMAGE_USAGE_SAMPLED_BIT|VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    info.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    check(d.vk.vkCreateImage(d.handle,&info,nullptr,&handle),"vkCreateImage");
    VkMemoryRequirements need;
    d.vk.vkGetImageMemoryRequirements(d.handle,handle,&need);
    memory = d.allocate(need,VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    check(d.vk.vkBindImageMemory(d.handle,handle,memory,0),"vkBindImageMemory");
    VkImageViewCreateInfo v{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    v.image = handle;
    v.viewType = flat ? VK_IMAGE_VIEW_TYPE_2D : VK_IMAGE_VIEW_TYPE_3D;
    v.format = format;
    v.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT,0,1,0,1};
    check(d.vk.vkCreateImageView(d.handle,&v,nullptr,&view),"vkCreateImageView");
}

Image::~Image() {
    if (!device) return;
    device->vk.vkDestroyImageView(device->handle,view,nullptr);
    device->vk.vkDestroyImage(device->handle,handle,nullptr);
    device->vk.vkFreeMemory(device->handle,memory,nullptr);
}

Image& Image::operator=(Image&& b) noexcept {
    std::swap(device,b.device);
    std::swap(memory,b.memory);
    std::swap(handle,b.handle);
    std::swap(view,b.view);
    std::swap(size,b.size);
    std::swap(fresh,b.fresh);
    return *this;
}

Pipeline::Pipeline(DevicePtr dev, std::span<const uint32_t> spirv, std::string kinds, uint32_t push,
                   std::initializer_list<uint32_t> constants)
    : device(std::move(dev)), layout(std::move(kinds)), push_bytes(push) {
    auto& d = *device;
    std::vector<VkDescriptorSetLayoutBinding> slots;
    for (char c : layout) {
        VkDescriptorSetLayoutBinding b{};
        b.binding = uint32_t(slots.size());
        b.descriptorType = c=='b' ? VK_DESCRIPTOR_TYPE_STORAGE_BUFFER : c=='i' ? VK_DESCRIPTOR_TYPE_STORAGE_IMAGE
                                  : VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        b.descriptorCount = 1;
        b.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        slots.push_back(b);
    }
    VkDescriptorSetLayoutCreateInfo si{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    si.flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR;
    si.bindingCount = uint32_t(slots.size());
    si.pBindings = slots.data();
    check(d.vk.vkCreateDescriptorSetLayout(d.handle,&si,nullptr,&set),"vkCreateDescriptorSetLayout");
    VkPushConstantRange range{VK_SHADER_STAGE_COMPUTE_BIT,0,push};
    VkPipelineLayoutCreateInfo li{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    li.setLayoutCount = 1;
    li.pSetLayouts = &set;
    li.pushConstantRangeCount = push ? 1 : 0;
    li.pPushConstantRanges = &range;
    check(d.vk.vkCreatePipelineLayout(d.handle,&li,nullptr,&pipe),"vkCreatePipelineLayout");

    VkShaderModuleCreateInfo mi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    mi.codeSize = spirv.size_bytes();
    mi.pCode = spirv.data();
    VkShaderModule module{};
    check(d.vk.vkCreateShaderModule(d.handle,&mi,nullptr,&module),"vkCreateShaderModule");
    std::vector<VkSpecializationMapEntry> entries;
    for (uint32_t i=0; i<constants.size(); ++i) entries.push_back({i,i*4,4});
    VkSpecializationInfo spec{uint32_t(entries.size()),entries.data(),constants.size()*4,constants.begin()};
    VkComputePipelineCreateInfo ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    ci.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
    ci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    ci.stage.module = module;
    ci.stage.pName = "main";
    ci.stage.pSpecializationInfo = &spec;
    ci.layout = pipe;
    auto r = d.vk.vkCreateComputePipelines(d.handle,nullptr,1,&ci,nullptr,&handle);
    d.vk.vkDestroyShaderModule(d.handle,module,nullptr);
    check(r,"vkCreateComputePipelines");
}

Pipeline::~Pipeline() {
    if (!device) return;
    device->vk.vkDestroyPipeline(device->handle,handle,nullptr);
    device->vk.vkDestroyPipelineLayout(device->handle,pipe,nullptr);
    device->vk.vkDestroyDescriptorSetLayout(device->handle,set,nullptr);
}

Pipeline& Pipeline::operator=(Pipeline&& b) noexcept {
    std::swap(device,b.device);
    std::swap(layout,b.layout);
    std::swap(set,b.set);
    std::swap(pipe,b.pipe);
    std::swap(handle,b.handle);
    std::swap(push_bytes,b.push_bytes);
    return *this;
}

Commands::Commands(const DevicePtr& device) : d(*device), cb(d.commands) {
    VkCommandBufferBeginInfo info{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    info.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    check(d.vk.vkBeginCommandBuffer(cb,&info),"vkBeginCommandBuffer");
}

void Commands::mismatch() { throw std::logic_error("Push constants do not match the pipeline"); }

void Commands::barrier() {
    VkMemoryBarrier2 m{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
    m.srcStageMask = m.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT|VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT|
                                      VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT;
    m.srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT;
    m.dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT|VK_ACCESS_2_MEMORY_WRITE_BIT;
    VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    dep.memoryBarrierCount = 1;
    dep.pMemoryBarriers = &m;
    d.vk.vkCmdPipelineBarrier2(cb,&dep);
}

void Commands::ready(Image& image) {
    if (!image.fresh) return;
    image.fresh = false;
    VkImageMemoryBarrier2 m{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
    m.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT|VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
    m.dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT|VK_ACCESS_2_MEMORY_WRITE_BIT;
    m.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    m.newLayout = VK_IMAGE_LAYOUT_GENERAL;
    m.srcQueueFamilyIndex = m.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    m.image = image.handle;
    m.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT,0,1,0,1};
    VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    dep.imageMemoryBarrierCount = 1;
    dep.pImageMemoryBarriers = &m;
    d.vk.vkCmdPipelineBarrier2(cb,&dep);
}

void Commands::dispatch(const Pipeline& p, std::initializer_list<Binding> bindings, const void* push,
                        std::array<uint32_t,3> n, bool wait) {
    bind(p,bindings,push);
    d.vk.vkCmdDispatch(cb,n[0],n[1],n[2]);
    if (wait) barrier();
}

void Commands::indirect(const Buffer& groups, bool wait) {
    d.vk.vkCmdDispatchIndirect(cb,groups.handle,0);
    if (wait) barrier();
}

void Commands::bind(const Pipeline& p, std::initializer_list<Binding> bindings, const void* push) {
    if (bindings.size()!=p.layout.size()) throw std::logic_error("Bindings do not match the pipeline");
    std::array<VkDescriptorBufferInfo,16> buffers;
    std::array<VkDescriptorImageInfo,16> images;
    std::array<VkWriteDescriptorSet,16> writes;
    uint32_t k = 0;
    for (const auto& b : bindings) {
        auto& w = writes[k];
        w = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
        w.dstBinding = k;
        w.descriptorCount = 1;
        char kind = p.layout[k];
        if ((kind=='b')!=(b.buffer!=nullptr)) throw std::logic_error("Binding kind does not match the pipeline");
        if (b.buffer) {
            buffers[k] = {b.buffer->handle,b.offset,b.range};
            w.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            w.pBufferInfo = &buffers[k];
        } else {
            ready(*b.image);
            images[k] = {kind=='r' ? d.periodic : d.linear,b.image->view,VK_IMAGE_LAYOUT_GENERAL};
            w.descriptorType = kind=='i' ? VK_DESCRIPTOR_TYPE_STORAGE_IMAGE : VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
            w.pImageInfo = &images[k];
        }
        ++k;
    }
    d.vk.vkCmdBindPipeline(cb,VK_PIPELINE_BIND_POINT_COMPUTE,p.handle);
    d.vk.vkCmdPushDescriptorSetKHR(cb,VK_PIPELINE_BIND_POINT_COMPUTE,p.pipe,0,k,writes.data());
    if (p.push_bytes) d.vk.vkCmdPushConstants(cb,p.pipe,VK_SHADER_STAGE_COMPUTE_BIT,0,p.push_bytes,push);
}

void Commands::clear(Image& image) {
    ready(image);
    VkClearColorValue zero{};
    VkImageSubresourceRange all{VK_IMAGE_ASPECT_COLOR_BIT,0,1,0,1};
    d.vk.vkCmdClearColorImage(cb,image.handle,VK_IMAGE_LAYOUT_GENERAL,&zero,1,&all);
    barrier();
}

void Commands::fill(const Buffer& buffer, uint32_t value, size_t offset, size_t bytes) {
    d.vk.vkCmdFillBuffer(cb,buffer.handle,offset,bytes,value);
    barrier();
}

void Commands::copy(const Buffer& from, const Buffer& to, size_t bytes, size_t a, size_t b) {
    VkBufferCopy region{a,b,bytes};
    d.vk.vkCmdCopyBuffer(cb,from.handle,to.handle,1,&region);
    barrier();
}

void Commands::copy(const Buffer& from, Image& to) {
    ready(to);
    VkBufferImageCopy region{};
    region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT,0,0,1};
    region.imageExtent = {to.size[0],to.size[1],to.size[2]};
    d.vk.vkCmdCopyBufferToImage(cb,from.handle,to.handle,VK_IMAGE_LAYOUT_GENERAL,1,&region);
    barrier();
}

void Commands::submit() {
    VkMemoryBarrier2 m{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
    m.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT|VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
    m.srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT;
    m.dstStageMask = VK_PIPELINE_STAGE_2_HOST_BIT;
    m.dstAccessMask = VK_ACCESS_2_HOST_READ_BIT;
    VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    dep.memoryBarrierCount = 1;
    dep.pMemoryBarriers = &m;
    d.vk.vkCmdPipelineBarrier2(cb,&dep);
    check(d.vk.vkEndCommandBuffer(cb),"vkEndCommandBuffer");
    VkSubmitInfo info{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    info.commandBufferCount = 1;
    info.pCommandBuffers = &cb;
    check(d.vk.vkQueueSubmit(d.queue,1,&info,d.fence),"vkQueueSubmit");
    check(d.vk.vkWaitForFences(d.handle,1,&d.fence,VK_TRUE,UINT64_MAX),"vkWaitForFences");
    check(d.vk.vkResetFences(d.handle,1,&d.fence),"vkResetFences");
}

} // namespace sierra::smoke
