// driver_compile: compile SPIR-V modules on the local Vulkan driver and print what the driver says
// about the machine code, through VK_KHR_pipeline_executable_properties.
//
// It reads one job per line from standard input and answers each with one line of JSON on standard
// output. The first line it prints names the device and driver. `shader_cost.py` writes the jobs and
// owns the comparison; this program only builds pipelines. It submits no work and needs no display.
//
// A job is tab-separated `key=value` fields:
//   job=<n>            echoed in the answer
//   compute=<file>     a compute module, or
//   vertex=<file> and fragment=<file>, with measure=vertex or measure=fragment
//   subgroup=<n>       require this subgroup size, and full subgroups (compute)
//   desc=<set>:<binding>:<VkDescriptorType>:<count>,...
//   push=<bytes>
//   attrs=<kind>,...   the kind of each vertex attribute: float, int or uint
//   colors=<location>:<kind>,...
//   depth=1            attach a depth buffer that the pipeline writes

#include <charconv>
#include <vulkan/vulkan.h>

#include <cinttypes>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <iterator>
#include <map>
#include <sstream>
#include <string>
#include <vector>

namespace {

constexpr int kExitNoDevice = 3;
constexpr uint32_t kApiVersion = VK_API_VERSION_1_3;

using Job = std::map<std::string, std::string>;

std::vector<std::string> split(const std::string& text, char separator) {
    std::vector<std::string> parts;
    std::istringstream stream(text);
    for (std::string part; std::getline(stream, part, separator);) parts.push_back(part);
    return parts;
}

std::string quoted(const char* text) {
    std::string out = "\"";
    for (const char* c = text; *c; ++c) {
        if (*c == '"' || *c == '\\') out += '\\';
        out += static_cast<unsigned char>(*c) < 0x20 ? ' ' : *c;
    }
    return out + '"';
}

uint32_t number(const std::string& text) {
    return static_cast<uint32_t>(std::strtoul(text.c_str(), nullptr, 10));
}

// Everything the device advertises that changes how shaders compile. The live renderer enables the
// robust-buffer pair too, and those bounds checks are part of what a shader costs.
struct Features {
    VkPhysicalDeviceRobustness2FeaturesEXT robustness2{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ROBUSTNESS_2_FEATURES_EXT};
    VkPhysicalDeviceShaderFloatControls2Features float_controls2{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT_CONTROLS_2_FEATURES};
    VkPhysicalDevicePipelineExecutablePropertiesFeaturesKHR executable{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_EXECUTABLE_PROPERTIES_FEATURES_KHR};
    VkPhysicalDeviceVulkan13Features v13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
    VkPhysicalDeviceVulkan12Features v12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
    VkPhysicalDeviceVulkan11Features v11{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES};
    VkPhysicalDeviceFeatures2 core{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
    std::vector<const char*> extensions;

    void append(void* next) {
        auto* tail = reinterpret_cast<VkBaseOutStructure*>(&core);
        while (tail->pNext) tail = tail->pNext;
        tail->pNext = static_cast<VkBaseOutStructure*>(next);
    }

    // False when the device cannot report executable statistics.
    bool query(VkPhysicalDevice device) {
        uint32_t count = 0;
        vkEnumerateDeviceExtensionProperties(device, nullptr, &count, nullptr);
        std::vector<VkExtensionProperties> found(count);
        vkEnumerateDeviceExtensionProperties(device, nullptr, &count, found.data());
        const auto has = [&](const char* name) {
            for (const auto& extension : found)
                if (std::strcmp(extension.extensionName, name) == 0) return true;
            return false;
        };
        const auto use = [&](const char* name, void* features) {
            if (!has(name)) return;
            extensions.push_back(name);
            append(features);
        };
        core.pNext = nullptr;
        append(&v11);
        append(&v12);
        append(&v13);
        use(VK_KHR_PIPELINE_EXECUTABLE_PROPERTIES_EXTENSION_NAME, &executable);
        use(VK_EXT_ROBUSTNESS_2_EXTENSION_NAME, &robustness2);
        use(VK_KHR_SHADER_FLOAT_CONTROLS_2_EXTENSION_NAME, &float_controls2);
        vkGetPhysicalDeviceFeatures2(device, &core);
        // The live renderer does not ask for these two robustness features.
        robustness2.robustImageAccess2 = VK_FALSE;
        robustness2.nullDescriptor = VK_FALSE;
        return executable.pipelineExecutableInfo == VK_TRUE;
    }
};

class Compiler {
public:
    bool open(int wanted_device);
    std::string answer(const Job& job);

private:
    VkInstance instance_ = VK_NULL_HANDLE;
    VkPhysicalDevice physical_ = VK_NULL_HANDLE;
    VkDevice device_ = VK_NULL_HANDLE;
    VkQueue queue_ = VK_NULL_HANDLE;
    Features features_;
    PFN_vkGetPipelineExecutablePropertiesKHR get_properties_ = nullptr;
    PFN_vkGetPipelineExecutableStatisticsKHR get_statistics_ = nullptr;

    bool choose_device(int wanted_device);
    bool make_device();
    bool load_module(const std::string& path, VkShaderModule& module, std::string& why) const;
    VkResult make_layout(const Job& job, std::vector<VkDescriptorSetLayout>& sets,
                         VkPipelineLayout& layout) const;
    VkResult make_compute(const Job& job, VkShaderModule module, VkPipelineLayout layout,
                          VkPipeline& pipeline) const;
    VkResult make_graphics(const Job& job, VkShaderModule vertex, VkShaderModule fragment,
                           VkPipelineLayout layout, VkPipeline& pipeline) const;
    std::string statistics(VkPipeline pipeline, VkShaderStageFlags stage) const;
};

bool Compiler::choose_device(int wanted_device) {
    uint32_t count = 0;
    vkEnumeratePhysicalDevices(instance_, &count, nullptr);
    std::vector<VkPhysicalDevice> devices(count);
    vkEnumeratePhysicalDevices(instance_, &count, devices.data());
    for (uint32_t i = 0; i < count; ++i) {
        VkPhysicalDeviceProperties properties{};
        vkGetPhysicalDeviceProperties(devices[i], &properties);
        // A software rasteriser has no instruction count of interest, so it must be asked for.
        const bool software = properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU;
        if (wanted_device >= 0 ? static_cast<uint32_t>(wanted_device) != i : software) continue;
        features_ = {};
        if (properties.apiVersion < kApiVersion || !features_.query(devices[i])) continue;
        physical_ = devices[i];
        return true;
    }
    return false;
}

bool Compiler::make_device() {
    uint32_t count = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(physical_, &count, nullptr);
    std::vector<VkQueueFamilyProperties> families(count);
    vkGetPhysicalDeviceQueueFamilyProperties(physical_, &count, families.data());
    uint32_t family = 0;
    while (family < count && !(families[family].queueFlags & VK_QUEUE_GRAPHICS_BIT)) ++family;
    if (family == count) return false;
    const float priority = 1.0f;
    VkDeviceQueueCreateInfo queue{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    queue.queueFamilyIndex = family;
    queue.queueCount = 1;
    queue.pQueuePriorities = &priority;
    VkDeviceCreateInfo info{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    info.pNext = &features_.core;
    info.queueCreateInfoCount = 1;
    info.pQueueCreateInfos = &queue;
    info.enabledExtensionCount = static_cast<uint32_t>(features_.extensions.size());
    info.ppEnabledExtensionNames = features_.extensions.data();
    if (vkCreateDevice(physical_, &info, nullptr, &device_) != VK_SUCCESS) return false;
    get_properties_ = reinterpret_cast<PFN_vkGetPipelineExecutablePropertiesKHR>(
        vkGetDeviceProcAddr(device_, "vkGetPipelineExecutablePropertiesKHR"));
    get_statistics_ = reinterpret_cast<PFN_vkGetPipelineExecutableStatisticsKHR>(
        vkGetDeviceProcAddr(device_, "vkGetPipelineExecutableStatisticsKHR"));
    return get_properties_ && get_statistics_;
}

bool Compiler::open(int wanted_device) {
    VkApplicationInfo application{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    application.apiVersion = kApiVersion;
    VkInstanceCreateInfo info{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    info.pApplicationInfo = &application;
    if (vkCreateInstance(&info, nullptr, &instance_) != VK_SUCCESS) return false;
    if (!choose_device(wanted_device) || !make_device()) return false;
    VkPhysicalDeviceDriverProperties driver;
    std::memset(&driver, 0, sizeof driver);   // VkDriverId has no zero value to initialise with
    driver.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES;
    VkPhysicalDeviceProperties2 properties{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &driver};
    vkGetPhysicalDeviceProperties2(physical_, &properties);
    std::printf("{\"device\":%s,\"driver\":%s,\"version\":%s}\n",
                quoted(properties.properties.deviceName).c_str(), quoted(driver.driverName).c_str(),
                quoted(driver.driverInfo).c_str());
    std::fflush(stdout);
    return true;
}

bool Compiler::load_module(const std::string& path, VkShaderModule& module,
                           std::string& why) const {
    std::ifstream file(path, std::ios::binary);
    const std::string bytes{std::istreambuf_iterator<char>(file), {}};
    if (bytes.empty() || bytes.size() % sizeof(uint32_t) != 0) {
        why = "cannot read " + path;
        return false;
    }
    std::vector<uint32_t> words(bytes.size() / sizeof(uint32_t));
    std::memcpy(words.data(), bytes.data(), bytes.size());
    VkShaderModuleCreateInfo info{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    info.codeSize = bytes.size();
    info.pCode = words.data();
    const VkResult result = vkCreateShaderModule(device_, &info, nullptr, &module);
    if (result != VK_SUCCESS) why = "vkCreateShaderModule result " + std::to_string(result);
    return result == VK_SUCCESS;
}

VkResult Compiler::make_layout(const Job& job, std::vector<VkDescriptorSetLayout>& sets,
                               VkPipelineLayout& layout) const {
    std::vector<std::vector<VkDescriptorSetLayoutBinding>> bindings;
    if (const auto it = job.find("desc"); it != job.end()) {
        for (const auto& entry : split(it->second, ',')) {
            const auto part = split(entry, ':');
            if (part.size() != 4) return VK_ERROR_UNKNOWN;
            const uint32_t set = number(part[0]);
            if (bindings.size() <= set) bindings.resize(set + 1);
            bindings[set].push_back({number(part[1]),
                                     static_cast<VkDescriptorType>(number(part[2])),
                                     number(part[3]), VK_SHADER_STAGE_ALL, nullptr});
        }
    }
    for (const auto& set : bindings) {
        VkDescriptorSetLayoutCreateInfo info{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        info.bindingCount = static_cast<uint32_t>(set.size());
        info.pBindings = set.data();
        VkDescriptorSetLayout made = VK_NULL_HANDLE;
        const VkResult result = vkCreateDescriptorSetLayout(device_, &info, nullptr, &made);
        if (result != VK_SUCCESS) return result;
        sets.push_back(made);
    }
    const auto push = job.find("push");
    const VkPushConstantRange range{VK_SHADER_STAGE_ALL, 0,
                                    push == job.end() ? 0 : number(push->second)};
    VkPipelineLayoutCreateInfo info{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    info.setLayoutCount = static_cast<uint32_t>(sets.size());
    info.pSetLayouts = sets.data();
    info.pushConstantRangeCount = range.size ? 1 : 0;
    info.pPushConstantRanges = &range;
    return vkCreatePipelineLayout(device_, &info, nullptr, &layout);
}

VkResult Compiler::make_compute(const Job& job, VkShaderModule module, VkPipelineLayout layout,
                                VkPipeline& pipeline) const {
    VkPipelineShaderStageRequiredSubgroupSizeCreateInfo size{
        VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO};
    VkComputePipelineCreateInfo info;
    std::memset(&info, 0, sizeof info);
    info.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    info.flags = VK_PIPELINE_CREATE_CAPTURE_STATISTICS_BIT_KHR;
    info.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    info.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    info.stage.module = module;
    info.stage.pName = "main";
    if (const auto it = job.find("subgroup"); it != job.end()) {
        size.requiredSubgroupSize = number(it->second);
        info.stage.pNext = &size;
        info.stage.flags = VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT;
    }
    info.layout = layout;
    return vkCreateComputePipelines(device_, VK_NULL_HANDLE, 1, &info, nullptr, &pipeline);
}

VkFormat wide_format(const std::string& kind) {
    if (kind == "int") return VK_FORMAT_R32G32B32A32_SINT;
    return kind == "uint" ? VK_FORMAT_R32G32B32A32_UINT : VK_FORMAT_R32G32B32A32_SFLOAT;
}

// The state that a graphics pipeline takes from the job: vertex attributes and attachments.
struct GraphicsShape {
    std::vector<VkVertexInputBindingDescription> bindings;
    std::vector<VkVertexInputAttributeDescription> attributes;
    std::vector<VkFormat> colors;
    std::vector<VkPipelineColorBlendAttachmentState> blends;
    bool depth = false;

    explicit GraphicsShape(const Job& job) : depth(job.count("depth") != 0) {
        if (const auto it = job.find("attrs"); it != job.end()) {
            for (const auto& kind : split(it->second, ',')) {
                const auto at = static_cast<uint32_t>(attributes.size());
                bindings.push_back({at, 16, VK_VERTEX_INPUT_RATE_VERTEX});
                attributes.push_back({at, at, wide_format(kind), 0});
            }
        }
        if (const auto it = job.find("colors"); it != job.end()) {
            for (const auto& entry : split(it->second, ',')) {
                const auto part = split(entry, ':');
                const uint32_t location = number(part[0]);
                if (colors.size() <= location) colors.resize(location + 1, VK_FORMAT_UNDEFINED);
                colors[location] = wide_format(part.back());
            }
        }
        VkPipelineColorBlendAttachmentState blend{};
        blend.colorWriteMask = 0xf;
        blends.assign(colors.size(), blend);
    }
};

VkResult Compiler::make_graphics(const Job& job, VkShaderModule vertex, VkShaderModule fragment,
                                 VkPipelineLayout layout, VkPipeline& pipeline) const {
    const GraphicsShape shape(job);
    VkPipelineShaderStageCreateInfo stages[2]{
        {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0,
         VK_SHADER_STAGE_VERTEX_BIT, vertex, "main", nullptr},
        {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0,
         VK_SHADER_STAGE_FRAGMENT_BIT, fragment, "main", nullptr}};
    VkPipelineVertexInputStateCreateInfo input{
        VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
    input.vertexBindingDescriptionCount = static_cast<uint32_t>(shape.bindings.size());
    input.pVertexBindingDescriptions = shape.bindings.data();
    input.vertexAttributeDescriptionCount = static_cast<uint32_t>(shape.attributes.size());
    input.pVertexAttributeDescriptions = shape.attributes.data();
    VkPipelineInputAssemblyStateCreateInfo assembly{
        VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
    assembly.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    const VkViewport viewport{0, 0, 64, 64, 0, 1};
    const VkRect2D scissor{{0, 0}, {64, 64}};
    const VkPipelineViewportStateCreateInfo view{
        VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
        nullptr,
        0,
        1,
        &viewport,
        1,
        &scissor};
    VkPipelineRasterizationStateCreateInfo raster{
        VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
    raster.lineWidth = 1.0f;
    VkPipelineMultisampleStateCreateInfo samples;
    std::memset(&samples, 0, sizeof samples);
    samples.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
    samples.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
    VkPipelineDepthStencilStateCreateInfo depth{
        VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
    depth.depthTestEnable = depth.depthWriteEnable = shape.depth ? VK_TRUE : VK_FALSE;
    depth.depthCompareOp = VK_COMPARE_OP_LESS;
    VkPipelineColorBlendStateCreateInfo blend{
        VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
    blend.attachmentCount = static_cast<uint32_t>(shape.blends.size());
    blend.pAttachments = shape.blends.data();
    VkPipelineRenderingCreateInfo rendering{VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO};
    rendering.colorAttachmentCount = static_cast<uint32_t>(shape.colors.size());
    rendering.pColorAttachmentFormats = shape.colors.data();
    rendering.depthAttachmentFormat = shape.depth ? VK_FORMAT_D32_SFLOAT : VK_FORMAT_UNDEFINED;
    VkGraphicsPipelineCreateInfo info{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, &rendering};
    info.flags = VK_PIPELINE_CREATE_CAPTURE_STATISTICS_BIT_KHR;
    info.stageCount = 2;
    info.pStages = stages;
    info.pVertexInputState = &input;
    info.pInputAssemblyState = &assembly;
    info.pViewportState = &view;
    info.pRasterizationState = &raster;
    info.pMultisampleState = &samples;
    info.pDepthStencilState = &depth;
    info.pColorBlendState = &blend;
    info.layout = layout;
    return vkCreateGraphicsPipelines(device_, VK_NULL_HANDLE, 1, &info, nullptr, &pipeline);
}

std::string statistic_value(const VkPipelineExecutableStatisticKHR& statistic) {
    char text[64];
    switch (statistic.format) {
        case VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_BOOL32_KHR:
            return statistic.value.b32 ? "1" : "0";
        case VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_INT64_KHR:
            std::snprintf(text, sizeof text, "%" PRId64, statistic.value.i64);
            return text;
        case VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_UINT64_KHR:
            std::snprintf(text, sizeof text, "%" PRIu64, statistic.value.u64);
            return text;
        default: std::snprintf(text, sizeof text, "%.9g", statistic.value.f64); return text;
    }
}

// One JSON array element per machine program that holds the measured stage.
std::string Compiler::statistics(VkPipeline pipeline, VkShaderStageFlags stage) const {
    VkPipelineInfoKHR info{VK_STRUCTURE_TYPE_PIPELINE_INFO_KHR, nullptr, pipeline};
    uint32_t count = 0;
    get_properties_(device_, &info, &count, nullptr);
    std::vector<VkPipelineExecutablePropertiesKHR> executables(
        count, {VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_PROPERTIES_KHR});
    get_properties_(device_, &info, &count, executables.data());
    std::string out;
    for (uint32_t i = 0; i < count; ++i) {
        if (!(executables[i].stages & stage)) continue;
        VkPipelineExecutableInfoKHR which{VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_INFO_KHR, nullptr,
                                          pipeline, i};
        uint32_t values = 0;
        get_statistics_(device_, &which, &values, nullptr);
        std::vector<VkPipelineExecutableStatisticKHR> stats(
            values, {VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_STATISTIC_KHR});
        get_statistics_(device_, &which, &values, stats.data());
        out += out.empty() ? "" : ",";
        out += "{\"name\":" + quoted(executables[i].name) +
               ",\"subgroup\":" + std::to_string(executables[i].subgroupSize) + ",\"stats\":{";
        for (uint32_t s = 0; s < values; ++s)
            out += (s ? "," : "") + quoted(stats[s].name) + ":" + statistic_value(stats[s]);
        out += "}}";
    }
    return out;
}

std::string refusal(const std::string& why) {
    return "\"ok\":false,\"why\":" + quoted(why.c_str());
}

std::string Compiler::answer(const Job& job) {
    const bool compute = job.count("compute") != 0;
    const auto field = [&](const char* name) {
        const auto it = job.find(name);
        return it == job.end() ? std::string{} : it->second;
    };
    VkShaderModule modules[2]{};
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VkPipeline pipeline = VK_NULL_HANDLE;
    std::vector<VkDescriptorSetLayout> sets;
    std::string why;
    VkResult result = VK_SUCCESS;
    if (load_module(field(compute ? "compute" : "vertex"), modules[0], why) &&
        (compute || load_module(field("fragment"), modules[1], why))) {
        result = make_layout(job, sets, layout);
        if (result != VK_SUCCESS) {
            why = "the pipeline layout was refused, result " + std::to_string(result);
        } else {
            result = compute ? make_compute(job, modules[0], layout, pipeline)
                             : make_graphics(job, modules[0], modules[1], layout, pipeline);
            if (result != VK_SUCCESS)
                why = "the pipeline was refused, result " + std::to_string(result);
        }
    }
    std::string out;
    if (why.empty()) {
        VkShaderStageFlags stage = VK_SHADER_STAGE_COMPUTE_BIT;
        if (!compute)
            stage = field("measure") == "vertex" ? VK_SHADER_STAGE_VERTEX_BIT
                                                 : VK_SHADER_STAGE_FRAGMENT_BIT;
        const std::string found = statistics(pipeline, stage);
        out = found.empty() ? refusal("the driver reported no executable for this stage")
                            : "\"ok\":true,\"executables\":[" + found + "]";
    } else {
        out = refusal(why);
    }
    vkDestroyPipeline(device_, pipeline, nullptr);
    vkDestroyPipelineLayout(device_, layout, nullptr);
    for (VkDescriptorSetLayout set : sets) vkDestroyDescriptorSetLayout(device_, set, nullptr);
    for (VkShaderModule module : modules) vkDestroyShaderModule(device_, module, nullptr);
    return "{\"job\":" + field("job") + "," + out + "}";
}

}   // namespace

int main(int argc, char** argv) {
    int wanted = -1;
    if (argc > 1) {
        const char* end = argv[1] + std::strlen(argv[1]);
        if (std::from_chars(argv[1], end, wanted).ptr != end) {
            std::fprintf(stderr, "driver_compile: '%s' is not a device number\n", argv[1]);
            return kExitNoDevice;
        }
    }
    Compiler compiler;
    if (!compiler.open(wanted)) {
        std::fprintf(stderr, "driver_compile: no Vulkan 1.3 device reports pipeline executable "
                             "statistics\n");
        return kExitNoDevice;
    }
    for (std::string line; std::getline(std::cin, line);) {
        Job job;
        for (const auto& part : split(line, '\t'))
            if (const auto at = part.find('='); at != std::string::npos)
                job[part.substr(0, at)] = part.substr(at + 1);
        std::printf("%s\n", compiler.answer(job).c_str());
        std::fflush(stdout);
    }
    return 0;
}
