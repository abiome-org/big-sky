#pragma once

#include "sierra/geometry.hpp"
#include "sierra/rng.hpp"
#include "sierra/smoke.hpp"

#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <string_view>
#include <unordered_map>

namespace sierra {

struct AtmosphereSpec;
struct CompiledTile;
struct EventVolumes;
class KnowledgeLibrary;

inline constexpr uint32_t kPluginApiVersion = 2;

// Physical and environmental state conditioning an asset at generation time.
struct EnvState {
    float age = 0.65f;           // 0 = young/new .. 1 = mature/old
    float moisture = 0.25f;      // 0 = arid .. 1 = wet/saturated
    float weathering = 0.55f;    // 0 = pristine .. 1 = heavily weathered
    float burn_severity = 0.0f;  // 0 = unburned .. 1 = severely charred
    float wind_damage = 0.0f;    // 0 = intact .. 1 = broken/windthrown
    float snow_load = 0.0f;      // 0 = bare .. 1 = heavy snow
    float season = 0.55f;        // 0 = winter, 0.25 = spring, 0.5 = summer, 0.75 = autumn
};

struct AssetParams {
    std::unordered_map<std::string, float> scalars;
    std::unordered_map<std::string, std::string> strings;

    float get_float(const std::string& key, float fallback) const {
        auto it = scalars.find(key);
        return it != scalars.end() ? it->second : fallback;
    }
    std::string get_string(const std::string& key, const std::string& fallback = "") const {
        auto it = strings.find(key);
        return it != strings.end() ? it->second : fallback;
    }
};

struct AssetPluginInfo {
    uint32_t api_version;
    const char* name;
    const char* category;
    const char* description;
};

using GetAssetInfoFn = AssetPluginInfo (*)();
using GenerateAssetFn = bool (*)(uint64_t seed_u64,
                                 const AssetParams* params,
                                 const EnvState* env,
                                 AssetGeometry* out_asset);

class LoadedAssetPlugin {
public:
    LoadedAssetPlugin() = default;
    ~LoadedAssetPlugin();

    LoadedAssetPlugin(const LoadedAssetPlugin&) = delete;
    LoadedAssetPlugin& operator=(const LoadedAssetPlugin&) = delete;
    LoadedAssetPlugin(LoadedAssetPlugin&& other) noexcept;
    LoadedAssetPlugin& operator=(LoadedAssetPlugin&& other) noexcept;

    static LoadedAssetPlugin load(const std::string& so_path, std::string* err_out = nullptr);

    bool valid() const { return handle_ != nullptr && generate_fn_ != nullptr; }
    AssetPluginInfo info() const;
    bool generate(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) const;

private:
    void* handle_ = nullptr;
    GetAssetInfoFn info_fn_ = nullptr;
    GenerateAssetFn generate_fn_ = nullptr;
};

// --- Standard runtime extension plugin C-ABI (clouds, smoke, tile hazards) ---
struct PluginInfo {
    uint32_t api_version;
    const char* name;
    const char* category;
    const char* description;
};

struct PluginVTable {
    // Volumetric cloud hooks (optional)
    void* (*create_clouds)(const AtmosphereSpec* atmo, Vec3d anchor, Vec3 sun, Vec3 sun_rgb, float sun_nir,
                           Vec3 sky_rgb, float sky_nir) = nullptr;
    void (*destroy_clouds)(void* handle) = nullptr;
    void (*cloud_direct)(void* handle, Vec3 pos, Vec3 dir, float* out_tr) = nullptr;
    void (*cloud_volume)(void* handle, Vec3 pos, Vec3 dir, float distance, Rng* rng,
                         Vec3* io_rgb, float* io_nir, Vec3* io_tr_rgb, float* io_tr_nir) = nullptr;
    void (*cloud_guide)(void* handle, Vec3 pos, Vec3 dir, float distance,
                        Vec3* out_albedo, Vec3* out_normal, float* out_opacity) = nullptr;

    // Simulated smoke and flames (optional). Throws if no device can run it.
    bool (*smoke_available)() = nullptr;
    std::unique_ptr<SmokePlume> (*create_smoke)(const SmokeSite& site, const SmokeSpec& spec) = nullptr;

    // Unified tile hazard runner (wildfire / flood / storm) (optional)
    bool (*run_tile_event)(CompiledTile* tile, const KnowledgeLibrary* knowledge,
                           const char* kind, const char* config_json, const float* time_override,
                           std::string* summary_out) = nullptr;
};

using GetPluginInfoFn = PluginInfo (*)();
using GetPluginVTableFn = const PluginVTable* (*)();

class LoadedPlugin {
public:
    LoadedPlugin() = default;
    ~LoadedPlugin();

    LoadedPlugin(const LoadedPlugin&) = delete;
    LoadedPlugin& operator=(const LoadedPlugin&) = delete;
    LoadedPlugin(LoadedPlugin&& other) noexcept;
    LoadedPlugin& operator=(LoadedPlugin&& other) noexcept;

    static LoadedPlugin load(const std::string& so_path, std::string* err_out = nullptr);

    bool valid() const { return handle_ != nullptr && vtable_ != nullptr; }
    PluginInfo info() const;
    const PluginVTable* vtable() const { return vtable_; }

private:
    void* handle_ = nullptr;
    GetPluginInfoFn info_fn_ = nullptr;
    const PluginVTable* vtable_ = nullptr;
};

// Plugin discovery and process-wide active plugin hooks.
std::filesystem::path find_plugin(std::string_view name = "science");
bool load_plugin(const std::filesystem::path& path, std::string* err_out = nullptr);
bool ensure_plugin(std::string_view name = "science");
const PluginVTable* active_plugin();
void clear_plugins();

} // namespace sierra

// Export macro for standalone .so asset generator plugins. A tile runs GENERATE_FUNC on several threads at once, also for
// models of one plugin, so it must not write to globals or statics.
#define SIERRA_DEFINE_ASSET(NAME_STR, CAT_STR, DESC_STR, GENERATE_FUNC)                     \
    extern "C" __attribute__((visibility("default")))                                       \
    sierra::AssetPluginInfo sierra_get_asset_info() {                                       \
        return sierra::AssetPluginInfo{sierra::kPluginApiVersion, NAME_STR, CAT_STR, DESC_STR}; \
    }                                                                                       \
    extern "C" __attribute__((visibility("default")))                                       \
    bool sierra_generate_asset(uint64_t seed_u64,                                           \
                               const sierra::AssetParams* params,                           \
                               const sierra::EnvState* env,                                 \
                               sierra::AssetGeometry* out_asset) {                          \
        if (!out_asset) return false;                                                       \
        sierra::AssetParams default_params;                                                 \
        sierra::EnvState default_env;                                                       \
        return GENERATE_FUNC(sierra::Seed::from_u64(seed_u64),                              \
                             params ? *params : default_params,                             \
                             env ? *env : default_env,                                      \
                             *out_asset);                                                   \
    }

// Export macro for standard runtime extension plugins (e.g. science.so).
#define SIERRA_DEFINE_PLUGIN(NAME_STR, CAT_STR, DESC_STR, VTABLE_FUNC)                      \
    extern "C" __attribute__((visibility("default")))                                       \
    sierra::PluginInfo sierra_get_plugin_info() {                                           \
        return sierra::PluginInfo{sierra::kPluginApiVersion, NAME_STR, CAT_STR, DESC_STR};  \
    }                                                                                       \
    extern "C" __attribute__((visibility("default")))                                       \
    const sierra::PluginVTable* sierra_get_plugin_vtable() {                                \
        return VTABLE_FUNC();                                                               \
    }
