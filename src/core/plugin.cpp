#include "sierra/plugin.hpp"
#include "bake_watch.hpp"

#include <cstdlib>
#include <dlfcn.h>
#include <mutex>
#include <vector>

namespace sierra {
namespace fs = std::filesystem;

LoadedAssetPlugin::~LoadedAssetPlugin() {
    if (handle_) dlclose(handle_);
}

LoadedAssetPlugin::LoadedAssetPlugin(LoadedAssetPlugin&& other) noexcept
    : handle_(other.handle_), info_fn_(other.info_fn_), generate_fn_(other.generate_fn_) {
    other.handle_ = nullptr;
    other.info_fn_ = nullptr;
    other.generate_fn_ = nullptr;
}

LoadedAssetPlugin& LoadedAssetPlugin::operator=(LoadedAssetPlugin&& other) noexcept {
    if (this != &other) {
        if (handle_) dlclose(handle_);
        handle_ = other.handle_;
        info_fn_ = other.info_fn_;
        generate_fn_ = other.generate_fn_;
        other.handle_ = nullptr;
        other.info_fn_ = nullptr;
        other.generate_fn_ = nullptr;
    }
    return *this;
}

LoadedAssetPlugin LoadedAssetPlugin::load(const std::string& so_path, std::string* err_out) {
    LoadedAssetPlugin p;
    p.handle_ = dlopen(so_path.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (!p.handle_) {
        if (err_out) {
            const char* error = dlerror();
            *err_out = error ? error : "dlopen failed";
        }
        return p;
    }
    p.info_fn_ = reinterpret_cast<GetAssetInfoFn>(dlsym(p.handle_, "sierra_get_asset_info"));
    p.generate_fn_ = reinterpret_cast<GenerateAssetFn>(dlsym(p.handle_, "sierra_generate_asset"));
    if (!p.info_fn_ || !p.generate_fn_) {
        if (err_out) *err_out = "Missing sierra_get_asset_info or sierra_generate_asset symbol";
        dlclose(p.handle_);
        p.handle_ = nullptr;
        p.info_fn_ = nullptr;
        p.generate_fn_ = nullptr;
    }
    return p;
}

AssetPluginInfo LoadedAssetPlugin::info() const {
    return info_fn_ ? info_fn_() : AssetPluginInfo{0, "", "", ""};
}

bool LoadedAssetPlugin::generate(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) const {
    if (!generate_fn_) return false;
    geom_ops::BakeWatch watch;
    bool ok = generate_fn_(seed.value, &params, &env, &out);
    if (ok && watch.geometry && watch.geometry != geom_ops::geometry_hash(out))
        throw std::runtime_error(std::string("Asset ") + info().name +
                                 " changes its geometry after populate_surface_attrs; it needs bake_surface_attrs");
    return ok;
}

// --- Standard runtime extension plugins ---
LoadedPlugin::~LoadedPlugin() {
    if (handle_) dlclose(handle_);
}

LoadedPlugin::LoadedPlugin(LoadedPlugin&& other) noexcept
    : handle_(other.handle_), info_fn_(other.info_fn_), vtable_(other.vtable_) {
    other.handle_ = nullptr;
    other.info_fn_ = nullptr;
    other.vtable_ = nullptr;
}

LoadedPlugin& LoadedPlugin::operator=(LoadedPlugin&& other) noexcept {
    if (this != &other) {
        if (handle_) dlclose(handle_);
        handle_ = other.handle_;
        info_fn_ = other.info_fn_;
        vtable_ = other.vtable_;
        other.handle_ = nullptr;
        other.info_fn_ = nullptr;
        other.vtable_ = nullptr;
    }
    return *this;
}

LoadedPlugin LoadedPlugin::load(const std::string& so_path, std::string* err_out) {
    LoadedPlugin p;
    p.handle_ = dlopen(so_path.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (!p.handle_) {
        if (err_out) {
            const char* error = dlerror();
            *err_out = error ? error : "dlopen failed";
        }
        return p;
    }
    p.info_fn_ = reinterpret_cast<GetPluginInfoFn>(dlsym(p.handle_, "sierra_get_plugin_info"));
    auto vtable_fn = reinterpret_cast<GetPluginVTableFn>(dlsym(p.handle_, "sierra_get_plugin_vtable"));
    if (!p.info_fn_ || !vtable_fn) {
        if (err_out) *err_out = "Missing sierra_get_plugin_info or sierra_get_plugin_vtable symbol";
        dlclose(p.handle_);
        p.handle_ = nullptr;
        p.info_fn_ = nullptr;
        return p;
    }
    if (p.info_fn_().api_version != kPluginApiVersion) {
        if (err_out) *err_out = "Plugin API version mismatch";
        dlclose(p.handle_);
        p.handle_ = nullptr;
        p.info_fn_ = nullptr;
        return p;
    }
    p.vtable_ = vtable_fn();
    if (!p.vtable_) {
        if (err_out) *err_out = "Plugin returned null vtable";
        dlclose(p.handle_);
        p.handle_ = nullptr;
        p.info_fn_ = nullptr;
    }
    return p;
}

PluginInfo LoadedPlugin::info() const {
    return info_fn_ ? info_fn_() : PluginInfo{0, "", "", ""};
}

namespace {
struct Registry {
    std::mutex mu;
    std::vector<LoadedPlugin> plugins;
    PluginVTable merged{};
    bool has_any = false;
    bool auto_tried = false;

    void rebuild() {
        merged = {};
        has_any = !plugins.empty();
        for (const auto& p : plugins) {
            const auto* v = p.vtable();
            if (!v) continue;
            if (v->create_clouds) merged.create_clouds = v->create_clouds;
            if (v->destroy_clouds) merged.destroy_clouds = v->destroy_clouds;
            if (v->cloud_direct) merged.cloud_direct = v->cloud_direct;
            if (v->cloud_volume) merged.cloud_volume = v->cloud_volume;
            if (v->cloud_guide) merged.cloud_guide = v->cloud_guide;
            if (v->smoke_available) merged.smoke_available = v->smoke_available;
            if (v->create_smoke) merged.create_smoke = v->create_smoke;
            if (v->run_tile_event) merged.run_tile_event = v->run_tile_event;
        }
    }
};

Registry& registry() {
    static Registry r;
    return r;
}

bool plugins_disabled() {
    if (const char* v = std::getenv("SIERRA_NO_PLUGINS")) {
        std::string_view s(v);
        return s == "1" || s == "true" || s == "TRUE";
    }
    return false;
}
} // namespace

fs::path find_plugin(std::string_view name) {
    std::string file = std::string(name);
    if (!file.ends_with(".so")) file += ".so";
    std::vector<fs::path> dirs;
    if (const char* env = std::getenv("SIERRA_PLUGIN_DIR"); env && *env)
        dirs.emplace_back(env);
    if (const char* prefix = std::getenv("SIERRA_PREFIX"); prefix && *prefix) {
        dirs.emplace_back(fs::path(prefix) / "lib/sierra/plugins");
        dirs.emplace_back(fs::path(prefix) / "plugins");
    }
    std::error_code ec;
    auto exe = fs::read_symlink("/proc/self/exe", ec);
    if (!ec) {
        auto dir = exe.parent_path();
        dirs.push_back(dir / "plugins");
        dirs.push_back(dir.parent_path() / "lib/sierra/plugins");
        dirs.push_back(dir.parent_path() / "plugins");
    }
    dirs.push_back(fs::current_path() / "build/plugins");
    dirs.push_back(fs::current_path() / "plugins");
    for (const auto& d : dirs) {
        auto candidate = d / file;
        if (fs::is_regular_file(candidate, ec)) return candidate;
    }
    return {};
}

bool load_plugin(const fs::path& path, std::string* err_out) {
    auto loaded = LoadedPlugin::load(path.string(), err_out);
    if (!loaded.valid()) return false;
    auto& r = registry();
    std::lock_guard lock(r.mu);
    r.plugins.push_back(std::move(loaded));
    r.rebuild();
    return true;
}

bool ensure_plugin(std::string_view name) {
    if (plugins_disabled()) return false;
    auto& r = registry();
    std::lock_guard lock(r.mu);
    if (r.has_any) return true;
    if (r.auto_tried) return false;
    r.auto_tried = true;
    auto path = find_plugin(name);
    if (path.empty()) return false;
    auto loaded = LoadedPlugin::load(path.string());
    if (!loaded.valid()) return false;
    r.plugins.push_back(std::move(loaded));
    r.rebuild();
    return true;
}

const PluginVTable* active_plugin() {
    auto& r = registry();
    std::lock_guard lock(r.mu);
    return r.has_any ? &r.merged : nullptr;
}

void clear_plugins() {
    auto& r = registry();
    std::lock_guard lock(r.mu);
    r.plugins.clear();
    r.merged = {};
    r.has_any = false;
    r.auto_tried = false;
}

} // namespace sierra
