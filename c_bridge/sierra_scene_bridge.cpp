#include "sierra_scene_bridge.h"

#include "sierra/geom_ops.hpp"
#include "sierra/geometry.hpp"
#include "sierra/knowledge.hpp"
#include "sierra/material.hpp"
#include "sierra/math.hpp"
#include "sierra/plugin.hpp"
#include "sierra/renderer.hpp"
#include "sierra/rng.hpp"
#include "sierra/world.hpp"

#include <algorithm>
#include <atomic>
#include <bit>
#include <cctype>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <dlfcn.h>
#include <exception>
#include <filesystem>
#include <iterator>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

/* ==========================================================================
 * Compile-Time ABI Verification
 * ========================================================================== */
static_assert(sizeof(BsSierraMaterial) == BS_SIERRA_MATERIAL_BYTES,
              "BsSierraMaterial must be exactly 192 bytes");
static_assert(offsetof(BsSierraMaterial, id) == 0, "id offset");
static_assert(offsetof(BsSierraMaterial, mat_class) == 4, "mat_class offset");
static_assert(offsetof(BsSierraMaterial, micro_detail) == 8, "micro_detail offset");
static_assert(offsetof(BsSierraMaterial, flags) == 12, "flags offset");
static_assert(offsetof(BsSierraMaterial, reflectance) == 16, "reflectance offset");
static_assert(offsetof(BsSierraMaterial, transmittance) == 64, "transmittance offset");
static_assert(offsetof(BsSierraMaterial, roughness) == 112, "roughness offset");
static_assert(offsetof(BsSierraMaterial, weathering_tint) == 144, "weathering_tint offset");
static_assert(offsetof(BsSierraMaterial, moisture_darkening) == 156, "moisture_darkening offset");
static_assert(offsetof(BsSierraMaterial, tex_idx) == 184, "tex_idx offset");
static_assert(offsetof(BsSierraMaterial, pad) == 188, "pad offset");

static_assert(sizeof(sierra::Vec2) == 2 * sizeof(float), "Vec2 tightly packed");
static_assert(sizeof(sierra::Vec3) == 3 * sizeof(float), "Vec3 tightly packed");
static_assert(sizeof(sierra::Vec4) == 4 * sizeof(float), "Vec4 tightly packed");
static_assert(sizeof(sierra::SurfaceAttrs) == 8 * sizeof(float), "SurfaceAttrs tightly packed");
static_assert(offsetof(sierra::SurfaceAttrs, curvature) == 0, "SurfaceAttrs curvature offset");
static_assert(offsetof(sierra::SurfaceAttrs, wear) == 7 * sizeof(float), "SurfaceAttrs wear offset");

namespace {

namespace fs = std::filesystem;
using namespace sierra;

thread_local std::string g_last_error;

void clear_error() {
    g_last_error.clear();
}

void set_error(std::string msg) {
    g_last_error = std::move(msg);
}

/* --------------------------------------------------------------------------
 * Path Discovery & Thread-Safe Asset Plugin Cache
 * -------------------------------------------------------------------------- */
fs::path bridge_library_dir() {
    Dl_info info{};
    std::error_code ec;
    if (dladdr(reinterpret_cast<const void*>(&bs_scene_load_asset), &info) && info.dli_fname) {
        auto p = fs::weakly_canonical(info.dli_fname, ec);
        if (!ec) return p.parent_path();
    }
    return {};
}

bool dir_has_so_files(const fs::path& dir) {
    std::error_code ec;
    if (!fs::is_directory(dir, ec)) return false;
    for (const auto& entry : fs::directory_iterator(dir, ec)) {
        if (ec) break;
        if (entry.is_regular_file(ec) && entry.path().extension() == ".so") return true;
    }
    return false;
}

fs::path resolve_assets_dir() {
    std::error_code ec;
    std::vector<fs::path> candidates;
    if (const char* env = std::getenv("BIGSKY_ASSETS_DIR"); env && *env) {
        candidates.emplace_back(env);
    }
    if (const char* env_build = std::getenv("BIGSKY_BUILD_DIR"); env_build && *env_build) {
        candidates.emplace_back(fs::path(env_build) / "assets");
    }
    candidates.push_back(fs::current_path(ec) / "build/assets");
    if (auto lib_dir = bridge_library_dir(); !lib_dir.empty()) {
        candidates.push_back(lib_dir / "assets");
    }
    candidates.push_back(fs::current_path(ec) / "assets");

    for (const auto& c : candidates) {
        if (dir_has_so_files(c)) return fs::weakly_canonical(c, ec);
    }
    for (const auto& c : candidates) {
        if (fs::is_directory(c, ec)) return fs::weakly_canonical(c, ec);
    }
    return {};
}

fs::path resolve_so_path(const char* so_path) {
    if (!so_path || so_path[0] == '\0') return {};
    std::error_code ec;
    fs::path p(so_path);
    if (fs::is_regular_file(p, ec)) {
        return fs::weakly_canonical(p, ec);
    }
    if (!p.has_parent_path()) {
        std::string filename = p.string();
        if (!filename.ends_with(".so")) filename += ".so";
        if (fs::path dir = resolve_assets_dir(); !dir.empty()) {
            fs::path candidate = dir / filename;
            if (fs::is_regular_file(candidate, ec)) {
                return fs::weakly_canonical(candidate, ec);
            }
        }
    }
    return {};
}

fs::path resolve_knowledge_dir(const char* requested) {
    std::error_code ec;
    if (requested && requested[0] != '\0') {
        fs::path p(requested);
        if (fs::is_directory(p, ec)) return fs::weakly_canonical(p, ec);
        return {};
    }
    std::vector<fs::path> candidates;
    if (const char* env = std::getenv("SIERRA_KNOWLEDGE_DIR"); env && *env) {
        candidates.emplace_back(env);
    }
    candidates.push_back(fs::current_path(ec) / "knowledge");
    if (auto lib_dir = bridge_library_dir(); !lib_dir.empty()) {
        candidates.push_back(lib_dir.parent_path() / "knowledge");
    }
    candidates.push_back(fs::current_path(ec) / "knowledge");
    for (const auto& c : candidates) {
        if (fs::is_directory(c, ec) && fs::is_regular_file(c / "materials/materials_index.json", ec)) {
            return fs::weakly_canonical(c, ec);
        }
    }
    return KnowledgeLibrary::discover();
}

const LoadedAssetPlugin* get_or_load_plugin(const fs::path& canonical_path, std::string& err_out) {
    static std::mutex mutex;
    static std::unordered_map<std::string, LoadedAssetPlugin> cache;
    std::lock_guard<std::mutex> lock(mutex);
    std::string key = canonical_path.string();
    auto it = cache.find(key);
    if (it != cache.end()) return &it->second;

    auto plugin = LoadedAssetPlugin::load(key, &err_out);
    if (!plugin.valid()) return nullptr;
    if (plugin.info().api_version != kPluginApiVersion) {
        err_out = "Incompatible plugin API version in " + key;
        return nullptr;
    }
    auto [inserted, _] = cache.emplace(std::move(key), std::move(plugin));
    return &inserted->second;
}

/* --------------------------------------------------------------------------
 * Params & EnvState Parsing (exact match to src/cli/main.cpp)
 * -------------------------------------------------------------------------- */
std::string trim_sv(std::string_view s) {
    size_t b = 0;
    while (b < s.size() && std::isspace(static_cast<unsigned char>(s[b]))) ++b;
    size_t e = s.size();
    while (e > b && std::isspace(static_cast<unsigned char>(s[e - 1]))) --e;
    return std::string(s.substr(b, e - b));
}

AssetParams parse_params_kv(const char* kv) {
    AssetParams params;
    if (!kv || kv[0] == '\0') return params;
    std::string_view text(kv);
    while (!text.empty()) {
        auto sep = text.find(';');
        auto entry = text.substr(0, sep);
        if (sep == std::string_view::npos) text = {};
        else text.remove_prefix(sep + 1);

        auto eq = entry.find('=');
        if (eq == std::string_view::npos || eq == 0) continue;
        std::string key = trim_sv(entry.substr(0, eq));
        std::string val = trim_sv(entry.substr(eq + 1));
        if (key.empty()) continue;

        params.strings[key] = val;
        float parsed = 0.0f;
        auto [ptr, ec] = std::from_chars(val.data(), val.data() + val.size(), parsed);
        if (ec == std::errc{} && ptr == val.data() + val.size() && std::isfinite(parsed)) {
            params.scalars[key] = parsed;
        } else {
            params.scalars.erase(key);
        }
    }
    return params;
}

EnvState parse_env7(const float* env7) {
    EnvState env;
    if (!env7) return env;
    env.age           = saturate(env7[0]);
    env.moisture      = saturate(env7[1]);
    env.weathering    = saturate(env7[2]);
    env.burn_severity = saturate(env7[3]);
    env.wind_damage   = saturate(env7[4]);
    env.snow_load     = saturate(env7[5]);
    env.season        = saturate(env7[6]);
    return env;
}

/* --------------------------------------------------------------------------
 * Exact Material Conversion (sierra::PhysicalMaterial -> 192B BsSierraMaterial)
 * -------------------------------------------------------------------------- */
uint32_t material_name_flags(const PhysicalMaterial& m) {
    uint32_t flags = 0u;
    if (m.name.find("gravel") != std::string::npos) flags |= BS_SIERRA_MAT_FLAG_GRAVEL;
    if (m.name.ends_with("/ground"))                flags |= BS_SIERRA_MAT_FLAG_GROUND_SUFFIX;
    if (m.name.starts_with("standing_seam_"))       flags |= BS_SIERRA_MAT_FLAG_STANDING_SEAM;
    if (m.name == "road_paint" || m.name == "edge_paint") flags |= BS_SIERRA_MAT_FLAG_ROAD_PAINT;
    if (m.name == "solar_panel")                    flags |= BS_SIERRA_MAT_FLAG_SOLAR_PANEL;
    if (m.textures != nullptr)                      flags |= BS_SIERRA_MAT_FLAG_HAS_TEXTURES;
    return flags;
}

BsSierraMaterial convert_sierra_material(const PhysicalMaterial& m, uint32_t global_id) {
    BsSierraMaterial out{};
    out.id = global_id;
    out.mat_class = static_cast<uint32_t>(m.mat_class);
    out.micro_detail = static_cast<uint32_t>(m.micro_detail);
    out.flags = material_name_flags(m);
    for (int i = 0; i < Spectrum12::kBands; ++i) {
        out.reflectance[i] = m.reflectance.v[i];
        out.transmittance[i] = m.transmittance.v[i];
    }
    out.roughness = m.roughness;
    out.roughness_variation = m.roughness_variation;
    out.ior = m.ior;
    out.metallic = m.metallic;
    out.coat_weight = m.coat_weight;
    out.coat_roughness = m.coat_roughness;
    out.bump_strength = m.bump_strength;
    out.bump_scale = m.bump_scale;
    out.weathering_tint[0] = m.weathering_tint.x;
    out.weathering_tint[1] = m.weathering_tint.y;
    out.weathering_tint[2] = m.weathering_tint.z;
    out.moisture_darkening = m.moisture_darkening;
    out.thermal_emissivity = m.thermal_emissivity;
    out.density_kg_m3 = m.density_kg_m3;
    out.specific_heat_j_kgk = m.specific_heat_j_kgk;
    out.combustibility = m.combustibility;
    out.anisotropy = m.anisotropy;
    out.subsurface = m.subsurface;
    out.tex_idx = m.textures ? static_cast<int32_t>(global_id) : -1;
    out.pad = 0u;
    return out;
}

BsMaterialMeta convert_material_meta(const PhysicalMaterial& m, uint32_t flags) {
    BsMaterialMeta meta{};
    meta.mat_class = static_cast<uint32_t>(m.mat_class);
    meta.micro_detail = static_cast<uint32_t>(m.micro_detail);
    Vec3 rgb = m.reflectance.to_linear_srgb();
    meta.base_rgb[0] = rgb.x;
    meta.base_rgb[1] = rgb.y;
    meta.base_rgb[2] = rgb.z;
    meta.base_nir = m.reflectance.nir_850nm();
    meta.has_textures = m.textures ? 1u : 0u;
    meta.flags = flags;
    return meta;
}

BsInstanceState convert_instance_state(const InstanceState& st) {
    BsInstanceState out{};
    out.instance_id = st.instance_id;
    out.part_override = st.part_override;
    out.material_override = st.material_override;
    out.tint_scale[0] = st.tint_scale.x;
    out.tint_scale[1] = st.tint_scale.y;
    out.tint_scale[2] = st.tint_scale.z;
    out.nir_scale = st.nir_scale;
    out.weathering = st.weathering;
    out.moisture = st.moisture;
    out.scorch = st.scorch;
    out.snow = st.snow;
    out.char_temp_k = st.char_temp_k;
    return out;
}

InstanceState combine_cpp_state(InstanceState base, const InstanceState& child) {
    if (child.instance_id) base.instance_id = child.instance_id;
    if (child.part_override) base.part_override = child.part_override;
    if (child.material_override) base.material_override = child.material_override;
    base.tint_scale *= child.tint_scale;
    base.nir_scale *= child.nir_scale;
    base.weathering = saturate(base.weathering + child.weathering);
    base.moisture = saturate(base.moisture + child.moisture);
    base.scorch = saturate(base.scorch + child.scorch);
    base.snow = saturate(base.snow + child.snow);
    base.char_temp_k = std::max(base.char_temp_k, child.char_temp_k);
    return base;
}

Mat4d mul_mat4d(const Mat4d& a, const Mat4d& b) {
    Mat4d out{};
    for (int r = 0; r < 4; ++r) {
        for (int c = 0; c < 4; ++c) {
            double sum = 0.0;
            for (int k = 0; k < 4; ++k) sum += a.m[r * 4 + k] * b.m[k * 4 + c];
            out.m[r * 4 + c] = sum;
        }
    }
    return out;
}

Mat4 safe_inverse_affine(const Mat4& xf) {
    try {
        return xf.inverse_affine();
    } catch (...) {
        return Mat4::identity();
    }
}

/* --------------------------------------------------------------------------
 * Resident Scene Handle (owns AssetGeometries OR CompiledTile + descriptors)
 * -------------------------------------------------------------------------- */
struct GpuCache {
    bool built = false;
    double anchor[3] = {0.0, 0.0, 0.0};

    std::vector<float> positions;
    std::vector<float> normals;
    std::vector<float> tangents;
    std::vector<float> uvs;
    std::vector<float> attrs;
    std::vector<float> vertex_albedo;

    std::vector<uint32_t> tri_indices;
    std::vector<uint32_t> tri_face_materials;
    std::vector<uint16_t> tri_face_parts;

    std::vector<float> curve_vertices;
    std::vector<float> curve_tints;
    std::vector<float> curve_v;
    std::vector<uint32_t> curve_indices;

    std::vector<BsGpuMeshDesc> meshes;
    std::vector<BsGpuCurveSetDesc> curve_sets;
    std::vector<BsGpuPrototype> prototypes;
    std::vector<BsGpuInstance> child_instances;
    std::vector<BsGpuInstance> root_instances;
};

struct GpuTileCache {
    std::vector<BsGpuTileMesh> meshes;
    std::vector<BsGpuTileCurveSet> curve_sets;
    std::vector<BsGpuPrototype> prototypes;
    std::vector<BsGpuInstance> child_instances;
    std::vector<BsGpuInstance> root_instances;
    std::vector<BsTerrainRasterDesc> rasters;
    std::vector<BsTerrainEventFieldDesc> event_fields;
    std::vector<int32_t> material_textures;
    std::vector<BsGpuBakedTexture> textures;
    std::vector<uint32_t> page_table;
    std::vector<BsGpuTexel> texels;
    std::vector<BsGpuTexelExtra> extra_texels;
    uint32_t page_count = 0, extra_page_count = 0;
};

struct SierraSceneHandle {
    bool is_tile = false;

    /* Owned asset-mode payload */
    std::vector<std::unique_ptr<AssetGeometry>> owned_assets;
    std::unique_ptr<AssetGeometry> owned_ground;
    std::unique_ptr<RenderScene> owned_scene;
    AABB asset_bounds;
    TerrainHint primary_hint;
    Vec3d first_asset_pos{};
    size_t user_asset_count = 0;

    /* Owned tile-mode payload */
    std::unique_ptr<CompiledTile> owned_tile;

    /* Active RenderScene pointer (owned_scene or &owned_tile->scene) */
    const RenderScene* scene = nullptr;

    /* Unified zero-loss material table */
    std::vector<BsSierraMaterial> materials;
    std::vector<BsMaterialMeta> material_metas;
    std::vector<std::shared_ptr<const MaterialTextures>> tex_refs;
    uint32_t scene_mat_count = 0;
    std::unordered_map<const MaterialLibrary*, std::pair<uint32_t, uint32_t>> custom_mat_ranges;

    /* Zero-copy pure-C11 scene descriptor arrays (pointer-stable deques for sub-structs) */
    std::deque<BsTerrainRasterDesc> terrain_rasters;
    std::deque<BsTerrainEventFieldDesc> event_fields;
    std::unordered_map<const TerrainEventField*, const BsTerrainEventFieldDesc*> event_field_map;

    std::vector<BsMeshDesc> meshes;
    std::vector<BsCurveSetDesc> curves;
    std::vector<BsProtoDesc> prototypes;
    std::vector<BsChildPlacement> child_placements;
    std::vector<BsRootPlacement> root_placements;
    std::vector<BsRootPlacement> backdrop_placements;

    /* Precomputed scene statistics */
    uint64_t unique_tris = 0;
    uint64_t virtual_tris = 0;
    uint64_t unique_curves = 0;
    uint64_t virtual_curves = 0;
    uint64_t total_instances = 0;

    /* Lazily constructed GPU-upload flat buffers */
    std::mutex gpu_mutex;
    GpuCache gpu;
    GpuTileCache gpu_tile;
};

/* Thread-safe texture sampling callback invoked by embree_oidn_bridge.c */
int32_t sample_texture_cb(const void* user_ptr, uint32_t global_mat_idx,
                          float u, float v, BsTextureSample* out_sample) {
    if (!user_ptr || !out_sample) return -1;
    const auto* h = static_cast<const SierraSceneHandle*>(user_ptr);
    if (global_mat_idx >= h->tex_refs.size()) return -1;
    const auto& tex = h->tex_refs[global_mat_idx];
    if (!tex) return -1;

    TextureSample ts = tex->sample(Vec2{u, v});
    out_sample->albedo[0] = ts.albedo.x;
    out_sample->albedo[1] = ts.albedo.y;
    out_sample->albedo[2] = ts.albedo.z;
    out_sample->nir = ts.nir;
    out_sample->roughness = ts.roughness;
    out_sample->metallic = ts.metallic;
    out_sample->ao = ts.ao;
    out_sample->opacity = ts.opacity;
    out_sample->emission[0] = ts.emission.x;
    out_sample->emission[1] = ts.emission.y;
    out_sample->emission[2] = ts.emission.z;
    out_sample->tangent_normal[0] = ts.tangent_normal.x;
    out_sample->tangent_normal[1] = ts.tangent_normal.y;
    out_sample->tangent_normal[2] = ts.tangent_normal.z;
    uint32_t flags = 0u;
    if (ts.has_albedo)    flags |= BS_TEX_FLAG_ALBEDO;
    if (ts.has_nir)       flags |= BS_TEX_FLAG_NIR;
    if (ts.has_normal)    flags |= BS_TEX_FLAG_NORMAL;
    if (ts.has_roughness) flags |= BS_TEX_FLAG_ROUGHNESS;
    if (ts.has_metallic)  flags |= BS_TEX_FLAG_METALLIC;
    if (ts.has_ao)        flags |= BS_TEX_FLAG_AO;
    if (ts.has_emission)  flags |= BS_TEX_FLAG_EMISSION;
    out_sample->flags = flags;
    return 0;
}

/* --------------------------------------------------------------------------
 * GPU Tile Export Helpers
 * -------------------------------------------------------------------------- */
template <class Fn>
void parallel_for(size_t count, size_t grain, Fn&& fn) {
    std::atomic<size_t> next{0};
    std::exception_ptr failure;
    std::mutex failure_mutex;
    auto work = [&] {
        try {
            for (size_t begin; (begin = next.fetch_add(grain)) < count;)
                for (size_t i = begin, end = std::min(count, begin + grain); i < end; ++i) fn(i);
        } catch (...) {
            std::lock_guard<std::mutex> lock(failure_mutex);
            if (!failure) failure = std::current_exception();
            next = count;
        }
    };
    size_t threads = std::min<size_t>(std::max(1u, std::thread::hardware_concurrency()), (count + grain - 1) / grain);
    std::vector<std::thread> pool;
    for (size_t t = 1; t < threads; ++t) pool.emplace_back(work);
    work();
    for (auto& t : pool) t.join();
    if (failure) std::rethrow_exception(failure);
}

BsGpuInstance make_gpu_instance(uint32_t proto_idx, const Mat4& xf, const BsInstanceState& state) {
    BsGpuInstance gi{};
    gi.proto_idx = proto_idx;
    Mat4 inv = safe_inverse_affine(xf);
    std::memcpy(gi.xf, xf.m, sizeof(gi.xf));
    std::memcpy(gi.inv_xf, inv.m, sizeof(gi.inv_xf));
    gi.state = state;
    return gi;
}

uint16_t half_from_float(float x) {
    uint32_t f = std::bit_cast<uint32_t>(x), sign = (f >> 16) & 0x8000u;
    f &= 0x7fffffffu;
    if (f >= 0x47800000u) return static_cast<uint16_t>(sign | (f > 0x7f800000u ? 0x7e00u : 0x7c00u));
    if (f < 0x38800000u) // subnormal: let the FPU round against 2^-24 steps
        return static_cast<uint16_t>(sign | std::bit_cast<uint32_t>(std::bit_cast<float>(f) + .5f) - 0x3f000000u);
    uint32_t rounded = f + 0xfffu + ((f >> 13) & 1u);
    return static_cast<uint16_t>(sign | ((rounded - 0x38000000u) >> 13));
}

/* Where the scene's surfaces lie in one texture's UV plane. */
struct TextureUse {
    struct Tri {
        Vec2 a, b, c;
    };
    std::vector<Tri> tris;
    double uv_area = 0, world_area = 0;
};

bool overlaps(const TextureUse::Tri& t, Vec2 lo, Vec2 hi) {
    if (std::min({t.a.x, t.b.x, t.c.x}) > hi.x || std::max({t.a.x, t.b.x, t.c.x}) < lo.x
        || std::min({t.a.y, t.b.y, t.c.y}) > hi.y || std::max({t.a.y, t.b.y, t.c.y}) < lo.y) return false;
    float area = (t.b.x - t.a.x) * (t.c.y - t.a.y) - (t.b.y - t.a.y) * (t.c.x - t.a.x);
    if (area == 0) return true;
    auto outside = [&](Vec2 p, Vec2 q) {
        Vec2 n{area > 0 ? q.y - p.y : p.y - q.y, area > 0 ? p.x - q.x : q.x - p.x}; // outward
        Vec2 corner{n.x > 0 ? lo.x : hi.x, n.y > 0 ? lo.y : hi.y};
        return n.x * (corner.x - p.x) + n.y * (corner.y - p.y) > 0;
    };
    return !outside(t.a, t.b) && !outside(t.b, t.c) && !outside(t.c, t.a);
}

std::vector<TextureUse> collect_texture_use(const SierraSceneHandle& h, const std::vector<int32_t>& texture_of,
                                            size_t texture_count) {
    std::vector<TextureUse> use(texture_count);
    std::unordered_set<uint64_t> seen;
    auto visit = [&](uint32_t proto, uint32_t override_id, const BsRootPlacement& root) {
        /* 2^24 prototypes, 2^20 libraries offsets and 2^20 overrides exceed any scene the loader accepts */
        if (!seen.insert(uint64_t(proto) << 40 | uint64_t(root.custom_mat_offset) << 20 | override_id).second) return;
        auto texture = [&](uint32_t local) {
            const uint32_t builtins = mat_id(BuiltinMaterial::BuiltinCount);
            uint32_t id = local >= builtins && local - builtins < root.custom_mat_count
                              ? root.custom_mat_offset + local - builtins
                              : local < h.scene_mat_count ? local : 0u;
            return texture_of[id];
        };
        const auto& p = h.prototypes[proto];
        for (uint32_t mi = p.mesh_start; mi < p.mesh_start + p.mesh_count; ++mi) {
            const auto& m = h.meshes[mi];
            if (!m.face_materials && texture(override_id ? override_id : m.default_material) < 0) continue;
            auto uv = [&](uint32_t i) { return m.uvs ? Vec2{m.uvs[2 * i], m.uvs[2 * i + 1]} : Vec2{}; };
            auto pos = [&](uint32_t i) { return Vec3{m.positions[3 * i], m.positions[3 * i + 1], m.positions[3 * i + 2]}; };
            for (uint64_t f = 0; f < m.tri_count; ++f) {
                int32_t t = texture(override_id ? override_id : m.face_materials ? m.face_materials[f] : m.default_material);
                if (t < 0) continue;
                const uint32_t* i = m.indices + 3 * f;
                TextureUse::Tri tri{uv(i[0]), uv(i[1]), uv(i[2])};
                auto& u = use[t];
                u.tris.push_back(tri);
                u.uv_area += .5 * std::abs((tri.b.x - tri.a.x) * (tri.c.y - tri.a.y) - (tri.b.y - tri.a.y) * (tri.c.x - tri.a.x));
                u.world_area += .5 * length(cross(pos(i[1]) - pos(i[0]), pos(i[2]) - pos(i[0])));
            }
        }
        for (uint32_t ci = p.curve_start; ci < p.curve_start + p.curve_count; ++ci) {
            const auto& c = h.curves[ci];
            int32_t t = texture(override_id ? override_id : c.material);
            if (t < 0) continue;
            float lo = 0, hi = 1;
            if (c.vertex_v) {
                auto [a, b] = std::minmax_element(c.vertex_v, c.vertex_v + c.vertex_count);
                lo = *a;
                hi = *b;
            }
            use[t].tris.push_back({{0, lo}, {1, lo}, {1, hi}});
            use[t].tris.push_back({{0, lo}, {1, hi}, {0, hi}});
        }
    };
    auto roots = [&](const std::vector<BsRootPlacement>& placements) {
        for (const auto& r : placements) {
            visit(r.proto_idx, r.state.material_override, r);
            const auto& p = h.prototypes[r.proto_idx];
            for (uint32_t i = p.child_start; i < p.child_start + p.child_count; ++i) {
                const auto& c = h.child_placements[i];
                visit(c.proto_idx, c.state.material_override ? c.state.material_override : r.state.material_override, r);
            }
        }
    };
    roots(h.root_placements);
    roots(h.backdrop_placements);
    return use;
}

void export_textures(const SierraSceneHandle& h, GpuTileCache& g) {
    constexpr uint32_t kPage = BS_GPU_TEXTURE_PAGE_TEXELS, kInner = kPage - 2;
    constexpr size_t kMaxPages = 4096; // 256 MiB of texels
    std::unordered_map<const MaterialTextures*, int32_t> known;
    std::vector<const MaterialTextures*> sources;
    g.material_textures.assign(h.tex_refs.size(), -1);
    for (size_t i = 0; i < h.tex_refs.size(); ++i) {
        if (!h.tex_refs[i]) continue;
        auto [it, added] = known.emplace(h.tex_refs[i].get(), static_cast<int32_t>(sources.size()));
        if (added) sources.push_back(h.tex_refs[i].get());
        g.material_textures[i] = it->second;
    }
    if (sources.empty()) return;
    const auto use = collect_texture_use(h, g.material_textures, sources.size());

    struct Page {
        uint32_t texture, x, y;
    };
    std::vector<Page> pages;
    g.textures.resize(sources.size());
    /* 2 mm resolves painted lettering and scuffs. Coarsen every texture together until the pages fit. */
    for (float texel_m = .002f;; texel_m *= 1.25f) {
        std::vector<std::vector<uint32_t>> tables(sources.size());
        parallel_for(sources.size(), 1, [&](size_t t) {
            auto& d = g.textures[t] = {};
            const auto& u = use[t];
            if (u.tris.empty()) return;
            Vec2 lo{INFINITY, INFINITY}, hi{-INFINITY, -INFINITY};
            for (const auto& tri : u.tris)
                for (Vec2 p : {tri.a, tri.b, tri.c}) {
                    lo = {std::min(lo.x, p.x), std::min(lo.y, p.y)};
                    hi = {std::max(hi.x, p.x), std::max(hi.y, p.y)};
                }
            float uv_per_m = u.uv_area > 0 && u.world_area > 0 ? static_cast<float>(std::sqrt(u.uv_area / u.world_area)) : 1.f;
            float texel_uv = texel_m * uv_per_m;
            /* Half a texel of slack keeps boundary UVs off the edge of the grid. */
            d.uv_min[0] = lo.x - .5f * texel_uv;
            d.uv_min[1] = lo.y - .5f * texel_uv;
            constexpr float kMaxCells = 4096;
            d.page_uv = std::max({kInner * texel_uv, (hi.x - lo.x) / kMaxCells, (hi.y - lo.y) / kMaxCells});
            d.grid_w = 1 + static_cast<uint32_t>((hi.x - d.uv_min[0]) / d.page_uv);
            d.grid_h = 1 + static_cast<uint32_t>((hi.y - d.uv_min[1]) / d.page_uv);
            auto& table = tables[t];
            table.assign(size_t(d.grid_w) * d.grid_h, BS_GPU_NO_INDEX);
            for (const auto& tri : u.tris) {
                auto cell = [&](float v, int axis) {
                    uint32_t last = (axis ? d.grid_h : d.grid_w) - 1;
                    return std::min(last, static_cast<uint32_t>(std::max(0.f, (v - d.uv_min[axis]) / d.page_uv)));
                };
                float pad = 1e-3f * d.page_uv;
                uint32_t x0 = cell(std::min({tri.a.x, tri.b.x, tri.c.x}) - pad, 0), x1 = cell(std::max({tri.a.x, tri.b.x, tri.c.x}) + pad, 0);
                uint32_t y0 = cell(std::min({tri.a.y, tri.b.y, tri.c.y}) - pad, 1), y1 = cell(std::max({tri.a.y, tri.b.y, tri.c.y}) + pad, 1);
                for (uint32_t y = y0; y <= y1; ++y)
                    for (uint32_t x = x0; x <= x1; ++x) {
                        Vec2 a{d.uv_min[0] + static_cast<float>(x) * d.page_uv - pad, d.uv_min[1] + static_cast<float>(y) * d.page_uv - pad};
                        Vec2 b{a.x + d.page_uv + 2 * pad, a.y + d.page_uv + 2 * pad};
                        auto& slot = table[size_t(y) * d.grid_w + x];
                        if (slot == BS_GPU_NO_INDEX && overlaps(tri, a, b)) slot = 0;
                    }
            }
        });
        pages.clear();
        g.page_table.clear();
        for (size_t t = 0; t < tables.size(); ++t) {
            g.textures[t].page_table_start = static_cast<uint32_t>(g.page_table.size());
            for (size_t i = 0; i < tables[t].size(); ++i)
                if (tables[t][i] != BS_GPU_NO_INDEX) {
                    tables[t][i] = static_cast<uint32_t>(pages.size());
                    pages.push_back({static_cast<uint32_t>(t), static_cast<uint32_t>(i % g.textures[t].grid_w),
                                     static_cast<uint32_t>(i / g.textures[t].grid_w)});
                }
            g.page_table.insert(g.page_table.end(), tables[t].begin(), tables[t].end());
        }
        if (pages.size() <= kMaxPages) break;
    }

    uint32_t extra_pages = 0;
    for (size_t t = 0, p = 0; t < sources.size(); ++t) {
        auto& d = g.textures[t];
        size_t first = p;
        while (p < pages.size() && pages[p].texture == t) ++p;
        d.extra_offset = BS_GPU_NO_INDEX;
        if (first == p) continue;
        BsTextureSample s{};
        const auto refs = std::find_if(h.tex_refs.begin(), h.tex_refs.end(), [&](const auto& r) { return r.get() == sources[t]; });
        sample_texture_cb(&h, static_cast<uint32_t>(refs - h.tex_refs.begin()), use[t].tris[0].a.x, use[t].tris[0].a.y, &s);
        d.flags = s.flags;
        if (d.flags & (BS_TEX_FLAG_EMISSION | BS_TEX_FLAG_AO)) {
            d.extra_offset = static_cast<uint32_t>(first) - extra_pages;
            extra_pages += static_cast<uint32_t>(p - first);
        }
    }
    g.page_count = static_cast<uint32_t>(pages.size());
    g.extra_page_count = extra_pages;
    g.texels.resize(pages.size() * kPage * kPage);
    g.extra_texels.resize(size_t(extra_pages) * kPage * kPage);
    parallel_for(pages.size(), 4, [&](size_t i) {
        const auto& page = pages[i];
        const auto& d = g.textures[page.texture];
        const float step = d.page_uv / static_cast<float>(kInner);
        BsGpuTexelExtra* extra = d.extra_offset == BS_GPU_NO_INDEX ? nullptr
            : g.extra_texels.data() + (static_cast<uint32_t>(i) - d.extra_offset) * size_t(kPage) * kPage;
        for (uint32_t y = 0; y < kPage; ++y)
            for (uint32_t x = 0; x < kPage; ++x) {
                Vec2 uv{d.uv_min[0] + static_cast<float>(page.x) * d.page_uv + (static_cast<float>(x) - .5f) * step,
                        d.uv_min[1] + static_cast<float>(page.y) * d.page_uv + (static_cast<float>(y) - .5f) * step};
                TextureSample s = sources[page.texture]->sample(uv);
                auto snorm = [](float v) { return static_cast<int16_t>(std::lround(32767 * clampf(v, -1, 1))); };
                auto unorm = [](float v) { return static_cast<uint16_t>(std::lround(65535 * saturate(v))); };
                size_t k = size_t(y) * kPage + x;
                g.texels[i * kPage * kPage + k] = {
                    {half_from_float(s.albedo.x), half_from_float(s.albedo.y), half_from_float(s.albedo.z), half_from_float(s.nir)},
                    {snorm(s.tangent_normal.x), snorm(s.tangent_normal.y)}, unorm(s.roughness), unorm(s.metallic)};
                if (extra)
                    extra[k] = {{half_from_float(s.emission.x), half_from_float(s.emission.y),
                                 half_from_float(s.emission.z), half_from_float(s.ao)}};
            }
    });
}

void export_static_tile(const SierraSceneHandle& h, GpuTileCache& g) {
    g.rasters.assign(h.terrain_rasters.begin(), h.terrain_rasters.end());
    g.event_fields.assign(h.event_fields.begin(), h.event_fields.end());
    std::unordered_map<const void*, uint32_t> raster_ids, field_ids;
    for (size_t i = 0; i < h.terrain_rasters.size(); ++i)
        raster_ids.emplace(&h.terrain_rasters[i], static_cast<uint32_t>(i));
    for (size_t i = 0; i < h.event_fields.size(); ++i)
        field_ids.emplace(&h.event_fields[i], static_cast<uint32_t>(i));

    g.meshes.reserve(h.meshes.size());
    for (const auto& m : h.meshes)
        g.meshes.push_back({m.positions, m.normals, m.tangents, m.uvs, m.attrs, m.vertex_albedo,
                            m.indices, m.face_materials, m.face_parts, m.vertex_count, m.tri_count,
                            m.default_material, m.default_part, m.double_sided, m.albedo_blend,
                            m.terrain_raster ? raster_ids.at(m.terrain_raster) : BS_GPU_NO_INDEX,
                            m.event_field ? field_ids.at(m.event_field) : BS_GPU_NO_INDEX});
    g.curve_sets.reserve(h.curves.size());
    for (const auto& c : h.curves)
        g.curve_sets.push_back({c.vertices, c.indices, c.vertex_tints, c.vertex_v, c.vertex_count,
                                c.segment_count, c.material, c.part, c.curve_type,
                                c.event_field ? field_ids.at(c.event_field) : BS_GPU_NO_INDEX});
    g.prototypes.reserve(h.prototypes.size());
    for (const auto& p : h.prototypes)
        g.prototypes.push_back({p.mesh_start, p.mesh_count, p.curve_start, p.curve_count,
                                p.child_start, p.child_count});
    g.child_instances.resize(h.child_placements.size());
    parallel_for(h.child_placements.size(), 4096, [&](size_t i) {
        const auto& cp = h.child_placements[i];
        Mat4 xf;
        std::memcpy(xf.m, cp.xf, sizeof(xf.m));
        g.child_instances[i] = make_gpu_instance(cp.proto_idx, xf, cp.state);
    });
    export_textures(h, g);
}

void export_atmosphere(const SunSkySpec& sky, BsGpuTileLighting& light, BsGpuTileAtmosphere& out) {
    light = {sky.sun_elevation_deg, sky.sun_azimuth_deg, sky.turbidity, sky.sun_intensity,
             sky.sky_intensity, sky.haze_density, sky.sun_angular_radius_deg, 0u};
    const auto& a = sky.atmosphere;
    out = {};
    out.legacy_turbidity = a.legacy_turbidity;
    out.site_elevation_m = a.site_elevation_m;
    out.datum_z_m = a.datum_z_m;
    std::memcpy(out.surface_albedo, a.surface_albedo.v.data(), sizeof(out.surface_albedo));
    const float scalars[] = {
        a.ozone_du, a.pwv_g_cm2, a.pbl_height_m, a.pbl_aod_550, a.angstrom_alpha, a.ssa_550,
        a.ssa_spectral_slope, a.g_forward, a.g_back, a.forward_weight, a.tropo_aod_550,
        a.tropo_scale_height_m, a.strato_aod_550, a.lofted_aod_550, a.lofted_altitude_m,
        a.lofted_thickness_m, a.lofted_angstrom, a.lofted_ssa_550, a.lofted_g_forward,
        a.fog_extinction_550, a.fog_top_z_m, a.fog_falloff_m, a.fog_g_forward, a.fog_patchiness,
        a.cirrus_od, a.cirrus_altitude_m, a.cirrus_coverage, a.cirrus_scale_m, a.cumulus_coverage,
        a.cumulus_altitude_m, a.cumulus_thickness_m, a.cumulus_scale_m, a.cumulus_od};
    static_assert(std::size(scalars) == BS_GPU_ATMOSPHERE_SCALARS);
    std::memcpy(out.scalars, scalars, sizeof(scalars));
    out.cloud_seed = a.cloud_seed;
    out.cloud_wind_x_m = a.cloud_wind_x_m;
    out.cloud_wind_y_m = a.cloud_wind_y_m;
    out.adjacency_strength = a.adjacency_strength;
    out.adjacency_radius_m = a.adjacency_radius_m;
}

/* --------------------------------------------------------------------------
 * Handle Registry
 * -------------------------------------------------------------------------- */
std::mutex g_registry_mutex;
/* Never destroyed: the plugins that own a leaked scene's code may unload before static destructors run. */
auto& g_registry = *new std::unordered_map<uint64_t, std::shared_ptr<SierraSceneHandle>>();
std::atomic<uint64_t> g_next_handle{1};

uint64_t register_scene(std::shared_ptr<SierraSceneHandle> h) {
    uint64_t id = g_next_handle.fetch_add(1, std::memory_order_relaxed);
    std::lock_guard<std::mutex> lock(g_registry_mutex);
    g_registry.emplace(id, std::move(h));
    return id;
}

std::shared_ptr<SierraSceneHandle> lookup_scene(uint64_t id) {
    if (id == 0) return nullptr;
    std::lock_guard<std::mutex> lock(g_registry_mutex);
    auto it = g_registry.find(id);
    return it != g_registry.end() ? it->second : nullptr;
}

/* --------------------------------------------------------------------------
 * Build Unified Material Table + Zero-Copy BsSceneDesc + Exact Scene Stats
 * -------------------------------------------------------------------------- */
struct PairHash {
    size_t operator()(const std::pair<const void*, const TerrainEventField*>& p) const noexcept {
        size_t a = std::hash<const void*>{}(p.first);
        size_t b = std::hash<const void*>{}(p.second);
        return a ^ (b + 0x9e3779b97f4a7c15ULL + (a << 6) + (a >> 2));
    }
};

std::pair<uint32_t, uint32_t> register_custom_library(SierraSceneHandle& h, const MaterialLibrary* custom) {
    if (!custom) return {0u, 0u};
    auto it = h.custom_mat_ranges.find(custom);
    if (it != h.custom_mat_ranges.end()) return it->second;

    const size_t builtins = mat_id(BuiltinMaterial::BuiltinCount);
    if (custom->size() <= builtins) {
        h.custom_mat_ranges.emplace(custom, std::make_pair(0u, 0u));
        return {0u, 0u};
    }

    uint32_t offset = static_cast<uint32_t>(h.materials.size());
    uint32_t count = static_cast<uint32_t>(custom->size() - builtins);
    for (size_t i = builtins; i < custom->size(); ++i) {
        const auto& mat = custom->get(static_cast<MaterialId>(i));
        uint32_t gid = static_cast<uint32_t>(h.materials.size());
        BsSierraMaterial sm = convert_sierra_material(mat, gid);
        h.materials.push_back(sm);
        h.material_metas.push_back(convert_material_meta(mat, sm.flags));
        h.tex_refs.push_back(mat.textures);
    }
    h.custom_mat_ranges.emplace(custom, std::make_pair(offset, count));
    return {offset, count};
}

const BsTerrainEventFieldDesc* intern_event_field(SierraSceneHandle& h, const TerrainEventField* f) {
    if (!f || f->empty()) return nullptr;
    auto it = h.event_field_map.find(f);
    if (it != h.event_field_map.end()) return it->second;

    BsTerrainEventFieldDesc d{};
    d.min_xy[0] = f->min_xy.x;
    d.min_xy[1] = f->min_xy.y;
    d.max_xy[0] = f->max_xy.x;
    d.max_xy[1] = f->max_xy.y;
    d.rows = f->rows;
    d.cols = f->cols;
    const size_t n = f->cell_count();
    auto grid_ptr = [n](const std::vector<float>& g) -> const float* {
        return g.size() == n ? g.data() : nullptr;
    };
    d.burn_severity           = grid_ptr(f->burn_severity);
    d.fireline_intensity_kw_m = grid_ptr(f->fireline_intensity_kw_m);
    d.char_temp_k             = grid_ptr(f->char_temp_k);
    d.ash_cover               = grid_ptr(f->ash_cover);
    d.wetness                 = grid_ptr(f->wetness);
    d.snow_depth_m            = grid_ptr(f->snow_depth_m);
    d.hail_cover              = grid_ptr(f->hail_cover);
    d.debris_cover            = grid_ptr(f->debris_cover);

    h.event_fields.push_back(d);
    const BsTerrainEventFieldDesc* ptr = &h.event_fields.back();
    h.event_field_map.emplace(f, ptr);
    return ptr;
}

void append_mesh_desc(SierraSceneHandle& h, const Mesh& m, const TerrainEventField* fallback_field) {
    if (m.empty()) return;
    BsMeshDesc d{};
    d.positions = reinterpret_cast<const float*>(m.positions.data());
    d.normals = m.normals.size() == m.positions.size()
                    ? reinterpret_cast<const float*>(m.normals.data()) : nullptr;
    d.tangents = m.tangents.size() == m.positions.size()
                     ? reinterpret_cast<const float*>(m.tangents.data()) : nullptr;
    d.uvs = m.uvs.size() == m.positions.size()
                ? reinterpret_cast<const float*>(m.uvs.data()) : nullptr;
    d.attrs = m.attrs.size() == m.positions.size()
                  ? reinterpret_cast<const float*>(m.attrs.data()) : nullptr;
    d.vertex_albedo = m.vertex_albedo.size() == m.positions.size()
                          ? reinterpret_cast<const float*>(m.vertex_albedo.data()) : nullptr;
    d.indices = m.indices.data();
    d.face_materials = m.face_materials.size() == m.triangle_count()
                           ? m.face_materials.data() : nullptr;
    d.face_parts = m.face_parts.size() == m.triangle_count()
                       ? m.face_parts.data() : nullptr;
    d.vertex_count = m.positions.size();
    d.tri_count = m.triangle_count();
    d.default_material = m.default_material;
    d.default_part = m.default_part;
    d.double_sided = m.double_sided ? 1u : 0u;
    d.albedo_blend = m.albedo_blend;

    if (m.terrain_raster) {
        const auto& r = *m.terrain_raster;
        BsTerrainRasterDesc rd{};
        rd.min_xy[0] = r.min_xy.x;
        rd.min_xy[1] = r.min_xy.y;
        rd.max_xy[0] = r.max_xy.x;
        rd.max_xy[1] = r.max_xy.y;
        rd.albedo_rows = r.albedo_rows;
        rd.albedo_cols = r.albedo_cols;
        rd.landcover_rows = r.landcover_rows;
        rd.landcover_cols = r.landcover_cols;
        rd.moisture_rows = r.moisture_rows;
        rd.moisture_cols = r.moisture_cols;
        rd.albedo_rgbnir = r.albedo_rgbnir.empty()
                               ? nullptr : reinterpret_cast<const float*>(r.albedo_rgbnir.data());
        rd.landcover = r.landcover.empty() ? nullptr : r.landcover.data();
        rd.moisture = r.moisture.empty() ? nullptr : r.moisture.data();
        for (size_t i = 0; i < 15; ++i) rd.materials[i] = r.materials[i];
        h.terrain_rasters.push_back(rd);
        d.terrain_raster = &h.terrain_rasters.back();
    }

    const TerrainEventField* ef = m.event_field ? m.event_field.get() : fallback_field;
    d.event_field = intern_event_field(h, ef);
    h.meshes.push_back(d);
}

void append_curve_desc(SierraSceneHandle& h, const CurveSet& c, const TerrainEventField* field) {
    if (c.empty()) return;
    BsCurveSetDesc d{};
    d.vertices = reinterpret_cast<const float*>(c.vertices.data());
    d.indices = c.indices.data();
    d.vertex_tints = c.vertex_tints.size() == c.vertices.size() ? c.vertex_tints.data() : nullptr;
    d.vertex_v = c.vertex_v.size() == c.vertices.size() ? c.vertex_v.data() : nullptr;
    d.vertex_count = c.vertices.size();
    d.segment_count = c.segment_count();
    d.material = c.material;
    d.part = c.part;
    d.curve_type = c.type == CurveSet::CurveType::FlatLinear
                       ? BS_CURVE_FLAT_LINEAR : BS_CURVE_ROUND_BSPLINE;
    d.event_field = intern_event_field(h, field);
    h.curves.push_back(d);
}

bool proto_is_nonempty(const BsProtoDesc& p) {
    return p.mesh_count > 0 || p.curve_count > 0 || p.child_count > 0;
}

struct DescBuilder {
    SierraSceneHandle& h;
    std::unordered_map<std::pair<const void*, const TerrainEventField*>, uint32_t, PairHash> proto_ids;
    std::unordered_map<std::pair<const void*, const TerrainEventField*>, bool, PairHash> asset_has_children;

    uint32_t build_prototype(const Prototype& p,
                             const std::vector<Prototype>& all_protos,
                             const TerrainEventField* field,
                             bool nested) {
        auto key = std::make_pair(static_cast<const void*>(&p), field);
        if (auto it = proto_ids.find(key); it != proto_ids.end()) return it->second;

        /* Pre-build all child prototypes BEFORE opening parent's contiguous ranges */
        struct PendingChild {
            uint32_t proto_idx;
            Mat4 xf;
            InstanceState state;
        };
        std::vector<PendingChild> pending;
        if (!p.sub_instances.empty()) {
            if (nested) throw std::runtime_error("Nested sub_instances depth > 2 not supported");
            for (const auto& group : p.sub_instances) {
                if (group.count() == 0) continue;
                if (group.prototype_index >= all_protos.size()) {
                    throw std::runtime_error("sub_instances prototype_index out of bounds");
                }
                const auto& child_p = all_protos[group.prototype_index];
                uint32_t cidx = build_prototype(child_p, all_protos, field, true);
                if (!proto_is_nonempty(h.prototypes[cidx])) continue;
                for (size_t i = 0; i < group.count(); ++i) {
                    InstanceState st = group.states.empty() ? InstanceState{} : group.states[i];
                    pending.push_back({cidx, group.transforms[i], st});
                }
            }
        }

        BsProtoDesc pd{};
        pd.mesh_start = static_cast<uint32_t>(h.meshes.size());
        for (const auto& m : p.meshes) append_mesh_desc(h, m, field);
        pd.mesh_count = static_cast<uint32_t>(h.meshes.size()) - pd.mesh_start;

        pd.curve_start = static_cast<uint32_t>(h.curves.size());
        for (const auto& c : p.curves) append_curve_desc(h, c, field);
        pd.curve_count = static_cast<uint32_t>(h.curves.size()) - pd.curve_start;

        pd.child_start = static_cast<uint32_t>(h.child_placements.size());
        for (const auto& pc : pending) {
            BsChildPlacement cp{};
            cp.proto_idx = pc.proto_idx;
            std::memcpy(cp.xf, pc.xf.m, sizeof(cp.xf));
            cp.state = convert_instance_state(pc.state);
            h.child_placements.push_back(cp);
        }
        pd.child_count = static_cast<uint32_t>(h.child_placements.size()) - pd.child_start;

        uint32_t idx = static_cast<uint32_t>(h.prototypes.size());
        h.prototypes.push_back(pd);
        proto_ids.emplace(key, idx);
        return idx;
    }

    uint32_t build_asset_proto(const AssetGeometry& asset, const TerrainEventField* terrain_field) {
        const TerrainEventField* road_field = asset.asset_name == "road" ? terrain_field : nullptr;
        auto key = std::make_pair(static_cast<const void*>(&asset), road_field);
        if (auto it = proto_ids.find(key); it != proto_ids.end()) return it->second;

        bool nested = std::any_of(asset.instances.begin(), asset.instances.end(),
            [&](const InstanceGroup& g) {
                return g.count() > 0 && g.prototype_index < asset.prototypes.size()
                       && !asset.prototypes[g.prototype_index].sub_instances.empty();
            });

        struct PendingChild {
            uint32_t proto_idx;
            Mat4 xf;
            InstanceState state;
        };
        std::vector<PendingChild> pending;
        if (!nested && !asset.instances.empty()) {
            for (const auto& group : asset.instances) {
                if (group.count() == 0) continue;
                if (group.prototype_index >= asset.prototypes.size()) {
                    throw std::runtime_error("Asset instance prototype_index out of bounds");
                }
                const auto& child_p = asset.prototypes[group.prototype_index];
                uint32_t cidx = build_prototype(child_p, asset.prototypes, nullptr, true);
                if (!proto_is_nonempty(h.prototypes[cidx])) continue;
                for (size_t i = 0; i < group.count(); ++i) {
                    InstanceState st = group.states.empty() ? InstanceState{} : group.states[i];
                    pending.push_back({cidx, group.transforms[i], st});
                }
            }
        }

        BsProtoDesc pd{};
        pd.mesh_start = static_cast<uint32_t>(h.meshes.size());
        for (const auto& m : asset.meshes) append_mesh_desc(h, m, road_field);
        pd.mesh_count = static_cast<uint32_t>(h.meshes.size()) - pd.mesh_start;

        pd.curve_start = static_cast<uint32_t>(h.curves.size());
        for (const auto& c : asset.curves) append_curve_desc(h, c, nullptr);
        pd.curve_count = static_cast<uint32_t>(h.curves.size()) - pd.curve_start;

        pd.child_start = static_cast<uint32_t>(h.child_placements.size());
        for (const auto& pc : pending) {
            BsChildPlacement cp{};
            cp.proto_idx = pc.proto_idx;
            std::memcpy(cp.xf, pc.xf.m, sizeof(cp.xf));
            cp.state = convert_instance_state(pc.state);
            h.child_placements.push_back(cp);
        }
        pd.child_count = static_cast<uint32_t>(h.child_placements.size()) - pd.child_start;

        uint32_t idx = static_cast<uint32_t>(h.prototypes.size());
        h.prototypes.push_back(pd);
        proto_ids.emplace(key, idx);
        asset_has_children.emplace(key, pd.child_count > 0);
        return idx;
    }

    void place_groups(std::vector<BsRootPlacement>& dst,
                      const std::vector<Prototype>& protos,
                      const std::vector<InstanceGroup>& groups,
                      const Mat4d& parent_world,
                      const InstanceState& base_state,
                      std::pair<uint32_t, uint32_t> custom_range,
                      const TerrainEventField* field) {
        for (const auto& group : groups) {
            if (group.count() == 0) continue;
            if (group.prototype_index >= protos.size()) {
                throw std::runtime_error("InstanceGroup prototype_index out of bounds");
            }
            uint32_t pidx = build_prototype(protos[group.prototype_index], protos, field, false);
            if (!proto_is_nonempty(h.prototypes[pidx])) continue;
            for (size_t i = 0; i < group.count(); ++i) {
                Mat4d world = mul_mat4d(parent_world, Mat4d::from_mat4(group.transforms[i]));
                InstanceState st = group.states.empty()
                                       ? base_state : combine_cpp_state(base_state, group.states[i]);
                BsRootPlacement rp{};
                rp.proto_idx = pidx;
                std::memcpy(rp.world_xf, world.m, sizeof(rp.world_xf));
                rp.state = convert_instance_state(st);
                rp.custom_mat_offset = custom_range.first;
                rp.custom_mat_count = custom_range.second;
                dst.push_back(rp);
            }
        }
    }

    void place_asset(std::vector<BsRootPlacement>& dst,
                     const PlacedAsset& a,
                     const TerrainEventField* terrain_field) {
        if (!a.asset) return;
        const auto& asset = *a.asset;
        auto custom_range = register_custom_library(h, &asset.custom_materials);
        uint32_t pidx = build_asset_proto(asset, terrain_field);
        if (proto_is_nonempty(h.prototypes[pidx])) {
            BsRootPlacement rp{};
            rp.proto_idx = pidx;
            std::memcpy(rp.world_xf, a.world_transform.m, sizeof(rp.world_xf));
            rp.state = convert_instance_state(a.state);
            rp.custom_mat_offset = custom_range.first;
            rp.custom_mat_count = custom_range.second;
            dst.push_back(rp);
        }
        const TerrainEventField* road_field = asset.asset_name == "road" ? terrain_field : nullptr;
        auto key = std::make_pair(static_cast<const void*>(&asset), road_field);
        if (!asset_has_children[key] && !asset.instances.empty()) {
            place_groups(dst, asset.prototypes, asset.instances, a.world_transform,
                         a.state, custom_range, nullptr);
        }
    }
};

void compute_scene_stats(SierraSceneHandle& h) {
    const auto& sc = *h.scene;
    h.unique_tris = 0;
    h.virtual_tris = 0;
    h.unique_curves = 0;
    h.virtual_curves = 0;
    h.total_instances = 0;

    std::unordered_map<const AssetGeometry*, AssetStats> asset_cache;
    auto tally_placed = [&](const PlacedAsset& pa) {
        if (!pa.asset) return;
        auto [it, inserted] = asset_cache.try_emplace(pa.asset);
        if (inserted) {
            it->second = geom_ops::compute_asset_stats(*pa.asset);
            h.unique_tris += it->second.unique_triangles;
            h.unique_curves += it->second.unique_curve_segments;
        }
        h.virtual_tris += it->second.virtual_triangles;
        h.virtual_curves += it->second.virtual_curve_segments;
        h.total_instances += 1 + it->second.total_instances;
    };

    for (const auto& pa : sc.assets) tally_placed(pa);

    /* Terrain mesh & curves */
    if (!sc.terrain.empty()) {
        h.unique_tris += sc.terrain.triangle_count();
        h.virtual_tris += sc.terrain.triangle_count();
    }
    for (const auto& c : sc.terrain_curves) {
        h.unique_curves += c.segment_count();
        h.virtual_curves += c.segment_count();
    }

    /* Terrain prototypes & instances */
    std::vector<uint64_t> tp_tris(sc.terrain_prototypes.size(), 0);
    std::vector<uint64_t> tp_curves(sc.terrain_prototypes.size(), 0);
    for (size_t i = 0; i < sc.terrain_prototypes.size(); ++i) {
        for (const auto& m : sc.terrain_prototypes[i].meshes) {
            h.unique_tris += m.triangle_count();
            tp_tris[i] += m.triangle_count();
        }
        for (const auto& c : sc.terrain_prototypes[i].curves) {
            h.unique_curves += c.segment_count();
            tp_curves[i] += c.segment_count();
        }
    }
    for (const auto& g : sc.terrain_instances) {
        if (g.prototype_index < sc.terrain_prototypes.size()) {
            h.virtual_tris += tp_tris[g.prototype_index] * g.count();
            h.virtual_curves += tp_curves[g.prototype_index] * g.count();
            h.total_instances += g.count();
        }
    }

    /* Backdrop assets & instances */
    for (const auto& pa : sc.backdrop.assets) tally_placed(pa);
    std::vector<uint64_t> bp_tris(sc.backdrop.prototypes.size(), 0);
    std::vector<uint64_t> bp_curves(sc.backdrop.prototypes.size(), 0);
    for (size_t i = 0; i < sc.backdrop.prototypes.size(); ++i) {
        for (const auto& m : sc.backdrop.prototypes[i].meshes) {
            h.unique_tris += m.triangle_count();
            bp_tris[i] += m.triangle_count();
        }
        for (const auto& c : sc.backdrop.prototypes[i].curves) {
            h.unique_curves += c.segment_count();
            bp_curves[i] += c.segment_count();
        }
    }
    for (const auto& g : sc.backdrop.instances) {
        if (g.prototype_index < sc.backdrop.prototypes.size()) {
            h.virtual_tris += bp_tris[g.prototype_index] * g.count();
            h.virtual_curves += bp_curves[g.prototype_index] * g.count();
            h.total_instances += g.count();
        }
    }
}

void finalize_scene_handle(SierraSceneHandle& h) {
    const auto& sc = *h.scene;

    /* 1. Populate scene.materials into unified material table [0 .. scene_mat_count) */
    h.scene_mat_count = static_cast<uint32_t>(sc.materials.size());
    h.materials.reserve(h.scene_mat_count);
    h.material_metas.reserve(h.scene_mat_count);
    h.tex_refs.reserve(h.scene_mat_count);
    for (uint32_t i = 0; i < h.scene_mat_count; ++i) {
        const auto& mat = sc.materials.get(i);
        BsSierraMaterial sm = convert_sierra_material(mat, i);
        h.materials.push_back(sm);
        h.material_metas.push_back(convert_material_meta(mat, sm.flags));
        h.tex_refs.push_back(mat.textures);
    }

    /* 2. Build zero-copy two-level BsSceneDesc mirroring src/render/scene.hpp */
    DescBuilder builder{h, {}, {}};
    const TerrainEventField* terrain_field = sc.terrain.event_field.get();

    for (const auto& a : sc.assets) {
        builder.place_asset(h.root_placements, a, terrain_field);
    }

    /* Terrain mesh + terrain curves */
    BsProtoDesc tpd{};
    tpd.mesh_start = static_cast<uint32_t>(h.meshes.size());
    if (!sc.terrain.empty()) append_mesh_desc(h, sc.terrain, nullptr);
    tpd.mesh_count = static_cast<uint32_t>(h.meshes.size()) - tpd.mesh_start;

    tpd.curve_start = static_cast<uint32_t>(h.curves.size());
    for (const auto& c : sc.terrain_curves) append_curve_desc(h, c, terrain_field);
    tpd.curve_count = static_cast<uint32_t>(h.curves.size()) - tpd.curve_start;

    if (proto_is_nonempty(tpd)) {
        uint32_t tidx = static_cast<uint32_t>(h.prototypes.size());
        h.prototypes.push_back(tpd);
        BsRootPlacement trp{};
        trp.proto_idx = tidx;
        Mat4d id = Mat4d::identity();
        std::memcpy(trp.world_xf, id.m, sizeof(trp.world_xf));
        trp.state = convert_instance_state(InstanceState{});
        h.root_placements.push_back(trp);
    }

    if (!sc.terrain_instances.empty()) {
        builder.place_groups(h.root_placements, sc.terrain_prototypes, sc.terrain_instances,
                             Mat4d::identity(), InstanceState{}, {0u, 0u}, terrain_field);
    }

    /* Backdrop */
    if (!sc.backdrop.empty()) {
        for (const auto& a : sc.backdrop.assets) {
            builder.place_asset(h.backdrop_placements, a, nullptr);
        }
        if (!sc.backdrop.instances.empty()) {
            builder.place_groups(h.backdrop_placements, sc.backdrop.prototypes, sc.backdrop.instances,
                                 Mat4d::identity(), InstanceState{}, {0u, 0u}, nullptr);
        }
    }

    /* 3. Exact scene statistics */
    compute_scene_stats(h);
}

void prepare_asset(AssetGeometry& asset) {
    auto missing = [](const Mesh& m) { return m.attrs.size() != m.positions.size(); };
    bool bake = std::any_of(asset.meshes.begin(), asset.meshes.end(), missing);
    for (const auto& p : asset.prototypes) {
        bake |= std::any_of(p.meshes.begin(), p.meshes.end(), missing);
    }
    if (bake) geom_ops::populate_surface_attrs(asset);
    if (!asset.bounds.valid()) asset.bounds = geom_ops::compute_asset_bounds(asset);
}

/* Auto-register with libbigsky_embree_oidn.so when libsierra_scene_bridge.so loads */
__attribute__((constructor))
void register_provider_on_load() {
    bs_embree_register_scene_provider(&bs_scene_get_desc);
}

} // namespace

/* ==========================================================================
 * Public C11 API Implementation
 * ========================================================================== */
extern "C" {

uint64_t bs_scene_load_assets(
    const BsAssetPlacementSpec* specs,
    uint32_t count,
    uint64_t seed,
    const char* shared_params_kv,
    const float* shared_env7,
    int32_t with_terrain_hint)
{
    clear_error();
    if (!specs || count == 0) {
        set_error("bs_scene_load_assets: specs is NULL or count is 0");
        return 0;
    }

    try {
        auto h = std::make_shared<SierraSceneHandle>();
        h->is_tile = false;
        h->owned_scene = std::make_unique<RenderScene>();
        h->scene = h->owned_scene.get();
        h->user_asset_count = count;

        AssetParams base_params = parse_params_kv(shared_params_kv);
        EnvState base_env = parse_env7(shared_env7);
        Seed root = Seed::from_u64(seed);
        Vec3d origin{specs[0].pos[0], specs[0].pos[1], specs[0].pos[2]};
        h->first_asset_pos = origin;

        AABB bounds;
        std::vector<CutoutVolume> cutouts;
        std::vector<GroundObstacle> obstacles;
        h->owned_assets.reserve(count);

        for (uint32_t i = 0; i < count; ++i) {
            const auto& sp = specs[i];
            fs::path resolved = resolve_so_path(sp.so_path);
            if (resolved.empty()) {
                set_error(std::string("Cannot locate asset plugin: ") + (sp.so_path ? sp.so_path : "(null)"));
                return 0;
            }
            std::string load_err;
            const LoadedAssetPlugin* plugin = get_or_load_plugin(resolved, load_err);
            if (!plugin) {
                set_error("Failed to load asset plugin " + resolved.string() + ": " + load_err);
                return 0;
            }

            AssetParams params = sp.params_kv ? parse_params_kv(sp.params_kv) : base_params;
            EnvState env = sp.env7 ? parse_env7(sp.env7) : base_env;

            auto asset = std::make_unique<AssetGeometry>();
            if (!plugin->generate(root.child("asset", i), params, env, *asset)) {
                set_error("Asset generation failed for " + resolved.string());
                return 0;
            }
            prepare_asset(*asset);

            Mat4d world = Mat4d::from_mat4(Mat4::rotation_z(deg_to_rad(sp.rot_deg)));
            world.m[3]  = sp.pos[0];
            world.m[7]  = sp.pos[1];
            world.m[11] = sp.pos[2];
            InstanceState state{};
            state.instance_id = static_cast<uint32_t>(i + 1);
            state.weathering  = env.weathering;
            state.moisture    = env.moisture;
            state.scorch      = env.burn_severity;
            state.snow        = env.snow_load;

            const AssetGeometry* asset_ptr = asset.get();
            h->owned_assets.push_back(std::move(asset));
            h->owned_scene->assets.push_back({asset_ptr, world, state});

            Mat4 local = world.relative_to(origin);
            bounds.expand(asset_ptr->bounds.transformed(local));
            obstacles.push_back({asset_ptr, local});
            for (auto volume : asset_ptr->cutouts) {
                volume.center = local.transform_point(volume.center);
                volume.axis_x = local.transform_vector(volume.axis_x);
                volume.axis_y = local.transform_vector(volume.axis_y);
                volume.target_z += local.m[11];
                cutouts.push_back(volume);
            }
        }

        h->asset_bounds = bounds;
        h->primary_hint = h->owned_assets.empty() ? TerrainHint{} : h->owned_assets.front()->terrain_hint;

        /* Exact TerrainHint inspection patch + scattered grass curves (src/cli/main.cpp:365-378) */
        if (with_terrain_hint && !h->owned_assets.empty() && h->primary_hint.enabled) {
            TerrainHint hint = h->primary_hint;
            if (bounds.valid()) {
                hint.patch_radius = std::max(
                    hint.patch_radius,
                    1.25f * max_component(vmax(abs_v(bounds.min), abs_v(bounds.max)) * Vec3{1, 1, 0}));
            }
            auto ground = std::make_unique<AssetGeometry>();
            auto patch = geom_ops::build_terrain_patch(
                hint, cutouts, bounds, root.child("terrain"), &ground->custom_materials, obstacles);
            ground->meshes.push_back(std::move(patch.terrain_mesh));
            ground->curves = std::move(patch.ground_curves);
            ground->prototypes = std::move(patch.scatter_prototypes);
            ground->instances = std::move(patch.scatter_instances);

            const AssetGeometry* ground_ptr = ground.get();
            h->owned_ground = std::move(ground);
            h->owned_scene->assets.push_back({
                ground_ptr, Mat4d::translation(origin), h->owned_scene->assets.front().state
            });
        }

        finalize_scene_handle(*h);
        return register_scene(std::move(h));
    } catch (const std::exception& e) {
        set_error(std::string("bs_scene_load_assets failed: ") + e.what());
        return 0;
    } catch (...) {
        set_error("bs_scene_load_assets failed with unknown exception");
        return 0;
    }
}

uint64_t bs_scene_load_asset(
    const char* so_path,
    uint64_t seed,
    const char* params_kv,
    const float* env7,
    int32_t with_terrain_hint)
{
    BsAssetPlacementSpec spec{};
    spec.so_path = so_path;
    spec.pos[0] = 0.0;
    spec.pos[1] = 0.0;
    spec.pos[2] = 0.0;
    spec.rot_deg = 0.0f;
    spec.params_kv = nullptr;
    spec.env7 = nullptr;
    return bs_scene_load_assets(&spec, 1u, seed, params_kv, env7, with_terrain_hint);
}

uint64_t bs_scene_load_tile(const char* tile_json_path, const char* knowledge_dir) {
    clear_error();
    if (!tile_json_path || tile_json_path[0] == '\0') {
        set_error("bs_scene_load_tile: tile_json_path is NULL or empty");
        return 0;
    }
    try {
        fs::path kdir = resolve_knowledge_dir(knowledge_dir);
        KnowledgeLibrary knowledge = kdir.empty() ? KnowledgeLibrary{} : KnowledgeLibrary(kdir);
        auto tile = std::make_unique<CompiledTile>(compile_tile(fs::path(tile_json_path), knowledge));

        auto h = std::make_shared<SierraSceneHandle>();
        h->is_tile = true;
        h->owned_tile = std::move(tile);
        h->scene = &h->owned_tile->scene;
        finalize_scene_handle(*h);
        return register_scene(std::move(h));
    } catch (const std::exception& e) {
        set_error(std::string("bs_scene_load_tile failed: ") + e.what());
        return 0;
    } catch (...) {
        set_error("bs_scene_load_tile failed with unknown exception");
        return 0;
    }
}

void bs_scene_free(uint64_t handle) {
    if (handle == 0) return;
    std::shared_ptr<SierraSceneHandle> dropped;
    {
        std::lock_guard<std::mutex> lock(g_registry_mutex);
        auto it = g_registry.find(handle);
        if (it != g_registry.end()) {
            dropped = std::move(it->second);
            g_registry.erase(it);
        }
    }
}

uint64_t bs_scene_material_count(uint64_t handle) {
    auto h = lookup_scene(handle);
    return h ? static_cast<uint64_t>(h->materials.size()) : 0u;
}

int32_t bs_scene_copy_materials(uint64_t handle, void* out_sierra_mats, uint64_t max_mats) {
    clear_error();
    auto h = lookup_scene(handle);
    if (!h) {
        set_error("bs_scene_copy_materials: invalid handle");
        return -1;
    }
    if (!out_sierra_mats && max_mats > 0) {
        set_error("bs_scene_copy_materials: out_sierra_mats is NULL");
        return -1;
    }
    uint64_t n = std::min<uint64_t>(max_mats, static_cast<uint64_t>(h->materials.size()));
    if (n > 0) {
        std::memcpy(out_sierra_mats, h->materials.data(), static_cast<size_t>(n) * sizeof(BsSierraMaterial));
    }
    return static_cast<int32_t>(n);
}

int32_t bs_scene_default_camera_ex(
    uint64_t handle,
    const char* view_name,
    int32_t width,
    int32_t height,
    float vfov_override_deg,
    double* out_pos3,
    double* out_look3,
    float* out_up3,
    float* out_vfov_deg,
    float* out_gsd_m,
    int32_t* out_ortho)
{
    clear_error();
    auto h = lookup_scene(handle);
    if (!h) {
        set_error("bs_scene_default_camera: invalid handle");
        return -1;
    }

    try {
        std::string_view view = (view_name && view_name[0] != '\0')
                                    ? std::string_view(view_name)
                                    : (h->is_tile ? std::string_view("orbital") : std::string_view("hero"));

        CameraSpec c;
        if (width > 0) c.width = width;
        if (height > 0) c.height = height;
        if (vfov_override_deg > 0.0f && vfov_override_deg < 180.0f) c.vfov_deg = vfov_override_deg;

        if (!h->is_tile) {
            /* Exact 1:1 match to src/cli/main.cpp frame() */
            const AABB& bounds = h->asset_bounds;
            const TerrainHint& hint = h->primary_hint;
            if (!bounds.valid()) {
                set_error("bs_scene_default_camera: nonempty asset bounds required");
                return -1;
            }
            Vec3 target = bounds.center();
            Vec3 eye{0.42f, 1.0f, 0.3f};
            if (view == "nadir") {
                eye = {0.0f, 0.0f, 1.0f};
                c.up = {0.0f, 1.0f, 0.0f};
            } else if (view == "oblique") {
                eye = {-0.8f, -1.0f, 1.12f};
            } else if (view == "closeup") {
                eye = {-0.25f, 1.0f, 0.12f};
            } else if (view != "hero") {
                set_error("Unknown asset view: " + std::string(view));
                return -1;
            }

            if (h->user_asset_count == 1 && (view == "hero" || view == "closeup")) {
                float span = bounds.extent().z;
                target.z = clampf(hint.preferred_target_z, target.z - 0.15f * span, target.z + 0.15f * span);
            }
            eye = normalize(eye);
            Vec3 right = normalize(cross(c.up, eye));
            Vec3 up = cross(eye, right);
            float tan_y = std::tan(deg_to_rad(c.vfov_deg) * 0.5f);
            float tan_x = tan_y * static_cast<float>(c.width) / static_cast<float>(c.height) * c.pixel_aspect;
            float dist = 0.05f;
            float nearest = 0.0f;
            for (int i = 0; i < 8; ++i) {
                Vec3 corner{
                    (i & 1) ? bounds.max.x : bounds.min.x,
                    (i & 2) ? bounds.max.y : bounds.min.y,
                    (i & 4) ? bounds.max.z : bounds.min.z
                };
                Vec3 d = corner - target;
                float fit = std::max(std::abs(dot(d, right)) / tan_x, std::abs(dot(d, up)) / tan_y);
                dist = std::max(dist, dot(d, eye) + 1.12f * fit);
                nearest = std::max(nearest, dot(d, eye));
            }
            if (view == "closeup") {
                dist = std::max(dist * 0.46f, nearest + 0.12f * dist);
            }
            if (view == "hero" && h->user_asset_count == 1) {
                dist = clampf(hint.preferred_camera_dist, dist, 1.18f * dist);
            }
            c.look_at = h->first_asset_pos + Vec3d(target);
            c.position = c.look_at + Vec3d(eye) * dist;
        } else {
            /* Exact 1:1 match to src/cli/sierra_tile.cpp camera_for() */
            const CompiledTile& t = *h->owned_tile;
            Vec2 size = t.max_xy - t.min_xy;
            Vec2 center = (t.max_xy + t.min_xy) * 0.5f;
            float z = t.elevation(center);
            float gsd = std::max(width > 0 ? size.x / static_cast<float>(width) : 0.0f,
                                 height > 0 ? size.y / static_cast<float>(height) : 0.0f);
            if (gsd <= 0.0f) gsd = 0.3f;
            c.width = width > 0 ? width : std::max(1, static_cast<int>(std::round(static_cast<double>(size.x) / gsd)));
            c.height = height > 0 ? height : std::max(1, static_cast<int>(std::round(static_cast<double>(size.y) / gsd)));
            c.look_at = {center.x, center.y, z};

            bool is_orbital = (view == "orbital" || view == "nadir");
            bool is_oblique = (view == "oblique" || view == "hero");
            bool is_street  = (view == "street"  || view == "closeup");
            if (!is_orbital && !is_oblique && !is_street) {
                set_error("Unknown tile view: " + std::string(view));
                return -1;
            }
            if (!is_orbital && vfov_override_deg <= 0.0f) c.vfov_deg = 56.0f;

            if (is_orbital) {
                double altitude = t.sensor_altitude_m.value_or(
                    sensor_altitude_m(t.sensor.profile, t.georef.datum_elevation_m));
                c.position = {center.x, center.y, altitude};
                c.up = {0.0f, 1.0f, 0.0f};
                c.orthographic = true;
                c.gsd_meters = gsd;
                c.sensor_altitude_m = altitude;
            } else if (is_oblique) {
                float span = std::min(size.x, size.y);
                c.position = {center.x + 0.15f * span, center.y - 1.32f * span, z + 1.60f * span};
                if (vfov_override_deg <= 0.0f) {
                    float floor_z = z;
                    for (auto p : t.scene.terrain.positions) floor_z = std::min(floor_z, p.z);
                    Vec3 forward = normalize(c.look_at - c.position).to_float();
                    Vec3 right = normalize(cross(forward, c.up));
                    Vec3 vertical = cross(right, forward);
                    float aspect = static_cast<float>(c.width) / static_cast<float>(c.height) * c.pixel_aspect;
                    float slope = 0.44f;
                    for (float x : {-aspect, aspect}) {
                        for (float y : {-1.0f, 1.0f}) {
                            Vec3 corner = right * x + vertical * y;
                            float lo = 0.0f, hi = slope;
                            for (int i = 0; i < 14; ++i) {
                                float mid = (lo + hi) * 0.5f;
                                Vec3 ray = forward + corner * mid;
                                Vec3 p = c.position.to_float() +
                                         ray * static_cast<float>((floor_z - c.position.z) / ray.z);
                                if (ray.z < 0.0f &&
                                    std::abs(p.x - center.x) < 0.495f * size.x &&
                                    std::abs(p.y - center.y) < 0.495f * size.y) {
                                    lo = mid;
                                } else {
                                    hi = mid;
                                }
                            }
                            slope = lo;
                        }
                    }
                    c.vfov_deg = rad_to_deg(2.0f * std::atan(std::max(0.05f, slope)));
                }
            } else {
                Vec2 eye = {center.x, center.y - 0.22f * size.y};
                float best = std::numeric_limits<float>::infinity();
                for (const auto& object : t.scene.assets) {
                    if (object.asset && object.asset->asset_name == "road" && !object.asset->meshes.empty()) {
                        for (auto p : object.asset->meshes.front().positions) {
                            float d = length(Vec2{p.x, p.y} - center);
                            if (d < best) {
                                best = d;
                                eye = {p.x, p.y};
                            }
                        }
                    }
                }
                c.position = {eye.x, eye.y, t.elevation(eye) + 1.68};
                c.look_at = {eye.x, eye.y + 12.0, c.position.z + 1.5};
                best = std::numeric_limits<float>::infinity();
                for (const auto& object : t.scene.assets) {
                    if (object.asset && object.asset->asset_name == "building" && !object.asset->meshes.empty()) {
                        AABB b;
                        for (auto p : object.asset->meshes.front().positions) b.expand(p);
                        Vec3 tgt = object.world_transform.relative_to({}).transform_point(b.center());
                        float d = length(Vec2{tgt.x, tgt.y} - eye);
                        if (d > 4.0f && d < best) {
                            best = d;
                            c.look_at = Vec3d(tgt);
                        }
                    }
                }
            }
        }

        if (out_pos3) {
            out_pos3[0] = c.position.x;
            out_pos3[1] = c.position.y;
            out_pos3[2] = c.position.z;
        }
        if (out_look3) {
            out_look3[0] = c.look_at.x;
            out_look3[1] = c.look_at.y;
            out_look3[2] = c.look_at.z;
        }
        if (out_up3) {
            out_up3[0] = c.up.x;
            out_up3[1] = c.up.y;
            out_up3[2] = c.up.z;
        }
        if (out_vfov_deg) *out_vfov_deg = c.vfov_deg;
        if (out_gsd_m)    *out_gsd_m    = c.gsd_meters;
        if (out_ortho)    *out_ortho    = c.orthographic ? 1 : 0;
        return 0;
    } catch (const std::exception& e) {
        set_error(std::string("bs_scene_default_camera failed: ") + e.what());
        return -1;
    }
}

int32_t bs_scene_default_camera(
    uint64_t handle,
    const char* view_name,
    double* out_pos3,
    double* out_look3,
    float* out_vfov_deg,
    float* out_gsd_m,
    int32_t* out_ortho)
{
    return bs_scene_default_camera_ex(
        handle, view_name, 0, 0, 0.0f,
        out_pos3, out_look3, nullptr, out_vfov_deg, out_gsd_m, out_ortho);
}

int32_t bs_scene_stats(
    uint64_t handle,
    uint64_t* out_unique_tris,
    uint64_t* out_virtual_tris,
    uint64_t* out_unique_curves,
    uint64_t* out_virtual_curves,
    uint64_t* out_instances)
{
    clear_error();
    auto h = lookup_scene(handle);
    if (!h) {
        set_error("bs_scene_stats: invalid handle");
        return -1;
    }
    if (out_unique_tris)    *out_unique_tris    = h->unique_tris;
    if (out_virtual_tris)   *out_virtual_tris   = h->virtual_tris;
    if (out_unique_curves)  *out_unique_curves  = h->unique_curves;
    if (out_virtual_curves) *out_virtual_curves = h->virtual_curves;
    if (out_instances)      *out_instances      = h->total_instances;
    return 0;
}

int32_t bs_scene_get_desc(uint64_t handle, BsSceneDesc* out_desc) {
    clear_error();
    if (!out_desc) {
        set_error("bs_scene_get_desc: out_desc is NULL");
        return -1;
    }
    auto h = lookup_scene(handle);
    if (!h) {
        set_error("bs_scene_get_desc: invalid handle");
        return -1;
    }
    std::memset(out_desc, 0, sizeof(*out_desc));
    out_desc->materials = h->material_metas.empty() ? nullptr : h->material_metas.data();
    out_desc->material_count = static_cast<uint32_t>(h->material_metas.size());
    out_desc->scene_mat_count = h->scene_mat_count;

    out_desc->meshes = h->meshes.empty() ? nullptr : h->meshes.data();
    out_desc->mesh_count = static_cast<uint32_t>(h->meshes.size());
    out_desc->curves = h->curves.empty() ? nullptr : h->curves.data();
    out_desc->curve_count = static_cast<uint32_t>(h->curves.size());

    out_desc->prototypes = h->prototypes.empty() ? nullptr : h->prototypes.data();
    out_desc->prototype_count = static_cast<uint32_t>(h->prototypes.size());
    out_desc->child_placements = h->child_placements.empty() ? nullptr : h->child_placements.data();
    out_desc->child_placement_count = static_cast<uint32_t>(h->child_placements.size());

    out_desc->root_placements = h->root_placements.empty() ? nullptr : h->root_placements.data();
    out_desc->root_placement_count = static_cast<uint32_t>(h->root_placements.size());
    out_desc->backdrop_placements = h->backdrop_placements.empty() ? nullptr : h->backdrop_placements.data();
    out_desc->backdrop_placement_count = static_cast<uint32_t>(h->backdrop_placements.size());

    out_desc->sample_texture_fn = &sample_texture_cb;
    out_desc->scene_user_ptr = h.get();
    return 0;
}

int32_t bs_scene_sample_texture(
    uint64_t handle,
    uint32_t global_mat_idx,
    float u,
    float v,
    BsTextureSample* out_sample)
{
    auto h = lookup_scene(handle);
    if (!h) return -1;
    return sample_texture_cb(h.get(), global_mat_idx, u, v, out_sample);
}

int32_t bs_scene_export_gpu_primitives(
    uint64_t handle,
    const double* anchor_xyz,
    BsGpuSceneExport* out_export)
{
    clear_error();
    if (!out_export) {
        set_error("bs_scene_export_gpu_primitives: out_export is NULL");
        return -1;
    }
    auto h = lookup_scene(handle);
    if (!h) {
        set_error("bs_scene_export_gpu_primitives: invalid handle");
        return -1;
    }

    const Vec3d anchor{
        anchor_xyz ? anchor_xyz[0] : 0.0,
        anchor_xyz ? anchor_xyz[1] : 0.0,
        anchor_xyz ? anchor_xyz[2] : 0.0
    };

    try {
        std::lock_guard<std::mutex> lock(h->gpu_mutex);
        auto& g = h->gpu;

        if (!g.built) {
            /* Pack unique meshes (all 8 SurfaceAttrs + normals + tangents + uvs + vertex_albedo) */
            g.meshes.reserve(h->meshes.size());
            for (const auto& m : h->meshes) {
                BsGpuMeshDesc md{};
                md.vert_start = g.positions.size() / 3u;
                md.vert_count = m.vertex_count;
                md.tri_start  = g.tri_indices.size() / 3u;
                md.tri_count  = m.tri_count;
                md.default_material   = m.default_material;
                md.default_part       = m.default_part;
                md.has_normals        = m.normals ? 1u : 0u;
                md.has_tangents       = m.tangents ? 1u : 0u;
                md.has_uvs            = m.uvs ? 1u : 0u;
                md.has_attrs          = m.attrs ? 1u : 0u;
                md.has_vertex_albedo  = m.vertex_albedo ? 1u : 0u;
                md.has_face_materials = m.face_materials ? 1u : 0u;
                md.has_face_parts     = m.face_parts ? 1u : 0u;
                md.double_sided       = m.double_sided;
                md.albedo_blend       = m.albedo_blend;

                const size_t nv = static_cast<size_t>(m.vertex_count);
                g.positions.insert(g.positions.end(), m.positions, m.positions + nv * 3u);

                if (m.normals) {
                    g.normals.insert(g.normals.end(), m.normals, m.normals + nv * 3u);
                } else {
                    for (size_t i = 0; i < nv; ++i) {
                        g.normals.push_back(0.0f);
                        g.normals.push_back(0.0f);
                        g.normals.push_back(1.0f);
                    }
                }
                if (m.tangents) {
                    g.tangents.insert(g.tangents.end(), m.tangents, m.tangents + nv * 3u);
                } else {
                    for (size_t i = 0; i < nv; ++i) {
                        g.tangents.push_back(1.0f);
                        g.tangents.push_back(0.0f);
                        g.tangents.push_back(0.0f);
                    }
                }
                if (m.uvs) {
                    g.uvs.insert(g.uvs.end(), m.uvs, m.uvs + nv * 2u);
                } else {
                    g.uvs.insert(g.uvs.end(), nv * 2u, 0.0f);
                }
                if (m.attrs) {
                    g.attrs.insert(g.attrs.end(), m.attrs, m.attrs + nv * 8u);
                } else {
                    for (size_t i = 0; i < nv; ++i) {
                        const float def[8] = {0.0f, 1.0f, 1.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                        g.attrs.insert(g.attrs.end(), def, def + 8);
                    }
                }
                if (m.vertex_albedo) {
                    g.vertex_albedo.insert(g.vertex_albedo.end(), m.vertex_albedo, m.vertex_albedo + nv * 4u);
                } else {
                    g.vertex_albedo.insert(g.vertex_albedo.end(), nv * 4u, 0.0f);
                }

                const size_t nt = static_cast<size_t>(m.tri_count);
                g.tri_indices.insert(g.tri_indices.end(), m.indices, m.indices + nt * 3u);
                if (m.face_materials) {
                    g.tri_face_materials.insert(g.tri_face_materials.end(),
                                                m.face_materials, m.face_materials + nt);
                } else {
                    g.tri_face_materials.insert(g.tri_face_materials.end(), nt, m.default_material);
                }
                if (m.face_parts) {
                    g.tri_face_parts.insert(g.tri_face_parts.end(), m.face_parts, m.face_parts + nt);
                } else {
                    g.tri_face_parts.insert(g.tri_face_parts.end(), nt, m.default_part);
                }

                g.meshes.push_back(md);
            }

            /* Pack unique CurveSets WITHOUT flattening */
            g.curve_sets.reserve(h->curves.size());
            for (const auto& c : h->curves) {
                BsGpuCurveSetDesc cd{};
                cd.vert_start = g.curve_vertices.size() / 4u;
                cd.vert_count = c.vertex_count;
                cd.seg_start  = g.curve_indices.size();
                cd.seg_count  = c.segment_count;
                cd.material   = c.material;
                cd.part       = c.part;
                cd.curve_type = c.curve_type;
                cd.has_tints  = c.vertex_tints ? 1u : 0u;
                cd.has_v      = c.vertex_v ? 1u : 0u;

                const size_t nv = static_cast<size_t>(c.vertex_count);
                g.curve_vertices.insert(g.curve_vertices.end(), c.vertices, c.vertices + nv * 4u);
                if (c.vertex_tints) {
                    g.curve_tints.insert(g.curve_tints.end(), c.vertex_tints, c.vertex_tints + nv);
                } else {
                    g.curve_tints.insert(g.curve_tints.end(), nv, 0.0f);
                }
                if (c.vertex_v) {
                    g.curve_v.insert(g.curve_v.end(), c.vertex_v, c.vertex_v + nv);
                } else {
                    g.curve_v.insert(g.curve_v.end(), nv, 0.0f);
                }
                g.curve_indices.insert(g.curve_indices.end(),
                                       c.indices, c.indices + static_cast<size_t>(c.segment_count));
                g.curve_sets.push_back(cd);
            }

            /* Prototypes */
            g.prototypes.reserve(h->prototypes.size());
            for (const auto& p : h->prototypes) {
                g.prototypes.push_back({
                    p.mesh_start, p.mesh_count,
                    p.curve_start, p.curve_count,
                    p.child_start, p.child_count
                });
            }

            /* Child instances */
            g.child_instances.reserve(h->child_placements.size());
            for (const auto& cp : h->child_placements) {
                BsGpuInstance gi{};
                gi.proto_idx = cp.proto_idx;
                Mat4 xf;
                std::memcpy(xf.m, cp.xf, sizeof(xf.m));
                Mat4 inv = safe_inverse_affine(xf);
                std::memcpy(gi.xf, xf.m, sizeof(gi.xf));
                std::memcpy(gi.inv_xf, inv.m, sizeof(gi.inv_xf));
                gi.state = cp.state;
                g.child_instances.push_back(gi);
            }
        }

        /* Rebase root + backdrop instances to requested anchor_xyz */
        if (!g.built || g.anchor[0] != anchor.x || g.anchor[1] != anchor.y || g.anchor[2] != anchor.z) {
            g.root_instances.clear();
            g.root_instances.reserve(h->root_placements.size() + h->backdrop_placements.size());
            auto emit_root = [&](const BsRootPlacement& rp, uint32_t is_backdrop) {
                BsGpuInstance gi{};
                gi.proto_idx = rp.proto_idx;
                gi.custom_mat_offset = rp.custom_mat_offset;
                gi.custom_mat_count = rp.custom_mat_count;
                gi.is_backdrop = is_backdrop;
                Mat4d wxf;
                std::memcpy(wxf.m, rp.world_xf, sizeof(wxf.m));
                Mat4 xf = wxf.relative_to(anchor);
                Mat4 inv = safe_inverse_affine(xf);
                std::memcpy(gi.xf, xf.m, sizeof(gi.xf));
                std::memcpy(gi.inv_xf, inv.m, sizeof(gi.inv_xf));
                gi.state = rp.state;
                g.root_instances.push_back(gi);
            };
            for (const auto& rp : h->root_placements)     emit_root(rp, 0u);
            for (const auto& rp : h->backdrop_placements) emit_root(rp, 1u);
            g.anchor[0] = anchor.x;
            g.anchor[1] = anchor.y;
            g.anchor[2] = anchor.z;
            g.built = true;
        }

        std::memset(out_export, 0, sizeof(*out_export));
        out_export->total_mesh_verts = g.positions.size() / 3u;
        out_export->positions = g.positions.empty() ? nullptr : g.positions.data();
        out_export->normals = g.normals.empty() ? nullptr : g.normals.data();
        out_export->tangents = g.tangents.empty() ? nullptr : g.tangents.data();
        out_export->uvs = g.uvs.empty() ? nullptr : g.uvs.data();
        out_export->attrs = g.attrs.empty() ? nullptr : g.attrs.data();
        out_export->vertex_albedo = g.vertex_albedo.empty() ? nullptr : g.vertex_albedo.data();

        out_export->total_mesh_tris = g.tri_indices.size() / 3u;
        out_export->tri_indices = g.tri_indices.empty() ? nullptr : g.tri_indices.data();
        out_export->tri_face_materials = g.tri_face_materials.empty() ? nullptr : g.tri_face_materials.data();
        out_export->tri_face_parts = g.tri_face_parts.empty() ? nullptr : g.tri_face_parts.data();

        out_export->total_curve_verts = g.curve_vertices.size() / 4u;
        out_export->curve_vertices = g.curve_vertices.empty() ? nullptr : g.curve_vertices.data();
        out_export->curve_tints = g.curve_tints.empty() ? nullptr : g.curve_tints.data();
        out_export->curve_v = g.curve_v.empty() ? nullptr : g.curve_v.data();
        out_export->total_curve_segs = g.curve_indices.size();
        out_export->curve_indices = g.curve_indices.empty() ? nullptr : g.curve_indices.data();

        out_export->mesh_count = static_cast<uint32_t>(g.meshes.size());
        out_export->meshes = g.meshes.empty() ? nullptr : g.meshes.data();
        out_export->curve_set_count = static_cast<uint32_t>(g.curve_sets.size());
        out_export->curve_sets = g.curve_sets.empty() ? nullptr : g.curve_sets.data();
        out_export->prototype_count = static_cast<uint32_t>(g.prototypes.size());
        out_export->prototypes = g.prototypes.empty() ? nullptr : g.prototypes.data();
        out_export->child_instance_count = static_cast<uint32_t>(g.child_instances.size());
        out_export->child_instances = g.child_instances.empty() ? nullptr : g.child_instances.data();
        out_export->root_instance_count = static_cast<uint32_t>(g.root_instances.size());
        out_export->root_instances = g.root_instances.empty() ? nullptr : g.root_instances.data();

        out_export->material_count = static_cast<uint32_t>(h->materials.size());
        out_export->scene_mat_count = h->scene_mat_count;
        out_export->materials = h->materials.empty() ? nullptr : h->materials.data();
        return 0;
    } catch (const std::exception& e) {
        set_error(std::string("bs_scene_export_gpu_primitives failed: ") + e.what());
        return -1;
    }
}

int32_t bs_scene_export_gpu_tile(
    uint64_t handle,
    const double* anchor_xyz,
    BsGpuTileExport* out_export)
{
    clear_error();
    if (!out_export) {
        set_error("bs_scene_export_gpu_tile: out_export is NULL");
        return -1;
    }
    auto h = lookup_scene(handle);
    if (!h) {
        set_error("bs_scene_export_gpu_tile: invalid handle");
        return -1;
    }
    const Vec3d anchor = anchor_xyz ? Vec3d{anchor_xyz[0], anchor_xyz[1], anchor_xyz[2]} : Vec3d{};
    try {
        std::lock_guard<std::mutex> lock(h->gpu_mutex);
        auto& g = h->gpu_tile;
        if (g.prototypes.empty()) {
            GpuTileCache fresh;
            export_static_tile(*h, fresh);
            g = std::move(fresh);
        }
        const size_t near = h->root_placements.size(), far = h->backdrop_placements.size();
        g.root_instances.resize(near + far);
        parallel_for(near + far, 4096, [&](size_t i) {
            const auto& rp = i < near ? h->root_placements[i] : h->backdrop_placements[i - near];
            Mat4d world;
            std::memcpy(world.m, rp.world_xf, sizeof(world.m));
            auto& gi = g.root_instances[i] = make_gpu_instance(rp.proto_idx, world.relative_to(anchor), rp.state);
            gi.custom_mat_offset = rp.custom_mat_offset;
            gi.custom_mat_count = rp.custom_mat_count;
            gi.is_backdrop = i >= near;
        });

        BsGpuTileExport e{};
        e.mesh_count = static_cast<uint32_t>(g.meshes.size());
        e.meshes = g.meshes.data();
        e.curve_set_count = static_cast<uint32_t>(g.curve_sets.size());
        e.curve_sets = g.curve_sets.data();
        e.prototype_count = static_cast<uint32_t>(g.prototypes.size());
        e.prototypes = g.prototypes.data();
        e.child_instance_count = static_cast<uint32_t>(g.child_instances.size());
        e.child_instances = g.child_instances.data();
        e.root_instance_count = static_cast<uint32_t>(g.root_instances.size());
        e.root_instances = g.root_instances.data();
        e.raster_count = static_cast<uint32_t>(g.rasters.size());
        e.rasters = g.rasters.data();
        e.event_field_count = static_cast<uint32_t>(g.event_fields.size());
        e.event_fields = g.event_fields.data();
        e.material_count = static_cast<uint32_t>(h->materials.size());
        e.materials = h->materials.data();
        e.scene_mat_count = h->scene_mat_count;
        e.texture_count = static_cast<uint32_t>(g.textures.size());
        e.textures = g.textures.data();
        e.material_textures = g.material_textures.data();
        e.page_table = g.page_table.data();
        e.page_table_count = static_cast<uint32_t>(g.page_table.size());
        e.texels = g.texels.data();
        e.page_count = g.page_count;
        e.extra_texels = g.extra_texels.data();
        e.extra_page_count = g.extra_page_count;
        e.anchor[0] = anchor.x;
        e.anchor[1] = anchor.y;
        e.anchor[2] = anchor.z;
        if (h->is_tile) {
            const auto& t = *h->owned_tile;
            e.is_tile = 1u;
            e.seed = t.seed;
            e.bounds_min[0] = t.min_xy.x;
            e.bounds_min[1] = t.min_xy.y;
            e.bounds_max[0] = t.max_xy.x;
            e.bounds_max[1] = t.max_xy.y;
            e.clouds_in_orbital = t.clouds_in_orbital;
        }
        export_atmosphere(h->scene->sky, e.lighting, e.atmosphere);
        *out_export = e;
        return 0;
    } catch (const std::exception& e) {
        set_error(std::string("bs_scene_export_gpu_tile failed: ") + e.what());
        return -1;
    }
}

const char* bs_scene_last_error(void) {
    return g_last_error.c_str();
}

} // extern "C"
