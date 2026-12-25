#include "world_internal.hpp"
#include "parallel.hpp"

#include <dlfcn.h>
#include <malloc.h>
#include <mutex>
#include <utility>

namespace sierra::tile {
namespace {
// Only SDK modules are executable. Survey JSON may name a generator but
// cannot introduce a path to a library in a project or a working directory.
fs::path asset_module(const std::string& name) {
    if (name.empty() || name.find_first_not_of("abcdefghijklmnopqrstuvwxyz0123456789_") != name.npos)
        throw std::runtime_error("Expected an asset module name");
    Dl_info info{};
    if (!dladdr(reinterpret_cast<void*>(&compile_tile), &info) || !info.dli_fname)
        throw std::runtime_error("Cannot locate Big Sky SDK");
    auto lib = fs::canonical(info.dli_fname).parent_path();
    auto assets = lib / "sierra" / "assets";
    if (!fs::is_directory(assets)) assets = lib / "assets";
    return assets / (name + ".so");
}

// Generated materials can own typed resources whose destructors live in
// the module. Keep the code mapped for the lifetime of its scene data.
const LoadedAssetPlugin& generator(const fs::path& path, const std::string& name) {
    static std::mutex mutex;
    static std::map<fs::path, LoadedAssetPlugin> modules;
    std::lock_guard lock(mutex);
    if (auto it = modules.find(path); it != modules.end()) return it->second;
    std::string error;
    auto plugin = LoadedAssetPlugin::load(path.string(), &error);
    if (!plugin.valid()) throw std::runtime_error("Cannot load asset " + name + ": " + error);
    if (plugin.info().api_version != kPluginApiVersion || plugin.info().name != name)
        throw std::runtime_error("Asset API or name mismatch for " + name);
    return modules.emplace(path, std::move(plugin)).first->second;
}

// The tile class of an asset's own semantic class, as an index into semantic_classes.
PartId tile_part(std::string_view cls) {
    auto dot = cls.find('.');
    auto family = cls.substr(0, dot), detail = dot == cls.npos ? std::string_view{} : cls.substr(dot + 1);
    auto any = [&](std::initializer_list<std::string_view> words) {
        return std::any_of(words.begin(), words.end(), [&](auto w) { return detail.find(w) != detail.npos; });
    };
    if (family == "person") return 15;
    if (family == "animal") return 16;
    if (cls.find("solar_panel") != cls.npos) return 9;
    if (family == "building" || family == "structure") {
        if (any({"solar"})) return 9;
        if (detail == "window" || any({"glass", "glazing"})) return 8;
        if (any({"roof", "drainage", "chimney", "hvac", "ventilation", "skylight", "tarpaulin", "antenna", "water_tank"}))
            return 7;
        return family == "building" || any({"wall"}) ? 6 : 13;
    }
    if (family == "road" || family == "ground" || family == "terrain") {
        if (any({"concrete", "paving", "sidewalk", "curb"})) return 14;
        if (any({"asphalt", "marking", "pavement"})) return 5;
        if (family == "road") return any({"surface", "gravel"}) ? 5 : 13;
        if (any({"grass", "turf", "lawn", "understory"})) return 3;
        if (any({"rock"})) return 2;
        return any({"equipment"}) ? 13 : 1;
    }
    if (family == "geology") return any({"bedrock", "boulder", "talus", "cobble", "stone", "rubble"}) ? 2 : 1;
    if (family == "snow") return 1;
    if (family == "water") return any({"tank"}) ? 13 : 4;
    if (family == "shrub" || family == "cactus") return 12;
    if (family == "tree") return any({"foliage", "leaf", "needle", "flower", "fruit", "cone"}) ? 11 : 10;
    if (family == "vegetation") {
        if (any({"shrub"})) return 12;
        if (any({"wood", "branch", "stem", "stump", "root", "trunk", "dead_tree"})) return 10;
        return any({"tree", "foliage"}) ? 11 : 3;
    }
    return family == "crop" ? 3 : 13;
}

void use_tile_parts(AssetGeometry& asset) {
    std::vector<PartId> code;
    for (auto& part : asset.parts) code.push_back(tile_part(part.semantic_class));
    auto remap = [&](PartId& part) { part = part < code.size() ? code[part] : PartId(13); };
    auto surfaces = [&](std::vector<Mesh>& meshes, std::vector<CurveSet>& curves, std::vector<InstanceGroup>& groups) {
        for (auto& m : meshes) {
            remap(m.default_part);
            for (auto& part : m.face_parts) remap(part);
        }
        for (auto& c : curves) remap(c.part);
        for (auto& g : groups)
            for (auto& state : g.states)
                if (state.part_override) remap(state.part_override);
    };
    surfaces(asset.meshes, asset.curves, asset.instances);
    for (auto& p : asset.prototypes) surfaces(p.meshes, p.curves, p.sub_instances);
    asset.parts.clear();
    for (auto name : semantic_classes) asset.parts.push_back({std::string(name), std::string(name)});
}

bool is_vehicle(const std::string& name) { return name == "suburban_vehicle"; }

// Ground that a model draws around itself, for pictures of it alone. A tile has ground of its own.
enum class Carried { No, Loose, Paved };
Carried carried_ground(std::string_view cls) {
    auto dot = cls.find('.');
    auto family = cls.substr(0, dot), detail = dot == cls.npos ? std::string_view{} : cls.substr(dot + 1);
    auto is = [&](std::initializer_list<std::string_view> words) {
        return std::find(words.begin(), words.end(), detail) != words.end();
    };
    if (family == "ground") {
        if (is({"ballast", "cribbing", "equipment", "matting"})) return Carried::No;
        bool paved = is({"asphalt", "concrete", "concrete_pad", "curb", "drain", "driveway", "marking", "path", "pavement",
                         "pavers", "paving", "paving_joint", "road_marking", "sealant", "sidewalk", "tactile_paving",
                         "wheel_stop"});
        return paved ? Carried::Paved : Carried::Loose;
    }
    if (family == "terrain") return Carried::Loose;
    if (family == "road") {
        bool paved = is({"asphalt", "curb", "curb_ramp", "gravel", "marking", "pavement", "sidewalk", "surface", "wheel_stop"});
        return paved ? Carried::Paved : Carried::No;
    }
    // Open water belongs to the tile. Tanks, basins and pools hold their own.
    if (family == "water") {
        bool open = is({"canal", "flood", "foam", "marine", "ocean", "pond", "reservoir", "river", "runoff", "stream", "surf",
                        "surface", "tidal"});
        return open ? Carried::Loose : Carried::No;
    }
    return cls == "path.surface" ? Carried::Paved : Carried::No;
}

// Surfaces that belong to the object after all: an earthwork, or a slab that something stands on.
struct Kept {
    std::string_view asset, part; // an empty part is every part
    float above = -INFINITY;      // keeps only the pieces that lie higher than this
};
constexpr Kept kKept[] = {
    // Earthworks, landforms and laid courts
    {"alluvial_dry_wash_gully", ""},
    {"alpine_ice_serac_block", ""},
    {"canal_lock_miter_gate", ""},
    {"coastal_sea_oats_dune", ""},
    {"columnar_basalt_cliff_face", ""},
    {"concrete_box_girder_span", ""},
    {"concrete_culvert", ""},
    {"concrete_planter_bench_bay", ""},
    {"concrete_spillway_chute", ""},
    {"concrete_spillway_gate_bay", ""},
    {"concrete_tunnel_portal", ""},
    {"construction_excavation_trench", ""},
    {"corrugated_steel_arch_culvert", ""},
    {"frozen_pond_ice_hummock", ""},
    {"hardened_aircraft_shelter", ""},
    {"inground_swimming_pool", ""},
    {"irrigation_canal_headgate", ""},
    {"landslide_headscarp_slump", ""},
    {"permafrost_patterned_mound", ""},
    {"red_sandstone_hoodoo_butte", ""},
    {"river_cobble_gravel_bar", ""},
    {"sinkhole_collapse_pit", ""},
    {"small_hydro_penstock_powerhouse", ""},
    {"stormwater_detention_outfall", ""},
    {"talus_scree_boulder_fan", ""},
    {"tennis_court_enclosure", ""},
    {"tidal_mudflat_driftwood_bank", ""},
    // Raised slabs, fill and spoil
    {"aeration_treatment_basin", "Biological froth"},
    {"aeration_treatment_basin", "Stone apron"},
    {"backup_diesel_generator_enclosure", "Equipment pad"},
    {"big_box_retail_store", "Sidewalk"},
    {"bike_share_dock_station", "Concrete island"},
    {"bike_share_dock_station", "Granite curb"},
    {"brick_townhouse_row", "Paving"},
    {"bus_transit_shelter", "Granite curb"},
    {"bus_transit_shelter", "Platform slabs"},
    {"bus_transit_shelter", "Tactile warning strip"},
    {"coastal_breakwater_tetrapods", "Granite armour stone"},
    {"coastal_seawall_revetment", "Beach"},
    {"colonial_two_story_house", "Drive and walks"},
    {"combined_cycle_turbine_hall", "Concrete slab pad"},
    {"commercial_modular", "Paving and curb"},
    {"commercial_trash_compactor_corral", "Stained apron and floor"},
    {"concrete_batching_plant", "Stockpiled aggregate"},
    {"concrete_brutalist_office", "Concrete terrace"},
    {"concrete_quay_bollard_fender", "Lee revetment"},
    {"corner_brick_shopfront", "Sidewalk and curb"},
    {"courtyard_apartment_complex", "Paving"},
    {"covered_wooden_bridge", "Gravel approaches"},
    {"drive_thru_restaurant", "Sidewalk, curbs and patio"},
    {"elementary_school_wing", "Walks and paving"},
    {"ev_fast_charging_station", "Kerbed concrete island"},
    {"fire_hydrant_curb_assembly", "Concrete sidewalk"},
    {"fire_hydrant_curb_assembly", "Granite kerb"},
    {"flood_sandbag_levee_wall", "Fill sand"},
    {"floating_roof_oil_tank", "Containment berm"},
    {"gabion_wire_retaining_wall", "Retained embankment"},
    {"gas_station_canopy", "Raised pump islands"},
    {"glass_curtain_office_tower", "Granite plaza"},
    {"granite_outcrop", "Pocket soil"},
    {"hesco_bastion_barrier_wall", "Spilled aggregate", .3f},
    {"hyperbolic_cooling_tower", "Circulating water"},
    {"karst_limestone_outcrop", "Grike soil"},
    {"karst_limestone_outcrop", "Rendzina soil"},
    {"manufactured_mobile_home", "Patio slab"},
    {"mediterranean_stone_house", "Stone terrace"},
    {"midrise_residential_tower", "Paving"},
    {"military_checkpoint_gatehouse", "Kerbs and guard island"},
    {"modern_flat_roof_home", "Drive and walks"},
    {"municipal_library", "Walks and paving"},
    {"ornamental_downtown_lamp_post", "Herringbone pavers"},
    {"ornamental_downtown_lamp_post", "Granite curb"},
    {"outdoor_cafe_patio_set", "Herringbone pavers"},
    {"outdoor_cafe_patio_set", "Concrete edge band"},
    {"passenger_jetway_boarding_bridge", "Concrete stand"},
    {"pedestrian_plaza_fountain", "Coins and leaves", .3f},
    {"pedestrian_plaza_fountain", "Radial granite setts"},
    {"picnic_table_shelter_pavilion", "Jointed concrete slab"},
    {"ranch_house", "Drive and walks"},
    {"roadside_motel_block", "Walks and curbs"},
    {"silage_bunker_trench", "Bunker floor and apron"},
    {"steel_bollards_curb_ramp", "Broom-finished sidewalk"},
    {"steel_bollards_curb_ramp", "Flared kerb ramp"},
    {"steel_bollards_curb_ramp", "Granite kerb stones"},
    {"steel_truss_highway_bridge", "Asphalt wearing course"},
    {"steel_truss_highway_bridge", "Lane markings"},
    {"stone_retaining_wall_segment", "Retained embankment"},
    {"storm_drain_curb_inlet", "Curb"},
    {"storm_drain_curb_inlet", "Sidewalk"},
    {"strip_mall_storefront", "Sidewalk and curb"},
    {"suburban_duplex_house", "Paving"},
    {"suburban_fire_station", "Walks and paving"},
};

// Whether a carried piece goes, from its height range in the model's frame. Paving that rises past a kerb is a
// terrace or a flight of steps, and earth up on a storey is a roof garden.
bool stripped(Carried kind, float bottom, float top, float keep_above) {
    if (kind == Carried::No || bottom > keep_above) return false;
    return kind == Carried::Paved ? top <= .35f : bottom < 3;
}

struct Range {
    float lo = INFINITY, hi = -INFINITY;
    void add(float z) {
        lo = std::min(lo, z);
        hi = std::max(hi, z);
    }
};

// Drop the marked faces and the vertices that only they used.
void drop_faces(Mesh& m, const std::vector<uint8_t>& drop) {
    std::vector<uint32_t> remap(m.positions.size(), ~0u), source;
    size_t kept = 0;
    for (size_t f = 0; f < drop.size(); ++f) {
        if (drop[f]) continue;
        for (int k = 0; k < 3; ++k) {
            uint32_t i = m.indices[3 * f + k];
            if (remap[i] == ~0u) {
                remap[i] = uint32_t(source.size());
                source.push_back(i);
            }
            m.indices[3 * kept + k] = remap[i];
        }
        if (!m.face_materials.empty()) m.face_materials[kept] = m.face_materials[f];
        if (!m.face_parts.empty()) m.face_parts[kept] = m.face_parts[f];
        ++kept;
    }
    m.indices.resize(3 * kept);
    if (!m.face_materials.empty()) m.face_materials.resize(kept);
    if (!m.face_parts.empty()) m.face_parts.resize(kept);
    auto pack = [&](auto& data) {
        if (data.empty()) return;
        std::remove_reference_t<decltype(data)> packed;
        packed.reserve(source.size());
        for (auto i : source) packed.push_back(data[i]);
        data = std::move(packed);
    };
    pack(m.positions);
    pack(m.normals);
    pack(m.tangents);
    pack(m.uvs);
    pack(m.attrs);
    pack(m.vertex_albedo);
}

// Seedlings and brush that a tree model sets around its trunk. They stand on the terrain, each at its own height, so
// they leave the model for a prototype of this name that nothing in it places.
constexpr std::string_view kCompanions = "companions";

// Where several leafy pieces spring from one point on the ground, away from the trunk, they are a young plant built from
// the fronds of the crown. Points are rounded to 5 mm.
using Spot = std::array<long, 3>;
Vec3 origin(const Mat4& xf) { return {xf.m[3], xf.m[7], xf.m[11]}; }
Spot spot(const Mat4& xf) {
    Vec3 p = origin(xf);
    return {std::lround(200 * p.x), std::lround(200 * p.y), std::lround(200 * p.z)};
}
template <class Leafy> std::map<Spot, int> sprouts(const AssetGeometry& asset, Leafy leafy) {
    std::map<Spot, int> count;
    for (auto& g : asset.instances)
        for (size_t i = 0; i < g.count(); ++i) {
            Vec3 at = origin(g.transforms[i]);
            if (at.z < .3f && length(Vec2{at.x, at.y}) > 1 && leafy(g, i)) ++count[spot(g.transforms[i])];
        }
    std::erase_if(count, [](auto& entry) { return entry.second < 3; });
    return count;
}

// Move them out of `asset`. A stem drawn as a strand of the model takes along the sprays that grow on it. `box` gives
// the extent of an instance, or nothing for a piece of the tree itself.
template <class Box>
void gather_companions(AssetGeometry& asset, Prototype& companions, const std::map<Spot, int>& young, Box box) {
    constexpr float kMound = 1; // the ground a model draws rolls by less than this, and epiphytes sit higher
    struct Stem {
        Vec3 foot;
        float height;
        Prototype plant;
    };
    std::vector<Stem> stems;
    for (auto& c : asset.curves) {
        if (c.part >= asset.parts.size() || !asset.parts[c.part].semantic_class.starts_with("vegetation.")) continue;
        if (c.type != CurveSet::CurveType::RoundBSpline || c.indices.empty()) continue;
        CurveSet rest = c;
        rest.vertices.clear(), rest.indices.clear(), rest.vertex_tints.clear(), rest.vertex_v.clear();
        // Segments of one strand start at successive vertices.
        for (size_t i = 0, j; i < c.indices.size(); i = j) {
            for (j = i + 1; j < c.indices.size() && c.indices[j] == c.indices[j - 1] + 1;) ++j;
            uint32_t first = c.indices[i], last = c.indices[j - 1] + 3;
            Vec3 foot = c.vertices[first].xyz(), tip = c.vertices[last].xyz();
            CurveSet* to = &rest;
            Vec3 shift;
            if (foot.z < kMound && tip.z - foot.z > .15f) {
                auto& stem = stems.emplace_back(Stem{foot, tip.z - foot.z,
                        {.name = "Companion", .meshes = {}, .curves = {}, .sub_instances = {}}});
                to = &stem.plant.curves.emplace_back(rest);
                to->vertices.clear(), to->indices.clear(), to->vertex_tints.clear(), to->vertex_v.clear();
                shift = foot;
            }
            uint32_t base = uint32_t(to->vertices.size());
            for (uint32_t k = first; k <= last; ++k) {
                Vec4 p = c.vertices[k];
                to->vertices.push_back({p.x - shift.x, p.y - shift.y, p.z - shift.z, p.w});
                if (k < c.vertex_tints.size()) to->vertex_tints.push_back(c.vertex_tints[k]);
                if (k < c.vertex_v.size()) to->vertex_v.push_back(c.vertex_v[k]);
            }
            for (size_t k = i; k < j; ++k) to->indices.push_back(base + c.indices[k] - first);
        }
        c = std::move(rest);
    }
    std::erase_if(asset.curves, [](auto& c) { return c.indices.empty(); });

    std::map<Spot, size_t> clumps; // index into `stems`
    for (auto& [where, _] : young) {
        clumps[where] = stems.size();
        Vec3 foot{where[0] / 200.f, where[1] / 200.f, where[2] / 200.f};
        stems.push_back({foot, 0, {.name = "Companion", .meshes = {}, .curves = {}, .sub_instances = {}}});
    }

    for (auto& g : asset.instances) {
        InstanceGroup alone{.prototype_index = g.prototype_index, .transforms = {}, .states = {}};
        size_t kept = 0;
        for (size_t i = 0; i < g.count(); ++i) {
            AABB extent = box(g, i);
            Mat4 xf = g.transforms[i];
            Vec3 at = origin(xf);
            Stem* nearest = nullptr;
            float best = .35f;
            if (extent.valid())
                for (auto& stem : stems) {
                    float d = length(Vec2{at.x - stem.foot.x, at.y - stem.foot.y});
                    if (d < best && at.z - stem.foot.z < 1.3f * stem.height) best = d, nearest = &stem;
                }
            else if (auto clump = clumps.find(spot(xf)); clump != clumps.end())
                nearest = &stems[clump->second];
            if (nearest) {
                auto& groups = nearest->plant.sub_instances;
                if (groups.empty() || groups.back().prototype_index != g.prototype_index)
                    groups.push_back({.prototype_index = g.prototype_index, .transforms = {}, .states = {}});
                groups.back().add(Mat4::translation(-nearest->foot) * xf, g.states[i]);
            } else if (extent.valid() && extent.min.z < kMound && extent.extent().z > .15f && !g.states[i].part_override) {
                alone.add(xf, g.states[i]); // Epiphytes stay up in the crown.
            } else {
                g.transforms[kept] = xf;
                g.states[kept++] = g.states[i];
            }
        }
        g.transforms.resize(kept);
        g.states.resize(kept);
        if (alone.count()) companions.sub_instances.push_back(std::move(alone));
    }
    std::erase_if(asset.instances, [](auto& g) { return !g.count(); });
    for (auto& stem : stems) {
        InstanceGroup g{.prototype_index = asset.add_prototype(std::move(stem.plant)), .transforms = {}, .states = {}};
        g.add(Mat4::translation(stem.foot));
        companions.sub_instances.push_back(std::move(g));
    }
}

void strip_ground(AssetGeometry& asset, std::string_view name) {
    struct Rule {
        Carried kind = Carried::No;
        float keep_above = INFINITY;
        bool water = false;
    };
    // Orchard trees count as crops.
    const bool tree = asset.category.starts_with("vegetation") && !asset.category.starts_with("vegetation.deadwood") &&
                      std::any_of(asset.parts.begin(), asset.parts.end(),
                              [](auto& part) { return part.semantic_class == "tree.trunk"; });
    const bool towering = tree && geom_ops::compute_asset_bounds(asset).max.z > 8;
    std::vector<Rule> rules;
    for (auto& part : asset.parts) {
        Rule rule{carried_ground(part.semantic_class)};
        // An orchard's drip line rests on the berm that goes.
        if (tree && part.semantic_class == "infrastructure.pipe") rule.kind = Carried::Loose;
        for (auto& kept : kKept)
            if (kept.asset == name && (kept.part.empty() || kept.part == part.name)) rule.keep_above = kept.above;
        rule.water = part.semantic_class.starts_with("water.");
        rules.push_back(rule);
    }
    auto rule = [&](PartId part) { return part < rules.size() ? rules[part] : Rule{}; };

    // How high the loose ground stood that has gone, on a grid of quarter metres.
    std::map<std::pair<int, int>, float> removed;
    auto cell = [](float x) { return int(std::floor(4 * x)); };

    // Faces that touch form one piece, so that a slab goes or stays with its edges.
    auto prune_mesh = [&](Mesh& m, bool in_place) {
        size_t faces = m.triangle_count();
        auto part = [&](size_t f) { return m.face_parts.empty() ? m.default_part : m.face_parts[f]; };
        std::vector<uint8_t> drop(faces);
        bool any = false;
        // The karst contour shares vertices between rock and grike soil.
        // A disconnected lobe wholly above grade has no support.
        bool bedrock = in_place && name == "karst_limestone_outcrop" && m.default_part < asset.parts.size() &&
                       asset.parts[m.default_part].semantic_class == "geology.bedrock";
        for (size_t f = 0; f < faces; ++f) any |= drop[f] = bedrock || rule(part(f)).kind != Carried::No;
        if (!any) return;
        if (in_place) {
            std::vector<uint32_t> root(m.positions.size());
            for (size_t i = 0; i < root.size(); ++i) root[i] = uint32_t(i);
            auto find = [&](uint32_t i) {
                while (root[i] != i) i = root[i] = root[root[i]];
                return i;
            };
            // Flat shading splits the vertices of an edge, so corners meet by position and part.
            std::map<std::tuple<PartId, float, float, float>, uint32_t> corners;
            for (size_t f = 0; f < faces; ++f) {
                if (!drop[f]) continue;
                for (int k = 0; k < 3; ++k) {
                    uint32_t i = m.indices[3 * f + k];
                    if (!bedrock) {
                        Vec3 p = m.positions[i];
                        auto [it, fresh] = corners.try_emplace({part(f), p.x, p.y, p.z}, i);
                        if (!fresh) root[find(i)] = find(it->second);
                    }
                    root[find(i)] = find(m.indices[3 * f]);
                }
            }
            std::unordered_map<uint32_t, Range> pieces;
            for (size_t f = 0; f < faces; ++f)
                if (drop[f])
                    for (int k = 0; k < 3; ++k) pieces[find(m.indices[3 * f])].add(m.positions[m.indices[3 * f + k]].z);
            for (size_t f = 0; f < faces; ++f)
                if (drop[f]) {
                    auto z = pieces[find(m.indices[3 * f])];
                    if (bedrock) {
                        drop[f] = z.lo > 0;
                        continue;
                    }
                    drop[f] = stripped(rule(part(f)).kind, z.lo, z.hi, rule(part(f)).keep_above);
                    // Nothing lies on water, whose planes can be hundreds of metres wide.
                    if (!drop[f] || rule(part(f)).kind != Carried::Loose || rule(part(f)).water) continue;
                    AABB box;
                    for (int k = 0; k < 3; ++k) box.expand(m.positions[m.indices[3 * f + k]]);
                    for (int y = cell(box.min.y); y <= cell(box.max.y); ++y)
                        for (int x = cell(box.min.x); x <= cell(box.max.x); ++x) {
                            auto [it, fresh] = removed.try_emplace({x, y}, box.max.z);
                            if (!fresh) it->second = std::max(it->second, box.max.z);
                        }
                }
        }
        drop_faces(m, drop);
    };
    auto prune_curves = [&](std::vector<CurveSet>& curves, bool in_place) {
        std::erase_if(curves, [&](const CurveSet& c) {
            auto r = rule(c.part);
            if (r.kind == Carried::No || !in_place) return r.kind != Carried::No;
            Range z;
            for (Vec4 p : c.vertices) z.add(p.z);
            return stripped(r.kind, z.lo, z.hi, r.keep_above);
        });
    };

    auto fruit = [&](PartId part) {
        if (part >= asset.parts.size()) return false;
        std::string_view cls = asset.parts[part].semantic_class;
        return cls.ends_with(".cone") || cls.ends_with(".fruit") || cls.ends_with(".pod") || cls.ends_with(".nut") ||
               cls.ends_with(".acorn") || cls.ends_with(".seed");
    };
    auto shed = [&](PartId part) {
        if (part >= asset.parts.size()) return false;
        std::string_view cls = asset.parts[part].semantic_class;
        return cls.starts_with("tree.") && cls != "tree.trunk" && cls != "tree.root" && cls != "tree.bark";
    };
    auto companion = [&](PartId part) {
        return part < asset.parts.size() && asset.parts[part].semantic_class.starts_with("vegetation.");
    };
    // What a tree has dropped lies on the litter, as far out as the crown reaches. A bough that droops to the ground stays.
    auto dropped = [&](const AABB& box, bool is_fruit, bool is_shed) {
        if (!tree || !box.valid() || box.max.z > .6f) return false;
        float out = length(Vec2{box.center().x, box.center().y});
        return is_fruit || (is_shed && box.min.z < .15f && ((towering && out > 1.5f) || (out > .45f && box.max.z < .35f)));
    };
    // A prototype made of carried ground alone goes or stays with each placement. Any other loses its carried faces.
    struct Kind {
        bool known = false, solid = false, pinned = false;
        bool fruit = true, shed = true; // cones, pods and nuts alone, and with twigs and leaves
        bool plant = true;              // one that grows beside the tree
        Rule rule;
        AABB box;
    };
    auto& protos = asset.prototypes;
    std::vector<Kind> kinds(protos.size());
    auto classify = [&](auto&& self, uint32_t index) -> Kind& {
        auto& kind = kinds.at(index);
        if (kind.known) return kind;
        kind.known = true;
        auto meet = [&](Rule r) {
            kind.solid |= r.kind == Carried::No;
            if (r.kind != Carried::No && (kind.rule.kind != Carried::Loose)) kind.rule = r;
        };
        auto& p = protos[index];
        for (auto& m : p.meshes) {
            auto part = [&](PartId id) {
                meet(rule(id));
                kind.fruit &= fruit(id);
                kind.shed &= shed(id);
                kind.plant &= companion(id);
            };
            if (m.face_parts.empty()) part(m.default_part);
            else std::for_each(m.face_parts.begin(), m.face_parts.end(), part);
            for (Vec3 v : m.positions) kind.box.expand(v);
        }
        for (auto& c : p.curves) {
            meet(rule(c.part));
            kind.fruit &= fruit(c.part);
            kind.shed &= shed(c.part);
            kind.plant &= companion(c.part);
            for (Vec4 v : c.vertices) kind.box.expand(v.xyz());
        }
        for (auto& g : p.sub_instances) {
            auto& child = self(self, g.prototype_index);
            kind.solid |= child.solid;
            kind.fruit &= child.fruit;
            kind.shed &= child.shed;
            kind.plant &= child.plant;
            if (!child.solid) meet(child.rule);
            for (auto& xf : g.transforms) kind.box.expand(child.box.transformed(xf));
        }
        return kind;
    };
    std::map<Spot, int> young;
    if (tree) young = sprouts(asset, [&](const InstanceGroup& g, size_t i) {
        auto part = g.states[i].part_override;
        return part ? shed(part) : classify(classify, g.prototype_index).shed;
    });
    auto prune_groups = [&](std::vector<InstanceGroup>& groups, bool in_place) {
        for (auto& g : groups) {
            auto& kind = classify(classify, g.prototype_index);
            size_t kept = 0;
            for (size_t i = 0; i < g.count(); ++i) {
                auto override = g.states[i].part_override;
                Rule r = override ? rule(override) : kind.solid ? Rule{} : kind.rule;
                AABB box = kind.box.transformed(g.transforms[i]);
                if (in_place && !young.contains(spot(g.transforms[i])) &&
                    dropped(box, override ? fruit(override) : kind.fruit, override ? shed(override) : kind.shed))
                    continue;
                if (r.kind != Carried::No) {
                    if (!in_place || stripped(r.kind, box.min.z, box.max.z, r.keep_above)) continue;
                }
                kind.pinned |= override != 0 || !kind.solid;
                g.transforms[kept] = g.transforms[i];
                g.states[kept++] = g.states[i];
            }
            g.transforms.resize(kept);
            g.states.resize(kept);
        }
        std::erase_if(groups, [](auto& g) { return !g.count(); });
    };

    for (auto& m : asset.meshes) prune_mesh(m, true);
    std::erase_if(asset.meshes, [](auto& m) { return m.empty(); });
    prune_curves(asset.curves, true);
    prune_groups(asset.instances, true);
    // Stones, stalks and cones that lay on the lost ground come down with it.
    const bool plants = asset.category.starts_with("vegetation");
    for (auto& g : asset.instances) {
        auto& kind = kinds[g.prototype_index];
        for (auto& xf : g.transforms) {
            AABB box = kind.box.transformed(xf);
            if (!box.valid() || (!plants && box.extent().z > 1.5f) || young.contains(spot(xf))) continue;
            auto it = removed.find({cell(box.center().x), cell(box.center().y)});
            if (it == removed.end() || it->second < .03f || std::abs(box.min.z - it->second) > .15f + .3f *
                    box.extent().z) continue;
            xf.m[11] -= std::max(0.f, std::min(it->second, box.min.z + .15f * box.extent().z));
        }
    }
    std::vector<uint8_t> used;
    Prototype companions{.name = std::string(kCompanions), .meshes = {}, .curves = {}, .sub_instances = {}};
    if (tree) gather_companions(asset, companions, young, [&](const InstanceGroup& g, size_t i) {
        auto& kind = kinds[g.prototype_index];
        auto part = g.states[i].part_override;
        return (part ? companion(part) : kind.plant) ? kind.box.transformed(g.transforms[i]) : AABB{};
    });
    kinds.resize(protos.size());
    used.resize(protos.size());
    // Parents before children: only what is still placed gets pruned, and the rest frees its memory.
    auto reach = [&](auto&& self, const std::vector<InstanceGroup>& groups) -> void {
        for (auto& g : groups) {
            if (std::exchange(used[g.prototype_index], 1)) continue;
            auto& p = protos[g.prototype_index];
            if (!kinds[g.prototype_index].pinned) {
                for (auto& m : p.meshes) prune_mesh(m, false);
                std::erase_if(p.meshes, [](auto& m) { return m.empty(); });
                prune_curves(p.curves, false);
                prune_groups(p.sub_instances, false);
            }
            self(self, p.sub_instances);
        }
    };
    reach(reach, asset.instances);
    reach(reach, companions.sub_instances);
    for (size_t i = 0; i < protos.size(); ++i)
        if (!used[i]) protos[i] = {.name = protos[i].name, .meshes = {}, .curves = {}, .sub_instances = {}};
    if (!companions.sub_instances.empty()) protos.push_back(std::move(companions));
}

std::string companion_key(const AssetGeometry& tree, const InstanceGroup& g) {
    std::ostringstream key;
    key << "companion " << &tree << ' ' << g.prototype_index;
    return key.str();
}

// Give every kind of companion of a tree a model of its own, and leave their places behind.
void split_companions(PropDraft& draft) {
    auto& tree = *draft.model;
    if (tree.prototypes.empty() || tree.prototypes.back().name != kCompanions) return;
    for (auto& g : tree.prototypes.back().sub_instances) {
        auto& asset = *draft.companions.emplace_back(companion_key(tree, g), std::make_unique<AssetGeometry>()).second;
        asset.asset_name = tree.asset_name + " companion";
        asset.category = "vegetation.companion";
        asset.parts = tree.parts;
        asset.custom_materials = tree.custom_materials;
        auto copy = [&](auto&& self, uint32_t index) -> uint32_t {
            Prototype proto = tree.prototypes[index];
            for (auto& child : proto.sub_instances) child.prototype_index = self(self, child.prototype_index);
            return asset.add_prototype(std::move(proto));
        };
        // Its pieces go straight into the model, which leaves a level of nesting for them.
        Prototype plant = tree.prototypes[g.prototype_index];
        for (auto& child : plant.sub_instances) child.prototype_index = copy(copy, child.prototype_index);
        asset.meshes = std::move(plant.meshes);
        asset.curves = std::move(plant.curves);
        asset.instances = std::move(plant.sub_instances);
        asset.bounds = geom_ops::compute_asset_bounds(asset);
    }
}
} // namespace

void read_props(Builder& b, const Value& root) {
    for (auto& v : Fields(root, "").list("props")) {
        auto& options = b.prop_options[v.instance_id()];
        options.own_ground = v.flag("own_ground", false);
        if (!v.has("seat")) continue;
        auto seat = v.child("seat", {"sink_m", "collar"});
        options.seat_sink_m = seat.number_or("sink_m", 0.f, 0);
        options.seat_collar = seat.number_or("collar", 0.f, 0, 1);
    }
}

namespace {
// Props with the same module, seed, parameters, environment, part scheme and ground share one model.
struct PropRecipe {
    std::string name, key;
    Seed seed;
    AssetParams params;
    EnvState env;
    bool semantic, own_ground;
};

PropRecipe prop_recipe(const Builder& builder, const Value& v) {
    const auto name = v.at("plugin").as<std::string>();
    int variant = v.get("variant", 0);
    auto seed = v.find("seed") ? Seed::from_u64(v.at("seed").number<uint64_t>()) : Seed::from_string(name).child(variant);
    AssetParams params;
    if (is_vehicle(name)) {
        constexpr std::pair<const char*, const char*> styles[] = {
            {"sedan", "silver"}, {"suv", "white"}, {"pickup", "slate_blue"},
            {"sedan", "crimson"}, {"suv", "charcoal"}, {"van", "white"}};
        const auto& [type, paint] = styles[uint32_t(variant) % std::size(styles)];
        params.strings = {{"style", type}, {"paint_preset", paint}};
        params.scalars = {{"parking_pad", 0}, {"wheel_turn_deg", 0}};
    }
    for (auto& [key, value] : v.object("params").as<Value::Object>()) {
        params.strings.erase(key);
        params.scalars.erase(key);
        if (auto text = std::get_if<std::string>(&value.data)) params.strings[key] = *text;
        else if (auto flag = std::get_if<bool>(&value.data)) params.scalars[key] = *flag;
        else if (std::holds_alternative<json::Number>(value.data)) params.scalars[key] = value.number<float>();
        else throw std::runtime_error("Prop parameter " + key + " must be a number, string or boolean");
    }
    EnvState env;
    const std::map<std::string_view, float*> fields{
        {"age", &env.age}, {"moisture", &env.moisture}, {"weathering", &env.weathering}, {"season", &env.season},
        {"burn_severity", &env.burn_severity}, {"wind_damage", &env.wind_damage}, {"snow_depth", &env.snow_load}};
    for (auto& [key, value] : v.object("env").as<Value::Object>()) {
        auto field = fields.find(key);
        if (field == fields.end()) throw std::runtime_error("Unknown prop env field " + key);
        float x = value.number<float>();
        if (!(x >= 0 && x <= 1)) throw std::runtime_error("Prop env " + key + " must lie between 0 and 1");
        *field->second = x;
    }
    bool semantic = v.get("preserve_parts", false);

    auto options = builder.prop_options.find(v.at("instance_id").number<uint32_t>());
    bool own_ground = options != builder.prop_options.end() && options->second.own_ground;

    std::ostringstream key;
    key << name << ' ' << seed.value << ' ' << semantic << ' ' << own_ground << std::hexfloat;
    for (auto& [_, field] : fields) key << ' ' << *field;
    for (auto& [k, x] : std::map(params.scalars.begin(), params.scalars.end())) key << " n" << std::quoted(k) << x;
    for (auto& [k, x] : std::map(params.strings.begin(), params.strings.end())) key << " s" << std::quoted(k) << std::quoted(x);
    return {name, key.str(), seed, std::move(params), env, semantic, own_ground};
}

PropDraft draft_model(const PropRecipe& r) {
    PropDraft draft{.module = asset_module(r.name), .model = std::make_unique<AssetGeometry>()};
    const auto& plugin = generator(draft.module, r.name);
    auto& model = *draft.model;
    model.asset_name = r.name;
    if (!plugin.generate(r.seed, r.params, r.env, model)) throw std::runtime_error("Asset generation failed for " + r.name);
    if (model.category.empty()) model.category = plugin.info().category;
    if (!r.own_ground) strip_ground(model, r.name);
    model.bounds = geom_ops::compute_asset_bounds(model);
    if (!model.bounds.valid()) throw std::runtime_error("Empty asset " + r.name);
    draft.contact = contact_boxes(model); // while the parts still say what is a root
    if (r.semantic) use_tile_parts(model);
    split_companions(draft);
    return draft;
}
} // namespace

void draft_models(Builder& builder, std::span<const Value> props) {
    std::vector<std::pair<PropRecipe, PropDraft*>> work;
    std::atomic<bool> failed = false;
    for (auto& v : props) {
        try {
            auto recipe = prop_recipe(builder, v);
            if (builder.props.contains(recipe.key)) continue;
            auto [it, fresh] = builder.drafts.try_emplace(recipe.key);
            if (fresh) work.emplace_back(std::move(recipe), &it->second);
        } catch (const std::exception&) {
            break; // prop_model reports it when the tile gets there
        }
    }
    // Large blocks get pages of their own meanwhile. In the heaps that glibc keeps for each thread, the room that every
    // model leaves behind would add up to half the size of the scene. Afterwards the limits are those that glibc
    // arrives at by itself once blocks of that size have come and gone.
    mallopt(M_MMAP_THRESHOLD, 128 << 10);
    const bool geometry_only = geom_ops::GeometryOnlyScope::active();
    parallel_for(work.size(), [&](size_t i) {
        if (failed) return; // the tile stops there, and prop_model builds what it still needs before
        geom_ops::GeometryOnlyScope scope(geometry_only);
        auto& [recipe, draft] = work[i];
        try {
            *draft = draft_model(recipe);
        } catch (...) {
            draft->error = std::current_exception();
            failed = true;
        }
    });
    mallopt(M_MMAP_THRESHOLD, 32 << 20);
    mallopt(M_TRIM_THRESHOLD, 64 << 20);
}

AssetGeometry& prop_model(Builder& builder, const Value& v) {
    auto recipe = prop_recipe(builder, v);
    auto& model = builder.props[recipe.key];
    if (model) return *model;
    PropDraft draft;
    if (auto ahead = builder.drafts.extract(recipe.key)) draft = std::move(ahead.mapped());
    if (draft.error) std::rethrow_exception(draft.error);
    if (!draft.model) draft = draft_model(recipe);
    auto& t = builder.tile;
    model = t.prototypes.emplace_back(std::move(draft.model)).get();
    builder.contacts[model] = std::move(draft.contact);
    for (auto& [key, companion] : draft.companions) builder.props[key] = t.prototypes.emplace_back(std::move(companion)).get();
    if (std::find(t.inputs.begin(), t.inputs.end(), draft.module) == t.inputs.end()) t.inputs.push_back(draft.module);
    return *model;
}

Vec2 prop_position(const Value& v) { return {v.at("x").number<float>(), v.at("y").number<float>()}; }

// Level the DEM under the props that ask for it, before anything else reads an elevation.
void grade_pads(Builder& builder, const Value& root) {
    auto& t = builder.tile;
    auto& ground = t.scene.terrain.positions;
    for (auto& v : root.items("props")) {
        if (!v.get("grade_pad", v.find("pad_radius_m") != nullptr)) continue;
        Vec2 p = prop_position(v);
        float yaw = deg_to_rad(v.get("yaw_deg", 0.f));
        Builder::Pad pad{p, {std::cos(yaw), std::sin(yaw)}, {}, 0, t.elevation(p)};
        if (v.find("pad_radius_m"))
            pad.radius = positive(v.at("pad_radius_m").number<float>(), "pad_radius_m");
        else {
            constexpr float margin = .5f;
            if (builder.props.empty()) draft_models(builder, root.items("props"));
            auto& bounds = prop_model(builder, v).bounds;
            float scale = positive(v.get("scale", 1.f), "scale");
            Vec3 mid = bounds.center() * scale, size = bounds.extent() * scale;
            pad.center += pad.axis * mid.x + left(pad.axis) * mid.y;
            pad.half = Vec2{size.x, size.y} * .5f + Vec2(margin);
        }
        builder.pads.push_back(pad);
    }
    if (builder.pads.empty()) return;

    // Every triangle that touches the pad has its corners within one cell diagonal of it.
    Vec2 span = t.max_xy - t.min_xy;
    const float core = length(Vec2{span.x / (t.cols - 1), span.y / (t.rows - 1)});
    // Earth is cut back and tipped to a natural bank, from a bench that sheds rain away from the walls. Banks waver
    // along their length, and ground that already lies between the two stays as it is.
    constexpr float cut = .42f, fill = .36f, bench = .7f, drop = .03f, gentlest = 1.25f, steepest = 1;
    auto softmin = [](float a, float b, float k) {
        float h = std::max(0.f, k - std::abs(a - b));
        return std::min(a, b) - .25f * h * h / std::max(1e-6f, k);
    };
    auto visit = [&](const Builder::Pad& pad, float margin, auto&& f) {
        Vec2 reach(pad.reach() + margin);
        auto nw = grid(t, {pad.center.x - reach.x, pad.center.y + reach.y});
        auto se = grid(t, {pad.center.x + reach.x, pad.center.y - reach.y});
        for (int y = int(nw.y); y <= int(std::ceil(se.y)); ++y)
            for (int x = int(nw.x); x <= int(std::ceil(se.x)); ++x) {
                size_t i = size_t(y) * t.cols + x;
                float d = pad.outside({ground[i].x, ground[i].y}) - core;
                if (d < margin - core) f(i, d);
            }
    };
    struct Grade {
        double height = 0, weight = 0;
        float influence = 0;
    };
    std::vector<Grade> grades(ground.size());
    for (auto& pad : builder.pads) {
        float relief = 0;
        visit(pad, core + 1, [&](size_t i, float) { relief = std::max(relief, std::abs(ground[i].z - pad.z)); });
        // On a hillside only a bank steeper than the hill ever comes to meet it.
        float lean = std::min(.8f, relief / (std::max(pad.half.x, pad.half.y) + pad.radius + core + 1)), extra = .7f * lean;
        float reach = 2 * bench + std::min(25.f, 1.3f * relief / std::max(.08f, (fill + extra) / gentlest - lean));
        visit(pad, core + reach, [&](size_t i, float d) {
            Vec3 g = ground[i];
            d = std::max(0.f, d);
            float waver = clampf(1.1f + .4f * gradient_noise({g.x * .23f, g.y * .23f,
                    pad.z}) + .15f * gradient_noise({g.x * .7f, g.y * .7f, 3.1f}),
                                 steepest, gentlest);
            float run = std::max(0.f, d - bench * waver), soft = std::min(.35f, .4f * d);
            float apron = pad.z - drop * std::min(d, bench);
            float high = apron + run * (cut + extra) / waver, low = apron - run * (fill + extra) / waver;
            float z = softmin(g.z, high, soft);
            z = -softmin(-z, -low, soft);
            float near = 1 - smoothstep(.6f * reach, reach, d);
            double share = near / ((d + .02) * (d + .02));
            auto& grade = grades[i];
            grade.height += share * z;
            grade.weight += share;
            grade.influence = std::max(grade.influence, near);
        });
    }
    // The country around a tile meets it at its border as the DEM has it, so no bank may move that line.
    const bool surrounded = root.find("region");
    for (size_t i = 0; i < ground.size(); ++i)
        if (auto& g = grades[i]; g.weight > 0) {
            Vec2 p{ground[i].x, ground[i].y}, rim{std::min(p.x - t.min_xy.x, t.max_xy.x - p.x), std::min(p.y - t.min_xy.y, t.max_xy.y - p.y)};
            float share = surrounded ? smoothstep(0, 3, std::min(rim.x, rim.y)) : 1;
            ground[i].z = lerpf(ground[i].z, float(g.height / g.weight), g.influence * share);
        }
}

namespace {
// Where a model meets the ground: boxes around everything in the lowest 40 cm
// above grade, one per slice. Crossarms, rotors, eaves and guy wires pass
// overhead, while a hollow building stays closed because its slices reach from
// wall to wall.
const std::vector<AABB>& footprint(Builder& b, const AssetGeometry& model, float grade) {
    auto [it, fresh] = b.footprints.try_emplace({&model, int(std::lround(grade * 100))});
    if (!fresh) return it->second;
    const float low = grade + .005f, high = grade + .4f;
    Vec3 size = model.bounds.extent();
    const float step = std::max(.75f, std::max(size.x, size.y) / 96);
    std::map<int, AABB> slices[2];
    auto add = [&](const std::vector<Vec3>& face) {
        AABB box;
        for (Vec3 p : face) box.expand(p);
        for (int axis : {0, 1}) {
            int first = int(std::floor(box.min[axis] / step)), last = int(std::floor(box.max[axis] / step));
            if (first == last) {
                slices[axis][first].expand(box);
                continue;
            }
            for (int k = first; k <= last; ++k) {
                auto part = clip(face, [&](Vec3 p) { return p[axis] - k * step; });
                part = clip(part, [&](Vec3 p) { return (k + 1) * step - p[axis]; });
                for (Vec3 p : part) slices[axis][k].expand(p);
            }
        }
    };
    auto mesh = [&](const Mesh& m, const Mat4& xf) {
        for (size_t i = 0; i + 2 < m.indices.size(); i += 3) {
            Vec3 p[3];
            for (int k = 0; k < 3; ++k) p[k] = xf.transform_point(m.positions[m.indices[i + k]]);
            auto [bottom, top] = std::minmax({p[0].z, p[1].z, p[2].z});
            if (top < low || bottom > high) continue;
            std::vector<Vec3> face(p, p + 3);
            if (bottom < low) face = clip(face, [&](Vec3 p) { return p.z - low; });
            if (top > high) face = clip(face, [&](Vec3 p) { return high - p.z; });
            if (!face.empty()) add(face);
        }
    };
    // Detailed models repeat small parts thousands of times. Skip those overhead, and take a box
    // for any part that is small against a slice.
    std::vector<std::optional<AABB>> extents(model.prototypes.size());
    auto extent = [&](auto&& self, uint32_t index) -> const AABB& {
        auto& known = extents.at(index);
        if (known) return *known;
        AABB box;
        for (auto& m : model.prototypes[index].meshes)
            for (Vec3 p : m.positions) box.expand(p);
        for (auto& g : model.prototypes[index].sub_instances)
            for (auto& xf : g.transforms) box.expand(self(self, g.prototype_index).transformed(xf));
        return known.emplace(box);
    };
    auto visit = [&](auto&& self, const std::vector<Mesh>& meshes, const std::vector<InstanceGroup>& groups,
                     const Mat4& xf) -> void {
        for (auto& m : meshes) mesh(m, xf);
        for (auto& g : groups) {
            auto& proto = model.prototypes.at(g.prototype_index);
            auto& local_box = extent(extent, g.prototype_index);
            for (auto& local : g.transforms) {
                Mat4 placed = xf * local;
                AABB box = local_box.transformed(placed);
                if (!box.valid() || box.max.z < low || box.min.z > high) continue;
                if (std::max(box.extent().x, box.extent().y) > .25f * step) {
                    self(self, proto.meshes, proto.sub_instances, placed);
                    continue;
                }
                for (int axis : {0, 1}) slices[axis][int(std::floor(box.center()[axis] / step))].expand(box);
            }
        }
    };
    visit(visit, model.meshes, model.instances, Mat4::identity());

    // Slices along one axis usually follow a wall or a fence more closely than along the other.
    auto area = [](const std::map<int, AABB>& boxes) {
        float sum = 0;
        for (auto& [_, box] : boxes)
            if (box.valid()) sum += box.extent().x * box.extent().y;
        return sum;
    };
    int axis = area(slices[1]) < area(slices[0]);
    for (auto& [_, box] : slices[axis]) {
        if (!box.valid()) continue;
        // Neighbouring slices must overlap, or the seam between them would count as an edge.
        box.min[axis] -= .2f;
        box.max[axis] += .2f;
        it->second.push_back(box);
    }
    return it->second;
}
} // namespace

void reserve_model(Builder& b, const AssetGeometry& model, const Mat4& frame, float grade) {
    if (b.near.hard.empty()) return;
    Vec3 x3 = frame.transform_vector({1, 0, 0}), y3 = frame.transform_vector({0, 1, 0});
    Vec2 x{x3.x, x3.y}, y{y3.x, y3.y};
    float sx = length(x), sy = length(y);
    x = unit(x);
    y = unit(y);
    for (auto& box : footprint(b, model, grade)) {
        Vec3 c = frame.transform_point({box.center().x, box.center().y, grade}), half = box.extent() * .5f;
        // The margin covers trim and the interpolation error at a corner.
        Vec2 center{c.x, c.y}, h = Vec2{half.x * sx, half.y * sy} + Vec2(.08f);
        Vec2 reach{std::abs(x.x) * h.x + std::abs(y.x) * h.y, std::abs(x.y) * h.x + std::abs(y.y) * h.y};
        reserve(b, b.near.hard, center - reach, center + reach, [&](Vec2 p) {
            Vec2 q{std::abs(dot(p - center, x)) - h.x, std::abs(dot(p - center, y)) - h.y};
            return length(Vec2{std::max(0.f, q.x), std::max(0.f, q.y)}) + std::min(0.f, std::max(q.x, q.y));
        });
    }
}

void reserve_building(Builder& b, const Value& building) {
    if (b.near.hard.empty()) return;
    auto p = points(building, "footprint_xy");
    Vec2 lo = p.front(), hi = lo;
    for (Vec2 v : p) {
        lo = {std::min(lo.x, v.x), std::min(lo.y, v.y)};
        hi = {std::max(hi.x, v.x), std::max(hi.y, v.y)};
    }
    reserve(b, b.near.hard, lo, hi, [&](Vec2 q) {
        float best = INFINITY;
        bool inside = false;
        for (size_t i = 0, j = p.size() - 1; i < p.size(); j = i++) {
            Vec2 d = p[i] - p[j], r = q - p[j];
            best = std::min(best, length(r - d * saturate(dot(r, d) / std::max(1e-10f, dot(d, d)))));
            if ((p[i].y > q.y) != (p[j].y > q.y) && q.x < p[j].x + d.x * (q.y - p[j].y) / d.y) inside = !inside;
        }
        return (inside ? -best : best) - .08f;
    });
}

// A crown closes most of the sky above its core and thins past the drip line.
void shade(Builder& b, Vec2 center, float radius, bool conifer) {
    if (b.near.canopy.empty()) return;
    ++b.trees;
    b.conifers += conifer;
    float outer = 1.3f * radius;
    around(b, center - Vec2(outer), center + Vec2(outer), 0, [&](size_t i, Vec2 p) {
        float cover = .9f * (1 - smoothstep(.65f * radius, outer, length(p - center)));
        b.near.canopy[i] = 1 - (1 - b.near.canopy[i]) * (1 - cover);
    });
}

bool conifer_name(std::string_view name) {
    constexpr std::string_view stems[] = {"pine", "pinus", "fir", "abies", "spruce", "picea", "hemlock", "tsuga", "cedar",
                                          "thuja", "calocedrus", "redwood", "sequoia", "juniper", "cypress", "larch"};
    return std::any_of(std::begin(stems), std::end(stems), [&](auto stem) { return name.find(stem) != name.npos; });
}

namespace {
Mat4 grade_frame(const CompiledTile& t, Vec2 p, float yaw, float radius, float lift) {
    Vec2 x{std::cos(yaw), std::sin(yaw)}, y = left(x);
    auto grade = [&](Vec2 axis, float span) {
        return (t.elevation(p + axis * span) - t.elevation(p - axis * span)) / (2 * span);
    };
    auto u = normalize(xyz(x, grade(x, radius)));
    auto n = normalize(cross(u, xyz(y, grade(y, radius * .65f))));
    return Mat4::from_basis(u, cross(n, u), n, xyz(p, t.elevation(p) + lift));
}
} // namespace

// Boxes around the solid geometry of a model that lies near its grade plane, one per cell of a fine grid. They tell
// where it rests. Leaves and blades bend over the ground instead of standing on it.
std::vector<AABB> contact_boxes(const AssetGeometry& model) {
    constexpr float top = .35f;
    Vec3 size = model.bounds.extent();
    const float step = std::max(.12f, std::max(size.x, size.y) / 200);
    std::map<std::pair<int, int>, AABB> cells;
    auto add = [&](Vec3 p) {
        if (p.z <= top) cells[{int(std::floor(p.x / step)), int(std::floor(p.y / step))}].expand(p);
    };
    std::vector<uint8_t> leafy(model.custom_materials.size());
    for (size_t i = 0; i < leafy.size(); ++i)
        leafy[i] = model.custom_materials.get(MaterialId(i)).mat_class == MaterialClass::ThinFoliage;
    // A tree stands on its roots, whatever else its model strews around them.
    std::vector<uint8_t> root(model.parts.size());
    for (size_t i = 0; i < root.size(); ++i) {
        auto& cls = model.parts[i].semantic_class;
        root[i] = cls == "tree.root" || cls == "tree.trunk" || cls == "fauna.oyster" ||
                  (model.category == "vegetation.deadwood" && (cls == "tree.bark" || cls == "tree.deadwood"));
    }
    const bool rooted = std::find(root.begin(), root.end(), 1) != root.end();
    auto soft = [&](MaterialId id, PartId part) {
        return (id < leafy.size() && leafy[id]) || (rooted && !(part < root.size() && root[part]));
    };
    std::vector<std::optional<AABB>> extents(model.prototypes.size());
    auto extent = [&](auto&& self, uint32_t index) -> const AABB& {
        auto& known = extents.at(index);
        if (known) return *known;
        AABB box;
        auto& proto = model.prototypes[index];
        for (auto& m : proto.meshes)
            for (Vec3 p : m.positions) box.expand(p);
        for (auto& c : proto.curves)
            for (Vec4 p : c.vertices) box.expand(p.xyz());
        for (auto& g : proto.sub_instances)
            for (auto& xf : g.transforms) box.expand(self(self, g.prototype_index).transformed(xf));
        return known.emplace(box);
    };
    auto visit = [&](auto&& self, const std::vector<Mesh>& meshes, const std::vector<CurveSet>& curves,
                     const std::vector<InstanceGroup>& groups, const Mat4& xf) -> void {
        for (auto& m : meshes) {
            for (size_t i = 0; i < m.indices.size(); ++i)
                if (!soft(m.face_materials.empty() ? m.default_material : m.face_materials[i / 3],
                          m.face_parts.empty() ? m.default_part : m.face_parts[i / 3]))
                    add(xf.transform_point(m.positions[m.indices[i]]));
        }
        for (auto& c : curves)
            if (c.type == CurveSet::CurveType::RoundBSpline && !soft(c.material, c.part))
                for (Vec4 p : c.vertices)
                    if (p.w > .004f) add(xf.transform_point(p.xyz()));
        for (auto& g : groups) {
            auto& proto = model.prototypes.at(g.prototype_index);
            auto& local_box = extent(extent, g.prototype_index);
            for (auto& local : g.transforms) {
                Mat4 placed = xf * local;
                AABB box = local_box.transformed(placed);
                if (box.valid() && box.min.z <= top) self(self, proto.meshes, proto.curves, proto.sub_instances, placed);
            }
        }
    };
    visit(visit, model.meshes, model.curves, model.instances, Mat4::identity());
    std::vector<AABB> boxes;
    for (auto& [_, box] : cells) boxes.push_back(box);
    return boxes;
}

// How far a model has to sink so that no part that rests on level ground hangs over a slope.
float embedment(Builder& b, const AssetGeometry& model, const Mat4& frame) {
    float gap = 0;
    for (auto& box : b.contacts.at(&model)) {
        if (box.min.z > .05f) continue; // an overhang of the model itself
        if (length(Vec2{box.center().x, box.center().y}) > 10) continue; // a landform follows the ground by itself
        Vec3 p = frame.transform_point({box.center().x, box.center().y, box.min.z});
        gap = std::max(gap, p.z - b.tile.elevation({p.x, p.y}) + .01f);
    }
    return gap;
}

namespace {
bool paved(const Builder& b, Vec2 p) {
    Vec2 g = (p - b.tile.min_xy) / b.cell;
    int x = int(g.x), y = int(g.y);
    return x >= 0 && y >= 0 && x < b.cols && y < b.rows && !b.paving.empty() && b.paving[size_t(y) * b.cols + x] < .1f;
}
} // namespace

void place_prop(Builder& builder, const Value& v, InstanceMeta& meta) {
    auto& t = builder.tile;
    const auto name = v.at("plugin").as<std::string>();
    auto& model = prop_model(builder, v);
    bool vehicle = is_vehicle(name);
    float scale = positive(v.get("scale", 1.f), "scale");
    Vec2 p = prop_position(v);
    float lift = v.get("z_offset_m", vehicle ? .024f : 0.f), yaw = deg_to_rad(v.get("yaw_deg", 0.f));
    auto frame = v.get("align_to_slope", true) ? grade_frame(t, p, yaw, vehicle ? 1.55f : 1.f, lift)
                                               : Mat4::translation(xyz(p, t.elevation(p) + lift)) * Mat4::rotation_z(yaw);
    Vec3 size = model.bounds.extent() * scale;
    meta.area_m2 = size.x * size.y;
    meta.height_m = size.z;
    meta.kind = vehicle ? "vehicle" : name;
    // A sedge clump has several separate crowns. Require a continuous dry
    // footprint for all of them, including the extent of the edge pixels.
    if (!builder.hydro.empty() && (name == "riparian_sedge_rush_clump" || name == "fern_cluster" || name == "sword_fern_cluster")) {
        auto& h = builder.hydro;
        Vec2 span = t.max_xy - t.min_xy;
        Vec2 step{span.x / (h.cols - 1), span.y / (h.rows - 1)};
        float radius = .5f * std::max(size.x, size.y) + .5f * length(step);
        Vec2 cell{(p.x - t.min_xy.x) / step.x, (t.max_xy.y - p.y) / step.y};
        int x0 = std::max(0, int(std::floor(cell.x - radius / step.x)));
        int x1 = std::min(h.cols - 1, int(std::ceil(cell.x + radius / step.x)));
        int y0 = std::max(0, int(std::floor(cell.y - radius / step.y)));
        int y1 = std::min(h.rows - 1, int(std::ceil(cell.y + radius / step.y)));
        for (int y = y0; y <= y1; ++y)
            for (int x = x0; x <= x1; ++x)
                if (h.body[size_t(y) * h.cols + x] && length(Vec2{(x - cell.x) * step.x, (y - cell.y) * step.y}) <= radius) {
                    meta.area_m2 = meta.height_m = 0;
                    return;
                }
    }
    InstanceState state{.instance_id = meta.instance_id};
    if (model.category == "person" || model.category == "animal") state.part_override = tile_part(model.category);
    else if (!v.get("preserve_parts", false)) state.part_override = name == "granite_outcrop" ? 2 : 13;
    frame = frame * Mat4::scale(scale);

    std::string_view family = model.category;
    bool plant = family.starts_with("vegetation"), dead = family.starts_with("vegetation.deadwood");
    auto options = builder.prop_options.find(meta.instance_id);
    const PropOptions seat = options == builder.prop_options.end() ? PropOptions{} : options->second;
    bool bedded = plant || family.starts_with("geology") || seat.seat_sink_m > 0 || seat.seat_collar > 0;
    float sunk = seat.seat_sink_m;
    // A lift puts the prop on something other than the ground.
    if (!vehicle && lift <= 0 && !family.starts_with("building")) {
        // Roots and boulders reach deep into a bank. Anything else would lose its feet.
        float deepest = bedded ? std::min(.9f, .3f * size.z) : std::min(.12f, .1f * size.z);
        sunk += std::min(deepest, embedment(builder, model, Mat4::translation({0, 0, -sunk}) * frame));
    }
    if (!model.prototypes.empty() && model.prototypes.back().name == kCompanions)
        for (auto& g : model.prototypes.back().sub_instances) {
            auto* asset = builder.props.at(companion_key(model, g));
            for (size_t i = 0; i < g.count(); ++i) {
                Mat4 at = frame * g.transforms[i];
                Vec2 q{at.m[3], at.m[7]};
                if (q.x < t.min_xy.x || q.y < t.min_xy.y || q.x > t.max_xy.x || q.y > t.max_xy.y || paved(builder, q)) continue;
                at.m[11] = t.elevation(q) - .03f;
                InstanceState own = g.states[i];
                own.instance_id = state.instance_id;
                if (state.part_override) own.part_override = state.part_override;
                t.scene.assets.push_back({asset, Mat4d::from_mat4(at), own});
            }
        }
    frame = Mat4::translation({0, 0, -sunk}) * frame;
    t.scene.assets.push_back({&model, Mat4d::from_mat4(frame), state});

    if (family.starts_with("vegetation.tree") || family.starts_with("vegetation.palm") || (plant && !dead && size.z >= 3.5f)) {
        auto c = frame.transform_point(model.bounds.center());
        shade(builder, {c.x, c.y}, .25f * (size.x + size.y), conifer_name(name));
    } else if (!plant && !family.starts_with("geology") && !family.starts_with("vehicle")) {
        // Stone, turf and gravel do lie under vehicles and against rock.
        builder.structures += family.starts_with("building") || family.starts_with("structure");
        if (name == "inground_swimming_pool") {
            // The coping alone leaves the open basin available for ground cover.
            Vec3 center = frame.transform_point(model.bounds.center());
            Builder::Pad basin{{center.x, center.y}, {std::cos(yaw), std::sin(yaw)}, {size.x / 2, size.y / 2},
                                .15f + builder.cell, center.z};
            for (auto* mask : {&builder.paving, &builder.near.hard})
                reserve(builder, *mask, basin.center - Vec2(basin.reach()), basin.center + Vec2(basin.reach()),
                        [&](Vec2 q) { return basin.outside(q); });
        } else reserve_model(builder, model, frame, (sunk - lift) / scale);
    }
}
} // namespace sierra::tile
