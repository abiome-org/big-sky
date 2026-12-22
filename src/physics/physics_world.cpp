#include "sierra/physics.hpp"
#include "sierra/geom_ops.hpp"
#include "sierra/plugin.hpp"

#include <stdexcept>
#include <unordered_set>

namespace sierra::physics {
Mesh fracture_faces(const Beam& beam, const TubeGraph& rest, const Mat4& world, Seed seed);

namespace {
AABB bounds(const PlacedAsset& a) {
    if (!a.asset) return {};
    AABB box = a.asset->bounds;
    if (!box.valid()) box = geom_ops::compute_asset_bounds(*a.asset);
    return box.transformed(a.world_transform.relative_to({}));
}
AABB domain(const RenderScene& scene, const WorldConfig& c) {
    AABB box;
    if (c.region)
        box = *c.region;
    else {
        box = geom_ops::compute_mesh_bounds(scene.terrain);
        if (!box.valid())
            for (auto& a : scene.assets) box.expand(bounds(a));
        if (!box.valid()) box = {{-16, -16, 0}, {16, 16, 0}};
        if (scene.terrain.empty()) {
            box.min -= Vec3{8, 8, 0};
            box.max += Vec3{8, 8, 0};
        }
        box.min.z -= 2;
        box.max.z += c.simulate_air && c.simulate_fire ? c.air_height_m : 48;
    }
    auto size = box.extent();
    if (!(size.x > 0 && size.y > 0 && size.z > 0 && std::isfinite(length(size))))
        throw std::invalid_argument("Invalid physics domain");
    return box;
}
int resolution(float span, float h) {
    if (!(h > 0) || span / h > 16384) throw std::invalid_argument("Invalid physics grid spacing");
    return std::max(2, int(std::ceil(span / h)));
}
Grid3 air_grid(AABB box, float spacing, const Mesh& terrain) {
    auto e = box.extent();
    float h = spacing == 0 ? std::max(1.f, std::max(e.x, e.y) / 96) : spacing;
    if (e.z > 48) {
        float fine = 32;
        for (auto& p : terrain.positions)
            if (p.x >= box.min.x && p.x <= box.max.x && p.y >= box.min.y && p.y <= box.max.y)
                fine = std::max(fine, p.z - box.min.z + 20);
        return Grid3::stretched(box, h, fine);
    }
    return {box.min, resolution(e.x, h), resolution(e.y, h), resolution(e.z, h), h};
}
HydroErosionSolver surface_grid(AABB box, float spacing) {
    auto e = box.extent();
    float h = spacing == 0 ? std::max(.5f, std::max(e.x, e.y) / 256) : spacing;
    return {{box.min.x, box.min.y}, {box.max.x, box.max.y}, resolution(e.x, h), resolution(e.y, h)};
}
bool overlaps(AABB a, AABB b) {
    for (int k = 0; k < 3; ++k)
        if (a.min[k] > b.max[k] || a.max[k] < b.min[k]) return false;
    return true;
}
struct Tree {
    size_t placement, beam;
    int cell;
};
struct Span {
    size_t placement, start, count;
};
struct Dynamic {
    size_t placement, body;
    Mat4 local;
};
struct Model {
    std::vector<std::unique_ptr<AssetGeometry>> generated;
    std::vector<PlacedAsset> placements;
    AssetGeometry& geometry() { return *generated.emplace_back(std::make_unique<AssetGeometry>()); }
};

int nearest(const Beam& b, Vec3 p) {
    int best = 0;
    float distance = INFINITY;
    for (int i = 0; i < int(b.rest.nodes.size()); ++i) {
        float r = length_sq(p - b.rest.nodes[i].pos);
        if (r < distance) {
            best = i;
            distance = r;
        }
    }
    return best;
}
void skin(AssetGeometry& asset, const Beam& b, Mat4 world, uint64_t seed) {
    Mat4 inv = world.inverse_affine();
    auto& graph = asset.skeletons.front();
    auto fractures = fracture_faces(b, graph, world, Seed::from_u64(seed));
    std::vector<int> remap(graph.nodes.size());
    auto rest = std::move(graph.nodes);
    graph.nodes.clear();
    for (size_t i = 0; i < b.deformed.nodes.size(); ++i) {
        auto node = rest[i];
        node.pos = inv.transform_point(b.deformed.nodes[i].pos);
        int j = node.parent;
        if (j >= 0 && b.detached[i] != b.detached[j]) {
            // Keep both the stump and the detached cut capped, with each
            // parent preceding its children in the exported graph.
            auto cut = rest[j];
            cut.pos = inv.transform_point(b.frame[i].transform_point(b.rest.nodes[j].pos));
            cut.parent = -1;
            cut.radius = std::min(cut.radius, 1.14f * node.radius);
            node.parent = graph.add_node(cut);
        } else if (j >= 0)
            node.parent = remap[j];
        remap[i] = graph.add_node(node);
    }
    auto bark = geom_ops::mesh_tube_graph(graph,
                                          {.radial_segments_base = 18,
                                           .radial_segments_min = 4,
                                           .subdivisions_per_segment = 2,
                                           .bark_ridge_depth = .061f},
                                          Seed::from_u64(seed));
    // A structural graph can span several bark meshes. Preserve unrelated
    // ground, stone and understory geometry in the same procedural asset.
    std::unordered_set<PartId> wood;
    for (auto& n : graph.nodes) wood.insert(n.part);
    std::erase_if(asset.meshes, [&](const Mesh& mesh) {
        if (mesh.face_parts.empty()) return wood.contains(mesh.default_part);
        return std::all_of(mesh.face_parts.begin(), mesh.face_parts.end(),
                           [&](PartId part) { return wood.contains(part); });
    });
    asset.meshes.push_back(std::move(bark));
    if (!fractures.empty()) asset.meshes.push_back(std::move(fractures));
    for (auto& group : asset.instances)
        for (auto& xf : group.transforms) {
            int id = nearest(b, world.transform_point(xf.transform_point({})));
            xf = inv * b.frame[id] * world * xf;
        }
    // Bind an entire strand at its attachment. Independent nearest-node
    // lookups at each end can bridge a fracture with metre-long twigs.
    for (auto& curve : asset.curves) {
        for (size_t i = 0; i < curve.indices.size();) {
            auto start = curve.indices[i++];
            while (i < curve.indices.size() && curve.indices[i] == curve.indices[i - 1] + 1) ++i;
            auto end = curve.indices[i - 1] + (curve.type == CurveSet::CurveType::RoundBSpline ? 4 : 2);
            int node = nearest(b, world.transform_point(curve.vertices[start].xyz()));
            Mat4 pose = inv * b.frame[node] * world;
            for (auto j = start; j < end; ++j) {
                auto& v = curve.vertices[j];
                v = Vec4{pose.transform_point(v.xyz()), v.w};
            }
        }
    }
    asset.bounds = geom_ops::compute_asset_bounds(asset);
}

void conductors(StructuralSolver& solver, const PlacedAsset& a) {
    auto xf = a.world_transform.relative_to({});
    for (auto& curve : a.asset->curves) {
        if (curve.type != CurveSet::CurveType::RoundBSpline) continue;
        auto spline = [&](int i) {
            return xf.transform_point(
                (curve.vertices[i].xyz() + 4 * curve.vertices[i + 1].xyz() + curve.vertices[i + 2].xyz()) / 6);
        };
        for (size_t i = 0; i < curve.indices.size();) {
            size_t begin = i++;
            while (i < curve.indices.size() && curve.indices[i] == curve.indices[i - 1] + 1) ++i;
            int start = curve.indices[begin], end = curve.indices[i - 1] + 1;
            auto& cable = solver.cables.emplace_back();
            cable.a = spline(start);
            cable.b = spline(end);
            cable.radius = curve.vertices[start].w;
            float sag = .5f * (cable.a.z + cable.b.z) - spline((start + end) / 2).z;
            float span = length(cable.b - cable.a);
            cable.tension_n = cable.kg_per_m * gravity * span * span / (8 * std::max(.04f, sag));
            cable.step(.0001f, {});
        }
    }
}

void update_lines(AssetGeometry& asset, Mat4 world, const Span& span, const StructuralSolver& solver) {
    if (asset.curves.empty()) return;
    auto& c = asset.curves.front();
    c.vertices.clear();
    c.indices.clear();
    c.vertex_v.clear();
    c.vertex_tints.clear();
    auto inv = world.inverse_affine();
    for (size_t j = span.start; j < span.start + span.count; ++j) {
        auto& cable = solver.cables[j];
        std::vector<Vec3> points;
        auto add = [&]() {
            c.add_strand(points, std::vector<float>(points.size(), cable.radius + cable.ice_m));
            points.clear();
        };
        for (int i = 0; i < int(cable.points.size()); ++i) {
            if (i == cable.split) add();
            points.push_back(inv.transform_point(cable.points[i]));
        }
        add();
    }
    asset.bounds = geom_ops::compute_asset_bounds(asset);
}

struct View {
    Vec3 eye, forward, right, up;
    Vec2 center, scale;
    bool ortho;
    std::array<float, 5> distortion;
    explicit View(const CameraSpec& c)
        : eye(c.position.to_float()), forward(normalize(c.look_at - c.position).to_float()), ortho(c.orthographic),
          distortion(c.distortion) {
        right = cross(forward, c.up);
        right = length_sq(right) < 1e-10f ? Basis::from_normal(forward).tangent : normalize(right);
        up = cross(right, forward);
        center = Vec2(float(c.width), float(c.height)) * (ortho ? Vec2(.5f) : c.principal_point);
        scale = c.focal_length_px();
        if (ortho)
            scale = Vec2(c.gsd_meters > 0 ? 1 / c.gsd_meters : float(scale.y / length(c.look_at - c.position)));
    }
    Vec2 distort(Vec2 p) const {
        auto [k1, k2, t1, t2, k3] = distortion;
        float r = dot(p, p);
        return p * (1 + r * (k1 + r * (k2 + r * k3))) +
               Vec2{2 * t1 * p.x * p.y + t2 * (r + 2 * p.x * p.x), t1 * (r + 2 * p.y * p.y) + 2 * t2 * p.x * p.y};
    }
    Vec3 lift(Vec2 xy, double depth) const {
        Vec2 q{(xy.x - center.x) / scale.x, (xy.y - center.y) / scale.y}, p = q;
        if (!ortho && distortion != std::array<float, 5>{})
            for (int j = 0; j < 10; ++j) p += q - distort(p);
        auto offset = right * p.x - up * p.y;
        // Keep the orbital launch-plane offset in double until back near the DEM.
        if (ortho) return (Vec3d(eye) + Vec3d(forward) * depth).to_float() + offset;
        return eye + normalize(forward + offset) * float(depth);
    }
    Vec2 project(Vec3 p) const {
        Vec3 v = p - eye;
        Vec2 q{dot(v, right), -dot(v, up)};
        return center + (ortho ? q : distort(q / dot(v, forward))) * scale;
    }
};
} // namespace

struct PhysicsWorld::State {
    WorldConfig config;
    AABB box;
    EulerianFluid3D air;
    HydroErosionSolver water;
    StructuralSolver structure;
    RigidBodySolver rigid;
    ThermalFireSolver fire;
    double time = 0;
    std::vector<PlacedAsset> base;
    std::vector<Tree> trees;
    std::vector<Span> spans;
    std::vector<Dynamic> dynamic;
    std::vector<float> heights;
    struct CrownSample {
        int air_cell, fuel;
        float drag;
    };
    std::vector<CrownSample> crowns;
    struct SurfaceSample {
        float ground, top;
        uint32_t roof;
    };
    std::vector<std::array<SurfaceSample, 4>> columns;
    std::unordered_map<uint32_t, int> buildings;
    std::unordered_set<uint32_t> firebreaks;
    std::unordered_set<const AssetGeometry*> tile_assets;
    std::vector<std::unique_ptr<AssetGeometry>> owned;
    EventVolumes initial;
    std::shared_ptr<SmokePlume> plume;
    std::vector<RegionalDEM> surroundings; // finest first
    std::shared_ptr<const TerrainEventField> prior_field;
    Vec3 base_wind{};
    std::vector<Vec2> storm_peak_wind;
    std::vector<float> storm_wetness, storm_debris;
    Vec2 plume_wind{}, view_min, view_max;
    uint32_t next_id = 1;

    State(const RenderScene& scene, const CompiledTile* tile, WorldConfig c)
        : config(c), box(domain(scene, c)),
          air(c.simulate_air ? air_grid(box, c.air_spacing, scene.terrain) : Grid3{box.min, 2, 2, 2, 1}, c.wind,
              c.threads),
          water(surface_grid(box, c.surface_spacing)), rigid(c.threads),
          fire(water.cells.size(), c.seed, c.surface_only()), base(scene.assets), initial(scene.volumes),
          prior_field(scene.terrain.event_field),
          base_wind(c.wind) {
        if (tile && tile->region)
            for (auto& level : tile->region->levels)
                surroundings.push_back({level.min_xy, level.max_xy, level.rows, level.cols, level.elevation_m});
        else if (tile && tile->regional_dem)
            surroundings.push_back(*tile->regional_dem);
        view_min = tile ? tile->min_xy : Vec2{box.min.x, box.min.y};
        view_max = tile ? tile->max_xy : Vec2{box.max.x, box.max.y};
        fire.record_smoke = c.simulate_smoke && c.simulate_fire && (c.simulate_air || c.smoke_from_surface);
        if (config.storm.active) {
            const auto& st = config.storm;
            if (st.kind != "thunderstorm" && st.kind != "windstorm" && st.kind != "hailstorm" && st.kind != "blizzard")
                throw std::invalid_argument("Unknown storm kind " + st.kind);
            if (!(st.gust_factor >= 1.f && st.precip_rate_mm_hr >= 0.f && st.lightning_intensity >= 0.f &&
                  st.lightning_intensity <= 1.f && st.hail_fraction >= 0.f && st.hail_fraction <= 1.f))
                throw std::invalid_argument("Invalid storm parameters");
            water.open_boundaries = true;
            if (st.kind == "blizzard") {
                water.snow_mm_hr = st.precip_rate_mm_hr * 10.f;
                water.rain_mm_hr = 0.f;
            } else if (st.enable_puddles) {
                water.rain_mm_hr = st.precip_rate_mm_hr;
                water.snow_mm_hr = 0.f;
            } else {
                water.rain_mm_hr = 0.f;
                water.snow_mm_hr = 0.f;
            }
            storm_peak_wind.assign(water.cells.size(), {});
            storm_wetness.assign(water.cells.size(), 0.f);
            storm_debris.assign(water.cells.size(), 0.f);
        }
        for (auto& p : scene.terrain.positions) heights.push_back(p.z);
        for (auto& a : base) next_id = std::max(next_id, a.state.instance_id + 1);
        std::unordered_map<uint32_t, const InstanceMeta*> meta;
        if (tile)
            for (auto& m : tile->instances) meta.emplace(m.instance_id, &m);
        std::vector<PlacedAsset> obstacles;
        std::vector<std::unique_ptr<AssetGeometry>> stumps;
        for (size_t i = 0; i < base.size(); ++i) {
            auto& a = base[i];
            if (!a.asset) continue;
            if (!a.state.instance_id) a.state.instance_id = next_id++;
            uint32_t id = a.state.instance_id;
            auto xf = a.world_transform.relative_to({});
            auto b = bounds(a);
            if (!overlaps(b, box)) continue;
            auto entry = meta.find(id);
            auto kind = entry != meta.end() ? entry->second->kind : a.asset->asset_name;
            if (kind == "building" || a.asset->category == "building") {
                buildings[id] = int(fire.structures.size());
                auto& s = fire.structures.emplace_back();
                s.bounds = b;
                s.instance_id = id;
                s.fuel.type = FuelClass::Structure;
                s.fuel.kg_m2 = Structure::load_kg_m2;
                s.fuel.heat_capacity = 1450;
                if (!a.asset->meshes.empty()) {
                    auto& mesh = a.asset->meshes.front();
                    auto& mat = scene.materials.get(mesh.face_materials.empty() ? mesh.default_material
                                                                                : mesh.face_materials.front());
                    s.fuel.emissivity = mat.thermal_emissivity;
                    s.fuel.heat_capacity = clampf(.0015f * mat.density_kg_m3 * mat.specific_heat_j_kgk, 750, 4600);
                }
                obstacles.push_back(a);
            } else if (kind == "road" || kind == "waterway") {
                // Survey ribbons need not be classified in the underlying raster.
                firebreaks.insert(id);
                obstacles.push_back(a);
            } else if (kind == "power_line" && config.simulate_structures) {
                size_t start = structure.cables.size();
                conductors(structure, a);
                spans.push_back({i, start, structure.cables.size() - start});
            } else if (kind == "tree" || kind == "shrub" ||
                       (!a.asset->skeletons.empty() && !a.asset->skeletons.front().nodes.empty())) {
                Vec3 root = xf.transform_point({});
                int cell = water.locate({root.x, root.y});
                if (cell < 0) continue;
                auto size = b.extent();
                float r = entry == meta.end() ? .25f * (size.x + size.y) : entry->second->crown_radius_m;
                float h = size.z;
                crown(root, std::max(.1f, r), h, kind == "shrub");
                // Keep a short rooted collision proxy even after the upper
                // trunk breaks. Embree copies these buffers during construction.
                if (kind == "shrub" || a.asset->skeletons.empty() || a.asset->skeletons.front().nodes.empty()) {
                    trees.push_back({i, SIZE_MAX, cell});
                    continue;
                }
                auto& source = a.asset->skeletons.front();
                if (c.simulate_water && h > 2 && source.nodes.size() > 1) {
                    float radius = source.nodes[1].radius * length(xf.transform_vector({1, 0, 0}));
                    auto& stump = *stumps.emplace_back(std::make_unique<AssetGeometry>());
                    stump.meshes.push_back(
                        geom_ops::make_cylinder(radius, radius * .8f, std::min(2.f, h * .25f), 10, 1, 0));
                    obstacles.push_back({&stump, Mat4d::translation(Vec3d(root)), a.state});
                    if (radius > .25f * std::min(water.dx, water.dy)) water.solid[cell] = 1;
                }
                if (!config.simulate_structures) {
                    trees.push_back({i, SIZE_MAX, cell});
                    continue;
                }
                TubeGraph graph = a.asset->skeletons.front();
                float scale =
                    std::sqrt(length(cross(xf.transform_vector({1, 0, 0}), xf.transform_vector({0, 1, 0}))));
                for (auto& node : graph.nodes) {
                    node.pos = xf.transform_point(node.pos);
                    node.radius *= scale;
                }
                trees.push_back({i, structure.beams.size(), cell});
                auto& beam = structure.beams.emplace_back(std::move(graph), c.wood);
                float sum = 0;
                for (size_t j = 0; j < beam.rest.nodes.size(); ++j) {
                    auto& n = beam.rest.nodes[j];
                    if (n.parent >= 0 && n.order <= 1 && n.radius > .018f * scale) {
                        beam.area[j] = smoothstep(.28f * h, .78f * h, n.pos.z - root.z);
                        sum += beam.area[j];
                    }
                }
                for (float& area : beam.area) area *= kPi * r * r / std::max(sum, .01f);
            } else if (kind.find("vehicle") != std::string::npos || kind.find("boulder") != std::string::npos ||
                       kind == "log" || a.asset->category == "debris") {
                // Leave surveyed props in place for surface-only fire calibration.
                if (config.surface_only()) continue;
                RigidBody body;
                body.position = b.center();
                body.half = vmax(Vec3(.02f), .5f * b.extent());
                body.mass = float(a.asset->estimated_mass_kg);
                body.instance_id = id;
                if (body.mass <= 0)
                    body.mass = kind.find("vehicle") != std::string::npos
                                    ? 1520
                                    : 8 * body.half.x * body.half.y * body.half.z * (kind == "log" ? 540 : 2500);
                dynamic.push_back({i, rigid.add(body), body.transform().inverse_affine() * xf});
            } else if (kind.find("culvert") != std::string::npos || kind == "pole" || kind == "obstacle")
                obstacles.push_back(a);
        }
        // A regular DEM supplies exact cell elevations without a second triangle BVH.
        if (c.terrain_contacts || !tile || tile->rows < 2 || tile->cols < 2 || !obstacles.empty())
            rigid.build_static(scene.terrain, obstacles);
        rasterize(scene, tile);
    }

    void crown(Vec3 root, float radius, float height, bool shrub) {
        auto& g = air.grid;
        // Integrate the ellipsoid in vertical chords. Quadrature follows
        // each tree even if its footprint is smaller than one air voxel.
        int steps = std::max(4, int(std::ceil(4 * radius / std::min(water.dx, water.dy))));
        float pitch = 2 * radius / steps;
        for (int y = 0; y < steps; ++y)
            for (int x = 0; x < steps; ++x) {
                Vec2 offset{(x + .5f) * pitch - radius, (y + .5f) * pitch - radius};
                float u = dot(offset, offset) / (radius * radius);
                if (u >= 1) continue;
                Vec2 xy{root.x + offset.x, root.y + offset.y};
                int i = water.locate(xy);
                if (i < 0) continue;
                float half = .35f * height * std::sqrt(1 - u);
                float bottom = .65f * height - half, top = .65f * height + half;
                auto& f = fire.fuels[i];
                f.type = shrub ? FuelClass::Brush : FuelClass::Timber;
                f.canopy_base = f.canopy_height > 0 ? std::min(f.canopy_base, bottom) : bottom;
                f.canopy_height = std::max(f.canopy_height, top);
                float load = .18f * (top - bottom) * pitch * pitch / (water.dx * water.dy);
                f.canopy_kg_m2 += load;
                f.kg_m2 += load;
                if (!config.simulate_air) continue;
                int col = g.locate({xy.x, xy.y, g.origin.z});
                if (col < 0) continue;
                for (int z = std::max(0, g.layer(root.z + bottom)); z < g.nz && g.edge(z) < root.z + top; ++z) {
                    int j = col + z * g.nx * g.ny;
                    float depth = std::min(root.z + top, g.edge(z + 1)) - std::max(root.z + bottom, g.edge(z));
                    // Cd = 0.2, leaf area density = 0.65 m²/m³ inside the crown.
                    float drag = .2f * .65f * pitch * pitch * depth / (g.dx * g.dx * g.dz(z));
                    crowns.push_back({j, i, drag});
                    air.canopy_drag[j] += drag;
                }
            }
    }

    void update_column(int j) {
        const auto& g = air.grid;
        for (int z = 0; z < g.nz; ++z) {
            int i = j + z * g.nx * g.ny;
            float open = 0;
            for (auto& p : columns[j]) open += .25f * saturate((g.edge(z + 1) - p.top) / g.dz(z));
            // Merge nearly closed slivers into the solid to bound the
            // explicit scalar time step at a roof or terrain intersection.
            air.open_volume[i] = open < .12f ? 0 : open;
            air.solid[i] = open < .12f;
            if (air.solid[i]) air.cells[i].velocity = {};
        }
    }

    void rasterize(const RenderScene& scene, const CompiledTile* tile) {
        auto& g = air.grid;
        float top = box.max.z + 100, range = top - box.min.z + 100;
        auto trace = [&](Vec2 p, bool terrain) { return rigid.ray({p.x, p.y, top}, {0, 0, -1}, range, terrain); };
        auto ground = [&](Vec2 p) {
            if (tile && tile->rows >= 2 && tile->cols >= 2) return tile->elevation(p);
            auto hit = trace(p, true);
            return hit ? hit->position.z : rigid.floor_z;
        };
        for (int i = 0; i < int(water.cells.size()); ++i) {
            Vec2 p = water.point(i);
            water.bed[i] = ground(p);
            auto hit = trace(p, false);
            if (hit && buildings.contains(hit->instance_id)) {
                int id = buildings.at(hit->instance_id);
                if (config.buildings_block_flow) water.solid[i] = 1;
                fire.fuels[i].structure = id;
                fire.fuels[i].roof_z = hit->position.z;
                fire.structures[id].footprint.push_back(i);
            }
            auto& f = fire.fuels[i];
            if (auto& raster = scene.terrain.terrain_raster; raster) {
                auto extent = raster->max_xy - raster->min_xy;
                float u = saturate((p.x - raster->min_xy.x) / extent.x);
                float v = saturate((raster->max_xy.y - p.y) / extent.y);
                auto pixel = [&](int rows, int cols) {
                    return size_t(v * (rows - 1) + .5f) * cols + size_t(u * (cols - 1) + .5f);
                };
                int cover = raster->landcover.empty() ? 0 :
                    raster->landcover[pixel(raster->landcover_rows, raster->landcover_cols)];
                if (cover > 0 && cover < int(raster->materials.size())) {
                    const auto& mat = scene.materials.get(raster->materials[cover]);
                    f.emissivity = mat.thermal_emissivity;
                    f.heat_capacity = clampf(.0025f * mat.density_kg_m3 * mat.specific_heat_j_kgk, 1150, 12000);
                }
                if (!raster->albedo_rgbnir.empty()) {
                    auto a = raster->albedo_rgbnir[pixel(raster->albedo_rows, raster->albedo_cols)];
                    float ndvi = (a.w - a.x) / std::max(a.w + a.x, 1e-4f);
                    float vegetation = smoothstep(.04f, .24f, ndvi);
                    float green = smoothstep(.32f, .78f, ndvi) * smoothstep(.05f, .22f, a.w);
                    // Cured grassland carries a continuous fine dead-fuel bed; irrigated green
                    // turf is moister. Woody crowns retain a heavier litter and canopy load.
                    bool lawn = cover == 3 && f.canopy_height == 0;
                    if (!lawn && !f.canopy_height) f.type = FuelClass::Brush;
                    f.kg_m2 = f.canopy_height > 0
                                  ? f.canopy_kg_m2 + lerpf(.45f, .85f, vegetation)
                                  : vegetation * (lawn ? lerpf(.60f, .25f, green) : lerpf(.55f, 1.1f, green));
                    f.moisture += (lawn ? .115f : .035f) * green;
                }
                if (cover == 2 || cover == 4 || cover == 5 || cover == 14) f.kg_m2 = 0;
            }
            if (hit && firebreaks.contains(hit->instance_id)) f.kg_m2 = 0;
            if (auto& field = scene.terrain.event_field; field && field->in_bounds(p)) {
                auto& c = water.cells[i];
                if (!water.solid[i]) {
                    c.depth = field->sample(field->water_depth_m, p);
                    c.momentum =
                        Vec2{field->sample(field->water_vel_x, p), field->sample(field->water_vel_y, p)} * c.depth;
                    c.suspended = .1f * c.depth * field->sample(field->water_turbidity, p);
                    c.snow = field->sample(field->snow_depth_m, p);
                    if (!field->hail_cover.empty()) water.hail[i] = field->sample(field->hail_cover, p);
                }
                float burn = field->sample(field->burn_severity, p);
                if (!field->burn_severity.empty()) {
                    if (water.field.burn_severity.empty()) water.field.burn_severity.assign(water.cells.size(), 0.f);
                    water.field.burn_severity[i] = burn;
                }
                f.consumed = burn;
                float temp = field->sample(field->char_temp_k, p);
                if (temp > 510) fire.ignite(i);
                f.temperature_k = std::max(f.temperature_k, temp);
            }
        }
        if (!config.simulate_air) return;
        columns.resize(g.nx * g.ny);
        air.parallel_for(int(columns.size()), 32, [&](int begin, int end) {
            for (int j = begin; j < end; ++j) {
                Vec3 p = g.center(j);
                for (int k = 0; k < 4; ++k) {
                    Vec2 q{p.x + ((k & 1) ? .25f : -.25f) * g.dx, p.y + ((k & 2) ? .25f : -.25f) * g.dx};
                    auto hit = trace(q, false);
                    float z = ground(q);
                    auto& part = columns[j][k];
                    part = {z, z, 0};
                    if (hit && hit->position.z > z && buildings.contains(hit->instance_id))
                        part = {z, hit->position.z, hit->instance_id};
                }
                update_column(j);
            }
        });
    }
    void collapse(Structure& s) {
        s.collapsed = true;
        rigid.remove_obstacle(s.instance_id);
        for (int j = 0; j < int(columns.size()); ++j) {
            bool changed = false;
            for (auto& p : columns[j])
                if (p.roof == s.instance_id) {
                    p.top = p.ground;
                    p.roof = 0;
                    changed = true;
                }
            if (changed) update_column(j);
        }
        for (int i : s.footprint) water.solid[i] = 0;
        Vec3 extent = s.bounds.extent();
        int nx = std::max(1, int(std::ceil(extent.x / 3))), ny = std::max(1, int(std::ceil(extent.y / 3)));
        for (int y = 0; y < ny; ++y)
            for (int x = 0; x < nx; ++x) {
                RigidBody slab;
                slab.half = {.48f * extent.x / nx, .48f * extent.y / ny, .105f};
                slab.position =
                    s.bounds.min + Vec3{(x + .5f) * extent.x / nx, (y + .5f) * extent.y / ny, extent.z};
                int i = water.locate({slab.position.x, slab.position.y});
                if (i < 0 || fire.fuels[i].structure != buildings.at(s.instance_id)) continue;
                slab.mass = 135 * 4 * slab.half.x * slab.half.y;
                slab.angular_velocity = {.3f * (x % 3 - 1), .45f * (y % 3 - 1), .08f};
                slab.instance_id = next_id++;
                rigid.add(slab);
                if (x == 0 || x == nx - 1 || y == 0 || y == ny - 1) {
                    slab.half = {slab.half.x, .12f, .24f * extent.z};
                    slab.position.z -= extent.z * .45f;
                    slab.angular_velocity.x = 1.6f;
                    slab.instance_id = next_id++;
                    rigid.add(slab);
                }
            }
    }
    void accumulate_storm(float dt) {
        if (!config.storm.active || dt <= 0) return;
        const auto& st = config.storm;
        int n = int(water.cells.size()), cols = water.field.cols;
        bool blizzard = st.kind == "blizzard";
        for (int i = 0; i < n; ++i) {
            Vec2 p = water.point(i);
            float z = water.ground(i);
            Vec3 u10 = config.simulate_air ? air.velocity({p.x, p.y, z + 10.f}) : air.wind;
            Vec2 w2{u10.x, u10.y};
            if (dot(w2, w2) >= dot(storm_peak_wind[i], storm_peak_wind[i])) storm_peak_wind[i] = w2;
            float oro = 1.f;
            if (config.simulate_air) {
                Vec3 u12 = air.velocity({p.x, p.y, z + 12.f});
                float uh = std::max(2.f, length(Vec2{u12.x, u12.y}));
                oro = clampf(1.f + .6f * (u12.z / uh), .45f, 1.85f);
            }
            bool roof = fire.fuels[i].structure >= 0 && !fire.structures[fire.fuels[i].structure].collapsed;
            if (!roof) {
                float target_wet = blizzard ? .25f * saturate(st.precip_rate_mm_hr * oro / 30.f)
                                            : saturate(st.precip_rate_mm_hr * oro / 30.f);
                storm_wetness[i] = std::max(storm_wetness[i], target_wet * saturate(float(time + dt) / 180.f));
                if (st.hail_fraction > 0.f && st.precip_rate_mm_hr > 0.f) {
                    float add = dt * (st.precip_rate_mm_hr * oro / 36000.f) * st.hail_fraction;
                    water.hail[i] = saturate(water.hail[i] + add);
                }
            }
            if (st.enable_windthrow && !roof) {
                float spd = length(storm_peak_wind[i]);
                if (spd > 18.f) {
                    float canopy = fire.fuels[i].canopy_height > 0.f ? 1.f : .25f;
                    float rate = saturate((spd - 18.f) / 28.f) * canopy * .35f * saturate(dt / 60.f);
                    if (rate > 0.f) {
                        int dest = i;
                        Vec2 dir = storm_peak_wind[i] / std::max(1e-3f, spd);
                        int nx = std::clamp(i % cols + int(std::lround(dir.x)), 0, cols - 1);
                        int ny = std::clamp(i / cols - int(std::lround(dir.y)), 0, water.field.rows - 1);
                        int candidate = ny * cols + nx;
                        if (!water.solid[candidate]) dest = candidate;
                        storm_debris[dest] = saturate(storm_debris[dest] + rate);
                    }
                }
            }
        }
    }
    void step(float dt) {
        if (config.storm.active && config.simulate_air) {
            float gust = lerpf(1.f, config.storm.gust_factor, .5f - .5f * std::cos(kTwoPi * float(time) / 5.f));
            air.set_wind(base_wind * gust);
        }
        if (config.simulate_fire) {
            fire.step(dt, water, air, &rigid, config.simulate_air);
            for (auto& c : crowns) air.canopy_drag[c.air_cell] = 0;
            for (auto& c : crowns)
                air.canopy_drag[c.air_cell] += c.drag * (1 - .85f * fire.fuels[c.fuel].consumed);
            if (config.simulate_structures)
                for (auto& s : fire.structures) {
                    // The section modulus of a similarly charring rectangular
                    // member scales with the cube of remaining linear dimension.
                    float fraction = saturate(1 - s.fuel.char_m / s.timber_half_width_m);
                    if (!s.collapsed && fraction * fraction * fraction < s.service_load_ratio) collapse(s);
                }
        }
        if (config.simulate_air) air.step(dt);
        if (config.simulate_water) {
            if (config.simulate_fire) {
                auto& burn = water.field.burn_severity;
                burn.resize(fire.fuels.size());
                for (size_t i = 0; i < burn.size(); ++i) burn[i] = fire.severity(fire.fuels[i]);
            }
            water.step(dt, &air);
        }
        if (config.simulate_structures) {
            if (config.simulate_water) structure.snow_kg_m2 += .35f * water.snow_mm_hr * dt / 3600;
            for (auto& tree : trees) {
                if (tree.beam == SIZE_MAX) continue;
                auto& beam = structure.beams[tree.beam];
                for (size_t i = 0; i < beam.rest.nodes.size(); ++i) {
                    auto& n = beam.rest.nodes[i];
                    const auto& f = fire.fuels[tree.cell];
                    float height = n.pos.z - water.ground(tree.cell);
                    float flame = .0775f * std::pow(f.intensity_kw_m, .46f);
                    float exposure = 1 - smoothstep(std::max(1.f, flame), std::max(3.f, flame * 1.6f), height);
                    float remaining = saturate(1 - f.char_m * exposure / std::max(.001f, n.radius));
                    beam.char_loss[i] = std::max(beam.char_loss[i], 1 - remaining * remaining * remaining);
                }
            }
            structure.step(dt, rigid, &air, &water);
        }
        rigid.step(dt, &air, config.simulate_water ? &water : nullptr);
        structure.update_detached(rigid);
        if (config.storm.active) accumulate_storm(dt);
        time += dt;
    }
    // The plume costs far more than the fire that drives it, and only exists
    // where someone looks at it.
    std::shared_ptr<SmokePlume> smoke() {
        if (fire.smoke.empty()) return nullptr;
        Vec2 wind{air.wind.x, air.wind.y};
        if (!plume || length(wind - plume_wind) > 1e-3f) {
            ensure_plugin("science");
            auto plugin = active_plugin();
            if (!plugin || !plugin->create_smoke) return nullptr;
            SmokeSite site;
            site.view_min = view_min;
            site.view_max = view_max;
            if (!surroundings.empty()) {
                constexpr float margin = 200.f;
                float spacing = std::max(2.f, std::min(fire.smoke.spacing.x, fire.smoke.spacing.y));
                Vec2 lo = view_min - Vec2(margin), span = view_max + Vec2(margin) - lo;
                site.min_xy = lo;
                site.cols = std::max(2, int(std::ceil(span.x / spacing)));
                site.rows = std::max(2, int(std::ceil(span.y / spacing)));
                site.spacing = {span.x / site.cols, span.y / site.rows};
                size_t n = size_t(site.cols) * site.rows;
                site.ground_m.resize(n);
                site.building_m.resize(n);
                site.canopy_m.resize(n);
                for (int y = 0; y < site.rows; ++y)
                    for (int x = 0; x < site.cols; ++x) {
                        Vec2 p = lo + Vec2(x + .5f, y + .5f) * site.spacing;
                        size_t k = size_t(y) * site.cols + x;
                        int wi = water.locate(p);
                        if (wi >= 0) {
                            auto& f = fire.fuels[wi];
                            bool roof = f.structure >= 0 && !fire.structures[f.structure].collapsed;
                            site.ground_m[k] = water.ground(wi);
                            site.building_m[k] = roof ? std::max(0.f, f.roof_z - water.ground(wi)) : 0.f;
                            site.canopy_m[k] = f.canopy_height;
                        } else {
                            auto covers = [&](const RegionalDEM& d) {
                                return p.x >= d.min_xy.x && p.x <= d.max_xy.x && p.y >= d.min_xy.y && p.y <= d.max_xy.y;
                            };
                            auto level = std::find_if(surroundings.begin(), surroundings.end(), covers);
                            const auto& dem = level == surroundings.end() ? surroundings.back() : *level;
                            Vec2 dem_size = dem.max_xy - dem.min_xy;
                            float u = saturate((p.x - dem.min_xy.x) / std::max(1e-5f, dem_size.x)) * (dem.cols - 1);
                            float v = saturate((dem.max_xy.y - p.y) / std::max(1e-5f, dem_size.y)) * (dem.rows - 1);
                            int ix = std::min(int(u), dem.cols - 2), iy = std::min(int(v), dem.rows - 2);
                            const float* e = &dem.elevation_m[size_t(iy) * dem.cols + ix];
                            site.ground_m[k] = lerpf(lerpf(e[0], e[1], u - ix),
                                                     lerpf(e[dem.cols], e[dem.cols + 1], u - ix), v - iy);
                        }
                    }
            } else {
                site.min_xy = fire.smoke.min_xy;
                site.spacing = fire.smoke.spacing;
                site.cols = fire.smoke.cols;
                site.rows = fire.smoke.rows;
                for (int y = site.rows; y-- > 0;)
                    for (int x = 0; x < site.cols; ++x) {
                        int i = y * site.cols + x;
                        auto& f = fire.fuels[i];
                        bool roof = f.structure >= 0 && !fire.structures[f.structure].collapsed;
                        site.ground_m.push_back(water.ground(i));
                        site.building_m.push_back(roof ? std::max(0.f, f.roof_z - water.ground(i)) : 0);
                        site.canopy_m.push_back(f.canopy_height);
                    }
            }
            SmokeSpec spec = config.smoke;
            spec.wind_mps = plume_wind = wind;
            spec.seed = config.seed;
            plume = plugin->create_smoke(site, spec);
        }
        plume->advance(fire.smoke, time);
        return plume;
    }
    TerrainEventField fields(bool post_fire) {
        water.export_field();
        auto& f = water.field;
        size_t n = f.cell_count();
        if (config.simulate_fire) {
            fire.export_field(f, post_fire);
        } else if (prior_field) {
            auto carry = [&](std::vector<float>& dst, const std::vector<float>& src, float fallback) {
                if (src.empty()) return;
                dst.resize(n);
                for (int i = 0; i < int(n); ++i) dst[i] = prior_field->sample(src, water.point(i), fallback);
            };
            carry(f.burn_severity, prior_field->burn_severity, 0.f);
            carry(f.fire_arrival_s, prior_field->fire_arrival_s, -1.f);
            carry(f.fireline_intensity_kw_m, prior_field->fireline_intensity_kw_m, 0.f);
            carry(f.flame_length_m, prior_field->flame_length_m, 0.f);
            carry(f.char_temp_k, prior_field->char_temp_k, fire.ambient_k);
            carry(f.ash_cover, prior_field->ash_cover, 0.f);
        }
        f.wind_x.resize(n);
        f.wind_y.resize(n);
        for (int i = 0; i < int(n); ++i) {
            if (config.storm.active && i < int(storm_peak_wind.size()) &&
                dot(storm_peak_wind[i], storm_peak_wind[i]) > 0.f) {
                f.wind_x[i] = storm_peak_wind[i].x;
                f.wind_y[i] = storm_peak_wind[i].y;
            } else {
                auto p = water.point(i);
                auto u = config.simulate_air ? air.velocity({p.x, p.y, water.ground(i) + 10}) : air.wind;
                f.wind_x[i] = u.x;
                f.wind_y[i] = u.y;
            }
            if (config.storm.active) {
                f.wetness[i] = std::max(f.wetness[i], storm_wetness[i]);
                f.debris_cover[i] = std::max(f.debris_cover[i], storm_debris[i]);
            }
        }
        return f;
    }
    void generate_lightning(EventVolumes& volumes) const {
        if (!config.storm.active || config.storm.lightning_intensity <= .05f) return;
        const auto& st = config.storm;
        int n = int(water.cells.size()), cols = water.field.cols, rows = water.field.rows;
        std::vector<float> top_z(n), weights(n);
        float z_min = INFINITY;
        for (int i = 0; i < n; ++i) {
            float gz = water.ground(i);
            z_min = std::min(z_min, gz);
            float h = gz;
            const auto& f = fire.fuels[i];
            if (f.structure >= 0 && !fire.structures[f.structure].collapsed && std::isfinite(f.roof_z))
                h = std::max(h, f.roof_z);
            if (f.canopy_height > 0.f) h = std::max(h, gz + f.canopy_height);
            top_z[i] = h;
        }
        double total_w = 0;
        for (int i = 0; i < n; ++i) {
            int x = i % cols, y = i / cols;
            // Margin away from outer boundary so bolt sits visibly within the domain.
            if (x == 0 || y == 0 || x + 1 == cols || y + 1 == rows) continue;
            float mean_nbr = .25f * (water.ground(i - 1) + water.ground(i + 1) +
                                     water.ground(i - cols) + water.ground(i + cols));
            float prom = std::max(0.f, top_z[i] - mean_nbr);
            float rel = std::max(0.f, top_z[i] - z_min);
            float w = rel + 2.5f * prom + .5f;
            weights[i] = w * w;
            total_w += weights[i];
        }
        if (total_w <= 0) return;
        Rng rng(Seed::from_u64(config.seed).child("lightning", uint64_t(time * 10)));
        int count = std::max(1, int(std::round(st.lightning_intensity * 2.f)));
        std::vector<Vec2> chosen;
        for (int b = 0; b < count; ++b) {
            int strike_cell = -1;
            for (int attempt = 0; attempt < 8; ++attempt) {
                double u = rng.uniform() * total_w, acc = 0;
                int cand = -1;
                for (int i = 0; i < n; ++i) {
                    acc += weights[i];
                    if (acc >= u) {
                        cand = i;
                        break;
                    }
                }
                if (cand < 0) continue;
                Vec2 xy = water.point(cand);
                bool far = true;
                for (Vec2 prev : chosen)
                    if (length(xy - prev) < .2f * std::min(box.extent().x, box.extent().y)) far = false;
                strike_cell = cand;
                if (far) break;
            }
            if (strike_cell < 0) continue;
            Vec2 strike = water.point(strike_cell);
            chosen.push_back(strike);
            float gz = top_z[strike_cell];
            float cloud_z = gz + 420.f;
            LightningBolt bolt;
            Vec3 cur{strike.x + rng.range(-25.f, 25.f), strike.y + rng.range(-25.f, 25.f), cloud_z};
            constexpr int steps = 16;
            for (int k = 0; k < steps; ++k) {
                float frac = float(k + 1) / steps;
                float jx = rng.range(-12.f, 12.f) * (1.f - frac);
                float jy = rng.range(-12.f, 12.f) * (1.f - frac);
                Vec3 next{lerpf(cur.x, strike.x, frac) + jx, lerpf(cur.y, strike.y, frac) + jy,
                          lerpf(cloud_z, gz, frac)};
                float rad = lerpf(.19f, .13f, frac);
                bolt.segments.push_back({cur, next, rad, 1.f});
                // Stepped-leader side branches in mid-air.
                if (k >= 2 && k <= 11 && rng.chance(.38f)) {
                    Vec3 bcur = next;
                    float bx = rng.range(-1.f, 1.f), by = rng.range(-1.f, 1.f);
                    Vec2 bv{bx + 1e-4f, by};
                    Vec2 bdir = bv / std::max(1e-5f, length(bv));
                    int bsteps = rng.range_int(3, 5);
                    for (int s = 0; s < bsteps; ++s) {
                        float bf = float(s + 1) / bsteps;
                        float step_xy = rng.range(10.f, 22.f);
                        float step_z = rng.range(14.f, 28.f);
                        float jbx = rng.range(-6.f, 6.f), jby = rng.range(-6.f, 6.f);
                        Vec3 bnext{bcur.x + bdir.x * step_xy + jbx, bcur.y + bdir.y * step_xy + jby,
                                   std::max(gz + 8.f, bcur.z - step_z)};
                        bolt.segments.push_back({bcur, bnext, rad * lerpf(.55f, .22f, bf), lerpf(.65f, .25f, bf)});
                        bcur = bnext;
                    }
                }
                cur = next;
            }
            bolt.flash_center = {strike.x, strike.y, gz + 120.f};
            bolt.point_light_power = 180000.f * st.lightning_intensity;
            volumes.lightning.push_back(std::move(bolt));
        }
    }
    Model geometry(RenderScene& scene, bool post_fire = false) {
        Model model;
        model.placements = base;
        scene.volumes = initial;
        if (config.storm.active && config.storm.precip_rate_mm_hr > 0) {
            const auto& st = config.storm;
            bool blizzard = st.kind == "blizzard", hail = st.kind == "hailstorm";
            auto& pr = scene.volumes.precipitation;
            pr.type = blizzard ? PrecipitationVolume::Type::Snow
                               : (hail ? PrecipitationVolume::Type::Hail : PrecipitationVolume::Type::Rain);
            pr.rate_mm_hr = st.precip_rate_mm_hr;
            pr.seed = config.seed + uint64_t(time * 1000);
            pr.wind_mps = base_wind;
            pr.fall_speed_mps = blizzard ? 1.2f : (hail ? 14.f : 7.5f);
            pr.drop_radius_m = blizzard ? .0032f : (hail ? .008f : .0018f);
            pr.exposure_s = .012f;
            pr.curtain_base_z_m = box.min.z - 20.f;
            pr.curtain_top_z_m = box.min.z + 900.f;
            pr.curtain_extinction = saturate(st.precip_rate_mm_hr / 120.f) * .004f;
        } else if (water.rain_mm_hr > 0 || water.snow_mm_hr > 0) {
            bool snow = water.snow_mm_hr > 0 && water.rain_mm_hr <= 0;
            auto& pr = scene.volumes.precipitation;
            pr.type = snow ? PrecipitationVolume::Type::Snow : PrecipitationVolume::Type::Rain;
            pr.rate_mm_hr = snow ? water.snow_mm_hr * .1f : water.rain_mm_hr;
            pr.seed = config.seed + uint64_t(time * 1000);
            pr.wind_mps = air.wind;
            pr.fall_speed_mps = snow ? 1.2f : 7.5f;
            pr.drop_radius_m = snow ? .0032f : .00085f;
            pr.exposure_s = .0085f;
            pr.curtain_base_z_m = box.min.z;
            pr.curtain_top_z_m = box.max.z;
            pr.curtain_extinction = std::min(.00062f, .000031f * std::pow(pr.rate_mm_hr, .58f));
        }
        generate_lightning(scene.volumes);
        auto field = std::make_shared<TerrainEventField>(fields(post_fire));
        scene.terrain.event_field = field;
        if (scene.terrain.positions.size() != heights.size())
            throw std::invalid_argument("Terrain mismatch on sync");
        std::vector<float> dz(water.cells.size());
        for (size_t i = 0; i < dz.size(); ++i) dz[i] = water.cells[i].bed_change + water.cells[i].snow;
        bool changed = false;
        for (size_t i = 0; i < heights.size(); ++i) {
            auto& p = scene.terrain.positions[i];
            Vec2 xy{p.x, p.y};
            if (!field->in_bounds(xy)) continue;
            float z = heights[i] + field->sample(dz, xy);
            changed |= p.z != z;
            p.z = z;
        }
        if (changed) geom_ops::compute_normals(scene.terrain);
        for (auto& a : model.placements)
            if (a.asset) {
                auto anchor = a.world_transform.relative_to({}).transform_point({});
                Vec2 p{anchor.x, anchor.y};
                if (field->in_bounds(p)) {
                    a.state.moisture = std::max(a.state.moisture, field->sample(field->wetness, p));
                    a.state.snow = std::max(a.state.snow, saturate(field->sample(field->snow_depth_m, p) * 10));
                }
                if (auto it = buildings.find(a.state.instance_id); it != buildings.end()) {
                    auto& building = fire.structures[it->second];
                    auto& f = building.fuel;
                    a.state.scorch = std::max(a.state.scorch, saturate(fire.severity(f) * 3));
                    a.state.char_temp_k = post_fire ? fire.ambient_k :
                        ThermalFireSolver::brightness(f.temperature_k, f.emissivity, fire.ambient_k);
                    if (building.collapsed) a.asset = nullptr;
                }
            }
        std::unordered_map<const AssetGeometry*, const AssetGeometry*> bare;
        for (auto& t : trees) {
            auto& a = model.placements[t.placement];
            auto& f = fire.fuels[t.cell];
            a.state.scorch = std::max(a.state.scorch, saturate(fire.severity(f) * 2 + f.char_m * 10));
            if (post_fire) a.state.char_temp_k = fire.ambient_k;
            else if (f.arrival >= 0) {
                // The cambium holds heat after the fine surface fuels go out.
                float hot = smoothstep(600, 1000, f.temperature_k) * smoothstep(.04f, .4f, a.state.scorch);
                a.state.char_temp_k = lerpf(f.temperature_k, std::max(f.temperature_k, 1320.f), hot);
            }
            if (t.beam == SIZE_MAX) {
                // Static crowns share one stripped prototype, even on a whole burned tile.
                if (a.state.scorch >= .92f && !a.asset->instances.empty()) {
                    auto& snag = bare[a.asset];
                    if (!snag) {
                        auto& copy = model.geometry();
                        copy = *a.asset;
                        copy.instances.clear();
                        copy.prototypes.clear();
                        snag = &copy;
                    }
                    a.asset = snag;
                }
                continue;
            }
            if (time == 0 && !post_fire) continue;
            auto& copy = model.geometry();
            copy = *a.asset;
            // Retain the same shoots as cumulative damage increases. Independent
            // draws per frame would make the crown flicker or regrow.
            float loss = smoothstep(.25f, .92f, a.state.scorch);
            if (loss > 0) {
                // Fine shoots can be consumed before the scaffold fails.
                // Keep larger members and the bark surface curves.
                std::erase_if(copy.curves, [&](const CurveSet& curve) {
                    return curve.type == CurveSet::CurveType::RoundBSpline &&
                           std::all_of(curve.vertices.begin(), curve.vertices.end(),
                                       [&](Vec4 v) { return v.w < f.char_m; });
                });
                auto key = Seed::from_u64(config.seed).child("defoliation", a.state.instance_id);
                for (auto& group : copy.instances) {
                    InstanceGroup retained;
                    retained.prototype_index = group.prototype_index;
                    auto group_key = key.child(group.prototype_index);
                    for (size_t j = 0; j < group.count(); ++j) {
                        if (Rng(group_key.child(j)).uniform() < loss) continue;
                        retained.add(group.transforms[j],
                                     j < group.states.size() ? group.states[j] : InstanceState{});
                    }
                    group = std::move(retained);
                }
            }
            skin(copy, structure.beams[t.beam], a.world_transform.relative_to({}), config.seed + a.state.instance_id);
            a.asset = &copy;
        }
        for (auto& span : spans) {
            auto& a = model.placements[span.placement];
            auto& copy = model.geometry();
            copy = *a.asset;
            update_lines(copy, a.world_transform.relative_to({}), span, structure);
            a.asset = &copy;
        }
        std::unordered_set<size_t> represented;
        for (auto& d : dynamic) {
            model.placements[d.placement].world_transform =
                Mat4d::from_mat4(rigid.bodies[d.body].transform() * d.local);
            represented.insert(d.body);
        }
        for (auto& b : structure.beams)
            for (int id : b.detached)
                if (id >= 0) represented.insert(size_t(id));
        for (size_t i = 0; i < rigid.bodies.size(); ++i)
            if (!represented.contains(i)) {
                auto& b = rigid.bodies[i];
                auto& asset = model.geometry();
                bool log = b.half.z > 2 * std::max(b.half.x, b.half.y);
                asset.asset_name = log ? "log" : "rubble";
                if (log) {
                    auto seed = Seed::from_u64(config.seed).child("driftwood", b.instance_id);
                    Rng random(seed);
                    TubeGraph wood;
                    float phase = random.uniform() * kTwoPi;
                    int parent = -1;
                    auto bark = mat_id(BuiltinMaterial::PonderosaBarkOuter);
                    for (int k = 0; k <= 9; ++k) {
                        float u = float(k) / 9;
                        Vec3 p{.16f * b.half.x * std::sin(5 * u + phase),
                               .20f * b.half.y * std::cos(7 * u + phase), (2 * u - 1) * b.half.z};
                        float radius = b.half.x * (1 - .21f * u) * random.range(.92f, 1.07f);
                        parent = wood.add_node({p, radius, parent, bark, 10});
                        if (k > 0 && k < 9 && random.chance(.55f)) {
                            float theta = phase + k * 2.4f;
                            Vec3 d = Vec3{std::cos(theta), std::sin(theta), random.range(.15f, 1.1f)} * radius;
                            int fork = wood.add_node({p + d * .95f, .29f * radius, parent, bark, 10, 1});
                            wood.add_node({p + d * random.range(1.2f, 2.9f), radius * .11f, fork,
                                           mat_id(BuiltinMaterial::PonderosaSapwood), 10, 1});
                        }
                    }
                    auto m = geom_ops::mesh_tube_graph(
                        wood, {.radial_segments_base = 24, .bark_ridge_depth = .12f}, seed);
                    for (size_t j = 0; j < m.positions.size(); ++j) {
                        auto& p = m.positions[j];
                        if (std::abs(p.z) > .985f * b.half.z) p.z += random.range(-.055f, .055f);
                    }
                    geom_ops::compute_normals(m);
                    asset.meshes.push_back(std::move(m));
                } else
                    asset.meshes.push_back(
                        geom_ops::make_beveled_box(b.half, .018f, mat_id(BuiltinMaterial::WeatheredTimber), 13));
                asset.bounds = geom_ops::compute_asset_bounds(asset);
                model.placements.push_back({&asset,
                                            Mat4d::from_mat4(b.transform()),
                                            {.instance_id = b.instance_id, .moisture = log ? 1.f : 0.f}});
            }
        if (config.simulate_water && config.generate_water_mesh) {
            auto mesh = water.water_mesh(scene.materials, time);
            if (!mesh.empty()) {
                auto& asset = model.geometry();
                asset.asset_name = "flood_water";
                asset.bounds = geom_ops::compute_mesh_bounds(mesh);
                asset.meshes.push_back(std::move(mesh));
                model.placements.push_back({&asset});
            }
        }
        std::erase_if(model.placements, [](auto& a) { return !a.asset; });
        if (post_fire) {
            scene.volumes.smoke.reset();
            scene.volumes.fire_lights.clear();
            return model;
        }
        if (auto rising = smoke()) scene.volumes.smoke = rising;
        if (!fire.brands.empty()) {
            auto& asset = model.geometry();
            asset.asset_name = "firebrands";
            auto& c = asset.curves.emplace_back();
            c.material = mat_id(BuiltinMaterial::PineDuffLitter);
            c.part = 10;
            for (auto& e : fire.brands)
                c.add_strand({e.position - e.velocity * .021f, e.position}, {.008f, .022f});
            asset.bounds = geom_ops::compute_asset_bounds(asset);
            model.placements.push_back({&asset, {}, {.scorch = .82f, .char_temp_k = 1460}});
        }
        // Distribute the light budget across the burning area. Taking the
        // first active cells in raster order illuminates just one roof edge.
        std::array<FireLightSample, 36> lights{};
        auto span = box.extent();
        for (int i = 0; i < int(fire.fuels.size()); ++i) {
            auto& f = fire.fuels[i];
            if (f.intensity_kw_m <= 0) continue;
            auto p = water.point(i);
            Vec3 pos{p.x, p.y, water.ground(i) + 1.5f};
            if (f.structure >= 0 && !fire.structures[f.structure].collapsed) pos.z = f.roof_z + 1;
            Vec3 uv = (pos - box.min) / span;
            auto& light = lights[std::clamp(int(uv.x * 6), 0, 5) + 6 * std::clamp(int(uv.y * 6), 0, 5)];
            float power = .004f * std::min(5000.f, f.intensity_kw_m);
            light.position += pos * power;
            light.rgb_power += Vec3{1, .29f, .065f} * power;
            light.radius_m = std::hypot(light.radius_m, .45f * water.dx);
        }
        for (auto& light : lights) {
            if (!light.rgb_power.x) continue;
            light.position *= 1 / light.rgb_power.x;
            light.nir_power = 2 * light.rgb_power.x;
            scene.volumes.fire_lights.push_back(light);
        }
        return model;
    }
};

PhysicsWorld::PhysicsWorld(const RenderScene& s, const CompiledTile* t, WorldConfig c)
    : state(std::make_unique<State>(s, t, c)) {}
PhysicsWorld::PhysicsWorld(const CompiledTile& t, WorldConfig c) : PhysicsWorld(t.scene, &t, c) {}
PhysicsWorld::PhysicsWorld(const RenderScene& s, WorldConfig c) : PhysicsWorld(s, nullptr, c) {}
PhysicsWorld::~PhysicsWorld() = default;
EulerianFluid3D& PhysicsWorld::air() {
    return state->air;
}
HydroErosionSolver& PhysicsWorld::water() {
    return state->water;
}
StructuralSolver& PhysicsWorld::structures() {
    return state->structure;
}
RigidBodySolver& PhysicsWorld::rigid() {
    return state->rigid;
}
ThermalFireSolver& PhysicsWorld::fire() {
    return state->fire;
}
std::shared_ptr<SmokePlume> PhysicsWorld::smoke() {
    return state->smoke();
}
double PhysicsWorld::time_s() const {
    return state->time;
}
void PhysicsWorld::step(float dt) {
    if (!(dt > 0 && std::isfinite(dt))) throw std::invalid_argument("Invalid physics step");
    state->step(dt);
}
void PhysicsWorld::advance(double duration, float dt) {
    if (!(duration >= 0 && std::isfinite(duration) && dt > 0 && std::isfinite(dt)))
        throw std::invalid_argument("Invalid physics interval");
    // A float keyframe can lie a few ulps past an exact step boundary.
    // Never estimate nodal velocities over a rounding-error-sized last step.
    if (duration == 0) return;
    double count = std::ceil(duration / dt - 1e-5);
    if (count > 1e8) throw std::invalid_argument("Too many physics steps");
    int n = std::max(1, int(count));
    double end = state->time + duration;
    for (int i = 1; i < n; ++i) step(dt);
    step(float(duration - double(n - 1) * dt));
    state->time = end;
}
void PhysicsWorld::advance_storm(double duration, float air_dt) {
    if (!(duration >= 0 && std::isfinite(duration) && air_dt > 0 && std::isfinite(air_dt)))
        throw std::invalid_argument("Invalid storm duration or step");
    if (duration == 0) return;
    double spin = std::min(duration, 8.0);
    advance(spin, air_dt);
    double rem = duration - spin;
    if (rem > 1e-6) {
        if (state->config.simulate_water && (state->water.rain_mm_hr > 0 || state->water.snow_mm_hr > 0)) {
            state->water.step(float(rem), state->config.simulate_air ? &state->air : nullptr);
            if (state->config.simulate_structures)
                state->structure.snow_kg_m2 += .35f * state->water.snow_mm_hr * float(rem) / 3600;
        }
        state->accumulate_storm(float(rem));
        state->time += rem;
    }
}
void PhysicsWorld::sync_to_scene(RenderScene& scene) {
    auto m = state->geometry(scene);
    scene.assets = std::move(m.placements);
    state->owned = std::move(m.generated);
}
void PhysicsWorld::sync_to_tile(CompiledTile& tile, bool post_fire) {
    auto m = state->geometry(tile.scene, post_fire);
    tile.scene.assets = std::move(m.placements);
    tile.event_field = tile.scene.terrain.event_field;
    auto& ids = state->tile_assets;
    std::erase_if(tile.prototypes, [&](auto& p) { return ids.contains(p.get()); });
    ids.clear();
    for (auto& a : m.generated) {
        ids.insert(a.get());
        tile.prototypes.push_back(std::move(a));
    }
    std::unordered_map<uint32_t, InstanceMeta*> meta;
    for (auto& a : tile.instances) meta[a.instance_id] = &a;
    for (auto& a : tile.scene.assets)
        if (auto it = meta.find(a.state.instance_id); it != meta.end()) {
            auto& item = *it->second;
            item.burn_severity = a.state.scorch;
            Vec2 p{float(a.world_transform.m[3]), float(a.world_transform.m[7])};
            if (tile.event_field->in_bounds(p))
                item.flood_depth_m = tile.event_field->sample(tile.event_field->water_depth_m, p);
        }
    for (auto& tree : state->trees) {
        auto it = meta.find(state->base[tree.placement].state.instance_id);
        if (it == meta.end()) continue;
        if (tree.beam != SIZE_MAX) {
            auto& beam = state->structure.beams[tree.beam];
            it->second->wind_damage =
                std::any_of(beam.detached.begin(), beam.detached.end(), [](int v) { return v >= 0; }) ? 1 : 0;
        } else if (state->config.storm.active && state->config.storm.enable_windthrow &&
                   tree.cell >= 0 && tree.cell < int(state->storm_peak_wind.size())) {
            float gust = length(state->storm_peak_wind[tree.cell]);
            it->second->wind_damage = std::max(it->second->wind_damage, saturate((gust - 22.f) / 26.f));
        }
    }
}
Snapshot PhysicsWorld::snapshot(bool include_fields, bool post_fire) const {
    Snapshot s;
    s.time_s = time_s();
    s.bodies = state->rigid.bodies;
    if (!post_fire) s.brands = state->fire.brands;
    if (include_fields) {
        s.field = state->fields(post_fire);
        if (auto plume = post_fire ? nullptr : state->smoke())
            for (int i = 0; i < int(s.field.cell_count()); ++i)
                s.smoke.push_back(plume->column(state->water.point(i)));
    }
    for (auto& a : state->base) {
        auto pose = a.world_transform.relative_to({});
        s.instances.push_back({a.state.instance_id, pose.transform_point({}), {}, {}, pose, {}, {}});
    }
    for (auto& t : state->trees) {
        if (t.beam == SIZE_MAX) continue;
        auto& m = s.instances[t.placement];
        auto& b = state->structure.beams[t.beam];
        m.frames = b.frame;
        for (size_t i = 0; i < b.rest.nodes.size(); ++i) {
            auto p = b.deformed.nodes[i].pos;
            m.nodes.push_back(p);
            m.linear += b.velocity[i];
            Vec3 d = p - m.center;
            m.angular += cross(d, b.velocity[i]) / std::max(.05f, length_sq(d));
        }
        m.linear *= 1.f / m.nodes.size();
        m.angular *= 1.f / m.nodes.size();
    }
    for (auto& span : state->spans) {
        auto& m = s.instances[span.placement];
        for (size_t i = 0; i < span.count; ++i) {
            auto& c = state->structure.cables[span.start + i];
            m.nodes.insert(m.nodes.end(), c.points.begin(), c.points.end());
            m.linear += c.velocity / float(span.count);
        }
    }
    for (auto& b : s.bodies)
        if (b.instance_id) {
            Motion m{b.instance_id, b.position, b.velocity, b.angular_velocity, b.transform(), {}, {}};
            auto it = std::find_if(s.instances.begin(), s.instances.end(),
                                   [&](auto& a) { return a.id == b.instance_id; });
            if (it == s.instances.end())
                s.instances.push_back(m);
            else
                *it = m;
        }
    return s;
}

SmokeColumn Snapshot::column(Vec2 p) const {
    if (smoke.empty() || !field.in_bounds(p)) return {};
    Vec2 size = field.max_xy - field.min_xy;
    int x = int(std::lround((p.x - field.min_xy.x) / size.x * (field.cols - 1)));
    int y = int(std::lround((field.max_xy.y - p.y) / size.y * (field.rows - 1)));
    return smoke[size_t(y) * field.cols + x];
}

FlowAOV scene_flow(const RenderResult& image, const CameraSpec& c, const Snapshot& before, const Snapshot& after,
                   const CameraSpec& target) {
    auto n = image.depth.size();
    if (image.width != c.width || image.height != c.height || image.instance_id.size() != n ||
        n != size_t(c.width) * c.height)
        throw std::invalid_argument("Flow requires aligned depth and instance AOVs");
    View first(c), last(target);
    std::unordered_map<uint32_t, const Motion*> a, b;
    for (auto& m : before.instances) a[m.id] = &m;
    for (auto& m : after.instances) b[m.id] = &m;
    FlowAOV out;
    out.scene_m.resize(n);
    out.pixels.resize(n);
    out.valid.resize(n);
    for (size_t i = 0; i < n; ++i) {
        if (image.depth[i] <= 0) continue;
        Vec2 pixel{float(i % c.width) + .5f, float(i / c.width) + .5f};
        Vec3 p = first.lift(pixel, image.depth[i] + image.depth_offset_m), q = p;
        auto id = image.instance_id[i];
        // More than half the nadir signal is occluded beyond tau = ln(2).
        // Use the extinction-weighted motion for that column, as with moving water.
        auto smoke = first.ortho && first.forward.z == -1 ? before.column({p.x, p.y}) : SmokeColumn{};
        if (smoke.optical_depth > .69314718f && smoke.height_m > p.z) {
            p.z = smoke.height_m;
            q = p + smoke.velocity * float(after.time_s - before.time_s);
        } else if (id && a.contains(id)) {
            if (!b.contains(id)) continue;
            auto& src = *a[id];
            auto& dst = *b[id];
            if (!src.nodes.empty() && src.nodes.size() == dst.nodes.size()) {
                float best = INFINITY;
                for (size_t j = 0; j < src.nodes.size(); ++j) {
                    float d = length_sq(p - src.nodes[j]);
                    if (d < best) {
                        best = d;
                        Vec3 offset = p - src.nodes[j];
                        if (j < src.frames.size() && j < dst.frames.size())
                            offset = dst.frames[j].transform_vector(
                                src.frames[j].inverse_affine().transform_vector(offset));
                        q = dst.nodes[j] + offset;
                    }
                }
            } else
                q = (dst.pose * src.pose.inverse_affine()).transform_point(p);
        } else if (i < image.part_id.size() && image.part_id[i] == 4 && before.field.in_bounds({p.x, p.y})) {
            auto& f = before.field;
            Vec2 xy{p.x, p.y};
            q += Vec3{f.sample(f.water_vel_x, xy), f.sample(f.water_vel_y, xy), 0} *
                 float(after.time_s - before.time_s);
        }
        if (dot(q - last.eye, last.forward) <= 0) continue;
        out.scene_m[i] = q - p;
        out.pixels[i] = last.project(q) - first.project(p);
        out.valid[i] = 1;
    }
    return out;
}
} // namespace sierra::physics
