#include "world_internal.hpp"

namespace sierra::tile {
// Every field is optional; see sierra/ground_gen.hpp.
void read_ground(Builder& b, const Value& root, const fs::path& dir) {
    auto& t = b.tile;
    auto& v = root.object("ground");
    auto& g = b.cover;
    if (v.find("biome")) g.biome = ground::parse_ground_biome(v.at("biome").as<std::string>());
    g.density = v.get("detail_density", 1.f);
    if (!(g.density >= 0)) throw std::runtime_error("detail_density must be nonnegative");
    g.rows = v.get("rows", t.rows);
    g.cols = v.get("cols", t.cols);
    if (g.rows < 2 || g.cols < 2 || size_t(g.rows) * g.cols > INT32_MAX) throw std::runtime_error("Invalid ground grid");
    if (!t.passes.massing) return;
    Fields fields(v, "ground");
    auto mask = [&](const char* field, std::vector<float>& data) {
        if (!fields.has(field)) return;
        data = raster<float>(t, fields, field, dir, size_t(g.rows) * g.cols);
        for (float& x : data) {
            if (!std::isfinite(x)) invalid(fields.field(field), "must be finite");
            x = saturate(x);
        }
    };
    if (t.passes.materials || t.passes.micro_detail) mask("moisture_f32", g.moisture);
    if (t.passes.materials && !g.moisture.empty()) {
        // The renderer reads wetness from the raster it already samples for reflectance.
        auto& shared = t.scene.terrain.terrain_raster;
        auto r = shared ? std::make_shared<TerrainRaster>(*shared) : std::make_shared<TerrainRaster>();
        if (!shared) {
            r->min_xy = t.min_xy;
            r->max_xy = t.max_xy;
        } else if (length(r->min_xy - t.min_xy) > 1e-3f || length(r->max_xy - t.max_xy) > 1e-3f)
            invalid(fields.field("moisture_f32"), "covers the tile, so terrain.bounds_xy must match bounds_xy");
        r->moisture = g.moisture;
        r->moisture_rows = g.rows;
        r->moisture_cols = g.cols;
        shared = std::move(r);
    }
    if (!t.passes.micro_detail) return;
    mask("wear_f32", g.wear);
    mask("gravel_f32", g.gravel);
    mask("canopy_f32", g.canopy);
    mask("burn_f32", g.burn);
    mask("understory_f32", g.understory);
    mask("refuse_f32", g.refuse);
}

namespace {
ground::GroundBiome infer_biome(const Builder& b, const Value& root) {
    using ground::GroundBiome;
    bool conifers = 2 * b.conifers > b.trees;
    if (conifers && b.trees > b.structures) return GroundBiome::MontaneConifer;
    // Real2Sim suburbs also name a soil material. Unlike a camp they have paved streets.
    auto soil = root.at("terrain").get("default_ground_material", "");
    bool paved = std::any_of(b.lanes.begin(), b.lanes.end(), [](auto& lane) { return !lane.unpaved; });
    Vec2 span = b.tile.max_xy - b.tile.min_xy;
    float per_hectare = b.structures / (span.x * span.y * 1e-4f);
    if ((soil == "sierra_soil" || soil == "gravel_road") && !paved && b.structures >= 8 && per_hectare >= 10)
        return GroundBiome::CampEarth;
    return conifers ? GroundBiome::MontaneConifer : GroundBiome::Default;
}

bool wild(ground::GroundBiome biome) {
    using ground::GroundBiome;
    return biome != GroundBiome::Default && biome != GroundBiome::CampEarth && biome != GroundBiome::InformalSettlement;
}

float signed_distance(const Polygon& p, Vec2 q, Vec2* foot = nullptr) {
    float best = INFINITY;
    bool inside = false;
    for (size_t i = 0, j = p.size() - 1; i < p.size(); j = i++) {
        Vec2 d = p[i] - p[j], r = q - p[j], c = p[j] + d * saturate(dot(r, d) / std::max(1e-10f, dot(d, d)));
        if (length(q - c) < best) {
            best = length(q - c);
            if (foot) *foot = c;
        }
        if ((p[i].y > q.y) != (p[j].y > q.y) && q.x < p[j].x + d.x * (q.y - p[j].y) / d.y) inside = !inside;
    }
    return inside ? -best : best;
}

// Counterclockwise, from Andrew's monotone chain.
Polygon hull(std::vector<Vec2> p) {
    auto before = [](Vec2 a, Vec2 b) { return a.x != b.x ? a.x < b.x : a.y < b.y; };
    std::sort(p.begin(), p.end(), before);
    Polygon out;
    for (int side = 0; side < 2; ++side) {
        size_t base = out.size();
        for (Vec2 q : p) {
            while (out.size() >= base + 2 && cross2(out.back() - out[out.size() - 2], q - out.back()) <= 0) out.pop_back();
            out.push_back(q);
        }
        out.pop_back();
        std::reverse(p.begin(), p.end());
    }
    return out;
}

// Soil and litter banked against something that has lain or grown in one place for years. Whatever creeps downhill
// stops at its upper side, and the lower side keeps a thin apron.
struct Collar {
    Polygon edge; // where the object meets the ground
    Vec2 middle, uphill; // the latter is as long as the slope is steep, up to 1
    float height = 0, reach = 0, seed = 0;

    // Share of the full height, 1 at the object and 0 past the reach.
    float bank(Vec2 p) const {
        Vec2 foot;
        float d = signed_distance(edge, p, &foot);
        Vec2 out = d > 1e-4f ? (p - foot) / d : unit(p - middle);
        float side = dot(out, uphill), waver = gradient_noise({p.x * 1.7f, p.y * 1.7f, seed});
        float x = std::max(0.f, d) / (reach * (1 + .45f * side) * (1 + .5f * waver));
        return x >= 1 ? 0 : (1 - x) * (1 - x) * (.55f + .75f * std::max(0.f, side) + .35f * std::min(0.f,
                side)) * (1 + .4f * waver);
    }
    float at(Vec2 p) const {
        float share = bank(p);
        return share <= 0 ? 0 : height * share + .016f * std::min(1.f, 4 * share) * fbm({p.x * 6, p.y * 6, seed}, 3);
    }
};

struct Collars {
    static constexpr float kCell = 4;
    std::vector<Collar> all;
    std::map<std::pair<int, int>, std::vector<uint32_t>> cells;

    void add(Collar c) {
        AABB box;
        for (Vec2 p : c.edge) box.expand(xyz(p));
        float past = 2.2f * c.reach;
        for (int y = int(std::floor((box.min.y - past) / kCell)); y <= int(std::floor((box.max.y + past) / kCell)); ++y)
            for (int x = int(std::floor((box.min.x - past) / kCell)); x <= int(std::floor((box.max.x + past) / kCell)); ++x)
                cells[{x, y}].push_back(uint32_t(all.size()));
        all.push_back(std::move(c));
    }
    template <class Visit> void near(Vec2 p, Visit visit) const {
        auto it = cells.find({int(std::floor(p.x / kCell)), int(std::floor(p.y / kCell))});
        if (it == cells.end()) return;
        for (auto i : it->second) visit(all[i]);
    }
};

// The outline of a placed model at ground level.
Polygon waist(Builder& b, const PlacedAsset& placed) {
    Mat4 frame = placed.world_transform.relative_to({});
    std::vector<Vec2> around;
    for (auto& box : b.contacts.at(placed.asset)) {
        Vec3 c = box.center();
        float ground = b.tile.elevation({frame.transform_point(c).x, frame.transform_point(c).y});
        if (frame.transform_point({c.x, c.y, box.min.z}).z > ground + .04f ||
            frame.transform_point({c.x, c.y, box.max.z}).z < ground - .02f)
            continue;
        for (int k = 0; k < 4; ++k) {
            Vec3 q = frame.transform_point({k & 1 ? box.max.x : box.min.x, k & 2 ? box.max.y : box.min.y, c.z});
            around.push_back({q.x, q.y});
        }
    }
    return around.size() < 3 ? Polygon{} : hull(std::move(around));
}

Collars bank_soil(Builder& b) {
    auto& t = b.tile;
    Collars out;
    for (auto& placed : t.scene.assets) {
        if (placed.asset->category == "vegetation.companion") continue;
        auto options = b.prop_options.find(placed.state.instance_id);
        if (options == b.prop_options.end() || !(options->second.seat_collar > 0)) continue;
        Collar c;
        c.edge = waist(b, placed);
        if (c.edge.size() < 3) continue;
        float area = 0;
        for (size_t i = 0, j = c.edge.size() - 1; i < c.edge.size(); j = i++) {
            area += .5f * cross2(c.edge[j], c.edge[i]);
            c.middle += c.edge[i] / float(c.edge.size());
        }
        float span = std::max(.6f, std::sqrt(std::max(0.f, area)));
        Vec2 dx{span, 0}, dy{0, span};
        Vec2 grade{(t.elevation(c.middle + dx) - t.elevation(c.middle - dx)) / (2 * span),
                   (t.elevation(c.middle + dy) - t.elevation(c.middle - dy)) / (2 * span)};
        c.uphill = grade * (std::min(1.f, 4 * length(grade)) / std::max(1e-4f, length(grade)));
        float tall = placed.asset->bounds.max.z * length(placed.world_transform.relative_to({}).transform_vector({0, 0, 1}));
        c.height = options->second.seat_collar * std::min(clampf(.15f * std::sqrt(span), .05f, .28f), .4f * std::max(.1f, tall));
        c.reach = 3.6f * c.height + .10f;
        c.seed = 1.37f * float(placed.state.instance_id % 4096);
        out.add(std::move(c));
    }
    if (out.all.empty()) return out;

    // One mesh for all of them, painted like the terrain that it covers.
    auto& land = t.scene.terrain;
    Mesh m;
    m.terrain_raster = land.terrain_raster;
    m.albedo_blend = land.albedo_blend;
    auto soil = std::find(land.face_parts.begin(), land.face_parts.end(), PartId(1));
    if (soil == land.face_parts.end()) soil = land.face_parts.begin(); // rock everywhere
    const auto earth = land.face_materials[size_t(soil - land.face_parts.begin())];
    for (auto& c : out.all) {
        std::vector<Vec2> foot, away;
        for (size_t i = 0; i < c.edge.size(); ++i) {
            Vec2 a = c.edge[i], next = c.edge[(i + 1) % c.edge.size()], prior = c.edge[(i + c.edge.size() - 1) % c.edge.size()];
            Vec2 n0 = Vec2(0) - left(unit(a - prior)), n1 = Vec2(0) - left(unit(next - a));
            float from = std::atan2(n0.y, n0.x), swing = std::atan2(cross2(n0, n1), dot(n0, n1));
            int turns = std::max(1, int(std::ceil(std::abs(swing) / .35f)));
            for (int k = 0; k <= turns; ++k) {
                float angle = from + swing * k / turns;
                foot.push_back(a);
                away.push_back({std::cos(angle), std::sin(angle)});
            }
            int steps = int(length(next - a) / .16f);
            for (int k = 1; k <= steps; ++k) {
                foot.push_back(a + (next - a) * (float(k) / (steps + 1)));
                away.push_back(n1);
            }
        }
        constexpr float rings[] = {0, .12f, .3f, .5f, .72f, .98f, 1.3f, 1.7f, 2.1f};
        const uint32_t base = uint32_t(m.positions.size()), n = uint32_t(foot.size());
        auto put = [&](Vec2 p) {
            p = {clampf(p.x, t.min_xy.x, t.max_xy.x), clampf(p.y, t.min_xy.y, t.max_xy.y)};
            float up = c.at(p);
            m.positions.push_back(xyz(p, t.elevation(p) + (c.bank(p) > 0 ? up - .006f : -.03f)));
        };
        put(c.middle);
        for (float inward : {.5f, .85f})
            for (uint32_t i = 0; i < n; ++i) put(c.middle + (foot[i] - c.middle) * inward);
        for (float r : rings)
            for (uint32_t i = 0; i < n; ++i) put(foot[i] + away[i] * (r * c.reach));
        auto face = [&](uint32_t i, uint32_t j, uint32_t k) {
            Vec3 p = m.positions[i], q = m.positions[j], r = m.positions[k];
            if (cross(q - p, r - p).z < 1e-8f) return;
            m.indices.insert(m.indices.end(), {i, j, k});
            m.face_materials.push_back(earth);
            m.face_parts.push_back(1);
        };
        for (uint32_t i = 0; i < n; ++i) face(base, base + 1 + i, base + 1 + (i + 1) % n);
        for (uint32_t ring = 0; ring + 1 < std::size(rings) + 2; ++ring)
            for (uint32_t i = 0; i < n; ++i) {
                uint32_t a = base + 1 + ring * n + i, d = base + 1 + ring * n + (i + 1) % n;
                face(a, a + n, d + n);
                face(a, d + n, d);
            }
    }
    geom_ops::compute_normals(m);
    auto& group = t.scene.terrain_instances[patch(t, "seat_collars")];
    t.scene.terrain_prototypes[group.prototype_index].meshes.push_back(std::move(m));
    group.add(Mat4::identity());
    return out;
}

// Eaves drip and walls throw rain back, so the ground at their foot stays damp longer.
void wet_drip_lines(Builder& b) {
    auto& t = b.tile;
    auto& shared = t.scene.terrain.terrain_raster;
    if (!t.passes.materials || !shared || shared->moisture.empty()) return;
    constexpr float band = .9f;
    int rows = shared->moisture_rows, cols = shared->moisture_cols;
    Vec2 span = t.max_xy - t.min_xy;
    if (std::max(span.x / (cols - 1), span.y / (rows - 1)) > 1.5f * band) return; // too coarse to hold the band
    std::vector<float> damp(shared->moisture.size());
    around(b, t.min_xy, t.max_xy, 0, [&](size_t k, Vec2 p) {
        float wall = b.near.hard[k];
        if (wall < -.3f || wall > band || b.near.road[k] < wall + .3f) return;
        size_t x = size_t(std::lround((p.x - t.min_xy.x) / span.x * (cols - 1)));
        size_t y = size_t(std::lround((t.max_xy.y - p.y) / span.y * (rows - 1)));
        float& cell = damp[y * cols + x];
        cell = std::max(cell, .30f * (1 - std::max(0.f, wall) / band));
    });
    auto r = std::make_shared<TerrainRaster>(*shared);
    for (size_t i = 0; i < damp.size(); ++i) r->moisture[i] += damp[i] * (1 - r->moisture[i]);
    shared = std::move(r);
}

// Distance to trunks, rocks and logs, negative inside, on the grid of Builder::near.
std::vector<float> obstacles(Builder& b) {
    std::vector<float> out(b.near.hard.size(), kBand);
    for (auto& placed : b.tile.scene.assets) {
        std::string_view family = placed.asset->category, name = placed.asset->asset_name;
        Mat4 frame = placed.world_transform.relative_to({});
        bool lying = family.starts_with("geology") || family.starts_with("vegetation.deadwood");
        Vec3 at = frame.transform_point({});
        float tall = placed.asset->bounds.extent().z * length(frame.transform_vector({0, 0, 1}));
        if (lying) {
            if (auto edge = waist(b, placed); edge.size() >= 3) {
                AABB box;
                for (Vec2 p : edge) box.expand(xyz(p));
                reserve(b, out, {box.min.x, box.min.y}, {box.max.x, box.max.y}, [&](Vec2 p) { return signed_distance(edge, p); });
            }
        } else if (tall > 3 && (family.starts_with("vegetation") || name.ends_with("/tree") || name.find("/tree/") != name.npos)) {
            float trunk = clampf(.018f * tall, .06f, .5f);
            Vec2 p{at.x, at.y};
            reserve(b, out, p - Vec2(trunk), p + Vec2(trunk), [&](Vec2 q) { return length(q - p) - trunk; });
        }
    }
    return out;
}
} // namespace

// Lay instanced stones, litter and turf over the finished surface. `cuts` is the depth already
// carved for the waterways, which roads bridge.
void lay_ground(Builder& b, const Value& root, const std::vector<float>& cuts) {
    wet_drip_lines(b);
    const auto collars = bank_soil(b);
    if (b.cover.density == 0) return;
    const auto biome = b.cover.biome.value_or(infer_biome(b, root));
    const auto obstacle = obstacles(b);
    auto& t = b.tile;
    auto& terrain = t.scene.terrain;
    auto raster = terrain.terrain_raster.get();
    const auto& land = b.cover;
    const auto& near = b.near;
    const bool measured = raster && !raster->albedo_rgbnir.empty() && terrain.albedo_blend > 0;
    const bool mapped = raster && !raster->landcover.empty();
    const float spread = root.at("terrain").get("default_ground_material", "") == "gravel_road" ? .85f : 0;

    auto on_raster = [&](Vec2 p, int rows, int cols) {
        Vec2 span = raster->max_xy - raster->min_xy;
        return Vec2{saturate((p.x - raster->min_xy.x) / span.x) * (cols - 1),
                    saturate((raster->max_xy.y - p.y) / span.y) * (rows - 1)};
    };
    // The renderer draws pavement and water where they cover half of a raster cell, and otherwise the
    // most common natural class.
    auto landcover = [&](Vec2 p) -> PartId {
        int rows = raster->landcover_rows, cols = raster->landcover_cols;
        Vec2 g = on_raster(p, rows, cols);
        int x = int(g.x), y = int(g.y), right = std::min(x + 1, cols - 1), below = std::min(y + 1, rows - 1);
        float u = g.x - x, v = g.y - y;
        std::array<float, 15> w{};
        auto add = [&](int i, int j, float share) { w[raster->landcover[size_t(j) * cols + i]] += share; };
        add(x, y, (1 - u) * (1 - v));
        add(right, y, u * (1 - v));
        add(x, below, (1 - u) * v);
        add(right, below, u * v);
        if (w[4] + w[5] + w[14] >= .5f) return w[14] > std::max(w[4], w[5]) ? 14 : w[4] > w[5] ? 4 : 5;
        PartId part = 0;
        for (PartId id : {1, 2, 3})
            if (w[id] > w[part]) part = id;
        return part;
    };
    auto sample = [&](Vec2 p) {
        ground::GroundSample s;
        p = {clampf(p.x, t.min_xy.x, t.max_xy.x), clampf(p.y, t.min_xy.y, t.max_xy.y)};
        Vec2 cell = (p - t.min_xy) / b.cell;
        size_t nearest = size_t(std::min(b.rows - 1, int(cell.y))) * b.cols + std::min(b.cols - 1, int(cell.x));
        auto at = [&](const std::vector<float>& field) { return bilinear(field, b.rows, b.cols, cell - Vec2(.5f)); };
        s.paving_clearance = at(near.hard);
        s.water_dist = at(near.water);
        s.flow_dir = near.flow[nearest];
        s.shelter_dist = at(obstacle);
        float lifted = 0;
        bool bed = false;
        if (int k = near.lane[nearest]; k >= 0) {
            auto& lane = b.lanes[k];
            s.road_dist = at(near.road);
            s.road_half_width = lane.tracks ? lane.half : 0;
            s.road_unpaved = lane.unpaved;
            s.road_gravel = lane.stony;
            s.road_instance_id = lane.id;
            bed = lane.unpaved && s.road_dist <= lane.verge;
            if (bed) {
                s.z = lane.lift;
                s.water_dist = kBand; // The road crosses on a culvert
            }
        }
        // A sub-cell channel can disappear when signed distances on opposite
        // banks interpolate. Keep the surveyed wet pixels authoritative.
        const auto& h = b.hydro;
        if (!h.empty()) {
            Vec2 uv = grid(t, p);
            int x = int(std::lround(uv.x * (h.cols - 1) / (t.cols - 1)));
            int y = int(std::lround(uv.y * (h.rows - 1) / (t.rows - 1)));
            if (h.body[size_t(y) * h.cols + x]) s.water_dist = std::min(s.water_dist, -.01f);
        }
        auto height = [&](Vec2 q) {
            return on_triangle(t, grid(t, q), [&](size_t i) { return terrain.positions[i].z + (bed ? cuts[i] : 0); });
        };
        s.z += height(p);
        collars.near(p, [&](const Collar& c) {
            float share = c.bank(p);
            s.drift = std::max(s.drift, saturate(1.4f * share));
            if (share > 0) lifted = std::max(lifted, c.at(p) - .006f);
        });
        s.z += lifted;
        constexpr float reach = .35f;
        Vec2 lo{std::max(t.min_xy.x, p.x - reach), std::max(t.min_xy.y, p.y - reach)};
        Vec2 hi{std::min(t.max_xy.x, p.x + reach), std::min(t.max_xy.y, p.y + reach)};
        s.normal = normalize(Vec3{(height({lo.x, p.y}) - height({hi.x, p.y})) / (hi.x - lo.x),
                                  (height({p.x, lo.y}) - height({p.x, hi.y})) / (hi.y - lo.y), 1});

        PartId code = mapped ? landcover(p) : 0;
        if (!code) {
            Vec2 g = grid(t, p);
            int x = std::min(t.cols - 2, int(g.x)), y = std::min(t.rows - 2, int(g.y));
            code = terrain.face_parts[2 * (size_t(y) * (t.cols - 1) + x) + (g.x - x + g.y - y > 1)];
        }
        // A coarse raster can carry a dirt road a little past its edge.
        if (code == 5 && s.road_unpaved && s.road_dist < 1) code = 1;
        s.part = uint8_t(code);

        auto mask = [&](const std::vector<float>& field) {
            Vec2 g{(p.x - t.min_xy.x) / (t.max_xy.x - t.min_xy.x) * (land.cols - 1),
                   (t.max_xy.y - p.y) / (t.max_xy.y - t.min_xy.y) * (land.rows - 1)};
            return bilinear(field, land.rows, land.cols, g);
        };
        if (!land.wear.empty()) s.wear = mask(land.wear);
        if (!land.burn.empty()) s.burn = mask(land.burn);
        s.gravel = land.gravel.empty() ? (code == 1 ? spread : 0) : mask(land.gravel);
        s.canopy = land.canopy.empty() ? at(near.canopy) : mask(land.canopy);
        s.moisture = std::max(land.moisture.empty() ? 0 : mask(land.moisture), .8f * (1 - smoothstep(0, 4, s.water_dist)));
        // Without a mask, only a named wild biome says that shrubs stand between its trees.
        if (!land.understory.empty()) s.understory = mask(land.understory);
        else if (b.cover.biome && wild(biome)) s.understory = .3f;
        if (!land.refuse.empty()) s.refuse = mask(land.refuse);
        // Roads also count as hard, but nothing drips or drifts against them.
        if (s.paving_clearance < kBand && s.road_dist > s.paving_clearance + .3f) s.wall_dist = s.paving_clearance;
        if (measured) {
            s.has_albedo_prior = true;
            s.albedo_rgbnir = bilinear(raster->albedo_rgbnir, raster->albedo_rows, raster->albedo_cols,
                                       on_raster(p, raster->albedo_rows, raster->albedo_cols));
        }
        return s;
    };
    auto seed = Seed::from_u64(t.seed).child("ground");
    auto palette = ground::GroundPalette::build(t.scene.materials, seed.child("palette"),
                                                biome, true);
    if (!t.passes.materials)
        for (auto& proto : palette.prototypes) {
            for (auto& m : proto.meshes) std::fill(m.face_materials.begin(), m.face_materials.end(), mat_id(B::DefaultNeutral));
            for (auto& c : proto.curves) c.material = mat_id(B::DefaultNeutral);
        }
    auto population = ground::populate_ground(palette, {.min_xy = t.min_xy, .max_xy = t.max_xy, .sample = sample,
                                                        .seed = seed.child("cover"), .detail_density = b.cover.density});
    ground::append_ground(std::move(palette), std::move(population), t.scene.terrain_prototypes, t.scene.terrain_instances);
}
} // namespace sierra::tile
