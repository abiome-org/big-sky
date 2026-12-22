#include "world_internal.hpp"

namespace sierra::tile {
namespace {
constexpr Vec3 up{0, 0, 1};
constexpr float golden_angle = 2.39996323f;

Vec3 radial(float angle) {
    return {std::cos(angle), std::sin(angle), 0};
}

SpeciesProfile fallback(const std::string& id) {
    SpeciesProfile p;
    p.species_id = id;
    if (id.starts_with("pinus_")) {
        p.foliage_type = "needleleaf_evergreen";
        p.crown_profile = "open_conical";
        p.branching_pattern = "whorled";
        p.apical_dominance = .85f;
        p.crown_ratio = .58f;
        p.branch_angle_deg = 78;
        p.foliage_clumping = .72f;
        p.leaf_length_m = .17f;
        p.leaf_width_m = .0018f;
        p.leaves_per_cluster = 3;
        p.height_typical_m = 22;
        p.crown_radius_to_height = .19f;
        auto& live = MaterialLibrary::default_library().get(mat_id(B::PonderosaNeedleLive));
        p.foliage_live_reflectance = live.reflectance;
        p.foliage_live_transmittance = live.transmittance;
    }
    return p;
}

using PlantMaterials = Builder::PlantMaterials;

// Prune complete sprays in world space, preserving the surveyed stem and
// the seed of every surviving branch. Only intersected crowns need a variant.
struct Clearance {
    static constexpr float margin = .5f;
    Mat4 world;
    std::vector<Builder::Conductor> wires;

    bool intersects(const AABB& box, const Builder::Conductor& wire) const {
        if (std::min(wire.a.z, wire.b.z) - wire.sag > box.max.z + margin ||
            std::max(wire.a.z, wire.b.z) < box.min.z - margin) return false;
        auto delta = wire.displacement(box.center());
        auto extent = box.extent();
        return std::hypot(delta.x, delta.y) <= .5f * std::hypot(extent.x, extent.y) + margin;
    }

    bool occupied(Vec3 point, float reach) const {
        if (wires.empty()) return false;
        float radius = margin + reach * std::max({length(world.transform_vector({1, 0, 0})),
                                                  length(world.transform_vector({0, 1, 0})),
                                                  length(world.transform_vector({0, 0, 1}))});
        Vec3 p = world.transform_point(point);
        for (auto& wire : wires)
            if (length_sq(wire.displacement(p)) < radius * radius) return true;
        return false;
    }
};

enum class Bark { Paper, Plated, Fluted, Shredded, Furrowed, Smooth };

Bark bark_type(const SpeciesProfile& p) {
    const auto& id = p.species_id;
    if (id == "populus_tremuloides" || id.starts_with("betula_")) return Bark::Paper;
    if (id.starts_with("pinus_")) return Bark::Plated;
    if (id.starts_with("sequoia_") || id.starts_with("sequoiadendron_") ||
        id.starts_with("thuja_") || id.starts_with("calocedrus_")) return Bark::Fluted;
    if (id.starts_with("juniperus_")) return Bark::Shredded;
    if (id.starts_with("fagus_") || id.starts_with("platanus_") || p.bark_fissure_depth <= .02f)
        return Bark::Smooth;
    return Bark::Furrowed;
}

void finish_bark(PhysicalMaterial& bark, const SpeciesProfile& p) {
    // The catalog uses scaled stem proxies. Adjust the visible bark hue
    // while retaining the species infrared tail.
    Vec3 rgb = p.bark_reflectance.to_linear_srgb();
    float depth = p.bark_fissure_depth;
    bark.bump_strength = clampf(3 * depth, 0, .7f);
    switch (bark_type(p)) {
    case Bark::Paper:
        rgb = lerp(rgb, {.51f, .49f, .41f}, .68f);
        bark.bump_scale = 21;
        bark.bump_strength = .12f;
        break;
    case Bark::Plated:
        rgb *= Vec3{1.55f, 1.05f, .77f};
        bark.bump_scale = 8;
        break;
    case Bark::Fluted:
        rgb *= Vec3{1.34f, .81f, .66f};
        bark.micro_detail = MicroDetailType::BarkFissure;
        bark.bump_scale = 14;
        bark.bump_strength = std::max(.42f, bark.bump_strength);
        break;
    case Bark::Shredded:
        rgb = lerp(rgb, {.19f, .14f, .12f}, .42f);
        bark.micro_detail = MicroDetailType::BarkFissure;
        bark.bump_scale = 22;
        bark.bump_strength = std::max(.34f, bark.bump_strength);
        break;
    case Bark::Smooth:
        if (p.species_id.starts_with("fagus_") || p.species_id.starts_with("platanus_"))
            rgb = lerp(rgb, {.31f, .30f, .27f}, .74f);
        bark.micro_detail = MicroDetailType::None;
        break;
    case Bark::Furrowed:
        rgb = lerp(rgb, Vec3(rgb.y), .36f) * Vec3{.87f, .76f, .66f};
        bark.bump_scale = 32;
        bark.bump_strength = std::max(.19f, bark.bump_strength);
        break;
    }
    auto visible = Spectrum12::from_rgb_and_nir(rgb, p.bark_reflectance.nir_850nm());
    for (int i = 0; i < 8; ++i) bark.reflectance.v[i] = visible.v[i];
}

PlantMaterials palette(MaterialLibrary& lib, const SpeciesProfile& p, const std::string& key, float health) {
    auto bark = lib.get(mat_id(B::PonderosaBarkOuter));
    bark.name = key + "/bark";
    bark.reflectance = p.bark_reflectance;
    bark.density_kg_m3 = p.wood_density_kg_m3;
    bark.roughness = p.bark_roughness;
    bark.combustibility = p.combustibility;
    finish_bark(bark, p);

    auto leaf = lib.get(mat_id(B::PonderosaNeedleLive));
    leaf.name = key + "/foliage";
    // Real leaves & needles have natural waxy cuticle roughness so individual
    // angled blades sparkle against shaded undersides rather than reading flat.
    leaf.roughness = clampf(p.foliage_roughness, .52f, .78f);
    leaf.coat_weight = p.foliage_coat_weight * .10f * health;
    leaf.subsurface = .24f + .18f * health;
    leaf.coat_roughness = clampf(leaf.coat_roughness, .50f, .72f);
    for (int i = 0; i < Spectrum12::kBands; ++i) {
        leaf.reflectance.v[i] = lerpf(p.foliage_dry_reflectance.v[i], p.foliage_live_reflectance.v[i], health);
        leaf.transmittance.v[i] = p.foliage_live_transmittance.v[i] * (.35f + .65f * health);
    }

    // Retained senescent / interior dry foliage adds authentic botanical variegation.
    auto dry = leaf;
    dry.name = key + "/dry";
    dry.roughness = .86f;
    dry.coat_weight = 0.f;
    dry.subsurface = .08f;
    for (int i = 0; i < Spectrum12::kBands; ++i) {
        dry.reflectance.v[i] = p.foliage_dry_reflectance.v[i];
        dry.transmittance.v[i] = p.foliage_live_transmittance.v[i] * .22f;
    }

    return {lib.register_material(std::move(bark)), lib.register_material(std::move(leaf)),
            lib.register_material(std::move(dry))};
}

void twig(CurveSet& stems, Vec3 a, Vec3 b, float r) {
    Vec3 elbow = lerp(a, b, .55f) - up * (.07f * length(b - a));
    stems.add_strand({a, elbow, b}, {r, .68f * r, .36f * r});
}

bool is_conifer_foliage(const SpeciesProfile& p) {
    return p.foliage_type.find("needle") != std::string::npos ||
           p.foliage_type.find("scaleleaf") != std::string::npos;
}

// Build a sculptural, branching terminal foliage spray modeled after
// ponderosa_pine.cpp (needles) and sierra_sat.cpp's broadleaf fans (leaves).
// Every blade keeps its true tilted geometric normal so sunlight creates crisp
// leaf-scale sparkle and deep internal shadow texture instead of smooth clay.
Prototype shoot(const SpeciesProfile& p, float reach, float area, PlantMaterials materials, PartId part,
                PartId wood, float health, bool micro, Seed seed) {
    Prototype prototype;
    prototype.name = "foliage shoot";
    bool needles = is_conifer_foliage(p);
    float leaf_len = clampf(p.leaf_length_m, .002f, .55f);
    float leaf_w = clampf(p.leaf_width_m, .0007f, leaf_len);
    float clump = saturate(p.foliage_clumping);
    float dry_prob = clampf((needles ? .055f : .115f) + .28f * (1 - health), .03f, .35f);

    if (micro) {
        auto& stems = prototype.curves.emplace_back();
        stems.type = CurveSet::CurveType::RoundBSpline;
        stems.material = materials.wood;
        stems.part = wood;
    }

    if (needles) {
        int cluster = int(clampf(std::round(p.leaves_per_cluster), 1, 5));
        float leaf_area = leaf_len * leaf_w * .80f;
        bool scales = p.foliage_type.starts_with("scaleleaf");
        bool planar = scales || p.species_id.starts_with("abies_") || p.species_id.starts_with("tsuga_") ||
                      p.species_id.starts_with("sequoia_");
        int budget = micro ? 576 : 96;
        int groups = std::clamp(int(std::ceil(area / (leaf_area * cluster))), 8, std::max(8, budget / cluster));
        float unit_area = area / (groups * cluster);
        float len = clampf(std::sqrt(unit_area * leaf_len / (.80f * leaf_w)), .16f * reach, .48f * reach);
        // A scale-leaf ribbon represents an overlapping run of scales.
        if (scales) len = std::max(len, .36f * reach);
        float width = unit_area / (.80f * len);

        prototype.curves.reserve(3);
        size_t live_idx = prototype.curves.size();
        prototype.curves.emplace_back();
        prototype.curves[live_idx].material = materials.leaf;
        prototype.curves[live_idx].part = part;
        size_t dry_idx = prototype.curves.size();
        prototype.curves.emplace_back();
        prototype.curves[dry_idx].material = materials.dry;
        prototype.curves[dry_idx].part = part;

        // All lateral axes share a woody origin, including flat two-ranked sprays.
        int sprays = micro ? std::clamp(int(std::ceil(std::sqrt(1.6f * groups))), 5, 9) : 4;
        for (int i = 0; i < sprays; ++i) {
            Seed sseed = seed.child("spray", i);
            Rng rng(sseed);
            int count = groups / sprays + (i < groups % sprays);
            bool leader = i == 0;
            float az = i * golden_angle + rng.range(-.34f, .34f);
            float elev = leader ? rng.range(.55f, 1.15f) : rng.range(-.28f, .78f);
            Vec3 axis = normalize(radial(az) * (leader ? .35f : 1.f) + up * elev);
            if (planar) axis = normalize(Vec3{axis.x, axis.y, axis.z * .27f});
            Vec3 tip = axis * (reach * rng.range(.48f, .92f) * (1 - .14f * clump));
            if (micro) {
                float r = clampf(.014f * std::sqrt(unit_area * count * cluster), .0006f, .0045f);
                prototype.curves.front().add_strand({{}, tip * .52f, tip}, {r, .68f * r, .34f * r});
            }
            auto frame = Basis::from_normal(axis);
            float phase = rng.range(0, kTwoPi);
            for (int k = 0; k < count; ++k) {
                Rng bud(sseed.child("fascicle", k));
                float u = (k + bud.uniform()) / count;
                Vec3 foot = tip * (.10f + .88f * u);
                float phi = phase + golden_angle * k + bud.range(-.34f, .34f);
                Vec3 spoke = frame.tangent * std::cos(phi) + frame.bitangent * std::sin(phi);
                if (planar) spoke = normalize(cross(up, axis)) * (k % 2 ? 1.f : -1.f);
                float spread = 1.38f - .85f * u + bud.range(-.28f, .28f);
                if (scales) spread *= .52f;
                Vec3 dir = normalize(axis * std::cos(spread) + spoke * std::sin(spread) + up * .16f);
                bool senescent = bud.chance(dry_prob * (1.25f - .85f * u));
                auto& dst = prototype.curves[senescent ? dry_idx : live_idx];
                float tint = bud.range(-.88f, .72f) + .30f * u;
                for (int j = 0; j < cluster; ++j) {
                    float size = bud.range(.72f, 1.26f), r = .52f * width * size;
                    Vec3 n_dir = normalize(dir + bud.unit_sphere() * .28f - up * (senescent ? .22f : .04f));
                    Vec3 end = foot + n_dir * (len * size);
                    dst.add_strand({foot, end}, {r * 1.15f, r * .36f}, clampf(tint + bud.range(-.15f, .15f), -1, 1));
                }
            }
        }
        if (prototype.curves[dry_idx].vertices.empty()) prototype.curves.pop_back();
        return prototype;
    }

    // Compound leaves carry paired leaflets along a shared rachis.
    bool compound = p.leaves_per_cluster >= 5;
    bool lobed = micro && (p.species_id.starts_with("acer_") || p.species_id.starts_with("platanus_") ||
                            p.species_id.starts_with("liquidambar_") ||
                            (p.species_id.starts_with("quercus_") && p.foliage_type.ends_with("deciduous")));
    int twigs = micro ? (compound ? 11 : 13) : 7;
    int per_twig = micro ? (compound ? 12 : 11) : 6;
    int total_blades = twigs * per_twig;
    float unit_area = area / total_blades;
    float ratio = clampf(leaf_len / leaf_w, .9f, 14.f);
    float len = clampf(std::sqrt(unit_area * ratio / .56f), .07f * reach, .80f * reach);
    float width = unit_area / (.56f * len);

    auto& m = prototype.meshes.emplace_back();
    m.default_material = materials.leaf;
    m.default_part = part;
    m.double_sided = true;

    for (int i = 0; i < twigs; ++i) {
        Seed tseed = seed.child("twig", i);
        Rng rng(tseed);
        float az = i * golden_angle + rng.range(-.42f, .42f);
        Vec3 ray = radial(az);
        Vec3 across_twig = cross(up, ray);
        float t_reach = reach * rng.range(.54f, 1.12f) * lerpf(1.02f, .80f, clump);
        float z_tip = reach * rng.range(-.18f, .86f);
        Vec3 tip = ray * t_reach + up * z_tip;
        Vec3 mid = tip * .55f + up * (.14f * reach);
        if (micro) {
            float r = clampf(.014f * std::sqrt(area / twigs), .0012f, .0055f);
            prototype.curves.front().add_strand({{}, mid, tip}, {r, .65f * r, .28f * r});
        }
        Vec3 twig_dir = normalize(tip);
        for (int j = 0; j < per_twig; ++j) {
            Rng lr(tseed.child("leaf", j));
            float u = compound ? float(j / 2 + 1) / ((per_twig + 1) / 2) : lerpf(.16f, 1.f, (j + lr.uniform()) / per_twig);
            Vec3 base = u < .5f ? mid * (2 * u) : lerp(mid, tip, 2 * u - 1);
            float side_sign = (j % 2) ? 1.f : -1.f;
            Vec3 axis;
            if (compound) {
                axis = normalize(twig_dir * (.25f + .55f * u) + across_twig * (side_sign * .88f) +
                                 up * lr.range(-.42f, .52f));
            } else {
                float phi = j * golden_angle + i * 1.1f + lr.range(-.5f, .5f);
                axis = normalize(radial(phi) * .76f + twig_dir * .38f + up * lr.range(-.75f, .82f));
            }
            float size = lr.range(.72f, 1.26f);
            Vec3 end = base + axis * (size * len);
            Vec3 ref = std::abs(axis.z) < .90f ? up : Vec3{1, 0, 0};
            Vec3 side = normalize(cross(ref, axis));
            float roll = lr.range(-1.05f, 1.05f);
            side = side * std::cos(roll) + cross(axis, side) * std::sin(roll);
            Vec3 normal = normalize(cross(axis, side));
            if (normal.z < -.35f && lr.chance(.6f)) normal = -normal;
            Vec3 half_w = side * (.46f * size * width);
            Vec3 bow = normal * (lr.range(-.22f, .20f) * size * width);
            // Paired stations carry a folded blade. Pinch the sinus between
            // the basal and terminal lobes on maples and deciduous oaks.
            Vec3 lo = normalize(normal - side * .32f), hi = normalize(normal + side * .32f);
            uint32_t k = m.positions.size();
            auto station = [&](float u, float w) {
                Vec3 center = lerp(base, end, u) + bow;
                auto n = uint32_t(m.positions.size());
                m.positions.insert(m.positions.end(), {center - half_w * w, center + half_w * w});
                m.normals.insert(m.normals.end(), {lo, hi});
                m.uvs.insert(m.uvs.end(), {{.1f, u}, {.9f, u}});
                if (n == k + 1) m.indices.insert(m.indices.end(), {k, n, n + 1});
                else m.indices.insert(m.indices.end(), {n - 2, n, n + 1, n - 2, n + 1, n - 1});
            };
            m.positions.push_back(base);
            m.normals.push_back(normal);
            m.uvs.push_back({.5f, 0});
            station(.26f, lobed ? 1.18f : 1.f);
            if (lobed) station(.43f, .63f);
            station(.66f, lobed ? 1.17f : (ratio > 3 ? .92f : .84f));
            auto tip_index = uint32_t(m.positions.size());
            m.positions.push_back(end);
            m.normals.push_back(normal);
            m.uvs.push_back({.5f, 1});
            m.indices.insert(m.indices.end(), {tip_index - 2, tip_index, tip_index - 1});
            bool senescent = lr.chance(dry_prob * (1.65f - 1.32f * u));
            MaterialId mat = senescent ? materials.dry : materials.leaf;
            m.face_materials.insert(m.face_materials.end(), lobed ? 6 : 4, mat);
            SurfaceAttrs attr{};
            attr.ao = lerpf(.42f, 1.f, saturate(.35f + .65f * u));
            attr.sky_exposure = saturate(.35f + .65f * saturate(.5f + .5f * normal.z));
            attr.color_jitter = lr.range(-.95f, .95f);
            m.attrs.insert(m.attrs.end(), lobed ? 8 : 6, attr);
        }
    }
    return prototype;
}

float crown_radius(const SpeciesProfile& p, bool shrub) {
    return clampf(p.height_typical_m, .4f, 65.f) * clampf(p.crown_radius_to_height, shrub ? .5f : .07f, .9f);
}

Mat4 spray_frame(Vec3 pos, Vec3 outward, float spin, float tilt, Vec3 scale) {
    Vec3 z = normalize(lerp(up, normalize(outward), clampf(tilt, 0.f, .85f)));
    Vec3 ref = std::abs(z.z) < .95f ? up : Vec3{1, 0, 0};
    Vec3 x = normalize(cross(ref, z));
    Vec3 y = cross(z, x);
    float c = std::cos(spin), s = std::sin(spin);
    Vec3 rx = (x * c + y * s) * scale.x;
    Vec3 ry = (y * c - x * s) * scale.y;
    Vec3 rz = z * scale.z;
    Mat4 m;
    m.m[0] = rx.x; m.m[1] = ry.x; m.m[2] = rz.x; m.m[3] = pos.x;
    m.m[4] = rx.y; m.m[5] = ry.y; m.m[6] = rz.y; m.m[7] = pos.y;
    m.m[8] = rx.z; m.m[9] = ry.z; m.m[10] = rz.z; m.m[11] = pos.z;
    return m;
}

void bunchgrass(AssetGeometry& a, const SpeciesProfile& p, PlantMaterials materials, PartId part,
                float health, Seed seed, const Clearance& clearance) {
    float h = std::max(.08f, p.height_typical_m), radius = h * p.crown_radius_to_height;
    int tillers = std::clamp(int(std::round(p.stems_count_mean)), 4, 48);
    float spread = saturate(1 - p.apical_dominance);
    a.curves.resize(2);
    for (int i = 0; i < 2; ++i) {
        a.curves[i].part = part;
        a.curves[i].material = i ? materials.dry : materials.leaf;
    }
    for (int i = 0; i < tillers; ++i) {
        auto shoot = seed.child("tiller", i);
        Rng rng(shoot);
        float az = golden_angle * i + rng.range(-.3f, .3f);
        float t = std::sqrt(float(i) / tillers);
        Vec3 foot = radial(az) * (t * radius * spread) - up * (.04f * h);
        float height = h * (1 - .55f * t * t) * rng.range(.83f, 1.1f);
        int blades = int(6 + 10 * p.foliage_clumping);
        for (int j = 0; j < blades; ++j) {
            Rng bud(shoot.child("blade", j));
            float age = (j + bud.uniform()) / blades;
            float blade = p.leaf_length_m * bud.range(.8f, 1.24f);
            float rise = height * (1 - .86f * age);
            Vec3 base = foot + up * std::max(0.f, rise - blade);
            Vec3 arc = radial(az + bud.range(-1.6f, 1.6f)) * (radius * (.14f + .67f * age));
            Vec3 tip = foot + arc + up * rise;
            Vec3 bend = lerp(base, tip, .55f) - arc * .26f + up * (blade * age * p.branch_droop);
            if (clearance.occupied(bend, .5f * length(tip - base))) continue;
            float w = p.leaf_width_m * bud.range(.38f, .62f);
            bool dry = bud.chance(.26f * age + .4f * (1 - health));
            a.curves[dry].add_strand({foot, base + up * (.01f * h), bend, tip},
                                     {w * .55f, w, w * .74f, .04f * w}, bud.range(-.8f, .8f));
        }
    }
    a.bounds = geom_ops::compute_asset_bounds(a);
}

// Sample the exposed bole more densely than the crown. Only these few rings
// need root buttresses, old branch scars and pronounced longitudinal fluting.
int bole(TubeGraph& graph, CurveSet& scars, const SpeciesProfile& p, MaterialId wood, PartId part,
         float radius, Vec3 foot, Vec3 top, float taper, Seed seed, const Clearance& clearance) {
    Bark type = bark_type(p);
    bool twisted = type == Bark::Shredded;
    bool paper = type == Bark::Paper;
    bool pine = type == Bark::Plated;
    float flare = type == Bark::Fluted ? 1.3f : paper ? .46f : .89f;
    auto dark = scars.material;
    auto base = paper ? dark : wood;
    Rng rng(seed.child("axis"));
    float phase = rng.range(0, kTwoPi);
    // The root crown is one continuous lobed skin. Flaring starts below
    // grade so erosion reveals buried wood instead of disconnected toes.
    int parent = graph.add_node({foot - up * (2 * radius), 1.62f * radius, -1, base, part, 0, 1, flare});
    parent = graph.add_node({foot - up * (.19f * radius), 1.38f * radius, parent, base, part, 0, 1, flare});
    parent = graph.add_node({foot, 1.28f * radius, parent, base, part, 0, 1, .94f * flare});
    int rings = paper ? 32 : std::clamp(int(top.z / .42f), twisted ? 12 : 7, 26);
    for (int i = 1; i <= rings; ++i) {
        float t = float(i) / rings;
        t *= .19f + .81f * t;
        float turn = twisted ? 4.f : .64f;
        float bow = std::min(radius * (twisted ? 1.55f : pine ? .27f : .48f), top.z * .032f);
        Vec3 offset = radial(phase + turn * t) * (bow * 16 * t * t * (1 - t) * (1 - t));
        Vec3 pos = lerp(foot, top, t) + offset;
        float buttress = 1 - smoothstep(0, 2.7f * radius, pos.z);
        float r = radius * (lerpf(1.f, taper, t) + .19f * buttress * buttress);
        auto prev = graph.nodes[parent];
        parent = graph.add_node({pos, r, parent, paper && t < .06f ? dark : wood, part, 0, 1, flare * (.12f + .64f * buttress * buttress) * (1 - t)});
        if (pine && i > rings / 3 && i < rings && i % 2 && !clearance.occupied(pos, 4 * r)) {
            Rng snag(seed.child("snag", i));
            float reach_s = snag.range(1.7f, 3.8f);
            float lift_s = snag.range(-.65f, .85f);
            Vec3 end = pos + (radial(phase + golden_angle * i) * reach_s + up * lift_s) * r;
            graph.add_node({end, r * snag.range(.06f, .15f), parent, dark, part, 1});
        }
        if (!paper || t < .07f) continue;
        // Short tapered arcs follow the cylinder and widen at old branch sockets.
        auto axis = Basis::from_normal(normalize(pos - prev.pos));
        for (int j = 0; j < 6; ++j) {
            Rng mark(seed.child("scar", i).child(j));
            float u = mark.uniform(), az = mark.range(0, kTwoPi);
            Vec3 center = lerp(prev.pos, pos, u);
            float width = mark.range(.18f, .72f), size = lerpf(prev.radius, r, u);
            float thickness = size * (j ? mark.range(.022f, .055f) : mark.range(.09f, .21f));
            auto point = [&](float x) {
                float a = az + x * width;
                return center + (axis.tangent * std::cos(a) + axis.bitangent * std::sin(a)) * size +
                       up * (x * x * thickness * .7f);
            };
            scars.add_strand({point(-1), point(-.5f), point(0), point(.5f), point(1)},
                             {.01f * size, thickness * .65f, thickness, thickness * .65f, .01f * size});
        }
    }
    return parent;
}

void grow(AssetGeometry& a, const SpeciesProfile& p, const DetailPasses& passes, PlantMaterials materials,
          const MaterialLibrary& lib, float health, Seed seed, bool shrub, bool young, const Clearance& clearance = {}) {
    float h = clampf(p.height_typical_m, .4f, 65.f), radius = crown_radius(p, shrub);
    float dominance = saturate(p.apical_dominance), crown = shrub ? 1.f : clampf(p.crown_ratio, .22f, .99f);
    float angle = deg_to_rad(clampf(p.branch_angle_deg, 5.f, 140.f)), clump = saturate(p.foliage_clumping);
    auto profile = [&](std::string_view term) { return p.crown_profile.find(term) != std::string::npos; };
    bool needles = is_conifer_foliage(p);
    bool tapered = profile("conic") || profile("pyramid") || profile("spire") || profile("taper");
    float conical = saturate(dominance * dominance * (tapered ? 1.25f : .75f));
    bool whorled = p.branching_pattern.find("whorl") != std::string::npos;
    bool open = profile("open") || profile("airy") || profile("sparse");
    auto bark = bark_type(p);
    bool pine = bark == Bark::Plated, juniper = bark == Bark::Shredded;
    bool clonal = bark == Bark::Paper;
    bool vase = profile("vase_arching") || p.species_id.starts_with("ulmus_") ||
                p.species_id.starts_with("celtis_") || p.species_id.starts_with("zelkova_");

    PartId wood = shrub ? 12 : 10, leaf = shrub ? 12 : 11;
    if (p.growth_habit == "grass") return bunchgrass(a, p, materials, leaf, health, seed, clearance);
    auto& graph = a.skeletons.emplace_back();
    graph.name = "stems and limbs";
    a.curves.resize(2);
    auto& scars = a.curves.front();
    scars.material = materials.wood ? mat_id(B::PonderosaBarkFissure) : materials.wood;
    scars.part = wood;
    auto& twigs = a.curves.back();
    twigs.type = CurveSet::CurveType::RoundBSpline;
    twigs.material = materials.wood;
    twigs.part = wood;
    float dbh = std::pow(h / std::max(1.f, p.dbh_to_height_a), 1 / clampf(p.dbh_to_height_b, .2f, 2));
    int stems = int(clampf(std::round(p.stems_count_mean), shrub ? 4 : 1, 10));
    if (clonal || juniper) stems = std::max(stems, 2);
    float trunk = clampf(dbh * .5f, h * .011f, h * .03f) / std::sqrt(float(stems));
    if (young) trunk = .009f * h;
    else if (!shrub && !needles && !clonal)
        trunk = std::max(trunk, radius * (vase ? .056f : .048f) / std::sqrt(float(stems)));
    bool twisting = p.branching_pattern.starts_with("twisting");
    if (juniper || twisting) trunk *= 1.45f;
    if (bark == Bark::Fluted) trunk *= 1.25f;

    if (!shrub && (!needles || juniper)) {
        // Broadleaves and junipers fork into separate lobes. Juniper pads
        // use compressed sprays and leave their twisted support wood exposed.
        crown = std::max(crown, std::min(.78f, 1.35f * radius / h));
        if (vase) crown = std::max(crown, .64f);
        if (clonal) crown = std::max(crown, .61f);
        Rng trng(seed.child("broadleaf"));
        int boughs = trng.range_int(7, 9);
        int leaders = 3;
        int total_boughs = boughs + leaders;
        int sub_per_bough = passes.micro_detail && !young ? 4 : 3;
        int shoots_per_sub = young ? 5 : passes.architectural_detail ? 12 : 7;
        int total_shoots = total_boughs * sub_per_bough * shoots_per_sub;
        float reach = radius * lerpf(.21f, .15f, clump);
        float lai = young ? 3.4f : (clonal ? 4.8f : open ? 6.f : 7.2f) + 1.1f * clump;
        float area = kPi * radius * radius * lai / std::max(1, total_shoots);
        for (int i = 0; i < 4; ++i) {
            auto id = a.add_prototype(
                shoot(p, reach, area, materials, leaf, wood, health, passes.micro_detail, seed.child("shoot", i)));
            a.instances.push_back({id});
        }

        float crown_base = h * (1 - crown);
        float crotch_z = h * (juniper ? .22f : vase ? .25f : clonal ? .40f : .20f + .39f * dominance);
        std::vector<int> crotches;
        for (int s = 0; s < stems; ++s) {
            auto stem = seed.child("stem", s);
            Rng srng(stem);
            Vec3 dir = radial(s * golden_angle + srng.range(-.45f, .45f));
            Vec3 foot = stems > 1 ? dir * (clonal ? radius * .17f : trunk * .55f) : Vec3{};
            float spread = juniper ? .32f : clonal ? .34f : vase ? .07f : twisting ? .21f : s ? .14f : .06f;
            Vec3 lean = dir * (radius * spread);
            Vec3 top = lean + up * (crotch_z * srng.range(.87f, 1.13f));
            crotches.push_back(bole(graph, scars, p, materials.wood, wood, trunk, foot,
                                    top, .72f, stem, clearance));
            if (!clonal) continue;
            // Short ascending laterals interrupt the pale, clear lower bole.
            int collar = crotches.back();
            for (int j = 0; j < 3; ++j) {
                Rng lower(stem.child("lateral", j));
                float z = top.z * (.91f - .18f * j + lower.range(-.04f, .04f));
                while (graph.nodes[collar].parent >= 0 && graph.nodes[collar].pos.z > z)
                    collar = graph.nodes[collar].parent;
                Vec3 start = graph.nodes[collar].pos;
                Vec3 out = radial((s + j) * golden_angle + lower.range(-.7f, .7f));
                Vec3 elbow = start + out * (radius * lower.range(.17f, .32f)) + up * (.032f * h);
                Vec3 tip = elbow + out * (.18f * radius) + up * (.065f * h);
                if (clearance.occupied(tip, reach)) continue;
                int joint = graph.add_node({elbow, trunk * .19f, collar, materials.wood, wood, 1});
                graph.add_node({tip, trunk * .064f, joint, materials.wood, wood, 2});
                for (int k = 0; k < 4; ++k) {
                    Vec3 axis = normalize(out + lower.unit_sphere() + up);
                    auto xf = spray_frame(tip, axis, lower.range(0, kTwoPi), .6f, Vec3(.75f));
                    a.instances[k].add(xf, {.tint_scale = {.72f, .79f, .63f}});
                }
            }
        }

        float base_az = trng.range(0, kTwoPi);
        float p1 = trng.range(0, kTwoPi), p2 = trng.range(0, kTwoPi);
        int gap_bough = trng.range_int(0, boughs - 1);
        for (int b = 0; b < total_boughs; ++b) {
            Seed bseed = seed.child("bough", b);
            Rng brng(bseed);
            bool apex = b >= boughs;
            float az = apex ? base_az + (b - boughs) * (kTwoPi / leaders) + brng.range(-.52f, .52f)
                            : base_az + (b + brng.range(-.28f, .28f)) * (kTwoPi / boughs);
            Vec3 dir = radial(az);
            // Multi-harmonic crown asymmetry gives real gnarled irregular perimeters.
            float lobe = .55f * std::sin(3 * az + p1) + .45f * std::sin(5 * az - p2);
            float notch = (!apex && b == gap_bough) ? .64f : 1.f;
            float radial_reach = apex ? radius * brng.range(.12f, .36f)
                                      : radius * clampf((brng.range(.46f, .80f) + .20f * lobe) * notch, .28f, .92f);
            float z_frac = apex ? brng.range(.76f, .98f)
                                : clampf(brng.range(.22f, .76f) + .18f * lobe, .16f, .86f);
            if (vase && !apex) {
                radial_reach = radius * (.63f + .14f * lobe + brng.range(-.06f, .12f));
                z_frac = brng.range(.50f, .75f);
            }
            if (clonal) radial_reach *= 1.f - .28f * z_frac;
            if (juniper && !apex) z_frac = lerpf(.08f, .64f, z_frac);
            if (profile("columnar")) radial_reach *= .78f;
            float bough_z = lerpf(crown_base + .10f * h * crown, h - .06f * h * crown, z_frac);
            Vec3 bough_tip = dir * radial_reach + up * bough_z;
            if (clearance.occupied(bough_tip, 0)) continue;

            // Fork from the stem facing this lobe to avoid crossing the trunk.
            int root_node = *std::max_element(crotches.begin(), crotches.end(), [&](int x, int y) {
                return dot(graph.nodes[x].pos, dir) < dot(graph.nodes[y].pos, dir);
            });
            // Stagger branch collars down the bole. Leave the leaders at
            // the fork, and let the lower scaffold carry the widest sprays.
            if (!apex && !juniper) {
                float attach = graph.nodes[root_node].pos.z * lerpf(clonal ? .59f : .74f, 1.f, z_frac);
                while (graph.nodes[root_node].parent >= 0 &&
                       graph.nodes[graph.nodes[root_node].parent].pos.z >= attach)
                    root_node = graph.nodes[root_node].parent;
            }
            Vec3 root_pos = graph.nodes[root_node].pos;
            int limb_node = root_node;
            Vec3 bend_side = cross(up, dir) * (brng.range(-.12f, .12f) * radius);
            int fork = root_node;
            for (int k = 1; k <= 4; ++k) {
                float u = k * .25f;
                float arch = vase ? .19f : clonal ? .03f : .08f;
                Vec3 pos = lerp(root_pos, bough_tip, vase ? u * (.38f + .62f * u) : u);
                pos.z = lerpf(root_pos.z, bough_tip.z, u) + std::sin(u * kPi) * arch * h * crown;
                pos += bend_side * std::sin(u * kPi);
                if (k < 4 && !vase && !clonal)
                    pos += Rng(bseed.child("elbow", k)).unit_sphere() * (radius * (juniper ? .12f : .06f));
                float r = trunk * (.69f - .56f * u);
                if (k == 3) fork = limb_node;
                limb_node = graph.add_node({pos, r, limb_node, materials.wood, wood, 1});
            }

            float bough_hue = brng.range(-1.f, 1.f);
            Vec3 bough_tint = Vec3{1.f + .09f * bough_hue, 1.f + .05f * bough_hue, 1.f - .09f * bough_hue} *
                              brng.range(.84f, 1.16f);

            for (int f = 0; f < sub_per_bough; ++f) {
                Seed fseed = bseed.child("sub", f);
                Rng frng(fseed);
                bool inner_floor = f == sub_per_bough - 1;
                float faz = az + (f - .5f * (sub_per_bough - 2)) * 1.05f + frng.range(-.35f, .35f);
                Vec3 fdir = radial(faz);
                float fdist = inner_floor ? radius * frng.range(.05f, .18f)
                                          : radius * (apex ? frng.range(.10f, .26f) : frng.range(.14f, .32f));
                float fz = inner_floor ? -.20f * h * crown
                                       : frng.range(-.12f, .22f) * h * crown + (f == 0 ? .09f * h * crown : 0.f);
                if (vase) fz = inner_floor ? .08f * h * crown : std::max(fz, -.025f * h * crown);
                if (twisting && inner_floor) {
                    fdist += radius * .13f;
                    fz *= .42f;
                }
                if (clonal && inner_floor) fz = -.04f * h * crown;
                if (juniper) fz *= .60f;
                Vec3 sub_center = (inner_floor ? graph.nodes[fork].pos : bough_tip) + fdir * fdist + up * fz;
                float xy_len = length(Vec2{sub_center.x, sub_center.y});
                float max_xy = radius * (apex ? .48f : vase ? .96f : .82f);
                if (xy_len > max_xy) {
                    sub_center.x *= max_xy / xy_len;
                    sub_center.y *= max_xy / xy_len;
                }
                sub_center.z = clampf(sub_center.z, crown_base + .06f * h * crown, h - .08f * h * crown);
                if (clearance.occupied(sub_center, 0)) continue;

                float sub_r = radius * (inner_floor ? frng.range(.24f, .34f)
                                                    : (apex ? frng.range(.22f, .32f) : frng.range(.20f, .30f)));
                float sub_h = std::min(sub_r * frng.range(.72f, 1.08f), .26f * h * crown);

                if (juniper) sub_h *= .65f;
                if (vase && inner_floor) sub_h *= .56f;
                if (passes.architectural_detail)
                    graph.add_node({sub_center, trunk * .10f, inner_floor ? fork : limb_node, materials.wood, wood, 2});
                Vec3 sub_tint = bough_tint * frng.range(.84f, 1.16f);
                // Buds on the same terminal fork share a direction and flush
                // of new growth. Leave the space between forks to lower limbs.
                float phase = frng.range(0, kTwoPi);
                for (int s = 0; s < shoots_per_sub; ++s) {
                    int fork_id = s % 3;
                    Rng tip(fseed.child("tip", fork_id));
                    Rng bud(fseed.child("bud", s));
                    float phi = phase + fork_id * (kTwoPi / 3) + tip.range(-.31f, .31f);
                    float elev = inner_floor ? tip.range(-.52f, .52f) : tip.range(-.32f, .89f);
                    float scatter = lerpf(.62f, .32f, clump);
                    phi += scatter * bud.range(-1, 1);
                    elev = clampf(elev + scatter * bud.range(-1, 1), -.78f, .98f);
                    float horiz = std::sqrt(std::max(0.f, 1.f - elev * elev));
                    Vec3 unit_off{horiz * std::cos(phi), horiz * std::sin(phi), elev};
                    float shell = (inner_floor ? .58f : .78f) + tip.range(-.12f, .14f) + bud.range(-.12f, .12f);
                    Vec3 end = sub_center + Vec3{unit_off.x * sub_r, unit_off.y * sub_r, unit_off.z * sub_h} * shell;
                    if (vase && !inner_floor && !apex) {
                        float drop = bud.uniform();
                        end += dir * (radius * .08f * drop);
                        end.z -= h * crown * p.branch_droop * drop * drop * 1.25f;
                    }
                    end.z = clampf(end.z, crown_base, std::max(crown_base + .1f, h - .04f * reach));
                    if (clearance.occupied(end, reach)) continue;
                    if (passes.micro_detail) twig(twigs, sub_center, end, trunk * .05f);

                    float scale = bud.range(.78f, 1.22f);
                    float vertical = std::min(scale, .25f * h * crown / std::max(.05f, reach));
                    float crown_h = saturate((end.z - crown_base) / std::max(.1f, h * crown));
                    float top = saturate(.5f + .5f * unit_off.z);
                    float radial_exp = saturate(length(Vec2{end.x, end.y}) / std::max(.1f, radius));
                    float exposure = saturate(.42f * crown_h + .34f * top + .12f * radial_exp +
                                              .12f * (inner_floor ? 0.f : 1.f));
                    // Deep dark shadowed inner leaves vs warm sunlit upper bough tips.
                    Vec3 shade_tint = lerp({.42f, .45f, .60f}, {1.12f, 1.07f, 1.12f}, exposure);
                    float senescence = (1 - health) * saturate(.5f + bough_hue) * (1 - exposure);
                    shade_tint *= Vec3{1 + .86f * senescence, 1 - .17f * senescence, 1 - .62f * senescence};
                    Vec3 color = clamp(sub_tint * shade_tint * bud.range(.84f, 1.18f), .38f, 1.30f);

                    Vec3 outward = normalize(unit_off + up * .25f);
                    if (juniper) vertical *= .72f;
                    if (vase && !inner_floor && !apex) outward = normalize(dir * .58f - up);
                    auto frame = spray_frame(end, outward, bud.range(0, kTwoPi), .65f, {scale, scale, vertical});
                    a.instances[bud.range_int(0, 3)].add(frame, {.tint_scale = color,
                        .nir_scale = lerpf(.78f, 1.01f, exposure) * tip.range(.96f, 1.04f)});
                }
            }
        }
        // Guarantee an apical crown cluster reaches measured height even when outer limbs droop.
        graph.add_node({up * (h * .92f), .02f * trunk, crotches.front(), materials.wood, wood});
        if (!clearance.occupied(up * (h - .25f * reach), reach)) {
            for (int k = 0; k < 4; ++k) {
                Rng ar(seed.child("apex_tuft", k));
                float r_off = ar.range(.04f, .18f);
                float z_off = ar.range(.12f, .42f);
                Vec3 pos = radial(base_az + k * golden_angle) * (radius * r_off) + up * (h - reach * z_off);
                Vec3 dir_a = up + ar.unit_sphere() * .3f;
                float roll_a = ar.range(0, kTwoPi);
                float scale_a = ar.range(.85f, 1.12f);
                auto frame = spray_frame(pos, dir_a, roll_a, .35f, Vec3(scale_a));
                a.instances[k % 4].add(frame, {.tint_scale = Vec3(ar.range(.96f, 1.16f))});
            }
        }
    } else if (shrub) {
        // Irregular multi-stemmed woody shrub/thicket grounded to z=0.
        Rng srng(seed.child("shrub"));
        int clumps = p.growth_habit == "shrub" ? std::clamp(stems + srng.range_int(-1, 1), 5, 12)
                                               : srng.range_int(6, 8);
        int shoots_per_clump = passes.architectural_detail ? 14 : 9;
        float reach = radius * lerpf(.23f, .16f, clump);
        float lai = (open ? 5.8f : 7.5f) + 1.1f * clump;
        float area = kPi * radius * radius * lai / std::max(1, clumps * shoots_per_clump);
        for (int i = 0; i < 3; ++i) {
            auto id = a.add_prototype(
                shoot(p, reach, area, materials, leaf, wood, health, passes.micro_detail, seed.child("shoot", i)));
            a.instances.push_back({id});
        }
        float phase = srng.range(0, kTwoPi);
        for (int c = 0; c < clumps; ++c) {
            Seed cseed = seed.child("clump", c);
            Rng crng(cseed);
            bool center_clump = c == 0;
            float az = phase + (c - 1) * (kTwoPi / std::max(1, clumps - 1)) + crng.range(-.34f, .34f);
            float dist = center_clump ? radius * crng.range(0.f, .12f) : radius * crng.range(.30f, .60f);
            float clump_r = radius * (center_clump ? crng.range(.36f, .46f) : crng.range(.28f, .42f));
            float clump_h = h * (center_clump ? crng.range(.86f, 1.0f) : crng.range(.52f, .88f));
            Vec3 cpos = radial(az) * dist + up * (clump_h * .44f);
            if (clearance.occupied(cpos, 0)) continue;
            auto stem_node = graph.add_node({radial(az) * (dist * .35f) - up * (.04f * h), trunk * 1.1f, -1, materials.wood, wood});
            Vec3 elbow = lerp(graph.nodes[stem_node].pos, cpos, .45f) + radial(az + 1.4f) * (.09f * radius);
            stem_node = graph.add_node({elbow, trunk * .73f, stem_node, materials.wood, wood});
            graph.add_node({cpos, trunk * .32f, stem_node, materials.wood, wood, 1});
            float chue = crng.range(-1.f, 1.f);
            Vec3 ctint = Vec3{1.f + .08f * chue, 1.f + .05f * chue, 1.f - .08f * chue} * crng.range(.84f, 1.16f);
            for (int s = 0; s < shoots_per_clump; ++s) {
                Rng bud(cseed.child("bud", s));
                float phi = s * golden_angle + bud.range(-.45f, .45f);
                float elev = bud.range(-.85f, .96f);
                float horiz = std::sqrt(std::max(0.f, 1.f - elev * elev));
                Vec3 unit_off{horiz * std::cos(phi), horiz * std::sin(phi), elev};
                float shell = lerpf(.56f, 1.06f, bud.uniform());
                Vec3 end = cpos + Vec3{unit_off.x * clump_r, unit_off.y * clump_r, unit_off.z * clump_h * .55f} * shell;
                end.z = clampf(end.z, .02f, h - .05f * reach);
                if (clearance.occupied(end, reach)) continue;
                if (passes.micro_detail) twig(twigs, cpos, end, trunk * .08f);
                float scale = bud.range(.78f, 1.20f);
                float vertical = std::min(scale, .34f * h / std::max(.04f, reach));
                float exp = saturate(.50f * (end.z / h) + .50f * saturate(.5f + .5f * unit_off.z));
                Vec3 color = clamp(ctint * lerp({.50f, .60f, .54f}, {1.12f, 1.14f, .94f}, exp) * bud.range(.84f, 1.16f),
                                   .40f, 1.28f);
                auto frame = spray_frame(end, normalize(unit_off + up * .25f), bud.range(0, kTwoPi), .60f,
                                         {scale, scale, vertical});
                a.instances[bud.range_int(0, 2)].add(frame, {.tint_scale = color});
            }
        }
    } else {
        // Open-grown spires retain lower whorls than the compacted forest
        // crown ratio suggests. Pines keep their surveyed clear bole.
        if (!pine || young) {
            crown = std::max(crown, bark == Bark::Fluted ? .63f : .72f);
            conical = std::max(conical, .91f);
        }
        int tiers = int(clampf(std::round(h * crown * std::max(p.whorls_per_meter, 1.15f)), 10, pine ? 14 : 20));
        int limbs = std::max(4, int(std::round((whorled ? 5.f : 6.f) / stems)));
        int shoots = passes.architectural_detail && !young ? (pine ? 10 : 12) : 6;
        float reach = radius * lerpf(.24f, .16f, clump);
        float lai = young ? 5.2f : (pine ? 6.4f : 9.8f) + 1.2f * clump + .8f * conical;
        float area = kPi * radius * radius * lai / std::max(1, tiers * limbs * stems * shoots);
        float star_phase = Rng(seed.child("star")).range(0, kTwoPi);
        int star_arms = Rng(seed.child("arms")).range_int(5, 7);
        for (int i = 0; i < 3; ++i) {
            auto id = a.add_prototype(
                shoot(p, reach, area, materials, leaf, wood, health, passes.micro_detail, seed.child("shoot", i)));
            a.instances.push_back({id});
        }
        for (int s = 0; s < stems; ++s) {
            Seed stem = seed.child("stem", s);
            Rng rng(stem);
            Vec3 lean = radial(s * golden_angle + rng.range(-.35f, .35f)) *
                        (radius * (s ? .28f : .05f) * (1 - .55f * dominance));
            float clear = std::max(.025f, (1 - crown) * .95f);
            Vec3 foot = s ? normalize(lean) * trunk : Vec3{};
            auto parent = bole(graph, scars, p, materials.wood, wood, trunk, foot,
                               lean * clear + up * (clear * h), .87f, stem, clearance);
            for (int i = 0; i < tiers; ++i) {
                Seed tier = stem.child("tier", i);
                Rng r(tier);
                float t = (i + r.range(.18f, .82f)) / tiers;
                // Distinct profiles: sharp pyramidal spruce vs irregular open pine vs gnarled rounded pinyon.
                float rounded_env = std::pow(4 * t * (1 - t), .40f) * (.75f + .25f * (1 - t));
                float conical_env = std::pow(1 - t, tapered ? .82f : .66f) * (.82f + .18f * smoothstep(0.f, .18f, t));
                float spread = lerpf(rounded_env, conical_env, pine ? (tapered ? .45f : .08f) : conical);
                if (profile("flat_topped")) spread = std::pow(rounded_env, .46f);
                if (profile("columnar")) spread = lerpf(spread, .88f * std::pow(1 - t * .6f, .35f), .55f);
                float z = h * (1 - crown + t * crown * .96f);
                float rise = clampf(radius * spread / std::tan(angle), -.1f * h * crown, .24f * h * crown);
                float base = std::max(graph.nodes[parent].pos.z + .001f, z - rise * 2 * t * (1 - t));
                Vec3 start = lean * (base / h) + up * base;
                parent = graph.add_node({start, trunk * (.87f - .81f * t), parent, materials.wood, wood});
                float tier_power = r.range(.80f, 1.18f);
                float tier_az = star_phase + golden_angle * i + r.range(-.45f, .45f);
                for (int j = 0; j < limbs; ++j) {
                    Seed limb = tier.child("limb", j);
                    Rng v(limb);
                    float az = tier_az + j * (kTwoPi / limbs) + v.range(-.30f, .30f);
                    Vec3 dir = radial(az), side = cross(up, dir);
                    float arm = .5f + .5f * std::cos(star_arms * (az - star_phase));
                    float star_depth = lerpf(.26f, .52f, t);
                    // Occasional shorter weathered limbs create real craggy notches like ponderosa_pine.cpp.
                    float snag_scale = (open && i > 1 && i + 2 < tiers && v.chance(.11f)) ? v.range(.28f, .52f) : 1.f;
                    float span = radius * spread * tier_power * snag_scale *
                                 (v.range(.68f, 1.08f) * lerpf(1.f - star_depth, 1.f + .46f * star_depth, arm));
                    float lift = h * crown * v.range(-.08f, .09f) * (1 - .45f * conical);
                    Vec3 target = dir * span + up * (z + lift) + lean * (z / h);
                    Vec3 crook = side * (span * v.range(-.21f, .21f) * (pine ? 1.f : .34f));
                    float droop = span * std::max(p.branch_droop, .14f) * (1 - .65f * t);
                    float tip = span * std::max(p.branch_upturn_tip, .16f);
                    auto branch = [&](float u) {
                        Vec3 pos = lerp(start, target, u) + crook * std::sin(kPi * u) -
                                   up * (droop * std::sin(u * kPi) - tip * u * u);
                        pos.z = clampf(pos.z, (1 - crown) * h, h - .06f * reach);
                        return pos;
                    };
                    if (clearance.occupied(branch(.5f), 0) || clearance.occupied(branch(1), 0)) continue;
                    std::array<int, 4> nodes{parent};
                    for (int k = 1; k <= 3; ++k) {
                        float u = k / 3.f;
                        float rad = trunk * (.30f - .24f * u) * (1 - .58f * t);
                        nodes[k] = graph.add_node({branch(u), rad, nodes[k - 1], materials.wood, wood, 1});
                    }
                    Vec3 tint_rgb{1.f + v.range(-.09f, .09f), 1.f + v.range(-.05f, .05f),
                                  1.f + v.range(-.08f, .08f)};
                    Vec3 limb_tint = tint_rgb * v.range(.82f, 1.18f);
                    for (int l = 0; l < shoots; ++l) {
                        Rng bud(limb.child("bud", l));
                        // Paired lateral pads and a terminal tuft, with bare
                        // internodes instead of an even ribbon of needles.
                        int pad = l % 3;
                        Rng tip(limb.child("pad", pad));
                        float f = (pad == 2 ? .94f : .49f + .22f * pad) + tip.range(-.05f, .05f);
                        f = saturate(f + bud.range(-.09f, .09f));
                        float lateral = span * (pad == 2 ? .08f : lerpf(.22f, .12f, t)) * bud.range(.52f, 1.2f);
                        Vec3 end = branch(f) + side * (l % 2 ? lateral : -lateral);
                        float scale = bud.range(.74f, 1.18f) * lerpf(1.f, std::max(.45f, spread), .32f * conical);
                        if (!pine) scale *= 1 - .58f * smoothstep(.76f, 1, t);
                        float vertical = std::min(scale, .22f * h * crown / std::max(.05f, reach));
                        end.z += reach * vertical * bud.range(-.18f, .62f);
                        end.z = clampf(end.z, (1 - crown) * h, h - .25f * reach * vertical);
                        if (clearance.occupied(end, reach)) continue;
                        if (passes.architectural_detail)
                            twig(twigs, graph.nodes[nodes[int(3 * f)]].pos, end, trunk * .032f);
                        float light = .56f * saturate((end.z / h - 1 + crown) / crown) + .44f * f;
                        Vec3 color = clamp(limb_tint * lerp({.48f, .49f, .65f}, {1.12f, 1.08f, 1.16f}, light) *
                                           bud.range(.82f, 1.20f), .40f, 1.30f);
                        Vec3 outward = normalize(dir * .60f + up * .80f);
                        auto frame = spray_frame(end, outward, bud.range(0, kTwoPi), .55f, {scale, scale, vertical});
                        a.instances[bud.range_int(0, 2)].add(frame, {.tint_scale = color,
                            .nir_scale = lerpf(.87f, 1.06f, light) * tip.range(.94f, 1.06f)});
                    }
                }
            }
            // The terminal leader narrows above the last whorl.
            Vec3 apex = lean + up * h;
            graph.add_node({apex, .006f * trunk, parent, materials.wood, wood});
            if (!clearance.occupied(apex, reach * 1.4f)) {
                Vec3 leader = pine ? Vec3(.75f) : Vec3{.32f, .32f, .86f};
                a.instances[0].add(spray_frame(apex - up * (.36f * reach), up, 0, .2f, leader),
                                   {.tint_scale = Vec3(1.08f)});
                for (int k = 0; k < 4; ++k) {
                    Rng ar(stem.child("spire", k));
                    float dz = ar.range(.35f, .75f);
                    float dr = ar.range(.12f, .28f);
                    Vec3 pos = apex - up * (reach * dz) + radial(star_phase + k * golden_angle) * (reach * dr);
                    float roll_a = ar.range(0, kTwoPi);
                    float tint_a = ar.range(.92f, 1.14f);
                    a.instances[k % 3].add(
                        spray_frame(pos, up + radial(k * golden_angle) * .5f, roll_a, .45f, Vec3(pine ? .72f : .48f)),
                        {.tint_scale = Vec3(tint_a)});
                }
            }
        }
    }
    TubeMeshOptions opts;
    bool fibrous = bark == Bark::Fluted || bark == Bark::Shredded;
    opts.radial_segments_base = shrub ? 8 : 32;
    opts.branch_collar = shrub ? 0 : .28f;
    opts.radial_segments_min = 3;
    opts.subdivisions_per_segment = 1;
    opts.root_flare_height = trunk * (fibrous ? 10.f : 5.f);
    opts.root_flare_lobes = fibrous ? 7 : 5;
    opts.bark_ridge_freq = fibrous ? 9.f : 7.f;
    opts.bark_vertical_scale = fibrous ? 4.6f : 1.25f;
    opts.bark_ridge_depth = bark == Bark::Smooth || clonal ? 0.f : p.bark_fissure_depth * (fibrous ? 1.65f : 1.f);
    auto mesh = geom_ops::mesh_tube_graph(graph, opts, seed.child("bark"));
    const auto& bark_spectrum = lib.get(materials.wood).reflectance;
    const auto& fissure = lib.get(scars.material).reflectance;
    Vec3 color = bark_spectrum.to_linear_srgb(), dark = fissure.to_linear_srgb();
    if (clonal || fibrous) mesh.vertex_albedo.reserve(mesh.positions.size());
    for (size_t i = 0; i < mesh.positions.size(); ++i) {
        auto pos = mesh.positions[i];
        auto& attr = mesh.attrs[i];
        float ridge = gradient_noise(pos * (fibrous ? Vec3{13, 13, .85f} : Vec3{6, 6, 5}));
        if (fibrous) {
            // The transverse UV wraps exactly once around each stem. Long
            // bundles of fibers wind with the trunk, splitting into strands.
            float phase = kTwoPi * mesh.uvs[i].x + (juniper ? .84f : .05f) * pos.z;
            ridge += .36f * std::sin(11 * phase + 1.6f * ridge);
        }
        attr.color_jitter = clampf(ridge * (fibrous || p.species_id.starts_with("platanus_") ? 3.5f : 1.25f), -1, 1);
        if (clonal || fibrous) {
            // Blend over vertices so the upper margin of old fissured bark
            // can vary continuously around a pale trunk, across triangle edges.
            float exposed = clonal ? smoothstep(.045f, .21f, pos.z / h + .13f * ridge)
                                    : smoothstep(-.48f, .06f, ridge);
            if (clonal) {
                float lenticel = gradient_noise(pos * Vec3{9, 9, 86});
                exposed *= 1 - .78f * smoothstep(.22f, .54f, lenticel);
            }
            mesh.vertex_albedo.emplace_back(lerp(dark, color, exposed),
                                           lerpf(fissure.nir_850nm(), bark_spectrum.nir_850nm(), exposed));
            attr.ao = exposed;
            attr.curvature = exposed - 1;
        }
        attr.height_above_ground = std::max(0.f, pos.z);
        attr.moisture = .56f * (1 - smoothstep(0, trunk * 3, pos.z + ridge * .13f));
    }
    a.meshes.push_back(std::move(mesh));
    a.bounds = geom_ops::compute_asset_bounds(a);
}

// Estimate area-equivalent vertical footprint of a prototype once per shared crown.
// Combine with outer drip-line radius so open/jagged crowns never inflate into
// oversized cushions when normalized to the surveyed LiDAR crown_radius_m.
float crown_footprint(const AssetGeometry& a) {
    constexpr int n = 36;
    std::array<float, n * n> area{};
    Vec3 lower = a.bounds.min, extent = a.bounds.extent();
    if (!(extent.x > 0 && extent.y > 0)) return .1f;
    float cell = extent.x * extent.y / (n * n);
    std::vector<float> radii;
    auto add = [&](Vec3 p, float projected) {
        int x = std::clamp(int((p.x - lower.x) * n / extent.x), 0, n - 1);
        int y = std::clamp(int((p.y - lower.y) * n / extent.y), 0, n - 1);
        area[y * n + x] += projected;
    };
    for (const auto& group : a.instances) {
        auto& shoot = a.prototypes[group.prototype_index];
        // Stratify area samples over repeated sprays. Rotate the sample
        // phase so every blade contributes across neighboring placements.
        size_t phase = 0;
        for (const auto& transform : group.transforms) {
            ++phase;
            Vec3 origin = transform.transform_point({});
            radii.push_back(std::hypot(origin.x, origin.y));
            for (const auto& leaf : shoot.meshes) {
                constexpr int stride = 4;
                for (size_t i = 3 * (phase % stride); i < leaf.indices.size(); i += 3 * stride) {
                    auto vertex = [&](int j) { return transform.transform_point(leaf.positions[leaf.indices[i + j]]); };
                    auto p = vertex(0), q = vertex(1), r = vertex(2);
                    add((p + q + r) / 3, stride * .5f * std::abs(cross(q - p, r - p).z));
                }
            }
            for (const auto& needles : shoot.curves) {
                if (needles.type != CurveSet::CurveType::FlatLinear) continue;
                float scale = std::sqrt(length(cross(transform.transform_vector({1, 0, 0}),
                                                     transform.transform_vector({0, 1, 0}))));
                constexpr int stride = 5;
                for (size_t j = phase % stride; j < needles.indices.size(); j += stride) {
                    auto i = needles.indices[j];
                    Vec4 p = needles.vertices[i], q = needles.vertices[i + 1];
                    auto u = transform.transform_point(p.xyz()), v = transform.transform_point(q.xyz());
                    add((u + v) * .5f, stride * (p.w + q.w) * scale * std::hypot(v.x - u.x, v.y - u.y));
                }
            }
        }
    }
    float covered = 0;
    for (float density : area) covered += cell * (1 - std::exp(-density / cell));
    float area_r = std::sqrt(covered * kInvPi);
    if (radii.size() < 8) return area_r;
    std::nth_element(radii.begin(), radii.begin() + radii.size() * 9 / 10, radii.end());
    float outer_r = radii[radii.size() * 9 / 10];
    // Prevent ultra-sparse canopies from inflating while preserving jagged arm reach.
    return std::max(area_r, outer_r * .87f);
}
} // namespace

namespace {
constexpr float sapling_max_m = 7;

// A young tree is a slim leader branched almost to the ground under smooth bark, and not a small adult.
SpeciesProfile juvenile(SpeciesProfile p) {
    bool needles = is_conifer_foliage(p);
    p.height_typical_m = 3;
    p.crown_ratio = needles ? .94f : .80f;
    p.crown_radius_to_height = needles ? .24f : .27f;
    p.apical_dominance = std::max(p.apical_dominance, needles ? .95f : .62f);
    p.crown_profile = needles ? "open_conical" : "open_oval";
    p.stems_count_mean = 1;
    p.bark_fissure_depth = std::min(p.bark_fissure_depth, .01f);
    return p;
}
} // namespace

void Builder::plant(const Value& v, InstanceMeta& meta) {
    meta.species_id = v.at("species_id").as<std::string>();
    const auto* spec = knowledge.find_species(meta.species_id);
    SpeciesProfile p = spec ? *spec : fallback(meta.species_id);
    meta.height_m = positive(v.get("height_m", p.height_typical_m), "height_m");
    const auto stage = v.get("form", std::string("mature"));
    bool young = stage == "sapling";
    if (!young && stage != "mature") throw std::runtime_error("Vegetation form must be mature or sapling");
    if (young && (p.growth_habit != "tree" || meta.height_m > sapling_max_m))
        throw std::runtime_error("A sapling must be a tree species no taller than 7 m");
    if (young) p = juvenile(std::move(p));
    // A survey sees any plant this low as a closed bush, whatever its species.
    bool shrub = !young && (p.growth_habit == "grass" || meta.height_m < 3 || p.growth_habit.find("shrub") != std::string::npos);
    meta.kind = shrub ? "shrub" : "tree";
    meta.crown_radius_m =
        positive(v.get("crown_radius_m", p.crown_radius_to_height * meta.height_m), "crown_radius_m");
    meta.area_m2 = kPi * meta.crown_radius_m * meta.crown_radius_m;
    meta.health = saturate(v.get("health", 1.f));
    auto seed = Seed::from_u64(tile.seed).child("plant", v.get("seed", uint64_t(meta.instance_id)));
    // Share the expensive nested BVH across placements. Each form still
    // receives a continuous distribution of aspect, azimuth and allometry.
    int variation = int(seed.child("form").value % 2);
    int health = int(std::round(meta.health * 10));
    auto key = meta.species_id + "/" + (young ? "sapling" : meta.kind) + "/" + std::to_string(variation) + "/" + std::to_string(health);
    auto& [proto, radius, colors] = crowns[key];
    Seed form = Seed::from_u64(tile.seed).child(meta.species_id, variation);
    if (!proto) {
        proto = &asset(key);
        if (tile.passes.materials) colors = palette(tile.scene.materials, p, key, health * .1f);
        grow(*proto, p, tile.passes, colors, tile.scene.materials, health * .1f, form, shrub, young);
        if (!proto->instances.empty())
            radius = crown_footprint(*proto);
        else
            radius = (proto->bounds.extent().x + proto->bounds.extent().y) * .25f;
    }
    Rng r(seed.child("placement"));
    float scale = meta.crown_radius_m / std::max(.08f, radius);
    float stretch = r.range(.93f, 1.08f);
    float azimuth = r.uniform() * kTwoPi;
    if (bool(v.find("crown_aspect")) != bool(v.find("crown_azimuth_deg")))
        throw std::runtime_error("Specify crown_aspect and crown_azimuth_deg together");
    if (v.find("crown_aspect")) {
        float aspect = v.at("crown_aspect").number<float>();
        if (aspect < 1) throw std::runtime_error("crown_aspect must be at least one");
        // Bound aspect gently so explicit inputs never distort a single tree into an unnatural oval.
        stretch = std::sqrt(std::min(aspect, 1.25f));
        azimuth = deg_to_rad(v.at("crown_azimuth_deg").number<float>());
    }
    Vec2 center{v.at("x").number<float>(), v.at("y").number<float>()};
    Vec2 xy = center;
    // A survey locates the crown, which can overhang the road. Root it
    // in the nearest verge when its centre projects onto the pavement.
    if (!shrub && !paving.empty()) {
        auto q = (center - tile.min_xy) / cell;
        int x = int(std::floor(q.x)), y = int(std::floor(q.y));
        if (x >= 0 && x < cols && y >= 0 && y < rows && paving[y * cols + x] < -.25f) {
            float best = 5.f;
            int reach = int(std::ceil(best / cell));
            for (int j = std::max(0, y - reach); j <= std::min(rows - 1, y + reach); ++j)
                for (int i = std::max(0, x - reach); i <= std::min(cols - 1, x + reach); ++i) {
                    // Leave room for the trunk on either side of the
                    // one-metre planting strip, even on a 50 cm grid.
                    if (paving[j * cols + i] < .24f) continue;
                    Vec2 p = tile.min_xy + Vec2{i + .5f, j + .5f} * cell;
                    float d = length(p - center);
                    if (d < best) {
                        best = d;
                        xy = p;
                    }
                }
        }
    }
    // Let the stem lean up to eight degrees back toward the measured
    // crown. Preserve vertical extent and the shared prototype.
    Vec2 lean = (center - xy) / std::max(.75f * meta.height_m, length(center - xy) / .14f);
    if (bool(v.find("lean_deg")) != bool(v.find("lean_azimuth_deg")))
        throw std::runtime_error("Specify lean_deg and lean_azimuth_deg together");
    if (v.find("lean_deg")) {
        float angle = v.at("lean_deg").number<float>(), toward = deg_to_rad(v.at("lean_azimuth_deg").number<float>());
        if (!(angle >= 0 && angle <= 40) || !std::isfinite(toward)) throw std::runtime_error("lean_deg must lie between 0 and 40");
        lean += Vec2{std::cos(toward), std::sin(toward)} * std::tan(deg_to_rad(angle));
    }
    auto base = Mat4::from_basis({1,0,0}, {0,1,0}, xyz(lean, 1), xyz(xy, tile.elevation(xy)));
    auto xf = base * Mat4::rotation_z(azimuth) *
              Mat4::scale({scale * stretch, scale / stretch, meta.height_m / proto->bounds.max.z});
    auto* model = proto;
    if (!conductors.empty()) {
        Clearance pruning{xf};
        auto bounds = proto->bounds.transformed(xf);
        for (auto& wire : conductors)
            if (pruning.intersects(bounds, wire)) pruning.wires.push_back(wire);
        if (!pruning.wires.empty()) {
            model = &asset(key + "/pruned/" + std::to_string(meta.instance_id));
            grow(*model, p, tile.passes, colors, tile.scene.materials, health * .1f, form, shrub, young, pruning);
            if (!model->bounds.valid()) return;
        }
    }
    Vec3 color = tile.passes.materials ? tint(v, "tint") : Vec3(1);
    float nir = tile.passes.materials ? v.get("nir_scale", 1.f) : 1.f;
    if (nir < 0) throw std::runtime_error("NIR scale must be nonnegative");
    tile.scene.assets.push_back(
        {model, Mat4d::from_mat4(xf), {.instance_id = meta.instance_id, .tint_scale = color, .nir_scale = nir}});
}
} // namespace sierra::tile
