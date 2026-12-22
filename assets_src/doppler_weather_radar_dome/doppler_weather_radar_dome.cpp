#include "sierra/geom_ops.hpp"
#include "sierra/plugin.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <deque>
#include <utility>

namespace {
using namespace sierra;
using B = BuiltinMaterial;
using D = MicroDetailType;
constexpr Vec3 X{1, 0, 0}, Y{0, 1, 0}, Z{0, 0, 1};
constexpr float sides[] = {-1.f, 1.f};

Mat4 at(Vec3 p) {
    return Mat4::translation(p);
}
Vec3 radial(float a) {
    return {std::cos(a), std::sin(a), 0};
}
Mat4 facing(Vec3 p, Vec3 normal) {
    auto f = Basis::from_normal(normal);
    return Mat4::from_basis(f.tangent, f.bitangent, f.normal, p);
}
std::vector<Vec3> ngon(int n, float r, float z, float phase) {
    std::vector<Vec3> ring;
    for (int i = 0; i < n; i++) ring.push_back(radial(phase + kTwoPi * i / n) * r + Z * z);
    return ring;
}

// A fabrication bench: one mesh, one semantic part and a local work frame.
struct Shop {
    Mesh* mesh;
    PartId part;
    Mat4 frame{};
    Shop local(Mat4 xf) const { return {mesh, part, frame * xf}; }
    Shop as(PartId id) const { return {mesh, id, frame}; }
    void add(const Mesh& m, float tint = 0) const { geom_ops::append_mesh(*mesh, m, frame, tint); }
    void box(Vec3 p, Vec3 size, MaterialId mat, float bevel = 0, float tint = 0) const {
        local(at(p)).add(geom_ops::make_beveled_box(size * .5f, bevel, mat, part), tint);
    }
    void drum(float lo, float hi, float r0, float r1, MaterialId mat, int n = 32) const {
        local(at(Z * lo)).add(geom_ops::make_cylinder(r0, r1, hi - lo, n, 1, mat, part));
    }
    void tube(Vec3 a, Vec3 b, float r, MaterialId mat, int n = 8) const {
        local(facing(a, b - a)).add(geom_ops::make_cylinder(r, r, length(b - a), n, 1, mat, part));
    }
    Shop along(Vec3 a, Vec3 b) const {
        Vec3 u = normalize(b - a), v = normalize(cross(std::abs(u.z) > .999f ? Y : Z, u));
        return local(Mat4::from_basis(u, v, cross(u, v), (a + b) * .5f));
    }
    void beam(Vec3 a, Vec3 b, float w, float h, MaterialId mat, float bevel = 0) const {
        along(a, b).box({}, {length(b - a), w, h}, mat, bevel);
    }
    // Flat charts keep folded plate, chamfers and facets crisp.
    void polygon(const std::vector<Vec3>& p, MaterialId mat, float tint = 0) const {
        Mesh m;
        m.default_material = mat;
        m.default_part = part;
        m.positions = p;
        for (uint32_t i = 2; i < p.size(); i++) m.indices.insert(m.indices.end(), {0u, i - 1, i});
        Vec3 u = normalize(p[1] - p[0]), n = normalize(cross(u, p[2] - p[0])), v = cross(n, u);
        for (Vec3 q : p) m.uvs.push_back({dot(q - p[0], u), dot(q - p[0], v)});
        geom_ops::compute_tangents(m);
        add(m, tint);
    }
    // Join two counterclockwise rings, the second lying above the first.
    void loft(const std::vector<Vec3>& a, const std::vector<Vec3>& b, MaterialId mat, bool top = true,
              bool bottom = false, float tint = 0) const {
        size_t n = a.size();
        for (size_t i = 0; i < n; i++) polygon({a[i], a[(i + 1) % n], b[(i + 1) % n], b[i]}, mat, tint);
        if (top) polygon(b, mat, tint);
        if (bottom) polygon({a.rbegin(), a.rend()}, mat, tint);
    }
};

struct Site {
    AssetGeometry& asset;
    Seed seed;
    const EnvState& env;
    const AssetParams& params;
    float wear = saturate(env.weathering), old = saturate(env.age);
    std::deque<Mesh> work;

    Site(AssetGeometry& out, Seed key, const EnvState& state, const AssetParams& options)
        : asset(out), seed(key), env(state), params(options) {}

    MaterialId finish(const char* name, Vec3 rgb, float nir, float rough, float metal = 0,
                      D detail = D::None, float scale = 3, float bump = .008f) {
        auto m = asset.custom_materials.get(mat_id(metal > .5f ? B::GalvanizedSteel : B::DefaultNeutral));
        m.name = name;
        m.reflectance = Spectrum12::from_rgb_and_nir(rgb, nir);
        m.roughness = rough;
        m.metallic = metal;
        m.mat_class = metal > .5f ? MaterialClass::Conductor : MaterialClass::OpaqueDielectric;
        m.micro_detail = detail;
        m.bump_scale = scale;
        m.bump_strength = bump;
        m.moisture_darkening = .1f;
        m.weathering_tint = metal > .5f ? Vec3{.16f, .155f, .145f} : Vec3{.17f, .145f, .11f};
        m.thermal_emissivity = metal > .5f ? .32f : .91f;
        m.density_kg_m3 = 7850;
        return asset.custom_materials.register_material(m);
    }
    MaterialId variant(B from, const char* name, float gain, float rough) {
        auto m = asset.custom_materials.get(mat_id(from));
        m.name = name;
        m.reflectance = Spectrum12::from_rgb_and_nir(m.reflectance.to_linear_srgb() * gain,
                                                     m.reflectance.nir_850nm() * gain);
        m.roughness = rough;
        return asset.custom_materials.register_material(m);
    }

    MaterialId zinc = finish("galvanized_weathered", {.31f, .325f, .33f}, .27f, .46f + .12f * wear, .72f,
                             D::CorrugatedMetal, 9, .03f);
    MaterialId bright = finish("galvanized_bright", {.42f, .435f, .44f}, .34f, .38f, .85f, D::CorrugatedMetal, 9, .02f);
    MaterialId dark = finish("black_polymer", {.021f, .021f, .022f}, .04f, .55f);
    MaterialId yellow = finish("safety_yellow", {.6f, .34f, .02f}, .55f, .5f);
    MaterialId red = finish("aviation_red_lens", {.4f, .012f, .01f}, .42f, .12f);
    MaterialId footing = variant(B::CastConcrete, "broomed_footing", 1.05f - .12f * wear, .82f);
    [[maybe_unused]] static constexpr MaterialId rust = mat_id(B::RustedSteel), hole = mat_id(B::DarkInterior);

    Shop shop(const char* name, PartId part, Mat4 frame = {}) {
        auto& m = work.emplace_back();
        m.name = name;
        return {&m, part, frame};
    }
    Shop prototype(Prototype& p, const char* name, PartId part) {
        p.name = name;
        return {&p.meshes.emplace_back(), part, {}};
    }
    InstanceGroup repeated(Prototype p) {
        InstanceGroup g;
        g.prototype_index = asset.add_prototype(std::move(p));
        return g;
    }
    void place(InstanceGroup g) {
        if (g.count()) asset.instances.push_back(std::move(g));
    }

    InstanceGroup bolts(PartId part, float r = .022f) {
        Prototype p;
        auto a = prototype(p, "Hex bolt and washer", part);
        a.drum(-.006f, .006f, r * 1.5f, r * 1.5f, bright, 12);
        a.drum(.006f, r * 1.4f, r, r * .97f, zinc, 6);
        return repeated(std::move(p));
    }

    MaterialId fenceWire = finish("oxidized_fence_wire", {.15f, .155f, .155f}, .15f, .7f);

    // Chain link on driven posts, three barbed strands leaning outward.
    void fence(const std::vector<Vec3>& route, PartId part, float height = 2.2f) {
        Prototype cloth, post;
        cloth.name = "Chain link bay";
        auto& wire = cloth.curves.emplace_back();
        wire.material = fenceWire;
        wire.part = part;
        constexpr float w = 3, mesh = .075f;
        for (float c = mesh - height; c < w; c += mesh)
            for (bool rise : {false, true}) {
                float x0 = std::max(0.f, c), x1 = std::min(w, c + height);
                float z0 = x0 - c, z1 = x1 - c;
                if (!rise) z0 = height - z0, z1 = height - z1;
                wire.add_strand({{x0, 0, z0 + .05f}, {x1, 0, z1 + .05f}}, {.0017f, .0017f});
            }
        for (int i = 0; i < 3; i++) {
            float s = .1f + .11f * i;
            wire.add_strand({{0, -s, height + .08f + s}, {w * .5f, -s, height + .068f + s}, {w, -s, height + .08f + s}},
                            {.0024f, .0024f, .0024f});
        }
        auto rail = Shop{&cloth.meshes.emplace_back(), part};
        rail.tube({0, 0, height + .05f}, {w, 0, height + .05f}, .021f, zinc);
        auto a = prototype(post, "Fence post", part);
        a.tube({0, 0, -.5f}, {0, 0, height + .09f}, .034f, zinc, 10);
        a.beam({0, 0, height + .06f}, {0, -.36f, height + .44f}, .03f, .012f, zinc);
        a.tube({0, 0, -.3f}, {0, 0, .03f}, .13f, footing, 12);
        auto bays = repeated(std::move(cloth)), posts = repeated(std::move(post));
        int serial = 0;
        for (size_t k = 1; k < route.size(); k++) {
            Vec3 p = route[k - 1], q = route[k], u = normalize(q - p);
            int n = std::max(1, int(std::ceil(length(q - p) / w)));
            float span = length(q - p) / n;
            Mat4 turn = Mat4::from_basis(u, cross(Z, u), Z, {});
            for (int i = 0; i <= n; i++, serial++) {
                Rng r(seed.child("fence", serial));
                float lean = r.normal(0, .008f + .05f * env.wind_damage);
                Mat4 xf = at(p + u * (span * i)) * turn;
                posts.add(xf * Mat4::rotation_x(lean));
                if (i < n) bays.add(xf * Mat4::rotation_x(lean) * Mat4::scale({span / w, 1, 1}));
            }
        }
        place(std::move(bays));
        place(std::move(posts));
    }
    void gate(Vec3 a, Vec3 b, PartId part, float height = 2.1f) {
        auto g = shop("Swing gate", part);
        CurveSet wire;
        wire.name = "Gate fabric";
        wire.material = fenceWire;
        wire.part = part;
        for (int leaf = 0; leaf < 2; leaf++) {
            Vec3 p = leaf ? (a + b) * .5f + normalize(b - a) * .03f : a, q = leaf ? b : (a + b) * .5f;
            for (Vec3 c : {p, q}) g.tube(c + Z * .08f, c + Z * height, .026f, zinc);
            for (float z : {.08f, height * .5f, height}) g.tube(p + Z * z, q + Z * z, .021f, zinc);
            g.tube(p + Z * .08f, q + Z * height, .012f, zinc);
            float w = length(q - p);
            Vec3 u = normalize(q - p);
            for (float c = .075f - height; c < w; c += .075f)
                for (bool rise : {false, true}) {
                    float x0 = std::max(0.f, c), x1 = std::min(w, c + height - .1f), z0 = x0 - c, z1 = x1 - c;
                    if (x1 <= x0) continue;
                    if (!rise) z0 = height - .1f - z0, z1 = height - .1f - z1;
                    wire.add_strand({p + u * x0 + Z * (z0 + .09f), p + u * x1 + Z * (z1 + .09f)}, {.0017f, .0017f});
                }
        }
        asset.curves.push_back(std::move(wire));
    }

    Prototype tuft(Seed key, PartId part) {
        // Bunchgrass greens up through late spring and cures from midsummer.
        float green = smoothstep(.06f, .3f, env.season) * (1 - .8f * smoothstep(.55f, .8f, env.season));
        green = saturate(green * (.62f + .8f * env.moisture)) * (1 - env.burn_severity);
        Prototype p;
        p.name = "Bunchgrass";
        p.curves.resize(2);
        for (int i = 0; i < 2; i++) {
            p.curves[i].part = part;
            p.curves[i].material = mat_id(i ? B::LiveGrass : B::DryGrass);
        }
        for (int i = 0; i < 64; i++) {
            Rng r(key.child("blade", i));
            Vec2 bend = r.disk();
            float height = r.range(.12f, .38f) * (1 - .6f * env.snow_load), width = r.range(.0016f, .0036f);
            Vec3 d{bend.x, bend.y, 0}, root = d * .07f - Z * .015f;
            Vec3 tip = root + height * (d * .75f + X * .12f + Z * (1 - .55f * dot(bend, bend)));
            bool live = r.chance(green);
            float tint = r.range(-.8f, .6f);
            p.curves[live].add_strand({root, lerp(root, tip, .4f) + Z * .05f, lerp(root, tip, .75f) + Z * .035f, tip},
                                      {width, width * .85f, width * .45f, .0002f}, tint);
        }
        return p;
    }

    // Graded aggregate with loose stone thinning past the edge and grass
    // reclaiming the margin. Occupied footprints stay swept.
    template <class Occupied>
    void yard(Vec3 center, Vec3 half, PartId stone, PartId grass, int stones, int tufts, Occupied occupied) {
        CutoutVolume pad;
        pad.center = center;
        pad.half_extents = half;
        pad.surface_material = mat_id(B::GravelRoad);
        pad.blend_width = 2.4f;
        asset.cutouts.push_back(pad);
        // Traffic and rain drag fines past the formed edge in uneven tongues.
        Mesh spill;
        spill.name = "Aggregate margin";
        spill.default_part = stone;
        spill.default_material = mat_id(B::GravelRoad);
        std::array<Vec3, 5> corner{Vec3{-1, -1, 0}, Vec3{1, -1, 0}, Vec3{1, 1, 0}, Vec3{-1, 1, 0}, Vec3{-1, -1, 0}};
        for (int e = 0; e < 4; e++) {
            Vec3 a = center + corner[e] * Vec3{half.x, half.y, 0}, b = center + corner[e + 1] * Vec3{half.x, half.y, 0};
            Vec3 u = normalize(b - a), out = cross(u, Z);
            int n = int(length(b - a) / .14f);
            uint32_t base = spill.positions.size();
            for (int i = 0; i <= n; i++) {
                Vec3 p = lerp(a, b, float(i) / n);
                float end = std::min(i, n - i) * .14f, reach = .26f + .5f * fbm(p * .7f, 3) + .16f * gradient_noise(p * 3.1f);
                reach = std::max(.02f, reach) * smoothstep(-.3f, .5f, end);
                for (Vec3 q : {p - out * .3f, p + out * (.55f * reach), p + out * reach}) {
                    spill.positions.push_back(q);
                    spill.uvs.push_back({q.x, q.y});
                }
                spill.positions[base + 3 * i].z = -.004f;
                spill.positions[base + 3 * i + 1].z = .016f;
                spill.positions[base + 3 * i + 2].z = -.03f;
                if (!i) continue;
                for (uint32_t k : {0u, 1u}) {
                    uint32_t q = base + 3 * (i - 1) + k, w = q + 3;
                    spill.indices.insert(spill.indices.end(), {q, q + 1, w + 1, q, w + 1, w});
                }
            }
        }
        geom_ops::compute_tangents(spill);
        geom_ops::ensure_attrs(spill);
        work.push_back(std::move(spill));
        std::array<InstanceGroup, 5> rocks, clumps;
        for (int i = 0; i < 5; i++) {
            RockOptions o;
            o.part = stone;
            o.subdivisions = 1;
            o.material = mat_id(i % 2 ? B::GravelRoad : B::SierraGranite);
            Prototype p;
            p.name = "Crushed stone";
            p.meshes.push_back(geom_ops::make_displaced_rock(seed.child("stone", i), Vec3(1), o));
            rocks[i] = repeated(std::move(p));
            clumps[i] = repeated(tuft(seed.child("tuft", i), grass));
        }
        for (int i = 0; i < stones; i++) {
            Rng r(seed.child("fines", i));
            float u = r.range(-1.f, 1.f), v = r.range(-1.f, 1.f);
            Vec3 p = center + Vec3{u * (half.x + .35f), v * (half.y + .35f), 0};
            float patch = gradient_noise(p * .9f) + .5f * gradient_noise(p * 3.7f);
            if (!r.chance(saturate(.55f + patch)) || occupied(p, .04f)) continue;
            float size = .009f + .038f * std::pow(r.uniform(), 3.f), yaw = r.uniform() * kTwoPi;
            float tone = r.range(.5f, 1.08f);
            int kind = r.range_int(0, 4);
            InstanceState st;
            st.tint_scale = Vec3(tone);
            rocks[kind].add(at(p + Z * size * .2f) * Mat4::rotation_z(yaw) *
                                Mat4::scale({size, .74f * size, .55f * size}), st);
        }
        for (int i = 0; i < tufts; i++) {
            Rng r(seed.child("margin", i));
            float t = r.range(0.f, 4.f), drift = std::abs(r.normal(0, .55f)), spill = r.range(-.14f, .1f);
            int edge = std::min(3, int(t));
            float s = 2 * (t - edge) - 1, out = drift + spill;
            Vec3 p = edge < 2 ? Vec3{(edge ? 1 : -1) * (half.x + out), s * half.y, 0}
                              : Vec3{s * half.x, (edge == 2 ? 1 : -1) * (half.y + out), 0};
            p += center;
            if (!r.chance(saturate(.55f + 1.3f * gradient_noise(p * .8f))) || occupied(p, .1f)) continue;
            float size = r.range(.4f, 1.1f), yaw = r.uniform() * kTwoPi, tone = r.range(.6f, 1.05f);
            int kind = r.range_int(0, 4);
            InstanceState st;
            st.tint_scale = Vec3(tone);
            clumps[kind].add(at(p) * Mat4::rotation_z(yaw) * Mat4::scale(size), st);
        }
        for (auto& g : rocks) place(std::move(g));
        for (auto& g : clumps) place(std::move(g));
        auto& hint = asset.terrain_hint;
        hint.ground_material = hint.accent_material = mat_id(B::MossLichen);
        hint.slope_deg = 1;
        hint.relief_amplitude = .3f;
        hint.patch_radius = std::max(half.x, half.y) * 3.2f;
        hint.accent_radius = std::max(half.x, half.y) * 1.3f;
        hint.grass_density = .8f;
    }

    // Bake exposure on the assembled structure, then let runoff and splash
    // age it: streaks follow plumb faces and grime climbs from grade.
    void seal() {
        for (auto& m : work)
            if (!m.empty()) asset.meshes.push_back(std::move(m));
        work.clear();
        AttrBakeOptions bake;
        bake.ao_samples = 16;
        bake.ao_radius = 1.8f;
        geom_ops::populate_surface_attrs(asset, bake);
        for (auto& m : asset.meshes)
            for (size_t i = 0; i < m.positions.size(); i++) {
                Vec3 p = m.positions[i], n = m.normals[i];
                auto& t = m.attrs[i];
                float plumb = 1 - std::abs(n.z), wick = smoothstep(.8f, 0, p.z);
                float wash = saturate(.45f + .9f * gradient_noise(p * Vec3{2.6f, 2.6f, .35f}));
                t.height_above_ground = p.z + .3f;
                t.drip_factor = saturate(t.drip_factor + .7f * wear * plumb * wash);
                t.wear = saturate(t.wear + wear * (.04f + .14f * wash + .16f * wick + .08f * old));
                // Broad chalking keeps coated plate from shading as one flat value.
                t.color_jitter = clampf(t.color_jitter + .16f * fbm(p * .7f, 3) + .06f * gradient_noise(p * 4), -1, 1);
                t.moisture = saturate(t.moisture + env.moisture * (.12f * wick + .08f * (1 - t.sky_exposure)));
            }
        asset.bounds = geom_ops::compute_asset_bounds(asset);
    }
};

struct WeatherRadar : Site {
    using Site::Site;
    float tall = clampf(params.get_float("tower_height", 18), 8, 30);
    float R = clampf(params.get_float("radome_diameter", 11.5f), 7, 15) * .5f;
    float foot = 4.1f, head = 3.35f; // Half spacing of the legs at grade and under the deck.
    float deckR = R + .95f, pier = .42f;
    int tiers = std::max(2, int(std::lround(tall / 4.5f)));

    PartId radome = asset.register_part("Geodesic radome", "radar.radome");
    PartId tower = asset.register_part("Tower columns and girts", "structure.tower");
    PartId lattice = asset.register_part("Diagonal bracing", "structure.lattice");
    PartId stair = asset.register_part("Caged stair", "structure.stair");
    PartId deck = asset.register_part("Octagonal gallery", "structure.deck");
    PartId rail = asset.register_part("Safety railing", "structure.railing");
    PartId rod = asset.register_part("Air terminals and beacon", "structure.lightning_protection");
    PartId hut = asset.register_part("Equipment shelter", "building.equipment_shelter");
    PartId power = asset.register_part("Standby generator", "power.generator");
    PartId cable = asset.register_part("Waveguide and conduit", "telecom.cable");
    PartId slab = asset.register_part("Piers and slabs", "structure.foundation");
    PartId barrier = asset.register_part("Security fence", "infrastructure.fence");
    PartId stone = asset.register_part("Gravel yard", "ground.gravel");
    PartId grass = asset.register_part("Margin grass", "vegetation.grass");

    MaterialId gel = finish("radome_gelcoat", Vec3{.69f, .7f, .685f} * (1 - .09f * old), .66f, .5f);
    MaterialId seam = finish("radome_flange_sealant", Vec3{.5f, .505f, .49f} * (1 - .15f * old), .49f, .62f);
    MaterialId brick = finish("shelter_precast", {.35f, .315f, .255f}, .37f, .88f, 0, D::StuccoTrowel, 60, .1f);
    MaterialId white = finish("roof_coating", {.56f, .56f, .53f}, .55f, .6f);
    MaterialId green = finish("generator_enamel", {.21f, .235f, .2f}, .27f, .45f);
    MaterialId bronze = finish("door_bronze", {.1f, .082f, .062f}, .14f, .42f);
    InstanceGroup fixings = bolts(tower, .02f);

    Vec3 leg(int i, float z) const {
        float half = lerpf(foot, head, saturate((z - pier) / (tall - pier)));
        return {(i == 0 || i == 3) ? half : -half, i < 2 ? half : -half, z};
    }
    float level(int t) const { return lerpf(pier + .25f, tall - .55f, float(t) / tiers); }
    void bolt(PartId part, Vec3 p, Vec3 n, float s = 1) {
        InstanceState st;
        st.part_override = part;
        fixings.add(facing(p, n) * Mat4::scale(s), st);
    }
    void flanged(const Shop& a, Vec3 p, Vec3 q, float w, float h, MaterialId mat) {
        auto s = a.along(p, q);
        float l = length(q - p);
        s.box({}, {l, .012f, h}, mat);
        for (float e : sides) s.box(Z * (e * (h * .5f - .008f)), {l, w, .016f}, mat);
    }

    // Two-frequency-squared icosahedral shell. Each molded panel bows very
    // slightly between raised bolting flanges, so the facets stay legible.
    void dome() {
        float cut = -.74f * R, centre = tall + .42f - cut;
        constexpr float g = 1.618033989f;
        std::vector<Vec3> v{{-1, g, 0}, {1, g, 0}, {-1, -g, 0}, {1, -g, 0}, {0, -1, g}, {0, 1, g},
                            {0, -1, -g}, {0, 1, -g}, {g, 0, -1}, {g, 0, 1}, {-g, 0, -1}, {-g, 0, 1}};
        std::vector<std::array<int, 3>> f{{0, 11, 5}, {0, 5, 1}, {0, 1, 7}, {0, 7, 10}, {0, 10, 11}, {1, 5, 9}, {5, 11, 4},
                                          {11, 10, 2}, {10, 7, 6}, {7, 1, 8}, {3, 9, 4}, {3, 4, 2}, {3, 2, 6}, {3, 6, 8},
                                          {3, 8, 9}, {4, 9, 5}, {2, 4, 11}, {6, 2, 10}, {8, 6, 7}, {9, 8, 1}};
        Mat4 spin = Mat4::rotation_z(.41f) * Mat4::rotation_x(.5536f);
        for (Vec3& p : v) p = spin.transform_vector(normalize(p));
        constexpr int freq = 4;
        std::vector<std::array<Vec3, 3>> panels;
        for (auto t : f) {
            auto node = [&](int i, int j) {
                Vec3 p = (v[t[0]] * float(freq - i - j) + v[t[1]] * float(i) + v[t[2]] * float(j)) / float(freq);
                return normalize(p) * R;
            };
            for (int i = 0; i < freq; i++)
                for (int j = 0; i + j < freq; j++) {
                    panels.push_back({node(i, j), node(i + 1, j), node(i, j + 1)});
                    if (i + j + 2 <= freq) panels.push_back({node(i + 1, j), node(i + 1, j + 1), node(i, j + 1)});
                }
        }
        auto a = shop("Radome", radome, at(Z * centre));
        int serial = 0;
        for (auto tri : panels) {
            Rng r(seed.child("panel", serial++));
            float tint = r.normal(0, .11f);
            if (r.chance(.035f * old)) tint = .5f;
            Vec3 mid = (tri[0] + tri[1] + tri[2]) / 3;
            if (mid.z < cut - .35f * R * .3f) continue;
            for (Vec3& p : tri)
                if (p.z < cut) {
                    float s = std::sqrt(R * R - cut * cut) / std::max(.01f, length(Vec2{p.x, p.y}));
                    p = {p.x * s, p.y * s, cut};
                }
            Vec3 n = cross(tri[1] - tri[0], tri[2] - tri[0]);
            if (length(n) < .02f) continue;
            n = normalize(n);
            mid = (tri[0] + tri[1] + tri[2]) / 3;
            constexpr int m = 4;
            Mesh skin;
            skin.default_material = gel;
            skin.default_part = radome;
            auto point = [&](int i, int j) {
                float x = float(i) / m, y = float(j) / m, w = 1 - x - y;
                return tri[0] * w + tri[1] * x + tri[2] * y + n * (.028f * 27 * w * x * y);
            };
            std::array<std::array<uint32_t, m + 1>, m + 1> id{};
            for (int i = 0; i <= m; i++)
                for (int j = 0; i + j <= m; j++) {
                    id[i][j] = skin.positions.size();
                    skin.positions.push_back(point(i, j));
                    skin.uvs.push_back({float(i) / m, float(j) / m});
                }
            for (int i = 0; i < m; i++)
                for (int j = 0; i + j < m; j++) {
                    skin.indices.insert(skin.indices.end(), {id[i][j], id[i + 1][j], id[i][j + 1]});
                    if (i + j + 2 <= m)
                        skin.indices.insert(skin.indices.end(), {id[i + 1][j], id[i + 1][j + 1], id[i][j + 1]});
                }
            geom_ops::compute_tangents(skin);
            a.add(skin, tint);
            for (int i = 0; i < 3; i++) {
                Vec3 p = tri[i], q = tri[(i + 1) % 3];
                // Edges belong to two panels. Draw the shared flange once.
                bool first = p.x + 1.7f * p.y + 2.3f * p.z < q.x + 1.7f * q.y + 2.3f * q.z;
                bool base = p.z < cut + .01f && q.z < cut + .01f;
                if (!first || base || length(q - p) < .05f) continue;
                Vec3 u = normalize(q - p), up = normalize(p + q), side = cross(up, u);
                a.local(Mat4::from_basis(u, side, up, (p + q) * .5f + up * .008f))
                    .box({}, {length(q - p), .062f, .03f}, seam, .006f);
            }
            if (mid.z > cut + .1f)
                for (Vec3 p : tri) a.local(facing(p, p)).drum(-.01f, .026f, .075f, .06f, seam, 12);
        }
        float br = std::sqrt(R * R - cut * cut);
        a.drum(cut - .34f, cut + .02f, br + .05f, br + .05f, zinc, 80);
        a.drum(cut - .36f, cut - .28f, br + .16f, br + .16f, zinc, 80);
        a.drum(cut, cut + .05f, br + .1f, br + .06f, seam, 80);
        for (int i = 0; i < 40; i++) bolt(radome, radial(kTwoPi * i / 40) * (br + .11f) + Z * (centre + cut - .28f), Z);
        // The access hatch sits low on the shell facing the stair head.
        auto door = a.local(Mat4::rotation_z(-.55f) * at({br + .1f, 0, cut + .82f}) * Mat4::rotation_y(-.32f));
        door.box({}, {.16f, .92f, 1.5f}, seam, .03f);
        door.box({.08f, 0, 0}, {.03f, .78f, 1.34f}, gel, .01f);
        door.tube({.12f, .28f, -.1f}, {.12f, .28f, .1f}, .013f, zinc);

        auto l = shop("Lightning protection", rod, at(Z * centre));
        l.drum(R - .03f, R + .06f, .22f, .17f, zinc, 24);
        l.drum(R + .06f, R + .42f, .03f, .03f, zinc, 12);
        l.box({0, 0, R + .44f}, {.34f, .16f, .04f}, zinc, .008f);
        for (float s : sides) {
            l.drum(R + .46f, R + .5f, .001f, .001f, zinc, 3);
            l.local(at({s * .1f, 0, 0})).drum(R + .46f, R + .66f, .062f, .045f, red, 16);
        }
        l.tube({0, 0, R + .42f}, {0, 0, R + 1.65f}, .011f, bright);
        // Bonded down conductors follow panel flanges to the base ring.
        CurveSet strap;
        strap.name = "Down conductors";
        strap.type = CurveSet::CurveType::RoundBSpline;
        strap.material = bright;
        strap.part = rod;
        for (int i = 0; i < 4; i++) {
            std::vector<Vec3> path;
            float turn = .3f + kHalfPi * i;
            for (int j = 0; j <= 24; j++) {
                float z = kHalfPi - (kHalfPi + std::asin(.74f)) * j / 24;
                path.push_back(Z * centre + (radial(turn) * std::cos(z) + Z * std::sin(z)) * (R + .035f));
            }
            strap.add_strand(path, std::vector<float>(path.size(), .008f));
        }
        asset.curves.push_back(std::move(strap));
    }

    void frame() {
        auto a = shop("Tower frame", tower), b = shop("Tower bracing", lattice);
        for (int i = 0; i < 4; i++) {
            Vec3 p = leg(i, pier);
            auto f = a.as(slab).local(at({p.x, p.y, 0}));
            f.loft(ngon(4, 1.05f, -.9f, kPi / 4), ngon(4, 1.05f, pier - .11f, kPi / 4), footing, false);
            f.loft(ngon(4, 1.05f, pier - .11f, kPi / 4), ngon(4, .99f, pier - .06f, kPi / 4), footing);
            f.box({0, 0, pier - .04f}, {.7f, .7f, .05f}, mat_id(B::WeatheredConcrete), .01f);
            f.box({0, 0, pier}, {.62f, .62f, .045f}, zinc, .004f);
            for (float x : sides)
                for (float y : sides) {
                    bolt(tower, {p.x + x * .23f, p.y + y * .23f, pier + .022f}, Z, 1.6f);
                    a.beam({p.x + x * .2f, p.y, pier + .11f}, {p.x + x * .3f, p.y, pier + .02f}, .02f, .16f, zinc);
                }
            Vec3 top = leg(i, tall - .3f);
            flanged(a, p, top, .3f, .3f, zinc);
            // Bolted column splices.
            for (int t = 1; t < tiers; t++) {
                Vec3 c = leg(i, level(t) + .75f);
                a.box(c, {.33f, .036f, .62f}, bright, .003f);
                for (float x : {-.1f, .1f})
                    for (float z : {-.21f, -.07f, .07f, .21f})
                        for (float s : sides) bolt(tower, c + Vec3{x, s * .02f, z}, Y * s, .8f);
            }
        }
        for (int t = 0; t <= tiers; t++) {
            float z = level(t);
            for (int i = 0; i < 4; i++) {
                int j = (i + 1) % 4;
                Vec3 p = leg(i, z), q = leg(j, z), in = normalize(cross(Z, q - p));
                if (t) flanged(a, p, q, .16f, .22f, zinc);
                if (t == tiers) continue;
                float z1 = level(t + 1);
                Vec3 mid = (leg(i, z1) + leg(j, z1)) * .5f;
                // Inverted chevrons leave a clear landing under each girt.
                for (int s : {i, j}) {
                    Vec3 lo = leg(s, z + (t ? .1f : -.02f)), hi = mid - Z * .12f;
                    b.along(lo, hi).box({}, {length(hi - lo), .1f, .1f}, zinc, .008f);
                    Vec3 sub = lerp(lo, hi, .5f), post = leg(s, sub.z);
                    b.beam(sub, post, .055f, .055f, zinc);
                    b.beam(sub, leg(s, lerpf(z, z1, .97f)), .055f, .055f, zinc);
                    Vec3 u = normalize(hi - lo), side = normalize(cross(u, in));
                    b.local(Mat4::from_basis(u, side, normalize(cross(u, side)), lo + u * .36f)).box({}, {.5f, .3f, .014f}, bright, .002f);
                    for (float h : {.2f, .32f, .44f})
                        for (float e : sides) bolt(lattice, lo + u * h + in * (e * .056f), in * e, .7f);
                }
                Vec3 u = normalize(leg(j, z1) - leg(i, z1));
                b.along(mid - u * .3f - Z * .12f, mid + u * .3f - Z * .12f).box({}, {.72f, .016f, .34f}, bright, .002f);
            }
            if (t && t < tiers)
                for (int i = 0; i < 2; i++) b.tube(leg(i, z), leg(i + 2, z), .032f, zinc);
        }
    }

    // Switchback flights climb inside the frame, wrapped in expanded-metal.
    void stairs() {
        auto a = shop("Stair", stair), r = shop("Stair rails", rail);
        float w = .82f, run = 1.72f, bottom = .16f, top = tall - .12f, y0 = -.12f;
        int flights = std::max(2, 2 * int(std::lround((top - bottom) / 4.4f)));
        float rise = (top - bottom) / flights;
        int steps = int(std::lround(rise / .205f));
        for (int i = 0; i < flights; i++) {
            float s = i % 2 ? -1.f : 1.f, z0 = bottom + rise * i, y = y0 - s * (w * .5f + .06f);
            Vec3 p{-s * run, y, z0}, q{s * run, y, z0 + rise};
            for (float e : sides) {
                Vec3 o = Y * (e * w * .5f);
                a.beam(p + o - Z * .07f, q + o - Z * .07f, .014f, .24f, zinc);
                for (float h : {.52f, 1.02f}) r.tube(p + o + Z * h, q + o + Z * h, .02f, yellow);
                for (int j = 0; j <= 4; j++) {
                    Vec3 c = lerp(p, q, j / 4.f) + o;
                    r.tube(c, c + Z * 1.02f, .018f, yellow, 6);
                }
            }
            for (int j = 0; j < steps; j++) {
                Vec3 c = lerp(p, q, (j + .5f) / steps);
                a.box(c, {.27f, w - .02f, .032f}, zinc);
                a.box(c + Vec3{s * -.13f, 0, .004f}, {.025f, w - .02f, .036f}, yellow);
            }
            // Landings bear on brackets from the frame girts.
            float lx = s * (run + .52f);
            a.box({lx, y0, z0 + rise}, {1.04f, 2 * w + .14f, .045f}, zinc);
            for (float e : sides) a.beam({lx + e * .5f, y0 - w - .07f, z0 + rise - .07f}, {lx + e * .5f, y0 + w + .07f, z0 + rise - .07f}, .06f, .12f, zinc);
            Vec3 b0{lx + s * .52f, y0 - w - .07f, z0 + rise}, b1 = b0 + Y * (2 * w + .14f);
            for (float h : {.52f, 1.02f}) r.tube(b0 + Z * h, b1 + Z * h, .02f, yellow);
            r.beam(b0 + Z * .08f, b1 + Z * .08f, .006f, .1f, yellow);
            for (float t : {0.f, .5f, 1.f}) r.tube(lerp(b0, b1, t), lerp(b0, b1, t) + Z * 1.02f, .018f, yellow, 6);
            float edge = lerpf(foot, head, (z0 + rise) / tall);
            a.beam({lx, y0, z0 + rise - .12f}, {s * edge, y0, z0 + rise - .12f}, .07f, .1f, zinc);
        }
        // Continuous cage uprights carry the woven guard panels.
        float cx = run + 1.07f, cy = w + .13f;
        Prototype p;
        p.name = "Woven guard";
        auto& wire = p.curves.emplace_back();
        wire.material = fenceWire;
        wire.part = stair;
        for (int i = 0; i <= 14; i++) wire.add_strand({{i / 14.f, 0, 0}, {i / 14.f, 0, 1}}, {.0022f, .0022f});
        for (int i = 0; i <= 18; i++) wire.add_strand({{0, 0, i / 18.f}, {1, 0, i / 18.f}}, {.0022f, .0022f});
        auto guard = repeated(std::move(p));
        for (float s : sides) {
            for (int i = 0; i <= 4; i++) {
                float x = lerpf(-cx, cx, i / 4.f);
                a.tube({x, y0 + s * cy, .14f}, {x, y0 + s * cy, top}, .024f, zinc);
            }
            for (float z = 1.2f; z < top; z += 1.2f) {
                a.tube({-cx, y0 + s * cy, z}, {cx, y0 + s * cy, z}, .016f, zinc, 6);
                a.tube({s * cx, y0 - cy, z}, {s * cx, y0 + cy, z}, .016f, zinc, 6);
            }
            for (float z = 2.4f; z + 1.2f < top + .1f; z += 1.2f) {
                for (int i = 0; i < 4; i++)
                    guard.add(at({lerpf(-cx, cx, i / 4.f), y0 + s * cy, z}) * Mat4::scale({cx * .5f, 1, 1.2f}));
                guard.add(at({s * cx, y0 - cy, z}) * Mat4::rotation_z(kHalfPi) * Mat4::scale({2 * cy, 1, 1.2f}));
            }
        }
        place(std::move(guard));
        a.as(slab).box({0, y0, -.1f}, {2 * cx + .6f, 2 * cy + .5f, .5f}, footing, .03f);
    }

    void gallery() {
        auto a = shop("Gallery", deck), r = shop("Gallery rails", rail);
        float phase = kPi / 8, z = tall;
        auto outer = ngon(8, deckR, z, phase), inner = ngon(8, R * .62f, z, phase);
        // Ring beams, radial outriggers and knee braces back to the columns.
        for (int i = 0; i < 8; i++) {
            int j = (i + 1) % 8;
            flanged(a, outer[i] - Z * .19f, outer[j] - Z * .19f, .14f, .26f, zinc);
            flanged(a, inner[i] - Z * .19f, inner[j] - Z * .19f, .14f, .26f, zinc);
            flanged(a, Z * (z - .2f), outer[i] - Z * .2f, .15f, .26f, zinc);
            Vec3 m = (outer[i] + outer[j]) * .5f;
            flanged(a, Z * (z - .2f), m - Z * .2f, .12f, .24f, zinc);
            // Bearing-bar grating laid parallel to each ring beam.
            for (int k = 0; k < 68; k++) {
                float t = (k + .5f) / 68;
                Vec3 p = lerp(inner[i], outer[i], t), q = lerp(inner[j], outer[j], t);
                a.beam(p, q, .007f, .036f, zinc);
            }
            for (int k = 1; k < 5; k++) a.beam(lerp(inner[i], inner[j], k / 5.f), lerp(outer[i], outer[j], k / 5.f), .02f, .03f, zinc);
            int n = 4;
            for (int k = 0; k < n; k++) {
                Vec3 p = lerp(outer[i], outer[j], float(k) / n);
                r.tube(p - Z * .1f, p + Z * 1.1f, .024f, yellow);
            }
            for (float h : {.4f, .75f, 1.1f}) r.tube(outer[i] + Z * h, outer[j] + Z * h, .021f, yellow);
            r.beam(outer[i] + Z * .07f, outer[j] + Z * .07f, .006f, .12f, yellow);
        }
        a.drum(z - .02f, z + .03f, R * .68f, R * .68f, zinc, 48);
        for (int i = 0; i < 4; i++) {
            Vec3 c = leg(i, tall - 1.9f), d = normalize(Vec3{c.x, c.y, 0});
            for (float s : sides) {
                Vec3 o = radial(std::atan2(d.y, d.x) + s * .42f) * (deckR * .9f) + Z * (z - .33f);
                a.beam(c, o, .09f, .09f, zinc, .006f);
            }
        }
        for (int i = 0; i < 4; i++) {
            Vec3 p = outer[2 * i];
            auto l = shop("Gallery light", rod, at(p + Z * 1.1f));
            l.drum(0, .12f, .022f, .022f, zinc, 10);
            l.drum(.12f, .3f, .062f, .045f, red, 16);
        }
    }

    Vec3 hutAt{-.3f, -7.6f, 0}, gen{5.35f, -7.5f, 0};
    void compound() {
        auto a = shop("Equipment shelter", hut, at(hutAt));
        Vec3 s{6.1f, 3.3f, 2.9f};
        a.as(slab).box({0, 0, -.2f}, {s.x + .7f, s.y + .7f, .72f}, footing, .03f);
        a.box({0, 0, .16f + s.z / 2}, s, brick, .03f);
        // Precast lid with drip edge, shallow crown and lifting pockets.
        a.box({0, 0, .16f + s.z + .06f}, {s.x + .24f, s.y + .24f, .15f}, white, .025f);
        a.box({0, 0, .16f + s.z + .145f}, {s.x - .3f, s.y - .3f, .04f}, white, .015f);
        for (float x : sides)
            for (float y : sides) a.drum(0, .01f, .01f, .01f, zinc, 3), a.box({x * 2.5f, y * 1.2f, .16f + s.z + .19f}, {.16f, .16f, .06f}, zinc, .01f);
        for (float x : {-2.f, 0.f, 2.f})
            for (float y : sides) a.box({x, y * (s.y / 2 + .002f), 1.6f}, {.022f, .01f, s.z}, dark);
        for (float x : {-1.15f, 1.75f}) {
            auto d = a.local(at({x, s.y / 2, 0}));
            d.box({0, .02f, 1.27f}, {1.06f, .06f, 2.2f}, bronze, .01f);
            d.box({0, .05f, 1.25f}, {.94f, .04f, 2.08f}, bronze, .006f);
            d.tube({.36f, .11f, 1.12f}, {.36f, .11f, 1.32f}, .013f, zinc);
            d.box({0, .36f, 2.52f}, {1.3f, .72f, .05f}, zinc, .008f);
            d.box({0, .06f, 2.7f}, {.2f, .1f, .14f}, dark, .01f);
            d.as(slab).box({0, .82f, .05f}, {1.4f, 1.0f, .22f}, footing, .02f);
        }
        for (int i = 0; i < 2; i++) {
            auto ac = a.local(at({-(s.x / 2 + .36f), i ? .72f : -.72f, 1.5f}) * Mat4::rotation_z(kHalfPi));
            ac.box({}, {.98f, .7f, 1.85f}, white, .025f);
            ac.local(at({0, .35f, .42f}) * Mat4::rotation_x(-kHalfPi)).drum(0, .015f, .33f, .33f, dark, 28);
            for (int k = 0; k < 12; k++) ac.box({0, .36f, -.78f + .06f * k}, {.84f, .02f, .028f}, zinc);
        }
        auto g = shop("Generator", power, at(gen));
        g.as(slab).box({0, 0, -.1f}, {1.9f, 3.9f, .54f}, footing, .03f);
        g.box({0, 0, .42f}, {1.24f, 3.2f, .5f}, dark, .02f);       // Sub-base tank
        g.box({0, 0, 1.42f}, {1.18f, 3.1f, 1.5f}, green, .05f);
        for (float e : sides) {
            for (int k = 0; k < 14; k++) g.box({e * .595f, .95f, .85f + .08f * k}, {.03f, .82f, .032f}, dark);
            for (float y : {-.95f, -.05f}) {
                g.box({e * .597f, y, 1.42f}, {.02f, .84f, 1.3f}, green, .008f);
                g.box({e * .612f, y + .32f, 1.42f}, {.03f, .05f, .15f}, dark, .005f);
            }
        }
        g.box({0, 1.16f, 2.2f}, {.95f, .6f, .06f}, dark, .01f);
        g.local(at({0, -.7f, 2.17f})).drum(0, .1f, .2f, .2f, zinc, 24);
        g.tube({0, -.7f, 2.25f}, {0, -.7f, 2.75f}, .06f, mat_id(B::RustedSteel), 16);
        g.box({0, -.7f, 2.79f}, {.17f, .17f, .012f}, mat_id(B::RustedSteel));

        // Waveguide ladder from the shelter up the south-west column.
        auto t = shop("Cable ladder", cable);
        Vec3 p = hutAt + Vec3{-1.9f, s.y / 2, 2.75f}, q{-1.9f, -foot + .15f, 2.75f}, top{-1.9f, -head + .35f, tall - .3f};
        for (float e : sides) {
            t.beam(p + X * (e * .24f), q + X * (e * .24f), .04f, .1f, zinc);
            t.beam(q + X * (e * .24f), top + X * (e * .24f), .1f, .04f, zinc);
        }
        for (float d = 0; d < length(top - q); d += .4f) {
            Vec3 c = lerp(q, top, d / length(top - q));
            t.beam(c - X * .24f, c + X * .24f, .03f, .03f, zinc);
        }
        for (int i = 0; i < 6; i++) {
            Vec3 o = X * (.075f * (i - 2.5f));
            t.tube(p + o + Z * .05f, q + o + Z * .05f, .02f + .006f * (i % 2), dark);
            t.tube(q + o + Vec3{0, -.05f, 0}, top + o + Vec3{0, -.05f, 0}, .02f + .006f * (i % 2), dark);
        }
    }

    void build() {
        dome();
        frame();
        stairs();
        gallery();
        compound();
        Vec3 centre{.9f, -2.35f, 0}, half{7.4f, 8.6f, 2};
        float l = centre.x - half.x + .4f, r = centre.x + half.x - .4f, b = centre.y - half.y + .4f, t = centre.y + half.y - .4f;
        if (params.get_float("fence", 1) > .5f) {
            fence({{2.2f, t, 0}, {r, t, 0}, {r, b, 0}, {l, b, 0}, {l, t, 0}, {-2.2f, t, 0}}, barrier);
            gate({-2.2f, t, 0}, {2.2f, t, 0}, barrier);
        }
        place(std::move(fixings));
        yard(centre, half, stone, grass, 6500, 320, [&](Vec3 p, float m) {
            for (int i = 0; i < 4; i++) {
                Vec3 q = leg(i, pier);
                if (std::max(std::abs(p.x - q.x), std::abs(p.y - q.y)) < .78f + m) return true;
            }
            return (std::abs(p.x - hutAt.x) < 3.45f + m && std::abs(p.y - hutAt.y) < 2.05f + m) ||
                   (std::abs(p.x - gen.x) < 1 + m && std::abs(p.y - gen.y) < 2 + m) ||
                   (std::abs(p.x) < 3.2f + m && std::abs(p.y + .1f) < 1.3f + m);
        });
        CutoutVolume drive;
        drive.center = {0, t + 24, 0};
        drive.half_extents = {1.9f, 24.2f, 2};
        drive.surface_material = mat_id(B::GravelRoad);
        asset.cutouts.push_back(drive);
        asset.terrain_hint.preferred_target_z = tall * .82f;
        asset.terrain_hint.preferred_camera_dist = tall * 2;
        seal();
        asset.estimated_mass_kg = 31000 * tall / 18 + 5200 * R * R / 33 + 34000 + 4 * 6200;
    }
};

bool generate(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out = {};
    out.asset_name = "doppler_weather_radar_dome";
    out.category = "structure.monitoring";
    WeatherRadar station{out, seed, env, params};
    station.build();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("doppler_weather_radar_dome", "structure.monitoring",
                    "S-band Doppler weather radar with a geodesic radome on a braced steel tower",
                    generate)
