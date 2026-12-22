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

struct ArrayRadar : Site {
    using Site::Site;
    float k = clampf(params.get_float("scale", 1), .6f, 2.2f);
    float H = 13.4f * k, cant = deg_to_rad(clampf(params.get_float("cant", 20), 20, 26));
    float Ra = clampf(params.get_float("array_diameter", 8.6f), 5, 8.7f) * .5f * k;
    float mid = 6.45f * k; // Height of each array centre.

    PartId wall = asset.register_part("Insulated wall panels", "building.wall");
    PartId base = asset.register_part("Concrete plinth and pads", "building.foundation");
    PartId trim = asset.register_part("Flashings and joints", "building.framing");
    PartId roof = asset.register_part("Membrane roof", "building.roof");
    PartId array = asset.register_part("Array face backplane", "radar.array_face");
    PartId element = asset.register_part("T/R element modules", "radar.antenna_element");
    PartId frame = asset.register_part("Array perimeter frame", "radar.array_frame");
    PartId hvac = asset.register_part("Chiller bank", "building.hvac");
    PartId pipe = asset.register_part("Chilled water piping", "building.piping");
    PartId mast = asset.register_part("Communications mast", "telecom.mast");
    PartId door = asset.register_part("Doors and louvers", "building.door");
    PartId access = asset.register_part("Ladders and railings", "structure.access");
    PartId pad = asset.register_part("Security apron", "ground.pavement");
    PartId barrier = asset.register_part("Perimeter fence", "infrastructure.fence");
    PartId light = asset.register_part("Area lighting", "infrastructure.lighting");
    PartId stone = asset.register_part("Gravel strip", "ground.gravel");
    PartId grass = asset.register_part("Margin grass", "vegetation.grass");

    MaterialId cladding = finish("wall_panel_enamel", Vec3{.47f, .455f, .405f} * (1 - .1f * old), .5f, .5f);
    MaterialId faceSkin = finish("array_face_enamel", Vec3{.53f, .525f, .49f} * (1 - .1f * old), .54f, .52f);
    MaterialId joint = finish("panel_reveal", {.085f, .083f, .076f}, .1f, .7f);
    MaterialId flash = finish("flashing_bronze", {.2f, .185f, .155f}, .22f, .45f);
    MaterialId backplane = finish("array_backplane", {.085f, .092f, .094f}, .1f, .55f);
    MaterialId radome = finish("element_radome", Vec3{.42f, .425f, .4f} * (1 - .1f * old), .46f, .42f);
    MaterialId dipole = finish("element_dipole", {.5f, .5f, .49f}, .42f, .35f, .85f);
    MaterialId membrane = finish("roof_membrane_grey", {.36f, .36f, .345f}, .36f, .75f, 0, D::LimeMortar, 6, .02f);
    MaterialId unit = finish("chiller_enamel", {.4f, .41f, .4f}, .42f, .45f);
    MaterialId insulation = finish("pipe_jacket", {.5f, .51f, .515f}, .44f, .35f, .8f);
    MaterialId cast = finish("fair_faced_concrete", Vec3{.27f, .258f, .228f} * (1 - .12f * old), .285f, .84f, 0,
                             D::LimeMortar, 34, .1f);
    MaterialId white = finish("mast_white", {.6f, .6f, .58f}, .58f, .45f);
    MaterialId signal = finish("aviation_orange", {.52f, .095f, .018f}, .5f, .45f);
    MaterialId pavement = finish("jointed_apron", Vec3{.235f, .222f, .192f} * (1 - .15f * wear), .25f, .82f, 0,
                                 D::AsphaltPaving, 24, .15f);
    InstanceGroup fixings = bolts(frame, .024f);

    // Each wall is a half space n.p <= d - z tan(lean). Neighbouring planes
    // meet on straight arrises, so every elevation stays a planar trapezoid.
    struct Plane {
        float heading, d, lean;
        Vec3 n() const { return radial(heading); }
        float at(float z) const { return d - z * std::tan(lean); }
    };
    std::array<Plane, 6> planes{{{deg_to_rad(30), 5.85f * k, cant}, {deg_to_rad(90), 9.35f * k, deg_to_rad(32.5f)},
                                 {deg_to_rad(150), 5.85f * k, cant}, {deg_to_rad(210), 8.75f * k, deg_to_rad(16.2f)},
                                 {deg_to_rad(270), 4.55f * k, 0.f}, {deg_to_rad(330), 8.75f * k, deg_to_rad(16.2f)}}};
    Vec3 corner(int i, float z) const {
        auto &a = planes[i], &b = planes[(i + 1) % 6];
        Vec3 u = a.n(), v = b.n();
        float p = a.at(z), q = b.at(z), det = u.x * v.y - u.y * v.x;
        return {(p * v.y - q * u.y) / det, (u.x * q - v.x * p) / det, z};
    }
    std::vector<Vec3> section(float z, float out = 0) const {
        ArrayRadar const& s = *this;
        std::vector<Vec3> r;
        for (int i = 0; i < 6; i++) {
            // Offset both planes meeting at this arris.
            auto &a = s.planes[i], &b = s.planes[(i + 1) % 6];
            Vec3 u = a.n(), v = b.n();
            float p = a.at(z) + out, q = b.at(z) + out, det = u.x * v.y - u.y * v.x;
            r.push_back({(p * v.y - q * u.y) / det, (u.x * q - v.x * p) / det, z});
        }
        return r;
    }
    Mat4 wallFrame(int i, float z) const {
        Vec3 a = corner((i + 5) % 6, z), b = corner(i, z), u = normalize(b - a);
        Vec3 up = normalize(corner(i, z + 1) + corner((i + 5) % 6, z + 1) - a - b);
        up = normalize(up - u * dot(up, u));
        return Mat4::from_basis(u, up, cross(u, up), (a + b) * .5f);
    }
    // Array axes: X along the wall, Y up the slope, Z the broadside normal.
    // Array axes: X along the wall, Y up the slope, Z broadside. The nose rakes
    // fastest, so centre on the wall at the octagon's upper shoulders.
    Mat4 arrayFrame(int i) const {
        Mat4 m = wallFrame(i, mid), s = wallFrame(i, mid + .36f * Ra);
        return m * at({m.inverse_affine().transform_point(s.transform_point({})).x, 0, 0});
    }
    void bolt(PartId part, const Mat4& xf, Vec3 p, Vec3 n, float s = 1) {
        InstanceState st;
        st.part_override = part;
        fixings.add(xf * facing(p, n) * Mat4::scale(s), st);
    }

    void envelope() {
        auto b = shop("Plinth", base);
        float sill = 1.15f * k;
        b.loft(section(-.9f, .34f), section(.1f, .34f), footing);
        b.loft(section(.1f, .1f), section(sill - .06f, .1f), cast, false);
        b.loft(section(sill - .06f, .1f), section(sill, .02f), cast, false);
        auto a = shop("Wall panels", wall), t = shop("Joints", trim);
        t.loft(section(sill, -.03f), section(H, -.03f), joint);
        for (int i = 0; i < 6; i++) {
            bool radar = i == 0 || i == 2;
            float dz = radar ? 2.05f * k : 1.02f * k, wide = radar ? 2.05f * k : 3.05f * k;
            int rows = int(std::ceil((H - sill) / dz));
            for (int j = 0; j < rows; j++) {
                float z0 = sill + (H - sill) * j / rows, z1 = sill + (H - sill) * (j + 1) / rows;
                Vec3 p0 = corner((i + 5) % 6, z0), q0 = corner(i, z0), p1 = corner((i + 5) % 6, z1), q1 = corner(i, z1);
                Vec3 u = normalize(q0 - p0), c = (corner((i + 5) % 6, 0) + corner(i, 0)) * .5f;
                float a0 = dot(p0 - c, u), b0 = dot(q0 - c, u), a1 = dot(p1 - c, u), b1 = dot(q1 - c, u);
                Vec3 up = normalize((p1 + q1) - (p0 + q0)), n = normalize(cross(u, up));
                // Module lines stay plumb from course to course, clipped at the raking arrises.
                for (int m = int(std::floor(std::min(a0, a1) / wide)); m * wide < std::max(b0, b1); m++) {
                    Rng r(seed.child("panel", i).child(j).child(m + 50));
                    float tint = r.range(-.12f, .12f), g = .009f;
                    float l = m * wide + g, h = (m + 1) * wide - g;
                    float l0 = std::max(l, a0 + g), l1 = std::max(l, a1 + g), h0 = std::min(h, b0 - g), h1 = std::min(h, b1 - g);
                    if (h0 - l0 < .04f && h1 - l1 < .04f) continue;
                    h0 = std::max(h0, l0 + .001f);
                    h1 = std::max(h1, l1 + .001f);
                    Vec3 o0 = p0 - u * a0 + up * g, o1 = p1 - u * a1 - up * g;
                    std::vector<Vec3> q{o0 + u * l0, o0 + u * h0, o1 + u * h1, o1 + u * l1}, back = q;
                    for (auto& v : back) v = v - n * .035f;
                    MaterialId mat = radar ? faceSkin : cladding;
                    a.polygon(q, mat, tint);
                    for (int e = 0; e < 4; e++) a.polygon({back[e], back[(e + 1) % 4], q[(e + 1) % 4], q[e]}, joint);
                    if (!radar && i != 1) {
                        // Shallow roll-formed ribs run along the panel length.
                        for (int s = 1; s < 5; s++) {
                            float f = s / 5.f, x0 = lerpf(l0, l1, f) + .02f, x1 = lerpf(h0, h1, f) - .02f;
                            if (x1 - x0 < .1f) continue;
                            Vec3 v = lerp(o0, o1, f);
                            a.local(Mat4::from_basis(u, up, n, v + u * ((x0 + x1) * .5f) + n * .004f)).box({}, {x1 - x0, .035f, .016f}, mat, .005f, tint);
                        }
                    }
                }
            }
            // Corner arris covers.
            t.beam(corner(i, sill), corner(i, H), .13f, .13f, flash, .02f);
        }
        auto r = shop("Roof", roof);
        r.loft(section(H - .05f, .06f), section(H + .62f, .06f), flash, false);
        auto in = section(H + .62f, -.24f), out = section(H + .62f, .06f), floor = section(H + .16f, -.24f);
        for (int i = 0; i < 6; i++) {
            int j = (i + 1) % 6;
            r.polygon({out[i], out[j], in[j], in[i]}, flash);
            r.polygon({in[i], in[j], floor[j], floor[i]}, membrane);
        }
        r.polygon(floor, membrane);
        for (float y = -4 * k; y < 1.2f * k; y += 1.35f) {
            float half = 0;
            for (int i = 0; i < 6; i++) {
                Vec3 p = floor[i], q = floor[(i + 1) % 6];
                if ((p.y - y) * (q.y - y) < 0) half = std::max(half, std::abs(lerpf(p.x, q.x, (y - p.y) / (q.y - p.y))));
            }
            if (half > .4f) r.box({0, y, H + .165f}, {2 * half - .05f, .1f, .01f}, unit, .003f);
        }
        auto v = shop("Roof units", hvac);
        for (float s : sides) {
            Vec3 c{s * 1.55f * k, -3.1f * k, H + .16f};
            v.box(c + Z * .55f, {1.25f, 1.6f, .85f}, unit, .03f);
            v.local(at(c)).drum(.97f, 1.06f, .42f, .42f, dark, 32);
            for (int i = 0; i < 4; i++) v.local(at(c + Z * 1.065f) * Mat4::rotation_z(kPi * i / 4)).box({}, {.8f, .014f, .012f}, zinc);
            for (float e : sides) v.box(c + Vec3{e * .5f, 0, .07f}, {.1f, 1.5f, .14f}, dark);
            for (int i = 0; i < 10; i++) v.box(c + Vec3{s * .63f, -.6f + .133f * i, .55f}, {.02f, .05f, .65f}, zinc);
        }
        v.box({0, -.9f * k, H + .4f}, {.95f, .95f, .5f}, unit, .03f);
        v.box({0, -.9f * k, H + .68f}, {1.05f, 1.05f, .06f}, zinc, .02f);
    }

    // A closed octagon of cross-dipole pucks on a triangular lattice, broken
    // into square subarray tiles by the service seams.
    void arrays() {
        Prototype p;
        auto e = prototype(p, "T/R element", element);
        float r = .146f * k;
        e.drum(-.01f, .022f, r, r, radome, 24);
        e.drum(.022f, .034f, r, r * .86f, radome, 24);
        e.drum(.034f, .075f, .017f, .017f, dipole, 8);
        for (float t : {kPi / 4, -kPi / 4}) e.local(at(Z * .078f) * Mat4::rotation_z(t)).box({}, {r * 1.5f, .016f, .012f}, dipole, .002f);
        auto units = repeated(std::move(p));
        const float side = Ra * std::cos(kPi / 8);
        auto inside = [&](float x, float y, float m) {
            x = std::abs(x), y = std::abs(y);
            return std::max({x, y, (x + y) * std::sqrt(.5f)}) < side - m;
        };
        for (int f : {0, 2}) {
            Mat4 xf = arrayFrame(f);
            auto a = shop("Array backplane", array, xf), g = shop("Array frame", frame, xf);
            a.loft(ngon(8, Ra + .1f, -.08f, kPi / 8), ngon(8, Ra + .1f, .1f, kPi / 8), joint);
            // Subarray tiles sit proud of the dark carrier.
            float tile = 3 * (side - .17f * k) / 11.5f; // Twelve element columns each side of centre.
            int half = int(std::ceil(Ra / tile));
            for (int i = -half; i < half; i++)
                for (int j = -half; j < half; j++) {
                    std::vector<Vec3> q{{i * tile + .012f, j * tile + .012f, .125f}, {(i + 1) * tile - .012f, j * tile + .012f, .125f},
                                        {(i + 1) * tile - .012f, (j + 1) * tile - .012f, .125f}, {i * tile + .012f, (j + 1) * tile - .012f, .125f}};
                    for (int s = 0; s < 8 && q.size() > 2; s++) {
                        Vec3 n = radial(kTwoPi * s / 8);
                        std::vector<Vec3> c;
                        for (size_t v = 0; v < q.size(); v++) {
                            Vec3 A = q[v], C = q[(v + 1) % q.size()];
                            float da = side + .02f - dot(n, A), dc = side + .02f - dot(n, C);
                            if (da >= 0) c.push_back(A);
                            if ((da >= 0) != (dc >= 0)) c.push_back(lerp(A, C, da / (da - dc)));
                        }
                        q = std::move(c);
                    }
                    if (q.size() < 3) continue;
                    Rng rt(seed.child("tile", f).child(i + 32).child(j + 32));
                    float tint = rt.range(-.3f, .3f);
                    if (rt.chance(.05f * old)) tint = .9f;
                    std::vector<Vec3> low = q;
                    for (auto& v : low) v.z = .09f;
                    a.loft(low, q, backplane, true, false, tint);
                }
            float px = tile / 3, py = tile / 3;
            int span = int(std::ceil(Ra / px));
            for (int j = -span; j < span; j++)
                for (int i = -span; i < span; i++) {
                    float x = (i + .5f) * px, y = (j + .5f) * py;
                    if (!inside(x, y, .16f * k)) continue;
                    Rng rd(seed.child("element", f).child(i + 64).child(j + 64));
                    float tone = rd.range(.86f, 1.06f), lift = rd.normal(0, .002f);
                    // Unpopulated positions carry flat blanking covers.
                    if (rd.chance(.012f + .02f * env.wind_damage)) continue;
                    InstanceState st;
                    st.tint_scale = Vec3(tone);
                    units.add(xf * at({x, y, .135f + lift}), st);
                }
            // Deep perimeter frame with knuckle plates and service lugs.
            auto ring = ngon(8, Ra + .22f, .12f, kPi / 8);
            for (int i = 0; i < 8; i++) {
                Vec3 u = ring[i], v = ring[(i + 1) % 8], d = normalize(v - u);
                g.local(Mat4::from_basis(d, cross(Z, d), Z, (u + v) * .5f)).box({}, {length(v - u) + .06f, .26f, .34f}, flash, .03f);
                g.local(at(u)).drum(-.16f, .2f, .2f, .2f, flash, 16);
                int n = std::max(3, int(length(v - u) / .42f));
                for (int s = 1; s < n; s++) bolt(frame, xf, lerp(u, v, float(s) / n) + Z * .17f, Z, 1.1f);
            }
            // Drip hood over the crown.
            auto top = ngon(8, Ra + .4f, .26f, kPi / 8);
            g.beam(top[1] + Y * .02f, top[2] + Y * .02f, .3f, .05f, flash, .01f);
            // Service davit rail and lightning terminals above the array.
            g.beam({-1.4f * k, Ra + 1.05f, .16f}, {1.4f * k, Ra + 1.05f, .16f}, .09f, .12f, zinc, .01f);
            for (float s : {-1.2f, 0.f, 1.2f}) g.box({s * k, Ra + 1.05f, .06f}, {.12f, .2f, .16f}, zinc, .01f);
        }
        place(std::move(units));
    }

    void rear() {
        // The back wall faces -Y; entrances and mechanical plant share it.
        float y = -planes[4].d;
        auto a = shop("Rear openings", door, at({0, y, 0}) * Mat4::rotation_z(kPi));
        auto leaf = [&](float x, float w, float h) {
            a.box({x, .06f, h / 2 + .08f}, {w + .22f, .16f, h + .2f}, flash, .015f);
            a.box({x, .11f, h / 2 + .06f}, {w, .1f, h}, unit, .012f);
        };
        leaf(-1.9f * k, 3.2f, 3.6f);
        for (int i = 0; i < 17; i++) a.box({-1.9f * k, .165f, .25f + .21f * i}, {3.1f, .02f, .035f}, zinc, .004f);
        leaf(1.5f * k, 1.05f, 2.2f);
        a.tube({1.5f * k + .38f, .2f, 1.05f}, {1.5f * k + .38f, .2f, 1.3f}, .014f, bright);
        a.box({1.5f * k, .6f, 2.62f}, {1.7f, 1.1f, .09f}, flash, .015f);
        for (float z : {6.4f, 9.4f})
            for (float x : {-3.2f, 0.f, 3.2f}) {
                auto l = a.local(at({x * k * .9f, .05f, z * k}));
                l.box({}, {1.7f, .14f, 1.15f}, flash, .012f);
                l.box({0, .03f, 0}, {1.56f, .1f, 1.0f}, joint);
                for (int i = 0; i < 9; i++) l.local(at({0, .085f, -.43f + .107f * i}) * Mat4::rotation_x(-.7f)).box({}, {1.56f, .09f, .008f}, unit);
            }
        for (float x : {-4.4f, -.1f, 3.4f}) a.box({x * k, .12f, 4.3f}, {.32f, .24f, .18f}, dark, .02f);
        // Caged ladder to the roof hatch.
        auto l = shop("Roof ladder", access, at({0, y, 0}) * Mat4::rotation_z(kPi));
        float lx = 5.0f * k;
        lx = std::min(lx, 3.1f * k);
        for (float s : sides) l.beam({lx + s * .23f, .28f, .6f}, {lx + s * .23f, .28f, H + 1.6f}, .06f, .014f, zinc);
        for (float z = .75f; z < H + .7f; z += .3f) l.tube({lx - .23f, .28f, z}, {lx + .23f, .28f, z}, .012f, zinc, 6);
        for (float z = 1.8f; z < H; z += 2.2f)
            for (float s : sides) l.beam({lx + s * .23f, .02f, z}, {lx + s * .23f, .28f, z}, .05f, .012f, zinc);
        for (float z = 2.6f; z < H + 1.6f; z += .8f)
            for (int i = 0; i < 8; i++) {
                auto hoop = [&](int j) {
                    float t = kPi * j / 8;
                    return Vec3{lx + .36f * std::cos(t), .28f + .66f * std::sin(t), z};
                };
                l.beam(hoop(i), hoop(i + 1), .007f, .05f, yellow);
            }
        for (int i = 1; i < 8; i += 2) {
            float t = kPi * i / 8;
            l.beam({lx + .36f * std::cos(t), .28f + .66f * std::sin(t), 2.6f}, {lx + .36f * std::cos(t), .28f + .66f * std::sin(t), H + 1.5f}, .04f, .007f, yellow);
        }
    }

    // Four packaged chillers stand on the flank with a pipe rack behind.
    void chillers() {
        Prototype p;
        auto c = prototype(p, "Packaged chiller", hvac);
        c.box({0, 0, .22f}, {1.9f, 1.15f, .16f}, dark, .01f);
        c.box({0, 0, 1.15f}, {1.86f, 1.1f, 1.7f}, unit, .03f);
        for (float s : sides) {
            for (int i = 0; i < 30; i++) c.box({-.84f + .058f * i, s * .555f, 1.32f}, {.018f, .02f, 1.2f}, zinc);
            c.box({0, s * .56f, .5f}, {1.7f, .02f, .3f}, unit, .006f);
        }
        for (float s : sides) {
            auto f = c.local(at({s * .46f, 0, 2}));
            f.add(geom_ops::make_hollow_cylinder(.38f, .42f, .2f, 32, 1, dark, hvac));
            f.drum(.02f, .05f, .39f, .39f, joint, 32);
            f.drum(.05f, .13f, .09f, .08f, dark, 16);
            for (int i = 0; i < 5; i++) f.local(Mat4::rotation_z(kTwoPi * i / 5) * at({.21f, 0, .1f}) * Mat4::rotation_x(.4f)).box({}, {.3f, .13f, .008f}, zinc);
            for (float q : {.14f, .25f, .36f}) f.local(at(Z * .205f)).add(geom_ops::make_hollow_cylinder(q - .005f, q + .005f, .008f, 28, 1, zinc, hvac));
            for (int i = 0; i < 4; i++) f.local(at(Z * .21f) * Mat4::rotation_z(kPi * i / 4)).box({}, {.8f, .01f, .008f}, zinc);
        }
        c.box({.97f, 0, 1.2f}, {.08f, .7f, 1.1f}, flash, .015f);
        auto bank = repeated(std::move(p));
        Vec3 o{-7.0f * k, -7.2f * k, 0};
        auto b = shop("Chiller pad", base, at(o)), t = shop("Chilled water headers", pipe, at(o));
        b.box({2.35f, .1f, -.1f}, {7.4f, 2.7f, .5f}, footing, .03f);
        for (int i = 0; i < 4; i++) {
            Rng r(seed.child("chiller", i));
            float yaw = kHalfPi + r.normal(0, .004f);
            bank.add(at(o + Vec3{-.35f + 1.8f * i, 0, .1f}) * Mat4::rotation_z(yaw));
        }
        place(std::move(bank));
        float wallY = -o.y - planes[4].d;
        for (int i = 0; i < 2; i++) {
            float y = 1.45f + .3f * i, z = .62f + .16f * i;
            t.tube({-.9f, y, z}, {5.9f, y, z}, .1f, insulation, 20);
            for (int j = 0; j < 4; j++) t.tube({-.45f + 1.8f * j + .24f * i, .9f, z}, {-.45f + 1.8f * j + .24f * i, y, z}, .055f, insulation, 14);
            float x = 5.6f - .5f * i;
            t.tube({x, y, z}, {x, y, 2.9f + .3f * i}, .1f, insulation, 20);
            t.tube({x, y - .1f, 2.9f + .3f * i}, {x, wallY + .05f, 2.9f + .3f * i}, .1f, insulation, 20);
            for (float q = -.6f; q < 6; q += .85f) t.tube({q, y, z}, {q + .02f, y, z}, .106f, zinc, 20);
        }
        for (float x : {.1f, 2.7f, 5.2f}) t.box({x, 1.6f, .28f}, {.08f, .7f, .55f}, zinc, .008f);
    }

    void comms() {
        Vec3 c{0, -3.4f * k, H + .16f};
        auto a = shop("Communications mast", mast, at(c));
        float tall = 4.6f * k, w = .2f;
        std::array<Vec3, 3> leg;
        for (int i = 0; i < 3; i++) leg[i] = radial(kHalfPi + kTwoPi * i / 3) * w;
        a.box({0, 0, .05f}, {.75f, .75f, .1f}, zinc, .01f);
        int bays = 11;
        for (int i = 0; i < bays; i++) {
            float z0 = .1f + (tall - .1f) * i / bays, z1 = .1f + (tall - .1f) * (i + 1) / bays;
            MaterialId m = (i / 2) % 2 ? white : signal;
            for (int j = 0; j < 3; j++) {
                Vec3 p = leg[j], q = leg[(j + 1) % 3];
                a.tube(p + Z * z0, p + Z * z1, .021f, m, 10);
                a.tube(p + Z * z0, q + Z * z1, .009f, m, 6);
                a.tube(p + Z * z1, q + Z * z1, .009f, m, 6);
            }
        }
        a.tube({0, 0, tall - .3f}, {0, 0, tall + 1.1f}, .014f, white, 10);
        a.drum(tall + .02f, tall + .06f, .12f, .12f, zinc, 16);
        for (float s : sides) {
            a.tube({s * w, 0, tall * .82f}, {s * .55f, 0, tall * .82f}, .018f, zinc);
            a.tube({s * .55f, 0, tall * .7f}, {s * .55f, 0, tall * 1.08f}, .022f, white, 12);
        }
        // Shrouded microwave dish and side beacon.
        auto d = a.local(at({0, -.32f, tall * .6f}) * Mat4::rotation_x(kHalfPi));
        d.drum(0, .24f, .33f, .33f, white, 36);
        d.drum(.24f, .29f, .33f, .27f, unit, 36);
        a.local(at({.14f, .1f, 0})).drum(tall + .06f, tall + .24f, .07f, .05f, red, 16);
    }

    void compound() {
        auto a = shop("Security apron", pad);
        // Formed slabs with open sealed joints, slightly stepped with age.
        float x0 = apron.x, y0 = apronLow, y1 = apronHigh, s = 2.9f;
        int nx = int(std::lround(2 * x0 / s)), ny = int(std::lround((y1 - y0) / s));
        for (int i = 0; i < nx; i++)
            for (int j = 0; j < ny; j++) {
                Rng r(seed.child("slab", i).child(j));
                float w = 2 * x0 / nx, d = (y1 - y0) / ny, x = -x0 + w * (i + .5f), y = y0 + d * (j + .5f);
                float drop = std::abs(r.normal(0, .004f * old)), tint = r.range(-.35f, .3f);
                Vec3 p{x, y, 0};
                bool buried = true;
                for (auto& q : planes) buried &= dot(q.n(), p) < q.d - 2.3f;
                if (buried) continue;
                a.box({x, y, -.07f - drop}, {w - .016f, d - .016f, .2f}, pavement, .008f, tint);
            }
        a.box({0, (y0 + y1) / 2, -.06f}, {2 * x0 - .1f, y1 - y0 - .1f, .14f}, joint);
        auto l = shop("Flood lights", light);
        for (float e : sides)
            for (float y : {y0 + .55f, y1 - .55f}) {
                Vec3 p{e * (x0 - .55f), y, 0};
                l.as(base).local(at(p)).drum(-.6f, .55f, .24f, .24f, footing, 24);
                l.local(at(p)).drum(.55f, 6.2f, .085f, .05f, zinc, 16);
                Vec3 in = normalize(Vec3{-p.x, -p.y, 0});
                l.tube(p + Z * 6.1f, p + in * .75f + Z * 6.35f, .032f, zinc, 10);
                l.along(p + in * .6f + Z * 6.33f, p + in * 1.2f + Z * 6.3f).box({}, {.6f, .3f, .08f}, dark, .02f);
                l.along(p + in * .62f + Z * 6.28f, p + in * 1.16f + Z * 6.25f).box({}, {.48f, .24f, .02f}, white);
            }
        // Bollards protect the arrays on the approach side.
        for (int i = -3; i <= 3; i++) {
            auto b = shop("Bollard", access, at({i * 1.6f, y1 - 1.05f, 0}));
            b.drum(0, 1.0f, .085f, .085f, yellow, 20);
            b.drum(1.0f, 1.05f, .085f, .035f, yellow, 20);
        }
        if (params.get_float("fence", 1) > .5f) {
            float fx = x0 + 1.1f, f0 = y0 - 1.1f, f1 = y1 + 1.1f;
            fence({{gateX + 2.6f, f0, 0}, {fx, f0, 0}}, barrier);
            // Walk the loop clockwise so the barbed outriggers lean outward.
            fence({{fx, f0, 0}, {fx, f1, 0}, {-fx, f1, 0}, {-fx, f0, 0}, {gateX - 2.6f, f0, 0}}, barrier);
            gate({gateX - 2.6f, f0, 0}, {gateX + 2.6f, f0, 0}, barrier);
        }
    }
    Vec2 apron{10.6f * k, 0};
    float apronLow = -9.1f * k, apronHigh = 10.6f * k, gateX = 4.6f * k;

    void build() {
        envelope();
        arrays();
        rear();
        chillers();
        comms();
        compound();
        place(std::move(fixings));
        Vec3 centre{0, (apronLow + apronHigh) / 2, 0}, half{apron.x + 1.9f, (apronHigh - apronLow) / 2 + 1.9f, 2};
        yard(centre, half, stone, grass, 9000, 420, [&](Vec3 p, float m) {
            return std::abs(p.x) < apron.x + m && p.y > apronLow - m && p.y < apronHigh + m;
        });
        CutoutVolume drive;
        drive.center = {gateX, apronLow - 26, 0};
        drive.half_extents = {2.4f, 26, 2};
        drive.surface_material = mat_id(B::GravelRoad);
        asset.cutouts.push_back(drive);
        asset.terrain_hint.preferred_target_z = H * .5f;
        asset.terrain_hint.preferred_camera_dist = 2.4f * H;
        seal();
        asset.estimated_mass_kg = 1.9e6 * k * k * k;
    }
};

bool generate(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out = {};
    out.asset_name = "phased_array_radar_facility";
    out.category = "structure.monitoring";
    ArrayRadar site{out, seed, env, params};
    site.build();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("phased_array_radar_facility", "structure.monitoring",
                    "Early warning radar building with two canted octagonal phased array faces",
                    generate)
