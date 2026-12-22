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
        pad.surface_material = mat_id(B::SierraSoil);
        pad.blend_width = 2.4f;
        asset.cutouts.push_back(pad);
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

struct Observatory : Site {
    using Site::Site;
    float R = clampf(params.get_float("diameter", 12), 6, 24) * .5f, k = R / 6;
    float wall = clampf(params.get_float("wall_height", 5.1f), 3.6f, 9), plinth = 1.25f;
    float Rd = R + .12f, slit = 1.28f * k, spring = wall + .62f;
    float turn = deg_to_rad(params.get_float("azimuth", 108)) - kHalfPi; // Slit heading from +X.
    float open = saturate(params.get_float("shutter_open", 1));
    bool aluminum = params.get_string("dome_finish", "brushed_aluminum") != "white";

    PartId drum = asset.register_part("Cylindrical drum wall", "building.wall");
    PartId base = asset.register_part("Concrete plinth and slab", "building.foundation");
    PartId dome = asset.register_part("Rotating dome gores", "observatory.dome");
    PartId shutter = asset.register_part("Bi-parting shutters", "observatory.shutter");
    PartId liner = asset.register_part("Dome interior", "observatory.interior");
    PartId scope = asset.register_part("Telescope and fork mount", "observatory.telescope");
    PartId track = asset.register_part("Azimuth ring and drive", "observatory.track");
    PartId deck = asset.register_part("Perimeter catwalk", "structure.deck");
    PartId rail = asset.register_part("Catwalk railing", "structure.railing");
    PartId porch = asset.register_part("Entry vestibule", "building.entry");
    PartId glass = asset.register_part("Windows", "building.window");
    PartId vent = asset.register_part("Ventilation and services", "building.ventilation");
    PartId stair = asset.register_part("Exterior stair", "structure.stair");
    PartId stone = asset.register_part("Mountain gravel", "ground.gravel");
    PartId rock = asset.register_part("Placed boulders", "terrain.rock");
    PartId grass = asset.register_part("Margin grass", "vegetation.grass");

    MaterialId skin = shell();
    MaterialId rib = finish("dome_batten", aluminum ? Vec3{.52f, .53f, .535f} : Vec3{.55f, .555f, .54f}, .5f,
                            .36f + .1f * wear, aluminum ? .85f : 0.f);
    MaterialId white = finish("white_wall_enamel", Vec3{.6f, .605f, .585f} * (1 - .08f * old), .58f, .45f);
    MaterialId trim = finish("trim_enamel", {.37f, .385f, .39f}, .38f, .45f);
    MaterialId black = finish("flat_black_liner", {.018f, .018f, .019f}, .03f, .92f);
    MaterialId tubeBlue = finish("telescope_enamel", {.055f, .075f, .105f}, .1f, .34f);
    MaterialId mountGrey = finish("mount_enamel", {.27f, .285f, .29f}, .3f, .4f);
    MaterialId door = finish("door_enamel", {.075f, .115f, .13f}, .17f, .42f);
    MaterialId pane = mat_id(B::ArchitecturalGlass);
    // Dry alpine air keeps the exposed concrete free of moss.
    MaterialId cast = finish("fair_faced_concrete", Vec3{.3f, .287f, .255f} * (1 - .12f * old), .31f, .84f, 0,
                             D::LimeMortar, 34, .1f);
    InstanceGroup fixings = bolts(dome, .016f);

    MaterialId shell() {
        if (!aluminum) return finish("dome_white_enamel", Vec3{.65f, .655f, .635f} * (1 - .1f * old), .62f, .4f);
        auto id = finish("brushed_dome_aluminum", Vec3{.6f, .61f, .615f} * (1 - .12f * old), .56f,
                         .27f + .1f * wear, .9f);
        auto m = asset.custom_materials.get(id);
        m.anisotropy = .35f;
        m.density_kg_m3 = 2700;
        return asset.custom_materials.set_material(m);
    }

    void bolt(PartId part, const Mat4& frame, Vec3 p, Vec3 n, float s = 1) {
        InstanceState st;
        st.part_override = part;
        fixings.add(frame * facing(p, n) * Mat4::scale(s), st);
    }

    void building() {
        auto b = shop("Plinth", base);
        int n = 72;
        b.loft(ngon(n, R + .55f, -.75f, 0), ngon(n, R + .55f, .1f, 0), footing);
        b.drum(.1f, plinth - .05f, R + .06f, R + .06f, cast, 96);
        b.drum(plinth - .05f, plinth, R + .06f, R - .02f, cast, 96);
        for (int i = 0; i < 12; i++) {
            float t = kTwoPi * (i + .5f) / 12;
            b.local(Mat4::rotation_z(t)).box({R + .061f, 0, .66f}, {.012f, .022f, 1.08f}, black);
        }
        // Rolled vertical corrugation, lapped at real sheet widths.
        auto a = shop("Drum cladding", drum);
        int sheets = std::max(12, int(std::lround(kTwoPi * R / 1.02f))), waves = 5, seg = waves * 8;
        for (int i = 0; i < sheets; i++) {
            Rng r(seed.child("sheet", i));
            float tint = r.range(-.12f, .1f), push = r.range(0.f, .004f);
            Mesh m;
            m.default_material = white;
            m.default_part = drum;
            constexpr int rows = 6;
            for (int v = 0; v <= rows; v++)
                for (int u = 0; u <= seg; u++) {
                    float s = float(u) / seg, t = kTwoPi * (i + s * 1.015f) / sheets, w = std::sin(kTwoPi * waves * s);
                    float rad = R + .012f + .026f * smoothstep(-.55f, .55f, w) + push + .003f * s;
                    float z = lerpf(plinth + .02f, wall, float(v) / rows);
                    m.positions.push_back(radial(t) * rad + Z * z);
                    m.uvs.push_back({s, z});
                    if (u == seg || v == rows) continue;
                    uint32_t q = v * (seg + 1) + u, c = q + seg + 1;
                    m.indices.insert(m.indices.end(), {q, q + 1, c + 1, q, c + 1, c});
                }
            geom_ops::compute_tangents(m);
            a.add(m, tint);
        }
        for (float z : {plinth + .5f, .5f * (plinth + wall), wall - .4f})
            for (int i = 0; i < sheets * 2; i++) {
                float t = kTwoPi * (i + .3f) / (sheets * 2);
                bolt(drum, {}, radial(t) * (R + .04f) + Z * z, radial(t), .7f);
            }
        a.drum(plinth - .01f, plinth + .06f, R + .085f, R + .06f, trim, 96);
        a.drum(wall - .02f, wall + .1f, R + .1f, R + .1f, trim, 96);
        a.drum(wall + .1f, wall + .16f, R + .02f, R + .02f, mountGrey, 96);

        auto g = shop("Windows", glass);
        for (float t : {2.55f, 2.95f, 3.75f, 4.5f, 5.2f}) {
            auto w = g.local(Mat4::rotation_z(t) * at({R + .05f, 0, .5f * (plinth + wall) + .1f}));
            w.box({-.05f, 0, 0}, {.1f, 1.06f, 1.12f}, black);
            w.box({.004f, 0, 0}, {.008f, .98f, 1.02f}, pane);
            for (float s : sides) {
                w.box({.02f, s * .53f, 0}, {.1f, .07f, 1.2f}, trim, .008f);
                w.box({.02f, 0, s * .56f}, {.1f, 1.12f, .07f}, trim, .008f);
            }
            w.box({.015f, 0, 0}, {.05f, .035f, 1.05f}, trim);
            w.box({.09f, 0, -.62f}, {.2f, 1.2f, .035f}, trim, .006f);
        }
    }

    // The aperture is a corridor of constant width running from the front
    // horizon past the zenith. Clip meridional sheets against its walls.
    static std::vector<Vec3> clip(const std::vector<Vec3>& p, Vec3 n, float d) {
        std::vector<Vec3> out;
        for (size_t i = 0; i < p.size(); i++) {
            Vec3 a = p[i], b = p[(i + 1) % p.size()];
            float u = dot(n, a) - d, v = dot(n, b) - d;
            if (u >= 0) out.push_back(a);
            if ((u >= 0) != (v >= 0)) out.push_back(lerp(a, b, u / (u - v)));
        }
        return out;
    }
    float rear = -.3f; // Slit ends this fraction of the radius behind the zenith.
    bool gap(Vec3 p, float margin = 0) const { return std::abs(p.y) < slit + margin && p.x > rear * Rd - margin; }

    void skinning() {
        Mat4 frame = at(Z * spring) * Mat4::rotation_z(turn + kHalfPi);
        auto a = shop("Dome", dome, frame), l = shop("Dome liner", liner, frame), t = shop("Dome ribs", dome, frame);
        constexpr int gores = 28, cols = 8, rows = 26;
        float limit = std::acos(.14f);
        auto patch = [&](std::vector<Vec3> poly, float radius, const Shop& s, MaterialId mat, bool inward, float tint) {
            std::vector<std::vector<Vec3>> parts;
            parts.push_back(clip(poly, -X, -rear * Rd));
            auto front = clip(poly, X, rear * Rd);
            if (front.size() > 2) {
                parts.push_back(clip(front, Y, slit));
                parts.push_back(clip(front, -Y, slit));
            }
            for (auto& q : parts) {
                if (q.size() < 3) continue;
                Mesh m;
                m.default_material = mat;
                m.default_part = s.part;
                for (Vec3 p : q) {
                    Vec3 n = normalize(p);
                    m.positions.push_back(p.z < 0 ? p : n * radius);
                    m.normals.push_back(inward ? -n : n);
                    m.uvs.push_back({p.x, p.y});
                }
                for (uint32_t i = 2; i < q.size(); i++) {
                    if (inward) m.indices.insert(m.indices.end(), {0u, i, i - 1});
                    else m.indices.insert(m.indices.end(), {0u, i - 1, i});
                }
                geom_ops::compute_tangents(m);
                s.add(m, tint);
            }
        };
        for (int g = 0; g < gores; g++) {
            Rng r(seed.child("gore", g));
            float tint = r.range(-.16f, .14f);
            for (int c = 0; c < cols; c++)
                for (int j = 0; j < rows; j++) {
                    auto p = [&](int u, int v) {
                        float th = kTwoPi * (g + float(u) / cols) / gores, ph = limit * 1.08f * v / rows;
                        ph = std::min(ph, kHalfPi);
                        return (radial(th) * std::cos(ph) + Z * std::sin(ph)) * Rd;
                    };
                    std::vector<Vec3> q{p(c, j), p(c + 1, j), p(c + 1, j + 1), p(c, j + 1)};
                    if (length(q[2] - q[3]) < 1e-4f) q.pop_back();
                    if (length(q[1] - q[0]) < 1e-4f) continue;
                    // Upper sheets are a separate cut, slightly different in lustre.
                    float ring = j > rows * .62f ? r.range(-.012f, .012f) - .05f : r.range(-.012f, .012f);
                    patch(q, Rd, a, skin, false, tint + ring);
                    patch(q, Rd - .16f, l, black, true, 0);
                }
        }
        // Standing battens over each gore joint and two ring laps.
        for (int g = 0; g < gores; g++) {
            float th = kTwoPi * g / gores;
            constexpr int n = 40;
            for (int j = 0; j < n; j++) {
                float p0 = (kHalfPi - .16f) * j / n, p1 = (kHalfPi - .16f) * (j + 1) / n;
                Vec3 u = radial(th) * std::cos(p0) + Z * std::sin(p0), v = radial(th) * std::cos(p1) + Z * std::sin(p1);
                if (gap(u * Rd, .1f) || gap(v * Rd, .1f)) continue;
                Vec3 up = normalize(u + v), dir = normalize(v - u);
                t.local(Mat4::from_basis(dir, cross(up, dir), up, up * (Rd + .012f))).box({}, {length(v - u) * Rd * 1.01f, .055f, .042f}, rib, .008f);
            }
            for (int j = 0; j < 16; j++) {
                float ph = .06f + (kHalfPi - .3f) * j / 16;
                for (float s : sides) {
                    Vec3 q = radial(th + s * .055f / R / std::cos(ph)) * std::cos(ph) + Z * std::sin(ph);
                    if (!gap(q * Rd, .15f)) bolt(dome, frame, q * (Rd + .001f), q, .5f);
                }
            }
        }
        for (float ph : {.012f, limit * .67f})
            for (int i = 0; i < 168; i++) {
                float a0 = kTwoPi * i / 168, a1 = kTwoPi * (i + 1) / 168;
                Vec3 u = (radial(a0) * std::cos(ph) + Z * std::sin(ph)) * (Rd + .01f), v = (radial(a1) * std::cos(ph) + Z * std::sin(ph)) * (Rd + .01f);
                if (gap(u, .05f) || gap(v, .05f)) continue;
                Vec3 up = normalize(u + v), dir = normalize(v - u);
                t.local(Mat4::from_basis(dir, cross(up, dir), up, (u + v) * .5f)).box({}, {length(v - u) * 1.01f, .06f, .03f}, rib, .006f);
            }

        // Arched jambs, sill and rear header frame the recessed opening.
        auto f = shop("Shutter frame", shutter, frame);
        float chord = std::sqrt(Rd * Rd - slit * slit), end = kPi - std::acos(clampf(-rear * Rd / chord, -1, 1)), sill = .13f;
        auto arc = [&](const Shop& s, float y, float radius, float w, float h, float p0, float p1, MaterialId mat) {
            int n = 56;
            for (int i = 0; i < n; i++) {
                float u = lerpf(p0, p1, float(i) / n), v = lerpf(p0, p1, float(i + 1) / n);
                Vec3 a0{std::cos(u) * radius, y, std::sin(u) * radius}, a1{std::cos(v) * radius, y, std::sin(v) * radius};
                Vec3 dir = normalize(a1 - a0), up = normalize(Vec3{a0.x + a1.x, 0, a0.z + a1.z});
                s.local(Mat4::from_basis(dir, cross(up, dir), up, (a0 + a1) * .5f)).box({}, {length(a1 - a0) * 1.02f, w, h}, mat);
            }
        };
        for (float s : sides) {
            arc(f, s * (slit + .035f), chord - .1f, .07f, .52f, 0, end, trim);
            arc(f, s * (slit - .004f), chord - .22f, .02f, .3f, 0, end, black);
        }
        f.box({std::cos(end) * chord, 0, std::sin(end) * chord - .1f}, {.12f, 2 * slit, .5f}, trim, .02f);
        // Fixed wind screen across the lowest part of the opening.
        for (int i = 0; i < 6; i++) {
            float u = sill * 2.6f * i / 6, v = sill * 2.6f * (i + 1) / 6;
            Vec3 p{std::cos(u) * chord, 0, std::sin(u) * chord}, q{std::cos(v) * chord, 0, std::sin(v) * chord};
            Vec3 dir = normalize(q - p), up = cross(dir, Y);
            f.local(Mat4::from_basis(dir, Y, up, (p + q) * .5f)).box({}, {length(q - p) - .008f, 2 * slit, .045f}, skin, .008f, i % 2 ? .05f : -.05f);
        }

        // Shutter leaves are curved about the slit axis and part sideways.
        auto s = shop("Shutters", shutter, frame);
        float lift = .3f, leaf = slit + .1f, wide = Rd + lift;
        float slide = open * (leaf + .06f), lo = sill * 2.5f, hi = end + .1f;
        for (float side : sides) {
            float y0 = side * slide, y1 = side * (slide + leaf);
            constexpr int n = 60, m = 5;
            for (int pass = 0; pass < 2; pass++) {
                Mesh sheet;
                sheet.default_material = pass ? black : skin;
                sheet.default_part = shutter;
                float d = pass ? -.07f : 0;
                for (int i = 0; i <= n; i++)
                    for (int j = 0; j <= m; j++) {
                        float ph = lerpf(lo, hi, float(i) / n), y = lerpf(y0, y1, float(j) / m);
                        float r = wide - .22f * (y / wide) * (y / wide) + d;
                        sheet.positions.push_back({std::cos(ph) * r, y, std::sin(ph) * r});
                        sheet.uvs.push_back({ph * r, y});
                        if (i == n || j == m) continue;
                        uint32_t q = i * (m + 1) + j, w = q + m + 1;
                        if ((side > 0) == !pass) sheet.indices.insert(sheet.indices.end(), {q, q + 1, w + 1, q, w + 1, w});
                        else sheet.indices.insert(sheet.indices.end(), {q, w + 1, q + 1, q, w, w + 1});
                    }
                geom_ops::compute_normals(sheet);
                if (dot(sheet.normals[(n / 2) * (m + 1)], Z) * (pass ? -1 : 1) < 0) {
                    for (size_t i = 0; i < sheet.indices.size(); i += 3) std::swap(sheet.indices[i + 1], sheet.indices[i + 2]);
                    geom_ops::compute_normals(sheet);
                }
                geom_ops::compute_tangents(sheet);
                s.add(sheet, side * .04f);
            }
            for (float y : {y0, y1}) {
                float r = wide - .22f * (y / wide) * (y / wide);
                arc(s, y, r - .035f, .05f, .12f, lo, hi, rib);
            }
            // The outer edge carries a deep weather curtain over the jamb.
            arc(s, y1 - side * .02f, wide - .22f * (y1 / wide) * (y1 / wide) - .2f, .025f, .4f, lo, hi, skin);
            for (int i = 0; i <= 9; i++) {
                float ph = lerpf(lo, hi, i / 9.f), yc = (y0 + y1) * .5f, r = wide - .22f * (yc / wide) * (yc / wide) + .012f;
                Vec3 up{std::cos(ph), 0, std::sin(ph)};
                s.local(Mat4::from_basis(cross(Y, up), Y, up, up * r + Y * yc)).box({}, {.05f, leaf, .035f}, rib, .006f);
            }
        }
        // Transverse guide rails stand clear of the shell on short brackets.
        for (float ph : {lo + .03f, hi - .03f}) {
            Vec3 up{std::cos(ph), 0, std::sin(ph)};
            float reach = 2 * leaf + .12f;
            s.beam(up * (Rd + .13f) - Y * reach, up * (Rd + .13f) + Y * reach, .09f, .08f, trim, .008f);
            for (float y = -reach; y <= reach + .01f; y += reach / 4) {
                Vec3 q = up * (Rd + .1f) + Y * y;
                float d = length(q);
                float drop = d - std::sqrt(std::max(0.f, Rd * Rd)) ;
                s.tube(q, q - normalize(q) * (drop + .02f), .025f, trim);
            }
        }
        // Weather skirt, chain guard and dome wheels.
        auto w = shop("Azimuth track", track, at(Z * spring));
        for (int i = 0; i < 96; i++) {
            float a0 = kTwoPi * i / 96, a1 = kTwoPi * (i + 1) / 96;
            Vec3 u = radial(a0), v = radial(a1), z0 = Z * -.4f, z1 = Z * .03f;
            float r = Rd + .035f;
            w.polygon({u * r + z0, v * r + z0, v * r + z1, u * r + z1}, skin, (i / 8) % 2 ? .06f : -.05f);
            w.polygon({v * (r - .05f) + z0, u * (r - .05f) + z0, u * (r - .05f) + z1, v * (r - .05f) + z1}, black);
            w.polygon({u * (r - .05f) + z1, u * r + z1, v * r + z1, v * (r - .05f) + z1}, skin);
        }
        for (int i = 0; i < 24; i++) {
            auto c = w.local(Mat4::rotation_z(kTwoPi * i / 24));
            c.box({R - .02f, 0, -.36f}, {.16f, .2f, .2f}, mountGrey, .01f);
            c.tube({R - .1f, 0, -.22f}, {R + .04f, 0, -.22f}, .12f, dark, 20);
        }
    }

    void telescope() {
        float tilt = deg_to_rad(clampf(params.get_float("altitude", 58), 22, 88));
        Mat4 az = at(Z * (spring - .3f)) * Mat4::rotation_z(turn + kHalfPi);
        auto floor = shop("Observing floor", liner);
        floor.drum(wall - 1.15f, wall - 1.05f, R - .1f, R - .1f, black, 48);
        auto a = shop("Fork mount", scope, az);
        a.drum(-1.0f, -.1f * k, .95f * k, .8f * k, mountGrey, 40);
        a.box({0, 0, .02f}, {1.5f * k, 2.1f * k, .28f * k}, mountGrey, .04f);
        for (float s : sides) {
            float y = s * .92f * k;
            a.box({0, y, .75f * k}, {.72f * k, .24f * k, 1.4f * k}, mountGrey, .06f);
            a.tube({0, y - s * .1f * k, 1.35f * k}, {0, y + s * .2f * k, 1.35f * k}, .34f * k, mountGrey, 32);
        }
        // Open the optical tube along +X tilted toward the slit.
        Vec3 dir{std::cos(tilt), 0, std::sin(tilt)};
        auto t = shop("Optical tube", scope, az * at(Z * (1.35f * k)) * Mat4::from_basis(Vec3{-std::sin(tilt), 0, std::cos(tilt)}, -Y, dir, {}));
        float r = .66f * k, back = -1.25f * k, front = 3.1f * k;
        t.drum(back - .3f * k, back, r * .7f, r * 1.04f, mountGrey, 48);
        t.add(tubeShell(r, r - .03f, back, front, tubeBlue));
        for (float z : {back, -.42f * k, .42f * k, 1.7f * k, front - .06f}) {
            auto ring = geom_ops::make_hollow_cylinder(r - .02f, r + .055f * k, .1f * k, 56, 1, z == front - .06f ? white : mountGrey, scope);
            t.local(at(Z * z)).add(ring);
        }
        t.drum(back + .05f, back + .14f * k, r - .06f, r - .06f, bright, 48); // Primary mirror
        t.drum(front - .75f * k, front - .4f * k, .2f * k, .2f * k, black, 32);
        for (int i = 0; i < 4; i++) t.local(Mat4::rotation_z(kHalfPi * i)).box({r * .5f, 0, front - .58f * k}, {r, .012f, .16f * k}, black);
        // Finder, guide refractor and instrument package.
        t.tube({r + .2f * k, 0, -.7f * k}, {r + .2f * k, 0, 1.5f * k}, .11f * k, white, 28);
        t.tube({r + .2f * k, 0, 1.5f * k}, {r + .2f * k, 0, 1.75f * k}, .14f * k, white, 28);
        for (float z : {-.4f, 1.1f}) t.box({r + .06f * k, 0, z * k}, {.16f * k, .3f * k, .08f * k}, mountGrey, .01f);
        t.box({0, 0, back - .52f * k}, {.55f * k, .5f * k, .42f * k}, dark, .03f);
    }
    Mesh tubeShell(float outer, float inner, float lo, float hi, MaterialId mat) const {
        Mesh m = geom_ops::make_hollow_cylinder(inner, outer, hi - lo, 56, 1, mat, scope);
        // Blacken the baffled bore while keeping the enamel outside.
        m.face_materials.assign(m.triangle_count(), mat);
        for (size_t f = 0; f < m.triangle_count(); f++) {
            float far = 0;
            for (int j = 0; j < 3; j++) {
                Vec3 p = m.positions[m.indices[3 * f + j]];
                far = std::max(far, length(Vec2{p.x, p.y}));
            }
            if (far < .5f * (inner + outer)) m.face_materials[f] = black;
        }
        Mesh out;
        geom_ops::append_mesh(out, m, at(Z * lo));
        return out;
    }

    void catwalk() {
        auto a = shop("Catwalk", deck), r = shop("Catwalk rail", rail);
        float in = R + .14f, out = R + 1.12f, z = wall - .28f;
        constexpr int n = 48;
        for (int i = 0; i < n; i++) {
            float t0 = kTwoPi * i / n, t1 = kTwoPi * (i + 1) / n;
            Vec3 u = radial(t0), v = radial(t1), zz = Z * z;
            for (int j = 0; j < 17; j++) {
                float d = lerpf(in, out, (j + .5f) / 17);
                a.beam(u * d + zz, v * d + zz, .008f, .034f, zinc);
            }
            a.beam(u * out + zz - Z * .06f, v * out + zz - Z * .06f, .05f, .16f, zinc);
            a.beam(u * in + zz, u * out + zz, .03f, .045f, zinc);
            if (i % 2 == 0) {
                a.beam(u * (R - .02f) + zz - Z * .08f, u * out + zz - Z * .08f, .06f, .1f, zinc);
                a.beam(u * (R + .03f) + zz - Z * .85f, u * (out - .12f) + zz - Z * .12f, .05f, .05f, zinc);
                a.local(Mat4::rotation_z(t0)).box({R + .05f, 0, z - .8f}, {.03f, .16f, .3f}, zinc);
            }
            bool head = stairHead(t0) && stairHead(t1);
            if (!head) {
                for (float h : {.55f, 1.08f}) r.tube(u * out + zz + Z * h, v * out + zz + Z * h, .02f, yellow);
                r.beam(u * out + zz + Z * .07f, v * out + zz + Z * .07f, .006f, .1f, yellow);
            }
            if (i % 2 == 0 || stairHead(t0)) r.tube(u * out + zz, u * out + zz + Z * 1.08f, .021f, yellow);
        }
    }
    float landing = kPi + .1f; // Stair head heading, on the lee side.
    bool stairHead(float t) const {
        float d = std::remainder(t - landing, kTwoPi);
        return std::abs(d) < .16f;
    }

    // One curved flight hugs the drum down to a grade pad.
    void helix() {
        auto a = shop("Curved stair", stair), r = shop("Stair rail", rail);
        float in = R + 1.2f, out = R + 2.1f, top = wall - .28f;
        int steps = int(std::lround(top / .195f));
        float pitch = .285f / (R + 1.65f), rise = top / steps;
        auto p = [&](int i, float rad, float dz) { return radial(landing + .14f + pitch * i) * rad + Z * (top - rise * i + dz); };
        a.beam(radial(landing) * (R + 1.1f) + Z * (top - .02f), radial(landing) * (out + .02f) + Z * (top - .02f), 1.9f, .045f, zinc);
        for (int i = 0; i < steps; i++) {
            float t = landing + .14f + pitch * (i + .5f);
            auto s = a.local(Mat4::rotation_z(t));
            s.box({(in + out) * .5f, 0, top - rise * (i + 1) + rise * .5f}, {out - in, .3f, .035f}, zinc);
            for (float d : {in, out}) {
                a.beam(p(i, d, -.14f), p(i + 1, d, -.14f), .014f, .27f, zinc);
                for (float h : {.52f, 1.0f}) r.tube(p(i, d, h), p(i + 1, d, h), .02f, yellow);
                if (i % 4 == 0) r.tube(p(i, d, -.1f), p(i, d, 1.0f), .019f, yellow);
            }
            if (i == steps / 3 || i == 2 * steps / 3 || i == 1)
                for (float d : {in, out}) {
                    Vec3 q = p(i, d, -.26f);
                    a.tube({q.x, q.y, 0}, q, .05f, zinc, 12);
                    a.as(base).local(at({q.x, q.y, 0})).drum(-.5f, .05f, .2f, .2f, footing, 20);
                }
        }
        Vec3 foot = radial(landing + .14f + pitch * (steps + 1)) * (R + 1.65f);
        a.as(base).local(at(foot) * Mat4::rotation_z(landing + .14f + pitch * steps)).box({0, .25f, -.12f}, {1.3f, 1.2f, .32f}, footing, .025f);
        for (float d : {in, out}) r.tube(p(0, d, 0), p(0, d, 1.0f), .02f, yellow);
    }

    float entry = deg_to_rad(62);
    void vestibule() {
        Mat4 f = Mat4::rotation_z(entry) * at({R + 1.05f, 0, 0});
        auto a = shop("Vestibule", porch, f);
        float w = 3.2f, d = 2.6f, h = 2.95f;
        a.as(base).box({.35f, 0, -.2f}, {d + 1.3f, w + .5f, .7f}, footing, .03f);
        a.box({-.05f, 0, .15f + h / 2}, {d, w, h}, white, .02f);
        for (int i = 0; i < 26; i++) {
            float x = -.05f - d / 2 + d * (i + .5f) / 26;
            for (float s : sides) a.box({x, s * (w / 2 + .008f), .15f + h / 2}, {.05f, .02f, h - .04f}, white, .006f);
        }
        a.box({0, 0, .15f + h + .07f}, {d + .3f, w + .3f, .16f}, trim, .02f);
        a.box({0, 0, .15f + h + .16f}, {d + .1f, w + .1f, .03f}, mat_id(B::StandingSeamSteel), .01f);
        float x = -.05f + d / 2;
        a.box({x + .015f, 0, 1.36f}, {.05f, 2.02f, 2.36f}, trim, .01f);
        for (float s : sides) {
            a.box({x + .045f, s * .475f, 1.3f}, {.045f, .92f, 2.2f}, door, .008f);
            a.box({x + .07f, s * .475f, 1.75f}, {.01f, .5f, .72f}, black);
            a.as(glass).box({x + .076f, s * .475f, 1.75f}, {.006f, .5f, .72f}, pane);
            a.tube({x + .12f, s * .1f, 1.0f}, {x + .12f, s * .1f, 1.35f}, .014f, bright);
            a.box({x + .02f, s * 1.32f, 2.2f}, {.12f, .14f, .26f}, dark, .01f);
        }
        a.box({x + .5f, 0, 2.68f}, {1.05f, 2.5f, .08f}, trim, .015f);
        for (float s : sides) a.beam({x, s * 1.1f, 3.05f}, {x + .95f, s * 1.1f, 2.74f}, .03f, .03f, zinc);
        a.as(base).box({x + 1.32f, 0, -.05f}, {.9f, 2.4f, .22f}, footing, .02f);
        // Path slabs set into the gravel.
        for (int i = 0; i < 2; i++) a.as(base).box({x + 2.5f + 1.42f * i, 0, -.06f}, {1.38f, 1.9f, .17f}, footing, .012f, i ? .12f : -.1f);
    }

    void services() {
        auto a = shop("Chiller", vent, Mat4::rotation_z(-1.05f) * at({R + 1.75f, 0, 0}));
        a.as(base).box({0, 0, -.1f}, {1.5f, 2.5f, .42f}, footing, .025f);
        a.box({0, 0, .78f}, {1.05f, 2.05f, 1.25f}, trim, .03f);
        for (int i = 0; i < 26; i++)
            for (float s : sides) a.box({s * .53f, -.92f + .0735f * i, .8f}, {.02f, .03f, 1.02f}, zinc);
        for (float y : sides) {
            a.local(at({0, y * .5f, 0})).drum(1.4f, 1.48f, .42f, .42f, dark, 32);
            for (int i = 0; i < 5; i++) a.local(at({0, y * .5f, 1.485f}) * Mat4::rotation_z(kPi * i / 5)).box({}, {.8f, .014f, .012f}, zinc);
        }
        for (float y : {-.3f, .3f}) a.tube({-.5f, y, .5f}, {-1.75f, y, .5f}, .05f, bright, 14);
        for (float t : {.05f, 1.75f, 4.0f, 5.9f}) {
            auto l = shop("Wall louver", vent, Mat4::rotation_z(t) * at({R + .05f, 0, wall - 1.35f}));
            l.box({}, {.1f, .9f, .6f}, trim, .01f);
            l.box({.03f, 0, 0}, {.08f, .8f, .5f}, black);
            for (int i = 0; i < 7; i++) l.local(at({.07f, 0, -.21f + .07f * i}) * Mat4::rotation_y(.7f)).box({}, {.07f, .8f, .006f}, trim);
        }
        auto m = shop("Weather mast", vent, at(radial(4.05f) * (R + 1.02f) + Z * (wall - .28f)));
        m.tube({}, {0, 0, 3.1f}, .03f, zinc, 12);
        m.beam({-.5f, 0, 2.8f}, {.5f, 0, 2.8f}, .03f, .03f, zinc);
        for (float s : sides) m.local(at({s * .48f, 0, 0})).drum(2.82f, 3.05f, .05f, .05f, white, 16);
        m.tube({0, 0, 3.1f}, {0, 0, 3.7f}, .007f, bright);
    }

    // Raked gravel rings the drum and runs out along the approach path.
    void apron() {
        Mesh m;
        m.name = "Gravel apron";
        m.default_part = stone;
        m.default_material = mat_id(B::GravelRoad);
        constexpr int n = 260, rings = 9;
        for (int i = 0; i <= n; i++) {
            float t = kTwoPi * i / n, d = std::remainder(t - entry, kTwoPi);
            Vec3 q = radial(t);
            float edge = R + 4.35f + 1.7f * std::exp(-d * d * 22) + .55f * fbm(q * 3.1f, 3) + .22f * gradient_noise(q * 21);
            for (int j = 0; j <= rings; j++) {
                float u = float(j) / rings;
                Vec3 p = q * lerpf(R + .3f, edge, u);
                p.z = .028f + .012f * gradient_noise(p * 1.7f) - (j == rings ? .075f : 0);
                m.positions.push_back(p);
                m.uvs.push_back({p.x, p.y});
                if (i == n || j == rings) continue;
                uint32_t a = i * (rings + 1) + j, b = a + rings + 1;
                m.indices.insert(m.indices.end(), {a, a + 1, b + 1, a, b + 1, b});
            }
        }
        geom_ops::compute_tangents(m);
        geom_ops::ensure_attrs(m);
        work.push_back(std::move(m));
    }

    void boulders() {
        std::array<InstanceGroup, 4> g;
        for (int i = 0; i < 4; i++) {
            RockOptions o;
            o.part = rock;
            o.subdivisions = 3;
            o.material = mat_id(i == 3 ? B::SierraGraniteMossy : B::SierraGranite);
            Prototype p;
            p.name = "Granite boulder";
            p.meshes.push_back(geom_ops::make_displaced_rock(seed.child("boulder", i), Vec3(1), o));
            g[i] = repeated(std::move(p));
        }
        for (int i = 0; i < 70; i++) {
            Rng r(seed.child("kerb", i));
            float t = kTwoPi * i / 70 + r.range(-.03f, .03f), out = R + 4.45f + r.normal(0, .16f);
            float size = r.range(.13f, .34f) * (r.chance(.13f) ? 1.9f : 1), yaw = r.uniform() * kTwoPi, sq = r.range(.65f, .95f);
            int kind = r.range_int(0, 3);
            if (std::abs(std::remainder(t - entry, kTwoPi)) < .15f || r.chance(.18f)) continue;
            g[kind].add(at(radial(t) * out + Z * (size * .22f)) * Mat4::rotation_z(yaw) * Mat4::scale({size, size * sq, size * .72f}));
        }
        for (auto& q : g) place(std::move(q));
    }

    void build() {
        footing = cast;
        building();
        skinning();
        telescope();
        catwalk();
        helix();
        vestibule();
        services();
        boulders();
        place(std::move(fixings));
        apron();
        float half = R + 3.9f;
        yard({}, {half, half, 2}, stone, grass, 7500, 260, [&](Vec3 p, float m) {
            float d = length(Vec2{p.x, p.y});
            Vec3 e = Mat4::rotation_z(-entry).transform_point(p);
            return d < R + .56f + m || d > R + 5.4f || (e.x > R && e.x < R + 5.9f && std::abs(e.y) < 1.4f + m);
        });
        auto& hint = asset.terrain_hint;
        hint.ground_material = mat_id(B::SierraSoil);
        hint.accent_material = mat_id(B::SierraSoil);
        hint.relief_amplitude = .55f;
        hint.grass_density = .3f;
        hint.preferred_target_z = wall;
        hint.preferred_camera_dist = 3.2f * R;
        seal();
        asset.estimated_mass_kg = 2380 * kTwoPi * R * .25f * (plinth + .7f) + 95000 * k * k + 14500 * k * k;
    }
};

bool generate(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out = {};
    out.asset_name = "astronomical_observatory_dome";
    out.category = "structure.monitoring";
    Observatory site{out, seed, env, params};
    site.build();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("astronomical_observatory_dome", "structure.monitoring",
                    "Mountain observatory with a rotating shuttered dome, telescope and perimeter catwalk",
                    generate)
