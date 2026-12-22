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

struct EarthStation : Site {
    using Site::Site;
    float D0 = clampf(params.get_float("diameter", 11), 7, 18);
    float R = D0 * .5f, k = R / 5.5f, focus = .38f * D0;
    float el = deg_to_rad(clampf(params.get_float("elevation", 47), 8, 88));
    float az = deg_to_rad(params.get_float("azimuth", 103));
    float hub = 1.02f * k, back = 1.95f * k, trunnion = 6.05f * k, deck = .46f, slewing = 3.2f * k;

    PartId face = asset.register_part("Reflector panels", "telecom.reflector");
    PartId truss = asset.register_part("Radial backup structure", "telecom.backup_structure");
    PartId legs = asset.register_part("Quadrupod", "telecom.feed_support");
    PartId sub = asset.register_part("Cassegrain subreflector", "telecom.subreflector");
    PartId feed = asset.register_part("Feed cone and horn", "telecom.feed");
    PartId mount = asset.register_part("Elevation over azimuth mount", "telecom.pedestal");
    PartId gear = asset.register_part("Drive gearing", "telecom.drive");
    PartId weight = asset.register_part("Counterweights", "telecom.counterweight");
    PartId access = asset.register_part("Ladder and service platform", "structure.access");
    PartId cable = asset.register_part("Waveguide and cable", "telecom.cable");
    PartId hut = asset.register_part("Transmitter shelter", "building.equipment_shelter");
    PartId slab = asset.register_part("Octagonal foundation", "structure.foundation");
    PartId stone = asset.register_part("Gravel pad", "ground.gravel");
    PartId grass = asset.register_part("Margin grass", "vegetation.grass");

    MaterialId white = finish("diffuse_reflector_white", Vec3{.66f, .665f, .64f} * (1 - .1f * old), .62f, .62f);
    MaterialId panelBack = finish("panel_back_primer", {.4f, .41f, .4f}, .4f, .6f);
    MaterialId enamel = finish("mount_white_enamel", Vec3{.58f, .585f, .565f} * (1 - .08f * old), .56f, .42f);
    MaterialId steelGrey = finish("machinery_grey", {.2f, .215f, .22f}, .22f, .48f);
    MaterialId teeth = finish("greased_gear_steel", {.12f, .112f, .1f}, .13f, .36f, .8f, D::CorrugatedMetal, 20, .02f);
    MaterialId teflon = finish("ptfe_feed_window", {.7f, .69f, .64f}, .7f, .35f);
    MaterialId gasket = finish("panel_joint_sealant", {.07f, .07f, .068f}, .08f, .8f);
    MaterialId shelterSkin = finish("aggregate_shelter_panel", {.36f, .33f, .27f}, .38f, .85f, 0, D::StuccoTrowel, 60, .1f);
    InstanceGroup fixings = bolts(mount, .026f);
    CurveSet flex;

    Vec3 bore = radial(az) * std::cos(el) + Z * std::sin(el);
    Vec3 dx = normalize(cross(Z, bore)), dy = cross(bore, dx);
    Vec3 axle = Z * trunnion;
    // Dish frame: vertex at the origin, +Z along the beam, +X on the elevation axis.
    Mat4 dish = Mat4::from_basis(dx, dy, bore, axle + bore * back);
    // Mount frame: +Y under the beam, sharing the elevation axis.
    Mat4 yoke = Mat4::from_basis(-dx, radial(az), Z, {});

    float sag(float r) const { return r * r / (4 * focus); }
    Vec3 paraboloid(float r, float a, float lift = 0) const {
        Vec3 n = normalize(Z - radial(a) * (r / (2 * focus)));
        return radial(a) * r + Z * sag(r) + n * lift;
    }

    void bolt(const Shop& a, Vec3 p, Vec3 n, float size = 1) {
        InstanceState st;
        st.part_override = a.part;
        fixings.add(a.frame * facing(p, n) * Mat4::scale(size), st);
    }

    // Stretch-formed sheets carry a folded return edge. The open joint
    // between returns is what draws the ring and gore pattern from orbit.
    void reflector() {
        auto a = shop("Reflector", face, dish);
        std::array<float, 5> ring{.6f * k, 1.92f * k, 3.18f * k, 4.38f * k, R};
        std::array<int, 4> count{12, 24, 24, 48};
        constexpr float gap = .009f;
        for (int j = 0; j < 4; j++)
            for (int i = 0; i < count[j]; i++) {
                Rng r(seed.child("panel", j).child(i));
                float set = r.normal(0, .0011f), tilt = r.normal(0, .0012f);
                bool replaced = r.chance(.05f * old);
                float tint = replaced ? .55f : r.range(-.34f, .2f);
                float a0 = kTwoPi * i / count[j], a1 = kTwoPi * (i + 1) / count[j];
                float r0 = ring[j] + gap, r1 = ring[j + 1] - (j < 3 ? gap : 0);
                int nu = j < 2 ? 6 : 5, nv = 6;
                auto point = [&](float u, float v, float lift) {
                    float rr = lerpf(r0, r1, v), pad = gap / rr;
                    return paraboloid(rr, lerpf(a0 + pad, a1 - pad, u), lift + set + tilt * (2 * u - 1));
                };
                Mesh m;
                m.default_material = white;
                m.default_part = face;
                auto sheet = [&](float lift, bool flip, MaterialId mat) {
                    uint32_t base = m.positions.size();
                    for (int v = 0; v <= nv; v++)
                        for (int u = 0; u <= nu; u++) {
                            m.positions.push_back(point(float(u) / nu, float(v) / nv, lift));
                            m.uvs.push_back({float(u) / nu, float(v) / nv});
                            SurfaceAttrs t;
                            // Dust settles toward the low rim and washes along the gores.
                            float low = saturate(.5f - .5f * m.positions.back().y / R);
                            t.drip_factor = flip ? 0 : saturate(wear * (.15f + .55f * low * low));
                            m.attrs.push_back(t);
                            if (u == nu || v == nv) continue;
                            uint32_t q = base + v * (nu + 1) + u, w = q + nu + 1;
                            if (flip) m.indices.insert(m.indices.end(), {q, q + 1, w + 1, q, w + 1, w});
                            else m.indices.insert(m.indices.end(), {q, w + 1, q + 1, q, w, w + 1});
                            m.face_materials.insert(m.face_materials.end(), 2, mat);
                        }
                };
                sheet(0, false, white);
                sheet(-.004f, true, panelBack);
                a.add(m, tint);
                auto fold = [&](auto edge, int n) {
                    for (int s = 0; s < n; s++) {
                        float t0 = float(s) / n, t1 = float(s + 1) / n;
                        a.polygon({edge(t0, 0.f), edge(t0, -.055f), edge(t1, -.055f), edge(t1, 0.f)}, gasket);
                        a.polygon({edge(t1, 0.f), edge(t1, -.055f), edge(t0, -.055f), edge(t0, 0.f)}, gasket);
                    }
                };
                fold([&](float t, float z) { return point(0, t, z); }, 3);
                fold([&](float t, float z) { return point(1, t, z); }, 3);
                fold([&](float t, float z) { return point(t, 0, z); }, nu);
                if (j < 3) fold([&](float t, float z) { return point(t, 1, z); }, nu);
                for (float u : {.12f, .88f})
                    for (float v : {.08f, .92f}) bolt(a, point(u, v, .001f), Z, .42f);
            }
        // Rolled rim channel ties the outer edge.
        for (int i = 0; i < 96; i++) {
            float a0 = kTwoPi * i / 96, a1 = kTwoPi * (i + 1) / 96;
            a.beam(paraboloid(R + .012f, a0, -.03f), paraboloid(R + .012f, a1, -.03f), .03f, .075f, enamel);
        }
        if (env.snow_load > .05f) drift(a);
    }

    // Wet snow slides down the bowl and lodges against the lower rim.
    void drift(const Shop& a) {
        Mesh m;
        m.default_part = face;
        m.default_material = finish("bowl_snow", {.83f, .85f, .88f}, .74f, .85f, 0, D::SnowSparkle, 60, .15f);
        constexpr int nu = 40, nv = 14;
        for (int v = 0; v <= nv; v++)
            for (int u = 0; u <= nu; u++) {
                float s = 2.f * u / nu - 1, t = float(v) / nv;
                float ang = -kHalfPi + s * .85f, reach = env.snow_load * .46f * R * std::sqrt(std::max(0.f, 1 - s * s));
                float r = R - .02f - reach * (1 - t);
                float depth = .22f * env.snow_load * std::sin(kPi * t) * (1 - s * s);
                m.positions.push_back(paraboloid(r, ang, depth * (1 + .3f * gradient_noise(Vec3{s * 5, t * 4, 2})) + .002f));
                m.uvs.push_back({s, t});
                if (u == nu || v == nv) continue;
                uint32_t q = v * (nu + 1) + u, w = q + nu + 1;
                m.indices.insert(m.indices.end(), {q, q + 1, w + 1, q, w + 1, w});
            }
        geom_ops::compute_tangents(m);
        a.add(m);
    }

    void backup() {
        auto a = shop("Hub", truss, dish);
        auto rim = a;
        rim.drum(-1.2f * k, .02f, hub, hub, enamel, 48);
        for (float z : {-1.2f * k, -.62f * k, -.05f}) rim.drum(z - .03f, z + .03f, hub + .07f, hub + .07f, enamel, 48);
        for (int i = 0; i < 24; i++) {
            float t = kTwoPi * (i + .5f) / 24;
            bolt(a, radial(t) * (hub + .045f) - Z * (1.17f * k), Z);
        }
        std::array<float, 5> node{hub, 1.92f * k, 3.18f * k, 4.38f * k, R - .12f};
        auto top = [&](int i, float t) { return paraboloid(node[i], t, -.12f); };
        auto low = [&](int i, float t) {
            float u = (node[i] - hub) / (node[4] - hub);
            return radial(t) * node[i] + Z * lerpf(-1.13f * k, sag(node[4]) - .3f * k, u);
        };
        Prototype p;
        auto rib = prototype(p, "Radial truss", truss);
        for (int i = 0; i < 4; i++) {
            rib.beam(top(i, 0), top(i + 1, 0), .05f, .075f, enamel, .004f);
            rib.beam(low(i, 0), low(i + 1, 0), .06f, .06f, enamel, .004f);
            rib.beam(low(i, 0), top(i + 1, 0), .036f, .036f, enamel);
            rib.beam(low(i + 1, 0), top(i + 1, 0), .036f, .036f, enamel);
            Vec3 g = low(i + 1, 0);
            if (i < 3) rib.box(g, {.2f, .012f, .16f}, zinc);
            for (float s : sides) rib.tube(top(i + 1, 0), paraboloid(node[i + 1] + s * .05f, 0, -.005f), .012f, zinc, 6);
        }
        auto ribs = repeated(std::move(p));
        for (int i = 0; i < 24; i++) ribs.add(dish * Mat4::rotation_z(kTwoPi * i / 24));
        place(std::move(ribs));
        for (int i = 0; i < 24; i++) {
            float t0 = kTwoPi * i / 24, t1 = kTwoPi * (i + 1) / 24;
            for (int j = 1; j < 5; j++) {
                a.tube(top(j, t0), top(j, t1), .024f, enamel);
                if (j < 4) a.tube(low(j, t0), low(j, t1), .021f, enamel);
            }
            int j = i % 2 ? 1 : 2;
            a.tube(low(j, t0), low(j + 1, t1), .017f, zinc, 6);
            a.tube(low(j + 1, t0), low(j, t1), .017f, zinc, 6);
        }
    }

    void optics() {
        float zs = focus - .15f * D0 * .38f, rs = .66f * k;
        auto a = shop("Subreflector", sub, dish);
        // Convex hyperboloid facing the bowl, closed by a spun rear cone.
        std::vector<Vec2> profile;
        for (int i = 0; i <= 14; i++) {
            float r = rs * i / 14;
            profile.push_back({r, zs + .34f * r * r / k});
        }
        float lip = profile.back().y;
        for (Vec2 q : {Vec2{rs + .015f, lip + .01f}, Vec2{rs + .015f, lip + .05f}, Vec2{rs * .86f, lip + .11f * k},
                       Vec2{rs * .42f, lip + .27f * k}, Vec2{rs * .3f, lip + .29f * k}, Vec2{rs * .3f, lip + .4f * k},
                       Vec2{0, lip + .4f * k}})
            profile.push_back(q);
        for (size_t i = 1; i < profile.size(); i++) {
            Vec2 p = profile[i - 1], q = profile[i];
            if (i <= 14) {
                Mesh m;
                m.default_material = white;
                m.default_part = sub;
                for (int j = 0; j <= 56; j++)
                    for (Vec2 v : {p, q}) {
                        Vec3 d = radial(kTwoPi * j / 56);
                        m.positions.push_back(d * v.x + Z * v.y);
                        m.normals.push_back(normalize(d * (.68f * v.x / k) - Z));
                        m.uvs.push_back({float(j) / 56, v.x});
                        uint32_t b = 2 * j;
                        if (j < 56 && v.x == q.x) m.indices.insert(m.indices.end(), {b, b + 2, b + 3, b, b + 3, b + 1});
                    }
                // Wind the sheet to face the main reflector.
                Vec3 n = cross(m.positions[2] - m.positions[1], m.positions[3] - m.positions[1]);
                if (n.z > 0)
                    for (size_t f = 0; f < m.indices.size(); f += 3) std::swap(m.indices[f + 1], m.indices[f + 2]);
                geom_ops::compute_tangents(m);
                a.add(m);
            } else if (q.y - p.y > .001f)
                a.drum(p.y, q.y, p.x, q.x, enamel, 56);
        }
        // Positioner struts and aviation light behind the subreflector.
        a.drum(lip + .4f * k, lip + .52f * k, .05f, .05f, zinc, 12);
        a.drum(lip + .52f * k, lip + .66f * k, .065f, .05f, red, 16);
        auto q = shop("Quadrupod", legs, dish);
        for (int i = 0; i < 4; i++) {
            float t = kPi * (.25f + .5f * i);
            Vec3 foot = paraboloid(3.18f * k, t, .02f), head = radial(t) * (rs * .8f) + Z * (lip + .17f * k);
            Vec3 along = head - foot, side = normalize(cross(Z, radial(t))), deep = normalize(cross(along, side));
            // Streamlined box legs keep the aperture shadow narrow.
            auto section = [&](Vec3 c, float w, float h) {
                std::vector<Vec3> s;
                for (Vec2 v : {Vec2{-.5f, -.28f}, Vec2{-.18f, -.5f}, Vec2{.18f, -.5f}, Vec2{.5f, -.28f}, Vec2{.5f, .28f},
                               Vec2{.18f, .5f}, Vec2{-.18f, .5f}, Vec2{-.5f, .28f}})
                    s.push_back(c + side * (v.x * w) - deep * (v.y * h));
                return s;
            };
            auto s0 = section(foot, .085f * k, .2f * k), s1 = section(head, .07f * k, .13f * k);
            if (dot(cross(s0[1] - s0[0], s1[0] - s0[0]), s0[0] - foot) < 0) {
                std::reverse(s0.begin(), s0.end());
                std::reverse(s1.begin(), s1.end());
            }
            q.loft(s0, s1, enamel, true, true);
            Vec3 n = paraboloid(3.18f * k, t, 1) - paraboloid(3.18f * k, t);
            q.local(facing(foot, n)).box({}, {.3f * k, .3f * k, .025f}, zinc, .004f);
            for (float u : sides)
                for (float v : sides) {
                    auto f = Basis::from_normal(n);
                    bolt(q, foot + (f.tangent * u + f.bitangent * v) * (.115f * k) + n * .012f, n, .7f);
                }
        }
        if (params.get_float("tie_rods", 1) > .5f)
            for (int i = 0; i < 4; i++) {
                float t0 = kPi * (.25f + .5f * i), t1 = t0 + kHalfPi;
                auto station = [&](float t) {
                    return lerp(paraboloid(3.18f * k, t, .02f), radial(t) * (rs * .8f) + Z * (lip + .17f * k), .6f);
                };
                q.tube(station(t0), station(t1), .009f, zinc, 6);
            }
        // Multi-flare feed: conical housing, cooled collar and corrugated horn.
        auto h = shop("Feed", feed, dish);
        h.drum(-.02f, .05f, .64f * k, .64f * k, zinc, 48);
        h.drum(.05f, 1.18f * k, .56f * k, .36f * k, enamel, 48);
        h.drum(1.18f * k, 1.24f * k, .42f * k, .42f * k, zinc, 48);
        h.drum(1.24f * k, 1.7f * k, .2f * k, .31f * k, enamel, 40);
        for (int i = 0; i < 5; i++) {
            float z = (1.3f + .08f * i) * k, r = lerpf(.21f, .31f, .13f + .17f * i) * k;
            h.drum(z, z + .02f, r + .02f, r + .02f, zinc, 40);
        }
        h.drum(1.7f * k, 1.73f * k, .33f * k, .33f * k, zinc, 40);
        h.drum(1.73f * k, 1.745f * k, .27f * k, .26f * k, teflon, 40);
        for (int i = 0; i < 16; i++)
            bolt(h, radial(kTwoPi * i / 16) * (.6f * k) + Z * .05f, Z, .7f);
        h.box({0, -.5f * k, .55f * k}, {.34f * k, .12f * k, .42f * k}, zinc, .01f);
    }

    void pedestal() {
        auto base = shop("Foundation", slab, Mat4::rotation_z(kPi / 8));
        float r = 3.5f * k;
        base.loft(ngon(8, r + .12f, -.85f, 0), ngon(8, r + .12f, .02f, 0), footing);
        base.loft(ngon(8, r, .02f, 0), ngon(8, r, deck - .07f, 0), footing, false);
        base.loft(ngon(8, r, deck - .07f, 0), ngon(8, r - .08f, deck, 0), footing);
        // Raised grout ring under the base flange.
        base.drum(deck, deck + .05f, 1.86f * k, 1.82f * k, mat_id(B::WeatheredConcrete), 48);
        auto a = shop("Pedestal", mount, yoke);
        float z0 = deck + .05f;
        a.drum(z0, z0 + .06f, 1.76f * k, 1.76f * k, enamel, 64);
        a.drum(z0 + .06f, slewing - .42f, 1.42f * k, 1.12f * k, enamel, 64);
        a.drum(slewing - .42f, slewing - .3f, 1.12f * k, 1.36f * k, enamel, 64);
        a.drum(slewing - .3f, slewing - .22f, 1.4f * k, 1.4f * k, enamel, 64);
        for (int i = 0; i < 32; i++) {
            float t = kTwoPi * i / 32;
            Vec3 d = radial(t);
            bolt(a, d * (1.65f * k) + Z * (z0 + .06f), Z, 1.5f);
            if (i % 2 == 0) {
                // Gussets stiffen the flange between anchor pairs.
                Vec3 s = cross(Z, d) * .008f, in = d * (1.38f * k), out = d * (1.72f * k), z = Z * (z0 + .06f);
                Vec3 up = d * (1.375f * k) + Z * (z0 + .34f);
                a.polygon({in + z + s, out + z + s, up + s}, enamel);
                a.polygon({up - s, out + z - s, in + z - s}, enamel);
                a.polygon({out + z - s, out + z + s, up + s, up - s}, enamel);
            }
        }
        // Personnel hatch into the cable wrap.
        auto door = a.local(Mat4::rotation_z(kPi) * Mat4::translation({0, 1.32f * k, 1.55f}));
        door.box({}, {.74f, .16f, 1.55f}, enamel, .03f);
        door.box({0, .085f, 0}, {.62f, .02f, 1.42f}, white, .008f);
        for (float z : {-.5f, .5f}) door.box({-.32f, .1f, z}, {.05f, .03f, .13f}, zinc, .005f);
        door.tube({.23f, .13f, -.1f}, {.23f, .13f, .1f}, .012f, zinc);
        door.box({.3f, -.02f, -.86f}, {.9f, .42f, .05f}, zinc);

        auto g = shop("Azimuth gear", gear, yoke);
        g.drum(slewing - .22f, slewing - .06f, 1.44f * k, 1.44f * k, teeth, 96);
        Prototype tooth;
        prototype(tooth, "Gear tooth", gear).box({}, {.09f, .046f * k, .13f}, teeth, .008f);
        auto cogs = repeated(std::move(tooth));
        for (int i = 0; i < 96; i++) {
            float t = kTwoPi * i / 96;
            cogs.add(yoke * Mat4::rotation_z(t) * at({1.47f * k, 0, slewing - .14f}));
        }
        // Twin anti-backlash drives hang from the turntable onto the ring gear.
        for (float s : sides) {
            auto m = g.local(at({s * 1.18f * k, -1.32f * k, slewing}));
            m.drum(-.24f, -.02f, .15f, .15f, teeth, 24);
            m.drum(-.5f, -.24f, .22f, .22f, steelGrey, 24);
            m.drum(-1.0f, -.5f, .15f, .15f, steelGrey, 24);
            for (int i = 0; i < 12; i++)
                m.local(Mat4::rotation_z(kTwoPi * i / 12)).box({.16f, 0, -.74f}, {.03f, .01f, .42f}, steelGrey);
            m.drum(-1.09f, -1.0f, .16f, .13f, dark, 24);
        }

        // Turntable and tapered fabricated arms.
        float t0 = slewing - .06f, t1 = slewing + .42f * k, inside = 1.17f * k, thick = .42f * k;
        a.box({0, -.12f * k, (t0 + t1) / 2}, {2 * (inside + thick), 2.7f * k, t1 - t0}, enamel, .05f);
        for (float s : sides) {
            float x0 = s * inside, x1 = s * (inside + thick);
            if (s < 0) std::swap(x0, x1);
            auto ring = [&](float z, float y0, float y1) {
                return std::vector<Vec3>{{x0, y0, z}, {x1, y0, z}, {x1, y1, z}, {x0, y1, z}};
            };
            float top = trunnion + .5f * k;
            a.loft(ring(t1 - .01f, -1.3f * k, 1.05f * k), ring(trunnion - .5f * k, -.5f * k, .5f * k), enamel, false);
            a.loft(ring(trunnion - .5f * k, -.5f * k, .5f * k), ring(trunnion + .28f * k, -.5f * k, .5f * k), enamel, false);
            a.loft(ring(trunnion + .28f * k, -.5f * k, .5f * k), ring(top, -.26f * k, .26f * k), enamel);
            Vec3 c{s * (inside + thick), 0, trunnion};
            a.tube(c - X * (s * thick * 1.25f), c + X * (s * .1f), .37f * k, enamel, 40);
            a.tube(c + X * (s * .1f), c + X * (s * .17f), .3f * k, steelGrey, 40);
            for (int i = 0; i < 10; i++) {
                float t = kTwoPi * i / 10;
                bolt(a, c + X * (s * .1f) + (Y * std::cos(t) + Z * std::sin(t)) * (.335f * k), X * s, .8f);
            }
            for (float z : {.45f, .95f, 1.45f})
                a.box({s * (inside + thick + .012f), 0, t1 + z * k}, {.024f, (1.95f - .72f * z) * k, .03f}, enamel);
            a.box({s * (inside + thick + .06f), -.72f * k, t1 + .32f * k}, {.12f, .42f, .5f}, zinc, .015f);
        }
    }

    void elevationDrive() {
        // Tilting cradle between the trunnions and the reflector hub.
        auto a = shop("Elevation cradle", mount, dish);
        float w = 1.06f * k;
        a.box({0, 0, -back + .1f * k}, {2 * w, 1.42f * k, 1.4f * k}, enamel, .06f);
        a.drum(-1.32f * k, -1.18f * k, .95f * k, hub, enamel, 48);
        a.box({0, .715f * k, -back + .15f * k}, {1.1f * k, .02f, .8f * k}, white, .006f);
        // Split counterweights leave the sector gear a clear path.
        auto c = shop("Counterweights", weight, dish);
        for (float s : sides) {
            Vec3 p{s * .74f * k, 0, -back};
            c.box(p - Z * (.95f * k), {.24f * k, .62f * k, .9f * k}, enamel, .02f);
            for (int i = 0; i < 6; i++)
                c.box(p - Z * ((1.45f + .115f * i) * k), {.62f * k, 1.0f * k, .105f * k}, steelGrey, .012f,
                      i % 2 ? .12f : -.08f);
            for (float y : sides)
                c.tube(p + Y * (y * .36f * k) - Z * (1.36f * k), p + Y * (y * .36f * k) - Z * (2.16f * k), .025f, zinc);
        }
        auto g = shop("Elevation sector", gear, dish);
        float rs = 1.62f * k;
        // The rack spans horizon to zenith below the elevation axis.
        auto rim = [&](float t, float r) { return Vec3{0, std::cos(t) * r, std::sin(t) * r - back}; };
        float lo = -kPi + .25f, hi = lo + kHalfPi + .55f;
        Prototype tooth;
        prototype(tooth, "Rack tooth", gear).box({}, {.15f, .05f, .036f * k}, teeth, .006f);
        auto cogs = repeated(std::move(tooth));
        for (int i = 0; i < 44; i++) {
            float u0 = lerpf(lo, hi, i / 44.f), u1 = lerpf(lo, hi, (i + 1) / 44.f);
            for (float s : sides) {
                std::vector<Vec3> q{rim(u0, rs - .16f), rim(u0, rs), rim(u1, rs), rim(u1, rs - .16f)};
                for (auto& p : q) p.x = s * .075f;
                if (s < 0) std::reverse(q.begin(), q.end());
                g.polygon(q, steelGrey);
            }
            Vec3 h = X * .075f;
            g.polygon({rim(u0, rs) - h, rim(u1, rs) - h, rim(u1, rs) + h, rim(u0, rs) + h}, teeth);
            g.polygon({rim(u0, rs - .16f) + h, rim(u1, rs - .16f) + h, rim(u1, rs - .16f) - h, rim(u0, rs - .16f) - h}, steelGrey);
            float u = (u0 + u1) / 2;
            cogs.add(dish * at(rim(u, rs + .02f)) * Mat4::rotation_x(u));
        }
        for (float f : {.04f, .33f, .66f, .96f}) {
            float u = lerpf(lo, hi, f);
            g.beam(rim(u, .5f * k), rim(u, rs - .1f), .1f, .1f, steelGrey, .008f);
        }
        place(std::move(cogs));
        auto m = shop("Elevation gearbox", gear, yoke);
        // The pinion centre sits one addendum outside the rack's pitch arc.
        float y = -.62f * k, reach = rs + .16f, z = trunnion - std::sqrt(reach * reach - y * y) + .1f, foot = slewing + .4f * k;
        m.tube({-.3f, y, z - .1f}, {.3f, y, z - .1f}, .11f, teeth, 28);
        for (int i = 0; i < 12; i++)
            m.local(at({0, y, z - .1f}) * Mat4::rotation_x(kTwoPi * i / 12)).box({0, 0, .125f}, {.15f, .035f, .05f}, teeth, .005f);
        for (float s : sides) {
            m.box({s * .3f, y, z - .12f}, {.12f, .42f, .46f}, steelGrey, .02f);
            m.box({s * .3f, y, (foot + z - .3f) * .5f}, {.09f, .3f, z - .3f - foot}, steelGrey, .01f);
            m.box({s * .3f, y, foot + .03f}, {.2f, .52f, .05f}, steelGrey, .006f);
        }
        m.tube({.39f, y, z - .1f}, {.86f, y, z - .1f}, .16f, steelGrey, 24);
        m.tube({.86f, y, z - .1f}, {.94f, y, z - .1f}, .17f, dark, 24);
    }

    void platform() {
        auto a = shop("Service platform", access, yoke);
        float x0 = 1.62f * k, x1 = x0 + 1.05f, y0 = -1.45f * k, y1 = .5f * k, z = slewing + .1f;
        for (float x : {x0, x1}) a.beam({x, y0, z}, {x, y1, z}, .06f, .12f, zinc);
        for (float y : {y0, y1}) a.beam({x0, y, z}, {x1, y, z}, .06f, .12f, zinc);
        for (float y = y0 + .035f; y < y1; y += .06f) a.beam({x0, y, z + .055f}, {x1, y, z + .055f}, .006f, .032f, zinc);
        for (float y : {y0 + .2f, y1 - .2f}) a.beam({1.12f * k, y, slewing - .05f}, {x1 - .1f, y, z - .06f}, .07f, .07f, zinc);
        auto rail = [&](Vec3 p, Vec3 q) {
            int n = std::max(1, int(std::ceil(length(q - p) / 1.1f)));
            for (int i = 0; i <= n; i++) {
                Vec3 s = lerp(p, q, float(i) / n);
                a.tube(s, s + Z * 1.07f, .021f, yellow);
            }
            for (float h : {.55f, 1.07f}) a.tube(p + Z * h, q + Z * h, .021f, yellow);
            a.beam(p + Z * .08f, q + Z * .08f, .006f, .1f, yellow);
        };
        rail({x1, y0, z}, {x1, y1, z});
        rail({x0, y1, z}, {x1, y1, z});
        rail({x0, y0, z}, {x0 + .28f, y0, z});
        // Caged fixed ladder, tied off to the platform nosing.
        float lx = x1 - .36f, ly = y0 - .06f;
        for (float s : sides) a.beam({lx + s * .22f, ly, deck + .5f}, {lx + s * .22f, ly, z + 1.1f}, .012f, .06f, zinc);
        for (float h = deck + .62f; h < z; h += .3f) a.tube({lx - .22f, ly, h}, {lx + .22f, ly, h}, .011f, zinc, 6);
        if (z - deck > 3)
            for (float h = deck + 2.4f; h < z + 1.1f; h += .55f)
                for (int i = 0; i < 8; i++) {
                    auto hoop = [&](int j) {
                        float t = kPi * j / 8;
                        return Vec3{lx + .34f * std::cos(t), ly - .62f * std::sin(t), h};
                    };
                    a.beam(hoop(i), hoop(i + 1), .008f, .05f, yellow);
                }
    }

    void cables() {
        flex.name = "Elevation wrap cables";
        flex.type = CurveSet::CurveType::RoundBSpline;
        flex.material = dark;
        flex.part = cable;
        for (int i = 0; i < 9; i++) {
            Rng r(seed.child("wrap", i));
            float x = (i - 4) * .055f, slack = r.range(.35f, .62f), rad = r.range(.011f, .021f);
            Vec3 a = dish.transform_point({x, -.68f * k, -1.7f * k}), b = yoke.transform_point({-x, .35f * k, slewing + .43f * k});
            Vec3 fwd = radial(az) * (.42f * k);
            flex.add_strand({a, a + fwd * .5f - Z * .1f, lerp(a, b, .45f) + fwd * (1 + slack), lerp(a, b, .8f) + fwd * (.8f + slack), b + Z * .02f},
                            std::vector<float>(5, rad), r.range(-.4f, .4f));
        }
        for (float s : {.9f, -.35f}) {
            std::vector<Vec3> run;
            for (int i = 0; i <= 7; i++) run.push_back(dish.transform_point(paraboloid(lerpf(.66f, 3.1f, i / 7.f) * k, kPi / 4 + (s > 0 ? 0 : kPi), .03f)));
            flex.add_strand(run, std::vector<float>(run.size(), .014f), s);
        }
        asset.curves.push_back(std::move(flex));
    }

    Vec3 hutAt{-4.95f, -3.15f, 0};
    void shelter() {
        auto a = shop("Transmitter shelter", hut, at(hutAt));
        Vec3 size{3.0f, 4.4f, 2.75f};
        a.as(slab).box({0, 0, -.2f}, {size.x + .5f, size.y + .5f, .72f}, footing, .03f);
        a.box({0, 0, .16f + size.z / 2}, size, shelterSkin, .03f);
        a.box({0, 0, .16f + size.z + .05f}, {size.x + .16f, size.y + .16f, .13f}, white, .025f);
        for (float y : {-1.45f, 0.f, 1.45f})
            for (float s : sides) a.box({s * (size.x / 2 + .003f), y, 1.5f}, {.012f, .025f, size.z}, gasket);
        // Door and louvered intake look onto the mount.
        float f = size.x / 2;
        a.box({f + .02f, -.9f, 1.22f}, {.06f, 1.0f, 2.1f}, steelGrey, .01f);
        a.box({f + .05f, -.9f, 1.2f}, {.04f, .9f, 2.0f}, enamel, .008f);
        a.tube({f + .1f, -.54f, 1.1f}, {f + .1f, -.54f, 1.3f}, .013f, zinc);
        a.box({f + .3f, -.9f, 2.42f}, {.62f, 1.2f, .05f}, zinc, .008f);
        a.as(access).box({f + .55f, -.9f, .1f}, {.9f, 1.2f, .12f}, zinc, .006f);
        for (float s : sides) {
            auto ac = a.local(at({s * .62f, size.y / 2 + .33f, 1.45f}));
            ac.box({}, {.92f, .66f, 1.75f}, enamel, .03f);
            for (int i = 0; i < 12; i++) ac.box({0, .335f, -.72f + .062f * i}, {.78f, .02f, .03f}, steelGrey);
            ac.local(at({0, .33f, .42f}) * Mat4::rotation_x(-kHalfPi)).drum(0, .014f, .3f, .3f, dark, 28);
        }
        // Cable bridge with an ice shield from the shelter to the pedestal.
        auto t = shop("Ice bridge", cable);
        Vec3 p = hutAt + Vec3{size.x / 2, .8f, 2.2f}, q = normalize(Vec3{p.x, p.y, 0}) * (1.3f * k) + Z * 2.2f;
        Vec3 u = normalize(q - p), v = cross(Z, u);
        for (float s : sides) t.beam(p + v * (s * .24f), q + v * (s * .24f), .04f, .1f, zinc);
        int n = int(length(q - p) / .3f);
        for (int i = 0; i <= n; i++) {
            Vec3 c = lerp(p, q, float(i) / n);
            t.beam(c - v * .24f, c + v * .24f, .03f, .03f, zinc);
        }
        t.beam(p + Z * .32f, q + Z * .32f, .62f, .012f, zinc);
        for (int i = 0; i < 5; i++) t.tube(p + v * (.08f * (i - 2)) + Z * .04f, q + v * (.08f * (i - 2)) + Z * .04f, .022f, dark);
        for (float f2 : {.08f, .5f}) {
            Vec3 c = lerp(p, q, f2);
            c.z = 0;
            t.as(slab).local(at(c)).drum(-.4f, .06f, .2f, .2f, footing, 20);
            t.tube(c, c + Z * 2.5f, .045f, zinc, 12);
            t.beam(c + Z * 2.13f - v * .3f, c + Z * 2.13f + v * .3f, .05f, .05f, zinc);
        }
    }

    void build() {
        reflector();
        backup();
        optics();
        pedestal();
        elevationDrive();
        platform();
        cables();
        float half = 5.1f * k + 1.9f;
        if (params.get_float("shelter", 1) > .5f) shelter();
        place(std::move(fixings));
        // Lightning masts and bollards at the pad corners.
        auto b = shop("Bollards", access);
        for (float s : sides)
            for (float x : {s * 1.1f}) {
                b.as(slab).local(at({x, half - .7f, 0})).drum(-.4f, .03f, .19f, .19f, footing, 20);
                b.local(at({x, half - .7f, 0})).drum(0, 1.05f, .08f, .08f, yellow, 20);
                b.local(at({x, half - .7f, 0})).drum(1.05f, 1.09f, .08f, .035f, yellow, 20);
            }
        yard({-.7f, -.3f, 0}, {half, half - .2f, 2}, stone, grass, 5200, 300, [&](Vec3 p, float m) {
            bool pier = length(Vec2{p.x, p.y}) < 3.55f * k + m;
            return pier || (std::abs(p.x - hutAt.x) < 1.8f + m && std::abs(p.y - hutAt.y) < 2.9f + m);
        });
        auto& hint = asset.terrain_hint;
        hint.preferred_target_z = trunnion * .85f;
        hint.preferred_camera_dist = 22 * k;
        seal();
        asset.estimated_mass_kg = 19500 * k * k * k + 2400 * 26 * k * k;
    }
};

bool generate(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out = {};
    out.asset_name = "parabolic_satcom_dish_large";
    out.category = "structure.telecom";
    EarthStation station{out, seed, env, params};
    station.build();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("parabolic_satcom_dish_large", "structure.telecom",
                    "11 m Cassegrain earth station antenna on a geared elevation over azimuth mount",
                    generate)
