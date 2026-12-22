#include "sierra/geom_ops.hpp"
#include "sierra/plugin.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <string>
#include <utility>
#include <vector>

namespace {
using namespace sierra;
using B = BuiltinMaterial;
using D = MicroDetailType;
using Points = std::vector<Vec3>;
constexpr Vec3 X{1, 0, 0}, Y{0, 1, 0}, Z{0, 0, 1};
constexpr Vec4 kSoil{.094f, .064f, .038f, .149f};

Mat4 at(float x, float y, float z) {
    return Mat4::translation({x, y, z});
}
Vec4 mix(Vec4 a, Vec4 b, float t) {
    return a * (1 - t) + b * t;
}

// The surface faces dP/du x dP/dv.
template <class F> Mesh grid(int nx, int ny, MaterialId id, PartId part, F point) {
    Mesh m;
    m.default_material = id;
    m.default_part = part;
    for (int j = 0; j <= ny; j++)
        for (int i = 0; i <= nx; i++) {
            float u = float(i) / nx, v = float(j) / ny;
            SurfaceAttrs a;
            m.positions.push_back(point(u, v, a));
            m.attrs.push_back(a);
            m.uvs.push_back({u, v});
            if (i == nx || j == ny) continue;
            uint32_t k = j * (nx + 1) + i, b = k + nx + 1;
            m.indices.insert(m.indices.end(), {k, k + 1, b, b, k + 1, b + 1});
        }
    geom_ops::compute_tangents(m);
    return m;
}

// Catmull-Rom through the points, t in [0, 1].
Vec3 along(const Points &p, float t) {
    int n = int(p.size()) - 1;
    float s = clampf(t, 0, 1) * n;
    int i = std::min(int(s), n - 1);
    float f = s - i;
    Vec3 b = p[i], c = p[i + 1];
    Vec3 a = i ? p[i - 1] : b * 2 - c, d = i + 2 <= n ? p[i + 2] : c * 2 - b;
    return (b * 2 + (c - a) * f + (a * 2 - b * 5 + c * 4 - d) * (f * f) + (b * 3 - a - c * 3 + d) * (f * f * f)) * .5f;
}

// Stencil lettering, five columns by seven rows, most significant bit at the left.
std::array<uint8_t, 7> glyph(char c) {
    switch (c) {
    case 'C': return {15, 16, 16, 16, 16, 16, 15};
    case 'E': return {31, 16, 16, 30, 16, 16, 31};
    case 'F': return {31, 16, 16, 30, 16, 16, 16};
    case 'G': return {15, 16, 16, 19, 17, 17, 15};
    case 'H': return {17, 17, 17, 31, 17, 17, 17};
    case 'L': return {16, 16, 16, 16, 16, 16, 31};
    case 'M': return {17, 27, 21, 21, 17, 17, 17};
    case 'N': return {17, 25, 21, 19, 17, 17, 17};
    case 'O': return {14, 17, 17, 17, 17, 17, 14};
    case 'R': return {30, 17, 17, 30, 20, 18, 17};
    case 'S': return {15, 16, 16, 14, 1, 1, 30};
    case 'T': return {31, 4, 4, 4, 4, 4, 4};
    case 'W': return {17, 17, 17, 21, 21, 27, 17};
    case 'Y': return {17, 17, 10, 4, 4, 4, 4};
    default: return {};
    }
}

struct Frame {
    Mesh &m;
    PartId part;
    Mat4 xf{};
    Frame as(PartId id) const { return {m, id, xf}; }
    Frame local(Mat4 t) const { return {m, part, xf * t}; }
    Frame offset(float x, float y, float z) const { return local(at(x, y, z)); }

    void add(const Mesh &s, float tint = 0) const { geom_ops::append_mesh(m, s, xf, tint); }
    template <class F> void sheet(int nx, int ny, MaterialId id, F point, float tint = 0) const {
        add(grid(nx, ny, id, part, point), tint);
    }
    void box(Vec3 p, Vec3 size, MaterialId id, float bevel = .004f, float tint = 0) const {
        local(Mat4::translation(p)).add(geom_ops::make_beveled_box(size * .5f, bevel, id, part), tint);
    }
    void rod(Vec3 a, Vec3 b, float r, MaterialId id, int n = 10, float tint = 0, float taper = 1) const {
        Basis f = Basis::from_normal(b - a);
        local(Mat4::from_basis(f.tangent, f.bitangent, f.normal, a))
            .add(geom_ops::make_cylinder(r, r * taper, length(b - a), n, 1, id, part), tint);
    }
    // Rectangular section, width horizontal and height in the vertical plane of the member.
    void beam(Vec3 a, Vec3 b, float w, float h, MaterialId id, float bevel = .003f, float tint = 0) const {
        Vec3 x = normalize(b - a), y = std::abs(x.z) > .999f ? Y : normalize(cross(Z, x));
        local(Mat4::from_basis(x, y, cross(x, y), (a + b) * .5f))
            .box({}, {length(b - a), w, h}, id, bevel, tint);
    }
    // Profile knots are {radius, height}, walked up the outside and in over the top.
    void lathe(const std::vector<Vec2> &p, MaterialId id, int n = 32, bool smooth = false, float tint = 0) const {
        int spans = int(p.size()) - 1;
        auto ring = [&](float u, float s) {
            int i = std::min(int(s), spans - 1);
            float r = lerpf(p[i].x, p[i + 1].x, s - i), z = lerpf(p[i].y, p[i + 1].y, s - i);
            return Vec3{r * std::cos(u * kTwoPi), r * std::sin(u * kTwoPi), z};
        };
        if (smooth) return sheet(n, spans, id, [&](float u, float v, SurfaceAttrs &) { return ring(u, v * spans); }, tint);
        for (int i = 0; i < spans; i++)
            sheet(n, 1, id, [&](float u, float v, SurfaceAttrs &) { return ring(u, i + v); }, tint);
    }
    // Swept round section with a rotation-minimizing frame. Radius may vary along the run.
    template <class R> void hose(const Points &path, int sides, int rings, MaterialId id, R radius, float tint = 0) const {
        Vec3 axis{};
        sheet(sides, rings, id, [&](float u, float v, SurfaceAttrs &) {
            Vec3 dir = normalize(along(path, std::min(1.f, v + .002f)) - along(path, std::max(0.f, v - .002f)));
            if (!u) axis = v == 0 ? Basis::from_normal(dir).tangent : normalize(axis - dir * dot(axis, dir));
            return along(path, v) + (axis * std::cos(u * kTwoPi) + cross(dir, axis) * std::sin(u * kTwoPi)) * radius(v);
        }, tint);
    }
    void pipe(const Points &path, float r, MaterialId id, int sides = 8, int rings = 24, float tint = 0) const {
        hose(path, sides, rings, id, [=](float) { return r; }, tint);
    }
    // Centered lettering on any surface: map takes metres right and up from the center.
    template <class F> void text(const std::string &s, float height, MaterialId id, F map) const {
        float px = height / 7, left = -.5f * px * (6 * s.size() - 1);
        for (size_t k = 0; k < s.size(); k++) {
            auto rows = glyph(s[k]);
            for (int j = 0; j < 7; j++)
                for (int i = 0; i < 5; i++) {
                    if (!(rows[j] >> (4 - i) & 1)) continue;
                    int first = i;
                    while (i < 4 && (rows[j] >> (3 - i) & 1)) i++;
                    float x0 = left + px * (6 * k + first), x1 = left + px * (6 * k + i + 1);
                    float z = height * .5f - px * (j + 1);
                    sheet(1, 1, id, [&](float u, float v, SurfaceAttrs &) { return map(lerpf(x0, x1, u), z + px * v); });
                }
        }
    }
};

struct Finish {
    float metal = 0, coat = 0;
    D detail = D::LimeMortar;
    float scale = 24, bump = .05f;
};

struct Site {
    AssetGeometry &asset;
    Seed seed;
    const EnvState &env;
    const AssetParams &params;
    float wear = saturate(.55f * env.weathering + .45f * env.age), wet = saturate(env.moisture);
    Vec3 phase = Rng(seed.child("phase")).unit_sphere() * 23;

    Site(AssetGeometry &a, Seed s, const EnvState &e, const AssetParams &p) : asset(a), seed(s), env(e), params(p) {
        asset.meshes.reserve(64); // Frames keep references into this vector.
    }
    PartId part(const char *label, const char *semantic) { return asset.register_part(label, semantic); }
    Frame group(const char *name, PartId id, Mat4 xf = {}) {
        auto &m = asset.meshes.emplace_back();
        m.name = name;
        return {m, id, xf};
    }
    MaterialId finish(const char *name, Vec3 rgb, float nir, float rough, Finish f = {}) {
        auto m = asset.custom_materials.get(mat_id(f.metal > .3f ? B::GalvanizedSteel : B::DefaultNeutral));
        m.name = name;
        m.reflectance = Spectrum12::from_rgb_and_nir(rgb, nir);
        m.micro_detail = f.detail;
        m.bump_scale = f.scale;
        m.bump_strength = f.bump;
        m.roughness = rough;
        m.roughness_variation = .08f;
        m.metallic = f.metal;
        m.coat_weight = f.coat;
        m.moisture_darkening = .16f;
        m.weathering_tint = lerp(rgb, {.17f, .125f, .08f}, .62f);
        m.thermal_emissivity = f.metal > .3f ? .35f : .92f;
        m.density_kg_m3 = f.metal > .3f ? 2700 : 1200;
        return asset.custom_materials.register_material(m);
    }
    size_t repeat(Prototype p) {
        auto &g = asset.instances.emplace_back();
        g.prototype_index = asset.add_prototype(std::move(p));
        return asset.instances.size() - 1;
    }
    // Graded surface laid over the flattened pad. The color returns to the surrounding
    // soil and the skirt dives below it, so the edge has no visible seam.
    template <class F> void ground(PartId id, Vec2 half, float cell, float feather, F surface) {
        auto m = asset.custom_materials.get(mat_id(B::SierraSoil));
        m.name = "graded_ground";
        m.bump_scale = 34;
        MaterialId soil = asset.custom_materials.register_material(m);
        std::vector<Vec4> color;
        auto g = grid(int(2 * half.x / cell), int(2 * half.y / cell), soil, id, [&](float u, float v, SurfaceAttrs &a) {
            Vec3 p{(2 * u - 1) * half.x, (2 * v - 1) * half.y, 0};
            float edge = std::min(half.x - std::abs(p.x), half.y - std::abs(p.y));
            float reach = edge + 1.2f * fbm(phase + p * .7f, 4) * smoothstep(0, .9f, edge);
            float in = smoothstep(0, .9f, reach);
            Vec4 tone = kSoil;
            surface(p, a, tone);
            p.z = lerpf(-.05f, -.003f, smoothstep(0, .35f, edge)) + (p.z + .015f) * in;
            color.push_back(mix(kSoil, tone, smoothstep(.55f, .55f + feather, reach)));
            return p;
        });
        g.name = "Graded ground";
        g.vertex_albedo = std::move(color);
        asset.meshes.push_back(std::move(g));
    }
    template <class F> void stones(PartId id, Vec2 half, int count, float largest, F height) {
        std::array<size_t, 5> kinds;
        for (int i = 0; i < 5; i++) {
            Prototype p;
            p.name = "Loose stone";
            RockOptions o;
            o.subdivisions = 1;
            o.part = id;
            o.material = mat_id(i % 2 ? B::GravelRoad : B::SierraGranite);
            p.meshes.push_back(geom_ops::make_displaced_rock(seed.child("stone shape", i), Vec3(1), o));
            kinds[i] = repeat(std::move(p));
        }
        for (int i = 0; i < count; i++) {
            Rng r(seed.child("stone", i));
            float x = r.range(-half.x, half.x), y = r.range(-half.y, half.y);
            float size = .006f + largest * std::pow(r.uniform(), 3.5f), yaw = r.range(0, kTwoPi);
            float sy = size * r.range(.55f, .95f), sz = size * r.range(.4f, .7f);
            float shade = r.range(.45f, 1.1f);
            float z = height(x, y);
            if (z < -.5f) continue;
            InstanceState st;
            st.tint_scale = Vec3{1, .93f, .84f} * shade;
            st.nir_scale = shade;
            asset.instances[kinds[r.range_int(0, 4)]].add(at(x, y, z + sz * .25f) * Mat4::rotation_z(yaw) *
                                                              Mat4::scale({size, sy, sz}), st);
        }
    }
    void finalize(float mass, Vec2 pad) {
        CutoutVolume cut;
        cut.half_extents = {pad.x, pad.y, 1};
        cut.blend_width = 3.5f;
        asset.cutouts.push_back(cut);
        // Hold raw terrain below the graded surface so its ruts and hollows stay open.
        cut.kind = CutoutVolume::Kind::ChannelTrough;
        cut.half_extents = {pad.x - 1, pad.y - 1, 1};
        cut.target_z = -.16f;
        cut.blend_width = .5f;
        asset.cutouts.push_back(cut);
        asset.estimated_mass_kg = mass;
        geom_ops::populate_surface_attrs(asset);
        asset.bounds = geom_ops::compute_asset_bounds(asset);
    }
};

struct CellTrailer : Site {
    using Site::Site;
    static constexpr float deck = .66f, wide = 1.1f;       // floor height, shelter half width
    static constexpr float back = -2.95f, front = .45f;    // shelter ends, tongue toward +X
    static constexpr float mast_x = 1.02f, tire = .345f;
    static constexpr std::array<float, 2> axles{-1.82f, -1.02f};
    float tall = clampf(params.get_float("mast_height", 16), 8, 22);

    PartId shell = part("Equipment shelter", "vehicle.body");
    PartId trim = part("Extrusions and fixtures", "vehicle.trim");
    PartId chassis = part("Trailer chassis", "vehicle.chassis");
    PartId rubber = part("Tires", "vehicle.tire");
    PartId rim = part("Wheels", "vehicle.wheel");
    PartId lamp = part("Lamps and reflectors", "vehicle.lamp");
    PartId legs = part("Outrigger stabilizers", "vehicle.outrigger");
    PartId cabinet = part("Tongue generator", "equipment.generator");
    PartId tank = part("Propane cylinders", "equipment.fuel_tank");
    PartId hvac = part("Wall-pack air conditioners", "equipment.hvac");
    PartId mast = part("Telescoping lattice mast", "tower.mast");
    PartId antenna = part("Sector antennas", "tower.antenna");
    PartId dish = part("Microwave backhaul", "tower.microwave");
    PartId guy = part("Guy lines and anchors", "tower.guy");
    PartId cable = part("Feeder cables", "tower.cable");
    PartId cribbing = part("Timber cribbing and cones", "equipment.ground_support");
    PartId earth = part("Gravel hardstand", "ground.gravel");
    PartId rock = part("Loose gravel", "ground.gravel");

    MaterialId white = finish("trailer_white", lerp({.65f, .655f, .635f}, {.55f, .54f, .49f}, saturate(env.age) * .5f), .64f, .33f, {.coat = .4f, .detail = D::CorrugatedMetal, .scale = 34, .bump = .02f});
    MaterialId alloy = finish("mill_aluminum", {.48f, .485f, .48f}, .5f, .38f, {.metal = .8f, .detail = D::CorrugatedMetal, .scale = 40, .bump = .05f});
    MaterialId zinc = mat_id(B::GalvanizedSteel);
    MaterialId steel = finish("bright_steel", {.5f, .5f, .49f}, .52f, .22f, {.metal = .92f});
    MaterialId black = finish("chassis_black", {.017f, .017f, .018f}, .035f, .45f, {.coat = .15f});
    MaterialId tread = finish("tire_rubber", {.03f, .029f, .028f}, .045f, .88f, {.scale = 60, .bump = .15f});
    MaterialId radome = finish("antenna_radome", {.6f, .605f, .585f}, .61f, .48f, {.scale = 70, .bump = .02f});
    MaterialId gray = finish("radio_gray", {.33f, .335f, .33f}, .36f, .5f);
    MaterialId beige = finish("generator_beige", {.43f, .395f, .3f}, .48f, .42f, {.coat = .25f});
    MaterialId blue = finish("stripe_blue", {.013f, .06f, .24f}, .16f, .3f, {.coat = .5f});
    MaterialId red = finish("lamp_red", {.42f, .009f, .008f}, .4f, .2f, {.coat = .7f});
    MaterialId amber = finish("lamp_amber", {.66f, .2f, .005f}, .5f, .2f, {.coat = .7f});
    MaterialId yellow = finish("safety_yellow", {.64f, .4f, .015f}, .6f, .5f);
    MaterialId orange = finish("signal_orange", {.63f, .11f, .008f}, .6f, .48f);
    MaterialId dark = finish("louver_shadow", {.02f, .021f, .022f}, .035f, .7f);
    MaterialId timber = mat_id(B::WeatheredTimber);

    void running_gear() {
        Frame f = group("Chassis", chassis);
        for (float s : {-1.f, 1.f}) {
            f.beam({back, s * .78f, .53f}, {1.62f, s * .78f, .53f}, .06f, .15f, black, .008f);
            // A-frame tongue converges on the coupler.
            f.beam({1.35f, s * .78f, .52f}, {3.28f, s * .06f, .5f}, .06f, .13f, black, .008f);
            f.box({(back + front) * .5f, s * (wide + .005f), deck - .045f}, {front - back + .02f, .05f, .11f}, alloy, .006f);
            f.box({1.02f, s * (wide - .03f), deck - .03f}, {1.12f, .05f, .08f}, alloy, .006f);
        }
        for (int i = 0; i < 9; i++) f.beam({back + .12f + i * .55f, -.78f, .53f}, {back + .12f + i * .55f, .78f, .53f}, .05f, .1f, black, .004f);
        f.box({(back + front) * .5f, 0, deck - .02f}, {front - back - .05f, 2 * wide - .06f, .05f}, black);
        // Checker plate working deck around the mast base.
        f.box({1.05f, 0, deck - .012f}, {1.14f, 2 * wide - .1f, .012f}, alloy, .002f);
        for (int i = 0; i < 17; i++)
            for (int j = 0; j < 31; j++)
                f.local(at(.52f + i * .066f, -1 + j * .0665f, deck - .005f) * Mat4::rotation_z((i + j) & 1 ? .78f : -.78f)).box({}, {.032f, .008f, .004f}, alloy, .0015f);
        // Two-inch ball coupler, safety chains and tongue jack.
        f.box({3.33f, 0, .5f}, {.22f, .12f, .09f}, black, .012f);
        f.hose({{3.4f, 0, .5f}, {3.48f, 0, .515f}, {3.57f, 0, .5f}, {3.6f, 0, .47f}}, 14, 14, steel, [](float v) { return .042f + .016f * std::sin(kPi * v); });
        f.box({3.45f, 0, .57f}, {.12f, .025f, .04f}, steel, .008f);
        f.rod({3.05f, 0, .03f}, {3.05f, 0, 1.02f}, .032f, zinc, 14);
        f.rod({3.05f, 0, .34f}, {3.05f, 0, .8f}, .042f, black, 14);
        f.offset(3.05f, 0, 0).lathe({{.12f, .035f}, {.12f, .05f}, {.04f, .07f}}, zinc, 20);
        f.pipe({{3.05f, 0, 1.03f}, {3.05f, .1f, 1.05f}, {3.05f, .17f, 1.05f}, {3.05f, .18f, 1.13f}}, .011f, steel, 7, 16);
        for (float s : {-1.f, 1.f}) {
            Points chain;
            for (int i = 0; i <= 9; i++) chain.push_back({3.2f + .035f * i, s * (.08f + .016f * i), .44f - .32f * std::sin(kPi * i / 9.f * .8f)});
            f.hose(chain, 7, 120, steel, [](float v) { return .0065f + .0035f * std::abs(std::sin(v * 60)); });
        }
        for (int k = 0; k < 2; k++) {
            f.rod({axles[k], -.98f, tire - .02f}, {axles[k], .98f, tire - .02f}, .042f, black, 14);
            for (float s : {-1.f, 1.f}) {
                Points leaf;
                for (int i = 0; i <= 6; i++) leaf.push_back({axles[k] - .33f + .11f * i, s * .78f, .4f - .08f * std::sin(kPi * i / 6.f)});
                for (int i = 0; i < 3; i++) f.pipe({leaf[i], leaf[2] - Z * (.012f * i), leaf[4] - Z * (.012f * i), leaf[6 - i]}, .016f, mat_id(B::RustedSteel), 6, 20);
                wheel(f.offset(axles[k], s * 1.01f, tire - .012f).local(Mat4::rotation_x(-s * kHalfPi)), seed.child("tire", 2 * k + (s > 0)));
            }
        }
        // Teardrop fenders bridge both wheels, with stepped backing plates.
        for (float s : {-1.f, 1.f}) {
            auto arch = [&](float u) {
                float mid = (axles[0] + axles[1]) * .5f, reach = .86f, x = -std::cos(u * kPi);
                return Vec3{mid + reach * std::copysign(std::pow(std::abs(x), .75f), x), 0, .32f + .49f * std::pow(std::max(0.f, std::sin(kPi * u)), .42f)};
            };
            f.sheet(40, 5, white, [&](float u, float v, SurfaceAttrs &a) {
                Vec3 p = arch(1 - u);
                a.wear = .5f * wear * v;
                p.y = s > 0 ? lerpf(.88f, 1.185f, v) : lerpf(-1.185f, -.88f, v);
                float lip = s > 0 ? v : 1 - v;
                p.z -= .018f * std::pow(lip, 6.f);
                return p;
            });
            Points edge;
            for (int i = 0; i <= 24; i++) edge.push_back(arch(i / 24.f) + Vec3{0, s * 1.185f, -.02f});
            f.pipe(edge, .012f, alloy, 7, 60);
            for (float x : {axles[0] - .93f, axles[1] + .93f}) f.box({x, s * 1.05f, .3f}, {.008f, .27f, .3f}, tread, .002f);
        }
    }
    void wheel(Frame f, Seed key) {
        Rng r(key);
        Frame t = f.as(rubber).local(Mat4::rotation_z(r.range(0, kTwoPi)));
        constexpr float w = .205f;
        std::vector<Vec2> p{{.2f, -w * .5f}, {.215f, -w * .53f}, {.27f, -w * .56f}, {.315f, -w * .5f}, {tire - .012f, -w * .42f}, {tire, -w * .33f}};
        for (float y : {-.21f, 0.f, .21f}) {
            p.insert(p.end(), {{tire, w * (y - .035f)}, {tire - .009f, w * (y - .028f)}, {tire - .009f, w * (y + .028f)}, {tire, w * (y + .035f)}});
        }
        for (int i = 5; i >= 0; i--) p.push_back({p[i].x, -p[i].y});
        t.lathe(p, tread, 44);
        for (int i = 0; i < 44; i++)
            for (float s : {-1.f, 1.f}) t.local(Mat4::rotation_z(i * kTwoPi / 44) * at(tire - .004f, 0, s * w * .37f)).box({}, {.012f, .021f, .026f}, tread, .002f);
        Frame h = f.as(rim);
        h.lathe({{.2f, -w * .5f}, {.2f, -.02f}, {.185f, .03f}, {.2f, w * .5f}, {.207f, w * .53f}, {.2f, w * .54f}, {.186f, w * .46f}, {.178f, .035f}, {.1f, .062f}, {.06f, .05f}}, white, 36);
        h.lathe({{.055f, .04f}, {.052f, .1f}, {.04f, .118f}, {0, .121f}}, steel, 20);
        for (int i = 0; i < 6; i++) {
            float a = i * kTwoPi / 6;
            h.rod({.083f * std::cos(a), .083f * std::sin(a), .05f}, {.083f * std::cos(a), .083f * std::sin(a), .077f}, .0105f, steel, 6);
            float b = a + .52f;
            h.rod({.137f * std::cos(b), .137f * std::sin(b), .044f}, {.137f * std::cos(b), .137f * std::sin(b), .054f}, .021f, dark, 12);
        }
    }

    void body() {
        constexpr float roof = 2.78f, mid = (back + front) * .5f, span = front - back;
        Frame f = group("Shelter walls", shell);
        auto wall = [&](Vec3 o, Vec3 across, float w, Vec3 n) {
            // Thin skins oil-can slightly between the wall posts.
            float h = roof - deck;
            int posts = std::max(2, int(std::round(w / .61f)));
            f.sheet(posts * 8, 22, white, [&](float u, float v, SurfaceAttrs &a) {
                float bay = u * posts, k = std::abs(std::sin(kPi * bay));
                float bow = .0035f * k * gradient_noise(phase + Vec3{std::floor(bay + .001f) * 3.1f, v * 2.6f, n.x * 5 + n.y * 9}) * std::sin(kPi * v);
                a.wear = saturate(wear * (.3f + .8f * std::exp(-v * 5) + .5f * gradient_noise(phase + Vec3{u * w * 5, v * .8f, n.y})));
                return o + across * ((u - .5f) * w) + Z * (deck + h * v) + n * bow;
            });
        };
        wall({mid, wide, 0}, -X, span, Y);
        wall({mid, -wide, 0}, X, span, -Y);
        wall({front, 0, 0}, Y, 2 * wide, X);
        wall({back, 0, 0}, -Y, 2 * wide, -X);
        // One-piece roof with shallow crown and cap extrusions.
        f.sheet(34, 22, white, [&](float u, float v, SurfaceAttrs &a) {
            float y = (v - .5f) * 2 * wide, x = back + span * u;
            a.wear = saturate(wear * (.75f + 1.1f * fbm(phase + Vec3{x, y, 5} * 1.4f, 3)));
            return Vec3{x, y, roof + .045f * (1 - y * y / (wide * wide)) + .004f};
        });
        Frame e = group("Shelter extrusions", trim);
        for (float x : {back, front})
            for (float s : {-1.f, 1.f}) e.box({x, s * wide, (deck + roof) * .5f}, {.055f, .055f, roof - deck}, alloy, .018f);
        for (float s : {-1.f, 1.f}) {
            e.box({mid, s * wide, roof}, {span + .05f, .06f, .065f}, alloy, .018f);
            e.box({mid, s * (wide + .004f), deck + .035f}, {span, .014f, .07f}, alloy, .003f);
        }
        for (float x : {back, front}) e.box({x, 0, roof + .012f}, {.06f, 2 * wide, .075f}, alloy, .018f);
        for (float x : {-2.1f, -1.25f, -.4f}) e.box({x, 0, roof + .049f}, {.05f, 2 * wide - .1f, .006f}, white, .002f, -.2f);

        size_t rivet;
        {
            Prototype p;
            p.name = "Buck rivet";
            Frame{p.meshes.emplace_back(), trim}.lathe({{.0075f, 0}, {.0055f, .0026f}, {0, .0036f}}, alloy, 8, true);
            rivet = repeat(std::move(p));
        }
        for (float s : {-1.f, 1.f})
            for (int i = 0; i <= 5; i++) {
                float x = back + .06f + i * (span - .12f) / 5;
                for (int k = 0; k < 24; k++) asset.instances[rivet].add(at(x, s * (wide + .0005f), deck + .1f + k * .085f) * Mat4::rotation_x(-s * kHalfPi));
            }
        for (int i = 0; i < 48; i++)
            for (float s : {-1.f, 1.f}) asset.instances[rivet].add(at(back + .04f + i * .0705f, s * (wide + .03f), roof) * Mat4::rotation_x(-s * kHalfPi));

        // Personnel door with drip rail, bar hinge and compression latch.
        Frame d = e.offset(-.18f, wide, deck + .09f);
        d.box({0, .006f, .93f}, {.92f, .026f, 1.93f}, alloy, .008f);
        d.box({0, .02f, .93f}, {.83f, .028f, 1.84f}, white, .01f, .05f);
        d.box({0, .032f, 1.92f}, {1, .05f, .022f}, alloy, .004f);
        for (float z : {.22f, .93f, 1.64f}) {
            d.box({-.42f, .038f, z}, {.1f, .014f, .07f}, steel, .003f);
            d.rod({-.465f, .042f, z - .05f}, {-.465f, .042f, z + .05f}, .011f, steel, 8);
        }
        d.box({.31f, .042f, .95f}, {.075f, .02f, .2f}, black, .008f);
        d.pipe({{.31f, .05f, .98f}, {.31f, .095f, .98f}, {.23f, .1f, .98f}, {.17f, .098f, .98f}}, .01f, steel, 8, 14);
        d.box({0, .037f, 1.45f}, {.23f, .003f, .16f}, yellow, .001f);
        d.text("RF", .1f, black, [&](float x, float z) { return Vec3{-x, .0395f, 1.45f + z}; });
        for (int i = 0; i < 2; i++) {
            d.box({0, .23f, -.17f - .24f * i}, {.62f, .23f, .025f}, alloy, .004f);
            for (float x : {-.29f, .29f}) d.beam({x, .05f, .02f}, {x, .3f, -.46f}, .025f, .05f, alloy);
        }
        // Livery on both flanks.
        for (float s : {-1.f, 1.f}) {
            float w = s > 0 ? 2.05f : span - .2f, cx = s > 0 ? back + .12f + w * .5f : mid;
            for (float z : {1.02f, 1.115f}) e.box({cx, s * (wide + .003f), z}, {w, .003f, z > 1.1f ? .025f : .11f}, blue, 0);
            e.text("CELL ON WHEELS", .165f, blue, [&](float x, float z) { return Vec3{cx - s * x, s * (wide + .0045f), 2.18f + z}; });
            e.text("EMERGENCY LTE", .1f, black, [&](float x, float z) { return Vec3{cx - s * x, s * (wide + .0045f), 1.96f + z}; });
            for (float x : {back + .3f, -1.3f, front - .3f}) {
                e.as(lamp).box({x, s * (wide + .012f), deck - .045f}, {.3f, .02f, .05f}, x < -1.4f ? red : steel, .003f);
                e.as(lamp).box({x + .2f, s * (wide + .026f), deck + .17f}, {.09f, .022f, .035f}, x < -2 ? red : amber, .009f);
            }
        }
        // Service side: shore power inlet, load center and vents.
        Frame n = e.local(at(-.5f, -wide, 1.35f));
        n.box({0, -.06f, 0}, {.42f, .13f, .62f}, gray, .012f);
        n.box({0, -.13f, 0}, {.37f, .01f, .56f}, gray, .004f, .2f);
        n.box({.52f, -.05f, -.1f}, {.2f, .11f, .24f}, black, .012f);
        n.pipe({{.52f, -.05f, -.22f}, {.52f, -.06f, -.42f}, {.5f, -.05f, -.65f}}, .018f, gray, 8, 14);
        n.pipe({{0, -.06f, -.31f}, {0, -.05f, -.5f}, {0, -.05f, -.66f}}, .022f, gray, 8, 12);

        // Twin wall-pack units with side grilles hang off the rear bulkhead.
        Frame h = group("Wall-pack air conditioners", hvac, at(back, 0, 1.78f) * Mat4::rotation_z(kPi));
        for (float y : {-.55f, .55f}) {
            Frame u = h.offset(.21f, y, 0);
            u.box({}, {.4f, .86f, 1.52f}, white, .016f, -.12f);
            u.local(at(.03f, 0, .785f) * Mat4::rotation_y(.12f)).box({}, {.5f, .92f, .025f}, white, .006f);
            u.box({.202f, 0, -.3f}, {.008f, .76f, .72f}, dark, .002f);
            for (int i = 0; i < 22; i++) u.local(at(.21f, 0, -.63f + .031f * i) * Mat4::rotation_y(.7f)).box({}, {.022f, .76f, .003f}, white, 0);
            u.box({.203f, 0, .4f}, {.008f, .78f, .5f}, white, .004f, .1f);
            for (float x : {-.34f, .34f}) u.rod({.2f, x, .22f}, {.212f, x, .22f}, .014f, steel, 8);
            for (float s : {-1.f, 1.f})
                for (int i = 0; i < 9; i++) u.box({0, s * .432f, .2f + .045f * i}, {.28f, .006f, .02f}, dark, .001f);
        }
        // Rear lamps, plate and bumper.
        Frame r = group("Rear bar", lamp);
        r.as(chassis).box({back - .05f, 0, deck - .09f}, {.1f, 2 * wide + .04f, .13f}, black, .012f);
        for (float s : {-1.f, 1.f}) {
            r.local(at(back - .1f, s * .88f, deck - .09f) * Mat4::rotation_y(-kHalfPi)).lathe({{.052f, 0}, {.052f, .012f}, {.042f, .02f}, {0, .024f}}, red, 22);
            r.box({back - .104f, s * .55f, deck - .09f}, {.006f, .3f, .05f}, red, .001f);
        }
        r.box({back - .105f, 0, deck - .09f}, {.006f, .3f, .15f}, steel, .003f);

        // Roof: GPS mushroom, tray and entry boots for the feeders.
        Frame t = group("Roof fittings", cable, at(0, 0, roof + .045f));
        t.offset(-2.5f, .6f, 0).lathe({{.035f, 0}, {.035f, .1f}, {.06f, .1f}, {.062f, .14f}, {.04f, .18f}, {0, .195f}}, radome, 20);
        t.offset(-1.65f, -.35f, 0).lathe({{.13f, 0}, {.13f, .04f}, {.21f, .055f}, {.21f, .1f}, {.17f, .13f}, {0, .135f}}, alloy, 28);
        for (float y : {.16f, .46f}) t.beam({-.55f, y, .06f}, {front + .35f, y, .06f}, .015f, .06f, zinc);
        for (int i = 0; i < 6; i++) t.beam({-.45f + .23f * i, .16f, .045f}, {-.45f + .23f * i, .46f, .045f}, .02f, .015f, zinc);
        t.box({-.68f, .31f, .1f}, {.22f, .4f, .22f}, gray, .012f);
        for (int i = 0; i < 6; i++) {
            float y = .19f + .048f * i;
            t.pipe({{-.62f, y, .1f}, {-.4f, y, .085f}, {.3f, y, .085f}, {.62f, y * .7f, .12f}, {mast_x - .17f, y * .4f, .3f}, {mast_x - .14f, y * .32f, .8f}}, .0145f, black, 7, 36);
        }
    }

    void outriggers() {
        Frame f = group("Hydraulic stabilizers", legs);
        int k = 0;
        for (float x : {back + .28f, 1.42f})
            for (float s : {-1.f, 1.f}) {
                Rng r(seed.child("leg", k++));
                float out = 1.98f + r.range(-.05f, .05f), pad = r.range(.075f, .1f);
                f.box({x, s * .62f, .42f}, {.115f, 1.22f, .115f}, black, .008f);
                f.beam({x, s * 1.1f, .42f}, {x, s * out, .42f}, .085f, .085f, yellow, .006f);
                Frame j = f.offset(x, s * out, 0);
                j.rod({0, 0, .28f}, {0, 0, 1.06f}, .052f, yellow, 18);
                j.rod({0, 0, 1.06f}, {0, 0, 1.1f}, .058f, black, 18);
                j.rod({0, 0, pad + .03f}, {0, 0, .3f}, .031f, steel, 16);
                j.box({0, 0, .42f}, {.14f, .14f, .16f}, black, .01f);
                j.offset(0, 0, pad).lathe({{.14f, 0}, {.14f, .014f}, {.05f, .045f}, {.04f, .07f}}, zinc, 24);
                j.pipe({{.045f, 0, .98f}, {.11f, -s * .03f, .92f}, {.1f, -s * .12f, .6f}, {.03f, -s * .4f, .5f}, {.02f, -s * .9f, .5f}}, .009f, black, 7, 28);
                j.pipe({{.045f, 0, .36f}, {.09f, -s * .04f, .4f}, {.07f, -s * .2f, .5f}, {.0f, -s * .9f, .515f}}, .009f, black, 7, 24);
                for (int layer = 0; layer < 2; layer++)
                    for (int i = -1; i <= 1; i++) {
                        float a = r.range(-.03f, .03f), tint = r.range(-.6f, .4f);
                        Vec3 p = layer ? Vec3{i * .155f, 0, pad - .022f} : Vec3{0, i * .155f, pad - .066f};
                        j.as(cribbing).local(Mat4::translation(p) * Mat4::rotation_z(a)).box({}, layer ? Vec3{.14f, .5f, .043f} : Vec3{.52f, .14f, .044f}, timber, .005f, tint);
                    }
            }
    }

    void tongue_equipment() {
        Frame f = group("Tongue generator", cabinet, at(2.02f, 0, .59f));
        f.box({0, 0, .02f}, {.86f, 1.16f, .05f}, black, .008f);
        f.box({0, 0, .5f}, {.8f, 1.1f, .9f}, beige, .028f);
        f.local(at(0, 0, .97f) * Mat4::rotation_y(.05f)).box({}, {.86f, 1.16f, .05f}, beige, .02f, -.1f);
        for (float s : {-1.f, 1.f}) {
            f.box({0, s * .553f, .5f}, {.7f, .012f, .8f}, beige, .005f, .12f);
            f.box({0, s * .561f, .64f}, {.52f, .004f, .34f}, dark, 0);
            for (int i = 0; i < 10; i++) f.local(at(0, s * .566f, .49f + .034f * i) * Mat4::rotation_x(-s * .7f)).box({}, {.54f, .004f, .03f}, beige, .001f);
            f.box({.24f, s * .566f, .26f}, {.05f, .02f, .11f}, black, .006f);
            f.box({-.12f, s * .562f, .25f}, {.2f, .003f, .09f}, yellow, 0);
        }
        f.box({.403f, .1f, .55f}, {.006f, .62f, .5f}, dark, 0);
        for (int i = 0; i < 13; i++) f.box({.408f, .1f, .33f + .037f * i}, {.01f, .64f, .012f}, beige, .001f);
        f.pipe({{-.2f, -.35f, .97f}, {-.2f, -.35f, 1.12f}, {-.2f, -.36f, 1.2f}, {-.15f, -.4f, 1.25f}}, .028f, mat_id(B::RustedSteel), 12, 18);
        f.offset(-.2f, -.35f, .985f).lathe({{.06f, 0}, {.06f, .012f}, {.03f, .012f}}, steel, 16);
        // Pair of forty-pound cylinders strapped into a tray.
        Frame p = group("Propane cylinders", tank, at(2.72f, 0, .565f));
        p.box({0, 0, .012f}, {.36f, .72f, .024f}, black, .005f);
        for (float y : {-.172f, .172f}) {
            Frame c = p.offset(0, y, .02f);
            c.lathe({{.12f, 0}, {.125f, .045f}, {.146f, .06f}, {.155f, .1f}, {.155f, .5f}, {.147f, .57f}, {.12f, .62f}, {.07f, .645f}, {.028f, .65f}, {.028f, .68f}, {0, .68f}}, white, 34, true);
            c.lathe({{.1f, .62f}, {.105f, .75f}, {.1f, .76f}, {.095f, .75f}, {.092f, .63f}}, white, 28);
            c.rod({0, 0, .67f}, {0, 0, .73f}, .017f, amber, 10);
            c.pipe({{0, 0, .7f}, {-.06f, -y * .5f, .73f}, {-.14f, -y, .71f}}, .007f, black, 6, 14);
        }
        p.box({0, 0, .4f}, {.325f, .665f, .03f}, zinc, .012f);
        p.box({-.17f, 0, .72f}, {.08f, .09f, .07f}, gray, .012f);
        // Battery box and the leveling hydraulic pack behind the mast.
        f.as(chassis).box({-.62f, .72f, .18f}, {.34f, .3f, .28f}, black, .02f);
        f.as(chassis).box({-.62f, -.7f, .2f}, {.4f, .34f, .32f}, gray, .02f);
    }

    // Nested triangular sections, each with laced faces and guide rollers.
    struct Stage {
        float z0, z1, r, leg;
    };
    void tower() {
        Frame f = group("Lattice mast", mast, at(mast_x, 0, 0));
        float h = tall - deck;
        std::array<Stage, 3> stages{{{deck + .02f, deck + .385f * h, .285f, .026f}, {deck + .345f * h, deck + .67f * h, .215f, .021f}, {deck + .635f * h, deck + .885f * h, .152f, .017f}}};
        auto corner = [](float r, int i) {
            float a = i * kTwoPi / 3 + kPi;
            return Vec3{r * std::cos(a), r * std::sin(a), 0};
        };
        f.box({0, 0, deck + .015f}, {.74f, .74f, .03f}, zinc, .005f);
        for (float x : {-.31f, .31f})
            for (float y : {-.31f, .31f}) f.rod({x, y, deck + .02f}, {x, y, deck + .07f}, .014f, steel, 6);
        for (auto s : stages) {
            int bays = std::max(4, int((s.z1 - s.z0) / (s.r * 1.45f)));
            for (int i = 0; i < 3; i++) {
                Vec3 a = corner(s.r, i), b = corner(s.r, (i + 1) % 3);
                f.rod(a + Z * s.z0, a + Z * s.z1, s.leg, alloy, 12);
                for (int k = 0; k <= bays; k++) {
                    float z = lerpf(s.z0 + .03f, s.z1 - .03f, float(k) / bays), dz = (s.z1 - s.z0 - .06f) / bays;
                    f.rod(a + Z * z, b + Z * z, s.leg * .42f, alloy, 6);
                    if (k == bays) continue;
                    Vec3 lo = k & 1 ? a : b, hi = k & 1 ? b : a;
                    f.rod(lo + Z * z, hi + Z * (z + dz), s.leg * .42f, alloy, 6);
                }
                for (float z : {s.z0 + .05f, s.z1 - .05f}) {
                    f.rod(a + Z * (z - .045f), a + Z * (z + .045f), s.leg * 1.5f, zinc, 12);
                    f.beam(a + Z * z, a * .78f + Z * z, .02f, .05f, zinc, .002f);
                }
                f.beam(a + Z * (s.z1 - .02f), b + Z * (s.z1 - .02f), .035f, .055f, zinc);
            }
        }
        // Hoist winch, wire rope and sheaves.
        Frame w = f.offset(.33f, 0, deck + .72f);
        w.box({.05f, 0, 0}, {.12f, .3f, .2f}, yellow, .01f);
        w.rod({.05f, -.13f, 0}, {.05f, .13f, 0}, .06f, steel, 18);
        w.pipe({{.05f, .15f, 0}, {.05f, .22f, 0}, {.05f, .22f, .13f}, {.05f, .3f, .14f}}, .011f, black, 7, 14);
        f.rod({.31f, .04f, deck + .75f}, {.17f, .04f, stages[0].z1 - .05f}, .0045f, steel, 5);
        f.rod({.2f, -.04f, stages[0].z1}, {.12f, -.04f, stages[1].z1 - .05f}, .004f, steel, 5);
        for (auto s : {stages[0], stages[1]}) f.rod({s.r * .6f, -.03f, s.z1 + .01f}, {s.r * .6f, .03f, s.z1 + .01f}, .05f, zinc, 16);

        float head = stages[2].z1, tip = tall - .12f;
        f.rod({0, 0, head - .5f}, {0, 0, tip}, .044f, alloy, 16);
        f.rod({0, 0, tip}, {0, 0, tall}, .009f, steel, 7, 0, .3f);
        f.offset(0, 0, tip - .13f).lathe({{.045f, 0}, {.075f, .01f}, {.075f, .1f}, {.05f, .14f}, {0, .15f}}, red, 20);
        sectors(tall - 1.12f);
        backhaul(at(mast_x, 0, deck + .8f * h), .95f);
        feeders(stages, tall - 1.5f);
        guys(stages);
    }

    void sectors(float z) {
        Frame f = group("Antenna headframe", antenna, at(mast_x, 0, z));
        constexpr float r = .62f;
        Prototype p;
        p.name = "Sector antenna";
        Frame a{p.meshes.emplace_back(), antenna};
        // Panel faces local +X; clamps grip a vertical pipe at the origin.
        a.box({.17f, 0, 0}, {.115f, .3f, 1.55f}, radome, .028f);
        for (float s : {-1.f, 1.f}) {
            a.box({.17f, 0, s * .778f}, {.105f, .285f, .02f}, gray, .006f);
            a.box({.075f, 0, s * .56f}, {.12f, .07f, .06f}, zinc, .006f);
            a.box({0, 0, s * .56f}, {.09f, .13f, .055f}, zinc, .006f);
        }
        for (int i = 0; i < 4; i++) a.rod({.17f, -.09f + .06f * i, -.84f}, {.17f, -.09f + .06f * i, -.78f}, .013f, steel, 9);
        a.rod({0, 0, -.86f}, {0, 0, .82f}, .03f, zinc, 14);
        // Remote radio head clamped behind the pipe.
        a.box({-.13f, 0, -.16f}, {.13f, .3f, .48f}, gray, .014f);
        for (int i = 0; i < 11; i++) a.box({-.21f, -.125f + .025f * i, -.16f}, {.045f, .005f, .44f}, gray, .001f);
        a.box({-.055f, 0, -.16f}, {.05f, .1f, .3f}, zinc, .004f);
        for (int i = 0; i < 4; i++) a.pipe({{-.13f, -.09f + .06f * i, -.4f}, {-.12f, -.09f + .06f * i, -.58f}, {0, -.09f + .06f * i, -.96f}, {.12f, -.09f + .06f * i, -.97f}, {.17f, -.09f + .06f * i, -.83f}}, .0085f, black, 6, 22);
        size_t panel = repeat(std::move(p));
        for (int s = 0; s < 3; s++) {
            float a0 = s * kTwoPi / 3 + deg_to_rad(params.get_float("sector_azimuth", 38));
            Frame arm = f.local(Mat4::rotation_z(a0));
            for (float dz : {-.52f, .5f}) {
                float side = r * std::sqrt(3.f);
                arm.rod({r, -side, dz}, {r, side, dz}, .0285f, zinc, 12);
                arm.rod({0, 0, dz}, {r, 0, dz}, .034f, zinc, 12);
                for (float y : {-.5f, .5f}) arm.rod({.04f, 0, dz}, {r, y, dz}, .019f, zinc, 9);
            }
            arm.rod({.05f, 0, -.52f}, {r, 0, .5f}, .017f, zinc, 8);
            for (int i = 0; i < 3; i++) {
                float tilt = deg_to_rad(3.f + (i == 1 ? 2.f : 0.f));
                asset.instances[panel].add(at(mast_x, 0, z) * Mat4::rotation_z(a0) * at(r + .05f, (i - 1) * .74f, 0) * Mat4::rotation_y(tilt));
            }
        }
        f.lathe({{.06f, -.6f}, {.09f, -.59f}, {.09f, -.45f}, {.06f, -.44f}}, zinc, 18);
        f.lathe({{.06f, .43f}, {.09f, .44f}, {.09f, .57f}, {.06f, .58f}}, zinc, 18);
        f.offset(.32f, -.2f, .53f).lathe({{.03f, 0}, {.03f, .09f}, {.045f, .1f}, {.03f, .16f}, {0, .17f}}, radome, 14);
    }
    void backhaul(Mat4 xf, float heading) {
        Frame f = group("Microwave drum", dish, xf * Mat4::rotation_z(heading) * at(.42f, 0, 0) * Mat4::rotation_y(kHalfPi));
        // Shrouded reflector with a tensioned radome, bore along local +Z.
        f.lathe({{.045f, -.2f}, {.17f, -.14f}, {.27f, -.05f}, {.318f, .03f}, {.318f, .27f}, {.326f, .275f}, {.326f, .3f}, {.31f, .305f}}, white, 44);
        f.lathe({{.312f, .3f}, {.22f, .322f}, {.1f, .333f}, {0, .336f}}, radome, 44, true);
        f.lathe({{.32f, .13f}, {.323f, .135f}, {.323f, .15f}, {.32f, .155f}}, blue, 44);
        f.box({0, 0, -.25f}, {.21f, .21f, .12f}, gray, .012f);
        for (int i = 0; i < 6; i++) f.box({-.075f + .03f * i, 0, -.32f}, {.006f, .19f, .04f}, gray, .001f);
        f.rod({0, 0, -.16f}, {0, 0, -.42f}, .035f, zinc, 12);
        f.beam({.17f, .02f, -.08f}, {.12f, .02f, -.38f}, .02f, .03f, zinc);
    }
    void feeders(const std::array<Stage, 3> &stages, float top) {
        CurveSet c;
        c.name = "Coax and fiber trunk";
        c.type = CurveSet::CurveType::RoundBSpline;
        c.material = black;
        c.part = cable;
        for (int i = 0; i < 7; i++) {
            Rng r(seed.child("feeder", i));
            Points run;
            float y = (i - 3) * .021f, slack = r.range(0, .02f);
            for (int k = 0; k <= 30; k++) {
                float z = lerpf(1.9f, top, k / 30.f), radius = z < stages[0].z1 ? .2f : z < stages[1].z1 ? .155f : .11f;
                run.push_back({mast_x - radius - slack * std::sin(k * 1.9f + i), y + .006f * std::sin(k * 1.3f + i), z});
            }
            c.add_strand(run, std::vector<float>(run.size(), i < 5 ? .0125f : .008f), r.range(-.2f, .3f));
        }
        // Surplus loop left at the foot of the mast for lowering.
        Points loop;
        for (int k = 0; k <= 48; k++) {
            float a = k * kTwoPi / 12;
            loop.push_back({.62f + .16f * std::cos(a), .72f + .2f * std::sin(a), deck + .02f + .0065f * (k / 3)});
        }
        c.add_strand(loop, std::vector<float>(loop.size(), .012f));
        asset.curves.push_back(std::move(c));
    }
    void guys(const std::array<Stage, 3> &stages) {
        CurveSet c;
        c.name = "Guy wires";
        c.type = CurveSet::CurveType::RoundBSpline;
        c.material = steel;
        c.part = guy;
        Frame f = group("Guy anchors", guy);
        for (int i = 0; i < 4; i++) {
            Rng r(seed.child("anchor", i));
            float a = i * kHalfPi + kPi * .25f + r.range(-.05f, .05f), reach = 4.55f + r.range(-.1f, .1f);
            Vec3 d{std::cos(a), std::sin(a), 0}, foot = Vec3{mast_x, 0, .12f} + d * reach;
            Frame p = f.local(Mat4::translation(foot - Z * .12f) * Mat4::rotation_z(a));
            p.box({0, 0, .022f}, {.42f, .3f, .02f}, zinc, .004f);
            for (float x : {-.15f, .15f})
                for (float y : {-.1f, .1f}) p.rod({x + .05f, y, -.4f}, {x - .02f, y, .09f}, .012f, mat_id(B::RustedSteel), 7);
            p.pipe({{-.05f, -.03f, .03f}, {-.05f, -.025f, .12f}, {-.05f, .025f, .12f}, {-.05f, .03f, .03f}}, .011f, steel, 7, 14);
            for (int k = 0; k < 2; k++) {
                Vec3 head{mast_x + d.x * stages[k].r, d.y * stages[k].r, stages[k].z1 - .06f};
                if (k) head.z = stages[2].z1 - .08f;
                Vec3 end = foot - d * .06f + Z * (.0f + .02f * k);
                Points run;
                std::vector<float> radius;
                for (int q = 0; q <= 14; q++) {
                    float t = q / 14.f;
                    run.push_back(lerp(head, end, t) - Z * ((.05f + .07f * env.wind_damage) * std::sin(kPi * t)));
                    radius.push_back(.0052f);
                }
                c.add_strand(run, radius);
                // Turnbuckle and high-visibility guard at eye level.
                Vec3 lo = lerp(head, end, .985f), up = lerp(head, end, .955f), g0 = lerp(head, end, k ? .82f : .77f), g1 = lerp(head, end, .945f);
                f.rod(up, lo, .014f, steel, 9);
                float sag = (.05f + .07f * env.wind_damage) * .42f;
                f.rod(g0 - Z * sag, g1 - Z * sag * .4f, .018f, yellow, 10);
            }
        }
        asset.curves.push_back(std::move(c));
    }

    void cone(float x, float y, float turn) {
        Frame f = group("Traffic cone", cribbing, at(x, y, .015f) * Mat4::rotation_z(turn));
        f.box({0, 0, .015f}, {.36f, .36f, .03f}, tread, .01f);
        f.lathe({{.13f, .03f}, {.095f, .25f}, {.078f, .355f}, {.062f, .455f}, {.026f, .68f}, {0, .68f}}, orange, 24);
        f.lathe({{.0965f, .25f}, {.0795f, .355f}}, white, 24);
        f.lathe({{.067f, .43f}, {.054f, .515f}}, white, 24);
    }
    void grounds() {
        for (int k = 0; k < 2; k++)
            for (float s : {-1.f, 1.f})
                for (float e : {-1.f, 1.f}) {
                    if ((k == 0) == (e > 0)) continue;
                    Frame c = group("Wheel chock", cribbing, at(axles[k] + e * .37f, s * 1.01f, .012f) * Mat4::rotation_z(e > 0 ? 0 : kPi));
                    c.local(at(.02f, 0, .055f) * Mat4::rotation_y(.62f)).box({}, {.2f, .17f, .05f}, yellow, .008f);
                    c.box({.04f, 0, .03f}, {.16f, .17f, .055f}, yellow, .008f);
                }
        cone(-3.9f, 2.5f, .2f);
        cone(-3.7f, -2.45f, .7f);
        cone(3.85f, .85f, .4f);
        cone(2.6f, 2.65f, 1);
        CurveSet earth_wire;
        earth_wire.name = "Grounding conductor";
        earth_wire.type = CurveSet::CurveType::RoundBSpline;
        earth_wire.material = finish("green_ground_wire", {.03f, .16f, .04f}, .25f, .5f);
        earth_wire.part = cable;
        earth_wire.add_strand({{.9f, 1.05f, .62f}, {.95f, 1.2f, .3f}, {1, 1.5f, .04f}, {.8f, 1.9f, .035f}, {.45f, 2.3f, .035f}, {.4f, 2.55f, .1f}}, std::vector<float>(6, .007f));
        asset.curves.push_back(std::move(earth_wire));
        Frame g = group("Ground rod", cable);
        g.rod({.4f, 2.55f, -.4f}, {.4f, 2.55f, .19f}, .0095f, amber, 9);
        g.box({.4f, 2.55f, .11f}, {.035f, .04f, .03f}, steel, .005f);

        ground(earth, {5.45f, 4.35f}, .055f, 1.7f, [&](Vec3 &p, SurfaceAttrs &a, Vec4 &tone) {
            float broad = fbm(phase + p * .8f, 4), grit = gradient_noise(phase + p * 9);
            tone = {.182f + .05f * broad, .157f + .044f * broad, .124f + .036f * broad, .218f};
            p.z = .012f * broad + .006f * grit;
            // The tow vehicle backed the trailer in along its own axis.
            float track = 0;
            for (float s : {-1.f, 1.f}) track += std::exp(-std::pow((p.y - s * 1.01f - .05f * std::sin(p.x)) / .13f, 4.f));
            tone = mix(tone, {.088f, .071f, .052f, .13f}, .72f * track);
            p.z -= .014f * track * (1 + .3f * std::sin(p.x * 44));
            float under = std::abs(p.y) < 1.1f && p.x < 1.6f && p.x > -3 ? .3f : 0.f;
            tone = mix(tone, {.105f, .086f, .064f, .15f}, under);
            float puddle = smoothstep(.08f, .3f, fbm(phase + p * .9f + Vec3(5), 3)) * smoothstep(.35f, .8f, wet);
            a.moisture = saturate(.35f * wet + puddle);
            a.color_jitter = .3f * grit;
        });
        stones(rock, {5, 4}, 4200, .032f, [](float, float) { return .012f; });
        if (env.snow_load > .02f) {
            MaterialId snow = finish("settled_snow", {.8f, .84f, .88f}, .74f, .9f, {.detail = D::SnowSparkle});
            group("Roof snow", shell).sheet(40, 26, snow, [&](float u, float v, SurfaceAttrs &) {
                float edge = smoothstep(0, .12f, std::min({u, v, 1 - u, 1 - v}));
                return Vec3{lerpf(back, front, u), (v - .5f) * 2 * wide, 2.79f + .2f * env.snow_load * edge * (1 + .5f * gradient_noise(phase + Vec3{u * 6, v * 4, 0}))};
            });
        }
    }

    void build() {
        running_gear();
        body();
        outriggers();
        tongue_equipment();
        tower();
        grounds();
    }
};

bool generate_asset(Seed seed, const AssetParams &params, const EnvState &env, AssetGeometry &out) {
    out.asset_name = "mobile_cell_cow_trailer";
    out.category = "vehicle.emergency";
    CellTrailer cow(out, seed, env, params);
    cow.build();
    auto &h = out.terrain_hint;
    h.patch_radius = 18;
    h.slope_deg = 1;
    h.relief_amplitude = .3f;
    h.accent_material = mat_id(B::SierraSoil);
    h.accent_radius = 8; // also sets the reach of scattered grass and stones
    h.grass_density = .5f;
    h.preferred_camera_dist = 18;
    h.preferred_target_z = 5;
    cow.finalize(4100, {5.4f, 4.3f});
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("mobile_cell_cow_trailer", "vehicle.emergency",
                    "Cell-on-wheels telecom trailer with outriggers, guyed telescoping lattice mast and sector antennas",
                    generate_asset)
