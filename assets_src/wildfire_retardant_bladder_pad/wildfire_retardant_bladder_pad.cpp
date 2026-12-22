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
    case 'A': return {14, 17, 17, 31, 17, 17, 17};
    case 'B': return {30, 17, 17, 30, 17, 17, 30};
    case 'D': return {30, 17, 17, 17, 17, 17, 30};
    case 'E': return {31, 16, 16, 30, 16, 16, 31};
    case 'H': return {17, 17, 17, 31, 17, 17, 17};
    case 'I': return {31, 4, 4, 4, 4, 4, 31};
    case 'L': return {16, 16, 16, 16, 16, 16, 31};
    case 'N': return {17, 25, 21, 19, 17, 17, 17};
    case 'O': return {14, 17, 17, 17, 17, 17, 14};
    case 'P': return {30, 17, 17, 30, 16, 16, 16};
    case 'R': return {30, 17, 17, 30, 20, 18, 17};
    case 'S': return {15, 16, 16, 14, 1, 1, 30};
    case 'T': return {31, 4, 4, 4, 4, 4, 4};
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

struct DipSite : Site {
    using Site::Site;
    static constexpr Vec3 pool{-2.75f, -.05f, 0}, bag{3.45f, -1.55f, 0};
    static constexpr float height = 1.04f;
    static constexpr int posts = 14;
    static constexpr Vec2 berm{2.75f, 2.1f}; // half extents of the containment wall
    float radius = .5f * clampf(params.get_float("tank_diameter", 5), 3, 5.4f);
    float level = clampf(params.get_float("water_level", .86f), .3f, .94f);
    float fade = saturate(env.age);

    PartId liner = part("Tank liner", "tank.liner");
    PartId frame = part("Folding steel frame", "tank.frame");
    PartId pond = part("Tank water", "water.tank");
    PartId pillow = part("Pillow bladder", "tank.bladder");
    PartId wall = part("Spill containment berm", "tank.containment");
    PartId pump = part("Portable pump", "equipment.pump");
    PartId hose_part = part("Suction and discharge hoses", "equipment.hose");
    PartId fittings = part("Valves and couplings", "equipment.valve");
    PartId supply = part("Concentrate pails and signs", "equipment.supply");
    PartId cones = part("Safety cones", "equipment.cone");
    PartId earth = part("Graded dirt", "ground.soil");
    PartId rock = part("Loose stone", "ground.gravel");

    MaterialId orange = coated("orange_liner_vinyl", lerp({.66f, .125f, .008f}, {.55f, .17f, .045f}, fade * .5f), .62f, .42f);
    MaterialId yellow = coated("yellow_liner_vinyl", lerp({.68f, .4f, .015f}, {.58f, .39f, .07f}, fade * .5f), .63f, .42f);
    MaterialId lining = coated("blue_inner_ply", lerp({.052f, .145f, .19f}, {.1f, .19f, .22f}, fade * .5f), .28f, .4f);
    MaterialId olive = coated("olive_urethane_fabric", lerp({.098f, .098f, .046f}, {.15f, .14f, .08f}, fade * .5f), .27f, .5f);
    MaterialId vinyl = coated("black_containment_vinyl", {.034f, .035f, .037f}, .05f, .44f);
    MaterialId steel = finish("painted_frame_steel", {.38f, .385f, .38f}, .42f, .38f, {.metal = .75f, .detail = D::CorrugatedMetal, .scale = 40});
    MaterialId bright = finish("cast_aluminum", {.5f, .5f, .49f}, .52f, .3f, {.metal = .85f});
    MaterialId brass = finish("coupling_brass", {.5f, .33f, .1f}, .55f, .3f, {.metal = .85f});
    MaterialId black = finish("satin_black", {.017f, .017f, .017f}, .035f, .5f);
    MaterialId rubber = finish("suction_rubber", {.024f, .024f, .025f}, .04f, .6f);
    MaterialId red = finish("engine_red", {.44f, .017f, .012f}, .46f, .32f, {.coat = .5f});
    MaterialId white = finish("pail_white", {.62f, .625f, .6f}, .62f, .42f);
    MaterialId blue = finish("lid_blue", {.02f, .08f, .3f}, .2f, .42f);
    MaterialId canvas = finish("hose_canvas", {.47f, .41f, .27f}, .52f, .85f, {.scale = 150, .bump = .15f});
    MaterialId lined = finish("hose_yellow", {.6f, .36f, .025f}, .57f, .7f, {.scale = 150, .bump = .1f});
    MaterialId cone_vinyl = finish("cone_orange", {.65f, .105f, .008f}, .62f, .45f);
    MaterialId slurry = finish("retardant_slurry", {.33f, .05f, .032f}, .4f, .3f, {.coat = .55f});
    MaterialId ply = mat_id(B::PonderosaSapwood);

    MaterialId coated(const char *name, Vec3 rgb, float nir, float rough) {
        auto m = asset.custom_materials.get(finish(name, rgb, nir, rough, {.coat = .22f, .scale = 140, .bump = .05f}));
        m.coat_roughness = .3f;
        m.combustibility = .5f;
        m.density_kg_m3 = 1250;
        m.weathering_tint = lerp(rgb, {.2f, .14f, .085f}, .6f);
        return asset.custom_materials.set_material(m);
    }

    Vec3 round(float a, float r, float z) const { return pool + Vec3{r * std::cos(a), r * std::sin(a), z}; }
    // Vinyl hangs from the hoop and swells between uprights under the water load.
    float bulge(float a, float z) const {
        float f = a / kTwoPi * posts;
        f -= std::floor(f);
        float free = std::pow(std::sin(kPi * f), .75f), t = z / height;
        float gather = gradient_noise(phase + Vec3{std::cos(a) * 9, std::sin(a) * 9, z * .7f});
        float tug = std::sin(a * posts * 5 + 4 * gather) * std::pow(t, 5.f);
        return .13f * free * std::sin(kPi * std::pow(t, .72f)) + .014f * gather * (1 - .4f * t) + .007f * tug;
    }

    void tank() {
        Frame f = group("Dip tank", liner);
        constexpr int n = posts * 18;
        bool inverted = params.get_string("tank_color", "orange") == "yellow";
        MaterialId skin = inverted ? yellow : orange, band = inverted ? orange : yellow;
        auto side = [&](bool inside) {
            f.sheet(n, 26, inside ? lining : skin, [&](float u, float v, SurfaceAttrs &a) {
                float ang = (inside ? 1 - u : u) * kTwoPi, z = .012f + (height - .012f) * v;
                float splash = std::exp(-z * 6);
                a.wear = inside ? .15f * wear : saturate(wear * (.2f + 1.1f * splash + .4f * gradient_noise(phase + Vec3{std::cos(ang) * 6, std::sin(ang) * 6, z * .8f})));
                a.color_jitter = .25f * gradient_noise(phase + round(ang, radius, z) * 1.7f);
                // Water line leaves a mineral ring on the inner face.
                if (inside) a.wear += .5f * std::exp(-std::pow((z - level - .03f) / .02f, 2.f));
                return round(ang, radius - (inside ? .022f : 0) + bulge(ang, z), z);
            });
        };
        side(false);
        side(true);
        f.sheet(n, 8, lining, [&](float u, float v, SurfaceAttrs &a) {
            float ang = u * kTwoPi, r = (radius + .04f) * (1 - v);
            float fold = gradient_noise(phase + round(ang, r, 0) * 2.4f);
            a.color_jitter = -.3f * std::abs(fold);
            return round(ang, r, .014f + .012f * std::abs(fold) * smoothstep(0, .2f, v));
        });
        // Rolled hem laced over the hoop; its skirt hangs in shallow scallops.
        f.sheet(posts * 32, 12, band, [&](float u, float v, SurfaceAttrs &a) {
            float ang = u * kTwoPi, k = ang / kTwoPi * posts;
            k -= std::floor(k);
            float scallop = .15f + .07f * std::sin(kPi * k) + .012f * gradient_noise(phase + Vec3{std::cos(ang), std::sin(ang), 0} * 17);
            float dip = -.026f * std::sin(kPi * k);
            if (v < .4f) {
                float t = v / .4f;
                return round(ang, radius + .043f + bulge(ang, height - scallop * (1 - t)) * .3f + .014f * std::sin(ang * posts * 4) * (1 - t), height + dip - scallop * (1 - t));
            }
            float t = (v - .4f) / .6f * kPi;
            a.wear = .5f * wear;
            return round(ang, radius + .008f + .036f * std::cos(t), height + dip + .036f * std::sin(t));
        });
        for (int s : {0, 1}) {
            float base = kHalfPi + s * kPi; // centered between two uprights
            auto on = [&](float x, float z, float lift) {
                float a = base + x / radius;
                return round(a, radius + bulge(a, .47f + z) + lift, .47f + z);
            };
            f.sheet(40, 6, white, [&](float u, float v, SurfaceAttrs &) { return on(.48f * (1 - 2 * u), .11f * (2 * v - 1), .006f); });
            f.text("DIP SITE", .125f, black, [&](float x, float z) { return on(x, z, .011f); });
        }

        Frame h = group("Hoop and folding uprights", frame);
        for (int i = 0; i < posts; i++) {
            float a = i * kTwoPi / posts, b = (i + 1) * kTwoPi / posts;
            Rng r(seed.child("upright", i));
            float lean = r.range(-.012f, .012f);
            Vec3 top = round(a, radius + .006f, height), next = round(b, radius + .006f, height);
            Vec3 foot = round(a + lean, radius + .075f, .02f), prop = round(a + lean * 1.5f, radius + .44f, .03f);
            // Straight hoop segments sag a touch at the hinge pins.
            h.pipe({top, lerp(top, next, .33f) - Z * .017f, lerp(top, next, .67f) - Z * .017f, next}, .0215f, steel, 9, 10);
            Vec3 out = normalize(top - round(a, 0, height));
            h.rod(top + out * .055f - Z * .01f, foot, .0205f, steel, 11);
            h.rod(top + out * .06f - Z * .16f, prop, .0165f, steel, 10);
            h.rod(lerp(top + out * .055f, foot, .74f), lerp(top + out * .06f - Z * .16f, prop, .74f), .011f, steel, 8);
            h.box(top + out * .055f - Z * .03f, {.075f, .075f, .08f}, bright, .012f);
            h.rod(top + out * .1f - Z * .03f, top + out * .01f - Z * .03f, .0075f, black, 7);
            for (Vec3 p : {foot, prop}) h.local(Mat4::translation({p.x, p.y, .008f}) * Mat4::rotation_z(a)).box({}, {.13f, .11f, .014f}, steel, .004f);
            // Lower spreader cable keeps the uprights from walking outward.
            Vec3 fa = round(a, radius + .085f, .2f), fb = round(b, radius + .085f, .2f), mid = (fa + fb) * .5f + normalize((fa + fb) * .5f - round(0, 0, .2f)) * .1f;
            h.pipe({fa, mid, fb}, .0055f, black, 5, 12);
            for (int k = 1; k < 6; k++) {
                float q = lerpf(a, b, k / 6.f);
                h.box(round(q, radius + .046f, height - .085f), {.014f, .014f, .17f}, black, .003f);
            }
        }

        auto m = asset.custom_materials.get(mat_id(B::ShallowWater));
        m.name = "tank_water";
        m.transmittance = Spectrum12::from_rgb_and_nir({.42f, .76f, .78f}, .03f);
        m.bump_strength = .085f;
        m.bump_scale = 6;
        MaterialId id = asset.custom_materials.register_material(m);
        // Follows the swollen wall so the free surface closes against the vinyl.
        group("Water surface", pond).sheet(n, 18, id, [&](float u, float v, SurfaceAttrs &) {
            float ang = u * kTwoPi;
            return round(ang, (radius - .016f + bulge(ang, level)) * (1 - v), level);
        });
    }

    // Flat-welded pillow: rounded shoulders, puckered seams and lifting handles.
    void bladder() {
        Frame f = group("Pillow bladder", pillow, at(bag.x, bag.y, .045f) * Mat4::rotation_z(-.02f));
        constexpr Vec2 half{2.2f, 1.58f};
        float full = .66f * clampf(params.get_float("bladder_fill", 1), .25f, 1.1f);
        auto outline = [&](float s, float t) {
            // Water pulls the long edges inward and leaves the corners as ears.
            float pull = .055f * (1 - s * s) * std::abs(t), draw = .055f * (1 - t * t) * std::abs(s);
            return Vec3{half.x * s * (1 - draw), half.y * t * (1 - pull), 0};
        };
        auto top = [&](float s, float t) {
            Vec3 p = outline(s, t);
            float a = 1 - std::pow(std::abs(s), 3.6f), b = 1 - std::pow(std::abs(t), 3.6f);
            float swell = std::pow(std::max(0.f, a), .52f) * std::pow(std::max(0.f, b), .52f);
            float edge = std::max(std::abs(s), std::abs(t)), rim = smoothstep(.55f, .97f, edge) * (1 - smoothstep(.985f, 1, edge));
            // Tension folds run square to the nearest seam and splay at the corners.
            float across = std::abs(s) * half.x > std::abs(t) * half.y + (half.x - half.y) ? p.y : p.x;
            float corner = saturate(std::abs(s) + std::abs(t) - 1.25f);
            float pucker = gradient_noise(phase + Vec3{across * 7.5f, edge * 1.6f, s > 0 ? 3.f : 9.f});
            float splay = std::sin(18 * std::atan2(std::abs(t) - .55f, std::abs(s) - .55f)) * corner;
            p.z = .11f + full * swell * (1 + .035f * gradient_noise(phase + p * .8f)) + .034f * pucker * rim + .045f * splay * rim;
            return p;
        };
        f.sheet(150, 110, olive, [&](float u, float v, SurfaceAttrs &a) {
            float s = std::sin((u - .5f) * kPi), t = std::sin((v - .5f) * kPi);
            Vec3 p = top(s, t);
            // Dust collects in the crown sag and along the welds.
            a.wear = saturate(wear * (.35f + .7f * fbm(phase + p * 1.6f, 3) + .5f * smoothstep(.85f, 1, std::max(std::abs(s), std::abs(t)))));
            a.color_jitter = .3f * gradient_noise(phase + p * 1.1f);
            return p;
        });
        // Underside rolls from the weld to its contact patch.
        f.sheet(4 * 44, 8, olive, [&](float u, float v, SurfaceAttrs &) {
            float k = (1 - u) * 4;
            int side = std::min(3, int(k));
            float e = std::sin((k - side - .5f) * kPi);
            float s = side == 0 ? e : side == 1 ? 1 : side == 2 ? -e : -1, t = side == 0 ? -1 : side == 1 ? e : side == 2 ? 1 : -e;
            float in = 1 - .13f * (1 - v);
            Vec3 p = lerp(outline(s, t) * in, top(s, t), v);
            p.z = lerpf(-.005f, top(s, t).z, std::pow(v, 1.6f));
            return p;
        });
        auto strip = [&](float s0, float t0, float s1, float t1, float w, MaterialId id) {
            f.sheet(60, 2, id, [&](float u, float v, SurfaceAttrs &) {
                float s = lerpf(s0, s1, u), t = lerpf(t0, t1, u);
                (s0 == s1 ? s : t) += (s0 == s1 ? -1 : 1) * (v - .5f) * w;
                return top(s, t) + Z * .007f;
            });
        };
        for (float s : {-.48f, 0.f, .48f}) strip(s, -.985f, s, .985f, .022f, black);
        // Bright webbing handles along the seam.
        for (float t : {-.965f, .965f})
            for (float s : {-.72f, -.24f, .24f, .72f}) {
                Vec3 a = top(s - .045f, t), b = top(s + .045f, t);
                Vec3 up{0, t * .11f, .07f};
                f.pipe({a, a + up, b + up, b}, .016f, cone_vinyl, 7, 20);
                f.box((a + b) * .5f + Z * .008f, {.28f, .1f, .012f}, cone_vinyl, .003f);
            }
        for (float s : {-.978f, .978f})
            for (float t : {-.5f, .5f}) {
                Vec3 a = top(s, t - .05f), b = top(s, t + .05f), up{s * .11f, 0, .07f};
                f.pipe({a, a + up, b + up, b}, .016f, cone_vinyl, 7, 20);
                f.box((a + b) * .5f + Z * .008f, {.1f, .24f, .012f}, cone_vinyl, .003f);
            }
        auto decal = [&](float x, float y, float lift) { return top((x + .12f) / half.x, y / half.y) + Z * lift; };
        f.sheet(40, 12, white, [&](float u, float v, SurfaceAttrs &) { return decal(.98f * (1 - 2 * u), .56f + .34f * (1 - v) - .1f, .008f); });
        f.text("RETARDANT", .22f, red, [&](float x, float z) { return decal(-x, .63f - z, .014f); });
        // Vent and filler flanges welded to the crown.
        for (float s : {-.62f, .62f}) {
            Vec3 p = top(s, -.28f);
            Frame v = f.as(fittings).offset(p.x, p.y, p.z - .008f);
            v.lathe({{.19f, 0}, {.185f, .016f}, {.12f, .02f}}, olive, 30, false, -.6f);
            v.lathe({{.115f, .01f}, {.115f, .035f}, {.06f, .038f}, {.06f, .1f}, {.075f, .1f}, {.075f, .13f}, {0, .135f}}, bright, 24);
            for (int i = 0; i < 8; i++) v.rod({.093f * std::cos(i * .785f), .093f * std::sin(i * .785f), .03f}, {.093f * std::cos(i * .785f), .093f * std::sin(i * .785f), .046f}, .008f, steel, 6);
        }
    }

    void containment() {
        Frame f = group("Containment berm", wall, at(bag.x, bag.y, 0));
        constexpr float tall = .33f, thick = .05f, corner = .22f;
        // Rounded rectangle walked counterclockwise, offset outward by d.
        auto track = [&](float u, float d) {
            float a = 2 * (berm.x - corner), b = 2 * (berm.y - corner), c = kHalfPi * corner, total = 2 * (a + b) + 4 * c, s = u < 1 ? u * total : 0;
            for (int k = 0; k < 4; k++) {
                float len = k & 1 ? b : a;
                Vec3 dir = k == 0 ? X : k == 1 ? Y : k == 2 ? -X : -Y, n{dir.y, -dir.x, 0};
                Vec3 start = dir * (-.5f * len) + n * (k & 1 ? berm.x : berm.y);
                if (s <= len) return start + dir * s + n * d;
                s -= len;
                if (s <= c) {
                    float t = s / corner;
                    Vec3 center = start + dir * len - n * corner;
                    return center + (n * std::cos(t) + dir * std::sin(t)) * (corner + d);
                }
                s -= c;
            }
            return Vec3{};
        };
        f.sheet(420, 14, vinyl, [&](float u, float v, SurfaceAttrs &a) {
            constexpr std::array<Vec2, 8> section{{{.075f, .008f}, {.02f, .03f}, {.012f, tall - .02f}, {0, tall}, {-thick, tall}, {-thick - .012f, tall - .02f}, {-thick - .03f, .05f}, {-thick - .16f, .016f}}};
            int i = std::min(int(v * 7), 6);
            Vec2 q = section[i] + (section[i + 1] - section[i]) * (v * 7 - i);
            Vec3 p = track(u, 0), w = phase + p * 2.6f;
            float slump = saturate(q.y / tall);
            q.x += .022f * gradient_noise(w) * slump + .008f * gradient_noise(w * 4.5f);
            q.y *= 1 + .06f * gradient_noise(w * .7f);
            a.wear = saturate(wear * (.3f + .9f * std::exp(-q.y * 14) + .3f * gradient_noise(w * 2)));
            p = track(u, q.x);
            p.z = q.y;
            return p;
        });
        f.sheet(80, 60, vinyl, [&](float u, float v, SurfaceAttrs &a) {
            Vec3 p{(2 * u - 1) * (berm.x - .15f), (2 * v - 1) * (berm.y - .15f), 0};
            float fold = gradient_noise(phase + p * Vec3{2.1f, 3.4f, 1});
            p.z = .016f + .018f * std::pow(saturate(1 - 4 * std::abs(fold)), 2.f);
            a.wear = saturate(wear * (.55f + fbm(phase + p * 1.2f, 3)));
            a.moisture = .5f * smoothstep(.05f, .3f, gradient_noise(phase + p * .9f));
            return p;
        });
        // Angle brackets prop the wall from outside.
        for (int i = 0; i < 26; i++) {
            Vec3 p = track((i + .5f) / 26, .03f), q = track((i + .5f) / 26, .25f), r = track((i + .5f) / 26, .22f);
            f.beam(p + Z * .02f, p + Z * .3f, .035f, .008f, bright, .002f);
            f.beam(p + Z * .012f, q + Z * .012f, .035f, .008f, bright, .002f);
            f.beam(p + Z * .25f, r + Z * .02f, .02f, .006f, bright, .002f);
        }
        // Transfer slurry that weeped from the coupling into the low corner.
        MaterialId spill = slurry;
        f.sheet(48, 10, spill, [&](float u, float v, SurfaceAttrs &) {
            float a = u * kTwoPi, r = (1 - v) * (.34f + .13f * gradient_noise(phase + Vec3{std::cos(a) * 1.8f, std::sin(a) * 1.8f, 0}));
            return Vec3{-2.25f + 1.1f * r * std::cos(a), 1.62f + .55f * r * std::sin(a), .038f};
        });
    }

    void motor_pump(Mat4 xf) {
        Frame f = group("Portable centrifugal pump", pump, xf);
        f.box({0, 0, .015f}, {1.05f, .82f, .02f}, ply, .003f, -.2f);
        for (float y : {-.25f, .25f}) {
            f.pipe({{-.4f, y, .06f}, {.4f, y, .06f}}, .017f, black, 10, 2);
            f.pipe({{-.4f, y, .06f}, {-.43f, y, .1f}, {-.43f, y, .56f}, {-.39f, y, .61f}, {.39f, y, .61f}, {.43f, y, .56f}, {.43f, y, .1f}, {.4f, y, .06f}}, .017f, black, 10, 56);
        }
        for (float x : {-.4f, .4f})
            for (float z : {.06f, .61f}) f.rod({x, -.25f, z}, {x, .25f, z}, .017f, black, 10);
        for (float x : {-.28f, .28f})
            for (float y : {-.18f, .18f}) f.rod({x, y, .025f}, {x, y, .07f}, .03f, rubber, 12);
        f.box({0, 0, .078f}, {.7f, .42f, .018f}, steel, .003f);
        // Air-cooled single: finned barrel, shroud with recoil starter, tank, muffler.
        f.box({.16f, 0, .19f}, {.24f, .26f, .2f}, bright, .025f);
        Frame cyl = f.local(at(.16f, .06f, .27f) * Mat4::rotation_x(-.42f));
        for (int i = 0; i < 8; i++) cyl.box({0, 0, .02f + .02f * i}, {.2f, .18f, .007f}, bright, .003f);
        cyl.box({0, 0, .09f}, {.15f, .13f, .17f}, bright, .01f);
        Frame fan = f.local(at(.285f, 0, .27f) * Mat4::rotation_y(kHalfPi));
        fan.lathe({{.155f, 0}, {.155f, .045f}, {.13f, .075f}, {.075f, .08f}, {.07f, .1f}, {0, .105f}}, red, 32);
        for (int i = 0; i < 14; i++) fan.local(Mat4::rotation_z(i * kTwoPi / 14)).box({.103f, 0, .0785f}, {.045f, .011f, .004f}, black, .001f);
        fan.rod({0, .11f, .07f}, {0, .15f, .1f}, .012f, black, 8);
        f.box({.13f, -.05f, .52f}, {.3f, .25f, .13f}, red, .035f);
        f.offset(.13f, -.05f, .583f).lathe({{.034f, 0}, {.034f, .022f}, {0, .025f}}, black, 18);
        f.local(at(.13f, .19f, .47f) * Mat4::rotation_y(kHalfPi)).lathe({{0, -.12f}, {.055f, -.11f}, {.06f, -.09f}, {.06f, .09f}, {.055f, .11f}, {0, .12f}}, mat_id(B::RustedSteel), 20);
        f.box({.0f, -.17f, .4f}, {.12f, .07f, .13f}, black, .015f);
        // Volute, suction eye on the end and discharge riser with a gate valve.
        Frame v = f.as(fittings).local(at(-.13f, 0, .24f) * Mat4::rotation_y(-kHalfPi));
        v.lathe({{0, -.06f}, {.13f, -.055f}, {.165f, -.02f}, {.17f, .03f}, {.15f, .07f}, {.09f, .09f}, {.066f, .1f}, {.066f, .17f}}, bright, 34, true);
        v.lathe({{.082f, .15f}, {.082f, .2f}, {.05f, .2f}}, brass, 22);
        for (int i = 0; i < 8; i++) v.rod({.15f * std::cos(i * .785f), .15f * std::sin(i * .785f), -.03f}, {.15f * std::cos(i * .785f), .15f * std::sin(i * .785f), .065f}, .009f, steel, 6);
        Frame d = f.as(fittings);
        d.pipe({{-.16f, .1f, .28f}, {-.16f, .13f, .38f}, {-.16f, .15f, .45f}, {-.16f, .22f, .49f}, {-.16f, .3f, .49f}}, .043f, bright, 16, 24);
        d.box({-.16f, .33f, .49f}, {.13f, .09f, .13f}, brass, .025f);
        d.rod({-.16f, .33f, .55f}, {-.16f, .33f, .62f}, .012f, steel, 8);
        d.box({-.16f, .37f, .625f}, {.03f, .15f, .016f}, red, .006f);
        d.rod({-.16f, .37f, .49f}, {-.16f, .47f, .49f}, .052f, brass, 18);
        d.rod({-.16f, .2f, .52f}, {-.16f, .2f, .58f}, .008f, brass, 8);
        d.local(at(-.16f, .215f, .61f) * Mat4::rotation_x(-kHalfPi)).lathe({{0, -.02f}, {.04f, -.018f}, {.042f, .012f}, {.036f, .014f}, {0, .014f}}, steel, 20);
        // Spare fuel beside the plywood pad.
        Frame can = group("Fuel can", supply, xf * at(.82f, .12f, 0) * Mat4::rotation_z(.4f));
        can.box({0, 0, .17f}, {.34f, .19f, .32f}, red, .035f);
        can.pipe({{-.1f, 0, .32f}, {-.09f, 0, .39f}, {.06f, 0, .39f}, {.08f, 0, .33f}}, .015f, red, 9, 18);
        can.pipe({{.12f, 0, .32f}, {.13f, 0, .37f}, {.19f, 0, .43f}, {.24f, 0, .45f}}, .017f, yellow, 9, 14);
    }

    // Lay-flat line on the ground: gentle wandering, with a slight rise at kinks.
    Points wander(const Points &p, int n, float loose, uint64_t key) const {
        Points q;
        for (int i = 0; i <= n; i++) {
            float t = float(i) / n, s = std::sin(kPi * t);
            Vec3 v = along(p, t), w = phase + Vec3{t * n * .16f, float(key) * 7, 0};
            v.x += loose * s * gradient_noise(w);
            v.y += loose * s * gradient_noise(w + Z * 5);
            q.push_back(v);
        }
        return q;
    }
    void line(const Points &p, float r, MaterialId id, const char *name, float tint = 0) {
        CurveSet c;
        c.name = name;
        c.type = CurveSet::CurveType::RoundBSpline;
        c.material = id;
        c.part = hose_part;
        std::vector<float> radii;
        for (size_t i = 0; i < p.size(); i++) radii.push_back(r * (1 + .05f * gradient_noise(p[i] * 3 + phase)));
        c.add_strand(p, radii, tint);
        asset.curves.push_back(std::move(c));
    }
    void coupling(Vec3 p, Vec3 d, float r) {
        d = normalize(d);
        Frame f = group("Hose coupling", fittings);
        f.rod(p - d * .06f, p + d * .06f, r * 1.22f, brass, 18);
        f.rod(p - d * .012f, p + d * .028f, r * 1.42f, brass, 8);
    }
    void plumbing(Vec3 pump_at) {
        // Wire-reinforced suction line lifts over the hoop to a floating strainer.
        float a = .9f;
        Vec3 over = round(a, radius + .03f, height + .15f), in = round(a + .05f, radius - .5f, level + .12f);
        Vec3 inlet = pump_at + Vec3{-.33f, 0, .24f};
        Points s{inlet, inlet + Vec3{-.2f, -.02f, 0}, inlet + Vec3{-.48f, -.1f, .12f}, over + Vec3{.34f, .24f, -.32f}, over, in, round(a + .1f, radius - .85f, .5f), round(a + .15f, radius - 1.05f, .33f)};
        float run = 0;
        for (int i = 0; i < 80; i++) run += length(along(s, (i + 1) / 80.f) - along(s, i / 80.f));
        int coils = int(run / .034f);
        Frame f = group("Suction hose", hose_part);
        f.hose(s, 18, coils * 4, rubber, [&](float v) { return .053f + .0045f * std::cos(kTwoPi * coils * v); });
        Vec3 end = s.back();
        f.as(fittings).rod(end + Vec3{0, 0, -.2f}, end + Vec3{.01f, .01f, .03f}, .08f, bright, 18);
        coupling(inlet + X * -.02f, X, .056f);

        // Discharge to the bladder, a branch to the mixing area and a spare roll.
        Vec3 out = pump_at + Vec3{-.16f, .47f, .49f};
        Vec3 port = bag + Vec3{-berm.x + .52f, 1.12f, .16f};
        Points main{out, out + Vec3{0, .18f, -.02f}, out + Vec3{.12f, .42f, -.3f}, out + Vec3{.5f, .6f, -.44f}, {2.45f, 3.15f, .05f}, {2.95f, 2.45f, .05f}, {2.25f, 1.55f, .05f}, {1.45f, 1.1f, .06f}, {1.02f, .72f, .2f}, {1.1f, .42f, .41f}, {1.18f, .15f, .3f}, {1.17f, -.1f, .15f}, port};
        line(wander(main, 60, .07f, 1), .041f, canvas, "Discharge line");
        coupling(out + Y * .04f, Y, .042f);
        coupling({2.62f, 2.72f, .055f}, {-.5f, -1, 0}, .042f);
        coupling(port + X * -.06f, X, .042f);
        group("Bladder port", fittings).rod(port, port + Vec3{.3f, .0f, .0f}, .05f, bright, 16);

        Points branch{{2.62f, 2.66f, .05f}, {3.3f, 2.2f, .04f}, {4.2f, 1.95f, .04f}, {4.9f, 2.55f, .04f}, {4.35f, 3.2f, .04f}, {3.55f, 3.1f, .04f}, {3.35f, 3.75f, .04f}, {4.3f, 4.15f, .04f}, {5.15f, 3.85f, .04f}};
        line(wander(branch, 56, .12f, 2), .028f, lined, "Wash-down line");
        Frame n = group("Nozzle", fittings);
        n.rod({5.13f, 3.86f, .045f}, {5.36f, 3.78f, .05f}, .027f, brass, 14, 0, .7f);
        n.rod({5.35f, 3.783f, .05f}, {5.43f, 3.755f, .052f}, .031f, red, 14, 0, 1.15f);
        // Tight double-donut roll waiting on edge of the pad.
        Points roll;
        for (int i = 0; i <= 150; i++) {
            float t = i * kTwoPi / 15, r = .07f + .026f * t / kTwoPi;
            roll.push_back({.55f + r * std::cos(t), 4 + r * std::sin(t), .042f + .004f * std::sin(i * .7f)});
        }
        line(roll, .016f, canvas, "Rolled spare hose", .2f);
        line([&] { auto q = roll; for (auto &v : q) v.z += .034f; return q; }(), .016f, canvas, "Rolled spare hose", -.1f);
    }

    void cone(float x, float y, float turn, bool fallen = false) {
        Mat4 xf = at(x, y, .014f) * Mat4::rotation_z(turn);
        if (fallen) xf = xf * at(0, 0, .17f) * Mat4::rotation_y(kHalfPi - .24f);
        Frame f = group("Safety cone", cones, xf);
        f.box({0, 0, .015f}, {.36f, .36f, .03f}, rubber, .01f);
        f.lathe({{.13f, .03f}, {.095f, .25f}, {.078f, .355f}, {.062f, .455f}, {.026f, .68f}, {0, .68f}}, cone_vinyl, 24);
        f.lathe({{.0965f, .25f}, {.0795f, .355f}}, white, 24);
        f.lathe({{.067f, .43f}, {.054f, .515f}}, white, 24);
    }
    void stores() {
        Frame f = group("Concentrate pails", supply);
        auto pail = [&](Vec3 p, float turn, bool open) {
            Frame q = f.local(Mat4::translation(p) * Mat4::rotation_z(turn));
            q.lathe({{0, 0}, {.128f, .002f}, {.13f, .02f}, {.144f, .3f}, {.152f, .3f}, {.152f, .325f}, {.146f, .325f}, {.146f, .36f}}, white, 30);
            if (!open) q.lathe({{.153f, .345f}, {.153f, .37f}, {.14f, .374f}, {.135f, .366f}, {0, .366f}}, blue, 30);
            else q.lathe({{.142f, .3f}, {0, .3f}}, slurry, 24);
            q.sheet(14, 4, red, [&](float u, float v, SurfaceAttrs &) {
                float a = kHalfPi + (u - .5f) * 1.5f, z = .09f + .14f * v, r = .1315f + .05f * (z - .02f);
                return Vec3{r * std::cos(a), r * std::sin(a), z};
            });
            q.pipe({{-.152f, 0, .31f}, {-.13f, -.12f, .25f}, {0, -.175f, .21f}, {.13f, -.12f, .25f}, {.152f, 0, .31f}}, .004f, steel, 5, 20);
        };
        Vec3 o{-.05f, -3.35f, 0};
        for (float x : {-.42f, 0.f, .42f}) f.box(o + Vec3{x, 0, .065f}, {.09f, .8f, .09f}, ply, .004f, -.5f);
        for (int i = 0; i < 6; i++) f.box(o + Vec3{0, -.36f + .144f * i, .12f}, {1, .095f, .018f}, ply, .003f, -.25f + .13f * float(i % 3));
        for (int i = 0; i < 6; i++) {
            Rng r(seed.child("pail", i));
            float jx = r.range(-.012f, .012f), jy = r.range(-.012f, .012f), turn = r.range(-.6f, .6f);
            Vec3 p = o + Vec3{(i % 3 - 1) * .32f + jx, (i / 3 - .5f) * .34f + jy, .13f};
            pail(p, turn, false);
            if (i > 2) pail(p + Vec3{.01f, 0, .372f}, turn + .7f, false);
        }
        pail({1.72f, 2.12f, .014f}, .3f, true);
        pail({5.45f, 1.55f, .014f}, 1.1f, false);
        // Staked notice board facing the approach.
        Frame s = group("Site notice", supply, at(-4.95f, 3.55f, 0) * Mat4::rotation_z(.12f));
        for (float x : {-.36f, .36f}) s.box({x, 0, .5f}, {.04f, .035f, 1.56f}, ply, .004f, -.4f);
        s.box({0, .026f, 1.02f}, {.98f, .014f, .56f}, yellow, .003f);
        s.text("NO ENTRY", .125f, black, [](float x, float z) { return Vec3{-x, .0345f, 1.15f + z}; });
        s.text("HELIBASE", .1f, black, [](float x, float z) { return Vec3{-x, .0345f, .96f + z}; });
        s.box({0, .0345f, .85f}, {.86f, .003f, .014f}, black, 0);
    }

    void site(Vec3 pump_at) {
        ground(earth, {6.35f, 5.35f}, .055f, 1.3f, [&](Vec3 &p, SurfaceAttrs &a, Vec4 &tone) {
            float broad = fbm(phase + p * .7f, 4), grit = gradient_noise(phase + p * 9), fine = fbm(phase + p * 3.1f, 3);
            tone = {.158f + .05f * broad, .112f + .038f * broad, .071f + .026f * broad, .215f};
            p.z = .014f * broad + .006f * grit;
            // Grader passes leave faint parallel windrows under the later traffic.
            float pass = std::sin(p.y * 7.2f + .5f * p.x + 2 * broad);
            p.z += .004f * pass;
            tone = tone * (1 + .07f * pass);
            float ring = length(p - pool) - radius;
            if (ring < .02f || (std::abs(p.x - bag.x) < berm.x && std::abs(p.y - bag.y) < berm.y)) p.z = -.03f; // stay under the liners
            float splash = std::exp(-std::pow(std::max(0.f, ring) / (.55f + .5f * fine), 2.f)) * float(ring > -.2f);
            float weep = std::exp(-length_sq(p - pump_at) / .8f);
            float soak = saturate(.85f * splash * (.6f + fine) + .8f * weep + .25f * wet);
            tone = mix(tone, {.062f, .042f, .026f, .1f}, .82f * soak);
            // Dried slurry around the transfer point and the filler hose.
            float d1 = length((p - Vec3{1.35f, 1.35f, 0}) * Vec3{.8f, 1.1f, 1}), d2 = length((p - Vec3{4.6f, 1.7f, 0}) * Vec3{.55f, 1.3f, 1}), d3 = length(p - Vec3{1.75f, 2.2f, 0});
            float stain = std::max({smoothstep(1.15f, .1f, d1 + 1.1f * fine), .8f * smoothstep(.9f, .1f, d2 + 1.2f * fine), smoothstep(.5f, .1f, d3 + .5f * fine)});
            float drops = smoothstep(.4f, .52f, gradient_noise(phase + p * 6.3f)) * smoothstep(3, 1, std::min(d1, d2));
            tone = mix(tone, {.255f, .062f, .042f, .3f}, saturate(.8f * stain + .6f * drops));
            a.moisture = saturate(.4f * soak + .15f * stain);
            a.color_jitter = .3f * grit;
        });
        stones(rock, {5.8f, 4.8f}, 4200, .03f, [&](float x, float y) {
            bool inside = length(Vec3{x, y, 0} - pool) < radius + .1f || (std::abs(x - bag.x) < berm.x + .08f && std::abs(y - bag.y) < berm.y + .08f);
            return inside ? -1.f : .014f;
        });
    }

    void build() {
        tank();
        bladder();
        containment();
        Vec3 pump_at{1.15f, 2.7f, .014f};
        motor_pump(Mat4::translation(pump_at));
        plumbing(pump_at);
        stores();
        cone(-5.55f, 2.35f, .3f);
        cone(-.35f, 3.5f, .8f);
        cone(3.0f, 4.35f, .1f);
        cone(5.75f, 2.75f, .5f);
        cone(-5.6f, -2.6f, 1.1f);
        cone(-2.2f, -3.75f, .2f);
        cone(1.6f, -4.35f, .9f, env.wind_damage > .3f);
        site(pump_at);
        if (env.snow_load > .02f) {
            MaterialId snow = finish("settled_snow", {.8f, .84f, .88f}, .74f, .9f, {.detail = D::SnowSparkle});
            group("Bladder snow", pillow, at(bag.x, bag.y, .16f)).sheet(50, 40, snow, [&](float u, float v, SurfaceAttrs &) {
                float s = 1.7f * u - .85f, t = 1.7f * v - .85f, edge = smoothstep(0, .2f, std::min({u, v, 1 - u, 1 - v}));
                float swell = std::pow((1 - std::pow(std::abs(s), 3.6f)) * (1 - std::pow(std::abs(t), 3.6f)), .52f);
                return Vec3{2.2f * s, 1.58f * t, .66f * swell - .03f + .16f * env.snow_load * edge * (1 + .5f * gradient_noise(phase + Vec3{s * 4, t * 4, 0}))};
            });
        }
    }
};

bool generate_asset(Seed seed, const AssetParams &params, const EnvState &env, AssetGeometry &out) {
    out.asset_name = "wildfire_retardant_bladder_pad";
    out.category = "structure.emergency";
    DipSite dip(out, seed, env, params);
    dip.build();
    auto &h = out.terrain_hint;
    h.patch_radius = 18;
    h.slope_deg = 1;
    h.relief_amplitude = .3f;
    h.accent_material = mat_id(B::SierraSoil);
    h.accent_radius = 9; // also sets the reach of scattered grass and stones
    h.grass_density = .6f;
    h.preferred_camera_dist = 14;
    h.preferred_target_z = .6f;
    float water = kPi * dip.radius * dip.radius * dip.level * 1000;
    dip.finalize(water + 5600, {6.3f, 5.3f});
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("wildfire_retardant_bladder_pad", "structure.emergency",
                    "Helibase dip site with a folding-frame water tank, retardant bladder in a spill berm, pump and hoses",
                    generate_asset)
