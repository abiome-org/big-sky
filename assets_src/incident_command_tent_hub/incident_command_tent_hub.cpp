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
    case '5': return {31, 16, 30, 1, 1, 1, 30};
    case 'A': return {14, 17, 17, 31, 17, 17, 17};
    case 'C': return {15, 16, 16, 16, 16, 16, 15};
    case 'D': return {30, 17, 17, 17, 17, 17, 30};
    case 'E': return {31, 16, 16, 30, 16, 16, 31};
    case 'I': return {31, 4, 4, 4, 4, 4, 31};
    case 'L': return {16, 16, 16, 16, 16, 16, 31};
    case 'M': return {17, 27, 21, 21, 17, 17, 17};
    case 'N': return {17, 25, 21, 19, 17, 17, 17};
    case 'O': return {14, 17, 17, 17, 17, 17, 14};
    case 'S': return {15, 16, 16, 14, 1, 1, 30};
    case 'T': return {31, 4, 4, 4, 4, 4, 4};
    case 'U': return {17, 17, 17, 17, 17, 17, 14};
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

// Arched shelter with its long axis on local X. Fabric hangs between the ribs.
struct Shell {
    float length, width, height;
    int bays;
    float sag, lean;
    Vec3 phase;

    Vec3 rim(float a) const {
        float c = std::cos(kPi * a), s = std::max(0.f, std::sin(kPi * a));
        float z = height * std::pow(s, .76f);
        return {0, -std::copysign(std::pow(std::abs(c), .82f), c) * width * .5f + lean * z, z};
    }
    // Wall height below the arch at a lateral station.
    float roof(float y) const {
        float c = std::pow(saturate(std::abs(2 * y / width)), 1 / .82f);
        return height * std::pow(std::sqrt(std::max(0.f, 1 - c * c)), .76f);
    }
    Vec3 out(float a) const {
        Vec3 t = rim(std::min(1.f, a + .01f)) - rim(std::max(0.f, a - .01f));
        return normalize(Vec3{0, -t.z, t.y});
    }
    Vec3 skin(float u, float a, float lift = 0) const {
        Vec3 p = rim(a);
        p.x = (u - .5f) * length;
        float bay = u * bays, f = bay - std::floor(bay), s = std::sin(kPi * a);
        float hang = std::pow(std::sin(kPi * f), .8f) * (.35f + .65f * s);
        // Tension folds run from each rib foot toward the middle of the bay.
        float fold = gradient_noise(phase + Vec3{p.x * 5.5f + 2.3f * std::abs(f - .5f) * (1 - s), a * 2.6f, 0});
        float ripple = gradient_noise(phase + Vec3{p.x * 17, a * 7, 4});
        float d = sag * hang * (1 + .5f * fold) + .012f * fold + .004f * ripple * hang;
        return p + out(a) * (lift - d);
    }
};

struct Tent {
    Shell shell;
    MaterialId skin, webbing;
    Mat4 xf;
};

struct CommandHub : Site {
    using Site::Site;
    float blow = saturate(env.wind_damage), fade = saturate(env.age);

    PartId canvas = part("Shelter fabric", "tent.canvas");
    PartId frame = part("Arched ribs and webbing", "tent.frame");
    PartId window = part("Vinyl windows", "tent.window");
    PartId rigging = part("Guy lines and stakes", "tent.rigging");
    PartId interior = part("Shelter floor and fitout", "tent.interior");
    PartId power = part("Diesel generator skid", "equipment.generator");
    PartId hvac = part("Environmental control unit", "equipment.hvac");
    PartId duct = part("Insulated air ducts", "equipment.duct");
    PartId dish = part("Satellite terminal", "equipment.antenna");
    PartId furniture = part("Briefing furniture", "equipment.furniture");
    PartId cases = part("Equipment cases", "equipment.case");
    PartId earth = part("Compacted gravel pad", "ground.gravel");
    PartId rock = part("Loose gravel", "ground.gravel");

    MaterialId olive = cloth("olive_drab_canvas", lerp({.082f, .083f, .043f}, {.15f, .14f, .083f}, fade * .5f), .31f);
    MaterialId white = cloth("white_shelter_vinyl", lerp({.63f, .63f, .59f}, {.51f, .49f, .42f}, fade * .5f), .61f);
    MaterialId strap = cloth("dark_webbing", {.026f, .027f, .02f}, .12f);
    MaterialId floor = cloth("vinyl_ground_floor", {.045f, .047f, .042f}, .09f);
    MaterialId vinyl = finish("smoked_vinyl", {.022f, .026f, .029f}, .05f, .16f, {.coat = .7f, .scale = 5});
    MaterialId yellow = finish("generator_yellow", {.61f, .335f, .022f}, .57f, .38f, {.coat = .35f});
    MaterialId enamel = finish("equipment_white", {.62f, .625f, .6f}, .62f, .37f, {.coat = .3f});
    MaterialId black = finish("satin_black", {.016f, .016f, .017f}, .035f, .52f);
    MaterialId steel = finish("bright_steel", {.46f, .46f, .45f}, .5f, .34f, {.metal = .85f});
    MaterialId duckt = finish("yellow_duct_jacket", {.62f, .37f, .035f}, .58f, .58f, {.scale = 40, .bump = .08f});
    MaterialId laminate = finish("table_laminate", {.54f, .52f, .465f}, .57f, .43f);
    MaterialId polymer = finish("case_polymer", {.021f, .022f, .021f}, .05f, .46f, {.scale = 90, .bump = .08f});
    MaterialId tan = finish("case_desert_tan", {.32f, .235f, .13f}, .42f, .5f, {.scale = 90, .bump = .08f});
    MaterialId orange = finish("signal_orange", {.62f, .115f, .01f}, .6f, .45f);
    MaterialId blue = finish("placard_blue", {.02f, .055f, .19f}, .12f, .4f, {.coat = .3f});
    MaterialId paper = finish("map_paper", {.6f, .59f, .52f}, .66f, .8f);
    MaterialId ink = finish("map_ink", {.13f, .21f, .1f}, .25f, .8f);
    MaterialId cord = finish("guy_cord", {.56f, .54f, .45f}, .6f, .75f);
    MaterialId snow = finish("settled_snow", {.8f, .84f, .88f}, .74f, .9f, {.detail = D::SnowSparkle});

    MaterialId cloth(const char *name, Vec3 rgb, float nir) {
        auto id = finish(name, rgb, nir, .74f, {.scale = 130, .bump = .06f});
        auto m = asset.custom_materials.get(id);
        m.moisture_darkening = .3f;
        m.combustibility = .55f;
        m.density_kg_m3 = 620;
        return asset.custom_materials.set_material(m);
    }

    // A patch on the shelter wall, u along the tent and a around the arch.
    void applique(Frame f, const Shell &s, float u0, float u1, float a0, float a1, float lift, MaterialId id, int nx, int ny) {
        f.sheet(nx, ny, id, [&](float u, float v, SurfaceAttrs &) { return s.skin(lerpf(u0, u1, u), lerpf(a0, a1, v), lift); });
    }

    void gable(const Tent &t, float side, bool open) {
        const Shell &s = t.shell;
        Frame f = group("Gable wall", canvas, t.xf);
        constexpr float half = .58f, head = 2.02f;
        float end = side * s.length * .5f, reach = s.width * .497f;
        auto wall = [&](float y0, float y1, float z0, bool to_roof, float top, int nx, int ny) {
            if (side < 0) std::swap(y0, y1);
            f.sheet(nx, ny, t.skin, [&](float u, float v, SurfaceAttrs &a) {
                float y = lerpf(y0, y1, u), z1 = to_roof ? s.roof(y) : top;
                float z = lerpf(z0, std::max(z1, z0), v);
                float slack = std::sin(kPi * v) * (.045f + .045f * gradient_noise(s.phase + Vec3{y * 3, z * 1.2f, side}));
                a.color_jitter = -.35f * (1 - smoothstep(0, .5f, z));
                return Vec3{end - side * slack * smoothstep(half, half + .3f, std::abs(y)), y + s.lean * z, z};
            });
        };
        wall(-reach, -half, 0, true, 0, 22, 26);
        wall(half, reach, 0, true, 0, 22, 26);
        wall(-half, half, head, true, 0, 14, 8);
        // Folded perimeter binding hides the seam between the wall and the arch.
        Points arc;
        for (int i = 0; i <= 28; i++) {
            Vec3 p = s.rim(.004f + .992f * i / 28.f);
            arc.push_back({end + side * .012f, p.y, p.z});
        }
        f.as(frame).pipe(arc, .026f, t.webbing, 6, 56);
        for (float y : {-half, half}) f.as(frame).box({end + side * .012f, y + s.lean, head * .5f}, {.018f, .055f, head}, t.webbing, .002f);
        f.as(frame).box({end + side * .012f, s.lean * head, head}, {.018f, 2 * half + .05f, .055f}, t.webbing, .002f);
        if (open) {
            // Door curtain rolled and tied under the header, plus the half left hanging.
            f.sheet(20, 26, t.skin, [&](float u, float v, SurfaceAttrs &) {
                float ang = v * kTwoPi, r = .085f + .012f * std::sin(u * 34) + .01f * gradient_noise(s.phase + Vec3{u * 9, v * 4, 0});
                return Vec3{end + side * .09f + r * std::cos(ang), side * (half - 2 * half * u), head - .02f + r * std::sin(ang)};
            });
            for (float y : {-.32f, .34f}) f.as(frame).box({end + side * .1f, y, head - .02f}, {.21f, .04f, .21f}, t.webbing, .03f);
            f.sheet(12, 20, t.skin, [&](float u, float v, SurfaceAttrs &) {
                float gather = std::sin(u * 21) * .035f * (.4f + v);
                return Vec3{end + side * (.03f + gather), side * (-half + .26f * u * (1 - .35f * std::sin(kPi * v))), head * v};
            });
            Frame in = f.as(interior);
            in.box({end - side * 1.55f, -.35f, .74f}, {.75f, 1.5f, .035f}, laminate);
            for (float y : {-1.f, .3f}) in.box({end - side * 1.55f, y, .36f}, {.6f, .04f, .72f}, black);
            in.box({end - side * 1.6f, -.5f, .9f}, {.03f, .38f, .26f}, vinyl);
        } else {
            f.sheet(14, 20, t.skin, [&](float u, float v, SurfaceAttrs &) {
                float y = side * half * (2 * u - 1), z = head * v;
                return Vec3{end - side * (.03f + .022f * gradient_noise(s.phase + Vec3{y * 5, z * 1.7f, 9})), y + s.lean * z, z};
            });
            f.as(frame).box({end - side * .005f, .02f, head * .5f}, {.012f, .035f, head}, strap, .002f);
            f.as(window).box({end - side * .004f, side * -.3f, 1.42f}, {.02f, .34f, .42f}, vinyl, .003f);
        }
        f.as(interior).box({end + side * .28f, 0, .022f}, {.55f, 1.15f, .02f}, strap, .006f);
    }

    void tent(const Tent &t, int west, int east, Seed key) {
        const Shell &s = t.shell;
        Frame f = group("Shelter fabric", canvas, t.xf);
        f.sheet(int(s.length / .065f), 60, t.skin, [&](float u, float v, SurfaceAttrs &a) {
            Vec3 p = s.skin(u, v);
            // Dust settles low on the walls and rain channels run down the bays.
            float low = 1 - smoothstep(0, .55f, p.z);
            float bay = u * s.bays;
            a.color_jitter = .22f * gradient_noise(s.phase + p * 1.3f) - .5f * low * wear +
                             .1f * hash_float(uint32_t(bay) + 91u * uint32_t(s.length * 100));
            a.wear = saturate(wear * (.25f + .75f * low + .5f * gradient_noise(s.phase + Vec3{p.x * 3, 0, p.z * .5f})));
            return p;
        });
        for (int i = 0; i <= s.bays; i++) {
            Points arc;
            float u = clampf(float(i) / s.bays, .004f, .996f);
            for (int k = 0; k <= 26; k++) arc.push_back(s.skin(u, .004f + .992f * k / 26.f, .005f));
            f.as(frame).pipe(arc, .038f, t.skin, 8, 52, -.45f);
            // Reinforced foot pocket and anchor strap.
            for (float a : {.05f, .95f}) {
                Vec3 p = s.skin(u, a, .03f);
                f.as(frame).box(p, {.16f, .04f, .22f}, t.webbing, .01f);
            }
        }
        // Ridge seam and shoulder webbing continue across the bays.
        for (float a : {.3f, .5f, .7f}) applique(f.as(frame), s, .003f, .997f, a - .0045f, a + .0045f, .006f, t.webbing, 90, 1);
        for (float side : {-1.f, 1.f}) {
            f.sheet(int(s.length / .09f), 4, t.skin, [&](float u, float v, SurfaceAttrs &a) {
                float x = side * (u - .5f) * s.length;
                float n = gradient_noise(s.phase + Vec3{x * 3.2f, side * 5, 0});
                a.wear = .7f * wear;
                a.color_jitter = -.45f;
                return Vec3{x, side * (s.width * .5f - .02f + (.31f + .07f * n) * (1 - v)) + 0.f,
                            .02f + .035f * std::sin(kPi * v) * (.6f + n) + .09f * v * v};
            });
        }
        for (int i = 0; i < s.bays; i++)
            for (int side : {0, 1}) {
                float c = (i + .5f) / s.bays, h = .43f / s.length;
                float a0 = side ? .755f : .165f, a1 = side ? .835f : .245f;
                applique(f.as(window), s, c - h, c + h, a0, a1, .018f, vinyl, 12, 8);
                for (float e : {-1.f, 1.f}) {
                    float x = c + e * h;
                    applique(f.as(frame), s, x - .022f / s.length, x + .022f / s.length, a0 - .006f, a1 + .006f, .026f, t.webbing, 1, 8);
                }
                applique(f.as(frame), s, c - h, c + h, a0 - .006f, a0 + .004f, .026f, t.webbing, 12, 1);
                applique(f.as(frame), s, c - .008f / s.length, c + .008f / s.length, a0, a1, .024f, t.webbing, 1, 8);
                // Privacy flap rolled above the opening.
                float top = side ? a0 - .012f : a1 + .012f;
                Points roll;
                for (int k = 0; k <= 8; k++) roll.push_back(s.skin(c - h * 1.08f + 2.16f * h * k / 8, top, .05f));
                f.pipe(roll, .042f, t.skin, 9, 16, .1f);
                for (float e : {-.5f, .5f}) f.as(frame).box(s.skin(c + e * h, top, .05f), {.03f, .1f, .1f}, t.webbing, .02f);
            }
        f.as(interior).box({0, 0, .012f}, {s.length - .04f, s.width - .08f, .024f}, floor, .004f);
        if (west >= 0) gable(t, -1, west);
        if (east >= 0) gable(t, 1, east);

        CurveSet lines;
        lines.name = "Guy lines";
        lines.type = CurveSet::CurveType::RoundBSpline;
        lines.material = cord;
        lines.part = rigging;
        Frame pegs = group("Stakes", rigging);
        for (int i = 0; i <= s.bays; i++)
            for (int side : {0, 1}) {
                Rng r(key.child("guy", 2 * i + side));
                float dx = r.range(-.12f, .12f), reach = r.range(.78f, 1.02f), droop = r.range(.01f, .035f);
                if (r.chance(.45f * blow)) droop = .6f;
                float u = clampf(float(i) / s.bays, .01f, .99f);
                Vec3 a = t.xf.transform_point(s.skin(u, side ? .69f : .31f, .02f));
                Vec3 base = s.rim(side);
                Vec3 foot{(u - .5f) * s.length + dx, base.y + (side ? 1 : -1) * reach, .07f};
                Vec3 away = t.xf.transform_vector({0, side ? -1.f : 1.f, 0});
                foot = t.xf.transform_point(foot);
                if (blocked(foot)) continue;
                Points run;
                for (int k = 0; k <= 6; k++) {
                    float q = k / 6.f;
                    Vec3 p = lerp(a, foot, q) - Z * (droop * std::sin(kPi * q));
                    p.z = std::max(p.z, .03f);
                    run.push_back(p);
                }
                lines.add_strand(run, std::vector<float>(run.size(), .0065f), r.range(-.3f, .3f));
                pegs.rod(foot + away * .09f - Z * .3f, foot - away * .035f + Z * .05f, .011f, steel, 7);
                Vec3 grip = lerp(a, foot, .72f);
                pegs.box(grip - Z * (droop * .77f), {.03f, .03f, .07f}, orange, .006f);
            }
        asset.curves.push_back(std::move(lines));
        if (env.snow_load > .02f)
            group("Roof snow", canvas, t.xf).sheet(int(s.length / .1f), 30, snow, [&](float u, float v, SurfaceAttrs &) {
                float edge = std::min({u, 1 - u, 1.f}) * s.length, a = lerpf(.24f, .76f, v);
                float depth = .19f * env.snow_load * smoothstep(0, .28f, std::min(v, 1 - v)) * smoothstep(0, .3f, edge);
                Vec3 p = s.skin(u, a, -.02f);
                return p + Z * (depth * (1.1f + .5f * gradient_noise(p * 2.2f + s.phase)) + .02f);
            });
    }
    // Keep-out for stakes: the passage between shelters stays walkable.
    static bool blocked(Vec3 p) {
        auto in = [&](float x, float y, float hx, float hy) { return std::abs(p.x - x) < hx && std::abs(p.y - y) < hy; };
        return in(-4, .1f, 1.2f, 1.1f) || in(0, -3.1f, 1, 1.4f) || in(3.2f, 1.2f, 2.2f, 1);
    }

    void vestibule(Mat4 xf, float length, MaterialId skin, uint64_t k) {
        Shell s{length, 1.62f, 2.02f, 4, .075f, 0, phase + Vec3(float(k))};
        Frame f = group("Vestibule tunnel", canvas, xf);
        f.sheet(48, 40, skin, [&](float u, float v, SurfaceAttrs &a) {
            Vec3 p = s.skin(u, v);
            a.color_jitter = .2f * gradient_noise(p * 3 + s.phase) - .4f * (1 - smoothstep(0, .4f, p.z));
            return p;
        });
        for (int i = 0; i <= 4; i++) {
            Points arc;
            for (int j = 0; j <= 20; j++) arc.push_back(s.skin(clampf(i * .25f, .004f, .996f), .004f + .992f * j / 20.f, .004f));
            f.as(frame).pipe(arc, .021f, strap, 6, 40);
        }
        f.as(interior).box({0, 0, .015f}, {length, 1.5f, .025f}, floor);
    }

    void genset(Mat4 xf) {
        Frame f = group("Generator and climate skid", power, xf);
        // Channel skid with fork pockets, carrying both modules.
        for (float y : {-.5f, .5f}) {
            f.box({0, y, .1f}, {3.5f, .1f, .17f}, black, .008f);
            for (float x : {-.55f, .45f}) f.box({x, y * 1.105f, .1f}, {.24f, .012f, .1f}, floor, .004f);
        }
        for (float x : {-1.7f, -.6f, .5f, 1.7f}) f.box({x, 0, .1f}, {.1f, .94f, .14f}, black, .006f);
        for (float x : {-1.77f, 1.77f}) f.rod({x, -.5f, .1f}, {x, .5f, .1f}, .035f, black);
        f.box({0, 0, .195f}, {3.4f, 1.06f, .02f}, steel, .002f);

        // Sound-attenuated canopy, engine and alternator behind hinged doors.
        f.box({.72f, 0, .86f}, {1.96f, 1.02f, 1.32f}, yellow, .045f);
        f.box({.72f, 0, 1.545f}, {2.02f, 1.08f, .06f}, yellow, .025f, -.12f);
        f.box({.72f, 0, .24f}, {1.98f, 1.04f, .07f}, black, .01f);
        for (float s : {-1.f, 1.f}) {
            for (float x : {.27f, .96f}) {
                f.box({x, s * .513f, .9f}, {.655f, .014f, 1.1f}, yellow, .006f, .1f);
                f.box({x + .27f, s * .528f, .92f}, {.05f, .025f, .13f}, black, .008f);
                for (float z : {.5f, 1.3f}) f.rod({x - .325f, s * .524f, z}, {x - .325f, s * .524f, z + .09f}, .012f, steel, 8);
            }
            for (int i = 0; i < 9; i++)
                f.local(Mat4::translation({1.5f, s * .515f, .5f + .085f * i}) * Mat4::rotation_x(s * -.5f)).box({}, {.29f, .012f, .062f}, black, .002f);
            f.text("DIESEL", .085f, black, [&](float x, float z) { return Vec3{.24f - s * x, s * .5215f, 1.36f + z}; });
        }
        for (int i = 0; i < 13; i++)
            f.local(Mat4::translation({1.705f, 0, .38f + .08f * i}) * Mat4::rotation_y(.5f)).box({}, {.012f, .82f, .06f}, black, .002f);
        // Radiator discharge and exhaust on the roof.
        Frame top = f.offset(1.28f, 0, 1.576f);
        top.lathe({{.33f, 0}, {.33f, .035f}, {.3f, .035f}, {.3f, .004f}, {0, .004f}}, black, 36);
        for (float r : {.08f, .15f, .22f, .285f}) top.lathe({{r, .028f}, {r, .036f}, {r - .009f, .036f}}, steel, 32);
        for (int i = 0; i < 6; i++) {
            float a = i * kPi / 6;
            top.rod({-.3f * std::cos(a), -.3f * std::sin(a), .03f}, {.3f * std::cos(a), .3f * std::sin(a), .03f}, .0045f, steel, 5);
        }
        f.pipe({{.35f, .22f, 1.55f}, {.35f, .22f, 1.75f}, {.35f, .22f, 1.86f}, {.31f, .28f, 1.95f}, {.26f, .35f, 1.99f}}, .044f, mat_id(B::RustedSteel), 12);
        f.offset(.35f, .22f, 1.575f).lathe({{.1f, 0}, {.1f, .02f}, {.05f, .02f}}, steel, 20);
        f.offset(.05f, -.3f, 1.575f).lathe({{.055f, 0}, {.055f, .05f}, {0, .05f}}, black, 18);
        for (float x : {.02f, 1.42f}) f.pipe({{x, -.07f, 1.57f}, {x, -.05f, 1.67f}, {x, .05f, 1.67f}, {x, .07f, 1.57f}}, .013f, steel, 7, 12);
        // Control panel with gauges and the distribution receptacles.
        f.box({.02f, .519f, 1.02f}, {.27f, .02f, .5f}, black, .008f);
        f.box({.02f, .532f, 1.15f}, {.19f, .012f, .13f}, vinyl, .004f);
        for (int i = 0; i < 3; i++) f.rod({-.05f + .07f * i, .527f, .9f}, {-.05f + .07f * i, .55f, .9f}, .021f, i ? steel : orange, 12);

        // Heat pump: outdoor fan above, supply and return collars at the sides.
        Frame e = f.as(hvac);
        e.box({-1.02f, 0, .8f}, {1.24f, 1.02f, 1.18f}, enamel, .025f);
        e.box({-1.02f, 0, 1.42f}, {1.29f, 1.07f, .06f}, enamel, .018f, -.1f);
        Frame fan = e.offset(-1.02f, 0, 1.45f);
        fan.lathe({{.4f, 0}, {.38f, .05f}, {.35f, .05f}, {.35f, .006f}, {0, .006f}}, black, 40);
        for (int i = 0; i < 7; i++) fan.lathe({{.05f + .046f * i, .042f}, {.05f + .046f * i, .049f}, {.042f + .046f * i, .049f}}, steel, 32);
        for (int i = 0; i < 4; i++) {
            float a = i * kPi / 4;
            fan.rod({-.35f * std::cos(a), -.35f * std::sin(a), .044f}, {.35f * std::cos(a), .35f * std::sin(a), .044f}, .005f, steel, 5);
        }
        for (int i = 0; i < 5; i++) {
            float a = i * kTwoPi / 5;
            fan.local(Mat4::rotation_z(a) * Mat4::translation({.19f, 0, .022f}) * Mat4::rotation_x(.35f)).box({}, {.28f, .13f, .006f}, steel, .002f, -.6f);
        }
        for (int i = 0; i < 16; i++) e.box({-1.02f, .517f, .5f + .042f * i}, {.96f, .014f, .02f}, steel, .003f, -.4f);
        e.box({-1.02f, .512f, .81f}, {1.02f, .01f, .72f}, black, .003f);
        for (float x : {-1.55f, -.49f}) e.box({x, .522f, .81f}, {.03f, .02f, .8f}, enamel, .004f);
        e.box({-1.02f, .515f, 1.3f}, {.62f, .008f, .1f}, blue, .002f);
        e.text("ECU 5 TON", .06f, enamel, [&](float x, float z) { return Vec3{-1.02f - x, .5205f, 1.3f + z}; });
    }

    // Corrugated jacket over a wire helix, resting under its own weight.
    void trunk(Points path, float tint) {
        float run = 0;
        for (int i = 0; i < 64; i++) run += length(along(path, (i + 1) / 64.f) - along(path, i / 64.f));
        int coils = std::max(8, int(run / .105f));
        Frame f = group("Air duct", duct);
        f.hose(path, 26, coils * 5, duckt, [&](float v) {
            return .172f + .021f * std::pow(std::abs(std::cos(kPi * coils * v)), .7f) + .008f * gradient_noise(Vec3{v * 9, tint * 7, 2});
        }, tint);
        for (float v : {.012f, .988f}) {
            Vec3 p = along(path, v), d = normalize(along(path, std::min(1.f, v + .01f)) - along(path, std::max(0.f, v - .01f)));
            f.rod(p - d * .045f, p + d * .045f, .205f, strap, 26);
        }
    }

    void terminal(Mat4 xf) {
        Frame f = group("Portable satellite terminal", dish, xf);
        constexpr float hub = 1.02f;
        for (int i = 0; i < 3; i++) {
            float a = i * kTwoPi / 3 + .4f;
            Vec3 foot{.72f * std::cos(a), .72f * std::sin(a), .03f};
            f.beam({.09f * std::cos(a), .09f * std::sin(a), hub - .12f}, foot, .045f, .045f, black, .006f);
            f.beam({0, 0, .42f}, foot * .62f + Z * .37f, .025f, .025f, steel);
            f.offset(foot.x, foot.y, 0).lathe({{.085f, -.01f}, {.085f, .022f}, {.03f, .045f}, {0, .045f}}, black, 16);
        }
        f.rod({0, 0, .36f}, {0, 0, hub}, .055f, steel, 16);
        f.box({0, 0, hub + .06f}, {.2f, .17f, .16f}, enamel, .02f);
        f.rod({-.14f, 0, hub + .1f}, {.14f, 0, hub + .1f}, .04f, black, 14);
        // Offset-fed reflector, elevation 41 degrees, bore along local +X.
        Frame d = f.local(at(.06f, 0, hub + .28f) * Mat4::rotation_y(-deg_to_rad(41)));
        auto bowl = [](float r, float a, float back) {
            Vec3 p{0, .64f * r * std::cos(a), .69f * r * std::sin(a)};
            p.x = .29f * r * r - back;
            return p;
        };
        d.sheet(56, 14, enamel, [&](float u, float v, SurfaceAttrs &) { return bowl(v, u * kTwoPi, 0); });
        d.sheet(56, 14, enamel, [&](float u, float v, SurfaceAttrs &) { return bowl(1 - v, u * kTwoPi, .022f); }, -.3f);
        d.sheet(56, 1, black, [&](float u, float v, SurfaceAttrs &) { return bowl(1.004f, u * kTwoPi, .022f * (1 - v)); });
        for (float y : {-.26f, 0.f, .26f}) d.beam({.0f, y, -.46f}, {.0f, y, .44f}, .035f, .05f, black);
        d.box({-.07f, 0, -.05f}, {.09f, .3f, .26f}, black, .012f);
        Vec3 feed{.79f, 0, -.52f};
        d.beam({-.03f, 0, -.42f}, feed - X * .08f, .045f, .05f, black, .006f);
        for (float y : {-.55f, .55f}) d.rod({.25f, y, -.36f}, feed, .009f, steel, 6);
        d.box(feed + Vec3{.12f, 0, -.05f}, {.27f, .13f, .14f}, enamel, .012f);
        for (int i = 0; i < 7; i++) d.box(feed + Vec3{.02f + .035f * i, 0, .03f}, {.008f, .12f, .05f}, steel, .001f);
        Vec3 aim = normalize(Vec3{0, 0, .05f} - feed);
        d.rod(feed, feed + aim * .1f, .02f, steel, 14);
        d.rod(feed + aim * .1f, feed + aim * .17f, .045f, enamel, 18, 0, .9f);
    }

    void table(Mat4 xf, bool map, uint64_t k) {
        Frame f = group("Folding table", furniture, xf);
        f.box({0, 0, .735f}, {1.83f, .76f, .042f}, laminate, .014f);
        f.box({0, 0, .7f}, {1.74f, .68f, .03f}, black, .004f);
        for (float x : {-.72f, .72f}) {
            for (float y : {-.29f, .29f}) f.rod({x, y, 0}, {x * .93f, y, .71f}, .0145f, steel);
            f.rod({x, -.29f, .05f}, {x, .29f, .05f}, .012f, steel);
            f.rod({x * .97f, -.29f, .4f}, {x * .97f, .29f, .4f}, .011f, steel);
        }
        Rng r(seed.child("table", k));
        if (map) {
            f.sheet(26, 18, paper, [&](float u, float v, SurfaceAttrs &) {
                float curl = .05f * std::pow(std::abs(2 * u - 1), 8.f);
                return Vec3{-.5f + 1.02f * u, -.33f + .62f * v, .759f + curl * v + .002f * std::sin(u * 25)};
            });
            for (int i = 0; i < 7; i++) {
                Points c;
                float cx = r.range(-.25f, .3f), cy = r.range(-.12f, .12f), size = r.range(.04f, .15f);
                for (int q = 0; q <= 12; q++) {
                    float a = q * kTwoPi / 12, rr = size * (1 + .4f * gradient_noise(Vec3{std::cos(a) + i, std::sin(a), 3}));
                    c.push_back({cx + rr * std::cos(a), cy + rr * std::sin(a), .763f});
                }
                f.pipe(c, .003f, i % 3 ? ink : orange, 4, 36);
            }
            f.rod({-.42f, .3f, .775f}, {-.1f, .34f, .775f}, .017f, paper, 10);
        } else {
            f.box({.45f, .02f, .775f}, {.3f, .22f, .035f}, black, .01f);
            for (int i = 0; i < 4; i++) f.rod({.36f + .06f * i, .02f, .79f}, {.36f + .06f * i, .02f, .93f}, .017f, i % 2 ? black : yellow, 10);
        }
        for (float x : {-.55f, .1f}) {
            if (map && x > 0) continue;
            f.box({x, -.03f, .766f}, {.36f, .25f, .018f}, black, .005f);
            f.box({x, -.03f, .776f}, {.32f, .13f, .002f}, strap, 0);
            f.local(at(x, -.165f, .77f) * Mat4::rotation_x(-.35f + kPi)).box({0, .004f, -.12f}, {.36f, .012f, .24f}, black, .005f);
            f.local(at(x, -.165f, .77f) * Mat4::rotation_x(-.35f + kPi)).box({0, -.004f, -.125f}, {.33f, .004f, .205f}, vinyl, 0);
        }
        f.offset(.8f, .26f, .756f).lathe({{.036f, 0}, {.04f, .1f}, {.034f, .1f}, {.034f, .02f}, {0, .02f}}, blue, 16);
    }
    void chair(Mat4 xf) {
        Frame f = group("Folding chair", furniture, xf);
        for (float x : {-.21f, .21f}) {
            f.pipe({{x, .23f, .01f}, {x, .02f, .44f}, {x, -.16f, .82f}, {x * .92f, -.18f, .87f}}, .0115f, steel, 7, 12);
            f.rod({x * .94f, -.25f, .01f}, {x * .94f, .18f, .45f}, .0115f, steel, 7);
        }
        f.rod({-.19f, -.2f, .08f}, {.19f, -.2f, .08f}, .009f, steel, 6);
        f.sheet(8, 8, blue, [](float u, float v, SurfaceAttrs &) {
            return Vec3{.41f * (u - .5f), -.17f + .39f * v, .465f - .02f * std::sin(kPi * u) + .012f * v};
        });
        f.sheet(8, 5, blue, [](float u, float v, SurfaceAttrs &) {
            return Vec3{-.4f * (u - .5f), -.13f - .085f * v + .02f * std::sin(kPi * u), .64f + .19f * v};
        });
    }
    void pelican(Mat4 xf, Vec3 s, MaterialId id) {
        Frame f = group("Equipment case", cases, xf);
        float seam = s.z * .62f;
        f.box({0, 0, seam * .5f}, {s.x, s.y, seam}, id, .028f);
        f.box({0, 0, seam + .5f * (s.z - seam) + .004f}, {s.x, s.y, s.z - seam}, id, .028f, .12f);
        f.box({0, 0, seam}, {s.x + .02f, s.y + .02f, .03f}, id, .008f, -.2f);
        for (int i = -1; i <= 1; i++) {
            f.box({i * s.x * .29f, 0, s.z + .004f}, {.05f, s.y * .84f, .014f}, id, .005f);
            f.box({i * s.x * .29f, s.y * .5f, s.z * .3f}, {.05f, .018f, s.z * .45f}, id, .005f);
        }
        for (float x : {-.31f, .31f}) f.box({x * s.x, s.y * .5f + .016f, seam}, {.075f, .022f, .085f}, black, .007f);
        f.pipe({{-.1f, s.y * .5f, seam - .06f}, {-.09f, s.y * .5f + .05f, seam - .07f}, {.09f, s.y * .5f + .05f, seam - .07f}, {.1f, s.y * .5f, seam - .06f}}, .013f, black, 7, 16);
        f.box({s.x * .1f, s.y * .5f + .003f, s.z * .33f}, {.16f, .006f, .09f}, enamel, .002f);
    }

    void site() {
        auto surface = [&](Vec3 &p, SurfaceAttrs &a, Vec4 &tone) {
            float broad = fbm(phase + p * .7f, 4), grit = gradient_noise(phase + p * 9);
            tone = {.178f + .05f * broad, .152f + .043f * broad, .119f + .034f * broad, .212f};
            p.z = .012f * broad + .006f * grit;
            // Service truck tracks curve in from the open side to the generator.
            float bend = p.x - 3.1f - .16f * (p.y - 1.5f) * (p.y - 1.5f) * .4f;
            for (float w : {-.82f, .82f}) {
                float t = std::exp(-std::pow((bend - w) / .15f, 4.f)) * smoothstep(1.9f, 2.6f, p.y);
                tone = mix(tone, {.082f, .063f, .044f, .125f}, .8f * t);
                p.z -= .018f * t * (1 + .35f * std::sin(p.y * 42 + bend * 11));
            }
            // Foot traffic between the doors polishes a darker trail.
            float trail = std::exp(-std::pow((p.y - 3.1f - .4f * std::sin(p.x)) / .75f, 2.f)) * smoothstep(-1.6f, -.8f, p.x) * (1 - smoothstep(1.4f, 4.2f, p.x));
            tone = mix(tone, {.122f, .096f, .068f, .168f}, .55f * trail);
            float puddle = smoothstep(.1f, .32f, fbm(phase + Vec3{p.x, p.y, 7} * .9f, 3)) * smoothstep(.35f, .8f, wet);
            a.moisture = saturate(.35f * wet * (.5f + broad) + puddle);
            a.color_jitter = .3f * grit;
        };
        ground(earth, {8.35f, 6.45f}, .065f, 1.6f, surface);
        stones(rock, {7.9f, 6}, 5200, .034f, [](float x, float y) {
            bool inside = (std::abs(y + 3.1f) < 2.35f && std::abs(std::abs(x) - 3.95f) < 3.1f) || (std::abs(y - 3.1f) < 2.15f && std::abs(x + 4.2f) < 2.8f);
            return inside ? -1.f : .012f;
        });
    }

    void power_lines() {
        CurveSet c;
        c.name = "Power and data cables";
        c.type = CurveSet::CurveType::RoundBSpline;
        c.part = power;
        c.material = orange;
        CurveSet k = c;
        k.material = black;
        auto lay = [&](CurveSet &set, Points p, float r, uint64_t key) {
            Points q;
            for (int i = 0; i <= 26; i++) {
                float t = i / 26.f;
                Vec3 v = along(p, t);
                float loose = std::sin(kPi * t);
                v.x += .16f * loose * gradient_noise(phase + Vec3{t * 5, float(key), 0});
                v.y += .16f * loose * gradient_noise(phase + Vec3{t * 5, float(key), 5});
                q.push_back(v);
            }
            set.add_strand(q, std::vector<float>(q.size(), r));
        };
        lay(k, {{3.05f, 1.98f, .9f}, {3, 2.3f, .1f}, {2.3f, 3, .035f}, {1.5f, 3.4f, .035f}, {1.2f, 3.7f, .04f}, {1.15f, 3.72f, .7f}}, .011f, 1);
        lay(c, {{3.08f, 1.98f, .9f}, {3.12f, 2.35f, .1f}, {1.7f, 2.65f, .035f}, {.2f, 2.35f, .035f}, {-.9f, 2.75f, .035f}, {-1.5f, 2.9f, .04f}}, .012f, 2);
        lay(k, {{5.75f, 3.9f, .85f}, {5.6f, 3.7f, .1f}, {4.4f, 3.9f, .035f}, {3.2f, 4.3f, .035f}, {2.4f, 4.4f, .04f}, {2.35f, 4.35f, .7f}}, .009f, 3);
        asset.curves.push_back(std::move(c));
        asset.curves.push_back(std::move(k));
    }

    void cone(float x, float y, float turn) {
        Frame f = group("Traffic cone", furniture, at(x, y, .015f) * Mat4::rotation_z(turn));
        f.box({0, 0, .015f}, {.36f, .36f, .03f}, black, .01f);
        f.lathe({{.13f, .03f}, {.095f, .25f}, {.078f, .355f}, {.062f, .455f}, {.026f, .68f}, {0, .68f}}, orange, 24);
        f.lathe({{.0965f, .25f}, {.0795f, .355f}}, enamel, 24);
        f.lathe({{.067f, .43f}, {.054f, .515f}}, enamel, 24);
    }

    void build() {
        bool ducts = params.get_float("hvac_ducts", 1) > .5f;
        float lean = .22f * blow;
        auto shell = [&](float l, float w, float h, int n) {
            return Shell{l, w, h, 4, .06f * (1 + blow), lean, phase + Vec3(float(n) * 3.7f)};
        };
        Tent a{shell(6.2f, 4.6f, 2.72f, 1), olive, strap, at(-3.95f, -3.1f, .01f)};
        Tent b{shell(6.2f, 4.6f, 2.72f, 2), white, olive, at(3.95f, -3.1f, .01f)};
        Tent c{shell(5.6f, 4.15f, 2.62f, 3), white, olive, at(-4.2f, 3.1f, .01f)};
        if (params.get_string("command_fabric", "white") == "olive") std::swap(c.skin, c.webbing);
        tent(a, 0, -1, seed.child("operations"));
        tent(b, -1, 1, seed.child("logistics"));
        tent(c, 0, 1, seed.child("command"));
        gable(a, 1, false);
        gable(b, -1, false);
        vestibule(at(0, -3.1f, .01f), 1.78f, olive, 1);
        vestibule(at(-4, .1f, .01f) * Mat4::rotation_z(kHalfPi), 3.7f, white, 2);

        // Vinyl banner strapped over the command shelter shoulder.
        Frame sign = group("Command banner", canvas, c.xf);
        auto on = [&](float x, float z, float lift) {
            return c.shell.skin(.5f - x / c.shell.length, .688f - z / 5.6f, lift);
        };
        sign.sheet(44, 8, blue, [&](float u, float v, SurfaceAttrs &) { return on(1.5f * (2 * u - 1), .23f * (2 * v - 1), .034f); });
        sign.text("INCIDENT COMMAND", .2f, enamel, [&](float x, float z) { return on(x, z, .042f); });

        genset(at(3.35f, 1.42f, .015f));
        if (ducts) {
            trunk({{1.62f, 1.3f, .6f}, {1.25f, 1.32f, .5f}, {.75f, 1.5f, .24f}, {-.2f, 1.72f, .21f}, {-1, 1.75f, .3f}, {-1.45f, 1.76f, .52f}}, .05f);
            trunk({{1.95f, .9f, .62f}, {1.92f, .6f, .5f}, {1.72f, .1f, .23f}, {1.75f, -.45f, .25f}, {1.8f, -.78f, .45f}, {1.8f, -1.05f, .55f}}, -.12f);
            trunk({{2.68f, .9f, .62f}, {2.72f, .6f, .48f}, {2.95f, .15f, .22f}, {3.1f, -.35f, .24f}, {3.05f, -.75f, .45f}, {3.05f, -1.05f, .55f}}, .12f);
            trunk({{1.62f, 1.05f, 1.1f}, {1.3f, 1.02f, .95f}, {.95f, .85f, .35f}, {.2f, .42f, .22f}, {-1, .1f, .22f}, {-1.9f, -.2f, .24f}, {-2.25f, -.72f, .45f}, {-2.3f, -1.05f, .55f}}, -.04f);
        }
        terminal(at(5.85f, 4.05f, .015f) * Mat4::rotation_z(deg_to_rad(118)));
        table(at(1.05f, 4.05f, .015f) * Mat4::rotation_z(.12f), true, 1);
        table(at(2.55f, 4.75f, .015f) * Mat4::rotation_z(-.55f), false, 2);
        chair(at(.35f, 4.75f, .015f) * Mat4::rotation_z(3.3f));
        chair(at(1.25f, 4.95f, .015f) * Mat4::rotation_z(2.85f));
        chair(at(1.0f, 3.2f, .015f) * Mat4::rotation_z(.25f));
        chair(at(3.3f, 5.3f, .015f) * Mat4::rotation_z(2.3f));
        pelican(at(4.2f, 3.35f, .015f) * Mat4::rotation_z(.1f), {.98f, .56f, .42f}, polymer);
        pelican(at(4.18f, 3.34f, .44f) * Mat4::rotation_z(.02f), {.8f, .5f, .33f}, tan);
        pelican(at(4.1f, 4.15f, .015f) * Mat4::rotation_z(-.35f), {.62f, .5f, .32f}, polymer);
        pelican(at(5.05f, 3.2f, .015f) * Mat4::rotation_z(1.45f), {.8f, .5f, .36f}, tan);
        pelican(at(-.85f, 4.75f, .015f) * Mat4::rotation_z(1.62f), {1.1f, .42f, .4f}, polymer);
        pelican(at(-.84f, 4.62f, .425f) * Mat4::rotation_z(1.55f), {.6f, .42f, .26f}, orange);
        cone(5.6f, 1.95f, .3f);
        cone(1.3f, 2.35f, .9f);
        cone(6.7f, 5.2f, .1f);
        power_lines();
        site();
    }
};

bool generate_asset(Seed seed, const AssetParams &params, const EnvState &env, AssetGeometry &out) {
    out.asset_name = "incident_command_tent_hub";
    out.category = "structure.emergency";
    CommandHub hub(out, seed, env, params);
    hub.build();
    auto &h = out.terrain_hint;
    h.patch_radius = 20;
    h.slope_deg = 1.2f;
    h.relief_amplitude = .3f;
    h.accent_material = mat_id(B::SierraSoil);
    h.accent_radius = 9; // also sets the reach of scattered grass and stones
    h.grass_density = .5f;
    h.preferred_camera_dist = 20;
    h.preferred_target_z = 1;
    hub.finalize(4300, {8.3f, 6.4f});
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("incident_command_tent_hub", "structure.emergency",
                    "Incident command base camp with interconnected arched shelters, generator, ducts and satellite terminal",
                    generate_asset)
