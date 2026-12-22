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
constexpr Vec3 X{1, 0, 0};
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

struct Frame {
    Mesh &m;
    PartId part;
    Mat4 xf{};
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

struct Levee : Site {
    using Site::Site;
    static constexpr float rise = .118f, bag_row = .305f, water = .1f;
    static constexpr std::array<int, 10> widths{7, 6, 6, 5, 5, 4, 3, 3, 2, 1};
    float extent = clampf(params.get_float("length", 14), 8, 24);

    PartId bags = part("Woven sandbags", "levee.sandbag");
    PartId sheeting = part("Polyethylene barrier", "levee.membrane");
    PartId flood = part("Floodwater", "water.flood");
    PartId debris = part("Flood debris", "vegetation.debris");
    PartId wood = part("Shipping pallet", "equipment.pallet");
    PartId tool = part("Shovels", "equipment.tool");
    PartId sand = part("Fill sand", "ground.sand");
    PartId mud = part("Muddy gravel", "ground.mud");
    PartId rock = part("Loose stone", "ground.gravel");

    MaterialId poly = weave("woven_polypropylene_white", {.47f, .46f, .41f}, .52f, .8f);
    MaterialId burlap = weave("tan_burlap", {.31f, .215f, .115f}, .43f, .88f);
    MaterialId visqueen = finish("black_polyethylene", {.0125f, .0125f, .0135f}, .022f, .4f, {.coat = .2f, .detail = D::StuccoTrowel, .scale = 14, .bump = .05f});
    MaterialId twine = finish("tie_twine", {.4f, .29f, .15f}, .48f, .85f);
    MaterialId pine = mat_id(B::PonderosaSapwood);
    MaterialId ash = finish("ash_handle", {.41f, .27f, .13f}, .5f, .5f, {.detail = D::WoodGrain, .scale = 45, .bump = .06f});
    MaterialId blade = finish("shovel_steel", {.17f, .16f, .15f}, .2f, .45f, {.metal = .6f});
    MaterialId grip = finish("yellow_grip", {.6f, .34f, .02f}, .56f, .45f);
    MaterialId fill = finish("washed_sand", {.29f, .215f, .13f}, .36f, .93f, {.detail = D::SoilGravel, .scale = 60, .bump = .2f});
    MaterialId bark = mat_id(B::PonderosaBarkOuter);
    MaterialId foam = finish("silt_foam", {.42f, .36f, .26f}, .4f, .85f);

    MaterialId weave(const char *name, Vec3 rgb, float nir, float rough) {
        auto m = asset.custom_materials.get(finish(name, rgb, nir, rough, {.scale = 95, .bump = .5f}));
        m.moisture_darkening = .38f;
        m.density_kg_m3 = 1550;
        m.combustibility = .3f;
        m.weathering_tint = {.135f, .098f, .062f};
        return asset.custom_materials.set_material(m);
    }
    MaterialId murky(const char *name, Vec3 clear) {
        auto m = asset.custom_materials.get(mat_id(B::ShallowWater));
        m.name = name;
        m.transmittance = Spectrum12::from_rgb_and_nir(clear, .015f);
        m.bump_strength = .045f;
        m.bump_scale = 5;
        return asset.custom_materials.register_material(m);
    }

    // The wall follows a gentle bend; stations are measured across it.
    static float axis(float x) { return .34f * std::sin(x * .27f + .5f); }
    static float bearing(float x) { return std::atan(.34f * .27f * std::cos(x * .27f + .5f)); }
    // Positive inside the ponded area, in metres from the shoreline.
    float pond(float x, float y) const {
        float hx = extent * .5f - .15f, hy = 2.25f;
        Vec2 q{std::abs(x) - hx + 1.1f, std::abs(y + 2.95f) - hy + 1.1f};
        float d = length({std::max(q.x, 0.f), std::max(q.y, 0.f)}) + std::min(std::max(q.x, q.y), 0.f) - 1.1f;
        return -d + 1.25f * fbm(phase + Vec3{x * .3f, y * .3f, 2}, 4);
    }
    float bed(float x, float y) const {
        Vec3 p{x, y, 0};
        float across = y - axis(x);
        float lump = .034f * fbm(phase + p * 1.1f, 4) + .012f * gradient_noise(phase + p * 6.5f);
        // Wheel ruts from the loader run parallel to the dry face.
        for (float w : {2.0f, 3.55f}) {
            float d = across - w - .16f * std::sin(x * .5f + 1);
            float rut = std::exp(-std::pow(d / .2f, 4.f)), berm = std::exp(-std::pow((std::abs(d) - .32f) / .13f, 2.f));
            lump += -.066f * rut * (.8f + .3f * std::sin(x * 34 + (d > 0 ? 1.5f : -1.5f) * d * 9)) + .02f * berm;
        }
        lump *= smoothstep(1.1f, 1.6f, std::abs(across));
        float s = pond(x, y), basin = smoothstep(1.02f, 1.75f, -across);
        float shore = s > 0 ? lerpf(.125f, -.4f, smoothstep(0, 1.5f, s)) : .125f * smoothstep(-1.2f, 0, s);
        return lerpf(lump, shore + lump * .6f, basin);
    }

    std::array<size_t, 12> pile{};
    // Filled woven tube: the sewn ends pinch flat while the belly settles.
    void prototypes() {
        for (int k = 0; k < int(pile.size()); k++) {
            Seed key = seed.child("bag", k);
            Rng r(key);
            Vec3 shift = r.unit_sphere() * 19;
            float sag = r.range(-.018f, .03f), twist = r.range(-.1f, .1f), belly = r.range(-.07f, .07f), slack = r.range(.7f, 1.3f);
            bool tied = k % 3 == 2;
            Prototype p;
            p.name = tied ? "Tied sandbag" : "Sewn sandbag";
            Frame f{p.meshes.emplace_back(), bags};
            auto power = [](float v, float e) { return std::copysign(std::pow(std::abs(v), e), v); };
            f.sheet(36, 22, poly, [&](float u, float v, SurfaceAttrs &a) {
                float lat = (v - .5f) * kPi, t = std::sin(lat), c = std::max(0.f, std::cos(lat)), ang = -u * kTwoPi;
                float x = .3f * power(t, .8f);
                float neck = tied ? smoothstep(.55f, 1, t) : 0;
                float wide = .172f * std::pow(c, lerpf(.24f, .75f, neck)), tall = .078f * std::pow(c, lerpf(.62f, .8f, neck));
                float y = wide * power(std::cos(ang), .74f), z = tall * power(std::sin(ang), .82f);
                if (z < 0) z *= .82f;
                Vec3 q = shift + Vec3{x * 6, y * 6, z * 6};
                // Creases radiate from the closures and fade over the full belly.
                float close = std::pow(std::abs(t), 2.4f);
                float crease = std::sin(ang * 9 + 5 * gradient_noise(q)) * .011f * close * c;
                float lump = .021f * slack * gradient_noise(q) + .009f * gradient_noise(q * 2.7f);
                float s = std::max(.02f, length(Vec2{y, z}));
                y += (lump + crease) * y / s;
                z += (lump + crease) * z / s * .8f;
                z += -sag * (x * x / .09f) + twist * x * y * 1.8f + belly * .12f * x;
                a.color_jitter = .2f * gradient_noise(q * 1.7f);
                a.wear = .25f * saturate(.5f + gradient_noise(q * 2));
                return Vec3{x, y, z};
            });
            if (tied) {
                f.sheet(12, 4, poly, [&](float u, float v, SurfaceAttrs &) {
                    float a = -u * kTwoPi, r0 = .011f + .042f * v;
                    return Vec3{.292f + .07f * v, r0 * std::cos(a) * (1 + .3f * std::sin(a * 5)), .5f * r0 * std::sin(a) - sag};
                });
                f.pipe({{.294f, .015f, -sag}, {.294f, 0, .013f - sag}, {.294f, -.015f, -sag}, {.294f, 0, -.012f - sag}, {.294f, .015f, -sag}}, .004f, twine, 5, 14);
            } else {
                // Folded hem with lock stitching.
                for (float s : {-1.f, 1.f}) f.box({s * .301f, 0, -sag * .98f}, {.03f, .235f, .006f}, poly, .002f, -.2f);
            }
            pile[k] = repeat(std::move(p));
        }
    }
    void bag(Mat4 xf, Rng &r, bool tan, float soil, float damp) {
        InstanceState st;
        if (tan) st.material_override = burlap;
        float shade = r.range(.74f, 1.12f), warm = r.range(-.05f, .05f);
        st.tint_scale = {shade * (1 + warm), shade, shade * (1 - 1.6f * warm)};
        st.nir_scale = shade;
        st.weathering = saturate(soil);
        st.moisture = .3f * saturate(damp - .2f); // a full film would read as plastic
        float sx = r.range(.93f, 1.07f), sy = r.range(.94f, 1.08f), sz = r.range(.92f, 1.12f);
        bool flip = r.chance(.5f);
        int kind = r.range_int(0, int(pile.size()) - 1);
        asset.instances[pile[kind]].add(xf * Mat4::rotation_z(flip ? kPi : 0) * Mat4::scale({sx, sy, sz}), st);
    }
    bool is_tan(Rng &r, float x, float z) {
        // Volunteers empty one bundle at a time, so the types cluster.
        float batch = gradient_noise(phase + Vec3{x * .55f, z * 2.6f, 11});
        return r.chance(saturate(.3f + 2.2f * batch));
    }

    void wall() {
        for (int k = 0; k < int(widths.size()); k++) {
            bool header = k % 4 == 1;
            float span = extent - .5f * k, z = (k + .5f) * rise + .004f;
            float across = widths[k] * bag_row, pitch = header ? .325f : .55f, step = header ? .56f : bag_row;
            int deep = std::max(1, int(std::round(across / step)));
            int count = int(span / pitch);
            for (int j = 0; j < deep; j++) {
                if (j > 1 && j < deep - 2) continue; // buried rows are never exposed
                for (int i = 0; i < count; i++) {
                    Rng r(seed.child("course", k).child("row", j).child(i));
                    float stagger = .5f * ((k + j) % 2), slip = r.range(-.022f, .022f), push = r.range(-.026f, .026f);
                    float x = (i + .5f + stagger - .5f * count) * pitch + slip, off = (j - .5f * (deep - 1)) * step + push;
                    if (std::abs(x) > span * .5f) continue;
                    float yaw = r.normal(0, .055f), roll = r.normal(0, .045f), pitchy = r.normal(0, .032f), dz = r.range(-.009f, .011f);
                    // Outer bags lean over the edge of the course below.
                    float lean = j == 0 ? 1 : j == deep - 1 ? -1 : 0;
                    roll += lean * r.range(.02f, .14f);
                    bool gone = env.wind_damage > .5f && k > 7 && gradient_noise(phase + X * x * .8f) > .2f;
                    if (gone) continue;
                    float soil = wear * (.35f + .55f * std::exp(-z * 3.5f)) + .12f * r.uniform();
                    float damp = std::exp(-z * 4) * (.35f + .5f * wet) + (off < 0 ? .25f : 0) * std::exp(-z * 2);
                    Mat4 turn = Mat4::rotation_z(bearing(x) + yaw + (header ? kHalfPi : 0));
                    Mat4 tip = header ? Mat4::rotation_y(-roll) * Mat4::rotation_x(pitchy) : Mat4::rotation_x(roll) * Mat4::rotation_y(pitchy);
                    bag(at(x, axis(x) + off, z + dz) * turn * tip, r, is_tan(r, x, z), soil, damp);
                }
            }
        }
        // Loose bags dropped along the dry toe and weighting the wet slope.
        for (int i = 0; i < 9; i++) {
            Rng r(seed.child("ballast", i));
            float x = (i - 4) * extent * .105f + r.range(-.3f, .3f), z = r.range(.52f, .82f), yaw = r.range(-.25f, .25f);
            bag(at(x, axis(x) - face(z) - .06f, z + .05f) * Mat4::rotation_z(yaw) * Mat4::rotation_x(.9f), r, r.chance(.3f), .4f, .4f);
        }
        for (int i = 0; i < 7; i++) {
            Rng r(seed.child("stray", i));
            float x = r.range(-.46f, .46f) * extent, y = r.range(1.28f, 1.75f), yaw = r.range(0, kPi);
            bag(at(x, axis(x) + y, bed(x, axis(x) + y) + .07f) * Mat4::rotation_z(yaw), r, r.chance(.4f), .6f, .4f);
        }
    }
    // Half width of the wet face at a given height, clear of the bag bellies.
    static float face(float z) { return lerpf(1.26f, .43f, saturate(z / 1.08f)); }

    void membrane() {
        Frame f = group("Barrier sheeting", sheeting);
        float span = extent - .5f;
        constexpr float top = 9 * rise + .012f;
        // Two overlapping rolls draped from the dry shoulder to the pond bed.
        for (int roll = 0; roll < 3; roll++) {
            float x0 = -span * .5f + roll * span / 3 - (roll ? .12f : 0), x1 = std::min(span * .5f, x0 + span / 3 + .3f);
            Vec3 o = phase + Vec3(roll * 5.3f);
            f.sheet(int((x1 - x0) / .042f), 74, visqueen, [&](float u, float v, SurfaceAttrs &a) {
                float x = lerpf(x0, x1, u);
                float hem = .16f + .2f * saturate(.5f + gradient_noise(o + X * x * 1.7f)) + .07f * gradient_noise(o + X * x * 7);
                // Courses step back toward the ends and the sheet follows them down.
                float crest = std::min(top, .02f + rise * std::max(0.f, (.5f * extent - std::abs(x)) * 2 - .35f));
                float dry = lerpf(1.02f, .27f, crest / top), wetside = face(crest), across = dry + wetside, drop = 1.3f * crest;
                float s = v * (hem + across + drop + .75f) - hem;
                float fold = gradient_noise(o + Vec3{x * 3.1f, s * .7f, 0}), fine = gradient_noise(o + Vec3{x * 11, s * 2.7f, 3});
                float ridge = std::pow(saturate(1 - std::abs(fold) * 3), 2.f);
                float swell = gradient_noise(o + Vec3{x * 1.3f + .5f * s, s * .9f, 6});
                float puff = .019f * ridge + .008f * fine + .055f * std::abs(swell);
                float lap = .006f * roll, y, z;
                if (s < 0) { // hem hanging over the dry shoulder
                    y = dry + .055f - .55f * s + puff;
                    z = std::max(bed(x, axis(x) + y) + .03f + puff, crest + 1.02f * s + .01f);
                } else if (s < across) {
                    y = lerpf(dry, -wetside, s / across);
                    z = crest + .012f + .5f * puff + lap + .02f * std::sin(kPi * s / across);
                } else {
                    float d = s - across, run = std::min(d, drop);
                    z = std::max(crest * (1 - run / drop), 0.f);
                    y = -face(z) - puff - lap;
                    // The sheet sinks slightly into every course joint.
                    z += .005f * std::sin(z / rise * kTwoPi + 3 * fold);
                    if (d > drop) {
                        y = -face(0) - (d - drop) - puff;
                        z = std::max(-.02f, bed(x, axis(x) + y) + .03f + puff);
                    } else z = std::max(z, .01f);
                }
                a.color_jitter = .3f * fold;
                a.wear = wear * .35f * saturate(.3f + fine);
                return Vec3{x, axis(x) + y, z};
            });
        }
        // Folded toe emerging below the bottom course on the dry side.
        f.sheet(int(extent / .045f), 9, visqueen, [&](float u, float v, SurfaceAttrs &a) {
            float x = (u - .5f) * (extent - .4f);
            float reach = .19f + .19f * saturate(.5f + gradient_noise(phase + X * x * 1.1f)) + .03f * gradient_noise(phase + X * x * 9);
            float y = .98f + (reach + .1f) * v, fold = gradient_noise(phase + Vec3{x * 4.2f, v * 2, 8});
            a.wear = wear * .6f * v;
            float z = .022f + .022f * std::abs(fold) + (v > .85f ? .012f : 0);
            return Vec3{x, axis(x) + y, std::max(z, bed(x, axis(x) + y) + .016f)};
        });
    }

    void water_sheet() {
        Mesh &m = group("Ponded floodwater", flood).m;
        m.default_material = murky("silted_floodwater", {.2f, .15f, .088f});
        m.default_part = flood;
        float hx = extent * .5f + .4f;
        int nx = int(2 * hx / .1f), ny = 58;
        auto xy = [&](int i, int j) { return Vec2{-hx + 2 * hx * i / nx, -6.3f + 5.7f * j / ny}; };
        for (int j = 0; j <= ny; j++)
            for (int i = 0; i <= nx; i++) {
                Vec2 p = xy(i, j);
                m.positions.push_back({p.x, p.y, water});
                m.uvs.push_back(p);
                if (i == nx || j == ny || pond(p.x, p.y) < -.32f) continue;
                uint32_t a = j * (nx + 1) + i, d = a + nx + 1;
                m.indices.insert(m.indices.end(), {a, a + 1, d + 1, a, d + 1, d});
            }
        geom_ops::compute_normals(m);
        geom_ops::compute_tangents(m);
        geom_ops::ensure_attrs(m);

        // Rain collects in the wheel ruts on the dry side.
        MaterialId shallow = murky("rut_puddle", {.12f, .08f, .035f});
        float level = -.055f + .035f * wet;
        group("Rut puddles", flood).sheet(2, 2, shallow, [&](float u, float v, SurfaceAttrs &) {
            return Vec3{(u - .5f) * (extent - 1.2f), 1.35f + 2.7f * v, level + .012f};
        });
    }

    void flotsam() {
        CurveSet twigs;
        twigs.name = "Stranded twigs and straw";
        twigs.type = CurveSet::CurveType::RoundBSpline;
        twigs.material = bark;
        twigs.part = debris;
        CurveSet reeds;
        reeds.name = "Drowned grass";
        reeds.material = mat_id(B::DryGrass);
        reeds.part = debris;
        for (int i = 0; i < 260; i++) {
            Rng r(seed.child("twig", i));
            float x = r.range(-.45f, .45f) * extent, y0 = axis(x) - face(water) - .05f;
            // Most of the drift line gathers against the sheeting.
            bool wall = r.chance(.55f);
            float y = wall ? y0 - .3f * r.uniform() * r.uniform() : r.range(-5.6f, -1.6f);
            if (pond(x, y) < 0 || (!wall && pond(x, y) > .45f)) continue;
            float a = r.normal(0, .5f), len = r.range(.04f, .2f), bend = r.range(-.03f, .03f), rad = r.range(.0015f, .005f);
            Vec3 c{x, y, water + .003f}, d{std::cos(a), std::sin(a), 0}, n{-d.y, d.x, 0};
            twigs.add_strand({c - d * len, c - d * (len * .3f) + n * bend, c + d * (len * .4f) + n * bend, c + d * len}, {rad, rad, rad * .8f, rad * .4f}, r.range(-.6f, .6f));
        }
        for (int i = 0; i < 420; i++) {
            Rng r(seed.child("reed", i));
            float x = r.range(-.5f, .5f) * extent, y = r.range(-6.1f, -1.5f), s = pond(x, y);
            if (s < -.3f || s > .55f) continue;
            for (int k = 0; k < 9; k++) {
                float dx = r.normal(0, .045f), dy = r.normal(0, .045f), h = r.range(.12f, .42f), lx = r.normal(.03f, .07f), ly = r.normal(0, .07f);
                Vec3 b{x + dx, y + dy, bed(x + dx, y + dy) - .01f};
                reeds.add_strand({b, b + Vec3{lx * .4f, ly * .4f, h * .6f}, b + Vec3{lx * 1.3f, ly * 1.3f, h}}, {.0022f, .0018f, .0004f}, r.range(-.7f, .7f));
            }
        }
        asset.curves.push_back(std::move(twigs));
        asset.curves.push_back(std::move(reeds));
        Frame f = group("Foam and litter", debris);
        for (int i = 0; i < 110; i++) {
            Rng r(seed.child("scum", i));
            float x = r.range(-.44f, .44f) * extent, drop = r.uniform(), y = axis(x) - face(water) - .03f - .22f * drop * drop;
            if (pond(x, y) < .1f) continue;
            float size = r.range(.008f, .045f), stretch = r.range(1.2f, 3), turn = r.normal(0, .4f);
            f.offset(x, y, water + .002f).local(Mat4::rotation_z(turn) * Mat4::scale({stretch, 1, 1}))
                .lathe({{size, 0}, {size * .7f, .004f}, {0, .006f}}, r.chance(.5f) ? foam : bark, 9, true);
        }
        // A fence board caught against the wall.
        f.local(at(-2.4f, axis(-2.4f) - 1.5f, water + .008f) * Mat4::rotation_z(.16f) * Mat4::rotation_y(.012f)).box({}, {1.75f, .14f, .024f}, mat_id(B::WeatheredTimber), .003f);
    }

    void pallet(Mat4 xf) {
        Frame f = group("Stringer pallet", wood, xf);
        for (float y : {-.48f, 0.f, .48f}) f.box({0, y, .068f}, {1.2f, .038f, .09f}, pine, .003f, -.3f);
        for (int i = 0; i < 7; i++) {
            Rng r(seed.child("slat", i));
            float tint = r.range(-.8f, .1f), yaw = r.range(-.01f, .01f);
            f.local(at(-.55f + i * 1.1f / 6, 0, .122f) * Mat4::rotation_z(yaw)).box({}, {i % 6 ? .09f : .138f, 1.02f, .017f}, pine, .002f, tint);
            for (float y : {-.48f, 0.f, .48f}) f.rod({-.55f + i * 1.1f / 6, y, .128f}, {-.55f + i * 1.1f / 6, y, .132f}, .005f, blade, 6);
        }
        for (float x : {-.53f, 0.f, .53f}) f.box({x, 0, .015f}, {.09f, 1.02f, .017f}, pine, .002f, -.6f);
        for (int k = 0; k < 5; k++)
            for (int i = 0; i < 6; i++) {
                if (k == 4 && (i == 1 || i == 5 || i == 2)) continue;
                Rng r(seed.child("spare", k * 8 + i));
                float x = (i % 3 - 1) * .385f, y = (i / 3 - .5f) * .56f;
                bool turn = k & 1;
                float jx = r.range(-.02f, .02f), jy = r.range(-.02f, .02f), yaw = r.normal(0, .06f), roll = r.normal(0, .035f);
                Vec3 p = turn ? Vec3{(i / 3 - .5f) * .58f + jx, (i % 3 - 1) * .34f + jy, 0} : Vec3{x + jx, y + jy, 0};
                p.z = .19f + rise * k;
                bag(xf * Mat4::translation(p) * Mat4::rotation_z(yaw + (turn ? 0 : kHalfPi)) * Mat4::rotation_x(roll), r, i + k > 6, .15f, .1f);
            }
    }
    // Round-point digging shovel, blade tip at the origin and shaft along +Z.
    void shovel(Mat4 xf, MaterialId handle) {
        Frame f = group("Digging shovel", tool, xf);
        for (float back : {0.f, .003f})
            f.sheet(16, 18, blade, [&](float u, float v, SurfaceAttrs &a) {
                float s = 2 * (back > 0 ? 1 - u : u) - 1;
                float half = .112f * std::pow(std::sin(kHalfPi * std::min(1.f, v * 1.9f + .01f)), .8f) * (v > .93f ? .97f : 1.f);
                a.wear = v < .5f ? .1f : .7f;
                return Vec3{half * s, .045f * s * s * std::sqrt(v) + .03f * (1 - v) * (1 - v) - back, .295f * v};
            });
        for (float s : {-1.f, 1.f}) f.box({s * .068f, .024f, .295f}, {.075f, .03f, .004f}, blade, .001f);
        f.hose({{0, .003f, .2f}, {0, -.012f, .3f}, {0, -.006f, .42f}, {0, 0, .54f}}, 12, 14, blade, [](float v) { return lerpf(.013f, .0205f, saturate(v * 3)); });
        f.rod({0, 0, .5f}, {0, 0, 1.44f}, .0175f, handle, 14);
        f.rod({0, 0, 1.3f}, {0, 0, 1.46f}, .0195f, handle == ash ? ash : blade, 14);
        f.offset(0, 0, 1.44f).lathe({{.0175f, 0}, {.016f, .012f}, {.009f, .018f}, {0, .02f}}, handle, 14);
    }

    void fill_pile(float cx, float cy) {
        Frame f = group("Loose fill sand", sand);
        f.sheet(60, 60, fill, [&](float u, float v, SurfaceAttrs &a) {
            Vec3 p{(u - .5f) * 3, (v - .5f) * 2.5f, 0};
            float r = length(Vec3{p.x / 1.32f, p.y / 1.08f, 0}) + .22f * gradient_noise(phase + p * 1.6f);
            // Angle of repose, with a bite dug out by the shovel crew.
            float h = .56f * std::max(0.f, 1 - r) + .05f * smoothstep(1.1f, .5f, r) - .035f * smoothstep(.9f, 1.25f, r);
            h -= .2f * std::exp(-length_sq(p - Vec3{.55f, .35f, 0}) / .12f);
            h += .012f * gradient_noise(phase + p * 7) * saturate(1.3f - r);
            a.color_jitter = .25f * gradient_noise(phase + p * 4);
            p += Vec3{cx, cy, 0};
            p.z = lerpf(bed(p.x, p.y), 0, smoothstep(.02f, .12f, h)) + .012f + h;
            return p;
        });
        shovel(at(cx - .22f, cy + .1f, .33f) * Mat4::rotation_z(.7f) * Mat4::rotation_x(.2f), ash);
    }

    void site() {
        ground(mud, {extent * .5f + 1.5f, 6.9f}, .058f, 1.4f, [&](Vec3 &p, SurfaceAttrs &a, Vec4 &tone) {
            float broad = fbm(phase + p * .8f, 4), grit = gradient_noise(phase + p * 9), across = p.y - axis(p.x);
            p.z = bed(p.x, p.y) - .012f;
            float gravel = smoothstep(-.1f, .25f, broad) * smoothstep(1, 1.5f, across);
            tone = {.103f + .03f * broad, .073f + .022f * broad, .046f + .014f * broad, .145f};
            tone = mix(tone, {.168f, .142f, .108f, .2f}, .7f * gravel);
            // Seepage under the wall keeps a dark band along the dry toe.
            float seep = smoothstep(2.4f, 1.2f, across + 1.5f * broad) * float(across > 0);
            tone = mix(tone, {.058f, .041f, .026f, .09f}, .8f * seep);
            float soak = 1 - smoothstep(.0f, .24f, p.z - water + .15f * float(across > 0));
            float shore = across < 0 ? smoothstep(-1.2f, .1f, pond(p.x, p.y)) : 0;
            tone = mix(tone, {.061f, .043f, .026f, .095f}, .85f * shore);
            if (p.z < water && across < 0) tone = mix(tone, {.098f, .078f, .052f, .12f}, .8f * shore);
            float rut = smoothstep(-.005f, -.045f, p.z) * float(across > 0);
            tone = mix(tone, {.066f, .046f, .029f, .1f}, .8f * rut);
            a.moisture = saturate(.3f * soak * float(across > 0) +   .1f * shore + .22f * seep + .3f * rut + .15f * wet);
            a.color_jitter = .35f * grit;
        });
        stones(rock, {extent * .5f + .8f, 4.6f}, 4200, .036f, [&](float x, float y) {
            float across = y - axis(x);
            return std::abs(across) < 1.15f || (across < 0 && pond(x, y) > -.2f) || y < -4.6f ? -1.f : bed(x, y);
        });
    }

    void build() {
        prototypes();
        wall();
        membrane();
        water_sheet();
        flotsam();
        pallet(at(3.7f, 2.95f, bed(3.7f, 2.95f) + .02f) * Mat4::rotation_z(.21f));
        fill_pile(-4.1f, 3.2f);
        // Leaning against the dry face, then one left flat across the spare bags.
        float x = 1.55f, y = axis(x) + 1.62f;
        shovel(at(x, y, bed(x, y) - .05f) * Mat4::rotation_x(.62f), ash);
        shovel(at(2.05f, axis(2.05f) + 1.58f, bed(2.05f, 1.9f) - .04f) * Mat4::rotation_z(.12f) * Mat4::rotation_x(.58f), grip);
        site();
        CutoutVolume basin;
        basin.kind = CutoutVolume::Kind::ChannelTrough;
        basin.center = {0, -3.45f, 0};
        basin.half_extents = {extent * .5f + .15f, 2.5f, 1};
        basin.target_z = -1.1f;
        basin.blend_width = .45f;
        asset.cutouts.push_back(basin);
    }
};

bool generate_asset(Seed seed, const AssetParams &params, const EnvState &env, AssetGeometry &out) {
    out.asset_name = "flood_sandbag_levee_wall";
    out.category = "structure.emergency";
    Levee levee(out, seed, env, params);
    levee.build();
    auto &h = out.terrain_hint;
    h.patch_radius = 20;
    h.slope_deg = 1;
    h.relief_amplitude = .25f;
    h.accent_material = mat_id(B::SierraSoil);
    h.accent_radius = 10;
    h.grass_density = 1;
    h.preferred_camera_dist = 15;
    h.preferred_target_z = .6f;
    levee.finalize(1000 * levee.extent * 1.25f, {levee.extent * .5f + 1.45f, 6.85f});
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("flood_sandbag_levee_wall", "structure.emergency",
                    "Emergency sandbag levee over polyethylene sheeting, holding back ponded floodwater",
                    generate_asset)
