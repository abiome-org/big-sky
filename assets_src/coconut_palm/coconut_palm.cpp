#include "sierra/geom_ops.hpp"
#include "sierra/plugin.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <vector>

namespace {
using namespace sierra;
using B = BuiltinMaterial;
using Type = CurveSet::CurveType;

constexpr Vec3 up{0, 0, 1};
constexpr float golden = 2.39996323f;
constexpr int frond_ages = 13;
constexpr int dead_variants = 3;

Vec3 radial(float a) { return {std::cos(a), std::sin(a), 0}; }
float sq(float x) { return x * x; }

Mat4 orient(Vec3 p, Vec3 axis, float roll, float scale) {
    Basis b = Basis::from_normal(axis);
    Vec3 x = b.to_world(radial(roll)) * scale;
    return Mat4::from_basis(x, cross(b.normal, x), b.normal * scale, p);
}

CurveSet strands(const char* name, MaterialId mat, PartId part, Type type = Type::FlatLinear) {
    CurveSet c;
    c.name = name;
    c.type = type;
    c.material = mat;
    c.part = part;
    return c;
}

Mesh sheet(const char* name, MaterialId mat, PartId part) {
    Mesh m;
    m.name = name;
    m.default_material = mat;
    m.default_part = part;
    m.double_sided = true;
    return m;
}

// Reflectance (linear RGB, 850 nm) and exposure travel with each vertex, so one
// material spans a leaf from its green base to the bleached tip.
uint32_t vertex(Mesh& m, Vec3 p, Vec3 n, Vec2 uv, Vec4 albedo, float jitter, float ao, float height = 6) {
    uint32_t id = uint32_t(m.positions.size());
    m.positions.push_back(p);
    m.normals.push_back(n);
    m.uvs.push_back(uv);
    m.vertex_albedo.push_back(albedo);
    SurfaceAttrs a;
    a.color_jitter = jitter;
    a.ao = ao;
    a.sky_exposure = .45f + .5f * std::abs(n.z);
    a.height_above_ground = height;
    m.attrs.push_back(a);
    return id;
}

void tri(Mesh& m, uint32_t a, uint32_t b, uint32_t c) {
    Vec3 face = cross(m.positions[b] - m.positions[a], m.positions[c] - m.positions[a]);
    if (dot(face, m.normals[a] + m.normals[b] + m.normals[c]) < 0)
        std::swap(b, c);
    m.indices.insert(m.indices.end(), {a, b, c});
}

void quad(Mesh& m, uint32_t a, uint32_t b, uint32_t c, uint32_t d) {
    tri(m, a, b, c);
    tri(m, a, c, d);
}

// One leaflet: two half laminae hinged on a midrib. The path is integrated
// from the insertion so that gravity bends long, narrow blades the most.
struct Blade {
    Vec3 foot, dir, face;
    float len, width;
    float fold = .5f;     // Half-lamina angle off the leaflet plane; negative folds downward
    float sag = 1;        // Downward turn per blade length
    float roll = 0;       // Twist about the midrib from base to tip
    float floor = -1e9f;
    Vec4 base, tip;
    float withered = .9f; // Fraction of the blade before the tip colour takes over
    float jitter = 0;
    int segments = 5;
};

void blade(Mesh& m, const Blade& b) {
    Vec3 p = b.foot, d = normalize(b.dir), face = b.face;
    float step = b.len / b.segments;
    uint32_t last[4]{};
    for (int j = 0; j <= b.segments; ++j) {
        float t = float(j) / b.segments;
        Vec3 side = normalize(cross(face, d));
        face = cross(d, side);
        float w = b.width * (.34f + .66f * smoothstep(0, .16f, t)) * std::pow(1 - .985f * t, .62f);
        float open = b.fold * (1 - .45f * t);
        float c = std::cos(open), s = std::sin(open);
        float turn = b.roll * t;
        Vec3 x = side * std::cos(turn) + face * std::sin(turn);
        Vec3 z = cross(d, x);
        Vec4 color = b.base * (1 - smoothstep(b.withered - .16f, b.withered + .04f, t)) +
                     b.tip * smoothstep(b.withered - .16f, b.withered + .04f, t);
        Vec3 nl = z * c - x * s, nr = z * c + x * s;
        float ao = .62f + .38f * smoothstep(0, .3f, t);
        uint32_t v[4] = {vertex(m, p + (x * c + z * s) * w, nl, {1, t}, color, b.jitter, ao),
                         vertex(m, p, nl, {.5f, t}, color * 1.12f, b.jitter, ao * .93f),
                         vertex(m, p, nr, {.5f, t}, color * 1.12f, b.jitter, ao * .93f),
                         vertex(m, p + (z * s - x * c) * w, nr, {0, t}, color, b.jitter, ao)};
        if (j) {
            quad(m, last[0], last[1], v[1], v[0]);
            quad(m, last[2], last[3], v[3], v[2]);
        }
        std::copy(v, v + 4, last);
        d = normalize(d - up * (b.sag * (.35f + 1.3f * t) / b.segments));
        p += d * step;
        if (p.z < b.floor) {
            p.z = b.floor;
            d = normalize(Vec3{d.x, d.y, std::max(0.f, d.z)} + radial(b.jitter * 9) * .01f);
        }
    }
}

// Frond axis in its own vertical plane: +X leaves the trunk, +Z stays world up.
struct Spine {
    struct Frame {
        Vec3 p, d, side, face;
    };
    std::vector<Frame> frames;

    Frame at(float t) const {
        float x = saturate(t) * float(frames.size() - 1);
        size_t i = std::min(size_t(x), frames.size() - 2);
        const auto &a = frames[i], &b = frames[i + 1];
        float u = x - float(i);
        return {lerp(a.p, b.p, u), normalize(lerp(a.d, b.d, u)), normalize(lerp(a.side, b.side, u)),
                normalize(lerp(a.face, b.face, u))};
    }
};

Spine arch(float len, float rise, float droop, float sway, float twist, float floor = -1e9f) {
    constexpr int n = 40;
    Spine s;
    Vec3 p;
    for (int i = 0; i <= n; ++i) {
        float t = float(i) / n;
        float el = std::max(rise - droop * std::pow(t, 1.45f), -1.5f);
        float az = sway * t * t;
        Vec3 d{std::cos(el) * std::cos(az), std::cos(el) * std::sin(az), std::sin(el)};
        Vec3 side{-std::sin(az), std::cos(az), 0};
        Vec3 face = cross(d, side);
        float r = twist * smoothstep(.15f, 1, t);
        s.frames.push_back({p, d, side * std::cos(r) + face * std::sin(r), face * std::cos(r) - side * std::sin(r)});
        p += d * (len / n);
        p.z = std::max(p.z, floor);
    }
    return s;
}

// Elliptical sweep used for petioles, peduncles and fruit stalks.
template <class Size, class Color>
void stalk(Mesh& m, const Spine& s, int rings, int sides, Size&& size, Color&& color, float height = 6) {
    uint32_t base = uint32_t(m.positions.size());
    for (int j = 0; j <= rings; ++j) {
        float t = float(j) / rings;
        auto f = s.at(t);
        Vec2 r = size(t);
        for (int i = 0; i < sides; ++i) {
            Vec3 v = radial(kTwoPi * i / sides);
            Vec3 n = normalize(f.side * (v.x / r.x) + f.face * (v.y / r.y));
            vertex(m, f.p + f.side * (v.x * r.x) + f.face * (v.y * r.y), n, {float(i) / sides, t}, color(t, v),
                   .3f * v.y, .82f + .18f * v.y, height);
        }
    }
    for (int j = 0; j < rings; ++j)
        for (int i = 0; i < sides; ++i) {
            uint32_t a = base + j * sides + i, b = base + j * sides + (i + 1) % sides;
            quad(m, a, b, b + sides, a + sides);
        }
}

struct Coconut {
    AssetGeometry& out;
    Seed seed;
    const EnvState& env;
    PartId trunk = out.register_part("Ringed stem", "tree.trunk");
    PartId root = out.register_part("Root boss", "tree.root");
    PartId rachis = out.register_part("Petioles", "tree.branch");
    PartId lamina = out.register_part("Leaflets", "tree.foliage");
    PartId dead = out.register_part("Withered fronds", "tree.deadwood");
    PartId fibre = out.register_part("Leaf sheath fibre", "tree.sheath");
    PartId fruit = out.register_part("Coconuts", "tree.fruit");
    PartId sand = out.register_part("Beach sand", "ground.sand");
    PartId litter = out.register_part("Strand litter", "ground.litter");
    PartId vine = out.register_part("Beach morning glory", "vegetation.groundcover");
    MaterialId bark, leaf, dry, stem, husk, coir, cord, beach;
    float height, girth, reach, heading;
    std::array<uint32_t, frond_ages> live_id{};
    std::array<uint32_t, dead_variants> dead_id{};

    Coconut(AssetGeometry& out, Seed seed, const AssetParams& params, const EnvState& env)
        : out(out), seed(seed), env(env) {
        Rng r(seed.child("habit"));
        float natural = r.range(14.2f, 17.2f) * (.61f + .6f * env.age);
        float slender = r.range(.134f, .152f);
        float slope = r.range(.19f, .27f);
        heading = params.get_float("lean_azimuth", 2.7f + r.range(-.5f, .5f));
        height = clampf(params.get_float("height", natural), 5, 26);
        girth = .5f * clampf(params.get_float("dbh", 2 * slender), .16f, .5f);
        reach = height * clampf(params.get_float("lean", slope + .12f * env.wind_damage), 0, .5f);

        auto material = [&](B base, const char* name, Vec3 color, float nir, float rough, float bump, float scale) {
            auto m = out.custom_materials.get(mat_id(base));
            m.name = name;
            m.reflectance = Spectrum12::from_rgb_and_nir(color, nir);
            m.roughness = rough;
            m.bump_strength = bump;
            m.bump_scale = scale;
            m.weathering_tint = color * .5f;
            return m;
        };
        auto m = material(B::PonderosaBarkOuter, "Coconut stem", {.235f, .205f, .17f}, .33f, .9f, .34f, 74);
        m.coat_roughness = .6f;
        m.density_kg_m3 = 610;
        bark = out.custom_materials.register_material(m);

        m = material(B::LiveGrass, "Cocos leaflet", {.052f, .092f, .017f}, .49f, .36f, .04f, 160);
        m.transmittance = Spectrum12::from_rgb_and_nir({.056f, .102f, .009f}, .39f);
        m.coat_weight = .32f;
        m.coat_roughness = .2f;
        m.weathering_tint = {.075f, .07f, .03f};
        leaf = out.custom_materials.register_material(m);

        m = material(B::DryGrass, "Withered frond", {.23f, .142f, .068f}, .41f, .78f, .09f, 190);
        m.transmittance = Spectrum12::from_rgb_and_nir({.1f, .05f, .016f}, .22f);
        m.weathering_tint = {.12f, .082f, .05f};
        dry = out.custom_materials.register_material(m);

        m = material(B::DefaultNeutral, "Petiole", {.15f, .16f, .034f}, .46f, .42f, .05f, 60);
        m.micro_detail = MicroDetailType::WoodGrain;
        m.coat_weight = .22f;
        m.coat_roughness = .3f;
        stem = out.custom_materials.register_material(m);

        m = material(B::DefaultNeutral, "Coconut husk", {.09f, .135f, .025f}, .47f, .36f, .05f, 42);
        m.micro_detail = MicroDetailType::FoliageNeedle;
        m.coat_weight = .3f;
        m.coat_roughness = .24f;
        husk = out.custom_materials.register_material(m);

        m = material(B::WeatheredTimber, "Sheath coir", {.155f, .087f, .042f}, .33f, .93f, .3f, 210);
        coir = out.custom_materials.register_material(m);

        m = material(B::WeatheredTimber, "Cord root", {.128f, .092f, .064f}, .27f, .92f, .3f, 130);
        cord = out.custom_materials.register_material(m);

        m = material(B::SierraSoil, "Coral beach sand", {.43f, .37f, .272f}, .5f, .94f, .2f, 115);
        m.moisture_darkening = .5f;
        m.weathering_tint = {.3f, .25f, .18f};
        beach = out.custom_materials.register_material(m);

        auto& h = out.terrain_hint;
        h.preferred_target_z = height;
        h.preferred_camera_dist = height * 1.5f;
        h.slope_deg = 1.5f;
        h.relief_amplitude = 0; // The render terrain has its own seed; litter shares only the slope plane.
        h.ground_material = mat_id(B::GravelRoad);
        h.accent_material = mat_id(B::GravelRoad);
        h.scatter_grass = false;
    }

    uint32_t prototype(Prototype p) {
        uint32_t id = out.add_prototype(std::move(p));
        out.instances.push_back({id, {}, {}});
        return id;
    }

    float plane(float x, float y) const {
        return geom_ops::sample_terrain_height(x, y, out.terrain_hint, out.cutouts, seed.child("ground"));
    }
    float grade(float x, float y) const {
        float d = length(Vec2{x, y});
        Vec3 q{x, y, 3.7f};
        float edge = 5.2f + 2.1f * gradient_noise(radial(std::atan2(y, x)) * 1.35f + Vec3(4.4f));
        float drift = 1 - smoothstep(edge * .45f, edge, d);
        return plane(x, y) - .07f + drift * (.14f + .05f * fbm(q * .7f, 3) + .011f * gradient_noise(q * Vec3{4.7f, 7.9f, 1}));
    }
    Vec3 ground(Vec3 p) const {
        p.z = std::max(grade(p.x, p.y), plane(p.x, p.y));
        return p;
    }

    // Seedlings lean toward the light, then the growing point corrects itself.
    Vec3 axis(float z) const {
        float t = saturate(z / height);
        float bow = 1 - std::pow(1 - t, 1.9f);
        Vec3 fwd = radial(heading);
        Vec3 p = fwd * (reach * bow) + cross(up, fwd) * (reach * .13f * std::sin(3.6f * t) * t);
        if (z < 0)
            p += fwd * (reach * 1.9f / height * z);
        return p + up * z;
    }
    Vec3 axis_dir(float z) const { return normalize(axis(z + .05f) - axis(z - .05f)); }

    void bole() {
        constexpr int sides = 72;
        int rings = int((height + .5f) / .0155f);
        Mesh m;
        m.name = "Coconut stem";
        m.default_material = bark;
        m.default_part = trunk;
        Seed key = seed.child("scars");
        // Internodes shorten as the palm ages and vertical growth slows.
        std::vector<float> scar{-.6f};
        for (int i = 0; scar.back() < height + .4f; ++i) {
            float t = saturate(scar.back() / height);
            Rng r(key.child("node", i));
            scar.push_back(scar.back() + lerpf(.105f, .036f, std::sqrt(t)) * r.range(.72f, 1.3f));
        }
        for (int j = 0; j <= rings; ++j) {
            float z = -.5f + (height + .5f) * j / rings;
            float t = saturate(z / height);
            Vec3 center = axis(z), d = axis_dir(z);
            Vec3 x = normalize(Vec3{1, 0, 0} - d * d.x), y = cross(d, x);
            float above = std::max(0.f, z);
            float r0 = girth * (1.1f - .24f * t + .06f * std::sin(5 * t + 1.1f) + .5f * smoothstep(.965f, 1, t)) +
                       girth * (1.25f * std::exp(-sq(above / .36f)) + .55f * std::exp(-above / .75f));
            for (int i = 0; i <= sides; ++i) {
                float a = kTwoPi * (i % sides) / sides;
                Vec3 v = radial(a);
                // Each sheath encircled the stem along a slightly oblique ring.
                float tilt = .5f * girth * std::sin(a + 2.4f * std::floor(z / .31f) + 5 * gradient_noise({z, 2, 7}));
                float zz = z + .16f * tilt + .014f * gradient_noise(v * 2.3f + up * (z * 3.1f));
                auto it = std::upper_bound(scar.begin(), scar.end(), zz);
                size_t k = size_t(std::clamp<ptrdiff_t>(it - scar.begin(), 1, ptrdiff_t(scar.size()) - 1));
                float gap = scar[k] - scar[k - 1], u = (zz - scar[k - 1]) / gap;
                float old = 1 - smoothstep(.3f, 2.4f, z);
                float strength = (.35f + .65f * value_noise(Vec3(float(k) * 1.7f) + v * .9f)) * (1 - .45f * old);
                float groove = (1 - smoothstep(.0f, .17f, std::min(u, 1 - u))) * (.45f + .55f * strength);
                float crack = smoothstep(.2f, .5f, gradient_noise({v.x * 6.5f, v.y * 6.5f, z * 1.5f + 9}));
                float pit = gradient_noise(v * 9 + up * (z * 16));
                float boss = std::exp(-above / .5f);
                float lump = gradient_noise(v * 3 + up * (z * 2.7f)) + .5f * gradient_noise(v * 9 + up * (z * 5));
                float relief = .0105f * (1 - u) * strength - .0095f * groove - .0095f * crack + .0022f * pit;
                float r = r0 * (1 + .035f * gradient_noise(v + up * (z * .7f)) + .11f * boss * lump) + relief;
                Vec3 q = center + (x * v.x + y * v.y) * r;
                Vec3 pale = lerp({.29f, .262f, .225f}, {.215f, .183f, .148f}, saturate(.5f + pit));
                Vec3 color = lerp(pale, {.082f, .063f, .047f}, saturate(.78f * groove + .7f * crack));
                float lichen = smoothstep(.17f, .43f, fbm(v * 1.4f + up * (z * .9f) + Vec3(17), 4));
                color = lerp(color, {.37f, .375f, .33f}, .58f * lichen * (.4f + .8f * env.weathering) * (1 - groove));
                color = lerp(color, {.152f, .11f, .077f}, .7f * boss);
                float algae = smoothstep(.1f, .42f, env.moisture * .7f - .2f * v.x + .5f * fbm(q * 1.7f, 3));
                color = lerp(color, {.085f, .099f, .049f}, .55f * algae);
                float scorch = env.burn_severity * smoothstep(height * env.burn_severity * .6f, 0, z + 1.4f * pit);
                color = lerp(color, {.02f, .017f, .014f}, saturate(1.5f * scorch));
                uint32_t id = vertex(m, q, x * v.x + y * v.y, {a * r0, z}, {color, color.x * 1.28f + .04f},
                                     .5f * pit, 1 - .55f * groove - .4f * crack, z);
                m.attrs[id].curvature = .3f * (1 - u) - .6f * groove;
                m.attrs[id].drip_factor = .35f * crack;
            }
        }
        for (int j = 0; j < rings; ++j)
            for (int i = 0; i < sides; ++i) {
                uint32_t a = j * (sides + 1) + i;
                quad(m, a, a + 1, a + sides + 2, a + sides + 1);
            }
        geom_ops::compute_normals(m);
        for (int j = 0; j <= rings; ++j) {
            uint32_t a = j * (sides + 1), b = a + sides;
            m.normals[a] = m.normals[b] = normalize(m.normals[a] + m.normals[b]);
        }
        out.meshes.push_back(std::move(m));

        // Cord roots burst from the boss and dive into the sand.
        auto cords = strands("Adventitious roots", cord, root, Type::RoundBSpline);
        for (int i = 0; i < 520; ++i) {
            Rng r(seed.child("cord root", i));
            float a = i * golden + r.range(-.2f, .2f);
            float z = .34f * sq(r.uniform()) + .02f;
            float spread = r.range(.05f, .3f);
            float swing = r.range(-.35f, .35f);
            float w = r.range(.0035f, .0075f);
            Vec3 v = radial(a);
            float shell = girth * (1 + 1.25f * std::exp(-sq(z / .36f)) + .55f * std::exp(-z / .75f));
            Vec3 foot = axis(z) + v * (shell * .985f);
            Vec3 end = foot + radial(a + swing) * spread;
            end.z = ground(end).z - .05f;
            Vec3 mid = lerp(foot, end, .45f) + v * .035f + up * (.12f * z);
            cords.add_strand({foot - v * .03f, mid, lerp(mid, end, .7f), end}, {w, w, w * .9f, w * .7f},
                             r.range(-.8f, .3f));
        }
        out.curves.push_back(std::move(cords));
    }

    struct Pose {
        float rise, droop;
    };
    // Spear, funnel, horizontal tier and finally the hanging skirt.
    Pose pose(float age) const {
        float rise = lerpf(1.48f, -.24f, std::pow(age, .86f));
        float droop = lerpf(.34f, 1.62f, smoothstep(0, .34f, age)) - .68f * smoothstep(.55f, 1, age);
        return {rise, droop + .4f * env.snow_load};
    }

    Prototype frond(Seed key, float age, bool withered, float floor = -1e9f) {
        Prototype p;
        p.name = withered ? "Withered frond" : "Live frond";
        Mesh blades = sheet("Leaflets", withered ? dry : leaf, withered ? dead : lamina);
        Mesh axis = sheet("Rachis", withered ? dry : stem, withered ? dead : rachis);
        axis.double_sided = false;
        Rng r(key);
        bool fallen = floor > -1e8f;
        float len = r.range(4.8f, 5.6f) * lerpf(.66f, 1, smoothstep(0, .16f, age));
        Pose at = pose(age);
        if (withered)
            at = {-.62f - .5f * r.uniform(), .62f};
        if (fallen)
            at = {.09f, .3f};
        float sway = r.range(-.26f, .26f);
        float hand = r.chance(.5f) ? 1.f : -1.f;
        float twist = hand * r.range(.35f, 1.25f) * smoothstep(.12f, .7f, age);
        Spine s = arch(len, at.rise, at.droop, sway, fallen ? .12f : twist, floor);
        Vec4 green{.05f, .093f, .017f, .49f}, young{.105f, .152f, .026f, .53f}, old{.108f, .115f, .02f, .48f};
        Vec4 tan{.245f, .157f, .082f, .42f}, straw{.31f, .232f, .118f, .46f};
        float fresh = 1 - smoothstep(.02f, .22f, age), tired = smoothstep(.68f, 1, age);
        Vec4 body = green * (1 - fresh) + young * fresh;
        body = body * (1 - .75f * tired) + old * (.75f * tired);
        stalk(axis, s, 40, 10,
              [&](float t) {
                  float clasp = std::exp(-t * 26);
                  return Vec2{.0085f + .03f * std::pow(1 - t, 1.25f) + .085f * clasp,
                              .006f + .024f * std::pow(1 - t, 1.2f) + .012f * clasp};
              },
              [&](float t, Vec3 v) {
                  if (withered)
                      return Vec4{.21f, .133f, .07f, .38f};
                  Vec4 c = Vec4{.17f, .185f, .038f, .5f} * (1 - .55f * t) + body * (.55f * t);
                  float base = std::exp(-t * 16);
                  return (c * (1 - base) + Vec4{.2f, .15f, .06f, .42f} * base) * (.9f + .22f * std::abs(v.y));
              });
        constexpr int pairs = 112;
        constexpr float petiole = .215f;
        for (int side = -1; side <= 1; side += 2) {
            // Tatters come in runs where neighbouring leaflets chafed together.
            float chafe = r.uniform() * 40;
            for (int i = 0; i < pairs; ++i) {
                Rng b(key.child(side < 0 ? "left" : "right", i));
                float place = b.uniform();
                float u = (i + .7f * place) / pairs;
                auto f = s.at(petiole + (1 - petiole) * u);
                float wear = gradient_noise({chafe + u * 13, 1.3f, 5});
                float open = lerpf(1.42f, .5f, std::pow(u, 1.25f)) + b.range(-.07f, .07f);
                open = std::min(open, .28f + 6 * age); // Spear leaflets stay furled along the rachis.
                float lift = b.range(-.1f, .2f) + (fallen ? -.05f : .16f);
                float size = (.55f + .45f * smoothstep(0, .2f, u)) * std::pow(1 - .92f * std::pow(u, 2.3f), .8f);
                Vec3 out_dir = f.side * (float(side) * std::cos(lift)) + f.face * std::sin(lift);
                Blade l;
                l.foot = f.p + f.side * (side * .008f) + f.face * .006f;
                l.dir = f.d * std::cos(open) + out_dir * std::sin(open);
                l.face = f.face;
                l.len = .96f * size * b.range(.9f, 1.08f);
                l.width = .0265f * (.55f + .45f * size) * b.range(.88f, 1.1f);
                l.fold = -b.range(.42f, .72f); // Reduplicate: the midrib is the ridge of a roof.
                l.sag = b.range(.75f, 1.3f) * (.8f + 1.9f * smoothstep(.03f, .5f, age));
                l.roll = b.range(-.5f, .5f);
                l.floor = floor;
                l.jitter = b.range(-.6f, .5f) + .5f * wear;
                l.segments = 6;
                float shade = b.range(.86f, 1.13f);
                l.base = body * shade;
                l.tip = straw * b.range(.7f, 1.05f);
                l.withered = 1.06f - .11f * tired - .17f * b.uniform() * (1 - env.moisture);
                if (withered) {
                    l.base = tan * shade;
                    l.sag *= 1.7f;
                    l.fold *= 1.65f;
                    l.width *= .8f;
                    l.roll *= 3;
                    l.withered = .7f;
                }
                float torn = .03f + .1f * env.weathering * age + .32f * env.wind_damage + .22f * std::max(0.f, wear - .2f);
                if (b.chance(torn)) {
                    l.len *= b.range(.25f, .8f);
                    l.withered = .8f;
                    l.sag += 1;
                }
                if (withered && b.chance(.16f))
                    continue;
                blade(blades, l);
            }
        }
        p.meshes.push_back(std::move(axis));
        p.meshes.push_back(std::move(blades));
        return p;
    }

    void crown() {
        for (int k = 0; k < frond_ages; ++k)
            live_id[k] = prototype(frond(seed.child("frond", k), (k + .5f) / frond_ages, false));
        for (int k = 0; k < dead_variants; ++k)
            dead_id[k] = prototype(frond(seed.child("withered", k), 1, true));
        Rng habit(seed.child("crown"));
        float phase = habit.uniform() * kTwoPi;
        int count = 31 + habit.range_int(0, 4);
        float vigor = clampf(.62f + .05f * height / 2, .75f, 1.04f);
        for (int i = 0; i < count; ++i) {
            Seed key = seed.child("insertion", i);
            Rng r(key);
            float age = (i + .15f) / count;
            if (r.chance(.75f * env.wind_damage * age) || r.chance(.85f * env.burn_severity * age))
                continue;
            int k = std::min(int(age * frond_ages), frond_ages - 1);
            float yaw = phase + i * golden + r.range(-.2f, .2f);
            float tilt = pose(age).rise - pose((k + .5f) / frond_ages).rise + r.range(-.09f, .09f);
            float size = vigor * r.range(.91f, 1.07f);
            float z = height + .24f - .98f * std::pow(age, .8f);
            Vec3 p = axis(z) + radial(yaw) * (girth * .5f * smoothstep(0, .25f, age));
            InstanceState st;
            st.instance_id = uint32_t(i + 1);
            float light = r.range(.86f, 1.12f);
            float warm = r.range(.9f, 1.14f);
            st.tint_scale = Vec3{warm, 1, .96f} * light;
            out.instances[live_id[k]].add(
                Mat4::translation(p) * Mat4::rotation_z(yaw) * Mat4::rotation_y(-tilt) * Mat4::scale(size), st);
        }
        int hanging = int(2.6f + 3.4f * env.weathering * (1 - .5f * env.moisture));
        for (int i = 0; i < hanging; ++i) {
            Rng r(seed.child("hanging", i));
            float yaw = phase + 1.1f + (count + i) * golden + r.range(-.4f, .4f);
            float tilt = r.range(-.2f, .15f);
            float size = vigor * r.range(.78f, .95f);
            float light = r.range(.78f, 1.12f);
            InstanceState st;
            st.tint_scale = Vec3(light);
            Vec3 p = axis(height - .86f - .05f * i) + radial(yaw) * (girth * .8f);
            out.instances[dead_id[i % dead_variants]].add(
                Mat4::translation(p) * Mat4::rotation_z(yaw) * Mat4::rotation_y(-tilt) * Mat4::scale(size), st);
        }
        sheath(phase);
        fruiting(phase, vigor);
    }

    // Coarse woven stipule fibre binds the petiole bases to the stem.
    void sheath(float phase) {
        auto weave = strands("Woven sheath", coir, fibre);
        for (int i = 0; i < 1500; ++i) {
            Rng r(seed.child("coir", i));
            float a = r.uniform() * kTwoPi;
            float z = height - 1.12f + 1.15f * r.uniform();
            float slant = (i % 2 ? 1.f : -1.f) * r.range(.25f, .8f);
            float rise = r.range(.1f, .3f);
            float loose = r.chance(.16f) ? r.range(.03f, .12f) : r.range(0, .015f);
            float w = r.range(.0012f, .0032f);
            float swell = girth * (1.24f + .55f * smoothstep(height - 1.1f, height - .3f, z)) + .015f;
            std::vector<Vec3> line;
            for (int j = 0; j < 4; ++j) {
                float t = j / 3.f;
                line.push_back(axis(z + rise * t) + radial(a + slant * t) * (swell + loose * t * t * 1.6f));
            }
            weave.add_strand(line, {w, w, w * .8f, w * .3f}, r.range(-.9f, .6f));
        }
        out.curves.push_back(std::move(weave));
        // Spent woody spathes stay wedged between the fronds.
        Mesh spathes = sheet("Spent spathes", dry, dead);
        for (int i = 0; i < 6; ++i) {
            Rng r(seed.child("spathe", i));
            float a = phase + .7f + i * golden;
            Blade b;
            b.foot = axis(height - .7f + .05f * i) + radial(a) * (girth * 1.25f);
            float lift = r.range(-.7f, .7f);
            b.dir = radial(a) + up * lift;
            b.face = normalize(up - radial(a) * lift);
            b.len = r.range(.75f, 1.05f);
            b.width = .062f;
            b.fold = .95f;
            b.sag = 1.4f;
            b.base = {.21f, .125f, .06f, .37f};
            b.tip = {.15f, .092f, .052f, .33f};
            b.segments = 9;
            blade(spathes, b);
        }
        out.meshes.push_back(std::move(spathes));
    }

    // Three carpels leave the husk bluntly triangular in section.
    Prototype nut(Seed key, Vec4 skin, Vec4 blush) {
        Prototype p;
        p.name = "Coconut";
        Mesh m = sheet("Husk", husk, fruit);
        m.double_sided = false;
        constexpr int sides = 24, rings = 16;
        Rng r(key);
        float phase = r.uniform() * kTwoPi;
        Vec3 offset = r.unit_sphere() * 9;
        for (int j = 0; j <= rings; ++j) {
            float a = kPi * j / rings;
            for (int i = 0; i <= sides; ++i) {
                float w = kTwoPi * (i % sides) / sides;
                float body = std::pow(std::max(0.f, std::sin(a)), .86f) * (1 + .055f * std::cos(3 * w + phase));
                Vec3 q = radial(w) * (.102f * body) - up * (.132f * std::cos(a));
                q *= 1 + .03f * gradient_noise(q * 13 + offset);
                float blotch = smoothstep(.02f, .5f, fbm(q * 11 + offset, 3) + .5f * (.35f - float(j) / rings));
                Vec4 c = skin * (1 - blotch) + blush * blotch;
                float cap = smoothstep(rings - 2.6f, float(rings), float(j)); // Perianth at the stalk end
                c = c * (1 - cap) + Vec4{.15f, .11f, .045f, .4f} * cap;
                vertex(m, q, normalize(q), {float(i) / sides, float(j) / rings}, c, .4f * blotch, .9f);
            }
        }
        for (int j = 0; j < rings; ++j)
            for (int i = 0; i < sides; ++i) {
                uint32_t a = j * (sides + 1) + i;
                quad(m, a, a + 1, a + sides + 2, a + sides + 1);
            }
        p.meshes.push_back(std::move(m));
        for (int i = 0; i < 6; ++i) {
            Blade b;
            Vec3 v = radial(i * kTwoPi / 6 + phase);
            b.foot = up * .138f + v * .008f;
            b.dir = v - up * .16f;
            b.face = up;
            b.len = .066f;
            b.width = .035f;
            b.fold = -.3f;
            b.sag = 1.2f;
            b.base = b.tip = {.17f, .12f, .05f, .42f};
            b.segments = 3;
            blade(p.meshes[0], b);
        }
        return p;
    }

    std::array<uint32_t, 3> nut_id{};

    void fruiting(float phase, float vigor) {
        nut_id = {prototype(nut(seed.child("green nut"), {.088f, .15f, .024f, .5f}, {.145f, .17f, .035f, .5f})),
                  prototype(nut(seed.child("turning nut"), {.24f, .165f, .035f, .5f}, {.16f, .1f, .04f, .4f})),
                  prototype(nut(seed.child("dry nut"), {.17f, .108f, .06f, .37f}, {.1f, .066f, .04f, .29f}))};
        Mesh stalks = sheet("Peduncles", stem, fruit);
        stalks.double_sided = false;
        std::vector<Vec4> placed;
        constexpr int bunches = 9;
        for (int i = 0; i < bunches; ++i) {
            Seed key = seed.child("bunch", i);
            Rng r(key);
            float ripe = (i + .5f) / bunches;
            float yaw = phase + .4f + i * golden;
            float z = height - .55f - .5f * ripe;
            float len = r.range(.55f, .78f);
            Spine s = arch(len, .42f - .62f * ripe, 1.35f, r.range(-.2f, .2f), 0);
            Mat4 xf = Mat4::translation(axis(z) + radial(yaw) * (girth * .9f)) * Mat4::rotation_z(yaw);
            for (auto& f : s.frames) {
                f.p = xf.transform_point(f.p);
                f.d = xf.transform_vector(f.d);
                f.side = xf.transform_vector(f.side);
                f.face = xf.transform_vector(f.face);
            }
            stalk(stalks, s, 12, 8, [&](float t) { return Vec2{.024f - .012f * t, .019f - .009f * t}; },
                  [&](float t, Vec3) { return Vec4{.21f, .165f, .042f, .47f}; });
            int nuts = int(r.range(10, 17) * vigor);
            for (int j = 0, tries = 0; j < nuts && tries < 160; ++tries) {
                Rng n(key.child("nut", tries));
                float t = n.range(.42f, 1);
                float size = n.range(.84f, 1.08f) * lerpf(.74f, 1.16f, smoothstep(0, .4f, ripe));
                auto f = s.at(t);
                Vec3 off = n.unit_sphere();
                off.z = -.35f * std::abs(off.z) - .12f;
                Vec3 c = f.p + normalize(off) * (.125f * size + .03f);
                float clear = length(Vec2{c.x - axis(c.z).x, c.y - axis(c.z).y});
                bool hit = clear < girth * 1.2f + .1f * size;
                for (const Vec4& q : placed)
                    hit |= length(q.xyz() - c) < .9f * (q.w + .112f * size);
                if (hit)
                    continue;
                placed.emplace_back(c, .112f * size);
                InstanceState st;
                float light = n.range(.82f, 1.16f);
                st.tint_scale = Vec3(light);
                float brown = ripe + n.range(-.2f, .2f);
                int kind = brown > .82f ? 2 : brown > .6f ? 1 : 0;
                float roll = n.uniform() * kTwoPi;
                out.instances[nut_id[kind]].add(orient(c, f.p - c + up * .1f, roll, size), st);
                ++j;
            }
        }
        out.meshes.push_back(std::move(stalks));
    }

    void shore() {
        Mesh m;
        m.name = "Wind-laid sand";
        m.default_material = beach;
        m.default_part = sand;
        constexpr int sides = 160, rings = 96;
        for (int j = 0; j <= rings; ++j)
            for (int i = 0; i <= sides; ++i) {
                float d = .05f + 7.4f * std::pow(float(j) / rings, 1.25f);
                Vec3 v = radial(kTwoPi * (i % sides) / sides) * d;
                v.z = grade(v.x, v.y);
                float tone = fbm(v * 1.9f, 4), grit = gradient_noise(v * 23);
                Vec3 c = Vec3{.315f, .27f, .206f} * (1 + .24f * tone + .16f * grit);
                // Shell gravel shows through where the drift thins out.
                float cover = v.z - plane(v.x, v.y);
                float thin = 1 - smoothstep(.004f, .085f, cover + .035f * tone + .02f * grit);
                c = lerp(c, Vec3{.185f, .162f, .134f} * (1 + .3f * grit), thin);
                float duff = std::exp(-sq(d / 1.25f)) * (.6f + tone);
                c = lerp(c, {.19f, .135f, .082f}, saturate(duff));
                float damp = env.moisture * .6f;
                c = c * (1 - .4f * damp);
                vertex(m, v, up, {v.x, v.y}, {c, c.x * 1.17f}, .5f * tone, 1, .5f);
            }
        for (int j = 0; j < rings; ++j)
            for (int i = 0; i < sides; ++i) {
                uint32_t a = j * (sides + 1) + i;
                quad(m, a, a + 1, a + sides + 2, a + sides + 1);
            }
        geom_ops::compute_normals(m);
        out.meshes.push_back(std::move(m));

        for (int i = 0; i < 2; ++i) {
            uint32_t id = prototype(frond(seed.child("fallen", i), .9f, true, .012f));
            Rng r(seed.child("fallen pose", i));
            float a = heading + (i ? 2.2f : -1.25f) + r.range(-.3f, .3f);
            Vec3 p = ground(radial(a) * r.range(.9f, 1.4f)) + up * .015f;
            float yaw = a + r.range(-.7f, .7f);
            float size = r.range(.72f, .84f);
            out.instances[id].add(Mat4::translation(p) * Mat4::rotation_z(yaw) * Mat4::scale(size));
        }
        for (int i = 0; i < 11; ++i) {
            Rng r(seed.child("windfall", i));
            float a = r.uniform() * kTwoPi;
            float d = r.range(.65f, 2.9f);
            Vec3 lie = r.unit_sphere() * Vec3{1, 1, .25f};
            float size = r.range(.8f, 1);
            float light = r.range(.6f, 1.05f);
            Vec3 p = ground(radial(a) * d) + up * (.07f * size);
            InstanceState st;
            st.tint_scale = Vec3(light);
            out.instances[nut_id[i % 5 ? 2 : 1]].add(orient(p, lie, a, size), st);
        }
        debris();
        creeper();
    }

    void debris() {
        Prototype p;
        p.name = "Shredded leaflets";
        auto shreds = strands("Leaflet shreds", dry, litter);
        for (int i = 0; i < 42; ++i) {
            Rng r(seed.child("shred", i));
            Vec2 xy = r.disk() * (.16f + .5f * float(i % 3) / 2);
            float a = r.uniform() * kTwoPi;
            float len = r.range(.04f, .22f);
            float lift = r.range(.002f, .02f);
            float w = r.range(.0015f, .008f);
            Vec3 q{xy.x, xy.y, .004f}, d = radial(a) * len;
            shreds.add_strand({q - d, q + up * lift, q + d}, {w * .6f, w, w * .2f}, r.range(-.9f, .6f));
        }
        p.curves.push_back(std::move(shreds));
        uint32_t id = prototype(std::move(p));
        for (int i = 0; i < 230; ++i) {
            Rng r(seed.child("drifted", i));
            float a = r.uniform() * kTwoPi;
            float d = .3f + 3.6f * std::pow(r.uniform(), 1.5f);
            float light = r.range(.45f, 1.15f);
            float roll = r.uniform() * kTwoPi;
            float size = r.range(.6f, 1.1f);
            InstanceState st;
            st.tint_scale = Vec3(light);
            out.instances[id].add(orient(ground(radial(a) * d), up, roll, size), st);
        }
    }

    // Ipomoea pes-caprae: runners rooted in the sand carry paired notched leaves.
    void creeper() {
        Prototype p;
        p.name = "Notched leaf";
        Mesh m = sheet("Notched leaf", leaf, vine);
        for (int side = -1; side <= 1; side += 2) {
            Blade b;
            b.foot = {0, 0, .03f};
            b.dir = Vec3{1, .34f * side, .25f};
            b.face = up;
            b.len = .082f;
            b.width = .025f;
            b.fold = .22f;
            b.sag = .5f;
            b.base = {.06f, .115f, .024f, .5f};
            b.tip = {.08f, .13f, .03f, .5f};
            b.segments = 5;
            blade(m, b);
        }
        p.meshes.push_back(std::move(m));
        uint32_t id = prototype(std::move(p));
        auto runners = strands("Runners", stem, vine, Type::RoundBSpline);
        for (int i = 0; i < 15; ++i) {
            Rng r(seed.child("runner", i));
            float a = heading + kPi + r.range(-1.5f, 1.5f);
            Vec3 q = radial(a) * r.range(2.4f, 3.4f);
            float dir = a + r.range(-.9f, .9f);
            std::vector<Vec3> line;
            std::vector<float> width;
            for (int j = 0; j < 22; ++j) {
                dir += r.range(-.24f, .24f);
                q += radial(dir) * .11f;
                Vec3 g = ground(q) + up * .008f;
                line.push_back(g);
                width.push_back(.0032f - .0001f * j);
                for (int k = 0; k < 3; ++k) {
                    float yaw = dir + (k % 2 ? 1.f : -1.f) * r.range(.3f, 1.8f);
                    float size = r.range(.65f, 1.2f);
                    float light = r.range(.75f, 1.2f);
                    InstanceState st;
                    st.tint_scale = Vec3(light);
                    out.instances[id].add(Mat4::translation(g + radial(yaw) * .03f) * Mat4::rotation_z(yaw) *
                                              Mat4::scale(size), st);
                }
            }
            runners.add_strand(line, width, r.range(-.4f, .4f));
        }
        out.curves.push_back(std::move(runners));
    }

    static void compact(Mesh& m) {
        m.positions.shrink_to_fit();
        m.normals.shrink_to_fit();
        m.uvs.shrink_to_fit();
        m.attrs.shrink_to_fit();
        m.vertex_albedo.shrink_to_fit();
        m.indices.shrink_to_fit();
    }
    static void compact(CurveSet& c) {
        c.vertices.shrink_to_fit();
        c.indices.shrink_to_fit();
        c.vertex_tints.shrink_to_fit();
        c.vertex_v.shrink_to_fit();
    }

    void grow() {
        bole();
        crown();
        shore();
        for (auto& m : out.meshes)
            compact(m);
        for (auto& c : out.curves)
            compact(c);
        for (auto& p : out.prototypes) {
            for (auto& m : p.meshes)
                compact(m);
            for (auto& c : p.curves)
                compact(c);
        }
        // Green stem tissue holds roughly its own weight in water.
        out.estimated_mass_kg = 980. * kPi * girth * girth * height + 34 * 14. + 60 * 1.6;
        out.bounds = geom_ops::compute_asset_bounds(out);
    }
};

bool generate(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out = {};
    out.asset_name = "coconut_palm";
    out.category = "vegetation.tree";
    Coconut(out, seed, params, env).grow();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("coconut_palm", "vegetation.tree",
                    "Leaning coconut palm (Cocos nucifera) with ripening nuts on a beach strand", generate)
