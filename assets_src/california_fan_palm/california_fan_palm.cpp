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
constexpr int frond_ages = 11;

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

// Stem surface sampled at (height, bearing). The shader returns the radius with
// the weathering that belongs to the same relief.
struct Rind {
    float radius;
    Vec3 color;
    float nir, ao = 1, jitter = 0, curvature = 0, drip = 0;
};

template <class Axis, class Shade>
Mesh lathe(const char* name, MaterialId mat, PartId part, float z0, float z1, int rings, int sides, Axis&& axis,
           Shade&& shade) {
    Mesh m;
    m.name = name;
    m.default_material = mat;
    m.default_part = part;
    for (int j = 0; j <= rings; ++j) {
        float z = lerpf(z0, z1, float(j) / rings);
        Vec3 d = normalize(axis(z + .05f) - axis(z - .05f));
        Vec3 x = normalize(Vec3{1, 0, 0} - d * d.x), y = cross(d, x);
        for (int i = 0; i <= sides; ++i) {
            Vec3 v = radial(kTwoPi * (i % sides) / sides);
            Rind s = shade(z, v);
            Vec3 n = x * v.x + y * v.y;
            uint32_t id = vertex(m, axis(z) + n * s.radius, n, {float(i) / sides, z}, {s.color, s.nir}, s.jitter,
                                 s.ao, z);
            m.attrs[id].curvature = s.curvature;
            m.attrs[id].drip_factor = s.drip;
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
    return m;
}

struct FanPalm {
    AssetGeometry& out;
    Seed seed;
    const EnvState& env;
    PartId trunk = out.register_part("Ringed trunk", "tree.trunk");
    PartId rachis = out.register_part("Armed petioles", "tree.branch");
    PartId lamina = out.register_part("Pleated fans", "tree.foliage");
    PartId thread = out.register_part("Marginal threads", "tree.fibre");
    PartId dead = out.register_part("Petticoat", "tree.deadwood");
    PartId bloom = out.register_part("Fruiting panicles", "tree.flower");
    PartId fruit = out.register_part("Drupes", "tree.fruit");
    PartId wash = out.register_part("Oasis duff", "ground.soil");
    PartId stone = out.register_part("Canyon cobbles", "ground.rock");
    PartId grass = out.register_part("Deergrass", "ground.grass");
    static constexpr int thatch_kinds = 8;
    MaterialId bark, leaf, dry, stem, floss, straw, drupe, duff, granite;
    std::array<uint32_t, frond_ages> live_id{};
    std::array<uint32_t, thatch_kinds> thatch_id{};
    float height, girth, phase, hem;
    Vec3 lean;

    FanPalm(AssetGeometry& out, Seed seed, const AssetParams& params, const EnvState& env)
        : out(out), seed(seed), env(env) {
        Rng r(seed.child("habit"));
        float natural = r.range(13.4f, 16.2f) * (.61f + .6f * env.age);
        float stout = r.range(.36f, .42f);
        phase = r.uniform() * kTwoPi;
        height = clampf(params.get_float("height", natural), 3, 24);
        girth = .5f * clampf(params.get_float("dbh", 2 * stout), .4f, 1.2f);
        lean = radial(phase + 1) * (height * (.009f + .05f * env.wind_damage));
        // Fire consumes the thatch first and leaves a clean, charred column.
        float skirt = clampf(params.get_float("skirt", .47f), 0, .95f) * (1 - smoothstep(.15f, .6f, env.burn_severity));
        hem = height * (1 - skirt);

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
        auto add = [&](PhysicalMaterial m) { return out.custom_materials.register_material(std::move(m)); };
        auto m = material(B::PonderosaBarkOuter, "Washingtonia trunk", {.2f, .168f, .135f}, .3f, .92f, .42f, 58);
        m.density_kg_m3 = 580;
        bark = add(m);
        m = material(B::LiveGrass, "Washingtonia fan", {.07f, .1f, .036f}, .48f, .44f, .04f, 150);
        m.transmittance = Spectrum12::from_rgb_and_nir({.044f, .08f, .012f}, .36f);
        m.coat_weight = .22f;
        m.coat_roughness = .28f;
        m.weathering_tint = {.095f, .085f, .045f};
        leaf = add(m);
        m = material(B::DryGrass, "Petticoat thatch", {.25f, .17f, .096f}, .42f, .82f, .1f, 170);
        m.transmittance = Spectrum12::from_rgb_and_nir({.08f, .048f, .018f}, .2f);
        m.weathering_tint = {.13f, .095f, .062f};
        dry = add(m);
        m = material(B::DefaultNeutral, "Armed petiole", {.125f, .155f, .045f}, .47f, .42f, .05f, 60);
        m.micro_detail = MicroDetailType::WoodGrain;
        m.coat_weight = .22f;
        m.coat_roughness = .3f;
        stem = add(m);
        floss = add(material(B::DryGrass, "Marginal thread", {.52f, .46f, .35f}, .6f, .7f, .02f, 200));
        straw = add(material(B::DryGrass, "Panicle straw", {.33f, .235f, .12f}, .47f, .74f, .06f, 190));
        m = material(B::DefaultNeutral, "Black drupe", {.018f, .014f, .013f}, .16f, .36f, .02f, 200);
        m.coat_weight = .25f;
        drupe = add(m);
        duff = add(material(B::SierraSoil, "Frond duff", {.115f, .082f, .052f}, .19f, .95f, .45f, 52));
        granite = add(material(B::SierraGranite, "Desert granite", {.235f, .205f, .17f}, .27f, .9f, .25f, 70));

        auto& h = out.terrain_hint;
        h.preferred_target_z = height;
        h.preferred_camera_dist = height * 1.5f;
        h.slope_deg = 1.6f;
        h.relief_amplitude = 0; // Duff and cobbles sit on the slope plane shared with the renderer.
        h.ground_material = mat_id(B::GravelRoad);
        h.accent_material = mat_id(B::GravelRoad);
        h.grass_density = .3f;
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
        Vec3 q{x, y, 5.1f};
        float edge = 1 - smoothstep(1.4f, 3.5f, d + 1.1f * gradient_noise(q * .8f));
        return plane(x, y) - .05f + edge * (.1f + .05f * gradient_noise(q * 1.9f) + .012f * gradient_noise(q * 9)) +
               .1f * std::exp(-sq(d / (1.9f * girth)));
    }
    Vec3 ground(Vec3 p) const {
        p.z = std::max(grade(p.x, p.y), plane(p.x, p.y));
        return p;
    }
    Vec3 axis(float z) const {
        float t = z / height;
        return up * z + lean * (t * std::abs(t)) + cross(up, lean) * (.4f * std::sin(4.2f * t) * std::max(0.f, t));
    }
    float column(float z) const {
        float t = saturate(z / height);
        return girth * (1 - .24f * t + .34f * std::exp(-std::max(0.f, z) / .38f));
    }

    void bole() {
        auto shade = [&](float z, Vec3 v) {
            float wander = .02f * gradient_noise(v * 1.6f + up * (z * 1.7f)) + .006f * gradient_noise(v * 5 + up * (z * 6));
            float course = (z + wander) / .052f;
            float k = std::floor(course), u = course - k;
            float strength = .25f + .75f * value_noise(Vec3{k * 1.9f, 3, 1} + v * .8f);
            float ring = (1 - smoothstep(0, .22f, std::min(u, 1 - u))) * strength;
            float split = gradient_noise({v.x * 7.5f, v.y * 7.5f, z * .85f});
            float crack = smoothstep(.13f, .42f, split + .16f * gradient_noise({v.x * 21, v.y * 21, z * 3}));
            float pore = gradient_noise(v * 15 + up * (z * 21));
            float boss = std::exp(-std::max(0.f, z) / .35f);
            Rind s;
            s.radius = column(z) * (1 + .02f * gradient_noise(v * 1.2f + up * (z * .6f))) - .0065f * ring - .019f * crack +
                       .004f * pore + .03f * boss * gradient_noise(v * 3 + up * (z * 3));
            s.color = lerp({.245f, .212f, .172f}, {.17f, .137f, .105f}, saturate(.5f + 1.1f * pore));
            s.color = lerp(s.color, {.29f, .272f, .235f}, .55f * smoothstep(.05f, .35f, fbm(v * 1.3f + up * (z * .6f), 4)));
            s.color = lerp(s.color, {.062f, .044f, .031f}, saturate(.62f * ring + .85f * crack));
            s.color = lerp(s.color, {.135f, .1f, .072f}, .6f * boss);
            float soot = env.burn_severity * smoothstep(-.35f, .3f, 1.4f - 2 * z / height + .5f * split);
            s.color = lerp(s.color, {.02f, .016f, .013f}, saturate(1.6f * soot));
            s.nir = s.color.x * 1.35f + .04f;
            s.ao = 1 - .4f * ring - .5f * crack;
            s.jitter = .5f * pore;
            s.curvature = -.4f * ring - .5f * crack;
            s.drip = .4f * crack;
            return s;
        };
        out.meshes.push_back(lathe("Trunk", bark, trunk, -.6f, height + .12f, int((height + .72f) / .0175f), 88,
                                   [&](float z) { return axis(z); }, shade));
    }

    struct Pose {
        float rise, droop;
    };
    Pose pose(float age) const {
        return {lerpf(1.52f, -.6f, std::pow(age, 1.22f)), lerpf(.06f, .5f, age) + .3f * env.snow_load};
    }

    // Costapalmate blade. Neighbouring segments share their margins as far as the
    // sinus, which forms the pleats; past it each one tapers and falls by itself.
    Prototype fan(Seed key, float age, bool withered, float floor = -1e9f) {
        Prototype p;
        p.name = withered ? "Thatch fan" : "Pleated fan";
        Mesh blades = sheet("Fan", withered ? dry : leaf, withered ? dead : lamina);
        Mesh arms = sheet("Petiole", withered ? dry : stem, withered ? dead : rachis);
        arms.double_sided = false;
        auto fringe = strands("Threads", floss, thread);
        Rng r(key);
        bool fallen = floor > -1e8f;
        float grown = lerpf(.72f, 1, smoothstep(0, .16f, age));
        float len = r.range(1.45f, 1.85f) * grown;
        Pose at = pose(age);
        if (withered)
            at = {-.92f - .38f * r.uniform(), .35f};
        if (fallen)
            at = {.12f, .3f};
        float sway = r.range(-.18f, .18f);
        float twist = r.range(-.35f, .35f);
        Spine s = arch(len, at.rise, at.droop, sway, twist, floor);
        Vec4 body{.067f, .097f, .034f, .48f};
        float fresh = 1 - smoothstep(.02f, .22f, age), tired = smoothstep(.72f, 1, age);
        body = body * (1 - .7f * fresh) + Vec4{.1f, .148f, .042f, .52f} * (.7f * fresh);
        body = body * (1 - .55f * tired) + Vec4{.135f, .132f, .04f, .46f} * (.55f * tired);
        float bleach = r.uniform();
        Vec4 tan = Vec4{.27f, .182f, .098f, .43f} * (1 - bleach) + Vec4{.235f, .19f, .14f, .4f} * bleach;
        Vec4 brittle{.3f, .215f, .125f, .45f};
        stalk(arms, s, 16, 8,
              [&](float t) {
                  float clasp = std::exp(-t * 11);
                  return Vec2{.013f + .012f * (1 - t) + .06f * clasp, .008f + .008f * (1 - t) + .012f * clasp};
              },
              [&](float t, Vec3 v) {
                  if (withered)
                      return Vec4{.22f, .145f, .08f, .39f};
                  float base = std::exp(-t * 8), margin = smoothstep(.72f, .98f, std::abs(v.x));
                  Vec4 c = Vec4{.12f, .155f, .042f, .49f} * (1 - base) + Vec4{.24f, .16f, .07f, .43f} * base;
                  return c * (1 - .7f * margin) + Vec4{.26f, .165f, .045f, .45f} * (.7f * margin);
              });
        for (int i = 0; i < 40; ++i) {
            Rng b(key.child("spine", i));
            float t = .06f + .7f * (i / 2 + b.uniform()) / 20;
            float side = i % 2 ? 1.f : -1.f;
            auto f = s.at(t);
            Blade l;
            l.foot = f.p + f.side * (side * (.013f + .012f * (1 - t) + .06f * std::exp(-t * 11)) * .93f);
            l.dir = f.side * side + f.d * (i % 3 ? .55f : -.5f);
            l.face = f.face;
            l.len = b.range(.011f, .021f);
            l.width = .0036f;
            l.sag = 0;
            l.base = l.tip = withered ? tan : Vec4{.29f, .18f, .045f, .46f};
            l.segments = 2;
            blade(arms, l);
        }

        constexpr int count = 60, fused = 4, stations = 11;
        float spread = withered ? .95f : lerpf(.5f, 2.5f, smoothstep(.0f, .16f, age));
        float reach = r.range(.98f, 1.14f) * grown;
        auto hub = s.at(1);
        struct Station {
            Vec3 p, d, n;
        };
        std::vector<Station> rib(count * stations);
        std::vector<float> lengths(count);
        auto extent = [&](int i, int j) {
            constexpr float sinus = .47f;
            float x = j <= fused ? sinus * j / fused : lerpf(sinus, 1, float(j - fused) / (stations - 1 - fused));
            return x * lengths[i];
        };
        for (int i = 0; i < count; ++i) {
            Rng b(key.child("segment", i));
            float a = spread * (2.f * (i + .5f) / count - 1);
            float rim = std::abs(a) / 2.5f;
            lengths[i] = reach * (1 - .3f * sq(rim)) * b.range(.93f, 1.05f);
            float costa = std::pow(std::max(0.f, std::cos(a * .62f)), 2.f);
            // The two halves of the blade fold up toward each other along the costa.
            float cup = withered ? b.range(-.5f, .5f) : .42f * std::abs(std::sin(a)) - .12f;
            Vec3 p0 = hub.p + hub.d * (.27f * grown * costa) - hub.face * (.075f * sq(costa));
            Vec3 d = normalize(hub.d * std::cos(a) + hub.side * std::sin(a) + hub.face * cup);
            Vec3 n = normalize(hub.face - d * dot(hub.face, d));
            float sag = withered ? b.range(1.5f, 3.4f) : (.14f + 2.1f * smoothstep(.1f, .75f, age)) * b.range(.7f, 1.35f);
            float stray = b.range(-.55f, .55f) * (withered ? 2.6f : 1);
            float snapped = b.chance(.05f * age + .4f * env.wind_damage) ? 3.4f : 0;
            Vec3 q = p0;
            for (int j = 0; j < stations; ++j) {
                rib[i * stations + j] = {q, d, n};
                if (j + 1 == stations)
                    break;
                float step = extent(i, j + 1) - extent(i, j);
                float free = float(std::max(0, j + 1 - fused)) / (stations - 1 - fused);
                float bend = step / reach * (.24f * sag + free * (2.1f * sag + (free > .3f ? snapped : 0)));
                d = normalize(d - up * bend + hub.side * (stray * free * step / reach));
                n = normalize(n - d * dot(n, d));
                q += d * step;
                if (q.z < floor + .004f * (i % 3)) {
                    q.z = floor + .004f * (i % 3);
                    d = normalize(Vec3{d.x, d.y, 0} + radial(float(i)) * .02f);
                }
            }
        }
        auto margin = [&](int i, int j) { // Ridge between segments i - 1 and i
            if (i == 0 || i == count) {
                const auto &e = rib[(i ? count - 1 : 0) * stations + j], &g = rib[(i ? count - 2 : 1) * stations + j];
                return e.p + (e.p - g.p) * .5f + e.n * (.3f * length(e.p - g.p));
            }
            const auto &e = rib[(i - 1) * stations + j], &g = rib[i * stations + j];
            return (e.p + g.p) * .5f + normalize(e.n + g.n) * (.3f * length(e.p - g.p));
        };
        for (int i = 0; i < count; ++i) {
            Rng b(key.child("tissue", i));
            float shade = b.range(.87f, 1.14f), jitter = b.range(-.55f, .5f);
            float withers = .98f - .16f * tired - .17f * b.uniform() * (1 - env.moisture);
            float slim = withered ? b.range(.45f, .85f) : 1;
            uint32_t last[4]{};
            float half = 0;
            for (int j = 0; j < stations; ++j) {
                const auto& e = rib[i * stations + j];
                float t = extent(i, j) / lengths[i];
                Vec3 left = margin(i, j), right = margin(i + 1, j);
                if (j == fused)
                    half = .5f * length(right - left);
                if (j > fused) {
                    float free = float(j - fused) / (stations - 1 - fused);
                    float w = half * std::pow(1 - .97f * free, .8f) * slim;
                    Vec3 x = normalize(cross(e.d, e.n));
                    Vec3 ridge = e.n * (.6f * w * (1 - .5f * free));
                    if (dot(x, right - left) < 0)
                        x = -x;
                    left = e.p - x * w + ridge;
                    right = e.p + x * w + ridge;
                }
                float brown = smoothstep(withers - .12f, withers + .05f, t);
                Vec4 c = withered ? tan * (shade * (1.08f - .2f * t)) : body * shade * (1 - brown) + brittle * brown;
                // Pale yellowish rib over the darker pleat walls.
                Vec4 vein = withered ? c * 1.1f : c * .8f + Vec4{.15f, .165f, .05f, .5f} * .2f;
                Vec3 nl = normalize(cross(e.d, e.p - left)), nr = normalize(cross(e.d, right - e.p));
                nl = dot(nl, e.n) < 0 ? -nl : nl;
                nr = dot(nr, e.n) < 0 ? -nr : nr;
                float ao = .72f + .28f * smoothstep(0, .5f, t);
                uint32_t v[4] = {vertex(blades, left, nl, {0, t}, c, jitter, 1),
                                 vertex(blades, e.p, nl, {.5f, t}, vein, jitter, ao),
                                 vertex(blades, e.p, nr, {.5f, t}, vein, jitter, ao),
                                 vertex(blades, right, nr, {1, t}, c, jitter, 1)};
                if (j) {
                    quad(blades, last[0], last[1], v[1], v[0]);
                    quad(blades, last[2], last[3], v[3], v[2]);
                }
                std::copy(v, v + 4, last);
            }
            if (i && !fallen) {
                Vec3 q = margin(i, fused);
                Vec3 d = rib[i * stations + fused].d;
                float curl = b.range(-1.6f, 1.6f);
                float drop = b.range(.1f, .3f);
                fringe.add_strand({q, q + d * (.4f * drop) + hub.side * (.12f * drop * curl) - up * (.1f * drop),
                                   q + d * (.65f * drop) - up * (.5f * drop) - hub.side * (.1f * drop * curl),
                                   q + d * (.6f * drop) - up * drop + hub.side * (.1f * drop * curl)},
                                  {.0008f, .0007f, .0006f, .0003f}, b.range(-.4f, .4f));
            }
        }
        p.meshes.push_back(std::move(arms));
        p.meshes.push_back(std::move(blades));
        p.curves.push_back(std::move(fringe));
        return p;
    }

    void place(uint32_t id, Vec3 p, float yaw, float tilt, float size, Vec3 tint) {
        InstanceState st;
        st.tint_scale = tint;
        out.instances[id].add(
            Mat4::translation(p) * Mat4::rotation_z(yaw) * Mat4::rotation_y(-tilt) * Mat4::scale(size), st);
    }

    void crown() {
        for (int k = 0; k < frond_ages; ++k)
            live_id[k] = prototype(fan(seed.child("fan", k), (k + .5f) / frond_ages, false));
        Rng habit(seed.child("crown"));
        int count = 44 + habit.range_int(0, 6);
        float vigor = clampf(.72f + .021f * height, .72f, 1.12f);
        for (int i = 0; i < count; ++i) {
            Rng r(seed.child("insertion", i));
            float age = (i + .15f) / count;
            if (r.chance(.7f * env.wind_damage * age) || r.chance(.75f * env.burn_severity * age))
                continue;
            int k = std::min(int(age * frond_ages), frond_ages - 1);
            float yaw = phase + 1 + i * golden + r.range(-.14f, .14f);
            float tilt = pose(age).rise - pose((k + .5f) / frond_ages).rise + r.range(-.1f, .1f);
            float size = vigor * r.range(.92f, 1.08f);
            float light = r.range(.86f, 1.14f);
            float warm = r.range(.92f, 1.1f);
            float reach = column(height) * .8f * smoothstep(0, .3f, age);
            place(live_id[k], axis(height + .34f - .85f * age) + radial(yaw) * reach, yaw, tilt, size,
                  Vec3{warm, 1, .98f} * light);
        }
    }

    // Marcescent fans shingle downward from the crown; the oldest are grey, torn
    // and pressed close, the youngest still stand out from the trunk.
    void petticoat() {
        for (int k = 0; k < thatch_kinds; ++k)
            thatch_id[k] = prototype(fan(seed.child("thatch", k), 1, true));
        float top = height - .42f, drop = top - hem;
        if (drop < .4f)
            return;
        int count = int(39 * drop);
        for (int i = 0; i < count; ++i) {
            Rng r(seed.child("shingle", i));
            float t = (i + r.uniform()) / count; // 0 at the crown, 1 at the ragged hem
            float z = top - (drop - 1.5f) * t;
            float yaw = phase + i * golden + r.range(-.3f, .3f);
            float bulk = r.range(0, .3f) * (1 - .35f * t);
            float tilt = lerpf(.3f, -.12f, std::pow(t, .55f)) + r.range(-.13f, .16f);
            float size = r.range(.84f, 1.08f) * lerpf(1, .86f, t);
            float light = r.range(.62f, 1.12f) * lerpf(1.08f, .8f, t);
            float grey = r.range(.0f, .22f) * (.4f + t);
            int kind = r.range_int(0, thatch_kinds - 1);
            place(thatch_id[kind], axis(z) + radial(yaw) * (column(z) + bulk), yaw, tilt, size,
                  Vec3{1 - .3f * grey, 1, 1 + .9f * grey} * light);
        }
    }

    void panicles() {
        Prototype bead;
        bead.name = "Drupe";
        bead.meshes.push_back(sheet("Drupe", drupe, fruit));
        bead.meshes[0].double_sided = false;
        stalk(bead.meshes[0], arch(.0085f, kHalfPi, 0, 0, 0), 4, 6,
              [](float t) { return Vec2(.0002f + .0038f * std::sqrt(std::max(0.f, 4 * t * (1 - t)))); },
              [](float, Vec3) { return Vec4{.018f, .013f, .012f, .16f}; });
        uint32_t id = prototype(std::move(bead));
        Mesh necks = sheet("Panicle axes", straw, bloom);
        auto sprays = strands("Panicle branches", straw, bloom);
        float ripe = smoothstep(.42f, .72f, env.season) * (1 - smoothstep(.9f, 1, env.season));
        for (int i = 0; i < 7; ++i) {
            Seed key = seed.child("panicle", i);
            Rng r(key);
            float yaw = phase + .8f + i * golden + r.range(-.2f, .2f);
            float len = r.range(2.7f, 3.5f);
            float rise = r.range(.25f, .75f);
            Spine s = arch(len, rise, 2, r.range(-.2f, .2f), 0);
            Mat4 xf = Mat4::translation(axis(height - .12f) + radial(yaw) * (.8f * column(height))) *
                      Mat4::rotation_z(yaw);
            for (auto& f : s.frames) {
                f.p = xf.transform_point(f.p);
                f.d = xf.transform_vector(f.d);
                f.side = xf.transform_vector(f.side);
                f.face = xf.transform_vector(f.face);
            }
            stalk(necks, s, 30, 7, [](float t) { return Vec2(.019f - .015f * t); },
                  [](float t, Vec3) { return Vec4{.22f, .2f, .075f, .47f} * (1 - t) + Vec4{.33f, .24f, .12f, .47f} * t; });
            for (int j = 0; j < 26; ++j) {
                Rng b(key.child("bough", j));
                float t = .38f + .6f * j / 26;
                auto f = s.at(t);
                Vec3 v = radial(j * golden);
                Vec3 dir = normalize(f.d + f.side * (.8f * v.x) + f.face * (.6f * v.y));
                float bough = lerpf(.48f, .16f, t) * b.range(.8f, 1.2f);
                for (int k = 0; k < 11; ++k) {
                    float along = .15f + .85f * k / 10;
                    Vec3 q = f.p + dir * (bough * along) - up * (.55f * bough * sq(along));
                    float drop = b.range(.07f, .2f);
                    Vec3 stray = b.unit_sphere();
                    Vec3 tip = q + stray * (.4f * drop) - up * drop;
                    if (k == 0)
                        sprays.add_strand({f.p, f.p + dir * (.5f * bough) - up * (.14f * bough),
                                           f.p + dir * bough - up * (.55f * bough)}, {.003f, .0022f, .0012f});
                    sprays.add_strand({q, lerp(q, tip, .5f) + stray * (.15f * drop), tip}, {.0012f, .001f, .0006f},
                                      b.range(-.6f, .6f));
                    for (int n = 0; n < 3; ++n) {
                        float u = b.range(.2f, 1);
                        float size = b.range(.8f, 1.2f) * ripe;
                        float roll = b.uniform() * kTwoPi;
                        if (ripe > .25f)
                            out.instances[id].add(orient(lerp(q, tip, u) + stray * .004f, stray, roll, size));
                    }
                }
            }
        }
        out.meshes.push_back(std::move(necks));
        out.curves.push_back(std::move(sprays));
    }

    void oasis() {
        Mesh m;
        m.name = "Duff mound";
        m.default_material = duff;
        m.default_part = wash;
        constexpr int sides = 144, rings = 72;
        for (int j = 0; j <= rings; ++j)
            for (int i = 0; i <= sides; ++i) {
                float d = .05f + 4.4f * j / rings;
                Vec3 v = radial(kTwoPi * (i % sides) / sides) * d;
                v.z = grade(v.x, v.y);
                float tone = fbm(v * 2.1f, 4), grit = gradient_noise(v * 25);
                float cover = v.z - plane(v.x, v.y);
                float thin = 1 - smoothstep(0, .09f, cover + .03f * tone);
                Vec3 c = Vec3{.112f, .078f, .049f} * (1 + .3f * tone + .22f * grit) * (1 - .35f * env.moisture);
                c = lerp(c, Vec3{.145f, .118f, .09f} * (1 + .3f * grit), thin);
                vertex(m, v, up, {v.x, v.y}, {c, c.x * 1.5f}, .6f * tone, saturate(.9f + .3f * grit), .5f);
            }
        for (int j = 0; j < rings; ++j)
            for (int i = 0; i < sides; ++i) {
                uint32_t a = j * (sides + 1) + i;
                quad(m, a, a + 1, a + sides + 2, a + sides + 1);
            }
        geom_ops::compute_normals(m);
        out.meshes.push_back(std::move(m));

        std::array<uint32_t, 3> flat{};
        for (int k = 0; k < int(flat.size()); ++k)
            flat[k] = prototype(fan(seed.child("fallen", k), .9f, true, .014f));
        for (int i = 0; i < 17; ++i) {
            Rng r(seed.child("windfall", i));
            float a = i * golden + r.range(-.4f, .4f);
            float d = r.range(.5f, 2.7f);
            float yaw = r.uniform() * kTwoPi;
            float size = r.range(.75f, 1.02f);
            float light = r.range(.55f, 1.02f);
            place(flat[i % flat.size()], ground(radial(a) * d) + up * (.02f * (i % 3)), yaw, 0, size, Vec3(light));
        }
        for (int i = 0; i < 7; ++i) {
            Seed key = seed.child("cobble", i);
            Rng r(key);
            float a = r.uniform() * kTwoPi;
            float d = r.range(.9f, 3.3f);
            float size = r.range(.08f, .34f);
            float wide = size * r.range(.6f, .92f);
            float tall = size * r.range(.42f, .7f);
            float tone = r.range(-.6f, .4f);
            RockOptions opts;
            opts.subdivisions = 3;
            opts.fracture_planes = 7;
            opts.fracture_strength = .2f;
            opts.material = granite;
            opts.part = stone;
            Mesh rock = geom_ops::make_displaced_rock(key, {size, wide, tall}, opts);
            Vec3 at = ground(radial(a) * d) + up * (.22f * tall);
            for (size_t j = 0; j < rock.positions.size(); ++j) {
                rock.positions[j] += at;
                rock.attrs[j].height_above_ground = rock.positions[j].z - at.z + tall;
                rock.attrs[j].color_jitter = tone;
            }
            out.meshes.push_back(std::move(rock));
        }
        // Volunteers from the seed rain come up through the duff.
        for (int i = 0; i < 4; ++i) {
            Seed key = seed.child("seedling", i);
            Rng r(key);
            float a = phase + .9f + i * 1.7f;
            Vec3 p = ground(radial(a) * r.range(1.5f, 2.4f)) - up * .03f;
            float vigor = r.range(.2f, .36f) * (1 - .7f * env.burn_severity);
            for (int j = 0; j < 7; ++j) {
                Rng b(key.child("leaf", j));
                float yaw = a + j * golden;
                float tilt = b.range(-.2f, .2f);
                float light = b.range(.95f, 1.25f);
                place(live_id[1 + (j * 5) / 7], p, yaw, tilt, vigor * b.range(.8f, 1.15f), Vec3(light));
            }
        }
        auto culms = strands("Deergrass culms", mat_id(B::DryGrass), grass);
        auto green = strands("Deergrass blades", mat_id(B::LiveGrass), grass);
        for (int i = 0; i < 11; ++i) {
            Seed key = seed.child("tussock", i);
            Rng r(key);
            float a = r.uniform() * kTwoPi;
            Vec3 base = ground(radial(a) * r.range(1.7f, 3.4f));
            float size = r.range(.28f, .62f) * (1 - .8f * env.burn_severity);
            for (int j = 0; j < 210; ++j) {
                Rng b(key.child("blade", j));
                Vec2 disk = b.disk();
                float tall = size * b.range(.55f, 1.15f);
                float tint = b.range(-.9f, .6f);
                Vec3 dir{disk.x, disk.y, 0};
                float out_x = length(disk);
                Vec3 q = base + dir * (.14f * size) - up * .02f;
                bool live = b.chance(.2f + .6f * env.moisture);
                (live ? green : culms)
                    .add_strand({q, q + dir * (.24f * tall) + up * (.55f * tall),
                                 q + dir * (.62f * tall) + up * (tall * (.95f - .2f * out_x)),
                                 q + dir * (1.02f * tall) + up * (tall * (1.1f - .62f * out_x))},
                                {.0014f, .0012f, .0009f, .0002f}, tint);
            }
        }
        out.curves.push_back(std::move(culms));
        out.curves.push_back(std::move(green));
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
    void finish() {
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
    }

    void grow() {
        bole();
        crown();
        petticoat();
        panicles();
        oasis();
        finish();
        out.estimated_mass_kg = 780. * kPi * girth * girth * height * .8 + 46 * 5. + 39 * (height - hem) * 1.6;
        out.bounds = geom_ops::compute_asset_bounds(out);
    }
};

bool generate(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out = {};
    out.asset_name = "california_fan_palm";
    out.category = "vegetation.tree";
    FanPalm(out, seed, params, env).grow();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("california_fan_palm", "vegetation.tree",
                    "California fan palm (Washingtonia filifera) with a petticoat of dead fronds in a desert oasis",
                    generate)
