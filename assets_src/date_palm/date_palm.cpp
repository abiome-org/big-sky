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
constexpr int frond_ages = 12;

Vec3 radial(float a) { return {std::cos(a), std::sin(a), 0}; }
float sq(float x) { return x * x; }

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

struct Date {
    AssetGeometry& out;
    Seed seed;
    const EnvState& env;
    PartId trunk = out.register_part("Fibrous stem", "tree.trunk");
    PartId boot = out.register_part("Pruned frond boots", "tree.bark");
    PartId root = out.register_part("Root boss", "tree.root");
    PartId rachis = out.register_part("Midribs", "tree.branch");
    PartId lamina = out.register_part("Leaflets", "tree.foliage");
    PartId dead = out.register_part("Dry fronds", "tree.deadwood");
    PartId fibre = out.register_part("Sheath fibre", "tree.sheath");
    PartId stalks = out.register_part("Fruit stalks", "tree.flower");
    PartId fruit = out.register_part("Dates", "tree.fruit");
    PartId soil = out.register_part("Irrigation basin", "ground.soil");
    PartId litter = out.register_part("Orchard litter", "ground.litter");
    PartId weeds = out.register_part("Basin grass", "ground.grass");
    MaterialId bark, butt, leaf, dry, stem, sweet, coir, cord, loam;
    std::array<uint32_t, frond_ages> live_id{};
    static constexpr int boot_kinds = 7, strand_kinds = 4;
    std::array<uint32_t, boot_kinds> boot_id{};
    float height, girth, phase, ripe;
    Vec3 lean;

    Date(AssetGeometry& out, Seed seed, const AssetParams& params, const EnvState& env)
        : out(out), seed(seed), env(env) {
        Rng r(seed.child("habit"));
        float natural = r.range(12.4f, 14.8f) * (.61f + .6f * env.age);
        float stout = r.range(.185f, .205f);
        phase = r.uniform() * kTwoPi;
        height = clampf(params.get_float("height", natural), 3, 24);
        girth = .5f * clampf(params.get_float("dbh", 2 * stout), .24f, .7f);
        lean = radial(phase + 1) * (height * (.016f + .08f * env.wind_damage));
        ripe = clampf(params.get_float("ripeness", smoothstep(.22f, .86f, env.season)), 0, 1);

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
        bark = add(material(B::PonderosaBarkFissure, "Date palm stem", {.095f, .066f, .043f}, .23f, .95f, .5f, 60));
        auto m = material(B::WeatheredTimber, "Weathered frond boot", {.185f, .13f, .087f}, .32f, .92f, .34f, 120);
        m.density_kg_m3 = 420;
        butt = add(m);
        m = material(B::LiveGrass, "Phoenix leaflet", {.075f, .102f, .056f}, .47f, .5f, .04f, 170);
        m.transmittance = Spectrum12::from_rgb_and_nir({.04f, .068f, .016f}, .34f);
        m.coat_weight = .13f;
        m.coat_roughness = .4f;
        m.weathering_tint = {.1f, .094f, .06f};
        leaf = add(m);
        m = material(B::DryGrass, "Dry frond", {.27f, .19f, .108f}, .43f, .8f, .1f, 190);
        m.transmittance = Spectrum12::from_rgb_and_nir({.09f, .055f, .02f}, .22f);
        m.weathering_tint = {.15f, .11f, .07f};
        dry = add(m);
        m = material(B::DefaultNeutral, "Midrib", {.16f, .175f, .07f}, .47f, .46f, .05f, 60);
        m.micro_detail = MicroDetailType::WoodGrain;
        m.coat_weight = .15f;
        m.coat_roughness = .35f;
        stem = add(m);
        m = material(B::DefaultNeutral, "Date skin", {.3f, .13f, .022f}, .45f, .34f, .05f, 260);
        m.micro_detail = MicroDetailType::FoliageNeedle;
        m.coat_weight = .4f;
        m.coat_roughness = .2f;
        m.subsurface = .45f;
        sweet = add(m);
        coir = add(material(B::WeatheredTimber, "Leaf-sheath fibre", {.19f, .112f, .058f}, .34f, .94f, .3f, 210));
        cord = add(material(B::WeatheredTimber, "Cord root", {.13f, .092f, .062f}, .27f, .92f, .3f, 130));
        m = material(B::SierraSoil, "Basin loam", {.098f, .068f, .042f}, .16f, .94f, .42f, 46);
        loam = add(m);

        auto& h = out.terrain_hint;
        h.preferred_target_z = height;
        h.preferred_camera_dist = height * 1.5f;
        h.slope_deg = .6f;
        h.relief_amplitude = 0; // Basin and litter sit on the slope plane shared with the renderer.
        h.ground_material = mat_id(B::SierraSoil);
        h.accent_material = mat_id(B::SierraSoil);
        h.grass_density = .35f;
        h.accent_radius = 4;
    }

    uint32_t prototype(Prototype p) {
        uint32_t id = out.add_prototype(std::move(p));
        out.instances.push_back({id, {}, {}});
        return id;
    }
    float plane(float x, float y) const {
        return geom_ops::sample_terrain_height(x, y, out.terrain_hint, out.cutouts, seed.child("ground"));
    }
    // Hoed bank around a sunken watering basin.
    float grade(float x, float y) const {
        float d = length(Vec2{x, y});
        Vec3 q{x, y, 1.7f};
        float ring = 1.72f + .17f * gradient_noise(radial(std::atan2(y, x)) * 1.6f + Vec3(7));
        float bank = std::exp(-sq((d - ring) / .27f));
        float edge = 1 - smoothstep(2.3f, 3.1f, d + .4f * gradient_noise(q * .9f));
        float clod = gradient_noise(q * 3.1f) + .6f * gradient_noise(q * 8.3f);
        return plane(x, y) - .06f + edge * (.075f + .15f * bank + .014f * clod * (1 + bank)) +
               .06f * std::exp(-sq(d / .5f));
    }
    Vec3 ground(Vec3 p) const {
        p.z = std::max(grade(p.x, p.y), plane(p.x, p.y));
        return p;
    }
    Vec3 axis(float z) const {
        float t = z / height;
        return up * z + lean * (t * std::abs(t)) + cross(up, lean) * (.4f * std::sin(4.5f * t) * std::max(0.f, t));
    }
    float column(float z) const {
        float t = saturate(z / height);
        return girth * (1 - .1f * t + .5f * std::exp(-std::max(0.f, z) / .3f) + .1f * smoothstep(.9f, 1, t));
    }

    void bole() {
        auto shade = [&](float z, Vec3 v) {
            float grain = gradient_noise({v.x * 8, v.y * 8, z * 5});
            float pit = gradient_noise(v * 13 + up * (z * 27));
            float boss = std::exp(-std::max(0.f, z) / .35f);
            Rind s;
            s.radius = column(z) + .012f * grain + .006f * pit + .035f * boss * gradient_noise(v * 3 + up * (z * 4));
            float tone = saturate(.5f + .8f * grain + .5f * pit);
            s.color = lerp({.045f, .03f, .019f}, {.135f, .096f, .064f}, tone);
            s.nir = s.color.x * 1.7f + .04f;
            s.ao = .55f + .45f * tone;
            s.jitter = grain;
            return s;
        };
        out.meshes.push_back(lathe("Fibrous stem", bark, trunk, -.6f, height + .1f, int((height + .7f) / .035f), 48,
                                   [&](float z) { return axis(z); }, shade));
        auto cords = strands("Root boss", cord, root, Type::RoundBSpline);
        for (int i = 0; i < 620; ++i) {
            Rng r(seed.child("cord root", i));
            float a = i * golden + r.range(-.2f, .2f);
            float z = .42f * sq(r.uniform()) + .02f;
            float spread = r.range(.05f, .3f);
            float swing = r.range(-.35f, .35f);
            float w = r.range(.004f, .0085f);
            float tint = r.range(-.8f, .4f);
            Vec3 v = radial(a);
            Vec3 foot = axis(z) + v * column(z);
            Vec3 end = ground(foot + radial(a + swing) * spread) - up * .05f;
            Vec3 mid = lerp(foot, end, .45f) + v * .035f + up * (.1f * z);
            cords.add_strand({foot - v * .03f, mid, lerp(mid, end, .7f), end}, {w, w, w * .9f, w * .7f}, tint);
        }
        out.curves.push_back(std::move(cords));
    }

    // Petiole stub left by the pruning saw: a keeled wedge, wide where it clasped
    // the stem, ending in an oblique fibrous cut. +X points away from the stem.
    Prototype stub(Seed key) {
        Prototype p;
        p.name = "Frond boot";
        Mesh m = sheet("Boot", butt, boot);
        m.double_sided = false;
        constexpr int across = 14, along = 9;
        Rng r(key);
        Vec3 offset = r.unit_sphere() * 13;
        float skew = r.range(-.018f, .018f);
        float keel = r.range(.052f, .074f);
        float cut = r.range(-.035f, .02f);
        auto shape = [&](float u, float v) {
            float half = lerpf(.102f, .047f, std::pow(v, .8f));
            float rough = gradient_noise(Vec3{u * 3.2f, v * 2.6f, 0} + offset);
            float body = std::pow(std::max(0.f, 1 - u * u), .55f);
            float out_x = (.012f + keel * std::pow(v, .85f)) * body + .009f * rough * body;
            return Vec3{out_x - .012f, u * half + skew * v, .172f * v + .012f * body * v + cut * u * v * .4f};
        };
        for (int j = 0; j <= along; ++j)
            for (int i = 0; i <= across; ++i) {
                float u = 2.f * i / across - 1, v = float(j) / along;
                float fleck = gradient_noise(Vec3{u * 14, v * 3.4f, 2} + offset);
                Vec3 c = lerp({.088f, .058f, .036f}, {.21f, .152f, .104f}, saturate(.38f + .55f * v + .8f * fleck));
                vertex(m, shape(u, v), normalize(Vec3{1 - std::abs(u) * .6f, u * .8f, -.25f}), {u, v},
                       {c, c.x * 1.5f + .05f}, fleck, saturate(.42f + .75f * v));
            }
        for (int j = 0; j < along; ++j)
            for (int i = 0; i < across; ++i) {
                uint32_t a = j * (across + 1) + i;
                quad(m, a, a + 1, a + across + 2, a + across + 1);
            }
        // Sawn face, sloping back to shed water into the next axil.
        uint32_t base = uint32_t(m.positions.size());
        Vec3 heel{-.012f, skew, .196f};
        Vec3 face = normalize(Vec3{.55f, 0, 1});
        vertex(m, heel, face, {.5f, .5f}, {.115f, .081f, .053f, .22f}, -.4f, .5f);
        for (int ring = 1; ring <= 3; ++ring)
            for (int i = 0; i <= across; ++i) {
                float u = 2.f * i / across - 1;
                Vec3 q = lerp(heel, shape(u, 1), ring / 3.f);
                float pore = gradient_noise(q * 160 + offset);
                Vec3 c = Vec3{.235f, .178f, .122f} * (.82f + .55f * pore);
                vertex(m, q + up * (.004f * pore), face, {u, 1}, {c, c.x * 1.4f}, pore, .85f);
            }
        for (int i = 0; i < across; ++i) {
            uint32_t a = base + 1 + i, w = across + 1;
            tri(m, base, a, a + 1);
            quad(m, a, a + 1, a + w + 1, a + w);
            quad(m, a + w, a + w + 1, a + 2 * w + 1, a + 2 * w);
        }
        p.meshes.push_back(std::move(m));
        return p;
    }

    void boots() {
        for (int k = 0; k < boot_kinds; ++k)
            boot_id[k] = prototype(stub(seed.child("boot", k)));
        float z = .18f;
        for (int i = 0; z < height + .16f; ++i) {
            Rng r(seed.child("boot spiral", i));
            float t = z / height;
            float fresh = smoothstep(.84f, 1, t), worn = 1 - smoothstep(.02f, .3f, t);
            float a = phase + i * golden + r.range(-.035f, .035f);
            float wide = r.range(.94f, 1.08f) * (girth / .195f) * (1 - .1f * t + .3f * std::exp(-z / .3f));
            float deep = wide * r.range(.82f, 1.15f) * (1 - .52f * worn) * (1 + .35f * fresh);
            float tall = wide * r.range(.92f, 1.1f) * (1 + .62f * fresh);
            float tilt = r.range(-.05f, .07f) + .2f * fresh;
            float light = r.range(.72f, 1.18f) * (1 + .18f * t);
            float warm = r.range(.95f, 1.08f) + .1f * fresh;
            float lost = r.uniform();
            Vec3 p = axis(z) + radial(a) * (column(z) - .004f);
            z += .0149f * (1 + .35f * fresh);
            if (lost < .05f + .12f * worn * env.weathering)
                continue;
            InstanceState st;
            st.tint_scale = Vec3{light * warm, light, light * (1.03f - .1f * fresh)};
            st.instance_id = uint32_t(i + 1);
            st.scorch = env.burn_severity * (1 - smoothstep(.1f, .75f, t));
            out.instances[boot_id[r.range_int(0, boot_kinds - 1)]].add(
                Mat4::translation(p) * Mat4::rotation_z(a) * Mat4::rotation_y(tilt) * Mat4::scale({deep, wide, tall}),
                st);
        }
        auto weave = strands("Sheath fibre", coir, fibre);
        for (int i = 0; i < 2300; ++i) {
            Rng r(seed.child("coir", i));
            float a = r.uniform() * kTwoPi;
            float s = r.uniform();
            float base = height - 1.5f * s * s + .22f;
            float slant = (i % 2 ? 1.f : -1.f) * r.range(.15f, .75f);
            float rise = r.range(-.06f, .24f);
            float loose = r.chance(.2f) ? r.range(.05f, .15f) : r.range(.0f, .05f);
            float w = r.range(.0011f, .0029f);
            float tint = r.range(-.9f, .7f);
            std::vector<Vec3> line;
            for (int j = 0; j < 4; ++j) {
                float t = j / 3.f;
                line.push_back(axis(base + rise * t) + radial(a + slant * t) * (column(base) + .035f + loose * t));
            }
            weave.add_strand(line, {w, w, w * .8f, w * .3f}, tint);
        }
        out.curves.push_back(std::move(weave));
    }

    struct Pose {
        float rise, droop;
    };
    Pose pose(float age) const {
        return {lerpf(1.47f, -.38f, std::pow(age, .95f)),
                lerpf(.2f, .98f, smoothstep(0, .4f, age)) - .22f * smoothstep(.65f, 1, age) + .3f * env.snow_load};
    }

    Prototype frond(Seed key, float age, bool withered, float floor = -1e9f) {
        Prototype p;
        p.name = withered ? "Dry frond" : "Pinnate frond";
        Mesh blades = sheet("Leaflets", withered ? dry : leaf, withered ? dead : lamina);
        Mesh axis = sheet("Midrib", withered ? dry : stem, withered ? dead : rachis);
        axis.double_sided = false;
        Rng r(key);
        bool fallen = floor > -1e8f;
        float len = r.range(3.65f, 4.15f) * lerpf(.62f, 1, smoothstep(0, .14f, age));
        Pose at = pose(age);
        if (withered)
            at = {-.95f, .4f};
        if (fallen)
            at = {.1f, .3f};
        float sway = r.range(-.18f, .18f);
        float hand = r.chance(.5f) ? 1.f : -1.f;
        float twist = hand * r.range(.1f, .8f) * smoothstep(.1f, .7f, age);
        Spine s = arch(len, at.rise, at.droop, sway, twist, floor);
        Vec4 body{.07f, .099f, .053f, .47f};
        float fresh = 1 - smoothstep(.02f, .2f, age), tired = smoothstep(.72f, 1, age);
        body = body * (1 - .6f * fresh) + Vec4{.1f, .142f, .066f, .51f} * (.6f * fresh);
        body = body * (1 - .5f * tired) + Vec4{.128f, .13f, .058f, .46f} * (.5f * tired);
        Vec4 tan{.28f, .2f, .118f, .44f}, straw{.31f, .235f, .14f, .46f};
        stalk(axis, s, 34, 8,
              [&](float t) {
                  float clasp = std::exp(-t * 20);
                  return Vec2{.006f + .022f * std::pow(1 - t, 1.3f) + .045f * clasp,
                              .005f + .018f * std::pow(1 - t, 1.2f) + .014f * clasp};
              },
              [&](float t, Vec3 v) {
                  if (withered)
                      return Vec4{.23f, .165f, .098f, .4f};
                  float base = std::exp(-t * 14), tip = smoothstep(.1f, .8f, t);
                  Vec4 c = Vec4{.165f, .175f, .068f, .49f} * (1 - tip) + body * tip;
                  return c * (1 - base) + Vec4{.25f, .18f, .085f, .44f} * base;
              });
        // The lowest pinnae are reduced to rigid spines.
        constexpr int pairs = 104, spines = 13;
        for (int side = -1; side <= 1; side += 2)
            for (int i = 0; i < pairs; ++i) {
                Rng b(key.child(side < 0 ? "left" : "right", i));
                bool spine = i < spines;
                float place = b.uniform();
                float u = spine ? 0 : (i - spines + .7f * place) / (pairs - spines);
                float t = spine ? .055f + .115f * (i + place) / spines : .17f + .83f * u;
                auto f = s.at(t);
                float open = spine ? b.range(.5f, 1.1f) : lerpf(1.02f, .36f, std::pow(u, 1.1f)) + b.range(-.1f, .1f);
                open = std::min(open, .1f + 6 * age);
                // Pinnae emerge in groups of three set at different angles.
                float lift = float(i % 3 - 1) * .34f + .2f + b.range(-.13f, .13f);
                if (fallen)
                    lift = .08f;
                float size = (.62f + .38f * smoothstep(0, .2f, u)) * std::pow(1 - .82f * std::pow(u, 2.6f), .8f);
                Vec3 away = f.side * (float(side) * std::cos(lift)) + f.face * std::sin(lift);
                Blade l;
                l.foot = f.p + f.side * (side * .006f) + f.face * .003f;
                l.dir = f.d * std::cos(open) + away * std::sin(open);
                l.face = f.face * std::cos(lift) - f.side * (float(side) * std::sin(lift));
                l.len = spine ? .05f + .13f * float(i) / spines : .47f * size * b.range(.88f, 1.12f);
                l.width = spine ? .0042f : .0145f * (.6f + .4f * size) * b.range(.88f, 1.1f);
                l.fold = b.range(.4f, .75f); // Induplicate: each pinna is a gutter with the midrib below.
                l.sag = spine ? 0 : b.range(.05f, .34f) * (.4f + age);
                l.roll = spine ? 0 : b.range(-.3f, .3f);
                l.floor = floor;
                l.jitter = b.range(-.6f, .5f);
                l.segments = spine ? 2 : 4;
                float shade = b.range(.87f, 1.13f);
                l.base = (spine ? Vec4{.2f, .19f, .09f, .46f} : body) * shade;
                l.tip = straw * b.range(.7f, 1.05f);
                l.withered = 1.08f - .1f * tired - .16f * b.uniform() * (1 - env.moisture);
                if (withered) {
                    l.base = tan * shade;
                    l.sag = spine ? 0 : b.range(.3f, .9f);
                    l.roll = b.range(-1.5f, 1.5f);
                }
                if (!spine && b.chance(.015f + .06f * env.weathering * age + .34f * env.wind_damage)) {
                    l.len *= b.range(.3f, .8f);
                    l.withered = .8f;
                }
                blade(blades, l);
            }
        p.meshes.push_back(std::move(axis));
        p.meshes.push_back(std::move(blades));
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
            live_id[k] = prototype(frond(seed.child("frond", k), (k + .5f) / frond_ages, false));
        uint32_t withered = prototype(frond(seed.child("withered"), 1, true));
        Rng habit(seed.child("crown"));
        int count = 58 + habit.range_int(0, 6);
        float vigor = clampf(.72f + .02f * height, .74f, 1.08f);
        for (int i = 0; i < count; ++i) {
            Rng r(seed.child("insertion", i));
            float age = (i + .15f) / count;
            if (r.chance(.75f * env.wind_damage * age) || r.chance(.85f * env.burn_severity * age))
                continue;
            int k = std::min(int(age * frond_ages), frond_ages - 1);
            float yaw = phase + 1 + i * golden + r.range(-.12f, .12f);
            float tilt = pose(age).rise - pose((k + .5f) / frond_ages).rise + r.range(-.09f, .09f);
            float size = vigor * r.range(.92f, 1.07f);
            float light = r.range(.86f, 1.13f);
            float warm = r.range(.93f, 1.12f);
            Vec3 p = axis(height + .32f - .78f * std::pow(age, .8f)) + radial(yaw) * (girth * .95f * smoothstep(0, .3f, age));
            place(live_id[k], p, yaw, tilt, size, Vec3{warm, 1, .98f} * light);
        }
        int skirt = int(1.5f + 5 * env.weathering);
        for (int i = 0; i < skirt; ++i) {
            Rng r(seed.child("hanging", i));
            float yaw = phase + 2 + i * golden + r.range(-.3f, .3f);
            float tilt = r.range(-.2f, .2f);
            float light = r.range(.75f, 1.08f);
            place(withered, axis(height - .55f) + radial(yaw) * girth, yaw, tilt, vigor * .84f, Vec3(light));
        }
    }

    Vec3 ripeness(float x) const {
        Vec3 khalal{.4f, .235f, .028f}, amber{.34f, .118f, .014f}, tamr{.095f, .032f, .012f}, green{.17f, .19f, .035f};
        if (x < .33f)
            return lerp(green, khalal, x * 3);
        return x < .66f ? lerp(khalal, amber, x * 3 - 1) : lerp(amber, tamr, x * 3 - 2);
    }

    Prototype strand(Seed key, bool dropped = false) {
        Prototype p;
        p.name = "Fruiting strand";
        Mesh wire = sheet("Strand", stem, stalks), dates = sheet("Dates", sweet, fruit);
        wire.double_sided = dates.double_sided = false;
        Rng r(key);
        float len = r.range(.5f, .68f);
        float rise = r.range(-.15f, .25f);
        float sway = r.range(-.4f, .4f);
        Spine s = arch(len, dropped ? .06f : rise, dropped ? .4f : 1.65f, sway * (dropped ? 4 : 1), 0,
                       dropped ? .012f : -1e9f);
        stalk(wire, s, 14, 5, [](float t) { return Vec2(.0034f - .0016f * t); },
              [](float, Vec3) { return Vec4{.4f, .235f, .05f, .52f}; });
        constexpr int count = 23;
        for (int i = 0; i < count; ++i) {
            Rng b(key.child("date", i));
            float t = .27f + .71f * (i + .4f * b.uniform()) / count;
            auto f = s.at(t);
            Vec3 v = radial(i * golden);
            float splay = b.range(.5f, 1.15f);
            Vec3 d = normalize(f.d * .55f + (f.side * v.x + f.face * v.y) * splay - up * .4f);
            if (dropped)
                d = normalize(d * Vec3{1, 1, .04f});
            float size = b.range(.86f, 1.12f);
            float tone = saturate(ripe + b.range(-.17f, .17f));
            Vec3 c = ripeness(tone) * b.range(.85f, 1.15f);
            Basis frame = Basis::from_normal(d);
            uint32_t base = uint32_t(dates.positions.size());
            constexpr int sides = 8, rings = 6;
            float wrinkle = .09f * smoothstep(.6f, 1, tone);
            for (int j = 0; j <= rings; ++j)
                for (int k = 0; k < sides; ++k) {
                    float a = kPi * j / rings;
                    Vec3 w = radial(kTwoPi * k / sides) * std::sin(a);
                    float girdle = .0112f * (1 + wrinkle * (k % 2 ? 1 : -1)) * size;
                    Vec3 q = frame.to_world({w.x * girdle, w.y * girdle, (.019f - .019f * std::cos(a)) * size});
                    Vec3 n = frame.to_world(normalize(Vec3{w.x, w.y, -.6f * std::cos(a)}));
                    Vec3 skin = j == 0 ? Vec3{.36f, .24f, .07f} : c;
                    vertex(dates, f.p + d * .002f + q, n, {float(k) / sides, float(j) / rings}, {skin, .44f},
                           b.range(-.3f, .3f), .9f);
                }
            for (int j = 0; j < rings; ++j)
                for (int k = 0; k < sides; ++k) {
                    uint32_t a = base + j * sides + k, c1 = base + j * sides + (k + 1) % sides;
                    quad(dates, a, c1, c1 + sides, a + sides);
                }
        }
        p.meshes.push_back(std::move(wire));
        p.meshes.push_back(std::move(dates));
        return p;
    }

    // Peduncles arch out between the lower fronds until the crop bends them down.
    void harvest() {
        std::array<uint32_t, strand_kinds> id{};
        for (int k = 0; k < strand_kinds; ++k)
            id[k] = prototype(strand(seed.child("strand", k)));
        Mesh necks = sheet("Peduncles", stem, stalks);
        necks.double_sided = false;
        constexpr int bunches = 11;
        for (int i = 0; i < bunches; ++i) {
            Seed key = seed.child("bunch", i);
            Rng r(key);
            float yaw = phase + .3f + i * golden + r.range(-.15f, .15f);
            float len = r.range(1.15f, 1.5f);
            float rise = r.range(.1f, .5f);
            Spine s = arch(len, rise, 1.75f, r.range(-.15f, .15f), 0);
            Mat4 xf = Mat4::translation(axis(height - .34f) + radial(yaw) * (girth * 1.02f)) * Mat4::rotation_z(yaw);
            for (auto& f : s.frames) {
                f.p = xf.transform_point(f.p);
                f.d = xf.transform_vector(f.d);
                f.side = xf.transform_vector(f.side);
                f.face = xf.transform_vector(f.face);
            }
            stalk(necks, s, 26, 8, [](float t) { return Vec2{.027f - .014f * t, .014f - .006f * t}; },
                  [&](float t, Vec3) {
                      return Vec4{.3f, .225f, .055f, .52f} * (1 - t) + Vec4{.4f, .215f, .035f, .53f} * t;
                  });
            for (int j = 0; j < 46; ++j) {
                Rng b(key.child("strand", j));
                float t = .7f + .3f * (j + .5f) / 46;
                float spin = yaw + j * golden + b.range(-.3f, .3f);
                float tilt = b.range(-.75f, .1f);
                float size = b.range(.85f, 1.12f);
                float light = b.range(.8f, 1.15f);
                Vec3 p = s.at(t).p;
                place(id[j % strand_kinds], p, spin, tilt, size, Vec3(light));
            }
        }
        out.meshes.push_back(std::move(necks));
        uint32_t windfall = prototype(strand(seed.child("windfall"), true));
        for (int i = 0; i < 9; ++i) {
            Rng r(seed.child("dropped", i));
            float a = r.uniform() * kTwoPi;
            float d = r.range(.5f, 1.35f);
            float roll = r.uniform() * kTwoPi;
            float light = r.range(.45f, .85f);
            place(windfall, ground(radial(a) * d), roll, 0, 1, Vec3(light));
        }
    }

    void basin() {
        Mesh m;
        m.name = "Irrigation basin";
        m.default_material = loam;
        m.default_part = soil;
        constexpr int sides = 144, rings = 84;
        for (int j = 0; j <= rings; ++j)
            for (int i = 0; i <= sides; ++i) {
                float d = .05f + 3.6f * j / rings;
                Vec3 v = radial(kTwoPi * (i % sides) / sides) * d;
                v.z = grade(v.x, v.y);
                float tone = fbm(v * 2.3f, 4), grit = gradient_noise(v * 27);
                float wet = saturate((1 - smoothstep(1.05f, 1.6f, d + .5f * tone)) * (.35f + .9f * env.moisture));
                Vec3 c = Vec3{.097f, .067f, .041f} * (1 + .3f * tone + .22f * grit);
                c = lerp(c, {.043f, .029f, .018f}, .8f * wet);
                vertex(m, v, up, {v.x, v.y}, {c, c.x * 1.55f}, .6f * tone, saturate(.9f + .3f * grit), .5f);
            }
        for (int j = 0; j < rings; ++j)
            for (int i = 0; i < sides; ++i) {
                uint32_t a = j * (sides + 1) + i;
                quad(m, a, a + 1, a + sides + 2, a + sides + 1);
            }
        geom_ops::compute_normals(m);
        out.meshes.push_back(std::move(m));

        uint32_t cut = prototype(frond(seed.child("cut"), .9f, true, .012f));
        for (int i = 0; i < 4; ++i) {
            Rng r(seed.child("prunings", i));
            float a = phase + 2.4f + .2f * i + r.range(-.12f, .12f);
            float yaw = a + 1.7f + r.range(-.25f, .25f);
            float size = r.range(.72f, .86f);
            float light = r.range(.8f, 1.1f);
            Vec3 p = ground(radial(a) * 2.45f) + up * (.03f + .035f * i);
            p -= radial(yaw) * 1.3f;
            place(cut, p, yaw, 0, size, Vec3(light));
        }
        Prototype p;
        p.name = "Leaflet trash";
        auto shreds = strands("Broken pinnae", dry, litter);
        for (int i = 0; i < 46; ++i) {
            Rng r(seed.child("shred", i));
            Vec2 xy = r.disk() * (.14f + .24f * float(i % 3));
            float a = r.uniform() * kTwoPi;
            float len = r.range(.03f, .15f);
            float lift = r.range(.002f, .016f);
            float w = r.range(.0012f, .0055f);
            float tint = r.range(-.9f, .6f);
            Vec3 q{xy.x, xy.y, .004f}, d = radial(a) * len;
            shreds.add_strand({q - d, q + up * lift, q + d}, {w * .6f, w, w * .2f}, tint);
        }
        p.curves.push_back(std::move(shreds));
        uint32_t id = prototype(std::move(p));
        for (int i = 0; i < 170; ++i) {
            Rng r(seed.child("trash", i));
            float a = r.uniform() * kTwoPi;
            float d = .35f + 2.6f * std::pow(r.uniform(), 1.3f);
            float light = r.range(.4f, 1.05f);
            float roll = r.uniform() * kTwoPi;
            float size = r.range(.6f, 1.1f);
            place(id, ground(radial(a) * d), roll, 0, size, Vec3(light));
        }
        auto blades = strands("Bermuda grass", mat_id(B::LiveGrass), weeds);
        auto straw = strands("Dead culms", mat_id(B::DryGrass), weeds);
        int tufts = int(60 + 130 * env.moisture);
        for (int i = 0; i < tufts; ++i) {
            Seed key = seed.child("tuft", i);
            Rng r(key);
            float a = r.uniform() * kTwoPi;
            float d = r.range(1.45f, 2.7f);
            float size = r.range(.07f, .24f);
            Vec3 base = ground(radial(a) * d);
            int count = r.range_int(18, 46);
            for (int j = 0; j < count; ++j) {
                Rng b(key.child("blade", j));
                Vec2 disk = b.disk();
                float tall = size * b.range(.5f, 1.2f);
                float tint = b.range(-.9f, .6f);
                Vec3 dir{disk.x, disk.y, 0};
                Vec3 q = base + dir * (.35f * size) - up * .012f;
                (b.chance(.3f) ? straw : blades)
                    .add_strand({q, q + dir * (.25f * tall) + up * (.6f * tall), q + dir * tall + up * (.85f * tall)},
                                {.0016f, .0013f, .0002f}, tint);
            }
        }
        out.curves.push_back(std::move(blades));
        out.curves.push_back(std::move(straw));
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
        boots();
        crown();
        harvest();
        basin();
        finish();
        out.estimated_mass_kg = 850. * kPi * girth * girth * height * 1.35 + 60 * 3. + 11 * 8.;
        out.bounds = geom_ops::compute_asset_bounds(out);
    }
};

bool generate(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out = {};
    out.asset_name = "date_palm";
    out.category = "vegetation.tree";
    Date(out, seed, params, env).grow();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("date_palm", "vegetation.tree",
                    "Date palm (Phoenix dactylifera) with diamond frond boots and ripening bunches", generate)
