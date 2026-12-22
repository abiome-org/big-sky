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

struct Royal {
    AssetGeometry& out;
    Seed seed;
    const EnvState& env;
    PartId trunk = out.register_part("Cement-grey column", "tree.trunk");
    PartId root = out.register_part("Root plate", "tree.root");
    PartId shaft = out.register_part("Crownshaft", "tree.crownshaft");
    PartId rachis = out.register_part("Petioles", "tree.branch");
    PartId lamina = out.register_part("Leaflets", "tree.foliage");
    PartId dead = out.register_part("Shed fronds", "tree.deadwood");
    PartId bloom = out.register_part("Panicles", "tree.flower");
    PartId fruit = out.register_part("Drupes", "tree.fruit");
    PartId mulch = out.register_part("Planting bed", "ground.litter");
    PartId turf = out.register_part("Mown turf", "ground.grass");
    MaterialId bark, leaf, dry, stem, sheath, drupe, bed, cord, grass, hay;
    std::array<uint32_t, frond_ages> live_id{};
    float height, girth, collar, phase;
    Vec3 lean;

    Royal(AssetGeometry& out, Seed seed, const AssetParams& params, const EnvState& env)
        : out(out), seed(seed), env(env) {
        Rng r(seed.child("habit"));
        float natural = r.range(16.8f, 19.6f) * (.61f + .6f * env.age);
        float stout = r.range(.235f, .265f);
        phase = r.uniform() * kTwoPi;
        height = clampf(params.get_float("height", natural), 6, 30);
        girth = .5f * clampf(params.get_float("dbh", 2 * stout), .25f, .8f);
        lean = radial(phase + 2) * (height * (.006f + .07f * env.wind_damage));
        collar = height - (1.45f + .025f * height);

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
        auto m = material(B::LimeMortar, "Royal palm cortex", {.33f, .315f, .285f}, .4f, .86f, .16f, 90);
        m.density_kg_m3 = 700;
        m.combustibility = .3f;
        m.weathering_tint = {.17f, .165f, .14f};
        bark = add(m);
        m = material(B::LiveGrass, "Roystonea leaflet", {.043f, .094f, .017f}, .5f, .4f, .04f, 160);
        m.transmittance = Spectrum12::from_rgb_and_nir({.05f, .108f, .009f}, .4f);
        m.coat_weight = .27f;
        m.weathering_tint = {.075f, .075f, .032f};
        leaf = add(m);
        m = material(B::DryGrass, "Shed frond", {.22f, .14f, .072f}, .4f, .8f, .1f, 190);
        m.transmittance = Spectrum12::from_rgb_and_nir({.09f, .046f, .015f}, .2f);
        m.weathering_tint = {.12f, .085f, .052f};
        dry = add(m);
        m = material(B::DefaultNeutral, "Petiole", {.11f, .17f, .035f}, .48f, .4f, .05f, 60);
        m.micro_detail = MicroDetailType::WoodGrain;
        m.coat_weight = .24f;
        m.coat_roughness = .28f;
        stem = add(m);
        m = material(B::DefaultNeutral, "Crownshaft sheath", {.062f, .138f, .02f}, .52f, .34f, .035f, 34);
        m.micro_detail = MicroDetailType::FoliageNeedle;
        m.coat_weight = .42f;
        m.coat_roughness = .19f;
        m.weathering_tint = {.075f, .115f, .03f};
        m.subsurface = .4f;
        sheath = add(m);
        m = material(B::DefaultNeutral, "Violet drupe", {.045f, .014f, .03f}, .3f, .4f, .02f, 200);
        m.coat_weight = .3f;
        drupe = add(m);
        bed = add(material(B::PineDuffLitter, "Shredded bark mulch", {.105f, .06f, .034f}, .2f, .94f, .5f, 62));
        cord = add(material(B::WeatheredTimber, "Cord root", {.13f, .1f, .075f}, .27f, .92f, .3f, 130));
        m = out.custom_materials.get(mat_id(B::LiveGrass));
        m.name = "Mown turf blade";
        m.reflectance = Spectrum12::from_rgb_and_nir({.069f, .098f, .04f}, .46f);
        grass = add(m);
        hay = mat_id(B::DryGrass);

        auto& h = out.terrain_hint;
        h.preferred_target_z = height;
        h.preferred_camera_dist = height * 1.5f;
        h.slope_deg = 1;
        h.relief_amplitude = 0; // Turf blades are seated on the slope plane shared with the renderer.
        h.ground_material = mat_id(B::MossLichen);
        h.accent_material = mat_id(B::MossLichen);
        h.scatter_grass = false;
    }

    uint32_t prototype(Prototype p) {
        uint32_t id = out.add_prototype(std::move(p));
        out.instances.push_back({id, {}, {}});
        return id;
    }
    Vec3 ground(Vec3 p) const {
        p.z = geom_ops::sample_terrain_height(p.x, p.y, out.terrain_hint, out.cutouts, seed.child("ground"));
        return p;
    }
    Vec3 axis(float z) const {
        float t = z / height;
        return up * z + lean * (t * std::abs(t)) + cross(up, lean) * (.32f * std::sin(5 * t) * std::max(0.f, t));
    }

    // Growth keeps a wide foot, a waist, and the bulge laid down in good years.
    float column(float z) const {
        float t = saturate(z / collar);
        return girth * (.93f + .25f * std::exp(-sq((t - .53f) / .21f)) - .2f * smoothstep(.72f, 1, t) +
                        .42f * std::exp(-std::max(0.f, z) / .32f));
    }

    void bole() {
        std::vector<float> scar{-.7f};
        for (int i = 0; scar.back() < height; ++i) {
            Rng r(seed.child("node", i));
            float t = saturate(scar.back() / collar);
            scar.push_back(scar.back() + lerpf(.31f, .085f, std::sqrt(t)) * r.range(.75f, 1.25f));
        }
        auto shade = [&](float z, Vec3 v) {
            float t = saturate(z / collar);
            float zz = z + .009f * gradient_noise(v * 1.7f + up * (z * 2));
            auto it = std::upper_bound(scar.begin(), scar.end(), zz);
            size_t k = size_t(std::clamp<ptrdiff_t>(it - scar.begin(), 1, ptrdiff_t(scar.size()) - 1));
            float edge = std::min(zz - scar[k - 1], scar[k] - zz);
            float fresh = smoothstep(.45f, 1, t);
            float ring = std::exp(-sq(edge / .0095f)) * (.35f + .65f * fresh);
            float plate = value_noise(Vec3(float(k) * 2.3f)) - .5f;
            float crack = smoothstep(.27f, .5f, gradient_noise({v.x * 5, v.y * 5, z * .8f + 4})) * (1 - .8f * fresh);
            float pore = gradient_noise(v * 11 + up * (z * 24));
            float boss = std::exp(-std::max(0.f, z) / .3f);
            Rind s;
            s.radius = column(z) * (1 + .012f * gradient_noise(v + up * (z * .5f))) + .004f * ring - .0045f * crack +
                       .0012f * pore + .02f * boss * gradient_noise(v * 4 + up * (z * 4));
            // Crustose lichens cover the column in pale and charcoal thalli.
            float pale = smoothstep(.04f, .3f, fbm(v * 1.5f + up * (z * 1.1f) + Vec3(3), 4));
            float soot = smoothstep(.1f, .38f, fbm(v * 1.2f + up * (z * .42f) + Vec3(29), 5));
            s.color = Vec3{.335f, .318f, .286f} * (1 + .16f * plate + .14f * pore);
            s.color = lerp(s.color, {.47f, .47f, .43f}, .5f * pale);
            s.color = lerp(s.color, {.155f, .152f, .135f}, soot * (.3f + .55f * env.weathering));
            s.color = lerp(s.color, {.2f, .172f, .135f}, .55f * ring + .5f * crack);
            s.color = lerp(s.color, {.19f, .16f, .12f}, .75f * boss);
            float algae = smoothstep(.2f, .5f, env.moisture * .75f - .24f * v.y + .5f * fbm(v + up * (z * .6f), 3));
            s.color = lerp(s.color, {.095f, .115f, .06f}, .6f * algae);
            s.color = lerp(s.color, {.2f, .22f, .11f}, .5f * smoothstep(.93f, 1, t));
            float char_line = height * .55f * env.burn_severity * (1 + .7f * gradient_noise(v * 2 + up));
            s.color = lerp(s.color, {.021f, .018f, .015f}, env.burn_severity * smoothstep(char_line, char_line * .4f, z));
            s.nir = s.color.x * 1.2f + .04f;
            s.ao = 1 - .5f * crack - .15f * ring;
            s.jitter = .4f * pore;
            s.curvature = .4f * ring - .4f * crack;
            s.drip = .5f * soot;
            return s;
        };
        int rings = int((collar + .6f) / .017f);
        out.meshes.push_back(lathe("Column", bark, trunk, -.6f, collar + .02f, rings, 72, [&](float z) { return axis(z); },
                                   shade));

        // Sheaths wrap completely round; the overlapping margin of the oldest
        // one shows as an oblique seam and a swollen, waxy-white foot.
        auto wrap = [&](float z, Vec3 v) {
            float t = saturate((z - collar) / (height - collar));
            float a = std::atan2(v.y, v.x) - phase - 1.1f * t;
            float seam = std::exp(-sq((a - kTwoPi * std::round(a / kTwoPi)) / .055f));
            float stria = gradient_noise({v.x * 21, v.y * 21, z * .55f});
            float vein = gradient_noise({v.x * 7, v.y * 7, z * .3f + 8});
            Rind s;
            s.radius = girth * (.8f + .26f * std::exp(-sq((t - .16f) / .2f)) - .37f * smoothstep(.25f, 1, t)) *
                           smoothstep(-.12f, .018f, t) + .0045f * seam + .0016f * stria;
            Vec3 green = lerp({.058f, .15f, .015f}, {.09f, .185f, .024f}, saturate(.5f + vein));
            green = lerp(green, {.03f, .082f, .014f}, .32f * smoothstep(.3f, .95f, t));
            green = green * (1 + .22f * stria);
            float wax = (1 - smoothstep(.0f, .3f, t)) * (.35f + .5f * value_noise(v * 3 + up * (z * 8)));
            green = lerp(green, {.21f, .27f, .16f}, .5f * wax);
            green = lerp(green, {.12f, .092f, .035f}, .75f * seam + .8f * (1 - smoothstep(.004f, .022f, t)));
            float scuff = smoothstep(.28f, .5f, fbm(v * 2 + up * (z * 3.4f) + Vec3(11), 4));
            s.color = lerp(green, {.115f, .085f, .035f}, scuff * (.2f + .7f * env.weathering));
            s.nir = .5f - .14f * scuff;
            s.jitter = stria * .5f;
            s.ao = 1 - .4f * (1 - smoothstep(0, .03f, t));
            return s;
        };
        out.meshes.push_back(lathe("Crownshaft", sheath, shaft, collar - .015f, height + .06f, 130, 72,
                                   [&](float z) { return axis(z); }, wrap));

        auto cords = strands("Exposed root mat", cord, root, Type::RoundBSpline);
        for (int i = 0; i < 460; ++i) {
            Rng r(seed.child("cord root", i));
            float a = i * golden + r.range(-.2f, .2f);
            float z = .2f * sq(r.uniform()) + .015f;
            float spread = r.range(.04f, .22f);
            float swing = r.range(-.4f, .4f);
            float w = r.range(.004f, .0085f);
            float tint = r.range(-.8f, .3f);
            Vec3 v = radial(a);
            Vec3 foot = axis(z) + v * (column(z) * .98f);
            Vec3 end = ground(foot + radial(a + swing) * spread) - up * .05f;
            Vec3 mid = lerp(foot, end, .45f) + v * .03f;
            cords.add_strand({foot - v * .03f, mid, lerp(mid, end, .7f), end}, {w, w, w * .9f, w * .7f}, tint);
        }
        out.curves.push_back(std::move(cords));
    }

    struct Pose {
        float rise, droop;
    };
    // Royal fronds are shed clean before they can hang below the shaft.
    Pose pose(float age) const {
        return {lerpf(1.5f, .1f, std::pow(age, .82f)),
                lerpf(.2f, 1.36f, smoothstep(0, .4f, age)) + .35f * env.snow_load};
    }

    Prototype frond(Seed key, float age, bool shed) {
        Prototype p;
        p.name = shed ? "Shed frond" : "Plumose frond";
        Mesh blades = sheet("Leaflets", shed ? dry : leaf, shed ? dead : lamina);
        Mesh axis = sheet("Rachis", shed ? dry : stem, shed ? dead : rachis);
        axis.double_sided = shed;
        Rng r(key);
        float floor = shed ? .012f : -1e9f;
        float len = r.range(4.f, 4.7f) * lerpf(.6f, 1, smoothstep(0, .13f, age));
        Pose at = shed ? Pose{.1f, .34f} : pose(age);
        float sway = r.range(-.2f, .2f);
        float twist = r.range(-.45f, .45f) * smoothstep(.1f, .6f, age);
        Spine s = arch(len, at.rise, at.droop, sway, twist, floor);
        Vec4 body{.042f, .092f, .016f, .5f};
        float fresh = 1 - smoothstep(.02f, .2f, age), tired = smoothstep(.8f, 1, age);
        body = body * (1 - fresh) + Vec4{.085f, .148f, .026f, .54f} * fresh;
        body = body * (1 - .5f * tired) + Vec4{.1f, .118f, .022f, .49f} * (.5f * tired);
        Vec4 tan{.235f, .15f, .08f, .41f}, straw{.29f, .21f, .105f, .45f};
        stalk(axis, s, 36, 10,
              [&](float t) {
                  float clasp = std::exp(-t * 22);
                  return Vec2{.007f + .026f * std::pow(1 - t, 1.3f) + (shed ? .15f : .045f) * clasp,
                              .006f + .024f * std::pow(1 - t, 1.2f) + .018f * clasp};
              },
              [&](float t, Vec3 v) {
                  if (shed)
                      return Vec4{.2f, .135f, .075f, .38f} * (.85f + .2f * v.y);
                  float tip = smoothstep(0, .7f, t);
                  return Vec4{.088f, .15f, .028f, .5f} * (1 - tip) + body * tip;
              });
        constexpr int pairs = 128;
        constexpr float petiole = .1f;
        // Successive leaflets leave the rachis in different planes, so the frond
        // is a bottlebrush rather than a comb.
        constexpr float ranks[] = {.72f, .06f, -.46f, .38f, -.14f};
        for (int side = -1; side <= 1; side += 2)
            for (int i = 0; i < pairs; ++i) {
                Rng b(key.child(side < 0 ? "left" : "right", i));
                float place = b.uniform();
                float u = (i + .7f * place) / pairs;
                auto f = s.at(petiole + (1 - petiole) * u);
                float open = lerpf(1.3f, .42f, std::pow(u, 1.2f)) + b.range(-.12f, .12f);
                open = std::min(open, .1f + 7 * age);
                float lift = ranks[(i + (side > 0 ? 2 : 0)) % 5] + b.range(-.17f, .17f);
                if (shed)
                    lift = .1f;
                float size = (.6f + .4f * smoothstep(0, .17f, u)) * std::pow(1 - .9f * std::pow(u, 2.5f), .8f);
                Vec3 away = f.side * (float(side) * std::cos(lift)) + f.face * std::sin(lift);
                Blade l;
                l.foot = f.p + f.side * (side * .007f) + f.face * .004f;
                l.dir = f.d * std::cos(open) + away * std::sin(open);
                l.face = f.face * std::cos(lift) - f.side * (float(side) * std::sin(lift));
                l.len = .84f * size * b.range(.88f, 1.1f);
                l.width = .0225f * (.55f + .45f * size) * b.range(.86f, 1.12f);
                l.fold = -b.range(.3f, .6f);
                l.sag = b.range(.7f, 1.35f) * (.75f + 1.05f * smoothstep(.03f, .4f, age));
                l.roll = b.range(-.7f, .7f);
                l.floor = floor;
                l.jitter = b.range(-.6f, .55f);
                l.segments = 6;
                float shade = b.range(.86f, 1.14f);
                l.base = (shed ? tan : body) * shade;
                l.tip = straw * b.range(.7f, 1.05f);
                l.withered = 1.07f - .08f * tired - .13f * b.uniform() * (1 - env.moisture);
                if (shed) {
                    l.width *= .75f;
                    l.fold *= 1.8f;
                    l.roll *= 3;
                }
                if (b.chance(.015f + .06f * env.weathering * age + .34f * env.wind_damage)) {
                    l.len *= b.range(.3f, .85f);
                    l.withered = .82f;
                }
                blade(blades, l);
            }
        p.meshes.push_back(std::move(axis));
        p.meshes.push_back(std::move(blades));
        return p;
    }

    void crown() {
        for (int k = 0; k < frond_ages; ++k)
            live_id[k] = prototype(frond(seed.child("frond", k), (k + .5f) / frond_ages, false));
        Rng habit(seed.child("crown"));
        int count = 18 + habit.range_int(0, 2);
        float vigor = clampf(.7f + .018f * height, .75f, 1.1f);
        for (int i = 0; i < count; ++i) {
            Rng r(seed.child("insertion", i));
            float age = (i + .1f) / count;
            if (r.chance(.7f * env.wind_damage * age) || r.chance(.8f * env.burn_severity * age))
                continue;
            int k = std::min(int(age * frond_ages), frond_ages - 1);
            float yaw = phase + i * golden + r.range(-.17f, .17f);
            float tilt = pose(age).rise - pose((k + .5f) / frond_ages).rise + r.range(-.08f, .08f);
            float size = vigor * r.range(.93f, 1.06f);
            Vec3 p = axis(height + .05f - .3f * age) + radial(yaw) * (.055f * smoothstep(0, .3f, age));
            InstanceState st;
            st.instance_id = uint32_t(i + 1);
            float light = r.range(.87f, 1.12f);
            float warm = r.range(.88f, 1.12f);
            st.tint_scale = Vec3{warm, 1, .97f} * light;
            out.instances[live_id[k]].add(
                Mat4::translation(p) * Mat4::rotation_z(yaw) * Mat4::rotation_y(-tilt) * Mat4::scale(size), st);
        }
    }

    Mat4 below_shaft(float yaw) const {
        return Mat4::translation(axis(collar - .03f) + radial(yaw) * (column(collar) * .93f)) * Mat4::rotation_z(yaw);
    }

    // Panicles break out under the crownshaft where the last frond fell.
    void flowering() {
        Prototype bead;
        bead.name = "Drupe";
        bead.meshes.push_back(sheet("Drupe", drupe, fruit));
        auto& ball = bead.meshes[0];
        ball.double_sided = false;
        stalk(ball, arch(.013f, kHalfPi, 0, 0, 0), 5, 7,
              [](float t) {
                  float w = .0002f + .0056f * std::sqrt(std::max(0.f, 4 * t * (1 - t)));
                  return Vec2{w, w};
              },
              [](float, Vec3) { return Vec4{.05f, .015f, .03f, .3f}; });
        uint32_t bead_id = prototype(std::move(bead));
        Mesh stalks = sheet("Panicle axes", stem, bloom);
        stalks.double_sided = false;
        auto sprays = strands("Rachillae", stem, bloom, Type::RoundBSpline);
        float spring = 1 - smoothstep(.12f, .4f, std::abs(env.season - .4f));
        for (int i = 0; i < 3; ++i) {
            Seed key = seed.child("panicle", i);
            Rng r(key);
            float yaw = phase + 1.9f + i * 2.2f + r.range(-.2f, .2f);
            bool ripe = i > 0;
            Spine s = arch(r.range(.75f, .95f), i ? .15f : .55f, 1.35f, 0, 0);
            Mat4 xf = below_shaft(yaw);
            for (auto& f : s.frames) {
                f.p = xf.transform_point(f.p);
                f.d = xf.transform_vector(f.d);
                f.side = xf.transform_vector(f.side);
                f.face = xf.transform_vector(f.face);
            }
            Vec4 tone = ripe ? Vec4{.2f, .19f, .07f, .47f} : Vec4{.4f, .38f, .22f, .58f};
            stalk(stalks, s, 16, 8, [](float t) { return Vec2{.03f - .023f * t, .022f - .016f * t}; },
                  [&](float, Vec3) { return tone; });
            for (int j = 0; j < 44; ++j) {
                Rng b(key.child("bough", j));
                float t = .22f + .77f * (j + b.uniform()) / 44;
                auto f = s.at(t);
                float bearing = j * golden;
                Vec3 dir = normalize(f.d * .75f + f.side * std::cos(bearing) + f.face * std::sin(bearing));
                float len = lerpf(.5f, .2f, t) * b.range(.8f, 1.2f);
                Vec3 knee = f.p + dir * (len * .5f), tip = f.p + dir * len - up * (len * .45f);
                sprays.add_strand({f.p, knee, tip}, {.0042f, .003f, .0016f}, ripe ? .1f : .7f);
                for (int k = 0; k < 9; ++k) {
                    Vec3 stray = b.unit_sphere();
                    float along = .3f + .7f * k / 8;
                    Vec3 q = lerp(lerp(f.p, knee, along), lerp(knee, tip, along), along);
                    float reach = b.range(.08f, .2f);
                    Vec3 end = q + normalize(dir * .5f + stray * .8f - up * .35f) * reach - up * (.35f * reach);
                    Vec3 mid = lerp(q, end, .5f) + up * (.12f * reach);
                    sprays.add_strand({q, mid, end}, {.0018f, .0015f, .001f}, ripe ? .2f : .9f * spring);
                    if (ripe)
                        for (int n = 0; n < 2; ++n) {
                            float u = b.range(.3f, 1);
                            float size = b.range(.8f, 1.2f);
                            float roll = b.uniform() * kTwoPi;
                            out.instances[bead_id].add(orient(lerp(q, end, u) + stray * .005f, stray, roll, size));
                        }
                }
            }
        }
        // The next spathe stands erect against the shaft like a green club.
        Rng r(seed.child("spathe"));
        float yaw = phase + .5f + r.range(-.2f, .2f);
        Spine s = arch(1.05f, 1.02f, -.42f, 0, 0);
        Mat4 xf = below_shaft(yaw);
        for (auto& f : s.frames) {
            f.p = xf.transform_point(f.p);
            f.d = xf.transform_vector(f.d);
            f.side = xf.transform_vector(f.side);
            f.face = xf.transform_vector(f.face);
        }
        stalk(stalks, s, 26, 14,
              [](float t) {
                  float w = .022f + .042f * std::sin(kPi * std::pow(t, .8f)) * (1 - .35f * t);
                  return Vec2{w * (1 - .97f * smoothstep(.72f, 1, t)), w * .86f * (1 - .97f * smoothstep(.72f, 1, t))};
              },
              [](float t, Vec3 v) {
                  return Vec4{.075f, .14f, .024f, .5f} * (.9f + .1f * std::sin(9 * v.x)) +
                         Vec4{.05f, .02f, .01f, 0} * smoothstep(.8f, 1, t);
              });
        out.meshes.push_back(std::move(stalks));
        out.curves.push_back(std::move(sprays));
    }

    void bed_and_turf() {
        float rim = girth + .62f;
        Mesh m;
        m.name = "Mulch ring";
        m.default_material = bed;
        m.default_part = mulch;
        constexpr int sides = 128, rings = 26;
        auto edge = [&](Vec3 v) { return rim * (1 + .13f * gradient_noise(v * 2.1f + Vec3(5))); };
        for (int j = 0; j <= rings; ++j)
            for (int i = 0; i <= sides; ++i) {
                Vec3 v = radial(kTwoPi * (i % sides) / sides);
                float t = float(j) / rings;
                Vec3 p = ground(v * (edge(v) * t));
                float chips = gradient_noise(p * 21) + .5f * gradient_noise(p * 57);
                p.z += .058f * std::pow(1 - t * t, .6f) - .012f + .011f * chips;
                Vec3 c = Vec3{.1f, .058f, .033f} * (1 + .6f * chips) * (1 - .35f * env.moisture);
                vertex(m, p, up, {p.x, p.y}, {c, c.x * 1.7f}, chips, saturate(.8f + chips), .3f);
            }
        for (int j = 0; j < rings; ++j)
            for (int i = 0; i < sides; ++i) {
                uint32_t a = j * (sides + 1) + i;
                quad(m, a, a + 1, a + sides + 2, a + sides + 1);
            }
        geom_ops::compute_normals(m);
        out.meshes.push_back(std::move(m));

        auto chips = strands("Bark shreds", cord, mulch);
        for (int i = 0; i < 2600; ++i) {
            Rng r(seed.child("chip", i));
            float a = r.uniform() * kTwoPi;
            float d = rim * std::sqrt(r.range(.12f, 1.12f));
            float turn = r.uniform() * kTwoPi;
            float len = r.range(.008f, .034f);
            float tilt = r.range(-.2f, .5f);
            float w = r.range(.0015f, .006f);
            float tint = r.range(-1, .4f);
            Vec3 p = ground(radial(a) * d);
            p.z += .058f * std::pow(std::max(0.f, 1 - sq(d / rim)), .6f) - .004f;
            Vec3 q = p + radial(turn) * len + up * (len * tilt + .006f);
            chips.add_strand({p, q}, {w, w * .7f}, tint);
        }
        out.curves.push_back(std::move(chips));

        std::array<uint32_t, 5> sod{};
        for (int k = 0; k < int(sod.size()); ++k) {
            Prototype p;
            p.name = "Turf sod";
            auto green = strands("Turf blades", grass, turf), straw = strands("Thatch", hay, turf);
            for (int i = 0; i < 330; ++i) {
                Rng r(seed.child("sod", k).child("blade", i));
                Vec2 xy = r.disk() * .26f;
                float a = r.uniform() * kTwoPi;
                float len = r.range(.028f, .066f);
                float splay = r.range(.1f, 1.1f);
                float w = r.range(.0009f, .0019f);
                float tint = r.range(-.9f, .7f);
                Vec3 q{xy.x, xy.y, -.008f}, d = radial(a) * splay;
                bool brown = r.chance(.1f + .3f * (1 - env.moisture) * std::abs(env.season - .4f));
                (brown ? straw : green).add_strand({q, q + (d * .3f + up) * (len * .55f), q + (d + up * .8f) * len},
                                                   {w, w * .9f, w * .15f}, tint);
            }
            p.curves.push_back(std::move(green));
            p.curves.push_back(std::move(straw));
            sod[k] = prototype(std::move(p));
        }
        constexpr float lawn = 5.4f;
        for (int i = 0; i < 1900; ++i) {
            Rng r(seed.child("turf", i));
            float d = lawn * std::sqrt((i + .5f) / 1900.f);
            Vec3 v = radial(i * golden);
            float thin = smoothstep(.55f, 1, d / lawn) + .35f * gradient_noise(v * d * .9f);
            float skip = r.uniform();
            if (d < edge(v) + .2f || skip < .85f * thin)
                continue;
            float light = r.range(.95f, 1.45f);
            float warm = r.range(.9f, 1.2f);
            float roll = r.uniform() * kTwoPi;
            float size = r.range(.85f, 1.25f) * (1 - .55f * smoothstep(.5f, 1, d / lawn));
            InstanceState st;
            st.tint_scale = Vec3{light * warm, light, light};
            out.instances[sod[i % sod.size()]].add(orient(ground(v * d), up, roll, size), st);
        }

        uint32_t shed = prototype(frond(seed.child("shed"), .95f, true));
        Rng r(seed.child("shed pose"));
        float a = phase + 3.6f + r.range(-.3f, .3f);
        float yaw = a + 1.2f + r.range(-.3f, .3f);
        Vec3 p = ground(radial(a) * 1.25f) + up * .035f;
        out.instances[shed].add(Mat4::translation(p) * Mat4::rotation_z(yaw) * Mat4::scale(.86f));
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
        flowering();
        bed_and_turf();
        finish();
        out.estimated_mass_kg = 900. * kPi * girth * girth * collar + 19 * 18.;
        out.bounds = geom_ops::compute_asset_bounds(out);
    }
};

bool generate(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out = {};
    out.asset_name = "royal_palm";
    out.category = "vegetation.tree";
    Royal(out, seed, params, env).grow();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("royal_palm", "vegetation.tree",
                    "Royal palm (Roystonea regia) with green crownshaft and plumose crown in mown turf", generate)
