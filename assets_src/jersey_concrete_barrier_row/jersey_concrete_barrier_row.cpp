#include "sierra/geom_ops.hpp"
#include "sierra/plugin.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <vector>

namespace {
using namespace sierra;
using B = BuiltinMaterial;
using D = MicroDetailType;
using Mat = MaterialId;
using geom_ops::append_mesh;

constexpr Vec3 X{1, 0, 0}, Y{0, 1, 0}, Z{0, 0, 1};

Mat4 along(Vec3 p, Vec3 dir, Vec3 up = Z) {
    Vec3 w = normalize(dir);
    if (std::abs(dot(w, up)) > .999f) up = std::abs(w.x) > .9f ? Y : X;
    Vec3 u = normalize(cross(up, w));
    return Mat4::from_basis(u, cross(w, u), w, p);
}

// Primitives authored in a local frame and welded into one mesh.
struct Fab {
    Mesh& m;
    PartId part;
    Mat4 xf{};

    Fab at(Vec3 p) const { return {m, part, xf * Mat4::translation(p)}; }
    Fab turn(const Mat4& r) const { return {m, part, xf * r}; }
    void add(const Mesh& s, const Mat4& t = {}, float tint = 0) const { append_mesh(m, s, xf * t, tint); }
    void box(Vec3 c, Vec3 size, Mat mat, float bevel = .003f, float tint = 0) const {
        add(geom_ops::make_beveled_box(size * .5f, bevel, mat, part), Mat4::translation(c), tint);
    }
    void rod(Vec3 a, Vec3 b, float r, Mat mat, int n = 12, float tip = 0) const {
        add(geom_ops::make_cylinder(r, tip > 0 ? tip : r, length(b - a), n, 1, mat, part), along(a, b - a));
    }
    // Flat or square bar with `size.y` measured along `up`.
    void bar(Vec3 a, Vec3 b, Vec2 size, Mat mat, Vec3 up = Z, float bevel = .0015f) const {
        add(geom_ops::make_beveled_box({size.x * .5f, size.y * .5f, length(b - a) * .5f}, bevel, mat, part),
            along((a + b) * .5f, b - a, up));
    }
    void pipe(const std::vector<Vec3>& points, float r, Mat mat, int n = 10) const {
        std::vector<Vec2> ring;
        for (int i = 0; i < n; ++i) ring.push_back({r * std::cos(kTwoPi * i / n), r * std::sin(kTwoPi * i / n)});
        std::vector<SweepKnot> path;
        for (Vec3 p : points) path.push_back({p, Vec2(1)});
        SweepOptions o;
        o.cap_ends = true;
        o.material = mat;
        o.part = part;
        add(geom_ops::sweep_profile(ring, path, o));
    }
    // Rolled wide-flange shape, web in the plane of `up`.
    void wide_flange(Vec3 a, Vec3 b, float depth, float width, float flange, float web, Mat mat, Vec3 up) const {
        Vec3 w = normalize(b - a), v = normalize(up - w * dot(up, w)) * (.5f * (depth - flange));
        bar(a + v, b + v, {width, flange}, mat, up);
        bar(a - v, b - v, {width, flange}, mat, up);
        bar(a, b, {web, depth - 2 * flange + .002f}, mat, up, 0);
    }
    // Counterclockwise star-shaped outline in local XY, raised from z0 to z1.
    void prism(const std::vector<Vec2>& ring, float z0, float z1, Mat mat, float tint = 0) const {
        Mesh s;
        s.default_material = mat;
        s.default_part = part;
        Vec2 c;
        for (Vec2 p : ring) c += p * (1.f / ring.size());
        auto put = [&](Vec3 p) {
            s.positions.push_back(p);
            return uint32_t(s.positions.size() - 1);
        };
        for (size_t i = 0; i < ring.size(); ++i) {
            Vec2 p = ring[i], q = ring[(i + 1) % ring.size()];
            uint32_t a = put({c.x, c.y, z1}), b = put({p.x, p.y, z1}), d = put({q.x, q.y, z1});
            s.indices.insert(s.indices.end(), {a, b, d});
            if (z1 <= z0) continue;
            a = put({c.x, c.y, z0}), b = put({q.x, q.y, z0}), d = put({p.x, p.y, z0});
            s.indices.insert(s.indices.end(), {a, b, d});
            a = put({p.x, p.y, z0}), b = put({q.x, q.y, z0}), d = put({q.x, q.y, z1});
            uint32_t e = put({p.x, p.y, z1});
            s.indices.insert(s.indices.end(), {a, b, d, a, d, e});
        }
        add(s, {}, tint);
    }
};

Mat finish(AssetGeometry& out, const EnvState& env, B base, const char* name, Vec3 rgb, float nir, float rough,
           float metallic = 0, float coat = 0, D detail = D::None) {
    auto m = out.custom_materials.get(mat_id(base));
    // Soot settles on every fabricated surface after a roadside fire.
    float soot = 1 - .82f * env.burn_severity;
    m.name = name;
    m.reflectance = Spectrum12::from_rgb_and_nir(rgb * soot, nir * soot);
    m.roughness = rough;
    m.metallic = metallic;
    m.coat_weight = coat;
    m.coat_roughness = .65f * rough;
    m.micro_detail = detail;
    m.anisotropy = 0;
    m.weathering_tint = lerp(rgb * .5f, {.10f, .085f, .064f}, .4f);
    return out.custom_materials.register_material(m);
}

Mat cement(AssetGeometry& out, const EnvState& env, const char* name, Vec3 rgb, float nir) {
    // LimeMortar relief carries sand and pinholes without implying cast slab joints.
    Mat id = finish(out, env, B::CastConcrete, name, rgb, nir, .87f, 0, 0, D::LimeMortar);
    auto m = out.custom_materials.get(id);
    m.bump_scale = 62;
    m.bump_strength = .16f;
    m.weathering_tint = {.092f, .084f, .067f};
    return out.custom_materials.set_material(m);
}

// Regular grid carrying measured reflectance. `shade(x, y, z&)` returns RGB and NIR.
template <class F> Mesh field(Vec2 lo, Vec2 hi, float cell, Mat mat, PartId part, F shade) {
    Mesh m;
    m.default_material = mat;
    m.default_part = part;
    int nx = std::max(1, int(std::ceil((hi.x - lo.x) / cell))), ny = std::max(1, int(std::ceil((hi.y - lo.y) / cell)));
    for (int j = 0; j <= ny; ++j)
        for (int i = 0; i <= nx; ++i) {
            float x = lerpf(lo.x, hi.x, float(i) / nx), y = lerpf(lo.y, hi.y, float(j) / ny), z = 0;
            m.vertex_albedo.push_back(shade(x, y, z));
            m.positions.push_back({x, y, z});
            m.uvs.push_back({0, 0});
            if (i == nx || j == ny) continue;
            uint32_t k = j * (nx + 1) + i, b = k + nx + 1;
            m.indices.insert(m.indices.end(), {k, k + 1, b + 1, k, b + 1, b});
        }
    geom_ops::compute_tangents(m);
    return m;
}

constexpr float roadZ = .014f;
constexpr Vec4 whitePaint{.56f, .555f, .52f, .58f};

// Paving feathers down to grade within `d` meters of its free edge.
float feather(float d) { return roadZ - (roadZ + .004f) * smoothstep(.06f, .002f, d); }

// Asphalt tone shared by the wearing course and the abraded paint above it.
struct Pavement {
    Vec3 phase;
    const EnvState& env;

    Vec4 tone(float x, float y, float track, float oil, float end) const {
        Vec3 p{x, y, 0};
        float broad = fbm(phase + p * .38f, 4), fine = gradient_noise(phase + p * 9.1f);
        float g = .058f + .012f * env.weathering;
        g *= 1 + .30f * broad + .10f * fine + .19f * track - .36f * oil;
        // Wandering thermal cracks were routed and filled with dark sealant.
        float wander = .8f * fbm(phase + p * .9f, 3);
        float t = std::remainder(y + .13f * x + wander + phase.x, 4.6f);
        float l = std::remainder(x - .08f * y + .5f * wander + phase.y, 5.3f);
        float seal = std::max(smoothstep(.034f, .018f, std::abs(t)),
                              smoothstep(.028f, .014f, std::abs(l)) * smoothstep(-.02f, .1f, broad));
        g *= 1 - .52f * seal * smoothstep(.15f, .6f, env.age);
        g = lerpf(g, .064f, end);
        g *= 1 - .45f * env.moisture * smoothstep(-.1f, .45f, broad + .5f * env.moisture);
        g *= 1 - .7f * env.burn_severity;
        return {g * 1.03f, g, g * .955f, g * 1.36f};
    }
};

// Thermoplastic line from a to b. Traffic abrades it down to the aggregate.
void line_marking(Mesh& marks, const Pavement& road, Vec2 a, Vec2 b, float width, Vec4 ink, Mat mat, PartId part,
                  float wear, float cell = .022f) {
    Vec2 d = (b - a) / length(b - a), n{-d.y, d.x};
    auto strip = field({0, -width * .5f}, {length(b - a), width * .5f}, cell, mat, part, [&](float u, float v, float& z) {
        Vec2 q = a + d * u + n * v;
        Vec3 p{q.x, q.y, 0};
        z = roadZ + .0028f;
        float chip = gradient_noise(road.phase + p * 23) + .7f * gradient_noise(road.phase + p * 61) +
                     .55f * gradient_noise(road.phase + p * 1.9f);
        float rim = smoothstep(.32f * width, .5f * width, std::abs(v));
        float bare = smoothstep(.62f, .92f, chip + .75f * wear + .28f * rim);
        float dirt = .84f + .16f * gradient_noise(road.phase + p * 3.3f) - .22f * wear;
        Vec4 under = road.tone(q.x, q.y, 0, 0, 0);
        float soot = 1 - .75f * road.env.burn_severity;
        return ink * (dirt * soot * (1 - bare)) + under * bare;
    });
    for (Vec3& p : strip.positions) {
        Vec2 q = a + d * p.x + n * p.y;
        p = {q.x, q.y, p.z};
    }
    append_mesh(marks, strip);
}

uint32_t grass_clump(AssetGeometry& out, Seed key, PartId part, int blades, float radius, Vec2 height, float splay,
                     float dry) {
    Prototype p;
    p.name = "Verge grass";
    p.curves.resize(2);
    for (int j = 0; j < 2; ++j) {
        p.curves[j].part = part;
        p.curves[j].material = mat_id(j ? B::DryGrass : B::LiveGrass);
    }
    for (int i = 0; i < blades; ++i) {
        Rng r(key.child("blade", i));
        Vec2 d = r.disk();
        Vec3 root{d.x * radius, d.y * radius, -.012f};
        float h = r.range(height.x, height.y), bend = r.range(.2f, 1.f) * splay;
        float angle = i * 2.39996f, w = r.range(.0012f, .0027f), tint = r.range(-.8f, .8f);
        Vec3 bow = (Vec3{std::cos(angle), std::sin(angle), 0} + X * .2f) * (h * bend);
        auto& set = p.curves[r.chance(dry)];
        set.add_strand({root, root + Z * (h * .5f) + bow * .16f, root + Z * (h * .84f) + bow * .6f,
                        root + Z * (h * (1 - .33f * bend)) + bow},
                       {w, w * .95f, w * .6f, .00015f}, tint);
    }
    std::erase_if(p.curves, [](const CurveSet& c) { return c.empty(); });
    return out.add_prototype(std::move(p));
}

// Mown verge. `cover(x, y)` returns 0..1 density and masks paving and structures.
template <class Cover>
void verge(AssetGeometry& out, Seed key, PartId part, const EnvState& env, Vec2 lo, Vec2 hi, float density, Cover cover) {
    float cold = std::max(smoothstep(.2f, .05f, env.season), smoothstep(.72f, .97f, env.season));
    float dry = saturate(.09f + .55f * cold + .12f * (1 - env.moisture) + .4f * env.burn_severity);
    float lodge = 1 - .55f * std::max(env.snow_load, env.burn_severity);
    std::array<InstanceGroup, 4> beds;
    for (int i = 0; i < 4; ++i)
        beds[i].prototype_index = i < 3 ? grass_clump(out, key.child("turf", i), part, 210, .23f, {.04f, .11f}, .9f, dry)
                                        : grass_clump(out, key.child("rank"), part, 90, .08f, {.14f, .34f}, .8f, dry + .25f);
    Vec3 phase = Rng(key.child("phase")).unit_sphere() * 23;
    for (int i = 0; i < int((hi.x - lo.x) * (hi.y - lo.y) * density); ++i) {
        Rng r(key.child("sod", i));
        float x = r.range(lo.x, hi.x), y = r.range(lo.y, hi.y), spin = r.uniform() * kTwoPi, pick = r.uniform();
        float size = r.range(.75f, 1.25f), hue = r.range(-.14f, .14f);
        int kind = r.chance(.035f) ? 3 : r.range_int(0, 2);
        float patchy = gradient_noise(phase + Vec3{x, y, 0} * .8f) + .5f * gradient_noise(phase + Vec3{x, y, 0} * .23f);
        if (pick > cover(x, y) * (1 + .5f * patchy)) continue;
        InstanceState st;
        hue += .25f * patchy;
        st.tint_scale = Vec3{1.02f + hue, .97f + .3f * hue, .92f} * ((1.f + .2f * patchy) * (1 - .6f * env.burn_severity));
        st.nir_scale = 1 - .6f * env.burn_severity;
        st.snow = env.snow_load;
        st.moisture = .4f * env.moisture;
        beds[kind].add(Mat4::translation({x, y, 0}) * Mat4::rotation_z(spin) *
                           Mat4::scale({1.1f, 1.1f, size * lodge * (1 + .3f * patchy)}), st);
    }
    for (auto& b : beds)
        if (b.count()) out.instances.push_back(std::move(b));
}

// Crushed-stone scatter. `cover` works as in verge(). Roughly a third of each stone is bedded.
template <class Cover>
void stones(AssetGeometry& out, Seed key, PartId part, const EnvState& env, Vec2 lo, Vec2 hi, float density, Vec2 size,
            Cover cover) {
    std::array<InstanceGroup, 4> piles;
    for (int i = 0; i < 4; ++i) {
        RockOptions o;
        o.subdivisions = 1;
        o.part = part;
        o.material = mat_id(i % 2 ? B::SierraGranite : B::GravelRoad);
        Prototype p;
        p.name = "Crushed stone";
        p.meshes.push_back(geom_ops::make_displaced_rock(key.child("stone", i), Vec3(1), o));
        piles[i].prototype_index = out.add_prototype(std::move(p));
    }
    for (int i = 0; i < int((hi.x - lo.x) * (hi.y - lo.y) * density); ++i) {
        Rng r(key.child("chip", i));
        float x = r.range(lo.x, hi.x), y = r.range(lo.y, hi.y), pick = r.uniform();
        float t = r.uniform(), yaw = r.uniform() * kTwoPi, sy = r.range(.6f, 1.f), sz = r.range(.4f, .75f);
        float shade = r.range(.72f, 1.3f);
        int kind = r.range_int(0, 3);
        if (pick > cover(x, y)) continue;
        float s = lerpf(size.x, size.y, t * t * t);
        InstanceState st;
        st.tint_scale = Vec3(shade * (1 - .3f * env.moisture) * (1 - .5f * env.burn_severity));
        st.snow = env.snow_load;
        piles[kind].add(Mat4::translation({x, y, roadZ + s * sz * .3f}) * Mat4::rotation_z(yaw) *
                            Mat4::scale({s, s * sy, s * sz}), st);
    }
    for (auto& p : piles)
        if (p.count()) out.instances.push_back(std::move(p));
}

// Bake exposure, then add grime, damp and drifted snow from the baked fields.
void weather(AssetGeometry& out, const EnvState& env, Seed seed) {
    geom_ops::populate_surface_attrs(out);
    Vec3 phase = Rng(seed.child("snow")).unit_sphere() * 19;
    Mat snow = 0;
    if (env.snow_load > .02f) snow = finish(out, env, B::DefaultNeutral, "settled_snow", {.82f, .85f, .90f}, .74f, .86f);
    auto settle = [&](Mesh& m) {
        for (auto& a : m.attrs) {
            a.wear = env.weathering * (.10f + .28f * a.drip_factor + .2f * (1 - a.ao));
            a.drip_factor *= .3f;
            a.moisture = smoothstep(.35f, 1, env.moisture) * (.22f + .5f * smoothstep(.45f, .05f, a.height_above_ground));
        }
        if (!snow) return;
        auto depth = [&](uint32_t i) {
            Vec3 p = m.positions[i];
            float drift = .5f + .6f * gradient_noise(phase + p * 1.3f) + .25f * gradient_noise(phase + p * 7);
            return smoothstep(.45f, .8f, m.normals[i].z) * m.attrs[i].sky_exposure *
                   smoothstep(.42f, .60f, drift + .9f * env.snow_load - .35f);
        };
        if (!m.vertex_albedo.empty()) {
            for (uint32_t i = 0; i < m.positions.size(); ++i) {
                float s = depth(i);
                m.vertex_albedo[i] = m.vertex_albedo[i] * (1 - s) + Vec4{.82f, .85f, .90f, .74f} * s;
            }
            return;
        }
        m.face_materials.resize(m.triangle_count(), m.default_material);
        for (size_t t = 0; t < m.triangle_count(); ++t) {
            float s = 0;
            for (int k = 0; k < 3; ++k) s += depth(m.indices[3 * t + k]) / 3;
            if (s > .3f) m.face_materials[t] = snow;
        }
    };
    for (auto& m : out.meshes) settle(m);
    for (auto& p : out.prototypes)
        for (auto& m : p.meshes) settle(m);
    out.bounds = geom_ops::compute_asset_bounds(out);
}

void inspection_site(TerrainHint& h, float radius, float dist, float target) {
    h.relief_amplitude = 0;
    h.slope_deg = 0;
    h.ground_material = h.accent_material = mat_id(B::MossLichen);
    h.accent_radius = 3;
    h.patch_radius = radius;
    h.scatter_grass = false;
    h.preferred_camera_dist = dist;
    h.preferred_target_z = target;
}

constexpr Mat rust = mat_id(B::RustedSteel);

// The row runs along X. Traffic passes on +Y, the gravel verge lies on -Y.
struct BarrierRow {
    AssetGeometry& out;
    Seed seed;
    const EnvState& env;
    int count;
    float unit, half, tall;
    static constexpr float gap = .045f, slotZ = .075f, edgeY = 2.35f, laneY = 6.35f, gravelY = -1.25f;

    PartId paving = out.register_part("Asphalt shoulder", "ground.asphalt");
    PartId marking = out.register_part("Edge line", "ground.road_marking");
    PartId body = out.register_part("Precast barrier units", "structure.barrier");
    PartId joint = out.register_part("Pin and loop joints", "structure.hardware");
    PartId stone = out.register_part("Gravel verge", "ground.gravel");
    PartId reflector = out.register_part("Delineators", "structure.delineator");
    PartId sod = out.register_part("Verge grass", "vegetation.grass");
    PartId debris = out.register_part("Tire rubber and road litter", "ground.litter");

    Mat precast = cement(out, env, "precast_barrier_concrete", {.262f, .250f, .222f}, .285f);
    Mat hollow = cement(out, env, "shaded_formed_concrete", {.15f, .143f, .125f}, .18f);
    Mat tar = finish(out, env, B::AsphaltWeathered, "shoulder_asphalt", {.058f, .057f, .055f}, .08f, .88f, 0, 0,
                     D::AsphaltPaving);
    Mat paint = finish(out, env, B::DefaultNeutral, "road_paint", {.55f, .54f, .50f}, .57f, .68f);
    Mat amber = finish(out, env, B::DefaultNeutral, "amber_prismatic", {.74f, .27f, .010f}, .60f, .24f, 0, .7f);
    Mat bracket = finish(out, env, B::DefaultNeutral, "delineator_polymer", {.60f, .30f, .016f}, .5f, .5f, 0, .1f);
    Mat rubber = finish(out, env, B::DefaultNeutral, "tire_rubber", {.021f, .020f, .019f}, .03f, .88f);
    Mat rebar = finish(out, env, B::RustedSteel, "joint_loop_steel", {.105f, .052f, .028f}, .15f, .8f, .2f, 0, D::RustedMetal);
    Mat epoxy = finish(out, env, B::GalvanizedSteel, "joint_pin_zinc", {.27f, .275f, .27f}, .32f, .5f, .5f, 0, D::CorrugatedMetal);
    Mat gravel = mat_id(B::GravelRoad);
    Pavement road{Rng(seed.child("road")).unit_sphere() * 27, env};

    struct Unit {
        Vec3 origin;
        float yaw, tone, sag;
    };
    std::vector<Unit> units;

    BarrierRow(AssetGeometry& asset, Seed root, const AssetParams& params, const EnvState& state)
        : out(asset), seed(root), env(state) {
        unit = clampf(params.get_float("unit_length", 3.2f), 2.4f, 6);
        count = std::clamp(int(std::lround(params.get_float("length", 16) / unit)), 1, 12);
        half = .5f * count * unit;
        tall = clampf(params.get_float("height", .81f), .81f, 1.07f);
        out.meshes.reserve(24); // Fab keeps references into this vector.
        for (int i = 0; i < count; ++i) {
            Rng r(seed.child("unit", i));
            float shove = .035f * env.wind_damage;
            float dy = r.range(-.014f, .014f) * (1 + 4 * shove), yaw = r.range(-.0045f, .0045f), tone = r.range(-.5f, .5f);
            float sag = r.range(-.004f, .002f);
            units.push_back({{(i + .5f) * unit - half, dy, sag}, yaw, tone, sag});
        }
    }

    Mat4 frame(const Unit& u) const { return Mat4::translation(u.origin) * Mat4::rotation_z(u.yaw); }

    static float square(float x) { return x * x; }
    // Half-width of the F-shape at height z, with eased breaks and top chamfer.
    float width(float z) const {
        float top = tall - .018f;
        if (z < .075f) return .305f;
        if (z < .255f) return lerpf(.305f, .178f, (z - .075f) / .18f);
        if (z < top) return lerpf(.178f, .121f, (z - .255f) / (top - .255f));
        return .121f - (z - top) * .8f;
    }

    std::vector<float> levels() const {
        std::vector<float> z{-.10f, 0, .025f, .05f, slotZ, .080f};
        for (int i = 1; i < 9; ++i) z.push_back(lerpf(.080f, .250f, i / 9.f));
        z.push_back(.250f), z.push_back(.261f);
        for (int i = 1; i < 42; ++i) z.push_back(lerpf(.261f, tall - .018f, i / 42.f));
        z.push_back(tall - .018f), z.push_back(tall);
        return z;
    }

    // Reflectance of the cast face in unit coordinates. `side` is +1 toward traffic.
    Vec4 weathered(const Unit& u, int index, float x, float y, float z, float side) const {
        Vec3 p = Vec3{x, y, z} + Vec3{index * 7.3f, 0, 0} + road.phase;
        float wear = env.weathering, broad = fbm(p * 1.4f, 4), fine = gradient_noise(p * 14);
        float g = 1 + .11f * u.tone + .20f * broad + .09f * fine;
        // Laitance flows and form lifts leave faint level bands in the cast face.
        g *= 1 + .05f * std::sin(z * 26 + 2 * broad);
        // Runoff leaves the top edge in narrow, uneven tongues.
        float run = gradient_noise(p * Vec3{9.5f, 1, .32f}) + .5f * gradient_noise(p * Vec3{31, 1, .5f});
        float streak = smoothstep(.12f, .62f, run) * smoothstep(-.05f, tall, z + .35f * run);
        g *= 1 - .72f * wear * streak;
        float splash = smoothstep(.34f + .16f * broad, .02f, z);
        g *= 1 - .52f * wear * splash;
        Vec3 rgb = Vec3{.236f, .223f, .195f} * g;
        rgb = lerp(rgb, {.118f, .094f, .066f}, .42f * wear * splash * saturate(.7f + fine));
        // Aggregate shows on the arrises where units were chipped in handling.
        float arris = std::min(.5f * unit - gap * .5f - std::abs(x), std::max(0.f, tall - z) * 1.2f);
        float chip = smoothstep(.030f, .004f, arris + .035f * gradient_noise(p * 11)) * smoothstep(.0f, .25f, gradient_noise(p * 4.3f));
        rgb = lerp(rgb, Vec3{.33f, .305f, .26f} * (1 + .5f * gradient_noise(p * 60)), chip * wear);
        // Glancing tires climb the toe and drag thin, rising arcs of rubber.
        float black = 0;
        if (side > 0) {
            for (int k = 0; k < 12; ++k) {
                Rng r(seed.child("scuff", index * 16 + k));
                float x0 = r.range(-.75f, .55f) * unit, len = r.range(.5f, 2.6f), z0 = r.range(.10f, .34f);
                float climb = r.range(.02f, .20f), thick = r.range(.012f, .048f), force = r.range(.5f, 1.f);
                float t = (x - x0) / len;
                if (t < 0 || t > 1) continue;
                float mid = z0 + climb * 4 * t * (1 - t) * (.6f + .4f * t);
                float grain = .95f + .7f * gradient_noise(p * Vec3{7, 1, 70});
                float band = smoothstep(thick, thick * .6f, std::abs(z - mid + .006f * gradient_noise(p * 8)));
                black = std::max(black, band * force * saturate(grain) * smoothstep(0, .14f, t) * smoothstep(1, .55f, t));
            }
            float haze = smoothstep(.55f, .2f, z) * smoothstep(.02f, .14f, z) * saturate(.35f + broad);
            black = std::max(black, .42f * haze);
        }
        black *= .45f + .75f * wear;
        rgb = lerp(rgb, {.030f, .029f, .028f}, saturate(black));
        // Loop steel weeps iron onto the end faces.
        float weep = smoothstep(.16f, .02f, .5f * unit - std::abs(x)) * smoothstep(.1f, .5f, gradient_noise(p * Vec3{16, 1, 1.1f}) + .22f);
        rgb = lerp(rgb, {.155f, .075f, .033f}, .45f * wear * weep);
        float shade = (1 - .3f * env.moisture * smoothstep(.5f, 0, z)) * (1 - .75f * env.burn_severity);
        rgb = rgb * shade;
        return {rgb.x, rgb.y, rgb.z, 1.12f * rgb.x * (1 - .3f * black)};
    }

    bool in_slot(float x) const { return std::abs(std::abs(x) - slotX()) < slotHalf; }
    float slotX() const { return .235f * unit; }
    static constexpr float slotHalf = .19f;

    void cast_unit(Mesh& m, int index) {
        const Unit& u = units[index];
        auto xf = frame(u);
        auto z = levels();
        float end = .5f * (unit - gap);
        std::vector<float> xs;
        int n = int(std::ceil(2 * end / .036f));
        for (int i = 0; i <= n; ++i) xs.push_back(lerpf(-end, end, float(i) / n));
        for (float c : {-slotX(), slotX()})
            for (float e : {-slotHalf, slotHalf}) {
                auto near = std::min_element(xs.begin(), xs.end(), [&](float a, float b) { return std::abs(a - c - e) < std::abs(b - c - e); });
                *near = c + e;
            }
        // Cast corners round over the last centimeter of each end.
        auto ease = [&](float x) { return .010f * smoothstep(end - .012f, end, std::abs(x)); };
        for (float side : {1.f, -1.f}) {
            Mesh s;
            s.default_material = precast;
            s.default_part = body;
            for (float h : z)
                for (float x : xs) {
                    Vec3 q{x, 0, h};
                    float w = width(h) - ease(x);
                    float pit = h > .01f ? .0011f * gradient_noise(road.phase + Vec3{x * 24, side, h * 24} + X * float(index)) : 0;
                    q.y = side * (w + pit);
                    s.positions.push_back(q);
                    s.uvs.push_back({});
                    s.vertex_albedo.push_back(weathered(u, index, x, q.y, h, side));
                }
            uint32_t stride = xs.size();
            for (size_t j = 0; j + 1 < z.size(); ++j)
                for (uint32_t i = 0; i + 1 < stride; ++i) {
                    if (z[j + 1] <= slotZ + .001f && in_slot(.5f * (xs[i] + xs[i + 1]))) continue;
                    uint32_t a = j * stride + i, b = a + 1, c = b + stride, d = a + stride;
                    if (side > 0) s.indices.insert(s.indices.end(), {a, c, b, a, d, c});
                    else s.indices.insert(s.indices.end(), {a, b, c, a, c, d});
                }
            append_mesh(m, s, xf);
        }
        // Trowelled top.
        auto lid = field({-end, -.1066f}, {end, .1066f}, .026f, precast, body, [&](float x, float y, float& h) {
            h = tall - .004f * smoothstep(.09f, .1066f, std::abs(y)) + .0012f * gradient_noise(road.phase + Vec3{x, y, 0} * 20);
            float dirt = smoothstep(-.15f, .5f, fbm(road.phase + Vec3{x * 3, y * 9, index * 3.f}, 3));
            return weathered(u, index, x, y, tall, 0) * (1.06f - .34f * env.weathering * dirt);
        });
        append_mesh(m, lid, xf);
        for (float s : {-1.f, 1.f}) end_face(m, u, index, s, end, xf);
        // Forklift and drainage slots pass under the full width.
        for (float c : {-slotX(), slotX()}) {
            auto wall = [&](Vec3 a, Vec3 b, Vec3 d, Vec3 e) {
                Mesh q;
                q.default_material = hollow;
                q.default_part = body;
                q.positions = {a, b, d, e};
                q.uvs.resize(4);
                q.indices = {0, 1, 2, 0, 2, 3};
                q.vertex_albedo.assign(4, Vec4{.13f, .122f, .105f, .155f});
                append_mesh(m, q, xf);
            };
            float a = c - slotHalf, b = c + slotHalf, w = .305f;
            wall({a, -w, slotZ}, {a, w, slotZ}, {b, w, slotZ}, {b, -w, slotZ});
            wall({a, -w, -.1f}, {a, w, -.1f}, {a, w, slotZ}, {a, -w, slotZ});
            wall({b, w, -.1f}, {b, -w, -.1f}, {b, -w, slotZ}, {b, w, slotZ});
        }
    }

    // The keyway recesses the middle of each end so loops can interleave.
    void end_face(Mesh& m, const Unit& u, int index, float s, float end, const Mat4& xf) {
        Mesh f;
        f.default_material = precast;
        f.default_part = body;
        constexpr int across = 26;
        auto z = levels();
        for (float h : z)
            for (int i = 0; i <= across; ++i) {
                float t = 2.f * i / across - 1, y = t * (width(h) - .010f);
                float key = smoothstep(.075f, .055f, std::abs(y)) * smoothstep(.09f, .12f, h) * smoothstep(tall - .01f, tall - .03f, h);
                f.positions.push_back({s * (end - .062f * key), s * y, h});
                f.uvs.push_back({});
                f.vertex_albedo.push_back(weathered(u, index, s * end, y, h, 0) * (.86f - .35f * key));
            }
        uint32_t stride = across + 1;
        for (uint32_t j = 0; j + 1 < z.size(); ++j)
            for (uint32_t i = 0; i < across; ++i) {
                uint32_t a = j * stride + i, b = a + 1, c = b + stride, d = a + stride;
                f.indices.insert(f.indices.end(), {a, b, c, a, c, d});
            }
        append_mesh(m, f, xf);
    }

    void barriers() {
        auto& m = out.meshes.emplace_back();
        m.name = "F-shape precast units";
        for (int i = 0; i < count; ++i) cast_unit(m, i);
        auto& fittings = out.meshes.emplace_back();
        fittings.name = "Pin and loop connections";
        Fab f{fittings, joint};
        for (int i = 0; i <= count; ++i) {
            float x = i * unit - half;
            Vec3 c{x, 0, 0};
            if (i > 0 && i < count) c.y = .5f * (units[i - 1].origin.y + units[i].origin.y);
            for (float s : {-1.f, 1.f}) {
                if ((s < 0 && i == 0) || (s > 0 && i == count)) continue;
                for (float h : {.20f, .60f}) {
                    float lift = h + (s > 0 ? .022f : -.022f), root = .095f, reach = -.028f;
                    f.pipe({c + Vec3{s * root, -.044f, lift}, c + Vec3{s * .02f, -.044f, lift}, c + Vec3{s * -.012f, -.034f, lift},
                            c + Vec3{s * reach, 0, lift}, c + Vec3{s * -.012f, .034f, lift}, c + Vec3{s * .02f, .044f, lift},
                            c + Vec3{s * root, .044f, lift}}, .0085f, rebar, 10);
                }
            }
            if (i == 0 || i == count) continue;
            f.rod(c + Z * .055f, c + Z * (tall - .035f), .0145f, epoxy, 16);
            f.rod(c + Z * (tall - .035f), c + Z * (tall - .020f), .034f, epoxy, 6);
            f.box(c + Z * .145f, {.06f, .075f, .008f}, epoxy, .002f);
        }
        // Lifting inserts and cast date plates.
        for (int i = 0; i < count; ++i) {
            Fab g = Fab{fittings, joint}.turn(frame(units[i]));
            for (float s : {-1.f, 1.f}) {
                g.rod({s * .30f * unit, 0, tall - .010f}, {s * .30f * unit, 0, tall + .0015f}, .026f, rust, 20);
                g.rod({s * .30f * unit, 0, tall + .001f}, {s * .30f * unit, 0, tall + .0022f}, .016f, rubber, 16);
            }
        }
    }

    // Two-way tabs flex on a molded base bonded to the top.
    void delineators() {
        auto& m = out.meshes.emplace_back();
        m.name = "Amber delineators";
        for (int i = 0; i < count; ++i) {
            Rng r(seed.child("tab", i));
            float lean = r.range(-.07f, .07f) * (1 + 3 * env.wind_damage), twist = r.range(-.12f, .12f);
            for (float x : {-.18f * unit, .32f * unit - .16f}) {
                Fab f = Fab{m, reflector}.turn(frame(units[i])).at({x, .02f, tall}).turn(Mat4::rotation_z(twist));
                f.box({0, 0, .006f}, {.085f, .10f, .013f}, bracket, .004f);
                Fab t = f.turn(Mat4::rotation_y(lean));
                t.box({0, 0, .066f}, {.007f, .088f, .125f}, bracket, .003f);
                for (float s : {-1.f, 1.f}) {
                    t.box({s * .0055f, 0, .082f}, {.005f, .076f, .078f}, amber, .0015f);
                    // Molded prism columns break up the highlight.
                    for (int k = 0; k < 7; ++k) t.box({s * .0082f, -.030f + .010f * k, .082f}, {.0016f, .0062f, .070f}, amber, .0006f);
                }
            }
            // A side-mounted reflector faces the shoulder on alternate units.
            Fab f = Fab{m, reflector}.turn(frame(units[i])).at({.02f * unit, width(.62f) + .004f, .62f}).turn(Mat4::rotation_x(.105f));
            f.box({}, {.115f, .010f, .062f}, bracket, .003f);
            f.box({0, .006f, 0}, {.098f, .004f, .046f}, amber, .001f);
        }
    }

    void shoulder() {
        auto m = field({-half, -.42f}, {half, laneY}, .06f, tar, paving, [&](float x, float y, float& z) {
            z = feather(std::min(half - std::abs(x), laneY - y));
            float mid = std::abs(y - edgeY - 1.8f);
            float track = std::exp(-square((mid - .88f) / .27f)), oil = std::exp(-square(mid / .24f));
            Vec4 c = road.tone(x, y, track, oil * .8f, smoothstep(half - .5f, half, std::abs(x)));
            // Fines and rubber crumbs collect in the slack water beside the toe.
            float n = fbm(road.phase + Vec3{x, y, 0} * 2.3f, 4);
            float silt = smoothstep(.85f, .30f, y + .42f * n) * saturate(.62f + 1.1f * n);
            c = c * (1 - .72f * silt) + Vec4{.118f, .103f, .082f, .155f} * (.72f * silt * (1 - .35f * env.moisture));
            return c;
        });
        m.name = "Shoulder and travel lane";
        out.meshes.push_back(std::move(m));
        auto& bed = out.meshes.emplace_back();
        bed.name = "Shoulder course";
        Fab{bed, paving}.box({0, .5f * (laneY - .42f), -.13f}, {2 * half, laneY + .42f, .26f}, tar, 0);
        auto& marks = out.meshes.emplace_back();
        marks.name = "Edge line";
        float worn = .2f + .6f * env.weathering;
        line_marking(marks, road, {-half, edgeY}, {half, edgeY}, .15f, whitePaint, paint, marking, worn);
        for (float x = -half + 1; x < half - 1; x += 7.6f)
            line_marking(marks, road, {x, edgeY + 3.65f}, {std::min(half, x + 3.05f), edgeY + 3.65f}, .13f, whitePaint, paint, marking, worn);
        auto g = field({-half - .3f, gravelY - .35f}, {half + .3f, -.36f}, .05f, gravel, stone, [&](float x, float y, float& z) {
            float n = fbm(road.phase + Vec3{x, y, 0} * 1.6f, 4);
            float edge = std::max(gravelY + .12f - y, std::abs(x) - half - .02f) + .5f * n;
            z = .020f - .06f * smoothstep(-.12f, .18f, edge) + .010f * n;
            float k = (1 + .5f * n) * (1 - .35f * env.moisture) * (1 - .7f * env.burn_severity);
            return Vec4{.158f * k, .140f * k, .115f * k, .19f * k};
        });
        g.name = "Gravel verge";
        out.meshes.push_back(std::move(g));
        stones(out, seed.child("stones"), stone, env, {-half - .3f, gravelY - .4f}, {half + .3f, 2.2f}, 260, {.004f, .024f},
               [&](float x, float y) {
                   if (y > .31f) return .05f * smoothstep(1.5f, .33f, y);
                   if (y > -.31f) return 0.f;
                   return smoothstep(gravelY - .35f, gravelY + .1f, y) * smoothstep(half + .3f, half, std::abs(x));
               });
        verge(out, seed.child("sod"), sod, env, {-half - .3f, gravelY - 1.15f}, {half + .3f, -.33f}, 30, [&](float x, float y) {
            if (y > gravelY + .1f) return .035f;
            return smoothstep(gravelY + .08f, gravelY - .2f, y) * smoothstep(gravelY - 1.15f, gravelY - .75f, y);
        });
        // Shredded retread and rubber crumbs.
        auto& litter = out.meshes.emplace_back();
        litter.name = "Tire debris";
        Fab f{litter, debris};
        for (int i = 0; i < 26; ++i) {
            Rng r(seed.child("crumb", i));
            float x = r.range(-half + .3f, half - .3f), y = .36f + .7f * std::pow(r.uniform(), 2.f), spin = r.uniform() * kTwoPi;
            float len = i < 2 ? r.range(.22f, .38f) : r.range(.02f, .07f), w = len * r.range(.16f, .34f);
            Fab c = f.at({x, y, roadZ + .006f}).turn(Mat4::rotation_z(spin));
            c.box({0, 0, 0}, {len, w, .010f}, rubber, .003f);
            if (i < 2)
                for (int k = -2; k <= 2; ++k) c.box({k * len * .17f, 0, .008f}, {len * .09f, w * .82f, .008f}, rubber, .002f);
        }
    }

    void build() {
        shoulder();
        barriers();
        delineators();
        CutoutVolume bed;
        bed.center = {0, .5f * (laneY - .42f), 0};
        bed.half_extents = {half + 1.6f, .5f * (laneY + .42f), 1};
        bed.blend_width = 1;
        bed.surface_material = mat_id(B::AsphaltWeathered);
        out.cutouts.push_back(bed);
        inspection_site(out.terrain_hint, 34, 15, .35f);
        weather(out, env, seed);
        double section = 2 * (.305 * .075 + .2415 * .18 + .1495 * (tall - .255));
        out.estimated_mass_kg = section * 2400 * 2 * half + (laneY + .42) * 2 * half * .26 * 2300;
    }
};

bool generate_asset(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out.asset_name = "jersey_concrete_barrier_row";
    out.category = "structure.road";
    BarrierRow(out, seed, params, env).build();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("jersey_concrete_barrier_row", "structure.road",
                    "Pinned run of precast F-shape concrete barriers on a weathered asphalt shoulder", generate_asset)
