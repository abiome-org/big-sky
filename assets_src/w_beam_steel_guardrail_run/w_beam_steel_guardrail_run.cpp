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
constexpr Mat zinc = mat_id(B::GalvanizedSteel);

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
constexpr Vec4 yellowPaint{.52f, .30f, .028f, .55f};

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

// The rail stands left of traffic running toward -X, so its yellow edge line is
// on +Y and the energy-absorbing terminal meets oncoming traffic at the +X end.
struct Guardrail {
    AssetGeometry& out;
    Seed seed;
    const EnvState& env;
    float half, railTop, noseX, tailX, flare;
    int posts;
    static constexpr float spacing = 1.905f, railH = .312f, edgeY = 2.55f, laneY = 6.55f, paveY = .62f;

    PartId paving = out.register_part("Asphalt shoulder", "ground.asphalt");
    PartId marking = out.register_part("Median edge line", "ground.road_marking");
    PartId rail = out.register_part("W-beam rail", "structure.guardrail");
    PartId post = out.register_part("Steel posts", "structure.post");
    PartId ground = out.register_part("Gravel shoulder", "ground.gravel");
    PartId block = out.register_part("Timber blockouts", "structure.blockout");
    PartId hardware = out.register_part("Rail bolts and cable", "structure.hardware");
    PartId terminal = out.register_part("Impact terminal", "structure.crash_terminal");
    PartId sheeting = out.register_part("Chevron object marker", "structure.signage");
    PartId sod = out.register_part("Verge grass", "vegetation.grass");
    PartId reflector = out.register_part("Rail delineators", "structure.delineator");

    Mat steel = finish(out, env, B::GalvanizedSteel, "galvanized_wbeam", {.335f, .348f, .355f}, .37f, .43f, .62f, 0,
                       D::CorrugatedMetal);
    Mat shape = finish(out, env, B::GalvanizedSteel, "galvanized_post", {.30f, .308f, .31f}, .33f, .52f, .5f, 0,
                       D::CorrugatedMetal);
    Mat timber = finish(out, env, B::WeatheredTimber, "treated_blockout", {.135f, .105f, .068f}, .27f, .83f, 0, 0, D::WoodGrain);
    Mat tar = finish(out, env, B::AsphaltWeathered, "shoulder_asphalt", {.058f, .057f, .055f}, .08f, .88f, 0, 0,
                     D::AsphaltPaving);
    Mat paint = finish(out, env, B::DefaultNeutral, "road_paint", {.55f, .54f, .50f}, .57f, .68f);
    Mat yellow = finish(out, env, B::DefaultNeutral, "chevron_yellow", {.68f, .41f, .016f}, .62f, .36f, 0, .35f);
    Mat black = finish(out, env, B::DefaultNeutral, "chevron_black", {.013f, .013f, .013f}, .03f, .42f, 0, .15f);
    Mat amber = finish(out, env, B::DefaultNeutral, "amber_prismatic", {.74f, .27f, .010f}, .60f, .24f, 0, .7f);
    Mat gravel = mat_id(B::GravelRoad);
    Pavement road{Rng(seed.child("road")).unit_sphere() * 27, env};
    size_t bolts = 0;

    // Rolled section: depth toward traffic and height about the rail center.
    std::vector<Vec2> section{};

    Guardrail(AssetGeometry& asset, Seed root, const AssetParams& params, const EnvState& state)
        : out(asset), seed(root), env(state) {
        half = .5f * clampf(params.get_float("length", 18), 11, 60);
        railTop = clampf(params.get_float("rail_height", .787f), .68f, .86f);
        flare = clampf(params.get_float("flare", .38f), 0, 1.2f);
        noseX = half - .06f;
        tailX = -half + .08f;
        posts = int((noseX - .95f - tailX - .3f) / spacing) + 1;
        out.meshes.reserve(24); // Fab keeps references into this vector.
        const Vec2 knots[] = {{.012f, .156f}, {.006f, .150f}, {.010f, .140f}, {.030f, .124f}, {.066f, .106f}, {.081f, .097f},
                              {.083f, .086f}, {.083f, .070f}, {.080f, .059f}, {.066f, .049f}, {.018f, .027f}, {.004f, .019f},
                              {0, .010f}};
        for (Vec2 k : knots) section.push_back({k.x, k.y});
        section.push_back({0, 0});
        for (int i = std::size(knots) - 1; i >= 0; --i) section.push_back({knots[i].x, -knots[i].y});
    }

    // Plan of the rail back. The upstream end eases away from the lane.
    float offset(float x) const {
        float t = saturate((x - (noseX - 7.62f)) / 7.62f);
        return -flare * t * t;
    }
    Vec3 heading(float x) const { return normalize(Vec3{.02f, offset(x + .01f) - offset(x - .01f), 0}); }
    Mat4 station(float x, float z = 0) const {
        Vec3 d = heading(x);
        return Mat4::from_basis(d, cross(Z, d), Z, {x, offset(x), z});
    }
    float railZ() const { return railTop - .5f * railH; }
    float postX(int i) const { return noseX - 1.02f - i * spacing; }

    void bolt_prototype() {
        Prototype p;
        p.name = "Button-head splice bolt";
        Fab f{p.meshes.emplace_back(), hardware};
        const float dome[][2] = {{.0165f, 0}, {.0165f, .0035f}, {.0140f, .0075f}, {.0085f, .0100f}, {.0010f, .0110f}};
        for (int i = 0; i + 1 < 5; ++i) f.rod(Z * dome[i][1], Z * (dome[i + 1][1] + .0004f), dome[i][0], zinc, 18, dome[i + 1][0]);
        out.instances.emplace_back().prototype_index = out.add_prototype(std::move(p));
        bolts = out.instances.size() - 1;
    }
    void bolt(Vec3 p, Vec3 n, float size = 1) {
        InstanceState st;
        float age = value_noise(p * 7 + road.phase) * env.weathering;
        st.tint_scale = lerp(Vec3(1), {.62f, .38f, .24f}, age * age);
        if (age > .60f) st.material_override = rust;
        out.instances[bolts].add(along(p, n) * Mat4::scale(size), st);
    }

    Vec4 zinc_tone(Vec3 p, float splice, float front) const {
        float broad = fbm(road.phase + p * Vec3{.9f, .9f, 2.4f}, 4), fine = gradient_noise(road.phase + p * 17);
        float wear = env.weathering;
        Vec3 rgb = Vec3{.335f, .348f, .355f} * (1 + .13f * broad + .05f * fine);
        // White zinc bloom, road film along the lower corrugation, iron at the laps.
        float bloom = smoothstep(.12f, .45f, broad) * wear;
        rgb = lerp(rgb, {.40f, .405f, .395f}, .35f * bloom);
        float film = smoothstep(railZ() + .05f, railZ() - .16f, p.z + .04f * broad);
        rgb = lerp(rgb, {.135f, .122f, .102f}, (.20f + .28f * film) * wear);
        float run = smoothstep(.12f, .55f, gradient_noise(road.phase + p * Vec3{26, 1, 1.6f}));
        rgb = lerp(rgb, {.17f, .079f, .033f}, splice * wear * (.12f + .55f * run));
        if (front > 0) {
            // Sideswipes skim the two crests.
            for (int k = 0; k < 5; ++k) {
                Rng r(seed.child("swipe", k));
                float x0 = r.range(-half, half - 4), len = r.range(.6f, 2.4f), crest = r.chance(.5f) ? .078f : -.078f;
                float t = (p.x - x0) / len, band = smoothstep(.030f, .008f, std::abs(p.z - railZ() - crest));
                float skim = band * smoothstep(0, .2f, t) * smoothstep(1, .6f, t) * saturate(.6f + 1.4f * gradient_noise(p * Vec3{5, 1, 90}));
                rgb = lerp(rgb, k % 2 ? Vec3{.05f, .05f, .052f} : Vec3{.43f, .43f, .42f}, .65f * skim * wear);
            }
        }
        float soot = 1 - .75f * env.burn_severity;
        return {rgb.x * soot, rgb.y * soot, rgb.z * soot, 1.05f * rgb.y * soot};
    }

    // One rolled length with real sheet thickness, from station a to b.
    void beam(Mesh& m, float a, float b, float proud) {
        int n = std::max(2, int((b - a) / .045f)), k = section.size();
        Rng dent(seed.child("dent"));
        float hit = lerpf(-.55f * half, .1f * half, dent.uniform()), depth = .012f + .05f * env.wind_damage;
        for (float face : {1.f, -1.f}) {
            Mesh s;
            s.default_material = steel;
            s.default_part = rail;
            for (int i = 0; i <= n; ++i)
                for (int j = 0; j < k; ++j) {
                    float x = lerpf(a, b, float(i) / n);
                    Vec2 p = section[j], t = section[std::min(j + 1, k - 1)] - section[std::max(j - 1, 0)];
                    t = t / length(t);
                    Vec2 q = p + Vec2{-t.y, t.x} * (face > 0 ? .0028f : 0.f);
                    // A minor strike flattens the crests over half a meter.
                    float bow = std::exp(-square((x - hit) / .22f)) * smoothstep(-.12f, .10f, p.y);
                    q.x = q.x * (1 - 4 * depth * bow) - depth * bow;
                    Vec3 at = station(x, railZ()).transform_point({0, q.x + proud, q.y});
                    s.positions.push_back(at);
                    s.uvs.push_back({});
                    s.vertex_albedo.push_back(zinc_tone(at, std::max(smoothstep(.36f, .02f, x - a), smoothstep(.36f, .02f, b - x)), face));
                }
            for (int i = 0; i < n; ++i)
                for (int j = 0; j + 1 < k; ++j) {
                    uint32_t c = i * k + j, d = c + 1, e = d + k, g = c + k;
                    if (face > 0) s.indices.insert(s.indices.end(), {c, e, g, c, d, e});
                    else s.indices.insert(s.indices.end(), {c, g, e, c, e, d});
                }
            append_mesh(m, s);
        }
        // Sheared edges close the sheet along the top, bottom and laps.
        Mesh rim;
        rim.default_material = steel;
        rim.default_part = rail;
        auto edge = [&](Vec3 p, Vec3 q, Vec3 r, Vec3 t) {
            uint32_t c = rim.positions.size();
            for (Vec3 v : {p, q, r, t}) {
                rim.positions.push_back(v);
                rim.uvs.push_back({});
                rim.vertex_albedo.push_back(zinc_tone(v, 0, 0) * .8f);
            }
            rim.indices.insert(rim.indices.end(), {c, c + 1, c + 2, c, c + 2, c + 3, c, c + 2, c + 1, c, c + 3, c + 2});
        };
        size_t shell = 2 * size_t(n + 1) * k, base = m.positions.size() - shell, back = base + shell / 2;
        for (int i = 0; i < n; ++i)
            for (int j : {0, k - 1}) edge(m.positions[base + i * k + j], m.positions[base + (i + 1) * k + j],
                                          m.positions[back + (i + 1) * k + j], m.positions[back + i * k + j]);
        for (int i : {0, n})
            for (int j = 0; j + 1 < k; ++j) edge(m.positions[base + i * k + j], m.positions[base + i * k + j + 1],
                                                 m.positions[back + i * k + j + 1], m.positions[back + i * k + j]);
        append_mesh(m, rim);
    }
    static float square(float x) { return x * x; }

    void rail_run() {
        auto& m = out.meshes.emplace_back();
        m.name = "Lapped W-beam lengths";
        // Laps fall midway between posts. Each panel overlaps the next downstream.
        float end = noseX - .55f, first = postX(2) + .5f * spacing + .159f;
        std::vector<float> cuts{end};
        for (float x = first; x > tailX + .4f; x -= 2 * spacing) cuts.push_back(x);
        cuts.push_back(tailX);
        for (size_t i = 0; i + 1 < cuts.size(); ++i) {
            float b = cuts[i], a = cuts[i + 1] - (i + 2 < cuts.size() ? .318f : 0);
            beam(m, a, b, i % 2 ? .0032f : 0);
        }
        for (size_t i = 1; i + 1 < cuts.size(); ++i)
            for (float dx : {-.052f, -.266f})
                for (float z : {.118f, .038f, -.038f, -.118f}) {
                    float x = cuts[i] + dx;
                    float y = std::abs(z) > .1f ? .045f : .042f;
                    Vec3 n = station(x).transform_vector({0, .78f, std::copysign(std::abs(z) > .1f ? .62f : -.62f, z)});
                    bolt(station(x, railZ()).transform_point({0, y + .004f, z}), n, .95f);
                }
    }

    void post_line() {
        auto& m = out.meshes.emplace_back();
        m.name = "Posts and blockouts";
        for (int i = 0; i < posts; ++i) {
            Rng r(seed.child("post", i));
            float lean = r.range(-.012f, .012f) * (1 + 6 * env.wind_damage), rock = r.range(-.010f, .010f), high = r.range(-.012f, .010f);
            float tint = r.range(-.25f, .25f), twist = r.range(-.02f, .02f);
            float x = postX(i);
            Fab f = Fab{m, post}.turn(station(x));
            Fab p = f.at({0, -.205f - .076f, 0}).turn(Mat4::rotation_x(lean) * Mat4::rotation_y(rock));
            float top = railTop + .012f + high;
            p.wide_flange({0, 0, i ? -1.02f : .03f}, {0, 0, top}, .150f, .100f, .0055f, .0048f, shape, Y);
            Fab b{m, block, f.xf * Mat4::translation({0, -.103f, railZ() + .004f}) * Mat4::rotation_y(twist)};
            b.box({}, {.146f, .196f, .356f}, timber, .005f, tint);
            // Guardrail bolt through rail, block and flange with a rectangular washer.
            Vec3 face = station(x, railZ()).transform_point({0, .004f, 0});
            bolt(face, station(x).transform_vector(Y), 1.15f);
            Fab w{m, hardware, f.xf};
            w.rod({.028f, -.205f - .008f, railZ()}, {.028f, -.205f - .030f, railZ()}, .015f, zinc, 6);
            for (float z : {-.10f, .10f}) w.rod({-.028f, -.205f - .006f, railZ() + z}, {-.028f, -.205f - .016f, railZ() + z}, .010f, zinc, 6);
            if (i % 2 == 0 && i > 1) {
                Fab d{m, reflector, f.xf * Mat4::translation({0, -.10f, railZ() + .184f})};
                d.box({0, 0, .006f}, {.09f, .06f, .010f}, shape, .002f);
                d.box({0, 0, .055f}, {.006f, .085f, .095f}, shape, .001f);
                for (float s : {-1.f, 1.f}) d.box({s * .0052f, 0, .058f}, {.005f, .076f, .076f}, amber, .001f);
            }
        }
    }

    // Convex clip against dot(n, p) <= d.
    static std::vector<Vec2> clip(const std::vector<Vec2>& ring, Vec2 n, float d) {
        std::vector<Vec2> kept;
        for (size_t i = 0; i < ring.size(); ++i) {
            Vec2 a = ring[i], b = ring[(i + 1) % ring.size()];
            float u = dot(n, a) - d, v = dot(n, b) - d;
            if (u <= 0) kept.push_back(a);
            if ((u < 0 && v > 0) || (u > 0 && v < 0)) kept.push_back(a + (b - a) * (u / (u - v)));
        }
        return kept;
    }

    void impact_head() {
        auto& m = out.meshes.emplace_back();
        m.name = "Extruder terminal";
        auto xf = station(noseX - .02f);
        Fab f{m, terminal, xf};
        float zc = railZ(), yc = .045f;
        // Impact plate, returned lips and gussets behind it.
        constexpr float wide = .46f, high = .56f;
        f.box({0, yc, zc}, {.016f, wide, high}, steel, .003f);
        for (float s : {-1.f, 1.f}) {
            f.box({-.030f, yc + s * (.5f * wide - .004f), zc}, {.050f, .008f, high}, steel, .002f);
            f.box({-.030f, yc, zc + s * (.5f * high - .004f)}, {.050f, wide, .008f}, steel, .002f);
            Fab g{m, terminal, xf * Mat4::translation({-.008f, yc + s * .075f, zc}) * Mat4::from_basis(-X, Z, Y, {})};
            g.prism({{0, -.24f}, {.10f, -.24f}, {.42f, -.17f}, {.42f, .17f}, {.10f, .24f}, {0, .24f}}, -.004f, .004f, steel);
        }
        // Feeder chute squeezes the rail before the deflector throws it aside.
        for (float s : {-1.f, 1.f}) {
            f.box({-.62f, yc, zc + s * .172f}, {1.10f, .150f, .009f}, steel, .002f);
            f.box({-.62f, yc + s * .073f, zc + .1f}, {1.10f, .007f, .055f}, steel, .002f);
            f.box({-.62f, yc + s * .073f, zc - .1f}, {1.10f, .007f, .055f}, steel, .002f);
        }
        for (float x : {-.18f, -.50f, -.82f, -1.12f}) {
            for (float s : {-1.f, 1.f}) f.box({x, yc + s * .080f, zc}, {.045f, .010f, .365f}, steel, .002f);
        }
        f.box({-.26f, yc - .13f, zc}, {.34f, .010f, .30f}, steel, .003f);
        // Clipping both limbs at the centerline gives mitered chevrons.
        Fab s{m, sheeting, xf * Mat4::translation({.0095f, yc, zc}) * Mat4::from_basis(Y, Z, X, {})};
        std::vector<Vec2> plate{{-.5f * wide + .012f, -.5f * high + .012f}, {.5f * wide - .012f, -.5f * high + .012f},
                                {.5f * wide - .012f, .5f * high - .012f}, {-.5f * wide + .012f, .5f * high - .012f}};
        s.prism(plate, 0, .0015f, yellow);
        constexpr float pitch = .165f;
        const float r = std::sqrt(.5f);
        for (float side : {-1.f, 1.f})
            for (int k = -4; k <= 4; ++k) {
                Vec2 n{side * r, r};
                auto ring = clip(plate, {-side, 0}, 0);
                ring = clip(clip(ring, n, (k + .5f) * pitch), n * -1.f, -k * pitch);
                if (ring.size() > 2) s.prism(ring, .0024f, .0024f, black);
            }
        // Sheeting wraps onto the traffic-side cheek, where stripes slope down to the lane.
        float cheekY = yc + .5f * wide - .004f;
        f.box({-.225f, cheekY, zc}, {.41f, .008f, .40f}, steel, .003f);
        Fab w{m, sheeting, xf * Mat4::translation({-.225f, cheekY + .0055f, zc}) * Mat4::from_basis(-X, Z, Y, {})};
        std::vector<Vec2> cheek{{-.195f, -.19f}, {.195f, -.19f}, {.195f, .19f}, {-.195f, .19f}};
        w.prism(cheek, 0, .0015f, yellow);
        for (int k = -3; k <= 3; ++k) {
            auto ring = clip(clip(cheek, {r, r}, (k + .5f) * .15f), {-r, -r}, -k * .15f);
            if (ring.size() > 2) w.prism(ring, .0024f, .0024f, black);
        }
        f.box({-.030f, yc, zc + .5f * high + .002f}, {.050f, wide - .01f, .003f}, yellow, .001f);
        // Breakaway first post, ground strut and anchor cable.
        Vec3 a = station(postX(0)).transform_point({0, -.281f, 0}), b = station(postX(1)).transform_point({0, -.281f, 0});
        Fab g{m, terminal};
        for (Vec3 p : {a, b}) {
            g.box({p.x, p.y, -.38f}, {.152f, .20f, .94f}, shape, .004f);
            g.box({p.x, p.y, .080f}, {.20f, .26f, .014f}, shape, .003f);
            for (float s : {-1.f, 1.f})
                for (float e : {-1.f, 1.f}) bolt({p.x + s * .078f, p.y + e * .10f, .087f}, Z, .95f);
        }
        Vec3 u = normalize(b - a);
        g.bar(a + Vec3{0, .12f, .045f} + u * .06f, b + Vec3{0, .12f, .045f} - u * .06f, {.052f, .075f}, shape);
        Fab c{m, hardware};
        Vec3 low = a + Vec3{.02f, .02f, .16f}, hook = station(postX(1) + .18f, railZ()).transform_point({0, -.035f, -.02f});
        c.pipe({low + (low - hook) * .06f, low, lerp(low, hook, .5f) - Z * .008f, hook}, .0125f, zinc, 12);
        c.rod(low + normalize(low - hook) * .02f, low + normalize(low - hook) * .06f, .024f, zinc, 6);
        c.box(low + normalize(low - hook) * .012f, {.014f, .16f, .16f}, zinc, .003f);
        c.box(station(postX(1) + .30f, railZ()).transform_point({0, -.030f, 0}), {.42f, .022f, .13f}, zinc, .004f);
    }

    void surroundings() {
        auto m = field({-half, paveY}, {half, laneY}, .06f, tar, paving, [&](float x, float y, float& z) {
            float n = fbm(road.phase + Vec3{x, y, 0} * 2.1f, 4);
            // The unsupported pavement edge ravels into the shoulder stone.
            z = feather(std::min(half - std::abs(x), laneY - y)) - .035f * smoothstep(.11f, .0f, y - paveY + .10f * n);
            float mid = std::abs(y - edgeY - 1.8f);
            float track = std::exp(-square((mid - .88f) / .27f)), oil = std::exp(-square(mid / .24f));
            Vec4 c = road.tone(x, y, track, oil * .8f, smoothstep(half - .5f, half, std::abs(x)));
            float dust = smoothstep(paveY + 1.1f, paveY + .1f, y + .6f * n) * saturate(.6f + n);
            return c * (1 - .7f * dust) + Vec4{.122f, .107f, .086f, .16f} * (.7f * dust * (1 - .3f * env.moisture));
        });
        m.name = "Paved shoulder and travel lane";
        out.meshes.push_back(std::move(m));
        auto& bed = out.meshes.emplace_back();
        bed.name = "Shoulder course";
        Fab{bed, paving}.box({0, .5f * (paveY + .15f + laneY), -.13f}, {2 * half, laneY - paveY - .15f, .24f}, tar, 0);
        auto& marks = out.meshes.emplace_back();
        marks.name = "Median edge line";
        float worn = .2f + .6f * env.weathering;
        line_marking(marks, road, {-half, edgeY}, {half, edgeY}, .15f, yellowPaint, paint, marking, worn);
        for (float x = -half + 1.6f; x < half - 1; x += 7.6f)
            line_marking(marks, road, {x, edgeY + 3.65f}, {std::min(half, x + 3.05f), edgeY + 3.65f}, .13f, whitePaint, paint, marking, worn);

        auto back = [&](float x) { return -.82f + offset(x); };
        auto g = field({-half - .3f, -1.75f - flare}, {half + .3f, paveY + .18f}, .05f, gravel, ground, [&](float x, float y, float& z) {
            float n = fbm(road.phase + Vec3{x, y, 0} * 1.5f, 4);
            float edge = std::max(back(x) - y, std::abs(x) - half - .02f) + .55f * n;
            z = .010f - .06f * smoothstep(-.14f, .2f, edge) + .012f * n - .012f * smoothstep(paveY - .1f, paveY + .1f, y);
            float k = (1 + .5f * n) * (1 - .35f * env.moisture) * (1 - .7f * env.burn_severity);
            return Vec4{.165f * k, .145f * k, .118f * k, .20f * k};
        });
        g.name = "Gravel shoulder";
        out.meshes.push_back(std::move(g));
        stones(out, seed.child("stones"), ground, env, {-half - .2f, -1.7f - flare}, {half + .2f, 2.2f}, 520, {.003f, .021f},
               [&](float x, float y) {
                   if (y > paveY) return .07f * smoothstep(paveY + .9f, paveY, y);
                   return smoothstep(back(x) - .6f, back(x) - .05f, y);
               });
        verge(out, seed.child("sod"), sod, env, {-half - .4f, -2.5f - flare}, {half + .4f, .45f}, 34, [&](float x, float y) {
            float d = back(x) - y;
            // Mowers cannot reach the post line, where taller tufts survive.
            float shelter = std::exp(-square((y - offset(x) + .28f) / .13f));
            return std::max(.30f * shelter, d < -.5f ? .02f : smoothstep(-.12f, .35f, d) * smoothstep(1.62f, 1.15f, d));
        });
    }

    void build() {
        bolt_prototype();
        surroundings();
        rail_run();
        post_line();
        impact_head();
        CutoutVolume bed;
        bed.center = {0, .5f * (paveY + laneY), 0};
        bed.half_extents = {half + 1.6f, .5f * (laneY - paveY), 1};
        bed.blend_width = 2.4f;
        bed.surface_material = mat_id(B::AsphaltWeathered);
        out.cutouts.push_back(bed);
        inspection_site(out.terrain_hint, 34, 17, .4f);
        weather(out, env, seed);
        out.estimated_mass_kg = 2 * half * 10.8 + posts * (22.5 + 6.5) + 95 + (laneY - paveY) * 2 * half * .24 * 2300;
    }
};

bool generate_asset(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out.asset_name = "w_beam_steel_guardrail_run";
    out.category = "structure.road";
    Guardrail(out, seed, params, env).build();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("w_beam_steel_guardrail_run", "structure.road",
                    "Galvanized W-beam guardrail with blocked-out steel posts and a chevron-faced impact terminal", generate_asset)
