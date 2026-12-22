#include "sierra/geom_ops.hpp"
#include "sierra/plugin.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <utility>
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

// Centerlines of highway-gothic characters on a unit cap height. M and L take
// a point. A takes center, radii, start and end angle in degrees.
struct Glyph {
    char c;
    float width;
    const char* path;
};
constexpr Glyph glyphs[] = {
    {'A', .86f, "M .06 0 L .43 .95 L .80 0 M .2 .27 L .66 .27"},
    {'C', .78f, "A .43 .5 .345 .415 48 312"},
    {'D', .80f, "M .085 0 L .085 1 M .085 .915 L .34 .915 A .34 .5 .37 .415 90 -90 L .085 .085"},
    {'E', .62f, "M .085 0 L .085 1 M .085 .915 L .62 .915 M .085 .505 L .55 .505 M .085 .085 L .62 .085"},
    {'F', .60f, "M .085 0 L .085 1 M .085 .915 L .60 .915 M .085 .485 L .53 .485"},
    {'G', .82f, "A .43 .5 .345 .415 50 352 L .46 .44"},
    {'H', .80f, "M .085 0 L .085 1 M .715 0 L .715 1 M .085 .5 L .715 .5"},
    {'I', .17f, "M .085 0 L .085 1"},
    {'L', .60f, "M .085 1 L .085 0 M .085 .085 L .60 .085"},
    {'N', .80f, "M .085 0 L .085 1 M .715 0 L .715 1 M .10 .93 L .70 .07"},
    {'O', .86f, "A .43 .5 .345 .415 0 360"},
    {'P', .70f, "M .085 0 L .085 1 M .085 .915 L .39 .915 A .39 .69 .225 .225 90 -90 L .085 .465"},
    {'R', .74f, "M .085 0 L .085 1 M .085 .915 L .39 .915 A .39 .69 .225 .225 90 -90 L .085 .465 M .36 .47 L .65 0"},
    {'S', .70f, "A .35 .705 .255 .21 30 270 A .35 .29 .265 .205 90 -150"},
    {'T', .74f, "M .37 0 L .37 1 M 0 .915 L .74 .915"},
    {'U', .78f, "M .085 1 L .085 .38 A .39 .38 .305 .295 180 360 L .695 1"},
    {'X', .76f, "M .07 0 L .69 1 M .07 1 L .69 0"},
    {'Y', .78f, "M .05 1 L .39 .45 L .73 1 M .39 .5 L .39 0"},
    {'Z', .70f, "M .06 .915 L .60 .915 L .10 .085 L .66 .085"},
    {'0', .74f, "A .37 .5 .285 .415 0 360"},
    {'1', .42f, "M .30 0 L .30 1 M .30 .92 L .06 .76"},
    {'2', .70f, "A .35 .67 .26 .245 165 -28 L .10 .085 M .05 .085 L .66 .085"},
    {'4', .74f, "M .53 0 L .53 1 M .53 .93 L .10 .30 M .03 .27 L .70 .27"},
    {'8', .70f, "A .35 .715 .225 .20 0 360 A .35 .295 .265 .21 0 360"},
    {'a', .69f, "A .335 .355 .25 .27 0 360 M .60 .72 L .60 0"},
    {'d', .69f, "A .335 .355 .25 .27 0 360 M .60 1 L .60 0"},
    {'e', .66f, "M .10 .36 L .57 .36 A .335 .355 .25 .27 2 312"},
    {'i', .17f, "M .085 0 L .085 .72 M .085 .84 L .085 1"},
    {'l', .17f, "M .085 0 L .085 1"},
    {'n', .65f, "M .085 0 L .085 .72 M .085 .40 A .325 .39 .24 .24 180 0 L .565 0"},
    {'o', .67f, "A .335 .355 .25 .27 0 360"},
    {'r', .44f, "M .085 0 L .085 .72 M .085 .40 A .335 .40 .25 .235 178 72"},
    {'s', .54f, "A .27 .495 .185 .135 30 270 A .27 .215 .195 .145 90 -150"},
    {'t', .42f, "M .2 .95 L .2 .22 A .335 .22 .135 .135 180 285 M .02 .635 L .40 .635"},
    {'v', .60f, "M .045 .72 L .30 .07 L .555 .72"},
};

const Glyph* glyph(char c) {
    for (auto& g : glyphs)
        if (g.c == c) return &g;
    return nullptr;
}

float text_width(const char* s, float cap) {
    float w = -.2f;
    for (; *s; ++s) {
        auto g = glyph(*s);
        w += g ? g->width + .2f : .42f;
    }
    return w * cap;
}

// Flat sheeting drawn in local XY at height z above the panel.
struct Sheeting {
    Fab fab;
    Mat ink;
    float z = .002f;

    Sheeting with(Mat other, float height) const { return {fab, other, height}; }

    void ribbon(const std::vector<Vec2>& p, float half) const {
        Mesh s;
        s.default_material = ink;
        s.default_part = fab.part;
        for (size_t i = 0; i < p.size(); ++i) {
            Vec2 a = i ? p[i] - p[i - 1] : p[1] - p[0], b = i + 1 < p.size() ? p[i + 1] - p[i] : a;
            a = a / length(a), b = b / length(b);
            Vec2 t = a + b;
            t = t / std::max(1e-4f, length(t));
            Vec2 n{-t.y, t.x};
            // Miter joint, limited on the sharp apexes of A, N and V.
            float reach = half / std::max(.55f, dot(n, Vec2{-a.y, a.x}));
            for (float side : {1.f, -1.f}) {
                Vec2 q = p[i] + n * (side * reach);
                s.positions.push_back({q.x, q.y, z});
            }
            if (!i) continue;
            uint32_t k = 2 * i;
            s.indices.insert(s.indices.end(), {k - 2, k - 1, k + 1, k - 2, k + 1, k});
        }
        fab.add(s);
    }

    void text(Vec2 origin, float cap, const char* s, float weight = .085f) const {
        for (; *s; ++s) {
            auto g = glyph(*s);
            if (!g) {
                origin.x += .42f * cap;
                continue;
            }
            std::vector<Vec2> stroke;
            auto flush = [&] {
                if (stroke.size() > 1) ribbon(stroke, weight * cap);
                stroke.clear();
            };
            auto push = [&](float x, float y) {
                Vec2 q = origin + Vec2{x, y} * cap;
                if (stroke.empty() || length(q - stroke.back()) > .012f * cap) stroke.push_back(q);
            };
            for (const char* q = g->path; *q;) {
                char op = *q++;
                if (op == ' ') continue;
                float v[6]{};
                for (int i = 0; i < (op == 'A' ? 6 : 2); ++i) {
                    char* next;
                    v[i] = std::strtof(q, &next);
                    q = next;
                }
                if (op == 'M') flush();
                if (op != 'A') {
                    push(v[0], v[1]);
                    continue;
                }
                int n = std::max(4, int(std::abs(v[5] - v[4]) / 12));
                for (int i = 0; i <= n; ++i) {
                    float t = deg_to_rad(lerpf(v[4], v[5], float(i) / n));
                    push(v[0] + v[2] * std::cos(t), v[1] + v[3] * std::sin(t));
                }
            }
            flush();
            origin.x += (g->width + .2f) * cap;
        }
    }
    void centered(Vec2 c, float cap, const char* s, float weight = .085f) const {
        text({c.x - .5f * text_width(s, cap), c.y - .5f * cap}, cap, s, weight);
    }

    static std::vector<Vec2> rounded(Vec2 lo, Vec2 hi, float r) {
        std::vector<Vec2> ring;
        const Vec2 c[] = {{hi.x - r, lo.y + r}, {hi.x - r, hi.y - r}, {lo.x + r, hi.y - r}, {lo.x + r, lo.y + r}};
        for (int k = 0; k < 4; ++k)
            for (int i = 0; i <= 6; ++i) {
                float t = (k - 1 + i / 6.f) * kPi * .5f;
                ring.push_back(c[k] + Vec2{std::cos(t), std::sin(t)} * r);
            }
        return ring;
    }
    void fill(const std::vector<Vec2>& ring) const { fab.prism(ring, z, z, ink); }
    void border(Vec2 lo, Vec2 hi, float r, float width) const {
        auto a = rounded(lo, hi, r), b = rounded(lo + Vec2(width), hi - Vec2(width), std::max(.004f, r - width));
        Mesh s;
        s.default_material = ink;
        s.default_part = fab.part;
        uint32_t n = a.size();
        for (uint32_t i = 0; i < n; ++i) {
            s.positions.push_back({a[i].x, a[i].y, z});
            s.positions.push_back({b[i].x, b[i].y, z});
            uint32_t j = (i + 1) % n;
            s.indices.insert(s.indices.end(), {2 * i, 2 * j, 2 * j + 1, 2 * i, 2 * j + 1, 2 * i + 1});
        }
        fab.add(s);
    }
    // Lane-assignment arrow, tail at `p`, pointing along `angle` from +X.
    void arrow(Vec2 p, float len, float angle) const {
        Vec2 d{std::cos(angle), std::sin(angle)}, n{-d.y, d.x};
        auto at = [&](float u, float v) { return p + d * (u * len) + n * (v * len); };
        fill({at(0, -.10f), at(.62f, -.10f), at(.62f, .10f), at(0, .10f)});
        fill({at(.45f, -.42f), at(1, 0), at(.56f, 0), at(.42f, -.22f)});
        fill({at(1, 0), at(.45f, .42f), at(.42f, .22f), at(.56f, 0)});
    }
};

// Traffic runs toward -Y, so sign legends face +Y and read along -X.
struct Gantry {
    AssetGeometry& out;
    Seed seed;
    const EnvState& env;
    float half, top, laneHalf = 5.4f, roadHalf, run = 6.5f;
    float zLow, zHigh, postX, deck;
    float signHalf; // Signs stay over their lanes when the truss is lengthened.
    static constexpr float chordY = .6f, chordR = .057f, postY = .80f, postR = .137f, pierTop = .92f;

    PartId paving = out.register_part("Asphalt carriageway", "ground.asphalt");
    PartId marking = out.register_part("Lane markings", "ground.road_marking");
    PartId pier = out.register_part("Pedestals and median barrier", "structure.concrete");
    PartId ground = out.register_part("Gravel margin", "ground.gravel");
    PartId sod = out.register_part("Verge grass", "vegetation.grass");
    PartId post = out.register_part("End frames", "structure.frame");
    PartId truss = out.register_part("Box truss", "structure.truss");
    PartId hardware = out.register_part("Anchors and splice bolts", "structure.hardware");
    PartId board = out.register_part("Guide sign panels", "structure.sign");
    PartId legend = out.register_part("Sign legend", "structure.signage");
    PartId walk = out.register_part("Service walkway", "structure.walkway");
    PartId lamp = out.register_part("Sign luminaires", "structure.lighting");
    PartId service = out.register_part("Electrical service", "structure.electrical");

    Mat steel = finish(out, env, B::GalvanizedSteel, "hot_dip_galvanized", {.33f, .345f, .355f}, .36f, .47f, .55f, 0,
                       D::CorrugatedMetal);
    Mat mill = finish(out, env, B::GalvanizedSteel, "mill_aluminum", {.42f, .425f, .42f}, .45f, .42f, .7f);
    Mat green = finish(out, env, B::DefaultNeutral, "guide_sign_green", {.006f, .112f, .058f}, .36f, .42f, 0, .22f);
    Mat white = finish(out, env, B::DefaultNeutral, "legend_white", {.66f, .67f, .65f}, .68f, .42f, 0, .22f);
    Mat amber = finish(out, env, B::DefaultNeutral, "exit_only_yellow", {.66f, .37f, .018f}, .62f, .42f, 0, .22f);
    Mat black = finish(out, env, B::DefaultNeutral, "legend_black", {.014f, .014f, .015f}, .03f, .45f, 0, .1f);
    Mat blue = finish(out, env, B::DefaultNeutral, "route_blue", {.008f, .040f, .19f}, .30f, .42f, 0, .22f);
    Mat red = finish(out, env, B::DefaultNeutral, "route_red", {.36f, .012f, .018f}, .52f, .42f, 0, .22f);
    Mat cast = cement(out, env, "pedestal_concrete", {.245f, .232f, .203f}, .27f);
    Mat grout = cement(out, env, "leveling_grout", {.15f, .145f, .13f}, .18f);
    Mat tar = finish(out, env, B::AsphaltWeathered, "highway_asphalt", {.058f, .057f, .055f}, .08f, .88f, 0, 0,
                     D::AsphaltPaving);
    Mat paint = finish(out, env, B::DefaultNeutral, "road_paint", {.55f, .54f, .50f}, .57f, .68f);
    Mat housing = finish(out, env, B::GalvanizedSteel, "luminaire_housing", {.12f, .125f, .13f}, .15f, .5f, .3f);
    Mat lens = finish(out, env, B::DefaultNeutral, "luminaire_lens", {.36f, .38f, .38f}, .35f, .12f, 0, .8f);
    Mat gravel = mat_id(B::GravelRoad);

    size_t bolts = 0;
    Pavement road{Rng(seed.child("road")).unit_sphere() * 27, env};

    Gantry(AssetGeometry& asset, Seed root, const AssetParams& params, const EnvState& state)
        : out(asset), seed(root), env(state) {
        half = .5f * clampf(params.get_float("width", 16), 14.5f, 22);
        top = clampf(params.get_float("height", 7.5f), 7, 9);
        roadHalf = half - 1.1f;
        postX = half - .55f;
        signHalf = std::min(half, 8.f);
        zLow = top - 2.02f;
        zHigh = top - .86f;
        deck = top - 2.60f;
        out.meshes.reserve(32); // Fab keeps references into this vector.
    }

    Fab group(const char* name, PartId part) {
        auto& m = out.meshes.emplace_back();
        m.name = name;
        return {m, part};
    }

    void bolt_prototype() {
        Prototype p;
        p.name = "Heavy hex nut, washer and stud";
        Fab f{p.meshes.emplace_back(), hardware};
        f.rod({}, Z * .16f, 1, zinc, 16);
        f.rod(Z * .16f, Z * .95f, .82f, zinc, 6);
        f.rod(Z * .95f, Z * 1.75f, .46f, zinc, 10);
        out.instances.emplace_back().prototype_index = out.add_prototype(std::move(p));
        bolts = out.instances.size() - 1;
    }
    void bolt(Vec3 p, Vec3 n, float r) {
        InstanceState st;
        float age = value_noise(p * 9) * env.weathering;
        st.tint_scale = lerp(Vec3(1), {.7f, .5f, .36f}, age);
        out.instances[bolts].add(along(p, n) * Mat4::scale(r), st);
    }

    void carriageway() {
        auto m = field({-roadHalf, -run}, {roadHalf, run}, .055f, tar, paving, [&](float x, float y, float& z) {
            z = feather(run - std::abs(y));
            float track = 0, oil = 0;
            for (float lane : {-3.6f, 0.f, 3.6f}) {
                float d = std::abs(x - lane);
                track += std::exp(-square((d - .88f) / .27f));
                oil += std::exp(-square(d / .24f));
            }
            // Milled rumble strips run along both shoulders.
            float side = std::abs(std::abs(x) - laneHalf - .42f), beat = std::remainder(y, .305f);
            float mill = smoothstep(.21f, .17f, side) * smoothstep(.10f, .055f, std::abs(beat));
            z -= .010f * mill;
            Vec4 c = road.tone(x, y, track, oil * .8f, smoothstep(run - .9f, run, std::abs(y)));
            float dust = smoothstep(laneHalf + .5f, roadHalf, std::abs(x)) * (.5f + .5f * gradient_noise(road.phase + Vec3{x, y, 0} * 2));
            c = c * (1 - .55f * dust) + Vec4{.115f, .103f, .086f, .15f} * (.55f * dust);
            return c * (1 - .42f * mill);
        });
        m.name = "Three-lane carriageway";
        out.meshes.push_back(std::move(m));
        group("Pavement course", paving).box({0, 0, -.14f}, {2 * roadHalf, 2 * run, .28f}, tar, 0);

        auto& marks = out.meshes.emplace_back();
        marks.name = "Lane markings";
        float wear = .25f + .6f * env.weathering;
        line_marking(marks, road, {laneHalf, -run}, {laneHalf, run}, .15f, yellowPaint, paint, marking, wear * .8f);
        line_marking(marks, road, {-laneHalf, -run}, {-laneHalf, run}, .15f, whitePaint, paint, marking, wear * .8f);
        for (float y = -6; y < run - 1; y += 7.5f)
            line_marking(marks, road, {1.8f, y}, {1.8f, y + 3.05f}, .13f, whitePaint, paint, marking, wear);
        // Short wide dashes announce the dropped right lane.
        for (float y = -6.1f; y < run - .9f; y += 2.75f)
            line_marking(marks, road, {-1.8f, y}, {-1.8f, y + .92f}, .20f, whitePaint, paint, marking, wear);
        auto f = group("Raised pavement markers", marking);
        for (float y : {-1.35f, 6.f})
            for (float x : {1.8f}) f.box({x, y, roadZ + .009f}, {.10f, .10f, .018f}, white, .007f);
    }

    void barrier(Fab f, float y0, float y1) const {
        const std::vector<Vec2> shape{{-.305f, -.25f}, {.305f, -.25f}, {.305f, .075f}, {.178f, .255f}, {.121f, .795f},
                                      {.105f, .81f},   {-.105f, .81f}, {-.121f, .795f}, {-.178f, .255f}, {-.305f, .075f}};
        Fab g = f.turn(Mat4::from_basis(-X, Z, Y, {}));
        int n = std::max(1, int(std::lround((y1 - y0) / 1.5f)));
        for (int i = 0; i < n; ++i) {
            float a = lerpf(y0, y1, float(i) / n), b = lerpf(y0, y1, float(i + 1) / n);
            g.prism(shape, a + .004f, b - .004f, cast, .24f * value_noise({a * 3, f.xf.m[3], 2}) - .12f);
        }
    }

    void pedestals() {
        auto f = group("Pedestals and barrier", pier);
        for (float s : {-1.f, 1.f}) {
            Vec3 c{s * postX, 0, 0};
            float inner = roadHalf + .02f, outer = half;
            Vec2 lo{s > 0 ? inner : -outer, -1.32f}, hi{s > 0 ? outer : -inner, 1.32f};
            Vec3 mid{.5f * (lo.x + hi.x), 0, 0};
            f.box({mid.x, 0, -.47f}, {hi.x - lo.x, 2.64f, 1.06f + .02f}, cast, .02f);
            f.box({mid.x, 0, .5f * (pierTop + .06f)}, {hi.x - lo.x, 2.64f, pierTop - .06f}, cast, .028f);
            // The barrier flares out to meet the pedestal face.
            float line = s * (roadHalf + .32f);
            for (float e : {-1.f, 1.f}) {
                barrier(f.at({line, 0, 0}), e > 0 ? 1.32f : -run, e > 0 ? run : -1.32f);
                for (float y : {2.6f, 5.4f}) {
                    f.box({line, e * y, .845f}, {.10f, .02f, .07f}, s > 0 ? amber : white, .004f);
                }
            }
            for (float y : {-postY, postY}) {
                f.box({c.x, y, pierTop + .018f}, {.66f, .66f, .04f}, grout, .012f);
            }
        }
    }

    void end_frames() {
        auto f = group("End frames", post);
        for (float s : {-1.f, 1.f}) {
            float x = s * postX, cap = zHigh + .28f;
            for (float y : {-postY, postY}) {
                Vec3 base{x, y, pierTop + .075f};
                f.box(base + Z * .02f, {.60f, .60f, .04f}, steel, .004f);
                f.rod(base, {x, y, cap}, postR, steel, 40);
                f.rod({x, y, cap}, {x, y, cap + .02f}, postR + .012f, steel, 40);
                for (int i = 0; i < 8; ++i) {
                    float a = kTwoPi * (i + .5f) / 8;
                    Vec3 d{std::cos(a), std::sin(a), 0};
                    // Stiffener fins taper from the base plate into the tube.
                    Mat4 fin = Mat4::from_basis(d, Z, cross(d, Z), base + d * (postR - .004f) + Z * .038f);
                    f.turn(fin).prism({{0, 0}, {.125f, 0}, {.125f, .025f}, {.02f, .23f}, {0, .23f}}, -.005f, .005f, steel);
                    float b = kTwoPi * i / 8;
                    Vec3 e{std::cos(b) * .235f, std::sin(b) * .235f, 0};
                    bolt(base + e + Z * .04f, Z, .027f);
                    f.rod(base + e - Z * .06f, base + e, .016f, zinc, 8);
                }
                f.box(base + Vec3{-s * (postR + .004f), 0, .42f}, {.02f, .14f, .20f}, steel, .004f);
            }
            for (float z : {2.35f, 3.95f}) f.rod({x, -postY, z}, {x, postY, z}, .057f, steel, 20);
            for (auto [z0, z1] : {std::pair{1.35f, 2.35f}, {2.35f, 3.95f}, {3.95f, zLow - .30f}}) {
                f.rod({x, -postY, z0}, {x, postY, z1}, .038f, steel, 16);
                f.rod({x, postY, z0}, {x, -postY, z1}, .038f, steel, 16);
                f.box({x, 0, .5f * (z0 + z1)}, {.012f, .22f, .22f}, steel, .002f);
            }
            // Saddle beams carry the chords between the posts.
            for (float z : {zLow - chordR - .115f, zHigh + chordR + .075f}) {
                float d = z < zLow ? .22f : .15f;
                f.wide_flange({x, -postY, z}, {x, postY, z}, d, .16f, .013f, .009f, steel, Z);
            }
            for (float y : {-chordY, chordY})
                for (float z : {zLow, zHigh}) {
                    std::vector<Vec3> u;
                    for (int i = 0; i <= 8; ++i) {
                        float a = kPi * i / 8, r = chordR + .012f;
                        float sign = z == zLow ? 1.f : -1.f;
                        u.push_back({x + .05f, y + r * std::cos(a), z + sign * r * std::sin(a)});
                    }
                    f.pipe(u, .010f, zinc, 8);
                }
        }
    }

    void box_truss() {
        auto f = group("Tubular box truss", truss);
        float reach = half - .12f;
        int bays = 2 * std::max(4, int(std::lround(reach / 1.32f)));
        auto node = [&](int i) { return lerpf(-reach + .14f, reach - .14f, float(i) / bays); };
        for (float y : {-chordY, chordY})
            for (float z : {zLow, zHigh}) {
                f.rod({-reach, y, z}, {reach, y, z}, chordR, steel, 28);
                for (float s : {-1.f, 1.f}) {
                    float x = s * reach * .36f;
                    for (float e : {-1.f, 1.f}) f.rod({x + e * .001f, y, z}, {x + e * .024f, y, z}, .125f, steel, 32);
                    for (int k = 0; k < 6; ++k) {
                        float a = kTwoPi * (k + .5f) / 6;
                        Vec3 p{0, y + .096f * std::cos(a), z + .096f * std::sin(a)};
                        bolt(p + X * (x + .024f), X, .015f);
                        bolt(p + X * (x - .024f), -X, .015f);
                    }
                    f.rod({s * reach, y, z}, {s * (reach + .012f), y, z}, chordR + .008f, steel, 28);
                }
            }
        for (int i = 0; i <= bays; ++i) {
            float x = node(i);
            for (float y : {-chordY, chordY}) {
                f.rod({x, y, zLow}, {x, y, zHigh}, .024f, steel, 12);
                if (i < bays) f.rod({x, y, i % 2 ? zHigh : zLow}, {node(i + 1), y, i % 2 ? zLow : zHigh}, .030f, steel, 14);
            }
            for (float z : {zLow, zHigh}) {
                f.rod({x, -chordY, z}, {x, chordY, z}, .024f, steel, 12);
                float e = (i + (z == zLow)) % 2 ? 1.f : -1.f;
                if (i < bays) f.rod({x, -e * chordY, z}, {node(i + 1), e * chordY, z}, .024f, steel, 12);
            }
            if (i % 2 == 0) f.rod({x, -chordY, zLow}, {x, chordY, zHigh}, .018f, steel, 10);
        }
    }

    // Local sign frame: origin at the lower-left corner as read by traffic.
    static Mat4 face(float left, float y, float z) { return Mat4::from_basis(-X, Z, Y, {left, y, z}); }

    // Extruded planks with a narrow reveal, clipped behind by Z-bars.
    Sheeting panel(Fab f, float left, float width, float z0, float height, Mat color, int planks) {
        Fab g = f.turn(face(left, signY, z0));
        for (int i = 0; i < planks; ++i) {
            float h = height / planks, tint = .10f * value_noise({left * 7, i * 1.7f, z0}) - .05f;
            g.box({width * .5f, (i + .5f) * h, -.004f}, {width, h - .0025f, .008f}, color, .001f, tint);
            for (float e : {.02f, .98f}) g.box({width * .5f, (i + e) * h, -.032f}, {width, .005f, .046f}, mill, 0);
            g.box({width * .5f, (i + .5f) * h, -.0100f}, {width - .004f, h - .004f, .003f}, mill, 0);
        }
        return {{f.m, legend, g.xf}, white, .0022f};
    }
    static constexpr float signY = 1.02f;

    void route_shield(const Sheeting& s, Vec2 c, float size, const char* number) const {
        auto outline = [&](float k) {
            std::vector<Vec2> p;
            const Vec2 right[] = {{0, -.5f},     {.14f, -.44f}, {.29f, -.32f}, {.41f, -.14f}, {.465f, .06f},
                                  {.45f, .23f},  {.37f, .46f},  {.26f, .425f}, {.13f, .425f}, {0, .47f}};
            for (Vec2 q : right) p.push_back(c + q * (size * k));
            for (int i = 8; i > 0; --i) p.push_back(c + Vec2{-right[i].x, right[i].y} * (size * k));
            return p;
        };
        s.fill(outline(1.04f));
        s.with(blue, .0032f).fill(outline(.95f));
        // The crown is clipped from the same outline.
        std::vector<Vec2> crown;
        for (Vec2 q : outline(.95f))
            if (q.y > c.y + .20f * size) crown.push_back(q);
        s.with(red, .0042f).fill(crown);
        s.with(white, .0050f).fill({c + Vec2{-.44f, .185f} * size, c + Vec2{.44f, .185f} * size,
                                    c + Vec2{.44f, .215f} * size, c + Vec2{-.44f, .215f} * size});
        s.with(white, .0055f).centered(c + Vec2{0, -.07f} * size, .39f * size, number, .092f);
    }

    void signs() {
        auto f = group("Guide sign panels", board);
        float z0 = top - 2.52f, h = 2.10f;
        float l1 = signHalf - 1.75f, w1 = l1 + 1.20f, l2 = -1.52f, w2 = signHalf - 1.42f - 1.52f;
        auto s = panel(f, l1, w1, z0, h, green, 7);
        s.border({.045f, .045f}, {w1 - .045f, h - .045f}, .20f, .040f);
        float word = text_width("EAST", .36f) + .32f + text_width("Riverton", .52f) + 1.12f;
        float x = .5f * (w1 - word);
        route_shield(s, {x + .42f, 1.43f}, .86f, "80");
        s.text({x + 1.12f, 1.24f}, .36f, "EAST");
        s.text({x + 1.12f + text_width("EAST", .36f) + .32f, 1.18f}, .52f, "Riverton");
        for (float lane : {3.6f, 0.f}) s.arrow({l1 - lane, .84f}, .64f, -.5f * kPi);

        auto e = panel(f, l2, w2, z0, h, green, 7);
        e.border({.045f, .045f}, {w2 - .045f, h - .045f}, .20f, .040f);
        e.centered({.5f * w2, 1.47f}, .46f, "Cedar Falls");
        float drop = l2 + 3.6f;
        auto yellow = e.with(amber, .0032f), ink = e.with(black, .0042f);
        yellow.fill(Sheeting::rounded({.16f, .15f}, {w2 - .16f, .95f}, .07f));
        ink.arrow({drop, .86f}, .62f, -.5f * kPi);
        ink.centered({.5f * (.16f + drop - .28f), .55f}, .36f, "EXIT");
        ink.centered({.5f * (w2 - .16f + drop + .28f), .55f}, .36f, "ONLY");

        float tab = 1.95f;
        auto t = panel(f, l2 - w2 + tab, tab, z0 + h + .012f, .41f, green, 1);
        t.border({.03f, .03f}, {tab - .03f, .38f}, .09f, .026f);
        t.centered({.5f * tab, .205f}, .21f, "EXIT 42");

        // Vertical sign supports hang from both front chords and carry the walkway.
        for (auto [a, b] : {std::pair{l1, l1 - w1}, {l2, l2 - w2}})
            for (int i = 0; i < 5; ++i) {
                float px = lerpf(a - .45f, b + .45f, i / 4.f);
                f.wide_flange({px, signY - .145f, z0 - .32f}, {px, signY - .145f, z0 + h - .03f}, .13f, .10f, .008f, .006f,
                              mill, Y);
                for (float z : {zLow, zHigh}) {
                    f.box({px, chordY + chordR + .075f, z}, {.12f, .19f, .10f}, steel, .004f);
                    f.box({px, chordY - chordR - .006f, z}, {.12f, .012f, .16f}, steel, .002f);
                    for (float dz : {-.066f, .066f}) bolt({px, chordY - chordR - .012f, z + dz}, -Y, .013f);
                }
                f.wide_flange({px, chordY - .02f, deck - .075f}, {px, deckY1 + .06f, deck - .075f}, .085f, .07f, .007f, .006f,
                              steel, Z);
                f.bar({px, signY - .10f, z0 + .10f}, {px, deckY1 - .05f, deck - .05f}, {.04f, .008f}, steel);
            }
    }
    static constexpr float deckY0 = 1.10f, deckY1 = 1.72f;

    void walkway() {
        auto f = group("Service walkway", walk);
        float a = -signHalf + 1.45f, b = signHalf - 1.75f;
        for (float y = deckY0; y <= deckY1 + .001f; y += .0344f)
            f.bar({a, y, deck - .016f}, {b, y, deck - .016f}, {.005f, .032f}, steel, Z, 0);
        for (float x = a; x <= b; x += .102f)
            f.bar({x, deckY0, deck - .004f}, {x, deckY1, deck - .004f}, {.006f, .006f}, steel, Z, 0);
        for (float y : {deckY0 - .02f, deckY1 + .02f}) f.box({.5f * (a + b), y, deck - .02f}, {b - a, .007f, .10f}, steel, .001f);
        // Safety rail in its folded traffic position, chained at each stanchion.
        for (float o : {0.f, .11f}) f.rod({a, deckY1 - .05f - o, deck + .045f}, {b, deckY1 - .05f - o, deck + .045f}, .017f, steel, 12);
        for (float x = a + .25f; x < b; x += 1.35f) {
            f.rod({x, deckY1 - .05f, deck + .03f}, {x + .95f, deckY1 - .16f, deck + .06f}, .014f, steel, 10);
            f.box({x, deckY1 - .03f, deck + .02f}, {.06f, .06f, .09f}, steel, .004f);
        }
        auto g = group("Sign luminaires", lamp);
        for (float x : {5.2f, 3.0f, .9f, -2.85f, -5.05f}) {
            x *= signHalf / 8;
            float reach = deckY1 + .92f;
            for (float o : {-.10f, .10f}) g.pipe({{x + o, deckY0 + .1f, deck - .05f}, {x + o, deckY1 + .3f, deck - .055f}, {x + o, reach, deck - .02f}}, .017f, steel);
            Fab h = g.at({x, reach + .02f, deck + .05f}).turn(Mat4::rotation_x(deg_to_rad(38)));
            h.box({0, 0, 0}, {.52f, .30f, .11f}, housing, .02f);
            h.box({0, 0, .058f}, {.45f, .24f, .012f}, lens, .004f);
            for (int i = -4; i <= 4; ++i) h.box({i * .05f, 0, -.066f}, {.006f, .24f, .03f}, housing, .001f);
            h.box({0, .17f, .05f}, {.54f, .012f, .16f}, housing, .002f);
        }
        auto e = group("Electrical service", service);
        float x = -postX, y = postY + postR;
        e.pipe({{x, y + .035f, -.3f}, {x, y + .035f, deck - .34f}, {x, y + .035f, deck - .26f}, {x + .05f, y + .06f, deck - .13f},
                {x + .18f, y + .11f, deck - .09f}, {x + 1.2f, y + .2f, deck - .09f}}, .021f, steel);
        for (float z = 1.4f; z < deck - .4f; z += .8f) e.box({x, y + .012f, z}, {.075f, .03f, .03f}, steel, .002f);
        e.box({x, y + .13f, 1.82f}, {.42f, .20f, .60f}, mill, .012f);
        e.box({x, y + .234f, 1.82f}, {.37f, .010f, .54f}, mill, .004f);
        e.box({x - .14f, y + .245f, 1.82f}, {.025f, .02f, .09f}, housing, .004f);
        for (float z : {1.62f, 2.02f}) e.rod({x + .19f, y + .236f, z - .04f}, {x + .19f, y + .236f, z + .04f}, .009f, zinc, 8);
        e.box({x, y + .241f, 1.94f}, {.14f, .004f, .10f}, amber, .001f);
    }

    void roadside() {
        for (float s : {-1.f, 1.f}) {
            float a = s * (roadHalf + .55f), b = s * (half + .55f);
            auto m = field({std::min(a, b), -run}, {std::max(a, b), run}, .06f, gravel, ground, [&](float x, float y, float& z) {
                float n = fbm(road.phase + Vec3{x, y, 0} * 1.7f, 3);
                float edge = std::abs(x) - half - .22f + .55f * n;
                z = .016f - .05f * smoothstep(-.12f, .16f, edge) + .006f * n;
                float g = 1 + .45f * n;
                return Vec4{.155f * g, .138f * g, .113f * g, .19f * g} * (1 - .35f * env.moisture);
            });
            m.name = "Gravel margin";
            out.meshes.push_back(std::move(m));
        }
        float lim = half + .75f;
        stones(out, seed.child("stones"), ground, env, {-lim, -run}, {lim, run}, 130, {.005f, .026f}, [&](float x, float y) {
            float d = std::abs(x);
            if (d < roadHalf) return .004f * smoothstep(laneHalf, roadHalf, d);
            return d > roadHalf + .64f && !(d < half && std::abs(y) < 1.33f) ? smoothstep(half + .7f, half, d) : 0.f;
        });
        verge(out, seed.child("sod"), sod, env, {-half - 1.0f, -run - .2f}, {half + 1.0f, run + .2f}, 26, [&](float x, float y) {
            float d = std::abs(x) - half;
            return d < 0 ? .04f * float(d > -.28f && std::abs(y) > 1.5f) : smoothstep(.02f, .35f, d) * smoothstep(1.05f, .7f, d);
        });
    }

    static float square(float x) { return x * x; }

    void build() {
        bolt_prototype();
        carriageway();
        pedestals();
        end_frames();
        box_truss();
        signs();
        walkway();
        roadside();
        // The cutout carries the paved bed a short way past the modeled markings.
        CutoutVolume bed;
        bed.half_extents = {roadHalf + .02f, run + 2.2f, 1};
        bed.blend_width = 1.2f;
        bed.surface_material = mat_id(B::AsphaltWeathered);
        out.cutouts.push_back(bed);
        inspection_site(out.terrain_hint, 40, 20, .46f * top);
        weather(out, env, seed);
        out.estimated_mass_kg = 6900 + 2 * (2.1 * 1.1 * 2.64 + 8 * .33) * 2350 + 4 * roadHalf * run * .28 * 2300;
    }
};

bool generate_asset(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out.asset_name = "overhead_highway_sign_gantry";
    out.category = "structure.road";
    Gantry(out, seed, params, env).build();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("overhead_highway_sign_gantry", "structure.road",
                    "Galvanized box-truss sign bridge with guide signs, walkway and three marked lanes", generate_asset)
