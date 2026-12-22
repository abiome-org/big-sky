#include "sierra/geom_ops.hpp"
#include "sierra/plugin.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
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

constexpr Mat rust = mat_id(B::RustedSteel);

// Drivers approach along -Y and pay on their left, so every booth stands on the
// +X side of the lane it serves. Overhead legends face +Y.
struct TollPlaza {
    AssetGeometry& out;
    Seed seed;
    const EnvState& env;
    int open; // Lane index showing the green arrow
    static constexpr float half = 7, run = 4.5f, deckZ = .20f, soffitZ = 5.18f, roofZ = 6.02f, roofY0 = -2.95f, roofY1 = 2.55f;
    static constexpr float island[] = {3.6f, -1.9f}, islandHalf = .95f, laneX[] = {.85f, -4.65f}, laneHalf = 1.8f;
    static constexpr float booth0 = deckZ + .02f, boothX = .60f, boothY = 1.16f, boothC = .30f, postR = .16f;

    PartId paving = out.register_part("Asphalt toll lanes", "ground.asphalt");
    PartId marking = out.register_part("Pavement markings", "ground.road_marking");
    PartId curb = out.register_part("Concrete islands", "structure.concrete");
    PartId nose = out.register_part("Striped bullnoses", "structure.barrier");
    PartId sod = out.register_part("Verge grass", "vegetation.grass");
    PartId cushion = out.register_part("Crash cushions", "structure.crash_terminal");
    PartId column = out.register_part("Canopy columns and brackets", "structure.column");
    PartId roof = out.register_part("Canopy roof and fascia", "structure.roof");
    PartId plant = out.register_part("Rooftop equipment", "structure.mechanical");
    PartId cabin = out.register_part("Booth shell", "building.booth");
    PartId glazing = out.register_part("Booth glazing", "building.glass");
    PartId inside = out.register_part("Booth interior", "building.interior");
    PartId signal = out.register_part("Lane status signals", "structure.signal");
    PartId sign = out.register_part("Overhead signs", "structure.sign");
    PartId gate = out.register_part("Barrier gates", "structure.gate");
    PartId reader = out.register_part("Payment and tag readers", "structure.electronics");

    Mat cast = cement(out, env, "island_concrete", {.245f, .232f, .203f}, .27f);
    Mat stainless = finish(out, env, B::GalvanizedSteel, "brushed_stainless", {.42f, .415f, .40f}, .46f, .33f, .85f);
    Mat frame = finish(out, env, B::GalvanizedSteel, "painted_frame", {.060f, .066f, .072f}, .09f, .42f, 0, .18f);
    Mat steel = finish(out, env, B::GalvanizedSteel, "canopy_steel", {.36f, .37f, .365f}, .42f, .46f, .1f, .12f);
    Mat facade = finish(out, env, B::StandingSeamSteel, "fascia_enamel", {.50f, .505f, .49f}, .55f, .40f, 0, .2f);
    Mat navy = finish(out, env, B::DefaultNeutral, "fascia_blue", {.012f, .058f, .125f}, .20f, .36f, 0, .25f);
    Mat metalRoof = finish(out, env, B::StandingSeamSteel, "seamed_roof", {.30f, .305f, .295f}, .34f, .46f, .1f, .08f,
                           D::MembraneRoof);
    Mat soffit = finish(out, env, B::DefaultNeutral, "soffit_panel", {.52f, .52f, .50f}, .56f, .5f, 0, .08f);
    Mat white = finish(out, env, B::DefaultNeutral, "legend_white", {.66f, .67f, .65f}, .68f, .4f, 0, .22f);
    Mat black = finish(out, env, B::DefaultNeutral, "signal_black", {.013f, .013f, .014f}, .03f, .55f, 0, .05f);
    Mat yellow = finish(out, env, B::DefaultNeutral, "safety_yellow", {.58f, .33f, .014f}, .58f, .42f, 0, .22f);
    Mat red = finish(out, env, B::DefaultNeutral, "gate_red", {.46f, .018f, .014f}, .52f, .4f, 0, .22f);
    Mat purple = finish(out, env, B::DefaultNeutral, "tag_lane_purple", {.115f, .016f, .16f}, .34f, .4f, 0, .22f);
    Mat green = finish(out, env, B::DefaultNeutral, "cash_lane_green", {.006f, .112f, .058f}, .36f, .4f, 0, .22f);
    Mat ledGreen = finish(out, env, B::DefaultNeutral, "led_green", {.09f, .95f, .30f}, .10f, .3f);
    Mat ledRed = finish(out, env, B::DefaultNeutral, "led_red", {.95f, .045f, .03f}, .10f, .3f);
    Mat lampFace = finish(out, env, B::DefaultNeutral, "luminaire_diffuser", {.80f, .80f, .77f}, .7f, .3f);
    Mat screen = finish(out, env, B::DefaultNeutral, "display_glass", {.02f, .05f, .075f}, .03f, .12f, 0, .7f);
    Mat rubber = finish(out, env, B::DefaultNeutral, "black_rubber", {.021f, .020f, .019f}, .03f, .86f);
    Mat vinyl = finish(out, env, B::DefaultNeutral, "booth_interior", {.115f, .108f, .095f}, .16f, .62f);
    Mat tar = finish(out, env, B::AsphaltWeathered, "toll_lane_asphalt", {.058f, .057f, .055f}, .08f, .88f, 0, 0,
                     D::AsphaltPaving);
    Mat paint = finish(out, env, B::DefaultNeutral, "road_paint", {.55f, .54f, .50f}, .57f, .68f);
    Mat enamel = finish(out, env, B::DefaultNeutral, "striped_enamel", {.5f, .3f, .02f}, .5f, .55f, 0, .12f);
    Mat glass = mat_id(B::ArchitecturalGlass);
    Pavement road{Rng(seed.child("road")).unit_sphere() * 27, env};
    size_t bolts = 0;

    TollPlaza(AssetGeometry& asset, Seed root, const AssetParams& params, const EnvState& state)
        : out(asset), seed(root), env(state), open(params.get_float("open_lane", 1) >= 1.5f ? 1 : 0) {
        out.meshes.reserve(48); // Fab keeps references into this vector.
    }
    static float square(float x) { return x * x; }

    Fab group(const char* name, PartId part) {
        auto& m = out.meshes.emplace_back();
        m.name = name;
        return {m, part};
    }
    // Local X to the approaching driver's right, local Y up, facing +Y.
    static Mat4 facing(Vec3 origin) { return Mat4::from_basis(-X, Z, Y, origin); }

    void bolt_prototype() {
        Prototype p;
        p.name = "Hex nut and stud";
        Fab f{p.meshes.emplace_back(), column};
        f.rod({}, Z * .16f, 1, zinc, 16);
        f.rod(Z * .16f, Z * .95f, .82f, zinc, 6);
        f.rod(Z * .95f, Z * 1.6f, .46f, zinc, 10);
        out.instances.emplace_back().prototype_index = out.add_prototype(std::move(p));
        bolts = out.instances.size() - 1;
    }
    void bolt(Vec3 p, Vec3 n, float r) {
        InstanceState st;
        if (value_noise(p * 9 + road.phase) * env.weathering > .5f) st.material_override = rust;
        out.instances[bolts].add(along(p, n) * Mat4::scale(r), st);
    }

    void pavement() {
        auto m = field({-half, -run}, {half, run}, .05f, tar, paving, [&](float x, float y, float& z) {
            z = feather(std::min(half - std::abs(x), run - std::abs(y)));
            float track = 0, oil = 0;
            for (float lane : laneX) {
                float d = std::abs(x - lane);
                track += std::exp(-square((d - .82f) / .23f));
                // Vehicles idle at the booth and drip along the lane center.
                oil += std::exp(-square(d / .33f)) * (.55f + .75f * std::exp(-square((y - .4f) / 1.5f)));
            }
            Vec3 p = road.phase + Vec3{x, y, 0};
            float spots = smoothstep(.30f, .52f, gradient_noise(p * 3.4f) + .25f * gradient_noise(p * 11)) * saturate(oil);
            Vec4 c = road.tone(x, y, track, saturate(.9f * oil + .55f * spots), smoothstep(run - .5f, run, std::abs(y)));
            // Rubber is laid down where cars brake before the reader and pull away from the gate.
            float brake = track * (smoothstep(1.2f, 2.6f, y) + smoothstep(-1.6f, -3.f, y));
            c = c * (1 - .30f * saturate(brake));
            // Sealed saw cuts hold the vehicle detection loops.
            for (float lane : laneX)
                for (float cy : {2.05f, -.75f, -2.75f}) {
                    float u = std::abs(x - lane), v = std::abs(y - cy);
                    float box = std::max(u - .92f, v - .52f), chamfer = (u + v - 1.24f) * .707f;
                    float cut = smoothstep(.030f, .012f, std::abs(std::max(box, chamfer)));
                    float lead = smoothstep(.026f, .010f, v) * float(x > lane + .92f && x < lane + laneHalf);
                    c = c * (1 - .62f * std::max(cut, lead));
                }
            return c;
        });
        m.name = "Toll lanes";
        out.meshes.push_back(std::move(m));
        group("Pavement course", paving).box({0, 0, -.14f}, {2 * half, 2 * run, .26f}, tar, 0);

        auto& marks = out.meshes.emplace_back();
        marks.name = "Pavement markings";
        float wear = .3f + .6f * env.weathering;
        for (float lane : laneX) {
            float left = lane + laneHalf - .20f, right = lane - laneHalf + .20f;
            line_marking(marks, road, {left, -run}, {left, run}, .10f, yellowPaint, paint, marking, wear);
            line_marking(marks, road, {right, -run}, {right, run}, .10f, whitePaint, paint, marking, wear);
            line_marking(marks, road, {right + .12f, -1.42f}, {left - .12f, -1.42f}, .30f, whitePaint, paint, marking, wear);
            // Lane arrow with its head laid down in narrow transverse passes.
            line_marking(marks, road, {lane, 4.25f}, {lane, 3.30f}, .15f, whitePaint, paint, marking, wear);
            for (int i = 0; i < 28; ++i) {
                float w = .30f * (1 - i / 28.f), y = 3.30f - i * .025f;
                line_marking(marks, road, {lane - w, y}, {lane + w, y}, .025f, whitePaint, paint, marking, wear);
            }
        }
        // Yellow hatching closes the neutral area beside the plaza.
        float x0 = 4.85f, x1 = 6.80f;
        line_marking(marks, road, {x0, -run}, {x0, run}, .12f, yellowPaint, paint, marking, wear);
        line_marking(marks, road, {x1, -run}, {x1, run}, .12f, yellowPaint, paint, marking, wear);
        for (float y = -4.35f; y < run - .8f; y += 1.25f) {
            float rise = std::min(1.75f, run - .1f - y);
            line_marking(marks, road, {x0 + .06f, y}, {x0 + .06f + rise * (x1 - x0 - .12f) / 1.75f, y + rise}, .20f, yellowPaint, paint, marking, wear);
        }
        // Treadle frames count axles beside each booth.
        auto f = group("Axle treadles", reader);
        for (float lane : laneX) {
            f.box({lane, .35f, roadZ + .002f}, {2 * laneHalf - .5f, .34f, .016f}, steel, .003f);
            for (int i = 0; i < 4; ++i) f.box({lane, .35f - .105f + .07f * i, roadZ + .012f}, {2 * laneHalf - .6f, .048f, .014f}, rubber, .003f);
        }
    }

    // Stadium-ended plan outline of an island or nose. The round end faces +Y.
    static std::vector<Vec2> bullet(float w, float y0, float y1, int n = 18) {
        std::vector<Vec2> p{{-w, y0}, {w, y0}};
        for (int i = 0; i <= n; ++i) {
            float a = kPi * i / n;
            p.push_back({w * std::cos(a), y1 - w + w * std::sin(a)});
        }
        return p;
    }

    // Upright wrapped surface painted with chevrons that climb toward the apex.
    void striped(Mesh& m, PartId part, Vec3 at, float w, float y0, float y1, float z0, float z1, float batter, float pitch,
                 float phase) const {
        float side = y1 - w - y0, arc = kPi * w, total = 2 * side + arc;
        auto s = field({0, z0}, {total, z1}, .0145f, enamel, part, [&](float u, float v, float& height) {
            height = 0;
            float climb = std::abs(u - .5f * total) + v * .92f;
            float t = climb / pitch + phase;
            t -= std::floor(t);
            float edge = std::min({std::abs(t), std::abs(t - .5f), std::abs(t - 1)}) * pitch;
            Vec3 p = Vec3{u, v, at.x} + road.phase;
            Vec3 rgb = t < .5f ? Vec3{.54f, .305f, .015f} : Vec3{.018f, .018f, .018f};
            rgb = lerp(Vec3{.27f, .16f, .017f}, rgb, smoothstep(0, .004f, edge));
            float broad = fbm(p * 1.8f, 4), chip = gradient_noise(p * 19) + .6f * gradient_noise(p * 7) + .5f * broad;
            // Scraped paint bares the concrete, mostly at mirror and hub height.
            float bare = smoothstep(.56f, .80f, chip + .52f * env.weathering * smoothstep(.75f, .3f, v));
            rgb = lerp(rgb * (1 + .16f * broad), {.225f, .21f, .18f}, bare);
            float grime = smoothstep(.42f, .02f, v - z0 + .16f * broad);
            rgb = lerp(rgb, {.085f, .073f, .056f}, .6f * env.weathering * grime);
            float scuff = smoothstep(.030f, .008f, std::abs(v - .55f - .05f * gradient_noise(p * 1.4f))) * smoothstep(-.1f, .3f, gradient_noise(p * Vec3{3, 40, 1}));
            rgb = lerp(rgb, {.04f, .038f, .036f}, .7f * env.weathering * scuff) * (1 - .75f * env.burn_severity);
            return Vec4{rgb.x, rgb.y, rgb.z, .02f + rgb.x};
        });
        for (Vec3& p : s.positions) {
            float u = p.x, z = p.y, r = w - batter * (z - z0);
            Vec2 q;
            if (u < side) q = {r, y0 + u};
            else if (u > side + arc) q = {-r, y0 + total - u};
            else {
                float a = (u - side) / w;
                q = {r * std::cos(a), y1 - w + r * std::sin(a)};
            }
            p = at + Vec3{q.x, q.y, z};
        }
        s.normals.clear();
        s.tangents.clear();
        append_mesh(m, s);
    }

    void islands() {
        auto f = group("Curbed islands", curb);
        for (float x : island) {
            Fab g = f.at({x, 0, 0});
            // Cast curb with an eased arris around a broom-finished infill.
            g.prism(bullet(islandHalf, -4.2f, 4.40f), -.30f, deckZ - .022f, cast);
            g.prism(bullet(islandHalf - .010f, -4.19f, 4.39f), deckZ - .022f, deckZ - .008f, cast);
            g.prism(bullet(islandHalf - .026f, -4.174f, 4.374f), deckZ - .008f, deckZ, cast);
            for (int i = 0; i < 5; ++i) g.box({0, -3.4f + 1.5f * i, deckZ + .0005f}, {1.88f, .010f, .002f}, black, 0);
            g.prism(bullet(.70f, 2.42f, 3.36f), deckZ - .1f, 1.06f, cast);
            g.prism(bullet(.675f, 2.44f, 3.335f), 1.06f, 1.085f, cast);
            // Drain covers and a pull box in the island deck.
            g.box({.45f, -3.35f, deckZ + .004f}, {.46f, .62f, .012f}, steel, .003f);
            g.box({.45f, -3.35f, deckZ + .012f}, {.06f, .02f, .006f}, black, .001f);
        }
        float right = laneX[1] - laneHalf;
        f.box({.5f * (right - half), 0, -.05f}, {half + right, 2 * run - .1f, .46f}, cast, .022f);
        auto& skins = out.meshes.emplace_back();
        skins.name = "Black and yellow bullnoses";
        for (float x : island) {
            striped(skins, nose, {x, 0, 0}, .708f, 2.42f, 3.368f, deckZ + .004f, 1.055f, .004f, .46f, .1f);
            striped(skins, nose, {x, 0, 0}, islandHalf + .004f, 2.6f, 4.404f, .016f, deckZ - .024f, 0, .46f, .1f);
            striped(skins, cushion, {x, 0, 0}, .315f, 3.95f, 4.36f, deckZ + .12f, 1.0f, 0, .34f, .1f);
        }
        // Telescoping fender panels guide the cushion into the bullnose.
        auto c = group("Crash cushions", cushion);
        for (float x : island) {
            Fab g = c.at({x, 0, 0});
            g.box({0, 3.66f, deckZ + .03f}, {.44f, .72f, .035f}, steel, .004f);
            for (int k = 0; k < 2; ++k) {
                float y = 3.50f + .28f * k;
                g.box({0, y, .62f}, {.52f, .25f, .60f}, yellow, .025f);
                g.box({0, y + .135f, .62f}, {.60f, .018f, .74f}, steel, .003f);
                for (float s : {-1.f, 1.f})
                    for (float z : {.42f, .60f, .78f}) {
                        g.box({s * (.305f - .012f * k), y + .02f, z}, {.014f, .36f, .10f}, steel, .005f);
                        bolt({x + s * (.313f - .012f * k), y + .10f, z}, X * s, .012f);
                    }
            }
            g.prism(bullet(.30f, 3.95f, 4.345f), deckZ + .12f, 1.0f, yellow);
            g.prism(bullet(.312f, 3.94f, 4.357f), 1.0f, 1.018f, yellow);
        }
        // Pipe bollards guard the booth corners.
        auto b = group("Pipe bollards", nose);
        for (float x : island)
            for (Vec2 p : {Vec2{-.76f, 1.50f}, {.76f, 1.50f}, {-.76f, -1.42f}}) {
                Vec3 c0{x + p.x, p.y, 0};
                for (int k = 0; k < 5; ++k) b.rod(c0 + Z * (deckZ + .20f * k - (k ? 0 : .1f)), c0 + Z * (deckZ + .20f * (k + 1)), .072f, k % 2 ? black : yellow, 28);
                b.rod(c0 + Z * (deckZ + 1), c0 + Z * (deckZ + 1.035f), .072f, yellow, 28, .040f);
            }
    }

    static std::array<Vec2, 8> octagon(float grow = 0) {
        float x = boothX + grow, y = boothY + grow, c = boothC + .586f * grow;
        return {{{x, -y + c}, {x, y - c}, {x - c, y}, {-x + c, y}, {-x, y - c}, {-x, -y + c}, {-x + c, -y}, {x - c, -y}}};
    }

    void booth(float x) {
        Fab f = group("Armored booth", cabin).at({x, 0, 0});
        constexpr float sill = 1.18f, head = 2.36f, top = 2.62f;
        auto ring = octagon();
        auto outline = [&](float grow) {
            auto o = octagon(grow);
            return std::vector<Vec2>(o.begin(), o.end());
        };
        f.prism(outline(.05f), deckZ - .02f, booth0 + .06f, cast);
        f.prism(outline(-.02f), booth0 + .06f, booth0 + .085f, vinyl);
        f.prism(outline(.16f), top, top + .035f, frame);
        f.prism(outline(.18f), top + .035f, top + .115f, facade);
        f.prism(outline(.10f), top + .115f, top + .150f, facade);
        f.prism(outline(-.03f), head + .02f, head + .05f, soffit);
        for (int i = 0; i < 8; ++i) {
            Vec2 a = ring[i], b = ring[(i + 1) % 8];
            Vec3 p{a.x, a.y, 0}, q{b.x, b.y, 0}, d = normalize(q - p), n = cross(d, Z);
            float len = length(q - p);
            // Wall frame: X along the wall, Y outward, Z up.
            Fab w = f.turn(Mat4::from_basis(-d, n, Z, (p + q) * .5f));
            w.box({0, -.012f, .5f * (booth0 + sill) + .03f}, {len, .04f, sill - booth0 - .06f}, stainless, .002f);
            w.box({0, .014f, booth0 + .17f}, {len - .03f, .012f, .22f}, frame, .003f);
            w.box({0, .012f, booth0 + .60f}, {len - .09f, .010f, .50f}, stainless, .005f);
            w.box({0, .024f, booth0 + .36f}, {len - .02f, .030f, .075f}, yellow, .008f);
            for (float s : {-1.f, 1.f})
                for (float z : {.40f, .60f, .80f}) w.rod({s * (.5f * len - .065f), .016f, booth0 + z}, {s * (.5f * len - .065f), .021f, booth0 + z}, .008f, steel, 10);
            w.box({0, .006f, sill + .012f}, {len + .02f, .085f, .035f}, frame, .004f);
            w.box({0, .004f, .5f * (head + top)}, {len + .008f, .055f, top - head}, facade, .003f);
            w.box({0, .034f, head + .10f}, {len + .01f, .008f, .07f}, navy, .001f);
            w.box({0, .006f, head}, {len + .01f, .06f, .035f}, frame, .003f);
            f.rod({a.x, a.y, booth0 + .06f}, {a.x, a.y, top}, .030f, frame, 16);
            bool lane = i == 4;
            int panes = len > 1 ? 3 : 1;
            for (int k = 0; k < panes; ++k) {
                float c = (k - .5f * (panes - 1)) * len / panes, width = len / panes;
                if (k) w.box({c - .5f * width, .004f, .5f * (sill + head)}, {.034f, .05f, head - sill}, frame, .003f);
                // The transaction window stands open over the counter.
                bool slid = lane && k == 1;
                pane(w.at({c + (slid ? width * .86f : 0), slid ? .030f : .002f, sill + .03f}), width - .04f, head - sill - .05f);
                if (slid)
                    for (float s : {-1.f, 1.f}) w.box({c + width * .86f + s * (.5f * width - .03f), .030f, .5f * (sill + head)}, {.022f, .016f, head - sill - .06f}, frame, .002f);
            }
            if (lane) {
                w.box({0, .10f, sill + .035f}, {.56f, .22f, .022f}, stainless, .005f);
                w.box({0, .055f, sill - .18f}, {.34f, .07f, .13f}, stainless, .008f);
                w.box({0, .094f, sill - .15f}, {.16f, .012f, .02f}, black, .003f);
                w.box({0, .055f, head + .19f}, {.62f, .10f, .16f}, black, .008f);
                Fab face = w.turn(Mat4::from_basis(-X, Z, Y, {0, .1055f, head + .19f}));
                Sheeting{{face.m, reader, face.xf}, ledRed, .001f}.centered({0, 0}, .085f, "PAY TOLL", .07f);
            }
            if (i == 0) {
                // Attendant door on the sheltered side.
                w.box({0, .030f, 1.33f}, {.86f, .018f, 2.10f}, frame, .004f);
                w.box({0, .042f, .80f}, {.74f, .010f, .86f}, stainless, .004f);
                w.box({0, .042f, 1.83f}, {.70f, .012f, .96f}, screen, .003f);
                w.rod({-.34f, .085f, 1.05f}, {-.34f, .085f, 1.40f}, .012f, stainless, 12);
                for (float z : {1.05f, 1.40f}) w.rod({-.34f, .035f, z}, {-.34f, .085f, z}, .009f, stainless, 10);
            }
        }
        Fab g = group("Booth interior", inside).at({x, 0, 0});
        g.box({-.36f, 0, 1.08f}, {.34f, 1.45f, .035f}, vinyl, .006f);
        g.box({-.40f, .55f, .66f}, {.24f, .34f, .82f}, vinyl, .008f);
        g.box({-.36f, .46f, 1.32f}, {.035f, .40f, .27f}, black, .006f);
        g.box({-.339f, .46f, 1.32f}, {.004f, .36f, .23f}, screen, .001f);
        g.rod({-.36f, .46f, 1.09f}, {-.36f, .46f, 1.20f}, .018f, black, 10);
        g.box({-.36f, -.40f, 1.16f}, {.24f, .30f, .13f}, frame, .010f);
        g.rod({.12f, .0f, booth0 + .09f}, {.12f, .0f, .84f}, .022f, steel, 12);
        g.rod({.12f, .0f, .84f}, {.12f, .0f, .90f}, .19f, black, 24);
        g.box({.27f, 0, 1.13f}, {.04f, .36f, .38f}, black, .015f);
        g.box({0, 0, head + .012f}, {.18f, 1.1f, .015f}, lampFace, .003f);
        // Split air conditioner sits on the cabin roof below the canopy.
        g.box({.05f, -.30f, 2.94f}, {.62f, .78f, .33f}, facade, .02f);
        for (int i = 0; i < 9; ++i) g.box({.05f, .094f, 2.82f + .028f * i}, {.54f, .008f, .012f}, frame, .001f);
        g.pipe({{.2f, -.5f, 3.10f}, {.2f, -.9f, 3.25f}, {.2f, -1.6f, 3.4f}, {.12f, -2.42f, 3.5f}}, .02f, black, 10);
    }

    void pane(Fab f, float w, float h) const {
        Mesh p;
        p.default_material = glass;
        p.default_part = glazing;
        p.positions = {{w / 2, 0, 0}, {-w / 2, 0, 0}, {-w / 2, 0, h}, {w / 2, 0, h}};
        p.indices = {0, 1, 2, 0, 2, 3};
        f.add(p);
    }

    void canopy() {
        auto f = group("Canopy frame", column);
        constexpr float ys[] = {-2.45f, 1.92f};
        for (float x : island)
            for (float y : ys) {
                Vec3 c{x, y, 0};
                f.box(c + Z * .5f * (deckZ + soffitZ), {2 * postR, 2 * postR, soffitZ - deckZ}, steel, .022f);
                f.box(c + Z * (deckZ + .018f), {.56f, .56f, .036f}, steel, .004f);
                f.box(c + Z * (deckZ + .50f), {2 * postR + .02f, 2 * postR + .02f, .92f}, yellow, .022f);
                for (int k = 0; k < 2; ++k) f.box(c + Z * (deckZ + .30f + .42f * k), {2 * postR + .028f, 2 * postR + .028f, .17f}, black, .022f);
                for (float a : {-1.f, 1.f})
                    for (float b : {-1.f, 1.f}) bolt(c + Vec3{a * .225f, b * .225f, deckZ + .036f}, Z, .024f);
                // Haunched brackets carry the cantilevered crossbeam.
                for (float s : {-1.f, 1.f}) {
                    Mat4 t = Mat4::from_basis(X * s, Z, cross(X * s, Z), {x + s * postR, y, soffitZ});
                    f.turn(t).prism({{0, -.72f}, {.10f, -.70f}, {1.55f, -.10f}, {1.55f, 0}, {0, 0}}, -.011f, .011f, steel);
                    f.bar({x + s * (postR + .05f), y, soffitZ - .71f}, {x + s * (postR + 1.56f), y, soffitZ - .10f}, {.17f, .014f}, steel, Z);
                }
            }
        for (float y : ys) f.wide_flange({-6.7f, y, soffitZ - .10f}, {6.7f, y, soffitZ - .10f}, .26f, .18f, .015f, .010f, steel, Z);

        auto r = group("Canopy roof", roof);
        constexpr float x0 = -6.95f, x1 = 6.95f, cx = .5f * (x0 + x1), cy = .5f * (roofY0 + roofY1);
        r.box({cx, cy, soffitZ + .03f}, {x1 - x0 - .06f, roofY1 - roofY0 - .06f, .03f}, soffit, .002f);
        for (float x = x0 + .58f; x < x1; x += .58f) r.box({x, cy, soffitZ + .0145f}, {.012f, roofY1 - roofY0 - .1f, .004f}, frame, 0);
        // The pan roof falls to a gutter along the rear edge.
        auto deck = [&](float y) { return roofZ - .17f + .10f * (y - roofY0) / (roofY1 - roofY0); };
        Vec3 a{cx, roofY0 + .14f, deck(roofY0)}, b{cx, roofY1 - .1f, deck(roofY1)};
        auto pan = field({x0 + .08f, a.y}, {x1 - .08f, b.y}, .115f, metalRoof, roof, [&](float x, float y, float& z) {
            z = deck(y) + .015f;
            Vec3 p = Vec3{x, y, 7} + road.phase;
            float broad = fbm(p * .8f, 4), run = gradient_noise(p * Vec3{6.5f, .55f, 1});
            // Leaf tannin and dust collect where the fall ends at the gutter.
            float silt = smoothstep(roofY0 + 1.5f, roofY0 + .1f, y + .8f * broad) + .55f * smoothstep(.1f, .5f, run);
            float g = (1 + .16f * broad) * (1 - .7f * env.burn_severity);
            Vec3 rgb = lerp(Vec3{.30f, .305f, .295f}, {.135f, .122f, .10f}, saturate(.62f * env.weathering * silt)) * g;
            return Vec4{rgb.x, rgb.y, rgb.z, 1.1f * rgb.y};
        });
        pan.name = "Standing-seam pan";
        out.meshes.push_back(std::move(pan));
        r.bar(a, b, {x1 - x0 - .2f, .02f}, metalRoof, Z, 0);
        for (float x = x0 + .32f; x < x1 - .2f; x += .46f) r.bar(Vec3{x, a.y, a.z + .035f}, Vec3{x, b.y, b.z + .035f}, {.022f, .046f}, facade, Z, .002f);
        r.box({cx, roofY0 + .12f, roofZ - .20f}, {x1 - x0 - .2f, .13f, .02f}, frame, .002f);
        // Fascia cassettes with open reveals, a blue band and a folded coping.
        auto side = [&](Vec3 p, Vec3 q, Vec3 n) {
            float len = length(q - p);
            int count = std::max(1, int(std::lround(len / 1.74f)));
            Fab w = r.turn(Mat4::from_basis(cross(n, Z) * -1.f, n, Z, (p + q) * .5f));
            for (int i = 0; i < count; ++i) {
                float c = (i + .5f) * len / count - .5f * len, tint = .12f * value_noise({p.x + i * 2.3f, p.y, 4}) - .06f;
                w.box({c, 0, .5f * (soffitZ + roofZ) + .02f}, {len / count - .010f, .05f, roofZ - soffitZ - .04f}, facade, .004f, tint);
                w.box({c, .029f, soffitZ + .115f}, {len / count - .010f, .014f, .15f}, navy, .003f, tint);
            }
            w.box({0, -.012f, .5f * (soffitZ + roofZ)}, {len - .02f, .02f, roofZ - soffitZ - .02f}, frame, 0);
            w.box({0, -.03f, roofZ + .022f}, {len + .06f, .16f, .030f}, facade, .006f);
        };
        side({x0, roofY1, 0}, {x1, roofY1, 0}, Y);
        side({x0, roofY0, 0}, {x1, roofY0, 0}, -Y);
        side({x0, roofY0 + .03f, 0}, {x0, roofY1 - .03f, 0}, -X);
        side({x1, roofY0 + .03f, 0}, {x1, roofY1 - .03f, 0}, X);
        for (float x : {-5.9f, -3.3f, -.1f, 1.8f, 5.3f})
            for (float y : {-1.5f, .9f}) {
                r.box({x, y, soffitZ + .006f}, {.62f, .34f, .028f}, frame, .004f);
                r.box({x, y, soffitZ - .010f}, {.54f, .26f, .010f}, lampFace, .002f);
            }
        // Scuppers drop the gutter into downpipes strapped to the rear columns.
        for (float x : island)
            r.pipe({{x + .3f, roofY0 + .14f, roofZ - .24f}, {x + .3f, roofY0 + .2f, soffitZ - .05f}, {x + .22f, -2.62f, soffitZ - .5f},
                    {x + .20f, -2.62f, soffitZ - .9f}, {x + .20f, -2.62f, 2.f}, {x + .20f, -2.62f, deckZ + .12f}}, .042f, steel, 14);

        auto e = group("Rooftop equipment", plant);
        for (Vec2 p : {Vec2{4.6f, -.6f}, {-1.0f, .2f}}) {
            float z = deck(p.y) + .06f;
            for (float s : {-.42f, .42f}) e.box({p.x + s, p.y, z + .02f}, {.07f, .98f, .06f}, steel, .004f);
            e.box({p.x, p.y, z + .25f}, {1.05f, .86f, .40f}, facade, .015f);
            for (int i = 0; i < 10; ++i) e.box({p.x, p.y + .434f, z + .10f + .031f * i}, {.94f, .010f, .013f}, frame, .001f);
            for (float s : {-.25f, .25f}) {
                e.rod({p.x + s, p.y, z + .45f}, {p.x + s, p.y, z + .462f}, .215f, black, 32);
                for (int k = 1; k < 5; ++k) e.add(geom_ops::make_hollow_cylinder(.048f * k - .004f, .048f * k, .012f, 32, 1, steel, plant), Mat4::translation({p.x + s, p.y, z + .465f}));
                for (int k = 0; k < 4; ++k) {
                    Vec3 d{std::cos(kPi * k / 4), std::sin(kPi * k / 4), 0};
                    e.bar(Vec3{p.x + s, p.y, z + .470f} - d * .205f, Vec3{p.x + s, p.y, z + .470f} + d * .205f, {.006f, .006f}, steel, Z, 0);
                }
            }
            e.pipe({{p.x - .56f, p.y - .2f, z + .15f}, {p.x - .8f, p.y - .2f, z + .10f}, {p.x - .9f, p.y - 1.2f, z}, {p.x - .9f, roofY0 + .3f, z - .02f}}, .025f, black, 10);
        }
        e.box({1.9f, -1.1f, deck(-1.1f) + .12f}, {.80f, .80f, .20f}, steel, .012f);
        e.box({1.9f, -1.1f, deck(-1.1f) + .235f}, {.88f, .88f, .035f}, facade, .012f);
        e.rod({-6.2f, -2.3f, deck(-2.3f)}, {-6.2f, -2.3f, 6.48f}, .022f, steel, 12);
        e.box({-6.2f, -2.3f, 6.37f}, {.26f, .05f, .20f}, white, .012f);
        for (float x : {-5.8f, 2.9f, 6.2f}) e.rod({x, .9f, deck(.9f)}, {x, .9f, deck(.9f) + .20f}, .05f, steel, 16);
    }

    // Discrete emitters on a dark backing, as seen on lane-use control signals.
    void lane_signal(int lane) {
        float x = laneX[lane], z = .5f * (soffitZ + roofZ) + .03f, y = roofY1 + .03f;
        Fab f = group("Lane-use signal", signal).turn(facing({x, y, z}));
        f.box({0, 0, .07f}, {.98f, .98f, .14f}, black, .012f);
        for (float s : {-1.f, 1.f}) f.box({s * .485f, .03f, .20f}, {.012f, .92f, .14f}, black, .002f);
        f.box({0, .485f, .22f}, {.98f, .012f, .18f}, black, .002f);
        for (float s : {-1.f, 1.f}) f.box({s * .52f, 0, .05f}, {.07f, .16f, .08f}, steel, .004f);
        Mesh dots;
        Fab d{dots, signal};
        bool go = lane == open;
        constexpr float step = .046f;
        for (int j = -9; j <= 9; ++j)
            for (int i = -9; i <= 9; ++i) {
                float u = i * step, v = j * step;
                bool lit = go ? (std::abs(u) < .06f && v > -.12f && v < .41f) || (std::abs(std::abs(u) - (v + .40f)) < .068f && v < .02f && v > -.42f)
                              : std::abs(std::abs(u) - std::abs(v)) < .058f && std::abs(u) < .39f;
                if (lit) d.box({u, v, .144f}, {.040f, .040f, .012f}, go ? ledGreen : ledRed, .007f);
            }
        f.add(dots);
    }

    void overhead() {
        for (int lane : {0, 1}) lane_signal(lane);
        auto f = group("Overhead signs", sign);
        float mid = .5f * (soffitZ + roofZ) + .09f;
        Fab name = f.turn(facing({island[1], roofY1 + .026f, mid}));
        Sheeting{name, navy, .012f}.centered({}, .42f, "TOLL PLAZA", .088f);
        for (int lane : {0, 1}) {
            float w = lane ? 2.35f : 1.45f, h = .50f, z = soffitZ - .33f;
            Fab b = f.turn(facing({laneX[lane], roofY1 - .02f, z}));
            b.box({0, 0, 0}, {w, h, .025f}, lane ? purple : green, .004f);
            b.box({0, 0, -.018f}, {w - .06f, h - .06f, .012f}, steel, .002f);
            Sheeting s{{b.m, sign, b.xf}, white, .0145f};
            s.border({-.5f * w + .025f, -.5f * h + .025f}, {.5f * w - .025f, .5f * h - .025f}, .06f, .018f);
            s.centered({}, lane ? .235f : .27f, lane ? "TAGS ONLY" : "CASH");
            for (float e : {-.36f, .36f}) b.box({e * w, .5f * h + .05f, -.02f}, {.035f, .14f, .035f}, steel, .003f);
        }
        // Tag antennas and plate cameras point back at approaching vehicles.
        auto r = group("Tag antennas and cameras", reader);
        for (float x : laneX)
            for (float s : {-.62f, .62f}) {
                r.rod({x + s, 1.25f, soffitZ - .30f}, {x + s, 1.25f, soffitZ + .02f}, .022f, steel, 12);
                Fab a = r.at({x + s, 1.30f, soffitZ - .38f}).turn(Mat4::rotation_x(deg_to_rad(38)));
                a.box({}, {.52f, .46f, .055f}, white, .014f);
                a.box({0, 0, .036f}, {.20f, .16f, .03f}, frame, .006f);
            }
        for (float x : island) {
            Fab c = r.at({x - .30f, 2.02f, 3.05f});
            c.rod({.14f, -.1f, 0}, {0, 0, 0}, .016f, steel, 10);
            c.box({0, .07f, .03f}, {.10f, .26f, .10f}, white, .012f);
            c.box({0, .07f, .088f}, {.13f, .32f, .012f}, white, .003f);
            c.rod({0, .20f, .03f}, {0, .212f, .03f}, .036f, black, 20);
        }
    }

    void lane_equipment(int lane) {
        float x = island[lane], edge = x - .74f;
        // Payment pedestal: coin basket low, card reader and screen at window height.
        Fab f = group("Payment pedestal", reader).at({edge + .10f, 1.80f, deckZ});
        f.box({0, 0, .02f}, {.40f, .38f, .04f}, steel, .004f);
        f.box({0, 0, .56f}, {.26f, .28f, 1.06f}, stainless, .012f);
        f.box({-.03f, 0, 1.26f}, {.34f, .36f, .42f}, navy, .025f);
        f.box({-.203f, 0, 1.34f}, {.010f, .24f, .16f}, screen, .003f);
        f.box({-.204f, -.10f, 1.17f}, {.014f, .09f, .06f}, black, .003f);
        f.box({-.204f, .08f, 1.17f}, {.012f, .10f, .08f}, steel, .003f);
        for (int i = 0; i < 9; ++i) f.box({-.212f, .05f + .03f * (i % 3), 1.145f + .025f * (i / 3)}, {.006f, .020f, .016f}, black, .002f);
        f.add(geom_ops::make_hollow_cylinder(.10f, .125f, .11f, 28, 1, yellow, reader), Mat4::translation({-.18f, 0, .86f}));
        f.rod({-.18f, 0, .84f}, {-.18f, 0, .87f}, .12f, black, 28, .05f);
        f.box({-.08f, 0, 1.49f}, {.48f, .42f, .025f}, stainless, .006f);

        // Barrier gate beyond the booth, hinged on the island.
        Fab g = group("Barrier gate", gate).at({edge + .06f, -1.95f, deckZ});
        g.box({0, 0, .02f}, {.46f, .46f, .04f}, steel, .004f);
        g.box({0, 0, .50f}, {.34f, .36f, .94f}, yellow, .018f);
        g.box({0, 0, .985f}, {.38f, .40f, .035f}, frame, .008f);
        g.box({.172f, 0, .50f}, {.006f, .28f, .74f}, yellow, .002f);
        g.box({.178f, .10f, .55f}, {.010f, .02f, .08f}, black, .002f);
        for (int k = 0; k < 3; ++k) g.box({0, .182f, .30f + .22f * k}, {.30f, .004f, .09f}, black, .0005f);
        g.rod({0, .17f, .80f}, {0, .27f, .80f}, .045f, steel, 24);
        float lift = lane == open ? deg_to_rad(76) : deg_to_rad(.5f);
        // Arm frame: local -X runs along the boom.
        Fab arm = g.at({0, .245f, .80f}).turn(Mat4::rotation_y(lift));
        arm.box({.12f, 0, 0}, {.34f, .05f, .16f}, frame, .008f);
        arm.box({.34f, 0, 0}, {.16f, .09f, .20f}, black, .012f);
        constexpr float reach = 3.05f, seg = .305f;
        for (int k = 0; k * seg < reach; ++k) {
            float c = -.08f - (k + .5f) * seg, h = .105f - .003f * k;
            arm.box({c, 0, 0}, {seg, .034f, h}, k % 2 ? white : red, .002f);
        }
        arm.box({-.08f - .5f * reach, 0, -.062f}, {reach, .022f, .022f}, rubber, .005f);
        for (int k = 0; k < 4; ++k) arm.box({-.45f - .8f * k, .021f, 0}, {.06f, .010f, .06f}, ledRed, .003f);

        // Two-section exit lamp shows drivers when the gate has cleared.
        Fab p = group("Exit lamp", signal).at({edge + .08f, -2.95f, deckZ});
        p.rod({}, Z * 1.55f, .038f, steel, 18);
        p.box({0, 0, .012f}, {.20f, .20f, .024f}, steel, .003f);
        p.box({0, .04f, 1.80f}, {.22f, .16f, .52f}, black, .018f);
        for (int k = 0; k < 2; ++k) {
            float z = 1.92f - .24f * k;
            bool lit = (lane == open) == (k == 1);
            p.rod({0, .115f, z}, {0, .130f, z}, .082f, lit ? (k ? ledGreen : ledRed) : (k ? frame : rubber), 28);
            p.add(geom_ops::make_hollow_cylinder(.088f, .094f, .13f, 28, 1, black, signal), Mat4::translation({0, .115f, z}) * Mat4::rotation_x(-.5f * kPi));
        }
    }

    void build() {
        bolt_prototype();
        pavement();
        islands();
        for (float x : island) booth(x);
        canopy();
        overhead();
        for (int lane : {0, 1}) lane_equipment(lane);
        verge(out, seed.child("sod"), sod, env, {-half - .9f, -run}, {half + .9f, run}, 26, [&](float x, float) {
            float d = std::abs(x) - half;
            return smoothstep(-.02f, .10f, d) * smoothstep(.9f, .5f, d);
        });
        stones(out, seed.child("grit"), curb, env, {-half, -run}, {half, run}, 30, {.003f, .011f}, [&](float x, float y) {
            float d = 9;
            for (float lane : laneX) d = std::min(d, std::abs(std::abs(x - lane) - laneHalf + .09f));
            return .55f * smoothstep(.14f, .02f, d) * float(std::abs(y) < run - .1f);
        });
        CutoutVolume bed;
        bed.half_extents = {half, run + 2, 1};
        bed.blend_width = 1.5f;
        bed.surface_material = mat_id(B::AsphaltWeathered);
        out.cutouts.push_back(bed);
        inspection_site(out.terrain_hint, 38, 18, 2.9f);
        weather(out, env, seed);
        out.estimated_mass_kg = 4 * half * run * .26 * 2300 + 2 * (1.9 * 8.6 * .5 + 1.3) * 2350 + 11800 + 2 * 1650;
    }
};

bool generate_asset(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out.asset_name = "highway_toll_plaza_booth";
    out.category = "structure.road";
    TollPlaza(out, seed, params, env).build();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("highway_toll_plaza_booth", "structure.road",
                    "Two-lane toll plaza bay with canopy, lane signals, glazed octagonal booths and barrier gates", generate_asset)
