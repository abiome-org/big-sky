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

// Traffic is on +Y. Columns stand on drilled shafts along X and hold stacked
// precast panels between their flanges.
struct SoundWall {
    AssetGeometry& out;
    Seed seed;
    const EnvState& env;
    float half, tall, pitch;
    int bays, courses;
    static constexpr float web = .009f, depth = .31f, flange = .205f, plinth = .052f;
    static constexpr float verge0 = .62f, kerb = 2.35f, laneEdge = 3.30f, paveY = 5.2f, backY = -2.0f;

    PartId paving = out.register_part("Asphalt shoulder", "ground.asphalt");
    PartId marking = out.register_part("Edge line", "ground.road_marking");
    PartId panel = out.register_part("Acoustic precast panels", "structure.wall");
    PartId column = out.register_part("Steel wide-flange columns", "structure.column");
    PartId strip = out.register_part("Mow strip and drilled shafts", "structure.concrete");
    PartId coping = out.register_part("Precast coping", "structure.coping");
    PartId hardware = out.register_part("Seat angles and fasteners", "structure.hardware");
    PartId ground = out.register_part("Gravel shoulder edge", "ground.gravel");
    PartId sod = out.register_part("Verge grass", "vegetation.grass");
    PartId hatch = out.register_part("Fire hose access port", "structure.access");

    Mat cast = cement(out, env, "acoustic_precast", {.25f, .235f, .20f}, .29f);
    Mat lip = cement(out, env, "coping_concrete", {.225f, .214f, .186f}, .26f);
    Mat slab = cement(out, env, "mow_strip_concrete", {.232f, .219f, .19f}, .26f);
    Mat steel = finish(out, env, B::RustedSteel, "weathering_steel", {.058f, .043f, .034f}, .12f, .82f, .15f, 0, D::RustedMetal);
    Mat filler = finish(out, env, B::DefaultNeutral, "joint_backer", {.040f, .038f, .034f}, .06f, .9f);
    Mat tar = finish(out, env, B::AsphaltWeathered, "shoulder_asphalt", {.058f, .057f, .055f}, .08f, .88f, 0, 0,
                     D::AsphaltPaving);
    Mat paint = finish(out, env, B::DefaultNeutral, "road_paint", {.55f, .54f, .50f}, .57f, .68f);
    Mat red = finish(out, env, B::DefaultNeutral, "hydrant_red", {.34f, .022f, .016f}, .46f, .4f, 0, .25f);
    Mat white = finish(out, env, B::DefaultNeutral, "marker_white", {.62f, .62f, .59f}, .64f, .42f, 0, .2f);
    Mat gravel = mat_id(B::GravelRoad);
    Pavement road{Rng(seed.child("road")).unit_sphere() * 27, env};

    SoundWall(AssetGeometry& asset, Seed root, const AssetParams& params, const EnvState& state)
        : out(asset), seed(root), env(state) {
        half = .5f * clampf(params.get_float("length", 18), 6, 48);
        tall = clampf(params.get_float("height", 4.2f), 2.4f, 6.5f);
        bays = std::max(1, int(std::lround((2 * half - .3f) / 3.55f)));
        pitch = (2 * half - .26f) / bays;
        courses = std::max(2, int(std::lround((tall - .28f) / .98f)));
        out.meshes.reserve(32); // Fab keeps references into this vector.
    }
    float postX(int i) const { return -half + .13f + i * pitch; }
    float courseH() const { return (tall - .20f - plinth) / courses; }
    static float square(float x) { return x * x; }

    // Tapered formliner fins, narrower at the crest than at the root.
    static float flute(float x, float rib, float relief) {
        float t = std::abs(x / rib - std::round(x / rib));
        return relief * (1 - smoothstep(.20f, .29f, t));
    }

    Vec4 tone(Vec3 p, int bay, int row, float groove, float up, float edge) const {
        Rng r(seed.child("mix", bay * 32 + row));
        float batch = r.range(-.09f, .09f), warmth = r.range(-.04f, .04f), wear = env.weathering;
        Vec3 grey{.235f, .212f, .176f}, buff{.300f, .228f, .146f};
        Vec3 rgb = (row % 2 ? grey : buff) * (1 + batch);
        rgb = rgb * Vec3{1 + warmth, 1, 1 - warmth};
        Vec3 q = p + road.phase;
        float broad = fbm(q * .7f, 4), fine = gradient_noise(q * 15);
        rgb = rgb * (1 + .15f * broad + .07f * fine);
        // Rain runs from the coping and from each bed joint, following the flutes.
        float lane = gradient_noise(Vec3{p.x * 5.2f, 3.1f, p.z * .22f} + road.phase) + .5f * gradient_noise(Vec3{p.x * 19, 1, p.z * .4f} + road.phase);
        float run = smoothstep(.08f, .55f, lane) * (.35f + .65f * smoothstep(tall - 1.9f, tall - .1f, p.z)) * (.55f + .45f * up);
        rgb = rgb * (1 - .60f * wear * run);
        // Exhaust soot thickens toward the road and stays in the hollows.
        float soot = smoothstep(2.3f, .3f, p.z + .7f * broad) * float(p.y > 0);
        rgb = lerp(rgb, {.080f, .075f, .068f}, wear * (.24f * soot + .26f * groove));
        float splash = smoothstep(.62f + .2f * broad, .08f, p.z);
        rgb = lerp(rgb, {.112f, .092f, .064f}, .44f * wear * splash);
        // Salts bloom below open joints.
        float salt = smoothstep(.30f, .62f, gradient_noise(q * Vec3{2.6f, 1, .8f})) * smoothstep(.35f, 1.f, up);
        rgb = lerp(rgb, {.37f, .355f, .32f}, .22f * wear * salt);
        rgb = rgb * (1 - .35f * edge * wear);
        // Columns bleed iron onto the panel ends.
        rgb = rgb * ((1 - .28f * env.moisture * splash) * (1 - .8f * env.burn_severity * smoothstep(3.2f, .4f, p.z + broad)));
        return {rgb.x, rgb.y, rgb.z, .16f + .52f * rgb.x - .10f * env.burn_severity};
    }

    // Row spacing is fine at the joints, where shading changes quickly.
    void panels() {
        auto& m = out.meshes.emplace_back();
        m.name = "Fluted acoustic panels";
        for (int b = 0; b < bays; ++b)
            for (int c = 0; c < courses; ++c) {
                Rng r(seed.child("set", b * 32 + c));
                float shift = r.range(-.0045f, .0045f), tilt = r.range(-.0010f, .0010f);
                float x0 = postX(b) + web * .5f + .012f, x1 = postX(b + 1) - web * .5f - .012f;
                float z0 = plinth + c * courseH() + .006f, z1 = plinth + (c + 1) * courseH() - .006f;
                for (float side : {1.f, -1.f}) skin(m, b, c, x0, x1, z0, z1, side, shift, tilt);
                Fab f{joints(), panel};
                f.box({.5f * (x0 + x1), 0, z0 - .006f}, {x1 - x0, .13f, .016f}, filler, 0);
            }
    }
    Mesh fillers{};
    Mesh& joints() { return fillers; }

    void skin(Mesh& m, int b, int c, float x0, float x1, float z0, float z1, float side, float shift, float tilt) {
        // Samples cluster on the flute shoulders. The rear liner is broader.
        float rib = side > 0 ? .1524f : .305f, relief = side > 0 ? .030f : .014f;
        std::vector<float> xs{x0};
        for (int k = 0; k * rib < x1 - x0; ++k)
            for (float t : {-.36f, -.285f, -.245f, -.205f, .205f, .245f, .285f, .36f})
                if (float x = x0 + (k + t) * rib; x > xs.back() + .002f && x < x1 - .002f) xs.push_back(x);
        xs.push_back(x1);
        int nx = int(xs.size()) - 1;
        std::vector<float> zs{z0, z0 + .012f, z0 + .030f, z0 + .034f};
        int nz = std::max(4, int((z1 - z0) / .105f));
        for (int k = 1; k < nz; ++k) zs.push_back(lerpf(z0 + .034f, z1 - .034f, float(k) / nz));
        for (float d : {.034f, .030f, .012f, 0.f}) zs.push_back(z1 - d);
        Mesh s;
        s.default_material = cast;
        s.default_part = panel;
        for (size_t j = 0; j < zs.size(); ++j)
            for (int i = 0; i <= nx; ++i) {
                float x = xs[i], z = zs[j];
                // Smooth borders frame each panel and hide inside the flanges.
                float rim = std::min({z - z0, z1 - z}), hem = smoothstep(.029f, .035f, rim);
                float f = flute(x - x0, rib, relief) * hem;
                float ease = .012f * smoothstep(.012f, 0, rim);
                float y = side * (.092f - ease + f) + shift + tilt * (z - z0);
                Vec3 p{x, y, z};
                s.positions.push_back(p);
                s.uvs.push_back({});
                float groove = 1 - f / relief;
                s.vertex_albedo.push_back(tone(p, b, c, side > 0 ? groove * hem : .4f * groove, (z - z0) / (z1 - z0), smoothstep(.02f, 0, rim)));
            }
        for (size_t j = 0; j + 1 < zs.size(); ++j)
            for (int i = 0; i < nx; ++i) {
                uint32_t a = j * (nx + 1) + i, e = a + 1, f = e + nx + 1, d = a + nx + 1;
                if (side > 0) s.indices.insert(s.indices.end(), {a, f, e, a, d, f});
                else s.indices.insert(s.indices.end(), {a, e, f, a, f, d});
            }
        append_mesh(m, s);
    }

    void columns() {
        auto& m = out.meshes.emplace_back();
        m.name = "Wide-flange columns";
        Fab f{m, column}, h{m, hardware};
        for (int i = 0; i <= bays; ++i) {
            float x = postX(i), top = tall - .03f;
            Rng r(seed.child("column", i));
            float tint = r.range(-.3f, .3f);
            // Fillets soften the web-to-flange corners.
            for (float s : {-1.f, 1.f}) {
                f.box({x, s * (.5f * depth - .007f), .5f * (top - .9f)}, {flange, .0145f, top + .9f}, steel, .002f, tint);
                for (float e : {-1.f, 1.f}) f.rod({x + e * .009f, s * (.5f * depth - .019f), -.9f}, {x + e * .009f, s * (.5f * depth - .019f), top}, .009f, steel, 8);
            }
            f.box({x, 0, .5f * (top - .9f)}, {web, depth - .02f, top + .9f}, steel, 0, tint);
            f.box({x, 0, top + .008f}, {flange + .03f, depth + .03f, .016f}, steel, .003f, tint);
            // Panels are wedged from behind and bear on welded seat angles.
            for (float e : {-1.f, 1.f}) {
                if ((i == 0 && e < 0) || (i == bays && e > 0)) continue;
                h.box({x + e * .055f, 0, plinth - .006f}, {.09f, .22f, .012f}, steel, .001f);
                for (int c = 0; c < courses; ++c) {
                    float z = plinth + (c + .5f) * courseH();
                    h.box({x + e * .070f, -.128f, z}, {.05f, .032f, .16f}, filler, .004f);
                }
            }
        }
    }

    void footing() {
        auto& m = out.meshes.emplace_back();
        m.name = "Mow strip";
        // Broom-finished strip with tooled joints at half-bay spacing on both sides.
        int cells = bays * 2;
        for (float s : {-1.f, 1.f}) {
            float a = s > 0 ? .10f : -.55f, b = s > 0 ? verge0 : -.10f;
            for (int i = 0; i < cells; ++i) {
                float x0 = lerpf(-half, half, float(i) / cells) + .004f, x1 = lerpf(-half, half, float(i + 1) / cells) - .004f;
                float batch = value_noise({i * 3.7f, s, 5}) - .5f;
                append_mesh(m, field({x0, a}, {x1, b}, .04f, slab, strip, [&](float x, float y, float& z) {
                    Vec3 p = Vec3{x, y, 0} + road.phase;
                    float rim = std::min({x - x0, x1 - x, y - a, b - y}), n = fbm(p * 1.8f, 4);
                    z = .055f - .012f * smoothstep(.014f, 0, rim) - .012f * std::abs(y);
                    float g = 1 + .22f * batch + .26f * n + .07f * gradient_noise(p * 18);
                    // Wall runoff darkens the inner edge and columns drip rust.
                    float wash = smoothstep(.34f, .08f, std::abs(y) - .06f * n);
                    g *= 1 - .34f * env.weathering * wash;
                    float bay = std::abs(x + half - .13f - pitch * std::round((x + half - .13f) / pitch));
                    float iron = std::exp(-square(bay / .085f)) * smoothstep(.52f, .14f, std::abs(y) + .12f * n);
                    Vec3 rgb = lerp(Vec3{.232f, .219f, .19f} * g, {.150f, .072f, .032f}, .72f * env.weathering * iron);
                    float soil = smoothstep(.07f, 0, b - y) * float(s > 0) + smoothstep(.07f, 0, y - a) * float(s < 0);
                    rgb = lerp(rgb, {.095f, .076f, .05f}, .55f * soil * saturate(.7f + 2 * n));
                    rgb = rgb * ((1 - .35f * env.moisture) * (1 - .7f * env.burn_severity));
                    return Vec4{rgb.x, rgb.y, rgb.z, 1.12f * rgb.x};
                }));
            }
        }
        auto& c = out.meshes.emplace_back();
        c.name = "Drilled shafts";
        Fab f{c, strip};
        for (float s : {-1.f, 1.f}) f.box({0, s > 0 ? .5f * (.10f + verge0) : -.325f, -.115f}, {2 * half, s > 0 ? verge0 - .10f : .45f, .31f}, slab, .004f);
        f.box({0, 0, -.11f}, {2 * half - .02f, .21f, .30f}, slab, 0);
        for (int i = 0; i <= bays; ++i) {
            float x = clampf(postX(i), -half + .38f, half - .38f);
            f.rod({x, 0, -1.5f}, {x, 0, .066f}, .37f, slab, 48, .362f);
        }
    }

    void caps() {
        auto& m = out.meshes.emplace_back();
        m.name = "Coping units";
        Fab f{m, coping};
        for (int b = 0; b < bays; ++b) {
            Rng r(seed.child("cap", b));
            float x0 = postX(b) + .5f * flange + .012f, x1 = postX(b + 1) - .5f * flange - .012f, tint = r.range(-.2f, .2f);
            float base = tall - .20f;
            // Pitched top, drip grooves under both overhangs.
            Fab g = f.turn(Mat4::from_basis(Y, Z, X, {}));
            const std::vector<Vec2> profile{{-.165f, base + .012f}, {-.135f, base}, {.135f, base}, {.165f, base + .012f}, {.165f, base + .140f},
                                            {.150f, base + .155f}, {0, base + .198f}, {-.150f, base + .155f}, {-.165f, base + .140f}};
            int n = 5;
            for (int i = 0; i < n; ++i) g.prism(profile, lerpf(x0, x1, float(i) / n), lerpf(x0, x1, float(i + 1) / n), lip, tint);
        }
    }

    // Hose valves let crews draw water through the wall.
    void hose_port() {
        auto& m = out.meshes.emplace_back();
        m.name = "Fire hose access";
        float x = postX(std::min(1, bays - 1)) + .30f * pitch, z = plinth + .52f;
        for (float s : {-1.f, 1.f}) {
            Fab f = Fab{m, hatch}.turn(s > 0 ? Mat4::from_basis(-X, Z, Y, {x, .118f, z}) : Mat4::from_basis(X, Z, -Y, {x, -.106f, z}));
            f.box({0, 0, .006f}, {.42f, .42f, .014f}, steel, .003f);
            f.box({0, 0, .018f}, {.34f, .34f, .014f}, red, .004f);
            f.box({.10f, 0, .030f}, {.030f, .11f, .018f}, steel, .004f);
            for (float e : {-.12f, .12f}) f.box({-.165f, e, .024f}, {.03f, .07f, .02f}, steel, .003f);
            f.box({0, .345f, .006f}, {.34f, .20f, .005f}, white, .001f);
            f.box({0, .345f, .009f}, {.32f, .18f, .002f}, red, .0005f);
            Sheeting{{m, hatch, f.xf}, white, .0112f}.centered({0, .385f}, .055f, "FIRE");
            Sheeting{{m, hatch, f.xf}, white, .0112f}.centered({0, .305f}, .055f, "HOSE");
        }
    }

    void roadside() {
        auto m = field({-half, kerb}, {half, paveY}, .055f, tar, paving, [&](float x, float y, float& z) {
            float n = fbm(road.phase + Vec3{x, y, 0} * 2.1f, 4);
            z = feather(std::min(half - std::abs(x), paveY - y)) - .035f * smoothstep(.12f, 0, y - kerb + .10f * n);
            Vec4 c = road.tone(x, y, .5f * smoothstep(laneEdge + .4f, laneEdge + .9f, y), 0, smoothstep(half - .5f, half, std::abs(x)));
            float dust = smoothstep(kerb + .8f, kerb + .05f, y + .5f * n) * saturate(.6f + n);
            return c * (1 - .7f * dust) + Vec4{.122f, .107f, .086f, .16f} * (.7f * dust);
        });
        m.name = "Paved shoulder";
        out.meshes.push_back(std::move(m));
        auto& bed = out.meshes.emplace_back();
        bed.name = "Shoulder course";
        Fab{bed, paving}.box({0, .5f * (kerb + .15f + paveY), -.13f}, {2 * half, paveY - kerb - .15f, .24f}, tar, 0);
        auto& marks = out.meshes.emplace_back();
        marks.name = "Edge line";
        line_marking(marks, road, {-half, laneEdge}, {half, laneEdge}, .15f, whitePaint, paint, marking, .2f + .6f * env.weathering);
        auto g = field({-half, kerb - .75f}, {half, kerb + .18f}, .045f, gravel, ground, [&](float x, float y, float& z) {
            float n = fbm(road.phase + Vec3{x, y, 0} * 1.9f, 4);
            z = .008f - .05f * smoothstep(-.1f, .16f, kerb - .42f - y + .5f * n) + .010f * n - .012f * smoothstep(kerb - .1f, kerb + .1f, y);
            float k = (1 + .5f * n) * (1 - .35f * env.moisture) * (1 - .7f * env.burn_severity);
            return Vec4{.165f * k, .145f * k, .118f * k, .20f * k};
        });
        g.name = "Gravel shoulder edge";
        out.meshes.push_back(std::move(g));
        stones(out, seed.child("stones"), ground, env, {-half, kerb - .8f}, {half, paveY - .5f}, 240, {.004f, .022f}, [&](float x, float y) {
            return y > kerb ? .06f * smoothstep(kerb + 1.1f, kerb, y) : smoothstep(kerb - .8f, kerb - .25f, y);
        });
        verge(out, seed.child("sod"), sod, env, {-half - .2f, backY - .6f}, {half + .2f, kerb}, 34, [&](float x, float y) {
            if (y > verge0) return smoothstep(verge0 - .05f, verge0 + .12f, y) * smoothstep(kerb - .1f, kerb - .55f, y);
            if (y > -.60f) return 0.f;
            return smoothstep(-.52f, -.70f, y) * smoothstep(backY - .6f, backY + .35f, y);
        });
        // Weeds root in the joint between the strip and the wall.
        verge(out, seed.child("weeds"), sod, env, {-half, verge0 - .09f}, {half, verge0 + .02f}, 16, [&](float, float) { return .5f; });
    }

    void build() {
        roadside();
        footing();
        panels();
        fillers.name = "Bed joints";
        out.meshes.push_back(std::move(fillers));
        columns();
        caps();
        hose_port();
        CutoutVolume pad, bed;
        pad.half_extents = {half + .1f, .62f, 1};
        pad.blend_width = 2;
        bed.center = {0, .5f * (kerb + paveY), 0};
        bed.half_extents = {half + 1.6f, .5f * (paveY - kerb), 1};
        bed.blend_width = 1.6f;
        bed.surface_material = mat_id(B::AsphaltWeathered);
        out.cutouts = {pad, bed};
        inspection_site(out.terrain_hint, 36, 17, .48f * tall);
        weather(out, env, seed);
        double panels = 2 * half * (tall - .1) * .20 * 2150, posts = (bays + 1) * (tall + .9) * 59;
        out.estimated_mass_kg = panels + posts + (bays + 1) * .43 * 1.56 * 2350 + 2 * half * .97 * .31 * 2350 +
                                2 * half * (paveY - kerb) * .24 * 2300;
    }
};

bool generate_asset(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out.asset_name = "highway_sound_barrier_wall";
    out.category = "structure.road";
    SoundWall(out, seed, params, env).build();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("highway_sound_barrier_wall", "structure.road",
                    "Fluted precast noise wall in alternating bands between weathering-steel columns", generate_asset)
