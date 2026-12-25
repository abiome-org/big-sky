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
using M = MaterialId;
constexpr Vec3 X{1, 0, 0}, Y{0, 1, 0}, Z{0, 0, 1};

Mat4 at(float x, float y, float z) { return Mat4::translation({x, y, z}); }
float square(float x) { return x * x; }
Vec3 radial(float a) { return {std::cos(a), std::sin(a), 0}; }

// Appends hard-surface parts to one mesh, with a finish and semantic ID per face.
struct Frame {
    Mesh& mesh;
    PartId part;
    Mat4 xf{};
    Frame local(const Mat4& m) const { return {mesh, part, xf * m}; }
    Frame shift(float x, float y, float z) const { return local(at(x, y, z)); }
    Frame as(PartId p) const { return {mesh, p, xf}; }
    void add(const Mesh& m, float tint = 0) const { geom_ops::append_mesh(mesh, m, xf, tint); }
    void box(Vec3 c, Vec3 size, M mat, float bevel = 0, float tint = 0) const {
        local(Mat4::translation(c)).add(geom_ops::make_beveled_box(size * .5f, bevel, mat, part), tint);
    }
    void rod(Vec3 a, Vec3 b, float r, M mat, int n = 12, float tip = -1) const {
        auto f = Basis::from_normal(b - a);
        local(Mat4::from_basis(f.tangent, f.bitangent, f.normal, a))
            .add(geom_ops::make_cylinder(r, tip < 0 ? r : tip, length(b - a), n, 1, mat, part));
    }
    void tube(const std::vector<Vec3>& path, float r, M mat, int n = 12, int steps = 5) const {
        std::vector<Vec2> ring;
        for (int i = 0; i < n; ++i) ring.push_back({r * std::cos(kTwoPi * i / n), r * std::sin(kTwoPi * i / n)});
        std::vector<SweepKnot> knots;
        for (Vec3 p : path) knots.push_back({p});
        SweepOptions o;
        o.steps_per_span = steps;
        o.cap_ends = true;
        o.material = mat;
        o.part = part;
        add(geom_ops::sweep_profile(ring, knots, o));
    }
};

// Regular grid with its own normal chart, so neighbouring patches keep a hard arris.
template<class F>
void patch(Mesh& m, int nx, int ny, F point, bool flip = false) {
    uint32_t base = m.positions.size();
    for (int j = 0; j <= ny; ++j)
        for (int i = 0; i <= nx; ++i) {
            m.positions.push_back(point(float(i) / nx, float(j) / ny));
            if (i == nx || j == ny) continue;
            uint32_t a = base + j * (nx + 1) + i, b = a + 1, d = a + nx + 1, c = d + 1;
            if (flip) std::swap(b, d);
            m.indices.insert(m.indices.end(), {a, b, c, a, c, d});
        }
}

void trim(Mesh& m) {
    // Shading derives its tangent from the normal. No UV parameterization is used.
    m.tangents.clear();
    m.uvs.clear();
    m.tangents.shrink_to_fit();
    m.uvs.shrink_to_fit();
    m.positions.shrink_to_fit();
    m.normals.shrink_to_fit();
    m.attrs.shrink_to_fit();
    m.indices.shrink_to_fit();
    m.vertex_albedo.shrink_to_fit();
    m.face_parts.shrink_to_fit();
    m.face_materials.shrink_to_fit();
}

M tinted(MaterialLibrary& lib, M from, const char* name, Vec3 rgb, float nir, float rough, D detail) {
    auto m = lib.get(from);
    m.name = name;
    m.reflectance = Spectrum12::from_rgb_and_nir(rgb, nir);
    m.roughness = rough;
    m.micro_detail = detail;
    m.weathering_tint = rgb * .42f + Vec3{.03f, .027f, .019f};
    return lib.register_material(m);
}

// Ribbon grasses. Blades arch away from the crown and taper to a point.
uint32_t tuft(AssetGeometry& out, Seed key, PartId part, int blades, float radius, Vec2 height, float splay,
              float dry, bool heads) {
    Prototype p;
    p.name = heads ? "Seeding bunchgrass" : "Turf";
    p.curves.resize(2);
    for (int j = 0; j < 2; ++j) {
        p.curves[j].part = part;
        p.curves[j].material = mat_id(j ? B::DryGrass : B::LiveGrass);
    }
    for (int i = 0; i < blades; ++i) {
        Rng r(key.child("blade", i));
        Vec2 d = r.disk();
        Vec3 root = Vec3{d.x, d.y, 0} * radius - Z * .012f;
        float h = r.range(height.x, height.y), bend = r.range(.2f, 1.f) * splay;
        Vec3 bow = (radial(i * 2.39996f) + X * .2f) * (h * bend);
        float w = r.range(.0012f, .0026f) * (heads ? 1.25f : 1.f), tint = r.range(-.85f, .8f);
        auto& set = p.curves[r.chance(dry)];
        Vec3 tip = root + Z * (h * (1 - .33f * bend)) + bow;
        set.add_strand({root, root + Z * (h * .5f) + bow * .16f, root + Z * (h * .84f) + bow * .6f, tip},
                       {w, w * .95f, w * .6f, .00015f}, tint);
        if (heads && i % 6 == 0) {
            Vec3 stem = root + Z * (h * 1.32f) + bow * .45f;
            p.curves[1].add_strand({root, root + Z * (h * .8f) + bow * .12f, stem}, {.0009f, .0008f, .0006f}, tint);
            for (int k = 0; k < 9; ++k) {
                Vec3 a = lerp(root + Z * (h * .8f) + bow * .12f, stem, .5f + .06f * k);
                p.curves[1].add_strand({a, a + radial(k * 2.4f) * .011f + Z * .021f}, {.0017f, .0004f}, tint);
            }
        }
    }
    return out.add_prototype(std::move(p));
}

// Folded leaf with a midrib crease: `n` points along the X axis, blade width from `half`.
template<class F>
void leaf(Mesh& m, const Mat4& xf, float len, F half, float droop, float fold, M mat, PartId part, float tint,
          int n = 4) {
    uint32_t base = m.positions.size();
    for (int i = 0; i <= n; ++i) {
        float t = float(i) / n, w = half(t) * len;
        float z = -droop * len * t * t;
        for (float s : {-1.f, 0.f, 1.f}) {
            m.positions.push_back(xf.transform_point({t * len, s * w, z + std::abs(s) * w * fold}));
            m.uvs.push_back({.5f + .5f * s, t});
            SurfaceAttrs a;
            a.color_jitter = tint;
            m.attrs.push_back(a);
        }
        if (i == n) continue;
        uint32_t a = base + 3 * i;
        m.indices.insert(m.indices.end(), {a, a + 4, a + 1, a, a + 3, a + 4, a + 1, a + 5, a + 2, a + 1, a + 4, a + 5});
        m.face_materials.insert(m.face_materials.end(), 4, mat);
        m.face_parts.insert(m.face_parts.end(), 4, part);
    }
}

M foliage(MaterialLibrary& lib, const char* name, Vec3 rgb, float nir) {
    auto m = lib.get(mat_id(B::LiveGrass));
    m.name = name;
    m.reflectance = Spectrum12::from_rgb_and_nir(rgb, nir);
    m.transmittance = Spectrum12::from_rgb_and_nir(rgb * .8f, .33f);
    m.roughness = .46f;
    m.bump_scale = 70;
    return lib.register_material(m);
}

float dormancy(const EnvState& env) {
    return std::max(smoothstep(.2f, .05f, env.season), smoothstep(.8f, .97f, env.season));
}

// Mown fescue that thins toward an irregular margin. `keep` masks paving and
// structures, `level` returns the finished grade.
template<class Keep, class Level>
void lawn(AssetGeometry& out, Seed key, PartId part, const EnvState& env, Vec2 centre, Vec2 half, float density,
          Keep keep, Level level) {
    float dry = saturate(.05f + .6f * dormancy(env) + .1f * (1 - env.moisture) * smoothstep(.3f, .55f, env.season));
    std::array<InstanceGroup, 3> beds;
    for (int i = 0; i < 3; ++i)
        beds[i].prototype_index = tuft(out, key.child("turf", i), part, 230, .25f, {.035f, .085f}, .9f, dry, false);
    Vec3 phase = Rng(key.child("phase")).unit_sphere() * 23;
    for (int i = 0; i < int(4 * half.x * half.y * density); ++i) {
        Rng r(key.child("sod", i));
        float x = r.range(-1, 1), y = r.range(-1, 1), spin = r.uniform() * kTwoPi, pick = r.uniform();
        float size = r.range(.8f, 1.25f), hue = r.range(-.14f, .14f);
        int kind = r.range_int(0, 2);
        float rim = std::cbrt(std::abs(x * x * x) + std::abs(y * y * y));
        Vec3 p{centre.x + x * half.x, centre.y + y * half.y, 0};
        float patchy = gradient_noise(phase + p * .8f) + .5f * gradient_noise(phase + p * .23f);
        float cover = smoothstep(1, .72f, rim + .16f * patchy);
        if (pick > cover * (1 + .4f * patchy) || !keep(p.x, p.y)) continue;
        p.z = level(p.x, p.y);
        // Alternate mower passes lay the blades over in opposite directions.
        float stripe = .06f * std::tanh(5 * std::sin(p.y * kPi / .53f));
        hue += .25f * patchy;
        InstanceState st;
        st.tint_scale = Vec3{1.04f + hue, 1.08f + .3f * hue, .93f} * (1.04f + .22f * patchy + stripe);
        // Shoots on a bank stand between plumb and square to the slope.
        Vec3 rise{level(p.x - .1f, p.y) - level(p.x + .1f, p.y), level(p.x, p.y - .1f) - level(p.x, p.y + .1f), .2f};
        Basis b = Basis::from_normal(normalize(rise));
        beds[kind].add(Mat4::from_basis(b.tangent, b.bitangent, b.normal, p) * Mat4::rotation_z(spin) *
                           Mat4::scale({1.1f, 1.1f, size * (.55f + .45f * cover) * (1 + .3f * patchy)}), st);
    }
    for (auto& b : beds)
        if (b.count()) out.instances.push_back(std::move(b));
}

// A level, uncluttered yard for single-asset inspection renders.
void yard(TerrainHint& h, float radius) {
    h.relief_amplitude = 0;
    h.slope_deg = 0;
    h.ground_material = h.accent_material = mat_id(B::MossLichen);
    h.accent_radius = 3;
    h.patch_radius = radius;
    h.scatter_grass = false;
}

// The exposed face looks along +Y over a gravel toe drain. Short returns run
// back at both ends until they die into the retained slope.
struct Wall {
    AssetGeometry& out;
    Seed seed;
    const EnvState& env;
    const AssetParams& params;
    float half = .5f * clampf(params.get_float("length", 10), 4, 30);
    float height = clampf(params.get_float("height", 1.8f), .8f, 3);
    float cap = .15f, body = height - cap, fill = height - .1f;
    float batter = .125f, thick = .52f, back = 1.05f + 1.75f * height;
    float wear = saturate(.45f * env.age + .55f * env.weathering);
    bool mortared = params.get_float("mortared", 0) >= .5f;
    PartId face = out.register_part("Split-face granite", "wall.stone");
    PartId bed = out.register_part("Bedding and hearting", "wall.mortar");
    PartId coping = out.register_part("Capstones", "wall.coping");
    PartId weep = out.register_part("Weep holes", "wall.drainage");
    PartId toe = out.register_part("Toe drain", "terrain.gravel");
    PartId earth = out.register_part("Retained embankment", "terrain.soil");
    PartId grass = out.register_part("Turf and joint plants", "vegetation.grass");
    MaterialLibrary& lib = out.custom_materials;
    M granite = rock("weathered_granite", .32f);
    M joint = tinted(lib, mat_id(B::LimeMortar), "earth_packed_joint", mortared ? Vec3{.17f, .155f, .128f} : Vec3{.043f, .035f, .025f},
                     mortared ? .22f : .08f, .92f, D::LimeMortar);
    M pvc = tinted(lib, mat_id(B::CastConcrete), "aged_pvc", {.34f, .33f, .29f}, .42f, .55f, D::None);
    M live = foliage(lib, "stonecrop", {.066f, .096f, .031f}, .49f);
    M fern = foliage(lib, "fern_frond", {.034f, .078f, .017f}, .47f);
    Mesh& stones = out.meshes.emplace_back();
    Mesh fillings{};
    Vec3 phase = Rng(seed.child("weather")).unit_sphere() * 21;
    std::vector<Vec3> crevices{};
    std::vector<float> weeps{};

    M rock(const char* name, float bump) {
        auto m = lib.get(mat_id(B::SierraGranite));
        m.name = name;
        m.bump_strength = bump;
        m.bump_scale = 62;
        m.roughness = .95f;
        m.roughness_variation = .04f;
        m.coat_roughness = .62f; // damp split stone never forms a level film
        m.weathering_tint = {.085f, .079f, .062f};
        return lib.register_material(m);
    }

    // Finished grade. The hillside climbs beside each return and falls away
    // behind the crest, so neither end of the wall leaves a sheer cut.
    float grade(float x, float y) const {
        float side = std::abs(x) - half + .3f;
        float crest = 1 - smoothstep(-back - 1.6f, -back - 6.2f, y);
        float climb = smoothstep(-.35f, -back - .35f, y);
        float lateral = 1 - smoothstep(.2f, 5.4f, side);
        float z = side < 0 && y < -.3f ? 1.f : climb * lateral;
        float lumps = .05f * fbm(phase + Vec3{x, y, 0} * .9f, 3);
        return fill * z * crest + lumps * smoothstep(0, .3f, z) * smoothstep(-.55f, -1.4f, y);
    }

    struct Course { float z, h; };
    std::vector<Course> courses(Seed key, float top) const {
        std::vector<Course> c;
        Rng r(key);
        float z = -.34f;
        while (z < top - .02f) {
            float h = lerpf(.31f, .17f, saturate(z / top)) * r.range(.78f, 1.24f);
            if (top - z - h < .12f) h = top - z;
            c.push_back({z, h});
            z += h;
        }
        return c;
    }

    // One quarry-split block. The front is an irregular pillow bounded by a few
    // fracture planes, then five plain faces run back into the hearting.
    void block(const Mat4& xf, Vec2 lo, Vec2 hi, float depth, float proud, Seed key, int nx, int nz, PartId part, Vec3 tone,
               float shade) {
        Rng r(key);
        Vec2 c[4] = {{lo.x, lo.y}, {hi.x, lo.y}, {hi.x, hi.y}, {lo.x, hi.y}};
        float slack = std::min({.022f, .11f * (hi.x - lo.x), .11f * (hi.y - lo.y)});
        for (auto& p : c) {
            float dx = r.range(-1, 1), dz = r.range(-1, 1);
            p = p + Vec2{dx, dz} * slack;
        }
        Vec3 plane[5];
        for (auto& p : plane) {
            float a = r.uniform() * kTwoPi, tilt = r.range(.16f, .78f), offset = r.range(-.004f, .036f);
            p = {tilt * std::cos(a), tilt * std::sin(a), offset};
        }
        Vec3 off = r.unit_sphere() * 30;
        Vec2 mid = (lo + hi) * .5f;
        auto front = [&](float u, float v) {
            Vec2 q = (c[0] * (1 - u) + c[1] * u) * (1 - v) + (c[3] * (1 - u) + c[2] * u) * v;
            float relief = .055f;
            for (Vec3 p : plane) relief = std::min(relief, p.z + .022f + p.x * (q.x - mid.x) + p.y * (q.y - mid.y));
            Vec3 n = off + Vec3{q.x, q.y, 0} * 7;
            relief = std::max(relief, -.012f) + .012f * fbm(n * 1.6f, 4) + .008f * ridged_fbm(n * 2.9f, 4);
            float ex = std::min(u, 1 - u) * (hi.x - lo.x), ez = std::min(v, 1 - v) * (hi.y - lo.y);
            float rim = std::min(ex, ez) + .007f * gradient_noise(n * 3);
            float spall = .021f * square(1 - smoothstep(-.004f, .021f, rim));
            float ragged = .009f * gradient_noise(n * 2.3f + Vec3(4));
            float ox = ex < 1e-5f ? ragged : 0, oz = ez < 1e-5f ? ragged : 0;
            return Vec3{q.x + ox, proud + relief - spall, q.y + oz};
        };
        Mesh m;
        m.default_material = granite;
        m.default_part = part;
        auto warp = [&](int n) {
            // Cluster rows at the arrises where the split edge turns.
            return [n](float t) {
                float k = t * n;
                float e = .1f / std::max(4, n);
                if (k < .5f) return 0.f;
                if (k > n - .5f) return 1.f;
                return lerpf(e * 1.4f, 1 - e * 1.4f, (k - 1) / (n - 2));
            };
        };
        auto wx = warp(nx), wz = warp(nz);
        patch(m, nx, nz, [&](float u, float v) { return front(wx(u), wz(v)); }, true);
        auto side = [&](auto edge, int n, bool flip) {
            patch(m, n, 2, [&](float u, float v) {
                Vec3 p = edge(u);
                p.y = lerpf(p.y, proud - depth, v);
                Vec3 in{mid.x, p.y, mid.y};
                return lerp(p, in, .08f * v);
            }, flip);
        };
        side([&](float u) { return front(wx(u), 1); }, nx, true);
        side([&](float u) { return front(wx(u), 0); }, nx, false);
        side([&](float u) { return front(0, wz(u)); }, nz, true);
        side([&](float u) { return front(1, wz(u)); }, nz, false);
        geom_ops::compute_normals(m);
        for (Vec3 p : m.positions) {
            Vec3 w = xf.transform_point(p);
            float vein = fbm(off + p * 5, 4), blot = fbm(phase + w * 2.7f, 3);
            Vec3 rgb = tone * (1 + .42f * vein);
            rgb = lerp(rgb, rgb * Vec3{1.28f, .98f, .68f}, saturate(.35f + 1.5f * blot) * .55f * wear); // iron bloom
            float seep = 0;
            for (float x : weeps)
                if (part == face)
                    seep = std::max(seep, smoothstep(.13f, .02f, std::abs(w.x - x + .03f * std::sin(w.z * 13))) *
                                              smoothstep(.36f, .28f, w.z) * smoothstep(-.2f, .16f, w.z));
            float damp = smoothstep(.42f, .02f, w.z + .3f * blot) * (.35f + .65f * env.moisture);
            float grime = saturate(wear * (.9f * seep + .5f * damp * (.6f + 1.4f * vein)));
            rgb = lerp(rgb, {.062f, .058f, .041f}, .85f * grime);
            // Crustose lichen favours the open upper courses.
            float crust = smoothstep(.17f, .3f, fbm(phase + w * 9 + Vec3(5), 3)) * smoothstep(.3f, 1.3f, w.z) * wear;
            rgb = lerp(rgb, {.3f, .315f, .235f}, .6f * crust);
            float nir = lerpf(1.12f * luminance(rgb) + .03f, .34f, .5f * crust);
            m.vertex_albedo.push_back({rgb * shade, nir * shade});
        }
        geom_ops::append_mesh(stones, m, xf);
    }

    Vec3 tone(Rng& r) const {
        constexpr Vec3 palette[] = {{.205f, .197f, .184f}, {.235f, .205f, .163f}, {.158f, .157f, .155f},
                                    {.232f, .186f, .152f}, {.262f, .25f, .224f}, {.121f, .122f, .124f}};
        int i = r.range_int(0, 5);
        return palette[i] * r.range(.8f, 1.16f);
    }

    // Lays random-coursed rubble in a local frame: X along, Y out, Z up.
    // Corner stones alternate between the two faces in successive courses.
    void face_run(const Mat4& xf, float length, Seed key, bool stepped, bool corner0, bool corner1) {
        auto rows = courses(seed.child("rows"), body);
        for (size_t j = 0; j < rows.size(); ++j) {
            auto row = rows[j];
            Rng walk(key.child("walk", j));
            float recede = batter * std::max(0.f, row.z + .5f * row.h) + (bool(j % 2) == stepped ? 0.f : .29f);
            float x0 = corner0 ? recede : 0, end = length - (corner1 ? recede : 0), x = x0 - walk.range(0, .12f);
            for (int i = 0; x < end - .04f; ++i) {
                Seed k = key.child("course", j).child(i);
                Rng r(k);
                float len = row.h * r.range(1.05f, 2.9f);
                if (end - x - len < .19f) len = end - x;
                Vec2 lo{std::max(x, x0), row.z}, hi{x + len, row.z + row.h};
                x += len;
                float middle = (lo.x + hi.x) / 2;
                float wx = xf.transform_point({middle, 0, 0}).x, wy = xf.transform_point({middle, 0, 0}).y;
                // Returns step down to follow the hillside outside them.
                if (stepped && hi.y < grade(std::copysign(half + .42f, wx), wy) - .3f) continue;
                float g = .006f + (mortared ? .007f : .002f);
                float proud = -batter * std::max(0.f, .5f * (lo.y + hi.y)) + r.range(-.012f, .014f);
                Vec2 a = lo + Vec2(g), b = hi - Vec2(g);
                Vec3 c0 = tone(r), c1 = tone(r);
                if (row.h > .21f && len > .3f && r.chance(.22f)) {
                    // Two thin snecks take up the height of a taller neighbour.
                    float cut = lerpf(a.y, b.y, r.range(.38f, .62f));
                    block(xf, a, {b.x, cut - g}, .3f, proud, k.child("lower"), 9, 6, face, c0, 1);
                    block(xf, {a.x, cut + g}, b, .3f, proud - .006f, k.child("upper"), 9, 6, face, c1, 1);
                } else
                    block(xf, a, b, .3f, proud, k, std::clamp(int(len / .026f), 9, 26), std::clamp(int(row.h / .026f), 7, 13), face, c0, 1);
                if (!stepped && row.z > .1f && r.chance(.15f)) crevices.push_back(xf.transform_point({b.x + g, proud - .012f, a.y}));
            }
        }
        // Earth-darkened hearting closes the view through open joints.
        Frame f{fillings, bed, xf};
        float x0 = corner0 ? .5f : 0, x1 = length - (corner1 ? .5f : 0);
        auto core = geom_ops::make_box({(x1 - x0) / 2, .5f * (thick - .09f), .5f * (body + .34f)}, joint, bed, 1);
        for (auto& p : core.positions) p.y -= batter * std::max(0.f, p.z + .5f * (body - .34f));
        geom_ops::compute_normals(core);
        f.shift((x0 + x1) / 2, -.062f - .5f * (thick - .09f), .5f * (body - .34f)).add(core);
    }

    void caps(const Mat4& xf, float x0, float x1, float inner, Seed key) {
        float x = x0, setback = -batter * body;
        for (int i = 0; x < x1 - .05f; ++i) {
            Seed k = key.child("slab", i);
            Rng r(k);
            float len = r.range(.58f, 1.12f);
            if (x1 - x - len < .5f) len = x1 - x;
            float lift = r.range(-.006f, .009f), tall = cap + r.range(-.014f, .018f), yaw = r.range(-.006f, .006f);
            Vec3 colour = tone(r) * 1.08f;
            Mat4 seat = xf * at(x + len / 2, setback, body + lift) * Mat4::rotation_z(yaw);
            block(seat, {-len / 2 + .005f, 0}, {len / 2 - .005f, tall}, .2f, .055f, k, 20, 6, coping, colour, 1);
            // Bush-hammered top, slightly dished, with ragged long edges.
            Mesh m;
            m.default_material = granite;
            m.default_part = coping;
            Vec3 off = r.unit_sphere() * 14;
            float rear = -thick - .05f + inner;
            patch(m, 24, 15, [&](float u, float v) {
                float px = (u - .5f) * (len - .01f), py = lerpf(rear, .062f, v);
                float ex = (.5f - std::abs(u - .5f)) * len, ey = std::min(v, 1 - v) * (.062f - rear);
                float rim = square(1 - smoothstep(0, .03f, std::min(ex, ey)));
                float rough = fbm(off + Vec3{px, py, 0} * 6, 4);
                return Vec3{px, py + .012f * rough * (v < .5f ? -1.f : 1.f), tall + .0035f + .011f * rough - .024f * rim};
            });
            patch(m, 24, 2, [&](float u, float v) {
                float px = (u - .5f) * (len - .01f), rough = fbm(off + Vec3{px, rear, 0} * 6, 4);
                return Vec3{px, rear - .012f * rough, lerpf(0, tall - .02f + .011f * rough, v)};
            }, true);
            for (float s : {-1.f, 1.f})
                patch(m, 12, 2, [&](float u, float v) {
                    return Vec3{s * (len / 2 - .005f), lerpf(rear, .05f, u), lerpf(0, tall - .012f, v)}; }, s < 0);
            geom_ops::compute_normals(m);
            for (Vec3 p : m.positions) {
                Vec3 w = seat.transform_point(p);
                float vein = fbm(off + p * 6, 4), crust = smoothstep(.1f, .26f, fbm(phase + w * 7.3f, 3)) * wear;
                float soil = smoothstep(-.12f, -.5f, p.y - .1f * vein) * .5f;
                Vec3 rgb = lerp(colour * (1.05f + .4f * vein), {.29f, .3f, .22f}, .5f * crust);
                rgb = lerp(rgb, {.075f, .063f, .042f}, soil);
                m.vertex_albedo.push_back({rgb, lerpf(1.12f * luminance(rgb) + .03f, .33f, .4f * crust)});
            }
            geom_ops::append_mesh(stones, m, seat);
            x += len;
        }
    }

    void masonry() {
        for (float x = -half + 1.25f; x < half - .8f; x += 2.5f) weeps.push_back(x + .1f * std::sin(x * 9));
        face_run(at(-half, 0, 0), 2 * half, seed.child("front"), false, true, true);
        for (float s : {-1.f, 1.f}) {
            // Right-handed frames with local Y facing away from the fill.
            Mat4 side = s > 0 ? Mat4::from_basis(-Y, X, Z, {half, 0, 0}) : Mat4::from_basis(Y, -X, Z, {-half, -back, 0});
            Seed k = seed.child("return", s > 0);
            face_run(side, back, k, true, s > 0, s < 0);
            caps(side, s > 0 ? thick + .02f + batter * body : 0, s > 0 ? back : back - thick - .02f - batter * body, 0, k);
        }
        caps({}, -half + batter * body - .055f, half - batter * body + .055f, 0, seed.child("coping"));
        Frame f{fillings, weep};
        for (float x : weeps) {
            Mat4 pipe = at(x, -.02f, .3f) * Mat4::rotation_x(-kHalfPi - .05f) * at(0, 0, -.2f);
            f.local(pipe).add(geom_ops::make_hollow_cylinder(.036f, .041f, .285f, 24, 1, pvc, weep));
            f.local(pipe).add(geom_ops::make_cylinder(.036f, .036f, .1f, 20, 1, mat_id(B::DarkInterior), weep));
        }
    }

    void embankment() {
        CutoutVolume berm;
        berm.kind = CutoutVolume::Kind::EmbankmentBerm;
        berm.center = {0, -.5f * back - .55f, 0};
        berm.half_extents = {half - .5f, .5f * back - .1f, 1};
        berm.target_z = fill - .16f;
        berm.blend_width = .34f;
        berm.surface_material = mat_id(B::SierraSoil);
        out.cutouts.push_back(berm);
        berm.center.y = -back - 1.4f;
        berm.half_extents = {half - .6f, .4f, 1};
        berm.target_z = .66f * fill;
        berm.blend_width = 2.6f;
        out.cutouts.push_back(berm);

        Mesh m;
        m.name = "Backfill";
        m.default_material = mat_id(B::MossLichen);
        m.default_part = earth;
        float hx = half + 5.7f, y0 = -.5f * thick - .13f, y1 = -back - 6.6f;
        auto surface = [&](int nx, int ny, float xa, float xb, float ya, float yb) {
            patch(m, nx, ny, [&](float u, float v) {
                float x = lerpf(xa, xb, u), y = lerpf(ya, yb, v), z = grade(x, y);
                return Vec3{x, y, z + .012f * gradient_noise(phase + Vec3{x, y, 0} * 9) * smoothstep(.02f, .2f, z) - .03f * smoothstep(.12f, 0, z)};
            }, true);
        };
        float inner = half - .29f;
        surface(110, 110, -inner, inner, y0, y1);
        surface(46, 110, -hx, -inner - .02f, y0 + .2f, y1);
        surface(46, 110, inner + .02f, hx, y0 + .2f, y1);
        geom_ops::compute_normals(m);
        for (size_t i = 0; i < m.indices.size(); i += 3) {
            Vec3 p = m.positions[m.indices[i]];
            float bare = .5f * fbm(phase + p * 1.9f, 3) + smoothstep(-.95f, -.5f, p.y) * (std::abs(p.x) < half ? 1.f : 0.f);
            m.face_materials.push_back(mat_id(bare > .42f ? B::SierraSoil : B::MossLichen));
        }
        out.meshes.push_back(std::move(m));
    }

    void drain() {
        std::array<InstanceGroup, 5> chips;
        for (int i = 0; i < 5; ++i) {
            Prototype p;
            p.name = "Crushed granite";
            RockOptions o;
            o.subdivisions = 1;
            o.fracture_planes = 9;
            o.fracture_strength = .55f;
            o.part = toe;
            o.flatten_bottom = 0;
            o.material = granite;
            p.meshes.push_back(geom_ops::make_displaced_rock(seed.child("chip", i), {1, .78f, .62f}, o));
            chips[i].prototype_index = out.add_prototype(std::move(p));
        }
        for (int i = 0; i < int(2 * half * 620); ++i) {
            Rng r(seed.child("gravel", i));
            float x = r.range(-half - .22f, half + .22f), t = r.uniform(), y = .015f + .62f * t;
            y += .07f * gradient_noise(phase + X * (x * 1.7f));
            if (r.chance(.035f)) y += r.range(.05f, .4f);
            float size = r.range(.013f, .034f), crown = .03f * (1 - smoothstep(.38f, .66f, y)) + .0f * t;
            float a = r.uniform() * kTwoPi, b = r.uniform() * kTwoPi, grey = r.range(.55f, 1.25f), warm = r.range(-.1f, .12f);
            float bury = r.range(-.35f, .75f);
            InstanceState st;
            st.tint_scale = Vec3{1 + warm, 1, 1 - warm} * grey;
            chips[r.range_int(0, 4)].add(at(x, y, crown + bury * size) * Mat4::rotation_z(a) * Mat4::rotation_x(b) * Mat4::scale(size), st);
        }
        for (auto& g : chips) out.instances.push_back(std::move(g));
        // Dirty fines between the chips.
        Frame{fillings, toe}.box({0, .3f, -.13f}, {2 * half + .3f, .62f, .29f}, mat_id(B::GravelRoad), .012f);
    }

    uint32_t clump(Seed key, bool frond) {
        Prototype p;
        p.name = frond ? "Polypody" : "Stonecrop";
        auto& m = p.meshes.emplace_back();
        if (frond) {
            for (int i = 0; i < 9; ++i) {
                Rng r(key.child(i));
                float len = r.range(.1f, .2f), rise = r.range(-1.1f, -.2f), yaw = (i - 4) * .33f + r.range(-.1f, .1f), tint = r.range(-.6f, .5f);
                Mat4 base = Mat4::rotation_z(yaw) * Mat4::rotation_y(rise);
                for (int k = 2; k < 15; ++k) {
                    float t = k / 15.f;
                    for (float s : {-1.f, 1.f})
                        leaf(m, base * at(t * len, 0, -.5f * len * t * t) * Mat4::rotation_z(s * 1.2f),
                             .3f * len * std::sin(kPi * std::pow(t, .7f)) + .004f,
                             [](float q) { return .17f * (1 - q * q); }, .2f, .1f, fern, grass, tint, 2);
                }
            }
        } else {
            for (int i = 0; i < 46; ++i) {
                Rng r(key.child(i));
                Vec2 d = r.disk();
                Vec3 root{.07f * d.x, .055f * d.y + .02f, r.range(-.012f, .02f)};
                float turn = r.uniform() * kTwoPi;
                for (int k = 0; k < 6; ++k)
                    leaf(m, Mat4::translation(root) * Mat4::rotation_z(turn + k * kPi / 3) * Mat4::rotation_y(-.7f), .015f,
                         [](float q) { return .3f * std::sin(kPi * std::pow(q, .7f)); }, .1f, .2f, live, grass, r.range(-.8f, .8f), 2);
            }
        }
        geom_ops::compute_normals(m);
        return out.add_prototype(std::move(p));
    }

    void planting() {
        InstanceGroup crop, ferns;
        crop.prototype_index = clump(seed.child("sedum"), false);
        ferns.prototype_index = clump(seed.child("fern"), true);
        for (size_t i = 0; i < crevices.size(); ++i) {
            Rng r(seed.child("rooted", i));
            float size = r.range(.55f, 1.25f), roll = r.range(-.3f, .3f), tone = r.range(.75f, 1.2f);
            InstanceState st;
            st.tint_scale = Vec3(tone);
            Vec3 p = crevices[i];
            if (p.z < 1.05f && r.chance(.45f))
                ferns.add(Mat4::translation(p) * Mat4::rotation_y(roll) * Mat4::rotation_z(kHalfPi) * Mat4::scale(size), st);
            else
                crop.add(Mat4::translation(p) * Mat4::rotation_y(roll) * Mat4::scale(size), st);
        }
        out.instances.push_back(std::move(crop));
        out.instances.push_back(std::move(ferns));
        std::array<InstanceGroup, 3> rank;
        for (int i = 0; i < 3; ++i)
            rank[i].prototype_index = tuft(out, seed.child("rank", i), grass, 82, .06f, {.12f, .34f}, .95f,
                                           saturate(.2f + .6f * dormancy(env)), true);
        // Unmown bunchgrass leans over the coping and closes the gravel edge.
        for (int i = 0; i < int(half * 46); ++i) {
            Rng r(seed.child("crest", i));
            float x = r.range(-half + .3f, half - .3f), back = r.uniform();
            back *= r.uniform();
            float y = -batter * body - thick - .1f - .7f * back;
            float lush = gradient_noise(phase + X * (x * 1.1f)), spin = r.uniform() * kTwoPi, size = r.range(.55f, 1.15f) * (1 + .5f * lush);
            float tone = r.range(.75f, 1.15f), pick = r.uniform();
            if (pick > .62f + 1.2f * lush) continue;
            InstanceState st;
            st.tint_scale = Vec3(tone);
            rank[r.range_int(0, 2)].add(at(x, y, grade(x, y) - .01f) * Mat4::rotation_z(spin) * Mat4::scale(size), st);
        }
        for (int i = 0; i < int(half * 13); ++i) {
            Rng r(seed.child("verge", i));
            float x = r.range(-half - .4f, half + .4f), y = r.range(.58f, .82f), spin = r.uniform() * kTwoPi, size = r.range(.3f, .75f);
            InstanceState st;
            st.tint_scale = Vec3(r.range(.75f, 1.15f));
            rank[r.range_int(0, 2)].add(at(x, y, 0) * Mat4::rotation_z(spin) * Mat4::scale(size), st);
        }
        for (auto& g : rank) out.instances.push_back(std::move(g));
        lawn(out, seed.child("lawn"), grass, env, {0, -.5f}, {half + 7, 12.5f}, 25,
             [&](float x, float y) {
                 if (std::abs(x) < half + .18f && y > -batter * body - thick - .13f)
                     return y > .67f + .07f * gradient_noise(phase + X * (x * 1.7f));
                 return !(std::abs(x) < half + .03f && std::abs(x) > half - .66f && y < 0 && y > -back - .1f);
             },
             [&](float x, float y) { return grade(x, y); });
    }

    void build() {
        stones.name = "Granite masonry";
        masonry();
        fillings.name = "Hearting, toe bed and weeps";
        drain();
        out.meshes.push_back(std::move(fillings));
        out.bounds = geom_ops::compute_asset_bounds(out);
        embankment();
        planting();
        auto& h = out.terrain_hint;
        yard(h, 34);
        h.preferred_target_z = .5f * height;
        h.preferred_camera_dist = 10;
        for (auto& m : out.meshes) trim(m);
        geom_ops::populate_surface_attrs(out);
        double volume = 2 * (half + back) * (height + .34) * thick;
        out.estimated_mass_kg = volume * .84 * 2670;
        for (auto& m : out.meshes) {
            for (auto& a : m.attrs) {
                a.drip_factor *= .22f; // split faces shed water in broken drips
                a.wear = wear * (.1f + .3f * a.drip_factor);
                a.moisture = .12f * env.moisture * smoothstep(.5f, 0, a.height_above_ground);
            }
        }
    }
};

bool generate_asset(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out = {};
    out.asset_name = "stone_retaining_wall_segment";
    out.category = "structure.retaining";
    out.meshes.reserve(5);
    Wall{out, seed, env, params}.build();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("stone_retaining_wall_segment", "structure.retaining",
                    "Battered split-granite retaining wall with capstones, weep holes, returns and a gravel toe drain",
                    generate_asset)
