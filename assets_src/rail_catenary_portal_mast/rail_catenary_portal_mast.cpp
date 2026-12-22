#include "sierra/geom_ops.hpp"
#include "sierra/plugin.hpp"

#include <algorithm>
#include <cmath>
#include <functional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace {
using namespace sierra;
using namespace sierra::geom_ops;
using B = BuiltinMaterial;
using Mat = MaterialId;

constexpr Vec3 X{1, 0, 0}, Y{0, 1, 0}, Z{0, 0, 1};
constexpr float sides[] = {-1, 1};

// 136 lb/yd flat-bottom rail at 1435 mm gauge.
constexpr float railSeat = .5f * 1.435f + .0373f, plateRise = .019f;

constexpr Mat concrete = mat_id(B::WeatheredConcrete);

Mat4 along(Vec3 p, Vec3 axis) {
    auto b = Basis::from_normal(axis);
    return Mat4::from_basis(b.tangent, b.bitangent, b.normal, p);
}

Vec3 radial(float a) {
    return {std::cos(a), std::sin(a), 0};
}

struct Fabrication : Mesh {
    Fabrication(const char* label, PartId part) {
        name = label;
        default_part = part;
    }

    void box(Vec3 p, Vec3 half, Mat mat, float bevel = .002f, Mat4 rotation = {}) {
        append_mesh(*this, make_beveled_box(half, bevel, mat, default_part), Mat4::translation(p) * rotation);
    }

    void rod(Vec3 a, Vec3 b, float r, Mat mat, int n = 16, float end = -1) {
        append_mesh(*this, make_cylinder(r, end < 0 ? r : end, length(b - a), n, 1, mat, default_part),
                    along(a, b - a));
    }

    void pipe(Vec3 a, Vec3 b, float inner, float outer, Mat mat, int n = 24) {
        append_mesh(*this, make_hollow_cylinder(inner, outer, length(b - a), n, 1, mat, default_part),
                    along(a, b - a));
    }

    // Flat bar whose thin direction follows `face`.
    void bar(Vec3 a, Vec3 b, Vec3 face, float width, float thick, Mat mat) {
        Vec3 d = normalize(b - a), w = normalize(cross(face, d));
        // Rolled edges are invisible on hoop facets and pen strokes.
        float edge = thick < .003f || length(b - a) < .13f ? 0 : std::min(.0015f, thick * .3f);
        box((a + b) * .5f, {width * .5f, thick * .5f, length(b - a) * .5f}, mat, edge,
            Mat4::from_basis(w, cross(d, w), d, {}));
    }

    void hexBolt(Vec3 p, Vec3 n, float r, Mat mat) {
        rod(p, p + n * (.18f * r), 1.55f * r, mat, 12);
        rod(p + n * (.18f * r), p + n * (.95f * r), r, mat, 6);
        rod(p + n * (.95f * r), p + n * (1.5f * r), .55f * r, mat, 7);
    }
};

// One cross section of a swept symmetric bar. `lo`, `hi` and `top` plane the
// section off, which is how switch points and frog noses are machined.
struct Station {
    Vec3 p, right;
    float lo = -1, hi = 1, top = 1;
};

struct Section {
    std::vector<Vec2> half; // Right-hand outline from the bottom edge to the crown
    std::vector<Mat> mats;  // One per outline segment
};

// Extrude a mirrored outline. Vertices are split per segment so rolled fillets
// shade smoothly while flange edges stay crisp.
void sweep(Mesh& m, const Section& s, std::span<const Station> path, Vec3 up = Z, float jitter = 0) {
    struct Edge {
        size_t a, b;
        Mat mat;
    };
    size_t n = s.half.size();
    bool pointed = s.half.back().x < 1e-6f;
    size_t count = pointed ? 2 * n - 1 : 2 * n;
    auto outline = [&](size_t i) { return i < n ? s.half[i] : s.half[count - 1 - i] * Vec2{-1, 1}; };
    std::vector<Edge> edges;
    for (size_t i = 0; i < count; ++i) {
        size_t j = (i + 1) % count;
        size_t k = i + 1 < n ? i : count - 2 - i;
        if (!pointed && i == n - 1) k = n - 2;
        if (j == 0) k = 0;
        edges.push_back({i, j, s.mats[std::min(k, s.mats.size() - 1)]});
    }
    Mesh bar;
    bar.default_part = m.default_part;
    bar.default_material = s.mats.front();
    std::vector<Vec2> cut(count), face(count);
    float run = 0;
    size_t stride = count * 2;
    for (size_t j = 0; j < path.size(); ++j) {
        auto& st = path[j];
        if (j) run += length(st.p - path[j - 1].p);
        for (size_t i = 0; i < count; ++i) {
            Vec2 q = outline(i);
            cut[i] = {clampf(q.x, st.lo, st.hi), std::min(q.y, st.top)};
        }
        for (size_t i = 0; i < count; ++i) {
            Vec2 d = cut[edges[i].b] - cut[edges[i].a];
            float len = length(d);
            face[i] = len > 1e-6f ? Vec2{d.y / len, -d.x / len} : Vec2{0, 1};
        }
        for (size_t i = 0; i < count; ++i)
            for (int e = 0; e < 2; ++e) {
                size_t k = e ? edges[i].b : edges[i].a;
                Vec2 other = face[e ? (i + 1) % count : (i + count - 1) % count];
                Vec2 v = dot(face[i], other) > .72f ? face[i] + other : face[i];
                bar.positions.push_back(st.p + st.right * cut[k].x + up * cut[k].y);
                bar.normals.push_back(normalize(st.right * v.x + up * v.y));
                bar.uvs.push_back({run, float(k) * .02f});
                SurfaceAttrs a;
                a.color_jitter = clampf(jitter + .8f * gradient_noise(st.p * 1.7f + Vec3(3.1f)), -1, 1);
                bar.attrs.push_back(a);
            }
        if (!j) continue;
        for (size_t i = 0; i < count; ++i) {
            uint32_t a = (j - 1) * stride + 2 * i, b = a + 1, c = a + stride, d = c + 1;
            bar.indices.insert(bar.indices.end(), {a, c, d, a, d, b});
            bar.face_materials.insert(bar.face_materials.end(), 2, edges[i].mat);
        }
    }
    compute_tangents(bar);
    append_mesh(m, bar);
    // The outline is monotone in height, so ladder rungs triangulate its ends.
    for (int e = 0; e < 2; ++e) {
        auto& st = e ? path.back() : path.front();
        Vec3 normal = normalize(cross(up, st.right)) * (e ? 1.f : -1.f);
        Mesh cap;
        cap.default_part = m.default_part;
        cap.default_material = s.mats.front();
        for (Vec2 q : s.half)
            for (float side : sides) {
                float x = clampf(q.x * side, st.lo, st.hi), y = std::min(q.y, st.top);
                cap.positions.push_back(st.p + st.right * x + up * y);
                cap.normals.push_back(normal);
                cap.uvs.push_back({x, y});
            }
        for (uint32_t i = 0; i + 1 < n; ++i) {
            uint32_t a = 2 * i, b = a + 1, c = a + 2, d = a + 3;
            if (e)
                cap.indices.insert(cap.indices.end(), {a, c, d, a, d, b});
            else
                cap.indices.insert(cap.indices.end(), {a, d, c, a, b, d});
        }
        compute_tangents(cap);
        append_mesh(m, cap);
    }
}

// Break shading normals across cleavage edges so crushed stone keeps its facets.
Mesh crease(const Mesh& src, float cosine) {
    std::vector<std::vector<uint32_t>> fans(src.positions.size());
    std::vector<Vec3> face(src.triangle_count());
    for (uint32_t t = 0; t < face.size(); ++t) {
        const uint32_t* v = &src.indices[3 * t];
        face[t] = normalize(cross(src.positions[v[1]] - src.positions[v[0]], src.positions[v[2]] - src.positions[v[0]]));
        for (int k = 0; k < 3; ++k) fans[v[k]].push_back(t);
    }
    Mesh m;
    m.name = src.name;
    m.default_material = src.default_material;
    m.default_part = src.default_part;
    for (uint32_t t = 0; t < face.size(); ++t)
        for (int k = 0; k < 3; ++k) {
            uint32_t v = src.indices[3 * t + k];
            Vec3 n;
            for (uint32_t f : fans[v])
                if (dot(face[f], face[t]) > cosine) n += face[f];
            m.indices.push_back(m.positions.size());
            m.positions.push_back(src.positions[v]);
            m.normals.push_back(normalize(n));
            m.uvs.push_back(src.uvs[v]);
        }
    compute_tangents(m);
    ensure_attrs(m);
    return m;
}

CurveSet strand(const char* name, PartId part, Mat material) {
    CurveSet c;
    c.name = name;
    c.type = CurveSet::CurveType::RoundBSpline;
    c.part = part;
    c.material = material;
    return c;
}

// Repeated end knots carry the spline all the way to its terminals.
void wire(CurveSet& c, float r, std::vector<Vec3> points) {
    Vec3 first = points.front(), last = points.back();
    points.insert(points.begin(), first);
    points.push_back(last);
    c.add_strand(points, std::vector<float>(points.size(), r));
}

struct Tie {
    float x, y, half, yaw = 0;
};

// Everything below the wheel: ballast prism, sleepers, plates, clips and rail.
struct Permanent {
    AssetGeometry& out;
    Seed seed;
    EnvState env;
    Vec3 grain;
    static constexpr int variants = 14; // Distinct ballast stones
    float tieTop;
    bool cement;
    uint32_t clasts = 0;
    float stonePitch = .0405f; // Mean spacing of surface stones
    std::vector<Tie> ties;
    std::function<Vec2(float)> crest;        // Ballast crest limits at a given y
    std::function<float(float, float)> rail; // Lateral distance to the nearest rail centreline
    std::function<float(float, float)> dig;  // Optional excavation below the crest
    float yMin = -8, yMax = 8;
    PartId stone, sleeper, steel, fixing, weed;
    Mat granite, fines, creosote, precast, oxide, headSide, running, spring, snow;
    Section section;

    Mat finish(const char* name, B base, Vec3 rgb, float nir, float roughness, float metal = 0, float coat = 0,
               bool detail = false) {
        auto m = out.custom_materials.get(mat_id(base));
        m.name = name;
        m.reflectance = Spectrum12::from_rgb_and_nir(rgb, nir);
        m.roughness = roughness;
        m.metallic = metal;
        m.coat_weight = coat;
        m.coat_roughness = roughness * .6f;
        m.weathering_tint = rgb * .5f + Vec3{.03f, .022f, .014f};
        if (!detail) m.micro_detail = MicroDetailType::None;
        if (base == B::DefaultNeutral) {
            m.moisture_darkening = .12f;
            m.roughness_variation = .06f;
        }
        return out.custom_materials.register_material(m);
    }

    Permanent(AssetGeometry& asset, Seed root, const AssetParams& params, EnvState state, float top)
        : out(asset), seed(root), env(state), tieTop(top) {
        grain = Rng(seed.child("grain")).unit_sphere() * 23;
        cement = params.get_string("ties", "timber") == "concrete";
        stone = out.register_part("Crushed granite ballast", "rail.ballast");
        sleeper = out.register_part("Sleepers", "rail.tie");
        steel = out.register_part("Running rails", "rail.rail");
        fixing = out.register_part("Tie plates and fastenings", "rail.fastening");
        weed = out.register_part("Trackside weeds", "vegetation.grass");
        float w = env.weathering;
        granite = finish("rail_ballast_granite", B::SierraGranite, {.168f, .165f, .16f}, .198f, .84f, 0, 0, true);
        fines = finish("rail_ballast_fines", B::GravelRoad, {.082f, .072f, .06f}, .115f, .93f, 0, 0, true);
        creosote = finish("rail_creosote_oak", B::WeatheredTimber, {.07f, .052f, .038f}, .15f, .86f);
        // A sand-textured finish: steam-cured sleepers do not grow lichen like cast footings.
        precast = finish("rail_precast_concrete", B::LimeMortar, {.215f, .207f, .19f}, .25f, .84f, 0, 0, true);
        oxide = finish("rail_mill_oxide", B::RustedSteel,
                       lerp({.084f, .064f, .052f}, {.102f, .068f, .050f}, w), .145f, .82f, .08f, 0, true);
        headSide = finish("rail_burnished_shoulder", B::RustedSteel, {.15f, .118f, .095f}, .18f, .48f, .6f);
        running = finish("rail_running_band", B::GalvanizedSteel, {.7f, .69f, .67f}, .72f, .4f, 1);
        spring = finish("rail_spring_steel", B::RustedSteel, {.055f, .036f, .026f}, .09f, .62f, .25f);
        snow = finish("rail_settled_snow", B::DefaultNeutral, {.84f, .87f, .92f}, .76f, .88f);
        section = {{{.0762f, 0},
                    {.0762f, .0105f},
                    {.071f, .0135f},
                    {.043f, .0195f},
                    {.022f, .028f},
                    {.0118f, .042f},
                    {.0088f, .066f},
                    {.0088f, .1f},
                    {.0112f, .119f},
                    {.0195f, .1345f},
                    {.0345f, .1425f},
                    {.0373f, .1475f},
                    {.0373f, .171f},
                    {.0352f, .1785f},
                    {.0295f, .1832f},
                    {.0235f, .1849f},
                    {0, .1862f}},
                   {oxide, oxide, oxide, oxide, oxide, oxide, oxide, oxide, oxide, oxide, oxide, oxide, headSide,
                    headSide, running, running}};
        auto& h = out.terrain_hint;
        h.slope_deg = 0;
        h.relief_amplitude = .05f;
        h.ground_material = mat_id(B::SierraSoil);
        h.accent_material = mat_id(B::SierraSoil);
        h.accent_radius = 7;
        h.grass_density = .8f;
        h.patch_radius = 24;
    }

    uint32_t group(Prototype p) {
        uint32_t id = out.instances.size();
        out.instances.emplace_back().prototype_index = out.add_prototype(std::move(p));
        return id;
    }

    uint32_t group(Fabrication m) {
        Prototype p;
        p.name = m.name;
        p.meshes.push_back(std::move(m));
        return group(std::move(p));
    }

    // Finished ballast surface. Shoulders fall at 1:1.6 and the module ends
    // spill outward so neighbouring modules bury each other's toes.
    float bed(float x, float y) const {
        Vec2 lim = crest(clampf(y, yMin, yMax));
        float side = std::max(lim.x - x, x - lim.y);
        float end = std::max(yMin - y, y - yMax) + .08f;
        float d = side > 0 && end > 0 ? std::hypot(side, end) : std::max(side, end);
        float z = tieTop - .03f - .625f * std::max(0.f, d);
        z -= .02f * smoothstep(-.2f, .15f, d);
        z -= .022f * smoothstep(.16f, .07f, rail(x, y));
        if (dig) z -= dig(x, y);
        return z + .02f * fbm(grain + Vec3{x, y, 0} * 1.9f, 3);
    }

    bool onTie(float x, float y, float margin) const {
        for (auto& t : ties) {
            float dy = y - t.y;
            if (std::abs(dy) > .7f) continue;
            float c = std::cos(t.yaw), s = std::sin(t.yaw);
            float u = c * (x - t.x) + s * dy, v = c * dy - s * (x - t.x);
            if (std::abs(u) < t.half + margin && std::abs(v) < .114f + margin) return true;
        }
        return false;
    }

    template <class Keep> void ballast(Keep keep, float reach = 1.3f) {
        Vec2 lo{1e9f, yMin - reach}, hi{-1e9f, yMax + reach};
        for (float y = yMin; y <= yMax; y += .5f) {
            Vec2 c = crest(y);
            lo.x = std::min(lo.x, c.x - reach);
            hi.x = std::max(hi.x, c.y + reach);
        }
        Mesh floor;
        floor.name = "Fouled lower ballast";
        floor.default_part = stone;
        floor.default_material = fines;
        int nx = int((hi.x - lo.x) / .09f), ny = int((hi.y - lo.y) / .09f);
        for (int j = 0; j <= ny; ++j)
            for (int i = 0; i <= nx; ++i) {
                float x = lerpf(lo.x, hi.x, float(i) / nx), y = lerpf(lo.y, hi.y, float(j) / ny);
                floor.positions.push_back({x, y, std::max(-.3f, bed(x, y) - .024f)});
                floor.uvs.push_back({x, y});
                if (i == nx || j == ny) continue;
                uint32_t a = j * (nx + 1) + i, b = a + 1, d = a + nx + 1, c = d + 1;
                floor.indices.insert(floor.indices.end(), {a, b, c, a, c, d});
            }
        compute_tangents(floor);
        out.meshes.push_back(std::move(floor));

        uint32_t first = clasts = out.instances.size();
        for (int i = 0; i < variants; ++i) {
            RockOptions o;
            o.part = stone;
            o.material = granite;
            o.subdivisions = 2;
            o.fracture_planes = 8 + i % 4;
            o.fracture_strength = .66f;
            o.ridge_strength = .05f;
            o.micro_roughness = .02f;
            o.flatten_bottom = 0;
            Prototype p;
            p.name = "Angular ballast stone";
            p.meshes.push_back(crease(make_displaced_rock(seed.child("clast", i), Vec3(1), o), .9f));
            group(std::move(p));
        }
        const float step = stonePitch;
        int columns = int((hi.x - lo.x) / step), rows = int((hi.y - lo.y) / step);
        for (int j = 0; j < rows; ++j)
            for (int i = 0; i < columns; ++i) {
                Rng r(seed.child("ballast", uint64_t(j) * columns + i));
                float dx = r.uniform(), dy = r.uniform(), pick = r.uniform();
                float x = lo.x + (i + dx) * step, y = lo.y + (j + dy) * step;
                if (!keep(x, y)) continue;
                float size = (.0205f + .0165f * pick * std::sqrt(pick)) * (.3f + .7f * step / .0405f);
                float z = bed(x, y);
                bool stray = false;
                if (z < -.012f) {
                    // Runaway stones thin out with distance from the toe.
                    if (r.uniform() > .3f * std::exp(z * 6.5f)) continue;
                    z = 0;
                } else if (onTie(x, y, .35f * size)) {
                    if (r.uniform() > .016f || rail(x, y) < .22f) continue;
                    z = tieTop + .3f * size;
                    size *= .72f;
                    stray = true;
                }
                float lift = r.range(-.35f, .3f);
                Vec3 pole = r.unit_sphere();
                float spin = r.uniform() * kTwoPi;
                Mat4 xf = Mat4::translation({x, y, z + (stray ? 0 : lift * size)}) * along({}, pole) *
                          Mat4::rotation_z(spin);
                float sy = r.range(.62f, .98f), sz = r.range(.5f, .85f);
                InstanceState st;
                float near = smoothstep(.55f, .06f, rail(x, y)) * (.35f + .5f * env.weathering);
                float mud = saturate(.5f + 1.3f * fbm(grain + Vec3{x, y, 4} * .7f, 3)) * .34f * env.age;
                float tone = r.range(.5f, 1.32f);
                float hue = r.uniform();
                Vec3 tint = Vec3(tone) * lerp({.93f, .97f, 1.03f}, {1.06f, .98f, .88f}, hue);
                tint = tint * lerp(Vec3(1), {.66f, .50f, .38f}, near);
                st.tint_scale = tint * lerp(Vec3(1), {.70f, .61f, .50f}, mud);
                st.nir_scale = luminance(st.tint_scale) * 1.04f;
                out.instances[first + r.range_int(0, variants - 1)].add(xf * Mat4::scale({size, size * sy, size * sz}),
                                                                       st);
            }
        if (env.snow_load > .3f) {
            // Drifted snow fills the cribs before it buries the rail.
            Mesh drift = out.meshes.back();
            drift.name = "Crib snow";
            drift.default_material = snow;
            for (auto& p : drift.positions)
                p.z += .03f + .11f * env.snow_load * (.75f + .5f * value_noise(p * 2.3f + grain));
            compute_normals(drift);
            compute_tangents(drift);
            out.meshes.push_back(std::move(drift));
        }
    }

    // Loose crushed stone dressing around a foundation, thinning outward.
    void apron(const char* tag, Vec2 centre, Vec2 half, int count) {
        for (int i = 0; i < count; ++i) {
            Rng r(seed.child(tag, i));
            float u = r.range(-1, 1), v = r.range(-1, 1), pick = r.uniform();
            float edge = std::max(std::abs(u), std::abs(v)) + .3f * fbm(grain + Vec3{u, v, 3} * 2.2f, 3);
            if (r.uniform() < smoothstep(.62f, 1, edge)) continue;
            float size = .009f + .024f * pick * pick, tone = r.range(.45f, 1.1f);
            InstanceState st;
            st.tint_scale = Vec3{1.03f, .97f, .88f} * tone;
            st.nir_scale = tone;
            Mat4 xf = Mat4::translation({centre.x + u * half.x, centre.y + v * half.y, .15f * size}) * along({}, r.unit_sphere());
            out.instances[clasts + r.range_int(0, variants - 1)].add(xf * Mat4::scale({size, size * .8f, size * .6f}), st);
        }
    }

    // Hewn faces with drying checks that follow the grain, plus plate rust.
    Mesh timber(int variant, float half) const {
        Seed local = seed.child("sleeper", variant);
        Rng r(local);
        struct Check {
            float y, from, to, width, depth, phase;
        };
        std::vector<Check> checks;
        for (int i = 0; i < 7; ++i) {
            float y = r.range(-.095f, .095f), mid = r.range(-1.2f, 1.2f), len = r.range(.25f, .95f);
            float width = r.range(.0028f, .0075f) * (.5f + env.weathering), depth = r.range(.006f, .02f);
            checks.push_back({y, mid - len, mid + len, width, depth, r.uniform() * kTwoPi});
        }
        Vec3 shift = r.unit_sphere() * 19;
        float bleach = r.uniform();
        std::vector<Vec2> ring; // y, z around the exposed faces
        constexpr float hw = .1143f, deep = .178f;
        for (int i = 0; i <= 9; ++i) ring.push_back({hw, lerpf(-deep, -.007f, i / 9.f)});
        for (int i = 0; i <= 46; ++i) ring.push_back({lerpf(hw - .007f, -hw + .007f, i / 46.f), 0});
        for (int i = 0; i <= 9; ++i) ring.push_back({-hw, lerpf(-.007f, -deep, i / 9.f)});
        Mesh m;
        m.name = "Creosoted sleeper";
        m.default_part = sleeper;
        m.default_material = creosote;
        int n = ring.size(), length = 72;
        auto push = [&](float x, Vec2 q, float recess) {
            Vec3 p{x, q.x, q.y};
            bool top = q.y > -.004f;
            float fiber = gradient_noise(shift + p * Vec3{1.6f, 130, 130});
            float broad = fbm(shift + p * Vec3{1.1f, 9, 9}, 3);
            float split = 0;
            for (auto& c : checks) {
                float t = (x - c.from) / (c.to - c.from);
                if (t <= 0 || t >= 1 || !top) continue;
                float centre = c.y + .009f * std::sin(x * 3.1f + c.phase) + .006f * gradient_noise(shift + X * (x * 9));
                float open = c.width * std::sin(kPi * t);
                split = std::max(split, smoothstep(open, open * .3f, std::abs(q.x - centre)) * c.depth / .02f);
            }
            float sag = top ? .0022f * broad + .0011f * fiber - .02f * split : 0;
            p += (top ? Z : Y * std::copysign(1.f, q.x)) * (sag - recess);
            float wear = env.weathering * (top ? 1 : .55f);
            Vec3 rgb = lerp({.026f, .019f, .014f}, {.105f, .083f, .064f}, saturate(wear * (.3f + .7f * bleach)));
            rgb = rgb * std::max(.25f, 1 + .75f * fiber + .7f * broad);
            float seat = smoothstep(.36f, .17f, std::abs(std::abs(x) - railSeat));
            rgb = lerp(rgb, {.088f, .041f, .02f}, .6f * seat * saturate(.75f + broad));
            rgb = lerp(rgb, {.028f, .022f, .018f}, .5f * smoothstep(.45f, .05f, std::abs(x)) * env.age);
            rgb *= 1 - .8f * split;
            m.positions.push_back(p);
            m.vertex_albedo.emplace_back(rgb, luminance(rgb) * 1.75f);
            SurfaceAttrs a;
            a.curvature = -split;
            m.attrs.push_back(a);
        };
        for (int j = 0; j <= length; ++j)
            for (int i = 0; i < n; ++i) {
                float x = lerpf(-half, half, float(j) / length);
                push(x, ring[i], (j == 0 || j == length) ? .003f : 0);
                if (j == length || i + 1 == n) continue;
                uint32_t a = j * n + i, b = a + 1, c = a + n, d = c + 1;
                m.indices.insert(m.indices.end(), {a, d, b, a, c, d});
            }
        // Sawn end grain.
        for (float s : sides) {
            uint32_t base = m.positions.size();
            for (int i = 0; i < n; ++i) push(s * half, ring[i], .003f);
            for (int i = 0; i + 1 < n - 1 - i; ++i) {
                uint32_t a = base + i, b = a + 1, d = base + n - 1 - i, c = d - 1;
                if (s > 0)
                    m.indices.insert(m.indices.end(), {a, b, c, a, c, d});
                else
                    m.indices.insert(m.indices.end(), {a, c, b, a, d, c});
            }
        }
        compute_tangents(m);
        return m;
    }

    Mesh monoblock(float half) const {
        // Prestressed section: deep rail seats and a waisted centre.
        Mesh m;
        m.name = "Prestressed monoblock";
        m.default_part = sleeper;
        m.default_material = precast;
        constexpr int length = 40;
        for (int j = 0; j <= length; ++j) {
            float x = lerpf(-half, half, float(j) / length);
            float waist = smoothstep(.52f, .3f, std::abs(x));
            float top = -.028f * waist, w = .112f - .012f * waist;
            Vec2 ring[] = {{.142f, -.2f}, {w + .004f, top - .012f}, {w - .008f, top}, {-w + .008f, top},
                           {-w - .004f, top - .012f}, {-.142f, -.2f}};
            for (Vec2 q : ring) m.positions.push_back({x, q.x, q.y});
            if (j == length) continue;
            for (uint32_t i = 0; i < 5; ++i) {
                uint32_t a = j * 6 + i, b = a + 1, c = a + 6, d = c + 1;
                m.indices.insert(m.indices.end(), {a, d, b, a, c, d});
            }
        }
        uint32_t e = length * 6;
        for (uint32_t i : {1u, 2u, 3u, 4u}) {
            m.indices.insert(m.indices.end(), {0, i + 1, i});
            m.indices.insert(m.indices.end(), {e, e + i, e + i + 1});
        }
        compute_tangents(m);
        ensure_attrs(m);
        return m;
    }

    // Origin at the sleeper top under the rail; +X is the field side.
    Prototype chair(int variant) const {
        Rng r(seed.child("chair", variant));
        Prototype p;
        p.name = "Rolled tie plate, clips and cut spikes";
        Fabrication m("Plate and spikes", fixing);
        if (cement) {
            m.box(Z * .004f, {.082f, .078f, .004f}, creosote, .001f);
        } else {
            m.box(Z * .006f, {.185f, .098f, .009f}, oxide, .003f);
            for (float s : sides) m.box({s * .089f, 0, .021f}, {.0095f, .097f, .008f}, oxide, .003f);
            for (float s : sides)
                for (float t : sides) {
                    float tilt = r.range(-.13f, .13f), pop = r.range(0, .013f), slide = r.range(-.007f, .007f);
                    Vec3 at{s * .149f, t * .058f + slide, .015f};
                    m.box(at + Z * (.008f + pop), {.008f, .008f, .017f}, spring, .001f, Mat4::rotation_x(tilt));
                    m.box(at + Vec3{-s * .005f, 0, .024f + pop}, {.017f, .0145f, .006f}, spring, .004f,
                          Mat4::rotation_x(tilt));
                }
        }
        auto clip = strand("Elastic clip", fixing, spring);
        for (float s : sides) {
            // The centre leg sits in the shoulder eye; the toe bears on the foot.
            m.box({s * .106f, s * .012f, .031f}, {.013f, .027f, .016f}, oxide, .005f);
            m.pipe({s * .113f, s * -.02f, .041f}, {s * .113f, s * .044f, .041f}, .0095f, .0165f, oxide, 14);
            float b = plateRise + .012f;
            std::vector<Vec3> path;
            for (Vec3 q : {Vec3{.113f, -.034f, .041f}, {.113f, .045f, .041f}, {.111f, .074f, .046f},
                           {.093f, .082f, .058f}, {.079f, .058f, .06f}, {.083f, .01f, .064f}, {.099f, -.032f, .066f},
                           {.095f, -.058f, .054f}, {.07f, -.05f, b + .014f}, {.061f, -.01f, b + .01f},
                           {.06f, .012f, b + .011f}})
                path.push_back({s * q.x, s * q.y, q.z});
            wire(clip, .0082f, path);
        }
        p.meshes.push_back(std::move(m));
        p.curves.push_back(std::move(clip));
        return p;
    }

    void placeTies(float standard = 1.295f) {
        constexpr int blanks = 7;
        uint32_t first = out.instances.size();
        for (int i = 0; i < blanks; ++i) {
            Prototype p;
            p.name = "Sleeper";
            p.meshes.push_back(cement ? monoblock(standard) : timber(i, standard));
            group(std::move(p));
        }
        for (size_t i = 0; i < ties.size(); ++i) {
            auto& t = ties[i];
            Rng r(seed.child("tie", i));
            InstanceState st;
            float tone = r.range(.72f, 1.32f), warm = r.range(-.08f, .08f);
            st.tint_scale = Vec3{1 + warm, 1, 1 - warm} * (cement ? .8f + .2f * tone : tone);
            float yaw = t.yaw + (r.chance(.5f) ? kPi : 0);
            int pick = r.range_int(0, blanks - 1);
            out.instances[first + pick].add(Mat4::translation({t.x, t.y, tieTop}) * Mat4::rotation_z(yaw) *
                                                Mat4::scale({t.half / standard, 1, 1}),
                                            st);
        }
    }

    uint32_t chairs() {
        uint32_t first = out.instances.size();
        for (int i = 0; i < 4; ++i) group(chair(i));
        return first;
    }

    void seatRail(uint32_t first, uint64_t key, Vec3 at, float yaw) {
        Rng r(seed.child("seat", key));
        InstanceState st;
        st.tint_scale = Vec3(r.range(.72f, 1.25f));
        out.instances[first + r.range_int(0, 3)].add(Mat4::translation(at) * Mat4::rotation_z(yaw), st);
    }

    // Straight plain line running along Y.
    void plainLine(float centre, int count, uint32_t plates, Mesh& rails) {
        float pitch = (yMax - yMin) / count;
        for (int i = 0; i < count; ++i) {
            Rng r(seed.child("lay", uint64_t(int(centre * 100) + 5000) * 1000 + i));
            float slip = r.range(-.012f, .012f), skew = r.range(-.008f, .008f), off = r.range(-.025f, .025f);
            float y = yMin + (i + .5f) * pitch + slip;
            ties.push_back({centre + off, y, cement ? 1.3f : 1.295f * r.range(.985f, 1.02f), skew});
            for (float s : sides)
                seatRail(plates, uint64_t(centre * 10 + 100) * 4096 + 2 * i + (s > 0),
                         {centre + s * railSeat, y + s * railSeat * skew, tieTop}, s > 0 ? 0 : kPi);
        }
        for (float s : sides) {
            std::vector<Station> path;
            for (int i = 0; i <= 40; ++i)
                path.push_back({{centre + s * railSeat, lerpf(yMin, yMax, i / 40.f), tieTop + plateRise - .004f}, X});
            sweep(rails, section, path);
        }
    }

    // Bunchgrass and forbs root where fines collect at the toe.
    template <class Keep> void weeds(int count, Vec2 lo, Vec2 hi, Keep density) {
        float summer = smoothstep(.05f, .24f, env.season) * (1 - .75f * smoothstep(.62f, .92f, env.season));
        auto leafy = [&](const char* name, Vec3 rgb, float nir) {
            auto m = out.custom_materials.get(mat_id(B::LiveGrass));
            m.name = name;
            m.reflectance = Spectrum12::from_rgb_and_nir(rgb, nir);
            m.transmittance = Spectrum12::from_rgb_and_nir(rgb * .6f, nir * .6f);
            return out.custom_materials.register_material(m);
        };
        Mat forb = leafy("rail_forb_leaf", lerp({.15f, .1f, .045f}, {.05f, .085f, .028f}, summer),
                         lerpf(.3f, .48f, summer));
        uint32_t first = out.instances.size();
        for (int v = 0; v < 9; ++v) {
            Prototype p;
            p.name = v < 6 ? "Bunchgrass" : "Broadleaf weed";
            CurveSet live, dry;
            live.material = mat_id(B::LiveGrass);
            dry.material = mat_id(B::DryGrass);
            live.part = dry.part = weed;
            auto stems = strand("Weed stems", weed, forb);
            Mesh leaves;
            leaves.name = "Weed leaves";
            leaves.default_part = weed;
            leaves.default_material = forb;
            leaves.double_sided = true;
            for (int j = 0; v < 6 && j < 74; ++j) {
                Rng r(seed.child("tuft", v).child("blade", j));
                Vec2 d2 = r.disk();
                Vec3 d{d2.x, d2.y, 0};
                float tall = r.range(.09f, .34f), width = r.range(.001f, .0026f), droop = r.range(.35f, .9f);
                auto at = [&](float t) {
                    return d * (.035f + tall * t * t * .75f) + Z * (tall * t * (1 - droop * dot(d, d) * t * t));
                };
                auto& set = r.uniform() < .15f + .7f * summer - .05f * v ? live : dry;
                set.add_strand({at(0), at(.35f), at(.7f), at(.88f), at(1)},
                               {width, width, width * .8f, width * .45f, .0001f}, r.range(-1, 1));
            }
            for (int j = 0; v >= 6 && j < 7; ++j) {
                Rng r(seed.child("forb", v).child("stem", j));
                Vec2 d2 = r.disk();
                Vec3 d{d2.x * .5f, d2.y * .5f, 1};
                float tall = r.range(.14f, .46f);
                auto at = [&](float t) { return d * (tall * t) + Vec3{d2.x, d2.y, 0} * (.18f * tall * t * t); };
                stems.add_strand({at(0), at(.33f), at(.66f), at(1)}, {.0032f, .0026f, .0018f, .0008f});
                int count = int(tall * 48);
                for (int k = 2; k < count; ++k) {
                    float t = float(k) / count, a = k * 2.4f + j;
                    float len = r.range(.026f, .062f) * (1.25f - .8f * t) * (.35f + .65f * std::max(.3f, summer));
                    Vec3 o = at(t), u = radial(a), side = cross(Z, u) * (len * .26f);
                    uint32_t b = leaves.positions.size();
                    leaves.positions.insert(leaves.positions.end(),
                                            {o, o + u * (len * .45f) + Z * (len * .3f) + side, o + u * len + Z * (len * .16f),
                                             o + u * (len * .45f) + Z * (len * .3f) - side});
                    leaves.uvs.insert(leaves.uvs.end(), {{.5f, 0}, {1, .5f}, {.5f, 1}, {0, .5f}});
                    leaves.indices.insert(leaves.indices.end(), {b, b + 1, b + 2, b, b + 2, b + 3});
                }
            }
            if (!live.empty()) p.curves.push_back(std::move(live));
            if (!dry.empty()) p.curves.push_back(std::move(dry));
            if (!stems.empty()) p.curves.push_back(std::move(stems));
            if (!leaves.empty()) {
                compute_tangents(leaves);
                p.meshes.push_back(std::move(leaves));
            }
            group(std::move(p));
        }
        for (int i = 0; i < count; ++i) {
            Rng r(seed.child("weed", i));
            float x = r.range(lo.x, hi.x), y = r.range(lo.y, hi.y);
            float patch = fbm(grain + Vec3{x, y, 9} * .8f, 3);
            if (!r.chance(saturate(density(x, y) * (.42f + 1.7f * patch)) * (1 - .85f * env.burn_severity))) continue;
            if (onTie(x, y, .02f) || rail(x, y) < .13f) continue;
            float size = r.range(.45f, 1.15f);
            float tone = r.range(.65f, 1.15f), flat = 1 - .6f * env.snow_load;
            InstanceState st;
            st.tint_scale = Vec3(tone);
            int pick = r.range_int(0, 8);
            float yaw = r.uniform() * kTwoPi;
            out.instances[first + pick].add(Mat4::translation({x, y, std::max(-.01f, bed(x, y) - .015f)}) *
                                                Mat4::rotation_z(yaw) * Mat4::scale({size, size, size * flat}),
                                            st);
        }
    }

    // Compacted sub-ballast shelf that carries the track across the terrain.
    void formation(float halfWidth, float halfLength, float cx = 0) {
        CutoutVolume pad;
        pad.kind = CutoutVolume::Kind::FlattenPad;
        pad.center = {cx, 0, 0};
        pad.half_extents = {halfWidth, halfLength, .3f};
        pad.blend_width = 1.4f;
        pad.surface_material = mat_id(B::SierraSoil);
        out.cutouts.push_back(pad);
    }

    // Trafficked concrete is scoured by tyres and boots, which keeps lichen off.
    std::vector<PartId> scoured;

    // `frame` is the engineered extent. Weeds and runaway stones lie outside it.
    void finishAsset(double mass, const AABB& frame) {
        out.estimated_mass_kg = mass;
        populate_surface_attrs(out);
        for (auto& m : out.meshes)
            if (std::find(scoured.begin(), scoured.end(), m.default_part) != scoured.end())
                for (auto& a : m.attrs) {
                    a.height_above_ground += 1;
                    a.ao = std::max(a.ao, .8f);
                    a.sky_exposure = std::max(a.sky_exposure, .8f);
                }
        // Prototype-space heights are not elevations. Without this every stone
        // and clip would be shaded as if it were wicking water from the soil.
        for (auto& p : out.prototypes)
            for (auto& m : p.meshes)
                for (auto& a : m.attrs) {
                    a.height_above_ground = std::max(a.height_above_ground, 0.f) + 1;
                    if (m.default_part != stone) continue;
                    // Fresh fracture faces are turned over by tamping and stay lichen free.
                    a.ao = 1;
                    a.sky_exposure = std::max(a.sky_exposure, .85f);
                }
        out.bounds = frame;
    }
};
Section wideFlange(float depth, float width, float web, float flange, Mat mat) {
    return {{{width * .5f, 0},
             {width * .5f, flange},
             {web * .5f + .008f, flange},
             {web * .5f, flange + .008f},
             {web * .5f, depth - flange - .008f},
             {web * .5f + .008f, depth - flange},
             {width * .5f, depth - flange},
             {width * .5f, depth}},
            {mat}};
}


// Highway-gothic letterforms as pen strokes on a 4 x 6 grid, two digits a point.
std::string_view glyph(char c) {
    switch (c) {
    case 'A': return "002640 1232";
    case 'C': return "4536160501103041";
    case 'D': return "00063645413000";
    case 'G': return "453616050110304143 4323";
    case 'I': return "2026";
    case 'K': return "0006 4602 1340";
    case 'L': return "060040";
    case 'N': return "00064046";
    case 'O': case '0': return "10304145361605011030";
    case 'R': return "00063645443303 2340";
    case 'S': return "453616050413334241301001";
    case 'T': return "0646 2026";
    case '-': return "1333";
    case '1': return "152620";
    case '2': return "05163645440040";
    case '3': return "05163645443313 334241301001";
    case '4': return "30360242";
    case '5': return "460603334241301001";
    case '6': return "453616050110304142331302";
    case '7': return "064610";
    case '8': return "13334445361605041302011030414233";
    case '9': return "011030414536160504133344";
    default: return "";
    }
}

void letter(Fabrication& m, std::string_view text, Vec3 centre, Vec3 u, Vec3 v, float height, Mat mat,
            float advance = 1.02f, float weight = .17f) {
    Vec3 n = cross(u, v);
    float unit = height / 6, pitch = height * advance;
    Vec3 origin = centre - u * (.5f * pitch * (text.size() - 1) + 2 * unit * .82f) - v * (height * .5f);
    for (size_t i = 0; i < text.size(); ++i) {
        auto code = glyph(text[i]);
        std::vector<Vec2> pen;
        for (size_t k = 0; k < code.size();) {
            if (code[k] == ' ' || k + 1 >= code.size() || code[k + 1] == ' ') {
                if (code[k] == ' ') pen.clear();
                ++k;
                continue;
            }
            pen.push_back({(code[k] - '0') * unit * .82f, (code[k + 1] - '0') * unit});
            k += 2;
            if (pen.size() < 2) continue;
            Vec3 o = origin + u * (pitch * i);
            Vec2 a = pen[pen.size() - 2], b = pen.back(), d = (b - a) / length(b - a) * (.42f * weight * height);
            a = a - d;
            b = b + d;
            m.bar(o + u * a.x + v * a.y, o + u * b.x + v * b.y, n, weight * height, .0016f, mat);
        }
    }
}

// Lathe a (radius, height) meridian about an axis.
void turned(Fabrication& m, Vec3 p, Vec3 axis, std::span<const Vec2> profile, Mat mat, int n = 32) {
    Mesh shell;
    shell.default_part = m.default_part;
    shell.default_material = mat;
    for (size_t j = 0; j < profile.size(); ++j)
        for (int i = 0; i < n; ++i) {
            uint32_t a = shell.positions.size(), b = i + 1 == n ? a + 1 - n : a + 1;
            shell.positions.push_back(radial(kTwoPi * i / n) * profile[j].x + Z * profile[j].y);
            if (j + 1 < profile.size()) shell.indices.insert(shell.indices.end(), {a, b, b + n, a, b + n, a + n});
        }
    compute_tangents(shell);
    append_mesh(m, shell, along(p, axis));
}

struct Portal : Permanent {
    static constexpr float centre = 2.1f; // Track centreline offset
    float half, beamLow, beamTop, contact, messenger, top;
    PartId pier, column, truss, arms, ceramic, tension, sign, wires, feeder, duct;
    Mat zincOld, porcelain, tube, copper, bronze, iron, white, yellow, black, jacket;

    Portal(AssetGeometry& asset, Seed root, const AssetParams& params, EnvState state)
        : Permanent(asset, root, params, state, .3f) {
        yMin = -7;
        yMax = 7;
        half = .5f * clampf(params.get_float("span", 11), 9.8f, 16);
        top = clampf(params.get_float("height", 8), 7.6f, 10);
        beamTop = top - .12f;
        beamLow = beamTop - .62f;
        contact = 5.62f;
        messenger = 6.72f;
        stonePitch = .0455f;
        crest = [](float) { return Vec2{-centre - 1.6f, centre + 1.6f}; };
        rail = [](float x, float) { return std::abs(std::abs(std::abs(x) - centre) - railSeat); };
        dig = [](float x, float) { return .075f * smoothstep(.75f, .2f, std::abs(x)); };
        pier = out.register_part("Column piers", "structure.foundation");
        column = out.register_part("Portal columns", "rail.catenary_mast");
        truss = out.register_part("Portal truss", "rail.catenary_truss");
        arms = out.register_part("Cantilevers and registration arms", "rail.catenary_cantilever");
        ceramic = out.register_part("Porcelain insulators", "power.insulator");
        tension = out.register_part("Balance weights and tension wheels", "rail.catenary_tensioner");
        sign = out.register_part("Mast plates and warnings", "rail.sign");
        wires = out.register_part("Contact wire, messenger and droppers", "power.contact_wire");
        feeder = out.register_part("Feeders and earth return", "power.conductor");
        duct = out.register_part("Concrete cable route", "rail.cable_trough");
        scoured = {pier, duct};
        float w = env.weathering;
        zincOld = finish("catenary_dull_galvanizing", B::GalvanizedSteel,
                         lerp({.37f, .385f, .4f}, {.27f, .275f, .275f}, w), .3f, .56f, .42f, 0, true);
        tube = finish("catenary_aluminum_tube", B::GalvanizedSteel, {.47f, .485f, .495f}, .48f, .42f, .6f, 0, true);
        porcelain = finish("catenary_brown_glaze", B::DefaultNeutral, {.085f, .024f, .013f}, .12f, .15f, 0, .8f);
        copper = finish("catenary_worked_copper", B::DefaultNeutral, lerp({.42f, .17f, .085f}, {.2f, .12f, .075f}, w), .42f,
                        .42f, .8f);
        bronze = finish("catenary_clamp_bronze", B::DefaultNeutral, {.26f, .16f, .07f}, .33f, .48f, .75f);
        iron = finish("catenary_cast_weights", B::RustedSteel, {.075f, .062f, .054f}, .11f, .82f, .1f, 0, true);
        white = finish("catenary_plate_white", B::DefaultNeutral, {.64f, .63f, .6f}, .62f, .42f, 0, .2f);
        yellow = finish("catenary_plate_yellow", B::DefaultNeutral, {.6f, .36f, .02f}, .56f, .42f, 0, .2f);
        black = finish("catenary_plate_black", B::DefaultNeutral, {.02f, .02f, .02f}, .03f, .55f);
        jacket = finish("catenary_bond_sheath", B::DefaultNeutral, {.03f, .03f, .031f}, .045f, .62f);
    }

    void insulator(Fabrication& m, Vec3 a, Vec3 b, int sheds, float r) const {
        // Drip lips turn under each shed to keep a dry creepage path.
        Vec3 d = normalize(b - a);
        float len = length(b - a), cap = .13f * len, pitch = (len - 2 * cap) / sheds;
        m.rod(a, a + d * cap, .46f * r, zincOld, 24, .4f * r);
        m.rod(b - d * cap, b, .4f * r, zincOld, 24, .46f * r);
        std::vector<Vec2> p{{.3f * r, cap * .8f}};
        for (int i = 0; i < sheds; ++i) {
            float z = cap + i * pitch, big = i % 2 ? .84f : 1;
            for (Vec2 q : {Vec2{.36f, .06f}, {.62f, .16f}, {.93f, .12f}, {1, .2f}, {.95f, .33f}, {.6f, .56f}, {.38f, .74f}, {.36f, .96f}})
                p.push_back({q.x * r * (q.x > .5f ? big : 1), z + q.y * pitch});
        }
        p.push_back({.3f * r, len - cap * .8f});
        turned(m, a, d, p, porcelain, 30);
    }

    void columns() {
        Fabrication f("Piers, grout and anchor bolts", pier);
        Fabrication c("Rolled H columns and base plates", column);
        for (float s : sides) {
            Vec3 o{s * half, 0, .46f};
            f.box({o.x, 0, -.2f}, {.52f, .52f, .66f}, concrete, .035f);
            f.box(o + Z * .018f, {.29f, .29f, .022f}, concrete, .008f);
            c.box(o + Z * .053f, {.27f, .27f, .016f}, zincOld, .003f);
            for (int i = 0; i < 8; ++i) {
                float a = i * kPi / 4;
                Vec3 p = o + Vec3{clampf(1.5f * std::cos(a), -1, 1), clampf(1.5f * std::sin(a), -1, 1), 0} * .218f;
                f.rod(p, p + Z * .15f, .0135f, zincOld, 14);
                c.hexBolt(p + Z * .069f, Z, .024f, zincOld);
                c.rod(p + Z * .102f, p + Z * .122f, .024f, zincOld, 6);
            }
            Section h = wideFlange(.3f, .3f, .0115f, .019f, zincOld);
            std::vector<Station> path;
            for (int i = 0; i <= 14; ++i) path.push_back({{o.x, -.15f, lerpf(top, o.z + .06f, i / 14.f)}, X});
            sweep(c, h, path, Y);
            for (float a : sides) {
                // Base stiffeners and beam-seat gussets.
                c.box(o + Vec3{0, a * .2f, .16f}, {.007f, .055f, .095f}, zincOld, .002f);
                c.box(o + Vec3{a * .2f, 0, .14f}, {.055f, .007f, .075f}, zincOld, .002f);
                for (float z : {beamLow, beamTop}) c.box({o.x, a * .076f, z}, {.14f, .062f, .007f}, zincOld, .001f);
                Vec3 k{o.x - s * .22f, a * .235f, beamLow + .1f};
                c.box(k, {.27f, .006f, .24f}, zincOld, .002f);
                for (int i = 0; i < 4; ++i)
                    for (int j = 0; j < 3; ++j)
                        c.hexBolt(k + Vec3{(i - 1.5f) * .13f, a * .006f, (j - 1) * .16f}, Y * a, .0135f, zincOld);
                // Knee brace.
                Vec3 lo{o.x - s * .15f, a * .1f, beamLow - .95f}, hi{o.x - s * 1.12f, a * .2f, beamLow + .02f};
                c.bar(lo, hi, Y, .075f, .009f, zincOld);
                c.bar(lo + Y * (a * .035f), hi + Y * (a * .035f), Z, .07f, .009f, zincOld);
            }
            c.box({o.x, 0, top + .008f}, {.16f, .165f, .008f}, zincOld, .002f);
            // Ladder rungs stop above reach; barbed collar deters climbing.
            for (int i = 0; i < 11; ++i)
                c.rod({o.x + s * .155f, -.11f, 3.1f + .36f * i}, {o.x + s * .155f, .11f, 3.1f + .36f * i}, .009f, zincOld, 10);
            for (int i = 0; i < 26; ++i) {
                float a = i * kTwoPi / 26;
                Vec3 d = radial(a);
                float r0 = .17f / std::max(std::abs(d.x), std::abs(d.y));
                c.rod({o.x + d.x * r0, d.y * r0, 2.7f}, Vec3{o.x, 0, 2.62f} + d * (r0 + .17f), .0045f, zincOld, 6, .001f);
            }
            for (float a : sides) {
                c.box({o.x, a * .165f, 2.7f}, {.19f, .012f, .03f}, zincOld, .002f);
                c.box({o.x + a * .165f, 0, 2.7f}, {.012f, .17f, .03f}, zincOld, .002f);
            }
        }
        out.meshes.push_back(std::move(f));
        out.meshes.push_back(std::move(c));
    }

    void angle(Fabrication& m, Vec3 a, Vec3 b, Vec3 u, Vec3 v, float leg, float thick) const {
        // Two flanges meeting along the heel line a-b, opening toward u and v.
        m.bar(a + u * (leg * .5f), b + u * (leg * .5f), v, leg, thick, zincOld);
        m.bar(a + v * (leg * .5f), b + v * (leg * .5f), u, leg, thick, zincOld);
    }

    void beam() {
        Fabrication m("Laced box truss", truss);
        constexpr float w = .225f;
        float x0 = -half + .16f, x1 = half - .16f;
        for (float a : sides)
            for (float z : {beamLow, beamTop}) {
                float v = z == beamLow ? 1 : -1;
                angle(m, {x0, a * w, z}, {x1, a * w, z}, Y * -a, Z * v, .082f, .009f);
            }
        int bays = int(std::round((x1 - x0) / .62f));
        float bay = (x1 - x0) / bays;
        for (int i = 0; i < bays; ++i) {
            float x = x0 + i * bay;
            bool up = i & 1;
            for (float a : sides) {
                Vec3 p{x + .03f, a * (w + .004f), up ? beamTop - .04f : beamLow + .04f};
                Vec3 q{x + bay - .03f, a * (w + .004f), up ? beamLow + .04f : beamTop - .04f};
                angle(m, p, q, Y * -a, normalize(cross(q - p, Y)), .046f, .006f);
                for (Vec3 e : {p, q}) m.hexBolt(e + Y * (a * .004f), Y * a, .0095f, zincOld);
                m.bar({x, a * w, beamLow + .03f}, {x, a * w, beamTop - .03f}, Y, .042f, .006f, zincOld);
            }
            for (float z : {beamLow - .002f, beamTop + .002f}) {
                float s = up ? 1 : -1;
                m.bar({x, s * w * .9f, z}, {x + bay, -s * w * .9f, z}, Z, .044f, .006f, zincOld);
                m.bar({x, -w, z}, {x, w, z}, Z, .044f, .006f, zincOld);
            }
        }
        // Central drop post carries both cantilevers back to back.
        Section h = wideFlange(.15f, .15f, .008f, .012f, zincOld);
        std::vector<Station> post;
        for (int i = 0; i <= 6; ++i) post.push_back({{0, -.075f, lerpf(beamTop, 5.32f, i / 6.f)}, X});
        sweep(m, h, post, Y);
        for (float z : {beamLow, beamTop})
            for (float a : sides) {
                m.bar({-.32f, a * .095f, z}, {.32f, a * .095f, z}, Y, .11f, .01f, zincOld);
                for (float k : {-.25f, .25f}) m.hexBolt({k, a * .1f, z}, Y * a, .013f, zincOld);
            }
        for (float s : sides) m.bar({s * .07f, 0, beamLow - .75f}, {s * .78f, 0, beamLow}, Y, .06f, .009f, zincOld);
        out.meshes.push_back(std::move(m));
    }

    void cantilever(float s, CurveSet& messengerWire, CurveSet& contactWire, CurveSet& droppers) {
        Fabrication m("Hinged tubular cantilever", arms);
        Fabrication p("Cantilever insulators", ceramic);
        float cx = s * centre;
        float stagger = s * .2f;
        Vec3 hi{s * .13f, 0, messenger + .16f}, lo{s * .13f, 0, messenger - 1.05f};
        for (Vec3 h : {hi, lo}) {
            m.box({s * .083f, 0, h.z}, {.008f, .09f, .09f}, zincOld, .003f);
            for (float a : sides) {
                m.box({s * .115f, 0, h.z + a * .036f}, {.034f, .03f, .006f}, zincOld, .002f);
                m.hexBolt({s * .091f, a * .062f, h.z}, X * s, .011f, zincOld);
            }
            m.rod(h - Z * .058f, h + Z * .058f, .012f, zincOld, 14);
        }
        Vec3 saddle{cx, 0, messenger + .055f};
        Vec3 topDir = normalize(saddle + Z * .06f - hi), strutDir = normalize(saddle - Z * .02f - lo);
        insulator(p, hi + topDir * .03f, hi + topDir * .5f, 7, .072f);
        insulator(p, lo + strutDir * .03f, lo + strutDir * .5f, 7, .072f);
        Vec3 tubeEnd = saddle + X * (s * .28f) + Z * .072f;
        m.rod(hi + topDir * .48f, tubeEnd, .0215f, tube, 24);
        m.rod(lo + strutDir * .48f, saddle + strutDir * .02f, .0275f, tube, 24);
        m.box(saddle + Z * .02f, {.055f, .033f, .05f}, bronze, .008f);
        m.rod(tubeEnd, tubeEnd + X * (s * .012f), .025f, bronze, 20);
        // Registration tube, its hanger and the curved steady arm in tension.
        Vec3 root = lo + strutDir * (.84f / std::abs(strutDir.x)), tip{cx + s * .86f, 0, contact + .4f};
        root.z = std::min(root.z, tip.z + .1f);
        Vec3 onStrut = lo + strutDir * ((root.z - lo.z) / strutDir.z);
        m.rod(onStrut, tip, .0215f, tube, 24);
        m.box(onStrut, {.04f, .036f, .036f}, bronze, .006f, Mat4::rotation_y(-s * .6f));
        m.rod(tip, tip + normalize(tip - onStrut) * .012f, .025f, bronze, 20);
        Vec3 hang = lerp(onStrut, tip, .78f), anchor = lerp(hi + topDir * .5f, tubeEnd, .9f);
        m.rod(anchor, hang, .0062f, zincOld, 10);
        for (Vec3 e : {anchor, hang}) m.rod(e - Y * .02f, e + Y * .02f, .029f, bronze, 18);
        Vec3 drop = tip - X * (s * .08f);
        m.rod(drop, drop - Z * .2f, .014f, zincOld, 14);
        m.box(drop - Z * .2f, {.022f, .02f, .024f}, bronze, .004f);
        Vec3 grip{cx + stagger, 0, contact + .013f};
        auto steady = strand("Steady arm", arms, tube);
        wire(steady, .0115f, {drop - Z * .2f, lerp(drop - Z * .2f, grip, .3f) + Z * .055f, lerp(drop - Z * .2f, grip, .7f) + Z * .062f, grip + Z * .012f});
        out.curves.push_back(std::move(steady));
        m.box(grip + Z * .006f, {.014f, .035f, .017f}, bronze, .003f);
        out.meshes.push_back(std::move(m));
        out.meshes.push_back(std::move(p));

        // Fifty-metre span: the messenger sags while droppers keep the contact wire level.
        auto messengerAt = [&](float y) {
            float t = std::abs(y) / 50;
            return Vec3{cx + stagger * .1f, y, messenger - 4 * .82f * t * (1 - t)};
        };
        auto contactAt = [&](float y) { return Vec3{cx + stagger * (1 - 2 * std::abs(y) / 50), y, contact}; };
        std::vector<Vec3> a, b;
        for (int i = 0; i <= 28; ++i) {
            float y = lerpf(yMin, yMax, i / 28.f);
            a.push_back(messengerAt(y));
            b.push_back(contactAt(y));
        }
        wire(messengerWire, .0085f, a);
        wire(contactWire, .0085f, b);
        Rng r(seed.child("dropper", s > 0));
        Fabrication clips("Dropper clamps", wires);
        for (float y : {-6.2f, -4.05f, -1.75f, 1.75f, 4.05f, 6.2f}) {
            float at = y + r.range(-.05f, .05f), swing = r.range(-.012f, .012f) * (1 + 3 * env.wind_damage);
            Vec3 h = messengerAt(at), l = contactAt(at);
            clips.box(h, {.011f, .023f, .02f}, bronze, .003f);
            clips.box(l + Z * .013f, {.008f, .02f, .014f}, bronze, .003f);
            wire(droppers, .0042f, {h, lerp(h, l, .35f) + X * swing, lerp(h, l, .7f) + X * swing, l + Z * .02f});
            // Current-carrying tail loops back beside the clamp.
            wire(droppers, .0034f, {l + Z * .1f, l + Vec3{.028f, .06f, .085f}, l + Vec3{.018f, .085f, .035f}, l + Vec3{0, .045f, .016f}});
        }
        out.meshes.push_back(std::move(clips));
    }

    // Auto-tension wheel with a cast-iron weight stack riding on guide rods.
    void tensioner(float s) {
        Fabrication m("Pulley and balance weights", tension);
        Fabrication p("Anchor strain insulators", ceramic);
        float face = s < 0 ? 1.f : -1.f; // Side toward which the anchored wire pulls
        Vec3 o{s * half, face * .36f, 0}, axle{s * half, face * .625f, 6.05f};
        m.rod(axle - X * .16f, axle + X * .16f, .022f, zincOld, 18);
        for (float k : sides) {
            m.box(axle + Vec3{k * .13f, -face * .21f, 0}, {.008f, .27f, .055f}, zincOld, .002f);
            m.pipe(axle + X * (k * .045f - .012f), axle + X * (k * .045f + .012f), .235f, .27f, iron, 48);
            m.rod(axle + X * (k * .045f - .02f), axle + X * (k * .045f + .02f), .055f, iron, 24);
            for (int i = 0; i < 6; ++i) {
                float a = i * kPi / 3 + .2f;
                Vec3 d{0, std::cos(a), std::sin(a)};
                m.bar(axle + X * (k * .045f) + d * .05f, axle + X * (k * .045f) + d * .24f, X, .035f, .014f, iron);
            }
        }
        m.rod(axle - X * .1f, axle + X * .1f, .085f, iron, 28);
        for (float k : sides) {
            m.rod(o + Vec3{k * .19f, 0, 1.0f}, o + Vec3{k * .19f, 0, 5.1f}, .0135f, zincOld, 14);
            for (float z : {1.02f, 5.08f}) m.bar(o + Vec3{k * .19f, 0, z}, o + Vec3{k * .12f, -face * .2f, z}, Z, .05f, .01f, zincOld);
        }
        for (float z : {1.02f, 5.08f}) m.bar(o + Vec3{-.21f, 0, z}, o + Vec3{.21f, 0, z}, Z, .05f, .01f, zincOld);
        float floor = 1.75f + .5f * (env.season - .5f); // Hot wire lengthens and lowers the stack
        Rng r(seed.child("weights", s > 0));
        for (int i = 0; i < 17; ++i) {
            float z = floor + i * .078f, spin = r.range(-.05f, .05f);
            m.rod(o + Z * z, o + Z * (z + .072f), .148f, iron, 28);
            m.box(o + Z * (z + .036f), {.176f, .034f, .026f}, iron, .004f, Mat4::rotation_z(spin));
        }
        float cap = floor + 17 * .078f;
        m.rod(o + Z * (floor - .05f), o + Z * (cap + .22f), .015f, zincOld, 14);
        m.box(o + Z * (cap + .02f), {.215f, .03f, .012f}, zincOld, .003f);
        m.box(o + Z * (floor - .025f), {.215f, .03f, .012f}, zincOld, .003f);
        m.pipe(o + Vec3{-.012f, 0, cap + .25f}, o + Vec3{.012f, 0, cap + .25f}, .022f, .036f, zincOld, 20);
        out.meshes.push_back(std::move(m));

        auto rope = strand("Tension rope and anchored catenary", tension, zincOld);
        // Up the mast side of the wheel, over the crown and away along the track.
        Vec3 a{o.x - s * .1f, face * 1.75f, axle.z + .27f};
        Vec3 end{o.x - s * .95f, face * yMax, axle.z + .31f};
        std::vector<Vec3> lay{o + Z * (cap + .27f), {o.x, o.y, axle.z - .5f}};
        for (int i = 0; i <= 8; ++i) {
            float t = i * kHalfPi / 8;
            lay.push_back({o.x, axle.y - face * .27f * std::cos(t), axle.z + .27f * std::sin(t)});
        }
        lay.push_back(lerp(lay.back(), a, .5f));
        lay.push_back(a);
        wire(rope, .0075f, lay);
        Vec3 d = normalize(end - a);
        insulator(p, a, a + d * .62f, 9, .068f);
        wire(rope, .0085f, {a + d * .6f, lerp(a, end, .4f), lerp(a, end, .7f), end});
        out.meshes.push_back(std::move(p));
        out.curves.push_back(std::move(rope));
    }

    void feeders() {
        Fabrication m("Feeder outriggers", truss);
        Fabrication p("Feeder post insulators", ceramic);
        auto line = strand("Autotransformer feeder and earth wire", feeder, tube);
        for (float s : sides) {
            Vec3 root{s * (half + .15f), 0, top - .3f}, tip{s * (half + 1.05f), 0, top - .3f};
            for (float a : sides) m.bar(root + Y * (a * .05f), tip + Y * (a * .05f), Z, .042f, .07f, zincOld);
            m.bar({root.x, 0, top - .95f}, tip - X * (s * .12f), Y, .055f, .009f, zincOld);
            Vec3 seat = tip - X * (s * .09f) + Z * .035f;
            m.box(seat, {.075f, .085f, .007f}, zincOld, .002f);
            insulator(p, seat, seat + Z * .46f, 7, .082f);
            Vec3 clamp = seat + Z * .485f;
            m.box(clamp, {.028f, .07f, .022f}, tube, .006f);
            Vec3 earth{s * half, 0, top + .05f};
            m.box(earth, {.03f, .06f, .03f}, tube, .006f);
            for (Vec3 q : {clamp + Z * .02f, earth + Z * .025f}) {
                std::vector<Vec3> run;
                for (int i = 0; i <= 14; ++i) {
                    float y = lerpf(yMin, yMax, i / 14.f), t = std::abs(y) / 50;
                    run.push_back(q + Vec3{0, y, -4 * 1.1f * t * (1 - t)});
                }
                wire(line, .0105f, run);
            }
        }
        out.meshes.push_back(std::move(m));
        out.meshes.push_back(std::move(p));
        out.curves.push_back(std::move(line));
    }

    void plates() {
        Fabrication m("Mast numbers and electrical hazard plates", sign);
        for (float s : sides)
            for (float face : sides) {
                Vec3 n = Y * face, u = X * -face, o{s * half, face * .156f, 0};
                // The weight stack hides one flange, so that plate stands off the mast.
                if (s * face < 0) {
                    o = {s * (half + .31f), face * .02f, 0};
                    for (float z : {1.98f, 2.3f}) m.bar({s * half, 0, z}, {o.x + s * .1f, 0, z}, Y, .03f, .006f, zincOld);
                }
                m.box(o + Z * 2.28f, {.135f, .003f, .1f}, white, .001f);
                letter(m, s < 0 ? "47" : "48", o + Z * 2.28f + n * .0045f, u, Z, .125f, black);
                Vec3 c = o + Z * 1.92f + n * .001f;
                Mesh tri;
                tri.default_part = sign;
                auto wedge = [&](float r, float lift, Mat mat) {
                    uint32_t k = tri.positions.size();
                    for (int i = 0; i < 3; ++i) {
                        float a = kHalfPi + i * kTwoPi / 3;
                        tri.positions.push_back(c + u * (r * std::cos(a)) + Z * (r * std::sin(a)) + n * lift);
                    }
                    tri.indices.insert(tri.indices.end(), {k, k + 1, k + 2});
                    tri.face_materials.push_back(mat);
                };
                wedge(.155f, .003f, black);
                wedge(.128f, .0045f, yellow);
                tri.double_sided = true;
                compute_tangents(tri);
                ensure_attrs(tri);
                append_mesh(m, tri);
                Vec2 bolt[] = {{.018f, .078f}, {-.02f, .012f}, {.016f, .016f}, {-.012f, -.05f}};
                for (int i = 0; i < 3; ++i) {
                    Vec3 a = c + n * .0062f + u * bolt[i].x + Z * bolt[i].y;
                    m.bar(a, c + n * .0062f + u * bolt[i + 1].x + Z * bolt[i + 1].y, n, .013f, .0016f, black);
                }
            }
        out.meshes.push_back(std::move(m));
    }

    void groundworks() {
        // Lidded trough on the left; earth bonds run from each column to a rail.
        Fabrication m("Precast cable trough", duct);
        for (int i = 0; i < 14; ++i) {
            Rng r(seed.child("lid", i));
            float y = yMin + i + .5f, lift = r.range(-.006f, .008f), yaw = r.range(-.012f, .012f), shift = r.range(-.01f, .01f);
            for (float s : sides) m.box({-4.72f + s * .2f, y, -.05f}, {.035f, .494f, .13f}, concrete, .006f);
            m.box({-4.72f + shift, y, .105f + lift}, {.225f, .492f, .024f}, concrete, .007f, Mat4::rotation_z(yaw));
            m.box({-4.72f + shift, y - .3f, .13f + lift}, {.05f, .016f, .002f}, fines, 0);
        }
        out.meshes.push_back(std::move(m));
        auto bond = strand("Traction bonds", feeder, jacket);
        for (float s : sides) {
            float x = s * half, r = s * (centre + railSeat);
            std::vector<Vec3> run{{x - s * .15f, .12f, 1.05f}, {x - s * .16f, .13f, .62f}, {x - s * .36f, .2f, .5f},
                                  {x - s * .56f, .26f, .3f}, {x - s * .66f, .3f, .05f}};
            for (int i = 1; i < 5; ++i) {
                float t = i / 5.f, px = lerpf(x - s * .8f, r + s * .09f, t), py = .3f + .06f * std::sin(5 * t);
                run.push_back({px, py, std::max(.02f, bed(px, py)) + .035f});
            }
            run.push_back({r + s * .012f, .32f, tieTop + plateRise + .09f});
            wire(bond, .0125f, run);
        }
        out.curves.push_back(std::move(bond));
    }
};

bool generate(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out = AssetGeometry{};
    out.asset_name = "rail_catenary_portal_mast";
    out.category = "structure.rail";
    Portal p(out, seed, params, env);
    Mesh rails;
    rails.name = "Running rails";
    rails.default_part = p.steel;
    uint32_t plates = p.chairs();
    for (float s : sides) p.plainLine(s * Portal::centre, 24, plates, rails);
    out.meshes.push_back(std::move(rails));
    p.placeTies();
    p.ballast([](float, float) { return true; });
    p.columns();
    p.beam();
    auto messengerWire = strand("Bronze messenger wire", p.wires, p.bronze);
    auto contactWire = strand("Grooved copper contact wire", p.wires, p.copper);
    auto droppers = strand("Droppers", p.wires, p.bronze);
    for (float s : sides) p.cantilever(s, messengerWire, contactWire, droppers);
    out.curves.push_back(std::move(messengerWire));
    out.curves.push_back(std::move(contactWire));
    out.curves.push_back(std::move(droppers));
    for (float s : sides) p.tensioner(s);
    p.feeders();
    p.plates();
    p.groundworks();
    for (float s : sides) p.apron(s < 0 ? "pierA" : "pierB", {s * p.half, 0}, {1.25f, 1.25f}, 2600);
    p.weeds(3400, {-7.6f, p.yMin - .5f}, {7.6f, p.yMax + .5f}, [&](float x, float y) {
        float a = std::abs(x);
        if (std::abs(a - p.half) < .6f && std::abs(y) < .6f) return 0.f;
        if (x > -5 && x < -4.4f) return 0.f;
        return a < 3.7f ? .035f * env.age : .1f + .8f * smoothstep(4.1f, 4.7f, a) * smoothstep(7.6f, 6.4f, a);
    });
    p.formation(p.half + 1.2f, 16);
    auto& h = out.terrain_hint;
    h.preferred_target_z = 4.1f;
    h.preferred_camera_dist = 20;
    AABB frame;
    frame.expand({-p.half - 1.15f, p.yMin - .25f, -.05f});
    frame.expand({p.half + 1.15f, p.yMax + .25f, p.top + .3f});
    p.finishAsset(214000, frame);
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("rail_catenary_portal_mast", "structure.rail",
                    "Double-track overhead catenary portal with cantilevers, balance weights and contact wires", generate)
