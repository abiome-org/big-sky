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

// Cutaway visor, deepest over the crown of the lens.
void visor(Fabrication& m, Vec3 p, Vec3 f, float radius, float depth, Mat mat) {
    Mesh hood;
    hood.default_part = m.default_part;
    hood.default_material = mat;
    hood.double_sided = true;
    Vec3 u = cross(f, Z);
    constexpr int n = 30;
    for (int i = 0; i <= n; ++i) {
        float a = lerpf(-.62f, kPi + .62f, float(i) / n);
        float deep = depth * (.2f + .8f * std::max(0.f, .35f + .65f * std::sin(a)));
        for (float r : {radius, radius + .004f})
            for (int e = 0; e < 2; ++e) {
                float grow = r + .04f * depth * e;
                hood.positions.push_back(p + u * (grow * std::cos(a)) + Z * (grow * std::sin(a)) + f * (e ? deep : 0));
            }
        if (!i) continue;
        uint32_t k = 4 * i;
        for (uint32_t s : {0u, 2u})
            hood.indices.insert(hood.indices.end(), {k + s, k + s + 1, k + s - 3, k + s, k + s - 3, k + s - 4});
        hood.indices.insert(hood.indices.end(), {k + 1, k + 3, k - 1, k + 1, k - 1, k - 3});
    }
    compute_tangents(hood);
    append_mesh(m, hood);
}

struct Hut {
    Mat skin, trim, roof, black, base;
};

// Prefabricated relay house: ribbed aluminium walls over a steel skid, door on +Y.
Fabrication relayHouse(PartId part, const Hut& s, std::string_view number, float length = 2.5f, float width = 1.85f,
                       float height = 2.3f) {
    Fabrication m("Wayside relay house", part);
    float floor = .3f, x = length * .5f, y = width * .5f, top = floor + height;
    for (float a : sides)
        for (float b : sides) m.box({a * (x - .22f), b * (y - .2f), -.1f}, {.2f, .17f, .33f}, s.base, .012f);
    for (float b : sides) m.box({0, b * (y - .06f), floor - .045f}, {x + .02f, .045f, .055f}, s.trim, .004f);
    for (float a : sides) m.box({a * (x - .03f), 0, floor - .045f}, {.045f, y, .055f}, s.trim, .004f);
    m.box({0, 0, floor + height * .5f}, {x - .022f, y - .022f, height * .5f}, s.black, 0);
    auto wall = [&](Vec3 p, float yaw, float span) {
        auto sheet = make_corrugated_sheet(span, height, .0095f, .098f, .003f, int(span * 82), 5, s.skin, part);
        append_mesh(m, sheet, Mat4::translation(p) * Mat4::rotation_z(yaw) * Mat4::rotation_x(kHalfPi));
    };
    wall({0, y, floor + height * .5f}, kPi, length);
    wall({0, -y, floor + height * .5f}, 0, length);
    wall({x, 0, floor + height * .5f}, kHalfPi, width);
    wall({-x, 0, floor + height * .5f}, -kHalfPi, width);
    for (float a : sides)
        for (float b : sides) m.box({a * x, b * y, floor + height * .5f}, {.034f, .034f, height * .5f}, s.trim, .005f);
    // Shallow gable with standing ribs and a drip edge.
    float rise = .17f, over = .11f;
    for (float b : sides) {
        Vec3 ridge{0, 0, top + rise + .02f}, eave{0, b * (y + over), top + .012f};
        Vec3 fall = eave - ridge, n = normalize(cross(X, fall)) * b;
        if (n.z < 0) n = -n;
        m.box((ridge + eave) * .5f, {x + over, sierra::length(fall) * .5f, .011f}, s.roof, .003f,
              Mat4::rotation_x(std::atan2(fall.z, fall.y) + (b < 0 ? kPi : 0)));
        for (int i = 0; i <= 8; ++i) {
            Vec3 o = X * lerpf(-x - over + .02f, x + over - .02f, i / 8.f) + n * .024f;
            m.bar(ridge + o, eave + o, n, .026f, .03f, s.roof);
        }
        m.box(eave - Z * .028f, {x + over, .008f, .034f}, s.trim, .002f);
    }
    m.box({0, 0, top + rise + .044f}, {x + over, .075f, .009f}, s.trim, .004f);
    for (float a : sides)
        for (int i = 0; i < 12; ++i) {
            float q = lerpf(-y, y, (i + .5f) / 12);
            float h = rise * (1 - std::abs(q) / (y + over));
            m.box({a * (x - .004f), q, top + .5f * h}, {.008f, width / 24, .5f * h + .006f}, s.trim, 0);
        }
    // Flush door, louvre, hasp and hinges.
    Vec3 d{-.28f, y + .021f, floor + .99f};
    m.box(d, {.47f, .02f, .97f}, s.trim, .004f);
    m.box(d + Y * .017f, {.42f, .012f, .92f}, s.skin, .004f);
    for (int i = 0; i < 9; ++i)
        m.box(d + Vec3{0, .034f, -.72f + i * .034f}, {.24f, .004f, .017f}, s.trim, .001f, Mat4::rotation_x(.6f));
    for (float k : {-.74f, 0.f, .74f}) m.rod(d + Vec3{-.445f, .034f, k - .06f}, d + Vec3{-.445f, .034f, k + .06f}, .013f, s.trim, 12);
    m.box(d + Vec3{.35f, .04f, .02f}, {.03f, .014f, .085f}, s.black, .004f);
    m.rod(d + Vec3{.35f, .045f, .04f}, d + Vec3{.35f, .095f, .04f}, .011f, s.trim, 12);
    m.rod(d + Vec3{.35f, .09f, .04f}, d + Vec3{.24f, .09f, .03f}, .01f, s.trim, 12);
    m.box(d + Vec3{0, .036f, .6f}, {.23f, .004f, .1f}, s.trim, .002f);
    letter(m, number, d + Vec3{0, .042f, .6f}, -X, Z, .115f, s.black);
    // Electrical service: meter socket, riser and buried conduits.
    Vec3 e{x + .055f, -.3f, floor + 1.35f};
    m.box(e, {.055f, .13f, .2f}, s.trim, .008f);
    m.rod(e + X * .05f + Z * .06f, e + X * .11f + Z * .06f, .083f, s.trim, 32);
    m.rod(e + X * .11f + Z * .06f, e + X * .14f + Z * .06f, .068f, s.black, 32, .05f);
    for (float k : {-.07f, .07f}) m.rod({e.x, e.y + k, -.35f}, {e.x, e.y + k, e.z - .19f}, .021f, s.trim, 16);
    m.box({x + .05f, .38f, floor + 1.9f}, {.06f, .17f, .13f}, s.trim, .01f);
    for (int i = 0; i < 5; ++i)
        m.box({x + .115f, .38f, floor + 1.81f + i * .042f}, {.004f, .15f, .02f}, s.trim, .001f, Mat4::rotation_y(-.6f));
    return m;
}

struct SignalBridge : Permanent {
    static constexpr float centre = 2.2f; // Track centreline offset
    static constexpr float low = 6.75f, high = 7.75f, depth = .46f, leg = .4f;
    float half;
    PartId pier, legs, truss, walkway, handrail, ladder, heads, lens, plates, hut;
    Mat zincOld, alloy, black, white, safety, red, amber, green, litRed, litAmber, litGreen, sleeve;

    SignalBridge(AssetGeometry& asset, Seed root, const AssetParams& params, EnvState state)
        : Permanent(asset, root, params, state, .3f) {
        yMin = -7;
        yMax = 7;
        half = .5f * clampf(params.get_float("span", 12), 10.4f, 18);
        stonePitch = .047f;
        crest = [](float) { return Vec2{-centre - 1.6f, centre + 1.6f}; };
        rail = [](float x, float) { return std::abs(std::abs(std::abs(x) - centre) - railSeat); };
        dig = [](float x, float) { return .075f * smoothstep(.8f, .25f, std::abs(x)); };
        pier = out.register_part("Leg footings", "structure.foundation");
        legs = out.register_part("Lattice legs", "rail.signal_bridge_leg");
        truss = out.register_part("Bridge truss", "rail.signal_bridge_truss");
        walkway = out.register_part("Grated service walkway", "structure.walkway");
        handrail = out.register_part("Guard rails", "structure.handrail");
        ladder = out.register_part("Caged ladder", "structure.ladder");
        heads = out.register_part("Signal heads and masts", "rail.signal_head");
        lens = out.register_part("Signal roundels", "rail.signal_lens");
        plates = out.register_part("Signal number plates", "rail.sign");
        hut = out.register_part("Relay bungalow", "rail.bungalow");
        scoured = {pier, hut};
        float w = env.weathering;
        zincOld = finish("signal_bridge_galvanizing", B::GalvanizedSteel,
                         lerp({.39f, .405f, .42f}, {.29f, .295f, .295f}, w), .33f, .52f, .45f, 0, true);
        alloy = finish("signal_bungalow_aluminum", B::GalvanizedSteel, {.44f, .455f, .465f}, .44f, .45f, .5f, 0, true);
        black = finish("signal_flat_black", B::DefaultNeutral, lerp({.017f, .017f, .018f}, {.033f, .032f, .031f}, w), .03f,
                       .66f);
        white = finish("signal_plate_white", B::DefaultNeutral, lerp({.7f, .7f, .68f}, {.53f, .52f, .48f}, w), .66f, .4f, 0,
                       .22f);
        bool paint = params.get_string("handrail", "yellow") != "galvanized";
        safety = paint ? finish("signal_safety_yellow", B::DefaultNeutral,
                                lerp({.62f, .36f, .012f}, {.47f, .29f, .04f}, w), .58f, .44f, 0, .2f)
                       : zincOld;
        sleeve = finish("signal_cable_jacket", B::DefaultNeutral, {.022f, .022f, .023f}, .035f, .6f);
        red = finish("signal_roundel_red", B::DefaultNeutral, {.12f, .006f, .005f}, .35f, .1f, 0, .85f);
        amber = finish("signal_roundel_amber", B::DefaultNeutral, {.16f, .07f, .005f}, .3f, .1f, 0, .85f);
        green = finish("signal_roundel_green", B::DefaultNeutral, {.007f, .075f, .045f}, .12f, .1f, 0, .85f);
        // Burning aspects: saturated and bright beside their unlit neighbours.
        litRed = finish("signal_aspect_red", B::DefaultNeutral, {.98f, .05f, .03f}, .9f, .24f);
        litAmber = finish("signal_aspect_amber", B::DefaultNeutral, {.99f, .6f, .05f}, .9f, .24f);
        litGreen = finish("signal_aspect_green", B::DefaultNeutral, {.08f, .97f, .6f}, .5f, .24f);
    }

    void angle(Fabrication& m, Vec3 a, Vec3 b, Vec3 u, Vec3 v, float size, float thick) const {
        m.bar(a + u * (size * .5f), b + u * (size * .5f), v, size, thick, zincOld);
        m.bar(a + v * (size * .5f), b + v * (size * .5f), u, size, thick, zincOld);
    }

    void towers() {
        Fabrication f("Drilled piers and base plates", pier);
        Fabrication m("Four-post lattice legs", legs);
        // Modelled as the +X leg; the other is the same weldment turned about.
        constexpr Vec3 c;
        f.box(c + Z * -.2f, {.66f, .66f, .62f}, concrete, .04f);
        for (float a : sides)
            for (float b : sides) {
                Vec3 p = c + Vec3{a * leg, b * leg, .42f};
                m.box(p + Vec3{-a * .03f, -b * .03f, .022f}, {.12f, .12f, .012f}, zincOld, .003f);
                for (float i : sides)
                    for (float j : sides) {
                        Vec3 q = p + Vec3{-a * .03f + i * .085f, -b * .03f + j * .085f, .034f};
                        m.rod(q, q + Z * .055f, .0095f, zincOld, 10);
                        m.hexBolt(q, Z, .016f, zincOld);
                    }
                angle(m, p + Z * .03f, {p.x, p.y, high}, X * -a, Y * -b, .102f, .011f);
            }
        int bays = 8;
        float z0 = .5f, z1 = low, bay = (z1 - z0) / bays;
        for (int i = 0; i <= bays; ++i) {
            float z = z0 + i * bay;
            for (float a : sides) {
                m.bar(c + Vec3{-leg, a * leg, z}, c + Vec3{leg, a * leg, z}, Y, .052f, .007f, zincOld);
                m.bar(c + Vec3{a * leg, -leg, z}, c + Vec3{a * leg, leg, z}, X, .052f, .007f, zincOld);
                if (i == bays) continue;
                float t = (i & 1) ? 1.f : -1.f;
                m.bar(c + Vec3{-t * leg, a * (leg + .004f), z + .02f}, c + Vec3{t * leg, a * (leg + .004f), z + bay - .02f}, Y, .05f, .007f, zincOld);
                m.bar(c + Vec3{a * (leg + .004f), t * leg, z + .02f}, c + Vec3{a * (leg + .004f), -t * leg, z + bay - .02f}, X, .05f, .007f, zincOld);
                for (float e : {z + .02f, z + bay - .02f})
                    for (float b : sides) {
                        m.hexBolt(c + Vec3{b * (leg - .035f), a * (leg + .008f), e}, Y * a, .0095f, zincOld);
                        m.hexBolt(c + Vec3{a * (leg + .008f), b * (leg - .035f), e}, X * a, .0095f, zincOld);
                    }
            }
        }
        for (float a : sides) {
            m.box(c + Vec3{0, a * (depth + .005f), low + .06f}, {leg + .16f, .006f, .17f}, zincOld, .002f);
            m.box(c + Vec3{0, a * (depth + .005f), high - .06f}, {leg + .16f, .006f, .12f}, zincOld, .002f);
            for (int i = 0; i < 7; ++i)
                m.hexBolt(c + Vec3{(i - 3) * .16f, a * (depth + .011f), low + .05f}, Y * a, .0135f, zincOld);
            // Knee braces stiffen the portal against wind on the heads.
            angle(m, c + Vec3{-leg, a * leg, low - 1.05f}, c + Vec3{-1.45f, a * depth, low + .02f}, Y * -a,
                  normalize(Vec3{1, 0, 1}), .076f, .008f);
        }
        Prototype p;
        p.name = "Lattice leg on drilled pier";
        p.meshes.push_back(std::move(f));
        p.meshes.push_back(std::move(m));
        uint32_t id = group(std::move(p));
        for (float s : sides)
            out.instances[id].add(Mat4::translation({s * half, 0, 0}) * Mat4::rotation_z(s > 0 ? 0 : kPi));
    }

    void bridge() {
        Fabrication m("Welded box truss", truss);
        float x0 = -half - leg - .15f, x1 = half + leg + .15f;
        for (float a : sides)
            for (float z : {low, high}) angle(m, {x0, a * depth, z}, {x1, a * depth, z}, Y * -a, Z * (z == low ? 1.f : -1.f), .1f, .01f);
        int bays = int(std::round((x1 - x0) / .92f));
        float bay = (x1 - x0) / bays;
        for (int i = 0; i <= bays; ++i) {
            float x = x0 + i * bay;
            for (float a : sides) {
                m.bar({x, a * depth, low + .02f}, {x, a * depth, high - .02f}, Y, .058f, .008f, zincOld);
                if (i < bays) {
                    bool up = i < bays / 2; // Pratt pattern: diagonals fall toward midspan
                    Vec3 p{x + .03f, a * (depth + .005f), up ? high - .04f : low + .04f};
                    Vec3 q{x + bay - .03f, a * (depth + .005f), up ? low + .04f : high - .04f};
                    angle(m, p, q, Y * -a, normalize(cross(q - p, Y)), .058f, .007f);
                    for (Vec3 e : {p, q}) {
                        m.box(e, {.075f, .004f, .062f}, zincOld, .001f);
                        for (float k : sides) m.hexBolt(e + Vec3{k * .04f, a * .004f, 0}, Y * a, .0095f, zincOld);
                    }
                }
            }
            for (float z : {low, high}) {
                m.bar({x, -depth, z}, {x, depth, z}, Z, .058f, .008f, zincOld);
                if (i < bays && z == low) {
                    float t = (i & 1) ? 1.f : -1.f;
                    m.bar({x, -t * depth, z}, {x + bay, t * depth, z}, Z, .05f, .007f, zincOld);
                }
            }
        }
        out.meshes.push_back(std::move(m));

        // Pressure-locked grating, toe boards and three-rail guards.
        Fabrication g("Bar grating", walkway);
        float z = high + .035f, x = x1;
        for (int i = 0; i <= 26; ++i) {
            float y = lerpf(-depth + .01f, depth - .01f, i / 26.f);
            g.box({0, y, z}, {x, .0024f, .0165f}, zincOld, 0);
        }
        for (int i = 0; i <= int(2 * x / .1f); ++i) g.box({-x + i * .1f, 0, z + .013f}, {.003f, depth - .01f, .0032f}, zincOld, 0);
        for (float a : sides) g.box({0, a * depth, z + .04f}, {x, .0035f, .058f}, safety, .001f);
        out.meshes.push_back(std::move(g));

        Fabrication h("Walkway guard rails", handrail);
        int posts = int(std::round(2 * x / 1.45f));
        for (float a : sides) {
            float y = a * (depth + .022f);
            for (int i = 0; i <= posts; ++i) {
                float px = lerpf(-x + .03f, x - .03f, float(i) / posts);
                h.rod({px, y, high - .12f}, {px, y, high + 1.12f}, .0213f, safety, 20);
                h.box({px, y - a * .012f, high - .05f}, {.045f, .006f, .07f}, zincOld, .002f);
                for (float k : sides) h.hexBolt({px + k * .03f, y + a * .002f, high - .05f}, Y * a, .008f, zincOld);
            }
            for (float k : {.58f, 1.12f}) h.rod({-x + .03f, y, high + k}, {x - .03f, y, high + k}, .0213f, safety, 20);
        }
        // The ladder lands through a chained gap at the left end.
        for (float k : {.58f, 1.12f}) {
            h.rod({x - .03f, -depth - .022f, high + k}, {x - .03f, depth + .022f, high + k}, .0213f, safety, 20);
            for (float a : sides) h.rod({-x + .03f, a * (depth + .022f), high + k}, {-x + .03f, a * .27f, high + k}, .0213f, safety, 20);
        }
        for (float a : sides) h.rod({-x + .03f, a * .27f, high}, {-x + .03f, a * .27f, high + 1.12f}, .0213f, safety, 20);
        out.meshes.push_back(std::move(h));
        auto chain = strand("Landing chain", handrail, zincOld);
        for (float k : {.55f, 1.06f})
            wire(chain, .005f, {{-x + .03f, -.25f, high + k}, {-x + .03f, -.12f, high + k - .055f}, {-x + .03f, .12f, high + k - .055f}, {-x + .03f, .25f, high + k}});
        out.curves.push_back(std::move(chain));
    }

    void cagedLadder() {
        Fabrication m("Ladder stringers, rungs and safety cage", ladder);
        float x = -half - leg - .34f, top = high + 1.12f;
        for (float a : sides) {
            m.bar({x, a * .225f, .52f}, {x, a * .225f, top}, Y, .064f, .0095f, zincOld);
            // Stringers curve onto the landing as grab rails.
            m.bar({x, a * .225f, top - .01f}, {x + .2f, a * .27f, top - .01f}, Z, .03f, .0095f, zincOld);
            for (float z = 1.1f; z < high; z += 1.62f) m.bar({x, a * .225f, z}, {-half - leg, a * .3f, z}, Z, .05f, .008f, zincOld);
        }
        for (float z = .72f; z < high + .1f; z += .305f) m.rod({x, -.225f, z}, {x, .225f, z}, .0105f, zincOld, 14);
        constexpr int seg = 18;
        auto hoop = [&](int i, float flare) {
            float a = lerpf(-.5f, .5f, float(i) / seg) * kPi * 1.18f;
            float r = .365f + flare;
            return Vec3{x - .3f - r * std::cos(a) * 1.04f, r * std::sin(a), 0};
        };
        for (int k = 0; k <= 7; ++k) {
            float z = lerpf(2.75f, top, k / 7.f), flare = k ? 0 : .07f;
            for (int i = 0; i < seg; ++i) {
                Vec3 p = hoop(i, flare) + Z * z, q = hoop(i + 1, flare) + Z * z;
                m.bar(p, q, normalize(cross(q - p, Z)), .052f, .0065f, zincOld);
            }
            for (int e : {0, seg}) m.bar(hoop(e, flare) + Z * z, {x, e ? .235f : -.235f, z}, Y, .052f, .0065f, zincOld);
        }
        for (int i : {1, 4, 7, 9, 11, 14, 17}) {
            Vec3 p = hoop(i, .07f) + Z * 2.75f, q = hoop(i, -.006f) + Z * (2.75f + (top - 2.75f) / 7), r = hoop(i, -.006f) + Z * top;
            Vec3 n = normalize(Vec3{q.x - (x - .3f), q.y, 0});
            m.bar(p, q, n, .04f, .0055f, zincOld);
            m.bar(q, r, n, .04f, .0055f, zincOld);
        }
        // Locked climb guard over the first rungs.
        m.box({x - .045f, 0, 1.75f}, {.004f, .27f, .95f}, zincOld, .002f);
        m.box({x - .062f, .2f, 1.75f}, {.014f, .022f, .03f}, black, .004f);
        out.meshes.push_back(std::move(m));
    }

    // Three-aspect colour-light head: cast case, oval target and hooded roundels.
    uint32_t head(int aspect) {
        Fabrication h("Signal case, target and hoods", heads), l("Glass roundels", lens);
        constexpr Vec3 c, f = Y;
        constexpr float pitch = .292f, w = .3f, r = .3f;
        // Stadium-shaped target plate.
        Mesh plate;
        plate.default_part = heads;
        plate.default_material = black;
        constexpr int n = 56;
        for (int layer = 0; layer < 2; ++layer)
            for (int i = 0; i < n; ++i) {
                float a = kTwoPi * i / n;
                float z = std::sin(a) * r + (std::sin(a) >= 0 ? pitch : -pitch);
                plate.positions.push_back(c + X * (w * std::cos(a)) + Z * z + f * (layer ? .006f : 0));
            }
        for (uint32_t i = 0; i < n; ++i) {
            uint32_t j = (i + 1) % n;
            plate.indices.insert(plate.indices.end(), {i, j, j + n, i, j + n, i + n});
            if (i + 1 < n && i) plate.indices.insert(plate.indices.end(), {0, i + 1, i, n, n + i, n + i + 1});
        }
        plate.double_sided = true;
        compute_normals(plate);
        for (auto& v : plate.normals) v = f; // Flat stamping; the rim is millimetres thick
        compute_tangents(plate);
        ensure_attrs(plate);
        append_mesh(h, plate);
        h.box(c - f * .115f, {.125f, .11f, .43f}, black, .02f);
        for (float k : sides) h.box(c + X * (k * .128f) - f * .12f + Z * .25f, {.008f, .03f, .035f}, zincOld, .002f);
        const Mat dark[] = {green, amber, red}, bright[] = {litGreen, litAmber, litRed};
        for (int i = 0; i < 3; ++i) {
            Vec3 p = c + Z * ((1 - i) * pitch) + f * .007f;
            Mat mat = aspect == i ? bright[i] : dark[i];
            l.rod(p, p + f * .014f, .106f, mat, 36);
            l.rod(p + f * .014f, p + f * .026f, .106f, mat, 36, .074f);
            l.rod(p + f * .026f, p + f * .032f, .074f, mat, 36, .025f);
            h.pipe(p, p + f * .02f, .106f, .124f, black, 36);
            visor(h, p, f, .12f, .29f, black);
        }
        Prototype proto;
        proto.name = "Three-aspect colour-light head";
        proto.meshes.push_back(std::move(h));
        proto.meshes.push_back(std::move(l));
        return group(std::move(proto));
    }

    void signals(const std::string& running) {
        Fabrication m("Signal masts and brackets", heads);
        const uint32_t aspects[] = {head(0), head(1), head(2)};
        Fabrication p("Number plates", plates);
        auto cable = strand("Signal cable drops", heads, sleeve);
        int unit = 0;
        for (float face : {1.f, -1.f})
            for (float s : sides) {
                float x = s * centre + face * .72f * s, y = face * (depth + .33f);
                Vec3 f = Y * face;
                // Mast stands off the truss on two channel brackets.
                m.rod({x, y, low - .56f}, {x, y, high + 1.95f}, .057f, zincOld, 28);
                m.rod({x, y, high + 1.95f}, {x, y, high + 1.98f}, .064f, zincOld, 28);
                for (float z : {low + .05f, high - .05f}) {
                    for (float k : sides) m.bar({x + k * .065f, face * (depth - .02f), z}, {x + k * .065f, y + face * .05f, z}, X, .076f, .009f, zincOld);
                    m.box({x, y + face * .062f, z}, {.105f, .007f, .045f}, zincOld, .002f);
                    for (float k : sides) m.hexBolt({x + k * .085f, y + face * .069f, z}, f, .0095f, zincOld);
                }
                // Heads govern the movement: upper for the route, lower for the diverge.
                int upper = running == "stop" ? 2 : running == "approach" ? 1 : unit % 2 ? 1 : 0;
                int lower = running == "clear" && unit == 3 ? 1 : 2;
                float drop[] = {high + 1.32f, low + .42f};
                int state[] = {upper, lower};
                for (int i = 0; i < 2; ++i) {
                    Vec3 c{x, y + face * .33f, drop[i]};
                    out.instances[aspects[state[i]]].add(Mat4::translation(c) * Mat4::rotation_z(face > 0 ? 0 : kPi));
                    for (float k : {-.3f, .3f}) {
                        m.box({x, y + face * .1f, c.z + k}, {.045f, .12f, .018f}, zincOld, .004f);
                        m.rod({x, y, c.z + k - .04f}, {x, y, c.z + k + .04f}, .069f, zincOld, 24);
                    }
                    // Each case feeds down the mast and enters the truss just below its bracket.
                    float turn = i ? low + .1f : high - .3f;
                    wire(cable, .0135f, {{x + .03f, y + face * .12f, c.z - .4f}, {x + .05f, y + face * .11f, c.z - .54f},
                                         {x + .075f, y + face * .02f, c.z - .62f}, {x + .075f, y, lerpf(c.z - .62f, turn, .6f)},
                                         {x + .08f, y - face * .04f, turn + .03f}, {x + .09f, face * (depth - .04f), turn}});
                }
                // Railroads number signals by milepost, odd and even by direction.
                const char* number[] = {"214-1", "214-3", "214-2", "214-4"};
                Vec3 c{x, y + face * .075f, low - .38f}, u = X * -face;
                p.box(c, {.31f, .003f, .105f}, white, .001f);
                letter(p, number[unit], c + f * .0045f, u, Z, .125f, black, .9f);
                for (float k : sides) p.hexBolt(c + X * (k * .28f) + f * .003f, f, .006f, zincOld);
                ++unit;
            }
        out.meshes.push_back(std::move(m));
        out.meshes.push_back(std::move(p));

        // Trunk cables follow the lower chord, drop down a leg and dive to the relay house.
        for (int i = 0; i < 4; ++i) {
            float o = .034f * i;
            wire(cable, .0145f, {{-half + .3f, depth - .08f - o, low + .11f}, {-3, depth - .08f - o, low + .108f}, {0, depth - .08f - o, low + .112f},
                                 {3, depth - .08f - o, low + .107f}, {half - .1f, depth - .08f - o, low + .11f},
                                 {half + leg - .09f, depth - .14f - o, low - .1f}, {half + leg - .07f, .19f - o, low - .8f},
                                 {half + leg - .07f, .15f - o, 4}, {half + leg - .07f, .16f - o, 1.6f}, {half + leg - .07f, .1f - o, .62f}});
        }
        out.curves.push_back(std::move(cable));
        Fabrication c("Cable riser and junction case", hut);
        c.box({half + leg + .1f, 0, 1.35f}, {.09f, .24f, .38f}, alloy, .012f);
        c.box({half + leg + .193f, 0, 1.35f}, {.005f, .21f, .35f}, alloy, .003f);
        c.box({half + leg + .204f, .17f, 1.35f}, {.012f, .012f, .04f}, black, .003f);
        for (float k : {-.1f, 0.f, .1f}) c.rod({half + leg + .1f, k, -.2f}, {half + leg + .1f, k, .98f}, .03f, zincOld, 20);
        out.meshes.push_back(std::move(c));
    }

    Vec2 hutAt() const { return {half + 2.95f, -3.7f}; }

    void bungalow() {
        Fabrication m("Corrugated relay bungalow", hut);
        auto local = relayHouse(hut, {alloy, alloy, alloy, black, concrete}, "214");
        Vec2 c = hutAt();
        append_mesh(m, local, Mat4::translation({c.x, c.y, .02f}));
        m.box({half + 1.35f, -1.3f, .02f}, {.34f, .24f, .06f}, concrete, .012f);
        m.box({half + 1.35f, -1.3f, .081f}, {.28f, .18f, .006f}, zincOld, .003f);
        out.meshes.push_back(std::move(m));
    }
};

bool generate(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out = AssetGeometry{};
    out.asset_name = "rail_signal_gantry_bridge";
    out.category = "structure.rail";
    SignalBridge b(out, seed, params, env);
    Mesh rails;
    rails.name = "Running rails";
    rails.default_part = b.steel;
    uint32_t plates = b.chairs();
    for (float s : sides) b.plainLine(s * SignalBridge::centre, 24, plates, rails);
    out.meshes.push_back(std::move(rails));
    b.placeTies();
    b.ballast([](float, float) { return true; });
    b.towers();
    b.bridge();
    b.cagedLadder();
    b.signals(params.get_string("aspect", "clear"));
    b.bungalow();
    Vec2 hut = b.hutAt();
    for (float s : sides) b.apron(s < 0 ? "legA" : "legB", {s * b.half, 0}, {1.5f, 1.4f}, 3000);
    b.apron("hut", hut, {2.3f, 2}, 8000);
    b.weeds(3600, {-8.2f, b.yMin - .5f}, {10.5f, b.yMax + .5f}, [&](float x, float y) {
        float a = std::abs(x);
        if (std::abs(a - b.half) < .75f && std::abs(y) < .75f) return 0.f;
        if (std::abs(x - hut.x) < 1.5f && std::abs(y - hut.y) < 1.2f) return 0.f;
        return a < 3.8f ? .035f * env.age : .1f + .75f * smoothstep(4.2f, 4.8f, a) * smoothstep(8.2f, 6.8f, a);
    });
    b.formation(b.half + 4.6f, 16, 1.6f);
    auto& h = out.terrain_hint;
    h.preferred_target_z = 4.7f;
    h.preferred_camera_dist = 20;
    AABB frame;
    frame.expand({-b.half - 1.5f, b.yMin - .25f, -.05f});
    frame.expand({hut.x + 1.4f, b.yMax + .25f, 9.75f});
    b.finishAsset(221000, frame);
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("rail_signal_gantry_bridge", "structure.rail",
                    "Double-track lattice signal bridge with colour-light heads, caged ladder and relay bungalow", generate)
