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

struct Crossing : Permanent {
    static constexpr float crown = .27f;    // Top of rail and deck
    static constexpr float laneEdge = 3.66f, pavement = 4.05f, roadEnd = 11.2f, deck = 4.55f, joint = 1.47f;
    bool lit;
    float angle;
    PartId road, paint, panels, mast, buck, lamps, gate, hut, base;
    Mat asphalt, yellowLine, whiteLine, rubber, pipeSteel, alloy, white, red, black, glass, glow, bronze, slab, shoulder;

    Crossing(AssetGeometry& asset, Seed root, const AssetParams& params, EnvState state)
        : Permanent(asset, root, params, state, crown - .2012f) {
        yMin = -8;
        yMax = 8;
        crest = [](float) { return Vec2{-1.62f, 1.62f}; };
        rail = [](float x, float) { return std::abs(std::abs(x) - railSeat); };
        // Zero is lowered across the lane, ninety is stowed.
        angle = deg_to_rad(clampf(params.get_float("gate_angle", 0), 0, 88));
        lit = params.get_float("active", angle < 1.2f ? 1.f : 0.f) >= .5f;
        road = out.register_part("Highway approach", "road.asphalt");
        paint = out.register_part("Pavement markings", "road.marking");
        panels = out.register_part("Crossing surface panels", "road.crossing_panel");
        mast = out.register_part("Signal masts", "rail.crossing_mast");
        buck = out.register_part("Crossbucks", "rail.crossbuck");
        lamps = out.register_part("Flashing signals", "rail.flasher");
        gate = out.register_part("Barrier arms and mechanisms", "rail.crossing_gate");
        hut = out.register_part("Relay bungalow", "rail.bungalow");
        base = out.register_part("Foundations", "structure.foundation");
        float w = env.weathering;
        asphalt = mat_id(B::AsphaltWeathered);
        auto line = [&](Vec3 rgb, float nir) {
            // This name selects the engine's scuffed thermoplastic response.
            return finish("road_paint", B::DefaultNeutral, rgb, nir, .62f);
        };
        whiteLine = line(lerp({.6f, .59f, .56f}, {.36f, .35f, .32f}, w), .52f);
        yellowLine = line(lerp({.56f, .33f, .035f}, {.36f, .22f, .045f}, w), .5f);
        rubber = finish("crossing_flange_rubber", B::DefaultNeutral, {.024f, .024f, .025f}, .035f, .78f);
        slab = finish("crossing_deck_concrete", B::WeatheredConcrete, {.225f, .215f, .195f}, .26f, .82f, 0, 0, true);
        pipeSteel = finish("crossing_mast_galvanized", B::GalvanizedSteel, {.37f, .385f, .4f}, .36f, .47f, .55f, 0, true);
        alloy = finish("crossing_bungalow_aluminum", B::GalvanizedSteel, {.44f, .455f, .465f}, .44f, .45f, .5f, 0, true);
        white = finish("crossing_sheeting_white", B::DefaultNeutral, lerp({.7f, .7f, .69f}, {.55f, .54f, .5f}, w * .7f),
                       .68f, .38f, 0, .25f);
        red = finish("crossing_sheeting_red", B::DefaultNeutral, lerp({.44f, .02f, .018f}, {.35f, .05f, .04f}, w * .7f), .52f,
                     .38f, 0, .25f);
        black = finish("crossing_signal_black", B::DefaultNeutral, {.02f, .02f, .021f}, .035f, .6f, 0, .08f);
        bronze = finish("crossing_bell_bronze", B::DefaultNeutral, {.31f, .2f, .095f}, .38f, .42f, .85f);
        shoulder = finish("crossing_shoulder_stone", B::GravelRoad, {.108f, .094f, .077f}, .15f, .92f, 0, 0, true);
        scoured = {panels, base, hut};
        glass = finish("crossing_roundel_dark", B::DefaultNeutral, {.17f, .008f, .007f}, .42f, .1f, 0, .85f);
        // A burning lamp reads as a saturated, bright roundel against its unlit twin.
        glow = finish("crossing_roundel_lit", B::DefaultNeutral, {.98f, .055f, .03f}, .9f, .22f);
    }

    // The track library runs along Y. Turn it under the road, which runs along Y.
    void turn() {
        Mat4 spin = Mat4::rotation_z(kHalfPi);
        for (auto& m : out.meshes) {
            Mesh turned;
            turned.name = m.name;
            turned.default_part = m.default_part;
            turned.default_material = m.default_material;
            append_mesh(turned, m, spin);
            m = std::move(turned);
        }
        for (auto& g : out.instances)
            for (auto& xf : g.transforms) xf = spin * xf;
    }

    static float grade(float y) {
        return lerpf(crown - .003f, .014f, smoothstep(1.9f, roadEnd + 1, std::abs(y)));
    }
    float surface(float x, float y) const {
        float a = std::abs(x);
        float camber = .016f * std::max(0.f, a - 1) * smoothstep(1.6f, 5, std::abs(y));
        float rut = .006f * env.weathering * (std::exp(-std::pow((a - 1.05f) / .3f, 2.f)) + std::exp(-std::pow((a - 2.75f) / .3f, 2.f)));
        return grade(y) - camber - rut + .003f * gradient_noise(grain + Vec3{x, y, 2} * .9f);
    }

    void highway() {
        for (float s : sides) {
            Mesh top, verge;
            top.name = "Asphalt approach";
            top.default_material = asphalt;
            top.default_part = road;
            verge.name = "Gravel shoulder";
            verge.default_material = shoulder;
            verge.default_part = road;
            constexpr int nx = 44, ny = 90;
            for (int j = 0; j <= ny; ++j)
                for (int i = 0; i <= nx; ++i) {
                    float y = s * lerpf(joint, roadEnd, float(j) / ny);
                    float t = 2.f * i / nx - 1;
                    float ragged = .045f * gradient_noise(grain + Vec3{t > 0 ? 5.f : 0.f, y * 2.3f, 0});
                    float x = t * (pavement + (std::abs(t) == 1 ? ragged : 0));
                    top.positions.push_back({x, y, std::abs(t) == 1 ? surface(x, y) - .035f : surface(x, y)});
                    top.uvs.push_back({t * pavement / laneEdge, 20 + y});
                    if (i == nx || j == ny) continue;
                    uint32_t a = j * (nx + 1) + i, b = a + 1, d = a + nx + 1, c = d + 1;
                    if (s > 0)
                        top.indices.insert(top.indices.end(), {a, b, c, a, c, d});
                    else
                        top.indices.insert(top.indices.end(), {a, c, b, a, d, c});
                }
            constexpr float fall[] = {pavement - .12f, pavement + .28f, pavement + .75f, pavement + 1.15f, pavement + 1.75f};
            constexpr float depth[] = {.042f, .028f, .055f, .16f, .5f};
            for (float side : sides) {
                uint32_t start = verge.positions.size();
                for (int j = 0; j <= ny; ++j)
                    for (int i = 0; i < 5; ++i) {
                        // The first row banks the shoulder down into the track ballast.
                        float y = s * (j ? lerpf(joint - .06f, roadEnd, float(j - 1) / (ny - 1)) : joint - .6f);
                        float x = side * fall[i];
                        float bump = i ? .035f * gradient_noise(grain + Vec3{x, y, 7} * 2.1f) : 0;
                        float z = surface(side * pavement, y) - depth[i] + bump;
                        // Feather out just above grade instead of diving under it.
                        if (i < 4) z = std::max(z, .012f - .012f * i + .4f * bump);
                        if (!j) z = std::min(z, -.03f);
                        verge.positions.push_back({x + bump, y, z});
                        verge.uvs.push_back({x, y});
                        if (i == 4 || j == ny) continue;
                        uint32_t a = start + j * 5 + i, b = a + 1, d = a + 5, c = d + 1;
                        if (s * side > 0)
                            verge.indices.insert(verge.indices.end(), {a, b, c, a, c, d});
                        else
                            verge.indices.insert(verge.indices.end(), {a, c, b, a, d, c});
                    }
            }
            uint32_t end = top.positions.size(), row = ny * (nx + 1);
            for (int i = 0; i <= nx; ++i) {
                Vec3 p = top.positions[row + i];
                top.positions.push_back(p);
                top.positions.push_back(p - Z * .3f);
                top.uvs.insert(top.uvs.end(), 2, top.uvs[row + i]);
                if (i == nx) continue;
                uint32_t a = end + 2 * i;
                if (s > 0)
                    top.indices.insert(top.indices.end(), {a, a + 2, a + 3, a, a + 3, a + 1});
                else
                    top.indices.insert(top.indices.end(), {a, a + 3, a + 2, a, a + 1, a + 3});
            }
            compute_tangents(top);
            compute_tangents(verge);
            out.meshes.push_back(std::move(top));
            out.meshes.push_back(std::move(verge));
        }
    }

    // Thermoplastic follows the paved surface, so long strokes are subdivided.
    void stripe(Mesh& m, Vec2 a, Vec2 b, float width, Mat mat) const {
        Vec2 d = b - a;
        float len = length(d);
        Vec2 n = Vec2{-d.y, d.x} * (.5f * width / len);
        int steps = std::max(2, int(len / .16f));
        Mesh s;
        s.default_part = paint;
        s.default_material = mat;
        for (int i = 0; i <= steps; ++i)
            for (float k : {-1.f, 0.f, 1.f}) {
                Vec2 p = a + d * (float(i) / steps) + n * k;
                s.positions.push_back({p.x, p.y, surface(p.x, p.y) + .0045f});
                s.uvs.push_back({k, len * i / steps});
                if (i == steps || k > 0) continue;
                uint32_t v = s.positions.size() - 1;
                s.indices.insert(s.indices.end(), {v, v + 3, v + 4, v, v + 4, v + 1});
            }
        compute_tangents(s);
        if (!s.normals.empty() && s.normals[0].z < 0) {
            for (size_t i = 0; i < s.indices.size(); i += 3) std::swap(s.indices[i + 1], s.indices[i + 2]);
            compute_normals(s);
            compute_tangents(s);
        }
        append_mesh(m, s);
    }

    void markings() {
        Mesh m;
        m.name = "Pavement markings";
        m.default_part = paint;
        for (float s : sides) {
            for (float k : sides) {
                stripe(m, {k * .1f, s * 1.62f}, {k * .1f, s * (roadEnd - .02f)}, .1f, yellowLine);
                stripe(m, {k * laneEdge, s * 1.62f}, {k * laneEdge, s * (roadEnd - .02f)}, .1f, whiteLine);
            }
            // Traffic keeps right: southbound uses -X on the +Y approach.
            float c = -s * 1.88f;
            auto at = [&](float u, float v) { return Vec2{c - s * u, s * (8.65f - v)}; };
            stripe(m, {-s * .3f, s * 5.75f}, {-s * (laneEdge - .12f), s * 5.75f}, .61f, whiteLine);
            // Foreshortened R X R legend read from the driver's seat.
            stripe(m, at(-1.05f, -1.75f), at(1.05f, 1.75f), .33f, whiteLine);
            stripe(m, at(1.05f, -1.75f), at(-1.05f, 1.75f), .33f, whiteLine);
            for (float side : sides) {
                float o = side * 1.02f - .24f;
                stripe(m, at(o, -.85f), at(o, .85f), .13f, whiteLine);
                stripe(m, at(o, .78f), at(o + .36f, .78f), .15f, whiteLine);
                stripe(m, at(o, .05f), at(o + .36f, .05f), .15f, whiteLine);
                stripe(m, at(o + .4f, .72f), at(o + .4f, .1f), .13f, whiteLine);
                stripe(m, at(o + .13f, .05f), at(o + .45f, -.85f), .13f, whiteLine);
            }
        }
        out.meshes.push_back(std::move(m));
    }

    void surfacePanels() {
        Fabrication m("Full-depth concrete panels and rubber seals", panels);
        constexpr int count = 4;
        float span = 2 * deck / count, z = crown - .078f;
        for (int i = 0; i < count; ++i) {
            Rng r(seed.child("panel", i));
            float x = -deck + (i + .5f) * span;
            for (int row = -1; row <= 1; ++row) {
                float inner = row ? railSeat + .049f : 0, outer = row ? joint - .025f : railSeat - .0373f - .068f;
                float y = row * .5f * (inner + outer), half = row ? .5f * (outer - inner) : outer;
                float drop = r.range(-.004f, .001f);
                m.box({x, y, z + drop}, {span * .5f - .006f, half, .075f}, slab, .006f);
                // Edge armour, lag screws and lifting sockets.
                for (float s : sides) {
                    m.box({x, y + s * (half - .004f), z + drop + .068f}, {span * .5f - .007f, .0085f, .0085f}, oxide, .001f);
                    m.box({x + s * (span * .5f - .011f), y, z + drop + .068f}, {.0085f, half, .0085f}, oxide, .001f);
                    for (int k = -1; k <= 1; ++k) {
                        Vec3 p{x + k * span * .33f, y + s * half * (row ? .25f : .62f), crown - .0018f};
                        m.rod(p, p + Z * .0012f, .034f, rubber, 20);
                        m.rod(p + Z * .0008f, p + Z * .003f, .017f, spring, 6);
                    }
                }
            }
        }
        // Broomed wearing face, blackened where wheels cross and stained by drips.
        Mesh wear;
        wear.name = "Worn panel faces";
        wear.default_part = panels;
        wear.default_material = slab;
        auto face = [&](float x0, float x1, float y0, float y1) {
            constexpr int nx = 34;
            int ny = std::max(6, int((y1 - y0) / .065f));
            uint32_t start = wear.positions.size();
            for (int j = 0; j <= ny; ++j)
                for (int i = 0; i <= nx; ++i) {
                    Vec3 p{lerpf(x0, x1, float(i) / nx), lerpf(y0, y1, float(j) / ny), crown - .0018f};
                    float lane = std::abs(p.x), track = 0;
                    for (float c : {1.02f, 2.74f}) track = std::max(track, std::exp(-std::pow((lane - c) / .24f, 2.f)));
                    float oil = std::exp(-std::pow((lane - 1.88f) / .2f, 2.f)) * saturate(.4f + 2 * fbm(grain + p * 1.3f, 3));
                    float grit = fbm(grain + p * Vec3{2.1f, 1.1f, 1}, 4);
                    float gain = 1 + .5f * grit - (.6f * track + .55f * oil) * (.45f + .7f * env.weathering);
                    float lip = std::min({p.x - x0, x1 - p.x, p.y - y0, y1 - p.y});
                    gain *= .72f + .28f * smoothstep(0, .07f, lip);
                    Vec3 rgb = Vec3{.215f, .203f, .182f} * gain;
                    wear.positions.push_back(p);
                    wear.uvs.push_back({p.x, p.y});
                    wear.vertex_albedo.emplace_back(rgb, .25f * gain);
                    if (i == nx || j == ny) continue;
                    uint32_t a = start + j * (nx + 1) + i, b = a + 1, d = a + nx + 1, c = d + 1;
                    wear.indices.insert(wear.indices.end(), {a, b, c, a, c, d});
                }
        };
        for (int i = 0; i < count; ++i) {
            float x0 = -deck + i * span + .021f, x1 = x0 + span - .042f;
            float g = railSeat - .0373f - .068f - .014f, f0 = railSeat + .049f + .014f, f1 = joint - .039f;
            face(x0, x1, -g, g);
            face(x0, x1, f0, f1);
            face(x0, x1, -f1, -f0);
        }
        compute_tangents(wear);
        out.meshes.push_back(std::move(wear));
        for (float s : sides) {
            m.box({0, s * (railSeat - .0373f - .066f), crown - .1f}, {deck, .008f, .072f}, rubber, .003f);
            m.box({0, s * (railSeat + .0425f), crown - .06f}, {deck, .0055f, .057f}, rubber, .002f);
            m.box({0, s * joint, crown - .06f}, {deck, .022f, .055f}, rubber, .004f);
        }
        // Sloped end restraints stop dragging equipment catching the deck.
        for (float s : sides)
            for (int row = -1; row <= 1; ++row) {
                float y = row * 1.105f, half = row ? .3f : .59f;
                m.box({s * (deck + .1f), y, crown - .12f}, {.13f, half, .012f}, oxide, .003f, Mat4::rotation_y(s * .55f));
            }
        out.meshes.push_back(std::move(m));
    }

    // One flasher: background disc, hooded housing and stepped roundel facing +Y.
    void flasher(Fabrication& m, Vec3 p, float face, Mat lens) const {
        Vec3 f = Y * face;
        m.rod(p - f * .16f, p - f * .02f, .125f, black, 28, .17f);
        m.rod(p - f * .012f, p, .305f, black, 48);
        m.rod(p, p + f * .012f, .152f, lens, 40);
        m.rod(p + f * .012f, p + f * .024f, .152f, lens, 40, .118f);
        m.rod(p + f * .024f, p + f * .031f, .118f, lens, 40, .05f);
        visor(m, p, f, .166f, .28f, black);
    }

    // Built facing +Y with the arm reaching toward +X.
    void signal(int which) {
        Mat4 place = which ? Mat4::translation({5.45f, -3.95f, 0}) * Mat4::rotation_z(kPi)
                           : Mat4::translation({-5.45f, 3.95f, 0});
        Rng r(seed.child("signal", which));
        place = place * Mat4::rotation_x(r.range(-.007f, .007f) - .05f * env.wind_damage);
        auto store = [&](const Fabrication& local) {
            Fabrication m(local.name.c_str(), local.default_part);
            append_mesh(m, local, place);
            out.meshes.push_back(std::move(m));
        };
        Fabrication f("Pier and anchor bolts", base);
        f.box(Z * -.28f, {.42f, .42f, .4f}, concrete, .02f);
        f.rod(Z * .12f, Z * .135f, .21f, pipeSteel, 32);
        for (int i = 0; i < 4; ++i) {
            Vec3 p = radial(kPi / 4 + i * kHalfPi) * .165f + Z * .135f;
            f.rod(p, p + Z * .055f, .012f, spring, 12);
            f.hexBolt(p, Z, .02f, pipeSteel);
        }
        store(f);

        Fabrication m("Mast, junction base and bell", mast);
        m.rod(Z * .135f, Z * .6f, .155f, pipeSteel, 36, .095f);
        m.box({0, .135f, .36f}, {.075f, .012f, .1f}, alloy, .004f, Mat4::rotation_x(.12f));
        m.rod(Z * .55f, Z * 4.42f, .0635f, pipeSteel, 36);
        m.rod(Z * .6f, Z * .66f, .088f, pipeSteel, 36);
        // Electromechanical bell with its cast gong.
        m.rod(Z * 4.42f, Z * 4.47f, .078f, pipeSteel, 32);
        m.box({0, -.01f, 4.55f}, {.085f, .075f, .085f}, alloy, .012f);
        m.rod({0, .06f, 4.57f}, {0, .095f, 4.57f}, .035f, bronze, 24);
        m.rod({0, .095f, 4.57f}, {0, .13f, 4.57f}, .15f, bronze, 44, .135f);
        m.rod({0, .13f, 4.57f}, {0, .158f, 4.57f}, .135f, bronze, 44, .07f);
        m.rod({0, .158f, 4.57f}, {0, .172f, 4.57f}, .022f, spring, 6);
        store(m);

        Fabrication x("Retroreflective crossbuck", buck);
        for (float face : sides) {
            Vec3 c{0, face * .098f, 3.86f}, u = X * -face;
            for (int blade = 0; blade < 2; ++blade) {
                float tilt = blade ? -kPi / 4 : kPi / 4;
                Vec3 a = u * std::cos(tilt) + Z * std::sin(tilt), b = Z * std::cos(tilt) - u * std::sin(tilt);
                Vec3 p = c + Y * (face * (blade ? .009f : 0));
                x.bar(p - a * .61f, p + a * .61f, Y * face, .229f, .004f, white);
                Vec3 q = p + Y * (face * .0035f);
                if (blade) {
                    letter(x, "CROSSING", q, a, b, .125f, black);
                } else {
                    letter(x, "RAIL", q - a * .37f, a, b, .125f, black, .92f);
                    letter(x, "ROAD", q + a * .37f, a, b, .125f, black, .92f);
                }
            }
            for (float k : sides) x.hexBolt(c + Z * (k * .05f) + Y * (face * .014f), Y * face, .011f, pipeSteel);
            x.bar(c - Z * .3f - Y * (face * .02f), c + Z * .3f - Y * (face * .02f), Y, .05f, .012f, pipeSteel);
        }
        for (float k : {-.24f, .24f}) x.rod(Z * (3.86f + k - .02f), Z * (3.86f + k + .02f), .074f, pipeSteel, 28);
        store(x);

        Fabrication l("Hooded flashing-light units", lamps);
        l.rod(Z * 2.71f, Z * 2.87f, .092f, pipeSteel, 28);
        l.rod({-.47f, 0, 2.79f}, {.47f, 0, 2.79f}, .034f, pipeSteel, 24);
        for (float face : sides)
            for (float s : sides) {
                Vec3 p{s * .4f, face * .27f, 2.79f};
                l.rod({s * .4f, 0, 2.79f}, {s * .4f, face * .13f, 2.79f}, .036f, black, 20);
                // Wig-wag: the two units of a pair alternate.
                bool on = lit && (s * face > 0) == (which == 0);
                flasher(l, p, face, on ? glow : glass);
            }
        store(l);
        barrier(which, store);
    }

    template <class Store> void barrier(int which, Store store) {
        Fabrication g("Gate mechanism, counterweights and arm", gate);
        constexpr float pivotZ = 1.13f, front = .33f;
        g.box({0, .19f, pivotZ}, {.17f, .1f, .25f}, alloy, .014f);
        g.box({0, .296f, pivotZ}, {.145f, .008f, .22f}, alloy, .004f);
        for (float k : {-.17f, .17f}) {
            g.rod({0, 0, pivotZ + k - .03f}, {0, 0, pivotZ + k + .03f}, .083f, pipeSteel, 28);
            g.box({0, .085f, pivotZ + k}, {.05f, .035f, .03f}, pipeSteel, .004f);
        }
        g.rod({-.21f, .19f, pivotZ}, {.21f, .19f, pivotZ}, .034f, spring, 24);
        Vec3 u{std::cos(angle), 0, std::sin(angle)}, v = cross(u, Y);
        if (v.z < 0) v = -v;
        if (angle > 1.5f) v = {-std::sin(angle), 0, std::cos(angle)};
        // Two channels straddle the mast and carry the cast weights behind it.
        Vec3 o{0, front, pivotZ};
        for (float side : {-.11f, front}) {
            Vec3 p{0, side, pivotZ};
            g.bar(p - u * 1.12f, p + u * .56f, Y, .092f, .012f, pipeSteel);
            g.rod(p - Y * .02f, p + Y * .02f, .052f, spring, 24);
            if (side < 0) g.rod({0, side, pivotZ}, {0, front, pivotZ}, .025f, spring, 20);
            for (int i = 0; i < 4; ++i)
                g.box(p - u * (1.05f - i * .075f), {.034f, .043f, .145f}, black, .006f, Mat4::rotation_y(-angle));
            g.rod(p - u * 1.1f, p - u * .76f, .011f, spring, 10);
        }
        // Tapered arm wrapped in alternating sixteen-inch diagonal sheeting.
        float reach = 5.05f, tip = reach;
        if (env.wind_damage > .6f) tip = 3.1f;
        auto half = [&](float s) { return lerpf(.074f, .043f, s / reach); };
        Vec3 arm = o + Y * .024f;
        constexpr float pitch = .406f;
        float start = .42f;
        float sag = angle < .3f ? .004f : 0;
        auto corner = [&](float s, float k, float depth) {
            float lean = clampf(s + k * half(s), start, tip);
            return arm + u * lean + v * (k * half(lean)) + Y * depth - Z * (sag * lean * lean);
        };
        for (int i = -1; start + i * pitch < tip + .1f; ++i) {
            float a = std::max(start - .1f, start + i * pitch), b = std::min(tip + .1f, start + (i + 1) * pitch);
            if (b <= a) continue;
            Mesh s;
            s.default_part = gate;
            s.default_material = i & 1 ? white : red;
            auto quad = [&](Vec3 p, Vec3 q, Vec3 w, Vec3 z) {
                uint32_t k = s.positions.size();
                s.positions.insert(s.positions.end(), {p, q, w, z});
                s.indices.insert(s.indices.end(), {k, k + 1, k + 2, k, k + 2, k + 3});
            };
            Vec3 f00 = corner(a, -1, .02f), f10 = corner(b, -1, .02f), f01 = corner(a, 1, .02f), f11 = corner(b, 1, .02f);
            Vec3 b00 = corner(a, -1, -.02f), b10 = corner(b, -1, -.02f), b01 = corner(a, 1, -.02f), b11 = corner(b, 1, -.02f);
            quad(f10, f00, f01, f11);
            quad(b00, b10, b11, b01);
            quad(f01, b01, b11, f11);
            quad(f00, f10, b10, b00);
            quad(f10, f11, b11, b10);
            compute_tangents(s);
            ensure_attrs(s);
            append_mesh(g, s);
        }
        if (tip < reach) {
            // Struck arm: the broken length hangs on its wiring at the lane edge.
            Vec3 hang = arm + u * tip;
            g.bar(hang, hang + Vec3{.35f, .06f, -.98f}, Y, .09f, .034f, white);
        }
        auto cord = strand("Arm lamp cable", gate, black);
        std::vector<Vec3> run{o + Z * -.1f - Y * .03f};
        for (int i = 0; i < 3; ++i) {
            float s = i == 2 ? tip - .07f : tip * (.36f + .3f * i);
            Vec3 p = arm + u * s + v * (half(s) + .012f) - Z * (sag * s * s);
            g.box(p, {.045f, .024f, .014f}, black, .003f, Mat4::rotation_y(-angle));
            for (float face : sides) {
                Vec3 c = p + v * .066f + Y * (face * .012f);
                g.rod(c, c + Y * (face * .042f), .056f, black, 28);
                g.rod(c + Y * (face * .042f), c + Y * (face * .055f), .049f, lit && (i == 2 || i == which) ? glow : glass, 28, .03f);
                g.pipe(c + Y * (face * .038f), c + Y * (face * .09f), .053f, .057f, black, 24);
            }
            run.push_back(p + v * .004f);
        }
        wire(cord, .0065f, run);
        auto feed = strand("Mast conduit whip", gate, black);
        wire(feed, .013f, {{-.1f, .06f, .5f}, {-.16f, .12f, .62f}, {-.15f, .17f, .78f}, {-.08f, .18f, .92f}});
        Mat4 place = which ? Mat4::translation({5.45f, -3.95f, 0}) * Mat4::rotation_z(kPi)
                           : Mat4::translation({-5.45f, 3.95f, 0});
        for (auto* c : {&cord, &feed}) {
            for (auto& p : c->vertices) p = {place.transform_point(p.xyz()), p.w};
            out.curves.push_back(std::move(*c));
        }
        store(g);
    }

    void bungalow() {
        Fabrication m("Silver relay bungalow", hut);
        auto local = relayHouse(hut, {alloy, alloy, alloy, black, concrete}, "214");
        append_mesh(m, local, Mat4::translation({-8.1f, -5.35f, .02f}));
        // Pull-box covers mark the buried signal cables.
        for (Vec3 p : {Vec3{-6.55f, -4.6f, .02f}, Vec3{-6.35f, 3.4f, .02f}, Vec3{6.4f, -3.4f, .02f}}) {
            m.box(p, {.36f, .24f, .06f}, concrete, .012f);
            m.box(p + Z * .061f, {.3f, .18f, .006f}, slab, .003f);
        }
        out.meshes.push_back(std::move(m));
    }
};

bool generate(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out = AssetGeometry{};
    out.asset_name = "railroad_grade_crossing_gate";
    out.category = "structure.rail";
    Crossing c(out, seed, params, env);
    Mesh rails;
    rails.name = "Running rails";
    rails.default_part = c.steel;
    uint32_t plates = c.chairs();
    c.plainLine(0, 28, plates, rails);
    out.meshes.push_back(std::move(rails));
    c.placeTies();
    c.ballast([](float x, float y) { return std::abs(y) > Crossing::deck - .1f || std::abs(x) > 5; });
    c.weeds(5200, {-9.5f, -8.4f}, {9.5f, 8.4f}, [&](float x, float y) {
        float a = std::abs(x), b = std::abs(y);
        if (b < Crossing::pavement + .55f) return 0.f;
        if (a < 2.1f) return .06f * env.age;
        return .5f * smoothstep(2.1f, 2.8f, a) + .5f * smoothstep(.5f, .1f, std::abs(b - 5.6f));
    });
    c.turn();
    c.highway();
    c.markings();
    c.surfacePanels();
    c.signal(0);
    c.signal(1);
    c.bungalow();
    CutoutVolume pad;
    pad.half_extents = {17, 4.5f, .3f};
    pad.blend_width = 2;
    pad.target_z = -.02f;
    pad.surface_material = mat_id(B::SierraSoil);
    out.cutouts.push_back(pad);
    pad.half_extents = {5.6f, 16, .3f};
    out.cutouts.push_back(pad);
    c.apron("hut", {-8.1f, -5.2f}, {2.3f, 2}, 9000);
    c.apron("mast", {-5.5f, 3.95f}, {.95f, .95f}, 1500);
    c.apron("mast2", {5.5f, -3.95f}, {.95f, .95f}, 1500);
    pad.center = {-8.1f, -5.35f, 0};
    pad.half_extents = {2, 1.7f, .3f};
    out.cutouts.push_back(pad);
    auto& h = out.terrain_hint;
    h.preferred_target_z = 1.9f;
    h.preferred_camera_dist = 20;
    AABB frame;
    frame.expand({-9.4f, -9.6f, -.05f});
    frame.expand({8.3f, 9.6f, 4.75f});
    c.finishAsset(168000, frame);
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("railroad_grade_crossing_gate", "structure.rail",
                    "Two-lane highway grade crossing with flashing signals, barrier gates and relay bungalow", generate)
