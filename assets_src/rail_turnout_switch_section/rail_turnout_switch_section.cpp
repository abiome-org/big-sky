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

struct Turnout : Permanent {
    static constexpr float toe = -7.3f, throwing = .121f;
    static constexpr float halfHead = .0373f, flangeway = .047f;
    static constexpr float offset = 2 * halfHead + flangeway; // Centre to centre across a flangeway
    float radius, kink, slope;  // Lead curve, end of the curve and frog angle
    float noseY, heelY, throatY;
    bool diverging;
    Vec3 stand;
    PartId points, frog, rods, lever, target;
    Mat manganese, slide, red, white, black, brass, ruby, emerald;

    // Offset of the branch from the main line.
    float lead(float y) const {
        float d = y - toe;
        if (d <= 0) return 0;
        return y < kink ? d * d / (2 * radius) : (kink - toe) * (kink - toe) / (2 * radius) + slope * (y - kink);
    }

    Turnout(AssetGeometry& asset, Seed root, const AssetParams& params, EnvState state)
        : Permanent(asset, root, params, state, .42f) {
        yMin = -9;
        yMax = 9;
        diverging = params.get_string("route", "diverging") != "main";
        kink = 6.05f;
        radius = (kink - toe) * (kink - toe) / (2 * 2 * railSeat);
        slope = (kink - toe) / radius;
        throatY = toe + std::sqrt(2 * radius * (2 * railSeat - offset));
        noseY = toe + std::sqrt(2 * radius * (1.435f + .011f));
        heelY = toe + 4.45f;
        stand = {-2.62f, toe, tieTop};
        rail = [this](float x, float y) {
            float c = lead(y);
            float d = std::min(std::abs(std::abs(x) - railSeat), std::abs(x - c - railSeat));
            return std::min(d, std::abs(x - c + railSeat));
        };
        crest = [this](float y) {
            float head = smoothstep(1.25f, .55f, std::abs(y - toe));
            return Vec2{-1.64f - 1.62f * head, 1.64f + lead(y)};
        };
        // The crib around the operating rod is kept open.
        dig = [this](float x, float y) {
            if (x < -2.45f || x > .8f) return 0.f;
            return .1f * smoothstep(.2f, .12f, std::abs(y - rodCrib(0)));
        };
        points = out.register_part("Switch points", "rail.switch_point");
        frog = out.register_part("Manganese frog and guard rails", "rail.frog");
        rods = out.register_part("Switch rods", "rail.switch_rod");
        lever = out.register_part("Switch stand", "rail.switch_stand");
        target = out.register_part("Target and lantern", "rail.switch_target");
        manganese = finish("switch_manganese_casting", B::RustedSteel, {.082f, .066f, .055f}, .12f, .6f, .35f, 0, true);
        slide = finish("switch_greased_plate", B::RustedSteel, {.03f, .024f, .019f}, .045f, .34f, .3f, .35f);
        float fade = .35f * env.weathering;
        red = finish("switch_target_red", B::DefaultNeutral, lerp({.46f, .022f, .016f}, {.34f, .075f, .055f}, fade), .5f,
                     .42f, 0, .22f);
        white = finish("switch_target_white", B::DefaultNeutral, lerp({.7f, .69f, .65f}, {.5f, .47f, .41f}, fade), .66f,
                       .46f, 0, .15f);
        black = finish("switch_stand_black", B::DefaultNeutral, lerp({.022f, .022f, .023f}, {.06f, .046f, .036f}, fade),
                       .04f, .5f, 0, .18f);
        brass = finish("switch_lamp_brass", B::DefaultNeutral, {.3f, .19f, .07f}, .36f, .4f, .8f);
        ruby = finish("switch_lens_red", B::DefaultNeutral, {.38f, .008f, .007f}, .5f, .07f, 0, .9f);
        emerald = finish("switch_lens_green", B::DefaultNeutral, {.01f, .23f, .12f}, .2f, .07f, 0, .9f);
    }

    using Curve = std::function<float(float)>;

    std::vector<Station> route(const Curve& x, float y0, float y1, int n = 80, const Curve& lo = {},
                               const Curve& hi = {}, const Curve& top = {}, float drop = 0) const {
        std::vector<Station> path;
        for (int i = 0; i <= n; ++i) {
            float y = lerpf(y0, y1, float(i) / n);
            float dx = (x(y + .004f) - x(y - .004f)) / .008f;
            Station s{{x(y), y, tieTop + plateRise - .004f - drop}, normalize(Vec3{1, -dx, 0})};
            if (lo) s.lo = lo(y);
            if (hi) s.hi = hi(y);
            if (top) s.top = top(y);
            path.push_back(s);
        }
        return path;
    }

    float opening(float y) const {
        // Points hinge at the heel block and bow slightly under the rod.
        float t = saturate((heelY - y) / (heelY - toe));
        return throwing * t * t * (1.35f - .35f * t);
    }
    float branchPoint(float y) const { return -railSeat + lead(y) + (diverging ? 0 : opening(y)); }
    float mainPoint(float y) const { return railSeat - (diverging ? opening(y) : 0); }

    void railwork() {
        Mesh stock;
        stock.name = "Stock and closure rails";
        stock.default_part = steel;
        sweep(stock, section, route([](float) { return -railSeat; }, yMin, yMax));
        sweep(stock, section, route([this](float y) { return railSeat + lead(y); }, yMin, yMax, 120));
        out.meshes.push_back(std::move(stock));

        // The planed blade tapers into the stock rail and sits low at its tip.
        auto top = [](float y) {
            float s = saturate((y - toe) / 2.1f);
            return .1862f - .017f * (1 - s) * (1 - s);
        };
        Mesh blades;
        blades.name = "Tapered points and closure rails";
        blades.default_part = points;
        auto taper = [this](float y) { return std::max(-.0325f, lead(y) - .0388f); };
        sweep(blades, section, route([this](float y) { return mainPoint(y); }, toe, heelY - .004f, 90, {}, taper, top));
        sweep(blades, section, route([this](float y) { return branchPoint(y); }, toe, heelY - .004f, 90,
                                     [taper](float y) { return -taper(y); }, {}, top));

        // Closure rails run on through the throat and flare away as wing rails.
        float end = throatY + 1.55f;
        auto flare = [end](float y) { return .055f * smoothstep(end - .38f, end, y); };
        auto left = [this, flare](float y) {
            return std::min(-railSeat + lead(y), railSeat - offset) - flare(y);
        };
        auto right = [this, flare](float y) {
            return std::max(railSeat, -railSeat + lead(y) + offset) + flare(y);
        };
        sweep(blades, section, route(left, heelY + .004f, end, 130));
        sweep(blades, section, route(right, heelY + .004f, end, 130));
        out.meshes.push_back(std::move(blades));

        // The nose is the pair of departing rails planed along their bisector.
        Mesh vee;
        vee.name = "Frog nose, filler casting and guards";
        vee.default_part = frog;
        auto middle = [this](float y) { return .5f * lead(y); };
        auto nose = [this](float y) { return .1862f - .0045f * smoothstep(noseY + .3f, noseY, y); };
        sweep(vee, section, route([](float) { return railSeat; }, noseY, yMax, 90, {},
                                  [=](float y) { return middle(y) - railSeat; }, nose));
        sweep(vee, section, route([this](float y) { return -railSeat + lead(y); }, noseY, yMax, 90,
                                  [=, this](float y) { return middle(y) + railSeat - lead(y); }, {}, nose));
        Mesh fill;
        fill.default_part = frog;
        fill.default_material = manganese;
        constexpr int steps = 28;
        for (int i = 0; i <= steps; ++i) {
            float y = lerpf(throatY - .42f, end - .28f, float(i) / steps);
            float z = tieTop + plateRise + .134f;
            float a = left(y), b = right(y);
            fill.positions.insert(fill.positions.end(), {{a, y, z}, {b, y, z}, {a, y, z - .13f}, {b, y, z - .13f}});
            if (i == steps) continue;
            uint32_t k = 4 * i;
            fill.indices.insert(fill.indices.end(), {k, k + 1, k + 5, k, k + 5, k + 4});
        }
        uint32_t last = 4 * steps;
        fill.indices.insert(fill.indices.end(), {0, 2, 3, 0, 3, 1, last, last + 1, last + 3, last, last + 3, last + 2});
        compute_tangents(fill);
        append_mesh(vee, fill);
        Section guard = section;
        for (auto& q : guard.half) q.y += .012f * smoothstep(.1f, .18f, q.y);
        guard.mats.back() = headSide;
        float g0 = noseY - 1.15f, g1 = noseY + 1.35f;
        auto pinch = [=](float y) {
            return .062f * (smoothstep(g0 + .45f, g0, y) + smoothstep(g1 - .45f, g1, y));
        };
        sweep(vee, guard, route([=](float y) { return -railSeat + offset + pinch(y); }, g0, g1, 40));
        sweep(vee, guard, route([=, this](float y) { return railSeat + lead(y) - offset - pinch(y); }, g0, g1, 40));
        out.meshes.push_back(std::move(vee));
    }

    // Bolted splice bars, two per joint.
    void joint(Fabrication& m, const Curve& x, float y) {
        float dx = (x(y + .01f) - x(y - .01f)) / .02f;
        Vec3 d = normalize(Vec3{dx, 1, 0}), n = cross(d, Z);
        Vec3 o{x(y), y, tieTop + plateRise};
        for (float s : sides) {
            m.bar(o + n * (s * .02f) + Z * .083f - d * .43f, o + n * (s * .02f) + Z * .083f + d * .43f, n, .098f, .021f,
                  oxide);
            m.bar(o + n * (s * .034f) + Z * .032f - d * .43f, o + n * (s * .034f) + Z * .032f + d * .43f, Z, .034f,
                  .013f, oxide);
            for (int i = 0; i < 6; ++i)
                m.hexBolt(o + n * (s * .031f) + d * ((i - 2.5f) * .143f) + Z * .083f, n * s, .0165f, spring);
        }
    }

    void sleepers(uint32_t plates) {
        Fabrication base("Slide, frog and guard plates", fixing);
        auto plate = [&](float x0, float x1, float y, Mat mat) {
            base.box({.5f * (x0 + x1), y, tieTop + .006f}, {.5f * (x1 - x0), .098f, .009f}, mat, .003f);
            for (float s : sides)
                for (float t : sides) {
                    Rng r(seed.child("lag", uint64_t((y + 20) * 100) * 4 + (s > 0) * 2 + (t > 0)));
                    float spin = r.uniform() * kTwoPi;
                    float x = s < 0 ? x0 + .035f : x1 - .035f;
                    base.box({x, y + t * .062f, tieTop + .023f}, {.0145f, .0145f, .01f}, spring, .003f,
                             Mat4::rotation_z(spin));
                }
        };
        int count = 34;
        float pitch = (yMax - yMin) / count;
        for (int i = 0; i < count; ++i) {
            Rng r(seed.child("lay", i));
            float slip = r.range(-.01f, .01f);
            float y = yMin + (i + .5f) * pitch + slip, c = lead(y);
            bool head = std::abs(y - toe) < .56f;
            // Switch timber is supplied in six-inch steps.
            float rightEnd = 1.3f + .1524f * std::ceil(c / .1524f - .2f), leftEnd = head ? -3.05f : -1.3f;
            ties.push_back({.5f * (leftEnd + rightEnd) + r.range(-.02f, .02f), y, .5f * (rightEnd - leftEnd)});
            uint64_t key = 8 * i;
            bool guard = std::abs(y - noseY - .1f) < 1.32f;
            if (y < toe - .15f) {
                for (float s : sides) seatRail(plates, key + (s > 0), {s * railSeat, y, tieTop}, s > 0 ? 0 : kPi);
            } else if (c < .42f) {
                float w = std::max(c, .06f);
                plate(-railSeat - .17f, -railSeat + w + .2f, y, slide);
                plate(railSeat + c - w - .2f, railSeat + c + .17f, y, slide);
                for (float s : sides) {
                    // Rail braces take the side thrust of the closed point.
                    float x = s < 0 ? -railSeat - .092f : railSeat + c + .092f;
                    base.box({x, y, tieTop + .072f}, {.012f, .058f, .055f}, oxide, .004f, Mat4::rotation_y(-s * .55f));
                    base.box({x + s * .032f, y, tieTop + .024f}, {.05f, .066f, .009f}, oxide, .004f);
                    base.hexBolt({x + s * .05f, y, tieTop + .032f}, Z, .014f, spring);
                }
            } else {
                float bend = guard ? .12f : 0;
                if (guard) {
                    plate(-railSeat - .17f, -railSeat + bend + .17f, y, oxide);
                    plate(railSeat + c - bend - .17f, railSeat + c + .17f, y, oxide);
                } else {
                    seatRail(plates, key, {-railSeat, y, tieTop}, kPi);
                    seatRail(plates, key + 1, {railSeat + c, y, tieTop}, -std::atan(slope * saturate((y - toe) / (kink - toe))));
                }
                float a = -railSeat + c, b = railSeat;
                if (std::abs(a - b) < .43f) {
                    plate(std::min(a, b) - .19f, std::max(a, b) + .19f, y, oxide);
                } else {
                    seatRail(plates, key + 2, {a, y, tieTop}, kPi - std::atan(slope * saturate((y - toe) / (kink - toe))));
                    seatRail(plates, key + 3, {b, y, tieTop}, 0);
                }
            }
        }
        joint(base, [this](float y) { return -railSeat + lead(y); }, heelY);
        joint(base, [](float) { return railSeat; }, heelY);
        joint(base, [this](float y) { return railSeat + lead(y); }, 2.2f);
        joint(base, [](float) { return -railSeat; }, 2.2f);
        // Frog bolts pass through wing, filler and nose.
        for (int i = 0; i < 6; ++i) {
            float y = throatY - .25f + i * .27f;
            for (float s : sides) {
                float x = s < 0 ? std::min(-railSeat + lead(y), railSeat - offset)
                                : std::max(railSeat, -railSeat + lead(y) + offset);
                base.hexBolt({x + s * .009f, y, tieTop + plateRise + .084f}, X * s, .017f, spring);
            }
        }
        out.meshes.push_back(std::move(base));
    }

    float rodCrib(int i) const {
        float pitch = (yMax - yMin) / 34;
        return yMin + pitch * (std::round((toe + .12f - yMin) / pitch) + 2 * i);
    }

    void linkage() {
        Fabrication m("Switch rods and clips", rods);
        float z = tieTop + .008f;
        for (int i = 0; i < 3; ++i) {
            // Rods live in the cribs between switch ties.
            float y = rodCrib(i);
            float a = branchPoint(y), b = mainPoint(y);
            m.bar({a - .02f, y, z}, {b + .02f, y, z}, Y, .062f, .019f, oxide);
            for (float x : {a + .055f, b - .055f}) {
                float s = x < 0 ? 1 : -1;
                m.box({x, y, z + .052f}, {.011f, .055f, .034f}, spring, .003f);
                m.box({x + s * .04f, y, z + .023f}, {.045f, .045f, .008f}, spring, .003f);
                for (float t : sides) m.hexBolt({x + s * .011f, y + t * .034f, z + .062f}, X * s, .012f, spring);
                m.hexBolt({x + s * .05f, y, z + .031f}, Z, .014f, spring);
            }
            if (i) continue;
            // The operating rod passes under the stock rail to the spindle crank.
            Vec3 crank = stand + Vec3{.02f, y - toe, 0};
            m.bar({a + .3f, y + .03f, z - .012f}, {crank.x, y + .03f, z - .012f}, Y, .05f, .022f, oxide);
            m.rod({-1.45f, y + .03f, z - .012f}, {-1.8f, y + .03f, z - .012f}, .027f, spring, 8);
            m.rod({crank.x, y + .03f, z - .05f}, {crank.x, y + .03f, z + .055f}, .02f, spring);
            m.bar({crank.x, y + .03f, z + .03f}, {stand.x, toe, z + .03f}, Z, .06f, .02f, black);
        }
        out.meshes.push_back(std::move(m));
    }

    void switchStand() {
        Fabrication m("Low banner switch stand", lever);
        Vec3 o = stand;
        m.box(o + Z * .012f, {.2f, .37f, .012f}, black, .004f);
        for (float s : sides)
            for (float t : sides) m.hexBolt(o + Vec3{s * .16f, t * .29f, .024f}, Z, .016f, spring);
        // Ribbed bell casting with a notched locking table.
        m.rod(o + Z * .02f, o + Z * .19f, .125f, black, 32, .066f);
        for (int i = 0; i < 6; ++i) {
            Vec3 d = radial(i * kPi / 3 + .26f);
            m.bar(o + d * .1f + Z * .022f, o + d * .055f + Z * .24f, cross(Z, d), .085f, .014f, black);
        }
        m.rod(o + Z * .19f, o + Z * .3f, .058f, black, 28);
        m.rod(o + Z * .3f, o + Z * .322f, .172f, black, 40);
        for (int i = 0; i < 4; ++i) {
            Vec3 d = radial(i * kHalfPi);
            m.box(o + d * .165f + Z * .331f, {.024f, .024f, .016f}, black, .004f, Mat4::rotation_z(i * kHalfPi));
        }
        m.rod(o + Z * .322f, o + Z * .4f, .046f, black, 24);
        // Weighted hand lever folded into its latch, hasp and padlock.
        Vec3 d = normalize(Vec3{.12f, diverging ? 1.f : -1.f, 0}), pivot = o + Z * .368f;
        m.rod(pivot - cross(Z, d) * .055f, pivot + cross(Z, d) * .055f, .02f, spring);
        m.bar(pivot, pivot + d * .29f - Z * .055f, cross(Z, d), .046f, .02f, black);
        m.rod(pivot + d * .27f - Z * .05f, pivot + d * .68f - Z * .16f, .0165f, black, 16, .014f);
        m.rod(pivot + d * .67f - Z * .157f, pivot + d * .79f - Z * .19f, .031f, black, 20, .026f);
        Vec3 lock = o + d * .19f + Z * .25f;
        m.box(lock, {.013f, .024f, .021f}, brass, .004f);
        m.rod(lock + Z * .018f - Y * .013f, lock + Z * .05f - Y * .013f, .0042f, spring, 10);
        m.rod(lock + Z * .018f + Y * .013f, lock + Z * .05f + Y * .013f, .0042f, spring, 10);
        out.meshes.push_back(std::move(m));

        Fabrication t("Spindle, vanes and lantern", target);
        Rng r(seed.child("lean"));
        float tilt = (.004f + .05f * env.wind_damage) * r.range(.6f, 1.4f), yaw = r.range(-.05f, .05f);
        Mat4 frame = Mat4::translation(o + Z * .4f) * Mat4::rotation_y(tilt) *
                     Mat4::rotation_z(yaw + (diverging ? 0 : kHalfPi));
        Fabrication v("Vane assembly", target);
        v.rod({}, Z * 1.56f, .0175f, black, 20);
        v.rod(Z * .02f, Z * .07f, .032f, black, 20);
        // Red disc shows along the track for the branch, white diamond for the main.
        Vec3 c = Z * 1.12f;
        v.rod(c - Y * .003f, c + Y * .003f, .255f, white, 64);
        v.rod(c - Y * .0045f, c + Y * .0045f, .218f, red, 64);
        for (float s : sides) {
            v.box(c + Y * (s * .012f), {.021f, .008f, .27f}, black, .003f);
            for (float k : {-.19f, .19f}) v.hexBolt(c + Vec3{0, s * .019f, k}, Y * s, .008f, spring);
        }
        Vec3 w = Z * .62f;
        v.box(w, {.0028f, .165f, .165f}, white, .001f, Mat4::rotation_x(kPi / 4));
        v.box(w, {.0042f, .042f, .042f}, red, .001f, Mat4::rotation_x(kPi / 4));
        for (float s : sides) v.box(w + X * (s * .012f), {.008f, .02f, .2f}, black, .003f);
        // Four-way oil lamp converted to reflectors.
        Vec3 l = Z * 1.56f;
        v.rod(l, l + Z * .022f, .078f, black, 28);
        v.rod(l + Z * .022f, l + Z * .19f, .068f, black, 32);
        v.rod(l + Z * .19f, l + Z * .225f, .086f, black, 32, .052f);
        v.rod(l + Z * .225f, l + Z * .262f, .04f, black, 24);
        v.rod(l + Z * .262f, l + Z * .286f, .056f, black, 24, .012f);
        for (int i = 0; i < 4; ++i) {
            Vec3 q = radial(i * kHalfPi), at = l + Z * .108f;
            v.pipe(at + q * .058f, at + q * .1f, .047f, .056f, black, 28);
            v.rod(at + q * .066f, at + q * .079f, .046f, i % 2 ? ruby : emerald, 28);
            v.rod(at + q * .079f, at + q * .089f, .046f, i % 2 ? ruby : emerald, 28, .022f);
        }
        append_mesh(t, v, frame);
        out.meshes.push_back(std::move(t));
    }
};

bool generate(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out = AssetGeometry{};
    out.asset_name = "rail_turnout_switch_section";
    out.category = "structure.rail";
    Turnout t(out, seed, params, env);
    t.railwork();
    t.sleepers(t.chairs());
    t.placeTies();
    t.linkage();
    t.switchStand();
    t.ballast([](float, float) { return true; });
    t.weeds(2700, {-5, t.yMin - .6f}, {6.4f, t.yMax + .6f}, [&](float x, float y) {
        Vec2 c = t.crest(clampf(y, t.yMin, t.yMax));
        float d = std::max(c.x - x, x - c.y);
        return d < -.1f ? .05f * env.age : .1f + .95f * smoothstep(.3f, .9f, d) * smoothstep(2.3f, 1.5f, d);
    });
    t.formation(3.6f, 18, .8f);
    auto& h = out.terrain_hint;
    h.preferred_target_z = .6f;
    h.preferred_camera_dist = 16;
    AABB frame;
    frame.expand({-3.25f, t.yMin - .25f, -.05f});
    frame.expand({4.4f, t.yMax + .25f, 2.25f});
    t.finishAsset(152000, frame);
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("rail_turnout_switch_section", "structure.rail",
                    "Railroad turnout with switch points, manganese frog, guard rails and hand-thrown stand", generate)
