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

constexpr Vec3 X{1, 0, 0}, Y{0, 1, 0}, Z{0, 0, 1};
constexpr float sides[] = {-1, 1};

Vec3 radial(float a) { return {std::cos(a), std::sin(a), 0}; }

// Local +Z runs along the axis.
Mat4 along(Vec3 p, Vec3 axis) {
    auto f = Basis::from_normal(axis);
    return Mat4::from_basis(f.tangent, f.bitangent, f.normal, p);
}

struct Shop : Mesh {
    Shop(const char* label, PartId part) {
        name = label;
        default_part = part;
    }

    void box(Vec3 p, Vec3 half, Mat mat, float bevel = .004f, const Mat4& turn = {}) {
        geom_ops::append_mesh(*this, geom_ops::make_beveled_box(half, bevel, mat, default_part),
                              Mat4::translation(p) * turn);
    }

    void rod(Vec3 a, Vec3 b, float r, Mat mat, int n = 16, float end = -1) {
        geom_ops::append_mesh(
            *this, geom_ops::make_cylinder(r, end < 0 ? r : end, length(b - a), n, 1, mat, default_part),
            along(a, b - a));
    }

    // Flat bar whose thin direction follows `face`.
    void bar(Vec3 a, Vec3 b, Vec3 face, float width, float thick, Mat mat, float bevel = .0015f) {
        Vec3 d = normalize(b - a), w = normalize(cross(face, d));
        box((a + b) * .5f, {width * .5f, thick * .5f, length(b - a) * .5f}, mat, bevel,
            Mat4::from_basis(w, cross(d, w), d, {}));
    }
    // Box with enough interior vertices to carry baked occlusion and run-off.
    void plate(Vec3 p, Vec3 half, Mat mat, float step = .16f) {
        Mesh m;
        m.default_material = mat;
        m.default_part = default_part;
        const Vec3 axes[] = {X, Y, Z};
        for (int i = 0; i < 3; ++i)
            for (float s : sides) {
                int j = (i + 1) % 3, k = (i + 2) % 3;
                Vec3 u = axes[j] * half[j], v = axes[k] * (half[k] * s);
                int nu = std::max(1, int(std::ceil(2 * half[j] / step)));
                int nv = std::max(1, int(std::ceil(2 * half[k] / step)));
                uint32_t base = m.positions.size();
                for (int b = 0; b <= nv; ++b)
                    for (int a = 0; a <= nu; ++a) {
                        m.positions.push_back(p + axes[i] * (s * half[i]) + u * (2.f * a / nu - 1) +
                                              v * (2.f * b / nv - 1));
                        m.normals.push_back(axes[i] * s);
                        if (a == nu || b == nv)
                            continue;
                        uint32_t q = base + b * (nu + 1) + a, r = q + nu + 1;
                        m.indices.insert(m.indices.end(), {q, q + 1, r + 1, q, r + 1, r});
                    }
            }
        geom_ops::compute_tangents(m);
        geom_ops::append_mesh(*this, m);
    }
    // Meridian drawn upwards, so its right-hand side faces out. Corners sharper
    // than 45 degrees keep separate normals and the rest are blended.
    void lathe(const Mat4& at, const std::vector<Vec2>& p, Mat mat, int n = 32) {
        Mesh m;
        m.default_material = mat;
        m.default_part = default_part;
        auto facing = [&](size_t j) {
            Vec2 d = p[j + 1] - p[j];
            return normalize(Vec3{d.y, -d.x, 0});
        };
        auto ring = [&](Vec2 q, Vec3 dir) {
            uint32_t base = m.positions.size();
            for (int i = 0; i <= n; ++i) {
                Vec3 e = radial(kTwoPi * (i % n) / n);
                m.positions.push_back(e * q.x + Z * q.y);
                m.normals.push_back(e * dir.x + Z * dir.y);
            }
            return base;
        };
        uint32_t upper = 0;
        for (size_t j = 0; j + 1 < p.size(); ++j) {
            Vec3 f = facing(j);
            uint32_t lower = j && dot(facing(j - 1), f) > .7f ? upper : ring(p[j], f);
            bool blend = j + 2 < p.size() && dot(f, facing(j + 1)) > .7f;
            upper = ring(p[j + 1], blend ? normalize(f + facing(j + 1)) : f);
            for (int i = 0; i < n; ++i) {
                uint32_t a = lower + i, d = upper + i;
                if (p[j].x > 0)
                    m.indices.insert(m.indices.end(), {a, a + 1, d + 1});
                if (p[j + 1].x > 0)
                    m.indices.insert(m.indices.end(), {a, d + 1, d});
            }
        }
        geom_ops::compute_tangents(m);
        geom_ops::append_mesh(*this, m, at);
    }
    // Round tube through the given corners, each eased with a bend. It can taper.
    void pipe(const std::vector<Vec3>& q, float r, Mat mat, float bend = .1f, int n = 14, float end = -1) {
        std::vector<Vec3> path{q.front()};
        for (size_t i = 1; i + 1 < q.size(); ++i) {
            Vec3 in = q[i - 1] - q[i], next = q[i + 1] - q[i];
            Vec3 a = q[i] + normalize(in) * std::min(bend, .48f * length(in));
            Vec3 b = q[i] + normalize(next) * std::min(bend, .48f * length(next));
            for (int k = 0; k <= 6; ++k) {
                float t = k / 6.f;
                path.push_back(lerp(lerp(a, q[i], t), lerp(q[i], b, t), t));
            }
        }
        path.push_back(q.back());
        Mesh m;
        m.default_material = mat;
        m.default_part = default_part;
        Vec3 side = Basis::from_normal(path[1] - path[0]).tangent;
        for (size_t j = 0; j < path.size(); ++j) {
            Vec3 d = normalize(path[std::min(j + 1, path.size() - 1)] - path[j ? j - 1 : 0]);
            side = normalize(side - d * dot(side, d));
            Vec3 up = cross(d, side);
            float width = end < 0 ? r : lerpf(r, end, float(j) / (path.size() - 1));
            for (int i = 0; i <= n; ++i) {
                Vec3 e = radial(kTwoPi * (i % n) / n);
                Vec3 out = side * e.x + up * e.y;
                m.positions.push_back(path[j] + out * width);
                m.normals.push_back(out);
                if (i == n || j + 1 == path.size())
                    continue;
                uint32_t a = j * (n + 1) + i, b = a + n + 1;
                m.indices.insert(m.indices.end(), {a, a + 1, b + 1, a, b + 1, b});
            }
        }
        geom_ops::compute_tangents(m);
        geom_ops::append_mesh(*this, m);
        for (bool last : {false, true}) {
            Vec3 p = last ? path.back() : path.front(), d = p - (last ? path[path.size() - 2] : path[1]);
            rod(p - normalize(d) * .001f, p, last && end > 0 ? end : r, mat, n);
        }
    }
    // Extruded outline. Every edge must be visible from `core`.
    void prism(const Mat4& at, const std::vector<Vec2>& outline, Vec2 core, float depth, Mat mat) {
        Mesh m;
        m.default_material = mat;
        m.default_part = default_part;
        auto lift = [](Vec2 p, float z) { return Vec3{p.x, p.y, z}; };
        for (size_t i = 0; i < outline.size(); ++i) {
            Vec2 a = outline[i], b = outline[(i + 1) % outline.size()];
            uint32_t k = m.positions.size();
            m.positions.insert(m.positions.end(),
                               {lift(a, 0), lift(b, 0), lift(b, depth), lift(a, depth), lift(core, 0),
                                lift(b, 0), lift(a, 0), lift(core, depth), lift(a, depth), lift(b, depth)});
            for (uint32_t j : {0, 1, 2, 0, 2, 3, 4, 5, 6, 7, 8, 9})
                m.indices.push_back(k + j);
        }
        geom_ops::compute_tangents(m);
        geom_ops::append_mesh(*this, m, at);
    }
    // Rolled equal angle with its heel on ab and legs along u and v.
    void angle(Vec3 a, Vec3 b, float w, float t, Vec3 u, Vec3 v, Mat mat) {
        Vec3 d = normalize(b - a);
        u = normalize(u - d * dot(u, d));
        Vec3 side = cross(d, u);
        bool flip = dot(side, v) < 0;
        v = flip ? -side : side;
        if (flip)
            std::swap(u, v);
        prism(Mat4::from_basis(u, v, d, a),
              {{0, 0}, {w, 0}, {w, t}, {1.5f * t, t}, {t, 1.5f * t}, {t, w}, {0, w}}, {.6f * t, .6f * t},
              length(b - a), mat);
    }
    // Wide-flange section, web in the plane of `up`.
    void beam(Vec3 a, Vec3 b, Vec3 up, float depth, float width, Mat mat, float flange = .012f,
              float web = .008f) {
        Vec3 d = normalize(b - a), side = normalize(cross(d, up));
        up = cross(side, d);
        auto turn = Mat4::from_basis(side, up, d, {});
        Vec3 mid = (a + b) * .5f;
        float half = length(b - a) * .5f;
        box(mid, {web * .5f, depth * .5f - flange, half}, mat, .001f, turn);
        for (float s : sides)
            box(mid + up * (s * (depth - flange) * .5f), {width * .5f, flange * .5f, half}, mat, .002f, turn);
    }
};

// Porcelain or silicone weather sheds, drooped at the rim, alternating in reach.
std::vector<Vec2> sheds(float base, float height, float core, float rim, float pitch, float small = .84f,
                        float taper = 1) {
    std::vector<Vec2> p{{core, base}};
    int count = int(height / pitch);
    pitch = height / count;
    for (int k = 0; k < count; ++k) {
        float z = base + k * pitch, gain = lerpf(1, taper, (k + .5f) / count);
        float c = core * gain, r = (k % 2 ? small : 1) * rim * gain, w = r - c;
        p.insert(p.end(), {{c, z + .22f * pitch},
                           {c + .22f * w, z + .36f * pitch},
                           {r - .05f * w, z + .20f * pitch},
                           {r, z + .27f * pitch},
                           {r - .05f * w, z + .36f * pitch},
                           {c + .25f * w, z + .58f * pitch},
                           {c, z + .74f * pitch}});
    }
    p.push_back({core * taper, base + height});
    return p;
}

CurveSet wire(const char* name, Mat mat, PartId part) {
    CurveSet c;
    c.name = name;
    c.type = CurveSet::CurveType::RoundBSpline;
    c.material = mat;
    c.part = part;
    return c;
}

struct Site {
    AssetGeometry& out;
    Seed seed;
    EnvState env;
    Vec3 offset;

    Site(AssetGeometry& asset, Seed root, const EnvState& state)
        : out(asset), seed(root), env(state), offset(Rng(root.child("noise")).unit_sphere() * 41) {}

    Mat finish(const char* name, B base, Vec3 rgb, float nir, float rough, float metal = 0, float coat = 0) {
        auto m = out.custom_materials.get(mat_id(base));
        m.name = name;
        m.reflectance = Spectrum12::from_rgb_and_nir(rgb, nir);
        m.roughness = rough;
        m.metallic = metal;
        m.coat_weight = coat;
        m.coat_roughness = .6f * rough;
        return out.custom_materials.register_material(m);
    }

    // Sheet steel relief at hand scale gives enamel its faint mottling and run-off.
    Mat paint(const char* name, Vec3 rgb, float nir, float rough, float coat = .1f) {
        auto m = out.custom_materials.get(mat_id(B::GalvanizedSteel));
        m.name = name;
        m.reflectance = Spectrum12::from_rgb_and_nir(rgb, nir);
        m.roughness = rough;
        m.roughness_variation = .07f;
        m.metallic = 0;
        m.coat_weight = coat;
        m.coat_roughness = .55f * rough;
        m.bump_scale = 1.7f;
        m.bump_strength = .012f;
        m.moisture_darkening = .1f;
        m.weathering_tint = rgb * .38f + Vec3{.034f, .026f, .017f};
        m.thermal_emissivity = .92f;
        return out.custom_materials.register_material(m);
    }

    Mat zinc(const char* name, float tone, float rough, float metal) {
        auto m = out.custom_materials.get(mat_id(B::GalvanizedSteel));
        m.name = name;
        m.reflectance = Spectrum12::from_rgb_and_nir(Vec3{.93f, .98f, 1.03f} * tone, tone * .92f);
        m.roughness = rough;
        m.metallic = metal;
        m.bump_scale = 21;
        m.bump_strength = .04f;
        m.weathering_tint = Vec3{.52f, .5f, .45f} * tone;
        return out.custom_materials.register_material(m);
    }

    uint32_t prototype(Prototype p) {
        uint32_t id = out.instances.size();
        uint32_t index = out.add_prototype(std::move(p));
        out.instances.emplace_back().prototype_index = index;
        return id;
    }

    uint32_t prototype(Shop m) {
        Prototype p;
        p.name = m.name;
        p.meshes.push_back(std::move(m));
        return prototype(std::move(p));
    }

    // Bake occlusion, then let rain mark the vertical faces.
    void weather() {
        AttrBakeOptions bake;
        bake.ao_samples = 40;
        bake.ao_radius = 1.1f;
        geom_ops::populate_surface_attrs(out, bake);
        auto age = [&](Mesh& m, bool local) {
            for (size_t i = 0; i < m.positions.size(); ++i) {
                Vec3 p = m.positions[i] + offset;
                auto& a = m.attrs[i];
                if (local)
                    a.height_above_ground = 3;
                float upright = 1 - smoothstep(.25f, .8f, std::abs(m.normals[i].z));
                float patch = value_noise(p * Vec3{5, 5, .7f});
                a.drip_factor =
                    std::max(a.drip_factor, env.weathering * upright * smoothstep(.35f, .8f, patch));
                a.wear = std::max(a.wear, env.weathering * (.12f + .3f * env.age * value_noise(p * 2.3f)));
                a.wear = std::max(a.wear, env.burn_severity * smoothstep(3.5f, .2f, a.height_above_ground));
                a.moisture =
                    std::max(a.moisture, .3f * env.moisture * smoothstep(.5f, .02f, a.height_above_ground));
            }
        };
        for (auto& m : out.meshes)
            age(m, false);
        for (auto& p : out.prototypes)
            for (auto& m : p.meshes)
                age(m, true);
    }

    // Release the growth slack left by incremental assembly.
    void compact() {
        auto fit = [](Mesh& m) {
            auto each = [](auto&... v) { (v.shrink_to_fit(), ...); };
            each(m.positions, m.normals, m.tangents, m.uvs, m.attrs, m.indices, m.face_materials, m.face_parts,
                 m.vertex_albedo);
        };
        for (auto& m : out.meshes)
            fit(m);
        for (auto& p : out.prototypes)
            for (auto& m : p.meshes)
                fit(m);
        for (auto& g : out.instances) {
            g.transforms.shrink_to_fit();
            g.states.shrink_to_fit();
        }
    }

    // Cast concrete with cement tone, tide marks and an optional stain field.
    template <class Stain> void cast(Shop m, Vec3 grime, Stain stain) {
        for (Vec3 p : m.positions) {
            float mottle = fbm(p * 1.7f + offset, 4), pore = gradient_noise(p * 19 + offset);
            float damp = smoothstep(.16f, -.02f, p.z + .09f * mottle);
            Vec3 rgb = Vec3{.262f, .249f, .222f} * (1 + .42f * mottle + .12f * pore - .38f * damp);
            float soil = saturate(stain(p)) * saturate(.75f + mottle);
            rgb = lerp(rgb, grime, soil);
            m.vertex_albedo.emplace_back(rgb, luminance(rgb) * 1.16f);
        }
        out.meshes.push_back(std::move(m));
    }

    uint32_t hexbolt(Mat plated, PartId part) {
        Shop m("Hex bolt and washer", part);
        m.rod({}, Z * .003f, .0185f, plated, 14);
        m.rod(Z * .003f, Z * .013f, .0145f, plated, 6);
        m.rod(Z * .013f, Z * .022f, .008f, plated, 8);
        return prototype(std::move(m));
    }

    void fix(uint32_t bolt, Vec3 p, Vec3 n, float size = 1) {
        InstanceState st;
        float a = value_noise(p * 37 + offset);
        st.tint_scale = lerp(Vec3(1), {.55f, .34f, .2f}, env.weathering * smoothstep(.55f, .95f, a));
        out.instances[bolt].add(along(p, n) * Mat4::rotation_z(a * kTwoPi) * Mat4::scale(size), st);
    }

    // Loose crushed stone, fused into a tile that is placed with random quarter turns.
    uint32_t stones(const char* name, int id, int count, float tile, float lo, float hi, Vec3 tone, Mat mat,
                    PartId part) {
        std::vector<Mesh> rocks;
        RockOptions o;
        o.material = mat;
        o.part = part;
        o.subdivisions = 1;
        o.fracture_planes = 7;
        o.fracture_strength = .42f;
        Seed root = seed.child(name, id);
        for (int i = 0; i < 9; ++i)
            rocks.push_back(geom_ops::make_displaced_rock(root.child("rock", i), Vec3(1), o));
        Shop bed(name, part);
        for (int i = 0; i < count; ++i) {
            Rng r(root.child("stone", i));
            float x = r.range(-.5f, .5f) * tile, y = r.range(-.5f, .5f) * tile;
            float grade = r.uniform(), size = lerpf(lo, hi, grade * grade);
            float w = r.range(.62f, .95f), h = r.range(.45f, .8f);
            float spin = r.uniform() * kTwoPi, tip = r.range(-.5f, .5f), lift = r.range(-.25f, .55f);
            float shade = r.range(.58f, 1.3f), warm = r.range(-.07f, .07f);
            Mesh rock = rocks[r.range_int(0, 8)];
            Vec3 rgb = tone * shade * Vec3{1 + warm, 1, 1 - warm};
            rock.vertex_albedo.assign(rock.positions.size(), Vec4(rgb, luminance(rgb) * 1.14f));
            geom_ops::append_mesh(bed, rock,
                                  Mat4::translation({x, y, size * lift}) * Mat4::rotation_z(spin) *
                                      Mat4::rotation_x(tip) * Mat4::scale(Vec3{1, w, h} * size));
        }
        return prototype(std::move(bed));
    }

    // Mixed sward tile: mostly basal leaves with a few cured seed stalks.
    uint32_t sward(int id, int blades, float tile, float height, float green, PartId part) {
        Prototype p;
        p.name = "Rough grass";
        CurveSet live, dry;
        live.material = mat_id(B::LiveGrass);
        dry.material = mat_id(B::DryGrass);
        live.part = dry.part = part;
        Seed root = seed.child("sward", id);
        for (int i = 0; i < blades; ++i) {
            Rng r(root.child("blade", i));
            Vec2 q = r.disk();
            float cx = .66f * q.x, cy = .66f * q.y, thin = 1 - .5f * dot(q, q);
            // Pull blades towards tillers so the tile has clumps and gaps.
            Vec3 cell{std::floor(cx * 9), std::floor(cy * 9), float(id)};
            float pull = .55f * value_noise(cell * 3.7f);
            float ox = value_noise(cell * 5.1f + X * 9), oy = value_noise(cell * 5.1f + Y * 9);
            Vec3 a{lerpf(cx, (cell.x + ox) / 9, pull) * tile, lerpf(cy, (cell.y + oy) / 9, pull) * tile,
                   -.012f};
            float h = height * thin * r.range(.45f, 1.25f), turn = r.uniform() * kTwoPi,
                  bend = r.range(.15f, .8f) * h;
            float w = r.range(.0011f, .0026f), tint = r.range(-.9f, .9f);
            Vec3 lean = radial(turn) * bend + X * (.22f * h * (1 + env.wind_damage));
            auto& set = r.chance(green) ? live : dry;
            set.add_strand({a, a + lean * .22f + Z * (h * .58f), a + lean * .62f + Z * (h * .88f),
                            a + lean + Z * (h * .93f)},
                           {w, w * .85f, w * .5f, .0002f}, tint);
        }
        for (auto* c : {&live, &dry})
            if (!c->empty())
                p.curves.push_back(std::move(*c));
        return prototype(std::move(p));
    }

    float greenness() const {
        float growing = smoothstep(.08f, .3f, env.season) * (1 - .75f * smoothstep(.62f, .95f, env.season));
        return saturate((.3f + .55f * growing + .25f * env.moisture) * (1 - .9f * env.burn_severity));
    }

    // Clumped cover beyond `edge`, which is positive outside the graded area.
    template <class Edge> void meadow(const std::vector<uint32_t>& tufts, int count, float radius, Edge edge) {
        for (int i = 0; i < count; ++i) {
            Rng r(seed.child("tuft", i));
            Vec2 q = r.disk();
            Vec3 p{q.x * radius, q.y * radius, 0};
            float d = edge(p), size = r.range(1, 1.75f), spin = r.uniform() * kTwoPi,
                  tone = r.range(.93f, 1.05f);
            int kind = r.range_int(0, int(tufts.size()) - 1);
            float patch = fbm(p * .3f + offset, 3);
            float cover = smoothstep(-.45f, .25f, d) *
                          lerpf(1, .72f + .28f * smoothstep(-.6f, .05f, patch), smoothstep(.5f, 3, d));
            float far = smoothstep(.35f * radius, radius, length(p));
            if (!r.chance(cover * (1 - far * far)))
                continue;
            InstanceState st;
            // Low, dull tufts at the limit dissolve into the terrain colour.
            st.tint_scale = lerp(Vec3{1 + .45f * patch, .93f, .8f}, Vec3{.72f, .78f, .72f}, far) *
                            (tone * (1 + .35f * patch));
            float rise = lerpf(.5f, 1.25f, saturate(d * .5f)) * (1 + .4f * patch) * (1 - .75f * far) *
                         (1 - .5f * env.snow_load);
            p.z = geom_ops::sample_terrain_height(p.x, p.y, out.terrain_hint, out.cutouts, seed);
            out.instances[tufts[kind]].add(
                Mat4::translation(p) * Mat4::rotation_z(spin) * Mat4::scale(Vec3{size, size, rise}), st);
        }
    }

    // Compacted base with a frayed edge. `edge` is positive outside the yard.
    template <class Edge>
    void base(const char* label, Vec2 reach, float step, Vec3 tone, Mat mat, PartId part, Edge edge) {
        Mesh m;
        m.name = label;
        m.default_material = mat;
        m.default_part = part;
        int nx = int(2 * reach.x / step), ny = int(2 * reach.y / step);
        std::vector<float> d;
        for (int j = 0; j <= ny; ++j)
            for (int i = 0; i <= nx; ++i) {
                Vec3 p{reach.x * (2.f * i / nx - 1), reach.y * (2.f * j / ny - 1), 0};
                d.push_back(edge(p));
                float mottle = fbm(p * .9f + offset, 4), grit = gradient_noise(p * 7 + offset);
                p.z = .008f * mottle - .07f * smoothstep(-.35f, .1f, d.back());
                m.positions.push_back(p);
                Vec3 rgb = lerp(tone * (1 + .5f * mottle + .22f * grit), {.12f, .09f, .06f},
                                .55f * smoothstep(-1.1f, 0, d.back() + .8f * mottle));
                m.vertex_albedo.emplace_back(rgb, luminance(rgb) * 1.2f);
                SurfaceAttrs a;
                a.height_above_ground = .3f;
                a.moisture = env.moisture * (.2f + .4f * smoothstep(.0f, -.3f, mottle));
                m.attrs.push_back(a);
            }
        for (int j = 0; j < ny; ++j)
            for (int i = 0; i < nx; ++i) {
                uint32_t a = j * (nx + 1) + i, b = a + nx + 1;
                if (std::min({d[a], d[a + 1], d[b], d[b + 1]}) > .1f)
                    continue;
                m.indices.insert(m.indices.end(), {a, a + 1, b + 1, a, b + 1, b});
            }
        geom_ops::compute_tangents(m);
        out.meshes.push_back(std::move(m));
    }

    static float rounded(Vec3 p, Vec2 reach, float r) {
        Vec2 q{std::abs(p.x) - reach.x + r, std::abs(p.y) - reach.y + r};
        return length(Vec2{std::max(q.x, 0.f), std::max(q.y, 0.f)}) + std::min(0.f, std::max(q.x, q.y)) - r;
    }

    // Overlapping stone tiles, freely turned so no lattice survives from above.
    template <class Skip>
    void spread(const std::vector<uint32_t>& tiles, Vec2 reach, float step, float z, Skip skip) {
        int nx = int(reach.x / step) + 1, ny = int(reach.y / step) + 1;
        for (int j = -ny; j <= ny; ++j)
            for (int i = -nx; i <= nx; ++i) {
                Rng r(seed.child("tile", uint64_t(j + 500) * 1000 + uint64_t(i + 500)));
                float dx = r.range(-.18f, .18f), dy = r.range(-.18f, .18f), spin = r.uniform() * kTwoPi;
                int kind = r.range_int(0, int(tiles.size()) - 1);
                Vec3 p{(i + dx) * step, (j + dy) * step, z};
                if (skip(p))
                    continue;
                InstanceState st;
                // Fines, foot traffic and drying leave broad tonal patches.
                st.tint_scale = Vec3(1 + .75f * fbm(p * .33f + offset, 4));
                out.instances[tiles[kind]].add(Mat4::translation(p) * Mat4::rotation_z(spin), st);
            }
    }
};

// Current flows along X, from the strung line at -X to the tubular bus at +X.
struct Bay : Site {
    PartId gantry = out.register_part("Line entrance gantry", "substation.structure");
    PartId support = out.register_part("Equipment supports", "substation.structure");
    PartId breaker = out.register_part("Dead-tank SF6 breaker", "substation.breaker");
    PartId post = out.register_part("Station post insulators", "power.insulator");
    PartId bushing = out.register_part("Breaker bushings", "power.bushing");
    PartId blade = out.register_part("Disconnect switch live parts", "substation.disconnect");
    PartId bus = out.register_part("Tubular aluminum bus", "power.busbar");
    PartId strand = out.register_part("Flexible conductors", "power.conductor");
    PartId kiosk = out.register_part("Marshaling kiosk", "substation.control");
    PartId fitting = out.register_part("Fasteners and drive rods", "substation.hardware");
    PartId pier = out.register_part("Piers and equipment pads", "foundation.concrete");
    PartId trench = out.register_part("Cable trench covers", "foundation.trench");
    PartId earth = out.register_part("Grounding copper", "power.ground");
    PartId rock = out.register_part("Crushed limestone", "terrain.gravel");
    PartId grass = out.register_part("Boundary grass", "vegetation.grass");
    Mat galv, dull, alloy, porcelain, enamel, black, copper, white, red, yellow, cement, stone, glass;
    uint32_t bolt, column, disc;
    bool opened;

    static constexpr float gap = 2.9f, deck = 2.62f, stack = 2.03f, live = deck + .1f + stack;
    static constexpr float lineX = -6.4f, leftX = -3.95f, rightX = 3.95f;

    Bay(AssetGeometry& asset, Seed root, const AssetParams& params, const EnvState& state)
        : Site(asset, root, state) {
        float fade = env.age * env.weathering;
        opened = params.get_float("disconnect_open", 1) >= .5f;
        galv = zinc("bay_galvanized_structure", lerpf(.37f, .29f, fade), .45f + .1f * fade, .6f);
        dull = zinc("bay_malleable_fittings", .2f, .52f, .6f);
        alloy = zinc("bay_aluminum_bus", lerpf(.52f, .41f, fade), .4f, .82f);
        bool brown = params.get_string("porcelain", "brown") != "gray";
        porcelain = finish("bay_glazed_porcelain", B::DefaultNeutral,
                           brown ? Vec3{.088f, .026f, .014f} : Vec3{.235f, .275f, .29f}, brown ? .13f : .34f,
                           .18f, 0, .7f);
        enamel = paint("bay_ansi70_enamel", lerp({.33f, .355f, .345f}, {.37f, .37f, .34f}, fade), .43f,
                       .42f + .15f * fade, .15f);
        black = finish("bay_black_polymer", B::DefaultNeutral, {.014f, .015f, .015f}, .03f, .45f);
        copper = finish("bay_oxidized_copper", B::GalvanizedSteel, {.23f, .115f, .06f}, .4f, .5f, .6f);
        white = finish("bay_label_white", B::DefaultNeutral, {.63f, .63f, .59f}, .68f, .4f);
        red = finish("bay_label_red", B::DefaultNeutral, {.42f, .021f, .016f}, .5f, .4f);
        yellow = finish("bay_label_yellow", B::DefaultNeutral, {.56f, .33f, .012f}, .58f, .42f);
        glass = finish("bay_window", B::DefaultNeutral, {.05f, .055f, .055f}, .05f, .07f, 0, 1);
        cement = finish("bay_cast_concrete", B::LimeMortar, {.262f, .249f, .222f}, .29f, .84f);
        stone = finish("bay_crushed_limestone", B::GravelRoad, {.29f, .28f, .255f}, .33f, .88f);
        bolt = hexbolt(galv, fitting);
    }

    void ring(const Mat4& at, float r, float z, int n, float size = 1) {
        Vec3 up = normalize(at.transform_vector(Z));
        for (int i = 0; i < n; ++i)
            fix(bolt, at.transform_point(radial(kTwoPi * (i + .5f) / n) * r + Z * z), up, size);
    }

    void catalog() {
        Shop m("Station post, 900 kV BIL", post);
        for (int half = 0; half < 2; ++half) {
            float z = half * stack * .5f, h = stack * .5f;
            m.lathe({},
                    {{.112f, z}, {.112f, z + .018f}, {.082f, z + .024f}, {.078f, z + .075f}, {.064f, z + .08f}},
                    dull, 32);
            m.lathe({}, sheds(z + .075f, h - .15f, .062f, .128f, .054f, .86f), porcelain, 36);
            m.lathe({},
                    {{.064f, z + h - .08f},
                     {.078f, z + h - .075f},
                     {.082f, z + h - .024f},
                     {.112f, z + h - .018f},
                     {.112f, z + h},
                     {0, z + h}},
                    dull, 32);
            for (int i = 0; half && i < 4; ++i) {
                Vec3 e = radial(kHalfPi * i + .6f) * .095f;
                m.rod(e + Z * (z - .035f), e + Z * (z + .035f), .011f, galv, 6);
            }
        }
        column = prototype(std::move(m));
        Shop d("Cap and pin disc", post);
        d.lathe({},
                {{.045f, -.03f},
                 {.062f, -.052f},
                 {.07f, -.022f},
                 {.088f, -.05f},
                 {.097f, -.018f},
                 {.116f, -.036f},
                 {.127f, -.03f},
                 {.128f, -.018f},
                 {.09f, .016f},
                 {.052f, .034f}},
                porcelain, 40);
        d.lathe({}, {{.052f, .028f}, {.053f, .046f}, {.04f, .078f}, {.026f, .086f}, {.022f, .112f}, {0, .114f}},
                dull, 24);
        d.rod(-Z * .062f, -Z * .01f, .012f, galv, 10);
        disc = prototype(std::move(d));
    }

    // Wide-flange post on a grouted base plate and drilled pier.
    void stanchion(Shop& m, Shop& civil, Vec3 p, float top, float depth, float width) {
        civil.lathe(Mat4::translation(p),
                    {{.31f, -.85f},
                     {.31f, -.02f},
                     {.31f, .10f},
                     {.305f, .17f},
                     {.29f, .185f},
                     {.2f, .187f},
                     {0, .187f}},
                    cement, 40);
        civil.box(p + Z * .198f, {.17f, .17f, .014f}, cement, .01f);
        m.box(p + Z * .222f, {.185f, .185f, .012f}, galv, .003f);
        m.beam(p + Z * .23f, {p.x, p.y, top}, X, depth, width, galv, .013f, .009f);
        for (float x : sides)
            for (float y : sides) {
                Vec3 q = p + Vec3{x * .145f, y * .145f, .234f};
                m.rod(q - Z * .05f, q + Z * .075f, .0125f, galv, 10);
                fix(bolt, q, Z, 1.35f);
            }
        m.box({p.x, p.y, top + .006f}, {.13f, .13f, .008f}, galv, .002f);
        // Grounding pigtail down the web into the mat.
        m.default_part = earth;
        Vec3 g = p + Vec3{depth * .5f + .006f, .02f, .62f};
        m.box(g, {.007f, .035f, .025f}, copper);
        m.pipe({g, g - Z * .36f, p + Vec3{.33f, .04f, .2f}, p + Vec3{.35f, .05f, -.3f}}, .0065f, copper, .06f,
               8);
        m.default_part = support;
    }

    void disconnect(Shop& m, Shop& liveParts, Shop& civil, float cx, float dir, bool open) {
        // Hinge sits towards the breaker so the open blade stands clear of the line.
        for (int k = -1; k <= 1; ++k) {
            float y = k * gap;
            for (float s : sides) {
                stanchion(m, civil, {cx + s * .95f, y, 0}, deck - .2f, .2f, .17f);
                Vec3 knee{cx + s * .95f, y, deck - .75f};
                m.angle(knee, {cx + s * .4f, y, deck - .2f}, .06f, .007f, Y, Z, galv);
            }
            for (float s : sides)
                m.beam({cx - 1.36f, y + s * .1f, deck - .1f}, {cx + 1.36f, y + s * .1f, deck - .1f}, Z, .18f,
                       .075f, galv, .01f, .008f);
            float hinge = cx - dir * .92f, crank = cx - dir * .46f, jaw = cx + dir * .98f;
            for (float x : {hinge, crank, jaw}) {
                m.box({x, y, deck + .004f}, {.15f, .16f, .012f}, galv, .003f);
                auto at = Mat4::translation({x, y, deck + .016f});
                if (x == crank)
                    m.lathe(at, {{.1f, 0}, {.1f, .02f}, {.075f, .03f}, {.075f, .075f}, {.12f, .08f}}, dull, 24);
                Rng r(seed.child("post", int(x * 50 + 1000) + k));
                InstanceState st;
                st.tint_scale = Vec3(r.range(.9f, 1.06f));
                out.instances[column].add(
                    Mat4::translation({x, y, deck + .084f}) * Mat4::rotation_z(r.uniform() * kTwoPi), st);
                ring(Mat4::translation({x, y, deck + .084f}), .097f, .018f, 4, .8f);
                for (float s : sides)
                    m.rod({x, y + s * .09f, deck}, {x, y + s * .09f, deck + .085f}, .011f, galv, 8);
            }
            // Live parts: hinge frame, rotating crank, tubular blade and jaw fingers.
            Vec3 h{hinge, y, live + .02f}, j{jaw, y, live + .02f};
            liveParts.box(lerp(h, {crank, y, live + .02f}, .5f), {.33f, .075f, .012f}, alloy, .004f);
            for (float s : sides) {
                liveParts.box(h + Vec3{dir * .16f, s * .055f, .095f}, {.1f, .009f, .09f}, alloy, .004f);
                liveParts.rod({hinge + dir * .16f, y + s * .064f, live + .15f},
                              {hinge + dir * .16f, y + s * .085f, live + .15f}, .024f, dull, 16);
            }
            liveParts.rod({crank, y, live - .01f}, {crank, y, live + .11f}, .036f, dull, 18);
            float lift = open ? deg_to_rad(82) : 0;
            Vec3 root{hinge + dir * .16f, y, live + .15f};
            Vec3 along_{dir * std::cos(lift), 0, std::sin(lift)};
            float reach = std::abs(jaw - root.x) + .1f;
            Vec3 tip = root + along_ * reach;
            liveParts.rod(root - along_ * .24f, tip - along_ * .16f, .032f, alloy, 24);
            liveParts.box(root - along_ * .26f, {.055f, .035f, .055f}, dull, .012f,
                          Mat4::rotation_y(-dir * lift));
            liveParts.box(tip - along_ * .08f, {.1f, .008f, .036f}, copper, .003f,
                          Mat4::rotation_y(-dir * lift));
            liveParts.pipe({Vec3{crank, y, live + .1f}, Vec3{crank, y + .08f, live + .13f},
                            root + along_ * .34f + Y * .045f},
                           .012f, dull, .05f, 10);
            liveParts.box(j, {.15f, .06f, .012f}, alloy, .004f);
            for (float s : sides)
                for (int f = 0; f < 3; ++f)
                    liveParts.pipe(
                        {j + Vec3{(f - 1) * .042f, s * .045f, .01f}, j + Vec3{(f - 1) * .042f, s * .05f, .07f},
                         j + Vec3{(f - 1) * .042f, s * .017f, .13f}, j + Vec3{(f - 1) * .042f, s * .04f, .19f}},
                        .0075f, copper, .025f, 8);
            // Arcing horns.
            liveParts.pipe({j + Y * .04f, j + Vec3{dir * .1f, .06f, .12f}, j + Vec3{dir * .06f, .07f, .42f}},
                           .007f, dull, .08f, 8);
            // Terminal pads at both ends.
            for (Vec3 q : {h - X * (dir * .2f), j + X * (dir * .2f)}) {
                liveParts.box(q, {.075f, .05f, .009f}, alloy, .003f);
                for (float s : sides)
                    fix(bolt, q + Vec3{s * .035f, .02f, .01f}, Z, .8f);
            }
        }
        // Gang operating shaft and worm-gear hand crank.
        m.default_part = fitting;
        float x = cx - dir * .46f;
        m.rod({x + .16f, -gap - .1f, deck + .05f}, {x + .16f, gap + .5f, deck + .05f}, .024f, galv, 16);
        for (int k = -1; k <= 1; ++k)
            m.bar({x, k * gap, deck + .05f}, {x + .16f, k * gap, deck + .05f}, Z, .05f, .012f, galv);
        Vec3 down{x + .16f, gap + .46f, deck + .05f};
        m.rod(down, {down.x, down.y, 1.18f}, .022f, galv, 16);
        m.box({down.x, down.y, 1.08f}, {.085f, .07f, .11f}, enamel, .015f);
        m.box({down.x - .25f * dir, down.y - .12f, 1.08f}, {.3f, .04f, .025f}, galv);
        m.rod({down.x, down.y + .07f, 1.08f}, {down.x, down.y + .13f, 1.08f}, .015f, galv, 12);
        m.pipe({{down.x, down.y + .13f, 1.08f}, {down.x, down.y + .14f, .82f}, {down.x, down.y + .24f, .82f}},
               .011f, galv, .03f, 10);
        m.box({down.x, down.y + .072f, 1.1f}, {.03f, .003f, .04f}, open ? yellow : red, .001f);
        m.default_part = support;
        // Horizontal ties make one frame of the three phases.
        for (float s : sides)
            for (float side : sides)
                m.beam({cx + s * .95f, side * .1f, deck - .28f},
                       {cx + s * .95f, side * (gap - .1f), deck - .28f}, Z, .13f, .1f, galv, .009f, .007f);
    }

    void circuitBreaker(CurveSet& jumper) {
        Shop b("230 kV breaker poles", breaker), f("Breaker support frame", support), pads("Breaker pad", pier);
        pads.plate({0, 0, -.2f}, {1.32f, 3.55f, .38f}, cement, .12f);
        constexpr float axis = 2.05f, r = .345f, half = 1.08f, rail = 1.44f;
        for (float s : sides) {
            f.beam({s * .68f, -3.38f, rail}, {s * .68f, 3.42f, rail}, Z, .24f, .16f, galv, .014f, .009f);
            for (float y : {-3.1f, 0.f, 3.1f}) {
                f.beam({s * .68f, y, .2f}, {s * .68f, y, rail - .12f}, Y, .18f, .18f, galv, .013f, .009f);
                f.box({s * .68f, y, .192f}, {.17f, .17f, .012f}, galv, .003f);
                for (float u : sides)
                    for (float v : sides)
                        fix(bolt, {s * .68f + u * .13f, y + v * .13f, .204f}, Z, 1.4f);
            }
            for (float y : {-1.55f, 1.55f})
                for (float t : sides)
                    f.angle({s * .68f, y - t * 1.4f, .32f}, {s * .68f, y + t * 1.4f, rail - .16f}, .07f, .008f,
                            X * s, Z, galv);
        }
        for (float y : {-3.1f, 0.f, 3.1f})
            for (float t : sides)
                f.angle({-t * .6f, y, .34f}, {t * .6f, y, rail - .17f}, .065f, .008f, Y, Z, galv);

        Shop condenser("SF6 bushing with current transformer", bushing);
        condenser.lathe(
            {}, {{.2f, -.14f}, {.2f, .1f}, {.27f, .1f}, {.29f, .13f}, {.29f, .5f}, {.27f, .53f}, {.15f, .54f}},
            enamel, 40);
        condenser.lathe({}, {{.21f, .53f}, {.21f, .565f}, {.15f, .575f}, {.142f, .65f}, {.115f, .66f}}, dull,
                        36);
        condenser.lathe({}, sheds(.65f, 1.72f, .112f, .195f, .06f, .82f, .82f), porcelain, 36);
        condenser.lathe({},
                        {{.095f, 2.35f},
                         {.112f, 2.37f},
                         {.112f, 2.44f},
                         {.05f, 2.46f},
                         {.03f, 2.47f},
                         {.026f, 2.6f},
                         {0, 2.602f}},
                        alloy, 32);
        condenser.box({0, 0, 2.58f}, {.045f, .012f, .06f}, alloy, .003f);
        for (int i = 0; i < 12; ++i) {
            Vec3 e = radial(kTwoPi * i / 12) * .188f;
            condenser.rod(e + Z * .565f, e + Z * .59f, .012f, galv, 6);
        }
        uint32_t id = prototype(std::move(condenser));

        for (int k = -1; k <= 1; ++k) {
            float y = k * gap;
            auto at = Mat4::from_basis(Y, Z, X, {0, y, axis});
            b.lathe(at,
                    {{0, -half - .09f},
                     {r * .7f, -half - .07f},
                     {r + .045f, -half - .03f},
                     {r + .045f, -half + .03f},
                     {r, -half + .034f},
                     {r, -.34f},
                     {r + .006f, -.33f},
                     {r + .006f, -.31f},
                     {r, -.3f},
                     {r, .3f},
                     {r + .006f, .31f},
                     {r + .006f, .33f},
                     {r, .34f},
                     {r, half - .034f},
                     {r + .045f, half - .03f},
                     {r + .045f, half + .03f},
                     {r * .7f, half + .07f},
                     {0, half + .09f}},
                    enamel, 56);
            for (float s : sides) {
                ring(Mat4::from_basis(Y, Z * s, X * s, {0, y, axis}), r + .02f, half + .032f, 20, .8f);
                f.box({s * .62f, y, rail + .14f}, {.07f, .24f, .02f}, galv);
                for (float t : sides)
                    f.box({s * .62f, y + t * .17f, rail + .22f}, {.055f, .012f, .1f}, galv);
                f.box({s * .62f, y, rail + .27f}, {.06f, .2f, .02f}, enamel);
                Vec3 tilt = normalize(Z + X * (s * .46f)), base{s * .56f, y, axis + .24f};
                Rng g(seed.child("bushing", k * 2 + 5 + (s > 0)));
                out.instances[id].add(along(base, tilt) * Mat4::rotation_z(g.uniform() * kTwoPi));
                Vec3 cap = base + tilt * 2.58f;
                Vec3 to{s * (rightX - .92f - .2f), y, live + .02f};
                Vec3 end = to - X * (s * .05f);
                jumper.add_strand({cap, cap, cap + Vec3{s * .12f, 0, .1f},
                                   lerp(cap, end, .5f) - Z * .05f + Y * .02f, end - X * (s * .1f) + Z * .02f,
                                   end, end},
                                  std::vector<float>(7, .0165f));
                b.rod({s * .3f, y, axis - r - .02f}, {s * .3f, y, axis - r + .02f}, .05f, enamel, 20);
            }
            // Interrupter drive housing with its position indicator.
            b.box({-half - .28f, y, axis - .06f}, {.2f, .17f, .25f}, enamel, .025f);
            b.box({-half - .49f, y, axis - .06f}, {.012f, .14f, .21f}, enamel, .006f);
            b.box({-half - .28f, y + .172f, axis - .02f}, {.05f, .003f, .035f}, red, .001f);
            // Density gauge and gas line.
            b.rod({.05f, y + r * .8f, axis - .28f}, {.05f, y + r + .1f, axis - .28f}, .014f, copper, 12);
            b.rod({.05f, y + r + .1f, axis - .28f}, {.05f, y + r + .14f, axis - .28f}, .05f, black, 24);
            b.rod({.05f, y + r + .14f, axis - .28f}, {.05f, y + r + .142f, axis - .28f}, .042f, white, 24);
            b.box({.45f, y + r + .005f, axis - .02f}, {.1f, .006f, .06f}, alloy, .001f);
        }
        b.pipe({{-half - .28f, -gap, axis - .36f},
                {-half - .28f, gap + .2f, axis - .36f},
                {-half - .28f, gap + .45f, axis - .36f},
                {-.2f, gap + .48f, axis - .36f}},
               .03f, galv, .12f, 14);
        b.pipe(
            {{.05f, -gap + .2f, axis - .42f}, {.05f, gap + .4f, axis - .42f}, {.2f, gap + .55f, axis - .42f}},
            .0075f, copper, .1f, 8);

        // Operator and relay cabinet on the +Y end of the frame.
        b.default_part = kiosk;
        constexpr float cy = 3.68f, cz = 1.62f;
        b.plate({0, cy, cz}, {.74f, .26f, .74f}, enamel, .1f);
        b.box({0, cy + .02f, cz + .757f}, {.79f, .32f, .017f}, enamel, .008f);
        doors(b, {0, cy + .26f, cz}, .74f, .72f);
        for (float s : sides)
            f.box({s * .68f, cy - .1f, cz - .765f}, {.05f, .3f, .025f}, galv);
        for (int i = 0; i < 4; ++i) {
            float x = -.3f + i * .2f;
            b.pipe({{x, cy, cz - .73f}, {x, cy, .4f}, {x, cy + .22f, .02f}, {x, cy + .24f, -.2f}},
                   .024f + .008f * (i % 2), galv, .12f, 14);
        }
        cast(std::move(pads), {.05f, .042f, .033f}, [&](Vec3 p) {
            return .5f * env.weathering * smoothstep(.5f, .85f, value_noise(p * 2.3f + offset));
        });
        out.meshes.push_back(std::move(b));
        out.meshes.push_back(std::move(f));
    }

    // Paired doors facing +Y, centred on `c`.
    void doors(Shop& m, Vec3 c, float w, float h) {
        for (float s : sides) {
            m.box(c + Vec3{s * w * .5f, .011f, 0}, {w * .5f - .008f, .012f, h - .02f}, enamel, .007f);
            for (float z : {-.7f, 0.f, .7f})
                m.rod(c + Vec3{s * (w - .004f), .018f, z * h - .04f},
                      c + Vec3{s * (w - .004f), .018f, z * h + .04f}, .01f, galv, 10);
            for (int k = 0; k < 6; ++k)
                m.box(c + Vec3{s * w * .5f, .028f, -h * .78f + .025f * k}, {w * .25f, .008f, .0075f}, enamel,
                      .003f, Mat4::rotation_x(.5f));
        }
        m.box(c + Vec3{.05f, .03f, 0}, {.015f, .008f, .07f}, black, .003f);
        m.bar(c + Vec3{.05f, .05f, -.01f}, c + Vec3{.05f, .05f, .1f}, Y, .02f, .011f, alloy);
        Vec3 sign = c + Vec3{-w * .5f, .026f, h * .5f};
        m.box(sign, {.11f, .002f, .08f}, white, .001f);
        m.box(sign + Vec3{0, .0025f, .045f}, {.103f, .001f, .025f}, red, .0004f);
        for (int k = 0; k < 3; ++k)
            m.box(sign + Vec3{0, .0025f, .002f - .024f * k}, {.085f - .017f * k, .001f, .006f}, black, .0003f);
        m.box(c + Vec3{w * .5f, .025f, h * .5f}, {.1f, .004f, .07f}, glass, .002f);
    }

    void busSupports(Shop& m, Shop& civil) {
        constexpr float x = 6.15f;
        for (float s : sides)
            stanchion(m, civil, {x, s * 1.75f, 0}, deck - .1f, .22f, .2f);
        m.beam({x, -gap - .35f, deck}, {x, gap + .35f, deck}, Z, .2f, .17f, galv);
        for (float s : sides)
            m.angle({x, s * 1.75f, deck - .85f}, {x, s * .95f, deck - .12f}, .07f, .008f, X, Z, galv);
        Shop tube("Rigid bus", bus);
        for (int k = -1; k <= 1; ++k) {
            float y = k * gap;
            m.box({x, y, deck + .108f}, {.13f, .13f, .008f}, galv, .002f);
            out.instances[column].add(Mat4::translation({x, y, deck + .116f}) * Mat4::rotation_z(1.7f * k));
            ring(Mat4::translation({x, y, deck + .116f}), .097f, .018f, 4, .8f);
            float z = live + .16f;
            tube.default_part = bus;
            tube.rod({rightX + 1.28f, y, z}, {7.02f, y, z}, .057f, alloy, 36);
            tube.lathe(along({7.02f, y, z}, X),
                       {{.063f, -.05f}, {.063f, 0}, {.056f, .035f}, {.035f, .06f}, {0, .068f}}, alloy, 32);
            // Clamp on the post, and a bolted elbow back to the switch terminal.
            tube.box({x, y, z - .035f}, {.06f, .085f, .035f}, dull, .01f);
            tube.box({x, y, z + .045f}, {.045f, .08f, .025f}, dull, .012f);
            for (float s : sides)
                fix(bolt, {x, y + s * .066f, z + .07f}, Z, .85f);
            tube.lathe(along({rightX + 1.28f, y, z}, X),
                       {{.03f, -.07f}, {.066f, -.06f}, {.066f, .1f}, {.058f, .105f}}, dull, 32);
            tube.box({rightX + 1.2f, y, z - .06f}, {.05f, .03f, .09f}, dull, .008f);
        }
        out.meshes.push_back(std::move(tube));
    }

    void entrance(CurveSet& jumper) {
        Shop m("Gantry steelwork", gantry), civil("Gantry piers", pier);
        constexpr float half = 4.45f, z0 = 7.35f, z1 = 7.95f, wide = .3f;
        for (float s : sides) {
            Vec3 apex{lineX, s * half, z1 + .12f};
            for (float t : sides) {
                Vec3 foot{lineX + t * .95f, s * half, .2f};
                civil.lathe(Mat4::translation(foot * Vec3{1, 1, 0}),
                            {{.36f, -.9f}, {.36f, .1f}, {.35f, .17f}, {.335f, .185f}, {.2f, .187f}, {0, .187f}},
                            cement, 44);
                m.box(foot + Z * .004f, {.23f, .23f, .015f}, galv, .003f);
                m.beam(foot, apex + X * (t * .12f), X, .2f, .2f, galv, .014f, .009f);
                for (float u : sides)
                    for (float v : sides) {
                        Vec3 q = foot + Vec3{u * .18f, v * .18f, .019f};
                        m.rod(q, q + Z * .08f, .014f, galv, 10);
                        fix(bolt, q, Z, 1.5f);
                    }
            }
            auto leg = [&](float t, float z) {
                return lerp(Vec3{lineX + t * .95f, s * half, .2f}, apex + X * (t * .12f),
                            (z - .2f) / (apex.z - .2f));
            };
            const float bars[] = {1.7f, 3.3f, 4.8f, 6.2f};
            for (int i = 0; i < 4; ++i) {
                m.angle(leg(-1, bars[i]), leg(1, bars[i]), .08f, .009f, Y, Z, galv);
                if (i < 3)
                    m.angle(leg(i % 2 ? 1 : -1, bars[i]), leg(i % 2 ? -1 : 1, bars[i + 1]), .07f, .008f, Y, X,
                            galv);
                for (float t : sides) {
                    m.box(leg(t, bars[i]) + Vec3{-t * .06f, .012f, 0}, {.14f, .007f, .1f}, galv, .002f);
                    fix(bolt, leg(t, bars[i]) + Vec3{-t * .13f, .02f, .04f}, Y);
                    fix(bolt, leg(t, bars[i]) + Vec3{-t * .13f, .02f, -.03f}, Y);
                }
            }
            m.box(apex, {.24f, .16f, .02f}, galv);
            // Lightning mast.
            m.rod(apex, apex + Z * .9f, .045f, galv, 18);
            m.rod(apex + Z * .9f, apex + Z * 1.9f, .024f, galv, 14, .008f);
            m.box(apex + Z * .03f, {.09f, .09f, .012f}, galv);
        }
        // Four-chord latticed girder.
        for (float x : sides)
            for (float z : {z0, z1}) {
                Vec3 a{lineX + x * wide, -half - .1f, z}, b{lineX + x * wide, half + .1f, z};
                m.angle(a, b, .09f, .01f, X * -x, Z * (z == z0 ? 1.f : -1.f), galv);
            }
        constexpr int panels = 14;
        for (int i = 0; i < panels; ++i) {
            float y0 = -half + 2 * half * i / panels, y1 = y0 + 2 * half / panels;
            bool odd = i % 2;
            for (float x : sides) {
                float px = lineX + x * (wide - .006f);
                m.angle({px, y0, odd ? z1 : z0}, {px, y1, odd ? z0 : z1}, .05f, .006f, X * -x, Z, galv);
                fix(bolt, {lineX + x * wide, y0 + .03f, odd ? z1 - .04f : z0 + .04f}, X * x, .8f);
                fix(bolt, {lineX + x * wide, y0 - .03f, odd ? z1 - .04f : z0 + .04f}, X * x, .8f);
            }
            for (float z : {z0 + .006f, z1 - .006f})
                m.angle({lineX - wide, odd ? y1 : y0, z}, {lineX + wide, odd ? y0 : y1, z}, .05f, .006f, Y, Z,
                        galv);
        }
        CurveSet lines = wire("Incoming line", alloy, strand);
        for (int k = -1; k <= 1; ++k) {
            float y = k * gap;
            Vec3 start{lineX - wide - .03f, y, z0 + .02f}, dir = normalize(Vec3{-1, 0, -.13f});
            m.box(start + X * .02f, {.025f, .1f, .1f}, galv);
            m.rod(start, start + dir * .2f, .016f, dull, 12);
            Vec3 first = start + dir * .3f;
            for (int i = 0; i < 13; ++i) {
                Rng r(seed.child("disc", k * 20 + 40 + i));
                InstanceState st;
                st.tint_scale = Vec3(r.range(.88f, 1.05f));
                out.instances[disc].add(
                    along(first + dir * (.146f * i), -dir) * Mat4::rotation_z(r.uniform() * kTwoPi), st);
            }
            Vec3 clamp = first + dir * 1.93f;
            m.rod(clamp - dir * .1f, clamp + dir * .36f, .032f, alloy, 18);
            m.bar(clamp, clamp + Vec3{.04f, 0, -.16f}, Y, .06f, .016f, alloy);
            // Slack loop from the dead end under the girder to the switch.
            Vec3 tail = clamp + Vec3{.05f, 0, -.17f}, term{leftX - 1.18f, y, live + .04f};
            jumper.add_strand({tail,
                               tail,
                               tail + Vec3{.16f, 0, -.35f},
                               {lineX - 1.0f, y + .03f, 5.85f},
                               {lineX + .15f, y + .02f, 5.3f},
                               term + Vec3{-.32f, 0, .24f},
                               term,
                               term},
                              std::vector<float>(8, .0165f));
            std::vector<Vec3> path;
            for (int i = 0; i <= 24; ++i) {
                float t = i / 24.f, x = 55 * t;
                path.push_back(clamp + dir * .3f + Vec3{-x, 0, -.13f * x + 9.4f * t * t});
            }
            lines.add_strand(path, std::vector<float>(path.size(), .0155f));
        }
        cast(std::move(civil), {.07f, .058f, .04f}, [&](Vec3 p) { return .5f * value_noise(p * 9 + offset); });
        out.meshes.push_back(std::move(m));
        span = std::move(lines);
    }
    CurveSet span;

    void services() {
        Shop walls("Cable trench", trench);
        constexpr float ty = 4.28f, w = .3f, x0 = -5.1f;
        constexpr int n = 25;
        constexpr float x1 = x0 + .46f * n;
        for (float s : sides)
            walls.plate({(x0 + x1) * .5f, ty + s * (w + .05f), -.14f}, {(x1 - x0) * .5f, .055f, .235f}, cement,
                        .13f);
        for (float x : {x0 - .05f, x1 + .05f})
            walls.plate({x, ty, -.14f}, {.055f, w + .105f, .235f}, cement, .13f);
        for (int i = 0; i < n; ++i) {
            Rng r(seed.child("cover", i));
            float tilt = r.range(-.007f, .007f), roll = r.range(-.006f, .006f), dy = r.range(-.008f, .008f),
                  rise = r.range(0, .006f), tone = r.range(-.8f, .8f);
            Shop lid("lid", trench);
            lid.box({}, {.222f, w + .06f, .032f}, cement, .008f);
            for (float s : sides)
                lid.box({0, s * .23f, .0325f}, {.035f, .009f, .0015f}, black, .0005f);
            geom_ops::append_mesh(walls, lid,
                                  Mat4::translation({x0 + .23f + .46f * i, ty + dy, .122f + rise}) *
                                      Mat4::rotation_x(tilt) * Mat4::rotation_y(roll),
                                  tone);
        }
        cast(std::move(walls), {.06f, .052f, .038f}, [&](Vec3 p) {
            return .55f * smoothstep(.45f, .8f,
                                     value_noise(Vec3{std::floor((p.x - x0) / .46f), 0, 3} * 2.7f + p * .4f));
        });

        Shop m("Marshaling kiosk", kiosk), base("Kiosk plinth", pier);
        Vec3 c{2.55f, 4.98f, 0};
        base.plate(c + Vec3{0, 0, -.1f}, {.6f, .34f, .28f}, cement, .1f);
        cast(std::move(base), {.07f, .058f, .04f}, [&](Vec3 p) { return .4f * value_noise(p * 7 + offset); });
        m.box(c + Z * .23f, {.5f, .24f, .05f}, black, .004f);
        m.plate(c + Z * 1.02f, {.52f, .26f, .74f}, enamel, .1f);
        m.prism(Mat4::from_basis(Y, Z, X, c + Vec3{-.57f, 0, 1.76f}),
                {{-.31f, 0}, {.33f, 0}, {.33f, .022f}, {-.31f, .085f}}, {0, .02f}, 1.14f, enamel);
        doors(m, c + Vec3{0, .26f, 1.02f}, .52f, .72f);
        out.meshes.push_back(std::move(m));
    }

    void surroundings(float margin) {
        Vec2 reach{7.1f + margin, 5.2f + margin};
        auto outside = [&](Vec3 p) { return rounded(p, reach, 1.6f) + .55f * fbm(p * .55f + offset, 3); };
        base("Compacted limestone yard", reach + Vec2(1), .2f, {.245f, .238f, .215f}, stone, rock, outside);
        std::vector<uint32_t> tile, tuft;
        for (int i = 0; i < 4; ++i)
            tile.push_back(
                stones("Crushed limestone", i, 560, 1, .010f, .03f, {.31f, .303f, .28f}, stone, rock));
        for (int i = 0; i < 5; ++i)
            tuft.push_back(sward(i, 1100, 1, .17f, greenness(), grass));
        spread(tile, reach, .72f, .002f,
               [&](Vec3 p) { return outside(p) > -.25f || rounded(p, {.75f, 3}, 0) < 0; });
        meadow(tuft, 11000, 38, outside);
    }

    void build(float margin) {
        auto& h = out.terrain_hint;
        h.preferred_target_z = 3.6f;
        h.preferred_camera_dist = 18;
        h.patch_radius = 55;
        h.slope_deg = 0;
        h.relief_amplitude = .12f;
        h.ground_material = mat_id(B::MossLichen);
        h.accent_material = mat_id(B::GravelRoad);
        h.accent_radius = 7;
        h.scatter_grass = false;
        CutoutVolume cut;
        cut.half_extents = {7.1f + margin, 5.2f + margin, 2};
        cut.target_z = -.05f;
        cut.blend_width = 3;
        cut.surface_material = mat_id(B::GravelRoad);
        out.cutouts.push_back(cut);
        catalog();
        Shop steel("Switch and bus supports", support), liveParts("Switch live parts", blade),
            civil("Drilled piers", pier);
        CurveSet jumper = wire("Flexible jumpers", alloy, strand);
        disconnect(steel, liveParts, civil, leftX, -1, false);
        disconnect(steel, liveParts, civil, rightX, 1, opened);
        busSupports(steel, civil);
        cast(std::move(civil), {.07f, .058f, .04f}, [&](Vec3 p) { return .5f * value_noise(p * 9 + offset); });
        out.meshes.push_back(std::move(steel));
        out.meshes.push_back(std::move(liveParts));
        circuitBreaker(jumper);
        entrance(jumper);
        services();
        out.curves.push_back(std::move(jumper));
        weather();
        // The bay is framed without the departing line, yard or grass.
        out.bounds = geom_ops::compute_asset_bounds(out);
        out.curves.push_back(std::move(span));
        surroundings(margin);
        compact();
        out.estimated_mass_kg = 38500;
    }
};

bool generate(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out = {};
    out.asset_name = "substation_breaker_bay";
    out.category = "structure.utility";
    Bay(out, seed, params, env).build(clampf(params.get_float("yard_margin", 3.5f), 1, 6));
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("substation_breaker_bay", "structure.utility",
                    "230 kV SF6 dead-tank breaker bay with disconnect switches, rigid bus and line gantry",
                    generate)
