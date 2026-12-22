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

// X runs along the core, the control side faces +Y and the high side -Y.
struct Transformer : Site {
    PartId tank = out.register_part("Tank, cover and stiffeners", "transformer.tank");
    PartId cooler = out.register_part("Radiator panels and headers", "transformer.radiator");
    PartId fan = out.register_part("Cooling fans", "transformer.fan");
    PartId vessel = out.register_part("Conservator and breather", "transformer.conservator");
    PartId bushing = out.register_part("Condenser bushings", "power.bushing");
    PartId arrester = out.register_part("Surge arresters", "power.arrester");
    PartId cubicle = out.register_part("Control cabinet and gauges", "transformer.control");
    PartId fitting = out.register_part("Valves, pipework and fasteners", "transformer.hardware");
    PartId lead = out.register_part("Terminal jumpers", "power.conductor");
    PartId earth = out.register_part("Grounding copper", "power.ground");
    PartId pad = out.register_part("Plinth and containment curb", "foundation.concrete");
    PartId rock = out.register_part("Crushed stone", "terrain.gravel");
    PartId grass = out.register_part("Perimeter grass", "vegetation.grass");
    Mat enamel, fins, galv, bright, brown, polymer, rubber, black, copper, white, red, gel, stone, glass,
        cement;
    uint32_t bolt;
    int fans;

    static constexpr float hx = 2.1f, hy = 1.25f, foot = .47f, lid = 3.12f;
    static constexpr float bx = 4.36f, by = 3.02f, curb = .11f;

    Transformer(AssetGeometry& asset, Seed root, const AssetParams& params, const EnvState& state)
        : Site(asset, root, state) {
        float fade = env.age * env.weathering;
        fans = int(clampf(params.get_float("fans_per_bank", 2), 0, 2));
        Vec3 coat{.31f, .335f, .33f};
        auto color = params.get_string("color", "ansi70_gray");
        if (color == "green")
            coat = {.075f, .12f, .082f};
        if (color == "ansi61_gray")
            coat = {.165f, .18f, .185f};
        coat = lerp(coat, Vec3(luminance(coat) * 1.15f), .35f * fade);
        enamel = paint("transformer_enamel", coat, .41f, .43f + .2f * fade, .16f);
        fins = paint("transformer_radiator_enamel", coat * .92f, .39f, .5f + .18f * fade, .08f);
        galv = zinc("transformer_galvanizing", .33f, .47f, .62f);
        bright = zinc("transformer_aluminum", .53f, .36f, .85f);
        brown =
            finish("transformer_brown_glaze", B::DefaultNeutral, {.088f, .026f, .014f}, .13f, .17f, 0, .75f);
        polymer = finish("transformer_gray_silicone", B::DefaultNeutral, {.205f, .225f, .24f}, .36f, .52f);
        rubber = finish("transformer_gasket", B::DefaultNeutral, {.018f, .018f, .018f}, .03f, .7f);
        black = finish("transformer_black_enamel", B::DefaultNeutral, {.014f, .015f, .015f}, .03f, .4f);
        copper = finish("transformer_oxidized_copper", B::GalvanizedSteel, {.23f, .115f, .06f}, .4f, .5f, .6f);
        white = finish("transformer_label_white", B::DefaultNeutral, {.66f, .66f, .62f}, .7f, .4f);
        red = finish("transformer_label_red", B::DefaultNeutral, {.42f, .021f, .016f}, .5f, .4f);
        gel = finish("transformer_silica_gel", B::DefaultNeutral, {.52f, .15f, .02f}, .6f, .25f, 0, .8f);
        glass = finish("transformer_sight_glass", B::DefaultNeutral, {.055f, .06f, .058f}, .05f, .06f, 0, 1);
        stone = finish("transformer_crushed_limestone", B::GravelRoad, {.29f, .28f, .255f}, .33f, .88f);
        cement = finish("transformer_cast_concrete", B::LimeMortar, {.262f, .249f, .222f}, .29f, .84f);
        bolt = hexbolt(galv, fitting);
    }

    // Lug ring for round flanges.
    void ring(const Mat4& at, float r, float z, int n, float size = 1) {
        Vec3 up = normalize(at.transform_vector(Z));
        for (int i = 0; i < n; ++i)
            fix(bolt, at.transform_point(radial(kTwoPi * (i + .5f) / n) * r + Z * z), up, size);
    }

    void vesselShell() {
        Shop m("Main tank", tank);
        m.plate({0, 0, (foot + lid) * .5f}, {hx, hy, (lid - foot) * .5f}, enamel, .11f);
        m.box({0, 0, foot + .018f}, {hx + .09f, hy + .09f, .018f}, enamel, .004f);
        for (float s : sides) {
            m.box({0, s * .82f, .385f}, {hx + .12f, .075f, .067f}, enamel, .006f);
            for (int k = -3; k <= 3; ++k) {
                float x = k * .62f;
                m.box({x, s * (hy + .055f), 1.76f}, {.055f, .056f, 1.24f}, enamel, .012f);
                m.box({x, s * (hy + .012f), 1.76f}, {.082f, .014f, 1.26f}, enamel, .004f);
            }
            for (float z : {1.02f, 2.44f})
                m.box({0, s * (hy + .04f), z}, {hx, .042f, .05f}, enamel, .01f);
            for (float z : {.72f, 1.76f, 3.0f})
                m.box({s * (hx + .035f), 0, z}, {.037f, hy, .045f}, enamel, .01f);
            for (float t : sides) {
                // Jacking pads with paired webs and lifting trunnions.
                Vec3 p{s * 1.55f, t * (hy + .15f), .74f};
                m.box(p, {.13f, .15f, .018f}, enamel);
                for (float w : sides)
                    m.prism(Mat4::from_basis(Y * t, Z, X, p + X * (w * .09f - .008f)),
                            {{-.14f, 0}, {.13f, 0}, {.13f, .03f}, {-.14f, .3f}}, {-.05f, .06f}, .016f, enamel);
                Vec3 q{s * 1.86f, t * (hy + .11f), 2.78f};
                m.rod(q - Y * (t * .11f), q + Y * (t * .06f), .055f, enamel, 24);
                m.rod(q + Y * (t * .06f), q + Y * (t * .078f), .085f, enamel, 24);
            }
        }
        m.plate({0, 0, lid - .03f}, {hx + .1f, hy + .1f, .018f}, enamel, .14f);
        m.box({0, 0, lid - .006f}, {hx + .085f, hy + .085f, .007f}, rubber, .001f);
        m.plate({0, 0, lid + .017f}, {hx + .1f, hy + .1f, .017f}, enamel, .11f);
        int nx = 30, ny = 18;
        for (float s : sides) {
            for (int i = 0; i <= nx; ++i) {
                Vec3 p{(hx + .055f) * (2.f * i / nx - 1), s * (hy + .055f), lid + .034f};
                fix(bolt, p, Z);
                fix(bolt, p - Z * .082f, -Z);
            }
            for (int i = 1; i < ny; ++i)
                fix(bolt, {s * (hx + .055f), (hy + .055f) * (2.f * i / ny - 1), lid + .034f}, Z);
        }
        // Inspection covers, relief valve and hoisting eyes on the lid.
        for (float x : {-.69f, .69f}) {
            auto at = Mat4::translation({x, .02f, lid + .034f});
            m.lathe(at, {{.27f, 0}, {.27f, .03f}, {.262f, .034f}, {.262f, .056f}, {.25f, .062f}, {0, .062f}},
                    enamel, 40);
            ring(at, .232f, .062f, 14);
            for (float s : sides)
                m.pipe({{x + s * .07f, .02f, lid + .09f},
                        {x + s * .07f, .02f, lid + .15f},
                        {x + s * .07f, .12f, lid + .15f},
                        {x + s * .07f, .12f, lid + .09f}},
                       .007f, galv, .03f, 8);
        }
        auto relief = Mat4::translation({-1.86f, .05f, lid + .034f});
        m.lathe(relief,
                {{.13f, 0},
                 {.13f, .03f},
                 {.085f, .032f},
                 {.085f, .1f},
                 {.125f, .11f},
                 {.125f, .17f},
                 {.09f, .205f},
                 {0, .215f}},
                enamel, 32);
        ring(relief, .108f, .03f, 8, .8f);
        m.rod({-1.86f, .05f, lid + .24f}, {-1.86f, .05f, lid + .3f}, .009f, red, 8);
        for (float x : sides)
            for (float y : sides)
                m.prism(Mat4::from_basis(X, Z, -Y, {x * 1.72f, y * 1.12f + .012f, lid + .03f}),
                        {{-.08f, 0}, {.08f, 0}, {.05f, .13f}, {0, .15f}, {-.05f, .13f}}, {0, .05f}, .024f,
                        enamel);
        out.meshes.push_back(std::move(m));
    }

    void radiators() {
        // Pressed panel pair: oil channels swell between spot-welded webs.
        Shop p("Radiator panel", cooler);
        Mesh fin;
        fin.default_part = cooler;
        fin.default_material = fins;
        constexpr int cols = 57;
        const std::array<Vec2, 6> rows{
            {{-1.03f, .3f}, {-.99f, .85f}, {-.94f, 1}, {.94f, 1}, {.99f, .85f}, {1.03f, .3f}}};
        for (float s : sides)
            for (size_t j = 0; j < rows.size(); ++j)
                for (int i = 0; i < cols; ++i) {
                    float t = i / (cols - 1.f), flute = std::pow(std::abs(std::sin(t * kPi * 7)), .6f);
                    uint32_t a = fin.positions.size();
                    fin.positions.push_back(
                        {s * (.0025f + .0095f * flute * rows[j].y), .47f * (2 * t - 1), rows[j].x});
                    if (i + 1 == cols || j + 1 == rows.size())
                        continue;
                    if (s > 0)
                        fin.indices.insert(fin.indices.end(),
                                           {a, a + 1, a + cols + 1, a, a + cols + 1, a + cols});
                    else
                        fin.indices.insert(fin.indices.end(),
                                           {a, a + cols + 1, a + 1, a, a + cols, a + cols + 1});
                }
        geom_ops::compute_tangents(fin);
        geom_ops::append_mesh(p, fin);
        for (float s : sides) {
            p.box({0, s * .47f, 0}, {.004f, .006f, 1.03f}, fins, .001f);
            p.box({0, 0, s * 1.03f}, {.004f, .474f, .005f}, fins, .001f);
            p.rod({-.036f, 0, s * .93f}, {.036f, 0, s * .93f}, .062f, fins, 20);
        }
        uint32_t panel = prototype(std::move(p));

        Shop blower("Axial fan", fan);
        blower.lathe({}, {{.375f, 0}, {.40f, -.01f}, {.40f, .15f}, {.385f, .15f}, {.375f, 0}}, galv, 48);
        for (int k = 0; k < 4; ++k) {
            Vec3 e = radial(kHalfPi * k + kPi / 4);
            blower.bar(e * .06f + Z * .035f, e * .385f + Z * .035f, Z, .022f, .008f, galv);
            auto pitch = Mat4::rotation_z(kHalfPi * k + .2f) * Mat4::translation({.07f, 0, .085f}) *
                         Mat4::rotation_x(.55f);
            blower.prism(pitch,
                         {{0, -.035f},
                          {.12f, -.085f},
                          {.27f, -.10f},
                          {.29f, .03f},
                          {.25f, .085f},
                          {.1f, .06f},
                          {0, .035f}},
                         {.13f, -.01f}, .004f, fins);
        }
        blower.lathe({}, {{0, -.02f}, {.075f, -.01f}, {.08f, .1f}, {.07f, .125f}, {0, .135f}}, black, 24);
        CurveSet guard = wire("Fan guard", galv, fan);
        for (int k = 0; k < 9; ++k) {
            std::vector<Vec3> loop;
            float r = .075f + .038f * k;
            for (int i = 0; i <= 34; ++i)
                loop.push_back(radial(kTwoPi * i / 32) * r + Z * (.172f - .02f * std::pow(r / .4f, 3.f)));
            guard.add_strand(loop, std::vector<float>(loop.size(), .0021f));
        }
        for (int k = 0; k < 8; ++k) {
            Vec3 e = radial(kPi / 4 * k);
            guard.add_strand(
                {e * .06f + Z * .175f, e * .2f + Z * .173f, e * .33f + Z * .163f, e * .395f + Z * .15f},
                std::vector<float>(4, .003f));
        }
        Prototype rotor;
        rotor.name = blower.name;
        rotor.meshes.push_back(std::move(blower));
        rotor.curves.push_back(std::move(guard));
        uint32_t axial = prototype(std::move(rotor));

        Shop m("Radiator headers and fan frames", cooler);
        for (float sx : sides)
            for (float sy : sides) {
                float y = sy * .67f;
                for (float z : {.87f, 2.73f}) {
                    m.rod({sx * hx, y, z}, {sx * 3.36f, y, z}, .062f, fins, 24);
                    m.rod({sx * 3.36f, y, z}, {sx * 3.375f, y, z}, .085f, fins, 24);
                    for (float x : {2.14f, 2.235f, 2.255f, 2.33f})
                        m.rod({sx * x, y, z}, {sx * (x + .016f), y, z}, .112f, fins, 28);
                    // Butterfly valve between the flanges, with a locked lever.
                    m.rod({sx * 2.195f, y, z}, {sx * 2.195f, y, z + .15f}, .014f, galv, 10);
                    m.bar({sx * 2.195f, y, z + .15f}, {sx * 2.195f, y + .13f, z + .15f}, Z, .022f, .006f, galv);
                    for (int i = 0; i < 8; ++i)
                        fix(bolt,
                            Vec3{sx * 2.351f, y, z} +
                                (Y * std::cos(kPi * (i + .5f) / 4) + Z * std::sin(kPi * (i + .5f) / 4)) * .09f,
                            X * sx, .62f);
                }
                for (int k = 0; k < 13; ++k)
                    out.instances[panel].add(Mat4::translation({sx * (2.41f + .072f * k), y, 1.8f}));
                for (float z : {1.05f, 1.8f, 2.55f}) {
                    m.bar({sx * 2.36f, y + sy * .485f, z}, {sx * 3.33f, y + sy * .485f, z}, Y, .04f, .008f,
                          galv);
                    m.bar({sx * 2.36f, y - sy * .485f, z}, {sx * 3.33f, y - sy * .485f, z}, Y, .04f, .008f,
                          galv);
                }
                for (int k = 0; k < fans; ++k) {
                    Vec3 c{sx * 2.845f, sy * 1.17f, 1.34f + .92f * k};
                    Rng r(seed.child("rotor", k + 2 * (sx > 0) + 4 * (sy > 0)));
                    out.instances[axial].add(along(c, Y * sy) * Mat4::rotation_z(r.uniform() * kTwoPi));
                    for (float s : sides)
                        for (float t : sides) {
                            Vec3 q = c + X * (s * .43f) + Z * (t * .36f);
                            m.bar(q - X * (s * .16f) + Y * (sy * .03f), q + Y * (sy * .03f), Y, .035f, .006f,
                                  galv);
                            fix(bolt, q + Y * (sy * .035f), Y * sy, .7f);
                        }
                    m.box(c + Vec3{sx * .33f, sy * .05f, -.41f}, {.05f, .035f, .04f}, enamel, .008f);
                }
                if (fans)
                    for (float s : sides)
                        m.bar({sx * 2.845f + s * .43f, sy * 1.195f, .84f},
                              {sx * 2.845f + s * .43f, sy * 1.195f, 2.76f}, Y, .045f, .01f, galv);
            }
        out.meshes.push_back(std::move(m));
    }

    uint32_t condenser(const char* name, float turret, float length, float core, float rim, float pitch) {
        Shop m(name, bushing);
        float r = core * 1.75f;
        m.lathe({},
                {{r, -.12f},
                 {r, turret - .05f},
                 {r + .06f, turret - .05f},
                 {r + .06f, turret - .012f},
                 {core * 1.2f, turret - .012f}},
                enamel, 44);
        m.lathe({},
                {{r + .055f, turret - .008f},
                 {r + .055f, turret + .022f},
                 {core * 1.28f, turret + .03f},
                 {core * 1.24f, turret + .13f},
                 {core * 1.05f, turret + .15f}},
                galv, 44);
        m.lathe({}, sheds(turret + .14f, length, core, rim, pitch, .8f, .78f), brown, 36);
        float top = turret + .14f + length, c = core * .78f;
        m.lathe({},
                {{c * 1.14f, top - .03f},
                 {c * 1.2f, top + .01f},
                 {c * 1.2f, top + .17f},
                 {c * 1.05f, top + .215f},
                 {.034f, top + .225f},
                 {.026f, top + .36f},
                 {0, top + .362f}},
                bright, 36);
        m.box({0, 0, top + .33f}, {.045f, .012f, .06f}, bright, .003f);
        m.box({c * 1.2f, 0, top + .09f}, {.006f, .017f, .05f}, glass, .003f);
        uint32_t id = prototype(std::move(m));
        return id;
    }

    void insulation() {
        constexpr float hv = 1.92f, lv = 1.3f;
        uint32_t high = condenser("230 kV condenser bushing", .46f, hv, .135f, .245f, .068f);
        uint32_t low = condenser("115 kV condenser bushing", .38f, lv, .105f, .195f, .062f);

        auto column = [&](const char* name, float h, bool graded) {
            Shop m(name, arrester);
            m.lathe({}, {{.12f, 0}, {.12f, .022f}, {.07f, .026f}, {.066f, .09f}}, galv, 28);
            m.lathe({}, sheds(.09f, h, .055f, .108f, .046f, .74f), polymer, 32);
            m.lathe({},
                    {{.066f, .09f + h},
                     {.074f, .1f + h},
                     {.074f, .15f + h},
                     {.02f, .155f + h},
                     {.018f, .23f + h},
                     {0, .232f + h}},
                    bright, 28);
            if (graded) {
                std::vector<Vec3> hoop;
                for (int i = 0; i <= 40; ++i)
                    hoop.push_back(radial(kTwoPi * i / 40) * .235f + Z * (h - .1f));
                m.pipe(hoop, .014f, bright, .004f, 10);
                for (int i = 0; i < 3; ++i) {
                    Vec3 e = radial(kTwoPi * i / 3 + .4f);
                    m.pipe({e * .06f + Z * (h + .13f), e * .19f + Z * (h + .09f), e * .234f + Z * (h - .1f)},
                           .006f, bright, .05f, 8);
                }
            }
            return prototype(std::move(m));
        };
        uint32_t tall = column("192 kV station arrester", 1.55f, true),
                 brief = column("96 kV station arrester", .98f, false);

        Shop m("Arrester outriggers", arrester);
        CurveSet jump = wire("Bushing to arrester jumpers", bright, lead),
                 strap = wire("Arrester earth leads", copper, earth);
        for (float s : sides)
            for (int k = -1; k <= 1; ++k) {
                bool hvSide = s < 0;
                float x = 1.32f * k, rise = hvSide ? .46f + .14f + hv + .33f : .38f + .14f + lv + .33f;
                Vec3 tilt = normalize(Z + Y * (s * .23f) + X * (.05f * k));
                Vec3 at{x, s * .62f, lid + .06f};
                auto xf = along(at, tilt) * Mat4::rotation_z(hvSide ? .3f * k : .2f);
                out.instances[hvSide ? high : low].add(xf);
                ring(along(at, tilt), hvSide ? .27f : .215f, (hvSide ? .46f : .38f) + .024f, 12);
                Vec3 base{x, s * (hy + .55f), 2.72f};
                for (float w : sides) {
                    m.beam({x + w * .1f, s * (hy - .02f), 2.68f}, {x + w * .1f, s * (hy + .71f), 2.68f}, Z,
                           .08f, .05f, galv, .007f, .006f);
                    m.bar({x + w * .1f, s * (hy + .06f), 2.27f}, {x + w * .1f, s * (hy + .6f), 2.64f}, X, .05f,
                          .008f, galv);
                }
                m.box(base + Z * .008f, {.16f, .15f, .007f}, galv);
                ring(Mat4::translation(base + Z * .015f), .1f, .024f, 4);
                out.instances[hvSide ? tall : brief].add(Mat4::translation(base + Z * .015f));
                Vec3 cap = at + tilt * rise, end = base + Z * ((hvSide ? 1.55f : .98f) + .22f);
                Vec3 mid = lerp(cap, end, .5f) + Y * (s * .28f) + Z * .12f;
                jump.add_strand({cap, cap, cap + Y * (s * .14f) + Z * .05f, mid,
                                 end + Y * (s * .09f) + Z * .22f, end + Z * .05f, end, end},
                                std::vector<float>(8, .0155f));
                for (Vec3 q : {cap, end}) {
                    m.box(q, {.034f, .03f, .045f}, bright, .006f);
                    fix(bolt, q + Y * (s * .03f), Y * s, .7f);
                }
                Vec3 g = base + Vec3{.13f, 0, .02f};
                Vec3 wall{x + .2f, s * (hy + .13f), 2.3f};
                strap.add_strand({g,
                                  g,
                                  g - Z * .1f,
                                  wall + Z * .1f,
                                  wall,
                                  {x + .2f, s * (hy + .02f), 1.4f},
                                  {x + .2f, s * (hy + .02f), .5f},
                                  {x + .2f, s * (hy + .12f), .33f},
                                  {x + .2f, s * (hy + .5f), .05f}},
                                 std::vector<float>(9, .0055f));
                m.box({x + .2f, s * (hy + .1f), 1.52f}, {.05f, .045f, .075f}, enamel, .01f);
                m.rod({x + .2f, s * (hy + .145f), 1.53f}, {x + .2f, s * (hy + .15f), 1.53f}, .032f, white, 20);
            }
        out.meshes.push_back(std::move(m));
        out.curves.push_back(std::move(jump));
        out.curves.push_back(std::move(strap));
    }

    void conservator() {
        Shop m("Conservator, relay and breather", vessel);
        constexpr float r = .41f, half = 1.22f, z = 4.38f, x = 2.74f;
        std::vector<Vec2> shell{{0, -half - .115f}};
        for (int k = 1; k <= 8; ++k)
            shell.push_back({r * std::sin(k * kPi / 16), -half - .115f * std::cos(k * kPi / 16)});
        for (float t : {-.52f, .02f, .55f})
            shell.insert(shell.end(), {{r, half * t - .012f}, {r + .004f, half * t}, {r, half * t + .012f}});
        for (int k = 8; k >= 0; --k)
            shell.push_back({r * std::sin(k * kPi / 16), half + .115f * std::cos(k * kPi / 16)});
        auto at = Mat4::from_basis(Z, X, Y, {x, 0, z});
        m.lathe(at, shell, enamel, 64);
        for (float s : sides)
            m.lathe(at,
                    {{r - .01f, s * half - .012f},
                     {r + .035f, s * half - .012f},
                     {r + .035f, s * half + .012f},
                     {r - .01f, s * half + .012f}},
                    enamel, 64);
        for (float y : {-.74f, .74f}) {
            float deck = z - r - .1f;
            m.beam({1.93f, y, lid + .03f}, {1.93f, y, deck}, X, .13f, .1f, enamel);
            m.beam({1.86f, y, deck + .05f}, {x + .36f, y, deck + .05f}, Z, .12f, .1f, enamel);
            m.beam({1.95f, y, lid + .22f}, {x + .15f, y, deck}, Z, .08f, .08f, enamel, .008f, .007f);
            m.box({1.93f, y, lid + .045f}, {.1f, .1f, .011f}, enamel);
            // Saddle follows the barrel for eighty degrees.
            for (int k = -4; k < 4; ++k) {
                auto edge = [&](int j) {
                    float a = j * .175f;
                    return Vec3{x + r * std::sin(a), y, z - r * std::cos(a)};
                };
                m.bar(edge(k), edge(k + 1), normalize(Vec3{x, y, z} - edge(k)), .13f, .014f, enamel);
            }
            for (float s : sides) {
                m.bar({x + s * .24f, y, deck + .1f}, {x + s * .24f, y, z - .33f}, X, .1f, .012f, enamel);
                fix(bolt, {x + s * .3f, y + .03f, deck + .112f}, Z);
            }
        }
        // Rising oil line with a gas relay between isolating flanges.
        m.pipe({{1.62f, 0, lid + .02f}, {1.62f, 0, 3.5f}, {x - .12f, 0, 3.62f}, {x - .12f, 0, z - r + .03f}},
               .042f, enamel, .12f, 20);
        Vec3 run = normalize(Vec3{x - 1.74f, 0, .12f}), relay{2.13f, 0, 3.555f};
        m.box(relay, {.095f, .075f, .085f}, enamel, .02f, Mat4::rotation_y(-.12f));
        m.box(relay + Z * .1f, {.05f, .045f, .03f}, enamel, .01f);
        m.box(relay + Y * .076f, {.04f, .004f, .035f}, glass, .002f);
        for (float t : {-.16f, -.13f, .13f, .16f})
            m.rod(relay + run * t, relay + run * (t + .018f), .082f, enamel, 24);
        m.rod({1.62f, 0, lid + .03f}, {1.62f, 0, lid + .052f}, .1f, enamel, 24);
        // Breather drops to working height beside the tank corner.
        m.pipe({{x, .95f, z + r - .03f},
                {x, .95f, z + .55f},
                {x, 1.45f, z + .55f},
                {x, 1.45f, 3.3f},
                {2.2f, 1.45f, 3.05f},
                {2.2f, 1.45f, 1.62f}},
               .019f, galv, .1f, 12);
        for (float h : {3.02f, 1.9f})
            m.bar({2.2f, 1.25f, h}, {2.2f, 1.45f, h}, Z, .03f, .006f, galv);
        m.lathe(Mat4::translation({2.2f, 1.45f, 1.27f}), {{0, 0}, {.05f, .005f}, {.062f, .03f}, {.062f, .06f}},
                galv, 24);
        m.rod({2.2f, 1.45f, 1.33f}, {2.2f, 1.45f, 1.56f}, .055f, gel, 28);
        m.lathe(Mat4::translation({2.2f, 1.45f, 1.56f}),
                {{.064f, 0}, {.064f, .025f}, {.03f, .05f}, {.019f, .09f}}, galv, 24);
        // Magnetic level gauge on the near head.
        Vec3 dial{x, half + .1f, z + .02f};
        m.rod(dial, dial + Y * .05f, .115f, black, 36);
        m.rod(dial + Y * .05f, dial + Y * .053f, .1f, white, 36);
        m.bar(dial + Vec3{-.01f, .056f, -.02f}, dial + Vec3{.055f, .056f, .055f}, Y, .012f, .002f, red);
        m.pipe({{x + .1f, half + .06f, z - .3f},
                {x + .1f, half + .17f, z - .32f},
                {x + .1f, half + .17f, z - .62f}},
               .018f, galv, .05f, 12);
        m.rod({x + .1f, half + .17f, z - .66f}, {x + .1f, half + .17f, z - .6f}, .032f, red, 14);
        out.meshes.push_back(std::move(m));
    }

    void label(Shop& m, Vec3 p, float w, float h, Mat heading) {
        m.box(p, {w, .003f, h}, white, .001f);
        m.box(p + Vec3{0, .0035f, h * .62f}, {w * .93f, .001f, h * .3f}, heading, .0005f);
        for (int i = 0; i < 4; ++i) {
            Rng r(seed.child("lettering", i + int(p.x * 100 + 500)));
            float half = w * r.range(.45f, .85f);
            m.box(p + Vec3{0, .0035f, h * (.14f - .25f * i)}, {half, .001f, h * .055f}, black, .0004f);
        }
    }

    void controls() {
        Shop m("Control cabinet", cubicle);
        constexpr float front = 1.86f, back = 1.42f, low = .86f, high = 2.5f, w = .68f;
        float cy = (front + back) * .5f, cz = (low + high) * .5f;
        m.plate({0, cy, cz}, {w, (front - back) * .5f, (high - low) * .5f}, enamel, .11f);
        m.box({0, cy + .02f, high + .018f}, {w + .045f, (front - back) * .5f + .055f, .018f}, enamel, .008f);
        for (float s : sides) {
            m.box({s * .342f, front + .012f, cz}, {.332f, .013f, .79f}, enamel, .008f);
            for (float z : {low + .22f, cz, high - .22f})
                m.rod({s * .678f, front + .018f, z - .05f}, {s * .678f, front + .018f, z + .05f}, .011f, galv,
                      10);
            for (int k = 0; k < 7; ++k)
                m.box({s * .36f, front + .03f, low + .13f + .026f * k}, {.13f, .009f, .008f}, enamel, .003f,
                      Mat4::rotation_x(.5f));
            for (float z : {1.05f, 2.3f})
                m.box({s * .4f, (hy + back) * .5f, z}, {.04f, (back - hy) * .5f + .01f, .05f}, enamel);
        }
        m.box({.045f, front + .034f, cz}, {.016f, .01f, .085f}, black, .004f);
        m.bar({.045f, front + .058f, cz - .015f}, {.045f, front + .058f, cz + .13f}, Y, .022f, .012f, bright);
        m.box({.045f, front + .045f, cz - .07f}, {.018f, .012f, .022f}, copper, .005f);
        m.box({-.36f, front + .028f, 2.12f}, {.15f, .006f, .11f}, black, .004f);
        m.box({-.36f, front + .035f, 2.12f}, {.13f, .003f, .09f}, glass, .001f);
        label(m, {.38f, front + .029f, 2.12f}, .125f, .09f, red);
        label(m, {.38f, front + .029f, 1.62f}, .1f, .05f, black);
        for (int k = 0; k < 5; ++k) {
            float x = -.4f + .2f * k;
            m.pipe({{x, cy, low + .02f}, {x, cy, .5f}, {x, cy + .1f, .02f}, {x, cy + .1f, -.25f}},
                   k % 2 ? .03f : .022f, galv, .1f, 14);
            m.rod({x, cy, low - .035f}, {x, cy, low}, k % 2 ? .042f : .034f, galv, 6);
        }
        for (float s : sides) {
            m.pipe({{s * .6f, cy - .08f, high},
                    {s * .6f, cy - .08f, 2.82f},
                    {s * .6f, 1.4f, 2.96f},
                    {s * .6f, 1.4f, lid + .12f},
                    {s * .6f, 1.02f, lid + .12f},
                    {s * 1.7f, 1.02f, lid + .12f},
                    {s * 1.95f, 1.02f, lid + .12f}},
                   .021f, galv, .09f, 12);
            m.box({s * 1.98f, 1.02f, lid + .11f}, {.07f, .06f, .055f}, enamel, .01f);
            // Fan feeders drop from the lid tray down each bank.
            m.pipe({{s * 2.0f, 1.05f, lid + .13f},
                    {s * 2.3f, 1.05f, lid + .13f},
                    {s * 2.38f, 1.22f, 2.9f},
                    {s * 2.38f, 1.22f, .95f}},
                   .012f, galv, .1f, 10);
        }
        // Winding and oil temperature dials with capillaries to the lid wells.
        for (int k = 0; k < 2; ++k) {
            Vec3 p{-1.24f - .3f * k, hy + .15f, 1.9f};
            m.box(p - Y * .08f, {.05f, .08f, .05f}, enamel);
            m.rod(p, p + Y * .05f, .105f, black, 32);
            m.rod(p + Y * .05f, p + Y * .053f, .09f, white, 32);
            m.bar(p + Vec3{0, .056f, -.01f}, p + Vec3{.05f - .07f * k, .056f, .05f}, Y, .009f, .002f, red);
            m.pipe({p + Z * .1f,
                    p + Z * .6f,
                    {p.x, 1.42f, 3.0f},
                    {p.x, 1.42f, lid + .08f},
                    {p.x, 1.1f, lid + .08f}},
                   .007f, black, .08f, 8);
        }
        m.box({-1.24f, hy + .115f, 1.36f}, {.19f, .012f, .15f}, enamel);
        m.box({-1.24f, hy + .129f, 1.36f}, {.17f, .003f, .13f}, bright, .001f);
        for (int k = 0; k < 6; ++k)
            m.box({-1.24f - (k % 2) * .02f, hy + .1325f, 1.45f - .034f * k},
                  {.14f - .02f * (k % 3), .0008f, .005f}, black, .0002f);
        label(m, {1.24f, hy + .118f, 1.6f}, .15f, .1f, red);
        m.box({1.24f, hy + .06f, 1.6f}, {.07f, .055f, .07f}, enamel);

        // On-load tap changer compartment on the high side.
        m.default_part = tank;
        m.plate({0, -hy - .3f, 1.66f}, {.86f, .26f, .82f}, enamel, .12f);
        m.box({0, -hy - .57f, 1.66f}, {.9f, .018f, .86f}, enamel, .006f);
        m.box({0, -hy - .6f, 1.66f}, {.83f, .016f, .79f}, enamel, .012f);
        for (float s : sides) {
            for (int i = 0; i < 9; ++i) {
                fix(bolt, {s * .865f, -hy - .588f, 1.66f + .8f * (i / 4.f - 1)}, -Y, .8f);
                fix(bolt, {.8f * (i / 4.f - 1), -hy - .588f, 1.66f + s * .825f}, -Y, .8f);
            }
        }
        m.box({-.4f, -hy - .619f, 1.95f}, {.14f, .006f, .1f}, glass, .003f);
        m.box({.42f, -hy - .619f, 1.95f}, {.1f, .004f, .07f}, bright, .001f);
        m.default_part = fitting;

        // Fixed ladder up to the lid.
        for (float s : sides) {
            m.bar({1.72f + s * .2f, hy + .32f, .36f}, {1.72f + s * .2f, hy + .32f, lid + .95f}, Y, .05f, .012f,
                  galv);
            for (float z : {.95f, 2.9f})
                m.bar({1.72f + s * .2f, hy, z}, {1.72f + s * .2f, hy + .32f, z}, Z, .04f, .008f, galv);
        }
        for (float z = .6f; z < lid; z += .3f)
            m.rod({1.53f, hy + .32f, z}, {1.91f, hy + .32f, z}, .011f, galv, 10);
        m.box({1.72f, hy + .345f, 1.75f}, {.21f, .006f, .55f}, galv, .003f);

        // Drain, filter and sampling valves.
        for (auto [px, pz, s] : {std::array{-1.86f, .66f, 1.f}, std::array{1.05f, .66f, 1.f},
                                 std::array{-1.5f, 2.85f, -1.f}, std::array{1.4f, .66f, -1.f}}) {
            Vec3 p{px, s * hy, pz}, d = Y * s;
            m.rod(p, p + d * .34f, .04f, enamel, 20);
            for (float t : {.09f, .11f, .24f, .32f})
                m.rod(p + d * t, p + d * (t + .016f), .078f, enamel, 22);
            m.lathe(Mat4::translation(p + d * .18f),
                    {{.05f, -.06f},
                     {.062f, 0},
                     {.05f, .06f},
                     {.03f, .09f},
                     {.022f, .15f},
                     {.008f, .16f},
                     {.008f, .23f}},
                    enamel, 20);
            std::vector<Vec3> wheel;
            for (int i = 0; i <= 20; ++i)
                wheel.push_back(p + d * .18f + radial(kTwoPi * i / 20) * .07f + Z * .2f);
            m.pipe(wheel, .008f, red, .004f, 8);
            for (int i = 0; i < 3; ++i)
                m.rod(p + d * .18f + Z * .2f, p + d * .18f + radial(kTwoPi * i / 3) * .07f + Z * .2f, .005f,
                      red, 6);
            m.rod(p + d * .34f, p + d * .36f, .078f, galv, 22);
        }
        out.meshes.push_back(std::move(m));
    }

    void foundation() {
        Shop slab("Transformer plinth", pad);
        slab.plate({0, 0, -.12f}, {hx + .42f, hy + .22f, .43f}, cement, .09f);
        cast(std::move(slab), {.036f, .029f, .022f}, [&](Vec3 p) {
            float leak = 0;
            for (Vec2 q :
                 {Vec2{-1.86f, hy + .22f}, Vec2{1.05f, hy + .2f}, Vec2{1.4f, -hy - .2f}, Vec2{2.3f, .6f}})
                leak = std::max(
                    leak, smoothstep(.55f, .05f, length(Vec2{p.x, p.y} - q) + .4f * fbm(p * 3 + offset, 3)));
            return .8f * env.age * leak +
                   .25f * smoothstep(.31f, .24f, p.z) * smoothstep(.1f, .5f, value_noise(p * Vec3{9, 9, 1}));
        });
        Shop wall("Oil containment curb", pad);
        for (float s : sides) {
            wall.plate({0, s * by, -.13f}, {bx + curb, curb, .43f}, cement, .09f);
            wall.plate({s * bx, 0, -.13f}, {curb, by - curb, .43f}, cement, .09f);
        }
        cast(std::move(wall), {.09f, .083f, .068f}, [&](Vec3 p) {
            return .3f * smoothstep(.45f, .8f, value_noise(p * Vec3{4, 4, .8f} + offset)) * env.weathering;
        });
        Shop m("Sump grate and earth tails", pad);
        Vec3 sump{-3.62f, 2.32f, .1f};
        for (float s : sides) {
            m.box(sump + X * (s * .33f), {.03f, .36f, .06f}, galv);
            m.box(sump + Y * (s * .33f), {.33f, .03f, .06f}, galv);
        }
        for (int k = -9; k <= 9; ++k)
            m.box(sump + X * (k * .032f), {.003f, .31f, .02f}, galv, .001f);
        for (int k = -3; k <= 3; ++k)
            m.box(sump + Y * (k * .09f) + Z * .012f, {.31f, .004f, .007f}, galv, .001f);
        m.box(sump - Z * .09f, {.3f, .3f, .02f}, black);
        m.default_part = earth;
        for (float s : sides) {
            Vec3 p{s * (hx + .02f), s * (hy + .1f), .56f};
            m.box(p, {.05f, .02f, .04f}, copper);
            m.bar(p, p + Z * -.25f, Y, .05f, .006f, copper);
            m.bar(p + Vec3{0, 0, -.25f}, p + Vec3{s * .42f, s * .16f, -.265f}, Z, .05f, .006f, copper);
            m.bar(p + Vec3{s * .42f, s * .16f, -.265f}, p + Vec3{s * .42f, s * .16f, -.6f}, X, .05f, .006f,
                  copper);
        }
        out.meshes.push_back(std::move(m));
    }

    void surroundings(float margin) {
        Vec2 reach{bx + curb + margin, by + curb + margin};
        auto outside = [&](Vec3 p) { return rounded(p, reach, 1.4f) + .55f * fbm(p * .55f + offset, 3); };
        base("Compacted limestone yard", reach + Vec2(1), .18f, {.235f, .225f, .2f}, stone, rock, outside);
        std::vector<uint32_t> tile, cobble, tuft;
        for (int i = 0; i < 3; ++i)
            tile.push_back(
                stones("Crushed limestone", i, 560, 1, .009f, .026f, {.3f, .29f, .265f}, stone, rock));
        for (int i = 0; i < 2; ++i)
            cobble.push_back(
                stones("Containment ballast", i, 300, .8f, .02f, .046f, {.255f, .245f, .225f}, stone, rock));
        for (int i = 0; i < 5; ++i)
            tuft.push_back(sward(i, 1100, 1, .17f, greenness(), grass));
        spread(tile, reach, .74f, .002f,
               [&](Vec3 p) { return outside(p) > -.25f || rounded(p, {bx + curb, by + curb}, 0) < -.6f; });
        spread(cobble, {bx, by}, .5f, .045f,
               [&](Vec3 p) { return rounded(p, {bx - curb - .28f, by - curb - .28f}, 0) > 0; });
        meadow(tuft, 9000, 34, outside);
    }

    void build(float margin) {
        auto& h = out.terrain_hint;
        h.preferred_target_z = 2.6f;
        h.preferred_camera_dist = 11;
        h.patch_radius = 48;
        h.slope_deg = 0;
        h.relief_amplitude = .12f;
        h.ground_material = mat_id(B::MossLichen);
        h.accent_material = mat_id(B::GravelRoad);
        h.accent_radius = bx + margin;
        h.scatter_grass = false;
        CutoutVolume cut;
        cut.center = {0, 0, 0};
        cut.half_extents = {bx + margin, by + margin, 2};
        cut.target_z = -.05f;
        cut.blend_width = 3;
        cut.surface_material = mat_id(B::GravelRoad);
        out.cutouts.push_back(cut);
        vesselShell();
        radiators();
        insulation();
        conservator();
        controls();
        foundation();
        weather();
        // Frame the equipment and its curb. Yard stone and grass spill beyond it.
        out.bounds = geom_ops::compute_asset_bounds(out);
        surroundings(margin);
        compact();
        out.estimated_mass_kg = 168000;
    }
};

bool generate(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out = {};
    out.asset_name = "substation_power_transformer";
    out.category = "structure.utility";
    Transformer(out, seed, params, env).build(clampf(params.get_float("yard_margin", 4), 1, 6));
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("substation_power_transformer", "structure.utility",
                    "230 kV autotransformer with radiators, conservator and bushings in a curbed oil basin",
                    generate)
