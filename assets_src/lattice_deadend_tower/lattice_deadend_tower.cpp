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
};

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

using Ring = std::array<Vec3, 4>;

// Circuits run along X and the arms reach out along Y.
struct DeadEnd : Site {
    PartId legs = out.register_part("Double-angle leg chords", "pylon.chord");
    PartId lattice = out.register_part("Web bracing and diaphragms", "pylon.lattice");
    PartId arm = out.register_part("Dead-end crossarms", "pylon.crossarm");
    PartId peak = out.register_part("Shield wire peaks", "pylon.earth_peak");
    PartId joint = out.register_part("Gussets, splices and bolts", "pylon.joint");
    PartId access = out.register_part("Step bolts and climbing guard", "pylon.access");
    PartId sign = out.register_part("Danger and structure plates", "pylon.sign");
    PartId pier = out.register_part("Drilled concrete piers", "pylon.foundation");
    PartId earth = out.register_part("Counterpoise tails", "pylon.ground");
    PartId string_ = out.register_part("Strain insulator strings", "power.insulator");
    PartId rig = out.register_part("Yokes, clamps and dampers", "power.hardware");
    PartId phase = out.register_part("Phase conductors", "power.conductor");
    PartId jumper = out.register_part("Jumper loops", "power.jumper");
    PartId shield = out.register_part("Shield wires", "power.earth_wire");
    PartId rock = out.register_part("Crushed stone", "terrain.gravel");
    PartId grass = out.register_part("Right-of-way grass", "vegetation.grass");
    Shop frame{"Rolled steelwork", lattice}, fittings{"Plates and line hardware", rig};
    Mat zincNew, zincOld, dull, alloy, porcelain, copper, white, red, black, cement, stone, rust;
    uint32_t bolt, step, disc, damper, spacer;
    float h, k, foot, turn, span;

    DeadEnd(AssetGeometry& asset, Seed root, const AssetParams& params, const EnvState& state)
        : Site(asset, root, state) {
        h = clampf(params.get_float("height", 34), 24, 48);
        k = h / 34;
        foot = 4.5f * k;
        turn = deg_to_rad(clampf(params.get_float("line_angle_deg", 24), 0, 70)) * .5f;
        span = clampf(params.get_float("span_m", 70), 5, 400);
        float fade = env.age * env.weathering;
        zincNew = zinc("deadend_zinc_bright", lerpf(.41f, .31f, fade), .42f + .12f * fade, .62f);
        zincOld = zinc("deadend_zinc_patina", lerpf(.33f, .235f, fade), .5f + .12f * fade, .5f);
        dull = zinc("deadend_forged_fittings", .2f, .5f, .6f);
        alloy = zinc("deadend_aluminum", lerpf(.5f, .36f, fade), .42f, .8f);
        rust = mat_id(B::RustedSteel);
        porcelain =
            finish("deadend_brown_glaze", B::DefaultNeutral, {.088f, .026f, .014f}, .13f, .17f, 0, .75f);
        copper = finish("deadend_oxidized_copper", B::GalvanizedSteel, {.23f, .115f, .06f}, .4f, .5f, .6f);
        white = finish("deadend_label_white", B::DefaultNeutral, {.63f, .63f, .59f}, .68f, .4f);
        red = finish("deadend_label_red", B::DefaultNeutral, {.42f, .021f, .016f}, .5f, .4f);
        black = finish("deadend_label_black", B::DefaultNeutral, {.014f, .014f, .014f}, .03f, .45f);
        cement = finish("deadend_cast_concrete", B::LimeMortar, {.262f, .249f, .222f}, .29f, .84f);
        stone = finish("deadend_crushed_stone", B::GravelRoad, {.24f, .225f, .195f}, .3f, .88f);
        bolt = hexbolt(dull, joint);
        hardware();
    }

    void hardware() {
        Shop s("Step bolt", access);
        s.rod({}, X * .165f, .0085f, dull, 10);
        s.rod(X * .165f, X * .177f, .0165f, dull, 10);
        s.rod(X * .004f, X * .016f, .016f, dull, 6);
        step = prototype(std::move(s));
        Shop d("Cap and pin disc", string_);
        d.lathe({},
                {{.04f, -.03f},
                 {.062f, -.054f},
                 {.07f, -.022f},
                 {.088f, -.052f},
                 {.097f, -.018f},
                 {.118f, -.036f},
                 {.135f, -.03f},
                 {.137f, -.017f},
                 {.095f, .017f},
                 {.054f, .034f}},
                porcelain, 30);
        d.lathe({}, {{.054f, .028f}, {.055f, .048f}, {.041f, .082f}, {.027f, .09f}, {.022f, .125f}, {0, .127f}},
                dull, 18);
        d.rod(-Z * .066f, -Z * .01f, .012f, dull, 8);
        disc = prototype(std::move(d));
        Shop v("Stockbridge damper", rig);
        v.box(-Z * .04f, {.02f, .02f, .06f}, alloy, .008f);
        v.rod(-X * .2f - Z * .1f, X * .2f - Z * .1f, .007f, dull, 8);
        for (float t : sides)
            v.lathe(along(X * (t * .13f) - Z * .1f, X * t),
                    {{.018f, 0}, {.036f, .03f}, {.038f, .1f}, {.028f, .115f}, {0, .118f}}, dull, 16);
        damper = prototype(std::move(v));
        Shop b("Twin bundle spacer", rig);
        for (float t : sides) {
            b.rod(Y * (t * .228f) - X * .035f, Y * (t * .228f) + X * .035f, .03f, alloy, 14);
            b.rod(Y * (t * .2f), {}, .015f, alloy, 10);
        }
        spacer = prototype(std::move(b));
    }

    Mat steel(Vec3 a, Vec3 b) const { return value_noise((a + b) * 1.7f + offset) > .5f ? zincNew : zincOld; }

    void single(Vec3 a, Vec3 b, float w, Vec3 out_, PartId part) {
        // One flange lies on the face, the other turns inwards.
        Vec3 d = normalize(b - a), u = normalize(cross(out_, d));
        frame.default_part = part;
        frame.angle(a - u * (w * .4f), b - u * (w * .4f), w, w * .1f, u, -out_, steel(a, b));
    }

    // Back-to-back pair on a gusset thickness, stitched at intervals.
    void twin(Vec3 a, Vec3 b, float w, Vec3 out_, PartId part) {
        Vec3 d = normalize(b - a), u = normalize(cross(out_, d));
        frame.default_part = part;
        Mat m = steel(a, b);
        for (float s : sides)
            frame.angle(a + u * (s * .007f), b + u * (s * .007f), w, w * .1f, u * s, -out_, m);
        float len = length(b - a);
        int n = int(len / 1.1f);
        for (int i = 1; i < n; ++i)
            fix(bolt, lerp(a, b, float(i) / n) + u * (.45f * w), out_, .8f);
    }

    // Four angles in cruciform make the leg.
    void chord(Vec3 a, Vec3 b, float w, Vec3 u, Vec3 v) {
        frame.default_part = legs;
        Mat m = steel(a, b);
        float g = .008f, t = w * .1f;
        Vec3 c = (u + v) * g;
        frame.angle(a + c, b + c, w, t, u, v, m);
        frame.angle(a - c, b - c, w, t, -u, -v, m);
        frame.default_part = joint;
        float len = length(b - a);
        Vec3 d = (b - a) / len;
        for (float s = .7f; s < len - .4f; s += 1.05f) {
            Vec3 p = a + d * s;
            for (Vec3 e : {u, v}) {
                Vec3 n = cross(e, d);
                frame.bar(p - e * (w * .85f), p + e * (w * .85f), n, .09f, .012f, m);
                for (float t2 : sides)
                    fix(bolt, p + e * (t2 * w * .55f) + n * .02f, n, .8f);
            }
        }
    }

    void gusset(Vec3 p, Vec3 across, Vec3 rise, Vec3 n, float size) {
        fittings.default_part = joint;
        auto at = Mat4::from_basis(across, rise, cross(across, rise), p + n * .004f);
        fittings.prism(at,
                       {{-.1f * size, -.75f * size},
                        {.62f * size, -.75f * size},
                        {size, -.3f * size},
                        {size, .3f * size},
                        {.62f * size, .75f * size},
                        {-.1f * size, .75f * size}},
                       {.3f * size, 0}, .012f, steel(p, across));
        Vec3 face = p + n * .017f;
        for (float y : {-.55f, -.2f, .2f, .55f})
            for (float x : {.12f, .44f, .76f})
                if (x < .7f || std::abs(y) < .3f)
                    fix(bolt, face + across * (x * size) + rise * (y * size), n);
    }

    static Ring level(float z, float r) { return {{{r, r, z}, {-r, r, z}, {-r, -r, z}, {r, -r, z}}}; }

    void panel(const Ring& a, const Ring& b, float w, int style, bool floor) {
        for (int i = 0; i < 4; ++i) {
            int j = (i + 1) % 4;
            Vec3 u = normalize(a[j] - a[i]), v = normalize(a[(i + 3) % 4] - a[i]);
            chord(a[i], b[i], w, u, v);
            Vec3 n = normalize(cross(u, b[i] - a[i])), rise = normalize(cross(n, u));
            float brace = w * .62f, plate = style ? 2.5f * w : 2.9f * w;
            for (int end : {i, j}) {
                Vec3 e = end == i ? u : -u;
                gusset(b[end], e, normalize(b[end] - a[end]), n, plate);
            }
            twin(b[i], b[j], brace, n, lattice);
            if (style == 0) {
                // Portal panel with hip bracing and redundants to steady the legs.
                Vec3 top = (b[i] + b[j]) * .5f;
                gusset(top - u * .02f, u, rise, n, plate * .8f);
                gusset(top + u * .02f, -u, rise, n, plate * .8f);
                for (int e : {i, j}) {
                    twin(a[e], top, brace * 1.1f, n, lattice);
                    Vec3 last = b[e];
                    for (float t : {.34f, .67f}) {
                        Vec3 leg = lerp(a[e], b[e], t), web = lerp(a[e], top, t);
                        single(leg, web, brace * .62f, n, lattice);
                        single(web, lerp(a[e], b[e], t + .33f), brace * .62f, n, lattice);
                        fix(bolt, web + n * .02f, n);
                        fix(bolt, leg + n * .02f + (web - leg) * .08f, n);
                        last = web;
                    }
                    single(last, lerp(b[e], top, .5f), brace * .62f, n, lattice);
                }
            } else {
                twin(a[i], b[j], brace, n, lattice);
                twin(a[j], b[i], brace, n, lattice);
                float wa = length(a[j] - a[i]), wb = length(b[j] - b[i]);
                Vec3 mid = lerp(a[i], b[j], wa / (wa + wb));
                fittings.default_part = joint;
                fittings.box(mid + n * .008f, {.75f * w, 1.0f * w, .006f}, steel(mid, mid), .002f,
                             Mat4::from_basis(u, rise, n, {}));
                for (float s : sides)
                    for (float t : sides)
                        fix(bolt, mid + n * .016f + u * (s * .4f * w) + rise * (t * .55f * w), n);
                if (style == 1)
                    for (int e : {i, j}) {
                        single(lerp(a[e], b[e], .5f), mid, brace * .6f, n, lattice);
                        int o = e == i ? j : i;
                        single(lerp(a[e], b[e], .25f), lerp(a[e], b[o], .25f), brace * .55f, n, lattice);
                    }
            }
            if (floor && i < 2)
                twin(b[i], b[i + 2], brace * .9f, i ? Z : -Z, lattice);
            if (floor)
                single((b[i] + b[j]) * .5f, (b[j] + b[(j + 1) % 4]) * .5f, brace * .7f, Z, lattice);
        }
    }

    void foundation(Vec3 leg, Vec3 up) {
        Shop c("Drilled pier", pier);
        Vec3 p = leg * Vec3{1, 1, 0};
        constexpr float r = .72f;
        std::vector<Vec2> side{{r, -1.4f}, {r, -.2f}};
        for (int i = 0; i <= 8; ++i)
            side.push_back({r, -.12f + .068f * i});
        side.insert(side.end(), {{r - .035f, .462f}, {.55f, .468f}, {.3f, .474f}, {0, .476f}});
        c.lathe(Mat4::translation(p), side, cement, 72);
        cast(std::move(c), {.16f, .066f, .026f}, [&](Vec3 q) {
            float a = std::atan2(q.y - p.y, q.x - p.x);
            float run = smoothstep(.62f, .9f, value_noise(Vec3{a * 3.4f, p.x, p.y} + offset));
            return env.age * env.weathering * run * smoothstep(-.1f, .5f, q.z);
        });
        // Stub angle cast into the pier, with heavy base plate and anchors.
        fittings.default_part = pier;
        fittings.box(p + Z * .488f, {.36f, .36f, .024f}, zincOld, .005f);
        for (float x : sides)
            for (float y : sides) {
                Vec3 q = p + Vec3{x * .28f, y * .28f, .51f};
                fittings.rod(q - Z * .06f, q + Z * .16f, .021f, dull, 14);
                fix(bolt, q, Z, 2.1f);
                fix(bolt, q + Z * .045f, Z, 1.9f);
            }
        for (Vec3 e : {X, Y}) {
            Vec3 in = e * -std::copysign(1.f, dot(p, e));
            for (float s : sides)
                fittings.prism(
                    Mat4::from_basis(in * s, Z, cross(in * s, Z), p + Z * .51f - cross(in * s, Z) * .009f),
                    {{0, 0}, {.33f, 0}, {.33f, .04f}, {.17f, .46f}, {0, .46f}}, {.12f, .15f}, .018f, zincOld);
        }
        fittings.default_part = earth;
        Vec3 o = X * std::copysign(1.f, p.x);
        Vec3 g = leg + up * .55f + o * .06f;
        fittings.box(g, {.012f, .035f, .035f}, copper, .003f);
        fittings.pipe(
            {g + o * .01f, p + o * .5f + Z * .56f, p + o * (r + .02f) + Z * .42f, p + o * (r + .02f) - Z * .3f},
            .008f, copper, .09f, 8);
    }

    static Vec3 swing(float side, float turn, float dip) {
        return normalize(Vec3{side * std::cos(turn), -std::sin(turn), -dip});
    }

    // Twin strain set between arm and conductor bundle. Returns the clamp.
    Vec3 strain(Vec3 root, Vec3 d, int id) {
        Vec3 across = normalize(cross(Z, d)), up = cross(d, across);
        auto turned = Mat4::from_basis(d, across, up, {});
        Shop& m = fittings;
        m.default_part = rig;
        for (float s : sides)
            m.box(root + d * .06f + across * (s * .03f), {.1f, .008f, .04f}, dull, .004f, turned);
        m.rod(root + d * .1f - across * .06f, root + d * .1f + across * .06f, .018f, dull, 12);
        m.bar(root + d * .1f, root + d * .42f, up, .06f, .022f, dull);
        constexpr float half = .23f, pitch = .165f;
        constexpr int count = 15;
        auto yoke = [&](Vec3 at, float s) {
            auto f = Mat4::from_basis(d * s, across, cross(d * s, across), at - cross(d * s, across) * .009f);
            m.prism(f,
                    {{-.06f, -.06f},
                     {.17f, -half - .05f},
                     {.25f, -half - .04f},
                     {.25f, half + .04f},
                     {.17f, half + .05f},
                     {-.06f, .06f}},
                    {.14f, 0}, .018f, dull);
        };
        yoke(root + d * .42f, 1);
        Vec3 first = root + d * .8f, last = first + d * ((count - 1) * pitch);
        for (float s : sides) {
            m.rod(root + d * .62f + across * (s * half), first - d * .1f + across * (s * half), .016f, dull,
                  10);
            for (int i = 0; i < count; ++i) {
                Rng r(seed.child("shell", uint64_t(id) * 40 + i + (s > 0 ? 20 : 0)));
                InstanceState st;
                st.tint_scale = Vec3(r.range(.82f, 1.12f));
                Vec3 sag = up * (-.035f * std::sin(kPi * i / (count - 1.f)));
                out.instances[disc].add(along(first + d * (i * pitch) + across * (s * half) + sag, -d) *
                                            Mat4::rotation_z(r.uniform() * kTwoPi),
                                        st);
            }
            m.rod(last + across * (s * half), last + d * .2f + across * (s * half), .016f, dull, 10);
            // Racket-shaped arcing horns at each end of the string.
            Vec3 a = last + d * .22f + across * (s * half);
            m.pipe({a, a + across * (s * .2f) + up * .02f, a + across * (s * .27f) - d * .3f,
                    a + across * (s * .1f) - d * .42f},
                   .009f, alloy, .12f, 10);
        }
        Vec3 end = last + d * .42f;
        yoke(end, -1);
        m.box(end + d * .03f, {.09f, .245f, .012f}, dull, .004f, turned);
        for (float s : sides) {
            Vec3 c = end + across * (s * .2285f);
            m.rod(c + d * .06f, c + d * .22f, .014f, dull, 10);
            m.lathe(along(c + d * .2f, d),
                    {{.02f, 0}, {.034f, .02f}, {.034f, .42f}, {.024f, .47f}, {.017f, .5f}}, alloy, 18);
            m.bar(c + d * .26f, c + d * .2f - up * .24f, across, .055f, .018f, alloy);
            for (float t : {.06f, .13f})
                fix(bolt, c + d * .23f - up * t + across * .01f, across, .8f);
        }
        return end;
    }

    CurveSet conductors, loops, overhead;

    // Span fittings wait until the structure has been measured.
    std::vector<std::pair<uint32_t, Mat4>> fringe;

    void trim(uint32_t id, const Mat4& at) { fringe.emplace_back(id, at); }

    void departing(Vec3 clamp, Vec3 d, bool ground, int id) {
        // Parabola with matched slope at the dead end and a level midspan.
        Vec3 flat = normalize(d * Vec3{1, 1, 0}), across = cross(Z, flat);
        float slope = -d.z / length(Vec2{d.x, d.y});
        auto at = [&](float x) { return clamp + flat * x - Z * (slope * x * (1 - .5f * x / span)); };
        int n = std::max(8, int(span / 3));
        for (float s : sides) {
            if (ground && s < 0)
                continue;
            Vec3 off = ground ? Vec3{} : across * (s * .2285f);
            std::vector<Vec3> path;
            for (int i = 0; i <= n; ++i)
                path.push_back(at(lerpf(ground ? .1f : .55f, span, float(i) / n)) + off);
            path.insert(path.begin(), path.front());
            (ground ? overhead : conductors)
                .add_strand(path, std::vector<float>(path.size(), ground ? .0075f : .0152f));
            for (float x : {1.9f, 2.9f}) {
                if (x + .5f > span)
                    continue;
                Vec3 q = at(x + (ground ? .3f : 0)) + off;
                trim(damper, Mat4::from_basis(d, normalize(cross(Z, d)), cross(d, normalize(cross(Z, d))), q) *
                                 Mat4::scale(ground ? .75f : 1.f));
            }
        }
        if (!ground)
            for (float x = 9 + .7f * (id % 3); x < span - 1; x += 14)
                trim(spacer, Mat4::from_basis(flat, across, Z, at(x)));
    }

    // Box arm: two level bottom chords meet a stiff end frame and two ties fall from above.
    void crossarm(const Ring& low, const Ring& high, float side, float reach, int id) {
        int a = side > 0 ? 0 : 3, b = side > 0 ? 1 : 2;
        constexpr float tip = .52f;
        float z = low[0].z;
        Vec3 toeA{tip, side * reach, z}, toeB{-tip, side * reach, z};
        int panels = std::max(4, int((reach - std::abs(low[a].y)) / 1.05f));
        Vec3 n = Y * side;
        auto place = [&](int c, float t) { return lerp(low[c], c == a ? toeA : toeB, t); };
        auto ridge = [&](int c, float t) { return lerp(high[c], (c == a ? toeA : toeB) + Z * .2f, t); };
        for (int c : {a, b}) {
            Vec3 face = X * (c == a ? 1.f : -1.f);
            twin(low[c], place(c, 1), .125f * k, face, arm);
            twin(high[c], ridge(c, 1), .11f * k, face, arm);
            for (int i = 1; i <= panels; ++i) {
                float t = float(i) / panels, s = float(i - 1) / panels;
                single(place(c, t), ridge(c, t), .065f, face, arm);
                single(i % 2 ? ridge(c, s) : place(c, s), i % 2 ? place(c, t) : ridge(c, t), .07f, face, arm);
                fittings.default_part = joint;
                fittings.box(place(c, t) + face * .012f + Z * .05f, {.006f, .1f, .085f}, steel(place(c, t), n),
                             .002f);
                fittings.box(ridge(c, t) + face * .012f, {.006f, .09f, .07f}, steel(ridge(c, t), n), .002f);
                for (float u : sides) {
                    fix(bolt, place(c, t) + face * .02f + Y * (u * .055f) + Z * .055f, face, .9f);
                    fix(bolt, ridge(c, t) + face * .02f + Y * (u * .05f), face, .9f);
                }
            }
            gusset(low[c] + face * .012f, n, Z, face, .34f);
            gusset(high[c] + face * .012f, n, Z, face, .3f);
        }
        for (int i = 1; i <= panels; ++i) {
            float t = float(i) / panels, s = float(i - 1) / panels;
            single(place(a, t), place(b, t), .07f, -Z, arm);
            single(place(i % 2 ? a : b, s), place(i % 2 ? b : a, t), .065f, -Z, arm);
            single(ridge(a, t), ridge(b, t), .06f, Z, arm);
        }
        // End frame: channel, thick strain plates and stiffeners.
        fittings.default_part = arm;
        Vec3 mid = (toeA + toeB) * .5f;
        fittings.box(mid + Z * .1f + n * .02f, {tip + .1f, .016f, .16f}, zincOld, .004f);
        for (float s : {-.06f, .26f})
            fittings.box(mid + Z * s - n * .05f, {tip + .1f, .085f, .012f}, zincOld, .003f);
        Vec3 ends[2], dirs[2];
        for (int e = 0; e < 2; ++e) {
            float s = sides[e];
            Vec3 lug = mid + X * (s * (tip + .1f));
            fittings.default_part = joint;
            fittings.box(lug + X * (s * .02f) + Z * .03f, {.1f, .1f, .014f}, zincOld, .004f);
            fittings.box(lug - X * (s * .1f) + n * .042f + Z * .1f, {.14f, .012f, .13f}, zincOld, .004f);
            for (float u : sides)
                for (float v : sides)
                    fix(bolt, lug + X * (s * (-.1f + u * .08f)) + n * .054f + Z * (.1f + v * .08f), n, 1.1f);
            dirs[e] = swing(s, turn, .15f);
            ends[e] = strain(lug + X * (s * .1f) + Z * .03f, dirs[e], id * 2 + e);
            departing(ends[e], dirs[e], false, id);
        }
        // Slack jumpers pass below the arm tip with live-line clearance.
        Rng r(seed.child("loop", id));
        float drop = 2.75f * k + r.range(-.12f, .12f), blow = side * (.18f + .9f * env.wind_damage);
        auto curve = [&](float t, float s) {
            Vec3 base = lerp(ends[0], ends[1], t);
            Vec3 across = normalize(cross(Z, lerp(-dirs[0], dirs[1], t)));
            float deep = std::pow(std::max(0.f, 1 - std::pow(std::abs(2 * t - 1), 2.6f)), .85f);
            Vec3 line = lerp(ends[0], ends[1], .5f), pull = (mid + Y * (side * .1f) - line) * Vec3{0, 1, 0};
            return base - Z * (.24f + drop * deep) + pull * (.35f * deep) + across * (s * .2285f) +
                   Y * (blow * deep);
        };
        for (float s : sides) {
            std::vector<Vec3> path;
            for (int i = 0; i <= 34; ++i)
                path.push_back(curve(i / 34.f, s));
            path.insert(path.begin(), path.front());
            path.push_back(path.back());
            loops.add_strand(path, std::vector<float>(path.size(), .0152f), s * .2f);
        }
        for (float t : {.16f, .39f, .61f, .84f}) {
            Vec3 p = curve(t, 0), d = normalize(curve(t + .02f, 0) - curve(t - .02f, 0)),
                 side_ = normalize(cross(Z, d));
            out.instances[spacer].add(Mat4::from_basis(d, side_, cross(d, side_), p));
        }
    }

    void horn(const Ring& low, const Ring& high, float side, float reach) {
        int a = side > 0 ? 0 : 3, b = side > 0 ? 1 : 2;
        Vec3 top{0, side * reach, h};
        for (int c : {a, b}) {
            Vec3 face = X * (c == a ? 1.f : -1.f), toe = top + face * .1f;
            twin(low[c], toe, .09f * k, face, peak);
            twin(high[c], toe + Z * .06f, .08f * k, face, peak);
            for (int i = 1; i < 4; ++i) {
                float t = i / 4.f, s = (i - 1) / 4.f;
                single(lerp(low[c], toe, t), lerp(high[c], toe, t), .055f, face, peak);
                single(lerp(low[c], toe, s), lerp(high[c], toe, t), .055f, face, peak);
                if (c == a)
                    single(lerp(low[a], top + X * .1f, t), lerp(low[b], top - X * .1f, t), .055f, -Z, peak);
            }
        }
        fittings.default_part = peak;
        fittings.box(top, {.17f, .07f, .05f}, zincOld, .005f);
        for (float s : sides) {
            Vec3 d = swing(s, turn, .1f), p = top + X * (s * .17f);
            fittings.default_part = rig;
            fittings.rod(p, p + d * .3f, .014f, dull, 10);
            fittings.lathe(along(p + d * .28f, d), {{.012f, 0}, {.022f, .02f}, {.022f, .26f}, {.009f, .3f}},
                           alloy, 14);
            departing(p + d * .45f, d, true, 0);
        }
        Vec3 l = top + X * .5f - Z * .06f, r = top - X * .5f - Z * .06f;
        overhead.add_strand({l, l, l - Z * .2f - X * .1f, top - Z * .36f, r - Z * .2f + X * .1f, r, r},
                            std::vector<float>(7, .0075f));
    }

    void climbing(const std::vector<Ring>& rings) {
        // Step bolts alternate on the outstanding flanges of one leg.
        for (size_t j = 1; j < rings.size(); ++j) {
            Vec3 a = rings[j - 1][1], b = rings[j][1];
            for (float z = std::ceil(a.z / .38f) * .38f; z < b.z; z += .38f) {
                if (z < 3)
                    continue;
                Vec3 p = lerp(a, b, (z - a.z) / (b.z - a.z));
                bool odd = int(std::lround(z / .38f)) % 2;
                out.instances[step].add(Mat4::translation(p + (odd ? Y : -X) * .06f) *
                                        Mat4::rotation_z(odd ? kHalfPi : kPi));
            }
        }
        fittings.default_part = access;
        float z = 4.1f;
        for (int c = 0; c < 4; ++c) {
            Vec3 a = rings[0][c], b = rings[1][c], p = lerp(a, b, (z - a.z) / (b.z - a.z));
            float start = std::atan2(p.y, p.x);
            // Barbed anti-climb collar around every leg.
            for (float lift : {0.f, .16f, .32f}) {
                std::vector<Vec3> hoop;
                for (int i = 0; i <= 28; ++i)
                    hoop.push_back(p + radial(start + kTwoPi * i / 28) * (.46f + .3f * lift) + Z * lift);
                fittings.pipe(hoop, .006f, dull, .004f, 6);
                for (int i = 0; i < 28; ++i) {
                    Vec3 e = radial(start + kTwoPi * (i + .5f * lift) / 28);
                    fittings.rod(hoop[i] - e * .02f, hoop[i] + e * .07f + Z * .03f, .003f, dull, 5, .0006f);
                }
            }
            for (int i = 0; i < 6; ++i) {
                Vec3 e = radial(start + kTwoPi * i / 6);
                fittings.rod(p + e * .1f - Z * .08f, p + e * .57f + Z * .36f, .01f, dull, 8);
            }
        }
        // Plates face the access track at eye height.
        fittings.default_part = sign;
        for (int c : {0, 1}) {
            Vec3 a = rings[0][c], b = rings[1][c], p = lerp(a, b, (2.3f - a.z) / (b.z - a.z)) + Y * .27f;
            for (float s : sides)
                fittings.bar(p - Y * .22f + X * (s * .1f), p + X * (s * .1f), Z, .03f, .006f, dull);
            fittings.box(p, {.23f, .003f, .16f}, white, .001f);
            fittings.box(p + Vec3{0, .0045f, .092f}, {.218f, .001f, .052f}, c ? black : red, .0004f);
            for (int i = 0; i < 3; ++i)
                fittings.box(p + Vec3{0, .0045f, .008f - .05f * i}, {.18f - .035f * i, .001f, .014f}, black,
                             .0004f);
            for (float s : sides)
                fix(bolt, p + Vec3{s * .205f, .004f, -.13f}, Y, .5f);
        }
    }

    void tower() {
        auto cable = [&](const char* name, PartId part) { return wire(name, alloy, part); };
        conductors = cable("Twin ACSR phases", phase);
        loops = cable("Jumper loops", jumper);
        overhead = wire("Galvanized shield wires", dull, shield);
        float waist = 19.2f * k, neck = 1.28f * k;
        std::vector<Ring> rings;
        for (float t : {0.f, .285f, .52f, .71f, .87f, 1.f}) {
            float z = lerpf(.51f, waist, t);
            rings.push_back(level(z, lerpf(foot, neck, std::pow(t, .93f))));
        }
        for (float z : {20.9f, 22.6f, 24.3f, 26.0f, 27.7f, 29.4f, 31.1f, 32.4f})
            rings.push_back(level(z * k, lerpf(neck, .84f * k, (z - 19.2f) / 13.2f)));
        for (int c = 0; c < 4; ++c)
            foundation(rings[0][c], normalize(rings[1][c] - rings[0][c]));
        for (size_t j = 0; j + 1 < rings.size(); ++j) {
            float w = lerpf(.2f, .125f, saturate(j / 8.f)) * k;
            panel(rings[j], rings[j + 1], w, j == 0 ? 0 : j < 3 ? 1 : 2, j == 0 || j == 2 || j >= 4);
        }
        climbing(rings);
        const float reach[] = {6.5f, 7.4f, 5.7f};
        for (float s : sides) {
            for (int t = 0; t < 3; ++t)
                crossarm(rings[5 + 3 * t], rings[6 + 3 * t], s, reach[t] * k, 2 * t + (s > 0));
            horn(rings[11], rings[13], s, 3.4f * k);
        }
        // Rust starts where galvanizing was cut or scuffed at the joints.
        for (auto& st : out.instances[bolt].states)
            if (st.tint_scale.x < 1 - .32f * env.age)
                st.material_override = rust;
        out.meshes.push_back(std::move(frame));
        out.meshes.push_back(std::move(fittings));
    }

    void surroundings() {
        auto outside = [&](Vec3 p) {
            float d = 1e3f;
            for (float x : sides)
                for (float y : sides)
                    d = std::min(d, length(Vec2{p.x - x * foot, p.y - y * foot}) - 1.75f);
            return d + .7f * fbm(p * .7f + offset, 3);
        };
        base("Crushed stone collars", Vec2(foot + 3), .16f, {.15f, .134f, .107f}, stone, rock, outside);
        std::vector<uint32_t> tile, tuft;
        for (int i = 0; i < 2; ++i)
            tile.push_back(
                stones("Crushed stone", i, 480, 1, .011f, .032f, {.195f, .182f, .157f}, stone, rock));
        for (int i = 0; i < 6; ++i)
            tuft.push_back(sward(i, 1300, 1.3f, .3f, greenness() * (i < 4 ? 1.05f : .8f), grass));
        spread(tile, Vec2(foot + 2.5f), .62f, .002f, [&](Vec3 p) { return outside(p) > -.3f; });
        meadow(tuft, 24000, 80, outside);
    }

    void build() {
        auto& hint = out.terrain_hint;
        hint.preferred_target_z = .52f * h;
        hint.preferred_camera_dist = 1.9f * h;
        hint.patch_radius = 90;
        hint.slope_deg = 0;
        hint.relief_amplitude = .25f;
        hint.ground_material = hint.accent_material = mat_id(B::MossLichen);
        hint.accent_radius = 5;
        hint.scatter_grass = false;
        for (float x : sides)
            for (float y : sides) {
                CutoutVolume cut;
                cut.center = {x * foot, y * foot, 0};
                cut.half_extents = {.95f, .95f, 1};
                cut.target_z = -.05f;
                cut.blend_width = 2;
                cut.surface_material = mat_id(B::GravelRoad);
                out.cutouts.push_back(cut);
            }
        tower();
        out.curves.push_back(std::move(loops));
        weather();
        // The outgoing spans and the meadow would otherwise dwarf the structure.
        out.bounds = geom_ops::compute_asset_bounds(out);
        out.curves.push_back(std::move(conductors));
        for (auto& [id, at] : fringe)
            out.instances[id].add(at);
        out.curves.push_back(std::move(overhead));
        surroundings();
        compact();
        out.estimated_mass_kg = 31000 * k * k * k;
    }
};

bool generate(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out = {};
    out.asset_name = "lattice_deadend_tower";
    out.category = "structure.utility";
    DeadEnd(out, seed, params, env).build();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("lattice_deadend_tower", "structure.utility",
                    "Double-circuit angle and dead-end lattice tower with twin strain strings and jumper loops",
                    generate)
