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

// Conductors run along X. Davit arms reach out along Y on alternating levels.
struct Monopole : Site {
    PartId shaft = out.register_part("Dodecagonal shaft", "pylon.shaft");
    PartId davit = out.register_part("Upswept davit arms", "pylon.crossarm");
    PartId joint = out.register_part("Flanges, vangs and bolts", "pylon.joint");
    PartId access = out.register_part("Climbing lugs", "pylon.access");
    PartId sign = out.register_part("Danger and structure plates", "pylon.sign");
    PartId pier = out.register_part("Concrete caisson", "pylon.foundation");
    PartId earth = out.register_part("Grounding", "pylon.ground");
    PartId insulator = out.register_part("Polymer suspension insulators", "power.insulator");
    PartId rig = out.register_part("Yokes, clamps and dampers", "power.hardware");
    PartId phase = out.register_part("Bundled ACSR", "power.conductor");
    PartId shield = out.register_part("Shield wire", "power.earth_wire");
    PartId rock = out.register_part("Crushed stone", "terrain.gravel");
    PartId grass = out.register_part("Right-of-way grass", "vegetation.grass");
    Mat skin, galv, dull, alloy, polymer, copper, white, red, black, cement, stone;
    Vec3 tone;
    uint32_t bolt, lug, chain, damper, spacer;
    float h, r0, r1, span;
    bool corten;

    static constexpr float seat = .62f;

    Monopole(AssetGeometry& asset, Seed root, const AssetParams& params, const EnvState& state)
        : Site(asset, root, state) {
        h = clampf(params.get_float("height", 32), 20, 45);
        r0 = .66f * std::sqrt(h / 32);
        r1 = .19f;
        span = clampf(params.get_float("span_m", 80), 5, 400);
        corten = params.get_string("finish", "weathering") != "galvanized";
        float fade = env.age * env.weathering;
        // The oxide deepens from orange towards umber over its first decade.
        tone = corten
                   ? lerp(Vec3{.135f, .062f, .031f}, Vec3{.066f, .036f, .024f}, saturate(.35f + .65f * env.age))
                   : Vec3{.35f, .37f, .385f} * (1 - .25f * fade);
        if (corten) {
            auto m = out.custom_materials.get(mat_id(B::RustedSteel));
            m.name = "monopole_weathering_steel";
            m.micro_detail = D::CorrugatedMetal;
            m.reflectance = Spectrum12::from_rgb_and_nir(tone, .2f);
            m.roughness = .83f;
            m.metallic = .05f;
            m.bump_scale = 9;
            m.bump_strength = .05f;
            m.weathering_tint = tone * .55f;
            skin = out.custom_materials.register_material(m);
        } else {
            skin = zinc("monopole_galvanized_plate", .36f - .09f * fade, .48f, .55f);
        }
        galv = zinc("monopole_galvanizing", .33f, .46f, .62f);
        dull = zinc("monopole_forged_fittings", .2f, .5f, .6f);
        alloy = zinc("monopole_aluminum", lerpf(.5f, .36f, fade), .42f, .8f);
        polymer = finish("monopole_gray_silicone", B::DefaultNeutral, {.19f, .215f, .24f}, .34f, .5f);
        copper = finish("monopole_oxidized_copper", B::GalvanizedSteel, {.23f, .115f, .06f}, .4f, .5f, .6f);
        white = finish("monopole_label_white", B::DefaultNeutral, {.63f, .63f, .59f}, .68f, .4f);
        red = finish("monopole_label_red", B::DefaultNeutral, {.42f, .021f, .016f}, .5f, .4f);
        black = finish("monopole_label_black", B::DefaultNeutral, {.014f, .014f, .014f}, .03f, .45f);
        cement = finish("monopole_cast_concrete", B::LimeMortar, {.262f, .249f, .222f}, .29f, .84f);
        stone = finish("monopole_crushed_stone", B::GravelRoad, {.24f, .225f, .195f}, .3f, .88f);
        bolt = hexbolt(galv, joint);
        hardware();
    }

    float radius(float z) const { return lerpf(r0, r1, saturate((z - seat) / (h - seat))); }

    // Distance to the flat of the twelve-sided section in a given direction.
    static float facet(float a) { return std::cos(kPi / 12) / std::cos(std::remainder(a, kPi / 6)); }

    // Folded plate section with small press-brake radii. Sections telescope downwards.
    void section(float z0, float z1, float grow) {
        Mesh m;
        m.name = "Shaft section";
        m.default_material = skin;
        m.default_part = shaft;
        int rows = std::max(2, int((z1 - z0) / .22f));
        constexpr int flat = 5;
        for (int f = 0; f < 12; ++f) {
            float mid = f * kPi / 6;
            Vec3 n = radial(mid), t = cross(Z, n);
            for (int j = 0; j <= rows; ++j) {
                float z = lerpf(z0, z1, float(j) / rows), r = radius(z) + grow, half = r * std::tan(kPi / 12);
                for (int i = 0; i <= flat; ++i) {
                    float u = 2.f * i / flat - 1, fold = smoothstep(.86f, 1, std::abs(u));
                    Vec3 p = n * (r - .006f * fold) + t * (u * half) + Z * z;
                    Vec3 q = p + offset;
                    float cloud = fbm(q * 1.1f, 4), fine = gradient_noise(q * 13);
                    float run =
                        smoothstep(.5f, .85f, value_noise(Vec3{(f * 7 + u * 3) * 1.9f, offset.y, z * .16f}));
                    m.positions.push_back(p);
                    m.normals.push_back(normalize(n + t * (std::copysign(.27f, u) * fold)));
                    // Wash lines and sheltered fresh oxide below every arm.
                    Vec3 rgb =
                        tone * (1 + (corten ? .7f : .3f) * cloud + .16f * fine - .34f * run * env.weathering);
                    if (corten)
                        rgb = lerp(rgb, {.142f, .066f, .032f}, saturate(.6f * cloud + .08f));
                    rgb = lerp(rgb, {.1f, .078f, .05f}, .5f * smoothstep(1.6f, .6f, z + cloud));
                    rgb = lerp(rgb, {.015f, .013f, .012f},
                               env.burn_severity * smoothstep(7, 1.5f, z + 2 * cloud));
                    m.vertex_albedo.emplace_back(vmax(rgb, Vec3(.012f)),
                                                 corten ? .6f * luminance(rgb) + .15f : luminance(rgb));
                    if (i == flat || j == rows)
                        continue;
                    uint32_t a = f * (rows + 1) * (flat + 1) + j * (flat + 1) + i, b = a + flat + 1;
                    m.indices.insert(m.indices.end(), {a, a + 1, b + 1, a, b + 1, b});
                }
            }
        }
        geom_ops::compute_tangents(m);
        out.meshes.push_back(std::move(m));
    }

    static std::vector<Vec2> dodecagon(float flat) {
        std::vector<Vec2> p;
        float r = flat / std::cos(kPi / 12);
        for (int i = 0; i < 12; ++i)
            p.push_back({r * std::cos((i + .5f) * kPi / 6), r * std::sin((i + .5f) * kPi / 6)});
        return p;
    }

    void pole(Shop& m) {
        float laps[] = {h * .345f, h * .69f};
        section(seat, laps[0] + .9f, 0);
        section(laps[0], laps[1] + .7f, .011f);
        section(laps[1], h, .02f);
        m.default_part = shaft;
        // Exposed plate edge at each slip joint, with jacking lugs.
        for (int i = 0; i < 2; ++i) {
            float r = radius(laps[i]) + .011f + .009f * i;
            m.prism(Mat4::translation(Z * (laps[i] - .004f)), dodecagon(r + .002f), {}, .012f, skin);
            for (float s : sides)
                for (float dz : {-.35f, .35f}) {
                    m.default_part = joint;
                    Vec3 p = Y * (s * (r + .03f)) + Z * (laps[i] + dz);
                    m.box(p, {.05f, .035f, .055f}, skin, .008f);
                    m.default_part = shaft;
                }
        }
        m.prism(Mat4::translation(Z * h), dodecagon(r1 + .035f), {}, .012f, skin);

        // Base plate, stiffening collar and leveled anchor cage.
        m.default_part = joint;
        float plate = r0 + .3f;
        m.prism(Mat4::translation(Z * (seat - .07f)), dodecagon(plate), {}, .07f, skin);
        m.prism(Mat4::translation(Z * seat), dodecagon(r0 + .016f), {}, .018f, skin);
        constexpr int anchors = 24;
        for (int i = 0; i < anchors; ++i) {
            Vec3 e = radial(kTwoPi * (i + .5f) / anchors) * (r0 + .185f);
            m.rod(e + Z * .4f, e + Z * (seat + .19f), .0285f, galv, 16);
            fix(bolt, e + Z * seat, Z, 2.9f);
            fix(bolt, e + Z * (seat + .045f), Z, 2.6f);
            fix(bolt, e + Z * (seat - .07f), -Z, 2.9f);
        }
        // Reinforced hand hole and cover.
        Vec3 port{0, radius(1.55f) + .004f, 1.55f};
        m.box(port, {.105f, .012f, .2f}, skin, .01f);
        m.box(port + Y * .014f, {.085f, .006f, .18f}, skin, .004f);
        for (float x : sides)
            for (float z : sides)
                fix(bolt, port + Vec3{x * .066f, .02f, z * .158f}, Y, .8f);

        Shop c("Concrete caisson", pier);
        float rc = plate + .28f;
        std::vector<Vec2> side{{rc, -1.6f}, {rc, -.25f}};
        for (int i = 0; i <= 9; ++i)
            side.push_back({rc, -.15f + .058f * i});
        side.insert(side.end(),
                    {{rc - .04f, .42f}, {plate + .05f, .424f}, {r0, .428f}, {.3f, .43f}, {0, .43f}});
        c.lathe({}, side, cement, 120);
        c.lathe({}, {{plate - .06f, .43f}, {plate - .1f, .5f}, {plate - .13f, .552f}}, cement, 60);
        cast(std::move(c), corten ? Vec3{.15f, .062f, .026f} : Vec3{.07f, .06f, .045f}, [&](Vec3 p) {
            // Oxide-laden run-off fans out from the plate and streaks the sides.
            float a = std::atan2(p.y, p.x), r = length(Vec2{p.x, p.y});
            float streak = value_noise(Vec3{std::cos(a) * 9, std::sin(a) * 9, .4f * p.z} + offset);
            float top = smoothstep(rc + .1f, plate - .1f, r + .25f * (streak - .5f));
            return env.weathering * (p.z > .415f
                                         ? .45f + top
                                         : 1.6f * smoothstep(.42f, .74f, streak) * smoothstep(-.25f, .4f, p.z));
        });
        out.meshes.back().name = "Caisson";
        m.default_part = earth;
        for (float s : sides) {
            Vec3 a = X * (s * (radius(1) + .012f)) + Z;
            m.box(a, {.012f, .04f, .05f}, copper, .003f);
            fix(bolt, a + X * (s * .012f), X * s, .7f);
            m.pipe({a + X * (s * .012f), Vec3{s * (plate + .05f), .12f, .6f}, Vec3{s * (rc + .015f), .16f, .4f},
                    Vec3{s * (rc + .015f), .16f, -.4f}},
                   .009f, copper, .1f, 8);
        }
    }

    void hardware() {
        Shop l("Removable step", access);
        l.box(X * .012f, {.012f, .035f, .04f}, galv, .004f);
        l.pipe({{.012f, 0, 0}, {.19f, 0, 0}, {.19f, 0, .05f}}, .0095f, galv, .025f, 8);
        lug = prototype(std::move(l));

        // Local origin is the arm-tip pin. The bundle hangs at `drop`.
        Shop u("Silicone suspension assembly", insulator);
        u.default_part = rig;
        u.pipe({{-.03f, 0, .02f}, {-.03f, 0, -.09f}, {.03f, 0, -.09f}, {.03f, 0, .02f}}, .011f, galv, .03f, 10);
        u.rod(-Z * .08f, -Z * .3f, .017f, dull, 14);
        u.box(-Z * .2f, {.03f, .012f, .05f}, dull, .006f);
        u.default_part = insulator;
        auto body = sheds(-2.62f, 2.3f, .017f, .078f, .046f, .7f);
        u.lathe({}, body, polymer, 26);
        u.default_part = rig;
        for (float z : {-.36f, -2.68f})
            u.lathe(Mat4::translation(Z * z), {{.014f, -.03f}, {.025f, -.02f}, {.025f, .09f}, {.018f, .1f}},
                    galv, 16);
        for (float z : {-.5f, -2.5f}) {
            float r = z < -1 ? .16f : .1f;
            std::vector<Vec3> hoop;
            for (int i = 0; i <= 36; ++i)
                hoop.push_back(radial(kTwoPi * i / 36) * r + Z * z);
            u.pipe(hoop, .0125f, alloy, .004f, 10);
            for (float s : sides)
                u.rod(Y * (s * r) + Z * z, Z * (z < -1 ? -2.66f : -.33f), .006f, alloy, 8);
        }
        u.rod(-Z * 2.7f, -Z * 2.82f, .015f, dull, 12);
        u.prism(Mat4::from_basis(Y, Z, X, {-.008f, 0, -2.86f}),
                {{-.045f, .06f}, {-.27f, -.12f}, {-.25f, -.17f}, {.25f, -.17f}, {.27f, -.12f}, {.045f, .06f}},
                {0, -.09f}, .016f, dull);
        for (float s : sides) {
            Vec3 c{0, s * .2285f, -3.12f};
            for (float t : sides)
                u.box(c + Vec3{t * .02f, 0, .1f}, {.007f, .022f, .1f}, galv, .003f);
            u.pipe({c + Vec3{-.16f, 0, -.028f}, c + Z * -.02f, c + Vec3{.16f, 0, -.028f}}, .031f, alloy, .1f,
                   16);
            u.box(c + Z * .03f, {.06f, .026f, .018f}, alloy, .008f);
            for (float t : sides)
                u.rod(c + Vec3{t * .045f, 0, -.04f}, c + Vec3{t * .045f, 0, .075f}, .008f, galv, 8);
            u.rod(c - X * .85f - Z * .012f, c + X * .85f - Z * .012f, .0215f, alloy, 14);
        }
        chain = prototype(std::move(u));

        Shop v("Stockbridge damper", rig);
        v.box(-Z * .04f, {.02f, .02f, .06f}, alloy, .008f);
        v.rod(-X * .2f - Z * .1f, X * .2f - Z * .1f, .007f, dull, 8);
        for (float t : sides)
            v.lathe(along(X * (t * .13f) - Z * .1f, X * t),
                    {{.018f, 0}, {.036f, .03f}, {.038f, .1f}, {.028f, .115f}, {0, .118f}}, dull, 16);
        damper = prototype(std::move(v));
        Shop b("Twin bundle spacer", rig);
        for (float t : sides) {
            b.rod(Y * (t * .2285f) - X * .035f, Y * (t * .2285f) + X * .035f, .03f, alloy, 14);
            b.rod(Y * (t * .2f), {}, .015f, alloy, 10);
        }
        spacer = prototype(std::move(b));
    }

    CurveSet conductors, overhead;

    // Span fittings wait until the structure has been measured.
    std::vector<std::pair<uint32_t, Mat4>> fringe;

    void trim(uint32_t id, const Mat4& at) { fringe.emplace_back(id, at); }

    void string(Vec3 pin, int id) {
        Rng r(seed.child("swing", id));
        float blow = r.range(-.012f, .012f) + .3f * env.wind_damage;
        auto xf = Mat4::translation(pin) * Mat4::rotation_x(blow);
        out.instances[chain].add(xf);
        Vec3 line = xf.transform_point({0, 0, -3.132f});
        float slope = .13f;
        for (float side : sides) {
            auto at = [&](float x) { return line + X * (side * x) - Z * (slope * x * (1 - .5f * x / span)); };
            int n = std::max(8, int(span / 3));
            for (float s : sides) {
                std::vector<Vec3> path;
                for (int i = 0; i <= n; ++i)
                    path.push_back(at(span * i / n) + Y * (s * .2285f));
                path.insert(path.begin(), path.front());
                conductors.add_strand(path, std::vector<float>(path.size(), .0152f), .3f * s);
                for (float x : {1.35f, 2.15f})
                    if (x < span)
                        trim(damper, Mat4::translation(at(x) + Y * (s * .2285f)) *
                                         Mat4::rotation_y(side * std::atan(slope)));
            }
            for (float x = 7 + .8f * (id % 3); x < span - 1; x += 13)
                trim(spacer, Mat4::translation(at(x)));
        }
    }

    void arms(Shop& m) {
        const float tier[] = {.645f, .775f, .905f}, reach[] = {3.35f, 3.95f, 3.05f};
        int id = 0;
        for (int t = 0; t < 3; ++t)
            for (float s : sides) {
                float z = h * tier[t] + (s > 0 ? .28f : -.28f), len = reach[t] * std::sqrt(h / 32),
                      r = radius(z) + .02f, butt = lerpf(.155f, .12f, t / 2.f);
                Vec3 root{0, s * (r + .1f), z}, tip{0, s * (r + len), z + .3f * len};
                m.default_part = joint;
                // Box bracket welded to the shaft, pinned through the arm butt.
                m.box({0, s * (r + .005f), z}, {.2f, .014f, .3f}, skin, .006f);
                for (float x : sides)
                    m.box({x * (butt + .022f), s * (r + .12f), z + .02f}, {.012f, .13f, .22f}, skin, .005f);
                for (float v : {-.13f, .15f})
                    for (float x : sides)
                        fix(bolt, {x * (butt + .035f), s * (r + .16f), z + v}, X * x, 1.9f);
                m.default_part = davit;
                // Sweep steep at the shaft and flatten out towards the tip.
                std::vector<Vec3> path;
                for (int i = 0; i <= 14; ++i) {
                    float u = i / 14.f, ease = std::sin(u * kHalfPi * .93f) / std::sin(kHalfPi * .93f);
                    path.push_back({0, lerpf(root.y, tip.y, u), lerpf(root.z, tip.z, ease)});
                }
                m.pipe(path, butt, skin, .05f, 24, .062f);
                m.default_part = joint;
                Vec3 end = path.back(), d = normalize(path.back() - path[path.size() - 2]);
                m.rod(end, end + d * .016f, .085f, skin, 24);
                Vec3 vang = end - d * .1f - Z * .1f;
                m.prism(Mat4::from_basis(Y, Z, X, vang - X * .01f),
                        {{-.09f, .07f}, {-.05f, -.07f}, {0, -.095f}, {.05f, -.07f}, {.09f, .07f}}, {0, 0}, .02f,
                        skin);
                string(vang - Z * .045f, id++);
            }
        // Bayonet and clamp for the shield wire.
        m.default_part = davit;
        Vec3 cap{0, 0, h + .01f}, tip{0, .85f, h + .75f};
        m.pipe({cap - Z * .1f, cap + Z * .3f, tip - Y * .3f, tip}, .07f, skin, .3f, 20, .045f);
        m.default_part = rig;
        m.rod(tip, tip - Z * .17f, .013f, galv, 10);
        m.rod(tip - Z * .19f - X * .1f, tip - Z * .19f + X * .1f, .024f, alloy, 14);
        for (float side : sides) {
            std::vector<Vec3> path;
            int n = std::max(8, int(span / 3));
            for (int i = 0; i <= n; ++i) {
                float x = span * i / n;
                path.push_back(tip + Vec3{side * x, 0, -.19f - .1f * x * (1 - .5f * x / span)});
            }
            path.insert(path.begin(), path.front());
            overhead.add_strand(path, std::vector<float>(path.size(), .0078f));
            for (float x : {.8f, 1.4f})
                trim(damper, Mat4::translation(tip + Vec3{side * x, 0, -.19f - .098f * x}) *
                                 Mat4::rotation_y(side * .098f) * Mat4::scale(.7f));
        }
        m.default_part = earth;
        m.pipe({tip - Z * .19f + X * .3f,
                tip + Vec3{.2f, -.1f, -.5f},
                {.05f, r1 + .04f, h - .5f},
                {.05f, r1 + .045f, h - .9f}},
               .005f, copper, .15f, 8);
    }

    void details(Shop& m) {
        for (float z = 3.2f; z < h - .6f; z += .4f) {
            bool odd = int(std::lround(z / .4f)) % 2;
            float a = kPi / 6 * (odd ? 1 : 2);
            Vec3 e = radial(a);
            out.instances[lug].add(Mat4::translation(e * (radius(z) + (z > h * .69f    ? .02f
                                                                       : z > h * .345f ? .011f
                                                                                       : 0)) +
                                                     Z * z) *
                                   Mat4::rotation_z(a));
        }
        m.default_part = sign;
        for (int i = 0; i < 2; ++i) {
            float z = i ? 2.55f : 2.98f;
            Vec3 p{0, radius(z) + .014f, z};
            m.box(p, {.15f, .003f, i ? .1f : .19f}, white, .001f);
            m.box(p + Vec3{0, .0045f, i ? .055f : .115f}, {.142f, .001f, i ? .034f : .06f}, i ? black : red,
                  .0004f);
            for (int k = 0; k < (i ? 2 : 4); ++k)
                m.box(p + Vec3{0, .0045f, (i ? -.005f : .025f) - .045f * k},
                      {.115f - .02f * (k % 3), .001f, .012f}, black, .0004f);
            for (float x : sides)
                fix(bolt, p + Vec3{x * .13f, .003f, i ? -.08f : -.165f}, Y, .4f);
        }
    }

    void surroundings() {
        auto outside = [&](Vec3 p) { return length(Vec2{p.x, p.y}) - 3.7f + .9f * fbm(p * .6f + offset, 3); };
        base("Crushed stone pad", Vec2(5.4f), .12f, {.15f, .134f, .107f}, stone, rock, outside);
        std::vector<uint32_t> tile, tuft;
        for (int i = 0; i < 3; ++i)
            tile.push_back(
                stones("Crushed stone", i, 560, 1, .011f, .032f, {.195f, .182f, .157f}, stone, rock));
        for (int i = 0; i < 6; ++i)
            tuft.push_back(sward(i, 1300, 1.3f, .3f, greenness() * (i < 4 ? 1.05f : .8f), grass));
        spread(tile, Vec2(4.6f), .66f, .002f, [&](Vec3 p) { return outside(p) > -.3f || length(p) < .7f; });
        meadow(tuft, 21000, 80, outside);
    }

    void build() {
        auto& hint = out.terrain_hint;
        hint.preferred_target_z = .52f * h;
        hint.preferred_camera_dist = 1.7f * h;
        hint.patch_radius = 85;
        hint.slope_deg = 0;
        hint.relief_amplitude = .22f;
        hint.ground_material = hint.accent_material = mat_id(B::MossLichen);
        hint.accent_radius = 5;
        hint.scatter_grass = false;
        CutoutVolume cut;
        cut.half_extents = {2.1f, 2.1f, 1};
        cut.target_z = -.05f;
        cut.blend_width = 2.4f;
        cut.surface_material = mat_id(B::GravelRoad);
        out.cutouts.push_back(cut);
        conductors = wire("Twin ACSR phases", alloy, phase);
        overhead = wire("Galvanized shield wire", dull, shield);
        Shop m("Arms, base plate and fittings", joint);
        pole(m);
        arms(m);
        details(m);
        out.meshes.push_back(std::move(m));
        weather();
        // The outgoing spans and the meadow would otherwise dwarf the structure.
        out.bounds = geom_ops::compute_asset_bounds(out);
        out.curves.push_back(std::move(conductors));
        for (auto& [id, at] : fringe)
            out.instances[id].add(at);
        out.curves.push_back(std::move(overhead));
        surroundings();
        compact();
        float scale = h / 32;
        out.estimated_mass_kg = 11800 * scale * scale;
    }
};

bool generate(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out = {};
    out.asset_name = "steel_monopole_transmission";
    out.category = "structure.utility";
    Monopole(out, seed, params, env).build();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("steel_monopole_transmission", "structure.utility",
                    "Weathering-steel dodecagonal transmission monopole with davit arms and bundled conductors",
                    generate)
