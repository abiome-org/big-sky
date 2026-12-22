#include "sierra/geom_ops.hpp"
#include "sierra/plugin.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <string>
#include <utility>
#include <vector>

namespace {
using namespace sierra;
using B = BuiltinMaterial;
using Type = CurveSet::CurveType;

constexpr Vec3 up{0, 0, 1};
constexpr float divergence = 2.39996323f;

Vec3 radial(float a) { return {std::cos(a), std::sin(a), 0}; }
Vec3 flat(Vec3 v) { return normalize(Vec3{v.x, v.y, 1e-6f}); }

CurveSet strands(const char* name, MaterialId mat, PartId part, Type type = Type::FlatLinear) {
    CurveSet c;
    c.name = name;
    c.type = type;
    c.material = mat;
    c.part = part;
    return c;
}

// Local +Z runs along the shoot and +X stays as close to `face` as it can.
Mat4 orient(Vec3 p, Vec3 axis, Vec3 face, float scale) {
    Vec3 z = normalize(axis);
    Vec3 y = normalize(cross(z, face));
    return Mat4::from_basis(cross(y, z) * scale, y * scale, z * scale, p);
}

// One point on a stem, before the bark is displaced.
struct Spot {
    Vec3 p, n;
    Vec2 ring;      // cross-section position in metres, for periodic noise
    float s, r;     // distance along the axis, radius
    float theta;    // compass bearing of the outward normal
    PartId part;
};

struct Skin {
    float lift = 0;
    Vec3 rgb{.1f, .1f, .1f};
    float nir = .25f;
    float ao = 1;
    float tone = 0;
};

struct Woody {
    AssetGeometry& out;
    Seed seed;
    const EnvState& env;
    TubeGraph tree;
    float height = 0, radius = 0;
    MaterialId bark = 0, wood = 0;
    PartId bole, roots, limbs, twigs, foliage, litter, soil, grass;

    Woody(AssetGeometry& asset, Seed key, const EnvState& e)
        : out(asset), seed(key), env(e),
          bole(asset.register_part("Bole", "tree.trunk")),
          roots(asset.register_part("Root flare", "tree.root")),
          limbs(asset.register_part("Limbs", "tree.branch")),
          twigs(asset.register_part("Twigs", "tree.twig")),
          foliage(asset.register_part("Leaves", "tree.foliage")),
          litter(asset.register_part("Leaf litter", "ground.litter")),
          soil(asset.register_part("Rooting soil", "ground.soil")),
          grass(asset.register_part("Ground flora", "ground.grass")) {}

    int grow(Vec3 p, int parent, PartId part, int order, float r = 0) {
        return tree.add_node({p, r, parent, order < 3 ? bark : wood, part, uint8_t(order), 1.f - .25f * order});
    }

    Vec3 heading(int id) const {
        int from = tree.nodes[id].parent;
        return from < 0 ? up : normalize(tree.nodes[id].pos - tree.nodes[from].pos);
    }

    uint32_t prototype(Prototype p) {
        for (auto& m : p.meshes) compact(m);
        for (auto& c : p.curves) compact(c);
        uint32_t id = out.add_prototype(std::move(p));
        out.instances.push_back({id, {}, {}});
        return id;
    }

    static void compact(Mesh& m) {
        m.tangents = {};
        m.uvs = {};
        m.positions.shrink_to_fit();
        m.normals.shrink_to_fit();
        m.attrs.shrink_to_fit();
        m.indices.shrink_to_fit();
        m.face_materials.shrink_to_fit();
        m.vertex_albedo.shrink_to_fit();
    }

    static void compact(CurveSet& c) {
        c.vertices.shrink_to_fit();
        c.indices.shrink_to_fit();
        c.vertex_v.shrink_to_fit();
        c.vertex_tints.shrink_to_fit();
    }

    // Space colonization: every light gap pulls on the nearest living node,
    // and is used up once a shoot reaches it. Crown gaps come from the sites.
    void colonize(std::vector<Vec3> sites, Seed key, float step, float reach, Vec3 tropism, float inertia,
                  int first) {
        struct Claim { float gap = std::numeric_limits<float>::max(); int node = -1; };
        std::vector<Claim> claims(sites.size());
        std::vector<int> forks(tree.nodes.size());
        for (auto& n : tree.nodes)
            if (n.parent >= 0) ++forks[n.parent];
        auto claim = [&](int begin) {
            for (int id = begin; id < int(tree.nodes.size()); ++id) {
                if (tree.nodes[id].part == roots) continue;
                for (size_t i = 0; i < sites.size(); ++i) {
                    float d = length_sq(sites[i] - tree.nodes[id].pos);
                    if (d < claims[i].gap) claims[i] = {d, id};
                }
            }
        };
        claim(first);
        for (int round = 0; round < 80 && !sites.empty(); ++round) {
            int count = int(tree.nodes.size());
            std::vector<Vec3> pull(count);
            for (size_t i = 0; i < sites.size(); ++i)
                pull[claims[i].node] += normalize(sites[i] - tree.nodes[claims[i].node].pos);
            for (int id = 0; id < count; ++id) {
                if (length_sq(pull[id]) < 1e-6f || forks[id] >= 3) continue;
                Rng r(key.child("step", id * 4 + forks[id]));
                auto n = tree.nodes[id];
                Vec3 jitter = r.unit_sphere() * .24f;
                Vec3 dir = normalize(normalize(pull[id]) + heading(id) * (n.order ? inertia : 0) + tropism + jitter);
                ++forks[id];
                forks.push_back(0);
                grow(n.pos + dir * step, id, limbs, std::min(int(n.order) + (forks[id] > 1 || !n.order), 3));
            }
            if (int(tree.nodes.size()) == count) break;
            claim(count);
            size_t kept = 0;
            for (size_t i = 0; i < sites.size(); ++i) {
                if (claims[i].gap < reach * reach) continue;
                sites[kept] = sites[i];
                claims[kept++] = claims[i];
            }
            sites.resize(kept);
            claims.resize(kept);
        }
    }

    // Girth follows the length of shoots each section supplies. Fit the pipe
    // exponent so the bole reaches the requested diameter at its base.
    // Sibling shoots of equal length tie in girth up to rounding, so only a clear
    // margin displaces the older one as the axis that carries on.
    bool thicker(int a, int b) const { return tree.nodes[a].radius > 1.01f * tree.nodes[b].radius; }
    void thicken(float tip) {
        auto& n = tree.nodes;
        std::vector<float> load(n.size());
        float total = 0;
        for (int i = int(n.size()) - 1; i >= 0; --i) {
            if (n[i].part == roots) continue;
            float span = n[i].parent < 0 ? 0 : length(n[i].pos - n[n[i].parent].pos);
            load[i] += span;
            if (n[i].parent >= 0) load[n[i].parent] += load[i];
            else total = std::max(total, load[i]);
        }
        float power = std::log(radius / tip) / std::log(std::max(4.f, total / .2f));
        for (size_t i = 0; i < n.size(); ++i)
            if (n[i].part != roots) n[i].radius = tip * std::pow(std::max(1.f, load[i] / .2f), power);
        // Living wood grows over the step at a fork, so ease the girth along
        // the main axis on both sides of it.
        std::vector<int> main(n.size(), -1);
        for (int i = 0; i < int(n.size()); ++i) {
            int from = n[i].parent;
            if (from >= 0 && n[i].part != roots && (main[from] < 0 || thicker(i, main[from]))) main[from] = i;
        }
        for (int pass = 0; pass < 28; ++pass)
            for (size_t i = 0; i < n.size(); ++i) {
                int from = n[i].parent, to = main[i];
                if (from < 0 || to < 0 || n[i].part == roots || main[from] != int(i)) continue;
                n[i].radius = .5f * n[i].radius + .25f * (n[from].radius + n[to].radius);
            }
    }

    // Wrap each axis in one continuous displaced sheet. Ring density follows
    // the local girth, and unequal neighbors are zipped along the shorter arc.
    template<class Bark, class Cell>
    void wrap(Bark&& skin, Cell&& cell, float strand_below) {
        auto& n = tree.nodes;
        std::vector<std::vector<int>> kids(n.size());
        std::vector<std::pair<int, int>> todo;
        for (int i = 0; i < int(n.size()); ++i) {
            if (n[i].parent >= 0) kids[n[i].parent].push_back(i);
            else todo.push_back({-1, i});
        }
        Mesh m;
        m.name = "Bark";
        m.default_material = bark;
        auto shoots = strands("Fine branchwood", wood, twigs, Type::RoundBSpline);
        while (!todo.empty()) {
            auto [mother, id] = todo.back();
            todo.pop_back();
            std::vector<Vec3> knots;
            std::vector<float> girth;
            PartId part = n[id].part;
            if (mother >= 0) {
                knots.push_back(n[mother].pos);
                girth.push_back(std::min(.94f * n[mother].radius, 1.34f * n[id].radius));
            }
            while (id >= 0) {
                knots.push_back(n[id].pos);
                girth.push_back(n[id].radius);
                int next = -1;
                for (int k : kids[id]) {
                    if (n[k].part == roots && part != roots) continue;
                    if (next < 0 || (n[k].order == 0) > (n[next].order == 0) ||
                        ((n[k].order == 0) == (n[next].order == 0) && thicker(k, next))) next = k;
                }
                for (int k : kids[id])
                    if (k != next) todo.push_back({id, k});
                id = next;
            }
            int spans = int(knots.size()) - 1;
            if (spans < 1) continue;
            auto along = [&](int i) {
                Vec3 a = i ? normalize(knots[i] - knots[i - 1]) : Vec3{};
                Vec3 b = i < spans ? normalize(knots[i + 1] - knots[i]) : Vec3{};
                return normalize(a + b);
            };
            auto curve = [&](int i, float t, Vec3& p, Vec3& axis) {
                Vec3 d = knots[i + 1] - knots[i];
                float len = length(d), v = 1 - t;
                Vec3 a = along(i) * len, b = along(i + 1) * len;
                p = lerp(knots[i], knots[i + 1], t * t * (3 - 2 * t)) + (a * v - b * t) * (t * v);
                axis = normalize(d * (6 * t * v) + a * (v * (1 - 3 * t)) + b * (t * (3 * t - 2)));
            };
            if (mother >= 0 && girth[1] < strand_below) {
                std::vector<Vec3> pts;
                std::vector<float> w;
                for (int i = 0; i < spans; ++i)
                    for (int j = i ? 1 : 0; j <= 2; ++j) {
                        Vec3 p, axis;
                        curve(i, j * .5f, p, axis);
                        pts.push_back(p);
                        w.push_back(lerpf(girth[i], girth[i + 1], j * .5f));
                    }
                pts.insert(pts.begin(), pts.front());
                w.insert(w.begin(), w.front());
                pts.push_back(pts.back());
                w.push_back(w.back() * .5f);
                shoots.add_strand(pts, w, .8f * gradient_noise(pts[0] * 3));
                continue;
            }
            Vec3 side, last;
            uint32_t prev = 0;
            int prev_sides = 0;
            float s = 0;
            for (int i = 0; i < spans; ++i) {
                float span = length(knots[i + 1] - knots[i]);
                float res = cell(std::max(knots[i].z, 0.f), girth[i]);
                int steps = std::clamp(int(std::ceil(span / res)), 1, 400);
                for (int j = i ? 1 : 0; j <= steps; ++j) {
                    float t = float(j) / steps;
                    Vec3 q, axis;
                    curve(i, t, q, axis);
                    float r = lerpf(girth[i], girth[i + 1], t);
                    side = prev_sides ? normalize(side - axis * dot(side, axis)) : Basis::from_normal(axis).tangent;
                    if (prev_sides) s += length(q - last);
                    last = q;
                    Vec3 binormal = cross(axis, side);
                    int sides = std::clamp(int(kTwoPi * r / res), 5, 420);
                    uint32_t ring = uint32_t(m.positions.size());
                    for (int k = 0; k < sides; ++k) {
                        float a = kTwoPi * k / sides;
                        Vec3 d = side * std::cos(a) + binormal * std::sin(a);
                        Spot spot{q + d * r, d, {r * std::cos(a), r * std::sin(a)}, s, r, std::atan2(d.y, d.x), part};
                        Skin f = skin(spot);
                        Vec3 p = spot.p + d * f.lift;
                        m.positions.push_back(p);
                        m.vertex_albedo.emplace_back(f.rgb, f.nir);
                        SurfaceAttrs v;
                        v.ao = f.ao;
                        v.curvature = .7f * (f.ao - 1);
                        v.height_above_ground = std::max(0.f, p.z);
                        v.sky_exposure = saturate(.45f + .4f * d.z);
                        v.drip_factor = .3f * (1 - f.ao);
                        v.moisture = env.moisture * .4f * (1 - smoothstep(.04f, .8f, p.z));
                        v.color_jitter = clampf(f.tone, -1, 1);
                        v.wear = .5f * env.weathering * (1 - f.ao);
                        m.attrs.push_back(v);
                    }
                    int x = 0, y = 0;
                    while (prev_sides && (x < prev_sides || y < sides)) {
                        uint32_t a = prev + x % prev_sides, b = ring + y % sides;
                        if ((x + 1) * sides <= (y + 1) * prev_sides) {
                            m.indices.insert(m.indices.end(), {a, prev + (x + 1) % prev_sides, b});
                            ++x;
                        } else {
                            m.indices.insert(m.indices.end(), {a, ring + (y + 1) % sides, b});
                            ++y;
                        }
                    }
                    prev = ring;
                    prev_sides = sides;
                }
            }
            // Seal the tip so a broken or leafless axis is never hollow.
            m.positions.push_back(last);
            m.attrs.push_back(m.attrs.back());
            m.vertex_albedo.push_back(m.vertex_albedo.back());
            for (int k = 0; k < prev_sides; ++k)
                m.indices.insert(m.indices.end(), {prev + k, prev + (k + 1) % prev_sides, uint32_t(m.positions.size() - 1)});
            m.face_parts.resize(m.triangle_count(), part);
        }
        geom_ops::compute_normals(m);
        compact(m);
        out.meshes.push_back(std::move(m));
        compact(shoots);
        out.curves.push_back(std::move(shoots));
    }

    // Interpolated axis of the bole at a height, for bark details that are
    // laid onto the finished stem.
    std::pair<Vec3, float> axis_at(int root, int top, float z) const {
        int i = root;
        while (i + 1 < top && tree.nodes[i + 1].pos.z < z) ++i;
        auto &a = tree.nodes[i], &b = tree.nodes[i + 1];
        float t = saturate((z - a.pos.z) / std::max(1e-5f, b.pos.z - a.pos.z));
        return {lerp(a.pos, b.pos, t), lerpf(a.radius, b.radius, t)};
    }

    void surface_roots(Seed key, int collar, int count, float phase, float spread) {
        Vec3 origin = tree.nodes[collar].pos;
        float girth = tree.nodes[collar].radius;
        for (int i = 0; i < count; ++i) {
            Rng r(key.child("root", i));
            float a = phase + kTwoPi * i / count + r.range(-.2f, .2f);
            float len = radius * spread * r.range(.7f, 1.2f);
            float w = girth * r.range(.30f, .46f);
            float bend = r.range(-.6f, .6f);
            float wave = r.uniform() * kTwoPi;
            int node = collar;
            for (int j = 1; j <= 12; ++j) {
                float t = j / 12.f;
                Vec3 p = origin + radial(a + bend * t) * (girth * .45f + len * t);
                p.z = origin.z * std::exp(-4.6f * t) - w * (.32f + 1.5f * t * t) + .13f * w * std::sin(9 * t + wave);
                node = grow(p, node, roots, 1, w * std::pow(1.04f - t, .8f) + .004f);
            }
        }
    }

    // A thin irregular sheet of soil that dips under the terrain at its rim.
    template<class Height, class Tint>
    void soil_sheet(const char* name, MaterialId mat, float extent, int grid, Height&& level, Tint&& tint) {
        Mesh m;
        m.name = name;
        m.default_part = soil;
        m.default_material = mat;
        for (int j = 0; j <= grid; ++j)
            for (int i = 0; i <= grid; ++i) {
                float x = extent * (2.f * i / grid - 1), y = extent * (2.f * j / grid - 1);
                Vec3 p{x, y, level(x, y)};
                uint32_t k = uint32_t(m.positions.size());
                m.positions.push_back(p);
                m.vertex_albedo.push_back(tint(p));
                SurfaceAttrs a;
                a.height_above_ground = 0;
                a.color_jitter = clampf(2 * fbm(p * 7, 3), -1, 1);
                a.moisture = .35f * env.moisture;
                m.attrs.push_back(a);
                if (!i || !j) continue;
                uint32_t w = uint32_t(grid) + 1;
                // Leave out cells that lie wholly under the surrounding terrain.
                if (std::max({m.positions[k].z, m.positions[k - 1].z, m.positions[k - w].z, m.positions[k - w - 1].z}) < -.02f)
                    continue;
                m.indices.insert(m.indices.end(), {k - w - 1, k - w, k, k, k - 1, k - w - 1});
            }
        geom_ops::compute_normals(m);
        compact(m);
        out.meshes.push_back(std::move(m));
    }

    // Arching blades grouped into a few tussock prototypes.
    std::vector<uint32_t> tussocks(MaterialId green, MaterialId straw, float tall, float width, float dry, int blades) {
        std::vector<uint32_t> ids;
        for (int i = 0; i < 4; ++i) {
            Seed key = seed.child("tussock", i);
            Prototype p;
            p.name = "Grass tussock " + std::to_string(i);
            auto live = strands("Live blades", green, grass), dead = strands("Cured blades", straw, grass);
            for (int j = 0; j < blades; ++j) {
                Rng r(key.child("blade", j));
                Vec2 d = r.disk();
                Vec3 foot{.075f * d.x, .075f * d.y, -.02f};
                float len = tall * r.range(.45f, 1.2f);
                float swing = r.uniform() * kTwoPi;
                float arch = r.range(.15f, .95f);
                float w = width * r.range(.6f, 1.25f);
                Vec3 lean = (radial(swing) * arch + Vec3{d.x, d.y, 0} * .5f) * len;
                float tint = r.range(-.9f, .8f);
                auto& set = r.chance(dry) ? dead : live;
                set.add_strand({foot, foot + lean * .16f + up * (len * .45f), foot + lean * .52f + up * (len * .8f),
                                foot + lean + up * (len * (1.02f - .42f * arch))},
                               {w * .8f, w, w * .72f, .0001f}, tint);
            }
            p.curves.push_back(std::move(live));
            if (!dead.empty()) p.curves.push_back(std::move(dead));
            ids.push_back(prototype(std::move(p)));
        }
        return ids;
    }

    void finish(float density, float crown_volume_factor) {
        for (auto& c : out.curves) compact(c);
        for (auto& g : out.instances) {
            g.transforms.shrink_to_fit();
            g.states.shrink_to_fit();
        }
        std::erase_if(out.instances, [](const InstanceGroup& g) { return g.transforms.empty(); });
        double wood_volume = 0;
        for (auto& n : tree.nodes)
            if (n.parent >= 0)
                wood_volume += kPi * n.radius * n.radius * length(n.pos - tree.nodes[n.parent].pos);
        out.estimated_mass_kg = density * wood_volume * crown_volume_factor;
        out.skeletons.push_back(std::move(tree));
        out.bounds = geom_ops::compute_asset_bounds(out);
    }
};

constexpr int spray_types = 9;

struct Plane : Woody {
    PartId fruit = out.register_part("Seed balls", "tree.fruit");
    PartId paving = out.register_part("Boulevard paving", "road.sidewalk");
    PartId kerb = out.register_part("Granite kerb", "road.curb");
    PartId paint = out.register_part("Edge line", "road.marking");
    MaterialId rib, dry, mould, ball, loam, sward, slab, granite, joint, line;
    std::array<MaterialId, 4> lamina;
    float gold, retention, spring, phase, reach, fork_z;
    bool street;
    int fork = 0, top = 0;
    Vec3 lean, grain;
    // The pavement stands one kerb above the carriageway at z = 0.
    static constexpr float deck = .13f, half_x = 4.95f, half_y = 2.55f, pit = .9f;

    Plane(AssetGeometry& asset, Seed key, const AssetParams& params, const EnvState& e) : Woody(asset, key, e) {
        tree.name = "Platanus x acerifolia";
        Rng r(seed.child("habit"));
        float h = r.range(22.5f, 26.f) * (.66f + .50f * env.age);
        height = clampf(params.get_float("height", h), 5, 40);
        float dbh = height * r.range(.036f, .042f) * (.58f + .64f * env.age);
        radius = .5f * clampf(params.get_float("dbh", dbh), .08f, 2.2f);
        float spread = height * r.range(.76f, .88f);
        reach = .5f * clampf(params.get_float("spread", spread), .3f * height, 1.3f * height);
        street = params.get_float("pavement", 1) > .5f;
        phase = r.uniform() * kTwoPi;
        fork_z = height * r.range(.20f, .24f);
        lean = radial(phase) * (height * r.range(.006f, .022f)) + Vec3{.04f * env.wind_damage * height, 0, 0};
        grain = r.unit_sphere() * 25;
        gold = smoothstep(.63f, .82f, env.season);
        spring = 1 - smoothstep(.27f, .43f, env.season);
        retention = smoothstep(.15f, .29f, env.season) * (1 - smoothstep(.85f, .97f, env.season));
        materials();
    }

    void materials() {
        auto& lib = out.custom_materials;
        auto spectrum = Spectrum12::from_rgb_and_nir;
        auto cork = lib.get(mat_id(B::PonderosaBarkOuter));
        auto rind = [&](const char* name, Vec3 rgb, float nir, MicroDetailType detail, float scale, float bump) {
            cork.name = name;
            cork.reflectance = spectrum(rgb, nir);
            cork.micro_detail = detail;
            cork.bump_scale = scale;
            cork.bump_strength = bump;
            cork.roughness = .80f;
            cork.ior = 1.43f;
            cork.coat_roughness = .6f;
            cork.weathering_tint = rgb * .6f;
            cork.density_kg_m3 = 560;
            cork.combustibility = .38f;
            return lib.register_material(cork);
        };
        bark = rind("Plane exfoliating bark", {.32f, .30f, .20f}, .40f, MicroDetailType::LimeMortar, 88, .12f);
        wood = rind("Plane shoot", {.175f, .148f, .088f}, .32f, MicroDetailType::WoodGrain, 80, .2f);
        ball = rind("Plane achene ball", {.165f, .112f, .052f}, .33f, MicroDetailType::BarkFissure, 260, .4f);

        auto leaf = lib.get(mat_id(B::PonderosaNeedleLive));
        leaf.roughness = .50f;
        leaf.roughness_variation = .08f;
        leaf.coat_weight = .22f;
        leaf.coat_roughness = .44f;
        leaf.bump_strength = .05f;
        leaf.bump_scale = 170;
        leaf.density_kg_m3 = 520;
        auto pigment = [&](const std::string& name, Vec3 reflect, Vec3 through, float nir, float nir_through) {
            leaf.name = name;
            leaf.reflectance = spectrum(reflect, nir);
            leaf.transmittance = spectrum(through, nir_through);
            leaf.weathering_tint = reflect * .7f;
            return lib.register_material(leaf);
        };
        for (int i = 0; i < 4; ++i) {
            float turn = smoothstep(.04f + .18f * i, .52f + .16f * i, gold);
            Vec3 green = lerp(Vec3{.046f, .090f, .022f}, Vec3{.080f, .138f, .031f}, i / 3.f);
            green = lerp(green, {.112f, .182f, .034f}, .65f * spring);
            Vec3 ochre = lerp(Vec3{.375f, .257f, .036f}, Vec3{.29f, .142f, .033f}, i / 3.f);
            Vec3 body = lerp(green, ochre, turn);
            // Yellowed tissue still scatters more at 850 nm than in the red.
            lamina[i] = pigment("Plane lamina " + std::to_string(i), body, body * Vec3{.72f, .82f, .5f},
                                lerpf(.468f, .50f, turn), .44f);
        }
        rib = pigment("Plane petiole", lerp(Vec3{.22f, .235f, .075f}, Vec3{.42f, .28f, .07f}, gold),
                      {.06f, .065f, .016f}, .46f, .2f);
        leaf.coat_weight = .04f;
        leaf.roughness = .82f;
        dry = pigment("Shed plane leaf", {.315f, .178f, .066f}, {.11f, .06f, .018f}, .44f, .2f);
        mould = pigment("Weathered plane leaf", {.150f, .092f, .046f}, {.035f, .02f, .01f}, .29f, .1f);

        auto earth = lib.get(mat_id(B::SierraSoil));
        earth.name = "Tree-pit loam";
        earth.reflectance = spectrum({.070f, .051f, .033f}, .15f);
        loam = lib.register_material(earth);
        auto turf = lib.get(mat_id(B::LiveGrass));
        turf.name = "Pavement grass";
        turf.reflectance = spectrum({.052f, .090f, .020f}, .48f);
        turf.transmittance = spectrum({.032f, .056f, .011f}, .33f);
        turf.coat_weight = .06f;
        turf.roughness = .62f;
        sward = lib.register_material(turf);
        auto stone = lib.get(mat_id(B::WeatheredConcrete));
        stone.name = "Boulevard flagstone";
        stone.reflectance = spectrum({.245f, .232f, .205f}, .27f);
        stone.weathering_tint = {.085f, .080f, .066f};
        slab = lib.register_material(stone);
        auto grit = lib.get(mat_id(B::SierraGranite));
        grit.name = "Kerb granite";
        grit.reflectance = spectrum({.205f, .200f, .193f}, .23f);
        grit.weathering_tint = {.075f, .070f, .06f};
        granite = lib.register_material(grit);
        auto sand = lib.get(mat_id(B::DampSoil));
        sand.name = "Joint grit";
        sand.reflectance = spectrum({.062f, .054f, .042f}, .11f);
        sand.roughness = .95f;
        joint = lib.register_material(sand);
        auto thermoplastic = lib.get(mat_id(B::LimeMortar));
        thermoplastic.name = "edge_paint";
        thermoplastic.micro_detail = MicroDetailType::None;
        thermoplastic.reflectance = spectrum({.50f, .49f, .45f}, .47f);
        thermoplastic.roughness = .62f;
        line = lib.register_material(thermoplastic);
    }

    // Five sharp lobes about palmate veins. The outline walks from the tip of
    // the middle lobe round to the shallow heart at the petiole.
    void blade(Mesh& m, CurveSet& ribs, Seed key, Vec3 at, Vec3 axis, Vec3 facing, float len, MaterialId mat,
               bool shed = false) {
        constexpr std::array<Vec3, 19> outline{   // along, across, vein lift
            Vec3{1.00f, .00f, 1}, {.87f, .055f, .5f}, {.80f, .150f, .2f}, {.70f, .125f, .1f}, {.61f, .195f, 0},
            {.50f, .185f, -1}, {.565f, .315f, 0}, {.665f, .395f, .2f}, {.655f, .500f, .5f}, {.735f, .670f, 1},
            {.575f, .605f, .4f}, {.475f, .670f, .2f}, {.395f, .555f, 0}, {.270f, .490f, -1}, {.235f, .625f, .3f},
            {.085f, .700f, 1}, {.035f, .490f, .3f}, {-.055f, .335f, 0}, {-.060f, .135f, .2f}};
        Rng r(key);
        Vec3 side = normalize(cross(facing, axis));
        Vec3 n = cross(axis, side);
        float stalk = len * r.range(.30f, .52f);
        float cup = shed ? r.range(.15f, .75f) : r.range(-.06f, .24f);
        float bow = shed ? r.range(-.5f, .35f) : r.range(.0f, .40f);
        float pleat = r.range(.02f, .055f) * (shed ? 1.7f : 1.f);
        float skew = r.range(-.06f, .06f);
        float wave = r.uniform() * kTwoPi;
        float tone = r.range(-.7f, .7f);
        Vec3 base = at + axis * stalk + n * (.1f * stalk);
        auto place = [&](float x, float y, float vein) {
            float bend = -bow * x * x + cup * y * y - pleat * (1 - vein) + .025f * std::sin(6 * y + 5 * x + wave);
            return base + (axis * x + side * (y + skew * x) + n * bend) * len;
        };
        auto vertex = [&](Vec3 p, float shade) {
            m.positions.push_back(p);
            SurfaceAttrs a;
            a.color_jitter = clampf(tone + shade, -1, 1);
            a.ao = .92f;
            a.sky_exposure = .8f;
            a.height_above_ground = shed ? .02f : 3.f;
            m.attrs.push_back(a);
            return uint32_t(m.positions.size() - 1);
        };
        uint32_t hub = vertex(place(.12f, 0, 1), -.3f);
        constexpr int count = 2 * int(outline.size()) - 1;
        uint32_t first = uint32_t(m.positions.size());
        for (int i = 0; i < count; ++i) {
            bool left = i >= int(outline.size());
            Vec3 o = outline[left ? count - i : i];
            float across = left ? -o.y : o.y;
            float x = o.x * r.range(.965f, 1.035f);
            across *= r.range(.95f, 1.05f);
            vertex(place(lerpf(.12f, x, .55f), across * .55f, .5f + .5f * o.z), .02f);
            vertex(place(x, across, o.z), .22f);
        }
        for (int i = 0; i < count; ++i) {
            uint32_t a = first + 2 * i, b = first + 2 * ((i + 1) % count);
            m.indices.insert(m.indices.end(), {hub, a, b, a, a + 1, b + 1, a, b + 1, b});
            m.face_materials.insert(m.face_materials.end(), {mat, mat, mat});
        }
        ribs.add_strand({at, lerp(at, base, .5f) + n * (.05f * stalk), base, place(.12f, 0, 1)}, {.0014f, .0012f, .0011f, .0010f}, tone);
        for (int i : {0, 9, 15})
            for (float sign : {-1.f, 1.f}) {
                if (!i && sign > 0) continue;
                Vec3 o = outline[i];
                ribs.add_strand({place(.05f, 0, 1.02f), place(o.x * .5f, sign * o.y * .5f, 1.02f), place(o.x * .92f, sign * o.y * .92f, 1.01f)},
                                {.0009f, .0006f, .0001f}, tone);
            }
    }

    void achenes(Mesh& m, Vec3 at, float r) {
        constexpr int rings = 9, sides = 13;
        uint32_t base = uint32_t(m.positions.size());
        for (int i = 0; i <= rings; ++i)
            for (int j = 0; j < sides; ++j) {
                float a = kPi * clampf(float(i) / rings, .03f, .97f);
                bool spike = (i + j) % 2;
                Vec3 d = radial(kTwoPi * (j + .5f * (i % 2)) / sides) * std::sin(a) + up * std::cos(a);
                m.positions.push_back(at + d * (r * (spike ? 1.10f : .88f)));
                SurfaceAttrs s;
                s.ao = spike ? 1.f : .45f;
                s.color_jitter = spike ? .45f : -.6f;
                m.attrs.push_back(s);
                if (!i) continue;
                uint32_t k = base + uint32_t((i - 1) * sides), n = uint32_t((j + 1) % sides), q = uint32_t(j);
                m.indices.insert(m.indices.end(), {k + q, k + sides + q, k + sides + n, k + q, k + sides + n, k + n});
            }
    }

    // +Z follows the shoot and +X the sky, so fruit strings fall towards -X.
    void spray(int variant) {
        Seed key = seed.child("spray", variant);
        Rng r(key);
        Prototype p;
        p.name = "Plane shoot " + std::to_string(variant);
        auto stem = strands("Zigzag shoots", wood, twigs, Type::RoundBSpline);
        auto ribs = strands("Petioles and palmate veins", rib, foliage);
        auto strings = strands("Fruit strings", wood, fruit);
        Mesh m, balls;
        m.name = "Palmate leaves";
        m.default_part = foliage;
        m.double_sided = true;
        balls.name = "Seed balls";
        balls.default_part = fruit;
        balls.default_material = ball;
        auto shoot = [&](Seed bud, Vec3 from, Vec3 dir, float len, float thick) {
            Rng b(bud);
            int joints = std::max(3, int(len / .078f));
            std::vector<Vec3> pts{from, from};
            std::vector<float> w{thick, thick};
            Vec3 pos = from;
            Vec3 side = normalize(cross(dir, Vec3{1, 0, 0}) + Vec3{.001f, 0, 0});
            for (int i = 1; i <= joints; ++i) {
                float t = float(i) / joints, sign = i % 2 ? 1.f : -1.f;
                Vec3 wander = b.unit_sphere() * .10f;
                dir = normalize(dir + side * (.20f * sign) + wander + Vec3{.05f, 0, 0});
                pos += dir * (len / joints);
                pts.push_back(pos);
                w.push_back(lerpf(thick, .0019f, t));
                Seed leaf = bud.child("leaf", i);
                Rng q(leaf);
                if (t < .1f || !q.chance(retention)) continue;
                Vec3 axis = side * (sign * q.range(.7f, 1.2f));
                axis += dir * q.range(.2f, .9f);
                axis = normalize(axis + Vec3{q.range(-1.1f, .1f), 0, 0});
                Vec3 roll = q.unit_sphere() * .55f;
                Vec3 face = normalize(Vec3{1, 0, 0} + roll);
                int tint = std::clamp(int(1.1f + 1.7f * t + q.range(-1.2f, 1.2f)), 0, 3);
                float size = q.range(.125f, .195f) * (1 - .22f * t) * (1 - .5f * spring);
                blade(m, ribs, leaf.child("blade"), pos, axis, face, size, lamina[tint]);
            }
            pts.push_back(pos);
            w.push_back(.0013f);
            stem.add_strand(pts, w, b.range(-.5f, .5f));
            if (b.chance(.38f)) {
                Vec3 foot = pts[pts.size() / 2];
                float drop = b.range(.07f, .13f);
                Vec3 sway = b.unit_sphere() * .35f;
                Vec3 down = normalize(Vec3{-1, 0, 0} + sway);
                int beads = b.range_int(1, 3);
                Vec3 end = foot + down * (drop + .042f * (beads - 1));
                strings.add_strand({foot, lerp(foot, end, .5f), end}, {.0011f, .0009f, .0008f});
                for (int k = 0; k < beads; ++k) achenes(balls, end - down * (.042f * k), b.range(.0125f, .0165f));
            }
            return pts;
        };
        float len = r.range(.66f, .98f);
        auto axis = shoot(key.child("axis"), {}, up, len, .0068f);
        int side_shoots = 6 + variant % 2;
        for (int j = 0; j < side_shoots; ++j) {
            Seed branch = key.child("fork", j);
            Rng f(branch);
            float t = .04f + .72f * (j + f.uniform()) / side_shoots;
            float sign = j % 2 ? 1.f : -1.f;
            Vec3 dir{f.range(-.5f, .5f), sign * f.range(.7f, 1.2f), f.range(.55f, 1.2f)};
            float extent = len * f.range(.38f, .68f);
            shoot(branch, axis[size_t(t * (axis.size() - 1))], normalize(dir), extent, .0038f);
        }
        p.curves.push_back(std::move(stem));
        if (!balls.empty()) {
            geom_ops::compute_normals(balls);
            p.meshes.push_back(std::move(balls));
            p.curves.push_back(std::move(strings));
        }
        if (!m.empty()) {
            geom_ops::compute_normals(m);
            p.meshes.push_back(std::move(m));
            p.curves.push_back(std::move(ribs));
        }
        prototype(std::move(p));
    }

    // Generous dome, widest just below the middle, held clear of the traffic.
    float crown_radius(float u) const {
        float v = u < .40f ? (.40f - u) / .62f : (u - .40f) / .63f;
        return std::pow(std::max(0.f, 1 - v * v), .56f);
    }

    void limb(Seed key, int node, Vec3 toward, float run, float rise, int order, int steps, float lay) {
        Rng r(key);
        Vec3 origin = tree.nodes[node].pos;
        Vec3 side = cross(up, toward);
        float sway = r.range(-.14f, .14f);
        float turn = r.uniform() * kTwoPi;
        for (int j = 1; j <= steps; ++j) {
            float t = float(j) / steps, bump = std::sin(kPi * t);
            Vec3 wander = r.unit_sphere() * (.013f * (run + rise) * bump);
            Vec3 p = origin + toward * (run * std::pow(t, lay)) + up * (rise * (t + .10f * std::sin(kTwoPi * t)))
                   + side * (run * (sway * t + .10f * std::sin(5.5f * t + turn) * bump)) + wander;
            node = grow(p, node, limbs, order);
        }
    }

    void framework() {
        // The leader persists as a sinuous axis well up into the dome.
        Vec3 side = cross(up, radial(phase));
        float crest = height * .84f;
        top = -1;
        for (float z = -.6f;;) {
            float t = saturate(z / height);
            float drift = .30f * std::sin(5 * t + phase) + .13f * std::sin(12 * t);
            Vec3 p = up * z + lean * t + side * (drift * smoothstep(.12f, .5f, t)) + radial(phase) * (.4f * drift * t);
            top = grow(p, top, bole, 0);
            if (z < fork_z) fork = top;
            if (z >= crest) break;
            z = std::min(crest, z + (z < 1.5f ? .13f : .29f));
        }
        Rng r(seed.child("fork"));
        int count = 9;
        for (int i = 0; i < count; ++i) {
            Seed key = seed.child("scaffold", i);
            Rng b(key);
            float u = std::pow((i + .5f * b.uniform()) / count, 1.1f);
            float z = lerpf(fork_z, height * .60f, u);
            int from = fork;
            while (from < top && tree.nodes[from].pos.z < z) ++from;
            if (b.chance(.35f * env.wind_damage)) continue;
            float angle = phase + i * divergence + b.range(-.25f, .25f);
            float run = reach * b.range(.58f, .74f) * (1 - .42f * u);
            float tip_z = height * lerpf(b.range(.36f, .56f), .86f, u);
            int first = int(tree.nodes.size());
            limb(key.child("path"), from, radial(angle), run, std::max(1.2f, tip_z - z), 1, 17, .86f);
            for (int j = 0; j < 4; ++j) {
                Seed arm = key.child("arm", j);
                Rng a(arm);
                int start = first + 4 + int(12.f * (j + .7f * a.uniform()) / 4);
                float bearing = angle + (j % 2 ? 1.f : -1.f) * a.range(.5f, 1.2f);
                float out_run = reach * a.range(.28f, .46f) * (1 - .3f * u);
                float climb = height * a.range(.03f, .20f);
                limb(arm.child("path"), start, radial(bearing), out_run, climb, 2, 9, .95f);
            }
        }
    }

    void canopy() {
        std::vector<Vec3> sites;
        Rng r(seed.child("light"));
        Vec3 offset = r.unit_sphere() * 13;
        float base = height * .255f;
        int goal = int(2700 * std::pow(height / 24, 1.5f));
        for (int tries = 0; goal > 0 && tries < 90000; ++tries) {
            float u = r.uniform();
            float a = r.uniform() * kTwoPi;
            float d = std::pow(r.uniform(), .36f);
            float z = lerpf(base, height, u);
            Vec3 lobes = radial(a) * 1.6f + up * (u * 2.6f) + offset;
            float rim = reach * crown_radius(u) * (1 + .42f * gradient_noise(lobes));
            Vec3 p = lean * u + radial(a) * (d * rim) + up * z;
            if (gradient_noise(p * Vec3{.30f, .30f, .42f} + offset) + .35f * gradient_noise(p * .8f) < -.03f) continue;
            sites.push_back(p);
            --goal;
        }
        colonize(std::move(sites), seed.child("ramify"), .36f, .72f, up * .10f, .6f, fork + 4);
    }

    void leaves() {
        int count = int(tree.nodes.size());
        std::vector<char> parent(count);
        for (auto& n : tree.nodes)
            if (n.parent >= 0) parent[n.parent] = 1;
        for (int i = 0; i < count; ++i) {
            const auto& n = tree.nodes[i];
            bool tip = !parent[i];
            if (n.part == roots || n.radius > .022f) continue;
            Seed key = seed.child("shoot", i);
            Rng r(key);
            float level = saturate(n.pos.z / height);
            float scorch = smoothstep(.05f, .85f, env.burn_severity * 1.25f - .5f * level);
            if (r.chance(.95f * scorch) || r.chance(.3f * env.wind_damage)) continue;
            float drift = gradient_noise(n.pos * .45f + grain);
            int shoots = tip ? 2 : int(r.chance(.85f));
            if (!tip && r.chance(.25f)) ++shoots;
            for (int k = 0; k < shoots; ++k) {
                Vec3 d = heading(i);
                Vec3 side = normalize(cross(d, up + r.unit_sphere() * .4f)) * ((i + k) % 2 ? 1.f : -1.f);
                float splay = tip && !k ? .15f : r.range(.7f, 1.4f);
                Vec3 dir = normalize(d + side * splay + up * (r.range(-.35f, .40f) - .4f * env.snow_load));
                InstanceState st;
                st.instance_id = uint32_t(key.value + k);
                st.scorch = scorch;
                float light = r.range(.84f, 1.14f) * lerpf(.85f, 1.05f, level);
                st.tint_scale = Vec3{1 + .22f * drift, 1 + .04f * drift, 1 - .2f * drift} * light;
                Vec3 face = up + flat(n.pos) * .35f + r.unit_sphere() * .28f;
                float size = r.range(.82f, 1.2f);
                int id = r.range_int(0, spray_types - 1);
                out.instances[id].add(orient(n.pos, dir, face, size), st);
            }
        }
    }

    float flare(float theta, float z, float r) const {
        float t = std::max(z - deck * float(street), 0.f) / (1.7f * radius);
        float lobe = .5f + .5f * std::cos(5 * theta + phase + .8f * std::sin(2 * theta + phase));
        // Old pavement trees swell into burrs above the root collar.
        float burr = gradient_noise(radial(theta) * 1.3f + up * (z * .8f) + grain);
        return r * (std::exp(-2.4f * t) * (.10f + .40f * lobe * lobe) + .075f * burr * (1 - smoothstep(.6f, 1.f, z / fork_z)));
    }

    Skin skin(const Spot& s) const {
        Skin k;
        Vec3 q{s.ring.x, s.ring.y, s.s};
        float cloud = fbm(q * 1.3f + grain, 3);
        float fine = gradient_noise(q * Vec3{66, 66, 40} + grain);
        // Plates fall at different times. Each noise field is the scar map of
        // one season, and every fresher scar cuts through all the older ones.
        Vec3 w = q + Vec3{gradient_noise(q * 9 + grain), gradient_noise(q * 9 - grain), gradient_noise(q * 7)} * .045f;
        float size = lerpf(1.7f, 1.f, smoothstep(.05f, .32f, s.r));
        auto scar = [&](float freq, Vec3 shift) {
            Vec3 c = w * Vec3{freq, freq, freq * .56f} * size + shift;
            return gradient_noise(c) + .30f * gradient_noise(c * 2.3f + shift);
        };
        float z = std::max(0.f, s.p.z);
        float height_bias = .22f * smoothstep(1.5f, .5f * height, z) - .10f * (1 - smoothstep(.3f, 2.4f, z));
        float n1 = scar(5.6f, grain) - .17f + height_bias;
        float n2 = scar(6.6f, grain * 1.9f + Vec3{4, 1, 7}) - .02f + .6f * height_bias;
        float n3 = scar(9.5f, grain * .6f - Vec3{3, 8, 2}) + .06f;
        Vec3 cream = lerp(Vec3{.52f, .485f, .335f}, Vec3{.455f, .455f, .275f}, saturate(.5f + 1.6f * cloud));
        Vec3 olive = lerp(Vec3{.205f, .218f, .138f}, Vec3{.265f, .262f, .185f}, saturate(.5f + fine));
        Vec3 tan = Vec3{.315f, .248f, .168f};
        Vec3 aged = Vec3{.150f, .132f, .104f};
        float e = .028f; // feather, close to one bark vertex
        float fresh = smoothstep(-e, e, n1), second = smoothstep(-e, e, n2), third = smoothstep(-e, e, n3);
        k.rgb = lerp(aged, tan, third);
        k.rgb = lerp(k.rgb, olive, second);
        k.rgb = lerp(k.rgb, cream, fresh);
        k.nir = lerpf(lerpf(lerpf(.24f, .33f, third), .37f, second), .53f, fresh);
        // The torn lip of the older plate throws a thin shadow.
        float lip = std::max((1 - smoothstep(0, .06f, -n1)) * (1 - fresh), (1 - smoothstep(0, .05f, -n2)) * (1 - second) * (1 - fresh));
        k.rgb = k.rgb * (1 - .34f * lip) * (1 + .10f * fine + .12f * cloud);
        float thick = std::min(.0042f, .014f * s.r);
        k.lift = thick * ((1 - fresh) + .7f * (1 - second) + .6f * (1 - third)) + .0007f * fine;
        k.ao = 1 - .35f * lip;
        // Shoots keep a plain olive-brown rind until they start to peel.
        float peel = smoothstep(.022f, .05f, s.r);
        k.rgb = lerp(Vec3{.200f, .172f, .105f} * (1 + .25f * cloud), k.rgb, peel);
        k.nir = lerpf(.33f, k.nir, peel);
        if (s.part == bole || s.part == roots) {
            if (s.part == bole) k.lift += flare(s.theta, s.p.z, s.r);
            float old = smoothstep(.1f, .5f, .15f + 1.1f * env.age * env.age + .7f * cloud - .52f * z);
            Vec2 cell = worley_noise(q * Vec3{17, 17, 10} + Vec3(.5f * gradient_noise(q * 13)) + grain);
            float plate = smoothstep(.02f, .22f, cell.y - cell.x);
            Vec3 scale = lerp(Vec3{.052f, .043f, .034f}, Vec3{.178f, .160f, .130f}, plate) * (1 + .2f * fine);
            k.rgb = lerp(k.rgb, scale, .92f * old);
            k.nir = lerpf(k.nir, .11f + .14f * plate, old);
            k.lift += old * std::min(.010f, .04f * s.r) * (plate - .4f);
            k.ao *= lerpf(1, .4f + .6f * plate, old);
            // Exhaust film and splash low down, algae on the shaded side.
            float grime = (1 - smoothstep(.1f, 1.1f, z)) * (.25f + .3f * env.weathering);
            k.rgb = k.rgb * (1 - .5f * grime);
            float algae = smoothstep(.35f, .9f, .4f + .45f * s.n.y + cloud + .3f * env.moisture - .16f * z);
            k.rgb = lerp(k.rgb, {.095f, .118f, .050f}, .42f * algae);
        }
        k.tone = .45f * cloud;
        float burn = smoothstep(0, .3f, env.burn_severity * (1.1f + .8f * cloud) - z / height) * (env.burn_severity > 0);
        k.rgb = lerp(k.rgb, {.017f, .015f, .014f}, burn);
        k.nir = lerpf(k.nir, .035f, burn);
        return k;
    }

    // Finished surface under fallen leaves: pit, pavement, or carriageway.
    float ground_level(float x, float y) const {
        Vec3 p{x, y, 0};
        if (street) {
            if (std::max(std::abs(x), std::abs(y)) < pit) return deck - .035f + .05f * std::exp(-length_sq(p) / (radius * radius * 4)) + .02f * fbm(p * 5 + grain, 3);
            return std::abs(x) < half_x && std::abs(y) < half_y ? deck + heave(p) : 0;
        }
        float edge = length(p) / (.7f * reach) + .45f * gradient_noise(p * .6f + grain);
        float mound = .04f + .06f * fbm(p * 1.2f + grain, 4) + .12f * std::exp(-length_sq(p) / (radius * radius * 9));
        return lerpf(mound, -.07f, smoothstep(.55f, 1.f, edge));
    }

    // Surface roots lift the flags nearest the pit.
    float heave(Vec3 p) const {
        float lift = gradient_noise(normalize(p) * 1.3f + grain) + .25f;
        return .045f * env.age * std::max(0.f, lift) * (1 - smoothstep(pit, pit + 1.5f, length(p)));
    }

    void boulevard() {
        CutoutVolume pad;
        pad.half_extents = {half_x + .2f, half_y + .2f, 1};
        pad.blend_width = 2.5f;
        pad.surface_material = mat_id(B::AsphaltWeathered);
        out.cutouts.push_back(pad);

        // Bedding shows as dark sanded joints between the flags.
        Mesh hole;
        hole.name = "Paving bed";
        hole.default_material = joint;
        hole.default_part = paving;
        float z = deck - .012f;
        std::array<std::array<float, 4>, 4> strips{{{-half_x, -half_y, half_x, -pit}, {-half_x, pit, half_x, half_y},
                                                    {-half_x, -pit, -pit, pit}, {pit, -pit, half_x, pit}}};
        for (auto [x0, y0, x1, y1] : strips) {
            uint32_t k = uint32_t(hole.positions.size());
            hole.positions.insert(hole.positions.end(), {{x0, y0, z}, {x1, y0, z}, {x1, y1, z}, {x0, y1, z}});
            hole.indices.insert(hole.indices.end(), {k, k + 1, k + 2, k, k + 2, k + 3});
        }
        SurfaceAttrs low;
        low.height_above_ground = .45f;
        hole.attrs.assign(hole.positions.size(), low);
        geom_ops::compute_normals(hole);
        out.meshes.push_back(std::move(hole));

        auto block = [&](const char* name, Vec3 half, float bevel, MaterialId mat, PartId part) {
            Prototype p;
            p.name = name;
            Mesh m = geom_ops::make_beveled_box(half, bevel, mat, part);
            m.attrs.assign(m.positions.size(), low);
            p.meshes.push_back(std::move(m));
            return prototype(std::move(p));
        };
        auto stone = [](uint64_t id, Rng& r, float lo, float hi) {
            InstanceState st;
            st.instance_id = uint32_t(id);
            st.tint_scale = Vec3(r.range(lo, hi));
            st.weathering = r.range(.1f, .6f);
            return st;
        };
        uint32_t flag = block("Paving flag", {.296f, .296f, .04f}, .006f, slab, paving);
        uint32_t sett = block("Granite sett", {.094f, .044f, .05f}, .008f, granite, paving);
        uint32_t curbstone = block("Kerbstone", {.446f, .075f, .16f}, .014f, granite, kerb);
        int nx = int(std::round((half_x - .15f) / .3f)), ny = int(std::round((half_y - .15f) / .3f));
        for (int j = 0; j < ny; ++j)
            for (int i = 0; i < nx; ++i) {
                Rng r(seed.child("flag", j * 100 + i));
                Vec3 p{.6f * (i - .5f * (nx - 1)), .6f * (j - .5f * (ny - 1)), 0};
                if (std::max(std::abs(p.x), std::abs(p.y)) < pit + .5f) continue;
                float lift = heave(p);
                float dx = heave(p + Vec3{.2f, 0, 0}) - lift, dy = heave(p + Vec3{0, .2f, 0}) - lift;
                Vec3 tilt = up - Vec3{dx, dy, 0} * 4.f + r.unit_sphere() * .006f;
                p.z = deck - .04f + lift + r.range(-.003f, .003f);
                out.instances[flag].add(orient(p, tilt, {1, 0, 0}, 1), stone(uint64_t(j * 100 + i), r, .78f, 1.18f));
            }
        // Three courses of setts frame the tree pit.
        for (int side = 0; side < 4; ++side)
            for (int course = 0; course < 3; ++course)
                for (int i = 0; i < 12; ++i) {
                    Rng r(seed.child("sett", side * 1000 + course * 100 + i));
                    Vec3 d = radial(kHalfPi * side), along = cross(up, d);
                    float row = pit + .045f + .1f * course;
                    float off = .2f * (i - 5.5f) + (course % 2 ? .05f : -.05f);
                    if (std::abs(off) > row + .06f) continue;
                    Vec3 p = d * row + along * off;
                    p.z = deck - .05f + heave(p) + r.range(-.006f, .006f);
                    Vec3 tilt = up + r.unit_sphere() * .03f;
                    out.instances[sett].add(orient(p, tilt, along, 1), stone(uint64_t(5000 + side * 100 + i), r, .62f, 1.22f));
                }
        for (int side = 0; side < 4; ++side) {
            Vec3 d = radial(kHalfPi * side), along = cross(up, d);
            float run = side % 2 ? half_x : half_y, rim = (side % 2 ? half_y : half_x) - .075f;
            int count = std::max(1, int(std::round(2 * run / .9f)));
            for (int i = 0; i < count; ++i) {
                Rng r(seed.child("kerb", side * 100 + i));
                Vec3 p = d * (rim + r.range(-.003f, .003f)) + along * (2 * run * ((i + .5f) / count - .5f));
                p.z = deck - .155f + r.range(-.004f, .004f);
                float fit = 2 * run / count / .9f;
                Mat4 xf = Mat4::from_basis(along * fit, -d, up, p);
                out.instances[curbstone].add(xf, stone(uint64_t(7000 + side * 100 + i), r, .82f, 1.15f));
            }
        }
        Mesh marks;
        marks.name = "Edge lines";
        marks.default_part = paint;
        marks.default_material = line;
        for (float sign : {-1.f, 1.f})
            for (int i = 0; i < 40; ++i) {
                float x0 = lerpf(-half_x - 1.5f, half_x + 1.5f, i / 40.f), x1 = lerpf(-half_x - 1.5f, half_x + 1.5f, (i + 1) / 40.f);
                float y = sign * (half_y + .42f);
                uint32_t k = uint32_t(marks.positions.size());
                marks.positions.insert(marks.positions.end(), {{x0, y - .05f, .004f}, {x1, y - .05f, .004f}, {x1, y + .05f, .004f}, {x0, y + .05f, .004f}});
                marks.indices.insert(marks.indices.end(), {k, k + 1, k + 2, k, k + 2, k + 3});
            }
        marks.attrs.assign(marks.positions.size(), low);
        geom_ops::compute_normals(marks);
        out.meshes.push_back(std::move(marks));
    }

    void floor() {
        auto& h = out.terrain_hint;
        h.slope_deg = 0;
        h.relief_amplitude = 0;
        h.ground_material = h.accent_material = mat_id(street ? B::AsphaltWeathered : B::MossLichen);
        h.accent_radius = reach * .9f;
        h.scatter_grass = !street;
        h.grass_density = street ? 0.f : 2.2f;
        h.preferred_target_z = height * .37f;
        h.preferred_camera_dist = height * 1.3f;
        if (street) boulevard();
        float field = street ? pit : .7f * reach;
        soil_sheet("Tree pit soil", loam, street ? pit + .01f : field * 1.3f, street ? 70 : 140,
                   [&](float x, float y) { return street ? ground_level(clampf(x, -.89f, .89f), clampf(y, -.89f, .89f)) : ground_level(x, y); },
                   [&](Vec3 p) {
                       float green = smoothstep(.02f, .4f, fbm(p * 3.f + grain, 3) + .3f * env.moisture);
                       return Vec4{lerp(Vec3{.074f, .055f, .037f}, Vec3{.054f, .071f, .025f}, green), lerpf(.16f, .35f, green)};
                   });
        std::vector<uint32_t> cast;
        for (int i = 0; i < 5; ++i) {
            Seed key = seed.child("litter", i);
            Prototype p;
            p.name = "Plane leaf litter " + std::to_string(i);
            Mesh m, balls;
            m.name = "Shed leaves";
            m.default_part = litter;
            m.double_sided = true;
            balls.name = "Dropped seed balls";
            balls.default_part = litter;
            balls.default_material = ball;
            auto ribs = strands("Shed petioles", dry, litter);
            for (int j = 0; j < 3; ++j) {
                Rng r(key.child("leaf", j));
                Vec2 d = r.disk() * .22f;
                float lift = r.range(.010f, .026f);
                bool fresh = r.chance(.45f + .4f * gold);
                Vec3 face = normalize(up + r.unit_sphere() * .22f);
                Vec3 axis = radial(r.uniform() * kTwoPi);
                axis = normalize(axis - face * dot(axis, face));
                blade(m, ribs, key.child("cast", j), {d.x, d.y, lift}, axis, face, r.range(.11f, .17f), fresh ? dry : mould, true);
            }
            if (i % 2) achenes(balls, {.05f, -.04f, .014f}, .0145f);
            geom_ops::compute_normals(m);
            p.meshes.push_back(std::move(m));
            if (!balls.empty()) {
                geom_ops::compute_normals(balls);
                p.meshes.push_back(std::move(balls));
            }
            p.curves.push_back(std::move(ribs));
            cast.push_back(prototype(std::move(p)));
        }
        auto drop = [&](Rng& r, Vec3 p, uint64_t id) {
            p.z = std::max(0.f, ground_level(p.x, p.y)) + .003f;
            InstanceState st;
            st.instance_id = uint32_t(id);
            st.tint_scale = Vec3(r.range(.6f, 1.25f));
            Vec3 tilt = up + r.unit_sphere() * .06f;
            Vec3 face = radial(r.uniform() * kTwoPi);
            out.instances[cast[id % cast.size()]].add(orient(p, tilt, face, r.range(.75f, 1.15f)), st);
        };
        for (int i = 0; i < int(260 + 1500 * gold); ++i) {
            Rng r(seed.child("cast", i));
            float bearing = r.uniform() * kTwoPi;
            drop(r, radial(bearing) * (radius * 1.5f + reach * .9f * std::sqrt(r.uniform())), uint64_t(i));
        }
        // Wind and street sweepers bank the fall against the kerb and the pit.
        for (int i = 0; street && i < int(210 + 900 * gold); ++i) {
            Rng r(seed.child("gutter", i));
            float x = r.range(-half_x, half_x);
            float away = .03f + .30f * std::pow(r.uniform(), 2.2f);
            float side = r.chance(.5f) ? 1.f : -1.f;
            bool inside = i % 4 == 0;
            Vec3 p = inside ? Vec3{pit * r.range(-.9f, .9f), side * pit * r.range(.35f, .9f), 0} : Vec3{x, side * (half_y + away), 0};
            drop(r, p, uint64_t(i + 9000));
        }
        auto tufts = tussocks(sward, mat_id(B::DryGrass), street ? .11f : .24f, .0024f, .16f + .3f * gold, 34);
        int count = street ? 420 : 2600;
        for (int i = 0; i < count; ++i) {
            Rng r(seed.child("tuft", i));
            float bearing = r.uniform() * kTwoPi;
            Vec3 p = radial(bearing) * (radius * 1.7f + field * 1.15f * std::sqrt(r.uniform()));
            if (street && i % 2) {
                // Weeds root in the joints and along the back of the kerb.
                float x = .6f * std::round(r.range(-half_x, half_x) / .6f), y = r.range(-half_y, half_y) * .93f;
                bool turn = r.chance(.5f);
                p = turn ? Vec3{x, y, 0} : Vec3{y * half_x / half_y, .3f + .6f * std::floor(x * half_y / half_x / .6f), 0};
                if (gradient_noise(p * .9f + grain) < .02f) continue;
            } else if (street && std::max(std::abs(p.x), std::abs(p.y)) > pit - .05f) continue;
            else if (gradient_noise(p * (street ? 2.4f : .7f) + grain) < r.range(-.35f, .5f)) continue;
            p.z = std::max(0.f, ground_level(p.x, p.y)) - (street && i % 2 ? .012f : 0.f);
            InstanceState st;
            st.instance_id = uint32_t(i);
            st.tint_scale = Vec3(r.range(.72f, 1.2f));
            Vec3 face = radial(r.uniform() * kTwoPi);
            float size = r.range(.5f, 1.35f) * (street && i % 2 ? .5f : 1.f);
            out.instances[tufts[i % tufts.size()]].add(orient(p, up, face, size), st);
        }
        // Plates of shed bark curl on the ground round the bole.
        Mesh flakes;
        flakes.name = "Shed bark plates";
        flakes.default_part = litter;
        flakes.default_material = bark;
        flakes.double_sided = true;
        for (int i = 0; i < 90; ++i) {
            Rng r(seed.child("flake", i));
            float bearing = r.uniform() * kTwoPi;
            Vec3 c = radial(bearing) * (radius * 1.35f + 2.4f * std::pow(r.uniform(), 1.6f));
            c.z = std::max(0.f, ground_level(c.x, c.y)) + .004f;
            float a = r.uniform() * kTwoPi;
            Vec3 u = radial(a), v = cross(up, u);
            float len = r.range(.035f, .13f), wide = len * r.range(.35f, .7f), curl = r.range(.15f, .5f);
            Vec3 rgb = lerp(Vec3{.17f, .15f, .115f}, Vec3{.36f, .27f, .17f}, r.uniform());
            uint32_t k = uint32_t(flakes.positions.size());
            for (int m = 0; m < 12; ++m) {
                float t = kTwoPi * m / 12;
                float rag = r.range(.72f, 1.1f);
                float x = std::cos(t) * rag, y = std::sin(t) * rag;
                flakes.positions.push_back(c + u * (x * len) + v * (y * wide) + up * (curl * wide * y * y));
            }
            flakes.positions.push_back(c + up * .002f);
            for (int m = 0; m < 13; ++m) {
                flakes.vertex_albedo.emplace_back(rgb, .34f);
                flakes.attrs.push_back(SurfaceAttrs{});
            }
            for (uint32_t m = 0; m < 12; ++m) flakes.indices.insert(flakes.indices.end(), {k + 12, k + m, k + (m + 1) % 12});
        }
        geom_ops::compute_normals(flakes);
        compact(flakes);
        out.meshes.push_back(std::move(flakes));
    }

    void build() {
        for (int i = 0; i < spray_types; ++i) spray(i);
        framework();
        canopy();
        thicken(.0046f);
        int collar = 0;
        while (tree.nodes[collar].pos.z < .24f) ++collar;
        // Paving confines the visible root spread to the pit.
        surface_roots(seed.child("roots"), collar, 5, phase, street ? 1.7f : 4.2f);
        // Coarsen with girth, so a veteran costs no more than a young tree.
        float grade = std::max(1.f, std::sqrt(height * radius / 9.5f));
        wrap([&](const Spot& s) { return skin(s); },
             [&](float z, float r) { return grade * (r < .032f ? .20f : r < .08f ? .042f : z < 3.f ? .0105f : z < fork_z + 1 ? .0155f : .0235f); },
             .0195f);
        leaves();
        floor();
        finish(810, 1.04f);
    }
};

bool generate(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out = {};
    out.asset_name = "london_plane_tree";
    out.category = "vegetation.tree";
    Plane(out, seed, params, env).build();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("london_plane_tree", "vegetation.tree", "London plane (Platanus x acerifolia) on a paved boulevard island", generate)
