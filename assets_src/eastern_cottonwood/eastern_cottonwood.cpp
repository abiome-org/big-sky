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
constexpr int cobble_types = 7;

struct Cottonwood : Woody {
    PartId stone = out.register_part("River cobble", "ground.rock");
    PartId snags = out.register_part("Dead spurs", "tree.deadwood");
    MaterialId rib, dry, mould, silt, sedge, drift;
    std::array<MaterialId, 4> lamina;
    float gold, retention, spring, phase, reach, fork_z, river;
    int fork = 0;
    Vec3 lean, grain;

    Cottonwood(AssetGeometry& asset, Seed key, const AssetParams& params, const EnvState& e) : Woody(asset, key, e) {
        tree.name = "Populus deltoides";
        Rng r(seed.child("habit"));
        float h = r.range(26.f, 30.5f) * (.68f + .48f * env.age);
        height = clampf(params.get_float("height", h), 6, 45);
        float dbh = height * r.range(.047f, .055f) * (.52f + .74f * env.age);
        radius = .5f * clampf(params.get_float("dbh", dbh), .12f, 3.f);
        float spread = height * r.range(.80f, .90f);
        reach = .5f * clampf(params.get_float("spread", spread), .3f * height, 1.3f * height);
        phase = r.uniform() * kTwoPi;
        river = r.uniform() * kTwoPi;
        fork_z = height * r.range(.155f, .195f);
        lean = radial(river) * (height * r.range(.015f, .035f)) + Vec3{.05f * env.wind_damage * height, 0, 0};
        grain = r.unit_sphere() * 21;
        gold = smoothstep(.62f, .77f, env.season);
        spring = 1 - smoothstep(.27f, .43f, env.season);
        retention = smoothstep(.14f, .28f, env.season) * (1 - smoothstep(.82f, .95f, env.season));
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
            cork.roughness = .94f;
            cork.ior = 1.38f;
            cork.coat_roughness = .85f;
            cork.weathering_tint = rgb * .45f;
            cork.density_kg_m3 = 370;
            cork.combustibility = .41f;
            return lib.register_material(cork);
        };
        bark = rind("Cottonwood ash-grey cork", {.17f, .15f, .125f}, .21f, MicroDetailType::BarkFissure, 118, .5f);
        wood = rind("Cottonwood shoot", {.165f, .145f, .092f}, .30f, MicroDetailType::WoodGrain, 80, .2f);
        drift = rind("Silvered driftwood", {.29f, .265f, .225f}, .36f, MicroDetailType::WoodGrain, 52, .4f);

        auto leaf = lib.get(mat_id(B::PonderosaNeedleLive));
        leaf.roughness = .50f;
        leaf.roughness_variation = .07f;
        leaf.coat_weight = .22f;
        leaf.coat_roughness = .46f;
        leaf.bump_strength = .04f;
        leaf.density_kg_m3 = 520;
        auto pigment = [&](const std::string& name, Vec3 reflect, Vec3 through, float nir, float nir_through) {
            leaf.name = name;
            leaf.reflectance = spectrum(reflect, nir);
            leaf.transmittance = spectrum(through, nir_through);
            leaf.weathering_tint = reflect * .7f;
            return lib.register_material(leaf);
        };
        // Chlorophyll fades unevenly, so the crown is banded green and gold
        // for a fortnight before it turns throughout.
        for (int i = 0; i < 4; ++i) {
            float turn = smoothstep(.03f + .17f * i, .46f + .17f * i, gold);
            Vec3 green = lerp(Vec3{.056f, .101f, .028f}, Vec3{.088f, .147f, .036f}, i / 3.f);
            green = lerp(green, {.115f, .19f, .03f}, .6f * spring);
            Vec3 amber = lerp(Vec3{.425f, .285f, .020f}, Vec3{.385f, .207f, .015f}, i / 3.f);
            Vec3 body = lerp(green, amber, turn);
            // Yellowed tissue still scatters more at 850 nm than in the red.
            lamina[i] = pigment("Cottonwood lamina " + std::to_string(i), body, body * Vec3{.74f, .84f, .5f},
                                lerpf(.463f, .51f, turn), .44f);
        }
        rib = pigment("Flattened petiole", lerp(Vec3{.24f, .26f, .07f}, Vec3{.55f, .37f, .06f}, gold),
                      {.06f, .07f, .016f}, .46f, .2f);
        leaf.coat_weight = .04f;
        leaf.roughness = .82f;
        dry = pigment("Shed cottonwood leaf", {.36f, .22f, .062f}, {.12f, .07f, .018f}, .45f, .2f);
        mould = pigment("Weathered cottonwood leaf", {.145f, .098f, .055f}, {.03f, .02f, .01f}, .29f, .1f);
        auto mud = lib.get(mat_id(B::SierraSoil));
        mud.name = "River silt";
        mud.reflectance = spectrum({.205f, .165f, .118f}, .27f);
        mud.bump_scale = 34;
        mud.bump_strength = .22f;
        silt = lib.register_material(mud);
        auto turf = lib.get(mat_id(B::LiveGrass));
        turf.name = "Bank wildrye";
        turf.reflectance = spectrum({.075f, .105f, .036f}, .47f);
        turf.transmittance = spectrum({.045f, .065f, .018f}, .33f);
        turf.coat_weight = .05f;
        turf.roughness = .64f;
        sedge = lib.register_material(turf);
    }

    // Deltoid blade. The flat base runs almost square to the petiole, and the
    // rounded teeth fade out before the drawn tip.
    void blade(Mesh& m, CurveSet& ribs, Seed key, Vec3 at, Vec3 axis, Vec3 facing, float len, MaterialId mat,
               bool shed = false) {
        Rng r(key);
        Vec3 side = normalize(cross(facing, axis));
        Vec3 n = cross(axis, side);
        float stalk = len * (shed ? r.range(.3f, .5f) : r.range(.62f, .88f));
        float half = len * r.range(.46f, .55f);
        float fold = shed ? r.range(.05f, .5f) : r.range(-.02f, .22f);
        float bow = shed ? r.range(-.4f, .3f) : r.range(-.05f, .28f);
        float twist = r.range(-.3f, .3f);
        float tone = r.range(-.7f, .7f);
        Vec3 base = at + axis * stalk + n * (.10f * stalk);
        auto spine = [&](float t) { return base + axis * (len * t) - n * (len * bow * t * t); };
        ribs.add_strand({at, lerp(at, base, .5f) + n * (.07f * stalk), base, spine(.45f) + n * .0004f, spine(.95f)},
                        {.0011f, .0010f, .0009f, .0006f, .0001f}, tone);
        constexpr std::array<float, 14> rows{0, .02f, .06f, .12f, .19f, .27f, .35f, .43f, .51f, .60f, .69f, .79f, .89f, 1};
        for (int i = 0; i < int(rows.size()); ++i) {
            float t = rows[i];
            float shoulder = std::sqrt(std::max(0.f, 1 - std::pow(1 - std::min(1.f, t / .27f), 2.3f)));
            // Ends keep a sliver of width: a point would leave corners without a normal.
            float w = half * std::max(.02f, shoulder * std::pow(1 - t, .70f) * (1.06f - .50f * smoothstep(.42f, .93f, t)));
            for (int j = -2; j <= 2; ++j) {
                float u = j * .5f, v = std::abs(u);
                float scallop = v < 1 || t > .82f || t < .05f ? 0 : (i % 2 ? .075f : -.045f);
                float back = -.075f * v * shoulder * (1 - smoothstep(.05f, .4f, t));
                Vec3 p = spine(t + back) + side * (u * w * (1 + scallop))
                       + n * (w * (fold * v + twist * u * t + .05f * std::sin(9 * t + tone * 4) * v * v));
                m.positions.push_back(p);
                SurfaceAttrs a;
                a.color_jitter = clampf(tone - .25f * (1 - v) + .2f * t, -1, 1);
                a.ao = .88f + .12f * t;
                a.sky_exposure = .8f;
                a.height_above_ground = shed ? .02f : 3.f;
                m.attrs.push_back(a);
                if (i && j > -2) {
                    uint32_t k = uint32_t(m.positions.size()) - 1;
                    m.indices.insert(m.indices.end(), {k - 6, k - 5, k, k - 6, k, k - 1});
                    m.face_materials.insert(m.face_materials.end(), {mat, mat});
                }
            }
        }
    }

    // +Z follows the shoot and +X faces the light. Petioles hinge, so blades
    // hang across the wind at every angle and the crown glitters.
    void spray(int variant) {
        Seed key = seed.child("spray", variant);
        Rng r(key);
        Prototype p;
        p.name = "Cottonwood shoot " + std::to_string(variant);
        auto stem = strands("Leafy twigs", wood, twigs, Type::RoundBSpline);
        auto ribs = strands("Petioles and midribs", rib, foliage);
        Mesh m;
        m.name = "Deltoid leaves";
        m.default_part = foliage;
        m.double_sided = true;
        auto shoot = [&](Seed bud, Vec3 from, Vec3 dir, float len, float thick) {
            Rng b(bud);
            int joints = std::max(4, int(len / .062f));
            std::vector<Vec3> pts{from, from};
            std::vector<float> w{thick, thick};
            Vec3 pos = from;
            for (int i = 1; i <= joints; ++i) {
                float t = float(i) / joints;
                Vec3 wander = b.unit_sphere() * .13f;
                dir = normalize(dir + wander + Vec3{.05f, 0, 0});
                pos += dir * (len / joints);
                pts.push_back(pos);
                w.push_back(lerpf(thick, .0017f, t));
                Seed leaf = bud.child("leaf", i);
                Rng q(leaf);
                if (t < .16f || !q.chance(retention)) continue;
                Vec3 lateral = radial(i * divergence + q.range(-.5f, .5f));
                lateral = normalize(lateral - dir * dot(lateral, dir));
                Vec3 droop{q.range(-1.5f, .2f), 0, 0};
                Vec3 axis = normalize(lateral + dir * q.range(.1f, .8f) + droop);
                Vec3 roll = q.unit_sphere() * .95f;
                Vec3 face = normalize(Vec3{.85f, 0, .1f} + roll);
                int tint = std::clamp(int(1.2f + 1.6f * t + q.range(-1.2f, 1.2f)), 0, 3);
                float size = q.range(.078f, .118f) * (1 - .4f * spring);
                blade(m, ribs, leaf.child("blade"), pos, axis, face, size, lamina[tint]);
            }
            pts.push_back(pos);
            w.push_back(.0012f);
            stem.add_strand(pts, w, b.range(-.5f, .5f));
            return pts;
        };
        float len = r.range(.72f, 1.06f);
        auto axis = shoot(key.child("axis"), {}, up, len, .0062f);
        int side_shoots = 6 + variant % 3;
        for (int j = 0; j < side_shoots; ++j) {
            Seed fork_key = key.child("fork", j);
            Rng f(fork_key);
            float t = .05f + .72f * (j + f.uniform()) / side_shoots;
            Vec3 dir = radial(j * divergence + f.range(-.4f, .4f));
            dir *= f.range(.7f, 1.2f);
            dir = normalize(dir + up * f.range(.5f, 1.2f));
            float extent = len * f.range(.38f, .68f);
            shoot(fork_key, axis[size_t(t * (axis.size() - 1))], dir, extent, .0034f);
        }
        p.curves.push_back(std::move(stem));
        if (!m.empty()) {
            geom_ops::compute_normals(m);
            p.meshes.push_back(std::move(m));
            p.curves.push_back(std::move(ribs));
        }
        prototype(std::move(p));
    }

    // Broad vase: narrow at the fork, widest two thirds up, domed on top.
    float crown_radius(float u) const {
        float v = u < .50f ? (.50f - u) / .72f : (u - .50f) / .53f;
        return std::sqrt(std::max(0.f, 1 - v * v));
    }

    int limb(Seed key, int node, Vec3 toward, float run, float rise, int order, int steps) {
        Rng r(key);
        Vec3 origin = tree.nodes[node].pos;
        Vec3 side = cross(up, toward);
        float sway = r.range(-.10f, .10f);
        float turn = r.uniform() * kTwoPi;
        float sag = r.range(.03f, .13f);
        for (int j = 1; j <= steps; ++j) {
            float t = float(j) / steps, arc = std::sin(kPi * t);
            Vec3 wander = r.unit_sphere() * (.012f * (run + rise) * arc);
            Vec3 p = origin + toward * (run * (std::pow(t, 1.12f) + .06f * std::sin(8 * t + turn) * arc))
                   + side * (run * (sway * t + .10f * std::sin(6 * t + turn) * arc))
                   + up * (rise * (t + sag * std::sin(kTwoPi * t))) + wander;
            node = grow(p, node, limbs, order);
        }
        return node;
    }

    void framework() {
        int node = -1;
        Vec3 side = cross(up, radial(river));
        for (float z = -.7f;;) {
            float t = saturate(z / fork_z);
            Vec3 p = up * z + lean * (t * .4f) + side * (.10f * std::sin(4 * t + phase) * t);
            node = grow(p, node, bole, 0);
            if (z >= fork_z) break;
            z = std::min(fork_z, z + (z < 1.6f ? .14f : .3f));
        }
        fork = node;
        // Three or four co-dominant leaders carry the crown. Each divides into
        // heavy ascending limbs well inside the foliage.
        Rng r(seed.child("fork"));
        int leaders = 3 + int(r.chance(.55f));
        for (int i = 0; i < leaders; ++i) {
            Seed key = seed.child("leader", i);
            Rng b(key);
            float angle = phase + kTwoPi * i / leaders + b.range(-.32f, .32f);
            int from = fork - int(b.range(0, 5));
            float z0 = tree.nodes[from].pos.z;
            float run = reach * b.range(.40f, .62f) * (i ? 1 : .4f);
            float rise = height * b.range(.70f, .84f) - z0;
            if (b.chance(.35f * env.wind_damage)) rise *= .3f;
            int first = int(tree.nodes.size());
            limb(key.child("path"), from, radial(angle), run, rise, 1, 22);
            int arms = 5;
            for (int j = 0; j < arms; ++j) {
                Seed arm = key.child("arm", j);
                Rng a(arm);
                float t = .16f + .62f * (j + .7f * a.uniform()) / arms;
                int start = first + int(t * 21);
                float bearing = angle + (j % 2 ? 1.f : -1.f) * a.range(.45f, 1.25f);
                float z = tree.nodes[start].pos.z;
                float out_run = reach * a.range(.40f, .66f) * (1.15f - .5f * t);
                float level = height * a.range(.52f, .80f);
                float climb = std::max(1.f, (level - z) * a.range(.65f, 1.f));
                int steps = std::max(6, int((out_run + climb) / .75f));
                limb(arm.child("path"), start, radial(bearing), out_run, climb, 2, steps);
            }
        }
        // Low limb stubs that died back when the canopy closed.
        for (int i = 0; i < 5; ++i) {
            Rng b(seed.child("spur", i));
            int from = std::max(8, fork - 1 - int(b.range(0, 6)));
            Vec3 dir = radial(phase + .8f + i * divergence);
            dir = normalize(dir + up * b.range(.1f, .7f));
            float w = radius * b.range(.07f, .13f);
            float len = b.range(.5f, 1.5f);
            Vec3 p = tree.nodes[from].pos + dir * radius;
            int n = grow(p, from, snags, 2);
            for (int j = 0; j < 3; ++j) {
                p += (dir + b.unit_sphere() * .3f) * (len / 3);
                n = grow(p, n, snags, 2);
            }
            spurs.push_back({n, w});
        }
    }
    std::vector<std::pair<int, float>> spurs;

    void canopy() {
        std::vector<Vec3> sites;
        Rng r(seed.child("light"));
        Vec3 offset = r.unit_sphere() * 13;
        float floor_z = height * .22f;
        int goal = int(3100 * std::pow(height / 28, 1.5f) * std::pow(reach / (.42f * height), 1.4f));
        for (int tries = 0; goal > 0 && tries < 90000; ++tries) {
            float u = r.uniform();
            float a = r.uniform() * kTwoPi;
            float d = std::pow(r.uniform(), .36f);
            float z = lerpf(floor_z, height, u);
            Vec3 lobes = radial(a) * 1.5f + up * (u * 2.4f) + offset;
            float rim = reach * crown_radius(u) * (1 + .46f * gradient_noise(lobes));
            Vec3 p = lean * (z / height) + radial(a) * (d * rim) + up * z;
            // Billowing foliage masses with deep recesses between them.
            float mass = gradient_noise(p * Vec3{.27f, .27f, .36f} + offset);
            if (mass + .35f * gradient_noise(p * .75f + offset) < -.005f) continue;
            sites.push_back(p);
            --goal;
        }
        colonize(std::move(sites), seed.child("ramify"), .40f, .78f, up * .16f, .6f, fork + 1);
    }

    void leaves() {
        int count = int(tree.nodes.size());
        std::vector<char> parent(count);
        for (auto& n : tree.nodes)
            if (n.parent >= 0) parent[n.parent] = 1;
        for (int i = 0; i < count; ++i) {
            const auto& n = tree.nodes[i];
            bool tip = !parent[i];
            if (n.part == roots || n.part == snags || n.radius > .024f) continue;
            Seed key = seed.child("shoot", i);
            Rng r(key);
            float level = saturate(n.pos.z / height);
            float scorch = smoothstep(.05f, .85f, env.burn_severity * 1.25f - .5f * level);
            if (r.chance(.95f * scorch) || r.chance(.3f * env.wind_damage)) continue;
            int shoots = tip ? 3 : 1 + int(r.chance(.62f));
            float drift_tone = gradient_noise(n.pos * .33f + grain);
            for (int k = 0; k < shoots; ++k) {
                Vec3 d = heading(i);
                Vec3 spread = r.unit_sphere();
                spread = normalize(spread - d * dot(spread, d));
                float splay = tip && !k ? .15f : r.range(.6f, 1.35f);
                float sag = r.range(-.35f, .45f) - .4f * env.snow_load;
                Vec3 dir = normalize(d + spread * splay + up * sag);
                InstanceState st;
                st.instance_id = uint32_t(key.value + k);
                st.scorch = scorch;
                float light = r.range(.82f, 1.15f) * lerpf(.84f, 1.05f, level);
                st.tint_scale = Vec3{1 + .24f * drift_tone, 1 + .04f * drift_tone, 1 - .2f * drift_tone} * light;
                Vec3 face = up + flat(n.pos) * .35f + r.unit_sphere() * .35f;
                float size = r.range(.82f, 1.22f);
                int id = r.range_int(0, spray_types - 1);
                out.instances[id].add(orient(n.pos, dir, face, size), st);
            }
        }
    }

    float flare(float theta, float z, float r) const {
        float t = std::max(z, 0.f) / (1.5f * radius);
        float lobe = .5f + .5f * std::cos(6 * theta + phase + .8f * std::sin(2 * theta + phase));
        float swell = gradient_noise(radial(theta) * 1.1f + up * (z * .55f) + grain);
        return r * (std::exp(-2.1f * t) * (.12f + .46f * lobe * lobe) + .085f * swell * (1 - smoothstep(.5f, .97f, z / fork_z)));
    }

    Skin skin(const Spot& s) const {
        Skin k;
        // Wind two opposing helices around the stem. Where their furrows
        // cross, the ridges break into long interlaced diamonds.
        float gauge = lerpf(15.f, 7.6f, smoothstep(.08f, .7f, s.r));
        auto helix = [&](float pitch) {
            float a = std::atan2(s.ring.y, s.ring.x) + pitch * s.s / std::max(.12f, s.r);
            return Vec3{std::cos(a) * s.r * gauge, std::sin(a) * s.r * gauge, s.s * .72f};
        };
        Vec3 raw{s.ring.x, s.ring.y, s.s};
        Vec3 warp = Vec3(.42f * gradient_noise(raw * Vec3{6, 6, 2.4f} + grain));
        float f1 = std::abs(gradient_noise(helix(.13f) + warp + grain));
        float f2 = std::abs(gradient_noise(helix(-.15f) + warp - grain));
        float cut = std::min(f1, f2 * 1.25f);
        float ridge = smoothstep(.012f, .125f, cut);
        float crack = gradient_noise(raw * Vec3{21, 21, 34} + grain);
        float fibre = gradient_noise(raw * Vec3{62, 62, 7} + grain);
        float cloud = fbm(raw * Vec3{1.7f, 1.7f, .9f} + grain, 3);
        float old = smoothstep(.055f, .24f, s.r + .03f * cloud);
        ridge *= 1 - .35f * smoothstep(.16f, .42f, crack);
        float depth = std::min(.046f, .062f * s.r + .006f) * old;
        k.lift = depth * (ridge - .62f + .16f * fibre + .2f * crack);
        // Ash-grey crests above cinnamon furrows. High limbs stay smooth and
        // yellowish grey until the cork thickens.
        Vec3 crest = Vec3{.225f, .205f, .178f} * (1 + .22f * cloud + .20f * fibre);
        // Furrows on the boughs are shallow and still show paler inner cork.
        Vec3 deep = lerp(Vec3{.150f, .133f, .105f}, Vec3{.047f, .034f, .024f}, smoothstep(.14f, .46f, s.r));
        Vec3 smooth_rgb = Vec3{.265f, .245f, .178f} * (1 + .26f * cloud + .10f * crack);
        k.rgb = lerp(smooth_rgb, lerp(deep, crest, ridge), old);
        k.nir = lerpf(.34f, .10f + .14f * ridge, old);
        k.ao = lerpf(1, .22f + .78f * ridge, old * smoothstep(.08f, .4f, s.r));
        k.tone = .7f * cloud + .35f * fibre;
        if (s.part == bole) k.lift += flare(s.theta, s.p.z, s.r);
        float z = std::max(0.f, s.p.z);
        if (s.part == bole || s.part == roots) {
            // Flood silt dusts the butt up to an old high-water line.
            float line = .55f + .15f * cloud;
            float dust = (1 - smoothstep(line - .22f, line + .05f, z)) * (.35f + .4f * ridge);
            k.rgb = lerp(k.rgb, {.20f, .165f, .12f}, .55f * dust);
            float moss = smoothstep(.12f, .5f, cloud + .35f * env.moisture) * (1 - smoothstep(.1f, 1.5f, z));
            k.rgb = lerp(k.rgb, {.058f, .072f, .024f}, .5f * moss);
            k.nir = lerpf(k.nir, .36f, .5f * moss);
        }
        float burn = smoothstep(0, .3f, env.burn_severity * (1.1f + .8f * cloud) - z / height) * (env.burn_severity > 0);
        k.rgb = lerp(k.rgb, {.017f, .015f, .014f}, burn);
        k.nir = lerpf(k.nir, .035f, burn);
        return k;
    }

    float extent() const { return .86f * reach; }

    float ground_level(float x, float y) const {
        Vec3 p{x, y, 0};
        float edge = length(p) / extent() + .42f * gradient_noise(p * .42f + grain);
        float along = dot(p, cross(up, radial(river)));
        float ripple = .012f * std::sin(17 * dot(p, radial(river)) + 2.4f * gradient_noise(p * 1.3f)) * smoothstep(.2f, .6f, bar(p));
        float mound = .05f + .085f * fbm(p * .75f + grain, 4) + .02f * std::sin(along * .8f) + ripple
                    + .22f * std::exp(-length_sq(p) / (radius * radius * 7));
        return lerpf(mound, -.09f, smoothstep(.60f, 1.f, edge));
    }

    // Share of open river bar, rather than vegetated bank, at a point.
    float bar(Vec3 p) const {
        float side = dot(p, radial(river)) / extent();
        return smoothstep(-.02f, .42f, side + .42f * gradient_noise(p * .5f - grain));
    }

    void floor() {
        auto& h = out.terrain_hint;
        h.slope_deg = 0;
        h.relief_amplitude = 0;
        h.ground_material = mat_id(B::MossLichen);
        h.accent_material = mat_id(B::MossLichen);
        h.accent_radius = reach * .95f;
        h.grass_density = 1.5f;
        h.preferred_target_z = height * .37f;
        h.preferred_camera_dist = height * 1.3f;
        float field = extent();
        soil_sheet("Bank silt", silt, field * 1.3f, 150, [&](float x, float y) { return ground_level(x, y); },
                   [&](Vec3 p) {
                       float sand = bar(p);
                       float damp = smoothstep(-.1f, .4f, fbm(p * .9f + grain, 3) + .5f * env.moisture - .2f);
                       Vec3 bank = lerp(Vec3{.085f, .062f, .038f}, Vec3{.062f, .072f, .028f}, damp);
                       Vec3 fresh = lerp(Vec3{.172f, .147f, .110f}, Vec3{.098f, .081f, .058f}, damp);
                       // Meet the surrounding turf in color as well as height.
                       float rim = smoothstep(.50f, .95f, length(p) / field + .42f * gradient_noise(p * .42f + grain));
                       Vec3 rgb = lerp(lerp(bank, fresh, sand), {.064f, .072f, .036f}, rim);
                       return Vec4{rgb, lerpf(lerpf(.24f, .29f, sand), .34f, rim)};
                   });
        // Water-rounded cobbles, sorted coarse on the bar and sparse inland.
        std::vector<uint32_t> cobbles;
        constexpr std::array<Vec3, 4> rock_rgb{Vec3{.235f, .222f, .20f}, Vec3{.145f, .138f, .13f},
                                               Vec3{.27f, .205f, .15f}, Vec3{.34f, .325f, .29f}};
        for (int i = 0; i < cobble_types; ++i) {
            Seed key = seed.child("cobble", i);
            Rng r(key);
            RockOptions o;
            o.part = stone;
            o.subdivisions = 3;
            o.fracture_planes = 3;
            o.fracture_strength = .05f;
            o.ridge_strength = .035f;
            o.micro_roughness = .012f;
            o.flatten_bottom = .08f;
            float width = r.range(.62f, .88f);
            float thick = r.range(.38f, .60f);
            Mesh m = geom_ops::make_displaced_rock(key, {1, width, thick}, o);
            Vec3 body = rock_rgb[i % rock_rgb.size()];
            for (Vec3 p : m.positions) {
                float vein = smoothstep(.02f, .0f, std::abs(gradient_noise(p * 1.6f + grain))) * float(i % 3 == 0);
                Vec3 rgb = body * (1 + .28f * fbm(p * 5, 3));
                m.vertex_albedo.emplace_back(lerp(rgb, {.44f, .42f, .38f}, .7f * vein), 1.12f * body.x);
            }
            Prototype p;
            p.name = "River cobble " + std::to_string(i);
            p.meshes.push_back(std::move(m));
            cobbles.push_back(prototype(std::move(p)));
        }
        for (int i = 0; i < 5200; ++i) {
            Rng r(seed.child("stone", i));
            float bearing = r.uniform() * kTwoPi;
            Vec3 p = radial(bearing) * (field * 1.06f * std::sqrt(r.uniform()));
            float open = bar(p);
            float bed = open * (.62f + .9f * gradient_noise(p * .8f + grain)) + .015f;
            if (length(p) < radius * 1.9f || !r.chance(bed)) continue;
            float size = .022f + .15f * std::pow(r.uniform(), 3.4f) * (.35f + .65f * open);
            float z = ground_level(p.x, p.y);
            if (z < -.03f) continue;
            p.z = z + size * r.range(-.10f, .16f);
            InstanceState st;
            st.instance_id = uint32_t(i);
            st.tint_scale = Vec3(r.range(.62f, 1.22f));
            Vec3 tilt = up + r.unit_sphere() * .22f;
            Vec3 face = radial(r.uniform() * kTwoPi);
            out.instances[cobbles[i % cobbles.size()]].add(orient(p, tilt, face, size), st);
        }
        std::vector<uint32_t> cast;
        for (int i = 0; i < 5; ++i) {
            Seed key = seed.child("litter", i);
            Prototype p;
            p.name = "Cottonwood leaf litter " + std::to_string(i);
            Mesh m;
            m.name = "Shed leaves";
            m.default_part = litter;
            m.double_sided = true;
            auto ribs = strands("Shed petioles", dry, litter);
            for (int j = 0; j < 8; ++j) {
                Rng r(key.child("leaf", j));
                Vec2 d = r.disk() * .24f;
                float lift = r.range(.004f, .022f);
                bool fresh = r.chance(.18f + .65f * gold);
                Vec3 face = normalize(up + r.unit_sphere() * .28f);
                Vec3 axis = radial(r.uniform() * kTwoPi);
                axis = normalize(axis - face * dot(axis, face));
                blade(m, ribs, key.child("cast", j), {d.x, d.y, lift}, axis, face, r.range(.07f, .105f),
                      fresh ? dry : mould, true);
            }
            geom_ops::compute_normals(m);
            p.meshes.push_back(std::move(m));
            p.curves.push_back(std::move(ribs));
            cast.push_back(prototype(std::move(p)));
        }
        for (int i = 0; i < int(1500 + 2600 * gold); ++i) {
            Rng r(seed.child("cast", i));
            float bearing = r.uniform() * kTwoPi;
            Vec3 p = radial(bearing) * (radius * 1.4f + field * .95f * std::pow(r.uniform(), .7f));
            if (r.chance(.55f * bar(p))) continue;
            p.z = std::max(0.f, ground_level(p.x, p.y)) + .003f;
            InstanceState st;
            st.instance_id = uint32_t(i);
            st.tint_scale = Vec3(r.range(.6f, 1.25f));
            Vec3 tilt = up + r.unit_sphere() * .09f;
            Vec3 face = radial(r.uniform() * kTwoPi);
            out.instances[cast[i % cast.size()]].add(orient(p, tilt, face, r.range(.8f, 1.2f)), st);
        }
        auto tufts = tussocks(sedge, mat_id(B::DryGrass), .40f, .0030f, .24f + .4f * gold, 60);
        for (int i = 0; i < 4200; ++i) {
            Rng r(seed.child("tuft", i));
            float bearing = r.uniform() * kTwoPi;
            Vec3 p = radial(bearing) * (radius * 1.7f + field * 1.1f * std::pow(r.uniform(), .62f));
            float far = length(p) / field;
            float patch = 1.1f * gradient_noise(p * .5f + grain) + .4f - 1.05f * bar(p) - .8f * smoothstep(.6f, 1.15f, far);
            if (patch < r.range(-.45f, .75f)) continue;
            p.z = std::max(0.f, ground_level(p.x, p.y));
            InstanceState st;
            st.instance_id = uint32_t(i);
            st.tint_scale = Vec3(r.range(.72f, 1.2f));
            Vec3 face = radial(r.uniform() * kTwoPi);
            out.instances[tufts[i % tufts.size()]].add(orient(p, up, face, r.range(.5f, 1.35f)), st);
        }
        // Flood wrack lodges against the upstream side of the butt.
        auto sticks = strands("Drift and dropped twigs", drift, litter, Type::RoundBSpline);
        Vec3 upstream = cross(up, radial(river));
        for (int i = 0; i < 170; ++i) {
            Rng r(seed.child("stick", i));
            bool wrack = i < 16;
            float bearing = r.uniform() * kTwoPi;
            Vec3 a = radial(bearing) * (radius * 1.5f + field * .85f * std::sqrt(r.uniform()));
            Vec3 d = radial(r.uniform() * kTwoPi);
            float len = r.range(.10f, .42f);
            float w = r.range(.003f, .012f);
            if (wrack) {
                a = upstream * (radius * r.range(1.4f, 3.6f));
                a += radial(river) * (radius * r.range(-2.2f, 2.2f));
                d = normalize(radial(river) + r.unit_sphere() * 1.1f);
                len = r.range(.14f, .5f);
                w = r.range(.008f, .034f);
            }
            float stack = wrack ? r.range(0, .05f) : 0;
            std::vector<Vec3> pts;
            for (int j = 0; j < 4; ++j) {
                Vec3 p = a + d * (len * (j - 1.5f)) + r.unit_sphere() * (.24f * len);
                p.z = std::max(0.f, ground_level(p.x, p.y)) + w + stack + .003f;
                pts.push_back(p);
            }
            sticks.add_strand(pts, {w, w * .85f, w * .58f, w * .24f}, r.range(-.8f, .8f));
        }
        out.curves.push_back(std::move(sticks));
    }

    void build() {
        for (int i = 0; i < spray_types; ++i) spray(i);
        framework();
        canopy();
        thicken(.0046f);
        // Dead spurs carry no foliage, so the pipe model starves them.
        for (auto [tip, w] : spurs)
            for (int n = tip, j = 0; j < 4; ++j, n = tree.nodes[n].parent) tree.nodes[n].radius = w * (.55f + .15f * j);
        int collar = 0;
        while (tree.nodes[collar].pos.z < .28f) ++collar;
        surface_roots(seed.child("roots"), collar, 6, phase, 3.9f);
        // Coarsen with girth, so a veteran costs no more than a young tree.
        float grade = std::max(1.f, std::sqrt(height * radius / 15.f));
        wrap([&](const Spot& s) { return skin(s); },
             [&](float z, float r) { return grade * (r < .035f ? .22f : r < .09f ? .075f : z < 3.f ? .0165f : r < .3f ? .042f : .030f); },
             .021f);
        leaves();
        floor();
        finish(760, 1.04f);
    }
};

bool generate(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out = {};
    out.asset_name = "eastern_cottonwood";
    out.category = "vegetation.tree";
    Cottonwood(out, seed, params, env).build();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("eastern_cottonwood", "vegetation.tree", "Riverbank eastern cottonwood (Populus deltoides)", generate)
