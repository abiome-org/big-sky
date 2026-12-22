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
constexpr int fern_types = 3;

struct Alder : Woody {
    PartId cones = out.register_part("Woody strobiles and catkins", "tree.cone");
    PartId ferns = out.register_part("Sword fern", "ground.fern");
    PartId stone = out.register_part("Stream stones", "ground.rock");
    PartId velvet = out.register_part("Trunk moss", "ground.moss");
    MaterialId rib, dry, mould, humus, sward, cone, catkin, frond;
    std::array<MaterialId, 4> lamina;
    float fall, retention, spring, phase, reach, crown;
    int top = 0;
    Vec3 lean, grain;

    Alder(AssetGeometry& asset, Seed key, const AssetParams& params, const EnvState& e) : Woody(asset, key, e) {
        tree.name = "Alnus rubra";
        Rng r(seed.child("habit"));
        float h = r.range(16.6f, 19.8f) * (.64f + .52f * env.age);
        height = clampf(params.get_float("height", h), 3, 34);
        float dbh = height * r.range(.0225f, .0265f) * (.66f + .52f * env.age);
        radius = .5f * clampf(params.get_float("dbh", dbh), .05f, 1.1f);
        float spread = height * r.range(.40f, .46f);
        reach = .5f * clampf(params.get_float("spread", spread), .2f * height, .8f * height);
        phase = r.uniform() * kTwoPi;
        crown = height * r.range(.27f, .33f);
        lean = radial(phase) * (height * r.range(.02f, .05f)) + Vec3{.12f * env.wind_damage * height, 0, 0};
        grain = r.unit_sphere() * 19;
        // Nitrogen-fixing alders shed their leaves while they are still green.
        fall = smoothstep(.66f, .84f, env.season);
        spring = 1 - smoothstep(.24f, .40f, env.season);
        retention = smoothstep(.12f, .25f, env.season) * (1 - smoothstep(.74f, .92f, env.season));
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
            cork.roughness = .84f;
            cork.ior = 1.42f;
            cork.coat_roughness = .7f;
            cork.weathering_tint = rgb * Vec3{.5f, .54f, .4f};
            cork.density_kg_m3 = 370;
            cork.combustibility = .35f;
            return lib.register_material(cork);
        };
        bark = rind("Red alder lichened bark", {.31f, .305f, .275f}, .36f, MicroDetailType::LimeMortar, 84, .22f);
        wood = rind("Red alder twig", {.105f, .070f, .048f}, .26f, MicroDetailType::WoodGrain, 80, .2f);
        cone = rind("Alder strobile", {.082f, .049f, .030f}, .22f, MicroDetailType::BarkFissure, 210, .3f);
        catkin = rind("Alder catkin", {.155f, .092f, .040f}, .30f, MicroDetailType::None, 1, 0);

        auto leaf = lib.get(mat_id(B::PonderosaNeedleLive));
        leaf.roughness = .54f;
        leaf.roughness_variation = .08f;
        leaf.coat_weight = .20f;
        leaf.coat_roughness = .48f;
        leaf.bump_strength = .06f;
        leaf.bump_scale = 190;
        leaf.density_kg_m3 = 510;
        auto pigment = [&](const std::string& name, Vec3 reflect, Vec3 through, float nir, float nir_through) {
            leaf.name = name;
            leaf.reflectance = spectrum(reflect, nir);
            leaf.transmittance = spectrum(through, nir_through);
            leaf.weathering_tint = reflect * .7f;
            return lib.register_material(leaf);
        };
        for (int i = 0; i < 4; ++i) {
            float turn = smoothstep(.1f + .2f * i, .7f + .1f * i, fall);
            Vec3 green = lerp(Vec3{.036f, .080f, .021f}, Vec3{.064f, .121f, .027f}, i / 3.f);
            green = lerp(green, {.092f, .17f, .026f}, .7f * spring);
            Vec3 olive = lerp(Vec3{.125f, .125f, .032f}, Vec3{.205f, .150f, .040f}, i / 3.f);
            Vec3 body = lerp(green, olive, turn);
            lamina[i] = pigment("Alder lamina " + std::to_string(i), body, body * Vec3{.70f, .80f, .5f},
                                lerpf(.463f, .45f, turn), .43f);
        }
        rib = pigment("Alder petiole", {.17f, .15f, .055f}, {.05f, .05f, .015f}, .44f, .18f);
        leaf.coat_weight = .06f;
        leaf.roughness = .68f;
        frond = pigment("Sword fern pinna", {.032f, .072f, .017f}, {.022f, .046f, .009f}, .47f, .32f);
        leaf.coat_weight = .03f;
        leaf.roughness = .84f;
        dry = pigment("Shed alder leaf", {.175f, .118f, .050f}, {.07f, .045f, .016f}, .40f, .18f);
        mould = pigment("Alder leaf mould", {.078f, .050f, .029f}, {.02f, .013f, .006f}, .24f, .08f);
        auto duff = lib.get(mat_id(B::PineDuffLitter));
        duff.name = "Alder humus";
        duff.reflectance = spectrum({.050f, .036f, .023f}, .13f);
        duff.bump_scale = 42;
        humus = lib.register_material(duff);
        auto turf = lib.get(mat_id(B::LiveGrass));
        turf.name = "Streamside sedge";
        turf.reflectance = spectrum({.044f, .086f, .019f}, .49f);
        turf.transmittance = spectrum({.028f, .054f, .011f}, .34f);
        turf.coat_weight = .1f;
        turf.roughness = .56f;
        sward = lib.register_material(turf);
    }

    // Each lateral vein is pressed into the blade and ends in a coarse lobe
    // with finer teeth on it. The very edge is rolled under.
    void blade(Mesh& m, CurveSet& ribs, Seed key, Vec3 at, Vec3 axis, Vec3 facing, float len, MaterialId mat,
               bool shed = false) {
        Rng r(key);
        Vec3 side = normalize(cross(facing, axis));
        Vec3 n = cross(axis, side);
        float stalk = len * r.range(.16f, .26f);
        float half = len * r.range(.30f, .36f);
        float fold = shed ? r.range(.2f, .9f) : r.range(.02f, .26f);
        float bow = shed ? r.range(-.5f, .3f) : r.range(-.05f, .30f);
        float tone = r.range(-.7f, .7f);
        Vec3 base = at + axis * stalk + n * (.1f * stalk);
        auto spine = [&](float t) { return base + axis * (len * t) - n * (len * bow * t * t); };
        ribs.add_strand({at, base, spine(.5f) + n * .0004f, spine(.96f)}, {.0009f, .0008f, .0005f, .0001f}, tone);
        constexpr int rows = 18;
        for (int i = 0; i <= rows; ++i) {
            float t = float(i) / rows;
            // Ends keep a sliver of width: a point would leave corners without a normal.
            float w = half * std::pow(std::max(.012f, std::sin(kPi * std::pow(t, .78f))), .74f);
            bool vein = i % 2 == 1;
            for (int j = -2; j <= 2; ++j) {
                float u = j * .5f, v = std::abs(u);
                float lobe = v < 1 ? 0 : (i % 4 == 1 ? .10f : vein ? .045f : -.035f);
                float sweep = .13f * v * (1 - t) * smoothstep(0, .12f, t);
                float press = (vein ? -.045f : .035f) * (v < 1 ? (v > 0 ? 1.f : .3f) : .5f);
                float rolled = v < 1 ? 0 : -.05f;
                Vec3 p = spine(std::min(1.f, t + sweep)) + side * (u * w * (1 + lobe)) + n * (w * (fold * v + press + rolled));
                m.positions.push_back(p);
                SurfaceAttrs a;
                a.color_jitter = clampf(tone + (vein ? .28f : -.14f) + (j ? 0 : .25f), -1, 1);
                a.ao = vein ? .78f : 1.f;
                a.sky_exposure = .8f;
                a.height_above_ground = shed ? .02f : 2.f;
                m.attrs.push_back(a);
                if (i && j > -2) {
                    uint32_t k = uint32_t(m.positions.size()) - 1;
                    m.indices.insert(m.indices.end(), {k - 6, k - 5, k, k - 6, k, k - 1});
                    m.face_materials.insert(m.face_materials.end(), {mat, mat});
                }
            }
        }
    }

    // Egg-shaped woody cone with spiral scales standing out at their tips.
    void strobile(Mesh& m, Vec3 at, Vec3 axis, float len) {
        Basis f = Basis::from_normal(axis);
        constexpr int rings = 9, sides = 10;
        uint32_t base = uint32_t(m.positions.size());
        for (int i = 0; i <= rings; ++i)
            for (int j = 0; j < sides; ++j) {
                float t = float(i) / rings;
                bool scale = (i + j) % 2;
                float w = .34f * len * std::pow(std::sin(kPi * clampf(t, .02f, .985f)), .62f) * (scale ? 1.16f : .80f);
                m.positions.push_back(at + f.to_world(radial(kTwoPi * j / sides)) * w + axis * (len * t));
                SurfaceAttrs a;
                a.ao = scale ? 1.f : .4f;
                a.color_jitter = scale ? .4f : -.6f;
                m.attrs.push_back(a);
                if (!i) continue;
                uint32_t k = base + uint32_t((i - 1) * sides), n = uint32_t((j + 1) % sides);
                m.indices.insert(m.indices.end(), {k + j, k + n, k + sides + n, k + j, k + sides + n, k + sides + j});
                m.face_materials.insert(m.face_materials.end(), {cone, cone});
            }
    }

    // +Z follows the shoot. Blades are held flat in tiers with +X to the sky.
    void spray(int variant) {
        Seed key = seed.child("spray", variant);
        Rng r(key);
        Prototype p;
        p.name = "Alder shoot " + std::to_string(variant);
        auto stem = strands("Zigzag twigs", wood, twigs, Type::RoundBSpline);
        auto ribs = strands("Petioles and midribs", rib, foliage);
        auto pollen = strands("Pendent catkins", catkin, cones, Type::RoundBSpline);
        Mesh m, fruit;
        m.name = "Alder leaves";
        m.default_part = foliage;
        m.double_sided = true;
        fruit.name = "Strobiles";
        fruit.default_part = cones;
        auto shoot = [&](Seed bud, Vec3 from, Vec3 dir, float len, float thick) {
            Rng b(bud);
            int joints = std::max(4, int(len / .058f));
            std::vector<Vec3> pts{from, from};
            std::vector<float> w{thick, thick};
            Vec3 pos = from;
            Vec3 side = normalize(cross(dir, Vec3{1, 0, 0}) + Vec3{.001f, 0, 0});
            for (int i = 1; i <= joints; ++i) {
                float t = float(i) / joints, sign = i % 2 ? 1.f : -1.f;
                Vec3 wander = b.unit_sphere() * .10f;
                dir = normalize(dir + side * (.13f * sign) + wander + Vec3{.04f, 0, 0});
                pos += dir * (len / joints);
                pts.push_back(pos);
                w.push_back(lerpf(thick, .0013f, t));
                Seed leaf = bud.child("leaf", i);
                Rng q(leaf);
                if (t < .12f || !q.chance(retention)) continue;
                Vec3 axis = side * (sign * q.range(.7f, 1.2f));
                axis += dir * q.range(.3f, 1.f);
                axis = normalize(axis + Vec3{q.range(-.85f, .15f), 0, 0});
                Vec3 roll = q.unit_sphere() * .55f;
                Vec3 face = normalize(Vec3{1, 0, 0} + roll);
                int tint = std::clamp(int(1.2f + 1.6f * t + q.range(-1.2f, 1.2f)), 0, 3);
                float size = q.range(.078f, .128f) * (1 - .45f * spring);
                blade(m, ribs, leaf.child("blade"), pos, axis, face, size, lamina[tint]);
            }
            pts.push_back(pos);
            w.push_back(.0009f);
            stem.add_strand(pts, w, b.range(-.5f, .5f));
            // Last year's cones persist in stiff clusters behind the leaves.
            if (b.chance(.62f)) {
                Vec3 node = pts[pts.size() / 2];
                int count = b.range_int(3, 6);
                for (int k = 0; k < count; ++k) {
                    Vec3 d = side * (k % 2 ? .8f : -.8f) + dir * b.range(.2f, 1.1f);
                    d = normalize(d - Vec3{b.range(.1f, .9f), 0, 0});
                    Vec3 foot = node + d * b.range(.018f, .034f);
                    stem.add_strand({node, node, lerp(node, foot, .5f), foot, foot}, {.0011f, .0011f, .001f, .001f, .001f});
                    strobile(fruit, foot, d, b.range(.016f, .024f));
                }
            }
            if (b.chance(.45f + .4f * (1 - retention))) {
                for (int k = 0; k < 3; ++k) {
                    Vec3 d = Vec3{-1.2f, 0, 0} + dir * b.range(.1f, .8f);
                    d = normalize(d + b.unit_sphere() * .3f);
                    float reach_c = b.range(.03f, .055f) * (1 + .9f * (1 - retention));
                    pollen.add_strand({pos, pos, pos + d * (.5f * reach_c), pos + d * reach_c, pos + d * reach_c},
                                      {.0008f, .0024f, .0031f, .0026f, .0008f}, b.range(-.5f, .5f));
                }
            }
            return pts;
        };
        float len = r.range(.66f, .94f);
        auto axis = shoot(key.child("axis"), {}, up, len, .0050f);
        int side_shoots = 6 + variant % 2;
        for (int j = 0; j < side_shoots; ++j) {
            Seed fork = key.child("fork", j);
            Rng f(fork);
            float t = .06f + .70f * (j + f.uniform()) / side_shoots;
            float sign = j % 2 ? 1.f : -1.f;
            Vec3 dir{f.range(-.45f, .45f), sign * f.range(.7f, 1.2f), f.range(.6f, 1.2f)};
            float extent = len * f.range(.38f, .66f);
            shoot(fork, axis[size_t(t * (axis.size() - 1))], normalize(dir), extent, .0028f);
        }
        p.curves.push_back(std::move(stem));
        if (!pollen.empty()) p.curves.push_back(std::move(pollen));
        if (!fruit.empty()) {
            geom_ops::compute_normals(fruit);
            p.meshes.push_back(std::move(fruit));
        }
        if (!m.empty()) {
            geom_ops::compute_normals(m);
            p.meshes.push_back(std::move(m));
            p.curves.push_back(std::move(ribs));
        }
        prototype(std::move(p));
    }

    // Narrow pyramid that rounds off as the leader loses its dominance.
    float crown_radius(float u) const {
        float point = std::pow(std::max(0.f, 1 - std::pow(std::max(u, 0.f), 1.75f)), .82f);
        return point * (.58f + .42f * smoothstep(-.02f, .26f, u));
    }

    void framework() {
        Vec3 side = cross(up, radial(phase));
        top = -1;
        for (float z = -.5f;;) {
            float t = saturate(z / height);
            float drift = .12f * std::sin(6.5f * t + phase) + .04f * std::sin(17 * t);
            Vec3 p = up * z + lean * (1.4f * t - .4f * t * t) + side * (drift * std::min(1.f, 4 * t));
            top = grow(p, top, bole, 0);
            if (z >= height) break;
            z = std::min(height, z + (z < 1.2f ? .10f : .19f));
        }
        int count = int(34 * (.6f + .4f * height / 18));
        for (int i = 0; i < count; ++i) {
            Seed key = seed.child("limb", i);
            Rng b(key);
            float u = std::pow((i + b.uniform()) / count, .95f) * .93f;
            float z = lerpf(crown, height, u);
            float angle = phase + i * divergence + b.range(-.35f, .35f);
            int node = 0;
            while (node < top && tree.nodes[node].pos.z < z) ++node;
            if (b.chance(.5f * env.wind_damage)) continue;
            float run = reach * crown_radius(u) * b.range(.60f, .92f) + .2f;
            float rise = b.range(.42f, .82f) + .75f * u;
            float settle = b.range(.45f, .95f) * (1 - .5f * u) + .7f * env.snow_load;
            float sweep = b.range(-.3f, .3f);
            Vec3 d = radial(angle), p = tree.nodes[node].pos;
            int steps = std::max(3, int(run * 1.2f / .25f));
            for (int j = 1; j <= steps; ++j) {
                float t = float(j) / steps;
                Vec3 wander = b.unit_sphere() * .13f;
                float slope = rise - settle * std::sin(kPi * std::min(1.f, t * 1.15f) * .6f) + .25f * t * t;
                p += normalize(d + cross(up, d) * (sweep * std::sin(3 * t)) + up * slope + wander) * (run * 1.2f / steps);
                node = grow(p, node, limbs, 1);
            }
        }
        // Shade-killed lower limbs stand as short grey stubs.
        for (int i = 0; i < 9; ++i) {
            Rng b(seed.child("stub", i));
            float z = b.range(.38f, 1.08f) * crown;
            int from = 0;
            while (tree.nodes[from].pos.z < z) ++from;
            Vec3 d = normalize(radial(phase + 1 + i * divergence) + up * b.range(-.1f, .4f));
            float len = b.range(.12f, .9f);
            Vec3 p = tree.nodes[from].pos + d * (radius * .7f);
            int n = grow(p, from, limbs, 2);
            for (int j = 0; j < 3; ++j) {
                p += (d + b.unit_sphere() * .22f) * (len / 3);
                n = grow(p, n, limbs, 2);
            }
            stubs.push_back(n);
        }
    }
    std::vector<int> stubs;

    void canopy() {
        std::vector<Vec3> sites;
        Rng r(seed.child("light"));
        Vec3 offset = r.unit_sphere() * 13;
        int goal = int(1500 * std::pow(height / 18, 1.6f));
        for (int tries = 0; goal > 0 && tries < 60000; ++tries) {
            float u = 1 - std::pow(r.uniform(), .64f);
            float a = r.uniform() * kTwoPi;
            float d = std::pow(r.uniform(), .38f);
            float z = lerpf(crown, height, u);
            Vec3 lobes = radial(a) * 1.7f + up * (u * 4) + offset;
            float rim = reach * crown_radius(u) * (1 + .42f * gradient_noise(lobes));
            Vec3 p = axis_at(0, top, z).first + radial(a) * (d * rim);
            p.z = z;
            // Tiers of foliage with sky showing between the limbs.
            if (gradient_noise(p * Vec3{.5f, .5f, 1.15f} + offset) < -.03f) continue;
            sites.push_back(p);
            --goal;
        }
        colonize(std::move(sites), seed.child("ramify"), .23f, .47f, up * .10f, .6f, int(tree.nodes.size() / 5));
    }

    void leaves() {
        int count = int(tree.nodes.size());
        std::vector<char> parent(count);
        for (auto& n : tree.nodes)
            if (n.parent >= 0) parent[n.parent] = 1;
        for (int s : stubs) parent[s] = 1;
        for (int i = 0; i < count; ++i) {
            const auto& n = tree.nodes[i];
            bool tip = !parent[i];
            if (n.part == roots || n.radius > .015f || (!tip && n.order == 0) || n.pos.z < crown * .8f) continue;
            if (std::any_of(stubs.begin(), stubs.end(), [&](int s) { return i <= s && i > s - 4; })) continue;
            Seed key = seed.child("shoot", i);
            Rng r(key);
            if (!tip && r.chance(.36f)) continue;
            float level = saturate(n.pos.z / height);
            float scorch = smoothstep(.05f, .85f, env.burn_severity * 1.25f - .4f * level);
            if (r.chance(.95f * scorch) || r.chance(.3f * env.wind_damage)) continue;
            float drift = gradient_noise(n.pos * .6f + grain);
            int shoots = tip ? 2 : 1;
            for (int k = 0; k < shoots; ++k) {
                Vec3 d = heading(i);
                Vec3 side = normalize(cross(d, up + r.unit_sphere() * .3f)) * ((i + k) % 2 ? 1.f : -1.f);
                float splay = tip && !k ? .15f : r.range(.7f, 1.3f);
                Vec3 dir = normalize(d + side * splay + up * (r.range(-.25f, .35f) - .4f * env.snow_load));
                InstanceState st;
                st.instance_id = uint32_t(key.value + k);
                st.scorch = scorch;
                float light = r.range(.84f, 1.14f) * lerpf(.84f, 1.05f, level);
                st.tint_scale = Vec3{1 + .2f * drift, 1 + .04f * drift, 1 - .15f * drift} * light;
                Vec3 face = up + flat(n.pos - axis_at(0, top, n.pos.z).first) * .3f + r.unit_sphere() * .25f;
                float size = r.range(.82f, 1.18f);
                int id = r.range_int(0, spray_types - 1);
                out.instances[id].add(orient(n.pos, dir, face, size), st);
            }
        }
    }

    float flare(float theta, float z, float r) const {
        float t = std::max(z, 0.f) / (2.1f * radius);
        float lobe = .5f + .5f * std::cos(5 * theta + phase + .7f * std::sin(2 * theta + phase));
        float swell = gradient_noise(radial(theta) * .9f + up * (z * .9f) + grain);
        return r * (std::exp(-2.3f * t) * (.10f + .42f * lobe * lobe) + .05f * swell);
    }

    Skin skin(const Spot& s) const {
        Skin k;
        Vec3 q{s.ring.x, s.ring.y, s.s};
        float cloud = fbm(q * Vec3{2.2f, 2.2f, 1.5f} + grain, 3);
        float fine = gradient_noise(q * 74 + grain);
        // The bark itself is greenish grey-brown with fine horizontal seams.
        float seam = smoothstep(.10f, .42f, gradient_noise(q * Vec3{8, 8, 52} + grain));
        Vec3 base = Vec3{.178f, .168f, .138f} * (1 + .30f * cloud + .16f * fine);
        base = lerp(base, {.074f, .062f, .048f}, .55f * seam);
        // Crustose lichens grow outwards from many centers until neighbors
        // touch, leaving thin dark lines between rounded pale thalli.
        Vec3 w = q + Vec3{gradient_noise(q * 6 + grain), gradient_noise(q * 6 - grain), gradient_noise(q * 5)} * .085f
               + Vec3{gradient_noise(q * 27), gradient_noise(q * 25 + grain), fine} * .012f;
        auto thalli = [&](float scale, Vec3 shift, float cover, float& tone) {
            Vec3 c = w * Vec3{scale, scale, scale * .72f} + shift;
            Vec2 cell = worley_noise(c);
            tone = value_noise(c * .37f + shift);
            float grown = cover + .95f * gradient_noise(c * .31f + shift);
            return (1 - smoothstep(grown - .10f, grown + .05f, cell.x)) * (.72f + .28f * smoothstep(0, .05f, cell.y - cell.x));
        };
        float t1, t2;
        float broad = thalli(6.2f, grain, .43f, t1);
        float small = thalli(17.f, grain * 1.7f, .38f, t2);
        float bole_like = smoothstep(.022f, .065f, s.r);
        Vec3 white = lerp(Vec3{.52f, .52f, .47f}, Vec3{.335f, .35f, .30f}, smoothstep(.25f, .8f, t1));
        Vec3 sage = lerp(Vec3{.36f, .385f, .325f}, Vec3{.56f, .55f, .50f}, t2);
        k.rgb = lerp(base, white * (1 + .10f * fine), .92f * broad * bole_like);
        k.rgb = lerp(k.rgb, sage * (1 + .12f * fine), .85f * small * bole_like);
        float pale = std::max(broad, small) * bole_like;
        k.nir = lerpf(.27f, .47f, pale);
        Vec3 young{.105f, .072f, .050f};
        k.rgb = lerp(young * (1 + .3f * cloud), k.rgb, smoothstep(.009f, .028f, s.r));
        k.lift = bole_like * (.0012f * pale - .0014f * seam + .0008f * fine);
        // Wart-like lenticels, and shallow plates on an old butt.
        Vec2 wart = worley_noise(q * Vec3{27, 27, 21} - grain);
        float bump = bole_like * (1 - smoothstep(.10f, .24f, wart.x)) * smoothstep(.1f, .3f, cloud + .25f);
        k.lift += .0032f * bump;
        k.rgb = lerp(k.rgb, {.105f, .084f, .062f}, .6f * bump);
        float z = std::max(0.f, s.p.z);
        if (s.part == bole || s.part == roots) {
            if (s.part == bole) k.lift += flare(s.theta, s.p.z, s.r);
            float old = smoothstep(.0f, .3f, .9f * env.age * env.age + .5f * cloud - .55f * z);
            Vec2 cell = worley_noise(q * Vec3{19, 19, 10} + grain);
            float plate = smoothstep(.02f, .16f, cell.y - cell.x);
            k.lift += old * std::min(.007f, .04f * s.r) * (plate - .5f);
            k.rgb = lerp(k.rgb, k.rgb * Vec3{.42f, .40f, .36f}, old * (1 - plate));
            k.ao = lerpf(1, .4f + .6f * plate, old);
            float moss = moss_cover(s.p, s.n);
            k.rgb = lerp(k.rgb, Vec3{.050f, .078f, .017f} * (1 + .5f * fine), moss);
            k.nir = lerpf(k.nir, .40f, moss);
            k.lift += .007f * moss * (.6f + fine);
        }
        k.tone = .5f * cloud;
        float burn = smoothstep(0, .3f, env.burn_severity * (1.1f + .8f * cloud) - z / height) * (env.burn_severity > 0);
        k.rgb = lerp(k.rgb, {.017f, .015f, .014f}, burn);
        k.nir = lerpf(k.nir, .035f, burn);
        return k;
    }

    float moss_cover(Vec3 p, Vec3 n) const {
        float shade = .5f + .5f * n.y;
        float patch = fbm(p * Vec3{4.5f, 4.5f, 2.2f} + grain, 3);
        float level = std::max(p.z, 0.f) / (.12f * height * (.6f + env.moisture));
        return .93f * smoothstep(.02f, .34f, .62f * shade + .8f * patch + .15f - .85f * level) * (env.burn_severity < .2f);
    }

    // Raise short moss shoots off the finished bark so the silhouette of the
    // butt softens as well as its color.
    void moss() {
        const Mesh& m = out.meshes.front();
        auto fur = strands("Feather moss", mat_id(B::MossLichen), velvet);
        for (size_t i = 0; i < m.indices.size(); i += 3) {
            Vec3 a = m.positions[m.indices[i]];
            if (a.z < -.02f || a.z > .2f * height || (m.face_parts[i / 3] != bole && m.face_parts[i / 3] != roots)) continue;
            Vec3 u = m.positions[m.indices[i + 1]] - a, v = m.positions[m.indices[i + 2]] - a;
            Vec3 c = cross(u, v);
            float area = .5f * length(c);
            if (area < 1e-9f) continue;
            Vec3 n = normalize(c);
            float cover = moss_cover(a, n);
            if (cover < .3f) continue;
            Rng r(seed.child("moss", i));
            int count = int(area * 16000 * cover + r.uniform());
            for (int j = 0; j < count; ++j) {
                float x = r.uniform();
                float y = r.uniform() * (1 - x);
                Vec3 foot = a + u * x + v * y;
                float len = r.range(.006f, .021f);
                Vec3 tip = foot + n * len + (r.unit_sphere() * .5f - up * .35f) * len;
                fur.add_strand({foot - n * .002f, lerp(foot, tip, .55f) + up * (.2f * len), tip}, {.0011f, .0017f, .0002f},
                               r.range(-.8f, .9f));
            }
        }
        out.curves.push_back(std::move(fur));
    }

    float extent() const { return 1.0f * reach; }

    float ground_level(float x, float y) const {
        Vec3 p{x, y, 0};
        float edge = length(p) / extent() + .45f * gradient_noise(p * .75f + grain);
        float mound = .045f + .08f * fbm(p * 1.3f + grain, 4) + .12f * std::exp(-length_sq(p) / (radius * radius * 14));
        return lerpf(mound, -.07f, smoothstep(.60f, 1.f, edge));
    }

    // Leathery once-divided fronds in a shuttlecock.
    void fern(int variant) {
        Seed key = seed.child("fern", variant);
        Prototype p;
        p.name = "Sword fern " + std::to_string(variant);
        Mesh m;
        m.name = "Sword fern fronds";
        m.default_part = ferns;
        m.default_material = frond;
        m.double_sided = true;
        auto stipe = strands("Fern stipes", wood, ferns);
        int fronds = 13 + 3 * variant;
        for (int i = 0; i < fronds; ++i) {
            Rng r(key.child("frond", i));
            Vec3 d = radial(i * divergence + r.range(-.2f, .2f));
            Vec3 side = cross(up, d);
            float len = r.range(.42f, .80f);
            float rise = r.range(.55f, 1.25f);
            float tone = r.range(-.8f, .6f);
            auto rachis = [&](float t) {
                return d * (len * (.92f * t)) + up * (len * (rise * t - (.35f + .62f * rise) * t * t)) - up * .02f;
            };
            stipe.add_strand({rachis(0), rachis(.25f), rachis(.5f), rachis(.75f), rachis(1)},
                             {.0022f, .0019f, .0015f, .001f, .0003f}, tone);
            constexpr int pairs = 24;
            for (int j = 2; j < pairs; ++j) {
                float t = float(j) / pairs;
                Vec3 at = rachis(t), along = normalize(rachis(t + .02f) - at);
                Vec3 n = normalize(cross(along, side));
                float w = .115f * len * std::pow(std::sin(kPi * std::pow(t, .75f)), .7f) + .003f;
                for (float sign : {-1.f, 1.f}) {
                    Vec3 q = normalize(side * sign + along * .22f - n * r.range(-.05f, .35f));
                    float half = .017f * len;
                    uint32_t k = uint32_t(m.positions.size());
                    m.positions.insert(m.positions.end(), {at - along * half * .7f, at + along * half,
                        at + q * (w * .55f) + along * (half * .95f), at + q * (w * .55f) - along * (half * .4f), at + q * w + along * (half * .5f)});
                    for (int v = 0; v < 5; ++v) {
                        SurfaceAttrs a;
                        a.color_jitter = clampf(tone + .12f * v, -1, 1);
                        a.ao = .55f + .45f * t;
                        a.height_above_ground = .3f;
                        m.attrs.push_back(a);
                    }
                    m.indices.insert(m.indices.end(), {k, k + 1, k + 2, k, k + 2, k + 3, k + 3, k + 2, k + 4});
                }
            }
        }
        geom_ops::compute_normals(m);
        p.meshes.push_back(std::move(m));
        p.curves.push_back(std::move(stipe));
        fern_ids[variant] = prototype(std::move(p));
    }
    std::array<uint32_t, fern_types> fern_ids{};

    void floor() {
        auto& h = out.terrain_hint;
        h.slope_deg = 0;
        h.relief_amplitude = 0;
        h.ground_material = mat_id(B::MossLichen);
        h.accent_material = mat_id(B::MossLichen);
        h.accent_radius = reach * 1.4f;
        h.grass_density = 2.6f;
        h.preferred_target_z = height * .37f;
        h.preferred_camera_dist = height * 1.35f;
        float field = extent();
        soil_sheet("Alder humus", humus, field * 1.3f, 140, [&](float x, float y) { return ground_level(x, y); },
                   [&](Vec3 p) {
                       float green = smoothstep(-.12f, .35f, fbm(p * 2.f + grain, 3) + .35f * env.moisture);
                       float rim = smoothstep(.45f, .95f, length(p) / field + .45f * gradient_noise(p * .75f + grain));
                       Vec3 rgb = lerp(Vec3{.060f, .043f, .027f}, Vec3{.050f, .074f, .020f}, std::max(green, .8f * rim));
                       return Vec4{rgb, lerpf(.15f, .37f, std::max(green, rim))};
                   });
        std::vector<uint32_t> cast;
        for (int i = 0; i < 4; ++i) {
            Seed key = seed.child("litter", i);
            Prototype p;
            p.name = "Alder leaf litter " + std::to_string(i);
            Mesh m, fruit;
            m.name = "Shed leaves";
            m.default_part = litter;
            m.double_sided = true;
            fruit.name = "Fallen strobiles";
            fruit.default_part = litter;
            auto ribs = strands("Shed petioles", dry, litter);
            for (int j = 0; j < 7; ++j) {
                Rng r(key.child("leaf", j));
                Vec2 d = r.disk() * .19f;
                float lift = r.range(.004f, .018f);
                bool fresh = r.chance(.3f + .4f * fall);
                Vec3 face = normalize(up + r.unit_sphere() * .3f);
                Vec3 axis = radial(r.uniform() * kTwoPi);
                axis = normalize(axis - face * dot(axis, face));
                blade(m, ribs, key.child("cast", j), {d.x, d.y, lift}, axis, face, r.range(.075f, .115f),
                      fresh ? dry : mould, true);
            }
            for (int j = 0; j < 2; ++j) {
                Rng r(key.child("cone", j));
                Vec2 d = r.disk() * .16f;
                float turn = r.uniform() * kTwoPi;
                strobile(fruit, {d.x, d.y, .008f}, radial(turn), r.range(.016f, .024f));
            }
            geom_ops::compute_normals(m);
            geom_ops::compute_normals(fruit);
            p.meshes.push_back(std::move(m));
            p.meshes.push_back(std::move(fruit));
            p.curves.push_back(std::move(ribs));
            cast.push_back(prototype(std::move(p)));
        }
        auto place = [&](Rng& r, float spread, float power) {
            float bearing = r.uniform() * kTwoPi;
            Vec3 p = radial(bearing) * (radius * 1.5f + field * spread * std::pow(r.uniform(), power));
            p.z = std::max(0.f, ground_level(p.x, p.y));
            return p;
        };
        auto shade = [](Rng& r, float lo, float hi) {
            InstanceState st;
            st.instance_id = uint32_t(r.next_u64());
            st.tint_scale = Vec3(r.range(lo, hi));
            return st;
        };
        for (int i = 0; i < int(1200 + 1300 * fall); ++i) {
            Rng r(seed.child("cast", i));
            Vec3 p = place(r, .98f, .7f) + up * .003f;
            auto st = shade(r, .6f, 1.25f);
            Vec3 tilt = up + r.unit_sphere() * .1f;
            Vec3 face = radial(r.uniform() * kTwoPi);
            out.instances[cast[i % cast.size()]].add(orient(p, tilt, face, r.range(.8f, 1.2f)), st);
        }
        for (int i = 0; i < fern_types; ++i) fern(i);
        for (int i = 0; i < 46; ++i) {
            Rng r(seed.child("fern site", i));
            Vec3 p = place(r, 1.f, .62f);
            if (length(p) < radius * 2.6f || gradient_noise(p * .7f - grain) < -.12f) continue;
            auto st = shade(r, .8f, 1.25f);
            Vec3 face = radial(r.uniform() * kTwoPi);
            Vec3 tilt = up + r.unit_sphere() * .1f;
            out.instances[fern_ids[i % fern_types]].add(orient(p, tilt, face, r.range(.65f, 1.35f)), st);
        }
        auto tufts = tussocks(sward, mat_id(B::DryGrass), .26f, .0031f, .08f + .2f * fall, 44);
        for (int i = 0; i < 2300; ++i) {
            Rng r(seed.child("tuft", i));
            Vec3 p = place(r, 1.25f, .62f);
            float far = length(p) / field;
            float patch = 1.1f * gradient_noise(p * .8f + grain) + .4f * smoothstep(.2f, .7f, far) - .8f * smoothstep(.6f, 1.3f, far);
            if (patch < r.range(-.4f, .7f)) continue;
            auto st = shade(r, .72f, 1.2f);
            Vec3 face = radial(r.uniform() * kTwoPi);
            out.instances[tufts[i % tufts.size()]].add(orient(p, up, face, r.range(.5f, 1.35f)), st);
        }
        for (int i = 0; i < 16; ++i) {
            Seed key = seed.child("stone", i);
            Rng r(key);
            float size = .05f + .20f * std::pow(r.uniform(), 2.2f);
            Vec3 p = place(r, .95f, .6f);
            RockOptions o;
            o.part = stone;
            o.subdivisions = 3;
            o.fracture_planes = 4;
            o.fracture_strength = .09f;
            o.ridge_strength = .05f;
            o.material = mat_id(B::SierraGraniteMossy);
            float width = size * r.range(.6f, .9f);
            float thick = size * r.range(.4f, .65f);
            Mesh m = geom_ops::make_displaced_rock(key, {size, width, thick}, o);
            for (auto& v : m.positions) v += p + up * (.12f * thick);
            for (size_t j = 0; j < m.attrs.size(); ++j) m.attrs[j].height_above_ground = std::max(0.f, m.positions[j].z);
            compact(m);
            out.meshes.push_back(std::move(m));
        }
        auto sticks = strands("Fallen alder twigs", wood, litter, Type::RoundBSpline);
        for (int i = 0; i < 120; ++i) {
            Rng r(seed.child("stick", i));
            Vec3 a = place(r, .9f, .6f);
            float aim = r.uniform() * kTwoPi;
            Vec3 d = radial(aim) * r.range(.05f, .24f);
            float w = r.range(.002f, .010f);
            std::vector<Vec3> pts;
            for (int j = 0; j < 4; ++j) {
                Vec3 p = a + d * float(j) + r.unit_sphere() * .02f;
                p.z = std::max(0.f, ground_level(p.x, p.y)) + w + .004f;
                pts.push_back(p);
            }
            sticks.add_strand(pts, {w, w * .9f, w * .7f, w * .35f}, r.range(-.8f, .8f));
        }
        out.curves.push_back(std::move(sticks));
    }

    void build() {
        for (int i = 0; i < spray_types; ++i) spray(i);
        framework();
        canopy();
        thicken(.0032f);
        for (int s : stubs)
            for (int n = s, j = 0; j < 4; ++j, n = tree.nodes[n].parent) tree.nodes[n].radius = radius * (.085f + .03f * j);
        int collar = 0;
        while (tree.nodes[collar].pos.z < .16f) ++collar;
        surface_roots(seed.child("roots"), collar, 5, phase, 5.f);
        // Coarsen with girth, so a veteran costs no more than a pole.
        float grade = std::max(1.f, std::sqrt(height * radius / 4.f));
        wrap([&](const Spot& s) { return skin(s); },
             [&](float z, float r) { return grade * (r < .022f ? .12f : r < .05f ? .032f : z < 3.f ? .0088f : z < .5f * height ? .0125f : .019f); },
             .0135f);
        moss();
        leaves();
        floor();
        finish(730, 1.05f);
    }
};

bool generate(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out = {};
    out.asset_name = "red_alder";
    out.category = "vegetation.tree";
    Alder(out, seed, params, env).build();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("red_alder", "vegetation.tree", "Red alder (Alnus rubra) with lichen-mottled bark and strobiles", generate)
