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

constexpr int tress_types = 10;
constexpr int spray_types = 4;

struct Willow : Woody {
    PartId whips = out.register_part("Pendulous shoots", "tree.twig");
    MaterialId rib, whip, dry, mould, humus, sward;
    std::array<MaterialId, 4> lamina;
    std::array<float, tress_types> drop;
    float gold, retention, spring, phase, reach, fork_z;
    int fork = 0;
    Vec3 lean, grain;

    Willow(AssetGeometry& asset, Seed key, const AssetParams& params, const EnvState& e) : Woody(asset, key, e) {
        tree.name = "Salix babylonica";
        Rng r(seed.child("habit"));
        float h = r.range(14.6f, 17.2f) * (.70f + .46f * env.age);
        height = clampf(params.get_float("height", h), 4, 26);
        float dbh = height * r.range(.052f, .062f) * (.55f + .70f * env.age);
        radius = .5f * clampf(params.get_float("dbh", dbh), .1f, 2.f);
        float spread = height * r.range(.96f, 1.12f);
        reach = .5f * clampf(params.get_float("spread", spread), .5f * height, 1.6f * height);
        phase = r.uniform() * kTwoPi;
        fork_z = height * r.range(.16f, .20f);
        lean = radial(phase) * (height * r.range(.055f, .085f)) + Vec3{.06f * env.wind_damage * height, 0, 0};
        grain = r.unit_sphere() * 27;
        gold = smoothstep(.68f, .84f, env.season);
        spring = 1 - smoothstep(.22f, .36f, env.season);
        // First tree to leaf out and among the last to drop.
        retention = smoothstep(.09f, .20f, env.season) * (1 - smoothstep(.88f, .98f, env.season));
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
            cork.roughness = .93f;
            cork.ior = 1.38f;
            cork.coat_roughness = .82f;
            cork.weathering_tint = rgb * .5f;
            cork.density_kg_m3 = 420;
            cork.combustibility = .42f;
            return lib.register_material(cork);
        };
        bark = rind("Willow furrowed bark", {.135f, .112f, .084f}, .20f, MicroDetailType::BarkFissure, 125, .5f);
        wood = rind("Willow branchlet", {.21f, .178f, .078f}, .33f, MicroDetailType::WoodGrain, 80, .2f);
        whip = rind("Golden willow whip", {.33f, .262f, .062f}, .43f, MicroDetailType::None, 1, 0);

        auto leaf = lib.get(mat_id(B::PonderosaNeedleLive));
        leaf.roughness = .48f;
        leaf.roughness_variation = .07f;
        leaf.coat_weight = .22f;
        leaf.coat_roughness = .42f;
        leaf.bump_strength = .03f;
        leaf.density_kg_m3 = 500;
        auto pigment = [&](const std::string& name, Vec3 reflect, Vec3 through, float nir, float nir_through) {
            leaf.name = name;
            leaf.reflectance = spectrum(reflect, nir);
            leaf.transmittance = spectrum(through, nir_through);
            leaf.weathering_tint = reflect * .7f;
            return lib.register_material(leaf);
        };
        for (int i = 0; i < 4; ++i) {
            float turn = smoothstep(.05f + .16f * i, .52f + .16f * i, gold);
            Vec3 green = lerp(Vec3{.068f, .108f, .027f}, Vec3{.122f, .172f, .036f}, i / 3.f);
            green = lerp(green, {.19f, .235f, .034f}, .7f * spring);
            Vec3 amber = lerp(Vec3{.375f, .303f, .036f}, Vec3{.40f, .270f, .029f}, i / 3.f);
            Vec3 body = lerp(green, amber, turn);
            // Yellowed tissue still scatters more at 850 nm than in the red.
            lamina[i] = pigment("Willow lamina " + std::to_string(i), body, body * Vec3{.76f, .86f, .5f},
                                lerpf(.460f, .50f, turn), .455f);
        }
        rib = pigment("Willow midrib", lerp(Vec3{.27f, .28f, .09f}, Vec3{.50f, .39f, .09f}, gold),
                      {.06f, .07f, .016f}, .46f, .2f);
        leaf.coat_weight = .03f;
        leaf.roughness = .82f;
        dry = pigment("Shed willow leaf", {.37f, .275f, .085f}, {.13f, .09f, .022f}, .45f, .2f);
        mould = pigment("Weathered willow leaf", {.135f, .098f, .058f}, {.03f, .02f, .01f}, .28f, .1f);
        auto duff = lib.get(mat_id(B::DampSoil));
        duff.name = "Pond-margin loam";
        duff.reflectance = spectrum({.066f, .050f, .032f}, .14f);
        duff.roughness = .96f;
        duff.bump_scale = 40;
        humus = lib.register_material(duff);
        auto turf = lib.get(mat_id(B::LiveGrass));
        turf.name = "Waterside sedge";
        turf.reflectance = spectrum({.054f, .096f, .021f}, .50f);
        turf.transmittance = spectrum({.034f, .062f, .012f}, .35f);
        turf.coat_weight = .08f;
        turf.roughness = .58f;
        sward = lib.register_material(turf);
    }

    // Narrow lanceolate blade, folded along the midrib and slightly sickled.
    void blade(Mesh& m, CurveSet& ribs, Seed key, Vec3 at, Vec3 axis, Vec3 facing, float len, MaterialId mat,
               bool shed = false) {
        Rng r(key);
        Vec3 side = normalize(cross(facing, axis));
        Vec3 n = cross(axis, side);
        float half = len * r.range(.058f, .078f);
        float fold = shed ? r.range(.1f, .8f) : r.range(.08f, .5f);
        float bow = r.range(-.12f, .26f);
        float sickle = r.range(-.14f, .14f);
        float twist = r.range(-1.1f, 1.1f);
        float tone = r.range(-.7f, .7f);
        Vec3 base = at + axis * (.055f * len);
        auto spine = [&](float t) {
            return base + axis * (len * t) + (side * sickle - n * bow) * (len * t * t);
        };
        if (!shed) ribs.add_strand({at, base, spine(.45f)}, {.00055f, .0005f, .0002f}, tone);
        constexpr std::array<float, 7> rows{0, .10f, .27f, .46f, .66f, .85f, 1};
        for (int i = 0; i < int(rows.size()); ++i) {
            float t = rows[i];
            // Ends keep a sliver of width: a point would leave corners without a normal.
            float w = half * std::pow(std::max(.03f, std::sin(kPi * std::pow(t, .72f))), .8f);
            float roll = twist * t;
            Vec3 across = side * std::cos(roll) + n * std::sin(roll);
            Vec3 lift = n * std::cos(roll) - side * std::sin(roll);
            for (int j = -1; j <= 1; ++j) {
                m.positions.push_back(spine(t) + across * (j * w) + lift * (std::abs(j) * w * fold));
                SurfaceAttrs a;
                a.color_jitter = clampf(tone + (j ? .1f : -.25f) + .2f * t, -1, 1);
                a.sky_exposure = .8f;
                a.height_above_ground = shed ? .02f : 2.f;
                m.attrs.push_back(a);
                if (i && j > -1) {
                    uint32_t k = uint32_t(m.positions.size()) - 1;
                    m.indices.insert(m.indices.end(), {k - 4, k - 3, k, k - 4, k, k - 1});
                    m.face_materials.insert(m.face_materials.end(), {mat, mat});
                }
            }
        }
    }

    // A curtain of whips. +Z is straight down and +X points out of the crown,
    // so every shoot leaves its branch outwards before gravity takes over.
    void tress(int variant) {
        Seed key = seed.child("tress", variant);
        Rng r(key);
        drop[variant] = lerpf(1.5f, 6.4f, float(variant) / (tress_types - 1)) * r.range(.95f, 1.05f);
        Prototype p;
        p.name = "Willow curtain " + std::to_string(variant);
        auto stem = strands("Slender whips", whip, whips, Type::RoundBSpline);
        auto ribs = strands("Midribs", rib, foliage);
        Mesh m;
        m.name = "Lanceolate leaves";
        m.default_part = foliage;
        m.double_sided = true;
        int count = 5;
        for (int j = 0; j < count; ++j) {
            Seed shoot = key.child("whip", j);
            Rng b(shoot);
            float len = drop[variant] * (j ? b.range(.52f, 1.f) : 1);
            Vec3 pos{b.range(-.05f, .10f), .13f * (j - 2) + b.range(-.05f, .05f), 0};
            if (!j) pos = {};
            Vec3 start = pos;
            Vec3 swing{b.range(.35f, .85f), b.range(-.55f, .55f), 0};
            float sway = b.uniform() * kTwoPi;
            float wave = b.range(.012f, .034f);
            int joints = std::max(6, int(len / .16f));
            float step = len / joints;
            std::vector<Vec3> pts{{0, .55f * start.y, -.04f}, pos};
            std::vector<float> w{.0030f, .0030f};
            int leaf_id = 0;
            for (int i = 1; i <= joints; ++i) {
                float s = i * step;
                Vec3 dir = swing * std::exp(-2.6f * s) + up;
                dir += Vec3{std::sin(1.7f * s + sway), std::cos(1.3f * s + 2 * sway), 0} * (wave * (1 + s));
                Vec3 wander = b.unit_sphere() * .035f;
                dir = normalize(dir + wander);
                Vec3 from = pos;
                pos += dir * step;
                pts.push_back(pos);
                w.push_back(lerpf(.0029f, .0007f, float(i) / joints));
                for (int k = 0; k < 5; ++k, ++leaf_id) {
                    Seed bud = shoot.child("leaf", leaf_id);
                    Rng q(bud);
                    if ((i == 1 && k < 2) || !q.chance(retention * .95f)) continue;
                    Vec3 foot = lerp(from, pos, (k + q.uniform()) / 5);
                    Vec3 lateral = radial(leaf_id * divergence + q.range(-.4f, .4f));
                    Vec3 axis = normalize(lateral * q.range(.22f, .85f) + dir);
                    Vec3 face = lateral + q.unit_sphere() * .55f;
                    int tint = std::clamp(int(1.1f + 1.3f * i / joints + q.range(-1.3f, 1.3f)), 0, 3);
                    float size = q.range(.085f, .145f) * (1 - .35f * float(i) / joints) * (1 - .4f * spring);
                    blade(m, ribs, bud.child("blade"), foot, axis, face, size, lamina[tint]);
                }
            }
            pts.push_back(pos);
            w.push_back(.0005f);
            stem.add_strand(pts, w, b.range(-.6f, .6f));
        }
        p.curves.push_back(std::move(stem));
        if (!m.empty()) {
            geom_ops::compute_normals(m);
            p.meshes.push_back(std::move(m));
            p.curves.push_back(std::move(ribs));
        }
        prototype(std::move(p));
    }

    // Short arching shoots roof the crown over the tops of the curtains.
    void spray(int variant) {
        Seed key = seed.child("spray", variant);
        Prototype p;
        p.name = "Willow crown shoots " + std::to_string(variant);
        auto stem = strands("Young shoots", whip, whips, Type::RoundBSpline);
        auto ribs = strands("Midribs", rib, foliage);
        Mesh m;
        m.name = "Crown leaves";
        m.default_part = foliage;
        m.double_sided = true;
        for (int j = 0; j < 7; ++j) {
            Seed shoot = key.child("shoot", j);
            Rng b(shoot);
            Vec3 dir = normalize(radial(j * divergence) * b.range(.35f, 1.1f) + up);
            Vec3 pos;
            float len = b.range(.45f, .95f);
            std::vector<Vec3> pts{pos, pos};
            std::vector<float> w{.0032f, .0032f};
            for (int i = 1; i <= 8; ++i) {
                Vec3 wander = b.unit_sphere() * .10f;
                dir = normalize(dir + Vec3{-.16f, 0, 0} + wander);
                Vec3 from = pos;
                pos += dir * (len / 8);
                pts.push_back(pos);
                w.push_back(lerpf(.003f, .0008f, i / 8.f));
                for (int k = 0; k < 4; ++k) {
                    Seed bud = shoot.child("leaf", i * 4 + k);
                    Rng q(bud);
                    if (!q.chance(retention)) continue;
                    Vec3 lateral = radial((i * 4 + k) * divergence);
                    lateral = normalize(lateral - dir * dot(dir, lateral));
                    Vec3 axis = lateral * q.range(.5f, 1.1f) + dir;
                    axis = normalize(axis + Vec3{q.range(-.9f, .1f), 0, 0});
                    Vec3 face = Vec3{1, 0, 0} + q.unit_sphere() * .6f;
                    int tint = q.range_int(1, 3);
                    float size = q.range(.08f, .13f) * (1 - .4f * spring);
                    blade(m, ribs, bud.child("blade"), lerp(from, pos, k * .25f), axis, face, size, lamina[tint]);
                }
            }
            pts.push_back(pos);
            w.push_back(.0005f);
            stem.add_strand(pts, w, b.range(-.6f, .6f));
        }
        p.curves.push_back(std::move(stem));
        if (!m.empty()) {
            geom_ops::compute_normals(m);
            p.meshes.push_back(std::move(m));
            p.curves.push_back(std::move(ribs));
        }
        prototype(std::move(p));
    }

    Vec3 center(float z) const {
        float t = saturate(z / height);
        return lean * (1.7f * t - .7f * t * t);
    }

    void framework() {
        int node = -1;
        Vec3 side = cross(up, radial(phase));
        for (float z = -.6f;;) {
            Vec3 p = center(z) * smoothstep(-.6f, .8f, z) + up * z + side * (.06f * std::sin(2.2f * z + phase));
            node = grow(p, node, bole, 0);
            if (z >= fork_z) break;
            z = std::min(fork_z, z + (z < 1.4f ? .12f : .22f));
        }
        fork = node;
        Rng r(seed.child("fork"));
        int leaders = 4 + int(r.chance(.5f));
        for (int i = 0; i < leaders; ++i) {
            Seed key = seed.child("leader", i);
            Rng b(key);
            float angle = phase + .5f + kTwoPi * i / leaders + b.range(-.3f, .3f);
            int from = fork - int(b.range(0, 3.9f));
            float run = reach * b.range(.40f, .66f) * (i ? 1 : .3f);
            float rise = height * b.range(.76f, .90f) - tree.nodes[from].pos.z;
            if (b.chance(.35f * env.wind_damage)) rise *= .35f;
            int first = int(tree.nodes.size());
            arch(key.child("path"), from, radial(angle), run, rise, 1, 20, 1.35f);
            for (int j = 0; j < 5; ++j) {
                Seed arm = key.child("arm", j);
                Rng a(arm);
                int start = first + 3 + int(14.f * (j + .8f * a.uniform()) / 5);
                float bearing = angle + (j % 2 ? 1.f : -1.f) * a.range(.4f, 1.2f);
                float z = tree.nodes[start].pos.z;
                float out_run = reach * a.range(.34f, .56f);
                float climb = std::max(.6f, (height * a.range(.62f, .84f) - z) * .9f);
                arch(arm.child("path"), start, radial(bearing), out_run, climb, 2, 11, .75f);
            }
        }
    }

    // Boughs rise steeply, then lay over under the weight of the curtains.
    void arch(Seed key, int node, Vec3 toward, float run, float rise, int order, int steps, float lay) {
        Rng r(key);
        Vec3 origin = tree.nodes[node].pos;
        Vec3 side = cross(up, toward);
        float sway = r.range(-.16f, .16f);
        float turn = r.uniform() * kTwoPi;
        for (int j = 1; j <= steps; ++j) {
            float t = float(j) / steps, bump = std::sin(kPi * t);
            Vec3 wander = r.unit_sphere() * (.013f * (run + rise) * bump);
            Vec3 p = origin + toward * (run * std::pow(t, lay)) + side * (run * (sway * t + .09f * std::sin(6 * t + turn) * bump))
                   + up * (rise * std::sin(kHalfPi * std::pow(t, .92f))) + wander;
            node = grow(p, node, limbs, order);
        }
    }

    float dome(float u) const { return std::sqrt(std::max(0.f, 1 - std::pow(u, 2.3f))); }

    void canopy() {
        std::vector<Vec3> sites;
        Rng r(seed.child("light"));
        Vec3 offset = r.unit_sphere() * 13;
        float base = height * .42f;
        int goal = int(1500 * std::pow(height / 16, 1.5f));
        for (int tries = 0; goal > 0 && tries < 60000; ++tries) {
            float u = r.uniform();
            float a = r.uniform() * kTwoPi;
            float d = std::pow(r.uniform(), .34f);
            float z = lerpf(base, height * .97f, u);
            float rim = reach * .93f * dome(u) * (1 + .40f * gradient_noise(radial(a) * 1.6f + up * (u * 2) + offset));
            Vec3 p = center(z) + radial(a) * (d * rim) + up * z;
            if (gradient_noise(p * .42f + offset) < -.10f) continue;
            sites.push_back(p);
            --goal;
        }
        colonize(std::move(sites), seed.child("ramify"), .34f, .66f, up * .10f, .6f, fork + 1);
    }

    void leaves() {
        int count = int(tree.nodes.size());
        std::vector<char> parent(count);
        for (auto& n : tree.nodes)
            if (n.parent >= 0) parent[n.parent] = 1;
        for (int i = 0; i < count; ++i) {
            const auto& n = tree.nodes[i];
            bool tip = !parent[i];
            if (n.part == roots || n.radius > .030f) continue;
            Seed key = seed.child("shoot", i);
            Rng r(key);
            float level = saturate(n.pos.z / height);
            float scorch = smoothstep(.05f, .85f, env.burn_severity * 1.25f - .4f * level);
            if (r.chance(.95f * scorch) || r.chance(.35f * env.wind_damage)) continue;
            Vec3 axis = n.pos - center(n.pos.z);
            Vec3 outward = flat(axis);
            float rim = length(Vec2{axis.x, axis.y}) / reach;
            float drift_tone = gradient_noise(n.pos * .5f + grain);
            auto state = [&](uint64_t k) {
                InstanceState st;
                st.instance_id = uint32_t(key.value + k);
                st.scorch = scorch;
                float light = r.range(.84f, 1.14f) * lerpf(.86f, 1.06f, level);
                st.tint_scale = Vec3{1 + .20f * drift_tone, 1 + .05f * drift_tone, 1 - .2f * drift_tone} * light;
                return st;
            };
            int falls = tip ? 2 : int(r.chance(.70f));
            for (int k = 0; k < falls; ++k) {
                // The outer skirt sweeps almost to the grass. Curtains further
                // in are shaded out and stop short, leaving a room by the bole.
                float hem = height * lerpf(.40f, .075f, smoothstep(.25f, .85f, rim));
                hem *= r.range(.6f, 1.75f);
                float fall = std::max(1.2f, (n.pos.z - hem) * r.range(.55f, 1.f));
                int id = 0;
                while (id + 1 < tress_types && drop[id + 1] < fall * 1.08f) ++id;
                float size = clampf(fall / drop[id], .78f, 1.18f);
                if (n.pos.z - drop[id] * size < .12f) size = std::max(.3f, (n.pos.z - .12f) / drop[id]);
                Vec3 splay = r.unit_sphere() * .5f;
                Vec3 down = -up + outward * r.range(-.02f, .08f) + Vec3{.10f * env.wind_damage, 0, 0};
                Vec3 face = flat(outward + heading(i) * .6f + splay);
                auto st = state(k);
                out.instances[id].add(orient(n.pos, down, face, size), st);
            }
            if (level > .55f && (tip || r.chance(.5f))) {
                Vec3 dir = heading(i) + up * r.range(.1f, .8f);
                dir = normalize(dir + r.unit_sphere() * .5f);
                auto st = state(7);
                int id = tress_types + r.range_int(0, spray_types - 1);
                out.instances[id].add(orient(n.pos, dir, up + outward * .3f, r.range(.8f, 1.25f)), st);
            }
        }
    }

    float flare(float theta, float z, float r) const {
        float t = std::max(z, 0.f) / (1.4f * radius);
        float lobe = .5f + .5f * std::cos(5 * theta + phase + .9f * std::sin(2 * theta + phase));
        // Old willows are burled and rarely round in section.
        float burl = gradient_noise(radial(theta) * 1.4f + up * (z * 1.1f) + grain);
        return r * (std::exp(-2.0f * t) * (.10f + .50f * lobe * lobe) + .13f * burl * (1 - smoothstep(.45f, .95f, z / fork_z)));
    }

    Skin skin(const Spot& s) const {
        Skin k;
        Vec3 raw{s.ring.x, s.ring.y, s.s};
        float cloud = fbm(raw * Vec3{2.1f, 2.1f, 1.1f} + grain, 3);
        float gauge = lerpf(24.f, 13.f, smoothstep(.06f, .45f, s.r));
        float a = std::atan2(s.ring.y, s.ring.x) + .10f * s.s / std::max(.1f, s.r);
        Vec3 q = Vec3{std::cos(a) * s.r * gauge, std::sin(a) * s.r * gauge, s.s * 1.35f} + grain;
        q += Vec3(.34f * gradient_noise(raw * Vec3{8, 8, 3} + grain));
        float ropes = std::abs(gradient_noise(q));
        float split = std::abs(gradient_noise(q * Vec3{2.1f, 2.1f, 1.7f} + Vec3{9, 2, 5}));
        float ridge = smoothstep(.012f, .17f, ropes) * (.62f + .38f * smoothstep(.01f, .12f, split));
        float fibre = gradient_noise(raw * Vec3{70, 70, 8} + grain);
        float old = smoothstep(.045f, .16f, s.r + .02f * cloud);
        k.lift = std::min(.026f, .07f * s.r + .003f) * old * (ridge - .6f + .16f * fibre);
        Vec3 crest = Vec3{.180f, .152f, .116f} * (1 + .24f * cloud + .22f * fibre);
        crest = lerp(crest, {.205f, .200f, .175f}, .5f * smoothstep(.1f, .45f, cloud));
        Vec3 young = lerp(Vec3{.255f, .208f, .086f}, Vec3{.165f, .148f, .092f}, smoothstep(.012f, .05f, s.r));
        k.rgb = lerp(young * (1 + .2f * cloud), lerp(Vec3{.050f, .038f, .026f}, crest, ridge), old);
        k.nir = lerpf(.35f, .09f + .16f * ridge, old);
        k.ao = lerpf(1, .25f + .75f * ridge, old);
        k.tone = .7f * cloud + .35f * fibre;
        float z = std::max(0.f, s.p.z);
        if (s.part == bole) k.lift += flare(s.theta, s.p.z, s.r);
        // Moss creeps up the shaded, weather side of the lean.
        float shade = .5f - .5f * dot(s.n, radial(phase));
        float moss = smoothstep(.25f, .8f, .55f * shade + .8f * cloud + .45f * env.moisture + .3f - z / (.22f * height));
        moss *= smoothstep(.10f, .2f, s.r) * .72f;
        k.rgb = lerp(k.rgb, Vec3{.056f, .078f, .020f} * (1 + .5f * fibre), moss);
        k.nir = lerpf(k.nir, .38f, moss);
        float burn = smoothstep(0, .3f, env.burn_severity * (1.1f + .8f * cloud) - z / height) * (env.burn_severity > 0);
        k.rgb = lerp(k.rgb, {.017f, .015f, .014f}, burn);
        k.nir = lerpf(k.nir, .035f, burn);
        return k;
    }

    float extent() const { return .78f * reach; }

    float ground_level(float x, float y) const {
        Vec3 p{x, y, 0};
        float edge = length(p) / extent() + .45f * gradient_noise(p * .55f + grain);
        float mound = .04f + .06f * fbm(p * 1.1f + grain, 4) + .16f * std::exp(-length_sq(p) / (radius * radius * 8));
        return lerpf(mound, -.07f, smoothstep(.55f, 1.f, edge));
    }

    void floor() {
        auto& h = out.terrain_hint;
        h.slope_deg = 0;
        h.relief_amplitude = 0;
        h.ground_material = mat_id(B::MossLichen);
        h.accent_material = mat_id(B::MossLichen);
        h.accent_radius = reach * 1.05f;
        h.grass_density = 2.2f;
        h.preferred_target_z = height * .38f;
        h.preferred_camera_dist = height * 1.3f;
        float field = extent();
        soil_sheet("Shaded loam", humus, field * 1.3f, 150, [&](float x, float y) { return ground_level(x, y); },
                   [&](Vec3 p) {
                       float moss = smoothstep(-.05f, .4f, fbm(p * 1.7f + grain, 3) + .3f * env.moisture);
                       float rim = smoothstep(.45f, .95f, length(p) / field + .45f * gradient_noise(p * .55f + grain));
                       Vec3 rgb = lerp(Vec3{.078f, .058f, .037f}, Vec3{.054f, .073f, .024f}, std::max(moss, .8f * rim));
                       return Vec4{rgb, lerpf(.16f, .36f, std::max(moss, rim))};
                   });
        std::vector<uint32_t> cast;
        for (int i = 0; i < 5; ++i) {
            Seed key = seed.child("litter", i);
            Prototype p;
            p.name = "Willow leaf litter " + std::to_string(i);
            Mesh m;
            m.name = "Shed leaves";
            m.default_part = litter;
            m.double_sided = true;
            auto ribs = strands("Shed midribs", dry, litter);
            for (int j = 0; j < 16; ++j) {
                Rng r(key.child("leaf", j));
                Vec2 d = r.disk() * .20f;
                float lift = r.range(.003f, .014f);
                bool fresh = r.chance(.35f + .5f * gold);
                Vec3 face = normalize(up + r.unit_sphere() * .3f);
                Vec3 axis = radial(r.uniform() * kTwoPi);
                axis = normalize(axis - face * dot(axis, face));
                blade(m, ribs, key.child("cast", j), {d.x, d.y, lift}, axis, face, r.range(.07f, .12f),
                      fresh ? dry : mould, true);
            }
            geom_ops::compute_normals(m);
            p.meshes.push_back(std::move(m));
            cast.push_back(prototype(std::move(p)));
        }
        for (int i = 0; i < int(1300 + 1800 * gold); ++i) {
            Rng r(seed.child("cast", i));
            float bearing = r.uniform() * kTwoPi;
            Vec3 p = radial(bearing) * (radius * 1.4f + field * .95f * std::pow(r.uniform(), .7f));
            p.z = std::max(0.f, ground_level(p.x, p.y)) + .003f;
            InstanceState st;
            st.instance_id = uint32_t(i);
            st.tint_scale = Vec3(r.range(.6f, 1.2f));
            Vec3 tilt = up + r.unit_sphere() * .08f;
            Vec3 face = radial(r.uniform() * kTwoPi);
            out.instances[cast[i % cast.size()]].add(orient(p, tilt, face, r.range(.8f, 1.2f)), st);
        }
        auto tufts = tussocks(sward, mat_id(B::DryGrass), .30f, .0032f, .10f + .4f * gold, 56);
        for (int i = 0; i < 4200; ++i) {
            Rng r(seed.child("tuft", i));
            float bearing = r.uniform() * kTwoPi;
            Vec3 p = radial(bearing) * (radius * 1.8f + field * 1.15f * std::pow(r.uniform(), .6f));
            float far = length(p) / field;
            float patch = 1.1f * gradient_noise(p * .6f + grain) + .9f * smoothstep(.15f, .75f, far) - .3f
                        - 1.1f * smoothstep(.55f, 1.2f, far);
            if (patch < r.range(-.5f, .8f)) continue;
            p.z = std::max(0.f, ground_level(p.x, p.y));
            InstanceState st;
            st.instance_id = uint32_t(i);
            st.tint_scale = Vec3(r.range(.72f, 1.2f));
            Vec3 face = radial(r.uniform() * kTwoPi);
            out.instances[tufts[i % tufts.size()]].add(orient(p, up, face, r.range(.5f, 1.4f)), st);
        }
        // Brittle wood sheds whips and twigs after every wind.
        auto sticks = strands("Shed whips", wood, litter, Type::RoundBSpline);
        for (int i = 0; i < 150; ++i) {
            Rng r(seed.child("stick", i));
            float bearing = r.uniform() * kTwoPi;
            Vec3 a = radial(bearing) * (radius * 1.5f + field * .85f * std::sqrt(r.uniform()));
            float trail = r.uniform() * kTwoPi;
            float bend = r.range(-.5f, .5f);
            float len = r.range(.08f, .30f);
            float w = r.range(.0015f, .006f);
            std::vector<Vec3> pts;
            for (int j = 0; j < 5; ++j) {
                a += radial(trail + bend * j) * len;
                a.z = std::max(0.f, ground_level(a.x, a.y)) + w + .004f;
                pts.push_back(a);
            }
            sticks.add_strand(pts, {w, w * .9f, w * .75f, w * .55f, w * .3f}, r.range(-.8f, .8f));
        }
        out.curves.push_back(std::move(sticks));
    }

    void build() {
        for (int i = 0; i < tress_types; ++i) tress(i);
        for (int i = 0; i < spray_types; ++i) spray(i);
        framework();
        canopy();
        thicken(.0050f);
        int collar = 0;
        while (tree.nodes[collar].pos.z < .22f) ++collar;
        surface_roots(seed.child("roots"), collar, 6, phase, 4.4f);
        // Coarsen with girth, so a veteran costs no more than a young tree.
        float grade = std::max(1.f, std::sqrt(height * radius / 7.f));
        wrap([&](const Spot& s) { return skin(s); },
             [&](float z, float r) { return grade * (r < .035f ? .18f : r < .08f ? .06f : z < 2.6f ? .0125f : .028f); }, .021f);
        leaves();
        floor();
        finish(780, 1.05f);
    }
};

bool generate(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out = {};
    out.asset_name = "weeping_willow";
    out.category = "vegetation.tree";
    Willow(out, seed, params, env).build();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("weeping_willow", "vegetation.tree", "Weeping willow (Salix babylonica) with trailing curtains", generate)
