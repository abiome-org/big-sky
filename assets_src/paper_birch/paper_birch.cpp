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

constexpr int fan_types = 5;
constexpr int hang_types = 7;

struct Birch : Woody {
    struct Stem {
        int root = 0, top = 0;
        float phase = 0, crown = 0, height = 0, reach = 0;
        std::vector<Vec4> scars; // bearing, height, half-width, drop of the wings
    };
    // A sheet of outer bark that has let go of the stem along one edge.
    struct Peel { int stem; float theta, z, arc, width, free; };

    std::vector<Stem> stems;
    std::vector<Peel> peels;
    PartId paper = out.register_part("Peeling paper bark", "tree.bark");
    PartId marks = out.register_part("Lenticels", "tree.bark");
    MaterialId chalk, inner, pore, rib, dry, mould, humus, sward;
    std::array<MaterialId, 4> lamina;
    float gold, retention, spring;
    Vec3 grain;

    Birch(AssetGeometry& asset, Seed key, const AssetParams& params, const EnvState& e) : Woody(asset, key, e) {
        tree.name = "Betula papyrifera";
        Rng r(seed.child("habit"));
        float h = r.range(15.2f, 18.6f) * (.62f + .55f * env.age);
        height = clampf(params.get_float("height", h), 3, 30);
        float dbh = height * r.range(.0162f, .0192f) * (.72f + .42f * env.age);
        radius = .5f * clampf(params.get_float("dbh", dbh), .04f, .8f);
        gold = smoothstep(.62f, .76f, env.season);
        spring = 1 - smoothstep(.26f, .42f, env.season);
        retention = smoothstep(.14f, .27f, env.season) * (1 - smoothstep(.80f, .93f, env.season));
        grain = Rng(seed.child("grain")).unit_sphere() * 23;
        stems.resize(size_t(clampf(std::round(params.get_float("stems", r.chance(.68f) ? 2 : 1)), 1, 4)));
        materials();
    }

    void materials() {
        auto& lib = out.custom_materials;
        auto spectrum = Spectrum12::from_rgb_and_nir;
        auto rind = lib.get(mat_id(B::PonderosaBarkOuter));
        auto cork = [&](const char* name, Vec3 rgb, float nir, MicroDetailType detail, float scale, float bump) {
            rind.name = name;
            rind.reflectance = spectrum(rgb, nir);
            rind.micro_detail = detail;
            rind.bump_scale = scale;
            rind.bump_strength = bump;
            rind.roughness = .82f;
            rind.coat_roughness = .6f;
            rind.weathering_tint = rgb * Vec3{.46f, .46f, .40f};
            rind.density_kg_m3 = 480;
            rind.combustibility = .72f;
            return lib.register_material(rind);
        };
        chalk = bark = cork("Paper birch rind", {.60f, .575f, .52f}, .656f, MicroDetailType::LimeMortar, 96, .12f);
        wood = cork("Birch twig", {.066f, .034f, .023f}, .24f, MicroDetailType::WoodGrain, 90, .2f);
        pore = cork("Birch lenticel", {.052f, .035f, .026f}, .17f, MicroDetailType::BarkFissure, 160, .3f);
        rind.mat_class = MaterialClass::ThinFoliage;
        rind.transmittance = spectrum({.12f, .065f, .032f}, .22f);
        inner = cork("Birch paper", {.60f, .575f, .52f}, .62f, MicroDetailType::None, 1, 0);

        auto leaf = lib.get(mat_id(B::PonderosaNeedleLive));
        leaf.roughness = .47f;
        leaf.roughness_variation = .08f;
        leaf.coat_weight = .2f;
        leaf.coat_roughness = .42f;
        leaf.bump_strength = .05f;
        leaf.bump_scale = 210;
        leaf.density_kg_m3 = 480;
        auto pigment = [&](const std::string& name, Vec3 reflect, Vec3 through, float nir, float nir_through) {
            leaf.name = name;
            leaf.reflectance = spectrum(reflect, nir);
            leaf.transmittance = spectrum(through, nir_through);
            leaf.weathering_tint = reflect * .7f;
            return lib.register_material(leaf);
        };
        // Birch passes through lime to a clear chrome yellow without the reds.
        for (int i = 0; i < 4; ++i) {
            float turn = smoothstep(.02f + .16f * i, .52f + .16f * i, gold);
            Vec3 green = lerp(Vec3{.050f, .098f, .023f}, Vec3{.082f, .146f, .027f}, i / 3.f);
            green = lerp(green, {.098f, .186f, .026f}, .7f * spring);
            Vec3 amber = lerp(Vec3{.415f, .272f, .019f}, Vec3{.375f, .190f, .014f}, i / 3.f);
            Vec3 body = lerp(green, amber, turn);
            // Yellowed tissue still scatters more at 850 nm than in the red.
            lamina[i] = pigment("Birch lamina " + std::to_string(i), body, body * Vec3{.74f, .82f, .55f},
                                lerpf(.464f, .51f, turn), .44f);
        }
        rib = pigment("Birch petiole", lerp(Vec3{.17f, .20f, .055f}, Vec3{.46f, .30f, .05f}, gold),
                      {.05f, .06f, .015f}, .45f, .2f);
        leaf.coat_weight = .03f;
        leaf.roughness = .8f;
        dry = pigment("Shed birch leaf", {.33f, .185f, .045f}, {.12f, .06f, .016f}, .44f, .22f);
        mould = pigment("Birch leaf mould", {.115f, .062f, .027f}, {.03f, .016f, .007f}, .27f, .1f);
        auto duff = lib.get(mat_id(B::PineDuffLitter));
        duff.name = "Birch humus";
        duff.reflectance = spectrum({.062f, .042f, .023f}, .16f);
        duff.bump_scale = 44;
        humus = lib.register_material(duff);
        auto turf = lib.get(mat_id(B::LiveGrass));
        turf.name = "Woodland grass";
        turf.reflectance = spectrum({.056f, .092f, .019f}, .49f);
        turf.transmittance = spectrum({.034f, .058f, .011f}, .34f);
        turf.coat_weight = .06f;
        turf.roughness = .62f;
        sward = lib.register_material(turf);
    }

    // Ovate blade with a rounded base, a drawn-out tip and doubly toothed edge.
    void blade(Mesh& m, CurveSet& ribs, Seed key, Vec3 at, Vec3 axis, Vec3 facing, float len, MaterialId mat,
               bool shed = false) {
        Rng r(key);
        Vec3 side = normalize(cross(facing, axis));
        Vec3 n = cross(axis, side);
        float stalk = len * r.range(.24f, .38f);
        float half = len * r.range(.285f, .35f);
        float fold = shed ? r.range(.2f, .8f) : r.range(.04f, .30f);
        float bow = shed ? r.range(-.5f, .3f) : r.range(.02f, .32f);
        float twist = r.range(-.4f, .4f);
        float tone = r.range(-.75f, .75f);
        Vec3 base = at + axis * stalk + n * (.12f * stalk);
        auto spine = [&](float t) { return base + axis * (len * t) - n * (len * bow * t * t); };
        ribs.add_strand({at, lerp(at, base, .5f) + n * (.06f * stalk), base, spine(.5f) + n * .0003f, spine(.96f)},
                        {.00075f, .00065f, .0006f, .0004f, .00008f}, tone);
        constexpr int rows = 13;
        for (int i = 0; i <= rows; ++i) {
            float t = float(i) / rows;
            // Ends keep a sliver of width: a point would leave corners without a normal.
            float w = half * std::pow(std::max(.012f, std::sin(kPi * std::pow(t, .60f))), .82f) * (1 - .30f * smoothstep(.66f, .98f, t));
            for (int j = -2; j <= 2; ++j) {
                float u = j * .5f, v = std::abs(u);
                float tooth = v < 1 ? 0 : (i % 2 ? .13f : -.03f) + r.range(-.03f, .03f);
                Vec3 p = spine(t + (v * .04f + .5f * tooth * v) * (1 - t)) + side * (u * w * (1 + tooth))
                       + n * (w * (fold * v + twist * u * t + .035f * std::sin(5 * kPi * t) * v));
                m.positions.push_back(p);
                SurfaceAttrs a;
                a.color_jitter = clampf(tone - .22f * (1 - v) + .24f * t, -1, 1);
                a.ao = .86f + .14f * t;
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

    // Hanging sprays take +Z as down and +X as out of the crown. Fans follow
    // the shoot with +X turned to the light.
    void spray(int variant, bool hanging) {
        Seed key = seed.child(hanging ? "pendant" : "fan", variant);
        Rng r(key);
        Prototype p;
        p.name = (hanging ? "Drooping birch shoots " : "Ascending birch shoots ") + std::to_string(variant);
        auto stem = strands("Whip twigs", wood, twigs, Type::RoundBSpline);
        auto ribs = strands("Petioles and midribs", rib, foliage);
        Mesh m;
        m.name = "Birch leaves";
        m.default_part = foliage;
        m.double_sided = true;
        auto shoot = [&](Seed bud, Vec3 from, Vec3 dir, float len, float thick) {
            Rng b(bud);
            int joints = std::max(4, int(len / .055f));
            std::vector<Vec3> pts{from, from};
            std::vector<float> w{thick, thick};
            Vec3 pos = from;
            for (int i = 1; i <= joints; ++i) {
                float t = float(i) / joints;
                Vec3 wander = b.unit_sphere() * .16f;
                dir = normalize(dir + wander + (hanging ? up * .16f : Vec3{-.10f, 0, -.02f}));
                pos += dir * (len / joints);
                pts.push_back(pos);
                w.push_back(lerpf(thick, .0006f, t));
                // Short shoots bear leaves in pairs, long shoots singly.
                int pair = b.chance(.45f) ? 2 : 1;
                for (int k = 0; k < pair; ++k) {
                    Seed leaf = bud.child("leaf", i * 4 + k);
                    Rng q(leaf);
                    if (t < .14f || !q.chance(retention)) continue;
                    Vec3 out_dir = radial(i * divergence + k * 2.2f + q.range(-.4f, .4f));
                    Vec3 across = normalize(out_dir - dir * dot(out_dir, dir));
                    float lead = q.range(.2f, .9f);
                    Vec3 sag = hanging ? up * q.range(.5f, 1.8f) : Vec3{q.range(-.7f, .1f), 0, 0};
                    Vec3 axis = normalize(across + dir * lead + sag);
                    Vec3 roll = q.unit_sphere() * .62f;
                    Vec3 face = normalize((hanging ? Vec3{.8f, 0, -.5f} : Vec3{1, 0, .1f}) + roll);
                    int tint = std::clamp(int(1.4f + 1.5f * t + q.range(-1.2f, 1.2f)), 0, 3);
                    float size = q.range(.056f, .086f) * (1 - .35f * spring);
                    blade(m, ribs, leaf.child("blade"), pos, axis, face, size, lamina[tint]);
                }
            }
            pts.push_back(pos);
            w.push_back(.0004f);
            stem.add_strand(pts, w, b.range(-.5f, .5f));
            return pts;
        };
        float len = hanging ? r.range(.62f, 1.02f) : r.range(.48f, .72f);
        auto axis = shoot(key.child("axis"), {}, normalize(Vec3{hanging ? .55f : .1f, 0, 1}), len, .0036f);
        int side_shoots = hanging ? 6 : 6;
        for (int j = 0; j < side_shoots; ++j) {
            Seed fork = key.child("fork", j);
            Rng f(fork);
            float t = .08f + .7f * (j + f.uniform()) / side_shoots;
            Vec3 dir = radial(j * divergence + f.range(-.5f, .5f));
            dir *= f.range(.6f, 1.1f);
            dir = normalize(dir + up * f.range(.5f, 1.3f));
            shoot(fork, axis[size_t(t * (axis.size() - 1))], dir, len * f.range(.42f, .74f), .0019f);
        }
        p.curves.push_back(std::move(stem));
        if (!m.empty()) {
            geom_ops::compute_normals(m);
            p.meshes.push_back(std::move(m));
            p.curves.push_back(std::move(ribs));
        }
        prototype(std::move(p));
    }

    float crown_radius(float u) const {
        // Widest a little below the middle, narrowing to an airy pointed top.
        float v = u < .36f ? (.36f - u) / .46f : (u - .36f) / .66f;
        return std::pow(std::max(0.f, 1 - v * v), .62f);
    }

    void stem(int index) {
        Seed key = seed.child("stem", index);
        Rng r(key);
        Stem& s = stems[index];
        float bearing = Rng(seed.child("clump")).uniform() * kTwoPi + index * (kTwoPi / stems.size()) + r.range(-.3f, .3f);
        bool clump = stems.size() > 1;
        s.phase = r.uniform() * kTwoPi;
        s.height = height * (index ? r.range(.80f, .95f) : 1);
        s.crown = s.height * r.range(.33f, .40f);
        s.reach = s.height * r.range(.185f, .215f);
        Vec3 out_dir = radial(bearing);
        Vec3 foot = clump ? out_dir * (radius * .92f) : Vec3{};
        Vec3 lean = out_dir * (s.height * (clump ? r.range(.085f, .135f) : r.range(.01f, .03f)));
        lean += Vec3{.13f * env.wind_damage * s.height, 0, 0};
        Vec3 side = cross(up, out_dir);
        s.root = int(tree.nodes.size());
        for (float z = -.45f;;) {
            float t = saturate(z / s.height);
            // The stem leaves the stool at an angle and straightens to light.
            float drift = .10f * std::sin(5.2f * t + s.phase) + .05f * std::sin(13 * t + 2 * s.phase);
            Vec3 p = foot + up * z + lean * (1.55f * t - .55f * t * t) + side * (drift * t * 4) + out_dir * (.22f * drift);
            s.top = grow(p, z < -.4f ? -1 : s.top, bole, 0);
            if (z >= s.height) break;
            z = std::min(s.height, z + (z < 1 ? .09f : .17f));
        }
        int count = int(26 * (.6f + .4f * height / 17));
        for (int i = 0; i < count; ++i) {
            Seed bud = key.child("limb", i);
            Rng b(bud);
            float u = std::pow((i + b.uniform()) / count, .92f) * .93f;
            float z = lerpf(s.crown, s.height, u);
            float angle = s.phase + i * divergence + b.range(-.4f, .4f);
            if (clump && std::cos(angle - bearing) < -.35f && u < .6f && b.chance(.6f)) continue;
            int node = s.root;
            while (node < s.top && tree.nodes[node].pos.z < z) ++node;
            Vec3 d = radial(angle);
            float reach = s.reach * crown_radius(u) * b.range(.52f, .86f) + .3f;
            s.scars.push_back({angle, z, .05f + .02f * reach, b.range(.6f, 1.4f)});
            if (b.chance(.5f * env.wind_damage)) continue;
            float rise = b.range(.85f, 1.35f) + .7f * u;
            float sweep = b.range(-.35f, .35f);
            float arch = b.range(.7f, 1.5f) + .8f * env.snow_load;
            Vec3 p = tree.nodes[node].pos;
            int steps = std::max(3, int(reach * 1.35f / .22f));
            for (int j = 1; j <= steps; ++j) {
                float t = float(j) / steps;
                Vec3 wander = b.unit_sphere() * .13f;
                Vec3 dir = normalize(d + cross(up, d) * (sweep * std::sin(3 * t)) + up * (rise - arch * t) + wander);
                p += dir * (reach * 1.35f / steps);
                node = grow(p, node, limbs, 1);
            }
        }
        // Shed lower limbs leave swept black scars on the clear bole.
        for (int i = 0; i < 17; ++i) {
            Rng b(key.child("scar", i));
            float z = b.range(.9f, s.crown * 1.15f);
            float angle = b.uniform() * kTwoPi;
            float half = b.range(.035f, .11f);
            float drop = b.range(.5f, 1.7f);
            s.scars.push_back({angle, z, half, drop});
        }
    }

    void canopy() {
        std::vector<Vec3> sites;
        for (size_t k = 0; k < stems.size(); ++k) {
            const Stem& s = stems[k];
            Seed key = seed.child("light", k);
            Rng r(key);
            int goal = int(1150 * std::pow(s.height / 16, 1.6f));
            Vec3 offset = r.unit_sphere() * 17;
            for (int tries = 0; goal > 0 && tries < 60000; ++tries) {
                float u = r.uniform() * 1.02f - .06f;
                float a = r.uniform() * kTwoPi;
                float d = std::pow(r.uniform(), .40f);
                float z = lerpf(s.crown, s.height, u);
                Vec3 center = axis_at(s.root, s.top, z).first;
                Vec3 lobes = radial(a) * 1.7f + up * (u * 3) + offset;
                float reach = s.reach * crown_radius(std::max(u, 0.f)) * (1 + .42f * gradient_noise(lobes));
                Vec3 p = center + radial(a) * (d * reach);
                p.z = z;
                // Keep pockets of sky between the foliage tiers.
                if (gradient_noise(p * Vec3{.62f, .62f, .95f} + offset) < .01f) continue;
                sites.push_back(p);
                --goal;
            }
        }
        colonize(std::move(sites), seed.child("ramify"), .19f, .40f, up * .10f, .55f, 0);
    }

    void leaves() {
        int count = int(tree.nodes.size());
        std::vector<char> parent(count);
        for (auto& n : tree.nodes)
            if (n.parent >= 0) parent[n.parent] = 1;
        for (int i = 0; i < count; ++i) {
            const auto& n = tree.nodes[i];
            bool tip = !parent[i];
            if (n.part == roots || n.radius > .0125f || (!tip && n.order == 0)) continue;
            Seed key = seed.child("shoot", i);
            Rng r(key);
            if (!tip && r.chance(.42f)) continue;
            float level = saturate(n.pos.z / height);
            float scorch = smoothstep(.05f, .85f, env.burn_severity * 1.25f - .4f * level);
            if (r.chance(.95f * scorch) || r.chance(.3f * env.wind_damage)) continue;
            int shoots = tip ? 2 : 1;
            for (int k = 0; k < shoots; ++k) {
                Vec3 d = heading(i);
                Vec3 side = normalize(cross(d, up + r.unit_sphere() * .2f));
                if (r.chance(.5f)) side = -side;
                Vec3 outward = flat(d + r.unit_sphere() * .5f);
                bool hang = r.chance(.76f - .42f * smoothstep(.75f, 1.f, level));
                InstanceState st;
                st.instance_id = uint32_t(key.value + k);
                st.scorch = scorch;
                float light = r.range(.84f, 1.14f) * lerpf(.84f, 1.06f, level);
                float warm = gradient_noise(n.pos * .8f + grain);
                st.tint_scale = Vec3{1 + .22f * warm, 1 + .05f * warm, 1 - .2f * warm} * light;
                float size = r.range(.80f, 1.18f);
                if (hang) {
                    Vec3 fall = outward * r.range(-.05f, .5f) - up;
                    fall = normalize(fall + r.unit_sphere() * .16f);
                    int id = fan_types + r.range_int(0, hang_types - 1);
                    out.instances[id].add(orient(n.pos, fall, outward, size), st);
                } else {
                    float splay = tip ? r.range(0, .5f) : r.range(.6f, 1.2f);
                    Vec3 dir = normalize(d + side * splay + up * r.range(.05f, .5f));
                    int id = r.range_int(0, fan_types - 1);
                    out.instances[id].add(orient(n.pos, dir, up + r.unit_sphere() * .4f, size), st);
                }
            }
        }
    }

    // Flutes near the ground, and slight swellings further up the stem.
    float girth_lift(float theta, float z, float r, float phase) const {
        float flare = std::exp(-4.6f * std::max(z, 0.f) / std::max(.2f, 4 * radius));
        float lobe = .5f + .5f * std::cos(5 * theta + phase + .5f * std::sin(2 * theta));
        float swell = gradient_noise(radial(theta) * .9f + Vec3{0, phase, z * 1.7f});
        return r * (flare * (.13f + .40f * lobe * lobe) + .035f * swell);
    }

    float peel_cover(int stem_id, float theta, float z) const {
        float cover = 0;
        for (auto& p : peels) {
            if (p.stem != stem_id || std::abs(z - p.z) > p.width) continue;
            float u = std::remainder(theta - p.theta, kTwoPi) / p.arc;
            // The strip hugs the stem to begin with, then stands clear of it.
            if (u < -.04f || u > 1.02f) continue;
            float v = std::abs(z - p.z) / (.5f * p.width);
            float rag = .55f * gradient_noise({theta * 7, z * 21, p.z}) + .3f * gradient_noise({theta * 23, z * 60, p.z});
            cover = std::max(cover, (1 - smoothstep(.62f, .98f, v + rag)) * smoothstep(1 - p.free - .06f, 1 - p.free + .10f, u + .22f * rag)
                                    * (1 - smoothstep(.74f, 1.02f, u - .2f * rag)));
        }
        return cover;
    }

    void place_peels() {
        for (size_t k = 0; k < stems.size(); ++k) {
            Seed key = seed.child("peel", k);
            int count = int((34 + 46 * env.age) * (.7f + .6f * env.weathering));
            for (int i = 0; i < count; ++i) {
                Rng r(key.child("strip", i));
                float z = .35f + (stems[k].crown * 1.25f) * std::pow(r.uniform(), 1.15f);
                float theta = r.uniform() * kTwoPi;
                float arc = r.range(.5f, 2.3f);
                float width = .012f + .10f * std::pow(r.uniform(), 2.4f);
                float free = r.range(.25f, .8f);
                peels.push_back({int(k), theta, z, arc, width, free});
            }
        }
    }

    int stem_of(Vec3 p) const {
        int best = 0;
        float gap = 1e9f;
        for (size_t k = 0; k < stems.size(); ++k) {
            auto [c, r] = axis_at(stems[k].root, stems[k].top, p.z);
            float d = length(p - c) - r;
            if (d < gap) { gap = d; best = int(k); }
        }
        return best;
    }

    Skin skin(const Spot& s) const {
        Skin k;
        Vec3 q{s.ring.x, s.ring.y, s.s};
        float z = s.p.z;
        // Reddish twigs whiten as the first papery layers split away.
        float white = smoothstep(.013f, .034f, s.r + .006f * gradient_noise(q * 9 + grain));
        float cloud = fbm(q * Vec3{3.4f, 3.4f, 2.2f} + grain, 3);
        float band = gradient_noise(q * Vec3{5, 5, 46} + grain);       // horizontal laps
        float fine = gradient_noise(q * Vec3{30, 30, 160} + grain);
        Vec3 paper_rgb = lerp(Vec3{.60f, .575f, .52f}, Vec3{.55f, .445f, .345f}, smoothstep(.05f, .55f, cloud));
        paper_rgb = lerp(paper_rgb, {.40f, .385f, .35f}, .55f * smoothstep(.12f, .5f, -cloud));
        paper_rgb = paper_rgb * (1 + .16f * band + .07f * fine);
        k.rgb = lerp(Vec3{.072f, .037f, .024f} * (1 + .4f * fine), paper_rgb, white);
        k.nir = lerpf(.24f, .64f + .05f * cloud, white);
        k.lift = white * .0011f * (band + .5f * fine);
        k.tone = .3f * cloud;
        if (s.part == roots || s.part == bole) {
            int id = stem_of(s.p);
            const Stem& st = stems[id];
            float height_z = std::max(z, 0.f);
            if (s.part == bole) k.lift += girth_lift(s.theta, z, s.r, st.phase);
            // Old butts lose the paper and break into dark blocky ridges.
            float old = (.18f + .95f * env.age * env.age) * (.75f + .5f * radius / .16f);
            float edge = old * (1 + .8f * cloud + .35f * std::sin(3 * s.theta + st.phase)) - height_z;
            float rough = smoothstep(-.10f, .12f, edge + .3f * gradient_noise(q * Vec3{14, 14, 5} + grain));
            Vec2 cell = worley_noise(q * Vec3{24, 24, 7} + Vec3(.5f * gradient_noise(q * 11)) + grain);
            float plate = smoothstep(.03f, .30f, cell.y - cell.x);
            k.rgb = lerp(k.rgb, lerp(Vec3{.020f, .015f, .012f}, Vec3{.135f, .112f, .088f}, plate) * (1 + .5f * fine), rough);
            k.nir = lerpf(k.nir, .10f + .15f * plate, rough);
            k.ao = lerpf(1, .35f + .65f * plate, rough);
            k.lift += rough * std::min(.012f, .08f * s.r) * (plate - .4f + .5f * cloud);
            // Black chevrons where a limb collar has pushed the bark aside.
            for (Vec4 c : st.scars) {
                float du = std::remainder(s.theta - c.x, kTwoPi) * s.r;
                float reach = c.z + .55f * s.r;
                if (std::abs(du) > reach || std::abs(z - c.y) > .5f) continue;
                float v = std::abs(du) / reach;
                float line = c.y + .02f - c.w * reach * .75f * std::pow(v, 1.2f) - z;
                float half = (.32f * c.z + .006f) * (1 - v * v) + .003f;
                float ink = 1 - smoothstep(.55f, 1.15f, std::abs(line) / half + .3f * fine);
                k.rgb = lerp(k.rgb, {.026f, .021f, .018f}, .94f * ink);
                k.nir = lerpf(k.nir, .10f, ink);
                k.lift += .004f * ink * (1 - v);
            }
            float bare = s.part == bole ? peel_cover(id, s.theta, z) * (1 - rough) : 0;
            Vec3 cambium = lerp(Vec3{.50f, .355f, .245f}, Vec3{.41f, .235f, .135f}, saturate(.5f + band));
            k.rgb = lerp(k.rgb, cambium, .85f * bare);
            k.nir = lerpf(k.nir, .55f, bare);
            k.lift -= .0009f * bare;
            // Algae and splash on the damp butt.
            float moss = (1 - smoothstep(.02f, .45f, height_z)) * smoothstep(-.1f, .35f, cloud + .4f * env.moisture - .1f);
            k.rgb = lerp(k.rgb, {.052f, .070f, .022f}, .7f * moss);
            k.nir = lerpf(k.nir, .36f, .7f * moss);
        }
        float burn = smoothstep(0, .3f, env.burn_severity * (1.1f + .8f * cloud) - z / height * .9f) * (env.burn_severity > 0);
        k.rgb = lerp(k.rgb, {.017f, .015f, .014f}, burn);
        k.nir = lerpf(k.nir, .035f, burn);
        return k;
    }

    Vec3 surface(const Stem& s, float theta, float z, float lift) const {
        auto [c, r] = axis_at(s.root, s.top, z);
        return Vec3{c.x, c.y, z} + radial(theta) * (r + girth_lift(theta, z, r, s.phase) + lift);
    }

    void lenticels() {
        Mesh m;
        m.name = "Horizontal lenticels";
        m.default_part = marks;
        m.default_material = pore;
        for (size_t k = 0; k < stems.size(); ++k) {
            const Stem& s = stems[k];
            int count = int(s.height * 135);
            for (int i = 0; i < count; ++i) {
                Rng r(seed.child("lenticel", i + 100000 * k));
                float z = .7f + (s.height * .82f - .7f) * r.uniform();
                float theta = r.uniform() * kTwoPi;
                float girth = axis_at(s.root, s.top, z).second;
                if (girth < .03f) continue;
                float span = .006f + .05f * std::pow(r.uniform(), 2.6f);
                float arc = std::min(.7f, span / girth);
                float half = r.range(.0011f, .0027f) + .02f * span;
                float slope = r.range(-.05f, .05f);
                if (peel_cover(int(k), theta, z) > .3f) continue;
                int steps = 3 + int(arc * 9);
                float tone = r.range(-.7f, .7f);
                for (int j = 0; j <= steps; ++j) {
                    float u = 2.f * j / steps - 1;
                    float w = half * std::sqrt(1.02f - u * u) * r.range(.75f, 1.2f);
                    float h = z + u * span * slope;
                    for (int side : {-1, 1}) {
                        m.positions.push_back(surface(s, theta + u * arc, h + side * w, .0024f));
                        SurfaceAttrs a;
                        a.height_above_ground = h;
                        a.color_jitter = tone;
                        m.attrs.push_back(a);
                    }
                    uint32_t n = uint32_t(m.positions.size());
                    if (j) m.indices.insert(m.indices.end(), {n - 4, n - 2, n - 1, n - 4, n - 1, n - 3});
                }
            }
        }
        geom_ops::compute_normals(m);
        compact(m);
        out.meshes.push_back(std::move(m));
    }

    void curls() {
        Mesh m;
        m.name = "Curled bark sheets";
        m.default_part = paper;
        m.default_material = inner;
        m.double_sided = true;
        for (size_t i = 0; i < peels.size(); ++i) {
            const Peel& p = peels[i];
            const Stem& s = stems[p.stem];
            Rng r(seed.child("curl", i));
            float girth = axis_at(s.root, s.top, p.z).second;
            float len = p.arc * girth;
            float coil = r.range(.007f, .026f) + .05f * len;
            float droop = r.range(.05f, .5f);
            int steps = 9 + int(len / .012f);
            int cols = 4 + int(p.width / .012f);
            // Follow the stem, then unroll against its curvature.
            Vec3 at = surface(s, p.theta, p.z, 0) - up * p.z;
            Vec3 center = axis_at(s.root, s.top, p.z).first;
            center.z = 0;
            float bearing = p.theta + kHalfPi;
            float hold = 1 - p.free;
            std::vector<Vec3> path;
            for (int j = 0; j <= steps; ++j) {
                float u = float(j) / steps;
                if (u < hold) {
                    at = surface(s, p.theta + p.arc * u, p.z, .0026f) - up * p.z;
                    bearing = p.theta + p.arc * u + kHalfPi;
                } else {
                    bearing -= len / steps / coil * smoothstep(hold, hold + .25f, u);
                    at += radial(bearing) * (len / steps);
                    Vec3 away = at - center;
                    float need = girth * 1.05f + .004f;
                    if (length(away) < need) at = center + normalize(away) * need;
                }
                path.push_back(at);
            }
            uint32_t base = uint32_t(m.positions.size());
            for (int j = 0; j <= steps; ++j) {
                float u = float(j) / steps, lift = std::max(0.f, u - hold);
                float taper = 1 - .7f * lift - .3f * smoothstep(.8f, 1.f, u);
                for (int c = 0; c <= cols; ++c) {
                    float v = 2.f * c / cols - 1;
                    bool edge = c == 0 || c == cols;
                    float rag = .42f * gradient_noise({u * 5, float(c > cols / 2) * 3, float(i)}) * std::abs(v);
                    if (edge) rag += r.range(-.10f, .10f);
                    float h = p.z + .5f * p.width * taper * (v + rag) - droop * lift * lift * len;
                    Vec3 q = path[j] + up * h;
                    q += normalize(path[j] - center) * (.006f * lift * gradient_noise({v * 2, u * 6, float(i)}));
                    m.positions.push_back(q);
                    float curl_side = smoothstep(.0f, .2f, lift);
                    // The exposed underside keeps the warm cambial pigment.
                    Vec3 rgb = lerp(Vec3{.58f, .53f, .45f}, Vec3{.53f, .385f, .265f}, .8f * curl_side + .12f * std::abs(v));
                    m.vertex_albedo.emplace_back(rgb * (1 + .12f * gradient_noise(q * 40)), .60f);
                    SurfaceAttrs a;
                    a.height_above_ground = h;
                    m.attrs.push_back(a);
                    if (!j || !c) continue;
                    uint32_t n = base + uint32_t(j * (cols + 1) + c), w = uint32_t(cols) + 1;
                    m.indices.insert(m.indices.end(), {n - w - 1, n - 1, n, n - w - 1, n, n - w});
                }
            }
        }
        if (m.empty()) return;
        geom_ops::compute_normals(m);
        compact(m);
        out.meshes.push_back(std::move(m));
    }

    float ground_level(float x, float y) const {
        Vec3 p{x, y, 0};
        float edge = length(p) / (height * .19f) + .45f * gradient_noise(p * .9f + grain);
        float mound = .035f + .05f * fbm(p * 1.6f + grain, 4) + .07f * std::exp(-length_sq(p) / (radius * radius * 22));
        return lerpf(mound, -.06f, smoothstep(.62f, 1.f, edge));
    }

    void floor() {
        auto& h = out.terrain_hint;
        h.slope_deg = 0;
        h.relief_amplitude = 0;
        h.ground_material = mat_id(B::MossLichen);
        h.accent_material = mat_id(B::MossLichen);
        h.accent_radius = height * .34f;
        h.grass_density = 2.6f;
        h.preferred_target_z = height * .38f;
        h.preferred_camera_dist = height * 1.4f;
        soil_sheet("Birch humus", humus, height * .25f, 150, [&](float x, float y) { return ground_level(x, y); },
                   [&](Vec3 p) {
                       float moss = smoothstep(.0f, .4f, fbm(p * 2.3f + grain, 3) + .25f * env.moisture);
                       return Vec4{lerp(Vec3{.075f, .050f, .027f}, Vec3{.056f, .074f, .024f}, moss), lerpf(.17f, .36f, moss)};
                   });
        // Fresh yellow leaves lie over grey-brown leaves from last year.
        std::vector<uint32_t> drift;
        for (int i = 0; i < 5; ++i) {
            Seed key = seed.child("litter", i);
            Prototype p;
            p.name = "Birch leaf litter " + std::to_string(i);
            Mesh m;
            m.name = "Shed leaves";
            m.default_part = litter;
            m.double_sided = true;
            auto ribs = strands("Shed petioles", dry, litter);
            for (int j = 0; j < 9; ++j) {
                Rng r(key.child("leaf", j));
                Vec2 d = r.disk() * .17f;
                float lift = r.range(.003f, .016f);
                bool fresh = r.chance(.24f + .5f * gold);
                Vec3 face = normalize(up + r.unit_sphere() * .3f);
                Vec3 axis = radial(r.uniform() * kTwoPi);
                axis = normalize(axis - face * dot(axis, face));
                blade(m, ribs, key.child("cast", j), {d.x, d.y, lift}, axis, face, r.range(.05f, .078f),
                      fresh ? dry : mould, true);
            }
            geom_ops::compute_normals(m);
            p.meshes.push_back(std::move(m));
            p.curves.push_back(std::move(ribs));
            drift.push_back(prototype(std::move(p)));
        }
        float field = height * .24f;
        for (int i = 0; i < int(1100 + 1500 * gold); ++i) {
            Rng r(seed.child("cast", i));
            float d = radius * 1.3f + field * std::pow(r.uniform(), .75f);
            Vec3 p = radial(r.uniform() * kTwoPi) * d;
            p.z = std::max(0.f, ground_level(p.x, p.y)) + .002f;
            InstanceState st;
            st.instance_id = uint32_t(i);
            st.tint_scale = Vec3(r.range(.55f, 1.25f));
            Vec3 face = radial(r.uniform() * kTwoPi);
            Vec3 tilt = up + r.unit_sphere() * .08f;
            out.instances[drift[i % drift.size()]].add(orient(p, tilt, face, r.range(.8f, 1.2f)), st);
        }
        auto tufts = tussocks(sward, mat_id(B::DryGrass), .20f, .0021f, .16f + .4f * gold, 46);
        for (int i = 0; i < 3200; ++i) {
            Rng r(seed.child("tuft", i));
            float bearing = r.uniform() * kTwoPi;
            Vec3 p = radial(bearing) * (radius * 2.2f + field * 1.45f * std::pow(r.uniform(), .7f));
            // Shade thins the sward by the stool, and it breaks up outwards.
            float far = length(p) / field;
            float patch = 1.1f * gradient_noise(p * .7f + grain) + .55f * smoothstep(.2f, .8f, far)
                        - .85f * smoothstep(.65f, 1.45f, far);
            if (patch < r.range(-.45f, .7f)) continue;
            p.z = std::max(0.f, ground_level(p.x, p.y));
            InstanceState st;
            st.instance_id = uint32_t(i);
            st.tint_scale = Vec3(r.range(.75f, 1.2f));
            float spin = r.uniform() * kTwoPi;
            out.instances[tufts[i % tufts.size()]].add(orient(p, up, radial(spin), r.range(.55f, 1.35f)), st);
        }
        auto sticks = strands("Fallen birch twigs", wood, litter, Type::RoundBSpline);
        for (int i = 0; i < 90; ++i) {
            Rng r(seed.child("stick", i));
            float bearing = r.uniform() * kTwoPi;
            Vec3 a = radial(bearing) * (radius * 1.5f + field * .8f * r.uniform());
            float aim = r.uniform() * kTwoPi;
            Vec3 d = radial(aim) * r.range(.06f, .24f);
            float w = r.range(.0015f, .006f);
            std::vector<Vec3> pts;
            for (int j = 0; j < 4; ++j) {
                Vec3 p = a + d * float(j) + r.unit_sphere() * .02f;
                p.z = std::max(0.f, ground_level(p.x, p.y)) + w + .004f;
                pts.push_back(p);
            }
            sticks.add_strand(pts, {w, w * .9f, w * .7f, w * .4f}, r.range(-.8f, .8f));
        }
        out.curves.push_back(std::move(sticks));
    }

    void build() {
        for (int i = 0; i < fan_types; ++i) spray(i, false);
        for (int i = 0; i < hang_types; ++i) spray(i, true);
        for (size_t i = 0; i < stems.size(); ++i) stem(int(i));
        canopy();
        thicken(.0026f);
        for (size_t i = 0; i < stems.size(); ++i) {
            int collar = stems[i].root;
            while (tree.nodes[collar].pos.z < .10f) ++collar;
            surface_roots(seed.child("roots", i), collar, 5, stems[i].phase, 5.2f);
        }
        place_peels();
        // Coarsen with girth, so a veteran costs no more than a pole.
        float grade = std::max(1.f, std::sqrt(height * radius / 2.5f));
        wrap([&](const Spot& s) { return skin(s); },
             [&](float z, float r) { return grade * (r < .02f ? .10f : r < .045f ? .028f : z < 2.6f ? .0078f : .0135f); }, .0105f);
        lenticels();
        curls();
        leaves();
        floor();
        finish(720, 1.05f);
    }
};

bool generate(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out = {};
    out.asset_name = "paper_birch";
    out.category = "vegetation.tree";
    Birch(out, seed, params, env).build();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("paper_birch", "vegetation.tree", "Paper birch (Betula papyrifera) with peeling white bark", generate)
