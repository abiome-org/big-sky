#include "sierra/geom_ops.hpp"
#include "sierra/plugin.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <map>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {
using namespace sierra;
using B = BuiltinMaterial;
using D = MicroDetailType;
using Kind = CutoutVolume::Kind;
constexpr Vec3 Z{0, 0, 1};
constexpr float sides[] = {-1.f, 1.f};

// Painted reflectance of one surface point. A negative nir follows the visible grey.
struct Tone {
    Vec3 rgb;
    float nir = -1, wear = 0, damp = 0;
};

Mesh blank(const char* name, MaterialId mat, PartId part) {
    Mesh m;
    m.name = name;
    m.default_material = mat;
    m.default_part = part;
    return m;
}

// Regular grid over (u, v). The front faces du x dv. Quads fully outside keep() are left open.
template <class F, class K>
void sheet(Mesh& m, int nu, int nv, F point, K keep) {
    uint32_t base = m.positions.size(), w = nu + 1;
    std::vector<char> in;
    for (int j = 0; j <= nv; ++j)
        for (int i = 0; i <= nu; ++i) {
            Vec3 p = point(float(i) / nu, float(j) / nv);
            m.positions.push_back(p);
            in.push_back(keep(p));
        }
    for (int j = 0; j < nv; ++j)
        for (int i = 0; i < nu; ++i) {
            uint32_t a = j * w + i, b = a + 1, d = a + w, c = d + 1;
            if (!(in[a] || in[b] || in[c] || in[d])) continue;
            m.indices.insert(m.indices.end(), {base + a, base + b, base + c, base + a, base + c, base + d});
        }
}
template <class F>
void sheet(Mesh& m, int nu, int nv, F point) {
    sheet(m, nu, nv, point, [](Vec3) { return true; });
}

// shade(position, normal) sets the measured base colour below the procedural grain.
template <class F>
void paint(Mesh& m, F shade) {
    if (m.normals.size() != m.positions.size()) geom_ops::compute_normals(m);
    m.attrs.assign(m.positions.size(), {});
    m.vertex_albedo.resize(m.positions.size());
    for (size_t i = 0; i < m.positions.size(); ++i) {
        Tone t = shade(m.positions[i], m.normals[i]);
        Vec3 c = clamp(t.rgb, .004f, .8f);
        m.vertex_albedo[i] = Vec4(c, t.nir < 0 ? 1.1f * luminance(c) + .012f : t.nir);
        m.attrs[i].wear = saturate(t.wear);
        m.attrs[i].moisture = saturate(t.damp);
    }
}

void box(Mesh& m, Vec3 centre, Vec3 size, float bevel, MaterialId mat, PartId part, const Mat4& frame = {}) {
    geom_ops::append_mesh(m, geom_ops::make_beveled_box(size * .5f, bevel, mat, part),
                          frame * Mat4::translation(centre));
}
// Joint-bounded block: a soft intersection of half-spaces over the unit sphere. The
// exponent sets how far the arrises have been rounded (5 river cobble, 40 fresh break).
Mesh crag(Seed seed, int level, float arris, MaterialId mat, PartId part) {
    RockOptions o;
    o.subdivisions = level;
    o.fracture_planes = 0;
    o.fracture_strength = o.ridge_strength = o.micro_roughness = o.flatten_bottom = 0;
    o.material = mat;
    o.part = part;
    Mesh m = geom_ops::make_displaced_rock(seed, Vec3(1), o);
    Rng rng(seed.child("joints"));
    std::vector<Vec4> cuts;
    for (int i = 0; i < 3; ++i) {
        Vec3 skew = rng.unit_sphere() * .3f;
        Vec3 axis = normalize(Vec3{float(i == 0), float(i == 1), float(i == 2)} + skew);
        for (float s : sides) {
            float d = rng.range(.56f, .8f);
            cuts.emplace_back(axis * s, d);
        }
    }
    int spalls = rng.range_int(4, 8);
    for (int i = 0; i < spalls; ++i) {
        Vec3 n = rng.unit_sphere();
        float d = rng.range(.66f, .9f);
        cuts.emplace_back(n, d);
    }
    Vec3 shift = rng.unit_sphere() * 19;
    for (Vec3& p : m.positions) {
        float sum = 0;
        for (Vec4 c : cuts) sum += std::pow(std::max(0.f, dot(c.xyz(), p) / c.w), arris);
        float r = std::pow(sum, -1 / arris);
        Vec3 q = p * r;
        float chip = smoothstep(.25f, .6f, gradient_noise(q * 3.1f + shift));
        p = q * (1 + .05f * fbm(q * 2.6f + shift, 3) + .016f * gradient_noise(q * 11 + shift) - .055f * chip);
    }
    geom_ops::compute_normals(m);
    return m;
}

// Split long edges at their midpoints. The choice depends on edge length alone, so
// neighbouring faces with separate normals still meet without cracks.
void refine(Mesh& m, float limit) {
    if (m.normals.size() != m.positions.size()) geom_ops::compute_normals(m);
    m.uvs.clear();
    m.tangents.clear();
    m.face_materials.clear();
    m.face_parts.clear();
    m.attrs.clear();
    for (int pass = 0; pass < 14; ++pass) {
        std::map<std::pair<uint32_t, uint32_t>, uint32_t> mids;
        auto mid = [&](uint32_t a, uint32_t b) -> int64_t {
            if (length(m.positions[a] - m.positions[b]) <= limit) return -1;
            auto [it, fresh] = mids.try_emplace(std::minmax(a, b), uint32_t(m.positions.size()));
            if (fresh) {
                Vec3 p = (m.positions[a] + m.positions[b]) * .5f, n = normalize(m.normals[a] + m.normals[b]);
                m.positions.push_back(p);
                m.normals.push_back(n);
            }
            return it->second;
        };
        std::vector<uint32_t> next;
        next.reserve(m.indices.size() * 2);
        bool split = false;
        for (size_t f = 0; f < m.indices.size(); f += 3) {
            uint32_t v[3] = {m.indices[f], m.indices[f + 1], m.indices[f + 2]};
            int64_t e[3];
            for (int i = 0; i < 3; ++i) e[i] = mid(v[i], v[(i + 1) % 3]);
            int cuts = (e[0] >= 0) + (e[1] >= 0) + (e[2] >= 0);
            split |= cuts > 0;
            auto tri = [&](int64_t a, int64_t b, int64_t c) {
                next.insert(next.end(), {uint32_t(a), uint32_t(b), uint32_t(c)});
            };
            if (cuts == 0) tri(v[0], v[1], v[2]);
            if (cuts == 3) tri(v[0], e[0], e[2]), tri(e[0], v[1], e[1]), tri(e[2], e[1], v[2]), tri(e[0], e[1], e[2]);
            if (cuts == 1 || cuts == 2)
                for (int i = 0; i < 3; ++i) {
                    int j = (i + 1) % 3, k = (i + 2) % 3;
                    if (cuts == 1 && e[i] >= 0) tri(v[i], e[i], v[k]), tri(e[i], v[j], v[k]);
                    if (cuts == 2 && e[i] < 0) tri(v[i], v[j], e[j]), tri(v[i], e[j], e[k]), tri(e[k], e[j], v[k]);
                }
        }
        m.indices = std::move(next);
        if (!split) break;
    }
}

struct Station {
    Vec3 origin, right, up;
};
// Closed counterclockwise section (looking against the direction of travel) carried through
// stations. Each side has its own normals, so arrises stay crisp. Ends are fanned from the centroid.
void loft(Mesh& m, const std::vector<Vec2>& section, const std::vector<Station>& path, bool caps = true) {
    size_t n = section.size();
    auto at = [&](size_t s, Vec2 q) { return path[s].origin + path[s].right * q.x + path[s].up * q.y; };
    for (size_t k = 0; k < n; ++k) {
        uint32_t base = m.positions.size();
        for (size_t s = 0; s < path.size(); ++s) {
            m.positions.push_back(at(s, section[k]));
            m.positions.push_back(at(s, section[(k + 1) % n]));
            if (!s) continue;
            uint32_t a = base + 2 * s - 2, b = a + 1, d = a + 2, c = a + 3;
            m.indices.insert(m.indices.end(), {a, b, c, a, c, d});
        }
    }
    if (!caps) return;
    Vec2 mean{0, 0};
    for (Vec2 q : section) mean = mean + q / float(n);
    for (size_t s : {size_t(0), path.size() - 1}) {
        uint32_t base = m.positions.size();
        m.positions.push_back(at(s, mean));
        for (Vec2 q : section) m.positions.push_back(at(s, q));
        for (size_t k = 0; k < n; ++k) {
            uint32_t a = base + 1 + k, b = base + 1 + (k + 1) % n;
            if (s) std::swap(a, b);
            m.indices.insert(m.indices.end(), {base, b, a});
        }
    }
}

// Frame at p with local +Z along n.
Mat4 facing(Vec3 p, Vec3 n) {
    Basis b = Basis::from_normal(n);
    return Mat4::from_basis(b.tangent, b.bitangent, b.normal, p);
}
void rod(Mesh& m, Vec3 a, Vec3 b, float r, int n, MaterialId mat, PartId part) {
    geom_ops::append_mesh(m, geom_ops::make_cylinder(r, r, length(b - a), n, 1, mat, part), facing(a, b - a));
}

struct Site {
    AssetGeometry& out;
    Seed seed;
    EnvState env;
    float wear; // Combined exposure age, 0 to 1
    Vec3 phase;

    Site(AssetGeometry& a, Seed s, const EnvState& e)
        : out(a), seed(s), env(e), wear(saturate(.6f * e.weathering + .4f * e.age)),
          phase(Rng(s.child("phase")).unit_sphere() * 29) {}

    MaterialId mineral(const char* name, B from, D detail, Vec3 rgb, float nir, float bump, float scale) {
        auto m = out.custom_materials.get(mat_id(from));
        m.name = name;
        m.micro_detail = detail;
        m.reflectance = Spectrum12::from_rgb_and_nir(rgb, nir);
        m.bump_strength = bump;
        m.bump_scale = scale;
        m.weathering_tint = rgb * .42f;
        return out.custom_materials.register_material(m);
    }
    MaterialId coating(const char* name, Vec3 rgb, float nir, float rough, float metal = 0) {
        auto m = out.custom_materials.get(mat_id(B::GalvanizedSteel));
        m.name = name;
        m.reflectance = Spectrum12::from_rgb_and_nir(rgb, nir);
        m.metallic = metal;
        m.mat_class = metal > .5f ? MaterialClass::Conductor : MaterialClass::OpaqueDielectric;
        m.anisotropy = 0;
        m.roughness = rough + .12f * wear;
        m.thermal_emissivity = metal > .5f ? .3f : .9f;
        m.weathering_tint = metal > .5f ? Vec3{.12f, .1f, .08f} : rgb * .4f + Vec3{.03f, .022f, .014f};
        return out.custom_materials.register_material(m);
    }
    uint32_t stock(Prototype p) {
        uint32_t id = out.add_prototype(std::move(p));
        out.instances.emplace_back().prototype_index = id;
        return id;
    }
    uint32_t stock(Mesh m) {
        Prototype p;
        p.name = m.name;
        geom_ops::ensure_attrs(m);
        p.meshes.push_back(std::move(m));
        return stock(std::move(p));
    }
    void place(uint32_t id, const Mat4& xf, Vec3 tint = Vec3(1), float moisture = 0) {
        InstanceState st;
        st.tint_scale = tint;
        st.nir_scale = (tint.x + tint.y + tint.z) / 3;
        st.moisture = moisture;
        out.instances[id].add(xf, st);
    }
    void cut(Kind kind, float x, float y, float hx, float hy, float level, float blend, B top) {
        CutoutVolume c;
        c.kind = kind;
        c.center = {x, y, 0};
        c.half_extents = {hx, hy, 1};
        c.target_z = level;
        c.blend_width = blend;
        c.surface_material = mat_id(top);
        out.cutouts.push_back(c);
    }
    // Graded terrain below the site, without the seeded relief that the host adds later.
    float grade(float x, float y) const {
        return geom_ops::sample_terrain_height(x, y, out.terrain_hint, out.cutouts, seed);
    }
    float dormancy() const {
        return std::max(smoothstep(.2f, .06f, env.season), smoothstep(.76f, .96f, env.season));
    }

    // Cast face, s metres along it, drop below its top and foot above the wetted base.
    // Form joints and tie cups hold grime, and runoff fades below the coping.
    Tone cast(Vec3 p, float s, float drop, float foot, float panel = 2.44f, float lift = 1.22f) const {
        Vec3 q = p + phase;
        float cloud = fbm(q * .6f, 4), fine = fbm(q * 4.6f, 3);
        float board = value_noise({std::floor(s / panel), std::floor(drop / lift), phase.x}) - .5f;
        float seam = std::max(1 - smoothstep(.008f, .03f, std::abs(std::remainder(s, panel))),
                              1 - smoothstep(.008f, .026f, std::abs(std::remainder(drop, lift))));
        float tie = 1 - smoothstep(.022f, .045f, std::hypot(std::remainder(s + panel / 4, panel / 2),
                                                            std::remainder(drop - lift / 4, lift / 2)));
        float run = gradient_noise({s * 4.3f, drop * .3f, phase.y}) + .55f * gradient_noise({s * 15, drop * .6f, phase.z});
        float streak = wear * smoothstep(-.12f, .6f, run) * std::exp(-.42f * std::max(0.f, drop));
        float lime = wear * smoothstep(.38f, .72f, gradient_noise({s * 2.7f, drop * .42f, phase.z + 9}));
        float splash = wear * smoothstep(.85f, .05f, foot + .5f * fbm(q * 2.3f, 3));
        Vec3 c = lerp(Vec3{.27f, .255f, .222f}, {.212f, .195f, .162f}, .7f * wear);
        c *= 1 + .24f * cloud + .16f * fine + .15f * board - .27f * seam - .36f * tie;
        c = lerp(c, {.07f, .066f, .053f}, saturate(.8f * streak));
        c = lerp(c, {.38f, .362f, .32f}, .4f * lime * (1 - streak));
        c = lerp(c, {.092f, .08f, .052f}, .62f * splash);
        return {c, -1, .3f * wear, .3f * splash * env.moisture};
    }
    std::vector<uint32_t> quarry(const char* name, int count, int level, float arris, MaterialId mat, PartId part) {
        std::vector<uint32_t> ids;
        for (int i = 0; i < count; ++i) {
            Mesh m = crag(seed.child(name, i), level, arris, mat, part);
            m.name = name;
            ids.push_back(stock(std::move(m)));
        }
        return ids;
    }
    // Stone of the given half-size resting at p, sunk by a fraction of its height.
    void stone(const std::vector<uint32_t>& set, Rng& rng, Vec3 p, float size, float sink, Vec3 tint, float damp = 0) {
        int pick = rng.range_int(0, int(set.size()) - 1);
        float yaw = rng.range(0, kTwoPi), pitch = rng.range(-.5f, .5f), roll = rng.range(-.5f, .5f);
        float b = size * rng.range(.66f, 1), h = size * rng.range(.5f, .86f);
        p.z += h * (.68f - sink);
        place(set[pick], Mat4::translation(p) * Mat4::rotation_z(yaw) * Mat4::rotation_x(pitch) * Mat4::rotation_y(roll) *
                             Mat4::scale({size, b, h}), tint, damp);
    }
    // Quarry run: mostly blue-grey, with buff weathered faces and a few dark pieces.
    static Vec3 mixed(Rng& rng) {
        float value = rng.range(.5f, 1.16f), hue = rng.uniform();
        Vec3 cast = hue < .55f ? Vec3{.95f, .99f, 1.04f} : hue < .88f ? Vec3{1.16f, 1.0f, .78f} : Vec3{.62f, .62f, .64f};
        return cast * value;
    }
    // Tufts share one origin at the root crown. Blades arch outward and cure from the tips.
    std::vector<uint32_t> tufts(const char* name, int count, int blades, float height, float spread, float cured,
                                PartId part) {
        std::vector<uint32_t> ids;
        for (int i = 0; i < count; ++i) {
            Seed root = seed.child(name, i);
            Prototype p;
            p.name = name;
            CurveSet live, dry;
            live.material = mat_id(B::LiveGrass);
            dry.material = mat_id(B::DryGrass);
            live.part = dry.part = part;
            for (int j = 0; j < blades; ++j) {
                Rng rng(root.child("blade", j));
                Vec2 d = rng.disk();
                float h = height * rng.range(.45f, 1.1f), width = rng.range(.0012f, .0027f);
                float az = rng.range(0, kTwoPi), reach = h * rng.range(.15f, .75f), tint = rng.range(-.8f, .8f);
                Vec3 base{d.x * spread, d.y * spread, -.02f};
                Vec3 lean = Vec3{std::cos(az), std::sin(az), 0} * reach + Vec3{d.x, d.y, 0} * (.4f * h);
                float sag = rng.range(0, .4f) * h;
                auto& set = rng.chance(cured) ? dry : live;
                set.add_strand({base, base + lean * .22f + Z * (.5f * h), base + lean * .62f + Z * (.88f * h - .3f * sag),
                                base + lean + Z * (h - sag)},
                               {width, width * .9f, width * .55f, .0002f}, tint);
            }
            if (!live.empty()) p.curves.push_back(std::move(live));
            if (!dry.empty()) p.curves.push_back(std::move(dry));
            ids.push_back(stock(std::move(p)));
        }
        return ids;
    }
    void sprout(const std::vector<uint32_t>& set, Rng& rng, Vec3 p, float size) {
        int pick = rng.range_int(0, int(set.size()) - 1);
        float yaw = rng.range(0, kTwoPi), tall = size * rng.range(.8f, 1.2f), shade = rng.range(.68f, 1.05f);
        size *= 1 - .5f * env.burn_severity;
        tall *= (1 - .5f * env.burn_severity) * (1 - .6f * env.snow_load);
        place(set[pick], Mat4::translation(p) * Mat4::rotation_z(yaw) * Mat4::scale({size, size, tall}), Vec3(shade));
    }
    // Evergreen scrub: ascending canes with folded leaves carried on the outer shoots.
    std::vector<uint32_t> scrub(const char* name, int count, int canes, float leaf, PartId part) {
        std::vector<uint32_t> ids;
        for (int i = 0; i < count; ++i) {
            Seed root = seed.child(name, i);
            Prototype p;
            p.name = name;
            Mesh leaves = blank("Leaves", mat_id(B::LiveGrass), part);
            leaves.double_sided = true;
            CurveSet wood;
            wood.type = CurveSet::CurveType::RoundBSpline;
            wood.material = mat_id(B::PonderosaBarkOuter);
            wood.part = part;
            for (int j = 0; j < canes; ++j) {
                Seed cane = root.child("cane", j);
                Rng rng(cane);
                Vec2 d = rng.disk();
                float rise = std::sqrt(std::max(.05f, 1.08f - dot(d, d))) * rng.range(.75f, 1.05f);
                Vec3 tip{d.x * .82f, d.y * .82f, rise}, base{d.x * .07f, d.y * .07f, -.1f};
                Vec3 knee = lerp(base, tip, .5f) + Vec3{d.x, d.y, -.35f} * .22f;
                wood.add_strand({base, knee, tip}, {.02f, .012f, .003f});
                for (int k = 0; k < 9; ++k) {
                    Rng twig(cane.child("shoot", k));
                    float t = twig.range(.4f, 1);
                    Vec3 a = lerp(lerp(base, knee, t), lerp(knee, tip, t), t), out_dir = twig.unit_sphere();
                    Vec3 b = a + (out_dir + normalize(tip) * .7f) * twig.range(.09f, .2f);
                    wood.add_strand({a, b}, {.0035f, .0014f});
                    for (int n = 0; n < 15; ++n) {
                        float f = twig.range(.25f, 1.05f), size = leaf * twig.range(.6f, 1.15f);
                        Vec3 at = lerp(a, b, f), dir = normalize(twig.unit_sphere() + normalize(b - a) * .8f);
                        Vec3 side = normalize(cross(dir, twig.unit_sphere() + Z * .8f)) * (size * .3f);
                        Vec3 lift = cross(side, dir) * .35f;
                        uint32_t v = leaves.positions.size();
                        leaves.positions.insert(leaves.positions.end(), {at, at + dir * (size * .5f) + side + lift,
                                                                         at + dir * size, at + dir * (size * .5f) - side + lift});
                        leaves.indices.insert(leaves.indices.end(), {v, v + 1, v + 2, v, v + 2, v + 3});
                        SurfaceAttrs s;
                        s.color_jitter = twig.range(-.9f, .9f);
                        s.sky_exposure = saturate(.35f + .6f * at.z);
                        leaves.attrs.insert(leaves.attrs.end(), 4, s);
                    }
                }
            }
            geom_ops::compute_normals(leaves);
            p.meshes.push_back(std::move(leaves));
            p.curves.push_back(std::move(wood));
            ids.push_back(stock(std::move(p)));
        }
        return ids;
    }
    void bush(const std::vector<uint32_t>& set, Rng& rng, Vec3 p, float size) {
        int pick = rng.range_int(0, int(set.size()) - 1);
        float yaw = rng.range(0, kTwoPi), tall = size * rng.range(.7f, 1.15f), v = rng.range(.42f, .78f);
        Vec3 hue = lerp(Vec3{.86f, .92f, .72f}, {1.2f, .98f, .8f}, rng.uniform()) * v;
        place(set[pick], Mat4::translation(p) * Mat4::rotation_z(yaw) * Mat4::scale({size, size, tall}), hue);
        out.instances[set[pick]].states.back().nir_scale = .85f;
    }
    void add(Mesh m) {
        if (!m.empty()) out.meshes.push_back(std::move(m));
    }
    void finish(double mass) {
        std::erase_if(out.instances, [](const InstanceGroup& g) { return g.transforms.empty(); });
        for (auto& m : out.meshes) {
            if (m.normals.size() != m.positions.size()) geom_ops::compute_normals(m);
            geom_ops::ensure_attrs(m);
        }
        AttrBakeOptions bake;
        bake.compute_height = false;
        // Tangents follow from the normals where they are absent, and nothing here samples a texture.
        auto pack = [](Mesh& m) {
            m.uvs = {};
            m.tangents = {};
            m.positions.shrink_to_fit();
            m.normals.shrink_to_fit();
            m.attrs.shrink_to_fit();
            m.indices.shrink_to_fit();
            m.vertex_albedo.shrink_to_fit();
            m.face_materials.shrink_to_fit();
            m.face_parts.shrink_to_fit();
        };
        for (auto& m : out.meshes) pack(m);
        for (auto& p : out.prototypes)
            for (auto& m : p.meshes) pack(m);
        geom_ops::populate_surface_attrs(out, bake);
        out.estimated_mass_kg = mass;
    }
};

// The chute falls toward +Y. Stationing runs from the crest at y0 to the end sill at y1.
struct Chute : Site {
    static constexpr float thick = .24f, wall = 1.08f, reach = 27;
    float length_m, width, drop, y0, y1, pitch;
    PartId head, floor_part, training, baffle, apron, flow_part, rock, earth, grass, brush, metal;
    MaterialId cement;
    struct Block {
        float x, y, w;
    };
    std::vector<Block> blocks;

    Chute(AssetGeometry& a, Seed s, const EnvState& e, const AssetParams& params) : Site(a, s, e) {
        length_m = clampf(params.get_float("length", 16), 8, 26);
        width = clampf(params.get_float("width", 3.2f), 2, 6);
        drop = length_m * clampf(params.get_float("slope", .33f), .2f, .5f);
        y0 = -.5f * length_m - 1.5f;
        y1 = y0 + length_m;
        pitch = std::atan2(drop, length_m);
        head = out.register_part("Entry headwall", "spillway.headwall");
        floor_part = out.register_part("Chute floor", "spillway.floor");
        training = out.register_part("Training walls", "spillway.training_wall");
        baffle = out.register_part("Baffle blocks", "spillway.baffle");
        apron = out.register_part("End sill and cutoff", "spillway.apron");
        flow_part = out.register_part("Sheet flow", "water.runoff");
        rock = out.register_part("Granite riprap", "terrain.rock");
        earth = out.register_part("Hillside", "terrain.soil");
        grass = out.register_part("Hillside grass", "vegetation.grass");
        brush = out.register_part("Hillside scrub", "vegetation.shrub");
        metal = out.register_part("Crest guardrail", "structure.railing");
        cement = mineral("spillway_concrete", B::WeatheredConcrete, D::LimeMortar, {.22f, .205f, .172f}, .25f, .17f, 48);
        int rows = int((length_m - 2.2f) / 1.42f);
        for (int r = 0; r < rows; ++r) {
            float y = y0 + 1.9f + 1.42f * r, w = width / 6.4f;
            // Alternate rows are offset by half a bay. Wall blocks are half width.
            for (int k = 0; k < 4; ++k) {
                float bay = width / 3, x = (k - 1.5f) * bay + (r % 2 ? .5f * bay : 0);
                if (r % 2 ? k == 3 : false) continue;
                x = clampf(x, -.5f * width + .5f * w + .02f, .5f * width - .5f * w - .02f);
                blocks.push_back({x, y, w});
            }
        }
    }
    // Finished floor level, continued upstream and downstream of the lined length.
    float bed(float y) const { return drop * (1 - saturate((y - y0) / length_m)); }
    float inner() const { return .5f * width; }
    float outer() const { return inner() + thick; }

    float natural(float x, float y) const {
        Vec3 q = phase + Vec3{x, y, 0};
        float run = y - y0;
        // Rounded brow above the crest and a concave toe.
        float slope = drop + .62f - drop / length_m * (run + std::sqrt(run * run + 9)) * .5f;
        float h = .5f * (slope + std::sqrt(slope * slope + 1.1f)) - .16f;
        h = std::min(h, drop + .95f + .03f * std::max(0.f, -run));
        float lump = smoothstep(outer() + .2f, outer() + 3.5f, std::abs(x));
        h += lump * (.55f * fbm(q * .16f, 3) + .2f * fbm(q * .6f, 3)) + .03f * gradient_noise(q * 2.4f);
        // Swale collecting toward the entry, and the scoured basin below the sill.
        float swale = smoothstep(2.9f, .9f, std::abs(x) + .3f * fbm(q * .5f, 3)) * smoothstep(y0 + 1.4f, y0 + .4f, y);
        h = lerpf(h, drop - .1f + .05f * std::max(0.f, y0 - y) + .06f * fbm(q * 1.2f, 3), swale);
        float bx = x / 3.9f, by = (y - y1 - 2.4f) / 3.4f, basin = smoothstep(1.25f, .35f, std::sqrt(bx * bx + by * by));
        float ditch = smoothstep(2.1f, .5f, std::abs(x - .5f * std::sin(.35f * (y - y1)))) * smoothstep(y1 + 2, y1 + 5, y);
        h -= .26f * ditch;
        h = lerpf(h, -.86f + .12f * fbm(q * 1.1f, 3), basin * smoothstep(y1 - 1.2f, y1 + .1f, y));
        return h;
    }
    float ground(float x, float y) const {
        float h = natural(x, y);
        if (y > y0 - .05f && y < y1 + .3f) {
            // Backfill is trimmed just below the coping, then rejoins the slope.
            float trim = bed(y) + wall - .3f, near = smoothstep(outer() + 1.9f, outer() + .1f, std::abs(x));
            near *= smoothstep(y1 + .3f, y1 - 1.2f, y);
            h = lerpf(h, trim, near);
        }
        float edge = smoothstep(17, 19, std::max(std::abs(x), std::abs(y) - 3)), below = grade(x, y);
        return lerpf(std::max(h, below + .025f), below - .1f, edge);
    }
    bool lined(float x, float y, float m = 0) const {
        return std::abs(x) < outer() + m && y > y0 - .3f - m && y < y1 + .16f + m;
    }

    void earthworks() {
        auto& h = out.terrain_hint;
        h.relief_amplitude = 0;
        h.slope_deg = 0;
        h.patch_radius = reach;
        h.ground_material = h.accent_material = mat_id(B::MossLichen);
        h.accent_radius = 3;
        h.preferred_camera_dist = 15;
        h.preferred_target_z = .45f * drop;
        // Stepped fills blend into one ramp below the modelled hillside.
        constexpr int lifts = 7;
        for (int i = 0; i < lifts; ++i) {
            float top = (drop + .35f) * (i + 1) / lifts - .3f, front = y1 - length_m * (i + 1.f) / lifts;
            cut(Kind::EmbankmentBerm, 0, .5f * (front - 17), 14 - .5f * i, .5f * (front + 17), top, length_m / lifts * 1.35f, B::MossLichen);
        }
        constexpr int steps = 16;
        for (int i = 0; i < steps; ++i) {
            float y = y0 + length_m * (i + .5f) / steps;
            cut(Kind::ChannelTrough, 0, y, outer() - .1f, .5f * length_m / steps + .03f, bed(y) - .75f, .3f, B::DampSoil);
        }
        cut(Kind::ChannelTrough, 0, y0 - 5, 1.1f, 4.6f, drop - .5f, 1.6f, B::DampSoil);
        cut(Kind::ChannelTrough, 0, y1 + 2.6f, 2.9f, 2.6f, -1.25f, 1.6f, B::DampSoil);

        Mesh m = blank("Hillside", mineral("hill_turf/ground", B::MossLichen, D::ForestDuff, {.085f, .08f, .045f}, .34f, .32f, 80), earth);
        sheet(m, 270, 310, [&](float u, float v) {
            auto spread = [](float t, float w) { t = 2 * t - 1; return w * t * (.5f + .5f * t * t); };
            float x = spread(u, 19), y = spread(v, 22);
            return Vec3{x, y, ground(x, y)};
        }, [&](Vec3 p) { return !lined(p.x, p.y, -.07f); });
        paint(m, [&](Vec3 p, Vec3 n) {
            Vec3 q = p + phase;
            float moist = std::max(smoothstep(2.6f, 1, std::abs(p.x)) * smoothstep(y0 + .5f, y0 - 2, p.y), smoothstep(.05f, -.4f, p.z));
            float bare = smoothstep(outer() + 1.1f, outer() + .1f, std::abs(p.x)) * smoothstep(y1 + 1, y1 - 1, p.y) * (p.y > y0 - 1);
            float cover = smoothstep(.1f, .62f, .56f + .95f * fbm(q * .55f, 4) - .35f * bare - .6f * (1 - n.z)) * (1 - .5f * moist);
            Vec3 soil = Vec3{.13f, .098f, .063f} * (1 + .35f * fbm(q * 4, 3)) * (1 - .45f * moist);
            Vec3 turf = lerp(Vec3{.075f, .082f, .036f}, {.17f, .138f, .066f}, saturate(.42f + .55f * dormancy() - .5f * moist));
            turf = lerp(turf, {.12f, .12f, .075f}, smoothstep(11, 18, std::max(std::abs(p.x), std::abs(p.y) - 3)));
            return Tone{lerp(soil, turf * (1 + .3f * fbm(q * 2.6f, 3)), cover), lerpf(.2f, .33f, cover), .2f * wear, .4f * moist};
        });
        add(std::move(m));
    }

    // Hydraulic staining: a scoured invert, algae at the walls and a tide line below normal depth.
    Tone wetted(Vec3 p, float s, float over) const {
        Vec3 q = p + phase;
        Tone t = cast(p, s, std::max(0.f, wall - over), over, 3.2f, 1.6f);
        float lane = fbm(Vec3{q.x * 2.6f, q.y * .28f, 1}, 4), wander = .45f * std::sin(p.y * .55f + phase.x);
        float stream = smoothstep(.95f, .35f, std::abs(p.x - wander) + .5f * lane) * smoothstep(.3f, .0f, over);
        float green = smoothstep(.34f, .04f, over + .3f * lane) * smoothstep(-.2f, .35f, fbm(q * 1.5f + Vec3(5), 3) + .4f * smoothstep(.6f * inner(), inner(), std::abs(p.x)));
        float black = smoothstep(.62f, .12f, over + .22f * lane);
        t.rgb = lerp(t.rgb, {.095f, .088f, .068f}, .72f * black * (.4f + .6f * wear));
        t.rgb = lerp(t.rgb, {.058f, .068f, .031f}, .7f * green * (.3f + .7f * wear));
        t.rgb = lerp(t.rgb, {.045f, .041f, .032f}, .75f * stream);
        t.damp = saturate(t.damp + .8f * stream + .25f * green);
        return t;
    }

    void lining() {
        Mesh m = blank("Chute floor", cement, floor_part);
        sheet(m, int(width / .042f), int(length_m / .055f), [&](float u, float v) {
            float x = (2 * u - 1) * inner(), y = lerpf(y0 - .1f, y1, v);
            Vec3 q = phase + Vec3{x, y, 0};
            float joint = 1 - smoothstep(.006f, .03f, std::abs(std::remainder(y - y0, 3.2f)));
            float scour = wear * smoothstep(.12f, .5f, fbm(q * 2.3f, 4)) * smoothstep(1.3f, .3f, std::abs(x));
            return Vec3{x, y, bed(y) - .012f * joint - .012f * scour + .003f * gradient_noise(q * 14)};
        });
        paint(m, [&](Vec3 p, Vec3) {
            Tone t = wetted(p, p.y - y0 + 40, 0);
            float joint = 1 - smoothstep(.008f, .035f, std::abs(std::remainder(p.y - y0, 3.2f)));
            t.rgb *= 1 - .5f * joint;
            float pit = smoothstep(.3f, .55f, value_noise((p + phase) * 34));
            t.rgb = lerp(t.rgb, {.2f, .185f, .155f}, .3f * pit * wear);
            return t;
        });
        add(std::move(m));

        Mesh w = blank("Training walls", cement, training);
        for (float s : sides) {
            // Section across the wall: tapered cantilever stem, chamfered coping lip and drip groove.
            std::vector<Vec2> q{{0, -.75f}, {thick + .1f, -.75f}, {thick, wall - .15f}, {thick + .06f, wall - .13f}, {thick + .06f, wall - .015f},
                                {thick + .045f, wall}, {-.045f, wall}, {-.06f, wall - .015f}, {-.06f, wall - .12f}, {-.03f, wall - .13f}, {-.03f, wall - .145f}, {0, wall - .15f}};
            if (s < 0) std::reverse(q.begin(), q.end());
            int pours = int(std::ceil(length_m / 3.2f));
            for (int k = 0; k < pours; ++k) {
                float a = y0 + 3.2f * k + .006f, b = std::min(y1, y0 + 3.2f * (k + 1)) - .006f;
                if (k == 0) a = y0 - .1f;
                Rng rng(seed.child("pour", k * 2 + (s > 0)));
                float lean = rng.range(-.006f, .008f) * wear;
                std::vector<Station> path;
                for (float y : {a, b}) path.push_back({{s * (inner() + lean), y, bed(y)}, {s, 0, 0}, Z});
                loft(w, q, path);
            }
        }
        // loft() expects travel away from the viewer, and these sections run toward +Y.
        for (size_t f = 0; f < w.indices.size(); f += 3) std::swap(w.indices[f + 1], w.indices[f + 2]);
        refine(w, .085f);
        weatherbeat(w, .012f);
        paint(w, [&](Vec3 p, Vec3 n) {
            float over = p.z - bed(p.y), s = p.y - y0 + 40;
            if (std::abs(p.x) < inner() + .02f) return wetted(p, s, over);
            Tone t = cast(p, s, std::max(0.f, wall - over), over - .6f, 3.2f, 1.6f);
            if (n.z > .7f) {
                float grime = smoothstep(-.15f, .4f, fbm((p + phase) * 1.9f, 4));
                t.rgb = lerp(t.rgb, {.105f, .1f, .078f}, .6f * wear * grime);
            }
            return t;
        });
        add(std::move(w));
    }
    // Spalled arrises and a slightly uneven formed face.
    void weatherbeat(Mesh& m, float depth) {
        geom_ops::compute_normals(m);
        for (size_t i = 0; i < m.positions.size(); ++i) {
            Vec3 q = m.positions[i] + phase;
            float bite = smoothstep(.34f, .6f, gradient_noise(q * 3.7f) + .4f * gradient_noise(q * 13));
            m.positions[i] -= m.normals[i] * (depth * wear * bite + .004f * fbm(q * 2.2f, 3));
        }
        geom_ops::compute_normals(m);
    }

    void energy_blocks() {
        Mesh m = blank("Baffle blocks", cement, baffle);
        for (size_t i = 0; i < blocks.size(); ++i) {
            Block b = blocks[i];
            Rng rng(seed.child("block", i));
            float h = .46f, half = .5f * b.w, slope = drop / length_m, skew = rng.range(-.012f, .012f);
            // Square upstream face, narrow crest and a long downstream ramp, all cast normal to the floor.
            std::vector<Vec2> q{{-.2f, -.06f}, {.42f, -.06f}, {.11f, h - .02f}, {.09f, h}, {-.18f, h}, {-.2f, h - .02f}};
            Vec3 down = normalize(Vec3{0, 1, -slope}), up = normalize(Vec3{0, slope, 1}), at{b.x, b.y, bed(b.y)};
            down = normalize(down + Vec3{skew, 0, 0});
            float c = .02f;
            std::vector<Station> path;
            for (float t : {-1.f, 1.f}) path.push_back({at + Vec3{t * (half - c), 0, 0}, down, up});
            // Chamfered cheeks: shrink the end sections instead of adding separate bevel strips.
            Station first = path.front(), last = path.back();
            first.origin = first.origin - Vec3{c, 0, 0};
            last.origin = last.origin + Vec3{c, 0, 0};
            for (Station* e : {&first, &last}) {
                e->origin = e->origin + down * .004f - up * .001f;
                e->right = e->right * .93f;
                e->up = e->up * .955f;
            }
            path.insert(path.begin(), first);
            path.push_back(last);
            loft(m, q, path);
        }
        for (size_t f = 0; f < m.indices.size(); f += 3) std::swap(m.indices[f + 1], m.indices[f + 2]);
        orient(m);
        refine(m, .06f);
        weatherbeat(m, .02f);
        paint(m, [&](Vec3 p, Vec3 n) {
            float over = p.z - bed(p.y);
            Tone t = wetted(p, p.x * 3 + 60, over * .8f);
            // Upstream faces and crests are abraded to clean aggregate.
            float hit = smoothstep(.2f, .8f, -n.y) + .7f * smoothstep(.75f, .95f, n.z);
            t.rgb = lerp(t.rgb, Vec3{.225f, .208f, .172f} * (1 + .3f * fbm((p + phase) * 9, 3)), .5f * saturate(hit) * wear);
            float beard = smoothstep(.22f, .02f, over + .1f * fbm((p + phase) * 6, 3));
            t.rgb = lerp(t.rgb, {.04f, .048f, .022f}, .75f * beard);
            return t;
        });
        add(std::move(m));
    }
    // Make closed solids face outward regardless of the section handedness used to build them.
    static void orient(Mesh& m) {
        double volume = 0;
        for (size_t f = 0; f < m.indices.size(); f += 3) {
            Vec3 a = m.positions[m.indices[f]], b = m.positions[m.indices[f + 1]], c = m.positions[m.indices[f + 2]];
            volume += dot(a, cross(b, c));
        }
        if (volume < 0)
            for (size_t f = 0; f < m.indices.size(); f += 3) std::swap(m.indices[f + 1], m.indices[f + 2]);
        m.normals.clear();
    }

    void headworks() {
        Mesh m = blank("Entry headwall", cement, head);
        float y = y0 - .22f, top = drop + wall + .28f, wing = 2.2f;
        for (float s : sides) {
            // Return walls close the fill, stepping down away from the notch.
            float a = inner() - .02f, b = outer() + wing;
            box(m, {s * .5f * (a + b), y, .5f * (top + drop - 1.1f)}, {b - a, .3f, top - drop + 1.1f}, .02f, cement, head);
            box(m, {s * .5f * (a + b - .03f), y, top + .06f}, {b - a + .1f, .42f, .13f}, .018f, cement, head);
            // Splayed approach walls guide the swale into the notch.
            Vec3 near{s * (inner() + .12f), y - .12f, 0}, far = near + Vec3{s * 1.25f, -1.9f, 0};
            Vec3 along = normalize(far - near), side = cross(Z, along);
            std::vector<Vec2> q{{-.12f, drop - .9f}, {.12f, drop - .9f}, {.12f, top - .02f}, {.1f, top}, {-.1f, top}, {-.12f, top - .02f}};
            Mesh splay;
            auto low = q;
            loft(splay, q, {{near, side, Z}, {far, side, Z}});
            // Rake the top down to the swale bank.
            for (Vec3& p : splay.positions) {
                float t = saturate(dot(p - near, along) / length(far - near));
                if (p.z > drop) p.z -= .78f * t;
            }
            splay.default_material = cement;
            splay.default_part = head;
            orient(splay);
            geom_ops::append_mesh(m, splay);
        }
        // Broad entry sill, rounded over the control section.
        box(m, {0, y - .1f, drop - .27f}, {width + .1f, 1.0f, .56f}, .03f, cement, head);
        // End sill, cutoff and short flared returns at the basin.
        box(m, {0, y1 + .08f, -.52f}, {2 * outer() + .3f, .3f, 1.12f}, .025f, cement, apron);
        for (float s : sides) {
            Vec3 c{s * (outer() + .5f), y1 + .42f, -.12f};
            Mat4 turn = Mat4::translation(c) * Mat4::rotation_z(s * .72f);
            box(m, {0, 0, 0}, {1.5f, .24f, 1.6f}, .02f, cement, apron, turn);
        }
        refine(m, .09f);
        weatherbeat(m, .013f);
        paint(m, [&](Vec3 p, Vec3 n) {
            bool upper = p.y < y0 + 1;
            float foot = upper ? p.z - drop : p.z + .2f, fall = upper ? top + .1f - p.z : .7f - p.z;
            Tone t = cast(p, (std::abs(n.x) > .7f ? p.y : p.x) + 50, std::max(0.f, fall), foot, 1.9f, 1.3f);
            float slime = smoothstep(.2f, .0f, foot + .15f * fbm((p + phase) * 3, 3)) * (std::abs(p.x) < inner() + .05f || !upper);
            t.rgb = lerp(t.rgb, {.05f, .052f, .032f}, .75f * slime);
            t.damp += .5f * slime;
            return t;
        });
        add(std::move(m));

        // Two-rail pipe guard on the headwall crossing.
        MaterialId zinc = coating("rail_galvanizing", {.36f, .37f, .37f}, .28f, .45f, .65f);
        Mesh r = blank("Crest guardrail", zinc, metal);
        float deck = top + .125f, end = outer() + wing - .15f;
        for (float h : {.55f, 1.05f}) rod(r, {-end, y, deck + h}, {end, y, deck + h}, .0215f, 14, zinc, metal);
        int n = int(std::ceil(2 * end / 1.7f));
        for (int i = 0; i <= n; ++i) {
            float x = lerpf(-end, end, float(i) / n);
            bool over_notch = std::abs(x) < inner();
            rod(r, {x, y, over_notch ? deck + .55f : deck - .01f}, {x, y, deck + 1.05f}, .0215f, 14, zinc, metal);
            if (!over_notch) box(r, {x, y, deck + .005f}, {.13f, .13f, .012f}, .002f, zinc, metal);
        }
        add(std::move(r));
    }

    void water() {
        // A thin seasonal flow follows the scoured lane, piles against blocks and breaks below them.
        Mesh m = blank("Sheet flow", mat_id(B::ShallowWater), flow_part);
        float depth = .012f + .05f * env.moisture;
        sheet(m, 90, 460, [&](float u, float v) {
            float x = (2 * u - 1) * (inner() - .01f), y = lerpf(y0 - .7f, y1 + .22f, v);
            Vec3 q = phase + Vec3{x, y, 0};
            float wander = .45f * std::sin(y * .55f + phase.x), d = std::abs(x - wander) / .95f;
            float h = depth * (1 - d * d) - .004f + .01f * fbm(Vec3{q.x * 5, q.y * 1.6f, 0}, 3);
            for (const Block& b : blocks) {
                float ax = std::abs(x - b.x) / (.5f * b.w + .1f), up = b.y - .2f - y, below = y - b.y - .35f;
                if (ax < 1.5f && up > -.05f && up < .5f) h += .05f * env.moisture * smoothstep(.5f, 0, up) * smoothstep(1.5f, .8f, ax);
                if (ax < 1 && below > -.5f && below < .7f) h -= .03f * smoothstep(1, .5f, ax) * smoothstep(.7f, 0, below);
            }
            h += .006f * gradient_noise({q.x * 9, q.y * 14, 0});
            return Vec3{x, y, bed(y) + h};
        });
        add(std::move(m));
        Mesh pool = blank("Basin pool", mat_id(B::ShallowWater), flow_part);
        sheet(pool, 110, 110, [&](float u, float v) {
            float x = (2 * u - 1) * 4.4f, y = lerpf(y1 + .2f, y1 + 7.6f, v);
            Vec3 q = phase + Vec3{x, y, 0};
            float rough = smoothstep(4, .5f, y - y1);
            return Vec3{x, y, -.47f - .006f * (y - y1) + (.003f + .011f * rough) * (gradient_noise(q * 5) + .5f * gradient_noise(q * 12))};
        });
        add(std::move(pool));
        // Aerated water clings to the downstream side of the blocks and boils at the end sill.
        MaterialId white = mineral("aerated_water", B::LimeMortar, D::SnowSparkle, {.52f, .54f, .54f}, .3f, .2f, 60);
        Mesh blob = crag(seed.child("foam"), 2, 3, white, flow_part);
        blob.name = "Foam";
        uint32_t foam = stock(std::move(blob));
        int count = int(9000 * env.moisture + 600);
        for (int i = 0; i < count; ++i) {
            Rng rng(seed.child("bubble", i));
            const Block& b = blocks[rng.range_int(0, int(blocks.size()) - 1)];
            float wander = .45f * std::sin(b.y * .55f + phase.x), side = rng.range(-1, 1), t = rng.uniform();
            float x = b.x + side * (.5f * b.w + .09f), y = b.y - .28f + .95f * t;
            if (std::abs(x - wander) > 1 || std::abs(x) > inner() - .02f) continue;
            if (std::abs(x - b.x) < .5f * b.w && y > b.y - .22f && y < b.y + .42f) continue;
            float size = rng.range(.01f, .042f) * (1.2f - t);
            if (i % 5 == 0) x = wander + rng.range(-.8f, .8f), y = y1 + rng.range(.24f, .8f);
            float z = y > y1 ? -.47f : bed(y) + depth * .6f;
            float yaw = rng.range(0, kTwoPi), stretch = rng.range(1.2f, 2.6f);
            place(foam, Mat4::translation({x, y, z}) * Mat4::rotation_x(y > y1 ? 0 : -pitch) * Mat4::rotation_z(.3f * (yaw - kPi)) *
                  Mat4::scale({size, size * stretch, size * .45f}), Vec3(rng.range(.7f, 1)));
        }
    }

    void riprap() {
        MaterialId granite = mineral("riprap_granite", B::SierraGranite, D::GraniteMineral, {.23f, .22f, .2f}, .26f, .24f, 75);
        auto blocks_set = quarry("Riprap", 14, 4, 28, granite, rock);
        auto chips = quarry("Spalls", 8, 2, 20, granite, rock);
        auto wet = [&](Vec3 p) { return saturate((-.3f - p.z) * 4); };
        for (int i = 0; i < 1500; ++i) {
            Rng rng(seed.child("armour", i));
            Vec2 d = rng.disk();
            float x = d.x * 5.4f, y = y1 + 3.f + d.y * 5, r = length(d);
            if (r > .74f + .42f * fbm(phase + Vec3{x, y, 7} * .45f, 3) + .2f * rng.uniform()) continue;
            if (y < y1 + .42f && std::abs(x) < outer() + 1.25f) continue;
            float size = rng.range(.13f, .4f) * (1.1f - .35f * r), z = ground(x, y);
            if (std::abs(x) < 1.1f && y > y1 + 4.4f && rng.chance(.75f)) continue;
            Vec3 p{x, y, z};
            stone(blocks_set, rng, p, size, .28f, mixed(rng) * lerpf(1, .62f, wet(p)), .5f * wet(p));
        }
        // A keyed strip follows the backfill beside both training walls.
        for (int i = 0; i < 900; ++i) {
            Rng rng(seed.child("strip", i));
            float s = rng.chance(.5f) ? 1.f : -1.f, y = rng.range(y0, y1 + .3f);
            float x = s * (outer() + .1f + .42f * rng.uniform()), size = .035f + .1f * std::pow(rng.uniform(), 2.f);
            stone(size > .07f ? blocks_set : chips, rng, {x, y, ground(x, y)}, size, .3f, mixed(rng));
        }
        for (int i = 0; i < 5200; ++i) {
            Rng rng(seed.child("spall", i));
            float x = rng.range(-5, 5), y = rng.range(y1 + .3f, y1 + 10), size = .015f + .06f * std::pow(rng.uniform(), 3.f);
            if (i % 5 == 0) x = rng.range(-1.8f, 1.8f), y = y0 - rng.range(.9f, 8);
            else if (std::abs(x) > 4.6f - .35f * (y - y1) + fbm(phase + Vec3{y, x, 0}, 3)) continue;
            Vec3 p{x, y, ground(x, y)};
            stone(chips, rng, p, size, .35f, mixed(rng) * lerpf(1, .62f, wet(p)), .5f * wet(p));
        }
        // Bedload stranded behind the blocks.
        for (int i = 0; i < 420; ++i) {
            Rng rng(seed.child("stranded", i));
            const Block& b = blocks[rng.range_int(0, int(blocks.size()) - 1)];
            float x = b.x + rng.range(-.5f, .5f) * b.w, y = b.y - .22f - .22f * std::pow(rng.uniform(), 2.f), size = rng.range(.008f, .045f);
            stone(chips, rng, {x, y, bed(y)}, size, .15f, mixed(rng) * .7f, .4f);
        }
    }

    void planting() {
        float cured = saturate(.42f + .5f * dormancy() + .2f * (.4f - env.moisture));
        auto bunch = tufts("Bunchgrass", 7, 120, .26f, .2f, cured, grass);
        auto reed = tufts("Wet sedge", 5, 90, .6f, .08f, saturate(cured - .3f), grass);
        for (int i = 0; i < 30000; ++i) {
            Rng rng(seed.child("sward", i));
            float x = rng.range(-20, 20), y = rng.range(-23, 23);
            if (lined(x, y, .22f)) continue;
            if (y < y0 + .1f && y > y0 - 2.4f && std::abs(x) < outer() + 2.4f - (y0 - y > .4f ? .9f : 0)) continue;
            float bx = x / 4.4f, by = (y - y1 - 2.7f) / 4, basin = std::sqrt(bx * bx + by * by);
            if (basin < .92f) continue;
            float z = ground(x, y), patch = fbm(phase + Vec3{x, y, 0} * .62f, 3);
            if (z < -.42f) continue;
            float fade = smoothstep(20, 7, std::abs(x)) * smoothstep(23, 10, std::abs(y));
            bool boggy = z < .05f && std::abs(x) < 3 && y > y1;
            if (boggy && rng.chance(.5f)) {
                sprout(reed, rng, {x, y, z}, rng.range(.5f, 1.1f));
                continue;
            }
            if (!rng.chance((.62f + 1.2f * patch) * fade * (1 - .85f * env.burn_severity))) continue;
            sprout(bunch, rng, {x, y, z}, rng.range(.5f, 1.15f));
        }
        auto chaparral = scrub("Chaparral", 4, 34, .05f, brush);
        for (int i = 0; i < 95; ++i) {
            Rng rng(seed.child("shrub", i));
            float s = rng.chance(.5f) ? 1.f : -1.f, x = s * (outer() + 1.1f + 13 * std::pow(rng.uniform(), 1.3f)), y = rng.range(-19, 15);
            float size = rng.range(.45f, 1.5f) * smoothstep(outer() + .4f, outer() + 2.6f, std::abs(x));
            float patch = fbm(phase + Vec3{x, y, 5} * .3f, 3);
            if (size < .25f || patch < -.12f || rng.chance(.6f * env.burn_severity)) continue;
            if (y > y1 - 1 && std::abs(x) < 5.4f) continue;
            bush(chaparral, rng, {x, y, ground(x, y) - .06f}, size);
        }
    }
};

bool generate(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out = AssetGeometry{};
    out.asset_name = "concrete_spillway_chute";
    out.category = "structure.infrastructure";
    Chute c(out, seed, env, params);
    c.earthworks();
    c.lining();
    c.energy_blocks();
    c.headworks();
    c.water();
    c.riprap();
    c.planting();
    float section = c.width * .3f + 2 * Chute::thick * 1.8f;
    c.finish(2400. * (section * c.length_m + 9.5));
    out.bounds.expand(Vec3{-c.outer() - 1.6f, c.y0 - 1.2f, -.4f});
    out.bounds.expand(Vec3{c.outer() + 1.6f, c.y1 + 4.2f, c.drop + 2});
    out.terrain_hint.relief_amplitude = .05f;
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("concrete_spillway_chute", "structure.infrastructure",
                    "Baffled concrete hillside chute with cantilever training walls and a riprap basin", generate)
