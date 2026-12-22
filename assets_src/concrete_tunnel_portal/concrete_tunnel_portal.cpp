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
    // Aged dense-graded asphalt. Lane is the distance from the nearest lane centre.
    Tone asphalt(Vec3 p, float lane) const {
        Vec3 q = p + phase;
        float cloud = fbm(q * .35f, 4), grain = fbm(q * 6, 3);
        float track = std::exp(-std::pow((std::abs(lane) - .86f) / .3f, 2.f)), oil = std::exp(-std::pow(lane / .34f, 2.f));
        Vec3 c = lerp(Vec3{.05f, .049f, .048f}, {.088f, .084f, .077f}, wear);
        c *= 1 + .26f * cloud + .2f * grain + .1f * track - .2f * oil * wear;
        return {c, 1.15f * luminance(c) + .015f, .2f * wear};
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
    // Five by seven sign lettering, rows top to bottom. Horizontal runs become single bars.
    static std::array<uint8_t, 7> glyph(char c) {
        switch (c) {
        case '1': return {4, 12, 4, 4, 4, 4, 14};
        case '4': return {2, 6, 10, 18, 31, 2, 2};
        case '5': return {31, 16, 30, 1, 1, 17, 14};
        case '6': return {14, 16, 16, 30, 17, 17, 14};
        case 'A': return {14, 17, 17, 31, 17, 17, 17};
        case 'C': return {14, 17, 16, 16, 16, 17, 14};
        case 'E': return {31, 16, 16, 30, 16, 16, 31};
        case 'F': return {31, 16, 16, 30, 16, 16, 16};
        case 'I': return {14, 4, 4, 4, 4, 4, 14};
        case 'L': return {16, 16, 16, 16, 16, 16, 31};
        case 'M': return {17, 27, 21, 21, 17, 17, 17};
        case 'N': return {17, 25, 21, 19, 17, 17, 17};
        case 'R': return {30, 17, 17, 30, 20, 18, 17};
        case 'T': return {31, 4, 4, 4, 4, 4, 4};
        default: return {};
        }
    }
    // Baseline frame: +X along the text, +Y up, +Z out of the plate. Height is the cap height.
    void letter(Mesh& m, std::string_view text, float height, float relief, MaterialId mat, PartId part, const Mat4& frame) {
        float dot = height / 7, width = (6 * float(text.size()) - 1) * dot;
        for (size_t i = 0; i < text.size(); ++i) {
            auto rows = glyph(text[i]);
            for (int r = 0; r < 7; ++r)
                for (int c = 0; c < 5; ++c) {
                    int n = 0;
                    while (c + n < 5 && (rows[r] >> (4 - c - n) & 1)) ++n;
                    if (!n) continue;
                    float x = (6 * float(i) + c + n * .5f) * dot - width * .5f, y = (6.5f - r) * dot;
                    box(m, {x, y, 0}, {n * dot + dot * .04f, dot * 1.04f, relief}, 0, mat, part, frame);
                    c += n;
                }
        }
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
        geom_ops::populate_surface_attrs(out, bake);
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
        out.estimated_mass_kg = mass;
    }
};

// The headwall face lies on y = 0 and looks toward +Y. The bore runs into the hill along -Y
// and bends toward -X, so daylight dies out on the lining before the far end is visible.
struct Portal : Site {
    static constexpr float axis_z = 1.85f, thick = 1.1f, reach = 60, bend = 62, depth = 34;
    static constexpr float shoulder_z = 8.5f, crown_z = 10.6f, gable = 6.9f, side_x = 9.4f;
    float lane, radius, carriage;
    PartId wall, lining, tiles, road, marking, barrier, hill, rock, grass, brush, fixture, sign;
    MaterialId cement, steel;

    Portal(AssetGeometry& a, Seed s, const EnvState& e, const AssetParams& params) : Site(a, s, e) {
        lane = clampf(params.get_float("lane_width", 3.6f), 3, 3.75f);
        carriage = lane + .55f;
        radius = 5.5f;
        wall = out.register_part("Portal headwall and wingwalls", "tunnel.portal");
        lining = out.register_part("Segmental lining", "tunnel.lining");
        tiles = out.register_part("Wall tiles", "tunnel.wall_tile");
        road = out.register_part("Asphalt pavement", "road.asphalt");
        // Pavement shading reserves the fifth part for tile roads.
        out.register_part("Subgrade", "terrain.soil");
        marking = out.register_part("Lane markings", "road.marking");
        barrier = out.register_part("Concrete barriers", "road.barrier");
        hill = out.register_part("Mountainside", "terrain.soil");
        rock = out.register_part("Rock outcrops", "terrain.rock");
        grass = out.register_part("Bunchgrass", "vegetation.grass");
        brush = out.register_part("Mountain scrub", "vegetation.shrub");
        fixture = out.register_part("Jet fans and lighting", "tunnel.equipment");
        sign = out.register_part("Signals and clearance sign", "road.sign");
        cement = mineral("portal_concrete", B::WeatheredConcrete, D::LimeMortar, {.23f, .215f, .182f}, .255f, .17f, 44);
        steel = coating("galvanized_equipment", {.33f, .34f, .345f}, .27f, .45f, .6f);
    }

    // Centreline at chainage s, positive toward the approach.
    static Vec3 centre(float s) { return s > 0 ? Vec3{0, s, 0} : Vec3{-s * s / (2 * bend), s, 0}; }
    static Vec3 across(float s) { return s > 0 ? Vec3{1, 0, 0} : normalize(Vec3{1, s / bend, 0}); }
    float crown(float d) const { return .055f + .02f * (carriage - std::abs(d)); }

    // Wingwall plan line from the headwall corner, t in 0..1.
    static Vec3 wing(float s, float t) { return {s * (side_x - .25f + 6.4f * t), -.35f + 8.6f * t, 0}; }
    static float wing_top(float t) { return lerpf(shoulder_z - .15f, 1.25f, std::pow(t, .92f)); }
    // Signed distance behind the wall line, positive on the retained side.
    float behind(float x, float y) const {
        float s = x < 0 ? -1.f : 1.f;
        if (std::abs(x) < side_x) return -y - .5f * thick;
        Vec3 d = wing(s, 1) - wing(s, 0), n = normalize(Vec3{s * d.y, -std::abs(d.x), 0});
        return dot(Vec3{x, y, 0} - wing(s, 0), n);
    }

    float mountain(float x, float y) const {
        Vec3 q = phase + Vec3{x, y, 0};
        float warp = 2.2f * fbm(q * .09f, 3), e = std::hypot((x + warp) / 40, (y + 17 + warp) / 30);
        float h = 22.5f * (1 - smoothstep(.02f, 1.04f, e));
        float strong = smoothstep(0, 5, h);
        h += strong * (1.9f * fbm(q * .12f, 4) + .5f * fbm(q * .5f, 3));
        // Dipping strata weather into benches with short risers between them.
        float dip = h + .22f * x - .12f * y + .9f * fbm(q * .16f + Vec3(7), 3), bed = 1.75f;
        float t = dip / bed, step = std::floor(t) + smoothstep(.62f, .97f, t - std::floor(t));
        float exposed = smoothstep(-.12f, .3f, fbm(q * .1f + Vec3(3), 3) + .25f * smoothstep(9, 2, std::abs(y + 4)));
        h += strong * exposed * .85f * (step - t) * bed * smoothstep(1, 5, behind(x, y));
        return h + .06f * fbm(q * 2.1f, 3);
    }
    float ground(float x, float y) const {
        float b = behind(x, y), h = mountain(x, y);
        Vec3 q = phase + Vec3{x, y, 0};
        float s = saturate((std::abs(x) - side_x + .25f) / 6.4f);
        float limit = std::abs(x) < side_x ? std::min(crown_z, crown_z - (std::abs(x) - gable) * (crown_z - shoulder_z) / (side_x - gable)) - .75f
                                           : wing_top(s) - .32f;
        // A debris bench sits behind the coping before the cut slope climbs away.
        h = std::min(h, limit + .12f * fbm(q * 1.3f, 3) + std::max(0.f, b - 1.3f) * (1.f + .32f * fbm(q * .2f, 2)));
        if (std::abs(x) > side_x + 6.2f || y > 8.4f) {
            float out_t = std::max(std::abs(x) - side_x - 6.2f, y - 8.4f);
            h = std::min(h, 1 + .8f * std::max(out_t, b));
        }
        if (b < 0) h = -.02f + .03f * fbm(q * 1.1f, 3) + .05f * smoothstep(5.5f, 9, std::abs(x));
        float base = grade(x, y), edge = smoothstep(41, 45, std::max(std::abs(x), std::abs(y + 2)));
        return lerpf(std::max(h, b < 0 ? h : base + .04f), base - .12f, edge);
    }

    void earthworks() {
        auto& h = out.terrain_hint;
        h.relief_amplitude = 0;
        h.slope_deg = 0;
        h.patch_radius = reach;
        h.ground_material = mat_id(B::SierraSoil);
        h.accent_material = mat_id(B::GravelRoad);
        h.accent_radius = 5;
        h.grass_density = .6f;
        h.preferred_camera_dist = 30;
        h.preferred_target_z = 5;
        cut(Kind::EmbankmentBerm, 0, -15.5f, 15, 6, 6.4f, 9, B::SierraSoil);
        cut(Kind::EmbankmentBerm, 0, -15.5f, 9, 4, 9.5f, 7, B::SierraSoil);
        for (int i = 0; i < 6; ++i) {
            float s = -depth * (i + .5f) / 6;
            CutoutVolume bore;
            bore.kind = Kind::TunnelHole;
            bore.center = centre(s) + Z * axis_z;
            Vec3 right = across(s);
            bore.axis_x = cross(Z, right);
            bore.axis_y = -right;
            bore.radius = radius + .25f;
            bore.half_extents = {.5f * depth / 6 + .5f, bore.radius, bore.radius};
            out.cutouts.push_back(bore);
        }

        MaterialId slope = mineral("mountain_soil/ground", B::SierraSoil, D::SoilGravel, {.12f, .098f, .068f}, .19f, .36f, 34);
        MaterialId ledge = mineral("exposed_ledge/ground", B::SierraGranite, D::LimeMortar, {.2f, .188f, .165f}, .24f, .3f, 26);
        Mesh m = blank("Mountainside", slope, hill);
        sheet(m, 356, 356, [&](float u, float v) {
            auto spread = [](float t) { t = 2 * t - 1; return 46 * t * (.42f + .58f * t * t); };
            float x = spread(u), y = spread(v) - 2;
            return Vec3{x, y, ground(x, y)};
        }, [&](Vec3 p) {
            float b = behind(p.x, p.y);
            bool roadway = std::abs(p.x) < carriage - .3f && p.y > -.4f;
            return !roadway && !(b < .12f && b > -.4f && p.y < 8.6f) && !(b >= -.4f && b < 0);
        });
        auto rocky = [&](Vec3 p, Vec3 n) {
            Vec3 q = p + phase;
            return smoothstep(.93f, .76f, n.z + .12f * fbm(q * .8f, 3)) * smoothstep(.8f, 2, p.z);
        };
        paint(m, [&](Vec3 p, Vec3 n) {
            Vec3 q = p + phase;
            float stone_face = rocky(p, n), low = smoothstep(.5f, .1f, p.z);
            Vec3 soil = Vec3{.108f, .08f, .051f} * (1 + .4f * fbm(q * 1.7f, 4));
            float thatch = smoothstep(.0f, .5f, fbm(q * .7f, 4) + .15f);
            soil = lerp(soil, lerp(Vec3{.105f, .1f, .048f}, {.16f, .13f, .062f}, .4f + .6f * dormancy()), .55f * thatch * (1 - low));
            soil = lerp(soil, Vec3{.165f, .15f, .125f} * (1 + .3f * fbm(q * 3, 3)), low);
            soil = lerp(soil, {.15f, .13f, .105f}, smoothstep(24, 42, length(Vec2{p.x, p.y + 2})));
            // Bedding colour follows the dip of the strata.
            float band = fbm(Vec3{(p.z + .22f * p.x - .12f * p.y) * 1.6f, 3, phase.x}, 3);
            Vec3 strata = lerp(Vec3{.17f, .16f, .14f}, {.165f, .125f, .083f}, smoothstep(-.1f, .4f, band)) * (1 + .3f * fbm(q * 1.3f, 4));
            float seep = smoothstep(.2f, .5f, fbm(q * Vec3{.9f, .9f, .12f}, 3));
            strata = lerp(strata, {.075f, .07f, .06f}, .5f * wear * seep);
            return Tone{lerp(soil, strata, stone_face), lerpf(.2f + .07f * thatch, .24f, stone_face), .25f * wear};
        });
        for (size_t f = 0; f < m.indices.size(); f += 3) {
            uint32_t i = m.indices[f];
            m.face_materials.push_back(rocky(m.positions[i], m.normals[i]) > .5f ? ledge : slope);
        }
        add(std::move(m));
    }

    float edge_height(float x) const {
        x = std::abs(x);
        return x < gable ? crown_z : lerpf(crown_z, shoulder_z, (x - gable) / (side_x - gable));
    }
    static void outward(Mesh& m) {
        double volume = 0;
        for (size_t f = 0; f < m.indices.size(); f += 3)
            volume += dot(m.positions[m.indices[f]], cross(m.positions[m.indices[f + 1]], m.positions[m.indices[f + 2]]));
        if (volume < 0)
            for (size_t f = 0; f < m.indices.size(); f += 3) std::swap(m.indices[f + 1], m.indices[f + 2]);
        m.normals.clear();
    }
    void weatherbeat(Mesh& m, float bite_depth) {
        geom_ops::compute_normals(m);
        for (size_t i = 0; i < m.positions.size(); ++i) {
            Vec3 q = m.positions[i] + phase;
            float bite = smoothstep(.36f, .62f, gradient_noise(q * 2.6f) + .4f * gradient_noise(q * 9));
            m.positions[i] -= m.normals[i] * (bite_depth * wear * bite + .006f * fbm(q * 1.1f, 3));
        }
        geom_ops::compute_normals(m);
    }

    void headwall() {
        Mesh m = blank("Headwall", cement, wall);
        // Recessed panel field between pilasters, with a formed reveal every 1.2 m. Grid rows
        // coincide with the reveals, and the ragged bore edge stays behind the raised arch ring.
        auto relief = [](Vec3 p) {
            float pilaster = smoothstep(.09f, 0, std::abs(std::abs(p.x) - 7.6f) - .42f);
            float reveal = 1 - smoothstep(.012f, .05f, std::abs(std::remainder(p.z - .35f, 1.2f)));
            return .14f * pilaster - .04f * reveal * (1 - pilaster);
        };
        sheet(m, 260, 242, [&](float u, float v) {
            Vec3 p{lerpf(side_x, -side_x, u), 0, -1.45f + .05f * std::round(v * 242)};
            p.z = std::min(p.z, edge_height(p.x));
            p.y = relief(p);
            return p;
        }, [&](Vec3 p) { return std::hypot(p.x, p.z - axis_z) > radius + .3f; });
        paint(m, [&](Vec3 p, Vec3) {
            Tone t = cast(p, p.x + 60, edge_height(p.x) - p.z, p.z, 2.4f, 1.2f);
            float r = std::hypot(p.x, p.z - axis_z) - radius;
            // Exhaust soot rolls out of the crown and up the face.
            float soot = smoothstep(2.6f, .2f, r + .9f * fbm((p + phase) * .8f, 3)) * smoothstep(3.6f, 7.5f, p.z) * smoothstep(5, 1.5f, std::abs(p.x));
            t.rgb = lerp(t.rgb, {.055f, .052f, .047f}, .62f * wear * soot);
            float weep = smoothstep(.12f, .5f, gradient_noise({p.x * 1.9f, p.z * .1f, phase.z})) * smoothstep(6, .5f, edge_height(p.x) - p.z);
            t.rgb *= 1 - .42f * wear * weep;
            float reveal = 1 - smoothstep(.02f, .05f, std::abs(std::remainder(p.z - .35f, 1.2f)));
            t.rgb *= 1 - .35f * reveal * (std::abs(std::abs(p.x) - 7.6f) > .45f);
            return t;
        });
        add(std::move(m));

        Mesh c = blank("Arch ring, coping and returns", cement, wall);
        // Raised arch ring with a splayed intrados.
        std::vector<Vec2> ring{{-.12f, -.5f}, {-.12f, .2f}, {-.07f, .27f}, {.78f, .27f}, {.85f, .2f}, {.85f, -.5f}};
        std::vector<Station> arc;
        float a0 = std::asin((-.75f - axis_z) / radius);
        for (int i = 0; i <= 96; ++i) {
            float a = lerpf(a0, kPi - a0, i / 96.f);
            Vec3 dir{std::cos(a), 0, std::sin(a)};
            arc.push_back({Vec3{0, 0, axis_z} + dir * radius, dir, {0, 1, 0}});
        }
        Mesh arch;
        loft(arch, ring, arc);
        outward(arch);
        geom_ops::compute_normals(arch);
        arch.default_material = cement;
        arch.default_part = wall;
        geom_ops::append_mesh(c, arch);
        auto cope = [&](Vec3 a, Vec3 b, float w, float h, float over) {
            Vec3 d = normalize(b - a), side = normalize(cross(Z, d)), up = cross(d, side);
            geom_ops::append_mesh(c, geom_ops::make_beveled_box({.5f * length(b - a) + over, .5f * w, .5f * h}, .035f, cement, wall),
                                  Mat4::from_basis(d, side, up, (a + b) * .5f + up * (.5f * h - .04f)));
        };
        float mid = -.5f * thick + .06f, w = thick + .3f;
        cope({-gable, mid, crown_z}, {gable, mid, crown_z}, w, .34f, .02f);
        for (float s : sides) {
            cope({s * gable, mid, crown_z}, {s * side_x, mid, shoulder_z}, w, .34f, .03f);
            // Back and ends of the headwall above the retained slope.
            box(c, {s * (side_x - .5f), -.5f * thick - .02f, .5f * (shoulder_z - 1.2f)}, {1, thick, shoulder_z + 1.18f}, .02f, cement, wall);
            // Flared wingwall as a raked loft with its own coping.
            std::vector<Vec2> q{{-.26f, -1.2f}, {.26f, -1.2f}, {.2f, 0}, {-.2f, 0}};
            Vec3 a = wing(s, 0), b = wing(s, 1), d = normalize(b - a), side = normalize(cross(Z, d));
            Mesh slab;
            for (int k = 0; k < 4; ++k) {
                float t0 = k / 4.f, t1 = (k + 1) / 4.f;
                Mesh pour;
                std::vector<Station> path;
                for (float t : {t0, t1}) {
                    Vec3 p = lerp(a, b, t) + d * ((t == t0 ? .006f : -.006f));
                    path.push_back({p, side, Z});
                }
                loft(pour, q, path);
                for (Vec3& p : pour.positions)
                    if (p.z > -.6f) p.z = wing_top(saturate(dot(p - a, d) / length(b - a)));
                outward(pour);
                geom_ops::compute_normals(pour);
                pour.default_material = cement;
                pour.default_part = wall;
                geom_ops::append_mesh(c, pour);
                cope(lerp(a, b, t0) + Z * wing_top(t0), lerp(a, b, t1) + Z * wing_top(t1), .62f, .22f, .015f);
            }
        }
        // Rear parapet face, seen from the hillside.
        sheet(c, 60, 8, [&](float u, float v) {
            float x = lerpf(side_x, -side_x, 1 - u);
            return Vec3{-x, -thick, lerpf(edge_height(x), axis_z + radius + .5f, 1 - v)};
        });
        c.normals.clear();
        refine(c, .2f);
        weatherbeat(c, .022f);
        paint(c, [&](Vec3 p, Vec3 n) {
            float s = p.x < 0 ? -1.f : 1.f, t = saturate((std::abs(p.x) - side_x + .25f) / 6.4f);
            bool flank = std::abs(p.x) > side_x + .02f;
            float top = flank ? wing_top(t) + .2f : edge_height(p.x) + .3f;
            float run = flank ? length(Vec3{p.x, p.y, 0} - wing(s, 0)) + 30 : p.x + 60;
            Tone tone = cast(p, run, std::max(0.f, top - p.z), p.z, 2.68f, 1.2f);
            float r = std::hypot(p.x, p.z - axis_z) - radius;
            if (r < .95f && p.y > -.6f && !flank) {
                float soot = smoothstep(4, 8, p.z) * (.55f + .5f * fbm((p + phase) * 1.4f, 3));
                tone.rgb = lerp(tone.rgb, {.06f, .057f, .051f}, .6f * wear * saturate(soot));
            }
            if (n.z > .7f) {
                float lichen = smoothstep(-.1f, .4f, fbm((p + phase) * 1.6f, 4));
                tone.rgb = lerp(tone.rgb, {.115f, .11f, .085f}, .65f * wear * lichen);
            }
            return tone;
        });
        add(std::move(c));
    }

    void bore() {
        // Precast rings with recessed gaskets. The lower band carries glazed tile.
        Mesh m = blank("Segmental lining", mineral("lining_concrete", B::WeatheredConcrete, D::LimeMortar, {.2f, .19f, .165f}, .22f, .15f, 40), lining);
        MaterialId glaze = mineral("glazed_tile", B::WeatheredConcrete, D::None, {.5f, .49f, .43f}, .5f, 0, 1);
        {
            auto g = out.custom_materials.get(glaze);
            g.roughness = .22f;
            g.coat_weight = .35f;
            g.coat_roughness = .12f;
            glaze = out.custom_materials.set_material(g);
        }
        constexpr float ring = 1.8f, tile_top = 3.35f;
        float a0 = std::asin((-.5f - axis_z) / radius);
        int nu = 196, nv = int(depth / .085f);
        auto at = [&](float u, float v) {
            float s = .25f - (depth + .25f) * v, a = lerpf(kPi - a0, a0, u);
            float r = radius, z = axis_z + r * std::sin(a);
            float joint = 1 - smoothstep(.03f, .06f, std::abs(std::remainder(s, ring)));
            int k = int(std::floor(s / ring));
            float seg = 1 - smoothstep(.022f, .045f, r * std::abs(std::remainder(a + (k % 2 ? .24f : 0), .48f)));
            if (z > tile_top) r += .05f * std::max(joint, seg);
            else r -= .05f;
            Vec3 q = centre(s) + phase;
            r -= .008f * fbm(Vec3{q.x + a * 5, q.y, 3} * .9f, 3);
            return centre(s) + across(s) * (r * std::cos(a)) + Z * (axis_z + r * std::sin(a));
        };
        sheet(m, nu, nv, at);
        paint(m, [&](Vec3 p, Vec3) {
            float s = p.y;
            Vec3 q = p + phase;
            if (p.z < tile_top) {
                float du = std::abs(std::remainder(s, .6f)), dz = std::abs(std::remainder(p.z - tile_top, .3f));
                float grout = 1 - smoothstep(.006f, .03f, std::min(du, dz));
                float film = saturate(.35f + .8f * fbm(q * Vec3{1, .5f, 1.4f}, 4) + .5f * smoothstep(1.6f, .4f, p.z));
                Vec3 c = lerp(Vec3{.52f, .505f, .44f}, {.2f, .18f, .145f}, wear * film);
                bool stripe = p.z > tile_top - .3f;
                if (stripe) c = Vec3{.05f, .1f, .13f} * (1.2f - .5f * film);
                return Tone{lerp(c, {.1f, .092f, .078f}, .6f * grout), -1, .15f * wear};
            }
            float joint = 1 - smoothstep(.04f, .08f, std::abs(std::remainder(s, ring)));
            float soot = smoothstep(4, 7, p.z + .8f * fbm(q * .6f, 3));
            Vec3 c = Vec3{.2f, .19f, .165f} * (1 + .22f * fbm(q * 1.2f, 4) + .16f * (value_noise({std::floor(s / ring), std::floor(std::atan2(p.x, p.z) * 2.1f), 1}) - .5f));
            c = lerp(c, {.05f, .047f, .042f}, saturate(wear * .85f * soot));
            float leak = smoothstep(.45f, .7f, gradient_noise({std::floor(s / ring) * 3.1f, p.z * .3f, phase.y})) * joint;
            c = lerp(c * (1 - .5f * joint), {.36f, .345f, .3f}, .7f * wear * leak);
            return Tone{c, -1, .2f * wear};
        });
        m.face_materials.reserve(m.triangle_count());
        m.face_parts.reserve(m.triangle_count());
        for (size_t f = 0; f < m.indices.size(); f += 3) {
            float z = std::max({m.positions[m.indices[f]].z, m.positions[m.indices[f + 1]].z, m.positions[m.indices[f + 2]].z});
            m.face_materials.push_back(z < tile_top + .03f ? glaze : m.default_material);
            m.face_parts.push_back(z < tile_top + .03f ? tiles : lining);
        }
        add(std::move(m));
        // The modelled drive ends in an unlit heading beyond the bend.
        Mesh cap = blank("Unlit heading", mat_id(B::DarkInterior), lining);
        Vec3 c = centre(-depth), r = across(-depth);
        geom_ops::append_mesh(cap, geom_ops::make_cylinder(radius + .1f, radius + .1f, .2f, 48, 1, mat_id(B::DarkInterior), lining),
                              facing(c + Z * axis_z, cross(r, Z)));
        add(std::move(cap));
    }

    void roadway() {
        Mesh m = blank("Carriageway", mineral("highway_asphalt", B::AsphaltWeathered, D::AsphaltPaving, {.065f, .063f, .059f}, .086f, .2f, 24), road);
        float s0 = -depth, s1 = reach - .3f;
        auto at = [&](float d, float s, float lift) { return centre(s) + across(s) * d + Z * (crown(d) + lift); };
        sheet(m, 80, 640, [&](float u, float v) {
            float d = (2 * u - 1) * (carriage + .25f), t = 2 * v - 1, s = lerpf(s0, s1, .5f + .5f * t);
            float verge = smoothstep(carriage + .12f, carriage + .25f, std::abs(d));
            return at(d, s, .004f * fbm(phase + Vec3{d, s, 0} * .8f, 3) - .07f * verge);
        });
        paint(m, [&](Vec3 p, Vec3) {
            float s = p.y, d = p.x - centre(s).x;
            Tone t = asphalt(p, std::abs(d) - .5f * lane);
            // Rain-washed approach outside, soot-polished and dry under cover.
            float inside = smoothstep(1.5f, -4, s);
            t.rgb = lerp(t.rgb, t.rgb * .72f, inside);
            float dust = smoothstep(carriage - .55f, carriage, std::abs(d) + .15f * fbm((p + phase) * 1.8f, 3));
            t.rgb = lerp(t.rgb, {.12f, .108f, .088f}, .6f * dust);
            float patch = smoothstep(.02f, 0, std::max(std::abs(d - 1.9f) - .95f, std::abs(s - 9.4f) - 2.1f));
            t.rgb = lerp(t.rgb, {.034f, .034f, .034f}, .75f * patch);
            float seal = (1 - smoothstep(.012f, .03f, std::abs(d + 1.1f + .5f * fbm(Vec3{s * .4f, 1, phase.x}, 4)))) * smoothstep(-.1f, .1f, gradient_noise({s * .21f, 2, phase.y}));
            t.rgb = lerp(t.rgb, {.02f, .02f, .02f}, .85f * seal);
            return t;
        });
        add(std::move(m));

        MaterialId white = mineral("edge_line", B::AsphaltWeathered, D::AsphaltPaving, {.5f, .49f, .45f}, .5f, .1f, 26);
        MaterialId yellow = mineral("centre_line", B::AsphaltWeathered, D::AsphaltPaving, {.52f, .31f, .035f}, .5f, .1f, 26);
        auto stripe = [&](MaterialId mat, Vec3 rgb, float d0, float w, float a, float b) {
            Mesh line = blank("Lane line", mat, marking);
            sheet(line, 4, int((b - a) / .07f), [&](float u, float v) { return at(d0 + (u - .5f) * w, lerpf(a, b, v), .009f); });
            paint(line, [&](Vec3 p, Vec3) {
                float lost = wear * smoothstep(.08f, .55f, gradient_noise((p + phase) * 1.7f) + .7f * gradient_noise((p + phase) * 21));
                return Tone{lerp(rgb, {.085f, .08f, .073f}, .8f * lost)};
            });
            add(std::move(line));
        };
        for (float s : sides) {
            stripe(white, {.5f, .49f, .45f}, s * (lane + .06f), .15f, s0, s1);
            stripe(yellow, {.52f, .3f, .035f}, s * .13f, .12f, s0, s1);
        }
        // Rumble strip and stop bar ahead of the signals.
        for (float k : {0.f, 1.f, 2.f}) stripe(white, {.46f, .45f, .41f}, .5f * lane + .1f, lane - .5f, 12.6f + .8f * k, 12.85f + .8f * k);
    }

    void barriers() {
        MaterialId pale = mineral("barrier_concrete", B::WeatheredConcrete, D::LimeMortar, {.27f, .255f, .22f}, .29f, .16f, 46);
        std::vector<Vec2> q{{-.02f, -.12f}, {-.02f, .075f}, {.17f, .26f}, {.225f, .8f}, {.245f, .82f}, {.355f, .82f}, {.375f, .8f}, {.43f, .26f}, {.62f, .075f}, {.62f, -.12f}};
        Mesh m = blank("Safety barriers", pale, barrier);
        MaterialId amber = coating("amber_reflector", {.62f, .3f, .02f}, .5f, .25f), white = coating("white_reflector", {.62f, .62f, .6f}, .55f, .25f);
        Mesh eyes = blank("Barrier reflectors", white, barrier);
        for (float s : sides) {
            constexpr float unit = 3.05f;
            for (int k = -11; k < 6; ++k) {
                float a = unit * k + .008f, b = unit * (k + 1) - .008f;
                Rng rng(seed.child("unit", (k + 11) * 2 + (s > 0)));
                float nudge = k > 0 ? rng.range(-.018f, .018f) : 0;
                Mesh one;
                std::vector<Station> path;
                for (int i = 0; i <= 4; ++i) {
                    float t = lerpf(a, b, i / 4.f), low = k == 5 ? smoothstep(b - 2.7f, b, t) : 0;
                    path.push_back({centre(t) + across(t) * (s * (carriage + .06f + nudge)), across(t) * s, Z * (1 - .72f * low)});
                }
                loft(one, q, path);
                outward(one);
                geom_ops::compute_normals(one);
                one.default_material = pale;
                one.default_part = barrier;
                geom_ops::append_mesh(m, one);
                Vec3 p = centre(.5f * (a + b)) + across(.5f * (a + b)) * (s * (carriage + .36f + nudge));
                if (k < 5) box(eyes, p + Z * .87f, {.02f, .012f, .1f}, .002f, steel, barrier);
                if (k < 5) box(eyes, p + Vec3{0, .008f, .885f}, {.09f, .006f, .075f}, .002f, s > 0 ? white : amber, barrier);
            }
        }
        refine(m, .2f);
        weatherbeat(m, .014f);
        paint(m, [&](Vec3 p, Vec3 n) {
            Vec3 q = p + phase;
            float d = std::abs(p.x - centre(p.y).x) - carriage;
            Tone t = cast(p, p.y + 80, std::max(0.f, .82f - p.z), p.z, 3.05f, 3);
            float tyre = smoothstep(.15f, .5f, gradient_noise(q * Vec3{1, .7f, 7}) + .3f * gradient_noise(q * Vec3{3, 1.5f, 24}));
            t.rgb = lerp(t.rgb, {.05f, .049f, .047f}, .6f * wear * tyre * (d < .25f) * smoothstep(.85f, .5f, p.z));
            t.rgb = lerp(t.rgb, {.06f, .055f, .047f}, .45f * smoothstep(1, -6, p.y));
            return t;
        });
        add(std::move(m));
        add(std::move(eyes));
    }

    void equipment() {
        MaterialId dark = coating("fan_interior", {.025f, .025f, .026f}, .03f, .7f);
        MaterialId lens = coating("luminaire_lens", {.7f, .7f, .66f}, .6f, .2f), tray = coating("cable_tray", {.24f, .245f, .25f}, .22f, .5f, .5f);
        Mesh m = blank("Tunnel equipment", steel, fixture);
        // Paired jet fans hang from the crown, silencers at both ends.
        for (float s : {-6.5f, -21.f}) {
            for (float k : sides) {
                Vec3 along = cross(Z, across(s)), hub = centre(s) + across(s) * (k * 1.25f) + Z * (axis_z + 4.32f);
                Mat4 f = Mat4::from_basis(cross(Z, along), Z, along, hub);
                geom_ops::append_mesh(m, geom_ops::make_hollow_cylinder(.4f, .53f, 1.1f, 40, 1, steel, fixture), f * Mat4::translation({0, 0, .75f}));
                geom_ops::append_mesh(m, geom_ops::make_hollow_cylinder(.4f, .53f, 1.1f, 40, 1, steel, fixture), f * Mat4::translation({0, 0, -1.85f}));
                geom_ops::append_mesh(m, geom_ops::make_hollow_cylinder(.42f, .47f, 1.5f, 40, 1, steel, fixture), f * Mat4::translation({0, 0, -.75f}));
                for (float z : {-1.85f, -.75f, .7f, 1.8f})
                    geom_ops::append_mesh(m, geom_ops::make_hollow_cylinder(.4f, .56f, .05f, 40, 1, steel, fixture), f * Mat4::translation({0, 0, z}));
                geom_ops::append_mesh(m, geom_ops::make_cylinder(.15f, .15f, 1.2f, 20, 1, dark, fixture), f * Mat4::translation({0, 0, -.6f}));
                geom_ops::append_mesh(m, geom_ops::make_cylinder(.4f, .4f, .02f, 32, 1, dark, fixture), f * Mat4::translation({0, 0, -.4f}));
                for (int b = 0; b < 9; ++b)
                    box(m, {.27f, 0, .62f}, {.24f, .12f, .012f}, .003f, dark, fixture, f * Mat4::rotation_z(kTwoPi * b / 9));
                for (float z : {-1.1f, 1.1f})
                    for (float x : sides) {
                        Vec3 a = f.transform_point({x * .42f, .34f, z}), b = f.transform_point({x * .5f, .98f, z});
                        rod(m, a, b, .022f, 8, steel, fixture);
                    }
            }
        }
        for (float k : sides) {
            for (float s = -1.6f; s > -depth + 1; s -= 2.4f) {
                float a = k > 0 ? .98f : kPi - .98f;
                Vec3 in = across(s) * -std::cos(a) - Z * std::sin(a), p = centre(s) + Z * axis_z - in * (radius - .16f), along = cross(Z, across(s));
                Mat4 f = Mat4::from_basis(along, cross(in, along), in, p);
                box(m, {0, 0, 0}, {1.35f, .3f, .13f}, .02f, steel, fixture, f);
                box(m, {0, 0, .068f}, {1.25f, .22f, .008f}, .002f, lens, fixture, f);
            }
            for (float s = 0; s > -depth + 2; s -= 2) {
                Vec3 along = centre(s - 1) - centre(s + 1);
                Vec3 p = centre(s - 1) + across(s - 1) * (k * 4.72f) + Z * 4.35f;
                Vec3 x = normalize(along), y = normalize(cross(Z, x));
                box(m, {0, 0, 0}, {2.05f, .3f, .09f}, .008f, tray, fixture, Mat4::from_basis(x, y, Z, p));
            }
        }
        // Portal floodlights, camera and junction box on the headwall.
        for (float k : sides) {
            Vec3 p{k * 4.9f, .55f, 8.3f};
            rod(m, {p.x, -.05f, p.z + .1f}, {p.x, p.y, p.z + .1f}, .03f, 10, steel, fixture);
            Mat4 f = Mat4::translation(p) * Mat4::rotation_x(.55f);
            box(m, {0, 0, 0}, {.5f, .3f, .16f}, .02f, steel, fixture, f);
            box(m, {0, .02f, -.083f}, {.42f, .22f, .008f}, .002f, lens, fixture, f);
            rod(m, {k * 7.6f, .2f, 1.9f}, {k * 7.6f, .2f, 8.2f}, .026f, 10, steel, fixture);
        }
        box(m, {7.6f, .27f, 1.55f}, {.6f, .28f, .85f}, .02f, steel, fixture);
        box(m, {-7.6f, .24f, 1.6f}, {.42f, .22f, .5f}, .02f, coating("call_box", {.45f, .035f, .02f}, .35f, .4f), fixture);
        add(std::move(m));
    }

    void signals() {
        MaterialId black = coating("signal_black", {.018f, .018f, .019f}, .03f, .5f), yellow = coating("sign_yellow", {.64f, .37f, .02f}, .58f, .42f);
        MaterialId green = coating("signal_green", {.04f, .62f, .2f}, .3f, .3f), red = coating("signal_red", {.68f, .035f, .02f}, .5f, .3f);
        Mesh m = blank("Lane signals and clearance sign", steel, sign);
        constexpr float beam_y = .62f, beam_z = 9.25f;
        // Square tube beam on cantilever brackets above the arch ring.
        for (float dz : {0.f, .42f}) box(m, {0, beam_y - .1f, beam_z + dz}, {6.6f, .09f, .09f}, .01f, steel, sign);
        for (float x : {-3.1f, -1.05f, 1.05f, 3.1f}) {
            box(m, {x, .24f, beam_z + .42f}, {.08f, .66f, .08f}, .008f, steel, sign);
            box(m, {x, .24f, beam_z}, {.08f, .66f, .08f}, .008f, steel, sign);
            box(m, {x, .02f, beam_z + .21f}, {.2f, .04f, .72f}, .006f, steel, sign);
        }
        // Text frame looks toward +Y, so local +X points to world -X.
        auto plate = [&](float x, float y, float z) { return Mat4::from_basis({-1, 0, 0}, Z, {0, 1, 0}, {x, y, z}); };
        for (float k : sides) {
            Mat4 f = plate(k * .5f * lane + k * .25f, beam_y + .08f, beam_z + .22f);
            box(m, {0, 0, 0}, {1.02f, 1.02f, .2f}, .025f, black, sign, f);
            box(m, {0, .56f, .2f}, {1.02f, .03f, .42f}, .006f, black, sign, f);
            for (float side : sides) box(m, {side * .5f, .22f, .17f}, {.025f, .68f, .32f}, .005f, black, sign, f);
            // Lamps form a downward arrow over the open lane and a cross over the opposing lane.
            Mesh lamp = geom_ops::make_cylinder(.026f, .022f, .014f, 10, 1, k < 0 ? green : red, sign);
            auto dot_at = [&](float x, float y) { geom_ops::append_mesh(m, lamp, f * Mat4::translation({x, y, .1f})); };
            for (int i = -5; i <= 5; ++i) {
                float t = .066f * i;
                if (k > 0) {
                    dot_at(t, t);
                    if (i) dot_at(t, -t);
                } else {
                    dot_at(0, t);
                    if (i > -5 && i < 0) dot_at(.066f * (i + 5), t), dot_at(-.066f * (i + 5), t);
                }
            }
        }
        // Yellow clearance bar slung below the beam on chains, just above the arch crown.
        Mat4 bar = plate(0, beam_y + .06f, 8.33f);
        box(m, {0, 0, 0}, {5.6f, .62f, .06f}, .012f, yellow, sign, bar);
        for (float s : sides)
            for (int i = 0; i < 4; ++i) {
                float cx = s * (2.68f - .27f * i);
                Mat4 f = bar * Mat4::translation({cx, 0, .032f});
                // Clipped diagonal hazard stripe built as a sheared quad.
                Mesh q = blank("Stripe", black, sign);
                float h = .29f, lean = s * .13f;
                q.positions = {{-.065f - lean, -h, 0}, {.065f - lean, -h, 0}, {.065f + lean, h, 0}, {-.065f + lean, h, 0}};
                for (Vec3& v : q.positions) v.x = clampf(v.x, -2.79f - cx, 2.79f - cx);
                q.indices = {0, 1, 2, 0, 2, 3};
                geom_ops::compute_normals(q);
                geom_ops::append_mesh(m, q, f);
            }
        letter(m, "CLEARANCE 14 FT 6 IN", .29f, .008f, black, sign, bar * Mat4::translation({0, -.145f, .032f}) * Mat4::scale({.72f, 1, 1}));
        for (float x : {-2.4f, 0.f, 2.4f}) rod(m, {x, beam_y + .03f, 8.62f}, {x, beam_y - .08f, beam_z}, .013f, 8, steel, sign);
        add(std::move(m));
    }

    void outcrops() {
        MaterialId granite = mineral("jointed_granite", B::SierraGranite, D::GraniteMineral, {.185f, .17f, .147f}, .22f, .3f, 42);
        auto big = quarry("Ledge block", 12, 4, 34, granite, rock);
        auto small = quarry("Talus", 10, 2, 24, granite, rock);
        // Ledges break along one dip direction, so neighbouring blocks share an orientation.
        Mat4 dip = Mat4::rotation_axis(normalize(Vec3{.12f, .22f, 0}), .24f);
        auto ledge = [&](Rng& rng, Vec3 p, float size) {
            float swing = rng.range(-.22f, .22f), yaw = .35f + swing + kHalfPi * rng.range_int(0, 3), nod = rng.range(-.1f, .1f);
            float a = size * rng.range(.95f, 1.5f), b = size * rng.range(.7f, 1.1f), c = size * rng.range(.42f, .72f);
            int pick = rng.range_int(0, int(big.size()) - 1);
            Vec3 tint = lerp(mixed(rng), Vec3(1), .45f);
            tint *= rng.range(.8f, 1.08f);
            place(big[pick], Mat4::translation(p) * dip * Mat4::rotation_z(yaw) * Mat4::rotation_x(nod) * Mat4::scale({a, b, c}), tint);
        };
        for (int i = 0; i < 1500; ++i) {
            Rng rng(seed.child("ledge", i));
            float x = rng.range(-32, 32), y = rng.range(-38, 8), b = behind(x, y);
            float size = .5f + 2.3f * std::pow(rng.uniform(), 2.4f);
            if (b < 1.1f * size + .35f) continue;
            float z = ground(x, y), gx = (ground(x + .5f, y) - ground(x - .5f, y)), gy = (ground(x, y + .5f) - ground(x, y - .5f));
            float steep = std::hypot(gx, gy), cluster = fbm(phase + Vec3{x, y, 0} * .16f, 3);
            if (z < 1.2f || !rng.chance(smoothstep(.45f, 1.3f, steep) * .75f + .9f * smoothstep(.12f, .4f, cluster))) continue;
            ledge(rng, {x, y, z - .3f * size}, size);
        }
        // Blocky cut face immediately above the portal.
        for (int i = 0; i < 330; ++i) {
            Rng rng(seed.child("cut", i));
            float x = rng.range(-12.5f, 12.5f), y = -thick - 1.6f - 4.2f * rng.uniform(), size = rng.range(.4f, 1.15f);
            if (behind(x, y) < .8f * size + .3f) continue;
            ledge(rng, {x, y, ground(x, y) - .12f * size}, size);
        }
        for (int i = 0; i < 9000; ++i) {
            Rng rng(seed.child("talus", i));
            float x = rng.range(-24, 24), y = rng.range(-30, 17), b = behind(x, y);
            float size = .03f + .26f * std::pow(rng.uniform(), 3.4f);
            bool front = b < 0;
            if (std::abs(x) < carriage + .75f + size && y > -thick) continue;
            if (std::abs(b) < .35f + size && y < 9) continue;
            if (front && !rng.chance(.16f + .5f * smoothstep(-2.2f, -.4f, b))) continue;
            float cluster = fbm(phase + Vec3{x, y, 0} * .4f, 3);
            if (!rng.chance(.4f + 1.4f * cluster)) continue;
            stone(small, rng, {x, y, ground(x, y)}, front ? .5f * size : size, .3f, mixed(rng));
        }
    }

    void planting() {
        float cured = saturate(.5f + .4f * dormancy() + .2f * (.4f - env.moisture));
        auto bunch = tufts("Bunchgrass", 6, 120, .34f, .2f, cured, grass);
        for (int i = 0; i < 30000; ++i) {
            Rng rng(seed.child("sward", i));
            float x = rng.range(-46, 46), y = rng.range(-46, 45), b = behind(x, y);
            if (std::abs(x) < carriage + .9f && y > -thick) continue;
            if (std::abs(b) < .5f && y < 9) continue;
            float patch = fbm(phase + Vec3{x, y, 0} * .4f, 3), z = ground(x, y);
            float steep = std::abs(ground(x + .4f, y) - z) + std::abs(ground(x, y + .4f) - z);
            float open = b < 0 && y < 9 ? .12f : .55f, fade = smoothstep(49, 16, length(Vec2{x, y + 2}));
            if (!rng.chance((open + 1.2f * patch - .8f * smoothstep(.35f, .8f, steep)) * fade * (1 - .85f * env.burn_severity))) continue;
            sprout(bunch, rng, {x, y, z}, rng.range(.6f, 1.35f));
        }
        auto scrubs = scrub("Chaparral", 4, 36, .055f, brush);
        for (int i = 0; i < 420; ++i) {
            Rng rng(seed.child("shrub", i));
            float x = rng.range(-32, 32), y = rng.range(-34, 24), b = behind(x, y), size = rng.range(.7f, 2.1f);
            if (b < 1.2f * size && y < 11) continue;
            if (y >= 9 && std::abs(x) < 10) continue;
            float patch = fbm(phase + Vec3{x, y, 5} * .2f, 3);
            if (patch < -.04f || rng.chance(.6f * env.burn_severity)) continue;
            bush(scrubs, rng, {x, y, ground(x, y) - .1f}, size);
        }
    }
};

bool generate(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out = AssetGeometry{};
    out.asset_name = "concrete_tunnel_portal";
    out.category = "structure.road";
    Portal p(out, seed, env, params);
    p.earthworks();
    p.headwall();
    p.bore();
    p.roadway();
    p.barriers();
    p.equipment();
    p.signals();
    p.outcrops();
    p.planting();
    // Headwall and wings, 0.35 m lining and the barrier units.
    double face = (2 * Portal::side_x * 9.8 - 78) * Portal::thick + 2 * 10.7 * 4.8 * .45;
    p.finish(2400. * (face + 25.5 * .35 * Portal::depth + 2 * 51 * .27));
    out.bounds.expand(Vec3{-14.5f, -13, 0});
    out.bounds.expand(Vec3{14.5f, 12.5f, 14});
    out.terrain_hint.relief_amplitude = .12f;
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("concrete_tunnel_portal", "structure.road",
                    "Two-lane mountain tunnel portal with an arched concrete headwall and curved lined bore", generate)
