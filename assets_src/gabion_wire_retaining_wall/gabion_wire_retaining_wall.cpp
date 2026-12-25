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

// One welded-mesh cage. u runs along the wall, v up and w from the fill to the open face.
struct Cage {
    float x0, x1, back, face, z0, z1;
    float belly, sag, rack;

    // The fill pushes the unbraced middle of each panel outward and lets the lid settle.
    Vec3 warp(Vec3 p) const {
        float u = saturate((p.x - x0) / (x1 - x0)), v = saturate((p.z - z0) / (z1 - z0));
        float w = saturate((p.y - back) / (face - back));
        float bow = std::sin(kPi * u) * (.72f + .28f * std::cos(3 * kTwoPi * u));
        p.y += belly * w * w * bow * std::sin(kPi * std::min(1.f, .08f + .92f * v));
        p.z -= sag * v * v * std::sin(kPi * u) * std::sin(kPi * std::min(1.f, .15f + .7f * w));
        p.x += rack * (v - .5f);
        return p;
    }
};

struct Gabion : Site {
    float half, tall, gauge, setback = .5f, depth = 1.5f;
    int bays;
    std::vector<Cage> cages;
    PartId fill, wire, soil, toe, grass, cloth, drain;

    Gabion(AssetGeometry& a, Seed s, const EnvState& e, const AssetParams& params) : Site(a, s, e) {
        half = .5f * clampf(params.get_float("length", 12), 4, 24);
        tall = clampf(params.get_float("height", 2.4f), 1.6f, 3.2f);
        gauge = .0024f;
        bays = std::max(2, int(std::lround(half)));
        fill = out.register_part("Rock fill", "retaining_wall.stone");
        wire = out.register_part("Welded wire cages", "retaining_wall.gabion_mesh");
        soil = out.register_part("Retained embankment", "terrain.soil");
        toe = out.register_part("Drainage toe", "terrain.gravel");
        grass = out.register_part("Verge grass", "vegetation.grass");
        cloth = out.register_part("Filter fabric", "retaining_wall.geotextile");
        drain = out.register_part("Underdrain outlet", "drainage.pipe");
        for (int tier = 0; tier < 2; ++tier)
            for (int i = 0; i < bays; ++i) {
                Rng rng(seed.child("cage", 100 * tier + i));
                float pitch = 2 * half / bays;
                Cage c;
                c.x0 = -half + pitch * i + .006f;
                c.x1 = c.x0 + pitch - .012f;
                c.back = -depth;
                c.face = tier ? -setback : 0;
                c.face += rng.range(-.012f, .016f);
                c.z0 = tier ? .5f * tall : -.14f;
                c.z1 = tier ? tall : .5f * tall;
                c.belly = rng.range(.02f, .062f) * (.6f + .7f * wear);
                c.sag = rng.range(.008f, .034f) * (.6f + .7f * wear);
                c.rack = rng.range(-.012f, .012f) * wear;
                cages.push_back(c);
            }
    }

    // Fill profile without the wall: a flat crest, trimmed side slopes and steeper shoulders
    // that wrap the ends of the cages.
    float bank(float x, float y) const {
        float dx = std::max(0.f, std::abs(x) - half + .1f), front = std::max(0.f, y + depth + .1f);
        float rear = std::max(0.f, -5.2f - y);
        Vec3 q = phase + Vec3{x, y, 0};
        dx += .55f * fbm(q * .3f, 3) * smoothstep(0, 1, dx);
        float run = std::hypot(dx, rear);
        // Rounded shoulder, then a mowable side slope.
        run = std::sqrt(run * run + 1.4f) - std::sqrt(1.4f);
        float h = tall - .09f - std::hypot(run / 1.9f, front / .78f);
        h += .16f * fbm(q * .45f, 3) + .035f * gradient_noise(q * 2.6f);
        return .5f * (h + std::sqrt(h * h + .05f)) - .035f;
    }
    bool walled(float x, float y, float margin = 0) const {
        return std::abs(x) < half + margin && y > -depth - margin && y < margin;
    }
    float level(float x, float y) const {
        if (std::abs(x) < half && y > -depth) return .012f;
        return std::max(bank(x, y), 0.f);
    }

    void earthworks() {
        auto& h = out.terrain_hint;
        h.relief_amplitude = 0;
        h.slope_deg = 0;
        h.patch_radius = std::max(17.f, half + 11);
        h.ground_material = h.accent_material = mat_id(B::MossLichen);
        h.accent_radius = 3;
        h.grass_density = 1.4f;
        h.preferred_camera_dist = 9;
        h.preferred_target_z = .5f * tall;
        cut(Kind::EmbankmentBerm, 0, -4.4f, half - 1.f, 1.5f, tall - .35f, 2.4f, B::MossLichen);

        Mesh m = blank("Embankment", mineral("bank_turf/ground", B::MossLichen, D::ForestDuff, {.06f, .068f, .037f}, .36f, .32f, 90), soil);
        float wide = half + 7, near = 4.2f, far = -13;
        sheet(m, int(2 * wide / .085f), int((near - far) / .085f),
              [&](float u, float v) {
                  float x = lerpf(-wide, wide, u), y = lerpf(far, near, v);
                  return Vec3{x, y, bank(x, y)};
              },
              [&](Vec3 p) { return p.z > .001f && !(std::abs(p.x) < half - .1f && p.y > -depth + .1f); });
        paint(m, [&](Vec3 p, Vec3 n) {
            Vec3 q = p + phase;
            float cover = .85f + .8f * fbm(q * .8f, 4) - .7f * (1 - n.z) + .35f * smoothstep(1.2f, .1f, p.z);
            // Backfill stays bare along the crest where the cages were closed last.
            if (std::abs(p.x) < half + .3f) cover -= .8f * smoothstep(-depth - 1.1f, -depth - .1f, p.y);
            cover = smoothstep(.2f, .7f, cover);
            Vec3 earth = Vec3{.125f, .092f, .058f} * (1 + .35f * fbm(q * 5, 3));
            Vec3 turf = lerp(Vec3{.06f, .072f, .032f}, {.15f, .125f, .06f}, .8f * dormancy() + .25f);
            return Tone{lerp(earth, turf * (1 + .3f * fbm(q * 3, 3)), cover), lerpf(.2f, .34f, cover), .2f * wear};
        });
        add(std::move(m));
    }

    // Dumped stone levelled against the panels. Two overlapping layers hide the core.
    void stones() {
        MaterialId rock = mineral("quarried_fill", B::SierraGranite, D::GraniteMineral, {.225f, .217f, .2f}, .25f, .2f, 95);
        auto set = quarry("Quarry stone", 16, 4, 30, rock, fill);
        Mesh core = blank("Core", mineral("fill_shadow", B::DarkInterior, D::None, {.03f, .028f, .025f}, .035f, 0, 1), fill);
        auto pack = [&](const Cage& c, Seed root, Vec3 origin, Vec3 along, Vec3 up, Vec3 normal, float w, float h) {
            for (int layer = 0; layer < 2; ++layer) {
                auto pts = geom_ops::poisson_disk(root.child("layer", layer), {.055f, .05f}, {w - .055f, h - .05f},
                                                  layer ? .15f : .118f);
                for (size_t i = 0; i < pts.size(); ++i) {
                    Rng rng(root.child(layer ? "back" : "front", i));
                    float size = layer ? rng.range(.13f, .17f) : .074f + .072f * std::pow(rng.uniform(), 1.6f);
                    size = std::min(size, 1.35f * std::min({pts[i].x, w - pts[i].x, pts[i].y, h - pts[i].y}) + .03f);
                    float a = size * rng.range(.95f, 1.35f), b = size * rng.range(.75f, 1.f), d = size * rng.range(.7f, 1.05f);
                    float bury = layer ? .2f : .8f * d + rng.range(.002f, .03f);
                    Vec3 p = c.warp(origin + along * pts[i].x + up * pts[i].y) - normal * bury;
                    float turn = rng.range(-.75f, .75f), nod = rng.range(-.22f, .22f), tip = rng.range(-.22f, .22f);
                    int face = rng.range_int(0, 3), pick = rng.range_int(0, int(set.size()) - 1);
                    Mat4 xf = Mat4::from_basis(along, up, normal, p) * Mat4::rotation_z(turn) * Mat4::rotation_x(nod) *
                              Mat4::rotation_y(tip) * Mat4::scale({a, b, d}) * Mat4::rotation_x(face * kHalfPi);
                    place(set[pick], xf, mixed(rng) * (layer ? .7f : 1.f),
                          .4f * env.moisture * smoothstep(.5f, .05f, p.z));
                }
            }
        };
        for (size_t i = 0; i < cages.size(); ++i) {
            const Cage& c = cages[i];
            bool upper = i >= size_t(bays);
            Seed root = seed.child("pack", i);
            float w = c.x1 - c.x0, h = c.z1 - c.z0;
            pack(c, root.child("face"), {c.x0, c.face, c.z0}, {1, 0, 0}, Z, {0, 1, 0}, w, h);
            float lid = upper ? c.back : -setback;
            pack(c, root.child("lid"), {c.x0, lid, c.z1}, {1, 0, 0}, {0, 1, 0}, Z, w, c.face - lid);
            if (i % bays == 0)
                pack(c, root.child("left"), {c.x0, c.face, c.z0}, {0, -1, 0}, Z, {-1, 0, 0}, c.face - c.back, h);
            if (int(i % bays) == bays - 1)
                pack(c, root.child("right"), {c.x1, c.back, c.z0}, {0, 1, 0}, Z, {1, 0, 0}, c.face - c.back, h);
            Vec3 lo{c.x0 + .24f, c.back + .2f, c.z0}, hi{c.x1 - .24f, c.face - .24f, c.z1 - .24f};
            if (i % bays) lo.x = c.x0 - .24f;
            box(core, (lo + hi) * .5f, hi - lo, 0, core.default_material, fill);
        }
        add(std::move(core));
    }

    void mesh() {
        MaterialId zinc = coating("galvanized_wire", {.3f, .31f, .315f}, .26f, .44f, .8f);
        MaterialId dull = coating("weathered_wire", lerp(Vec3{.27f, .27f, .265f}, {.21f, .15f, .1f}, .5f * wear), .22f, .58f, .55f);
        std::array<CurveSet, 2> sets;
        for (int i = 0; i < 2; ++i) {
            sets[i].name = i ? "Lacing and edge wires" : "Welded mesh";
            sets[i].type = CurveSet::CurveType::RoundBSpline;
            sets[i].material = i ? dull : zinc;
            sets[i].part = wire;
        }
        auto strand = [&](CurveSet& set, const Cage& c, Vec3 a, Vec3 b, Vec3 lift, float r, float tint) {
            int n = std::max(2, int(length(b - a) / .22f) + 1);
            std::vector<Vec3> p;
            for (int i = 0; i <= n; ++i) p.push_back(c.warp(lerp(a, b, float(i) / n)) + lift);
            set.add_strand(p, std::vector<float>(p.size(), r), tint);
        };
        // Helical binder around the selvedge, one turn per mesh opening.
        auto lace = [&](const Cage& c, Vec3 a, Vec3 b, float start) {
            Basis f = Basis::from_normal(b - a);
            float len = length(b - a);
            int n = std::max(8, int(len / .076f * 7));
            std::vector<Vec3> p;
            for (int i = 0; i <= n; ++i) {
                float t = float(i) / n, ang = start + kTwoPi * i / 7;
                p.push_back(c.warp(lerp(a, b, t)) + (f.tangent * std::cos(ang) + f.bitangent * std::sin(ang)) * .0125f);
            }
            sets[1].add_strand(p, std::vector<float>(p.size(), .0017f), .1f);
        };
        auto panel = [&](const Cage& c, Rng& rng, Vec3 o, Vec3 u, Vec3 v, Vec3 n) {
            constexpr float pitch = .0762f;
            float w = length(u), h = length(v), tint = rng.range(-.35f, .35f);
            int nu = int(std::lround(w / pitch)), nv = int(std::lround(h / pitch));
            for (int i = 0; i <= nu; ++i) {
                Vec3 a = o + u * (float(i) / nu);
                strand(sets[0], c, a, a + v, n * .0045f, gauge, tint);
            }
            for (int i = 0; i <= nv; ++i) {
                Vec3 a = o + v * (float(i) / nv);
                strand(sets[0], c, a, a + u, n * (.0045f + 1.9f * gauge), gauge, tint);
            }
            Vec3 corner[] = {o, o + u, o + u + v, o + v};
            for (int k = 0; k < 4; ++k) {
                strand(sets[1], c, corner[k], corner[(k + 1) % 4], n * .003f, 1.5f * gauge, tint);
                lace(c, corner[k], corner[(k + 1) % 4], rng.range(0, kTwoPi));
            }
        };
        for (size_t i = 0; i < cages.size(); ++i) {
            const Cage& c = cages[i];
            Rng rng(seed.child("panel", i));
            Vec3 w{c.x1 - c.x0, 0, 0}, h{0, 0, c.z1 - c.z0}, d{0, c.face - c.back, 0};
            float lid = i >= size_t(bays) ? c.back : -setback;
            panel(c, rng, {c.x0, c.face, c.z0}, w, h, {0, 1, 0});
            panel(c, rng, {c.x0, lid, c.z1}, w, {0, c.face - lid, 0}, Z);
            if (i % bays == 0) panel(c, rng, {c.x0, c.back, c.z0}, d, h, {-1, 0, 0});
            if (int(i % bays) == bays - 1) panel(c, rng, {c.x1, c.back, c.z0}, d, h, {1, 0, 0});
            // Preformed stiffeners hook over two mesh wires at the third points.
            for (int k = 0; k < 6; ++k) {
                float fx = .0762f * std::round((c.x1 - c.x0) * (.18f + .32f * (k % 3)) / .0762f);
                float fz = .0762f * std::round((c.z1 - c.z0) * (k < 3 ? .34f : .68f) / .0762f);
                Vec3 p = c.warp({c.x0 + fx, c.face, c.z0 + fz});
                std::vector<Vec3> hook;
                for (int s = 0; s <= 9; ++s) {
                    float ang = kTwoPi * s / 8;
                    hook.push_back(p + Vec3{.021f * std::cos(ang) + .02f, .011f, .013f * std::sin(ang) + .002f * s});
                }
                hook.push_back(p + Vec3{.0f, -.05f, .01f});
                sets[1].add_strand(hook, std::vector<float>(hook.size(), .0021f), -.3f);
            }
        }
        for (auto& s : sets) out.curves.push_back(std::move(s));
    }

    void drainage() {
        MaterialId chips = mineral("drain_rock", B::GravelRoad, D::GraniteMineral, {.24f, .225f, .195f}, .26f, .2f, 110);
        auto margin = [&](float x) { return .82f + .2f * fbm(phase + Vec3{x * .8f, 3, 0}, 3) + .05f * gradient_noise(phase + Vec3{x * 5, 0, 0}); };
        Mesh bed = blank("Gravel bed", mineral("toe_bed", B::GravelRoad, D::SoilGravel, {.15f, .135f, .11f}, .19f, .4f, 42), toe);
        sheet(bed, int(half * 26), 24, [&](float u, float v) {
            float x = (2 * u - 1) * (half + .25f), y = lerpf(-.25f, margin(x) + .1f, v);
            float z = .038f * (1 - smoothstep(.72f, 1, v)) + .012f * fbm(phase + Vec3{x, y, 0} * 5, 3) - .03f * smoothstep(.8f, 1, v);
            return Vec3{x, y, z - .05f * smoothstep(half - .1f, half + .25f, std::abs(x))};
        });
        paint(bed, [&](Vec3 p, Vec3) {
            float silt = smoothstep(-.1f, .5f, fbm(phase + p * 2.1f, 3));
            return Tone{lerp(Vec3{.16f, .145f, .12f}, {.1f, .078f, .052f}, .75f * silt), -1, .2f * wear, .25f * silt * env.moisture};
        });
        add(std::move(bed));
        auto pebbles = quarry("Drain stone", 10, 2, 16, chips, toe);
        for (int i = 0; i < int(half * 950); ++i) {
            Rng rng(seed.child("chip", i));
            float x = rng.range(-half - .2f, half + .2f), y = margin(x) * std::pow(rng.uniform(), .9f);
            y += rng.range(-.02f, .09f);
            float t = rng.uniform(), size = .011f + .024f * t * t;
            stone(pebbles, rng, {x, y, .026f}, size, .4f, mixed(rng));
        }
        // Stones shaken out of the cages lie against the bottom course.
        for (int i = 0; i < int(half * 5); ++i) {
            Rng rng(seed.child("stray", i));
            float x = rng.range(-half, half), y = .09f + .8f * std::pow(rng.uniform(), 2.f), size = rng.range(.035f, .085f);
            stone(pebbles, rng, {x, y, .03f}, size, .35f, mixed(rng));
        }
        MaterialId poly = coating("black_hdpe", {.022f, .022f, .024f}, .03f, .5f);
        Mesh pipe = blank("Underdrain", poly, drain);
        Vec3 mouth{half - 1.3f, .52f, .1f};
        for (int i = 0; i < 40; ++i) {
            float y = mouth.y - .0125f * i;
            float r = i % 2 ? .071f : .078f;
            geom_ops::append_mesh(pipe, geom_ops::make_hollow_cylinder(.066f, r, .0125f, 32, 1, poly, drain),
                                  Mat4::translation({mouth.x, y, mouth.z - .012f * (mouth.y - y)}) * Mat4::rotation_x(kHalfPi));
        }
        add(std::move(pipe));
        Mesh fabric = blank("Filter fabric", coating("geotextile", {.034f, .034f, .036f}, .05f, .92f), cloth);
        fabric.double_sided = true;
        sheet(fabric, int(half * 24), 8, [&](float u, float v) {
            float x = (2 * u - 1) * (half - .05f), ruck = gradient_noise(phase + Vec3{x * 3.2f, 0, 2});
            float rise = tall - .25f + v * (.3f + .035f * ruck);
            return Vec3{x, -depth - .035f - .05f * v * v * (1 + ruck), rise};
        });
        add(std::move(fabric));
    }

    void planting() {
        float cured = saturate(.18f + .7f * dormancy() + .15f * (1 - env.moisture));
        auto lawn = tufts("Turf", 5, 150, .085f, .27f, cured, grass);
        auto rank = tufts("Rank grass", 6, 75, .34f, .07f, saturate(cured + .25f), grass);
        for (int i = 0; i < int((2 * half + 18) * 27 * 15); ++i) {
            Rng rng(seed.child("sward", i));
            float x = rng.range(-half - 9, half + 9), y = rng.range(-14, 13);
            if (walled(x, y, .16f)) continue;
            bool toe_strip = std::abs(x) < half + .15f && y > 0 && y < .95f + .2f * fbm(phase + Vec3{x * .8f, 3, 0}, 3);
            if (toe_strip) continue;
            float patch = fbm(phase + Vec3{x, y, 0} * .9f, 3);
            float crest = std::abs(x) < half && y > -depth - .9f && y < 0 ? .55f : 0;
            float edge = smoothstep(half + 9, half + 4, std::abs(x)) * smoothstep(13, 8, y) * smoothstep(-14, -10, y);
            if (!rng.chance((.95f + .9f * patch - crest) * edge * (1 - .85f * env.burn_severity))) continue;
            sprout(lawn, rng, {x, y, level(x, y)}, rng.range(.7f, 1.25f));
        }
        for (int i = 0; i < int(half * 95); ++i) {
            Rng rng(seed.child("rank", i));
            float x = rng.range(-half - .6f, half + .6f), y, pick = rng.uniform();
            float patch = gradient_noise(phase + Vec3{x * 1.1f, pick < .62f ? 0.f : 9.f, 0});
            if (pick < .62f) y = .88f + .2f * fbm(phase + Vec3{x * .8f, 3, 0}, 3) + .3f * rng.uniform();
            else y = -depth - .1f - .7f * rng.uniform();
            if (!rng.chance((.5f + 1.5f * patch) * (1 - env.burn_severity))) continue;
            sprout(rank, rng, {x, y, level(x, y)}, rng.range(.4f, 1.05f));
        }
        auto brush = scrub("Embankment scrub", 2, 26, .055f, out.register_part("Embankment scrub", "vegetation.shrub"));
        for (int i = 0; i < 12; ++i) {
            Rng rng(seed.child("scrub", i));
            float x = rng.range(-half - 3, half + 3), y = rng.range(-9.5f, -depth - 1.1f), size = rng.range(.35f, .95f);
            if (rng.chance(.6f * env.burn_severity)) continue;
            bush(brush, rng, {x, y, level(x, y) - .03f}, size);
        }
        // Seedlings rooted in silt trapped on the setback.
        for (int i = 0; i < int(half * 3 * (.3f + wear)); ++i) {
            Rng rng(seed.child("volunteer", i));
            float x = rng.range(-half, half), y = -setback + rng.range(.03f, .3f);
            sprout(rank, rng, {x, y, .5f * tall - .07f}, rng.range(.25f, .6f));
        }
    }
};

bool generate(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out = AssetGeometry{};
    out.asset_name = "gabion_wire_retaining_wall";
    out.category = "structure.retaining";
    Gabion g(out, seed, env, params);
    g.earthworks();
    g.stones();
    g.mesh();
    g.drainage();
    g.planting();
    float volume = g.half * g.tall * (2 * g.depth - g.setback);
    g.finish(volume * 1750.);
    out.bounds.expand(Vec3{-g.half - .3f, -2.3f, 0});
    out.bounds.expand(Vec3{g.half + .3f, 1.1f, g.tall + .1f});
    out.terrain_hint.relief_amplitude = .035f;
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("gabion_wire_retaining_wall", "structure.retaining",
                    "Two-tier welded-wire gabion wall packed with fractured stone against a graded embankment", generate)
