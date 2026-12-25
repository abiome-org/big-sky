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

// Frame at p with local +Z along n.
Mat4 facing(Vec3 p, Vec3 n) {
    Basis b = Basis::from_normal(n);
    return Mat4::from_basis(b.tangent, b.bitangent, b.normal, p);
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

struct Station {
    Vec3 origin, right, up;
};

// The road runs along X and the creek flows toward +Y through a structural-plate pipe-arch.
struct Crossing : Site {
    static constexpr float batter = 1.6f, corrugation = .1524f, reach = 27;
    float span, rise, invert = -.75f, crest, shoulder = 4.6f, lane = 3.3f;
    std::vector<Vec2> ring; // Section by equal arc length, counterclockwise in (x, z)
    PartId barrel, collar, slope, creek, bed, rock, road, paint_part, rail, grass, brush;

    Crossing(AssetGeometry& a, Seed s, const EnvState& e, const AssetParams& params) : Site(a, s, e) {
        span = clampf(params.get_float("span", 3.5f), 2, 5);
        rise = span * .643f;
        crest = invert + rise + .85f;
        barrel = out.register_part("Structural plate barrel", "culvert.steel");
        collar = out.register_part("Mitred concrete collar", "culvert.headwall");
        slope = out.register_part("Embankment", "terrain.soil");
        creek = out.register_part("Creek", "water.stream");
        bed = out.register_part("Streambed", "terrain.sediment");
        rock = out.register_part("Cobble and riprap", "terrain.rock");
        road = out.register_part("Asphalt pavement", "road.asphalt");
        paint_part = out.register_part("Lane markings", "road.marking");
        rail = out.register_part("Guardrail", "road.guardrail");
        grass = out.register_part("Sedge and bunchgrass", "vegetation.grass");
        brush = out.register_part("Streamside scrub", "vegetation.shrub");

        // Elliptical crown, tight haunches and a nearly flat invert.
        constexpr int fine = 1600, coarse = 120;
        std::vector<Vec2> raw;
        std::vector<float> run{0};
        for (int i = 0; i <= fine; ++i) {
            float t = kTwoPi * i / fine, c = std::cos(t), sn = std::sin(t), k = 2 / 2.7f;
            Vec2 p = sn >= 0 ? Vec2{.5f * span * c, invert + rise * (.34f + .66f * sn)}
                             : Vec2{.5f * span * std::copysign(std::pow(std::abs(c), k), c),
                                    invert + .34f * rise * (1 - std::pow(-sn, k))};
            if (i) run.push_back(run.back() + length(p - raw.back()));
            raw.push_back(p);
        }
        size_t j = 0;
        for (int i = 0; i < coarse; ++i) {
            float goal = run.back() * i / coarse;
            while (run[j + 1] < goal) ++j;
            float t = (goal - run[j]) / (run[j + 1] - run[j]);
            ring.push_back(raw[j] + (raw[j + 1] - raw[j]) * t);
        }
    }
    Vec2 section(int i) const { return ring[(i + ring.size()) % ring.size()]; }
    Vec2 outward(int i) const {
        Vec2 d = section(i + 1) - section(i - 1);
        return Vec2{d.y, -d.x} / length(d);
    }
    // Half width of the opening at height z, zero above the crown and below the invert.
    float opening(float z) const {
        float t = (z - invert) / rise - .34f;
        if (t > .66f || t < -.34f) return 0;
        return .5f * span * (t > 0 ? std::sqrt(1 - std::pow(t / .66f, 2.f)) : std::pow(1 - std::pow(-t / .34f, 2.7f), 1 / 2.7f));
    }
    // Step bevel: the upper plates follow the fill slope and the lowest stay square.
    float mitre(float z) const { return shoulder + (crest - std::max(z, 0.f)) * batter; }

    float centre(float y) const { return .55f * std::sin(.2f * y) * smoothstep(9, 17, std::abs(y)); }
    float streambed(float x, float y) const {
        Vec3 q = phase + Vec3{x, y, 0};
        float d = x - centre(y);
        float bar = .2f * smoothstep(.1f, 1.6f, d * std::sin(.31f * y + 1.3f));
        return -.47f + bar + .06f * fbm(q * 1.4f, 3) + .025f * gradient_noise(q * 5) - .008f * y;
    }
    float stage(float y) const { return -.355f - .008f * y; }
    float valley(float x, float y) const {
        Vec3 q = phase + Vec3{x, y, 0};
        float half = .5f * span * .84f + .45f * fbm(q * .5f, 3), d = std::abs(x - centre(y)) - half;
        float bank = smoothstep(0, 1.25f, d);
        return lerpf(streambed(x, y), .02f + .12f * fbm(q * .5f, 3) + .03f * gradient_noise(q * 2.4f), bank);
    }
    float fill(float x, float y) const {
        Vec3 q = phase + Vec3{x, y, 0};
        float d = std::abs(y) - shoulder;
        float rough = smoothstep(.2f, 1.5f, d);
        return crest - .02f - std::max(0.f, d) / batter + rough * (.09f * fbm(q * .8f, 3) + .03f * gradient_noise(q * 3));
    }
    float ground(float x, float y) const {
        float a = fill(x, y), b = valley(x, y), k = .12f;
        float h = .5f * (a + b + std::sqrt((a - b) * (a - b) + k * k)) - .5f * k * std::exp(-std::abs(a - b) * 3);
        float edge = std::max(smoothstep(16.5f, 18.5f, std::abs(x)), smoothstep(26.8f, 27.8f, std::abs(y)));
        return edge > 0 ? lerpf(h, grade(x, y) - .07f, edge) : h;
    }
    // Collar footprint and bore projected on the finished slope.
    bool bored(Vec3 p, float margin) const {
        float half = opening(clampf(p.z - margin, invert + .3f, 9));
        return half > 0 && std::abs(p.x) < half + margin && std::abs(p.y) > shoulder && std::abs(p.y) < mitre(0) + .25f;
    }

    void earthworks() {
        auto& h = out.terrain_hint;
        h.relief_amplitude = 0;
        h.slope_deg = 0;
        h.patch_radius = reach + 1;
        h.ground_material = h.accent_material = mat_id(B::MossLichen);
        h.accent_radius = 4;
        h.preferred_camera_dist = 14;
        h.preferred_target_z = .8f;
        cut(Kind::EmbankmentBerm, 0, 0, reach + 4, 3.3f, crest - .22f, 5.3f, B::GravelRoad);
        for (float s : sides) cut(Kind::ChannelTrough, 0, s * (8 + reach) * .5f, .37f * span, .5f * (reach - 8), -.8f, 1.35f, B::DampSoil);
        CutoutVolume bore;
        bore.kind = Kind::TunnelHole;
        bore.radius = 0;
        bore.axis_x = {0, 1, 0};
        bore.axis_y = {-1, 0, 0};
        bore.center = {0, 0, invert + .5f * rise};
        bore.half_extents = {mitre(0) + .3f, .5f * span + .12f, .5f * rise + .1f};
        out.cutouts.push_back(bore);

        Mesh m = blank("Embankment and banks", mineral("bank_turf/ground", B::MossLichen, D::ForestDuff, {.06f, .068f, .037f}, .36f, .32f, 90), slope);
        sheet(m, 320, 400, [&](float u, float v) {
            auto spread = [&](float t, float w) { t = 2 * t - 1; return w * t * (.55f + .45f * t * t); };
            float x = spread(u, 18.5f), y = spread(v, 27.8f);
            return Vec3{x, y, ground(x, y)};
        }, [&](Vec3 p) { return std::abs(p.y) > shoulder - .5f && !bored(p, .16f); });
        paint(m, [&](Vec3 p, Vec3 n) {
            Vec3 q = p + phase;
            float wet = smoothstep(.42f, .02f, p.z - stage(p.y));
            float gravel = smoothstep(.95f, .1f, std::abs(p.y) - shoulder + .5f * fbm(q * 1.7f, 3));
            float cover = smoothstep(.15f, .65f, .66f + .95f * fbm(q * .8f, 4) - .5f * (1 - n.z)) * (1 - wet) * (1 - gravel);
            Vec3 earth = lerp(Vec3{.125f, .094f, .06f}, {.17f, .15f, .122f}, gravel) * (1 + .35f * fbm(q * 5, 3));
            Vec3 turf = lerp(Vec3{.06f, .072f, .032f}, {.15f, .125f, .06f}, .75f * dormancy() + .3f);
            turf = lerp(turf, {.12f, .12f, .075f}, smoothstep(9, 18, std::max(std::abs(p.x), .75f * std::abs(p.y))));
            return Tone{lerp(earth * (1 - .45f * wet), turf * (1 + .3f * fbm(q * 3, 3)), cover), lerpf(.2f, .34f, cover) * (1 - .4f * wet),
                        .2f * wear, .6f * wet};
        });
        add(std::move(m));

        Mesh silt = blank("Culvert bed", mineral("creek_gravel", B::DampSoil, D::SoilGravel, {.09f, .078f, .058f}, .12f, .34f, 46), bed);
        sheet(silt, 50, 300, [&](float u, float v) {
            float y = (2 * v - 1) * (mitre(0) + .7f), x = (2 * u - 1) * (.5f * span - .06f);
            return Vec3{x, y, streambed(x, y) - .02f * smoothstep(mitre(0), mitre(0) + .7f, std::abs(y))};
        });
        paint(silt, [&](Vec3 p, Vec3) {
            float d = smoothstep(.12f, -.05f, p.z - stage(p.y));
            Vec3 c = lerp(Vec3{.15f, .13f, .1f}, {.075f, .068f, .046f}, d) * (1 + .4f * fbm((p + phase) * 3, 3));
            return Tone{c, -1, .1f, .5f * d};
        });
        add(std::move(silt));

        Mesh water = blank("Creek surface", mat_id(B::ShallowWater), creek);
        sheet(water, 70, 700, [&](float u, float v) {
            float y = (2 * v - 1) * 27.6f, d = 2 * u - 1;
            float half = std::abs(y) < mitre(0) ? .5f * span - .07f : lerpf(.5f * span, 2.5f, smoothstep(mitre(0), mitre(0) + 1.5f, std::abs(y)));
            float x = d * half + centre(y);
            Vec3 q = phase + Vec3{x, y, 0};
            float chop = gradient_noise(q * Vec3{4, 9, 1}) + .5f * gradient_noise(q * Vec3{11, 15, 1});
            float riffle = .35f + smoothstep(0, .5f, gradient_noise(q * .5f));
            return Vec3{x, y, stage(y) + .006f * riffle * chop};
        });
        add(std::move(water));
    }

    void plates() {
        MaterialId zinc = coating("weathered_zinc_plate", {.3f, .31f, .31f}, .27f, .45f, .62f);
        MaterialId scale = mineral("invert_corrosion", B::RustedSteel, D::RustedMetal, {.13f, .06f, .03f}, .17f, .2f, 60);
        Mesh m = blank("Corrugated plates", zinc, barrel);
        m.double_sided = true;
        int n = ring.size(), per = 10;
        float far = std::ceil(mitre(0) / corrugation) * corrugation;
        int rows = int(std::lround(2 * far / corrugation)) * per;
        constexpr int plates = 6;
        auto surface = [&](int i, float y) {
            Vec2 p = section(i), o = outward(i);
            float cutoff = mitre(p.y) - .07f;
            y = clampf(y, -cutoff, cutoff);
            // Courses lap like shingles, one plate thickness proud of the next.
            int course = int(std::floor((y + 40) / 2.44f));
            int around = (i + (course % 2 ? n / plates / 2 : 0)) * plates / n;
            float lap = .006f * ((course + around) % 2);
            float wave = .0254f * std::cos(kTwoPi * y / corrugation) + lap;
            return Vec3{p.x + o.x * wave, y, p.y + o.y * wave - .008f * y};
        };
        for (int j = 0; j <= rows; ++j)
            for (int i = 0; i <= n; ++i) m.positions.push_back(surface(i % n, -far + 2 * far * j / rows));
        for (int j = 0; j < rows; ++j)
            for (int i = 0; i < n; ++i) {
                uint32_t a = j * (n + 1) + i, b = a + 1, d = a + n + 1, c = d + 1;
                Vec3 pa = m.positions[a], pb = m.positions[b], pc = m.positions[c], pd = m.positions[d];
                // Front faces look into the bore.
                if (length_sq(cross(pb - pa, pc - pa)) > 1e-13f) m.indices.insert(m.indices.end(), {a, b, c});
                if (length_sq(cross(pc - pa, pd - pa)) > 1e-13f) m.indices.insert(m.indices.end(), {a, c, d});
            }
        geom_ops::compute_normals(m);
        for (int j = 0; j <= rows; ++j) {
            Vec3 &a = m.normals[j * (n + 1)], &b = m.normals[j * (n + 1) + n];
            a = b = length_sq(a + b) > 1e-6f ? normalize(a + b) : Z;
        }
        auto rust = [&](Vec3 p) {
            Vec3 q = p + phase;
            float over = p.z - stage(p.y);
            float line = .12f + .3f * wear + .14f * fbm(q * Vec3{2, 1.2f, 1}, 3);
            float seep = smoothstep(.36f, .62f, gradient_noise({q.y * 2.1f, p.x > 0 ? 3.f : 8.f, q.z * .35f})) * wear;
            return saturate(std::max(smoothstep(line + .07f, line - .05f, over), .75f * seep * smoothstep(1.1f, .1f, over)));
        };
        paint(m, [&](Vec3 p, Vec3 n) {
            Vec3 q = p + phase;
            float r = rust(p), course = value_noise({std::floor((p.y + 40) / 2.44f), std::floor(std::atan2(p.x, p.z - .3f) * 1.4f), 3}) - .5f;
            float spangle = value_noise(q * 60) - .5f, bloom = smoothstep(.1f, .5f, fbm(q * 2.6f, 4));
            Vec3 c = Vec3{.33f, .34f, .338f} * (1 + .22f * course + .12f * spangle + .2f * fbm(q * 5, 3));
            c = lerp(c, {.46f, .455f, .43f}, .35f * bloom * wear);
            // Silt left by high flows lies on the lower half of each corrugation.
            float silt = smoothstep(1.1f, .2f, p.z - stage(p.y)) * (.4f + .6f * smoothstep(-.2f, .4f, fbm(q * 3, 3)));
            c = lerp(c, {.19f, .16f, .12f}, .55f * silt * wear);
            float seam = 1 - smoothstep(.006f, .025f, std::abs(std::remainder(p.y + 40, 2.44f)));
            c *= 1 - .45f * seam;
            Vec3 oxide = lerp(Vec3{.115f, .056f, .029f}, {.056f, .034f, .023f}, saturate(.5f + fbm(q * 7, 3)));
            return Tone{lerp(c, oxide, r), -1, .35f * wear, .4f * smoothstep(.25f, 0, p.z - stage(p.y))};
        });
        for (size_t f = 0; f < m.indices.size(); f += 3) {
            Vec3 p = (m.positions[m.indices[f]] + m.positions[m.indices[f + 1]] + m.positions[m.indices[f + 2]]) / 3;
            m.face_materials.push_back(rust(p) > .5f ? scale : zinc);
        }
        add(std::move(m));

        Mesh rim = blank("Mitred plate edge", zinc, barrel);
        rim.double_sided = true;
        for (float s : sides)
            sheet(rim, n, 1, [&](float u, float v) {
                int i = int(std::lround(u * n)) % n;
                Vec2 o = outward(i);
                return surface(i, s * 99) + Vec3{o.x, 0, o.y} * (.012f * v - .003f) + Vec3{0, s * .001f, 0};
            });
        add(std::move(rim));

        // Paired high-strength bolts through every crest and valley of the longitudinal laps.
        Mesh nut = geom_ops::make_cylinder(.0155f, .0145f, .016f, 6, 1, zinc, barrel);
        geom_ops::append_mesh(nut, geom_ops::make_cylinder(.021f, .021f, .004f, 14, 1, zinc, barrel));
        geom_ops::append_mesh(nut, geom_ops::make_cylinder(.0085f, .0085f, .027f, 8, 1, zinc, barrel));
        nut.name = "Plate bolt";
        uint32_t bolt = stock(std::move(nut));
        int step = int(2 * far / (corrugation * .5f));
        for (int j = 0; j < step; ++j) {
            float y = -far + corrugation * .5f * j;
            int course = int(std::floor((y + 40) / 2.44f));
            for (int k = 0; k < plates; ++k) {
                int seam = (k * n / plates + (course % 2 ? n / plates / 2 : 0)) % n;
                for (int side : {-1, 1}) {
                    int i = (seam + side + n) % n;
                    if (std::abs(y) > mitre(section(i).y) - .03f) continue;
                    Vec3 p = surface(i, y);
                    if (p.z < streambed(p.x, y) + .02f) continue;
                    Vec2 o = outward(i);
                    float r = rust(p);
                    place(bolt, facing(p, {-o.x, 0, -o.y}), lerp(Vec3(.85f), {.55f, .26f, .13f}, std::max(r, .55f * wear * value_noise(p * 31))));
                }
            }
        }
    }

    void collars() {
        MaterialId cement = mineral("collar_concrete", B::WeatheredConcrete, D::LimeMortar, {.24f, .225f, .19f}, .27f, .16f, 50);
        int n = ring.size();
        for (float s : sides) {
            Mesh m = blank("Mitred collar", cement, collar);
            auto frame = [&](int i) {
                Vec2 p = section(i), o = outward(i);
                float tilt = smoothstep(-.12f, .12f, p.y);
                Vec3 face = normalize(Vec3{0, s, tilt * batter});
                return Station{{p.x, s * mitre(p.y), p.y - .008f * s * mitre(p.y)}, normalize(Vec3{o.x, 0, o.y} - face * dot(Vec3{o.x, 0, o.y}, face)), face};
            };
            // Section: right is away from the bore, up is out of the slope.
            std::vector<Vec2> q{{.02f, -.3f}, {.46f, -.3f}, {.46f, .075f}, {.435f, .1f}, {.045f, .1f}, {.02f, .075f}};
            std::vector<Vec2> fine;
            for (size_t k = 0; k < q.size(); ++k) {
                Vec2 a = q[k], b = q[(k + 1) % q.size()];
                int cuts = std::max(1, int(length(b - a) / .05f));
                for (int c = 0; c < cuts; ++c) fine.push_back(a + (b - a) * (float(c) / cuts));
            }
            for (int k = 0; k < int(fine.size()); ++k) {
                sheet(m, 1, 3 * n, [&](float u, float v) {
                    float t = v * n;
                    int i = std::min(int(t), n - 1);
                    Station a = frame(i), b = frame(i + 1);
                    float f = t - i;
                    Vec2 e = fine[(k + (u > 0)) % fine.size()];
                    Vec3 p = lerp(a.origin, b.origin, f) + lerp(a.right, b.right, f) * e.x + lerp(a.up, b.up, f) * e.y;
                    float spall = wear * smoothstep(.34f, .6f, gradient_noise(phase + p * 4.5f)) * (e.y > .05f);
                    return p - lerp(a.up, b.up, f) * (.03f * spall + .004f * fbm(phase + p * 6, 3));
                });
            }
            if (s < 0) for (size_t f = 0; f < m.indices.size(); f += 3) std::swap(m.indices[f + 1], m.indices[f + 2]);
            paint(m, [&](Vec3 p, Vec3) {
                Tone t = cast(p, std::atan2(p.x, p.z - .2f) * 1.9f + 7, 1.1f * std::max(0.f, invert + rise + .3f - p.z), p.z - stage(p.y), 1.9f, 9);
                float algae = smoothstep(.4f, .02f, p.z - stage(p.y) + .2f * fbm((p + phase) * 4, 3));
                t.rgb = lerp(t.rgb, {.055f, .062f, .032f}, .8f * algae);
                t.damp += .5f * algae;
                return t;
            });
            add(std::move(m));
        }
    }

    float camber(float y) const { return crest + .05f + .02f * (lane - std::abs(y)); }
    void pavement() {
        Mesh m = blank("Asphalt", mineral("chip_asphalt", B::AsphaltWeathered, D::AsphaltPaving, {.07f, .067f, .062f}, .09f, .2f, 26), road);
        auto ragged = [&](float x) { return lane + .28f + .035f * fbm(phase + Vec3{x * 1.6f, 0, 0}, 3); };
        sheet(m, 460, 64, [&](float u, float v) {
            float x = (2 * u - 1) * reach, y = (2 * v - 1) * ragged(x);
            float lip = smoothstep(ragged(x) - .05f, ragged(x), std::abs(y));
            return Vec3{x, y, camber(y) - .055f * lip};
        });
        paint(m, [&](Vec3 p, Vec3) {
            Tone t = asphalt(p, std::abs(p.y) - .5f * lane);
            float dust = smoothstep(lane - .15f, lane + .3f, std::abs(p.y) + .2f * fbm((p + phase) * 2, 3));
            t.rgb = lerp(t.rgb, {.14f, .125f, .1f}, .7f * dust);
            return t;
        });
        add(std::move(m));
        Mesh verge = blank("Gravel shoulder", mineral("shoulder_gravel/ground", B::GravelRoad, D::SoilGravel, {.17f, .15f, .12f}, .21f, .4f, 34), slope);
        for (float s : sides)
            sheet(verge, 420, 14, [&](float u, float v) {
                float x = (2 * u - 1) * reach * s, y = s * lerpf(lane + .1f, shoulder + 1.3f, v);
                float d = std::max(0.f, std::abs(y) - shoulder);
                float side = std::abs(x) > 16 ? .04f : -.12f * smoothstep(.1f, .6f, d);
                return Vec3{x, y, crest + .02f - .03f * v - d / batter + side + .012f * fbm(phase + Vec3{x, y, 0} * 4, 3)};
            });
        paint(verge, [&](Vec3 p, Vec3) {
            return Tone{Vec3{.165f, .147f, .118f} * (1 + .35f * fbm((p + phase) * 2.2f, 4)), -1, .2f * wear};
        });
        add(std::move(verge));

        MaterialId white = mineral("edge_line", B::AsphaltWeathered, D::AsphaltPaving, {.5f, .49f, .45f}, .5f, .1f, 26);
        MaterialId yellow = mineral("centre_line", B::AsphaltWeathered, D::AsphaltPaving, {.52f, .31f, .035f}, .5f, .1f, 26);
        auto stripe = [&](MaterialId mat, Vec3 rgb, float y0) {
            Mesh line = blank("Lane line", mat, paint_part);
            sheet(line, 900, 4, [&](float u, float v) {
                float x = (2 * u - 1) * reach, y = y0 + (v - .5f) * .1f;
                return Vec3{x, y, camber(y) + .0035f};
            });
            paint(line, [&](Vec3 p, Vec3) {
                float lost = wear * smoothstep(.05f, .5f, gradient_noise((p + phase) * 2.3f) + .7f * gradient_noise((p + phase) * 24));
                return Tone{lerp(rgb, {.09f, .085f, .078f}, .85f * lost)};
            });
            add(std::move(line));
        };
        for (float s : sides) {
            stripe(white, {.48f, .47f, .43f}, s * (lane - .02f));
            stripe(yellow, {.5f, .29f, .035f}, s * .1f);
        }
    }

    void guardrails() {
        MaterialId zinc = coating("rail_zinc", {.36f, .37f, .375f}, .28f, .42f, .7f);
        MaterialId band = coating("reflector", {.6f, .33f, .02f}, .5f, .3f), black = coating("marker_black", {.02f, .02f, .02f}, .03f, .5f);
        constexpr float pitch = 1.905f, extent = 5.5f * pitch;
        for (float s : sides) {
            Mesh beam = blank("W-beam", zinc, rail), post = blank("Steel posts and blocks", zinc, rail);
            beam.double_sided = true;
            auto line = [&](float x) { return s * (4.02f + .75f * smoothstep(extent - 2.4f, extent + 1.2f, std::abs(x))); };
            auto high = [&](float x) { return crest + .62f - .5f * smoothstep(extent - 1.6f, extent + 1.6f, std::abs(x)); };
            sheet(beam, 220, 20, [&](float u, float v) {
                float x = (2 * u - 1) * (extent + 1.6f), h = (v - .5f) * .31f;
                float fold = .04f * (1 - std::cos(2 * kTwoPi * v)), lap = .004f * (int(std::floor(x / (2 * pitch) + 90)) % 2);
                return Vec3{x, line(x) - s * (fold + lap), high(x) + h};
            });
            add(std::move(beam));
            for (int i = -5; i <= 5; ++i) {
                Rng rng(seed.child("post", (i + 5) * 2 + (s > 0)));
                float x = pitch * i, lean = rng.range(-.02f, .035f) * s;
                Mat4 f = Mat4::translation({x, line(x) + s * .21f, crest - .05f}) * Mat4::rotation_x(-lean);
                for (float k : sides) box(post, {0, k * .05f, 0}, {.1f, .009f, 1.62f}, .001f, zinc, rail, f);
                box(post, {0, 0, 0}, {.007f, .1f, 1.62f}, 0, zinc, rail, f);
                box(post, {0, -s * .105f, .68f}, {.1f, .11f, .34f}, .006f, black, rail, f);
                for (float k : sides) {
                    Vec3 b{x + k * .0f, line(x) - s * .012f, high(x) + k * .0f};
                    geom_ops::append_mesh(post, geom_ops::make_cylinder(.017f, .013f, .012f, 12, 1, zinc, rail), facing(b, {0, -s, 0}));
                }
                if (i % 2 == 0) box(post, {0, -s * .02f, .86f}, {.09f, .012f, .1f}, .003f, band, rail, f);
            }
            // Object markers flag the end of the barrel for mowing crews.
            for (float k : sides) {
                Vec3 p{k * (.5f * span + .85f), s * (shoulder + 1.35f), 0};
                p.z = ground(p.x, p.y);
                box(post, p + Z * .55f, {.055f, .012f, 1.6f}, .002f, zinc, rail);
                box(post, p + Vec3{0, s * .012f, 1.1f}, {.15f, .006f, .5f}, .002f, band, rail);
                for (int j = 0; j < 3; ++j)
                    box(post, {0, 0, 0}, {.17f, .003f, .06f}, 0, black, rail,
                        Mat4::translation(p + Vec3{0, s * .0165f, .95f + .15f * j}) * Mat4::rotation_y(k * s * .6f));
            }
            add(std::move(post));
        }
    }

    void stones() {
        MaterialId hard = mineral("creek_cobble", B::SierraGranite, D::GraniteMineral, {.2f, .188f, .165f}, .24f, .2f, 80);
        MaterialId armour = mineral("riprap_granite", B::SierraGranite, D::GraniteMineral, {.235f, .225f, .205f}, .265f, .24f, 80);
        auto round = quarry("Cobble", 12, 3, 6, hard, rock);
        auto broken = quarry("Riprap", 12, 4, 26, armour, rock);
        auto wet = [&](Vec3 p) { return saturate(1 - (p.z - stage(p.y)) * 5); };
        for (int i = 0; i < 12000; ++i) {
            Rng rng(seed.child("cobble", i));
            float y = rng.range(-22, 22);
            bool inside = std::abs(y) < mitre(0) + .3f;
            float half = inside ? opening(-.4f) - .1f : 2.0f, x = rng.range(-half, half) + centre(y);
            float t = rng.uniform(), size = .016f + .125f * std::pow(t, 4.5f);
            float z = inside ? streambed(x, y) : ground(x, y);
            if (z > stage(y) + .3f) continue;
            Vec3 p{x, y, z};
            float damp = wet(p);
            stone(round, rng, p, size, .42f, mixed(rng) * lerp(Vec3(1), {.62f, .6f, .5f}, damp), .55f * damp);
        }
        // Keyed riprap flanks both mouths and thins out along the banks.
        for (int i = 0; i < 1500; ++i) {
            Rng rng(seed.child("armour", i));
            float s = rng.chance(.5f) ? 1.f : -1.f, k = rng.chance(.5f) ? 1.f : -1.f;
            float d = 6 * std::pow(rng.uniform(), 1.5f) - 1.9f, off = std::pow(rng.uniform(), 1.4f) * 1.9f;
            float y = s * (mitre(0) + d);
            Vec3 at{0, y, ground(k * (.5f * span + .6f), y)};
            float base = d < .3f ? opening(clampf(at.z, invert + .3f, invert + rise)) + .52f : 1.0f + .12f * d;
            float x = k * (base + off) + centre(y);
            float size = .08f + .23f * std::pow(rng.uniform(), 1.3f) * (1 - .1f * std::max(0.f, d));
            Vec3 p{x, y, ground(x, y)};
            if (bored(p, .42f + .55f * size)) continue;
            stone(broken, rng, p, size, .3f, mixed(rng) * .95f, .5f * wet(p));
        }
    }

    void planting() {
        float cured = saturate(.24f + .65f * dormancy() + .15f * (1 - env.moisture));
        auto turf = tufts("Bunchgrass", 6, 130, .2f, .24f, cured, grass);
        auto sedge = tufts("Sedge", 6, 95, .55f, .09f, saturate(cured - .12f), grass);
        for (int i = 0; i < 30000; ++i) {
            Rng rng(seed.child("sward", i));
            float x = rng.range(-24, 24), y = rng.range(-26, 26), d = std::abs(y) - shoulder;
            if (d < .25f) continue;
            Vec3 p{x, y, ground(x, y)};
            if (bored(p, .62f)) continue;
            float above = p.z - stage(y), patch = fbm(phase + p * .9f, 3);
            if (above < .08f) continue;
            float edge = smoothstep(24, 8, std::abs(x)) * smoothstep(27, 10, std::abs(y));
            if (!rng.chance((.8f * smoothstep(.1f, 1.2f, d) + 1.1f * patch) * edge * (1 - .85f * env.burn_severity))) continue;
            if (above < .5f && rng.chance(.55f)) sprout(sedge, rng, p, rng.range(.5f, 1.15f));
            else sprout(turf, rng, p, rng.range(.55f, 1.15f));
        }
        auto willow = scrub("Bank scrub", 3, 30, .062f, brush);
        for (int i = 0; i < 46; ++i) {
            Rng rng(seed.child("scrub", i));
            float s = rng.chance(.5f) ? 1.f : -1.f, k = rng.chance(.5f) ? 1.f : -1.f;
            float y = s * rng.range(7.2f, 17), x = k * rng.range(2.7f, 15);
            if (rng.chance(.6f * env.burn_severity)) continue;
            // Keep the approach to the outlet open.
            if (std::abs(x) < 4.4f && std::abs(y) < 11) continue;
            float size = rng.range(.45f, 1.25f);
            bush(willow, rng, {x, y, ground(x, y) - .04f}, size);
        }
    }
};

bool generate(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out = AssetGeometry{};
    out.asset_name = "corrugated_steel_arch_culvert";
    out.category = "structure.infrastructure";
    Crossing c(out, seed, env, params);
    c.earthworks();
    c.plates();
    c.collars();
    c.pavement();
    c.guardrails();
    c.stones();
    c.planting();
    // Plate at 58 kg/m2, two collars and the pavement above the barrel.
    double plate = 58. * 2.62 * c.span * 2 * c.mitre(0), cast_collar = 2 * 2400. * .42 * .4 * 2.9 * c.span;
    c.finish(plate + cast_collar);
    out.bounds.expand(Vec3{-.5f * c.span - 3.2f, -c.mitre(0) - .3f, -.5f});
    out.bounds.expand(Vec3{.5f * c.span + 3.2f, c.mitre(0) + .3f, c.crest + .8f});
    out.terrain_hint.relief_amplitude = .04f;
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("corrugated_steel_arch_culvert", "structure.infrastructure",
                    "Bolted corrugated plate pipe-arch carrying a creek under a two-lane road embankment", generate)
