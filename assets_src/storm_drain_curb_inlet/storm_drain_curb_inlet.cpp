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
    // Five by seven sign lettering, rows top to bottom. Horizontal runs become single bars.
    static std::array<uint8_t, 7> glyph(char c) {
        switch (c) {
        case 'A': return {14, 17, 17, 31, 17, 17, 17};
        case 'C': return {14, 17, 16, 16, 16, 17, 14};
        case 'D': return {30, 17, 17, 17, 17, 17, 30};
        case 'E': return {31, 16, 16, 30, 16, 16, 31};
        case 'K': return {17, 18, 20, 24, 20, 18, 17};
        case 'M': return {17, 27, 21, 21, 17, 17, 17};
        case 'N': return {17, 25, 21, 19, 17, 17, 17};
        case 'O': return {14, 17, 17, 17, 17, 17, 14};
        case 'P': return {30, 17, 17, 30, 16, 16, 16};
        case 'R': return {30, 17, 17, 30, 20, 18, 17};
        case 'S': return {15, 16, 16, 14, 1, 1, 30};
        case 'T': return {31, 4, 4, 4, 4, 4, 4};
        case 'U': return {17, 17, 17, 17, 17, 17, 14};
        case 'W': return {17, 17, 17, 21, 21, 27, 17};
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

// The curb face lies on y = 0 with the street on +Y. The gutter falls toward the inlet from
// both ends, and more runoff arrives from -X.
struct Inlet : Site {
    static constexpr float walk = .152f, pan_width = .45f, lip = .036f, throat = .74f, back = -1.75f, street = 2.f;
    static constexpr float grate_x = .5f, grate_y0 = .035f, grate_y1 = .425f, pit = -1.28f;
    float half;
    PartId curb, gutter, sidewalk, pavement, iron, basin, water, litter, silt, grass;
    MaterialId cement, cast_iron;

    Inlet(AssetGeometry& a, Seed s, const EnvState& e, const AssetParams& params) : Site(a, s, e) {
        half = .5f * clampf(params.get_float("length", 4.5f), 3, 9);
        curb = out.register_part("Curb", "road.curb");
        gutter = out.register_part("Gutter pan", "road.gutter");
        sidewalk = out.register_part("Sidewalk", "road.sidewalk");
        pavement = out.register_part("Pavement edge", "road.asphalt");
        // Pavement shading reserves the fifth part for tile roads.
        out.register_part("Subgrade", "terrain.soil");
        iron = out.register_part("Grate, hood and lid", "drainage.grate");
        basin = out.register_part("Catch basin", "drainage.catch_basin");
        water = out.register_part("Gutter flow", "water.runoff");
        litter = out.register_part("Leaves and twigs", "vegetation.litter");
        silt = out.register_part("Grit", "terrain.sediment");
        grass = out.register_part("Verge grass", "vegetation.grass");
        cement = mineral("street_concrete", B::WeatheredConcrete, D::LimeMortar, {.25f, .235f, .2f}, .28f, .13f, 70);
        cast_iron = coating("cast_iron", {.062f, .052f, .045f}, .08f, .5f, .55f);
    }

    float sump(float x) const { return .042f * smoothstep(1.35f, .55f, std::abs(x)) - .004f * std::max(0.f, std::abs(x) - .6f); }
    float pan(float x, float y) const {
        float t = clampf(y / pan_width, 0, 1);
        return lip * t - sump(x) * (1 - t * t);
    }
    float road(float x, float y) const {
        Vec3 q = phase + Vec3{x, y, 0};
        return lip + .004f * (y - pan_width) + .0045f * fbm(q * 1.7f, 3);
    }
    float surface(float x, float y) const {
        if (y < 0) return y < back ? walk - .012f : walk;
        return y < pan_width ? pan(x, y) : road(x, y);
    }
    bool grated(float x, float y, float m = 0) const {
        return std::abs(x) < grate_x + m && y > grate_y0 - m && y < grate_y1 + m;
    }

    void earthworks() {
        auto& h = out.terrain_hint;
        h.relief_amplitude = 0;
        h.slope_deg = 0;
        h.patch_radius = half + 10;
        h.ground_material = h.accent_material = mat_id(B::MossLichen);
        h.accent_radius = 0;
        h.scatter_grass = false;
        h.preferred_camera_dist = 5;
        h.preferred_target_z = .05f;
        // Approach grading lets the section meet a street, a walk and a lawn at their own levels.
        float run = half + 7;
        cut(Kind::FlattenPad, 0, back - 4, run, 4, walk - .015f, 2.2f, B::MossLichen);
        cut(Kind::FlattenPad, 0, 4.6f, run, 4.55f, lip - .001f, .06f, B::AsphaltWeathered);
        cut(Kind::FlattenPad, 0, .23f, run, .22f, -.016f, .06f, B::LimeMortar);
        cut(Kind::FlattenPad, 0, .5f * back, run, -.5f * back, walk - .008f, .03f, B::LimeMortar);
        cut(Kind::ChannelTrough, 0, .5f * (street + back), half - .4f, .5f * (street - back) - .4f, -.4f, .12f, B::DampSoil);
        cut(Kind::ChannelTrough, 0, -.17f, .84f, .68f, pit - .3f, .05f, B::DampSoil);
    }

    // Grime, gum, rust drips and tyre scrub shared by the flatwork. Edge is metres to the nearest joint.
    Tone flatwork(Vec3 p, float edge) const {
        Vec3 q = p + phase;
        float slab = value_noise({std::floor(p.x / 1.02f), p.y < -1 ? 2.f : 7.f, phase.x}) - .5f;
        float cloud = fbm(q * 1.4f, 4), fine = fbm(q * 13, 3), sand = value_noise(q * 210) - .5f;
        Vec3 c = lerp(Vec3{.27f, .252f, .216f}, {.172f, .158f, .13f}, .8f * wear);
        c *= 1 + .16f * slab + .26f * cloud + .14f * fine + .3f * sand;
        c = lerp(c, {.075f, .068f, .054f}, .7f * smoothstep(.028f, .002f, edge));
        Vec2 spot = worley_noise({q.x * 3.1f, q.y * 3.1f, 4});
        c = lerp(c, {.052f, .05f, .046f}, .7f * wear * (1 - smoothstep(.05f, .075f, spot.x)));
        float stain = smoothstep(.16f, .48f, fbm(q * Vec3{1.1f, 2.3f, 1} + Vec3(9), 4));
        c = lerp(c, {.105f, .092f, .068f}, .75f * wear * stain);
        // Shrinkage cracks follow a noise contour and die out within a panel.
        float crack = (1 - smoothstep(.002f, .016f, std::abs(fbm(q * .85f + Vec3(3), 4)))) * smoothstep(0, .3f, gradient_noise(q * 1.1f + Vec3(8)));
        c = lerp(c, {.05f, .045f, .036f}, .8f * wear * crack);
        c = lerp(c, {.3f, .27f, .22f}, .8f * smoothstep(half - .45f, half, std::abs(p.x)));
        return {c, -1, .25f * wear};
    }
    void chip(Mesh& m, float depth) {
        geom_ops::compute_normals(m);
        for (size_t i = 0; i < m.positions.size(); ++i) {
            Vec3 q = m.positions[i] + phase;
            float bite = smoothstep(.36f, .62f, gradient_noise(q * 9) + .35f * gradient_noise(q * 31));
            m.positions[i] -= m.normals[i] * (depth * wear * bite + .0011f * fbm(q * 22, 2));
        }
        geom_ops::compute_normals(m);
    }

    void curbs() {
        Mesh m = blank("Curb", cement, curb);
        // Battered face, rounded nose and a level top.
        std::vector<Vec2> profile{{.004f, -.2f}, {.004f, -.05f}, {-.004f, .05f}, {-.012f, .12f}};
        for (int i = 1; i <= 6; ++i) {
            float a = kHalfPi * i / 6;
            profile.push_back({-.012f - .024f * (1 - std::cos(a)), .128f + .024f * std::sin(a)});
        }
        profile.insert(profile.end(), {{-.148f, walk}, {-.15f, .148f}, {-.15f, -.2f}});
        std::reverse(profile.begin(), profile.end());
        std::vector<float> joints{throat + .215f, .5f * (throat + .215f + half), half};
        for (float s : sides)
            for (size_t k = 0; k + 1 < joints.size(); ++k) {
                float a = s * (joints[k] + .004f), b = s * (joints[k + 1] - (k + 2 == joints.size() ? 0 : .004f));
                if (a > b) std::swap(a, b);
                std::vector<Station> path;
                for (int i = 0; i <= 40; ++i) path.push_back({{lerpf(a, b, i / 40.f), 0, 0}, {0, 1, 0}, Z});
                loft(m, profile, path);
            }
        refine(m, .022f);
        chip(m, .005f);
        paint(m, [&](Vec3 p, Vec3 n) {
            Tone t = flatwork(p, .2f);
            Vec3 q = p + phase;
            float foot = p.z - pan(p.x, 0);
            float tide = smoothstep(.085f, .01f, foot + .035f * fbm(q * 6, 3)), scuff = smoothstep(.1f, .5f, gradient_noise(q * Vec3{2, 9, 34}));
            t.rgb = lerp(t.rgb, {.062f, .054f, .04f}, .72f * tide * (.5f + .5f * wear));
            t.rgb = lerp(t.rgb, {.07f, .068f, .065f}, .5f * wear * scuff * smoothstep(.5f, .9f, n.y));
            t.damp = .35f * tide;
            return t;
        });
        add(std::move(m));

        Mesh g = blank("Gutter pan", cement, gutter);
        sheet(g, int(half * 220), 48, [&](float u, float v) {
            float x = (2 * u - 1) * half, y = lerpf(-.06f, pan_width, v);
            Vec3 q = phase + Vec3{x, y, 0};
            float joint = 1 - smoothstep(.003f, .009f, std::abs(std::remainder(x - .95f, 1.9f)));
            return Vec3{x, y, pan(x, y) - .006f * joint + .0013f * fbm(q * 9, 3) - .02f * smoothstep(-.03f, -.06f, y)};
        }, [&](Vec3 p) { return !grated(p.x, p.y, .012f) && !(std::abs(p.x) < throat && p.y < -.001f); });
        paint(g, [&](Vec3 p, Vec3) {
            Tone t = flatwork(p, std::min(std::abs(std::remainder(p.x - .95f, 1.9f)), pan_width - p.y));
            Vec3 q = p + phase;
            // Runoff keeps the flowline dark and drops sand along its margins.
            float reach = p.x < 0 ? .2f : .1f, line = p.y + .05f * fbm(q * Vec3{1.3f, 4, 1}, 3);
            float wet = smoothstep(reach + .05f, reach - .03f, line), sand = smoothstep(reach + .22f, reach + .02f, line) * (1 - wet);
            sand *= smoothstep(-.25f, .3f, fbm(q * 2.1f, 3));
            t.rgb = lerp(t.rgb, Vec3{.13f, .1f, .064f} * (1 + .4f * gradient_noise(q * 60)), .75f * sand);
            t.rgb = lerp(t.rgb, {.042f, .036f, .027f}, .88f * wet);
            float iron_bleed = smoothstep(.16f, .02f, std::max(std::abs(p.x) - grate_x, grate_y0 - p.y)) * smoothstep(-.1f, .4f, fbm(q * 7, 3));
            t.rgb = lerp(t.rgb, {.12f, .062f, .03f}, .5f * wear * iron_bleed);
            t.damp = .9f * wet;
            return t;
        });
        add(std::move(g));
    }

    void walks() {
        Mesh m = blank("Sidewalk panels", cement, sidewalk);
        struct Panel {
            float x0, x1, y0, y1;
        };
        std::vector<Panel> panels{{-1, 0, back, -1.06f}, {0, 1, back, -1.06f}, {-1, 1, -1.06f, -.075f}};
        for (float s : sides) {
            int n = std::max(1, int(std::lround((half - 1) / 1.35f)));
            for (int i = 0; i < n; ++i) {
                float a = s * lerpf(1, half, float(i) / n), b = s * lerpf(1, half, float(i + 1) / n);
                panels.push_back({std::min(a, b), std::max(a, b), back, -.15f});
            }
        }
        for (size_t i = 0; i < panels.size(); ++i) {
            Rng rng(seed.child("panel", i));
            Panel q = panels[i];
            float settle = rng.range(-.004f, .001f), tilt = rng.range(-.0022f, .0022f) * wear;
            Vec3 size{q.x1 - q.x0 - .007f, q.y1 - q.y0 - .007f, .11f};
            box(m, {}, size, .0016f, cement, sidewalk,
                Mat4::translation({.5f * (q.x0 + q.x1), .5f * (q.y0 + q.y1), walk - .055f + settle}) * Mat4::rotation_y(tilt));
        }
        refine(m, .03f);
        chip(m, .006f);
        paint(m, [&](Vec3 p, Vec3 n) {
            float edge = 1;
            for (Panel q : panels)
                if (p.x > q.x0 - .01f && p.x < q.x1 + .01f && p.y > q.y0 - .01f && p.y < q.y1 + .01f)
                    edge = std::min({p.x - q.x0, q.x1 - p.x, p.y - q.y0, q.y1 - p.y});
            Tone t = flatwork(p, n.z > .8f ? edge : 0);
            // Transverse broom strokes stop short of the tooled margin.
            t.rgb *= 1 + .09f * gradient_noise((p + phase) * Vec3{160, 5, 1}) * smoothstep(.05f, .08f, edge);
            float ring = std::hypot(p.x, p.y + .58f);
            t.rgb = lerp(t.rgb, {.13f, .07f, .036f}, .45f * wear * smoothstep(.46f, .3f, ring + .08f * fbm((p + phase) * 6, 3)));
            return t;
        });
        add(std::move(m));
        // Bedding visible in the open joints.
        Mesh bed = blank("Joint bedding", mineral("joint_silt", B::DampSoil, D::SoilGravel, {.055f, .046f, .033f}, .09f, .3f, 60), silt);
        for (float s : sides) {
            float w = half - throat - .19f;
            box(bed, {s * (throat + .19f + .5f * w), -.095f, .04f}, {w, .1f, .16f}, 0, bed.default_material, silt);
            box(bed, {s * .5f * (.77f + half), .5f * (back - .02f), .07f}, {half - .77f, -.02f - back, .1f}, 0, bed.default_material, silt);
        }
        box(bed, {0, pan_width + .008f, lip - .03f}, {2 * half, .035f, .05f}, 0, bed.default_material, silt);
        box(bed, {0, .5f * (back - 1.02f), .07f}, {2.02f, -1.02f - back, .1f}, 0, bed.default_material, silt);
        add(std::move(bed));
    }

    void asphalt_edge() {
        Mesh m = blank("Pavement edge", mineral("street_asphalt", B::AsphaltWeathered, D::AsphaltPaving, {.062f, .06f, .057f}, .083f, .2f, 40), pavement);
        auto fissure = [&](Vec3 p) {
            Vec3 q = p + phase;
            float path = 1.02f + .12f * std::sin(1.3f * p.x) + .1f * fbm(Vec3{p.x * 1.6f, 2, phase.y}, 4);
            float along = std::abs(p.y - path), span = smoothstep(-.35f, .1f, gradient_noise({p.x * .8f, 4, phase.x}));
            Vec2 cell = worley_noise(Vec3{q.x * 6, q.y * 6, 1} + Vec3(.25f * gradient_noise(q * 9)));
            float block = (cell.y - cell.x) / 6, tired = smoothstep(.1f, .36f, fbm(q * 1.1f + Vec3(4), 3) + .35f * smoothstep(.8f, .5f, p.y));
            return wear * std::max((1 - smoothstep(.002f, .012f, along)) * span, (1 - smoothstep(.001f, .011f, block)) * tired);
        };
        sheet(m, int(half * 178), 128, [&](float u, float v) {
            float x = (2 * u - 1) * half;
            float seam = pan_width + .004f + .012f * wear * std::max(0.f, fbm(phase + Vec3{x * 7, 0, 0}, 3));
            float y = lerpf(seam, street, v);
            Vec3 p{x, y, 0}, q = p + phase;
            float drop = .008f * fissure(p) + .012f * smoothstep(.022f, 0, y - seam) + .018f * std::max(smoothstep(street - .05f, street, y), smoothstep(half - .04f, half, std::abs(x)));
            return Vec3{x, y, road(x, y) - drop + .0016f * gradient_noise(q * 55)};
        });
        paint(m, [&](Vec3 p, Vec3) {
            Tone t = asphalt(p, 1.7f - p.y);
            Vec3 q = p + phase;
            float stone_top = smoothstep(.3f, .62f, value_noise(q * 150));
            t.rgb = lerp(t.rgb, {.15f, .143f, .128f}, .38f * wear * stone_top);
            float crack = fissure(p), dust = smoothstep(.34f, 0, p.y - pan_width + .22f * fbm(q * 2.4f, 3));
            t.rgb = lerp(t.rgb, {.13f, .108f, .078f}, .6f * dust);
            t.rgb = lerp(t.rgb, {.017f, .016f, .015f}, .9f * crack);
            float drip = smoothstep(.2f, .5f, fbm(q * 1.9f + Vec3(13), 4)) * smoothstep(.8f, 1.3f, p.y);
            t.rgb *= 1 - .45f * drip * wear;
            // Feather into the adjoining street surface.
            float inner = std::min(half - std::abs(p.x), street - p.y) + .08f * fbm(q * 3, 3);
            t.rgb = lerp({.06f, .059f, .057f}, t.rgb, smoothstep(0, .4f, inner));
            return t;
        });
        add(std::move(m));
    }

    // Gravity throat and precast sump. The open bore is lined so light falls off with depth.
    void catch_basin() {
        Mesh m = blank("Catch basin lining", cement, basin);
        float x = throat, y0 = -.74f, y1 = .44f, top = -.045f;
        auto panel = [&](Vec3 o, Vec3 u, Vec3 v) {
            sheet(m, int(length(u) / .03f), int(length(v) / .03f), [&](float a, float b) {
                Vec3 p = o + u * a + v * b;
                return p + normalize(cross(u, v)) * (.004f * fbm((p + phase) * 7, 3));
            });
        };
        Vec3 up{0, 0, top - pit};
        panel({-x, y1, pit}, {0, y0 - y1, 0}, up);
        panel({x, y0, pit}, {0, y1 - y0, 0}, up);
        panel({x, y1, pit}, {-2 * x, 0, 0}, up);
        // The back wall continues up to the lid behind the throat.
        panel({-x, y0, pit}, {2 * x, 0, 0}, {0, 0, .05f - pit});
        for (float s : sides) {
            Vec3 a{s * x, s > 0 ? y0 : -.005f, top};
            panel(a, {0, s > 0 ? -y0 - .005f : y0 + .005f, 0}, {0, 0, .1f});
        }
        panel({-x, y0, .045f}, {0, -y0, 0}, {2 * x, 0, 0});
        panel({-x, y0, pit}, {2 * x, 0, 0}, {0, y1 - y0, 0});
        paint(m, [&](Vec3 p, Vec3 n) {
            Vec3 q = p + phase;
            float run = smoothstep(-.1f, .5f, gradient_noise({(q.x + q.y) * 8, q.z * .8f, 3}));
            Vec3 c = Vec3{.17f, .155f, .125f} * (1 + .3f * fbm(q * 3, 4));
            c = lerp(c, {.045f, .04f, .03f}, .75f * run);
            c = lerp(c, {.03f, .034f, .02f}, smoothstep(-.6f, -1.1f, p.z + .1f * fbm(q * 4, 3)));
            if (n.z > .5f) c = {.045f, .036f, .025f};
            return Tone{c, -1, .5f * wear, .5f * run};
        });
        add(std::move(m));
        Mesh pipe = blank("Outlet pipe", cement, basin);
        geom_ops::append_mesh(pipe, geom_ops::make_hollow_cylinder(.15f, .185f, .06f, 48, 1, cement, basin),
                              Mat4::translation({-x - .012f, -.2f, -.82f}) * Mat4::rotation_y(kHalfPi));
        geom_ops::append_mesh(pipe, geom_ops::make_cylinder(.15f, .15f, .004f, 48, 1, mat_id(B::DarkInterior), basin),
                              Mat4::translation({-x + .008f, -.2f, -.82f}) * Mat4::rotation_y(kHalfPi));
        add(std::move(pipe));
        Mesh pool = blank("Sump water", mat_id(B::ShallowWater), water);
        sheet(pool, 40, 32, [&](float u, float v) {
            Vec3 p{lerpf(-x, x, u), lerpf(y0, y1, v), pit + .13f + .02f * env.moisture};
            p.z += .0012f * gradient_noise(p * 14 + phase);
            return p;
        });
        add(std::move(pool));
    }

    void ironwork() {
        Mesh m = blank("Cast grate", cast_iron, iron);
        float z0 = pan(0, grate_y0), z1 = pan(0, grate_y1), pitch = std::atan2(z1 - z0, grate_y1 - grate_y0);
        float deep = std::hypot(grate_y1 - grate_y0, z1 - z0);
        Mat4 seat = Mat4::translation({0, .5f * (grate_y0 + grate_y1), .5f * (z0 + z1)}) * Mat4::rotation_x(pitch);
        auto bar = [&](Vec3 c, Vec3 size, float bevel) { box(m, c, size, bevel, cast_iron, iron, seat); };
        // Embedded angle frame around the seat.
        for (float s : sides) {
            bar({s * (grate_x + .004f), 0, -.03f}, {.03f, deep + .036f, .07f}, .004f);
            bar({0, s * (.5f * deep + .004f), -.03f}, {2 * grate_x - .026f, .028f, .07f}, .004f);
        }
        // Two lift-out castings with cross bars set perpendicular to the curb.
        for (float s : sides) {
            float w = grate_x - .018f, cx = s * .5f * (grate_x - .012f);
            for (float k : sides) {
                bar({cx + k * (.5f * w - .016f), 0, -.024f}, {.028f, deep - .03f, .05f}, .004f);
                bar({cx, k * (.5f * deep - .029f), -.024f}, {w - .06f, .028f, .05f}, .004f);
            }
            bar({cx, .02f, -.034f}, {w - .06f, .02f, .036f}, .003f);
            constexpr int ribs = 8;
            for (int i = 0; i < ribs; ++i) {
                float x = cx + (w - .06f) * ((i + .5f) / ribs - .5f);
                bar({x, 0, -.022f}, {.023f, deep - .09f, .046f}, .005f);
                for (int j = 0; j < 4; ++j) bar({x, (j - 1.5f) * .078f, .002f}, {.012f, .02f, .005f}, .0018f);
            }
        }
        refine(m, .035f);
        // Curb hood: a rounded nosing with cast lettering, carried by two guard posts.
        Mesh hood = blank("Curb hood", cast_iron, iron);
        std::vector<Vec2> nose{{-.08f, .094f}, {-.012f, .083f}, {.003f, .088f}, {.004f, .118f}, {-.002f, .138f}, {-.014f, .15f}, {-.03f, .1545f}, {-.08f, .1545f}};
        loft(hood, nose, {{{-throat - .205f, 0, 0}, {0, 1, 0}, Z}, {{throat + .205f, 0, 0}, {0, 1, 0}, Z}});
        for (float s : sides) {
            float drop = pan(throat, 0);
            box(hood, {s * (throat + .1f), -.036f, .5f * (drop + .09f) - .03f}, {.206f, .076f, .15f + .09f - drop - .1f}, .006f, cast_iron, iron);
            rod(hood, {s * .25f, -.03f, -.09f}, {s * .25f, -.03f, .095f}, .0105f, 14, cast_iron, iron);
        }
        Mat4 face = Mat4::from_basis({-1, 0, 0}, Z, {0, 1, 0}, {0, .0035f, .092f});
        letter(hood, "DUMP NO WASTE", .027f, .005f, cast_iron, iron, face * Mat4::translation({-.36f, 0, 0}));
        letter(hood, "DRAINS TO CREEK", .027f, .005f, cast_iron, iron, face * Mat4::translation({.36f, 0, 0}));
        refine(hood, .035f);
        geom_ops::append_mesh(m, hood);
        // Access lid with a raised slip-resistant field and two pick holes.
        Mesh lid = blank("Access lid", cast_iron, iron);
        Mat4 at = Mat4::translation({0, -.58f, walk - .008f});
        geom_ops::append_mesh(lid, geom_ops::make_hollow_cylinder(.3f, .335f, .0145f, 96, 1, cast_iron, iron), at);
        geom_ops::append_mesh(lid, geom_ops::make_cylinder(.294f, .294f, .0128f, 96, 1, cast_iron, iron), at);
        geom_ops::append_mesh(lid, geom_ops::make_hollow_cylinder(.262f, .28f, .0165f, 96, 1, cast_iron, iron), at);
        for (int i = -8; i <= 8; ++i)
            for (int j = -8; j <= 8; ++j) {
                float x = .03f * i, y = .03f * j;
                if (std::hypot(x, y) > .245f || (std::abs(std::abs(x) - .18f) < .02f && std::abs(y) < .02f)) continue;
                box(lid, {x, y, .0135f}, {.017f, .017f, .0062f}, .0022f, cast_iron, iron, at);
            }
        for (float s : sides) box(lid, {s * .18f, 0, .0125f}, {.032f, .018f, .001f}, 0, mat_id(B::DarkInterior), iron, at);
        std::vector<MaterialId> lid_faces = lid.face_materials;
        auto shade = [&](Vec3 p, Vec3 n) {
            Vec3 q = p + phase;
            float rust = smoothstep(-.28f, .3f, fbm(q * 9, 4)) * (.3f + .7f * wear);
            float polish = smoothstep(.75f, .98f, n.z) * smoothstep(-.35f, .25f, fbm(q * 5 + Vec3(5), 3));
            Vec3 c = lerp(Vec3{.05f, .046f, .043f}, {.115f, .058f, .03f}, rust);
            c = lerp(c, {.15f, .138f, .125f}, .55f * polish);
            float grime = smoothstep(.0f, -.045f, p.z - surface(p.x, std::max(p.y, 0.f)));
            c *= 1 - .45f * grime * (p.y > 0);
            return Tone{c, -1, .35f * wear};
        };
        paint(m, shade);
        paint(lid, shade);
        lid.face_materials = lid_faces;
        add(std::move(m));
        add(std::move(lid));
    }

    void flow() {
        // A finger-deep trickle threads the upstream flowline and spills over the frame.
        Mesh m = blank("Trickle", mat_id(B::ShallowWater), water);
        sheet(m, 420, 14, [&](float u, float v) {
            float x = lerpf(-half, -grate_x - .012f, u), w = .035f + .045f * env.moisture + .02f * fbm(phase + Vec3{x * 3, 0, 0}, 3);
            float y = .052f + .018f * fbm(phase + Vec3{x * 2, 5, 0}, 3) + (v - .5f) * 2 * w, d = 2 * v - 1;
            return Vec3{x, y, pan(x, y) + .0055f * (1 - d * d) - .001f + .0009f * gradient_noise(phase + Vec3{x * 24, y * 40, 0})};
        });
        add(std::move(m));
        MaterialId grain = mineral("street_grit", B::GravelRoad, D::GraniteMineral, {.2f, .175f, .135f}, .23f, .15f, 200);
        auto grit = quarry("Grit", 6, 1, 14, grain, silt);
        for (int i = 0; i < 5200; ++i) {
            Rng rng(seed.child("grit", i));
            float x = rng.range(-half, half), y = .06f + .5f * std::pow(rng.uniform(), 1.7f), size = .0012f + .0045f * std::pow(rng.uniform(), 4.f);
            if (i % 5 == 0) y = rng.range(.4f, street - .05f);
            float drift = fbm(phase + Vec3{x * 1.7f, y * 4, 0}, 3) + .3f * smoothstep(1.6f, .5f, std::abs(x));
            if (grated(x, y, .01f) || !rng.chance(.35f + 1.2f * drift)) continue;
            stone(grit, rng, {x, y, surface(x, y)}, size, .3f, mixed(rng));
        }
    }

    // Lobed leaves with a folded midrib, dried into slightly different curls.
    std::vector<uint32_t> leaves() {
        auto base = out.custom_materials.get(mat_id(B::PonderosaNeedleDry));
        base.name = "fallen_leaf";
        base.reflectance = Spectrum12::from_rgb_and_nir({.2f, .105f, .042f}, .38f);
        base.transmittance = Spectrum12::from_rgb_and_nir({.05f, .022f, .007f}, .2f);
        base.bump_scale = 160;
        MaterialId mat = out.custom_materials.register_material(base);
        std::vector<uint32_t> ids;
        for (int i = 0; i < 9; ++i) {
            Rng rng(seed.child("leaf", i));
            Mesh m = blank("Leaf", mat, litter);
            m.double_sided = true;
            float curl = rng.range(.3f, 1.3f), fold = rng.range(.1f, .5f), twist = rng.range(-.5f, .5f), lobes = i % 3 == 0 ? 2.f : 5.f;
            constexpr int n = 56, rings = 5;
            for (int r = 0; r <= rings; ++r)
                for (int k = 0; k <= n; ++k) {
                    float a = kTwoPi * k / n, t = float(r) / rings;
                    // Stem at -Y, longest lobe toward +Y.
                    float s = std::sin(a), edge = .62f + .2f * s;
                    edge += lobes > 3 ? .24f * std::cos(5 * (a - kHalfPi)) + .05f * std::cos(15 * (a - kHalfPi)) : .035f * std::cos(17 * a);
                    if (lobes < 3) edge *= .55f + .45f * std::abs(s);
                    float x = t * edge * std::cos(a), y = t * edge * s;
                    float z = curl * (.34f * y * y + .5f * x * x) + fold * std::abs(x) * .4f + twist * x * y + .05f * std::sin(9 * a) * t;
                    m.positions.push_back({x, y, z});
                    if (r == rings || k == n) continue;
                    uint32_t v = r * (n + 1) + k, w = v + n + 1;
                    if (r) m.indices.insert(m.indices.end(), {v, w + 1, v + 1});
                    m.indices.insert(m.indices.end(), {v, w, w + 1});
                }
            CurveSet stem;
            stem.type = CurveSet::CurveType::RoundBSpline;
            stem.material = mat;
            stem.part = litter;
            stem.add_strand({{0, -.9f, .3f * curl}, {.02f, -.5f, .08f * curl}, {0, 0, .015f}, {0, .5f, .1f * curl}}, {.018f, .014f, .012f, .005f});
            geom_ops::compute_normals(m);
            geom_ops::ensure_attrs(m);
            Prototype p;
            p.name = "Leaf";
            p.meshes.push_back(std::move(m));
            p.curves.push_back(std::move(stem));
            ids.push_back(stock(std::move(p)));
        }
        return ids;
    }
    void debris() {
        auto set = leaves();
        float autumn = smoothstep(.55f, .8f, env.season) * smoothstep(1.02f, .9f, env.season);
        auto drop = [&](Rng& rng, float x, float y, float extra) {
            float size = rng.range(.026f, .056f), yaw = rng.range(0, kTwoPi), nod = rng.range(-.35f, .35f), roll = rng.range(-.35f, .35f);
            if (rng.chance(.12f)) roll += kPi;
            float hue = rng.uniform(), v = rng.range(.45f, 1.15f);
            Vec3 tint = hue < .5f ? Vec3{.85f, .85f, .95f} : hue < .72f ? Vec3{1.6f, 1.5f, .9f} : hue < .85f ? Vec3{1.35f, .62f, .5f} : Vec3{.4f, .42f, .5f};
            float z = surface(x, y) + (grated(x, y) ? .006f : .001f) + extra + .16f * size * (std::abs(nod) + std::abs(roll > 2 ? roll - kPi : roll));
            place(set[rng.range_int(0, int(set.size()) - 1)], Mat4::translation({x, y, z}) * Mat4::rotation_z(yaw) * Mat4::rotation_x(nod) *
                  Mat4::rotation_y(roll) * Mat4::scale({size, size, size * .8f}), tint * v, y > 0 && y < .2f ? .35f : 0);
        };
        int raft = int(46 + 40 * autumn), strewn = int(70 + 110 * autumn);
        for (int i = 0; i < raft; ++i) {
            Rng rng(seed.child("raft", i));
            // The upstream third of the grate and the throat edge collect the thickest mat.
            float t = std::pow(rng.uniform(), 1.8f), x = -grate_x - .1f + .75f * t, y = .04f + .32f * std::pow(rng.uniform(), 1.3f);
            if (i % 5 == 0) x = rng.range(-.5f, .5f);
            drop(rng, x, y, .012f * rng.uniform() * (1 - t));
        }
        for (int i = 0; i < strewn; ++i) {
            Rng rng(seed.child("strewn", i));
            float x = rng.range(-half + .05f, half - .05f), y = .045f + .3f * std::pow(rng.uniform(), 2.4f);
            if (i % 4 == 0) y = rng.range(back + .06f, -.08f);
            if (i % 7 == 0) y = rng.range(.5f, street - .08f);
            if (std::abs(y) < .035f) continue;
            drop(rng, x, y, 0);
        }
        CurveSet twigs;
        twigs.name = "Twigs and straw";
        twigs.type = CurveSet::CurveType::RoundBSpline;
        twigs.material = mat_id(B::PonderosaBarkOuter);
        twigs.part = litter;
        for (int i = 0; i < 90; ++i) {
            Rng rng(seed.child("twig", i));
            bool caught = i % 3 == 0;
            float x = caught ? rng.range(-.52f, .3f) : rng.range(-half + .2f, half - .2f), y = caught ? rng.range(.07f, .3f) : rng.range(.05f, .3f);
            float len = rng.range(.05f, .2f), az = rng.range(-.5f, .5f), r = rng.range(.0008f, .0028f), lift = rng.range(.002f, .01f);
            Vec3 d{std::cos(az) * len, std::sin(az) * len * .6f, 0}, a{x, y, 0}, b = a + d, c = lerp(a, b, .5f) + Vec3{0, .01f * std::sin(9 * az), 0};
            for (Vec3* p : {&a, &b, &c}) p->z = surface(p->x, clampf(p->y, .01f, 2)) + r + .004f;
            c.z += lift;
            twigs.add_strand({a, c, b}, {r, .85f * r, .5f * r}, rng.range(-.7f, .7f));
            if (r > .0018f) twigs.add_strand({c, c + Vec3{.35f * d.x, .25f * len, .012f}}, {.6f * r, .3f * r});
        }
        out.curves.push_back(std::move(twigs));
    }

    void verge() {
        float cured = saturate(.16f + .7f * dormancy() + .12f * (1 - env.moisture));
        auto lawn = tufts("Lawn", 5, 170, .075f, .2f, cured, grass);
        auto weed = tufts("Joint weed", 4, 26, .06f, .012f, saturate(cured + .1f), grass);
        for (int i = 0; i < int((2 * half + 5) * 7 * 34); ++i) {
            Rng rng(seed.child("lawn", i));
            float x = rng.range(-half - 2.5f, half + 2.5f), y = back - .16f - 7 * std::pow(rng.uniform(), 1.15f);
            float patch = fbm(phase + Vec3{x, y, 0} * 1.1f, 3), edge = smoothstep(half + 2.5f, half, std::abs(x)) * smoothstep(back - 7, back - 4, y);
            if (!rng.chance((1 + .8f * patch) * edge * (1 - .85f * env.burn_severity))) continue;
            sprout(lawn, rng, {x, y, walk - .012f}, rng.range(.7f, 1.2f));
        }
        for (int i = 0; i < 130; ++i) {
            Rng rng(seed.child("weed", i));
            float x = rng.range(-half + .03f, half - .03f), y = i % 3 ? -.152f : back + .01f;
            if (std::abs(x) < 1.02f && i % 3) y = -1.06f;
            if (gradient_noise(phase + Vec3{x * 2.3f, y * 3, 0}) < .02f) continue;
            sprout(weed, rng, {x, y, walk - .004f}, rng.range(.3f, .9f) * (.4f + .7f * wear));
        }
    }
};

bool generate(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out = AssetGeometry{};
    out.asset_name = "storm_drain_curb_inlet";
    out.category = "structure.road";
    Inlet s(out, seed, env, params);
    s.earthworks();
    s.curbs();
    s.walks();
    s.asphalt_edge();
    s.catch_basin();
    s.ironwork();
    s.flow();
    s.debris();
    s.verge();
    // Flatwork and precast box at 2350 kg/m3 with 210 kg of iron castings.
    s.finish(2350. * (2 * s.half * (1.6 * .11 + .45 * .15 + .15 * .35) + 1.05) + 210);
    out.bounds.expand(Vec3{.25f - s.half, Inlet::back + .15f, -.05f});
    out.bounds.expand(Vec3{s.half - .25f, 1.3f, .2f});
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("storm_drain_curb_inlet", "structure.road",
                    "Street-edge curb opening inlet with a cast-iron gutter grate, sidewalk and catch basin", generate)
