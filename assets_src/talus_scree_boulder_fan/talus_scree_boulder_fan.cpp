#include "sierra/contour.hpp"
#include "sierra/geom_ops.hpp"
#include "sierra/plugin.hpp"

#include <algorithm>
#include <array>
#include <cmath>

namespace {
using namespace sierra;
using B = BuiltinMaterial;
using D = MicroDetailType;
constexpr Vec3 up{0, 0, 1};

Vec3 radial(float a) {
    return {std::cos(a), std::sin(a), 0};
}
float smax(float a, float b, float k) {
    float h = std::max(k - std::abs(a - b), 0.f) / k;
    return std::max(a, b) + .25f * k * h * h;
}

struct Plane {
    Vec3 n;
    float d;
    Plane(Vec3 normal, float offset) : n(normalize(normal)), d(offset) {}
    float distance(Vec3 p) const { return dot(n, p) - d; }
};

using geom_ops::contour;
using geom_ops::parallel;

// Upper envelope of everything placed so far. Falling rocks come to rest on
// it, and plants root in it.
struct Relief {
    Vec2 lo;
    float pitch;
    int nx, ny;
    std::vector<float> z;
    Relief(Vec2 a, Vec2 b, float step)
        : lo(a), pitch(step), nx(int((b.x - a.x) / step) + 2), ny(int((b.y - a.y) / step) + 2),
          z(size_t(nx) * ny, -50) {}

    float at(Vec3 p) const {
        float x = clampf((p.x - lo.x) / pitch, 0, nx - 1.001f), y = clampf((p.y - lo.y) / pitch, 0, ny - 1.001f);
        const float* row = &z[size_t(y) * nx + size_t(x)];
        float u = x - std::floor(x), v = y - std::floor(y);
        return lerpf(lerpf(row[0], row[1], u), lerpf(row[nx], row[nx + 1], u), v);
    }
    float slope(Vec3 p, float reach) const {
        float x = at(p + Vec3{reach, 0, 0}) - at(p - Vec3{reach, 0, 0});
        float y = at(p + Vec3{0, reach, 0}) - at(p - Vec3{0, reach, 0});
        return std::hypot(x, y) / (2 * reach);
    }

    void project(const Mesh& m, const Mat4& xf = {}) {
        for (size_t i = 0; i < m.indices.size(); i += 3) {
            Vec3 a = xf.transform_point(m.positions[m.indices[i]]), b = xf.transform_point(m.positions[m.indices[i + 1]]),
                 c = xf.transform_point(m.positions[m.indices[i + 2]]);
            Vec3 s = b - a, t = c - a;
            float det = s.x * t.y - s.y * t.x;
            if (det <= 1e-10f) continue;
            auto [x0, x1] = std::minmax({a.x, b.x, c.x});
            auto [y0, y1] = std::minmax({a.y, b.y, c.y});
            for (int y = std::max(0, int(std::ceil((y0 - lo.y) / pitch))); y < ny && lo.y + y * pitch <= y1; ++y)
                for (int x = std::max(0, int(std::ceil((x0 - lo.x) / pitch))); x < nx && lo.x + x * pitch <= x1; ++x) {
                    float px = lo.x + x * pitch - a.x, py = lo.y + y * pitch - a.y;
                    float u = (px * t.y - py * t.x) / det, v = (s.x * py - s.y * px) / det;
                    if (u < 0 || v < 0 || u + v > 1) continue;
                    float& top = z[size_t(y) * nx + x];
                    top = std::max(top, a.z + s.z * u + t.z * v);
                }
        }
    }
};

// Joint-bounded clast in a unit frame. Three conjugate plane pairs set the
// block and random cleavage truncates its corners. Every face keeps its own
// shallow warp, so arrises run slightly crooked instead of ruler straight.
struct Shard {
    std::vector<Plane> cuts;
    Vec3 offset;
    float round, warp;

    Shard(Seed key, float arris, float roughness, int chips) : round(arris), warp(roughness) {
        Rng r(key);
        offset = r.unit_sphere() * 40;
        for (int i = 0; i < 3; ++i)
            for (float sign : {-1.f, 1.f}) {
                Vec3 n = r.unit_sphere() * .27f;
                n[i] += sign;
                cuts.emplace_back(n, r.range(.66f, .92f));
            }
        for (int i = 0; i < chips; ++i) {
            Vec3 n = r.unit_sphere();
            cuts.emplace_back(n, r.range(.72f, 1.02f));
        }
    }
    float operator()(Vec3 p) const {
        float d = -10, k = 0;
        for (auto& c : cuts) {
            float face = c.distance(p);
            k += 5.3f;
            if (face > d - .4f) d = smax(d, face + warp * fbm((p + offset) * 1.6f + Vec3{k, 0, -k}, 3), round);
        }
        return d + .22f * warp * gradient_noise((p + offset) * 7);
    }
    Mesh mesh(float h) const { return contour(*this, {Vec3(-1.35f), Vec3(1.35f)}, h, .12f, 20); }
};

// Lower a transformed clast until a tenth of its underside is bedded in the
// relief. Walls beside the resting place push nothing up.
void settle(Relief& relief, const Mesh& m, Mat4& xf, float bedded = .1f) {
    std::vector<float> gaps;
    float wall = relief.at({xf.m[3], xf.m[7], 0}) + length(Vec3{xf.m[0], xf.m[4], xf.m[8]});
    size_t step = std::max<size_t>(1, m.positions.size() / 260);
    for (size_t i = 0; i < m.positions.size(); i += step) {
        if (xf.transform_vector(m.normals[i]).z > -.1f) continue;
        Vec3 p = xf.transform_point(m.positions[i]);
        float floor = relief.at(p);
        if (floor < wall) gaps.push_back(floor - p.z);
    }
    if (gaps.empty()) return;
    auto rank = gaps.begin() + size_t(bedded * (gaps.size() - 1));
    std::nth_element(gaps.begin(), rank, gaps.end(), std::greater<>());
    xf.m[11] += *rank;
}

// Height field over a rectangle, facing up.
template <class Height, class Color>
Mesh sheet(Vec2 lo, Vec2 hi, float pitch, const Height& height, const Color& color) {
    int nx = std::ceil((hi.x - lo.x) / pitch), ny = std::ceil((hi.y - lo.y) / pitch);
    Mesh m;
    m.positions.reserve(size_t(nx + 1) * (ny + 1));
    m.indices.reserve(size_t(6) * nx * ny);
    for (int j = 0; j <= ny; ++j)
        for (int i = 0; i <= nx; ++i) {
            Vec3 p{lo.x + i * pitch, lo.y + j * pitch, 0};
            p.z = height(p);
            uint32_t k = m.positions.size();
            m.positions.push_back(p);
            if (i && j) {
                uint32_t a = k - nx - 2, b = k - nx - 1, d = k - 1;
                if ((i + j) % 2)
                    m.indices.insert(m.indices.end(), {a, b, k, a, k, d});
                else
                    m.indices.insert(m.indices.end(), {a, b, d, b, k, d});
            }
        }
    geom_ops::compute_normals(m);
    m.vertex_albedo.reserve(m.positions.size());
    for (size_t i = 0; i < m.positions.size(); ++i) m.vertex_albedo.push_back(color(m.positions[i], m.normals[i]));
    return m;
}

// Bunchgrass: arching basal blades around a thatch of last year's growth,
// with a few seed culms standing clear of the crown.
Prototype bunchgrass(Seed key, int blades, float height, float green, MaterialId live, MaterialId dry, PartId part) {
    Prototype p;
    p.name = "Bunchgrass";
    CurveSet fresh, cured;
    fresh.material = live;
    cured.material = dry;
    fresh.part = cured.part = part;
    for (int j = 0; j < blades; ++j) {
        Rng r(key.child("blade", j));
        Vec2 v = r.disk();
        Vec3 dir{v.x, v.y, 0};
        Vec3 root = dir * (.13f * height);
        float h = height * r.range(.42f, 1.f), w = r.range(.0009f, .0022f), arch = dot(v, v) * r.range(.5f, 1.3f);
        float bend = r.range(.25f, .8f);
        auto blade = [&](float t) {
            return root + up * (h * (t - .55f * arch * t * t * t)) + (dir + Vec3{.12f, .05f, 0}) * (h * bend * t * t);
        };
        bool living = r.chance(green * (1 - .4f * arch));
        float tint = r.range(-.95f, .9f);
        (living ? fresh : cured)
            .add_strand({root - up * .02f, blade(.35f), blade(.7f), blade(1)}, {w, .92f * w, .6f * w, .0001f}, tint);
        if (j % 11) continue;
        float tall = height * r.range(1.05f, 1.4f);
        Vec3 tip = root + dir * (.3f * tall) + up * tall;
        cured.add_strand({root, lerp(root, tip, .5f) + up * (.05f * tall), tip, tip + up * (.05f * tall) + dir * .02f,
                          tip + up * (.09f * tall) + dir * .035f},
                         {.0011f, .0009f, .0008f, .0032f, .0002f}, tint);
    }
    if (!fresh.empty()) p.curves.push_back(std::move(fresh));
    if (!cured.empty()) p.curves.push_back(std::move(cured));
    return p;
}

// Joint-bounded cliff rib that feeds the fan. Three joint sets divide the
// face into blocks which have loosened by different amounts.
struct Rib {
    Seed seed;
    Vec3 offset;
    std::vector<Plane> faces;
    AABB box;

    Rib(Seed key, float width, float depth, float height) : seed(key) {
        Rng r(seed.child("rib"));
        offset = r.unit_sphere() * 37;
        float w = .30f * width, y = -.35f * depth, z = 1.17f * height;
        struct Face {
            Vec3 n, through;
        };
        const Face joints[] = {{{.05f, 1, .20f}, {0, y + .8f, .86f * z}},    {{.55f, .8f, .28f}, {.72f * w, y + .45f, .7f * z}},
                               {{-.62f, .75f, .24f}, {-.7f * w, y + .5f, .7f * z}}, {{1, -.1f, .42f}, {w, y, .5f * z}},
                               {{-1, .05f, .50f}, {-w, y, .5f * z}},          {{.34f, -1, .30f}, {.3f * w, y - .45f, .6f * z}}, {{-.42f, -1, .36f}, {-.4f * w, y - .4f, .55f * z}},
                               {{-.22f, .16f, 1}, {0, y, z}},                {{.55f, -.2f, .85f}, {.5f * w, y, .9f * z}}};
        for (auto& j : joints) {
            Vec3 n = normalize(j.n + r.unit_sphere() * .05f);
            faces.emplace_back(n, dot(n, j.through));
        }
        box = {{-1.75f * w, y - .95f * height, -.4f}, {1.75f * w, y + 2.4f, 1.12f * z}};
    }

    float operator()(Vec3 p) const {
        Vec3 q = p + offset;
        float d = -10, k = 0;
        for (auto& f : faces) {
            k += 5.1f;
            d = smax(d, f.distance(p) + .5f * fbm(q * .42f + Vec3{k, 0, -k}, 3), .05f);
        }
        if (std::abs(d) > 1.5f) return d;
        constexpr Vec4 sets[] = {{.95f, .24f, .16f, 1.45f}, {-.28f, .93f, .22f, 1.2f}, {.17f, -.26f, .95f, .94f}};
        uint32_t cell = 17;
        float joint = 1, facet = 0;
        for (auto& s : sets) {
            float u = (dot(s.xyz(), p) + .75f * fbm(q * .5f + Vec3(9 * s.w), 4)) / s.w + 40;
            float i = std::floor(u);
            cell = cell * 7919 + uint32_t(int(i));
            joint = std::min(joint, std::min(u - i, i + 1 - u) * s.w);
            facet += (u - i - .5f) * s.w * (hash_float(cell + 5) - .5f);
        }
        float loose = hash_float(cell);
        float open = smoothstep(-.18f, .22f, fbm(q * .8f - Vec3(3), 3));
        // Each block is also turned a little in its socket.
        d += .30f * facet + .34f * loose * loose + .13f * open * smoothstep(.08f, .005f, joint) * smoothstep(-.5f, .1f, d);
        return d + .035f * fbm(q * 2.4f, 4) + .02f * fbm(q * 9, 2);
    }
};

struct Site {
    AssetGeometry& out;
    Seed seed;
    EnvState env;
    float width, depth, height, vegetation;
    Vec3 offset;
    Rib rib;
    Vec2 reach;
    Relief relief;
    MaterialId stone, grus, live, dry, cushion;
    PartId source = out.register_part("Source rib", "geology.bedrock");
    PartId boulders = out.register_part("Toe boulders", "geology.boulder");
    PartId scree = out.register_part("Angular scree", "geology.talus");
    PartId fines = out.register_part("Decomposed granite", "terrain.soil");
    PartId grass = out.register_part("Alpine tussock", "vegetation.grass");
    PartId pads = out.register_part("Cushion plants", "vegetation.forb");

    Site(AssetGeometry& asset, Seed key, const AssetParams& params, const EnvState& state)
        : out(asset), seed(key), env(state), width(clampf(params.get_float("width", 16), 5, 60)),
          depth(clampf(params.get_float("length", 12), 4, 50)),
          height(clampf(params.get_float("height", .315f * depth), .8f, .6f * depth)),
          vegetation(saturate(params.get_float("vegetation", .45f))), offset(Rng(key.child("fan")).unit_sphere() * 41),
          rib(key.child("source"), width, depth, height), reach(.5f * width + 2.6f, .5f * depth + 2.8f),
          relief(reach * -1, reach, .035f) {
        auto& hint = out.terrain_hint;
        hint.slope_deg = 2;
        hint.relief_amplitude = 0;
        hint.ground_material = mat_id(B::SierraSoil);
        hint.accent_material = mat_id(B::SierraSoil);
        hint.accent_radius = .55f * width;
        hint.grass_density = vegetation;
        hint.patch_radius = 3 * width;
        hint.preferred_camera_dist = 1.2f * width;
        hint.preferred_target_z = .35f * height;

        auto m = out.custom_materials.get(mat_id(B::SierraGranite));
        m.name = "frost_shattered_granite";
        m.reflectance = Spectrum12::from_rgb_and_nir({.235f, .22f, .196f}, .265f);
        m.bump_scale = 105;
        m.bump_strength = .85f;
        m.roughness = .87f;
        // Porous ground scatters the thin moisture film instead of glinting.
        m.coat_roughness = .85f;
        m.weathering_tint = {.12f, .098f, .072f};
        stone = out.custom_materials.register_material(m);
        auto soil = out.custom_materials.get(mat_id(B::SierraSoil));
        soil.name = "decomposed_granite";
        soil.reflectance = Spectrum12::from_rgb_and_nir({.175f, .14f, .1f}, .22f);
        soil.bump_scale = 62;
        soil.coat_roughness = .95f;
        soil.bump_strength = .55f;
        grus = out.custom_materials.register_material(soil);
        float summer = saturate(1 - 2.6f * std::abs(env.season - .44f));
        auto blade = out.custom_materials.get(mat_id(B::LiveGrass));
        blade.name = "alpine_fescue";
        blade.reflectance = Spectrum12::from_rgb_and_nir(lerp({.14f, .12f, .045f}, {.055f, .092f, .024f}, summer), lerpf(.37f, .5f, summer));
        live = out.custom_materials.register_material(blade);
        blade.name = "cushion_plant";
        blade.reflectance = Spectrum12::from_rgb_and_nir(lerp({.09f, .075f, .03f}, {.046f, .082f, .021f}, summer), .47f);
        cushion = out.custom_materials.register_material(blade);
        blade.name = "cured_alpine_fescue";
        blade.reflectance = Spectrum12::from_rgb_and_nir({.2f, .147f, .07f}, .32f);
        dry = out.custom_materials.register_material(blade);
    }

    float grade(Vec3 p) const { return geom_ops::sample_terrain_height(p.x, p.y, out.terrain_hint, out.cutouts, seed); }

    // Travel down the fan: 0 at the chute, 1 at the toe. Successive debris
    // tongues push the toe out by different distances.
    float travel(Vec3 p) const {
        Vec3 v = p - Vec3{0, -.39f * depth, 0};
        float a = std::atan2(v.x, v.y + .22f * depth);
        float tongue = 1 + .16f * fbm(radial(a) * 1.9f + offset, 3) + .05f * std::sin(a * 7 + offset.x);
        // The deposit widens from the chute mouth to a broad, lobate toe.
        float y = std::abs(v.y) / ((v.y > 0 ? .82f : .13f) * depth);
        float x = std::abs(v.x) / (width * (.30f + .27f * saturate(v.y / (.75f * depth))));
        return std::cbrt(x * x * x + y * y * y) / tongue;
    }
    float fan(Vec3 p) const {
        float t = travel(p);
        // Angle of repose near the chute, easing onto a concave runout.
        float body = height * std::pow(std::max(0.f, 1 - t), 1.18f);
        float lobes = .30f * fbm(Vec3{p.x * .62f, p.y * .22f, 0} + offset, 3) * smoothstep(1.02f, .6f, t) * height / 4.3f;
        return body + lobes + .045f * fbm(p * 1.3f + offset, 3);
    }

    float island(Vec3 p) const {
        return smoothstep(.03f, .13f, fbm(Vec3{p.x * .5f, p.y * .27f, 4} - offset, 3) + .12f * gradient_noise(p * 1.9f));
    }

    void bedrock() {
        Mesh m = contour(rib, rib.box, .045f * std::sqrt(width * height / 69), 1.05f, 2500);
        m.name = "Jointed source rib";
        m.default_material = stone;
        m.default_part = source;
        out.meshes.push_back(std::move(m));
        out.bounds = geom_ops::compute_asset_bounds(out);
        relief.project(out.meshes[0]);
    }

    void slope() {
        Vec3 earth = out.custom_materials.get(mat_id(B::SierraSoil)).reflectance.to_linear_srgb();
        auto rim = [&](Vec3 p) { return std::max(std::abs(p.x) - reach.x, std::abs(p.y) - reach.y); };
        auto height = [&](Vec3 p) {
            float grain = .012f * gradient_noise(p * 6 + offset) + .07f * fbm(p * .8f - offset, 4);
            return grade(p) - .04f + smoothstep(0, -1.3f, rim(p)) * (.06f + fan(p) + grain);
        };
        auto color = [&](Vec3 p, Vec3) {
            float t = travel(p), patch = fbm(p * .8f + offset, 4), grain = fbm(p * 9 + offset, 3);
            // Fresh grus along active chutes, organic soil where it has stabilized.
            float chute = fbm(Vec3{p.x * .9f, p.y * .2f, 0} - offset, 3);
            Vec3 c = lerp({.12f, .092f, .062f}, {.215f, .178f, .132f}, saturate(.5f + 1.9f * chute));
            c = lerp(c, {.07f, .051f, .033f}, .75f * std::max(island(p), smoothstep(.02f, .3f, patch) * smoothstep(.35f, .9f, t)));
            c = lerp(c, earth, smoothstep(.98f, 1.25f, t + .5f * patch)) * (1 + .6f * grain);
            return Vec4(c, 1.2f * c.x + .025f);
        };
        Mesh m = sheet(reach * -1, reach, .08f, height, color);
        m.name = "Gritty scree matrix";
        m.default_material = grus;
        m.default_part = fines;
        relief.project(m);
        out.meshes.push_back(std::move(m));
    }

    Vec4 patina(Vec3 q, Vec3 n, float ao, float curve, float exposure, float tone) const {
        float age = env.weathering, alive = 1 - env.burn_severity;
        float grain = fbm(q * 5, 3), broad = fbm(q * 1.1f, 3);
        float hollow = saturate(-1.6f * curve) + .7f * (1 - ao);
        Vec3 c = Vec3{.172f, .162f, .145f} * (tone * std::max(.3f, 1 + .5f * grain + .3f * saturate(2 * curve) - .5f * hollow));
        c = lerp(c, Vec3{.165f, .094f, .048f} * (1 + .6f * grain), .7f * age * smoothstep(-.02f, .3f, broad + .15f * hollow));
        float ir = 1.1f * c.x + .015f, light = exposure * smoothstep(-.1f, .5f, n.z) * alive * age;
        float black = smoothstep(.0f, .16f, fbm(q * 2.7f + Vec3(5), 4)) * light;
        c = lerp(c, Vec3{.065f, .063f, .055f}, .75f * black);
        float map = smoothstep(.09f, .17f, fbm(q * 3.3f - Vec3(8), 4)) * light;
        c = lerp(c, Vec3{.235f, .25f, .085f} * (1 + .5f * grain), .8f * map);
        return Vec4(vmax(c, Vec3(.01f)), lerpf(ir, .37f, .7f * map));
    }

    void weather() {
        auto& m = out.meshes[0];
        for (size_t i = 0; i < m.positions.size(); ++i) {
            Vec3 p = m.positions[i], q = p + rib.offset;
            auto& a = m.attrs[i];
            Vec4 c = patina(q, m.normals[i], a.ao, a.curvature, a.sky_exposure, 1 + .5f * fbm(q * .6f, 2));
            float streak = smoothstep(.0f, .3f, fbm(q * Vec3{3, 3, .3f}, 4)) * (1 - std::abs(m.normals[i].z)) * env.weathering;
            m.vertex_albedo.push_back(c * (1 - .55f * streak));
            a.height_above_ground = 2;
            a.color_jitter = clampf(1.5f * fbm(q * 8, 3), -1, 1);
        }
    }

    static constexpr int large = 12, medium = 12, small = 8;
    uint32_t clasts = 0;
    void prototypes() {
        clasts = out.prototypes.size();
        for (int i = 0; i < large + medium + small; ++i) {
            Seed key = seed.child("clast", i);
            int tier = i < large ? 0 : i < large + medium ? 1 : 2;
            constexpr float arris[] = {.055f, .06f, .04f}, warp[] = {.17f, .15f, .1f}, cell[] = {.062f, .125f, .3f};
            Shard shard(key, arris[tier], warp[tier], tier ? 6 : 8);
            if (tier == 0) {
                // Percussion scars on the blocks that travelled farthest.
                Rng r(key.child("scar"));
                for (int k = 0; k < 3; ++k) {
                    Vec3 n = r.unit_sphere();
                    shard.cuts.emplace_back(n, r.range(.62f, .74f));
                }
            }
            Prototype p;
            p.name = tier == 0 ? "Rockfall boulder" : tier == 1 ? "Angular scree" : "Grus chip";
            Mesh m = shard.mesh(cell[tier]);
            if (tier == 0)
                for (size_t j = 0; j < m.positions.size(); ++j)
                    m.positions[j] += m.normals[j] * (.028f * fbm(m.positions[j] * 6 + shard.offset, 3));
            geom_ops::compute_normals(m);
            m.default_material = stone;
            m.default_part = tier ? scree : boulders;
            p.meshes.push_back(std::move(m));
            out.instances.push_back({out.add_prototype(std::move(p)), {}, {}});
        }
        AttrBakeOptions bake;
        bake.ao_samples = 24;
        bake.ao_radius = .6f;
        geom_ops::populate_surface_attrs(out, bake);
        for (size_t i = clasts; i < out.prototypes.size(); ++i) {
            auto& m = out.prototypes[i].meshes[0];
            Vec3 o = Rng(seed.child("clast", i).child("tone")).unit_sphere() * 23;
            for (size_t j = 0; j < m.positions.size(); ++j) {
                auto& a = m.attrs[j];
                m.vertex_albedo.push_back(patina(m.positions[j] * 1.5f + o, m.normals[j], a.ao, a.curvature, 1, 1));
                a.height_above_ground = 2;
                a.sky_exposure = saturate(.6f + .5f * m.normals[j].z);
                a.moisture = a.drip_factor = 0;
            }
        }
    }

    void rockfall() {
        auto place = [&](int variant, Vec3 at, Vec3 scale, float tilt, float bedded, Rng& r, bool record) {
            // Clasts lie with their short axis near the slope normal.
            float step = .3f;
            Vec3 n = normalize(Vec3{fan(at - Vec3{step, 0, 0}) - fan(at + Vec3{step, 0, 0}),
                                    fan(at - Vec3{0, step, 0}) - fan(at + Vec3{0, step, 0}), 2 * step});
            float yaw = r.uniform() * kTwoPi, pitch = r.range(-tilt, tilt), roll = r.range(-tilt, tilt);
            Vec3 axis = cross(up, n);
            float lean = std::asin(clampf(length(axis), 0, 1));
            Mat4 xf = Mat4::translation(at) * (lean > .01f ? Mat4::rotation_axis(axis, lean) : Mat4{}) *
                      Mat4::rotation_x(pitch) * Mat4::rotation_y(roll) * Mat4::rotation_z(yaw) * Mat4::scale(scale);
            const Mesh& m = out.prototypes[clasts + variant].meshes[0];
            settle(relief, m, xf, bedded);
            if (record) relief.project(m, xf);
            InstanceState st;
            float tone = r.range(.66f, 1.28f), warm = r.range(.84f, 1.05f);
            st.tint_scale = Vec3{tone, tone * lerpf(1, warm, .5f), tone * warm};
            st.nir_scale = tone;
            out.instances[clasts + variant].add(xf, st);
        };
        auto spot = [&](Rng& r) {
            float x = r.range(-reach.x, reach.x), y = r.range(-reach.y, reach.y);
            return Vec3{x, y, 0} * .97f;
        };
        float scale = std::min(width / 16, depth / 12);
        // Kinetic sorting: large blocks outrun the small ones to the toe.
        struct Grade {
            const char* name;
            int count, tries;
            float lo, hi, mode, spread, bedded;
        };
        constexpr Grade grades[] = {{"giant", 24, 6000, .62f, 1.12f, .93f, .09f, .34f},
                                    {"block", 210, 20000, .30f, .66f, .86f, .15f, .30f},
                                    {"cobble", 1150, 40000, .14f, .32f, .72f, .24f, .26f},
                                    {"scree", 7600, 90000, .055f, .15f, .47f, .33f, .3f}};
        for (auto& g : grades) {
            int placed = 0;
            bool big = g.lo > .13f;
            for (int i = 0; i < g.tries && placed < g.count; ++i) {
                Rng r(seed.child(g.name, i));
                Vec3 p = spot(r);
                float t = travel(p), off = (t - g.mode) / g.spread;
                // Skewed: a few outsized blocks stall upslope, almost none overrun the toe.
                float chance = std::exp(-off * off * (t > g.mode ? 2.2f : .8f));
                if (!r.chance(chance)) continue;
                // Stabilized islands keep their soil and shed later rockfall around them.
                if (r.chance(.93f * island(p) * (g.lo > .5f ? .4f : 1))) continue;
                float u = r.uniform(), radius = scale * lerpf(g.lo, g.hi, u * u);
                float top = grade(p) + std::max(0.f, fan(p)), pile = relief.at(p) - top;
                if (pile > (big ? .55f : 1.4f) * radius + .06f) continue;
                float wide = r.range(.66f, 1), thick = r.range(.42f, .86f);
                int variant = big ? r.range_int(0, large - 1) : large + r.range_int(0, medium - 1);
                place(variant, p, Vec3{1, wide, thick} * radius, big ? .5f : .7f, g.bedded, r, true);
                if (big) {
                    Vec3 half(radius * .85f);
                    Vec3 c = p + up * (top + .3f * radius);
                    out.bounds.expand(AABB{c - half, c + half});
                }
                ++placed;
            }
        }
        for (int i = 0; i < 52000; ++i) {
            Rng r(seed.child("chip", i));
            Vec3 p = spot(r);
            float t = travel(p), chute = fbm(Vec3{p.x * .9f, p.y * .2f, 0} - offset, 3);
            if (!r.chance(saturate(1.12f - .95f * t + .9f * chute + (t > 1 ? -.1f : .1f)))) continue;
            float top = grade(p) + std::max(0.f, fan(p));
            if (relief.at(p) > top + .5f) continue;
            float u = r.uniform(), radius = .011f + .055f * u * u * u;
            float wide = r.range(.55f, 1), thick = r.range(.35f, .85f);
            place(large + medium + r.range_int(0, small - 1), p, Vec3{1, wide, thick} * radius, .6f, .4f, r, false);
        }
    }

    // Dense dome of needle leaves, a hand's breadth across.
    Prototype pad(Seed key) const {
        Prototype p;
        p.name = "Cushion plant";
        CurveSet leaves;
        leaves.material = cushion;
        leaves.part = pads;
        for (int i = 0; i < 700; ++i) {
            Rng r(key.child("leaf", i));
            Vec2 v = r.disk();
            float dome = std::sqrt(std::max(0.f, 1 - dot(v, v)));
            Vec3 root{v.x, v.y, .42f * dome - .1f};
            Vec3 heading = normalize(Vec3{v.x, v.y, .5f + dome} + r.unit_sphere() * .5f);
            float len = r.range(.1f, .22f);
            leaves.add_strand({root - heading * .12f, root + heading * (.5f * len), root + heading * len}, {.024f, .02f, .002f}, r.range(-.95f, .95f));
        }
        p.curves.push_back(std::move(leaves));
        return p;
    }

    void turf() {
        uint32_t tufts = out.instances.size();
        float summer = saturate(1 - 2.6f * std::abs(env.season - .44f));
        for (int i = 0; i < 8; ++i) {
            auto p = bunchgrass(seed.child("tussock", i), 110, .13f + .024f * i, lerpf(.12f, 1.25f, summer), live, dry, grass);
            out.instances.push_back({out.add_prototype(std::move(p)), {}, {}});
        }
        uint32_t domes = out.instances.size();
        for (int i = 0; i < 3; ++i) out.instances.push_back({out.add_prototype(pad(seed.child("pad", i))), {}, {}});
        for (int i = 0; i < 60000; ++i) {
            Rng r(seed.child("plant", i));
            float x = r.range(-1.5f, 1.5f) * reach.x, y = r.range(-1.5f, 1.5f) * reach.y;
            Vec3 p{x, y, 0};
            bool inside = std::abs(x) < reach.x - .1f && std::abs(y) < reach.y - .1f;
            float t = travel(p), base = grade(p) + (inside ? std::max(0.f, fan(p)) : 0), z = inside ? relief.at(p) : base;
            float patch = fbm(p * .75f + offset, 3), outer = std::max(std::abs(x) / reach.x, std::abs(y) / reach.y);
            // Roots only hold in fines that have stopped moving.
            if (z > base + .17f) continue;
            float chance = t > 1 ? .55f + 1.4f * patch : (.05f + .5f * patch + .9f * island(p)) * smoothstep(.1f, .5f, t) + .03f;
            if (!r.chance(vegetation * 1.5f * saturate(chance)) || !r.chance(smoothstep(1.55f, .75f, outer))) continue;
            if (r.chance(.93f * env.burn_severity)) continue;
            bool dome = r.chance(t < 1 ? .3f : .1f);
            float size = dome ? r.range(.05f, .17f) : r.range(.5f, 1.25f), yaw = r.uniform() * kTwoPi;
            p.z = z - .015f;
            InstanceState st;
            st.tint_scale = Vec3{1, .95f, .84f} * r.range(.65f, 1.1f);
            uint32_t id = dome ? domes + r.range_int(0, 2) : tufts + r.range_int(0, 7);
            out.instances[id].add(Mat4::translation(p) * Mat4::rotation_z(yaw) *
                                      Mat4::scale({size, size, size * (1 - .5f * env.snow_load)}), st);
        }
    }

    void generate() {
        bedrock();
        slope();
        prototypes();
        // Sheltered fines are dry dust. Leave wetting to the rain state.
        for (auto& a : out.meshes[1].attrs) {
            a.height_above_ground = 2;
            a.drip_factor = 0;
        }
        weather();
        rockfall();
        turf();
        out.estimated_mass_kg = 1750 * .30 * width * depth * height;
        std::erase_if(out.instances, [](auto& g) { return g.transforms.empty(); });
        for (auto& g : out.instances) {
            g.transforms.shrink_to_fit();
            g.states.shrink_to_fit();
        }
    }
};

bool generate(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out = {};
    out.asset_name = "talus_scree_boulder_fan";
    out.category = "geology.rock";
    Site(out, seed, params, env).generate();
    return !out.meshes.empty();
}
} // namespace

SIERRA_DEFINE_ASSET("talus_scree_boulder_fan", "geology.rock",
                    "Size-sorted alpine rockfall fan of angular granite clasts below a jointed source rib", generate)
