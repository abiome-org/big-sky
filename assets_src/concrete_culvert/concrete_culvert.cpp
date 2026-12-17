#include "sierra/geom_ops.hpp"
#include "sierra/plugin.hpp"

#include <array>
#include <cmath>

namespace {
using namespace sierra;
using B = BuiltinMaterial;
using Kind = CutoutVolume::Kind;

constexpr Vec3 up{0, 0, 1};
constexpr float grade = .008f;
constexpr float wall = .42f;
constexpr float footing = -1.16f;
constexpr float reach = 32;

Mesh surface(const char* name, B material, PartId part) {
    Mesh m;
    m.name = name;
    m.default_material = mat_id(material);
    m.default_part = part;
    return m;
}

// Patches have separate normal charts at construction joints and hard arrises.
template<class F>
void patch(Mesh& m, int nx, int ny, F point, bool flip = false) {
    uint32_t base = m.positions.size();
    for (int j = 0; j <= ny; ++j)
        for (int i = 0; i <= nx; ++i) {
            float u = float(i) / nx, v = float(j) / ny;
            m.positions.push_back(point(u, v));
            m.uvs.push_back({u, v});
            if (i == nx || j == ny) continue;
            uint32_t a = base + j * (nx + 1) + i, b = a + 1, d = a + nx + 1, c = d + 1;
            if (flip) std::swap(b, d);
            m.indices.insert(m.indices.end(), {a, b, c, a, c, d});
        }
}

void box(Mesh& m, Vec3 half, float bevel, B material, PartId part, const Mat4& xf) {
    geom_ops::append_mesh(m, geom_ops::make_beveled_box(half, bevel, mat_id(material), part), xf);
}

struct Crossing {
    AssetGeometry& asset;
    Seed seed;
    EnvState env;
    float r, outer, road, mouth, side, crest, run, flare, flow, wear;
    Vec3 variation;
    PartId pipe, head, wing, apron, stream, bed, stone, verge, rail, plants, litter;

    // Material IDs are per triangle. Intermediate spectra soften the margins of stains.
    using Stain = std::array<MaterialId, 9>;
    Stain oxide, algae;

    Stain stainRamp(PhysicalMaterial deposit) {
        Stain ramp;
        const auto base = asset.custom_materials.get(mat_id(B::WeatheredConcrete));
        ramp.front() = base.id;
        ramp.back() = deposit.id;
        for (size_t i = 1; i + 1 < ramp.size(); ++i) {
            auto mix = base;
            mix.name = deposit.name + "_" + std::to_string(i);
            float t = float(i) / (ramp.size() - 1);
            for (int j = 0; j < Spectrum12::kBands; ++j)
                mix.reflectance.v[j] = lerpf(base.reflectance.v[j], deposit.reflectance.v[j], t);
            mix.roughness = lerpf(base.roughness, deposit.roughness, t);
            ramp[i] = asset.custom_materials.register_material(mix);
        }
        return ramp;
    }

    Crossing(AssetGeometry& out, Seed root, const EnvState& state, const AssetParams& params)
        : asset(out), seed(root), env(state) {
        // Nominal 72-inch RCP, wall B. X follows the road and +Y is downstream.
        r = .5f * clampf(params.get_float("diameter", 1.8288f), .9f, 3.f);
        outer = r + r / 6 + .0254f;
        road = .5f * clampf(params.get_float("road_width", 4.4f), 3.f, 9.f);
        mouth = road + 1.27f;
        side = outer + .85f;
        crest = invert(0) + r + outer + .47f;
        run = 1.22f + 1.02f * r;
        flare = .54f * run;
        flow = (.07f + .22f * env.moisture) * std::sqrt(r);
        wear = .46f * env.age + .54f * env.weathering;
        variation = Rng(seed.child("exposure")).unit_sphere() * 23;
        pipe = asset.register_part("Precast rings", "culvert.barrel");
        head = asset.register_part("Headwalls and coping", "culvert.headwall");
        wing = asset.register_part("Flared returns", "culvert.wingwall");
        apron = asset.register_part("Aprons and cutoff walls", "culvert.apron");
        stream = asset.register_part("Seasonal creek", "water.stream");
        bed = asset.register_part("Alluvium", "terrain.sediment");
        stone = asset.register_part("Granite riprap", "terrain.rock");
        verge = asset.register_part("Road aggregate", "road.gravel");
        rail = asset.register_part("Roadside barrier", "road.guardrail");
        plants = asset.register_part("Sedge and bunchgrass", "vegetation.grass");
        litter = asset.register_part("Flood debris", "vegetation.deadwood");
        auto rust = asset.custom_materials.get(mat_id(B::WeatheredConcrete));
        rust.name = "iron_stained_cement";
        rust.reflectance = Spectrum12::from_rgb_and_nir({.15f, .074f, .032f}, .19f);
        rust.id = asset.custom_materials.register_material(rust);
        oxide = stainRamp(rust);
        algae = stainRamp(asset.custom_materials.get(mat_id(B::ConcreteDampAlgae)));
    }

    float invert(float y) const { return -.50f - grade * y; }
    float apronLength(float end) const { return run * (end > 0 ? .76f : .47f); }
    float stage(float y) const {
        float downstream = std::max(0.f, y - mouth);
        return invert(clampf(y, -13, 19)) + flow - .045f * smoothstep(0, run, downstream)
               - .047f * smoothstep(.72f * run, .87f * run, downstream);
    }

    void earthworks() {
        auto& h = asset.terrain_hint;
        h.patch_radius = reach;
        h.slope_deg = -.32f;
        h.relief_amplitude = .012f;
        h.accent_radius = 10;
        h.grass_density = 1.6f;
        h.preferred_target_z = invert(0) + r - .35f;
        h.preferred_camera_dist = 10;
        auto cut = [&](Kind kind, float x, float y, float dx, float dy, float level,
                       float blend, B material) {
            CutoutVolume c;
            c.kind = kind;
            c.center = {x, y, 0};
            c.half_extents = {dx, dy, 1};
            c.target_z = level;
            c.blend_width = blend;
            c.surface_material = mat_id(material);
            asset.cutouts.push_back(c);
        };
        cut(Kind::EmbankmentBerm, 0, 0, 42, road, crest, run + 1.9f, B::GravelRoad);
        cut(Kind::EmbankmentBerm, 0, 0, 42, .04f, crest + .042f * road, road, B::GravelRoad);
        // The short, steep transition into each approach is enclosed by the headwall.
        for (float end : {-1.f, 1.f}) {
            auto channel = [&](float start, float width, float blend) {
                float length = reach - 2 - start;
                cut(Kind::ChannelTrough, 0, end * (start + length * .5f), width, length * .5f,
                    invert(end * mouth) - .29f, blend, B::DampSoil);
            };
            channel(mouth - .035f, side - .17f, .32f);
            // Excavate along the inner face of each flare. A rectangular approach
            // alone leaves two wedges of fill projecting through the apron.
            for (float s : {-1.f, 1.f}) {
                Vec3 along = normalize(Vec3{s * flare, end * run, 0});
                Vec3 normal = cross(along, up) * (s * end);
                Vec3 corner{s * (side - .13f), end * (mouth - .025f), 0};
                Vec3 centre = corner + along * (.5f * run) - normal * .46f;
                cut(Kind::ChannelTrough, centre.x, centre.y, .5f * run, .46f,
                    invert(end * mouth) - .29f, .16f, B::DampSoil);
                asset.cutouts.back().axis_x = along;
                asset.cutouts.back().axis_y = normal;
            }
            channel(mouth + run * .60f, side - .055f, run * .59f);
            channel(mouth + run, side + flare - 1.19f, run * .83f);
        }
        CutoutVolume bore;
        bore.kind = Kind::TunnelHole;
        bore.center = {0, 0, invert(0) + r};
        bore.axis_x = normalize(Vec3{0, 1, -grade});
        bore.axis_y = {-1, 0, 0};
        bore.radius = r + .024f;
        bore.half_extents = {mouth + .22f, bore.radius, bore.radius};
        asset.cutouts.push_back(bore);
    }

    // Grade the lining continuously across the chamfered joints.
    void barrel() {
        Mesh m = surface("Precast pipe", B::WeatheredConcrete, pipe);
        float half = mouth + .185f;
        int rings = std::max(2, int(std::round(2 * half / 2.4384f)));
        for (int i = 0; i < rings; ++i) {
            float y0 = -half + 2 * half * i / rings;
            float y1 = -half + 2 * half * (i + 1) / rings;
            float bevel = .016f;
            auto turn = [&](float y, float radius, float yy, float rr, int steps = 1) {
                patch(m, 256, steps, [&](float u, float v) {
                    float a = u == 1 ? 0 : u * kTwoPi;
                    float rad = lerpf(radius, rr, v), t = lerpf(y, yy, v);
                    Vec3 p{rad * std::cos(a), t, invert(t) + r + rad * std::sin(a)};
                    if (std::abs(t) > mouth) {
                        // Freeze-thaw spalls are deepest at the wet, unsupported lip.
                        float edge = smoothstep(.058f, 0, std::min(rad - r, outer - rad));
                        float loss = smoothstep(.15f, .51f, fbm(p * 9 + variation, 3));
                        float depth = wear * edge * (.005f + .09f * loss) * smoothstep(2 * r + .5f, 0, p.z - invert(t));
                        p.y -= std::copysign(depth * smoothstep(mouth, half, std::abs(t)), t);
                    }
                    return p;
                });
            };
            turn(y0 + bevel, r, y1 - bevel, r, (i == 0 || i + 1 == rings) ? 94 : 28);
            turn(y1 - bevel, r, y1, r + bevel);
            turn(y1, r + bevel, y1, outer - bevel, 6);
            turn(y1, outer - bevel, y1 - bevel, outer);
            turn(y1 - bevel, outer, y0 + bevel, outer, 6);
            turn(y0 + bevel, outer, y0, outer - bevel);
            turn(y0, outer - bevel, y0, r + bevel, 6);
            turn(y0, r + bevel, y0 + bevel, r);
        }
        finishCast(m, pipe);
    }

    // Runoff follows vertical paths below low points on the cap and form ties.
    void finishCast(Mesh& m, PartId part) {
        geom_ops::compute_normals(m);
        geom_ops::ensure_attrs(m);
        for (size_t i = 0; i < m.positions.size(); ++i) {
            Vec3 p = m.positions[i];
            auto& a = m.attrs[i];
            float water = p.z - stage(p.y);
            Vec3 q = p + variation;
            float stains = fbm(q * Vec3{11, 11, .76f}, 3);
            float high = gradient_noise(q * 4.2f);
            float drip = smoothstep(-.01f, .37f, stains) * (1 - std::abs(m.normals[i].z));
            float bloom = fbm(q * 7, 3) + .25f * gradient_noise(q * 31);
            float splash = smoothstep(.8f, .03f, water + .32f * bloom);
            float t = part == head ? p.x : std::abs(p.y) * std::hypot(1.f, flare / run);
            float iron = 0;
            if (part == head || part == wing) {
                float fall = .255f - p.z;
                fall -= .57f * std::floor(fall / .57f);
                float path = std::remainder(t - .115f + .028f * bloom, .61f);
                float leach = value_noise({t - path, p.z + fall, variation.z});
                iron = smoothstep(.46f, .95f, leach) * smoothstep(.52f, .035f, fall)
                       * smoothstep(.045f, .008f, std::abs(path));
                drip = saturate(drip + iron);
            }
            float wick = 1 - smoothstep(.04f, .57f, water + .17f * high);
            a.height_above_ground = water;
            a.wear = wear * (.51f + .4f * high);
            a.moisture = .42f * wick + wear * (.75f * drip + .37f * splash);
            a.drip_factor = saturate(1.5f * wear * drip);
            a.color_jitter = clampf(.78f * high + wear * (1.25f * bloom - drip - .55f * splash), -1, 1);
            a.sky_exposure = part == pipe ? .63f * smoothstep(mouth - .75f, mouth + .2f, std::abs(p.y))
                                         : .65f + .35f * m.normals[i].z;
            if (part != head && part != wing) continue;
            float board = std::abs(std::remainder(p.z + .03f, .19f));
            float joint = std::abs(std::remainder(t + .19f, 1.22f));
            float tie = std::hypot(std::remainder(t - .115f, .61f), std::remainder(p.z - .255f, .57f));
            float cup = 1 - smoothstep(.012f, .032f, tie);
            float seam = 1 - smoothstep(.002f, .013f, std::min(board, joint));
            float boardTint = hash_float(uint32_t((p.z + 3.07f) / .19f)) - .5f;
            a.ao = 1 - .75f * cup;
            a.wear = saturate(a.wear + wear * (1.54f * iron + .11f * seam));
            a.curvature = -.46f * seam - .72f * cup;
            a.color_jitter = clampf(a.color_jitter + .5f * boardTint - .48f * seam - cup, -1, 1);
            a.drip_factor = saturate(a.drip_factor + wear * smoothstep(.085f, 0, joint));
            auto uv = m.uvs[i];
            if (uv.x == 0 || uv.x == 1 || uv.y == 0 || uv.y == 1) continue;
            m.positions[i] -= m.normals[i] * (.003f * seam + .023f * cup + .0015f * boardTint);
        }
        m.face_materials.reserve(m.triangle_count());
        for (size_t f = 0; f < m.indices.size(); f += 3) {
            auto i = m.indices[f], j = m.indices[f + 1], k = m.indices[f + 2];
            Vec3 p = (m.positions[i] + m.positions[j] + m.positions[k]) / 3;
            float tidemark = stage(p.y) + wear * (.32f + .32f * fbm(variation + p * 5, 3));
            float green = smoothstep(.13f, -.11f, p.z - tidemark);
            float runoff = (m.attrs[i].drip_factor + m.attrs[j].drip_factor + m.attrs[k].drip_factor) / 3;
            float source = gradient_noise(variation + p * Vec3{4, 4, .63f});
            float rust = smoothstep(.34f, 1, runoff) *
                         std::max(smoothstep(.46f, .97f, m.attrs[i].wear), smoothstep(.14f, .57f, source));
            auto& ramp = green > rust ? algae : oxide;
            m.face_materials.push_back(ramp[std::lround(std::max(green, rust) * (ramp.size() - 1))]);
        }
        geom_ops::compute_normals(m);
        geom_ops::compute_tangents(m);
        asset.meshes.push_back(std::move(m));
    }

    void portals(float end) {
        float y = end * mouth, top = crest + .19f;
        Mesh m = surface("Cast annular headwall", B::WeatheredConcrete, head);
        Vec3 corners[] = {{-side, y, footing}, {side, y, footing}, {side, y, top}, {-side, y, top}};
        for (int k = 0; k < 4; ++k) {
            auto rim = [&](float u, float depth, float width) {
                Vec3 p = lerp(corners[k], corners[(k + 1) % 4], u);
                Vec3 centre{0, y, invert(y) + r};
                Vec3 inner = centre + normalize(p - centre) * (outer - .025f);
                return lerp(inner, p, width) - Vec3{0, end * wall * depth, 0};
            };
            int n = int(length(corners[k] - corners[(k + 1) % 4]) / .013f);
            for (int back : {0, 1}) {
                patch(m, n, back ? 2 : 80, [&](float u, float v) { return rim(u, back, v); },
                      bool(back) != (end < 0));
                patch(m, n, 2, [&](float u, float v) { return rim(u, v, back); },
                      bool(back) == (end < 0));
            }
        }
        finishCast(m, head);
        Mesh caps = surface("Chamfered coping", B::WeatheredConcrete, head);
        for (float s : {-1.f, 1.f}) {
            float half = (side + .055f) * .5f;
            box(caps, {half, wall * .5f + .046f, .085f}, .022f, B::WeatheredConcrete, head,
                Mat4::translation({s * half, y - end * wall * .5f, top + .077f}));
            wingwall(s, end, caps);
        }
        asset.meshes.push_back(std::move(caps));

        float len = apronLength(end);
        float bottom = invert(y) - .028f;
        Mesh slab = surface("Scour apron and cutoff", B::ConcreteDampAlgae, apron);
        Mat4 slope;
        slope.m[9] = end > 0 ? -.041f : -.004f;
        box(slab, {side - .14f, len * .5f + .06f, .13f}, .018f, B::ConcreteDampAlgae, apron,
            Mat4::translation({0, y, bottom - .13f}) * slope * Mat4::translation({0, end * len * .5f, 0}));
        box(slab, {side - .135f, .107f, .31f}, .016f, B::ConcreteDampAlgae, apron,
            Mat4::translation({0, y + end * len, bottom - .34f + end * len * slope.m[9]}));
        asset.meshes.push_back(std::move(slab));
    }

    void wingwall(float s, float end, Mesh& caps) {
        Vec3 delta{s * flare, end * run, 0};
        Vec3 along = normalize(delta), outside{s * std::abs(along.y), -end * std::abs(along.x), 0};
        Vec3 base{s * (side - .215f), end * (mouth - .135f), 0};
        bool mirror = s * end < 0;
        Mesh m = surface("Wingwall", B::WeatheredConcrete, wing);
        for (int k = 0; k < 2; ++k) {
            float t0 = k * .5f, t1 = t0 + .5f;
            float z0 = lerpf(crest, .015f, t0) - k * .15f;
            float z1 = lerpf(crest, .015f, t1) - k * .15f;
            auto point = [&](float u, float v, float w) {
                return base + delta * lerpf(t0, t1, u) + outside * ((w - .5f) * .34f)
                       + up * lerpf(footing, lerpf(z0, z1, u), v);
            };
            int n = int(length(delta) * .5f / .014f);
            int rows = int((z0 - footing) / .016f);
            for (int j : {0, 1}) {
                bool reverse = bool(j) == mirror;
                patch(m, j ? n / 3 : n, j ? rows / 3 : rows, [&](float u, float v) { return point(u, v, j); }, reverse);
                patch(m, 12, rows / 2, [&](float u, float v) { return point(j, v, u); }, !reverse);
                patch(m, n, 2, [&](float u, float v) { return point(u, j, v); }, !reverse);
            }
            Vec3 centre = point(.5f, 1, .5f) + up * .055f;
            Vec3 axis = along + up * ((z1 - z0) / (length(delta) * .5f));
            box(caps, {length(delta) * .25f + .023f, .192f, .066f}, .017f, B::WeatheredConcrete, wing,
                Mat4::from_basis(axis, outside, up, centre));
        }
        finishCast(m, wing);
    }

    float bank(float y, float s) const {
        float d = std::abs(y) - mouth;
        float width = r * .74f + .14f + .34f * smoothstep(.18f, 2, d);
        Vec3 bend = variation + Vec3{s * 8, y, 0};
        return width + smoothstep(.15f, 3.2f, d) *
            (.36f * s * std::sin(y * 1.37f) + .86f * fbm(bend * .84f, 4) + .15f * gradient_noise(bend * 4));
    }

    float sediment(float x, float y) const {
        float d = std::abs(y) - mouth;
        float offset = std::abs(x) - bank(y, x > 0 ? 1.f : -1.f);
        float bar = smoothstep(-.48f, 1.8f, offset);
        float gravel = fbm(variation + Vec3{x, y, 0} * 2.3f, 4);
        float shoulder = smoothstep(.73f, 1, std::abs(x) / (side + flare + .55f));
        return invert(y) - .22f + .76f * bar + .145f * gravel
               - .18f * (1 - smoothstep(.1f, 1.25f, d)) - .28f * shoulder;
    }

    float ground(float x, float y) const {
        float z = geom_ops::sample_terrain_height(x, y, asset.terrain_hint, asset.cutouts, seed);
        float d = std::abs(y) - mouth;
        if (d > .01f && std::abs(x) < side + flare + .55f) z = std::max(z, sediment(x, y));
        if (d > 0 && d < apronLength(y) + .06f && std::abs(x) < side - .14f)
            z = std::max(z, invert(std::copysign(mouth, y)) - .028f - (y > 0 ? .041f : -.004f) * d);
        return z;
    }

    void creek() {
        Mesh water = surface("Run and plunge pool", B::ShallowWater, stream);
        patch(water, 106, 1320, [&](float u, float v) {
            float t = 2 * v - 1;
            float y = reach * t * (.67f + .33f * t * t);
            float d = std::abs(y) - mouth;
            float x = (2 * u - 1) * lerpf(r * .94f, side + .83f, smoothstep(-.16f, .65f, d));
            Vec3 p = variation + Vec3{x, y, 0};
            float ripple = gradient_noise(p * Vec3{3, 9, 1}) + .4f * gradient_noise(p * 13);
            float pool = smoothstep(mouth, mouth + run, y);
            ripple += pool * .42f * std::sin(39 * y + 5 * x * x + 5 * fbm(p * 2, 3));
            float toe = y - mouth - apronLength(1);
            float riffle = std::exp(-9 * toe * toe);
            return Vec3{x, y, stage(y) + (.004f + .003f * pool + .024f * riffle) * ripple};
        });
        geom_ops::compute_tangents(water);
        geom_ops::ensure_attrs(water);
        asset.meshes.push_back(std::move(water));
        Mesh silt = surface("Sandbars", B::DampSoil, bed);
        for (float end : {-1.f, 1.f}) {
            patch(silt, 148, 265, [&](float u, float v) {
                float y = end * lerpf(mouth, reach, v);
                float x = (2 * u - 1) * (side + flare + .55f);
                return Vec3{x, y, sediment(x, y)};
            }, end < 0);
        }
        geom_ops::compute_tangents(silt);
        geom_ops::ensure_attrs(silt);
        asset.meshes.push_back(std::move(silt));
    }

    float rut(float x, float y) const {
        float drift = .13f * std::sin(x * .47f) + .08f * gradient_noise({x * .65f, 1.5f, 4});
        return std::abs(std::abs(y - drift) - .83f);
    }

    float roadbed(float x, float y) const {
        float crown = .042f * road * (1 - smoothstep(.04f, road + .04f, std::abs(y)));
        float t = rut(x, y);
        float rutDepth = .031f * (1 - smoothstep(.08f, .31f, t));
        float grit = fbm(variation + Vec3{x * 1.25f, y * 4, 0}, 3);
        return crest + crown + .052f - rutDepth + grit * .023f
               - .095f * smoothstep(road - .17f, road + .21f, std::abs(y))
               - .08f * smoothstep(reach - 4, reach, std::abs(x));
    }

    void roadway() {
        Mesh m = surface("Compacted wheel paths", B::GravelRoad, verge);
        patch(m, 640, int(road * 47), [&](float u, float v) {
            float x = (2 * u - 1) * reach;
            float y = (2 * v - 1) * (road + .25f);
            return Vec3{x, y, roadbed(x, y)};
        });
        geom_ops::compute_tangents(m);
        geom_ops::ensure_attrs(m);
        for (size_t i = 0; i < m.positions.size(); ++i) {
            auto p = m.positions[i];
            float compact = 1 - smoothstep(.073f, .35f, rut(p.x, p.y));
            m.attrs[i].color_jitter = .36f * gradient_noise(p * 1.65f) - .46f * compact;
            m.attrs[i].moisture = env.moisture * compact * .48f;
        }
        asset.meshes.push_back(std::move(m));
        for (float end : {-1.f, 1.f}) guardrail(end);
    }

    void guardrail(float end) {
        Mesh hardware = surface("Guard posts and splice bolts", B::WeatheredTimber, rail);
        Mesh steel = surface("Galvanized W beam", B::GalvanizedSteel, rail);
        float y = end * (road + .105f), z = crest + .685f;
        float pitch = 1.905f;
        for (int i = -3; i <= 3; ++i) {
            Rng rng(seed.child("post", (i + 3) * 2 + (end > 0)));
            float x = pitch * i;
            Mat4 post = Mat4::translation({x, y + end * .244f, crest}) *
                        Mat4::rotation_y(rng.range(-.025f, .025f) * wear);
            box(hardware, {.093f, .115f, .66f}, .009f, B::WeatheredTimber, rail,
                post * Mat4::translation({0, 0, .14f}));
            box(hardware, {.09f, .071f, .16f}, .006f, B::WeatheredTimber, rail,
                Mat4::translation({x, y + end * .065f, z}));
            for (float face : {-1.f, 1.f}) {
                Mat4 bolt = Mat4::translation({x, y + end * (face > 0 ? .354f : .004f), z}) *
                            Mat4::rotation_x(-face * end * kHalfPi);
                B iron = rng.chance(wear) ? B::RustedSteel : B::GalvanizedSteel;
                geom_ops::append_mesh(hardware, geom_ops::make_cylinder(.036f, .036f, .012f, 16, 1,
                                      mat_id(iron), rail), bolt);
                geom_ops::append_mesh(hardware, geom_ops::make_cylinder(.021f, .019f, .034f, 6, 1,
                                      mat_id(iron), rail), bolt);
            }
        }
        // Folded edges return toward the blocking. The end spans flare away and bury into the fill.
        constexpr Vec2 folds[] = {{.018f,-.157f}, {0,-.155f}, {-.079f,-.101f}, {-.084f,-.071f},
                                  {-.004f,-.014f}, {-.004f,.014f}, {-.084f,.071f}, {-.079f,.101f},
                                  {0,.155f}, {.018f,.157f}};
        for (int span = -4; span < 4; ++span) {
            for (size_t k = 1; k < std::size(folds); ++k) {
                patch(steel, 12, 1, [&](float u, float v) {
                    float x = (span + u) * pitch + (2 * u - 1) * .032f;
                    float dip = smoothstep(3 * pitch, 4 * pitch, std::abs(x));
                    Vec2 f = v == 0 ? folds[k - 1] : folds[k];
                    return Vec3{x, y + end * (f.x + .32f * dip - (span % 2 ? .004f : 0)),
                                z + f.y - 1.04f * dip + .008f * std::sin(x * 2)};
                }, end < 0);
            }
        }
        geom_ops::compute_tangents(steel);
        geom_ops::ensure_attrs(steel);
        steel.double_sided = true;
        asset.meshes.push_back(std::move(hardware));
        asset.meshes.push_back(std::move(steel));
    }

    void prototype(Prototype proto) {
        auto& group = asset.instances.emplace_back();
        group.prototype_index = asset.add_prototype(std::move(proto));
    }

    void granite() {
        constexpr int variants = 24;
        uint32_t first = asset.instances.size();
        for (int i = 0; i < variants; ++i) {
            Seed rock = seed.child("fracture", i);
            Rng rng(rock);
            RockOptions o;
            o.part = stone;
            o.subdivisions = i < 12 ? 3 : i < 19 ? 2 : 1;
            o.fracture_planes = rng.range_int(6, 13);
            o.fracture_strength = rng.range(.3f, .48f);
            o.ridge_strength = rng.range(.17f, .36f);
            o.micro_roughness = rng.range(.022f, .064f);
            o.flatten_bottom = .14f;
            Prototype proto;
            proto.name = "Jointed granite";
            Mesh m = geom_ops::make_displaced_rock(rock, Vec3(1), o);
            // Two intersecting joint sets split the larger blocks into wedges and slabs.
            if (i < 12) {
                Vec3 n1 = normalize(Vec3{1, rng.range(-.4f, .4f), rng.range(-.35f, .35f)});
                Vec3 n2 = normalize(Vec3{rng.range(-.42f, .42f), .18f, 1});
                for (auto& p : m.positions) {
                    float cut = std::max({1.f, std::abs(dot(p, n1)) / .68f, std::abs(dot(p, n2)) / .56f,
                                          std::abs(p.y) / .74f});
                    p *= 1.21f / cut + .023f * fbm(p * 4 + variation, 3);
                }
                geom_ops::compute_normals(m);
                geom_ops::compute_tangents(m);
            }
            for (size_t j = 0; j < m.positions.size(); ++j) {
                auto& a = m.attrs[j];
                a.height_above_ground = .3f + .40f * m.positions[j].z;
                a.sky_exposure = .65f + .34f * m.normals[j].z;
                a.color_jitter = .8f * fbm(variation + m.positions[j] * 2.f, 3);
                a.wear = .32f * wear;
            }
            proto.meshes.push_back(std::move(m));
            prototype(std::move(proto));
        }

        auto place = [&](Rng& rng, float x, float y, float radius, bool gravel = false) {
            bool block = radius > .175f;
            int id = block ? rng.range_int(0, 11) : radius > .05f ? rng.range_int(12, 18) : rng.range_int(19, 23);
            float h = radius * rng.range(.42f, .91f);
            float z = gravel ? roadbed(x, y) : ground(x, y);
            float wet = gravel ? 0 : saturate((stage(y) + .32f - z) * 2);
            InstanceState st;
            st.part_override = gravel ? verge : stone;
            st.moisture = wet * .46f;
            float shade = rng.range(.36f, 1.13f), cool = rng.range(.85f, 1.24f);
            st.tint_scale = Vec3{shade, shade * .98f, shade * cool};
            if (gravel || (radius < .05f && rng.chance(.5f))) st.material_override = mat_id(B::GravelRoad);
            else if (rng.chance(wear * (.08f + wet * .32f))) st.material_override = mat_id(B::SierraGraniteMossy);
            z += h * rng.range(-.23f, .32f);
            auto xf = Mat4::translation({x, y, z}) * Mat4::rotation_z(rng.uniform() * kTwoPi) *
                      Mat4::rotation_y(rng.range(-.52f, .52f)) *
                      Mat4::scale({radius, radius * rng.range(.54f, 1.f), h});
            asset.instances[first + id].add(xf, st);
        };

        for (int i = 0; i < 24500; ++i) {
            Rng rng(seed.child("screenings", i));
            float x = rng.range(-12, 12), y = rng.range(-road, road);
            if (i >= 15200) x = std::copysign(rng.range(12, reach - 2), x);
            if (rng.chance(.82f * (1 - smoothstep(.09f, .32f, rut(x, y))))) continue;
            float t = rng.uniform();
            place(rng, x, y, .006f + .034f * t * t * t, true);
        }
        for (float end : {-1.f, 1.f}) {
            Seed armor = seed.child("armor", end > 0);
            for (int i = 0; i < 9600; ++i) {
                Rng rng(armor.child("clast", i));
                float d = rng.range(.24f, 9.5f);
                float y = end * (mouth + d);
                float s = rng.chance(.5f) ? 1 : -1;
                float x = s * rng.range(.16f, side + flare + .5f);
                float t = rng.uniform();
                float radius = .011f + .13f * t * t * t * t;
                if (i < 176) {
                    d = rng.range(.5f, 6.4f);
                    y = end * (mouth + d);
                    x = s * (bank(y, s) + rng.range(-.29f, 1.68f));
                    radius = rng.range(.14f, .59f) * std::min(1.f, r / .8f);
                    if (gradient_noise(variation + Vec3{x, y, 0} * .84f) < -.22f) continue;
                }
                if (d < run && std::abs(x) > side - .39f + d * flare / run - radius * .42f) continue;
                if (d < apronLength(end) && std::abs(x) < r * .70f + radius * .5f) continue;
                if (std::abs(x) < bank(y, s) && rng.chance(.67f)) continue;
                place(rng, x, y, radius);
            }
            // A mix of smaller clasts settles in the lee of each wingwall.
            for (int i = 0; i < 430; ++i) {
                Rng rng(armor.child("toe", i));
                float d = rng.range(.12f, run);
                float x = side - .43f + .54f * d - rng.range(.04f, .49f);
                float y = end * (mouth + d);
                float radius = .023f + .19f * std::pow(rng.uniform(), 3.f);
                place(rng, rng.chance(.5f) ? x : -x, y, radius);
            }
            for (int i = 0; i < 7400; ++i) {
                Rng rng(armor.child("talus", i));
                float x = rng.range(-11, 11);
                float y = end * rng.range(road + .05f, 11);
                float d = std::abs(y) - mouth;
                if (std::abs(x) < side + .11f + clampf(d + .35f, 0, run) * flare / run) continue;
                float t = rng.uniform();
                float radius = .012f + .13f * t * t * t * t;
                if (i < 110 && d > -.7f) radius = rng.range(.16f, .55f);
                place(rng, x, y, radius);
            }
        }
    }

    void grasses() {
        uint32_t first = asset.instances.size();
        for (int i = 0; i < 14; ++i) {
            Seed tuft = seed.child("tussock", i);
            bool green = i < 7;
            CurveSet live, dry;
            live.material = mat_id(B::LiveGrass);
            dry.material = mat_id(B::DryGrass);
            live.part = dry.part = plants;
            Prototype proto;
            proto.name = green ? "Creek sedge" : "Bunchgrass";
            for (int j = 0; j < (green ? 136 : 84); ++j) {
                Rng blade(tuft.child("blade", j));
                Vec2 p = blade.disk();
                Vec3 lean{p.x, p.y, 0};
                Vec3 base = lean * .103f;
                float edge = length(p);
                float h = blade.range(.25f, .57f) * (green ? 1.f : .76f);
                float width = blade.range(.0012f, .0035f) * (green ? 1.18f : .79f);
                Vec3 bent = (lean + Vec3{.25f, 0, 0}) * h;
                bool old = blade.chance(green ? .055f + .25f * edge * edge : .9f);
                float droop = edge * edge * blade.range(.55f, 1.24f);
                auto point = [&](float t) {
                    return base + up * (h * (t - droop * t * t * t)) + bent * (t * (.18f + .82f * t));
                };
                auto& set = old ? dry : live;
                set.add_strand({base, point(.32f), point(.61f), point(.85f), point(1)},
                               {width, width, width * .82f, width * .48f, .00008f}, blade.range(-1, .92f));
            }
            for (int j = 0; j < 8; ++j) {
                Rng stem(tuft.child("panicle", j));
                Vec2 p = stem.disk();
                Vec3 base{p.x * .052f, p.y * .052f, 0};
                Vec3 tip = base * 3 + Vec3{.075f, 0, stem.range(.36f, .65f)};
                dry.add_strand({base, lerp(base, tip, .6f) - Vec3{.045f, 0, 0}, tip,
                                tip + normalize(tip) * .036f, tip + normalize(tip) * .065f},
                               {.0015f, .0012f, .0007f, .004f, .0004f}, stem.uniform());
            }
            proto.curves.push_back(std::move(live));
            proto.curves.push_back(std::move(dry));
            prototype(std::move(proto));
        }
        for (int i = 0; i < 33500; ++i) {
            Rng rng(seed.child("bank", i));
            float x = rng.range(-18, 18), y = std::copysign(rng.range(road + .05f, 19), rng.uniform() - .5f);
            float d = std::abs(y) - mouth;
            float edge = side + clampf((d + .135f) / run, 0, 1) * flare;
            if (d < -.05f && std::abs(x) < edge && d > -wall - .15f) continue;
            if (d > -.05f && d < run && std::abs(std::abs(x) - (edge - .215f)) < .245f) continue;
            if (d > -.05f && d < apronLength(y) + .1f && std::abs(x) < edge) continue;
            float z = ground(x, y);
            if (z < stage(y) - .025f) continue;
            Vec3 q = variation + Vec3{x, y, z};
            float wet = 1 - smoothstep(.12f, 1.23f, z - stage(y));
            float patchiness = fbm(q * .7f, 3) + .46f * gradient_noise(q * 2.6f);
            float fringe = 1 - smoothstep(.04f, .83f, z - stage(y));
            float density = .39f + 1.42f * patchiness + .28f * wet - .33f * fringe;
            if (d > 0 && d < run && std::abs(x) < edge + .42f) density += .44f;
            if (!rng.chance(density * (1 - .9f * env.burn_severity))) continue;
            bool green = rng.chance(.045f + .73f * wet + .32f * env.moisture + .22f * patchiness);
            float size = rng.range(.36f, 1.04f) * (1 + .69f * patchiness + .19f * wet - .37f * fringe);
            size *= (1 - .52f * env.burn_severity) * (.4f + .6f * smoothstep(road, road + .69f, std::abs(y)));
            InstanceState st;
            st.tint_scale = Vec3(rng.range(.46f, 1.04f)) * (green ? Vec3{.86f, 1, .77f} : Vec3{1, .94f, .71f});
            auto xf = Mat4::translation({x, y, z - .043f * size}) * Mat4::rotation_z(rng.uniform() * kTwoPi) *
                      Mat4::scale({size, size, size * (1 - .69f * env.snow_load)});
            asset.instances[first + (green ? 0 : 7) + rng.range_int(0, 6)].add(xf, st);
        }
    }

    void debris() {
        CurveSet wood;
        wood.name = "Stranded branches";
        wood.part = litter;
        wood.material = mat_id(B::PonderosaBarkOuter);
        wood.type = CurveSet::CurveType::RoundBSpline;
        for (int i = 0; i < 178; ++i) {
            Rng rng(seed.child("wrack", i));
            float end = rng.chance(.5f) ? 1 : -1;
            float y = end * (mouth + rng.range(.31f, 7.7f));
            float x = (rng.chance(.5f) ? -1 : 1) * rng.range(r * .84f, side + .42f);
            if (std::abs(y) - mouth < run && std::abs(x) > side - .62f) continue;
            float z = ground(x, y);
            if (z < stage(y) - .034f) continue;
            Vec3 a{x, y, z}, b = a + Vec3{rng.range(-.22f, .23f), rng.range(.11f, .63f), 0};
            b.z = ground(b.x, b.y);
            Vec3 c = lerp(a, b, .46f) + Vec3{.025f, .02f, rng.range(.01f, .065f)};
            float w = rng.range(.004f, .021f);
            wood.add_strand({a, c, b}, {w, w * .74f, w * .37f}, rng.range(-.86f, .83f));
            wood.add_strand({c, lerp(c, b, .6f) + Vec3{.106f, -.02f, .08f}}, {.37f * w, .15f * w});
        }
        if (!wood.empty()) asset.curves.push_back(std::move(wood));
    }

    // Riparian scrub grows in stools. Leaves alternate along the current year's shoots.
    void willows() {
        PartId brush = asset.register_part("Bank willow", "vegetation.shrub");
        uint32_t first = asset.instances.size();
        for (int i = 0; i < 6; ++i) {
            Prototype shrub;
            shrub.name = "Streamside willow";
            Mesh leaves = surface("Willow leaves", B::LiveGrass, brush);
            leaves.double_sided = true;
            CurveSet stems;
            stems.material = mat_id(B::PonderosaBarkOuter);
            stems.type = CurveSet::CurveType::RoundBSpline;
            stems.part = brush;
            for (int j = 0; j < 19; ++j) {
                Seed shoot = seed.child("willow", i).child("cane", j);
                Rng rng(shoot);
                Vec2 v = rng.disk();
                Vec3 dir{v.x, v.y, 0};
                float height = rng.range(1.55f, 2.63f) * (1 - .39f * dot(v, v));
                auto stalk = [&](float t) {
                    return dir * (.105f + t * (2.23f - .75f * t)) + up * (height * t);
                };
                stems.add_strand({stalk(0), stalk(.31f), stalk(.7f), stalk(1)},
                                 {.029f, .018f, .008f, .0014f});
                for (int k = 0; k < 16; ++k) {
                    Rng twig(shoot.child("spray", k));
                    float t = .19f + .051f * k;
                    Vec3 a = stalk(t), facing = twig.unit_sphere();
                    facing.z = twig.range(.42f, 1.25f);
                    Vec3 b = a + (facing + dir * .29f) * (.64f - .27f * t);
                    Vec3 mid = lerp(a, b, .51f) + up * .081f;
                    stems.add_strand({a, mid, b}, {.004f, .0027f, .0008f});
                    float angle = twig.range(0, kTwoPi);
                    for (int n = 0; n < 19; ++n) {
                        angle += 2.4f;
                        float f = .21f + .043f * n;
                        Vec3 root = lerp(lerp(a, mid, f), lerp(mid, b, f), f);
                        Vec3 axis{std::cos(angle), std::sin(angle), twig.range(-.7f, .64f)};
                        Vec3 tip = root + (axis + facing * .46f) * twig.range(.077f, .147f);
                        Vec3 blade = lerp(root, tip, .43f) + up * .022f;
                        Vec3 width = normalize(cross(tip - root, up + twig.unit_sphere() * .77f)) * twig.range(.012f, .026f);
                        uint32_t l = leaves.positions.size();
                        leaves.positions.insert(leaves.positions.end(), {root, blade - width, tip, blade + width});
                        leaves.indices.insert(leaves.indices.end(), {l, l + 1, l + 2, l, l + 2, l + 3});
                        SurfaceAttrs attrs;
                        attrs.color_jitter = twig.range(-.93f, .95f);
                        attrs.sky_exposure = t;
                        leaves.attrs.insert(leaves.attrs.end(), 4, attrs);
                    }
                }
            }
            geom_ops::compute_tangents(leaves);
            shrub.meshes.push_back(std::move(leaves));
            shrub.curves.push_back(std::move(stems));
            prototype(std::move(shrub));
        }
        for (int i = 0; i < 614; ++i) {
            Rng rng(seed.child("copse", i));
            float x = rng.range(-21, 21), y = std::copysign(rng.range(mouth + .65f, 23), rng.uniform() - .5f);
            if (i >= 490) {
                x = std::copysign(rng.range(1.85f, 8), x);
                y = std::copysign(rng.range(17, reach - 1), y);
            }
            if (std::abs(x) < side + .53f && std::abs(y) < 19) continue;
            float d = std::abs(y) - mouth;
            if (y > 0 && y < 18 && std::abs(x) < side + d * .63f) continue;
            float size = rng.range(.27f, 1.54f) * smoothstep(1.5f, 8.f, d);
            if (d < 4.5f) size = rng.range(.18f, .46f);
            if (y > 0) size *= .61f;
            if (d < 4.5f && std::abs(x) < side + flare + .6f) continue;
            if (rng.chance(.75f * env.burn_severity)) continue;
            float z = ground(x, y);
            if (z < stage(y) - .06f) continue;
            float k = size * (1 - .52f * env.burn_severity);
            InstanceState st;
            st.tint_scale = Vec3{.65f, .8f, .59f} * rng.range(.51f, .99f);
            auto xf = Mat4::translation({x, y, z - .16f * k}) * Mat4::rotation_z(rng.uniform() * kTwoPi) *
                      Mat4::scale({k, k, k * rng.range(.94f, 1.83f)});
            asset.instances[first + rng.range_int(0, 5)].add(xf, st);
        }
    }
};

bool generate(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out = AssetGeometry{};
    out.asset_name = "concrete_culvert";
    out.category = "infrastructure";
    Crossing c(out, seed, env, params);
    c.earthworks();
    c.barrel();
    for (float end : {-1.f, 1.f}) c.portals(end);
    // Auto-frame the civil structure independently of the reach and the surrounding habitat.
    out.bounds = geom_ops::compute_asset_bounds(out);
    c.creek();
    c.roadway();
    c.granite();
    c.grasses();
    c.debris();
    c.willows();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("concrete_culvert", "infrastructure",
                    "Reinforced concrete pipe under a crowned gravel road with rock-armored approaches", generate)
