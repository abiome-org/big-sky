#include "sierra/geom_ops.hpp"
#include "sierra/plugin.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <vector>

namespace {
using namespace sierra;
using B = BuiltinMaterial;
using Cut = CutoutVolume;
constexpr Vec3 up{0, 0, 1};

Vec4 mix(Vec4 a, Vec4 b, float t) {
    return a * (1 - t) + b * t;
}
Vec4 tone(Vec4 a, float gain) {
    return a * std::max(.08f, gain);
}
float bell(float x) {
    return std::exp(-x * x);
}
Vec4 reflectance(const PhysicalMaterial& m) {
    return {m.reflectance.to_linear_srgb(), m.reflectance.nir_850nm()};
}

// Nearest jittered site. Each site carries one planar break surface, so a
// displaced sheet resolves into flat facets with sharp intersections.
struct Site {
    Vec3 delta;
    Seed key;
    float edge;
};
Site nearest(Seed seed, Vec3 p) {
    Vec3 base{std::floor(p.x), std::floor(p.y), std::floor(p.z)};
    float d1 = 1e9f, d2 = 1e9f;
    Site s{};
    for (int k = -1; k <= 1; ++k)
        for (int j = -1; j <= 1; ++j)
            for (int i = -1; i <= 1; ++i) {
                Vec3 c = base + Vec3(i, j, k);
                Seed key = seed.child(uint64_t(int(c.x) + 4096) << 40 | uint64_t(int(c.y) + 4096) << 20 |
                                      uint64_t(int(c.z) + 4096));
                Rng r(key);
                float x = r.uniform();
                float y = r.uniform();
                float z = r.uniform();
                Vec3 d = p - c - Vec3{x, y, z};
                float l = length(d);
                if (l < d1) {
                    d2 = d1;
                    d1 = l;
                    s.delta = d;
                    s.key = key;
                } else
                    d2 = std::min(d2, l);
            }
    s.edge = d2 - d1;
    return s;
}
float facet(Seed seed, Vec3 p, float tilt) {
    Site s = nearest(seed, p);
    Rng r(s.key.child("plane"));
    float h = r.range(-1, 1);
    return h + tilt * dot(r.unit_sphere(), s.delta);
}

// Convex joint block: a box truncated by random cleavage planes. Vertices are
// shared within a face and split between faces, leaving fresh, sharp arrises.
Mesh shard(Seed seed, int cuts, int levels, MaterialId mat, PartId part) {
    Rng r(seed);
    std::vector<std::vector<Vec3>> faces;
    Vec3 e{1, r.range(.55f, .95f), 0};
    e.z = r.range(.32f, .72f);
    for (int a = 0; a < 3; ++a)
        for (float s : {-1.f, 1.f}) {
            int b = (a + 1) % 3, c = (a + 2) % 3;
            std::vector<Vec3> f;
            for (auto [u, v] : {std::pair{-1.f, -1.f}, {1.f, -1.f}, {1.f, 1.f}, {-1.f, 1.f}}) {
                Vec3 p;
                p[a] = s * e[a];
                p[b] = u * s * e[b];
                p[c] = v * e[c];
                f.push_back(p);
            }
            faces.push_back(f);
        }
    for (int i = 0; i < cuts; ++i) {
        Vec3 n = r.unit_sphere();
        float d = r.range(.52f, .92f) * length(n * e);
        std::vector<Vec3> rim;
        std::vector<std::vector<Vec3>> next;
        for (auto& f : faces) {
            std::vector<Vec3> kept;
            for (size_t k = 0; k < f.size(); ++k) {
                Vec3 p = f[k], q = f[(k + 1) % f.size()];
                float a = dot(n, p) - d, b = dot(n, q) - d;
                if (a <= 0) kept.push_back(p);
                if ((a < 0) != (b < 0)) {
                    Vec3 x = lerp(p, q, a / (a - b));
                    kept.push_back(x);
                    rim.push_back(x);
                }
            }
            if (kept.size() > 2) next.push_back(std::move(kept));
        }
        if (rim.size() > 2) {
            Vec3 c;
            for (Vec3 p : rim) c += p / float(rim.size());
            Basis basis = Basis::from_normal(n);
            std::vector<std::pair<float, Vec3>> keyed;
            keyed.reserve(rim.size());
            for (Vec3 p : rim) {
                float ang = std::atan2(dot(p - c, basis.bitangent), dot(p - c, basis.tangent));
                keyed.push_back({std::isfinite(ang) ? ang : 0.f, p});
            }
            std::sort(keyed.begin(), keyed.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
            rim.clear();
            for (const auto& kv : keyed) rim.push_back(kv.second);
            next.push_back(std::move(rim));
        }
        faces = std::move(next);
    }
    Mesh m;
    m.default_material = mat;
    m.default_part = part;
    auto split = [&](auto&& self, Vec3 a, Vec3 b, Vec3 c, int level) -> void {
        if (level) {
            Vec3 d = (a + b) * .5f, f = (b + c) * .5f, g = (c + a) * .5f;
            self(self, a, d, g, level - 1);
            self(self, d, b, f, level - 1);
            self(self, g, f, c, level - 1);
            self(self, d, f, g, level - 1);
            return;
        }
        uint32_t base = m.positions.size();
        Vec3 n = normalize(cross(b - a, c - a));
        for (Vec3 p : {a, b, c}) {
            float rough = .045f * gradient_noise(p * 3.1f) + .02f * gradient_noise(p * 8);
            m.positions.push_back(p * (1 + rough));
            m.normals.push_back(n);
            m.uvs.push_back({p.x, p.y});
        }
        m.indices.insert(m.indices.end(), {base, base + 1, base + 2});
    };
    for (auto& f : faces) {
        Vec3 c;
        for (Vec3 p : f) c += p / float(f.size());
        for (size_t k = 0; k < f.size(); ++k) split(split, c, f[k], f[(k + 1) % f.size()], levels);
    }
    return m;
}

struct Sinkhole {
    AssetGeometry& out;
    Seed seed;
    EnvState env;
    float radius, depth, reach;
    float water_z;
    Vec3 offset;
    Vec2 pond{1.5f, -2.3f};
    std::vector<float> beds;
    std::vector<float> lawn; // Turf cover at each vertex of the ground sheet
    Vec4 turf, topsoil, clay, lime, mud;
    MaterialId sod, earth, rock, murk, root_mat;
    PartId turf_part = out.register_part("Cracked turf rim", "geology.disturbed.sinkhole_rim");
    PartId clay_part = out.register_part("Exposed red clay", "geology.disturbed.soil_scarp");
    PartId rock_part = out.register_part("Fractured limestone wall", "geology.bedrock.karst");
    PartId debris_part = out.register_part("Slumped collapse cone", "geology.disturbed.rubble");
    PartId block_part = out.register_part("Limestone collapse blocks", "geology.disturbed.boulder");
    PartId chunk_part = out.register_part("Tilted turf chunks", "geology.disturbed.turf_block");
    PartId water_part = out.register_part("Murky rainwater pond", "water.pond");
    PartId root_part = out.register_part("Severed roots", "vegetation.root");
    PartId grass_part = out.register_part("Pasture grass", "vegetation.grass");

    Sinkhole(AssetGeometry& asset, Seed key, const AssetParams& params, const EnvState& state)
        : out(asset), seed(key), env(state), radius(.5f * clampf(params.get_float("diameter", 14), 6, 24)),
          depth(clampf(params.get_float("depth", 4.5f), 2.5f, 7)), reach(radius + 2.7f),
          water_z(-depth + .06f + .7f * state.moisture) {
        offset = Rng(seed.child("karst")).unit_sphere() * 19;
        auto& t = out.terrain_hint;
        t.slope_deg = -13;
        t.relief_amplitude = 0;
        t.patch_radius = 26;
        t.ground_material = t.accent_material = mat_id(B::MossLichen);
        t.accent_radius = 13;
        t.grass_density = 1.3f;
        t.preferred_camera_dist = 14;
        t.preferred_target_z = -1.4f;
        // The trough only clears terrain from beneath the sculpted sheet.
        Cut pit;
        pit.kind = Cut::Kind::ChannelTrough;
        pit.half_extents = {reach - 1.45f, .14f * reach, depth + 2};
        pit.target_z = -depth - 2.6f;
        pit.blend_width = .7f;
        pit.surface_material = mat_id(B::DampSoil);
        // Crossed trenches approximate the circular outline.
        for (int k = 0; k < 12; ++k) {
            float a = k * kPi / 12;
            pit.axis_x = {std::cos(a), std::sin(a), 0};
            pit.axis_y = {-std::sin(a), std::cos(a), 0};
            out.cutouts.push_back(pit);
        }
        Rng r(seed.child("beds"));
        for (float z = -depth - 2; z < 1.5f;) {
            beds.push_back(z);
            z += r.range(.2f, .72f);
        }
        materials();
    }

    void materials() {
        auto& lib = out.custom_materials;
        sod = mat_id(B::MossLichen);
        turf = reflectance(lib.get(sod));
        auto m = lib.get(mat_id(B::SierraSoil));
        m.name = "Residual red clay";
        m.reflectance = Spectrum12::from_rgb_and_nir({.222f, .088f, .038f}, .29f);
        m.weathering_tint = {.15f, .066f, .032f};
        m.bump_scale = 31;
        m.bump_strength = .46f;
        clay = reflectance(m);
        earth = lib.register_material(m);
        m = lib.get(mat_id(B::LimeMortar));
        m.name = "Buff karst limestone";
        m.reflectance = Spectrum12::from_rgb_and_nir({.37f, .31f, .218f}, .4f);
        m.weathering_tint = {.2f, .115f, .062f};
        m.bump_scale = 17;
        m.bump_strength = .46f;
        m.density_kg_m3 = 2580;
        lime = reflectance(m);
        rock = lib.register_material(m);
        auto w = lib.get(mat_id(B::ShallowWater));
        w.name = "Clay-laden rainwater";
        w.reflectance = Spectrum12::from_rgb_and_nir({.215f, .142f, .072f}, .06f);
        w.transmittance = Spectrum12::from_rgb_and_nir({.13f, .07f, .025f}, .004f);
        w.bump_strength = .02f;
        murk = lib.register_material(w);
        auto wood = lib.get(mat_id(B::WeatheredTimber));
        wood.name = "Severed root";
        wood.reflectance = Spectrum12::from_rgb_and_nir({.13f, .078f, .042f}, .27f);
        root_mat = lib.register_material(wood);
        topsoil = {.066f, .045f, .027f, .12f};
        mud = {.092f, .046f, .024f, .1f};
    }

    float natural(float x, float y) const {
        return geom_ops::sample_terrain_height(x, y, out.terrain_hint, {}, seed);
    }
    // The rim fails in scallops, each controlled by one released block.
    float rim(float a) const {
        Vec3 p = Vec3{std::cos(a), std::sin(a), 0};
        float bite = facet(seed.child("scallop"), p * 3.1f + Vec3(9), .9f);
        return radius * (1 + .055f * fbm(p * 1.7f + offset, 3)) + .27f * bite + .1f * fbm(p * 9 + offset, 2);
    }
    // Lower the debris floor toward the choked throat beneath the pond.
    float floor(float x, float y) const {
        Vec3 p{x, y, 0};
        float n = fbm(p * .62f + offset, 4);
        float r = std::hypot(x - pond.x, y - pond.y);
        float z = -depth - .5f + 2.3f * std::pow(saturate(r / (radius * 1.12f)), 1.25f);
        float cone = std::hypot((x - 2.2f) / 2.8f, (y - 2.4f) / 2.1f);
        z += 1.45f * bell(cone * 1.15f) * (1 + .45f * n);
        z += .2f * n + .09f * std::abs(facet(seed.child("clump"), p * 1.7f, 1)) + .03f * gradient_noise(p * 5);
        return z;
    }
    // Arcuate tension cracks concentric to the scarp, with settled slivers.
    void cracks(float a, float beyond, float& drop, float& gape) const {
        Vec3 p{std::cos(a), std::sin(a), 0};
        drop = gape = 0;
        for (int k = 0; k < 3; ++k) {
            float open = smoothstep(.04f, .24f, fbm(p * 2.6f + Vec3(k * 7.f) + offset, 2) - .035f * k);
            float at = .38f + .6f * k + .85f * fbm(p * 2.6f + Vec3(3 + k * 5.f) + offset, 4);
            float w = (.012f + .014f * (2 - k)) * open;
            gape = std::max(gape, open * (1 - smoothstep(w, w + .045f, std::abs(beyond - at))));
            drop += open * (.06f - .017f * k) * (1 - smoothstep(-.02f, .06f, beyond - at));
        }
    }

    struct Block {
        float depth, crack, tone;
    };
    Block bedrock(float s, float z) const {
        size_t row = std::upper_bound(beds.begin(), beds.end(), z + .07f * fbm(Vec3{s * .5f, 0, 2} + offset, 3)) -
                     beds.begin();
        row = std::clamp<size_t>(row, 1, beds.size() - 1);
        float lo = beds[row - 1], hi = beds[row];
        Seed layer = seed.child("layer", row);
        Rng lr(layer);
        float shift = lr.uniform();
        float ledge = lr.range(-.2f, .2f);
        float width = lr.range(.55f, 1.9f);
        float u = s / width + shift + .3f * gradient_noise(Vec3{s * .9f, z * .6f, 4}) + .07f * gradient_noise(Vec3{s, z, 0} * 3);
        float c = std::floor(u);
        Rng r(layer.child("block", uint64_t(int(c) + 256)));
        float protrude = r.range(-.12f, .12f), yaw = r.range(-.25f, .25f), pitch = r.range(-.2f, .25f);
        float joint = std::min(u - c, c + 1 - u) * width, seam = std::min(z - lo, hi - z);
        // Joints open unevenly; many are tight or healed with calcite.
        float open = smoothstep(-.2f, .35f, fbm(Vec3{s, z, 8} * .7f + offset, 3));
        Block b;
        b.depth = ledge + protrude + yaw * (u - c - .5f) * width + pitch * (z - .5f * (lo + hi));
        // Solution widens both joints and bedding into dark slots.
        b.crack = std::max((.35f + .65f * open) * (1 - smoothstep(.01f, .07f, seam)),
                           open * (1 - smoothstep(.005f, .06f, joint)));
        b.tone = r.range(-.15f, .12f);
        Vec3 p{s, z, 0};
        b.depth += .085f * facet(seed.child("chip"), p * 1.9f, .95f) + .03f * facet(seed.child("spall"), p * 5, .9f) +
                   .16f * fbm(p * .55f + offset, 3);
        return b;
    }

    void sheet() {
        constexpr int around = 760, apron = 42, lip = 8, wall = 60, bowl = 40;
        constexpr int rows = apron + lip + wall + bowl;
        Mesh m;
        m.name = "Collapse surface";
        m.default_material = earth;
        m.default_part = clay_part;
        std::vector<uint8_t> kind; // 0 turf, 1 clay, 2 limestone, 3 debris
        for (int i = 0; i < around; ++i) {
            float a = kTwoPi * i / around;
            Vec3 dir{std::cos(a), std::sin(a), 0};
            float edge = rim(a), arc = a * radius;
            // Unwrap noise on the circle so the wall closes without a seam.
            Vec3 ring = dir * radius;
            float contact = -1.35f + .5f * fbm(ring * .42f + offset, 3);
            float foot_r = edge - .75f - .3f * fbm(ring * .6f + Vec3(5) + offset, 3);
            Vec3 foot = dir * foot_r;
            foot.z = floor(foot.x, foot.y);
            float top = natural(dir.x * edge, dir.y * edge);
            float sag, gape;
            cracks(a, 0, sag, gape);
            for (int j = 0; j < rows; ++j) {
                Vec3 p;
                Vec4 col;
                float wet = 0;
                uint8_t k = 0;
                if (j < apron) {
                    float t = float(j) / (apron - 1);
                    float r = lerpf(reach, edge, std::pow(t, .85f));
                    p = dir * r;
                    float beyond = r - edge, drop, gap;
                    cracks(a, beyond, drop, gap);
                    float n = fbm(p * 1.3f + offset, 3);
                    float hump = .012f + .035f * std::max(0.f, n + .3f * gradient_noise(p * 6));
                    p.z = natural(p.x, p.y) + lerpf(-.01f, hump, smoothstep(0, 1.1f, reach - r)) - drop -
                          .11f * std::exp(-beyond * 1.6f) - .24f * gap;
                    col = mix(tone(turf, 1 + .3f * n * smoothstep(0, .8f, reach - r)), topsoil, gap);
                    // Heave exposes soil where a sliver has pulled away.
                    float torn = smoothstep(.3f, .62f, gradient_noise(p * 2.1f + offset) + .5f * std::exp(-beyond * 3));
                    col = mix(col, tone(clay, .72f), .75f * torn);
                    k = gap + torn > .5f ? 1 : 0;
                } else if (j < apron + lip) {
                    // Root-bound turf projects past the clay it once rested on.
                    float t = float(j - apron + 1) / lip;
                    float hang = .2f + .16f * fbm(ring * 1.3f + offset, 3);
                    float r = edge + .035f * std::sin(kPi * std::min(1.f, 2 * t)) - .03f * t +
                              hang * smoothstep(.42f, 1, t) + .035f * gradient_noise(Vec3{arc * 5, t * 3, 0});
                    p = dir * r;
                    p.z = top - sag - .11f - .3f * smoothstep(0, .85f, t) - .05f * t * gradient_noise(ring * 4);
                    col = mix(turf, topsoil, smoothstep(.02f, .3f, t));
                    k = t < .2f ? 0 : 1;
                } else if (j < apron + lip + wall) {
                    float t = float(j - apron - lip + 1) / wall;
                    float zt = top - sag - .43f;
                    float z = lerpf(zt, foot.z - .1f, t);
                    float below = z - top;
                    float bed_z = z - contact;
                    float is_rock = smoothstep(.07f, -.07f, below - contact + .12f * gradient_noise(ring * 1.9f));
                    Block b = bedrock(arc, z);
                    float rill = ridged_fbm({arc * 1.5f, z * .28f, 3}, 3);
                    float ped = facet(seed.child("ped"), Vec3{arc, z, 0} * 3.3f, .8f);
                    float soil = -.16f * rill + .06f * ped + .14f * fbm(Vec3{arc * .8f, z * .8f, 0} + offset, 3);
                    float lean = .25f - .5f * smoothstep(0, .45f, t) - .55f * smoothstep(.55f, 1, t);
                    // Clay retreats above the sill of competent limestone.
                    float sill = -.34f * is_rock;
                    float relief = lerpf(soil, b.depth - .13f * b.crack, is_rock);
                    float seam = smoothstep(0, .08f, t) * (1 - .8f * smoothstep(.9f, 1, t));
                    p = dir * (edge + lean + sill + -relief * seam);
                    p.z = z;
                    float stain = saturate(.38f + 1.1f * fbm(Vec3{arc * 1.8f, z * .24f, 6} + offset, 3) + .35f * bed_z);
                    Vec4 red = tone(clay, 1 + .3f * ped * .5f - .3f * rill + .25f * fbm(Vec3{arc, z * 3, 0} * .8f + offset, 3));
                    red = mix(topsoil, red, smoothstep(-.28f, -.72f, below + .18f * gradient_noise(ring * 2.2f)));
                    Vec4 pale = tone(lime, 1 + b.tone + .16f * gradient_noise(Vec3{arc, z, 1} * 3));
                    pale = mix(pale, tone(clay, .9f), .72f * saturate(stain + .55f * b.crack));
                    pale = tone(pale, 1 - .52f * b.crack);
                    col = mix(red, pale, is_rock);
                    wet = .35f * smoothstep(1.5f, .2f, z - water_z) + .3f * smoothstep(.2f, .5f, stain - .5f) * env.moisture;
                    k = is_rock > .5f ? 2 : 1;
                } else {
                    float t = float(j - apron - lip - wall + 1) / bowl;
                    float r = foot_r * (1 - std::pow(t, .92f));
                    p = dir * r;
                    p.z = floor(p.x, p.y);
                    float n = fbm(p * 1.6f + offset, 4);
                    float lump = facet(seed.child("clump"), Vec3{p.x, p.y, 0} * 1.7f, 0);
                    col = mix(tone(clay, 1 + .5f * n + .15f * lump), topsoil, saturate(.25f + 1.2f * n * lump));
                    col = mix(col, lime, .3f * smoothstep(.1f, .5f, gradient_noise(p * 3.3f)));
                    wet = smoothstep(.75f, .03f, p.z - water_z + .2f * n);
                    col = mix(col, mud, wet);
                    k = 3;
                }
                m.positions.push_back(p);
                m.uvs.push_back({arc, p.z});
                m.vertex_albedo.push_back(col);
                SurfaceAttrs at;
                at.moisture = .8f * wet;
                at.color_jitter = .5f * gradient_noise(p * 2.4f);
                m.attrs.push_back(at);
                kind.push_back(k);
                lawn.push_back(j < apron && !k ? 1 : 0);
            }
        }
        const MaterialId mats[]{sod, earth, rock, earth};
        const PartId parts[]{turf_part, clay_part, rock_part, debris_part};
        for (uint32_t i = 0; i < around; ++i)
            for (uint32_t j = 0; j + 1 < rows; ++j) {
                uint32_t a = i * rows + j, b = ((i + 1) % around) * rows + j, c = b + 1, d = a + 1;
                if (j + 2 == rows)
                    m.indices.insert(m.indices.end(), {a, d, b});
                else if ((i + j) & 1)
                    m.indices.insert(m.indices.end(), {a, d, b, b, d, c});
                else
                    m.indices.insert(m.indices.end(), {a, c, b, a, d, c});
                for (int k = 0; k < (j + 2 == rows ? 1 : 2); ++k) {
                    m.face_materials.push_back(mats[kind[a]]);
                    m.face_parts.push_back(parts[kind[a]]);
                }
            }
        geom_ops::compute_normals(m);
        out.meshes.push_back(std::move(m));

        Mesh w;
        w.name = "Pond";
        w.default_material = murk;
        w.default_part = water_part;
        w.positions.push_back({pond.x, pond.y, water_z});
        w.uvs.push_back({0, 0});
        for (int i = 0; i < 160; ++i) {
            float a = kTwoPi * i / 160, r = 0;
            while (r < radius - 1.2f && floor(pond.x + r * std::cos(a), pond.y + r * std::sin(a)) < water_z) r += .05f;
            // Carry the sheet of water a little into the bank.
            r += .16f;
            w.positions.push_back({pond.x + r * std::cos(a), pond.y + r * std::sin(a), water_z});
            w.uvs.push_back({r * std::cos(a), r * std::sin(a)});
            w.indices.insert(w.indices.end(), {0u, uint32_t(i + 1), uint32_t((i + 1) % 160 + 1)});
        }
        geom_ops::compute_normals(w);
        out.meshes.push_back(std::move(w));
    }

    CurveSet blades(Seed key, Vec2 half, int count, bool live, float z) const {
        CurveSet c;
        c.material = mat_id(live ? B::LiveGrass : B::DryGrass);
        c.part = grass_part;
        Rng r(key);
        for (int i = 0; i < count; ++i) {
            Vec2 d = r.disk();
            float h = r.range(.07f, .24f), w = r.range(.0012f, .0026f), tint = r.range(-.8f, .8f);
            Vec2 bend = r.disk();
            Vec3 base{d.x * half.x, d.y * half.y, z};
            Vec3 lean = Vec3{bend.x * .6f + .15f, bend.y * .6f, 0} * h;
            c.add_strand({base, base + lean * .25f + up * (h * .6f), base + lean + up * (h * .93f)},
                         {w, w * .8f, .0002f}, tint);
        }
        return c;
    }
    float cured() const { return saturate(.42f + 1.5f * std::abs(env.season - .4f) - .3f * env.moisture); }

    // Slabs of sod that parted along the tension cracks and rode down intact.
    void chunks() {
        std::array<InstanceGroup, 5> groups;
        for (int k = 0; k < 5; ++k) {
            Seed key = seed.child("chunk", k);
            Rng r(key);
            float sy = r.range(.55f, .85f), sz = r.range(.3f, .46f);
            Mesh m;
            m.default_material = earth;
            m.default_part = chunk_part;
            constexpr int n = 15;
            std::vector<uint8_t> grassy;
            for (int f = 0; f < 6; ++f) {
                int ax = f / 2, bx = (ax + 1) % 3, cx = (ax + 2) % 3;
                float s = f % 2 ? 1.f : -1.f;
                uint32_t base = m.positions.size();
                for (int j = 0; j <= n; ++j)
                    for (int i = 0; i <= n; ++i) {
                        Vec3 p;
                        p[ax] = s;
                        p[bx] = (2.f * i / n - 1) * s;
                        p[cx] = 2.f * j / n - 1;
                        // Superellipsoid rounding, then taper toward the torn base.
                        float l = std::pow(std::pow(std::abs(p.x), 7.f) + std::pow(std::abs(p.y), 7.f) +
                                           std::pow(std::abs(p.z), 7.f), 1 / 7.f);
                        p = p / l;
                        float h = p.z;
                        Vec3 q = p * Vec3{1, sy, sz};
                        float shrink = 1 - .24f * smoothstep(.5f, -1, h);
                        q.x *= shrink;
                        q.y *= shrink;
                        float rough = .11f * facet(key, q * 3.7f, .9f) + .1f * fbm(q * 2.2f + offset, 3);
                        Vec3 side{p.x, p.y, 0};
                        q += side * rough * (h > .8f ? .5f : 1.f);
                        q.z += .05f * gradient_noise(q * 3 + offset);
                        m.positions.push_back(q);
                        m.uvs.push_back({q.x, q.y});
                        float skin = smoothstep(.55f, .8f, h + .12f * gradient_noise(q * 6));
                        float loam = smoothstep(-.35f, .35f, h + .3f * gradient_noise(q * 3));
                        m.vertex_albedo.push_back(mix(mix(tone(clay, 1 + rough), topsoil, loam), turf, skin));
                        grassy.push_back(skin > .5f);
                    }
                for (int j = 0; j < n; ++j)
                    for (int i = 0; i < n; ++i) {
                        uint32_t a = base + j * (n + 1) + i, b = a + 1, c = b + n + 1, d = a + n + 1;
                        m.indices.insert(m.indices.end(), {a, b, c, a, c, d});
                        for (int t = 0; t < 2; ++t) m.face_materials.push_back(grassy[a] ? sod : earth);
                    }
            }
            geom_ops::compute_normals(m);
            Prototype p;
            p.name = "Sod slab";
            p.meshes.push_back(std::move(m));
            float dry = cured();
            p.curves.push_back(blades(key.child("live"), {.85f, .85f * sy}, int(190 * (1 - dry)) + 4, true, sz * .93f));
            p.curves.push_back(blades(key.child("dry"), {.85f, .85f * sy}, int(190 * dry) + 4, false, sz * .93f));
            groups[k].prototype_index = out.add_prototype(std::move(p));
        }
        for (int i = 0; i < 40; ++i) {
            Rng r(seed.child("slab", i));
            float a = r.range(0, kTwoPi), size = r.range(.28f, .8f), yaw = r.range(-.5f, .5f);
            float edge = rim(a);
            bool perched = i < 15;
            float rr = perched ? edge - r.range(.05f, .4f) : r.range(.35f, .88f) * edge;
            Vec3 p{std::cos(a) * rr, std::sin(a) * rr, 0};
            // Perched slabs hinge down over the scarp; fallen ones lie at any angle.
            float tilt = perched ? r.range(.35f, .75f) : r.range(-.85f, .85f);
            if (perched)
                p.z = natural(std::cos(a) * edge, std::sin(a) * edge) - .32f - .3f * size - .35f * tilt;
            else {
                p.z = floor(p.x, p.y) + .16f * size;
                if (p.z < water_z + .02f) continue;
            }
            Vec3 hinge{-std::sin(a), std::cos(a), 0};
            InstanceState st;
            st.instance_id = 5000 + i;
            st.tint_scale = Vec3(r.range(.8f, 1.12f));
            groups[i % 5].add(Mat4::translation(p) * Mat4::rotation_axis(hinge, -tilt) * Mat4::rotation_z(a + yaw) *
                                  Mat4::scale(size), st);
        }
        for (auto& g : groups)
            if (g.count()) out.instances.push_back(std::move(g));
    }

    void rubble() {
        constexpr int kinds = 9;
        std::array<InstanceGroup, kinds> stones, clods;
        for (int k = 0; k < kinds; ++k) {
            Prototype p;
            p.name = "Limestone block";
            p.meshes.push_back(shard(seed.child("shard", k), 9 + k % 5, k < 5 ? 2 : 1, rock, block_part));
            stones[k].prototype_index = out.add_prototype(std::move(p));
            if (k > 3) continue;
            RockOptions o;
            o.subdivisions = 2;
            o.ridge_strength = .3f;
            o.micro_roughness = .12f;
            o.fracture_strength = .3f;
            o.material = earth;
            o.part = debris_part;
            Prototype c;
            c.name = "Clay clod";
            c.meshes.push_back(geom_ops::make_displaced_rock(seed.child("clod", k), {1, .85f, .7f}, o));
            clods[k].prototype_index = out.add_prototype(std::move(c));
        }
        double mass = 0;
        for (int i = 0; i < 9000; ++i) {
            Rng r(seed.child("clast", i));
            float a = r.range(0, kTwoPi), u = r.uniform();
            float rr = (rim(a) - .7f) * std::sqrt(u);
            Vec3 p{std::cos(a) * rr, std::sin(a) * rr, 0};
            p.z = floor(p.x, p.y);
            float n = fbm(p * .8f + offset, 3);
            float toe = smoothstep(.55f, .97f, std::sqrt(u));
            if (!r.chance(.3f + .5f * toe + n)) continue;
            bool stone = r.chance(.42f + .22f * toe);
            float size = .03f + (stone ? .4f : .16f) * std::pow(r.uniform(), stone ? 5.f : 3.f);
            if (i < 30) size = r.range(.32f, .72f), stone = true;
            p.z += size * r.range(-.05f, .4f);
            if (p.z + size * .4f < water_z) continue;
            Vec3 axis = r.unit_sphere();
            float angle = r.range(-1.1f, 1.1f), yaw = r.range(0, kTwoPi);
            InstanceState st;
            st.instance_id = i;
            float v = r.range(.66f, 1.12f), red = r.uniform() * r.uniform();
            st.tint_scale = stone ? Vec3{v * (1 - .12f * red), v * (1 - .38f * red), v * (1 - .55f * red)} : Vec3(v);
            st.nir_scale = v;
            st.moisture = .5f * smoothstep(.5f, 0, p.z - water_z);
            Mat4 xf = Mat4::translation(p) * Mat4::rotation_axis(axis, angle) * Mat4::rotation_z(yaw) * Mat4::scale(size);
            if (stone)
                stones[size > .14f ? r.range_int(0, 4) : r.range_int(5, kinds - 1)].add(xf, st);
            else
                clods[r.range_int(0, 3)].add(xf, st);
            mass += 2100.0 * 2 * size * size * size;
        }
        for (auto* set : {&stones, &clods})
            for (auto& g : *set)
                if (g.count()) out.instances.push_back(std::move(g));
        out.estimated_mass_kg = mass + 1900.0 * 2 * kPi * radius * depth * .5;
    }

    void vegetation() {
        CurveSet roots;
        roots.name = "Hanging roots";
        roots.type = CurveSet::CurveType::RoundBSpline;
        roots.material = root_mat;
        roots.part = root_part;
        for (int i = 0; i < 620; ++i) {
            Rng r(seed.child("root", i));
            float a = r.range(0, kTwoPi);
            bool stout = r.chance(.07f);
            float len = stout ? r.range(.5f, 1.25f) : r.range(.1f, .5f);
            float w = stout ? r.range(.006f, .015f) : r.range(.0012f, .0034f);
            Vec3 dir{std::cos(a), std::sin(a), 0}, side{-dir.y, dir.x, 0};
            float edge = rim(a), sag, gape;
            cracks(a, 0, sag, gape);
            Vec3 p = dir * (edge + .12f);
            p.z = natural(dir.x * edge, dir.y * edge) - sag - r.range(.24f, .5f);
            float swing = r.range(-.3f, .3f), jut = r.range(.12f, .42f);
            std::vector<Vec3> pts;
            std::vector<float> radii;
            for (int k = 0; k < 6; ++k) {
                float t = k / 5.f;
                Vec3 kink = side * (.09f * gradient_noise(Vec3{t * 4, float(i), 1})) * len;
                pts.push_back(p - dir * (jut * std::min(1.f, 1.8f * t) * std::min(len, .7f)) +
                              side * (swing * t * len) - up * (len * t * t) + kink);
                radii.push_back(w * (1 - .82f * t));
            }
            roots.add_strand(pts, radii, r.range(-.6f, .6f));
        }
        out.curves.push_back(std::move(roots));

        std::array<InstanceGroup, 4> groups;
        float dry = cured();
        for (int k = 0; k < 4; ++k) {
            Prototype p;
            p.name = "Pasture tuft";
            p.curves.push_back(blades(seed.child("live", k), {.12f, .12f}, int(44 * (1 - dry)) + 2, true, -.03f));
            p.curves.push_back(blades(seed.child("dry", k), {.12f, .12f}, int(44 * dry) + 2, false, -.03f));
            groups[k].prototype_index = out.add_prototype(std::move(p));
        }
        int tries = int(6500 * (1 - .9f * env.burn_severity));
        for (int i = 0; i < tries; ++i) {
            Rng r(seed.child("sward", i));
            float a = r.range(0, kTwoPi), edge = rim(a);
            float beyond = (reach - .1f - edge) * std::pow(r.uniform(), .8f);
            Vec3 p = Vec3{std::cos(a), std::sin(a), 0} * (edge + beyond);
            float patch = fbm(p * 1.1f + offset, 3), drop, gape;
            cracks(a, beyond, drop, gape);
            float fade = smoothstep(0, 1.5f, reach - edge - beyond);
            if (gape > .3f || !r.chance(saturate(.42f + 1.3f * patch) * fade)) continue;
            p.z = natural(p.x, p.y) - drop - .11f * std::exp(-beyond * 1.6f);
            float yaw = r.range(0, kTwoPi), size = r.range(.6f, 1.5f);
            InstanceState st;
            st.instance_id = 20000 + i;
            st.tint_scale = Vec3(r.range(.72f, 1.2f));
            groups[r.range_int(0, 3)].add(Mat4::translation(p) * Mat4::rotation_z(yaw) * Mat4::scale(size), st);
        }
        for (auto& g : groups)
            if (g.count()) out.instances.push_back(std::move(g));
    }

    void build() {
        sheet();
        chunks();
        rubble();
        vegetation();
    }
};

bool generate_asset(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out.asset_name = "sinkhole_collapse_pit";
    out.category = "geology.disturbed";
    Sinkhole asset(out, seed, params, env);
    asset.build();
    geom_ops::populate_surface_attrs(out);
    // Terrain beyond the sheet carries open-sky attributes. Match them on turf
    // so the two surfaces shade alike where they meet.
    for (size_t i = 0; i < asset.lawn.size(); ++i) {
        auto& a = out.meshes[0].attrs[i];
        a.ao = lerpf(a.ao, 1, asset.lawn[i]);
        a.sky_exposure = lerpf(a.sky_exposure, 1, asset.lawn[i]);
        a.height_above_ground = lerpf(a.height_above_ground, 0, asset.lawn[i]);
        a.drip_factor *= 1 - asset.lawn[i];
    }
    out.bounds = geom_ops::compute_asset_bounds(out);
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("sinkhole_collapse_pit", "geology.disturbed",
                    "Karst collapse sinkhole with undercut turf rim, red clay and limestone walls and a murky pond",
                    generate_asset)
