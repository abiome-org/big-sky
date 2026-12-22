#include "sierra/geom_ops.hpp"
#include "sierra/plugin.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <string>
#include <unordered_map>
#include <vector>

namespace {
using namespace sierra;
using B = BuiltinMaterial;
using D = MicroDetailType;

constexpr Vec3 up{0, 0, 1};

Vec3 radial(float a) { return {std::cos(a), std::sin(a), 0}; }
Vec3 flat(Vec3 p) { return {p.x, p.y, 0}; }

// -- Fractured solids ---------------------------------------------------

// Convex solid bounded by cleavage planes. Faces keep their own vertices so
// arrises stay crisp, while displacement depends only on position and leaves
// no cracks between them.
struct Solid {
    struct Plane {
        Vec3 n;
        float d;
    };
    std::vector<std::vector<Vec3>> faces;
    std::vector<Plane> planes;

    explicit Solid(Vec3 h) {
        for (int axis = 0; axis < 3; ++axis)
            for (float side : {-1.f, 1.f}) {
                Vec3 n;
                n[axis] = side;
                Vec3 u, v;
                u[(axis + 1) % 3] = h[(axis + 1) % 3];
                v[(axis + 2) % 3] = h[(axis + 2) % 3] * side;
                Vec3 c = n * h[axis];
                faces.push_back({c - u - v, c + u - v, c + u + v, c - u + v});
                planes.push_back({n, h[axis]});
            }
    }

    void clip(Vec3 normal, float d) {
        Vec3 n = normalize(normal);
        std::vector<Vec3> cap;
        std::vector<std::vector<Vec3>> kept;
        for (const auto& face : faces) {
            std::vector<Vec3> poly;
            for (size_t i = 0; i < face.size(); ++i) {
                Vec3 a = face[i], b = face[(i + 1) % face.size()];
                float da = dot(n, a) - d, db = dot(n, b) - d;
                if (da <= 0) poly.push_back(a);
                if ((da < 0 && db > 0) || (da > 0 && db < 0)) {
                    // Both faces sharing the edge must cut it at the same bits.
                    bool swap = std::array{a.x, a.y, a.z} > std::array{b.x, b.y, b.z};
                    Vec3 lo = swap ? b : a, hi = swap ? a : b;
                    float dl = swap ? db : da, dh = swap ? da : db;
                    Vec3 p = lerp(lo, hi, dl / (dl - dh));
                    poly.push_back(p);
                    cap.push_back(p);
                }
            }
            if (poly.size() >= 3) kept.push_back(std::move(poly));
        }
        if (cap.size() < 3) return;
        std::vector<Vec3> ring;
        for (Vec3 p : cap)
            if (std::none_of(ring.begin(), ring.end(), [&](Vec3 q) { return length_sq(p - q) < 1e-10f; }))
                ring.push_back(p);
        if (ring.size() < 3) return;
        Vec3 mid;
        for (Vec3 p : ring) mid += p / float(ring.size());
        Basis b = Basis::from_normal(n);
        auto angle = [&](Vec3 p) { return std::atan2(dot(p - mid, b.bitangent), dot(p - mid, b.tangent)); };
        std::vector<std::pair<float, Vec3>> keyed;
        keyed.reserve(ring.size());
        for (Vec3 p : ring) {
            float a = angle(p);
            keyed.push_back({std::isfinite(a) ? a : 0.f, p});
        }
        std::sort(keyed.begin(), keyed.end(), [](const auto& x, const auto& y) { return x.first < y.first; });
        ring.clear();
        for (const auto& kv : keyed) ring.push_back(kv.second);
        kept.push_back(std::move(ring));
        faces = std::move(kept);
        planes.push_back({n, d});
    }

    // Arris wear: distance to the second-nearest plane tells edges from faces.
    Vec3 worn(Vec3 p, float bevel) const {
        Vec3 pull;
        float weight = 0;
        for (const auto& q : planes) {
            float w = smoothstep(-bevel, 0, dot(q.n, p) - q.d);
            pull += q.n * w;
            weight += w;
        }
        return weight > 1 ? p - normalize(pull) * (bevel * .42f * std::min(weight - 1, 1.6f)) : p;
    }

    // Clearance to the nearest arris bounding the face with normal n.
    float inset(Vec3 p, Vec3 n) const {
        float d = 1e6f;
        for (const auto& q : planes)
            if (dot(q.n, n) < .9999f) d = std::min(d, q.d - dot(q.n, p));
        return d;
    }

    // Conchoidal scars are shallow dishes meeting along sharp cusps. They
    // vanish at the arrises, where adjacent faces must agree on position.
    Mesh mesh(float spacing, float bevel, float rough, float scar, Vec3 offset, MaterialId mat, PartId part) const {
        Mesh out;
        out.default_material = mat;
        out.default_part = part;
        for (const auto& face : faces) {
            Mesh m;
            m.default_material = mat;
            m.default_part = part;
            Vec3 mid;
            for (Vec3 p : face) mid += p / float(face.size());
            m.positions = face;
            m.positions.push_back(mid);
            std::unordered_map<uint64_t, uint32_t> edges;
            auto split = [&](auto&& self, uint32_t a, uint32_t b, uint32_t c) -> void {
                float ab = length_sq(m.positions[a] - m.positions[b]);
                float bc = length_sq(m.positions[b] - m.positions[c]);
                float ca = length_sq(m.positions[c] - m.positions[a]);
                if (std::max({ab, bc, ca}) <= spacing * spacing) {
                    m.indices.insert(m.indices.end(), {a, b, c});
                    return;
                }
                if (bc >= ab && bc >= ca) {
                    uint32_t t = a;
                    a = b, b = c, c = t;
                } else if (ca > ab) {
                    uint32_t t = c;
                    c = b, b = a, a = t;
                }
                uint64_t key = (uint64_t(std::min(a, b)) << 32) | std::max(a, b);
                auto [it, fresh] = edges.try_emplace(key, uint32_t(m.positions.size()));
                if (fresh) m.positions.push_back((m.positions[a] + m.positions[b]) * .5f);
                uint32_t k = it->second;
                self(self, a, k, c);
                self(self, k, b, c);
            };
            uint32_t n = uint32_t(face.size());
            for (uint32_t i = 0; i < n; ++i) split(split, i, (i + 1) % n, n);
            Vec3 normal = normalize(cross(face[1] - face[0], mid - face[0]));
            for (Vec3& p : m.positions) {
                Vec3 q = p + offset;
                float clear = inset(p, normal);
                float broad = worley_noise(q * (.034f / std::max(.001f, scar)) + Vec3(fbm(q * .7f, 2))).x;
                float small = worley_noise(q * (.105f / std::max(.001f, scar))).x;
                float dish = std::max(0.f, 1 - broad * broad) + .3f * std::max(0.f, 1 - small * small);
                // Arrest lines ring each scar like ripples round its origin.
                dish += .035f * std::sin(broad * 34) * smoothstep(.2f, .7f, broad);
                p += normal * (-scar * dish * smoothstep(0, 5 * scar, clear));
                float chip = 1 + 1.4f * gradient_noise(q * (.55f / std::max(.02f, bevel)));
                p = worn(p, bevel * std::max(.15f, chip));
                Vec3 warp{fbm(q * 2.1f, 4), fbm(q * 2.1f + Vec3(17), 4), fbm(q * 2.1f + Vec3(41), 4)};
                p += warp * rough;
            }
            geom_ops::compute_normals(m);
            for (Vec3 p : m.positions) m.uvs.push_back({p.x, p.y});
            geom_ops::append_mesh(out, m);
        }
        return out;
    }
};

Solid joint_block(Seed key, Vec3 half, int spalls) {
    Rng r(key);
    Solid s(half);
    for (int i = 0; i < spalls; ++i) {
        Vec3 n = r.unit_sphere();
        Vec3 scaled{n.x / half.x, n.y / half.y, n.z / half.z};
        Vec3 dir = normalize(scaled);
        float support = std::abs(dir.x) * half.x + std::abs(dir.y) * half.y + std::abs(dir.z) * half.z;
        s.clip(dir, support * r.range(.5f, .8f));
    }
    return s;
}

// -- Serac --------------------------------------------------------------

struct Serac {
    AssetGeometry& out;
    Seed seed;
    const EnvState& env;
    PartId ice_part = out.register_part("Fractured serac tower", "ice.glacier");
    PartId cap_part = out.register_part("Firn cap", "snow.firn");
    PartId block_part = out.register_part("Shattered ice-block apron", "ice.debris");
    PartId base_part = out.register_part("Dirty snow and till", "ground.moraine");
    PartId till_part = out.register_part("Moraine clasts", "geology.talus");
    PartId icicle_part = out.register_part("Icicles", "ice.icicle");
    MaterialId ice, firn, till, stone;
    float half_length, half_width, height, melt, dust;
    Vec3 bed, shift, lean;
    struct Band {
        float level, width, strength;
    };
    std::vector<Band> dirt;

    Serac(AssetGeometry& out, Seed seed, const AssetParams& params, const EnvState& env)
        : out(out), seed(seed), env(env) {
        Rng r(seed.child("habit"));
        half_length = .5f * clampf(params.get_float("length", 9), 3, 30);
        half_width = .5f * clampf(params.get_float("width", 6.2f), 2.4f, 24);
        height = clampf(params.get_float("height", 7), 1.5f, 28);
        melt = smoothstep(.28f, .5f, env.season) * (1 - smoothstep(.62f, .85f, env.season));
        dust = saturate(params.get_float("debris", .3f + .35f * env.weathering + .25f * env.age) +
                        .5f * env.burn_severity);
        float bx = r.range(.04f, .11f), by = r.range(-.09f, -.03f);
        bed = normalize(Vec3{bx, by, 1});
        lean = Vec3{r.range(.05f, .1f), .06f, 0};
        shift = r.unit_sphere() * 43;
        float level = .5f;
        for (int i = 0; level < height * 1.05f; ++i) {
            Rng b(seed.child("dirt band", i));
            float width = b.range(.014f, .045f), strength = b.range(.45f, 1);
            dirt.push_back({level, width, strength});
            level += b.range(.45f, 1.5f);
        }
        materials();
        auto& h = out.terrain_hint;
        h.patch_radius = 22;
        h.slope_deg = 0;
        h.relief_amplitude = .06f;
        h.ground_material = mat_id(B::GravelRoad);
        h.accent_material = mat_id(B::GravelRoad);
        h.accent_radius = half_length;
        h.scatter_grass = false;
        h.preferred_target_z = .46f * height;
        h.preferred_camera_dist = 1.4f * std::max(height, 2 * half_length);
    }

    void materials() {
        auto& lib = out.custom_materials;
        PhysicalMaterial m;
        m.name = "Dense glacier ice";
        // Absorption rises steadily from the blue into the infrared.
        m.reflectance = Spectrum12({.61f, .655f, .665f, .62f, .55f, .455f, .37f, .32f, .27f, .22f, .165f, .08f});
        m.mat_class = MaterialClass::ThinFoliage;
        m.micro_detail = D::SnowSparkle;
        // Light entering a face leaks through the tower and out again, which
        // is what fills the crevices with colour.
        m.transmittance = Spectrum12({.2f, .245f, .255f, .225f, .17f, .1f, .06f, .045f, .03f, .015f, .008f, .002f});
        m.roughness = .3f;
        m.roughness_variation = .2f;
        m.ior = 1.31f;
        m.coat_weight = .4f;
        m.coat_roughness = .1f;
        m.bump_strength = .2f;
        m.bump_scale = 40;
        m.subsurface = .8f;
        m.weathering_tint = {.36f, .37f, .36f};
        m.moisture_darkening = .1f;
        m.thermal_emissivity = .97f;
        m.density_kg_m3 = 890;
        m.specific_heat_j_kgk = 2090;
        ice = lib.register_material(m);

        PhysicalMaterial s;
        s.name = "Granular firn";
        s.micro_detail = D::SnowSparkle;
        s.reflectance = Spectrum12({.78f, .79f, .79f, .78f, .765f, .745f, .72f, .7f, .67f, .63f, .575f, .4f});
        s.roughness = .8f;
        s.ior = 1.31f;
        s.bump_strength = .4f;
        s.bump_scale = 80;
        s.subsurface = .7f;
        s.weathering_tint = {.42f, .4f, .37f};
        s.moisture_darkening = .14f;
        s.thermal_emissivity = .98f;
        s.density_kg_m3 = 600;
        s.specific_heat_j_kgk = 2090;
        firn = lib.register_material(s);

        auto g = lib.get(mat_id(B::SierraGranite));
        g.name = "Moraine schist";
        g.reflectance = Spectrum12::from_rgb_and_nir({.112f, .106f, .101f}, .145f);
        g.roughness = .82f;
        g.weathering_tint = {.05f, .047f, .042f};
        stone = lib.register_material(g);

        auto e = lib.get(mat_id(B::GravelRoad));
        e.name = "Supraglacial till";
        e.reflectance = Spectrum12::from_rgb_and_nir({.135f, .12f, .102f}, .17f);
        till = lib.register_material(e);
    }

    float layer(Vec3 p) const {
        return dot(p, bed) + .13f * fbm(flat(p) * .35f + shift, 3) + .035f * fbm(p * 1.6f + shift, 3);
    }

    // 0 for bubbly white firn, 1 for clear blue ice. The lamination is shared
    // by every tower because it predates the fractures.
    float blue(Vec3 p) const {
        float s = layer(p);
        float v = .8f * gradient_noise({s * 1.1f, 5, 9}) + .45f * gradient_noise({s * 3.7f, 2, 14}) +
                  .22f * gradient_noise({s * 15, 8, 3});
        return saturate(smoothstep(-.3f, .42f, v + .45f * fbm(p * .8f + shift, 3)));
    }

    float grit(Vec3 p) const {
        float s = layer(p), total = 0;
        for (const auto& b : dirt) {
            float broken = smoothstep(-.35f, .25f, fbm(flat(p) * 1.1f + Vec3(b.level * 9), 3) + .1f);
            float d = std::abs(s - b.level) / (b.width * (.5f + .9f * broken));
            total = std::max(total, b.strength * broken * std::exp(-d * d));
            // Meltwater drags fines a little way down the face below the band.
            float below = b.level - s;
            if (below > 0 && below < .7f) {
                float rill = smoothstep(.1f, .55f, gradient_noise(Vec3{p.x * 5, p.y * 5, p.z * .5f} + shift));
                total = std::max(total, .5f * b.strength * rill * broken * (1 - below / .7f));
            }
        }
        return total;
    }

    void columns() {
        struct Site {
            float x, y, r, top;
        };
        // One dominant tower steps down to lower benches. The first entry is
        // the unbroken foot they all rise from, cut by no crevasse.
        const std::array<Site, 7> sites{{{-.04f, .02f, .62f, .34f},
                                         {-.12f, -.06f, .4f, 1.f},
                                         {.31f, .12f, .32f, .74f},
                                         {-.47f, .12f, .26f, .55f},
                                         {.08f, .44f, .27f, .43f},
                                         {.16f, -.46f, .28f, .6f},
                                         {.56f, -.18f, .2f, .42f}}};
        std::vector<Vec3> centre;
        std::vector<float> radius, top;
        for (size_t i = 0; i < sites.size(); ++i) {
            Rng r(seed.child("prism", i));
            float x = sites[i].x + r.range(-.03f, .03f), y = sites[i].y + r.range(-.035f, .035f);
            float wide = r.range(.95f, 1.06f), tall = r.range(.9f, 1.08f);
            centre.push_back({x * half_length, y * half_width, 0});
            radius.push_back(sites[i].r * wide * half_length);
            top.push_back(sites[i].top * (i == 1 ? .97f : tall) * height);
        }
        const float spacing = clampf(.0116f * std::max(height, 1.5f * std::max(half_length, half_width)), .035f, .24f);
        for (size_t i = 0; i < sites.size(); ++i) {
            // Blocks have slipped along weak firn layers, so each tower is a
            // short stack whose facets do not line up from course to course.
            Rng stack(seed.child("stack", i));
            std::vector<float> joints{-.7f};
            for (float z = top[i] * stack.range(.26f, .4f); i && z < .84f * top[i];) {
                joints.push_back(z);
                z += height * stack.range(.17f, .34f);
            }
            joints.push_back(top[i] * 1.2f);
            float strike = stack.uniform() * kTwoPi;
            for (size_t c = 0; c + 1 < joints.size(); ++c) {
                Rng r(seed.child("course", i * 16 + c));
                float hz = .5f * (top[i] * 1.2f + .7f), mid = hz - .7f;
                float taper = 1 - .3f * std::max(0.f, joints[c]) / height;
                Solid s({radius[i] * 1.25f, radius[i] * 1.2f, hz});
                auto cut = [&](Vec3 n, Vec3 through) {
                    s.clip(n, dot(normalize(n), through - centre[i] - up * mid));
                };
                float dx = r.range(-.045f, .045f), dy = r.range(-.045f, .045f);
                Vec3 slip = Vec3{dx, dy, 0} * radius[i] * std::min(2.f, float(c));
                // The slot between neighbours opens upward from the foot.
                for (size_t j = 1; i && j < sites.size(); ++j) {
                    if (j == i) continue;
                    Vec3 d = centre[j] - centre[i];
                    float gap = length(d);
                    float t = .5f + .5f * (radius[i] * radius[i] - radius[j] * radius[j]) / (gap * gap);
                    Vec3 n = d / gap;
                    cut(n + up * .045f, centre[i] + n * (gap * clampf(t, .25f, .75f) + .04f) + up * (.3f * height));
                }
                int walls = 7;
                for (int k = 0; k < walls; ++k) {
                    float jitter = r.range(-.4f, .4f), rake = r.range(-.12f, .26f), reach = r.range(.72f, 1.02f);
                    Vec3 n = radial(strike + kTwoPi * k / walls + jitter);
                    float z = lerpf(joints[c], std::min(top[i], joints[c + 1]), .5f);
                    cut(n + up * rake, centre[i] + slip + n * (radius[i] * reach * taper) + up * z);
                }
                // Conchoidal bites out of the corners at any height.
                int bites = c && i == 1 ? 1 : 4;
                for (int k = 0; k < bites; ++k) {
                    float a = r.uniform() * kTwoPi, pitch = r.range(-.75f, .95f), in = r.range(.66f, .9f);
                    float z = lerpf(std::max(0.f, joints[c]), std::min(top[i], joints[c + 1]), r.uniform());
                    Vec3 n = radial(a);
                    cut(n + up * pitch, centre[i] + slip + n * (radius[i] * in * taper) + up * z);
                }
                bool crown = c + 2 == joints.size();
                if (crown) {
                    float aim = r.uniform() * kTwoPi, tilt = r.range(.1f, .3f);
                    cut(radial(aim) * tilt + up, centre[i] + up * (top[i] * .97f));
                    for (int k = 0; k < 3; ++k) {
                        float a = aim + 2.1f * (k + 1) + r.range(-.5f, .5f), pitch = r.range(.45f, 1.3f);
                        float in = r.range(.5f, .8f), drop = r.range(.02f, .09f);
                        Vec3 n = radial(a);
                        cut(n + up * pitch, centre[i] + n * (radius[i] * in * taper) + up * (top[i] - drop * height));
                    }
                } else
                    cut(bed, centre[i] + up * (joints[c + 1] + .03f));
                if (c) cut(-bed, centre[i] + up * (joints[c] - .03f));
                if (s.faces.size() < 5) continue;
                Vec3 grain = shift + centre[i];
                Mesh m = s.mesh(spacing, .05f, .06f, .1f, grain, ice, ice_part);
                for (Vec3& p : m.positions) {
                    p += centre[i] + up * mid;
                    Vec3 away = flat(p - centre[i]);
                    p += lean * p.z;
                    // Clear layers ablate back a little and leave firn ledges.
                    float reach = length(away);
                    p += away * ((.03f * (.5f - blue(p)) + .12f * fbm(p * .75f + shift, 3)) *
                                 smoothstep(.1f, .5f, reach) / std::max(.1f, reach));
                }
                geom_ops::compute_normals(m);
                out.meshes.push_back(std::move(m));
            }
        }
    }

    float base_height(Vec3 p) const {
        float r = std::pow(std::pow(std::abs(p.x) / half_length, 2.6f) + std::pow(std::abs(p.y) / half_width, 2.6f),
                           1 / 2.6f);
        float cover = .93f - r + .34f * fbm(p * .55f + shift, 4) + .07f * fbm(p * 2.4f + shift, 3);
        cover = std::min(cover, 2.4f * (1.01f - r));
        float bumps = .13f * fbm(p * 1.5f + shift, 4) + .05f * gradient_noise(p * 5);
        return cover > 0 ? .55f * cover * cover / (cover + .3f) + bumps * smoothstep(0, .3f, cover) : .5f * cover;
    }

    void moraine() {
        float step = .054f * std::max(1.f, half_length / 4.5f);
        int nx = int(2 * half_length / step), ny = int(2 * half_width / step);
        Mesh m;
        m.name = "Apron surface";
        m.default_material = firn;
        m.default_part = base_part;
        for (int j = 0; j <= ny; ++j)
            for (int i = 0; i <= nx; ++i) {
                Vec3 p{-half_length + 2 * half_length * i / nx, -half_width + 2 * half_width * j / ny, 0};
                p.z = base_height(p);
                m.positions.push_back(p);
                float dirty = smoothstep(-.1f, .34f, fbm(p * .85f + shift + Vec3(6), 4) + .3f * dust - .3f);
                float speck = smoothstep(.15f, .5f, gradient_noise(p * 14));
                float thin = 1 - smoothstep(0, .025f, p.z);
                float g = saturate(dirty * (.4f + .5f * speck) + .6f * thin);
                Vec3 c = lerp({.72f, .745f, .765f}, {.142f, .127f, .109f}, g);
                m.vertex_albedo.emplace_back(c, lerpf(.58f, .178f, g));
            }
        for (int j = 0; j < ny; ++j)
            for (int i = 0; i < nx; ++i) {
                uint32_t a = uint32_t(j * (nx + 1) + i), b = a + 1, d = a + nx + 1, c = d + 1;
                m.indices.insert(m.indices.end(), {a, b, c, a, c, d});
                float tone = (m.vertex_albedo[a].x + m.vertex_albedo[c].x) * .5f;
                m.face_materials.insert(m.face_materials.end(), 2, tone > .36f ? firn : till);
            }
        geom_ops::compute_normals(m);
        out.meshes.push_back(std::move(m));
    }

    void apron() {
        constexpr int variants = 10;
        std::array<InstanceGroup, variants> fallen;
        for (int v = 0; v < variants; ++v) {
            Rng r(seed.child("shape", v));
            float hy = r.range(.55f, .95f), hz = r.range(.42f, .8f);
            bool clear = v % 5 >= 3;
            Prototype p;
            p.name = "Ice block " + std::to_string(v);
            Solid s = joint_block(seed.child("shard", v), {1, hy, hz}, 8);
            p.meshes.push_back(
                s.mesh(.19f, .05f, .05f, .05f, shift + Vec3(float(v) * 3), clear ? ice : firn, block_part));
            auto& m = p.meshes.back();
            for (Vec3 q : m.positions) {
                float mix = clear ? .8f + .4f * fbm(q * 1.5f + shift, 3) : .25f + .8f * fbm(q * 2 + shift, 3);
                m.vertex_albedo.push_back(tone(saturate(mix), 0));
            }
            fallen[v].prototype_index = out.add_prototype(std::move(p));
        }
        for (int i = 0; i < 1500; ++i) {
            Rng r(seed.child("fall", i));
            float a = r.uniform() * kTwoPi, reach = std::pow(r.uniform(), .6f);
            Vec3 dir{std::cos(a) * half_length, std::sin(a) * half_width, 0};
            Vec3 p = dir * lerpf(.4f, .99f, reach);
            // The tower sheds mostly in the direction it leans.
            float shed = .5f + .5f * dot(normalize(dir), normalize(Vec3{.45f, .9f, 0}));
            if (!r.chance(lerpf(.32f, 1, shed) * (1.15f - .75f * reach))) continue;
            float size = .035f + .52f * std::pow(r.uniform(), 5.5f) * (1.15f - .7f * reach) * height / 7;
            float margin = std::min(half_length - std::abs(p.x), half_width - std::abs(p.y));
            if (margin < size) continue;
            float z = std::max(0.f, base_height(p));
            float turn = r.uniform() * kTwoPi, tip = r.range(-.7f, .7f), roll = r.range(-.5f, .5f);
            p.z = z + size * r.range(.12f, .42f);
            InstanceState st;
            float t = r.range(.84f, 1.05f);
            st.tint_scale = Vec3(t);
            st.nir_scale = t;
            fallen[r.range_int(0, variants - 1)].add(Mat4::translation(p) * Mat4::rotation_z(turn) *
                                                         Mat4::rotation_x(tip) * Mat4::rotation_y(roll) *
                                                         Mat4::scale(size),
                                                     st);
        }
        for (auto& g : fallen)
            if (g.count()) out.instances.push_back(std::move(g));

        constexpr int kinds = 6;
        std::array<InstanceGroup, kinds> stones;
        for (int v = 0; v < kinds; ++v) {
            Prototype p;
            p.name = "Till clast " + std::to_string(v);
            Solid s = joint_block(seed.child("clast", v), {1, .74f, .52f}, 9);
            p.meshes.push_back(s.mesh(.45f, .13f, .08f, .01f, shift + Vec3(float(v)), stone, till_part));
            stones[v].prototype_index = out.add_prototype(std::move(p));
        }
        for (int i = 0; i < 2600; ++i) {
            Rng r(seed.child("stone", i));
            float x = r.range(-1, 1), y = r.range(-1, 1);
            Vec3 p{x * half_length, y * half_width, 0};
            if (x * x + y * y > 1.25f || !r.chance(.5f + 1.2f * fbm(p * .8f + shift + Vec3(6), 3))) continue;
            float size = .012f + .24f * std::pow(r.uniform(), 8.f);
            float turn = r.uniform() * kTwoPi, tip = r.range(-.3f, .3f);
            p.z = std::max(0.f, base_height(p)) + size * r.range(.05f, .35f);
            InstanceState st;
            float t = r.range(.6f, 1.4f), warm = r.range(-.05f, .12f);
            st.tint_scale = Vec3{1 + warm, 1, 1 - warm} * t;
            st.nir_scale = t;
            stones[r.range_int(0, kinds - 1)].add(
                Mat4::translation(p) * Mat4::rotation_z(turn) * Mat4::rotation_x(tip) * Mat4::scale(size), st);
        }
        for (auto& g : stones)
            if (g.count()) out.instances.push_back(std::move(g));
    }

    Vec4 tone(float clear, float dirty) const {
        Vec3 c = lerp({.735f, .79f, .82f}, {.33f, .555f, .64f}, clear);
        float nir = lerpf(.55f, .21f, clear);
        return Vec4(lerp(c, {.125f, .11f, .094f}, dirty), lerpf(nir, .155f, dirty));
    }

    void paint() {
        size_t blocks = out.meshes.size() - 1;
        for (size_t k = 0; k < blocks; ++k) {
            Mesh& m = out.meshes[k];
            m.vertex_albedo.reserve(m.positions.size());
            for (size_t i = 0; i < m.positions.size(); ++i) {
                Vec3 p = m.positions[i], n = m.normals[i];
                auto& a = m.attrs[i];
                float deep = 1 - a.ao;
                float clear = blue(p) * .82f;
                // Weathered crust whitens exposed faces. Sheltered walls stay
                // clean and show the full colour of the ice behind them.
                float crust = smoothstep(.15f, .85f, n.z + .3f * fbm(p * 1.3f + shift, 4));
                clear = lerpf(clear, .06f, .92f * crust);
                clear = saturate(clear + 1.1f * smoothstep(.25f, .7f, deep));
                float vein = 1 - smoothstep(.012f, .035f, std::abs(fbm(p * Vec3{1.1f, 1.1f, .6f} + shift, 3)));
                clear = saturate(clear + .35f * vein * (1 - crust));
                // A band grazing a flat crown would otherwise smear right across it.
                float dirty = saturate(grit(p) * (.6f + .9f * dust)) * (1 - .85f * smoothstep(.55f, .9f, n.z));
                dirty = std::max(dirty, .2f * dust * crust * smoothstep(.12f, .5f, fbm(p * 2.2f + shift, 4)));
                dirty = std::max(dirty, .6f * (1 - smoothstep(.1f, .75f, p.z)) *
                                            smoothstep(-.1f, .4f, fbm(p * 2.6f + shift, 3)));
                m.vertex_albedo.push_back(tone(clear, dirty));
                a.ao = lerpf(1, a.ao, .2f);
            }
            m.face_parts.clear();
            m.face_materials.clear();
            for (size_t f = 0; f < m.indices.size(); f += 3) {
                float open = 0;
                for (int q = 0; q < 3; ++q) open += m.normals[m.indices[f + q]].z / 3;
                m.face_parts.push_back(open > .6f ? cap_part : ice_part);
                m.face_materials.push_back(open > .6f ? firn : ice);
            }
        }
    }

    // Icicles grow from downward-facing arrises that catch meltwater.
    void icicles() {
        CurveSet c;
        c.name = "Icicles";
        c.type = CurveSet::CurveType::RoundBSpline;
        c.material = ice;
        c.part = icicle_part;
        size_t towers = out.meshes.size() - 1;
        for (size_t k = 0; k < towers; ++k) {
            const Mesh& m = out.meshes[k];
            for (size_t i = 0; i < m.positions.size(); ++i) {
                Vec3 p = m.positions[i], n = m.normals[i];
                if (n.z > -.45f || p.z < 1.1f || m.attrs[i].sky_exposure < .1f) continue;
                // Only the outer rim of an overhang sheds drips.
                if (m.attrs[i].ao < .45f) continue;
                Rng r(seed.child("icicle", k * 1000003 + i));
                float run = smoothstep(.05f, .4f, gradient_noise(p * 1.8f + shift));
                if (!r.chance(.035f * run * (.4f + melt))) continue;
                float len = .1f + .5f * std::pow(r.uniform(), 2.2f), thick = len * r.range(.035f, .06f);
                std::vector<Vec3> pts;
                std::vector<float> radii;
                for (int q = 0; q < 5; ++q) {
                    float t = q / 4.f;
                    pts.push_back(p + n * -.02f - up * (len * t));
                    radii.push_back(std::max(.0015f, thick * std::pow(1 - t, .75f)));
                }
                c.add_strand(pts, radii, r.range(-.3f, .3f));
            }
        }
        if (!c.empty()) out.curves.push_back(std::move(c));
    }

    bool build() {
        columns();
        moraine();
        apron();
        AttrBakeOptions bake;
        bake.ao_samples = 40;
        bake.ao_radius = 1.1f;
        geom_ops::populate_surface_attrs(out, bake);
        paint();
        icicles();
        auto settle = [&](Mesh& m, bool frozen) {
            for (size_t i = 0; i < m.attrs.size(); ++i) {
                auto& a = m.attrs[i];
                a.height_above_ground = std::max(a.height_above_ground, .75f);
                a.color_jitter = .2f * gradient_noise(m.positions[i] * 1.7f + shift);
                if (frozen) {
                    a.curvature *= .25f;
                    a.drip_factor *= .3f;
                    a.ao = lerpf(1, a.ao, .4f);
                    a.moisture = .25f * melt * (1 - a.sky_exposure);
                }
            }
        };
        for (auto& m : out.meshes) settle(m, true);
        for (auto& p : out.prototypes)
            for (auto& m : p.meshes) settle(m, m.default_material != stone);
        out.bounds = geom_ops::compute_asset_bounds(out);
        out.estimated_mass_kg = 890.0 * .3 * 4 * half_length * half_width * height * .5;
        return true;
    }
};

bool generate_asset(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out.asset_name = "alpine_ice_serac_block";
    out.category = "geology.ice";
    return Serac(out, seed, params, env).build();
}
} // namespace

SIERRA_DEFINE_ASSET("alpine_ice_serac_block", "geology.ice",
                    "Crevasse-bounded glacial serac with firn strata, dirt bands and a shattered ice-block apron",
                    generate_asset)
