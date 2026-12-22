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

    Mesh mesh(float spacing, float bevel, float rough, Vec3 offset, MaterialId mat, PartId part) const {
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
            for (Vec3& p : m.positions) {
                Vec3 q = p + offset;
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

// -- Pond ---------------------------------------------------------------

struct Pond {
    AssetGeometry& out;
    Seed seed;
    const EnvState& env;
    PartId ice_part = out.register_part("Black lake ice", "ice.lake");
    PartId crack_part = out.register_part("Healed pressure cracks", "ice.fracture");
    PartId bubble_part = out.register_part("Trapped gas bubbles", "ice.bubble");
    PartId ridge_part = out.register_part("Pressure-ridge hummock", "ice.ridge");
    PartId snow_part = out.register_part("Wind-blown snow tongues", "snow.drift");
    PartId shore_part = out.register_part("Frozen peat shore and pond bed", "ground.shore");
    PartId cobble_part = out.register_part("Granite shoreline cobbles", "geology.boulder");
    PartId sedge_part = out.register_part("Frosted shore sedge", "vegetation.sedge");
    MaterialId ice, vein, slab, snow, peat, stone, straw, rime;
    float radius, level, cold;
    Vec3 wind, shift;

    struct Path {
        std::vector<Vec3> pts;
        float width, depth, tilt;
    };
    std::vector<Path> cracks;
    std::vector<Vec3> ridge;

    Pond(AssetGeometry& out, Seed seed, const AssetParams& params, const EnvState& env)
        : out(out), seed(seed), env(env) {
        Rng r(seed.child("habit"));
        radius = .5f * clampf(params.get_float("diameter", 14), 5, 40);
        level = -clampf(params.get_float("recess", .17f), .05f, .6f);
        cold = 1 - .35f * smoothstep(.25f, .5f, env.season) * (1 - smoothstep(.6f, .85f, env.season));
        wind = radial(r.range(-.75f, -.35f));
        shift = r.unit_sphere() * 41;
        materials();
        auto& h = out.terrain_hint;
        h.patch_radius = 24;
        h.slope_deg = 0;
        h.relief_amplitude = 0;
        h.ground_material = mat_id(B::SierraSoil);
        h.accent_material = mat_id(B::SierraSoil);
        h.accent_radius = radius;
        h.scatter_grass = false;
        h.preferred_target_z = 0;
        h.preferred_camera_dist = 2 * radius;
        // Overlapping strips approximate a disc so the graded basin never
        // breaks through the bank on the diagonals.
        for (Vec2 e : {Vec2{.74f, .29f}, Vec2{.64f, .47f}, Vec2{.47f, .64f}, Vec2{.29f, .74f}}) {
            CutoutVolume c;
            c.kind = CutoutVolume::Kind::ChannelTrough;
            c.half_extents = {e.x * radius, e.y * radius, 2};
            c.target_z = level - .95f;
            c.blend_width = .11f * radius;
            c.surface_material = mat_id(B::DampSoil);
            out.cutouts.push_back(c);
        }
    }

    void materials() {
        auto& lib = out.custom_materials;
        PhysicalMaterial w;
        w.name = "Clear black lake ice";
        w.mat_class = MaterialClass::Water;
        w.reflectance = Spectrum12({.03f, .038f, .043f, .041f, .034f, .024f, .017f, .012f, .009f, .006f, .004f, .002f});
        // One metre of path. Ice absorbs strongly past 800 nm.
        w.transmittance = Spectrum12({.5f, .6f, .65f, .58f, .47f, .34f, .27f, .22f, .16f, .09f, .025f, .003f});
        w.roughness = .05f;
        w.roughness_variation = 0;
        w.ior = 1.31f;
        w.bump_strength = 0;
        w.moisture_darkening = 0;
        w.thermal_emissivity = .97f;
        w.density_kg_m3 = 917;
        w.specific_heat_j_kgk = 2090;
        ice = lib.register_material(w);

        // Fracture faces, bubbles and upended plates are bright because they
        // scatter, yet a good part of the light carries on through.
        PhysicalMaterial v;
        v.name = "Healed white fracture";
        v.mat_class = MaterialClass::ThinFoliage;
        v.micro_detail = D::SnowSparkle;
        v.reflectance = Spectrum12({.56f, .59f, .6f, .595f, .585f, .565f, .545f, .53f, .5f, .45f, .37f, .22f});
        v.transmittance = Spectrum12({.28f, .3f, .3f, .29f, .27f, .24f, .21f, .19f, .16f, .12f, .07f, .02f});
        v.roughness = .5f;
        v.ior = 1.31f;
        v.bump_strength = .2f;
        v.bump_scale = 60;
        v.subsurface = .6f;
        v.weathering_tint = {.45f, .47f, .48f};
        v.moisture_darkening = .05f;
        v.thermal_emissivity = .97f;
        v.density_kg_m3 = 880;
        v.specific_heat_j_kgk = 2090;
        vein = lib.register_material(v);
        v.name = "Upended lake-ice plate";
        v.reflectance = Spectrum12({.4f, .45f, .47f, .465f, .435f, .38f, .33f, .3f, .27f, .23f, .175f, .09f});
        v.transmittance = Spectrum12({.29f, .34f, .355f, .335f, .29f, .21f, .15f, .12f, .09f, .06f, .03f, .008f});
        v.roughness = .22f;
        v.coat_weight = .4f;
        v.coat_roughness = .1f;
        v.weathering_tint = {.4f, .43f, .44f};
        slab = lib.register_material(v);

        PhysicalMaterial s;
        s.name = "Drifted snow";
        s.micro_detail = D::SnowSparkle;
        s.reflectance = Spectrum12({.86f, .865f, .862f, .857f, .85f, .838f, .823f, .804f, .785f, .752f, .702f, .56f});
        s.roughness = .84f;
        s.ior = 1.31f;
        s.bump_strength = .4f;
        s.bump_scale = 85;
        s.subsurface = .72f;
        s.weathering_tint = {.6f, .58f, .55f};
        s.moisture_darkening = .1f;
        s.thermal_emissivity = .985f;
        s.density_kg_m3 = 280;
        s.specific_heat_j_kgk = 2090;
        snow = lib.register_material(s);

        auto e = lib.get(mat_id(B::PineDuffLitter));
        e.name = "Frozen sedge peat";
        e.reflectance = Spectrum12::from_rgb_and_nir({.072f, .053f, .034f}, .135f);
        e.combustibility = .2f;
        e.weathering_tint = {.05f, .042f, .03f};
        peat = lib.register_material(e);

        auto g = lib.get(mat_id(B::SierraGranite));
        g.name = "Lichen-dulled tarn granite";
        g.reflectance = Spectrum12::from_rgb_and_nir({.188f, .178f, .165f}, .22f);
        g.weathering_tint = {.07f, .066f, .058f};
        stone = lib.register_material(g);

        auto blade = lib.get(mat_id(B::DryGrass));
        blade.name = "Winter-cured sedge";
        blade.reflectance = Spectrum12::from_rgb_and_nir({.24f, .17f, .083f}, .4f);
        straw = lib.register_material(blade);
        blade.name = "Hoar-frosted sedge";
        blade.reflectance = Spectrum12::from_rgb_and_nir({.69f, .71f, .735f}, .62f);
        blade.transmittance = Spectrum12::from_rgb_and_nir({.13f, .135f, .14f}, .1f);
        blade.weathering_tint = {.55f, .55f, .55f};
        rime = lib.register_material(blade);
    }

    // -- Basin ----------------------------------------------------------

    float shoreline(Vec3 dir) const {
        Vec3 d = normalize(dir);
        float reach = radius * (.73f + .27f * fbm(d * 1.25f + shift, 3) + .04f * gradient_noise(d * 5.5f + shift));
        return clampf(reach, .56f * radius, .83f * radius);
    }
    // Metres outside the ice margin.
    float beach(Vec3 p) const {
        float r = length(flat(p));
        return r < 1e-3f ? -radius : r - shoreline(flat(p));
    }

    float margin(Vec3 p) const {
        return smoothstep(.85f, 1, length(flat(p)) / radius + .15f * fbm(flat(p) * .75f + shift, 4));
    }

    float shore_height(Vec3 p) const {
        float d = beach(p), r = length(flat(p)) / radius;
        if (d < 0) return level - .06f * smoothstep(0, .12f, -d) - .62f * smoothstep(.05f, 2.3f, -d);
        // Turf hummocks separated by frost hollows.
        Vec2 cell = worley_noise(flat(p) * 1.9f + shift);
        float turf = .11f * std::max(0.f, 1 - 1.5f * cell.x) + .05f * fbm(flat(p) * 2.2f + shift, 4) +
                     .012f * gradient_noise(p * 14);
        float bank = level + (.055f - level) * smoothstep(0, .62f, d + .13f * fbm(flat(p) * 1.8f + shift, 3)) +
                     turf * smoothstep(.02f, .5f, d);
        return lerpf(bank, -.035f, margin(p)) - .3f * smoothstep(.985f, 1, r);
    }

    float ridge_distance(Vec3 p) const {
        float best = 1e6f;
        for (size_t i = 0; i + 1 < ridge.size(); ++i) {
            Vec3 a = flat(ridge[i]), e = flat(ridge[i + 1]) - a, d = flat(p) - a;
            best = std::min(best, length(d - e * saturate(dot(d, e) / std::max(1e-6f, length_sq(e)))));
        }
        return best;
    }

    float ice_height(Vec3 p) const {
        // Old thaw ripples and gentle doming keep reflections from being
        // perfectly flat. The sheet buckles up beside the pressure ridge.
        float d = ridge_distance(p) / .62f;
        return level + .006f * fbm(flat(p) * 1.1f + shift, 3) + .0007f * gradient_noise(p * 7) +
               .06f * std::exp(-d * d);
    }

    void basin() {
        int turns = int(clampf(80 * radius, 300, 1100)), rings = 118;
        Mesh m;
        m.name = "Shore and pond bed";
        m.default_material = peat;
        m.default_part = shore_part;
        for (int j = 0; j <= rings; ++j)
            for (int i = 0; i < turns; ++i) {
                Vec3 dir = radial(kTwoPi * i / turns);
                float edge = shoreline(dir), t = float(j) / rings;
                // Two thirds of the rings resolve the bank and its turf.
                float r = t < .3f ? edge * .93f * std::sqrt(t / .3f) : lerpf(edge * .93f, radius, (t - .3f) / .7f);
                Vec3 p = dir * r;
                p.z = shore_height(p);
                m.positions.push_back(p);
                float d = beach(p);
                float wet = 1 - smoothstep(-.1f, .45f, d);
                float moss = smoothstep(-.12f, .35f, fbm(p * 1.4f + shift, 4)) * (1 - wet);
                float litter = smoothstep(0, .4f, gradient_noise(p * 9) + .4f * gradient_noise(p * 27));
                Vec3 c = lerp({.074f, .054f, .035f}, {.121f, .101f, .051f}, moss);
                float nir = lerpf(.13f, .23f, moss);
                c = lerp(c, {.17f, .126f, .069f}, .5f * litter * (1 - wet));
                c = lerp(c, {.034f, .028f, .02f}, wet);
                nir = lerpf(nir, .055f, wet);
                float out_edge = smoothstep(.35f, .85f, margin(p));
                m.vertex_albedo.emplace_back(lerp(c, {.094f, .064f, .038f}, out_edge), lerpf(nir, .149f, out_edge));
            }
        stitch(m, turns, rings);
        // The outermost turf is the terrain's own soil, so no seam shows.
        for (size_t f = 0; f < m.indices.size(); f += 3)
            m.face_materials.push_back(margin(m.positions[m.indices[f]]) > .8f ? mat_id(B::SierraSoil) : peat);
        out.meshes.push_back(std::move(m));

        Mesh s;
        s.name = "Ice sheet";
        s.default_material = ice;
        s.default_part = ice_part;
        int around = turns / 2, steps = 84;
        for (int j = 0; j <= steps; ++j)
            for (int i = 0; i < around; ++i) {
                Vec3 dir = radial(kTwoPi * i / around);
                Vec3 p = dir * ((shoreline(dir) + .12f) * std::pow(float(j) / steps, .8f));
                p.z = ice_height(p);
                s.positions.push_back(p);
            }
        stitch(s, around, steps);
        out.meshes.push_back(std::move(s));
    }

    static void stitch(Mesh& m, int turns, int rings) {
        for (int j = 0; j < rings; ++j)
            for (int i = 0; i < turns; ++i) {
                uint32_t a = uint32_t(j * turns + i), b = uint32_t(j * turns + (i + 1) % turns);
                uint32_t d = a + turns, c = b + turns;
                if (j) m.indices.insert(m.indices.end(), {a, d, b});
                m.indices.insert(m.indices.end(), {b, d, c});
            }
        geom_ops::compute_normals(m);
        for (Vec3 p : m.positions) m.uvs.push_back({p.x, p.y});
    }

    // -- Fractures ------------------------------------------------------

    void fracture(Seed key, Vec3 p, float heading, float width, float length_left, int depth_level) {
        Rng r(key);
        Path c;
        c.width = width;
        c.depth = std::min(.26f, width * r.range(7, 17));
        c.tilt = r.range(.1f, .85f) * (r.chance(.5f) ? 1 : -1);
        constexpr float step = .07f;
        float drift = r.range(-.035f, .035f);
        int count = 0;
        while (length_left > 0 && beach(p) < -.02f) {
            c.pts.push_back(p);
            float kick = r.normal(0, .075f);
            // Occasional abrupt deflections where the crack met an older one.
            if (r.chance(.045f)) kick += r.range(-.65f, .65f);
            heading += drift * .3f + kick;
            p += radial(heading) * step;
            length_left -= step;
            if (depth_level < 3 && ++count > 5 && r.chance(depth_level ? .035f : .06f)) {
                float turn = r.range(.45f, 1.3f) * (r.chance(.5f) ? 1 : -1);
                float share = r.range(.35f, .7f), run = r.range(.12f, .5f);
                fracture(key.child("branch", count), p, heading + turn, width * share,
                         run * std::max(1.f, length_left), depth_level + 1);
            }
        }
        if (c.pts.size() > 3) cracks.push_back(std::move(c));
    }

    void network() {
        // The ridge crosses off centre and is the oldest, widest failure.
        Rng r(seed.child("ridge"));
        float aim = r.range(.3f, .6f);
        Vec3 dir = radial(aim), side = cross(up, dir);
        for (int i = 0; i <= 60; ++i) {
            float t = -1 + i / 30.f;
            Vec3 p = dir * (t * radius) + side * (radius * (.1f + .13f * std::sin(2.3f * t + 1) +
                                                            .1f * fbm(Vec3{t * 2.7f, 3, 3} + shift, 3)));
            if (beach(p) < .1f) ridge.push_back(p);
        }
        int mains = std::max(5, int(1.6f * radius));
        for (int i = 0; i < mains; ++i) {
            Rng q(seed.child("crack", i));
            float a = kTwoPi * (i + q.range(-.3f, .3f)) / mains;
            Vec3 p = radial(a);
            p *= shoreline(p) - .06f;
            float heading = a + kPi + q.range(-.75f, .75f), width = q.range(.007f, .024f);
            float run = q.range(.8f, 2.1f) * radius;
            fracture(seed.child("crack path", i), p, heading, width, run, 0);
        }
    }

    void crack_meshes() {
        Mesh lines, curtains;
        lines.name = "Surface veins";
        curtains.name = "Fracture curtains";
        for (Mesh* m : {&lines, &curtains}) {
            m->default_material = vein;
            m->default_part = crack_part;
            m->double_sided = true;
        }
        auto quad = [](Mesh& m, uint32_t base) {
            m.indices.insert(m.indices.end(), {base, base + 1, base + 3, base, base + 3, base + 2});
        };
        for (size_t k = 0; k < cracks.size(); ++k) {
            const auto& c = cracks[k];
            size_t n = c.pts.size();
            constexpr int rows = 4;
            uint32_t first = uint32_t(curtains.positions.size());
            for (size_t i = 0; i < n; ++i) {
                Vec3 p = c.pts[i], t = c.pts[std::min(n - 1, i + 1)] - c.pts[i ? i - 1 : 0];
                Vec3 s = normalize(cross(up, t));
                float fade = std::min(1.f, (n - i) / 14.f);
                float ragged = .75f + 1.1f * gradient_noise(p * 6.5f + shift) + .6f * gradient_noise(p * 21);
                float half = .5f * c.width * fade * std::max(.12f, ragged);
                Vec3 q = p + s * (.012f * gradient_noise(p * 9 + shift));
                q.z = ice_height(q) + .0022f;
                uint32_t base = uint32_t(lines.positions.size());
                lines.positions.push_back(q - s * half);
                lines.positions.push_back(q + s * half);
                if (i + 1 < n) quad(lines, base);
                // Below the vein the parting face dips away as a frosted
                // sheet with a torn lower edge.
                float reach = c.depth * fade * clampf(.62f + 1.5f * fbm(p * 2.6f + shift, 3), .06f, 1.5f);
                float tilt = c.tilt + .5f * gradient_noise(p * 1.3f + shift);
                for (int j = 0; j < rows; ++j) {
                    float v = float(j) / (rows - 1);
                    Vec3 w = q + s * (tilt * reach * v + .012f * v * gradient_noise(p * 12 + Vec3(v * 3)));
                    w.z = q.z - .005f - reach * v;
                    curtains.positions.push_back(w);
                }
                if (i + 1 < n)
                    for (int j = 0; j + 1 < rows; ++j) {
                        uint32_t a = first + uint32_t(i * rows + j), b = a + rows;
                        curtains.indices.insert(curtains.indices.end(), {a, b, b + 1, a, b + 1, a + 1});
                    }
            }
        }
        for (Mesh* m : {&lines, &curtains}) {
            geom_ops::compute_normals(*m);
            for (Vec3 p : m->positions) m->uvs.push_back({p.x, p.y});
            if (!m->empty()) out.meshes.push_back(std::move(*m));
        }
    }

    void bubbles() {
        constexpr int variants = 4;
        std::array<InstanceGroup, variants> discs;
        for (int v = 0; v < variants; ++v) {
            RockOptions o;
            o.subdivisions = 1;
            o.fracture_planes = 0;
            o.ridge_strength = .22f;
            o.micro_roughness = .08f;
            o.flatten_bottom = 0;
            o.material = vein;
            o.part = bubble_part;
            Prototype p;
            p.name = "Gas bubble " + std::to_string(v);
            p.meshes.push_back(geom_ops::make_displaced_rock(seed.child("bubble", v), {1, .86f, .2f}, o));
            discs[v].prototype_index = out.add_prototype(std::move(p));
        }
        // Methane rises from fixed seeps and freezes in as stacked pancakes,
        // one for each night the ice thickened.
        int seeps = int(2.6f * radius * radius);
        for (int k = 0; k < seeps; ++k) {
            Rng r(seed.child("seep", k));
            Vec2 d = r.disk();
            Vec3 c{d.x * radius * .8f, d.y * radius * .8f, 0};
            if (beach(c) > -.35f || fbm(c * .5f + shift + Vec3(8), 3) < -.2f) continue;
            int columns = r.range_int(3, 16);
            float spread = r.range(.12f, .48f);
            for (int j = 0; j < columns; ++j) {
                Vec2 e = r.disk();
                Vec3 p = c + Vec3{e.x, e.y, 0} * spread;
                float bed = shore_height(p), size = .008f + .055f * std::pow(r.uniform(), 2.4f);
                int stack = r.range_int(1, 6);
                float z = ice_height(p) - r.range(.012f, .05f);
                for (int q = 0; q < stack; ++q) {
                    if (z < bed + .06f || z < level - .38f) break;
                    float s = size * r.range(.6f, 1.2f), turn = r.uniform() * kTwoPi;
                    float ox = r.range(-.3f, .3f), oy = r.range(-.3f, .3f);
                    Vec3 at = p + Vec3{ox, oy, 0} * s;
                    at.z = z;
                    discs[r.range_int(0, variants - 1)].add(Mat4::translation(at) * Mat4::rotation_z(turn) *
                                                            Mat4::scale({s, s, std::min(s, .03f)}));
                    z -= r.range(.022f, .075f);
                }
            }
        }
        for (auto& g : discs)
            if (g.count()) out.instances.push_back(std::move(g));
    }

    void hummock() {
        Mesh all;
        all.name = "Pressure ridge plates";
        all.default_material = slab;
        all.default_part = ridge_part;
        constexpr int variants = 5;
        std::array<InstanceGroup, variants> rubble;
        for (int v = 0; v < variants; ++v) {
            Prototype p;
            p.name = "Ice rubble " + std::to_string(v);
            Solid s = joint_block(seed.child("rubble", v), {1, .8f, .5f}, 7);
            p.meshes.push_back(s.mesh(.4f, .06f, .05f, shift + Vec3(float(v)), slab, ridge_part));
            rubble[v].prototype_index = out.add_prototype(std::move(p));
        }
        for (size_t i = 0; i + 1 < ridge.size(); ++i) {
            Vec3 a = ridge[i], along = normalize(ridge[i + 1] - a), side = cross(up, along);
            // Thrusting is uneven. Long stretches barely lift.
            float push = smoothstep(-.2f, .32f, fbm(a * .55f + shift + Vec3(2), 3) + .06f);
            Rng r(seed.child("plate", i));
            int plates = r.chance(.25f + .65f * push) ? r.range_int(1, 2) : 0;
            for (int k = 0; k < plates; ++k) {
                float hx = r.range(.14f, .36f) * (.5f + .75f * push), hy = r.range(.12f, .3f) * (.5f + .75f * push);
                float thick = r.range(.035f, .062f);
                Solid s({hx, hy, thick});
                for (int q = 0; q < 6; ++q) {
                    float turn = kTwoPi * q / 6 + r.range(-.4f, .4f), reach = r.range(.62f, .98f);
                    float rake = r.range(-.35f, .35f);
                    Vec3 n = radial(turn);
                    s.clip(n + up * rake, reach * std::hypot(hx * n.x, hy * n.y));
                }
                Mesh m = s.mesh(.055f, .014f, .012f, shift + Vec3(float(i * 3 + k)), slab, ridge_part);
                float lift = r.range(.12f, .85f) * (.35f + .7f * push), way = r.chance(.6f) ? 1.f : -1.f;
                float yaw = r.range(-.5f, .5f), off = r.range(-.16f, .16f), shove = r.range(-.12f, .12f);
                Vec3 p = a + side * off + along * shove;
                p.z = ice_height(p) + std::sin(lift) * hy * .62f - .015f;
                Mat4 frame = Mat4::from_basis(along, side, up, p);
                geom_ops::append_mesh(all, m, frame * Mat4::rotation_z(yaw) * Mat4::rotation_x(lift * way));
            }
            int bits = r.range_int(2, 5 + int(10 * push));
            for (int k = 0; k < bits; ++k) {
                float off = r.normal(0, .17f), shove = r.range(-.12f, .12f);
                float size = .012f + .075f * std::pow(r.uniform(), 3.2f);
                float turn = r.uniform() * kTwoPi, tip = r.range(-.6f, .6f);
                Vec3 p = a + side * off + along * shove;
                if (beach(p) > .2f) continue;
                p.z = std::max(ice_height(p), shore_height(p)) + size * .28f;
                rubble[r.range_int(0, variants - 1)].add(Mat4::translation(p) * Mat4::rotation_z(turn) *
                                                         Mat4::rotation_x(tip) * Mat4::scale(size));
            }
        }
        if (!all.empty()) out.meshes.push_back(std::move(all));
        for (auto& g : rubble)
            if (g.count()) out.instances.push_back(std::move(g));
    }

    // -- Snow -----------------------------------------------------------

    float cover(Vec3 p) const {
        Vec3 across = cross(up, wind);
        float a = dot(p, wind), c = dot(p, across), d = beach(p);
        a += .8f * fbm(p * .4f + shift, 3);
        c += .35f * fbm(p * .6f + shift + Vec3(4), 3);
        float streak = fbm(Vec3{a * .3f, c * 1.15f, 0} + shift, 4) + .35f * fbm(Vec3{a * .9f, c * 3.6f, 2} + shift, 3);
        // Drifts anchor against the upwind bank and trail out over the ice.
        float upwind = smoothstep(.15f, -.85f, dot(p, wind) / radius);
        float bank = std::exp(-square(d / (.55f + 1.1f * upwind)));
        float t = -.29f + 1.05f * streak + (.22f + .3f * upwind) * bank + .2f * env.snow_load;
        t += .22f * std::exp(-square((ridge_distance(p) - .1f) / .3f));
        if (d > 0) t += .13f * smoothstep(0, .5f, d);
        t += .12f * (cold - 1);
        return t - 1.2f * smoothstep(.86f, .97f, length(flat(p)) / radius + .05f * fbm(p * 1.1f, 3));
    }
    static float square(float x) { return x * x; }

    void drifts() {
        float step = .05f * std::max(1.f, radius / 7);
        int n = int(2 * radius / step);
        Mesh m;
        m.name = "Snow tongues";
        m.default_material = snow;
        m.default_part = snow_part;
        std::vector<int> ids(size_t(n + 1) * (n + 1), -1);
        for (int j = 0; j <= n; ++j)
            for (int i = 0; i <= n; ++i) {
                Vec3 p{-radius + step * i, -radius + step * j, 0};
                if (length(p) > radius) continue;
                float t = cover(p);
                if (t < -.03f) continue;
                ids[size_t(j) * (n + 1) + i] = int(m.positions.size());
                float base = beach(p) < 0 ? ice_height(p) : shore_height(p);
                float lift = t > 0 ? .17f * t / (1 + 1.4f * t) : .25f * t;
                Vec3 w{dot(p, wind), dot(p, cross(up, wind)), 0};
                float ripple = .007f * std::sin(kTwoPi * (w.x / .17f + 1.1f * fbm(p * 1.3f, 3)));
                float full = smoothstep(.05f, .4f, t);
                p.z = base + lift + full * (ripple + .03f * fbm(Vec3{w.x * .8f, w.y * 2.6f, 0} + shift, 4));
                m.positions.push_back(p);
                float grain = .03f * gradient_noise(p * 12), thin = 1 - smoothstep(0, .1f, t);
                Vec3 c = Vec3{.826f, .852f, .872f} * (1 + grain) * (1 - .22f * thin);
                m.vertex_albedo.emplace_back(c, .7f * (1 + grain) * (1 - .32f * thin));
            }
        for (int j = 0; j < n; ++j)
            for (int i = 0; i < n; ++i) {
                size_t k = size_t(j) * (n + 1) + i;
                int a = ids[k], b = ids[k + 1], d = ids[k + n + 1], c = ids[k + n + 2];
                if (a < 0 || b < 0 || c < 0 || d < 0) continue;
                for (int v : {a, b, c, a, c, d}) m.indices.push_back(uint32_t(v));
            }
        geom_ops::compute_normals(m);
        for (size_t i = 0; i < m.normals.size(); ++i) {
            Vec3 f = Rng(seed.child("facet", i)).unit_sphere();
            m.normals[i] = normalize(m.normals[i] + f * .12f);
        }
        out.meshes.push_back(std::move(m));
    }

    // -- Shore ----------------------------------------------------------

    void cobbles() {
        constexpr int variants = 7;
        std::array<InstanceGroup, variants> groups;
        for (int v = 0; v < variants; ++v) {
            Rng r(seed.child("cobble shape", v));
            float hy = r.range(.62f, .92f), hz = r.range(.45f, .72f);
            Prototype p;
            p.name = "Shore cobble " + std::to_string(v);
            // Lake-worked stone: joint faces survive with well-rounded arrises.
            Solid s = joint_block(seed.child("cobble", v), {1, hy, hz}, 10);
            p.meshes.push_back(s.mesh(.24f, .3f, .1f, shift + Vec3(float(v)), stone, cobble_part));
            groups[v].prototype_index = out.add_prototype(std::move(p));
        }
        int count = int(190 * radius);
        for (int i = 0; i < count; ++i) {
            Rng r(seed.child("stone", i));
            float a = r.uniform() * kTwoPi;
            Vec3 dir = radial(a);
            float spread = r.normal(.12f, .3f), size = .018f + .3f * std::pow(r.uniform(), 6.f);
            Vec3 p = dir * (shoreline(dir) + spread);
            if (length(p) > radius * .96f - size) continue;
            if (!r.chance(.42f + 1.5f * fbm(dir * 2.1f + shift + Vec3(5), 3))) continue;
            float turn = r.uniform() * kTwoPi, tip = r.range(-.28f, .28f);
            float seat = beach(p) < 0 ? level : shore_height(p);
            p.z = seat + size * r.range(-.05f, .22f);
            InstanceState st;
            float t = r.range(.55f, 1.3f), warm = r.range(-.05f, .08f);
            st.tint_scale = Vec3{1 + warm, 1, 1 - warm} * t;
            st.nir_scale = t;
            groups[r.range_int(0, variants - 1)].add(
                Mat4::translation(p) * Mat4::rotation_z(turn) * Mat4::rotation_x(tip) * Mat4::scale(size), st);
        }
        for (auto& g : groups)
            if (g.count()) out.instances.push_back(std::move(g));
    }

    void sedges() {
        constexpr int variants = 7;
        std::array<InstanceGroup, variants> groups;
        for (int v = 0; v < variants; ++v) {
            Seed key = seed.child("tussock", v);
            Prototype p;
            p.name = "Sedge tussock " + std::to_string(v);
            CurveSet dry, frost;
            dry.name = "Cured blades";
            dry.material = straw;
            frost.name = "Hoar frost";
            frost.material = rime;
            dry.part = frost.part = sedge_part;
            for (int k = 0; k < 95; ++k) {
                Rng r(key.child("blade", k));
                Vec2 d = r.disk();
                Vec3 dir{d.x, d.y, 0};
                float len = r.range(.13f, .36f) * (1.15f - .35f * length(dir)), half = r.range(.0011f, .0021f);
                float bend = r.range(.25f, 1.05f), tint = r.range(-.8f, .7f);
                Vec3 lean = normalize(dir + radial(r.uniform() * kTwoPi) * .3f + Vec3{.35f, 0, 0});
                Vec3 base = dir * .065f - up * .02f;
                std::vector<Vec3> pts;
                std::vector<float> w;
                for (int q = 0; q < 5; ++q) {
                    float t = q / 4.f;
                    float arch = bend * t * t;
                    pts.push_back(base + lean * (len * (.12f * t + .62f * arch)) + up * (len * (t - .42f * arch * t)));
                    w.push_back(half * (1 - .85f * t * t));
                }
                dry.add_strand(pts, w, tint);
                if (!r.chance(.62f * cold)) continue;
                // Rime feathers build on the upper, windward side of a blade.
                std::vector<Vec3> tip(pts.begin() + 2, pts.end());
                std::vector<float> tw;
                for (size_t q = 0; q < tip.size(); ++q) {
                    tip[q] += Vec3{-.0009f, .0004f, .0011f};
                    tw.push_back(half * r.range(.7f, 1.15f));
                }
                frost.add_strand(tip, tw, r.range(-.3f, .3f));
            }
            p.curves.push_back(std::move(dry));
            if (!frost.empty()) p.curves.push_back(std::move(frost));
            groups[v].prototype_index = out.add_prototype(std::move(p));
        }
        float yaw = std::atan2(wind.y, wind.x);
        int count = int(150 * radius);
        for (int i = 0; i < count; ++i) {
            Rng r(seed.child("sedge", i));
            Vec3 dir = radial(r.uniform() * kTwoPi);
            Vec3 p = dir * (shoreline(dir) + r.range(-.12f, 1.15f));
            if (length(p) > .955f * radius) continue;
            float patch = fbm(p * .75f + shift + Vec3(15), 3);
            if (!r.chance(smoothstep(-.16f, .3f, patch))) continue;
            float size = r.range(.62f, 1.25f), turn = yaw + r.range(-.7f, .7f);
            p.z = beach(p) < 0 ? level : shore_height(p);
            InstanceState st;
            st.tint_scale = Vec3(r.range(.8f, 1.12f));
            groups[r.range_int(0, variants - 1)].add(
                Mat4::translation(p) * Mat4::rotation_z(turn) * Mat4::scale(size), st);
        }
        for (auto& g : groups)
            if (g.count()) out.instances.push_back(std::move(g));
    }

    bool build() {
        network();
        basin();
        crack_meshes();
        bubbles();
        hummock();
        drifts();
        cobbles();
        sedges();
        AttrBakeOptions bake;
        bake.ao_samples = 24;
        bake.ao_radius = .6f;
        geom_ops::populate_surface_attrs(out, bake);
        auto settle = [&](Mesh& m) {
            bool ground = m.default_material == peat;
            for (size_t i = 0; i < m.attrs.size(); ++i) {
                auto& a = m.attrs[i];
                a.color_jitter = .3f * gradient_noise(m.positions[i] * 2.1f + shift);
                a.height_above_ground = std::max(a.height_above_ground, .7f);
                if (ground) {
                    a.moisture = .2f * env.moisture;
                } else if (m.default_material != stone) {
                    a.ao = 1;
                    a.curvature *= .2f;
                    a.drip_factor = 0;
                    a.sky_exposure = std::max(a.sky_exposure, .6f);
                }
            }
        };
        for (auto& m : out.meshes) settle(m);
        for (auto& p : out.prototypes)
            for (auto& m : p.meshes) settle(m);
        out.bounds = geom_ops::compute_asset_bounds(out);
        out.estimated_mass_kg = 917.0 * kPi * radius * radius * .57 * .38;
        return true;
    }
};

bool generate_asset(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out.asset_name = "frozen_pond_ice_hummock";
    out.category = "geology.ice";
    return Pond(out, seed, params, env).build();
}
} // namespace

SIERRA_DEFINE_ASSET("frozen_pond_ice_hummock", "geology.ice",
                    "Frozen tarn with clear black ice, healed cracks, trapped bubbles, a pressure ridge and frosted sedge",
                    generate_asset)
