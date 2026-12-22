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

// -- Drift --------------------------------------------------------------

struct Drift {
    AssetGeometry& out;
    Seed seed;
    const EnvState& env;
    PartId snow_part = out.register_part("Wind-packed snow drift", "snow.drift");
    PartId cornice_part = out.register_part("Overhanging cornice", "snow.cornice");
    PartId chunk_part = out.register_part("Fallen cornice blocks", "snow.debris");
    PartId rock_part = out.register_part("Granite nunatak tips", "geology.bedrock");
    PartId clast_part = out.register_part("Wind-scoured lag gravel", "geology.talus");
    PartId sedge_part = out.register_part("Cured alpine sedge", "vegetation.grass");
    MaterialId snow, granite, lag, sedge;
    float half_length, half_width, height, overhang, relief, melt, dust;
    float yaw;
    Vec3 along, wind, shift;

    // Erosional sastruga: a blunt scoured nose facing the wind and a long
    // knife-edged tail with concave flanks.
    struct Sastruga {
        Vec3 nose, dir, side;
        float length, width, height, bend;
    };
    struct Tip {
        Vec3 p;
        float radius, top;
    };
    std::vector<Sastruga> ridges;
    std::vector<Tip> tips;

    Drift(AssetGeometry& out, Seed seed, const AssetParams& params, const EnvState& env)
        : out(out), seed(seed), env(env) {
        Rng r(seed.child("habit"));
        half_length = .5f * clampf(params.get_float("length", 13.8f), 5, 40);
        half_width = .5f * clampf(params.get_float("width", 8.6f), 3.5f, 25);
        height = clampf(params.get_float("height", 2.2f), .5f, 6) * (.94f + .3f * env.snow_load);
        overhang = clampf(params.get_float("overhang", .86f), 0, 2) * height / 2.2f;
        relief = clampf(params.get_float("sastrugi", 1), 0, 2);
        melt = smoothstep(.3f, .5f, env.season) * (1 - smoothstep(.6f, .85f, env.season));
        dust = saturate(.2f * env.age + .45f * env.weathering * env.age + .8f * env.burn_severity);
        yaw = r.range(-.15f, -.08f);
        along = radial(yaw);
        wind = radial(yaw + kHalfPi);
        shift = r.unit_sphere() * 37;
        materials();
        place_ridges();
        place_tips();
        auto& h = out.terrain_hint;
        h.patch_radius = 26;
        h.slope_deg = 0;
        h.relief_amplitude = .05f;
        h.ground_material = mat_id(B::GravelRoad);
        h.accent_material = mat_id(B::GravelRoad);
        h.accent_radius = half_length * .9f;
        h.scatter_grass = false;
        h.preferred_target_z = .42f * height;
        h.preferred_camera_dist = 1.6f * half_length;
    }

    void materials() {
        auto& lib = out.custom_materials;
        PhysicalMaterial s;
        s.name = "Wind slab snow";
        s.micro_detail = D::SnowSparkle;
        s.reflectance = Spectrum12({.86f, .865f, .862f, .857f, .85f, .838f, .823f, .804f, .785f, .752f, .702f, .56f});
        s.roughness = .82f;
        s.roughness_variation = .1f;
        s.ior = 1.31f;
        s.coat_weight = .02f;
        s.bump_strength = .42f;
        s.bump_scale = 85;
        s.subsurface = .72f;
        s.weathering_tint = {.6f, .58f, .55f};
        s.moisture_darkening = .1f;
        s.thermal_emissivity = .985f;
        s.density_kg_m3 = 380;
        s.specific_heat_j_kgk = 2090;
        snow = lib.register_material(s);

        auto g = lib.get(mat_id(B::SierraGranite));
        g.name = "Dark alpine granodiorite";
        g.reflectance = Spectrum12::from_rgb_and_nir({.128f, .121f, .115f}, .162f);
        g.roughness = .84f;
        g.bump_strength = .5f;
        g.bump_scale = 62;
        g.weathering_tint = {.05f, .047f, .042f};
        granite = lib.register_material(g);
        g.name = "Lag gravel clast";
        g.reflectance = Spectrum12::from_rgb_and_nir({.172f, .157f, .138f}, .205f);
        lag = lib.register_material(g);

        auto grass = lib.get(mat_id(B::DryGrass));
        grass.name = "Cured Kobresia blade";
        sedge = lib.register_material(grass);
    }

    Vec3 world(float a, float w) const { return along * a + wind * w; }

    void place_ridges() {
        auto spots = geom_ops::poisson_disk(seed.child("sastrugi"), {-half_length, -half_width},
                                            {half_length, half_width}, .74f);
        for (size_t i = 0; i < spots.size(); ++i) {
            Rng r(seed.child("ridge", i));
            Sastruga s;
            s.nose = world(spots[i].x, spots[i].y - .7f);
            float veer = .3f + .34f * gradient_noise(s.nose * .3f + shift) + r.range(-.13f, .13f);
            s.dir = radial(yaw + kHalfPi - veer);
            s.side = cross(up, s.dir);
            float size = std::pow(r.uniform(), 2.4f);
            s.length = lerpf(.6f, 4.2f, size) * r.range(.8f, 1.2f);
            s.width = lerpf(.13f, .72f, size) * r.range(.8f, 1.2f);
            s.height = lerpf(.028f, .27f, size) * r.range(.75f, 1.2f) * relief;
            s.bend = r.range(-.12f, .12f);
            ridges.push_back(s);
        }
    }

    float sastrugi(Vec3 p) const {
        Vec3 q = flat(p);
        q += Vec3{fbm(q * 1.7f + shift, 3), fbm(q * 1.7f + shift + Vec3(9), 3), 0} * .13f;
        float best = 0, second = 0;
        for (const auto& s : ridges) {
            Vec3 d = q - s.nose;
            float u = dot(d, s.dir) / s.length;
            if (u < -.06f || u > 1) continue;
            float c = dot(d, s.side) - s.bend * s.length * u * u;
            // The nose opens quickly to full width and the tail pinches out.
            float w = s.width * std::sqrt(saturate((u + .05f) / .16f)) * (1 - .72f * u);
            float x = std::abs(c) / std::max(.01f, w);
            if (x >= 1) continue;
            float flank = 1 - x;
            float cross_section = flank * (.45f + .55f * flank);
            float h = s.height * smoothstep(-.05f, .035f, u) * std::pow(1 - std::max(0.f, u), .75f) * cross_section;
            if (h > best) {
                second = best;
                best = h;
            } else
                second = std::max(second, h);
        }
        // Terraced slab layers show up as small treads on the ridge flanks.
        float h = best + .3f * second;
        float tread = .027f, t = h / tread;
        float step = (std::floor(t) + smoothstep(.45f, .95f, t - std::floor(t))) * tread;
        return lerpf(h, step, .5f);
    }

    float crest_height(float v) const {
        float t = (v + .1f) / (v < -.1f ? .9f : 1.1f);
        float dome = std::pow(std::max(0.f, std::cos(kHalfPi * std::min(1.f, std::abs(t)))), 1.15f);
        return height * dome * (1 + .1f * gradient_noise(Vec3{v * 3.1f, 4, 0} + shift));
    }

    // Windward profile: concave where it leaves the ground, rounding over
    // into the crest.
    static float stoss(float t) { return std::pow(std::sin(kHalfPi * t), 1.6f); }

    float crest_line(float v) const {
        return half_width * (.05f + .27f * std::sin(2.9f * v + .6f) + .2f * v * v +
                             .2f * fbm(Vec3{v * 2.6f, 0, 7} + shift, 3));
    }

    // Snow surface away from the undercut, for seating rocks and debris.
    float windward(float a, float w) const {
        float v = a / half_length;
        if (std::abs(v) >= 1) return -.1f;
        float c = crest_line(v), run = c + half_width;
        float t = saturate((w + half_width) / run);
        return crest_height(v) * stoss(t);
    }

    void place_tips() {
        struct Site {
            float a, w, r;
        };
        // One cluster crowns the shoulder. The others stand in the scoured
        // apron where the drift thins out.
        const std::array<Site, 5> sites{{{-.42f, -.5f, .62f}, {.52f, -.36f, .5f}, {.15f, -.72f, .34f},
                                         {-.7f, .34f, .44f}, {.66f, .52f, .55f}}};
        for (size_t i = 0; i < sites.size(); ++i) {
            Rng r(seed.child("tip", i));
            float a = (sites[i].a + r.range(-.05f, .05f)) * half_length;
            float w = (sites[i].w + r.range(-.05f, .05f)) * half_width;
            Tip t;
            t.p = world(a, w);
            t.radius = sites[i].r * r.range(.85f, 1.15f);
            t.p.z = w < crest_line(a / half_length) ? std::max(0.f, windward(a, w)) : 0;
            t.top = t.p.z + t.radius * r.range(.55f, .85f);
            tips.push_back(t);
        }
    }

    // Eddies excavate a horseshoe moat around each rock and leave a tail of
    // sheltered snow behind it.
    float rock_scour(Vec3 p) const {
        float z = 0;
        for (const auto& t : tips) {
            Vec3 d = flat(p - t.p);
            float r = length(d) / t.radius, lee = dot(d, wind) / t.radius, side = dot(d, along) / t.radius;
            float moat = std::exp(-square((r - 1.12f) / .34f)) * smoothstep(1.2f, -.4f, lee);
            float tail = std::exp(-side * side * 1.6f) * smoothstep(.5f, 1.3f, lee) * (1 - smoothstep(1.6f, 4.6f, lee));
            z += t.radius * (.3f * tail - .34f * moat);
        }
        return z;
    }
    static float square(float x) { return x * x; }

    void snow_sheet() {
        const float step = clampf(.04f * std::sqrt(half_length * half_width / 29.7f), .03f, .11f);
        const int nv = int(2 * half_length / step);
        const int nw = int(1.25f * half_width / step), nl = int(1.34f * half_width / step);
        const int row = nw + nl + 1;
        Mesh m;
        m.name = "Drift surface";
        m.default_material = snow;
        m.default_part = snow_part;
        std::vector<float> lip;
        for (int j = 0; j <= nv; ++j) {
            float v = -1 + 2.f * j / nv;
            float h = crest_height(v), c = crest_line(v);
            float strength = smoothstep(-.35f, .3f, fbm(Vec3{v * 2.3f, 11, 2} + shift, 3) + .15f) *
                             smoothstep(.2f, .7f, h / height);
            float reach = overhang * (.16f + .84f * strength);
            // Scalloped edge where small slabs have already let go.
            reach *= 1 + .5f * fbm(Vec3{v * half_length * 1.1f, 5, 5} + shift, 4);
            auto point = [&](float w, float z) {
                Vec3 p = world(v * half_length, w);
                p.z = z;
                return p;
            };
            for (int i = 0; i <= nw; ++i) {
                float t = float(i) / nw;
                float w = lerpf(-half_width, c, t);
                m.positions.push_back(point(w, h * stoss(t)));
                lip.push_back(0);
            }
            // Lee section: drooping roof, rounded lip, undercut, slip face.
            float far = half_width - c;
            const std::array<Vec2, 12> knots{{{0, h},
                                              {.45f * reach, .995f * h},
                                              {.86f * reach, .955f * h},
                                              {1.0f * reach, .905f * h},
                                              {.95f * reach, .858f * h},
                                              {.62f * reach, .81f * h},
                                              {.2f * reach, .71f * h},
                                              {.06f * reach + .02f * far, .55f * h},
                                              {.1f * far + .04f * reach, .36f * h},
                                              {.27f * far, .175f * h},
                                              {.55f * far, .06f * h},
                                              {far, 0}}};
            std::vector<Vec2> dense;
            std::vector<float> arc{0};
            for (int k = 0; k + 1 < int(knots.size()); ++k) {
                Vec2 a = knots[std::max(0, k - 1)], b = knots[k], d = knots[k + 1],
                     e = knots[std::min(int(knots.size()) - 1, k + 2)];
                for (int q = 0; q < 12; ++q) {
                    float t = q / 12.f, t2 = t * t, t3 = t2 * t;
                    dense.push_back((b * 2 + (d - a) * t + (a * 2 - b * 5 + d * 4 - e) * t2 +
                                     (b * 3 - a - d * 3 + e) * t3) * .5f);
                }
            }
            dense.push_back(knots.back());
            for (size_t k = 1; k < dense.size(); ++k) {
                // Spend more samples round the lip than on the lower apron.
                float detail = k < 90 ? 1.35f : .85f;
                arc.push_back(arc.back() + detail * length(dense[k] - dense[k - 1]));
            }
            size_t k = 0;
            for (int i = 1; i <= nl; ++i) {
                float target = arc.back() * i / nl;
                while (k + 2 < arc.size() && arc[k + 1] < target) ++k;
                float t = saturate((target - arc[k]) / std::max(1e-6f, arc[k + 1] - arc[k]));
                Vec2 q = dense[k] + (dense[k + 1] - dense[k]) * t;
                m.positions.push_back(point(c + q.x, q.y));
                lip.push_back(smoothstep(6, 30, float(k)) * (1 - smoothstep(94, 112, float(k))));
            }
        }
        for (int j = 0; j < nv; ++j)
            for (int i = 0; i + 1 < row; ++i) {
                uint32_t a = uint32_t(j * row + i), b = a + 1, d = a + row, c = d + 1;
                m.indices.insert(m.indices.end(), {a, d, c, a, c, b});
            }
        geom_ops::compute_normals(m);

        for (size_t i = 0; i < m.positions.size(); ++i) {
            Vec3& p = m.positions[i];
            Vec3 n = m.normals[i], q = p + shift;
            float a = dot(p, along), w = dot(p, wind), base = p.z;
            float open = smoothstep(.35f, .85f, n.z) * (1 - lip[i]);
            float edge = std::max(std::abs(a) / half_length, std::abs(w) / half_width);
            float corner = std::pow(std::pow(std::abs(a) / half_length, 3.f) + std::pow(std::abs(w) / half_width, 3.f),
                                    1 / 3.f);
            // Wind strips the thin apron into tongues drawn out downwind. Cover
            // is a signed distance to bare ground in units of the half width.
            Vec3 tongue{a * .95f, w * .33f, 0};
            float cover = .74f - corner + .58f * fbm(tongue + shift, 4) + .1f * fbm(tongue * 4 + shift, 3);
            cover = std::min(cover, 1.9f * (.88f + .11f * clampf(2.4f * fbm(tongue * 1.6f + Vec3(3), 3), -1, 1) - edge)) + .5f * smoothstep(.15f, .9f, base);
            float body = smoothstep(0, .42f, cover);
            p.z = base * body + (cover > 0 ? .2f * cover / (1 + 1.1f * cover) : .45f * cover);
            p.z += body * .13f * fbm(q * .55f, 3);
            float depth = smoothstep(.04f, .34f, cover);
            // The lee is loaded by settling grains and stays smooth.
            float lee = smoothstep(-.1f, .5f, w - crest_line(clampf(a / half_length, -1, 1)));
            float bite = smoothstep(-.3f, .1f, fbm(flat(q) * .45f + Vec3(5), 3));
            float ripple = std::sin(kTwoPi * (w / .19f + 1.3f * fbm(flat(q) * 1.1f, 3)));
            p.z += open * depth * (1 - .8f * lee) *
                   (sastrugi(p) * (.35f + .8f * bite) + .035f * fbm(Vec3{a * 2.2f, w * .7f, 0} + shift, 4) +
                    .005f * ripple * (1 - bite));
            p.z += rock_scour(p) * depth * (1 - lip[i]);
            // Suncups etch the pack once summer melt sets in.
            Vec2 cups = worley_noise(flat(q) * 4.3f);
            p.z -= .03f * melt * open * depth * (1 - cups.x);
            // Buried slab layers weather out of the undercut as thin shelves.
            float bed = base + .07f * fbm(flat(q) * .7f, 2);
            float shelf = gradient_noise({3, 7, bed * 13}) + .55f * gradient_noise({21, 5, bed * 37});
            float wall = smoothstep(.72f, .2f, n.z) * depth;
            p += n * (wall * (.085f * shelf + .11f * fbm(q * 1.7f, 4)));
            p += n * (.0045f * depth * gradient_noise(q * 13));
        }
        geom_ops::compute_normals(m);
        // Broken crystal facets tilt every which way at the sampling scale and
        // scatter what would otherwise be one glassy sun glint.
        for (size_t i = 0; i < m.normals.size(); ++i) {
            Vec3 f = Rng(seed.child("facet", i)).unit_sphere();
            m.normals[i] = normalize(m.normals[i] + f * .13f);
        }

        m.vertex_albedo.reserve(m.positions.size());
        for (size_t i = 0; i < m.positions.size(); ++i) {
            Vec3 p = m.positions[i], n = m.normals[i], q = p + shift;
            Vec3 c{.826f, .852f, .872f};
            float nir = .705f;
            // Older slab exposed on scoured flanks is coarser grained. Grain
            // growth absorbs in the infrared well before the visible responds.
            float hard = smoothstep(-.1f, .4f, fbm(q * Vec3{.9f, .9f, 2}, 4));
            c *= (1 - .075f * hard) * (1 + .03f * gradient_noise(q * 11));
            nir -= .045f * hard + .05f * melt;
            float bed = p.z + .07f * fbm(flat(q) * .7f, 2);
            float seam = smoothstep(.2f, .5f, gradient_noise({3, 7, bed * 13})) * smoothstep(.8f, .3f, n.z);
            float grime = saturate(.35f * seam + dust * (.12f + .5f * smoothstep(.05f, .5f, fbm(q * 1.4f, 4)) + .55f * seam));
            float thin = 1 - smoothstep(.0f, .06f, p.z);
            grime = saturate(grime + .42f * thin * (1 + gradient_noise(q * 9)));
            c = lerp(c, {.46f, .425f, .375f}, .5f * grime);
            nir = lerpf(nir, .44f, .5f * grime);
            m.vertex_albedo.emplace_back(c, nir);
        }
        for (size_t f = 0; f < m.indices.size(); f += 3)
            m.face_parts.push_back(lip[m.indices[f]] > .4f ? cornice_part : snow_part);
        out.meshes.push_back(std::move(m));
    }

    void rocks() {
        Mesh all;
        all.name = "Granite tips";
        all.default_material = granite;
        all.default_part = rock_part;
        for (size_t i = 0; i < tips.size(); ++i) {
            const auto& t = tips[i];
            Rng r(seed.child("outcrop", i));
            int blocks = 3;
            float strike = r.uniform() * kPi;
            for (int k = 0; k < blocks; ++k) {
                float hx = t.radius * r.range(.4f, .62f), hy = t.radius * r.range(.3f, .5f);
                float hz = t.radius * r.range(.75f, 1.05f) * (k ? .72f : 1);
                Solid s = joint_block(seed.child("joint", i * 8 + k), {hx, hy, hz}, 7);
                Mesh m = s.mesh(.055f, .035f, .055f * t.radius, shift + Vec3(float(i * 5 + k)), granite, rock_part);
                float lean = r.range(.12f, .42f), turn = r.range(-.25f, .25f);
                float place = strike + kTwoPi * k / blocks, gap = k ? .5f * t.radius : 0;
                Vec3 p = flat(t.p) + radial(place) * gap;
                p.z = t.top - hz * .82f - (k ? r.range(.05f, .3f) * t.radius : 0);
                geom_ops::append_mesh(all, m, Mat4::translation(p) * Mat4::rotation_z(strike + turn) *
                                                  Mat4::rotation_x(lean));
            }
        }
        out.meshes.push_back(std::move(all));
    }

    void debris() {
        constexpr int variants = 6;
        std::array<InstanceGroup, variants> gravel;
        for (int v = 0; v < variants; ++v) {
            Prototype p;
            p.name = "Lag clast " + std::to_string(v);
            Solid s = joint_block(seed.child("clast", v), {1, .72f, .5f}, 9);
            p.meshes.push_back(s.mesh(.55f, .1f, .07f, shift + Vec3(float(v)), lag, clast_part));
            gravel[v].prototype_index = out.add_prototype(std::move(p));
        }
        auto surface = [&](Vec3 p) { return height_at(p); };
        for (int i = 0; i < 5200; ++i) {
            Rng r(seed.child("gravel", i));
            float a = r.range(-1.03f, 1.03f), w = r.range(-1.04f, 1.04f);
            Vec3 p = world(a * half_length, w * half_width);
            if (length(Vec2{a, w}) > 1.12f || !r.chance(.5f + 1.3f * fbm(p * .6f + shift, 3))) continue;
            float size = .012f + .12f * std::pow(r.uniform(), 6.5f);
            float z = surface(p);
            if (z > size * .5f + .012f) continue;
            float yaw_i = r.uniform() * kTwoPi, tilt = r.range(-.3f, .3f), squash = r.range(.7f, 1.1f);
            float sink = r.range(.02f, .3f);
            p.z = std::max(0.f, z) + size * (.4f - sink);
            InstanceState st;
            float tone = r.range(.55f, 1.35f), warm = r.range(-.06f, .1f);
            st.tint_scale = Vec3{1 + warm, 1, 1 - warm} * tone;
            st.nir_scale = tone;
            gravel[r.range_int(0, variants - 1)].add(
                Mat4::translation(p) * Mat4::rotation_z(yaw_i) * Mat4::rotation_x(tilt) *
                    Mat4::scale({size, size * squash, size}), st);
        }
        for (auto& g : gravel)
            if (g.count()) out.instances.push_back(std::move(g));

        // Slabs shed by the cornice lie on the slip face below it.
        Mesh all;
        all.name = "Cornice blocks";
        all.default_material = snow;
        all.default_part = chunk_part;
        int count = 9 + int(10 * env.wind_damage);
        for (int i = 0; i < count; ++i) {
            Rng r(seed.child("block", i));
            float v = r.range(-.5f, .55f), out_from = r.range(.22f, .58f);
            float w = lerpf(crest_line(v), half_width, out_from);
            Vec3 p = world(v * half_length, w);
            float s = r.range(.07f, .25f), sy = r.range(.55f, .95f), sz = r.range(.45f, .8f);
            p.z = height_at(p) + s * sz * .45f;
            Solid block = joint_block(seed.child("slab", i), {s, s * sy, s * sz}, 6);
            Mesh m = block.mesh(.04f, s * .2f, s * .16f, shift + Vec3(float(i)), snow, chunk_part);
            float turn = r.uniform() * kTwoPi, tip = r.range(-.45f, .45f);
            geom_ops::append_mesh(all, m, Mat4::translation(p) * Mat4::rotation_z(turn) * Mat4::rotation_x(tip));
        }
        out.meshes.push_back(std::move(all));
    }

    void sedges() {
        CurveSet c;
        c.name = "Cured sedge";
        c.material = sedge;
        c.part = sedge_part;
        for (int i = 0; i < 150; ++i) {
            Rng r(seed.child("sedge", i));
            float angle = r.uniform() * kTwoPi, reach = r.range(.74f, 1.02f);
            Vec3 p = along * (std::cos(angle) * half_length * reach) + wind * (std::sin(angle) * half_width * reach);
            float z = height_at(p);
            if (z > .05f || gradient_noise(p * .9f + shift) < -.05f) continue;
            p.z = std::max(0.f, z);
            float size = r.range(.05f, .13f);
            int blades = r.range_int(16, 34);
            for (int k = 0; k < blades; ++k) {
                Rng b(seed.child("blade", i * 64 + k));
                Vec2 d = b.disk();
                Vec3 dir{d.x, d.y, 0};
                float len = size * b.range(.6f, 1.3f), half = b.range(.0007f, .0014f), tint = b.range(-.7f, .7f);
                Vec3 base = p + dir * (.45f * size) - up * .01f;
                Vec3 lean = (dir * .8f + wind * .55f) * len;
                c.add_strand({base, base + lean * .3f + up * (.62f * len), base + lean + up * (.8f * len)},
                             {half, half * .8f, .0002f}, tint);
            }
        }
        if (!c.empty()) out.curves.push_back(std::move(c));
    }

    // Upper envelope of the finished sheet on a coarse raster.
    std::vector<float> raster;
    int raster_n = 0;
    float raster_half = 0;
    void rasterize() {
        raster_half = std::max(half_length, half_width) + 1;
        raster_n = 384;
        raster.assign(size_t(raster_n) * raster_n, -1);
        for (Vec3 p : out.meshes.front().positions) {
            int i = cell(p.x), j = cell(p.y);
            float& z = raster[size_t(j) * raster_n + i];
            z = std::max(z, p.z);
        }
    }
    int cell(float x) const {
        return std::clamp(int((x + raster_half) / (2 * raster_half) * raster_n), 0, raster_n - 1);
    }
    float height_at(Vec3 p) const { return raster[size_t(cell(p.y)) * raster_n + cell(p.x)]; }

    bool build() {
        snow_sheet();
        rasterize();
        rocks();
        debris();
        sedges();
        AttrBakeOptions bake;
        bake.ao_samples = 32;
        geom_ops::populate_surface_attrs(out, bake);
        for (auto& m : out.meshes) {
            bool white = m.default_material == snow;
            for (size_t i = 0; i < m.attrs.size(); ++i) {
                auto& a = m.attrs[i];
                a.color_jitter = .35f * gradient_noise(m.positions[i] * 1.9f + shift);
                // Rock standing in dry snow carries no splash or moss line.
                a.height_above_ground = std::max(a.height_above_ground, .75f);
                if (white) {
                    // Light diffuses through the pack, so hollows do not
                    // collect the grime that a crevice in stone would.
                    a.ao = lerpf(1, a.ao, .25f);
                    a.curvature *= .2f;
                    a.drip_factor = 0;
                    a.color_jitter *= .25f;
                }
            }
        }
        for (auto& p : out.prototypes)
            for (auto& m : p.meshes)
                for (auto& a : m.attrs) a.height_above_ground = .75f;
        out.bounds = geom_ops::compute_asset_bounds(out);
        out.estimated_mass_kg = 380.0 * .42 * 4 * half_length * half_width * height * .55;
        return true;
    }
};

bool generate_asset(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out.asset_name = "wind_sculpted_snow_drift";
    out.category = "geology.snow";
    return Drift(out, seed, params, env).build();
}
} // namespace

SIERRA_DEFINE_ASSET("wind_sculpted_snow_drift", "geology.snow",
                    "Wind-packed alpine snowdrift with sastrugi, an undercut cornice and scoured granite tips",
                    generate_asset)
