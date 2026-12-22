#include "sierra/geom_ops.hpp"
#include "sierra/plugin.hpp"

#include <algorithm>
#include <cmath>

namespace {
using namespace sierra;
using B = BuiltinMaterial;
using D = MicroDetailType;

constexpr Vec3 up{0, 0, 1};

Mat4 at(Vec3 p) { return Mat4::translation(p); }

// +Z points along a fastener axis.
Mat4 facing(Vec3 origin, Vec3 axis) {
    Vec3 z = normalize(axis), x = Basis::from_normal(z).tangent;
    return Mat4::from_basis(x, cross(z, x), z, origin);
}

Vec4 mix(Vec4 a, Vec4 b, float t) { return a * (1 - t) + b * t; }

Vec4 shade(Vec4 a, float gain) { return a * std::max(.05f, gain); }

// Prototype placement, baked colour and the marine setting shared by the parts below.
struct Yard {
    AssetGeometry& out;
    Seed seed;
    EnvState env;
    float wear;
    Vec3 shift;
    std::vector<float> datum; // Height of each prototype origin above still water

    Yard(AssetGeometry& a, Seed s, const EnvState& e)
        : out(a), seed(s), env(e), wear(.5f * e.age + .5f * e.weathering),
          shift(Rng(s.child("noise origin")).unit_sphere() * 31) {}

    MaterialId stock(B base, const char* name, Vec4 colour, float roughness, float coat = 0) {
        auto m = out.custom_materials.get(mat_id(base));
        m.name = name;
        m.reflectance = Spectrum12::from_rgb_and_nir(colour.xyz(), colour.w);
        m.roughness = roughness;
        m.coat_weight = coat;
        if (coat == 0) m.coat_roughness = .5f; // Damp porous surfaces never film over evenly
        // Pits and grain shadow the highlight of a rough surface, which would otherwise lift every dark tone.
        if (coat == 0 && roughness > .6f && m.metallic == 0) m.ior = 1.3f;
        return out.custom_materials.register_material(m);
    }

    template<class F> void adjust(MaterialId id, F edit) {
        auto m = out.custom_materials.get(id);
        edit(m);
        out.custom_materials.set_material(m);
    }

    static Mesh dyed(Mesh m, Vec4 colour) {
        m.vertex_albedo.assign(m.positions.size(), colour);
        return m;
    }

    template<class F> static void paint(Mesh& m, F colour) {
        for (size_t i = 0; i < m.positions.size(); ++i)
            m.vertex_albedo[i] = colour(m.positions[i], m.normals[i], m.vertex_albedo[i]);
    }

    static void join(Mesh& to, const Mesh& piece, const Mat4& xf = {}, float jitter = 0) {
        geom_ops::append_mesh(to, piece, xf, jitter);
    }

    static Mesh block(Vec3 size, float bevel, MaterialId mat, PartId part, Vec4 colour) {
        return dyed(geom_ops::make_beveled_box(size * .5f, bevel, mat, part), colour);
    }

    uint32_t proto(const char* name, float height = 3) {
        Prototype p;
        p.name = name;
        uint32_t id = out.add_prototype(std::move(p));
        out.instances.emplace_back().prototype_index = id;
        datum.push_back(height);
        return id;
    }

    uint32_t proto(const char* name, Mesh m, float height = 3) {
        uint32_t id = proto(name, height);
        m.name = name;
        out.prototypes[id].meshes.push_back(std::move(m));
        return id;
    }

    void place(uint32_t id, const Mat4& xf, Vec3 tint = Vec3(1), float nir = 1) {
        InstanceState st;
        st.tint_scale = tint;
        st.nir_scale = nir;
        out.instances[id].add(xf, st);
    }

    // Revolve an (r, z) outline. Profile corners sharper than about 40 degrees stay hard.
    static Mesh lathe(const std::vector<Vec2>& line, int around, MaterialId mat, PartId part, Vec4 colour) {
        Mesh m;
        m.default_material = mat;
        m.default_part = part;
        auto run = [&](size_t k) {
            Vec2 d = line[k + 1] - line[k];
            return d / std::max(1e-7f, length(d));
        };
        for (size_t k = 0; k + 1 < line.size(); ++k) {
            uint32_t base = m.positions.size();
            for (int end = 0; end < 2; ++end) {
                Vec2 t = run(k);
                if (end == 0 && k > 0 && dot(t, run(k - 1)) > .76f) t += run(k - 1);
                if (end == 1 && k + 2 < line.size() && dot(t, run(k + 1)) > .76f) t += run(k + 1);
                for (int i = 0; i <= around; ++i) {
                    float a = i == around ? 0 : kTwoPi * i / around;
                    Vec3 radial{std::cos(a), std::sin(a), 0};
                    m.positions.push_back(radial * line[k + end].x + up * line[k + end].y);
                    m.normals.push_back(normalize(radial * t.y - up * t.x));
                    m.uvs.push_back({float(i) / around, float(k + end)});
                    if (end || i == around) continue;
                    uint32_t q = base + i, r = q + around + 1;
                    if (line[k].x > 1e-6f) m.indices.insert(m.indices.end(), {q, q + 1, r + 1});
                    if (line[k + 1].x > 1e-6f) m.indices.insert(m.indices.end(), {q, r + 1, r});
                    else if (line[k].x > 1e-6f) m.indices.back() = r;
                }
            }
        }
        geom_ops::compute_tangents(m);
        geom_ops::ensure_attrs(m);
        return dyed(std::move(m), colour);
    }

    // Split shared normals wherever neighbouring facets meet at a real edge.
    static void crease(Mesh& m, float limit = .87f) {
        size_t faces = m.triangle_count();
        std::vector<Vec3> flat(faces);
        std::vector<std::vector<uint32_t>> around(m.positions.size());
        for (size_t f = 0; f < faces; ++f) {
            Vec3 a = m.positions[m.indices[3 * f]], b = m.positions[m.indices[3 * f + 1]], c = m.positions[m.indices[3 * f + 2]];
            flat[f] = cross(b - a, c - a);
            for (int i = 0; i < 3; ++i) around[m.indices[3 * f + i]].push_back(f * 3 + i);
        }
        for (uint32_t v = 0; v < around.size(); ++v) {
            std::vector<Vec3> sums;
            std::vector<uint32_t> ids;
            for (uint32_t corner : around[v]) {
                Vec3 n = flat[corner / 3];
                size_t g = 0;
                while (g < sums.size() && dot(normalize(sums[g]), normalize(n)) < limit) ++g;
                if (g == sums.size()) {
                    sums.push_back({});
                    ids.push_back(g ? m.positions.size() : v);
                    if (g) {
                        m.positions.push_back(m.positions[v]);
                        m.vertex_albedo.push_back(m.vertex_albedo[v]);
                    }
                }
                sums[g] += n;
                m.indices[corner] = ids[g];
            }
        }
        m.uvs.clear();
        m.normals.clear();
        geom_ops::compute_tangents(m);
        m.attrs.assign(m.positions.size(), {});
    }

    static Mesh rod(const std::vector<SweepKnot>& path, float radius, int sides, MaterialId mat, PartId part,
                    Vec4 colour) {
        std::vector<Vec2> ring;
        for (int i = 0; i < sides; ++i) {
            float a = kTwoPi * i / sides;
            ring.push_back({radius * std::cos(a), radius * std::sin(a)});
        }
        SweepOptions o;
        o.cap_ends = true;
        o.material = mat;
        o.part = part;
        if (std::abs(normalize(path[1].position - path[0].position).z) > .9f) o.up = {0, 1, 0};
        if (path.size() == 2) o.steps_per_span = 1;
        return dyed(geom_ops::sweep_profile(ring, path, o), colour);
    }

    static Mesh bar(Vec3 a, Vec3 b, float radius, int sides, MaterialId mat, PartId part, Vec4 colour) {
        return rod({{a}, {b}}, radius, sides, mat, part, colour);
    }

    // Three laid strands around a sampled centre line.
    static void rope(CurveSet& set, const std::vector<Vec3>& path, float radius, float tint = 0) {
        std::vector<Vec3> fine;
        std::vector<float> run;
        float s = 0, step = radius * 1.6f;
        for (size_t i = 0; i + 1 < path.size(); ++i) {
            float d = length(path[i + 1] - path[i]);
            int n = std::max(1, int(d / step));
            for (int k = 0; k < n; ++k) {
                fine.push_back(lerp(path[i], path[i + 1], float(k) / n));
                run.push_back(s + d * k / n);
            }
            s += d;
        }
        fine.push_back(path.back());
        run.push_back(s);
        Vec3 side = Basis::from_normal(normalize(path[1] - path[0])).tangent;
        std::vector<Vec3> strand[3];
        for (size_t i = 0; i < fine.size(); ++i) {
            Vec3 t = normalize(fine[std::min(i + 1, fine.size() - 1)] - fine[i ? i - 1 : 0]);
            side = normalize(side - t * dot(side, t));
            Vec3 other = cross(t, side);
            for (int k = 0; k < 3; ++k) {
                float a = run[i] / (radius * 1.45f) + kTwoPi * k / 3;
                strand[k].push_back(fine[i] + (side * std::cos(a) + other * std::sin(a)) * (radius * .52f));
            }
        }
        for (int k = 0; k < 3; ++k)
            set.add_strand(strand[k], std::vector<float>(fine.size(), radius * .5f), tint + .16f * (k - 1));
    }

    static CurveSet cordage(const char* name, MaterialId mat, PartId part) {
        CurveSet c;
        c.name = name;
        c.type = CurveSet::CurveType::RoundBSpline;
        c.material = mat;
        c.part = part;
        return c;
    }

    struct Fouling {
        PartId part = 0;
        MaterialId plate = 0, shell = 0, frond = 0;
        std::vector<uint32_t> barnacles, mussels, weed;
    };

    // Colonies are modelled in a wall frame, with +Y up and +Z away from a substrate of radius bend.
    Fouling fouling(float bend, float size = 1) {
        Fouling f;
        f.part = out.register_part("Intertidal fouling", "marine.biofouling");
        f.plate = stock(B::DefaultNeutral, "barnacle_plates", {.34f, .315f, .26f, .38f}, .84f);
        f.shell = stock(B::DefaultNeutral, "mussel_shell", {.017f, .018f, .025f, .055f}, .34f, .3f);
        f.frond = stock(B::DefaultNeutral, "rockweed", {.048f, .042f, .012f, .3f}, .42f, .4f);
        auto wrap = [&](float x, float y, float z) {
            float a = x / bend;
            return Vec3{(bend + z) * std::sin(a), y, (bend + z) * std::cos(a) - bend};
        };
        for (int v = 0; v < 4; ++v) {
            Rng rng(seed.child("barnacles", v));
            Mesh m;
            m.default_material = f.plate;
            m.default_part = f.part;
            std::vector<Vec3> taken;
            for (int tries = 0; tries < 420 && taken.size() < 74; ++tries) {
                Vec2 p = rng.disk() * (.125f * size);
                float r = rng.range(.0045f, .0145f) * size;
                r *= 1 - .45f * length(p) / (.125f * size);
                bool clear = true;
                for (Vec3 q : taken) clear &= length(Vec2{q.x, q.y} - p) > .86f * (q.z + r);
                if (!clear) continue;
                taken.push_back({p.x, p.y, r});
                float tall = r * rng.range(.55f, 1.05f), tone = rng.range(.62f, 1.15f), spin = rng.range(0, 6);
                constexpr int sides = 9;
                uint32_t base = m.positions.size();
                const Vec2 ring[] = {{1.05f, -.15f}, {.8f, .52f}, {.5f, 1}, {.3f, .82f}, {.2f, .3f}};
                const float light[] = {.55f, .95f, 1.25f, .6f, .16f};
                for (int k = 0; k < 5; ++k)
                    for (int i = 0; i < sides; ++i) {
                        float a = spin + kTwoPi * i / sides;
                        float rib = 1 + (k < 3 ? .13f * (i % 2 ? 1 : -1) : 0);
                        float x = p.x + r * ring[k].x * rib * std::cos(a), y = p.y + r * ring[k].x * rib * std::sin(a);
                        m.positions.push_back(wrap(x, y, ring[k].y * tall));
                        m.vertex_albedo.push_back(Vec4{.34f, .315f, .26f, .38f} * (light[k] * tone));
                        if (k == 4) continue;
                        uint32_t q = base + k * sides + i, n = base + k * sides + (i + 1) % sides;
                        m.indices.insert(m.indices.end(), {q, n, n + sides, q, n + sides, q + sides});
                    }
            }
            f.barnacles.push_back(proto("Barnacle colony", std::move(m), .4f));
        }
        for (int v = 0; v < 3; ++v) {
            Rng rng(seed.child("mussels", v));
            Mesh m;
            m.default_material = f.shell;
            m.default_part = f.part;
            for (int i = 0; i < 34; ++i) {
                Vec2 p = rng.disk() * (.11f * size);
                float big = rng.range(.55f, 1.1f) * size, tone = rng.range(.6f, 1.7f);
                float pitch = rng.range(-.9f, .5f), spin = rng.range(-1, 1), roll = rng.range(-.8f, .8f);
                Mesh s = lathe({{0, 0}, {.0065f, .004f}, {.0125f, .016f}, {.0135f, .029f}, {.0085f, .041f}, {0, .046f}},
                               8, f.shell, f.part, Vec4{.017f, .018f, .025f, .055f} * tone);
                join(m, s, at(wrap(p.x, p.y, .008f)) * Mat4::rotation_z(spin) * Mat4::rotation_x(pitch) *
                           Mat4::rotation_y(roll) * Mat4::scale({big, big * .62f, big}));
            }
            f.mussels.push_back(proto("Mussel clump", std::move(m), .2f));
        }
        for (int v = 0; v < 4; ++v) {
            Rng rng(seed.child("rockweed", v));
            CurveSet c;
            c.name = "Rockweed fronds";
            c.material = f.frond;
            c.part = f.part;
            for (int i = 0; i < 46; ++i) {
                Vec2 p = rng.disk() * (.07f * size);
                float len = rng.range(.08f, .3f) * size, sway = rng.range(-.35f, .35f), tint = rng.range(-1, 1);
                Vec3 a = wrap(p.x, p.y, 0), b = a + Vec3{.2f * sway, -.18f, .11f} * len;
                Vec3 d = b + Vec3{.35f * sway, -.42f, -.02f} * len, e = d + Vec3{.3f * sway, -.42f, -.05f} * len;
                float w = rng.range(.002f, .0048f) * size;
                c.add_strand({a, b, d, e}, {w * .7f, w, w * 1.15f, w * .5f}, tint);
                c.add_strand({d, d + Vec3{.35f, -.3f, .06f} * len}, {w, w * .5f}, tint + .2f);
                c.add_strand({b, b + Vec3{-.32f, -.34f, .05f} * len}, {w, w * .45f}, tint - .2f);
            }
            uint32_t id = proto("Rockweed clump", .1f);
            out.prototypes[id].curves.push_back(std::move(c));
            f.weed.push_back(id);
        }
        return f;
    }

    // Seat one colony on a surface point given its outward normal.
    void colonise(const Fouling& f, Vec3 p, Vec3 n, Rng& rng, float tide, float density) {
        float patchy = fbm(p * 2.1f + shift, 3);
        float level = p.z / tide + .22f * patchy;
        Vec3 side = normalize(cross(up, n)), rise = cross(n, side);
        float spin = rng.range(-.5f, .5f), size = rng.range(.65f, 1.25f), pick = rng.uniform(), roll = rng.uniform();
        Mat4 seat = Mat4::from_basis(side, rise, n, p);
        auto choose = [&](const std::vector<uint32_t>& ids) { return ids[size_t(pick * ids.size())]; };
        float white = smoothstep(.1f, .42f, level) * smoothstep(1.02f, .72f, level);
        float dark = smoothstep(-.3f, .02f, level) * smoothstep(.52f, .3f, level) * smoothstep(-.12f, .3f, patchy);
        float brown = smoothstep(-.75f, -.3f, level) * smoothstep(.36f, .08f, level) * smoothstep(.2f, -.2f, patchy);
        float sum = white + dark + brown;
        if (roll > density * sum) return;
        float which = roll / density;
        Vec3 tone = Vec3(rng.range(.66f, 1.08f));
        if (which < white) place(choose(f.barnacles), seat * Mat4::rotation_z(spin * 6) * Mat4::scale(size), tone);
        else if (which < white + dark) place(choose(f.mussels), seat * Mat4::rotation_z(spin) * Mat4::scale(size), tone);
        else place(choose(f.weed), seat * Mat4::rotation_z(spin * .6f) * Mat4::scale({size, size, 1}), tone);
    }

    // Splash film, barnacle belt, green algae and brown turf follow the tidal exposure.
    Vec4 zonation(Vec3 p, Vec4 base, float tide, float strength = 1) const {
        float n = .2f * fbm(p * Vec3{2.6f, 2.6f, 1.1f} + shift, 4) + .07f * gradient_noise(p * 19);
        float level = p.z / tide + n;
        float grain = 1 + .35f * gradient_noise(p * 47);
        float film = strength * smoothstep(1.5f, .96f, level);
        Vec4 c = mix(base, Vec4{.03f, .03f, .022f, .055f} * grain, .82f * film);
        float belt = smoothstep(1.02f, .82f, level) * smoothstep(.18f, .4f, level);
        float speck = smoothstep(-.12f, .34f, gradient_noise(p * 31) + .6f * fbm(p * 7 + shift, 2));
        c = mix(c, Vec4{.21f, .195f, .155f, .25f} * grain, strength * belt * speck * .85f);
        float green = smoothstep(.5f, .2f, level) * smoothstep(-.5f, .05f, level);
        c = mix(c, Vec4{.022f, .032f, .008f, .2f} * grain, strength * .9f * green);
        c = mix(c, Vec4{.028f, .024f, .011f, .11f} * grain, strength * .92f * smoothstep(-.02f, -.35f, level));
        return murky ? veil(p.z, c, -.2f, -1.1f) : c;
    }

    struct Wave {
        Vec2 k;
        float rise, phase;
    };
    std::vector<Wave> waves;

    // Wind waves with a cosine spread about the fetch direction.
    void weather(float heading, float steepness, float longest) {
        constexpr int count = 26;
        for (int i = 0; i < count; ++i) {
            Rng rng(seed.child("wave", i));
            float len = .75f * std::pow(longest / .75f, float(i) / (count - 1)) * rng.range(.9f, 1.1f);
            float turn = heading + .7f * rng.normal(), phase = rng.range(0, kTwoPi), k = kTwoPi / len;
            float slope = steepness * rng.range(.6f, 1.25f) * std::pow(len, -.55f);
            waves.push_back({Vec2{std::cos(turn), std::sin(turn)} * k, slope / k, phase});
        }
    }

    // Components shorter than the local mesh spacing are left to the ripple normals.
    float swell(float x, float y, float spacing = 0) const {
        float gust = .75f + .8f * fbm(Vec3{x * .06f, y * .06f, 2} + shift, 2);
        float z = 0, bend = .8f * fbm(Vec3{x * .21f, y * .21f, 7} + shift, 2);
        for (const auto& w : waves) {
            float len = kTwoPi / length(w.k), keep = smoothstep(2.2f, 5, len / std::max(.001f, spacing));
            if (keep <= 0) continue;
            float s = std::sin(w.k.x * x + w.k.y * y + w.phase + bend);
            z += keep * w.rise * (s + .28f * s * s - .14f);
        }
        return z * gust;
    }

    template<class F> Mesh expanse(float core, float cell, float reach, float growth, F height) {
        std::vector<float> line;
        for (float x = 0; x < core; x += cell) line.push_back(x);
        for (float d = cell; line.back() < reach; d *= growth) line.push_back(line.back() + d);
        int half = line.size() - 1, n = 2 * half + 1;
        auto axis = [&](int i) { return i < half ? -line[half - i] : line[i - half]; };
        Mesh m;
        for (int j = 0; j < n; ++j)
            for (int i = 0; i < n; ++i) {
                float x = axis(i), y = axis(j);
                float gap = std::max(axis(std::min(n - 1, i + 1)) - axis(std::max(0, i - 1)),
                                     axis(std::min(n - 1, j + 1)) - axis(std::max(0, j - 1))) * .5f;
                m.positions.push_back({x, y, height(x, y, gap)});
                m.uvs.push_back({x, y});
                if (i + 1 == n || j + 1 == n) continue;
                uint32_t a = j * n + i, b = a + 1, d = a + n, c = d + 1;
                m.indices.insert(m.indices.end(), {a, b, c, a, c, d});
            }
        return m;
    }

    void bake() {
        geom_ops::populate_surface_attrs(out);
        // Tide zones are painted above. The library's own ground damp and moss would wash them out.
        for (auto& m : out.meshes)
            for (auto& a : m.attrs) a.height_above_ground = std::max(1.f, a.height_above_ground);
        for (size_t i = 0; i < datum.size(); ++i)
            for (auto& m : out.prototypes[i].meshes)
                for (auto& a : m.attrs) a.height_above_ground = std::max(1.f, a.height_above_ground + datum[i]);
    }

    bool murky = true; // Off when a tile supplies its own water
    // Turbid coastal water: upwelling reflectance, and transmission per metre
    Vec4 body{.0185f, .0305f, .027f, .004f}, clarity{.58f, .65f, .62f, .03f};

    MaterialId brine(const char* name, float ripple = .09f) {
        MaterialId id = stock(B::ShallowWater, name, body, .05f);
        adjust(id, [&](PhysicalMaterial& m) {
            m.transmittance = Spectrum12::from_rgb_and_nir(clarity.xyz(), clarity.w);
            m.bump_scale = 5.5f;
            m.bump_strength = ripple;
        });
        return id;
    }

    // Suspended silt hides a bottom that deepens. Fade its tone into the open water colour.
    Vec4 veil(float z, Vec4 tone, float from, float to) const {
        float path = 2.25f * std::max(0.f, -z);
        auto lift = [&](float w, float t) { return std::min(.62f, w / std::pow(t, path)); };
        Vec4 haze{lift(body.x, clarity.x), lift(body.y, clarity.y), lift(body.z, clarity.z), tone.w};
        return mix(tone, haze, smoothstep(from, to, z));
    }

    void surface(MaterialId water, float core, float cell) {
        Mesh m = expanse(core, cell, 2800, 1.22f, [&](float x, float y, float gap) { return swell(x, y, gap); });
        m.name = "Water surface";
        m.default_material = water;
        m.default_part = out.register_part("Harbor water", "water.marine");
        geom_ops::compute_tangents(m);
        geom_ops::ensure_attrs(m);
        out.meshes.push_back(std::move(m));
    }

    // Silt and ballast stone under the structure. Depth takes the plan position.
    template<class F> void harborBed(float core, Vec2 spread, int stones, F depth, float from = -1, float to = -1.8f) {
        PartId part = out.register_part("Harbor bed", "terrain.sediment");
        Mesh m = expanse(core, .5f, 90, 1.3f, [&](float x, float y, float) { return depth(x, y); });
        m.name = "Harbor bed";
        m.default_material = stock(B::DefaultNeutral, "harbor_silt", {.2f, .18f, .13f, .24f}, .95f);
        m.default_part = part;
        geom_ops::compute_tangents(m);
        geom_ops::ensure_attrs(m);
        for (Vec3 p : m.positions) {
            float drift = fbm(p * Vec3{.5f, .5f, 0} + shift, 4);
            m.vertex_albedo.push_back(shade(veil(p.z, {.2f, .18f, .13f, .24f}, from, to), 1 + .55f * drift));
        }
        out.meshes.push_back(std::move(m));
        MaterialId cobble = stock(B::SierraGranite, "silted_cobble", mix({.09f, .085f, .06f, .12f}, veil(-2, {}, 0, -1), .55f), .9f);
        uint32_t first = out.prototypes.size();
        for (int i = 0; i < 6; ++i) {
            Seed s = seed.child("cobble", i);
            RockOptions o;
            o.subdivisions = 2;
            o.fracture_strength = .2f;
            o.material = cobble;
            o.part = part;
            float flat = Rng(s).range(.45f, .75f);
            Mesh rock = geom_ops::make_displaced_rock(s, {1, .8f, flat}, o);
            geom_ops::ensure_attrs(rock);
            proto("Ballast cobble", std::move(rock), -2);
        }
        for (int i = 0; i < stones; ++i) {
            Rng rng(seed.child("cobble lay", i));
            float x = spread.x * rng.range(-1, 1), y = spread.y * rng.normal(), u = rng.uniform(), size = .05f + .2f * u * u * u;
            float spin = rng.range(0, kTwoPi), tone = rng.range(.6f, 1.25f);
            place(first + rng.range_int(0, 5), at({x, y, depth(x, y) + .1f * size}) * Mat4::rotation_z(spin) * Mat4::scale(size), Vec3(tone));
        }
    }
};

// Metres above mean tide. +Y faces the berth.
constexpr float deck = 3, face = 5, wallFace = 4.6f, back = -5, copeBase = 1.55f, lidBase = 2.58f, slabBase = 2.55f;
constexpr float berthDepth = -7.5f;
constexpr float railY[] = {2.55f, -3.45f}; // Six metre gauge
constexpr Vec4 cement{.2f, .19f, .165f, .235f}, slab{.094f, .09f, .08f, .125f}, black{.016f, .016f, .017f, .022f};
constexpr Vec4 yellow{.47f, .27f, .018f, .52f}, steel{.2f, .195f, .185f, .24f}, rustTone{.078f, .041f, .024f, .115f};

struct Quay : Yard {
    float length, tide;
    PartId wallPart, copePart, slabPart, fenderPart, bollardPart, railPart, ladderPart, paintPart, revetment, iron, linePart;
    MaterialId concrete, pavement, rubber, coated, bare, galvanized, polymer, hemp, marking, granite, mastic;
    uint32_t nut = 0, link = 0;
    std::vector<float> fenders, bollards;
    float ladderX, joint;

    Quay(AssetGeometry& a, Seed s, const AssetParams& params, const EnvState& e) : Yard(a, s, e) {
        length = clampf(params.get_float("length", 16), 12, 40);
        tide = clampf(params.get_float("tide_range", 1.2f), .3f, 1.8f);
        wallPart = out.register_part("Caisson wall", "quay.wall");
        copePart = out.register_part("Cope beam", "quay.cope");
        slabPart = out.register_part("Apron slab", "quay.deck");
        fenderPart = out.register_part("Cone fenders and panels", "maritime.fender");
        bollardPart = out.register_part("Mooring bollards", "maritime.bollard");
        railPart = out.register_part("Crane rails", "quay.crane_rail");
        ladderPart = out.register_part("Recessed safety ladder", "quay.ladder");
        paintPart = out.register_part("Safety markings", "quay.marking");
        revetment = out.register_part("Lee revetment", "terrain.rock");
        iron = out.register_part("Anchors and chain", "hardware.fastener");
        linePart = out.register_part("Mooring line", "maritime.mooring");
        concrete = stock(B::WeatheredConcrete, "marine_concrete", cement, .84f);
        pavement = stock(B::WeatheredConcrete, "apron_concrete", slab, .88f);
        for (auto id : {concrete, pavement}) adjust(id, [](PhysicalMaterial& m) {
            m.bump_strength = .12f;
            m.weathering_tint = {.105f, .096f, .078f};
        });
        rubber = stock(B::DefaultNeutral, "fender_rubber", black, .62f);
        adjust(rubber, [](PhysicalMaterial& m) { m.weathering_tint = {.033f, .032f, .03f}; });
        coated = stock(B::DefaultNeutral, "marine_enamel", yellow, .42f, .12f);
        bare = stock(B::LimeMortar, "weathered_iron", rustTone, .7f);
        galvanized = stock(B::DefaultNeutral, "dull_galvanizing", steel, .5f);
        for (auto id : {coated, bare, galvanized}) adjust(id, [](PhysicalMaterial& m) {
            m.weathering_tint = {.085f, .045f, .024f};
            m.density_kg_m3 = 7600;
        });
        polymer = stock(B::DefaultNeutral, "uhmw_facing", {.02f, .021f, .023f, .03f}, .33f, .08f);
        adjust(polymer, [](PhysicalMaterial& m) { m.weathering_tint = {.05f, .049f, .046f}; });
        hemp = stock(B::DefaultNeutral, "polypropylene_hawser", {.26f, .24f, .17f, .42f}, .8f);
        marking = stock(B::LimeMortar, "worn_traffic_paint", yellow, .74f);
        adjust(marking, [](PhysicalMaterial& m) { m.bump_strength = .08f; });
        granite = stock(B::SierraGranite, "quarried_granite", {.2f, .19f, .172f, .23f}, .8f);
        adjust(granite, [](PhysicalMaterial& m) { m.bump_scale = 34; });
        mastic = stock(B::AsphaltWeathered, "joint_mastic", {.026f, .025f, .024f, .034f}, .8f);

        nut = proto("Anchor nut", 2);
        Mesh head = lathe({{.05f, 0}, {.049f, .009f}, {0, .009f}}, 18, bare, iron, rustTone);
        join(head, lathe({{.032f, .008f}, {.032f, .034f}, {.027f, .039f}, {0, .039f}}, 6, bare, iron, rustTone * .85f));
        join(head, lathe({{.017f, .038f}, {.017f, .062f}, {0, .065f}}, 10, bare, iron, rustTone * 1.1f));
        out.prototypes[nut].meshes.push_back(std::move(head));
        std::vector<SweepKnot> loop;
        for (int i = 0; i <= 14; ++i) {
            float t = kTwoPi * i / 14;
            loop.push_back({{.03f * std::cos(t), 0, .034f * std::sin(t) + (std::sin(t) > .01f ? .024f : std::sin(t) < -.01f ? -.024f : 0)}});
        }
        link = proto("Fender chain link", rod(loop, .012f, 8, galvanized, iron, mix(steel, rustTone, .55f)), 1.5f);

        int bays = std::max(2, int(std::round(length / 5.4f)));
        for (int i = 0; i < bays; ++i) fenders.push_back((i - .5f * (bays - 1)) * 5.4f);
        for (int i = 0; i + 1 < bays; ++i) bollards.push_back(.5f * (fenders[i] + fenders[i + 1]));
        ladderX = .5f * length - .82f;
        joint = fenders[bays / 2] + 1.7f;
    }
    // Formed concrete between two corners. Chamfers chip where the casting is exposed.
    Mesh casting(Vec3 lo, Vec3 hi, Vec3 cell, float bevel, MaterialId mat, PartId part, Vec4 colour, float chips = 1,
                 int skip = 0) const {
        Mesh m;
        m.default_material = mat;
        m.default_part = part;
        Vec3 mid = (lo + hi) * .5f, half = (hi - lo) * .5f, in = half - Vec3(bevel);
        int n[3];
        for (int a = 0; a < 3; ++a) n[a] = std::max(1, int(std::ceil(2 * in[a] / cell[a])));
        auto emit = [&](Vec3 p) {
            Vec3 toward;
            int edges = 0;
            for (int a = 0; a < 3; ++a)
                if (std::abs(p[a]) > in[a] - .5f * bevel) {
                    toward[a] = p[a] > 0 ? -1 : 1;
                    ++edges;
                }
            Vec3 w = p + mid;
            if (edges > 1 && chips > 0) {
                float loss = smoothstep(.12f, .5f, fbm(w * 5.5f + shift, 3)) * smoothstep(-.2f, .4f, gradient_noise(w * 1.3f + shift));
                w += toward * (chips * loss * (.012f + .035f * wear));
            }
            m.positions.push_back(w);
        };
        auto sheet = [&](Vec3 o, Vec3 u, Vec3 v, int nu, int nv, Vec3 facing) {
            uint32_t base = m.positions.size();
            bool flip = dot(cross(u, v), facing) < 0;
            for (int j = 0; j <= nv; ++j)
                for (int i = 0; i <= nu; ++i) {
                    emit(o + u * (float(i) / nu) + v * (float(j) / nv));
                    m.uvs.push_back({float(i) / nu, float(j) / nv});
                    if (i == nu || j == nv) continue;
                    uint32_t a = base + j * (nu + 1) + i, b = a + 1, d = a + nu + 1, c = d + 1;
                    if (flip) std::swap(b, d);
                    m.indices.insert(m.indices.end(), {a, b, c, a, c, d});
                }
        };
        auto unit = [](int a, float s) {
            Vec3 v;
            v[a] = s;
            return v;
        };
        for (int a = 0; a < 3; ++a) {
            int b = (a + 1) % 3, c = (a + 2) % 3;
            for (float s : {-1.f, 1.f}) {
                if (skip >> (2 * a + (s > 0)) & 1) continue;
                sheet(unit(a, s * half[a]) + unit(b, -in[b]) + unit(c, -in[c]), unit(b, 2 * in[b]), unit(c, 2 * in[c]), n[b], n[c], unit(a, s));
            }
            for (float s : {-1.f, 1.f})
                for (float t : {-1.f, 1.f}) {
                    Vec3 o = unit(b, s * half[b]) + unit(c, t * in[c]) + unit(a, -in[a]);
                    sheet(o, unit(a, 2 * in[a]), unit(b, -s * bevel) + unit(c, t * bevel), n[a], 1, unit(b, s) + unit(c, t));
                }
        }
        for (float x : {-1.f, 1.f})
            for (float y : {-1.f, 1.f})
                for (float z : {-1.f, 1.f}) {
                    uint32_t base = m.positions.size();
                    emit({x * half.x, y * in.y, z * in.z});
                    emit({x * in.x, y * half.y, z * in.z});
                    emit({x * in.x, y * in.y, z * half.z});
                    m.uvs.resize(m.positions.size());
                    bool flip = x * y * z < 0;
                    m.indices.insert(m.indices.end(), {base, base + 1 + flip, base + 2 - flip});
                }
        geom_ops::compute_tangents(m);
        geom_ops::ensure_attrs(m);
        return dyed(std::move(m), colour);
    }

    // Quarried blocks broken along two joint sets
    std::vector<uint32_t> armourStone(PartId part, MaterialId mat, int count) {
        std::vector<uint32_t> ids;
        for (int i = 0; i < count; ++i) {
            Seed s = seed.child("armour", i);
            Rng rng(s);
            RockOptions o;
            o.subdivisions = 3;
            o.fracture_planes = rng.range_int(10, 17);
            o.fracture_strength = rng.range(.46f, .62f);
            o.ridge_strength = rng.range(.04f, .12f);
            o.micro_roughness = rng.range(.008f, .02f);
            o.flatten_bottom = .1f;
            o.material = mat;
            o.part = part;
            float flat = rng.range(.62f, .88f), narrow = rng.range(.72f, .95f);
            Mesh m = geom_ops::make_displaced_rock(s, {1, narrow, flat}, o);
            m = dyed(std::move(m), {.17f, .16f, .143f, .2f});
            crease(m);
            ids.push_back(proto("Armour stone", std::move(m), 1));
        }
        return ids;
    }

    static float square(float x) { return x * x; }

    // Pour lifts, form ties, leaching cracks and the tidal belt on a vertical face.
    Vec4 weatherWall(Vec3 p, Vec3 n, Vec4 c) const {
        float t = std::abs(n.y) > .5f ? p.x : p.y;
        float lift = std::floor((p.z + 9) / 1.22f), panel = std::floor((t + 40) / 2.44f);
        float tone = hash_float(uint32_t(lift * 57 + panel * 131)) - .5f;
        float seam = std::min(std::abs(std::remainder(p.z + 9, 1.22f)), std::abs(std::remainder(t + 40, 2.44f)));
        float streak = fbm(Vec3{t * 6.5f, 3, p.z * .35f} + shift, 3), cloud = fbm(p * .8f + shift, 3);
        c = c * ((1 + .22f * tone + .45f * cloud + .1f * gradient_noise(p * 8)) * (1 - .34f * (1 - smoothstep(.012f, .06f, seam))));
        float run = smoothstep(.02f, .42f, streak) * smoothstep(-.6f, 2.4f, p.z);
        c = mix(c, {.058f, .054f, .043f, .08f}, .72f * run * (.4f + .6f * wear));
        // Chloride reaches the bars first along a few vertical cracks.
        float cell = std::floor((t + 40) / 1.31f), pick = hash_float(uint32_t(cell * 17 + 5));
        float line = std::abs(t + 40 - (cell + .2f + .6f * pick) * 1.31f + .05f * gradient_noise(Vec3{0, cell, p.z * 3}));
        float fall = 1.3f + 1.1f * hash_float(uint32_t(cell * 29 + 3));
        float bleed = pick > .45f ? std::exp(-square(line / (.022f + .05f * saturate(fall - p.z)))) * smoothstep(fall + .02f, fall - .05f, p.z) : 0;
        c = mix(c, {.13f, .058f, .025f, .17f}, .75f * bleed * wear);
        float salt = pick < .22f ? std::exp(-square(line / .035f)) * smoothstep(2.7f, 1.8f, p.z) : 0;
        c = mix(c, {.36f, .35f, .32f, .4f}, .5f * salt);
        return zonation(p, c, tide);
    }

    Vec4 weatherDeck(Vec3 p, Vec4 c) const {
        float cloud = fbm(p * .55f + shift, 4), fine = gradient_noise(p * 6 + shift);
        c = c * (1 + .5f * cloud + .12f * fine);
        // Portal legs and forklifts leave dark rolling tracks parallel to the berth.
        for (float y : {.95f, -.75f, -1.9f, -4.25f}) {
            float wander = y + .16f * std::sin(p.x * .31f + y) + .1f * gradient_noise(Vec3{p.x * .4f, y, 1});
            float track = std::exp(-square((p.y - wander) / .17f)) * smoothstep(-.35f, .35f, fbm(Vec3{p.x * .5f, y, 4} + shift, 3) + .1f);
            c = mix(c, {.048f, .046f, .043f, .06f}, .52f * track);
        }
        Vec2 cell = worley_noise(Vec3{p.x * .62f, p.y * .62f, 1} + shift);
        float oil = smoothstep(.26f, .08f, cell.x + .07f * fine);
        c = mix(c, {.03f, .028f, .026f, .04f}, .75f * oil);
        float damp = smoothstep(.12f, .4f, fbm(Vec3{p.x * .35f, p.y * .6f, 9} + shift, 3) + .35f * (env.moisture - .25f));
        c = c * (1 - .38f * damp);
        for (float y : railY) {
            float rust = std::exp(-std::abs(p.y - y) / .2f) * (.6f + .7f * gradient_noise(p * 3 + shift));
            c = mix(c, {.105f, .058f, .032f, .15f}, saturate(.8f * rust));
        }
        return c;
    }

    void structure() {
        float half = length * .5f;
        // The wetted zone needs centimetre detail; the buried lift does not.
        Mesh wall = casting({-half, back + .4f, -1.4f}, {half, wallFace, slabBase}, {.062f, .1f, .062f}, .03f, concrete, wallPart, cement, .6f, 0b110100);
        paint(wall, [&](Vec3 p, Vec3 n, Vec4 c) { return weatherWall(p, n, c); });
        wall.name = "Caisson wall";
        out.meshes.push_back(std::move(wall));
        Mesh footing = casting({-half + .02f, back + .45f, berthDepth - .6f}, {half - .02f, wallFace - .03f, -1.38f}, Vec3(.6f), .05f, concrete, wallPart, cement, 0);
        paint(footing, [&](Vec3 p, Vec3 n, Vec4 c) { return weatherWall(p, n, c); });
        out.meshes.push_back(std::move(footing));

        Mesh cope;
        cope.name = "Cope beam";
        cope.default_material = concrete;
        cope.default_part = copePart;
        std::vector<Vec3> runs; // x0, x1, underside
        float x = -half;
        for (float f : fenders) {
            runs.push_back({x, f - 1.02f, copeBase});
            runs.push_back({f - 1.02f, f + 1.02f, lidBase});
            x = f + 1.02f;
        }
        runs.push_back({x, half, copeBase});
        std::vector<Vec3> pieces;
        for (Vec3 r : runs) {
            for (Vec2 cut : {Vec2{joint - .011f, joint + .011f}, Vec2{ladderX - .34f, ladderX + .34f}}) {
                if (cut.x < r.x || cut.y > r.y) continue;
                pieces.push_back({r.x, cut.x, r.z});
                r.x = cut.y;
            }
            pieces.push_back(r);
        }
        for (Vec3 r : pieces)
            join(cope, casting({r.x, wallFace - .02f, r.z}, {r.y, face, deck}, {.055f, .07f, .055f}, .028f, concrete, copePart, cement, 1.3f, 0b000100));
        paint(cope, [&](Vec3 p, Vec3 n, Vec4 c) {
            if (n.z > .6f) return weatherDeck(p, c);
            // Hulls and hawsers scrape the arris clean of film.
            Vec4 w = weatherWall(p, n, c);
            float scrape = smoothstep(.12f, .5f, fbm(Vec3{p.x * .9f, p.z * 7, 2} + shift, 3)) * std::max(0.f, n.y);
            return mix(w, cement * 1.25f, .4f * scrape);
        });
        out.meshes.push_back(std::move(cope));

        Mesh apron;
        apron.name = "Apron slab";
        apron.default_material = pavement;
        apron.default_part = slabPart;
        const Vec2 strips[] = {{railY[0] + .075f, wallFace - .025f}, {railY[1] + .075f, railY[0] - .075f}, {back, railY[1] - .075f}};
        for (Vec2 y : strips)
            for (Vec2 span : {Vec2{-half, joint - .011f}, Vec2{joint + .011f, half}})
                join(apron, casting({span.x, y.x, slabBase - .03f}, {span.y, y.y, deck}, {.09f, .09f, .2f}, .012f, pavement, slabPart, slab, .7f, 0b010000));
        paint(apron, [&](Vec3 p, Vec3 n, Vec4 c) { return n.z > .5f ? weatherDeck(p, c) : weatherWall(p, n, c); });
        for (size_t i = 0; i < apron.positions.size(); ++i) {
            Vec3 p = apron.positions[i];
            float pond = fbm(Vec3{p.x * .35f, p.y * .6f, 9} + shift, 3) + .5f * (env.moisture - .25f);
            apron.attrs[i].moisture = apron.normals[i].z > .5f ? smoothstep(.17f, .42f, pond) : 0;
            apron.attrs[i].wear = .2f * wear;
        }
        out.meshes.push_back(std::move(apron));
        Mesh fill;
        fill.name = "Movement joints";
        fill.default_material = mastic;
        fill.default_part = slabPart;
        join(fill, block({.03f, face - back - .03f, .3f}, .003f, mastic, slabPart, {.026f, .025f, .024f, .034f}), at({joint, .5f * (face + back), deck - .165f}));
        join(fill, block({length, .02f, .3f}, .003f, mastic, slabPart, {.026f, .025f, .024f, .034f}), at({0, wallFace - .022f, deck - .158f}));
        out.meshes.push_back(std::move(fill));
    }

    void craneRails() {
        // A75 section with a running head polished by the travelling wheels.
        const Vec2 half[] = {{.1f, 0}, {.1f, .009f}, {.045f, .02f}, {.023f, .03f}, {.0225f, .048f}, {.036f, .056f}, {.0375f, .078f}, {.034f, .084f}};
        std::vector<Vec2> section;
        for (Vec2 p : half) section.push_back(p);
        for (int i = 7; i >= 0; --i) section.push_back({-half[i].x, half[i].y});
        Mesh m;
        m.name = "Crane rails";
        m.default_material = bare;
        m.default_part = railPart;
        MaterialId polished = stock(B::GalvanizedSteel, "polished_rail_head", {.32f, .315f, .3f, .36f}, .3f);
        adjust(polished, [](PhysicalMaterial& r) { r.metallic = .75f; });
        for (float y : railY) {
            SweepOptions o;
            o.material = bare;
            o.part = railPart;
            o.steps_per_span = 1;
            for (float s : {-1.f, 1.f}) {
                float a = s < 0 ? -.5f * length : joint + .006f, b = s < 0 ? joint - .006f : .5f * length;
                std::vector<SweepKnot> path{{{a, y, deck - .09f}}, {{b, y, deck - .09f}}};
                join(m, dyed(geom_ops::sweep_profile(section, path, o), rustTone));
                Mesh head = block({b - a, .05f, .005f}, .0015f, polished, railPart, {.32f, .315f, .3f, .36f});
                join(m, head, at({(a + b) * .5f, y, deck - .0045f}));
            }
            join(m, block({length - .01f, .149f, .04f}, .002f, mastic, railPart, {.026f, .025f, .024f, .034f}), at({0, y, deck - .078f}));
        }
        out.meshes.push_back(std::move(m));
        uint32_t clip = proto("Rail clip", block({.075f, .042f, .02f}, .005f, bare, railPart, rustTone), deck);
        for (float y : railY)
            for (float x = -.5f * length + .3f; x < .5f * length; x += .6f)
                for (float s : {-1.f, 1.f}) place(clip, at({x, y + s * .055f, deck - .05f}) * Mat4::rotation_x(-s * .25f));
    }

    void fendering() {
        // Buckling-column cone with bonded flanges
        Mesh cone = lathe({{.2f, 0}, {.56f, 0}, {.575f, .015f}, {.575f, .05f}, {.545f, .075f}, {.5f, .12f}, {.4f, .42f}, {.375f, .5f},
                           {.385f, .545f}, {.42f, .56f}, {.43f, .575f}, {.43f, .61f}, {.2f, .612f}}, 56, rubber, fenderPart, black);
        paint(cone, [&](Vec3 p, Vec3, Vec4 c) { return mix(c, {.036f, .035f, .032f, .045f}, smoothstep(-.1f, .4f, fbm(p * 5 + shift, 3))); });
        for (int i = 0; i < 10; ++i) {
            float a = kTwoPi * i / 10;
            join(cone, lathe({{.026f, 0}, {.026f, .024f}, {0, .026f}}, 6, bare, fenderPart, rustTone), at({.53f * std::cos(a), .53f * std::sin(a), .052f}));
        }
        uint32_t coneId = proto("Cone fender", std::move(cone), 1.4f);

        constexpr float wide = 1.72f, tall = 2.15f, centre = 1.42f;
        for (size_t k = 0; k < fenders.size(); ++k) {
            Rng rng(seed.child("fender", k));
            float x = fenders[k], sag = rng.range(-.012f, .012f), cant = rng.range(-.012f, .016f);
            Mat4 out90 = Mat4::from_basis({0, 0, 1}, {1, 0, 0}, {0, 1, 0}, {x, wallFace - .01f, centre});
            place(coneId, out90);
            Mesh panel;
            panel.name = "Fender panel";
            panel.default_material = coated;
            panel.default_part = fenderPart;
            Mat4 hang = at({x, wallFace + .6f, centre}) * Mat4::rotation_x(cant) * Mat4::rotation_y(sag);
            // Closed box with lead-in chamfers at the head, toe and flanks
            const Vec2 plan[] = {{-.5f * tall, .0f}, {.5f * tall, 0}, {.5f * tall, .07f}, {.5f * tall - .2f, .22f}, {-.5f * tall + .2f, .22f}, {-.5f * tall, .07f}};
            Mesh box;
            box.default_material = coated;
            box.default_part = fenderPart;
            constexpr int across = 36;
            for (int e = 0; e < 6; ++e) {
                Vec2 a = plan[e], b = plan[(e + 1) % 6];
                int rows = std::max(2, int(sierra::length(b - a) / .05f));
                uint32_t base = box.positions.size();
                for (int j = 0; j <= rows; ++j)
                    for (int i = 0; i <= across; ++i) {
                        Vec2 q = a + (b - a) * (float(j) / rows);
                        box.positions.push_back({wide * (float(i) / across - .5f), q.y, q.x});
                        box.uvs.push_back({});
                        if (i == across || j == rows) continue;
                        uint32_t v = base + j * (across + 1) + i, w = v + across + 1;
                        box.indices.insert(box.indices.end(), {v, v + 1, w + 1, v, w + 1, w});
                    }
            }
            for (float s : {-1.f, 1.f}) {
                uint32_t base = box.positions.size();
                for (Vec2 q : plan) box.positions.push_back({s * .5f * wide, q.y, q.x});
                box.uvs.resize(box.positions.size());
                for (uint32_t e = 1; e < 5; ++e) box.indices.insert(box.indices.end(), {base, base + e + (s > 0), base + e + (s < 0)});
            }
            geom_ops::compute_tangents(box);
            geom_ops::ensure_attrs(box);
            join(panel, dyed(std::move(box), yellow), hang);
            for (int row = 0; row < 3; ++row)
                for (int col = 0; col < 3; ++col) {
                    Vec3 c{(col - 1) * .545f, .235f, (row - 1) * .57f};
                    join(panel, block({.525f, .042f, .55f}, .012f, polymer, fenderPart, {.02f, .021f, .023f, .03f}), hang * at(c));
                    for (float u : {-.16f, .16f})
                        for (float v : {-.18f, .18f})
                            join(panel, lathe({{.03f, 0}, {.027f, .004f}, {0, .005f}}, 10, bare, fenderPart, rustTone * .6f),
                                 hang * facing(c + Vec3{u, .0225f, v}, {0, 1, 0}));
                }
            for (float s : {-1.f, 1.f})
                for (float z : {-.8f, .86f})
                    join(panel, block({.02f, .1f, .13f}, .004f, bare, fenderPart, rustTone), hang * at({s * .72f, -.04f, z}));
            Vec3 q = shift + Vec3(k * 5.f);
            paint(panel, [&](Vec3 p, Vec3 n, Vec4 c) {
                bool enamel = c.x > .4f, facing = !enamel && c.x < .03f;
                if (enamel) {
                    float edge = std::max(std::abs(p.x - x) / (.5f * wide), std::abs(p.z - centre) / (.5f * tall));
                    float loss = smoothstep(.05f, .3f, fbm(p * 5 + q, 4) + .35f * smoothstep(.9f, 1, edge) + .5f * (wear - .6f) + .25f * smoothstep(.9f, .2f, p.z));
                    c = c * (.62f + .25f * fbm(p * 2 + q, 2));
                    c = mix(c, rustTone * (.75f + .4f * gradient_noise(p * 30)), loss);
                } else if (facing) {
                    // Hull plating polishes and leaves paint transfer in vertical swipes.
                    float swipe = smoothstep(.1f, .5f, gradient_noise(Vec3{p.x * 17, 1, p.z * 1.1f} + q));
                    c = mix(c, {.085f, .078f, .072f, .1f}, .6f * swipe * std::max(0.f, n.y));
                    float red = smoothstep(.36f, .6f, gradient_noise(Vec3{p.x * 9, 5, p.z * .8f} + q));
                    c = mix(c, {.1f, .028f, .02f, .12f}, .55f * red * std::max(0.f, n.y));
                }
                return zonation(p, c, tide, .8f);
            });
            out.meshes.push_back(std::move(panel));
            // Tension, weight and shear chains back to cast-in U anchors
            for (float s : {-1.f, 1.f}) {
                Vec3 head = hang.transform_point({s * .74f, -.06f, .86f}), toe = hang.transform_point({s * .74f, -.06f, -.8f});
                chain({x + s * .9f, wallFace, 2.5f}, head, .02f);
                chain({x + s * .8f, wallFace, 2.42f}, toe, -.03f);
                chain({x + s * .32f, wallFace, .62f}, toe, .03f);
                for (Vec3 a : {Vec3{x + s * .9f, wallFace, 2.5f}, Vec3{x + s * .8f, wallFace, 2.42f}, Vec3{x + s * .32f, wallFace, .62f}})
                    place(nut, facing(a, {0, 1, 0}) * Mat4::scale(1.3f));
            }
        }
    }

    void chain(Vec3 a, Vec3 b, float sag) {
        int n = std::max(2, int(sierra::length(b - a) / .094f));
        auto point = [&](float t) { return lerp(a, b, t) - up * (sag * 4 * t * (1 - t)); };
        for (int i = 0; i < n; ++i) {
            float t = (i + .5f) / n;
            place(link, facing(point(t), point(t + .01f) - point(t - .01f)) * Mat4::rotation_z(i % 2 * kHalfPi + .4f));
        }
    }

    static constexpr float bollardY = 3.75f;

    // Extruded cylindrical fenders sling below the cope between the panel units.
    void cylinders() {
        constexpr float bore = .1f, radius = .2f, run = 2.1f;
        std::vector<Vec2> line{{bore, -.5f * run}, {radius - .012f, -.5f * run}, {radius, -.5f * run + .012f}};
        for (int i = 1; i < 24; ++i) line.push_back({radius, run * (i / 24.f - .5f)});
        for (Vec2 p : {Vec2{radius, .5f * run - .012f}, Vec2{radius - .012f, .5f * run}, Vec2{bore, .5f * run}, Vec2{bore, -.5f * run}}) line.push_back(p);
        Mesh m = lathe(line, 40, rubber, fenderPart, black);
        paint(m, [&](Vec3 p, Vec3, Vec4 c) {
            float bloom = smoothstep(0, .45f, fbm(p * Vec3{4, 4, 2} + shift, 3)), scuff = smoothstep(.2f, .5f, gradient_noise(p * Vec3{5, 16, 3} + shift));
            return mix(mix(c, {.034f, .033f, .031f, .042f}, bloom), {.075f, .07f, .062f, .09f}, .5f * scuff);
        });
        uint32_t id = proto("Cylindrical fender", std::move(m), 1.9f);
        for (float x : bollards) {
            Vec3 c{x, face + radius + .012f, 1.98f};
            place(id, Mat4::from_basis({0, 0, 1}, {0, -1, 0}, {1, 0, 0}, c));
            for (float s : {-1.f, 1.f}) {
                Vec3 lip = c + Vec3{s * (.5f * run + .05f), 0, 0}, eye{x + s * 1.24f, face + .02f, 2.62f};
                chain(lip - Vec3{s * .3f, 0, .06f}, lip, 0);
                chain(lip, eye, .01f);
                place(nut, facing(eye - Vec3{0, .02f, 0}, {0, 1, 0}) * Mat4::scale(1.2f));
            }
        }
    }

    void bollardCastings() {
        // Tee head: the throat leans inland and the horns stop a steep line from lifting off.
        Mesh m = lathe({{.44f, 0}, {.44f, .045f}, {.425f, .06f}, {.25f, .075f}, {.215f, .1f}, {.19f, .16f}, {.178f, .26f}, {.18f, .36f}, {.2f, .45f}, {.215f, .5f}},
                       52, coated, bollardPart, yellow);
        std::vector<SweepKnot> path;
        const Vec3 horn[] = {{-.455f, .2f, .5f}, {-.45f, .55f, .62f}, {-.41f, .84f, .88f}, {-.33f, .98f, 1}, {-.2f, 1.06f, 1.12f}, {0, 1.1f, 1.2f},
                             {.2f, 1.06f, 1.12f}, {.33f, .98f, 1}, {.41f, .84f, .88f}, {.45f, .55f, .62f}, {.455f, .2f, .5f}};
        for (Vec3 h : horn) path.push_back({{h.x, 0, .535f + .06f * std::abs(h.x)}, {h.z, h.y}});
        join(m, rod(path, .152f, 28, coated, bollardPart, yellow));
        for (float a : {.35f, kPi - .35f, kPi + .35f, -.35f}) {
            Vec3 d{std::cos(a), std::sin(a), 0};
            join(m, block({.2f, .032f, .15f}, .008f, coated, bollardPart, yellow),
                 at(d * .27f + up * .12f) * Mat4::rotation_z(a) * Mat4::rotation_y(.5f));
        }
        paint(m, [&](Vec3 p, Vec3 n, Vec4 c) {
            bool head = p.z > .43f;
            float r = sierra::length(Vec2{p.x, p.y});
            // Black horns with a yellow crown and stem
            float stripe = head ? smoothstep(.235f, .243f, std::abs(p.x)) : 0;
            c = mix(c * (.85f + .3f * fbm(p * 5 + shift, 2)), {.02f, .02f, .021f, .028f}, stripe);
            // Hawsers strip the throat to iron; salt creeps under paint at the base.
            float throat = smoothstep(.13f, .2f, p.z) * smoothstep(.5f, .4f, p.z) * smoothstep(.3f, .2f, r);
            float chip = fbm(p * 11 + shift, 4) + .45f * throat + .28f * smoothstep(.09f, .03f, p.z) + .4f * (wear - .6f);
            c = mix(c, rustTone * (.8f + .5f * gradient_noise(p * 40)), smoothstep(.12f, .24f, chip));
            return mix(c, {.17f, .16f, .15f, .2f}, .6f * smoothstep(.55f, .75f, chip + .3f * n.y * throat));
        });
        uint32_t id = proto("Tee-head bollard", std::move(m), deck);
        CurveSet lines = cordage("Berthing hawser", hemp, linePart);
        for (size_t i = 0; i < bollards.size(); ++i) {
            Rng rng(seed.child("bollard", i));
            float yaw = rng.range(-.03f, .03f);
            Vec3 c{bollards[i], bollardY, deck - .002f};
            Mat4 xf = at(c) * Mat4::rotation_z(yaw);
            place(id, xf, Vec3(rng.range(.86f, 1.08f)));
            for (int k = 0; k < 8; ++k) {
                float a = kTwoPi * (k + .5f) / 8;
                place(nut, xf * at({.36f * std::cos(a), .36f * std::sin(a), .058f}));
            }
        }
        // An eye spliced line dropped over the horns, its tail flaked down clear of the rails.
        Vec3 c{bollards.back(), bollardY, deck};
        std::vector<Vec3> p;
        constexpr float r = .033f;
        for (int i = 0; i <= 50; ++i) {
            float a = -2.75f + 5.5f * i / 50;
            p.push_back(c + Vec3{.225f * std::cos(a), .225f * std::sin(a), .2f + .018f * std::sin(2 * a)});
        }
        Vec3 throat = c + Vec3{-.62f, -.1f, .12f};
        for (int i = 1; i <= 12; ++i) p.push_back(lerp(p[50], throat, i / 12.f));
        rope(lines, p, r);
        p = {c + Vec3{.225f * std::cos(-2.75f), .225f * std::sin(-2.75f), .21f}};
        for (int i = 1; i <= 12; ++i) p.push_back(lerp(p[0], throat + Vec3{0, .03f, .02f}, i / 12.f));
        rope(lines, p, r, .15f);
        p = {throat};
        Vec3 lay = c + Vec3{-1.25f, -.15f, r};
        for (int i = 1; i <= 10; ++i) {
            Vec3 q = lerp(throat, lay, i / 10.f);
            q.z = std::max(deck + r, lerpf(throat.z, deck + r, smoothstep(0, .6f, i / 10.f)));
            p.push_back(q);
        }
        // Long oval fakes, each lap laid inside the last
        Vec3 heart = lay + Vec3{-.95f, -.1f, 0};
        for (int i = 0; i < 210; ++i) {
            float a = .25f + i * .15f, in = 2.12f * r * a / kTwoPi;
            float rx = .88f - in, ry = .5f - in;
            if (ry < .06f) break;
            p.push_back(heart + Vec3{rx * std::cos(a), ry * std::sin(a), .004f * std::sin(3.1f * a)});
        }
        rope(lines, p, r, -.1f);
        out.curves.push_back(std::move(lines));
    }

    void ladder() {
        Mesh m;
        m.name = "Safety ladder";
        m.default_material = galvanized;
        m.default_part = ladderPart;
        float y = wallFace + .2f;
        for (float s : {-1.f, 1.f}) {
            join(m, block({.012f, .07f, 4.05f}, .003f, galvanized, ladderPart, steel), at({ladderX + s * .22f, y, .82f}));
            for (float z : {-.7f, .75f, 2.2f}) join(m, block({.012f, .2f, .07f}, .003f, galvanized, ladderPart, steel), at({ladderX + s * .23f, y - .1f, z}));
        }
        for (float z = -1.1f; z < 2.8f; z += .3f) join(m, bar({ladderX - .22f, y, z}, {ladderX + .22f, y, z}, .0145f, 12, galvanized, ladderPart, steel));
        // Raised grab hoops at the cope, painted for visibility
        for (float s : {-1.f, 1.f}) {
            float x = ladderX + s * .43f;
            join(m, rod({{{x, 4.82f, deck - .02f}}, {{x, 4.81f, deck + .16f}}, {{x, 4.72f, deck + .27f}}, {{x, 4.45f, deck + .29f}}, {{x, 4.18f, deck + .27f}},
                         {{x, 4.09f, deck + .16f}}, {{x, 4.08f, deck - .02f}}}, .019f, 12, coated, ladderPart, yellow));
        }
        paint(m, [&](Vec3 p, Vec3, Vec4 c) {
            float rust = smoothstep(.12f, .4f, fbm(p * 7 + shift, 3) + .35f * smoothstep(1.7f, .4f, p.z) + .3f * (wear - .6f));
            return zonation(p, mix(c, rustTone, .85f * rust), tide, .85f);
        });
        out.meshes.push_back(std::move(m));
    }

    // Paint films are fine grids so abrasion, tyre polish and aggregate loss have ragged edges.
    void markings() {
        Mesh m;
        m.name = "Safety markings";
        m.default_material = marking;
        m.default_part = paintPart;
        auto film = [&](Vec2 lo, Vec2 hi, float cell, auto colour) {
            int nx = std::max(1, int((hi.x - lo.x) / cell)), ny = std::max(1, int((hi.y - lo.y) / cell));
            std::vector<uint32_t> ids((nx + 1) * (ny + 1), ~0u);
            auto vertex = [&](int i, int j) {
                uint32_t& id = ids[j * (nx + 1) + i];
                if (id != ~0u) return id;
                Vec3 p{lerpf(lo.x, hi.x, float(i) / nx), lerpf(lo.y, hi.y, float(j) / ny), deck + .0016f};
                id = m.positions.size();
                m.positions.push_back(p);
                m.normals.push_back(up);
                m.uvs.push_back({p.x, p.y});
                m.vertex_albedo.push_back(colour(p));
                return id;
            };
            for (int j = 0; j < ny; ++j)
                for (int i = 0; i < nx; ++i) {
                    Vec3 p{lerpf(lo.x, hi.x, (i + .5f) / nx), lerpf(lo.y, hi.y, (j + .5f) / ny), 0};
                    float loss = fbm(p * 4.5f + shift, 4) + .3f * gradient_noise(p * 31) + .35f * (wear - .55f);
                    if (loss > .19f || std::abs(p.x - joint) < .02f) continue;
                    auto a = vertex(i, j), b = vertex(i + 1, j), c = vertex(i + 1, j + 1), d = vertex(i, j + 1);
                    m.indices.insert(m.indices.end(), {a, b, c, a, c, d});
                }
        };
        auto worn = [&](Vec3 p, Vec4 c) {
            float grime = saturate(.35f + .9f * fbm(p * 2.2f + shift, 3));
            return mix(c, {.09f, .078f, .055f, .12f}, .55f * grime);
        };
        auto stripe = [&](Vec3 p) { return worn(p, yellow * .82f); };
        film({-.5f * length + .03f, 4.66f}, {ladderX - .37f, 4.93f}, .026f, stripe);
        film({ladderX + .37f, 4.66f}, {.5f * length - .03f, 4.93f}, .026f, stripe);
        // Crane clearance lines and hatching where a snapped line would sweep
        for (float y : railY)
            for (float s : {-1.f, 1.f}) film({-.5f * length + .03f, y + s * .62f - .05f}, {.5f * length - .03f, y + s * .62f + .05f}, .025f, stripe);
        for (float x : bollards)
            film({x - .85f, 3.24f}, {x + .85f, 4.48f}, .024f, [&](Vec3 p) {
                float u = std::fmod((p.x + p.y) * .7071f + 40, .42f);
                return worn(p, mix(Vec4{.024f, .024f, .024f, .032f}, yellow * .8f, smoothstep(.2f, .22f, u) * smoothstep(.42f, .4f, u)));
            });
        geom_ops::compute_tangents(m);
        geom_ops::ensure_attrs(m);
        out.meshes.push_back(std::move(m));
    }

    void furniture() {
        Mesh m;
        m.name = "Edge angle and service covers";
        m.default_material = bare;
        m.default_part = copePart;
        // Steel nosing protects the arris from hawsers.
        for (Vec2 span : {Vec2{-.5f * length + .01f, joint - .015f}, Vec2{joint + .015f, ladderX - .35f}, Vec2{ladderX + .35f, .5f * length - .01f}}) {
            float mid = .5f * (span.x + span.y), run = span.y - span.x;
            join(m, block({run, .07f, .012f}, .003f, bare, copePart, rustTone), at({mid, face - .032f, deck + .002f}));
            join(m, block({run, .012f, .13f}, .003f, bare, copePart, rustTone), at({mid, face + .002f, deck - .06f}));
        }
        // Checkered hatch over the shore services pit, and slotted deck drains
        Vec3 pit{fenders.front() + .35f, .3f, deck};
        join(m, block({1.36f, .96f, .012f}, .004f, bare, slabPart, rustTone * .8f), at(pit + up * .001f));
        for (int k = 0; k < 2; ++k) join(m, block({.62f, .86f, .012f}, .004f, galvanized, slabPart, steel * .72f), at(pit + Vec3{(k - .5f) * .645f, 0, .009f}));
        for (int i = 0; i < 24; ++i)
            for (int j = 0; j < 16; ++j)
                join(m, block({.03f, .008f, .004f}, .0015f, galvanized, slabPart, steel * .85f),
                     at(pit + Vec3{(i - 11.5f) * .052f, (j - 7.5f) * .052f, .0165f}) * Mat4::rotation_z((i + j) % 2 ? .785f : -.785f));
        for (float x : {-.36f * length, .06f * length, .4f * length}) {
            Vec3 c{x, -1.55f, deck};
            join(m, block({.52f, .52f, .01f}, .003f, mastic, slabPart, black * .5f), at(c + up * .0005f));
            for (int i = 0; i < 11; ++i) join(m, block({.46f, .018f, .02f}, .003f, bare, slabPart, rustTone * .8f), at(c + Vec3{0, (i - 5) * .043f, .002f}));
            for (float s : {-1.f, 1.f}) {
                join(m, block({.52f, .024f, .022f}, .003f, bare, slabPart, rustTone * .9f), at(c + Vec3{0, s * .248f, .003f}));
                join(m, block({.024f, .5f, .022f}, .003f, bare, slabPart, rustTone * .9f), at(c + Vec3{s * .248f, 0, .003f}));
            }
        }
        paint(m, [&](Vec3 p, Vec3, Vec4 c) {
            float wearing = smoothstep(.05f, .4f, fbm(p * Vec3{3, 9, 9} + shift, 3));
            return mix(c * (1 + .5f * gradient_noise(p * 13)), {.15f, .125f, .105f, .18f}, .45f * wearing);
        });
        out.meshes.push_back(std::move(m));
    }

    // Lee bank, rounding down past either end of the wall
    float slope(float x, float y) const { return deck - .5f - (back - y) * .72f - 1.15f * std::max(0.f, std::abs(x) - .5f * length + .1f); }

    void leeSlope() {
        auto stones = armourStone(revetment, granite, 9);
        Mesh core;
        core.name = "Filter layer";
        core.default_material = mat_id(B::GravelRoad);
        core.default_part = revetment;
        constexpr int nx = 60, ny = 34;
        for (int j = 0; j <= ny; ++j)
            for (int i = 0; i <= nx; ++i) {
                float y = back + .5f - 5.6f * j / ny, x = (length + 1.6f) * (float(i) / nx - .5f);
                core.positions.push_back({x, y, slope(x, y) - .46f - 2.2f * smoothstep(-.1f, .8f, std::abs(x) - .5f * length) + .16f * gradient_noise(Vec3{x, y, 0} * 2.3f + shift)});
                core.uvs.push_back({x, y});
                core.vertex_albedo.push_back({.034f, .032f, .027f, .05f});
                if (i == nx || j == ny) continue;
                uint32_t a = j * (nx + 1) + i, d = a + nx + 1;
                core.indices.insert(core.indices.end(), {a, d + 1, a + 1, a, d, d + 1});
            }
        geom_ops::compute_tangents(core);
        geom_ops::ensure_attrs(core);
        paint(core, [&](Vec3 p, Vec3, Vec4 c) { return zonation(p, c, tide); });
        out.meshes.push_back(std::move(core));
        auto spots = geom_ops::poisson_disk(seed.child("armour lay"), {-.5f * length - 1.35f, back - 6.1f}, {.5f * length + 1.35f, back - .28f}, .5f);
        for (size_t i = 0; i < spots.size(); ++i) {
            Rng rng(seed.child("armour stone", i));
            Vec2 p = spots[i];
            float u = rng.uniform(), size = .4f + .48f * u * u, spin = rng.range(0, kTwoPi), lean = rng.range(-.5f, .5f), tip = rng.range(-.4f, .4f);
            float tone = rng.range(.4f, .75f), sink = rng.range(-.25f, .3f);
            if (std::min(deck, slope(p.x, p.y)) < -1.7f) continue;
            float z = std::min(slope(p.x, p.y), deck - .72f * size) + sink * size;
            // Wet stones darken below the wave run-up.
            float wet = smoothstep(.35f, 1.35f, z + .3f * gradient_noise(Vec3{p.x, p.y, 0} * 1.7f + shift));
            Vec3 tint = lerp(Vec3{.27f, .29f, .19f}, Vec3{1, .98f, .94f}, wet) * tone;
            place(stones[rng.range_int(0, 8)], at({p.x, p.y, z}) * Mat4::rotation_z(spin) * Mat4::rotation_x(.5f + lean) * Mat4::rotation_y(tip) * Mat4::scale(size),
                  tint, lerpf(.42f, 1, wet));
        }
    }

    void growth() {
        auto f = fouling(200);
        for (int i = 0; i < int(150 * length); ++i) {
            Rng rng(seed.child("wall colony", i));
            float x = rng.range(-.49f, .49f) * length, z = rng.range(-.75f, 1.02f) * tide;
            if (std::abs(x - ladderX) < .02f) continue;
            colonise(f, {x, wallFace - .002f, z}, {0, 1, 0}, rng, tide, .9f);
        }
        for (float s : {-1.f, 1.f})
            for (int i = 0; i < 420; ++i) {
                Rng rng(seed.child(s > 0 ? "end colony a" : "end colony b", i));
                float y = rng.range(back + 1.2f, wallFace - .1f), z = rng.range(-.75f, 1.02f) * tide;
                colonise(f, {s * (.5f * length - .002f), y, z}, {s, 0, 0}, rng, tide, .9f);
            }
    }

    void build(bool afloat) {
        murky = afloat;
        structure();
        craneRails();
        fendering();
        cylinders();
        bollardCastings();
        ladder();
        markings();
        furniture();
        leeSlope();
        growth();
        out.bounds = geom_ops::compute_asset_bounds(out);
        out.bounds.min.z = -.8f; // Frame on what shows above the water
        bake();
        if (!afloat) return;
        weather(1.9f, .046f, 6);
        surface(brine("port_water"), 17, .21f);
        harborBed(17, {8, 1}, 0, [&](float x, float y) {
            float flat = -2.15f + .25f * fbm(Vec3{x, y, 0} * .15f + shift, 3);
            return y > back ? flat : std::max(flat, std::min(slope(x, y) - .55f, -.9f));
        }, -.2f, -1);
    }
};

bool generate_asset(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out.asset_name = "concrete_quay_bollard_fender";
    out.category = "structure.maritime";
    Quay quay(out, seed, params, env);
    quay.build(params.get_float("water_plane", 1) > .5f);
    out.terrain_hint.enabled = false;
    out.terrain_hint.preferred_camera_dist = 27;
    out.terrain_hint.preferred_target_z = 1.6f;
    out.estimated_mass_kg = 2400.0 * quay.length * 9.6 * 10.2 * .55;
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("concrete_quay_bollard_fender", "structure.maritime",
                    "Commercial port quay wall with cone fenders, tee-head bollards and embedded crane rails", generate_asset)
