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

// +X runs from a to b and +Z stays as close to vertical as possible.
Mat4 along(Vec3 a, Vec3 b) {
    Vec3 x = normalize(b - a);
    Vec3 y = std::abs(x.z) > .999f ? Vec3{0, 1, 0} : normalize(cross(up, x));
    return Mat4::from_basis(x, y, cross(x, y), (a + b) * .5f);
}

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

// The floats ride at a fixed freeboard, so the still water line is their fouling line.
constexpr float freeboard = .52f, plankDepth = .038f, draft = .46f;
constexpr float backEdge = -5, mainWidth = 2.5f, fingerWidth = 1.25f, fingerLength = 7.5f;
constexpr float mainFront = backEdge + mainWidth, fingerTip = mainFront + fingerLength;
constexpr float pileTop = 3.55f, pileRadius = .165f, fingerHalf = .5f * fingerWidth;
constexpr Vec4 cedar{.122f, .086f, .056f, .24f}, grain{.066f, .042f, .026f, .16f}, cement{.15f, .144f, .127f, .18f};
constexpr Vec4 zinc{.2f, .204f, .205f, .21f}, aluminium{.29f, .294f, .296f, .32f}, rustTone{.095f, .046f, .023f, .13f};
constexpr Vec4 white{.45f, .45f, .425f, .5f}, black{.017f, .017f, .018f, .024f}, orange{.5f, .085f, .012f, .56f};

struct Marina : Yard {
    float length, tide;
    PartId floatPart, deckPart, walerPart, rubPart, pilePart, hoopPart, powerPart, cleatPart, safetyPart, gangPart, lineP;
    MaterialId concrete, boards, framing, rubber, galvanized, alloy, poly, enamel, lens, ringPaint, nylon, hose, wornIron;
    uint32_t nut = 0, screw = 0;
    std::vector<float> fingers;

    Marina(AssetGeometry& a, Seed s, const AssetParams& params, const EnvState& e) : Yard(a, s, e) {
        length = clampf(params.get_float("length", 16), 12, 48);
        tide = clampf(params.get_float("tide_range", 1.1f), .3f, 1.6f);
        floatPart = out.register_part("Concrete pontoons", "marina.float");
        deckPart = out.register_part("Cedar decking", "marina.deck");
        walerPart = out.register_part("Timber walers and knees", "marina.framing");
        rubPart = out.register_part("Rubber rub rails", "marina.fender");
        pilePart = out.register_part("Guide piles", "marina.piling");
        hoopPart = out.register_part("Roller pile hoops", "marina.pile_guide");
        powerPart = out.register_part("Shore power pedestals", "marina.utility");
        cleatPart = out.register_part("Dock cleats", "maritime.mooring");
        safetyPart = out.register_part("Life ring station", "marina.safety");
        gangPart = out.register_part("Aluminum gangway", "marina.gangway");
        lineP = out.register_part("Lines and hoses", "maritime.line");
        concrete = stock(B::WeatheredConcrete, "pontoon_concrete", cement, .84f);
        adjust(concrete, [](PhysicalMaterial& m) {
            m.bump_strength = .1f;
            m.weathering_tint = {.12f, .11f, .09f};
        });
        boards = stock(B::LimeMortar, "weathered_cedar", cedar, .8f);
        framing = stock(B::LimeMortar, "treated_waler", cedar * .8f, .82f);
        for (auto id : {boards, framing}) adjust(id, [](PhysicalMaterial& m) {
            m.bump_scale = 80;
            m.bump_strength = .07f;
            m.weathering_tint = {.085f, .075f, .061f};
            m.density_kg_m3 = 390;
            m.combustibility = .7f;
            m.moisture_darkening = .5f;
        });
        rubber = stock(B::DefaultNeutral, "dock_bumper_rubber", black, .6f);
        adjust(rubber, [](PhysicalMaterial& m) { m.weathering_tint = {.036f, .035f, .033f}; });
        galvanized = stock(B::GalvanizedSteel, "hot_dip_galvanizing", zinc, .52f);
        adjust(galvanized, [](PhysicalMaterial& m) {
            m.metallic = .35f;
            m.weathering_tint = {.15f, .13f, .105f};
        });
        alloy = stock(B::DefaultNeutral, "mill_finish_aluminum", aluminium, .38f);
        adjust(alloy, [](PhysicalMaterial& m) {
            m.metallic = .6f;
            m.weathering_tint = {.22f, .21f, .195f};
            m.density_kg_m3 = 2700;
        });
        poly = stock(B::DefaultNeutral, "white_polymer", white, .45f, .05f);
        enamel = stock(B::DefaultNeutral, "black_polymer", black, .5f);
        ringPaint = stock(B::DefaultNeutral, "safety_orange_shell", orange, .42f, .1f);
        adjust(poly, [](PhysicalMaterial& m) { m.weathering_tint = {.27f, .25f, .21f}; });
        adjust(ringPaint, [](PhysicalMaterial& m) { m.weathering_tint = {.3f, .09f, .03f}; });
        lens = stock(B::DefaultNeutral, "amber_lens", {.42f, .24f, .055f, .5f}, .22f, .4f);
        nylon = stock(B::DefaultNeutral, "nylon_dock_line", {.36f, .35f, .31f, .5f}, .8f);
        hose = stock(B::DefaultNeutral, "marine_hose", {.33f, .345f, .35f, .4f}, .48f);
        wornIron = stock(B::LimeMortar, "rusted_hardware", rustTone, .7f);

        nut = proto("Waler tie rod", 1);
        Mesh head = lathe({{.034f, 0}, {.033f, .006f}, {0, .006f}}, 14, galvanized, walerPart, zinc);
        join(head, lathe({{.018f, .005f}, {.018f, .02f}, {.015f, .023f}, {0, .023f}}, 6, galvanized, walerPart, zinc * .8f));
        join(head, lathe({{.01f, .022f}, {.01f, .036f}, {0, .037f}}, 8, galvanized, walerPart, zinc));
        out.prototypes[nut].meshes.push_back(std::move(head));
        screw = proto("Deck screw", lathe({{.0055f, 0}, {.005f, .001f}, {0, .0008f}}, 7, enamel, deckPart, {.05f, .045f, .04f, .07f}), freeboard);
        int n = std::max(2, int(std::round(length / 8)));
        for (int i = 0; i < n; ++i) fingers.push_back((i - .5f * (n - 1)) * 8 + .45f);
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

    // Sawn timber along X. Season checks and raised grain run with its length.
    Mesh timber(Seed s, Vec3 size, MaterialId mat, PartId part, Vec4 face, Vec4 core, float decay, float du,
                float dv) const {
        struct Check {
            int side;
            float x, half, s, width, depth;
        };
        Rng rng(s);
        std::vector<Check> checks;
        int splits = int((3 + 7 * decay) * (1 + size.x * .3f));
        for (int i = 0; i < splits; ++i) {
            Check c;
            c.side = rng.range_int(0, 3);
            float across = c.side % 2 ? size.y : size.z;
            bool end = rng.chance(.45f);
            c.half = rng.range(.12f, .75f) * (.4f + decay);
            c.x = end ? (rng.chance(.5f) ? .5f : -.5f) * size.x : rng.range(-.5f, .5f) * size.x;
            c.s = rng.range(-.42f, .42f) * across;
            c.width = rng.range(.0025f, .0065f);
            c.depth = rng.range(.004f, .013f) * (.5f + decay);
            checks.push_back(c);
        }
        Vec3 q = shift + rng.unit_sphere() * 17;
        Vec3 h = size * .5f;
        float round = std::min({.011f + .007f * decay, .3f * h.y, .3f * h.z});
        struct Station {
            Vec3 p, n;
            int side;
            float s;
        };
        std::vector<Station> ring;
        const Vec3 normals[] = {{0, 1, 0}, {0, 0, 1}, {0, -1, 0}, {0, 0, -1}};
        for (int k = 0; k < 4; ++k) {
            Vec3 n = normals[k], t = cross(Vec3{1, 0, 0}, n);
            float reach = std::abs(dot(h, t)) - round, out = std::abs(dot(h, n));
            int cells = std::max(2, int(2 * reach / dv));
            for (int i = 0; i <= cells; ++i) {
                float a = reach * (2.f * i / cells - 1);
                ring.push_back({n * out + t * a, n, k, a});
            }
        }
        Mesh m;
        m.default_material = mat;
        m.default_part = part;
        int nx = std::max(2, int(size.x / du)), nr = ring.size();
        auto surface = [&](float x, const Station& r, Vec4& tone) {
            float ridge = gradient_noise(q + Vec3{x * .8f, r.s * 85, float(r.side) * 9});
            float broad = gradient_noise(q + Vec3{x * .3f, r.s * 17, float(r.side) * 5});
            float blotch = fbm(q + Vec3{x * .9f, r.s * 3, float(r.side)}, 3);
            float gap = 0, dip = 0;
            for (const auto& c : checks) {
                if (c.side != r.side) continue;
                float reach = saturate(1 - std::abs(x - c.x) / c.half);
                if (reach <= 0) continue;
                float wander = c.s + .009f * gradient_noise(q + Vec3{x * 2.3f, c.s * 40, 3});
                float open = std::max(c.width, .35f * dv) * std::sqrt(reach), d = std::abs(r.s - wander);
                float cut = (1 - smoothstep(.45f * open, 1.7f * open, d)) * smoothstep(0, .2f, reach);
                gap = std::max(gap, cut);
                dip = std::max(dip, cut * c.depth);
            }
            float bleach = saturate(.62f + .55f * broad + .5f * blotch + .25f * ridge);
            float gain = (1 + .26f * ridge + .2f * broad) * (1 - .82f * gap);
            tone = mix(core, face, bleach) * std::max(.06f, gain);
            return dip - (.0012f + .0016f * decay) * ridge - .0012f * broad;
        };
        for (int i = 0; i <= nx; ++i) {
            float x = size.x * (float(i) / nx - .5f);
            for (int j = 0; j < nr; ++j) {
                Vec4 tone;
                float in = surface(x, ring[j], tone);
                float frayed = i == 0 || i == nx ? .006f * gradient_noise(q + ring[j].p * 40) : 0;
                m.positions.push_back(ring[j].p - ring[j].n * in + Vec3{x + frayed, 0, 0});
                m.vertex_albedo.push_back(tone);
                m.uvs.push_back({x, float(j) / nr});
                if (i == nx) continue;
                uint32_t a = i * nr + j, b = i * nr + (j + 1) % nr;
                m.indices.insert(m.indices.end(), {a, b, b + nr, a, b + nr, a + nr});
            }
        }
        for (int end : {0, 1}) {
            uint32_t ringStart = end ? nx * nr : 0, base = m.positions.size();
            Vec4 grain = mix(core, face, .4f) * .6f;
            for (int j = 0; j < nr; ++j) {
                m.positions.push_back(m.positions[ringStart + j]);
                m.vertex_albedo.push_back(grain * (.8f + .35f * hash_float(uint32_t(j * 7 + end))));
                m.uvs.push_back({});
            }
            m.positions.push_back({(end - .5f) * size.x * .999f, 0, 0});
            m.vertex_albedo.push_back(grain * .55f);
            m.uvs.push_back({});
            for (int j = 0; j < nr; ++j) {
                uint32_t a = base + j, b = base + (j + 1) % nr, c = base + nr;
                if (end) std::swap(a, b);
                m.indices.insert(m.indices.end(), {b, a, c});
            }
        }
        geom_ops::compute_tangents(m);
        geom_ops::ensure_attrs(m);
        return m;
    }

    static float square(float x) { return x * x; }

    // Growth hugs a floating waterline: a slime band above, dense turf below.
    Vec4 waterline(Vec3 p, Vec4 c) const {
        float n = .05f * fbm(p * 3 + shift, 3) + .025f * gradient_noise(p * 17), z = p.z + n;
        float grit = 1 + .4f * gradient_noise(p * 41);
        c = mix(c, {.03f, .029f, .021f, .06f}, .85f * smoothstep(.24f, .12f, z));
        c = mix(c, Vec4{.013f, .018f, .006f, .13f} * grit, .9f * smoothstep(.085f, .03f, z));
        c = mix(c, Vec4{.022f, .022f, .01f, .1f} * grit, .9f * smoothstep(.01f, -.07f, z));
        return murky ? veil(p.z, c, -.15f, -.9f) : c;
    }

    void pontoon(Mesh& hull, Vec3 lo, Vec3 hi) {
        Mesh m = casting(lo, hi, {.11f, .11f, .06f}, .02f, concrete, floatPart, cement, .8f, 0b010000);
        float tone = .85f + .3f * hash_float(uint32_t(hull.positions.size()));
        paint(m, [&](Vec3 p, Vec3 n, Vec4 c) {
            float cloud = fbm(p * 1.1f + shift, 4), broom = gradient_noise(Vec3{p.x * 2, p.y * 85, 0});
            c = c * (tone * (1 + .4f * cloud + .09f * broom * n.z));
            float streak = smoothstep(.05f, .4f, fbm(Vec3{(p.x + p.y) * 9, 2, p.z} + shift, 2)) * (1 - std::abs(n.z));
            c = mix(c, {.075f, .07f, .055f, .1f}, .5f * streak);
            float grime = smoothstep(.1f, .45f, fbm(p * 2.3f + shift + Vec3(7), 3));
            c = mix(c, {.09f, .085f, .068f, .12f}, .5f * grime * std::max(0.f, n.z));
            return waterline(p, c);
        });
        join(hull, m);
    }

    void floats() {
        Mesh hull;
        hull.name = "Pontoons";
        hull.default_material = concrete;
        hull.default_part = floatPart;
        int modules = std::max(3, int(std::round(length / 4)));
        float pitch = length / modules;
        for (int i = 0; i < modules; ++i) {
            float x = -.5f * length + pitch * i;
            pontoon(hull, {x + .025f, backEdge + .09f, -draft}, {x + pitch - .025f, mainFront - .09f, freeboard});
        }
        // Slotted finger floats leave open water under the boards.
        for (float x : fingers)
            for (int k = 0; k < 3; ++k) {
                float y = mainFront + .2f + k * 2.45f;
                pontoon(hull, {x - fingerHalf + .1f, y, -draft}, {x + fingerHalf - .1f, y + 2.2f, freeboard - .11f});
            }
        out.meshes.push_back(std::move(hull));
    }

    // Boards run across the walk on hidden sleepers; each prototype is a different stick.
    std::vector<uint32_t> boardSet(const char* name, float len, float width, int count) {
        std::vector<uint32_t> ids;
        for (int i = 0; i < count; ++i) {
            Seed s = seed.child(name, i);
            float red = Rng(s.child("tone")).uniform();
            Vec4 face = mix(cedar, {.14f, .125f, .105f, .26f}, saturate(1.3f * wear * (.45f + .7f * red)));
            Mesh m = timber(s, {len, width, plankDepth}, boards, deckPart, face, grain, .3f + .5f * wear, .085f, .0105f);
            paint(m, [&](Vec3 p, Vec3 n, Vec4 c) {
                float bleed = 0;
                for (float e : {-.42f * len, 0.f, .42f * len}) bleed = std::max(bleed, std::exp(-square((p.x - e) / .035f) - square((std::abs(p.y) - .035f) / .009f)));
                return mix(c, {.04f, .034f, .03f, .07f}, .5f * bleed * std::max(0.f, n.z));
            });
            ids.push_back(proto(name, std::move(m), freeboard));
        }
        return ids;
    }

    void decking() {
        auto wide = boardSet("Main walk board", mainWidth - .5f, .14f, 9);
        auto narrow = boardSet("Finger board", fingerWidth - .1f, .14f, 8);
        auto lay = [&](const std::vector<uint32_t>& ids, bool alongX, float fixed, float from, float to, float half, const char* tag) {
            int i = 0;
            for (float t = from + .07f; t < to - .06f; t += .1465f, ++i) {
                Rng rng(seed.child(tag, i));
                float slip = rng.range(-.004f, .004f), yaw = rng.range(-.003f, .003f), lift = rng.range(-.0015f, .002f), tone = rng.range(.68f, 1.22f);
                bool fresh = rng.chance(.05f), flip = rng.chance(.5f), lost = rng.chance(.12f * env.wind_damage * env.age);
                int pick = rng.range_int(0, int(ids.size()) - 1);
                if (lost) continue;
                Vec3 c = alongX ? Vec3{t, fixed + slip, 0} : Vec3{fixed + slip, t, 0};
                c.z = freeboard + .5f * plankDepth + .012f + lift;
                float turn = (alongX ? kHalfPi : 0) + (flip ? kPi : 0) + yaw;
                place(ids[pick], at(c) * Mat4::rotation_z(turn), fresh ? Vec3{1.5f, 1.3f, 1.05f} : Vec3(tone));
                Mat4 frame = at({c.x, c.y, freeboard + plankDepth + .012f + lift}) * Mat4::rotation_z(turn);
                for (float e : {-.42f, 0.f, .42f})
                    for (float s : {-.035f, .035f}) place(screw, frame * at({e * 2 * half, s, 0}));
            }
        };
        lay(wide, true, .5f * (backEdge + mainFront), -.5f * length + .03f, .5f * length - .03f, .5f * mainWidth - .25f, "main lay");
        for (size_t k = 0; k < fingers.size(); ++k)
            lay(narrow, false, fingers[k], mainFront + .02f, fingerTip - .09f, fingerHalf - .05f, k ? "finger lay b" : "finger lay a");
    }

    void framingAndRails() {
        Mesh m, r;
        m.name = "Walers";
        m.default_material = framing;
        m.default_part = walerPart;
        r.name = "Rub rails";
        r.default_material = rubber;
        r.default_part = rubPart;
        int serial = 0;
        // D-section bumper, bolted through the waler
        std::vector<Vec2> dee{{-.045f, 0}, {.045f, 0}};
        for (int i = 0; i <= 8; ++i) {
            float a = kPi * i / 8;
            dee.push_back({.045f * std::cos(a), .014f + .05f * std::sin(a)});
        }
        auto edge = [&](Vec3 a, Vec3 b, Vec3 outward, bool bumper = true) {
            Vec3 run = normalize(b - a);
            float total = sierra::length(b - a);
            int sticks = std::max(1, int(std::round(total / 4)));
            for (int i = 0; i < sticks; ++i) {
                float len = total / sticks;
                Vec3 c = a + run * (len * (i + .5f)) + outward * .045f;
                c.z = freeboard - .095f;
                Mesh w = timber(seed.child("waler", serial++), {len - .006f, .085f, .225f}, framing, walerPart, mix(cedar, {.115f, .102f, .083f, .22f}, wear), grain,
                                .3f + .5f * wear, .1f, .02f);
                join(m, w, Mat4::from_basis(run, cross(up, run), up, c));
            }
            for (float t = .5f; t < total; t += 1) {
                Vec3 p = a + run * t + outward * .088f;
                place(nut, facing({p.x, p.y, freeboard - .16f}, outward));
            }
            if (!bumper) return;
            SweepOptions o;
            o.material = rubber;
            o.part = rubPart;
            o.up = outward;
            o.steps_per_span = 1;
            std::vector<SweepKnot> path;
            for (int i = 0; i <= 8; ++i) {
                Vec3 p = a + run * (total * i / 8.f) + outward * .087f;
                path.push_back({{p.x, p.y, freeboard - .045f}});
            }
            join(r, dyed(geom_ops::sweep_profile(dee, path, o), black));
        };
        float h = .5f * length, w = fingerHalf - .09f;
        edge({-h, backEdge + .09f, 0}, {h, backEdge + .09f, 0}, {0, -1, 0});
        float from = -h;
        for (float x : fingers) {
            edge({from, mainFront - .09f, 0}, {x - w - .09f, mainFront - .09f, 0}, {0, 1, 0});
            from = x + w + .09f;
            for (float s : {-1.f, 1.f}) edge({x + s * w, mainFront, 0}, {x + s * w, fingerTip - .09f, 0}, {s, 0, 0});
            edge({x - w - .09f, fingerTip - .09f, 0}, {x + w + .09f, fingerTip - .09f, 0}, {0, 1, 0});
            // Triangular knees stiffen the finger against boats swinging on their lines.
            for (float s : {-1.f, 1.f}) {
                Vec3 root{x + s * (w + .09f), mainFront, 0};
                constexpr float leg = 1.05f;
                Mesh knee;
                knee.default_material = galvanized;
                knee.default_part = walerPart;
                constexpr int n = 14;
                for (int j = 0; j <= n; ++j)
                    for (int i = 0; i <= n; ++i) {
                        float u = float(i) / n, v = float(j) / n * (1 - u);
                        knee.positions.push_back({s * leg * u, leg * v, 0});
                        knee.uvs.push_back({u, v});
                        if (i == n || j == n) continue;
                        uint32_t q = j * (n + 1) + i, d = q + n + 1;
                        if (s > 0) knee.indices.insert(knee.indices.end(), {q, q + 1, d + 1, q, d + 1, d});
                        else knee.indices.insert(knee.indices.end(), {q, d + 1, q + 1, q, d, d + 1});
                    }
                knee.double_sided = true;
                geom_ops::compute_tangents(knee);
                geom_ops::ensure_attrs(knee);
                join(m, dyed(std::move(knee), zinc * .8f), at({root.x, root.y, freeboard + .052f}));
                Vec3 a{root.x + s * leg, mainFront + .02f, 0}, b{root.x, mainFront + leg, 0};
                edge(a, b, normalize(Vec3{s, 1, 0}));
                for (Vec2 q : {Vec2{.12f, .12f}, Vec2{.72f, .1f}, Vec2{.1f, .72f}, Vec2{.42f, .42f}})
                    place(nut, at({root.x + s * q.x, root.y + q.y, freeboard + .053f}) * Mat4::scale(.8f));
            }
        }
        edge({from, mainFront - .09f, 0}, {h, mainFront - .09f, 0}, {0, 1, 0});
        for (float s : {-1.f, 1.f}) edge({s * h, backEdge + .09f, 0}, {s * h, mainFront - .09f, 0}, {s, 0, 0});
        paint(m, [&](Vec3 p, Vec3, Vec4 c) {
            if (p.z > freeboard + .04f) return mix(c, {.16f, .15f, .13f, .19f}, smoothstep(0, .4f, fbm(p * 5 + shift, 3)));
            return mix(c, {.06f, .06f, .04f, .14f}, .7f * smoothstep(.36f, .28f, p.z + .04f * gradient_noise(p * 7)));
        });
        paint(r, [&](Vec3 p, Vec3, Vec4 c) {
            float scuff = smoothstep(.12f, .45f, fbm(p * Vec3{2.2f, 2.2f, 14} + shift, 3));
            return mix(c, {.14f, .137f, .13f, .17f}, .45f * scuff);
        });
        out.meshes.push_back(std::move(m));
        out.meshes.push_back(std::move(r));
        // Curb timbers sit on the open margin of the main walk.
        Mesh curb;
        curb.name = "Service channel lids";
        curb.default_material = framing;
        curb.default_part = walerPart;
        for (float y : {backEdge + .155f, mainFront - .155f})
            for (int i = 0; i < 4; ++i)
                join(curb, timber(seed.child("lid", serial++), {length / 4 - .012f, .165f, .04f}, framing, walerPart, mix(cedar, {.115f, .102f, .083f, .22f}, wear) * 1.05f,
                                  grain, .3f + .5f * wear, .09f, .0125f), at({(i - 1.5f) * length / 4, y, freeboard + .033f}));
        out.meshes.push_back(std::move(curb));
    }

    void guidePiles(const Fouling& f) {
        std::vector<Vec3> spots;
        for (float x : {fingers.front(), fingers.back()}) spots.push_back({x, fingerTip + .33f, 1});
        for (float s : {-1.f, 1.f}) spots.push_back({s * (.5f * length - 1.3f), backEdge - .36f, -1});
        for (size_t k = 0; k < spots.size(); ++k) {
            Rng rng(seed.child("guide pile", k));
            Vec3 c{spots[k].x, spots[k].y, 0};
            float overhang = spots[k].z, lean = rng.range(-.006f, .006f), tilt = rng.range(-.006f, .006f);
            std::vector<Vec2> line{{pileRadius, -5.5f}, {pileRadius, -1.5f}};
            for (float z = -1.4f; z < pileTop; z += z < 1.5f ? .045f : .12f) line.push_back({pileRadius, z});
            line.push_back({pileRadius, pileTop});
            Mesh m = lathe(line, 44, galvanized, pilePart, zinc);
            m.name = "Guide pile";
            Vec3 q = shift + Vec3(k * 3.7f);
            paint(m, [&](Vec3 p, Vec3 n, Vec4 v) {
                float spiral = std::abs(std::remainder(p.z * 1.1f - std::atan2(p.y, p.x) / kTwoPi + k, 1));
                v = v * (1 + .3f * fbm(p * Vec3{4, 4, .8f} + q, 3) - .22f * smoothstep(.018f, .006f, spiral));
                // Rollers burnish vertical lanes through the tidal range.
                float lane = 0;
                for (int i = 0; i < 4; ++i) lane = std::max(lane, smoothstep(.97f, .995f, n.x * std::cos(kHalfPi * i) + n.y * std::sin(kHalfPi * i)));
                lane *= smoothstep(-.6f, 0, p.z) * smoothstep(1.7f, 1.2f, p.z);
                v = mix(v, rustTone, .75f * smoothstep(.12f, .42f, fbm(p * Vec3{7, 7, 1.6f} + q, 3) + .25f * smoothstep(1.7f, .7f, p.z) + .3f * (wear - .7f)));
                return mix(zonation(p + q * Vec3{1, 1, 0}, v, tide, .95f), {.12f, .115f, .1f, .16f}, .75f * lane);
            });
            Mat4 xf = at(c) * Mat4::rotation_x(lean) * Mat4::rotation_y(tilt);
            // Conical caps keep birds off the pile heads.
            join(m, lathe({{pileRadius + .012f, -.12f}, {pileRadius + .014f, 0}, {pileRadius + .006f, .02f}, {.02f, .3f}, {0, .305f}}, 44, poly, pilePart, white), at({0, 0, pileTop}));
            Mesh placed;
            placed.name = "Guide pile";
            placed.default_material = galvanized;
            placed.default_part = pilePart;
            join(placed, m, xf);
            out.meshes.push_back(std::move(placed));
            for (int i = 0; i < 60; ++i) {
                float a = rng.range(0, kTwoPi), z = rng.range(-.75f, 1.02f) * tide;
                if (std::abs(z - freeboard) < .24f || std::abs(std::remainder(a, kHalfPi)) < .3f) continue;
                Vec3 d{std::cos(a), std::sin(a), 0};
                colonise(f, xf.transform_point(d * (pileRadius - .002f) + up * z), d, rng, tide, .85f);
            }
            // Square steel yoke with four rollers, bolted back to the float
            Mesh y;
            y.name = "Pile hoop";
            y.default_material = galvanized;
            y.default_part = hoopPart;
            constexpr float half = .285f;
            float z = freeboard + .075f;
            for (float s : {-1.f, 1.f}) {
                join(y, block({2 * half + .06f, .06f, .09f}, .006f, galvanized, hoopPart, zinc * .85f), at(c + Vec3{0, s * half, z}));
                join(y, block({.06f, 2 * half, .09f}, .006f, galvanized, hoopPart, zinc * .85f), at(c + Vec3{s * half, 0, z}));
                join(y, block({.05f, .48f, .06f}, .005f, galvanized, hoopPart, zinc * .8f), at(c + Vec3{s * .2f, -overhang * .5f, z}));
                for (int axis = 0; axis < 2; ++axis) {
                    Vec3 d = axis ? Vec3{0, s, 0} : Vec3{s, 0, 0}, t = cross(up, d);
                    Vec3 hub = c + d * (pileRadius + .047f) + up * (z + .062f);
                    std::vector<Vec2> roller{{.018f, -.085f}, {.044f, -.082f}, {.044f, -.05f}, {.036f, 0}, {.044f, .05f}, {.044f, .082f}, {.018f, .085f}};
                    join(y, lathe(roller, 20, enamel, hoopPart, black * 1.5f), facing(hub, t));
                    join(y, bar(hub - t * .125f, hub + t * .125f, .012f, 10, galvanized, hoopPart, zinc));
                    for (float e : {-1.f, 1.f}) join(y, block({.05f, .012f, .11f}, .003f, galvanized, hoopPart, zinc * .85f),
                                                    Mat4::from_basis(d, cross(up, d), up, hub + t * (e * .108f) - up * .03f + d * .008f));
                }
            }
            paint(y, [&](Vec3 p, Vec3, Vec4 v) {
                if (v.x < .05f) return v;
                return mix(v, rustTone, .7f * smoothstep(.15f, .45f, fbm(p * 11 + shift, 3) + .3f * (wear - .5f)));
            });
            out.meshes.push_back(std::move(y));
        }
    }

    std::vector<Vec3> cleats, pedestals;

    void deckGear() {
        constexpr float seat = freeboard + plankDepth + .012f;
        Mesh horn = block({.2f, .068f, .014f}, .005f, alloy, cleatPart, aluminium);
        for (float s : {-1.f, 1.f})
            join(horn, rod({{{s * .062f, 0, .004f}, Vec2(1.4f)}, {{s * .052f, 0, .03f}, Vec2(1)}, {{s * .05f, 0, .07f}, Vec2(1.1f)}}, .0135f, 12, alloy, cleatPart, aluminium));
        join(horn, rod({{{-.152f, 0, .086f}, Vec2(.42f)}, {{-.12f, 0, .084f}, Vec2(.8f)}, {{-.05f, 0, .074f}, Vec2(1.1f)}, {{.05f, 0, .074f}, Vec2(1.1f)},
                        {{.12f, 0, .084f}, Vec2(.8f)}, {{.152f, 0, .086f}, Vec2(.42f)}}, .0155f, 14, alloy, cleatPart, aluminium));
        uint32_t cleat = proto("Aluminum cleat", std::move(horn), freeboard);
        for (float x : fingers)
            for (float s : {-1.f, 1.f})
                for (float t : {.24f, .56f, .9f}) {
                    Vec3 p{x + s * (fingerHalf - .13f), mainFront + t * fingerLength, seat};
                    cleats.push_back(p);
                    place(cleat, at(p) * Mat4::rotation_z(kHalfPi));
                }
        for (float x = -.44f * length; x < .47f * length; x += 2.35f)
            if (std::abs(x) > .3f) place(cleat, at({x, backEdge + .16f, freeboard + .055f}));
        CurveSet lines = cordage("Dock lines", nylon, lineP);
        for (size_t i : {size_t(1), size_t(3), size_t(8)}) {
            Rng rng(seed.child("dock line", i));
            Vec3 c = cleats[i % cleats.size()];
            std::vector<Vec3> p;
            for (int k = 0; k <= 80; ++k) {
                float t = k / 80.f, a = kTwoPi * 2.5f * t;
                p.push_back(c + Vec3{.032f * std::sin(2 * a), .105f * std::cos(a), .05f + .025f * t + .012f * std::sin(a)});
            }
            float s = c.x > fingers[i / 6 % fingers.size()] ? -1 : 1;
            Vec3 heart = c + Vec3{s * rng.range(.34f, .44f), rng.range(-.28f, .3f), 0};
            heart.z = seat + .009f;
            float outer = rng.range(.17f, .21f);
            Vec3 lead = p.back(), land = heart + Vec3{outer, 0, 0};
            for (int k = 1; k < 10; ++k) {
                Vec3 q = lerp(lead, land, k / 10.f);
                q.z = lerpf(lead.z, land.z, smoothstep(0, .55f, k / 10.f));
                p.push_back(q);
            }
            for (int k = 0; k < 330; ++k) {
                float a = k * .16f, r = outer - .0032f * a;
                if (r < .02f) break;
                p.push_back(heart + Vec3{r * std::cos(a), r * std::sin(a), .0015f * std::sin(2.3f * a)});
            }
            rope(lines, p, .0085f, i == 3 ? -.9f : 0);
        }

        // Molded pedestals: breakers behind clear covers, two twist-lock outlets a side, hose bibs below
        Mesh box;
        box.default_material = poly;
        box.default_part = powerPart;
        join(box, block({.36f, .34f, .05f}, .01f, enamel, powerPart, black * 2), at({0, 0, .025f}));
        join(box, casting({-.15f, -.13f, .05f}, {.15f, .13f, .86f}, Vec3(.05f), .022f, poly, powerPart, white, 0));
        join(box, casting({-.17f, -.15f, .86f}, {.17f, .15f, .93f}, Vec3(.05f), .012f, enamel, powerPart, {.045f, .06f, .085f, .1f}, 0));
        join(box, lathe({{.075f, .93f}, {.075f, 1.02f}, {.07f, 1.03f}, {0, 1.035f}}, 28, lens, powerPart, {.42f, .24f, .055f, .5f}));
        join(box, lathe({{.105f, 1.03f}, {.11f, 1.036f}, {.1f, 1.055f}, {.03f, 1.08f}, {0, 1.082f}}, 28, poly, powerPart, white));
        for (float s : {-1.f, 1.f}) {
            join(box, block({.2f, .012f, .15f}, .005f, enamel, powerPart, {.05f, .055f, .06f, .07f}), at({0, s * .133f, .73f}));
            for (int k = 0; k < 4; ++k) join(box, block({.03f, .01f, .06f}, .003f, enamel, powerPart, black), at({(k - 1.5f) * .042f, s * .142f, .73f}));
            for (float x : {-.07f, .07f}) {
                join(box, lathe({{.048f, 0}, {.048f, .03f}, {.04f, .04f}, {0, .042f}}, 22, x > 0 ? enamel : ringPaint, powerPart, x > 0 ? black * 2 : Vec4{.4f, .26f, .02f, .5f}),
                     facing({x, s * .128f, .53f}, {0, s, -.35f}));
            }
            join(box, bar({s * .148f, 0, .3f}, {s * .2f, 0, .3f}, .012f, 10, alloy, powerPart, {.3f, .2f, .08f, .4f}));
            join(box, bar({s * .195f, 0, .3f}, {s * .205f, 0, .25f}, .012f, 10, alloy, powerPart, {.3f, .2f, .08f, .4f}));
            join(box, lathe({{.028f, 0}, {.03f, .006f}, {.028f, .012f}, {0, .012f}}, 12, ringPaint, powerPart, {.3f, .025f, .015f, .4f}), at({s * .175f, 0, .322f}));
        }
        uint32_t pedestal = proto("Shore power pedestal", std::move(box), freeboard);
        CurveSet tubes = cordage("Potable water hoses", hose, lineP);
        for (size_t k = 0; k < fingers.size(); ++k) {
            Vec3 p{fingers[k] - 1.35f, mainFront - .2f, freeboard + .053f};
            pedestals.push_back(p);
            place(pedestal, at(p));
            std::vector<Vec3> loop{p + Vec3{.2f, 0, .25f}, p + Vec3{.225f, .01f, .15f}};
            std::vector<float> r;
            for (int i = 0; i < 90; ++i) {
                float a = 2.2f + i * .33f, t = i / 90.f, w = .15f + .02f * std::sin(i * .7f);
                loop.push_back(p + Vec3{.42f + w * std::cos(a), -.28f + w * std::sin(a), .013f + .022f * std::floor(t * 4)});
            }
            r.assign(loop.size(), .0095f);
            tubes.add_strand(loop, r, k ? .4f : -.2f);
        }
        out.curves.push_back(std::move(lines));
        out.curves.push_back(std::move(tubes));
        lifeRing({1.6f, backEdge + .32f, freeboard + .05f});
    }

    // Orange cabinet on a post, the ring showing in its recessed face
    void lifeRing(Vec3 p) {
        Mesh m;
        m.name = "Life ring station";
        m.default_material = ringPaint;
        m.default_part = safetyPart;
        join(m, block({.09f, .09f, 1.02f}, .008f, galvanized, safetyPart, zinc * .85f), at(p + up * .5f));
        join(m, block({.24f, .22f, .012f}, .003f, galvanized, safetyPart, zinc * .85f), at(p + up * .008f));
        Vec3 c = p + Vec3{0, .1f, 1.4f};
        join(m, block({.82f, .03f, .86f}, .012f, ringPaint, safetyPart, orange), at(c - Vec3{0, .1f, 0}));
        for (float s : {-1.f, 1.f}) {
            join(m, block({.03f, .22f, .86f}, .01f, ringPaint, safetyPart, orange), at(c + Vec3{s * .4f, 0, 0}));
            join(m, block({.82f, .22f, .03f}, .01f, ringPaint, safetyPart, orange), at(c + Vec3{0, 0, s * .42f}));
        }
        join(m, block({.88f, .3f, .022f}, .008f, ringPaint, safetyPart, orange * .9f), at(c + Vec3{0, .02f, .445f}) * Mat4::rotation_x(-.12f));
        std::vector<Vec2> tube;
        for (int i = 0; i <= 18; ++i) {
            float a = kTwoPi * i / 18 - kHalfPi;
            tube.push_back({.27f + .058f * std::cos(a), .05f * std::sin(a)});
        }
        Mesh ring = lathe(tube, 60, poly, safetyPart, white);
        paint(ring, [&](Vec3 q, Vec3, Vec4 v) {
            float a = std::abs(std::remainder(std::atan2(q.y, q.x) - .785f, kHalfPi));
            return mix(orange, v, smoothstep(.17f, .15f, a));
        });
        join(m, ring, at(c + Vec3{0, -.01f, 0}) * Mat4::rotation_x(-kHalfPi));
        paint(m, [&](Vec3 q, Vec3 n, Vec4 v) {
            float fade = saturate(.25f + .5f * fbm(q * 5 + shift, 3) + .3f * n.z);
            return mix(v, v * .6f + Vec4{.12f, .07f, .04f, .16f}, .4f * fade * wear);
        });
        out.meshes.push_back(std::move(m));
    }

    void gangway() {
        // A hinged truss span: rollers on the float, pinned to a piled landing ashore.
        constexpr float clear = 1.2f, high = 2.35f;
        float x = -.5f, y0 = backEdge + .55f, y1 = backEdge - 7.6f;
        Vec3 a{x, y0, freeboard + .12f}, b{x, y1, high};
        Mesh m;
        m.name = "Gangway truss";
        m.default_material = alloy;
        m.default_part = gangPart;
        Vec3 run = normalize(b - a), rise = normalize(cross(Vec3{-1, 0, 0}, run)), across{1, 0, 0};
        if (rise.z < 0) rise = -rise;
        float total = sierra::length(b - a);
        auto spot = [&](float t, float s, float h) { return a + run * t + across * s + rise * h; };
        auto beam = [&](Vec3 p, Vec3 q, Vec2 section) {
            join(m, block({sierra::length(q - p), section.x, section.y}, .004f, alloy, gangPart, aluminium), along(p, q));
        };
        constexpr int bays = 8;
        for (float s : {-1.f, 1.f}) {
            float w = s * (.5f * clear + .04f);
            beam(spot(0, w, 0), spot(total, w, 0), {.06f, .12f});
            beam(spot(0, w, 1.05f), spot(total, w, 1.05f), {.055f, .055f});
            beam(spot(0, w, .55f), spot(total, w, .55f), {.03f, .03f});
            for (int i = 0; i <= bays; ++i) {
                float t = total * i / bays;
                beam(spot(t, w, 0), spot(t, w, 1.05f), {.045f, .045f});
                if (i == bays) continue;
                float u = total * (i + 1) / bays;
                if (i < bays / 2) beam(spot(t, w, .04f), spot(u, w, 1.02f), {.03f, .03f});
                else beam(spot(t, w, 1.02f), spot(u, w, .04f), {.03f, .03f});
            }
            join(m, lathe({{.02f, -.04f}, {.06f, -.036f}, {.065f, 0}, {.06f, .036f}, {.02f, .04f}}, 24, enamel, gangPart, black * 1.4f), facing(spot(.05f, w * .8f, -.07f), across));
        }
        for (int i = 0; i <= bays; ++i) beam(spot(total * i / bays, -.6f, -.03f), spot(total * i / bays, .6f, -.03f), {.05f, .05f});
        // Extruded tread planks with grit ribs
        constexpr float pitch = .152f;
        for (float t = .08f; t < total - .05f; t += pitch) {
            beam(spot(t, -.59f, .045f), spot(t, .59f, .045f), {.146f, .03f});
            for (float k : {-.045f, 0.f, .045f}) beam(spot(t + k, -.58f, .062f), spot(t + k, .58f, .062f), {.012f, .008f});
        }
        beam(spot(-.32f, -.55f, -.055f), spot(-.32f, .55f, -.055f), {.62f, .008f});
        paint(m, [&](Vec3 p, Vec3 n, Vec4 v) {
            if (v.x < .1f) return v;
            float oxide = fbm(p * 3 + shift, 4);
            v = v * (.82f + .35f * oxide);
            float dirt = smoothstep(.02f, .4f, fbm(p * 6 + shift, 3)) * std::max(0.f, n.z);
            return mix(v, {.12f, .115f, .1f, .16f}, .5f * dirt);
        });
        out.meshes.push_back(std::move(m));

        Mesh l;
        l.name = "Shore landing";
        l.default_material = concrete;
        l.default_part = gangPart;
        join(l, casting({x - 1.3f, y1 - 1.75f, high - .36f}, {x + 1.3f, y1 + .12f, high + .02f}, Vec3(.07f), .025f, concrete, gangPart, cement * .72f, 1.2f));
        for (float s : {-1.f, 1.f})
            for (float d : {-.35f, -1.4f}) {
                std::vector<Vec2> line{{.2f, -5.5f}, {.2f, -1.4f}};
                for (float z = -1.3f; z < high - .35f; z += .05f) line.push_back({.2f, z});
                join(l, lathe(line, 40, concrete, gangPart, cement * .85f), at({x + s * .9f, y1 + d, 0}));
            }
        paint(l, [&](Vec3 p, Vec3 n, Vec4 v) {
            v = v * (.92f + .5f * fbm(p * 1.4f + shift, 4));
            float streak = smoothstep(.02f, .4f, fbm(Vec3{(p.x + p.y) * 7, 5, p.z * .5f} + shift, 3)) * (1 - std::abs(n.z));
            return zonation(p, mix(v, {.07f, .064f, .05f, .1f}, .65f * streak), tide);
        });
        for (float s : {-1.f, 1.f}) {
            float px = x + s * 1.18f;
            for (float d : {.02f, -.8f, -1.6f}) join(l, bar({px, y1 + d, high}, {px, y1 + d, high + 1.07f}, .021f, 12, galvanized, gangPart, zinc));
            for (float h : {.55f, 1.07f}) join(l, bar({px, y1 + .04f, high + h}, {px, y1 - 1.62f, high + h}, .021f, 12, galvanized, gangPart, zinc));
        }
        out.meshes.push_back(std::move(l));
    }

    void growth(const Fouling& f) {
        float h = .5f * length;
        auto skirt = [&](Vec3 a, Vec3 b, Vec3 n, const char* tag) {
            int count = int(sierra::length(b - a) * 9);
            for (int i = 0; i < count; ++i) {
                Rng rng(seed.child(tag, i));
                float t = rng.uniform(), z = rng.range(-.2f, .05f), size = rng.range(.6f, 1.3f), roll = rng.uniform(), spin = rng.range(-.5f, .5f);
                if (fbm(Vec3{t * 9, n.x * 3, n.y * 3} + shift, 2) < -.12f) continue;
                Vec3 p = lerp(a, b, t) + up * z, side = normalize(cross(up, n));
                Mat4 seat = Mat4::from_basis(side, up, n, p) * Mat4::rotation_z(spin) * Mat4::scale(size);
                int pick = rng.range_int(0, 2);
                Vec3 tone = Vec3(rng.range(.6f, 1.2f));
                if (roll < .78f) place(f.weed[pick], seat, tone);
                else if (z < -.02f) place(f.mussels[pick], seat, tone);
            }
        };
        skirt({-h, backEdge + .09f, 0}, {h, backEdge + .09f, 0}, {0, -1, 0}, "weed back");
        skirt({-h, mainFront - .09f, 0}, {h, mainFront - .09f, 0}, {0, 1, 0}, "weed front");
        for (float x : fingers)
            for (float s : {-1.f, 1.f})
                skirt({x + s * (fingerHalf - .1f), mainFront + .2f, 0}, {x + s * (fingerHalf - .1f), fingerTip - .3f, 0}, {s, 0, 0}, s > 0 ? "weed finger a" : "weed finger b");
    }

    void build(bool afloat) {
        murky = afloat;
        auto f = fouling(pileRadius);
        floats();
        decking();
        framingAndRails();
        guidePiles(f);
        deckGear();
        gangway();
        growth(f);
        out.bounds = geom_ops::compute_asset_bounds(out);
        out.bounds.min.z = -.4f; // Frame on what shows above the water
        bake();
        if (!afloat) return;
        weather(2.5f, .026f, 4);
        auto depth = [&](float x, float y) { return -2.1f + .3f * fbm(Vec3{x, y, 0} * .17f + shift, 3) + .4f * smoothstep(-8, -15, y); };
        harborBed(16, {14, 6}, 260, depth);
        surface(brine("marina_water", .07f), 16, .21f);
    }
};

bool generate_asset(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out.asset_name = "floating_marina_dock_slip";
    out.category = "structure.maritime";
    Marina marina(out, seed, params, env);
    marina.build(params.get_float("water_plane", 1) > .5f);
    out.terrain_hint.enabled = false;
    out.terrain_hint.preferred_camera_dist = 25;
    out.terrain_hint.preferred_target_z = 1;
    out.estimated_mass_kg = 1025.0 * draft * (marina.length * 2.3 + marina.fingers.size() * 6.6);
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("floating_marina_dock_slip", "structure.maritime",
                    "Floating marina walkway with finger piers, guide piles, power pedestals and gangway", generate_asset)
