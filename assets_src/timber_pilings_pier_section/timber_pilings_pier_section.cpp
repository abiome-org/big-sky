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

// Elevations in metres above mean tide.
constexpr float deckTop = 2.78f, plankDepth = .1f, stringerDepth = .34f, capDepth = .32f;
constexpr float plankBase = deckTop - plankDepth, capTop = plankBase - stringerDepth, pileTop = capTop - capDepth;
constexpr float mudline = -2.15f, toe = -4.2f;
constexpr float pileRadius = .172f;
constexpr Vec4 silver{.103f, .092f, .077f, .2f}, heart{.066f, .046f, .031f, .15f};
constexpr Vec4 tar{.03f, .023f, .018f, .07f}, bleached{.092f, .077f, .061f, .16f};
constexpr Vec4 corroded{.085f, .052f, .034f, .13f}, castIron{.036f, .031f, .028f, .05f};

struct Pier : Yard {
    float length, width, tide;
    PartId pilePart, capPart, bracePart, deckPart, railPart, iron, dolphinPart, tackle;
    MaterialId plank, creosote, rusty, cast, rubber, hemp, wire;
    uint32_t bolt = 0, spike = 0;
    std::vector<float> bents, lines;

    Pier(AssetGeometry& a, Seed s, const AssetParams& params, const EnvState& e) : Yard(a, s, e) {
        length = clampf(params.get_float("length", 18), 8, 40);
        width = clampf(params.get_float("width", 6), 3, 12);
        tide = clampf(params.get_float("tide_range", 1.1f), .3f, 1.6f);
        pilePart = out.register_part("Creosoted bearing piles", "pier.piling");
        capPart = out.register_part("Pile caps and stringers", "pier.framing");
        bracePart = out.register_part("Sway bracing", "pier.bracing");
        deckPart = out.register_part("Deck planking", "pier.deck");
        railPart = out.register_part("Bull rail", "pier.curb");
        iron = out.register_part("Bolts and spikes", "hardware.fastener");
        dolphinPart = out.register_part("Mooring dolphins", "pier.dolphin");
        tackle = out.register_part("Cleats, lines and fenders", "maritime.mooring");

        plank = stock(B::LimeMortar, "silvered_fir_decking", silver, .87f);
        adjust(plank, [](PhysicalMaterial& m) {
            m.bump_scale = 70;
            m.bump_strength = .09f;
            m.weathering_tint = {.1f, .092f, .078f};
            m.density_kg_m3 = 520;
            m.combustibility = .66f;
            m.moisture_darkening = .52f;
        });
        creosote = stock(B::WeatheredTimber, "creosoted_timber", bleached, .8f);
        adjust(creosote, [](PhysicalMaterial& m) {
            m.weathering_tint = {.07f, .06f, .048f};
            m.density_kg_m3 = 790;
        });
        rusty = stock(B::LimeMortar, "corroded_galvanizing", corroded, .72f);
        cast = stock(B::DefaultNeutral, "tarred_cast_iron", castIron, .46f);
        for (auto id : {rusty, cast}) adjust(id, [](PhysicalMaterial& m) {
            m.weathering_tint = {.075f, .036f, .019f};
            m.density_kg_m3 = 7400;
        });
        rubber = stock(B::DefaultNeutral, "perished_rubber", {.011f, .011f, .012f, .016f}, .77f);
        adjust(rubber, [](PhysicalMaterial& m) { m.weathering_tint = {.021f, .021f, .02f}; });
        hemp = stock(B::DefaultNeutral, "weathered_polypropylene_line", {.21f, .185f, .125f, .38f}, .85f);
        wire = stock(B::DefaultNeutral, "greased_wire_rope", {.085f, .062f, .047f, .11f}, .55f);

        bolt = proto("Bolt and ogee washer", 1.5f);
        Mesh head = lathe({{.046f, 0}, {.044f, .009f}, {.028f, .018f}, {0, .018f}}, 14, rusty, iron, corroded);
        join(head, lathe({{.021f, .015f}, {.021f, .036f}, {.018f, .04f}, {0, .04f}}, 6, rusty, iron, corroded * .8f));
        join(head, lathe({{.01f, .038f}, {.01f, .062f}, {0, .064f}}, 8, rusty, iron, corroded));
        out.prototypes[bolt].meshes.push_back(std::move(head));
        spike = proto("Deck spike", lathe({{.0095f, -.004f}, {.009f, .003f}, {0, .004f}}, 7, rusty, iron,
                                          {.075f, .038f, .022f, .1f}));

        int spans = std::max(2, int(std::round((length - 1) / 3.4f)));
        for (int i = 0; i <= spans; ++i) bents.push_back((length - 1.1f) * (float(i) / spans - .5f));
        int count = std::max(4, int(std::round(width / .8f)));
        for (int i = 0; i < count; ++i) lines.push_back((width - .5f) * (float(i) / (count - 1) - .5f));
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

    // Round piles keep the taper, sweep and adze marks of the tree. World and local heights agree.
    Mesh pile(Seed s, float top, float radius, PartId part) const {
        Rng rng(s);
        std::vector<float> rows;
        for (float z = toe; z < top;) {
            rows.push_back(z);
            z += z < -1 ? .22f : z < 1.5f * tide ? .046f : .08f;
        }
        rows.push_back(top - .02f);
        rows.push_back(top);
        constexpr int sides = 42;
        Vec3 q = shift + rng.unit_sphere() * 23;
        float bow = rng.range(.01f, .035f), aim = rng.range(0, kTwoPi);
        struct Shake {
            float a, z, half, depth;
        };
        std::vector<Shake> shakes;
        for (int i = 0; i < 9; ++i) {
            float a = rng.range(0, kTwoPi), z = i < 3 ? top : rng.range(.6f, top), half = rng.range(.3f, 1.1f);
            float depth = rng.range(.008f, .024f) * (.5f + wear);
            shakes.push_back({a, z, half, depth});
        }
        Mesh m;
        m.default_material = creosote;
        m.default_part = part;
        for (size_t k = 0; k < rows.size(); ++k) {
            float z = rows[k], crown = z > top - .01f ? .012f : 0;
            float r0 = radius * (1.02f - .016f * (z - toe)) - crown;
            Vec3 axis = Vec3{std::cos(aim), std::sin(aim), 0} * (bow * std::sin(1.1f * z));
            for (int i = 0; i <= sides; ++i) {
                float a = i == sides ? 0 : kTwoPi * i / sides;
                Vec3 d{std::cos(a), std::sin(a), 0};
                float ridge = gradient_noise(q + Vec3{d.x * 9, d.y * 9, z * .45f});
                float coarse = fbm(q + Vec3{d.x * 1.3f, d.y * 1.3f, z * .8f}, 3);
                float gap = 0, cut = 0;
                for (const auto& c : shakes) {
                    float reach = saturate(1 - std::abs(z - c.z) / c.half);
                    float turn = std::abs(std::remainder(a - c.a - .12f * gradient_noise(q + Vec3{z * 1.7f, c.a, 0}), kTwoPi));
                    float g = (1 - smoothstep(.02f, .13f, turn)) * smoothstep(0, .3f, reach);
                    gap = std::max(gap, g);
                    cut = std::max(cut, g * c.depth);
                }
                // Marine borers and ice neck the timber through the tidal range.
                float neck = .024f * wear * std::exp(-square((z - .25f * tide) / (.55f * tide))) * (1 + 1.3f * coarse);
                float r = r0 + .0042f * ridge + .008f * coarse - cut - neck;
                m.positions.push_back(axis + d * r + up * z);
                Vec4 c = mix(tar, bleached, saturate(.42f + .32f * wear * z / 2 + .7f * coarse + .4f * ridge));
                float bleed = smoothstep(.1f, .5f, gradient_noise(q + Vec3{d.x * 4, d.y * 4, z * .7f}));
                c = mix(c, tar * .55f, .55f * bleed) * std::max(.1f, (1 + .3f * ridge) * (1 - .8f * gap));
                m.vertex_albedo.push_back(zonation(Vec3{q.x, q.y, 0} + m.positions.back(), c, tide));
                m.uvs.push_back({float(i) / sides, z});
                if (i == sides || k + 1 == rows.size()) continue;
                uint32_t v = k * (sides + 1) + i, w = v + sides + 1;
                m.indices.insert(m.indices.end(), {v, v + 1, w + 1, v, w + 1, w});
            }
        }
        // Sawn head with growth rings, radial shakes and gull droppings.
        constexpr int hoops = 9;
        uint32_t base = m.positions.size(), rim = (rows.size() - 1) * (sides + 1);
        for (int k = 0; k <= hoops; ++k)
            for (int i = 0; i <= sides; ++i) {
                Vec3 edge = m.positions[rim + i], mid = up * top;
                mid.x = std::cos(aim) * bow * std::sin(1.1f * top);
                mid.y = std::sin(aim) * bow * std::sin(1.1f * top);
                float t = float(k) / hoops, a = kTwoPi * i / sides;
                float crack = smoothstep(.83f, .97f, std::cos(3 * a + 5 * q.x + .8f * t)) * smoothstep(.05f, .4f, t);
                Vec3 p = lerp(edge, mid, 1 - t);
                p.z += .004f * std::sin(t * 31) - .02f * crack;
                m.positions.push_back(p);
                m.uvs.push_back({t, a});
                Vec4 c = mix(heart, silver, .5f + .4f * std::sin(t * 31)) * (.72f * (1 - .75f * crack));
                float lime = smoothstep(.02f, .3f, fbm(p * 9 + q, 3) + .25f);
                m.vertex_albedo.push_back(mix(c, {.47f, .46f, .41f, .5f}, .72f * lime * wear));
                if (k == hoops || i == sides) continue;
                uint32_t v = base + k * (sides + 1) + i, w = v + sides + 1;
                m.indices.insert(m.indices.end(), {v, w, w + 1, v, w + 1, v + 1});
            }
        geom_ops::compute_tangents(m);
        geom_ops::ensure_attrs(m);
        for (size_t i = 0; i < m.positions.size(); ++i)
            m.attrs[i].moisture = .75f * smoothstep(.75f * tide, 0, m.positions[i].z);
        return m;
    }

    static float square(float x) { return x * x; }

    void drive(uint32_t id, const Mat4& xf, float radius, const Fouling& f, Rng& rng, int colonies) {
        place(id, xf, Vec3(rng.range(.82f, 1.15f)));
        for (int i = 0; i < colonies; ++i) {
            float a = rng.range(0, kTwoPi), z = rng.range(-.75f, 1.05f) * tide;
            Vec3 d{std::cos(a), std::sin(a), 0};
            Vec3 p = xf.transform_point(d * (radius * .94f) + up * z);
            colonise(f, p, normalize(xf.transform_vector(d)), rng, tide, .85f);
        }
    }

    void substructure(const Fouling& f) {
        std::vector<uint32_t> bearing, caps;
        for (int i = 0; i < 5; ++i)
            bearing.push_back(proto("Bearing pile", pile(seed.child("bearing", i), pileTop + .015f, pileRadius, pilePart), 0));
        for (int i = 0; i < 3; ++i)
            caps.push_back(proto("Pile cap", timber(seed.child("cap", i), {width + .24f, .3f, capDepth}, creosote, capPart,
                                                    bleached, tar, wear, .14f, .024f), 2));
        std::vector<float> rows;
        int perBent = std::max(3, int(std::round(width / 1.8f)) + 1);
        for (int i = 0; i < perBent; ++i) rows.push_back((width - 1.05f) * (float(i) / (perBent - 1) - .5f));
        Mesh braces;
        braces.name = "Sway braces";
        braces.default_material = creosote;
        braces.default_part = bracePart;
        for (size_t b = 0; b < bents.size(); ++b) {
            for (size_t k = 0; k < rows.size(); ++k) {
                Rng rng(seed.child("driven", b * 16 + k));
                bool outer = k == 0 || k + 1 == rows.size();
                float lean = (outer ? (k ? .055f : -.055f) : 0) + rng.range(-.008f, .008f);
                float tilt = rng.range(-.009f, .009f), spin = rng.range(0, kTwoPi);
                // Rotate about the cap so battered legs spread toward the mud.
                Mat4 xf = at({bents[b], rows[k], pileTop}) * Mat4::rotation_x(lean) * Mat4::rotation_y(tilt) *
                          at({0, 0, -pileTop}) * Mat4::rotation_z(spin);
                drive(bearing[rng.range_int(0, 4)], xf, pileRadius, f, rng, 62);
                place(bolt, facing({bents[b] - .152f, rows[k], capTop - .15f}, {-1, 0, 0}));
                place(bolt, facing({bents[b] + .152f, rows[k], capTop - .15f}, {1, 0, 0}));
            }
            Rng rng(seed.child("cap place", b));
            float slip = rng.range(-.05f, .05f);
            place(caps[b % 3], at({bents[b], slip, capTop - capDepth * .5f}) * Mat4::rotation_z(b % 2 ? kHalfPi : -kHalfPi),
                  Vec3(rng.range(.85f, 1.2f)));
            // One diagonal on each face of the bent, spiked and bolted at every pile it crosses.
            for (float face : {-1.f, 1.f}) {
                float half = rows.back() + .3f, x = bents[b] + face * (pileRadius + .045f);
                Vec3 lo{x, -face * half, .62f}, hi{x, face * half, pileTop - .16f};
                Mesh plankMesh = timber(seed.child("sway", 2 * b + (face > 0)), {sierra::length(hi - lo), .24f, .075f}, creosote,
                                        bracePart, bleached, tar, wear, .1f, .026f);
                Vec3 run = normalize(hi - lo), n{face, 0, 0};
                Mat4 xf = Mat4::from_basis(run, cross(n, run), n, (lo + hi) * .5f);
                join(braces, plankMesh, xf);
                for (float y : rows) {
                    float t = (y - lo.y) / (hi.y - lo.y);
                    place(bolt, facing(lerp(lo, hi, t) + n * .04f, n));
                }
            }
        }
        // Longitudinal girts tie alternate bays at the splash line.
        for (float y : {rows.front() - .27f, rows.back() + .27f}) {
            for (size_t b = 0; b + 1 < bents.size(); ++b) {
                float drop = (b % 2) ? -.24f : .24f;
                Vec3 a{bents[b] - .25f, y, 1.42f - drop}, c{bents[b + 1] + .25f, y, 1.42f + drop};
                join(braces, timber(seed.child("girt", b * 2 + (y > 0)), {sierra::length(c - a), .07f, .22f}, creosote, bracePart,
                                    bleached, tar, wear, .12f, .026f), along(a, c));
                for (size_t e : {b, b + 1}) {
                    float t = (bents[e] - a.x) / (c.x - a.x);
                    place(bolt, facing(lerp(a, c, t) + Vec3{0, std::copysign(.037f, y), 0}, {0, y, 0}));
                }
            }
        }
        paint(braces, [&](Vec3 p, Vec3, Vec4 c) { return zonation(p, c, tide); });
        out.meshes.push_back(std::move(braces));
        for (size_t i = 0; i < 3; ++i)
            stringers.push_back(proto("Stringer", timber(seed.child("stringer", i), {length * .5f + .3f, .16f, stringerDepth}, creosote,
                                                         capPart, bleached, tar, wear, .16f, .026f), 2.4f));
        for (size_t k = 0; k < lines.size(); ++k)
            for (float side : {-1.f, 1.f}) {
                Rng rng(seed.child("stringer lay", 2 * k + (side > 0)));
                float lap = side * .085f, end = rng.range(-.04f, .1f);
                place(stringers[rng.range_int(0, 2)], at({side * (length * .25f + end), lines[k] + lap, capTop + stringerDepth * .5f}),
                      Vec3(rng.range(.8f, 1.15f)));
            }
    }
    std::vector<uint32_t> stringers;

    void decking() {
        constexpr int variants = 12;
        std::vector<uint32_t> boards;
        for (int i = 0; i < variants; ++i) {
            Rng rng(seed.child("board tone", i));
            float tan = rng.range(0, .5f), gray = rng.range(.68f, 1.2f);
            Vec4 face = mix(silver, {.17f, .118f, .07f, .3f}, tan * (1.15f - wear)) * gray;
            Mesh m = timber(seed.child("board", i), {width + .06f, .25f, plankDepth}, plank, deckPart, face, heart, .4f + .6f * wear,
                            .075f, .0105f);
            paint(m, [&](Vec3 p, Vec3 n, Vec4 c) {
                // Iron bleeds along the grain from each spike row, and feet scour the middle.
                float bleed = 0;
                for (float y : lines) bleed = std::max(bleed, std::exp(-square((p.x - y) / .06f) - square((std::abs(p.y) - .07f) / .014f)));
                float foot = std::exp(-square(p.x / (.23f * width)));
                float damp = smoothstep(.12f, .45f, fbm(Vec3{p.x * .8f, p.y * 2, float(i) * 3} + shift, 3));
                float edge = smoothstep(.3f * width, .5f * width, std::abs(p.x));
                c = c * (1 + .13f * foot * std::max(0.f, n.z));
                c = mix(c, {.062f, .064f, .042f, .16f}, .6f * edge * damp);
                return mix(c, {.05f, .036f, .029f, .09f}, .75f * bleed * std::max(0.f, n.z));
            });
            boards.push_back(proto("Deck plank", std::move(m), deckTop));
        }
        float x = -.5f * length;
        for (int i = 0; x < .5f * length - .12f; ++i) {
            Rng rng(seed.child("plank lay", i));
            float scale = rng.range(.86f, 1.06f), gap = rng.range(.009f, .021f), slip = rng.range(-.03f, .03f);
            float yaw = rng.range(-.0035f, .0035f), roll = rng.range(-.012f, .012f), heave = rng.range(-.005f, .006f);
            float tone = rng.range(.62f, 1.26f);
            bool renewed = rng.chance(.07f), lost = rng.chance(.35f * env.wind_damage + .3f * env.burn_severity);
            int pick = rng.range_int(0, variants - 1);
            bool turn = rng.chance(.5f);
            float w = .25f * scale, cx = x + .5f * w;
            x += w + gap;
            if (lost) continue;
            Mat4 xf = at({cx, slip, plankBase + plankDepth * .5f + heave}) * Mat4::rotation_z((turn ? 1 : -1) * kHalfPi + yaw) *
                      Mat4::rotation_x(roll) * Mat4::scale({1, scale, 1});
            place(boards[pick], xf, renewed ? Vec3{1.5f, 1.26f, .98f} : Vec3(tone));
            for (float y : lines)
                for (float s : {-.07f, .07f}) {
                    float jog = rng.range(-.012f, .012f);
                    place(spike, at({cx + s + jog, y + jog, deckTop + heave}));
                }
        }
    }

    void bullRail() {
        std::vector<uint32_t> logs;
        float third = length / 3;
        for (int i = 0; i < 3; ++i) {
            Mesh m = timber(seed.child("rail", i), {third - .012f, .24f, .235f}, plank, railPart, silver * .92f, heart, wear, .07f, .013f);
            // Hawsers wear the inner arris and gulls whiten the top.
            paint(m, [&](Vec3 p, Vec3 n, Vec4 c) {
                float lime = smoothstep(.16f, .42f, fbm(p * Vec3{2.4f, 6, 6} + shift + Vec3(float(i) * 7), 4));
                float chafe = smoothstep(.1f, .45f, gradient_noise(Vec3{p.x * 1.1f, 3, float(i)} + shift));
                c = mix(c, heart * .75f, .5f * chafe * std::max(0.f, n.y));
                return mix(c, {.45f, .44f, .39f, .48f}, .8f * lime * wear * smoothstep(.2f, .8f, n.z));
            });
            logs.push_back(proto("Bull rail timber", std::move(m), deckTop));
        }
        uint32_t chock = proto("Scupper block", timber(seed.child("chock"), {.42f, .22f, .1f}, creosote, railPart, bleached, tar,
                                                       wear, .06f, .02f), deckTop);
        for (float side : {-1.f, 1.f}) {
            float y = side * (width * .5f - .15f);
            for (int i = 0; i < 3; ++i) {
                Rng rng(seed.child("rail lay", i * 2 + (side > 0)));
                float dy = rng.range(-.012f, .012f), yaw = rng.range(-.002f, .002f);
                place(logs[(i + (side > 0)) % 3], at({(i - 1) * third, y + dy, deckTop + .1f + .117f}) *
                          Mat4::rotation_z((side > 0 ? 0 : kPi) + yaw), Vec3(rng.range(.85f, 1.1f)));
            }
            int blocks = int(length / 1.5f);
            for (int i = 0; i <= blocks; ++i) {
                float x = (length - .5f) * (float(i) / blocks - .5f);
                place(chock, at({x, y, deckTop + .05f}));
                place(bolt, at({x, y, deckTop + .33f}));
            }
        }
    }

    std::vector<Vec3> cleats;

    void moorings() {
        Mesh horn = block({.4f, .115f, .024f}, .006f, cast, tackle, castIron);
        for (float s : {-1.f, 1.f})
            join(horn, rod({{{s * .1f, 0, .005f}, {1.5f, 1.5f}}, {{s * .085f, 0, .05f}, Vec2(1)}, {{s * .075f, 0, .115f}, {1.15f, 1.15f}}},
                           .024f, 12, cast, tackle, castIron));
        join(horn, rod({{{-.275f, 0, .15f}, Vec2(.4f)}, {{-.22f, 0, .147f}, Vec2(.78f)}, {{-.09f, 0, .125f}, Vec2(1.12f)}, {{.09f, 0, .125f}, Vec2(1.12f)},
                        {{.22f, 0, .147f}, Vec2(.78f)}, {{.275f, 0, .15f}, Vec2(.4f)}}, .027f, 14, cast, tackle, castIron));
        // Working lines keep the bearing surfaces bright while salt attacks the base.
        paint(horn, [&](Vec3 p, Vec3, Vec4 c) {
            float rust = smoothstep(-.2f, .3f, fbm(p * 21 + shift, 3) + .3f * wear - 3 * std::max(0.f, p.z - .05f));
            return mix(c, {.085f, .037f, .018f, .12f}, .7f * rust);
        });
        uint32_t cleat = proto("Cast mooring cleat", std::move(horn), deckTop + .3f);
        float seat = deckTop + .1f + .235f + .012f;
        for (float side : {1.f, -1.f})
            for (float x : {-.33f, .035f, .36f}) {
                Vec3 p{x * length, side * (width * .5f - .15f), seat};
                cleats.push_back(p);
                place(cleat, at(p));
                for (float s : {-.16f, .16f}) place(bolt, at(p + Vec3{s, 0, .004f}) * Mat4::scale(.55f));
            }

        CurveSet lineSet = cordage("Mooring lines", hemp, tackle);
        auto hitch = [&](Vec3 c) {
            std::vector<Vec3> p;
            for (int i = 0; i <= 90; ++i) {
                float t = float(i) / 90, a = kTwoPi * 2.5f * t;
                p.push_back(c + Vec3{.17f * std::cos(a), .07f * std::sin(2 * a), .075f + .032f * t + .016f * std::sin(a)});
            }
            rope(lineSet, p, .0135f, .1f);
            return p.back();
        };
        // Flemish coil flaked down beside the middle cleat.
        Vec3 c = cleats[1], coil{c.x + .95f, c.y - .85f, deckTop + .018f};
        std::vector<Vec3> p;
        for (int i = 0; i <= 420; ++i) {
            float a = i * .13f, r = .09f + .0047f * a * 1.03f;
            float wobble = .012f * std::sin(a * .37f);
            p.push_back(coil + Vec3{(r + wobble) * std::cos(a), (r + wobble) * std::sin(a), .006f * std::sin(a * 2.7f)});
        }
        Vec3 tail = p.back(), end = hitch(c);
        for (int i = 1; i <= 24; ++i) {
            float t = float(i) / 24;
            Vec3 q = lerp(tail, end, t);
            q.z = lerpf(deckTop + .018f, end.z, smoothstep(.62f, 1, t));
            q.x += .16f * std::sin(t * kPi * 2) * (1 - t);
            p.push_back(q);
        }
        rope(lineSet, p, .0135f);
        // A slack bow line hangs outboard into the water.
        for (int which : {0, 2}) {
            Vec3 a = cleats[which];
            hitch(a);
            float reach = which ? -1.7f : 2.1f;
            p.clear();
            for (int i = 0; i <= 60; ++i) {
                float t = float(i) / 60;
                float z = lerpf(a.z + .1f, -.5f, t * t);
                p.push_back({a.x + reach * t, a.y + .19f * smoothstep(0, .16f, t) + .32f * t * t, z});
            }
            rope(lineSet, p, .0135f, -.3f);
        }
        out.curves.push_back(std::move(lineSet));
    }

    void fenders(const Fouling& f) {
        std::vector<uint32_t> piles;
        for (int i = 0; i < 3; ++i)
            piles.push_back(proto("Fender pile", pile(seed.child("fender", i), 3.72f, .15f, pilePart), 0));
        // Bias-ply truck tyres, slung on chain where boats lie alongside.
        std::vector<Vec2> section{{.27f, -.095f}, {.3f, -.118f}, {.4f, -.128f}, {.465f, -.118f}, {.5f, -.1f},
                                  {.508f, -.062f}, {.492f, -.06f}, {.492f, -.048f}, {.51f, -.046f}, {.512f, -.008f}, {.495f, -.006f},
                                  {.495f, .006f}, {.512f, .008f}, {.51f, .046f}, {.492f, .048f}, {.492f, .06f}, {.508f, .062f}, {.5f, .1f},
                                  {.465f, .118f}, {.4f, .128f}, {.3f, .118f}, {.27f, .095f}, {.29f, .085f}, {.4f, .1f}, {.46f, .06f},
                                  {.46f, -.06f}, {.4f, -.1f}, {.29f, -.085f}, {.27f, -.095f}};
        Mesh tyre = lathe(section, 56, rubber, tackle, {.011f, .011f, .012f, .016f});
        paint(tyre, [&](Vec3 p, Vec3, Vec4 c) {
            float scuff = smoothstep(.05f, .5f, fbm(p * 6 + shift, 3));
            return mix(c, {.02f, .019f, .017f, .026f}, .5f * scuff);
        });
        // Shoulder lugs
        for (int i = 0; i < 34; ++i)
            for (float s : {-1.f, 1.f})
                join(tyre, block({.032f, .052f, .052f}, .005f, rubber, tackle, {.015f, .015f, .016f, .021f}),
                     Mat4::rotation_z(kTwoPi * (i + .25f * s) / 34) * at({.503f, 0, s * .082f}) * Mat4::rotation_x(s * .3f));
        uint32_t tyreId = proto("Truck tyre fender", std::move(tyre), 1.3f);
        std::vector<SweepKnot> loop;
        for (int i = 0; i <= 12; ++i) {
            float a = kTwoPi * i / 12;
            loop.push_back({{.014f * std::cos(a), 0, .021f * std::sin(a) + (std::sin(a) > 0 ? .009f : -.009f)}});
        }
        uint32_t link = proto("Chain link", rod(loop, .0052f, 7, rusty, tackle, corroded), 2);
        auto chain = [&](Vec3 a, Vec3 b, float sag) {
            float run = sierra::length(b - a);
            int n = std::max(2, int(run / .044f));
            for (int i = 0; i < n; ++i) {
                auto point = [&](float t) { return lerp(a, b, t) - up * (sag * 4 * t * (1 - t)); };
                float t = (i + .5f) / n;
                Mat4 xf = facing(point(t), point(t + .01f) - point(t - .01f));
                place(link, xf * Mat4::rotation_z(i % 2 * kHalfPi + .4f));
            }
        };
        for (size_t b = 0; b < bents.size(); ++b)
            for (float side : {1.f, -1.f}) {
                if (side < 0 && b % 2) continue;
                Rng rng(seed.child("fender lay", 2 * b + (side > 0)));
                float x = bents[b] + .34f, y = side * (width * .5f + .2f), spin = rng.range(0, kTwoPi);
                float lean = rng.range(-.012f, .012f), tilt = rng.range(-.014f, .014f);
                Mat4 xf = at({x, y, 2}) * Mat4::rotation_x(lean) * Mat4::rotation_y(tilt) * at({0, 0, -2}) * Mat4::rotation_z(spin);
                drive(piles[rng.range_int(0, 2)], xf, .15f, f, rng, 56);
                place(bolt, facing({x, y + side * .137f, capTop + .12f}, {0, side, 0}));
                if (side < 0 || b == 0 || b + 1 == bents.size()) continue;
                for (float dx : {1.05f, 2.2f}) {
                    float drop = rng.range(1.15f, 1.5f), jog = rng.range(-.1f, .1f), swing = rng.range(-.1f, .1f), cant = rng.range(-.07f, .07f);
                    if (rng.chance(.25f)) continue;
                    Vec3 hub{x + dx + jog, width * .5f + .165f, drop};
                    place(tyreId, at(hub) * Mat4::rotation_y(swing) * Mat4::rotation_x(kHalfPi + cant) * Mat4::rotation_z(spin));
                    chain({hub.x - .1f, width * .5f - .02f, deckTop + .12f}, hub + Vec3{-.03f, .02f, .47f}, -.02f);
                    chain({hub.x + .1f, width * .5f - .02f, deckTop + .12f}, hub + Vec3{.03f, .02f, .47f}, -.02f);
                }
            }
    }

    void ladder() {
        Mesh m;
        m.name = "Boat ladder";
        m.default_material = creosote;
        m.default_part = railPart;
        float x = bents[bents.size() - 2] + 1.15f, y = width * .5f + .1f;
        for (float s : {-1.f, 1.f})
            join(m, timber(seed.child("ladder", s > 0), {4.3f, .095f, .05f}, creosote, railPart, bleached, tar, wear, .06f, .014f),
                 Mat4::from_basis(up, {0, 1, 0}, {-1, 0, 0}, {x + s * .235f, y, 1.32f}));
        for (int i = 0; i < 13; ++i)
            join(m, bar({x - .25f, y, -.62f + .3f * i}, {x + .25f, y, -.62f + .3f * i}, .0135f, 10, rusty, railPart, corroded));
        paint(m, [&](Vec3 p, Vec3, Vec4 c) { return zonation(p, c, tide); });
        out.meshes.push_back(std::move(m));
    }

    void dolphins(const Fouling& f) {
        std::vector<uint32_t> piles;
        for (int i = 0; i < 4; ++i)
            piles.push_back(proto("Dolphin pile", pile(seed.child("dolphin", i), 3.95f, pileRadius, dolphinPart), 0));
        CurveSet bands = cordage("Wire rope lashings", wire, dolphinPart);
        for (float end : {-1.f, 1.f}) {
            Vec3 c{end * (length * .5f + 1.15f), width * .5f - .35f, 0};
            Rng rng(seed.child("cluster", end > 0));
            float turn = rng.range(0, 1);
            constexpr float bandZ = 3.2f;
            for (int k = 0; k < 7; ++k) {
                float a = turn + k * kTwoPi / 6, spin = rng.range(0, kTwoPi), lower = k == 6 ? -.16f : rng.range(.02f, .24f);
                Vec3 d = k == 6 ? Vec3{} : Vec3{std::cos(a), std::sin(a), 0};
                Vec3 head = c + d * (2.02f * pileRadius) + up * bandZ, foot = c + d * (.82f + .16f * float(k % 2)) + up * toe;
                Vec3 z = normalize(head - foot), x = normalize(cross(Vec3{0, 1, 0}, z));
                Mat4 xf = Mat4::from_basis(x, cross(z, x), z, head) * at({0, 0, -bandZ - lower}) * Mat4::rotation_z(spin);
                drive(piles[k % 4], xf, pileRadius, f, rng, k == 6 ? 0 : 62);
            }
            for (float z : {2.62f, 3.36f}) {
                std::vector<Vec3> p;
                constexpr int turns = 7;
                for (int i = 0; i < turns * 6; ++i) {
                    float a = turn + i * kTwoPi / 6;
                    Vec3 hub = c + Vec3{std::cos(a), std::sin(a), 0} * (2.02f * pileRadius + (bandZ - z) * .062f);
                    for (int j = -2; j <= 2; ++j) {
                        float b = a + j * kPi / 12.f, climb = (i + .5f + j / 4.f) / 6 * .0295f;
                        p.push_back(hub + Vec3{std::cos(b), std::sin(b), 0} * (pileRadius * .985f) + up * (z + climb + .006f * std::sin(5 * a)));
                    }
                }
                rope(bands, p, .0125f);
                for (int i = 0; i < 6; ++i) {
                    float a = turn + i * kTwoPi / 6;
                    Vec3 d{std::cos(a), std::sin(a), 0};
                    place(bolt, facing(c + d * (3 * pileRadius + .013f + (bandZ - z) * .062f) + up * (z + .1f), d) * Mat4::scale(.7f));
                }
            }
        }
        out.curves.push_back(std::move(bands));
    }

    float floorAt(float x, float y) const {
        Vec3 p = Vec3{x, y, 0} + shift;
        // Propeller wash scours alongside, and spoil lies under the deck.
        float under = std::exp(-square(y / 4.5f)) * smoothstep(length * .5f + 7, length * .5f - 2, std::abs(x));
        return mudline + .35f * under + .3f * fbm(p * .16f, 3) + .06f * gradient_noise(p * 1.3f);
    }

    void build(bool afloat) {
        murky = afloat;
        auto f = fouling(pileRadius);
        substructure(f);
        decking();
        bullRail();
        moorings();
        fenders(f);
        ladder();
        dolphins(f);
        out.bounds = geom_ops::compute_asset_bounds(out);
        out.bounds.min.z = -.7f; // Frame on what shows above the water
        bake();
        if (!afloat) return;
        weather(2.2f, .042f, 5);
        harborBed(15, {14, 4.2f}, 340, [&](float x, float y) { return floorAt(x, y); });
        surface(brine("harbor_water"), 15, .21f);
    }
};

bool generate_asset(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out.asset_name = "timber_pilings_pier_section";
    out.category = "structure.maritime";
    Pier pier(out, seed, params, env);
    pier.build(params.get_float("water_plane", 1) > .5f);
    out.terrain_hint.enabled = false;
    out.terrain_hint.preferred_camera_dist = 26;
    out.terrain_hint.preferred_target_z = 1.7f;
    out.estimated_mass_kg = 1450.0 * pier.length * pier.width * .62;
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("timber_pilings_pier_section", "structure.maritime",
                    "Weathered creosote-timber harbor pier section with fouled pilings and mooring dolphins", generate_asset)
