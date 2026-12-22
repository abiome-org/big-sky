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

constexpr float height = 1.66f; // Overall unit height, about 1.3 cubic metres
constexpr float reach = .644f * height, tipRadius = .151f * height, rootRadius = .238f * height;
constexpr Vec4 cement{.135f, .128f, .11f, .165f}, stoneTone{.092f, .087f, .078f, .115f};

struct Breakwater : Yard {
    // Tapered capsules stand in for concrete legs and quarried blocks while units settle.
    struct Limb {
        Vec3 a, b;
        float ra, rb;
    };
    struct Unit {
        Vec3 centre;
        float bound;
        std::vector<Limb> limbs;
    };

    float length, tide;
    PartId podPart, rockPart, corePart;
    MaterialId concrete, granite, bedding;
    std::vector<Unit> settled;
    Vec3 legs[4];

    Breakwater(AssetGeometry& a, Seed s, const AssetParams& params, const EnvState& e) : Yard(a, s, e) {
        length = clampf(params.get_float("length", 16), 10, 32);
        tide = clampf(params.get_float("tide_range", 1), .3f, 1.5f);
        podPart = out.register_part("Tetrapod armour units", "breakwater.tetrapod");
        rockPart = out.register_part("Granite armour stone", "terrain.rock");
        corePart = out.register_part("Quarry-run underlayer", "breakwater.core");
        concrete = stock(B::WeatheredConcrete, "tetrapod_concrete", cement, .84f);
        adjust(concrete, [](PhysicalMaterial& m) {
            m.bump_strength = .5f;
            m.weathering_tint = {.07f, .066f, .052f};
        });
        granite = stock(B::SierraGranite, "quarried_granite", stoneTone, .78f);
        adjust(granite, [](PhysicalMaterial& m) {
            m.bump_scale = 30;
            m.weathering_tint = {.11f, .1f, .08f};
        });
        bedding = stock(B::LimeMortar, "quarry_run", {.07f, .065f, .055f, .09f}, .92f);
        legs[0] = up;
        for (int k = 0; k < 3; ++k) {
            float t = kTwoPi * k / 3, c = -1.f / 3, r = std::sqrt(8.f) / 3;
            legs[k + 1] = {r * std::cos(t), r * std::sin(t), c};
        }
    }

    // Quarried block, broken on random joint planes
    Mesh block(Seed s, float size) const {
        Rng rng(s.child("shape"));
        RockOptions o;
        o.subdivisions = size > .6f && size < 1 ? 3 : 2;
        o.fracture_planes = rng.range_int(10, 17);
        o.fracture_strength = rng.range(.46f, .62f);
        o.ridge_strength = rng.range(.04f, .12f);
        o.micro_roughness = rng.range(.008f, .02f);
        o.flatten_bottom = .1f;
        o.material = granite;
        o.part = rockPart;
        float narrow = rng.range(.7f, .95f), flat = rng.range(.6f, .85f), warm = rng.range(-.08f, .1f);
        Mesh m = dyed(geom_ops::make_displaced_rock(s, Vec3{1, narrow, flat} * size, o),
                      {stoneTone.x * (1 + warm), stoneTone.y, stoneTone.z * (1 - warm), stoneTone.w});
        crease(m);
        return m;
    }

    // Trapezoidal mound: seaward 1:1.5, lee 1:1.3, both ends turned down to the bed.
    float mound(float x, float y) const {
        float sea = 1.42f - std::max(0.f, y + .25f) / 1.5f, lee = 1.42f - std::max(0.f, -2.05f - y) / 1.3f;
        float end = std::max(0.f, std::abs(x) - .5f * length + 1.5f);
        float z = std::min(sea, lee) - .9f * end;
        return std::max(z, -2.5f) + .09f * gradient_noise(Vec3{x, y, 0} * 1.1f + shift);
    }

    static float gap(const Limb& p, const Limb& q, Vec3 lift) {
        // Closest approach of two segments
        Vec3 u = p.b - p.a, v = q.b - q.a, w = p.a + lift - q.a;
        float a = dot(u, u), b = dot(u, v), c = dot(v, v), d = dot(u, w), e = dot(v, w), det = a * c - b * b;
        float s = det > 1e-7f ? saturate((b * e - c * d) / det) : 0;
        float t = c > 1e-7f ? saturate((b * s + e) / c) : 0;
        s = a > 1e-7f ? saturate((b * t - d) / a) : 0;
        return norm(w + u * s - v * t) - lerpf(p.ra, p.rb, s) - lerpf(q.ra, q.rb, t);
    }

    static float norm(Vec3 v) { return std::sqrt(dot(v, v)); }

    // Lower a unit until it touches the underlayer or an earlier unit.
    float rest(const std::vector<Limb>& limbs, float bound, Vec2 spot, float start) const {
        std::vector<const Unit*> near;
        for (const auto& u : settled)
            if (sierra::length(Vec2{u.centre.x, u.centre.y} - spot) < u.bound + bound) near.push_back(&u);
        float z = start;
        for (int step = 0; step < 90; ++step) {
            Vec3 lift{spot.x, spot.y, z};
            float open = 1e9f;
            for (const auto& l : limbs) {
                for (float t : {0.f, .5f, 1.f}) {
                    Vec3 p = lerp(l.a, l.b, t) + lift;
                    open = std::min(open, .8f * (p.z - lerpf(l.ra, l.rb, t) - mound(p.x, p.y)));
                }
                for (const auto* u : near) {
                    if (norm(u->centre - lift) - u->bound - bound > open) continue;
                    for (const auto& o : u->limbs) open = std::min(open, gap(l, o, lift));
                }
            }
            if (open < .004f) break;
            z -= std::max(.006f, open);
        }
        return z;
    }

    static Mat4 tumble(Rng& rng) {
        float turn = rng.range(0, kTwoPi), roll = rng.range(0, kTwoPi);
        Vec3 axis = rng.unit_sphere();
        return Mat4::rotation_axis(axis, turn) * Mat4::rotation_z(roll);
    }

    // Each leg starts on the planes that bisect it from its neighbours. The legs only close when the
    // angles repeat every third of a turn. Mould halves leave a fin facing each neighbour.
    Mesh tetrapod(Seed s) const {
        constexpr int sides = 36, rings = 10;
        Mesh m;
        m.default_material = concrete;
        m.default_part = podPart;
        std::vector<Vec3> weld;
        std::vector<uint32_t> seamIds;
        auto vertex = [&](Vec3 p, bool seam) {
            if (seam) {
                for (size_t i = 0; i < weld.size(); ++i)
                    if (length_sq(weld[i] - p) < 1e-7f) return seamIds[i];
                weld.push_back(p);
                seamIds.push_back(m.positions.size());
            }
            m.positions.push_back(p);
            return uint32_t(m.positions.size() - 1);
        };
        std::vector<float> angles;
        constexpr float fin = .05f, third = kTwoPi / 3;
        for (int k = 0; k < 3; ++k) {
            angles.push_back(third * k - fin);
            angles.push_back(third * k);
            for (int i = 0; i < 10; ++i) angles.push_back(third * k + fin + (third - 2 * fin) * i / 10);
        }
        const float taper = (rootRadius - tipRadius) / reach, nose = .032f * height;
        for (int leg = 0; leg < 4; ++leg) {
            Vec3 a = legs[leg], other = legs[(leg + 1) % 4];
            Vec3 t = normalize(other - a * dot(a, other)), b = cross(a, t);
            std::vector<uint32_t> last;
            for (int k = 0; k <= rings + 4; ++k) {
                std::vector<uint32_t> row;
                for (int i = 0; i < sides; ++i) {
                    float f = angles[i];
                    Vec3 e = t * std::cos(f) + b * std::sin(f);
                    float lean = 0;
                    for (int j = 0; j < 4; ++j)
                        if (j != leg) lean = std::max(lean, dot(e, legs[j]));
                    float root = rootRadius * lean / (4.f / 3 + taper * lean), straight = reach - nose;
                    float u = std::min(1.f, float(k) / rings), z = lerpf(root, straight, std::pow(u, 1.25f));
                    float r = rootRadius - taper * z;
                    if (k > rings) {
                        float c = kHalfPi * (k - rings) / 4;
                        r -= nose * (1 - std::cos(c));
                        z += nose * std::sin(c);
                    }
                    if (i % 12 == 1 && k) r += .012f;
                    Vec3 p = a * z + e * r;
                    p += normalize(p) * (.052f * height * std::exp(-(z - root) / (.085f * height)));
                    row.push_back(vertex(p, k == 0));
                }
                for (int i = 0; i < sides && k; ++i) {
                    int n = (i + 1) % sides;
                    m.indices.insert(m.indices.end(), {last[i], last[n], row[n], last[i], row[n], row[i]});
                }
                last = row;
            }
            uint32_t hub = vertex(a * reach, false);
            for (int i = 0; i < sides; ++i) m.indices.insert(m.indices.end(), {hub, last[i], last[(i + 1) % sides]});
        }
        // Spalls gather on the noses, where neighbouring units rock against them.
        Vec3 q = shift + Rng(s).unit_sphere() * 40;
        geom_ops::compute_normals(m);
        for (size_t i = 0; i < m.positions.size(); ++i) {
            Vec3& p = m.positions[i];
            float tip = smoothstep(.75f * reach, reach, norm(p));
            float spall = smoothstep(.1f, .3f, fbm(p * 3.4f + q, 3)) * tip * wear;
            p -= m.normals[i] * (.05f * spall + .012f * fbm(p * 5 + q, 3));
            float cloud = fbm(p * 1.7f + q, 3);
            Vec4 c = shade(cement, 1 + .5f * cloud);
            m.vertex_albedo.push_back(mix(c, stoneTone * .9f, .7f * spall));
        }
        m.uvs.resize(m.positions.size());
        geom_ops::compute_normals(m);
        geom_ops::compute_tangents(m);
        geom_ops::ensure_attrs(m);
        return m;
    }

    void weather(Mesh& m, Seed s, float tone) const {
        Vec3 q = shift + Rng(s.child("stain")).unit_sphere() * 9;
        for (size_t i = 0; i < m.positions.size(); ++i) {
            Vec3 p = m.positions[i], n = m.normals[i];
            Vec4 c = shade(m.vertex_albedo[i], tone);
            // Lichen and soot settle on the tops; undersides stay pale.
            float film = smoothstep(.02f, .3f, 1.25f * fbm(p * 3.3f + q, 5) + .22f * n.z + .3f * (hash_float(uint32_t(s.value)) - .5f));
            c = mix(c, {.04f, .038f, .031f, .065f}, film * (.6f + .35f * wear));
            float run = smoothstep(.04f, .26f, fbm(p * Vec3{7, 7, .8f} + q, 3)) * (1 - std::abs(n.z));
            c = mix(c, {.036f, .033f, .025f, .06f}, .75f * run);
            float crust = smoothstep(.2f, .36f, fbm(p * 6 + q, 3)) * smoothstep(1, 2, p.z);
            c = mix(c, {.19f, .17f, .085f, .25f}, .5f * crust);
            float lime = smoothstep(.27f, .5f, fbm(p * Vec3{5, 5, 1.6f} + q, 3)) * smoothstep(1.7f, 2.4f, p.z) * smoothstep(-.1f, .7f, n.z);
            c = mix(c, {.4f, .395f, .36f, .43f}, .75f * lime);
            m.vertex_albedo[i] = zonation(p, c, tide);
            m.attrs[i].moisture = .22f * smoothstep(.95f * tide, .25f * tide, p.z + .18f * gradient_noise(p * 2 + q));
            m.attrs[i].wear = .15f * wear;
        }
    }

    void stones() {
        Mesh all;
        all.name = "Granite armour";
        all.default_material = granite;
        all.default_part = rockPart;
        auto lay = [&](const char* tag, Vec2 lo, Vec2 hi, float pitch, float small, float large) {
            auto spots = geom_ops::poisson_disk(seed.child(tag), lo, hi, pitch);
            for (size_t i = 0; i < spots.size(); ++i) {
                Seed s = seed.child(tag).child(i);
                Rng rng(s);
                float u = rng.uniform(), size = lerpf(small, large, u * u);
                if (mound(spots[i].x, spots[i].y) < -1.75f) continue;
                Mesh m = block(s, size);
                Mat4 turn = Mat4::rotation_z(rng.range(0, kTwoPi)) * Mat4::rotation_x(rng.range(-.7f, .7f));
                std::vector<Limb> body{{turn.transform_vector({-.42f * size, 0, 0}), turn.transform_vector({.42f * size, 0, 0}), .4f * size, .4f * size}};
                // Blocks roll into the lowest pocket within reach.
                float z = 9, nook = 9;
                Vec2 spot;
                for (int k = 0; k < 14; ++k) {
                    Vec2 p = spots[i] + rng.disk() * (.45f * float(k > 0));
                    float bed = rest(body, .95f * size, p, 5) - .16f * size, height = bed - .4f * mound(p.x, p.y);
                    if (height >= nook) continue;
                    nook = height;
                    z = bed;
                    spot = p;
                }
                if (z - mound(spot.x, spot.y) > .4f + .8f * size) continue;
                Mesh placed;
                join(placed, m, at({spot.x, spot.y, z}) * turn);
                float tone = rng.range(.7f, 1.2f);
                weather(placed, s, tone);
                join(all, placed);
                Vec3 c{spot.x, spot.y, z};
                for (auto& l : body) {
                    l.a += c;
                    l.b += c;
                }
                settled.push_back({c, .95f * size, body});
            }
        };
        float h = .5f * length + .7f;
        lay("toe stone", {-h, 2.4f}, {h, 4.9f}, .95f, .34f, .62f);
        lay("lee stone", {-h, -5.4f}, {h, -1.8f}, .62f, .4f, .9f);
        lay("lee capping", {-h, -4.6f}, {h, -1.6f}, 1.05f, .45f, .72f);
        lay("crest stone", {-h, -2.7f}, {h, -.7f}, .85f, .5f, .8f);
        out.meshes.push_back(std::move(all));
    }

    void armour() {
        Mesh all;
        all.name = "Tetrapods";
        all.default_material = concrete;
        all.default_part = podPart;
        float bound = reach * 1.02f;
        auto lay = [&](const char* tag, Vec2 lo, Vec2 hi, float pitch) {
            auto spots = geom_ops::poisson_disk(seed.child(tag), lo, hi, pitch);
            // Cranes work upward from the toe.
            std::sort(spots.begin(), spots.end(), [](Vec2 a, Vec2 b) { return a.y > b.y; });
            for (size_t i = 0; i < spots.size(); ++i) {
                Seed s = seed.child(tag).child(i);
                if (mound(spots[i].x, spots[i].y) < -1.5f) continue;
                Rng rng(s);
                float best = 1e9f;
                Mat4 chosen;
                std::vector<Limb> kept;
                Vec3 where;
                for (int k = 0; k < 44; ++k) {
                    Mat4 turn = tumble(rng);
                    Vec2 jog = rng.disk(), p = spots[i] + jog * .32f;
                    std::vector<Limb> limbs;
                    for (Vec3 leg : legs) {
                        Vec3 d = turn.transform_vector(leg);
                        limbs.push_back({d * (.12f * height), d * (reach - .8f * tipRadius), rootRadius * .96f, tipRadius});
                    }
                    float z = rest(limbs, bound, p, 5), score = z - .55f * mound(p.x, p.y);
                    if (score >= best) continue;
                    best = score;
                    chosen = turn;
                    kept = limbs;
                    where = {p.x, p.y, z};
                }
                if (where.z > 3.1f) continue;
                Mesh placed;
                join(placed, tetrapod(s), at(where) * chosen);
                float tone = rng.range(.5f, 1.2f);
                weather(placed, s, tone);
                join(all, placed);
                for (auto& l : kept) {
                    l.a += where;
                    l.b += where;
                }
                settled.push_back({where, bound, kept});
            }
        };
        float h = .5f * length - .1f;
        lay("first layer", {-h, -.5f}, {h, 4.2f}, 1.3f);
        lay("second layer", {-h, -.7f}, {h, 3.7f}, 1.5f);
        out.meshes.push_back(std::move(all));
    }

    void underlayer() {
        Mesh m = expanse(8.6f, .24f, 9.6f, 1.02f, [&](float x, float y, float) { return mound(x, y) - .1f + .1f * gradient_noise(Vec3{x, y, 3} * 3 + shift); });
        m = dyed(std::move(m), {.055f, .051f, .043f, .075f});
        m.name = "Quarry run";
        m.default_material = bedding;
        m.default_part = corePart;
        geom_ops::compute_tangents(m);
        geom_ops::ensure_attrs(m);
        paint(m, [&](Vec3 p, Vec3, Vec4 c) { return zonation(p, shade(c, 1 + .6f * gradient_noise(p * 5)), tide); });
        std::vector<uint32_t> kept;
        for (size_t f = 0; f < m.indices.size(); f += 3)
            if (std::min({m.positions[m.indices[f]].z, m.positions[m.indices[f + 1]].z, m.positions[m.indices[f + 2]].z}) > -1.6f)
                kept.insert(kept.end(), {m.indices[f], m.indices[f + 1], m.indices[f + 2]});
        m.indices = std::move(kept);
        out.meshes.push_back(std::move(m));
        // Fist to head sized rubble chokes the voids.
        uint32_t first = out.prototypes.size();
        for (int i = 0; i < 6; ++i) proto("Core rubble", block(seed.child("rubble", i), 1), 1);
        for (int i = 0; i < 2600; ++i) {
            Rng rng(seed.child("rubble lay", i));
            float x = rng.range(-.5f, .5f) * (length + 2.4f), y = rng.range(-5, 4), u = rng.uniform(), size = .07f + .19f * u * u;
            float z = mound(x, y), spin = rng.range(0, kTwoPi), tip = rng.range(0, kTwoPi), tone = rng.range(.4f, .95f);
            if (z < -1.1f) continue;
            float wet = smoothstep(.3f, 1.2f, z);
            place(first + rng.range_int(0, 5), at({x, y, z}) * Mat4::rotation_z(spin) * Mat4::rotation_x(tip) * Mat4::scale(size),
                  lerp(Vec3{.25f, .27f, .16f}, Vec3(1), wet) * tone, lerpf(.4f, 1, wet));
        }
    }

    void growth() {
        auto f = fouling(200);
        const auto& pods = out.meshes[1];
        size_t faces = pods.triangle_count();
        for (int i = 0; i < 2600; ++i) {
            Rng rng(seed.child("colony", i));
            const uint32_t* t = &pods.indices[3 * size_t(rng.uniform() * faces)];
            Vec3 a = pods.positions[t[0]], b = pods.positions[t[1]], c = pods.positions[t[2]];
            float u = rng.uniform(), v = rng.uniform() * (1 - u);
            Vec3 p = a + (b - a) * u + (c - a) * v, n = normalize(cross(b - a, c - a));
            if (p.z > 1.1f * tide || p.z < -.75f * tide || std::abs(n.z) > .9f) continue;
            colonise(f, p - n * .003f, n, rng, tide, .75f);
        }
    }

    // Lace of broken foam where the surface meets an obstacle. Clearance gives metres to the nearest solid.
    template<class F> void foam(Vec2 lo, Vec2 hi, float cell, float reach, float strength, F clearance) {
        MaterialId id = stock(B::DefaultNeutral, "sea_foam", {.56f, .59f, .58f, .5f}, .92f);
        adjust(id, [](PhysicalMaterial& m) { m.weathering_tint = {.42f, .44f, .42f}; });
        Mesh m;
        m.name = "Whitewater";
        m.default_material = id;
        m.default_part = out.register_part("Whitewater foam", "water.foam");
        m.double_sided = true;
        constexpr float coarse = .12f;
        int cx = int((hi.x - lo.x) / coarse) + 2, cy = int((hi.y - lo.y) / coarse) + 2;
        std::vector<float> field(size_t(cx) * cy);
        for (int j = 0; j < cy; ++j)
            for (int i = 0; i < cx; ++i) field[j * cx + i] = clearance(Vec3{lo.x + i * coarse, lo.y + j * coarse, .03f});
        auto range = [&](float x, float y) {
            float u = clampf((x - lo.x) / coarse, 0, cx - 1.01f), v = clampf((y - lo.y) / coarse, 0, cy - 1.01f);
            int i = int(u), j = int(v);
            auto f = [&](int a, int b) { return field[(j + b) * cx + i + a]; };
            return lerpf(lerpf(f(0, 0), f(1, 0), u - i), lerpf(f(0, 1), f(1, 1), u - i), v - j);
        };
        int nx = int((hi.x - lo.x) / cell), ny = int((hi.y - lo.y) / cell);
        std::vector<uint32_t> above(nx + 1, ~0u), below(nx + 1, ~0u);
        auto density = [&](float x, float y) {
            float d = range(x, y);
            if (d > reach) return -1.f;
            Vec3 p{x, y, 0};
            Vec3 q = p + Vec3{.3f, .3f, 0} * gradient_noise(p * 1.9f + shift);
            Vec2 big = worley_noise(q * 2.6f + shift), small = worley_noise(q * 8.5f + shift);
            float web = std::max(.95f - 2.6f * (big.y - big.x), .8f - 2.4f * (small.y - small.x));
            float drift = .9f * fbm(p * .75f + shift, 3);
            float froth = .5f * gradient_noise(p * 14 + shift);
            return web + froth + drift + 1.15f * smoothstep(.16f, .0f, d) - (1.62f - strength) * smoothstep(0, reach, d + .22f * reach);
        };
        for (int j = 0; j < ny; ++j) {
            std::swap(above, below);
            std::fill(above.begin(), above.end(), ~0u);
            auto vertex = [&](std::vector<uint32_t>& row, int i, int k) {
                if (row[i] != ~0u) return row[i];
                float x = lo.x + i * cell, y = lo.y + k * cell;
                row[i] = m.positions.size();
                m.positions.push_back({x, y, swell(x, y, .18f) + .009f});
                m.uvs.push_back({x, y});
                // Thin foam lets the water colour through.
                float thick = smoothstep(.35f, 1.35f, density(x, y)), bubble = .8f + .3f * hash_float(uint32_t(i * 7919 + k * 104729));
                m.vertex_albedo.push_back(mix({.13f, .165f, .155f, .12f}, {.5f, .53f, .52f, .45f}, thick) * bubble);
                return row[i];
            };
            for (int i = 0; i < nx; ++i) {
                // Dithered cells read as thinning bubbles once a pixel covers several.
                float cover = smoothstep(.42f, .92f, density(lo.x + (i + .5f) * cell, lo.y + (j + .5f) * cell));
                if (cover <= hash_float(uint32_t(i * 15731 + j * 789221))) continue;
                auto a = vertex(below, i, j), b = vertex(below, i + 1, j), c = vertex(above, i + 1, j + 1), d = vertex(above, i, j + 1);
                m.indices.insert(m.indices.end(), {a, b, c, a, c, d});
            }
        }
        if (m.empty()) return;
        geom_ops::compute_tangents(m);
        geom_ops::ensure_attrs(m);
        out.meshes.push_back(std::move(m));
    }

    void build(bool afloat) {
        murky = afloat;
        stones();
        armour();
        underlayer();
        growth();
        out.bounds = geom_ops::compute_asset_bounds(out);
        out.bounds.min = {-.5f * length - .4f, -4.7f, -.5f}; // Frame on what shows above the water
        out.bounds.max = {.5f * length + .4f, 4.7f, out.bounds.max.z};
        bake();
        if (!afloat) return;
        Yard::weather(-1.75f, .06f, 7);
        surface(brine("coastal_water", .1f), 14, .22f);
        harborBed(14, {9, 5}, 0, [&](float x, float y) { return std::max(-2.15f, mound(x, y) - .12f); }, -.2f, -1);
        foam({-.5f * length - 3, -7}, {.5f * length + 3, 7.5f}, .025f, 1.35f, .72f, [&](Vec3 p) {
            float d = 9;
            for (const auto& u : settled) {
                if (norm(u.centre - p) - u.bound > d) continue;
                for (const auto& l : u.limbs) d = std::min(d, gap({p, p, 0, 0}, l, {}));
            }
            // Swell breaks on the seaward face and leaves the lee quiet.
            return d + .8f * smoothstep(-.5f, -2.5f, p.y);
        });
    }
};

bool generate_asset(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out.asset_name = "coastal_breakwater_tetrapods";
    out.category = "structure.maritime";
    Breakwater mole(out, seed, params, env);
    mole.build(params.get_float("water_plane", 1) > .5f);
    out.terrain_hint.enabled = false;
    out.terrain_hint.preferred_camera_dist = 25;
    out.terrain_hint.preferred_target_z = 1;
    out.estimated_mass_kg = 2350.0 * mole.length * 21;
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("coastal_breakwater_tetrapods", "structure.maritime",
                    "Rubble-mound breakwater segment armoured with settled tetrapods and quarried granite", generate_asset)
