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
};

// Heights above the design waterline; overall height is 4.5 m with the bird spikes.
constexpr float hullRadius = 1.14f, deckHeight = .56f, towerTop = 3.42f;
constexpr float footHalf = .56f, headHalf = .27f;
constexpr Vec4 zinc{.23f, .235f, .235f, .24f}, rustTone{.1f, .044f, .02f, .135f}, black{.018f, .018f, .019f, .025f};
constexpr Vec4 white{.55f, .55f, .52f, .58f}, lime{.47f, .46f, .41f, .5f};

struct Buoy : Yard {
    bool red;
    int number;
    Vec4 livery;
    Mat4 ride;
    PartId hullPart, towerPart, markPart, solarPart, radarPart, lampPart, fenderPart, iron;
    MaterialId enamel, primer, galvanized, bare, panel, lens, polymer, rubber;
    uint32_t rivet = 0, bolt = 0;

    Buoy(AssetGeometry& a, Seed s, const AssetParams& params, const EnvState& e) : Yard(a, s, e) {
        red = params.get_string("color", "red") != "green";
        // Even numbers mark red buoys and odd numbers green ones when entering from seaward.
        number = int(clampf(params.get_float("number", red ? 8 : 7), 0, 99));
        livery = red ? Vec4{.19f, .0085f, .0065f, .32f} : Vec4{.005f, .062f, .024f, .13f};
        Rng rng(seed.child("heel"));
        float heel = rng.range(.045f, .075f), toward = rng.range(-.6f, .6f), yaw = rng.range(-.12f, .12f);
        ride = at({0, 0, .02f}) * Mat4::rotation_axis({std::cos(toward), std::sin(toward), 0}, heel) * Mat4::rotation_z(yaw);
        hullPart = out.register_part("Steel float", "buoy.hull");
        towerPart = out.register_part("Lattice tower", "buoy.tower");
        markPart = out.register_part("Numbered daymarks", "buoy.daymark");
        solarPart = out.register_part("Solar panels", "buoy.solar");
        radarPart = out.register_part("Radar reflector", "buoy.radar_reflector");
        lampPart = out.register_part("LED lantern", "buoy.lantern");
        fenderPart = out.register_part("Rubbing strakes", "buoy.fender");
        iron = out.register_part("Rivets and mooring tackle", "hardware.fastener");
        enamel = stock(B::DefaultNeutral, "chalked_marine_enamel", livery, .47f, .06f);
        adjust(enamel, [&](PhysicalMaterial& m) {
            m.weathering_tint = lerp(livery.xyz(), {.17f, .14f, .12f}, .35f);
            m.ior = 1.38f; // Chalked paint has lost its resin skin
            m.density_kg_m3 = 7850;
        });
        primer = stock(B::DefaultNeutral, "daymark_film", livery, .5f);
        adjust(primer, [&](PhysicalMaterial& m) {
            m.weathering_tint = lerp(livery.xyz(), {.17f, .14f, .12f}, .3f);
            m.ior = 1.38f;
        });
        galvanized = stock(B::GalvanizedSteel, "weathered_galvanizing", zinc, .5f);
        adjust(galvanized, [](PhysicalMaterial& m) {
            m.metallic = .3f;
            m.weathering_tint = {.13f, .1f, .075f};
        });
        bare = stock(B::LimeMortar, "salt_rusted_steel", rustTone, .74f);
        panel = stock(B::DefaultNeutral, "solar_panel", {.011f, .014f, .03f, .035f}, .1f);
        lens = stock(B::DefaultNeutral, "lantern_lens", red ? Vec4{.4f, .03f, .02f, .5f} : Vec4{.02f, .25f, .1f, .3f}, .12f, .8f);
        polymer = stock(B::DefaultNeutral, "white_lantern_housing", white, .42f);
        rubber = stock(B::DefaultNeutral, "strake_rubber", black, .62f);
        adjust(rubber, [](PhysicalMaterial& m) { m.weathering_tint = {.04f, .038f, .034f}; });

        rivet = proto("Snap-head rivet", lathe({{.0125f, -.001f}, {.0118f, .004f}, {.008f, .008f}, {0, .0095f}}, 10, enamel, iron, livery * .75f), 1);
        Mesh head = lathe({{.024f, 0}, {.023f, .004f}, {0, .004f}}, 14, galvanized, iron, zinc);
        join(head, lathe({{.0145f, .003f}, {.0145f, .015f}, {.012f, .018f}, {0, .018f}}, 6, galvanized, iron, zinc * .8f));
        join(head, lathe({{.008f, .017f}, {.008f, .028f}, {0, .029f}}, 8, galvanized, iron, zinc));
        bolt = proto("Hex bolt", std::move(head), 1);
    }

    static float square(float x) { return x * x; }

    void fix(uint32_t id, const Mat4& xf, float tone = 1) { place(id, ride * xf * Mat4::scale(id == bolt ? .72f : 1), Vec3(tone * .8f)); }

    void mount(Mesh m, const char* name) {
        Mesh placed;
        placed.name = name;
        placed.default_material = m.default_material;
        placed.default_part = m.default_part;
        join(placed, m, ride);
        out.meshes.push_back(std::move(placed));
    }

    // Chalking, knocks through to primer and steel, rust runs, bird lime, then slime at the waterline.
    Vec4 seaworn(Vec3 p, Vec3 n, Vec4 c, float ledge) const {
        float chalk = saturate(.38f + .8f * fbm(p * 1.9f + shift, 4) + .25f * n.z);
        c = mix(c, c * .85f + Vec4{.03f, .02f, .017f, .03f}, chalk * (.25f + .45f * wear));
        c = shade(c, 1 + .16f * gradient_noise(p * 7 + shift));
        float around = std::atan2(p.y, p.x) * std::max(.3f, sierra::length(Vec2{p.x, p.y}));
        float wall = 1 - std::abs(n.z), fall = std::max(0.f, ledge - p.z);
        float path = fbm(Vec3{around * 11, 3, p.z * .55f} + shift, 3);
        float run = smoothstep(.1f, .36f, path) * wall * std::exp(-fall / .62f);
        float chip = fbm(p * 8.5f + shift, 4) + .22f * smoothstep(.45f, .1f, p.z) + .35f * (wear - .6f);
        c = mix(c, rustTone * (.8f + .5f * gradient_noise(p * 45)), .92f * smoothstep(.17f, .22f, chip));
        c = mix(c, {.135f, .055f, .025f, .17f}, .8f * run * (.3f + .9f * wear));
        float drop = smoothstep(.13f, .3f, fbm(Vec3{around * 15 + 9, 1, p.z * .8f} + shift, 3)) * wall * std::exp(-fall / .4f);
        float splat = smoothstep(.14f, .24f, fbm(p * 13 + shift + Vec3(5), 4) + .5f * gradient_noise(p * 2.6f + shift) - .09f) * smoothstep(.5f, .9f, n.z);
        return mix(c, lime * (.85f + .3f * gradient_noise(p * 30)), saturate(.85f * drop + .8f * splat) * (.35f + .75f * wear));
    }

    // The hull always floats on the same line, wetted a hand's breadth above it by chop.
    Vec4 boottop(Vec3 p, Vec4 c) const {
        float n = .07f * fbm(p * 3.1f + shift, 4) + .025f * gradient_noise(p * 21), z = p.z + n, grit = 1 + .45f * gradient_noise(p * 38);
        c = mix(c, c * .5f + Vec4{.014f, .015f, .008f, .03f}, .8f * smoothstep(.3f, .19f, z));
        c = mix(c, Vec4{.026f, .037f, .008f, .21f} * grit, .93f * smoothstep(.2f, .11f, z));
        c = mix(c, Vec4{.02f, .02f, .01f, .08f} * grit, .92f * smoothstep(.07f, -.03f, z));
        return murky ? veil(p.z, c, -.25f, -1.3f) : c;
    }

    void hull() {
        std::vector<Vec2> line{{0, -1.75f}, {.24f, -1.75f}, {.25f, -1.1f}, {.52f, -.86f}};
        for (float z = -.8f; z < -.45f; z += .06f) line.push_back({lerpf(.6f, hullRadius - .012f, smoothstep(-.92f, -.42f, z)), z});
        for (float z = -.42f; z < deckHeight - .05f; z += .021f) line.push_back({hullRadius, z});
        line.push_back({hullRadius, deckHeight - .03f});
        line.push_back({hullRadius - .012f, deckHeight - .008f});
        for (int i = 0; i <= 48; ++i) {
            float r = (hullRadius - .024f) * (1 - i / 48.f);
            line.push_back({r, deckHeight + .035f * (1 - square(r / hullRadius))});
        }
        Mesh m = lathe(line, 148, enamel, hullPart, livery);
        for (size_t i = 0; i < m.positions.size(); ++i) {
            // Plate panels draw in between welded frames, with a few boat strikes.
            Vec3& p = m.positions[i];
            Vec3 n = m.normals[i];
            float a = std::atan2(p.y, p.x), shell = 1 - std::abs(n.z);
            float seam = std::abs(std::remainder(a + .3f, kTwoPi / 6)) * hullRadius;
            float quilt = .006f * std::cos(12 * a) * smoothstep(-.42f, -.2f, p.z) * smoothstep(.56f, .3f, p.z);
            float dent = .035f * smoothstep(.28f, .62f, fbm(p * 1.9f + shift, 2));
            float bead = .0045f * smoothstep(.013f, .004f, seam) * float(p.z > -.45f);
            p -= n * (shell * (quilt + dent - bead));
        }
        m.normals.clear();
        geom_ops::compute_tangents(m);
        paint(m, [&](Vec3 p, Vec3 n, Vec4 c) { return boottop(p, seaworn(p, n, c, deckHeight)); });
        // Circumferential weld beads
        auto bead = [&](float r, float z, float w) {
            std::vector<Vec2> ring;
            for (int i = 0; i <= 6; ++i) ring.push_back({r + w * std::sin(kPi * i / 6), z + w * 1.6f * (i / 3.f - 1)});
            Mesh b = lathe(ring, 148, enamel, hullPart, livery * .85f);
            for (auto& p : b.positions) p += normalize(Vec3{p.x, p.y, 0}) * (.0025f * std::sin(std::atan2(p.y, p.x) * 170));
            paint(b, [&](Vec3 p, Vec3 n, Vec4 c) { return boottop(p, mix(seaworn(p, n, c, deckHeight), rustTone, .35f * wear)); });
            join(m, b);
        };
        bead(hullRadius - .002f, .13f, .006f);
        bead(hullRadius - .002f, -.41f, .007f);
        mount(std::move(m), "Steel float");
        for (int i = 0; i < 96; ++i) {
            float a = kTwoPi * i / 96;
            Vec3 d{std::cos(a), std::sin(a), 0};
            for (float z : {deckHeight - .055f, .165f, .095f}) {
                if (std::abs(z - .13f) < .05f && i % 2) continue;
                float tone = .7f + .4f * hash_float(uint32_t(i * 13 + z * 1000));
                fix(rivet, facing(d * (hullRadius - .001f) + up * z, d), tone * (z < .2f ? .45f : 1));
            }
        }

        // Rubber D strakes take the knocks from service craft.
        Mesh s;
        s.default_material = rubber;
        s.default_part = fenderPart;
        {
            constexpr float z = .37f;
            std::vector<Vec2> dee{{hullRadius - .01f, z - .055f}};
            for (int i = 0; i <= 10; ++i) dee.push_back({hullRadius + .01f + .058f * std::sin(kPi * i / 10), z - .055f + .11f * i / 10});
            dee.push_back({hullRadius - .01f, z + .055f});
            join(s, lathe(dee, 120, rubber, fenderPart, black));
            for (float e : {-.066f, .066f}) join(s, lathe({{hullRadius - .01f, z + e - .008f}, {hullRadius + .026f, z + e - .006f}, {hullRadius + .026f, z + e + .006f}, {hullRadius - .01f, z + e + .008f}}, 120, galvanized, fenderPart, zinc * .7f));
        }
        paint(s, [&](Vec3 p, Vec3 n, Vec4 c) {
            float scuff = smoothstep(.12f, .42f, fbm(p * Vec3{4, 4, 11} + shift, 3));
            c = c.x < .05f ? mix(c, {.07f, .066f, .058f, .09f}, .6f * scuff) : mix(c, rustTone, .8f * smoothstep(0, .3f, fbm(p * 9 + shift, 3)));
            return mix(c, lime, .5f * smoothstep(.2f, .4f, fbm(p * 9 + shift + Vec3(5), 3)) * std::max(0.f, n.z));
        });
        mount(std::move(s), "Rubbing strake");

        Mesh f;
        f.default_material = enamel;
        f.default_part = hullPart;
        // Battery pocket covers, lifting eyes and a vent on deck
        for (float a : {.1f, kPi + .1f}) {
            Vec3 c = Vec3{std::cos(a), std::sin(a), 0} * .79f + up * (deckHeight + .012f);
            join(f, lathe({{.2f, 0}, {.2f, .022f}, {.192f, .028f}, {.15f, .03f}, {.12f, .032f}, {.09f, .034f}, {.06f, .035f}, {.03f, .036f}, {0, .036f}}, 40, enamel, hullPart, livery), at(c));
            for (int i = 0; i < 12; ++i) {
                float t = kTwoPi * i / 12;
                fix(bolt, at(c + Vec3{.172f * std::cos(t), .172f * std::sin(t), .029f}), .8f);
            }
        }
        for (int i = 0; i < 4; ++i) {
            float a = kHalfPi * i + kHalfPi * .5f + .35f;
            Vec3 d{std::cos(a), std::sin(a), 0}, c = d * .93f + up * (deckHeight + .006f);
            std::vector<SweepKnot> loop;
            for (int k = 0; k <= 10; ++k) {
                float t = kPi * k / 10;
                loop.push_back({c + cross(up, d) * (.075f * std::cos(t)) + up * (.02f + .1f * std::sin(t))});
            }
            join(f, rod(loop, .018f, 12, galvanized, hullPart, zinc * .8f));
            join(f, block({.05f, .24f, .012f}, .003f, enamel, hullPart, livery), at(c + up * .006f) * Mat4::rotation_z(a));
        }
        join(f, rod({{{-.12f, .8f, deckHeight}}, {{-.12f, .8f, deckHeight + .16f}}, {{-.12f, .85f, deckHeight + .22f}}, {{-.12f, .91f, deckHeight + .17f}}}, .018f, 12, galvanized, hullPart, zinc * .8f));
        paint(f, [&](Vec3 p, Vec3 n, Vec4 c) { return seaworn(p, n, c, deckHeight + .1f); });
        mount(std::move(f), "Deck fittings");
    }

    static float spread(float z) { return lerpf(footHalf, headHalf, saturate((z - deckHeight) / (towerTop - deckHeight))); }

    static Vec3 corner(int k, float z) {
        float w = spread(z);
        return {(k == 0 || k == 3 ? w : -w), (k < 2 ? w : -w), z};
    }

    void tower() {
        Mesh m;
        m.default_material = enamel;
        m.default_part = towerPart;
        // Rolled angle legs, heel outward
        auto angle = [&](Vec3 a, Vec3 b, Vec3 u, Vec3 v, float w, float t) {
            Vec3 run = b - a;
            float len = sierra::length(run);
            run = normalize(run);
            for (int side = 0; side < 2; ++side) {
                Vec3 across = side ? v : u;
                across = normalize(across - run * dot(across, run));
                Vec3 n = cross(run, across);
                join(m, block({len, w, t}, t * .3f, enamel, towerPart, livery), Mat4::from_basis(run, across, n, (a + b) * .5f + across * (w * .5f)));
            }
        };
        for (int k = 0; k < 4; ++k) {
            Vec3 a = corner(k, deckHeight - .01f), b = corner(k, towerTop);
            Vec3 u{a.x > 0 ? -1.f : 1.f, 0, 0}, v{0, a.y > 0 ? -1.f : 1.f, 0};
            // Several short lengths let the finish vary along each leg.
            for (int i = 0; i < 8; ++i) angle(lerp(a, b, i / 8.f), lerp(a, b, (i + 1) / 8.f), u, v, .068f, .009f);
            Vec3 foot = a + up * .012f;
            join(m, block({.2f, .2f, .014f}, .004f, enamel, towerPart, livery), at(foot));
            for (float x : {-.07f, .07f})
                for (float y : {-.07f, .07f}) fix(bolt, at(foot + Vec3{x, y, .018f}), .8f);
        }
        const float rings[] = {1.12f, 1.98f, 3.08f, towerTop - .02f};
        for (int side = 0; side < 4; ++side) {
            int p = side, q = (side + 1) % 4;
            Vec3 in = -normalize(Vec3{corner(p, 1).x + corner(q, 1).x, corner(p, 1).y + corner(q, 1).y, 0});
            for (float z : rings) angle(corner(p, z), corner(q, z), -up, in, .052f, .007f);
            // X braces lap back to back and share a centre bolt.
            float lo = deckHeight + .06f;
            for (float hi : {1.12f, 1.98f}) {
                Vec3 a = corner(p, lo) + in * .012f, b = corner(q, hi - .03f) + in * .012f, c = corner(q, lo) + in * .024f, d = corner(p, hi - .03f) + in * .024f;
                angle(a, b, up, in, .042f, .006f);
                angle(c, d, up, in, .042f, .006f);
                fix(bolt, facing((a + b + c + d) * .25f - in * .012f + up * .02f, -in), .9f);
                for (Vec3 e : {a, b, c, d}) fix(bolt, facing(lerp(e, (a + b + c + d) * .25f, .07f) - in * .01f + up * .02f, -in), .9f);
                lo = hi + .03f;
            }
        }
        // Service ring and grating under the lantern
        std::vector<SweepKnot> hoop;
        for (int i = 0; i <= 28; ++i) {
            float a = kTwoPi * i / 28;
            hoop.push_back({{.43f * std::cos(a), .43f * std::sin(a), towerTop + .29f}});
        }
        join(m, rod(hoop, .015f, 10, enamel, towerPart, livery));
        for (int i = 0; i < 6; ++i) {
            float a = kTwoPi * (i + .5f) / 6;
            Vec3 d{std::cos(a), std::sin(a), 0};
            join(m, rod({{d * .36f + up * towerTop}, {d * .42f + up * (towerTop + .1f)}, {d * .43f + up * (towerTop + .29f)}}, .011f, 8, enamel, towerPart, livery));
        }
        join(m, lathe({{.4f, towerTop}, {.4f, towerTop + .03f}, {.385f, towerTop + .03f}, {.385f, towerTop}}, 44, enamel, towerPart, livery));
        for (int i = -7; i <= 7; ++i) {
            float x = i * .05f, w = std::sqrt(std::max(.001f, square(.385f) - x * x));
            join(m, block({.006f, 2 * w, .026f}, .001f, galvanized, towerPart, zinc * .75f), at({x, 0, towerTop + .015f}));
            if (i % 3 == 0) join(m, block({2 * w, .006f, .012f}, .001f, galvanized, towerPart, zinc * .75f), at({0, x, towerTop + .024f}));
        }
        paint(m, [&](Vec3 p, Vec3 n, Vec4 c) {
            float ledge = deckHeight;
            for (float z : rings) ledge = z > p.z ? std::min(ledge > p.z ? ledge : z, z) : ledge;
            return seaworn(p, n, c, ledge);
        });
        mount(std::move(m), "Lattice tower");
    }

    using Stroke = std::vector<Vec2>;

    // Block numerals on a unit-height cell, drawn as centre lines
    static std::vector<Stroke> numeral(int digit) {
        auto arc = [](Vec2 c, Vec2 r, float a, float b) {
            Stroke s;
            for (int i = 0; i <= 28; ++i) {
                float t = deg_to_rad(lerpf(a, b, i / 28.f));
                s.push_back({c.x + r.x * std::cos(t), c.y + r.y * std::sin(t)});
            }
            return s;
        };
        constexpr float w = .24f, t = .42f;
        switch (digit) {
        case 0: return {arc({0, 0}, {w, t}, 0, 360)};
        case 1: return {{{-.13f, .27f}, {.03f, t}, {.03f, -t}}};
        case 2: return {arc({0, .2f}, {w, .22f}, 170, -40), {{.17f, .05f}, {-w, -t}, {w, -t}}};
        case 3: return {arc({-.01f, .205f}, {.22f, .215f}, 160, -90), arc({-.01f, -.205f}, {w, .215f}, 90, -160)};
        case 4: return {{{.1f, -t}, {.1f, t}, {-.26f, -.15f}, {.27f, -.15f}}};
        case 5: return {{{.22f, t}, {-.18f, t}, {-.21f, .06f}}, arc({-.01f, -.15f}, {w, .27f}, 130, -155)};
        case 6: return {arc({0, -.16f}, {w, .26f}, 0, 360), arc({.2f, -.1f}, {.44f, .54f}, 105, 180)};
        case 7: return {{{-w, t}, {w, t}, {-.07f, -t}}};
        case 8: return {arc({0, .215f}, {.205f, .205f}, 0, 360), arc({0, -.2f}, {w, .22f}, 0, 360)};
        default: return {arc({0, .16f}, {w, .26f}, 0, 360), arc({-.2f, .1f}, {.44f, .54f}, -75, 0)};
        }
    }

    static float strokeDistance(const std::vector<Stroke>& strokes, Vec2 p) {
        float d = 9;
        for (const auto& s : strokes)
            for (size_t i = 0; i + 1 < s.size(); ++i) {
                Vec2 a = s[i], u = s[i + 1] - a;
                float t = saturate(dot(p - a, u) / std::max(1e-8f, dot(u, u)));
                d = std::min(d, sierra::length(p - a - u * t));
            }
        return d;
    }

    void daymarks() {
        constexpr float lo = 2.03f, hi = 3.04f;
        std::vector<std::vector<Stroke>> digits;
        if (number > 9) digits.push_back(numeral(number / 10));
        digits.push_back(numeral(number % 10));
        for (int side = 0; side < 4; ++side) {
            Vec3 outward = Mat4::rotation_z(kHalfPi * side).transform_vector({0, 1, 0}), right = cross(up, outward);
            constexpr int nx = 74, ny = 98;
            Mesh m;
            m.default_material = primer;
            m.default_part = markPart;
            m.double_sided = true;
            Vec3 q = shift + Vec3(side * 7.f);
            for (int j = 0; j <= ny; ++j)
                for (int i = 0; i <= nx; ++i) {
                    float z = lerpf(lo, hi, float(j) / ny), half = spread(z) + .015f, u = 2.f * i / nx - 1, x = u * half;
                    float bulge = .009f * fbm(Vec3{x * 2.2f, z * 2.2f, 1} + q, 2);
                    Vec3 p = right * x + outward * (spread(z) + .013f + bulge) + up * z;
                    m.positions.push_back(p);
                    m.uvs.push_back({x, z});
                    float size = .74f, mid = 2.52f;
                    float edge = 9;
                    for (size_t d = 0; d < digits.size(); ++d) {
                        float cx = digits.size() > 1 ? (d ? .17f : -.17f) : 0, squeeze = digits.size() > 1 ? .62f : 1;
                        edge = std::min(edge, strokeDistance(digits[d], {(x - cx) / (size * squeeze), (z - mid) / size}));
                    }
                    // Stencil bridges break every stroke on the centre line and mid height.
                    float ink = smoothstep(.086f, .066f, edge) * smoothstep(.009f, .017f, std::abs(x));
                    float border = smoothstep(half - .034f, half - .024f, std::abs(x)) + smoothstep(.052f, .042f, std::min(z - lo, hi - z));
                    float peel = smoothstep(.3f, .38f, fbm(Vec3{x * 9, z * 9, 2} + q, 4) + .2f * (wear - .55f));
                    Vec4 c = seaworn(p, outward, livery, hi);
                    Vec4 sheet = mix(white * (.86f + .2f * fbm(p * 4 + q, 3)), {.24f, .2f, .16f, .28f}, .4f * smoothstep(0, .4f, fbm(Vec3{x * 14, 1, z * 1.2f} + q, 3)));
                    c = mix(c, sheet, saturate(ink) * (1 - peel));
                    c = mix(c, shade(livery, .55f), .5f * saturate(border));
                    m.vertex_albedo.push_back(c);
                    if (i == nx || j == ny) continue;
                    uint32_t v = j * (nx + 1) + i, w = v + nx + 1;
                    m.indices.insert(m.indices.end(), {v, v + 1, w + 1, v, w + 1, w});
                }
            geom_ops::compute_tangents(m);
            geom_ops::ensure_attrs(m);
            mount(std::move(m), "Daymark panel");
            for (float z : {lo + .03f, .5f * (lo + hi), hi - .03f})
                for (float s : {-1.f, 0.f, 1.f}) {
                    if (s == 0 && z > lo + .1f && z < hi - .1f) continue;
                    fix(bolt, facing(right * (s * (spread(z) - .012f)) + outward * (spread(z) + .016f) + up * z, outward), .85f);
                }
        }
    }

    void reflector() {
        // Three mutually square plates return radar pulses from any bearing.
        Mesh m;
        m.default_material = galvanized;
        m.default_part = radarPart;
        Vec3 c{0, 0, 1.53f};
        Mat4 pose = at(c) * Mat4::rotation_x(.615f) * Mat4::rotation_y(kPi / 4);
        for (int a = 0; a < 3; ++a) {
            Vec3 size(.56f);
            size[a] = .005f;
            join(m, block(size, .001f, galvanized, radarPart, zinc), pose);
            for (float s : {-1.f, 1.f}) {
                Vec3 rib(.02f), where;
                rib[(a + 1) % 3] = .57f;
                where[a] = s * .008f;
                where[(a + 2) % 3] = s * .272f;
                join(m, block(rib, .002f, galvanized, radarPart, zinc * .8f), pose * at(where));
            }
        }
        for (int k = 0; k < 4; ++k) join(m, bar(c + Vec3{corner(k, 1).x, corner(k, 1).y, 0} * .3f, corner(k, 1.53f) * Vec3{.95f, .95f, 1}, .011f, 8, galvanized, radarPart, zinc * .8f));
        paint(m, [&](Vec3 p, Vec3 n, Vec4 v) {
            v = mix(v * (1 + .3f * fbm(p * 7 + shift, 3)), rustTone, .75f * smoothstep(.15f, .4f, fbm(p * 6 + shift, 4)));
            return mix(v, lime, .6f * smoothstep(.05f, .3f, fbm(p * 8 + shift + Vec3(3), 3)) * std::max(0.f, n.z));
        });
        mount(std::move(m), "Radar reflector");
    }

    void solar() {
        for (float s : {-1.f, 1.f}) {
            Mesh m;
            m.default_material = galvanized;
            m.default_part = solarPart;
            constexpr float w = .54f, h = .42f;
            Vec3 c{s * .62f, 0, 3.22f};
            Mat4 pose = at(c) * Mat4::rotation_y(s * 1.12f);
            constexpr int nx = 84, ny = 108;
            Mesh cells;
            cells.default_material = panel;
            cells.default_part = solarPart;
            for (int j = 0; j <= ny; ++j)
                for (int i = 0; i <= nx; ++i) {
                    float x = h * (float(i) / nx - .5f), y = w * (float(j) / ny - .5f);
                    cells.positions.push_back({x, y, .0165f});
                    cells.uvs.push_back({x, y});
                    float gx = std::abs(std::remainder(x, .098f)), gy = std::abs(std::remainder(y + .049f, .098f)), bus = std::abs(std::remainder(x + .0245f, .049f));
                    Vec4 v{.009f, .013f, .031f, .036f};
                    v = shade(v, 1 + .5f * (hash_float(uint32_t(std::floor((x + 1) / .098f) * 31 + std::floor((y + 1.049f) / .098f) * 7)) - .5f));
                    v = mix(v, {.06f, .064f, .07f, .08f}, .4f * smoothstep(.0032f, .001f, bus));
                    v = mix(v, {.13f, .135f, .14f, .15f}, .7f * smoothstep(.0045f, .002f, std::min(gx, gy)));
                    float mess = smoothstep(.2f, .38f, fbm(Vec3{x * 9, y * 9, s} + shift, 4));
                    cells.vertex_albedo.push_back(mix(v, lime * .9f, .8f * mess * wear));
                    if (i == nx || j == ny) continue;
                    uint32_t a = j * (nx + 1) + i, d = a + nx + 1;
                    cells.indices.insert(cells.indices.end(), {a, a + 1, d + 1, a, d + 1, d});
                }
            geom_ops::compute_tangents(cells);
            geom_ops::ensure_attrs(cells);
            join(m, cells, pose);
            for (float e : {-1.f, 1.f}) {
                join(m, block({h + .03f, .02f, .034f}, .003f, galvanized, solarPart, zinc * 1.2f), pose * at({0, e * (.5f * w + .006f), .003f}));
                join(m, block({.02f, w, .034f}, .003f, galvanized, solarPart, zinc * 1.2f), pose * at({e * (.5f * h + .006f), 0, .003f}));
                Vec3 back = pose.transform_point({-s * .02f, e * .17f, -.014f});
                join(m, bar(back, {s * .27f, e * .17f, 3.09f}, .011f, 8, galvanized, solarPart, zinc));
                join(m, bar(pose.transform_point({-s * .19f, e * .17f, -.014f}), {s * .26f, e * .17f, towerTop - .02f}, .011f, 8, galvanized, solarPart, zinc));
            }
            join(m, block({h, w, .004f}, .001f, polymer, solarPart, white * .8f), pose * at({0, 0, -.004f}));
            mount(std::move(m), "Solar panel");
        }
    }

    void lantern() {
        Mesh m;
        m.default_material = polymer;
        m.default_part = lampPart;
        float z = towerTop + .03f;
        join(m, lathe({{.13f, z}, {.13f, z + .014f}, {.05f, z + .02f}, {.045f, z + .33f}, {.11f, z + .34f}, {.11f, z + .355f}, {.0f, z + .355f}}, 32, galvanized, lampPart, zinc));
        float b = z + .355f;
        join(m, lathe({{.118f, b}, {.122f, b + .012f}, {.122f, b + .1f}, {.112f, b + .115f}, {.09f, b + .12f}}, 40, polymer, lampPart, white));
        // Fresnel rings wrap the LED array.
        std::vector<Vec2> rings;
        for (int i = 0; i <= 11; ++i) {
            float y = b + .12f + i * .0135f, bulge = .012f * std::sin(kPi * i / 11);
            rings.push_back({.086f + bulge, y});
            if (i < 11) rings.push_back({.096f + bulge, y + .008f});
        }
        join(m, lathe(rings, 48, lens, lampPart, red ? Vec4{.42f, .028f, .018f, .5f} : Vec4{.02f, .28f, .11f, .3f}));
        float t = b + .12f + 11 * .0135f;
        join(m, lathe({{.1f, t - .002f}, {.112f, t + .006f}, {.108f, t + .026f}, {.05f, t + .05f}, {0, t + .054f}}, 40, polymer, lampPart, white));
        for (int i = 0; i < 8; ++i) {
            float a = kTwoPi * i / 8;
            Vec3 d{std::cos(a), std::sin(a), 0};
            join(m, bar(d * .075f + up * (t + .03f), d * .16f + up * (4.47f - .05f * float(i % 2)), .0028f, 6, galvanized, lampPart, zinc));
        }
        join(m, bar({0, 0, t + .05f}, {0, 0, 4.5f}, .003f, 6, galvanized, lampPart, zinc));
        for (int i = 0; i < 4; ++i) {
            float a = kHalfPi * i + .4f;
            fix(bolt, at({.105f * std::cos(a), .105f * std::sin(a), z + .014f}), .9f);
        }
        paint(m, [&](Vec3 p, Vec3 n, Vec4 v) {
            float grime = smoothstep(.05f, .4f, fbm(p * 13 + shift, 3));
            v = mix(v, v * .55f, .5f * grime);
            return mix(v, rustTone, v.x < .3f && v.x > .15f ? .5f * smoothstep(.1f, .4f, fbm(p * 17 + shift, 3)) : 0);
        });
        mount(std::move(m), "LED lantern");
    }

    void mooring() {
        std::vector<SweepKnot> loop;
        for (int i = 0; i <= 14; ++i) {
            float t = kTwoPi * i / 14;
            loop.push_back({{.046f * std::cos(t), 0, .05f * std::sin(t) + (std::sin(t) > .01f ? .035f : std::sin(t) < -.01f ? -.035f : 0)}});
        }
        uint32_t link = proto("Mooring chain link", rod(loop, .019f, 9, bare, iron, rustTone * .6f), -3);
        Vec3 a = ride.transform_point({0, 0, -1.78f}), b{1.6f, -.9f, -5.2f};
        int n = int(sierra::length(b - a) / .142f);
        for (int i = 0; i < n; ++i) {
            auto point = [&](float t) { return Vec3{lerpf(a.x, b.x, t * t), lerpf(a.y, b.y, t * t), lerpf(a.z, b.z, t)}; };
            float t = (i + .5f) / n;
            place(link, facing(point(t), point(t + .01f) - point(t - .01f)) * Mat4::rotation_z(i % 2 * kHalfPi));
        }
    }

    void growth() {
        auto f = fouling(hullRadius, .8f);
        for (int i = 0; i < 620; ++i) {
            Rng rng(seed.child("colony", i));
            float a = rng.range(0, kTwoPi), z = rng.range(-.38f, .13f), size = rng.range(.6f, 1.1f), spin = rng.range(-.5f, .5f);
            int pick = rng.range_int(0, 2);
            float roll = rng.uniform(), tone = rng.range(.5f, .95f);
            Vec3 d{std::cos(a), std::sin(a), 0};
            if (fbm(d * 2.4f + up * (z * 5) + shift, 3) < -.05f) continue;
            Mat4 seat = ride * Mat4::from_basis(cross(up, d), up, d, d * (hullRadius - .008f) + up * z) * Mat4::rotation_z(spin) * Mat4::scale(size);
            if (z > .02f || roll < .45f) place(f.barnacles[pick], seat, Vec3(tone));
            else if (roll < .6f) place(f.mussels[pick], seat, Vec3(tone));
            else place(f.weed[pick], seat, Vec3(tone));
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
            return web + froth + drift + .75f * smoothstep(.12f, .0f, d) - (1.62f - strength) * smoothstep(0, reach, d + .22f * reach);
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
                m.vertex_albedo.push_back(mix({.13f, .165f, .155f, .12f}, {.4f, .43f, .42f, .36f}, thick) * bubble);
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
        hull();
        tower();
        daymarks();
        reflector();
        solar();
        lantern();
        growth();
        out.bounds = geom_ops::compute_asset_bounds(out);
        out.bounds.min.z = -.25f; // Frame on what shows above the water
        mooring();
        bake();
        if (!afloat) return;
        weather(2.35f, .075f, 9);
        surface(brine("offshore_water", .12f), 9, .11f);
        foam({-2.6f, -2.6f}, {2.6f, 2.6f}, .009f, .8f, .5f, [&](Vec3 p) { return sierra::length(Vec2{p.x, p.y}) - hullRadius - .01f; });
    }
};

bool generate_asset(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out.asset_name = "channel_navigation_buoy";
    out.category = "structure.maritime";
    Buoy buoy(out, seed, params, env);
    buoy.build(params.get_float("water_plane", 1) > .5f);
    out.terrain_hint.enabled = false;
    out.terrain_hint.preferred_camera_dist = 8.5f;
    out.terrain_hint.preferred_target_z = 1.95f;
    out.estimated_mass_kg = 1025.0 * kPi * hullRadius * hullRadius * .72;
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("channel_navigation_buoy", "structure.maritime",
                    "Lighted steel lateral channel buoy with numbered daymarks, solar panels and LED lantern", generate_asset)
