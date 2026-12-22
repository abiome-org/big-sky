#include "sierra/geom_ops.hpp"
#include "sierra/plugin.hpp"

#include <algorithm>
#include <cmath>
#include <span>
#include <vector>

namespace {
using namespace sierra;
using B = BuiltinMaterial;
using Type = CurveSet::CurveType;

constexpr Vec3 up{0, 0, 1};
constexpr float golden = 2.39996323f;

Vec3 radial(float a) { return {std::cos(a), std::sin(a), 0}; }

Mat4 orient(Vec3 p, Vec3 axis, float roll, float scale) {
    Basis b = Basis::from_normal(axis);
    Vec3 x = b.to_world(radial(roll)) * scale;
    return Mat4::from_basis(x, cross(b.normal, x), b.normal * scale, p);
}

CurveSet strands(const char* name, MaterialId mat, PartId part, Type type = Type::FlatLinear) {
    CurveSet c;
    c.name = name;
    c.type = type;
    c.material = mat;
    c.part = part;
    return c;
}

void vertex(Mesh& m, Vec3 p, Vec2 uv, float tint) {
    m.positions.push_back(p);
    m.uvs.push_back(uv);
    SurfaceAttrs a;
    a.color_jitter = tint;
    m.attrs.push_back(a);
}

struct Plot {
    AssetGeometry& out;
    Seed seed;
    const EnvState& env;
    float mound_radius = 1, mound_height = .06f;

    Plot(AssetGeometry& out, Seed seed, const EnvState& env) : out(out), seed(seed), env(env) {}

    MaterialId dye(B base, const char* name, Vec3 color, float nir, float rough, float scale) {
        auto m = out.custom_materials.get(mat_id(base));
        m.name = name;
        m.reflectance = Spectrum12::from_rgb_and_nir(color, nir);
        m.roughness = rough;
        m.bump_scale = scale;
        // Arid lag stays free of the moss film grown on damp granite.
        if (base == B::SierraGranite)
            m.micro_detail = MicroDetailType::SoilGravel;
        m.weathering_tint = color * .55f;
        return out.custom_materials.register_material(m);
    }

    uint32_t prototype(Prototype p) {
        uint32_t id = out.add_prototype(std::move(p));
        out.instances.push_back({id, {}, {}});
        return id;
    }

    // Wind-trapped silt and litter raise a low hummock that feathers into grade.
    float swell(Vec3 p) const {
        Vec3 flat{p.x, p.y, 0};
        float d = length(flat);
        Vec3 offset = Rng(seed.child("hummock")).unit_sphere() * 23;
        float edge = mound_radius * (1 + .34f * gradient_noise(normalize(flat + Vec3{1e-5f, 0, 0}) * 1.7f + offset));
        float t = d / edge;
        if (t >= 1)
            return 0;
        float fade = 1 - t * t;
        float rise = (std::exp(-2.7f * t * t) - std::exp(-2.7f)) / (1 - std::exp(-2.7f));
        return mound_height * rise + fade * (.017f * fbm(flat * 5.3f + offset, 4) + .004f * gradient_noise(flat * 47));
    }

    Vec3 ground(Vec3 p) const {
        p.z = geom_ops::sample_terrain_height(p.x, p.y, out.terrain_hint, out.cutouts, seed.child("ground")) +
              swell(p);
        return p;
    }

    Vec3 grade() const {
        return normalize(cross(ground({9, 0, 0}) - ground({-9, 0, 0}), ground({0, 9, 0}) - ground({0, -9, 0})));
    }

    void hummock(MaterialId mat, PartId part) {
        constexpr int rings = 72, sides = 220;
        Mesh m;
        m.name = "Hummock";
        m.default_material = mat;
        m.default_part = part;
        vertex(m, ground({}), {}, 0);
        for (int j = 1; j <= rings; ++j)
            for (int i = 0; i < sides; ++i) {
                float t = float(j) / rings;
                Vec3 p = ground(radial(kTwoPi * i / sides) * (t * 1.32f * mound_radius));
                p.z -= .018f * smoothstep(.02f, 0, swell(p));
                vertex(m, p, {p.x, p.y}, .8f * fbm(p * 3.1f, 3));
                uint32_t v = 1 + (j - 1) * sides + i, w = 1 + (j - 1) * sides + (i + 1) % sides;
                if (j == 1)
                    m.indices.insert(m.indices.end(), {0, v, w});
                else
                    m.indices.insert(m.indices.end(), {v - sides, v, w, v - sides, w, w - sides});
            }
        geom_ops::compute_normals(m);
        out.meshes.push_back(std::move(m));
    }

    Mesh stone(Seed key, Vec3 radii, int level, Vec3 color, MaterialId mat, PartId part) const {
        RockOptions o;
        o.subdivisions = level;
        o.fracture_planes = 14;
        o.fracture_strength = .46f;
        o.ridge_strength = .13f;
        o.micro_roughness = .035f;
        o.material = mat;
        o.part = part;
        Mesh m = geom_ops::make_displaced_rock(key, radii, o);
        for (Vec3 p : m.positions) {
            float band = fbm(p * (3.f / max_component(radii)), 4);
            float speck = gradient_noise(p * (31.f / max_component(radii)));
            Vec3 c = color * (1 + .46f * band + .19f * speck);
            m.vertex_albedo.emplace_back(c, 1.21f * c.x);
        }
        return m;
    }

    // Size follows a power law, as in a wind-deflated lag.
    void gravel(int count, float radius, float coarse, std::span<const Vec3> colors, MaterialId mat, PartId part) {
        Vec3 normal = grade();
        for (size_t k = 0; k < colors.size() * 2; ++k) {
            Seed key = seed.child("lag", k);
            Prototype p;
            p.name = "Gravel lag";
            p.meshes.push_back(stone(key, {1, .77f, .56f}, k < colors.size() ? 2 : 1, colors[k % colors.size()], mat, part));
            auto id = prototype(std::move(p));
            for (int j = 0; j < count / int(colors.size() * 2); ++j) {
                Rng r(key.child("chip", j));
                float a = r.uniform() * kTwoPi;
                float t = std::sqrt(r.uniform());
                float fine = r.uniform();
                float size = .0035f + coarse * std::pow(fine, 6.f);
                Vec3 q = ground(radial(a) * (radius * t));
                if (r.uniform() < smoothstep(.22f, 1, t))
                    continue;
                InstanceState st;
                st.tint_scale = Vec3(r.range(.62f, 1.17f));
                Vec3 tilt = r.unit_sphere() * .24f;
                float roll = r.uniform() * kTwoPi;
                out.instances[id].add(orient(q + normal * (size * .12f), normal + tilt, roll, size), st);
            }
        }
    }

    void boulder(Seed key, Vec3 at, float size, Vec3 color, MaterialId mat, PartId part) {
        Rng r(key);
        float y = r.range(.58f, .88f);
        float z = r.range(.42f, .68f);
        Mesh m = stone(key, Vec3{1, y, z} * size, 4, color, mat, part);
        Vec3 tilt = r.unit_sphere() * .28f;
        float roll = r.uniform() * kTwoPi;
        Mesh placed;
        geom_ops::append_mesh(placed, m, orient(ground(at) - up * (.16f * size), up + tilt, roll, 1));
        placed.vertex_albedo = std::move(m.vertex_albedo);
        placed.face_materials.clear();
        placed.face_parts.clear();
        placed.default_material = mat;
        placed.default_part = part;
        out.meshes.push_back(std::move(placed));
    }

    void bunchgrass(int count, float inner, float outer, float tall, MaterialId mat, PartId part) {
        auto straw = strands("Dry bunchgrass", mat, part);
        for (int i = 0; i < count; ++i) {
            Seed key = seed.child("tussock", i);
            Rng r(key);
            float a = r.uniform() * kTwoPi;
            Vec3 base = radial(a) * r.range(inner, outer);
            float size = tall * r.range(.42f, 1.f) * (1 - .8f * env.burn_severity);
            int blades = r.range_int(24, 85);
            for (int j = 0; j < blades; ++j) {
                Rng b(key.child("culm", j));
                Vec3 d = radial(b.uniform() * kTwoPi);
                float t = b.uniform();
                float rise = size * b.range(.45f, 1.12f);
                float lean = size * t * b.range(.35f, .95f);
                Vec3 p = ground(base + d * (t * size * .19f)) - up * .01f;
                Vec3 drift = d * lean + Vec3{.12f, .05f, 0} * size;
                straw.add_strand({p, p + up * (rise * .46f) + drift * .16f, p + up * (rise * .81f) + drift * .55f,
                                  p + up * (rise * (1 - .4f * t)) + drift},
                                 {.0011f, .0010f, .0007f, .0001f}, b.range(-.9f, .5f));
            }
        }
        out.curves.push_back(std::move(straw));
    }

    void finish(float ao_radius) {
        AttrBakeOptions bake;
        bake.ao_radius = ao_radius;
        bake.compute_curvature = false;
        geom_ops::populate_surface_attrs(out, bake);
        // Prototype heights are local, so they must not pick up ground damp.
        for (auto& p : out.prototypes)
            for (auto& m : p.meshes)
                for (auto& a : m.attrs)
                    a.height_above_ground = 1;
        out.bounds = geom_ops::compute_asset_bounds(out);
    }
};

struct PricklyPear : Plot {
    static constexpr int young = 9, old = 4, variants = young + old;
    PartId pad = out.register_part("Living cladodes", "cactus.pad");
    PartId butt = out.register_part("Corky basal cladodes", "cactus.bark");
    PartId spine = out.register_part("Chalky spines", "cactus.spine");
    PartId glochid = out.register_part("Glochid tufts", "cactus.areole");
    PartId fruit = out.register_part("Crimson tunas", "cactus.fruit");
    PartId flower = out.register_part("Yellow flowers", "cactus.flower");
    PartId soil = out.register_part("Sandy soil", "ground.soil");
    PartId litter = out.register_part("Dead cladodes", "ground.litter");
    PartId lag = out.register_part("Desert rock", "ground.rock");
    PartId grass = out.register_part("Dry grama", "ground.grass");
    MaterialId skin, cork, chalk, bristle, tuna, petal, pollen, husk, rock;
    float height, spread, turgor;

    // Pads lie in the local XZ plane, stand on +Z and face +Y.
    struct Shape {
        float length, width, thick, bend, cup, egg;
        Vec3 at(float x, float z) const { // Unit coordinates to the curved mid-surface
            float t = z / length;
            return {x, bend * t * t + cup * x * x / width, z};
        }
        Vec2 rim(float a) const {
            float z = length * (.515f + .485f * std::sin(a));
            float neck = lerpf(.42f, 1, smoothstep(0, .42f, z / length));
            return {.5f * width * std::cos(a) * neck * (1 + egg * std::sin(a)), z};
        }
    };
    Shape shapes[variants];

    PricklyPear(AssetGeometry& out, Seed seed, const AssetParams& params, const EnvState& env)
        : Plot(out, seed, env) {
        Rng r(seed.child("habit"));
        float tall = r.range(1.12f, 1.32f) * (.7f + .46f * env.age);
        height = clampf(params.get_float("height", tall), .4f, 2.4f);
        float wide = r.range(1.75f, 2.05f);
        spread = clampf(params.get_float("spread", height * wide), .6f, 5);
        turgor = saturate(params.get_float("turgor", .35f + .8f * env.moisture));
        auto tissue = [&](const char* name, Vec3 color, float nir, float rough, float coat) {
            auto m = out.custom_materials.get(mat_id(B::DefaultNeutral));
            m.name = name;
            m.reflectance = Spectrum12::from_rgb_and_nir(color, nir);
            m.micro_detail = MicroDetailType::SoilGravel;
            m.bump_strength = .018f;
            m.bump_scale = 75;
            m.roughness = rough;
            m.coat_weight = coat;
            m.coat_roughness = .4f;
            m.ior = 1.42f;
            m.weathering_tint = color * .75f;
            m.moisture_darkening = .1f;
            m.density_kg_m3 = 920;
            m.specific_heat_j_kgk = 3750;
            m.combustibility = .07f;
            return out.custom_materials.register_material(m);
        };
        skin = tissue("Glaucous cladode cuticle", {.105f, .147f, .068f}, .51f, .61f, .08f);
        tuna = tissue("Crimson tuna rind", {.17f, .014f, .034f}, .47f, .42f, .24f);
        cork = dye(B::PonderosaBarkOuter, "Corky old cladode", {.168f, .131f, .092f}, .28f, .92f, 70);
        husk = dye(B::WeatheredTimber, "Desiccated cladode", {.225f, .18f, .128f}, .34f, .9f, 80);
        chalk = dye(B::DryGrass, "Chalky Engelmann spine", {.52f, .465f, .38f}, .6f, .6f, 200);
        bristle = dye(B::DryGrass, "Golden glochid", {.27f, .15f, .055f}, .42f, .7f, 200);
        petal = dye(B::LiveGrass, "Prickly pear tepal", {.7f, .49f, .055f}, .74f, .45f, 60);
        pollen = dye(B::DryGrass, "Prickly pear stamen", {.55f, .4f, .1f}, .65f, .7f, 60);
        rock = dye(B::SierraGranite, "Desert varnished rock", {.17f, .12f, .086f}, .21f, .88f, 40);
        mound_radius = .5f * spread;
        mound_height = .07f;
        auto& h = out.terrain_hint;
        h.slope_deg = 2;
        h.relief_amplitude = 0;
        h.grass_density = .16f;
        h.ground_material = mat_id(B::GravelRoad);
        h.accent_material = mat_id(B::GravelRoad);
        h.accent_radius = 2.6f;
        h.preferred_target_z = .42f * height;
        h.preferred_camera_dist = 3.f * height;
    }

    static void wrap(Mesh& m, uint32_t base, uint32_t rings, uint32_t sides) {
        for (uint32_t j = 0; j < rings; ++j)
            for (uint32_t i = 0; i < sides; ++i) {
                uint32_t a = base + j * sides + i, b = base + j * sides + (i + 1) % sides;
                m.indices.insert(m.indices.end(), {a, b, b + sides, a, b + sides, a + sides});
            }
    }

    void cladode(Seed key, int index) {
        bool aged = index >= young;
        Rng r(key);
        Shape& s = shapes[index];
        s.length = r.range(.215f, .295f) * (aged ? 1.06f : 1);
        s.width = s.length * r.range(.72f, .9f);
        s.thick = lerpf(.017f, .029f, turgor) * (aged ? 1.75f : r.range(.88f, 1.15f));
        s.bend = s.length * r.range(-.17f, .17f);
        s.cup = s.width * r.range(-.16f, .16f);
        s.egg = r.range(.05f, .24f);
        Vec3 offset = r.unit_sphere() * 19;

        // Areoles follow two crossing spirals, reading as a diagonal lattice.
        struct Areole {
            Vec3 p, n;
        };
        std::vector<Areole> areoles;
        std::vector<Vec2> grid;
        float pitch = s.length * r.range(.112f, .132f);
        auto inside = [&](float x, float z) {
            float t = (z / s.length - .515f) / .485f;
            if (std::abs(t) >= 1)
                return 2.f;
            float a = std::asin(t);
            return std::abs(x) / std::max(1e-4f, s.rim(a).x);
        };
        for (int j = 1; j < 14; ++j)
            for (int i = -7; i <= 7; ++i) {
                float jx = r.range(-.1f, .1f);
                float jz = r.range(-.1f, .1f);
                float x = pitch * (i + .5f * (j % 2) + jx), z = pitch * (.78f * j + jz);
                if (z < .97f * s.length && inside(x, z) < .87f)
                    grid.push_back({x, z});
            }
        auto half = [&](float rho) { return .5f * s.thick * std::pow(std::max(0.f, 1 - std::pow(rho, 2.6f)), .5f); };
        for (Vec2 g : grid)
            for (float face : {-1.f, 1.f}) {
                Vec3 mid = s.at(g.x, g.y);
                float t = g.y / s.length;
                float rho = std::max(inside(g.x, g.y), std::abs(t - .515f) / .485f);
                Vec3 n = normalize(Vec3{-2 * s.cup * g.x / s.width, 1, -2 * s.bend * t / s.length}) * face;
                areoles.push_back({mid + n * half(rho), n});
            }
        int marginal = 17;
        for (int i = 0; i < marginal; ++i) {
            float a = lerpf(-.55f, kPi + .55f, (i + .5f) / marginal);
            Vec2 q = s.rim(a), e = s.rim(a + .02f);
            Vec3 t = s.at(e.x, e.y) - s.at(q.x, q.y);
            areoles.push_back({s.at(q.x, q.y), normalize(cross(Vec3{0, 1, 0}, t) * -1.f)});
        }

        Mesh m;
        m.default_material = aged ? cork : skin;
        m.default_part = aged ? butt : pad;
        constexpr uint32_t sides = 88, rings = 30;
        float wrinkle = (1 - turgor) * .0022f + (aged ? .003f : 0);
        for (uint32_t j = 0; j <= rings; ++j) {
            float lat = kPi * j / rings;
            float rho = std::sin(lat), face = std::cos(lat) >= 0 ? 1.f : -1.f;
            for (uint32_t i = 0; i < sides; ++i) {
                float a = kTwoPi * i / sides;
                Vec2 q = s.rim(a);
                float x = q.x * rho, z = lerpf(.515f * s.length, q.y, rho);
                Vec3 mid = s.at(x, z);
                float t = z / s.length;
                Vec3 n = normalize(Vec3{-2 * s.cup * x / s.width, 1, -2 * s.bend * t / s.length}) * face;
                Vec3 p = mid + n * half(rho);
                float patch = fbm(p * 13 + offset, 4);
                float bump = 0, halo = 0;
                for (size_t k = 0; k < areoles.size(); ++k) {
                    if (dot(areoles[k].n, n) < .1f && rho < .97f)
                        continue;
                    float d = length(areoles[k].p - p);
                    bump += std::exp(-d * d / .000055f);
                    halo = std::max(halo, 1 - smoothstep(.002f, .0085f, d));
                }
                p += n * (.0021f * saturate(bump) * smoothstep(1, .8f, rho) + wrinkle * gradient_noise(p * 46 + offset));
                Vec3 c = lerp({.059f, .094f, .039f}, {.09f, .126f, .059f}, smoothstep(-.4f, .4f, patch));
                // Thin margins and areole rims carry a warm betalain flush.
                c = lerp(c, {.165f, .137f, .072f}, .42f * smoothstep(.86f, 1, rho));
                c = lerp(c, {.069f, .098f, .043f}, .5f * halo);
                float scar = smoothstep(.27f, .42f, patch + .22f * gradient_noise(p * 61 + offset)) * (.35f + .65f * env.weathering);
                float woody = aged ? 1 : smoothstep(.17f, .03f, t + .08f * patch);
                c = lerp(c, {.21f, .17f, .115f}, .8f * scar);
                Vec3 bark = lerp({.198f, .158f, .112f}, {.094f, .068f, .046f}, smoothstep(-.25f, .35f, patch));
                if (aged)
                    bark = lerp(bark, {.115f, .125f, .068f}, .55f * smoothstep(.02f, .34f, -patch));
                c = lerp(c, bark, woody);
                m.vertex_albedo.emplace_back(c, lerpf(lerpf(.5f, .33f, scar), .27f, woody));
                vertex(m, p, {.5f + x / s.width, t}, .3f * patch);
                m.attrs.back().ao = 1 - .35f * halo;
            }
        }
        wrap(m, 0, rings, sides);
        // Latitude runs from the front pole, so the shared winding faces in.
        for (size_t i = 0; i < m.indices.size(); i += 3)
            std::swap(m.indices[i + 1], m.indices[i + 2]);
        geom_ops::compute_normals(m);
        orient_outward(m, s);
        // The face poles repeat one point, so share a single smooth normal.
        for (uint32_t pole : {0u, rings * sides}) {
            Vec3 n;
            for (uint32_t i = 0; i < sides; ++i)
                n += m.normals[pole + i];
            std::fill_n(m.normals.begin() + pole, sides, normalize(n));
        }

        auto needles = strands("Engelmann spines", chalk, spine);
        auto tufts = strands("Glochids", bristle, glochid);
        for (size_t k = 0; k < areoles.size(); ++k) {
            Rng b(key.child("areole", k));
            Vec3 p = areoles[k].p + areoles[k].n * .0012f, n = areoles[k].n;
            Basis f = Basis::from_normal(n);
            for (int i = 0; i < 15; ++i) {
                Vec3 lean = f.to_world(radial(b.uniform() * kTwoPi)) * b.range(.1f, .85f);
                Vec3 d = normalize(n + lean) * b.range(.0028f, .0058f);
                Vec3 foot = p + lean * .0022f;
                tufts.add_strand({foot - n * .001f, foot + d}, {.00065f, .0002f}, b.range(-.9f, .7f));
            }
            // Lower areoles are often unarmed; the crown pads bristle most.
            float t = p.z / s.length;
            int count = b.range_int(1, 4);
            if (b.uniform() > .4f + .8f * t || (aged && b.uniform() < .55f))
                continue;
            for (int i = 0; i < count; ++i) {
                Vec3 lean = f.to_world(radial(b.uniform() * kTwoPi)) * b.range(.15f, .8f);
                Vec3 d = normalize(n + lean - up * b.range(0, .75f));
                float len = b.range(.017f, .043f) * (i ? .72f : 1);
                float w = b.range(.00062f, .00092f);
                needles.add_strand({p - n * .001f, p + d * (.5f * len), p + d * len - up * (.05f * len)}, {w, w * .8f, .0001f}, b.range(-.7f, .5f));
            }
        }
        Prototype proto;
        proto.name = aged ? "Corky cladode" : "Cladode";
        proto.meshes.push_back(std::move(m));
        proto.curves.push_back(std::move(needles));
        proto.curves.push_back(std::move(tufts));
        prototype(std::move(proto));
    }

    static void orient_outward(Mesh& m, const Shape& s) {
        // Compare one mid-face normal with its known side of the pad.
        Vec3 center = s.at(0, .515f * s.length);
        if (dot(m.normals[0], m.positions[0] - center) > 0)
            return;
        for (size_t i = 0; i < m.indices.size(); i += 3)
            std::swap(m.indices[i + 1], m.indices[i + 2]);
        geom_ops::compute_normals(m);
    }

    // The seed cavity leaves a flat, sunken navel on top of each tuna.
    void tunas() {
        for (int k = 0; k < 3; ++k) {
            Seed key = seed.child("tuna", k);
            Rng r(key);
            float len = r.range(.052f, .068f);
            float width = len * r.range(.56f, .68f);
            Mesh m;
            m.default_material = tuna;
            m.default_part = fruit;
            constexpr uint32_t sides = 28, rings = 18;
            auto profile = [&](float t) {
                float body = std::pow(std::sin(kPi * std::min(1.f, .1f + .78f * t)), .72f);
                return .5f * width * body;
            };
            for (uint32_t j = 0; j <= rings; ++j)
                for (uint32_t i = 0; i < sides; ++i) {
                    float a = kTwoPi * i / sides;
                    float t = std::min(1.f, float(j) / (rings - 4));
                    float inner = std::max(0.f, float(j) - (rings - 4)) / 4;
                    float w = profile(t) * (1 - inner) * (1 + .03f * std::sin(3 * a + k));
                    Vec3 p = radial(a) * w + up * (len * t - .009f * std::sin(kHalfPi * inner));
                    float patch = fbm(p * 60 + Vec3(float(k) * 7), 3);
                    vertex(m, p, {}, .5f * patch);
                    Vec3 c = lerp({.215f, .021f, .043f}, {.115f, .009f, .03f}, smoothstep(-.3f, .3f, patch));
                    c = lerp(c, {.155f, .125f, .05f}, .75f * smoothstep(.24f, 0, t));
                    c = lerp(c, {.13f, .082f, .043f}, .8f * smoothstep(.1f, .7f, inner));
                    m.vertex_albedo.emplace_back(c, .47f - .2f * inner);
                }
            wrap(m, 0, rings, sides);
            geom_ops::compute_normals(m);
            auto tufts = strands("Tuna glochids", bristle, fruit);
            for (int i = 0; i < 26; ++i) {
                Rng b(key.child("tuft", i));
                float t = b.range(.15f, .97f);
                Vec3 n = radial(golden * i);
                Vec3 p = n * profile(t) + up * (len * t);
                for (int j = 0; j < 9; ++j) {
                    Vec3 d = normalize(n * 1.3f + b.unit_sphere()) * b.range(.0022f, .0042f);
                    tufts.add_strand({p, p + d}, {.0007f, .0002f}, b.range(-.7f, .7f));
                }
            }
            Prototype p;
            p.name = "Tuna";
            p.meshes.push_back(std::move(m));
            p.curves.push_back(std::move(tufts));
            prototype(std::move(p));
        }
        Prototype p;
        p.name = "Prickly pear flower";
        Mesh corolla;
        corolla.default_material = petal;
        corolla.default_part = flower;
        corolla.double_sided = true;
        for (int i = 0; i < 18; ++i) {
            Vec3 d = radial(golden * i), side = cross(up, d);
            float ring = i < 9 ? 1 : .8f;
            uint32_t base = corolla.positions.size();
            constexpr float rows[][2] = {{0, .3f}, {.35f, .75f}, {.72f, 1}, {1, .55f}};
            for (const auto& [t, w] : rows)
                for (float x : {-.5f, 0.f, .5f})
                    vertex(corolla, d * (.036f * t * ring) + up * (.026f + .032f * std::sin(1.5f * t) / ring + .012f * x * x) + side * (.03f * w * x),
                           {.5f + x, t}, .2f - .5f * t);
            for (uint32_t j = 0; j < 3; ++j)
                for (uint32_t k = 0; k < 2; ++k) {
                    uint32_t v = base + 3 * j + k;
                    corolla.indices.insert(corolla.indices.end(), {v, v + 1, v + 4, v, v + 4, v + 3});
                }
        }
        geom_ops::compute_normals(corolla);
        auto stamens = strands("Stamens", pollen, flower);
        for (int i = 0; i < 90; ++i) {
            Rng b(seed.child("stamen", i));
            Vec3 d = normalize(radial(golden * i) * b.range(.1f, .8f) + up) * b.range(.012f, .021f);
            stamens.add_strand({up * .026f, up * .026f + d}, {.0004f, .001f}, b.range(-.5f, .5f));
        }
        p.meshes.push_back(std::move(corolla));
        p.curves.push_back(std::move(stamens));
        prototype(std::move(p));
    }

    struct Joint {
        Vec3 p, x, y, z;
        int kind, parent, order;
        float size;
        Vec3 local(Vec3 q) const {
            q = q - p;
            return Vec3{dot(q, x), dot(q, y), dot(q, z)} / size;
        }
        Vec3 world(Vec3 q) const { return p + (x * q.x + y * q.y + z * q.z) * size; }
    };
    std::vector<Joint> plant;

    bool hits(const Joint& a, const Joint& b) const {
        const Shape &s = shapes[a.kind], &t = shapes[b.kind];
        for (int i = 0; i < 24; ++i) {
            float ring = i < 14 ? 1 : i < 22 ? .6f : .15f;
            float angle = i < 14 ? kTwoPi * i / 14 : kTwoPi * i / 8;
            Vec2 q = s.rim(angle);
            float x = q.x * ring, z = lerpf(.515f * s.length, q.y, ring);
            Vec3 p = b.local(a.world(s.at(x, z)));
            float u = (p.z / t.length - .515f) / .485f;
            if (std::abs(u) > 1.05f)
                continue;
            float limit = t.rim(std::asin(clampf(u, -1, 1))).x + .008f;
            float clear = .5f * (s.thick * a.size + t.thick * b.size) / b.size + .003f;
            if (std::abs(p.x) < limit && std::abs(p.y - t.at(p.x, p.z).y) < clear)
                return true;
        }
        return false;
    }

    bool place(const Joint& j) {
        const Shape& s = shapes[j.kind];
        Vec3 top = j.world(s.at(0, s.length));
        if (top.z > height * 1.02f || length(Vec3{top.x, top.y, 0}) > .54f * spread)
            return false;
        for (int i = 0; i < 6; ++i) {
            Vec2 q = s.rim(kPi * i / 5);
            Vec3 p = j.world(s.at(q.x, q.y));
            if (p.z < ground(p).z + .012f)
                return false;
        }
        for (int i = 0; i < int(plant.size()); ++i)
            if (i != j.parent && (hits(j, plant[i]) || hits(plant[i], j)))
                return false;
        plant.push_back(j);
        return true;
    }

    static Joint frame(Vec3 p, Vec3 axis, Vec3 facing, int kind, int parent, int order, float size) {
        Vec3 z = normalize(axis);
        Vec3 y = normalize(facing - z * dot(facing, z));
        return {p, cross(y, z), y, z, kind, parent, order, size};
    }

    void colony() {
        Rng r(seed.child("colony"));
        float turn = r.uniform() * kTwoPi;
        int crowns = int(12 * spread / 2.3f + .5f);
        for (int i = 0; i < crowns; ++i)
            for (int attempt = 0; attempt < 12; ++attempt) {
                Rng b(seed.child("crown", i).child(attempt));
                float a = turn + golden * i + b.range(-.3f, .3f);
                float t = std::sqrt((i + .3f) / crowns);
                Vec3 foot = ground(radial(a) * (.36f * spread * t * b.range(.8f, 1.1f)));
                foot.z -= .055f;
                float facing = b.uniform() * kTwoPi;
                float lean = b.range(.1f, .75f) * t;
                int kind = young + b.range_int(0, old - 1);
                float size = b.range(.96f, 1.2f);
                if (place(frame(foot, up + radial(a) * lean, radial(facing), kind, -1, 0, size)))
                    break;
            }
        // Breadth-first growth lets neighbouring chains compete for light.
        for (size_t i = 0; i < plant.size() && plant.size() < 230; ++i) {
            Joint base = plant[i];
            const Shape& s = shapes[base.kind];
            Rng b(seed.child("cluster", i));
            int wanted = base.order == 0 ? b.range_int(2, 4) : base.order < 3 ? b.range_int(1, 3) : b.range_int(0, 2);
            if (base.order > 6)
                wanted = 0;
            float bias = b.range(-.3f, .3f);
            for (int k = 0; k < wanted; ++k)
                for (int attempt = 0; attempt < 9; ++attempt) {
                    Rng c(seed.child("joint", i).child(uint64_t(k * 16 + attempt)));
                    float slot = wanted > 1 ? (k + .5f) / wanted - .5f : 0;
                    float a = kHalfPi - 1.75f * slot + bias + c.range(-.32f, .32f);
                    Vec2 q = s.rim(a);
                    Vec2 e = s.rim(a + .03f);
                    Vec3 tangent = normalize(base.world(s.at(e.x, e.y)) - base.world(s.at(q.x, q.y)));
                    Vec3 outward = normalize(cross(tangent, base.y));
                    if (dot(outward, base.world(s.at(q.x, q.y)) - base.world(s.at(0, .5f * s.length))) < 0)
                        outward = -outward;
                    Vec3 splay = Vec3{base.p.x, base.p.y, 0} * (.35f / spread);
                    float tip = c.range(-.38f, .38f);
                    Vec3 axis = normalize(outward + base.y * tip + up * c.range(.12f, .5f) + splay);
                    float twist = c.normal(0, .62f);
                    Vec3 facing = base.y * std::cos(twist) + cross(axis, base.y) * std::sin(twist);
                    bool woody = base.order == 0 && c.uniform() < .3f * env.age;
                    int kind = woody ? young + c.range_int(0, old - 1) : c.range_int(0, young - 1);
                    float size = c.range(.8f, 1.12f) * (base.order > 2 ? .88f : 1);
                    Vec3 foot = base.world(s.at(q.x, q.y)) - axis * (.012f * size);
                    if (place(frame(foot, axis, facing, kind, int(i), base.order + 1, size)))
                        break;
                }
        }
    }

    void dress() {
        float ripe = smoothstep(.42f, .54f, env.season) * smoothstep(1, .86f, env.season);
        float bloom = smoothstep(.2f, .28f, env.season) * smoothstep(.48f, .38f, env.season);
        std::vector<int> kids(plant.size());
        for (const auto& j : plant)
            if (j.parent >= 0)
                ++kids[j.parent];
        for (size_t i = 0; i < plant.size(); ++i) {
            const Joint& j = plant[i];
            Rng r(seed.child("dress", i));
            InstanceState st;
            st.instance_id = uint32_t(seed.child("dress", i).value);
            float fresh = saturate(.22f * j.order + r.range(-.2f, .2f));
            float light = r.range(.86f, 1.1f);
            st.tint_scale = lerp({1.02f, .93f, .98f}, {.98f, 1.08f, .9f}, fresh) * light;
            st.nir_scale = r.range(.93f, 1.04f);
            st.scorch = env.burn_severity * smoothstep(height, .1f * height, j.p.z);
            float wilt = r.uniform();
            if (wilt < .02f + .06f * env.age * (1 - turgor))
                st.material_override = husk;
            float n = j.size;
            out.instances[j.kind].add(Mat4::from_basis(j.x * n, j.y * n, j.z * n, j.p), st);
            if (kids[i] > 1 || j.order < 2 || j.kind >= young || st.material_override)
                continue;
            const Shape& s = shapes[j.kind];
            int slots = r.range_int(3, 6);
            bool fertile = r.uniform() < .27f;
            for (int k = 0; k < slots; ++k) {
                float a = kHalfPi + (k + .5f - .5f * slots) * r.range(.31f, .4f);
                Vec2 q = s.rim(a), e = s.rim(a + .03f);
                Vec3 at = j.world(s.at(q.x, q.y));
                Vec3 t = normalize(j.world(s.at(e.x, e.y)) - at);
                Vec3 d = normalize(cross(t, j.y));
                if (dot(d, at - j.world(s.at(0, .5f * s.length))) < 0)
                    d = -d;
                d = normalize(d + j.y * r.range(-.28f, .28f));
                float show = r.uniform();
                float size = r.range(.78f, 1.1f);
                float roll = r.uniform() * kTwoPi;
                int kind = variants + r.range_int(0, 2);
                bool crowded = false;
                for (size_t o = 0; o < plant.size(); ++o)
                    crowded |= o != i && length(plant[o].p - at) < .05f;
                if (!fertile || crowded)
                    continue;
                InstanceState hue;
                hue.tint_scale = Vec3{r.range(.75f, 1.2f), 1, 1};
                if (show < .8f * ripe)
                    out.instances[kind].add(orient(at - d * .005f, d, roll, size), hue);
                else if (show < .85f * bloom) {
                    // Flowers sit on a green ovary with the same form as the fruit.
                    hue.material_override = skin;
                    out.instances[kind].add(orient(at - d * .005f, d, roll, .62f * size), hue);
                    out.instances[variants + 3].add(orient(at + d * (.011f * size), d, roll, size), {});
                }
            }
        }
    }

    void floor() {
        hummock(mat_id(B::GravelRoad), soil);
        constexpr Vec3 colors[] = {{.175f, .121f, .085f}, {.24f, .197f, .152f}, {.108f, .079f, .061f}, {.28f, .24f, .194f}};
        gravel(12500, .84f * spread, .042f, colors, rock, lag);
        boulder(seed.child("boulder", 0), Vec3{-.46f, .27f, 0} * spread, .23f, {.178f, .127f, .09f}, rock, lag);
        boulder(seed.child("boulder", 1), Vec3{-.31f, .44f, 0} * spread, .12f, {.208f, .157f, .115f}, rock, lag);
        boulder(seed.child("boulder", 2), Vec3{.48f, .24f, 0} * spread, .16f, {.15f, .107f, .078f}, rock, lag);
        boulder(seed.child("boulder", 3), Vec3{.24f, -.5f, 0} * spread, .26f, {.19f, .138f, .1f}, rock, lag);
        bunchgrass(24, .2f * spread, .62f * spread, .24f, mat_id(B::DryGrass), grass);
        // Dropped joints dry flat on the sand, or root as the next clone.
        for (int i = 0; i < 5; ++i) {
            Rng r(seed.child("fallen", i));
            float a = r.uniform() * kTwoPi;
            Vec3 at = ground(radial(a) * (spread * r.range(.4f, .55f)));
            Vec3 d = radial(r.uniform() * kTwoPi);
            int kind = r.range_int(0, variants - 1);
            float size = r.range(.68f, .95f);
            Vec3 tilt = r.unit_sphere() * .09f;
            Joint j = frame(at + up * (.012f + .4f * shapes[kind].thick), d + up * .02f, up + tilt, kind, -1, 0, size);
            InstanceState st;
            st.part_override = litter;
            st.tint_scale = Vec3{1.5f, 1.12f, 1.25f} * r.range(.68f, .95f);
            st.nir_scale = .62f;
            if (i % 3)
                st.material_override = husk;
            out.instances[kind].add(Mat4::from_basis(j.x * size, j.y * size, j.z * size, j.p), st);
        }
    }

    void build() {
        for (int i = 0; i < variants; ++i)
            cladode(seed.child("cladode", i), i);
        tunas();
        colony();
        dress();
        floor();
        double volume = 0;
        for (const auto& j : plant) {
            const Shape& s = shapes[j.kind];
            volume += .62 * s.length * s.width * s.thick * j.size * j.size * j.size;
        }
        out.estimated_mass_kg = volume * 920;
        finish(.2f);
    }
};

bool generate(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out = {};
    out.asset_name = "prickly_pear_cluster";
    out.category = "vegetation.shrub";
    PricklyPear(out, seed, params, env).build();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("prickly_pear_cluster", "vegetation.shrub",
                    "Engelmann prickly pear (Opuntia engelmannii) with spined cladodes and crimson tunas", generate)
