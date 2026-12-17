#include "sierra/geom_ops.hpp"
#include "sierra/plugin.hpp"

#include <algorithm>
#include <array>
#include <cmath>

namespace {
using namespace sierra;
using namespace sierra::geom_ops;
using B = BuiltinMaterial;

constexpr Vec3 X{1, 0, 0}, Y{0, 1, 0}, Z{0, 0, 1};
constexpr float sides[] = {-1, 1};
constexpr float seat = .51f, pitch = .146f, spacing = .4572f;
constexpr MaterialId rust = mat_id(B::RustedSteel);
using Ring = std::array<Vec3, 4>;

Vec3 radial(float a) {
    return X * std::cos(a) + Y * std::sin(a);
}

Mat4 along(Vec3 p, Vec3 direction) {
    auto f = Basis::from_normal(direction);
    return Mat4::from_basis(f.tangent, f.bitangent, f.normal, p);
}

void round_bar(Mesh& m, Vec3 a, Vec3 b, float r, MaterialId mat, PartId part, int n = 12) {
    append_mesh(m, make_cylinder(r, r, length(b - a), n, 1, mat, part), along(a, b - a));
}

void block(Mesh& m, Vec3 p, Vec3 half, MaterialId mat, PartId part, float bevel = .002f) {
    append_mesh(m, make_beveled_box(half, bevel, mat, part), Mat4::translation(p));
}

// Separate normal charts at each fold. The cap fan originates inside the
// heel of the angle so even the concave root fillet is triangulated inside.
Mesh extrusion(const std::vector<Vec2>& section, Vec2 center, float depth, MaterialId mat, PartId part) {
    Mesh m;
    m.default_material = mat;
    m.default_part = part;
    auto point = [](Vec2 p, float z) { return Vec3{p.x, p.y, z}; };
    for (size_t i = 0; i < section.size(); ++i) {
        Vec2 a = section[i], b = section[(i + 1) % section.size()];
        uint32_t k = m.positions.size();
        m.positions.insert(m.positions.end(),
                           {point(a, 0), point(b, 0), point(b, depth), point(a, depth), point(center, 0),
                            point(b, 0), point(a, 0), point(center, depth), point(a, depth), point(b, depth)});
        for (int j : {0, 1, 2, 0, 2, 3, 4, 5, 6, 7, 8, 9}) m.indices.push_back(k + j);
    }
    compute_tangents(m);
    ensure_attrs(m);
    return m;
}

// A meridian runs up the outside and back down the ribbed underside.
void turn(Mesh& m, Vec3 center, const std::vector<Vec2>& profile, MaterialId mat, PartId part, int n = 48) {
    Mesh shell;
    shell.default_part = part;
    shell.default_material = mat;
    for (size_t j = 0; j < profile.size(); ++j) {
        auto [r, z] = profile[j];
        for (int i = 0; i < n; ++i) {
            uint32_t a = shell.positions.size(), b = i + 1 == n ? a + 1 - n : a + 1;
            shell.positions.push_back(radial(kTwoPi * i / n) * r + Z * z);
            if (j + 1 < profile.size())
                shell.indices.insert(shell.indices.end(), {a, b, b + n, a, b + n, a + n});
        }
    }
    compute_tangents(shell);
    append_mesh(m, shell, Mat4::translation(center));
}

CurveSet cable(const char* name, MaterialId mat, PartId part) {
    CurveSet c;
    c.name = name;
    c.type = CurveSet::CurveType::RoundBSpline;
    c.material = mat;
    c.part = part;
    return c;
}

struct Pylon {
    AssetGeometry& out;
    Seed seed;
    EnvState env;
    PartId legs = out.register_part("Leg angles", "pylon.chord");
    PartId lattice = out.register_part("Face and plan bracing", "pylon.lattice");
    PartId arm = out.register_part("Crossarms and earth peaks", "pylon.crossarm");
    PartId joint = out.register_part("Splices and fasteners", "pylon.joint");
    PartId access = out.register_part("Climbing gear and guard", "pylon.access");
    PartId sign = out.register_part("Electrical hazard", "pylon.sign");
    PartId pier = out.register_part("Concrete and anchorage", "pylon.foundation");
    PartId bond = out.register_part("Grounding tape", "pylon.ground");
    PartId bell = out.register_part("Cap and pin string", "power.insulator");
    PartId rig = out.register_part("Suspension and vibration control", "power.hardware");
    PartId phase = out.register_part("ACSR", "power.conductor");
    PartId shield = out.register_part("Shield wires", "power.earth_wire");
    PartId marker = out.register_part("Aviation markers", "power.marker");
    PartId gravel = out.register_part("Crushed stone", "terrain.gravel");
    PartId grass = out.register_part("Bunchgrass", "vegetation.grass");
    PartId brush = out.register_part("Corridor scrub", "vegetation.shrub");
    Mesh frame, fittings;
    TubeGraph skeleton;
    float h, scale, span, base, pad;
    bool cat, spire, twin, painted, oxidized, markers;
    int count;
    MaterialId zinc, dull, aluminum, glass, copper, white, orange, snow, yellow, black;
    uint32_t nut, anchor, disc, clamp, damper, spacer = 0;
    CurveSet wires, earth, armor;

    MaterialId finish(B base, const char* name, Vec3 color, float nir, float rough, float metal = 0) {
        auto m = out.custom_materials.get(mat_id(base));
        m.name = name;
        m.reflectance = Spectrum12::from_rgb_and_nir(color, nir);
        m.roughness = rough;
        m.metallic = metal;
        m.moisture_darkening = .12f;
        m.weathering_tint = color * .52f;
        if (base == B::GalvanizedSteel) {
            m.bump_scale = 37;
            m.bump_strength = .085f;
        }
        return out.custom_materials.register_material(m);
    }

    Pylon(AssetGeometry& asset, Seed root, const AssetParams& p, EnvState state)
        : out(asset), seed(root), env(state) {
        h = clampf(p.get_float("height", 30), 16, 55);
        scale = std::sqrt(h / 30);
        span = clampf(p.get_float("span_m", 38), 0, 1000);
        auto style = p.get_string("style", "double_circuit");
        cat = style == "single_waist";
        spire = style == "eiffel_spire";
        auto coat = p.get_string("finish", "galvanized");
        painted = coat == "aviation_painted";
        oxidized = coat == "weathered_steel";
        markers = p.get_float("markers", 0) >= .5f;
        twin = p.get_float("bundled", 2) >= 1.5f;
        count = cat ? 16 : h < 26 ? 12 : h < 38 ? 14 : 16;
        base = (spire ? 5.35f : cat ? 3.7f : 3.15f) * scale;
        pad = base + 1.18f;
        frame.name = "Rolled angles and connection plates";
        fittings.name = "Foundations, access and line fittings";
        skeleton.name = "Steelwork centrelines";
        float age = env.weathering;
        zinc = finish(B::GalvanizedSteel, "Hot dip zinc", Vec3{.47f, .50f, .54f} * (1 - .36f * age),
                      .48f - .16f * age, .235f + .29f * age, .88f - .29f * age);
        dull = finish(B::GalvanizedSteel, "Passivated fittings", {.235f, .25f, .26f}, .28f, .47f, .73f);
        aluminum = finish(B::GalvanizedSteel, "Drawn aluminium", {.62f, .64f, .66f}, .69f, .29f, .91f);
        copper = finish(B::GalvanizedSteel, "Bonding copper", {.39f, .142f, .057f}, .52f, .39f, .82f);
        white = finish(B::DefaultNeutral, "White enamel", {.82f, .83f, .8f}, .78f, .29f);
        orange = finish(B::DefaultNeutral, "International orange", {.89f, .078f, .009f}, .47f, .31f);
        yellow = finish(B::DefaultNeutral, "Safety yellow", {.95f, .61f, .009f}, .6f, .32f);
        black = finish(B::DefaultNeutral, "Black enamel", {.013f, .014f, .012f}, .025f, .41f);
        snow = finish(B::DefaultNeutral, "Rime", {.81f, .85f, .91f}, .76f, .82f);
        auto g = out.custom_materials.get(mat_id(B::ArchitecturalGlass));
        g.name = "Toughened suspension glass";
        g.transmittance = Spectrum12::from_rgb_and_nir({.49f, .914f, .81f}, .67f);
        g.ior = 1.52f;
        glass = out.custom_materials.register_material(g);
        wires = cable("Phase bundles", aluminum, phase);
        earth = cable("Earth wires", dull, shield);
        armor = cable("Preformed armour rods", aluminum, rig);
    }

    uint32_t prototype(Prototype p) {
        uint32_t id = out.add_prototype(std::move(p));
        out.instances.push_back({id, {}, {}});
        return id;
    }

    uint32_t prototype(const char* name, Mesh m) {
        Prototype p;
        p.name = name;
        p.meshes.push_back(std::move(m));
        return prototype(std::move(p));
    }

    MaterialId steel(float z) const {
        if (painted && z > h * .34f) return int((1 - z / h) * 7.5f) % 2 ? white : orange;
        return oxidized ? rust : zinc;
    }

    uint32_t fastener(bool heavy) {
        Mesh m;
        PartId id = heavy ? pier : joint;
        float r = heavy ? .021f : .010f;
        auto section = [&](float a, float b, float z, float height, int n, MaterialId mat) {
            append_mesh(m, make_cylinder(a * r, b * r, height * r, n, 1, mat, id),
                        Mat4::translation(Z * (z * r)));
        };
        section(2.1f, 2.1f, -.09f, .42f, 24, dull);
        std::vector<Vec2> flats;
        for (int k = 0; k < 6; ++k) {
            Vec3 p = radial(k * kTwoPi / 6) * (1.83f * r);
            flats.push_back({p.x, p.y});
        }
        append_mesh(m, extrusion(flats, {}, 1.38f * r, zinc, id), Mat4::translation(Z * (.33f * r)));
        section(1.83f, 1.52f, 1.71f, .18f, 6, zinc);
        section(.95f, .95f, 1.89f, .96f, 16, dull);
        for (int i = 0; i < 6; ++i) section(1.03f, .95f, 1.89f + i * .15f, .12f, 16, zinc);
        return prototype(heavy ? "Anchor nut and threads" : "M20 and washer", std::move(m));
    }

    void bolt(Vec3 p, Vec3 n, float size = 1) {
        InstanceState st;
        float attack = value_noise(p * 31);
        if (attack < env.weathering * (oxidized ? .73f : .25f)) st.material_override = rust;
        out.instances[nut].add(along(p, n) * Mat4::rotation_z(attack * kTwoPi) * Mat4::scale(Vec3(size)), st);
    }

    void angle(Vec3 a, Vec3 b, float w, Vec3 u, Vec3 v, PartId part) {
        auto mat = steel((a.z + b.z) * .5f);
        float t = w * (part == legs ? .09f : .105f), r = .25f * t;
        // Straight webs, radiused toes and a rolled root fillet.
        Mesh member = extrusion({{r, 0},
                                 {w - r, 0},
                                 {w, r},
                                 {w, t - r},
                                 {w - r, t},
                                 {1.8f * t, t},
                                 {1.25f * t, 1.25f * t},
                                 {t, 1.8f * t},
                                 {t, w - r},
                                 {t - r, w},
                                 {r, w},
                                 {0, w - r},
                                 {0, r}},
                                {.5f * t, .5f * t}, length(b - a), mat, part);
        float age = env.weathering * (.25f + .75f * value_noise((a + b) * 3));
        for (auto& s : member.attrs) s.wear = age * .32f;
        auto xf = Mat4::from_basis(u, v, normalize(b - a), a);
        append_mesh(frame, member, xf, (age - .32f) * .9f);
        int start = skeleton.add_node({a, w * .5f, -1, mat, part});
        skeleton.add_node({b, w * .5f, start, mat, part});
        if (env.snow_load > 0 && part == arm && std::abs(v.z) > .99f) {
            float top = v.z > 0 ? t : 0;
            float depth = .026f * env.snow_load;
            append_mesh(
                frame, make_beveled_box({w * .46f, depth, length(b - a) * .49f}, depth * .66f, snow, part),
                xf * Mat4::translation({w * .5f, top + std::copysign(depth * .63f, v.z), length(b - a) * .5f}));
        }
    }

    void brace(Vec3 a, Vec3 b, float width, Vec3 normal, PartId part = 0) {
        Vec3 d = normalize(b - a), u = normalize(cross(normal, d)), v = cross(d, u);
        Vec3 shift = u * (-.5f * width) - v * (.05f * width);
        angle(a + shift, b + shift, width, u, v, part ? part : lattice);
    }

    void foundation(Vec3 foot, int index) {
        Vec3 center = foot * Vec3{1, 1, 0};
        Mesh m;
        m.name = "Chamfered plinth";
        m.default_part = pier;
        m.default_material = mat_id(B::WeatheredConcrete);
        Vec3 offset = Rng(seed.child("form", index)).unit_sphere() * 10;
        // Each course has its own normal chart, including the little corner facets.
        auto perimeter = [](int i, float r) {
            Vec3 a = i / 2 == 0 ? X : i / 2 == 1 ? Y : i / 2 == 2 ? -X : -Y;
            return a * r + cross(Z, a) * ((i % 2 ? 1 : -1) * (r - .042f));
        };
        auto course = [&](float z0, float z1, float r0, float r1, int rows) {
            for (int face = 0; face < 8; ++face) {
                int n = face % 2 ? 6 : 96;
                for (int j = 0; j <= rows; ++j) {
                    float v = float(j) / rows, z = lerpf(z0, z1, v), r = lerpf(r0, r1, v);
                    for (int i = 0; i <= n; ++i) {
                        Vec3 q = lerp(perimeter(face, r), perimeter((face + 1) % 8, r), float(i) / n);
                        float side = std::min(std::abs(q.x), std::abs(q.y));
                        Vec3 p = q + Z * z, noise = p + offset;
                        float mottling = fbm(noise * 13, 3);
                        float band = std::abs(std::remainder(z - .083f, .183f));
                        float seam = smoothstep(.009f, .001f, band);
                        float path = std::abs(side - .218f + .039f * mottling);
                        float source = value_noise(
                            offset + Vec3{std::copysign(1.f, q.x), std::copysign(1.f, q.y), float(face)});
                        float bleed = smoothstep(.062f, .004f, path) *
                                      smoothstep(.29f - source * .26f, .47f, z) *
                                      saturate(source + .24f + .72f * mottling);
                        float damp = smoothstep(.28f, .01f, z + .1f * mottling);
                        float wear = env.weathering;
                        SurfaceAttrs s;
                        s.height_above_ground = z;
                        s.moisture = damp * (.25f + env.moisture * .6f);
                        s.drip_factor = wear * bleed;
                        s.ao = 1 - .47f * seam - .3f * damp;
                        s.wear = wear * (.28f + .58f * bleed);
                        s.color_jitter = clampf(mottling * 1.56f - .45f * seam - .76f * damp, -1, 1);
                        if (i && i < n && j && j < rows) p += normalize(q) * (.0021f * mottling - seam * .002f);
                        uint32_t k = m.positions.size();
                        m.positions.push_back(center + p);
                        m.attrs.push_back(s);
                        float oxide = saturate(wear * bleed * 1.57f);
                        Vec3 cement = lerp({.228f, .216f, .197f}, {.176f, .061f, .021f}, oxide);
                        m.vertex_albedo.emplace_back(cement, lerpf(.253f, .19f, oxide));
                        if (i == n || j == rows) continue;
                        uint32_t b = k + n + 1;
                        m.indices.insert(m.indices.end(), {k, k + 1, b + 1, k, b + 1, b});
                    }
                }
            }
        };
        course(-.8f, -.028f, .475f, .475f, 1);
        course(-.028f, .394f, .475f, .475f, 52);
        course(.394f, .412f, .475f, .462f, 2);
        course(.412f, .445f, .462f, .326f, 15);
        course(.445f, .445f, .326f, .24f, 6);
        for (bool cap : {false, true}) {
            float z = cap ? .445f : -.8f, r = cap ? .24f : .475f;
            uint32_t start = m.positions.size();
            for (int k = 0; k < 8; ++k) {
                m.positions.push_back(center + perimeter(cap ? k : 7 - k, r) + Z * z);
                m.attrs.emplace_back().height_above_ground = z;
                m.vertex_albedo.emplace_back(.228f, .216f, .197f, .253f);
                if (k >= 2) m.indices.insert(m.indices.end(), {start, start + k - 1, start + k});
            }
        }
        compute_tangents(m);
        out.meshes.push_back(std::move(m));
        for (float s : sides) {
            Vec3 axis = s > 0 ? X : Y;
            Vec3 inward = axis * -std::copysign(1.f, dot(foot, axis));
            Vec3 across = cross(inward, Z);
            auto gusset = extrusion({{-.09f, 0}, {.181f, 0}, {.115f, .18f}, {.005f, .29f}}, {.06f, .091f},
                                    .016f, dull, pier);
            append_mesh(fittings, gusset, Mat4::from_basis(inward, Z, across, foot - across * .008f));
            round_bar(fittings, foot - inward * .09f, foot + inward * .18f, .012f, dull, pier);
        }
        block(fittings, center + Z * .455f, {.318f, .318f, .012f}, mat_id(B::LimeMortar), pier, .007f);
        block(fittings, center + Z * .488f, {.303f, .303f, .022f}, steel(0), pier, .004f);
        for (float x : sides)
            for (float y : sides) {
                Vec3 p = foot + (x * X + y * Y) * .218f;
                out.instances[anchor].add(Mat4::translation(p) * Mat4::rotation_z(value_noise(p * 17)));
                if (env.weathering > .33f)
                    round_bar(fittings, p - Z * .001f, p + Z * .0007f, .044f + .011f * env.weathering, rust,
                              pier, 20);
            }
        Vec3 dir = std::copysign(1.f, foot.x) * X;
        Vec3 origin = center + Y * .114f;
        // Fold the bonding tape down over the edge of the cap.
        Vec2 bends[] = {{.164f, .514f}, {.31f, .514f}, {.335f, .45f}, {.482f, .411f}, {.482f, -.23f}};
        for (size_t i = 1; i < std::size(bends); ++i) {
            Vec3 a = origin + dir * bends[i - 1].x + Z * bends[i - 1].y;
            Vec3 b = origin + dir * bends[i].x + Z * bends[i].y;
            Vec3 d = normalize(b - a);
            append_mesh(fittings,
                        make_beveled_box({.019f, .0038f, .5f * length(b - a) + .002f}, .001f, copper, bond),
                        Mat4::from_basis(Y, cross(d, Y), d, (a + b) * .5f));
        }
        bolt(origin + dir * .19f + Z * .518f, Z);
        for (float z : {.12f, .337f}) {
            block(fittings, origin + dir * .488f + Z * z, {.005f, .052f, .012f}, dull, bond);
            for (float s : sides) bolt(origin + dir * .493f + Z * z + s * Y * .038f, dir, .53f);
        }
    }

    // A fishplate on each flange, clipped on the side facing the open bay.
    void gusset(Vec3 p, Vec3 across, Vec3 rise, Vec3 normal, float size, bool shoe) {
        float w = size, b = shoe ? .0f : -.76f * w, top = shoe ? 1.35f * w : .76f * w;
        Vec3 origin = p - normal * .001f;
        auto plate = extrusion({{.002f, b},
                                {.65f * w, b},
                                {w, shoe ? .04f * w : -.34f * w},
                                {w, .32f * w},
                                {.42f * w, top},
                                {.002f, top}},
                               {.22f * w, .2f * w}, .013f, steel(p.z), joint);
        auto xf = Mat4::from_basis(across, rise, normal, origin);
        append_mesh(frame, plate, xf);
        for (float y : {b + .15f * w, b + .41f * w, top - .41f * w, top - .15f * w}) {
            auto pos = xf.transform_point({.22f * w, y, .013f});
            bolt(pos, normal);
            if (y > b + .075f && value_noise(pos * 31) < env.weathering * .57f) {
                auto stain = extrusion({{-.015f, 0}, {-.004f, -.091f * env.weathering}, {.012f, 0}},
                                       {0, -.009f}, .0006f, rust, joint);
                append_mesh(frame, stain, xf * Mat4::translation({.22f * w, y, .013f}));
            }
        }
        for (float x : {.56f, .82f}) bolt(xf.transform_point({x * w, (shoe ? .18f : .0f) * w, .013f}), normal);
    }

    Ring level(float z, float x, float y, float offset = 0) const {
        return {{{x, offset + y, z}, {-x, offset + y, z}, {-x, offset - y, z}, {x, offset - y, z}}};
    }

    void bay(const Ring& a, const Ring& b, int index, bool diaphragm = false) {
        float z = a[0].z;
        float w = (z < .24f * h ? .193f : z < .49f * h ? .155f : z < .74f * h ? .124f : .097f);
        float web = w * .53f;
        for (int i = 0; i < 4; ++i) {
            int j = (i + 1) % 4;
            Vec3 u = normalize(a[j] - a[i]), v = normalize(a[(i + 3) % 4] - a[i]);
            angle(a[i], b[i], w, u, v, legs);
            Vec3 n = normalize(cross(u, b[i] - a[i]));
            Vec3 rise = normalize(cross(n, u));
            float size = index ? 1.86f * w : .35f;
            // Both lips of the splice follow the actual rake of the leg.
            gusset(a[i], u, normalize(b[i] - a[i]), n, size, !index);
            gusset(a[j], -u, normalize(b[j] - a[j]), n, size, !index);
            brace(b[i], b[j], web * 1.05f, n);
            float bottom = length(a[j] - a[i]), top = length(b[j] - b[i]);
            Vec3 apex = (b[i] + b[j]) * .5f;
            if (index == 0 || (index == 2 && !cat)) {
                // Split K panels leave the centre of the footing bay open.
                for (int k : {i, j}) {
                    Vec3 heel = a[k] + (b[k] - a[k]) * (.08f / length(b[k] - a[k]));
                    brace(heel, apex, web * 1.14f, -n);
                    Vec3 mid = (heel + apex) * .5f;
                    brace(mid, b[k], web * .73f, n);
                    brace(mid, (a[k] + b[k]) * .5f, web * .64f, -n);
                    bolt(mid + n * .009f, n);
                }
            } else {
                brace(a[i], b[j], web, n);
                brace(a[j], b[i], web, -n);
                apex = lerp(a[i], b[j], bottom / (top + bottom));
            }
            auto plate = make_beveled_box({web * 1.36f, web * 1.06f, .006f}, .002f, steel(apex.z), joint);
            append_mesh(frame, plate, Mat4::from_basis(u, rise, n, apex + n * .009f));
            for (float s : sides) bolt(apex + n * .015f + u * (s * web * .68f), n, .85f);
            if (diaphragm && i < 2) brace(b[i], b[i + 2], web * .77f, i ? Z : -Z);
        }
    }

    void climbing(const std::vector<Ring>& levels) {
        for (size_t j = 1; j < levels.size(); ++j) {
            Vec3 a = levels[j - 1][3], b = levels[j][3];
            auto at = [&](float z) { return lerp(a, b, (z - a.z) / (b.z - a.z)); };
            Vec3 rail = X * .17f + Y * .06f;
            round_bar(fittings, a + rail, b + rail, .016f, dull, access);
            for (int k = int(a.z / .3f) + 1; k * .3f <= b.z; ++k) {
                Vec3 p = at(.3f * k) + Y * .06f;
                round_bar(fittings, p - X * .03f, p + X * .17f, .012f, zinc, access);
                Vec3 tip = p + X * .17f + Y * ((k % 2 ? .23f : -.23f));
                round_bar(fittings, p + X * .17f, tip, .013f, zinc, access);
                round_bar(fittings, tip, tip + Z * .042f, .014f, dull, access);
                bolt(p, X);
            }
            if (a.z > 3.5f || b.z <= 3.5f) continue;
            for (int k = 0; k < 4; ++k) {
                Vec3 center = lerp(levels[j - 1][k], levels[j][k], (3.5f - a.z) / (b.z - a.z));
                Vec3 last;
                float start = std::atan2(center.y, center.x) - kHalfPi;
                for (int i = 0; i <= 16; ++i) {
                    Vec3 dir = radial(start + i * kPi / 16);
                    Vec3 p = center + dir * .54f + Z * .16f;
                    if (i % 4 == 0) round_bar(fittings, center, p, .014f, dull, access);
                    if (i) round_bar(fittings, last, p, .009f, zinc, access, 8);
                    append_mesh(fittings, make_cylinder(.012f, .001f, .184f, 7, 1, dull, access),
                                along(p, dir + Z));
                    last = p;
                }
            }
        }
        // Enamelled warning triangle on the climbing face.
        constexpr float sign_height = 1.98f;
        auto upper = std::lower_bound(levels.begin(), levels.end(), sign_height,
                                      [](const Ring& r, float z) { return r[3].z < z; });
        Vec3 a = (*(upper - 1))[3], b = (*upper)[3];
        Vec3 p = lerp(a, b, (sign_height - a.z) / (b.z - a.z)) + X * .048f + Y * .07f;
        auto xf = Mat4::from_basis(Y, Z, X, p);
        block(fittings, p - X * .027f, {.028f, .072f, .168f}, dull, sign);
        block(fittings, p, {.006f, .211f, .205f}, white, sign, .004f);
        for (float s : sides) {
            float r = s < 0 ? .191f : .16f;
            append_mesh(fittings,
                        extrusion({{-r, -.79f * r}, {r, -.79f * r}, {0, .95f * r}}, {0, 0}, .001f,
                                  s < 0 ? black : yellow, sign),
                        xf * Mat4::translation(Z * (s < 0 ? .006f : .007f)));
            bolt(p + X * .006f + Z * (s * .183f), X, .49f);
        }
        auto flash = [&](Vec2 a, Vec2 b, Vec2 c) {
            append_mesh(fittings, extrusion({a, b, c}, (a + b + c) / 3, .001f, black, sign),
                        xf * Mat4::translation(Z * .008f));
        };
        flash({-.039f, -.016f}, {.023f, .087f}, {0, .002f});
        flash({-.039f, -.016f}, {.042f, .014f}, {.021f, -.012f});
        flash({-.018f, -.102f}, {.005f, -.004f}, {.042f, .014f});
    }

    void suspension_parts() {
        Mesh m;
        // 255 mm standard shell. The concentric skirts extend down under
        // the bell and leave air between successive leakage barriers.
        turn(m, {}, {{.124f, -.033f}, {.128f, -.031f}, {.128f, -.024f}, {.125f, -.02f},  {.069f, -.004f},
                     {.055f, .004f},  {.047f, .023f},  {.045f, .038f},  {.036f, .042f},  {.029f, .014f},
                     {.036f, -.029f}, {.041f, -.052f}, {.046f, -.052f}, {.049f, -.014f}, {.057f, -.013f},
                     {.061f, -.05f},  {.066f, -.049f}, {.069f, -.015f}, {.081f, -.018f}, {.084f, -.046f},
                     {.089f, -.045f}, {.092f, -.022f}, {.105f, -.025f}, {.108f, -.04f},  {.112f, -.04f},
                     {.115f, -.028f}, {.124f, -.033f}},
             glass, bell, 64);
        turn(m, {},
             {{.018f, -.016f},
              {.044f, .012f},
              {.051f, .016f},
              {.051f, .024f},
              {.046f, .027f},
              {.038f, .065f},
              {.032f, .072f},
              {.027f, .075f},
              {.027f, .094f},
              {.022f, .097f},
              {.012f, .097f}},
             dull, bell);
        round_bar(m, -Z * .066f, Z * .024f, .014f, zinc, bell, 20);
        round_bar(m, -Z * .062f, -Z * .049f, .021f, zinc, bell, 18);
        if (env.snow_load > 0) {
            float d = .017f * env.snow_load;
            turn(m, {},
                 {{.127f, -.025f},
                  {.127f, -.022f + d * .55f},
                  {.118f, -.018f + d},
                  {.063f, d},
                  {.047f, .014f + d * .6f},
                  {.045f, .013f}},
                 snow, bell);
        }
        disc = prototype("Ribbed glass suspension unit", std::move(m));
        m = {};
        for (float s : sides) {
            round_bar(m, {}, X * (s * .195f) - Z * .015f, .032f, aluminum, rig, 20);
            block(m, X * (s * .083f) + Z * .011f, {.016f, .039f, .026f}, dull, rig, .008f);
            block(m, Y * (s * .029f) + Z * .067f, {.028f, .008f, .081f}, zinc, rig, .005f);
            for (float t : sides)
                round_bar(m, X * (s * .083f) + Y * (t * .027f) - Z * .029f,
                          X * (s * .083f) + Y * (t * .027f) + Z * .053f, .009f, zinc, rig, 6);
        }
        round_bar(m, -Y * .055f + Z * .118f, Y * .055f + Z * .118f, .016f, dull, rig);
        clamp = prototype("Saddle and keeper", std::move(m));
        m = {};
        block(m, -Z * .044f, {.023f, .023f, .069f}, aluminum, rig, .009f);
        round_bar(m, -X * .196f - Z * .111f, X * .178f - Z * .111f, .009f, dull, rig);
        for (float s : sides) {
            Vec3 p = X * (s * .144f) - Z * .111f;
            float r = s < 0 ? .043f : .034f;
            append_mesh(m, make_cylinder(.021f, r, .044f, 16, 1, dull, rig), along(p, X * s));
            round_bar(m, p + X * (s * .044f), p + X * (s * .104f), r, dull, rig, 16);
            round_bar(m, p + X * (s * .103f), p + X * (s * .111f), r * .83f, zinc, rig, 16);
        }
        round_bar(m, -Y * .032f - Z * .024f, Y * .032f - Z * .024f, .013f, dull, rig, 6);
        damper = prototype("Stockbridge damper", std::move(m));
        if (!twin) return;
        m = {};
        for (float s : sides) {
            Vec3 p = Y * (s * .5f * spacing);
            round_bar(m, p - X * .043f, p + X * .043f, .029f, dull, rig);
            round_bar(m, p, -Z * .078f, .016f, aluminum, rig);
            round_bar(m, p, p - Y * (s * .074f), .022f, zinc, rig);
        }
        round_bar(m, -X * .034f - Z * .078f, X * .034f - Z * .078f, .036f, dull, rig);
        spacer = prototype("Articulated twin spacer", std::move(m));
    }

    void ball(Vec3 p, Vec3 dir, MaterialId color) {
        std::vector<Vec2> profile;
        for (int k = -15; k <= 15; ++k) {
            float a = k * kHalfPi / 15.5f;
            profile.push_back({.305f * std::cos(a), .305f * std::sin(a)});
        }
        Mesh m;
        turn(m, {}, profile, color, marker);
        round_bar(m, -Z * .007f, Z * .007f, .315f, color, marker, 48);
        round_bar(m, -Z * .33f, Z * .33f, .029f, dull, marker);
        append_mesh(fittings, m, along(p, dir));
    }

    // Short stubs sample the departure from a support into a much longer
    // span. The two halves meet at the saddle and fall away from the tower.
    void span_pair(Vec3 p, bool ground) {
        if (span <= 0) return;
        auto& c = ground ? earth : wires;
        float sag = std::min((ground ? .061f : .091f) * span, h * .18f);
        int n = std::max(8, int(std::ceil(span / 4)));
        for (float side : sides) {
            auto point = [&](float x) {
                float t = x / span;
                return p + X * (side * x) - Z * (sag * t * (2 - t));
            };
            auto mount = [&](float x) {
                float slope = 2 * sag / span * (1 - x / span);
                return Mat4::translation(point(x)) * Mat4::rotation_y(side * std::atan(slope));
            };
            if (ground && markers && span > 2) {
                float x = std::min(span, 42.f) * (p.y * side > 0 ? .33f : .72f);
                ball(point(x), point(x + .01f) - point(x - .01f), p.y > 0 ? orange : white);
            }
            if (!ground && twin)
                for (float x = 8; x < span - .3f; x += 10) out.instances[spacer].add(mount(x));
            for (int k = 0; k < (twin && !ground ? 2 : 1); ++k) {
                Vec3 offset = twin && !ground ? Y * (sides[k] * spacing * .5f) : Vec3{};
                if (!ground && span > 1.2f)
                    out.instances[damper].add(mount(.89f + .06f * k) * Mat4::translation(offset));
                // Helical armour reinforces the short bearing length at the saddle.
                if (!ground && span > 1.2f) {
                    for (int rod = 0; rod < 14; ++rod) {
                        std::vector<Vec3> points;
                        std::vector<float> radii;
                        for (int j = 0; j <= 48; ++j) {
                            float x = .024f * j;
                            float a = kTwoPi * (rod / 14.f + side * x / .48f);
                            points.push_back(point(x) + offset + (Y * std::cos(a) + Z * std::sin(a)) * .0178f);
                            radii.push_back(j == 48 ? .001f : .0039f);
                        }
                        armor.add_strand(points, radii, .32f * std::sin(rod * 2.4f));
                    }
                }
                // Remove the cubic B-spline's 1/3-knot quadratic bias.
                uint32_t start = c.vertices.size();
                for (int i = -1; i <= n + 1; ++i)
                    c.vertices.emplace_back(point(span * i / n) + offset - Z * (sag / (3 * n * n)),
                                            ground ? .0081f : .0152f);
                for (int i = 0; i < n; ++i) c.indices.push_back(start + i);
            }
        }
    }

    void hang(Vec3 tip, int id) {
        Vec3 head = tip - Z * .212f;
        round_bar(fittings, tip, head, .022f, dull, rig);
        round_bar(fittings, tip - Z * .084f - X * .063f, tip - Z * .084f + X * .063f, .022f, zinc, rig);
        for (float s : sides)
            block(fittings, tip + X * (s * .036f) - Z * .045f, {.009f, .04f, .074f}, zinc, rig, .008f);
        for (int j = 0; j < count; ++j) {
            Rng rng(seed.child("string", id).child("shell", j));
            InstanceState st;
            st.tint_scale = Vec3(rng.range(.953f, 1.012f));
            out.instances[disc].add(
                Mat4::translation(head - Z * (j * pitch)) * Mat4::rotation_z(rng.uniform() * kTwoPi), st);
        }
        Vec3 yoke = head - Z * ((count - 1) * pitch + .17f);
        round_bar(fittings, yoke, yoke + Z * .119f, .021f, dull, rig);
        Vec3 line = yoke - Z * .235f;
        for (float s : sides) {
            Vec3 end = line + Y * (twin ? s * spacing * .5f : 0);
            if (twin || s > 0) {
                out.instances[clamp].add(Mat4::translation(end));
                Vec3 pin = end + Z * .118f;
                round_bar(fittings, yoke, pin, .023f, zinc, rig);
                if (twin) round_bar(fittings, pin, line + Z * .118f, .017f, dull, rig);
                for (float k : sides) bolt(pin + X * (k * .024f), X * k);
            }
            round_bar(fittings, yoke, Y * (s * .286f) + yoke + Z * .13f, .011f, aluminum, rig);
        }
        round_bar(fittings, yoke - X * .047f, yoke + X * .047f, .029f, zinc, rig, 16);
        std::vector<Vec2> tube;
        for (int i = 0; i <= 16; ++i) {
            Vec3 p = radial(kTwoPi * i / 16) * .021f;
            tube.push_back({.286f + p.x, p.y});
        }
        turn(fittings, yoke + Z * .13f, tube, aluminum, rig, 80);
        span_pair(line, false);
    }

    void crossarm(const Ring& lower, const Ring& upper, float side, float reach, int id) {
        int corner = side > 0 ? 0 : 3;
        Vec3 tip = Y * (side * reach) + Z * lower[0].z;
        Vec3 top = (upper[corner] + upper[corner == 0 ? 1 : 2]) * .5f;
        Vec3 end = tip + Z * .145f;
        int panels = std::clamp(int(length(tip - lower[corner]) / 1.12f), 4, 9);
        brace(top, end, .102f, X, arm);
        for (float s : sides) {
            Vec3 root = lower[corner] * Vec3{s, 1, 1}, toe = tip + X * (s * .119f);
            brace(root, toe, .118f, Z, arm);
            Vec3 prev = root;
            for (int j = 1; j <= panels; ++j) {
                float t = float(j) / panels;
                Vec3 base = lerp(root, toe, t), ridge = lerp(top, end, t);
                Vec3 across = base * Vec3{-1, 1, 1};
                brace(base, ridge, .057f, X * s, arm);
                brace(prev, ridge, .061f, -X * s, arm);
                if (s > 0) {
                    brace(base, across, .055f, -Z, arm);
                    brace(prev, across, .054f, -Z, arm);
                }
                // A wraparound cleat sits on the outside of the bottom angle.
                Vec3 face = base + X * (s * .055f);
                block(fittings, face, {.009f, .106f, .078f}, steel(base.z), joint);
                block(fittings, base + Z * .012f, {.058f, .102f, .009f}, steel(base.z), joint);
                for (float k : sides) {
                    Vec3 p = face + Y * (k * .048f) + Z * .044f;
                    round_bar(fittings, p - X * (s * .062f), p + X * (s * .009f), .01f, dull, joint);
                    bolt(p + X * (s * .009f), X * s, .91f);
                }
                prev = base;
            }
        }
        for (float s : sides) {
            auto blade = extrusion({{-.085f, -.022f}, {.085f, -.022f}, {.28f, .193f}, {.095f, .16f}},
                                   {.062f, .064f}, .012f, steel(tip.z), joint);
            auto xf = Mat4::from_basis(-Y * side, Z, X * s, tip + X * (s * .054f));
            append_mesh(fittings, blade, xf);
            for (Vec2 p : {Vec2{.034f, .041f}, Vec2{.106f, .099f}, Vec2{.193f, .147f}})
                bolt(xf.transform_point({p.x, p.y, .012f}), X * s);
        }
        block(fittings, tip, {.149f, .093f, .036f}, steel(tip.z), arm, .005f);
        block(fittings, tip + Z * .078f, {.018f, .074f, .098f}, steel(tip.z), joint);
        hang(tip, id);
    }

    void peak(const Ring& cap, float side, float width) {
        Vec3 top = Z * (h - .064f) + Y * (side * width);
        for (float s : sides) {
            int i = side > 0 ? 0 : 3;
            Vec3 a = cap[i] * Vec3{s, 1, 1};
            Vec3 b = cap[3 - i] * Vec3{s, 1, 1};

            brace(a, top, .091f, X * s, arm);
            brace(b, top, .081f, -X * s, arm);
            Vec3 mid = (a + top) * .5f, inner = (b + top) * .5f;
            brace(a, inner, .057f, X * s, arm);
            brace(mid, inner, .057f, X * s, arm);
            if (s > 0) brace(mid, mid * Vec3{-1, 1, 1}, .061f, Z, arm);
        }
        block(fittings, top, {.113f, .067f, .043f}, steel(h), arm, .006f);
        round_bar(fittings, top + Z * .04f - X * .13f, top + Z * .04f + X * .13f, .024f, dull, rig);
        span_pair(top + Z * .04f, true);
    }

    void tower() {
        std::vector<Ring> levels;
        float waist = cat ? .565f : .51f;
        float neck = (cat ? 1.49f : 1.06f) * scale;
        int bays = (spire ? 7 : 5) + int((h - 16) / 15);
        for (int j = 0; j <= bays; ++j) {
            float t = float(j) / bays;
            float r = neck + (base - neck) * std::pow(1 - t, spire ? 2.34f : 1.22f);
            levels.push_back(level(lerpf(seat, h * waist, t), r, r));
        }
        if (!cat) {
            for (float t : {.565f, .613f, .68f, .737f, .789f, .85f, .913f}) {
                float r = lerpf(neck, (spire ? .45f : .64f) * scale, (t - waist) / (.913f - waist));
                levels.push_back(level(t * h, r, r));
            }
        }
        for (int k = 0; k < 4; ++k) foundation(levels[0][k], k);
        for (int j = 0; j + 1 < int(levels.size()); ++j)
            bay(levels[j], levels[j + 1], j, j % 2 == 0 || j >= bays);
        climbing(levels);
        for (float s : sides) {
            if (cat) {
                // Split the waist into two divergent, four-chord cheeks. A
                // clear window under the bridge carries the middle phase.
                Ring last = level(waist * h, neck, neck * .5f, s * neck * .5f);
                for (int i = 1; i <= 5; ++i) {
                    float t = i / 5.f;
                    Ring next =
                        level(h * lerpf(waist, .836f, t), lerpf(neck, .85f * scale, t),
                              lerpf(neck * .5f, .87f * scale, t), s * lerpf(neck * .5f, 4.6f * scale, t));
                    bay(last, next, 3 + i, i % 2 == 0);
                    last = next;
                }
                Ring cap = level(.902f * h, .8f * scale, .89f * scale, s * 4.6f * scale);
                bay(last, cap, 9, true);
                crossarm(last, cap, s, 10.3f * scale, s > 0);
                peak(cap, s, 6.38f * scale);
                for (int j = 0; j < 3; ++j) {
                    float w = 3.74f * scale / 3;
                    auto node = [&](int k, float side, bool upper) {
                        return Vec3{side * scale * (upper ? .8f : .85f), s * w * k,
                                    h * (upper ? .902f : .836f)};
                    };
                    for (float x : sides) {
                        Vec3 a = node(j, x, false), b = node(j + 1, x, false);
                        brace(a, b, .127f, Z, arm);
                        brace(node(j, x, true), node(j + 1, x, true), .112f, Z, arm);
                        brace(a, node(j + 1, x, true), .084f, x * X, arm);
                        brace(b, node(j, x, true), .084f, -x * X, arm);
                        if (j || s > 0) brace(a, node(j, x, true), .076f, x * X, arm);
                    }
                    brace(node(j, 1, false), node(j + 1, -1, false), .071f, -Z, arm);
                }
            } else {
                for (int k = 0; k < 3; ++k) {
                    int j = bays + 3 * k;
                    float width = (k == 0 ? 5.74f : k == 1 ? 6.61f : 5.12f) * scale;
                    crossarm(levels[j], levels[j + 1], s, width, 2 * k + (s > 0));
                }
                peak(levels.back(), s, 2.14f * scale);
            }
        }
        if (cat) {
            Vec3 center = Z * (.836f * h);
            brace(center - X * (.85f * scale), center + X * (.85f * scale), .14f, Z, arm);
            hang(center, 2);
        }
        for (size_t i = 0; i < frame.positions.size(); ++i) {
            auto& a = frame.attrs[i];
            Vec3 p = frame.positions[i];
            a.height_above_ground = p.z;
            a.sky_exposure = .64f + .36f * frame.normals[i].z;
            a.moisture = env.moisture * (.23f + .41f * smoothstep(1.34f, .44f, p.z));
            a.wear = saturate(a.wear + env.burn_severity * smoothstep(4.f, .46f, p.z));
        }
        out.meshes.push_back(std::move(frame));
        out.meshes.push_back(std::move(fittings));
        out.skeletons.push_back(std::move(skeleton));
        if (!wires.empty()) out.curves.push_back(std::move(wires));
        if (!earth.empty()) out.curves.push_back(std::move(earth));
        if (!armor.empty()) out.curves.push_back(std::move(armor));
        // Frame the electrical structure independently of corridor vegetation.
        out.bounds = compute_asset_bounds(out);
    }

    void right_of_way() {
        auto& hint = out.terrain_hint;
        hint.preferred_target_z = h * .49f;
        hint.preferred_camera_dist = 1.68f * h;
        hint.slope_deg = .54f;
        hint.patch_radius = 95;
        hint.relief_amplitude = 0;
        hint.accent_radius = pad + 1;
        hint.accent_material = mat_id(B::GravelRoad);
        CutoutVolume cut;
        cut.kind = CutoutVolume::Kind::FlattenPad;
        cut.half_extents = {pad, pad, 1};
        cut.blend_width = 2.3f;
        cut.surface_material = mat_id(B::GravelRoad);
        out.cutouts.push_back(cut);
        uint32_t stone = out.instances.size();
        for (int k = 0; k < 14; ++k) {
            RockOptions opts;
            opts.part = gravel;
            opts.subdivisions = k < 8 ? 1 : 2;
            opts.fracture_strength = .43f;
            opts.fracture_planes = 8;
            opts.ridge_strength = .29f;
            prototype("Crusher run", make_displaced_rock(seed.child("stone", k), Vec3(1), opts));
        }
        uint32_t tuft = out.instances.size();
        for (int k = 0; k < 12; ++k) {
            Prototype p;
            p.name = k < 8 ? "Bunchgrass" : "Rabbitbrush";
            CurveSet live, dry;
            live.material = mat_id(B::LiveGrass);
            dry.material = mat_id(B::DryGrass);
            live.part = dry.part = k < 8 ? grass : brush;
            auto wood = cable("Woody shoots", mat_id(B::WeatheredTimber), brush);
            for (int i = 0; i < (k < 8 ? 92 : 54); ++i) {
                Seed stem = seed.child("plant", k).child("stem", i);
                Rng r(stem);
                Vec2 v = r.disk();
                Vec3 dir{v.x, v.y, 0};
                Vec3 a = dir * .068f;
                float size = r.range(.18f, .45f);
                Vec3 bend = (dir + X * .28f) * size;
                if (k < 8) {
                    Vec3 tip = a + bend + Z * (size * (1 - .91f * dot(v, v)));
                    auto& c = r.chance(k < 4 ? .84f : .14f) ? live : dry;
                    float w = r.range(.0011f, .0032f);
                    c.add_strand(
                        {a, a + Z * (size * .46f) + bend * .11f, a + Z * (size * .78f) + bend * .48f, tip},
                        {w, w * .88f, w * .59f, .00008f}, r.range(-1, 1));
                    if (i < 7) {
                        Vec3 end = a + bend * .55f + Z * r.range(.34f, .54f);
                        dry.add_strand({a, lerp(a, end, .55f) - X * .024f, end, end + Z * .045f},
                                       {.0014f, .001f, .0032f, .0003f});
                    }
                } else {
                    Vec3 tip = a + dir * .49f + Z * (.42f + size - .33f * dot(v, v));
                    Vec3 mid = lerp(a, tip, .44f) - Z * .044f;
                    wood.add_strand({a, a, mid, tip, tip}, {.011f, .011f, .006f, .002f, .001f});
                    for (int j = 0; j < 13; ++j) {
                        Rng leaf(stem.child("spray", j));
                        Vec3 q = lerp(mid, tip, leaf.uniform());
                        Vec3 twig = leaf.unit_sphere() * .085f + Z * .074f;
                        dry.add_strand({q, q + twig}, {.002f, .001f});
                        for (int l = 0; l < 8; ++l) {
                            Vec3 start = q + twig * (l * .125f);
                            Vec3 d = leaf.unit_sphere() * .053f + Z * .032f;
                            live.add_strand({start, start + d * .54f, start + d}, {.002f, .008f, .0004f},
                                            leaf.range(-.84f, .8f));
                        }
                    }
                }
            }
            p.curves.push_back(std::move(live));
            p.curves.push_back(std::move(dry));
            if (!wood.empty()) p.curves.push_back(std::move(wood));
            prototype(std::move(p));
        }
        Vec3 shift = Rng(seed.child("soil")).unit_sphere() * 15;
        for (int kind = 0; kind < 3; ++kind) {
            int attempts = kind == 0 ? 47000 : kind == 1 ? 62000 : 13700;
            float reach = kind == 0 ? pad + 1.4f : kind == 1 ? 31 : 94;
            for (int i = 0; i < attempts; ++i) {
                Rng r(seed.child("scatter", kind).child("site", i));
                float extent = kind == 2 && i < 520 ? 22 : reach;
                float x = r.range(-extent, extent), y = r.range(-extent, extent);
                if (kind == 1 && i < 2500) {
                    x = std::copysign(base + r.range(-1.35f, 1.35f), x);
                    y = std::copysign(base + r.range(-1.35f, 1.35f), y);
                }
                float toe = std::max(std::abs(std::abs(x) - base), std::abs(std::abs(y) - base)) - .475f;
                if (toe < 0) continue;
                Vec3 p{x, y, 0};
                float edge = std::max(std::abs(x), std::abs(y)) - pad;
                float patch = fbm(shift + p * .73f, 3) + .28f * gradient_noise(p * 3);
                uint32_t id;
                Vec3 dims;
                InstanceState st;
                p.z = sample_terrain_height(x, y, hint, out.cutouts, seed);
                if (kind == 0) {
                    if (r.chance(smoothstep(-.5f, 1.42f, edge + patch))) continue;
                    float t = r.uniform();
                    float size = .006f + .041f * t * t * t;
                    if (i < 900) size *= r.range(1.8f, 4.2f);
                    id = stone + (size < .052f ? r.range_int(0, 7) : r.range_int(8, 13));
                    dims = {size, size * r.range(.53f, .95f), size * r.range(.39f, .84f)};
                    st.tint_scale = Vec3(r.range(.35f, 1.12f)) * Vec3{1, .95f, r.range(.72f, 1.07f)};
                    p.z += dims.z * r.range(-.24f, .21f);
                } else {
                    float density = (.51f + 1.5f * patch) * smoothstep(-.62f, 1.45f, edge + patch);
                    if (kind == 2) {
                        float thicket = fbm(shift + p * .096f, 3);
                        density *= smoothstep(1.f, 4.1f, edge) * clampf(.76f + 2 * thicket, .09f, 1.36f);
                    }
                    if (kind == 1 && edge < .1f) density += .035f + .43f * smoothstep(.41f, 0, toe);
                    if (!r.chance(density * (1 - .86f * env.burn_severity) *
                                  smoothstep(reach, reach * .61f, length(p))))
                        continue;
                    bool green = r.chance(.13f + .67f * env.moisture + .39f * patch);
                    id = tuft + (kind == 2 ? 8 : green ? 0 : 4) + r.range_int(0, 3);
                    float size = r.range(.46f, 1.36f) * clampf(.84f + patch, .33f, 1.46f);
                    if (edge < 0) size *= .63f;
                    if (kind == 2) size *= 1.27f + .47f * smoothstep(11, 44, length(p));
                    size *= 1 - .65f * env.burn_severity;
                    dims = Vec3{1, 1, 1 - .51f * env.snow_load} * size;
                    p.z -= .034f * size;
                    st.tint_scale =
                        kind == 2 ? Vec3{r.range(.64f, 1.17f), .88f, r.range(.51f, .95f)} : Vec3{1, .91f, .74f};
                    st.tint_scale *= r.range(.48f, 1.2f);
                }
                out.instances[id].add(
                    Mat4::translation(p) * Mat4::rotation_z(r.uniform() * kTwoPi) * Mat4::scale(dims), st);
            }
        }
    }

    void build() {
        nut = fastener(false);
        anchor = fastener(true);
        suspension_parts();
        tower();
        right_of_way();
        for (auto& group : out.instances) {
            group.transforms.shrink_to_fit();
            group.states.shrink_to_fit();
        }
        for (auto& m : out.meshes) {
            m.uvs.shrink_to_fit();
            m.attrs.shrink_to_fit();
            m.normals.shrink_to_fit();
            m.positions.shrink_to_fit();
            m.tangents.shrink_to_fit();
            m.indices.shrink_to_fit();
            m.face_materials.shrink_to_fit();
            m.face_parts.shrink_to_fit();
            m.vertex_albedo.shrink_to_fit();
        }
    }
};

bool generate(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out = {};
    out.asset_name = "transmission_pylon";
    out.category = "infrastructure";
    Pylon(out, seed, params, env).build();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("transmission_pylon", "infrastructure",
                    "Steel lattice transmission tower with suspended phases and dual shield wires", generate)
