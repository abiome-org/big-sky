#include "sierra/geom_ops.hpp"
#include "sierra/plugin.hpp"

#include <array>
#include <cmath>

namespace {
using namespace sierra;
using B = BuiltinMaterial;
using Mat = MaterialId;

constexpr Vec3 X{1, 0, 0}, Y{0, 1, 0}, Z{0, 0, 1};
constexpr Mat zinc = mat_id(B::GalvanizedSteel), rust = mat_id(B::RustedSteel);
constexpr Mat concrete = mat_id(B::WeatheredConcrete);
constexpr float sides[] = {-1, 1};

Vec3 radial(float a) {
    return {std::cos(a), std::sin(a), 0};
}

Mat4 along(Vec3 p, Vec3 axis) {
    auto b = Basis::from_normal(axis);
    return Mat4::from_basis(b.tangent, b.bitangent, b.normal, p);
}

CurveSet line(const char* name, PartId part, Mat material) {
    CurveSet c;
    c.name = name;
    c.type = CurveSet::CurveType::RoundBSpline;
    c.part = part;
    c.material = material;
    return c;
}

// Clamped end knots put the spline exactly on the two terminal lugs.
void route(CurveSet& c, float r, std::vector<Vec3> points) {
    auto first = points.front(), last = points.back();
    points.insert(points.begin(), first);
    points.push_back(last);
    c.add_strand(points, std::vector<float>(points.size(), r));
}

struct Fabrication : Mesh {
    Fabrication(const char* label, PartId part) {
        name = label;
        default_part = part;
    }

    void box(Vec3 p, Vec3 half, Mat mat, float bevel = .002f, Mat4 rotation = {}) {
        auto block = geom_ops::make_beveled_box(half, bevel, mat, default_part);
        geom_ops::append_mesh(*this, block, Mat4::translation(p) * rotation);
    }

    void rod(Vec3 a, Vec3 b, float r, Mat mat, int n = 20, float end = 0) {
        auto tube = geom_ops::make_cylinder(r, end > 0 ? end : r, length(b - a), n, 1, mat, default_part);
        geom_ops::append_mesh(*this, tube, along(a, b - a));
    }

    void bar(Vec3 a, Vec3 b, Vec3 face, float width, float thick, Mat mat = zinc) {
        Vec3 d = normalize(b - a), w = normalize(cross(face, d));
        box((a + b) * .5f, {width * .5f, thick * .5f, length(b - a) * .5f}, mat, .0015f,
            Mat4::from_basis(w, cross(d, w), d, {}));
    }

    // Shared vertices around each ring give continuous reflections at the parting line.
    template <class F> void loft(Mat mat, int count, int rings, F point) {
        Mesh shell;
        shell.default_part = default_part;
        shell.default_material = mat;
        for (int j = 0; j < rings; ++j) {
            for (int i = 0; i < count; ++i) {
                uint32_t a = j * count + i, b = j * count + (i + 1) % count;
                shell.positions.push_back(point(j, kTwoPi * i / count));
                if (!j) continue;
                uint32_t c = a - count, d = b - count;
                shell.indices.insert(shell.indices.end(), {c, d, b, c, b, a});
            }
        }
        geom_ops::compute_tangents(shell);
        geom_ops::append_mesh(*this, shell);
    }

    // Skirts turn back under the lip, leaving a dry creepage path on the underside.
    void porcelain(Vec3 p, Vec3 axis, int count, float pitch, float r, Mat mat) {
        Vec3 d = normalize(axis);
        rod(p, p + d * (pitch * (count + .62f)), .43f * r, mat, 32);
        constexpr Vec2 profile[] = {{.40f, .27f},  {.56f, .25f}, {.77f, .06f}, {.82f, -.03f},
                                    {.94f, -.04f}, {1, .055f},   {.98f, .19f}, {.89f, .31f},
                                    {.56f, .61f},  {.45f, .74f}, {.40f, .86f}};
        auto frame = along(p, d);
        for (int k = 0; k < count; ++k)
            loft(mat, 40, std::size(profile), [&](int j, float a) {
                auto [width, height] = profile[j];
                float radius = r * (k == count - 1 ? 1.f : .90f);
                return frame.transform_point(radial(a) * (radius * width) + Z * ((k + .46f + height) * pitch));
            });
    }
};

struct Assembly {
    AssetGeometry& out;
    Seed seed;
    EnvState env;
    float height, span, reach, armZ, tankZ, neutralZ, triplexZ, dataZ;
    int cables;
    bool timber, steel, paired, transformer, lamp, guy, steps;
    Vec3 lean, offset;
    Mat shaft, wood, glaze, ivory, jacket, paint, alloy, brass, yellow, snow;
    PartId pole, iron, arms, ceramic, primary, secondary, telecom, supply, tank, switchgear, light, stay;
    uint32_t fastener;

    Mat finish(const char* name, B base, Vec3 rgb, float nir, float roughness, float coat = 0,
               bool grain = true) {
        auto m = out.custom_materials.get(mat_id(base));
        m.name = name;
        m.reflectance = Spectrum12::from_rgb_and_nir(rgb, nir);
        m.roughness = roughness;
        m.coat_weight = coat;
        m.coat_roughness = roughness * .65f;
        m.weathering_tint = rgb * .47f + Vec3{.028f, .018f, .012f};
        if (!grain) m.micro_detail = MicroDetailType::None;
        if (base == B::DefaultNeutral) {
            m.bump_strength = .002f;
            m.moisture_darkening = .12f;
            m.roughness_variation = .055f;
        }
        return out.custom_materials.register_material(m);
    }

    Assembly(AssetGeometry& asset, Seed root, const AssetParams& params, EnvState state)
        : out(asset), seed(root), env(state) {
        auto kind = params.get_string("pole_material", "creosote_wood");
        steel = kind == "galvanized_steel";
        timber = !steel && kind != "spun_concrete";
        height = clampf(params.get_float("height", 12.5f), 8, 18);
        span = clampf(params.get_float("span_m", 22), 2, 160);
        cables = int(std::round(clampf(params.get_float("cables", 3), 1, 6)));
        auto enabled = [&](const char* key) { return params.get_float(key, 1) >= .5f; };
        paired = enabled("double_arm");
        transformer = enabled("transformer");
        lamp = enabled("streetlight");
        guy = enabled("guy_wire");
        steps = enabled("step_pegs");
        // X follows the lines. The roadway and the light are on the +Y side.
        reach = std::max(1.2192f, .38f * (cables - 1) + .19f);
        armZ = height - .385f;
        tankZ = height - 1.79f;
        neutralZ = height - 2.98f;
        triplexZ = neutralZ - .49f;
        dataZ = triplexZ - 1.08f;
        offset = Rng(seed.child("grain")).unit_sphere() * 27;
        Rng growth(seed.child("sweep"));
        lean = radial(growth.uniform() * kTwoPi) * (timber ? growth.range(.005f, .014f) : 0);
        pole = out.register_part("Tapered shaft", "utility.pole");
        iron = out.register_part("Fasteners and pole fittings", "utility.hardware");
        arms = out.register_part("Crossarms and braces", "utility.crossarm");
        ceramic = out.register_part("Line insulators", "utility.insulator");
        primary = out.register_part("Primary conductors", "utility.primary");
        secondary = out.register_part("Secondary and neutral", "utility.secondary");
        telecom = out.register_part("Lashed fiber", "utility.telecom");
        supply = out.register_part("Riser and grounding", "utility.conduit");
        tank = out.register_part("Distribution transformer", "utility.transformer");
        switchgear = out.register_part("Cutouts and arresters", "utility.switchgear");
        light = out.register_part("Mast and luminaire", "utility.streetlight");
        stay = out.register_part("Guy and anchor", "utility.guy");

        float fade = env.weathering;
        wood =
            finish("pole_treated_fir", B::WeatheredTimber,
                   lerp({.052f, .024f, .012f}, {.18f, .115f, .068f}, fade), .12f + fade * .15f, .78f, 0, false);
        shaft = steel ? zinc : concrete;
        if (timber)
            shaft = kind == "weathered_cedar"
                        ? finish("pole_bleached_cedar", B::WeatheredTimber, {.218f, .173f, .129f}, .315f, .85f)
                        : finish("pole_creosote", B::DarkPaintedWood,
                                 lerp({.023f, .013f, .008f}, {.111f, .068f, .042f}, fade), .09f + .14f * fade,
                                 .74f);
        glaze = finish("pole_iron_glaze", B::DefaultNeutral, {.078f, .021f, .012f}, .115f, .135f, .8f);
        ivory = finish("pole_gray_porcelain", B::DefaultNeutral, {.43f, .47f, .46f}, .51f, .19f, .67f);
        jacket = finish("pole_ethylene_jacket", B::DefaultNeutral, {.012f, .014f, .016f}, .028f, .55f);
        paint = finish("pole_tank_enamel", B::DefaultNeutral, {.328f, .381f, .375f}, .43f, .49f, .18f);
        alloy = finish("pole_aluminum", B::GalvanizedSteel, {.52f, .55f, .56f}, .54f, .34f);
        brass = finish("pole_aged_bronze", B::GalvanizedSteel, {.37f, .189f, .066f}, .42f, .47f);
        yellow = finish("pole_guard_hdpe", B::DefaultNeutral, {.85f, .52f, .012f}, .71f, .41f);
        snow = finish("pole_settled_snow", B::DefaultNeutral, {.84f, .87f, .93f}, .77f, .87f);
    }

    uint32_t prototype(Prototype p) {
        auto id = out.instances.size();
        out.instances.emplace_back().prototype_index = out.add_prototype(std::move(p));
        return id;
    }

    uint32_t prototype(Fabrication m) {
        Prototype p;
        p.name = m.name;
        p.meshes.push_back(std::move(m));
        return prototype(std::move(p));
    }

    Vec3 center(float z) const { return z * (Z + lean) + cross(Z, lean) * (1.84f * std::sin(z * .57f)); }

    float radius(float z) const { return lerpf(steel ? .143f : .174f, .094f, z / height); }

    static float facet(float angle) { return std::cos(kPi / 8) / std::cos(std::remainder(angle, kPi / 4)); }

    Vec3 skin(float z, Vec3 direction, float gap = 0) const {
        float r = radius(z);
        if (steel) r *= facet(std::atan2(direction.y, direction.x));
        return center(z) + direction * (r + gap);
    }

    float armOffset() const { return (steel ? facet(0) : 1) * radius(armZ) + .045f; }

    float pin(int i) const { return cables == 1 ? 0 : (reach - .179f) * (2.f * i / (cables - 1) - 1); }

    void fittings() {
        Fabrication bolt("Square plate, washer, nut and projecting stud", iron);
        bolt.box(Z * .003f, {.033f, .033f, .004f}, zinc, .0017f);
        bolt.rod(Z * .007f, Z * .011f, .021f, zinc);
        bolt.rod(Z * .011f, Z * .027f, .017f, zinc, 6);
        bolt.rod(Z * .027f, Z * .039f, .0095f, zinc, 16);
        for (int i = 0; i < 4; ++i)
            bolt.rod(Z * (.028f + i * .0025f), Z * (.029f + i * .0025f), .0103f, zinc);
        fastener = prototype(std::move(bolt));
    }

    void bolt(Vec3 at, Vec3 normal, float size = 1) {
        InstanceState state;
        float age = value_noise(at * 14 + offset) * env.weathering;
        state.tint_scale = lerp(Vec3(1), {.64f, .33f, .16f}, age);
        if (age > .62f) state.material_override = rust;
        out.instances[fastener].add(along(at, normal) * Mat4::scale(size), state);
    }

    void column() {
        int n = timber ? 352 : 128, rows = int(height * (timber ? 52 : 18));
        float top = armZ + .165f;
        auto m = geom_ops::make_cylinder(radius(-1.2f), radius(top), top + 1.2f, n, rows, shaft, pole);
        m.name = "Embedded distribution pole";
        auto finish = out.custom_materials.get(shaft).reflectance;
        Vec3 tint = finish.to_linear_srgb();
        float wear = env.weathering;
        // Former limbs leave oblique knots and deflect the surrounding fibers.
        struct Knot {
            Vec3 dir;
            float height, size;
        };
        std::vector<Knot> knots;
        for (int i = 0; timber && i < height * 2.2f; ++i) {
            Rng r(seed.child("whorl", i));
            knots.push_back({radial(i * 2.4f + r.range(-.34f, .34f)), .47f * i + r.range(.16f, .37f),
                             r.range(.009f, .024f)});
        }
        m.vertex_albedo.reserve(m.positions.size());
        for (size_t i = 0; i < m.positions.size(); ++i) {
            auto& p = m.positions[i];
            auto& a = m.attrs[i];
            float z = p.z - 1.2f;
            Vec3 d = normalize(Vec3{p.x, p.y, 0});
            float angle = std::atan2(d.y, d.x);
            Vec3 q = offset + d * 7 + Z * (z * .72f);
            float grain = fbm(q, 3);
            float split = 0, relief = 0;
            if (timber) {
                // Twist the entire grain field slightly with the log. Narrow V cuts
                // open selectively as the outer fibers dry and shrink.
                float fiber = angle + .031f * std::sin(1.28f * z + offset.x) + .035f * grain +
                              .012f * gradient_noise(q * 3.1f);
                float knot = 0;
                for (auto& scar : knots) {
                    if (std::abs(z - scar.height) > .19f) continue;
                    float x = dot(cross(scar.dir, d), Z) * radius(z) / scar.size;
                    float y = (z - scar.height) / scar.size;
                    if (std::abs(x) > 4 || dot(scar.dir, d) < 0) continue;
                    float dist = std::hypot(x + .13f * y, y * .62f);
                    fiber -= .107f * x * smoothstep(3.7f, .35f, dist);
                    knot = smoothstep(1.2f, .78f, dist);
                    grain -= .48f * knot + .24f * std::sin(12 * dist) * smoothstep(2.2f, 1, dist);
                }
                Vec3 ring = radial(fiber);
                float strength = value_noise(offset + ring * 14 + Z * z * .84f);
                float vein = std::abs(std::sin(fiber * 12 + 2.7f * gradient_noise(ring * 5 + offset)));
                split = smoothstep(.162f, .021f, vein) * smoothstep(.39f, .72f, strength);
                // A few checks propagate through several growth rings. Their
                // lips close again near the ends of the split.
                float check = std::remainder(angle + .42f + .057f * std::sin(z * 3 + offset.z) + .025f * grain,
                                             kTwoPi / 7);
                float opening = smoothstep(.18f, .64f, value_noise(offset + d * 3 + Z * z * 1.37f));
                opening = std::max(opening, .91f * smoothstep(1.49f, .54f, z) * smoothstep(.08f, .41f, z));
                split = std::max(split, smoothstep(.043f, .004f, std::abs(check)) * opening);
                float fine = gradient_noise(offset + ring * 61 + Z * z * 2);
                relief = .006f * grain + .00155f * fine - (.006f + .014f * wear) * split - .004f * knot;
                grain += .79f * fine + .35f * gradient_noise(q * 4.3f);
                grain -= .29f * smoothstep(.66f, .87f, value_noise(ring * 24 + offset + Z * z * 1.9f));
            } else if (steel) {
                relief = radius(z) * (facet(angle) - 1);
            } else {
                float seam = smoothstep(.034f, .007f, std::abs(d.x));
                relief = .0014f * grain + .0023f * seam;
                grain -= .43f * seam;
            }
            float end = smoothstep(0, .04f, std::min(top - z, z + 1.2f));
            p = center(z) + Vec3{p.x, p.y, 0} + d * (relief * end);
            float wick = smoothstep(.65f, .015f, z + grain * .33f);
            float ironStain = 0;
            for (float source : {armZ, armZ - .71f, tankZ - .16f, tankZ - .74f}) {
                if (!transformer && source < tankZ) continue;
                float drop = source - z;
                if (drop < 0 || drop > .58f) continue;
                float streak = std::abs(d.y + .12f * grain);
                ironStain = std::max(ironStain, smoothstep(.58f, .02f, drop) * smoothstep(.24f, .028f, streak));
            }
            float fire = env.burn_severity * smoothstep(5, .3f, z + grain);
            float gain = 1 + (timber ? 1.21f : .23f) * grain - .61f * wick - .98f * split;
            float stain = saturate(ironStain * wear * 1.45f);
            Vec3 rgb = lerp(tint * std::max(.092f, gain), {.138f, .043f, .012f}, stain);
            m.vertex_albedo.emplace_back(lerp(rgb, {.013f, .009f, .007f}, fire),
                                         lerpf(finish.nir_850nm() * std::max(.1f, gain), .022f, fire));
            a.height_above_ground = z;
            a.curvature = -split;
            a.ao = 1 - .89f * split;
            a.moisture = saturate(.52f * wick + env.moisture * (.23f + .56f * split));
            a.drip_factor = saturate(stain + split * .53f);
            a.wear = wear * (.15f + .54f * wick);
            a.sky_exposure = .52f + .33f * d.y;
        }
        geom_ops::compute_normals(m);
        for (int i = 0; i <= rows; ++i) {
            auto j = i * (n + 1);
            m.normals[j] = m.normals[j + n] = normalize(m.normals[j] + m.normals[j + n]);
        }
        geom_ops::compute_tangents(m);
        out.meshes.push_back(std::move(m));
        if (!timber) return;
        auto slivers = line("Lifted grain", pole, wood);
        for (int i = 0; i < 410; ++i) {
            Rng r(seed.child("splinter", i));
            float z = r.range(.025f, top - .27f), len = r.range(.04f, .25f);
            Vec3 dir = radial(r.uniform() * kTwoPi);
            float w = r.range(.0004f, .0016f) * wear;
            if (w > .0001f)
                slivers.add_strand({skin(z, dir, -.007f), skin(z + len * .6f, dir), skin(z + len, dir, w * 8)},
                                   {w, w * .84f, .00008f}, r.range(-1, 1));
        }
        if (!slivers.empty()) out.curves.push_back(std::move(slivers));
    }

    void poleHardware() {
        Fabrication m("Climbing irons and inspection discs", iron);
        for (int i = 0; steps && 3.15f + i * .38f < dataZ - .28f; ++i) {
            Vec3 d = radial(kPi + (i % 2 ? .91f : -.91f));
            Vec3 a = skin(3.15f + i * .38f, d), b = a + d * .17f;
            m.rod(a - d * .06f, b, .011f, zinc);
            m.rod(b - d * .008f, b + Z * .034f, .012f, zinc);
            bolt(a, d, .75f);
        }
        Rng r(seed.child("inspection"));
        for (int i = 0; i < 3; ++i) {
            Vec3 d = radial(-.48f + .35f * i);
            Vec3 a = skin(1.43f + r.range(-.009f, .009f), d);
            m.rod(a - d * .005f, a + d * .006f, .025f, i ? brass : alloy, i == 1 ? 8 : 36);
            m.rod(a + d * .006f, a + d * .009f, .0048f, rust);
        }
        Vec3 d = radial(-.34f), side = cross(Z, d);
        Vec3 label = skin(1.65f, d, .004f);
        m.box(label, {.006f, .045f, .128f}, jacket, .004f, Mat4::rotation_z(-.34f));
        constexpr int digits[] = {63, 6, 91, 79, 102, 109, 125, 7, 127, 111};
        for (int i = 0; i < 4; ++i) {
            int mask = digits[r.range_int(0, 9)];
            Vec3 p = label + d * .007f + Z * (.084f - i * .056f);
            constexpr Vec2 nodes[] = {{-1, 2}, {1, 2}, {1, 0}, {1, -2}, {-1, -2}, {-1, 0}, {-1, 2}};
            for (int k = 0; k < 7; ++k) {
                if (!(mask & (1 << k))) continue;
                auto point = [&](Vec2 q) { return p + side * (q.x * .012f) + Z * (q.y * .010f); };
                m.bar(point(nodes[k == 6 ? 5 : k]), point(nodes[k == 6 ? 2 : k + 1]), d, .004f, .001f, alloy);
            }
        }
        for (float s : sides)
            bolt(label + Z * (.116f * s) + d * .006f, d, .24f);
        out.meshes.push_back(std::move(m));
    }

    void riser() {
        Fabrication m("Service entrance, clamps and protective molding", supply);
        auto ground = line("Bonding conductor", supply, brass);
        Vec3 d = radial(-1.06f), u = cross(Z, d), earth = radial(.51f);
        float head = triplexZ - .165f;
        std::vector<Vec3> points;
        for (float z = -.36f; z < armZ; z += .21f)
            points.push_back(skin(z, earth, .007f));
        route(ground, .005f, points);
        out.curves.push_back(std::move(ground));
        for (float z = -.45f; z < armZ; z += .55f) {
            float end = std::min(z + .55f, armZ);
            if (z < head) m.rod(skin(z, d, .045f), skin(std::min(end, head), d, .045f), .038f, zinc, 32);
            if (z < 2.85f) m.bar(skin(z, earth, .013f), skin(end, earth, .013f), earth, .031f, .012f);
            Vec3 e = skin(end, earth, .016f);
            m.bar(e - cross(Z, earth) * .021f, e + cross(Z, earth) * .021f, earth, .009f, .006f);
            for (float s : sides) {
                Vec3 a = e + cross(Z, earth) * (.019f * s);
                m.rod(a, a - earth * .03f, .0035f, zinc, 8);
            }
        }
        for (float z = .28f; z < head; z += 1.24f) {
            Vec3 p = skin(z, d, .045f);
            for (float s : sides) {
                Vec3 a = p + u * (.058f * s) - d * .049f;
                m.bar(a, p + u * (.04f * s), Z, .008f, .032f);
                m.bar(a, a + u * (.035f * s), Z, .008f, .032f);
                bolt(a + u * (.016f * s), d, .48f);
                for (int i = 0; i < 10; ++i) {
                    auto pad = [&](int k) { return p + radial(-1.06f + s * k * kHalfPi / 10) * .04f; };
                    m.bar(pad(i), pad(i + 1), Z, .006f, .033f);
                }
            }
        }
        for (float z = 1.04f; z < head; z += 3.05f)
            m.rod(skin(z, d, .045f), skin(z + .086f, d, .045f), .046f, zinc, 36);
        Vec3 p = skin(head, d, .045f);
        auto hood = line("Weatherhead bend", supply, alloy);
        hood.add_strand(
            {p - Z * .06f, p, p + Z * .14f, p + Z * .15f + d * .10f, p + d * .126f + Z * .06f, p + d * .127f},
            {.042f, .043f, .049f, .058f, .064f, .064f});
        out.curves.push_back(std::move(hood));
        m.rod(p + d * .125f + Z * .071f, p + d * .125f + Z * .034f, .066f, alloy);
        m.rod(p + d * .125f + Z * .034f, p + d * .125f + Z * .027f, .057f, jacket);
        auto drops = line("Weatherhead service loops", supply, jacket);
        for (int i = -1; i <= 1; ++i) {
            Vec3 a = p + d * .125f + u * (.025f * i);
            route(drops, .009f,
                  {a + Z * .04f, a - Z * .27f, a + d * .19f - Z * (.34f + i * .054f), a + d * .28f + Z * .12f,
                   triplex(.35f + i * .12f)});
        }
        out.curves.push_back(std::move(drops));
        out.meshes.push_back(std::move(m));
    }

    void timberArm(Vec3 c) {
        // A nominal 3 3/4 by 5 3/4 inch blank, planed along Y. The material
        // library's vertical wood grain would run across these faces.
        auto m = geom_ops::make_box({.048f, reach, .073f}, wood, arms, 56);
        m.name = "Sawn crossarm";
        auto base = out.custom_materials.get(wood).reflectance;
        for (size_t i = 0; i < m.positions.size(); ++i) {
            auto& p = m.positions[i];
            Vec3 q = p * Vec3{134, 3, 158} + offset + X * c.x * 9;
            float grain = fbm(q, 3);
            float edge = std::max(0.f, std::abs(p.x) + std::abs(p.z) - .1146f);
            float chamfer = edge * .5f;
            p.x -= std::copysign(chamfer, p.x);
            p.z -= std::copysign(chamfer, p.z);
            float dist = std::min(std::abs(p.y), std::abs(std::abs(p.y) - reach * .69f));
            float stain = smoothstep(.052f, .008f, dist + .019f * grain) * smoothstep(.016f, -.057f, p.z);
            auto& a = m.attrs[i];
            a.drip_factor = env.weathering * stain;
            a.sky_exposure = .54f + 4 * p.z;
            a.color_jitter = grain + chamfer * 84;
            float gain = 1 + 1.32f * grain + .26f * env.weathering * a.sky_exposure;
            Vec3 rgb = lerp(base.to_linear_srgb() * gain, {.133f, .033f, .011f}, a.drip_factor);
            m.vertex_albedo.emplace_back(rgb, base.nir_850nm() * gain);
            p += c;
        }
        geom_ops::compute_normals(m);
        geom_ops::compute_tangents(m);
        out.meshes.push_back(std::move(m));
    }

    void rack() {
        Fabrication m("Braced crossarms", arms);
        Fabrication pinset("Tie-top pin assembly", ceramic);
        pinset.rod(-Z * .086f, Z * .184f, .014f, zinc);
        pinset.rod(Z * .073f, Z * .087f, .036f, zinc);
        pinset.rod(Z * .088f, Z * .18f, .022f, zinc, 24, .015f);
        pinset.porcelain(Z * .147f, Z, 3, .052f, .092f, glaze);
        pinset.rod(Z * .327f, Z * .342f, .054f, glaze, 40, .059f);
        pinset.rod(Z * .342f, Z * .365f, .059f, glaze, 40, .047f);
        pinset.rod(Z * .365f, Z * .377f, .047f, glaze, 40, .036f);
        auto pins = prototype(std::move(pinset));
        auto ties = line("Preformed pin ties", primary, alloy);
        Vec3 o = center(armZ);
        float dx = armOffset();
        for (float s : sides) {
            if (s < 0 && !paired) continue;
            Vec3 c = o + X * (s * dx);
            if (timber)
                timberArm(c);
            else
                m.box(c, {.048f, reach, .073f}, zinc, .0064f);
            if (env.snow_load > .01f) {
                float h = env.snow_load * .039f;
                m.box(c + Z * (.071f + h * .5f), {.051f, reach, h * .5f}, snow, .012f);
            }
            Vec3 low = skin(armZ - .71f, X * s, .004f);
            for (float t : sides) {
                Vec3 end = c + Y * (t * reach * .69f) + X * (s * .054f);
                Vec3 v = normalize(end - low);
                m.bar(low - v * .034f, end + v * .041f, X, .051f, .011f);
                m.rod(end - X * (s * .119f), end, .01f, zinc);
                bolt(end + X * (s * .005f), X * s);
                bolt(end - X * (s * .102f), -X * s, .83f);
            }
            bolt(low + X * (s * .007f), X * s);
            bolt(c + X * (s * .048f), X * s);
            for (int i = 0; i < cables; ++i) {
                Vec3 a = c + Y * pin(i);
                out.instances[pins].add(Mat4::translation(a));
                bolt(a - Z * .073f, -Z, .78f);
                for (float t : sides)
                    route(ties, .0035f,
                          {a - X * .105f + Z * .386f, a - X * .051f + Y * (t * .061f) + Z * .33f,
                           a + Y * (t * .069f) + Z * .319f, a + X * .051f + Y * (t * .061f) + Z * .33f,
                           a + X * .105f + Z * .386f});
            }
        }
        for (float z : {armZ, armZ - .71f}) {
            float x = z == armZ ? dx + .048f : radius(z);
            m.rod(skin(z, -X, paired ? x - radius(z) : 0), center(z) + X * x, .012f, zinc);
            if (!paired) bolt(skin(z, -X), -X);
        }
        // An outboard strain string dead-ends the first phase. The slack
        // jumper rises to the pin groove, independent of span tension.
        Vec3 end = o + X * (dx + .048f) + Y * pin(0);
        Fabrication bell("Clevis and suspension bells", ceramic);
        bell.rod(end, end + X * .095f, .017f, zinc);
        bolt(end, X, .82f);
        for (int k = 0; k < 2; ++k) {
            Vec3 a = end + X * (.085f + k * .142f);
            bell.porcelain(a, X, 1, .058f, .104f, glaze);
            bell.rod(a + X * .065f, a + X * .108f, .044f, zinc, 28, .032f);
            bell.rod(a + X * .108f, a + X * .15f, .015f, zinc);
        }
        bell.rod(end + X * .369f, end + X * .524f, .023f, alloy, 8, .014f);
        out.meshes.push_back(std::move(bell));
        out.meshes.push_back(std::move(m));
        out.curves.push_back(std::move(ties));
        auto wire = line("Bare aluminum primaries", primary, alloy);
        auto jump = line("Dead-end bypass", primary, jacket);
        route(jump, .009f,
              {end + X * .42f, end + X * .48f + Z * .32f, end + X * .27f + Z * .45f,
               end - X * .046f + Z * .385f});
        for (int i = 0; i < cables; ++i) {
            Vec3 a = o + Y * pin(i) + Z * .385f;
            route(wire, .0086f, {a - X * dx, a + X * dx});
            float sag = tension(i);
            for (float s : sides) {
                Vec3 start = i == 0 && s > 0 ? end + X * .49f : a + X * (s * dx);
                route(wire, .0086f, spanPoints(start, s, sag));
            }
        }
        out.curves.push_back(std::move(wire));
        out.curves.push_back(std::move(jump));
    }

    float tension(int i) const { return Rng(seed.child("tension", i)).range(.031f, .041f); }

    // Each stub runs to midspan, where the tangent levels off. Evaluate
    // fittings and strands on the same parabola, even on short spans.
    Vec3 onSpan(Vec3 start, float x, float sag) const {
        float run = span - std::copysign(1.f, x) * (start.x - center(armZ).x);
        // Limit droop on long stubs so the lowest service stays above grade.
        sag = std::min(sag, (dataZ - 2.f) / span);
        return start + X * x - Z * (sag * std::abs(x) * (2 - std::abs(x) / run));
    }

    Vec3 triplex(float x) const { return onSpan(skin(triplexZ, -Y, .108f), x, .054f); }

    std::vector<Vec3> spanPoints(Vec3 start, float side, float sag, float twist = 0, float phase = 0,
                                 float pitch = .29f) const {
        float run = span - side * (start.x - center(armZ).x);
        int n = twist ? int(std::ceil(run * 10 / pitch)) : 10;
        std::vector<Vec3> result;
        for (int i = 0; i <= n; ++i) {
            float t = float(i) / n, x = side * run * t;
            float a = phase + kTwoPi * x / pitch;
            Vec3 roll = (Y * std::cos(a) + Z * std::sin(a)) * twist;
            result.push_back(onSpan(start, x, sag) + roll);
        }
        return result;
    }

    void service() {
        Fabrication hardware("Messenger clamps and splice closure", telecom);
        auto neutral = line("Multi-grounded neutral", secondary, alloy);
        auto insulated = line("Service triplex", secondary, jacket);
        auto fiber = line("Fiber and messenger", telecom, jacket);
        auto lash = line("Stainless spiral lashing", telecom, zinc);
        Vec3 n = skin(neutralZ, Y, .102f), t = skin(triplexZ, -Y, .108f), f = skin(dataZ, -Y, .09f);
        for (Vec3 p : {n, t, f}) {
            Vec3 d = p.y > center(p.z).y ? Y : -Y;
            Vec3 seat = skin(p.z, d);
            hardware.rod(seat - d * .046f, p, .019f, zinc);
            hardware.box(p, {.058f, .03f, .032f}, zinc, .005f);
            bolt(p + d * .03f, d, .69f);
        }
        for (float s : sides) {
            route(neutral, .0075f, spanPoints(n, s, .046f));
            for (int i = 0; i < 3; ++i)
                route(i == 0 ? neutral : insulated, .0088f, spanPoints(t, s, .054f, .0107f, kTwoPi * i / 3));
            route(fiber, .016f, spanPoints(f, s, .066f));
            route(fiber, .007f, spanPoints(f + Z * .021f, s, .066f));
            route(lash, .0017f, spanPoints(f + Z * .005f, s, .066f, .023f, 0, .32f));
        }
        Vec3 c = f + X * .59f - Z * .237f;
        hardware.rod(c - X * .292f, c + X * .27f, .09f, jacket, 40);
        hardware.rod(c + X * .27f, c + X * .335f, .09f, jacket, 40, .047f);
        for (int i = -4; i <= 4; ++i) {
            Vec3 p = c + X * (i * .064f);
            hardware.rod(p - X * .006f, p + X * .006f, .097f, i % 3 ? jacket : zinc, 32);
        }
        for (float s : sides) {
            Vec3 p = c + X * (s * .192f);
            Vec3 clip = onSpan(f, .59f + s * .192f, .066f);
            hardware.bar(p, clip, Y, .026f, .008f);
            hardware.box(clip, {.031f, .023f, .025f}, zinc);
            route(fiber, .011f,
                  {c - X * .28f + Z * (s * .032f), c - X * .51f + Z * (s * .056f), f - X * .26f - Z * .42f,
                   f - X * .56f - Z * .07f, onSpan(f, -.74f, .066f)});
        }
        out.meshes.push_back(std::move(hardware));
        for (auto* set : {&neutral, &insulated, &fiber, &lash})
            out.curves.push_back(std::move(*set));
    }

    void distribution() {
        Vec3 lid = center(tankZ) + X * .541f;
        Fabrication m("Oil tank, hanger channels and rolled cover", tank);
        for (float drop : {.16f, .74f}) {
            Vec3 a = center(tankZ - drop), b = lid - Z * drop - X * .286f;
            m.rod(a - X * .158f, b, .013f, zinc);
            bolt(skin(a.z, -X), -X);
            m.box(a + X * .124f, {.026f, .119f, .071f}, zinc);
            for (float s : sides) {
                m.bar(a + X * .115f + Y * (s * .084f), b + Y * (s * .084f), Y, .112f, .012f);
                bolt(a + X * .181f + Y * (s * .09f), Y * s, .69f);
            }
        }
        auto body = geom_ops::make_cylinder(.314f, .314f, .882f, 168, 62, paint, tank);
        auto coating = out.custom_materials.get(paint).reflectance;
        for (size_t i = 0; i < body.positions.size(); ++i) {
            auto& p = body.positions[i];
            Vec3 d = normalize(Vec3{p.x, p.y, 0});
            float drop = .882f - p.z;
            float run = gradient_noise(offset + d * 23 + Z * drop * 2);
            float path = std::abs(std::sin(std::atan2(d.y, d.x) * 6 + run * .12f));
            float bracket = smoothstep(.095f, .012f, std::abs(std::abs(d.y) - .27f + .034f * run));
            float runoff = smoothstep(.66f, .17f, drop) * smoothstep(.12f, .19f, drop);
            float stain = env.weathering * std::max(smoothstep(.31f, .02f, path) * smoothstep(.6f, .01f, drop),
                                                    d.x < 0 ? bracket * runoff : 0.f);
            float drip = saturate(stain + .24f * run + .26f * smoothstep(.12f, 0, p.z));
            body.attrs[i].drip_factor = drip;
            body.attrs[i].color_jitter = run - .54f * drip;
            body.attrs[i].wear = env.weathering * drip;
            body.vertex_albedo.emplace_back(lerp(coating.to_linear_srgb(), {.217f, .079f, .019f}, stain),
                                            .43f - .24f * stain);
            p += lid - Z * .925f;
        }
        body.name = "Streaked transformer enamel";
        out.meshes.push_back(std::move(body));
        m.rod(lid - Z * .064f, lid - Z * .045f, .333f, jacket, 96);
        m.rod(lid - Z * .046f, lid - Z * .021f, .345f, paint, 96);
        m.rod(lid - Z * .021f, lid, .338f, paint, 96, .275f);
        m.rod(lid - Z * .936f, lid - Z * .907f, .325f, paint, 96);
        m.rod(lid - Z * .949f, lid - Z * .936f, .31f, paint, 96, .324f);
        if (env.snow_load > .01f)
            m.rod(lid - Z * .01f, lid + Z * (env.snow_load * .06f), .316f, snow, 80, .26f);
        for (int i = 0; i < 12; ++i) {
            Vec3 d = radial(i * kTwoPi / 12);
            m.box(lid + d * .329f - Z * .057f, {.017f, .017f, .035f}, zinc, .004f,
                  Mat4::rotation_z(i * kTwoPi / 12));
            bolt(lid + d * .347f - Z * .055f, d, .38f);
        }
        Fabrication fin("Pressed cooling panel", tank);
        fin.box({.053f, 0, 0}, {.064f, .009f, .309f}, paint, .008f);
        fin.box({.052f, 0, 0}, {.053f, .012f, .278f}, paint, .009f);
        for (float s : sides)
            fin.rod(Z * (s * .255f) - X * .025f, Z * (s * .255f) + X * .078f, .018f, paint);
        auto radiator = prototype(std::move(fin));
        for (float s : sides) {
            for (int j = 0; j < 9; ++j) {
                float angle = s * (1.07f + j * .125f);
                out.instances[radiator].add(Mat4::translation(lid + radial(angle) * .311f - Z * .515f) *
                                            Mat4::rotation_z(angle));
            }
            Vec3 lug = lid + Y * (s * .33f) - Z * .14f;
            m.box(lug, {.046f, .021f, .05f}, paint, .006f);
            m.rod(lug - X * .04f, lug + X * .04f, .016f, zinc);
            geom_ops::append_mesh(m, geom_ops::make_hollow_cylinder(.029f, .045f, .021f, 32, 1, paint, tank),
                                  along(lug - Y * .01f + Z * .069f, Y));
        }
        Vec3 plate = lid + X * .315f - Z * .608f;
        m.box(plate, {.006f, .094f, .068f}, zinc);
        m.box(plate + X * .007f, {.002f, .084f, .057f}, jacket, .001f);
        for (float s : sides)
            for (float t : sides)
                bolt(plate + X * .008f + Y * (.087f * s) + Z * (.061f * t), X, .14f);
        for (int i = 0; i < 11; ++i) {
            float w = i % 3 ? .071f : .046f;
            m.box(plate + X * .009f + Z * (.043f - .0086f * i) - Y * (.071f - w), {.0006f, w, .0015f}, alloy,
                  0);
        }
        Vec3 drain = lid + X * .305f - Z * .841f;
        m.rod(drain, drain + X * .075f, .022f, brass, 8);
        m.rod(drain + X * .056f, drain + X * .086f, .027f, zinc, 6);
        auto leads = line("Secondary drip loops", secondary, jacket);
        for (int i = -1; i <= 1; ++i) {
            Vec3 d = radial(i * .484f), p = lid + d * .302f - Z * .294f;
            m.rod(p, p + d * .032f, .063f, zinc);
            m.porcelain(p + d * .024f, d, 2, .032f, .051f, ivory);
            m.rod(p + d * .103f, p + d * .155f, .019f, brass, 6);
            Vec3 start = p + d * .14f;
            Vec3 end = triplex(1.05f + i * .118f);
            route(leads, .011f,
                  {start, start + d * .118f, start + d * .18f - Z * .28f,
                   end + Y * (.33f + i * .12f) - Z * (.327f + i * .086f), end - X * .118f - Z * .168f, end});
            m.rod(end - X * .04f, end + X * .043f, .024f, jacket);
        }
        out.curves.push_back(std::move(leads));
        out.meshes.push_back(std::move(m));
        protection(lid);
    }

    void protection(Vec3 lid) {
        Fabrication m("Bushings, surge arresters and drop-out fuses", switchgear);
        auto jumpers = line("Primary taps and bushing jumpers", primary, jacket);
        auto bond = line("Arrester bonds", supply, brass);
        Vec3 rack = center(tankZ + .38f) + X * .151f;
        m.box(rack, {.046f, .774f, .046f}, zinc, .005f);
        bolt(rack + X * .046f, X);
        for (float s : sides) {
            Vec3 d = normalize(Z + Y * (s * .205f));
            Vec3 p = lid + X * .036f + Y * (s * .172f);
            m.rod(p - Z * .021f, p + d * .031f, .081f, zinc, 36);
            m.rod(p + d * .03f, p + d * .045f, .064f, jacket);
            m.porcelain(p + d * .04f, d, 5, .049f, .069f, glaze);
            m.rod(p + d * .301f, p + d * .361f, .029f, alloy, 8);
            Vec3 terminal = p + d * .35f;
            m.rod(terminal - X * .043f, terminal + X * .05f, .016f, brass, 8);
            Vec3 a = rack + Y * (s * .686f);
            Vec3 lean = normalize(Z + X * .28f);
            Vec3 foot = a + X * .093f - lean * .204f;
            m.bar(a, a + X * .124f, Y, .066f, .019f);
            m.porcelain(foot, lean, 7, .054f, .057f, ivory);
            Vec3 hinge = foot + X * .163f, latch = foot + lean * .423f + X * .177f;
            for (int i = 0; i < 2; ++i) {
                Vec3 b = i ? latch : hinge;
                m.bar(foot + lean * (i * .42f), b, Y, .038f, .037f);
                m.rod(b - Y * .042f, b + Y * .042f, .021f, brass);
                m.box(b, {.033f, .03f, .038f}, zinc);
                bolt(b + Y * (s * .042f), Y * s, .58f);
            }
            m.rod(hinge, latch, .02f, glaze);
            m.rod(hinge, lerp(hinge, latch, .153f), .025f, brass);
            m.rod(lerp(hinge, latch, .86f), latch, .023f, zinc);
            Vec3 eye = latch + X * .062f;
            geom_ops::append_mesh(m,
                                  geom_ops::make_hollow_cylinder(.026f, .035f, .012f, 24, 1, brass, switchgear),
                                  along(eye - Y * .006f, Y));
            Vec3 base = a - Y * (s * .23f) - Z * .113f;
            m.rod(base, base + Z * .128f, .025f, zinc);
            m.porcelain(base + Z * .127f, Z, 6, .041f, .051f, ivory);
            m.rod(base + Z * .384f, base + Z * .436f, .018f, brass);
            route(bond, .005f,
                  {base, base - Z * .24f, lid + Y * (s * .365f) - Z * .32f, lid + Y * (s * .326f) - Z * .14f});
            route(jumpers, .0085f,
                  {hinge, hinge + Y * (s * .072f) + X * .226f - Z * .225f,
                   terminal + X * .356f + Y * (s * .15f) - Z * .192f, terminal + X * .147f + Z * .138f,
                   terminal});
            route(jumpers, .007f,
                  {base + Z * .421f, base + Z * .57f + X * .214f, terminal + Z * .19f, terminal});
            Vec3 tap = center(armZ) + Y * pin(s < 0 ? 0 : cables - 1) + Z * .385f;
            // A one-phase pot returns to the lower neutral.
            if (s > 0 && cables == 1) {
                tap = onSpan(skin(neutralZ, Y, .102f), .44f, .046f);
                route(jumpers, .008f,
                      {tap, tap + Y * .42f, latch + Y * .31f - Z * .12f, latch + Z * .1f, latch});
            } else {
                float dx = armOffset();
                tap = onSpan(tap + X * (s * dx), s * .31f, tension(s < 0 ? 0 : cables - 1));
                route(jumpers, .009f,
                      {tap, tap + Y * (s * .212f) - Z * .036f, latch + Y * (s * .56f) + Z * .37f,
                       latch + Z * .196f, latch});
            }
            m.rod(tap - X * .058f, tap + X * .058f, .018f, alloy, 8);
            bolt(tap + Z * .011f, Z, .53f);
        }
        out.meshes.push_back(std::move(m));
        out.curves.push_back(std::move(jumpers));
        out.curves.push_back(std::move(bond));
    }

    void streetlight() {
        Fabrication m("Trussed mast and die-cast luminaire", light);
        float z = height - 3.96f;
        Vec3 root = skin(z, Y, .018f);
        m.box(root - Z * .213f, {.082f, .033f, .319f}, zinc, .007f);
        for (float h : {.044f, -.471f}) {
            Vec3 a = root + Z * h;
            bolt(a + Y * .033f, Y);
            m.rod(a, skin(z + h, -Y), .013f, zinc);
            bolt(skin(z + h, -Y), -Y);
        }
        auto mast = line("Swept galvanized mast", light, zinc);
        Vec3 nose = root + Y * 3.19f + Z * .994f;
        mast.add_strand({root - Y * .06f, root, root + Y * .57f + Z * .417f, root + Y * 1.22f + Z * .815f,
                         root + Y * 1.84f + Z * .956f, nose - Y * .62f, nose, nose + Y * .18f},
                        {.056f, .056f, .049f, .043f, .039f, .035f, .031f, .031f});
        out.curves.push_back(std::move(mast));
        Vec3 lower = root - Z * .436f, high = root + Y * 1.86f + Z * .94f;
        m.rod(lower, high, .022f, zinc);
        m.rod(lerp(lower, high, .46f), root + Y * .87f + Z * .604f, .013f, zinc);
        m.rod(high - Y * .083f - Z * .01f, high + Y * .091f + Z * .014f, .047f, zinc);
        m.rod(nose - Y * .056f, nose + Y * .141f, .049f, alloy, 32);
        // Sections are measured along the spigot. A rolled flange separates
        // the domed casting from the shallow hinged optical door.
        constexpr Vec3 sections[] = {{-.019f, .037f, .039f}, {0, .072f, .059f},     {.1f, .122f, .083f},
                                     {.27f, .177f, .102f},   {.47f, .184f, .093f},  {.59f, .164f, .073f},
                                     {.67f, .122f, .052f},   {.707f, .059f, .034f}, {.716f, .002f, .005f}};
        m.loft(alloy, 48, std::size(sections), [&](int j, float a) {
            auto [y, w, h] = sections[j];
            float v = -std::sin(a);
            return nose + Vec3{w * std::cos(a), y, v > 0 ? h * v : .042f * v};
        });
        Vec3 optic = nose + Y * .431f - Z * .044f;
        for (int i = 0; i < 4; ++i) {
            Vec3 p = optic - Z * (i * .009f);
            Vec3 scale{.167f - i * .005f, .255f - i * .008f, 1};
            auto rim = geom_ops::make_cylinder(1, 1, .009f, 64, 1, i == 1 ? jacket : alloy, light);
            geom_ops::append_mesh(m, rim, Mat4::translation(p) * Mat4::scale(scale));
        }
        m.loft(mat_id(B::ArchitecturalGlass), 64, 13, [&](int j, float a) {
            float v = .008f + j * 1.56f / 12;
            return optic + radial(a) * Vec3{.141f, .215f, 0} * std::sin(v) - Z * (.024f + .054f * std::cos(v));
        });
        for (int i = -2; i <= 2; ++i)
            for (int j = -3; j <= 3; ++j) {
                if (i * i + j * j > 11) continue;
                Vec3 p = optic + X * (i * .044f) + Y * (j * .052f);
                m.rod(p - Z * .027f, p - Z * .041f, .018f, ivory, 16, .012f);
            }
        for (int i = -6; i <= 6; ++i)
            m.box(nose + Y * .39f + X * (i * .021f) + Z * (.075f - i * i * .00089f),
                  {.003f, .163f - i * i * .0015f, .035f}, alloy, .002f);
        Vec3 photocell = nose + Y * .129f + Z * .07f;
        m.rod(photocell, photocell + Z * .025f, .047f, jacket);
        m.rod(photocell + Z * .025f, photocell + Z * .077f, .043f, paint, 36, .037f);
        m.rod(photocell + Z * .077f, photocell + Z * .086f, .04f, ivory);
        if (env.snow_load > .01f)
            m.box(nose + Y * .385f + Z * (.089f + env.snow_load * .023f), {.119f, .18f, .03f * env.snow_load},
                  snow, .026f);
        auto feed = line("Luminaire feed", light, jacket);
        route(feed, .006f,
              {root, root + X * .262f - Z * .157f, skin(triplexZ, -Y, .108f) + X * .42f - Z * .36f,
               triplex(.45f)});
        out.curves.push_back(std::move(feed));
        out.meshes.push_back(std::move(m));
    }

    void downGuy() {
        Fabrication m("Thimble, strain insulator and helical anchor", stay);
        Vec3 anchor{-3.62f, -.745f, 0}, attachment = skin(armZ - .907f, -X, .018f);
        Vec3 d = normalize(attachment - anchor);
        auto p = [&](float h) { return anchor + d * h; };
        bolt(attachment, -X, 1.25f);
        m.rod(attachment, attachment - d * .104f, .025f, zinc);
        m.rod(p(-1.16f), p(.253f), .016f, zinc);
        auto wire = line("Galvanized guy and preformed grip", stay, zinc);
        Vec3 body = lerp(anchor, attachment, .671f);
        m.porcelain(body, d, 3, .056f, .062f, glaze);
        for (Vec3 a : {body, body + d * .196f})
            m.rod(a - d * .024f, a + d * .024f, .032f, zinc);
        route(wire, .008f, {p(.232f), body});
        route(wire, .008f, {body + d * .18f, attachment});
        m.rod(p(.334f), p(2.614f), .039f, yellow, 32, .033f);
        for (float h : {.36f, 2.59f}) {
            m.rod(p(h - .022f), p(h + .022f), h < 1 ? .041f : .036f, yellow);
            m.rod(p(h - .009f), p(h + .009f), h < 1 ? .042f : .037f, zinc);
        }
        for (float h : {2.71f, 2.81f, 2.93f})
            m.rod(p(h), p(h + .047f), .014f, zinc, 8);
        geom_ops::append_mesh(m, geom_ops::make_hollow_cylinder(.025f, .041f, .022f, 32, 1, zinc, stay),
                              along(p(.264f) - Y * .011f, Y));
        route(wire, .006f, {p(.42f), p(.24f) + X * .042f, p(.196f), p(.24f) - X * .042f, p(.42f)});
        auto frame = along(p(-1.1f), d);
        for (int i = 0; i < 50; ++i) {
            auto tooth = [&](int j) {
                return frame.transform_point(radial(j * kTwoPi / 32) * .061f + Z * (.002f * j));
            };
            m.bar(tooth(i), tooth(i + 1), d, .11f, .009f);
        }
        out.curves.push_back(std::move(wire));
        out.meshes.push_back(std::move(m));
    }

    void verge() {
        PartId paving = out.register_part("Curb and walkway", "road.sidewalk");
        PartId gravel = out.register_part("Crushed aggregate", "terrain.rock");
        PartId weed = out.register_part("Verge grasses", "vegetation.grass");
        PartId leaf = out.register_part("Leaf litter", "vegetation.litter");
        auto& h = out.terrain_hint;
        h.patch_radius = 23;
        h.slope_deg = 0;
        h.relief_amplitude = .024f;
        h.accent_radius = 7;
        h.preferred_target_z = height * .51f;
        h.preferred_camera_dist = height * 1.8f;
        CutoutVolume pad;
        pad.half_extents = {21, 5.6f, .2f};
        pad.blend_width = .55f;
        pad.surface_material = mat_id(B::SierraSoil);
        out.cutouts.push_back(pad);
        pad.center = {0, 5.84f, 0};
        pad.half_extents = {21, 5, .2f};
        pad.target_z = -.119f;
        pad.blend_width = .09f;
        pad.surface_material = mat_id(B::AsphaltWeathered);
        out.cutouts.push_back(pad);
        Fabrication slabs("Jointed walk, curb and gutter pan", paving);
        for (int i = -13; i <= 13; ++i) {
            Rng pour(seed.child("pour", i + 13));
            float drop = pour.range(-.005f, .004f) * env.weathering;
            float x = i * 1.524f + .342f;
            slabs.box({x, -2.056f, -.051f + drop}, {.758f, .758f, .081f}, concrete, .009f);
            slabs.box({x, .766f, -.081f + drop}, {.76f, .117f, .124f}, concrete, .019f);
            slabs.box({x, 1.065f, -.168f}, {.76f, .202f, .064f}, concrete, .006f);
            slabs.box({x, 10.88f, -.083f + drop}, {.76f, .157f, .126f}, concrete, .016f);
            slabs.box({x, 10.535f, -.168f}, {.76f, .202f, .064f}, concrete, .006f);
        }
        for (size_t i = 0; i < slabs.positions.size(); ++i) {
            Vec3 p = slabs.positions[i];
            auto& a = slabs.attrs[i];
            a.height_above_ground = p.z;
            a.drip_factor = env.weathering * value_noise(offset + p * 3.4f);
            a.moisture = .46f * env.moisture + .19f * smoothstep(.023f, -.067f, p.z);
            a.color_jitter = gradient_noise(offset + p * 2) - a.drip_factor;
            a.wear = env.weathering * (.35f + .6f * a.drip_factor);
        }
        out.meshes.push_back(std::move(slabs));
        uint32_t rock = out.instances.size();
        for (int i = 0; i < 10; ++i) {
            RockOptions opt;
            opt.part = gravel;
            opt.subdivisions = i < 5 ? 1 : 2;
            opt.fracture_strength = .41f;
            Prototype clast;
            clast.name = "Broken aggregate";
            clast.meshes.push_back(geom_ops::make_displaced_rock(seed.child("chip", i), Vec3(1), opt));
            prototype(std::move(clast));
        }
        for (int i = 0; i < 8800; ++i) {
            Rng r(seed.child("aggregate", i));
            Vec2 xy = r.disk() * .75f;
            if (i > 2280) xy = {r.range(-10, 10), r.range(-1.3f, .65f)};
            float k = r.uniform();
            float size = .004f + .038f * k * k * k;
            if (length(xy) < .16f || xy.y > .65f) continue;
            InstanceState state;
            if (r.chance(.41f)) state.material_override = mat_id(B::GravelRoad);
            state.tint_scale = Vec3(r.range(.32f, 1.13f)) * Vec3{1, .96f, .88f};
            auto xf = Mat4::translation({xy.x, xy.y, size * .092f}) * Mat4::rotation_z(r.uniform() * kTwoPi) *
                      Mat4::rotation_x(r.range(-.37f, .37f)) *
                      Mat4::scale({size, size * r.range(.45f, 1), size * .55f});
            out.instances[rock + r.range_int(0, 9)].add(xf, state);
        }
        uint32_t grass = out.instances.size();
        for (int i = 0; i < 10; ++i) {
            Prototype tuft;
            tuft.name = "Volunteer grass";
            auto live = line("Blades", weed, mat_id(B::LiveGrass));
            auto dry = line("Straw", weed, mat_id(B::DryGrass));
            live.type = dry.type = CurveSet::CurveType::FlatLinear;
            for (int j = 0; j < 67; ++j) {
                Rng r(seed.child("tuft", i).child("blade", j));
                Vec2 v = r.disk();
                Vec3 d{v.x, v.y, 0};
                float height = r.range(.076f, .273f), width = r.range(.0009f, .0027f);
                float bend = r.range(.41f, .98f) * dot(d, d);
                auto at = [&](float t) {
                    return d * (.044f + height * t * t * .83f) + Z * (height * t * (1 - bend * t * t)) +
                           X * (.017f * t * t);
                };
                auto& set = r.chance(.09f + i * .082f) ? dry : live;
                set.add_strand({at(0), at(.34f), at(.68f), at(.86f), at(1)},
                               {width, width, width * .81f, width * .49f, .00007f}, r.range(-1, 1));
            }
            for (int j = 0; j < i; ++j) {
                Rng r(seed.child("tuft", i).child("seedhead", j));
                Vec3 tip = radial(r.uniform() * kTwoPi) * r.range(.03f, .17f) + Z * r.range(.18f, .39f);
                Vec3 stalk = normalize(tip);
                dry.add_strand({{}, tip * .42f - X * .023f, tip, tip + stalk * .024f, tip + stalk * .051f},
                               {.0011f, .0008f, .00055f, .0035f, .00015f});
            }
            tuft.curves.push_back(std::move(live));
            tuft.curves.push_back(std::move(dry));
            prototype(std::move(tuft));
        }
        for (int i = 0; i < 6300; ++i) {
            Rng r(seed.child("verge", i));
            float x = r.range(-14, 14), y = r.range(-1.27f, .64f);
            if (i % 4 == 0 && i >= 930) y = r.range(-5.35f, -2.86f);
            if (i < 550) y = r.chance(.5f) ? .611f : -1.258f;
            float patch = fbm(offset + Vec3{x, y, 0} * 1.67f, 3);
            if (std::hypot(x, y) < .215f || !r.chance(.36f + patch * 1.65f - .3f * env.burn_severity)) continue;
            float size = r.range(.23f, 1.08f) * std::max(.13f, .81f + patch);
            InstanceState state;
            state.tint_scale = Vec3{.78f, .86f, .6f} * r.range(.48f, 1.07f);
            int id = r.range_int(0, 9);
            if (r.chance(env.moisture)) id /= 2;
            auto xf = Mat4::translation({x, y, -.008f}) * Mat4::rotation_z(r.uniform() * kTwoPi) *
                      Mat4::scale({size, size, size * (1 - .73f * env.snow_load)});
            out.instances[grass + id].add(xf, state);
        }
        Fabrication litter("Curled fallen leaves", leaf);
        Mat ochre = finish("pole_leaf_litter", B::DryGrass, {.263f, .116f, .024f}, .362f, .81f);
        for (int i = 0; i < 375; ++i) {
            Rng r(seed.child("leaf", i));
            Vec3 p{r.range(-8, 8), r.range(-1.28f, .646f), .002f};
            Vec3 v = radial(r.uniform() * kTwoPi) * r.range(.038f, .113f);
            Vec3 u = cross(Z, v) * r.range(.16f, .39f);
            for (float s : sides) {
                uint32_t k = litter.positions.size();
                litter.positions.insert(litter.positions.end(),
                                        {p, p + v * .37f + u * s + Z * r.range(.002f, .016f),
                                         p + v * .75f + u * (.7f * s) + Z * .005f,
                                         p + v + Z * r.range(.003f, .021f)});
                litter.indices.insert(litter.indices.end(), {k, k + 1, k + 2, k, k + 2, k + 3});
            }
        }
        litter.default_material = ochre;
        litter.double_sided = true;
        geom_ops::compute_tangents(litter);
        geom_ops::ensure_attrs(litter);
        out.meshes.push_back(std::move(litter));
    }
};

bool generate(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out = AssetGeometry{};
    out.asset_name = "utility_pole_assembly";
    out.category = "infrastructure";
    Assembly a(out, seed, params, env);
    a.fittings();
    a.column();
    a.poleHardware();
    a.riser();
    a.rack();
    a.service();
    if (a.transformer) a.distribution();
    if (a.lamp) a.streetlight();
    if (a.guy) a.downGuy();
    // Frame the line assembly independently of the surrounding paving.
    out.bounds = geom_ops::compute_asset_bounds(out);
    a.verge();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("utility_pole_assembly", "infrastructure",
                    "Distribution pole with transformer, roadway lighting and overhead services", generate)
