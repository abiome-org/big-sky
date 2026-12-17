#include "sierra/geom_ops.hpp"
#include "sierra/plugin.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <vector>

namespace {
using namespace sierra;
using B = BuiltinMaterial;
using Mat = MaterialId;
constexpr Vec3 X{1, 0, 0}, Y{0, 1, 0}, Z{0, 0, 1};
constexpr Mat clear = mat_id(B::ArchitecturalGlass);
constexpr float sides[]{-1, 1};
float sq(float x) {
    return x * x;
}
float bell(float x) {
    return std::exp(-x * x);
}
Mat4 at(Vec3 p) {
    return Mat4::translation(p);
}

// Local X runs from grille to tailgate. One side is authored in +Y and mirrored.
struct Assembly {
    Mesh& mesh;
    PartId part;
    Mat4 frame{};
    Assembly local(Mat4 xf) const { return {mesh, part, frame * xf}; }
    Assembly as(PartId id) const { return {mesh, id, frame}; }
    void box(Vec3 p, Vec3 size, Mat mat, float bevel = .004f) const {
        geom_ops::append_mesh(mesh, geom_ops::make_beveled_box(size * .5f, bevel, mat, part), frame * at(p));
    }
    void rod(Vec3 p, Vec3 q, float r, Mat mat, int n = 10) const {
        auto b = Basis::from_normal(q - p);
        geom_ops::append_mesh(mesh, geom_ops::make_cylinder(r, r, length(q - p), n, 1, mat, part),
                              frame * Mat4::from_basis(b.tangent, b.bitangent, b.normal, p));
    }
    // Parametric patches share vertices within a panel, splitting normals at folds.
    template <class F> void patch(int cols, int rows, Mat mat, F point, bool flip = false) const {
        Mesh m;
        m.default_part = part;
        m.default_material = mat;
        m.positions.reserve((cols + 1) * (rows + 1));
        m.indices.reserve(6 * cols * rows);
        for (int j = 0; j <= rows; j++)
            for (int i = 0; i <= cols; i++) {
                uint32_t a = m.positions.size(), b = a + 1, d = a + cols + 1, c = d + 1;
                m.positions.push_back(point(float(i) / cols, float(j) / rows));
                if (i == cols || j == rows) continue;
                if (flip) std::swap(b, d);
                m.indices.insert(m.indices.end(), {a, b, c, a, c, d});
            }
        geom_ops::append_mesh(mesh, m, frame);
    }
    template <class F> void trim(int n, float radius, Mat mat, F path, int count = 8) const {
        // Rotation-minimizing frame keeps a thin section from twisting at corners.
        Vec3 axis{};
        patch(count, n, mat, [&](float u, float v) {
            Vec3 dir = normalize(path(std::min(1.f, v + .0001f)) - path(std::max(0.f, v - .0001f)));
            if (!u) axis = v == 0 ? Basis::from_normal(dir).tangent : normalize(axis - dir * dot(axis, dir));
            return path(v) + radius * (axis * std::cos(u * kTwoPi) + cross(dir, axis) * std::sin(u * kTwoPi));
        });
    }
    void oval(Vec3 p, Vec3 r, Mat mat, float shape = .78f) const {
        auto power = [=](float k) { return std::copysign(std::pow(std::abs(k), shape), k); };
        patch(32, 16, mat, [&](float u, float v) {
            float a = u * kTwoPi, b = (v - .5f) * 3.1414f, c = power(std::cos(b));
            return p + r * Vec3{power(std::cos(a)) * c, power(std::sin(a)) * c, power(std::sin(b))};
        });
    }
};

struct Dimensions {
    float end, width, sill, belt, height;
    float front, rear, tire, section, rim;
    float cowl, header, pillar, roofEnd, cabinEnd, rearDoor;
    float mass;
};

Dimensions dimensions(const std::string& style) {
    // Stations are in metres. End planes exclude bumper overhang. Rim radius
    // is measured at the bead seat (18 inch truck, 17 inch car, 16 inch van).
    if (style == "sedan")
        return {2.22, .917,  .182,  .955, 1.447, -1.405, 1.40, .333, .225,
                .216, -1.15, -.313, .22,  .797,  1.76,   1.23, 1540};
    if (style == "van")
        return {2.78, 1.015,  .283,   1.249, 2.421, -1.875, 1.82,  .362, .235,
                .203, -2.033, -1.197, -.512, 2.61,  2.78,   1.057, 2360};
    if (style == "suv")
        return {2.29, .966,   .246,  1.107, 1.74,  -1.47, 1.463, .373, .255,
                .229, -1.174, -.405, .103,  1.889, 2.29,  1.295, 1930};
    return {2.76, 1.005, .326,  1.246, 1.916, -1.887, 1.807, .404, .275,
            .229, -1.39, -.763, -.18,  .837,  1.01,   .917,  2240};
}

struct Vehicle : Dimensions {
    AssetGeometry& asset;
    Seed seed;
    const EnvState& env;
    const AssetParams& params;
    std::string style;
    bool pickup = style == "pickup", suv = style == "suv", sedan = style == "sedan", van = style == "van";
    float wear = saturate(env.weathering), wet = saturate(env.moisture), burn = saturate(env.burn_severity);
    float axle = tire - .014f, opening = tire + (pickup ? .088f : sedan ? .049f : .066f);
    float track = width - section * .5f - .018f;
    PartId body = asset.register_part("Pressed body panels", "vehicle.body");
    PartId trim = asset.register_part("Weatherstrips and brightwork", "vehicle.trim");
    PartId bumper = asset.register_part("Valances and protection", "vehicle.bumper");
    PartId window = asset.register_part("Safety glazing", "vehicle.glass");
    PartId cabin = asset.register_part("Passenger compartment", "vehicle.interior");
    PartId lamp = asset.register_part("Optical assemblies", "vehicle.lamp");
    PartId rubber = asset.register_part("Pneumatic tire", "vehicle.tire");
    PartId wheel = asset.register_part("Wheel and brake", "vehicle.wheel");
    PartId cargo = asset.register_part("Load equipment", "vehicle.cargo");
    PartId ground = asset.register_part("Parking bay", "ground.asphalt");

    Assembly group(const char* name, PartId part) {
        auto& m = asset.meshes.emplace_back();
        m.name = name;
        return {m, part};
    }

    Mat finish(const char* name, Vec3 rgb, float nir, float rough, float metal = 0, float coat = 0) {
        auto m = asset.custom_materials.get(metal > 0 ? mat_id(B::GalvanizedSteel) : mat_id(B::DarkInterior));
        m.name = name;
        m.micro_detail = MicroDetailType::None;
        m.reflectance = Spectrum12::from_rgb_and_nir(rgb, nir);
        m.weathering_tint = rgb * .68f;
        m.roughness = rough;
        m.roughness_variation = .035f;
        m.moisture_darkening = .13f;
        m.metallic = metal;
        m.coat_weight = coat;
        m.coat_roughness = .105f;
        return asset.custom_materials.register_material(m);
    }

    Mat paintFinish() {
        std::string name = params.get_string("paint_preset", van ? "white" : "slate_blue");
        Vec3 c{.019, .061, .124};
        if (name == "crimson") c = {.253, .004, .008};
        if (name == "forest_green") c = {.023, .101, .062};
        if (name == "silver") c = {.337, .357, .383};
        if (name == "white") c = {.74, .743, .72};
        if (name == "charcoal") c = {.044, .047, .052};
        if (name == "sandstone") c = {.41, .303, .186};
        c = clamp({params.get_float("paint_r", c.x), params.get_float("paint_g", c.y),
                   params.get_float("paint_b", c.z)},
                  0, 1);
        auto m = asset.custom_materials.get(mat_id(B::StandingSeamSteel));
        m.name = "suburban_vehicle_basecoat";
        m.mat_class = MaterialClass::OpaqueDielectric;
        m.reflectance = Spectrum12::from_rgb_and_nir(lerp(c, {.019, .014, .012}, burn),
                                                     .087f + .86f * (c.x * .5f + c.y * .35f + c.z * .15f));
        m.weathering_tint = lerp(c, {.21, .152, .088}, .53f);
        m.moisture_darkening = .07f;
        m.metallic = saturate(params.get_float("metallic", name == "white" ? .07f : .39f)) * (1 - burn);
        m.roughness = .229f + .11f * wear - .057f * wet + .42f * burn;
        m.roughness_variation = .049f;
        m.coat_weight = (.89f - .21f * wear + .01f * wet) * (1 - burn);
        m.coat_roughness = .08f + .078f * wear * (1 - wet);
        // The metal microdetail samples spangle and fine directional grain.
        m.bump_scale = 530;
        m.bump_strength = .019f + .019f * m.metallic;
        return asset.custom_materials.register_material(m);
    }
    Mat tint(float t, const char* name) {
        auto m = asset.custom_materials.get(clear);
        m.name = name;
        m.transmittance =
            Spectrum12::from_rgb_and_nir(Vec3{.84, .972, .986} * t * (1 - .78f * burn), .54f * t);
        return asset.custom_materials.register_material(m);
    }
    Mat paint = paintFinish(), glass = tint(.726f, "laminated_safety_glass"),
        privacy = tint(.31f, "smoked_safety_glass");
    Mat black = finish("carbon_felt", {.004, .004, .004}, .009, .951f);
    Mat plastic = finish("graphite_abs", {.009, .01, .012}, .038, .49f);
    Mat gloss = finish("piano_black", {.008, .009, .011}, .021, .18f, 0, .67f);
    Mat chrome = finish("bright_chromium", {.64, .666, .69}, .68, .145f, .97f);
    Mat alloy = finish("machined_alloy", {.486, .5, .52}, .57, .265f, .79f, .21f);
    Mat graphite = finish("gunmetal", {.087, .091, .099}, .139, .36f, .78f);
    Mat red = finish("ruby_prismatic_pmma", {.48, .006, .009}, .38, .19f, 0, .79f);
    Mat amber = finish("amber_prismatic_pmma", {.79, .177, .004}, .41, .21f, 0, .65f);
    Mat white = finish("opal_diffuser", {.74, .77, .79}, .77, .27f, 0, .49f);
    Mat cloth = finish("seat_textile", {.051, .045, .039}, .167, .83f);
    Mat mud = finish("wheel_spray", Vec3{.192, .128, .079} * (1 - .59f * wet), .209, .83f - .41f * wet);
    Mat snow = finish("settled_snow", {.822, .86, .907}, .747, .88f);

    float shoulder(float x) const {
        float nose = saturate((cowl - x) / (end + cowl));
        return belt + .031f * (x - cowl) / (end - cowl) -
               (sedan ? .179f
                : van ? .215f
                      : .132f) *
                   nose * nose +
               .015f * bell((x - front) / .46f) + .016f * bell((x - rear) / .55f);
    }
    std::array<float, 2> handles() const { return {pillar - .15f, van ? pillar + .144f : rearDoor - .157f}; }
    float sideY(float x, float z) const {
        float t = saturate((z - sill) / (shoulder(x) - sill)), edge = 1 - t;
        float bow = (sedan ? .133f : .096f) * std::pow(std::abs(x) / end, 8.f);
        float wheelX = std::min(std::abs(x - front), std::abs(x - rear));
        float bulge = .034f * bell((std::hypot(wheelX, z - axle) - opening) / .136f);
        float recess = 0;
        for (float center : handles())
            recess += .019f * bell((x - center) / .076f) * bell((z - shoulder(x) + .151f) / .031f);
        return width - bow + bulge - recess - .051f * sq(1 - t) - .079f * std::pow(t, 12.f) +
               .021f * bell((edge - .157f) / .044f) - .018f * bell((t - .223f) / .079f) -
               .058f * std::pow(std::abs(x) / end, 32.f);
    }
    Vec3 side(float x, float z) const { return {x, sideY(x, z), z}; }
    float bow(float u) const { return 1 - u * u; }
    float corner(float u) const { return .068f * (1 - std::pow(std::abs(u), 9.f)); }
    Vec3 face(float sign, float y, float z, float depth = 0) const {
        float v = y / sideY(sign * end, z);
        return {sign * (end + (sedan ? .208f : .152f) * bow(v) + corner(v) + depth), y, z};
    }
    Vec3 deck(float x, float v) const {
        bool hood = x < 0;
        float s = hood ? -1 : 1, t = hood ? saturate((cowl - x) / (cowl + end))
                                          : saturate((x - cabinEnd) / std::max(.01f, end - cabinEnd));
        float z = shoulder(x);
        float ridge = .023f * bell((std::abs(v) - (.64f + .1f * (1 - t))) / .083f);
        float curve = lerpf(hood ? .152f : .1f, sedan ? .208f : .152f, t);
        return {x + s * (curve * bow(v) + t * corner(v)), v * sideY(x, z),
                z + (.061f + .022f * (1 - t)) * bow(v) + ridge * std::sin(kPi * t)};
    }
    template <class F> void drift(Assembly a, F surface, float depth) {
        if (env.snow_load <= 0) return;
        a.patch(76, 54, snow, [&](float u, float v) {
            Vec3 p = surface(u, v);
            float margin = std::min({u, v, 1 - u, 1 - v});
            float h =
                depth * env.snow_load * (1 + .216f * gradient_noise(p * 7) + .079f * gradient_noise(p * 24));
            return p + Z * lerpf(-.003f, h, smoothstep(0, .081f, margin));
        });
    }
    void lids(Assembly a, float from, float to) {
        auto surface = [&](float u, float v) { return deck(lerpf(from, to, u), v * 2 - 1); };
        // The folded perimeter of the stamping sits below the two
        // shoulders. Carry the same cut line through each longitudinal station.
        auto edge = [](float t) { return .876f - .059f * t; };
        a.patch(54, 84, paint,
                [&](float u, float v) { return deck(lerpf(from, to, u), (2 * v - 1) * (edge(u) - .004f)); });
        for (float s : sides) {
            a.patch(
                54, 9, paint,
                [&](float u, float v) { return deck(lerpf(from, to, u), s * lerpf(edge(u) + .004f, 1, v)); },
                s < 0);
            a.as(trim).patch(
                54, 4, black,
                [&](float u, float v) {
                    return deck(lerpf(from, to, u), s * (edge(u) + .008f * (v - .5f))) -
                           Z * (.009f * bow(2 * v - 1));
                },
                s < 0);
        }
        drift(a, surface, .07f);
    }

    void arch(Assembly a, float hub) {
        // Tangent quarter turns into short straight legs below hub height.
        auto edge = [&](float u, float extra) {
            float theta = kPi * clampf(u, 0, 1), r = opening + extra;
            float z = axle + std::sin(theta) * r - std::max({0.f, -u, u - 1}) * 10 * (axle - sill);
            return side(hub - r * std::cos(theta), z);
        };
        for (int i = 0; i < 3; i++) {
            float start = i == 0 ? -.1f : i == 1 ? 0.f : 1.f;
            int n = i == 1 ? 80 : 5;
            auto lip = [&](float u, float extra) { return edge(start + u * (i == 1 ? 1.f : .1f), extra); };
            a.as(trim).patch(
                n, 6, sedan ? paint : plastic,
                [&](float u, float v) {
                    return lip(u, v * (sedan ? .024f : .049f)) +
                           Y * (.003f + .014f * std::sin(kPi * (.15f + v * .85f)));
                },
                true);
            a.as(trim).patch(n, 3, black, [&](float u, float v) {
                Vec3 p = lip(u, 0);
                p.y = lerpf(p.y + .012f, track - section * .94f, v);
                return p;
            });
            a.as(trim).patch(n, 1, black, [&](float u, float v) {
                Vec3 p = lip(u, 0);
                p.y = track - section * .94f;
                p.z = lerpf(p.z, .234f, v);
                return p;
            });
        }
    }
    void panels(Assembly a) {
        for (float hub : {front, rear}) arch(a, hub);
        // Wrap the bumper covers round to the wheel openings.
        for (float s : sides) {
            float inner = (s < 0 ? front - opening : rear + opening) * s;
            auto cover = [&](float u, float v) {
                float x = s * lerpf(end, inner, u);
                float z = sill - .051f + v * lerpf(.259f, .127f, u);
                return side(x, z) + Y * (.008f + .012f * std::sin(v * kPi));
            };
            a.as(bumper).patch(28, 10, plastic, cover);
            a.as(trim).trim(28, .005f, black, [&](float u) { return cover(u, 1); });
            a.as(trim).trim(28, .006f, graphite, [&](float u) { return cover(u, .12f); });
        }
        auto lower = [&](float x) {
            float dx = std::min(std::abs(x - front), std::abs(x - rear));
            return dx < opening ? axle + std::sqrt(std::max(0.f, sq(opening) - sq(dx))) : sill;
        };
        std::vector<float> cuts{-end,     front - opening, front + opening, pillar,
                                rearDoor, rear - opening,  rear + opening,  end};
        float door = std::max(front + opening + .027f, cowl + .039f);
        cuts.push_back(door);
        if (pickup) cuts.push_back(cabinEnd + .055f);
        std::sort(cuts.begin(), cuts.end());
        for (size_t i = 1; i < cuts.size(); i++) {
            float left = cuts[i - 1], right = cuts[i], mid = (left + right) * .5f;
            bool arc = lower(mid) > sill;
            auto seam = [&](float x) {
                return x == door || x == pillar || x == rearDoor || (pickup && x == cabinEnd + .055f);
            };
            auto panel = [&](float u, float v) {
                float x = lerpf(left, right, arc ? .5f - .5f * std::cos(u * kPi) : u);
                float z = lerpf(arc ? std::max(lower(x), axle) : sill, shoulder(x), v);

                return side(x, z);
            };
            int n = std::max(4, int((right - left) * 72));
            auto sheet = [&](float u, float v) {
                float span = right - left;
                float gap = .0037f / span;
                float inset = arc ? std::acos(1 - 2 * gap) / kPi : gap;
                return panel(lerpf(seam(left) ? inset : 0, seam(right) ? 1 - inset : 1, u), v);
            };
            a.patch(n, 52, paint, sheet, true);
            for (float u : {0.f, 1.f})
                if (seam(u ? right : left)) {
                    a.as(trim).patch(2, 52, black, [&](float t, float v) {
                        Vec3 p = sheet(u, v), q = panel(u, v);
                        return lerp(p, q - Y * .006f, t);
                    });
                }
            if (!arc)
                a.as(bumper).patch(
                    n, 8, plastic,
                    [&](float u, float v) {
                        float x = lerpf(left, right, u);
                        return side(x, sill - .032f + v * .108f) + Y * (.009f + .013f * std::sin(v * kPi));
                    },
                    true);
        }
        for (float x : handles()) {
            float z = shoulder(x) - .151f;
            auto h = a.as(trim).local(at(side(x, z)));
            h.oval({0, .001f, 0}, {.098, .009, .026}, graphite);
            h.oval({0, .024, 0}, {.102, .014, .017}, van ? plastic : paint, .52f);
            h.box({.068, .038, 0}, {.007, .003, .008}, black);
        }
        if (!van && a.frame.transform_vector(Y).y < 0) {
            float x = pickup ? 1.287f : rear + .35f;
            float z = shoulder(x) - .181f;
            a.as(trim).trim(48, .003f, black, [&](float u) {
                return side(x + .086f * std::cos(u * kTwoPi), z + .081f * std::sin(u * kTwoPi));
            });
        }
        if (pickup) {
            a.as(bumper).box({-.04, width - .041f, sill - .065f}, {2.57, .21, .065}, graphite, .023f);
            for (int j = 0; j < 5; j++)
                a.rod({-1.298f, width - .042f + j * .021f, sill - .031f},
                      {1.214f, width - .042f + j * .021f, sill - .031f}, .004f, plastic);
        }
        if (van) {
            float z = belt - .103f;
            for (float x : {pillar, rearDoor})
                a.trim(24, .004f, black, [&](float t) { return flank(x, t) + Y * .003f; });
            a.patch(72, 5, plastic, [&](float u, float v) {
                return side(.955f + 1.62f * u, z + .061f * (v - .5f)) + Y * .013f;
            });
            a.trim(72, .008f, alloy, [&](float u) { return side(.955f + 1.62f * u, z) + Y * .021f; });
            for (float v : {.105f, .84f}) {
                a.trim(48, .004f, paint,
                       [&](float u) { return flank(lerpf(pillar + .079f, 2.41f, u), v) + Y * .003f; });
            }
        }
    }

    void spray(Assembly a, Seed key) {
        for (float hub : {front, rear}) {
            Rng rng(key.child(hub == front ? "front" : "rear"));
            for (int i = 0; i < int(1700 * wear); i++) {
                float dx = opening + rng.range(-.26f, 1.03f), x = hub + dx;
                float z = sill + std::abs(rng.normal(.09f, .174f));
                if (x > end - .08f || z > shoulder(x) - .095f || std::hypot(dx, z - axle) < opening + .038f)
                    continue;
                if (rng.uniform() > 1.14f - (dx - opening) * .73f - (z - sill) * .83f) continue;
                float r = .0008f + .006f * sq(rng.uniform()) * wear;
                Vec3 p = side(x, z) + Y * .0016f;
                a.patch(
                    2, 1, mud,
                    [&](float u, float v) {
                        float k = 2 * u - 1;
                        float dz = r * (v - .5f) * (2 - 1.7f * std::abs(k));
                        return p + Vec3{k * r * 1.65f, 0, dz + .41f * k * r};
                    },
                    true);
            }
        }
    }

    float roofWidth() const { return width - (van ? .117f : sedan ? .249f : .207f); }
    Vec3 roof(float u, float v) const {
        float x = lerpf(header, roofEnd, u), arch = 4 * u * (1 - u);
        return {x + bow(v) * lerpf(-.103f, .086f, u), v * (roofWidth() + .016f * arch),
                height - (sedan ? .076f : .042f) * (1 - arch) - .042f * v * v - .028f * std::pow(v, 12.f)};
    }
    Vec3 endWindow(bool back, float u, float v) const {
        float x = back ? cabinEnd : cowl, s = back ? 1 : -1;
        Vec3 base = deck(x, u);
        if (back && !sedan) base.x = x + (pickup ? .023f : .152f) * bow(u) + (pickup ? 0 : corner(u));
        auto p = lerp(base, roof(back ? 1 : 0, u), v);
        p.x += s * .044f * 4 * v * (1 - v);
        return p;
    }
    Vec3 flank(float x, float v) const {
        float lo = endWindow(false, 1, v).x, hi = endWindow(true, 1, v).x;
        float u = (x - lo) / (hi - lo);
        float baseX = lerpf(cowl, cabinEnd, u);
        auto p = lerp(side(baseX, shoulder(baseX)), roof(u, 1), v);
        p.x = x;
        p.y += .072f * v * (1 - v);
        return p;
    }

    // Nested borders leave the glass on a single recessed interface. A pane
    // maps the same normalized rectangle as its surround, including the rake.
    template <class F>
    void glazed(Assembly a, F point, Vec3 outward, Mat pane, float l, float r, float b, float t, Mat frame) {
        auto outline = [&](float u, float v, float inset) {
            float d = std::min(v, 1 - v);
            float radius = .031f * sq(1 - saturate(d / .098f));
            return point(lerpf(l + inset + radius, 1 - r - inset - radius, u),
                         lerpf(b + inset, 1 - t - inset, v));
        };
        for (int i = 0; i < 4; i++) {
            auto edge = [=](float along) {
                return Vec2{i < 2 ? along : float(i - 2), i < 2 ? float(i) : along};
            };
            auto border = [&](float u, float v) {
                Vec2 st = edge(u);
                return lerp(point(st.x, st.y), outline(st.x, st.y, 0) + outward * .007f, v);
            };
            a.patch(48, 6, frame, border);
            a.as(trim).patch(48, 4, gloss, [&](float u, float v) {
                Vec2 st = edge(u);
                return outline(st.x, st.y, .021f * v) + outward * (.007f - .019f * v);
            });
            a.as(trim).trim(48, .006f, plastic, [&](float u) { return border(u, 1); });
        }
        a.as(window).patch(48, 48, pane,
                           [&](float u, float v) { return outline(u, v, .021f) - outward * .012f; });
    }
    void greenhouse() {
        auto a = group("Crowned roof and safety cell", body);
        auto top = [&](float u, float v) { return roof(u, v * 2 - 1); };
        a.patch(68, 72, paint, top);
        drift(a, top, .102f);
        for (bool back : {false, true}) {
            auto windshield = [&](float u, float v) { return endWindow(back, 2 * u - 1, v); };
            Vec3 n = normalize(Vec3{back ? 1.f : -1.f, 0, back ? (sedan ? 1.8f : .25f) : .91f});
            glazed(a, windshield, n, back ? privacy : glass, .028f, .028f, .047f, van ? .172f : .044f, paint);
            if (back) continue;
            for (float s : sides) {
                Vec3 pivot = endWindow(false, s * .497f, .062f) + n * .019f;
                auto blade = [&](float u) {
                    return endWindow(false, s * .471f + u * .716f - .338f, .113f + .056f * u) + n * .009f;
                };
                a.as(trim).trim(22, .009f, plastic, blade);
                a.as(trim).rod(pivot, blade(.56f) + n * .014f, .009f, plastic);
                a.as(trim).rod(blade(.56f), blade(.56f) + n * .018f, .012f, plastic);
            }
            drift(
                a,
                [&](float u, float v) { return windshield(.04f + .92f * u, .014f + v * .168f) + n * .013f; },
                .109f);
        }
        for (float s : sides) {
            auto f = a.local(Mat4::scale({1, s, 1}));
            auto pane = [&](int i, float l, float r) {
                auto surface = [&](float u, float v) {
                    float x0 = i == 0 ? endWindow(false, 1, v).x : l;
                    float x1 = r == cabinEnd ? endWindow(true, 1, v).x : r;
                    return flank(lerpf(x0, x1, u), v);
                };
                if (van && i) {
                    f.patch(90, 48, paint, surface, true);
                    return;
                }
                glazed(f, surface, Y, i ? privacy : glass, i == 0 ? .094f : .042f,
                       r == cabinEnd ? .139f : .04f, .034f, van ? .179f : .071f, paint);
            };
            pane(0, cowl, pillar);
            pane(1, pillar, suv ? rearDoor : cabinEnd);
            if (suv) pane(2, rearDoor, cabinEnd);
            if (!van)
                f.as(trim).patch(
                    8, 28, gloss,
                    [&](float u, float v) {
                        return flank(pillar + (u - .5f) * .117f, .027f + v * .913f) + Y * .011f;
                    },
                    true);
            f.as(trim).trim(68, .009f, van ? plastic : chrome, [&](float u) {
                return flank(
                           lerpf(endWindow(false, 1, .033f).x, van ? pillar : endWindow(true, 1, .033f).x, u),
                           .033f) +
                       Y * .01f;
            });
            f.as(trim).trim(48, .008f, plastic, [&](float u) { return roof(u, .865f); });
            // Foldaway housing, indicator strip and recessed mirror glass.
            Vec3 base = flank(cowl + .235f, .054f);
            auto mirror = f.as(trim).local(at(base));
            mirror.oval({0, 0, .039}, {.108, .048, .093}, plastic);
            mirror.rod({0, 0, 0}, {.024, .204, .056}, .032f, plastic);
            mirror.oval({.029, .207, .112}, {.094, .148, .089}, plastic, .6f);
            mirror.oval({.002, .207, .13}, {.081, .149, .068}, van ? plastic : paint, .68f);
            mirror.oval({.117, .21, .115}, {.009, .124, .069}, chrome, .59f);
            mirror.oval({-.061, .246, .109}, {.014, .102, .008}, white, .68f);
        }
    }

    void interior() {
        auto a = group("Dashboard, seats and door cards", cabin);
        float floor = sill + .056f;
        a.box({(cowl + cabinEnd) / 2, 0, floor}, {cabinEnd - cowl, width * 1.47f, .084}, black);
        for (float s : sides) {
            a.box({(cowl + cabinEnd - .261f) / 2, s * (width - .154f), (floor + belt) / 2 - .022f},
                  {cabinEnd - cowl - .261f, .097f, belt - floor}, plastic, .035f);
            a.box({cowl + .543f, s * (width - .207f), belt - .18f}, {.62, .108, .073}, cloth, .031f);
        }
        if (sedan) a.box({1.354f, 0, belt + .011f}, {.811f, 1.499f, .106f}, plastic, .033f);
        a.box({cowl + .147f, 0, belt - .036f}, {.545f, 1.59, .159}, plastic, .073f);
        a.box({cowl + .413f, 0, belt - .056f}, {.027, 1.502, .031}, graphite);
        a.box({cowl + .394f, 0, belt + .05f}, {.066, .319, .196}, plastic, .019f);
        a.box({cowl + .428f, 0, belt + .06f}, {.005, .294, .157}, gloss);
        a.oval({cowl + .273f, -.426f, belt + .025f}, {.182, .219, .08}, plastic);
        auto steer = a.local(at({cowl + .519f, -.426f, belt + .041f}) * Mat4::rotation_y(-.463f));
        steer.rod({-.22f, 0, 0}, {0, 0, 0}, .047f, plastic);
        steer.trim(
            56, .016f, plastic,
            [](float u) { return Vec3{0, .178f * std::cos(kTwoPi * u), .178f * std::sin(kTwoPi * u)}; }, 12);
        for (Vec3 p : {-Y, Y, -Z}) steer.rod({}, p * .178f, .021f, graphite);
        steer.oval({}, {.048, .099, .069}, plastic);
        a.box({pillar - .32f, 0, floor + .202f}, {.81, .276, .391}, plastic, .054f);
        for (int row = 0; row < (van ? 1 : 2); row++)
            for (float s : sides) {
                float x = row ? std::min(cabinEnd - .219f, pillar + .819f) : pillar - .159f;
                auto seat = a.local(at({x, s * .432f, belt - (sedan ? (row ? .123f : .058f) : .018f)}) *
                                    Mat4::rotation_y(-.148f));
                seat.box({-.157f, 0, -.391f}, {.535, .524, .182}, cloth, .075f);
                seat.box({0, 0, -.101f}, {.155, .482, .621}, cloth, .065f);
                for (float d : sides) {
                    seat.oval({-.039f, d * .213f, -.082f}, {.097, .066, .302}, cloth);
                    seat.rod({0, d * .068f, .169f}, {0, d * .068f, .32f}, .009f, chrome);
                }
                seat.oval({0, 0, .286f}, {.098, .142, .112}, cloth, .49f);
            }
        if (van) a.box({pillar + .057f, 0, 1.283}, {.062, 1.737, 1.84}, plastic, .028f);
        Vec3 mount = endWindow(false, 0, .874f);
        a.rod(mount, mount + Vec3{.142, 0, -.086}, .016f, plastic);
        a.box(mount + Vec3{.142, 0, -.086}, {.049, .261, .084}, plastic, .021f);
        a.box(mount + Vec3{.167, 0, -.086}, {.004, .236, .067}, chrome);
    }

    void wheels() {
        Prototype proto;
        proto.name = "Loaded pneumatic wheel";
        Assembly a{proto.meshes.emplace_back(), rubber};
        Mat tireMat = finish("carbon_black_rubber", Vec3(.013f - .006f * wet), .049f, .83f - .34f * wet);
        Mat tread = finish("abraded_rubber", Vec3(.026f - .011f * wet), .058f, .814f - .268f * wet);
        Mat rotor = finish("brake_cast_iron", {.227, .209, .192}, .27, .422f, .704f);
        for (Mat id : {tireMat, tread}) {
            auto compound = asset.custom_materials.get(id);
            compound.micro_detail = MicroDetailType::CorrugatedMetal;
            compound.bump_scale = 244;
            compound.bump_strength = .103f;
            compound.ior = 1.43f;
            compound.weathering_tint = {.072, .056, .042};
            compound.moisture_darkening = .34f;
            asset.custom_materials.set_material(compound);
        }
        float w = section * .5f;
        auto radial = [](float t) { return Vec3{std::sin(t), 0, std::cos(t)}; };
        // The bottom sidewall spreads as the crown flattens under axle load.
        auto loaded = [&](float t, float y, float r) {
            Vec3 p = radial(t) * r + Y * y;
            p.y *= 1 + .045f * bell((p.z + axle) / .054f);
            p.z = std::max(-axle, p.z);
            return p;
        };
        auto lathe = [&](Assembly batch, Mat mat, std::initializer_list<Vec2> profile) {
            batch.patch(144, int(profile.size()) - 1, mat, [&](float u, float v) {
                auto p = profile.begin()[std::lround(v * (profile.size() - 1))];
                return loaded(u * kTwoPi, p.x, p.y);
            });
        };
        for (float s : sides) {
            float h = w * s;
            lathe(a, tireMat,
                  {{.68f * h, tire - .011f},
                   {.826f * h, tire - .008f},
                   {.921f * h, tire - .027f},
                   {.988f * h, tire - .054f},
                   {1.01f * h, (tire + rim) / 2},
                   {.983f * h, rim + .035f},
                   {.925f * h, rim + .009f},
                   {.849f * h, rim - .009f}});
        }
        lathe(a, black, {{-.823f * w, tire - .01f}, {.823f * w, tire - .01f}});
        for (float r : {rim + .022f, tire - .044f, tire - .038f}) {
            float y = r == rim + .022f ? .962f * w : .963f * w;
            lathe(a, tireMat, {{y - .004f, r - .002f}, {y + .002f, r}, {y - .004f, r + .002f}});
        }
        // Five tread lands separated by four deep water channels. Offset
        // each pitch and skew the shoulder sipes to break up rolling noise.
        for (int j = -2; j <= 2; j++)
            for (int i = 0; i < 68; i++) {
                auto block = [&](float u, float v, float h) {
                    float y = .331f * j + .146f * (v * 2 - 1);
                    float t = kTwoPi *
                              (i + u * .867f + .23f * std::abs(j) + .28f * v * (j < 0 ? -1 : 1) +
                               .068f * std::sin(v * kTwoPi)) /
                              68;
                    return loaded(t, y * w, tire - .009f * std::pow(y, 4.f) - h);
                };
                a.patch(4, 4, tread, [&](float u, float v) {
                    float edge = std::max(std::abs(u - .5f), std::abs(v - .5f));
                    return block(u, v, .0013f * std::pow(2 * edge, 6.f));
                });
                for (float k : {0.f, 1.f}) {
                    a.patch(4, 1, tireMat, [&](float u, float v) { return block(u, k, .0013f + .012f * v); });
                    a.patch(4, 1, tireMat, [&](float u, float v) { return block(k, u, .0013f + .012f * v); });
                }
            }
        // Molded radial knurling between the bead guards.
        for (int j = 0; j < 180; j++) {
            float angle = j * kTwoPi / 180;
            if (std::sin(angle * 4) < -.12f) continue;
            a.patch(2, 1, tireMat, [&](float u, float v) {
                float r = (tire + rim) * .5f + (v - .5f) * .025f;
                return loaded(angle + .009f * u + .026f * v, w * (u == .5f ? 1.018f : 1.001f), r);
            });
        }

        // Raised mould marks and service bars on the flexible sidewall.
        for (int j = 0; j < 4; j++) {
            float r = (tire + rim) * .5f + (j - 1.5f) * .013f;
            float y = w * (1.011f - .024f * sq((j - 1.5f) / 1.5f));
            lathe(a, tireMat, {{y - .004f, r - .002f}, {y + .002f, r}, {y - .004f, r + .002f}});
        }
        for (int j = 0; j < 72; j++) {
            float t = kTwoPi * j / 72;
            if (j % 18 > 11) continue;
            a.patch(6, 3, tireMat, [&](float u, float v) {
                float r = (tire + rim) * .5f + (v - .5f) * .029f;
                return loaded(t + .048f * u + .009f * v,
                              w * (.998f + .032f * std::sin(u * kPi) * std::sin(v * kPi)), r);
            });
        }
        auto b = a.as(wheel);
        float lip = .945f * w;
        lathe(b, graphite,
              {{-.87f * w, rim}, {-.87f * w, rim - .017f}, {lip - .024f, rim - .026f}, {lip, rim - .007f}});
        lathe(b, alloy,
              {{.82f * w, rim + .009f},
               {lip - .003f, rim + .011f},
               {lip, rim + .008f},
               {lip, rim - .004f},
               {lip - .004f, rim - .011f},
               {lip - .019f, rim - .017f}});
        lathe(b, chrome, {{lip, rim + .007f}, {lip + .001f, rim + .005f}, {lip, rim + .002f}});
        float disc = rim * .74f;
        b.rod(-Y * .043f, Y * .006f, disc, rotor, 80);
        for (int j = 0; j < 8; j++) {
            float r = disc - .004f - j * .006f;
            lathe(b, j % 2 ? graphite : alloy, {{.0063f, r}, {.0064f, r - .00081f}});
        }
        b.rod(Y * .006f, Y * .046f, .084f, graphite, 48);
        auto caliper = b.local(Mat4::rotation_y(-.563f));
        Mat caliperPaint = finish("oxide_red_brake_enamel", {.233, .034, .017}, .204, .44f, .11f, .23f);
        caliper.box({disc - .018f, .011f, 0}, {.06, .071, .138}, caliperPaint, .017f);
        caliper.box({disc - .021f, .049f, 0}, {.052, .015, .092}, caliperPaint, .007f);
        for (float s : sides)
            caliper.rod({disc - .026f, .046f, .05f * s}, {disc - .026f, .052f, .05f * s}, .007f, graphite);
        b.rod(Y * .038f, Y * (lip - .026f), .079f, alloy, 48);
        for (int j = 0; j < 5; j++) {
            auto spoke = b.local(Mat4::rotation_y(kTwoPi * j / 5 + .221f));
            // A concave web flares into a machined, chamfered face at the lip.
            auto web = [&](float u, float v, float depth) {
                float x = (u - .5f) * (.056f + .031f * sq(2 * v - 1)) + .022f * v;
                return Vec3{x, lip - .031f + .026f * std::sin(v * 2.14f) + .006f * bow(2 * u - 1) - depth,
                            lerpf(.059f, rim - .008f, v)};
            };
            spoke.patch(10, 14, alloy, [&](float u, float v) { return web(u, v, 0); }, true);
            for (float k : {0.f, 1.f}) {
                spoke.patch(14, 2, graphite, [&](float u, float v) { return web(k, u, .032f * v); });
                spoke.trim(14, .0027f, chrome, [&](float u) { return web(k, u, 0); });
            }
            Vec3 nut = radial(kPi / 5) * .054f;
            spoke.rod(nut + Y * (lip - .027f), nut + Y * (lip - .023f), .015f, black, 16);
            spoke.rod(nut + Y * (lip - .023f), nut + Y * (lip - .009f), .01f, chrome, 6);
        }
        b.rod(Y * (lip - .027f), Y * (lip - .019f), .036f, chrome, 32);
        b.rod(Y * (lip - .019f), Y * (lip - .017f), .031f, graphite, 32);
        b.box({0, lip - .016f, 0}, {.036, .004, .009}, alloy);
        for (size_t i = 0; i < a.mesh.attrs.size(); i++) {
            auto& t = a.mesh.attrs[i];
            Vec3 p = a.mesh.positions[i];
            t.height_above_ground = p.z + axle;
            t.wear = wear * .18f;
            t.sky_exposure = .12f;
            t.color_jitter = wear * (.4f * gradient_noise(p * 19) + .62f * gradient_noise(p * 55));
        }
        InstanceGroup group;
        group.prototype_index = asset.add_prototype(std::move(proto));
        float turn = deg_to_rad(clampf(params.get_float("wheel_turn_deg", 8), -28, 28));
        for (float hub : {front, rear})
            for (float s : sides) {
                group.add(at({hub, s * track, axle}) *
                          Mat4::rotation_z((hub == front ? turn : 0) + (s < 0 ? kPi : 0)));
            }
        asset.instances.push_back(std::move(group));
    }

    void plate(Assembly a, float s, float z, float depth) {
        auto p = a.local(at(face(s, 0, z, depth)) * Mat4::scale({s, s, 1}));
        p.box({}, {.034, .329, .175}, plastic, .009f);
        p.box({.019, 0, 0}, {.009, .305, .152}, white);
        p.box({.024, 0, .058}, {.002, .29, .019}, graphite);
        for (float y : sides) p.rod({.023f, .112f * y, .053}, {.027f, .112f * y, .053}, .005f, chrome);
        Rng rng(seed.child("registration"));
        constexpr int digits[] = {63, 6, 91, 79, 102, 109, 125, 7, 127, 111};
        for (int i = 0; i < 6; i++) {
            int mask = digits[rng.range_int(0, 9)];
            float y = (i - 2.5f) * .041f + (i < 3 ? -.006f : .006f);
            for (int j = 0; j < 7; j++)
                if (mask & (1 << j)) {
                    bool h = j == 0 || j == 3 || j == 6;
                    p.box({.024f,
                           y + (h       ? 0
                                : j < 3 ? .013f
                                        : -.013f),
                           -.009f + (j == 6               ? 0
                                     : j == 0             ? .034f
                                     : j == 3             ? -.034f
                                     : (j == 1 || j == 5) ? .017f
                                                          : -.017f)},
                          {.003f, h ? .026f : .006f, h ? .006f : .034f}, gloss, 0);
                }
        }
    }

    void grille(Assembly a, float low, float high, float span) {
        auto grid = [&](float u, float v, float d) {
            float taper = pickup ? .89f + .11f * v : sedan ? 1.154f - .154f * v : 1.051f - .051f * v;
            float y = span * (2 * u - 1) * (taper - .103f * std::pow(2 * v - 1, 8.f));
            return face(-1, y, lerpf(low, high, v), d);
        };
        a.patch(46, 22, black, [&](float u, float v) { return grid(u, v, .009f); });
        for (int i = 0; i < 4; i++) {
            auto edge = [&](float t) { return grid(i < 2 ? t : i - 2, i < 2 ? i : t, .034f); };
            a.patch(48, 1, gloss, [&](float u, float v) { return edge(u) + X * (v * .034f); });
            a.trim(48, pickup ? .018f : .011f, van ? plastic : chrome, edge, 12);
        }
        int rows = pickup ? 8 : 6;
        for (int i = 1; i < rows; i++) {
            float v = float(i) / rows;
            a.patch(48, 3, graphite, [&](float u, float t) {
                return grid(u, v, .016f + .011f * t) + Z * (.018f * t - .009f);
            });
            a.trim(48, (pickup && i % 2 == 0) ? .007f : .003f, van ? plastic : alloy,
                   [&](float u) { return grid(u, v, .029f) + Z * .008f; });
        }
        for (int i = 1; i < 28; i++)
            a.trim(16, .0035f, plastic, [&](float v) { return grid(i / 28.f, v, .014f); });
        if (pickup)
            for (float v : {.272f, .50f, .728f}) {
                a.patch(52, 8, alloy, [&](float u, float t) {
                    return grid(u, v + .082f * (t - .5f), .038f + .009f * std::sin(kPi * t));
                });
            }
        auto emblem = a.local(at(grid(.5f, .5f, .059f)));
        emblem.oval({}, {.018, .092, .047}, chrome);
        emblem.oval({-.009, 0, 0}, {.013, .083, .037}, gloss);
        for (float s : sides) emblem.rod({-.024f, s * .052f, -.013f}, {-.024f, 0, .016}, .006f, alloy);
    }

    void optics(Assembly a, float s, float top, float inner) {
        bool head = s < 0;
        float h = head ? (pickup ? .256f : sedan ? .138f : .188f) : pickup || van ? .366f : .179f;
        float start = head ? inner : (pickup || van ? .64f : .39f);
        float span = sideY(s * end, top - h * .5f) - start - .026f;
        auto shape = [&](float u, float v, float depth) {
            float y = start + span * u;
            float z = top - h * (1 - v) - .041f + .026f * u + (pickup ? 0 : .041f * u * (1 - v));
            float d = depth + .009f * bow(2 * v - 1);
            return face(s, y, z, d);
        };
        // The lens sweeps back into the shoulder crease.
        auto wrap = [&](float u, float v, float d) {
            float t = std::max(0.f, (u - .25f) / .75f);
            float reach = (head ? (sedan ? .399f : .255f) : .202f) * (.54f + .46f * v);
            float x = s * (end - reach * t);
            float z = shape(1, v, 0).z + shoulder(x) - top + .036f * t * (1 - v);
            return lerp(shape(1, v, d), side(x, z) + Y * (d * .43f), saturate(4 * u));
        };
        a.patch(24, 14, head ? gloss : red, [&](float u, float v) { return wrap(u, v, .008f); });
        a.patch(24, 10, head ? amber : red,
                [&](float u, float v) { return wrap(.065f + .835f * u, .19f + v * .61f, .018f); });
        a.patch(24, 14, clear, [&](float u, float v) { return wrap(u, v, .049f * (1 - .72f * u)); });
        for (float v : {0.f, 1.f}) {
            a.trim(24, .006f, plastic, [&](float u) { return wrap(u, v, .049f * (1 - .72f * u)); });
            a.trim(24, .005f, head ? white : red, [&](float u) { return wrap(u, .096f + .793f * v, .023f); });
        }
        a.patch(36, 16, gloss, [&](float u, float v) { return shape(u, v, .006f); });
        for (int i = 0; i < 4; i++) {
            auto edge = [&](float t, float d) { return shape(i < 2 ? t : i - 2, i < 2 ? i : t, d); };
            a.patch(36, 2, graphite, [&](float u, float v) { return edge(u, .046f * v); });
            a.trim(36, .007f, plastic, [&](float t) { return edge(t, .049f); });
        }
        if (head) {
            for (float u : {.25f, .613f}) {
                float r = std::min(span * .166f, h * .327f);
                auto circle = [&](float t, float v) {
                    float y = u + r * std::cos(kTwoPi * t) * v / span,
                          z = .502f + r * std::sin(kTwoPi * t) * v / h;
                    return shape(y, z, .012f + .028f * v * v);
                };
                a.patch(40, 9, chrome, [&](float t, float v) { return circle(t, .18f + .82f * v); });
                a.trim(40, .004f, alloy, [&](float t) { return circle(t, 1); });
                auto p = shape(u, .502f, .028f);
                a.oval(p, {.014f, r * .489f, r * .489f}, graphite);
                a.oval(p - X * .01f, {.009f, r * .351f, r * .351f}, clear);
            }
            for (float v : {.102f, .896f})
                a.trim(28, .008f, white, [&](float u) { return shape(.055f + .88f * u, v, .042f); });
            for (int i = 0; i < 8; i++)
                a.trim(6, .004f, amber,
                       [&](float t) { return shape(.815f + i * .019f, .19f + .60f * t, .039f); });
        } else {
            for (int j = 0; j < 24; j++) {
                Mat m = j >= 14 && j <= 17 ? amber : j >= 6 && j <= 8 ? white : red;
                a.patch(26, 3, m, [&](float u, float v) {
                    return shape(.036f + .928f * u, (j + v) / 24, .028f + .004f * std::sin(v * kPi));
                });
            }
            a.trim(24, .014f, red, [&](float t) { return shape(.113f + .746f * t, .784f, .042f); });
        }
        a.patch(36, 18, clear, [&](float u, float v) { return shape(u, v, .049f + .012f * bow(2 * u - 1)); });
    }

    void ends() {
        auto a = group("Front fascia and rear closure", body);
        for (float s : sides) {
            bool head = s < 0;
            float top = shoulder(s * end), base = sill + .238f;
            auto skin = [&](float u, float v) {
                float z = lerpf(sill, top, v), q = 2 * u - 1;
                auto p = face(s, q * sideY(s * end, z), z);
                p.z += .061f * bow(q) * std::pow(v, 6.f);
                return p;
            };
            a.patch(72, 52, paint, skin, head);
            auto b = a.as(bumper);
            auto valance = [&](float u, float v) {
                float z = sill - .052f + .259f * v, y = (2 * u - 1) * sideY(s * end, z);
                auto p = face(s, y, z, (.044f + .035f * std::sin(v * kPi)) * (1 - std::pow(2 * u - 1, 8.f)));
                p.y += (.008f + .012f * std::sin(v * kPi)) * std::pow(2 * u - 1, 7.f);
                return p;
            };
            b.patch(60, 12, plastic, valance, head);
            for (float v : {0.f, 1.f}) {
                b.patch(60, 2, graphite,
                        [&](float u, float t) { return valance(u, v) - X * (s * .089f * t); });
                b.trim(60, .009f, graphite, [&](float u) { return valance(u, v); });
            }
            float span = pickup ? .475f : .394f;
            if (head) {
                grille(a.as(trim), base, top - .074f, span);
                b.patch(50, 9, black, [&](float u, float v) {
                    return valance(.244f + .512f * u, .183f + .606f * v) - X * .006f;
                });
                for (float v : {.26f, .43f, .6f, .775f})
                    b.trim(32, .006f, graphite,
                           [&](float u) { return valance(.245f + .51f * u, v) - X * .014f; });
                b.patch(44, 5, sedan ? graphite : alloy, [&](float u, float v) {
                    return valance(.221f + .558f * u, .029f + .153f * v) -
                           X * (.011f + .009f * std::sin(kPi * v));
                });
                for (float d : sides) {
                    auto fog = [&](float u, float v, float depth) {
                        float y = .733f + .163f * (2 * u - 1) * (1 - .24f * std::pow(2 * v - 1, 6.f));
                        return valance(.5f + .5f * d * y, .296f + .451f * v) - X * depth;
                    };
                    b.patch(26, 10, black, [&](float u, float v) { return fog(u, v, .004f); });
                    for (float v : {0.f, 1.f})
                        b.trim(26, .006f, graphite, [&](float u) { return fog(u, v, .008f); });
                    b.patch(18, 6, alloy, [&](float u, float v) {
                        return fog(.218f + .561f * u, .312f + .376f * v, .009f);
                    });
                    b.patch(18, 6, clear, [&](float u, float v) {
                        return fog(.174f + .65f * u, .239f + .52f * v, .013f + .008f * bow(2 * v - 1));
                    });
                    if (pickup)
                        b.trim(24, .014f, graphite, [&](float u) {
                            return face(-1, d * .41f + .051f * std::cos(u * kPi), sill + .041f,
                                        .103f + .077f * std::sin(u * kPi));
                        });
                }
            } else {
                for (float d : sides)
                    a.trim(32, .004f, black, [&](float t) {
                        float z = lerpf(base, top, t);
                        return face(1, d * (pickup || van ? .659f : .621f), z, .002f);
                    });
                a.oval(face(1, 0, top - .135f, .009f), {.024, .152, .037}, plastic, .48f);
                a.box(face(1, 0, top - .124f, .035f), {.015, .147, .014}, graphite);
                if (van) a.trim(28, .005f, black, [&](float t) { return skin(.5f, t); });
                if (pickup) {
                    b.patch(52, 9, plastic, [&](float u, float v) {
                        auto p = valance(.066f + .868f * u, .845f);
                        return p + Vec3{.104f * v, 0, .008f * std::sin(kPi * v)};
                    });
                    for (float t : {.24f, .51f, .78f})
                        b.trim(52, .004f, graphite, [&](float u) {
                            return valance(.066f + .868f * u, .845f) + Vec3{.104f * t, 0, .009};
                        });
                }
                geom_ops::append_mesh(
                    a.mesh, geom_ops::make_hollow_cylinder(.036f, .041f, .593f, 36, 1, graphite, bumper),
                    at({end - .383f, .587f, sill - .085f}) * Mat4::rotation_y(kHalfPi));
            }
            for (float d : sides) optics(a.as(lamp).local(Mat4::scale({1, d, 1})), s, top, span + .013f);
            plate(a.as(trim), s, head ? sill + .134f : base + .118f, head ? .099f : .034f);
            a.as(trim).trim(66, .0045f, black, [&](float u) { return skin(u, .996f); });
        }
    }

    void bed() {
        auto a = group("Double-wall pickup box", cargo);
        float floor = .827f, start = cabinEnd + .059f, stop = end - .05f, mid = (start + stop) / 2;
        a.box({mid, 0, floor - .044f}, {stop - start, 1.77, .088}, plastic, .011f);
        drift(
            a,
            [&](float u, float v) { return Vec3{lerpf(start, stop, u), (2 * v - 1) * .77f, floor + .006f}; },
            .083f);
        for (int i = -10; i <= 10; i++)
            a.box({mid, i * .072f, floor}, {stop - start, .042, .034}, plastic, .013f);
        a.box({cabinEnd + .004f, 0, .833f}, {.078, 1.721, .831}, paint, .026f);
        a.box({start, 0, (floor + belt) / 2}, {.061, 1.623, belt - floor + .021f}, plastic);
        a.box({stop, 0, (floor + belt) / 2}, {.112, 1.63, belt - floor + .033f}, plastic);
        a.patch(48, 12, plastic, [&](float u, float v) {
            float q = 2 * u - 1;
            Vec3 p = face(1, q * sideY(end, shoulder(end)), shoulder(end));
            p.z += .061f * bow(q) + .006f;
            return lerp(Vec3{end - .084f, .783f * q, belt + .041f}, p, v);
        });
        for (float s : sides) {
            auto f = a.local(Mat4::scale({1, s, 1}));
            f.box({mid, .803f, 1.048}, {stop - start, .072, .464}, plastic, .014f);
            f.oval({rear, .766f, .792f}, {.44, .154, .186}, plastic, .54f);
            f.patch(64, 8, plastic, [&](float u, float v) {
                float x = lerpf(start, end, u), z = shoulder(x);
                return Vec3{x, lerpf(.761f, sideY(x, z) + .009f, v), z + .016f * std::sin(kPi * v) + .004f};
            });
            f.box({mid, .78, belt + .017f}, {stop - start, .051, .054}, plastic, .012f);
            for (float x : {start + .144f, stop - .141f}) {
                f.trim(24, .008f, alloy, [&](float u) {
                    return Vec3{x + .046f * std::cos(u * kPi), .77f - .048f * std::sin(u * kPi), 1.157f};
                });
            }
        }
    }

    void rack() {
        auto a = group("Roof carriers and tailgate", cargo);
        if (van)
            for (int j = -4; j <= 4; j++) {
                a.patch(38, 8, paint, [&](float u, float v) {
                    return roof(.104f + .817f * u, .157f * j + .046f * (v - .5f)) +
                           Z * (.009f * std::sin(kPi * v) * smoothstep(0, .027f, std::min(u, 1 - u)));
                });
            }
        for (float s : sides) {
            a.trim(
                54, van ? .022f : .032f, van ? alloy : graphite,
                [&](float t) {
                    return roof(.076f + .852f * t, s * .842f) +
                           Z * (.024f + .064f * smoothstep(0, .091f, std::min(t, 1 - t)));
                },
                14);
            for (float t : {.131f, .492f, .865f}) {
                auto p = roof(t, s * .842f);
                a.box(p + Z * .039f, {.172, .079, .102}, plastic, .022f);
            }
        }
        for (float t : {.167f, .509f, .831f}) {
            if (!van && t == .509f) continue;
            auto p = roof(t, .842f) + Z * .122f;
            float half = van ? width : p.y + .038f;
            a.box({p.x, 0, p.z}, {.072f, 2 * half, .042f}, van ? alloy : plastic, .014f);
            if (van)
                for (float s : sides) a.box({p.x, s * half, p.z + .057f}, {.055, .043, .163}, alloy);
        }
        if (van) {
            a.patch(6, 44, paint,
                    [&](float u, float t) { return endWindow(true, (u - .5f) * .088f, t) + X * .009f; });
            a.trim(40, .007f, black, [&](float t) { return endWindow(true, 0, t) + X * .019f; });
        } else {
            a.box(roof(1, 0) + Vec3{.027f, 0, -.036f}, {.155, 1.39, .055}, paint, .024f);
            a.box(roof(1, 0) + Vec3{.103f, 0, -.048f}, {.015, .433, .017}, red);
            a.trim(28, .012f, plastic,
                   [&](float t) { return endWindow(true, .682f * t, .138f) + X * .014f; });
        }
    }

    void parking() {
        auto& hint = asset.terrain_hint;
        hint.ground_material = hint.accent_material = mat_id(B::AsphaltWeathered);
        hint.scatter_grass = false;
        hint.slope_deg = hint.relief_amplitude = hint.accent_radius = 0;
        hint.preferred_target_z = height * .47f;
        hint.preferred_camera_dist = 7;
        CutoutVolume pad;
        pad.half_extents = {5.4, 5.4, .1};
        pad.target_z = -.003f;
        asset.cutouts.push_back(pad);
        auto a = group("Tire-polished asphalt and faded bay markings", ground);
        a.patch(140, 94, hint.ground_material,
                [](float u, float v) { return Vec3{(u - .5f) * 6.6f, (v - .5f) * 3.58f, 0}; });
        for (size_t i = 0; i < a.mesh.positions.size(); i++) {
            Vec3 p = a.mesh.positions[i];
            float oil = bell((p.x - front) * 2.6f) * bell(p.y * 3.3f);
            float lane = bell((std::abs(p.y) - track) / .16f);
            auto& t = a.mesh.attrs[i];
            t.moisture = .36f * oil + .12f * lane;
            t.color_jitter =
                .61f * gradient_noise(p * 1.8f) + .53f * gradient_noise(p * 13) - .42f * lane - .741f * oil;
        }
        auto stripe = asset.custom_materials.get(hint.ground_material);
        stripe.name = "worn_traffic_paint";
        stripe.reflectance = Spectrum12::from_rgb_and_nir({.431, .414, .36}, .417);
        Mat line = asset.custom_materials.register_material(stripe);
        for (float s : sides)
            a.patch(314, 7, line, [&](float u, float v) {
                Vec3 p = {6.16f * u - 3.08f, s * 1.454f + .107f * (v - .5f) + .026f * u, 0};
                p.z = .0012f + .0029f * gradient_noise(p * 45) + .0011f * gradient_noise(p * 9);
                return p;
            });
    }

    void build() {
        auto a = group("Fenders, doors and deck", body);
        lids(a, -end, cowl);
        if (sedan) lids(a, cabinEnd, end);
        for (float s : sides) {
            auto f = a.local(Mat4::scale({1, s, 1}));
            panels(f);
            spray(f, seed.child("spray", s > 0));
        }
        a.as(bumper).box({0, 0, sill + .02f}, {2 * end, 2 * (track - section * .94f), .162}, black, .043f);
        for (float hub : {front, rear})
            a.as(bumper).rod({hub, -track, axle}, {hub, track, axle}, .054f, graphite);
        ends();
        greenhouse();
        interior();
        if (pickup || van) {
            group("High mount stop lamp", lamp)
                .box(endWindow(true, 0, .97f) + X * .019f, {.045, .387, .043}, red, .009f);
        }
        if (pickup) bed();
        if (suv || van) rack();
        wheels();
        if (params.get_float("parking_pad", 1) > 0)
            parking();
        else
            asset.terrain_hint.enabled = false;
        Vec3 offset = Rng(seed.child("dust")).unit_sphere() * 17;
        for (auto& m : asset.meshes)
            for (size_t i = 0; i < m.positions.size(); i++) {
                Vec3 p = m.positions[i];
                auto& t = m.attrs[i];
                t.height_above_ground = std::max(0.f, p.z);
                if (p.z < .02f) continue;
                float dist = std::hypot(std::min(std::abs(p.x - front), std::abs(p.x - rear)), p.z - axle);
                float archDust = bell((dist - opening) / .112f);
                float dust = std::exp(-4.7f * std::max(0.f, t.height_above_ground - sill));
                float splash = saturate((dust + archDust) * (.91f + .71f * gradient_noise(p * 12 + offset) +
                                                             .47f * gradient_noise(p * 40)));
                t.wear = wear * (.057f + .923f * splash);
                t.drip_factor = wear * splash * .49f;
                t.moisture = .29f * wet * splash;
                t.color_jitter = .53f * splash * wear;
                t.sky_exposure = smoothstep(belt - .08f, belt + .33f, p.z);
            }
        asset.bounds = geom_ops::compute_asset_bounds(asset);
        asset.estimated_mass_kg = mass;
    }
};

bool generate(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& asset) {
    asset = {};
    asset.asset_name = "suburban_vehicle";
    asset.category = "vehicle";
    auto style = params.get_string("style", "pickup");
    if (style != "pickup" && style != "suv" && style != "sedan" && style != "van") return false;
    Vehicle vehicle{dimensions(style), asset, seed, env, params, style};
    vehicle.build();
    return true;
}
} // namespace
SIERRA_DEFINE_ASSET(
    "suburban_vehicle", "vehicle",
    "Crew pickup, midsize SUV, fastback sedan or commercial van with spectral clearcoat and loaded tires",
    generate)
