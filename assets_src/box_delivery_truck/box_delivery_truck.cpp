#include "sierra/geom_ops.hpp"
#include "sierra/plugin.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <initializer_list>
#include <string>
#include <utility>
#include <vector>

namespace {
using namespace sierra;
using B = BuiltinMaterial;
using Mat = MaterialId;
constexpr Vec3 X{1, 0, 0}, Y{0, 1, 0}, Z{0, 0, 1};
constexpr float sides[]{-1, 1};

float sq(float x) { return x * x; }
float bell(float x) { return std::exp(-x * x); }
Mat4 at(Vec3 p) { return Mat4::translation(p); }
Mat4 aim(Vec3 p, Vec3 dir) {
    auto b = Basis::from_normal(dir);
    return Mat4::from_basis(b.tangent, b.bitangent, b.normal, p);
}
// Clamped uniform cubic B-spline. Interpolates the first and last control point.
template <size_t N>
Vec2 spline(const std::array<Vec2, N>& ctrl, float t) {
    float s = clampf(t, 0, 1) * (N + 1);
    int i = std::min(int(s), int(N));
    float f = s - i, g = 1 - f;
    float w[]{g * g * g / 6, (3 * f * f * f - 6 * f * f + 4) / 6, (3 * g * g * g - 6 * g * g + 4) / 6,
              f * f * f / 6};
    Vec2 p;
    for (int j = 0; j < 4; j++) p += ctrl[std::clamp(i + j - 2, 0, int(N) - 1)] * w[j];
    return p;
}

// Vehicle space: x = 0 at the front bumper and grows toward the tail, z = 0 on
// the pavement. One side is authored in +Y and mirrored.
struct Assembly {
    Mesh& mesh;
    PartId part;
    Mat4 frame{};
    Assembly local(Mat4 xf) const { return {mesh, part, frame * xf}; }
    Assembly as(PartId id) const { return {mesh, id, frame}; }
    Assembly side(float s) const { return local(Mat4::scale({1, s, 1})); }

    void box(Vec3 p, Vec3 size, Mat mat, float bevel = .004f) const {
        geom_ops::append_mesh(mesh, geom_ops::make_beveled_box(size * .5f, bevel, mat, part), frame * at(p));
    }
    void rod(Vec3 p, Vec3 q, float r, Mat mat, int n = 12) const {
        geom_ops::append_mesh(mesh, geom_ops::make_cylinder(r, r, length(q - p), n, 1, mat, part),
                              frame * aim(p, q - p));
    }
    template <class F>
    void patch(int cols, int rows, Mat mat, F point, bool flip = false) const {
        geom_ops::append_mesh(mesh, grid(cols, rows, mat, point, flip), frame);
    }
    // Body panels face away from the longitudinal spine of the vehicle.
    template <class F>
    void skin(int cols, int rows, Mat mat, F point) const {
        auto m = grid(cols, rows, mat, point, false);
        Vec3 lo = m.positions[0], hi = lo;
        for (Vec3 p : m.positions) lo = vmin(lo, p), hi = vmax(hi, p);
        Vec3 spine{(lo.x + hi.x) * .5f, 0, std::min(1.5f, (lo.z + hi.z) * .5f)};
        if (hi.x - lo.x < .3f) spine.x += .8f * (lo.x < 2 ? 1.f : -1.f);
        float facing = 0;
        for (size_t i = 0; i + 2 < m.indices.size(); i += 3) {
            Vec3 a = m.positions[m.indices[i]], b = m.positions[m.indices[i + 1]],
                 c = m.positions[m.indices[i + 2]];
            facing += dot(cross(b - a, c - a), a - spine);
        }
        if (facing < 0)
            for (size_t i = 0; i + 2 < m.indices.size(); i += 3)
                std::swap(m.indices[i + 1], m.indices[i + 2]);
        geom_ops::append_mesh(mesh, m, frame);
    }
    void tube(std::vector<Vec3> pts, float r, Mat mat, int n = 10, float bend = 0) const {
        if (bend > 0) {
            std::vector<Vec3> soft{pts.front()};
            for (size_t i = 1; i + 1 < pts.size(); i++) {
                Vec3 a = pts[i - 1] - pts[i], b = pts[i + 1] - pts[i];
                Vec3 p = pts[i] + normalize(a) * std::min(bend, .48f * length(a));
                Vec3 q = pts[i] + normalize(b) * std::min(bend, .48f * length(b));
                for (int j = 0; j <= 6; j++) {
                    float t = j / 6.f;
                    soft.push_back(lerp(lerp(p, pts[i], t), lerp(pts[i], q, t), t));
                }
            }
            soft.push_back(pts.back());
            pts = std::move(soft);
        }
        // Rotation-minimizing frame keeps the section from twisting at corners.
        Vec3 axis{};
        int last = int(pts.size()) - 1;
        patch(n, last, mat, [&](float u, float v) {
            int i = int(std::lround(v * last));
            Vec3 dir = normalize(pts[std::min(i + 1, last)] - pts[std::max(i - 1, 0)]);
            if (u == 0)
                axis = i == 0 ? Basis::from_normal(dir).tangent : normalize(axis - dir * dot(axis, dir));
            return pts[i] + r * (axis * std::cos(u * kTwoPi) + cross(dir, axis) * std::sin(u * kTwoPi));
        });
    }
    template <class F>
    void trim(int n, float r, Mat mat, F path, int count = 6) const {
        std::vector<Vec3> pts;
        for (int i = 0; i <= n; i++) pts.push_back(path(float(i) / n));
        tube(std::move(pts), r, mat, count);
    }
    void oval(Vec3 p, Vec3 r, Mat mat, float shape = .78f, int n = 24) const {
        auto power = [=](float k) { return std::copysign(std::pow(std::abs(k), shape), k); };
        patch(n, n / 2, mat, [&](float u, float v) {
            float a = u * kTwoPi, b = (v - .5f) * 3.1414f, c = power(std::cos(b));
            return p + r * Vec3{power(std::cos(a)) * c, power(std::sin(a)) * c, power(std::sin(b))};
        });
    }
    // Profile is (distance along local Z, radius). Sharp corners keep split normals.
    void lathe(Mat4 xf, const std::vector<Vec2>& prof, Mat mat, int n = 40) const {
        auto placed = local(xf);
        size_t from = 0;
        for (size_t i = 1; i < prof.size(); i++) {
            bool crease = i + 1 == prof.size();
            if (!crease) {
                Vec2 a = prof[i] - prof[i - 1], b = prof[i + 1] - prof[i];
                crease = dot(a, b) < .8f * length(a) * length(b);
            }
            if (!crease) continue;
            int rows = int(i - from);
            placed.patch(n, rows, mat, [&](float u, float v) {
                Vec2 p = prof[from + size_t(std::lround(v * rows))];
                return Vec3{p.y * std::cos(u * kTwoPi), p.y * std::sin(u * kTwoPi), p.x};
            });
            from = i;
        }
    }

private:
    template <class F>
    Mesh grid(int cols, int rows, Mat mat, F& point, bool flip) const {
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
        return m;
    }
};

struct TireSize {
    float radius, section, rim;
};

struct Rig {
    AssetGeometry& asset;
    Seed seed;
    const EnvState& env;
    const AssetParams& params;
    TireSize tire;
    float wear = saturate(.7f * env.weathering + .3f * env.age), wet = saturate(env.moisture),
          burn = saturate(env.burn_severity), snowfall = saturate(env.snow_load);
    float axle = tire.radius - .016f;
    PartId body = asset.register_part("Cab sheet metal and hood", "vehicle.body");
    PartId trim = asset.register_part("Brightwork, mirrors and seals", "vehicle.trim");
    PartId window = asset.register_part("Safety glazing", "vehicle.glass");
    PartId cabin = asset.register_part("Cab interior", "vehicle.interior");
    PartId lamp = asset.register_part("Lamps and reflectors", "vehicle.lamp");
    PartId rubber = asset.register_part("Radial truck tires", "vehicle.tire");
    PartId wheel = asset.register_part("Disc wheels and hubs", "vehicle.wheel");
    PartId chassis = asset.register_part("Frame, axles and tanks", "vehicle.chassis");
    PartId cargo = asset.register_part("Cargo box and liftgate", "vehicle.cargo");
    PartId ground = asset.register_part("Paved bay", "ground.asphalt");

    Assembly group(const char* name, PartId part) {
        auto& m = asset.meshes.emplace_back();
        m.name = name;
        return {m, part};
    }
    Mat finish(const char* name, Vec3 rgb, float nir, float rough, float metal = 0, float coat = 0) {
        auto m = asset.custom_materials.get(metal > 0 ? mat_id(B::GalvanizedSteel) : mat_id(B::DarkInterior));
        m.name = std::string("box_delivery_truck_") + name;
        m.micro_detail = MicroDetailType::None;
        m.reflectance =
            Spectrum12::from_rgb_and_nir(lerp(rgb, {.021f, .018f, .016f}, burn), lerpf(nir, .03f, burn));
        // Dust barely lightens deep recesses and bright plate; it dulls mid tones.
        float value = luminance(rgb),
              dull = lerpf(.1f, .5f, smoothstep(.004f, .07f, value)) * (metal > .9f ? .4f : 1.f);
        m.weathering_tint = lerp(rgb * .6f, {.17f, .13f, .09f}, dull);
        m.roughness = lerpf(rough, .9f, burn);
        m.roughness_variation = .06f;
        m.moisture_darkening = .13f;
        m.metallic = metal * (1 - burn);
        m.coat_weight = coat * (1 - burn);
        m.coat_roughness = .1f;
        return asset.custom_materials.register_material(m);
    }
    // Fleet sheet carries faint grain and tonal drift; cab basecoat stays clean.
    Mat enamel(const char* name, Vec3 rgb, float metal = .05f, float coat = .85f, bool sheet = true) {
        Mat id = finish(name, rgb, .06f + .84f * (rgb.x * .5f + rgb.y * .35f + rgb.z * .15f),
                        .25f + .12f * wear, 0, coat - .3f * wear);
        auto m = asset.custom_materials.get(id);
        if (sheet) m.micro_detail = MicroDetailType::CorrugatedMetal;
        m.bump_scale = 420;
        m.bump_strength = .012f;
        m.metallic = metal * (1 - burn);
        m.coat_roughness = .06f + .09f * wear * (1 - wet);
        m.weathering_tint = lerp(rgb, {.2f, .15f, .095f}, .55f);
        return asset.custom_materials.set_material(m);
    }
    Mat pane(const char* name, float t) {
        auto m = asset.custom_materials.get(mat_id(B::ArchitecturalGlass));
        m.name = std::string("box_delivery_truck_") + name;
        m.transmittance =
            Spectrum12::from_rgb_and_nir(Vec3{.86f, .97f, .96f} * t * (1 - .8f * burn), .52f * t);
        return asset.custom_materials.register_material(m);
    }
    Vec3 paintColor(Vec3 c) const {
        std::string name = params.get_string("paint_preset");
        if (name == "white") c = {.62f, .62f, .6f};
        if (name == "crimson") c = {.26f, .008f, .01f};
        if (name == "navy") c = {.012f, .03f, .1f};
        if (name == "forest_green") c = {.014f, .085f, .042f};
        if (name == "yellow") c = {.6f, .3f, .012f};
        if (name == "orange") c = {.56f, .115f, .008f};
        if (name == "silver") c = {.35f, .36f, .38f};
        if (name == "black") c = {.012f, .012f, .014f};
        return clamp({params.get_float("paint_r", c.x), params.get_float("paint_g", c.y),
                      params.get_float("paint_b", c.z)},
                     0, .75f);
    }
    Mat glass = pane("laminated_glass", .78f), clear = pane("lens_cover", .95f),
        smoke = pane("tinted_glass", .33f);
    Mat black = finish("shadow_black", {.005f, .005f, .005f}, .01f, .95f);
    Mat plastic = finish("moulded_plastic", {.014f, .014f, .015f}, .04f, .55f);
    Mat frame = finish("frame_enamel", {.02f, .02f, .021f}, .04f, .5f, 0, .2f);
    Mat chrome = finish("bright_chrome", {.6f, .62f, .64f}, .64f, .075f, .97f);
    Mat alloy = finish("polished_aluminum", {.56f, .57f, .58f}, .6f, .24f, .92f);
    Mat mill = finish("mill_aluminum", {.42f, .425f, .43f}, .47f, .42f, .75f);
    Mat iron = finish("cast_iron", {.075f, .068f, .06f}, .11f, .62f, .5f);
    Mat zinc = finish("plated_hardware", {.33f, .33f, .32f}, .37f, .4f, .8f);
    Mat red = finish("red_lens", {.36f, .006f, .008f}, .3f, .18f, 0, .8f);
    Mat amber = finish("amber_lens", {.62f, .15f, .006f}, .4f, .2f, 0, .8f);
    Mat opal = finish("clear_reflector", {.68f, .7f, .7f}, .68f, .2f, 0, .8f);
    Mat cloth = finish("seat_fabric", {.045f, .043f, .042f}, .15f, .85f);
    Mat dash = finish("dash_vinyl", {.034f, .034f, .036f}, .08f, .68f);
    Mat hose = finish("rubber_hose", {.012f, .012f, .012f}, .03f, .7f);
    Mat snow = finish("settled_snow", {.82f, .86f, .9f}, .74f, .88f);

    template <class F>
    void drift(Assembly a, int nu, int nv, F surface, float depth) {
        if (snowfall <= 0) return;
        a.skin(nu, nv, snow, [&](float u, float v) {
            Vec3 p = surface(u, v);
            float margin = std::min({u, v, 1 - u, 1 - v});
            float h = depth * snowfall * (1 + .22f * gradient_noise(p * 5) + .1f * gradient_noise(p * 19));
            return p + Z * lerpf(-.004f, h, smoothstep(0, .08f, margin));
        });
    }

    // Outward is +Y with the axle on the local origin.
    uint32_t tireModel(bool drive) {
        Prototype proto;
        proto.name = drive ? "Lug-tread drive tire" : "Rib-tread highway tire";
        Assembly a{proto.meshes.emplace_back(), rubber};
        float R = tire.radius, h = tire.section * .5f, rim = tire.rim;
        auto compound = [&](const char* name, float value) {
            auto m = asset.custom_materials.get(
                finish(name, Vec3{1.f, .97f, .92f} * (value * (1 - .4f * wet)), .05f, .84f - .3f * wet));
            m.micro_detail = MicroDetailType::CorrugatedMetal;
            m.bump_scale = 230;
            m.bump_strength = .1f;
            m.weathering_tint = {.052f, .044f, .035f};
            return asset.custom_materials.set_material(m);
        };
        Mat wall = compound(drive ? "drive_sidewall" : "rib_sidewall", .021f);
        Mat tread = compound(drive ? "drive_tread" : "rib_tread", .03f);
        // The bottom sidewall spreads as the crown flattens under axle load.
        auto loaded = [&](float t, float y, float r) {
            Vec3 p{std::sin(t) * r, y, std::cos(t) * r};
            p.y *= 1 + .05f * bell((p.z + axle) / .07f);
            p.z = std::max(-axle, p.z);
            return p;
        };
        auto lathe = [&](Mat mat, const std::vector<Vec2>& profile, int n = 112) {
            int rows = int(profile.size()) - 1;
            a.patch(n, rows, mat, [&](float u, float v) {
                Vec2 p = profile[size_t(std::lround(v * rows))];
                return loaded(u * kTwoPi, p.x, p.y);
            });
        };
        float groove = drive ? .021f : .014f;
        lathe(black, {{-.77f * h, R - groove}, {.77f * h, R - groove}});
        for (float s : sides) {
            lathe(wall, {{.76f * h * s, R - groove},
                         {.79f * h * s, R - .006f},
                         {.86f * h * s, R - .022f},
                         {.92f * h * s, R - .05f},
                         {.97f * h * s, lerpf(rim, R, .66f)},
                         {h * s, lerpf(rim, R, .48f)},
                         {.985f * h * s, lerpf(rim, R, .3f)},
                         {.92f * h * s, rim + .032f},
                         {.86f * h * s, rim + .014f},
                         {.8f * h * s, rim - .006f}});
            for (float k : {.24f, .57f, .74f}) {
                float r = lerpf(rim, R, k), y = h * s * (k < .3f ? .975f : k < .6f ? 1.0f : .952f);
                lathe(wall, {{y - .003f * s, r - .004f}, {y + .003f * s, r}, {y - .003f * s, r + .004f}}, 72);
            }
            // Raised size and brand moulding, abstracted to unreadable bars.
            for (int j = 0; j < 60; j++) {
                if (j % 15 > 8) continue;
                float t = kTwoPi * j / 60;
                a.patch(3, 3, wall, [&](float u, float v) {
                    float r = lerpf(rim, R, .41f) + (v - .5f) * .032f;
                    float lift = u > 0 && u < 1 && v > 0 && v < 1 ? .005f : 0;
                    return loaded(t + .062f * u, s * (h * .997f + lift), r);
                });
            }
        }
        int ribs = 5, pitches = drive ? 44 : 80;
        for (int j = 0; j < ribs; j++)
            for (int i = 0; i < pitches; i++) {
                float mid = (j - 2) * .305f, half = drive ? .134f : .132f, fill = drive ? .8f : .955f;
                float skew = drive ? .32f * (j % 2 ? 1 : -1) : .08f;
                auto block = [&](float u, float v, float depth) {
                    float y = mid + half * (2 * v - 1);
                    float t = kTwoPi *
                              (i + u * fill + (drive ? .5f * (j % 2) : .21f * j) + skew * (v - .5f)) /
                              pitches;
                    return loaded(t, y * h, R - .009f * std::pow(std::abs(y), 4.f) - depth);
                };
                a.patch(3, 2, tread, [&](float u, float v) { return block(u, v, 0); });
                for (float k : {0.f, 1.f}) {
                    a.patch(3, 1, wall, [&](float u, float v) { return block(u, k, groove * v); });
                    if (drive) a.patch(2, 1, wall, [&](float u, float v) { return block(k, u, groove * v); });
                }
            }
        return asset.add_prototype(std::move(proto));
    }

    // Hub-piloted ten-stud wheel. Steer discs crown outward past the bead, drive
    // discs dish in to the mounting face between the duals.
    uint32_t wheelModel(bool dished, Mat disc, Mat hub, int holes = 10) {
        Prototype proto;
        proto.name = dished ? "Dual wheel with axle hub" : "Steer wheel with oil hub";
        Assembly a{proto.meshes.emplace_back(), wheel};
        float r = tire.rim, w = tire.section * .39f, k = r / .286f;
        Mat4 out = Mat4::rotation_x(-kHalfPi);
        float face = dished ? -.15f : .1f, root = dished ? -.03f : .035f;
        a.lathe(out,
                {{w - .005f, r + .001f},
                 {w + .004f, r + .014f},
                 {w + .009f, r + .013f},
                 {w + .009f, r + .004f},
                 {w, r - .008f},
                 {w - .022f, r - .014f},
                 {root + .012f, r - .024f},
                 {root - .02f, r - .03f}},
                disc, 72);
        a.lathe(out, {{-w, r}, {root, r - .012f}}, black, 48);
        float r0 = .163f * k, r1 = r - .026f;
        // Ring between bolt pad and rim, pierced by oval hand holes.
        float hr = .5f * (r0 + r1) + .004f, hh = .03f * k, step = kTwoPi / holes;
        auto dish = [&](float t, float rad, float depth) {
            float s = saturate((rad - r0) / (r1 - r0));
            float y = lerpf(face, root, s * s * (1.7f - .7f * s)) - depth;
            return Vec3{std::sin(t) * rad, y, std::cos(t) * rad};
        };
        auto gap = [&](float rad) {
            float q = (rad - hr) / hh;
            return std::abs(q) < 1 ? .3f * step * std::sqrt(1 - q * q) : 0.f;
        };
        for (int i = 0; i < holes; i++) {
            float t0 = i * step;
            auto web = [&](float u, float v, float depth) {
                float rad = lerpf(r0, r1, .5f - .5f * std::cos(v * kPi)), g = gap(rad);
                return dish(t0 + lerpf(g, step - g, u), rad, depth);
            };
            a.patch(8, 18, disc, [&](float u, float v) { return web(u, v, 0); });
            for (float u : {0.f, 1.f})
                a.patch(18, 1, black, [&](float v, float d) { return web(u, v, .016f * d); });
        }
        a.lathe(out, {{face, r0}, {face + .003f, r0 - .004f}, {face + .003f, .088f * k}}, disc, 48);
        a.lathe(out, {{face - .012f, r1}, {face - .012f, .05f}}, black, 24);
        for (int i = 0; i < 10; i++) {
            float t = (i + .5f) * kTwoPi / 10;
            Vec3 p{std::sin(t) * .1425f * k, face, std::cos(t) * .1425f * k};
            a.rod(p, p + Y * .008f, .021f * k, zinc, 12);
            a.rod(p + Y * .008f, p + Y * .035f, .0165f * k, hub, 6);
            a.rod(p + Y * .035f, p + Y * .052f, .0105f * k, zinc, 8);
        }
        if (dished) {
            a.lathe(out,
                    {{face, .112f * k},
                     {face + .15f, .1f * k},
                     {face + .165f, .106f * k},
                     {face + .19f, .106f * k},
                     {face + .2f, .098f * k},
                     {face + .2f, .045f * k},
                     {face + .222f, .04f * k},
                     {face + .222f, 0}},
                    hub, 36);
            for (int i = 0; i < 8; i++) {
                float t = i * kTwoPi / 8;
                Vec3 p{std::sin(t) * .078f * k, face + .2f, std::cos(t) * .078f * k};
                a.rod(p, p + Y * .018f, .0115f * k, zinc, 6);
            }
            a.lathe(out, {{-.2f, .208f * k}, {-.42f, .212f * k}, {-.42f, .08f}}, iron, 36);
        } else {
            a.lathe(out,
                    {{face, .108f * k},
                     {face + .03f, .1f * k},
                     {face + .034f, .086f * k},
                     {face + .072f, .08f * k},
                     {face + .09f, .066f * k},
                     {face + .094f, .03f * k},
                     {face + .098f, .026f * k},
                     {face + .098f, 0}},
                    hub, 36);
            a.lathe(out, {{-.03f, .205f * k}, {-.2f, .208f * k}, {-.2f, .06f}}, iron, 36);
        }
        return asset.add_prototype(std::move(proto));
    }

    struct Hub {
        float x, y;  // y is the centre plane of the outer tire
        bool dual;
    };
    // Duals sit 0.34 m apart. Valve and lug phase differ from wheel to wheel.
    void mount(const std::vector<Hub>& hubs, Mat disc, Mat hubMat, float steerDeg, float spacing = .34f) {
        InstanceGroup steer, drive, front, rear;
        steer.prototype_index = tireModel(false);
        drive.prototype_index = tireModel(true);
        front.prototype_index = wheelModel(false, disc, hubMat);
        rear.prototype_index = wheelModel(true, disc, hubMat);
        Rng rng(seed.child("wheel phase"));
        for (auto h : hubs)
            for (float s : sides) {
                Mat4 xf = at({h.x, s * h.y, axle}) *
                          Mat4::rotation_z((h.dual ? 0 : deg_to_rad(steerDeg)) + (s < 0 ? kPi : 0));
                // Tire flats stay on the pavement, so only the disc takes the phase.
                float phase = rng.range(0, kTwoPi);
                (h.dual ? drive : steer).add(xf);
                if (h.dual) drive.add(xf * at({0, -spacing, 0}));
                (h.dual ? rear : front).add(xf * Mat4::rotation_y(phase));
            }
        for (auto* g : {&steer, &drive, &front, &rear}) asset.instances.push_back(std::move(*g));
    }

    void marker(Assembly a, Vec3 p, Vec3 n, Mat lens, float r = .032f) {
        n = normalize(n);
        auto l = a.as(lamp).local(aim(p, n));
        l.lathe({}, {{0, r + .008f}, {.007f, r + .007f}, {.008f, r}}, plastic, 18);
        l.lathe({}, {{.004f, r}, {.014f, r * .8f}, {.018f, 0}}, lens, 18);
    }
    void roundLamp(Assembly a, Vec3 p, Vec3 n, Mat lens, float r = .053f) {
        auto l = a.as(lamp).local(aim(p, n));
        l.lathe({}, {{-.01f, r + .012f}, {.008f, r + .011f}, {.012f, r + .002f}, {.006f, r}}, hose, 28);
        for (int i = 0; i < 5; i++) {
            float q = r * (1 - i * .2f);
            l.lathe(
                {},
                {{.006f + .002f * i, q}, {.012f + .002f * i, q - .1f * r}, {.008f + .002f * i, q - .2f * r}},
                lens, 28);
        }
    }
    void digits(Assembly a, const std::string& text, float height, Mat mat) {
        constexpr int masks[]{63, 6, 91, 79, 102, 109, 125, 7, 127, 111};
        float w = .5f * height, t = .15f * height, pitch = .78f * height;
        for (size_t i = 0; i < text.size(); i++) {
            float x = (i - .5f * (text.size() - 1)) * pitch;
            int mask = masks[text[i] - '0'];
            constexpr float px[]{0, 1, 1, 0, -1, -1, 0}, py[]{1, .5f, -.5f, -1, -.5f, .5f, 0};
            for (int j = 0; j < 7; j++)
                if (mask >> j & 1) {
                    bool flat = j % 3 == 0;
                    a.box({x + px[j] * .5f * (w - t), py[j] * .5f * (height - t), 0},
                          {flat ? w : t, flat ? t : .5f * height, .002f}, mat, 0);
                }
        }
    }
    void licence(Assembly a, Mat4 xf) {
        auto p = a.as(trim).local(xf);
        p.box({0, 0, -.004f}, {.33f, .176f, .008f}, plastic);
        p.box({0, 0, .001f}, {.305f, .152f, .004f}, opal);
        p.box({0, .056f, .004f}, {.28f, .016f, .002f}, frame, 0);
        Rng rng(seed.child("registration"));
        std::string number;
        for (int i = 0; i < 6; i++) number += char('0' + rng.range_int(0, 9));
        digits(p.local(at({0, -.012f, .004f})), number, .062f, frame);
    }
    void mudflap(Assembly a, float x, float y, float top, float low, float width = .6f) {
        float lean = .05f + .22f * env.wind_damage;
        a.patch(10, 14, hose, [&](float u, float v) {
            float wave = .012f * std::sin(u * 9 + y * 7) * v;
            return Vec3{x + lean * v * v + wave, y + width * (u - .5f), lerpf(top, low, v)};
        });
        a.rod({x - .01f, y - .5f * width - .02f, top + .005f},
              {x - .01f, y + .5f * width + .02f, top + .005f}, .014f, zinc, 8);
        a.patch(1, 1, zinc, [&](float u, float v) {
            return Vec3{x + lean + .006f, y + width * (u - .5f), low + .05f * v};
        });
    }
    // Alternating red and white retroreflective tape in 0.3 m blocks.
    template <class F>
    void conspicuity(Assembly a, float from, float to, F point, float h = .05f) {
        int n = std::max(1, int((to - from) / .3f));
        for (int i = 0; i < n; i++)
            a.as(lamp).patch(2, 1, i % 2 ? opal : red, [&](float u, float v) {
                return point(lerpf(from, to, (i + u * .98f) / n), h * (v - .5f));
            });
    }

    // Framed opening in a panel: a rounded glass edge set into the full sheet.
    // cx, cz are corner radii as fractions of the half opening.
    template <class F>
    void glazed(Assembly a, F f, Vec3 out, Mat pane, float l, float r, float b, float t, float cx, float cz,
                Mat sheet) {
        constexpr int n = 96;
        auto loop = [&](float u, float inset, bool inner) {
            float s = u * 4;
            int e = std::min(3, int(s));
            float k = 2 * (s - e) - 1;
            Vec2 q = e == 0 ? Vec2{k, -1} : e == 1 ? Vec2{1, k} : e == 2 ? Vec2{-k, 1} : Vec2{-1, -k};
            if (!inner) return Vec2{.5f + .5f * q.x, .5f + .5f * q.y};
            float ax = std::abs(q.x), ay = std::abs(q.y);
            bool horizontal = e % 2 == 0;
            float along = horizontal ? ax : ay, c1 = horizontal ? cx : cz;
            if (along > 1 - c1) {
                float th = (along - (1 - c1)) / c1 * (kPi / 4);
                if (!horizontal) th = kHalfPi - th;
                ax = 1 - cx + cx * std::sin(th);
                ay = 1 - cz + cz * std::cos(th);
            }
            q = {std::copysign(ax, q.x), std::copysign(ay, q.y)};
            return Vec2{lerpf(l, r, .5f + .5f * q.x * (1 - inset)),
                        lerpf(b, t, .5f + .5f * q.y * (1 - inset))};
        };
        a.skin(n, 5, sheet, [&](float u, float v) {
            Vec2 o = loop(u, 0, false), i = loop(u, 0, true);
            return f(lerpf(o.x, i.x, v), lerpf(o.y, i.y, v));
        });
        auto rim = [&](float u, float inset, float lift) {
            Vec2 p = loop(u, inset, true);
            return f(p.x, p.y) + out * lift;
        };
        a.as(trim).patch(n, 3, hose,
                         [&](float u, float v) { return rim(u, .035f * v, .004f - .016f * v * v); });
        a.as(trim).tube(
            [&] {
                std::vector<Vec3> pts;
                for (int i = 0; i <= n; i++) pts.push_back(rim(float(i) / n, 0, .003f));
                return pts;
            }(),
            .007f, hose, 6);
        a.as(window).skin(n, 6, pane, [&](float u, float v) {
            Vec2 p = loop(u, .035f, true), m{.5f * (l + r), .5f * (b + t)};
            return f(lerpf(m.x, p.x, v), lerpf(m.y, p.y, v)) - out * .012f;
        });
    }

    void saddleTank(Assembly a, float x0, float x1, float y, float r = .315f, float z = .69f) {
        float len = x1 - x0;
        a.lathe(aim({x0, y, z}, X),
                {{.02f, 0},
                 {.012f, r * .55f},
                 {0, r * .9f},
                 {.004f, r * .955f},
                 {.018f, r * .99f},
                 {.035f, r},
                 {len - .035f, r},
                 {len - .018f, r * .99f},
                 {len - .004f, r * .955f},
                 {len, r * .9f},
                 {len - .012f, r * .55f},
                 {len - .02f, 0}},
                alloy, 72);
        for (float t : {.2f, .8f}) {
            float x = lerpf(x0, x1, t);
            a.lathe(aim({x - .03f, y, z}, X),
                    {{0, r + .001f}, {0, r + .007f}, {.06f, r + .007f}, {.06f, r + .001f}}, chrome, 64);
            a.box({x, y - r * .75f, z - .12f}, {.09f, .36f, .5f}, frame, .012f);
        }
        a.lathe(aim({x0 + .24f, y + .1f, z + r * .93f}, normalize(Vec3{0, .32f, 1})),
                {{0, .06f},
                 {.03f, .06f},
                 {.032f, .052f},
                 {.034f, .062f},
                 {.058f, .06f},
                 {.064f, .05f},
                 {.064f, 0}},
                chrome, 28);
        // Clad step plate over the tank
        a.box({lerpf(x0, x1, .56f), y + .05f, z + r + .012f}, {.42f * len, .2f, .016f}, mill, .004f);
    }

    void bay(float length, float width, float stripeY) {
        auto& hint = asset.terrain_hint;
        hint.ground_material = hint.accent_material = mat_id(B::AsphaltWeathered);
        hint.scatter_grass = false;
        hint.slope_deg = hint.relief_amplitude = hint.accent_radius = 0;
        CutoutVolume pad;
        pad.center = {length * .5f, 0, 0};
        pad.half_extents = {length * .5f + 3.5f, width + 3.f, .1f};
        pad.target_z = -.003f;
        asset.cutouts.push_back(pad);
        auto a = group("Polished asphalt and bay markings", ground);
        int nu = int(length * 12), nv = int(width * 24);
        a.patch(nu, nv, hint.ground_material, [&](float u, float v) {
            return Vec3{lerpf(-.35f, length + .35f, u), width * (2 * v - 1), 0};
        });
        Vec3 shift = Rng(seed.child("ground")).unit_sphere() * 23;
        for (size_t i = 0; i < a.mesh.positions.size(); i++) {
            Vec3 p = a.mesh.positions[i];
            float drip = smoothstep(.16f, .55f, gradient_noise(p * 2.1f + shift)) * bell(p.y / .55f);
            float lane = bell((std::abs(p.y) - .98f) / .27f);
            auto& t = a.mesh.attrs[i];
            t.moisture =
                saturate(.55f * drip + .5f * wet * smoothstep(.05f, .4f, gradient_noise(p * .8f + shift)));
            t.color_jitter =
                .45f * gradient_noise(p * 1.7f) + .4f * gradient_noise(p * 11) - .22f * lane - .7f * drip;
        }
        auto paint = asset.custom_materials.get(hint.ground_material);
        paint.name = "box_delivery_truck_worn_bay_paint";
        paint.reflectance = Spectrum12::from_rgb_and_nir({.42f, .405f, .35f}, .41f);
        Mat line = asset.custom_materials.register_material(paint);
        for (float s : sides)
            a.patch(int(length * 14), 5, line, [&](float u, float v) {
                Vec3 p{lerpf(-.2f, length + .2f, u), s * stripeY + .1f * (v - .5f), 0};
                p.z = .0012f + .0028f * gradient_noise(p * 41) + .0012f * gradient_noise(p * 7);
                return p;
            });
    }

    // Road film follows spray: heavy low down and behind the wheels, streaked
    // under ledges, washed thin on roofs.
    void settle(const std::vector<Hub>& hubs) {
        AttrBakeOptions bake;
        bake.ao_samples = 8;
        bake.ao_radius = .7f;
        auto pavement = std::find_if(asset.meshes.begin(), asset.meshes.end(), [&](const Mesh& m) {
            return m.name == "Polished asphalt and bay markings";
        });
        std::vector<SurfaceAttrs> kept;
        if (pavement != asset.meshes.end()) kept = pavement->attrs;
        geom_ops::populate_surface_attrs(asset, bake);
        Vec3 shift = Rng(seed.child("dust")).unit_sphere() * 17;
        for (auto& m : asset.meshes) {
            if (m.name == "Polished asphalt and bay markings") {
                for (size_t i = 0; i < kept.size(); i++) {
                    m.attrs[i].moisture = kept[i].moisture;
                    m.attrs[i].color_jitter = kept[i].color_jitter;
                }
                continue;
            }
            for (size_t i = 0; i < m.positions.size(); i++) {
                Vec3 p = m.positions[i];
                auto& t = m.attrs[i];
                float near = 9;
                for (auto h : hubs)
                    near = std::min(
                        near, std::hypot(std::max(0.f, h.x - p.x) * 1.8f + std::max(0.f, p.x - h.x) * .7f,
                                         p.z - axle));
                float spray = bell((near - tire.radius) / .5f) + std::exp(-2.6f * std::max(0.f, p.z - .35f));
                float mottled = .75f + .7f * gradient_noise(p * 5 + shift) + .35f * gradient_noise(p * 27);
                float film = saturate(spray * mottled);
                float streak = saturate(gradient_noise(Vec3{p.x * 9, p.y * 9, p.z * .6f} + shift) + .1f);
                t.wear = wear * saturate(.06f + .85f * film + .22f * streak * (1 - t.sky_exposure));
                t.drip_factor = wear * (.4f * film + .3f * streak);
                t.moisture = .3f * wet * film;
                t.color_jitter = clampf(
                    t.color_jitter + .4f * film * wear + .07f * gradient_noise(p * 1.1f + shift), -1, 1);
            }
        }
        for (auto& proto : asset.prototypes)
            for (auto& m : proto.meshes)
                for (size_t i = 0; i < m.positions.size(); i++) {
                    Vec3 p = m.positions[i];
                    m.attrs[i].height_above_ground = std::max(0.f, p.z + axle);
                    m.attrs[i].wear = wear * saturate(.2f + .5f * gradient_noise(p * 14 + shift));
                    m.attrs[i].color_jitter =
                        wear * (.35f * gradient_noise(p * 9) + .4f * gradient_noise(p * 40));
                }
    }

    // Recentre on the origin once all parts are placed in vehicle stations.
    void finalize(const char* name, float length, double mass) {
        for (auto& m : asset.meshes)
            for (auto& p : m.positions) p.x -= length * .5f;
        for (auto& c : asset.curves)
            for (auto& p : c.vertices) p.x -= length * .5f;
        for (auto& g : asset.instances)
            for (auto& xf : g.transforms) xf = at({-length * .5f, 0, 0}) * xf;
        for (auto& c : asset.cutouts) c.center.x -= length * .5f;
        std::erase_if(asset.meshes, [](const Mesh& m) { return m.empty(); });
        asset.asset_name = name;
        asset.category = "vehicle.commercial";
        asset.bounds = geom_ops::compute_asset_bounds(asset);
        asset.estimated_mass_kg = mass;
    }
};

// Medium-duty tilt cab ahead of the steer axle centreline, 26 ft class dry box.
struct BoxTruck : Rig {
    static constexpr float back = 1.92f, half = 1.09f, sill = .56f, belt = 1.52f, header = 2.24f,
                           roofTop = 2.42f;
    static constexpr float steer = 1.16f, archR = .5f, doorEnd = 1.72f, rear = 6.7f;
    static constexpr float nose = 2.12f, tail = 8.72f, bottom = .98f, top = 3.58f, boxHalf = 1.245f,
                           end = 9.2f;
    Mat paint = enamel("cab_basecoat", paintColor({.62f, .62f, .605f}), .02f, .95f, false);
    Mat box = enamel("aluminum_sheet", {.56f, .565f, .565f}, .22f, .4f);
    Mat livery = enamel("livery_green", {.018f, .16f, .075f}, .02f, .6f);
    Mat livery2 = enamel("livery_lime", {.27f, .37f, .035f}, .02f, .6f);

    // --- cab ---------------------------------------------------------------
    float cabY(float x, float z) const {
        float h = std::max(0.f, z - belt) / (header - belt), tuck = .035f * sq(saturate((belt - z) / 1.f));
        return half - tuck - .085f * std::pow(h, 1.3f) - .02f * bell((x - .3f) / .3f);
    }
    // Side edge of the one-piece front: near vertical panel, then raked glass.
    float cornerX(float z) const {
        return z < belt ? .36f + .02f * (belt - z)
                        : lerpf(.36f, .68f, std::pow((z - belt) / (header - belt), 1.08f));
    }
    Vec3 front(float u, float z, float d = 0) const {
        float q = 2 * u - 1, x = cornerX(z), sweep = lerpf(.27f, .2f, saturate((z - belt) / (header - belt)));
        return {x - sweep * (1 - std::pow(std::abs(q), 2.8f)) - d, q * cabY(x, z), z};
    }
    float lowEdge(float x) const {
        float dx = std::abs(x - steer);
        return dx < archR ? std::max(sill, axle + std::sqrt(sq(archR) - sq(dx))) : sill;
    }
    Vec3 roof(float u, float v) const {
        float x = lerpf(cornerX(header), back, u), y0 = cabY(x, header),
              r = lerpf(.03f, .11f, smoothstep(0, .3f, u));
        float y, z;
        if (v < .35f) {
            float a = v / .35f * kHalfPi;
            y = y0 - r * (1 - std::cos(a));
            z = header + r * std::sin(a);
        } else {
            float q = 1 - (v - .35f) / .65f;
            y = (y0 - r) * q;
            z = header + r + (lerpf(.05f, roofTop - header - r, smoothstep(0, .45f, u))) * (1 - q * q);
        }
        return {x - .2f * (1 - std::pow(y / y0, 2.8f)) * (1 - u), y, z};
    }
    void cab() {
        auto a = group("Tilt cab shell", body);
        Vec3 out = normalize(Vec3{-1, 0, .4f});
        a.skin(56, 22, paint, [&](float u, float v) {
            float z = lerpf(.7f, belt, v);
            return front(u, z, .006f * bell((z - 1.4f) / .03f));
        });
        glazed(
            a, [&](float u, float v) { return front(u, lerpf(belt, header, v)); }, out, glass, .04f, .96f,
            .03f, .93f, .09f, .17f, paint);
        // Blackout grille band with body-colour slats
        a.as(trim).skin(48, 10, plastic, [&](float u, float v) {
            float w = .33f - .035f * v;
            return front(.5f + w * (2 * u - 1), lerpf(.84f, 1.2f, v), .007f);
        });
        for (int i = 0; i < 4; i++)
            a.as(trim).skin(48, 4, i == 3 ? chrome : gloss, [&](float u, float v) {
                float z = .9f + .082f * i + .034f * (v - .5f);
                return front(.5f + (.31f - .008f * i) * (2 * u - 1), z, .012f + .014f * std::sin(v * kPi));
            });
        a.as(trim).oval(front(.5f, 1.29f, .012f), {.012f, .085f, .035f}, chrome);
        a.as(trim).trim(48, .005f, black, [&](float u) { return front(.05f + .9f * u, 1.38f, .002f); });
        for (float s : sides) {
            auto f = a.side(s);
            f.skin(110, 22, paint, [&](float u, float v) {
                float z1 = belt, x = lerpf(cornerX(1.f), back, u), z = lerpf(lowEdge(x), z1, v);
                x = lerpf(cornerX(z), back, u);
                return Vec3{x, cabY(x, z) + .007f * bell((z - 1.22f) / .04f), z};
            });
            auto upper = [&](float u, float v) {
                float z = lerpf(belt, header, v), x = lerpf(cornerX(z), doorEnd, u);
                return Vec3{x, cabY(x, z), z};
            };
            glazed(f, upper, Y, glass, .075f, .93f, .03f, .9f, .1f, .14f, paint);
            f.as(trim).trim(12, .008f, hose,
                            [&](float v) { return upper(.22f, .05f + .8f * v) + Y * .003f; });
            f.skin(10, 10, paint, [&](float u, float v) {
                float x = lerpf(doorEnd, back, u), z = lerpf(belt, header, v);
                return Vec3{x, cabY(x, z), z};
            });
            f.skin(48, 22, paint, [&](float u, float v) { return roof(u, v); });
            f.skin(22, 3, paint, [&](float u, float v) {
                Vec3 p = roof(0, u);
                return Vec3{p.x, p.y, lerpf(header - .005f, p.z, v)};
            });
            f.skin(10, 14, paint, [&](float u, float v) {
                float z = lerpf(.75f, header, v);
                return Vec3{back, u * cabY(back, z), z};
            });
            f.skin(16, 3, paint, [&](float u, float v) {
                Vec3 p = roof(1, u);
                return Vec3{back, p.y, lerpf(header, p.z, v)};
            });
            // Wheel opening flare and liner
            auto arc = [&](float t, float r) {
                float th = kPi * t, x = steer - r * std::cos(th), z = std::max(sill, axle + r * std::sin(th));
                return Vec3{x, cabY(x, z), z};
            };
            f.as(trim).skin(44, 4, plastic, [&](float u, float v) {
                return arc(u, archR - .004f + .055f * v) + Y * (.004f + .02f * std::sin(v * kPi));
            });
            f.patch(32, 3, black, [&](float u, float v) {
                Vec3 p = arc(u, archR);
                p.y = lerpf(p.y, .45f, v);
                return p;
            });
            f.box({steer, .5f, .75f}, {1.1f, .02f, .5f}, black);
            // Door cut, handle, step well and grab rail
            auto t = f.as(trim);
            auto on = [&](float x, float z, float lift = 0) { return Vec3{x, cabY(x, z) + lift, z}; };
            t.trim(30, .0055f, black,
                   [&](float u) { return on(doorEnd - .01f, lerpf(.78f, header - .02f, u)); });
            t.trim(16, .0055f, black, [&](float u) { return on(.45f, lerpf(.62f, belt, u)); });
            t.box(on(doorEnd - .17f, 1.36f, .002f), {.18f, .012f, .07f}, black, .005f);
            t.box(on(doorEnd - .18f, 1.365f, .018f), {.14f, .018f, .028f}, plastic, .007f);
            t.box({.5f, half - .06f, .47f}, {.36f, .2f, .04f}, plastic, .01f);
            for (int i = 0; i < 4; i++)
                t.box({.38f + .08f * i, half - .045f, .493f}, {.04f, .13f, .008f}, mill, .002f);
            t.box({.5f, half - .16f, .6f}, {.38f, .06f, .26f}, plastic, .01f);
            t.tube({on(doorEnd + .07f, 1.0f), on(doorEnd + .07f, 1.0f, .05f), on(doorEnd + .07f, 1.75f, .06f),
                    on(doorEnd + .07f, 1.75f)},
                   .012f, hose, 10, .04f);
            mirror(f);
        }
        for (int i = 0; i < 2; i++) {
            Vec3 pivot = front(.36f + .3f * i, belt - .02f, .018f),
                 tip = front(.2f + .31f * i, belt + .12f, .02f),
                 base = front(.44f + .4f * i, belt + .075f, .02f);
            a.as(trim).tube({base, lerp(base, tip, .5f) - X * .006f, tip}, .008f, hose, 6);
            a.as(trim).rod(pivot, lerp(base, tip, .5f) - X * .01f, .008f, plastic, 8);
        }
        for (int i = -2; i <= 2; i++) {
            float y = i * (std::abs(i) == 2 ? .42f : .17f);
            a.as(lamp).oval({.76f + .12f * sq(y), y, header + .1f}, {.05f, .032f, .022f}, amber, .8f, 14);
        }
        frontLamps();
        drift(
            a, 30, 30,
            [&](float u, float v) {
                Vec3 p = roof(.2f + .3f * u, .4f + .6f * (1 - std::abs(2 * v - 1)));
                if (v < .5f) p.y = -p.y;
                return p;
            },
            .07f);
    }
    Mat gloss = finish("satin_grille", {.2f, .205f, .21f}, .24f, .3f, .4f, .4f);
    void mirror(Assembly f) {
        auto t = f.as(trim);
        float x = .47f, out = half + .24f;
        t.tube({{x + .12f, cabY(.6f, 2.16f), 2.16f},
                {x, out, 2.2f},
                {x, out, 1.42f},
                {x + .05f, cabY(.5f, 1.4f), 1.4f}},
               .012f, plastic, 10, .06f);
        auto head = t.local(at({x + .01f, out + .02f, 1.94f}) * Mat4::rotation_z(-.2f));
        head.oval({}, {.055f, .105f, .2f}, plastic, .42f, 26);
        head.box({.052f, 0, 0}, {.008f, .17f, .34f}, chrome, .002f);
        auto wide = t.local(at({x + .01f, out + .02f, 1.6f}) * Mat4::rotation_z(-.2f));
        wide.oval({}, {.05f, .1f, .09f}, plastic, .45f, 22);
        wide.box({.048f, 0, 0}, {.008f, .165f, .14f}, chrome, .002f);
    }
    void frontLamps() {
        auto a = group("Bumper and headlamps", trim);
        auto bar = [&](float u, float v, float d) {
            float z = lerpf(.36f, .73f, v);
            Vec3 p = front(u, .75f, .055f + d - .03f * std::pow(std::abs(2 * v - 1), 5.f));
            return Vec3{p.x, p.y * 1.018f, z};
        };
        a.skin(64, 12, paint, [&](float u, float v) { return bar(u, v, 0); });
        for (float v : {0.f, 1.f})
            a.skin(64, 2, paint, [&](float u, float t) { return bar(u, v, -.09f * t); });
        a.skin(30, 4, black, [&](float u, float v) { return bar(.32f + .36f * u, .12f + .36f * v, .003f); });
        for (int i = 0; i < 3; i++)
            a.trim(24, .007f, plastic, [&](float u) { return bar(.33f + .34f * u, .18f + .12f * i, .008f); });
        for (float s : sides) {
            auto lens = [&](float u, float v, float d) {
                return bar(.5f + s * (.265f + .19f * u), .34f + .5f * v, d);
            };
            auto l = a.as(lamp);
            l.skin(24, 8, black, [&](float u, float v) { return lens(u, v, .004f); });
            for (float u : {.24f, .6f}) {
                Vec3 p = lens(u, .5f, .007f);
                l.lathe(aim(p, -X), {{.01f, .066f}, {0, .062f}, {-.02f, .03f}, {-.022f, 0}}, chrome, 26);
                l.oval(p, {.02f, .032f, .032f}, opal, 1, 18);
            }
            l.skin(6, 6, amber,
                   [&](float u, float v) { return lens(.82f + .15f * u, .12f + .76f * v, .012f); });
            a.as(window).skin(24, 8, clear,
                              [&](float u, float v) { return lens(u, v, .02f + .01f * std::sin(u * kPi)); });
            for (float v : {0.f, 1.f}) a.trim(20, .007f, plastic, [&](float u) { return lens(u, v, .01f); });
            for (float u : {0.f, 1.f}) a.trim(8, .007f, plastic, [&](float v) { return lens(u, v, .01f); });
        }
        licence(a, at(bar(.5f, .72f, .01f)) * Mat4::from_basis(-Y, Z, -X, {}));
    }
    void interior() {
        auto a = group("Dashboard and seats", cabin);
        a.box({1.15f, 0, .97f}, {1.5f, 2 * half - .16f, .05f}, dash);
        a.box({1.82f, 0, 1.6f}, {.05f, 2 * half - .2f, 1.25f}, dash);
        a.box({.5f, 0, 1.36f}, {.5f, 2 * half - .24f, .24f}, dash, .06f);
        a.box({.72f, -.46f, 1.44f}, {.12f, .5f, .16f}, plastic, .04f);
        for (float s : sides) a.box({1.15f, s * (half - .11f), 1.24f}, {1.3f, .06f, .5f}, dash, .02f);
        auto steer = a.local(at({.86f, -.46f, 1.5f}) * Mat4::rotation_y(-1.05f));
        steer.trim(
            36, .014f, hose,
            [](float u) { return Vec3{0, .21f * std::cos(kTwoPi * u), .21f * std::sin(kTwoPi * u)}; }, 8);
        for (Vec3 p : {Y, -Y, -Z}) steer.rod({}, p * .2f, .013f, plastic, 8);
        steer.rod({}, {-.28f, 0, 0}, .03f, plastic);
        for (float y : {-.46f, .3f, .7f}) {
            auto seat = a.local(at({1.5f, y, 1.3f}) * Mat4::rotation_y(.12f));
            seat.box({-.2f, 0, 0}, {.48f, y < 0 ? .5f : .39f, .15f}, cloth, .05f);
            seat.box({.04f, 0, .36f}, {.13f, y < 0 ? .48f : .38f, .62f}, cloth, .05f);
            seat.box({.04f, 0, .75f}, {.1f, .25f, .16f}, cloth, .04f);
        }
    }
    // Moulded roof deflector: a scooped front with open tail and side returns.
    void deflector() {
        auto a = group("Roof wind deflector", body);
        auto skinAt = [&](float u, float v) {
            float q = 2 * v - 1, rise = std::pow(u, .78f);
            float w = lerpf(.62f, .98f, std::sqrt(u)), edge = std::pow(std::abs(q), 7.f);
            float z = lerpf(roofTop - .02f, 3.42f, rise) - lerpf(.02f, .42f, u) * edge - .03f * q * q;
            return Vec3{lerpf(1.02f, 1.98f, u) + .1f * q * q * (1 - u), q * w, z};
        };
        for (float d : {0.f, .012f})
            a.skin(40, 44, d == 0 ? paint : plastic, [&](float u, float v) { return skinAt(u, v) + X * d; });
        a.as(trim).trim(44, .012f, paint, [&](float v) { return skinAt(1, v); }, 8);
        for (float s : sides) {
            a.skin(24, 8, paint, [&](float u, float v) {
                Vec3 p = skinAt(u, .5f + .5f * s);
                return Vec3{p.x, p.y, lerpf(p.z, std::min(p.z, roofTop - .045f), v)};
            });
            a.as(trim).rod({1.9f, s * .6f, roofTop - .02f}, {1.8f, s * .6f, 3.18f}, .018f, zinc);
            a.as(trim).rod({1.35f, s * .6f, roofTop - .02f}, {1.8f, s * .6f, 3.0f}, .014f, zinc);
        }
        drift(a, 20, 20, [&](float u, float v) { return skinAt(.05f + .6f * u, .15f + .7f * v); }, .04f);
    }

    // --- body --------------------------------------------------------------
    void cargoBox() {
        auto a = group("Riveted aluminum van body", cargo);
        float len = tail - nose, mid = .5f * (nose + tail);
        Mat extrusion = finish("body_extrusion", {.41f, .415f, .42f}, .46f, .32f, .8f, .1f);
        auto dish = [&](float x, float z) {
            return .003f * sq(std::sin((x - nose) / .305f * kPi)) *
                   std::sin(saturate((z - bottom) / (top - bottom)) * kPi);
        };
        for (float s : sides) {
            auto f = a.side(s);
            f.skin(176, 14, box, [&](float u, float v) {
                float x = lerpf(nose + .06f, tail - .05f, u), z = lerpf(bottom + .1f, top - .08f, v);
                return Vec3{x, boxHalf - dish(x, z), z};
            });
            for (float x = nose + 1.22f; x < tail - .2f; x += 1.22f)
                f.box({x, boxHalf + .0012f, .5f * (bottom + top)}, {.05f, .0035f, top - bottom - .2f}, box,
                      .0012f);
            f.box({mid, boxHalf + .003f, bottom + .055f}, {len, .036f, .13f}, extrusion, .008f);
            f.box({mid, boxHalf + .016f, bottom + .2f}, {len - .1f, .022f, .05f}, extrusion, .008f);
            f.box({mid, boxHalf - .008f, top - .045f}, {len, .055f, .1f}, extrusion, .016f);
            for (float x : {nose + .025f, tail - .03f}) {
                f.box({x, boxHalf - .008f, .5f * (bottom + top)}, {.075f, .052f, top - bottom}, extrusion,
                      .016f);
                f.oval({x, boxHalf - .015f, top - .035f}, {.062f, .042f, .052f}, extrusion, .6f, 18);
            }
            // Sweep livery without lettering
            auto band = [&](float z0, float rise, float h0, float h1, Mat m) {
                f.skin(110, 3, m, [&](float u, float v) {
                    float x = lerpf(nose + .08f, tail - .08f, u), k = u * u * (3 - 2 * u);
                    float z = z0 + rise * k + lerpf(h0, h1, k) * (v - .5f);
                    return Vec3{x, boxHalf - dish(x, z) + .0052f, z};
                });
            };
            band(1.6f, .5f, .14f, .62f, livery);
            band(1.76f, .83f, .04f, .14f, livery2);
            conspicuity(f, nose + .15f, tail - .15f,
                        [&](float u, float v) { return Vec3{u, boxHalf + .0215f, bottom + .055f + v}; });
            for (float x : {nose + .14f, mid, tail - .14f}) {
                marker(f, {x, boxHalf + .02f, top - .045f}, Y, x > tail - 1 ? red : amber, .024f);
                marker(f, {x, boxHalf + .02f, bottom - .04f}, Y, x > tail - 1 ? red : amber, .024f);
            }
        }
        a.skin(16, 12, box, [&](float u, float v) {
            return Vec3{nose, boxHalf * (2 * u - 1), lerpf(bottom, top - .04f, v)};
        });
        for (int i = -3; i <= 3; i++)
            a.box({nose - .005f, i * .33f, .5f * (bottom + top)}, {.014f, .05f, top - bottom - .15f},
                  extrusion, .004f);
        a.box({nose + .02f, 0, top - .045f}, {.07f, 2 * boxHalf, .1f}, extrusion, .016f);
        // Roof: aluminum sheet, bows telegraphing through, one translucent bay
        auto roofAt = [&](float u, float v) {
            float q = 2 * v - 1, x = lerpf(nose + .03f, tail - .03f, u);
            float bow = .005f * std::pow(std::abs(std::cos((x - nose) / .61f * kPi)), 9.f);
            return Vec3{
                x, q * (boxHalf - .03f),
                top + .002f + (.025f + bow + .005f * gradient_noise({x, q * 2, 5})) * (1 - q * q * q * q)};
        };
        Mat roofSheet = finish("roof_sheet", {.5f, .505f, .51f}, .53f, .38f, .35f, .15f);
        Mat panel = finish("translucent_panel", {.55f, .53f, .42f}, .6f, .35f, 0, .4f);
        a.skin(260, 18, roofSheet, roofAt);
        for (float u : {.36f, .72f})
            a.skin(24, 16, panel, [&](float p, float v) {
                return roofAt(u + .085f * (p - .5f), .06f + .88f * v) + Z * .003f;
            });
        for (float x = nose + 1.22f; x < tail - .2f; x += 1.22f)
            a.skin(3, 18, extrusion, [&](float u, float v) {
                return roofAt((x + .06f * (u - .5f) - nose - .03f) / (len - .06f), v) + Z * .0035f;
            });
        drift(a, 110, 24, [&](float u, float v) { return roofAt(.01f + .98f * u, .02f + .96f * v); }, .11f);
        auto c = a.as(chassis);
        for (float x = nose + .2f; x < tail; x += .4f)
            c.box({x, 0, bottom - .02f}, {.05f, 2 * boxHalf - .06f, .09f}, frame, .004f);
        for (float s : sides) c.box({mid, s * .41f, bottom - .09f}, {len - .1f, .08f, .1f}, frame, .006f);
    }
    void rivets() {
        Prototype proto;
        proto.name = "Buck rivet";
        Assembly r{proto.meshes.emplace_back(), cargo};
        r.lathe({}, {{0, .0075f}, {.0024f, .0058f}, {.0036f, .0026f}, {.0038f, 0}}, zinc, 8);
        InstanceGroup g;
        g.prototype_index = asset.add_prototype(std::move(proto));
        for (float s : sides) {
            Mat4 out = Mat4::rotation_x(s > 0 ? -kHalfPi : kHalfPi);
            for (int i = 1; i < int((tail - nose) / .305f); i++)
                for (float z = bottom + .27f; z < top - .12f; z += .09f)
                    g.add(at({nose + i * .305f, s * (boxHalf + (i % 4 ? 0 : .0028f)), z}) * out);
            for (float x = nose + .1f; x < tail - .08f; x += .075f)
                for (float z : {bottom + .14f, top - .11f}) g.add(at({x, s * boxHalf, z}) * out);
        }
        asset.instances.push_back(std::move(g));
    }
    void rollDoor() {
        auto a = group("Roll-up door, liftgate and bumper", cargo);
        Mat slat = enamel("door_slat", {.57f, .57f, .555f}, .05f, .4f);
        float w = boxHalf - .1f, z0 = bottom + .1f, z1 = top - .2f;
        for (float s : sides) {
            a.box({tail - .01f, s * (w + .045f), .5f * (bottom + top)}, {.09f, .1f, top - bottom}, zinc,
                  .008f);
            a.box({tail + .02f, s * (w - .01f), .5f * (z0 + z1)}, {.02f, .03f, z1 - z0}, hose, .004f);
        }
        a.box({tail - .01f, 0, top - .1f}, {.09f, 2 * boxHalf - .02f, .19f}, zinc, .008f);
        a.box({tail - .01f, 0, bottom + .03f}, {.1f, 2 * boxHalf - .02f, .15f}, zinc, .008f);
        constexpr int panels = 8;
        for (int i = 0; i < panels; i++) {
            float h = (z1 - z0) / panels, z = z0 + (i + .5f) * h;
            a.box({tail - .015f, 0, z}, {.035f, 2 * w, h - .008f}, slat, .009f);
            for (float d : {-.09f, .09f})
                a.box({tail + .003f, 0, z + d}, {.004f, 2 * w - .06f, .02f}, slat, .0015f);
            for (float s : sides) {
                a.box({tail + .005f, s * (w - .09f), z + .5f * h}, {.012f, .06f, .1f}, zinc, .003f);
                a.rod({tail + .01f, s * (w - .09f), z + .5f * h - .045f},
                      {tail + .01f, s * (w - .09f), z + .5f * h + .045f}, .007f, zinc, 8);
            }
        }
        // Lever latch and pull strap
        a.box({tail + .012f, 0, z0 + .16f}, {.02f, .17f, .2f}, zinc, .006f);
        a.box({tail + .035f, .05f, z0 + .2f}, {.022f, .24f, .035f}, chrome, .008f);
        a.rod({tail + .01f, 0, z0 + .2f}, {tail + .05f, 0, z0 + .2f}, .022f, zinc, 16);
        a.box({tail + .025f, 0, z0 + .06f}, {.03f, .05f, .09f}, zinc, .006f);
        a.tube({{tail + .01f, -.35f, z0 + .03f},
                {tail + .03f, -.35f, z0 - .1f},
                {tail + .035f, -.34f, z0 - .3f}},
               .009f, hose, 6);
        for (float y : {-.16f, 0.f, .16f}) marker(a, {tail + .035f, y, top - .1f}, X, red, .024f);
        for (float s : sides) {
            marker(a, {tail + .035f, s * 1.14f, top - .1f}, X, red, .024f);
            conspicuity(
                a.side(s), .85f, 1.15f,
                [&](float u, float v) { return Vec3{tail + .0355f, u, top - .165f + v}; }, .035f);
        }
        liftgate(a.as(chassis));
    }
    // Tuck-under gate: folded platform between the rails, reached over the step bumper.
    void liftgate(Assembly a) {
        Mat tread = finish("gate_steel", {.12f, .122f, .125f}, .15f, .5f, .5f, .1f);
        float z = .57f, x0 = 7.88f, x1 = 8.8f;
        a.box({.5f * (x0 + x1), 0, z}, {x1 - x0, 1.86f, .05f}, tread, .01f);
        a.box({.5f * (x0 + x1) + .08f, 0, z + .06f}, {x1 - x0 - .2f, 1.8f, .045f}, tread, .01f);
        a.rod({x1, -.9f, z + .03f}, {x1, .9f, z + .03f}, .035f, zinc, 18);
        for (int i = 0; i < 12; i++)
            for (int j = -7; j <= 7; j++)
                a.local(at({x0 + .22f + i * .055f, j * .115f, z + .0845f}) *
                        Mat4::rotation_z((i + j) % 2 ? .785f : -.785f))
                    .box({}, {.045f, .01f, .005f}, zinc, .0015f);
        for (float s : sides) {
            a.box({x1 + .06f, s * .93f, z + .02f}, {.12f, .06f, .14f}, frame, .01f);
            a.box({8.05f, s * .74f, z + .17f}, {1.0f, .05f, .09f}, frame, .01f);
            a.rod({7.55f, s * .74f, .8f}, {8.05f, s * .74f, z + .2f}, .042f, frame, 18);
            a.rod({8.05f, s * .74f, z + .2f}, {8.42f, s * .74f, z + .1f}, .022f, chrome, 14);
            a.box({7.55f, s * .6f, .78f}, {.16f, .36f, .22f}, frame, .012f);
            // Rear step bumpers either side of the gate opening
            a.box({9.02f, s * .97f, .66f}, {.34f, .5f, .05f}, tread, .01f);
            a.box({9.17f, s * .97f, .6f}, {.05f, .5f, .15f}, zinc, .01f);
            a.box({8.88f, s * .97f, .77f}, {.06f, .46f, .26f}, frame, .01f);
            for (int i = 0; i < 5; i++)
                a.box({8.92f + .05f * i, s * .97f, .687f}, {.014f, .42f, .008f}, zinc, .002f);
            for (float y : {.83f, .97f, 1.11f})
                roundLamp(a, {8.915f, s * y, .8f}, X, y == .97f ? opal : red, .046f);
            conspicuity(a.side(s), .74f, 1.2f, [&](float u, float v) { return Vec3{9.1955f, u, .6f + v}; });
            a.box({8.8f, s * 1.13f, bottom - .0f}, {.09f, .16f, .15f}, hose, .012f);
        }
        a.box({9.1f, 0, .42f}, {.08f, 1.5f, .09f}, zinc, .01f);
        for (float s : sides) a.box({8.95f, s * .55f, .5f}, {.28f, .07f, .16f}, zinc, .01f);
        // Pump box and pendant by the curb-side corner
        a.box({7.4f, .98f, .74f}, {.5f, .36f, .3f}, frame, .014f);
        a.box({8.76f, 1.13f, 1.2f}, {.05f, .09f, .15f}, plastic, .01f);
        a.rod({8.785f, 1.13f, 1.225f}, {8.8f, 1.13f, 1.225f}, .014f, red, 12);
        a.rod({8.785f, 1.13f, 1.17f}, {8.8f, 1.13f, 1.17f}, .014f, zinc, 12);
        licence(a, at({8.92f, -.52f, .8f}) * Mat4::from_basis(Y, Z, X, {}));
    }
    void running() {
        auto a = group("Frame, axles and tanks", chassis);
        for (float s : sides) {
            a.box({4.7f, s * .38f, .74f}, {8.2f, .07f, .23f}, frame, .006f);
            auto f = a.side(s);
            // Multi-leaf springs front and rear
            for (float x : {steer, rear})
                for (int i = 0; i < 5; i++) {
                    float h = .62f - .1f * i;
                    f.patch(12, 1, iron, [&](float u, float v) {
                        float q = 2 * u - 1;
                        return Vec3{x + q * h, .46f + .04f * (2 * v - 1),
                                    axle + .1f - .014f * i + .09f * q * q * sq(h / .62f)};
                    });
                }
            // Side guard rails close the wheelbase
            for (float z : {.5f, .72f}) f.box({4.72f, 1.17f, z}, {2.3f, .03f, .09f}, mill, .008f);
            for (float x : {3.75f, 4.72f, 5.7f}) f.box({x, 1.14f, .73f}, {.05f, .03f, .56f}, frame, .006f);
            mudflap(a, rear + .56f, s * .95f, .84f, .15f, .52f);
            mudflap(a, steer + .56f, s * .93f, .62f, .16f, .3f);
        }
        a.box({steer, 0, axle - .05f}, {.09f, 1.6f, .09f}, iron, .02f);
        a.rod({rear, -.9f, axle}, {rear, .9f, axle}, .06f, iron, 18);
        a.oval({rear, 0, axle}, {.18f, .17f, .18f}, iron, .9f);
        a.rod({2.1f, 0, .66f}, {rear - .15f, 0, axle + .06f}, .045f, iron, 16);
        a.box({1.35f, 0, .72f}, {1.3f, .7f, .42f}, iron, .06f);
        saddleTank(a, 2.55f, 3.45f, .82f, .25f, .62f);
        a.box({2.75f, -.88f, .62f}, {.55f, .42f, .4f}, frame, .02f);
        a.tube({{1.9f, -.3f, .55f}, {2.3f, -.6f, .5f}, {3.4f, -.62f, .5f}}, .045f, iron, 14, .1f);
        a.lathe(aim({3.4f, -.62f, .52f}, X), {{0, .05f}, {.03f, .13f}, {.85f, .13f}, {.88f, .05f}}, zinc, 28);
        a.tube({{4.28f, -.62f, .52f}, {4.9f, -.62f, .5f}, {5.1f, -1.12f, .46f}}, .045f, zinc, 14, .12f);
    }
    void build() {
        cab();
        interior();
        deflector();
        cargoBox();
        rivets();
        rollDoor();
        running();
        std::vector<Hub> hubs{{steer, .965f, false}, {rear, 1.1f, true}};
        Mat disc = enamel("wheel_white", {.5f, .5f, .485f}, .05f, .45f);
        mount(hubs, disc, iron, clampf(params.get_float("wheel_turn_deg", 0), -25, 25), .285f);
        if (params.get_float("parking_pad", 1) > 0)
            bay(end, 1.8f, 1.65f);
        else
            asset.terrain_hint.enabled = false;
        settle(hubs);
        asset.terrain_hint.preferred_target_z = 1.75f;
        asset.terrain_hint.preferred_camera_dist = 11;
        finalize("box_delivery_truck", end, 6900);
    }
};

bool generate_asset(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& asset) {
    asset = {};
    asset.meshes.reserve(48);
    BoxTruck truck{{asset, seed, env, params, {.408f, .24f, .248f}}};
    truck.build();
    return true;
}
}  // namespace

SIERRA_DEFINE_ASSET("box_delivery_truck", "vehicle.commercial",
                    "26 ft class cab-over delivery truck with riveted van body, roof deflector, roll-up door "
                    "and tuck-under liftgate",
                    generate_asset)
