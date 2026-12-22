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
    // Star-shaped outline in local XY, extruded along Z.
    void plate(Mat4 xf, const std::vector<Vec2>& outline, float depth, Mat mat) const {
        Mesh m;
        m.default_part = part;
        m.default_material = mat;
        Vec2 mid;
        for (Vec2 p : outline) mid += p / float(outline.size());
        uint32_t n = outline.size();
        for (float z : {0.f, depth}) {
            uint32_t base = m.positions.size();
            m.positions.push_back({mid.x, mid.y, z});
            for (Vec2 p : outline) m.positions.push_back({p.x, p.y, z});
            for (uint32_t i = 0; i < n; i++) {
                uint32_t a = base + 1 + i, b = base + 1 + (i + 1) % n;
                if (z == 0) std::swap(a, b);
                m.indices.insert(m.indices.end(), {base, a, b});
            }
        }
        for (uint32_t i = 0; i < n; i++) {
            Vec2 p = outline[i], q = outline[(i + 1) % n];
            uint32_t base = m.positions.size();
            m.positions.insert(m.positions.end(),
                               {{p.x, p.y, 0}, {q.x, q.y, 0}, {q.x, q.y, depth}, {p.x, p.y, depth}});
            m.indices.insert(m.indices.end(), {base, base + 1, base + 2, base, base + 2, base + 3});
        }
        geom_ops::append_mesh(mesh, m, frame * xf);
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
    PartId cargo = asset.register_part("Dry-van semi-trailer", "vehicle.cargo");
    PartId ground = asset.register_part("Paved bay", "ground.asphalt");

    Assembly group(const char* name, PartId part) {
        auto& m = asset.meshes.emplace_back();
        m.name = name;
        return {m, part};
    }
    Mat finish(const char* name, Vec3 rgb, float nir, float rough, float metal = 0, float coat = 0) {
        auto m = asset.custom_materials.get(metal > 0 ? mat_id(B::GalvanizedSteel) : mat_id(B::DarkInterior));
        m.name = std::string("semi_tractor_trailer_53ft_") + name;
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
        m.name = std::string("semi_tractor_trailer_53ft_") + name;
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
    // Trailing beam, air spring, damper and brake chamber on each side.
    void axleSet(Assembly a, float x, float railZ, float railY, float track, bool driven) {
        a.rod({x, -track, axle}, {x, track, axle}, .066f, iron, 18);
        if (driven) {
            a.oval({x, 0, axle}, {.2f, .19f, .2f}, iron, .9f);
            a.rod({x - .3f, .02f, axle + .07f}, {x - .05f, .02f, axle + .03f}, .085f, iron, 18);
        }
        for (float s : sides) {
            auto f = a.side(s);
            f.box({x + .02f, railY, axle + .11f}, {.86f, .085f, .085f}, frame, .012f);
            f.box({x - .42f, railY, .5f * (axle + railZ) + .08f}, {.13f, .1f, railZ - axle}, frame, .012f);
            f.lathe(at({x + .33f, railY, axle + .15f}),
                    {{0, .09f},
                     {.03f, .125f},
                     {.07f, .13f},
                     {.095f, .112f},
                     {.12f, .13f},
                     {.17f, .125f},
                     {.2f, .08f}},
                    hose, 24);
            f.rod({x - .02f, railY - .1f, axle + .05f}, {x - .16f, railY - .08f, railZ + .02f}, .032f, frame,
                  12);
            // Spring brake chamber
            f.lathe(aim({x - .12f, railY - .02f, axle - .02f}, -X),
                    {{0, .05f},
                     {.01f, .083f},
                     {.08f, .086f},
                     {.09f, .092f},
                     {.1f, .086f},
                     {.19f, .083f},
                     {.21f, .04f}},
                    frame, 20);
        }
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
        paint.name = "semi_tractor_trailer_53ft_worn_bay_paint";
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

// Stations in metres behind the front bumper. Half widths and heights describe
// the hood crown and fender line at the nose and at the cowl.
struct CabShape {
    float nose, cowl, steer, archR;
    float width, noseWidth;
    float crownNose, crownCowl, topNose, topCowl, fenderNose, fenderCowl, fenderHump;
    float setback, wrap;  // hood face ahead of the fenders, corner sweep
    float grilleBottom, skirt;
    float glassBase, glassHead, belt, header, roof;
    float back, doorEnd;
    float roofBack;  // roof height at the rear of the fairing
    bool classic;
};

struct Tractor : Rig {
    CabShape c;
    Mat paint, accent;
    static constexpr float sill = 1.02f;

    // --- hood -------------------------------------------------------------
    float setback(float y) const {
        y = std::abs(y);
        return c.setback * smoothstep(c.crownNose * .92f, c.crownNose + .2f, y) +
               c.wrap * std::pow(y / c.width, 3.4f);
    }
    float noseward(float x) const { return saturate((c.cowl - x) / (c.cowl - c.nose)); }
    float frontX(float y, float z) const {
        return c.nose + setback(y) - .05f * saturate((c.topNose - z) / (c.topNose - c.grilleBottom));
    }
    float archZ(float x) const {
        float dx = std::abs(x - c.steer);
        if (dx < c.archR) return std::max(c.skirt, axle + std::sqrt(sq(c.archR) - sq(dx)));
        return c.skirt;
    }
    Vec3 hood(float s, float t) const {
        // The last stretch rolls over the leading edge on a 9 cm radius.
        constexpr float round = .09f;
        float run = 1 - round / (c.cowl - c.nose), x, drop = 0;
        if (s <= run) {
            x = lerpf(c.cowl, c.nose + round, s / run);
        } else {
            float a = (s - run) / (1 - run) * kHalfPi;
            x = c.nose + round * (1 - std::sin(a));
            drop = round * (1 - std::cos(a));
        }
        float k = noseward(x), k2 = k * k;
        float T = lerpf(c.topCowl, c.topNose, std::pow(k, 1.35f)) - drop;
        float hc = lerpf(c.crownCowl, c.crownNose, k) - .5f * drop;
        float W = lerpf(c.width, c.noseWidth, k2 * k) - drop;
        float shift = k2 * setback(W);
        float behind = smoothstep(c.steer + .1f, c.cowl, x);
        float F = lerpf(c.fenderNose, c.fenderCowl, c.classic ? behind : std::pow(1 - k, 1.3f)) - drop +
                  c.fenderHump * bell((x + .4f * shift - c.steer) / (.75f * c.archR));
        float low = std::min(archZ(x + shift), F - .05f);
        float r = std::min(.11f, .5f * (F - low));
        std::array<Vec2, 13> ctrl{{{0, T + .028f},
                                   {hc * .35f, T + .028f},
                                   {hc * .72f, T + .012f},
                                   {hc, T - .012f},
                                   {hc + .045f, T - .05f},
                                   {hc + .05f, lerpf(T, F, .5f)},
                                   {hc + .07f, F + .035f},
                                   {hc + .14f, F + .008f},
                                   {lerpf(hc + .1f, W, .72f), F + .004f},
                                   {W - .07f, F - .008f},
                                   {W, F - r},
                                   {W, lerpf(F - r, low, .4f)},
                                   {W, low}}};
        Vec2 p = spline(ctrl, t);
        return {x + k2 * setback(p.x), p.x, p.y};
    }
    void hoodPanels() {
        auto a = group("Sculpted tilt hood and fenders", body);
        auto top = [&](float u, float v) { return hood(u, v); };
        for (float s : sides) {
            auto f = a.side(s);
            f.skin(112, 44, paint, top);
            f.skin(28, 12, paint, [&](float u, float v) {
                Vec3 e = hood(1, u * .95f);
                float z = lerpf(e.z, std::min(e.z, c.grilleBottom), v);
                return Vec3{e.x - .05f * saturate((c.topNose - z) / (c.topNose - c.grilleBottom)) * (v > 0),
                            e.y, z};
            });
            // Rolled opening lip, then the dark inner fender.
            auto lip = [&](float t) {
                float th = kPi * t;
                return Vec3{c.steer - c.archR * std::cos(th), 0, axle + std::sin(th) * c.archR};
            };
            float w = lerpf(c.width, c.noseWidth, .12f);
            auto edgeY = [&](float x) {
                float k = noseward(x);
                return lerpf(c.width, c.noseWidth, k * k * k) - .004f;
            };
            f.trim(
                48, .014f, c.classic ? paint : plastic,
                [&](float t) {
                    Vec3 p = lip(t);
                    p.z = std::max(p.z, c.skirt);
                    p.y = edgeY(p.x);
                    return p;
                },
                8);
            f.patch(36, 4, black, [&](float u, float v) {
                Vec3 p = lip(u);
                p.y = lerpf(edgeY(p.x) - .01f, .56f, v);
                return p;
            });
            f.patch(24, 8, black, [&](float u, float v) {
                Vec3 p = lip(u);
                p.z = lerpf(p.z, .55f, v);
                p.y = w - .62f;
                return p;
            });
            // Panel shut line between hood and cowl, plus the rubber hold-down latch.
            f.as(trim).trim(40, .006f, black, [&](float t) { return hood(0, t) - X * .004f; });
            Vec3 latch = hood(.045f, .84f);
            f.as(trim).box(latch + Y * .012f, {.11f, .02f, .035f}, hose, .006f);
            f.as(trim).box(latch + Y * .02f - X * .05f, {.02f, .02f, .045f}, zinc, .004f);
        }
        a.as(trim).trim(40, .0035f, black, [&](float t) { return hood(.02f + .93f * t, 0) + Z * .001f; });
        drift(
            a, 40, 30,
            [&](float u, float v) {
                Vec3 p = hood(.02f + .93f * u, std::abs(2 * v - 1) * .3f);
                if (v < .5f) p.y = -p.y;
                return p;
            },
            .06f);
        a.as(chassis).box({.5f * (c.nose + c.cowl) + .2f, 0, 1.08f}, {c.cowl - c.nose - .2f, .8f, .8f}, black,
                          .05f);
    }

    // --- cab --------------------------------------------------------------
    float pillarX(float v) const {
        return lerpf(c.glassBase + .24f, c.glassHead + .17f, v) - .1f * v * (1 - v);
    }
    float cabY(float x, float z) const {
        float h = std::max(0.f, z - c.belt) / (c.header - c.belt);
        float rear = smoothstep(c.doorEnd, c.back, x) * (c.back > c.doorEnd + .7f ? 1.f : .25f);
        float tuck = .02f * sq(saturate((c.belt - z) / .9f));
        return c.width - .015f - tuck - lerpf(.125f, .045f, rear) * std::pow(std::min(h, 1.f), 1.35f) -
               lerpf(.09f, .03f, rear) * std::max(0.f, h - 1);
    }
    Vec3 windshield(float u, float v) const {
        float q = 2 * u - 1, z = lerpf(c.belt, c.header, v), edge = pillarX(v);
        return {edge - lerpf(.24f, .17f, v) * (1 - q * q), q * cabY(edge, z), z};
    }
    // Upper cab side between beltline and header, sheared to follow the A pillar.
    Vec3 upper(float u, float v, float to) const {
        float x = lerpf(pillarX(v), to, u), z = lerpf(c.belt, c.header, v);
        return {x, cabY(x, z), z};
    }
    float roofZ(float x) const {
        return lerpf(c.roof, c.roofBack,
                     smoothstep(c.glassHead + .12f, std::max(c.doorEnd + .45f, c.glassHead + .8f), x));
    }
    float roofRadius(float x) const {
        return lerpf(.03f, .13f, smoothstep(c.glassHead, c.glassHead + .55f, x));
    }
    float shoulderZ(float x) const {
        return std::max(c.header, roofZ(x) - roofRadius(x) -
                                      lerpf(.02f, .05f, smoothstep(c.glassHead, c.glassHead + .4f, x)));
    }
    Vec3 roof(float u, float v) const {
        // v runs from the drip rail over the corner radius to the centreline.
        float edgeX = lerpf(pillarX(1), c.back, u), z0 = shoulderZ(edgeX), y0 = cabY(edgeX, z0),
              r = roofRadius(edgeX);
        float y, z;
        if (v < .35f) {
            float a = v / .35f * kHalfPi;
            y = y0 - r * (1 - std::cos(a));
            z = z0 + r * std::sin(a);
        } else {
            float q = 1 - (v - .35f) / .65f;
            y = (y0 - r) * q;
            z = z0 + r + (roofZ(edgeX) - z0 - r) * (1 - q * q);
        }
        float q = y / y0;
        return {edgeX - .17f * (1 - q * q) * (1 - u), y, z};
    }

    void cabShell(Mat visor) {
        auto a = group("Riveted cab shell", body);
        float front = c.cowl + .012f;
        a.skin(40, 14, paint, [&](float u, float v) {
            float z = lerpf(sill, c.belt, v);
            return Vec3{front, (2 * u - 1) * cabY(front, z), z};
        });
        // Cowl tray under the wipers
        a.as(trim).skin(44, 6, plastic, [&](float u, float v) {
            Vec3 p = windshield(u, 0), q{front, (2 * u - 1) * cabY(front, c.belt), c.belt};
            return lerp(q, p, v) + Z * .012f * std::sin(v * kPi);
        });
        glazed(
            a, [&](float u, float v) { return windshield(u, v); }, normalize(Vec3{-1, 0, .42f}), glass, .035f,
            .965f, .045f, .93f, .09f, .2f, paint);
        if (c.classic)
            a.as(trim).patch(3, 20, chrome, [&](float u, float v) {
                return windshield(.5f + .016f * (u - .5f), .045f + .885f * v) -
                       X * (.004f + .006f * std::sin(u * kPi));
            });
        for (float s : sides) {
            auto f = a.side(s);
            f.skin(90, 26, paint, [&](float u, float v) {
                float x = lerpf(front, c.back, u), z = lerpf(sill, c.belt, v);
                // Pressed swage line stiffens the lower door skin.
                float swage = .009f * bell((z - 1.32f) / .035f);
                return Vec3{x, cabY(x, z) + swage, z};
            });
            // Fill between the hood shut line and the sloping A pillar base
            f.skin(4, 2, paint, [&](float u, float v) {
                float x = lerpf(front, pillarX(0), u);
                return Vec3{x, cabY(x, c.belt) - .03f * v, c.belt + .004f};
            });
            glazed(
                f, [&](float u, float v) { return upper(u, v, c.doorEnd); }, Y, glass, .075f, .94f, .03f,
                .87f, .13f, .16f, paint);
            f.skin(70, 12, paint, [&](float u, float v) {
                float x = lerpf(c.doorEnd, c.back, u), z = lerpf(c.belt, c.header, v);
                return Vec3{x, cabY(x, z), z};
            });
            if (c.roofBack > c.roof + .2f)
                f.skin(80, 18, paint, [&](float u, float v) {
                    float x = lerpf(pillarX(1), c.back, u), z = lerpf(c.header, shoulderZ(x), v);
                    return Vec3{x, cabY(x, z), z};
                });
            f.skin(80, 26, paint, [&](float u, float v) { return roof(u, v); });
            f.skin(26, 3, paint, [&](float u, float v) {
                Vec3 p = roof(0, u);
                return Vec3{p.x, p.y, lerpf(c.header - .005f, p.z, v)};
            });
            f.skin(12, 18, paint, [&](float u, float v) {
                float z = lerpf(sill, shoulderZ(c.back), v);
                return Vec3{c.back, u * cabY(c.back, z), z};
            });
            f.skin(16, 4, paint, [&](float u, float v) {
                Vec3 p = roof(1, u);
                return Vec3{c.back, p.y, lerpf(shoulderZ(c.back), p.z, v)};
            });
            // Door: shut lines, handle, hinges, grab rail and vent post
            float dz = sill + .04f, x0 = c.cowl + .1f, x1 = c.doorEnd - .012f;
            auto t = f.as(trim);
            auto on = [&](float x, float z, float lift = 0) { return Vec3{x, cabY(x, z) + lift, z}; };
            t.trim(30, .0065f, black, [&](float u) { return on(x1, lerpf(dz, c.header - .03f, u)); });
            t.trim(16, .0065f, black, [&](float u) { return on(x0, lerpf(dz, c.belt - .02f, u)); });
            t.trim(20, .0065f, black, [&](float u) { return on(lerpf(x0, x1, u), dz); });
            for (float z : {1.22f, 1.72f}) t.box(on(x0 - .02f, z, .012f), {.07f, .026f, .075f}, paint, .008f);
            t.box(on(x1 - .16f, c.belt - .16f, .003f), {.17f, .012f, .07f}, black, .005f);
            t.box(on(x1 - .17f, c.belt - .155f, .022f), {.13f, .018f, .028f}, chrome, .007f);
            t.rod(on(x1 - .06f, c.belt - .2f), on(x1 - .06f, c.belt - .2f, .01f), .014f, zinc, 12);
            t.tube({on(x1 + .07f, 1.25f), on(x1 + .07f, 1.25f, .07f), on(x1 + .07f, 2.35f, .1f),
                    on(x1 + .07f, 2.35f, -.02f)},
                   .014f, chrome, 10, .05f);
            // Vent window division
            t.trim(12, .009f, hose,
                   [&](float v) { return upper(.2f, .05f + .78f * v, c.doorEnd) + Y * .003f; });
            wipers(a, s);
        }
        // Drip-rail visor and five roof clearance lamps
        a.as(trim).skin(44, 6, visor, [&](float u, float v) {
            Vec3 p = windshield(lerpf(.03f, .97f, u), 1.f);
            float q = 2 * u - 1;
            return p + Vec3{-.02f - .2f * v * (1 - .35f * q * q), 0, .025f - .1f * v * v};
        });
        for (int i = -2; i <= 2; i++) {
            float y = i == 0 ? 0 : i * .17f + (i < 0 ? -.42f : .42f) * (std::abs(i) == 2 ? 1.f : 0.f);
            Vec3 p{c.glassHead + .1f + .15f * sq(y), y, c.roof + .012f};
            a.as(lamp).oval(p, {.055f, .032f, .024f}, amber, .8f, 16);
            a.as(trim).oval(p - Z * .012f, {.068f, .042f, .02f}, chrome, .8f, 16);
        }
        drift(
            a, 40, 36,
            [&](float u, float v) {
                Vec3 p = roof(.1f + .88f * u, .36f + .64f * (1 - std::abs(2 * v - 1)));
                if (v < .5f) p.y = -p.y;
                return p;
            },
            .09f);
    }
    void wipers(Assembly a, float s) {
        auto t = a.as(trim);
        Vec3 n = normalize(Vec3{-1, 0, .42f}) * .02f;
        auto blade = [&](float u) { return windshield(.5f + s * (.06f + .33f * u), .09f + .07f * u) + n; };
        t.trim(16, .009f, hose, blade);
        Vec3 pivot = windshield(.5f + s * .12f, .0f) + n;
        t.rod(pivot, blade(.55f) + n * .6f, .009f, plastic, 8);
    }
    void interior() {
        auto a = group("Dashboard and seats", cabin);
        float floorZ = sill + .12f, x0 = c.cowl + .06f, x1 = c.doorEnd + .12f, w = c.width - .1f;
        a.box({.5f * (x0 + x1), 0, floorZ}, {x1 - x0, 2 * w, .06f}, dash, .01f);
        a.box({x1 + .1f, 0, 1.95f}, {.03f, 2 * w - .1f, 1.55f}, dash, .01f);
        for (float s : sides)
            a.box({.5f * (x0 + x1), s * (w - .01f), .5f * (floorZ + c.belt) - .03f},
                  {x1 - x0, .07f, c.belt - floorZ - .06f}, dash, .02f);
        a.box({c.glassBase + .28f, 0, c.belt - .12f}, {.5f, 2 * w - .1f, .22f}, dash, .06f);
        a.box({c.glassBase + .5f, -.5f, c.belt - .08f}, {.12f, .62f, .2f}, plastic, .04f);
        for (int i = 0; i < 4; i++)
            a.lathe(aim({c.glassBase + .562f, -.71f + .14f * i, c.belt - .07f}, X),
                    {{0, .055f}, {.006f, .05f}, {.002f, .046f}, {.002f, 0}}, i % 2 ? opal : zinc, 20);
        auto steer = a.local(at({c.glassBase + .66f, -.5f, c.belt - .02f}) * Mat4::rotation_y(-.95f));
        steer.trim(
            40, .015f, hose,
            [](float u) { return Vec3{0, .23f * std::cos(kTwoPi * u), .23f * std::sin(kTwoPi * u)}; }, 8);
        for (Vec3 p : {Y, -Y, -Z}) steer.rod({}, p * .225f, .014f, zinc, 8);
        steer.oval({}, {.04f, .07f, .07f}, plastic);
        steer.rod({}, {-.3f, 0, 0}, .035f, plastic);
        for (float s : sides) {
            auto seat = a.local(at({c.doorEnd - .22f, s * .52f, 1.62f}) * Mat4::rotation_y(.14f));
            seat.box({-.2f, 0, -.02f}, {.52f, .5f, .15f}, cloth, .05f);
            seat.box({.03f, 0, .38f}, {.15f, .48f, .72f}, cloth, .06f);
            seat.box({.03f, 0, .82f}, {.11f, .27f, .19f}, cloth, .045f);
            for (float d : sides) seat.box({-.17f, d * .3f, .22f}, {.36f, .055f, .05f}, plastic, .02f);
            a.rod({c.doorEnd - .4f, s * .52f, floorZ}, {c.doorEnd - .4f, s * .52f, 1.56f}, .1f, plastic, 16);
        }
        a.box({c.glassHead + .45f, 0, c.header - .03f}, {.5f, 2 * w - .3f, .1f}, dash, .03f);
    }

    // --- front end --------------------------------------------------------
    // Point on the front face at (y, z), pushed out by d.
    Vec3 face(float y, float z, float d) const { return {frontX(y, z) - d, y, z}; }

    void grille(int bars, bool upright, Mat bar) {
        auto a = group("Chrome grille surround", trim);
        float hi = c.topNose - .085f, lo = c.grilleBottom + .03f;
        float wide = c.crownNose - (c.classic ? .02f : -.03f), taper = c.classic ? 1.f : .84f;
        auto map = [&](float u, float v, float d) {
            float q = 2 * u - 1;
            float half = wide * lerpf(taper, 1, v) * (1 - .05f * std::pow(std::abs(2 * v - 1), 8.f));
            return face(q * half, lerpf(lo, hi - .05f * std::pow(std::abs(q), 4.f), v), d);
        };
        a.skin(30, 16, black, [&](float u, float v) { return map(u, v, .006f); });
        if (upright)
            for (int i = 1; i < bars; i++) {
                float u = float(i) / bars, dx = .28f / bars;
                a.skin(2, 16, bar, [&](float t, float v) {
                    return map(u + dx * (t - .5f), v, .02f + .016f * (t == .5f));
                });
            }
        else
            for (int i = 0; i < bars; i++) {
                float v0 = (i + .5f) / bars, dv = .3f / bars;
                a.skin(40, 4, bar, [&](float u, float t) {
                    return map(u, v0 + dv * (t * 2 - 1), .012f + .024f * std::sin(t * kPi));
                });
            }
        float rim = c.classic ? .05f : .026f;
        for (int e = 0; e < 4; e++) {
            auto path = [&](float t) { return map(e < 2 ? t : e - 2, e < 2 ? e : t, .02f); };
            a.trim(36, rim, chrome, path, 10);
        }
        Vec3 badge = map(.5f, 1, c.classic ? .075f : .05f);
        a.oval(badge, {.02f, .075f, .045f}, chrome);
        a.oval(badge - X * .012f, {.012f, .055f, .03f}, accent);
    }
    void bumper(float low, float high, Mat face, float reach = 1.f) {
        auto a = group("Wrapped bumper", trim);
        float half = c.width * reach + .01f;
        auto skinAt = [&](float u, float v, float d) {
            float q = 2 * u - 1;
            // Flat face with corners that sweep back to the fender line
            float corner = smoothstep(.72f, 1.f, std::abs(q));
            float roll = .035f * std::pow(std::abs(2 * v - 1), 6.f);
            return Vec3{.34f * corner * corner + .05f * q * q + roll - d, q * half, lerpf(low, high, v)};
        };
        a.skin(72, 14, face, [&](float u, float v) { return skinAt(u, v, 0); });
        for (float v : {0.f, 1.f})
            a.skin(72, 2, face, [&](float u, float t) { return skinAt(u, v, 0) + X * (.09f * t); });
        a.skin(40, 3, black,
               [&](float u, float v) { return skinAt(.33f + .34f * u, .13f + .22f * v, .002f); });
        for (float s : sides) {
            for (float o : {0.f, .15f}) {
                Vec3 p = skinAt(.5f + s * (.3f + .5f * o), .45f, .002f);
                a.lathe(aim(p, -X), {{0, .07f}, {.006f, .068f}, {.004f, .058f}}, plastic, 28);
                a.as(lamp).lathe(aim(p, -X), {{.002f, .058f}, {.012f, .045f}, {.016f, 0}}, opal, 28);
            }
            Vec3 hook = skinAt(.5f + s * .16f, .2f, 0);
            a.as(chassis).tube({hook + Vec3{.05f, -.04f, 0}, hook + Vec3{-.07f, -.04f, 0},
                                hook + Vec3{-.07f, .04f, 0}, hook + Vec3{.05f, .04f, 0}},
                               .013f, zinc, 8, .035f);
        }
        licence(a, at(skinAt(.5f, .62f, .008f)) * Mat4::from_basis(-Y, Z, -X, {}));
    }
    // Swept composite lens on the fender corner, open to the side.
    void sweptLamps() {
        auto a = group("Composite headlamps", lamp);
        for (float s : sides) {
            auto f = a.side(s);
            auto lens = [&](float u, float v, float d) {
                float y = lerpf(c.crownNose + .15f, c.noseWidth - .045f, u);
                float z = lerpf(.9f + .05f * u, c.fenderNose - .085f - .035f * (1 - u), v);
                return face(y, z, d);
            };
            f.skin(28, 10, black, [&](float u, float v) { return lens(u, v, .004f); });
            for (float u : {.26f, .62f}) {
                Vec3 p = lens(u, .5f, .006f);
                f.lathe(aim(p, -X), {{.012f, .082f}, {0, .077f}, {-.022f, .04f}, {-.026f, 0}}, chrome, 28);
                f.oval(p, {.022f, .038f, .038f}, opal, 1);
            }
            f.skin(20, 2, opal,
                   [&](float u, float v) { return lens(.05f + .9f * u, .05f + .07f * v, .014f); });
            f.skin(8, 6, amber,
                   [&](float u, float v) { return lens(.82f + .16f * u, .16f + .7f * v, .012f); });
            f.as(window).skin(28, 10, clear, [&](float u, float v) {
                return lens(u, v, .022f + .012f * std::sin(u * kPi) * std::sin(v * kPi));
            });
            for (float v : {0.f, 1.f})
                f.as(trim).trim(24, .008f, chrome, [&](float u) { return lens(u, v, .012f); });
            for (float u : {0.f, 1.f})
                f.as(trim).trim(10, .008f, chrome, [&](float v) { return lens(u, v, .012f); });
        }
    }

    // --- equipment --------------------------------------------------------
    void mirrors(Mat shell) {
        auto a = group("West coast mirrors", trim);
        for (float s : sides) {
            auto f = a.side(s);
            float x = c.glassBase + .28f, yb = cabY(x, c.belt), out = c.width + .23f;
            f.tube({{x + .1f, cabY(x, 2.6f) - .01f, 2.62f},
                    {x, out, 2.66f},
                    {x, out, 1.66f},
                    {x + .05f, yb, 1.72f}},
                   .013f, shell == plastic ? plastic : chrome, 10, .06f);
            f.tube({{x + .3f, yb, c.belt + .02f}, {x + .02f, out - .04f, 2.05f}}, .01f, zinc, 8);
            auto head = f.local(at({x + .01f, out + .03f, 2.33f}) * Mat4::rotation_z(-.16f));
            head.oval({0, 0, 0}, {.062f, .115f, .235f}, shell, .42f, 28);
            head.box({.055f, 0, .0f}, {.012f, .19f, .42f}, hose, .005f);
            head.box({.061f, 0, .0f}, {.006f, .175f, .4f}, chrome, .002f);
            auto wide = f.local(at({x + .01f, out + .03f, 1.94f}) * Mat4::rotation_z(-.16f));
            wide.oval({0, 0, 0}, {.05f, .1f, .095f}, shell, .5f, 24);
            wide.oval({.042f, 0, 0}, {.016f, .085f, .08f}, chrome, .7f, 20);
            f.as(lamp).oval({x - .055f, out + .03f, 2.33f}, {.012f, .03f, .012f}, amber, .8f, 10);
            // Whip antenna
            float sway = .1f + .5f * env.wind_damage;
            f.tube(
                {{x, out, 2.66f}, {x + .02f, out, 3.0f}, {x + .4f * sway, out, 3.4f}, {x + sway, out, 3.72f}},
                .004f, hose, 5);
        }
    }
    void steps(Assembly a, float x0, float x1, float outer) {
        for (float z : {.42f, .74f}) {
            a.box({.5f * (x0 + x1), outer - .1f, z}, {x1 - x0, .2f, .035f}, mill, .008f);
            for (int i = 0; i < 6; i++)
                for (int j = 0; j < 3; j++)
                    a.box({lerpf(x0, x1, (i + .5f) / 6), outer - .16f + .06f * j, z + .021f},
                          {.03f, .012f, .008f}, alloy, .002f);
        }
        a.box({.5f * (x0 + x1), outer - .26f, .68f}, {x1 - x0, .06f, .66f}, frame, .01f);
    }
    void stack(Assembly a, float x, float y, float top, float r = .078f) {
        a.tube({{x - .5f, y * .55f, .62f}, {x, y * .75f, .62f}, {x, y, .95f}, {x, y, 1.2f}}, r * .85f, iron,
               16, .14f);
        a.lathe(at({x, y, 1.15f}),
                {{0, r}, {.02f, r * 1.7f}, {.05f, r * 1.8f}, {1.0f, r * 1.8f}, {1.03f, r * 1.7f}, {1.08f, r}},
                alloy, 36);
        // Slotted heat shield
        for (int i = 0; i < 9; i++)
            for (int j = -2; j <= 2; j++) {
                float t = j * .33f, z = 1.27f + i * .095f;
                Vec3 n{std::sin(t), std::cos(t), 0};
                a.local(at(Vec3{x, y, z} + n * (r * 1.805f)) * Mat4::from_basis(Vec3{n.y, -n.x, 0}, Z, n, {}))
                    .box({}, {.032f, .06f, .004f}, black, .0015f);
            }
        std::vector<Vec3> path{{x, y, 2.2f}, {x, y, top - .34f}};
        for (int i = 1; i <= 10; i++) {
            float t = i / 10.f * .95f;
            path.push_back({x + .3f * (1 - std::cos(t)), y, top - .34f + .36f * std::sin(t)});
        }
        a.tube(path, r, chrome, 32);
        Vec3 end = path.back(), dir = normalize(end - path[path.size() - 2]);
        a.lathe(aim(end - dir * .2f, dir), {{0, r * .9f}, {.2f, r * .93f}, {.202f, r}}, black, 32);
        a.lathe(aim(end - dir * .19f, dir), {{0, 0}, {.0f, r * .92f}}, black, 24);
        for (float z : {1.32f, 2.08f}) a.box({x, y * .93f, z}, {.05f, .2f, .035f}, chrome, .008f);
    }
    void airHorns(Assembly a, float x) {
        for (float s : sides) {
            float y = s * .36f, z = roofZ(x) + .11f, l = s < 0 ? .62f : .5f;
            a.lathe(aim({x + .3f, y, z}, -X),
                    {{0, .02f},
                     {.02f, .034f},
                     {.06f, .03f},
                     {.1f, .016f},
                     {.6f * l, .02f},
                     {.85f * l, .036f},
                     {.96f * l, .06f},
                     {l, .078f},
                     {l + .003f, .076f},
                     {l - .05f, .03f}},
                    chrome, 28);
            for (float d : {.18f, -.12f})
                a.rod({x + d, y, z - .13f}, {x + d, y, z - .01f}, .013f, chrome, 10);
        }
    }

    // --- running gear -----------------------------------------------------
    void ladderFrame(float end, const std::vector<float>& drives, bool fifthWheel) {
        auto a = group("Frame rails and suspension", chassis);
        constexpr float railY = .43f, railZ = .86f, depth = .27f;
        for (float s : sides) {
            auto f = a.side(s);
            float x0 = .35f, mid = .5f * (x0 + end), len = end - x0;
            f.box({mid, railY, railZ}, {len, .012f, depth}, frame, .002f);
            for (float d : sides)
                f.box({mid, railY - .038f, railZ + d * .5f * depth}, {len, .085f, .012f}, frame, .002f);
            // Steer axle spring pack
            for (int i = 0; i < 4; i++) {
                float half = .7f - .13f * i;
                f.patch(12, 1, iron, [&](float u, float v) {
                    float q = 2 * u - 1;
                    return Vec3{c.steer + q * half, .43f + .045f * (2 * v - 1),
                                axle + .1f - .017f * i + .11f * q * q * sq(half / .7f)};
                });
            }
            f.rod({c.steer, .5f, axle + .1f}, {c.steer - .05f, .52f, 1.1f}, .035f, frame);
            // Hub nuts and huck bolts along the web
            for (float x = c.back + .25f; x < end - .1f; x += .22f)
                for (float d : sides)
                    f.rod({x, railY + .005f, railZ + d * .07f}, {x, railY + .02f, railZ + d * .07f}, .013f,
                          zinc, 6);
        }
        a.box({c.steer, 0, axle - .06f}, {.1f, 1.7f, .1f}, iron, .02f);
        for (float x : {.4f, 2.4f, end - .05f}) a.box({x, 0, railZ}, {.09f, .84f, .2f}, frame, .01f);
        for (float x : drives) axleSet(a, x, railZ, .5f, .95f, true);
        a.rod({c.cowl + .2f, 0, .78f}, {drives.front() - .25f, .02f, axle + .08f}, .06f, iron, 16);
        a.box({c.cowl + .35f, 0, .82f}, {.9f, .5f, .5f}, iron, .08f);
        for (float x : {c.back + .55f, c.back + .15f})
            a.lathe(aim({x, -.36f, .62f}, Y),
                    {{0, 0}, {.01f, .09f}, {.03f, .115f}, {.69f, .115f}, {.71f, .09f}, {.72f, 0}}, frame, 28);
        if (!fifthWheel) return;
        float fx = .5f * (drives.front() + drives.back()) - .02f, fz = railZ + .5f * depth;
        for (float s : sides) {
            a.box({fx, s * .4f, fz + .025f}, {1.15f, .11f, .05f}, frame, .006f);
            a.plate(at({fx, s * .4f - .02f, fz + .03f}) * Mat4::rotation_x(kHalfPi),
                    {{-.2f, 0}, {.2f, 0}, {.08f, .15f}, {-.08f, .15f}}, -.05f, iron);
        }
        std::vector<Vec2> plateShape;
        for (int i = 0; i <= 24; i++) {
            float t = kHalfPi + i * kPi / 24;
            plateShape.push_back({.46f * std::cos(t), .46f * std::sin(t)});
        }
        for (Vec2 p : {Vec2{.42f, -.44f},
                       {.52f, -.34f},
                       {.5f, -.1f},
                       {.12f, -.05f},
                       {.12f, .05f},
                       {.5f, .1f},
                       {.52f, .34f},
                       {.42f, .44f}})
            plateShape.push_back(p);
        Mat grease = finish("greased_plate", {.022f, .02f, .017f}, .04f, .33f, .35f, .3f);
        a.plate(at({fx, 0, fz + .17f}) * Mat4::rotation_y(.04f), plateShape, .045f, grease);
    }
    void tractorTail(float end, float flapY) {
        auto a = group("Tractor tail lamps and flaps", chassis);
        a.box({end, 0, .82f}, {.09f, 1.5f, .11f}, frame, .01f);
        for (float s : sides) {
            for (float y : {.52f, .67f}) roundLamp(a, {end + .05f, s * y, .82f}, X, red);
            mudflap(a, end - .05f, s * flapY, .92f, .17f);
        }
    }
    void deckPlate(float x0, float x1) {
        auto a = group("Checker-plate catwalk", chassis);
        a.box({.5f * (x0 + x1), 0, 1.04f}, {x1 - x0, 1.02f, .03f}, mill, .005f);
        for (int i = 0; i < int((x1 - x0) / .06f); i++)
            for (int j = -7; j <= 7; j++)
                a.local(at({x0 + .035f + i * .06f, j * .065f, 1.057f}) *
                        Mat4::rotation_z((i + j) % 2 ? .785f : -.785f))
                    .box({}, {.042f, .009f, .006f}, alloy, .002f);
    }
    // Service, emergency and electrical lines sag between cab and trailer nose.
    void airLines(Vec3 from, Vec3 to) {
        auto a = group("Coiled air and power lines", trim);
        Mat colors[]{finish("air_line_red", {.38f, .012f, .01f}, .35f, .45f),
                     finish("air_line_blue", {.01f, .05f, .3f}, .2f, .45f),
                     finish("power_line_green", {.015f, .13f, .05f}, .25f, .5f)};
        for (int i = 0; i < 3; i++) {
            Vec3 p = from + Y * (.09f * (i - 1)), q = to + Y * (.17f * (i - 1));
            std::vector<Vec3> pts{p};
            constexpr int turns = 17, step = 9;
            for (int j = 0; j <= turns * step; j++) {
                float t = float(j) / (turns * step), th = j * kTwoPi / step;
                Vec3 m = lerp(p, q, .06f + .88f * t) - Z * (.42f * 4 * t * (1 - t));
                pts.push_back(m + Vec3{0, .036f * std::cos(th), .036f * std::sin(th)});
            }
            pts.push_back(q);
            a.tube(pts, .0075f, colors[i], 6);
            a.rod(q, q + X * .04f, .03f, colors[i], 14);
            a.box(p + X * -.01f, {.05f, .05f, .06f}, zinc, .008f);
        }
    }
};

struct Semi : Tractor {
    void landingGear(Assembly a, float x, float deck) {
        for (float s : sides) {
            auto f = a.side(s);
            f.box({x, .72f, .5f * (deck + .62f)}, {.13f, .13f, deck - .62f}, frame, .012f);
            f.box({x, .72f, .5f}, {.1f, .1f, .58f}, zinc, .01f);
            f.box({x, .72f, .215f}, {.28f, .27f, .025f}, frame, .008f);
            f.box({x, .72f, .245f}, {.09f, .12f, .05f}, frame, .008f);
            f.rod({x + .02f, .7f, .72f}, {x + .75f, .55f, deck - .02f}, .026f, frame);
            f.rod({x, .7f, .66f}, {x, 0, deck - .06f}, .022f, frame);
        }
        a.rod({x, -.66f, .88f}, {x, .66f, .88f}, .024f, zinc);
        a.box({x, .82f, .9f}, {.17f, .08f, .2f}, frame, .014f);
        a.tube({{x, .86f, .9f}, {x, 1.1f, .9f}, {x + .02f, 1.1f, .72f}, {x + .02f, 1.18f, .72f}}, .012f, zinc,
               8, .03f);
    }
    void tandem(Assembly a, const std::vector<float>& axles, float deck) {
        float x0 = axles.front() - .75f, x1 = axles.back() + .75f;
        for (float s : sides) {
            a.box({.5f * (x0 + x1), s * .53f, deck - .09f}, {x1 - x0, .09f, .16f}, frame, .008f);
            for (float x = x0 + .1f; x < x1; x += .15f)
                a.rod({x, s * .576f, deck - .09f}, {x, s * .58f, deck - .09f}, .021f, black, 12);
        }
        for (float x : axles) {
            axleSet(a, x, deck - .17f, .53f, .95f, false);
            a.rod({x + .36f, -.55f, deck - .2f}, {x + .36f, .55f, deck - .2f}, .04f, frame);
        }
        a.lathe(aim({x0 - .25f, -.42f, deck - .28f}, Y),
                {{0, 0}, {.012f, .09f}, {.03f, .115f}, {.81f, .115f}, {.83f, .09f}, {.84f, 0}}, frame, 28);
    }
    // Rear impact guard to FMVSS 224: full width bar 0.5 m above the road.
    void underride(Assembly a, float x, float top) {
        a.box({x, 0, .5f}, {.11f, 2.3f, .11f}, zinc, .012f);
        for (float s : sides) {
            a.box({x, s * .55f, .5f * (top + .55f)}, {.1f, .09f, top - .55f}, zinc, .01f);
            a.rod({x - .04f, s * .55f, .6f}, {x - .7f, s * .52f, top - .05f}, .03f, frame);
        }
        conspicuity(a, -1.12f, 1.12f, [&](float u, float v) { return Vec3{x + .057f, u, .5f + v}; }, .075f);
    }
};

struct DryVan : Semi {
    static constexpr float nose = 5.02f, tail = 21.02f, floorZ = 1.2f, top = 4.1f, half = 1.295f,
                           bottom = 1.06f;
    Mat van = enamel("trailer_white", {.6f, .605f, .6f}, .1f, .5f);
    Mat rail = finish("extruded_rail", {.4f, .405f, .41f}, .45f, .38f, .7f, .1f);
    Mat livery = enamel("livery_blue", paintColor({.014f, .055f, .17f}), .15f, .6f);
    Mat livery2 = enamel("livery_grey", {.17f, .18f, .19f}, .2f, .5f);

    // Plan outline of the box with 0.16 m radiused front corners.
    Vec3 sideWall(float x, float z) const {
        constexpr float r = .16f;
        float d = std::max(0.f, r - (x - nose));
        return {x, half - r + std::sqrt(std::max(0.f, r * r - d * d)), z};
    }
    void box() {
        auto a = group("Sheet-and-post dry van box", cargo);
        float length = tail - nose;
        for (float s : sides) {
            auto f = a.side(s);
            // Thin aluminum skins dish between posts at 0.41 m centres.
            f.skin(312, 14, van, [&](float u, float v) {
                float x = lerpf(nose + .16f, tail - .06f, u);
                Vec3 p = sideWall(x, lerpf(bottom + .13f, top - .1f, v));
                p.y -= .0035f * sq(std::sin((x - nose) / .41f * kPi)) * std::sin(v * kPi);
                return p;
            });
            f.skin(14, 4, van, [&](float u, float v) {
                float t = u * kHalfPi;
                return Vec3{nose + .16f * (1 - std::sin(t)), half - .16f * (1 - std::cos(t)),
                            lerpf(bottom + .02f, top, v)};
            });
            f.box({.5f * (nose + tail) + .08f, half + .006f, bottom + .07f}, {length - .16f, .034f, .15f},
                  rail, .008f);
            f.box({.5f * (nose + tail) + .08f, half - .004f, top - .055f}, {length - .16f, .05f, .11f}, rail,
                  .014f);
            f.trim(8, .012f, rail, [&](float u) {
                return Vec3{lerpf(nose + .17f, tail - .05f, u), half + .012f, bottom + .15f};
            });
            // Vertical lap seams at every third post
            for (float x = nose + 1.22f; x < tail - .3f; x += 1.22f)
                f.box({x, half + .0015f, .5f * (bottom + top) + .02f}, {.055f, .004f, top - bottom - .25f},
                      rail, .0015f);
            // Scuff liner and dock rash along the lower wall
            scuffs(f, s);
            stripes(f);
            conspicuity(f, nose + .4f, tail - .2f,
                        [&](float u, float v) { return Vec3{u, half + .0265f, bottom + .07f + v}; });
            for (float x : {nose + .3f, .5f * (nose + tail), tail - .25f}) {
                marker(f, {x, half + .024f, x > nose + 1 && x < tail - 1 ? bottom + .0f : top - .055f}, Y,
                       x > tail - 1 ? red : amber, .028f);
            }
            marker(f, {.5f * (nose + tail), half + .02f, bottom + .125f}, Y, amber, .022f);
        }
        a.skin(20, 6, van, [&](float u, float v) {
            return Vec3{nose, (half - .16f) * (2 * u - 1), lerpf(bottom + .02f, top, v)};
        });
        for (int i = -4; i <= 4; i++)
            a.box({nose - .004f, i * .25f, 2.6f}, {.012f, .045f, 2.7f}, rail, .004f);
        a.box({nose - .01f, 0, 1.55f}, {.03f, .56f, .3f}, rail, .008f);
        // One-piece roof sheet over bows, crowned to shed water
        auto roofAt = [&](float u, float v) {
            float q = 2 * v - 1, x = lerpf(nose + .02f, tail - .03f, u);
            float inset =
                x < nose + .16f ? .16f - std::sqrt(std::max(0.f, sq(.16f) - sq(nose + .16f - x))) : 0;
            float bow = .0055f * std::pow(std::abs(std::cos((x - nose) / .61f * kPi)), 9.f);
            float sag = .006f * gradient_noise({x * .8f, q * 2, 3});
            return Vec3{x, q * (half - .02f - inset),
                        top + .006f + (.022f + bow + sag) * (1 - q * q * q * q)};
        };
        Mat roofSheet = finish("roof_sheet", {.47f, .48f, .485f}, .5f, .4f, .35f, .1f);
        a.skin(520, 16, roofSheet, roofAt);
        for (float s : sides)
            for (float x : {nose + .04f, tail - .1f})
                a.box({x, s * (half - .1f), top + .01f}, {.1f, .16f, .03f}, rail, .008f);
        // Hand-applied repair patches read from above on an older trailer
        Rng rng(seed.child("roof patches"));
        for (int i = 0; i < int(2 + 5 * wear); i++) {
            float x = rng.range(nose + 1, tail - 1), q = rng.range(.15f, .85f), w = rng.range(.12f, .34f),
                  h = rng.range(.03f, .09f);
            a.skin(6, 6, rail, [&](float u, float v) {
                Vec3 p = roofAt((x + w * (u - .5f) - nose) / length, q + h * (v - .5f));
                p.z += .002f;
                return p;
            });
        }
        drift(a, 200, 24, [&](float u, float v) { return roofAt(.004f + .99f * u, .02f + .96f * v); }, .12f);
        // Underside: I-beam crossmembers on 0.31 m centres
        for (float x = nose + .3f; x < tail - .2f; x += .31f)
            a.as(chassis).box({x, 0, bottom + .05f}, {.045f, 2.5f, .1f}, frame, .003f);
        a.as(chassis).box({.5f * (nose + tail), 0, floorZ - .03f}, {length - .1f, 2.5f, .03f}, frame, .002f);
        a.as(chassis).box({nose + .85f, 0, bottom + .0f}, {1.5f, 1.05f, .025f}, frame, .006f);
    }
    void scuffs(Assembly f, float s) {
        Rng rng(seed.child("dock rash", s > 0));
        Mat scrape = finish("bare_scrape", {.27f, .27f, .265f}, .3f, .5f, .4f);
        for (int i = 0; i < int(26 * wear); i++) {
            float x = rng.range(nose + .4f, tail - .5f), z = bottom + .2f + .5f * sq(rng.uniform()),
                  len = rng.range(.04f, .34f), h = rng.range(.002f, .008f);
            float slope = rng.range(-.08f, .08f);
            f.skin(8, 2, scrape, [&](float u, float v) {
                float q = 2 * u - 1, taper = std::max(.05f, 1 - q * q);
                Vec3 p = sideWall(x + .5f * len * q, z + slope * len * q + h * taper * (2 * v - 1));
                return p + Y * .0012f;
            });
        }
    }
    void stripes(Assembly f) {
        // Two tapering bands that climb toward the tail
        auto band = [&](float x0, float x1, float z0, float rise, float h0, float h1, Mat m, float lift) {
            f.skin(150, 3, m, [&](float u, float v) {
                float x = lerpf(x0, x1, u), swell = u * u * (3 - 2 * u);
                float z = z0 + rise * swell + lerpf(h0, h1, swell) * (v - .5f);
                Vec3 p = sideWall(x, std::min(z, top - .13f));
                p.y -= .0035f * sq(std::sin((x - nose) / .41f * kPi)) *
                       std::sin(saturate((z - bottom) / (top - bottom)) * kPi);
                return p + Y * lift;
            });
        };
        band(nose + .2f, tail - .1f, 1.62f, .62f, .16f, .52f, livery, .0062f);
        band(nose + .2f, tail - .1f, 1.86f, .92f, .035f, .11f, livery2, .0062f);
        band(nose + .2f, tail - .1f, 1.42f, .28f, .03f, .07f, livery2, .0062f);
    }
    void rivets() {
        Prototype proto;
        proto.name = "Buck rivet";
        Assembly r{proto.meshes.emplace_back(), cargo};
        r.lathe({}, {{0, .0085f}, {.0028f, .0065f}, {.0042f, .003f}, {.0044f, 0}}, zinc, 8);
        InstanceGroup g;
        g.prototype_index = asset.add_prototype(std::move(proto));
        for (float s : sides) {
            Mat4 out = Mat4::rotation_x(s > 0 ? -kHalfPi : kHalfPi);
            for (int i = 1; i <= int((tail - nose) / .41f) - 1; i++) {
                float x = nose + i * .41f;
                for (float z = bottom + .2f; z < top - .14f; z += .1f)
                    g.add(at({x, s * (half + (i % 3 ? .0f : .0035f)), z}) * out);
            }
            for (float x = nose + .25f; x < tail - .1f; x += .1f)
                for (float z : {bottom + .165f, top - .125f}) g.add(at({x, s * (half + .0005f), z}) * out);
        }
        asset.instances.push_back(std::move(g));
    }
    void rearDoors() {
        auto a = group("Swing doors and lock rods", cargo);
        float mid = .5f * (bottom + top);
        // The recessed frame fills the daylight behind the door seals.
        a.box({tail - .055f, 0, mid}, {.044f, 2 * half - .08f, top - bottom - .1f}, hose, .004f);
        Mat lock = finish("galvanized_locks", {.21f, .225f, .235f}, .28f, .36f, .68f, .08f);
        for (float s : sides) {
            auto f = a.side(s);
            f.box({tail - .04f, half - .035f, mid}, {.1f, .085f, top - bottom}, zinc, .008f);
            f.box({tail - .005f, .5f * (half - .08f) + .004f, mid - .01f},
                  {.035f, half - .09f, top - bottom - .28f}, van, .006f);
            f.box({tail + .016f, .013f, mid - .01f}, {.012f, .026f, top - bottom - .28f}, hose, .003f);
            for (float y : {.32f, .86f}) {
                f.rod({tail + .045f, y, bottom + .08f}, {tail + .045f, y, top - .1f}, .021f, lock, 16);
                for (float z : {bottom + .24f, 1.95f, 2.6f, 3.3f, top - .28f})
                    f.box({tail + .03f, y, z}, {.045f, .075f, .06f}, zinc, .008f);
                for (float z : {bottom + .1f, top - .1f})
                    f.box({tail + .035f, y, z}, {.05f, .07f, .05f}, zinc, .008f);
                f.box({tail + .062f, y - .13f, 1.66f + (y > .5f ? .1f : 0)}, {.018f, .29f, .038f}, zinc,
                      .006f);
                f.box({tail + .05f, y - .27f, 1.66f + (y > .5f ? .1f : 0)}, {.035f, .05f, .08f}, zinc, .008f);
            }
            for (int i = 0; i < 5; i++) {
                float z = lerpf(bottom + .3f, top - .35f, i / 4.f);
                f.box({tail + .02f, half - .12f, z}, {.024f, .17f, .07f}, zinc, .005f);
                f.rod({tail + .02f, half - .02f, z - .05f}, {tail + .02f, half - .02f, z + .05f}, .014f, zinc,
                      10);
            }
            conspicuity(f, half - .36f, half - .06f,
                        [&](float u, float v) { return Vec3{tail + .014f, u, top - .19f + v}; });
            marker(f, {tail - .32f, half + .025f, bottom + .075f}, Y, amber, .031f);
            for (float y : {.62f, .79f}) roundLamp(a, {tail + .024f, s * y, bottom - .04f}, X, red, .063f);
            roundLamp(a, {tail + .024f, s * .96f, bottom - .04f}, X, opal);
        }
        a.box({tail - .03f, 0, bottom - .02f}, {.1f, 2 * half, .2f}, zinc, .01f);
        a.box({tail - .03f, 0, top - .05f}, {.1f, 2 * half, .13f}, zinc, .01f);
        conspicuity(
            a, -.55f, .55f, [&](float u, float v) { return Vec3{tail + .022f, u, bottom + .02f + v}; },
            .045f);
        for (float y : {-.16f, 0.f, .16f}) marker(a, {tail + .02f, y, top - .05f}, X, red, .024f);
        licence(a, at({tail + .03f, -.28f, bottom - .16f}) * Mat4::from_basis(Y, Z, X, {}));
        // Dock bumpers
        for (float s : sides) a.box({tail + .04f, s * 1.12f, bottom - .02f}, {.06f, .22f, .12f}, hose, .012f);
    }
    void skirts(float from, float to) {
        auto a = group("Aerodynamic side skirts", cargo);
        Mat skirt = finish("skirt_composite", {.5f, .5f, .495f}, .5f, .5f, 0, .25f);
        for (float s : sides) {
            auto f = a.side(s);
            f.skin(120, 8, skirt, [&](float u, float v) {
                float x = lerpf(from, to, u);
                float low = lerpf(.62f, .34f, smoothstep(0, .1f, u));
                float z = lerpf(bottom - .005f, low, v);
                return Vec3{x,
                            half - .035f - .05f * v - .28f * sq(1 - saturate(u / .16f)) +
                                .006f * std::sin(x * 2.2f) * v,
                            z};
            });
            f.trim(60, .012f, hose, [&](float u) {
                return Vec3{lerpf(from, to, u),
                            half - .085f - .28f * sq(1 - saturate(u / .16f)) +
                                .006f * std::sin(lerpf(from, to, u) * 2.2f),
                            lerpf(.62f, .34f, smoothstep(0, .1f, u))};
            });
            for (float x = from + 1.f; x < to; x += 1.18f) {
                f.box({x, half - .052f, .68f}, {.03f, .012f, .68f}, skirt, .003f);
                f.rod({x, half - .13f, .52f}, {x, .7f, bottom}, .016f, frame, 8);
                for (float z : {.45f, .68f, .95f})
                    f.rod({x, half - .05f, z}, {x, half - .038f + .0f, z}, .012f, zinc, 8);
            }
        }
    }
    void build() {
        std::vector<float> drives{5.42f, 6.74f}, rears{17.95f, 19.2f};
        hoodPanels();
        cabShell(plastic);
        interior();
        grille(9, false, chrome);
        bumper(.3f, .76f, chrome);
        sweptLamps();
        mirrors(chrome);
        sleeperTrim();
        {
            auto a = group("Saddle tanks, steps and exhaust", chassis);
            for (float s : sides) {
                auto f = a.side(s);
                steps(f, 1.98f, 2.52f, 1.2f);
                saddleTank(f, 2.62f, 4.15f, .9f);
                f.box({4.42f, .92f, .72f}, {.4f, .5f, .46f}, s > 0 ? frame : mill, .025f);
                stack(f, c.back + .19f, 1.06f, 4.12f);
            }
        }
        deckPlate(c.back + .03f, 5.35f);
        ladderFrame(7.42f, drives, true);
        tractorTail(7.42f, .98f);
        airLines({c.back + .02f, 0, 1.75f}, {nose - .05f, 0, 1.6f});
        box();
        rearDoors();
        skirts(8.9f, 16.95f);
        rivets();
        {
            auto a = group("Trailer running gear", chassis);
            landingGear(a, 8.45f, bottom);
            tandem(a, rears, bottom);
            underride(a, tail - .09f, bottom);
            for (float s : sides) mudflap(a, rears.back() + .72f, s * .98f, .98f, .16f);
        }
        std::vector<Hub> hubs{{c.steer, 1.075f, false}};
        for (float x : drives) hubs.push_back({x, 1.135f, true});
        for (float x : rears) hubs.push_back({x, 1.135f, true});
        mount(hubs, alloy, chrome, clampf(params.get_float("wheel_turn_deg", 0), -25, 25));
        if (params.get_float("parking_pad", 1) > 0)
            bay(tail, 1.95f, 1.8f);
        else
            asset.terrain_hint.enabled = false;
        settle(hubs);
        asset.terrain_hint.preferred_target_z = 1.9f;
        asset.terrain_hint.preferred_camera_dist = 24;
        finalize("semi_tractor_trailer_53ft", tail, 15400);
    }
    void sleeperTrim() {
        auto a = group("Sleeper doors, hatches and stripes", body);
        float x0 = c.doorEnd + .16f;
        for (float s : sides) {
            auto f = a.side(s);
            auto on = [&](float x, float z, float lift) { return Vec3{x, cabY(x, z) + lift, z}; };
            f.as(trim).trim(30, .006f, black, [&](float t) { return on(x0, lerpf(sill, 3.0f, t), 0); });
            // Bunk window and luggage hatch
            auto pocket = [&](float u, float v) {
                return on(lerpf(x0 + .3f, x0 + .95f, u), lerpf(2.08f, 2.62f, v), .004f);
            };
            f.as(window).skin(16, 12, smoke, [&](float u, float v) {
                float q = 2 * v - 1;
                return pocket(.5f + (u - .5f) * (1 - .14f * std::pow(std::abs(q), 6.f)), v) + Y * .002f;
            });
            f.as(trim).trim(64, .016f, hose, [&](float t) {
                float th = t * kTwoPi, cs = std::cos(th), sn = std::sin(th);
                auto p = [](float k) { return std::copysign(std::pow(std::abs(k), .42f), k); };
                return pocket(.5f + .5f * p(cs), .5f + .5f * p(sn));
            });
            f.as(trim).trim(72, .006f, black, [&](float t) {
                float th = t * kTwoPi;
                auto p = [](float k) { return std::copysign(std::pow(std::abs(k), .2f), k); };
                return on(x0 + .62f + .42f * p(std::cos(th)), 1.38f + .24f * p(std::sin(th)), .001f);
            });
            f.as(trim).box(on(x0 + .92f, 1.38f, .008f), {.07f, .018f, .1f}, chrome, .006f);
            f.skin(90, 4, accent, [&](float u, float v) {
                float x = lerpf(c.cowl + .13f, c.back - .02f, u),
                      z = lerpf(1.42f, 1.72f, u * u) + lerpf(.07f, .22f, u) * (v - .5f);
                return on(x, z, .0035f + .009f * bell((z - 1.32f) / .035f));
            });
        }
        airHorns(a.as(trim), c.glassHead + 1.25f);
    }
};

bool generate_asset(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& asset) {
    asset = {};
    asset.meshes.reserve(48);
    CabShape c{.nose = .13f,
               .cowl = 1.92f,
               .steer = 1.24f,
               .archR = .6f,
               .width = 1.21f,
               .noseWidth = 1.15f,
               .crownNose = .56f,
               .crownCowl = .78f,
               .topNose = 1.62f,
               .topCowl = 1.95f,
               .fenderNose = 1.27f,
               .fenderCowl = 1.62f,
               .fenderHump = .05f,
               .setback = .02f,
               .wrap = .42f,
               .grilleBottom = .74f,
               .skirt = .62f,
               .glassBase = 1.98f,
               .glassHead = 2.42f,
               .belt = 1.97f,
               .header = 2.72f,
               .roof = 2.83f,
               .back = 4.6f,
               .doorEnd = 3.12f,
               .roofBack = 3.92f,
               .classic = false};
    Rig rig{asset, seed, env, params, {.512f, .288f, .286f}};
    Mat paint = rig.enamel("cab_basecoat", rig.paintColor({.014f, .055f, .17f}), .3f, .95f, false);
    Mat accent = rig.enamel("cab_stripe", {.5f, .51f, .52f}, .35f, .8f);
    DryVan truck{{{std::move(rig), c, paint, accent}}};
    truck.build();
    return true;
}
}  // namespace

SIERRA_DEFINE_ASSET(
    "semi_tractor_trailer_53ft", "vehicle.commercial",
    "Class 8 high-roof sleeper tractor with chrome stacks and saddle tanks pulling a riveted 53 ft dry van",
    generate_asset)
