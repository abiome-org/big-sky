#include "sierra/geom_ops.hpp"
#include "sierra/plugin.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <string>
#include <utility>
#include <vector>

namespace {
using namespace sierra;
using B = BuiltinMaterial;
using Mat = MaterialId;
constexpr Vec3 Y{0, 1, 0}, Z{0, 0, 1};
constexpr float sides[]{1, -1};

float bell(float x) { return std::exp(-x * x); }
Mat4 at(Vec3 p) { return Mat4::translation(p); }
Mat4 aim(Vec3 p, Vec3 dir) {
    auto b = Basis::from_normal(dir);
    return Mat4::from_basis(b.tangent, b.bitangent, b.normal, p);
}

// Rounded rectangular opening in the (x, z) chart of a body side.
struct Opening {
    float x, z, w, h, r;
};

// Vehicle space: +X is the leading end, z = 0 is the top of rail.
struct Assembly {
    Mesh& mesh;
    PartId part;
    Mat4 frame{};
    Assembly local(Mat4 xf) const { return {mesh, part, frame * xf}; }
    Assembly as(PartId id) const { return {mesh, id, frame}; }
    Assembly side(float s) const { return local(Mat4::scale({1, s, 1})); }

    void box(Vec3 p, Vec3 size, Mat mat, float bevel = .006f) const {
        bevel = std::min(bevel, .3f * std::min({size.x, size.y, size.z}));
        geom_ops::append_mesh(mesh, geom_ops::make_beveled_box(size * .5f, bevel, mat, part), frame * at(p));
    }
    void rod(Vec3 p, Vec3 q, float r, Mat mat, int n = 12) const {
        geom_ops::append_mesh(mesh, geom_ops::make_cylinder(r, r, length(q - p), n, 1, mat, part),
                              frame * aim(p, q - p));
    }
    template <class F> void patch(int cols, int rows, Mat mat, F point, bool flip = false) const {
        geom_ops::append_mesh(mesh, grid(cols, rows, mat, point, flip), frame);
    }
    // Body charts run (along, up) with the outward normal at up x along: +x on
    // the +Y flank, -y on the leading end, +y on the trailing end.
    template <class F> void sheet(int cols, int rows, Mat mat, F point) const { patch(cols, rows, mat, point, true); }
    // Counterclockwise quadrilateral seen from outside, cut fine enough to carry grime.
    void facet(Vec3 a, Vec3 b, Vec3 c, Vec3 d, Mat mat, float cell = .16f) const {
        int n = std::max(1, int(std::max(length(b - a), length(c - d)) / cell));
        int m = std::max(1, int(std::max(length(d - a), length(c - b)) / cell));
        patch(n, m, mat, [&](float u, float v) { return lerp(lerp(a, b, u), lerp(d, c, u), v); });
    }
    void tube(std::vector<Vec3> pts, float r, Mat mat, int n = 8, float bend = 0) const {
        if (bend > 0) {
            std::vector<Vec3> soft{pts.front()};
            for (size_t i = 1; i + 1 < pts.size(); i++) {
                Vec3 a = pts[i - 1] - pts[i], b = pts[i + 1] - pts[i];
                Vec3 p = pts[i] + normalize(a) * std::min(bend, .48f * length(a));
                Vec3 q = pts[i] + normalize(b) * std::min(bend, .48f * length(b));
                for (int j = 0; j <= 5; j++) {
                    float t = j / 5.f;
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
    void coil(Vec3 base, float height, float radius, float wire, float turns, Mat mat) const {
        std::vector<Vec3> pts;
        int n = int(turns * 16);
        for (int i = 0; i <= n; i++) {
            float t = float(i) / n, a = t * turns * kTwoPi;
            pts.push_back(base + Vec3{radius * std::cos(a), radius * std::sin(a), wire + t * (height - 2 * wire)});
        }
        tube(std::move(pts), wire, mat, 7);
    }
    // Profile is (distance along local Z, radius). Sharp corners keep split normals.
    void lathe(Mat4 xf, const std::vector<Vec2>& prof, Mat mat, int n = 32) const {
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
    // Chamfered box girder along X. Stations give centre y, width, bottom and top.
    struct Station {
        float x, y, w, lo, hi;
    };
    template <class F> void beam(int n, float bevel, Mat mat, F station) const {
        auto corner = [&](float t, int k) {
            Station s = station(t);
            float b = std::min({bevel, .3f * s.w, .3f * (s.hi - s.lo)}), h = s.w * .5f;
            const Vec2 ring[]{{-h + b, s.lo}, {h - b, s.lo}, {h, s.lo + b}, {h, s.hi - b},
                              {h - b, s.hi},  {-h + b, s.hi}, {-h, s.hi - b}, {-h, s.lo + b}};
            return Vec3{s.x, s.y + ring[k % 8].x, ring[k % 8].y};
        };
        for (int k = 0; k < 8; k++)
            patch(1, n, mat, [&](float u, float v) { return corner(v, k + (u > .5f)); });
        for (float end : {0.f, 1.f})
            patch(4, 1, mat, [&](float u, float v) {
                int i = int(std::lround(u * 4));
                return corner(end, v > .5f ? (8 - i) % 8 : i);
            }, end == 0);
    }
    // Panel of a curved side around one rounded opening, with its reveal,
    // gasket and a flush pane that follows the same curvature.
    template <class S>
    void bay(S surf, float x0, float x1, float z0, float z1, Opening o, float depth, Mat skin, Mat seal,
             Mat pane, PartId glazing) const {
        std::vector<Vec2> in, out;
        const Vec2 dir[]{{1, 0}, {0, 1}, {-1, 0}, {0, -1}};
        float a = o.w * .5f - o.r, b = o.h * .5f - o.r;
        const Vec2 arc[]{{o.x + a, o.z + b}, {o.x - a, o.z + b}, {o.x - a, o.z - b}, {o.x + a, o.z - b}};
        const Vec2 rim[]{{x1, z1}, {x0, z1}, {x0, z0}, {x1, z0}};
        for (int k = 0; k < 4; k++) {
            auto project = [&](Vec2 p, int d) {
                return d % 2 ? Vec2{p.x, rim[d == 1 ? 0 : 2].y} : Vec2{rim[d == 0 ? 0 : 1].x, p.y};
            };
            Vec2 start = project(arc[k] + dir[k] * o.r, k), stop = project(arc[k] + dir[(k + 1) % 4] * o.r, (k + 1) % 4);
            for (int i = 0; i <= 8; i++) {
                float t = i / 8.f, ang = t * kHalfPi;
                in.push_back(arc[k] + (dir[k] * std::cos(ang) + dir[(k + 1) % 4] * std::sin(ang)) * o.r);
                out.push_back(t < .5f ? start + (rim[k] - start) * (2 * t) : rim[k] + (stop - rim[k]) * (2 * t - 1));
            }
            Vec2 from = in.back(), next = arc[(k + 1) % 4] + dir[(k + 1) % 4] * o.r;
            int cuts = std::max(2, int(length(next - from) / .25f));
            for (int i = 1; i < cuts; i++) {
                Vec2 p = from + (next - from) * (float(i) / cuts);
                in.push_back(p);
                out.push_back(project(p, (k + 1) % 4));
            }
        }
        in.push_back(in.front());
        out.push_back(out.front());
        int n = int(in.size()) - 1;
        auto normal = [&](Vec2 p) {
            constexpr float e = .004f;
            return normalize(cross(surf(p.x, p.y + e) - surf(p.x, p.y - e), surf(p.x + e, p.y) - surf(p.x - e, p.y)));
        };
        auto idx = [&](float u) { return size_t(std::lround(u * n)); };
        patch(n, 3, skin, [&](float u, float v) {
            Vec2 p = in[idx(u)] + (out[idx(u)] - in[idx(u)]) * v;
            return surf(p.x, p.y);
        });
        patch(n, 1, seal, [&](float u, float v) {
            Vec2 p = in[idx(u)];
            return surf(p.x, p.y) - normal(p) * (depth * 1.1f * v);
        });
        std::vector<Vec3> ring;
        for (Vec2 p : in) ring.push_back(surf(p.x, p.y) - normal(p) * (depth * .6f));
        tube(ring, .007f, seal, 5);
        as(glazing).sheet(6, 6, pane, [&](float u, float v) {
            Vec2 p{o.x + (u - .5f) * (o.w + .02f), o.z + (v - .5f) * (o.h + .02f)};
            return surf(p.x, p.y) - normal(p) * depth;
        });
    }
    // Stencil strokes on a 4 x 6 lattice. The map places text-plane metres on a surface.
    template <class F> void letter(const std::string& text, float h, Mat mat, F map, float weight = .13f) const {
        static const std::pair<char, const char*> glyphs[]{
            {'0', "10 30 41 45 36 16 05 01 10"}, {'1', "04 16 10"}, {'2', "05 16 36 45 44 00 40"},
            {'3', "05 16 36 45 44 33 42 41 30 10 01|13 33"}, {'4', "30 36 02 42"},
            {'5', "46 06 03 33 42 41 30 10 01"}, {'6', "36 16 05 01 10 30 41 42 33 03"}, {'7', "06 46 10"},
            {'8', "13 04 05 16 36 45 44 33 13 02 01 10 30 41 42 33"}, {'9', "43 13 04 05 16 36 45 41 30 10"},
            {'A', "00 04 26 44 40|02 42"}, {'B', "00 06 36 45 44 33 03|33 42 41 30 00"},
            {'E', "46 06 00 40|03 33"}, {'G', "45 36 16 05 01 10 30 41 43 23"}, {'I', "10 16"},
            {'K', "00 06|46 03 40"}, {'L', "06 00 40"}, {'M', "00 06 23 46 40"}, {'O', "10 30 41 45 36 16 05 01 10"},
            {'P', "00 06 36 45 44 33 03"}, {'R', "00 06 36 45 44 33 03|23 40"},
            {'S', "45 36 16 05 04 13 33 42 41 30 10 01"}, {'T', "06 46|26 20"}, {'V', "06 20 46"},
            {'X', "00 46|06 40"}, {'Y', "06 23 46|23 20"}};
        float pen = 0;
        for (char c : text) {
            for (auto& [key, strokes] : glyphs) {
                if (key != c) continue;
                Vec2 last;
                bool down = false;
                for (const char* p = strokes; *p; p++) {
                    if (*p == '|') down = false;
                    if (*p < '0' || *p > '9') continue;
                    Vec2 q = Vec2{float(p[0] - '0'), float(p[1] - '0')} * (h / 6) + Vec2{pen, 0};
                    p++;
                    if (down) {
                        Vec2 d = q - last;
                        d = d / length(d);
                        Vec2 o = Vec2{-d.y, d.x} * (h * weight * .5f), a = last - d * (h * weight * .32f),
                             b = q + d * (h * weight * .32f);
                        patch(3, 1, mat, [&](float u, float v) { return map(a + (b - a) * u + o * (2 * v - 1)); });
                    }
                    last = q;
                    down = true;
                }
            }
            pen += c == ' ' ? h * .45f : c == '1' || c == 'I' ? h * .52f : h * .88f;
        }
    }

private:
    template <class F> Mesh grid(int cols, int rows, Mat mat, F& point, bool flip) const {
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

// Standard-gauge running gear, permanent way and finishes for one vehicle.
struct RollingStock {
    AssetGeometry& asset;
    Seed seed;
    const EnvState& env;
    const AssetParams& params;
    float wear = saturate(.7f * env.weathering + .3f * env.age), wet = saturate(env.moisture),
          burn = saturate(env.burn_severity), snowfall = saturate(env.snow_load);
    PartId wheels = asset.register_part("Wheelsets", "vehicle.wheel");
    PartId truck = asset.register_part("Bogie frames and suspension", "vehicle.chassis");

    Assembly group(const char* name, PartId part) {
        // Assemblies hold references, so the list must never reallocate.
        asset.meshes.reserve(96);
        auto& m = asset.meshes.emplace_back();
        m.name = name;
        return {m, part};
    }
    Mat finish(const char* name, Vec3 rgb, float nir, float rough, float metal = 0, float coat = 0) {
        auto m = asset.custom_materials.get(metal > 0 ? mat_id(B::GalvanizedSteel) : mat_id(B::DarkInterior));
        m.name = asset.asset_name + "_" + name;
        m.micro_detail = MicroDetailType::None;
        m.reflectance = Spectrum12::from_rgb_and_nir(lerp(rgb, {.021f, .018f, .016f}, burn), lerpf(nir, .03f, burn));
        // Brake dust lifts dark parts slightly and dulls bright ones.
        m.weathering_tint = lerp(rgb * .55f, {.12f, .085f, .058f}, lerpf(.08f, .45f, smoothstep(.008f, .06f, luminance(rgb))));
        m.roughness = lerpf(rough, .92f, burn);
        m.roughness_variation = .08f;
        m.moisture_darkening = .16f;
        m.metallic = metal * (1 - burn);
        m.coat_weight = coat * (1 - burn);
        m.coat_roughness = .1f;
        return asset.custom_materials.register_material(m);
    }
    // Sheet and castings carry fine grain plus metre-scale tonal drift.
    Mat grained(const char* name, Vec3 rgb, float nir, float rough, float metal, float coat, float scale,
                float strength, MicroDetailType detail = MicroDetailType::CorrugatedMetal) {
        auto m = asset.custom_materials.get(finish(name, rgb, nir, rough, metal, coat));
        m.micro_detail = detail;
        m.bump_scale = scale;
        m.bump_strength = strength;
        return asset.custom_materials.set_material(m);
    }
    Mat enamel(const char* name, Vec3 rgb, float coat = .75f) {
        float nir = .07f + .82f * (rgb.x * .5f + rgb.y * .35f + rgb.z * .15f);
        return grained(name, rgb, nir, .3f + .16f * wear, 0, coat * (1 - .55f * wear), 380, .012f);
    }
    Mat pane(const char* name, float t) {
        auto m = asset.custom_materials.get(mat_id(B::ArchitecturalGlass));
        m.name = asset.asset_name + "_" + name;
        m.transmittance = Spectrum12::from_rgb_and_nir(Vec3{.86f, .96f, .95f} * t * (1 - .8f * burn), .5f * t);
        return asset.custom_materials.register_material(m);
    }
    Mat black = finish("shadow_black", {.006f, .006f, .006f}, .012f, .95f);
    Mat rubber = finish("rubber", {.016f, .016f, .016f}, .03f, .72f);
    Mat casting = grained("cast_steel", {.052f, .045f, .038f}, .09f, .66f, .25f, 0, 210, .05f);
    Mat spring = finish("spring_steel", {.036f, .032f, .029f}, .07f, .5f, .3f, .15f);
    Mat tread = finish("polished_tread", {.47f, .46f, .44f}, .5f, .24f, .95f);
    Mat wheelFace = grained("wheel_face", {.085f, .055f, .037f}, .13f, .7f, .25f, 0, 160, .05f);
    Mat hardware = finish("plated_hardware", {.3f, .3f, .29f}, .34f, .42f, .8f);
    Mat snow = finish("settled_snow", {.82f, .86f, .9f}, .74f, .9f);

    // Axle on the local Y axis. Conical 1:40 tread runs 1435 mm gauge.
    uint32_t wheelset(float R, bool discs) {
        Prototype proto;
        proto.name = "Flanged wheelset";
        Assembly a{proto.meshes.emplace_back(), wheels};
        a.rod({0, -.7f, 0}, {0, .7f, 0}, .085f, wheelFace, 20);
        float hub = std::min(.17f, R * .42f);
        for (float s : sides) {
            Mat4 xf = Mat4::scale({1, s, 1}) * at({0, .68f, 0}) * Mat4::rotation_x(-kHalfPi);
            a.lathe(xf, {{0, R + .012f}, {.008f, R + .026f}, {.017f, R + .029f}, {.026f, R + .022f}, {.034f, R + .007f},
                         {.044f, R + .001f}, {.075f, R}, {.115f, R - .002f}, {.132f, R - .006f}, {.139f, R - .013f}},
                    tread, 72);
            a.lathe(xf, {{.139f, R - .013f}, {.14f, R - .06f}, {.128f, R - .068f}, {.1f, R - .085f}, {.07f, lerpf(hub, R, .55f)},
                         {.075f, lerpf(hub, R, .2f)}, {.11f, hub + .01f}, {.165f, hub - .005f}, {.17f, hub - .02f}, {.17f, .06f}},
                    wheelFace, 56);
            a.lathe(xf, {{-.02f, .08f}, {0, hub}, {.035f, hub + .03f}, {.03f, R - .08f}, {0, R - .062f}, {0, R + .012f}},
                    wheelFace, 56);
            a.rod({0, s * .84f, 0}, {0, s * .9f, 0}, hub * .62f, casting, 20);
            if (discs)
                a.lathe(xf, {{.142f, R * .8f}, {.152f, R * .8f}, {.152f, R * .5f}, {.142f, R * .5f}}, tread, 48);
        }
        return asset.add_prototype(std::move(proto));
    }

    // Seat the vehicle at the given rail height, then bake grime from height and exposure.
    // Splash fades out by `clean` metres above rail.
    void settle(float seat, size_t bodies, size_t running, float clean) {
        float lift = params.get_float("rail_top", seat);
        for (size_t i = 0; i < bodies; i++)
            for (Vec3& p : asset.meshes[i].positions) p.z += lift;
        for (size_t i = 0; i < running; i++)
            for (Mat4& xf : asset.instances[i].transforms) xf = at({0, 0, lift}) * xf;
        auto& hint = asset.terrain_hint;
        hint.patch_radius = 34;
        hint.slope_deg = 0;
        hint.relief_amplitude = .16f;
        hint.accent_radius = 11;
        hint.grass_density = .9f;
        hint.preferred_target_z = lift + 1.8f;
        hint.preferred_camera_dist = 1;
        AttrBakeOptions bake;
        bake.ao_samples = 20;
        bake.ao_radius = .8f;
        geom_ops::populate_surface_attrs(asset, bake);
        Vec3 offset = Rng(seed.child("grime")).unit_sphere() * 19;
        for (size_t i = 0; i < bodies; i++)
            for (size_t j = 0; j < asset.meshes[i].positions.size(); j++) {
                Vec3 p = asset.meshes[i].positions[j];
                auto& a = asset.meshes[i].attrs[j];
                float up = saturate(asset.meshes[i].normals[j].z), low = 1 - smoothstep(.3f, clean, p.z - lift);
                float drift = gradient_noise(p * 1.3f + offset) + .5f * gradient_noise(p * 6 + offset);
                a.wear = wear * saturate(.16f + .75f * low + .3f * up + .22f * drift);
                a.drip_factor *= wear * (.35f + .4f * low);
                a.moisture = wet * (.12f + .4f * up);
                a.color_jitter = clampf(a.color_jitter + .2f * drift + .25f * low * wear, -1, 1);
            }
        // Repeated parts sit well clear of the ground at every placement.
        for (auto& proto : asset.prototypes)
            for (auto& m : proto.meshes)
                for (auto& a : m.attrs) a.height_above_ground = 1, a.wear = .55f * wear, a.drip_factor *= .3f;
        for (auto& m : asset.meshes) {
            m.positions.shrink_to_fit(), m.normals.shrink_to_fit(), m.tangents.shrink_to_fit(), m.uvs.shrink_to_fit();
            m.attrs.shrink_to_fit(), m.indices.shrink_to_fit(), m.face_materials.shrink_to_fit(), m.face_parts.shrink_to_fit();
        }
        asset.bounds = geom_ops::compute_asset_bounds(asset);
    }
};

struct PassengerStock : RollingStock {
    PartId cabin = asset.register_part("Passenger saloon", "vehicle.interior");
    Mat rib = finish("seat_shell", {.13f, .135f, .14f}, .2f, .5f);
    Mat lining = finish("saloon_lining", {.42f, .42f, .4f}, .44f, .6f);
    Mat carpet = finish("saloon_floor", {.06f, .062f, .068f}, .14f, .85f);

    // One forward-facing double seat, floor at z = 0, window side toward +Y.
    uint32_t seat(Mat cloth, Mat rest, bool high) {
        Prototype proto;
        proto.name = "Double seat";
        Assembly a{proto.meshes.emplace_back(), cabin};
        float tall = high ? .78f : .54f;
        for (float s : sides) {
            a.box({0, s * .235f, .42f}, {.46f, .43f, .12f}, cloth, .04f);
            auto back = a.local(at({-.25f, s * .235f, .46f}) * Mat4::rotation_y(-.2f));
            back.box({0, 0, tall * .5f}, {.1f, .42f, tall}, cloth, .035f);
            back.box({-.05f, 0, tall * .5f}, {.03f, .43f, tall - .04f}, rib, .012f);
            if (high) back.box({.045f, 0, tall - .13f}, {.05f, .27f, .19f}, rest, .02f);
        }
        for (float y : {-.47f, 0.f, .47f}) a.box({-.04f, y, .6f}, {.36f, .035f, .035f}, rib, .01f);
        a.box({0, 0, .2f}, {.09f, .6f, .36f}, rib, .015f);
        if (!high) a.tube({{-.4f, -.3f, .96f}, {-.42f, -.3f, 1.04f}, {-.42f, .3f, 1.04f}, {-.4f, .3f, .96f}}, .013f, hardware, 6, .04f);
        return asset.add_prototype(std::move(proto));
    }

    struct Bogie {
        float base, radius, half; // wheelbase, wheel radius, lateral centre of the side frames
        bool coils;               // coil primaries, otherwise rubber chevrons
    };
    uint32_t bogie(Bogie b) {
        Prototype proto;
        proto.name = "Two-axle passenger bogie";
        Assembly a{proto.meshes.emplace_back(), truck};
        float R = b.radius, reach = b.base * .5f;
        for (float s : sides) {
            float y = s * b.half;
            auto rise = [&](float x) { return smoothstep(.28f, reach - .32f, std::abs(x)); };
            a.beam(48, .025f, casting, [&](float t) {
                float x = lerpf(-reach - .42f, reach + .42f, t), up = R * .42f * rise(x);
                return Assembly::Station{x, y, .15f, R - .04f + up + .06f * smoothstep(reach + .15f, reach + .42f, std::abs(x)), R + .19f + up};
            });
            a.lathe(at({0, y, R + .19f}), {{0, .2f}, {.02f, .23f}, {.06f, .26f}, {.1f, .25f}, {.14f, .26f}, {.18f, .23f}, {.2f, .2f}, {.23f, .2f}, {.23f, .01f}}, rubber, 30);
            a.box({0, y + s * .085f, R + .07f}, {.3f, .02f, .14f}, casting, .008f);
            for (float e : sides) {
                float ax = e * reach;
                a.box({ax, y, R}, {.24f, .22f, .24f}, casting, .035f);
                a.lathe(Mat4::scale({1, s, 1}) * at({ax, b.half + .11f, R}) * Mat4::rotation_x(-kHalfPi), {{0, .1f}, {.03f, .1f}, {.045f, .085f}, {.05f, .03f}, {.06f, .003f}}, casting, 24);
                for (float g : sides) {
                    float x = ax + g * .2f, foot = R - .15f, seat = R + .4f * R;
                    a.box({x, y, foot + .02f}, {.18f, .19f, .035f}, casting, .01f);
                    if (b.coils) a.coil({x, y, foot + .03f}, seat - foot, .07f, .015f, 4.5f, spring);
                    else
                        for (int i = 0; i < 4; i++) a.box({x, y, foot + .06f + i * (seat - foot - .04f) / 4}, {.15f, .16f, .032f}, i % 2 ? casting : rubber, .006f);
                }
                // Vertical damper, brake caliper and wheel-slide cable.
                a.rod({ax + e * .36f, y + s * .11f, R - .1f}, {ax + e * .36f, y + s * .11f, R + .12f}, .03f, spring, 12);
                a.rod({ax + e * .36f, y + s * .11f, R + .12f}, {ax + e * .36f, y + s * .11f, R + .34f}, .018f, hardware, 10);
                a.box({ax - e * (R * .75f), s * .8f, R}, {.18f, .12f, .24f}, casting, .03f);
                a.tube({{ax, y + s * .17f, R + .03f}, {ax - e * .2f, y + s * .14f, R + .3f}, {ax - e * .5f, y + s * .1f, R + .3f}, {ax - e * .7f, y, R + .22f}}, .011f, rubber, 6, .1f);
            }
            // Yaw damper alongside the bolster.
            a.rod({-.62f, y + s * .13f, R + .12f}, {.05f, y + s * .13f, R + .12f}, .036f, spring, 14);
            a.rod({.05f, y + s * .13f, R + .12f}, {.6f, y + s * .13f, R + .12f}, .02f, hardware, 10);
        }
        for (float s : sides) a.rod({s * .3f, -b.half, R + .06f}, {s * .3f, b.half, R + .06f}, .08f, casting, 18);
        for (float e : sides) a.rod({e * (reach - .42f), -.5f, R + .02f}, {e * (reach - .42f), .45f, R + .02f}, R * .5f, casting, 20);
        return asset.add_prototype(std::move(proto));
    }

    void running(float pivot, Bogie b, bool discs) {
        InstanceGroup frames, sets;
        frames.prototype_index = bogie(b);
        sets.prototype_index = wheelset(b.radius, discs);
        for (float s : sides) {
            frames.add(at({s * pivot, 0, 0}));
            for (float e : sides) sets.add(at({s * pivot + e * b.base * .5f, 0, b.radius}) * Mat4::rotation_y(s + 2 * e));
        }
        asset.instances = {frames, sets};
    }
};

// Diamond pantograph on four post insulators. `raise` runs from folded to working height.
struct Pantograph {
    Mat arm, porcelain, carbon, copper;
    void post(Assembly a, Vec3 p, float h) const {
        std::vector<Vec2> sheds{{0, .055f}, {.02f, .055f}};
        for (float z = .03f; z < h - .04f; z += .032f) {
            sheds.push_back({z, .034f});
            sheds.push_back({z + .012f, .068f});
            sheds.push_back({z + .018f, .066f});
        }
        sheds.push_back({h - .02f, .034f});
        sheds.push_back({h, .04f});
        sheds.push_back({h, .002f});
        a.lathe(at(p), sheds, porcelain, 20);
    }
    void build(Assembly a, Vec3 base, float raise) const {
        constexpr float post_h = .26f, lower = 1.03f, upper = 1.36f;
        for (float e : sides)
            for (float s : sides) post(a, base + Vec3{e * .72f, s * .52f, 0}, post_h);
        auto b = a.local(at(base + Z * (post_h + .03f)));
        for (float s : sides) b.box({0, s * .52f, 0}, {1.7f, .06f, .06f}, arm, .008f);
        for (float x : {-.72f, 0.f, .72f}) b.box({x, 0, 0}, {.06f, 1.1f, .06f}, arm, .008f);
        float t = lerpf(.09f, .82f, saturate(raise)), kx = .45f + lower * std::cos(t), kz = .07f + lower * std::sin(t);
        float hz = kz + std::sqrt(upper * upper - (kx - .15f) * (kx - .15f));
        for (float e : sides) {
            b.rod({e * .45f, -.6f, .07f}, {e * .45f, .6f, .07f}, .035f, arm, 14);
            b.rod({e * kx, -.52f, kz}, {e * kx, .52f, kz}, .02f, arm, 10);
            for (float s : sides) {
                b.rod({e * .45f, s * .55f, .07f}, {e * kx, s * .5f, kz}, .024f, arm, 10);
                b.rod({e * kx, s * .5f, kz}, {e * .15f, s * .36f, hz}, .017f, arm, 10);
                b.rod({e * kx, s * .5f, kz}, {e * .15f, s * -.36f, hz}, .007f, arm, 8);
                b.rod({e * .45f, s * .55f, .07f}, {e * kx, s * -.5f, kz}, .008f, arm, 8);
            }
            b.rod({e * .15f, -.4f, hz}, {e * .15f, .4f, hz}, .014f, arm, 8);
            for (float s : sides) b.rod({e * .15f, s * .34f, hz}, {e * .15f, s * .34f, hz + .1f}, .012f, arm, 8);
            // Carbon strip on a bow with down-turned horns.
            b.box({e * .15f, 0, hz + .125f}, {.05f, 1.08f, .022f}, carbon, .004f);
            b.tube({{e * .15f, -.86f, hz - .1f}, {e * .15f, -.74f, hz + .05f}, {e * .15f, -.54f, hz + .108f}, {e * .15f, .54f, hz + .108f}, {e * .15f, .74f, hz + .05f}, {e * .15f, .86f, hz - .1f}},
                   .013f, arm, 8, .12f);
        }
        for (float s : sides) {
            b.rod({-.15f, s * .7f, hz + .07f}, {.15f, s * .7f, hz + .07f}, .01f, arm, 8);
            b.coil({s * .2f, 0, .02f}, .1f, .05f, .009f, 3, arm);
        }
        b.tube({{.45f, .3f, .1f}, {.3f, .3f, .22f}, {-.1f, .34f, .1f}, {-.72f, .4f, .04f}}, .012f, copper, 7, .1f);
    }
};

// Two-section low-floor car. Each section is authored toward +X from the
// articulation, then turned about the origin for the trailing half.
struct Streetcar : PassengerStock {
    static constexpr float half = 1.325f, nose = 11.0f, mask = 9.3f, joint = .52f, floorZ = .38f;
    static constexpr float hem = .2f, skirt = .44f, belt = 1.02f, head = 2.72f, eave = 3.0f, crown = 3.34f;
    static constexpr float pivot = 6.0f, slabTop = .03f;

    PartId body = asset.register_part("Painted body modules", "vehicle.body");
    PartId roof = asset.register_part("Roof equipment and pantograph", "vehicle.roof");
    PartId trim = asset.register_part("Seals, mirrors and fittings", "vehicle.trim");
    PartId window = asset.register_part("Panoramic glazing", "vehicle.glass");
    PartId doorway = asset.register_part("Sliding plug doors", "vehicle.door");
    PartId lamp = asset.register_part("Lamps and destination signs", "vehicle.lamp");
    PartId gangway = asset.register_part("Articulation bellows", "vehicle.articulation");

    Vec3 accent() const {
        auto name = params.get_string("livery", "green");
        Vec3 c{.012f, .17f, .075f};
        if (name == "red") c = {.33f, .014f, .014f};
        if (name == "blue") c = {.009f, .075f, .25f};
        if (name == "orange") c = {.52f, .13f, .01f};
        return c;
    }
    Mat white = enamel("body_white", {.6f, .605f, .59f}, .9f);
    Mat colour = enamel("accent", accent(), .9f);
    Mat gloss = finish("glazing_black", {.009f, .01f, .011f}, .018f, .13f, 0, .85f);
    Mat hemMat = grained("skirt_grey", {.045f, .046f, .049f}, .07f, .5f, 0, .2f, 200, .03f);
    Mat roofing = grained("roof_grey", {.33f, .335f, .335f}, .35f, .55f, 0, .1f, 150, .04f);
    Mat grey = grained("equipment_grey", {.17f, .175f, .18f}, .2f, .5f, .1f, .1f, 180, .03f);
    Mat glass = pane("saloon_glass", .5f), screenGlass = pane("windscreen", .72f);
    Mat led = finish("led_reflector", {.8f, .82f, .84f}, .78f, .12f, .6f);
    Mat red = finish("red_lens", {.4f, .008f, .01f}, .3f, .2f, 0, .8f);
    Mat amber = finish("led_display", {.68f, .26f, .02f}, .35f, .35f);
    Mat cloth = finish("seat_moquette", {.02f, .085f, .06f}, .24f, .88f);
    Mat pole = enamel("stanchion_yellow", {.6f, .36f, .02f}, .6f);
    Mat bellows = finish("bellows_rubber", {.03f, .031f, .033f}, .05f, .78f);

    static float width(float z) { return half - .05f * std::pow(std::max(0.f, z - belt) / 2, 1.5f) - .03f * std::max(0.f, belt - z); }
    static float reach(float z) { return nose - .4f * std::max(0.f, z - 1.05f) - .12f * std::pow(std::max(0.f, .9f - z), 1.6f); }
    static Vec3 flank(float x, float z) { return {x, width(z), z}; }
    // Mask wraps from the flank (q = 0) to the centreline (q = 1) on a superellipse.
    static Vec3 face(float q, float z) {
        float t = q * kHalfPi;
        return {mask + (reach(z) - mask) * std::pow(std::max(0.f, std::sin(t)), .62f), width(z) * std::pow(std::max(0.f, std::cos(t)), .62f), z};
    }
    static Vec3 faceNormal(float q, float z) {
        return normalize(cross(face(q, z + .01f) - face(q, z - .01f), face(q + .004f, z) - face(q - .004f, z)));
    }

    void section(Assembly a) {
        for (float s : sides) {
            auto f = a.side(s);
            auto surf = [](float x, float z) { return flank(x, z); };
            auto run = [&](Mat mat, float x0, float x1, float z0, float z1) {
                f.sheet(std::max(1, int((x1 - x0) / .17f)), std::max(1, int((z1 - z0) / .1f)), mat, [&](float u, float v) { return surf(lerpf(x0, x1, u), lerpf(z0, z1, v)); });
            };
            struct Bay {
                float x0, x1;
                bool door;
            };
            const Bay bays[]{{joint, 1.95f, false}, {1.95f, 3.35f, true}, {3.35f, 4.72f, false}, {4.72f, 6.1f, false}, {6.1f, 7.5f, true}, {7.5f, 8.72f, false}};
            for (auto b : bays) {
                float mid = (b.x0 + b.x1) * .5f, w = b.x1 - b.x0;
                run(white, b.x0, b.x1, head, eave);
                if (!b.door) {
                    bool wheel = std::abs(mid - pivot) < 1.4f || mid < .9f;
                    if (!wheel) run(hemMat, b.x0, b.x1, hem, skirt);
                    run(colour, b.x0, b.x1, skirt, belt);
                    f.bay(surf, b.x0, b.x1, belt, head, {mid, 1.86f, w - .1f, 1.5f, .12f}, .006f, gloss, rubber, glass, window);
                } else {
                    run(hemMat, b.x0, b.x1, hem, .33f);
                    doors(f, b.x0, b.x1);
                }
            }
            run(colour, 8.72f, mask, skirt, belt);
            run(hemMat, 8.72f, mask, hem, skirt);
            run(white, 8.72f, mask, head, eave);
            run(gloss, 8.72f, mask, belt, head);
            front(f, s);
            f.as(trim).tube({flank(joint, eave) + Y * .004f, flank(mask, eave) + Y * .004f}, .012f, white, 6);
            f.as(trim).tube({flank(joint, belt) + Y * .001f, flank(1.95f, belt) + Y * .001f}, .005f, rubber, 5);
            for (float x : {3.35f, 6.1f, 8.72f})
                f.as(trim).tube({flank(x, .45f), flank(x, 1.0f), flank(x, 1.8f), flank(x, 2.98f)}, .0035f, rubber, 5);
            a.letter("BIG SKY", .2f, white, [&](Vec2 p) { return Vec3{4.72f + s * (.58f - p.x), s * (width(.7f) + .004f), .64f + p.y}; }, .16f);
            a.letter(params.get_string("car_number", "108"), .15f, white, [&](Vec2 p) { return Vec3{8.6f + s * (.2f - p.x), s * (width(.7f) + .004f), .66f + p.y}; }, .16f);
        }
        // Roof skin follows the plan of the mask and closes over the cab.
        for (float s : sides) {
            auto r = a.side(s).as(roof);
            auto cap = [](float v) { return Vec2{std::pow(std::max(0.f, std::cos(v * kHalfPi)), .5f), eave + (crown - eave) * std::pow(std::sin(v * kHalfPi), .75f)}; };
            r.sheet(48, 16, roofing, [&](float u, float v) { return Vec3{lerpf(joint, mask, u), width(eave) * cap(v).x, cap(v).y}; });
            r.sheet(26, 16, white, [&](float u, float v) {
                Vec3 p = face(u, eave);
                return Vec3{mask + (p.x - mask) * cap(v).x, p.y * cap(v).x, cap(v).y};
            });
        }
        // Bulkhead behind the bellows and a dark underfloor tray.
        for (float s : sides) {
            a.side(s).patch(1, 12, hemMat, [&](float u, float v) { return Vec3{joint, lerpf(.86f, width(1), u), lerpf(hem, eave, v)}; });
        }
        a.facet({joint, .86f, 2.5f}, {joint, -.86f, 2.5f}, {joint, -width(eave), eave}, {joint, width(eave), eave}, hemMat);
        a.box({5.4f, 0, .66f}, {1.0f, 2.2f, .05f}, black, 0);
        a.box({2.4f, 0, .28f}, {3.3f, 2.4f, .1f}, black, 0);
        a.box({8.7f, 0, .28f}, {2.7f, 2.2f, .1f}, black, 0);
    }
    void doors(Assembly f, float x0, float x1) {
        auto d = f.as(doorway);
        float mid = (x0 + x1) * .5f;
        for (float e : sides) {
            float lo = e > 0 ? mid + .006f : x0 + .02f, hi = e > 0 ? x1 - .02f : mid - .006f;
            d.bay([](float x, float z) { return flank(x, z) - Y * .012f; }, lo, hi, .35f, head - .01f,
                  {(lo + hi) * .5f, 1.56f, hi - lo - .15f, 2.04f, .07f}, .008f, colour, rubber, glass, window);
            f.as(trim).box({e > 0 ? x1 - .01f : x0 + .01f, half - .03f, 1.53f}, {.022f, .06f, 2.36f}, rubber, .004f);
            f.as(trim).tube({flank(mid + e * .14f, 1.05f), flank(mid + e * .14f, 1.07f) + Y * .03f, flank(mid + e * .14f, 1.6f) + Y * .03f, flank(mid + e * .14f, 1.62f)}, .009f, hardware, 6, .02f);
        }
        f.as(trim).box({mid, half - .035f, 1.53f}, {.014f, .05f, 2.36f}, rubber, .004f);
        f.as(trim).box({mid, half - .02f, .345f}, {x1 - x0 - .03f, .12f, .022f}, hardware, .005f);
        f.as(trim).box({mid, half - .03f, head + .005f}, {x1 - x0, .06f, .03f}, rubber, .005f);
        f.as(lamp).lathe(at(flank(x1 + .08f, 1.14f)) * Mat4::rotation_x(-kHalfPi), {{0, .034f}, {.012f, .032f}, {.018f, .02f}, {.019f, .001f}}, pole, 18);
        f.as(lamp).box(flank(mid, 2.86f), {.34f, .012f, .04f}, amber, .004f);
    }
    void front(Assembly f, float s) {
        auto strip = [&](Assembly to, Mat mat, float q0, float q1, float z0, float z1, int n, int m) {
            to.sheet(n, m, mat, [&](float u, float v) { return face(lerpf(q0, q1, u), lerpf(z0, z1, v)); });
        };
        constexpr float sill = 1.16f, brow = 2.6f, post = .3f;
        strip(f, hemMat, 0, 1, hem, skirt, 30, 3);
        strip(f, colour, 0, 1, skirt, belt, 30, 6);
        strip(f, gloss, 0, 1, belt, sill, 30, 2);
        strip(f.as(window), screenGlass, post, 1, sill, brow, 30, 14);
        strip(f, gloss, 0, post, sill, brow, 12, 14);
        strip(f, gloss, 0, 1, brow, head, 30, 2);
        strip(f, white, 0, 1, head, eave, 30, 4);
        // Windscreen gasket, wiper, sign box and camera arm.
        std::vector<Vec3> rim;
        for (int i = 0; i <= 12; i++) rim.push_back(face(1 - (1 - post) * i / 12, sill));
        for (int i = 1; i <= 10; i++) rim.push_back(face(post, lerpf(sill, brow, i / 10.f)));
        for (int i = 1; i <= 12; i++) rim.push_back(face(post + (1 - post) * i / 12, brow));
        f.as(trim).tube(rim, .009f, rubber, 6);
        auto on = [&](float q, float z, float lift) { return face(q, z) + faceNormal(q, z) * lift; };
        f.as(trim).tube({on(.86f, 1.12f, .02f), on(.8f, 1.5f, .03f), on(.72f, 1.95f, .025f)}, .008f, rubber, 6);
        std::vector<Vec3> blade;
        for (int i = 0; i <= 12; i++) blade.push_back(on(.74f - .02f * i / 12, 1.42f + .95f * i / 12, .012f));
        f.as(trim).tube(blade, .007f, rubber, 5);
        f.as(trim).tube({flank(9.42f, 2.42f), {9.62f, half + .1f, 2.44f}, {9.84f, half + .12f, 2.4f}}, .016f, hemMat, 8, .06f);
        f.as(trim).box({9.88f, half + .12f, 2.3f}, {.07f, .1f, .26f}, hemMat, .02f);
        // Headlamp cluster set in a black lens running along the belt corner.
        f.as(lamp).sheet(18, 5, gloss, [&](float u, float v) {
            float w = .75f + .25f * u;
            return on(.4f + .36f * u, .87f + .17f * (v - .5f) * w + .05f * (1 - u), .006f);
        });
        for (int i = 0; i < 3; i++) {
            float q = .69f - .1f * i;
            Vec3 p = on(q, .885f + .017f * i, .008f);
            f.as(lamp).lathe(aim(p, faceNormal(q, .88f)), {{0, .058f - .006f * i}, {.01f, .054f - .006f * i}, {.004f, .03f}, {.002f, .001f}}, i == 2 ? red : led, 20);
        }
        // Energy-absorbing bumper lip.
        std::vector<Vec3> lip;
        for (int i = 0; i <= 24; i++) lip.push_back(on(i / 24.f, skirt, .004f));
        f.as(trim).tube(lip, .018f, rubber, 7);
        if (s < 0) return;
        f.as(trim).box({nose + .01f, 0, .56f}, {.05f, .5f, .17f}, colour, .02f);
        // Destination matrix behind the top of the windscreen.
        f.as(lamp).box({reach(2.52f) - .12f, 0, 2.5f}, {.03f, 1.5f, .2f}, black, .005f);
        f.letter("5 PARK", .13f, amber, [&](Vec2 p) { return Vec3{reach(2.52f) - .1f, p.x - .33f, 2.435f + p.y}; }, .16f);
    }

    void roofGear(Assembly a, bool leading) {
        auto pod = [&](float x0, float x1, float w, float h, Mat mat) {
            a.sheet(36, 24, mat, [&](float u, float v) {
                float y = 1 - 2 * v, x = 2 * u - 1, ends = std::pow(std::max(0.f, 1 - std::pow(std::abs(x), 16.f)), .5f), rim = std::pow(std::max(0.f, 1 - std::pow(std::abs(y), 10.f)), .5f);
                return Vec3{lerpf(x0, x1, u), w * y, crown - .06f + (h + .06f) * ends * rim};
            });
        };
        auto fan = [&](Vec3 p, float R) {
            a.lathe(at(p), {{-.02f, R + .035f}, {.025f, R + .03f}, {.03f, R}, {0, R}}, hemMat, 32);
            a.lathe(at(p), {{.002f, R}, {.003f, .002f}}, black, 24);
            for (int i = 0; i < 7; i++)
                a.local(at(p) * Mat4::rotation_z(i * kTwoPi / 7)).patch(5, 2, hemMat, [&](float u, float v) {
                    float r = lerpf(.05f, R - .02f, u), t = (v - .5f) * .6f;
                    return Vec3{r * std::cos(t), r * std::sin(t), .01f + .06f * r * t};
                });
            for (int i = 1; i < 6; i++) {
                std::vector<Vec3> ring;
                for (int j = 0; j <= 28; j++) ring.push_back(p + Vec3{R * i / 6 * std::cos(j * kTwoPi / 28), R * i / 6 * std::sin(j * kTwoPi / 28), .032f});
                a.tube(ring, .004f, hardware, 5);
            }
        };
        pod(7.0f, 9.2f, .98f, .27f, white);
        for (float x : {7.65f, 8.55f}) fan({x, 0, crown + .272f}, .33f);
        for (float s : sides) {
            for (int i = 0; i < 11; i++) a.box({7.3f + i * .16f, s * .975f, crown + .11f}, {.1f, .03f, .12f}, black, .004f);
            // Low screens hide the equipment from the street.
            a.side(s).box({3.7f, 1.12f, crown + .02f}, {5.6f, .025f, .24f}, white, .008f);
            for (float x : {1.2f, 2.6f, 4.8f, 6.2f}) a.side(s).box({x, 1.06f, crown - .02f}, {.05f, .1f, .16f}, hardware, .006f);
        }
        if (leading) {
            Pantograph pan{finish("pantograph_steel", {.28f, .28f, .28f}, .33f, .42f, .6f), finish("grey_insulator", {.2f, .085f, .05f}, .2f, .2f, 0, .8f),
                           finish("carbon_strip", {.018f, .018f, .02f}, .03f, .45f), finish("copper_shunt", {.36f, .17f, .09f}, .45f, .4f, .8f)};
            a.box({3.5f, 0, crown + .0f}, {2.3f, 1.5f, .05f}, grey, .01f);
            pan.build(a, {3.5f, 0, crown + .02f}, params.get_float("pantograph", 1));
            pan.post(a, {5.35f, .3f, crown}, .26f);
            a.tube({{4.3f, .4f, crown + .3f}, {5.35f, .3f, crown + .27f}, {5.9f, .2f, crown + .16f}}, .015f, pan.copper, 7, .1f);
            pod(5.5f, 6.85f, .72f, .24f, grey);
        } else {
            pod(1.1f, 3.1f, .8f, .24f, grey);
            for (int i = 0; i < 9; i++) a.box({1.4f + i * .17f, 0, crown + .245f}, {.09f, 1.15f, .014f}, black, .003f);
            pod(3.5f, 5.2f, .8f, .21f, grey);
            for (float y : {-.4f, .4f}) a.box({4.35f, y, crown + .215f}, {1.3f, .06f, .02f}, hardware, .004f);
            a.box({6.1f, .1f, crown + .06f}, {.7f, .9f, .2f}, grey, .03f);
        }
        for (float y : {-.95f, .95f}) a.tube({{.6f, y, crown - .03f}, {3.0f, y, crown + .0f}, {6.8f, y, crown + .0f}}, .022f, rubber, 7);
        for (float x : {6.95f, .85f}) {
            a.rod({x, -.55f, crown - .02f}, {x, -.55f, crown + .3f}, .008f, hemMat, 6);
            a.lathe(at({x, -.55f, crown - .02f}), {{0, .06f}, {.05f, .05f}, {.07f, .012f}}, white, 16);
        }
        if (snowfall > 0)
            a.sheet(80, 14, snow, [&](float u, float v) {
                float x = lerpf(.6f, 9.7f, u), edge = std::min({u, 1 - u, v, 1 - v}), y = 1.02f * (1 - 2 * v);
                return Vec3{x, y, crown - .04f - .07f * y * y + .15f * snowfall * smoothstep(0, .1f, edge) * (1 + .4f * gradient_noise(Vec3{x * 2, y * 2, 4}))};
            });
    }

    void saloon(Assembly a, InstanceGroup& seats, Mat4 turn) {
        a.box({4.95f, 0, floorZ - .02f}, {8.8f, 2.5f, .04f}, carpet, 0);
        a.box({4.95f, 0, 2.86f}, {8.8f, 2.2f, .03f}, lining, 0);
        a.box({9.32f, .55f, 1.6f}, {.04f, 1.3f, 2.4f}, rib, .01f);
        for (float s : sides) {
            a.box({4.95f, s * .7f, 2.82f}, {8.6f, .12f, .02f}, finish("ceiling_light", {.8f, .8f, .78f}, .78f, .5f), 0);
            a.rod({.7f, s * .52f, 2.42f}, {9.1f, s * .52f, 2.42f}, .017f, pole, 10);
            for (float x : {1.9f, 2.65f, 3.4f, 4.7f, 6.05f, 6.8f, 7.55f, 8.9f}) a.rod({x, s * .52f, floorZ}, {x, s * .52f, 2.82f}, .017f, pole, 10);
            for (float x : {1.93f, 3.37f, 6.08f, 7.52f}) a.box({x, s * .92f, 1.0f}, {.025f, .7f, 1.1f}, rib, .008f);
            for (float x : {.95f, 1.62f, 3.85f, 4.55f, 5.25f, 5.92f, 7.95f, 8.6f})
                seats.add(turn * at({x, s * .84f, floorZ + (x > 3.5f && x < 6 ? .22f : 0)}) * Mat4::rotation_z(std::fmod(x * 3, 2.f) > 1 ? kPi : 0) * Mat4::scale({1, .92f, 1}));
        }
        // Driver's desk, seat and grab rail in the slanted cab.
        a.box({10.15f, 0, .95f}, {.7f, 1.8f, .3f}, rib, .1f);
        a.local(at({10.0f, 0, 1.16f}) * Mat4::rotation_y(.35f)).box({}, {.34f, .8f, .06f}, hemMat, .02f);
        a.box({9.62f, -.1f, .95f}, {.46f, .5f, .14f}, hemMat, .05f);
        a.local(at({9.42f, -.1f, 1.32f}) * Mat4::rotation_y(-.12f)).box({}, {.12f, .48f, .75f}, hemMat, .05f);
        a.box({10.0f, 0, .36f}, {1.4f, 2.1f, .04f}, carpet, 0);
    }

    void articulation() {
        auto a = group("Articulation", gangway);
        // Pleats zigzag between the frames on a rounded portal section.
        constexpr int folds = 11;
        auto ring = [](float u, float out) {
            float t = u * kTwoPi, c = std::cos(t), s = std::sin(t);
            return Vec2{(1.18f + out) * std::copysign(std::pow(std::abs(c), .3f), c), 1.7f + (1.32f + out) * std::copysign(std::pow(std::abs(s), .3f), s)};
        };
        a.patch(96, folds * 6, bellows, [&](float u, float v) {
            float k = v * folds, fold = std::abs(2 * (k - std::floor(k)) - 1);
            Vec2 p = ring(u, .06f - .085f * std::pow(fold, 1.4f));
            return Vec3{lerpf(-joint, joint, v), p.x, p.y};
        });
        for (float s : sides) {
            std::vector<Vec3> frame;
            for (int i = 0; i <= 96; i++) {
                Vec2 p = ring(i / 96.f, .045f);
                frame.push_back({s * (joint - .015f), p.x, p.y});
            }
            a.tube(frame, .022f, hemMat, 7);
            a.box({0, s * 1.265f, .42f}, {.98f, .03f, .46f}, hemMat, .012f);
            // Roof damper and flexible train lines across the joint.
            a.rod({-.75f, s * .45f, crown + .05f}, {.1f, s * .45f, crown + .05f}, .035f, hemMat, 14);
            a.rod({.1f, s * .45f, crown + .05f}, {.75f, s * .45f, crown + .05f}, .02f, hardware, 10);
            for (int i = 0; i < 4; i++) {
                float y = s * (.68f + i * .08f);
                a.tube({{-.8f, y, crown - .02f}, {-.4f, y, crown + .11f}, {0, y + .02f, crown + .13f}, {.4f, y, crown + .11f}, {.8f, y, crown - .02f}}, .018f, rubber, 7, .15f);
            }
        }
        a.box({0, 0, floorZ - .02f}, {1.3f, 1.7f, .05f}, hemMat, .01f);
    }

    // Grooved rail cast into a concrete slab with asphalt lanes either side.
    void street() {
        PartId rail = asset.register_part("Grooved girder rails", "rail.track");
        PartId paving = asset.register_part("Embedded track slab", "ground.concrete");
        PartId road = asset.register_part("Carriageway", "ground.asphalt");
        Seed root = seed.child("street");
        Vec3 offset = Rng(root.child("offset")).unit_sphere() * 21;
        Mat concrete = grained("track_slab", {.25f, .24f, .22f}, .29f, .84f, 0, 0, 38, .12f, MicroDetailType::LimeMortar);
        Mat asphalt = mat_id(B::AsphaltWeathered);
        Mat rust = grained("groove_rust", {.07f, .042f, .028f}, .12f, .8f, .2f, 0, 110, .07f);
        Mat paint = grained("lane_paint", {.5f, .49f, .45f}, .48f, .6f, 0, .1f, 60, .1f, MicroDetailType::LimeMortar);
        Mat sett = grained("granite_sett", {.19f, .183f, .175f}, .24f, .78f, 0, 0, 60, .2f, MicroDetailType::LimeMortar);
        constexpr float L = 12.6f, edge = 1.72f, kerb = 1.95f, side = 3.7f;
        auto grade = [&](float x, float y) {
            Vec3 p = Vec3{x, y, 0} + offset;
            return .0016f * gradient_noise(p * 3) + .0012f * gradient_noise(p * 14);
        };
        auto g = group("Embedded track", paving);
        auto strip = [&](float y0, float y1, Mat mat, float z, int rows) {
            // Expansion joints every 3.15 m are tooled into the pour.
            g.patch(420, rows, mat, [&](float u, float v) {
                float x = L * (2 * u - 1), y = lerpf(y0, y1, v), j = std::abs(x / 3.15f - std::round(x / 3.15f)) * 3.15f;
                return Vec3{x, y, slabTop + z + grade(x, y) - .008f * smoothstep(.035f, .008f, j)};
            });
        };
        strip(-.64f, .64f, concrete, 0, 16);
        for (float s : sides) {
            auto lane = [&](float a, float b, Mat mat, float z, int rows) { s > 0 ? strip(a, b, mat, z, rows) : strip(-b, -a, mat, z, rows); };
            lane(.808f, edge, concrete, 0, 12);
            lane(.64f, .653f, rubber, -.002f, 1);
            lane(.795f, .808f, rubber, -.002f, 1);
            const Vec2 girder[]{{.653f, -.02f}, {.653f, 0}, {.673f, 0}, {.677f, -.006f}, {.68f, -.044f}, {.709f, -.047f}, {.7165f, -.012f}, {.722f, -.003f}, {.732f, 0}, {.788f, 0}, {.795f, -.005f}, {.795f, -.02f}};
            for (size_t i = 0; i + 1 < std::size(girder); i++) {
                Vec2 p = girder[i], q = girder[i + 1];
                bool worn = (p.x > .7f && q.x < .789f && p.y > -.02f) || p.x == .653f;
                g.as(rail).patch(120, 1, worn && p.y > -.013f ? tread : rust, [&](float u, float v) {
                    Vec2 r = p + (q - p) * v;
                    return Vec3{L * (2 * u - 1), s * r.x, slabTop + r.y};
                }, s < 0);
            }
            auto r = group("Asphalt lane", road);
            r.patch(200, 14, asphalt, [&](float u, float v) {
                float x = L * (2 * u - 1), y = s * lerpf(kerb, side, v);
                return Vec3{x, y, slabTop - .012f - .022f * std::pow(v, 3.f) + 3 * grade(x, y)};
            }, s < 0);
            r.patch(180, 2, paint, [&](float u, float v) {
                float x = L * (2 * u - 1), y = s * (2.16f + .1f * v);
                return Vec3{x, y, slabTop - .0085f - .022f * std::pow((2.16f - kerb) / (side - kerb), 3.f) + 3 * grade(x, y) - .003f * smoothstep(.18f, .4f, gradient_noise(Vec3{x * 5, y * 9, 0} + offset))};
            }, s < 0);
        }
        // Double course of granite setts edges the slab.
        Prototype proto;
        proto.name = "Granite sett";
        Assembly b{proto.meshes.emplace_back(), paving};
        b.box({0, 0, -.05f}, {.182f, .102f, .1f}, sett, .009f);
        InstanceGroup setts;
        setts.prototype_index = asset.add_prototype(std::move(proto));
        for (float s : sides)
            for (int row = 0; row < 2; row++)
                for (int i = 0; i < int(2 * L / .194f); i++) {
                    Rng rng(root.child("sett", uint64_t(i * 4 + row * 2 + (s > 0))));
                    float x = -L + .1f + i * .194f + row * .097f, tone = rng.range(.65f, 1.2f), lift = rng.range(-.004f, .003f), yaw = rng.range(-.025f, .025f), warm = rng.range(-.05f, .05f);
                    InstanceState state;
                    state.tint_scale = Vec3{1 + warm, 1, 1 - warm} * tone;
                    if (x < L - .08f) setts.add(at({x, s * (edge + .06f + row * .113f), slabTop + lift}) * Mat4::rotation_z(yaw), state);
                }
        asset.instances.push_back(std::move(setts));
        auto bed = group("Mortar bed", paving);
        for (float s : sides)
            bed.patch(60, 1, rust, [&](float u, float v) { return Vec3{L * (2 * u - 1), s * lerpf(edge, kerb, v), slabTop - .018f}; }, s < 0);
        for (float e : sides) bed.box({e * (L + .07f), 0, slabTop - .105f}, {.16f, 2 * kerb, .2f}, concrete, .012f);
        if (snowfall > 0)
            for (float s : sides)
                group("Ploughed snow", paving).patch(160, 16, snow, [&](float u, float v) {
                    float x = L * (2 * u - 1), y = s * lerpf(.86f, side, v);
                    return Vec3{x, y, slabTop - .01f + .14f * snowfall * (.5f + .7f * bell((v - .5f) / .3f) + .5f * gradient_noise(Vec3{x, y, 0} * 2 + offset))};
                }, s < 0);

        CutoutVolume pad;
        pad.half_extents = {L + .4f, side + .3f, 1};
        pad.target_z = -.02f;
        pad.blend_width = 3;
        pad.surface_material = mat_id(B::AsphaltWeathered);
        asset.cutouts.push_back(pad);
        asset.terrain_hint.ground_material = asset.terrain_hint.accent_material = mat_id(B::AsphaltWeathered);
        asset.terrain_hint.scatter_grass = false;
    }

    void build() {
        running(pivot - .6f, {1.8f, .3f, .98f, false}, true);
        // The unpowered centre truck carries both sections under the joint.
        asset.instances[0].add(Mat4{});
        for (float e : sides) asset.instances[1].add(at({e * .9f, 0, .3f}) * Mat4::rotation_y(e));
        InstanceGroup seats;
        seats.prototype_index = seat(cloth, cloth, false);
        for (float turn : {0.f, kPi}) {
            Mat4 xf = Mat4::rotation_z(turn);
            section(group(turn > 0 ? "Trailing section" : "Leading section", body).local(xf));
            roofGear(group("Roof equipment", roof).local(xf), turn == 0);
            saloon(group("Saloon and cab", cabin).local(xf), seats, xf);
        }
        articulation();
        asset.instances.push_back(std::move(seats));
        size_t bodies = asset.meshes.size(), groups = asset.instances.size();
        bool laid = params.get_float("track", 1) > 0;
        if (laid) street();
        settle(laid ? slabTop : 0, bodies, groups, 1.1f);
        asset.terrain_hint.relief_amplitude = .04f;
        asset.estimated_mass_kg = 31500;
    }
};

bool generate(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& asset) {
    asset = {};
    asset.asset_name = "light_rail_tram_car";
    asset.category = "vehicle.rail";
    Streetcar car{{{asset, seed, env, params}}};
    car.build();
    return true;
}
} // namespace
SIERRA_DEFINE_ASSET("light_rail_tram_car", "vehicle.rail",
                    "Articulated two-section low-floor streetcar with pleated bellows on grooved street track", generate)
