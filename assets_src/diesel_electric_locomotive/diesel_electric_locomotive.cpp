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
constexpr Vec3 X{1, 0, 0}, Y{0, 1, 0}, Z{0, 0, 1};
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
    // Counterclockwise simple polygon in local XY, extruded along +Z.
    void prism(Mat4 xf, const std::vector<Vec2>& o, float depth, Mat mat, int cuts = 1) const {
        auto area = [](Vec2 a, Vec2 b, Vec2 c) { return (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x); };
        Mesh m;
        m.default_part = part;
        m.default_material = mat;
        uint32_t n = o.size();
        for (float z : {0.f, depth})
            for (Vec2 p : o) m.positions.push_back({p.x, p.y, z});
        std::vector<uint32_t> loop(n);
        for (uint32_t i = 0; i < n; i++) loop[i] = i;
        while (loop.size() > 2) {
            size_t k = loop.size(), best = 0;
            for (size_t i = 0; i < k; i++) {
                uint32_t a = loop[(i + k - 1) % k], b = loop[i], c = loop[(i + 1) % k];
                if (area(o[a], o[b], o[c]) <= 0) continue;
                bool ear = true;
                for (uint32_t j : loop)
                    ear &= j == a || j == b || j == c || area(o[a], o[b], o[j]) < 0 || area(o[b], o[c], o[j]) < 0 ||
                           area(o[c], o[a], o[j]) < 0;
                if (ear) {
                    best = i;
                    break;
                }
            }
            uint32_t a = loop[(best + k - 1) % k], b = loop[best], c = loop[(best + 1) % k];
            m.indices.insert(m.indices.end(), {a, c, b, a + n, b + n, c + n});
            loop.erase(loop.begin() + long(best));
        }
        geom_ops::append_mesh(mesh, m, frame * xf);
        for (uint32_t i = 0; i < n; i++) {
            Vec2 p = o[i], q = o[(i + 1) % n];
            local(xf).patch(1, cuts, mat, [&](float u, float v) {
                return Vec3{lerpf(p.x, q.x, u), lerpf(p.y, q.y, u), v * depth};
            });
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

    // Prism frame: a (y, z) outline extruded toward +X.
    static Mat4 alongX(Vec3 p) { return Mat4::from_basis(Y, Z, X, p); }
    struct Way {
        float half;    // rail length either side of the origin
        bool concrete; // monoblock concrete rather than timber sleepers
    };
    static constexpr float railTop = .56f, tieTop = .355f, shoulder = 1.68f, toe = 2.62f;
    float bed(Vec2 p, float half, Vec3 offset) const {
        float out = std::hypot(std::max(0.f, std::abs(p.y) - shoulder), std::max(0.f, std::abs(p.x) - half) * 1.2f);
        float z = tieTop - .035f + .02f * bell((std::abs(p.y) - 1.45f) / .2f) - .025f * bell(p.y / .5f);
        z -= .5f * std::max(0.f, std::sqrt(out * out + .012f) - .11f);
        Vec3 q = Vec3{p.x, p.y, 0} + offset;
        return z + .022f * gradient_noise(q * 1.7f) + .016f * gradient_noise(q * 9) + .012f * gradient_noise(q * 23);
    }
    void track(Way way) {
        PartId rail = asset.register_part("Running rails and fastenings", "rail.track");
        PartId tie = asset.register_part("Sleepers", "rail.sleeper");
        PartId stone = asset.register_part("Crushed granite ballast", "ground.ballast");
        Seed root = seed.child("track");
        Vec3 offset = Rng(root.child("offset")).unit_sphere() * 23;
        Mat rust = grained("rail_web", {.098f, .052f, .031f}, .16f, .82f, .2f, 0, 90, .08f);
        Mat iron = grained("fastening", {.075f, .046f, .032f}, .13f, .75f, .3f, 0, 140, .06f);
        Mat gravel = grained("ballast_fines", {.05f, .044f, .037f}, .08f, .95f, 0, 0, 42, .35f, MicroDetailType::SoilGravel);
        Mat granite = grained("crushed_granite", {.225f, .213f, .195f}, .27f, .86f, 0, 0, 55, .2f, MicroDetailType::LimeMortar);

        auto r = group("Running rails", rail);
        const Vec2 half[]{{.076f, 0},     {.076f, .011f}, {.024f, .03f},   {.0095f, .052f}, {.0085f, .09f}, {.011f, .128f},
                          {.0355f, .141f}, {.0372f, .168f}, {.0335f, .179f}, {.021f, .1845f}, {.008f, .186f}};
        std::vector<Vec2> outline(std::begin(half), std::end(half));
        for (int i = int(std::size(half)) - 1; i >= 0; i--) outline.push_back({-half[i].x, half[i].y});
        for (float s : sides) {
            r.prism(alongX({-way.half, s * .7545f, railTop - .186f}), outline, 2 * way.half, rust, int(way.half * 6));
            r.patch(int(way.half * 6), 4, tread, [&](float u, float v) {
                float y = .052f * (v - .5f);
                return Vec3{way.half * (2 * u - 1), s * .7545f + y - s * .004f, railTop + .0006f - 1.6f * y * y};
            });
        }

        // Three sleeper castings or sawn timbers, repeated with small laying errors.
        constexpr int kinds = 3;
        Mat mat = way.concrete ? grained("sleeper_concrete", {.245f, .235f, .215f}, .29f, .85f, 0, 0, 40, .12f, MicroDetailType::LimeMortar)
                               : grained("sleeper_timber", {.058f, .045f, .034f}, .13f, .88f, 0, 0, 60, .1f, MicroDetailType::LimeMortar);
        InstanceGroup groups[kinds];
        for (int k = 0; k < kinds; k++) {
            Prototype proto;
            proto.name = way.concrete ? "Prestressed concrete sleeper" : "Creosoted timber sleeper";
            Assembly a{proto.meshes.emplace_back(), tie};
            Vec3 q = offset + Vec3(7.f * k);
            float w = way.concrete ? .13f : .115f;
            auto top = [&](float x, float y) {
                if (way.concrete) return -.032f * smoothstep(.95f, .35f, std::abs(y)) + .003f * gradient_noise(Vec3{x, y, 0} * 30 + q);
                float grain = gradient_noise(Vec3{x * 46, y * 1.7f, 0} + q);
                return .004f * grain - .016f * smoothstep(.22f, .5f, gradient_noise(Vec3{x * 24, y * .9f, 5} + q)) -
                       .014f * smoothstep(1.2f, 1.3f, std::abs(y)) * std::abs(grain);
            };
            a.patch(way.concrete ? 6 : 20, 44, mat, [&](float u, float v) {
                float x = w * (2 * u - 1), y = 1.3f * (2 * v - 1);
                return Vec3{x, y, top(x, y)};
            });
            for (float s : sides) {
                a.patch(44, 1, mat, [&](float u, float v) {
                    float y = 1.3f * (2 * u - 1), x = s * (w + (way.concrete ? .035f : .001f) * v);
                    return Vec3{x, y, lerpf(top(s * w, y), -.17f, v)};
                }, s > 0);
                a.patch(way.concrete ? 6 : 20, 1, mat, [&](float u, float v) {
                    float x = w * (2 * u - 1);
                    return Vec3{x, s * (1.3f + (way.concrete ? .03f * v : 0)), lerpf(top(x, 1.3f), -.17f, v)};
                }, s < 0);
                auto f = a.as(rail);
                Vec3 seat{0, s * .7545f, 0};
                f.box(seat + Z * .008f, way.concrete ? Vec3{.17f, .17f, .018f} : Vec3{.19f, .37f, .02f}, way.concrete ? rubber : iron, .003f);
                for (float e : sides)
                    for (float g : sides) {
                        Vec3 p = seat + Vec3{e * .055f, g * .088f, .02f};
                        if (way.concrete) {
                            // Coiled spring clip bearing on the rail foot.
                            if (e < 0) continue;
                            f.box(p + Vec3{-.055f, g * .035f, 0}, {.07f, .035f, .05f}, iron, .004f);
                            f.tube({p + Vec3{-.115f, g * .035f, .012f}, p + Vec3{.005f, g * .035f, .012f}, p + Vec3{.02f, g * .02f, .035f},
                                    p + Vec3{-.03f, -g * .03f, .018f}, p + Vec3{-.085f, -g * .022f, .02f}},
                                   .0085f, iron, 7, .03f);
                        } else {
                            f.box(p + Vec3{0, -g * .004f, .006f}, {.026f, .032f, .012f}, iron, .003f);
                            f.box(p + Vec3{0, g * .06f, .002f}, {.022f, .022f, .014f}, iron, .003f);
                        }
                    }
            }
            groups[k].prototype_index = asset.add_prototype(std::move(proto));
        }
        float pitch = way.concrete ? .6f : .5f;
        int count = int((way.half - .15f) / pitch);
        std::vector<float> stations;
        for (int i = -count; i <= count; i++) {
            Rng rng(root.child("sleeper", uint64_t(i + count)));
            float x = i * pitch + rng.range(-.012f, .012f), y = rng.range(-.02f, .02f), yaw = rng.range(-.008f, .008f);
            float tone = rng.range(.78f, 1.2f), warm = rng.range(-.05f, .05f);
            InstanceState state;
            state.tint_scale = Vec3{1 + warm, 1, 1 - warm} * tone;
            state.weathering = .3f * wear;
            groups[rng.range_int(0, kinds - 1)].add(at({x, y, tieTop}) * Mat4::rotation_z(yaw), state);
            stations.push_back(x);
        }
        for (auto& g : groups) asset.instances.push_back(std::move(g));

        auto b = group("Ballast bed", stone);
        float reach = way.half + .75f;
        b.patch(int(reach * 17), 96, gravel, [&](float u, float v) {
            Vec2 p{reach * (2 * u - 1), toe * (2 * v - 1)};
            return Vec3{p.x, p.y, bed(p, way.half, offset) - .006f};
        });
        if (snowfall > 0)
            group("Snow in the four-foot", stone).patch(int(reach * 10), 70, snow, [&](float u, float v) {
                Vec2 p{reach * (2 * u - 1), toe * (2 * v - 1)};
                return Vec3{p.x, p.y, bed(p, way.half, offset) - .05f + .19f * snowfall * (1 + .4f * gradient_noise(Vec3{p.x, p.y, 0} * 2 + offset))};
            });
        constexpr int cuts = 7;
        InstanceGroup stones[cuts];
        for (int k = 0; k < cuts; k++) {
            RockOptions o;
            o.subdivisions = 1;
            o.fracture_planes = 9;
            o.fracture_strength = .42f;
            o.ridge_strength = .05f;
            o.flatten_bottom = 0;
            o.material = granite;
            o.part = stone;
            Prototype proto;
            proto.name = "Ballast stone";
            // Unshared vertices keep the crusher's cleavage faces flat.
            auto rock = geom_ops::make_displaced_rock(root.child("cut", k), Vec3(1), o);
            Mesh split;
            split.default_material = granite;
            split.default_part = stone;
            for (uint32_t i : rock.indices) {
                split.indices.push_back(uint32_t(split.positions.size()));
                split.positions.push_back(rock.positions[i]);
            }
            proto.meshes.push_back(std::move(split));
            stones[k].prototype_index = asset.add_prototype(std::move(proto));
        }
        int total = int(params.get_float("ballast_density", 1) * 4 * reach * toe * 500);
        for (int i = 0; i < total; i++) {
            Rng rng(root.child("stone", uint64_t(i)));
            float x = rng.range(-reach, reach), y = rng.range(-toe - .25f, toe + .25f);
            float size = rng.range(.02f, .042f), flat = rng.range(.55f, .9f), wide = rng.range(.7f, 1.f);
            float yaw = rng.range(0, kTwoPi), roll = rng.range(-.6f, .6f), pitchAngle = rng.range(-.6f, .6f);
            float tone = rng.range(.48f, 1.22f), hue = rng.range(-.06f, .1f), lift = rng.range(-.35f, .55f);
            int kind = rng.range_int(0, cuts - 1);
            float railGap = std::abs(std::abs(y) - .7545f);
            if (railGap < .085f + size) continue;
            // Fewer stones past the toe, thinning into the cess.
            if (std::abs(y) > toe - .2f && rng.chance(smoothstep(toe - .2f, toe + .25f, std::abs(y)))) continue;
            if (std::abs(y) < 1.31f + size * .5f) {
                auto near = std::lower_bound(stations.begin(), stations.end(), x);
                float gap = 1e3f;
                if (near != stations.end()) gap = *near - x;
                if (near != stations.begin()) gap = std::min(gap, x - *(near - 1));
                if (gap < .125f + size * .4f && !rng.chance(.03f)) continue;
            }
            float z = std::max(bed({x, y}, way.half, offset), 0.f) + lift * size;
            // Rust and brake dust settle beside the rails, oil between them.
            float dust = bell((railGap - .1f) / .3f), oil = .35f * bell(y / .35f);
            InstanceState state;
            state.tint_scale = Vec3{1 + hue + .16f * dust, 1 + .02f * dust, 1 - hue - .16f * dust} * (tone * (1 - .22f * dust - oil));
            state.moisture = .5f * wet * wet;
            stones[kind].add(at({x, y, z}) * Mat4::rotation_z(yaw) * Mat4::rotation_x(roll) * Mat4::rotation_y(pitchAngle) *
                                 Mat4::scale({size, size * wide, size * flat}), state);
        }
        for (auto& g : stones) asset.instances.push_back(std::move(g));

        CurveSet weeds;
        weeds.name = "Cess grass";
        weeds.material = mat_id(env.season > .3f && env.season < .65f ? B::LiveGrass : B::DryGrass);
        weeds.part = stone;
        for (int i = 0; i < int(way.half * 46); i++) {
            Rng rng(root.child("weed", uint64_t(i)));
            float x = rng.range(-reach, reach), s = rng.chance(.5f) ? 1.f : -1.f, y = s * (toe - .1f + std::abs(rng.normal(0, .3f)));
            if (gradient_noise(Vec3{x * .7f, s * 3, 0} + offset) < -.1f) continue;
            int blades = rng.range_int(7, 16);
            float size = rng.range(.08f, .26f);
            for (int j = 0; j < blades; j++) {
                Vec2 d = rng.disk();
                float h = size * rng.range(.5f, 1.1f), tint = rng.range(-.8f, .8f), radius = rng.range(.001f, .0022f);
                Vec3 p{x + d.x * .05f, y + d.y * .05f, -.02f}, lean{d.x * h * .7f, d.y * h * .7f, 0};
                weeds.add_strand({p, p + lean * .3f + Z * (h * .65f), p + lean + Z * h}, {radius, radius * .8f, .0002f}, tint);
            }
        }
        if (!weeds.empty()) asset.curves.push_back(std::move(weeds));

        CutoutVolume pad;
        pad.half_extents = {reach, toe - .3f, 1};
        pad.target_z = -.03f;
        pad.blend_width = 2.4f;
        pad.surface_material = mat_id(B::GravelRoad);
        asset.cutouts.push_back(pad);
        asset.terrain_hint.ground_material = mat_id(B::SierraSoil);
        asset.terrain_hint.accent_material = mat_id(B::SierraSoil);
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

// An (x, z) outline extruded toward -Y.
Mat4 acrossY(Vec3 p) { return Mat4::from_basis(X, Z, -Y, p); }

struct Locomotive : RollingStock {
    static constexpr float deck = 1.62f, hood = .87f, crown = 4.3f, cabHalf = 1.47f, front = 10.55f;
    static constexpr float wheelR = .533f, pivot = 6.95f, axles[]{-1.88f, 0, 1.88f};

    PartId body = asset.register_part("Hood and cab sheet metal", "vehicle.body");
    PartId roof = asset.register_part("Roof, radiators and exhaust", "vehicle.roof");
    PartId trim = asset.register_part("Handrails, steps and fittings", "vehicle.trim");
    PartId window = asset.register_part("Cab glazing", "vehicle.glass");
    PartId cabin = asset.register_part("Cab interior", "vehicle.interior");
    PartId lamp = asset.register_part("Headlights and markers", "vehicle.lamp");
    PartId chassis = asset.register_part("Underframe, pilot and fuel tank", "vehicle.chassis");

    Vec3 livery() const {
        auto name = params.get_string("livery", "crimson");
        Vec3 c{.185f, .0085f, .009f};
        if (name == "blue") c = {.012f, .042f, .17f};
        if (name == "green") c = {.013f, .075f, .036f};
        if (name == "orange") c = {.52f, .1f, .009f};
        if (name == "yellow") c = {.56f, .3f, .018f};
        if (name == "black") c = {.014f, .014f, .015f};
        return clamp({params.get_float("paint_r", c.x), params.get_float("paint_g", c.y), params.get_float("paint_b", c.z)}, 0, .75f);
    }
    std::string number = params.get_string("road_number", "4407");
    Mat paint = enamel("livery", livery());
    Mat cream = enamel("cream_stripe", {.6f, .57f, .48f});
    Mat safety = enamel("safety_yellow", {.6f, .34f, .02f}, .4f);
    Mat roofing = grained("sooted_roof", {.055f, .053f, .05f}, .07f, .68f, 0, .05f, 120, .05f);
    Mat frame = grained("frame_enamel", {.022f, .021f, .02f}, .045f, .56f, 0, .12f, 160, .04f);
    Mat floorPlate = grained("tread_plate", {.075f, .07f, .063f}, .1f, .74f, .1f, 0, 130, .14f);
    Mat screen = finish("radiator_screen", {.021f, .021f, .022f}, .04f, .6f, .4f);
    Mat soot = finish("exhaust_soot", {.014f, .012f, .011f}, .02f, .95f);
    Mat glass = pane("cab_glass", .62f), lens = pane("sealed_beam", .95f);
    Mat bright = finish("reflector", {.78f, .79f, .8f}, .78f, .12f, .9f);
    Mat board = finish("number_board", {.58f, .59f, .55f}, .56f, .4f, 0, .3f);
    Mat red = finish("red_marker", {.36f, .008f, .01f}, .3f, .2f, 0, .8f);
    Mat cloth = finish("seat_fabric", {.05f, .045f, .042f}, .16f, .86f);
    Mat lining = finish("cab_lining", {.2f, .21f, .19f}, .24f, .7f);

    // Slatted intake in the chart plane (local X along, local Y up, Z out).
    void louvre(Assembly a, float w, float h, int slats, Mat blade, Mat rim) const {
        a.box({0, 0, -.02f}, {w, h, .01f}, black, 0);
        for (float s : sides) {
            a.box({s * (w * .5f + .012f), 0, 0}, {.028f, h + .05f, .05f}, rim, .005f);
            a.box({0, s * (h * .5f + .012f), 0}, {w, .028f, .05f}, rim, .005f);
        }
        for (int i = 0; i < slats; i++) {
            float z = h * ((i + .5f) / slats - .5f);
            a.patch(4, 1, blade, [&](float u, float v) { return Vec3{w * (u - .5f), z + h / slats * .74f * (v - .5f), .012f - .02f * v}; });
        }
        for (int i = 1; i < int(w / .5f); i++) a.box({w * (i / float(int(w / .5f)) - .5f), 0, .018f}, {.016f, h, .012f}, rim, .003f);
    }
    // Frame with local X along the hood, Y up and Z out on either flank.
    Mat4 flank(float x, float y, float z, float s) const { return Mat4::from_basis(X * -s, Z, Y * s, {x, s * y, z}); }

    void doors(Assembly a, float x0, float x1, int n, float half, float z0, float z1, bool vents) {
        float w = (x1 - x0) / n;
        for (int i = 0; i < n; i++) {
            float x = x0 + (i + .5f) * w;
            Vec3 size{w - .022f, .02f, z1 - z0};
            a.box({x, half + .008f, (z0 + z1) * .5f}, size, paint, .007f);
            float edge = i % 2 ? -1.f : 1.f;
            for (float z : {lerpf(z0, z1, .22f), lerpf(z0, z1, .78f)}) {
                a.as(trim).box({x + edge * (w * .5f - .09f), half + .026f, z}, {.035f, .018f, .1f}, hardware, .005f);
                a.as(trim).rod({x - edge * (w * .5f - .018f), half + .02f, z - .06f}, {x - edge * (w * .5f - .018f), half + .02f, z + .06f}, .011f, paint, 8);
            }
            if (vents)
                for (int k = 0; k < 9; k++)
                    a.patch(4, 3, paint, [&](float u, float v) {
                        float lip = v < .9f ? .024f * std::sin(v * 1.9f) : 0;
                        return Vec3{x - w * .28f + w * .56f * u, half + .018f + lip * std::min(1.f, 6 * std::min(u, 1 - u)), z0 + .16f + k * .052f - .036f * v};
                    });
        }
    }

    void crownRoof(Assembly a, float x0, float x1, float half, float z, float r, Mat mat) {
        a.sheet(int((x1 - x0) / .2f), 26, mat, [&](float u, float v) {
            float t = kPi * (v - .5f), c = std::copysign(std::pow(std::abs(std::sin(t)), .42f), -t), k = std::pow(std::max(0.f, std::cos(t)), .42f);
            return Vec3{lerpf(x0, x1, u), half * c, z - r + r * k + .03f * (1 - c * c)};
        });
        if (snowfall > 0)
            group("Snow on the hood", roof).sheet(int((x1 - x0) / .12f), 14, snow, [&](float u, float v) {
                float y = half * .9f * (1 - 2 * v), edge = std::min({u, 1 - u, v, 1 - v});
                float bank = .16f * snowfall * smoothstep(0, .12f, edge) * (1 + .4f * gradient_noise(Vec3{u * (x1 - x0) * 1.6f, y * 2, 7}));
                return Vec3{lerpf(x0, x1, u), y, z - .03f + bank};
            });
    }

    // Shrouded roof fan: annular ring, pitched blades and a wire guard.
    void fan(Assembly a, Vec3 p, float R) {
        a.lathe(at(p), {{0, R + .05f}, {.1f, R + .05f}, {.115f, R + .035f}, {.115f, R + .012f}, {.09f, R}, {-.05f, R}}, roofing, 48);
        a.lathe(at(p), {{-.05f, R}, {-.05f, .01f}}, black, 32);
        a.lathe(at(p), {{-.03f, .16f}, {.05f, .16f}, {.075f, .12f}, {.08f, .005f}}, screen, 24);
        for (int i = 0; i < 9; i++)
            a.local(at(p) * Mat4::rotation_z(i * kTwoPi / 9 + .2f)).patch(8, 3, frame, [&](float u, float v) {
                float r = lerpf(.15f, R - .02f, u), t = (v - .5f) * lerpf(.6f, .4f, u);
                return Vec3{r * std::cos(t), r * std::sin(t), .01f + .3f * r * t * lerpf(.8f, .38f, u)};
            });
        for (int i = 0; i < 6; i++) {
            std::vector<Vec3> ring;
            float r = R * (i + 1) / 6.2f;
            for (int j = 0; j <= 40; j++) ring.push_back(p + Vec3{r * std::cos(j * kTwoPi / 40), r * std::sin(j * kTwoPi / 40), .118f});
            a.tube(ring, .005f, hardware, 5);
        }
        for (int i = 0; i < 8; i++) {
            float t = (i + .5f) * kTwoPi / 8;
            Vec3 d{std::cos(t), std::sin(t), 0};
            a.rod(p + d * .12f + Z * .122f, p + d * (R + .02f) + Z * .122f, .007f, hardware, 6);
        }
    }

    void engineHood() {
        auto a = group("Engine hood", body);
        auto r = a.as(roof);
        struct Bay { float x0, x1, half, top; } bays[]{{3.7f, 5.98f, .98f, crown}, {-5.1f, 3.7f, hood, crown}, {-9.98f, -5.1f, .93f, 3.62f}};
        for (auto& b : bays) {
            float eave = b.top > 4 ? b.top - .26f : b.top;
            for (float s : sides) {
                auto f = a.side(s);
                f.sheet(int((b.x1 - b.x0) / .15f), 20, paint, [&](float u, float v) { return Vec3{lerpf(b.x0, b.x1, u), b.half, lerpf(deck, eave, v)}; });
            }
            if (b.top > 4) crownRoof(r, b.x0, b.x1, b.half, b.top, .26f, roofing);
        }
        for (auto [x, half, away] : {std::array{3.7f, .98f, -1.f}, {5.98f, .98f, 1.f}, {-5.1f, hood, -1.f}})
            a.box({x - away * .01f, 0, (deck + crown) * .5f - .03f}, {.02f, 2 * half - .02f, crown - deck - .1f}, paint, .004f);
        for (float s : sides) {
            auto f = a.side(s);
            // Engine access doors in lower and upper tiers with a rain gutter above.
            doors(f, -5.0f, 3.62f, 12, hood, deck + .1f, 3.05f, false);
            doors(f, -5.0f, 3.62f, 12, hood, 3.09f, 3.93f, s > 0);
            doors(f, 3.8f, 5.9f, 3, .98f, deck + .1f, 3.0f, s < 0);
            f.box({-.7f, hood + .025f, 3.985f}, {8.7f, .05f, .022f}, paint, .005f);
            louvre(a.local(flank(4.85f, .985f, 3.52f, s)), 1.86f, .84f, 17, screen, paint);
            doors(f, -9.9f, -7.35f, 4, .93f, deck + .1f, 3.36f, false);
            louvre(a.local(flank(-6.25f, .935f, 2.6f, s)), 1.92f, 1.55f, 26, screen, paint);
            // Livery band follows the door line.
            f.sheet(90, 1, cream, [&](float u, float v) { return Vec3{lerpf(-5.02f, 3.66f, u), hood + .0205f, 1.86f + .13f * v}; });
            f.sheet(24, 1, cream, [&](float u, float v) { return Vec3{lerpf(3.79f, 5.92f, u), .98f + .0205f, 1.86f + .13f * v}; });
            a.letter("BIG SKY", .74f, cream, [&](Vec2 p) { return Vec3{-.7f + s * (2.1f - p.x), s * (hood + .021f), 2.12f + p.y}; }, .16f);
            a.letter(number, .22f, cream, [&](Vec2 p) { return Vec3{-8.65f + s * (.38f - p.x), s * .951f, 2.55f + p.y}; }, .16f);
        }
        exhaust(r);
        radiator(r);
        trailingEnd(a);
    }
    void exhaust(Assembly r) {
        // Silencer hatch with a rectangular outlet and heat-scorched surround.
        r.box({-2.2f, 0, crown + .04f}, {2.3f, 1.05f, .1f}, roofing, .02f);
        r.box({-2.2f, 0, crown + .17f}, {1.35f, .62f, .2f}, soot, .03f);
        for (float s : sides) {
            r.box({-2.2f, s * .24f, crown + .32f}, {1.1f, .025f, .14f}, soot, .004f);
            r.box({-2.2f + s * .54f, 0, crown + .32f}, {.025f, .5f, .14f}, soot, .004f);
        }
        r.box({-2.2f, 0, crown + .28f}, {1.06f, .46f, .01f}, black, 0);
        for (float x : {1.9f, .55f}) {
            fan(r, {x, 0, crown + .03f}, .5f);
        }
        for (float x : {3.25f, -.5f, -4.f, 4.3f, 5.4f}) {
            r.box({x, 0, crown + .035f}, {.72f, .95f, .03f}, roofing, .008f);
            for (float s : sides)
                r.tube({{x - .1f, s * .36f, crown + .04f}, {x - .1f, s * .36f, crown + .1f}, {x + .1f, s * .36f, crown + .1f}, {x + .1f, s * .36f, crown + .04f}}, .009f, hardware, 6, .02f);
        }
        for (float s : sides)
            for (float x = -4.6f; x < 5.8f; x += 1.3f)
                r.tube({{x, s * .7f, crown - .03f}, {x, s * .7f, crown + .05f}, {x + .12f, s * .7f, crown + .05f}, {x + .12f, s * .7f, crown - .03f}}, .011f, hardware, 6, .02f);
    }
    void radiator(Assembly r) {
        // Radiator cab flares beyond the hood to give the cores roof area.
        const Vec2 wing[]{{.93f, 3.52f}, {1.5f, 3.98f}, {1.52f, 4.02f}, {1.52f, 4.4f}, {1.47f, 4.47f}, {1.36f, 4.52f}};
        auto rake = [](float z, float x) { return x > -7.5f ? x - .3f * (4.5f - z) : x + .12f * (4.5f - z); };
        constexpr float x0 = -10.04f, x1 = -5.05f;
        for (float s : sides) {
            auto f = r.as(body).side(s);
            for (size_t i = 0; i + 1 < std::size(wing); i++) {
                Vec2 a = wing[i], b = wing[i + 1];
                f.facet({rake(a.y, x1), a.x, a.y}, {rake(a.y, x0), a.x, a.y}, {rake(b.y, x0), b.x, b.y}, {rake(b.y, x1), b.x, b.y}, paint);
            }
            for (float x : {x0, x1}) {
                std::vector<Vec3> p;
                for (Vec2 q : wing) p.push_back({rake(q.y, x), q.x, q.y});
                f.patch(int(p.size()) - 1, 1, paint, [&](float u, float v) {
                    Vec3 q = p[size_t(std::lround(u * float(p.size() - 1)))];
                    return Vec3{q.x, q.y * (1 - v), q.z};
                }, x == x0);
            }
            // Intake screens under and along the flare.
            for (int i = 0; i < 4; i++) {
                float x = -6.35f - i * .98f;
                Vec3 up = normalize(Vec3{0, .57f, .46f}), out = normalize(cross(up, -X));
                louvre(f.as(roof).local(Mat4::from_basis(-X, up, out, Vec3{x, 1.215f, 3.75f} + out * .02f)), .88f, .54f, 11, screen, paint);
            }
            f.sheet(40, 1, cream, [&](float u, float v) { return Vec3{lerpf(-9.9f, -5.25f, u), 1.523f, 4.15f + .11f * v}; });
        }
        r.facet({x0, 1.36f, 4.52f}, {x0, -1.36f, 4.52f}, {x1, -1.36f, 4.52f}, {x1, 1.36f, 4.52f}, roofing);
        for (float x : {-6.05f, -7.5f, -8.95f}) {
            fan(r, {x, 0, 4.53f}, .64f);
            for (float s : sides) {
                // Core screens flank every fan.
                r.box({x, s * 1.05f, 4.535f}, {1.3f, .5f, .02f}, black, .003f);
                for (int i = 0; i <= 12; i++) r.box({x + (i / 12.f - .5f) * 1.28f, s * 1.05f, 4.55f}, {.012f, .5f, .014f}, screen, .002f);
                for (int i = 0; i <= 4; i++) r.box({x, s * (.82f + i * .115f), 4.556f}, {1.3f, .014f, .012f}, screen, .002f);
            }
        }
        for (float x : {-5.28f, -6.78f, -8.22f, -9.72f}) r.box({x, 0, 4.54f}, {.05f, 2.66f, .035f}, roofing, .006f);
        if (snowfall > 0)
            group("Snow on the radiator deck", roof).sheet(40, 24, snow, [&](float u, float v) {
                float edge = std::min({u, 1 - u, v, 1 - v}), y = 1.36f * (1 - 2 * v), x = lerpf(x0, x1, u);
                return Vec3{x, y, 4.5f + .15f * snowfall * smoothstep(0, .1f, edge) * (1 + .4f * gradient_noise(Vec3{x * 2, y * 2, 3}))};
            });
    }
    void headlight(Assembly a, Vec3 p, float out, float r) {
        Mat4 xf = Mat4::from_basis({0, out, 0}, Z, {out, 0, 0}, p);
        a.lathe(xf, {{-.05f, r + .025f}, {.03f, r + .025f}, {.035f, r + .012f}, {.02f, r}}, hardware, 28);
        a.lathe(xf, {{.0f, r}, {-.03f, r * .8f}, {-.055f, r * .4f}, {-.06f, .005f}}, bright, 28);
        a.lathe(xf, {{.02f, r}, {.032f, r * .6f}, {.036f, .004f}}, lens, 24);
    }
    void trailingEnd(Assembly a) {
        for (float s : sides)
            a.facet({-9.98f, s > 0 ? .93f : 0, deck}, {-9.98f, s > 0 ? 0 : -.93f, deck}, {-9.98f, s > 0 ? 0 : -.93f, 3.62f}, {-9.98f, s > 0 ? .93f : 0, 3.62f}, paint);
        a.box({-10.03f, 0, 2.7f}, {.1f, .72f, 1.9f}, paint, .02f);
        a.as(trim).tube({{-10.08f, .3f, 2.4f}, {-10.15f, .3f, 2.4f}, {-10.15f, .3f, 3.1f}, {-10.08f, .3f, 3.1f}}, .013f, safety, 8, .03f);
        a.box({-10.06f, 0, 4.12f}, {.16f, .8f, .3f}, frame, .03f);
        for (float s : sides) {
            headlight(a.as(lamp), {-10.15f, s * .13f, 4.12f}, -1, .085f);
            a.as(lamp).box({-10.05f, s * .72f, 3.84f}, {.06f, .52f, .17f}, board, .01f);
            a.letter(number, .115f, black, [&](Vec2 p) { return Vec3{-10.081f, s * .72f + .2f - p.x, 3.785f + p.y}; }, .17f);
            a.as(lamp).lathe(Mat4::from_basis({0, -1, 0}, Z, {-1, 0, 0}, {-10.02f, s * .8f, 3.5f}), {{0, .05f}, {.03f, .045f}, {.045f, .02f}, {.047f, .002f}}, red, 18);
        }
        // Livery wedge keeps the trailing end visible.
        for (int i = 0; i < 4; i++)
            for (float s : sides) {
                float z = 1.75f + i * .42f;
                a.patch(4, 1, cream, [&](float u, float v) { return Vec3{-9.984f - (.098f + .001f) * (std::abs(.9f * u) < .359f), s * .9f * u, z + .3f * u + .17f * v}; }, s > 0);
            }
    }

    // Front wall chart: `a` runs toward -y. Panes sit back from the centre post.
    static Vec3 screenWall(float a, float z) { return {8.66f - .24f * (z - 2.95f) - .17f * std::abs(a) / cabHalf, -a, z}; }
    void cab() {
        auto a = group("North American safety cab", body);
        Mat seal = rubber;
        constexpr float back = 5.98f, eave = 4.18f;
        for (float s : sides) {
            auto f = a.side(s);
            auto wall = [](float x, float z) { return Vec3{x, cabHalf, z}; };
            auto lead = [](float z) { return screenWall(cabHalf, std::max(z, 2.95f)).x; };
            f.bay(wall, 6.06f, 7.02f, 2.75f, eave, {6.55f, 3.42f, .68f, .8f, .07f}, .035f, paint, seal, glass, window);
            f.bay(wall, 7.02f, 8.1f, 2.75f, eave, {7.54f, 3.42f, .92f, .8f, .07f}, .035f, paint, seal, glass, window);
            f.sheet(1, 14, paint, [&](float u, float v) { return wall(lerpf(back, 6.06f, u), lerpf(deck - .04f, eave, v)); });
            f.sheet(13, 8, paint, [&](float u, float v) { return wall(lerpf(6.06f, 8.1f, u), lerpf(deck - .04f, 2.75f, v)); });
            f.sheet(4, 16, paint, [&](float u, float v) {
                float z = lerpf(deck - .04f, eave, v);
                return wall(lerpf(8.1f, lead(z), u), z);
            });
            // Drip rail, sliding sash divider, arm rest and mirror.
            f.box({7.2f, cabHalf + .014f, 3.9f}, {1.95f, .035f, .025f}, paint, .005f);
            f.as(trim).box({7.54f, cabHalf - .015f, 3.42f}, {.03f, .03f, .8f}, hardware, .004f);
            f.as(trim).box({7.54f, cabHalf + .04f, 2.99f}, {.86f, .09f, .05f}, rubber, .015f);
            f.as(trim).tube({{8.12f, cabHalf, 3.2f}, {8.12f, cabHalf + .13f, 3.2f}, {8.12f, cabHalf + .13f, 3.65f}, {8.12f, cabHalf, 3.65f}}, .009f, frame, 6, .03f);
            f.as(trim).box({8.1f, cabHalf + .13f, 3.42f}, {.02f, .1f, .34f}, frame, .008f);
            f.sheet(20, 1, cream, [&](float u, float v) { return Vec3{lerpf(back + .01f, 8.47f, u), cabHalf + .002f, 1.86f + .13f * v}; });
            a.letter(number, .36f, cream, [&](Vec2 p) { return Vec3{7.15f + s * (.62f - p.x), s * (cabHalf + .003f), 2.22f + p.y}; }, .17f);
            // Three-plane roof folds.
            f.facet({8.33f, cabHalf, eave}, {back, cabHalf, eave}, {back, 1.12f, 4.46f}, {8.3f, 1.12f, 4.46f}, paint);
            f.as(trim).tube({{8.37f, cabHalf + .002f, eave}, {back, cabHalf + .002f, eave}}, .016f, paint, 8);
            f.as(trim).tube({{8.3f, 1.12f, 4.458f}, {back, 1.12f, 4.458f}}, .014f, paint, 8);
            Opening pane{s * .72f, 3.6f, 1.16f, .82f, .06f};
            float lo = s > 0 ? 0.f : -cabHalf, hi = s > 0 ? cabHalf : 0.f;
            a.bay(screenWall, lo, hi, 2.95f, 4.18f, pane, .05f, paint, seal, glass, window);
            // Wiper arm and blade parked across each pane.
            Vec3 lower = screenWall(s * .3f, 3.16f) + X * .03f, upper = screenWall(s * .78f, 3.72f) + X * .02f;
            a.as(trim).tube({lower - X * .04f, lower, upper}, .007f, frame, 6, .02f);
            a.as(trim).tube({screenWall(s * .6f, 3.52f) + X * .012f, screenWall(s * .94f, 3.9f) + X * .012f}, .008f, rubber, 5);
        }
        a.patch(8, 10, paint, [&](float u, float v) { return Vec3{back, lerpf(-cabHalf, cabHalf, u), lerpf(deck, 4.18f, v)}; }, true);
        a.prism(alongX({back, 0, 0}), {{-cabHalf, 4.17f}, {cabHalf, 4.17f}, {1.12f, 4.46f}, {-1.12f, 4.46f}}, .015f, paint);
        a.facet({back, -1.12f, 4.46f}, {8.3f, -1.12f, 4.46f}, {8.3f, 1.12f, 4.46f}, {back, 1.12f, 4.46f}, paint);
        a.patch(24, 5, paint, [&](float u, float v) {
            float y = lerpf(-cabHalf, cabHalf, u);
            Vec3 p = screenWall(-y, 4.18f), q{8.3f, y, std::min(4.46f, 4.18f + (cabHalf - std::abs(y)) * .8f)};
            return lerp(p, q, v);
        });
        // Number boards and twin headlights share the brow above the windshields.
        a.box({8.33f, 0, 4.33f}, {.34f, .62f, .25f}, paint, .03f);
        for (float s : sides) {
            headlight(a.as(lamp), {8.515f, s * .13f, 4.33f}, 1, .085f);
            a.box({8.31f, s * .66f, 4.32f}, {.28f, .62f, .2f}, frame, .02f);
            a.as(lamp).box({8.45f, s * .66f, 4.32f}, {.02f, .56f, .155f}, board, .005f);
            a.letter(number, .105f, black, [&](Vec2 p) { return Vec3{8.462f, s * .66f - .18f + p.x, 4.268f + p.y}; }, .17f);
        }
        nose(a);
        cabRoof(group("Cab roof equipment", roof));
        interior(group("Operating cab", cabin));
        if (snowfall > 0)
            group("Snow on the cab", roof).sheet(16, 16, snow, [&](float u, float v) {
                float edge = std::min({u, 1 - u, v, 1 - v});
                return Vec3{lerpf(back, 8.3f, u), 1.12f * (1 - 2 * v), 4.45f + .16f * snowfall * smoothstep(0, .13f, edge)};
            });
    }
    void nose(Assembly a) {
        constexpr float foot = deck - .02f;
        for (float s : sides) {
            auto f = a.side(s);
            Vec3 b0{8.45f, 1.42f, foot}, b1{9.35f, 1.36f, foot}, b2{9.98f, .84f, foot}, b3{10.02f, 0, foot};
            Vec3 t0{8.45f, 1.42f, 3.02f}, t1{9.02f, 1.3f, 2.93f}, t2{9.56f, .78f, 2.86f}, t3{9.6f, 0, 2.86f};
            f.facet(b1, b0, t0, t1, paint);
            f.facet(b2, b1, t1, t2, paint);
            f.facet(b3, b2, t2, t3, paint);
            f.facet(t3, t2, t1, {8.62f, 1.3f, 3.0f}, paint);
            f.facet(t3, {8.62f, 1.3f, 3.0f}, {8.68f, .6f, 3.03f}, {8.7f, 0, 3.03f}, paint);
            f.facet(t1, t0, {8.45f, 1.42f, 3.02f}, {8.62f, 1.3f, 3.0f}, paint);
            f.tube({b1, t1, t0}, .022f, paint, 8, .05f);
            f.tube({b2, t2, t1}, .022f, paint, 8, .05f);
            f.tube({t2, t3}, .022f, paint, 8);
            // Speed-stripe wraps from the flank round the chamfer into a chevron.
            auto band = [&](Vec3 p, Vec3 q, Vec3 pt, Vec3 qt, float z0, float z1, float w) {
                Vec3 n = normalize(cross(q - p, pt - p));
                f.patch(12, 1, cream, [&](float u, float v) {
                    float z = lerpf(z0, z1, u) + w * v, t = (z - foot) / (lerpf(pt.z, qt.z, u) - foot);
                    return lerp(lerp(p, q, u), lerp(pt, qt, u), t) + n * .003f;
                });
            };
            band(b3, b2, t3, t2, 2.12f, 1.95f, .13f);
            band(b2, b1, t2, t1, 1.95f, 1.86f, .13f);
            band(b1, b0, t1, t0, 1.86f, 1.86f, .13f);
        }
        // Offset nose door with hinges, latch and grab iron.
        float lean = std::atan2(.42f, 1.26f);
        auto d = a.local(at({9.83f, .36f, 2.24f}) * Mat4::rotation_y(-lean));
        d.box({.016f, 0, 0}, {.03f, .6f, 1.02f}, paint, .012f);
        d.box({.036f, 0, .26f}, {.012f, .3f, .24f}, paint, .008f);
        for (float z : {-.36f, .36f}) d.as(trim).rod({.035f, -.3f, z - .06f}, {.035f, -.3f, z + .06f}, .014f, hardware, 8);
        d.as(trim).tube({{.03f, .22f, -.12f}, {.085f, .22f, -.12f}, {.085f, .22f, .12f}, {.03f, .22f, .12f}}, .011f, hardware, 8, .02f);
        auto n = a.local(at({9.83f, -.45f, 2.24f}) * Mat4::rotation_y(-lean));
        n.as(trim).tube({{0, .02f, -.42f}, {.08f, .02f, -.42f}, {.08f, .02f, .5f}, {0, .02f, .5f}}, .014f, safety, 8, .03f);
    }
    void cabRoof(Assembly a) {
        a.box({7.0f, 0, 4.57f}, {1.25f, 1.1f, .22f}, paint, .05f);
        louvre(a.local(Mat4::from_basis(X, Y, Z, {7.0f, 0, 4.69f})), .8f, .7f, 9, screen, frame);
        // Five-chime horn on the right, antenna farm on the left.
        a.box({8.0f, .72f, 4.5f}, {.12f, .42f, .07f}, frame, .015f);
        const Vec3 bells[]{{.42f, .86f, .05f}, {.36f, .72f, .02f}, {.3f, .58f, .05f}, {-.26f, .8f, .06f}, {-.22f, .64f, .06f}};
        for (Vec3 b : bells) {
            float len = std::abs(b.x), dir = std::copysign(1.f, b.x);
            a.lathe(Mat4::from_basis({0, dir, 0}, Z, {dir, 0, 0}, {7.98f, b.y, 4.56f + b.z}),
                    {{0, .02f}, {len * .5f, .028f}, {len * .8f, .045f}, {len * .95f, .07f}, {len, .085f}, {len - .005f, .075f}, {len * .8f, .035f}, {len * .5f, .01f}}, hardware, 20);
        }
        for (float x : {6.35f, 7.75f}) {
            a.lathe(at({x, -.78f, 4.46f}), {{0, .1f}, {.05f, .095f}, {.09f, .06f}, {.1f, .004f}}, cream, 20);
            a.rod({x + .14f, -.5f, 4.46f}, {x + .14f, -.5f, 4.74f}, .01f, frame, 6);
        }
        a.lathe(at({6.4f, .75f, 4.46f}), {{0, .07f}, {.04f, .07f}, {.05f, .055f}, {.14f, .05f}, {.165f, .03f}, {.17f, .003f}}, safety, 18);
    }
    void interior(Assembly a) {
        a.box({7.2f, 0, 1.75f}, {2.35f, 2.8f, .05f}, rubber);
        a.box({6.08f, 0, 3.0f}, {.04f, 2.84f, 2.3f}, lining);
        a.box({8.25f, 0, 2.45f}, {.25f, 2.6f, 1.05f}, lining, .04f);
        a.box({7.2f, 0, 4.4f}, {2.1f, 2.1f, .03f}, lining);
        a.box({7.75f, .75f, 2.6f}, {.5f, .7f, .95f}, frame, .05f);
        for (float s : sides) {
            a.box({6.95f, s * .85f, 2.62f}, {.5f, .48f, .13f}, cloth, .04f);
            a.local(at({6.72f, s * .85f, 3.0f}) * Mat4::rotation_y(-.12f)).box({}, {.13f, .48f, .72f}, cloth, .05f);
            a.box({6.7f, s * .85f, 3.46f}, {.1f, .28f, .2f}, cloth, .04f);
            a.rod({6.95f, s * .85f, 1.75f}, {6.95f, s * .85f, 2.56f}, .05f, frame);
        }
    }

    void walkways() {
        auto a = group("Underframe and walkways", chassis);
        a.box({0, 0, deck - .03f}, {21.1f, 2.98f, .05f}, floorPlate, .008f);
        a.box({0, 0, 1.4f}, {20.6f, 1.5f, .38f}, frame, .03f);
        for (float s : sides) {
            // Side sill deepens over the fuel tank.
            a.beam(80, .02f, frame, [&](float t) {
                float x = lerpf(-10.5f, 10.5f, t), sag = smoothstep(5.2f, 3.6f, std::abs(x));
                return Assembly::Station{x, s * 1.48f, .055f, 1.36f - .16f * sag, deck - .004f};
            });
            // Conspicuity marks along the sill.
            for (int i = 0; i < 22; i++) a.as(trim).box({-9.45f + i * .9f, s * 1.509f, 1.53f}, {.42f, .003f, .05f}, safety, 0);
            handrail(a.as(trim), s);
            for (float e : sides) corner(a.local(Mat4::scale({e, s, 1})));
        }
        for (float e : sides) pilot(a.local(Mat4::scale({e, 1, 1})), e > 0);
        if (snowfall > 0)
            for (float s : sides)
                group("Snow on the walkway", chassis).sheet(120, 5, snow, [&](float u, float v) {
                    float edge = std::min(v, 1 - v), x = lerpf(-9.9f, 5.8f, u);
                    return Vec3{x, s > 0 ? lerpf(1.48f, .9f, v) : lerpf(-.9f, -1.48f, v), deck - .01f + .12f * snowfall * (smoothstep(0, .3f, edge) + .3f * gradient_noise({x * 2, s, 0}))};
                });
    }
    void handrail(Assembly a, float s) {
        float y = s * 1.535f, top = 2.68f;
        std::vector<Vec3> rail{{5.6f, s * 1.47f, top + .1f}, {5.35f, y, top}};
        for (int i = 0; i <= 10; i++) {
            float x = 5.35f - i * 1.5f;
            a.rod({x, y, deck - .16f}, {x, y, top}, .0165f, safety, 10);
            a.box({x, y - s * .01f, deck - .1f}, {.07f, .035f, .13f}, frame, .008f);
            a.lathe(at({x, y, top - .035f}), {{0, .017f}, {.012f, .03f}, {.035f, .034f}, {.058f, .03f}, {.07f, .017f}}, safety, 12);
            rail.push_back({x, y, top});
        }
        rail.push_back({-10.2f, y, top});
        a.tube(rail, .0165f, safety, 10, .12f);
    }
    // Stepwell and grab irons at one corner, authored for +X +Y.
    void corner(Assembly a) {
        for (float x : {9.98f, 10.52f})
            a.prism(acrossY({0, 1.49f, 0}), {{x, .42f}, {x + .02f, .42f}, {x + .02f, 1.6f}, {x, 1.6f}}, .42f, frame);
        for (float z : {.46f, .74f, 1.02f, 1.3f}) {
            a.box({10.26f, 1.31f, z}, {.54f, .36f, .025f}, floorPlate, .005f);
            a.as(trim).box({10.26f, 1.493f, z}, {.54f, .02f, .035f}, safety, .004f);
        }
        a.box({10.26f, 1.1f, 1.0f}, {.54f, .02f, 1.2f}, black, 0);
        for (float x : {9.94f, 10.56f})
            a.as(trim).tube({{x, 1.5f, .72f}, {x, 1.56f, .72f}, {x, 1.56f, 2.68f}, {x, 1.44f, 2.76f}}, .0165f, safety, 10, .05f);
    }
    void pilot(Assembly a, bool lead) {
        auto t = a.as(trim);
        a.box({front, 0, 1.24f}, {.05f, 2.96f, .74f}, frame, .015f);
        for (int i = 0; i < 4; i++) a.box({front + .1f, 0, 1.38f + i * .07f}, {.2f, 1.9f, .028f}, frame, .006f);
        // End platform rails with a centre gap closed by chain.
        for (float s : sides) {
            for (float y : {1.44f, .92f, .42f}) t.rod({front - .03f, s * y, deck - .2f}, {front - .03f, s * y, 2.68f}, .0165f, safety, 10);
            t.tube({{front - .03f, s * 1.46f, 2.68f}, {front - .03f, s * .42f, 2.68f}}, .0165f, safety, 10);
            t.tube({{front - .03f, s * 1.44f, 2.15f}, {front - .03f, s * .42f, 2.15f}}, .014f, safety, 8);
            // Multiple-unit and brake hoses.
            for (int i = 0; i < 4; i++) {
                float y = s * (.5f + i * .11f);
                t.tube({{front + .02f, y, 1.12f}, {front + .13f, y, 1.1f}, {front + .19f, y + s * .02f, .82f}, {front + .13f, y + s * .05f, .62f}}, .019f, rubber, 8, .1f);
                t.rod({front + .13f, y + s * .05f, .64f}, {front + .125f, y + s * .053f, .56f}, .024f, hardware, 8);
            }
            t.tube({{front + .02f, s * 1.0f, 1.5f}, {front + .34f, s * .98f, 1.44f}, {front + .34f, s * .4f, 1.3f}}, .012f, hardware, 6, .1f);
            if (lead) {
                a.box({front - .14f, s * 1.1f, deck + .15f}, {.18f, .24f, .24f}, frame, .03f);
                headlight(a.as(lamp), {front - .03f, s * 1.1f, deck + .16f}, 1, .078f);
            }
        }
        std::vector<Vec3> chain;
        for (int i = 0; i <= 16; i++) chain.push_back({front - .03f, .84f * (i / 16.f - .5f), 2.6f - .34f * (1 - std::pow(i / 8.f - 1, 2.f))});
        t.tube(chain, .009f, hardware, 6);
        // Curved V plough.
        for (float s : sides) {
            auto blade = [&](float u, float v, float back) {
                float y = 1.46f * u, sweep = .52f - .34f * u;
                float bow = .13f * std::pow(1 - v, 2.f) + .05f * v * v;
                return Vec3{front + sweep * (.72f + .28f * (1 - v)) + bow - .06f - back, s * y, lerpf(.09f + .03f * u, .93f - .1f * (1 - u), v)};
            };
            a.patch(14, 10, frame, [&](float u, float v) { return blade(u, v, 0); }, s < 0);
            a.patch(14, 10, frame, [&](float u, float v) { return blade(u, v, .025f); }, s > 0);
            a.patch(14, 1, hardware, [&](float u, float v) { return blade(u, 0, .025f * v); });
            std::vector<Vec3> lip;
            for (int i = 0; i <= 14; i++) lip.push_back(blade(i / 14.f, 1, .012f));
            a.tube(lip, .018f, frame, 7);
            for (float y : {.45f, 1.1f}) a.rod({front, s * y, .75f}, {front + .24f, s * y, .55f}, .03f, frame, 8);
        }
        coupler(a);
    }
    void coupler(Assembly a) {
        a.box({front + .08f, 0, .9f}, {.12f, .62f, .5f}, frame, .03f);
        a.box({front + .3f, 0, .9f}, {.55f, .15f, .17f}, casting, .025f);
        a.prism(at({front + .5f, 0, .75f}), {{0, -.1f}, {.13f, -.2f}, {.3f, -.17f}, {.33f, -.09f}, {.17f, -.05f}, {.13f, .04f}, {.17f, .12f}, {.28f, .15f}, {.29f, .2f}, {.13f, .21f}, {0, .1f}}, .3f, casting);
        a.rod({front + .74f, -.12f, .72f}, {front + .74f, -.12f, 1.08f}, .062f, casting, 16);
        a.prism(at({front + .7f, 0, .78f}), {{0, -.14f}, {.12f, -.13f}, {.13f, -.05f}, {.08f, .01f}, {.03f, .0f}, {.02f, -.06f}}, .24f, casting);
        a.as(trim).tube({{front + .05f, 1.2f, 1.0f}, {front + .2f, .9f, .98f}, {front + .24f, .3f, 1.0f}, {front + .46f, .12f, 1.05f}}, .013f, hardware, 7, .08f);
    }
    void tank() {
        auto a = group("Fuel tank and reservoirs", chassis);
        a.prism(alongX({-2.95f, 0, 0}), {{-.98f, .26f}, {.98f, .26f}, {1.4f, .62f}, {1.44f, .7f}, {1.44f, 1.02f}, {1.38f, 1.08f}, {-1.38f, 1.08f}, {-1.44f, 1.02f}, {-1.44f, .7f}, {-1.4f, .62f}}, 6.2f, frame, 34);
        for (float x : {-2.95f, -1.4f, .15f, 1.7f, 3.25f})
            a.prism(alongX({x - .015f, 0, 0}), {{-.99f, .245f}, {.99f, .245f}, {1.415f, .61f}, {1.455f, .7f}, {1.455f, 1.03f}, {-1.455f, 1.03f}, {-1.455f, .7f}, {-1.415f, .61f}}, .03f, frame);
        for (float s : sides) {
            a.rod({-2.6f, s * 1.24f, 1.21f}, {.1f, s * 1.24f, 1.21f}, .125f, frame, 20);
            a.rod({.5f, s * 1.24f, 1.21f}, {3.0f, s * 1.24f, 1.21f}, .125f, frame, 20);
            for (float x : {-2.2f, -.4f, .9f, 2.6f}) a.box({x, s * 1.24f, 1.21f}, {.04f, .27f, .27f}, hardware, .01f);
            a.lathe(flank(2.45f, 1.44f, .88f, s), {{0, .1f}, {.05f, .1f}, {.06f, .08f}, {.09f, .07f}, {.1f, .05f}, {.1f, .003f}}, red, 20);
            a.as(trim).box({1.98f, s * 1.45f, .86f}, {.07f, .02f, .3f}, hardware, .006f);
            // Battery and brake-valve cabinets fill the gap to the trucks.
            a.box({3.72f, s * 1.13f, 1.04f}, {.66f, .6f, .52f}, frame, .02f);
            a.box({-3.5f, s * 1.13f, 1.02f}, {.8f, .6f, .56f}, frame, .02f);
            a.tube({{-4.2f, s * 1.38f, 1.3f}, {-3.0f, s * 1.38f, 1.32f}, {3.4f, s * 1.38f, 1.32f}, {4.3f, s * 1.3f, 1.26f}}, .021f, hardware, 7, .1f);
        }
    }

    // Three-axle cast truck with pedestal-guided boxes on paired coils.
    uint32_t bogie() {
        Prototype proto;
        proto.name = "Three-axle cast-steel truck";
        Assembly a{proto.meshes.emplace_back(), truck};
        for (float s : sides) {
            float y = s * 1.06f;
            a.beam(96, .03f, casting, [&](float t) {
                float x = lerpf(-2.62f, 2.62f, t), lo = .57f, hi = 1.0f - .16f * smoothstep(2.05f, 2.6f, std::abs(x));
                for (float ax : axles) {
                    float d = std::abs(x - ax);
                    lo = std::max(lo, lerpf(.8f, .57f, smoothstep(.34f, .5f, d)));
                    hi += .055f * bell((d - .02f) / .24f);
                }
                lo = std::max(lo, lerpf(.57f, .74f, smoothstep(2.3f, 2.6f, std::abs(x))));
                return Assembly::Station{x, y, .17f, lo, hi};
            });
            // Lightening pockets and rib castings on the outer web.
            for (float x : {-.94f, .94f}) {
                a.box({x, y + s * .088f, .79f}, {.5f, .012f, .22f}, black, .003f);
                a.box({x, y + s * .096f, .79f}, {.05f, .03f, .24f}, casting, .008f);
            }
            for (float ax : axles) {
                a.box({ax, y, wheelR}, {.34f, .24f, .3f}, casting, .04f);
                a.lathe(Mat4::scale({1, s, 1}) * at({ax, 1.18f, wheelR}) * Mat4::rotation_x(-kHalfPi), {{0, .135f}, {.05f, .13f}, {.065f, .115f}, {.07f, .05f}, {.085f, .045f}, {.09f, .004f}}, casting, 26);
                for (int i = 0; i < 6; i++) {
                    float t = i * kTwoPi / 6;
                    a.rod({ax + .09f * std::cos(t), s * 1.24f, wheelR + .09f * std::sin(t)}, {ax + .09f * std::cos(t), s * 1.262f, wheelR + .09f * std::sin(t)}, .012f, hardware, 6);
                }
                for (float e : sides) {
                    a.box({ax + e * .27f, y, .4f}, {.22f, .2f, .05f}, casting, .012f);
                    a.coil({ax + e * .275f, y + s * .015f, .425f}, .4f, .078f, .0165f, 5, spring);
                    a.box({ax + e * .19f, y, .64f}, {.04f, .2f, .42f}, casting, .008f);
                }
            }
            // Clasp brake cylinders, shoes, dampers and sanding pipes.
            for (int i = 0; i < 3; i++) {
                float ax = axles[i], e = i == 2 ? -1.f : 1.f, x = ax + e * .62f;
                a.rod({x - .16f, s * .93f, 1.05f}, {x + .16f, s * .93f, 1.05f}, .1f, frame, 18);
                a.tube({{x + e * .02f, s * .8f, 1.0f}, {ax + e * .66f, s * .78f, .62f}}, .025f, casting, 8);
                a.patch(6, 4, casting, [&](float u, float v) {
                    float t = (v - .5f) * .8f, r = wheelR + .012f + .05f * std::sin(kPi * u);
                    return Vec3{ax + e * r * std::cos(t), s * (.7f + .11f * u), wheelR + r * std::sin(t)};
                });
                if (i != 1) {
                    float d = i == 0 ? -1.f : 1.f;
                    a.rod({ax + d * .3f, s * 1.2f, .5f}, {ax + d * .08f, s * 1.2f, .84f}, .038f, frame, 12);
                    a.rod({ax + d * .08f, s * 1.2f, .84f}, {ax - d * .02f, s * 1.2f, 1.0f}, .022f, hardware, 10);
                    a.tube({{ax + d * .95f, s * .95f, 1.1f}, {ax + d * .8f, s * .85f, .6f}, {ax + d * .56f, s * .77f, .13f}}, .019f, rubber, 7, .15f);
                }
            }
            a.tube({{-2.5f, s * 1.17f, .99f}, {-1.2f, s * 1.17f, 1.07f}, {1.2f, s * 1.17f, 1.07f}, {2.5f, s * 1.17f, .99f}}, .014f, hardware, 6, .15f);
        }
        for (float x : {-2.5f, -.94f, .94f, 2.5f}) a.box({x, 0, .84f}, {.2f, 2.06f, .22f}, casting, .03f);
        a.rod({0, 0, .95f}, {0, 0, 1.24f}, .32f, casting, 28);
        for (float ax : axles) {
            float x = ax + (ax > 1 ? -.5f : .5f);
            a.rod({x, -.55f, .6f}, {x, .55f, .6f}, .3f, frame, 22);
            a.box({ax, .5f, .54f}, {.5f, .16f, .56f}, frame, .06f);
        }
        return asset.add_prototype(std::move(proto));
    }

    void build() {
        engineHood();
        cab();
        walkways();
        tank();
        InstanceGroup frames, sets;
        frames.prototype_index = bogie();
        sets.prototype_index = wheelset(wheelR, false);
        for (float s : sides) {
            frames.add(at({s * pivot, 0, 0}) * Mat4::rotation_z(s > 0 ? 0 : kPi));
            for (float ax : axles) sets.add(at({s * pivot + ax, 0, wheelR}) * Mat4::rotation_y(ax * 2 + s));
        }
        asset.instances = {frames, sets};
        size_t bodies = asset.meshes.size();
        bool laid = params.get_float("track", 1) > 0;
        if (laid) track({12.6f, params.get_string("sleepers", "timber") == "concrete"});
        settle(laid ? railTop : 0, bodies, 2, 2.5f);
        asset.estimated_mass_kg = 196000;
    }
};

bool generate(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& asset) {
    asset = {};
    asset.asset_name = "diesel_electric_locomotive";
    asset.category = "vehicle.rail";
    Locomotive unit{{asset, seed, env, params}};
    unit.build();
    return true;
}
} // namespace
SIERRA_DEFINE_ASSET("diesel_electric_locomotive", "vehicle.rail",
                    "Six-axle North American freight diesel-electric with safety cab, flared radiators and cast C-C trucks", generate)
