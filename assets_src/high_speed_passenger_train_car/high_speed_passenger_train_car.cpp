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

struct BulletCar : PassengerStock {
    static constexpr float tip = 12.5f, tail = -12.5f, taper = 7.6f, join = tip - taper;
    static constexpr float half = 1.63f, crown = 3.64f, belly = .27f, waist = 1.74f, floorZ = 1.2f;
    static constexpr float skirtZ = .98f, stripeZ = 1.42f, stripeTop = 1.56f, ribbonZ = 1.72f, ribbonTop = 2.46f;
    static constexpr float pivot = 8.75f, bay = 1.7f;

    PartId body = asset.register_part("Aluminium body shell", "vehicle.body");
    PartId roof = asset.register_part("Roof equipment and pantograph", "vehicle.roof");
    PartId trim = asset.register_part("Seals and fittings", "vehicle.trim");
    PartId window = asset.register_part("Flush glazing", "vehicle.glass");
    PartId lamp = asset.register_part("LED headlamps", "vehicle.lamp");

    Vec3 accent() const {
        auto name = params.get_string("livery", "navy");
        Vec3 c{.011f, .026f, .095f};
        if (name == "red") c = {.3f, .012f, .014f};
        if (name == "green") c = {.008f, .13f, .085f};
        if (name == "graphite") c = {.04f, .042f, .046f};
        return c;
    }
    Mat white = enamel("body_white", {.63f, .635f, .63f}, .95f);
    Mat navy = enamel("accent", accent(), .95f);
    Mat ribbon = finish("ribbon_black", {.01f, .011f, .013f}, .02f, .12f, 0, .85f);
    Mat roofing = enamel("roof_grey", {.4f, .41f, .41f}, .25f);
    Mat grey = grained("equipment_grey", {.19f, .195f, .2f}, .22f, .5f, 0, .15f, 200, .02f);
    Mat glass = pane("saloon_glass", .55f), visor = pane("cockpit_glass", .3f);
    Mat led = finish("led_reflector", {.8f, .82f, .84f}, .78f, .12f, .6f);
    Mat cloth = finish("seat_moquette", {.03f, .06f, .14f}, .24f, .88f);
    Mat rest = finish("antimacassar", {.6f, .6f, .57f}, .6f, .8f);
    Mat amber = finish("led_display", {.65f, .24f, .02f}, .35f, .35f);

    // Superelliptic section measured by elevation angle about a moving centre.
    // The tip closes elliptically and the canopy lifts the roofline over the desk.
    Vec3 shell(float x, float ang) const {
        float d = tip - x, t = saturate(d / taper), c = 1 - t;
        float round = d < .95f ? std::sqrt(std::max(0.f, 1 - std::pow(1 - std::max(0.f, d) / .95f, 2.f))) : 1.f;
        float mid = lerpf(waist, 1.02f, std::pow(c, 1.8f));
        float top = lerpf(crown, 1.5f, std::pow(c, 1.62f)) + .13f * bell((d - 5.0f) / 1.15f) - mid;
        float low = mid - lerpf(belly, .5f, c * c * c);
        float wide = lerpf(half, .82f, std::pow(c, 2.35f));
        float n = lerpf(4.2f, 2.25f, std::pow(c, .85f));
        float rise = ang < 0 ? low : top, cs = std::max(0.f, std::cos(ang)), sn = std::abs(std::sin(ang));
        // Unit angles span each quarter evenly whatever its aspect ratio.
        float r = std::pow(std::pow(cs, n) + std::pow(sn, n), -1 / n);
        return {x, wide * round * r * cs, mid + std::copysign(rise * round * r * sn, ang)};
    }
    // Angle on the parallel body that reaches height z.
    static float angle(float z) {
        float k = std::abs(z - waist) / (z < waist ? waist - belly : crown - waist);
        return std::copysign(std::atan2(k, std::pow(1 - std::pow(k, 4.2f), 1 / 4.2f)), z - waist);
    }
    Vec3 flank(float x, float z) const { return shell(x, angle(z)); }

    // Ribbon narrows to a point behind the cockpit door.
    float ribbonEdge(float x, bool upper) const {
        float k = smoothstep(5.3f, 7.7f, x), mid = angle(1.95f);
        return lerpf(angle(upper ? ribbonTop : ribbonZ), mid, k);
    }
    static float noseStation(float u) { return tip - taper * std::pow(1 - u, 1.7f); }

    void shellPanels(Assembly a) {
        // Parallel body, in strips that share the livery break lines.
        auto strip = [&](Assembly f, Mat mat, float x0, float x1, float z0, float z1, int rows) {
            f.sheet(int((x1 - x0) / .18f), rows, mat, [&](float u, float v) { return shell(lerpf(x0, x1, u), lerpf(angle(z0), angle(z1), v)); });
        };
        float topmost = kHalfPi;
        for (float s : sides) {
            auto f = a.side(s);
            strip(f, navy, tail, join, stripeZ, stripeTop, 2);
            strip(f, white, tail, join, skirtZ, stripeZ, 5);
            strip(f, white, tail, join, stripeTop, ribbonZ, 2);
            f.sheet(int((join - tail) / .18f), 26, white, [&](float u, float v) { return shell(lerpf(tail, join, u), lerpf(angle(ribbonTop), topmost, v)); });
            strip(f, ribbon, tail, -10.98f, ribbonZ, ribbonTop, 6);
            strip(f, ribbon, 3.62f, join, ribbonZ, ribbonTop, 6);
            for (int i = 0; i < 12; i++) {
                float x0 = -10.98f + i * (14.6f / 12), x1 = x0 + 14.6f / 12;
                f.bay([&](float x, float z) { return flank(x, z); }, x0, x1, ribbonZ, ribbonTop,
                                 {(x0 + x1) * .5f, 2.09f, .92f, .56f, .1f}, .006f, ribbon, rubber, glass, window);
            }
            // Nose strips run on the same angles until they converge at the tip.
            auto loft = [&](Mat mat, auto low, auto high, int rows, int cols = 84) {
                f.sheet(cols, rows, mat, [&](float u, float v) {
                    float x = noseStation(u);
                    return shell(x, lerpf(low(x), high(x), v));
                });
            };
            auto fixed = [](float z) { return [z](float) { return angle(z); }; };
            loft(white, fixed(skirtZ), fixed(stripeZ), 6);
            loft(navy, fixed(stripeZ), fixed(stripeTop), 3);
            loft(white, fixed(stripeTop), [&](float x) { return ribbonEdge(x, false); }, 5);
            loft(ribbon, [&](float x) { return ribbonEdge(x, false); }, [&](float x) { return ribbonEdge(x, true); }, 6);
            constexpr float hem = 1.02f;
            loft(white, [&](float x) { return ribbonEdge(x, true); }, [](float) { return hem; }, 10);
            // Wrap-around visor cut from the upper quarter.
            auto front = [&](float g) { return tip - 4.75f + 1.72f * std::sqrt(std::max(0.f, 1 - std::pow(1 - g, 2.4f))); };
            auto rear = [&](float g) { return tip - 4.75f - .32f * std::sqrt(std::max(0.f, 1 - std::pow(1 - g, 2.4f))); };
            auto place = [&](float x, float g) { return shell(x, lerpf(hem, topmost, g)); };
            f.sheet(60, 22, white, [&](float u, float v) { return place(tip - (tip - front(v)) * std::pow(1 - u, 1.6f), v); });
            f.sheet(24, 22, white, [&](float u, float v) { return place(lerpf(join, rear(v), u), v); });
            f.as(window).sheet(30, 22, visor, [&](float u, float v) { return place(lerpf(rear(v), front(v), u), v); });
            for (int e = 0; e < 2; e++) {
                std::vector<Vec3> edge;
                for (int i = 0; i <= 36; i++) {
                    float g = std::pow(i / 36.f, 1.8f);
                    edge.push_back(place(e ? front(g) : rear(g), g));
                }
                f.as(trim).tube(edge, .013f, rubber, 6);
            }
            lowerBody(f);
            headlamp(f);
            doors(f, s);
            // Drip rail and body-side seams.
            f.as(trim).tube({flank(tail, 3.12f) + Y * .004f, flank(join, 3.12f) + Y * .004f}, .008f, white, 6);
            for (float x : {-10.99f, 3.63f}) seam(f, x, skirtZ, 3.1f);
        }
        // Coupler hatch joint around the snout.
        for (float s : sides) {
            std::vector<Vec3> ring;
            for (int i = 0; i <= 40; i++) ring.push_back(shell(tip - .52f, lerpf(-kHalfPi, kHalfPi, i / 40.f)));
            a.side(s).as(trim).tube(ring, .006f, rubber, 5);
        }
        std::vector<Vec3> split;
        for (int i = 0; i <= 60; i++) {
            float k = std::abs(i / 30.f - 1), ang = i < 30 ? kHalfPi : -kHalfPi;
            Vec3 p = shell(tip - .52f * k * k, ang);
            split.push_back(p + normalize(Vec3{1 - k, 0, i < 30 ? k : -k}) * .001f);
        }
        a.as(trim).tube(split, .004f, rubber, 5);
    }
    void seam(Assembly f, float x, float z0, float z1) {
        std::vector<Vec3> line;
        for (int i = 0; i <= 18; i++) line.push_back(flank(x, lerpf(z0, z1, i / 18.f)));
        f.as(trim).tube(line, .004f, rubber, 5);
    }
    void lowerBody(Assembly f) {
        // Skirts close the underside except at the two slant-ended bogie bays.
        const float brim = angle(.7f), low = -kHalfPi, high = angle(skirtZ);
        auto slant = [&](float edge, float dir, float ang) { return edge + dir * .3f * saturate((ang - low) / (brim - low)); };
        struct Run {
            float x0, x1, d0, d1;
        };
        const Run runs[]{{tail, -pivot - bay, 0, 1}, {-pivot + bay, pivot - bay, -1, 1}, {pivot + bay, tip, -1, 0}};
        for (auto r : runs) {
            bool snout = r.x1 == tip;
            f.sheet(int((r.x1 - r.x0) / .15f) + 12, 22, navy, [&](float u, float v) {
                float ang = lerpf(low, high, v), x0 = slant(r.x0, r.d0, ang), x1 = slant(r.x1, r.d1, ang);
                return shell(snout ? tip - (tip - x0) * std::pow(1 - u, 1.6f) : lerpf(x0, x1, u), ang);
            });
        }
        for (float c : {-pivot, pivot}) {
            float x0 = c - bay + .28f, x1 = c + bay - .28f;
            f.sheet(26, 6, navy, [&](float u, float v) { return shell(lerpf(x0, x1, u), lerpf(brim, high, v)); });
            std::vector<Vec3> lip;
            for (int i = 0; i <= 26; i++) lip.push_back(shell(lerpf(x0, x1, i / 26.f), brim));
            f.as(trim).tube(lip, .014f, navy, 7);
            for (float e : sides)
                f.patch(1, 10, black, [&](float u, float v) {
                    Vec3 p = shell(slant(c + e * bay, -e, lerpf(low, brim, v)), lerpf(low, brim, v));
                    return Vec3{p.x, p.y * u, p.z};
                });
            f.box({c, .6f, 1.06f}, {2 * bay, 1.24f, .05f}, black, 0);
        }
        // Flush access hatches in the skirt between the bogies.
        for (int i = 0; i < 9; i++) seam(f, -6.5f + i * 1.62f, .42f, skirtZ);
        f.as(trim).tube({flank(-7.2f, .44f), flank(7.2f, .44f)}, .004f, rubber, 5);
        for (int i = 0; i < 9; i++)
            for (float dx : {.12f, 1.5f}) {
                Vec3 p = flank(-6.5f + i * 1.62f + dx, .86f);
                if (p.x < 7) f.as(trim).lathe(at(p) * Mat4::rotation_x(-kHalfPi), {{0, .024f}, {.003f, .024f}, {.004f, .002f}}, hardware, 14);
            }
    }
    void headlamp(Assembly f) {
        auto place = [&](float u, float v, float lift) {
            float x = tip - lerpf(.98f, 2.25f, u), w = std::pow(std::sin(kPi * clampf(u, .001f, .999f)), .6f);
            float ang = lerpf(.52f, .82f, u) + (v - .5f) * .23f * w;
            Vec3 p = shell(x, ang), n = normalize(cross(shell(x, ang + .01f) - p, shell(x + .01f, ang) - p));
            return p + n * lift;
        };
        f.as(lamp).sheet(26, 8, ribbon, [&](float u, float v) { return place(1 - u, v, .004f); });
        std::vector<Vec3> ring;
        for (int i = 0; i <= 52; i++) ring.push_back(place(i < 26 ? i / 26.f : 2 - i / 26.f, i < 26 ? 0.f : 1.f, .004f));
        f.as(trim).tube(ring, .007f, rubber, 5);
        for (int i = 0; i < 4; i++) {
            float u = .26f + i * .15f;
            Vec3 p = place(u, .5f, .003f), n = normalize(place(u, .5f, .02f) - p);
            f.as(lamp).lathe(aim(p, n), {{.004f, .062f - .005f * i}, {.007f, .055f - .005f * i}, {.004f, .03f}, {.003f, .002f}}, led, 22);
        }
        std::vector<Vec3> strip;
        for (int i = 0; i <= 20; i++) strip.push_back(place(.12f + .76f * i / 20, .12f, .007f));
        f.as(lamp).tube(strip, .009f, led, 6);
    }
    void doors(Assembly f, float s) {
        for (float x : {-11.72f, 4.32f}) {
            float w = .92f, z0 = 1.12f, z1 = 3.06f;
            auto t = f.as(trim);
            std::vector<Vec3> frame;
            for (float z = z0; z < z1; z += .12f) frame.push_back(flank(x - w * .5f, z));
            for (int i = 0; i <= 6; i++) frame.push_back(flank(x - w * .5f + w * i / 6, z1));
            for (float z = z1; z > z0; z -= .12f) frame.push_back(flank(x + w * .5f, z));
            frame.push_back(flank(x + w * .5f, z0));
            frame.push_back(flank(x - w * .5f, z0));
            t.tube(frame, .009f, rubber, 6);
            for (float e : sides)
                t.tube({flank(x + e * .56f, 1.3f) + Y * .003f, flank(x + e * .56f, 1.32f) + Y * .035f, flank(x + e * .56f, 2.14f) + Y * .035f, flank(x + e * .56f, 2.16f) + Y * .003f}, .012f, hardware, 8, .02f);
            t.box(flank(x, 1.07f) + Y * .012f, {.96f, .05f, .03f}, hardware, .006f);
            t.box(flank(x + .56f, 2.32f), {.07f, .03f, .1f}, hardware, .01f);
            // Destination display above the ribbon beside each door.
            float dx = x < 0 ? .98f : -.98f;
            f.as(lamp).sheet(6, 3, ribbon, [&](float u, float v) { return flank(x + dx + (u - .5f) * .72f, 2.66f + .17f * (v - .5f)) + Y * .003f; });
            for (int i = 0; i < 13; i++) f.as(lamp).box(flank(x + dx + (i - 6) * .045f, 2.66f) + Y * .004f, {.024f, .004f, i % 3 ? .07f : .1f}, amber, 0);
        }
        f.letter("X25", .3f, navy, [&](Vec2 p) { return flank(2.1f + s * (.36f - p.x), 2.66f + p.y) + Y * .003f; }, .17f);
    }

    void roofline() {
        auto a = group("Roof equipment", roof);
        auto hump = [&](float x0, float x1, float w, float h) {
            // Low fairing with raked ends and rolled shoulders.
            a.sheet(int((x1 - x0) / .12f), 18, roofing, [&](float u, float v) {
                float y = w * (1 - 2 * v), x = lerpf(x0, x1, u), end = smoothstep(0, .55f, std::min(x - x0, x1 - x));
                float base = shell(x, std::atan2(std::pow(std::max(0.f, 1 - std::pow(std::abs(y) / half, 4.2f)), 1 / 4.2f), std::abs(y) / half)).z;
                return Vec3{x, y, base - .01f + h * end * std::pow(std::max(0.f, 1 - std::pow(std::abs(y) / w, 5.f)), .5f)};
            });
        };
        hump(.2f, 3.2f, 1.02f, .17f);
        hump(-3.4f, -.4f, 1.02f, .17f);
        for (float c : {1.7f, -1.9f}) {
            for (float s : sides) {
                // Condenser fan grilles let into the air-conditioning pods.
                Vec3 p{c + s * .6f, 0, crown + .162f};
                a.lathe(at(p), {{0, .4f}, {.018f, .4f}, {.02f, .38f}, {.004f, .36f}, {.004f, .01f}}, grey, 40);
                a.lathe(at(p + Z * .005f), {{0, .36f}, {.001f, .01f}}, black, 32);
                for (int i = 1; i < 6; i++) {
                    std::vector<Vec3> ring;
                    for (int j = 0; j <= 32; j++) ring.push_back(p + Vec3{.062f * i * std::cos(j * kTwoPi / 32), .062f * i * std::sin(j * kTwoPi / 32), .018f});
                    a.tube(ring, .005f, hardware, 5);
                }
                for (int i = 0; i < 4; i++) {
                    float t = i * kPi / 4;
                    Vec3 d{.37f * std::cos(t), .37f * std::sin(t), 0};
                    a.rod(p - d + Z * .02f, p + d + Z * .02f, .005f, hardware, 6);
                }
                for (int i = 0; i < 12; i++) a.box({c - 1.0f + i * .18f, s * .8f, crown + .125f}, {.1f, .13f, .02f}, black, .004f);
            }
        }
        // Pantograph sits between low noise barriers with its busbar behind.
        constexpr float px = -7.2f, deckZ = crown + .015f;
        a.box({px, 0, deckZ - .02f}, {3.9f, 1.7f, .05f}, grey, .015f);
        for (float s : sides)
            a.side(s).sheet(30, 6, white, [&](float u, float v) {
                float end = std::pow(std::sin(kPi * clampf(u, .001f, .999f)), .35f);
                return Vec3{px + (u - .5f) * 4.5f, 1.02f - .1f * v, 3.5f + .42f * v * end + .02f};
            });
        for (float s : sides)
            a.side(s).patch(30, 6, white, [&](float u, float v) {
                float end = std::pow(std::sin(kPi * clampf(u, .001f, .999f)), .35f);
                return Vec3{px + (u - .5f) * 4.5f, .975f - .1f * v, 3.5f + .42f * v * end + .02f};
            });
        Pantograph pan{finish("pantograph_steel", {.3f, .3f, .3f}, .34f, .42f, .6f), finish("brown_porcelain", {.13f, .055f, .03f}, .16f, .16f, 0, .9f),
                       finish("carbon_strip", {.018f, .018f, .02f}, .03f, .45f), finish("copper_shunt", {.36f, .17f, .09f}, .45f, .4f, .8f)};
        pan.build(a, {px, 0, deckZ}, params.get_float("pantograph", 1));
        for (float x : {-9.7f, -10.5f, -11.3f}) pan.post(a, {x, .35f, crown - .03f}, .3f);
        a.tube({{-11.9f, .35f, crown + .02f}, {-11.6f, .35f, crown + .3f}, {-9.5f, .35f, crown + .3f}, {-8.3f, .4f, crown + .31f}}, .02f, pan.copper, 8, .1f);
        a.box({-10.5f, -.42f, crown + .1f}, {1.3f, .62f, .24f}, grey, .04f);
        pan.post(a, {-9.95f, -.42f, crown + .2f}, .22f);
        for (float x : {4.4f, 3.75f}) a.lathe(at({x, 0, crown - .01f}), {{0, .13f}, {.02f, .13f}, {.05f, .1f}, {.07f, .003f}}, rest, 24);
        if (snowfall > 0)
            group("Snow on the roof", roof).sheet(120, 14, snow, [&](float u, float v) {
                float x = lerpf(-12.45f, 5.4f, u), edge = std::min({u, 1 - u, v, 1 - v}), y = 1.05f * (1 - 2 * v);
                return Vec3{x, y, crown - .035f - .03f * y * y + .15f * snowfall * smoothstep(0, .1f, edge) * (1 + .4f * gradient_noise(Vec3{x * 2, y * 2, 1}))};
            });
    }

    void saloon() {
        auto a = group("Saloon shell", cabin);
        a.box({-3.6f, 0, floorZ - .02f}, {17.6f, 2.9f, .04f}, carpet, 0);
        a.box({-3.6f, 0, 3.2f}, {17.6f, 2.4f, .04f}, lining, 0);
        for (float x : {-11.05f, 3.7f}) a.box({x, 0, 2.2f}, {.05f, 2.95f, 2.0f}, lining, 0);
        for (float s : sides) {
            a.box({-3.6f, s * 1.38f, 1.44f}, {14.7f, .04f, .46f}, lining, .01f);
            a.box({-3.6f, s * 1.1f, 2.82f}, {14.6f, .5f, .035f}, rib, .01f);
            a.rod({-10.9f, s * .86f, 2.84f}, {3.6f, s * .86f, 2.84f}, .018f, hardware, 8);
            a.box({-3.6f, s * .35f, 3.17f}, {14.6f, .16f, .02f}, rest, 0);
        }
        // Dark cockpit tub with a console and two seats behind the visor.
        a.sheet(20, 14, black, [&](float u, float v) {
            Vec3 p = shell(lerpf(6.0f, 10.2f, u), lerpf(.55f, kPi - .55f, v) > kHalfPi ? kPi - lerpf(.55f, kPi - .55f, v) : lerpf(.55f, kPi - .55f, v));
            return Vec3{p.x, (v < .5f ? 1.f : -1.f) * p.y * .9f, 1.7f + (u > .6f ? .1f : 0.f)};
        });
        a.box({6.1f, 0, 2.3f}, {.06f, 2.6f, 1.9f}, black, 0);
        a.box({8.5f, 0, 2.05f}, {.9f, 1.9f, .55f}, rib, .12f);
        for (float s : sides) a.box({7.4f, s * .42f, 2.25f}, {.16f, .48f, 1.0f}, rib, .06f);
        InstanceGroup seats;
        seats.prototype_index = seat(cloth, rest, true);
        for (int i = 0; i < 14; i++)
            for (float s : sides) seats.add(at({-10.35f + i * 1.02f, s * .88f, floorZ}));
        asset.instances.push_back(std::move(seats));
    }

    void tailEnd() {
        auto a = group("Gangway end", trim);
        for (float s : sides)
            a.side(s).patch(1, 48, grey, [&](float u, float v) {
                Vec3 p = shell(tail, lerpf(-kHalfPi, kHalfPi, v));
                return Vec3{p.x, p.y * u, p.z};
            });
        // Double-skinned gangway bellows, buffers and jumper cables.
        for (int i = 0; i < 6; i++) {
            float o = i % 2 ? .045f : 0;
            std::vector<Vec3> ring;
            for (int k = 0; k <= 4; k++) {
                float y = (k == 1 || k == 2 ? -1 : 1) * (.62f + o), z = k == 2 || k == 3 ? 3.3f + o : 1.02f - o;
                ring.push_back({tail - .03f - i * .045f, y, z});
            }
            a.tube(ring, .034f, rubber, 8, .16f);
        }
        a.box({tail - .02f, 0, 2.16f}, {.03f, 1.2f, 2.2f}, black, 0);
        a.box({tail - .18f, 0, .8f}, {.42f, .24f, .22f}, casting, .04f);
        a.lathe(Mat4::from_basis(-Y, Z, -X, {tail - .36f, 0, .8f}), {{0, .17f}, {.06f, .17f}, {.075f, .15f}, {.075f, .01f}}, casting, 24);
        for (float s : sides) {
            for (int i = 0; i < 3; i++)
                a.tube({{tail - .01f, s * (.8f + .1f * i), 1.25f}, {tail - .16f, s * (.8f + .1f * i), 1.15f}, {tail - .22f, s * (.78f + .1f * i), .8f}, {tail - .1f, s * (.7f + .1f * i), .6f}}, .021f, rubber, 8, .14f);
            a.lathe(Mat4::from_basis(-Y, Z, -X, {tail, s * 1.28f, 2.9f}), {{0, .06f}, {.02f, .055f}, {.03f, .01f}}, finish("tail_lamp", {.4f, .008f, .01f}, .3f, .2f, 0, .8f), 20);
        }
    }

    void build() {
        running(pivot, {2.5f, .46f, 1.0f, false}, true);
        shellPanels(group("Body shell", body));
        roofline();
        saloon();
        tailEnd();
        size_t bodies = asset.meshes.size(), groups = asset.instances.size();
        bool laid = params.get_float("track", 1) > 0;
        if (laid) track({13.4f, params.get_string("sleepers", "concrete") != "timber"});
        settle(laid ? railTop : 0, bodies, groups, 1.5f);
        asset.estimated_mass_kg = 44500;
    }
};

bool generate(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& asset) {
    asset = {};
    asset.asset_name = "high_speed_passenger_train_car";
    asset.category = "vehicle.rail";
    BulletCar car{{{asset, seed, env, params}}};
    car.build();
    return true;
}
} // namespace
SIERRA_DEFINE_ASSET("high_speed_passenger_train_car", "vehicle.rail",
                    "Streamlined high-speed driving car with lofted nose, flush ribbon glazing and diamond pantograph", generate)
