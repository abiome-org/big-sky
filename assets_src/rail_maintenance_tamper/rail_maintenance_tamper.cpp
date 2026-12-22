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

struct Tamper : RollingStock {
    static constexpr float R = .365f, pivots[]{4.05f, -4.95f}, half = 1.42f, tamping = -1.05f;

    PartId body = asset.register_part("Cabs and machinery housings", "vehicle.body");
    PartId chassis = asset.register_part("Main frame", "vehicle.chassis");
    PartId tools = asset.register_part("Tamping and lining units", "vehicle.implement");
    PartId trim = asset.register_part("Handrails, steps and hoses", "vehicle.trim");
    PartId window = asset.register_part("Cab glazing", "vehicle.glass");
    PartId cabin = asset.register_part("Operator stations", "vehicle.interior");
    PartId lamp = asset.register_part("Work lights and beacons", "vehicle.lamp");
    PartId survey = asset.register_part("Laser alignment buggy", "vehicle.instrument");

    Vec3 livery() const {
        Vec3 c{.56f, .3f, .009f};
        if (params.get_string("livery", "yellow") == "orange") c = {.52f, .13f, .008f};
        return clamp({params.get_float("paint_r", c.x), params.get_float("paint_g", c.y), params.get_float("paint_b", c.z)}, 0, .75f);
    }
    Mat yellow = enamel("machine_yellow", livery(), .65f);
    Mat charcoal = grained("charcoal_enamel", {.032f, .033f, .035f}, .055f, .52f, 0, .18f, 170, .04f);
    Mat plate = grained("tread_plate", {.12f, .115f, .105f}, .15f, .66f, .3f, 0, 130, .14f);
    Mat roofing = enamel("roof_white", {.52f, .52f, .49f}, .3f);
    Mat greasy = grained("greased_steel", {.05f, .043f, .034f}, .08f, .42f, .5f, .15f, 150, .06f);
    Mat chrome = finish("hydraulic_chrome", {.58f, .59f, .6f}, .6f, .12f, .95f);
    Mat worn = grained("worn_tine", {.27f, .25f, .23f}, .29f, .42f, .8f, 0, 120, .06f);
    Mat hose = finish("hydraulic_hose", {.013f, .013f, .013f}, .03f, .5f, 0, .2f);
    Mat glass = pane("cab_glass", .66f), lens = pane("lens_cover", .95f);
    Mat bright = finish("reflector", {.78f, .79f, .8f}, .78f, .12f, .9f);
    Mat beacon = finish("amber_beacon", {.66f, .2f, .008f}, .42f, .16f, 0, .85f);
    Mat red = finish("red_lens", {.38f, .008f, .01f}, .3f, .2f, 0, .8f);
    Mat cloth = finish("seat_vinyl", {.03f, .03f, .032f}, .1f, .6f);
    Mat panel = finish("console_grey", {.16f, .165f, .16f}, .2f, .6f);
    Mat legend = finish("legend_black", {.012f, .012f, .012f}, .02f, .5f);

    // Hydraulic cylinder: painted barrel, gland and bright rod with clevis eyes.
    void ram(Assembly a, Vec3 p, Vec3 q, float r, float stroke, Mat barrel) const {
        Vec3 m = lerp(p, q, 1 - stroke), d = normalize(q - p);
        a.rod(p, m, r, barrel, 18);
        a.rod(m - d * .03f, m + d * .02f, r * 1.14f, greasy, 18);
        a.rod(m, q, r * .5f, chrome, 14);
        a.rod(p - d * .05f, p + d * .04f, r * .8f, greasy, 12);
        a.rod(q - d * .03f, q + d * .05f, r * .8f, greasy, 12);
    }
    void louvre(Assembly a, float w, float h, int slats) const {
        a.box({0, 0, -.004f}, {w, h, .01f}, black, 0);
        for (float s : sides) {
            a.box({s * (w * .5f + .012f), 0, .008f}, {.026f, h + .05f, .035f}, yellow, .005f);
            a.box({0, s * (h * .5f + .012f), .008f}, {w, .026f, .035f}, yellow, .005f);
        }
        for (int i = 0; i < slats; i++) {
            float z = h * ((i + .5f) / slats - .5f);
            a.patch(4, 1, charcoal, [&](float u, float v) { return Vec3{w * (u - .5f), z + h / slats * .74f * (v - .5f), .026f - .02f * v}; });
        }
    }
    static Mat4 flank(float x, float y, float z, float s) { return Mat4::from_basis(X * -s, Z, Y * s, {x, s * y, z}); }

    void worklight(Assembly a, Vec3 p, Vec3 dir) const {
        auto l = a.as(lamp).local(aim(p, dir));
        l.box({0, 0, -.04f}, {.17f, .13f, .075f}, charcoal, .015f);
        l.box({0, 0, .002f}, {.145f, .105f, .01f}, bright, .003f);
        l.box({0, 0, .012f}, {.155f, .115f, .006f}, lens, .002f);
        for (int i = 0; i < 4; i++) l.box({0, -.045f + i * .03f, -.085f}, {.14f, .006f, .025f}, charcoal, .002f);
        a.rod(p - normalize(dir) * .05f, p - normalize(dir) * .05f - Z * .13f, .012f, charcoal, 8);
    }
    void strobe(Assembly a, Vec3 p) const {
        a.lathe(at(p), {{0, .075f}, {.03f, .075f}, {.035f, .06f}}, charcoal, 22);
        a.as(lamp).lathe(at(p), {{.035f, .062f}, {.12f, .058f}, {.15f, .045f}, {.165f, .02f}, {.168f, .002f}}, beacon, 22);
    }

    struct Cab {
        float x0, x1, z0, z1, sill, lead, trail; // windscreens rake by lead and trail above the sill
    };
    void cab(Cab c) {
        auto a = group("Glazed cab", body);
        float top = c.z1 - .06f, slopeF = c.lead / (top - c.sill), slopeR = c.trail / (top - c.sill);
        auto lead = [&](float z) { return c.x1 - slopeF * std::max(0.f, z - c.sill); };
        auto trail = [&](float z) { return c.x0 + slopeR * std::max(0.f, z - c.sill); };
        float m0 = trail(top) + .06f, m1 = lead(top) - .06f, mid = lerpf(m0, m1, .44f);
        for (float s : sides) {
            auto f = a.side(s);
            auto wall = [](float x, float z) { return Vec3{x, half, z}; };
            // Door towards the trailing end, broad fixed pane ahead of it.
            f.bay(wall, m0, mid, c.z0, top, {(m0 + mid) * .5f, (c.sill + top) * .5f + .03f, mid - m0 - .2f, top - c.sill - .16f, .07f}, .025f, yellow, rubber, glass, window);
            f.bay(wall, mid, m1, c.z0, top, {(mid + m1) * .5f, (c.sill + top) * .5f + .03f, m1 - mid - .14f, top - c.sill - .16f, .07f}, .025f, yellow, rubber, glass, window);
            f.sheet(3, 14, yellow, [&](float u, float v) { float z = lerpf(c.z0, top, v); return wall(lerpf(trail(z), m0, u), z); });
            f.sheet(3, 14, yellow, [&](float u, float v) { float z = lerpf(c.z0, top, v); return wall(lerpf(m1, lead(z), u), z); });
            auto t = f.as(trim);
            t.tube({{m0 + .02f, half + .002f, c.z0 + .05f}, {m0 + .02f, half + .002f, top - .03f}, {mid - .02f, half + .002f, top - .03f}, {mid - .02f, half + .002f, c.z0 + .05f}, {m0 + .02f, half + .002f, c.z0 + .05f}}, .008f, rubber, 6, .06f);
            t.box({mid - .1f, half + .02f, c.sill - .1f}, {.11f, .035f, .04f}, hardware, .01f);
            for (float x : {m0 - .05f, mid + .04f})
                t.tube({{x, half, c.z0 + .1f}, {x, half + .07f, c.z0 + .1f}, {x, half + .07f, c.sill + .55f}, {x, half, c.sill + .55f}}, .014f, charcoal, 8, .03f);
            f.tube({{lead(c.z0), half, c.z0}, {lead(c.sill), half, c.sill}, {lead(top), half, top}}, .02f, yellow, 8);
            f.tube({{trail(c.z0), half, c.z0}, {trail(c.sill), half, c.sill}, {trail(top), half, top}}, .02f, yellow, 8);
            f.sheet(8, 1, charcoal, [&](float u, float v) { return Vec3{lerpf(trail(0), lead(0), u), half + .002f, c.z0 + .02f + .1f * v}; });
        }
        // Leading and trailing screens, each a pair of tall panes.
        auto front = [&](float y, float z) { return Vec3{lead(z), -y, z}; };
        auto rear = [&](float y, float z) { return Vec3{trail(z), y, z}; };
        for (float s : sides) {
            float lo = s > 0 ? 0 : -half, hi = s > 0 ? half : 0;
            Opening o{s * half * .5f, (c.sill + top) * .5f + .01f, half - .19f, top - c.sill - .14f, .06f};
            a.bay(front, lo, hi, c.sill - .02f, top, o, .025f, yellow, rubber, glass, window);
            a.bay(rear, lo, hi, c.sill - .02f, top, o, .025f, yellow, rubber, glass, window);
            a.sheet(8, 6, yellow, [&](float u, float v) { return front(lerpf(lo, hi, u), lerpf(c.z0, c.sill - .02f, v)); });
            a.sheet(8, 6, yellow, [&](float u, float v) { return rear(lerpf(lo, hi, u), lerpf(c.z0, c.sill - .02f, v)); });
            a.as(trim).tube({front(s * .35f, c.sill + .05f) + X * .03f, front(s * .5f, c.sill + .4f) + X * .03f, front(s * .62f, c.sill + .75f) + X * .015f}, .008f, rubber, 6);
        }
        // Overhanging roof with gutter, climate unit, lights and beacon.
        float x0 = trail(top) - .1f, x1 = lead(top) + .16f, mx = (x0 + x1) * .5f;
        auto r = a.as(body);
        r.sheet(20, 26, roofing, [&](float u, float v) {
            float y = 1 - 2 * v, x = 2 * u - 1, rim = std::pow(std::max(0.f, 1 - std::pow(std::abs(x), 18.f)), .5f) * std::pow(std::max(0.f, 1 - std::pow(std::abs(y), 14.f)), .5f);
            return Vec3{mx + (x1 - x0) * .5f * x, (half + .05f) * y, c.z1 - .06f + .13f * rim};
        });
        r.box({mx, 0, c.z1 - .065f}, {x1 - x0, 2 * half + .1f, .02f}, charcoal, .004f);
        r.box({mx, 0, c.z1 + .16f}, {.85f, 1.0f, .2f}, roofing, .05f);
        louvre(r.local(Mat4::from_basis(X, Y, Z, {mx, 0, c.z1 + .262f})), .5f, .6f, 8);
        for (float y : {-1.05f, -.45f, .45f, 1.05f}) worklight(a, {x1 - .02f, y, c.z1 + .17f}, {1, 0, -.35f});
        for (float y : {-.8f, .8f}) worklight(a, {x0 + .04f, y, c.z1 + .17f}, {-1, 0, -.7f});
        strobe(a, {mx - .55f, 1.05f, c.z1 + .06f});
        strobe(a, {mx + .55f, -1.05f, c.z1 + .06f});
        a.as(trim).rod({mx - .5f, -.9f, c.z1 + .05f}, {mx - .52f, -.92f, c.z1 + .75f}, .006f, charcoal, 6);
        if (snowfall > 0)
            group("Snow on a cab", body).sheet(16, 18, snow, [&](float u, float v) {
                float edge = std::min({u, 1 - u, v, 1 - v});
                return Vec3{lerpf(x0 + .04f, x1 - .04f, u), 1.38f * (1 - 2 * v), c.z1 + .05f + .15f * snowfall * smoothstep(0, .1f, edge)};
            });
        // Operator stations face both windscreens.
        auto i = group("Cab interior", cabin);
        i.box({(c.x0 + c.x1) * .5f, 0, c.z0 + .06f}, {c.x1 - c.x0 - .1f, 2 * half - .06f, .05f}, rubber, 0);
        i.box({c.x1 - .33f, 0, c.sill - .14f}, {.42f, 2.2f, .24f}, panel, .05f);
        for (float s : sides) {
            float x = c.x1 - 1.05f;
            i.box({x, s * .62f, c.sill - .25f}, {.48f, .5f, .13f}, cloth, .04f);
            i.local(at({x - .24f, s * .62f, c.sill + .1f}) * Mat4::rotation_y(-.12f)).box({}, {.12f, .48f, .66f}, cloth, .05f);
            i.rod({x, s * .62f, c.z0 + .06f}, {x, s * .62f, c.sill - .3f}, .06f, charcoal);
            i.local(at({c.x1 - .42f, s * .62f, c.sill + .12f}) * Mat4::rotation_y(-.3f)).box({}, {.04f, .36f, .26f}, charcoal, .01f);
        }
    }

    // Twin plate girders rise into an arch that clears the tamping banks.
    static float arch(float x) { return smoothstep(-3.0f, -2.35f, x) * smoothstep(.95f, .3f, x); }
    void frame() {
        auto a = group("Main frame", chassis);
        for (float s : sides) {
            a.beam(110, .02f, yellow, [&](float t) {
                float x = lerpf(-6.55f, 5.6f, t), k = arch(x);
                return Assembly::Station{x, s * 1.12f, .13f, .86f + .98f * k, 1.22f + .98f * k};
            });
            // Flange plates and web stiffeners.
            for (float dz : {0.f, 1.f})
                a.patch(110, 1, yellow, [&](float u, float v) {
                    float x = lerpf(-6.55f, 5.6f, u);
                    return Vec3{x, s * 1.12f + .2f * (v - .5f), .855f + .372f * dz + .98f * arch(x)};
                });
            for (int i = 0; i < 18; i++) {
                float x = -6.3f + i * .69f, z = 1.04f + .98f * arch(x);
                a.box({x, s * 1.19f, z}, {.02f, .055f, .34f}, yellow, .004f);
            }
            auto t = a.as(trim);
            t.tube({{-6.4f, s * 1.2f, .98f}, {-3.05f, s * 1.2f, .98f}, {-2.4f, s * 1.2f, 1.93f}, {.35f, s * 1.2f, 1.93f}, {1.0f, s * 1.2f, .98f}, {5.4f, s * 1.2f, .98f}}, .016f, hose, 7, .12f);
            t.tube({{-6.4f, s * 1.2f, 1.03f}, {-3.09f, s * 1.2f, 1.03f}, {-2.44f, s * 1.2f, 1.98f}, {.39f, s * 1.2f, 1.98f}, {1.04f, s * 1.2f, 1.03f}, {5.4f, s * 1.2f, 1.03f}}, .012f, hardware, 6, .12f);
        }
        for (float x : {-6.45f, -5.8f, -4.1f, -3.2f, 1.1f, 2.2f, 3.2f, 4.9f, 5.5f}) a.box({x, 0, 1.04f}, {.14f, 2.2f, .3f}, yellow, .015f);
        for (float x : {-2.3f, .25f}) a.box({x, 0, 2.02f}, {.16f, 2.2f, .3f}, yellow, .015f);
        // Decks, headstocks with hazard chevrons, and drawgear.
        a.box({-4.85f, 0, 1.25f}, {3.5f, 2.84f, .045f}, plate, .006f);
        a.box({3.25f, 0, 1.25f}, {4.75f, 2.84f, .045f}, plate, .006f);
        a.box({tamping, 0, 2.225f}, {2.7f, 2.5f, .04f}, plate, .006f);
        for (float e : sides) {
            float x = e > 0 ? 5.66f : -6.62f;
            a.box({x, 0, .92f}, {.08f, 2.84f, .6f}, yellow, .012f);
            for (int i = 0; i < 9; i++) {
                float y = -1.38f + i * .31f;
                a.patch(1, 1, legend, [&](float u, float v) { return Vec3{x + e * .042f, y + .15f * u + .17f * v, .65f + .2f * v}; }, e < 0);
            }
            a.box({x + e * .2f, 0, .87f}, {.36f, .16f, .18f}, casting, .03f);
            a.box({x + e * .4f, 0, .87f}, {.12f, .28f, .27f}, casting, .035f);
            a.rod({x + e * .44f, -.05f, .72f}, {x + e * .44f, -.05f, 1.02f}, .045f, greasy, 14);
            for (float s : sides) {
                a.as(lamp).lathe(Mat4::from_basis(Y * e, Z, X * e, {x + e * .04f, s * 1.15f, 1.09f}), {{0, .075f}, {.04f, .075f}, {.045f, .06f}, {.035f, .05f}, {.03f, .002f}}, e > 0 ? bright : red, 22);
                a.as(trim).tube({{x + e * .02f, s * .45f, .8f}, {x + e * .16f, s * .45f, .76f}, {x + e * .2f, s * .43f, .46f}, {x + e * .1f, s * .4f, .34f}}, .02f, hose, 8, .1f);
                // Rail guards ahead of the leading wheels.
                a.box({x - e * .06f, s * .7545f, .4f}, {.03f, .16f, .56f}, charcoal, .006f);
            }
        }
        access(a.as(trim));
    }
    void access(Assembly t) {
        for (float s : sides) {
            for (float x : {-3.05f, 1.35f, 5.35f}) {
                for (float dx : {-.21f, .21f}) t.box({x + dx, s * 1.4f, .82f}, {.025f, .06f, .86f}, charcoal, .006f);
                for (float z : {.44f, .7f, .96f}) t.box({x, s * 1.4f, z}, {.42f, .16f, .025f}, plate, .005f);
            }
            // Deck railings with toe boards.
            struct Run { float x0, x1, z; };
            for (Run r : {Run{-6.5f, -5.65f, 1.27f}, Run{.95f, 3.05f, 1.27f}, Run{-2.3f, .2f, 2.24f}}) {
                int n = std::max(1, int((r.x1 - r.x0) / .8f));
                float y = s * (r.z > 2 ? 1.2f : 1.38f);
                for (int i = 0; i <= n; i++) t.rod({lerpf(r.x0, r.x1, float(i) / n), y, r.z}, {lerpf(r.x0, r.x1, float(i) / n), y, r.z + 1.0f}, .017f, yellow, 9);
                t.rod({r.x0 - .02f, y, r.z + 1.0f}, {r.x1 + .02f, y, r.z + 1.0f}, .019f, yellow, 9);
                t.rod({r.x0, y, r.z + .52f}, {r.x1, y, r.z + .52f}, .014f, yellow, 8);
                t.box({(r.x0 + r.x1) * .5f, y, r.z + .06f}, {r.x1 - r.x0, .012f, .11f}, charcoal, .003f);
            }
        }
        t.rod({-6.52f, -1.38f, 2.27f}, {-6.52f, 1.38f, 2.27f}, .019f, yellow, 9);
        t.rod({-6.52f, -1.38f, 1.79f}, {-6.52f, 1.38f, 1.79f}, .014f, yellow, 8);
    }

    void powerpack() {
        auto a = group("Engine and hydraulic housing", body);
        a.box({2.0f, 0, 1.95f}, {1.95f, 2.1f, 1.36f}, yellow, .045f);
        a.box({2.0f, 0, 2.65f}, {1.85f, 1.96f, .08f}, yellow, .03f);
        for (float s : sides) {
            louvre(a.local(flank(2.48f, 1.055f, 2.08f, s)), .78f, .82f, 14);
            for (int i = 0; i < 2; i++) {
                float x = 1.31f + i * .42f;
                a.box({x, s * 1.058f, 1.98f}, {.39f, .022f, 1.12f}, yellow, .007f);
                a.as(trim).box({x + .13f, s * 1.075f, 1.95f}, {.03f, .02f, .11f}, hardware, .005f);
            }
            a.letter("BIG SKY", .19f, legend, [&](Vec2 p) { return Vec3{-3.42f + s * (.56f - p.x), s * (half + .003f), 1.62f + p.y}; }, .17f);
            a.as(trim).tube({{1.15f, s * .5f, 2.62f}, {1.0f, s * .5f, 2.5f}, {.7f, s * .55f, 2.3f}, {.2f, s * .6f, 2.25f}}, .028f, hose, 8, .15f);
        }
        // Radiator fan, silencer with rain cap and air cleaner.
        Vec3 f{2.35f, .3f, 2.69f};
        a.lathe(at(f), {{0, .47f}, {.07f, .47f}, {.08f, .45f}, {.075f, .42f}, {0, .42f}}, charcoal, 40);
        a.lathe(at(f), {{.004f, .42f}, {.005f, .002f}}, black, 28);
        for (int i = 0; i < 8; i++)
            a.local(at(f) * Mat4::rotation_z(i * kTwoPi / 8)).patch(6, 2, charcoal, [&](float u, float v) {
                float r = lerpf(.08f, .4f, u), t = (v - .5f) * .55f;
                return Vec3{r * std::cos(t), r * std::sin(t), .03f + .1f * r * t};
            });
        for (int i = 1; i < 7; i++) {
            std::vector<Vec3> ring;
            for (int j = 0; j <= 32; j++) ring.push_back(f + Vec3{.063f * i * std::cos(j * kTwoPi / 32), .063f * i * std::sin(j * kTwoPi / 32), .08f});
            a.tube(ring, .0045f, hardware, 5);
        }
        for (int i = 0; i < 4; i++) {
            Vec3 d{.44f * std::cos(i * kPi / 4), .44f * std::sin(i * kPi / 4), 0};
            a.rod(f - d + Z * .084f, f + d + Z * .084f, .005f, hardware, 6);
        }
        Mat heat = grained("scorched_steel", {.1f, .06f, .042f}, .14f, .7f, .5f, 0, 90, .08f);
        a.lathe(at({1.4f, -.55f, 2.68f}), {{0, .06f}, {.05f, .06f}, {.08f, .13f}, {.5f, .13f}, {.54f, .055f}, {.8f, .055f}, {.8f, .045f}, {.7f, .04f}}, heat, 24);
        a.local(at({1.345f, -.55f, 3.485f}) * Mat4::rotation_y(-.5f)).rod({.055f, 0, 0}, {.055f, 0, .008f}, .062f, heat, 18);
        a.lathe(at({1.4f, .55f, 2.68f}), {{0, .11f}, {.3f, .11f}, {.32f, .15f}, {.4f, .15f}, {.43f, .12f}, {.44f, .003f}}, charcoal, 26);
        // Tail deck: fuel tank, tool locker and hose reel.
        a.box({-5.98f, .72f, 1.62f}, {.72f, 1.05f, .68f}, charcoal, .07f);
        a.lathe(at({-5.98f, 1.05f, 1.95f}), {{0, .06f}, {.05f, .06f}, {.055f, .05f}, {.06f, .002f}}, red, 18);
        a.box({-5.98f, -.82f, 1.52f}, {.76f, .84f, .48f}, yellow, .025f);
        for (float y : {-1.05f, -.6f}) a.as(trim).box({-6.37f, y, 1.6f}, {.02f, .08f, .1f}, hardware, .006f);
    }

    // One vibrating bank straddles a rail: four tine pairs squeeze about a sleeper.
    void bank(Assembly a, float s, float x) {
        float y = s * .7545f, z = 1.02f;
        for (float e : sides) {
            a.rod({x + e * .46f, y, .55f}, {x + e * .46f, y, 2.2f}, .05f, chrome, 18);
            a.box({x + e * .46f, y, 2.12f}, {.2f, .26f, .16f}, yellow, .02f);
            a.box({x + e * .46f, y, z + .1f}, {.17f, .24f, .5f}, yellow, .025f);
        }
        a.box({x, y, z + .16f}, {.84f, .2f, .44f}, yellow, .03f);
        ram(a, {x, y, 2.18f}, {x, y, z + .4f}, .075f, .45f, yellow);
        // Eccentric shaft with flywheels and hydraulic motor.
        a.rod({x, y - .36f, z + .16f}, {x, y + .36f, z + .16f}, .1f, greasy, 22);
        for (float g : sides) a.rod({x, y + g * .24f, z + .16f}, {x, y + g * .3f, z + .16f}, .19f, charcoal, 30);
        a.rod({x, y + s * .36f, z + .16f}, {x, y + s * .5f, z + .16f}, .085f, charcoal, 18);
        for (float g : sides)
            for (float e : sides) {
                float side = y + g * .2f;
                // Squeeze cylinder drives the arm about its pivot.
                Vec3 pivot{x + e * .3f, side, z - .12f};
                ram(a, {x + e * .1f, side, z + .22f}, {x + e * .43f, side, z + .3f}, .05f, .4f, yellow);
                a.rod(pivot - Y * .09f, pivot + Y * .09f, .055f, greasy, 16);
                a.local(at(pivot) * Mat4::rotation_y(e * .16f)).box({e * .05f, 0, .18f}, {.1f, .11f, .58f}, yellow, .025f);
                for (float w : {-.06f, .075f}) {
                    Vec3 top = pivot + Vec3{e * .01f, g * w, -.1f}, tip{pivot.x + e * .01f, side + g * w, .1f};
                    a.box(top, {.12f, .075f, .16f}, greasy, .015f);
                    a.beam(1, .006f, worn, [&](float t) { return Assembly::Station{top.x - .028f + .056f * t, top.y, .05f, tip.z + .08f, top.z}; });
                    // Carbide-faced paddle at the foot of each tine.
                    a.local(at(tip + Z * .05f) * Mat4::rotation_y(e * .1f)).box({}, {.024f, .095f, .15f}, worn, .006f);
                }
                Vec3 port{x + e * .16f, side + g * .05f, z + .26f};
                a.as(trim).tube({port, port + Vec3{0, g * .1f, .2f}, {x + e * .3f, side + g * .06f, 1.75f}, {x + e * .34f, y * .8f, 2.2f}}, .014f, hose, 7, .16f);
                a.as(trim).tube({port + X * .05f, port + Vec3{.05f, g * .14f, .16f}, {x + e * .26f, side + g * .1f, 1.7f}, {x + e * .24f, y * .7f, 2.2f}}, .012f, hose, 7, .16f);
            }
        a.letter(s > 0 ? "1" : "2", .14f, legend, [&](Vec2 p) { return Vec3{x + s * (.36f - p.x), y + s * .102f, z + .22f + p.y}; }, .18f);
    }
    void implements() {
        auto a = group("Tamping banks", tools);
        for (float s : sides)
            for (float dx : {-.55f, .55f}) bank(a, s, tamping + dx);
        for (float x : {tamping - 1.01f, tamping, tamping + 1.01f}) a.box({x, 0, 2.12f}, {.12f, 1.5f, .12f}, yellow, .015f);
        // Lifting and lining frame with flanged rollers gripping each rail head.
        float x = .82f;
        a.box({x, 0, .5f}, {.3f, 1.9f, .14f}, yellow, .025f);
        for (float s : sides) {
            a.box({x, s * .7545f, .32f}, {.86f, .16f, .2f}, yellow, .03f);
            for (float e : sides) {
                a.lathe(Mat4::scale({1, s, 1}) * at({x + e * .27f, .665f, .132f}) * Mat4::rotation_x(-kHalfPi), {{-.02f, .02f}, {0, .15f}, {.028f, .152f}, {.036f, .13f}, {.13f, .128f}, {.135f, .02f}}, worn, 30);
                a.rod({x + e * .12f, s * .87f, .28f}, {x + e * .1f, s * .845f, .0f}, .035f, greasy, 12);
                a.box({x + e * .1f, s * .815f, -.03f}, {.1f, .06f, .035f}, worn, .01f);
            }
            ram(a, {x, s * .95f, 1.3f}, {x, s * .9f, .55f}, .065f, .5f, yellow);
            ram(a, {x - .1f, s * .15f, .62f}, {x - .06f, s * .72f, .44f}, .05f, .45f, yellow);
            a.as(trim).tube({{x, s * 1.02f, 1.2f}, {x + .14f, s * 1.08f, .95f}, {x + .16f, s * 1.0f, .7f}, {x + .05f, s * .95f, .62f}}, .014f, hose, 7, .12f);
        }
        // Shoulder crib brushes folded beside the tamping arch.
        for (float s : sides) {
            a.box({-2.75f, s * .98f, .6f}, {.2f, .3f, .3f}, charcoal, .03f);
            ram(a, {-2.75f, s * 1.0f, 1.2f}, {-2.75f, s * 1.0f, .72f}, .045f, .4f, yellow);
            a.rod({-2.75f, s * .8f, .36f}, {-2.75f, s * 1.18f, .36f}, .13f, rubber, 22);
        }
    }

    // Light lead trolley that carries the laser receiver on the outer rail.
    void buggy() {
        auto a = group("Laser alignment buggy", survey);
        constexpr float r = .16f, x = 6.72f;
        for (float dx : {-.3f, .3f}) {
            a.rod({x + dx, -.84f, r}, {x + dx, .84f, r}, .022f, hardware, 12);
            for (float s : sides)
                a.lathe(Mat4::scale({1, s, 1}) * at({x + dx, .69f, r}) * Mat4::rotation_x(-kHalfPi), {{-.012f, .02f}, {-.01f, r + .02f}, {.008f, r + .024f}, {.02f, r + .004f}, {.03f, r}, {.1f, r - .002f}, {.105f, r - .03f}, {.08f, .06f}, {.13f, .055f}, {.132f, .003f}}, tread, 32);
        }
        for (float s : sides) {
            a.box({x, s * .62f, r + .08f}, {.86f, .06f, .07f}, yellow, .01f);
            a.rod({x - .4f, s * .6f, r + .1f}, {5.7f, s * .5f, .72f}, .022f, yellow, 12);
            a.rod({x, s * .6f, r + .1f}, {x, s * .08f, 1.0f}, .016f, yellow, 10);
        }
        for (float dx : {-.38f, .38f}) a.box({x + dx, 0, r + .08f}, {.06f, 1.24f, .06f}, yellow, .01f);
        a.box({x, 0, .32f}, {.55f, .5f, .035f}, plate, .006f);
        a.rod({x, 0, .3f}, {x, 0, 1.34f}, .028f, hardware, 16);
        a.box({x, 0, 1.42f}, {.24f, .34f, .27f}, yellow, .03f);
        a.lathe(Mat4::from_basis(Y, Z, X, {x + .12f, 0, 1.44f}), {{0, .07f}, {.07f, .07f}, {.075f, .055f}, {.04f, .05f}, {.035f, .002f}}, charcoal, 26);
        a.lathe(Mat4::from_basis(Y, Z, X, {x + .155f, 0, 1.44f}), {{0, .05f}, {.006f, .03f}, {.008f, .002f}}, red, 20);
        a.box({x, 0, 1.58f}, {.1f, .1f, .06f}, charcoal, .01f);
        strobe(a, {x - .02f, 0, 1.61f});
        a.as(trim).tube({{x - .12f, .05f, 1.36f}, {x - .35f, .1f, 1.0f}, {6.0f, .2f, .75f}, {5.7f, .3f, .95f}}, .011f, hose, 6, .2f);
        // Chord wire runs under the machine to the rear measuring trolley.
        for (float s : sides) a.rod({x - .38f, s * .3f, r + .12f}, {-6.3f, s * .3f, r + .12f}, .004f, chrome, 5);
        a.rod({-6.3f, -.84f, .13f}, {-6.3f, .84f, .13f}, .02f, hardware, 10);
        for (float s : sides) {
            a.lathe(Mat4::scale({1, s, 1}) * at({-6.3f, .69f, .13f}) * Mat4::rotation_x(-kHalfPi), {{-.01f, .15f}, {.012f, .152f}, {.024f, .13f}, {.1f, .128f}, {.105f, .003f}}, tread, 28);
            a.rod({-6.3f, s * .5f, .15f}, {-6.3f, s * .5f, .9f}, .02f, yellow, 10);
        }
    }

    uint32_t bogie() {
        Prototype proto;
        proto.name = "Fabricated two-axle bogie";
        Assembly a{proto.meshes.emplace_back(), truck};
        for (float s : sides) {
            float y = s * 1.0f;
            a.beam(40, .015f, charcoal, [&](float t) {
                float x = lerpf(-1.12f, 1.12f, t), k = smoothstep(.3f, .5f, std::abs(x));
                return Assembly::Station{x, y, .12f, lerpf(.26f, .55f, k), .74f};
            });
            for (float e : sides) {
                float ax = e * .75f;
                a.box({ax, y, R}, {.22f, .2f, .22f}, casting, .03f);
                a.lathe(Mat4::scale({1, s, 1}) * at({ax, 1.1f, R}) * Mat4::rotation_x(-kHalfPi), {{0, .095f}, {.03f, .095f}, {.04f, .08f}, {.045f, .003f}}, greasy, 24);
                for (float g : sides) {
                    a.box({ax + g * .17f, y, R - .09f}, {.14f, .17f, .03f}, casting, .008f);
                    a.coil({ax + g * .175f, y, R - .075f}, .27f, .055f, .0125f, 4, spring);
                }
                a.patch(6, 4, casting, [&](float u, float v) {
                    float t = (v - .5f) * .8f, r = R + .01f + .045f * std::sin(kPi * u);
                    return Vec3{ax - e * r * std::cos(t), s * (.7f + .1f * u), R + r * std::sin(t)};
                });
            }
            a.rod({-.17f, s * .9f, .62f}, {.17f, s * .9f, .62f}, .075f, charcoal, 16);
            a.lathe(at({0, y, .74f}), {{0, .1f}, {.03f, .13f}, {.07f, .12f}, {.11f, .13f}, {.13f, .1f}, {.13f, .003f}}, rubber, 24);
        }
        a.box({0, 0, .58f}, {.34f, 1.95f, .2f}, charcoal, .02f);
        a.rod({0, 0, .6f}, {0, 0, .92f}, .19f, greasy, 24);
        a.rod({.4f, -.35f, R + .02f}, {.4f, .3f, R + .02f}, .17f, charcoal, 18);
        return asset.add_prototype(std::move(proto));
    }

    void build() {
        InstanceGroup frames, sets;
        frames.prototype_index = bogie();
        sets.prototype_index = wheelset(R, false);
        for (float p : pivots) {
            frames.add(at({p, 0, 0}));
            for (float e : sides) sets.add(at({p + e * .75f, 0, R}) * Mat4::rotation_y(p + e));
        }
        asset.instances = {frames, sets};
        frame();
        cab({3.18f, 5.62f, 1.27f, 3.42f, 2.12f, .34f, .1f});
        cab({-5.5f, -2.62f, 1.27f, 3.42f, 2.05f, -.18f, .16f});
        powerpack();
        implements();
        buggy();
        size_t bodies = asset.meshes.size();
        bool laid = params.get_float("track", 1) > 0;
        if (laid) track({8.1f, params.get_string("sleepers", "timber") == "concrete"});
        settle(laid ? railTop : 0, bodies, 2, 1.8f);
        asset.estimated_mass_kg = 38000;
    }
};

bool generate(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& asset) {
    asset = {};
    asset.asset_name = "rail_maintenance_tamper";
    asset.category = "vehicle.rail";
    Tamper machine{{asset, seed, env, params}};
    machine.build();
    return true;
}
} // namespace
SIERRA_DEFINE_ASSET("rail_maintenance_tamper", "vehicle.rail",
                    "Ballast tamping and lining machine with twin cabs, vibrating tine banks and laser alignment buggy", generate)
