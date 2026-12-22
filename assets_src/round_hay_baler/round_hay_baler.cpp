#include "sierra/geom_ops.hpp"
#include "sierra/plugin.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <map>
#include <string>
#include <utility>
#include <vector>

namespace {
using namespace sierra;
using B = BuiltinMaterial;
using Mat = MaterialId;
using Path = std::vector<Vec3>;
using Outline = std::vector<Vec2>;
constexpr Vec3 X{1, 0, 0}, Y{0, 1, 0}, Z{0, 0, 1};
constexpr float sides[]{-1, 1};

float sq(float x) {
    return x * x;
}
float bell(float x) {
    return std::exp(-x * x);
}
float power(float x, float k) {
    return std::copysign(std::pow(std::abs(x), k), x);
}
Mat4 at(Vec3 p) {
    return Mat4::translation(p);
}

// Catmull-Rom through every control point, t in [0, 1].
template <class V> V spline(const std::vector<V> &p, float t) {
    int n = int(p.size()) - 1;
    float x = clampf(t, 0, 1) * n;
    int i = std::min(int(x), n - 1);
    float f = x - i;
    V a = p[std::max(i - 1, 0)], b = p[i], c = p[i + 1], d = p[std::min(i + 2, n)];
    return b + ((c - a) + ((a * 2 - b * 5 + c * 4 - d) + ((b - c) * 3 + d - a) * f) * f) * (.5f * f);
}

struct Assembly {
    Mesh *mesh;
    PartId part;
    Mat4 frame{};

    Assembly local(Mat4 xf) const { return {mesh, part, frame * xf}; }
    Assembly mirrored(float side) const { return local(Mat4::scale({1, side, 1})); }
    Assembly as(PartId id) const { return {mesh, id, frame}; }

    // Dust is painted per vertex, so long flat faces need interior vertices.
    void put(Mesh m, float edge = .32f) const {
        std::map<std::pair<uint32_t, uint32_t>, uint32_t> middle;
        std::vector<uint32_t> todo = std::move(m.indices), done;
        if (m.normals.size() != m.positions.size())
            geom_ops::compute_normals(m);
        while (!todo.empty()) {
            std::array<uint32_t, 3> t;
            for (int i = 2; i >= 0; i--) {
                t[i] = todo.back();
                todo.pop_back();
            }
            int longest = 0;
            float size = 0;
            for (int i = 0; i < 3; i++) {
                float d = length(m.positions[t[i]] - m.positions[t[(i + 1) % 3]]);
                // The margin settles ties alike under every compiler's rounding.
                if (d > size * 1.0005f)
                    size = d, longest = i;
            }
            if (size <= edge) {
                done.insert(done.end(), t.begin(), t.end());
                continue;
            }
            uint32_t a = t[longest], b = t[(longest + 1) % 3], c = t[(longest + 2) % 3];
            auto [it, fresh] = middle.try_emplace(std::minmax(a, b), uint32_t(m.positions.size()));
            if (fresh) {
                Vec3 p = (m.positions[a] + m.positions[b]) * .5f, n = normalize(m.normals[a] + m.normals[b]);
                m.positions.push_back(p);
                m.normals.push_back(n);
            }
            uint32_t k = it->second;
            todo.insert(todo.end(), {a, k, c, k, b, c});
        }
        m.indices = std::move(done);
        m.uvs.clear();
        m.tangents.clear();
        m.face_materials.clear();
        m.face_parts.clear();
        m.attrs.clear();
        geom_ops::append_mesh(*mesh, m, frame);
    }
    void box(Vec3 p, Vec3 size, Mat mat, float bevel = .006f) const {
        local(at(p)).put(geom_ops::make_beveled_box(size * .5f, bevel, mat, part));
    }
    // Rectangular section between two points, `up` sets the height axis.
    void beam(Vec3 p, Vec3 q, float w, float h, Mat mat, Vec3 up = Z, float bevel = .005f) const {
        Vec3 dir = normalize(q - p), side = normalize(cross(up, dir));
        auto b = local(Mat4::from_basis(dir, side, cross(dir, side), (p + q) * .5f));
        b.box({}, {length(q - p), w, h}, mat, bevel);
    }
    void rod(Vec3 p, Vec3 q, float r, Mat mat, int n = 12, float taper = 1) const {
        auto b = Basis::from_normal(q - p);
        int rows = std::max(1, int(length(q - p) / .3f));
        geom_ops::append_mesh(*mesh, geom_ops::make_cylinder(r, r * taper, length(q - p), n, rows, mat, part),
                              frame * Mat4::from_basis(b.tangent, b.bitangent, b.normal, p));
    }
    // Parametric panel. Faces point away from `core`, which keeps the
    // ambient occlusion bake on the outside of open sheets.
    template <class F> void patch(int cols, int rows, Mat mat, F point, Vec3 core = {}) const {
        Mesh m;
        m.default_part = part;
        m.default_material = mat;
        for (int j = 0; j <= rows; j++)
            for (int i = 0; i <= cols; i++) {
                uint32_t a = m.positions.size(), b = a + 1, d = a + cols + 1, c = d + 1;
                m.positions.push_back(point(float(i) / cols, float(j) / rows));
                if (i < cols && j < rows)
                    m.indices.insert(m.indices.end(), {a, b, c, a, c, d});
            }
        float facing = 0;
        for (size_t i = 0; i < m.indices.size(); i += 3) {
            Vec3 a = m.positions[m.indices[i]], b = m.positions[m.indices[i + 1]],
                 c = m.positions[m.indices[i + 2]];
            facing += dot(cross(b - a, c - a), a - core);
        }
        if (facing < 0)
            for (size_t i = 0; i < m.indices.size(); i += 3)
                std::swap(m.indices[i + 1], m.indices[i + 2]);
        geom_ops::compute_normals(m);
        for (int j = 0; j <= rows; j++) {
            size_t a = size_t(j) * (cols + 1), b = a + cols;
            if (length(m.positions[a] - m.positions[b]) < 1e-4f)
                m.normals[a] = m.normals[b] = normalize(m.normals[a] + m.normals[b]);
        }
        geom_ops::append_mesh(*mesh, m, frame);
    }
    // Sheet metal with a visible folded edge.
    template <class F> void shell(int cols, int rows, Mat mat, F point, Vec3 core, float gauge) const {
        auto inner = [&](float u, float v) {
            float e = .004f;
            Vec3 du = point(std::min(1.f, u + e), v) - point(std::max(0.f, u - e), v);
            Vec3 dv = point(u, std::min(1.f, v + e)) - point(u, std::max(0.f, v - e));
            Vec3 p = point(u, v), n = normalize(cross(du, dv));
            return p - n * std::copysign(gauge, dot(n, p - core));
        };
        patch(cols, rows, mat, point, core);
        patch(cols, rows, mat, inner, point(.5f, .5f) * 2 - core);
        Vec3 mid = point(.5f, .5f);
        for (float k : {0.f, 1.f}) {
            patch(cols, 1, mat, [&](float u, float v) { return v ? inner(u, k) : point(u, k); }, mid);
            patch(rows, 1, mat, [&](float u, float v) { return v ? inner(k, u) : point(k, u); }, mid);
        }
    }
    template <class F> void tube(int n, float r, Mat mat, F path, int count = 8) const {
        Vec3 axis{};
        std::vector<Vec3> center, normal, binormal;
        for (int i = 0; i <= n; i++) {
            float v = float(i) / n;
            Vec3 dir = normalize(path(std::min(1.f, v + .002f)) - path(std::max(0.f, v - .002f)));
            axis = i ? normalize(axis - dir * dot(axis, dir)) : Basis::from_normal(dir).tangent;
            center.push_back(path(v));
            normal.push_back(axis);
            binormal.push_back(cross(dir, axis));
        }
        Mesh m;
        m.default_part = part;
        m.default_material = mat;
        for (int i = 0; i <= n; i++)
            for (int k = 0; k <= count; k++) {
                float t = kTwoPi * (k % count) / count;
                Vec3 d = normal[i] * std::cos(t) + binormal[i] * std::sin(t);
                uint32_t a = m.positions.size(), b = a + 1, e = a + count + 1, c = e + 1;
                m.positions.push_back(center[i] + d * r);
                m.normals.push_back(d);
                if (i < n && k < count)
                    m.indices.insert(m.indices.end(), {a, b, c, a, c, e});
            }
        geom_ops::append_mesh(*mesh, m, frame);
    }
    void hose(const Path &points, float r, Mat mat, int count = 8) const {
        tube(int(points.size() - 1) * 7, r, mat, [&](float t) { return spline(points, t); }, count);
    }
    void rail(const Path &points, float r, Mat mat, int count = 10) const {
        // Straight runs with a sphere closing each bend.
        for (size_t i = 0; i + 1 < points.size(); i++) {
            rod(points[i], points[i + 1], r, mat, count);
            if (i)
                oval(points[i], Vec3(r * 1.02f), mat, 1, 10);
        }
    }
    void oval(Vec3 p, Vec3 r, Mat mat, float shape = .78f, int n = 28) const {
        patch(
            n, n / 2, mat,
            [&](float u, float v) {
                float a = u * kTwoPi, b = (v - .5f) * 3.1414f, c = power(std::cos(b), shape);
                return p + r * Vec3{power(std::cos(a), shape) * c, power(std::sin(a), shape) * c,
                                    power(std::sin(b), shape)};
            },
            p);
    }
    // Revolves (radius, axial) stations about the line p + t * dir.
    void lathe(Vec3 p, Vec3 dir, const Outline &profile, Mat mat, int n = 40) const {
        auto b = Basis::from_normal(dir);
        for (size_t i = 0; i + 1 < profile.size(); i++) {
            Vec2 a = profile[i], c = profile[i + 1];
            // The axis side of a station pair decides which way it faces.
            Vec3 core =
                p + b.normal * ((a.y + c.y) * .5f - (std::abs(a.x - c.x) > std::abs(a.y - c.y) ? 1.f : 0.f));
            patch(
                n, 1, mat,
                [&](float u, float v) {
                    float t = u * kTwoPi, r = v ? c.x : a.x;
                    return p + b.normal * (v ? c.y : a.y) +
                           (b.tangent * std::cos(t) + b.bitangent * std::sin(t)) * r;
                },
                core);
        }
    }
    // Profile-cut plate in the XZ plane, spanning y0 to y1 with eased edges.
    void plate(const Outline &p, float y0, float y1, Mat mat, float bevel = .004f) const {
        int n = int(p.size());
        float area = 0;
        for (int i = 0; i < n; i++)
            area += p[i].x * p[(i + 1) % n].y - p[(i + 1) % n].x * p[i].y;
        float turn = area < 0 ? -1.f : 1.f;
        auto edge = [&](int i) {
            Vec2 d = p[(i + 1) % n] - p[(i + n) % n];
            d = d * (1 / std::max(1e-6f, length(d)));
            return Vec2{d.y * turn, -d.x * turn};
        };
        Outline inset;
        for (int i = 0; i < n; i++) {
            Vec2 a = edge((i + n - 1) % n), b = edge(i), m = a + b;
            inset.push_back(p[i] - m * (bevel / std::max(.35f, .5f * dot(m, m))));
        }
        Mesh m;
        m.default_part = part;
        m.default_material = mat;
        auto vertex = [&](Vec2 q, float y, Vec3 normal) {
            m.positions.push_back({q.x, y, q.y});
            m.normals.push_back(normalize(normal));
            return uint32_t(m.positions.size() - 1);
        };
        // Braced arguments fix the order in which corners are appended.
        auto quad = [&](std::array<uint32_t, 4> corner) {
            auto [a, b, c, d] = corner;
            Vec3 g = cross(m.positions[b] - m.positions[a], m.positions[c] - m.positions[a]);
            if (dot(g, m.normals[a]) < 0)
                std::swap(b, d);
            m.indices.insert(m.indices.end(), {a, b, c, a, c, d});
        };
        for (int i = 0; i < n; i++) {
            int j = (i + 1) % n;
            Vec2 e = edge(i), before = edge((i + n - 1) % n), after = edge(j);
            Vec2 a = dot(e, before) > .85f ? e + before : e, b = dot(e, after) > .85f ? e + after : e;
            Vec3 na{a.x, 0, a.y}, nb{b.x, 0, b.y};
            quad({vertex(p[i], y0 + bevel, na), vertex(p[j], y0 + bevel, nb), vertex(p[j], y1 - bevel, nb),
                  vertex(p[i], y1 - bevel, na)});
            for (float s : sides) {
                float outer = s < 0 ? y0 : y1, y = outer - s * bevel;
                Vec3 lean = Y * s;
                quad({vertex(p[i], y, na + lean), vertex(p[j], y, nb + lean),
                      vertex(inset[j], outer, nb + lean), vertex(inset[i], outer, na + lean)});
            }
        }
        // Ear clipping handles the notched profiles used on brackets.
        std::vector<int> ring;
        for (int i = 0; i < n; i++)
            ring.push_back(turn > 0 ? i : n - 1 - i);
        auto wedge = [&](Vec2 a, Vec2 b, Vec2 c) {
            return (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x);
        };
        std::vector<std::array<int, 3>> ears;
        while (ring.size() > 2) {
            int count = int(ring.size()), pick = 0;
            for (int i = 0; i < count; i++) {
                int ia = ring[(i + count - 1) % count], ib = ring[i], ic = ring[(i + 1) % count];
                if (wedge(inset[ia], inset[ib], inset[ic]) <= 0)
                    continue;
                bool clean = true;
                for (int k : ring)
                    if (k != ia && k != ib && k != ic)
                        clean &= wedge(inset[ia], inset[ib], inset[k]) < 0 ||
                                 wedge(inset[ib], inset[ic], inset[k]) < 0 ||
                                 wedge(inset[ic], inset[ia], inset[k]) < 0;
                if (!clean)
                    continue;
                pick = i;
                break;
            }
            ears.push_back({ring[(pick + count - 1) % count], ring[pick], ring[(pick + 1) % count]});
            ring.erase(ring.begin() + pick);
        }
        for (float s : sides) {
            std::vector<uint32_t> ids;
            for (Vec2 q : inset)
                ids.push_back(vertex(q, s < 0 ? y0 : y1, Y * s));
            for (auto t : ears) {
                if (s > 0)
                    std::swap(t[1], t[2]);
                m.indices.insert(m.indices.end(), {ids[t[0]], ids[t[1]], ids[t[2]]});
            }
        }
        put(std::move(m));
    }
    void bolts(const std::vector<Vec3> &spots, Vec3 dir, float r, Mat mat) const {
        for (Vec3 p : spots) {
            rod(p, p + dir * (r * .28f), r * 1.55f, mat, 12);
            rod(p, p + dir * (r * 1.15f), r, mat, 6);
        }
    }
};

struct Machine {
    AssetGeometry &asset;
    Seed seed;
    const EnvState &env;
    const AssetParams &params;
    float wear = saturate(env.weathering), wet = saturate(env.moisture), burn = saturate(env.burn_severity);
    float snow = saturate(env.snow_load), age = saturate(env.age);
    PartId ground = asset.register_part("Trafficked soil", "ground.soil");
    std::vector<float> lift{}; // Height of each prototype origin above grade

    std::vector<Mat> spotless{}; // Finishes that carry almost no dust

    Assembly group(const char *name, PartId part) {
        // Assemblies hold pointers into this list while siblings are added.
        if (asset.meshes.capacity() < 48)
            asset.meshes.reserve(48);
        auto &m = asset.meshes.emplace_back();
        m.name = name;
        return {&m, part};
    }
    Mat finish(const char *name, Vec3 rgb, float nir, float rough, float metal = 0, float coat = 0) {
        auto m = asset.custom_materials.get(mat_id(metal > 0 ? B::GalvanizedSteel : B::DarkInterior));
        m.name = name;
        // Fine grain breaks up highlights and drives the metre-scale fading.
        m.micro_detail = MicroDetailType::CorrugatedMetal;
        m.bump_scale = 260;
        m.bump_strength = .012f;
        m.reflectance =
            Spectrum12::from_rgb_and_nir(lerp(rgb, {.017, .014, .012}, burn), lerpf(nir, .03f, burn));
        m.weathering_tint = lerp(rgb, {.2, .15, .095}, .5f);
        m.roughness = lerpf(clampf(rough + .1f * wear - .12f * wet, .05f, 1), .9f, burn);
        m.roughness_variation = .07f;
        m.moisture_darkening = .16f;
        m.metallic = metal * (1 - burn);
        m.coat_weight = saturate(coat * (1 - .45f * wear) + .3f * wet * (coat > 0)) * (1 - burn);
        m.coat_roughness = .09f + .16f * wear * (1 - wet);
        return asset.custom_materials.register_material(m);
    }
    Mat rubber = finish("carbon_black_rubber", {.021, .021, .021}, .041f, .8f);
    Mat black = finish("black_chassis_enamel", {.014, .014, .015}, .035f, .42f, 0, .25f);
    Mat plastic = finish("textured_black_polymer", {.021, .021, .022}, .05f, .62f);
    Mat steel = finish("bare_worked_steel", {.33, .32, .3}, .36f, .38f, .75f);
    Mat iron = finish("grey_iron_casting", {.075, .073, .07}, .11f, .62f, .25f);
    Mat chrome = finish("hydraulic_chrome", {.6, .61, .63}, .6f, .12f, .96f);
    Mat amber = finish("amber_lens", {.72, .2, .008}, .6f, .16f, 0, .7f);
    Mat red = finish("red_lens", {.42, .008, .008}, .45f, .17f, 0, .7f);
    Mat opal = finish("lamp_reflector", {.72, .74, .76}, .74f, .2f, .3f, .6f);

    // Bakes cavity data, then lays soil on the finish: mud thrown up from the
    // tires, dust settled on level sheet metal, and dirt trapped in recesses.
    void weather(float grime = 1) {
        geom_ops::populate_surface_attrs(asset);
        Vec3 offset = Rng(seed.child("dust")).unit_sphere() * 23;
        auto paint = [&](Mesh &m, float base, bool part_of_wheel) {
            if (!m.vertex_albedo.empty())
                return;
            std::vector<Mat> owner(m.positions.size(), m.default_material);
            for (size_t f = 0; f < m.triangle_count(); f++)
                for (int k = 0; k < 3; k++)
                    owner[m.indices[3 * f + k]] =
                        m.face_materials.empty() ? m.default_material : m.face_materials[f];
            m.vertex_albedo.reserve(m.positions.size());
            for (size_t i = 0; i < m.positions.size(); i++) {
                const auto &mat = asset.custom_materials.get(owner[i]);
                auto &a = m.attrs[i];
                Vec3 p = m.positions[i], q = p + offset;
                float h = std::max(0.f, p.z + base), up = m.normals[i].z;
                a.height_above_ground = h;
                float broad = gradient_noise(q * 1.9f), fine = gradient_noise(q * 11);
                float splash = std::exp(-1.5f * h) * (.62f + .8f * broad + .5f * fine);
                float settled = smoothstep(.25f, .95f, up) * (.27f + .34f * broad + .16f * fine);
                float trapped = .55f * saturate(.74f - a.ao) * (.8f + .7f * fine);
                float runs =
                    .13f * smoothstep(.05f, .5f, gradient_noise(q * Vec3{8, 8, .8f})) * (1 - std::abs(up));
                if (part_of_wheel)
                    settled = .07f + .22f * broad;
                float dust =
                    grime * wear * 1.4f * (std::max(0.f, splash) + std::max(0.f, settled) + trapped + runs);
                dust = clampf(dust, 0, .86f) * (1 - .55f * mat.metallic);
                if (owner[i] == mat_id(B::DarkInterior))
                    dust *= .12f;
                if (std::find(spotless.begin(), spotless.end(), owner[i]) != spotless.end())
                    dust *= .08f;
                Vec3 soil =
                    lerp({.105, .074, .046}, {.265, .203, .136}, smoothstep(.1f, 1.3f, h) * (1 - .6f * wet));
                Vec3 rgb = lerp(mat.reflectance.to_linear_srgb(), soil * (1 + .3f * fine), dust);
                float nir = lerpf(mat.reflectance.nir_850nm(), .27f, dust);
                float cover = snow * saturate(1.6f * a.ao) * smoothstep(.35f, .8f, up + .3f * fine);
                if (part_of_wheel)
                    cover *= .5f;
                m.vertex_albedo.emplace_back(lerp(rgb, {.82, .86, .91}, cover), lerpf(nir, .74f, cover));
                a.wear = saturate(1.3f * dust + cover) * .6f;
                a.drip_factor = .4f * runs;
                a.moisture = .25f * wet * dust;
            }
        };
        for (auto &m : asset.meshes)
            paint(m, 0, false);
        for (size_t i = 0; i < asset.prototypes.size(); i++)
            for (auto &m : asset.prototypes[i].meshes)
                paint(m, i < lift.size() ? lift[i] : 1.f, i < lift.size());
        asset.bounds = geom_ops::compute_asset_bounds(asset);
    }
    Mat sprayPaint(const char *name, Vec3 rgb, float gloss = .55f) {
        float nir = .12f + .7f * (rgb.x * .6f + rgb.y * .3f + rgb.z * .1f);
        // Pigment chalks and loses chroma with sun exposure.
        rgb = lerp(rgb, Vec3(luminance(rgb)) * .8f + rgb * .5f, .22f * age * wear);
        return finish(name, rgb, nir, .33f, 0, gloss);
    }
    struct Tire {
        float radius, width, rim, load; // `load` is the axle height with the crown flattened
        int lugs;                       // Per side
        float lug;                      // Bar height
        float dish;                     // Disc plane, in half widths from the wheel centre
    };
    // Rolls toward +X with bar noses meeting the ground first. +Y faces out.
    uint32_t wheel(const Tire &t, Mat rimPaint, Mat hubPaint, PartId tirePart, PartId rimPart) {
        Prototype proto;
        proto.name = "Loaded agricultural tire on a disc wheel";
        proto.meshes.reserve(2);
        Assembly a{&proto.meshes.emplace_back(), tirePart}, b{&proto.meshes.emplace_back(), rimPart};
        float h = t.width * .5f, base = t.radius - t.lug, wall = base - t.rim;
        Outline crown{{0, base},
                      {.35f * h, base - .003f},
                      {.67f * h, base - .014f},
                      {.89f * h, base - .05f},
                      {.985f * h, base - .2f * wall},
                      {h, t.rim + .5f * wall},
                      {.94f * h, t.rim + .2f * wall},
                      {.8f * h, t.rim + .02f},
                      {.74f * h, t.rim - .006f}};
        auto loaded = [&](float angle, float y, float r) {
            Vec3 p{r * std::sin(angle), y, r * std::cos(angle)};
            p.y *= 1 + .075f * bell((p.z + t.load) / (.32f * wall + .03f));
            p.z = std::max(p.z, -t.load);
            return p;
        };
        for (float s : sides) {
            a.patch(120, 32, rubber, [&](float u, float v) {
                Vec2 c = spline(crown, v);
                return loaded(u * kTwoPi, s * c.x, c.y);
            });
            for (int i = 0; i < t.lugs; i++) {
                float start = kTwoPi * (i + (s > 0 ? .5f : 0)) / t.lugs;
                auto bar = [&](float k, float flank, float top) {
                    float v = .52f * k;
                    Vec2 c = spline(crown, v),
                         d = spline(crown, v + .01f) - spline(crown, std::max(0.f, v - .01f));
                    d = d * (1 / length(d));
                    float rise = t.lug * (1 - .72f * smoothstep(.72f, 1, k)) * (top > .5f ? 1.f : -.1f);
                    c += Vec2{-d.y, d.x} * rise;
                    float half = (.019f + .009f * k) * (top > .5f ? 1.f : 1.75f) * (.7f + .3f * t.radius);
                    float trail = 1.02f * h * std::pow(std::max(0.f, c.x / h), .86f);
                    return loaded(start - (trail - flank * half) / t.radius, s * c.x, c.y);
                };
                a.patch(2, 9, rubber, [&](float u, float v) { return bar(v, 2 * u - 1, 1); });
                Vec3 mid = bar(.5f, 0, 0);
                for (float f : sides)
                    a.patch(9, 1, rubber, [&](float u, float v) { return bar(u, f, v); }, mid);
                for (float k : {0.f, 1.f})
                    a.patch(1, 1, rubber, [&](float u, float v) { return bar(k, 2 * u - 1, v); }, mid);
            }
            // Moulded rim guard, size panel and maker blocks on the sidewall.
            for (float v : {.6f, .635f, .8f})
                a.tube(
                    96, .0045f, rubber,
                    [&](float u) {
                        Vec2 c = spline(crown, v);
                        return loaded(u * kTwoPi, s * c.x, c.y);
                    },
                    5);
            for (int j = 0; j < 44; j++) {
                if (j % 22 > 10 || j % 11 == 7)
                    continue;
                a.patch(2, 2, rubber, [&](float u, float v) {
                    Vec2 c = spline(crown, .67f + .055f * v);
                    float raised = .007f * (u == .5f && v == .5f);
                    return loaded(kTwoPi * (j + .14f + .62f * u) / 44, s * (c.x + .001f + raised), c.y);
                });
            }
        }
        float lip = .77f * h, face = t.dish * h, r = t.rim;
        auto ring = [&](const Outline &p, Mat mat, int n = 64) { b.lathe({}, Y, p, mat, n); };
        ring({{r - .012f, -lip}, {r + .016f, -lip}, {r + .014f, -lip + .012f}}, rimPaint);
        ring({{r + .014f, lip - .014f}, {r + .017f, lip}, {r + .005f, lip + .004f}, {r - .012f, lip - .006f}},
             rimPaint);
        // Drop-centre barrel, seen from both faces.
        ring({{r - .012f, lip - .006f}, {r - .03f, .5f * lip + .5f * face}, {r - .045f, face}}, rimPaint);
        ring({{r - .045f, face}, {r - .045f, -.4f * lip}, {r - .012f, -lip}}, rimPaint);
        ring({{r - .045f, face}, {.8f * r, face + .014f}, {.6f * r, face - .012f}, {.4f * r, face - .035f}},
             rimPaint);
        ring({{.41f * r, face - .034f},
              {.4f * r, face + .02f},
              {.36f * r, face + .034f},
              {.24f * r, face + .04f},
              {.225f * r, face + .1f},
              {.2f * r, face + .115f},
              {0, face + .118f}},
             hubPaint, 40);
        for (int j = 0; j < 8; j++) {
            float angle = kTwoPi * (j + .5f) / 8;
            Vec3 d{std::sin(angle), 0, std::cos(angle)}, e{d.z, 0, -d.x};
            // Hand holes pressed through the disc, with a rolled lip.
            b.patch(20, 2, mat_id(B::DarkInterior),
                    [&](float u, float v) {
                        float w = u * kTwoPi;
                        return d * (.71f * r + v * .055f * r * std::cos(w)) +
                               e * (v * .1f * r * std::sin(w)) + Y * (face + .006f);
                    },
                    {0, -9, 0});
            b.tube(
                20, .006f, rimPaint,
                [&](float u) {
                    float w = u * kTwoPi;
                    return d * (.71f * r + .057f * r * std::cos(w)) + e * (.102f * r * std::sin(w)) +
                           Y * (face + .008f);
                },
                6);
            float q = angle + kPi / 8;
            Vec3 stud = Vec3{std::sin(q), 0, std::cos(q)} * (.315f * r) + Y * (face + .035f);
            b.bolts({stud}, Y, .016f, steel);
            b.bolts({Vec3{std::sin(q), 0, std::cos(q)} * (.9f * r) + Y * (face + .006f)}, Y, .014f, steel);
        }
        b.tube(
            6, .006f, steel,
            [&](float u) { return Vec3{.3f, 0, .95f} * (r - .02f) + Y * (face + .01f + .06f * u); }, 6);
        lift.resize(asset.prototypes.size() + 1, 1.f);
        lift.back() = t.load;
        return asset.add_prototype(std::move(proto));
    }
    void mount(uint32_t id, const std::vector<Mat4> &frames) {
        InstanceGroup g;
        g.prototype_index = id;
        for (auto &xf : frames)
            g.add(xf);
        asset.instances.push_back(std::move(g));
    }
    void lamp(Assembly a, Vec3 p, Vec3 dir, float w, float h) {
        dir = normalize(dir);
        Vec3 side = normalize(cross(Z, dir));
        auto b = a.local(Mat4::from_basis(dir, side, cross(dir, side), p));
        b.oval({-.022f, 0, 0}, {.045f, w * .56f, h * .56f}, plastic, .45f);
        b.oval({.012f, 0, 0}, {.016f, w * .47f, h * .45f}, opal, .45f);
        for (float y : {-.23f, 0.f, .23f})
            b.rod({.02f, y * w, -h * .36f}, {.02f, y * w, h * .36f}, .004f, chrome, 6);
        b.box({-.05f, 0, -h * .5f}, {.03f, .03f, .07f}, plastic);
    }
    // Slow moving vehicle emblem facing -X.
    void triangle(Assembly a, Vec3 p, float size) {
        Mat glow = finish("fluorescent_orange", {.86, .17, .025}, .8f, .5f);
        Mat border = finish("retroreflective_red", {.36, .012, .012}, .4f, .35f, 0, .5f);
        auto b = a.local(at(p) * Mat4::rotation_z(kHalfPi));
        auto shape = [&](float k) {
            Outline o;
            for (int i = 0; i < 3; i++) {
                float t = kHalfPi + kTwoPi * i / 3;
                for (float d : {-.16f, .16f})
                    o.push_back(Vec2{std::cos(t + d), std::sin(t + d)} * (k * size));
            }
            return o;
        };
        b.plate(shape(.58f), .0f, .006f, border, .001f);
        b.plate(shape(.42f), .004f, .0085f, glow, .001f);
    }
    struct Rut {
        float y, width, x0, x1, pitch; // Lug imprint repeats every `pitch` metres
    };
    // Soil lens whose rim dips under the surrounding grade. Returns its height
    // so loose straw and weeds can be seated on it.
    template <class Extra>
    auto soil(float rx, float ry, const std::vector<Rut> &ruts, Vec3 tone, float step, Extra extra) {
        auto dirt = asset.custom_materials.get(mat_id(B::SierraSoil));
        dirt.name = "trafficked_farm_soil";
        tone *= 1 - .42f * wet;
        dirt.reflectance = Spectrum12::from_rgb_and_nir(tone, .06f + 1.05f * tone.x);
        dirt.moisture_darkening = .3f;
        Mat mat = asset.custom_materials.register_material(dirt);
        // Terrain renders with the shared catalogue, so the rim fades to its soil.
        Mat native = mat_id(B::SierraSoil);
        Vec3 field = asset.custom_materials.get(native).reflectance.to_linear_srgb();
        Vec3 offset = Rng(seed.child("soil")).unit_sphere() * 31;
        auto edge = [=](float x, float y, float inner = .8f) {
            float d = std::pow(std::pow(std::abs(x) / rx, 4.f) + std::pow(std::abs(y) / ry, 4.f), .25f);
            return 1 - smoothstep(inner, 1, d + .09f * gradient_noise(offset + Vec3{x, y, 0} * .9f));
        };
        auto print = [=](float x, float y) {
            // x: depth of the rut, y: raised lug imprint inside it
            Vec2 out{};
            for (auto &r : ruts) {
                float across = (y - r.y) / (r.width * .5f);
                float along =
                    smoothstep(r.x0 - .5f, r.x0 + .3f, x) * (1 - smoothstep(r.x1 - .1f, r.x1 + .1f, x));
                float in = along * (1 - smoothstep(.86f, 1.12f, std::abs(across)));
                float phase = (x + std::abs(across) * r.width * .5f) / r.pitch + (across > 0 ? .5f : 0.f);
                float bar = smoothstep(.12f, .3f, std::abs(phase - std::round(phase)));
                out.x = std::max(out.x, in);
                out.y = std::max(out.y, in * bar * (.6f + .8f * value_noise(offset + Vec3{x, y, 2} * 1.6f)));
            }
            return out;
        };
        auto height = [=](float x, float y) {
            Vec3 p = offset + Vec3{x, y, 0};
            Vec2 t = print(x, y);
            float loose =
                .017f * fbm(p * 1.3f, 3) + .011f * gradient_noise(p * 6.7f) + .006f * gradient_noise(p * 17);
            return lerpf(-.09f, .006f + loose * (1 - .7f * t.x) - .021f * t.x + .024f * t.y, edge(x, y));
        };
        auto &m = asset.meshes.emplace_back();
        m.name = "Compacted soil and tread prints";
        m.default_part = ground;
        m.default_material = mat;
        int nx = int(2 * rx / step), ny = int(2 * ry / step);
        for (int j = 0; j <= ny; j++)
            for (int i = 0; i <= nx; i++) {
                float x = rx * (2.f * i / nx - 1), y = ry * (2.f * j / ny - 1), e = edge(x, y);
                Vec3 p{x, y, height(x, y)}, q = offset + p;
                uint32_t a = m.positions.size(), b = a + 1, d = a + nx + 1, c = d + 1;
                m.positions.push_back(p);
                m.uvs.push_back({x, y});
                if (i < nx && j < ny && e > 0)
                    m.indices.insert(m.indices.end(), {a, b, c, a, c, d});
                Vec2 t = print(x, y);
                float pale = .3f * fbm(q * .8f, 3) + .13f * gradient_noise(q * 5) + .17f * t.y - .2f * t.x;
                Vec3 rgb = lerp(field, tone,
                                smoothstep(.45f, 1, edge(x, y, .52f) + .4f * gradient_noise(q * 1.7f))) *
                           (1 + clampf(pale, -.5f, .5f));
                extra(p, rgb);
                float white = snow * smoothstep(-.2f, .25f, gradient_noise(q * 2.3f) + 1.2f * snow - .6f) *
                              (1 - .6f * t.x);
                m.vertex_albedo.emplace_back(lerp(rgb, {.8, .84, .89}, white),
                                             lerpf(.06f + 1.05f * rgb.x, .72f, white));
            }
        CutoutVolume pad;
        pad.half_extents = {rx * .87f, ry * .87f, .2f};
        pad.target_z = -.014f;
        pad.blend_width = 2.6f;
        pad.surface_material = native;
        asset.cutouts.push_back(pad);
        auto &hint = asset.terrain_hint;
        hint.ground_material = hint.accent_material = native;
        hint.slope_deg = .6f;
        hint.relief_amplitude = .16f;
        hint.accent_radius = std::max(rx, ry);
        return height;
    }
    // Broken straw, plus weed tufts toward the untrafficked rim.
    template <class F> void litter(float rx, float ry, F height, int straws, int tufts) {
        CurveSet straw, weeds;
        straw.name = "Chopped straw";
        weeds.name = "Trackside weeds";
        straw.material = mat_id(B::DryGrass);
        weeds.material = mat_id(env.season > .15f && env.season < .7f ? B::LiveGrass : B::DryGrass);
        straw.part = weeds.part = ground;
        for (int i = 0; i < straws; i++) {
            Rng rng(seed.child("straw", i));
            Vec2 d = rng.disk();
            float x = d.x * rx * .97f, y = d.y * ry * .97f;
            if (gradient_noise({x * .9f, y * .9f, 4}) + rng.range(-.35f, .3f) < 0)
                continue;
            float len = rng.range(.03f, .17f), turn = rng.range(0, kTwoPi), tilt = rng.range(-.02f, .035f);
            Vec3 dir{std::cos(turn), std::sin(turn), 0}, p{x, y, 0};
            Vec3 q = p + dir * len, mid = p + dir * (len * .5f);
            p.z = height(p.x, p.y) + .003f;
            q.z = height(q.x, q.y) + .004f + std::max(0.f, tilt);
            mid.z = std::max(height(mid.x, mid.y) + .003f, (p.z + q.z) * .5f + .003f);
            float r = rng.range(.0011f, .0026f);
            float shade = rng.range(-.8f, .7f);
            straw.add_strand({p, mid, q}, {r, r, r * .7f}, shade);
        }
        for (int i = 0; i < tufts; i++) {
            Rng rng(seed.child("weed", i));
            float t = rng.range(0, kTwoPi), k = rng.range(.76f, .97f);
            float c = std::cos(t), s = std::sin(t),
                  reach = std::pow(std::pow(std::abs(c), 4.f) + std::pow(std::abs(s), 4.f), -.25f);
            Vec3 root{c * reach * k * rx, s * reach * k * ry, 0};
            int blades = rng.range_int(14, 34);
            float size = rng.range(.05f, .19f);
            for (int j = 0; j < blades; j++) {
                Vec2 d = rng.disk();
                Vec3 p = root + Vec3{d.x, d.y, 0} * .055f;
                p.z = height(p.x, p.y) - .012f;
                float tall = size * rng.range(.5f, 1.25f);
                float shade = rng.range(-.8f, .8f);
                Vec3 lean = Vec3{d.x * .7f + .12f, d.y * .7f, 0} * tall;
                float r = rng.range(.0012f, .0027f);
                weeds.add_strand({p, p + lean * .3f + Z * (tall * .62f), p + lean + Z * (tall * .9f)},
                                 {r, r * .8f, .0002f}, shade);
            }
        }
        if (!straw.empty())
            asset.curves.push_back(std::move(straw));
        if (!weeds.empty())
            asset.curves.push_back(std::move(weeds));
    }
    // Single-stroke model number cut from vinyl, reading along `right`.
    void numeral(Assembly a, const std::string &text, Vec3 p, Vec3 right, Vec3 up, float h, Mat mat) {
        static const std::map<char, Outline> glyphs{
            {'0',
             {{.1f, 0}, {.5f, 0}, {.6f, .1f}, {.6f, .9f}, {.5f, 1}, {.1f, 1}, {0, .9f}, {0, .1f}, {.1f, 0}}},
            {'1', {{.12f, .8f}, {.35f, 1}, {.35f, 0}}},
            {'2', {{0, .85f}, {.12f, 1}, {.5f, 1}, {.6f, .88f}, {.6f, .62f}, {0, 0}, {.62f, 0}}},
            {'4', {{.45f, 0}, {.45f, 1}, {0, .3f}, {.65f, .3f}}},
            {'5',
             {{.58f, 1},
              {.05f, 1},
              {0, .55f},
              {.48f, .55f},
              {.6f, .44f},
              {.6f, .1f},
              {.5f, 0},
              {.08f, 0},
              {0, .1f}}},
            {'7', {{0, 1}, {.62f, 1}, {.2f, 0}}},
            {'8',
             {{.1f, .53f},
              {0, .62f},
              {0, .9f},
              {.1f, 1},
              {.5f, 1},
              {.6f, .9f},
              {.6f, .62f},
              {.5f, .53f},
              {.1f, .53f},
              {0, .43f},
              {0, .1f},
              {.1f, 0},
              {.5f, 0},
              {.6f, .1f},
              {.6f, .43f},
              {.5f, .53f}}}};
        Vec3 n = normalize(cross(right, up));
        for (char c : text) {
            auto it = glyphs.find(c);
            if (it == glyphs.end())
                continue;
            auto point = [&](Vec2 q) { return p + right * (h * (q.x + .14f * q.y)) + up * (h * q.y); };
            for (size_t i = 0; i + 1 < it->second.size(); i++) {
                Vec3 q0 = point(it->second[i]), q1 = point(it->second[i + 1]),
                     d = normalize(q1 - q0) * (.055f * h);
                a.beam(q0 - d, q1 + d, .13f * h, .002f, mat, n, .0005f);
            }
            p += right * (h * .84f);
        }
    }
};

// Variable-chamber round baler, drawbar toward +X, bale discharged at -X.
struct Baler : Machine {
    PartId shellPart = asset.register_part("Bale chamber and tailgate", "vehicle.body");
    PartId beltPart = asset.register_part("Forming belts and rollers", "vehicle.conveyor");
    PartId framePart = asset.register_part("Main frame and axle", "vehicle.chassis");
    PartId pickupPart = asset.register_part("Spring-tine pickup", "vehicle.implement.pickup");
    PartId hitchPart = asset.register_part("Drawbar and driveline", "vehicle.hitch");
    PartId lampPart = asset.register_part("Lighting", "vehicle.lamp");
    PartId tirePart = asset.register_part("Flotation tires", "vehicle.tire");
    PartId rimPart = asset.register_part("Disc wheels", "vehicle.wheel");
    PartId balePart = asset.register_part("Round hay bale", "cargo.hay");
    bool scarlet = params.get_string("paint_preset", "green") == "red";
    Mat paint = sprayPaint("baler_enamel", scarlet ? Vec3{.25, .005, .005} : Vec3{.02, .115, .022});
    Mat accent = sprayPaint("wheel_enamel", scarlet ? Vec3{.5, .47, .4} : Vec3{.62, .37, .014}, .4f);
    Mat guard = finish("driveline_guard", {.6, .4, .02}, .55f, .48f);
    Mat belt = finish("forming_belt", {.026, .025, .024}, .06f, .78f);
    float axleX = -.42f, wheelY = 1.08f, half = .8f;
    Tire tire{.59f, .5f, .27f, .558f, 19, .026f, .42f};

    // Chamber side profile. The split between the fixed front and the
    // tailgate runs from the overhead pivot down to the floor.
    Outline gateLine{{-.46f, 2.78f}, {-.95f, 2.72f}, {-1.5f, 2.43f}, {-1.88f, 1.93f},
                     {-1.96f, 1.4f}, {-1.78f, .92f}, {-1.4f, .64f},  {-.62f, .52f}};
    Outline frontLine{{-.42f, 2.78f}, {.08f, 2.72f}, {.52f, 2.4f}, {.8f, 1.95f},
                      {.92f, 1.5f},   {.86f, 1.12f}, {.62f, .9f}};

    Outline sampled(const Outline &line, int n, float grow = 0) const {
        Outline o;
        for (int i = 0; i <= n; i++) {
            Vec2 p = spline(line, float(i) / n), c{-.52f, 1.62f}, d = p - c;
            o.push_back(p + d * (grow / std::max(.1f, length(d))));
        }
        return o;
    }
    void chamber() {
        auto a = group("Bale chamber shell", shellPart);
        Vec3 core{-.52f, 0, 1.6f};
        for (float s : sides) {
            auto f = a.mirrored(s);
            Outline gate = sampled(gateLine, 26), front = sampled(frontLine, 22);
            front.push_back({.1f, .62f});
            front.push_back({-.58f, .52f});
            f.plate(gate, half - .035f, half, paint, .006f);
            f.plate(front, half - .035f, half, paint, .006f);
            // Folded rim and pressed stiffeners on each side sheet.
            for (auto *line : {&gateLine, &frontLine})
                f.tube(
                    40, .024f, paint,
                    [&](float t) {
                        Vec2 p = spline(*line, t);
                        return Vec3{p.x, half + .012f, p.y};
                    },
                    8);
            f.beam({-.49f, half + .012f, .56f}, {-.445f, half + .012f, 2.76f}, .05f, .05f, paint, X);
            f.beam({-.385f, half + .012f, .66f}, {-.4f, half + .012f, 2.74f}, .05f, .05f, paint, X);
            for (Vec2 e : {Vec2{-1.78f, 1.95f}, Vec2{-1.9f, 1.4f}, Vec2{-1.45f, .74f}})
                f.beam({-.62f, half + .01f, 1.62f}, {e.x, half + .01f, e.y}, .035f, .06f, paint, Y);
            f.lathe({-.62f, half, 1.62f}, Y,
                    {{.17f, 0}, {.17f, .025f}, {.1f, .035f}, {.08f, .07f}, {0, .072f}}, black, 32);

            // Hinged moulded shield covering the chain drives.
            auto door = [&](float u, float v, float off) {
                float x = lerpf(-.34f, .8f - .5f * std::pow(v, 3.f), u), z = lerpf(1.05f, 2.36f, v);
                float e = std::max(std::abs(2 * u - 1), std::abs(2 * v - 1));
                float dish = .19f * std::pow(1 - std::pow(e, 5.f), .5f) + .018f * bell((v - .36f) / .05f);
                return Vec3{x, half + .02f + dish + off, z};
            };
            f.patch(36, 34, paint, [&](float u, float v) { return door(u, v, 0); }, core);
            f.patch(
                30, 5, black, [&](float u, float v) { return door(.09f + .82f * u, .6f + .12f * v, .003f); },
                core);
            f.patch(
                30, 1, accent,
                [&](float u, float v) { return door(.09f + .82f * u, .735f + .016f * v, .003f); }, core);
            Vec3 text = door(s > 0 ? .72f : .3f, .625f, .006f);
            numeral(f, params.get_string("model", "572"), text, X * -s, Z, .1f, accent);
            for (int i = 0; i < 7; i++)
                f.beam(door(.2f, .15f + .03f * i, .002f), door(.62f, .15f + .03f * i, .002f), .014f, .016f,
                       black, Y);
            f.oval(door(.88f, .45f, .01f), {.03f, .016f, .055f}, plastic, .5f, 14);
            for (float v : {.07f, .93f})
                f.box(door(.04f, v, .01f), {.05f, .03f, .08f}, black, .008f);

            // Tailgate cylinder and overhead pivot.
            Vec3 low{-.2f, half + .075f, .72f}, top{-1.12f, half + .075f, 2.18f};
            f.rod(low, lerp(low, top, .58f), .042f, black, 18);
            f.rod(lerp(low, top, .58f), top, .024f, chrome, 14);
            for (Vec3 p : {low, top})
                f.lathe(p - Y * .06f, Y, {{0, 0}, {.05f, 0}, {.05f, .1f}, {.03f, .11f}, {0, .11f}}, steel,
                        20);
            f.lathe({-.44f, half - .02f, 2.74f}, Y, {{.075f, 0}, {.075f, .09f}, {.035f, .1f}, {0, .1f}},
                    black, 28);
            f.hose({low + Vec3{.04f, .02f, .07f},
                    {.05f, half + .06f, .95f},
                    {.4f, half + .02f, .92f},
                    {.75f, half - .08f, .98f}},
                   .012f, rubber);
            f.bolts({{-1.7f, half, 2.04f},
                     {-1.82f, half, 1.62f},
                     {-1.76f, half, 1.1f},
                     {-1.2f, half, .68f},
                     {-.8f, half, 2.64f},
                     {-1.25f, half, 2.48f},
                     {-.05f, half, 2.62f},
                     {.26f, half, 2.5f}},
                    Y, .012f, steel);
            // Bale monitor arrow and scale.
            f.beam({-.1f, half + .02f, 2.5f}, {.24f, half + .02f, 2.44f}, .01f, .03f, accent, Y);
        }
        // Wrapper sheets leave the forming belts exposed top and rear.
        auto wrap = [&](const Outline &line, float t0, float t1, Mat mat, float inset) {
            a.patch(
                24, 14, mat,
                [&](float u, float v) {
                    Vec2 p = spline(line, lerpf(t0, t1, u)), c{-.52f, 1.62f}, d = p - c;
                    p = p - d * (inset / length(d));
                    return Vec3{p.x, (half - .03f) * (2 * v - 1), p.y};
                },
                core);
        };
        wrap(gateLine, .0f, .2f, paint, .012f);
        wrap(gateLine, .5f, .66f, paint, .012f);
        wrap(gateLine, .86f, 1, paint, .012f);
        wrap(frontLine, .0f, .17f, paint, .012f);
        for (const Outline *line : {&gateLine, &frontLine})
            for (float t : {.07f, .33f, .62f, .9f}) {
                Vec2 p = spline(*line, t);
                a.beam({p.x, -half, p.y}, {p.x, half, p.y}, .07f, .07f, paint);
            }
        auto b = a.as(beltPart);
        for (const Outline *line : {&gateLine, &frontLine})
            for (float t : {.24f, .46f, .72f}) {
                Vec2 p = spline(*line, t), d = p - Vec2{-.52f, 1.62f};
                p = p - d * (.13f / length(d));
                b.rod({p.x, -half + .02f, p.y}, {p.x, half - .02f, p.y}, .055f, steel, 24);
            }
        for (int i = 0; i < 8; i++) {
            Rng rng(seed.child("belt", i));
            float y = (i - 3.5f) * .19f + rng.range(-.006f, .006f), slack = rng.range(.0f, .012f);
            for (const Outline *line : {&gateLine, &frontLine})
                b.patch(
                    120, 4, belt,
                    [&](float u, float v) {
                        Vec2 p = spline(*line, u), d = p - Vec2{-.52f, 1.62f};
                        p = p - d * ((.062f + slack) / length(d));
                        return Vec3{p.x, y + .083f * (2 * v - 1), p.y};
                    },
                    core);
        }
        // Net-wrap magazine and controller box across the front.
        a.oval({.88f, 0, 1.72f}, {.2f, half - .05f, .2f}, paint, .35f, 40);
        a.box({1.085f, 0, 1.72f}, {.02f, 1.25f, .24f}, black, .006f);
        a.beam({.7f, -half, 1.42f}, {.7f, half, 1.42f}, .09f, .09f, paint);
        a.rail({{1.f, -.6f, 1.93f}, {1.04f, -.6f, 2.08f}, {1.04f, .6f, 2.08f}, {1.f, .6f, 1.93f}}, .013f,
               black);
        a.box({.98f, .52f, 1.35f}, {.12f, .3f, .24f}, plastic, .02f);
        // Rear light bar on the tailgate.
        a.beam({-1.98f, -.82f, 1.06f}, {-1.98f, .82f, 1.06f}, .05f, .12f, black);
        auto l = a.as(lampPart);
        for (float s : sides) {
            l.box({-2.02f, s * .7f, 1.06f}, {.04f, .22f, .11f}, plastic, .01f);
            l.box({-2.045f, s * .75f, 1.06f}, {.015f, .1f, .08f}, red, .006f);
            l.box({-2.045f, s * .645f, 1.06f}, {.015f, .09f, .08f}, amber, .006f);
        }
        triangle(a, {-2.0f, 0, 1.13f}, .34f);
    }

    void pickup() {
        auto a = group("Camless tine pickup", pickupPart);
        Vec3 hub{.72f, 0, .42f};
        float w = .93f;
        a.rod(hub - Y * w, hub + Y * w, .055f, black, 20);
        Mat tine = finish("spring_steel", {.2, .19, .175}, .22f, .4f, .6f);
        for (int i = 0; i < 5; i++) {
            float t = kTwoPi * i / 5 + .3f;
            Vec3 d{std::cos(t), 0, std::sin(t)}, e{-d.z, 0, d.x}, c = hub + d * .16f;
            a.rod(c - Y * w, c + Y * w, .017f, black, 10);
            for (int k = 0; k < 28; k++) {
                float y = -w + .035f + k * (2 * w - .07f) / 27;
                Rng rng(seed.child("tine", i * 100 + k));
                float bend = rng.range(-.012f, .012f);
                // Coil wound on the bar, leg swept back against rotation.
                a.lathe(c + Y * (y - .014f), Y, {{.024f, 0}, {.03f, .008f}, {.03f, .02f}, {.024f, .028f}},
                        tine, 10);
                a.rail({c + d * .02f + Y * y, c + d * .12f + e * .012f + Y * y,
                        c + d * .185f + e * .045f + Y * (y + bend)},
                       .0032f, tine, 5);
            }
        }
        // Stripper bands arch over the reel between tine rows.
        for (int k = 0; k <= 28; k++) {
            float y = -w + .002f + k * (2 * w - .004f) / 28;
            a.patch(
                18, 2, k % 7 ? steel : paint,
                [&](float u, float v) {
                    float t = lerpf(-.95f, kPi * .93f, u), r = .272f;
                    return hub + Vec3{r * std::cos(t), y + (v - .5f) * .034f, r * std::sin(t) + .02f * u};
                },
                hub);
        }
        for (float s : sides) {
            auto f = a.mirrored(s);
            Outline cheek;
            for (int i = 0; i < 22; i++) {
                float t = kTwoPi * i / 22;
                cheek.push_back({hub.x + .3f * std::cos(t) - (std::cos(t) < 0 ? .1f * -std::cos(t) : 0),
                                 hub.z + .3f * std::sin(t) * (std::sin(t) < 0 ? .88f : 1.f)});
            }
            f.plate(cheek, w + .005f, w + .03f, paint, .005f);
            f.lathe(hub + Y * (w + .03f), Y, {{.1f, 0}, {.1f, .05f}, {.05f, .06f}, {0, .06f}}, black, 28);
            // Castoring gauge wheel.
            Vec3 g{.5f, w + .17f, .165f};
            f.lathe(g - Y * .05f, Y,
                    {{.09f, .0f},
                     {.15f, .0f},
                     {.175f, .02f},
                     {.175f, .08f},
                     {.15f, .1f},
                     {.09f, .1f},
                     {.08f, .06f},
                     {.03f, .06f},
                     {.03f, .11f},
                     {0, .11f}},
                    rubber, 36);
            f.beam(g + Y * -.09f, {.62f, w + .08f, .62f}, .03f, .05f, black, X);
            f.rod({.62f, w + .08f, .62f}, {.62f, w - .1f, .7f}, .022f, black);
        }
        // Windguard rake steadies light crop ahead of the tines.
        a.rod({1.12f, -w, .7f}, {1.12f, w, .7f}, .024f, black, 12);
        for (float s : sides)
            a.beam({1.12f, s * w, .7f}, {.62f, s * w, .82f}, .02f, .05f, black);
        for (int k = 0; k < 20; k++) {
            float y = -w + .05f + k * (2 * w - .1f) / 19;
            a.hose({{1.12f, y, .7f}, {1.02f, y, .77f}, {.82f, y, .76f}, {.6f, y, .74f}}, .006f, tine, 6);
        }
    }

    void frame() {
        auto a = group("Axle and chassis", framePart);
        a.beam({axleX, -1.0f, tire.load}, {axleX, 1.0f, tire.load}, .12f, .12f, black);
        for (float s : sides) {
            auto f = a.mirrored(s);
            f.plate({{axleX - .22f, .52f},
                     {axleX - .1f, .46f},
                     {axleX + .1f, .46f},
                     {.5f, .7f},
                     {.9f, .84f},
                     {.9f, .98f},
                     {.4f, .9f},
                     {axleX - .22f, .8f}},
                    .7f, .765f, black, .008f);
            f.lathe({axleX, .84f, tire.load}, Y, {{.09f, 0}, {.1f, .02f}, {.1f, .16f}, {.06f, .18f}}, black,
                    24);
            f.box({axleX, .9f, 1.21f}, {1.2f, .4f, .025f}, black, .01f);
            f.beam({axleX, .78f, 1.18f}, {axleX, 1.05f, 1.2f}, .3f, .03f, black);
        }
        // Bale ramp folds out behind the chamber.
        for (float y : {-.55f, -.18f, .18f, .55f})
            a.beam({-1.05f, y, .5f}, {-2.22f, y, .17f}, .035f, .045f, black);
        a.rod({-2.22f, -.62f, .17f}, {-2.22f, .62f, .17f}, .026f, black);
        a.rod({-1.6f, -.62f, .345f}, {-1.6f, .62f, .345f}, .02f, black);
        a.box({-.55f, 0, .55f}, {1.1f, 1.4f, .06f}, black, .01f);
    }

    void drawbar() {
        auto a = group("Drawbar, driveline and services", hitchPart);
        Vec3 eye{2.6f, 0, .52f};
        for (float s : sides) {
            a.beam({.82f, s * .56f, .9f}, {1.86f, s * .1f, .66f}, .08f, .13f, paint, Z, .012f);
            a.beam({1.5f, s * .055f, .68f}, {2.46f, s * .055f, .53f}, .05f, .12f, paint, Z, .01f);
        }
        a.beam({1.15f, -.42f, .82f}, {1.15f, .42f, .82f}, .1f, .1f, paint);
        a.box({1.72f, 0, .7f}, {.34f, .26f, .025f}, paint, .006f);
        for (float z : {-.04f, .05f})
            a.plate({{2.4f, .515f + z}, {2.66f, .505f + z}, {2.66f, .53f + z}, {2.4f, .54f + z}}, -.055f,
                    .055f, steel);
        a.rod(eye + Vec3{-.02f, 0, -.09f}, eye + Vec3{-.02f, 0, .16f}, .017f, steel);
        a.lathe(eye + Vec3{-.02f, 0, .12f}, Z, {{.017f, 0}, {.04f, .005f}, {.04f, .02f}, {0, .025f}}, steel,
                16);
        // Gearbox and guarded telescoping shaft held in a rest bracket.
        a.box({.98f, 0, 1.06f}, {.26f, .3f, .3f}, iron, .04f);
        a.lathe({1.1f, 0, 1.06f}, X, {{.1f, 0}, {.1f, .04f}, {.04f, .05f}, {.04f, .1f}}, black, 24);
        Vec3 p{1.2f, 0, 1.06f}, q{2.42f, .03f, .87f};
        auto shaft = normalize(q - p);
        a.lathe(p, shaft,
                {{.045f, -.03f}, {.115f, .02f}, {.12f, .14f}, {.06f, .2f}, {.052f, .22f}, {.052f, .72f}},
                guard, 28);
        a.lathe(p + shaft * .7f, shaft,
                {{.052f, 0}, {.062f, .0f}, {.062f, .36f}, {.075f, .38f}, {.115f, .44f}, {.12f, .5f}}, guard,
                28);
        for (float t : {.28f, .34f, .4f, .46f})
            a.lathe(p + shaft * t, shaft, {{.052f, 0}, {.056f, .004f}, {.052f, .008f}}, guard, 24);
        for (Vec3 c : {p + shaft * .05f, p + shaft * 1.16f}) {
            a.box(c, {.05f, .1f, .035f}, steel, .008f);
            a.box(c + shaft * .035f, {.05f, .035f, .1f}, steel, .008f);
        }
        a.rod(p + shaft * 1.18f, p + shaft * 1.3f, .034f, steel, 18);
        a.rail({{2.24f, 0, .58f}, {2.24f, 0, .78f}}, .014f, black);
        a.tube(14, .011f, black, [&](float t) {
            float w = kPi * (1 + t);
            return Vec3{2.24f, .075f * std::cos(w), .855f + .075f * std::sin(w)};
        });
        // Parking jack.
        a.rod({1.98f, .17f, .02f}, {1.98f, .17f, .5f}, .027f, steel, 16);
        a.rod({1.98f, .17f, .42f}, {1.98f, .17f, .98f}, .037f, black, 16);
        a.box({1.98f, .17f, .008f}, {.22f, .2f, .018f}, steel, .004f);
        a.rail({{1.98f, .17f, .93f}, {2.12f, .17f, .93f}, {2.12f, .17f, 1.03f}}, .009f, steel, 8);
        a.box({1.98f, .1f, .62f}, {.08f, .08f, .08f}, black);
        // Service lines looped over the tongue and parked in a holder.
        a.rail({{1.62f, -.1f, .74f}, {1.62f, -.1f, 1.18f}}, .013f, black);
        for (int i = 0; i < 4; i++) {
            float y = -.17f + .045f * i;
            a.hose({{.82f, y - .1f, 1.02f},
                    {1.15f, y - .05f, .92f - .01f * i},
                    {1.45f, y, .98f},
                    {1.62f, y, 1.2f},
                    {1.86f, y - .02f, 1.18f - .02f * i},
                    {2.08f, y - .03f, .97f - .03f * i}},
                   i == 3 ? .008f : .011f, rubber);
            a.lathe({2.08f, y - .03f, .97f - .03f * i}, normalize(Vec3{.5f, 0, -.7f}),
                    {{.013f, 0}, {.018f, .0f}, {.018f, .05f}, {.011f, .055f}, {.011f, .09f}, {0, .09f}},
                    i % 2 ? red : steel, 14);
        }
        for (int i = 0; i < 15; i++) {
            float t = i / 14.f;
            Vec3 c = lerp(Vec3{1.85f, -.11f, .6f}, Vec3{2.5f, -.09f, .5f}, t) -
                     Z * (.24f * 4 * t * (1 - t) - .02f);
            Vec3 d = normalize(Vec3{.65f, .02f, -.1f - .96f * (1 - 2 * t)}),
                 n = i % 2 ? Y : normalize(cross(d, Y));
            a.tube(
                14, .0045f, steel,
                [&](float u) {
                    return c + d * (.034f * std::cos(u * kTwoPi)) + n * (.017f * std::sin(u * kTwoPi));
                },
                5);
        }
    }

    void bale() {
        auto a = group("Net and twine wrapped round bale", balePart);
        Mat hay = [&] {
            auto m = asset.custom_materials.get(mat_id(B::PineDuffLitter));
            m.name = "cured_meadow_hay";
            m.reflectance = Spectrum12::from_rgb_and_nir({.36f, .245f, .083f}, .5f);
            m.weathering_tint = {.2f, .16f, .1f};
            m.bump_scale = 48;
            m.bump_strength = .55f;
            return asset.custom_materials.register_material(m);
        }();
        spotless.push_back(hay);
        Mat twine = finish("sisal_twine", {.5, .4, .21}, .55f, .85f);
        spotless.push_back(twine);
        const float r = .77f, w = .62f;
        float yaw = deg_to_rad(params.get_float("bale_yaw_deg", 24));
        auto b = a.local(at({-3.05f, 1.62f, r - .035f}) * Mat4::rotation_z(yaw));
        Vec3 off = Rng(seed.child("bale")).unit_sphere() * 13;
        // Weight settles the bale; twine bites into the crown every few cm.
        auto settle = [&](Vec3 p) {
            p.z = std::max(p.z, -r + .045f + .01f * std::sin(p.y * 9));
            p.x *= 1 + .035f * bell((p.z + r) / .3f);
            return p;
        };
        auto drum = [&](float t, float y, float lift) {
            float e = std::abs(y) / w, k = r - .055f * std::pow(e, 9.f);
            Vec3 d{std::cos(t), 0, std::sin(t)}, q = off + d * 2 + Y * y;
            k += .017f * fbm(q * 2.2f, 3) + .009f * gradient_noise(q * Vec3{4, 26, 4}) +
                 .006f * gradient_noise(q * 31) - .007f * bell((y / .078f - std::round(y / .078f)) * 6);
            return settle(d * (k + lift) + Y * y);
        };
        b.patch(200, 72, hay, [&](float u, float v) { return drum(u * kTwoPi, w * (2 * v - 1), 0); });
        for (float s : sides)
            b.patch(160, 26, hay, [&](float u, float v) {
                float t = u * kTwoPi, k = v * (r - .055f);
                float coil = std::sin(k * 74 - t) * .5f + .5f;
                Vec3 d{std::cos(t), 0, std::sin(t)}, q = off + d * k * 3 + Y * s;
                float y = w + .035f * (1 - sq(v)) - .02f * std::pow(v, 12.f) + .012f * coil +
                          .022f * fbm(q * 3, 3) + .01f * gradient_noise(q * 19);
                return settle(d * k + Y * (s * y));
            });
        for (int i = -7; i <= 7; i++)
            b.tube(
                110, .0028f, twine,
                [&](float u) { return drum(u * kTwoPi, i * .078f + .02f * (u - .5f), .004f); }, 5);
        // Loose stems give the silhouette its frayed edge.
        CurveSet fuzz;
        fuzz.name = "Loose hay stems";
        fuzz.material = mat_id(B::DryGrass);
        fuzz.part = balePart;
        Mat4 place = b.frame;
        for (int i = 0; i < 15000; i++) {
            Rng rng(seed.child("stem", i));
            float t = rng.range(0, kTwoPi), len = rng.range(.03f, .15f), lift = rng.range(.002f, .02f),
                  slip = rng.range(-.6f, .6f);
            float shade = rng.range(-.9f, .6f), width = rng.range(.0007f, .0019f);
            Vec3 p, q, m;
            if (i % 5 < 3) {
                float y = rng.range(-w, w);
                p = drum(t, y, .001f);
                q = drum(t + len / r, clampf(y + slip * len, -w, w), lift);
                m = drum(t + .5f * len / r, clampf(y + .5f * slip * len, -w, w), lift * .7f + .002f);
            } else {
                float s = i % 2 ? 1.f : -1.f, k = r * std::sqrt(rng.uniform()) * .95f,
                      turn = len / std::max(.12f, k);
                auto face = [&](float a, float c, float up) {
                    return settle(Vec3{c * std::cos(a), s * (w + .035f * (1 - sq(c / r)) + .012f + up),
                                       c * std::sin(a)});
                };
                p = face(t, k, 0);
                q = face(t + turn, std::min(r, k + slip * .05f), lift * 1.3f);
                m = face(t + turn * .5f, k + slip * .025f, lift);
            }
            fuzz.add_strand({place.transform_point(p), place.transform_point(m), place.transform_point(q)},
                            {width, width, width * .5f}, shade);
        }
        asset.curves.push_back(std::move(fuzz));
    }

    void build() {
        chamber();
        pickup();
        frame();
        drawbar();
        if (params.get_float("bale", 1) > 0)
            bale();
        std::vector<Mat4> wheels;
        for (float s : sides)
            wheels.push_back(at({axleX, s * wheelY, tire.load - .008f}) * Mat4::scale({1, s, 1}));
        mount(wheel(tire, accent, black, tirePart, rimPart), wheels);
        std::vector<Rut> ruts;
        for (float s : sides)
            ruts.push_back({s * wheelY, tire.width, -9, axleX, kTwoPi * tire.radius / tire.lugs});
        float rx = 4.6f, ry = 3.05f;
        auto height = soil(rx, ry, ruts, {.142, .108, .062}, .05f, [&](Vec3 p, Vec3 &rgb) {
            float shed = .4f * bell(p.y / 1.1f) + .5f * bell((p.x + 3) / 1.2f) * bell((p.y - 1.6f) / .9f);
            rgb = lerp(rgb, {.27, .2, .09}, .6f * saturate(shed * (.9f + 1.4f * gradient_noise(p * 5))));
        });
        litter(rx, ry, height, 15000, 60);
        aftermath(rx, ry, height);
        asset.terrain_hint.preferred_target_z = 1.25f;
        asset.terrain_hint.preferred_camera_dist = 9;
        asset.terrain_hint.grass_density = 1.6f;
        asset.estimated_mass_kg = 2950 + (params.get_float("bale", 1) > 0 ? 420 : 0);
        weather();
    }
    // Close-mown hay meadow, thinner in the wheel lanes.
    template <class F> void aftermath(float rx, float ry, F height) {
        bool growing = env.season > .15f && env.season < .8f;
        CurveSet live, dry;
        live.name = "Regrowing meadow";
        dry.name = "Cut stems";
        live.material = mat_id(growing ? B::LiveGrass : B::DryGrass);
        dry.material = mat_id(B::DryGrass);
        live.part = dry.part = ground;
        for (int i = 0; i < 6200; i++) {
            Rng rng(seed.child("sward", i));
            float x = rng.range(-rx, rx), y = rng.range(-ry, ry);
            float edge = std::pow(std::pow(std::abs(x) / rx, 4.f) + std::pow(std::abs(y) / ry, 4.f), .25f);
            bool lane = x < axleX && std::abs(std::abs(y) - wheelY) < tire.width * .5f;
            if (edge > .99f || rng.chance(lane ? .85f : .2f) ||
                gradient_noise({x * 1.1f, y * 1.1f, 7}) < rng.range(-.55f, .1f))
                continue;
            float size = rng.range(.03f, .085f);
            for (int k = 0; k < 7; k++) {
                Vec2 d = rng.disk();
                Vec3 p{x + d.x * .035f, y + d.y * .035f, 0};
                p.z = height(p.x, p.y) - .01f;
                float tall = size * rng.range(.6f, 1.2f), r = rng.range(.0011f, .0023f),
                      shade = rng.range(-.8f, .8f);
                Vec3 lean = Vec3{d.x, d.y, 0} * (tall * .7f);
                (rng.chance(.55f) ? live : dry)
                    .add_strand({p, p + lean * .35f + Z * (tall * .6f), p + lean + Z * tall},
                                {r, r * .8f, r * .3f}, shade);
            }
        }
        if (!live.empty())
            asset.curves.push_back(std::move(live));
        if (!dry.empty())
            asset.curves.push_back(std::move(dry));
    }
};

bool generate(Seed seed, const AssetParams &params, const EnvState &env, AssetGeometry &asset) {
    asset = {};
    asset.asset_name = "round_hay_baler";
    asset.category = "vehicle.agricultural";
    Baler{{asset, seed, env, params}}.build();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("round_hay_baler", "vehicle.agricultural",
                    "Towed large round hay baler with spring-tine pickup, hinged tailgate and a discharged "
                    "twine-wrapped bale",
                    generate)
