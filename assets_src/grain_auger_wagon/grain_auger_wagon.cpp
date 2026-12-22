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
    Mat glazing(const char *name, Vec3 rgb, float nir) {
        auto m = asset.custom_materials.get(mat_id(B::ArchitecturalGlass));
        m.name = name;
        m.transmittance = Spectrum12::from_rgb_and_nir(rgb * (1 - .12f * wear) * (1 - .8f * burn), nir);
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
    void beacon(Assembly a, Vec3 p) {
        a.lathe(p, Z, {{.062f, 0}, {.062f, .03f}, {.052f, .036f}}, plastic, 28);
        a.lathe(p, Z, {{.052f, .036f}, {.05f, .115f}, {.041f, .137f}, {.02f, .148f}, {0, .15f}}, amber, 28);
    }
    Mat bulkGrain() {
        auto m = asset.custom_materials.get(mat_id(B::SierraSoil));
        m.name = "bulk_harvested_grain";
        m.reflectance = Spectrum12::from_rgb_and_nir({.45f, .235f, .05f}, .56f);
        m.bump_scale = 130;
        m.bump_strength = .3f;
        m.moisture_darkening = .25f;
        spotless.push_back(asset.custom_materials.register_material(m));
        return spotless.back();
    }
    // Boarding steps between two rails, `down` runs from top to bottom.
    void ladder(Assembly a, Vec3 top, Vec3 down, Vec3 across, int count) {
        Vec3 out = normalize(cross(across, down));
        for (float s : sides)
            a.beam(top + across * s, top + across * s + down, .014f, .055f, black, out);
        for (int i = 0; i < count; i++) {
            Vec3 c = top + down * ((i + .8f) / count);
            a.beam(c - across, c + across, .15f, .02f, black, Z);
            for (int k = -2; k <= 2; k++)
                a.beam(c - across * .92f + X * (.028f * k) + Z * .012f,
                       c + across * .92f + X * (.028f * k) + Z * .012f, .006f, .012f, steel, Z, .001f);
        }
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

// Single-axle grain cart, tongue toward +X, tarp roll on the -Y rim.
struct Wagon : Machine {
    PartId binPart = asset.register_part("Hopper box", "vehicle.hopper");
    PartId windowPart = asset.register_part("Inspection windows", "vehicle.glass");
    PartId grainPart = asset.register_part("Harvested grain", "cargo.grain");
    PartId augerPart = asset.register_part("Corner discharge auger", "vehicle.auger");
    PartId framePart = asset.register_part("Undercarriage", "vehicle.chassis");
    PartId hitchPart = asset.register_part("Tongue and driveline", "vehicle.hitch");
    PartId tarpPart = asset.register_part("Roll tarp", "vehicle.cover");
    PartId lampPart = asset.register_part("Lighting", "vehicle.lamp");
    PartId tirePart = asset.register_part("Flotation tires", "vehicle.tire");
    PartId rimPart = asset.register_part("Disc wheels", "vehicle.wheel");
    std::string scheme = params.get_string("paint_preset", "red");
    Mat paint = sprayPaint("cart_enamel", scheme == "green"  ? Vec3{.02, .115, .022}
                                          : scheme == "blue" ? Vec3{.012, .05, .2}
                                                             : Vec3{.25, .006, .005});
    Mat trim = sprayPaint("rim_enamel", scheme == "green" ? Vec3{.62, .37, .014} : Vec3{.5, .47, .4}, .35f);
    Mat guard = finish("driveline_guard", {.6, .4, .02}, .55f, .48f);
    Mat grain = bulkGrain();
    float axleX = -.72f, wheelY = 1.21f;
    Tire tire{.86f, .76f, .4f, .815f, 20, .044f, .3f};
    float fill = clampf(params.get_float("fill", .9f), 0, 1);

    // Hopper stations from the sump up to the rim: x0, x1, half width, z.
    static constexpr float sections[4][4]{{-1.3f, .95f, .3f, .98f},
                                          {-2.72f, 1.5f, 1.53f, 2.4f},
                                          {-2.92f, 1.66f, 1.58f, 3.02f},
                                          {-2.98f, 1.72f, 1.6f, 3.2f}};
    static Vec3 wall(int k, float u, int level, float t) {
        const float *a = sections[level], *b = sections[level + 1];
        float x0 = lerpf(a[0], b[0], t), x1 = lerpf(a[1], b[1], t), y = lerpf(a[2], b[2], t),
              z = lerpf(a[3], b[3], t);
        // Chamfered corners, following the folded plate of the real box.
        float c = std::min(.2f, y * .3f);
        if (k == 0)
            return {lerpf(x0 + c, x1 - c, u), y, z};
        if (k == 1)
            return {lerpf(x1 - c, x0 + c, u), -y, z};
        if (k == 2)
            return {x1, lerpf(-y + c, y - c, u), z};
        if (k == 3)
            return {x0, lerpf(y - c, -y + c, u), z};
        if (k == 4)
            return lerp(Vec3{x1 - c, y, z}, Vec3{x1, y - c, z}, u);
        if (k == 5)
            return lerp(Vec3{x1, -y + c, z}, Vec3{x1 - c, -y, z}, u);
        if (k == 6)
            return lerp(Vec3{x0 + c, -y, z}, Vec3{x0, -y + c, z}, u);
        return lerp(Vec3{x0, y - c, z}, Vec3{x0 + c, y, z}, u);
    }
    static Vec3 outward(int k) {
        static constexpr float d = .70710678f;
        static constexpr Vec3 n[]{{0, 1, 0}, {0, -1, 0}, {1, 0, 0},   {-1, 0, 0},
                                  {d, d, 0}, {d, -d, 0}, {-d, -d, 0}, {-d, d, 0}};
        return n[k];
    }

    void hopper() {
        auto a = group("Folded steel hopper", binPart);
        Vec3 core{-.6f, 0, 2.3f};
        for (int k = 0; k < 8; k++)
            for (int level = 0; level < 3; level++) {
                // Two sight windows are cut through the upper band.
                bool cut = level == 1 && k == 2;
                int n = k < 4 ? 30 : 3;
                if (!cut) {
                    a.shell(
                        n, level == 0 ? 16 : 8, paint, [&](float u, float v) { return wall(k, u, level, v); },
                        core, .007f);
                    continue;
                }
                auto strip = [&](float u0, float u1, float v0, float v1) {
                    a.shell(
                        8, 5, paint,
                        [&](float u, float v) { return wall(k, lerpf(u0, u1, u), level, lerpf(v0, v1, v)); },
                        core, .007f);
                };
                float edges[]{0, .14f, .42f, .58f, .86f, 1};
                for (int i = 0; i < 5; i++) {
                    bool opening = i == 1 || i == 3;
                    strip(edges[i], edges[i + 1], 0, opening ? .16f : 1);
                    if (!opening)
                        continue;
                    strip(edges[i], edges[i + 1], .84f, 1);
                    auto at = [&](float u, float v) {
                        return wall(k, lerpf(edges[i], edges[i + 1], u), level, lerpf(.16f, .84f, v));
                    };
                    a.as(windowPart)
                        .patch(8, 6, glazing("acrylic_sight_glass", {.8, .82, .78}, .8f), at, core);
                    for (int e = 0; e < 4; e++) {
                        auto side = [&](float t) { return at(e < 2 ? t : e - 2, e < 2 ? e : t) + X * .008f; };
                        a.tube(12, .013f, rubber, side, 7);
                        for (float t : {.1f, .5f, .9f})
                            a.bolts({side(t) + outward(k) * .008f +
                                     (e < 2 ? Z * (e ? .03f : -.03f) : Y * (e == 3 ? .03f : -.03f))},
                                    X, .008f, steel);
                    }
                }
            }
        // Pressed ribs stiffen the vertical band, struts carry the slope.
        for (int k = 0; k < 4; k++) {
            int ribs = k < 2 ? 8 : 4;
            for (int i = 0; i <= ribs; i++) {
                float u = lerpf(.01f, .99f, float(i) / ribs);
                Vec3 n = outward(k);
                a.beam(wall(k, u, 1, .0f) + n * .025f, wall(k, u, 1, 1) + n * .025f, .055f, .05f, paint, n,
                       .012f);
                if (k < 2 || i % 2 == 0)
                    a.beam(wall(k, u, 0, .32f) + n * .02f, wall(k, u, 0, .99f) + n * .025f, .045f, .05f,
                           paint, n, .012f);
            }
        }
        for (int k = 0; k < 8; k++) {
            Vec3 n = outward(k) * .03f;
            a.beam(wall(k, 0, 2, 1) + n, wall(k, 1, 2, 1) + n, .075f, .075f, paint, Z, .014f);
            a.beam(wall(k, 0, 1, 0) + n, wall(k, 1, 1, 0) + n, .06f, .07f, paint, Z, .014f);
        }
        for (float s : sides) {
            auto f = a.mirrored(s);
            f.patch(
                40, 3, trim,
                [&](float u, float v) { return wall(0, u, 1, lerpf(.36f, .62f - .1f * u, v)) + Y * .0535f; },
                core);
            f.box(wall(0, .63f, 1, .5f) + Y * .056f, {1.05f, .008f, .33f}, black, .003f);
            Vec3 text = wall(0, .63f, 1, .5f) + Vec3{s * .4f, .062f, -.1f};
            numeral(f, params.get_string("model", "1050"), text, X * -s, Z, .2f, trim);
            for (float x : {-2.5f, 1.2f})
                f.box(wall(0, x < 0 ? .06f : .94f, 1, .12f) + Y * .056f, {.11f, .006f, .05f},
                      x < 0 ? red : amber, .002f);
        }

        auto g = a.as(grainPart);
        Vec3 off = Rng(seed.child("heap")).unit_sphere() * 7;
        // Combine spout piles two cones that slump at the angle of repose.
        float level = lerpf(2.45f, 3.13f, fill);
        g.patch(
            110, 76, grain,
            [&](float u, float v) {
                float x = lerpf(-2.875f, 1.625f, u), y = lerpf(-1.55f, 1.55f, v);
                float side = std::max(0.f, std::abs(x + .625f) - 2.05f) + std::max(0.f, std::abs(y) - 1.35f);
                if (side > .2f) {
                    float back = (side - .2f) * .5f;
                    x -= std::copysign(back, x + .625f);
                    y -= std::copysign(back, y);
                }
                Vec3 q = off + Vec3{x, y, 0};
                float cone = std::max(.43f - .3f * std::hypot(x - .15f, y * 1.15f),
                                      .37f - .29f * std::hypot(x + 1.55f, y * 1.1f + .1f));
                float z = level + std::max(-.1f, cone) + .025f * fbm(q * 1.8f, 3) +
                          .008f * gradient_noise(q * 8) + .005f * gradient_noise(q * 29);
                return Vec3{x, y, z};
            },
            core - Z);
        // Column of grain pressed against the sight glass.
        g.patch(
            20, 6, grain,
            [&](float u, float v) {
                return wall(2, u, 1, v) - X * .05f +
                       X * (.01f * gradient_noise(off + Vec3{u * 40, v * 12, 0}));
            },
            core);
        for (float x : {-1.4f, .2f})
            a.beam({x, -1.56f, 2.97f}, {x, 1.56f, 2.97f}, .05f, .05f, black);
    }

    void tarp() {
        auto a = group("Rolled tarp and bows", tarpPart);
        Mat vinyl = finish("tarp_vinyl", {.02, .026, .035}, .07f, .5f, 0, .2f);
        Vec3 p{-3.02f, -1.66f, 3.33f}, q{1.78f, -1.66f, 3.33f};
        Vec3 off = Rng(seed.child("tarp")).unit_sphere() * 5;
        a.patch(
            28, 90, vinyl,
            [&](float u, float v) {
                float t = u * kTwoPi,
                      r = .083f + .007f * gradient_noise(off + Vec3{std::cos(t), std::sin(t), v * 26}) +
                          .004f * std::sin(v * 70 + 2 * t);
                return lerp(p, q, v) + Vec3{0, r * std::cos(t), r * std::sin(t) - .014f * std::sin(v * kPi)};
            },
            (p + q) * .5f);
        a.rod(p - X * .06f, q + X * .1f, .024f, steel, 14);
        a.shell(
            60, 3, vinyl,
            [&](float u, float v) {
                return Vec3{lerpf(-2.95f, 1.7f, u), -1.6f - .1f * std::sin(v * kPi), lerpf(3.27f, 3.4f, v)};
            },
            {-.6f, 0, 3}, .003f);
        for (int i = 0; i < 5; i++) {
            float x = -2.75f + 1.06f * i;
            a.tube(
                20, .0135f, steel,
                [&](float t) {
                    return Vec3{x, lerpf(-1.58f, 1.58f, t),
                                3.24f + .29f * std::pow(std::max(0.f, std::sin(t * kPi)), .6f)};
                },
                7);
        }
        for (float x : {-2.4f, -1.1f, .2f, 1.4f})
            a.tube(
                18, .006f, trim,
                [&](float t) {
                    float w = t * kTwoPi;
                    return Vec3{x, -1.66f + .095f * std::cos(w), 3.325f + .095f * std::sin(w)};
                },
                5);
        // Crank handle and swivel at the front bulkhead.
        a.rail({q + X * .1f, q + Vec3{.14f, .1f, -.35f}, q + Vec3{.12f, .3f, -1.05f},
                q + Vec3{.12f, .55f, -1.1f}},
               .014f, steel, 8);
        a.tube(40, .012f, black, [&](float t) { return Vec3{lerpf(-2.95f, 1.7f, t), 1.69f, 3.23f}; }, 6);
    }

    void auger() {
        auto a = group("Corner discharge auger", augerPart);
        // Sump boot, inclined lift tube with a fold joint, and pour spout.
        Vec3 boot{1.62f, 1.02f, .92f}, knee = lerp(boot, Vec3{2.55f, 1.42f, 3.2f}, .52f),
                                       top{2.55f, 1.42f, 3.2f};
        Vec3 dir = normalize(top - boot);
        a.hose({{.45f, .02f, 1.02f}, {.95f, .5f, .93f}, {1.42f, .92f, .92f}, boot + dir * .1f}, .235f, paint,
               30);
        a.rod(boot, top, .2f, paint, 40);
        a.lathe(boot - dir * .16f, dir, {{0, 0}, {.12f, .0f}, {.235f, .05f}, {.235f, .2f}, {.2f, .22f}},
                paint, 36);
        for (float s : sides) {
            a.lathe(knee + dir * (s * .035f), dir,
                    {{.2f, -.014f}, {.262f, -.014f}, {.262f, .014f}, {.2f, .014f}}, steel, 40);
            for (int i = 0; i < 10; i++) {
                auto b = Basis::from_normal(dir);
                float t = kTwoPi * i / 10;
                a.bolts(
                    {knee + dir * (s * .05f) + (b.tangent * std::cos(t) + b.bitangent * std::sin(t)) * .235f},
                    dir * s, .011f, steel);
            }
        }
        for (float t : {.2f, .8f})
            a.lathe(lerp(boot, top, t), dir, {{.2f, -.02f}, {.214f, -.02f}, {.214f, .02f}, {.2f, .02f}},
                    paint, 40);
        a.lathe(lerp(boot, top, .62f), dir, {{.2005f, 0}, {.202f, .001f}, {.202f, .34f}, {.2005f, .341f}},
                trim, 40);
        a.lathe(top, dir, {{.2f, -.02f}, {.225f, -.02f}, {.225f, .06f}, {.09f, .08f}, {.07f, .2f}, {0, .21f}},
                black, 36);
        // Spout sheds to the front, with a hydraulic tilt and rubber skirt.
        Vec3 m = lerp(boot, top, .93f);
        a.hose({m, m + Vec3{.2f, .01f, .03f}, m + Vec3{.36f, .02f, -.05f}, m + Vec3{.43f, .02f, -.22f}},
               .175f, paint, 28);
        a.lathe(m + Vec3{.425f, .02f, -.19f}, normalize(Vec3{.12f, 0, -1}),
                {{.18f, 0}, {.19f, .0f}, {.2f, .26f}, {.187f, .27f}, {.176f, .02f}}, rubber, 32);
        a.rod(m + Vec3{.1f, -.2f, -.3f}, m + Vec3{.33f, -.19f, -.04f}, .02f, chrome, 12);
        Vec3 h0 = knee + Vec3{.26f, -.08f, -.55f}, h1 = knee + Vec3{.33f, -.04f, .36f};
        a.rod(h0, lerp(h0, h1, .6f), .04f, black, 16);
        a.rod(lerp(h0, h1, .6f), h1, .023f, chrome, 12);
        for (Vec3 p : {h0, h1})
            a.beam(p, p - Vec3{.17f, 0, -.03f}, .06f, .09f, paint);
        a.beam(lerp(boot, top, .45f) - Vec3{.15f, .05f, 0}, wall(2, .86f, 1, .05f), .07f, .07f, paint);
        a.beam(lerp(boot, top, .3f) - Vec3{.15f, .05f, 0}, wall(2, .84f, 0, .7f), .06f, .06f, paint);
        a.hose(
            {{1.6f, .1f, 1.1f}, {1.75f, .55f, 1.5f}, h0 + Vec3{-.04f, .0f, .3f}, h0 + Vec3{.02f, .04f, .12f}},
            .012f, rubber);
        lamp(a.as(lampPart), lerp(boot, top, .86f) + Vec3{.02f, .24f, -.05f}, {.3f, 1, -.5f}, .13f, .1f);
    }

    void undercarriage() {
        auto a = group("Axle, frame and ladder", framePart);
        a.beam({axleX, -1.0f, tire.load}, {axleX, 1.0f, tire.load}, .2f, .2f, black, Z, .02f);
        for (float s : sides) {
            auto f = a.mirrored(s);
            f.beam({-2.35f, .42f, .86f}, {1.7f, .42f, .82f}, .1f, .18f, paint, Z, .012f);
            f.beam({axleX - .18f, .42f, .9f}, wall(0, .28f, 0, .52f), .09f, .09f, paint, X);
            f.beam({axleX + .3f, .42f, .9f}, wall(0, .62f, 0, .52f), .09f, .09f, paint, X);
            f.beam({-2.3f, .42f, .9f}, wall(3, .3f, 0, .82f), .08f, .08f, paint, X);
            f.beam({1.45f, .42f, .88f}, {1.3f, .55f, 1.85f}, .08f, .08f, paint, X);
            f.lathe({axleX, .78f, tire.load}, Y, {{.14f, 0}, {.16f, .02f}, {.16f, .2f}, {.1f, .22f}}, black,
                    28);
            f.plate({{axleX - .3f, .78f},
                     {axleX - .14f, .69f},
                     {axleX + .14f, .69f},
                     {axleX + .3f, .78f},
                     {axleX + .3f, .95f},
                     {axleX - .3f, .95f}},
                    .37f, .47f, black, .008f);
        }
        a.beam({-2.32f, -.5f, .88f}, {-2.32f, .5f, .88f}, .1f, .14f, paint);
        a.beam({1.5f, -.62f, .84f}, {1.5f, .62f, .84f}, .1f, .14f, paint);
        a.box({-.2f, 0, .95f}, {2.6f, .6f, .16f}, paint, .03f);
        // Clean-out doors along the floor auger trough.
        a.rod({-1.45f, 0, .88f}, {1.f, 0, .88f}, .17f, paint, 28);
        for (float x : {-1.1f, -.5f, .1f, .6f})
            a.box({x, 0, .7f}, {.34f, .22f, .02f}, steel, .004f);
        // Rear light bar.
        a.beam({-2.78f, -1.4f, 1.33f}, {-2.78f, 1.4f, 1.33f}, .06f, .14f, black);
        for (float s : sides)
            a.beam({-2.78f, s * .45f, 1.33f}, {-2.35f, s * .42f, .95f}, .06f, .06f, black);
        auto l = a.as(lampPart);
        for (float s : sides) {
            l.box({-2.82f, s * 1.24f, 1.33f}, {.03f, .15f, .1f}, red, .008f);
            l.box({-2.82f, s * 1.05f, 1.33f}, {.03f, .15f, .1f}, amber, .008f);
            beacon(l, {-2.78f, s * 1.36f, 1.4f});
        }
        triangle(a, {-2.83f, 0, 1.38f}, .36f);
        ladder(a, {1.96f, -.95f, 2.95f}, {.16f, 0, -1.75f}, Y * .2f, 6);
        a.rail({{1.96f, -1.15f, 2.9f}, {1.86f, -1.15f, 3.36f}, {1.74f, -1.15f, 3.22f}}, .015f, black);
        a.rail({{1.96f, -.75f, 2.9f}, {1.86f, -.75f, 3.36f}, {1.74f, -.75f, 3.22f}}, .015f, black);
        for (float s : sides)
            a.beam({1.98f, -.95f + s * .2f, 2.6f}, {1.68f, -.95f + s * .2f, 2.6f}, .04f, .04f, black);
    }

    void tongue() {
        auto a = group("Tongue, driveline and services", hitchPart);
        for (float s : sides)
            a.beam({1.45f, s * .5f, .82f}, {2.75f, s * .09f, .6f}, .1f, .17f, paint, Z, .014f);
        a.beam({2.45f, 0, .65f}, {3.42f, 0, .53f}, .15f, .16f, paint, Z, .014f);
        a.box({2.7f, 0, .62f}, {.5f, .3f, .03f}, paint, .006f);
        for (float z : {-.055f, .055f})
            a.plate({{3.36f, .515f + z}, {3.62f, .505f + z}, {3.62f, .535f + z}, {3.36f, .545f + z}}, -.06f,
                    .06f, steel);
        a.rod({3.54f, 0, .4f}, {3.54f, 0, .7f}, .019f, steel);
        a.lathe({3.54f, 0, .66f}, Z, {{.019f, 0}, {.045f, .005f}, {.045f, .02f}, {0, .025f}}, steel, 18);
        // Gearbox, telescoping PTO shaft and bell guards.
        a.box({1.72f, 0, .98f}, {.3f, .34f, .32f}, iron, .04f);
        Vec3 p{1.92f, 0, .98f}, q{3.5f, .03f, .84f}, dir = normalize(q - p);
        a.lathe(p, dir,
                {{.045f, -.05f}, {.12f, .0f}, {.125f, .13f}, {.062f, .19f}, {.054f, .21f}, {.054f, .9f}},
                guard, 28);
        a.lathe(p + dir * .86f, dir,
                {{.054f, 0}, {.065f, .0f}, {.065f, .52f}, {.078f, .54f}, {.12f, .6f}, {.125f, .67f}}, guard,
                28);
        for (float t : {.05f, 1.52f}) {
            a.box(p + dir * t, {.05f, .11f, .04f}, steel, .008f);
            a.box(p + dir * (t + .035f), {.05f, .04f, .11f}, steel, .008f);
        }
        a.rod(p + dir * 1.55f, p + dir * 1.68f, .036f, steel, 18);
        a.rail({{3.2f, 0, .6f}, {3.2f, 0, .78f}}, .014f, black);
        // Jack, hose tree and sagging safety chain.
        a.rod({2.72f, -.3f, .02f}, {2.72f, -.3f, .55f}, .032f, steel, 16);
        a.rod({2.72f, -.3f, .45f}, {2.72f, -.3f, 1.12f}, .044f, black, 18);
        a.box({2.72f, -.3f, .008f}, {.26f, .24f, .02f}, steel, .004f);
        a.box({2.72f, -.2f, .66f}, {.09f, .16f, .09f}, black);
        a.rail({{2.72f, -.3f, 1.07f}, {2.72f, -.48f, 1.07f}, {2.72f, -.48f, 1.16f}}, .01f, steel, 8);
        a.rail({{2.5f, .13f, .72f}, {2.5f, .13f, 1.36f}}, .016f, black);
        for (int i = 0; i < 4; i++) {
            float y = .04f + .05f * i;
            a.hose({{1.6f, y + .2f, 1.02f},
                    {1.95f, y + .12f, 1.15f - .02f * i},
                    {2.3f, y, 1.17f},
                    {2.5f, y, 1.37f},
                    {2.8f, y, 1.3f - .03f * i},
                    {3.05f, y - .02f, .95f - .03f * i}},
                   i == 3 ? .009f : .012f, rubber);
            a.lathe({3.05f, y - .02f, .95f - .03f * i}, normalize(Vec3{.5f, 0, -.8f}),
                    {{.014f, 0}, {.02f, 0}, {.02f, .05f}, {.012f, .056f}, {.012f, .095f}, {0, .096f}},
                    i % 2 ? red : steel, 14);
        }
        for (int i = 0; i < 17; i++) {
            float t = i / 16.f;
            Vec3 c = lerp(Vec3{2.7f, .13f, .55f}, Vec3{3.46f, .1f, .48f}, t) - Z * (.25f * 4 * t * (1 - t));
            Vec3 d = normalize(Vec3{.76f, 0, -.07f - 1.f * (1 - 2 * t)}),
                 n = i % 2 ? Y : normalize(cross(d, Y));
            a.tube(
                14, .005f, steel,
                [&](float u) {
                    return c + d * (.036f * std::cos(u * kTwoPi)) + n * (.018f * std::sin(u * kTwoPi));
                },
                5);
        }
    }

    void build() {
        hopper();
        tarp();
        auger();
        undercarriage();
        tongue();
        std::vector<Mat4> wheels;
        for (float s : sides)
            wheels.push_back(at({axleX, s * wheelY, tire.load - .01f}) * Mat4::scale({1, s, 1}));
        mount(wheel(tire, trim, black, tirePart, rimPart), wheels);
        std::vector<Rut> ruts;
        for (float s : sides)
            ruts.push_back({s * wheelY, tire.width, -9, axleX, kTwoPi * tire.radius / tire.lugs});
        float rx = 4.4f, ry = 2.75f;
        Vec3 pile{2.98f, 1.42f, 0};
        auto height = soil(rx, ry, ruts, {.142, .102, .063}, .04f, [&](Vec3 p, Vec3 &rgb) {
            // Kernels dribbled from the spout after the last unload.
            float d = std::hypot(p.x - pile.x, p.y - pile.y);
            float spill = 1.35f * bell(d / .34f) + .35f * bell(d / .8f) + .5f * gradient_noise(p * 14) - .22f;
            rgb = lerp(rgb, {.45, .235, .05}, .85f * smoothstep(0, .5f, spill));
        });
        litter(rx, ry, height, 9000, 40);
        kernels(pile, height);
        asset.terrain_hint.preferred_target_z = 1.6f;
        asset.terrain_hint.preferred_camera_dist = 10;
        asset.estimated_mass_kg = 6900 + 24500 * fill;
        weather();
    }
    template <class F> void kernels(Vec3 center, F height) {
        Prototype proto;
        proto.name = "Maize kernel";
        Assembly{&proto.meshes.emplace_back(), grainPart}.oval({}, {.0055f, .0045f, .0028f}, grain, .7f, 8);
        std::vector<Mat4> frames;
        for (int i = 0; i < 4200; i++) {
            Rng rng(seed.child("kernel", i));
            float reach = std::abs(rng.normal(0, .3f)), t = rng.range(0, kTwoPi), yaw = rng.range(0, kTwoPi),
                  roll = rng.range(-.9f, .9f);
            Vec3 p = center + Vec3{reach * std::cos(t), reach * std::sin(t), 0};
            float mound = .035f * bell(reach / .2f) * rng.uniform();
            p.z = height(p.x, p.y) + .002f + mound;
            frames.push_back(at(p) * Mat4::rotation_z(yaw) * Mat4::rotation_x(roll) *
                             Mat4::scale(rng.range(1.f, 1.5f)));
        }
        mount(asset.add_prototype(std::move(proto)), frames);
    }
};

bool generate(Seed seed, const AssetParams &params, const EnvState &env, AssetGeometry &asset) {
    asset = {};
    asset.asset_name = "grain_auger_wagon";
    asset.category = "vehicle.agricultural";
    Wagon{{asset, seed, env, params}}.build();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("grain_auger_wagon", "vehicle.agricultural",
                    "Single-axle grain cart heaped with grain, with corner discharge auger, sight windows, "
                    "roll tarp and PTO tongue",
                    generate)
