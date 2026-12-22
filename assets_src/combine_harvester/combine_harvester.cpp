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
    // Curved safety glass in a bonded rubber bead. Corners run around the pane.
    void pane(Assembly a, Vec3 p0, Vec3 p1, Vec3 p2, Vec3 p3, Vec3 bulge, Mat glass, Vec3 core) {
        auto surface = [&](float u, float v) {
            return lerp(lerp(p0, p1, u), lerp(p3, p2, u), v) +
                   bulge * (4 * u * (1 - u) * (.55f + 1.8f * v * (1 - v)));
        };
        a.patch(16, 12, glass, surface, core);
        for (int i = 0; i < 4; i++)
            a.tube(
                14, .014f, rubber,
                [&](float t) {
                    return i == 0   ? surface(t, 0)
                           : i == 1 ? surface(1, t)
                           : i == 2 ? surface(1 - t, 1)
                                    : surface(0, 1 - t);
                },
                7);
    }
    // Double-skinned cab roof: gutter below, pressed and ribbed crown above.
    void canopy(Assembly a, Vec3 c, Vec3 r, Mat skin, Vec3 core) {
        a.oval(c - Z * .015f, {r.x * .97f, r.y * .98f, .075f}, black, .3f, 48);
        a.patch(
            48, 40, skin,
            [&](float u, float v) {
                float x = 2 * u - 1, y = 2 * v - 1, d = std::max(std::abs(x), std::abs(y));
                float rim = std::pow(std::pow(std::abs(x), 5.f) + std::pow(std::abs(y), 5.f), .2f);
                float square = rim > 0 ? d / rim : 1;
                float rib = .012f * bell((std::abs(y) - .48f) / .08f) * (1 - smoothstep(.6f, .8f, d));
                return c +
                       Vec3{r.x * x * square, r.y * y * square, r.z * std::sqrt(1 - std::pow(d, 5.f)) + rib};
            },
            core);
    }
    // Operator station facing +X with the seat cushion at the local origin.
    void cockpit(Assembly a, float floor) {
        Mat cloth = finish("woven_seat_cloth", {.055, .05, .044}, .2f, .92f);
        Mat trim = finish("grey_cab_trim", {.13, .125, .115}, .22f, .8f);
        a.lathe({0, 0, floor}, Z,
                {{.24f, 0}, {.21f, .06f}, {.24f, .12f}, {.21f, .18f}, {.23f, -floor - .09f}}, plastic, 24);
        a.oval({.02f, 0, -.02f}, {.27f, .26f, .075f}, cloth, .5f);
        auto back = a.local(at({-.24f, 0, .06f}) * Mat4::rotation_y(-.17f));
        back.oval({0, 0, .29f}, {.075f, .25f, .33f}, cloth, .5f);
        for (float s : sides) {
            back.oval({.04f, s * .215f, .27f}, {.06f, .05f, .27f}, cloth, .6f);
            back.rod({0, s * .07f, .58f}, {0, s * .07f, .7f}, .008f, steel);
        }
        back.oval({.01f, 0, .74f}, {.05f, .15f, .1f}, cloth, .5f);
        // Command armrest carries the throttle, hydraulic levers and display.
        a.oval({.08f, -.36f, .2f}, {.32f, .085f, .045f}, trim, .45f);
        a.rod({.27f, -.36f, .22f}, {.31f, -.36f, .36f}, .017f, plastic);
        a.oval({.315f, -.36f, .38f}, {.035f, .03f, .05f}, plastic);
        for (int i = 0; i < 4; i++)
            a.box({.12f - .055f * i, -.36f, .255f}, {.02f, .016f, .035f}, i % 2 ? amber : black, .003f);
        a.rod({.33f, -.41f, .2f}, {.4f, -.43f, .47f}, .012f, plastic);
        auto screen = a.local(at({.42f, -.43f, .56f}) * Mat4::rotation_y(-.25f));
        screen.box({}, {.03f, .29f, .2f}, plastic, .01f);
        screen.box({-.017f, 0, 0}, {.004f, .26f, .165f},
                   finish("monitor_glass", {.012, .02, .03}, .03f, .1f, 0, .8f), .001f);
        a.hose({{.62f, 0, floor}, {.57f, 0, -.12f}, {.46f, 0, .2f}}, .045f, plastic, 12);
        auto wheel = a.local(at({.44f, 0, .24f}) * Mat4::rotation_y(-.62f));
        wheel.tube(
            40, .0145f, plastic,
            [](float u) { return Vec3{.19f * std::cos(u * kTwoPi), .19f * std::sin(u * kTwoPi), 0}; }, 8);
        for (int i = 0; i < 3; i++) {
            float t = kTwoPi * i / 3 + kPi;
            wheel.beam({0, 0, -.012f}, Vec3{.185f * std::cos(t), .185f * std::sin(t), 0}, .03f, .01f, plastic,
                       Z, .003f);
        }
        wheel.oval({0, 0, -.01f}, {.055f, .055f, .025f}, plastic);
        a.box({.2f, 0, floor + .012f}, {1.15f, 1.05f, .024f}, rubber);
        for (float y : {.16f, .27f})
            a.box({.72f, -y, floor + .14f}, {.02f, .08f, .13f}, steel, .004f);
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
    void mirror(Assembly a, Vec3 root, Vec3 head, float h) {
        a.hose({root, lerp(root, head, .5f) + Z * .05f, head + Z * (.3f * h)}, .014f, black);
        a.oval(head, {.035f, .11f, h * .5f}, plastic, .4f);
        a.oval(head - X * .024f, {.014f, .098f, h * .46f}, chrome, .4f);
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

// Combine harvester, header toward +X, boarding side toward +Y.
struct Combine : Machine {
    PartId bodyPart = asset.register_part("Side shields and engine hood", "vehicle.body");
    PartId tankPart = asset.register_part("Grain tank and extensions", "vehicle.hopper");
    PartId grainPart = asset.register_part("Harvested grain", "cargo.grain");
    PartId augerPart = asset.register_part("Unloading auger", "vehicle.auger");
    PartId cabPart = asset.register_part("Cab structure", "vehicle.cab");
    PartId glassPart = asset.register_part("Cab glazing", "vehicle.glass");
    PartId seatPart = asset.register_part("Operator station", "vehicle.interior");
    PartId framePart = asset.register_part("Separator frame and axles", "vehicle.chassis");
    PartId headerPart = asset.register_part("Draper header", "vehicle.header");
    PartId reelPart = asset.register_part("Pickup reel", "vehicle.header.reel");
    PartId lampPart = asset.register_part("Lighting", "vehicle.lamp");
    PartId tirePart = asset.register_part("Agricultural tires", "vehicle.tire");
    PartId rimPart = asset.register_part("Disc wheels", "vehicle.wheel");
    bool green = params.get_string("paint_preset", "red") == "green";
    Mat paint = sprayPaint("combine_enamel", green ? Vec3{.022, .125, .024} : Vec3{.25, .005, .005});
    Mat trim = sprayPaint("rim_enamel", green ? Vec3{.66, .4, .016} : Vec3{.5, .47, .4}, .35f);
    Mat zinc = finish("galvanized_sheet", {.4, .41, .42}, .4f, .45f, .6f);
    Mat glass = glazing("cab_safety_glass", {.76f, .81f, .78f}, .5f);
    float driveX = 1.2f, steerX = -2.6f, driveY = 1.33f, steerY = 1.16f;
    float span = clampf(params.get_float("header_width", 6.5f), 5, 12) * .5f;
    Tire drive{.99f, .74f, .43f, .945f, 21, .052f, .3f}, rear{.63f, .42f, .33f, .605f, 18, .038f, .45f};

    // Moulded side shield, drawn in toward the roof line and the tail.
    Vec3 skin(float x, float z, float off = 0) const {
        float high = saturate((z - 2.f) / .8f), y = 1.5f - .19f * std::pow(high, 2.6f);
        y -= .22f * sq(saturate((-2.7f - x) / 1.4f));
        y += .02f * bell((z - 2.03f) / .05f);
        return {x, y + off, z};
    }
    float hem(float x) const {
        float dx = std::abs(x - driveX), arch = 1.13f;
        float z = dx < arch ? drive.load + std::sqrt(sq(arch) - sq(dx)) : 0;
        return std::max(z, 1.33f + .32f * saturate((-2.6f - x) / 1.3f));
    }

    void body() {
        auto a = group("Moulded side shields", bodyPart);
        Vec3 core{-1.3f, 0, 2};
        for (float s : sides) {
            auto f = a.mirrored(s);
            float cuts[]{-3.95f, -2.72f, -1.2f, .1f, 1.72f};
            for (int i = 0; i < 4; i++)
                f.shell(
                    int((cuts[i + 1] - cuts[i]) * 18), 22, paint,
                    [&](float u, float v) {
                        float x = lerpf(cuts[i] + .006f, cuts[i + 1] - .006f, u);
                        return skin(x, lerpf(hem(x), 2.8f, v));
                    },
                    core, .012f);
            // Contrasting band with model number and the hem reinforcement.
            f.patch(
                70, 5, black,
                [&](float u, float v) {
                    float x = lerpf(-3.86f, 1.6f, u);
                    return skin(x, lerpf(2.34f, 2.56f - .1f * u, v), .003f);
                },
                core);
            f.patch(
                70, 1, trim,
                [&](float u, float v) {
                    return skin(lerpf(-3.86f, 1.6f, u), 2.585f - .1f * u + .022f * v, .003f);
                },
                core);
            Vec3 text = skin(s > 0 ? -1.42f : -2.4f, 2.385f, .006f);
            numeral(f, params.get_string("model", "8250"), text, X * -s, normalize(Vec3{0, -.12f, 1}), .13f,
                    trim);
            f.tube(
                100, .012f, black,
                [&](float t) {
                    float x = lerpf(-3.94f, 1.71f, t);
                    return skin(x, hem(x));
                },
                6);
            for (float x : {-3.6f, -2.45f, -1.5f, -.9f, -.2f}) {
                f.oval(skin(x, 1.62f + .25f * (x < -3), .004f), {.055f, .012f, .02f}, plastic, .6f, 14);
                f.bolts({skin(x, 2.72f)}, Y, .01f, steel);
            }
            // Louvre pack over the cleaning shoe.
            for (int i = 0; i < 9; i++)
                f.beam(skin(-1.02f, 1.52f + .05f * i, .004f), skin(-.12f, 1.52f + .05f * i, .004f), .02f,
                       .012f, black, Vec3{0, .5f, 1});
        }
        // Rotating dust screen ahead of the radiator, on the right flank.
        auto screen = a.mirrored(-1);
        Vec3 c = skin(-3.25f, 2.12f, -.03f);
        screen.lathe(c, Y, {{.36f, 0}, {.36f, .07f}, {.33f, .08f}}, black, 48);
        screen.patch(
            48, 6, finish("perforated_screen", {.05, .05, .05}, .08f, .7f, .2f),
            [&](float u, float v) {
                float t = u * kTwoPi, r = .335f * v;
                return c + Vec3{r * std::cos(t), .07f + .02f * (1 - v), r * std::sin(t)};
            },
            c);
        for (int i = 0; i < 24; i++) {
            float t = kTwoPi * i / 24;
            screen.rod(c + Y * .092f, c + Vec3{.33f * std::cos(t), .074f, .33f * std::sin(t)}, .004f, steel,
                       5);
        }
        for (float r : {.11f, .22f, .32f})
            screen.tube(
                40, .005f, steel,
                [&](float u) {
                    return c + Vec3{r * std::cos(u * kTwoPi), .088f - .03f * r, r * std::sin(u * kTwoPi)};
                },
                5);

        // Engine deck and tail hood close the volume above the separator.
        auto deck = [&](float x, float q) {
            Vec3 p = skin(x, 2.8f);
            return Vec3{x, p.y * q,
                        2.8f + .16f * (1 - std::pow(std::abs(q), 3.f)) * smoothstep(-4.3f, -3.5f, x)};
        };
        a.patch(
            24, 30, paint, [&](float u, float v) { return deck(lerpf(-3.95f, -1.95f, u), 2 * v - 1); }, core);
        a.patch(
            30, 18, paint,
            [&](float u, float v) {
                float q = 2 * u - 1, z = lerpf(1.62f, 2.8f, v);
                Vec3 e = skin(-3.95f, z);
                float round = 1 - std::pow(std::abs(q), 6.f);
                return Vec3{-3.95f - .3f * round * (.55f + .45f * std::sin(kPi * v)) *
                                         std::sqrt(1 - std::pow(v, 9.f)),
                            e.y * q, deck(-3.95f, q).z * v + z * (1 - v)};
            },
            core);
        for (int i = 0; i < 8; i++)
            a.beam({-4.235f + .008f * std::abs(i - 3.5f), -.72f, 1.98f + .062f * i},
                   {-4.235f + .008f * std::abs(i - 3.5f), .72f, 1.98f + .062f * i}, .02f, .024f, black,
                   Vec3{-.4f, 0, 1});
        a.box({-1.25f, 0, 2.0f}, {5.2f, 2.35f, 1.4f}, black, .05f);
        a.box({-3.0f, .35f, 3.f}, {.7f, .7f, .2f}, black, .05f);
        a.lathe({-2.6f, -.6f, 2.9f}, Z,
                {{.17f, 0}, {.17f, .24f}, {.21f, .27f}, {.21f, .34f}, {.12f, .4f}, {0, .41f}}, plastic, 32);
        a.hose({{-3.4f, -.55f, 2.86f}, {-3.4f, -.55f, 3.12f}, {-3.44f, -.55f, 3.28f}, {-3.55f, -.55f, 3.36f}},
               .06f, iron, 16);
        a.rail({{-3.8f, .95f, 2.85f}, {-3.8f, .95f, 3.35f}, {-2.15f, .95f, 3.35f}, {-2.15f, .95f, 2.85f}},
               .017f, black);
        a.rail({{-3.8f, -.95f, 2.85f}, {-3.8f, -.95f, 3.35f}, {-2.15f, -.95f, 3.35f}, {-2.15f, -.95f, 2.85f}},
               .017f, black);
        ladder(a, {-4.3f, .78f, 2.75f}, {-.08f, 0, -1.35f}, Y * .19f, 5);
        auto l = a.as(lampPart);
        for (float s : sides) {
            l.box({-4.2f, s * .92f, 1.78f}, {.06f, .3f, .13f}, plastic, .012f);
            l.box({-4.235f, s * .99f, 1.78f}, {.02f, .13f, .09f}, red, .008f);
            l.box({-4.235f, s * .85f, 1.78f}, {.02f, .11f, .09f}, amber, .008f);
        }
        triangle(a, {-4.26f, -.35f, 1.79f}, .34f);
        beacon(l, {-3.7f, -.8f, 2.9f});
    }

    void hopper() {
        auto a = group("Grain tank extensions", tankPart);
        const float x0 = -1.92f, x1 = .98f, w = 1.27f, z0 = 2.76f;
        bool open = params.get_string("tank_covers", "open") != "closed";
        float flare = open ? .24f : 0, rise = open ? .98f : .42f;
        Vec3 core{(x0 + x1) / 2, 0, 2.6f};
        auto wall = [&](int side, float u, float v) {
            float g = flare * v, z = z0 + rise * v;
            float xa = x0 - g, xb = x1 + g * .45f, y = w + g;
            // Corner gussets let the four folding leaves lock into one funnel.
            if (side == 0)
                return Vec3{lerpf(xa, xb, u), y, z};
            if (side == 1)
                return Vec3{lerpf(xb, xa, u), -y, z};
            if (side == 2)
                return Vec3{xb, lerpf(-y, y, u), z};
            return Vec3{xa, lerpf(y, -y, u), z};
        };
        for (int k = 0; k < 4; k++) {
            a.shell(
                26, 10, k < 2 ? paint : zinc, [&](float u, float v) { return wall(k, u, v); }, core, .009f);
            a.tube(30, .019f, black, [&](float t) { return wall(k, t, 1); }, 8);
            a.tube(30, .024f, black, [&](float t) { return wall(k, t, .02f); }, 8);
            int ribs = k < 2 ? 6 : 5;
            for (int i = 0; i <= ribs; i++) {
                Vec3 p = wall(k, float(i) / ribs, 0), q = wall(k, float(i) / ribs, 1);
                Vec3 n = k < 2 ? Y * std::copysign(1.f, p.y) : X * std::copysign(1.f, p.x - core.x);
                a.beam(p + n * .012f, q + n * .012f, .035f, .024f, k < 2 ? paint : zinc, n);
            }
        }
        if (!open) {
            for (float s : sides)
                a.mirrored(s).shell(
                    24, 10, paint,
                    [&](float u, float v) {
                        return Vec3{lerpf(x0, x1, u), w * v, z0 + rise + .3f * (1 - v)};
                    },
                    core, .008f);
            return;
        }
        // Heap builds under the fountain auger and avalanches to the corners.
        auto g = a.as(grainPart);
        Vec3 off = Rng(seed.child("heap")).unit_sphere() * 9;
        float fill = clampf(params.get_float("fill", .72f), 0, 1);
        g.patch(
            80, 70, bulkGrain(),
            [&](float u, float v) {
                float x = lerpf(x0 - .14f, x1 + .05f, u), y = lerpf(-w - .14f, w + .14f, v);
                Vec3 q = off + Vec3{x, y, 0};
                float d = std::hypot((x + .45f) * .8f, y);
                return Vec3{x, y,
                            2.78f + .52f * fill + .36f * std::exp(-1.5f * d) - .05f * d +
                                .035f * gradient_noise(q * 2.1f) + .009f * gradient_noise(q * 9) +
                                .005f * gradient_noise(q * 31)};
            },
            core - Z);
        a.rod({-.45f, 0, 2.7f}, {-.52f, 0, 3.62f}, .11f, zinc, 24);
        a.lathe({-.52f, 0, 3.6f}, Z, {{.115f, 0}, {.17f, .06f}, {.17f, .09f}, {0, .12f}}, zinc, 28);
        a.beam({-.5f, -w, 3.2f}, {-.5f, w, 3.2f}, .045f, .045f, black);
        a.beam({x0, 0, 3.3f}, {x1, 0, 3.3f}, .035f, .035f, black);
    }

    void unloader() {
        auto a = group("Folded unloading auger", augerPart);
        // Vertical turret, swivel elbow and the main tube stowed along the left.
        Vec3 turret{.72f, 1.36f, 2.55f}, elbow{.72f, 1.44f, 3.08f}, tip{-4.45f, 1.52f, 3.16f};
        a.rod(turret - Z * .5f, turret + Z * .32f, .2f, paint, 32);
        a.lathe(turret + Z * .28f, Z, {{.2f, 0}, {.25f, 0}, {.25f, .06f}, {.2f, .06f}}, steel, 32);
        a.hose({turret + Z * .33f, turret + Vec3{0, .03f, .45f}, elbow + Vec3{-.06f, 0, .02f},
                elbow + Vec3{-.24f, .003f, .024f}},
               .19f, paint, 32);
        a.rod(elbow - X * .22f, tip, .178f, paint, 40);
        for (float t : {.04f, .3f, .62f, .97f}) {
            Vec3 p = lerp(elbow - X * .22f, tip, t), d = normalize(tip - elbow);
            a.lathe(p, d, {{.178f, -.03f}, {.2f, -.03f}, {.2f, .03f}, {.178f, .03f}},
                    t == .3f || t == .62f ? black : steel, 40);
        }
        a.lathe(lerp(elbow, tip, .44f), normalize(tip - elbow),
                {{.1795f, 0}, {.1805f, .001f}, {.1805f, .7f}, {.1795f, .701f}}, trim, 40);
        // Rubber boot throws grain clear of the machine.
        a.hose({tip, tip + Vec3{-.16f, .01f, -.02f}, tip + Vec3{-.25f, .03f, -.13f},
                tip + Vec3{-.27f, .05f, -.3f}},
               .172f, rubber, 28);
        a.lathe(tip + Vec3{-.27f, .05f, -.28f}, -Z,
                {{.172f, 0}, {.188f, .01f}, {.188f, .04f}, {.165f, .04f}, {.16f, -.02f}}, plastic, 32);
        a.beam({-2.4f, 1.12f, 2.85f}, {-2.4f, 1.46f, 2.97f}, .08f, .05f, black);
        a.tube(16, .02f, black, [&](float t) {
            float w = kPi * (t + 1);
            return Vec3{-2.4f, 1.49f + .2f * std::cos(w), 3.12f + .2f * std::sin(w)};
        });
        a.rod({.35f, 1.2f, 2.9f}, {.05f, 1.36f, 3.02f}, .035f, black, 14);
        lamp(a.as(lampPart), tip + Vec3{.35f, .1f, -.24f}, {-.3f, 1, -.6f}, .12f, .09f);
    }

    Vec3 post(int i, float v) const {
        static constexpr Vec3 foot[]{{2.5f, .86f, 1.98f}, {1.86f, .93f, 1.93f}, {1.18f, .88f, 1.93f}};
        static constexpr Vec3 head[]{{2.72f, .9f, 3.5f}, {1.9f, .93f, 3.5f}, {1.22f, .88f, 3.5f}};
        return lerp(foot[i], head[i], v) + Y * (.05f * 4 * v * (1 - v));
    }
    void cab() {
        auto a = group("Panoramic cab", cabPart);
        Vec3 core{1.85f, 0, 2.7f};
        auto left = [](Vec3 p) { return p * Vec3{1, -1, 1}; };
        a.box({1.85f, 0, 1.87f}, {1.45f, 1.84f, .13f}, black, .035f);
        a.box({1.1f, 0, 2.6f}, {.12f, 1.7f, 1.7f}, paint, .03f);
        for (float s : sides) {
            auto f = a.mirrored(s);
            for (int i = 0; i < 3; i++)
                f.tube(16, i ? .032f : .024f, black, [&](float v) { return post(i, v); }, 12);
            f.tube(12, .03f, black, [&](float t) { return lerp(post(0, 0), post(1, 0), t); });
            f.tube(12, .03f, black, [&](float t) { return lerp(post(1, 0), post(2, 0), t); });
            auto g = f.as(glassPart);
            pane(g, post(0, .02f), post(1, .02f), post(1, .98f), post(0, .98f), {0, .03f, 0}, glass, core);
            pane(g, post(1, .02f), post(2, .02f), post(2, .98f), post(1, .98f), {0, .02f, 0}, glass, core);
            f.oval(lerp(post(1, .42f), post(0, .42f), .1f) + Y * .06f, {.08f, .02f, .025f}, plastic, .5f, 16);
            f.rail({post(0, .1f) + Y * .07f, post(0, .5f) + Y * .09f}, .014f, black);
            mirror(f, post(0, .92f), Vec3{2.98f, 1.52f, 3.12f}, .46f);
            f.oval({3.f, 1.52f, 2.8f}, {.03f, .1f, .07f}, plastic, .5f, 16);
        }
        auto g = a.as(glassPart);
        pane(g, left(post(0, .02f)), post(0, .02f), post(0, .98f), left(post(0, .98f)), {.3f, 0, 0}, glass,
             core);
        a.rail({{3.06f, .1f, 3.42f}, {3.03f, -.12f, 2.92f}, {2.98f, -.16f, 2.52f}}, .009f, plastic, 6);
        a.oval({3.04f, .1f, 3.42f}, {.05f, .07f, .04f}, plastic, .7f, 16);
        canopy(a, {2.0f, 0, 3.58f}, {1.08f, 1.02f, .15f},
               params.get_string("roof", "paint") == "white" ? trim : paint, core);
        a.box({1.35f, 0, 3.72f}, {.5f, 1.1f, .09f}, plastic, .035f);
        auto l = a.as(lampPart);
        for (float y : {-.86f, -.56f, -.28f, .28f, .56f, .86f})
            lamp(l, {3.06f - .1f * sq(y), y, 3.565f}, {1, y * .35f, -.3f}, .2f, .11f);
        for (float s : sides)
            beacon(l, {1.12f, s * .82f, 3.68f});
        a.oval({2.72f, 0, 3.75f}, {.13f, .15f, .055f}, trim, .75f);
        auto i = group("Seat, console and steering", seatPart);
        cockpit(i.local(at({1.72f, 0, 2.5f})), -.56f);
        i.oval({1.66f, .5f, 2.38f}, {.2f, .17f, .06f}, plastic, .5f);
        // Landing, guard rails and swing-out ladder ahead of the left tire.
        a.box({1.75f, 1.28f, 1.965f}, {1.25f, .62f, .035f}, black, .006f);
        for (int k = -9; k <= 9; k++)
            a.box({1.75f + .062f * k, 1.28f, 1.987f}, {.012f, .56f, .014f}, steel, .002f);
        a.rail({{1.16f, 1.57f, 1.97f}, {1.16f, 1.57f, 2.95f}, {1.85f, 1.57f, 2.95f}, {1.85f, 1.57f, 1.97f}},
               .018f, black);
        a.rail({{1.16f, 1.57f, 2.48f}, {1.85f, 1.57f, 2.48f}}, .013f, black);
        ladder(a, {2.55f, 1.3f, 1.93f}, {.2f, .0f, -1.42f}, Y * .22f, 6);
        for (float s : sides)
            a.rail({{2.6f, 1.3f + s * .25f, 1.5f},
                    {2.42f, 1.3f + s * .27f, 2.f},
                    {2.36f, 1.3f + s * .27f, 2.75f},
                    {2.2f, 1.3f + s * .27f, 2.85f}},
                   .015f, black);
        a.lathe({2.2f, 1.f, 2.05f}, Z, {{.0f, 0}, {.065f, .0f}, {.065f, .34f}, {.03f, .4f}, {.03f, .45f}},
                red, 20);
    }

    void frame() {
        auto a = group("Axles, feederhouse and residue spreader", framePart);
        a.box({-.9f, 0, 1.2f}, {4.6f, 1.5f, .32f}, black, .04f);
        a.box({driveX, 0, drive.load}, {.34f, 1.7f, .34f}, black, .04f);
        a.beam({steerX, -.95f, rear.load + .12f}, {steerX, .95f, rear.load + .12f}, .2f, .2f, black);
        a.box({steerX, 0, .95f}, {.4f, .34f, .5f}, black, .04f);
        for (float s : sides) {
            auto f = a.mirrored(s);
            f.lathe({driveX, .6f, drive.load}, Y, {{.3f, 0}, {.3f, .22f}, {.24f, .28f}, {.24f, .5f}}, black,
                    32);
            f.rod({steerX, .95f, rear.load - .08f}, {steerX, .95f, rear.load + .3f}, .075f, black, 18);
            f.rod({steerX - .22f, .1f, rear.load + .1f}, {steerX - .22f, .55f, rear.load + .1f}, .045f, black,
                  14);
            f.rod({steerX - .22f, .55f, rear.load + .1f}, {steerX - .2f, .88f, rear.load + .1f}, .024f,
                  chrome, 12);
            // Elevators and belt drives sit in the shadow behind the shields.
            f.beam({-.6f, 1.22f, 1.25f}, {-.35f, 1.22f, 2.6f}, .2f, .26f, zinc, X);
            for (Vec3 p : {Vec3{-1.9f, 1.26f, 1.5f}, Vec3{-2.8f, 1.24f, 1.75f}, Vec3{-.95f, 1.26f, 1.42f}})
                f.lathe(
                    p, Y,
                    {{0, 0}, {.05f, .0f}, {.06f, .03f}, {.22f, .03f}, {.24f, .0f}, {.24f, .08f}, {.2f, .08f}},
                    iron, 32);
            f.hose({{.6f, .8f, 1.3f}, {1.f, .88f, 1.55f}, {1.6f, .85f, 1.5f}, {2.2f, .72f, 1.3f}}, .018f,
                   rubber);
        }
        // Sloped feederhouse hands the crop mat from header to rotor.
        for (float s : sides)
            a.mirrored(s).plate({{1.3f, 1.12f},
                                 {3.1f, .3f},
                                 {3.38f, .38f},
                                 {3.38f, 1.08f},
                                 {3.1f, 1.2f},
                                 {1.75f, 1.8f},
                                 {1.3f, 1.8f}},
                                .6f, .64f, paint, .008f);
        a.patch(12, 14, paint,
                [&](float u, float v) {
                    return Vec3{lerpf(1.4f, 3.36f, v), (2 * u - 1) * .6f,
                                1.77f - .74f * v * smoothstep(0, .3f, v)};
                },
                {2.2f, 0, .9f});
        a.box({2.3f, 0, .95f}, {1.7f, 1.16f, .1f}, black);
        for (float x : {1.95f, 2.45f, 2.95f})
            a.beam({x, -.6f, 1.835f - .378f * (x - 1.4f) * 1.02f},
                   {x, .6f, 1.835f - .378f * (x - 1.4f) * 1.02f}, .06f, .035f, paint, Vec3{.36f, 0, 1});
        for (float s : sides) {
            a.rod({1.5f, s * .48f, .8f}, {2.2f, s * .52f, .62f}, .06f, black, 16);
            a.rod({2.2f, s * .52f, .62f}, {2.85f, s * .55f, .46f}, .036f, chrome, 14);
        }
        a.lathe({2.5f, .64f, 1.2f}, Y,
                {{0, 0}, {.05f, 0}, {.05f, .05f}, {.2f, .05f}, {.22f, .02f}, {.22f, .1f}}, iron, 36);
        // Twin spinner spreader under the straw hood.
        a.box({-3.75f, 0, 1.42f}, {.8f, 1.5f, .5f}, black, .06f);
        for (float s : sides) {
            Vec3 c{-4.15f, s * .42f, 1.02f};
            a.lathe(c, Z, {{.34f, 0}, {.35f, .012f}, {.1f, .03f}, {.07f, .14f}, {0, .15f}}, steel, 40);
            for (int i = 0; i < 6; i++) {
                float t = kTwoPi * i / 6 + s * .4f;
                Vec3 d{std::cos(t), std::sin(t), 0};
                a.beam(c + d * .08f + Z * .05f, c + d * .34f + Z * .045f, .012f, .075f, rubber, Z);
            }
            a.rod(c + Z * .14f, c + Z * .36f, .035f, black);
        }
        a.box({-4.15f, 0, 1.36f}, {.18f, 1.3f, .09f}, black, .015f);
    }

    void header() {
        auto a = group("Draper header deck", headerPart);
        Mat belt = finish("draper_canvas", {.03, .03, .031}, .06f, .82f);
        const float back = 3.42f, lip = 4.52f;
        auto deck = [&](float x) { return .165f + .23f * saturate((lip - x) / (lip - back)); };
        // Backsheet leaves the feed opening clear at the centre.
        for (float s : sides) {
            auto f = a.mirrored(s);
            f.shell(
                20, 10, paint,
                [&](float u, float v) {
                    return Vec3{back - .07f * bell((v - .55f) * 3), lerpf(.62f, span, u),
                                lerpf(.3f, 1.2f, v)};
                },
                {4, 2, .7f}, .012f);
            f.beam({back - .06f, 0, 1.21f}, {back - .06f, span, 1.21f}, .13f, .13f, paint);
            f.beam({back - .1f, 0, .28f}, {back - .1f, span, .28f}, .14f, .14f, black);
            for (float y : {.75f, 1.6f, 2.45f})
                f.beam({back - .1f, y, .3f}, {back - .1f, y, 1.2f}, .05f, .08f, black, X);
            // Side draper: rubber belt with moulded cleats running inboard.
            f.patch(60, 12, belt,
                    [&](float u, float v) {
                        float x = lerpf(back + .04f, lip - .07f, v), y = lerpf(.66f, span - .07f, u);
                        return Vec3{
                            x, y,
                            deck(x) +
                                .018f * std::pow(std::abs(std::sin(u * kPi * (span - .73f) / .17f)), 14.f)};
                    },
                    {4, 2, -2});
            f.box({(back + lip) / 2, span * .5f + .3f, .19f}, {lip - back - .15f, span - .75f, .05f}, black);
            // End shield with a crop divider point.
            f.plate({{back - .16f, .22f},
                     {lip - .12f, .1f},
                     {lip + .22f, .13f},
                     {lip + .2f, .21f},
                     {lip - .2f, .5f},
                     {lip - .65f, .72f},
                     {back + .1f, .98f},
                     {back - .16f, 1.02f}},
                    span - .03f, span + .035f, paint, .012f);
            f.rod({lip - .1f, span, .34f}, {lip + .24f, span, .15f}, .045f, trim, 16, .15f);
            f.box({back + .02f, span + .03f, 1.08f}, {.03f, .07f, .13f}, amber, .006f);
        }
        a.patch(20, 12, belt,
                [&](float u, float v) {
                    float x = lerpf(back - .1f, lip - .1f, v);
                    return Vec3{x, (2 * u - 1) * .6f,
                                deck(x) - .035f + .02f * std::pow(std::abs(std::sin(v * kPi * 7)), 14.f)};
                },
                {4, 0, -2});
        // Cutterbar: forged guards at three-inch pitch over the reciprocating knife.
        a.beam({lip - .05f, -span, .14f}, {lip - .05f, span, .14f}, .1f, .035f, steel);
        int guards = int(2 * span / .0762f);
        for (int i = 0; i < guards; i++) {
            float y = -span + .04f + i * .0762f;
            a.rod({lip - .02f, y, .145f}, {lip + .11f, y, .135f}, .013f, iron, 6, .2f);
            a.plate({{lip - .03f, 0}, {lip + .055f, 0}, {lip + .055f, .004f}, {lip - .03f, .004f}}, y + .018f,
                    y + .058f, steel, .001f);
        }
        // Full-width cross auger, flights wound to converge on the feederhouse.
        Vec3 axis{back + .24f, 0, .69f};
        a.rod(axis - Y * (span - .08f), axis + Y * (span - .08f), .095f, paint, 24);
        for (float s : sides) {
            int turns = std::max(3, int((span - .3f) / .5f));
            a.mirrored(s).shell(
                turns * 22, 2, steel,
                [&](float u, float v) {
                    float t = u * turns * kTwoPi, r = lerpf(.09f, .215f, v);
                    return axis + Vec3{r * std::cos(t), .3f + u * (span - .42f), r * std::sin(t)};
                },
                axis - Y * 9, .004f);
        }
        for (int i = 0; i < 12; i++) {
            float t = i * 2.4f, y = (i - 5.5f) * .045f;
            a.rod(axis + Y * y, axis + Vec3{.23f * std::cos(t), y, .23f * std::sin(t)}, .009f, steel, 6);
        }

        // Six-bat pickup reel. Its eccentric spider holds every tine vertical.
        auto r = group("Six-bat pickup reel", reelPart);
        Vec3 hub{4.12f, 0, 1.17f};
        float radius = .53f, spin = params.get_float("reel_angle_deg", 17) * kPi / 180, w = span - .14f;
        Mat bat = sprayPaint("reel_bat_enamel", {.56, .53, .46}, .3f),
            tine = finish("nylon_tine", {.05, .05, .052}, .09f, .55f);
        r.rod(hub - Y * w, hub + Y * w, .075f, paint, 24);
        for (int i = 0; i < 6; i++) {
            float t = spin + kTwoPi * i / 6;
            Vec3 c = hub + Vec3{std::cos(t), 0, std::sin(t)} * radius;
            r.rod(c - Y * w, c + Y * w, .022f, bat, 12);
            int count = int(2 * w / .125f);
            for (int k = 0; k <= count; k++) {
                Rng rng(seed.child("tine", i * 1000 + k));
                Vec3 p = c + Y * (-w + 2 * w * k / count);
                float bend = rng.range(-.012f, .012f), droop = rng.range(.0f, .02f);
                r.box(p, {.05f, .032f, .05f}, tine, 0);
                r.rod(p, p + Vec3{-.035f + droop, bend, -.13f}, .0065f, tine, 6, .8f);
                r.rod(p + Vec3{-.035f + droop, bend, -.13f}, p + Vec3{.0f + droop, bend * 1.6f, -.245f},
                      .0052f, tine, 6, .5f);
            }
            for (int k = 0; k < 5; k++) {
                Vec3 o = hub + Y * (-w + .03f + (2 * w - .06f) * k / 4), e = c + Y * (o.y - c.y);
                r.beam(o, e, .035f, .012f, bat, Y);
                float n = t + kTwoPi / 6;
                r.beam(lerp(o, e, .72f), lerp(o, o + Vec3{std::cos(n), 0, std::sin(n)} * radius, .72f), .025f,
                       .01f, bat, Y);
            }
        }
        for (float s : sides) {
            auto f = r.mirrored(s);
            Vec3 pivot{back - .05f, span - .06f, 1.3f}, tip{hub.x + .22f, span - .06f, hub.z + .05f};
            f.beam(pivot, tip, .06f, .1f, paint, Z, .01f);
            f.rod(hub + Y * w, hub + Y * span, .04f, steel, 16);
            f.rod({back - .02f, span - .06f, .8f}, {back + .28f, span - .06f, 1.06f}, .032f, black, 14);
            f.rod({back + .28f, span - .06f, 1.06f}, lerp(pivot, tip, .62f), .018f, chrome, 12);
            f.hose({{back - .05f, span - .4f, 1.28f},
                    {back + .2f, span - .12f, 1.36f},
                    {back + .55f, span - .1f, 1.29f}},
                   .011f, rubber);
        }
        a.hose({{3.2f, .55f, 1.f}, {3.3f, .85f, 1.32f}, {3.4f, 1.3f, 1.34f}, {3.38f, 1.7f, 1.3f}}, .02f,
               rubber);
        a.box({3.26f, .78f, .72f}, {.18f, .26f, .3f}, plastic, .03f);
    }

    void build() {
        body();
        hopper();
        unloader();
        cab();
        frame();
        header();
        std::vector<Mat4> drives, steers;
        float turn = deg_to_rad(params.get_float("wheel_turn_deg", -7));
        for (float s : sides) {
            Mat4 flip = Mat4::scale({1, s, 1});
            drives.push_back(at({driveX, s * driveY, drive.load - .01f}) * flip);
            steers.push_back(at({steerX, s * steerY, rear.load - .01f}) * Mat4::rotation_z(turn) * flip);
        }
        mount(wheel(drive, trim, black, tirePart, rimPart), drives);
        mount(wheel(rear, trim, black, tirePart, rimPart), steers);

        std::vector<Rut> ruts;
        for (float s : sides)
            ruts.push_back({s * driveY, drive.width, -9, driveX, kTwoPi * drive.radius / drive.lugs});
        float rx = 5.75f, ry = span + 1.05f;
        auto height = soil(rx, ry, ruts, {.142, .102, .063}, .072f, [&](Vec3 p, Vec3 &rgb) {
            // Chaff blankets the strip behind the spreader.
            float chaff = smoothstep(-2.2f, -4.6f, p.x) * bell(p.y / 2.6f) + .25f;
            rgb = lerp(rgb, {.3, .225, .115}, .55f * saturate(chaff * (.7f + gradient_noise(p * 6))));
        });
        litter(rx, ry, height, 9000, 30);
        stubble(rx, ry, height);
        asset.terrain_hint.preferred_target_z = 1.75f;
        asset.terrain_hint.preferred_camera_dist = 14;
        asset.estimated_mass_kg = 21500;
        weather(.85f);
    }
    // Drilled cereal rows cut at knife height, flattened where tires passed.
    template <class F> void stubble(float rx, float ry, F height) {
        CurveSet stems;
        stems.name = "Standing cereal stubble";
        stems.material = mat_id(B::DryGrass);
        stems.part = ground;
        int rows = int(2 * ry / .19f), hills = int(2 * rx / .06f), id = 0;
        for (int j = 0; j < rows; j++)
            for (int i = 0; i < hills; i++) {
                Rng rng(seed.child("stem", id++));
                float x = -rx + .06f * i + rng.range(-.03f, .03f),
                      y = -ry + .19f * (j + .5f) + rng.range(-.018f, .018f);
                float edge =
                    std::pow(std::pow(std::abs(x) / rx, 4.f) + std::pow(std::abs(y) / ry, 4.f), .25f);
                if (edge > rng.range(.8f, 1.f) || rng.chance(.16f))
                    continue;
                bool crushed = x < driveX + .5f && std::abs(std::abs(y) - driveY) < drive.width * .56f;
                for (int k = 0; k < 2; k++) {
                    Vec2 d = rng.disk();
                    float tall = (crushed ? .03f : .15f) * rng.range(.65f, 1.15f),
                          r = rng.range(.0014f, .0026f);
                    Vec3 p{x + d.x * .014f, y + d.y * .014f, 0};
                    p.z = height(p.x, p.y) - .012f;
                    float shade = rng.range(-.7f, .7f);
                    stems.add_strand(
                        {p, p + Vec3{d.x * .05f, d.y * .05f, 0} * (crushed ? 3.f : 1.f) + Z * tall},
                        {r, r * .85f}, shade);
                }
            }
        if (!stems.empty())
            asset.curves.push_back(std::move(stems));
    }
};

bool generate(Seed seed, const AssetParams &params, const EnvState &env, AssetGeometry &asset) {
    asset = {};
    asset.asset_name = "combine_harvester";
    asset.category = "vehicle.agricultural";
    Combine{{asset, seed, env, params}}.build();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("combine_harvester", "vehicle.agricultural",
                    "Combine harvester with draper header, pickup reel, panoramic cab, open grain tank and "
                    "folded unloading auger",
                    generate)
