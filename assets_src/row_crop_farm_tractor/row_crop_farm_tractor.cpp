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

// Row-crop tractor, front toward +X, left (boarding) side toward +Y.
struct Tractor : Machine {
    PartId hoodPart = asset.register_part("Hood and fenders", "vehicle.body");
    PartId cabPart = asset.register_part("ROPS cab structure", "vehicle.cab");
    PartId glassPart = asset.register_part("Cab glazing", "vehicle.glass");
    PartId seatPart = asset.register_part("Operator station", "vehicle.interior");
    PartId drivePart = asset.register_part("Engine, frame and axles", "vehicle.chassis");
    PartId hitchPart = asset.register_part("Three-point hitch", "vehicle.hitch");
    PartId ballastPart = asset.register_part("Suitcase weights", "vehicle.ballast");
    PartId lampPart = asset.register_part("Lighting", "vehicle.lamp");
    PartId tirePart = asset.register_part("Agricultural tires", "vehicle.tire");
    PartId rimPart = asset.register_part("Disc wheels", "vehicle.wheel");
    bool scarlet = params.get_string("paint_preset", "green") == "red";
    Mat paint = sprayPaint("tractor_enamel", scarlet ? Vec3{.33, .014, .012} : Vec3{.022, .125, .024});
    Mat accent = sprayPaint("wheel_enamel", scarlet ? Vec3{.42, .41, .38} : Vec3{.66, .4, .016}, .4f);
    Mat glass = glazing("cab_safety_glass", {.66, .72, .69}, .45f);
    float rearX = -1.3f, frontX = 1.72f, rearY = 1.09f, frontY = .98f;
    Tire rear{1.f, .56f, .585f, .965f, 23, .05f, .34f}, front{.745f, .43f, .4f, .718f, 20, .042f, .5f};

    // Hood section: |y / w|^n + |(z - low) / h|^n = 1, closed by a rounded nose.
    static constexpr float cowl = .36f, brow = 2.4f, low = 1.27f, n = 4.2f;
    float along(float x) const { return saturate((x - cowl) / (brow - cowl)); }
    float half(float x) const { return .435f - .062f * along(x); }
    float rise(float x) const { return .8f - .2f * along(x) - .075f * sq(along(x)); }
    Vec3 hood(float x, float angle) const {
        float y = half(x) * power(std::cos(angle), 2 / n), z = rise(x) * power(std::sin(angle), 2 / n);
        // Raised centre spine and a shoulder crease pressed in the stamping.
        float form = .02f * bell(y / .13f) - .011f * bell((std::abs(y) - .24f) / .035f);
        return {x, y,
                low + z + form * smoothstep(.75f, 1, z / rise(x)) * (1 - smoothstep(.72f, 1, along(x)))};
    }
    Vec3 flank(float x, float z, float off = 0) const {
        float k = saturate((z - low) / rise(x));
        return {x, half(x) * std::pow(1 - std::pow(k, n), 1 / n) + off, z};
    }
    Vec3 nose(float y, float z, float off = 0) const {
        float k = std::pow(std::abs(y / half(brow)), n) + std::pow(std::abs((z - low) / rise(brow)), n);
        k = std::min(1.f, std::pow(k, 1 / n));
        return {brow + .29f * std::sqrt(std::max(0.f, 1 - std::pow(k, 3.4f))) + off, y, z};
    }

    void sheetMetal() {
        auto a = group("Sculpted hood", hoodPart);
        Vec3 core{1.4f, 0, 1.3f};
        a.patch(48, 44, paint, [&](float u, float v) { return hood(lerpf(cowl, brow, v), kPi * u); }, core);
        a.patch(
            48, 22, paint,
            [&](float u, float v) {
                Vec3 p = hood(brow, kPi * u);
                float k = std::pow(std::max(0.f, std::cos(v * kHalfPi)), .7f);
                p = {brow, p.y * k, low + (p.z - low) * k};
                return v == 0 ? p : nose(p.y, p.z);
            },
            core);
        a.patch(
            20, 2, black,
            [&](float u, float v) { return Vec3{cowl + .01f, (2 * u - 1) * .43f, low + v * .78f}; }, core);
        for (float s : sides) {
            auto f = a.mirrored(s);
            // Louvered cooling panel behind each front corner.
            f.patch(
                26, 14, plastic,
                [&](float u, float v) {
                    float x = lerpf(1.42f + .16f * v, 2.36f, u);
                    return flank(x, lerpf(1.32f, 1.66f - .07f * u, v), .004f);
                },
                core);
            for (int i = 0; i < 30; i++)
                f.tube(
                    8, .0035f, iron,
                    [&](float t) {
                        float u = (i + .5f) / 30;
                        return flank(lerpf(1.42f + .16f * t, 2.36f, u), lerpf(1.325f, 1.655f - .07f * u, t),
                                     .008f);
                    },
                    5);
            for (int i = 0; i <= 9; i++)
                f.tube(
                    16, i % 9 ? .004f : .012f, i % 9 ? iron : black,
                    [&](float u) {
                        float t = i / 9.f;
                        return flank(lerpf(1.42f + .16f * t, 2.36f, u), lerpf(1.32f, 1.66f - .07f * u, t),
                                     .009f);
                    },
                    6);
            for (float u : {0.f, 1.f})
                f.tube(
                    8, .011f, black,
                    [&](float t) {
                        return flank(lerpf(1.42f + .16f * t, 2.36f, u), lerpf(1.32f, 1.66f - .07f * u, t),
                                     .008f);
                    },
                    6);
            // Swept stripe widening toward the cab.
            f.patch(
                40, 3, accent,
                [&](float u, float v) {
                    float x = lerpf(.44f, 2.3f, u);
                    return flank(x, 1.79f - .055f * u + (v - .5f) * lerpf(.058f, .012f, u), .0025f);
                },
                core);
            // Reads front to back on the left flank and back to front on the right.
            Vec3 text = flank(s > 0 ? 1.33f : .96f, 1.52f, .003f),
                 next = flank(s > 0 ? .96f : 1.33f, 1.52f, .003f);
            numeral(f, params.get_string("model", "250"), text, normalize(next - text), Z, .13f, accent);
            // Shut lines and quarter-turn latches of the lift-off side panel.
            for (float x : {.98f, 1.4f})
                f.tube(
                    14, .0035f, black, [&](float t) { return flank(x, lerpf(low + .01f, 1.74f, t), .001f); },
                    5);
            f.tube(
                40, .004f, black,
                [&](float t) { return flank(lerpf(.42f, 2.36f, t), 1.755f - .06f * t, .001f); }, 5);
            for (float x : {.5f, .92f, 1.34f})
                f.bolts({flank(x, 1.31f, 0)}, Y, .009f, steel);
            f.tube(40, .012f, black, [&](float t) { return flank(lerpf(cowl, brow, t), low); }, 6);
        }
        // Mesh grille and lamp cluster follow the nose pressing.
        a.patch(
            24, 18, black,
            [&](float u, float v) {
                return nose((2 * u - 1) * (.285f - .03f * v), lerpf(1.29f, 1.645f, v), .003f);
            },
            core);
        for (int i = 0; i <= 24; i++)
            a.tube(
                10, i % 24 ? .003f : .011f, i % 24 ? iron : plastic,
                [&](float v) {
                    return nose((i / 12.f - 1) * (.285f - .03f * v), lerpf(1.29f, 1.645f, v), .008f);
                },
                5);
        for (int i = 0; i <= 12; i++)
            a.tube(
                20, i % 4 ? .0035f : .01f, i % 4 ? iron : plastic,
                [&](float u) {
                    return nose((2 * u - 1) * (.285f - .0025f * i), lerpf(1.29f, 1.645f, i / 12.f), .009f);
                },
                5);
        auto l = a.as(lampPart);
        for (float s : sides) {
            auto f = l.mirrored(s);
            auto lens = [&](float u, float v, float off) {
                return nose(lerpf(.045f, .325f, u),
                            lerpf(1.665f, 1.738f + .012f * (1 - u), v) - .035f * u * u, off);
            };
            f.patch(16, 6, black, [&](float u, float v) { return lens(u, v, .003f); }, core);
            for (float u : {.2f, .5f, .8f})
                f.patch(
                    12, 5, opal,
                    [&](float t, float v) {
                        return lens(u + .11f * v * std::cos(t * kTwoPi), .5f + .4f * v * std::sin(t * kTwoPi),
                                    .005f + .012f * v * v);
                    },
                    core);
            f.patch(
                16, 6, glazing("lamp_cover", {.9, .92, .92}, .85f),
                [&](float u, float v) { return lens(u, v, .022f); }, core);
            for (float v : {0.f, 1.f})
                f.tube(14, .006f, plastic, [&](float u) { return lens(u, v, .014f); }, 6);
        }
        a.oval(nose(0, 1.5f, .012f), {.012f, .055f, .04f}, accent, .8f, 16);
    }

    void fenders() {
        auto a = group("Rear and front fenders", hoodPart);
        for (float s : sides) {
            auto f = a.mirrored(s);
            Vec3 hub{rearX, 1.f, rear.load};
            auto arc = [&](float t, float y, float r) {
                float w = lerpf(1.02f, -1.18f, t);
                return hub + Vec3{r * std::sin(w), y - 1.f, r * std::cos(w)};
            };
            f.shell(
                34, 12, paint,
                [&](float u, float v) {
                    // Crowned skin rolls over the tread and drops at its outer lip.
                    return arc(u, lerpf(.66f, 1.37f, v),
                               1.115f - .1f * std::pow(v, 7.f) + .012f * bell((v - .5f) * 4));
                },
                hub, .006f);
            f.shell(
                34, 4, paint,
                [&](float u, float v) { return arc(u, .662f - .03f * v, lerpf(1.112f, .66f, v)); },
                hub + Y * .3f, .005f);
            f.tube(40, .011f, black, [&](float t) { return arc(t, 1.372f, 1.012f); }, 6);
            auto l = f.as(lampPart);
            Vec3 tail = arc(1, 1.12f, 1.09f);
            l.box(tail + X * .01f, {.05f, .3f, .12f}, plastic, .012f);
            l.box(tail + Vec3{-.02f, .07f, 0}, {.02f, .13f, .085f}, red, .008f);
            l.box(tail + Vec3{-.02f, -.075f, 0}, {.02f, .13f, .085f}, amber, .008f);
            lamp(l, arc(.12f, 1.18f, 1.17f), {1, 0, -.1f}, .15f, .1f);
            // Grab rail on the leading edge of the fender.
            f.rail(
                {arc(.16f, .8f, 1.12f), arc(.16f, .8f, 1.25f), arc(.42f, .8f, 1.25f), arc(.42f, .8f, 1.12f)},
                .013f, black);
        }
        for (float s : sides) {
            auto f = a.mirrored(s).local(at({frontX, frontY, front.load}) * Mat4::rotation_z(s * steer()));
            f.shell(
                24, 8, plastic,
                [&](float u, float v) {
                    float w = lerpf(.55f, -1.15f, u), r = .835f - .035f * std::pow(std::abs(2 * v - 1), 4.f);
                    return Vec3{r * std::sin(w), .23f * (2 * v - 1), r * std::cos(w)};
                },
                {}, .006f);
            for (float w : {.25f, -.7f})
                f.rail({{.83f * std::sin(w), .05f, .83f * std::cos(w)},
                        {.8f * std::sin(w), -.27f, .8f * std::cos(w)},
                        {0, -.3f, .12f}},
                       .016f, black);
        }
    }
    float steer() const { return deg_to_rad(clampf(params.get_float("wheel_turn_deg", 13), -40, 40)); }

    Vec3 post(int i, float v) const {
        // Pillar stations: windshield, door latch and rear corner.
        static constexpr Vec3 foot[]{{.35f, .6f, 1.36f}, {-.6f, .79f, 1.32f}, {-1.44f, .61f, 1.42f}};
        static constexpr Vec3 head[]{{.1f, .7f, 2.87f}, {-.62f, .77f, 2.87f}, {-1.36f, .68f, 2.87f}};
        Vec3 p = lerp(foot[i], head[i], v);
        return p + Y * (.045f * 4 * v * (1 - v)) + X * (i == 0 ? .05f * 4 * v * (1 - v) : 0);
    }
    void cab() {
        auto a = group("ROPS cab and platform", cabPart);
        Mat roof =
            params.get_string("roof", "paint") == "white" ? sprayPaint("white_roof", {.62, .62, .59}) : paint;
        Vec3 core{-.6f, 0, 2.1f};
        a.box({-.55f, 0, 1.23f}, {1.75f, 1.18f, .19f}, black, .04f);
        a.box({-.1f, 0, 1.33f}, {.85f, 1.42f, .05f}, black, .012f);
        for (float s : sides) {
            auto f = a.mirrored(s);
            for (int i = 0; i < 3; i++) {
                f.tube(16, i == 1 ? .032f : .042f, black, [&](float v) { return post(i, v); }, 12);
                f.oval(post(i, 1), Vec3(.05f), black, .8f, 14);
            }
            f.tube(12, .035f, black, [&](float t) { return lerp(post(0, 0), post(1, 0), t); }, 10);
            f.tube(12, .035f, black, [&](float t) { return lerp(post(1, .32f), post(2, .28f), t); }, 10);
            // Solid quarter panel below the rear side glass.
            f.shell(
                12, 8, plastic,
                [&](float u, float v) { return lerp(post(1, .32f * v), post(2, .28f * v), u); }, core, .02f);
            auto g = f.as(glassPart);
            pane(g, post(0, .02f), post(1, .02f), post(1, .98f), post(0, .98f), {0, .035f, 0}, glass, core);
            pane(g, post(1, .34f), post(2, .3f), post(2, .98f), post(1, .98f), {0, .02f, 0}, glass, core);
            Vec3 grip = lerp(post(0, .3f), post(1, .3f), .87f) + Y * .065f;
            f.oval(grip, {.075f, .018f, .024f}, plastic, .5f);
            f.oval(grip - X * .05f, {.02f, .026f, .02f}, chrome, .8f, 12);
            for (float v : {.16f, .83f})
                f.box(post(0, v) + Vec3{-.05f, .03f, 0}, {.1f, .03f, .06f}, black, .008f);
            mirror(f, post(0, .8f), Vec3{.34f, 1.17f, 2.42f}, .36f);
            f.rail({post(0, .12f) + Y * .07f, post(0, .62f) + Y * .085f}, .013f, black);
        }
        auto g = a.as(glassPart);
        auto left = [](Vec3 p) { return p * Vec3{1, -1, 1}; };
        pane(g, left(post(0, .02f)), post(0, .02f), post(0, .98f), left(post(0, .98f)), {.1f, 0, 0}, glass,
             core);
        pane(g, left(post(2, .22f)), post(2, .22f), post(2, .98f), left(post(2, .98f)), {-.05f, 0, 0}, glass,
             core);
        a.beam(left(post(2, .1f)), post(2, .1f), .05f, .36f, black, X);
        // Wiper parked across the lower windshield.
        a.oval({.45f, -.2f, 2.07f}, {.05f, .06f, .035f}, plastic);
        a.rail({{.46f, -.2f, 2.09f}, {.44f, .12f, 2.33f}}, .008f, plastic, 6);
        a.rail({{.455f, -.06f, 2.12f}, {.405f, .3f, 2.52f}}, .009f, plastic, 6);

        canopy(a, {-.6f, 0, 2.945f}, {1.02f, .87f, .135f}, roof, core);
        a.box({-1.42f, 0, 3.02f}, {.18f, 1.02f, .1f}, plastic, .03f);
        for (int i = -7; i <= 7; i++)
            a.box({-1.515f, i * .062f, 3.02f}, {.01f, .035f, .07f}, black, .003f);
        auto l = a.as(lampPart);
        for (float s : sides) {
            lamp(l, {.41f, s * .67f, 2.955f}, {1, s * .25f, -.2f}, .19f, .1f);
            lamp(l, {.44f, s * .4f, 2.955f}, {1, 0, -.2f}, .19f, .1f);
            lamp(l, {-1.62f, s * .66f, 2.955f}, {-1, s * .25f, -.3f}, .19f, .1f);
            l.oval({.18f, s * .87f, 2.95f}, {.055f, .025f, .03f}, amber, .6f, 14);
        }
        a.rod({-1.2f, .62f, 3.03f}, {-1.2f, .62f, 3.09f}, .02f, plastic);
        beacon(l, {-1.2f, .62f, 3.08f});
        // Satellite receiver dome ahead of the roof crown.
        a.oval({.12f, 0, 3.09f}, {.13f, .15f, .055f}, accent, .75f);
        a.oval({.12f, 0, 3.055f}, {.14f, .16f, .03f}, plastic, .7f);

        auto i = group("Seat, console and steering", seatPart);
        cockpit(i.local(at({-.72f, 0, 1.92f})), -.58f);
        i.box({.2f, 0, 1.62f}, {.16f, .56f, .52f}, plastic, .06f);
        // Exhaust stack on the right pillar, inside a perforated guard.
        auto e = a.as(drivePart);
        Vec3 stack{.43f, -.79f, 1.42f};
        e.lathe(stack, Z,
                {{.05f, -.3f},
                 {.095f, -.14f},
                 {.1f, 0},
                 {.1f, .86f},
                 {.075f, .95f},
                 {.052f, .98f},
                 {.052f, 1.2f}},
                black, 28);
        e.lathe(stack, Z, {{.108f, .02f}, {.108f, .84f}}, steel, 28);
        for (int k = 0; k < 9; k++)
            for (int j = 0; j < 14; j++) {
                float t = kTwoPi * (j + .5f * (k % 2)) / 14;
                Vec3 d{std::cos(t), std::sin(t), 0};
                e.rod(stack + d * .107f + Z * (.08f + .087f * k), stack + d * .1105f + Z * (.08f + .087f * k),
                      .013f, black, 8);
            }
        e.hose({stack + Z * 1.18f, stack + Z * 1.5f, stack + Vec3{-.03f, 0, 1.66f},
                stack + Vec3{-.12f, 0, 1.77f}},
               .052f, chrome, 18);
        e.rail({stack + Vec3{0, 0, -.28f}, {.5f, -.5f, 1.12f}}, .05f, iron, 14);
    }

    void running() {
        auto a = group("Engine, transmission and axles", drivePart);
        // Load-carrying castings: transaxle, engine block and front bolster.
        a.box({-1.2f, 0, .98f}, {.9f, .62f, .56f}, black, .05f);
        a.box({-.35f, 0, .95f}, {.95f, .5f, .42f}, black, .04f);
        a.box({.95f, 0, 1.05f}, {1.55f, .42f, .46f}, iron, .03f);
        a.oval({.95f, 0, .8f}, {.62f, .19f, .12f}, black, .5f);
        for (float s : sides) {
            auto f = a.mirrored(s);
            f.plate({{.2f, .86f},
                     {2.1f, .78f},
                     {2.62f, .82f},
                     {2.62f, 1.06f},
                     {2.2f, 1.13f},
                     {1.9f, .99f},
                     {.9f, 1.02f},
                     {.2f, 1.1f}},
                    .235f, .265f, black, .006f);
            f.bolts({{.32f, .265f, .93f},
                     {.32f, .265f, 1.02f},
                     {.55f, .265f, .92f},
                     {.55f, .265f, 1.01f},
                     {2.2f, .265f, .9f},
                     {2.34f, .265f, .9f},
                     {2.34f, .265f, 1.02f},
                     {2.5f, .265f, .92f}},
                    Y, .013f, steel);
            // Rear axle housing with planetary hub and flange.
            f.lathe({rearX, .3f, rear.load}, Y,
                    {{.24f, 0},
                     {.21f, .12f},
                     {.15f, .2f},
                     {.145f, .46f},
                     {.2f, .5f},
                     {.2f, .56f},
                     {.12f, .58f},
                     {.12f, .8f}},
                    black, 32);
            for (int k = 0; k < 12; k++) {
                float t = kTwoPi * k / 12;
                f.bolts({{rearX + .175f * std::cos(t), .86f, rear.load + .175f * std::sin(t)}}, Y, .012f,
                        steel);
            }
        }
        for (int i = 0; i < 6; i++)
            a.box({.42f + .2f * i, .24f, 1.12f}, {.13f, .1f, .2f}, i % 3 ? iron : black, .02f);
        a.lathe({.5f, .33f, .72f}, Z, {{.0f, 0}, {.055f, .01f}, {.058f, .22f}, {.045f, .24f}},
                sprayPaint("oil_filter", {.6, .6, .56}), 24);
        a.lathe({.67f, .33f, .74f}, Z, {{.0f, 0}, {.05f, .01f}, {.052f, .2f}, {.04f, .22f}}, accent, 24);
        a.lathe({1.62f, .3f, 1.12f}, X,
                {{.03f, -.1f}, {.085f, -.09f}, {.09f, .06f}, {.05f, .08f}, {.05f, .13f}}, steel, 24);
        a.hose(
            {{.3f, .27f, .88f}, {.7f, .31f, .84f}, {1.2f, .3f, .92f}, {1.62f, .28f, .8f}, {1.72f, .3f, .7f}},
            .014f, rubber);
        a.hose({{.3f, .29f, .97f}, {.8f, .33f, 1.05f}, {1.4f, .3f, 1.f}, {1.8f, .27f, .92f}}, .02f, rubber);

        // Suspended steering axle: beam, knuckles, tie rod and cylinders.
        Vec3 c{frontX, 0, front.load};
        a.box(c, {.24f, .5f, .26f}, black, .05f);
        a.rod(c + X * -.12f, {.25f, 0, .8f}, .045f, black, 16);
        for (float s : sides) {
            auto f = a.mirrored(s);
            f.beam(c + Y * .2f, c + Y * .66f, .2f, .19f, black, Z, .03f);
            f.rod(c + Vec3{0, .67f, -.17f}, c + Vec3{0, .67f, .17f}, .07f, black, 20);
            auto k = f.local(at(c + Y * .67f) * Mat4::rotation_z(s * steer()));
            k.lathe({0, .02f, 0}, Y, {{.17f, 0}, {.19f, .04f}, {.17f, .12f}, {.12f, .13f}, {.12f, .3f}},
                    black, 28);
            k.beam({0, 0, .02f}, {-.27f, -.04f, .02f}, .06f, .05f, black);
            f.rod(c + Vec3{-.25f, .1f, .03f}, c + Vec3{-.25f, .42f, .03f}, .04f, black, 16);
            f.rod(c + Vec3{-.25f, .42f, .03f}, c + Vec3{-.25f, .64f, .03f}, .02f, chrome, 12);
            f.rod(c + Vec3{.05f, .2f, .1f}, c + Vec3{.12f, .24f, .4f}, .035f, black, 14);
            f.hose({c + Vec3{-.25f, .14f, .07f}, c + Vec3{-.42f, .2f, .16f}, c + Vec3{-.5f, .24f, .28f}},
                   .011f, rubber);
        }
        // Saddle fuel tank with boarding ladder on the left, toolbox on the right.
        auto tank = [&](float s, float x0, float x1) {
            auto f = a.mirrored(s);
            f.oval({(x0 + x1) / 2, .57f, .86f}, {(x1 - x0) / 2, .21f, .27f}, plastic, .4f, 40);
            for (float x : {x0 + .16f, x1 - .16f})
                f.tube(
                    30, .012f, steel,
                    [&](float t) {
                        float w = t * kTwoPi;
                        return Vec3{x, .57f + .214f * power(std::cos(w), .4f),
                                    .86f + .274f * power(std::sin(w), .4f)};
                    },
                    6);
        };
        tank(1, -.52f, .62f);
        tank(-1, -.42f, .55f);
        a.lathe({.42f, .62f, 1.12f}, Z, {{.05f, 0}, {.05f, .05f}, {.04f, .065f}, {0, .067f}}, accent, 20);
        ladder(a, {-.1f, .86f, 1.32f}, {0, .16f, -.92f}, X * .23f, 4);
        a.rail({{.16f, .86f, 1.4f}, {.18f, .98f, 1.62f}, {.2f, .84f, 1.95f}, {.24f, .71f, 2.f}}, .015f,
               black);
    }

    void ballast() {
        auto a = group("Suitcase weights", ballastPart);
        Mat cast = sprayPaint("ballast_enamel", scarlet ? Vec3{.03, .03, .032} : Vec3{.02, .1, .024}, .2f);
        a.box({2.66f, 0, .87f}, {.12f, .96f, .1f}, black, .01f);
        a.box({2.55f, 0, .9f}, {.25f, .46f, .2f}, black, .02f);
        int count = std::clamp(int(params.get_float("front_weights", 10)), 0, 14);
        for (int i = 0; i < count; i++) {
            Rng rng(seed.child("weight", i));
            float y = (i - (count - 1) * .5f) * .088f, tilt = rng.range(-.012f, .012f),
                  shift = rng.range(-.004f, .005f);
            auto w = a.local(at({shift, y, 0}) * Mat4::rotation_y(tilt * .3f) * Mat4::rotation_x(tilt));
            // Cast profile hooks over the carrier bar, with a hand hold on top.
            w.plate({{2.6f, 1.03f},
                     {2.6f, .93f},
                     {2.72f, .93f},
                     {2.72f, .8f},
                     {2.64f, .76f},
                     {2.66f, .62f},
                     {2.86f, .59f},
                     {2.95f, .67f},
                     {2.97f, .88f},
                     {2.92f, 1.03f},
                     {2.85f, 1.03f},
                     {2.83f, .985f},
                     {2.75f, .985f},
                     {2.73f, 1.03f}},
                    -.039f, .039f, cast, .007f);
        }
        a.rod({2.8f, -.44f, .72f}, {2.8f, .44f, .72f}, .013f, steel);
        for (float s : sides)
            a.bolts({{2.8f, s * .44f, .72f}}, Y * s, .016f, steel);
        a.box({2.45f, 0, .72f}, {.3f, .1f, .08f}, black);
    }

    void hitch() {
        auto a = group("Three-point linkage and PTO", hitchPart);
        for (float s : sides) {
            auto f = a.mirrored(s);
            Vec3 pivot{-1.55f, .3f, .7f}, ball{-2.52f, .44f, .6f}, rocker{-1.98f, .33f, 1.28f};
            f.beam(pivot, ball, .035f, .1f, black, Z, .01f);
            f.lathe(ball - Y * .035f, Y, {{.03f, 0}, {.062f, 0}, {.062f, .07f}, {.03f, .07f}}, steel, 24);
            f.beam({-1.52f, .3f, 1.24f}, rocker, .06f, .09f, black, Z, .015f);
            Vec3 lower = lerp(pivot, ball, .58f);
            f.rod(rocker, lower, .022f, black);
            f.rod(lerp(rocker, lower, .3f), lerp(rocker, lower, .7f), .036f, steel, 14);
            f.rod({-1.45f, .36f, .78f}, {-1.78f, .34f, 1.14f}, .045f, black, 16);
            f.rod({-1.78f, .34f, 1.14f}, lerp({-1.52f, .3f, 1.24f}, rocker, .75f), .024f, chrome, 12);
            f.rod(lerp(pivot, ball, .3f), {-1.6f, .16f, .66f}, .018f, steel);
            for (int i = 0; i < 3; i++) {
                float y = .08f + .075f * i;
                f.lathe({-1.66f, y, 1.14f}, -X,
                        {{.028f, 0}, {.03f, .05f}, {.022f, .055f}, {.022f, .09f}, {0, .092f}},
                        i == 1 ? red : steel, 16);
                f.box({-1.76f, y, 1.175f}, {.05f, .05f, .008f}, i ? accent : red, .002f);
            }
        }
        a.box({-1.62f, 0, 1.13f}, {.1f, .52f, .17f}, black, .015f);
        a.rail({{-1.6f, 0, 1.24f}, {-2.02f, 0, 1.12f}, {-2.32f, 0, 1.02f}}, .02f, black);
        a.rod({-1.8f, 0, 1.183f}, {-2.12f, 0, 1.086f}, .033f, steel, 14);
        a.lathe({-1.64f, 0, .78f}, -X, {{.07f, 0}, {.05f, .02f}, {.022f, .02f}, {.022f, .13f}, {0, .13f}},
                steel, 20);
        a.patch(20, 4, accent,
                [&](float u, float v) {
                    float t = kPi * u;
                    return Vec3{-1.64f - .2f * v, .135f * std::cos(t), .8f + .12f * std::sin(t)};
                },
                {-1.7f, 0, .78f});
        a.beam({-1.4f, 0, .5f}, {-2.32f, 0, .48f}, .1f, .04f, black);
        a.beam({-1.5f, 0, .5f}, {-1.45f, 0, .78f}, .3f, .06f, black, Y);
        a.rod({-2.25f, 0, .43f}, {-2.25f, 0, .62f}, .018f, steel);
        triangle(a, {-1.53f, 0, 1.62f}, .33f);
        for (float s : sides)
            a.hose({{-1.7f, s * .09f, 1.14f},
                    {-1.95f, s * .13f, 1.f},
                    {-1.85f, s * .2f, .84f},
                    {-1.66f, s * .24f, .9f}},
                   .012f, rubber);
    }

    void build() {
        sheetMetal();
        fenders();
        cab();
        running();
        ballast();
        hitch();
        bool duals = params.get_float("duals", 0) > 0;
        std::vector<Mat4> rears, fronts;
        for (float s : sides) {
            Mat4 flip = Mat4::scale({1, s, 1});
            rears.push_back(at({rearX, s * rearY, rear.load - .008f}) * flip);
            if (duals)
                rears.push_back(at({rearX, s * (rearY + .68f), rear.load - .008f}) * flip);
            fronts.push_back(at({frontX, s * frontY, front.load - .008f}) * Mat4::rotation_z(steer()) * flip);
        }
        mount(wheel(rear, accent, black, tirePart, rimPart), rears);
        mount(wheel(front, accent, black, tirePart, rimPart), fronts);

        std::vector<Rut> ruts;
        for (float s : sides) {
            ruts.push_back({s * rearY, rear.width, -9, rearX, kTwoPi * rear.radius / rear.lugs});
            if (duals)
                ruts.push_back({s * (rearY + .68f), rear.width, -9, rearX, kTwoPi * rear.radius / rear.lugs});
        }
        float rx = 3.75f, ry = duals ? 3.1f : 2.45f;
        auto height = soil(rx, ry, ruts, {.132, .093, .057}, .04f, [&](Vec3 p, Vec3 &rgb) {
            float drip =
                bell((p.x - .5f) / .3f) * bell(p.y / .2f) * smoothstep(-.1f, .3f, gradient_noise(p * 9));
            rgb *= 1 - .5f * drip;
        });
        litter(rx, ry, height, 2600, 46);
        asset.terrain_hint.preferred_target_z = 1.45f;
        asset.terrain_hint.preferred_camera_dist = 9;
        asset.terrain_hint.grass_density = .7f;
        asset.estimated_mass_kg = 9800 + 45 * params.get_float("front_weights", 10) + (duals ? 900 : 0);
        weather();
    }
};

bool generate(Seed seed, const AssetParams &params, const EnvState &env, AssetGeometry &asset) {
    asset = {};
    asset.asset_name = "row_crop_farm_tractor";
    asset.category = "vehicle.agricultural";
    Tractor{{asset, seed, env, params}}.build();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET(
    "row_crop_farm_tractor", "vehicle.agricultural",
    "250 hp row-crop tractor with glazed ROPS cab, lugged tires, suitcase weights and three-point hitch",
    generate)
