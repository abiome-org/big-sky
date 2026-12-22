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

// High-clearance sprayer, cab toward +X, boom carried across the rear.
struct Sprayer : Machine {
    PartId bodyPart = asset.register_part("Engine hood and fenders", "vehicle.body");
    PartId cabPart = asset.register_part("Cab structure and access", "vehicle.cab");
    PartId glassPart = asset.register_part("Cab glazing", "vehicle.glass");
    PartId seatPart = asset.register_part("Operator station", "vehicle.interior");
    PartId framePart = asset.register_part("High-clearance frame and legs", "vehicle.chassis");
    PartId tankPart = asset.register_part("Solution and rinse tanks", "vehicle.tank");
    PartId plumbPart = asset.register_part("Pump, valves and plumbing", "vehicle.plumbing");
    PartId boomPart = asset.register_part("Truss spray boom", "vehicle.boom");
    PartId nozzlePart = asset.register_part("Nozzle bodies", "vehicle.boom.nozzle");
    PartId lampPart = asset.register_part("Lighting", "vehicle.lamp");
    PartId tirePart = asset.register_part("Row-crop tires", "vehicle.tire");
    PartId rimPart = asset.register_part("Disc wheels", "vehicle.wheel");
    PartId cropPart = asset.register_part("Emerging row crop", "vegetation.crop");
    bool scarlet = params.get_string("paint_preset", "green") == "red";
    Mat paint = sprayPaint("sprayer_enamel", scarlet ? Vec3{.25, .005, .005} : Vec3{.02, .115, .022});
    Mat accent = sprayPaint("wheel_enamel", scarlet ? Vec3{.5, .47, .4} : Vec3{.62, .37, .014}, .4f);
    Mat boomSteel =
        finish("boom_enamel", scarlet ? Vec3{.03, .03, .032} : Vec3{.018, .085, .02}, .1f, .62f, 0, .06f);
    Mat stainless = finish("brushed_stainless", {.36, .36, .35}, .4f, .46f, .7f);
    Mat glass = glazing("cab_safety_glass", {.76, .81, .78}, .5f);
    float frontX = 2.05f, rearX = -1.95f, wheelY = 1.52f, deck = 1.62f;
    float reach = clampf(params.get_float("boom_width", 18), 9, 30) * .5f;
    Tire tire{.99f, .38f, .585f, .957f, 25, .046f, .55f};

    void frame() {
        auto a = group("Rails, outriggers and drop legs", framePart);
        for (float s : sides) {
            auto f = a.mirrored(s);
            f.beam({-3.55f, .42f, deck}, {3.35f, .42f, deck}, .1f, .2f, black, Z, .012f);
            for (float x : {frontX, rearX}) {
                // Telescoping axle, strut and motor hung inboard of the wheel.
                f.beam({x, 0, deck - .02f}, {x, 1.02f, deck - .02f}, .2f, .2f, black, Z, .012f);
                f.beam({x, .85f, deck - .02f}, {x, 1.2f, deck - .02f}, .15f, .15f, steel, Z, .01f);
                f.rod({x, 1.22f, deck - .28f}, {x, 1.22f, deck + .36f}, .088f, black, 24);
                f.lathe({x, 1.22f, deck + .36f}, Z,
                        {{.088f, 0},
                         {.125f, .02f},
                         {.14f, .09f},
                         {.125f, .16f},
                         {.14f, .23f},
                         {.12f, .3f},
                         {.05f, .32f},
                         {0, .32f}},
                        rubber, 28);
                f.plate({{x - .1f, deck - .2f},
                         {x - .13f, 1.12f},
                         {x - .16f, .92f},
                         {x - .1f, .8f},
                         {x + .1f, .8f},
                         {x + .16f, .92f},
                         {x + .13f, 1.12f},
                         {x + .1f, deck - .2f}},
                        1.155f, 1.285f, paint, .012f);
                f.lathe({x, 1.1f, tire.load}, Y,
                        {{0, 0},
                         {.09f, 0},
                         {.1f, .06f},
                         {.15f, .07f},
                         {.17f, .1f},
                         {.17f, .26f},
                         {.13f, .28f},
                         {.13f, .5f}},
                        black, 32);
                f.rod({x + .16f, .55f, deck + .02f}, {x + .16f, .85f, deck + .02f}, .036f, black, 14);
                f.rod({x + .16f, .85f, deck + .02f}, {x + .16f, 1.14f, deck + .02f}, .02f, chrome, 12);
                f.hose({{x - .08f, .45f, deck + .05f},
                        {x - .2f, .8f, deck + .22f},
                        {x - .19f, 1.06f, deck + .02f},
                        {x - .15f, 1.06f, 1.2f},
                        {x - .08f, 1.08f, 1.02f}},
                       .016f, rubber);
                f.hose({{x - .04f, .45f, deck + .06f},
                        {x - .13f, .82f, deck + .26f},
                        {x - .13f, 1.05f, deck + .03f},
                        {x - .1f, 1.05f, 1.22f},
                        {x - .03f, 1.08f, 1.05f}},
                       .016f, rubber);
                // Slim spray fender following the tire.
                auto w = f.as(bodyPart).local(at({x, wheelY, tire.load}) *
                                              Mat4::rotation_z(x > 0 ? steer() * s : 0));
                w.shell(
                    26, 8, plastic,
                    [&](float u, float v) {
                        float t = lerpf(.35f, -1.25f, u),
                              r = 1.09f - .03f * std::pow(std::abs(2 * v - 1), 4.f);
                        return Vec3{r * std::sin(t), .2f * (2 * v - 1), r * std::cos(t)};
                    },
                    {}, .006f);
                w.rail({{0, -.25f, .55f}, {-.1f, -.23f, 1.02f}, {-.1f, .1f, 1.08f}}, .016f, black);
            }
        }
        for (float x : {-3.4f, -1.1f, .3f, 1.4f, 3.2f})
            a.beam({x, -.42f, deck}, {x, .42f, deck}, .1f, .16f, black, Z, .01f);
    }
    float steer() const { return deg_to_rad(clampf(params.get_float("wheel_turn_deg", 7), -30, 30)); }

    void tank() {
        auto a = group("Poly solution tank", tankPart);
        // Contents tint the lower wall through the milky rotomoulded shell.
        auto poly = [&](const char *name, Vec3 rgb, float nir) {
            auto m = asset.custom_materials.get(finish(name, rgb, nir, .4f, 0, .25f));
            m.subsurface = .6f;
            m.density_kg_m3 = 950;
            asset.custom_materials.set_material(m);
            return m.id;
        };
        Mat dry = poly("translucent_polyethylene", {.62, .62, .565}, .66f),
            full = poly("filled_polyethylene", {.42, .43, .345}, .3f);
        Vec3 c{.28f, 0, 2.52f}, r{1.36f, 1.02f, .8f};
        float level = clampf(params.get_float("tank_fill", .58f), 0, 1);
        auto shell = [&](float t, float h) {
            float z = 2 * h - 1, k = std::pow(1 - std::pow(std::abs(z), 3.6f), 1 / 2.6f);
            float x = power(std::cos(t), .62f) * k, y = power(std::sin(t), .62f) * k;
            // Moulded baffle grooves ring the body.
            float groove = 1 - .028f * (bell((x * r.x - .45f) / .045f) + bell((x * r.x + .45f) / .045f));
            float sump = z < 0 ? 1 - .16f * sq(z) : 1.f;
            return c + Vec3{r.x * x, r.y * y * groove * sump, r.z * z * (.5f + .5f * groove)};
        };
        a.patch(
            120, 24, full,
            [&](float u, float v) {
                return shell(u * kTwoPi, lerpf(.0001f, level, 1 - std::cos(v * kHalfPi)));
            },
            c);
        a.patch(
            120, 24, dry,
            [&](float u, float v) { return shell(u * kTwoPi, lerpf(level, .9999f, std::sin(v * kHalfPi))); },
            c);
        for (float s : sides) {
            auto f = a.mirrored(s);
            // Moulded gallon scale with long marks every fifth step.
            float t = std::acos(std::pow(.09f, 1 / .62f));
            auto wall = [&](float h) { return shell(t, h); };
            for (int i = 1; i <= 18; i++) {
                float h = .12f + .042f * i;
                Vec3 p = wall(h) + Y * .001f;
                f.beam(p, p + X * (i % 5 ? .05f : .11f), .003f, .008f, black, Z, .001f);
            }
            for (int i = 1; i <= 3; i++) {
                float h = .12f + .21f * i;
                Vec3 up = normalize(wall(h + .02f) - wall(h - .02f)), p = wall(h) - up * .035f + Y * .0015f;
                numeral(f,
                        i == 1   ? "250"
                        : i == 2 ? "500"
                                 : "750",
                        p - X * (s > 0 ? .04f : .24f), X * -s, up, .07f, black);
            }
            for (float x : {-.45f, .45f})
                f.tube(
                    28, .02f, stainless,
                    [&](float v) {
                        float t = std::acos(power(x / r.x, 1 / .62f));
                        Vec3 p = shell(t, lerpf(.03f, .985f, v));
                        return Vec3{c.x + x, p.y + .004f, p.z};
                    },
                    6);
            f.beam({-.85f, .5f, deck + .16f}, {1.4f, .5f, deck + .16f}, .1f, .14f, black);
        }
        for (float x : {-.45f, .45f})
            a.beam({c.x + x, -.42f, c.z + r.z + .0f}, {c.x + x, .42f, c.z + r.z + .0f}, .05f, .02f,
                   stainless);
        Vec3 lid{.28f, 0, c.z + r.z - .03f};
        a.lathe(lid, Z,
                {{.27f, -.03f},
                 {.27f, .06f},
                 {.29f, .06f},
                 {.29f, .11f},
                 {.24f, .13f},
                 {.09f, .14f},
                 {.08f, .17f},
                 {0, .175f}},
                plastic, 44);
        for (int i = 0; i < 6; i++) {
            float t = kTwoPi * i / 6;
            a.box(lid + Vec3{.285f * std::cos(t), .285f * std::sin(t), .085f}, {.05f, .05f, .06f}, plastic,
                  .01f);
        }
        // Rinse tank and foam marker bottle tucked behind the cab.
        a.oval({-1.28f, -.55f, 2.15f}, {.24f, .36f, .34f}, dry, .45f);
        a.lathe({-1.28f, -.55f, 2.48f}, Z, {{.07f, 0}, {.07f, .045f}, {0, .05f}}, plastic, 24);
    }

    void engine() {
        auto a = group("Rear engine hood", bodyPart);
        Vec3 core{-2.4f, 0, 2.1f};
        auto hood = [&](float x, float t) {
            float k = saturate((x + 3.45f) / 1.9f), w = .62f + .06f * k, h = .72f + .2f * k;
            return Vec3{x, w * power(std::cos(t), .42f),
                        1.74f + h * power(std::sin(t), .42f) + .015f * bell(std::cos(t) / .25f)};
        };
        a.patch(
            44, 30, paint, [&](float u, float v) { return hood(lerpf(-3.4f, -1.55f, v), kPi * u); }, core);
        for (float e : {0.f, 1.f})
            a.patch(
                44, 8, e ? black : paint,
                [&](float u, float v) {
                    Vec3 p = hood(e ? -1.55f : -3.4f, kPi * u);
                    return Vec3{p.x + (e ? .02f : -.09f) * std::sin(v * kHalfPi), p.y * std::cos(v * kHalfPi),
                                1.74f + (p.z - 1.74f) * std::cos(v * kHalfPi)};
                },
                core);
        for (int i = 0; i < 11; i++)
            a.beam({-3.5f, -.46f, 1.82f + .05f * i}, {-3.5f, .46f, 1.82f + .05f * i}, .02f, .016f, black,
                   Vec3{-.4f, 0, 1});
        for (float s : sides) {
            auto f = a.mirrored(s);
            auto wall = [&](float x, float z, float off) {
                float k = saturate((x + 3.45f) / 1.9f), h = .72f + .2f * k, v = saturate((z - 1.74f) / h),
                      n = 2 / .42f;
                return Vec3{x, (.62f + .06f * k) * std::pow(1 - std::pow(v, n), 1 / n) + off, z};
            };
            f.patch(
                20, 8, black,
                [&](float u, float v) {
                    return wall(lerpf(-2.5f, -1.68f, u), lerpf(1.86f, 2.18f, v), .004f);
                },
                core);
            for (int i = 0; i < 20; i++)
                f.tube(
                    5, .004f, iron,
                    [&](float t) { return wall(-2.48f + .041f * i, lerpf(1.87f, 2.17f, t), .008f); }, 5);
            for (int i = 0; i < 7; i++)
                f.tube(
                    12, .004f, iron,
                    [&](float t) { return wall(lerpf(-2.5f, -1.68f, t), 1.87f + .05f * i, .009f); }, 5);
            f.patch(
                36, 2, accent,
                [&](float u, float v) {
                    return wall(lerpf(-3.35f, -1.6f, u), 2.265f + .05f * u + .03f * (v - .5f), .003f);
                },
                core);
            numeral(f, params.get_string("model", "4045"), wall(s > 0 ? -2.68f : -3.27f, 1.94f, .006f),
                    X * -s, Z, .15f, accent);
            f.tube(30, .012f, black, [&](float t) { return wall(lerpf(-3.4f, -1.55f, t), 1.745f, 0); }, 6);
        }
        a.box({-2.45f, 0, 1.64f}, {1.7f, 1.0f, .26f}, iron, .04f);
        a.rod({-1.85f, -.42f, 2.6f}, {-1.85f, -.42f, 2.95f}, .1f, black, 24);
        a.hose(
            {{-1.85f, -.42f, 2.93f}, {-1.85f, -.42f, 3.15f}, {-1.88f, -.42f, 3.27f}, {-1.98f, -.42f, 3.34f}},
            .05f, chrome, 16);
        a.lathe({-1.95f, .36f, 2.6f}, Z,
                {{.1f, 0}, {.1f, .2f}, {.15f, .23f}, {.15f, .33f}, {.08f, .38f}, {0, .385f}}, plastic, 28);
    }

    Vec3 post(int i, float v) const {
        static constexpr Vec3 foot[]{{3.28f, .66f, 2.0f}, {2.5f, .8f, 1.9f}, {1.84f, .74f, 1.95f}};
        static constexpr Vec3 head[]{{3.2f, .72f, 3.42f}, {2.48f, .78f, 3.42f}, {1.86f, .74f, 3.42f}};
        return lerp(foot[i], head[i], v) + Y * (.05f * 4 * v * (1 - v));
    }
    void cab() {
        auto a = group("Forward cab and access platform", cabPart);
        Vec3 core{2.55f, 0, 2.7f};
        auto left = [](Vec3 p) { return p * Vec3{1, -1, 1}; };
        a.box({2.56f, 0, 1.84f}, {1.5f, 1.4f, .2f}, black, .05f);
        for (float s : sides) {
            auto f = a.mirrored(s);
            for (int i = 0; i < 3; i++)
                f.tube(16, i ? .034f : .027f, black, [&](float v) { return post(i, v); }, 12);
            for (int i = 0; i < 2; i++)
                f.tube(10, .03f, black, [&](float t) { return lerp(post(i, 0), post(i + 1, 0), t); });
            auto g = f.as(glassPart);
            pane(g, post(0, .02f), post(1, .02f), post(1, .98f), post(0, .98f), {0, .03f, 0}, glass, core);
            pane(g, post(1, .02f), post(2, .02f), post(2, .98f), post(1, .98f), {0, .02f, 0}, glass, core);
            f.oval(lerp(post(1, .36f), post(0, .36f), .12f) + Y * .06f, {.075f, .02f, .024f}, plastic, .5f,
                   16);
            mirror(f, post(0, .92f), Vec3{3.45f, 1.18f, 3.02f}, .4f);
        }
        auto g = a.as(glassPart);
        pane(g, left(post(0, .02f)), post(0, .02f), post(0, .98f), left(post(0, .98f)), {.24f, 0, 0}, glass,
             core);
        pane(g, left(post(2, .25f)), post(2, .25f), post(2, .98f), left(post(2, .98f)), {-.03f, 0, 0}, glass,
             core);
        a.beam(left(post(2, .13f)), post(2, .13f), .05f, .36f, black, X);
        a.rail({{3.46f, -.05f, 2.02f}, {3.49f, .05f, 2.45f}, {3.45f, .12f, 2.9f}}, .009f, plastic, 6);
        // Sloped nose under the windshield.
        a.patch(
            30, 14, paint,
            [&](float u, float v) {
                float q = 2 * u - 1;
                return Vec3{3.3f + .24f * (1 - q * q) + .07f * std::sin(v * kPi) - .12f * (1 - v), .7f * q,
                            lerpf(1.6f, 2.0f, v)};
            },
            core);
        canopy(a, {2.55f, 0, 3.52f}, {.96f, .87f, .14f},
               params.get_string("roof", "paint") == "white" ? accent : paint, core);
        a.box({1.78f, 0, 3.6f}, {.2f, .9f, .09f}, plastic, .03f);
        auto l = a.as(lampPart);
        for (float y : {-.68f, -.36f, .36f, .68f}) {
            lamp(l, {3.48f - .06f * sq(y), y, 3.505f}, {1, .3f * y, -.25f}, .18f, .1f);
            lamp(l, {1.58f, y, 3.505f}, {-1, .3f * y, -.35f}, .18f, .1f);
        }
        for (float s : sides)
            lamp(l, {3.5f, s * .48f, 1.78f}, {1, s * .1f, -.05f}, .24f, .13f);
        beacon(l, {1.98f, .62f, 3.63f});
        a.oval({3.05f, 0, 3.69f}, {.13f, .15f, .055f}, accent, .75f);
        cockpit(group("Seat, console and steering", seatPart).local(at({2.38f, 0, 2.52f})), -.56f);
        // Catwalk beside the tank with a hinged ladder between the wheels.
        a.box({.95f, 1.13f, deck + .1f}, {1.7f, .5f, .035f}, black, .006f);
        for (int k = -13; k <= 13; k++)
            a.box({.95f + .06f * k, 1.13f, deck + .122f}, {.012f, .46f, .014f}, steel, .002f);
        for (float x : {.4f, 1.5f})
            a.beam({x, .42f, deck + .03f}, {x, 1.36f, deck + .05f}, .06f, .06f, black);
        ladder(a, {.36f, 1.4f, deck + .1f}, {0, .2f, -1.22f}, X * .21f, 5);
        a.rail({{.68f, 1.37f, deck + .1f},
                {.68f, 1.37f, deck + 1.05f},
                {1.78f, 1.37f, deck + 1.05f},
                {1.78f, 1.37f, deck + .1f}},
               .017f, black);
        a.rail({{.68f, 1.37f, deck + .58f}, {1.78f, 1.37f, deck + .58f}}, .012f, black);
        a.rail({{.1f, 1.37f, deck + .02f}, {.1f, 1.37f, deck + 1.0f}, {.1f, 1.12f, deck + 1.0f}}, .017f,
               black);
    }

    void plumbing() {
        auto a = group("Fill station and spray plumbing", plumbPart);
        Mat brass = finish("valve_brass", {.42, .28, .1}, .5f, .35f, .8f);
        Vec3 pump{-.95f, .72f, 1.42f};
        a.lathe(pump, Y, {{0, 0}, {.1f, 0}, {.13f, .04f}, {.13f, .1f}, {.07f, .12f}, {.06f, .2f}}, iron, 28);
        a.box({-1.25f, .72f, 1.5f}, {.36f, .32f, .46f}, black, .02f);
        // Conical eductor for loading product at waist height.
        a.lathe(
            {-1.22f, 1.06f, 1.02f}, Z,
            {{.035f, 0}, {.035f, .1f}, {.17f, .33f}, {.18f, .43f}, {.195f, .44f}, {.195f, .47f}, {0, .5f}},
            poly(), 32);
        a.rail({{-1.25f, .8f, 1.55f}, {-1.22f, 1.f, 1.5f}}, .02f, black);
        a.hose({{-1.22f, 1.06f, 1.04f}, {-1.1f, .98f, .98f}, {-.98f, .84f, 1.15f}, pump + Y * .1f}, .028f,
               rubber);
        a.hose({pump, {-.7f, .6f, 1.4f}, {-.2f, .3f, 1.52f}, {.2f, .05f, 1.74f}}, .045f, rubber, 12);
        a.hose({pump + Z * .1f,
                {-1.1f, .5f, 1.72f},
                {-2.2f, .72f, 1.55f},
                {-3.3f, .6f, 1.5f},
                {-3.62f, .42f, 1.5f}},
               .034f, rubber, 12);
        for (int i = 0; i < 5; i++) {
            Vec3 p{-3.62f, -.4f + .2f * i, 1.52f};
            a.rod(p, p + Z * .12f, .028f, plastic, 14);
            a.box(p + Z * .17f, {.09f, .08f, .12f}, black, .012f);
            a.lathe(p - Z * .05f, Z, {{0, 0}, {.03f, 0}, {.03f, .05f}}, brass, 16);
            a.hose({p - Z * .04f,
                    p + Vec3{-.12f, .03f * (i - 2), -.12f},
                    {-4.35f, (i - 2) * .75f, 1.2f},
                    {-4.52f, (i - 2) * 1.1f, .96f}},
                   .016f, rubber);
        }
        a.rod({-3.62f, -.5f, 1.5f}, {-3.62f, .5f, 1.5f}, .03f, stainless, 18);
        for (int i = 0; i < 3; i++)
            a.lathe({-1.02f - .17f * i, .9f, 1.38f}, Z,
                    {{0, 0}, {.035f, 0}, {.04f, .02f}, {.04f, .15f}, {.055f, .16f}, {.055f, .19f}, {0, .2f}},
                    i ? plastic : red, 20);
    }
    Mat poly() { return asset.custom_materials.find_by_name("translucent_polyethylene"); }

    // Lattice girder between two stations, with top chord and paired lower chords.
    void truss(Assembly a, Vec3 p, Vec3 q, float h0, float h1, int bays) {
        float d0 = .15f * h0 / .5f, d1 = .15f * h1 / .5f;
        auto top = [&](float t) { return lerp(p, q, t) + Z * lerpf(h0, h1, t); };
        auto low = [&](float t, float s) { return lerp(p, q, t) + X * (s * lerpf(d0, d1, t)); };
        a.rod(top(0), top(1), .024f, boomSteel, 12);
        for (float s : sides)
            a.rod(low(0, s), low(1, s), .021f, boomSteel, 12);
        for (int i = 0; i <= bays; i++) {
            float t = float(i) / bays, n = float(i + 1) / bays, m = (t + n) * .5f;
            a.rod(low(t, -1), low(t, 1), .012f, boomSteel, 8);
            if (i == bays)
                break;
            for (float s : sides) {
                a.rod(low(t, s), top(m), .0125f, boomSteel, 8);
                a.rod(top(m), low(n, s), .0125f, boomSteel, 8);
            }
            a.rod(low(t, i % 2 ? 1 : -1), low(n, i % 2 ? -1 : 1), .009f, boomSteel, 7);
        }
        for (float t : {0.f, 1.f})
            for (float s : sides)
                a.rod(low(t, s), top(t), .022f, boomSteel, 10);
    }
    void boom() {
        spotless.push_back(boomSteel); // Rinsed by its own spray
        auto a = group("Lift linkage and boom wings", boomPart);
        const float x = -4.56f, z = .92f;
        // Parallel lift arms carry the centre rack off the rear frame.
        for (float s : sides) {
            auto f = a.mirrored(s);
            f.beam({-3.5f, .4f, 1.76f}, {-4.42f, .4f, 1.5f}, .06f, .09f, black, Z, .01f);
            f.beam({-3.5f, .4f, 1.44f}, {-4.42f, .4f, 1.12f}, .06f, .09f, black, Z, .01f);
            f.beam({-4.42f, .4f, .9f}, {-4.42f, .4f, 1.66f}, .08f, .08f, boomSteel, X, .01f);
            f.rod({-3.5f, .3f, 1.36f}, {-3.93f, .32f, 1.5f}, .036f, black, 14);
            f.rod({-3.93f, .32f, 1.5f}, {-4.41f, .34f, 1.6f}, .022f, chrome, 12);
            f.rod({x, .3f, 1.58f}, {x, 1.25f, 1.42f}, .034f, black, 14);
            f.rod({x, .3f, 1.58f}, {x, .72f, 1.51f}, .045f, black, 14);
        }
        a.beam({-4.42f, -.44f, 1.64f}, {-4.42f, .44f, 1.64f}, .09f, .09f, boomSteel);
        a.beam({-4.42f, -.44f, 1.02f}, {-4.42f, .44f, 1.02f}, .09f, .09f, boomSteel);
        truss(a, {x, -1.42f, z}, {x, 1.42f, z}, .52f, .52f, 6);

        // Fold angle lifts the outer wing; self weight adds a slight droop.
        float fold = deg_to_rad(clampf(params.get_float("boom_fold_deg", 0), 0, 170));
        auto n = a.as(nozzlePart);
        Mat cap = finish("nozzle_cap", {.5, .06, .02}, .5f, .4f),
            body = finish("nozzle_body", {.022, .022, .024}, .05f, .5f);
        auto nozzle = [&](Assembly w, Vec3 p) {
            w.lathe(p + Z * .02f, -Z,
                    {{0, 0}, {.022f, .0f}, {.022f, .05f}, {.03f, .055f}, {.03f, .085f}, {.02f, .1f}}, body,
                    12);
            w.lathe(p - Z * .078f, -Z, {{.021f, 0}, {.021f, .018f}, {.01f, .03f}, {0, .031f}}, cap, 12);
            w.box(p + X * .035f, {.05f, .03f, .035f}, body, .006f);
        };
        for (int i = -2; i <= 2; i++)
            nozzle(n, {x - .2f, i * .5f, z - .06f});
        a.as(plumbPart).rod({x - .2f, -1.36f, z - .045f}, {x - .2f, 1.36f, z - .045f}, .014f, stainless, 12);
        for (float s : sides) {
            Rng rng(seed.child("wing", s > 0));
            float droop = .006f + rng.range(0, .006f), sweep = rng.range(-.006f, .012f);
            float inner = lerpf(1.42f, reach, .52f), L0 = inner - 1.5f, L1 = reach - inner - .1f;
            auto root =
                a.mirrored(s).local(at({x, 1.5f, z}) * Mat4::rotation_z(sweep) * Mat4::rotation_x(-droop));
            truss(root, {}, Y * L0, .5f, .36f, std::max(4, int(L0 / .48f)));
            auto outer = root.local(at(Y * (L0 + .08f) + Z * .36f) * Mat4::rotation_x(fold) * at(Z * -.36f) *
                                    Mat4::rotation_x(-droop));
            truss(outer, {}, Y * L1, .35f, .17f, std::max(4, int(L1 / .42f)));
            for (auto [w, len] : {std::pair{root, L0}, std::pair{outer, L1}}) {
                w.as(plumbPart).rod({-.2f, .03f, -.045f}, {-.2f, len - .02f, -.045f}, .014f, stainless, 12);
                for (float y = .02f; y < len; y += .5f)
                    nozzle(w.as(nozzlePart), {-.2f, y, -.06f});
                for (float y = .4f; y < len; y += 1.f)
                    w.beam({-.21f, y, -.04f}, {-.1f, y, .0f}, .025f, .01f, boomSteel);
                for (float t : {.0f, .33f, .66f})
                    w.as(plumbPart).hose({{-.05f, len * t, .1f},
                                          {-.13f, len * (t + .1f), .02f},
                                          {-.12f, len * (t + .22f), .05f},
                                          {-.19f, len * (t + .3f), -.03f}},
                                         .011f, rubber, 6);
            }
            // Hinge knuckles, fold cylinders and the sprung breakaway tip.
            for (Assembly w : {root.local(at(Y * -.05f)), outer.local(at(Y * -.045f))})
                for (float h : {.0f, .34f}) {
                    w.box({0, 0, h}, {.14f, .1f, .09f}, black, .012f);
                    w.rod({-.1f, 0, h}, {.1f, 0, h}, .022f, steel, 14);
                }
            root.rod({0, .5f, .56f}, {0, 1.1f, .54f}, .036f, black, 14);
            root.rod({0, 1.1f, .54f}, {0, 1.5f, .5f}, .02f, chrome, 12);
            root.rod({0, L0 - .95f, .46f}, {0, L0 - .4f, .47f}, .032f, black, 14);
            root.rod({0, L0 - .4f, .47f}, {0, L0 + .02f, .44f}, .018f, chrome, 12);
            outer.hose({{0, L1, .1f},
                        {0, L1 + .06f, .02f},
                        {-.02f, L1 + .08f, -.12f},
                        {-.06f, L1 - .06f, -.17f},
                        {-.05f, L1 - .3f, -.12f}},
                       .016f, boomSteel);
            auto l = outer.as(lampPart);
            l.box({-.06f, L1 + .02f, .16f}, {.03f, .1f, .07f}, amber, .008f);
            l.box({.06f, L1 + .02f, .16f}, {.03f, .1f, .07f}, red, .008f);
        }
        triangle(a, {-4.68f, 0, 1.36f}, .32f);
        auto l = a.as(lampPart);
        for (float s : sides) {
            l.box({-4.49f, s * .62f, 1.72f}, {.05f, .24f, .1f}, plastic, .01f);
            l.box({-4.52f, s * .67f, 1.72f}, {.02f, .1f, .075f}, red, .006f);
            l.box({-4.52f, s * .56f, 1.72f}, {.02f, .09f, .075f}, amber, .006f);
        }
    }

    // Soybean stand on 0.76 m rows, so every tire tracks a row middle.
    template <class F> void crop(float rx, float ry, F height) {
        if (env.season < .15f || env.season > .8f)
            return;
        auto m = asset.custom_materials.get(mat_id(B::LiveGrass));
        m.name = "soybean_leaf";
        m.reflectance = Spectrum12::from_rgb_and_nir({.042f, .098f, .02f}, .5f);
        m.transmittance = Spectrum12::from_rgb_and_nir({.05f, .13f, .014f}, .4f);
        m.roughness = .58f;
        m.coat_weight = .1f;
        Mat leaf = asset.custom_materials.register_material(m);
        spotless.push_back(leaf);
        constexpr int variants = 5;
        std::vector<std::vector<Mat4>> frames(variants);
        std::vector<uint32_t> ids;
        for (int v = 0; v < variants; v++) {
            Rng rng(seed.child("plant", v));
            Prototype proto;
            proto.name = "Soybean seedling";
            Assembly a{&proto.meshes.emplace_back(), cropPart};
            float tall = rng.range(.11f, .19f);
            a.rod({0, 0, -.02f}, {0, 0, tall}, .003f, leaf, 5, .5f);
            int nodes = rng.range_int(4, 6);
            for (int k = 0; k < nodes; k++) {
                float t = 2.4f * k + rng.range(-.4f, .4f), z = tall * (.35f + .65f * k / (nodes - 1)),
                      stalk = rng.range(.045f, .08f);
                Vec3 d{std::cos(t), std::sin(t), 0}, tip = d * stalk + Z * (z + stalk * .55f);
                a.rod(Z * z, tip, .0014f, leaf, 4);
                float size = rng.range(.035f, .055f), sag = rng.range(-.35f, .25f);
                for (int j = -1; j <= 1; j++) {
                    float w = t + 1.25f * j;
                    Vec3 e = normalize(Vec3{std::cos(w), std::sin(w), sag}), side = normalize(cross(Z, e)),
                         up = cross(e, side);
                    a.patch(
                        4, 5, leaf,
                        [&](float u, float s) {
                            float half = .62f * size *
                                         std::pow(std::max(0.f, std::sin(kPi * std::pow(s, .7f))), .8f),
                                  q = 2 * u - 1;
                            return tip + e * (size * 1.5f * s) + side * (half * q) +
                                   up * (.012f * std::abs(q) - .02f * s * s);
                        },
                        tip - up);
                }
            }
            ids.push_back(asset.add_prototype(std::move(proto)));
        }
        int id = 0;
        for (float y = -.38f - .76f * std::floor(ry / .76f); y < ry; y += .76f)
            for (float x = -rx; x < rx; x += .075f) {
                Rng rng(seed.child("stand", id++));
                float px = x + rng.range(-.02f, .02f), py = y + rng.range(-.014f, .014f);
                float edge =
                    std::pow(std::pow(std::abs(px) / rx, 4.f) + std::pow(std::abs(py) / ry, 4.f), .25f);
                // The stand thins raggedly so the plot has no mown outline.
                float vigor =
                    1 - smoothstep(.62f, .99f, edge + .13f * gradient_noise({px * .5f, py * 1.7f, 9}));
                if (rng.uniform() > .92f * std::sqrt(vigor))
                    continue;
                float yaw = rng.range(0, kTwoPi), size = rng.range(.7f, 1.2f) * (.55f + .45f * vigor),
                      lean = rng.range(-.12f, .12f);
                int pick = rng.range_int(0, variants - 1);
                frames[pick].push_back(at({px, py, height(px, py)}) * Mat4::rotation_z(yaw) *
                                       Mat4::rotation_x(lean) * Mat4::scale(size));
            }
        for (int v = 0; v < variants; v++)
            mount(ids[v], frames[v]);
    }

    void build() {
        frame();
        tank();
        engine();
        cab();
        plumbing();
        boom();
        std::vector<Mat4> wheels;
        for (float x : {frontX, rearX})
            for (float s : sides)
                wheels.push_back(at({x, s * wheelY, tire.load - .01f}) *
                                 Mat4::rotation_z(x > 0 ? steer() : 0) * Mat4::scale({1, s, 1}));
        mount(wheel(tire, accent, black, tirePart, rimPart), wheels);
        std::vector<Rut> ruts;
        for (float s : sides)
            ruts.push_back({s * wheelY, tire.width, -9, frontX, kTwoPi * tire.radius / tire.lugs});
        float rx = 5.6f, ry = reach + .9f;
        auto height = soil(rx, ry, ruts, {.112, .078, .047}, .078f, [&](Vec3 p, Vec3 &rgb) {
            // Drip lines darken the strip below the boom.
            float wetted = bell((p.x + 4.75f) / .22f) * smoothstep(-.05f, .3f, gradient_noise(p * 3.1f));
            rgb *= 1 - .4f * wetted;
        });
        litter(rx, ry, height, 5200, 20);
        crop(rx, ry, height);
        asset.terrain_hint.preferred_target_z = 1.7f;
        asset.terrain_hint.preferred_camera_dist = 16;
        asset.estimated_mass_kg = 10900 + 3800 * clampf(params.get_float("tank_fill", .58f), 0, 1);
        weather(.85f);
    }
};

bool generate(Seed seed, const AssetParams &params, const EnvState &env, AssetGeometry &asset) {
    asset = {};
    asset.asset_name = "self_propelled_crop_sprayer";
    asset.category = "vehicle.agricultural";
    Sprayer{{asset, seed, env, params}}.build();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET(
    "self_propelled_crop_sprayer", "vehicle.agricultural",
    "High-clearance self-propelled sprayer with 18 m truss boom, poly solution tank and forward glazed cab",
    generate)
