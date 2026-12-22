#include "sierra/geom_ops.hpp"
#include "sierra/plugin.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <string>
#include <vector>

namespace {
using namespace sierra;
using B = BuiltinMaterial;
using Mat = MaterialId;
using Poly = std::vector<Vec2>;
constexpr Vec3 X{1, 0, 0}, Y{0, 1, 0}, Z{0, 0, 1};
constexpr float sides[]{-1, 1};

Mat4 at(Vec3 p) {
    return Mat4::translation(p);
}
// Section plane: x along `x`, z along `z`, extrusion axis y = z cross x.
Mat4 plane(Vec3 o, Vec3 x, Vec3 z) {
    x = normalize(x);
    z = normalize(z - x * dot(x, z));
    return Mat4::from_basis(x, cross(z, x), z, o);
}
Vec3 around(float a, float r) {
    return {r * std::cos(a), 0, r * std::sin(a)};
}
Vec2 polar(float a, float r) {
    return {r * std::cos(a), r * std::sin(a)};
}
// Curved strip between two radii, swept from a to b.
Poly sector(Vec2 o, float inner, float outer, float a, float b, int n = 22) {
    Poly p;
    for (int i = 0; i <= n; ++i) p.push_back(o + polar(lerpf(a, b, float(i) / n), outer));
    for (int i = n; i >= 0; --i) p.push_back(o + polar(lerpf(a, b, float(i) / n), inner));
    return p;
}
float area(const Poly& p) {
    float a = 0;
    for (size_t i = 0; i < p.size(); ++i) {
        Vec2 u = p[i], v = p[(i + 1) % p.size()];
        a += u.x * v.y - u.y * v.x;
    }
    return a * .5f;
}
// Replace corners by quadratic arcs. The vertex count depends only on n, so
// two filleted outlines with matching corners can be bridged edge to edge.
Poly fillet(const Poly& p, float r, int n = 4) {
    Poly out;
    for (size_t i = 0; i < p.size(); ++i) {
        Vec2 b = p[i], u = p[(i + p.size() - 1) % p.size()] - b, v = p[(i + 1) % p.size()] - b;
        float d = std::min({r, .48f * length(u), .48f * length(v)});
        Vec2 a = b + u * (d / length(u)), c = b + v * (d / length(v));
        for (int k = 0; k <= n; ++k) {
            float t = float(k) / n, s = 1 - t;
            out.push_back(a * (s * s) + b * (2 * s * t) + c * (t * t));
        }
    }
    return out;
}
Poly rect(float x0, float z0, float x1, float z1) {
    return {{x0, z0}, {x1, z0}, {x1, z1}, {x0, z1}};
}
Poly inset(const Poly& p, float d) {
    Poly out(p.size());
    auto normal = [&](size_t i) {
        Vec2 e = p[(i + 1) % p.size()] - p[i % p.size()];
        return Vec2{e.y, -e.x} / std::max(1e-9f, length(e));
    };
    for (size_t i = 0; i < p.size(); ++i) {
        Vec2 a = normal(i + p.size() - 1), b = normal(i);
        out[i] = p[i] - (a + b) * (d / std::max(.35f, 1 + dot(a, b)));
    }
    return out;
}
std::vector<uint32_t> triangulate(const Poly& p) {
    std::vector<uint32_t> ids(p.size()), out;
    for (size_t i = 0; i < ids.size(); ++i) ids[i] = i;
    auto side = [&](uint32_t a, uint32_t b, uint32_t c) {
        Vec2 u = p[b] - p[a], v = p[c] - p[a];
        return u.x * v.y - u.y * v.x;
    };
    while (ids.size() > 2) {
        size_t n = ids.size(), best = n;
        float quality = -1;
        for (size_t i = 0; i < n; ++i) {
            uint32_t a = ids[(i + n - 1) % n], b = ids[i], c = ids[(i + 1) % n];
            float s = side(a, b, c);
            if (s < 0) continue;
            bool clear = true;
            for (uint32_t k : ids)
                if (k != a && k != b && k != c && side(a, b, k) > 0 && side(b, c, k) > 0 && side(c, a, k) > 0)
                    clear = false;
            float q = s / std::max(1e-12f, dot(p[c] - p[a], p[c] - p[a]));
            if (clear && q > quality) {
                quality = q;
                best = i;
            }
        }
        if (best == n) best = 0;
        out.insert(out.end(), {ids[(best + n - 1) % n], ids[best], ids[(best + 1) % n]});
        ids.erase(ids.begin() + best);
    }
    return out;
}

// Appends machined and fabricated solids in a local frame.
struct Shop {
    Mesh& mesh;
    PartId part;
    Mat4 frame{};
    Shop to(Mat4 xf) const { return {mesh, part, frame * xf}; }
    Shop to(Vec3 p) const { return to(at(p)); }
    Shop as(PartId id) const { return {mesh, id, frame}; }
    Mesh blank(Mat mat) const {
        Mesh m;
        m.default_material = mat;
        m.default_part = part;
        return m;
    }
    void add(const Mesh& m) const { geom_ops::append_mesh(mesh, m, frame); }
    void box(Vec3 p, Vec3 size, Mat mat, float bevel = .006f) const {
        geom_ops::append_mesh(mesh, geom_ops::make_beveled_box(size * .5f, bevel, mat, part), frame * at(p));
    }
    // Rectangular bar from a to b: `depth` along up, `width` across it.
    void bar(Vec3 a, Vec3 b, float width, float depth, Mat mat, Vec3 up = Z, float bevel = .004f) const {
        to(plane((a + b) * .5f, b - a, up)).box({}, {length(b - a), width, depth}, mat, bevel);
    }
    void rod(Vec3 a, Vec3 b, float r, Mat mat, int n = 14, float r1 = -1) const {
        auto f = Basis::from_normal(b - a);
        geom_ops::append_mesh(mesh, geom_ops::make_cylinder(r, r1 < 0 ? r : r1, length(b - a), n, 1, mat, part),
                              frame * Mat4::from_basis(f.tangent, f.bitangent, f.normal, a));
    }
    // Vertices are shared inside a patch and split at its rim. Winding is
    // chosen so that the normal points away from `inside`.
    template <class F> void patch(int cols, int rows, Mat mat, Vec3 inside, F point) const {
        Mesh m = blank(mat);
        for (int j = 0; j <= rows; ++j)
            for (int i = 0; i <= cols; ++i) m.positions.push_back(point(float(i) / cols, float(j) / rows));
        Vec3 c = point(.5f, .5f);
        bool flip = dot(cross(point(.51f, .5f) - point(.49f, .5f), point(.5f, .51f) - point(.5f, .49f)),
                        c - inside) < 0;
        for (int j = 0; j < rows; ++j)
            for (int i = 0; i < cols; ++i) {
                uint32_t a = j * (cols + 1) + i, b = a + 1, d = a + cols + 1, e = d + 1;
                if (flip) std::swap(b, d);
                m.indices.insert(m.indices.end(), {a, b, e, a, e, d});
            }
        add(m);
    }
    void wall(Mesh& m, const Poly& p, const Poly& q, float y0, float y1, float tilt, bool inner) const {
        size_t n = p.size();
        auto normal = [&](size_t i) {
            Vec2 e = p[(i + 1) % n] - p[i % n];
            return Vec2{e.y, -e.x} / std::max(1e-9f, length(e));
        };
        for (size_t i = 0; i < n; ++i) {
            size_t j = (i + 1) % n;
            if (length(p[j] - p[i]) < 1e-6f) continue;
            Vec2 e = normal(i), before = normal(i + n - 1), after = normal(i + 1);
            Vec2 a = dot(e, before) > .8f ? e + before : e, b = dot(e, after) > .8f ? e + after : e;
            float s = inner ? -1.f : 1.f;
            auto shade = [&](Vec2 v) {
                v = v / length(v);
                return normalize(Vec3{v.x * s, tilt, v.y * s});
            };
            uint32_t k = m.positions.size();
            m.positions.insert(m.positions.end(),
                               {{p[i].x, y0, p[i].y}, {q[i].x, y1, q[i].y}, {q[j].x, y1, q[j].y}, {p[j].x, y0, p[j].y}});
            m.normals.insert(m.normals.end(), {shade(a), shade(a), shade(b), shade(b)});
            if (inner)
                m.indices.insert(m.indices.end(), {k, k + 2, k + 1, k, k + 3, k + 2});
            else
                m.indices.insert(m.indices.end(), {k, k + 1, k + 2, k, k + 2, k + 3});
        }
    }
    // Flame-cut plate: outline in XZ, extruded from y0 to y1, edges broken.
    void plate(Poly p, float y0, float y1, Mat mat, float bevel = .004f) const {
        if (y0 > y1) std::swap(y0, y1);
        if (area(p) < 0) std::reverse(p.begin(), p.end());
        Mesh m = blank(mat);
        Poly q = bevel > 0 ? inset(p, bevel) : p;
        if (bevel > 0) wall(m, q, p, y0, y0 + bevel, -1, false);
        wall(m, p, p, y0 + bevel, y1 - bevel, 0, false);
        if (bevel > 0) wall(m, p, q, y1 - bevel, y1, 1, false);
        auto tris = triangulate(q);
        for (bool top : {false, true}) {
            uint32_t k = m.positions.size();
            for (Vec2 v : q) {
                m.positions.push_back({v.x, top ? y1 : y0, v.y});
                m.normals.push_back(top ? Y : -Y);
            }
            for (size_t i = 0; i < tris.size(); i += 3)
                m.indices.insert(m.indices.end(), {k + tris[i], k + tris[i + 1 + top], k + tris[i + 2 - top]});
        }
        add(m);
    }
    // Plate with a matching opening, for door frames and cab sides.
    void ring(const Poly& p, const Poly& q, float y0, float y1, Mat mat) const {
        Mesh m = blank(mat);
        wall(m, p, p, y0, y1, 0, false);
        wall(m, q, q, y0, y1, 0, true);
        size_t n = p.size();
        for (bool top : {false, true}) {
            uint32_t k = m.positions.size();
            for (size_t i = 0; i < n; ++i)
                for (Vec2 v : {p[i], q[i]}) {
                    m.positions.push_back({v.x, top ? y1 : y0, v.y});
                    m.normals.push_back(top ? Y : -Y);
                }
            for (size_t i = 0; i < n; ++i) {
                uint32_t a = k + 2 * i, b = a + 1, c = k + 2 * ((i + 1) % n), d = c + 1;
                if (top)
                    m.indices.insert(m.indices.end(), {a, d, c, a, b, d});
                else
                    m.indices.insert(m.indices.end(), {a, c, d, a, d, b});
            }
        }
        add(m);
    }
    void pane(const Poly& p, float y, Mat glass) const {
        Mesh m = blank(glass);
        for (Vec2 v : p) {
            m.positions.push_back({v.x, y, v.y});
            m.normals.push_back(Y);
        }
        for (uint32_t t : triangulate(p)) m.indices.push_back(t);
        for (size_t i = 0; i < m.indices.size(); i += 3) std::swap(m.indices[i + 1], m.indices[i + 2]);
        add(m);
    }
    // Revolve (radius, height) pairs. Traverse the outside surface upwards.
    void lathe(Vec3 o, Vec3 dir, const Poly& p, Mat mat, int n = 32) const {
        Mesh m = blank(mat);
        auto f = Basis::from_normal(dir);
        auto normal = [&](size_t i) {
            Vec2 e = p[i + 1] - p[i];
            return Vec2{e.y, -e.x} / std::max(1e-9f, length(e));
        };
        for (size_t j = 0; j + 1 < p.size(); ++j) {
            Vec2 e = normal(j), a = e, b = e;
            if (j && dot(normal(j - 1), e) > .78f) a += normal(j - 1);
            if (j + 2 < p.size() && dot(normal(j + 1), e) > .78f) b += normal(j + 1);
            uint32_t k = m.positions.size();
            for (int i = 0; i <= n; ++i) {
                float t = i == n ? 0 : kTwoPi * i / n;
                Vec3 r = f.tangent * std::cos(t) + f.bitangent * std::sin(t);
                m.positions.push_back(o + r * p[j].x + f.normal * p[j].y);
                m.positions.push_back(o + r * p[j + 1].x + f.normal * p[j + 1].y);
                m.normals.push_back(normalize(r * a.x + f.normal * a.y));
                m.normals.push_back(normalize(r * b.x + f.normal * b.y));
                if (i == n) continue;
                uint32_t q = k + 2 * i;
                if (p[j].x > 0) m.indices.insert(m.indices.end(), {q, q + 2, q + 3});
                if (p[j + 1].x > 0) m.indices.insert(m.indices.end(), {q, q + 3, q + 1});
            }
        }
        add(m);
    }
    void hoop(Vec3 o, Vec3 axis, float radius, float r, Mat mat, int n = 40) const {
        auto f = Basis::from_normal(axis);
        Mesh m = blank(mat);
        for (int i = 0; i <= n; ++i)
            for (int j = 0; j <= 10; ++j) {
                float a = kTwoPi * i / n, b = kTwoPi * j / 10;
                Vec3 d = f.tangent * std::cos(a) + f.bitangent * std::sin(a);
                Vec3 v = d * std::cos(b) + f.normal * std::sin(b);
                m.positions.push_back(o + d * radius + v * r);
                m.normals.push_back(v);
                if (i == n || j == 10) continue;
                uint32_t k = i * 11 + j;
                m.indices.insert(m.indices.end(), {k, k + 11, k + 12, k, k + 12, k + 1});
            }
        add(m);
    }
    // Clevis pin with a retained cap at each end.
    void pin(Vec3 p, Vec3 axis, float half, float r, Mat mat) const {
        axis = normalize(axis);
        lathe(p - axis * half, axis,
              {{0, 0}, {r * .8f, 0}, {r, r * .2f}, {r, 2 * half - r * .2f}, {r * .8f, 2 * half}, {0, 2 * half}}, mat, 20);
    }
    // Double-acting ram: gland, wiper, chromed rod and rod eyes.
    void ram(Vec3 a, Vec3 b, float r, float barrel, Mat body, Mat chrome) const {
        Vec3 d = normalize(b - a), m = lerp(a, b, barrel);
        float len = length(m - a);
        lathe(a, d,
              {{0, r}, {r * .82f, r}, {r, r * 1.2f}, {r, len - r * .9f}, {r * 1.17f, len - r * .85f},
               {r * 1.17f, len - r * .12f}, {r * 1.05f, len}, {r * .6f, len + .004f}},
              body, 28);
        rod(m - d * r, b - d * r * .8f, r * .56f, chrome, 24);
        Vec3 side = std::abs(d.y) < .9f ? Y : X;
        for (Vec3 e : {a, b}) pin(e, side, r * 1.05f, r * .95f, body);
    }
    // Alternating slanted bars clipped to a w by h strip in local XZ, facing -Y.
    void hazard(float w, float h, float pitch, Mat light, Mat dark, float slant = 1) const {
        plate(rect(0, 0, w, h), -.002f, 0, light, 0);
        for (float x = -std::abs(slant) * h - pitch; x < w + std::abs(slant) * h; x += pitch) {
            Poly p{{x, 0}, {x + pitch * .5f, 0}, {x + pitch * .5f + slant * h, h}, {x + slant * h, h}};
            for (float edge : {0.f, w}) {
                Poly q;
                for (size_t i = 0; i < p.size(); ++i) {
                    Vec2 a = p[i], b = p[(i + 1) % p.size()];
                    bool ka = edge > 0 ? a.x <= edge : a.x >= edge, kb = edge > 0 ? b.x <= edge : b.x >= edge;
                    if (ka) q.push_back(a);
                    if (ka != kb) q.push_back(a + (b - a) * ((edge - a.x) / (b.x - a.x)));
                }
                p = q;
            }
            if (p.size() > 2 && std::abs(area(p)) > 1e-5f) plate(p, -.0032f, -.002f, dark, 0);
        }
    }
};

// Interpolated rope or hose. Repeated end knots clamp the spline to its anchors.
void rope(CurveSet& c, std::vector<Vec3> p, float r) {
    p.insert(p.begin(), p.front());
    p.push_back(p.back());
    c.add_strand(p, std::vector<float>(p.size(), r));
}
CurveSet strands(const char* name, Mat mat, PartId part) {
    CurveSet c;
    c.name = name;
    c.type = CurveSet::CurveType::RoundBSpline;
    c.material = mat;
    c.part = part;
    return c;
}

struct Machine {
    AssetGeometry& out;
    Seed seed;
    EnvState env;
    const AssetParams& params;
    float wear = saturate(env.weathering), wet = saturate(env.moisture), burn = saturate(env.burn_severity);
    Vec3 dust{.27f, .205f, .135f};
    Prototype unit;
    std::vector<float> lift; // Hub height of each prototype above the ground
    uint32_t bolt = 0;

    Mat finish(const char* name, Vec3 rgb, float nir, float rough, float metal = 0, float coat = 0,
               Vec3 grime = Vec3(-1)) {
        auto m = out.custom_materials.get(mat_id(B::StandingSeamSteel));
        m.name = name;
        m.mat_class = metal > .5f ? MaterialClass::Conductor : MaterialClass::OpaqueDielectric;
        m.reflectance = Spectrum12::from_rgb_and_nir(rgb, nir);
        m.weathering_tint = grime.x < 0 ? lerp(rgb, dust, .72f) : grime;
        m.roughness = rough;
        m.roughness_variation = .11f;
        m.metallic = metal;
        m.anisotropy = 0;
        m.coat_weight = coat;
        m.coat_roughness = .09f + .16f * wear;
        m.moisture_darkening = .1f;
        m.bump_scale = 340;
        m.bump_strength = .016f;
        m.thermal_emissivity = metal > .5f ? .35f : .92f;
        return out.custom_materials.register_material(m);
    }
    // Two-pack equipment enamel. Ultraviolet chalks the binder with age.
    Mat enamel(const char* name, Vec3 rgb, float nir) {
        float chalk = .09f * wear * saturate(env.age);
        Vec3 c = lerp(rgb, Vec3(luminance(rgb)) * .8f + Vec3(.06f), chalk);
        return finish(name, c, nir, .33f + .22f * wear, 0, .55f - .38f * wear);
    }
    Mat pane(const char* name, float t) {
        auto m = out.custom_materials.get(mat_id(B::ArchitecturalGlass));
        m.name = name;
        m.transmittance = Spectrum12::from_rgb_and_nir(Vec3{.80f, .93f, .90f} * t, .42f * t);
        return out.custom_materials.register_material(m);
    }
    Mat black = finish("Satin black enamel", {.012f, .012f, .013f}, .03f, .55f, 0, .04f);
    Mat rubber = finish("Carbon black rubber", {.026f, .025f, .024f}, .04f, .84f, 0, 0, {.15f, .118f, .082f});
    Mat steel = finish("Mill scale steel", {.17f, .165f, .16f}, .22f, .46f, .62f, 0, {.17f, .085f, .042f});
    Mat chrome = finish("Hard chrome rod", {.66f, .67f, .69f}, .66f, .13f, .97f);
    Mat zinc = finish("Zinc plate", {.45f, .455f, .45f}, .46f, .36f, .85f);
    Mat glass = pane("Laminated cab glass", .74f);
    Mat amber = finish("Amber beacon lens", {.78f, .19f, .006f}, .5f, .2f, 0, .8f);
    Mat red = finish("Red lamp lens", {.45f, .009f, .011f}, .4f, .2f, 0, .8f);
    Mat white = finish("White lamp lens", {.72f, .74f, .76f}, .7f, .18f, 0, .8f);
    Mat cloth = finish("Seat vinyl", {.032f, .031f, .032f}, .12f, .74f);
    PartId fastener = out.register_part("Fasteners", "vehicle.hardware");

    Machine(AssetGeometry& a, Seed s, const AssetParams& p, const EnvState& e) : out(a), seed(s), env(e), params(p) {
        unit.name = "Complete machine";
        unit.meshes.reserve(24);
        Prototype b;
        b.name = "Flanged hex bolt";
        Shop s0{b.meshes.emplace_back(), fastener};
        s0.lathe({}, Z, {{1.0f, -.05f}, {1.0f, .12f}, {.9f, .17f}, {.5f, .17f}}, zinc, 18);
        s0.lathe({}, Z, {{.8f, .16f}, {.8f, .62f}, {.7f, .7f}, {0, .7f}}, zinc, 6);
        bolt = sub(std::move(b));
    }
    // Sub-assemblies instance inside the machine, which itself is placed once
    // so snow, soot and rain act through its instance state.
    uint32_t sub(Prototype p, float hub = 1) {
        uint32_t id = out.add_prototype(std::move(p));
        lift.push_back(hub);
        unit.sub_instances.push_back({id, {}, {}});
        return id;
    }
    void put(uint32_t id, const Mat4& xf) {
        for (auto& g : unit.sub_instances)
            if (g.prototype_index == id) g.add(xf);
    }
    Shop group(const char* name, PartId part) {
        auto& m = unit.meshes.emplace_back();
        m.name = name;
        return {m, part};
    }
    void stud(const Shop& s, Vec3 p, Vec3 n, float r) {
        auto f = Basis::from_normal(n);
        put(bolt, s.frame * Mat4::from_basis(f.tangent, f.bitangent, f.normal, p) * Mat4::scale(r));
    }
    void flange(const Shop& s, Vec3 p, Vec3 n, float radius, int count, float r) {
        auto f = Basis::from_normal(n);
        for (int i = 0; i < count; ++i) {
            float a = kTwoPi * i / count;
            stud(s, p + (f.tangent * std::cos(a) + f.bitangent * std::sin(a)) * radius, n, r);
        }
    }

    // One glazed bay: painted surround, rubber seal, laminated pane.
    void bay(Shop s, const Poly& outer, float border, float thick, Mat paint, PartId window) {
        Poly a = fillet(outer, .05f, 5), b = fillet(inset(outer, border), .06f, 5),
             c = fillet(inset(outer, border + .014f), .05f, 5);
        s.ring(a, b, -thick * .5f, thick * .5f, paint);
        s.ring(b, c, -.007f, .007f, rubber);
        s.as(window).pane(c, 0, glass);
    }
    void floodlight(Shop s, Vec3 p, Vec3 d) {
        d = normalize(d);
        auto l = s.to(Mat4::from_basis(cross(Z, d) / length(cross(Z, d)), d, cross(cross(Z, d) / length(cross(Z, d)), d), p));
        l.box({}, {.13f, .07f, .085f}, black, .014f);
        l.box({0, .036f, 0}, {.112f, .006f, .068f}, white, .002f);
    }
    void beacon(Shop s, Vec3 p) {
        s.lathe(p, Z, {{.055f, -.02f}, {.055f, .025f}, {.045f, .03f}}, black, 28);
        s.lathe(p + Z * .028f, Z, {{.045f, 0}, {.045f, .065f}, {.036f, .09f}, {0, .096f}}, amber, 28);
    }
    void operator_seat(Shop s) {
        s.box({0, 0, .12f}, {.42f, .42f, .24f}, black, .03f);
        s.box({.03f, 0, .30f}, {.47f, .46f, .13f}, cloth, .045f);
        s.to(at({-.22f, 0, .62f}) * Mat4::rotation_y(-.16f)).box({}, {.12f, .45f, .60f}, cloth, .05f);
        s.to(at({-.28f, 0, 1.01f}) * Mat4::rotation_y(-.16f)).box({}, {.09f, .25f, .17f}, cloth, .04f);
    }
    void steering(Shop s, Vec3 foot, Vec3 top, float radius) {
        Vec3 axis = normalize(top - foot);
        s.rod(foot, top, .04f, black, 16);
        s.hoop(top, axis, radius, .015f, black);
        auto f = Basis::from_normal(axis);
        for (int i = 0; i < 3; ++i) {
            float a = kTwoPi * i / 3 + .5f;
            s.rod(top, top + (f.tangent * std::cos(a) + f.bitangent * std::sin(a)) * radius, .012f, black, 8);
        }
    }

    enum class Tread { Chevron, Block, Highway };
    // Loaded pneumatic tire on a disc wheel, outboard face toward +Y. The
    // contact patch is flattened in the hub frame, so placements only steer.
    uint32_t wheel(const char* name, PartId tire, PartId rim, float r, float w, float seat, float squash, float dish,
                   int lugs, float depth, Tread tread, Mat paint, int nuts) {
        Prototype p;
        p.name = name;
        Shop s{p.meshes.emplace_back(), tire};
        float rr = r - depth;
        auto mid = [&](float t) { return lerpf(seat, rr, t); };
        Poly half{{seat, -.39f * w},      {mid(.05f), -.445f * w}, {mid(.22f), -.487f * w}, {mid(.40f), -.5f * w},
                  {mid(.62f), -.497f * w}, {mid(.82f), -.478f * w}, {mid(.94f), -.452f * w}, {rr - .004f, -.40f * w},
                  {rr, -.28f * w}};
        Poly carcass = half;
        for (size_t i = half.size(); i-- > 0;) carcass.push_back({half[i].x, -half[i].y});
        s.lathe({}, Y, carcass, rubber, 96);
        for (float side : sides)
            for (float t : {.13f, .47f, .55f}) s.hoop(Y * (side * w * (t < .2f ? .468f : .499f)), Y, mid(t), .004f, rubber, 72);
        auto block = [&](float t0, float y0, float t1, float y1, float width) {
            auto point = [&](float u, float v, float h) {
                float y = lerpf(y0, y1, u), k = std::abs(2 * y / w);
                float base = rr - .018f - .045f * std::pow(k, 7.f);
                float t = lerpf(t0, t1, u) + (v - .5f) * width * (1.22f - .22f * h) / r;
                return around(t, base + h * (r - rr + .018f)) + Y * y;
            };
            Vec3 core = point(.5f, .5f, .2f);
            s.patch(4, 1, rubber, core, [&](float u, float v) { return point(u, v, 1); });
            for (float v : {0.f, 1.f}) s.patch(4, 1, rubber, core, [&](float u, float h) { return point(u, v, h); });
            for (float u : {0.f, 1.f}) s.patch(1, 1, rubber, core, [&](float v, float h) { return point(u, v, h); });
        };
        for (int i = 0; i < lugs; ++i) {
            float t = kTwoPi * i / lugs, step = kTwoPi / lugs;
            for (float side : sides) {
                float a = t + (side > 0 ? .5f * step : 0);
                if (tread == Tread::Chevron)
                    block(a, -.03f * w * side, a + .62f * step + .16f, .5f * w * side, .31f * step * r);
                else if (tread == Tread::Block) {
                    block(a, .17f * w * side, a + .3f * step, .5f * w * side, .60f * step * r);
                    block(a + .5f * step, .03f * w * side, a + .66f * step, .145f * w * side, .7f * step * r);
                } else {
                    block(a, .37f * w * side, a, .47f * w * side, .8f * step * r);
                    block(a, .13f * w * side, a + .2f * step, .33f * w * side, .82f * step * r);
                }
            }
            if (tread == Tread::Highway) block(t, -.09f * w, t + .2f * step, .09f * w, .82f * step * r);
        }
        float ground = -(r - squash);
        for (auto& v : p.meshes[0].positions) {
            v.y *= 1 + .07f * std::exp(-std::pow((v.z - ground) / (.34f * (r - seat)), 2.f));
            v.z = std::max(v.z, ground);
        }
        geom_ops::compute_normals(p.meshes[0]);
        Shop k{p.meshes.emplace_back(), rim};
        float lip = .415f * w, hub = .3f * seat;
        k.lathe({}, Y,
                {{seat - .004f, lip - .04f}, {seat + .016f, lip - .008f}, {seat + .016f, lip}, {seat, lip + .002f},
                 {seat - .014f, lip - .012f}, {seat - .026f, dish + .01f}, {seat - .036f, dish}, {seat * .66f, dish},
                 {seat * .56f, dish + .026f}, {hub * 1.04f, dish + .026f}, {hub, dish + .034f}, {hub * .94f, dish + .1f},
                 {hub * .8f, dish + .115f}, {0, dish + .118f}},
                paint, 64);
        k.lathe({}, Y, {{0, -.36f * w}, {seat - .05f, -.36f * w}, {seat - .02f, -.41f * w}, {seat + .01f, -.38f * w}}, black, 48);
        for (int i = 0; i < nuts; ++i) {
            Vec3 q = around(kTwoPi * i / nuts, seat * .46f) + Y * (dish + .026f);
            k.lathe(q, Y, {{.021f, 0}, {.021f, .006f}, {.017f, .008f}}, zinc, 12);
            k.lathe(q, Y, {{.0165f, .006f}, {.0165f, .026f}, {.013f, .031f}, {0, .031f}}, zinc, 6);
        }
        for (int i = 0; i < 8; ++i) {
            Vec3 q = around(kTwoPi * (i + .5f) / 8, seat * .79f) + Y * (dish - .001f);
            k.lathe(q, Y, {{seat * .088f, 0}, {seat * .088f, .004f}, {seat * .074f, .005f}}, paint, 20);
            k.lathe(q, Y, {{seat * .075f, .002f}, {0, .002f}}, black, 20);
        }
        return sub(std::move(p), r - squash);
    }

    // Graded ground. Where the sheet dips below the datum it slips under the
    // terrain, so its edge follows the relief instead of a cut line.
    template <class Height, class Color>
    void earth(const char* name, Vec2 lo, Vec2 hi, float step, Mat mat, PartId part, Height height, Color color, float ragged = .35f,
               float feather = .016f) {
        // Thin fringes take on the colour of the soil they are trodden into.
        const auto& under = out.custom_materials.get(out.terrain_hint.ground_material).reflectance;
        Vec4 native{under.to_linear_srgb(), under.nir_850nm()};
        Vec3 drift = Rng(seed.child(name)).unit_sphere() * 19;
        auto& m = out.meshes.emplace_back();
        m.name = name;
        m.default_material = mat;
        m.default_part = part;
        int nx = int((hi.x - lo.x) / step), ny = int((hi.y - lo.y) / step);
        for (int j = 0; j <= ny; ++j)
            for (int i = 0; i <= nx; ++i) {
                Vec3 p{lerpf(lo.x, hi.x, float(i) / nx), lerpf(lo.y, hi.y, float(j) / ny), 0};
                float rim = std::min({p.x - lo.x, hi.x - p.x, p.y - lo.y, hi.y - p.y});
                p.z = lerpf(-.05f, height(p), smoothstep(0, .55f, rim - ragged * saturate(.45f + 1.3f * fbm(p * .62f + drift, 5))));
                uint32_t a = m.positions.size(), b = a + 1, d = a + nx + 1, c = d + 1;
                m.positions.push_back(p);
                m.uvs.push_back({p.x, 0});
                float k = feather > 0 ? smoothstep(-.002f, feather, p.z + .006f * gradient_noise(p * 5)) : 1.f;
                m.vertex_albedo.push_back(native * (1 - k) + color(p) * k);
                if (i < nx && j < ny) m.indices.insert(m.indices.end(), {a, b, c, a, c, d});
            }
        geom_ops::compute_tangents(m);
        geom_ops::ensure_attrs(m);
    }

    void complete(float mass, float splash) {
        out.add_prototype(std::move(unit));
        lift.push_back(0);
        InstanceState st;
        st.snow = saturate(env.snow_load);
        st.scorch = burn;
        st.moisture = .8f * saturate((wet - .35f) / .65f);
        out.instances.push_back({uint32_t(out.prototypes.size() - 1), {Mat4{}}, {st}});
        geom_ops::populate_surface_attrs(out, {.ao_samples = 16, .ao_radius = .8f});
        Vec3 offset = Rng(seed.child("grime")).unit_sphere() * 23;
        for (size_t i = 0; i < out.prototypes.size(); ++i)
            for (auto& m : out.prototypes[i].meshes)
                for (size_t k = 0; k < m.positions.size(); ++k) {
                    auto& a = m.attrs[k];
                    Vec3 p = m.positions[k];
                    a.height_above_ground = std::max(0.f, p.z + lift[i]);
                    float mottle = .6f * gradient_noise(p * 3.1f + offset) + .4f * gradient_noise(p * 14 + offset);
                    float low = std::exp(-a.height_above_ground / splash);
                    a.wear = saturate(wear * (.12f + (1.15f + mottle) * low + .45f * (1 - a.ao)));
                    a.drip_factor *= .55f * wear;
                    a.moisture = .3f * wet * low;
                    a.color_jitter = clampf(a.color_jitter + .3f * mottle, -1, 1);
                }
        out.bounds = geom_ops::compute_asset_bounds(out);
        out.estimated_mass_kg = mass;
    }
};

// X points toward the bumper, Y to the driver. The drum axis climbs toward
// the tail, where the charging hopper sits above the discharge chute.
struct Mixer : Machine {
    using Machine::Machine;
    PartId chassis = out.register_part("Frame rails and axles", "vehicle.chassis");
    PartId tire = out.register_part("Highway and drive tires", "vehicle.tire");
    PartId rim = out.register_part("Disc wheels", "vehicle.wheel");
    PartId cab = out.register_part("Conventional cab and hood", "vehicle.cab");
    PartId window = out.register_part("Cab glazing", "vehicle.glass");
    PartId inside = out.register_part("Passenger compartment", "vehicle.interior");
    PartId bright = out.register_part("Exhaust, tanks and mirrors", "vehicle.trim");
    PartId drum = out.register_part("Mixer drum", "vehicle.drum");
    PartId mount = out.register_part("Drum pedestals and drive", "vehicle.drum_support");
    PartId hopper = out.register_part("Charge hopper and chutes", "vehicle.chute");
    PartId lamp = out.register_part("Lamps", "vehicle.lamp");
    PartId yard = out.register_part("Slurry-stained yard", "ground.gravel");

    Vec3 hue() const {
        auto name = params.get_string("paint", "red");
        if (name == "blue") return {.012f, .058f, .22f};
        if (name == "green") return {.012f, .12f, .045f};
        if (name == "white") return {.60f, .60f, .57f};
        return {.36f, .014f, .010f};
    }
    static constexpr Vec3 cement{.285f, .272f, .245f};
    Mat coat = enamel("Cab enamel", hue(), .45f);
    Mat pale = enamel("Drum base white", {.60f, .595f, .565f}, .6f);
    Mat gray = finish("Cement-dusted steel", {.10f, .10f, .102f}, .13f, .58f, 0, .05f, cement);
    Mat worn = finish("Abraded chute steel", {.24f, .235f, .225f}, .27f, .44f, .55f, 0, cement);
    Mat alloy = finish("Polished aluminium", {.60f, .61f, .62f}, .62f, .22f, .92f);
    Mat silver = enamel("Wheel silver", {.42f, .425f, .43f}, .45f);
    Mat setmix = finish("Hardened concrete", cement, .30f, .9f, 0, 0, {.19f, .175f, .15f});
    CurveSet beads = strands("Drum weld beads", pale, drum), lines = strands("Air and hydraulic lines", black, chassis);

    float hub = .50f, steer = 3.02f, tandem[2]{-1.62f, -2.98f};
    Vec3 base{.62f, 0, 1.92f}, spin = normalize(Vec3{-4.17f, 0, .90f});
    Poly profile{{.36f, .02f},  {.62f, .06f},  {.80f, .19f},  {.90f, .42f}, {1.02f, .78f}, {1.13f, 1.12f}, {1.185f, 1.40f},
                 {1.19f, 1.72f}, {1.17f, 2.05f}, {1.06f, 2.42f}, {.91f, 2.92f}, {.76f, 3.42f}, {.64f, 3.86f}, {.60f, 4.10f}};
    float radius(float h) const {
        // Rolled gores: monotone cubic through the station radii.
        size_t i = 1;
        while (i + 1 < profile.size() && profile[i].y < h) ++i;
        auto slope = [&](size_t k) {
            size_t a = k ? k - 1 : 0, b = std::min(k + 1, profile.size() - 1);
            return (profile[b].x - profile[a].x) / (profile[b].y - profile[a].y);
        };
        Vec2 a = profile[i - 1], b = profile[i];
        float d = b.y - a.y, t = saturate((h - a.y) / d), s = 1 - t;
        return a.x * s * s * (1 + 2 * t) + b.x * t * t * (3 - 2 * t) + d * t * s * (slope(i - 1) * s - slope(i) * t);
    }

    void frame() {
        auto s = group("Chassis", chassis);
        for (float y : sides) {
            s.box({0, y * .43f, .93f}, {8.3f, .012f, .27f}, black, .002f);
            for (float z : {.80f, 1.06f}) s.box({0, y * .395f, z}, {8.3f, .085f, .012f}, black, .002f);
            for (int i = 0; i < 26; ++i) stud(s, {-3.8f + i * .29f, y * .437f, .86f + .13f * (i % 2)}, Y * y, .011f);
        }
        for (float x : {-4.05f, -2.3f, -.6f, .9f, 2.2f, 3.9f}) s.box({x, 0, .93f}, {.09f, .84f, .20f}, black, .01f);
        s.rod({1.9f, 0, .82f}, {-1.45f, 0, .58f}, .055f, black, 18);
        s.rod({1.9f, -.12f, .82f}, {2.75f, -.12f, .9f}, .17f, gray, 24);
        // Tandem housings, walking springs and brake chambers.
        for (float x : tandem) {
            s.rod({x, -.98f, hub}, {x, .98f, hub}, .085f, black, 20);
            s.lathe({x, -.24f, hub}, Y, {{.09f, 0}, {.20f, .06f}, {.245f, .16f}, {.245f, .30f}, {.20f, .42f}, {.09f, .48f}}, black, 32);
            for (float y : sides) {
                s.rod({x + .1f, y * .42f, hub + .12f}, {x + .28f, y * .42f, hub + .12f}, .085f, black, 20);
                for (int k = 0; k < 6; ++k) s.box({x, y * .43f, hub + .12f + k * .018f}, {1.05f - k * .13f, .085f, .015f}, steel, .002f);
            }
        }
        s.box({(tandem[0] + tandem[1]) / 2, 0, .70f}, {.30f, 1.0f, .16f}, black, .03f);
        s.rod({steer, -.92f, hub}, {steer, .92f, hub}, .06f, black, 16);
        for (float y : sides) for (int k = 0; k < 5; ++k) s.box({steer, y * .43f, hub + .10f + k * .017f}, {1.2f - k * .16f, .085f, .014f}, steel, .002f);
        for (int i = 0; i < 4; ++i) {
            float y = -.30f + .05f * i;
            rope(lines, {{1.0f, y, 1.09f}, {-.4f, y + .02f, 1.10f}, {-2.0f, y - .02f, 1.09f}, {-3.7f, y, 1.10f}}, .011f);
        }
        // Rear crossmember, bumper bar, lamps and flaps.
        s.box({-4.14f, 0, .93f}, {.05f, 2.36f, .26f}, gray, .01f);
        s.box({-4.17f, 0, .55f}, {.09f, 2.30f, .11f}, gray, .012f);
        auto band = s.to(plane({-4.216f, 1.15f, .505f}, -Y, Z));
        band.hazard(2.3f, .09f, .20f, white, red, .6f);
        for (float y : sides) {
            s.bar({-4.15f, y * .55f, .58f}, {-4.10f, y * .50f, .85f}, .08f, .03f, black, X);
            for (int i = 0; i < 3; ++i) {
                s.as(lamp).lathe({-4.165f, y * (1.08f - .135f * i), .95f}, -X, {{.058f, 0}, {.058f, .012f}, {.05f, .016f}}, black, 24);
                s.as(lamp).lathe({-4.165f, y * (1.08f - .135f * i), .95f}, -X, {{.050f, .006f}, {.048f, .022f}, {.03f, .03f}, {0, .032f}}, i == 1 ? white : i ? amber : red, 24);
            }
            s.box({-3.60f, y * .97f, .52f}, {.014f, .62f, .60f}, rubber, .003f);
            s.box({-3.60f, y * .97f, .84f}, {.05f, .64f, .05f}, black, .008f);
            s.plate(sector({tandem[1], hub}, .60f, .615f, .95f, 2.65f), y * .66f, y * 1.29f, black, .003f);
            s.plate(sector({tandem[0], hub}, .60f, .615f, .48f, 2.2f), y * .66f, y * 1.29f, black, .003f);
        }
    }

    void running() {
        uint32_t a = wheel("Steer tire", tire, rim, .52f, .32f, .292f, .022f, .085f, 46, .014f, Tread::Highway, silver, 10);
        uint32_t b = wheel("Drive tire, outboard dual", tire, rim, .52f, .275f, .292f, .022f, -.055f, 40, .020f, Tread::Block, silver, 10);
        float turn = deg_to_rad(clampf(params.get_float("steer_deg", 6), -30, 30));
        for (float y : sides) {
            put(a, at({steer, y * 1.09f, hub - .002f}) * Mat4::rotation_z(turn + (y < 0 ? kPi : 0)));
            for (float x : tandem) {
                put(b, at({x, y * 1.135f, hub - .002f}) * Mat4::rotation_z(y < 0 ? kPi : 0));
                put(b, at({x, y * .795f, hub - .002f}) * Mat4::rotation_z(y > 0 ? kPi : 0));
            }
        }
    }

    void sheetmetal() {
        auto s = group("Cab shell", cab);
        // Lower cab, doors and cowl.
        s.plate(fillet({{1.20f, 1.08f}, {2.74f, 1.08f}, {2.84f, 1.30f}, {2.82f, 1.88f}, {1.20f, 1.88f}}, .07f, 6), -1.05f, 1.05f, coat, .045f);
        float sill = 1.88f, top = 2.68f;
        for (float y : sides) {
            auto f = s.to(Y * (y * 1.0f));
            bay(f, {{1.60f, sill - .03f}, {2.745f, sill - .03f}, {2.40f, top}, {1.60f, top}}, .055f, .05f, coat, window);
            f.bar({2.30f, y * .012f, sill + .02f}, {2.30f, y * .012f, top - .05f}, .02f, .022f, black, X);
            f.plate(fillet(rect(1.22f, sill - .03f, 1.62f, top), .04f), -.025f, .025f, coat, .006f);
            auto d = s.to(Y * (y * 1.051f));
            Poly shut = fillet({{1.60f, 1.14f}, {2.60f, 1.14f}, {2.76f, 1.36f}, {2.76f, 1.85f}, {1.60f, 1.85f}}, .06f, 5);
            d.ring(shut, inset(shut, .008f), -.002f, .002f, black);
            d.box({1.72f, y * .012f, 1.72f}, {.16f, .028f, .04f}, black, .008f);
            for (float z : {1.25f, 1.68f}) d.rod({2.775f, y * .008f, z - .05f}, {2.775f, y * .008f, z + .05f}, .014f, coat, 12);
            s.rod({1.56f, y * 1.10f, 1.45f}, {1.56f, y * 1.10f, 2.35f}, .015f, alloy);
            for (float z : {1.45f, 2.35f}) s.rod({1.56f, y * 1.02f, z}, {1.56f, y * 1.10f, z}, .013f, alloy);
        }
        // Two-piece windscreen on a raked header.
        Vec3 foot{2.79f, 1.0f, sill - .02f}, rake{-.375f, 0, top - sill + .02f};
        for (int i = 0; i < 2; ++i) bay(s.to(plane(foot - Y * (1.0f * i), -Y, rake)), rect(0, 0, 1.0f, length(rake)), .04f, .045f, coat, window);
        bay(s.to(plane({1.22f, -.72f, sill}, Y, Z)), rect(0, .12f, 1.44f, .66f), .05f, .05f, coat, window);
        for (float y : sides) s.box({1.225f, y * .86f, 2.28f}, {.05f, .32f, .80f}, coat, .012f);
        s.box({1.225f, 0, 2.62f}, {.05f, 1.6f, .18f}, coat, .01f);
        s.plate(fillet({{1.16f, 2.64f}, {2.50f, 2.62f}, {2.46f, 2.70f}, {2.25f, 2.79f}, {1.85f, 2.84f}, {1.32f, 2.82f}, {1.16f, 2.74f}}, .05f, 5), -1.06f, 1.06f, coat, .06f);
        s.plate(fillet({{2.42f, 2.60f}, {2.68f, 2.55f}, {2.68f, 2.575f}, {2.42f, 2.68f}}, .012f, 3), -1.02f, 1.02f, black, .003f);
        for (int i = 0; i < 5; ++i) s.as(lamp).to(at({2.36f, (i - 2) * (i == 2 ? 0 : .38f), 2.775f})).lathe({}, Vec3{.35f, 0, .94f}, {{.05f, -.02f}, {.045f, .03f}, {.02f, .045f}, {0, .046f}}, amber, 20);
        for (float y : sides) {
            s.as(bright).lathe({1.65f, y * .34f, 2.89f}, X, {{.045f, 0}, {.03f, .05f}, {.028f, .36f}, {.055f, .50f}, {.075f, .53f}, {.065f, .53f}, {0, .40f}}, chrome, 28);
            s.as(bright).box({1.85f, y * .34f, 2.855f}, {.05f, .05f, .05f}, chrome, .01f);
            s.rod({2.80f, y * .45f, 1.95f}, {2.66f, y * .16f, 2.28f}, .007f, black, 8);
            s.bar({2.735f, y * .32f, 2.05f}, {2.60f, y * .06f, 2.40f}, .01f, .022f, rubber, X, .002f);
        }
        bonnet(s);
        // West-coast mirrors on braced stays.
        for (float y : sides) {
            auto m = s.as(bright);
            for (float z : {1.98f, 2.52f}) m.rod({2.62f - (z - 1.98f) * .35f, y * 1.02f, z}, {2.72f, y * 1.33f, z}, .011f, alloy);
            m.rod({2.72f, y * 1.33f, 1.96f}, {2.72f, y * 1.33f, 2.56f}, .011f, alloy);
            auto g = m.to(at({2.72f, y * 1.34f, 2.30f}) * Mat4::rotation_z(y * .18f));
            g.box({}, {.05f, .19f, .42f}, black, .02f);
            g.box({-.026f, 0, 0}, {.003f, .165f, .39f}, chrome, .001f);
            g.box({0, 0, -.31f}, {.05f, .18f, .16f}, black, .02f);
        }
        // Dash, seats and wheel show through the glass.
        auto i = s.as(inside);
        i.box({2.52f, 0, 1.93f}, {.42f, 1.86f, .14f}, black, .05f);
        for (float y : sides) operator_seat(i.to(at({1.72f, y * .55f, 1.56f})));
        steering(i, {2.45f, .55f, 1.75f}, {2.16f, .55f, 2.09f}, .22f);
    }

    void bonnet(Shop s) {
        // One continuous fibreglass skin from the cowl to the grille shell.
        auto skin = [&](float u, float v) {
            float a = kPi * v, t = u;
            float w = lerpf(.86f, .56f, t * t * (3 - 2 * t)), low = lerpf(1.10f, 1.06f, t), high = lerpf(1.93f, 1.70f, t * (.6f + .4f * t));
            float c = std::cos(a), z = std::sin(a);
            float crown = std::copysign(std::pow(std::abs(c), .42f), c), rise = std::pow(std::max(0.f, z), .42f);
            float nose = .035f * std::pow(t, 6.f) * rise * rise;
            return Vec3{lerpf(2.80f, 4.12f, t) - nose, w * crown, low + (high - low) * rise};
        };
        s.patch(28, 60, coat, {3.3f, 0, 1.2f}, skin);
        for (float y : sides) {
            // Fender: arch, crown and the lamp pod ahead of the wheel.
            Poly guard;
            for (int k = 0; k <= 16; ++k) guard.push_back(Vec2{steer, hub} + polar(lerpf(2.95f, 1.22f, k / 16.f), .70f));
            for (Vec2 v : {Vec2{3.58f, 1.19f}, {4.02f, 1.13f}, {4.17f, 1.02f}, {4.19f, .74f}, {3.70f, .72f}}) guard.push_back(v);
            for (int k = 0; k <= 18; ++k) guard.push_back(Vec2{steer, hub} + polar(lerpf(.36f, 2.95f, k / 18.f), .62f));
            s.plate(guard, y * .60f, y * 1.22f, coat, .035f);
            s.plate(sector({steer, hub}, .605f, .625f, .30f, 2.95f), y * .62f, y * 1.225f, black, .003f);
            auto l = s.as(lamp);
            Poly bezel = fillet(rect(-.17f, -.10f, .17f, .10f), .04f, 5);
            auto f = l.to(plane({4.185f, y * .98f, .955f}, -Y, {-.06f, 0, 1}));
            f.plate(bezel, -.012f, .012f, chrome, .004f);
            f.plate(inset(bezel, .018f), .010f, .018f, black, 0);
            for (float x : sides) {
                f.lathe({x * .075f, .016f, 0}, Y, {{.064f, 0}, {.05f, .010f}, {.0f, .015f}}, white, 28);
                f.hoop({x * .075f, .018f, 0}, Y, .064f, .005f, chrome, 28);
            }
            s.as(lamp).box({4.12f, y * 1.19f, 1.075f}, {.12f, .05f, .06f}, amber, .015f);
            // Hood hold-downs and side vents.
            for (int i = 0; i < 6; ++i) s.box({3.05f + i * .06f, y * .823f, 1.50f}, {.022f, .02f, .24f}, black, .006f);
            s.box({3.72f, y * .73f, 1.30f}, {.035f, .05f, .12f}, rubber, .01f);
        }
        // The skin turns in to meet the chromed grille shell.
        s.patch(6, 60, coat, {3.5f, 0, 1.4f}, [&](float u, float v) {
            float a = kPi * v, c = std::cos(a), z = 1.06f + .59f * std::pow(std::max(0.f, std::sin(a)), .30f);
            Vec3 shell{4.115f - .035f * (z - 1.06f), .495f * std::copysign(std::pow(std::abs(c), .30f), c), z};
            return lerp(skin(1, v), shell, u) + X * (.018f * std::sin(kPi * u));
        });
        s.plate(fillet({{4.02f, .74f}, {4.17f, .74f}, {4.14f, 1.10f}, {4.02f, 1.10f}}, .02f, 3), -.66f, .66f, black, .008f);
        for (int i = 0; i < 5; ++i) s.box({4.172f - .006f * i, 0, .82f + .055f * i}, {.012f, 1.1f, .014f}, gray, .003f);
        auto g = s.to(plane({4.125f, 0, 1.06f}, -Y, {-.035f, 0, 1}));
        Poly shell = fillet({{-.52f, 0}, {.52f, 0}, {.50f, .60f}, {-.50f, .60f}}, .09f, 6);
        g.as(bright).ring(shell, inset(shell, .045f), -.05f, .028f, chrome);
        g.plate(inset(shell, .04f), -.04f, -.005f, black, 0);
        for (int i = 0; i < 17; ++i) g.as(bright).bar({-.44f + i * .055f, .008f, .045f}, {-.44f + i * .055f, .008f, .555f}, .010f, .012f, chrome, Y, .002f);
        g.as(bright).box({0, .016f, .30f}, {.95f, .018f, .03f}, chrome, .006f);
        // Straight steel bumper with tow eyes and plate recess.
        Poly blade = fillet({{4.22f, .42f}, {4.36f, .46f}, {4.40f, .60f}, {4.38f, .76f}, {4.22f, .80f}}, .04f, 4);
        s.as(bright).plate(blade, -1.24f, 1.24f, chrome, .012f);
        for (float y : sides) {
            s.box({4.38f, y * .42f, .50f}, {.14f, .035f, .10f}, black, .012f);
            s.box({4.15f, y * .43f, .62f}, {.22f, .09f, .20f}, black, .01f);
            s.as(lamp).lathe({4.385f, y * .86f, .60f}, X, {{.07f, 0}, {.07f, .02f}, {.05f, .026f}, {0, .03f}}, white, 28);
        }
        s.box({4.402f, 0, .61f}, {.012f, .34f, .17f}, black, .004f);
    }

    void trim() {
        auto s = group("Exhaust and tanks", bright);
        for (float y : sides) {
            // Heat-shielded stacks with a turned-out tip.
            Vec3 foot{1.06f, y * .96f, 1.12f};
            s.rod(foot, foot + Z * .40f, .065f, steel, 28);
            s.lathe(foot + Z * .36f, Z, {{.072f, 0}, {.095f, .02f}, {.095f, 1.20f}, {.072f, 1.22f}}, chrome, 36);
            for (int r = 0; r < 11; ++r)
                for (int k = 0; k < 10; ++k) {
                    float a = kTwoPi * (k + .5f * (r % 2)) / 10;
                    Vec3 n{std::cos(a), std::sin(a), 0};
                    s.to(Mat4::from_basis(cross(n, Z), n, Z, foot + Z * (.48f + r * .098f) + n * .0955f)).box({}, {.018f, .0015f, .058f}, black, 0);
                }
            s.lathe(foot + Z * 1.56f, Z, {{.065f, 0}, {.065f, .46f}}, chrome, 32);
            rope(stack, {foot + Z * 2.0f, foot + Z * 2.12f, foot + Vec3{-.05f, y * .05f, 2.24f}, foot + Vec3{-.14f, y * .12f, 2.30f}}, .064f);
            s.bar({1.18f, y * .92f, 2.2f}, {1.04f, y * .92f, 2.2f}, .05f, .02f, black);
            // Saddle tank left, battery and air tanks right.
            s.lathe({y > 0 ? 1.10f : 1.55f, y * .82f, .74f}, X, {{0, 0}, {.22f, .0f}, {.27f, .025f}, {.285f, .06f}, {.285f, y > 0 ? 1.0f : .55f}, {.27f, y > 0 ? 1.035f : .585f}, {.22f, y > 0 ? 1.06f : .61f}, {0, y > 0 ? 1.06f : .61f}}, alloy, 48);
            for (float x : {y > 0 ? 1.32f : 1.68f, y > 0 ? 1.94f : 2.02f}) {
                s.lathe({x - .025f, y * .82f, .74f}, X, {{.287f, 0}, {.293f, .002f}, {.293f, .048f}, {.287f, .05f}}, steel, 48);
            }
            for (float z : {.52f, .84f}) {
                s.box({1.72f, y * 1.12f, z}, {.62f, .16f, .025f}, alloy, .004f);
                for (int i = 0; i < 11; ++i) s.box({1.45f + i * .054f, y * 1.12f, z + .014f}, {.014f, .14f, .008f}, steel, .002f);
            }
            for (float x : {1.45f, 1.99f}) s.box({x, y * 1.10f, .68f}, {.02f, .10f, .36f}, black, .004f);
        }
        s.box({1.24f, -.80f, .76f}, {.46f, .48f, .42f}, black, .02f);
        s.lathe({1.78f, .82f, 1.0f}, Z, {{.05f, 0}, {.05f, .045f}, {.04f, .05f}, {0, .05f}}, chrome, 24);
        // Air cleaner canister on the cowl.
        s.lathe({2.60f, -1.13f, 1.50f}, Z, {{0, 0}, {.10f, 0}, {.125f, .03f}, {.125f, .52f}, {.10f, .55f}, {.06f, .57f}, {.06f, .66f}, {.12f, .68f}, {.12f, .74f}, {.08f, .78f}, {0, .79f}}, chrome, 36);
    }
    CurveSet stack = strands("Exhaust tips", chrome, bright);

    void barrel() {
        auto s = group("Drum fittings", drum);
        auto f = Basis::from_normal(spin);
        // Skin carries its own albedo: helical livery under dried splash.
        auto& m = unit.meshes.emplace_back();
        m.name = "Drum shell";
        m.default_part = drum;
        m.default_material = pale;
        constexpr int nu = 300, nv = 190;
        float h0 = .02f, h1 = 4.10f;
        Vec3 q = Rng(seed.child("splash")).unit_sphere() * 31;
        for (int j = 0; j <= nv; ++j)
            for (int i = 0; i <= nu; ++i) {
                float a = i == nu ? 0 : kTwoPi * i / nu, h = lerpf(h0, h1, float(j) / nv);
                Vec3 d = f.tangent * std::cos(a) + f.bitangent * std::sin(a);
                float r = radius(h), dr = (radius(h + .01f) - radius(h - .01f)) / .02f;
                // Rolled plate flattens a little between the internal flights.
                r += .0035f * gradient_noise(d * 3 + spin * h * 2.2f + q);
                Vec3 p = base + spin * h + d * r;
                m.positions.push_back(p);
                m.normals.push_back(normalize(d - spin * dr));
                m.tangents.push_back(normalize(cross(spin, d)));
                m.uvs.push_back({float(i) / nu, float(j) / nv});
                float turn = a / kTwoPi - h / 2.45f + .14f;
                float phase = std::abs(turn - std::round(turn));
                float band = smoothstep(.150f, .143f, phase) * smoothstep(.35f, .37f, h) * smoothstep(3.62f, 3.60f, h);
                Vec3 c = lerp(Vec3{.58f, .575f, .545f}, hue(), band);
                // Splash is thrown at the mouth and smears round with rotation.
                Vec3 k = p * Vec3{5, 2.2f, 2.2f} + q;
                float splash = fbm(k, 5) + .45f * fbm(p * 13 + q, 3) + .85f * smoothstep(2.0f, 4.1f, h) - .30f + .25f * wear;
                float film = smoothstep(.10f, .75f, splash), lump = smoothstep(.42f, .52f, splash);
                float fleck = smoothstep(.46f, .54f, gradient_noise(p * 14 + q) + .30f * gradient_noise(p * 31) + .16f * h / 4);
                float soil = saturate((.52f * film + .88f * lump + .7f * fleck) * (.35f + wear));
                c = lerp(c, cement * (1 + .3f * gradient_noise(p * 9)), std::min(.95f, soil));
                c = lerp(c, dust, .16f * wear * saturate(.5f - d.z * .6f));
                m.vertex_albedo.emplace_back(c, lerpf(.52f, .30f, soil));
                if (i == nu || j == nv) continue;
                uint32_t b = j * (nu + 1) + i;
                m.indices.insert(m.indices.end(), {b, b + 1, b + nu + 2, b, b + nu + 2, b + nu + 1});
            }
        geom_ops::ensure_attrs(m);
        // Fillet welds: gore seams run around, flight seams climb helically.
        auto point = [&](float a, float h, float lift) { return base + spin * h + (f.tangent * std::cos(a) + f.bitangent * std::sin(a)) * (radius(h) + lift); };
        for (float h : {.42f, 1.12f, 2.05f, 2.92f, 3.86f}) {
            std::vector<Vec3> p;
            for (int i = 0; i <= 96; ++i) p.push_back(point(kTwoPi * i / 96, h, .0f));
            beads.add_strand(p, std::vector<float>(p.size(), .0065f));
        }
        for (int k = 0; k < 2; ++k) {
            std::vector<Vec3> p;
            for (int i = 0; i <= 260; ++i) {
                float h = lerpf(.24f, 4.02f, i / 260.f);
                p.push_back(point(kTwoPi * (h / 1.52f + .5f * k), h, -.001f));
            }
            beads.add_strand(p, std::vector<float>(p.size(), .0055f));
        }
        // Masked coach lines cover the edges of the sprayed band.
        for (float e : sides)
            s.patch(220, 1, black, base + spin * 2, [&](float u, float v) {
                float h = lerpf(.37f, 3.60f, u) + (v - .5f) * .030f;
                return point(kTwoPi * (h / 2.45f - .14f) + kTwoPi * e * .1475f, h, .0016f);
            });
        // Mouth ring, dark interior with the tail of the flights, track ring.
        s.lathe(base, spin, {{.60f, 4.08f}, {.625f, 4.09f}, {.625f, 4.17f}, {.56f, 4.18f}, {.55f, 4.0f}, {.62f, 3.4f}, {0, 3.1f}}, worn, 64);
        for (int k = 0; k < 2; ++k)
            s.patch(48, 1, worn, base + spin * 6, [&](float u, float v) {
                float h = lerpf(3.35f, 4.14f, u), a = kTwoPi * (h / 1.52f + .5f * k);
                return base + spin * h + (f.tangent * std::cos(a) + f.bitangent * std::sin(a)) * lerpf(.54f, .30f, v);
            });
        s.lathe(base + spin * 3.33f, spin, {{.78f, 0}, {.865f, .0f}, {.87f, .012f}, {.87f, .078f}, {.865f, .09f}, {.76f, .09f}}, steel, 96);
        s.lathe(base + spin * -.06f, spin, {{0, 0}, {.30f, 0}, {.36f, .02f}, {.36f, .1f}}, gray, 40);
        flange(s, base + spin * -.06f, -spin, .27f, 12, .013f);
        // Access hatch amidships.
        Vec3 d = normalize(f.tangent * -.05f + Y * .80f + Z * .60f);
        d = normalize(d - spin * dot(d, spin));
        Vec3 c = base + spin * 1.62f + d * 1.193f;
        auto hatch = s.to(Mat4::from_basis(cross(d, -spin), d, -spin, c));
        hatch.plate(fillet(rect(-.20f, -.26f, .20f, .26f), .09f, 6), -.03f, .012f, pale, .008f);
        for (float x : sides) for (float z : {-.17f, 0.f, .17f}) stud(hatch, {x * .16f, .012f, z}, Y, .012f);
    }

    void pedestals() {
        auto s = group("Drum mounts", mount);
        // Front pedestal, planetary drive and hydraulic motor.
        for (float y : sides) {
            s.plate(fillet({{.42f, 1.06f}, {1.02f, 1.06f}, {.98f, 1.7f}, {.92f, 2.12f}, {.70f, 2.12f}, {.62f, 1.7f}}, .05f), y * .40f - .02f, y * .40f + .02f, gray, .004f);
            s.bar({.86f, y * .40f, 2.10f}, {.90f, y * .52f, 2.98f}, .07f, .07f, gray, X);
        }
        s.box({.84f, 0, 1.86f}, {.12f, .82f, .50f}, gray, .02f);
        s.lathe(base - spin * .42f, spin, {{0, 0}, {.10f, 0}, {.11f, .10f}, {.17f, .12f}, {.20f, .17f}, {.20f, .33f}, {.15f, .36f}}, gray, 36);
        s.box({.84f, 0, 1.12f}, {.40f, .98f, .10f}, gray, .012f);
        // Transverse water tank over the drum nose.
        Vec3 tank{.90f, -.98f, 3.18f};
        s.as(bright).lathe(tank, Y, {{0, 0}, {.14f, .012f}, {.24f, .05f}, {.275f, .11f}, {.28f, .16f}, {.28f, 1.80f}, {.275f, 1.85f}, {.24f, 1.91f}, {.14f, 1.948f}, {0, 1.96f}}, alloy, 56);
        for (float y : {-.55f, .55f}) {
            s.lathe(Vec3{.90f, y - .03f, 3.18f}, Y, {{.282f, 0}, {.288f, .002f}, {.288f, .058f}, {.282f, .06f}}, steel, 56);
            s.plate({{.62f, 2.96f}, {1.18f, 2.96f}, {1.14f, 3.05f}, {.90f, 2.92f}, {.66f, 3.05f}}, y - .03f, y + .03f, gray, .003f);
            s.box({.90f, y, 2.96f}, {.56f, .06f, .05f}, gray, .006f);
        }
        s.as(bright).lathe({.90f, .1f, 3.44f}, Z, {{.07f, 0}, {.07f, .05f}, {.055f, .065f}, {0, .066f}}, chrome, 28);
        s.rod({.90f, -.82f, 2.92f}, {.96f, -.70f, 1.10f}, .02f, black, 12);
        // Rear A-frame and trunnion rollers under the track ring.
        Vec3 ring = base + spin * 3.375f;
        for (float y : sides) {
            Vec3 lateral = Y * y, down = normalize(Vec3{spin.z, 0, -spin.x} * -1.f);
            Vec3 n = normalize(lateral * .60f + down * .80f);
            Vec3 c = ring + n * (.87f + .115f);
            s.lathe(c - spin * .06f, spin, {{0, 0}, {.09f, 0}, {.115f, .012f}, {.115f, .108f}, {.09f, .12f}, {0, .12f}}, steel, 36);
            for (float e : sides) s.box(c + spin * (e * .10f) + down * .06f, {.04f, .20f, .26f}, gray, .01f);
            Vec3 seat = c + down * .17f;
            s.box(seat, {.34f, .34f, .05f}, gray, .008f);
            s.bar(seat, {-2.25f, y * .43f, 1.06f}, .10f, .10f, gray, X, .01f);
            s.bar(seat, {-3.25f, y * .43f, 1.06f}, .10f, .10f, gray, X, .01f);
            s.bar(seat, {-2.75f, -y * .43f, 1.10f}, .07f, .05f, gray, X, .006f);
            for (float x : {-2.25f, -3.25f}) s.box({x, y * .43f, 1.08f}, {.26f, .16f, .03f}, gray, .005f);
            // Stays carry the hopper from the track-ring frame.
            s.bar(seat, {-3.86f, y * .62f, 2.62f}, .06f, .08f, gray, X, .006f);
            s.bar({-3.95f, y * .43f, 1.06f}, {-3.86f, y * .62f, 2.62f}, .07f, .07f, gray, X, .006f);
            s.bar({-3.86f, y * .62f, 2.62f}, {-3.84f, y * .60f, 3.42f}, .06f, .06f, gray, X, .006f);
        }
        s.box({-3.86f, 0, 2.62f}, {.07f, 1.3f, .08f}, gray, .008f);
    }

    // Open trough along +X with rolled lips and hinge ears.
    void trough(Shop s, float len, float r0, float r1) {
        for (float t : {0.f, .008f})
            s.patch(10, 26, worn, t > 0 ? Vec3{len / 2, 0, 5} : Vec3{len / 2, 0, -.1f}, [&](float u, float v) {
                float a = kPi * (1.02f + .96f * v), r = lerpf(r0, r1, u) + t;
                return Vec3{len * u, r * std::cos(a), r * std::sin(a)};
            });
        // Set mix lies along the invert in broken patches.
        s.patch(60, 14, setmix, {len / 2, 0, -5}, [&](float u, float v) {
            float a = kPi * (1.24f + .52f * v), r = lerpf(r0, r1, u);
            float rim = std::min({u, 1 - u, v, 1 - v});
            float k = .010f * smoothstep(0, .14f, rim) + .013f * gradient_noise({u * len * 9, v * 5, 3}) - .003f;
            return Vec3{len * u, (r - k) * std::cos(a), (r - k) * std::sin(a)};
        });
        for (float y : sides) s.rod({0, y * r0, -.01f}, {len, y * r1, -.01f}, .013f, worn, 12);
        for (float x : {.06f, len * .5f, len - .06f})
            s.patch(1, 26, gray, {x, 0, 0}, [&](float u, float v) {
                float a = kPi * (1.0f + v), r = lerpf(r0, r1, x / len) + .016f;
                return Vec3{x + .035f * (u - .5f), r * std::cos(a), r * std::sin(a)};
            });
        for (float y : sides) {
            s.box({.0f, y * (r0 + .02f), -.03f}, {.10f, .025f, .08f}, gray, .006f);
            s.box({len, y * (r1 + .02f), -.03f}, {.10f, .025f, .08f}, gray, .006f);
        }
    }

    void discharge() {
        auto s = group("Hopper and chutes", hopper);
        // Charging hopper: flared rectangular mouth, formed throat.
        auto funnel = [&](float u, float v, float t) {
            float a = kTwoPi * u, k = v * v * (3 - 2 * v);
            float c = std::cos(a), z = std::sin(a);
            auto square = [](float x, float p) { return std::copysign(std::pow(std::abs(x), p), x); };
            float p = lerpf(1, .28f, k), w = lerpf(.30f, .62f, k) + t, d = lerpf(.24f, .50f, k) + t;
            return Vec3{lerpf(-3.70f, -3.86f, k) + d * square(c, p), w * square(z, p), lerpf(3.02f, 3.77f, v)};
        };
        s.patch(72, 12, worn, {-3.8f, 0, 9}, [&](float u, float v) { return funnel(u, v, 0); });
        s.patch(72, 12, gray, {-3.8f, 0, 3.4f}, [&](float u, float v) { return funnel(u, v, .012f); });
        std::vector<Vec3> lip;
        for (int i = 0; i <= 72; ++i) lip.push_back(funnel(i / 72.f, 1, .006f));
        rim_bar.add_strand(lip, std::vector<float>(lip.size(), .017f));
        for (float y : sides) s.box({-3.86f, y * .635f, 3.50f}, {.7f, .03f, .06f}, gray, .006f);
        // Collector: wings close round the drum mouth and drop to the spout.
        auto collector = [&](float u, float v, float t) {
            float a = kPi * lerpf(.40f, 1.60f, u), k = std::pow(v, .8f);
            float r = lerpf(.68f, .19f, k) + t;
            return Vec3{lerpf(-3.62f, -3.88f, k) + r * std::cos(a) * .78f, r * std::sin(a), lerpf(2.92f, 1.86f, v)};
        };
        s.patch(48, 14, worn, {0, 0, 2.4f}, [&](float u, float v) { return collector(u, v, 0); });
        s.patch(48, 14, gray, {-3.6f, 0, 2.4f}, [&](float u, float v) { return collector(u, v, .010f); });
        for (float v : {0.f, 1.f}) {
            std::vector<Vec3> edge;
            for (int i = 0; i <= 32; ++i) edge.push_back(collector(i / 32.f, v, .005f));
            rim_bar.add_strand(edge, std::vector<float>(edge.size(), .013f));
        }
        // Slewing post carries the main chute; its extension folds back on top.
        s.rod({-4.00f, 0, 1.02f}, {-4.00f, 0, 1.42f}, .07f, gray, 28);
        s.lathe({-4.00f, 0, 1.36f}, Z, {{.12f, 0}, {.20f, .01f}, {.20f, .05f}, {.12f, .06f}}, gray, 36);
        float yaw = deg_to_rad(clampf(params.get_float("chute_yaw_deg", 128), 60, 300));
        auto c = s.to(at({-4.00f, 0, 1.66f}) * Mat4::rotation_z(yaw) * Mat4::rotation_y(.24f));
        trough(c.to(at({-.20f, 0, .06f})), 1.42f, .25f, .22f);
        // The fold-over section rides inverted, hinge ears aligned at the tip.
        trough(c.to(at({1.21f, 0, .10f}) * Mat4::rotation_y(-2.45f)), .90f, .215f, .20f);
        s.ram({-4.02f, 0, 1.12f}, c.frame.transform_point({.62f, 0, -.16f}), .036f, .55f, black, chrome);
        // Spare add-on sections hang from the fender rail.
        trough(s.to(at({-2.05f, -1.12f, 1.36f}) * Mat4::rotation_x(1.25f)), 1.15f, .20f, .18f);
        for (float x : {-1.85f, -1.1f}) s.bar({x, -.46f, 1.10f}, {x, -1.02f, 1.16f}, .06f, .04f, gray);
        // Ladder, landing and rail beside the hopper.
        auto l = s.as(mount);
        Vec3 foot{-4.24f, -.92f, .70f}, head{-4.02f, -.92f, 2.70f};
        for (float y : {-.19f, .19f}) l.rod(foot + Y * y, head + Vec3{.01f, y, .85f}, .018f, gray);
        for (int i = 0; i < 9; ++i) {
            Vec3 p = lerp(foot, head, (i + .3f) / 9);
            l.rod(p - Y * .19f, p + Y * .19f, .014f, worn, 10);
        }
        l.box({-3.76f, -.92f, 2.70f}, {.46f, .46f, .03f}, gray, .004f);
        for (int i = 0; i < 9; ++i) l.box({-3.96f + i * .05f, -.92f, 2.72f}, {.010f, .43f, .018f}, worn, .002f);
        for (float x : {-3.56f}) l.rod({x, -1.13f, 2.70f}, {x, -1.13f, 3.52f}, .016f, gray);
        for (float z : {3.12f, 3.52f}) l.rod({-3.56f, -1.13f, z}, {-4.0f, -1.11f, z}, .016f, gray);
        l.bar({-3.6f, -.70f, 2.68f}, {-3.88f, -.60f, 2.4f}, .05f, .05f, gray);
        // Rear control station and wash-down hose.
        l.box({-4.16f, .92f, 1.34f}, {.16f, .30f, .36f}, black, .02f);
        for (int i = 0; i < 4; ++i) {
            l.rod({-4.24f, .83f + i * .06f, 1.40f}, {-4.31f, .83f + i * .06f, 1.47f}, .007f, zinc, 8);
            l.lathe({-4.31f, .83f + i * .06f, 1.47f}, Vec3{-.7f, 0, .7f}, {{.014f, -.01f}, {.016f, .008f}, {.0f, .02f}}, i % 2 ? red : black, 14);
        }
        for (int i = 0; i < 4; ++i) l.hoop({-4.17f - .022f * i, -.50f, 1.42f}, X, .15f - .006f * i, .012f, black, 36);
    }
    CurveSet rim_bar = strands("Rolled lips", worn, hopper);

    void ground() {
        auto& t = out.terrain_hint;
        t.ground_material = t.accent_material = mat_id(B::GravelRoad);
        t.slope_deg = 0;
        t.relief_amplitude = .10f;
        t.scatter_grass = false;
        t.accent_radius = 4;
        t.patch_radius = 32;
        t.preferred_camera_dist = 12;
        t.preferred_target_z = 1.75f;
        CutoutVolume pad;
        pad.half_extents = {4.8f, 1.7f, .1f};
        pad.target_z = -.004f;
        pad.blend_width = 3;
        out.cutouts.push_back(pad);
        Vec3 q = Rng(seed.child("yard")).unit_sphere() * 30;
        auto track = [&](Vec3 p) {
            float d = std::min(std::abs(std::abs(p.y) - .97f + .04f * gradient_noise(p * .4f + q)), 1.f);
            return 1 - smoothstep(.30f, .42f, d);
        };
        auto slurry = [&](Vec3 p) {
            Vec2 d{p.x + 4.35f, p.y - 1.0f};
            return smoothstep(.30f, .42f, .95f - .75f * length(d) + .55f * fbm(p * 1.7f + q, 4));
        };
        earth("Slurry-stained yard", {-4.9f, -1.75f}, {4.7f, 1.95f}, .042f, mat_id(B::GravelRoad), yard,
              [&](Vec3 p) {
                  float r = track(p);
                  return .002f + (1 - r) * .016f * (.6f + fbm(p * 1.4f + q, 4)) + .006f * gradient_noise(p * 15) * (1 - slurry(p)) + .008f * slurry(p);
              },
              [&](Vec3 p) {
                  float n = fbm(p * .8f + q, 4), s = slurry(p);
                  Vec3 c = Vec3{.185f, .162f, .134f} * (1 + .35f * n - .20f * track(p)) * (1 - .35f * wet);
                  c = lerp(c, Vec3{.31f, .30f, .275f} * (1 + .3f * n), .85f * s);
                  return Vec4{c, lerpf(.21f, .32f, s)};
              });
    }

    void build() {
        frame();
        running();
        sheetmetal();
        trim();
        barrel();
        pedestals();
        discharge();
        for (auto* c : {&beads, &lines, &stack, &rim_bar}) unit.curves.push_back(std::move(*c));
        ground();
        complete(13900, .5f);
    }
};

bool generate(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out = {};
    out.asset_name = "concrete_mixer_drum_truck";
    out.category = "vehicle.construction";
    Mixer(out, seed, params, env).build();
    return true;
}
} // namespace
SIERRA_DEFINE_ASSET("concrete_mixer_drum_truck", "vehicle.construction",
                    "Three-axle ready-mix truck with tilted drum, charge hopper, water tank and folding chute", generate)
