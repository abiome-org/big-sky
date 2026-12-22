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

// X points out of the carrier cab. The superstructure is authored with its
// boom along +X and slewed about the ring between the third and fourth axles.
struct AllTerrain : Machine {
    using Machine::Machine;
    PartId carrier = out.register_part("Carrier frame and deck", "vehicle.chassis");
    PartId tire = out.register_part("Crane carrier tires", "vehicle.tire");
    PartId rim = out.register_part("Disc wheels", "vehicle.wheel");
    PartId cab = out.register_part("Carrier cab", "vehicle.cab");
    PartId window = out.register_part("Cab glazing", "vehicle.glass");
    PartId inside = out.register_part("Cab interiors", "vehicle.interior");
    PartId outrigger = out.register_part("Outrigger beams and jacks", "vehicle.outrigger");
    PartId crib = out.register_part("Hardwood cribbing", "ground.cribbing");
    PartId turret = out.register_part("Slewing superstructure", "vehicle.turret");
    PartId ballast = out.register_part("Counterweight slabs", "vehicle.counterweight");
    PartId arm = out.register_part("Telescopic boom", "vehicle.boom");
    PartId hydraulic = out.register_part("Luffing ram and jacks", "vehicle.hydraulics");
    PartId rigging = out.register_part("Hoist rope and hook block", "vehicle.rigging");
    PartId lamp = out.register_part("Lamps and mirrors", "vehicle.lamp");
    PartId pad = out.register_part("Crane hardstand", "ground.gravel");

    Mat coat = enamel("Crane yellow", params.get_string("paint", "yellow") == "red" ? Vec3{.38f, .013f, .009f} : Vec3{.67f, .275f, .004f}, .62f);
    Mat slate = enamel("Turret charcoal", {.034f, .036f, .039f}, .05f);
    Mat chassis = enamel("Chassis gray", {.085f, .088f, .092f}, .11f);
    Mat pale = enamel("Boom section gray", {.36f, .37f, .37f}, .40f);
    Mat alloy = finish("Fender aluminium", {.50f, .51f, .52f}, .53f, .33f, .88f);
    Mat wire = finish("Greased wire rope", {.13f, .125f, .12f}, .17f, .5f, .6f);
    Mat wood = timber();
    float hub = .69f;
    std::array<float, 5> axles{4.25f, 2.55f, -1.05f, -2.70f, -4.35f};
    float luff = deg_to_rad(clampf(params.get_float("boom_angle_deg", 53), 12, 80));
    float slew = deg_to_rad(params.get_float("slew_deg", 152));
    float reach = clampf(params.get_float("boom_length", 17.7f), 12, 42);
    Vec3 pivot{-1.55f, 0, 3.02f}, along{std::cos(luff), 0, std::sin(luff)}, up{-std::sin(luff), 0, std::cos(luff)};
    Mat4 upper = at({-2.45f, 0, 0}) * Mat4::rotation_z(slew);
    CurveSet ropes = strands("Hoist rope", wire, rigging), hoses = strands("Hydraulic hoses", black, hydraulic);

    Mat timber() {
        auto m = out.custom_materials.get(mat_id(B::WeatheredTimber));
        m.name = "Oak cribbing";
        m.reflectance = Spectrum12::from_rgb_and_nir({.205f, .142f, .082f}, .33f);
        return out.custom_materials.register_material(m);
    }

    void frame() {
        auto s = group("Carrier", carrier);
        s.box({-.85f, 0, 1.08f}, {11.9f, 1.06f, .52f}, chassis, .02f);
        s.box({5.4f, 0, .92f}, {1.5f, 1.0f, .30f}, chassis, .02f);
        // Deck sheets, rubbing strips and chequer cleats.
        for (Vec2 r : {Vec2{-6.75f, -5.25f}, {-5.22f, -.2f}, {1.55f, 3.10f}, {3.13f, 4.95f}}) {
            s.box({(r.x + r.y) * .5f, 0, 1.485f}, {r.y - r.x, 2.84f, .045f}, chassis, .006f);
            for (float y : sides) {
                s.box({(r.x + r.y) * .5f, y * 1.43f, 1.45f}, {r.y - r.x, .03f, .14f}, coat, .006f);
                for (float x = r.x + .06f; x < r.y - .04f; x += .115f)
                    for (float q : {1.02f, 1.18f, 1.34f})
                        s.to(at({x, y * q, 1.509f}) * Mat4::rotation_z(int(q * 100) % 4 ? .8f : -.8f)).box({}, {.07f, .014f, .005f}, chassis, .002f);
            }
        }
        for (float y : sides) {
            for (float x : axles) {
                s.plate(sector({x, hub}, .765f, .78f, .52f, kPi - .52f, 18), y * .98f, y * 1.47f, black, .003f);
                s.box({x, y * 1.02f, 1.36f}, {.10f, .22f, .08f}, black, .01f);
            }
            // Lockers, tanks and steps between the axle groups.
            s.box({1.55f - 2.0f, y * 1.16f, .98f}, {.10f, .5f, .7f}, chassis, .01f);
            s.box({-5.52f, y * 1.12f, 1.05f}, {.62f, .62f, .74f}, coat, .025f);
            s.box({-5.52f, y * 1.435f, 1.05f}, {.54f, .01f, .64f}, coat, .004f);
            s.box({-5.52f, y * 1.446f, 1.28f}, {.12f, .02f, .035f}, black, .006f);
        }
        for (float x : axles) {
            s.rod({x, -1.04f, hub}, {x, 1.04f, hub}, .085f, black, 20);
            s.lathe({x, -.24f, hub}, Y, {{.1f, 0}, {.20f, .08f}, {.24f, .18f}, {.24f, .30f}, {.20f, .40f}, {.1f, .48f}}, black, 28);
            for (float y : sides) {
                s.ram({x + .17f, y * .72f, hub + .04f}, {x + .17f, y * .60f, 1.30f}, .055f, .55f, black, chrome);
                s.lathe({x, y * .94f, hub}, Y * -y, {{.17f, 0}, {.17f, .14f}, {.11f, .17f}, {.0f, .17f}}, black, 24);
            }
        }
        // Rear cross-beam with chevrons, lamps and pintle.
        s.box({-6.80f, 0, 1.16f}, {.10f, 2.86f, .56f}, chassis, .015f);
        s.to(plane({-6.852f, 1.42f, .91f}, -Y, Z)).hazard(2.84f, .20f, .28f, white, red, .8f);
        for (float y : sides)
            for (int i = 0; i < 3; ++i) {
                s.as(lamp).box({-6.86f, y * (1.28f - .19f * i), 1.30f}, {.035f, .17f, .13f}, black, .008f);
                s.as(lamp).box({-6.88f, y * (1.28f - .19f * i), 1.30f}, {.012f, .145f, .105f}, i == 0 ? amber : i == 1 ? red : white, .004f);
            }
        s.pin({-6.93f, 0, 1.12f}, Z, .13f, .028f, steel);
        for (float z : {1.04f, 1.20f}) s.box({-6.91f, 0, z}, {.14f, .18f, .03f}, steel, .008f);
        carrier_engine(s);
        // Flush hatches and folding lashing rings in the rear deck.
        for (float x : {-5.75f, -4.55f})
            for (float y : sides) {
                auto h = s.to(Mat4::from_basis(X, -Z, Y, {x, y * .50f, 1.509f}));
                Poly lid = fillet(rect(-.36f, -.27f, .36f, .27f), .05f, 5);
                h.ring(lid, inset(lid, .014f), -.002f, .004f, black);
                h.box({.24f, -.004f, 0}, {.05f, .012f, .14f}, black, .004f);
                for (float e : sides) stud(h, {-.30f, -.001f, e * .20f}, -Y, .012f);
            }
        for (float x : {-6.45f, -5.15f, -3.85f, 1.70f})
            for (float y : sides) {
                s.box({x, y * 1.28f, 1.511f}, {.16f, .11f, .008f}, steel, .003f);
                s.to(at({x, y * 1.28f, 1.522f}) * Mat4::rotation_x(y * .35f)).hoop({}, Z, .042f, .009f, zinc, 22);
            }
        // Slewing ring, bolted to a deep pedestal.
        Vec3 c = upper.transform_point({});
        s.lathe(c + Z * 1.30f, Z, {{1.02f, 0}, {.90f, .16f}, {.90f, .24f}, {1.0f, .25f}, {1.0f, .30f}, {.96f, .31f}, {.96f, .345f}, {.7f, .35f}}, chassis, 96);
        for (int i = 0; i < 44; ++i) {
            float a = kTwoPi * i / 44;
            stud(s, c + Vec3{.955f * std::cos(a), .955f * std::sin(a), 1.60f}, Z, .017f);
        }
    }

    void carrier_engine(Shop s) {
        // Carrier engine cover behind the cab with side louvres and fan grille.
        s.plate(fillet({{3.18f, 1.50f}, {4.86f, 1.50f}, {4.86f, 2.34f}, {4.70f, 2.42f}, {3.42f, 2.36f}, {3.18f, 2.20f}}, .08f, 6), -1.02f, 1.02f, coat, .05f);
        for (float y : sides) {
            auto f = s.to(at({0, y * 1.022f, 0}) * (y > 0 ? Mat4::rotation_z(kPi) : Mat4{}));
            float m = y > 0 ? -1.f : 1.f;
            Poly mouth = fillet(m > 0 ? rect(3.42f, 1.64f, 4.58f, 2.16f) : rect(-4.58f, 1.64f, -3.42f, 2.16f), .04f, 5);
            f.plate(mouth, -.003f, .005f, black, 0);
            f.ring(fillet(m > 0 ? rect(3.39f, 1.61f, 4.61f, 2.19f) : rect(-4.61f, 1.61f, -3.39f, 2.19f), .06f, 5), mouth, -.014f, .004f, slate);
            for (int i = 0; i < 12; ++i) f.to(at({m * 4.0f, -.012f, 1.66f + i * .042f}) * Mat4::rotation_x(.7f)).box({}, {1.14f, .032f, .005f}, slate, .001f);
        }
        for (float x : {3.75f, 4.35f}) {
            float z = lerpf(2.365f, 2.415f, (x - 3.42f) / 1.28f);
            s.lathe({x, -.30f, z - .02f}, Z, {{.27f, 0}, {.27f, .04f}, {.24f, .045f}, {.24f, .02f}, {0, .02f}}, black, 40);
            for (float r : {.06f, .12f, .18f, .235f}) s.hoop({x, -.30f, z + .025f}, Z, r, .005f, zinc, 36);
        }
        s.lathe({4.72f, .82f, 2.38f}, Z, {{.085f, 0}, {.085f, .62f}, {.06f, .66f}, {.06f, .82f}, {.052f, .82f}, {.052f, .6f}, {0, .6f}}, steel, 32);
        s.lathe({3.42f, .70f, 2.33f}, Z, {{.06f, 0}, {.06f, .06f}, {.13f, .08f}, {.13f, .22f}, {.10f, .25f}, {0, .255f}}, black, 32);
        // Deck furniture: sling lockers, timber dunnage and boarding rails.
        s.box({2.30f, -.86f, 1.71f}, {1.30f, .74f, .40f}, slate, .02f);
        s.box({2.30f, -.86f, 1.925f}, {1.33f, .77f, .03f}, slate, .008f);
        for (int i = 0; i < 6; ++i) s.as(crib).box({2.28f + .02f * (i % 3), .56f + .22f * (i % 3), 1.575f + .14f * (i / 3)}, {1.36f, .19f, .13f}, wood, .012f);
        for (float x : {1.75f, 2.85f}) s.bar({x, .42f, 1.79f}, {x, 1.17f, 1.79f}, .05f, .006f, amber);
        for (float y : sides) {
            for (float x : {1.65f, 3.05f}) s.rod({x, y * 1.38f, 1.5f}, {x, y * 1.38f, 2.12f}, .015f, zinc);
            s.rod({1.65f, y * 1.38f, 2.12f}, {3.05f, y * 1.38f, 2.12f}, .015f, zinc);
            for (float z : {.62f, .94f, 1.24f}) s.box({1.72f, y * 1.40f, z}, {.42f, .16f, .025f}, chassis, .004f);
            for (float x : {1.52f, 1.92f}) s.box({x, y * 1.36f, 1.0f}, {.014f, .06f, .92f}, chassis, .003f);
        }
        s.as(cab).lathe({1.12f, 1.02f, .62f}, X * -1.f, {{0, 0}, {.24f, .01f}, {.29f, .05f}, {.29f, .95f}, {.24f, 1.0f}, {0, 1.01f}}, alloy, 44);
    }

    void running() {
        uint32_t id = wheel("16.00 R25 on disc wheel", tire, rim, .715f, .41f, .335f, .025f, .035f, 32, .024f, Tread::Block, pale, 12);
        // Crab-capable axle pairs hold a little lock at each end.
        std::array<float, 5> lock{.13f, .09f, 0, -.035f, -.07f};
        for (size_t i = 0; i < axles.size(); ++i)
            for (float y : sides) put(id, at({axles[i], y * 1.235f, hub}) * Mat4::rotation_z(lock[i] + (y < 0 ? kPi : 0)));
    }

    void carrier_cab() {
        auto s = group("Carrier cab", cab);
        // Low full-width cab, hung ahead of the first axle.
        s.plate(fillet({{5.12f, .74f}, {6.72f, .62f}, {6.98f, .80f}, {7.04f, 1.30f}, {7.0f, 1.72f}, {5.12f, 1.72f}}, .07f, 6), -1.34f, 1.34f, coat, .05f);
        s.plate(fillet({{5.12f, 2.68f}, {6.60f, 2.68f}, {6.56f, 2.82f}, {6.30f, 2.92f}, {5.30f, 2.93f}, {5.12f, 2.86f}}, .06f, 6), -1.32f, 1.32f, coat, .07f);
        float sill = 1.70f, head = 2.71f;
        Vec3 rake{-.42f, 0, head - sill};
        for (float y : sides) {
            auto f = s.to(Y * (y * 1.285f));
            bay(f, {{5.66f, sill}, {6.985f, sill}, {6.58f, head}, {5.66f, head}}, .05f, .05f, slate, window);
            bay(f, {{5.14f, sill}, {5.66f, sill}, {5.66f, head}, {5.14f, head}}, .05f, .05f, slate, window);
            auto d = s.to(Y * (y * 1.341f));
            Poly shut = fillet({{5.66f, .84f}, {6.42f, .80f}, {6.55f, 1.05f}, {6.62f, 1.68f}, {5.66f, 1.68f}}, .06f, 5);
            d.ring(shut, inset(shut, .009f), -.002f, .002f, black);
            d.box({5.80f, y * .012f, 1.56f}, {.17f, .028f, .04f}, black, .008f);
            s.rod({5.60f, y * 1.39f, 1.15f}, {5.60f, y * 1.39f, 2.35f}, .016f, zinc);
            for (float z : {1.15f, 2.35f}) s.rod({5.60f, y * 1.30f, z}, {5.60f, y * 1.39f, z}, .014f, zinc);
            for (float z : {.50f, .74f}) s.box({6.02f, y * 1.25f, z}, {.50f, .20f, .03f}, black, .006f);
            // Bracketed coach mirrors ahead of the raked pillars.
            rope(hoses, {{6.62f, y * 1.28f, 2.72f}, {6.95f, y * 1.42f, 2.72f}, {7.08f, y * 1.52f, 2.62f}, {7.08f, y * 1.53f, 2.40f}}, .018f);
            auto m = s.as(lamp).to(at({7.08f, y * 1.54f, 2.18f}) * Mat4::rotation_z(y * .2f));
            m.box({}, {.09f, .22f, .46f}, black, .03f);
            m.box({-.046f, 0, 0}, {.003f, .19f, .42f}, chrome, .001f);
            // Headlamp clusters in the bumper corners.
            auto l = s.as(lamp).to(plane({7.0f, y * 1.02f, .98f}, -Y, {.05f, 0, 1}));
            Poly bezel = fillet(rect(-.24f, -.10f, .24f, .10f), .05f, 5);
            l.plate(bezel, -.01f, .035f, black, .006f);
            for (float x : {-.13f, .02f}) {
                l.lathe({x, .034f, 0}, Y, {{.066f, 0}, {.05f, .012f}, {0, .017f}}, white, 26);
                l.hoop({x, .036f, 0}, Y, .067f, .005f, chrome, 26);
            }
            l.box({.155f, .038f, 0}, {.09f, .012f, .13f}, amber, .005f);
            s.rod({6.99f, y * .42f, 1.86f}, {6.84f, y * .06f, 2.24f}, .008f, black, 8);
            s.bar({6.93f, y * .24f, 1.92f}, {6.72f, y * .02f, 2.42f}, .010f, .026f, rubber, X, .002f);
        }
        bay(s.to(plane({7.0f, 1.26f, sill}, -Y, rake)), rect(0, 0, 2.52f, length(rake)), .05f, .05f, slate, window);
        s.box({5.14f, 0, 2.2f}, {.05f, 2.5f, 1.0f}, coat, .01f);
        // Grille slot, lower valance and road number recess.
        auto n = s.to(plane({7.043f, 0, 1.36f}, -Y, Z));
        n.plate(fillet(rect(-.78f, -.13f, .78f, .13f), .05f, 5), -.02f, .006f, black, 0);
        for (int i = 0; i < 5; ++i) n.box({0, .010f, -.09f + i * .045f}, {1.50f, .012f, .012f}, slate, .003f);
        s.to(plane({6.95f, -1.30f, .545f}, Y, Z)).hazard(2.6f, .12f, .24f, coat, black, .8f);
        s.box({6.86f, 0, .60f}, {.12f, 2.62f, .14f}, slate, .02f);
        for (float y : sides) s.pin({6.98f, y * .52f, .62f}, Z, .07f, .025f, steel);
        beacon(s.as(lamp), {5.42f, .92f, 2.94f});
        beacon(s.as(lamp), {5.42f, -.92f, 2.94f});
        s.box({5.9f, 0, 2.95f}, {.62f, .84f, .07f}, slate, .02f);
        auto i = s.as(inside);
        i.box({6.62f, 0, 1.74f}, {.52f, 2.3f, .16f}, black, .05f);
        for (float y : sides) operator_seat(i.to(at({5.70f, y * .72f, 1.42f})));
        steering(i, {6.50f, .72f, 1.60f}, {6.24f, .72f, 1.98f}, .22f);
    }

    void outriggers() {
        auto s = group("Outriggers", outrigger);
        auto t = group("Cribbing", crib);
        float spread = clampf(params.get_float("outrigger_spread", 3.55f), 1.6f, 4.0f);
        for (float x : {.72f, -6.28f}) {
            s.box({x, 0, 1.08f}, {.86f, 2.86f, .50f}, chassis, .02f);
            for (float y : sides) {
                // Paired beams pass each other inside the box.
                float o = x + y * .20f;
                auto tube = [&](float a, float b, float w, Mat m) {
                    Poly q = fillet(rect(-w * .46f, -w * .54f, w * .46f, w * .54f), .025f, 4), p = inset(q, .014f);
                    auto f = s.to(at({o, 0, 1.08f}));
                    f.ring(q, p, std::min(y * a, y * b), std::max(y * a, y * b), m);
                };
                tube(1.2f, 1.46f, .37f, coat);
                tube(1.0f, 2.55f, .33f, coat);
                tube(2.2f, spread + .12f, .285f, pale);
                s.box({o, y * (spread + .12f), 1.08f}, {.27f, .02f, .31f}, pale, .004f);
                // Reflective chevrons face the traffic side of each beam.
                for (float e : sides) {
                    auto f = s.to(at({o + e * .153f, y > 0 ? 1.52f : -2.48f, .985f}) * Mat4::rotation_z(e > 0 ? kHalfPi : -kHalfPi) * at({e > 0 ? 0 : -.96f, 0, 0}));
                    f.hazard(.96f, .19f, .24f, coat, black, .8f);
                }
                Vec3 j{o, y * spread, 0};
                s.lathe(j + Z * .62f, Z, {{.10f, 0}, {.135f, .01f}, {.135f, .80f}, {.115f, .83f}, {.115f, .90f}, {0, .905f}}, coat, 36);
                s.as(hydraulic).rod(j + Z * .33f, j + Z * .66f, .082f, chrome, 28);
                s.lathe(j + Z * .245f, Z, {{0, 0}, {.29f, 0}, {.31f, .015f}, {.31f, .035f}, {.14f, .075f}, {.12f, .12f}, {.09f, .13f}}, steel, 40);
                flange(s, j + Z * .70f, Z, .165f, 6, .013f);
                s.box({o, y * (spread + .02f), 1.08f}, {.30f, .30f, .34f}, pale, .012f);
                rope(hoses, {{o + .10f, y * 2.5f, 1.26f}, {o + .13f, y * (spread - .5f), 1.29f}, {o + .13f, y * (spread - .1f), 1.40f}, {o + .08f, y * spread, 1.46f}}, .013f);
                // Alternate courses of hardwood spread the jack load.
                Rng rng(seed.child("crib", (x > 0 ? 2 : 0) + (y > 0)));
                float yaw = rng.range(-.09f, .09f);
                auto c = t.to(at(j) * Mat4::rotation_z(yaw));
                for (int layer = 0; layer < 2; ++layer)
                    for (int k = 0; k < 5; ++k) {
                        float offset = (k - 2) * .232f, slip = rng.range(-.035f, .035f), tone = rng.range(-.6f, .6f);
                        Mesh m = geom_ops::make_beveled_box(layer ? Vec3{.58f, .108f, .065f} : Vec3{.108f, .58f, .070f}, .012f, wood, crib);
                        geom_ops::append_mesh(c.mesh, m, c.frame * at(layer ? Vec3{slip, offset, .178f} : Vec3{offset, slip, .042f}), tone);
                    }
            }
        }
    }

    // Upper cab, engine side and winch deck, boom along +X.
    void superstructure() {
        auto s = group("Superstructure", turret).to(upper);
        s.plate(fillet({{-3.35f, 1.655f}, {1.32f, 1.655f}, {1.44f, 1.74f}, {1.36f, 1.92f}, {-3.35f, 1.92f}}, .05f, 4), -.92f, .92f, slate, .015f);
        // Twin flame-cut cheeks take the boom foot pin and the ram trunnion.
        Poly cheek = fillet({{-3.1f, 1.90f}, {1.22f, 1.90f}, {1.22f, 2.20f}, {.90f, 2.36f}, {-.30f, 2.36f}, {-1.05f, 3.12f}, {-1.32f, 3.38f}, {-1.78f, 3.38f}, {-2.02f, 3.05f}, {-2.7f, 2.62f}, {-3.1f, 2.52f}}, .10f, 6);
        for (float y : sides) {
            s.plate(cheek, y * .40f, y * .455f, coat, .008f);
            s.lathe(pivot + Y * (y * .455f), Y * y, {{.22f, 0}, {.22f, .02f}, {.13f, .025f}, {.13f, .06f}, {0, .062f}}, steel, 36);
            flange(s, pivot + Y * (y * .475f), Y * y, .18f, 8, .014f);
            s.lathe(Vec3{.98f, y * .455f, 2.12f}, Y * y, {{.16f, 0}, {.16f, .02f}, {.10f, .025f}, {.10f, .05f}, {0, .052f}}, steel, 32);
        }
        for (float x : {-2.9f, -.6f}) s.box({x, 0, 2.12f}, {.06f, .82f, .40f}, coat, .008f);
        // Service housing opposite the operator.
        s.plate(fillet({{-2.62f, 1.92f}, {.92f, 1.92f}, {.92f, 2.52f}, {.62f, 2.74f}, {-2.62f, 2.74f}}, .08f, 6), -1.40f, -.50f, coat, .04f);
        auto f = s.to(Y * -1.402f);
        for (float x : {-2.05f, -.95f, .15f}) {
            Poly door = fillet(rect(x - .50f, 2.0f, x + .50f, 2.66f), .05f, 5);
            f.ring(door, inset(door, .008f), -.002f, .002f, black);
            f.box({x + .36f, -.012f, 2.34f}, {.05f, .024f, .13f}, black, .008f);
            for (int i = 0; i < 7; ++i) f.to(at({x - .10f, -.008f, 2.14f + i * .05f}) * Mat4::rotation_x(.7f)).box({}, {.56f, .026f, .005f}, slate, .001f);
        }
        s.lathe({-1.9f, -.95f, 2.72f}, Z, {{.08f, 0}, {.08f, .34f}, {.055f, .38f}, {.055f, .60f}, {.047f, .60f}, {.047f, .4f}, {0, .4f}}, steel, 28);
        for (int i = 0; i < 12; ++i) s.box({-.86f + i * .05f, -.95f, 2.75f}, {.018f, .60f, .03f}, black, .003f);
        winches(s);
        slabs(s);
        upper_cab(s);
        // Walkway and rail on the operator side.
        s.box({-1.35f, .98f, 1.93f}, {2.4f, .92f, .035f}, slate, .005f);
        for (float x : {-2.5f, -1.4f, -.25f}) s.rod({x, 1.40f, 1.95f}, {x, 1.40f, 2.95f}, .017f, coat);
        for (float z : {2.45f, 2.95f}) s.rod({-2.5f, 1.40f, z}, {-.25f, 1.40f, z}, .017f, coat);
        for (int i = 0; i < 5; ++i) rope(hoses, {{-.2f, -.30f + .05f * i, 2.0f}, {-.9f, -.31f + .05f * i, 2.14f}, {-1.4f, -.30f + .05f * i, 2.42f}, pivot + along * .5f - up * .55f + Y * (-.12f + .05f * i), pivot + along * 1.4f - up * .47f + Y * (-.12f + .05f * i)}, .019f);
    }

    void winches(Shop s) {
        for (Vec2 w : {Vec2{-2.28f, 2.72f}, {-2.72f, 2.30f}}) {
            Vec3 c{w.x, -.33f, w.y};
            s.lathe(c, Y, {{0, 0}, {.27f, 0}, {.27f, .028f}, {.17f, .03f}, {.17f, .63f}, {.27f, .632f}, {.27f, .66f}, {0, .66f}}, slate, 44);
            for (int i = 0; i < 24; ++i) s.as(rigging).hoop(c + Y * (.045f + .0238f * i), Y, .186f, .012f, wire, 40);
        }
    }

    void slabs(Shop s) {
        auto b = s.as(ballast);
        int count = std::clamp(int(params.get_float("counterweight_slabs", 5)), 1, 7);
        Poly plan = fillet({{-1.36f, 3.18f}, {1.36f, 3.18f}, {1.36f, 3.88f}, {1.12f, 4.12f}, {-1.12f, 4.12f}, {-1.36f, 3.88f}}, .09f, 6);
        float z = 1.66f;
        for (int i = 0; i < count; ++i) {
            float h = i == 0 ? .22f : .245f, shrink = i == count - 1 ? .05f : 0;
            Poly q = inset(plan, shrink);
            for (Vec2& v : q) v.y = -v.y;
            b.to(Mat4::from_basis(Y, Z, X, {})).plate(q, z, z + h, i % 2 ? coat : slate, .018f);
            for (float y : sides) b.box({-3.60f, y * 1.37f, z + h * .5f}, {.20f, .022f, .07f}, black, .01f);
            z += h + .012f;
        }
        for (float y : sides) {
            b.lathe({-3.62f, y * .62f, z - .02f}, Z, {{.10f, 0}, {.10f, .05f}, {.05f, .06f}, {.05f, .20f}, {.07f, .21f}, {.07f, .25f}, {0, .255f}}, steel, 28);
            b.ram({-3.02f, y * .62f, 1.98f}, {-3.10f, y * .62f, 2.86f}, .05f, .6f, slate, chrome);
        }
        s.to(plane({-4.128f, 1.08f, 1.70f}, -Y, Z)).hazard(2.16f, .16f, .28f, coat, black, .8f);
    }

    void upper_cab(Shop s) {
        // Operator cab reclines a few degrees so the hook stays in view.
        auto c = s.as(cab).to(at({.10f, 1.02f, 1.72f}) * Mat4::rotation_y(-.12f));
        float h = 1.98f;
        Poly side{{-.72f, .74f}, {1.02f, .56f}, {1.10f, .96f}, {.72f, h - .06f}, {-.72f, h - .02f}};
        for (float y : sides) {
            auto f = c.to(Y * (y * .46f));
            bay(f, side, .055f, .05f, slate, window);
            f.plate(fillet({{-.72f, .05f}, {.72f, .05f}, {1.0f, .30f}, {1.03f, .58f}, {-.72f, .76f}}, .06f), -.026f, .026f, coat, .006f);
            f.bar({.12f, y * .01f, .68f}, {.10f, y * .01f, h - .08f}, .03f, .035f, slate, X);
        }
        auto g = c.to(Y * .488f);
        g.box({-.06f, .012f, .84f}, {.035f, .03f, .18f}, black, .008f);
        for (float z : {.30f, 1.5f}) g.box({-.55f, .010f, z}, {.30f, .02f, .03f}, black, .006f);
        bay(c.to(plane({1.09f, .45f, .95f}, -Y, {-.38f, 0, .97f})), rect(0, 0, .90f, 1.04f), .05f, .05f, slate, window);
        bay(c.to(plane({1.0f, .45f, .28f}, -Y, {.10f, 0, .68f})), rect(0, 0, .90f, .67f), .045f, .05f, slate, window);
        c.box({-.73f, 0, .92f}, {.04f, .92f, 1.80f}, slate, .01f);
        c.box({.10f, 0, .06f}, {1.6f, .92f, .07f}, slate, .012f);
        auto lid = c.to(Mat4::from_basis(X, -Z, Y, {0, 0, h}));
        Poly roof = fillet(rect(-.78f, -.50f, .78f, .50f), .09f, 6), sky = fillet(rect(-.20f, -.34f, .66f, .34f), .06f, 6);
        lid.ring(roof, sky, -.045f, .04f, coat);
        lid.as(window).pane(sky, 0, glass);
        for (int i = 0; i < 5; ++i) c.bar({-.22f, -.28f + .14f * i, h + .07f}, {.68f, -.28f + .14f * i, h + .07f}, .014f, .028f, black);
        for (float x : {-.21f, .67f}) c.bar({x, -.34f, h + .05f}, {x, .34f, h + .05f}, .03f, .03f, black);
        for (float y : sides) floodlight(c.as(lamp), {.80f, y * .36f, h - .01f}, {1, 0, -.35f});
        c.rod({1.08f, .1f, 1.05f}, {.90f, -.12f, 1.50f}, .007f, black, 8);
        operator_seat(c.as(inside).to(at({-.18f, 0, .10f})));
        for (float y : sides) {
            c.as(inside).box({-.02f, y * .32f, .56f}, {.44f, .11f, .08f}, black, .02f);
            c.as(inside).rod({.14f, y * .32f, .58f}, {.17f, y * .32f, .76f}, .014f, black);
        }
        c.as(inside).box({.68f, -.30f, 1.0f}, {.05f, .24f, .20f}, black, .02f);
    }

    // Oviform tube: flat flange above, rolled belly below.
    Poly tube(float w, float h) const {
        Poly p{{w * .5f, h * .30f}, {w * .5f, h * .36f}, {w * .44f, h * .46f}, {w * .36f, h * .5f},
               {-w * .36f, h * .5f}, {-w * .44f, h * .46f}, {-w * .5f, h * .36f}, {-w * .5f, h * .30f}};
        for (int i = 0; i <= 20; ++i) p.push_back(Vec2{0, -h * .12f} + polar(kPi + kPi * i / 20, 1) * Vec2{w * .5f, h * .38f});
        return p;
    }

    void boom() {
        auto s = group("Boom", arm).to(upper);
        auto b = s.to(Mat4::from_basis(cross(along, up), along, up, pivot));
        float base = 10.55f, extra = reach - .35f - base;
        std::array<float, 5> end;
        for (int i = 0; i < 5; ++i) end[i] = base + extra * std::array<float, 5>{0, .30f, .56f, .79f, 1}[i];
        for (int i = 0; i < 5; ++i) {
            float k = std::pow(.885f, float(i)), w = .66f * k, h = .84f * k;
            float from = i ? end[i - 1] - .8f : -.32f;
            Mat m = i ? pale : coat;
            b.plate(tube(w, h), from, end[i], m, .006f);
            if (i == 0) {
                // Doubler plates at the foot and ram lug, seam welds along the web.
                for (float y : sides) {
                    b.box({y * .335f, .35f, .0f}, {.02f, 1.2f, .40f}, coat, .005f);
                    b.box({y * .331f, 5.2f, .20f}, {.006f, 9.6f, .012f}, coat, .002f);
                }
            }
            if (i == 4) break;
            // Reinforced collar with adjustable sliding pads.
            Poly o = tube(w + .085f, h + .085f), q = tube(w * .915f, h * .915f);
            b.ring(o, q, end[i] - .24f, end[i] + .015f, m);
            for (float y : sides) {
                b.box({y * (w * .5f + .02f), end[i] - .11f, .14f * h}, {.07f, .14f, .20f}, slate, .012f);
                for (float e : sides) stud(b, {y * (w * .5f + .055f), end[i] - .11f + e * .045f, .14f * h}, X * y, .015f);
                b.box({y * w * .22f, end[i] - .10f, h * .5f + .045f}, {.13f, .16f, .05f}, slate, .012f);
            }
        }
        // Rope guides on the crown, boom length marks and working light.
        for (float y : {3.0f, 6.2f, 9.4f}) {
            b.box({0, y, .50f}, {.34f, .05f, .10f}, slate, .01f);
            b.lathe({-.14f, y, .57f}, X, {{.045f, 0}, {.032f, .04f}, {.032f, .24f}, {.045f, .28f}}, zinc, 20);
        }
        for (int i = 0; i < 7; ++i) b.box({.336f, 8.9f + i * .2f, -.02f}, {.002f, .05f, .16f}, black, 0);
        floodlight(b.as(lamp), {.40f, 4.2f, .12f}, {.2f, 1, -.2f});
        // Luffing ram with rod lug beneath the base section.
        Vec3 lug = pivot + along * 4.55f - up * .55f;
        for (float y : sides) b.plate(fillet(rect(y * .11f - .02f, -.66f, y * .11f + .02f, -.34f), .015f, 3), 4.30f, 4.80f, coat, .005f);
        s.as(hydraulic).ram({.98f, 0, 2.12f}, lug, .175f, .56f, coat, chrome);
        rope(hoses, {{.80f, .16f, 2.25f}, {.74f, .20f, 2.7f}, {.80f, .19f, 3.4f}, {.86f, .17f, 4.0f}}, .02f);
        head(s, b, end[4]);
    }

    void head(Shop s, Shop b, float end) {
        // Welded head: cheek plates carry the lead sheave on top and the fall
        // sheaves beneath the tip.
        auto f = s.to(plane(pivot + along * end, along, up));
        Poly cheek = fillet({{-.35f, -.20f}, {-.30f, .22f}, {.05f, .44f}, {.30f, .40f}, {.52f, -.10f}, {.46f, -.46f}, {.16f, -.50f}, {-.05f, -.30f}}, .07f, 5);
        for (float y : sides) f.plate(cheek, y * .19f, y * .225f, coat, .006f);
        f.box({-.12f, 0, 0}, {.34f, .38f, .34f}, coat, .012f);
        auto sheave = [&](Vec3 c, float y) {
            f.lathe(c + Y * (y - .024f), Y, {{0, 0}, {.21f, 0}, {.222f, .006f}, {.195f, .024f}, {.222f, .042f}, {.21f, .048f}, {0, .048f}}, slate, 40);
        };
        for (float y : {-.13f, -.045f, .045f, .13f}) sheave({.30f, 0, -.26f}, y);
        sheave({.12f, 0, .30f}, 0);
        f.pin({.30f, 0, -.26f}, Y, .25f, .05f, steel);
        f.pin({.12f, 0, .30f}, Y, .25f, .04f, steel);
        s.as(lamp).lathe(pivot + along * (end + .1f) + up * .46f, Z, {{.04f, 0}, {.04f, .09f}, {.03f, .11f}, {0, .115f}}, red, 20);
        s.lathe(pivot + along * (end - .1f) + up * .40f + Y * .18f, Z, {{.012f, 0}, {.012f, .52f}, {0, .53f}}, zinc, 10);
        for (int i = 0; i < 3; ++i) {
            float a = kTwoPi * i / 3;
            Vec3 c = pivot + along * (end - .1f) + up * .40f + Vec3{0, .18f, .52f};
            s.rod(c, c + Vec3{.09f * std::cos(a), .09f * std::sin(a), 0}, .005f, zinc, 6);
            s.lathe(c + Vec3{.10f * std::cos(a), .10f * std::sin(a), -.025f}, Z, {{.012f, 0}, {.026f, .025f}, {.012f, .05f}}, black, 12);
        }

        // Hoist line: winch, boom crown guides, lead sheave, four falls.
        auto w = [&](Vec3 p) { return upper.transform_point(p); };
        auto fp = [&](Vec3 p) { return upper.transform_point(plane(pivot + along * end, along, up).transform_point(p)); };
        auto crown = [&](float d) { return w(pivot + along * d + up * .615f); };
        rope(ropes, {w({-2.30f, .02f, 2.91f}), crown(.4f), crown(3.0f)}, .013f);
        rope(ropes, {crown(3.0f), crown(6.2f), crown(9.4f)}, .013f);
        rope(ropes, {crown(9.4f), (crown(9.4f) + fp({.05f, 0, .52f})) * .5f - Z * .03f, fp({.05f, 0, .52f})}, .013f);
        rope(ropes, {fp({.05f, 0, .52f}), fp({.20f, 0, .51f}), fp({.33f, .02f, .32f}), fp({.42f, .04f, -.05f}), fp({.49f, .045f, -.24f})}, .013f);
        Vec3 axis = pivot + along * (end + .30f) - up * .26f;
        float hook_z = clampf(params.get_float("hook_height", 5.2f), 2.6f, axis.z - 1.5f);
        Vec3 block{axis.x, 0, hook_z};
        for (float y : {-.13f, -.045f, .045f, .13f})
            for (float e : sides) rope(ropes, {w(axis + Vec3{e * .205f, y, 0}), w(lerp(axis, block, .5f) + Vec3{e * .20f, y, 0}), w(block + Vec3{e * .195f, y * .9f, 0})}, .0125f);
        hook(s.as(rigging).to(at(block) * Mat4::rotation_z(.35f)));
    }

    void hook(Shop s) {
        Poly side = fillet({{-.13f, -.42f}, {.13f, -.42f}, {.30f, -.14f}, {.30f, .14f}, {.16f, .30f}, {-.16f, .30f}, {-.30f, .14f}, {-.30f, -.14f}}, .06f, 5);
        for (float y : sides) {
            s.plate(side, y * .165f, y * .215f, coat, .008f);
            // Diagonal warning bars cut to the cheek outline.
            auto f = s.to(at({0, y * .2155f, 0}) * (y > 0 ? Mat4::rotation_z(kPi) : Mat4{}));
            for (int i = -2; i <= 2; ++i) {
                float x = i * .125f;
                f.plate({{x - .10f, -.105f}, {x - .045f, -.105f}, {x + .075f, .135f}, {x + .02f, .135f}}, -.0025f, 0, black, 0);
            }
            s.lathe({0, y * .213f, 0}, Y * y, {{.085f, 0}, {.085f, .02f}, {.05f, .03f}, {0, .031f}}, steel, 28);
        }
        for (float y : {-.12f, -.04f, .04f, .12f}) s.lathe({0, y - .022f, 0}, Y, {{0, 0}, {.20f, 0}, {.212f, .006f}, {.188f, .022f}, {.212f, .038f}, {.20f, .044f}, {0, .044f}}, slate, 36);
        s.box({0, 0, -.40f}, {.26f, .42f, .10f}, steel, .02f);
        s.lathe({0, 0, -.62f}, Z, {{0, 0}, {.05f, 0}, {.055f, .10f}, {.085f, .12f}, {.085f, .20f}, {0, .2f}}, steel, 28);
        // Forged point hook with a sprung latch.
        std::vector<SweepKnot> path;
        path.push_back({{0, 0, -.58f}, {.9f, .9f}});
        for (int i = 0; i <= 9; ++i) {
            float a = lerpf(1.35f, -3.55f, i / 9.f);
            path.push_back({Vec3{.17f * std::cos(a) + .02f, 0, -.90f + .17f * std::sin(a)}, Vec2(lerpf(.95f, .42f, std::pow(i / 9.f, 3.f)) * (1 + .25f * std::sin(kPi * i / 9.f)))});
        }
        Poly oval;
        for (int i = 0; i < 16; ++i) oval.push_back(polar(kTwoPi * i / 16, .052f) * Vec2{.8f, 1.15f});
        SweepOptions o;
        o.up = Y;
        o.cap_ends = true;
        o.material = steel;
        o.part = rigging;
        s.add(geom_ops::sweep_profile(oval, path, o));
        s.bar({.06f, 0, -.70f}, {-.13f, 0, -.83f}, .05f, .012f, red, Y);
    }

    void ground() {
        auto& t = out.terrain_hint;
        t.ground_material = mat_id(B::SierraSoil);
        t.accent_material = mat_id(B::SierraSoil);
        t.accent_radius = 9;
        t.patch_radius = 42;
        t.slope_deg = .5f;
        t.relief_amplitude = .22f;
        t.grass_density = .12f;
        t.preferred_camera_dist = 34;
        t.preferred_target_z = 7.5f;
        CutoutVolume level;
        level.center = {0, 0, 0};
        level.half_extents = {9.0f, 5.2f, .1f};
        level.target_z = -.004f;
        level.blend_width = 5;
        out.cutouts.push_back(level);
        Vec3 q = Rng(seed.child("hardstand")).unit_sphere() * 30;
        earth("Rolled aggregate hardstand", {-9.6f, -5.9f}, {9.4f, 5.9f}, .08f, mat_id(B::GravelRoad), pad,
              [&](Vec3 p) {
                  float lane = 1 - smoothstep(.26f, .40f, std::abs(std::abs(p.y - .06f * gradient_noise(p * .3f + q)) - 1.235f));
                  return .004f + (1 - lane) * .020f * (.55f + fbm(p * .8f + q, 4)) + .004f * gradient_noise(p * 11);
              },
              [&](Vec3 p) {
                  float n = fbm(p * .45f + q, 5), lane = 1 - smoothstep(.26f, .42f, std::abs(std::abs(p.y) - 1.235f));
                  float mud = smoothstep(.10f, .45f, fbm(p * .7f - q, 4) + .12f * lane);
                  Vec3 c = lerp(Vec3{.19f, .168f, .138f} * (1 + .35f * n), Vec3{.115f, .083f, .053f}, .75f * mud);
                  return Vec4{c * (1 - .35f * wet), lerpf(.215f, .16f, mud)};
              }, 2.2f, .035f);
    }

    void build() {
        frame();
        running();
        carrier_cab();
        outriggers();
        size_t slewed = hoses.vertices.size();
        superstructure();
        boom();
        for (size_t i = slewed; i < hoses.vertices.size(); ++i) hoses.vertices[i] = {upper.transform_point(hoses.vertices[i].xyz()), hoses.vertices[i].w};
        unit.curves.push_back(std::move(ropes));
        unit.curves.push_back(std::move(hoses));
        ground();
        complete(60000, .5f);
    }
};

bool generate(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out = {};
    out.asset_name = "mobile_all_terrain_crane";
    out.category = "vehicle.construction";
    AllTerrain(out, seed, params, env).build();
    return true;
}
} // namespace
SIERRA_DEFINE_ASSET("mobile_all_terrain_crane", "vehicle.construction",
                    "Five-axle all-terrain crane on outriggers with slewed turret, telescopic boom and hook block", generate)
