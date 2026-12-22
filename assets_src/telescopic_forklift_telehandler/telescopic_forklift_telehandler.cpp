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

// X points toward the forks and Y toward the operator. The boom runs down the
// centreline between the cab and the engine pod.
struct Telehandler : Machine {
    using Machine::Machine;
    PartId frame = out.register_part("Welded chassis and ballast", "vehicle.chassis");
    PartId tire = out.register_part("Rough terrain tires", "vehicle.tire");
    PartId rim = out.register_part("Disc wheels and planetary hubs", "vehicle.wheel");
    PartId cab = out.register_part("ROPS and FOPS cab", "vehicle.cab");
    PartId window = out.register_part("Cab glazing", "vehicle.glass");
    PartId inside = out.register_part("Operator station", "vehicle.interior");
    PartId pod = out.register_part("Engine pod", "vehicle.body");
    PartId arm = out.register_part("Telescopic boom", "vehicle.boom");
    PartId hydraulic = out.register_part("Rams and hoses", "vehicle.hydraulics");
    PartId fork = out.register_part("Carriage and pallet forks", "vehicle.implement");
    PartId lamp = out.register_part("Lamps and mirrors", "vehicle.lamp");
    PartId soil = out.register_part("Tracked subgrade", "ground.soil");

    Vec3 color() const {
        auto name = params.get_string("paint", "yellow");
        if (name == "orange") return {.66f, .125f, .007f};
        if (name == "red") return {.38f, .012f, .010f};
        if (name == "green") return {.03f, .13f, .035f};
        return {.66f, .262f, .003f};
    }
    Mat coat = enamel("Equipment yellow", color(), .62f);
    Mat gray = enamel("Machine gray", {.075f, .077f, .08f}, .1f);
    Mat forged = finish("Worn forged steel", {.23f, .22f, .21f}, .27f, .34f, .78f, 0, {.16f, .085f, .043f});
    float hub = .585f, front = 1.35f, rear = -1.5f, track = .965f;
    float slope = deg_to_rad(clampf(params.get_float("boom_angle_deg", -7), -8, 55));
    float reach = clampf(params.get_float("boom_extension_m", .9f), .3f, 3.4f);
    Vec3 pivot{-1.93f, 0, 1.72f}, along{std::cos(slope), 0, std::sin(slope)}, up{-std::sin(slope), 0, std::cos(slope)};
    CurveSet hoses = strands("Hydraulic hoses", black, hydraulic);

    void chassis() {
        auto s = group("Chassis", frame);
        Poly side = fillet({{-2.22f, .60f}, {-1.05f, .46f}, {1.2f, .46f}, {1.86f, .60f}, {1.90f, .98f}, {1.45f, 1.02f},
                            {-.75f, 1.02f}, {-1.36f, 1.28f}, {-1.62f, 1.86f}, {-2.02f, 1.95f}, {-2.2f, 1.72f}, {-2.28f, 1.0f}},
                           .1f);
        for (float y : sides) {
            s.plate(side, y * .27f, y * .315f, coat, .006f);
            s.pin(pivot + Y * (y * .33f), Y, .035f, .085f, steel);
            flange(s, pivot + Y * (y * .365f), Y * y, .058f, 4, .009f);
            for (float x : {-.62f, -.1f, .42f, .92f}) stud(s, {x, y * .316f, .56f}, Y * y, .013f);
            s.box({.3f, y * .40f, .56f}, {2.0f, .17f, .10f}, black, .012f);
        }
        s.box({-.1f, 0, .52f}, {3.8f, .54f, .06f}, coat, .008f);
        for (float x : {-1.2f, .45f, 1.72f}) s.box({x, 0, .72f}, {.09f, .54f, .34f}, gray, .01f);
        // The cast ballast doubles as the rear bumper and wraps the frame tails.
        Poly cast = fillet({{-1.06f, 2.16f}, {-1.06f, 2.32f}, {-.86f, 2.50f}, {.86f, 2.50f}, {1.06f, 2.32f}, {1.06f, 2.16f}}, .07f, 5);
        auto lower = s.to(Mat4::from_basis(Y, Z, X, {0, 0, .55f}));
        for (Vec2& v : cast) v.y = -v.y;
        lower.plate(cast, 0, .47f, coat, .022f);
        Poly crown = cast;
        for (Vec2& v : crown) v = {v.x * .93f, v.y * .988f};
        lower.plate(crown, .468f, .63f, coat, .03f);
        s.box({-2.505f, 0, .72f}, {.03f, .62f, .13f}, black, .008f);
        s.pin({-2.56f, 0, .70f}, Z, .11f, .022f, zinc);
        for (float z : {.65f, .76f}) s.box({-2.55f, 0, z}, {.12f, .16f, .022f}, steel);
        for (float y : sides) {
            s.to(plane({-2.503f, y * .52f + .27f, .84f}, -Y, Z)).hazard(.54f, .11f, .12f, coat, black, y);
        }
        // Drive axles with bolted planetary ends.
        for (float x : {front, rear}) {
            s.rod({x, -.74f, hub}, {x, .74f, hub}, .085f, gray, 24);
            s.lathe({x, -.21f, hub}, Y, {{.09f, 0}, {.17f, .07f}, {.215f, .16f}, {.215f, .25f}, {.17f, .34f}, {.09f, .42f}}, gray, 32);
            s.box({x, 0, hub + .2f}, {.24f, .5f, .14f}, gray, .02f);
            for (float y : sides) {
                s.lathe({x, y * .60f, hub}, Y * y, {{.09f, 0}, {.15f, .03f}, {.165f, .1f}, {.165f, .24f}}, gray, 28);
                s.ram({x - .19f, y * .16f, hub + .05f}, {x - .17f, y * .66f, hub + .04f}, .035f, .55f, black, chrome);
            }
        }
        s.rod({rear, 0, hub + .02f}, {front, 0, hub + .02f}, .045f, gray, 16);
        // Moulded guards follow the tire crown with a turned outer lip.
        for (float x : {front, rear})
            for (float y : sides) {
                float from = kPi * (x == front ? .10f : .22f), to = kPi * (x == front ? .80f : .90f);
                s.plate(sector({x, hub}, .700f, .725f, from, to), y * .70f, y * 1.19f, black, .003f);
                s.plate(sector({x, hub}, .672f, .731f, from, to), y * 1.175f, y * 1.2f, black, .004f);
                s.bar({x - .1f, y * .3f, hub + .70f}, {x - .1f, y * .74f, hub + .70f}, .07f, .025f, black, X);
            }
    }

    void running() {
        uint32_t id = wheel("460/70R24 on disc wheel", tire, rim, .625f, .44f, .318f, .04f, .045f, 19, .048f, Tread::Chevron, coat, 10);
        float steer = deg_to_rad(clampf(params.get_float("steer_deg", 9), -35, 35));
        for (float x : {front, rear})
            for (float y : sides) {
                // Directional lugs keep their arrow by mirroring the right side.
                Mat4 hand = y > 0 ? Mat4{} : Mat4::scale({1, -1, 1});
                put(id, at({x, y * track, hub}) * Mat4::rotation_z(x == front ? steer : -steer * .15f) * hand);
            }
    }

    void cabin() {
        auto s = group("Cab structure", cab);
        float y0 = .385f, y1 = 1.165f;
        Poly door{{-.60f, 1.13f}, {.655f, 1.13f}, {.50f, 2.36f}, {-.60f, 2.40f}};
        Poly tail{{-.79f, 1.13f}, {-.60f, 1.13f}, {-.60f, 2.40f}, {-.72f, 2.40f}};
        for (float y : {y0, y1}) {
            auto f = s.to(Y * y);
            bay(f, door, .042f, .05f, black, window);
            bay(f, tail, .032f, .05f, black, window);
            // Lower skin follows the sill up over the front tire.
            f.plate(fillet({{-.79f, .60f}, {.40f, .60f}, {.62f, .84f}, {.66f, 1.14f}, {-.79f, 1.14f}}, .06f), -.025f, .025f, y == y1 ? coat : black, .006f);
        }
        // Door shut line, pressed swage, latch and hinges on the entry side.
        auto d = s.to(Y * (y1 + .026f));
        Poly shut = fillet({{-.56f, .66f}, {.37f, .66f}, {.565f, .87f}, {.60f, 1.115f}, {-.56f, 1.115f}}, .05f, 5);
        d.ring(shut, inset(shut, .007f), 0, .0015f, black);
        d.plate(fillet({{-.44f, .75f}, {.33f, .75f}, {.44f, .90f}, {-.44f, .90f}}, .03f), 0, .007f, coat, .005f);
        d.box({-.44f, .012f, 1.02f}, {.15f, .025f, .035f}, black, .008f);
        d.box({-.44f, .002f, 1.02f}, {.19f, .006f, .075f}, black, .002f);
        for (float z : {.78f, 1.06f, 1.55f, 2.1f}) s.rod({.61f - std::max(0.f, z - 1.13f) * .126f, y1 + .034f, z - .045f}, {.61f - std::max(0.f, z - 1.13f) * .126f, y1 + .034f, z + .045f}, .016f, black, 12);
        // Windscreen, front quarter panel, rear light and roof.
        Vec3 sill{.655f, y1, 1.13f}, brow{.50f, y1, 2.36f};
        float wide = y1 - y0;
        bay(s.to(plane(sill, -Y, brow - sill)), rect(0, 0, wide, length(brow - sill)), .035f, .04f, black, window);
        bay(s.to(plane({.62f, y1, .84f}, -Y, {.035f, 0, .29f})), rect(0, 0, wide, .29f), .03f, .04f, black, window);
        bay(s.to(plane({-.79f, y0, 1.13f}, Y, {.07f, 0, 1.27f})), rect(0, 0, wide, 1.27f), .04f, .04f, black, window);
        s.box({-.78f, (y0 + y1) / 2, .87f}, {.03f, wide, .54f}, black);
        s.box({-.1f, (y0 + y1) / 2, .60f}, {1.0f, wide + .04f, .05f}, black, .01f);
        auto roof = s.to(Mat4::from_basis(X, -Z, Y, {0, 0, 2.425f}));
        Poly canopy = fillet(rect(-.80f, y0 - .035f, .56f, y1 + .035f), .09f, 6);
        roof.ring(canopy, fillet(rect(-.52f, y0 + .07f, .45f, y1 - .07f), .06f, 6), -.035f, .035f, gray);
        roof.as(window).pane(fillet(rect(-.52f, y0 + .07f, .45f, y1 - .07f), .06f, 6), 0, glass);
        // Falling-object guard over the skylight.
        for (int i = 0; i < 7; ++i) {
            float y = lerpf(y0 + .075f, y1 - .075f, i / 6.f);
            s.bar({-.56f, y, 2.492f}, {.50f, y, 2.482f}, .016f, .034f, black);
        }
        for (float x : {-.55f, -.03f, .49f}) s.bar({x, y0 + .03f, 2.472f}, {x, y1 - .03f, 2.472f}, .035f, .022f, black);
        beacon(s.as(lamp), {-.68f, y1 - .14f, 2.46f});
        for (float y : {y0 + .1f, y1 - .1f}) {
            floodlight(s.as(lamp), {.60f, y, 2.415f}, {1, 0, -.35f});
            floodlight(s.as(lamp), {-.84f, y, 2.40f}, {-1, 0, -.4f});
        }
        // Wiper, grab rail, mirror and anti-slip steps.
        s.rod({.625f, .82f, 1.24f}, {.548f, .62f, 1.86f}, .006f, black, 8);
        s.bar({.602f, .70f, 1.44f}, {.542f, .56f, 1.92f}, .008f, .02f, rubber, X, .002f);
        s.rod({-.68f, y1 + .06f, 1.22f}, {-.66f, y1 + .06f, 1.72f}, .013f, black);
        for (float z : {1.22f, 1.72f}) s.rod({-.68f + (z - 1.22f) * .04f, y1, z}, {-.68f + (z - 1.22f) * .04f, y1 + .06f, z}, .013f, black);
        s.rod({.60f, y1, 1.62f}, {.74f, y1 + .15f, 1.66f}, .012f, black);
        s.as(lamp).to(at({.75f, y1 + .16f, 1.62f}) * Mat4::rotation_z(.25f)).box({}, {.05f, .16f, .27f}, black, .02f);
        s.as(lamp).to(at({.75f, y1 + .16f, 1.62f}) * Mat4::rotation_z(.25f)).box({-.026f, 0, 0}, {.003f, .135f, .24f}, chrome, .001f);
        for (float z : {.34f, .56f}) {
            s.box({-.2f, y1 - .03f, z}, {.46f, .17f, .022f}, gray, .004f);
            for (int i = 0; i < 9; ++i) s.box({-.4f + i * .05f, y1 - .03f, z + .012f}, {.012f, .15f, .006f}, steel, .002f);
        }
        for (float x : {-.42f, .02f}) s.bar({x, y1 - .06f, .33f}, {x, y1 - .06f, .62f}, .05f, .012f, gray, X);
        interior();
    }

    void interior() {
        auto s = group("Operator station", inside);
        operator_seat(s.to(Vec3{-.36f, .77f, .70f}));
        s.box({-.26f, .50f, 1.12f}, {.46f, .13f, .2f}, black, .03f);
        s.rod({-.08f, .50f, 1.2f}, {-.05f, .50f, 1.36f}, .012f, black);
        s.box({-.048f, .50f, 1.38f}, {.045f, .045f, .08f}, black, .018f);
        steering(s, {.42f, .77f, .70f}, {.2f, .77f, 1.27f}, .185f);
        s.box({.40f, .77f, 1.1f}, {.18f, .5f, .14f}, black, .03f);
    }

    void engine() {
        auto s = group("Engine pod", pod);
        Poly body = fillet({{-.80f, .60f}, {.42f, .60f}, {.64f, .84f}, {.66f, 1.20f}, {.30f, 1.40f}, {-.80f, 1.50f}}, .08f, 6);
        s.plate(body, -1.17f, -.40f, coat, .035f);
        auto f = s.to(Y * -1.17f);
        Poly shut = fillet({{-.72f, .66f}, {.38f, .66f}, {.565f, .87f}, {.58f, 1.16f}, {.26f, 1.33f}, {-.72f, 1.42f}}, .06f, 6);
        f.ring(shut, inset(shut, .007f), -.0015f, 0, black);
        // Intake louvres stand off a dark core.
        Poly mouth = fillet(rect(-.60f, .80f, .12f, 1.26f), .04f, 5);
        f.plate(mouth, -.004f, .004f, black, 0);
        f.ring(fillet(rect(-.63f, .77f, .15f, 1.29f), .06f, 5), mouth, -.012f, .002f, gray);
        for (int i = 0; i < 11; ++i)
            f.to(at({-.24f, -.012f, .825f + i * .041f}) * Mat4::rotation_x(.7f)).box({}, {.70f, .030f, .005f}, gray, .001f);
        f.box({.34f, -.01f, .98f}, {.10f, .02f, .03f}, black, .006f);
        // Bonnet screen, filler cap and exhaust.
        Vec3 slope_dir = normalize(Vec3{1.1f, 0, -.10f});
        auto lid = s.to(plane({-.25f, -.785f, 1.4555f}, slope_dir, Y));
        lid.plate(fillet(rect(-.34f, -.25f, .30f, .25f), .04f, 5), -.004f, .004f, black, 0);
        for (int i = 0; i < 14; ++i) lid.box({-.31f + i * .044f, -.006f, 0}, {.012f, .012f, .49f}, gray, .002f);
        s.lathe({.44f, -.60f, 1.31f}, Vec3{.485f, 0, .874f}, {{.05f, 0}, {.05f, .03f}, {.043f, .036f}, {0, .037f}}, black, 24);
        s.lathe({-.68f, -.52f, 1.46f}, Z, {{.075f, 0}, {.075f, .30f}, {.055f, .33f}, {.04f, .34f}}, steel, 28);
        s.lathe({-.68f, -.52f, 1.79f}, Z, {{.036f, 0}, {.036f, .24f}, {.031f, .24f}, {.031f, .10f}, {0, .1f}}, steel, 24);
        s.lathe({.02f, -1.0f, 1.42f}, Z, {{.055f, 0}, {.055f, .05f}, {.10f, .06f}, {.10f, .14f}, {.085f, .16f}, {0, .165f}}, black, 28);
        // Battery box, tank and step below the pod.
        s.box({.05f, -1.02f, .47f}, {.86f, .30f, .28f}, black, .03f);
        for (float x : {-.25f, .3f}) s.box({x, -1.02f, .47f}, {.04f, .315f, .295f}, steel, .008f);
        s.rod({.62f, -1.1f, 1.18f}, {.78f, -1.27f, 1.52f}, .012f, black);
        s.as(lamp).to(at({.79f, -1.28f, 1.55f}) * Mat4::rotation_z(-.25f)).box({}, {.05f, .16f, .27f}, black, .02f);
        for (float x : {-.6f, .5f})
            for (float z : {.68f, 1.12f}) stud(f, {x + (z > 1 ? .0f : -.05f), 0, z}, -Y, .010f);
    }

    void section(Shop s, float a, float b, float w, float h, Mat mat) {
        auto f = s.to(Mat4::from_basis(cross(along, up), along, up, pivot));
        f.plate(fillet(rect(-w / 2, -h / 2, w / 2, h / 2), .035f, 5), a, b, mat, .005f);
        // Pressed longitudinal swages stiffen the thin webs.
        for (float y : sides)
            f.box({y * w / 2, (a + b) / 2, -.05f * h}, {.012f, b - a - .1f, .30f * h}, mat, .005f);
    }

    void boom() {
        auto s = group("Boom", arm);
        float l1 = 3.32f, l2 = l1 + reach * .52f, l3 = l1 + reach;
        section(s, -.15f, l1, .40f, .45f, coat);
        section(s, l1 - .4f, l2, .325f, .365f, coat);
        section(s, l2 - .4f, l3, .262f, .295f, coat);
        auto b = s.to(Mat4::from_basis(cross(along, up), along, up, pivot));
        // Collars carry the adjustable wear pads at each telescope mouth.
        auto collar = [&](float y, float w, float h, float inner_w, float inner_h) {
            Poly o = fillet(rect(-w / 2, -h / 2, w / 2, h / 2), .045f, 5), q = fillet(rect(-inner_w / 2, -inner_h / 2, inner_w / 2, inner_h / 2), .035f, 5);
            b.ring(o, q, y - .13f, y + .012f, coat);
            for (float side : sides) {
                b.box({side * (inner_w / 2 + .012f), y + .017f, 0}, {.022f, .02f, inner_h * .5f}, black, .004f);
                b.box({0, y + .017f, side * (inner_h / 2 + .012f)}, {inner_w * .5f, .02f, .022f}, black, .004f);
                for (float z : {-.3f, .3f}) stud(b, {side * w / 2, y - .055f, z * h}, X * side, .012f);
                for (float x : {-.3f, .3f}) stud(b, {x * w, y - .055f, side * h / 2}, Z * side, .012f);
            }
        };
        collar(l1, .445f, .495f, .338f, .378f);
        collar(l2, .368f, .408f, .274f, .307f);
        // Boom foot boss and lift ram lugs.
        for (float y : sides) b.box({y * .15f, 2.16f, -.27f}, {.03f, .28f, .12f}, coat, .006f);
        auto h = s.as(hydraulic);
        h.ram({-.62f, 0, .63f}, pivot + along * 2.16f - up * .29f, .08f, .60f, coat, chrome);
        h.ram({-1.55f, 0, 1.02f}, pivot + along * .62f - up * .26f, .045f, .55f, coat, chrome);
        // Service lines ride a channel along the engine side.
        b.box({.215f, 1.6f, .16f}, {.022f, 3.1f, .10f}, black, .004f);
        for (int i = 0; i < 4; ++i) {
            float z = .128f + i * .021f;
            auto w = [&](float x, float y, float dz = 0) { return pivot + cross(along, up) * x + along * y + up * (z + dz); };
            rope(hoses, {pivot + Vec3{.12f, -.24f, -.55f - i * .03f}, pivot + Vec3{-.08f, -.27f, -.25f}, w(.234f, -.02f), w(.236f, .5f), w(.236f, 1.6f),
                         w(.236f, 3.0f), w(.246f, l1 + .06f), w(.21f, l1 + .2f, -.03f), w(.176f, l2 - .02f, -.04f), w(.178f, l2 + .1f, -.06f),
                         w(.145f, l3 - .02f, -.08f)}, .0085f);
        }
        for (float y : {.4f, 1.2f, 2.0f, 2.8f}) b.box({.236f, y, .16f}, {.03f, .035f, .12f}, zinc, .004f);
        // Boom angle scale and lifting-point plates.
        for (int i = 0; i < 9; ++i) b.box({-.2075f, 2.3f + i * .07f, .15f}, {.002f, .012f, i % 2 ? .04f : .07f}, black, 0);
        Vec3 tip = pivot + along * l3;
        head(s, tip);
    }

    void head(Shop s, Vec3 tip) {
        auto f = s.to(plane(tip, along, up));
        Poly cheek = fillet({{-.22f, .175f}, {.06f, .175f}, {.20f, .02f}, {.285f, -.42f}, {.245f, -.56f}, {.12f, -.56f}, {.03f, -.30f}, {-.06f, -.175f}, {-.22f, -.175f}}, .05f, 5);
        for (float y : sides) f.plate(cheek, y * .118f, y * .155f, coat, .005f);
        f.plate(fillet({{-.1f, .13f}, {.05f, .13f}, {.15f, .0f}, {.22f, -.36f}, {.13f, -.36f}, {.0f, -.13f}, {-.1f, -.13f}}, .03f), -.118f, .118f, gray, .004f);
        Vec3 joint = f.frame.transform_point({.20f, 0, -.48f});
        s.pin(joint, Y, .20f, .038f, steel);
        // Quick-hitch frame and class III carriage, level whatever the boom angle.
        auto c = group("Carriage", fork).to(at(joint));
        for (float y : sides) {
            c.plate(fillet({{-.07f, -.07f}, {.13f, -.13f}, {.17f, -.10f}, {.17f, .52f}, {.10f, .56f}, {.0f, .50f}, {-.05f, .30f}, {-.07f, .05f}}, .04f), y * .175f, y * .205f, coat, .005f);
            c.plate(rect(.165f, -.43f, .195f, .62f), y * .32f - .035f, y * .32f + .035f, gray, .005f);
        }
        c.pin({.05f, 0, .46f}, Y, .22f, .03f, steel);
        float low = .06f - joint.z;
        for (float z : {low + .10f, low + .52f}) c.box({.215f, 0, z}, {.05f, 1.24f, .12f}, gray, .008f);
        for (float y : {-.61f, -.36f, -.12f, .12f, .36f, .61f}) c.bar({.205f, y, low + .12f}, {.205f, y, low + 1.18f}, .032f, .024f, gray, X);
        for (float z : {low + .82f, low + 1.18f}) c.box({.205f, 0, z}, {.03f, 1.26f, .045f}, gray, .006f);
        for (float y : sides) {
            // Heat-treated blade tapers from the heel to a ground-off toe.
            Poly blade = fillet({{.243f, low}, {1.27f, low + .012f}, {1.31f, low + .019f}, {1.27f, low + .027f}, {.42f, low + .047f}, {.287f, low + .055f}, {.287f, low + .62f}, {.243f, low + .62f}}, .03f, 4);
            c.plate(blade, y * .34f - .065f, y * .34f + .065f, forged, .004f);
            for (float z : {low + .12f, low + .56f}) c.box({.252f, y * .34f, z}, {.05f, .13f, .055f}, forged, .008f);
            c.box({.238f, y * .34f, low + .605f}, {.03f, .05f, .05f}, zinc, .008f);
        }
        auto h = s.as(hydraulic);
        h.ram(f.frame.transform_point({-.36f, 0, .02f}) + up * .19f, joint + Vec3{.05f, 0, .46f}, .042f, .56f, black, chrome);
    }

    void ground() {
        auto& t = out.terrain_hint;
        t.ground_material = t.accent_material = mat_id(B::SierraSoil);
        t.accent_radius = 3.6f;
        t.slope_deg = .6f;
        t.relief_amplitude = .16f;
        t.grass_density = .22f;
        t.preferred_camera_dist = 9;
        t.preferred_target_z = 1.15f;
        CutoutVolume pad;
        pad.center = {.7f, 0, 0};
        pad.half_extents = {3.1f, 1.5f, .1f};
        pad.target_z = -.004f;
        pad.blend_width = 2.4f;
        out.cutouts.push_back(pad);
        Vec3 q = Rng(seed.child("soil")).unit_sphere() * 40;
        auto rut = [&](Vec3 p) {
            float d = std::min(std::abs(p.y - track - .05f * gradient_noise({p.x * .5f, 1, 0})), std::abs(p.y + track - .05f * gradient_noise({p.x * .5f, 7, 0})));
            return (1 - smoothstep(.17f, .27f, d)) * smoothstep(1.6f, 1.2f, p.x);
        };
        auto cleat = [&](Vec3 p) {
            float side = std::abs(p.y) - track, phase = p.x / .205f + std::abs(side) * 3.2f + (side > 0 ? .5f : 0);
            return smoothstep(.15f, .5f, std::abs(phase - std::round(phase)) * 2 - .25f);
        };
        earth("Tracked subgrade", {-3.3f, -1.75f}, {4.0f, 1.75f}, .032f, mat_id(B::SierraSoil), soil,
              [&](Vec3 p) {
                  float r = rut(p);
                  float loose = .5f + .9f * fbm(p * 1.1f + q, 4);
                  return .004f + .022f * loose * (1 - r) + r * (-.002f + .014f * cleat(p)) + .004f * gradient_noise(p * 19);
              },
              [&](Vec3 p) {
                  float r = rut(p), n = fbm(p * .9f + q, 4);
                  Vec3 c = lerp(Vec3{.125f, .092f, .060f}, Vec3{.082f, .057f, .035f}, saturate(.45f + n + .35f * r * (1 - cleat(p))));
                  return Vec4(c * (1 - .35f * wet), .19f * (1 - .4f * wet));
              });
    }

    void build() {
        chassis();
        running();
        cabin();
        engine();
        boom();
        // Rear combination lamps and front headlamps on the guards.
        auto l = group("Road lamps", lamp);
        for (float y : sides) {
            for (int i = 0; i < 3; ++i) {
                l.lathe({-2.47f + .02f * i, y * (.93f - i * .1f), 1.095f}, -X, {{.044f, -.03f}, {.044f, .015f}, {.036f, .02f}}, black, 24);
                l.lathe({-2.47f + .02f * i, y * (.93f - i * .1f), 1.095f}, -X, {{.036f, 0}, {.036f, .022f}, {.028f, .03f}, {0, .032f}}, i == 0 ? amber : i == 1 ? red : white, 24);
            }
            l.box({1.98f, y * .42f, .86f}, {.09f, .20f, .13f}, black, .02f);
            l.box({2.027f, y * .42f, .865f}, {.008f, .165f, .095f}, white, .003f);
            l.bar({1.86f, y * .3f, .86f}, {1.96f, y * .42f, .86f}, .04f, .03f, black);
        }
        unit.curves.push_back(std::move(hoses));
        ground();
        complete(8150, .55f);
    }
};

bool generate(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out = {};
    out.asset_name = "telescopic_forklift_telehandler";
    out.category = "vehicle.construction";
    Telehandler(out, seed, params, env).build();
    return true;
}
} // namespace
SIERRA_DEFINE_ASSET("telescopic_forklift_telehandler", "vehicle.construction",
                    "Rough-terrain telehandler with side cab, engine pod, telescopic boom and pallet forks", generate)
