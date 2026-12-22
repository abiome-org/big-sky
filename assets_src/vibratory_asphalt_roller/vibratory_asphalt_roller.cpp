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

// X points along the lane. Two drum frames meet at a vertical articulation
// pin under the operator platform; the cab rides the leading frame.
struct Roller : Machine {
    using Machine::Machine;
    PartId drum = out.register_part("Vibratory drum shells", "vehicle.drum");
    PartId yoke = out.register_part("Drum yokes and main frames", "vehicle.chassis");
    PartId hood = out.register_part("Engine hood", "vehicle.body");
    PartId spray = out.register_part("Scrapers and water spray", "vehicle.spray_system");
    PartId cab = out.register_part("ROPS cab", "vehicle.cab");
    PartId window = out.register_part("Cab glazing", "vehicle.glass");
    PartId inside = out.register_part("Operator station", "vehicle.interior");
    PartId joint = out.register_part("Articulation and steering", "vehicle.hydraulics");
    PartId lamp = out.register_part("Lamps and mirrors", "vehicle.lamp");
    PartId mat = out.register_part("Compacted asphalt mat", "ground.asphalt");

    Mat coat = enamel("Compactor yellow", params.get_string("paint", "yellow") == "orange" ? Vec3{.62f, .115f, .005f} : Vec3{.66f, .262f, .003f}, .62f);
    Mat gray = enamel("Machine gray", {.07f, .072f, .075f}, .1f);
    Mat shell = finish("Polished drum steel", {.56f, .55f, .53f}, .56f, .19f + .06f * wear, .96f, 0, {.052f, .046f, .040f});
    Mat hose = finish("Polyethylene spray pipe", {.022f, .022f, .024f}, .04f, .5f);
    float r = .70f, half = 1.0f, axle = 1.85f;
    float bend = deg_to_rad(clampf(params.get_float("articulation_deg", 9), -35, 35));
    bool open = params.get_string("cab", "glazed") == "open";
    CurveSet hoses = strands("Hydraulic hoses", black, joint);

    // One drum and its yoke, authored at x = 0 with the nose toward +X.
    void compactor(Shop s) {
        auto d = s.as(drum);
        Poly web{{0, -.80f}, {.18f, -.80f}, {.60f, -.83f}, {.625f, -.86f}, {.648f, -.996f}};
        Poly rolled{{.648f, -.996f}, {.66f, -half}, {r - .012f, -half}, {r - .003f, -half + .004f}};
        for (int i = 0; i <= 28; ++i) rolled.push_back({r, half * .988f * (2 * i / 28.f - 1)});
        for (size_t i = 4; i-- > 0;) rolled.push_back({i == 0 ? .648f : rolled[i].x, -rolled[i].y});
        d.lathe(Z * r, Y, rolled, shell, 180);
        for (float side : sides) {
            Poly w = web;
            if (side > 0) {
                std::reverse(w.begin(), w.end());
                for (Vec2& v : w) v.y = -v.y;
            }
            d.lathe(Z * r, Y, w, gray, 72);
            // Isolator buckles between drum web and drive plate.
            for (int i = 0; i < 6; ++i) {
                Vec3 p = Z * r + around(kTwoPi * (i + .3f) / 6, .40f) + Y * (side * .81f);
                d.lathe(p, Y * side, {{.075f, 0}, {.06f, .025f}, {.06f, .075f}, {.075f, .1f}}, rubber, 24);
            }
            d.lathe(Z * r + Y * (side * .80f), Y * side, {{.52f, .09f}, {.52f, .11f}, {.18f, .11f}, {.16f, .24f}}, gray, 48);
        }
        auto y = s.as(yoke);
        Poly leg = fillet({{-.70f, 1.30f}, {-.42f, 1.22f}, {-.22f, .62f}, {-.13f, .50f}, {.13f, .50f}, {.22f, .62f}, {.36f, 1.22f}, {.40f, 1.34f}, {.36f, 1.56f}, {-.70f, 1.56f}}, .08f, 6);
        for (float side : sides) {
            y.plate(leg, side * 1.035f, side * 1.085f, coat, .008f);
            y.lathe({0, side * 1.08f, r}, Y * side, {{.175f, 0}, {.175f, .016f}, {.13f, .02f}, {.125f, .075f}, {.10f, .09f}, {0, .092f}}, gray, 36);
            flange(y, {0, side * 1.096f, r}, Y * side, .152f, 8, .010f);
            // Hub motor drain and pressure ports on one side only.
            for (int i = 0; i < 2; ++i) {
                float x = -.05f + .1f * i;
                y.rod({x, side * 1.12f, r + .09f}, {x, side * 1.12f, r + .17f}, .017f, zinc, 6);
                Vec3 a = s.frame.transform_point({x, side * 1.12f, r + .16f}), b = s.frame.transform_point({x * 1.4f, side * 1.135f, r + .42f}), c = s.frame.transform_point({x * 1.6f, side * 1.10f, 1.40f});
                rope(hoses, {a, lerp(a, b, .5f), b, c}, .013f);
            }
            for (float z : {1.0f, 1.24f}) y.box({0, side * 1.092f, z}, {.13f, .018f, .025f}, zinc, .004f);
        }
        y.box({-.17f, 0, 1.49f}, {1.02f, 2.08f, .10f}, coat, .015f);
        for (float x : {-.62f, .28f}) y.box({x, 0, 1.42f}, {.10f, 2.07f, .10f}, coat, .01f);

        auto w = s.as(spray);
        for (float side : sides) {
            // Spring-loaded wiper, square tube carrier and swing arms.
            float a = side > 0 ? .30f : kPi - .30f;
            Vec3 n = around(a, 1), c = Z * r + n * (r + .001f);
            Vec3 t = around(a + side * kHalfPi, 1);
            auto b = w.to(plane(c + n * .05f + t * .02f, n + t * .55f, Y));
            b.box({}, {.13f, .016f, 1.95f}, rubber, .003f);
            b.box({.045f, .016f, 0}, {.05f, .012f, 1.95f}, gray, .003f);
            Vec3 k = c + n * .10f + t * .05f;
            w.box(k, {.05f, 1.98f, .05f}, coat, .005f);
            for (float e : sides) {
                w.bar(k + Y * (e * .97f), Vec3{side * .34f, e * 1.015f, 1.36f}, .02f, .06f, coat, X);
                w.rod(k + Vec3{side * .03f, e * .80f, .02f}, Vec3{side * .36f, e * .80f, 1.43f}, .008f, zinc, 8);
                for (int i = 0; i < 9; ++i) w.hoop(lerp(k + Vec3{side * .03f, e * .80f, .02f}, Vec3{side * .36f, e * .80f, 1.43f}, .35f + .03f * i), Z, .019f, .004f, steel, 14);
            }
            for (int i = 0; i < 8; ++i) stud(w, k + Vec3{side * .026f, -.84f + .24f * i, 0}, X * side, .009f);
            // Pressurised spray rail with flat-fan nozzles behind a wind strip.
            Vec3 pipe{side * .54f, 0, 1.31f};
            w.rod(pipe - Y * .98f, pipe + Y * .98f, .016f, hose, 14);
            Vec3 aim = normalize(Z * r - pipe);
            for (int i = 0; i < 9; ++i) {
                Vec3 p = pipe + Y * (-.88f + .22f * i);
                w.lathe(p, aim, {{.021f, -.02f}, {.021f, .018f}, {.014f, .024f}, {.012f, .05f}, {0, .05f}}, i % 2 ? hose : amber, 14);
            }
            w.box({side * .585f, 0, 1.33f}, {.006f, 1.98f, .10f}, rubber, .001f);
            for (float e : sides) w.bar({side * .30f, e * .92f, 1.42f}, {side * .585f, e * .92f, 1.37f}, .03f, .02f, gray);
            // Coir distribution mat hangs against the shell.
            w.patch(40, 6, rubber, Z * r, [&](float u, float v) {
                float q = side > 0 ? lerpf(.62f, .95f, v) : kPi - lerpf(.62f, .95f, v);
                return Z * r + around(q, r + .006f + .008f * v) + Y * (1.90f * (u - .5f));
            });
        }
    }

    void louvres(Shop s, Poly outline, int n) {
        // Section faces -Y; blades shed rain outward over a dark core.
        Vec2 lo = outline[0], hi = outline[0];
        for (Vec2 v : outline) {
            lo = {std::min(lo.x, v.x), std::min(lo.y, v.y)};
            hi = {std::max(hi.x, v.x), std::max(hi.y, v.y)};
        }
        s.plate(fillet(outline, .04f, 5), -.004f, .006f, black, 0);
        s.ring(fillet(inset(outline, -.025f), .055f, 5), fillet(outline, .04f, 5), -.014f, .004f, gray);
        for (int i = 0; i < n; ++i) {
            float z = lerpf(lo.y, hi.y, (i + .5f) / n);
            s.to(at({(lo.x + hi.x) * .5f, -.012f, z}) * Mat4::rotation_x(.7f)).box({}, {hi.x - lo.x - .02f, .03f, .005f}, gray, .001f);
        }
    }

    void leading(Shop s) {
        auto y = s.as(yoke);
        // Box frame between the yoke and the articulation, with tank above the drum.
        y.plate(fillet({{.20f, .56f}, {1.02f, .56f}, {1.08f, .80f}, {1.02f, 1.20f}, {.14f, 1.20f}, {.14f, .66f}}, .06f, 5), -.55f, .55f, coat, .012f);
        y.box({1.12f, 0, 1.36f}, {.30f, 1.9f, .22f}, coat, .02f);
        y.plate(fillet({{1.44f, 1.53f}, {2.16f, 1.53f}, {2.22f, 1.60f}, {2.12f, 1.80f}, {1.84f, 1.93f}, {1.44f, 1.96f}}, .07f, 6), -1.02f, 1.02f, coat, .045f);
        y.ring(fillet(rect(1.50f, 1.56f, 2.06f, 1.77f), .05f, 5), fillet(rect(1.506f, 1.566f, 2.054f, 1.764f), .046f, 5), -1.022f, -1.018f, black);
        for (float e : sides) {
            y.lathe({1.74f, e * .62f, 1.94f}, Vec3{.08f, 0, 1}, {{.085f, -.02f}, {.085f, .03f}, {.075f, .042f}, {0, .044f}}, black, 28);
            y.box({1.74f, e * .62f, 1.995f}, {.12f, .025f, .03f}, black, .008f);
            floodlight(s.as(lamp), {2.12f, e * .74f, 1.88f}, {1, 0, -.15f});
            s.as(lamp).box({2.205f, e * .86f, 1.66f}, {.03f, .20f, .07f}, amber, .008f);
        }
        for (float e : sides) y.rod({2.02f, e * .42f, 1.82f}, {1.98f, e * .42f, 2.00f}, .012f, zinc);
        y.rod({1.98f, -.42f, 2.00f}, {1.98f, .42f, 2.00f}, .012f, zinc);
        auto nose = y.to(plane({2.236f, -.98f, 1.40f}, Y, Z));
        nose.to(at({0, -.006f, .055f})).hazard(1.96f, .10f, .16f, coat, black);
        // Platform with checker-plate cleats and boarding steps.
        auto c = s.as(cab);
        c.box({.70f, 0, 1.285f}, {1.48f, 1.88f, .07f}, gray, .01f);
        for (float e : sides) {
            for (int i = 0; i < 26; ++i) c.to(at({.02f + i * .054f, e * .89f, 1.322f}) * Mat4::rotation_z(i % 2 ? .8f : -.8f)).box({}, {.035f, .009f, .005f}, steel, .002f);
            for (float z : {.50f, .78f, 1.05f}) {
                c.box({.52f, e * .86f, z}, {.42f, .20f, .025f}, gray, .004f);
                for (int i = 0; i < 8; ++i) c.box({.345f + i * .05f, e * .86f, z + .014f}, {.012f, .18f, .008f}, steel, .002f);
            }
            for (float x : {.31f, .73f}) c.bar({x, e * .83f, .46f}, {x, e * .83f, 1.27f}, .06f, .014f, coat, X);
            c.rod({-.02f, e * .90f, 1.32f}, {-.02f, e * .90f, 1.95f}, .014f, black);
            c.rod({-.02f, e * .90f, 1.95f}, {-.02f, e * .80f, 2.02f}, .014f, black);
        }
        operator_cab(s);
    }

    void operator_cab(Shop s) {
        auto c = s.as(cab);
        float y1 = .80f, z0 = 1.32f, z1 = 2.72f, x0 = .02f, x1 = 1.36f;
        for (float e : sides) {
            // Rear corner posts carry the rollover load; front posts are slimmer.
            c.bar({x0, e * y1, z0}, {x0 + .05f, e * y1, z1}, .08f, .09f, gray, X, .015f);
            c.bar({x1, e * y1, z0}, {x1 - .10f, e * y1, z1}, .06f, .06f, gray, X, .012f);
            if (open) {
                c.rod({x0 + .02f, e * y1, 1.86f}, {x1 - .04f, e * y1, 1.86f}, .018f, black);
                continue;
            }
            auto f = c.to(Y * (e * y1));
            bay(f, {{x0 + .05f, z0 + .02f}, {x0 + .92f, z0 + .02f}, {x0 + .90f, z1 - .02f}, {x0 + .09f, z1 - .02f}}, .035f, .04f, black, window);
            bay(f, {{x0 + .93f, z0 + .02f}, {x1 - .03f, z0 + .02f}, {x1 - .125f, z1 - .02f}, {x0 + .91f, z1 - .02f}}, .028f, .04f, black, window);
            c.box({x0 + .14f, e * (y1 + .035f), 1.98f}, {.05f, .03f, .17f}, black, .012f);
            for (float z : {1.5f, 2.1f, 2.6f}) c.rod({x0 + .915f, e * (y1 + .028f), z - .04f}, {x0 + .915f, e * (y1 + .028f), z + .04f}, .014f, zinc, 12);
        }
        if (!open) {
            Vec3 rake{-.10f, 0, z1 - z0};
            bay(c.to(plane({x1, y1 - .03f, z0 + .02f}, -Y, rake)), rect(0, 0, 2 * y1 - .06f, length(rake) - .04f), .032f, .035f, black, window);
            bay(c.to(plane({x0, -y1 + .04f, z0 + .02f}, Y, {.05f, 0, z1 - z0})), rect(0, 0, 2 * y1 - .08f, z1 - z0 - .04f), .036f, .035f, black, window);
            c.rod({x1 + .01f, .30f, z0 + .12f}, {x1 - .015f, .02f, z0 + .70f}, .006f, black, 8);
            c.bar({x1 + .003f, .11f, z0 + .30f}, {x1 - .035f, -.02f, z0 + .86f}, .008f, .022f, rubber, X, .002f);
        }
        Poly lid = fillet(rect(x0 - .14f, -y1 - .10f, x1 + .06f, y1 + .10f), .13f, 6);
        c.to(Mat4::from_basis(X, -Z, Y, {0, 0, z1 + .06f})).plate(lid, -.075f, .055f, params.get_float("white_roof", 1) > 0 ? white_roof : coat, .035f);
        c.box({.52f, 0, z1 + .15f}, {.62f, .82f, .05f}, gray, .02f);
        for (int i = 0; i < 9; ++i) c.box({.28f + i * .06f, 0, z1 + .178f}, {.012f, .68f, .008f}, black, .002f);
        beacon(s.as(lamp), {.06f, .62f, z1 + .15f});
        for (float e : sides) {
            floodlight(s.as(lamp), {x1 + .02f, e * .62f, z1 + .02f}, {1, 0, -.4f});
            floodlight(s.as(lamp), {x0 - .13f, e * .62f, z1 + .02f}, {-1, 0, -.4f});
            c.rod({x1 - .08f, e * y1, 2.52f}, {x1 + .16f, e * (y1 + .23f), 2.50f}, .011f, black);
            auto m = s.as(lamp).to(at({x1 + .17f, e * (y1 + .24f), 2.32f}) * Mat4::rotation_z(e * .22f));
            m.box({}, {.045f, .17f, .34f}, black, .018f);
            m.box({-.023f, 0, 0}, {.003f, .145f, .31f}, chrome, .001f);
        }
        auto i = s.as(inside);
        operator_seat(i.to(Vec3{.46f, .18f, 1.33f}));
        steering(i, {1.12f, .18f, 1.33f}, {.90f, .18f, 2.02f}, .19f);
        i.box({1.12f, .18f, 1.86f}, {.20f, .44f, .22f}, black, .04f);
        i.box({.56f, -.18f, 1.78f}, {.48f, .13f, .07f}, black, .02f);
        i.rod({.74f, -.18f, 1.8f}, {.76f, -.18f, 1.95f}, .012f, black);
    }
    Mat white_roof = enamel("Heat-reflective roof white", {.60f, .60f, .57f}, .62f);

    void trailing(Shop s) {
        auto y = s.as(yoke);
        y.plate(fillet({{-.20f, .56f}, {-1.02f, .56f}, {-1.08f, .80f}, {-1.02f, 1.22f}, {-.14f, 1.22f}, {-.14f, .66f}}, .06f, 5), -.52f, .52f, coat, .012f);
        auto h = s.as(hood);
        // The bonnet falls away over the rear drum for sight lines to its edge.
        Poly side = fillet({{-.17f, 1.24f}, {-1.10f, 1.24f}, {-1.24f, 1.50f}, {-2.17f, 1.50f}, {-2.24f, 1.58f}, {-2.17f, 1.70f}, {-1.75f, 1.86f}, {-.95f, 2.02f}, {-.17f, 2.05f}}, .10f, 6);
        h.plate(side, -.92f, .92f, coat, .06f);
        for (float e : sides) {
            auto f = h.to(at({0, e * .922f, 0}) * (e > 0 ? Mat4::rotation_z(kPi) : Mat4{}));
            float m = e > 0 ? -1.f : 1.f;
            auto flip = [&](Poly p) {
                for (Vec2& v : p) v.x *= m;
                if (m < 0) std::reverse(p.begin(), p.end());
                return p;
            };
            louvres(f, flip(rect(-.92f, 1.36f, -.32f, 1.84f)), 11);
            f.ring(fillet(flip({{-2.10f, 1.55f}, {-1.10f, 1.55f}, {-1.10f, 1.93f}, {-1.70f, 1.80f}, {-2.10f, 1.65f}}), .05f, 5),
                   inset(fillet(flip({{-2.10f, 1.55f}, {-1.10f, 1.55f}, {-1.10f, 1.93f}, {-1.70f, 1.80f}, {-2.10f, 1.65f}}), .05f, 5), .007f), -.002f, .002f, black);
            f.box({m * -1.22f, -.012f, 1.74f}, {.12f, .024f, .035f}, black, .008f);
            s.as(lamp).box({-2.245f, e * .74f, 1.60f}, {.03f, .22f, .09f}, black, .01f);
            s.as(lamp).box({-2.262f, e * .79f, 1.60f}, {.008f, .09f, .07f}, red, .003f);
            s.as(lamp).box({-2.262f, e * .69f, 1.60f}, {.008f, .09f, .07f}, amber, .003f);
            y.lathe({-1.82f, e * .75f, 1.85f}, Z, {{.07f, -.05f}, {.07f, .0f}, {.062f, .012f}, {0, .014f}}, black, 24);
        }
        // Radiator discharge screen and centre bonnet crease.
        Vec3 fall = normalize(Vec3{-1.0f, 0, -.16f});
        auto lid = h.to(plane({-1.0f, 0, 2.021f}, -fall, Y));
        lid.plate(fillet(rect(-.40f, -.46f, .34f, .46f), .05f, 5), -.006f, .006f, black, 0);
        for (int i = 0; i < 18; ++i) lid.box({-.37f + i * .04f, -.009f, 0}, {.010f, .012f, .90f}, gray, .002f);
        for (float e : {-.3f, 0.f, .3f}) lid.box({-.03f, -.012f, e}, {.72f, .012f, .012f}, gray, .002f);
        h.lathe({-.42f, -.66f, 2.0f}, Z, {{.07f, 0}, {.07f, .05f}, {.045f, .06f}, {.045f, .36f}, {.039f, .36f}, {.039f, .2f}, {0, .2f}}, steel, 28);
        h.lathe({-.42f, .66f, 2.02f}, Z, {{.05f, 0}, {.05f, .05f}, {.10f, .06f}, {.10f, .15f}, {.08f, .17f}, {0, .175f}}, black, 28);
        for (float e : sides) h.rod({-1.62f, e * .84f, 1.86f}, {-1.52f, e * .84f, 2.0f}, .011f, zinc), h.rod({-1.52f, e * .84f, 2.0f}, {-1.05f, e * .84f, 2.09f}, .011f, zinc), h.rod({-1.05f, e * .84f, 2.09f}, {-.98f, e * .84f, 1.98f}, .011f, zinc);
        auto tail = y.to(plane({-2.236f, .98f, 1.40f}, -Y, Z));
        tail.to(at({0, -.006f, .055f})).hazard(1.96f, .10f, .16f, coat, black);
    }

    void articulation(const Mat4& a, const Mat4& b) {
        auto s = group("Articulation", joint);
        // Stacked clevis ears share the king pin on the machine axis.
        for (float z : {.66f, 1.06f}) {
            s.to(a).box({.11f, 0, z}, {.26f, .30f, .06f}, gray, .012f);
            for (float dz : {-.055f, .055f}) s.to(b).box({-.11f, 0, z + dz}, {.26f, .30f, .045f}, gray, .012f);
        }
        s.lathe(Z * .56f, Z, {{0, 0}, {.09f, 0}, {.09f, .60f}, {.075f, .62f}, {0, .62f}}, steel, 32);
        for (float e : sides) s.ram(b.transform_point({-.52f, e * .60f, .80f}), a.transform_point({.52f, e * .60f, .80f}), .042f, .54f, black, chrome);
        for (float e : sides) {
            s.to(b).box({-.52f, e * .56f, .80f}, {.12f, .12f, .10f}, gray, .01f);
            s.to(a).box({.52f, e * .56f, .80f}, {.12f, .12f, .10f}, gray, .01f);
        }
        for (int i = 0; i < 6; ++i) {
            float y = -.24f + .09f * i;
            Vec3 p = b.transform_point({-.15f, y, 1.12f}), q = a.transform_point({.15f, y * .9f, 1.10f});
            rope(hoses, {p, p + Vec3{.05f, 0, .02f}, (p + q) * .5f + Vec3{0, .02f * i - .05f, .09f}, q + Vec3{-.05f, 0, .02f}, q}, .013f);
        }
    }

    void ground() {
        auto& t = out.terrain_hint;
        t.ground_material = t.accent_material = mat_id(B::GravelRoad);
        t.slope_deg = 0;
        t.relief_amplitude = .05f;
        t.scatter_grass = false;
        t.patch_radius = 22;
        t.preferred_camera_dist = 8;
        t.preferred_target_z = 1.25f;
        // Aggregate base is graded first; the paver has left one full lane on it.
        CutoutVolume base;
        base.half_extents = {21, 3.2f, .1f};
        base.target_z = -.05f;
        base.blend_width = 1.5f;
        CutoutVolume lane = base;
        lane.half_extents = {21, 1.36f, .1f};
        lane.target_z = -.004f;
        lane.blend_width = .06f;
        lane.surface_material = mat_id(B::AsphaltWeathered);
        out.cutouts = {base, lane};
        Vec3 q = Rng(seed.child("mat")).unit_sphere() * 30;
        auto m = out.custom_materials.get(mat_id(B::AsphaltWeathered));
        m.name = "Hot mix asphalt";
        m.roughness = .72f;
        Mat fresh = out.custom_materials.register_material(m);
        // Paved lane: closed, sealed texture behind the leading drum and an
        // open, higher screed finish ahead of it.
        auto loose = [&](Vec3 p) { return smoothstep(axle - .02f, axle + .22f, p.x - .02f * gradient_noise(p * 6)); };
        earth("Hot mix lane", {-3.0f, -1.42f}, {3.2f, 1.42f}, .022f, fresh, mat,
              [&](Vec3 p) {
                  return .002f + loose(p) * (.012f + .008f * gradient_noise(p * 41) + .005f * gradient_noise(p * 90));
              },
              [&](Vec3 p) {
                  float n = fbm(p * 1.3f + q, 4), l = loose(p);
                  float lap = std::exp(-std::pow((std::abs(p.y) - 1.0f) / .02f, 2.f)) * (1 - l);
                  float damp = (1 - l) * smoothstep(.15f, .5f, fbm(Vec3{p.x * .5f, p.y * 3.1f, 2} + q, 3) + .15f);
                  float v = .043f * (1 + .35f * n) * (1 + .5f * l) * (1 - .22f * lap) * (1 - .3f * damp);
                  return Vec4{v * 1.03f, v, v * .96f, v * 1.25f};
              }, .1f, 0);
    }

    void build() {
        // Steering rotates each frame half the joint angle about the king pin.
        Mat4 a = Mat4::rotation_z(bend * .5f), b = Mat4::rotation_z(-bend * .5f);
        auto s = group("Leading frame", yoke);
        compactor(s.to(a * at({axle, 0, 0})));
        leading(s.to(a));
        auto t = group("Trailing frame", yoke);
        compactor(t.to(b * at({-axle, 0, 0}) * Mat4::rotation_z(kPi)));
        trailing(t.to(b));
        articulation(a, b);
        unit.curves.push_back(std::move(hoses));
        ground();
        complete(9800, .35f);
        // The shells wipe themselves on every turn; only a tack film remains.
        for (auto& m : out.prototypes.back().meshes)
            for (size_t i = 0; i < m.indices.size(); ++i)
                if (m.face_materials[i / 3] == shell) {
                    auto& a = m.attrs[m.indices[i]];
                    Vec3 p = m.positions[m.indices[i]];
                    a.wear = .35f * wear * smoothstep(.1f, .5f, fbm(p * Vec3{1.2f, 5, 1.2f}, 3) + .12f);
                    a.moisture = a.drip_factor = 0;
                    a.color_jitter = .35f * gradient_noise(p * Vec3{2, 24, 2});
                }
    }
};

bool generate(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out = {};
    out.asset_name = "vibratory_asphalt_roller";
    out.category = "vehicle.construction";
    Roller(out, seed, params, env).build();
    return true;
}
} // namespace
SIERRA_DEFINE_ASSET("vibratory_asphalt_roller", "vehicle.construction",
                    "Articulated tandem vibratory roller with polished drums, spray bars and glazed ROPS cab", generate)
