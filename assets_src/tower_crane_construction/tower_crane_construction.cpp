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
Vec2 polar(float a, float r) {
    return {r * std::cos(a), r * std::sin(a)};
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

// Hammerhead tower crane. The mast is plumb over the origin; everything above
// the slewing ring is authored with the jib along +X and slewed as one unit.
struct TowerCrane : Machine {
    using Machine::Machine;
    PartId footing = out.register_part("Cruciform footing", "crane.foundation");
    PartId block = out.register_part("Central ballast blocks", "crane.ballast");
    PartId mast = out.register_part("Lattice mast", "crane.mast");
    PartId ladder = out.register_part("Ladders and rest platforms", "crane.access");
    PartId ring = out.register_part("Slewing ring and drives", "crane.slewing");
    PartId cab = out.register_part("Operator cab", "crane.cab");
    PartId window = out.register_part("Cab glazing", "crane.glass");
    PartId apex = out.register_part("Towerhead", "crane.towerhead");
    PartId jib = out.register_part("Triangular working jib", "crane.jib");
    PartId tail = out.register_part("Counter-jib and machinery", "crane.counter_jib");
    PartId counter = out.register_part("Counterweight slabs", "crane.counterweight");
    PartId ties = out.register_part("Pendant tie bars", "crane.pendant");
    PartId trolley = out.register_part("Trolley and hook block", "crane.trolley");
    PartId rope_part = out.register_part("Hoist and trolley ropes", "crane.rope");
    PartId lamp = out.register_part("Obstruction and flood lights", "crane.lamp");
    PartId pad = out.register_part("Base hardstand", "ground.gravel");

    bool all_red = params.get_string("paint", "yellow") == "red";
    Mat red_coat = enamel("Signal red", {.36f, .007f, .004f}, .42f);
    Mat yellow = all_red ? red_coat : enamel("Tower crane yellow", {.66f, .235f, .001f}, .60f);
    Mat gray = enamel("Machinery gray", {.10f, .104f, .108f}, .13f);
    Mat wire = finish("Greased wire rope", {.12f, .115f, .11f}, .16f, .5f, .55f);
    Mat grate = finish("Galvanised grating", {.30f, .305f, .305f}, .31f, .5f, .7f);
    Mat concrete = precast();
    float side = 1.70f, bay_height = 3.0f, foot = 1.15f;
    int sections = std::clamp(int(std::lround((params.get_float("mast_height", 28.2f) - foot) / 3)), 4, 16);
    float top = foot + sections * bay_height;
    float slew = deg_to_rad(params.get_float("slew_deg", 24));
    int bays = std::clamp(int(std::lround(params.get_float("jib_length", 34) / 2)), 9, 30);
    Mat4 upper = at({0, 0, top}) * Mat4::rotation_z(slew);
    CurveSet ropes = strands("Wire ropes", wire, rope_part), cables = strands("Power cables", black, ladder);
    // Jib datum in the slewing frame: bottom chords, top chord, root station.
    float low = 1.72f, high = 3.02f, half = .62f, root = 1.10f, pitch = 2.0f;
    Vec3 peak{-.35f, 0, 7.45f};

    Mat precast() {
        auto m = out.custom_materials.get(mat_id(B::CastConcrete));
        m.name = "Precast ballast concrete";
        // New precast has no biological growth, so keep only the mortar grain.
        m.micro_detail = MicroDetailType::LimeMortar;
        m.bump_scale = 90;
        m.bump_strength = .12f;
        m.reflectance = Spectrum12::from_rgb_and_nir({.255f, .245f, .218f}, .275f);
        m.weathering_tint = {.13f, .115f, .088f};
        return out.custom_materials.register_material(m);
    }

    // Square hollow section between two nodes, broad faces squared to `up`.
    void tube(const Shop& s, Vec3 a, Vec3 b, float w, Mat m, Vec3 up = Z) { s.bar(a, b, w, w, m, up, w * .14f); }

    void base() {
        auto s = group("Cruciform base", footing);
        // Two crossing ground beams with chamfered arrises, cast below grade.
        Poly section = fillet({{-.52f, -.62f}, {.52f, -.62f}, {.52f, .34f}, {.44f, .42f}, {-.44f, .42f}, {-.52f, .34f}}, .02f, 3);
        s.plate(section, -3.35f, 3.35f, concrete, .03f);
        for (float e : sides) s.to(Mat4::rotation_z(kHalfPi)).plate(section, e * .44f, e * 3.35f, concrete, .03f);
        // Welded cross frame, bolted down and carrying the mast shoes.
        for (int k = 0; k < 4; ++k) {
            auto f = s.to(Mat4::rotation_z(kHalfPi * k)).as(mast);
            for (float z : {.52f, .98f}) f.box({1.62f, 0, z}, {3.0f, .36f, .035f}, yellow, .005f);
            for (float y : {-.10f, .10f}) f.box({1.62f, y, .75f}, {3.0f, .024f, .44f}, yellow, .004f);
            for (float x : {.95f, 1.6f, 2.3f, 3.02f}) f.box({x, 0, .75f}, {.022f, .34f, .44f}, yellow, .003f);
            f.box({2.92f, 0, .475f}, {.55f, .62f, .05f}, steel, .006f);
            for (float x : {2.72f, 3.12f})
                for (float y : sides) {
                    f.rod({x, y * .25f, .42f}, {x, y * .25f, .64f}, .020f, zinc, 12);
                    stud(f, {x, y * .25f, .50f}, Z, .032f);
                }
        }
        float c = side * .5f;
        for (float x : sides)
            for (float y : sides) {
                Vec3 shoe{x * c, y * c, foot};
                auto m = s.as(mast);
                m.box({x * c, y * c, 1.03f}, {.36f, .36f, .06f}, yellow, .008f);
                m.box({x * c, y * c, foot - .04f}, {.27f, .27f, .14f}, yellow, .01f);
                for (Vec3 dir : {X * x, Y * y}) {
                    Vec3 e = dir * 1.74f + Z * 1.0f;
                    tube(m, e, shoe + Z * (bay_height * .99f), .12f, yellow, cross(dir, Z));
                    m.box(e, {.30f, .30f, .10f}, yellow, .012f);
                }
                // Outer frame joins the corner shoes to the cross arms.
                tube(m, {x * c, 0, .98f}, {x * c, y * c, 1.03f}, .14f, yellow);
                tube(m, {0, y * c, .98f}, {x * c, y * c, 1.03f}, .14f, yellow);
            }
    }

    // Cast slabs with lifting recesses and stacking keys. Local XZ outline.
    void slab(const Shop& s, Vec3 size, Seed key) {
        Rng rng(key);
        float tone = rng.range(-.55f, .55f), chip = rng.range(.018f, .034f);
        Mesh m;
        m.default_material = concrete;
        m.default_part = s.part;
        Shop t{m, s.part};
        t.plate(fillet(rect(-size.x / 2, -size.z / 2, size.x / 2, size.z / 2), chip, 2), -size.y / 2, size.y / 2, concrete, chip);
        geom_ops::append_mesh(s.mesh, m, s.frame, tone);
        for (float e : sides) {
            s.box({e * size.x * .27f, 0, size.z / 2 + .001f}, {.24f, std::min(.16f, size.y * .5f), .008f}, black, .003f);
            s.hoop({e * size.x * .27f, 0, size.z / 2 + .012f}, Y, .062f, .011f, steel, 24);
            for (float y : sides) s.box({e * size.x * .30f, y * size.y * .5f, -size.z * .30f}, {.10f, .006f, .05f}, black, .002f);
        }
    }

    void ballast() {
        auto s = group("Central ballast", block);
        int layers = std::clamp(int(params.get_float("ballast_layers", 3)), 0, 4);
        for (int side_index = 0; side_index < 4; ++side_index) {
            auto f = s.to(Mat4::rotation_z(kHalfPi * side_index));
            // Blocks straddle each cross arm on hardwood bearers.
            float width = side_index % 2 ? 2.55f : 3.55f;
            for (int k = 0; k < 2; ++k)
                for (int j = 0; j < layers; ++j) {
                    Seed key = seed.child("ballast", side_index * 32 + k * 8 + j);
                    Rng rng(key.child("set"));
                    float dx = rng.range(-.018f, .018f), dy = rng.range(-.035f, .035f), yaw = rng.range(-.007f, .007f);
                    auto b = f.to(at({2.24f + .585f * k + dx, dy, 1.355f + .665f * j}) * Mat4::rotation_z(kHalfPi + yaw));
                    slab(b, {width, .55f, .645f}, key);
                }
            for (float y : {-.75f, .75f}) f.box({2.53f, y * width / 3.f, 1.015f}, {1.2f, .12f, .035f}, gray, .008f);
        }
    }

    uint32_t mast_section() {
        Prototype p;
        p.name = "Three-metre mast section";
        Shop s{p.meshes.emplace_back(), mast};
        float c = side * .5f, h = bay_height;
        for (float x : sides)
            for (float y : sides) {
                Vec3 q{x * c, y * c, 0};
                // Rolled angle chords with fishplate joints and drive pins.
                s.box(q + Vec3{0, y * .075f, h / 2}, {.165f, .022f, h}, yellow, .004f);
                s.box(q + Vec3{x * .075f, 0, h / 2}, {.022f, .165f, h}, yellow, .004f);
                s.box(q + Vec3{x * .02f, y * .02f, h / 2}, {.09f, .09f, h}, yellow, .012f);
                for (float z : {.13f, h - .13f}) {
                    s.box(q + Vec3{0, y * .098f, z}, {.20f, .028f, .25f}, yellow, .006f);
                    s.box(q + Vec3{x * .098f, 0, z}, {.028f, .20f, .25f}, yellow, .006f);
                    for (float e : sides) s.pin(q + Vec3{e * .05f, y * .118f, z}, Y, .022f, .026f, steel);
                }
            }
        for (int f = 0; f < 4; ++f) {
            // Each face: ring struts and warren bracing on gusset plates.
            auto w = s.to(Mat4::rotation_z(kHalfPi * f) * at({0, -c, 0}));
            for (float z : {.05f, h * .5f, h - .05f}) tube(w, {-c, 0, z}, {c, 0, z}, .075f, yellow);
            for (int k = 0; k < 2; ++k) {
                float z0 = k * h * .5f + .10f, z1 = (k + 1) * h * .5f - .10f, e = k % 2 ? -1.f : 1.f;
                tube(w, {-e * (c - .06f), -.01f, z0}, {e * (c - .06f), -.01f, z1}, .075f, yellow, Y);
                w.plate(fillet({{-e * (c - .02f), z0 - .08f}, {-e * (c - .30f), z0 - .05f}, {-e * (c - .02f), z0 + .22f}}, .02f, 2), -.055f, -.041f, yellow, .002f);
                w.plate(fillet({{e * (c - .02f), z1 + .08f}, {e * (c - .30f), z1 + .05f}, {e * (c - .02f), z1 - .22f}}, .02f, 2), -.055f, -.041f, yellow, .002f);
            }
        }
        // Internal ladder with hoops and a half-landing grating.
        auto l = s.as(ladder);
        for (float x : {-.20f, .20f}) l.rod({x, .48f, 0}, {x, .48f, h}, .017f, zinc, 8);
        for (int i = 0; i < 10; ++i) l.rod({-.20f, .48f, .15f + i * .3f}, {.20f, .48f, .15f + i * .3f}, .011f, zinc, 6);
        for (float z : {.4f, 1.3f, 2.2f}) l.hoop({0, .16f, z}, Z, .34f, .012f, zinc, 20);
        l.box({0, -.34f, h - .12f}, {side - .24f, .92f, .025f}, grate, .003f);
        for (int i = 0; i < 12; ++i) l.box({-.66f + i * .12f, -.34f, h - .10f}, {.014f, .90f, .02f}, grate, .002f);
        return sub(std::move(p), 12);
    }

    void cage(const Shop& s, Vec2 lo, Vec2 hi, float z, float h, bool open_front) {
        // Handrail, knee rail, toe board and stanchions round a deck.
        std::vector<Vec3> c{{lo.x, lo.y, z}, {hi.x, lo.y, z}, {hi.x, hi.y, z}, {lo.x, hi.y, z}};
        for (int i = 0; i < 4; ++i) {
            if (open_front && i == 1) continue;
            Vec3 a = c[i], b = c[(i + 1) % 4];
            int n = std::max(1, int(length(b - a) / 1.1f));
            for (int k = 0; k <= n; ++k) {
                Vec3 q = lerp(a, b, float(k) / n);
                s.rod(q, q + Z * h, .019f, yellow, 8);
            }
            for (float f : {.52f, 1.f}) s.rod(a + Z * (h * f), b + Z * (h * f), .018f, yellow, 8);
            s.bar(a + Z * .06f, b + Z * .06f, .008f, .12f, yellow, Z, .001f);
        }
    }

    void slewing() {
        auto s = group("Slewing unit", ring).to(at({0, 0, top}));
        float c = side * .5f;
        // Fixed support: chords flare into a stiffened ring seat.
        for (float x : sides) for (float y : sides) {
            s.box({x * c, y * c, .16f}, {.22f, .22f, .34f}, yellow, .012f);
            s.bar({x * c, y * c, .16f}, {x * .55f, y * .55f, .40f}, .18f, .12f, yellow);
        }
        s.lathe(Z * .28f, Z, {{0, 0}, {1.02f, 0}, {1.08f, .04f}, {1.08f, .10f}, {.98f, .11f}, {.98f, .17f}, {0, .17f}}, yellow, 64);
        for (int i = 0; i < 72; ++i) {
            float a = kTwoPi * i / 72;
            s.to(Mat4::rotation_z(a)).box({1.0f, 0, .47f}, {.05f, .036f, .08f}, steel, .003f);
        }
        s.lathe(Z * .44f, Z, {{0, 0}, {.98f, 0}, {.98f, .09f}, {1.09f, .095f}, {1.09f, .18f}, {1.03f, .19f}, {0, .19f}}, gray, 64);
        flange(s, Z * .63f, Z, .96f, 36, .018f);
        s.box({0, 0, -.06f}, {side + 1.0f, side + 1.0f, .03f}, grate, .004f);
        cage(s.as(ladder), {-1.34f, -1.34f}, {1.34f, 1.34f}, -.05f, 1.05f, false);

        auto r = Shop{s.mesh, ring, upper};
        // Rotating platform, slew motors and walkway around the towerhead.
        r.box({0, 0, .70f}, {2.35f, 2.2f, .14f}, red_coat, .015f);
        for (float y : sides) {
            r.box({.0f, y * .78f, 1.06f}, {1.9f, .10f, .62f}, red_coat, .012f);
            r.lathe({.72f, y * 1.12f, .52f}, Z, {{.0f, 0}, {.10f, 0}, {.10f, .22f}, {.16f, .24f}, {.16f, .50f}, {.12f, .54f}, {.12f, .92f}, {.09f, .96f}, {0, .97f}}, gray, 28);
            for (int i = 0; i < 6; ++i) r.lathe({.72f, y * 1.12f, 1.09f + i * .055f}, Z, {{.12f, 0}, {.135f, .004f}, {.135f, .012f}, {.12f, .016f}}, gray, 28);
        }
        r.as(ladder).box({-.35f, 0, 1.40f}, {2.5f, 3.0f, .035f}, grate, .004f);
        for (int i = 0; i < 20; ++i) r.as(ladder).box({-1.55f + i * .125f, 0, 1.425f}, {.014f, 2.96f, .02f}, grate, .002f);
        cage(r.as(ladder), {-1.56f, -1.48f}, {.86f, 1.48f}, 1.42f, 1.08f, true);
    }

    void towerhead() {
        auto s = Shop{group("Towerhead", apex).mesh, apex, upper};
        // Four raking legs meet at the pendant head.
        float z0 = 1.40f;
        auto leg = [&](float x, float y, float t) { return lerp(Vec3{x * .72f, y * .68f, z0}, peak + Vec3{x * .13f, y * .15f, -.30f}, t); };
        for (float x : sides)
            for (float y : sides) {
                tube(s, Vec3{x * .72f, y * .68f, .72f}, leg(x, y, 0), .17f, red_coat, X);
                tube(s, leg(x, y, 0), leg(x, y, 1), .135f, red_coat, X);
            }
        constexpr int panels = 5;
        for (int i = 0; i < panels; ++i) {
            float t0 = 1 - std::pow(1 - float(i) / panels, 1.12f), t1 = 1 - std::pow(1 - float(i + 1) / panels, 1.12f);
            for (float e : sides) {
                float k = i % 2 ? -1.f : 1.f;
                tube(s, leg(-1, e, t1), leg(1, e, t1), .06f, red_coat);
                tube(s, leg(e, -1, t1), leg(e, 1, t1), .06f, red_coat);
                tube(s, leg(-k, e, t0), leg(k, e, t1), .06f, red_coat, Y);
                tube(s, leg(e, -k, t0), leg(e, k, t1), .06f, red_coat, X);
            }
        }
        s.box(peak - Z * .22f, {.42f, .46f, .24f}, red_coat, .015f);
        for (float y : {-.16f, .16f}) s.to(peak).plate(fillet({{-.42f, -.26f}, {.42f, -.26f}, {.30f, .16f}, {-.30f, .16f}}, .06f, 4), y - .018f, y + .018f, red_coat, .005f);
        for (float x : {-.26f, .26f}) s.pin(peak + X * x, Y, .23f, .05f, steel);
        s.lathe(peak + Vec3{0, -.05f, .02f}, Y, {{0, 0}, {.21f, 0}, {.225f, .012f}, {.195f, .05f}, {.225f, .088f}, {.21f, .1f}, {0, .1f}}, gray, 36);
        // Climbing ladder up the rear face, anemometer and obstruction lamp.
        Vec3 a{-.92f, 0, 1.45f}, e = peak + Vec3{-.34f, 0, -.1f};
        for (float y : {-.18f, .18f}) s.as(ladder).rod(a + Y * y, e + Y * y, .016f, zinc, 8);
        for (int i = 1; i < 19; ++i) s.as(ladder).rod(lerp(a, e, i / 19.f) - Y * .18f, lerp(a, e, i / 19.f) + Y * .18f, .010f, zinc, 6);
        s.rod(peak + Z * .1f, peak + Z * .95f, .02f, zinc, 10);
        s.as(lamp).lathe(peak + Z * .95f, Z, {{.06f, 0}, {.06f, .03f}, {.045f, .035f}, {.045f, .13f}, {.03f, .16f}, {0, .165f}}, red, 24);
        s.rod(peak + Vec3{0, 0, .55f}, peak + Vec3{0, .36f, .60f}, .010f, zinc, 8);
        for (int i = 0; i < 3; ++i) {
            float q = kTwoPi * i / 3 + .4f;
            Vec3 c = peak + Vec3{0, .36f, .68f};
            s.rod(c, c + Vec3{.13f * std::cos(q), .13f * std::sin(q), 0}, .006f, zinc, 6);
            s.lathe(c + Vec3{.14f * std::cos(q), .14f * std::sin(q), -.035f}, Z, {{.015f, 0}, {.038f, .035f}, {.015f, .07f}}, black, 12);
        }
    }

    void operator_cab() {
        // Hung on the right of the towerhead, just below the jib.
        auto s = Shop{group("Operator cab", cab).mesh, cab, upper * at({.98f, -1.62f, .52f})};
        float w = .60f, h = 2.12f;
        Poly profile{{-.98f, .86f}, {.62f, .86f}, {.98f, 1.02f}, {.80f, h - .06f}, {-.98f, h - .06f}};
        for (float y : sides) {
            auto f = s.to(Y * (y * w));
            bay(f, profile, .055f, .05f, yellow, window);
            f.plate(fillet({{-.98f, .04f}, {.36f, .04f}, {.78f, .34f}, {.98f, 1.0f}, {.62f, .88f}, {-.98f, .88f}}, .05f, 4), -.026f, .026f, yellow, .006f);
            f.bar({-.18f, 0, .84f}, {-.18f, 0, h - .08f}, .045f, .045f, yellow, X);
        }
        bay(s.to(plane({.985f, w - .02f, 1.0f}, -Y, {-.18f, 0, 1.06f})), rect(0, 0, 2 * w - .04f, 1.07f), .045f, .05f, yellow, window);
        bay(s.to(plane({.40f, w - .02f, .07f}, -Y, {.58f, 0, .93f})), rect(0, 0, 2 * w - .04f, 1.09f), .045f, .05f, yellow, window);
        s.box({-.98f, 0, 1.06f}, {.05f, 2 * w, 2.0f}, yellow, .01f);
        s.box({-.32f, 0, .05f}, {1.36f, 2 * w, .08f}, gray, .012f);
        s.box({-.09f, 0, h}, {2.0f, 2 * w + .14f, .10f}, white_roof, .035f);
        s.box({-.45f, 0, h + .16f}, {.72f, .74f, .24f}, white_roof, .03f);
        for (int i = 0; i < 9; ++i) s.box({-.45f, -.32f + i * .08f, h + .284f}, {.62f, .02f, .01f}, black, .002f);
        for (float x : {-.7f, .4f}) s.bar({x, w + .02f, h - .02f}, {x, w + .62f, h + .12f}, .10f, .14f, red_coat);
        operator_seat(s.to(at({-.38f, 0, .10f})));
        for (float y : sides) {
            s.box({-.10f, y * .36f, .62f}, {.52f, .16f, .14f}, black, .03f);
            s.rod({.10f, y * .36f, .68f}, {.12f, y * .36f, .85f}, .014f, black, 10);
        }
        s.rod({.95f, .1f, 1.10f}, {.86f, -.14f, 1.62f}, .007f, black, 8);
    }
    Mat white_roof = enamel("Cab roof white", {.60f, .60f, .57f}, .62f);

    // Two-metre jib bay. Lacing alternates so consecutive bays close up.
    uint32_t jib_bay(const char* name, float chord, float lace, Mat m) {
        Prototype p;
        p.name = name;
        Shop s{p.meshes.emplace_back(), jib};
        float d = pitch, h = high - low;
        tube(s, {0, 0, h}, {d, 0, h}, chord * 1.1f, m);
        for (float y : sides) {
            tube(s, {0, y * half, 0}, {d, y * half, 0}, chord, m);
            tube(s, {0, y * half, 0}, {d * .5f, 0, h}, lace, m, Y);
            tube(s, {d, y * half, 0}, {d * .5f, 0, h}, lace, m, Y);
            // Trolley runway flange beneath each chord.
            s.box({d * .5f, y * (half + .045f), -chord * .5f - .008f}, {d, .10f, .016f}, m, .002f);
        }
        tube(s, {.02f, -half, 0}, {.02f, half, 0}, lace, m);
        tube(s, {.02f, -half, 0}, {d, half, 0}, lace * .8f, m);
        s.box({d * .5f, 0, h - chord * .62f}, {.20f, .03f, .16f}, m, .003f);
        // Maintenance walkway and lifeline inside the truss.
        s.as(ladder).box({d * .5f, 0, .06f}, {d, .36f, .022f}, grate, .002f);
        for (int i = 0; i < 9; ++i) s.as(ladder).box({.11f + i * .22f, 0, .076f}, {.02f, .35f, .014f}, grate, .002f);
        return sub(std::move(p), 28);
    }

    void working_jib() {
        uint32_t inner = jib_bay("Heavy jib bay", .135f, .075f, yellow), outer = jib_bay("Light jib bay", .11f, .062f, yellow),
                 end = jib_bay("Tip jib bay", .11f, .062f, red_coat);
        for (int i = 0; i < bays; ++i) put(i >= bays - 2 ? end : i < bays * 3 / 5 ? inner : outer, upper * at({root + i * pitch, 0, low}));
        auto s = Shop{group("Jib fittings", jib).mesh, jib, upper};
        float tip = root + bays * pitch;
        // Root clevis, pinned section joints and tip frame with buffers.
        for (float y : sides) {
            s.box({root - .10f, y * half, low}, {.34f, .20f, .20f}, red_coat, .012f);
            s.pin({root - .02f, y * half, low}, Y, .15f, .04f, steel);
            for (int i = 5; i < bays; i += 5) {
                s.box({root + i * pitch, y * half, low}, {.30f, .165f, .165f}, yellow, .008f);
                for (float e : sides) s.pin({root + i * pitch + e * .08f, y * half, low}, Y, .10f, .024f, steel);
            }
            s.box({tip + .05f, y * half, low}, {.12f, .16f, .24f}, red_coat, .012f);
            s.box({tip - .08f, y * (half + .05f), low - .12f}, {.16f, .10f, .16f}, rubber, .02f);
        }
        tube(s, {root, 0, high}, {root - .02f, -half, low}, .10f, red_coat, X);
        tube(s, {root, 0, high}, {root - .02f, half, low}, .10f, red_coat, X);
        tube(s, {tip, 0, high}, {tip, -half, low}, .08f, red_coat, X);
        tube(s, {tip, 0, high}, {tip, half, low}, .08f, red_coat, X);
        s.box({tip + .06f, 0, low}, {.10f, 2 * half, .14f}, red_coat, .01f);
        s.lathe({tip + .02f, -.03f, low + .20f}, Y, {{0, 0}, {.15f, 0}, {.16f, .008f}, {.14f, .03f}, {.16f, .052f}, {.15f, .06f}, {0, .06f}}, gray, 28);
        s.as(lamp).lathe({tip, 0, high + .06f}, Z, {{.05f, 0}, {.05f, .03f}, {.04f, .035f}, {.04f, .12f}, {.025f, .15f}, {0, .15f}}, red, 20);
        // Two pairs of forged pendant bars, link plates at every joint.
        for (float x : {root + std::round(bays * .34f) * pitch, root + std::round(bays * .72f) * pitch}) {
            Vec3 a = peak + X * .26f, b{x, 0, high + .24f};
            pendant(a, b, x < root + bays ? .058f : .046f, 5.0f, .10f);
            s.plate(fillet({{x - .26f, high - .02f}, {x + .26f, high - .02f}, {x + .08f, high + .32f}, {x - .12f, high + .32f}}, .05f, 4), -.026f, .026f, red_coat, .004f);
            s.pin(b, Y, .13f, .035f, steel);
        }
        // Trolley winch at the third bay.
        s.box({root + 4.6f, 0, low + .22f}, {.7f, .5f, .22f}, gray, .02f);
        s.lathe({root + 4.6f, -.30f, low + .48f}, Y, {{0, 0}, {.19f, 0}, {.19f, .02f}, {.12f, .022f}, {.12f, .578f}, {.19f, .58f}, {.19f, .6f}, {0, .6f}}, gray, 28);
        for (float x : {root + 1.5f, root + 15.5f}) floodlight(s.as(lamp), {x, -half - .12f, low - .10f}, {.2f, -.35f, -1});
    }

    void pendant(Vec3 a, Vec3 b, float r, float segment, float gap) {
        auto s = Shop{unit.meshes.back(), ties, upper};
        int n = std::max(1, int(std::lround(length(b - a) / segment)));
        for (float y : sides)
            for (int i = 0; i < n; ++i) {
                Vec3 p = lerp(a, b, float(i) / n) + Y * (y * gap), q = lerp(a, b, float(i + 1) / n) + Y * (y * gap);
                s.rod(p, q, r * .62f, red_coat, 12);
                if (!i) continue;
                s.bar(p - (q - p) * (.16f / length(q - p)), p + (q - p) * (.16f / length(q - p)), .05f, r * 2.6f, steel, Z, .006f);
                s.pin(p, Y, .045f, r * .6f, steel);
            }
    }

    void counter_jib() {
        auto s = Shop{group("Counter-jib", tail).mesh, tail, upper};
        float end = -12.6f, z = 1.62f;
        // Twin plate girders on cross-ties, decked between the webs.
        for (float y : sides) {
            for (float e : sides) s.box({(end - .8f) / 2, y * .70f, z + e * .19f}, {-.8f - end, .17f, .022f}, yellow, .003f);
            s.box({(end - .8f) / 2, y * .70f, z}, {-.8f - end, .014f, .36f}, yellow, .002f);
            for (float x = -1.6f; x > end; x -= 1.0f) s.box({x, y * .70f, z}, {.014f, .15f, .36f}, yellow, .002f);
            s.pin({-.92f, y * .70f, z}, Y, .13f, .045f, steel);
            s.box({-.92f, y * .70f, z}, {.32f, .10f, .34f}, red_coat, .012f);
        }
        for (float x = -1.8f; x > end; x -= 1.8f) tube(s, {x, -.70f, z - .08f}, {x, .70f, z - .08f}, .10f, yellow);
        auto d = s.as(ladder);
        d.box({-5.3f, 0, z + .19f}, {7.6f, 1.24f, .025f}, grate, .003f);
        for (int i = 0; i < 60; ++i) d.box({-1.55f - i * .127f, 0, z + .21f}, {.014f, 1.22f, .018f}, grate, .002f);
        for (float y : sides) {
            d.box({-5.3f, y * 1.04f, z + .19f}, {7.6f, .50f, .025f}, grate, .003f);
            for (int i = 0; i < 8; ++i) d.rod({-1.6f - i * 1.057f, y * 1.28f, z + .19f}, {-1.6f - i * 1.057f, y * 1.28f, z + 1.27f}, .018f, yellow, 8);
            for (float h : {.74f, 1.27f}) d.rod({-1.6f, y * 1.28f, z + h}, {-9.0f, y * 1.28f, z + h}, .017f, yellow, 8);
            d.bar({-1.6f, y * 1.28f, z + .26f}, {-9.0f, y * 1.28f, z + .26f}, .008f, .12f, yellow, Z, .001f);
        }
        // Hoist winch: grooved drum between gearbox and brake.
        Vec3 w{-7.4f, 0, z + .68f};
        s.box({-7.4f, 0, z + .27f}, {1.25f, 1.45f, .12f}, gray, .012f);
        s.lathe(w - Y * .52f, Y, {{0, 0}, {.42f, 0}, {.42f, .03f}, {.27f, .032f}, {.27f, 1.0f}, {.42f, 1.002f}, {.42f, 1.032f}, {0, 1.032f}}, gray, 44);
        for (int i = 0; i < 34; ++i) s.as(rope_part).hoop(w + Y * (-.475f + i * .0285f), Y, .283f, .013f, wire, 36);
        s.box(w + Vec3{.02f, -.68f, -.02f}, {.62f, .28f, .70f}, yellow, .04f);
        s.lathe(w + Vec3{.62f, -.62f, .02f}, Y, {{0, 0}, {.19f, 0}, {.21f, .03f}, {.21f, .74f}, {.19f, .78f}, {0, .78f}}, gray, 32);
        for (int i = 0; i < 11; ++i) s.lathe(w + Vec3{.62f, -.54f + i * .058f, .02f}, Y, {{.21f, 0}, {.228f, .004f}, {.228f, .012f}, {.21f, .016f}}, gray, 32);
        // Switchgear cabinet with door seams, vents and drip roof.
        s.box({-4.2f, .28f, z + 1.02f}, {1.7f, .62f, 1.55f}, gray, .02f);
        s.box({-4.2f, .28f, z + 1.82f}, {1.82f, .74f, .05f}, gray, .015f);
        for (float x : {-4.62f, -3.78f}) {
            auto f = s.to(at({x, -.031f, z + 1.02f}));
            Poly door = fillet(rect(-.39f, -.70f, .39f, .70f), .03f, 3);
            f.ring(door, inset(door, .010f), -.003f, .002f, black);
            f.box({.30f, -.012f, 0}, {.03f, .024f, .16f}, black, .006f);
            for (int i = 0; i < 6; ++i) f.box({-.05f, -.006f, .36f + i * .04f}, {.42f, .012f, .012f}, black, .002f);
        }
        // Counterweights hang between the girders behind the winch.
        int count = std::clamp(int(params.get_float("counterweight_slabs", 6)), 2, 7);
        auto b = s.as(counter);
        for (int i = 0; i < count; ++i) {
            Seed key = seed.child("counterweight", i);
            Rng rng(key.child("set"));
            float lean = rng.range(-.006f, .006f), dz = rng.range(-.02f, .02f);
            auto f = b.to(at({-12.28f + i * .435f, 0, z - .42f + dz}) * Mat4::rotation_z(kHalfPi + lean));
            slab(f, {1.20f, .405f, 2.35f}, key);
            for (float y : sides) {
                f.box({y * .72f, 0, .96f}, {.34f, .26f, .10f}, steel, .01f);
                f.box({y * .56f, 0, 1.10f}, {.09f, .28f, .26f}, steel, .01f);
            }
        }
        s.box({end + .03f, 0, z}, {.05f, 1.56f, .40f}, yellow, .008f);
        s.to(plane({end - .001f, .75f, z - .13f}, -Y, Z)).hazard(1.5f, .26f, .32f, yellow, red_coat, .8f);
        pendant(peak - X * .26f, {-10.2f, 0, z + .42f}, .058f, 5.0f, .16f);
        for (float y : sides) {
            tube(s, {-10.2f, y * .16f, z + .42f}, {-10.2f, y * .70f, z + .20f}, .09f, red_coat, X);
        }
        s.box({-10.2f, 0, z + .42f}, {.18f, .46f, .16f}, red_coat, .012f);
        s.as(lamp).lathe({end + .12f, .7f, z + .20f}, Z, {{.05f, 0}, {.05f, .03f}, {.04f, .035f}, {.04f, .12f}, {0, .15f}}, red, 20);
    }

    void hoist() {
        float x = std::clamp(params.get_float("trolley_radius", 21), root + 7, root + bays * pitch - 1.5f);
        float drop = clampf(params.get_float("hook_height", 11), 3, top - 4) - top;
        auto s = Shop{group("Trolley and hook", trolley).mesh, trolley, upper};
        float z = low - .30f;
        for (float y : sides) {
            s.box({x, y * .60f, z}, {1.45f, .10f, .16f}, red_coat, .012f);
            for (float e : sides) {
                s.plate(fillet(rect(x + e * .55f - .11f, z, x + e * .55f + .11f, low + .10f), .03f, 3), y * .79f, y * .815f, red_coat, .003f);
                s.lathe({x + e * .55f, y * .69f, low - .025f}, Y * y, {{0, 0}, {.085f, 0}, {.085f, .07f}, {.10f, .075f}, {.10f, .095f}, {0, .1f}}, steel, 24);
            }
        }
        for (float e : {-.62f, -.22f, .22f, .62f}) s.box({x + e, 0, z}, {.09f, 1.24f, .12f}, red_coat, .01f);
        for (float e : sides) s.lathe({x + e * .22f, -.05f, z - .10f}, Y, {{0, 0}, {.19f, 0}, {.205f, .012f}, {.175f, .05f}, {.205f, .088f}, {.19f, .1f}, {0, .1f}}, gray, 32);
        // Service basket travels with the trolley.
        s.as(ladder).box({x, -1.12f, z - .06f}, {1.1f, .56f, .025f}, grate, .003f);
        cage(s.as(ladder), {x - .55f, -1.40f}, {x + .55f, -.86f}, z - .05f, 1.0f, false);

        auto w = [&](Vec3 p) { return upper.transform_point(p); };
        auto line = [&](Vec3 a, Vec3 b, float sag, float r) { rope(ropes, {w(a), w((a + b) * .5f - Z * sag), w(b)}, r); };
        // Winch to towerhead sheave, out along the jib, down two parts and back.
        Vec3 deflect{.10f, 0, high + .30f};
        line({-7.2f, .1f, 2.55f}, {-.28f, 0, high + .62f}, .05f, .014f);
        rope(ropes, {w({-.28f, 0, high + .62f}), w({-.08f, 0, high + .66f}), w(deflect)}, .014f);
        line(deflect, {x - .40f, 0, z + .02f}, .16f, .014f);
        line({x + .40f, 0, z + .02f}, {root + bays * pitch - .3f, 0, low + .22f}, .10f, .014f);
        for (float y : {-.22f, .22f}) line({root + 4.6f, y, low + .36f}, {root + bays * pitch, y * .3f, low + .30f}, .09f, .008f);
        Vec3 block{x, 0, drop};
        for (float e : sides) line({x + e * .40f, 0, z - .10f}, block + Vec3{e * .26f, 0, .16f}, 0, .015f);

        auto h = s.to(at(block) * Mat4::rotation_z(.2f));
        Poly cheek = fillet({{-.42f, .22f}, {.42f, .22f}, {.46f, .04f}, {.22f, -.34f}, {-.22f, -.34f}, {-.46f, .04f}}, .07f, 5);
        for (float y : sides) {
            h.plate(cheek, y * .10f, y * .15f, yellow, .008f);
            auto f = h.to(at({0, y * .1505f, 0}) * (y > 0 ? Mat4::rotation_z(kPi) : Mat4{}));
            for (int i = -2; i <= 2; ++i) f.plate({{i * .13f - .10f, -.10f}, {i * .13f - .04f, -.10f}, {i * .13f + .08f, .14f}, {i * .13f + .02f, .14f}}, -.0025f, 0, black, 0);
        }
        for (float e : sides) h.lathe({e * .16f, -.05f, .06f}, Y, {{0, 0}, {.15f, 0}, {.165f, .012f}, {.14f, .05f}, {.165f, .088f}, {.15f, .1f}, {0, .1f}}, gray, 28);
        h.lathe({0, 0, -.60f}, Z, {{0, 0}, {.05f, 0}, {.055f, .16f}, {.09f, .18f}, {.09f, .28f}, {0, .28f}}, steel, 24);
        std::vector<SweepKnot> path;
        path.push_back({{0, 0, -.56f}, {.9f, .9f}});
        for (int i = 0; i <= 9; ++i) {
            float a = lerpf(1.35f, -3.55f, i / 9.f);
            path.push_back({Vec3{.17f * std::cos(a) + .02f, 0, -.88f + .17f * std::sin(a)}, Vec2(lerpf(.95f, .42f, std::pow(i / 9.f, 3.f)) * (1 + .25f * std::sin(kPi * i / 9.f)))});
        }
        Poly oval;
        for (int i = 0; i < 16; ++i) oval.push_back(polar(kTwoPi * i / 16, .052f) * Vec2{.8f, 1.15f});
        SweepOptions o;
        o.up = Y;
        o.cap_ends = true;
        o.material = steel;
        o.part = trolley;
        h.add(geom_ops::sweep_profile(oval, path, o));
        h.bar({.06f, 0, -.68f}, {-.13f, 0, -.81f}, .05f, .012f, red, Y);
    }

    void ground() {
        auto s = group("Site services", footing);
        // Distribution board, earth rod and the supply cable up the mast.
        s.box({2.55f, -2.35f, .74f}, {.62f, .34f, .96f}, gray, .02f);
        s.box({2.55f, -2.35f, 1.24f}, {.70f, .42f, .04f}, gray, .01f);
        for (float x : sides) s.box({2.55f + x * .24f, -2.35f, .10f}, {.05f, .30f, .40f}, steel, .006f);
        s.box({2.55f, -2.523f, .80f}, {.18f, .006f, .16f}, yellow, .002f);
        rope(cables, {{2.55f, -2.2f, .42f}, {2.3f, -2.0f, .10f}, {1.62f, -1.62f, .06f}, {1.10f, -1.10f, .30f}, {.70f, -.70f, 1.3f}, {.68f, -.70f, 3.0f}}, .021f);
        std::vector<Vec3> riser;
        for (float z = 3; z <= top; z += 1.5f) riser.push_back({.68f, -.70f, z});
        rope(cables, riser, .021f);

        auto& t = out.terrain_hint;
        t.ground_material = t.accent_material = mat_id(B::SierraSoil);
        t.accent_radius = 8;
        t.patch_radius = 46;
        t.slope_deg = .4f;
        t.relief_amplitude = .24f;
        t.grass_density = .10f;
        t.preferred_camera_dist = 62;
        t.preferred_target_z = 18;
        CutoutVolume level;
        level.half_extents = {5.6f, 5.6f, .1f};
        level.target_z = -.004f;
        level.blend_width = 6;
        out.cutouts.push_back(level);
        Vec3 q = Rng(seed.child("hardstand")).unit_sphere() * 30;
        earth("Crushed stone hardstand", {-7.2f, -7.2f}, {7.2f, 7.2f}, .085f, mat_id(B::GravelRoad), pad,
              [&](Vec3 p) {
                  float trench = std::exp(-std::pow((std::min(std::abs(p.x), std::abs(p.y)) - .70f) / .22f, 2.f)) * smoothstep(3.9f, 3.3f, std::max(std::abs(p.x), std::abs(p.y)));
                  return .008f + .034f * (.5f + fbm(p * .7f + q, 4)) + .012f * gradient_noise(p * 7) + .035f * trench;
              },
              [&](Vec3 p) {
                  float n = fbm(p * .5f + q, 5), mud = smoothstep(.08f, .42f, fbm(p * .6f - q, 4));
                  Vec3 c = lerp(Vec3{.19f, .168f, .138f} * (1 + .38f * n), Vec3{.115f, .083f, .053f}, .8f * mud);
                  return Vec4{c * (1 - .35f * wet), lerpf(.215f, .16f, mud)};
              }, 2.6f, .045f);
    }

    void build() {
        base();
        ballast();
        uint32_t id = mast_section();
        // Consecutive sections alternate handing so the bracing zigzags.
        for (int i = 0; i < sections; ++i) put(id, at({0, 0, foot + i * bay_height}) * (i % 2 ? Mat4::scale({-1, 1, 1}) : Mat4{}));
        slewing();
        towerhead();
        operator_cab();
        working_jib();
        counter_jib();
        hoist();
        ground();
        unit.curves.push_back(std::move(ropes));
        unit.curves.push_back(std::move(cables));
        complete(112000, .8f);
    }
};

bool generate(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out = {};
    out.asset_name = "tower_crane_construction";
    out.category = "structure.construction";
    TowerCrane(out, seed, params, env).build();
    return true;
}
} // namespace
SIERRA_DEFINE_ASSET("tower_crane_construction", "structure.construction",
                    "Hammerhead tower crane with ballasted cruciform base, lattice mast, trussed jib and trolley hoist", generate)
