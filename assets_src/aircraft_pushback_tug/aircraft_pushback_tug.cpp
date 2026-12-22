#include "sierra/geom_ops.hpp"
#include "sierra/plugin.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <map>
#include <string>
#include <unordered_map>
#include <vector>

namespace {
using namespace sierra;
using B = BuiltinMaterial;
using Mat = MaterialId;
constexpr Vec3 X{1, 0, 0}, Y{0, 1, 0}, Z{0, 0, 1};
constexpr float sides[]{-1, 1};

float sq(float x) {
    return x * x;
}
float bell(float x) {
    return std::exp(-x * x);
}
Mat4 at(Vec3 p) {
    return Mat4::translation(p);
}
// Drawing plane of a side elevation: sheet (x, y) maps to world (x, z) and the
// extrusion runs from `y` towards -Y.
Mat4 elevation(float y) {
    return Mat4::from_basis(X, Z, -Y, Y * y);
}
// Drawing plane of a cross-section: sheet (x, y) maps to world (y, z), extruded along +X.
Mat4 cross_section(float x) {
    return Mat4::from_basis(Y, Z, X, X * x);
}
// Vertical sheet facing `n`: local x reads left to right for a viewer in front of it, y is up.
Mat4 facing(Vec3 n, Vec3 p) {
    return Mat4::from_basis(normalize(cross(Z, n)), normalize(cross(n, cross(Z, n))), normalize(n), p);
}
using Outline = std::vector<Vec2>;

// Corner list (x, y, radius) to a filleted polygon.
Outline rounded(const std::vector<Vec3>& corners, int steps = 5) {
    Outline out;
    size_t n = corners.size();
    for (size_t i = 0; i < n; i++) {
        Vec3 c = corners[i], a = corners[(i + n - 1) % n], b = corners[(i + 1) % n];
        Vec2 p{c.x, c.y}, u = Vec2{a.x, a.y} - p, v = Vec2{b.x, b.y} - p;
        float lu = length(u), lv = length(v);
        u = u / lu;
        v = v / lv;
        float half = .5f * std::acos(clampf(dot(u, v), -1, 1));
        float cut = std::min(c.z / std::max(.05f, std::tan(half)), .48f * std::min(lu, lv));
        if (c.z <= 0 || half > 1.55f) {
            out.push_back(p);
            continue;
        }
        float r = cut * std::tan(half);
        Vec2 mid = (u + v) / length(u + v), center = p + mid * (r / std::sin(half));
        Vec2 from = p + u * cut - center, to = p + v * cut - center;
        float sweep = kPi - 2 * half;
        for (int k = 0; k <= steps; k++) {
            float t = float(k) / steps;
            Vec2 d = from * (std::sin((1 - t) * sweep) / std::sin(sweep)) + to * (std::sin(t * sweep) / std::sin(sweep));
            out.push_back(center + d);
        }
    }
    return out;
}
Outline panel(float x0, float y0, float x1, float y1, float r) {
    return rounded({{x0, y0, r}, {x1, y0, r}, {x1, y1, r}, {x0, y1, r}});
}
Outline disc(Vec2 c, float rx, float ry, int n = 24) {
    Outline out;
    for (int i = 0; i < n; i++) out.push_back(c + Vec2{rx * std::cos(kTwoPi * i / n), ry * std::sin(kTwoPi * i / n)});
    return out;
}
// Points of a circular arc in degrees, for wheel openings inside an outline.
void arch_points(std::vector<Vec3>& path, Vec2 c, float r, float from, float to, int n = 18) {
    for (int i = 0; i <= n; i++) {
        float a = deg_to_rad(lerpf(from, to, float(i) / n));
        path.push_back({c.x + r * std::cos(a), c.y + r * std::sin(a), 0});
    }
}
float signed_area(const Outline& p) {
    float a = 0;
    for (size_t i = 0; i < p.size(); i++) {
        Vec2 q = p[(i + 1) % p.size()];
        a += p[i].x * q.y - q.x * p[i].y;
    }
    return .5f * a;
}
float turn(Vec2 a, Vec2 b, Vec2 c) {
    return (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x);
}
// Ear clipping. Openings are first spliced into the outer loop through their nearest visible corner.
std::vector<uint32_t> triangulate(const std::vector<Outline>& loops) {
    Outline p;
    std::vector<uint32_t> ring;
    std::vector<std::vector<uint32_t>> holes;
    for (auto& loop : loops) {
        std::vector<uint32_t> ids;
        for (Vec2 q : loop) {
            ids.push_back(p.size());
            p.push_back(q);
        }
        if (&loop == &loops.front())
            ring = ids;
        else
            holes.push_back(ids);
    }
    auto right = [&](const std::vector<uint32_t>& h) {
        return *std::max_element(h.begin(), h.end(), [&](uint32_t a, uint32_t b) { return p[a].x < p[b].x; });
    };
    std::sort(holes.begin(), holes.end(), [&](auto& a, auto& b) { return p[right(a)].x > p[right(b)].x; });
    for (size_t h = 0; h < holes.size(); h++) {
        uint32_t m = right(holes[h]);
        auto blocked = [&](uint32_t v) {
            auto crosses = [&](const std::vector<uint32_t>& loop) {
                for (size_t i = 0; i < loop.size(); i++) {
                    Vec2 a = p[loop[i]], b = p[loop[(i + 1) % loop.size()]];
                    if (turn(p[m], p[v], a) * turn(p[m], p[v], b) < 0 && turn(a, b, p[m]) * turn(a, b, p[v]) < 0)
                        return true;
                }
                return false;
            };
            if (crosses(ring)) return true;
            for (size_t k = h; k < holes.size(); k++)
                if (crosses(holes[k])) return true;
            return false;
        };
        size_t best = ring.size();
        float reach = 1e9f;
        for (size_t i = 0; i < ring.size(); i++) {
            Vec2 v = p[ring[i]], prev = p[ring[(i + ring.size() - 1) % ring.size()]],
                 next = p[ring[(i + 1) % ring.size()]];
            bool convex = turn(prev, v, next) >= 0;
            bool l = turn(prev, v, p[m]) >= 0, r = turn(v, next, p[m]) >= 0;
            float d = length(v - p[m]);
            if (!(convex ? l && r : l || r) || d >= reach || blocked(ring[i])) continue;
            reach = d;
            best = i;
        }
        if (best == ring.size()) continue;
        auto& hole = holes[h];
        std::rotate(hole.begin(), std::find(hole.begin(), hole.end(), m), hole.end());
        std::vector<uint32_t> splice(hole);
        splice.push_back(m);
        splice.push_back(ring[best]);
        ring.insert(ring.begin() + best + 1, splice.begin(), splice.end());
    }
    std::vector<uint32_t> tris;
    while (ring.size() > 2) {
        size_t n = ring.size(), pick = n;
        float quality = -1;
        for (size_t i = 0; i < n; i++) {
            Vec2 a = p[ring[(i + n - 1) % n]], b = p[ring[i]], c = p[ring[(i + 1) % n]];
            float area = turn(a, b, c);
            if (area <= 0) continue;
            bool ear = true;
            for (size_t k = 0; k < n && ear; k++) {
                Vec2 q = p[ring[k]];
                if (length(q - a) < 1e-6f || length(q - b) < 1e-6f || length(q - c) < 1e-6f) continue;
                ear = !(turn(a, b, q) >= 0 && turn(b, c, q) >= 0 && turn(c, a, q) >= 0);
            }
            float shape = area / (dot(b - a, b - a) + dot(c - b, c - b) + dot(a - c, a - c));
            if (ear && shape > quality) {
                quality = shape;
                pick = i;
            }
        }
        if (pick == n) {
            pick = 0; // Only collinear slivers remain.
        } else {
            tris.insert(tris.end(), {ring[(pick + n - 1) % n], ring[pick], ring[(pick + 1) % n]});
        }
        ring.erase(ring.begin() + pick);
    }
    return tris;
}
// Fabrication helper: every call appends one manufactured piece in the current frame.
struct Shop {
    Mesh& mesh;
    PartId part;
    Mat4 frame{};
    Shop in(Mat4 xf) const { return {mesh, part, frame * xf}; }
    Shop as(PartId id) const { return {mesh, id, frame}; }

    void box(Vec3 p, Vec3 size, Mat mat, float bevel = .004f) const {
        geom_ops::append_mesh(mesh, geom_ops::make_beveled_box(size * .5f, bevel, mat, part), frame * at(p));
    }
    void rod(Vec3 p, Vec3 q, float r, Mat mat, int n = 14, float tip = -1) const {
        auto b = Basis::from_normal(q - p);
        geom_ops::append_mesh(mesh, geom_ops::make_cylinder(r, tip < 0 ? r : tip, length(q - p), n, 1, mat, part),
                              frame * Mat4::from_basis(b.tangent, b.bitangent, b.normal, p));
    }
    // Rectangular bar between two points; `face` orients the wide side.
    void strut(Vec3 p, Vec3 q, Vec3 face, float width, float thick, Mat mat, float bevel = .003f) const {
        Vec3 d = normalize(q - p), w = normalize(cross(face, d));
        geom_ops::append_mesh(
            mesh, geom_ops::make_beveled_box({width * .5f, thick * .5f, length(q - p) * .5f}, bevel, mat, part),
            frame * Mat4::from_basis(w, cross(d, w), d, (p + q) * .5f));
    }
    template <class F> void patch(int cols, int rows, Mat mat, F point, bool flip = false) const {
        Mesh m;
        m.default_part = part;
        m.default_material = mat;
        for (int j = 0; j <= rows; j++)
            for (int i = 0; i <= cols; i++) {
                uint32_t a = m.positions.size(), b = a + 1, d = a + cols + 1, c = d + 1;
                m.positions.push_back(point(float(i) / cols, float(j) / rows));
                m.uvs.push_back({float(i) / cols, float(j) / rows});
                if (i == cols || j == rows) continue;
                if (flip) std::swap(b, d);
                m.indices.insert(m.indices.end(), {a, b, c, a, c, d});
            }
        geom_ops::append_mesh(mesh, m, frame);
    }
    // Profile of (radius, height) turned about local Z, listed bottom to top for outward normals.
    // Each profile span is its own band so machined edges stay crisp.
    void lathe(std::initializer_list<Vec2> profile, Mat mat, int n = 32, bool smooth = false) const {
        Outline p(profile);
        Mesh m;
        m.default_part = part;
        m.default_material = mat;
        auto spin = [&](Vec2 q, int i) {
            float a = kTwoPi * (i % n) / n;
            return Vec3{q.x * std::cos(a), q.x * std::sin(a), q.y};
        };
        for (size_t j = 0; j + 1 < p.size(); j++) {
            auto normal = [&](size_t k) {
                Vec2 d = p[k + 1] - p[k];
                return Vec2{d.y, -d.x} / std::max(1e-9f, length(d));
            };
            Vec2 lo = normal(j), hi = lo;
            if (smooth && j) lo = lo + normal(j - 1);
            if (smooth && j + 2 < p.size()) hi = hi + normal(j + 1);
            uint32_t base = m.positions.size();
            for (int i = 0; i <= n; i++) {
                for (int k : {0, 1}) {
                    m.positions.push_back(spin(p[j + k], i));
                    m.normals.push_back(normalize(spin(k ? hi : lo, i)));
                    m.uvs.push_back({float(i) / n, float(j + k)});
                }
                if (i == n) continue;
                uint32_t a = base + 2 * i, b = a + 2;
                m.indices.insert(m.indices.end(), {a, b, b + 1, a, b + 1, a + 1});
            }
        }
        geom_ops::append_mesh(mesh, m, frame);
    }
    // Bent pipe through `path`; interior corners are cold-bent to radius `bend`.
    void tube(const std::vector<Vec3>& path, float bend, float r, Mat mat, int n = 12) const {
        std::vector<Vec3> c{path.front()};
        for (size_t i = 1; i + 1 < path.size(); i++) {
            Vec3 a = path[i - 1] - path[i], b = path[i + 1] - path[i];
            float cut = std::min({bend, .49f * length(a), .49f * length(b)});
            if (cut < 1e-4f || dot(normalize(a), normalize(b)) < -.9995f) {
                c.push_back(path[i]);
                continue;
            }
            Vec3 p = path[i] + normalize(a) * cut, q = path[i] + normalize(b) * cut;
            for (int k = 0; k <= 6; k++) {
                float t = k / 6.f;
                c.push_back(lerp(lerp(p, path[i], t), lerp(path[i], q, t), t));
            }
        }
        c.push_back(path.back());
        // Rotation-minimising frame; the doubled end rings close the pipe.
        std::vector<Vec3> u(c.size()), v(c.size());
        for (size_t i = 0; i < c.size(); i++) {
            Vec3 d = normalize(c[std::min(i + 1, c.size() - 1)] - c[i ? i - 1 : 0]);
            Vec3 x = i ? u[i - 1] - d * dot(u[i - 1], d) : Basis::from_normal(d).tangent;
            u[i] = normalize(x);
            v[i] = cross(d, u[i]);
        }
        int rings = int(c.size()) + 2;
        patch(n, rings - 1, mat, [&](float s, float t) {
            int k = int(std::lround(t * (rings - 1))), i = std::clamp(k - 1, 0, int(c.size()) - 1);
            float q = k == 0 || k == rings - 1 ? 0 : r, a = kTwoPi * (s == 1 ? 0 : s);
            return c[i] + (u[i] * std::cos(a) + v[i] * std::sin(a)) * q;
        });
    }
    // Paint film or decal: a convex polygon on the local XY plane.
    void flat(const Outline& p, float z, Mat mat) const {
        Mesh m;
        m.default_part = part;
        m.default_material = mat;
        for (uint32_t i = 0; i < p.size(); i++) {
            m.positions.push_back({p[i].x, p[i].y, z});
            if (i > 1) m.indices.insert(m.indices.end(), {0, i - 1, i});
        }
        if (p.size() > 2) geom_ops::append_mesh(mesh, m, frame);
    }
    // Diagonal safety striping clipped to a w x h rectangle centred on the local XY plane.
    void hazard(float w, float h, float pitch, Mat base, Mat stripe) const {
        flat({{-w / 2, -h / 2}, {w / 2, -h / 2}, {w / 2, h / 2}, {-w / 2, h / 2}}, .0006f, base);
        for (float s = -w / 2 - h; s < w / 2; s += pitch) {
            Outline poly{{s, -h / 2}, {s + pitch / 2, -h / 2}, {s + pitch / 2 + h, h / 2}, {s + h, h / 2}};
            for (float side : sides) {
                Outline cut;
                for (size_t i = 0; i < poly.size(); i++) {
                    Vec2 a = poly[i], b = poly[(i + 1) % poly.size()];
                    float da = w / 2 - side * a.x, db = w / 2 - side * b.x;
                    if (da >= 0) cut.push_back(a);
                    if ((da < 0) != (db < 0)) cut.push_back(a + (b - a) * (da / (da - db)));
                }
                poly.swap(cut);
            }
            flat(poly, .0012f, stripe);
        }
    }
    // Sheet-metal blank: loops[0] is the outline, further loops are cut-outs.
    // It occupies z in [0, thick] with both arrises eased by `bevel`.
    void plate(std::vector<Outline> loops, float thick, Mat mat, float bevel = .003f) const {
        Mesh m;
        m.default_part = part;
        m.default_material = mat;
        std::vector<Outline> faces;
        bevel = std::min(bevel, .45f * thick);
        for (size_t l = 0; l < loops.size(); l++) {
            auto& p = loops[l];
            if ((signed_area(p) < 0) == (l == 0)) std::reverse(p.begin(), p.end());
            size_t n = p.size();
            Outline out(n), inset(n);
            for (size_t i = 0; i < n; i++) {
                Vec2 d = p[(i + 1) % n] - p[i];
                out[i] = Vec2{d.y, -d.x} / std::max(1e-9f, length(d));
            }
            for (size_t i = 0; i < n; i++) {
                Vec2 a = out[(i + n - 1) % n], b = out[i], miter = a + b;
                inset[i] = p[i] - miter * (bevel / std::max(.35f, .5f * dot(miter, miter)));
            }
            for (size_t i = 0; i < n; i++) {
                size_t j = (i + 1) % n;
                auto blend = [&](size_t k) {
                    Vec2 a = out[(k + n - 1) % n], b = out[k];
                    return dot(a, b) > .75f ? (a + b) / length(a + b) : out[i];
                };
                Vec2 na = blend(i), nb = blend(j);
                uint32_t base = m.positions.size();
                float z[]{0, bevel, thick - bevel, thick};
                for (int k = 0; k < 4; k++) {
                    bool rim = k == 0 || k == 3;
                    Vec3 cap = Z * (k ? 1.f : -1.f);
                    for (size_t e : {i, j}) {
                        Vec2 q = rim ? inset[e] : p[e], w = e == i ? na : nb;
                        m.positions.push_back({q.x, q.y, z[k]});
                        m.normals.push_back(rim ? cap : Vec3{w.x, w.y, 0});
                        m.uvs.push_back(q);
                    }
                }
                for (uint32_t k = 0; k < 3; k++) {
                    uint32_t a = base + 2 * k;
                    m.indices.insert(m.indices.end(), {a, a + 1, a + 3, a, a + 3, a + 2});
                }
            }
            faces.push_back(std::move(inset));
        }
        auto tris = triangulate(faces);
        for (bool top : {false, true}) {
            uint32_t base = m.positions.size();
            for (auto& f : faces)
                for (Vec2 q : f) {
                    m.positions.push_back({q.x, q.y, top ? thick : 0});
                    m.normals.push_back(Z * (top ? 1.f : -1.f));
                    m.uvs.push_back(q);
                }
            for (size_t i = 0; i < tris.size(); i += 3)
                m.indices.insert(m.indices.end(),
                                 {base + tris[i], base + tris[i + 1 + !top], base + tris[i + 2 - !top]});
        }
        geom_ops::append_mesh(mesh, m, frame);
    }
    // Closed hoop about local Z.
    void ring(Vec3 c, float R, float r, Mat mat, int n = 40, int m = 10) const {
        patch(n, m, mat, [&](float u, float v) {
            float a = kTwoPi * (u == 1 ? 0 : u), b = kTwoPi * (v == 1 ? 0 : v), q = R + r * std::cos(b);
            return c + Vec3{q * std::cos(a), q * std::sin(a), r * std::sin(b)};
        });
    }
    // Rotating warning light: cast base, reflector and ribbed dome.
    void beacon(Vec3 p, float r, Mat base, Mat chrome, Mat dome) const {
        auto f = in(at(p));
        f.lathe({{r * 1.18f, -.02f}, {r * 1.18f, .012f}, {r * 1.02f, .03f}, {0, .03f}}, base, 28);
        f.lathe({{r * .97f, .03f}, {r * 1.0f, .05f}, {r * .97f, 1.35f * r}, {r * .84f, 1.75f * r}, {r * .5f, 1.98f * r}, {0, 2.04f * r}}, dome, 32, true);
        for (int i = 0; i < 4; i++) f.lathe({{r * 1.0f, .055f + .25f * i * r}, {r * 1.03f, .062f + .25f * i * r}, {r * 1.0f, .069f + .25f * i * r}}, dome, 32);
        f.lathe({{r * .3f, 2.02f * r}, {r * .28f, 2.12f * r}, {0, 2.14f * r}}, chrome, 16);
    }
    // Stencil lettering laid onto any surface: map(x, y) takes metres along the
    // baseline (centred) and above it. Glyphs are strokes on a 4 x 6 grid.
    template <class F> void letters(const char* text, float height, Mat mat, F map) const {
        auto glyph = [](char c) -> const char* {
            switch (c) {
            case 'A': return "00 05 16 36 45 40|03 43";
            case 'B': return "00 06 36 45 44 33 03|33 42 41 30 00";
            case 'C': return "45 36 16 05 01 10 30 41";
            case 'D': return "00 06 26 44 42 20 00";
            case 'E': return "40 00 06 46|03 33";
            case 'F': return "00 06 46|03 33";
            case 'G': return "45 36 16 05 01 10 30 41 43 23";
            case 'H': return "00 06|40 46|03 43";
            case 'I': return "20 26";
            case 'J': return "01 10 30 41 46";
            case 'K': return "00 06|46 03 40";
            case 'L': return "06 00 40";
            case 'M': return "00 06 23 46 40";
            case 'N': return "00 06 40 46";
            case 'O': case '0': return "01 05 16 36 45 41 30 10 01";
            case 'P': return "00 06 36 45 44 33 03";
            case 'R': return "00 06 36 45 44 33 03|23 40";
            case 'S': return "45 36 16 05 04 13 33 42 41 30 10 01";
            case 'T': return "06 46|20 26";
            case 'U': return "06 01 10 30 41 46";
            case 'W': return "06 10 23 30 46";
            case 'X': return "00 46|06 40";
            case 'Y': return "06 23 46|23 20";
            case '1': return "15 26 20|10 30";
            case '2': return "05 16 36 45 44 00 40";
            case '3': return "05 16 36 45 44 33 42 41 30 10 01|33 13";
            case '4': return "30 36 02 42";
            case '5': return "46 06 03 33 42 41 30 10 01";
            case '6': return "45 36 16 05 01 10 30 41 42 33 03";
            case '7': return "06 46 10";
            case '8': return "13 04 05 16 36 45 44 33 13 02 01 10 30 41 42 33";
            case '-': return "13 33";
            default: return "";
            }
        };
        float unit = height / 6, advance = 5.7f * unit;
        float pen = -.5f * (advance * std::char_traits<char>::length(text) - 1.7f * unit);
        for (const char* c = text; *c; c++, pen += advance) {
            const char* s = glyph(*c);
            Vec2 last;
            int run = 0;
            for (; *s; s += s[2] ? 3 : 2) {
                Vec2 p{pen + (s[0] - '0') * unit, (s[1] - '0') * unit};
                if (run) {
                    Vec2 d = (p - last) / length(p - last), n{-d.y, d.x};
                    bool ends = !s[2] || s[2] == '|';
                    Vec2 a = last - d * (run == 1 ? .4f * unit : 0), b = p + d * (ends ? .4f * unit : 0);
                    patch(4, 1, mat, [&](float u, float v) {
                        Vec2 q = a + (b - a) * u + n * ((v - .5f) * .95f * unit);
                        return map(q.x, q.y);
                    });
                    // Round the outside of each mitre.
                    if (run > 1)
                        patch(10, 1, mat, [&](float u, float v) {
                            Vec2 q = last + Vec2{std::sin(kTwoPi * u), std::cos(kTwoPi * u)} * (.475f * unit * v);
                            return map(q.x, q.y);
                        });
                }
                last = p;
                run = s[2] == '|' ? 0 : run + 1;
            }
        }
    }
    // Pressed panel with one rubber-gasketed window. `skin(u, v)` spans the whole panel on the
    // unit square; the aperture is (u0, v0)-(u1, v1) with corner radii (ru, rv).
    template <class F>
    void glazed(F skin, Vec2 lo, Vec2 hi, Vec2 r, Vec3 inward, Mat paint, Mat rubber, Mat pane, PartId glass,
                bool flip = false) const {
        // Perimeter walk; straight runs share their fraction with the outer edge and
        // each corner arc fans into the panel corner.
        std::vector<std::pair<Vec2, Vec2>> rim;
        Vec2 corner[]{{lo.x, lo.y}, {hi.x, lo.y}, {hi.x, hi.y}, {lo.x, hi.y}};
        Vec2 outer[]{{0, 0}, {1, 0}, {1, 1}, {0, 1}};
        for (int i = 0; i < 4; i++) {
            int j = (i + 1) % 4;
            Vec2 in{outer[i].x ? -r.x : r.x, outer[i].y ? -r.y : r.y}, c = corner[i] + in;
            for (int k = 0; k <= 6; k++) {
                float a = kPi + (i + k / 6.f) * kHalfPi;
                rim.push_back({c + Vec2{r.x * std::cos(a), r.y * std::sin(a)}, outer[i]});
            }
            Vec2 along = i % 2 ? Vec2{0, 1} : Vec2{1, 0};
            Vec2 a = corner[i] + in * along, b = corner[j] + Vec2{outer[j].x ? -r.x : r.x, outer[j].y ? -r.y : r.y} * along;
            for (int k = 1; k < 14; k++) {
                float t = k / 14.f;
                rim.push_back({a + (b - a) * t, outer[i] + (outer[j] - outer[i]) * t});
            }
        }
        int n = int(rim.size());
        auto walk = [&](float u) { return rim[int(std::lround(u * n)) % n]; };
        patch(n, 5, paint, [&](float u, float v) {
            auto [a, b] = walk(u);
            Vec2 q = b + (a - b) * v;
            return skin(q.x, q.y);
        }, flip);
        patch(n, 1, rubber, [&](float u, float v) {
            Vec2 q = walk(u).first;
            return skin(q.x, q.y) + inward * (.028f * v);
        }, flip);
        patch(n, 3, rubber, [&](float u, float v) {
            Vec2 q = walk(u).first, mid = (lo + hi) * .5f;
            q = q + (mid - q) * (.045f * (v - .3f));
            return skin(q.x, q.y) - inward * (.007f * std::sin(kPi * v) - .001f);
        }, flip);
        as(glass).patch(24, 14, pane, [&](float u, float v) {
            return skin(lerpf(lo.x, hi.x, u), lerpf(lo.y, hi.y, v)) + inward * .014f;
        }, flip);
    }
};

struct WheelSpec {
    float radius, width, rim, sink; // Unloaded radius, section width, bead seat, static deflection.
    float dish;                     // Disc offset from the outer rim flange.
    int nuts, lugs;
};
struct WheelMats {
    Mat rubber, tread, disc, steel, dark;
};

// Wheel about the Y axis, outboard face towards +Y, contact patch flattened at -(radius - sink).
uint32_t wheel(AssetGeometry& out, const char* name, const WheelSpec& w, const WheelMats& m, PartId tire, PartId rimPart) {
    Prototype proto;
    proto.name = name;
    Shop a{proto.meshes.emplace_back(), tire, Mat4::rotation_x(-kHalfPi)};
    float h = .5f * w.width, R = w.radius;
    float shoulder = R - .035f * R, bead = w.rim + .012f;
    a.lathe({{w.rim - .008f, -.80f * h}, {bead, -.90f * h}, {lerpf(bead, R, .28f), -.99f * h},
             {lerpf(bead, R, .55f), -1.03f * h}, {lerpf(bead, R, .8f), -.985f * h}, {shoulder, -.90f * h},
             {R - .016f, -.80f * h}},
            m.rubber, 72, true);
    a.lathe({{R - .016f, .80f * h}, {shoulder, .90f * h}, {lerpf(bead, R, .8f), .985f * h},
             {lerpf(bead, R, .55f), 1.03f * h}, {lerpf(bead, R, .28f), .99f * h}, {bead, .90f * h},
             {w.rim - .008f, .80f * h}},
            m.rubber, 72, true);
    a.lathe({{R - .018f, -.82f * h}, {R - .018f, .82f * h}}, m.rubber, 72);
    // Moulded sidewall rings and size lettering bars.
    for (float t : {.24f, .30f, .86f}) {
        float r = lerpf(bead, R, t), y = (t < .5f ? .985f : .972f) * h;
        a.lathe({{r + .004f, y - .004f}, {r + .002f, y + .0035f}, {r - .002f, y + .0035f}, {r - .004f, y - .004f}}, m.rubber, 72);
    }
    for (int i = 0; i < 40; i++) {
        if (i % 20 > 12) continue;
        float t = kTwoPi * i / 40;
        auto f = a.in(Mat4::rotation_z(t) * at({lerpf(bead, R, .55f), 0, 1.03f * h}));
        f.box({}, {.024f, .5f * kTwoPi * .55f * R / 40, .004f}, m.rubber, .001f);
    }
    // Four ribs; the outer pair is cut into lugs with staggered edges.
    for (int rib = 0; rib < 4; rib++)
        for (int i = 0; i < w.lugs; i++) {
            float y0 = (-.80f + .41f * rib) * h, y1 = y0 + .37f * h;
            bool edge = rib == 0 || rib == 3;
            float pitch = kTwoPi / w.lugs, gap = edge ? .20f : .07f;
            a.as(tire).patch(5, 3, m.tread, [&](float u, float v) {
                float lift = (u == 0 || u == 1 || v == 0 || v == 1) ? 0 : 1;
                float s = u <= .2f ? u * .12f : u >= .8f ? 1 - (1 - u) * .12f : (u - .2f) / .6f * .95f + .025f;
                float q = v <= .34f ? v * .1f : v >= .66f ? 1 - (1 - v) * .1f : v;
                float t = pitch * (i + .5f * rib + s * (1 - gap) + (rib < 2 ? -.18f : .18f) * q);
                float r = lerpf(R - .019f, R, lift);
                return Vec3{r * std::cos(t), r * std::sin(t), lerpf(y0, y1, q)};
            });
        }
    // The footprint flattens and the sidewall bulges above it.
    float axle = R - w.sink;
    for (auto& p : proto.meshes[0].positions) {
        p.y *= 1 + .07f * std::exp(-sq((p.z + axle) / .09f));
        p.z = std::max(p.z, -axle);
    }
    auto b = a.as(rimPart);
    float lip = .92f * h, face = lip - w.dish, r = w.rim;
    b.lathe({{r + .012f, lip - .012f}, {r + .017f, lip}, {r + .006f, lip + .004f}, {r - .008f, lip - .008f},
             {r - .02f, lip - .035f}, {r - .024f, face}, {r - .024f, -.86f * h}, {r + .015f, -.92f * h}},
            m.disc, 64);
    std::vector<Outline> blank{disc({}, r - .02f, r - .02f, 64)};
    for (int i = 0; i < 8; i++) {
        float t = kTwoPi * i / 8;
        Outline hole;
        for (Vec2 q : disc({}, .115f * r, .16f * r, 16))
            hole.push_back({std::cos(t) * (.74f * r + q.x) - std::sin(t) * q.y, std::sin(t) * (.74f * r + q.x) + std::cos(t) * q.y});
        blank.push_back(hole);
    }
    b.in(at(Z * (face - .012f))).plate(blank, .014f, m.disc, .004f);
    b.lathe({{.56f * r, face + .001f}, {.50f * r, face + .022f}, {.44f * r, face + .026f}, {.30f * r, face + .026f}, {0, face + .026f}}, m.disc, 40, true);
    b.lathe({{.92f * r, -.3f * h}, {.92f * r, face - .05f}, {0, face - .05f}}, m.dark, 40);
    b.lathe({{.27f * r, face + .02f}, {.265f * r, face + .06f}, {.22f * r, face + .078f}, {0, face + .08f}}, m.steel, 32);
    for (int i = 0; i < w.nuts; i++) {
        float t = kTwoPi * (i + .5f) / w.nuts;
        Vec3 c{.38f * r * std::cos(t), .38f * r * std::sin(t), face + .024f};
        b.rod(c, c + Z * .008f, .018f, m.steel, 14);
        b.rod(c + Z * .008f, c + Z * .028f, .0145f, m.steel, 6);
        b.rod(c + Z * .028f, c + Z * .042f, .008f, m.steel, 10);
    }
    float v = deg_to_rad(28);
    Vec3 stem{(r - .035f) * std::cos(v), (r - .035f) * std::sin(v), face + .01f};
    b.rod(stem, stem + Vec3{.01f, .005f, .05f}, .004f, m.dark, 8);
    return out.add_prototype(std::move(proto));
}

// Split long triangles so baked occlusion, dust and streaking resolve across large sheets.
void refine(Mesh& m, float limit) {
    std::unordered_map<uint64_t, uint32_t> cache;
    auto middle = [&](uint32_t a, uint32_t b) {
        if (a > b) std::swap(a, b);
        auto [it, fresh] = cache.try_emplace(uint64_t(a) << 32 | b, uint32_t(m.positions.size()));
        if (fresh) {
            m.positions.push_back((m.positions[a] + m.positions[b]) * .5f);
            m.normals.push_back(normalize(m.normals[a] + m.normals[b]));
            m.tangents.push_back(normalize(m.tangents[a] + m.tangents[b]));
            m.uvs.push_back((m.uvs[a] + m.uvs[b]) * .5f);
            m.attrs.push_back(m.attrs[a]);
        }
        return it->second;
    };
    struct Tri {
        uint32_t v[3];
        Mat mat;
        PartId part;
    };
    std::vector<Tri> work, done;
    for (size_t i = 0; i < m.triangle_count(); i++)
        work.push_back({{m.indices[3 * i], m.indices[3 * i + 1], m.indices[3 * i + 2]}, m.face_materials[i], m.face_parts[i]});
    while (!work.empty()) {
        Tri t = work.back();
        work.pop_back();
        float len[3], longest = 0, shortest = 1e9f;
        int k = 0;
        for (int i = 0; i < 3; i++) {
            len[i] = length(m.positions[t.v[i]] - m.positions[t.v[(i + 1) % 3]]);
            shortest = std::min(shortest, len[i]);
            if (len[i] > longest) {
                longest = len[i];
                k = i;
            }
        }
        if (longest <= limit || shortest < .02f) {
            done.push_back(t);
            continue;
        }
        uint32_t a = t.v[k], b = t.v[(k + 1) % 3], c = t.v[(k + 2) % 3], d = middle(a, b);
        work.push_back({{a, d, c}, t.mat, t.part});
        work.push_back({{d, b, c}, t.mat, t.part});
    }
    m.indices.clear();
    m.face_materials.clear();
    m.face_parts.clear();
    for (auto& t : done) {
        m.indices.insert(m.indices.end(), t.v, t.v + 3);
        m.face_materials.push_back(t.mat);
        m.face_parts.push_back(t.part);
    }
}

// Lift sky-facing sheet into a settled layer that thins to nothing at every free edge.
Mesh snowfall(const std::vector<Mesh>& meshes, float depth, Mat mat, PartId part) {
    Mesh out;
    out.name = "Settled snow";
    out.default_material = mat;
    out.default_part = part;
    for (auto& m : meshes) {
        std::map<std::array<int, 3>, uint32_t> weld;
        std::map<std::pair<uint32_t, uint32_t>, int> edges;
        std::vector<uint32_t> tris;
        std::vector<Vec3> base;
        for (size_t i = 0; i < m.indices.size(); i += 3) {
            uint32_t id[3];
            bool open = true;
            for (int k = 0; k < 3; k++) {
                uint32_t v = m.indices[i + k];
                open &= m.normals[v].z > .72f && m.attrs[v].sky_exposure > .5f;
            }
            if (!open) continue;
            for (int k = 0; k < 3; k++) {
                Vec3 p = m.positions[m.indices[i + k]];
                std::array<int, 3> key{int(std::lround(p.x * 1000)), int(std::lround(p.y * 1000)), int(std::lround(p.z * 1000))};
                auto [it, fresh] = weld.try_emplace(key, uint32_t(base.size()));
                if (fresh) base.push_back(p);
                id[k] = it->second;
            }
            if (id[0] == id[1] || id[1] == id[2] || id[2] == id[0]) continue;
            tris.insert(tris.end(), id, id + 3);
            for (int k = 0; k < 3; k++) edges[std::minmax(id[k], id[(k + 1) % 3])]++;
        }
        std::vector<bool> rim(base.size());
        for (auto& [e, n] : edges)
            if (n == 1) rim[e.first] = rim[e.second] = true;
        // Relaxing the depth field between pinned rims rounds each drift over its panel.
        std::vector<float> height(base.size());
        for (size_t i = 0; i < base.size(); i++) height[i] = rim[i] ? 0 : depth * (1 + .3f * gradient_noise(base[i] * 2.3f));
        for (int pass = 0; pass < 5; pass++) {
            std::vector<Vec2> sum(base.size());
            for (auto& [e, n] : edges) {
                sum[e.first] = sum[e.first] + Vec2{height[e.second], 1};
                sum[e.second] = sum[e.second] + Vec2{height[e.first], 1};
            }
            for (size_t i = 0; i < base.size(); i++)
                if (!rim[i]) height[i] = lerpf(height[i], sum[i].x / sum[i].y, .6f);
        }
        uint32_t start = out.positions.size();
        for (size_t i = 0; i < base.size(); i++) out.positions.push_back(base[i] + Z * (.0015f + height[i]));
        for (uint32_t t : tris) out.indices.push_back(start + t);
    }
    return out;
}
// Pavement surface carrying its own measured albedo, so stains, joints and worn paint share one mesh.
struct Ground {
    Mesh& mesh;
    Mat mat;
    PartId part;
    template <class P, class C> void patch(int cols, int rows, P point, C color) const {
        uint32_t base = mesh.positions.size();
        for (int j = 0; j <= rows; j++)
            for (int i = 0; i <= cols; i++) {
                uint32_t a = base + j * (cols + 1) + i, d = a + cols + 1;
                Vec3 p = point(float(i) / cols, float(j) / rows);
                mesh.positions.push_back(p);
                mesh.normals.push_back(Z);
                mesh.uvs.push_back({p.x, p.y});
                mesh.vertex_albedo.push_back(color(p));
                if (i == cols || j == rows) continue;
                mesh.indices.insert(mesh.indices.end(), {a, a + 1, d + 1, a, d + 1, d});
                mesh.face_materials.insert(mesh.face_materials.end(), 2, mat);
                mesh.face_parts.insert(mesh.face_parts.end(), 2, part);
            }
    }
    // Strip of constant width along a polyline of ground points.
    template <class C> void strip(Vec3 a, Vec3 b, float width, float lift, float step, C color, float ragged = 0) const {
        Vec3 d = normalize(b - a), n = cross(Z, d);
        int count = std::max(1, int(length(b - a) / step)), across = std::max(2, int(width / step));
        patch(count, across, [&](float u, float v) {
            float w = width * (1 + ragged * gradient_noise((a + d * (u * 40 * length(b - a))) * .9f));
            return lerp(a, b, u) + n * (w * (v - .5f)) + Z * lift;
        }, color);
    }
};

Vec4 mix4(Vec4 a, Vec4 b, float t) {
    return a * (1 - t) + b * t;
}
// Shared state of the asset under construction: finishes, pavement and the closing weathering pass.
struct Yard {
    AssetGeometry& out;
    Seed seed;
    const EnvState& env;
    const AssetParams& params;
    float wear = saturate(env.weathering * (.55f + .7f * env.age)), burn = saturate(env.burn_severity);
    float wet = smoothstep(.35f, .95f, env.moisture), snow = saturate(env.snow_load);
    Vec3 drift = Rng(seed.child("noise")).unit_sphere() * 23;
    std::function<float(Vec3)> spill = [](Vec3) { return 0.f; };

    Shop piece(const char* name, PartId part) {
        auto& m = out.meshes.emplace_back();
        m.name = name;
        return {m, part};
    }
    Mat finish(const char* name, Vec3 rgb, float nir, float rough, float metal = 0, float coat = 0) {
        auto m = out.custom_materials.get(mat_id(B::DefaultNeutral));
        m.name = name;
        m.reflectance = Spectrum12::from_rgb_and_nir(rgb, nir);
        m.weathering_tint = lerp(rgb * .7f, {.13f, .115f, .09f}, metal > 0 ? .5f : .3f);
        m.roughness = rough;
        m.roughness_variation = .05f;
        m.moisture_darkening = .1f;
        m.metallic = metal;
        m.coat_weight = coat;
        m.coat_roughness = .12f;
        m.density_kg_m3 = metal > 0 ? 7850 : 1200;
        m.thermal_emissivity = metal > 0 ? .35f : .93f;
        return out.custom_materials.register_material(m);
    }
    // Sprayed polyurethane over steel: chalks and gathers road film with exposure.
    Mat enamel(const char* name, Vec3 rgb, float nir) {
        auto m = out.custom_materials.get(mat_id(B::StandingSeamSteel));
        rgb = lerp(rgb, Vec3(luminance(rgb)) * 1.05f, .10f * wear);
        m.name = name;
        m.mat_class = MaterialClass::OpaqueDielectric;
        m.reflectance = Spectrum12::from_rgb_and_nir(lerp(rgb, {.02f, .016f, .013f}, .9f * burn), nir * (1 - .8f * burn));
        m.weathering_tint = lerp(rgb * .6f, {.13f, .10f, .068f}, .62f);
        m.moisture_darkening = .06f;
        m.metallic = 0;
        m.anisotropy = 0;
        m.roughness = .34f + .16f * wear + .3f * burn;
        m.roughness_variation = .06f;
        m.coat_weight = (.62f - .34f * wear) * (1 - burn);
        m.coat_roughness = .12f + .14f * wear;
        m.bump_scale = 430;
        m.bump_strength = .012f;
        m.thermal_emissivity = .9f;
        return out.custom_materials.register_material(m);
    }
    Mat pane(const char* name, float clarity) {
        auto m = out.custom_materials.get(mat_id(B::ArchitecturalGlass));
        m.name = name;
        m.transmittance = Spectrum12::from_rgb_and_nir(Vec3{.86f, .95f, .93f} * clarity * (1 - .7f * burn), .6f * clarity);
        return out.custom_materials.register_material(m);
    }
    // Moulded optical plastic or glass seen against its reflector.
    Mat lens(const char* name, Vec3 rgb, float nir) { return finish(name, rgb, nir, .16f, 0, .8f); }

    // Broomed portland-cement pavement. Terrain patches resolve built-in materials only, so the
    // slabs take their dry colour and grain from the one that continues beyond the outer joints.
    static constexpr Mat field = mat_id(B::LimeMortar);
    Vec3 cement = lerp(MaterialLibrary::default_library().get(field).reflectance.to_linear_srgb() * (1 - .38f * wet), {.80f, .84f, .89f}, .85f * snow);
    float cementNir = lerpf(MaterialLibrary::default_library().get(field).reflectance.nir_850nm() * (1 - .5f * wet), .72f, .85f * snow);
    Mat apronMat = [&] {
        auto m = out.custom_materials.get(field);
        m.name = "broomed_apron_concrete";
        m.reflectance = Spectrum12::from_rgb_and_nir(cement, cementNir);
        m.weathering_tint = {.07f, .063f, .053f};
        m.roughness -= .3f * wet;
        m.coat_weight = .5f * wet;
        m.coat_roughness = .1f;
        return out.custom_materials.register_material(m);
    }();
    // Slabs between the given joint lines, with sealed joints on every line.
    // `stain(p, albedo)` applies whatever this stand has collected in service.
    template <class F> void apron(PartId part, const std::vector<float>& xs, const std::vector<float>& ys, float step, F stain) {
        auto& mesh = out.meshes.emplace_back();
        mesh.name = "Apron slabs";
        Ground g{mesh, apronMat, part};
        auto base = [&](Vec3 p) {
            float edge = 9;
            int cx = 0, cy = 0;
            for (float x : xs) {
                edge = std::min(edge, std::abs(p.x - x));
                cx += p.x > x;
            }
            for (float y : ys) {
                edge = std::min(edge, std::abs(p.y - y));
                cy += p.y > y;
            }
            bool inside = p.x > xs.front() && p.x < xs.back() && p.y > ys.front() && p.y < ys.back();
            float tone = inside ? value_noise({cx * 3.7f + .5f, cy * 5.3f + .5f, drift.x}) - .5f : 0;
            Vec3 q = p + drift;
            float gain = 1 + .15f * tone + .10f * fbm(q * .9f, 4) + .07f * gradient_noise(q * 7);
            gain *= 1 - .22f * wear * std::exp(-edge / .05f) * (.7f + gradient_noise(q * 5));
            Vec4 c = Vec4{cement, cementNir} * gain;
            c = stain(p, c);
            return mix4(c, {.80f, .84f, .89f, .72f}, .8f * snow * smoothstep(-.35f, .3f, fbm(q * 1.3f, 3) + .5f * snow));
        };
        Vec3 lo{xs.front(), ys.front(), 0}, hi{xs.back(), ys.back(), 0};
        g.patch(int((hi.x - lo.x) / step), int((hi.y - lo.y) / step),
                [&](float u, float v) { return Vec3{lerpf(lo.x, hi.x, u), lerpf(lo.y, hi.y, v), 0}; }, base);
        auto seal = [&](Vec3 p) {
            float t = gradient_noise((p + drift) * 11);
            return mix4(Vec4{.030f, .029f, .028f, .045f} * (1 + .5f * t), {.55f, .58f, .62f, .5f}, .5f * snow);
        };
        for (float x : xs) g.strip({x, lo.y, 0}, {x, hi.y, 0}, .017f, .0008f, .05f, seal, .35f);
        for (float y : ys) g.strip({lo.x, y, 0}, {hi.x, y, 0}, .017f, .0011f, .05f, seal, .35f);
        geom_ops::compute_tangents(mesh);

        auto& hint = out.terrain_hint;
        hint.ground_material = hint.accent_material = field;
        hint.scatter_grass = false;
        hint.slope_deg = hint.relief_amplitude = hint.accent_radius = 0;
        CutoutVolume pad;
        pad.center = (lo + hi) * .5f;
        pad.half_extents = {14, 14, .1f};
        pad.target_z = -.003f;
        out.cutouts.push_back(pad);
    }
    // Marking paint worn through to the slab by traffic.
    template <class F> void marking(PartId part, Vec3 a, Vec3 b, float width, Vec4 paint, F stain) {
        auto& mesh = out.meshes.emplace_back();
        mesh.name = "Apron marking";
        Ground{mesh, apronMat, part}.strip(a, b, width, .0016f, .022f, [&](Vec3 p) {
            Vec3 q = p + drift;
            float loss = smoothstep(.98f - .42f * wear, 1.12f - .28f * wear, .5f + .85f * fbm(q * 2.6f, 5) + .22f * gradient_noise(q * 34));
            Vec4 bare{cement * .93f, cementNir * .93f};
            return mix4(stain(p, mix4(paint * (1 + .1f * gradient_noise(q * 6)), bare, loss)), {.80f, .84f, .89f, .72f}, .75f * snow);
        });
        geom_ops::compute_tangents(mesh);
    }
    // Bake exposure, age every surface by where water and dirt reach it, then place the finished article.
    void complete(double mass, float facet = .13f) {
        auto paved = [](const Mesh& m) { return !m.vertex_albedo.empty(); };
        for (auto& m : out.meshes)
            if (!paved(m)) refine(m, snow > .02f ? .5f * facet : facet);
        AttrBakeOptions bake;
        bake.ao_samples = 20;
        bake.ao_radius = .55f;
        geom_ops::populate_surface_attrs(out, bake);
        auto age = [&](Mesh& m, float base) {
            for (size_t i = 0; i < m.positions.size(); i++) {
                Vec3 p = m.positions[i], q = p + drift;
                auto& a = m.attrs[i];
                float z = p.z + base;
                a.height_above_ground = z;
                if (paved(m)) {
                    a.curvature = a.drip_factor = 0;
                    a.height_above_ground = 1;
                    a.color_jitter = .8f * gradient_noise(q * 2.37f);
                    a.moisture = spill(p);
                    continue;
                }
                float splash = std::exp(-2.6f * std::max(0.f, z - .1f)) * (.75f + .9f * gradient_noise(q * 6) + .4f * gradient_noise(q * 23));
                float film = .20f + .34f * fbm(q * 1.7f, 3) + .5f * (1 - a.ao) * std::max(0.f, m.normals[i].z);
                a.curvature *= .6f;
                a.wear = wear * saturate(film + .95f * splash);
                a.drip_factor *= .5f * wear;
                a.color_jitter = clampf(a.color_jitter + .22f * wear * gradient_noise(q * 2.2f), -1, 1);
            }
        };
        for (auto& m : out.meshes) age(m, 0);
        for (auto& g : out.instances) {
            float base = 0;
            for (auto& xf : g.transforms) base += xf.m[11] / g.transforms.size();
            for (auto& m : out.prototypes[g.prototype_index].meshes) age(m, base);
        }
        InstanceState state;
        state.moisture = .8f * wet;
        state.scorch = burn;
        state.snow = std::min(1.f, 1.6f * snow);
        for (auto& g : out.instances)
            for (auto& s : g.states) s = {s.instance_id, s.part_override, s.material_override, s.tint_scale, s.nir_scale, s.weathering, state.moisture, burn, state.snow, 0};
        Prototype whole;
        whole.name = out.asset_name;
        std::vector<Mesh> pavement;
        for (auto& m : out.meshes) (paved(m) ? pavement : whole.meshes).push_back(std::move(m));
        if (snow > .02f) {
            auto m = out.custom_materials.get(mat_id(B::DefaultNeutral));
            m.name = "settled_snow";
            m.micro_detail = MicroDetailType::SnowSparkle;
            m.reflectance = Spectrum12::from_rgb_and_nir({.84f, .875f, .915f}, .74f);
            m.roughness = .86f;
            m.bump_scale = 60;
            m.bump_strength = .2f;
            auto cap = snowfall(whole.meshes, .075f * snow, out.custom_materials.register_material(m), out.register_part("Settled snow", "ground.snow"));
            geom_ops::compute_tangents(cap);
            geom_ops::ensure_attrs(cap);
            if (!cap.empty()) pavement.push_back(std::move(cap));
        }
        whole.curves = std::move(out.curves);
        out.curves.clear();
        out.meshes = std::move(pavement);
        InstanceGroup placed;
        placed.prototype_index = out.add_prototype(std::move(whole));
        placed.add({}, state);
        out.instances.push_back(std::move(placed));
        for (auto* set : {&out.meshes, &out.prototypes.back().meshes})
            for (auto& m : *set) {
                m.positions.shrink_to_fit(), m.normals.shrink_to_fit(), m.tangents.shrink_to_fit(), m.uvs.shrink_to_fit();
                m.attrs.shrink_to_fit(), m.indices.shrink_to_fit(), m.face_materials.shrink_to_fit(), m.face_parts.shrink_to_fit();
            }
        out.bounds = geom_ops::compute_asset_bounds(out);
        out.estimated_mass_kg = mass;
    }
};

// Conventional wide-body tractor: X runs from the towbar (-) to the nose (+).
struct Tug : Yard {
    static constexpr float frontAxle = 1.62f, rearAxle = -1.55f, track = .985f, tire = .47f, sink = .014f;
    static constexpr float flank = 1.22f, belly = .27f, sill = 1.02f, eave = 1.61f;
    static constexpr float squareness = 9, corner = .926f; // Cab plan is a superellipse of this order.

    PartId hull = out.register_part("Ballasted steel hull", "vehicle.body");
    PartId cab = out.register_part("Operator cab shell", "vehicle.cab");
    PartId glassPart = out.register_part("Panoramic cab glazing", "vehicle.glass");
    PartId interior = out.register_part("Cab interior", "vehicle.interior");
    PartId rubberPart = out.register_part("Rubbing strips and bumpers", "vehicle.bumper");
    PartId lamps = out.register_part("Lamps and strobe", "vehicle.lamp");
    PartId tirePart = out.register_part("Heavy-duty tires", "vehicle.tire");
    PartId rimPart = out.register_part("Steel wheels", "vehicle.wheel");
    PartId hitch = out.register_part("Tow pintles", "vehicle.hitch");
    PartId towbar = out.register_part("Aircraft towbar", "equipment.towbar");
    PartId signs = out.register_part("Fleet and safety markings", "vehicle.marking");
    PartId ground = out.register_part("Concrete ramp", "ground.concrete");

    Vec3 livery() const {
        auto name = params.get_string("color", "yellow");
        if (name == "white") return {.60f, .60f, .57f};
        if (name == "blue") return {.022f, .085f, .27f};
        if (name == "green") return {.03f, .19f, .055f};
        return {.62f, .265f, .005f};
    }
    Mat yellow = enamel("tractor_livery_enamel", livery(), .56f), white = enamel("cab_white_enamel", {.63f, .625f, .585f}, .63f);
    Mat black = finish("chassis_black", {.014f, .014f, .015f}, .03f, .55f);
    Mat rubber = finish("moulded_rubber", {.021f, .021f, .021f}, .042f, .80f);
    Mat tread = finish("scrubbed_tread", {.034f, .033f, .031f}, .052f, .88f);
    Mat grip = finish("mineral_antislip", {.040f, .040f, .041f}, .06f, .95f);
    Mat steel = finish("worn_bright_steel", {.43f, .42f, .40f}, .47f, .36f, .92f);
    Mat chrome = finish("lamp_reflector", {.70f, .71f, .72f}, .72f, .12f, .97f);
    Mat cloth = finish("vinyl_trim", {.038f, .040f, .044f}, .10f, .62f);
    Mat ink = finish("marking_black", {.018f, .018f, .019f}, .035f, .5f);
    Mat sign = finish("marking_white", {.66f, .66f, .63f}, .66f, .42f);
    Mat amber = lens("amber_dome", {.72f, .20f, .006f}, .5f), red = lens("red_lens", {.42f, .010f, .008f}, .45f);
    Mat clear = lens("clear_lens", {.60f, .63f, .65f}, .6f);
    Mat glass = pane("cab_safety_glass", .80f);
    Mat rust = mat_id(B::RustedSteel);

    // Deck line in side elevation, shared by the hull castings and everything bolted onto them.
    float deck(float x) const {
        constexpr Vec2 line[]{{-2.58f, .97f}, {-1.2f, 1.045f}, {.5f, 1.03f}, {1.98f, 1.0f}, {2.22f, .94f}, {2.58f, .79f}};
        for (size_t i = 1; i < std::size(line); i++)
            if (x <= line[i].x) return lerpf(line[i - 1].y, line[i].y, (x - line[i - 1].x) / (line[i].x - line[i - 1].x));
        return line[5].y;
    }
    Mat4 onDeck(float x, float y, float lift = 0) const {
        float slope = (deck(x + .02f) - deck(x - .02f)) / .04f;
        return at({x, y, deck(x) + lift}) * Mat4::rotation_y(-std::atan(slope));
    }

    void hullCastings() {
        auto a = piece("Hull castings", hull);
        // Outer sponsons carry the wheel openings and the step recess.
        std::vector<Vec3> side{{-2.58f, .36f, .03f}, {-2.50f, belly, .02f}};
        for (float hub : {rearAxle, frontAxle}) {
            float r = .525f, drop = tire - sink - belly, a0 = 180 + rad_to_deg(std::asin(drop / r));
            arch_points(side, {hub, tire - sink}, r, a0, 360 - a0);
        }
        side.insert(side.end(), {{2.50f, belly, .02f}, {2.58f, .36f, .03f}, {2.58f, deck(2.58f), .05f}, {2.22f, deck(2.22f), .05f},
                                 {1.98f, deck(1.98f), 0}, {.5f, deck(.5f), 0}, {-1.2f, deck(-1.2f), 0}, {-2.58f, deck(-2.58f), .05f}});
        Outline step = panel(.40f, .42f, .96f, .81f, .04f);
        for (float y : {flank, -.80f}) a.in(elevation(y)).plate({rounded(side), step}, .42f, yellow, .022f);
        // The centre ballast casting drops into a foot well ahead of the bulkhead.
        a.in(elevation(.80f)).plate({rounded({{-2.56f, .33f, .02f}, {2.56f, .33f, .02f}, {2.56f, deck(2.56f), .05f}, {2.22f, deck(2.22f), .05f},
                                               {1.99f, deck(1.99f), .01f}, {1.95f, .56f, .02f}, {.55f, .56f, .02f}, {.52f, deck(.5f), .01f},
                                               {-1.2f, deck(-1.2f), 0}, {-2.56f, deck(-2.56f), .05f}})},
                                    1.60f, white, .012f);
        a.box({0, 0, .30f}, {4.7f, 1.5f, .10f}, black, .02f);
        for (float s : sides) {
            for (float z : {.46f, .63f}) {
                a.box({.68f, s * 1.03f, z}, {.54f, .30f, .022f}, steel);
                for (int i = 0; i < 9; i++) a.box({.46f + .055f * i, s * 1.03f, z + .013f}, {.014f, .28f, .008f}, steel, .002f);
            }
            a.box({.68f, s * .815f, .62f}, {.56f, .02f, .39f}, black);
            for (float hub : {rearAxle, frontAxle}) a.rod({hub, s * .6f, tire - sink}, {hub, s * .88f, tire - sink}, .10f, black, 24);
        }
    }

    // Lift-off covers sit proud on a rubber seal, held by quarter-turn latches.
    void cover(Shop a, float x0, float x1, float y0, float y1, Mat paint, bool vented) {
        float cx = .5f * (x0 + x1), cy = .5f * (y0 + y1), w = x1 - x0, h = y1 - y0;
        auto f = a.in(onDeck(cx, cy));
        f.in(at(-Z * .004f)).plate({panel(-w / 2 - .008f, -h / 2 - .008f, w / 2 + .008f, h / 2 + .008f, .05f)}, .016f, rubber);
        std::vector<Outline> sheet{panel(-w / 2, -h / 2, w / 2, h / 2, .045f)};
        if (vented) sheet.push_back(panel(-w * .30f, -h * .36f, w * .24f, h * .36f, .03f));
        f.in(at(Z * .010f)).plate(sheet, .022f, paint, .007f);
        if (vented) {
            f.box({-w * .03f, 0, .010f}, {w * .54f, h * .72f, .008f}, ink, 0);
            int n = int(w * .54f / .042f);
            for (int i = 0; i < n; i++)
                f.in(at({-w * .30f + .042f * (i + .5f), 0, .022f}) * Mat4::rotation_y(-.75f)).box({}, {.036f, h * .72f, .003f}, black, .001f);
            for (float y : {-.18f, 0.f, .18f}) f.box({-w * .03f, y * h, .031f}, {w * .54f, .014f, .006f}, black, .001f);
        }
        for (float sx : sides)
            for (float sy : sides) {
                Vec3 p{sx * (w / 2 - .06f), sy * (h / 2 - .06f), .031f};
                f.rod(p, p + Z * .006f, .021f, steel, 18);
                f.box(p + Z * .008f, {.030f, .006f, .006f}, black, .001f);
            }
        for (float sy : sides) {
            float y = sy * h * .40f;
            f.tube({{w * .30f, y, .028f}, {w * .30f, y, .066f}, {w * .42f, y, .066f}, {w * .42f, y, .028f}}, .018f, .007f, black, 8);
        }
    }

    void deckGear() {
        auto a = piece("Deck covers and walkways", hull);
        cover(a, -1.16f, .40f, -.74f, .74f, white, true);
        cover(a, -2.46f, -1.26f, -.74f, -.02f, white, false);
        cover(a, -2.46f, -1.26f, .02f, .74f, white, false);
        cover(a, 2.04f, 2.19f, -.62f, .62f, white, false);
        for (float s : sides) {
            for (float x : {-2.12f, -1.55f, -.72f, .06f}) {
                float w = x < -.8f ? .50f : .70f;
                a.in(onDeck(x, s * 1.0f)).plate({panel(-w / 2, -.13f, w / 2, .13f, .03f)}, .0045f, grip, .001f);
            }
            for (float x : {-2.44f, .30f}) {
                auto f = a.in(onDeck(x, s * 1.0f));
                f.box({0, 0, .008f}, {.13f, .13f, .016f}, yellow);
                f.in(at({0, 0, .016f}) * Mat4::rotation_x(kHalfPi) * at({0, 0, -.012f})).plate({rounded({{-.055f, 0, 0}, {.055f, 0, 0}, {.04f, .085f, .03f}, {-.04f, .085f, .03f}}), disc({0, .046f}, .021f, .021f, 16)}, .024f, yellow);
            }
        }
        // Exhaust turns up behind the cab under a perforated guard.
        a.tube({{.40f, -.92f, deck(.4f) - .05f}, {.40f, -.92f, 1.30f}, {.33f, -.92f, 1.40f}}, .06f, .042f, rust, 20);
        a.in(at({.40f, -.92f, deck(.4f)})).lathe({{.066f, 0}, {.066f, .22f}, {.060f, .22f}}, steel, 28);
        for (int i = 0; i < 12; i++) {
            float t = kTwoPi * i / 12;
            for (float z : {.06f, .11f, .16f}) a.box({.40f + .0665f * std::cos(t), -.92f + .0665f * std::sin(t), deck(.4f) + z}, {.012f, .012f, .028f}, ink, .003f);
        }
        // Fuel filler and hydraulic breather.
        auto f = a.in(onDeck(-.33f, .99f));
        f.in(at({.0f, .0f, .003f})).lathe({{.064f, 0}, {.064f, .014f}, {.05f, .022f}, {0, .022f}}, steel, 28);
        f.in(at({.0f, .0f, .022f})).box({}, {.09f, .018f, .022f}, black);
    }

    void flanks() {
        auto a = piece("Side equipment", hull);
        for (float s : sides) {
            auto f = a.in(facing(Y * s, {0, s * flank, 0}));
            auto door = [&](float x0, float x1, float z0, float z1, bool louvred) {
                if (s > 0) {
                    std::swap(x0, x1);
                    x0 = -x0;
                    x1 = -x1;
                }
                f.plate({panel(x0 - .006f, z0 - .006f, x1 + .006f, z1 + .006f, .03f)}, .003f, ink, .001f);
                std::vector<Outline> sheet{panel(x0, z0, x1, z1, .026f)};
                float w = x1 - x0;
                if (louvred) sheet.push_back(panel(x0 + .14f * w, z0 + .08f, x1 - .14f * w, z1 - .09f, .015f));
                f.plate(sheet, .013f, yellow, .004f);
                if (louvred)
                    for (float z = z0 + .10f; z < z1 - .10f; z += .036f)
                        f.in(at({.5f * (x0 + x1), z, .006f}) * Mat4::rotation_x(.7f)).box({}, {.72f * w, .036f, .0025f}, black, .001f);
                for (float z : {z0 + .07f, z1 - .07f}) f.rod({x0 + .004f, z - .028f, .012f}, {x0 + .004f, z + .028f, .012f}, .008f, black, 10);
                f.box({x1 - .045f, .5f * (z0 + z1), .014f}, {.042f, .10f, .008f}, black, .003f);
                f.box({x1 - .045f, .5f * (z0 + z1), .021f}, {.016f, .068f, .010f}, steel, .004f);
            };
            door(-.97f, -.36f, .50f, .93f, true);
            door(-.33f, .31f, .50f, .93f, false);
            auto print = f.as(signs);
            float mid = -s * -.01f;
            print.letters("07", .20f, ink, [&](float x, float y) { return Vec3{mid + x - .06f, .665f + y, .0142f}; });
            print.letters("GROSS 28000 KG", .032f, ink, [&](float x, float y) { return Vec3{mid + x, .575f + y, .0142f}; });
            print.in(at({s * 2.33f, .60f, .0006f})).hazard(.34f, .16f, .10f, sign, red);
            print.in(at({-s * 2.32f, .66f, .0006f})).hazard(.34f, .16f, .10f, sign, red);
            for (float x : {-2.2f, 2.2f}) {
                f.as(lamps).in(at({-s * x, .80f, 0})).plate({panel(-.045f, -.022f, .045f, .022f, .012f)}, .012f, x < 0 ? red : amber);
            }
            // Extruded rub rail on a bolted backing flat.
            auto r = a.as(rubberPart);
            for (auto [x0, x1] : {std::pair{-2.56f, -2.10f}, {-1.0f, .36f}, {1.0f, 1.07f}, {2.17f, 2.56f}}) {
                if (x1 - x0 < .1f) continue;
                auto rail = r.in(cross_section(x0));
                Outline d = s > 0 ? rounded({{flank, .36f, 0}, {flank + .055f, .375f, .02f}, {flank + .055f, .455f, .02f}, {flank, .47f, 0}})
                                  : rounded({{-flank, .36f, 0}, {-flank, .47f, 0}, {-flank - .055f, .455f, .02f}, {-flank - .055f, .375f, .02f}});
                rail.plate({d}, x1 - x0, rubber, .008f);
                for (float x = x0 + .07f; x < x1; x += .22f) {
                    r.rod({x, s * (flank + .050f), .415f}, {x, s * (flank + .0565f), .415f}, .014f, black, 14);
                    r.rod({x, s * (flank + .050f), .415f}, {x, s * (flank + .060f), .415f}, .007f, steel, 6);
                }
            }
        }
    }

    void ends() {
        auto a = piece("Bumpers, lamps and pintles", rubberPart);
        for (float s : sides) {
            float x = s * 2.58f;
            a.as(hull).box({x + s * .02f, 0, .50f}, {.06f, 2.36f, .27f}, black, .012f);
            // Laminated truck-tire bumper blocks, cut in half at the rear for the pintle.
            for (float side : sides)
                for (int k = 0; k < 13; k++) {
                    float y = side * (.215f + .0765f * k);
                    a.box({x + s * .085f, y, .50f}, {.085f, .072f, .235f}, rubber, .014f);
                }
            for (float z : {.43f, .57f})
                for (float side : sides) a.rod({x + s * .128f, side * .25f, z}, {x + s * .128f, side * 1.10f, z}, .007f, steel, 8);
            auto f = a.in(facing(X * s, {x, 0, 0}));
            f.as(signs).in(at({0, .72f, .0008f})).hazard(1.30f, .095f, .13f, sign, s > 0 ? ink : red);
            for (float side : sides) {
                auto l = f.as(lamps).in(at({side * .90f, .72f, 0}));
                if (s > 0) {
                    l.plate({panel(-.19f, -.055f, .19f, .055f, .02f)}, .022f, black);
                    for (float dx : {-.095f, .035f}) {
                        l.in(at({dx, 0, .010f})).lathe({{.046f, .014f}, {.043f, .018f}, {.038f, .010f}, {.018f, .002f}, {0, 0}}, chrome, 28);
                        l.in(at({dx, 0, .010f})).lathe({{.044f, .012f}, {.034f, .019f}, {0, .022f}}, clear, 28, true);
                    }
                    l.box({.135f, 0, .022f}, {.075f, .075f, .012f}, amber, .005f);
                } else {
                    l.plate({panel(-.15f, -.055f, .15f, .055f, .02f)}, .018f, black);
                    l.in(at({-.075f, 0, .017f})).lathe({{.040f, 0}, {.040f, .008f}, {.030f, .013f}, {0, .014f}}, red, 28);
                    l.in(at({.015f, 0, .017f})).lathe({{.040f, 0}, {.040f, .008f}, {.030f, .013f}, {0, .014f}}, amber, 28);
                    l.in(at({.100f, 0, .017f})).lathe({{.036f, 0}, {.036f, .008f}, {.028f, .012f}, {0, .013f}}, clear, 28);
                }
            }
            // Stacked jaw plates with a retained drop pin give three towbar heights.
            auto h = a.as(hitch);
            for (float z : {.36f, .475f, .59f})
                h.in(Mat4::from_basis(X * s, Y * s, Z, {x + s * .03f, 0, z - .015f}))
                    .plate({rounded({{0, -.15f, 0}, {.12f, -.15f, .05f}, {.21f, -.085f, .06f}, {.21f, .085f, .06f}, {.12f, .15f, .05f}, {0, .15f, 0}}), disc({.145f, 0}, .026f, .026f, 20)}, .030f, black, .005f);
            Vec3 pin{x + s * .175f, 0, 0};
            h.rod(pin + Z * .30f, pin + Z * .66f, .022f, steel, 20);
            h.rod(pin + Z * .66f, pin + Z * .675f, .040f, steel, 20);
            h.tube({pin + Z * .67f, pin + Z * .72f, pin + Vec3{0, .07f, .72f}, pin + Vec3{0, .07f, .67f}}, .02f, .007f, steel, 8);
        }
    }

    float rake(float z) const { return (z - sill) / (eave - sill); }
    Vec3 plan(float z) const { // Centre x, half length, half width.
        float t = rake(z), rear = .54f + .07f * t, front = 1.98f - .36f * t;
        return {.5f * (front + rear), .5f * (front - rear), 1.06f - .11f * t};
    }
    float bow(float u) const { return std::pow(1 - std::pow(std::abs(corner * u), squareness), 1 / squareness); }
    Vec3 cabSide(float s, float u, float z) const {
        Vec3 p = plan(z);
        return {p.x + p.y * corner * u, s * p.z * bow(u), z};
    }
    Vec3 cabEnd(float s, float u, float z) const {
        Vec3 p = plan(z);
        return {p.x + s * p.y * bow(u), p.z * corner * u, z};
    }

    void operatorCab() {
        auto a = piece("Operator cab", cab);
        auto unit = [](float t, float lo, float hi) { return lerpf(lo, hi, t); };
        for (float s : sides) {
            for (auto [u0, u1] : {std::pair{-1.f, -.34f}, {-.34f, 1.f}}) {
                auto skin = [&, u0 = u0, u1 = u1](float u, float v) { return cabSide(s, unit(u, u0, u1), unit(v, sill - .03f, eave)); };
                bool door = u1 == 1;
                a.glazed(skin, door ? Vec2{.055f, .14f} : Vec2{.20f, .14f}, door ? Vec2{.93f, .90f} : Vec2{.90f, .90f},
                         door ? Vec2{.05f, .09f} : Vec2{.13f, .10f}, Y * -s, white, rubber, glass, glassPart, s > 0);
            }
            // Door shut line, handle, hinges and grab rail.
            a.tube({cabSide(s, -.335f, sill) + Y * (s * .001f), cabSide(s, -.335f, eave) + Y * (s * .001f)}, 0, .0035f, ink, 6);
            a.in(at(cabSide(s, -.22f, sill + .045f) + Y * (s * .012f))).box({}, {.12f, .024f, .03f}, black, .008f);
            Vec3 lo = cabSide(s, -.46f, sill + .02f), hi = cabSide(s, -.46f, eave - .05f);
            a.tube({lo, lo + Y * (s * .055f) + Z * .02f, hi + Y * (s * .055f) - Z * .02f, hi}, .03f, .011f, black, 10);
            // Folding mirror on a two-tube arm.
            Vec3 m = cabSide(s, .93f, 1.42f);
            for (float dz : {-.05f, .05f}) a.tube({m + Z * dz, m + Vec3{.10f, s * .16f, dz}}, 0, .008f, black, 8);
            a.box(m + Vec3{.10f, s * .20f, 0}, {.035f, .16f, .25f}, black, .014f);
            a.box(m + Vec3{.080f, s * .20f, 0}, {.004f, .135f, .22f}, chrome, .001f);
        }
        auto front = [&](float u, float v) { return cabEnd(1, 2 * u - 1, unit(v, sill - .03f, eave)); };
        auto back = [&](float u, float v) { return cabEnd(-1, 2 * u - 1, unit(v, sill - .03f, eave)); };
        a.glazed(front, {.035f, .12f}, {.965f, .92f}, {.04f, .10f}, {-.85f, 0, -.5f}, white, rubber, glass, glassPart);
        a.glazed(back, {.09f, .20f}, {.91f, .90f}, {.05f, .10f}, X, white, rubber, glass, glassPart, true);
        for (float y : {-.50f, .42f}) {
            Vec3 pivot = front(.5f + .5f * y, .06f) + X * .02f, tip = front(.5f + .5f * (y + .30f), .62f) + X * .018f;
            Vec3 lo = front(.5f + .5f * (y + .24f), .24f) + X * .012f, hi = front(.5f + .5f * (y + .34f), .86f) + X * .012f;
            a.rod(pivot - X * .02f, pivot + X * .012f, .016f, black, 14);
            a.tube({pivot, tip}, 0, .006f, black, 8);
            a.strut(lo, hi, X, .012f, .010f, rubber);
        }
        // Crowned roof pressing with a drip edge.
        constexpr Vec2 crown[]{{.985f, -.012f}, {1.035f, -.012f}, {1.05f, .004f}, {1.045f, .032f}, {1.0f, .055f}, {.88f, .072f}, {.5f, .085f}, {0, .088f}};
        Vec3 top = plan(eave);
        auto lid = [&](float u, float q, float dz) {
            float t = kTwoPi * (u == 1 ? 0 : u), c = std::cos(t), s = std::sin(t);
            auto power = [&](float v) { return std::copysign(std::pow(std::abs(v), 2 / squareness), v); };
            return Vec3{top.x + top.y * q * power(c), top.z * q * power(s), eave + dz};
        };
        a.patch(96, 7, white, [&](float u, float v) {
            Vec2 c = crown[std::lround(v * 7)];
            return lid(u, c.x, c.y);
        });
        a.tube({{.75f, 0, eave + .06f}, {.75f, 0, eave + .085f}}, 0, .10f, black, 28);
        a.as(lamps).beacon({.76f, 0, eave + .105f}, .062f, black, chrome, amber);
        a.box({1.18f, 0, eave + .095f}, {.46f, .52f, .035f}, white, .015f);
        for (int i = 0; i < 7; i++) a.box({1.03f + .05f * i, 0, eave + .1135f}, {.018f, .42f, .004f}, ink, .001f);
        for (float y : {-.72f, .72f}) {
            auto l = a.as(lamps).in(at(front(.5f + .47f * y, 1) + Vec3{.02f, 0, .075f}));
            l.box({}, {.06f, .13f, .075f}, black, .012f);
            l.box({.031f, 0, 0}, {.008f, .11f, .056f}, clear, .003f);
        }
        a.rod({.66f, -.60f, eave + .05f}, {.60f, -.62f, eave + .50f}, .004f, black, 6, .0015f);

        auto b = piece("Seat and controls", interior);
        b.box({1.15f, 0, .575f}, {1.32f, 1.56f, .03f}, grip);
        for (float s : sides) b.box({1.22f, s * .91f, 1.03f}, {1.30f, .23f, .05f}, black, .012f);
        for (float y : {.40f, -.45f}) {
            auto seat = b.in(at({.92f, y, .90f}));
            seat.box({.02f, 0, -.21f}, {.34f, .36f, .24f}, black, .02f);
            seat.box({.06f, 0, -.03f}, {.48f, .48f, .13f}, cloth, .045f);
            auto rest = seat.in(at({-.17f, 0, .02f}) * Mat4::rotation_y(-.18f));
            rest.box({0, 0, .23f}, {.12f, .47f, .50f}, cloth, .045f);
            for (float s : sides) rest.box({.05f, s * .20f, .22f}, {.09f, .075f, .42f}, cloth, .03f);
            rest.box({-.02f, 0, .505f}, {.07f, .25f, .12f}, cloth, .03f);
        }
        b.box({1.70f, 0, 1.00f}, {.34f, 1.62f, .16f}, black, .05f);
        b.box({1.60f, .40f, 1.085f}, {.10f, .34f, .09f}, black, .025f);
        b.box({1.548f, .40f, 1.09f}, {.004f, .27f, .06f}, chrome, .001f);
        auto column = b.in(at({1.42f, .40f, 1.10f}) * Mat4::rotation_y(-.62f));
        column.rod({0, 0, -.30f}, {}, .025f, black);
        column.ring({}, .185f, .014f, cloth);
        for (int i = 0; i < 3; i++) {
            float t = kTwoPi * i / 3 + .5f;
            column.rod({}, {.18f * std::cos(t), .18f * std::sin(t), 0}, .010f, steel, 8);
        }
        column.rod({0, 0, -.01f}, {0, 0, .02f}, .045f, black, 24);
        b.tube({{1.40f, 0, .60f}, {1.40f, 0, .92f}, {1.36f, .0f, 1.02f}}, .05f, .010f, black, 8);
        b.rod({1.36f, 0, 1.01f}, {1.35f, 0, 1.05f}, .022f, ink, 14);
    }

    // Lunette, shear head, tube and nose-gear fork; laid out along local +X.
    void aircraftTowbar() {
        auto a = piece("Aircraft towbar", towbar);
        constexpr float reach = 2.28f, high = .475f, low = .125f;
        float swing = deg_to_rad(clampf(params.get_float("towbar_angle_deg", 11), -40, 40));
        auto f = a.in(at({-2.755f, 0, high}) * Mat4::rotation_z(kPi - swing) * Mat4::rotation_y(std::asin((high - low) / reach)));
        f.ring({}, .055f, .020f, steel, 32, 12);
        f.rod({.065f, 0, 0}, {.27f, 0, 0}, .030f, steel, 20);
        for (float z : sides) f.in(at({.22f, 0, z * .044f - .008f})).plate({rounded({{0, -.055f, .02f}, {.36f, -.075f, .02f}, {.36f, .075f, .02f}, {0, .055f, .02f}})}, .016f, yellow);
        for (float x : {.27f, .40f, .50f}) {
            f.rod({x, 0, -.066f}, {x, 0, .066f}, .013f, steel, 14);
            f.rod({x, 0, .052f}, {x, 0, .064f}, .022f, steel, 6);
        }
        f.rod({.34f, 0, 0}, {reach - .26f, 0, 0}, .057f, yellow, 28);
        for (float x : {.62f, .72f, reach - .42f, reach - .32f}) f.rod({x, 0, 0}, {x + .05f, 0, 0}, .0585f, red, 28);
        f.as(signs).letters("WIDE BODY", .046f, ink, [&](float x, float y) {
            float t = (y - .023f) / .059f;
            return Vec3{.98f - x, -.0585f * std::sin(t), .0585f * std::cos(t)};
        });
        // Fork with latch hooks that close over the nose-gear spigot.
        f.box({reach - .24f, 0, 0}, {.12f, .30f, .11f}, yellow, .014f);
        for (float s : sides) {
            f.in(at({0, s * .125f + .012f, 0}) * Mat4::rotation_x(kHalfPi)).plate({rounded({{reach - .28f, -.05f, .02f}, {reach - .06f, -.055f, .02f}, {reach + .02f, -.02f, .02f}, {reach + .02f, .025f, .01f},
                {reach - .035f, .025f, .01f}, {reach - .045f, 0, .02f}, {reach - .085f, 0, .02f}, {reach - .10f, .065f, .02f}, {reach - .28f, .06f, .02f}})}, .024f, yellow);
            f.tube({{reach - .30f, s * .06f, .04f}, {reach - .34f, s * .34f, .12f}, {reach - .46f, s * .36f, .13f}}, .06f, .013f, steel, 10);
            f.rod({reach - .40f, s * .352f, .126f}, {reach - .47f, s * .361f, .130f}, .018f, rubber, 14);
        }
        // Retractable transport wheels bear on the slab.
        Vec3 hub = f.frame.transform_point({1.34f, 0, 0});
        auto dolly = a.in(at({hub.x, hub.y, 0}) * Mat4::rotation_z(kPi - swing));
        dolly.rod({0, -.25f, .135f}, {0, .25f, .135f}, .016f, steel, 14);
        for (float s : sides) {
            dolly.strut({0, s * .10f, .135f}, {-.02f, s * .035f, hub.z}, X, .045f, .012f, yellow);
            auto w = dolly.in(at({0, s * .235f, .135f}) * Mat4::rotation_x(-kHalfPi));
            w.lathe({{.075f, -.036f}, {.115f, -.040f}, {.134f, -.026f}, {.138f, 0}, {.134f, .026f}, {.115f, .040f}, {.075f, .036f}}, rubber, 36, true);
            for (float z : sides) w.rod(Z * (z * .012f), Z * (z * .030f), .078f, white, 28);
            for (float z : sides) w.rod(Z * (z * .030f), Z * (z * .048f), .022f, steel, 14);
        }
        dolly.tube({{0, 0, hub.z + .05f}, {.10f, .0f, hub.z + .30f}}, 0, .014f, steel, 10);
        dolly.rod({.088f, 0, hub.z + .27f}, {.112f, 0, hub.z + .33f}, .020f, rubber, 14);
    }

    void running() {
        WheelMats m{rubber, tread, white, steel, black};
        uint32_t id = wheel(out, "Pushback tractor wheel", {tire, .325f, .262f, sink, .075f, 10, 44}, m, tirePart, rimPart);
        InstanceGroup g;
        g.prototype_index = id;
        float steer = deg_to_rad(clampf(params.get_float("wheel_turn_deg", 4), -30, 30));
        for (float hub : {frontAxle, rearAxle})
            for (float s : sides) g.add(at({hub, s * track, tire - sink}) * Mat4::rotation_z((hub > 0 ? steer : 0) + (s < 0 ? kPi : 0)));
        out.instances.push_back(std::move(g));
        // Chocks parked against one rear wheel.
        auto a = piece("Wheel chocks", towbar);
        for (float s : sides) {
            float x = rearAxle + s * .47f;
            auto f = a.in(Mat4::from_basis(X * s, Z, -Y * s, {x, 1.02f + s * .15f, 0}));
            f.plate({rounded({{-.10f, 0, .005f}, {.17f, 0, .015f}, {.02f, .15f, .02f}, {-.07f, .135f, .02f}})}, .30f, yellow, .008f);
        }
        a.tube({{rearAxle - .60f, 1.16f, .04f}, {rearAxle - .35f, 1.30f, .012f}, {rearAxle, 1.37f, .010f}, {rearAxle + .35f, 1.30f, .012f}, {rearAxle + .60f, 1.16f, .04f}}, .2f, .008f, sign, 8);
    }

    void ramp() {
        spill = [this](Vec3 p) {
            float a = bell(length(Vec2{p.x + .35f, p.y + .1f}) / .42f), b = bell(length(Vec2{p.x + 3.9f, p.y - 1.25f}) / .22f);
            return .55f * wear * smoothstep(.25f, .6f, (a + .8f * b) * (.8f + .8f * fbm((p + drift) * 3.1f, 4)));
        };
        auto stain = [this](Vec3 p, Vec4 c) {
            Vec3 q = p + drift;
            float oil = spill(p) / .55f, lane = 0;
            for (float s : sides) lane += bell((p.y - s * track - .10f * std::sin(p.x * .45f)) / .15f);
            float scuff = wear * lane * saturate(.38f + .5f * fbm(q * Vec3{.7f, 6, 1}, 4)) * .55f;
            float arcs = std::abs(length(Vec2{p.x + 7.2f, p.y + 5.1f}) - 6.4f);
            scuff = std::max(scuff, .42f * wear * bell(arcs / .10f) * saturate(.4f + gradient_noise(q * Vec3{3, 3, 1})));
            float drips = smoothstep(.44f, .50f, gradient_noise(q * 5.3f)) * .5f * wear;
            return mix4(c, {.040f, .036f, .031f, .055f}, saturate(.75f * oil + scuff + drips * .5f));
        };
        apron(ground, {-5.55f, -1.05f, 3.45f}, {-2.3f, 2.3f}, .045f, stain);
        marking(ground, {-5.55f, 1.93f, 0}, {3.45f, 1.93f, 0}, .15f, {.52f, .30f, .03f, .5f}, stain);
        out.terrain_hint.preferred_camera_dist = 8;
        out.terrain_hint.preferred_target_z = .72f;
    }

    void build() {
        hullCastings();
        deckGear();
        flanks();
        ends();
        operatorCab();
        aircraftTowbar();
        running();
        ramp();
        complete(28000);
    }
};

bool generate(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out = {};
    out.asset_name = "aircraft_pushback_tug";
    out.category = "vehicle.aviation";
    out.meshes.reserve(24);
    Tug{{out, seed, env, params}}.build();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("aircraft_pushback_tug", "vehicle.aviation",
                    "Low-profile wide-body pushback tractor with panoramic cab, rubber bumpers and articulated aircraft towbar",
                    generate)
