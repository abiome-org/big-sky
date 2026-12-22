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

// Three-axle refueller: X runs from the servicing platform (-) to the cab (+).
struct Bowser : Yard {
    static constexpr float tire = .505f, sink = .014f, axle = tire - sink, front = 4.02f;
    static constexpr float skirt = .50f, belt = 1.38f, eave = 2.26f, half = 1.24f;
    static constexpr float squareness = 9, corner = .926f;
    static constexpr float tankRear = -3.72f, tankNose = 2.88f, tankZ = 1.99f, tankA = 1.21f, tankB = .75f;
    static constexpr float bayLo = .47f, bayHi = 1.17f;

    PartId cab = out.register_part("Low-profile cab", "vehicle.cab");
    PartId glassPart = out.register_part("Cab glazing", "vehicle.glass");
    PartId interior = out.register_part("Cab interior", "vehicle.interior");
    PartId chassis = out.register_part("Chassis and running gear", "vehicle.chassis");
    PartId tank = out.register_part("Elliptical fuel tank", "vehicle.tank");
    PartId rails = out.register_part("Tank-top rails and hatches", "vehicle.railing");
    PartId pump = out.register_part("Pumping and metering module", "vehicle.pump");
    PartId hoses = out.register_part("Fuelling hoses and nozzles", "vehicle.hose");
    PartId lift = out.register_part("Scissor servicing platform", "vehicle.platform");
    PartId lamps = out.register_part("Lamps and beacon", "vehicle.lamp");
    PartId tirePart = out.register_part("Radial tires", "vehicle.tire");
    PartId rimPart = out.register_part("Disc wheels", "vehicle.wheel");
    PartId signs = out.register_part("Hazard markings", "vehicle.marking");
    PartId ground = out.register_part("Concrete ramp", "ground.concrete");

    Mat white = enamel("refueller_white_enamel", {.64f, .635f, .60f}, .64f), scarlet = enamel("hazard_red_enamel", {.42f, .014f, .010f}, .46f);
    Mat yellow = enamel("platform_yellow_enamel", {.62f, .265f, .005f}, .56f);
    Mat black = finish("chassis_black", {.014f, .014f, .015f}, .03f, .55f);
    Mat dark = finish("locker_shadow_grey", {.055f, .057f, .060f}, .08f, .6f);
    Mat rubber = finish("moulded_rubber", {.021f, .021f, .021f}, .042f, .80f);
    Mat hoseMat = finish("fuel_hose_jacket", {.020f, .020f, .022f}, .035f, .48f);
    Mat tread = finish("scrubbed_tread", {.034f, .033f, .031f}, .052f, .88f);
    Mat steel = finish("stainless_pipework", {.46f, .455f, .44f}, .50f, .30f, .94f);
    Mat chrome = finish("lamp_reflector", {.70f, .71f, .72f}, .72f, .12f, .97f);
    Mat brass = finish("nozzle_bronze", {.42f, .27f, .10f}, .45f, .34f, .9f);
    Mat cloth = finish("vinyl_trim", {.038f, .040f, .044f}, .10f, .62f);
    Mat ink = finish("marking_black", {.018f, .018f, .019f}, .035f, .5f);
    Mat sign = finish("marking_white", {.68f, .68f, .65f}, .68f, .42f);
    Mat red = finish("marking_red", {.43f, .012f, .010f}, .46f, .40f, 0, .2f);
    Mat amber = lens("amber_dome", {.72f, .20f, .006f}, .5f), ruby = lens("red_lens", {.42f, .010f, .008f}, .45f);
    Mat clear = lens("clear_lens", {.60f, .63f, .65f}, .6f);
    Mat glass = pane("cab_safety_glass", .80f);
    Mat shell = tankFinish(), plank = treadPlate();

    Mat tankFinish() {
        if (params.get_string("tank_finish", "polished") == "white") return white;
        Mat id = finish("polished_tank_aluminium", {.60f, .605f, .61f}, .66f, .25f + .10f * wear, .95f);
        auto m = out.custom_materials.get(id);
        m.micro_detail = MicroDetailType::CorrugatedMetal;
        m.anisotropy = .35f;
        m.bump_scale = 310;
        m.bump_strength = .010f;
        m.weathering_tint = {.23f, .215f, .19f};
        m.density_kg_m3 = 2700;
        return out.custom_materials.set_material(m);
    }
    Mat treadPlate() {
        auto m = out.custom_materials.get(finish("aluminium_tread_plate", {.40f, .40f, .39f}, .46f, .46f, .85f));
        m.micro_detail = MicroDetailType::CorrugatedMetal;
        m.bump_scale = 60;
        m.bump_strength = .16f;
        return out.custom_materials.set_material(m);
    }

    // --- Cab ---------------------------------------------------------------------------------
    Vec3 plan(float z) const { // Centre x, half length, half width.
        float t = std::max(0.f, (z - belt) / (eave - belt)), low = std::max(0.f, (belt - z) / belt);
        float rear = 3.22f + .02f * t, nose = 5.47f - .30f * t * (.6f + .4f * t) - .04f * low;
        return {.5f * (nose + rear), .5f * (nose - rear), half - .085f * t};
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
        auto a = piece("Cab shell", cab);
        constexpr float open = .60f;
        for (float s : sides) {
            // Lower door and fender skin rises over the wheel.
            Vec3 p = plan(skirt);
            for (auto [x0, x1] : {std::pair{p.x - p.y * corner, front - open}, {front - open, front + open}, {front + open, p.x + p.y * corner}}) {
                bool arched = x0 < front && x1 > front;
                a.patch(arched ? 64 : 10, 20, white, [&, x0 = x0, x1 = x1](float u, float v) {
                    float x = arched ? front - open * std::cos(kPi * u) : lerpf(x0, x1, u);
                    float lip = arched ? axle + std::sqrt(std::max(0.f, sq(open) - sq(x - front))) : skirt;
                    float z = lerpf(std::max(lip, skirt), belt, v);
                    // Outer edges track the plan so the skin closes on the front and rear pressings.
                    Vec3 e = plan(z);
                    if (x1 < front) x = lerpf(e.x - e.y * corner, x1, u);
                    if (x0 > front) x = lerpf(x0, e.x + e.y * corner, u);
                    Vec3 q = plan(z);
                    return cabSide(s, (x - q.x) / (q.y * corner), z);
                }, s > 0);
            }
            std::vector<Vec3> lip;
            for (int i = 0; i <= 40; i++) {
                float t = kPi * i / 40;
                lip.push_back({front - open * std::cos(t), s * (half + .004f), axle + open * std::sin(t)});
            }
            a.tube(lip, 0, .020f, black, 10);
            a.patch(40, 4, black, [&](float u, float v) {
                float t = kPi * u;
                return Vec3{front - (open - .004f) * std::cos(t), s * lerpf(half, .80f, v), axle + (open - .004f) * std::sin(t)};
            });
            // Window band and header.
            auto skin = [&](float u, float v) { return cabSide(s, 2 * u - 1, lerpf(belt, eave, v)); };
            a.glazed(skin, {.13f, .06f}, {.915f, .88f}, {.045f, .10f}, Y * -s, white, rubber, glass, glassPart, s > 0);
            auto seam = [&](std::vector<Vec2> pts) {
                std::vector<Vec3> path;
                for (Vec2 q : pts) {
                    Vec3 c = plan(q.y);
                    path.push_back(cabSide(s, (q.x - c.x) / (c.y * corner), q.y) + Y * (s * .0008f));
                }
                a.tube(path, 0, .0035f, ink, 6);
            };
            std::vector<Vec2> shut;
            for (int i = 0; i <= 12; i++) shut.push_back({3.36f, lerpf(eave - .03f, .90f, i / 12.f)});
            seam(shut);
            shut.clear();
            for (int i = 0; i <= 14; i++) shut.push_back({lerpf(4.83f, 4.72f, smoothstep(1.4f, 2.2f, lerpf(.64f, 2.2f, i / 14.f))), lerpf(.64f, eave - .03f, i / 14.f)});
            seam(shut);
            auto f = a.in(at({3.56f, s * (half + .010f), 1.27f}));
            f.box({}, {.17f, .028f, .038f}, black, .010f);
            a.tube({{3.30f, s * (half - .01f), 1.18f}, {3.30f, s * (half + .06f), 1.22f}, {3.30f, s * (half + .02f), 2.05f}, {3.30f, s * (half - .07f), 2.10f}}, .05f, .014f, black, 10);
            for (float z : {.42f, .66f}) {
                a.box({4.98f, s * (half - .09f), z}, {.52f, .25f, .035f}, plank, .008f);
                if (z > .5f) a.box({4.98f, s * (half - .02f), z + .09f}, {.52f, .03f, .13f}, ink, .01f);
            }
            // Mirror cluster.
            Vec3 m = cabSide(s, .90f, 2.10f), low = cabSide(s, .93f, 1.50f);
            a.tube({m, m + Vec3{.13f, s * .20f, .02f}, low + Vec3{.10f, s * .22f, -.02f}, low}, .06f, .012f, black, 10);
            a.box(m + Vec3{.10f, s * .21f, -.21f}, {.09f, .20f, .36f}, black, .03f);
            a.box(m + Vec3{.052f, s * .21f, -.21f}, {.004f, .17f, .32f}, chrome, .001f);
            a.box(low + Vec3{.07f, s * .23f, .04f}, {.08f, .18f, .17f}, black, .03f);
            auto l = a.as(lamps).in(facing(Y * s, {5.02f, s * half, 1.12f}));
            l.plate({panel(-.05f, -.022f, .05f, .022f, .015f)}, .016f, amber);
        }
        auto front1 = [&](float u, float v) { return cabEnd(1, 2 * u - 1, lerpf(belt, eave, v)); };
        a.glazed(front1, {.035f, .02f}, {.965f, .86f}, {.04f, .10f}, {-.95f, 0, -.3f}, white, rubber, glass, glassPart);
        a.patch(40, 20, white, [&](float u, float v) { return cabEnd(1, 2 * u - 1, lerpf(skirt, belt, v)); });
        a.patch(40, 36, white, [&](float u, float v) { return cabEnd(-1, 2 * u - 1, lerpf(skirt, eave, v)); }, true);
        for (float y : {-.62f, .02f, .60f}) {
            Vec3 pivot = front1(.5f + .5f * y, .0f) + Vec3{.02f, 0, -.02f}, mid = front1(.5f + .5f * (y + .20f), .42f) + X * .02f;
            Vec3 lo = front1(.5f + .5f * (y + .17f), .10f) + X * .014f, hi = front1(.5f + .5f * (y + .23f), .76f) + X * .014f;
            a.rod(pivot - X * .03f, pivot + X * .01f, .018f, black, 14);
            a.tube({pivot, mid}, 0, .007f, black, 8);
            a.strut(lo, hi, X, .013f, .011f, rubber);
        }
        constexpr Vec2 crown[]{{.985f, -.015f}, {1.018f, -.015f}, {1.026f, .004f}, {1.022f, .05f}, {.985f, .088f}, {.90f, .108f}, {.5f, .125f}, {0, .13f}};
        Vec3 top = plan(eave);
        a.patch(96, 7, white, [&](float u, float v) {
            Vec2 c = crown[std::lround(v * 7)];
            float t = kTwoPi * (u == 1 ? 0 : u);
            auto power = [&](float q) { return std::copysign(std::pow(std::abs(q), 2 / squareness), q); };
            return Vec3{top.x + top.y * c.x * power(std::cos(t)), top.z * c.x * power(std::sin(t)), eave + c.y};
        });
        for (float s : sides) {
            a.rod({3.62f, s * .82f, eave + .10f}, {3.62f, s * .82f, eave + .14f}, .10f, black, 28);
            a.as(lamps).beacon({3.62f, s * .82f, eave + .155f}, .072f, black, chrome, amber);
        }
        a.box({4.16f, 0, eave + .135f}, {.62f, .66f, .06f}, white, .022f);
        a.box({4.16f, 0, eave + .166f}, {.44f, .46f, .010f}, dark, .003f);
        for (int i = 0; i < 9; i++) a.box({3.98f + .045f * i, 0, eave + .172f}, {.012f, .46f, .010f}, black, .002f);
        a.as(signs).letters("JET A-1", .15f, red, [&](float x, float y) {
            float z = 1.13f + y;
            Vec3 c = plan(z);
            return cabEnd(1, x / (c.z * corner), z) + X * .0015f;
        });

        // Grille, wraparound bumper and lamp clusters.
        for (int i = 0; i < 5; i++) {
            float z = .83f + .048f * i;
            a.patch(28, 3, i == 4 ? ink : black, [&](float u, float v) {
                float y = lerpf(-.62f, .62f, u), h = z + .034f * (v - .5f);
                Vec3 c = plan(h);
                return cabEnd(1, y / (c.z * corner), h) + X * (.004f + .010f * std::sin(kPi * v));
            });
        }
        Outline nose = rounded({{4.70f, -1.255f, 0}, {5.40f, -1.255f, .14f}, {5.53f, -.95f, .3f}, {5.53f, .95f, .3f}, {5.40f, 1.255f, .14f}, {4.70f, 1.255f, 0}, {4.70f, 1.16f, 0}, {5.2f, 1.16f, .08f}, {5.2f, -1.16f, .08f}, {4.70f, -1.16f, 0}}, 8);
        a.in(at(Z * .37f)).plate({nose}, .36f, white, .03f);
        a.in(at(Z * .50f)).plate({[&] {
            Outline o = nose;
            for (auto& p : o) p = {4.70f + (p.x - 4.70f) * 1.008f, p.y * 1.006f};
            return o;
        }()}, .07f, rubber, .012f);
        for (float s : sides) {
            auto l = a.as(lamps).in(facing(X, {5.525f, s * .80f, .64f}));
            l.plate({panel(-.21f, -.062f, .21f, .062f, .03f)}, .012f, ink);
            for (float dx : {-.11f, .02f}) {
                l.in(at({s * dx, 0, .006f})).lathe({{.052f, .006f}, {.049f, .012f}, {.040f, .007f}, {.015f, .001f}, {0, 0}}, chrome, 30);
                l.in(at({s * dx, 0, .006f})).lathe({{.050f, .008f}, {.036f, .016f}, {0, .019f}}, clear, 30, true);
            }
            l.box({s * .145f, 0, .013f}, {.085f, .085f, .012f}, amber, .005f);
        }
        for (float y : {-.55f, .55f}) a.tube({{5.50f, y - .05f, .43f}, {5.58f, y - .05f, .43f}, {5.58f, y + .05f, .43f}, {5.50f, y + .05f, .43f}}, .03f, .012f, scarlet, 10);

        auto b = piece("Cab interior", interior);
        b.box({4.33f, 0, .98f}, {2.10f, 2.24f, .05f}, black);
        b.box({5.02f, 0, 1.27f}, {.42f, 2.16f, .26f}, dark, .07f);
        for (float y : {.62f, -.62f}) {
            auto seat = b.in(at({4.08f, y, 1.40f}));
            seat.box({0, 0, -.22f}, {.42f, .42f, .24f}, black, .03f);
            seat.box({.03f, 0, -.05f}, {.52f, .52f, .15f}, cloth, .05f);
            auto rest = seat.in(at({-.22f, 0, 0}) * Mat4::rotation_y(-.16f));
            rest.box({0, 0, .26f}, {.13f, .50f, .56f}, cloth, .05f);
            rest.box({0, 0, .62f}, {.09f, .28f, .16f}, cloth, .04f);
        }
        auto column = b.in(at({4.70f, .62f, 1.50f}) * Mat4::rotation_y(-.85f));
        column.rod({0, 0, -.30f}, {}, .028f, black);
        column.ring({}, .215f, .015f, cloth);
        for (int i = 0; i < 4; i++) column.rod({}, {.21f * std::cos(kHalfPi * i + .78f), .21f * std::sin(kHalfPi * i + .78f), 0}, .011f, black, 8);
        b.box({4.35f, 0, 1.12f}, {.9f, .42f, .24f}, dark, .06f);
    }

    // --- Chassis -----------------------------------------------------------------------------
    void frameRails() {
        auto a = piece("Ladder frame", chassis);
        for (float s : sides) {
            a.in(elevation(s * .43f + .04f)).plate({rounded({{-5.30f, .86f, 0}, {5.25f, .80f, 0}, {5.25f, .96f, 0}, {3.0f, 1.06f, 0}, {-5.30f, 1.06f, 0}})}, .08f, black);
            for (float x : {-4.6f, -2.7f, -.8f, 1.2f, 2.6f}) a.in(cross_section(x)).plate({rounded({{s > 0 ? .43f : -.86f, 1.05f, 0}, {s > 0 ? .86f : -.43f, 1.05f, 0}, {s > 0 ? .86f : -.43f, 1.52f, 0}, {s > 0 ? .43f : -.86f, 1.32f, 0}})}, .02f, black);
        }
        for (float x : {-5.0f, -3.9f, -1.4f, .2f, 1.8f, 3.3f}) a.box({x, 0, .95f}, {.10f, .84f, .14f}, black);
        a.box({-.4f, 0, 1.20f}, {6.4f, .96f, .16f}, black, .02f);
        for (float x : {-2.10f, -3.40f}) {
            a.rod({x, -.98f, axle}, {x, .98f, axle}, .075f, black, 20);
            a.in(at({x, 0, axle})).box({}, {.34f, .36f, .36f}, black, .10f);
        }
        a.rod({front, -1.0f, axle}, {front, 1.0f, axle}, .06f, black, 16);
        a.rod({-2.1f, 0, .60f}, {2.9f, 0, .78f}, .055f, steel, 18);
        // Tandem mudguards with stays.
        for (float s : sides) {
            for (float hub : {-2.10f, -3.40f}) {
                float r = tire + .075f;
                a.patch(26, 3, black, [&](float u, float v) {
                    float t = lerpf(.17f, .83f, u) * kPi;
                    return Vec3{hub - r * std::cos(t), s * lerpf(.56f, 1.235f, v), axle + r * std::sin(t)};
                }, s < 0);
                std::vector<Vec3> lip;
                for (int i = 0; i <= 26; i++) {
                    float t = lerpf(.17f, .83f, i / 26.f) * kPi;
                    lip.push_back({hub - r * std::cos(t), s * 1.235f, axle + r * std::sin(t)});
                }
                a.tube(lip, 0, .013f, black, 8);
            }
            a.box({-4.03f, s * .92f, .50f}, {.012f, .60f, .50f}, rubber, .002f);
        }
    }

    // --- Tank --------------------------------------------------------------------------------
    // Section angle runs from the crown (0) down each flank to the keel (+-pi).
    Vec3 barrel(float x, float t, float swell = 0) const {
        constexpr float e = 2 / 2.45f;
        auto power = [&](float q) { return std::copysign(std::pow(std::abs(q), e), q); };
        return {x, (tankA + swell) * power(std::sin(t)), tankZ + (tankB + swell) * power(std::cos(t))};
    }
    // Point on a flank by height, for lettering and livery bands.
    Vec3 flank(float s, float x, float z, float swell) const {
        float q = std::pow(std::abs(z - tankZ) / (tankB + swell), 2.45f);
        return {x, s * (tankA + swell) * std::pow(std::max(0.f, 1 - q), 1 / 2.45f), z};
    }

    // Rolled baffle seams stand proud; applied film follows them.
    static float seam(float x) {
        float d = 1;
        for (float s : {-3.70f, -2.45f, -1.15f, .15f, 1.45f, 2.86f}) d = std::min(d, std::abs(x - s));
        return d < .0225f ? .0015f + .006f * std::cos(kPi * d / .045f) : 0;
    }
    void vessel() {
        auto a = piece("Tank shell", tank);
        a.patch(112, 48, shell, [&](float u, float v) { return barrel(lerpf(tankRear, tankNose, v), kTwoPi * (u == 1 ? 0 : u)); }, true);
        for (float s : sides) {
            float x0 = s > 0 ? tankNose : tankRear;
            // Knuckle then shallow dish.
            a.patch(112, 14, shell, [&](float u, float v) {
                float k = 1 - v * v * .98f - .02f * v;
                Vec3 p = barrel(x0, kTwoPi * (u == 1 ? 0 : u));
                float bulge = .19f * std::pow(1 - std::pow(k, 4.f), .55f);
                return Vec3{x0 + s * bulge, p.y * k, tankZ + (p.z - tankZ) * k};
            }, s > 0);
        }
        for (float x : {-3.70f, -2.45f, -1.15f, .15f, 1.45f, 2.86f})
            a.patch(112, 4, x < -3.6f || x > 2.8f ? steel : shell, [&](float u, float v) {
                float at = x + .0449f * (v - .5f);
                return barrel(at, kTwoPi * (u == 1 ? 0 : u), seam(at));
            }, true);
        auto b = a.as(signs);
        for (float s : sides) {
            b.patch(570, 6, red, [&](float u, float v) {
                float x = lerpf(-3.63f, 2.79f, u);
                return flank(s, x, lerpf(1.80f, 2.24f, v), .0025f + seam(x));
            }, s > 0);
            auto print = [&](const char* text, float height, float x, float z, Mat mat, float lift) {
                b.letters(text, height, mat, [&](float dx, float dy) { return flank(s, x - s * dx, z + dy, lift + seam(x - s * dx)); });
            };
            print("JET A-1", .27f, .80f, 1.885f, sign, .0042f);
            print("FLAMMABLE", .20f, -2.30f, 1.92f, sign, .0042f);
            print("NO SMOKING WITHIN 15 M", .062f, -.55f, 1.66f, ink, .0022f);
            // Class 3 placard.
            Vec3 c = flank(s, 2.30f, 1.60f, .004f);
            auto card = b.in(facing(Y * s, c + Y * (s * .008f)) * Mat4::rotation_x(-.30f) * Mat4::rotation_z(kPi / 4));
            card.plate({panel(-.125f, -.125f, .125f, .125f, .012f)}, .004f, sign, .001f);
            card.in(at(Z * .001f)).plate({panel(-.115f, -.115f, .115f, .115f, .010f)}, .004f, red, .001f);
            auto text = card.in(Mat4::rotation_z(-kPi / 4));
            text.flat({{-.085f, -.032f}, {.085f, -.032f}, {.085f, .032f}, {-.085f, .032f}}, .0058f, sign);
            text.letters("1863", .042f, ink, [](float x, float y) { return Vec3{x, y - .021f, .0066f}; });
            text.letters("3", .036f, sign, [](float x, float y) { return Vec3{x, y - .118f, .0062f}; });
        }
    }

    void tankTop() {
        auto a = piece("Tank-top equipment", rails);
        float crest = tankZ + tankB;
        a.box({-.42f, 0, crest + .012f}, {5.9f, .78f, .022f}, plank, .004f);
        for (int i = 0; i < 40; i++) a.box({-3.25f + .147f * i, 0, crest + .025f}, {.012f, .74f, .008f}, plank, .002f);
        for (float s : sides) {
            a.box({-.42f, s * .47f, crest - .005f}, {6.0f, .022f, .15f}, shell, .006f);
            // Folding guard rail.
            constexpr float top = 3.18f;
            a.tube({{2.62f, s * .56f, crest - .04f}, {2.62f, s * .56f, top}, {-3.42f, s * .56f, top}, {-3.42f, s * .56f, crest - .04f}}, .12f, .019f, yellow, 12);
            a.rod({2.62f, s * .56f, 2.95f}, {-3.42f, s * .56f, 2.95f}, .014f, yellow, 10);
            for (float x : {-2.21f, -1.0f, .21f, 1.42f}) {
                a.rod({x, s * .56f, crest - .06f}, {x, s * .56f, top}, .017f, yellow, 12);
                a.box({x, s * .56f, crest + .0f}, {.09f, .05f, .12f}, steel, .006f);
            }
        }
        for (float s : sides) a.box({s > 0 ? 2.57f : -3.41f, 0, crest - .005f}, {.022f, .94f, .15f}, shell, .006f);
        // Manway domes with swing bolts, vents and dip points.
        for (float x : {-2.80f, -1.50f, -.20f, 1.10f, 2.15f}) {
            auto f = a.in(at({x, 0, crest + .02f}));
            f.lathe({{.275f, 0}, {.275f, .055f}, {.255f, .062f}, {.255f, .075f}, {.235f, .098f}, {.13f, .118f}, {0, .122f}}, shell, 48);
            f.lathe({{.283f, .036f}, {.290f, .042f}, {.290f, .058f}, {.283f, .064f}}, steel, 48);
            for (int i = 0; i < 6; i++) {
                auto g = f.in(Mat4::rotation_z(kTwoPi * i / 6 + .3f));
                g.box({.283f, 0, .060f}, {.05f, .035f, .05f}, steel, .006f);
                g.rod({.293f, 0, .03f}, {.293f, 0, .105f}, .008f, steel, 10);
                g.rod({.293f, 0, .09f}, {.293f, 0, .108f}, .017f, brass, 6);
            }
            f.tube({{.10f, -.07f, .11f}, {.10f, -.07f, .16f}, {.10f, .07f, .16f}, {.10f, .07f, .11f}}, .03f, .008f, black, 8);
            f.in(at({.44f, .20f, 0})).lathe({{.045f, 0}, {.045f, .08f}, {.075f, .085f}, {.075f, .12f}, {.05f, .14f}, {0, .145f}}, steel, 24);
            f.rod({.44f, -.18f, 0}, {.44f, -.18f, .06f}, .032f, brass, 20);
        }
        // Vapour header down the front bulkhead.
        a.tube({{2.45f, -.34f, crest + .06f}, {2.98f, -.34f, crest + .06f}, {3.12f, -.34f, crest - .15f}, {3.12f, -.34f, 1.1f}}, .12f, .038f, steel, 16);
        for (float y : {.18f, .56f}) a.rod({3.13f, y, 1.05f}, {3.13f, y, 2.85f}, .017f, steel, 10);
        for (int i = 0; i < 6; i++) a.rod({3.13f, .18f, 1.2f + .28f * i}, {3.13f, .56f, 1.2f + .28f * i}, .013f, steel, 8);
    }

    // --- Pumping, metering and hoses ---------------------------------------------------------
    // Sheet-metal locker open towards +-Y.
    void locker(Shop a, float s, float x0, float x1, float z0, float z1, float depth, bool doors, bool louvre = false) {
        float y0 = half - depth, cx = .5f * (x0 + x1), cz = .5f * (z0 + z1), w = x1 - x0, h = z1 - z0;
        a.box({cx, s * (y0 + .01f), cz}, {w, .02f, h}, dark, .002f);
        for (float x : {x0 + .012f, x1 - .012f}) a.box({x, s * (y0 + depth / 2), cz}, {.024f, depth, h}, white, .005f);
        for (float z : {z0 + .012f, z1 - .012f}) a.box({cx, s * (y0 + depth / 2), z}, {w, depth, .024f}, white, .005f);
        if (!doors) return;
        auto f = a.in(facing(Y * s, {cx, s * (half - .012f), cz}));
        int n = w > .8f ? 2 : 1;
        for (int i = 0; i < n; i++) {
            float l = -w / 2 + w * i / n + .012f, r = -w / 2 + w * (i + 1) / n - .012f;
            std::vector<Outline> sheet{panel(l, -h / 2 + .014f, r, h / 2 - .014f, .022f)};
            if (louvre) sheet.push_back(panel(l + .09f, -h * .28f, r - .09f, h * .22f, .012f));
            f.plate(sheet, .016f, white, .005f);
            if (louvre)
                for (float y = -h * .27f; y < h * .21f; y += .034f) f.in(at({.5f * (l + r), y, .006f}) * Mat4::rotation_x(.7f)).box({}, {r - l - .16f, .034f, .003f}, dark, .001f);
            float hand = i ? l + .06f : r - .06f;
            f.box({hand, 0, .017f}, {.055f, .13f, .008f}, black, .003f);
            f.box({hand, 0, .024f}, {.020f, .09f, .012f}, steel, .004f);
            for (float y : {-h * .34f, h * .34f}) f.rod({i ? r - .006f : l + .006f, y - .035f, .016f}, {i ? r - .006f : l + .006f, y + .035f, .016f}, .009f, steel, 10);
        }
    }

    // Layered winding on a powered drum, axis along X.
    void hoseReel(Shop a, Vec3 c, float length, float r, float hose) {
        for (float s : sides) {
            auto f = a.in(at(c + X * (s * length / 2)) * Mat4::rotation_y(kHalfPi));
            f.in(at(-Z * .006f)).plate({disc({}, r + .055f, r + .055f, 44), disc({0, .62f * r}, .05f, .035f, 12), disc({.54f * r, -.31f * r}, .05f, .035f, 12), disc({-.54f * r, -.31f * r}, .05f, .035f, 12)}, .012f, scarlet);
            f.ring({}, r + .055f, .010f, scarlet, 44, 8);
            f.rod(-Z * .03f, Z * .03f, .04f, steel, 20);
        }
        a.rod(c - X * (length / 2), c + X * (length / 2), r - 3.4f * hose, black, 32);
        Rng rng(seed.child("reel", uint64_t(std::lround(c.x * 100 + 900))));
        for (int layer = 0; layer < 2; layer++) {
            std::vector<Vec3> path;
            int loops = int((length - .03f) / (2.06f * hose)) - layer * 2;
            float rr = r - hose * (2.6f - 1.75f * layer), phase = rng.uniform() * kTwoPi;
            for (int i = 0; i <= loops * 28; i++) {
                float t = float(i) / 28, a0 = kTwoPi * t + phase;
                path.push_back(c + Vec3{-length / 2 + .02f + hose * (1 + layer) + 2.06f * hose * t, rr * std::cos(a0), rr * std::sin(a0)});
            }
            a.as(hoses).tube(path, 0, hose, hoseMat, 9);
        }
    }

    // Under-wing nozzle: bronze body, twin grips and bayonet collar. Axis along local +Z.
    void nozzle(Shop a) {
        a.lathe({{.030f, -.16f}, {.034f, -.10f}, {.052f, -.06f}, {.060f, 0}, {.074f, .01f}, {.080f, .05f}, {.074f, .085f}, {.055f, .088f}, {.045f, .06f}, {0, .058f}}, steel, 32, true);
        a.lathe({{.082f, .012f}, {.088f, .02f}, {.088f, .046f}, {.082f, .054f}}, brass, 32);
        for (float s : sides) a.tube({{s * .055f, 0, -.05f}, {s * .15f, 0, -.05f}, {s * .15f, 0, .035f}, {s * .078f, 0, .035f}}, .03f, .012f, scarlet, 10);
        a.rod({0, .06f, -.02f}, {0, .12f, -.02f}, .012f, black, 10);
    }

    void dial(Shop a, float r) {
        a.lathe({{r, 0}, {r, .035f}, {r * .93f, .040f}, {r * .90f, .030f}}, steel, 28);
        a.lathe({{r * .92f, .029f}, {0, .029f}}, sign, 28);
        for (int i = 0; i < 9; i++) {
            float t = deg_to_rad(225 - 33.75f * i);
            Vec3 d{std::cos(t), std::sin(t), 0};
            a.strut(d * (r * .70f) + Z * .0300f, d * (r * .86f) + Z * .0300f, Z, .003f, .0012f, ink, 0);
        }
        a.strut(Z * .032f, Vec3{-.45f * r, .52f * r, .032f}, Z, .004f, .002f, red, 0);
    }

    void sideModules() {
        auto a = piece("Side lockers", pump);
        for (float s : sides) {
            bool service = s > 0;
            locker(a, s, -1.42f, .20f, bayLo, bayHi, .66f, !service, true);
            locker(a, s, .23f, 1.62f, bayLo, bayHi, .66f, !service);
            locker(a, s, 1.65f, 2.86f, bayLo, bayHi, .66f, true);
            auto f = a.as(signs).in(facing(Y * s, {2.255f, s * (half + .0045f), .84f}));
            f.in(at({0, .19f, .0005f})).letters("FLAMMABLE", .065f, red, [](float x, float y) { return Vec3{x, y, 0}; });
            f.in(at({0, -.24f, 0})).hazard(1.12f, .10f, .13f, sign, red);
            a.box({.72f, s * (half + .008f), bayHi + .02f}, {4.30f, .05f, .035f}, steel, .008f);
            a.box({.72f, s * (half - .02f), bayLo - .025f}, {4.30f, .06f, .03f}, black, .008f);
            for (float x : {-1.3f, .2f, 1.64f, 2.8f}) a.as(lamps).box({x, s * (half + .036f), bayHi + .02f}, {.07f, .010f, .022f}, amber, .003f);
        }
        // Deadman hose reel.
        hoseReel(a, {.93f, .955f, .81f}, 1.12f, .265f, .027f);
        a.box({1.54f, .95f, .80f}, {.10f, .24f, .24f}, black, .02f);
        a.as(hoses).tube({{.75f, 1.19f, .72f}, {.70f, 1.235f, .62f}, {.52f, 1.25f, .52f}, {.30f, 1.26f, .60f}, {.08f, 1.27f, .84f}, {.03f, 1.27f, .92f}, {.03f, 1.20f, .92f}}, .10f, .027f, hoseMat, 12);

        // Metering bay: filter vessel, positive-displacement meter, manifold and controls.
        auto filter = a.in(at({-1.10f, .92f, .50f}));
        filter.lathe({{.155f, 0}, {.155f, .47f}, {.175f, .475f}, {.175f, .50f}, {.155f, .505f}, {.12f, .56f}, {0, .585f}}, white, 40);
        for (int i = 0; i < 12; i++) filter.rod({.166f * std::cos(i * kPi / 6), .166f * std::sin(i * kPi / 6), .47f}, {.166f * std::cos(i * kPi / 6), .166f * std::sin(i * kPi / 6), .515f}, .008f, steel, 6);
        a.as(signs).in(facing(Y, {-1.10f, 1.077f, .74f})).letters("FILTER", .034f, ink, [](float x, float y) { return Vec3{x, y, .001f - 3.2f * x * x}; });
        auto meter = a.in(facing(Y, {-.50f, .98f, .80f}));
        meter.box({0, -.06f, -.05f}, {.34f, .26f, .22f}, scarlet, .035f);
        meter.box({0, .16f, .02f}, {.30f, .17f, .16f}, dark, .02f);
        meter.box({0, .165f, .102f}, {.24f, .10f, .006f}, ink, .002f);
        meter.as(signs).letters("08417", .055f, sign, [](float x, float y) { return Vec3{x, .138f + y, .1062f}; });
        meter.rod({-.115f, -.06f, .06f}, {-.115f, -.06f, .085f}, .05f, scarlet, 24);
        meter.rod({.115f, -.06f, .06f}, {.115f, -.06f, .085f}, .05f, scarlet, 24);
        a.tube({{-.95f, .95f, .60f}, {-.72f, .95f, .60f}, {-.62f, .95f, .72f}}, .06f, .040f, steel, 16);
        a.tube({{-.34f, .95f, .74f}, {-.18f, .95f, .74f}, {-.18f, .95f, .58f}, {.14f, .95f, .58f}}, .06f, .040f, steel, 16);
        for (float x : {-.86f, -.28f, .06f}) {
            float z = x > 0 ? .58f : x > -.5f ? .74f : .60f;
            a.rod({x - .012f, .95f, z}, {x + .012f, .95f, z}, .068f, steel, 24);
            a.rod({x + .014f, .95f, z}, {x + .034f, .95f, z}, .068f, steel, 24);
        }
        a.rod({-.18f, .95f, .78f}, {-.18f, 1.06f, .80f}, .014f, steel, 12);
        a.in(at({-.18f, 1.075f, .80f}) * Mat4::rotation_x(-kHalfPi)).ring({}, .058f, .008f, scarlet, 28, 8);
        for (int i = 0; i < 3; i++) {
            auto g = a.in(facing(Y, {.10f - .13f * i, 1.02f, 1.02f}));
            g.rod(-Z * .10f, {}, .010f, steel, 10);
            dial(g, .050f);
        }
        auto grip = a.as(hoses).in(at({.03f, 1.05f, .92f}) * Mat4::rotation_x(kHalfPi));
        nozzle(grip);
        // Belly pipework out of the sump.
        for (float x : {-.95f, .3f}) a.tube({{x, 0, 1.24f}, {x, 0, .92f}, {x, .60f, .80f}}, .10f, .05f, steel, 16);
        // Extinguishers and bonding reel at the cab end.
        for (float s : sides) {
            auto e = a.in(at({3.03f, s * 1.10f, .58f}));
            e.lathe({{.072f, 0}, {.078f, .02f}, {.078f, .42f}, {.060f, .475f}, {.024f, .50f}, {.024f, .53f}, {0, .53f}}, scarlet, 28);
            e.box({0, 0, .545f}, {.05f, .05f, .03f}, brass, .006f);
            e.tube({{0, 0, .56f}, {.0f, s * .055f, .58f}, {0, s * .098f, .50f}, {0, s * .098f, .16f}}, .05f, .011f, black, 8);
            for (float z : {.10f, .36f}) e.lathe({{.081f, z}, {.081f, z + .022f}}, steel, 28);
        }
    }

    void rearModule() {
        auto a = piece("Rear pump cabinet", pump);
        constexpr float x0 = -5.36f, x1 = -4.08f, z0 = .50f, z1 = 1.52f;
        a.box({.5f * (x0 + x1), 0, 1.02f}, {x1 - x0 - .06f, 1.16f, z1 - z0 - .06f}, dark, .01f);
        for (float s : sides) {
            locker(a, s, x0, x1, z0, z1, .64f, s < 0, true);
            a.as(signs).in(facing(Y * s, {-4.72f, s * (half + .0045f), z1 - .075f})).hazard(1.20f, .085f, .12f, sign, red);
        }
        hoseReel(a, {-4.72f, .94f, 1.00f}, 1.04f, .33f, .034f);
        a.as(hoses).tube({{-4.95f, 1.24f, .90f}, {-5.05f, 1.29f, .74f}, {-4.86f, 1.30f, .56f}, {-4.55f, 1.30f, .56f}, {-4.32f, 1.28f, .72f}, {-4.27f, 1.24f, 1.02f}}, .14f, .034f, hoseMat, 14);
        nozzle(a.as(hoses).in(at({-4.27f, 1.24f, 1.12f}) * Mat4::rotation_x(-.35f)));

        // Rear face: roller shutter half raised over the manifold.
        auto f = a.in(facing(-X, {x0, 0, 0}));
        f.plate({panel(-1.22f, z0, 1.22f, z1, .03f), panel(-.86f, .70f, .86f, 1.40f, .02f)}, .02f, white, .006f);
        f.box({0, 1.05f, -.012f}, {1.72f, .70f, .01f}, dark, .001f);
        for (int i = 0; i < 6; i++) f.box({0, 1.375f - .042f * i, .004f}, {1.71f, .038f, .014f}, steel, .006f);
        for (float x : {-.55f, 0.f, .55f}) {
            f.rod({x, .92f, -.01f}, {x, .92f, .06f}, .075f, steel, 28);
            f.rod({x, .92f, .06f}, {x, .92f, .085f}, .092f, scarlet, 28);
            f.tube({{x - .06f, .92f, .09f}, {x - .06f, .92f, .11f}, {x + .06f, .92f, .11f}, {x + .06f, .92f, .09f}}, .015f, .008f, steel, 8);
            dial(f.in(at({x + .19f, 1.03f, .0f})), .055f);
        }
        a.box({x0 - .05f, 0, .43f}, {.10f, 2.42f, .13f}, black, .02f);
        f.as(signs).in(at({0, .43f, .105f})).hazard(1.30f, .11f, .15f, sign, red);
        f.as(signs).letters("JET A-1", .11f, red, [&](float x, float y) { return Vec3{x, .555f + y, .0215f}; });
        for (float s : sides) {
            auto l = f.as(lamps).in(at({s * .94f, .43f, .10f}));
            l.plate({panel(-.20f, -.05f, .20f, .05f, .02f)}, .014f, ink);
            int k = 0;
            for (float dx : {.12f, 0.f, -.12f}) l.in(at({s * dx, 0, .013f})).lathe({{.044f, 0}, {.044f, .008f}, {.032f, .013f}, {0, .014f}}, k == 0 ? ruby : k == 1 ? amber : clear, 28), k++;
        }
    }

    void platform() {
        auto a = piece("Scissor platform", lift);
        constexpr float x0 = -5.34f, x1 = -4.06f, base = 1.57f;
        float deck = lerpf(1.92f, 2.42f, saturate(params.get_float("platform_raise", .72f))), under = deck - .07f;
        a.box({.5f * (x0 + x1), 0, base - .005f}, {x1 - x0, 2.30f, .05f}, black, .008f);
        for (float s : sides) {
            float y = s * .86f;
            a.box({.5f * (x0 + x1), y, base + .035f}, {x1 - x0 - .06f, .07f, .05f}, black, .006f);
            a.box({.5f * (x0 + x1), y, under - .02f}, {x1 - x0 - .06f, .07f, .05f}, yellow, .006f);
            Vec3 p{x0 + .10f, y, base + .06f}, q{x1 - .12f, y, under - .04f};
            Vec3 r{x1 - .12f, y, base + .06f}, t{x0 + .10f, y, under - .04f};
            a.strut(p + Y * .022f, q + Y * .022f, Y, .075f, .030f, yellow);
            a.strut(r - Y * .022f, t - Y * .022f, Y, .075f, .030f, yellow);
            Vec3 pin = (p + q) * .5f;
            a.rod(pin - Y * .06f, pin + Y * .06f, .026f, steel, 18);
            for (Vec3 e : {p, q, r, t}) a.rod(e - Y * .055f, e + Y * .055f, .034f, steel, 18);
        }
        for (float y : {-.38f, .38f}) {
            Vec3 lo{x0 + .22f, y, base + .07f}, hi{x1 - .30f, y, under - .06f};
            a.rod(lo, lerp(lo, hi, .58f), .040f, black, 18);
            a.rod(lerp(lo, hi, .56f), hi, .024f, steel, 16);
        }
        a.rod({.5f * (x0 + x1), -.90f, .5f * (base + under) + .01f}, {.5f * (x0 + x1), .90f, .5f * (base + under) + .01f}, .022f, steel, 14);
        a.box({.5f * (x0 + x1), 0, deck - .035f}, {x1 - x0 + .06f, 2.36f, .07f}, yellow, .012f);
        a.box({.5f * (x0 + x1), 0, deck + .003f}, {x1 - x0 - .02f, 2.28f, .012f}, plank, .003f);
        for (int i = 0; i < 9; i++) a.box({x0 + .08f + .14f * i, 0, deck + .011f}, {.010f, 2.24f, .008f}, plank, .002f);
        // Guard rails with toe boards; the gate gap faces the tank walkway.
        float top = std::min(deck + .92f, 3.20f), mid = deck + .5f * (top - deck);
        for (float z : {top, mid}) a.tube({{x1, .36f, z}, {x1, 1.13f, z}, {x0, 1.13f, z}, {x0, -1.13f, z}, {x1, -1.13f, z}, {x1, -.36f, z}}, .09f, z == top ? .020f : .015f, yellow, 12);
        for (Vec2 p : {Vec2{x1, .36f}, {x1, 1.10f}, {-4.70f, 1.13f}, {x0, 1.10f}, {x0, 0}, {x0, -1.10f}, {-4.70f, -1.13f}, {x1, -1.10f}, {x1, -.36f}})
            a.rod({p.x, p.y, deck - .04f}, {p.x, p.y, top}, .018f, yellow, 12);
        for (float s : sides) a.box({.5f * (x0 + x1), s * 1.145f, deck + .06f}, {x1 - x0, .008f, .11f}, yellow, .002f);
        a.box({x0 - .012f, 0, deck + .06f}, {.008f, 2.26f, .11f}, yellow, .002f);
        std::vector<Vec3> chain;
        for (int i = 0; i <= 16; i++) chain.push_back({x1, lerpf(-.36f, .36f, i / 16.f), top - .02f - .10f * (1 - sq(i / 8.f - 1))});
        a.tube(chain, 0, .007f, steel, 6);
        a.box({x0 + .07f, .62f, top - .10f}, {.12f, .26f, .20f}, dark, .018f);
        for (int i = 0; i < 3; i++) a.rod({x0 + .13f, .54f + .08f * i, top - .09f}, {x0 + .15f, .54f + .08f * i, top - .09f}, .018f, i == 1 ? yellow : i ? black : scarlet, 16);
        // Pair of deck hoses hung over the forward rail down to the cabinet.
        for (float s : sides) {
            a.as(hoses).tube({{-4.35f, s * .70f, 1.56f}, {-4.22f, s * 1.18f, 1.72f}, {-4.24f, s * 1.24f, deck + .10f}, {-4.32f, s * 1.19f, top + .02f}, {-4.40f, s * 1.02f, top - .10f}, {-4.42f, s * .98f, deck + .46f}}, .14f, .033f, hoseMat, 14);
            nozzle(a.as(hoses).in(at({-4.42f, s * .98f, deck + .32f}) * Mat4::rotation_x(kPi)));
        }
        a.as(signs).in(facing(-X, {x0 - .017f, 0, deck + .02f})).letters("MAX 2 PERSONS", .06f, ink, [](float x, float y) { return Vec3{x, y + .012f, 0}; });
    }

    void running() {
        WheelMats m{rubber, tread, white, steel, black};
        InstanceGroup steer, drive;
        steer.prototype_index = wheel(out, "Steer wheel", {tire, .300f, .286f, sink, .035f, 10, 52}, m, tirePart, rimPart);
        drive.prototype_index = wheel(out, "Drive wheel", {tire, .272f, .286f, sink, .135f, 10, 46}, m, tirePart, rimPart);
        float lock = deg_to_rad(clampf(params.get_float("wheel_turn_deg", 3), -28, 28));
        for (float s : sides) {
            float flip = s < 0 ? kPi : 0;
            steer.add(at({front, s * 1.06f, axle}) * Mat4::rotation_z(lock + flip));
            for (float x : {-2.10f, -3.40f})
                for (float y : {1.085f, .765f}) drive.add(at({x, s * y, axle}) * Mat4::rotation_z(flip));
        }
        out.instances.push_back(std::move(steer));
        out.instances.push_back(std::move(drive));
    }

    void ramp() {
        spill = [this](Vec3 p) {
            float a = bell(length(Vec2{p.x - 4.3f, p.y}) / .5f), b = bell(length(Vec2{p.x + 5.55f, p.y - 1.55f}) / .42f), c = bell(length(Vec2{p.x + .2f, p.y - 1.55f}) / .30f);
            return .55f * wear * smoothstep(.25f, .6f, (a + b + c) * (.8f + .8f * fbm((p + drift) * 3.1f, 4)));
        };
        auto stain = [this](Vec3 p, Vec4 c) {
            Vec3 q = p + drift;
            float lane = 0;
            for (float y : {-1.02f, 1.02f}) lane += bell((p.y - y - .07f * std::sin(p.x * .4f)) / .19f);
            float scuff = .5f * wear * lane * saturate(.36f + .5f * fbm(q * Vec3{.7f, 6, 1}, 4));
            float drips = .25f * wear * smoothstep(.44f, .50f, gradient_noise(q * 5.3f));
            return mix4(c, {.040f, .036f, .031f, .055f}, saturate(1.3f * spill(p) + scuff + drips));
        };
        apron(ground, {-6.15f, 0, 6.15f}, {-2.45f, 2.45f}, .05f, stain);
        marking(ground, {-6.15f, 2.08f, 0}, {6.15f, 2.08f, 0}, .15f, {.45f, .035f, .02f, .5f}, stain);
        marking(ground, {-6.15f, -2.08f, 0}, {6.15f, -2.08f, 0}, .15f, {.45f, .035f, .02f, .5f}, stain);
        out.terrain_hint.preferred_camera_dist = 14;
        out.terrain_hint.preferred_target_z = 1.45f;
    }

    void build() {
        operatorCab();
        frameRails();
        vessel();
        tankTop();
        sideModules();
        rearModule();
        platform();
        running();
        ramp();
        complete(24500);
    }
};

bool generate(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out = {};
    out.asset_name = "aviation_fuel_bowser_truck";
    out.category = "vehicle.aviation";
    out.meshes.reserve(24);
    Bowser{{out, seed, env, params}}.build();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("aviation_fuel_bowser_truck", "vehicle.aviation",
                    "Three-axle Jet A-1 refueller with elliptical tank, metering bays, hose reels and scissor servicing platform",
                    generate)
