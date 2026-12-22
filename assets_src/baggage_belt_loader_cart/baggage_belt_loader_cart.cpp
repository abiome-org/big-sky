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

// Ramp crew at work: the belt loader stands at +Y, the baggage train at -Y, both nose towards +X.
struct RampTandem : Yard {
    static constexpr float loaderY = 1.72f, trainY = -1.30f;
    static constexpr float boomLength = 7.5f, beltHalf = .345f;

    PartId loader = out.register_part("Belt loader chassis", "vehicle.body");
    PartId boom = out.register_part("Conveyor boom", "vehicle.conveyor");
    PartId beltPart = out.register_part("Rubber conveyor belt", "vehicle.belt");
    PartId railsPart = out.register_part("Boom handrails", "vehicle.railing");
    PartId tractor = out.register_part("Baggage tow tractor", "vehicle.tractor");
    PartId cart = out.register_part("Baggage cart frame", "vehicle.trailer");
    PartId curtainPart = out.register_part("Cart curtains and roof", "vehicle.curtain");
    PartId controls = out.register_part("Seats and controls", "vehicle.interior");
    PartId lamps = out.register_part("Lamps and beacons", "vehicle.lamp");
    PartId tirePart = out.register_part("Industrial tires", "vehicle.tire");
    PartId rimPart = out.register_part("Steel wheels", "vehicle.wheel");
    PartId baggage = out.register_part("Passenger baggage", "object.luggage");
    PartId signs = out.register_part("Fleet markings", "vehicle.marking");
    PartId ground = out.register_part("Painted concrete apron", "ground.concrete");

    Mat white = enamel("gse_white_enamel", {.63f, .625f, .585f}, .63f), yellow = enamel("gse_yellow_enamel", {.62f, .265f, .005f}, .56f);
    Mat grey = enamel("cart_grey_enamel", {.16f, .17f, .175f}, .2f);
    Mat black = finish("chassis_black", {.014f, .014f, .015f}, .03f, .55f);
    Mat rubber = finish("moulded_rubber", {.021f, .021f, .021f}, .042f, .80f);
    Mat belt = finish("ribbed_belt_rubber", {.026f, .026f, .027f}, .045f, .72f);
    Mat tread = finish("scrubbed_tread", {.034f, .033f, .031f}, .052f, .88f);
    Mat steel = finish("worn_bright_steel", {.43f, .42f, .40f}, .47f, .36f, .92f);
    Mat chrome = finish("lamp_reflector", {.70f, .71f, .72f}, .72f, .12f, .97f);
    Mat cloth = finish("seat_vinyl", {.030f, .031f, .034f}, .08f, .58f);
    Mat ink = finish("marking_black", {.018f, .018f, .019f}, .035f, .5f), sign = finish("marking_white", {.66f, .66f, .63f}, .66f, .42f);
    Mat red = finish("marking_red", {.43f, .012f, .010f}, .46f, .40f, 0, .2f);
    Mat amber = lens("amber_dome", {.72f, .20f, .006f}, .5f), ruby = lens("red_lens", {.42f, .010f, .008f}, .45f), clear = lens("clear_lens", {.60f, .63f, .65f}, .6f);
    Mat pvc = finish("curtain_pvc", {.020f, .062f, .165f}, .31f, .46f, 0, .12f), canvas = finish("roof_tarpaulin", {.50f, .505f, .49f}, .56f, .62f);
    Mat hardshell = finish("suitcase_polycarbonate", Vec3(.5f), .48f, .36f, 0, .35f), weave = finish("suitcase_nylon", Vec3(.45f), .42f, .82f);

    void seat(Shop a) {
        a.box({0, 0, -.10f}, {.34f, .36f, .16f}, black, .02f);
        a.box({.02f, 0, .02f}, {.44f, .46f, .11f}, cloth, .04f);
        auto rest = a.in(at({-.20f, 0, .06f}) * Mat4::rotation_y(-.20f));
        rest.box({0, 0, .20f}, {.09f, .45f, .40f}, cloth, .035f);
        rest.box({-.055f, 0, .18f}, {.02f, .38f, .32f}, black, .008f);
        for (float s : sides) a.tube({{-.16f, s * .24f, 0}, {-.16f, s * .26f, .20f}, {.12f, s * .26f, .20f}}, .05f, .013f, black, 8);
    }
    void steering(Shop a, float r) {
        a.rod({0, 0, -.36f}, {}, .022f, black, 14);
        a.ring({}, r, .013f, cloth);
        for (int i = 0; i < 3; i++) a.rod({}, {r * std::cos(kTwoPi * i / 3), r * std::sin(kTwoPi * i / 3), 0}, .009f, steel, 8);
        a.rod({0, 0, -.01f}, {0, 0, .018f}, .038f, black, 20);
    }
    void headlamp(Shop f, float r) {
        f.lathe({{r * 1.22f, 0}, {r * 1.22f, .03f}, {r * 1.05f, .036f}, {r * .95f, .024f}, {r * .4f, .010f}, {0, .008f}}, chrome, 28);
        f.lathe({{r * 1.04f, .026f}, {r * .7f, .038f}, {0, .042f}}, clear, 28, true);
    }

    // --- Belt loader --------------------------------------------------------------------------
    static constexpr float loaderTire = .335f, loaderAxle = 1.18f, loaderHalf = .96f;
    Mat4 boomFrame() const {
        float raise = saturate(params.get_float("boom_raise", .55f));
        float pitch = deg_to_rad(lerpf(3, 19, raise));
        float tail = .66f;
        return at({-.49f * boomLength * std::cos(pitch), loaderY - .36f, tail}) * Mat4::rotation_y(-pitch);
    }

    void loaderChassis() {
        auto a = piece("Loader chassis", loader).in(at(Y * loaderY));
        float hub = loaderTire - .010f;
        // One sill plate per side with wheel openings; the operator bay is cut low on +Y.
        for (float s : sides) {
            std::vector<Vec3> side{{-1.80f, .30f, .02f}, {-1.72f, .22f, .02f}};
            for (float x : {-loaderAxle, loaderAxle}) {
                float r = .40f, a0 = 180 + rad_to_deg(std::asin((hub - .22f) / r));
                arch_points(side, {x, hub}, r, a0, 360 - a0, 16);
            }
            side.insert(side.end(), {{1.74f, .22f, .02f}, {1.82f, .30f, .02f}});
            if (s > 0)
                side.insert(side.end(), {{1.82f, .84f, .07f}, {.86f, .96f, .05f}, {.66f, .52f, .06f}, {-.12f, .52f, .04f}, {-.20f, .80f, .05f}, {-.62f, .84f, .05f}, {-.72f, .98f, .05f}, {-1.80f, .92f, .07f}});
            else
                side.insert(side.end(), {{1.82f, .74f, .06f}, {-1.80f, .74f, .06f}});
            a.in(elevation(s > 0 ? loaderHalf : -loaderHalf + .30f)).plate({rounded(side)}, s > 0 ? .84f : .30f, white, .018f);
        }
        a.in(elevation(.13f)).plate({rounded({{-1.80f, .30f, .02f}, {1.82f, .30f, .02f}, {1.82f, .70f, .05f}, {-1.80f, .70f, .05f}})}, .80f, white, .012f);
        a.box({0, 0, .26f}, {3.2f, 1.1f, .10f}, black, .02f);
        for (float x : {-loaderAxle, loaderAxle}) a.rod({x, -.78f, hub}, {x, .78f, hub}, .06f, black, 18);

        // Operator bay.
        a.box({.27f, .55f, .531f}, {.74f, .74f, .012f}, rubber, .003f);
        for (int i = 0; i < 8; i++) a.box({-.04f + .09f * i, .55f, .539f}, {.02f, .70f, .006f}, rubber, .002f);
        a.box({.80f, .55f, .90f}, {.17f, .70f, .22f}, black, .04f);
        a.box({.742f, .30f, .95f}, {.02f, .17f, .10f}, ink, .004f);
        for (int i = 0; i < 4; i++) a.rod({.73f, .72f + .05f * i, .93f}, {.70f, .72f + .05f * i, .93f}, .012f, i == 1 ? red : i == 2 ? yellow : steel, 12);
        auto k = a.as(controls);
        seat(k.in(at({-.33f, .54f, .92f})));
        steering(k.in(at({.56f, .54f, 1.10f}) * Mat4::rotation_y(-.62f)), .175f);
        for (float y : {.44f, .62f}) k.box({.62f, y, .60f}, {.03f, .08f, .11f}, black, .006f);
        for (int i = 0; i < 3; i++) {
            k.rod({.28f, .19f + .055f * i, .62f}, {.26f, .19f + .055f * i, .96f}, .007f, steel, 8);
            k.rod({.26f, .19f + .055f * i, .95f}, {.258f, .19f + .055f * i, 1.0f}, .017f, i ? black : red, 14);
        }
        a.box({.28f, .20f, .60f}, {.16f, .20f, .14f}, black, .015f);

        // Engine cover, vents and operator-side equipment.
        a.in(at({-1.25f, .54f, .945f}) * Mat4::rotation_y(-.045f)).plate({panel(-.46f, -.36f, .46f, .36f, .05f), panel(-.30f, -.22f, .20f, .22f, .02f)}, .018f, white, .006f);
        for (int i = 0; i < 11; i++) a.in(at({-1.52f + .044f * i, .54f, .957f}) * Mat4::rotation_y(-.7f)).box({}, {.034f, .44f, .003f}, black, .001f);
        a.box({-1.30f, .54f, .942f}, {.52f, .46f, .006f}, ink, .001f);
        a.tube({{-1.66f, .20f, .70f}, {-1.66f, .20f, 1.12f}, {-1.76f, .20f, 1.19f}}, .05f, .028f, mat_id(B::RustedSteel), 16);
        auto f = a.in(facing(Y, {0, loaderHalf, 0}));
        f.plate({panel(-.62f, .28f, -.02f, .47f, .02f)}, .008f, white, .003f);
        for (float x : {-.56f, -.08f}) f.rod({x, .375f, .008f}, {x, .375f, .013f}, .014f, steel, 14);
        f.as(signs).letters("BL 12", .13f, ink, [](float x, float y) { return Vec3{1.22f + x, .765f + y, .0012f}; });
        f.as(signs).in(at({-1.44f, .80f, .0006f})).hazard(.36f, .075f, .10f, sign, red);
        f.as(signs).in(at({-.32f, .375f, .0085f})).hazard(.40f, .10f, .10f, yellow, ink);
        a.tube({{.74f, loaderHalf - .04f, .94f}, {.72f, loaderHalf + .0f, 1.18f}, {1.04f, loaderHalf + .0f, 1.16f}, {1.10f, loaderHalf - .04f, .90f}}, .06f, .014f, yellow, 10);
        // Bumpers, lamps, tow points.
        for (float s : sides) {
            float x = s > 0 ? 1.82f : -1.80f;
            a.box({x + s * .045f, 0, .43f}, {.09f, 1.84f, .17f}, rubber, .03f);
            for (float y : {-.7f, -.25f, .25f, .7f}) a.rod({x + s * .088f, y, .43f}, {x + s * .094f, y, .43f}, .014f, steel, 6);
            for (float y : sides) {
                auto l = a.as(lamps).in(facing(X * s, {x, y * .78f, .615f}));
                if (s > 0)
                    headlamp(l, .062f);
                else
                    l.lathe({{.055f, 0}, {.055f, .012f}, {.04f, .020f}, {0, .022f}}, ruby, 28);
                a.as(lamps).in(facing(X * s, {x, y * .60f, .60f})).plate({panel(-.035f, -.025f, .035f, .025f, .01f)}, .018f, amber);
            }
            a.as(signs).in(facing(X * s, {x, 0, .60f}) * at(Z * .0006f)).hazard(.80f, .10f, .13f, s > 0 ? yellow : sign, s > 0 ? ink : red);
        }
        a.rod({-1.66f, .84f, .92f}, {-1.66f, .84f, 1.78f}, .016f, black, 12);
        a.as(lamps).beacon({-1.66f, .84f, 1.79f}, .055f, black, chrome, amber);
    }

    void conveyor() {
        Mat4 bf = boomFrame();
        auto a = piece("Conveyor boom", boom).in(bf);
        constexpr float L = boomLength, r = .068f, deckTop = .135f;
        // Pressed channel side frames with lightening holes.
        for (float s : sides) {
            std::vector<Outline> web{rounded({{.02f, -.10f, .05f}, {L - .02f, -.10f, .05f}, {L + .02f, .06f, .05f}, {L - .02f, .165f, .04f}, {.02f, .165f, .04f}, {-.02f, .04f, .05f}})};
            for (int i = 0; i < 14; i++)
                if (i < 2 || i > 4) web.push_back(disc({.62f + .48f * i, .012f}, .075f, .050f, 18)); // Lettered bay stays solid.
            a.in(elevation(s * .425f + .010f)).plate(web, .020f, white, .004f);
            for (float z : {-.095f, .158f}) a.box({L / 2, s * .405f, z}, {L - .10f, .055f, .010f}, white, .002f);
            a.box({L / 2, s * .374f, .172f}, {L - .20f, .055f, .016f}, steel, .004f);
            a.box({L / 2, s * .438f, .155f}, {L - .2f, .010f, .05f}, yellow, .002f);
            for (int i = 0; i < 9; i++) a.rod({.38f + .84f * i, s * .4355f, .10f}, {.38f + .84f * i, s * .4435f, .10f}, .011f, steel, 6);
        }
        a.box({L / 2, 0, .10f}, {L - .32f, .74f, .012f}, steel, .002f);
        for (int i = 0; i < 9; i++) a.box({.45f + .82f * i, 0, -.02f}, {.06f, .80f, .06f}, white, .006f);
        for (float x : {.06f, L - .06f}) {
            a.rod({x, -.415f, deckTop - r}, {x, .415f, deckTop - r}, r - .004f, steel, 28);
            for (float s : sides) a.box({x, s * .445f, deckTop - r}, {.12f, .03f, .10f}, black, .012f);
        }
        for (float s : sides) a.rod({s > 0 ? L + .055f : -.055f, -.44f, .02f}, {s > 0 ? L + .055f : -.055f, .44f, .02f}, .055f, rubber, 20);

        // Endless belt with moulded transverse ribs, tracked round both end drums.
        auto b = a.as(beltPart);
        float straight = L - .12f, half = straight + kPi * r, loop = 2 * half;
        auto track = [&](float q, float lift) { // Arc length along the outside, from the tail drum over the top.
            float rr = r + lift;
            q -= loop * std::floor(q / loop);
            if (q < straight) return Vec3{.06f + q, 0, deckTop + lift};
            q -= straight;
            if (q < kPi * r) return Vec3{L - .06f + rr * std::sin(q / r), 0, deckTop - r + rr * std::cos(q / r)};
            q -= kPi * r;
            if (q < straight) return Vec3{L - .06f - q, 0, deckTop - 2 * r - lift};
            q -= straight;
            return Vec3{.06f - rr * std::sin(q / r), 0, deckTop - r - rr * std::cos(q / r)};
        };
        b.patch(8, 420, belt, [&](float u, float v) { return track(v * loop, .006f) + Y * ((.5f - u) * 2 * beltHalf); });
        int ribs = int(loop / .075f);
        for (int i = 0; i < ribs; i++) {
            float q = loop * i / ribs;
            b.patch(12, 3, belt, [&](float u, float v) {
                float y = (.5f - u) * 2 * (beltHalf - .012f), chevron = .034f * std::abs(2 * u - 1);
                return track(q + chevron + .014f * (v - .5f), v == 0 || v == 1 ? .0058f : .0125f) + Y * y;
            });
        }
        // Lacing where the belt is joined.
        for (int i = 0; i < 26; i++) b.box(track(5.02f, .0085f) + Y * (-.32f + .0256f * i), {.045f, .013f, .004f}, steel, .001f);

        // Handrails: tall on the far side, folded low rail towards the operator.
        auto h = a.as(railsPart);
        h.tube({{.55f, -.45f, .02f}, {.55f, -.47f, 1.02f}, {L - .45f, -.47f, 1.02f}, {L - .45f, -.45f, .02f}}, .14f, .019f, yellow, 12);
        h.rod({.55f, -.466f, .56f}, {L - .45f, -.466f, .56f}, .014f, yellow, 10);
        for (int i = 1; i < 6; i++) {
            float x = .55f + (L - 1.0f) * i / 6;
            h.rod({x, -.45f, -.02f}, {x, -.47f, 1.02f}, .016f, yellow, 12);
            h.box({x, -.452f, .04f}, {.07f, .025f, .15f}, yellow, .005f);
        }
        h.tube({{3.95f, .45f, .04f}, {3.95f, .47f, .52f}, {L - .55f, .47f, .52f}, {L - .55f, .45f, .04f}}, .10f, .016f, yellow, 12);
        for (float x : {4.95f, 5.95f}) h.rod({x, .45f, .04f}, {x, .47f, .52f}, .014f, yellow, 10);
        for (float x : {.24f, L - .22f}) {
            a.box({x, .475f, .06f}, {.12f, .06f, .10f}, yellow, .010f);
            a.rod({x, .503f, .06f}, {x, .522f, .06f}, .020f, red, 16);
        }
        a.as(signs).in(facing(Y, {2.05f, .4358f, .045f})).letters("KEEP CLEAR", .085f, ink, [](float x, float y) { return Vec3{x, y - .055f, .0006f}; });

        // Lift links and rams carry the boom off the chassis.
        auto l = piece("Boom lift gear", boom);
        auto on = [&](float x, float y, float z) { return bf.transform_point({x, y, z}); };
        float cy = loaderY - .36f;
        for (float s : sides) {
            Vec3 tail = on(2.05f, s * .36f, -.10f), nose = on(5.35f, s * .36f, -.10f);
            l.strut({-1.45f, cy + s * .36f, .66f}, tail, Y, .09f, .035f, yellow);
            l.strut({.72f, cy + s * .36f, .66f}, nose, Y, .10f, .035f, yellow);
            for (Vec3 p : {tail, nose, Vec3{-1.45f, cy + s * .36f, .68f}, {.72f, cy + s * .36f, .68f}}) l.rod(p - Y * .05f, p + Y * .05f, .032f, steel, 18);
            Vec3 foot{-.10f, cy + s * .22f, .66f}, head = on(4.75f, s * .22f, -.08f);
            l.rod(foot, lerp(foot, head, .60f), .042f, black, 18);
            l.rod(lerp(foot, head, .58f), head, .024f, chrome, 16);
        }
        l.rod(on(5.35f, -.42f, -.10f), on(5.35f, .42f, -.10f), .025f, steel, 14);
        l.tube({{-.30f, cy + .05f, .68f}, {-.25f, cy + .05f, .86f}, on(4.2f, .05f, -.20f), on(4.4f, .05f, -.06f)}, .12f, .014f, rubber, 10);
    }

    // --- Tow tractor --------------------------------------------------------------------------
    static constexpr float tugX = 3.72f, tugTire = .30f, tugAxle = .82f, tugHalf = .64f;
    void towTractor() {
        auto a = piece("Baggage tractor", tractor).in(at({tugX, trainY, 0}));
        float hub = tugTire - .009f;
        std::vector<Vec3> side{{-1.24f, .26f, .02f}, {-1.18f, .18f, .02f}};
        for (float x : {-tugAxle, tugAxle}) {
            float r = .36f, a0 = 180 + rad_to_deg(std::asin((hub - .18f) / r));
            arch_points(side, {x, hub}, r, a0, 360 - a0, 16);
        }
        side.insert(side.end(), {{1.20f, .18f, .02f}, {1.30f, .30f, .03f}, {1.27f, .74f, .10f}, {.42f, .90f, .08f}, {.34f, .46f, .05f}, {-.28f, .46f, .04f}, {-.34f, .72f, .05f}, {-1.24f, .74f, .05f}});
        a.in(elevation(tugHalf)).plate({rounded(side)}, 2 * tugHalf, yellow, .030f);
        a.in(elevation(tugHalf - .26f)).plate({rounded({{-1.1f, .16f, 0}, {1.1f, .16f, 0}, {1.1f, .60f, 0}, {-1.1f, .60f, 0}})}, 2 * (tugHalf - .26f), black);
        a.box({.03f, 0, .475f}, {.58f, 1.18f, .016f}, rubber, .004f);
        // Bonnet pressing, dash and screen.
        a.in(at({.84f, 0, .826f}) * Mat4::rotation_y(.186f)).plate({panel(-.36f, -.50f, .38f, .50f, .06f)}, .016f, white, .006f);
        for (float s : sides) a.box({.50f, s * .30f, .880f}, {.10f, .04f, .02f}, black, .006f);
        a.box({.40f, 0, .86f}, {.14f, 1.16f, .16f}, black, .035f);
        a.in(at({.327f, .25f, .88f}) * Mat4::rotation_y(-.1f)).box({}, {.012f, .30f, .09f}, ink, .004f);
        auto k = a.as(controls);
        for (float s : sides) seat(k.in(at({-.52f, s * .29f, .86f})));
        steering(k.in(at({.20f, .29f, 1.03f}) * Mat4::rotation_y(-.62f)), .17f);
        a.tube({{-.86f, -.56f, .72f}, {-.90f, -.56f, 1.24f}, {-.90f, .56f, 1.24f}, {-.86f, .56f, .72f}}, .10f, .021f, black, 12);
        a.rod({-.90f, -.56f, 1.02f}, {-.90f, .56f, 1.02f}, .014f, black, 10);
        a.rod({-.94f, .48f, 1.22f}, {-.94f, .48f, 1.66f}, .013f, black, 10);
        a.as(lamps).beacon({-.94f, .48f, 1.67f}, .050f, black, chrome, amber);
        a.in(at({-1.05f, 0, .735f})).plate({panel(-.15f, -.50f, .15f, .50f, .03f)}, .008f, rubber, .002f);
        for (float s : sides) {
            float x = s > 0 ? 1.29f : -1.24f;
            a.box({x + s * .045f, 0, .36f}, {.10f, 1.26f, .15f}, rubber, .03f);
            for (float y : sides) {
                auto l = a.as(lamps).in(facing(X * s, {x - (s > 0 ? .012f : 0), y * .47f, .58f}));
                if (s > 0)
                    headlamp(l, .058f);
                else
                    l.plate({panel(-.055f, -.04f, .055f, .04f, .012f)}, .014f, ruby);
            }
            auto f = a.in(facing(Y * s, {0, s * tugHalf, 0}));
            f.as(signs).letters("GT 31", .085f, ink, [&](float x, float y) { return Vec3{-s * .86f + x, .688f + y, .0012f}; });
        }
        a.as(signs).in(facing(X, {1.29f, 0, .56f}) * at(Z * -.0040f)).hazard(.56f, .07f, .10f, sign, red);
        coupling(a, -1.33f, .36f);
    }

    // Stepped tow hook with drop pin.
    void coupling(Shop a, float x, float z) {
        for (float dz : {-.05f, .05f}) a.box({x - .02f, 0, z + dz}, {.16f, .12f, .018f}, black, .005f);
        a.rod({x - .055f, 0, z - .09f}, {x - .055f, 0, z + .13f}, .013f, steel, 14);
        a.ring({x - .055f, 0, z + .15f}, .022f, .005f, steel, 20, 8);
    }

    // --- Baggage carts ------------------------------------------------------------------------
    static constexpr float cartLong = 1.36f, cartHalf = .735f, cartDeck = .50f, cartRoof = 1.92f;
    std::array<float, 2> cartX{.52f, -3.10f};

    void cartFrame(int index) {
        auto a = piece("Baggage cart", cart).in(at({cartX[index], trainY, 0}));
        Mat trim = index ? white : grey;
        a.box({0, 0, cartDeck - .045f}, {2 * cartLong, 2 * cartHalf, .05f}, trim, .010f);
        a.box({0, 0, cartDeck - .010f}, {2 * cartLong - .06f, 2 * cartHalf - .06f, .02f}, steel, .003f);
        for (int i = 0; i < 24; i++) a.box({-1.28f + .111f * i, 0, cartDeck + .001f}, {.022f, 1.38f, .006f}, steel, .002f);
        for (float s : sides) a.box({0, s * .40f, cartDeck - .12f}, {2.5f, .07f, .12f}, black, .008f);
        a.box({0, 0, cartDeck - .05f}, {2 * cartLong + .05f, 2 * cartHalf + .05f, .035f}, rubber, .012f);
        for (float x : {-.92f, .92f}) {
            a.rod({x, -.62f, .205f}, {x, .62f, .205f}, .026f, steel, 14);
            for (float s : sides) a.strut({x, s * .40f, .205f}, {x, s * .40f, cartDeck - .10f}, X, .11f, .05f, black);
        }
        a.in(at({.92f, 0, cartDeck - .16f})).lathe({{.24f, -.02f}, {.24f, .02f}, {0, .02f}}, black, 32);
        // Drawbar with lunette, and the coupling for the next cart.
        for (float s : sides) a.strut({cartLong - .40f, s * .20f, .31f}, {cartLong + .42f, s * .03f, .355f}, Z, .055f, .04f, trim);
        a.rod({cartLong + .36f, 0, .357f}, {cartLong + .66f, 0, .36f}, .024f, trim, 16);
        a.ring({cartLong + .705f, 0, .36f}, .042f, .015f, steel, 28, 10);
        a.strut({cartLong + .30f, .055f, .37f}, {cartLong + .16f, .10f, .82f}, Y, .03f, .012f, yellow);
        coupling(a, -cartLong - .10f, .36f);
        a.box({-cartLong - .03f, 0, .36f}, {.10f, .16f, .15f}, black, .01f);
        // Posts, end mesh and roof bows.
        for (float x : sides) {
            for (float y : sides) {
                a.box({x * (cartLong - .03f), y * (cartHalf - .03f), .5f * (cartDeck + cartRoof)}, {.045f, .045f, cartRoof - cartDeck}, trim, .007f);
                a.as(lamps).in(facing(Y * y, {x * (cartLong - .12f), y * (cartHalf + .001f), cartDeck - .045f})).plate({panel(-.045f, -.014f, .045f, .014f, .004f)}, .006f, x > 0 ? amber : ruby);
            }
            for (float z : {cartDeck + .45f, cartRoof - .03f}) a.box({x * (cartLong - .03f), 0, z}, {.035f, 2 * cartHalf - .06f, .035f}, trim, .005f);
            for (int i = 1; i < 14; i++) a.rod({x * (cartLong - .03f), -.70f + .10f * i, cartDeck}, {x * (cartLong - .03f), -.70f + .10f * i, cartRoof - .03f}, .0045f, steel, 6);
            for (int i = 1; i < 14; i++) a.rod({x * (cartLong - .026f), -.70f, cartDeck + .098f * i}, {x * (cartLong - .026f), .70f, cartDeck + .098f * i}, .0045f, steel, 6);
        }
        for (float y : sides) a.box({0, y * (cartHalf - .03f), cartRoof - .02f}, {2 * cartLong - .06f, .04f, .04f}, trim, .006f);
        a.as(signs).in(facing(Y, {-.0f, cartHalf + .0255f, cartDeck - .05f})).letters(index ? "BC 208" : "BC 207", .024f, sign, [](float x, float y) { return Vec3{x, y - .012f, .0006f}; });
        for (float s : sides) a.rod({-cartLong + .10f, s * .705f, cartDeck + .62f}, {cartLong - .10f, s * .705f, cartDeck + .62f}, .009f, steel, 8);

        // Tarpaulin roof. The second cart has its cover rolled back over the bows for loading.
        auto t = a.as(curtainPart);
        auto crown = [&](float x, float y) {
            float sag = .012f * std::pow(std::sin(kPi * (x + cartLong) / .68f), 2.f);
            return cartRoof + .085f * (1 - sq(y / cartHalf)) - sag * (1 - sq(y / cartHalf)) + .006f * gradient_noise(Vec3{x * 3, y * 3, float(index)} + drift);
        };
        for (int i = 0; i <= 4; i++) {
            float x = -cartLong + .03f + (2 * cartLong - .06f) * i / 4;
            std::vector<Vec3> bow;
            for (int j = 0; j <= 14; j++) {
                float y = lerpf(-cartHalf + .03f, cartHalf - .03f, j / 14.f);
                bow.push_back({x, y, cartRoof - .012f + .085f * (1 - sq(y / cartHalf))});
            }
            a.tube(bow, 0, .012f, steel, 8);
        }
        float cover = index ? -.34f : cartLong + .02f;
        t.patch(index ? 34 : 80, 36, index ? canvas : pvc, [&](float u, float v) {
            float x = lerpf(-cartLong - .02f, cover, u), q = lerpf(-1.10f, 1.10f, v), y = clampf(q, -1, 1) * (cartHalf + .012f);
            float drop = std::max(0.f, std::abs(q) - 1) * 1.1f;
            return Vec3{x, y + std::copysign(.004f * std::sin(x * 21), q) * (drop > 0), crown(x, std::min(cartHalf, std::abs(y))) + .004f - drop * (1 + .10f * std::sin(x * 9.3f))};
        });
        if (index) {
            std::vector<Vec3> roll;
            for (int j = 0; j <= 20; j++) {
                float y = lerpf(-cartHalf, cartHalf, j / 20.f);
                roll.push_back({cover + .03f + .012f * std::sin(j * 1.7f), y, cartRoof + .045f + .085f * (1 - sq(y / cartHalf))});
            }
            t.tube(roll, 0, .062f, canvas, 16);
            for (float y : {-.45f, .05f, .5f}) t.in(at({cover + .03f, y, cartRoof + .045f + .085f * (1 - sq(y / cartHalf))}) * Mat4::rotation_x(kHalfPi) * at(-Z * .012f)).lathe({{.067f, 0}, {.067f, .024f}}, ink, 20);
        }
        // Side curtains: drawn across the far side, bunched at the posts on the working side.
        auto hang = [&](float s, float x0, float x1, float gather, float phase) {
            int n = int((x1 - x0) * 160);
            t.patch(n, 24, pvc, [&](float u, float v) {
                float x = lerpf(x0, x1, u), z = lerpf(cartDeck + .02f, cartRoof - .015f, v);
                float fold = gather * std::sin(kTwoPi * x / (.055f + .25f * (1 - gather / .035f) * (gather < .03f)) + phase + .7f * std::sin(z * 2.6f));
                float swing = .02f * (1 - v) * gradient_noise(Vec3{x * 1.4f, s, z} + drift);
                return Vec3{x, s * (cartHalf - .006f + swing + fold * (.45f + .55f * (1 - v))), z};
            }, s > 0);
        };
        Rng rng(seed.child("curtain", index));
        float p0 = rng.uniform() * 6, p1 = rng.uniform() * 6, w0 = rng.range(.24f, .40f), w1 = rng.range(.20f, .32f);
        hang(-1, -cartLong + .04f, cartLong - .04f, .012f, p0);
        hang(1, -cartLong + .02f, -cartLong + .02f + w0, .035f, p1);
        hang(1, cartLong - .02f - w1, cartLong - .02f, .035f, p0);
        for (float x : {-cartLong + .02f + .5f * w0, cartLong - .02f - .5f * w1}) t.box({x, cartHalf + .012f, 1.16f}, {.5f * (w0 + w1) + .04f, .055f, .035f}, ink, .01f);
    }

    // --- Baggage ------------------------------------------------------------------------------
    static constexpr Vec3 caseSize[]{{.70f, .47f, .27f}, {.76f, .51f, .30f}, {.56f, .37f, .23f}, {.66f, .44f, .29f}, {.70f, .34f, .32f}};
    std::array<uint32_t, 5> cases{};

    // Lying on its back: X along the case height (handle at +X), Y across, Z through the shell.
    void suitcases() {
        for (int k = 0; k < 5; k++) {
            Prototype proto;
            proto.name = "Suitcase " + std::to_string(k);
            Shop a{proto.meshes.emplace_back(), baggage};
            Vec3 h = caseSize[k] * .5f;
            if (k == 4) {
                // Soft duffel with webbing straps.
                a.patch(44, 26, weave, [&](float u, float v) {
                    float t = kTwoPi * (u == 1 ? 0 : u), q = 2 * v - 1, end = std::pow(std::max(0.f, 1 - std::pow(std::abs(q), 7.f)), .5f);
                    float slump = 1 + .05f * gradient_noise({std::cos(t) * 2, std::sin(t) * 2, q * 3});
                    return Vec3{h.x * q, h.y * end * slump * std::cos(t), std::max(-h.z, h.z * end * slump * 1.05f * std::sin(t))};
                }, true);
                for (float x : {-.15f, .15f}) {
                    std::vector<Vec3> strap;
                    for (int i = 0; i <= 20; i++) {
                        float t = kPi * i / 20;
                        strap.push_back({x, (h.y + .006f) * std::cos(t), (h.z + .006f) * std::sin(t) * 1.04f});
                    }
                    a.tube(strap, 0, .010f, ink, 6);
                }
                a.tube({{-.15f, .05f, h.z}, {-.10f, .02f, h.z + .06f}, {.10f, .02f, h.z + .06f}, {.15f, .05f, h.z}}, .06f, .010f, ink, 8);
            } else {
                Mat skin = k == 3 ? weave : hardshell;
                Outline body = panel(-h.x + .03f, -h.y, h.x, h.y, .07f);
                a.in(at(-Z * h.z)).plate({body}, 2 * h.z, skin, k == 3 ? .022f : .038f);
                // Zip parting line and moulded flutes on both shells.
                Outline zip = panel(-h.x + .027f, -h.y - .003f, h.x + .003f, h.y + .003f, .073f);
                a.in(at(-Z * .008f)).plate({zip}, .016f, ink, .003f);
                int flutes = k == 0 ? 7 : k == 1 ? 9 : 5;
                for (int i = 0; i < flutes; i++) {
                    float y = h.y * 1.62f * ((i + .5f) / flutes - .5f), w = h.y * 1.62f / flutes * .58f;
                    if (k == 3)
                        for (float z : {h.z}) a.box({.0f, y * .2f, z}, {2 * h.x * (.72f - .12f * (i % 3)), h.y * (1.5f - .22f * i), .012f}, skin, .005f);
                    else
                        for (float z : sides) a.box({.012f, y, z * h.z}, {2 * h.x - .15f, w, .014f}, skin, .006f);
                }
                for (float y : {-.075f, .075f}) a.rod({h.x - .02f, y, -h.z + .035f}, {h.x + .010f, y, -h.z + .035f}, .010f, steel, 10);
                a.box({h.x + .008f, 0, -h.z + .035f}, {.018f, .19f, .024f}, ink, .007f);
                a.tube({{h.x - .01f, -.085f, .03f}, {h.x + .028f, -.075f, .03f}, {h.x + .028f, .075f, .03f}, {h.x - .01f, .085f, .03f}}, .025f, .010f, ink, 8);
                a.tube({{-.085f, h.y - .01f, .03f}, {-.075f, h.y + .026f, .03f}, {.075f, h.y + .026f, .03f}, {.085f, h.y - .01f, .03f}}, .025f, .010f, ink, 8);
                for (float y : sides)
                    for (float z : sides) {
                        Vec3 c{-h.x + .005f, y * (h.y - .06f), z * (h.z - .045f)};
                        a.box(c + X * .022f, {.03f, .045f, .045f}, ink, .008f);
                        a.rod(c - Y * .012f, c + Y * .012f, .025f, rubber, 16);
                    }
                // Interline tag looped through the grab handle.
                a.strut({h.x + .02f, .05f, .035f}, {h.x - .06f, .11f, h.z + .010f}, Z, .035f, .0015f, sign, 0);
            }
            cases[k] = out.add_prototype(std::move(proto));
        }
    }

    void load() {
        constexpr Vec3 dyes[]{{.80f, .06f, .05f}, {.05f, .16f, .55f}, {.04f, .042f, .05f}, {1.1f, .62f, .03f}, {.05f, .40f, .34f}, {.62f, .64f, .66f},
                              {.36f, .05f, .26f}, {.95f, .26f, .04f}, {.10f, .38f, .10f}, {.14f, .13f, .125f}, {.75f, .30f, .38f}, {.12f, .36f, .62f}};
        std::array<InstanceGroup, 5> groups;
        Rng rng(seed.child("load"));
        int last = -1;
        auto place = [&](Mat4 xf, int kind) {
            int dye = rng.range_int(0, int(std::size(dyes)) - 1);
            if (dye == last) dye = (dye + 5) % int(std::size(dyes));
            last = dye;
            InstanceState st;
            float shade = rng.range(.85f, 1.1f);
            st.tint_scale = dyes[dye] * shade;
            st.nir_scale = clampf(.45f + .5f * luminance(dyes[dye]), .2f, 1.2f);
            groups[kind].add(xf, st);
        };
        for (int c = 0; c < 2; c++)
            for (int ix = 0; ix < 3; ix++)
                for (int iy = 0; iy < 2; iy++) {
                    float x = cartX[c] + (ix - 1) * .835f, y = trainY + (iy ? .335f : -.335f), z = cartDeck + .006f;
                    float limit = cartDeck + (c ? .92f : 1.02f) - .16f * float((ix + iy + c) % 3);
                    if ((ix * 2 + iy + c) % 5 == 1) {
                        // A row standing on edge, handles up.
                        float dx = -.27f;
                        for (int i = 0; i < 3; i++) {
                            int kind = rng.range_int(0, 3);
                            Vec3 s = caseSize[kind];
                            float lean = rng.range(-.03f, .03f);
                            if (dx + s.z > .43f) break;
                            place(at({x + dx + .5f * s.z - .10f, y, z + .5f * s.x + .018f}) * Mat4::rotation_z(lean) * Mat4::rotation_y(-kHalfPi), kind);
                            dx += s.z + .012f;
                        }
                        continue;
                    }
                    for (int layer = 0; layer < 5; layer++) {
                        int kind = rng.range_int(0, 4);
                        Vec3 s = caseSize[kind];
                        if (z + s.z > limit + .10f) break;
                        float yaw = rng.range(-.05f, .05f) + (rng.chance(.5f) ? kPi : 0), jx = rng.range(-.02f, .02f), jy = rng.range(-.02f, .02f);
                        place(at({x + jx, y + jy, z + .5f * s.z}) * Mat4::rotation_z(yaw), kind);
                        z += s.z + .008f;
                    }
                }
        Mat4 bf = boomFrame();
        float along = .95f;
        for (int kind : {1, 4, 0, 2, 3}) {
            float gap = rng.range(.28f, .62f), yaw = rng.range(-.16f, .16f), y = rng.range(-.04f, .04f);
            Vec3 s = caseSize[kind];
            place(bf * at({along + .5f * s.x, y, .150f + .5f * s.z}) * Mat4::rotation_z(yaw), kind);
            along += s.x + gap;
        }
        for (int k = 0; k < 5; k++) {
            groups[k].prototype_index = cases[k];
            if (groups[k].count()) out.instances.push_back(std::move(groups[k]));
        }
    }

    void running() {
        WheelMats m{rubber, tread, white, steel, black};
        auto axles = [&](const char* name, float r, float w, float rim, int lugs, Vec2 c, float base, float track, float steer) {
            InstanceGroup g;
            g.prototype_index = wheel(out, name, {r, w, rim, .010f, .030f, 5, lugs}, m, tirePart, rimPart);
            for (float x : sides)
                for (float y : sides) g.add(at({c.x + x * base, c.y + y * track, r - .010f}) * Mat4::rotation_z((x > 0 ? steer : 0) + (y < 0 ? kPi : 0)));
            return g;
        };
        out.instances.push_back(axles("Loader wheel", loaderTire, .200f, .190f, 34, {0, loaderY}, loaderAxle, .835f, .05f));
        out.instances.push_back(axles("Tractor wheel", tugTire, .175f, .165f, 32, {tugX, trainY}, tugAxle, .535f, -.06f));
        auto carts = axles("Cart wheel", .205f, .115f, .112f, 28, {cartX[0], trainY}, .92f, .62f, 0);
        for (int i = 0; i < 4; i++) carts.add(at(X * (cartX[1] - cartX[0])) * carts.transforms[i]);
        out.instances.push_back(std::move(carts));
    }

    void ramp() {
        spill = [this](Vec3 p) {
            float a = bell(length(Vec2{p.x + 1.2f, p.y - loaderY - .3f}) / .30f), b = bell(length(Vec2{p.x + 4.2f, p.y - 2.3f}) / .24f);
            return .5f * wear * smoothstep(.25f, .6f, (a + b) * (.8f + .8f * fbm((p + drift) * 3.1f, 4)));
        };
        auto stain = [this](Vec3 p, Vec4 c) {
            Vec3 q = p + drift;
            float lane = 0;
            for (float y : {trainY - .55f, trainY + .55f, loaderY - .83f, loaderY + .83f}) lane += bell((p.y - y - .06f * std::sin(p.x * .5f)) / .12f);
            lane += .8f * bell((std::abs(length(Vec2{p.x + 2.5f, p.y - 8.2f}) - 8.0f)) / .09f);
            float scuff = .5f * wear * lane * saturate(.34f + .5f * fbm(q * Vec3{.7f, 6, 1}, 4));
            float drips = .25f * wear * smoothstep(.44f, .50f, gradient_noise(q * 5.3f));
            return mix4(c, {.040f, .036f, .031f, .055f}, saturate(1.3f * spill(p) + scuff + drips));
        };
        apron(ground, {-5.35f, 0, 5.35f}, {-2.75f, .30f, 3.35f}, .05f, stain);
        Vec4 paint{.52f, .52f, .49f, .52f}, scarlet{.42f, .030f, .018f, .46f}, amberPaint{.55f, .30f, .02f, .5f};
        marking(ground, {-5.35f, -.12f, 0}, {5.35f, -.12f, 0}, .10f, paint, stain);
        marking(ground, {-5.35f, -2.42f, 0}, {5.35f, -2.42f, 0}, .10f, paint, stain);
        marking(ground, {-5.35f, 3.02f, 0}, {5.35f, 3.02f, 0}, .20f, scarlet, stain);
        marking(ground, {-5.1f, .52f, 0}, {-3.95f, 2.86f, 0}, .12f, amberPaint, stain);
        marking(ground, {-4.65f, .52f, 0}, {-3.50f, 2.86f, 0}, .12f, amberPaint, stain);
        out.terrain_hint.preferred_camera_dist = 13;
        out.terrain_hint.preferred_target_z = 1.0f;
    }

    void build() {
        loaderChassis();
        conveyor();
        towTractor();
        for (int i : {0, 1}) cartFrame(i);
        suitcases();
        load();
        running();
        ramp();
        complete(8600);
    }
};

bool generate(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out = {};
    out.asset_name = "baggage_belt_loader_cart";
    out.category = "vehicle.aviation";
    out.meshes.reserve(32);
    RampTandem{{out, seed, env, params}}.build();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("baggage_belt_loader_cart", "vehicle.aviation",
                    "Self-propelled belt loader beside a tow tractor and two curtain-sided carts loaded with suitcases on a painted apron",
                    generate)
