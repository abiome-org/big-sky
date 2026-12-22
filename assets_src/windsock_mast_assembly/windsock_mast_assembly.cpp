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

    // Mown airfield turf: instanced tiles of short blades over the terrain's own mossy ground cover.
    PartId turfPart = out.register_part("Mown airfield grass", "vegetation.grass");
    float growth = smoothstep(.08f, .3f, env.season) * (1 - .8f * smoothstep(.62f, .95f, env.season));
    float green = saturate((.30f + .55f * growth + .25f * env.moisture) * (1 - .9f * burn));
    // `cover(p)` gives the probability of turf at a ground point.
    template <class F> void turf(Vec2 lo, Vec2 hi, float perSquareMetre, F cover) {
        std::array<InstanceGroup, 5> tiles;
        for (int k = 0; k < 5; k++) {
            Prototype p;
            p.name = "Turf tile";
            CurveSet live, dry;
            live.material = mat_id(B::LiveGrass);
            dry.material = mat_id(B::DryGrass);
            live.part = dry.part = turfPart;
            Seed root = seed.child("turf", k);
            for (int i = 0; i < 800; i++) {
                Rng r(root.child("blade", i));
                Vec2 q = r.disk() * .42f;
                float height = r.range(.030f, .078f) * (1 - .5f * snow), heading = r.uniform() * kTwoPi, bend = r.range(.15f, .75f) * height;
                float width = r.range(.0012f, .0026f), tint = r.range(-.8f, .8f);
                Vec3 a{q.x, q.y, -.008f}, lean{bend * std::cos(heading), bend * std::sin(heading), 0};
                (r.chance(green) ? live : dry).add_strand({a, a + lean * .35f + Z * (.62f * height), a + lean + Z * height}, {width, width * .8f, .0004f}, tint);
            }
            for (auto* c : {&live, &dry})
                if (!c->empty()) p.curves.push_back(std::move(*c));
            tiles[k].prototype_index = out.add_prototype(std::move(p));
        }
        int count = int((hi.x - lo.x) * (hi.y - lo.y) * perSquareMetre);
        for (int i = 0; i < count; i++) {
            Rng r(seed.child("tile", i));
            float x = r.range(lo.x, hi.x), y = r.range(lo.y, hi.y), spin = r.uniform() * kTwoPi, size = r.range(.8f, 1.15f), rise = r.range(.75f, 1.2f);
            Vec3 p{x, y, 0};
            int kind = r.range_int(0, 4);
            // Tiles thin, shorten and cure towards the limit so they dissolve into the terrain cover.
            float lush = cover(p);
            if (!r.chance(lush)) continue;
            float patch = fbm(p * .55f + drift, 3);
            InstanceState st;
            st.tint_scale = lerp(Vec3{1.95f, 1.42f, 1.5f}, Vec3{1.5f, 1.22f, 1.2f}, lush) * Vec3{1 + .35f * patch, 1 + .12f * patch, 1 - .1f * patch};
            tiles[kind].add(at(p) * Mat4::rotation_z(spin) * Mat4::scale({size, size, rise * (.45f + .55f * lush) * (1 + .4f * patch)}), st);
        }
        for (auto& g : tiles)
            if (g.count()) out.instances.push_back(std::move(g));
        auto& hint = out.terrain_hint;
        hint.ground_material = hint.accent_material = mat_id(green > .3f ? B::MossLichen : B::SierraSoil);
        hint.slope_deg = hint.relief_amplitude = 0;
        hint.accent_radius = 9;
        hint.scatter_grass = snow < .4f;
        hint.grass_density = .8f;
    }
    // Exposed footing: sand-finished rather than the algae-prone builtin, which suits culverts.
    Mat castConcrete() {
        auto m = out.custom_materials.get(mat_id(B::CastConcrete));
        m.name = "airfield_footing_concrete";
        m.micro_detail = MicroDetailType::LimeMortar;
        m.reflectance = Spectrum12::from_rgb_and_nir({.262f, .248f, .215f}, .285f);
        m.weathering_tint = {.115f, .110f, .078f};
        m.bump_scale = 95;
        m.bump_strength = .2f;
        return out.custom_materials.register_material(m);
    }
    // Crushed-stone collar laid against foundations to keep the mower off.
    template <class F> void gravel(PartId part, Vec2 lo, Vec2 hi, int count, F cover) {
        std::array<InstanceGroup, 4> stones;
        for (int k = 0; k < 4; k++) {
            Prototype p;
            p.name = "Crushed stone";
            RockOptions o;
            o.subdivisions = 1;
            o.fracture_planes = 7;
            o.material = mat_id(k % 2 ? B::SierraGranite : B::GravelRoad);
            o.part = part;
            p.meshes.push_back(geom_ops::make_displaced_rock(seed.child("stone", k), Vec3(1), o));
            stones[k].prototype_index = out.add_prototype(std::move(p));
        }
        for (int i = 0; i < count; i++) {
            Rng r(seed.child("chip", i));
            float x = r.range(lo.x, hi.x), y = r.range(lo.y, hi.y), size = r.range(.011f, .027f), spin = r.uniform() * kTwoPi, flat = r.range(.55f, .85f), tone = r.range(.6f, 1.15f);
            int kind = r.range_int(0, 3);
            if (!r.chance(cover(Vec3{x, y, 0}))) continue;
            InstanceState st;
            st.tint_scale = Vec3(tone);
            stones[kind].add(at({x, y, .35f * size}) * Mat4::rotation_z(spin) * Mat4::scale({size, size * .8f, size * flat}), st);
        }
        for (auto& g : stones)
            if (g.count()) out.instances.push_back(std::move(g));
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

// Wind indicator at the centre of a segmented marker circle. The sock streams towards +X by default.
struct Windsock : Yard {
    static constexpr float pier = .22f, pivot = .52f;
    float height = clampf(params.get_float("height", 6), 4, 10), ringOuter = .5f * clampf(params.get_float("ring_diameter", 9), 5, 30);
    float knots = clampf(params.get_float("wind_kt", 13), 0, 30), heading = deg_to_rad(params.get_float("wind_deg", -7));
    static constexpr float ringWidth = .46f;

    PartId base = out.register_part("Concrete pier", "structure.foundation");
    PartId mastPart = out.register_part("Hinged tubular mast", "structure.mast");
    PartId swivel = out.register_part("Swivel and wire basket", "structure.swivel");
    PartId sock = out.register_part("Fabric windsock", "marker.windsock");
    PartId circle = out.register_part("Segmented marker circle", "marker.airfield");
    PartId light = out.register_part("Obstruction light", "light.obstruction");
    PartId electrical = out.register_part("Conduit and junction box", "utility.electrical");
    PartId stone = out.register_part("Crushed stone collar", "ground.gravel");

    Mat white = enamel("mast_white_enamel", {.66f, .655f, .62f}, .66f), orange = enamel("aviation_orange_enamel", {.62f, .105f, .010f}, .57f);
    Mat grey = enamel("junction_box_grey", {.30f, .315f, .32f}, .36f);
    Mat zinc = mat_id(B::GalvanizedSteel);
    Mat steel = finish("stainless_wire", {.46f, .455f, .44f}, .50f, .32f, .92f), black = finish("bearing_black", {.014f, .014f, .015f}, .03f, .55f);
    Mat ink = finish("marking_black", {.018f, .018f, .019f}, .035f, .5f), rope = finish("braided_halyard", {.42f, .40f, .34f}, .52f, .85f);
    Mat red = lens("obstruction_red_glass", {.46f, .008f, .006f}, .5f), chrome = finish("lamp_reflector", {.70f, .71f, .72f}, .72f, .12f, .97f);
    Mat concrete = castConcrete(), limewash = markerPaint(), cloth = fabric("windsock_orange_nylon", {.60f, .088f, .008f}), hem = fabric("windsock_webbing", {.47f, .062f, .008f});

    // Thin woven nylon: glows when the sun is behind it, chalks towards salmon with UV exposure.
    Mat fabric(const char* name, Vec3 rgb) {
        PhysicalMaterial m;
        rgb = lerp(rgb, {.56f, .20f, .075f}, .38f * wear);
        m.name = name;
        m.mat_class = MaterialClass::ThinFoliage;
        m.reflectance = Spectrum12::from_rgb_and_nir(rgb * (1 - .85f * burn), .60f);
        m.transmittance = Spectrum12::from_rgb_and_nir(rgb * .42f, .26f);
        m.weathering_tint = rgb * .62f;
        m.roughness = .78f;
        m.roughness_variation = .05f;
        m.bump_strength = 0;
        m.moisture_darkening = .3f;
        m.density_kg_m3 = 1140;
        m.combustibility = .7f;
        return out.custom_materials.register_material(m);
    }
    // Masonry paint lets the cast body ghost through where it has weathered.
    Mat markerPaint() {
        auto m = out.custom_materials.get(mat_id(B::LimeMortar));
        m.name = "white_marker_paint";
        m.reflectance = Spectrum12::from_rgb_and_nir({.66f, .655f, .62f}, .66f);
        m.weathering_tint = {.215f, .20f, .165f};
        m.roughness = .72f;
        m.bump_scale = 70;
        m.bump_strength = .13f;
        return out.custom_materials.register_material(m);
    }

    void markerCircle() {
        auto a = piece("Marker circle", circle);
        int count = std::max(12, int(std::lround(kTwoPi * (ringOuter - .5f * ringWidth) / 1.12f)));
        for (int i = 0; i < count; i++) {
            Rng r(seed.child("segment", i));
            float span = kTwoPi / count, gap = r.range(.030f, .055f) / ringOuter, sink = r.range(-.018f, .016f), tilt = r.range(-.012f, .012f), roll = r.range(-.014f, .014f);
            float slip = r.range(-.014f, .014f), tone = r.range(-.5f, .5f), mid = ringOuter - .5f * ringWidth;
            // Cast in local coordinates about the segment centre.
            auto shape = [&](float in, float grow) {
                std::vector<Vec3> p;
                float half = .5f * span - gap - in / ringOuter, r0 = ringOuter - ringWidth + in - grow, r1 = ringOuter - in + grow;
                for (int k = 0; k <= 10; k++) p.push_back({r1 * std::cos(lerpf(-half, half, k / 10.f)) - mid, r1 * std::sin(lerpf(-half, half, k / 10.f)), k == 0 || k == 10 ? .035f : 0});
                for (int k = 10; k >= 0; k--) p.push_back({r0 * std::cos(lerpf(-half, half, k / 10.f)) - mid, r0 * std::sin(lerpf(-half, half, k / 10.f)), k == 0 || k == 10 ? .035f : 0});
                return rounded(p, 4);
            };
            Mat4 place = Mat4::rotation_z(span * i) * at({mid + slip, 0, sink}) * Mat4::rotation_x(tilt) * Mat4::rotation_y(roll);
            size_t first = a.mesh.positions.size();
            auto f = a.in(place);
            f.in(at(-Z * .16f)).plate({shape(0, 0)}, .285f, limewash, .022f);
            for (size_t v = first; v < a.mesh.positions.size(); v++) a.mesh.attrs[v].color_jitter = .45f * tone;
            // Spalled arrises and paint losses expose the aggregate.
            int chips = int(r.range(1, 7) * wear + .5f);
            for (int c = 0; c < chips; c++) {
                float side = r.chance(.5f) ? 1.f : -1.f, u = r.range(-.44f, .44f) * span * mid, size = r.range(.018f, .062f), inset = r.range(.030f, .075f);
                float squash = r.range(.45f, .9f), turn0 = r.uniform() * kTwoPi;
                Outline blot;
                for (int k = 0; k < 11; k++) {
                    float t = kTwoPi * k / 11 + turn0, q = size * (.72f + .5f * value_noise({k * 1.7f, float(c), float(i)}));
                    blot.push_back({q * squash * std::cos(t), q * std::sin(t)});
                }
                if (signed_area(blot) < 0) std::reverse(blot.begin(), blot.end());
                float bend = mid - std::sqrt(std::max(0.f, sq(mid) - u * u));
                f.in(at({side * (.5f * ringWidth - inset) - bend, u, .1252f})).flat(blot, .0004f, concrete);
            }
        }
    }

    void pierAndHinge() {
        auto a = piece("Pier and hinge", base);
        a.in(at(-Z * .70f)).plate({panel(-.46f, -.46f, .46f, .46f, .05f)}, .70f + pier, concrete, .05f);
        a.in(at(Z * pier)).plate({panel(-.24f, -.20f, .24f, .20f, .02f)}, .018f, zinc, .004f);
        for (float x : sides)
            for (float y : sides) {
                Vec3 p{x * .195f, y * .155f, pier + .018f};
                a.rod(p, p + Z * .005f, .022f, zinc, 18);
                a.rod(p + Z * .005f, p + Z * .021f, .017f, zinc, 6);
                a.rod(p, p + Z * .052f, .010f, zinc, 12);
            }
        auto h = a.as(mastPart);
        // Twin cheeks: the mast folds about the upper bolt, the lower pin locks it upright.
        for (float s : sides) {
            h.in(elevation(s * .085f + .006f)).plate({rounded({{-.13f, pier + .018f, .01f}, {.13f, pier + .018f, .01f}, {.075f, pivot + .10f, .05f}, {-.075f, pivot + .10f, .05f}}), disc({0, pivot + .04f}, .013f, .013f, 16), disc({0, pier + .115f}, .011f, .011f, 16)}, .012f, zinc, .003f);
            h.in(cross_section(-.006f)).plate({rounded({{s * .091f, pier + .018f, 0}, {s * .165f, pier + .018f, .01f}, {s * .091f, pier + .19f, .01f}})}, .012f, zinc, .003f);
        }
        for (float z : {pivot + .04f, pier + .115f}) {
            h.rod({0, -.118f, z}, {0, .118f, z}, .0125f, steel, 16);
            for (float s : sides) h.rod({0, s * .092f, z}, {0, s * .108f, z}, .021f, zinc, 6);
        }
        h.ring({0, .128f, pier + .115f}, .020f, .003f, steel, 20, 6);
    }

    float shaft(float z) const { return lerpf(.072f, .043f, (z - pivot) / (height - pivot)); }
    void mast() {
        auto a = piece("Banded mast", mastPart);
        float z0 = pier + .05f, z1 = height - .26f;
        int bands = 7;
        for (int i = 0; i < bands; i++) {
            float lo = lerpf(z0, z1, float(i) / bands), hi = lerpf(z0, z1, float(i + 1) / bands);
            a.in(at(Z * lo)).lathe({{shaft(lo), 0}, {shaft(hi), hi - lo}}, i % 2 ? white : orange, 36);
        }
        for (float z : {lerpf(z0, z1, .36f), lerpf(z0, z1, .70f)}) a.in(at(Z * z)).lathe({{shaft(z) + .001f, -.05f}, {shaft(z) + .008f, -.045f}, {shaft(z) + .008f, .045f}, {shaft(z) + .001f, .05f}}, zinc, 32);
        // Raising halyard made off on a cleat.
        auto c = a.in(at({shaft(1.3f), 0, 1.3f}));
        c.box({.012f, 0, 0}, {.024f, .035f, .07f}, zinc, .004f);
        c.tube({{.030f, 0, -.085f}, {.022f, 0, -.03f}, {.022f, 0, .03f}, {.030f, 0, .085f}}, .03f, .010f, zinc, 10);
        for (int i = 0; i < 4; i++) c.tube({{.036f, -.018f, -.05f + .004f * i}, {.045f + .003f * i, .0f, 0}, {.036f, .018f, .05f - .004f * i}}, .04f, .0045f, rope, 6);
        std::vector<Vec3> line;
        for (int i = 0; i <= 40; i++) {
            float z = lerpf(1.36f, height - .42f, i / 40.f);
            line.push_back({shaft(z) + .016f + .018f * std::sin(kPi * i / 40.f), .010f * std::sin(i * .5f), z});
        }
        a.tube(line, 0, .0042f, rope, 6);
        // Supply conduit strapped up the back of the mast to the lamp.
        auto e = a.as(electrical);
        std::vector<Vec3> run{{-.34f, -.10f, -.05f}, {-.34f, -.10f, pier + .12f}, {-.13f, -.04f, pivot + .22f}};
        for (int i = 0; i <= 10; i++) {
            float z = lerpf(pivot + .40f, height - .30f, i / 10.f);
            run.push_back({-shaft(z) - .014f, 0, z});
        }
        run.push_back({-.045f, -.05f, height - .12f});
        run.push_back({-.03f, -.05f, height + .02f});
        e.tube(run, .10f, .011f, grey, 10);
        for (int i = 0; i < 7; i++) {
            float z = lerpf(1.0f, height - .6f, i / 6.f);
            e.in(at({-.006f, 0, z})).lathe({{shaft(z) + .021f, -.008f}, {shaft(z) + .021f, .008f}}, steel, 28);
        }
        auto j = e.in(facing(Y, {0, shaft(1.65f), 1.65f}));
        j.box({0, 0, .008f}, {.05f, .30f, .016f}, zinc, .003f);
        j.box({0, 0, .065f}, {.19f, .24f, .10f}, grey, .010f);
        j.in(at(Z * .115f)).plate({panel(-.10f, -.125f, .10f, .125f, .010f)}, .010f, grey, .003f);
        for (float x : sides)
            for (float y : sides) j.rod({x * .08f, y * .105f, .124f}, {x * .08f, y * .105f, .130f}, .006f, zinc, 8);
        j.letters("WDI", .030f, ink, [](float x, float y) { return Vec3{x, y - .010f, .1258f}; });
        j.tube({{-.04f, -.12f, .06f}, {-.04f, -.19f, .06f}, {-.06f, -.23f, -.02f}, {-.075f, -.27f, -.075f}}, .05f, .010f, black, 8);
    }

    // Wind frame: +X is downwind. Drop of the sock axis below the hoop at arc distance s.
    static constexpr float mouth = .40f, tail = .19f, sockLength = 3.15f, cage = 1.02f;
    Mat4 wind() const { return at(Z * (height - .20f)) * Mat4::rotation_z(heading); }
    float droop() const { return clampf(1.35f - knots / 15, .07f, 1.25f); }
    Vec3 axis(float t, Vec3* along = nullptr) const {
        // Rigid over the basket, then sagging progressively with a lazy flutter.
        auto point = [&](float s) {
            float free = std::max(0.f, s * sockLength - cage) / (sockLength - cage), hang = droop();
            return Vec3{.21f + s * sockLength - (sockLength - cage) * .42f * hang * hang * free * free * free, .075f * std::sin(free * 5.2f) * free,
                        -.62f * hang * (sockLength - cage) * std::pow(free, 1.55f) - .02f * s};
        };
        if (along) *along = normalize(point(t + .004f) - point(t - .004f));
        return point(t);
    }

    void swivelHead() {
        auto a = piece("Swivel head", swivel);
        auto f = a.in(wind());
        a.in(at(Z * (height - .28f))).lathe({{.044f, 0}, {.060f, .010f}, {.060f, .050f}, {.034f, .056f}, {.034f, .072f}, {.064f, .078f}, {.064f, .175f}, {.050f, .190f}, {.026f, .195f}, {.026f, .270f}, {0, .270f}}, zinc, 36);
        // Hoop braces off the rotating collar, counterweighted upwind.
        for (float s : sides) {
            f.tube({{.03f, s * .045f, .035f}, {.10f, s * .20f, .035f}, {.21f, s * mouth * .82f, .06f}}, .05f, .010f, steel, 10);
            f.tube({{.03f, 0, .02f + s * .045f}, {.21f, 0, s * mouth * .98f}}, 0, .010f, steel, 10);
        }
        f.rod({-.05f, 0, .02f}, {-.34f, 0, .02f}, .012f, steel, 12);
        f.rod({-.30f, 0, .02f}, {-.42f, 0, .02f}, .036f, black, 24);
        // Wire basket keeps the throat open in light airs.
        auto wire = [&](float x, float r, float gauge) { f.in(at({.21f + x, 0, -.02f * x / sockLength}) * Mat4::rotation_y(kHalfPi)).ring({}, r, gauge, steel, 56, 8); };
        wire(0, mouth - .006f, .0085f);
        wire(.012f, mouth - .026f, .0045f);
        for (float x : {.34f, .68f, cage}) wire(x, lerpf(mouth, tail, x / sockLength) - .032f, .0045f);
        for (int i = 0; i < 8; i++) {
            float t = kTwoPi * (i + .5f) / 8;
            Vec3 d{0, std::cos(t), std::sin(t)};
            f.rod(Vec3{.21f, 0, 0} + d * (mouth - .030f), Vec3{.21f + cage, 0, -.007f} + d * (lerpf(mouth, tail, cage / sockLength) - .034f), .0042f, steel, 8);
        }

        // Low-intensity obstruction light above the bearing.
        auto l = a.as(light).in(at(Z * (height - .01f)));
        l.lathe({{.030f, 0}, {.030f, .05f}, {.062f, .058f}, {.066f, .064f}, {.066f, .088f}, {.058f, .094f}, {0, .094f}}, zinc, 32);
        l.lathe({{.055f, .094f}, {.058f, .115f}, {.057f, .175f}, {.047f, .208f}, {.026f, .228f}, {0, .234f}}, red, 36, true);
        for (int i = 0; i < 6; i++) l.lathe({{.0565f, .108f + .012f * i}, {.0612f, .114f + .012f * i}, {.0565f, .120f + .012f * i}}, red, 36);
        for (int i = 0; i < 4; i++) {
            float t = kTwoPi * i / 4 + .5f;
            Vec3 c{.066f * std::cos(t), .066f * std::sin(t), .076f};
            l.tube({c, c + Z * .12f, Vec3{0, 0, .252f}}, .05f, .0028f, steel, 6);
        }
        l.rod({0, 0, .098f}, {0, 0, .17f}, .012f, chrome, 12);
        l.rod({0, 0, .235f}, {0, 0, .262f}, .008f, steel, 10);
    }

    void windCone() {
        auto a = piece("Windsock", sock).in(wind());
        float torn = saturate(env.wind_damage), slack = droop();
        auto skin = [&](float u, float t, float lift) {
            Vec3 along, c = axis(t, &along);
            Vec3 side = normalize(cross(Z, along)), up = cross(along, side);
            float a0 = kTwoPi * (u == 1 ? 0 : u), cs = std::cos(a0), sn = std::sin(a0), r = lerpf(mouth, tail, t);
            float free = saturate((t * sockLength - cage) / (sockLength - cage));
            // Taut between basket wires, then rippled lengthwise and slightly collapsed on top.
            float billow = .007f * std::cos(8 * a0) * (1 - free) * smoothstep(0, .05f, t);
            float ripple = free * (.012f + .030f * slack) * std::sin(3 * a0 + 7 * t + 1.9f * std::sin(9 * t));
            float pucker = .0045f * std::sin(t * sockLength * 21 + 2.4f * gradient_noise({cs * 2, sn * 2, t * 6})) * (.3f + free);
            float crease = .016f * free * gradient_noise(Vec3{cs * 1.8f, sn * 1.8f, t * 9} + drift);
            float squash = 1 - free * (.06f + .45f * std::max(0.f, slack - .3f)) * (sn > 0 ? 1.f : .35f);
            r += billow + ripple + pucker + crease + lift;
            return c + side * (r * cs) + up * (r * sn * squash);
        };
        auto frayed = [&](float u) {
            float rag = std::max(0.f, .5f + fbm({std::cos(kTwoPi * u) * 2.2f, std::sin(kTwoPi * u) * 2.2f, drift.x}, 4));
            return 1 - torn * (.10f + .42f * rag);
        };
        a.patch(112, 150, cloth, [&](float u, float v) { return skin(u, v * frayed(u == 1 ? 0 : u), 0); });
        // Double-stitched gores and circumferential seams.
        for (float t : {.012f, .333f, .57f, .79f, .988f}) {
            if (torn > 0 && t > .5f) continue;
            float w = t < .02f || t > .98f ? .020f : .008f;
            a.patch(112, 3, hem, [&](float u, float v) { return skin(u, t + w * (v - .5f), v == 0 || v == 1 ? .0008f : .0032f); });
        }
        for (int g = 0; g < 4; g++)
            a.patch(3, 120, hem, [&](float u, float v) {
                float q = .125f + .25f * g + .005f * (u - .5f);
                return skin(q, lerpf(.01f, .99f * frayed(q), v), u == 0 || u == 1 ? .0006f : .0026f);
            });
        // Lacing through eyelets round the hoop.
        for (int i = 0; i < 20; i++) {
            float u = (i + .5f) / 20, t = kTwoPi * u;
            Vec3 eye = skin(u, .013f, .003f), d{0, -std::cos(t), std::sin(t)};
            Vec3 hoop = Vec3{.21f, 0, 0} + Vec3{0, eye.y, eye.z} * ((mouth + .006f) / radius(eye));
            a.as(swivel).tube({eye, hoop - X * .012f, Vec3{.21f, 0, 0} + Vec3{0, eye.y, eye.z} * ((mouth - .020f) / radius(eye))}, .008f, .0026f, rope, 6);
        }
    }
    static float radius(Vec3 p) { return std::hypot(p.y, p.z); }

    void surroundings() {
        gravel(stone, {-1.1f, -1.1f}, {1.1f, 1.1f}, 15000, [&](Vec3 p) {
            float edge = .07f * gradient_noise((p + drift) * 3.5f), d = length(p);
            return smoothstep(.36f, .46f, std::max(std::abs(p.x), std::abs(p.y))) * (1 - smoothstep(.82f, .98f, d + edge));
        });
        float reach = ringOuter + 1.7f;
        turf({-reach, -reach}, {reach, reach}, 11, [&](Vec3 p) {
            float d = length(p), collar = smoothstep(.95f, 1.15f, d + .1f * gradient_noise((p + drift) * 3));
            float edge = std::min(std::abs(d - ringOuter), std::abs(d - ringOuter + ringWidth));
            bool onRing = d < ringOuter + .30f && d > ringOuter - ringWidth - .30f;
            return collar * (onRing ? 0.f : 1.f) * smoothstep(0, .02f, edge) * sq(1 - smoothstep(reach - 1.6f, reach, d + .6f * gradient_noise((p + drift) * .9f)));
        });
        // Taller fringe the mower cannot reach along both faces of the ring.
        CurveSet live, dry;
        live.material = mat_id(B::LiveGrass);
        dry.material = mat_id(B::DryGrass);
        live.part = dry.part = turfPart;
        for (int i = 0; i < 26000; i++) {
            Rng r(seed.child("fringe", i));
            float t = r.uniform() * kTwoPi, off = std::abs(r.normal(0, .085f)) + .012f, h = r.range(.045f, .15f) * std::exp(-off * 3.5f) * (1 - .5f * snow), sway = r.range(-.5f, .5f), lean = r.range(-.35f, .75f);
            float wide = r.range(.0012f, .0026f), tint = r.range(-.8f, .8f), keep = .55f + .9f * gradient_noise(Vec3{std::cos(t) * 6, std::sin(t) * 6, 1} + drift);
            bool outside = r.chance(.5f), alive = r.chance(green);
            if (!r.chance(keep) || off > .32f) continue;
            float d = outside ? ringOuter + off : ringOuter - ringWidth - off;
            Vec3 n{std::cos(t), std::sin(t), 0}, s{-n.y, n.x, 0}, p = n * d - Z * .01f, tip = (n * ((outside ? 1.f : -1.f) * lean) + s * sway) * (.6f * h);
            (alive ? live : dry).add_strand({p, p + tip * .3f + Z * (.62f * h), p + tip + Z * h}, {wide, wide * .8f, .0004f}, tint);
        }
        for (auto* c : {&live, &dry})
            if (!c->empty()) out.curves.push_back(std::move(*c));
        out.terrain_hint.preferred_camera_dist = 15;
        out.terrain_hint.preferred_target_z = .58f * height;
    }

    void build() {
        markerCircle();
        pierAndHinge();
        mast();
        swivelHead();
        windCone();
        surroundings();
        complete(11200, .12f);
    }
};

bool generate(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out = {};
    out.asset_name = "windsock_mast_assembly";
    out.category = "structure.aviation";
    out.meshes.reserve(24);
    Windsock{{out, seed, env, params}}.build();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("windsock_mast_assembly", "structure.aviation",
                    "Hinged orange-and-white windsock mast with obstruction light inside a white segmented airfield marker circle",
                    generate)
