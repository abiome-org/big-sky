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
constexpr Vec3 Y{0, 1, 0}, Z{0, 0, 1};
constexpr float sides[]{-1, 1};

float sq(float x) {
    return x * x;
}
Mat4 at(Vec3 p) {
    return Mat4::translation(p);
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

// Crossbar of an approach lighting system. X runs along the bar; lamps aim up the glide path towards +Y.
struct LightBar : Yard {
    static constexpr float plinth = .16f, mastHalf = .155f;
    float span = clampf(params.get_float("length", 12), 8, 18), height = clampf(params.get_float("height", 2.7f), 1.2f, 6);
    float aim = deg_to_rad(clampf(params.get_float("aim_deg", 5.5f), 0, 15));
    std::array<float, 3> masts{-.36f * span, 0, .36f * span};

    PartId base = out.register_part("Beveled concrete bases", "structure.foundation");
    PartId mastPart = out.register_part("Frangible lattice masts", "structure.mast");
    PartId bar = out.register_part("Tubular crossbar", "structure.crossbar");
    PartId lampPart = out.register_part("PAR-56 lampholders", "light.housing");
    PartId lensPart = out.register_part("Approach light lenses", "light.lens");
    PartId electrical = out.register_part("Junction boxes and conduit", "utility.electrical");
    PartId stone = out.register_part("Crushed stone collar", "ground.gravel");

    Mat aluminium = finish("mill_aluminium", {.50f, .505f, .51f}, .57f, .40f + .15f * wear, .90f);
    Mat zinc = mat_id(B::GalvanizedSteel);
    Mat orange = enamel("aviation_orange_enamel", {.62f, .105f, .010f}, .57f), yellow = enamel("lampholder_yellow_enamel", {.64f, .30f, .010f}, .58f);
    Mat grey = enamel("junction_box_grey", {.30f, .315f, .32f}, .36f);
    Mat black = finish("lamp_black", {.012f, .012f, .013f}, .025f, .62f), rubber = finish("cable_jacket", {.019f, .019f, .020f}, .035f, .6f);
    Mat chrome = finish("parabolic_reflector", {.80f, .80f, .79f}, .8f, .10f, .97f);
    Mat ink = finish("marking_black", {.018f, .018f, .019f}, .035f, .5f), sign = finish("marking_white", {.66f, .66f, .63f}, .66f, .42f);
    Mat red = lens("red_filter_glass", {.52f, .010f, .008f}, .55f), clear = lens("clear_fluted_glass", {.66f, .69f, .70f}, .66f), frost = lens("white_diffusing_glass", {.80f, .79f, .74f}, .78f);
    Mat concrete = castConcrete(), copper = finish("bare_copper", {.30f, .16f, .085f}, .42f, .42f, .85f);

    // Bases are whitewashed so mower crews see them; the cast face ghosts through as it wears.
    Mat limewash = [&] {
        auto m = out.custom_materials.get(concrete);
        m.name = "whitewashed_base_concrete";
        m.reflectance = Spectrum12::from_rgb_and_nir({.62f, .615f, .58f}, .62f);
        m.weathering_tint = {.23f, .215f, .175f};
        return out.custom_materials.register_material(m);
    }();

    void foundations() {
        auto a = piece("Foundations", base);
        for (size_t i = 0; i < masts.size(); i++) {
            Rng r(seed.child("base", i));
            float tilt = r.range(-.008f, .008f), yaw = r.range(-.02f, .02f), rise = r.range(-.012f, .012f);
            auto f = a.in(at({masts[i], 0, rise}) * Mat4::rotation_z(yaw) * Mat4::rotation_x(tilt));
            f.in(at(-Z * .55f)).plate({panel(-.64f, -.64f, .64f, .64f, .045f)}, .55f + plinth, limewash, .055f);
            // Form tie marks and a tooled edge line.
            for (float s : sides) f.box({s * .32f, .642f, .02f}, {.026f, .004f, .026f}, black, .001f);
            f.in(at(Z * plinth)).plate({panel(-.25f, -.25f, .25f, .25f, .03f)}, .012f, mat_id(B::LimeMortar), .004f);
            f.in(at(Z * (plinth + .010f))).plate({panel(-.23f, -.23f, .23f, .23f, .025f), disc({}, .06f, .06f, 24)}, .014f, aluminium, .003f);
            for (float x : sides)
                for (float y : sides) {
                    Vec3 p{x * .200f, y * .200f, plinth + .024f};
                    f.rod(p, p + Z * .004f, .019f, zinc, 18);
                    f.rod(p + Z * .004f, p + Z * .017f, .0145f, zinc, 6);
                    f.rod(p, p + Z * .046f, .008f, zinc, 12);
                }
            // Flush transformer can beside each base.
            auto can = a.in(at({masts[i] + .92f, -.10f, .006f}));
            can.lathe({{.19f, -.2f}, {.19f, .016f}, {.180f, .024f}, {0, .024f}}, zinc, 44);
            for (int k = 0; k < 6; k++) can.rod({.150f * std::cos(k * kPi / 3), .150f * std::sin(k * kPi / 3), .024f}, {.150f * std::cos(k * kPi / 3), .150f * std::sin(k * kPi / 3), .032f}, .011f, zinc, 6);
            can.in(at(Z * -.2f)).plate({panel(-.30f, -.30f, .30f, .30f, .04f), disc({}, .191f, .191f, 40)}, .208f, concrete, .02f);
        }
    }

    // Four-leg lattice whose slip couplings shear at the base when struck.
    void lattice(size_t i) {
        auto a = piece("Lattice mast", mastPart).in(at({masts[i], 0, 0}));
        float z0 = plinth + .024f, z1 = height - .10f;
        Vec2 legs[]{{-mastHalf, -mastHalf}, {mastHalf, -mastHalf}, {mastHalf, mastHalf}, {-mastHalf, mastHalf}};
        int bays = std::max(3, int(std::lround((z1 - z0 - .22f) / .33f)));
        float first = z0 + .16f, pitch = (z1 - .05f - first) / bays;
        for (int l = 0; l < 4; l++) {
            Vec3 p{legs[l].x, legs[l].y, 0};
            // Necked frangible coupling.
            a.in(at(p + Z * z0)).lathe({{.040f, 0}, {.040f, .012f}, {.025f, .016f}, {.025f, .046f}, {.015f, .054f}, {.015f, .062f}, {.025f, .070f}, {.025f, .100f}}, zinc, 20);
            a.rod(p + Z * (z0 + .085f), p + Z * z1, .0185f, aluminium, 16);
            a.rod(p + Z * (z0 + .118f), p + Z * (z0 + .148f), .0205f, orange, 16);
        }
        for (int b = 0; b <= bays; b++) {
            float z = first + pitch * b;
            for (int l = 0; l < 4; l++) {
                Vec3 p{legs[l].x, legs[l].y, z}, q{legs[(l + 1) % 4].x, legs[(l + 1) % 4].y, z};
                a.rod(p, q, .0095f, aluminium, 10);
                if (b < bays) a.rod((b + l) % 2 ? p : q, ((b + l) % 2 ? q : p) + Z * pitch, .0085f, aluminium, 10);
                a.rod(p - Z * .014f, p + Z * .014f, .0215f, aluminium, 14);
            }
        }
        // Orange conspicuity sleeves on the uppermost bay.
        for (Vec2 l : legs) a.rod({l.x, l.y, z1 - .62f}, {l.x, l.y, z1 - .22f}, .0196f, orange, 16);
        a.in(at(Z * z1)).plate({panel(-.20f, -.20f, .20f, .20f, .025f)}, .012f, aluminium);
        for (float s : sides) {
            for (float y : {-.115f, .115f}) {
                // U-bolt saddles to the crossbar chords.
                a.box({s * .13f, y, z1 + .024f}, {.06f, .13f, .025f}, zinc, .004f);
                a.tube({{s * .13f, y - .052f, z1 - .02f}, {s * .13f, y - .052f, z1 + .145f}, {s * .13f, y + .052f, z1 + .145f}, {s * .13f, y + .052f, z1 - .02f}}, .050f, .006f, zinc, 8);
                for (float d : sides) a.rod({s * .13f, y + d * .052f, z1 - .012f}, {s * .13f, y + d * .052f, z1 - .001f}, .012f, zinc, 6);
            }
        }
    }

    float chordZ() const { return height - .10f + .084f; }
    void crossbar() {
        auto a = piece("Crossbar", bar);
        float z = chordZ(), half = span / 2;
        for (float y : {-.115f, .115f}) {
            a.rod({-half, y, z}, {half, y, z}, .0445f, aluminium, 26);
            for (float s : sides) {
                a.rod({s * half, y, z}, {s * (half + .014f), y, z}, .047f, black, 26);
                a.rod({s * (half - .62f), y, z}, {s * (half - .012f), y, z}, .0457f, orange, 26);
                a.rod({s * .18f * span, y, z}, {s * (.18f * span + .16f), y, z}, .0505f, aluminium, 26);
                for (float d : {.03f, .13f}) a.rod({s * (.18f * span + d), y, z - .06f}, {s * (.18f * span + d), y, z + .06f}, .007f, zinc, 6);
            }
        }
        int rungs = int(span / .5f);
        for (int i = 0; i <= rungs; i++) {
            float x = lerpf(-half + .05f, half - .05f, float(i) / rungs);
            a.rod({x, -.115f, z}, {x, .115f, z}, .014f, aluminium, 12);
            if (i < rungs) {
                float x1 = lerpf(-half + .05f, half - .05f, float(i + 1) / rungs), s = i % 2 ? 1 : -1;
                a.rod({x, s * .115f, z}, {x1, -s * .115f, z}, .009f, aluminium, 10);
            }
        }
        // Multicore run clipped beneath the rear chord.
        auto e = a.as(electrical);
        std::vector<Vec3> run;
        for (int i = 0; i <= 96; i++) {
            float x = lerpf(-half + .55f, half - .55f, i / 96.f);
            run.push_back({x, -.115f + .006f * std::sin(x * 3), z - .062f - .010f * sq(std::sin(x * kPi / .5f))});
        }
        e.tube(run, 0, .013f, rubber, 10);
        for (int i = 0; i <= rungs; i++) {
            float x = lerpf(-half + .55f, half - .55f, float(i) / rungs);
            e.in(at({x, -.115f, z - .012f}) * Mat4::rotation_y(kHalfPi)).lathe({{.062f, -.004f}, {.062f, .004f}}, black, 20);
        }
    }

    // Sealed-beam lamp in a hooded can; local +Z is the beam axis and +Y is up.
    void lampholder(float x, Mat glass) {
        auto a = piece("Lampholder", lampPart);
        constexpr float r = .106f;
        float z = chordZ() + .27f;
        auto f = a.in(facing(Y, {x, .03f, z}) * Mat4::rotation_x(-aim));
        f.lathe({{0, -.185f}, {.034f, -.183f}, {.046f, -.165f}, {.050f, -.13f}, {.088f, -.085f}, {r, -.045f}, {r, .070f}}, yellow, 44, true);
        f.lathe({{r, .058f}, {r + .012f, .060f}, {r + .013f, .066f}, {r + .013f, .086f}, {r + .008f, .092f}, {r - .010f, .092f}, {r - .012f, .078f}}, yellow, 44);
        // Hood, deepest above the beam.
        auto hood = [&](float u, float v, float R) {
            float t = lerpf(-.70f, .70f, u) * kPi, reach = .055f + .135f * sq(.5f + .5f * std::cos(t * 1.25f));
            return Vec3{R * std::sin(t), R * std::cos(t), .084f + reach * v};
        };
        f.patch(44, 6, yellow, [&](float u, float v) { return hood(u, v, r + .0135f); }, true);
        f.patch(44, 6, black, [&](float u, float v) { return hood(u, v, r + .0110f); });
        std::vector<Vec3> lip;
        for (int i = 0; i <= 44; i++) lip.push_back(hood(i / 44.f, 1, r + .0122f));
        f.tube(lip, 0, .0026f, yellow, 6);
        // Reflector bowl, filament shield and prismatic lens.
        f.lathe({{r - .012f, .078f}, {.080f, .040f}, {.05f, .015f}, {.02f, .004f}, {0, .003f}}, chrome, 40, true);
        auto g = f.as(lensPart);
        g.lathe({{r - .011f, .074f}, {.07f, .087f}, {.035f, .094f}, {0, .096f}}, glass, 44, true);
        for (int i = -7; i <= 7; i++) {
            float q = i * .0118f, reach = std::sqrt(std::max(0.f, sq(.088f) - q * q));
            g.patch(10, 2, glass, [&](float u, float v) {
                float y = lerpf(-reach, reach, u), d = std::hypot(q, y);
                return Vec3{q + .0048f * (.5f - v), y, .0965f - 1.75f * d * d + (v == .5f ? .0022f : -.001f)};
            });
        }
        for (int i = 0; i < 6; i++) {
            float t = kTwoPi * (i + .5f) / 6;
            Vec3 c{(r + .004f) * std::cos(t), (r + .004f) * std::sin(t), .090f};
            f.rod(c, c + Z * .007f, .0055f, zinc, 8);
        }
        // Trunnion yoke on a slip-fit frangible stem.
        for (float s : sides) {
            f.rod({s * r, 0, 0}, {s * (r + .030f), 0, 0}, .013f, zinc, 14);
            f.rod({s * (r + .024f), 0, 0}, {s * (r + .040f), 0, 0}, .020f, zinc, 6);
        }
        auto w = a.in(at({x, .03f, 0}));
        for (float s : sides) w.strut({s * (r + .019f), 0, z + .02f}, {s * (r + .019f), 0, z - .165f}, Y, .034f, .007f, aluminium);
        w.box({0, 0, z - .162f}, {2 * r + .045f, .036f, .008f}, aluminium, .002f);
        w.rod({0, 0, z - .162f}, {0, 0, chordZ() + .02f}, .021f, aluminium, 18);
        w.rod({0, 0, chordZ() + .068f}, {0, 0, chordZ() + .082f}, .026f, orange, 18);
        w.box({0, -.03f, chordZ() + .046f}, {.13f, .30f, .010f}, aluminium, .003f);
        w.rod({0, 0, chordZ() + .05f}, {0, 0, chordZ() + .064f}, .034f, zinc, 6);
        // Weatherproof lead drops into a cast gland box on the chord.
        auto e = a.as(electrical);
        Vec3 tail = f.frame.transform_point({0, -.02f, -.180f});
        e.tube({tail, tail + Vec3{.0f, -.10f, .0f}, {x + .11f, -.27f, z - .10f}, {x + .16f, -.19f, chordZ() - .07f}, {x + .17f, -.13f, chordZ() - .03f}}, .07f, .0085f, rubber, 10);
        e.box({x + .19f, -.115f, chordZ() - .085f}, {.13f, .085f, .075f}, grey, .012f);
        for (float s : sides) e.rod({x + .19f + s * .05f, -.160f, chordZ() - .085f}, {x + .19f + s * .05f, -.156f, chordZ() - .085f}, .006f, zinc, 8);
    }

    void junctionBox(size_t i) {
        auto a = piece("Junction box", electrical);
        float x = masts[i], z = std::min(1.12f, .45f * height);
        auto f = a.in(facing(Y, {x, mastHalf + .018f, z}));
        for (float dz : {-.17f, .17f}) f.box({0, dz, .012f}, {.40f, .035f, .018f}, zinc, .003f);
        f.box({0, 0, .10f}, {.32f, .42f, .155f}, grey, .010f);
        f.in(at(Z * .178f)).plate({panel(-.168f, -.218f, .168f, .218f, .014f)}, .014f, grey, .005f);
        f.in(at({0, .222f, .10f})).box({}, {.36f, .010f, .20f}, grey, .003f);
        for (float dz : {-.13f, .13f}) {
            f.rod({-.170f, dz - .03f, .183f}, {-.170f, dz + .03f, .183f}, .008f, zinc, 10);
            f.box({.150f, dz, .196f}, {.028f, .050f, .010f}, zinc, .003f);
            f.rod({.150f, dz, .200f}, {.150f, dz, .208f}, .008f, zinc, 6);
        }
        f.in(at({0, .06f, .1921f})).plate({rounded({{-.055f, -.045f, .01f}, {.055f, -.045f, .01f}, {0, .052f, .01f}})}, .0012f, yellow, .0003f);
        f.letters("DANGER", .020f, ink, [](float u, float v) { return Vec3{u, v - .055f, .1928f}; });
        f.letters(i == 0 ? "ALS 1A" : i == 1 ? "ALS 1B" : "ALS 1C", .030f, ink, [](float u, float v) { return Vec3{u, v - .125f, .1928f}; });
        // Flexible conduit down to the transformer can, rigid riser to the bar.
        for (float dx : {-.08f, .06f}) f.rod({dx, -.212f, .10f}, {dx, -.250f, .10f}, .024f, zinc, 8);
        std::vector<Vec3> flex{{x + .08f, .273f, z - .24f}, {x + .09f, .280f, .42f}, {x + .22f, .30f, plinth + .07f}, {x + .56f, .28f, plinth + .05f}, {x + .72f, .14f, .10f}, {x + .80f, -.02f, .02f}};
        a.tube(flex, .20f, .019f, grey, 12);
        a.tube({{x - .06f, .273f, z - .24f}, {x - .06f, .273f, z - .33f}, {x - .06f, .20f, z - .36f}, {x - .10f, .10f, z - .30f}, {x - .10f, .02f, z}, {x - .10f, -.02f, chordZ() - .16f}, {x - .10f, -.10f, chordZ() - .075f}}, .08f, .016f, zinc, 12);
        for (float h : {plinth + .30f, z + .45f, chordZ() - .35f}) a.rod({x - .10f, .0f, h}, {x - .10f, .0f, h + .02f}, .022f, zinc, 12);
        // Bare copper earth to a driven rod.
        a.tube({{x - mastHalf, -mastHalf, plinth + .09f}, {x - .36f, -.30f, plinth + .02f}, {x - .60f, -.46f, plinth - .02f}, {x - .68f, -.52f, -.04f}}, .12f, .005f, copper, 8);
    }

    void surroundings() {
        auto collar = [&](Vec3 p) {
            float d = 9;
            for (float x : masts) d = std::min({d, std::max(std::abs(p.x - x), std::abs(p.y)), std::max(std::abs(p.x - x - .92f), std::abs(p.y + .10f)) + .26f});
            return d + .07f * gradient_noise((p + drift) * 4);
        };
        gravel(stone, {-.36f * span - 1, -1}, {.36f * span + 1.5f, 1}, 15000, [&](Vec3 p) {
            float d = collar(p);
            return smoothstep(.57f, .63f, d) * (1 - smoothstep(.78f, .92f, d));
        });
        turf({-.5f * span - .9f, -3.2f}, {.5f * span + .9f, 3.2f}, 13, [&](Vec3 p) {
            float limit = std::max(std::abs(p.y) - 1.1f, .9f * (std::abs(p.x) - .5f * span + .9f)) + .8f * gradient_noise((p + drift) * .8f);
            return smoothstep(.86f, 1.02f, collar(p)) * sq(1 - smoothstep(-.1f, 1.8f, limit));
        });
        // Buried-cable marker block.
        auto a = piece("Cable marker", base).in(at({-.5f * span + .2f, .95f, 0}) * Mat4::rotation_z(.03f));
        a.in(at(-Z * .30f)).plate({panel(-.30f, -.18f, .30f, .18f, .02f)}, .36f, concrete, .018f);
        a.letters("CABLE", .10f, ink, [](float x, float y) { return Vec3{-x, .05f - y, .0608f}; });
        out.terrain_hint.preferred_camera_dist = 14;
        out.terrain_hint.preferred_target_z = .62f * height;
    }

    void build() {
        foundations();
        for (size_t i = 0; i < masts.size(); i++) {
            lattice(i);
            junctionBox(i);
        }
        crossbar();
        Mat glass[]{red, clear, frost, clear, red};
        for (int i = 0; i < 5; i++) lampholder((i - 2) * .225f * span, glass[i]);
        surroundings();
        complete(3900, .16f);
    }
};

bool generate(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out = {};
    out.asset_name = "runway_approach_light_bar";
    out.category = "structure.aviation";
    out.meshes.reserve(24);
    LightBar{{out, seed, env, params}}.build();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("runway_approach_light_bar", "structure.aviation",
                    "Precision approach crossbar: frangible lattice masts, tubular bar and five hooded PAR-56 lamps on mown verge",
                    generate)
