#include "sierra/geom_ops.hpp"
#include "sierra/plugin.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <deque>
#include <functional>
#include <string>
#include <unordered_map>
#include <vector>

namespace {
using namespace sierra;
using B = BuiltinMaterial;
using Mat = MaterialId;
constexpr Vec3 X{1, 0, 0}, Y{0, 1, 0}, Z{0, 0, 1};
constexpr float sides[]{1, -1};
float sq(float x) {
    return x * x;
}
float bell(float x) {
    return std::exp(-x * x);
}
Mat4 at(Vec3 p) {
    return Mat4::translation(p);
}
// Intersection of two signed distances (negative inside) with a corner radius.
float both(float a, float b, float r) {
    a += r;
    b += r;
    return std::min(std::max(a, b), 0.f) + std::hypot(std::max(a, 0.f), std::max(b, 0.f)) - r;
}

// Natural cubic through ascending knots, held constant past its ends.
struct Spline {
    std::vector<float> x, y, m;
    Spline() = default;
    Spline(const std::vector<Vec2>& knots) {
        for (Vec2 k : knots) {
            x.push_back(k.x);
            y.push_back(k.y);
        }
        size_t n = x.size();
        m.assign(n, 0);
        std::vector<float> c(n, 0), d(n, 0);
        for (size_t i = 1; i + 1 < n; i++) {
            float a = x[i] - x[i - 1], b = x[i + 1] - x[i], w = 2 * (a + b) - a * c[i - 1];
            c[i] = b / w;
            d[i] = (6 * ((y[i + 1] - y[i]) / b - (y[i] - y[i - 1]) / a) - a * d[i - 1]) / w;
        }
        for (size_t i = n - 1; i-- > 1;) m[i] = d[i] - c[i] * m[i + 1];
    }
    float operator()(float t) const {
        t = clampf(t, x.front(), x.back());
        size_t i = std::upper_bound(x.begin() + 1, x.end() - 1, t) - x.begin();
        float h = x[i] - x[i - 1], a = (x[i] - t) / h, b = 1 - a;
        return a * y[i - 1] + b * y[i] + ((a * a * a - a) * m[i - 1] + (b * b * b - b) * m[i]) * h * h / 6;
    }
};

// Closed cut line in a panel's own metric coordinates.
struct Region {
    std::vector<Vec2> loop;
    std::vector<float> run;
    Vec2 lo{1e9f}, hi{-1e9f};
    Region() = default;
    explicit Region(std::vector<Vec2> pts) : loop(std::move(pts)) {
        run.push_back(0);
        for (size_t i = 0; i < loop.size(); i++) {
            Vec2 p = loop[i], q = loop[(i + 1) % loop.size()];
            run.push_back(run.back() + length(q - p));
            lo = {std::min(lo.x, p.x), std::min(lo.y, p.y)};
            hi = {std::max(hi.x, p.x), std::max(hi.y, p.y)};
        }
    }
    // Corners are x, y and fillet radius.
    static Region filleted(const std::vector<Vec3>& corners) {
        std::vector<Vec2> pts;
        size_t n = corners.size();
        for (size_t i = 0; i < n; i++) {
            Vec3 a = corners[(i + n - 1) % n], b = corners[i], c = corners[(i + 1) % n];
            Vec2 p{b.x, b.y}, u = Vec2{a.x, a.y} - p, v = Vec2{c.x, c.y} - p;
            float r = std::min(b.z, .49f * std::min(length(u), length(v)));
            u = u / length(u) * r;
            v = v / length(v) * r;
            if (r <= 0) pts.push_back(p);
            else
                for (int k = 0; k <= 8; k++) {
                    float t = k / 8.f;
                    pts.push_back(p + u * sq(1 - t) + v * sq(t));
                }
        }
        return Region(std::move(pts));
    }
    // Trace the zero set of a star-shaped distance field about a centre.
    template <class F> static Region traced(Vec2 c, float reach, F field, int n = 260) {
        std::vector<Vec2> pts;
        for (int i = 0; i < n; i++) {
            Vec2 d{std::cos(i * kTwoPi / n), std::sin(i * kTwoPi / n)};
            float a = 0, b = reach;
            for (int k = 0; k < 22; k++) {
                float mid = (a + b) / 2;
                (field(c + d * mid) < 0 ? a : b) = mid;
            }
            pts.push_back(c + d * a);
        }
        return Region(std::move(pts));
    }
    float operator()(Vec2 p) const {
        float best = 1e9f;
        bool in = false;
        for (size_t i = 0, j = loop.size() - 1; i < loop.size(); j = i++) {
            Vec2 a = loop[j], b = loop[i], e = b - a, w = p - a;
            Vec2 d = w - e * saturate(dot(w, e) / std::max(1e-12f, dot(e, e)));
            best = std::min(best, dot(d, d));
            if ((a.y > p.y) != (b.y > p.y) && p.x < e.x * (p.y - a.y) / e.y + a.x) in = !in;
        }
        return in ? -std::sqrt(best) : std::sqrt(best);
    }
    float perimeter() const { return run.back(); }
    Vec2 along(float t) const {
        float s = (t - std::floor(t)) * run.back();
        size_t i = std::min<size_t>(std::upper_bound(run.begin(), run.end(), s) - run.begin(), loop.size()) - 1;
        Vec2 a = loop[i], b = loop[(i + 1) % loop.size()];
        return a + (b - a) * ((s - run[i]) / std::max(1e-9f, run[i + 1] - run[i]));
    }
};

// One batch of geometry. Handed parts are authored on +Y and mirrored by the frame.
struct Assembly {
    Mesh& mesh;
    PartId part;
    Mat4 frame{};
    Vec3 core{0, 0, .6f}; // Sheets face away from this point.
    Assembly local(Mat4 xf) const { return {mesh, part, frame * xf, core}; }
    Assembly mirrored(float s) const { return {mesh, part, frame * Mat4::scale({1, s, 1}), core}; }
    Assembly as(PartId id) const { return {mesh, id, frame, core}; }
    Assembly around(Vec3 c) const { return {mesh, part, frame, c}; }
    void box(Vec3 p, Vec3 size, Mat mat, float bevel = .004f) const {
        geom_ops::append_mesh(mesh, geom_ops::make_beveled_box(size * .5f, bevel, mat, part), frame * at(p));
    }
    void rod(Vec3 p, Vec3 q, float r, Mat mat, int n = 12, float r1 = -1) const {
        auto b = Basis::from_normal(q - p);
        geom_ops::append_mesh(mesh,
                              geom_ops::make_cylinder(r, r1 < 0 ? r : r1, length(q - p), n, 1, mat, part),
                              frame * Mat4::from_basis(b.tangent, b.bitangent, b.normal, p));
    }
    template <class F> void patch(int cols, int rows, Mat mat, F point, bool flip = false) const {
        Mesh m;
        m.default_part = part;
        m.default_material = mat;
        m.positions.reserve((cols + 1) * (rows + 1));
        m.indices.reserve(6 * cols * rows);
        for (int j = 0; j <= rows; j++)
            for (int i = 0; i <= cols; i++) {
                uint32_t a = m.positions.size(), b = a + 1, d = a + cols + 1, c = d + 1;
                m.positions.push_back(point(float(i) / cols, float(j) / rows));
                if (i == cols || j == rows) continue;
                if (flip) std::swap(b, d);
                m.indices.insert(m.indices.end(), {a, b, c, a, c, d});
            }
        geom_ops::append_mesh(mesh, m, frame);
    }
    // Thin section on a rotation-minimizing frame.
    template <class F> void trim(int n, float radius, Mat mat, F path, int count = 8, float squash = 1) const {
        Vec3 axis{};
        patch(count, n, mat, [&](float u, float v) {
            Vec3 dir = normalize(path(std::min(1.f, v + .0005f)) - path(std::max(0.f, v - .0005f)));
            if (u == 0) axis = v == 0 ? Basis::from_normal(dir).tangent : normalize(axis - dir * dot(axis, dir));
            return path(v) + radius * (axis * std::cos(u * kTwoPi) +
                                       cross(dir, axis) * (squash * std::sin(u * kTwoPi)));
        });
    }
    void oval(Vec3 p, Vec3 r, Mat mat, float shape = .78f, int n = 28) const {
        auto power = [=](float k) { return std::copysign(std::pow(std::abs(k), shape), k); };
        patch(n, n / 2, mat, [&](float u, float v) {
            float a = u * kTwoPi, b = (v - .5f) * 3.1414f, c = power(std::cos(b));
            return p + r * Vec3{power(std::cos(a)) * c, power(std::sin(a)) * c, power(std::sin(b))};
        });
    }
    // Pressed sheet over a metric domain, trimmed exactly where keep() turns
    // negative. A positive flange folds the cut edge inward like a hemmed panel.
    template <class F, class K>
    void sheet(Vec2 lo, Vec2 hi, float res, Mat mat, F point, K keep, float flange = 0) const {
        int nx = std::max(2, int(std::ceil((hi.x - lo.x) / res)));
        int ny = std::max(2, int(std::ceil((hi.y - lo.y) / res)));
        Vec2 step{(hi.x - lo.x) / nx, (hi.y - lo.y) / ny};
        std::vector<Vec2> uv;
        std::vector<float> depth((nx + 1) * (ny + 1));
        std::vector<uint32_t> id(depth.size(), ~0u);
        auto knot = [&](int k) { return lo + step * Vec2{float(k % (nx + 1)), float(k / (nx + 1))}; };
        for (size_t k = 0; k < depth.size(); k++) depth[k] = keep(knot(k));
        auto grid = [&](int k) {
            if (id[k] == ~0u) {
                id[k] = uv.size();
                uv.push_back(knot(k));
            }
            return id[k];
        };
        std::unordered_map<uint64_t, uint32_t> cuts;
        auto cut = [&](int in, int out) {
            auto [it, fresh] = cuts.try_emplace(uint64_t(in) << 32 | uint32_t(out), uint32_t(uv.size()));
            if (fresh) {
                Vec2 a = knot(in), b = knot(out);
                float fa = depth[in], fb = depth[out];
                for (int i = 0; i < 5; i++) {
                    Vec2 p = a + (b - a) * clampf(fa / (fa - fb), .02f, .98f);
                    float f = keep(p);
                    if (f > 0) a = p, fa = f;
                    else b = p, fb = f;
                }
                uv.push_back(a + (b - a) * (fa / std::max(1e-9f, fa - fb)));
            }
            return it->second;
        };
        Mesh m;
        m.default_part = part;
        m.default_material = mat;
        std::vector<std::array<uint32_t, 2>> hem;
        for (int j = 0; j < ny; j++)
            for (int i = 0; i < nx; i++) {
                int a = i + j * (nx + 1), b = a + 1, d = a + nx + 1, c = d + 1;
                for (auto t : {std::array{a, b, c}, std::array{a, c, d}}) {
                    std::array<uint32_t, 4> ring{};
                    int n = 0, start = -1;
                    for (int k = 0; k < 3; k++) {
                        int p = t[k], q = t[(k + 1) % 3];
                        bool ip = depth[p] > 0, iq = depth[q] > 0;
                        if (ip) ring[n++] = grid(p);
                        if (ip != iq) {
                            if (ip) start = n;
                            ring[n++] = ip ? cut(p, q) : cut(q, p);
                        }
                    }
                    for (int k = 2; k < n; k++) m.indices.insert(m.indices.end(), {ring[0], ring[k - 1], ring[k]});
                    if (start >= 0) hem.push_back({ring[start], ring[(start + 1) % n]});
                }
            }
        if (uv.empty()) return;
        constexpr float e = .0011f;
        float facing = 0;
        for (Vec2 p : uv) {
            Vec3 du = point(p + Vec2{e, 0}) - point(p - Vec2{e, 0}), dv = point(p + Vec2{0, e}) - point(p - Vec2{0, e});
            m.positions.push_back(point(p));
            m.normals.push_back(normalize(cross(du, dv)));
            facing += dot(m.normals.back(), normalize(m.positions.back() - core));
        }
        if (facing < 0) {
            for (auto& n : m.normals) n = -n;
            for (size_t i = 0; i < m.indices.size(); i += 3) std::swap(m.indices[i + 1], m.indices[i + 2]);
        }
        m.uvs = uv;
        geom_ops::compute_tangents(m);
        geom_ops::append_mesh(mesh, m, frame);
        if (flange <= 0) return;
        Mesh lip;
        lip.default_part = part;
        lip.default_material = mat;
        std::unordered_map<uint32_t, uint32_t> fold;
        auto root = [&](uint32_t i) {
            auto [it, fresh] = fold.try_emplace(i, uint32_t(lip.positions.size()));
            if (fresh) lip.positions.insert(lip.positions.end(), {m.positions[i], m.positions[i] - m.normals[i] * flange});
            return it->second;
        };
        for (auto [a, b] : hem) {
            if (facing < 0) std::swap(a, b);
            uint32_t p = root(a), q = root(b);
            lip.indices.insert(lip.indices.end(), {p, p + 1, q + 1, p, q + 1, q});
        }
        geom_ops::append_mesh(mesh, lip, frame);
    }
    template <class F> void sheet(Vec2 lo, Vec2 hi, float res, Mat mat, F point) const {
        sheet(lo, hi, res, mat, point, [](Vec2) { return 1.f; });
    }
    // Bead following a closed cut line lifted onto a surface.
    template <class F> void bead(const Region& r, float radius, Mat mat, F lift, float res = .012f, int count = 8) const {
        int n = std::max(16, int(r.perimeter() / res));
        trim(n, radius, mat, [&](float t) { return lift(r.along(t)); }, count);
    }
};

// Single-stroke capitals on a 1 x 1.6 cell, thickened when cut from vinyl.
std::vector<Vec4> strokes(const std::string& text, float height, float pitch, float aspect = 1) {
    std::vector<Vec4> out;
    float k = height / 1.6f, pen = 0;
    auto line = [&](std::initializer_list<Vec2> pts) {
        for (auto p = pts.begin(); p + 1 != pts.end(); p++)
            out.push_back({pen + p->x * k * aspect, p->y * k, pen + p[1].x * k * aspect, p[1].y * k});
    };
    auto arc = [&](Vec2 c, Vec2 r, float from, float to) {
        int n = std::max(3, int(std::abs(to - from) / 15));
        auto p = [&](int i) {
            float a = deg_to_rad(lerpf(from, to, float(i) / n));
            return c + r * Vec2{std::cos(a), std::sin(a)};
        };
        for (int i = 0; i < n; i++) line({p(i), p(i + 1)});
    };
    for (char ch : text) {
        switch (ch) {
        case 'A': line({{0, 0}, {.5f, 1.6f}, {1, 0}}); line({{.2f, .55f}, {.8f, .55f}}); break;
        case 'B': case '8':
            if (ch == 'B') line({{0, 0}, {0, 1.6f}});
            arc({.5f, 1.2f}, {ch == 'B' ? .4f : .42f, .4f}, ch == 'B' ? -90 : 0, ch == 'B' ? 90 : 360);
            arc({.5f, .4f}, {.5f, .4f}, ch == 'B' ? -90 : 0, ch == 'B' ? 90 : 360);
            if (ch == 'B') { line({{0, 0}, {.5f, 0}}); line({{0, .8f}, {.5f, .8f}}); line({{0, 1.6f}, {.5f, 1.6f}}); }
            break;
        case 'C': arc({.5f, 1.1f}, {.5f, .5f}, 20, 180); line({{0, 1.1f}, {0, .5f}}); arc({.5f, .5f}, {.5f, .5f}, 180, 340); break;
        case 'D': line({{0, 0}, {0, 1.6f}, {.45f, 1.6f}}); arc({.45f, 1.05f}, {.55f, .55f}, 90, 0); line({{1, 1.05f}, {1, .55f}}); arc({.45f, .55f}, {.55f, .55f}, 0, -90); line({{.45f, 0}, {0, 0}}); break;
        case 'E': line({{1, 0}, {0, 0}, {0, 1.6f}, {1, 1.6f}}); line({{0, .82f}, {.8f, .82f}}); break;
        case 'F': line({{0, 0}, {0, 1.6f}, {1, 1.6f}}); line({{0, .82f}, {.8f, .82f}}); break;
        case 'G': arc({.5f, 1.1f}, {.5f, .5f}, 20, 180); line({{0, 1.1f}, {0, .5f}}); arc({.5f, .5f}, {.5f, .5f}, 180, 360); line({{1, .5f}, {1, .75f}, {.55f, .75f}}); break;
        case 'H': line({{0, 0}, {0, 1.6f}}); line({{1, 0}, {1, 1.6f}}); line({{0, .82f}, {1, .82f}}); break;
        case 'I': line({{.5f, 0}, {.5f, 1.6f}}); break;
        case 'K': line({{0, 0}, {0, 1.6f}}); line({{1, 1.6f}, {0, .7f}}); line({{.35f, 1.f}, {1, 0}}); break;
        case 'L': line({{0, 1.6f}, {0, 0}, {.95f, 0}}); break;
        case 'M': line({{0, 0}, {0, 1.6f}, {.5f, .6f}, {1, 1.6f}, {1, 0}}); break;
        case 'N': line({{0, 0}, {0, 1.6f}, {1, 0}, {1, 1.6f}}); break;
        case 'O': case '0':
            arc({.5f, 1.1f}, {.5f, .5f}, 0, 180); line({{0, 1.1f}, {0, .5f}}); arc({.5f, .5f}, {.5f, .5f}, 180, 360); line({{1, .5f}, {1, 1.1f}}); break;
        case 'P': case 'R':
            line({{0, 0}, {0, 1.6f}, {.55f, 1.6f}}); arc({.55f, 1.17f}, {.43f, .43f}, 90, -90); line({{.55f, .74f}, {0, .74f}});
            if (ch == 'R') line({{.55f, .74f}, {1, 0}});
            break;
        case 'S': arc({.5f, 1.2f}, {.48f, .4f}, 25, 270); arc({.5f, .4f}, {.5f, .4f}, 90, -155); break;
        case 'T': line({{0, 1.6f}, {1, 1.6f}}); line({{.5f, 0}, {.5f, 1.6f}}); break;
        case 'U': line({{0, 1.6f}, {0, .5f}}); arc({.5f, .5f}, {.5f, .5f}, 180, 360); line({{1, .5f}, {1, 1.6f}}); break;
        case 'V': line({{0, 1.6f}, {.5f, 0}, {1, 1.6f}}); break;
        case 'W': line({{0, 1.6f}, {.25f, 0}, {.5f, 1.1f}, {.75f, 0}, {1, 1.6f}}); break;
        case 'X': line({{0, 0}, {1, 1.6f}}); line({{0, 1.6f}, {1, 0}}); break;
        case 'Y': line({{0, 1.6f}, {.5f, .8f}, {1, 1.6f}}); line({{.5f, .8f}, {.5f, 0}}); break;
        case '1': line({{.2f, 1.25f}, {.55f, 1.6f}, {.55f, 0}}); break;
        case '2': arc({.5f, 1.12f}, {.48f, .48f}, 170, -40); line({{.87f, .81f}, {0, 0}, {1, 0}}); break;
        case '3': arc({.48f, 1.2f}, {.42f, .4f}, 150, -90); arc({.48f, .42f}, {.5f, .42f}, 90, -150); break;
        case '4': line({{.75f, 0}, {.75f, 1.6f}, {0, .5f}, {1, .5f}}); break;
        case '5': line({{.95f, 1.6f}, {.15f, 1.6f}, {.08f, .85f}}); arc({.47f, .5f}, {.5f, .5f}, 130, -150); break;
        case '6': arc({.5f, .48f}, {.5f, .48f}, 0, 360); line({{.02f, .6f}, {.3f, 1.25f}, {.7f, 1.6f}}); break;
        case '7': line({{0, 1.6f}, {1, 1.6f}, {.35f, 0}}); break;
        case '9': arc({.5f, 1.12f}, {.5f, .48f}, 0, 360); line({{.98f, 1.f}, {.7f, .35f}, {.3f, 0}}); break;
        default: break;
        }
        pen += pitch * k * aspect;
    }
    return out;
}
float vinyl(const std::vector<Vec4>& art, Vec2 p) {
    float best = 1e9f;
    for (Vec4 s : art) {
        Vec2 a{s.x, s.y}, e = Vec2{s.z, s.w} - a, w = p - a;
        Vec2 d = w - e * saturate(dot(w, e) / std::max(1e-12f, dot(e, e)));
        best = std::min(best, dot(d, d));
    }
    return std::sqrt(best);
}

// Lower body skin. The first coordinate unrolls the waterline in metres and
// equals x along the straight flank; superelliptic corners carry it round to
// the centreline of the nose and tail. The second is height, continuing over
// a rolled shoulder.
struct Shell {
    float half, roll, power;
    std::array<float, 2> corner; // Distance fore and aft at which the plan starts to turn in
    Spline top, bottom;          // Shoulder and lower edge heights along the waterline
    std::array<Spline, 2> face;  // Centreline reach of the nose and tail by height
    std::function<float(float, float)> relief;
    std::array<std::vector<float>, 2> arc{};

    static constexpr int steps = 400;
    Vec2 plan(float phi) const {
        float s = std::sin(phi), c = std::max(0.f, std::cos(phi));
        return Vec2{s, c} * std::pow(std::pow(s, power) + std::pow(c, power), -1 / power);
    }
    void measure() {
        for (int e = 0; e < 2; e++) {
            float reach = face[e](.5f) - corner[e];
            arc[e] = {0};
            Vec2 last{0, half};
            for (int i = 1; i <= steps; i++) {
                Vec2 p = plan(kHalfPi * i / steps) * Vec2{reach, half};
                arc[e].push_back(arc[e].back() + length(p - last));
                last = p;
            }
        }
    }
    float limit(int e) const { return corner[e] + arc[e].back(); }
    // Waterline coordinate at a turn of phi degrees round an end corner.
    float turn(int e, float degrees) const {
        float k = degrees / 90 * steps;
        int i = std::min(int(k), steps - 1);
        return (e ? -1 : 1) * (corner[e] + lerpf(arc[e][i], arc[e][i + 1], k - i));
    }
    float phi(int e, float d) const {
        auto& a = arc[e];
        size_t i = clampf(std::upper_bound(a.begin(), a.end(), d) - a.begin(), 1, steps);
        return kHalfPi * (i - 1 + (d - a[i - 1]) / (a[i] - a[i - 1])) / steps;
    }
    Vec3 base(float s, float z, Vec3& n) const {
        int e = s < 0;
        float sign = e ? -1 : 1, d = sign * s - corner[e];
        if (d <= 0) {
            n = Y;
            return {s, half, z};
        }
        float reach = face[e](z) - corner[e];
        Vec2 p = plan(phi(e, d));
        n = normalize(Vec3{sign * std::pow(p.x, power - 1) / reach, std::pow(p.y, power - 1) / half, 0});
        return {sign * (corner[e] + reach * p.x), half * p.y, z};
    }
    float crest(float s) const { return top(s) + roll * (kHalfPi - 1); }
    Vec3 point(Vec2 q) const {
        for (int e : {0, 1})
            if (float over = (e ? -q.x : q.x) - limit(e); over > 0) {
                Vec3 p = point({(e ? -1 : 1) * (limit(e) - over), q.y});
                return {p.x, -p.y, p.z};
            }
        float bend = top(q.x) - roll, beta = std::max(0.f, q.y - bend) / roll;
        float z = std::min(q.y, bend);
        Vec3 n, p = base(q.x, z, n);
        return p + n * (relief(q.x, z) - roll * (1 - std::cos(beta))) + Z * (roll * std::sin(beta));
    }
    Vec3 normal(Vec2 q) const {
        constexpr float e = .0015f;
        return normalize(cross(point(q + Vec2{0, e}) - point(q - Vec2{0, e}),
                               point(q + Vec2{e, 0}) - point(q - Vec2{e, 0})));
    }
    Vec3 off(Vec2 q, float d) const { return point(q) + normal(q) * d; }
    Vec3 edge(float s) const { return point({s, crest(s)}); }
    // Waterline coordinate of a true longitudinal station.
    float waterline(float x) const {
        int e = x < 0;
        if (std::abs(x) <= corner[e]) return x;
        float s = x, lo = corner[e], hi = limit(e);
        for (int i = 0; i < 18; i++) {
            float mid = (lo + hi) / 2;
            s = e ? -mid : mid;
            (std::abs(edge(s).x) < std::abs(x) ? lo : hi) = mid;
        }
        return s;
    }
    Vec3 shoulder(float x) const { return edge(waterline(x)); }
};

// Glasshouse over the shell. The rail runs in side view from the cowl over
// the roof to the rear glass base; one crowned loft spans between its sides.
struct Canopy {
    const Shell& shell;
    Spline rx, rz, bow, waist, sillLine;
    float total = 0, shelf, lean, curl;
    Region outline;

    Canopy(const Shell& s, std::vector<Vec2> rail, std::vector<Vec2> crown, float shelf, float lean, float curl)
        : shell(s), shelf(shelf), lean(lean), curl(curl) {
        std::vector<Vec2> w, b0;
        for (int i = 0; i <= 48; i++) {
            float x = lerpf(rail.back().x - .3f, rail.front().x + .3f, i / 48.f);
            Vec3 e = shell.shoulder(x);
            w.push_back({x, e.y});
            b0.push_back({x, e.z});
        }
        waist = Spline(w);
        sillLine = Spline(b0);
        for (auto* p : {&rail.front(), &rail.back()}) p->y = shell.shoulder(p->x).z;
        std::vector<Vec2> a, b;
        for (size_t i = 0; i < rail.size(); i++) {
            if (i) total += length(rail[i] - rail[i - 1]);
            a.push_back({total, rail[i].x});
            b.push_back({total, rail[i].y});
        }
        rx = Spline(a);
        rz = Spline(b);
        for (auto& k : crown) k.x *= total;
        bow = Spline(crown);
        std::vector<Vec2> loop;
        for (int i = 0; i <= 160; i++) loop.push_back(trace(total * i / 160.f));
        loop.push_back(trace(total) - Vec2{0, 1});
        loop.push_back(trace(0) - Vec2{0, 1});
        outline = Region(loop);
    }
    Vec2 trace(float r) const { return {rx(r), rz(r)}; }
    Vec2 up(float r) const {
        Vec2 d = trace(std::min(total, r + .004f)) - trace(std::max(0.f, r - .004f));
        return Vec2{d.y, -d.x} / length(d);
    }
    float station(float x) const {
        float lo = 0, hi = total;
        for (int i = 0; i < 20; i++) (rx((lo + hi) / 2) > x ? lo : hi) = (lo + hi) / 2;
        return lo;
    }
    float belt(float x) const { return sillLine(x); }
    Vec3 side(Vec2 q, float d = 0) const {
        float h = q.y - belt(q.x);
        return {q.x, waist(q.x) - shelf - lean * h - curl * h * std::abs(h) + d, q.y};
    }
    float span(float r) const { return side(trace(r)).y; }
    Vec3 loft(Vec2 q, float d = 0) const {
        float r = clampf(q.x, 0, total), v = std::abs(q.y) / span(r);
        Vec2 p = trace(r), n = up(r);
        float h = bow(r) * (1 - std::pow(v, 2.3f)) + d;
        return {p.x + n.x * h + (r - q.x) * n.y, q.y, p.y + n.y * h + (q.x - r) * n.x};
    }
    // Rolled pillar and cant rail joining the loft to the flank.
    Vec3 cant(float r, float w, float width) const {
        Vec2 q = trace(r) - up(r) * width;
        Vec3 a = loft({r, span(r) - width}), b = side(trace(r)), c = side(q);
        return a * sq(1 - w) + b * (2 * w * (1 - w)) + c * sq(w);
    }
};

// Bonnet or boot lid: a Coons patch from the glass base to the rolled end.
struct Lid {
    const Shell& shell;
    const Canopy& canopy;
    int end;
    float start, corner, crown; // Waterline stations and centre height
    float glass() const { return end ? canopy.total : 0; }
    Vec3 base(float v) const {
        float w = canopy.span(glass());
        Vec3 p = canopy.loft({glass(), std::abs(v) * w}), e = shell.edge(start);
        p.y = v * e.y;
        return p + (e - Vec3{canopy.trace(glass()).x, e.y, canopy.trace(glass()).y});
    }
    Vec3 point(float t, float v) const {
        float s0 = start, sign = end ? -1 : 1, a = std::abs(v);
        Vec3 e0 = shell.edge(s0), e1 = shell.edge(corner), l = shell.edge(lerpf(s0, corner, t));
        Vec3 f = shell.edge(lerpf(sign * shell.limit(end), corner, a));
        auto row = [&](Vec3 p) { return Vec3{p.x, v * p.y, p.z}; };
        f.y = std::copysign(f.y, v);
        return row(l) + lerp(base(v), f, t) - lerp(row(e0), row(e1), t) +
               Z * (crown * std::sin(kPi * std::pow(t, .8f)) * (1 - v * v));
    }
};

struct Tyre {
    float radius, section, rim;
};

struct Rig {
    AssetGeometry& asset;
    Seed seed;
    const EnvState& env;
    const AssetParams& params;
    float wear = saturate(env.weathering), wet = saturate(env.moisture), burn = saturate(env.burn_severity);
    float snowfall = saturate(env.snow_load);
    PartId body = asset.register_part("Body panels", "vehicle.body");
    PartId trim = asset.register_part("Seals and brightwork", "vehicle.trim");
    PartId window = asset.register_part("Safety glazing", "vehicle.glass");
    PartId cabin = asset.register_part("Passenger compartment", "vehicle.interior");
    PartId lamp = asset.register_part("Lamp units", "vehicle.lamp");
    PartId rubber = asset.register_part("Tires", "vehicle.tire");
    PartId wheel = asset.register_part("Wheels and brakes", "vehicle.wheel");
    PartId chassis = asset.register_part("Underbody", "vehicle.chassis");
    PartId ground = asset.register_part("Parking bay", "ground.asphalt");

    std::deque<Mesh> batches{}; // Stable while several groups are open
    Assembly group(const char* name, PartId part) {
        auto& m = batches.emplace_back();
        m.name = name;
        return {m, part};
    }
    Mat finish(const char* name, Vec3 rgb, float nir, float rough, float metal = 0, float coat = 0) {
        auto m = asset.custom_materials.get(metal > 0 ? mat_id(B::GalvanizedSteel) : mat_id(B::DarkInterior));
        m.name = name;
        m.micro_detail = MicroDetailType::None;
        m.reflectance = Spectrum12::from_rgb_and_nir(rgb, nir);
        m.weathering_tint = lerp(rgb * .8f, {.15f, .12f, .088f}, luminance(rgb) < .04f ? .11f : .4f);
        m.roughness = rough;
        m.roughness_variation = .035f;
        // A coat is index matched to its substrate, so only the outer surface
        // reflects. Rough mouldings trap much of their own reflection.
        if (metal <= 0) m.ior = coat > 0 ? 1.1f : rough > .5f ? 1.24f : 1.42f;
        m.moisture_darkening = .1f;
        m.metallic = metal;
        m.coat_weight = coat;
        m.coat_roughness = .07f;
        return asset.custom_materials.register_material(m);
    }
    // Basecoat under clearcoat. Road film dulls the coat, rain restores it.
    Mat basecoat(const char* name, Vec3 c, float flake) {
        c = lerp(c, {.019f, .014f, .012f}, burn);
        auto m = asset.custom_materials.get(mat_id(B::StandingSeamSteel));
        m.name = name;
        m.mat_class = MaterialClass::OpaqueDielectric;
        m.micro_detail = MicroDetailType::None;
        m.reflectance = Spectrum12::from_rgb_and_nir(c, .05f + .84f * (c.x * .5f + c.y * .35f + c.z * .15f));
        m.weathering_tint = lerp(c, {.16f, .145f, .12f}, .08f);
        m.ior = 1.04f; // Binder and clearcoat are index matched
        m.moisture_darkening = .06f;
        m.metallic = flake * (1 - burn);
        m.roughness = .3f + .1f * wear + .4f * burn;
        m.roughness_variation = .04f;
        m.coat_weight = (.97f - .16f * wear) * (1 - burn);
        m.coat_roughness = .032f + .05f * wear * (1 - wet);
        m.bump_strength = 0;
        m.anisotropy = 0;
        return asset.custom_materials.register_material(m);
    }
    Mat pane(const char* name, Vec3 tint, float nir) {
        auto m = asset.custom_materials.get(mat_id(B::ArchitecturalGlass));
        m.name = name;
        m.transmittance = Spectrum12::from_rgb_and_nir(tint * (1 - .8f * burn), nir);
        return asset.custom_materials.register_material(m);
    }
    Mat clear = pane("clear_polycarbonate", {.9f, .92f, .92f}, .88f);
    Mat glass = pane("laminated_safety_glass", {.66f, .76f, .745f}, .4f);
    Mat privacy = pane("smoked_safety_glass", {.17f, .19f, .195f}, .17f);
    Mat redLens = pane("ruby_lens", {.66f, .012f, .01f}, .7f);
    Mat black = finish("void_black", {.004f, .004f, .004f}, .009f, .95f);
    Mat plastic = finish("grained_black_abs", {.0125f, .013f, .0145f}, .04f, .56f);
    Mat gloss = finish("piano_black", {.007f, .0075f, .009f}, .02f, .2f, 0, .8f);
    Mat chrome = finish("bright_chromium", {.6f, .62f, .635f}, .66f, .09f, .98f);
    Mat alloy = finish("lacquered_alloy", {.43f, .44f, .452f}, .52f, .27f, .82f, .3f);
    Mat graphite = finish("satin_graphite", {.066f, .069f, .075f}, .12f, .36f, .72f);
    Mat steel = finish("bare_steel", {.27f, .262f, .25f}, .33f, .43f, .8f);
    Mat red = finish("ruby_reflex", {.42f, .01f, .009f}, .4f, .24f, 0, .7f);
    Mat amber = finish("amber_reflex", {.7f, .17f, .008f}, .5f, .26f, 0, .6f);
    Mat white = finish("opal_diffuser", {.68f, .7f, .7f}, .7f, .3f, 0, .5f);
    Mat snow = finish("settled_snow", {.822f, .86f, .907f}, .747f, .88f);
    Mat tireWall = finish("tire_sidewall", Vec3(.0165f - .006f * wet), .045f, .78f - .3f * wet);
    Mat tireTread = finish("tire_tread", Vec3(.027f - .01f * wet), .055f, .86f - .3f * wet);

    template <class F, class K> void drift(Assembly a, Vec2 lo, Vec2 hi, F surface, K inside, float depth) {
        if (snowfall <= 0) return;
        a.sheet(lo, hi, .03f, snow, [&](Vec2 q) {
            float h = depth * snowfall * smoothstep(0, .1f, inside(q));
            Vec3 p = surface(q);
            return p + Z * (h * (1 + .2f * gradient_noise(p * 6) + .07f * gradient_noise(p * 25)));
        }, inside);
    }

    // Wheel modelled about its axle, with the street face towards +Y.
    struct WheelStyle {
        int spokes = 10;
        float width = .03f;   // Half width at the rim
        float dish = .03f;    // Hub recess behind the rim face
        float split = 0;      // Half gap of paired spokes
        bool steelie = false; // Pressed disc with hand holes
        Mat face, side;
        Mat caliper;
    };
    uint32_t wheelPrototype(const char* name, Tyre t, WheelStyle style) {
        Prototype proto;
        proto.name = name;
        Assembly a{proto.meshes.emplace_back(), rubber, {}, {}};
        float axle = t.radius - .012f, w = t.section * .5f, rim = t.rim;
        auto radial = [](float a) { return Vec3{std::sin(a), 0, std::cos(a)}; };
        // The sidewall bulges beside the flattened contact patch.
        auto loaded = [&](float a, float y, float r) {
            Vec3 p = radial(a) * r + Y * y;
            p.y *= 1 + .05f * bell((p.z + axle) / .055f);
            p.z = std::max(-axle, p.z);
            return p;
        };
        auto lathe = [&](Assembly b, Mat mat, std::vector<Vec2> profile, int n = 128) {
            b.patch(n, int(profile.size()) - 1, mat, [&](float u, float v) {
                Vec2 p = profile[std::lround(v * (profile.size() - 1))];
                return loaded(u * kTwoPi, p.x, p.y);
            });
        };
        for (float s : sides) {
            float h = w * s, wall = t.radius - rim;
            std::vector<Vec2> profile;
            for (int i = 0; i <= 14; i++) {
                float v = i / 14.f;
                float bulge = std::max(0.f, std::sin(kPi * std::pow(v, .8f)));
                profile.push_back({h * (.80f + .19f * std::pow(bulge, .6f) + .02f * v), t.radius - .011f - v * (wall + .006f)});
            }
            lathe(a, tireWall, profile);
            for (float k : {.16f, .31f, .74f, .86f}) {
                float r = t.radius - .011f - k * wall, y = h * (.805f + .19f * std::pow(std::max(0.f, std::sin(kPi * std::pow(k, .8f))), .6f));
                lathe(a, tireWall, {{y, r + .0025f}, {y + .0016f * s, r}, {y, r - .0025f}});
            }
            // Raised size and maker's lettering occupies two arcs of the wall.
            for (int j = 0; j < 46; j++) {
                float at = kTwoPi * j / 46;
                if (j % 23 > 13 || j % 5 == 4) continue;
                a.patch(3, 2, tireWall, [&](float u, float v) {
                    float k = lerpf(.44f, .60f, v);
                    float y = h * (.815f + .19f * std::pow(std::max(0.f, std::sin(kPi * std::pow(k, .8f))), .6f));
                    return loaded(at + .075f * u, y + .0012f * s, t.radius - k * wall);
                });
            }
        }
        lathe(a, black, {{-.82f * w, t.radius - .01f}, {.82f * w, t.radius - .01f}});
        constexpr int pitches = 58;
        for (int j = -2; j <= 2; j++)
            for (int i = 0; i < pitches; i++) {
                auto block = [&](float u, float v, float h) {
                    float y = .33f * j + .148f * (v * 2 - 1);
                    float at = kTwoPi * (i + u * .88f + .23f * std::abs(j) + .3f * v * (j < 0 ? -1 : 1)) / pitches;
                    return loaded(at, y * w, t.radius - .011f * std::pow(std::abs(y), 4.f) - h);
                };
                a.patch(3, 2, tireTread, [&](float u, float v) { return block(u, v, 0); });
                for (float k : {0.f, 1.f}) {
                    a.patch(3, 1, tireWall, [&](float u, float v) { return block(u, k, .01f * v); });
                    a.patch(2, 1, tireWall, [&](float u, float v) { return block(k, u, .01f * v); });
                }
            }

        auto b = a.as(wheel);
        float lip = .9f * w;
        lathe(b, graphite, {{-.88f * w, rim + .004f}, {-.86f * w, rim - .014f}, {-.3f * w, rim - .02f},
                            {.2f * w, rim - .034f}, {lip - .02f, rim - .024f}});
        lathe(b, style.face, {{.84f * w, rim + .011f}, {lip - .002f, rim + .013f}, {lip + .002f, rim + .009f},
                              {lip + .002f, rim + .002f}, {lip - .003f, rim - .006f}, {lip - .012f, rim - .013f},
                              {lip - .03f, rim - .021f}});
        // Vented rotor, hat and a fixed caliper.
        float disc = rim * .77f;
        b.rod(-Y * .03f, -Y * .002f, disc, steel, 72);
        lathe(b, graphite, {{-.0015f, disc - .002f}, {-.0014f, disc - .006f}}, 72);
        b.rod(-Y * .002f, Y * .028f, disc * .48f, graphite, 40);
        b.rod(-Y * .12f, -Y * .03f, .055f, graphite, 24);
        auto grip = b.local(Mat4::rotation_y(-.42f));
        grip.patch(16, 8, style.caliper, [&](float u, float v) {
            float at = (u - .5f) * .82f, k = v * 2 - 1;
            float r = disc - .028f + k * .034f;
            return Vec3{std::cos(at) * r, .014f + .03f * std::pow(1 - std::pow(std::abs(k), 5.f), .5f) *
                                               std::pow(std::max(0.f, 1 - std::pow(std::abs(2 * u - 1), 8.f)), .5f), std::sin(at) * r};
        });
        grip.box({disc + .006f, -.012f, 0}, {.026f, .062f, .15f}, style.caliper, .009f);

        float hub = lip - style.dish;
        if (style.steelie) {
            std::vector<Vec2> profile{{hub + .014f, .034f}, {hub + .014f, .062f}, {hub - .004f, .078f}, {hub - .012f, .1f},
                                      {hub + .012f, rim * .62f}, {hub + .016f, rim * .72f}, {hub + .004f, rim * .84f},
                                      {hub - .016f, rim * .93f}, {hub - .02f, rim - .02f}};
            auto disk = [&](Vec2 q) {
                float at = q.x / rim, r = q.y;
                size_t i = 1;
                while (i + 1 < profile.size() && profile[i].y < r) i++;
                Vec2 p = profile[i - 1], n = profile[i];
                float k = smoothstep(0, 1, (r - p.y) / (n.y - p.y));
                return radial(at) * r + Y * lerpf(p.x, n.x, k);
            };
            b.around(-Y).sheet({0, .034f}, {kTwoPi * rim, rim - .012f}, .008f, style.face, disk, [&](Vec2 q) {
                float cell = kTwoPi * rim / style.spokes;
                float du = q.x - (std::floor(q.x / cell) + .5f) * cell;
                return std::hypot(du * q.y / rim / 1.25f, q.y - rim * .8f) - rim * .072f;
            }, .012f);
        } else {
            for (int j = 0; j < style.spokes; j++)
                for (float d : sides) {
                    if (style.split <= 0 && d < 0) continue;
                    auto spoke = b.local(Mat4::rotation_y(kTwoPi * j / style.spokes + .17f));
                    // A crowned face with deep, slightly drafted flanks.
                    auto web = [&](float u, float v) {
                        float k = 2 * u - 1, r = lerpf(.046f, rim - .008f, v);
                        float half = style.width * (.86f + .28f * sq(2 * v - 1.1f));
                        float x = std::copysign(half * std::min(1.f, 1.14f * std::pow(std::abs(k), .72f)), k);
                        float y = hub + style.dish * std::pow(v, 1.7f) + .014f * std::sin(kPi * v) -
                                  .036f * std::pow(std::abs(k), 7.f);
                        return Vec3{x + d * style.split * smoothstep(.05f, .8f, v), y, r};
                    };
                    spoke.patch(12, 12, style.face, web, true);
                    for (float k : {.0f, 1.f})
                        spoke.patch(12, 1, style.side, [&](float v, float w) { return web(k, v) - Y * (.022f * w); });
                }
            b.patch(40, 5, style.face, [&](float u, float v) {
                float r = lerpf(.03f, .073f, v);
                return radial(u * kTwoPi) * r + Y * (hub + .005f - .022f * std::pow(v, 5.f));
            }, true);
        }
        for (int j = 0; j < 5; j++) {
            Vec3 p = radial(kTwoPi * (j + .5f) / 5) * .053f;
            b.rod(p + Y * (hub - .004f), p + Y * (hub + .0065f), .0125f, black, 14);
            b.rod(p + Y * hub, p + Y * (hub + .016f), .0088f, chrome, 6);
        }
        b.oval(Y * (hub + .004f), {.031f, .012f, .031f}, style.steelie ? graphite : gloss, .8f, 24);
        b.rod(Y * (hub + .013f), Y * (hub + .017f), .016f, chrome, 20, .012f);
        Vec3 stem = radial(1.1f) * (rim - .02f);
        b.rod(stem + Y * (lip - .03f), stem * .96f + Y * (lip + .002f), .004f, black, 8);
        for (size_t i = 0; i < a.mesh.attrs.size(); i++) {
            auto& at = a.mesh.attrs[i];
            Vec3 p = a.mesh.positions[i];
            at.height_above_ground = p.z + axle;
            at.wear = wear * .12f;
            at.sky_exposure = .15f;
            at.color_jitter = wear * (.4f * gradient_noise(p * 19) + .5f * gradient_noise(p * 55));
        }
        return asset.add_prototype(std::move(proto));
    }

    // Letters and digits raised on a pressed plate, reading along the given axis.
    void plate(Assembly a, Mat4 frame, const std::string& text, Vec3 field, Vec3 ink) {
        auto p = a.local(frame).around({-1, 0, 0});
        Mat base = finish("plate_sheeting", field, .62f, .34f, 0, .4f), inkMat = finish("plate_ink", ink, .1f, .4f);
        p.box({-.006f, 0, 0}, {.012f, .325f, .172f}, plastic, .004f);
        p.box({.002f, 0, 0}, {.006f, .305f, .152f}, base, .002f);
        float height = .064f;
        auto art = strokes(text, height, 1.42f, .7f);
        float wide = 0;
        for (Vec4 s : art) wide = std::max({wide, s.x, s.z});
        p.sheet({-.01f, -.01f}, {wide + .01f, height + .01f}, .006f, inkMat,
                [&](Vec2 q) { return Vec3{.0058f, q.x - wide / 2, q.y - .038f}; },
                [&](Vec2 q) { return .0046f - vinyl(art, q); });
        p.box({.0055f, 0, .056f}, {.001f, .17f, .012f}, inkMat, 0);
        for (float y : sides) p.rod({.004f, .1f * y, .064f}, {.008f, .1f * y, .064f}, .005f, chrome, 10);
    }
    std::string registration(const char* tag) {
        Rng rng(seed.child(tag));
        std::string out;
        for (int i = 0; i < 7; i++) {
            int k = rng.range_int(0, i < 3 ? 15 : 9);
            out += i < 3 ? "ABCDEFGHKLMNPRST"[k] : "0123456789"[k];
        }
        return out;
    }

    struct Bay {
        Vec2 half{2.75f, 1.35f};
        float drip = 1.2f; // Station of the sump
        bool stop = true;
        Vec3 stripe{.40f, .39f, .35f};
    };
    void parking(Bay bay) {
        auto& hint = asset.terrain_hint;
        hint.ground_material = hint.accent_material = mat_id(B::AsphaltWeathered);
        hint.scatter_grass = false;
        hint.slope_deg = hint.relief_amplitude = hint.accent_radius = 0;
        if (params.get_float("parking_pad", 1) <= 0) {
            hint.enabled = false;
            return;
        }
        CutoutVolume pad;
        pad.half_extents = {bay.half.x + 3, bay.half.y + 3, .1f};
        pad.target_z = -.004f;
        asset.cutouts.push_back(pad);
        auto a = group("Oil-marked asphalt bay", ground).around({0, 0, -5});
        Vec2 size = bay.half;
        a.sheet(size * -1.f, size, .045f, hint.ground_material, [&](Vec2 q) {
            float rim = std::min(size.x - std::abs(q.x), size.y - std::abs(q.y));
            return Vec3{q.x, q.y, -.006f + .006f * smoothstep(0, .12f, rim)};
        });
        Vec3 off = Rng(seed.child("asphalt")).unit_sphere() * 23;
        for (size_t i = 0; i < a.mesh.positions.size(); i++) {
            Vec3 p = a.mesh.positions[i];
            float oil = bell((p.x - bay.drip) * 2.2f) * bell(p.y * 2.6f) * smoothstep(-.35f, .3f, gradient_noise(p * 5 + off));
            auto& t = a.mesh.attrs[i];
            float edge = smoothstep(.05f, .45f, std::min(size.x - std::abs(p.x), size.y - std::abs(p.y)));
            t.moisture = .5f * oil;
            t.color_jitter = edge * .3f * gradient_noise(p * 1.8f + off) + edge * .3f * gradient_noise(p * 13 + off) - .7f * oil;
        }
        auto thermoplastic = asset.custom_materials.get(hint.ground_material);
        thermoplastic.name = "worn_bay_marking";
        thermoplastic.reflectance = Spectrum12::from_rgb_and_nir(bay.stripe, .42f);
        Mat line = asset.custom_materials.register_material(thermoplastic);
        for (float s : sides) {
            float y = s * (size.y - .14f);
            a.sheet({-size.x + .1f, y - .05f}, {size.x - .1f, y + .05f}, .014f, line,
                    [](Vec2 q) { return Vec3{q.x, q.y, .0022f}; },
                    [&](Vec2 q) {
                        Vec3 p{q.x, q.y, 0};
                        float loss = .55f * gradient_noise(p * 9 + off) + .6f * gradient_noise(p * 37 + off);
                        return std::min(.6f - wear * .5f - loss * (.55f + wear), .06f - std::abs(q.y - y));
                    });
        }
        if (bay.stop) {
            auto cast = asset.custom_materials.get(mat_id(B::WeatheredConcrete));
            cast.name = "precast_wheel_stop";
            Mat concrete = asset.custom_materials.register_material(cast);
            auto b = a.local(at({size.x - .22f, .03f, 0}) * Mat4::rotation_z(.012f));
            b.patch(8, 24, concrete, [&](float u, float v) {
                float k = 2 * u - 1, end = smoothstep(0, .035f, std::min(v, 1 - v));
                float h = .108f * std::pow(std::max(0.f, 1 - std::pow(std::abs(k), 5.f)), .6f) * (.25f + .75f * end);
                Vec3 p{-k * .078f * (1 - .28f * h / .108f), (v - .5f) * 1.8f, h - .008f};
                return p + Vec3{1, 0, 1} * (.0022f * gradient_noise(p * 40));
            });
            for (float s : sides) b.rod({0, s * .62f, .095f}, {0, s * .62f, .103f}, .012f, mat_id(B::RustedSteel), 12);
        }
        // Blown grit and leaves collect along the bay edges.
        Prototype grit, leaf;
        grit.name = "Asphalt chipping";
        grit.meshes.push_back(geom_ops::make_displaced_rock(seed.child("grit"), {.008f, .006f, .005f},
                                                            {.subdivisions = 1, .material = mat_id(B::SierraGranite), .part = ground}));
        leaf.name = "Blown leaf";
        Assembly l{leaf.meshes.emplace_back(), ground, {}, {0, 0, -1}};
        l.sheet({-.032f, -.02f}, {.032f, .02f}, .006f, mat_id(B::PonderosaNeedleDry),
                [](Vec2 q) { return Vec3{q.x, q.y, .004f + 7 * sq(q.x) + 9 * sq(q.y)}; },
                [](Vec2 q) { return .019f * (1 - sq(q.x / .032f)) * (1 + .2f * std::sin(q.x * 700)) - std::abs(q.y); });
        InstanceGroup stones, leaves;
        stones.prototype_index = asset.add_prototype(std::move(grit));
        leaves.prototype_index = asset.add_prototype(std::move(leaf));
        Rng rng(seed.child("litter"));
        int fall = 6 + int(26 * bell((env.season - .78f) / .16f));
        for (int i = 0; i < 150 + fall; i++) {
            float x = rng.range(-size.x + .1f, size.x - .1f);
            float inset = std::abs(rng.normal(0, .3f));
            float side = rng.chance(.5f) ? 1.f : -1.f;
            float yaw = rng.range(0, kTwoPi);
            float scale = rng.range(.45f, 1.25f);
            float y = side * (size.y - .08f - inset);
            if (std::abs(y) < .5f * size.y) continue;
            (i < 150 ? stones : leaves).add(at({x, y, .001f}) * Mat4::rotation_z(yaw) * Mat4::scale(scale));
        }
        asset.instances.push_back(std::move(stones));
        asset.instances.push_back(std::move(leaves));
    }

    // Road film settles on sills, tails and behind the wheels.
    void settle(std::vector<Vec2> axles, float sill, float opening) {
        for (auto& m : batches)
            if (!m.empty()) asset.meshes.push_back(std::move(m));
        batches.clear();
        Vec3 off = Rng(seed.child("dust")).unit_sphere() * 17;
        for (auto& m : asset.meshes)
            for (size_t i = 0; i < m.positions.size(); i++) {
                Vec3 p = m.positions[i];
                auto& t = m.attrs[i];
                t.height_above_ground = std::max(0.f, p.z);
                if (p.z < .02f) continue;
                float arch = 0;
                for (Vec2 c : axles) arch = std::max(arch, bell((std::hypot(p.x - c.x, p.z - c.y) - opening) / .1f));
                float film = std::exp(-6 * std::max(0.f, p.z - sill));
                float splash = saturate((film + .7f * arch) * (.6f + .55f * gradient_noise(p * 9 + off) +
                                                               .35f * gradient_noise(p * 38 + off)));
                t.wear = wear * (.015f + .36f * splash);
                t.drip_factor = wear * splash * .3f;
                t.moisture = .29f * wet * splash;
                t.color_jitter = .2f * splash * wear;
                t.sky_exposure = saturate(m.normals[i].z * .5f + .5f);
            }
    }
};

using Field = std::function<float(Vec2)>;
struct Panel {
    Region cut;
    Mat mat;
    PartId part;
};

struct CarForm {
    Shell shell;
    std::vector<Vec2> rail, crown; // Side-view roof line, then its lateral crown by fraction
    float shelf, lean, curl;
    float axleF, axleR, opening;
    Tyre tyre;
    float hoodCrown, deckCrown;
    Vec2 hip; // Front seat reference x, z
    float rearSeat;
    float floor;
    float cutaway = -1e9f; // Station where a chassis cab stops
};

struct Car : Rig, CarForm {
    Canopy canopy;
    Lid hood, deck;
    float axle, track;
    float cantWidth = .034f;
    Mat paint;
    Mat waistMat = plastic;
    float capStation = -1e9f; // Roof colour changes to capMat behind this station
    Mat capMat = 0;

    static CarForm measured(CarForm f) {
        f.shell.measure();
        return f;
    }
    Car(AssetGeometry& a, Seed s, const EnvState& e, const AssetParams& p, CarForm f, Vec3 colour, float flake)
        : Rig{a, s, e, p}, CarForm(measured(std::move(f))), canopy(shell, rail, crown, shelf, lean, curl),
          hood{shell, canopy, 0, shell.waterline(rail.front().x), shell.turn(0, 46), hoodCrown},
          deck{shell, canopy, 1, shell.waterline(rail.back().x), shell.turn(1, 46), deckCrown},
          axle(tyre.radius - .012f), track(shell.half - .024f - tyre.section * .5f),
          paint(basecoat("clearcoat_body", colour, flake)) {}

    float arch(Vec2 q, float grow = 0) const {
        float best = 1e9f;
        for (float x : {axleF, axleR}) {
            float dx = std::abs(q.x - x);
            best = std::min(best, (q.y > axle ? std::hypot(dx, q.y - axle) : dx) - opening - grow);
        }
        return best;
    }
    Vec3 skin(Vec2 q, float d = 0) const { return d == 0 ? shell.point(q) : shell.off(q, d); }
    // Local X leaves the skin, Y runs level and Z climbs it.
    Mat4 mount(Vec2 q, float d = 0) const {
        Vec3 n = shell.normal(q), t = normalize(cross(Z, n));
        return Mat4::from_basis(n, t, cross(n, t), skin(q, d));
    }
    static Region ellipse(Vec2 c, Vec2 r) {
        std::vector<Vec2> pts;
        for (int i = 0; i < 48; i++) pts.push_back(c + r * Vec2{std::cos(i * kTwoPi / 48), std::sin(i * kTwoPi / 48)});
        return Region(pts);
    }
    // Panels tile the skin with hemmed 4 mm shut lines over a dark carcass.
    void flanks(const std::vector<Panel>& panels, const std::vector<Region>& holes, float res = .0145f) {
        auto a = group("Pressed lower body", body);
        // Rows run between the lower edge and the shoulder so neither is stepped.
        float tall = shell.crest(0) - shell.bottom(0);
        Vec2 lo{std::max(-shell.limit(1), cutaway), 0}, hi{shell.limit(0), tall};
        auto at = [&](Vec2 h) {
            return Vec2{h.x, lerpf(shell.bottom(h.x), shell.crest(h.x) + .004f, h.y / tall)};
        };
        auto open = [&](Vec2 q) {
            float k = arch(q);
            for (auto& h : holes) k = std::min(k, h(q));
            return k;
        };
        auto lift = [&](Vec2 h) { return skin(at(h)); };
        for (float s : sides) {
            auto f = a.mirrored(s);
            f.sheet(lo, hi, res, paint, lift, [&](Vec2 h) {
                Vec2 q = at(h);
                float k = open(q);
                for (auto& p : panels) k = std::min(k, p.cut(q) - .0019f);
                return k;
            }, .013f);
            for (auto& p : panels)
                f.as(p.part).sheet({std::max(lo.x, p.cut.lo.x), 0}, {std::min(hi.x, p.cut.hi.x), tall}, res, p.mat, lift,
                                   [&](Vec2 h) { return std::min(open(at(h)), -p.cut(at(h)) - .0019f); }, .013f);
            f.as(chassis).sheet(lo, hi, .03f, black, [&](Vec2 h) { return skin(at(h), -.015f); },
                                [&](Vec2 h) { return open(at(h)) - .001f; });
        }
    }
    void arches(Mat liner, Mat lipMat, float lip) {
        auto a = group("Wheel housings", chassis);
        for (float s : sides) {
            auto f = a.mirrored(s);
            for (float hub : {axleF, axleR}) {
                if (hub < cutaway) continue;
                auto rim = [&](float u, float grow) {
                    float r = opening + grow, leg = axle - shell.bottom(hub);
                    float arc = kPi * r, d = u * (arc + 2 * leg) - leg;
                    if (d < 0) return Vec2{hub - r, axle + d};
                    if (d > arc) return Vec2{hub + r, axle - (d - arc)};
                    return Vec2{hub - r * std::cos(d / r), axle + r * std::sin(d / r)};
                };
                float inner = track - tyre.section * .72f;
                f.patch(90, 6, liner, [&](float u, float v) {
                    Vec3 p = skin(rim(u, .004f), -.006f);
                    p.y = lerpf(p.y, inner, v);
                    return p;
                });
                f.patch(90, 1, liner, [&](float u, float v) {
                    Vec3 p = skin(rim(u, .004f));
                    return Vec3{lerpf(p.x, hub, v), inner, lerpf(p.z, shell.bottom(hub), v)};
                });
                if (lip > 0)
                    f.as(trim).patch(90, 8, lipMat, [&](float u, float v) {
                        return skin(rim(u, v * lip), .002f + .011f * std::pow(std::max(0.f, std::sin(kPi * (.12f + .88f * v))), .6f));
                    });
                else
                    f.as(body).trim(90, .0055f, lipMat, [&](float u) { return skin(rim(u, .001f), -.002f); });
                // Half shaft, damper and lower arm in the shadow behind the wheel.
                f.rod({hub, 0, axle}, {hub, track - .06f, axle}, .024f, graphite);
                f.rod({hub + .02f, inner - .02f, axle + .34f}, {hub, track - .12f, axle - .03f}, .034f, plastic);
                f.box({hub, .3f, axle - .08f}, {.11f, .74f, .035f}, graphite, .012f);
            }
        }
    }
    void lids(float hoodGap, Mat hoodMat, const std::vector<Region>& holes = {}) {
        auto a = group("Bonnet and boot lid", body);
        for (int e : {0, 1}) {
            if (e && cutaway > -10) continue;
            auto& lid = e ? deck : hood;
            float reach = std::abs(lid.point(0, 0).x - lid.point(1, 0).x), wide = shell.half;
            auto lift = [&](Vec2 q) { return lid.point(q.x / reach, q.y / wide); };
            Vec2 lo{0, -wide}, hi{reach, wide};
            if (reach < .16f) {
                a.sheet(lo, hi, .01f, paint, lift);
                continue;
            }
            float back = std::min(.075f, .2f * reach);
            auto cut = Region::filleted({{back, -wide + hoodGap + .02f, .03f}, {back, wide - hoodGap - .02f, .03f},
                                         {reach - hoodGap * .55f, wide - hoodGap * 1.5f, .17f},
                                         {reach - hoodGap * .55f, -wide + hoodGap * 1.5f, .17f}});
            a.sheet(lo, hi, .016f, paint, lift, [&](Vec2 q) { return std::min(cut(q) - .002f, q.x - (e ? -1 : back)); }, .012f);
            a.sheet(cut.lo, cut.hi, .013f, e ? paint : hoodMat, lift, [&](Vec2 q) {
                float k = -cut(q) - .002f;
                if (!e) for (auto& h : holes) k = std::min(k, h(q));
                return k;
            }, .012f);
            a.as(trim).sheet(lo, hi, .03f, black, [&](Vec2 q) { return lift(q) - Z * .014f; });
            if (!e) // Louvred scuttle under the bonnet's trailing edge
                a.as(trim).sheet(lo, {back + .01f, wide}, .012f, plastic, [&](Vec2 q) {
                    return lift(q) - Z * (.011f + .003f * std::sin(q.y * 300) * float(std::abs(q.y) < .55f));
                });
            drift(a, lo, hi, lift, [&](Vec2 q) {
                return std::min({q.x, reach - q.x, q.y + wide * .97f, wide * .97f - q.y});
            }, .085f);
        }
    }

    // Glazing recessed in its aperture with a ceramic border and a rubber seal.
    template <class F>
    void glaze(Assembly a, const Region& r, F lift, Mat mat, float frit, float res = .025f, float bead = .0045f) {
        a.as(window).sheet(r.lo, r.hi, res, mat, [&](Vec2 q) { return lift(q, -.004f); }, [&](Vec2 q) { return -r(q); });
        if (frit > 0)
            a.as(trim).sheet(r.lo, r.hi, .014f, gloss, [&](Vec2 q) { return lift(q, -.0075f); }, [&](Vec2 q) {
                float d = -r(q);
                return std::min(d, frit - d);
            });
        a.as(trim).bead(r, bead, black, [&](Vec2 q) { return lift(q, -.001f); }, .02f, 6);
    }
    // Opening between two raked pillars, each given as a station and slope.
    Region daylight(Vec2 front, Vec2 rear, float over, float under, float radius) const {
        auto field = [=, this](Vec2 q) {
            float h = q.y - canopy.belt(q.x);
            float k = both(canopy.outline(q) + over, under - h, radius);
            k = both(k, q.x - front.x - front.y * h, radius);
            return both(k, rear.x + rear.y * h - q.x, radius);
        };
        // Seed the trace from the deepest interior point.
        Vec2 seed;
        float best = 1;
        for (int i = 1; i < 60; i++)
            for (int j = 1; j < 12; j++) {
                float x = lerpf(rear.x, front.x, i / 60.f);
                Vec2 p{x, lerpf(canopy.belt(x), canopy.rz(canopy.station(x)), j / 12.f)};
                // Favour the middle so rays reach both ends evenly.
                float k = field(p) + .06f * std::abs(i / 30.f - 1);
                if (k < best) best = k, seed = p;
            }
        return Region::traced(seed, 2.4f, field, 420);
    }
    void glasshouse(const std::vector<Region>& windows, const std::vector<Mat>& panes, const Region& dlo, Vec2 screen,
                    Vec2 rearGlass, Mat roofMat, Mat pillarMat, const std::vector<Region>& roofCuts = {}) {
        auto a = group("Glasshouse", body);
        float w = cantWidth;
        auto lift = [&](Vec2 q, float d = 0) { return canopy.loft(q, d); };
        auto aperture = [&](Vec2 r, float inset) {
            std::vector<Vec3> c;
            constexpr int n = 24;
            for (int i = 0; i <= n; i++) {
                float at = lerpf(r.x, r.y, i / float(n));
                c.push_back({at, canopy.span(at) - inset, i % n ? 0.f : .06f});
            }
            for (int i = n; i >= 0; i--) c.push_back({c[i].x, -c[i].y, c[i].z});
            return Region::filleted(c);
        };
        auto front = aperture(screen, w - .004f);
        float end = cutaway > -10 ? canopy.station(cutaway) : canopy.total;
        bool back = cutaway < -10;
        auto rear = back ? aperture(rearGlass, w - .004f) : front;
        float wide = 0, stop = back ? rearGlass.x : end;
        for (int i = 0; i <= 40; i++) wide = std::max(wide, canopy.span(end * i / 40));
        float change = capMat ? canopy.station(capStation) : end;
        auto skinned = [&](Vec2 q) {
            float k = std::min({canopy.span(q.x) - w + .007f - std::abs(q.y), front(q), rear(q)});
            for (auto& c : roofCuts) k = std::min(k, c(q));
            return k;
        };
        a.sheet({0, -wide}, {change, wide}, .021f, roofMat, [&](Vec2 q) { return lift(q); }, skinned, .012f);
        if (change < end) a.sheet({change, -wide}, {end, wide}, .021f, capMat, [&](Vec2 q) { return lift(q); }, skinned, .012f);
        glaze(a, front, lift, glass, .045f);
        if (back) glaze(a, rear, lift, privacy, .035f);
        drift(a, {screen.y, -wide}, {stop, wide}, [&](Vec2 q) { return lift(q); }, [&](Vec2 q) {
            return std::min({canopy.span(q.x) - w - std::abs(q.y), q.x - screen.y, stop - q.x});
        }, .12f);
        float base = canopy.trace(0).x, tail = std::max(canopy.trace(canopy.total).x, cutaway);
        Vec2 lo{tail, 1e9f}, hi{base, 0};
        for (int i = 0; i <= 40; i++) {
            float x = lerpf(tail, base, i / 40.f);
            lo.y = std::min(lo.y, canopy.belt(x) - .02f);
            hi.y = std::max(hi.y, canopy.rz(canopy.station(x)));
        }
        auto flank = [&](Vec2 q, float d = 0) { return canopy.side(q, d); };
        for (float s : sides) {
            auto f = a.mirrored(s);
            f.patch(130, 6, roofMat, [&](float u, float v) { return canopy.cant(change * u, v, w); });
            if (change < end) f.patch(40, 6, capMat, [&](float u, float v) { return canopy.cant(lerpf(change, end, u), v, w); });
            f.sheet(lo, hi, .0155f, pillarMat, [&](Vec2 q) { return flank(q); }, [&](Vec2 q) {
                return std::min({-canopy.outline(q) - w + .007f, dlo(q), q.y - canopy.belt(q.x) + .02f});
            }, .01f);
            // Waist seal closes the step between shoulder and glass.
            f.as(trim).patch(90, 3, waistMat, [&](float u, float v) {
                float x = lerpf(tail, base, u);
                Vec3 p = lerp(shell.shoulder(x) + Vec3{0, .002f, -.004f}, canopy.side({x, canopy.belt(x) + .012f}, .003f), v);
                return p + Z * (.004f * std::sin(kPi * v));
            });
            // Door frames and pillar cappings sit behind flush glass.
            f.as(trim).sheet(dlo.lo, dlo.hi, .008f, gloss, [&](Vec2 q) { return flank(q, -.007f); }, [&](Vec2 q) {
                float k = -dlo(q);
                for (auto& r : windows) k = std::min(k, r(q));
                return k;
            });
            for (size_t i = 0; i < windows.size(); i++)
                glaze(f, windows[i], [&](Vec2 q, float d) { return flank(q, d - .003f); }, panes[i], 0, .03f, .003f);
        }
    }
    void wipers(float r0, float reach) {
        auto a = group("Wipers", trim);
        for (float y : {.56f, -.12f}) {
            auto on = [&](Vec2 q, float d) { return canopy.loft(q, d); };
            Vec2 pivot{r0 - .02f, y}, tip{r0 + .105f, y - reach * .93f}, mid = pivot + (tip - pivot) * .52f;
            Vec2 lead{r0 + .055f, y + .02f};
            a.trim(26, .0065f, plastic, [&](float u) { return on(lead + (tip - lead) * u, .010f); }, 6, .6f);
            a.trim(26, .003f, black, [&](float u) { return on(lead + (tip - lead) * u, .003f); }, 5);
            a.trim(16, .0085f, plastic, [&](float u) {
                return on(pivot + (mid - pivot) * u, .014f + .02f * std::sin(kPi * u));
            }, 8, .6f);
            a.rod(on(pivot, -.01f), on(pivot, .026f), .015f, plastic, 16);
        }
    }

    // Side of a lamp or duct behind a cut line.
    void wall(Assembly f, const Region& r, Mat mat, float depth, float back = 1) const {
        Vec2 c = (r.lo + r.hi) * .5f;
        f.patch(int(r.perimeter() / .012f), 4, mat, [&](float u, float v) {
            Vec2 q = r.along(u);
            return skin(c + (q - c) * lerpf(1, back, v), -depth * v);
        });
    }
    static Region inset(const Region& r, float d) {
        return Region::traced((r.lo + r.hi) * .5f, 2, [&](Vec2 q) { return r(q) + d; });
    }
    Field crowned(const Region& r) const {
        return [&r](Vec2 q) { return .004f * smoothstep(0, .02f, -r(q)) - .002f; };
    }
    void headlamp(Assembly f, const Region& r, const std::vector<Vec3>& units, float from, float to) const {
        wall(f, r, gloss, .075f, .93f);
        f.sheet(r.lo, r.hi, .014f, gloss, [&](Vec2 q) { return skin(q, -.055f); }, [&](Vec2 q) { return -r(q); });
        for (int k = 1; k < 6; k++) {
            float z = lerpf(r.lo.y, r.hi.y, k / 6.f);
            f.sheet({r.lo.x, z - .003f}, {r.hi.x, z + .003f}, .012f, chrome, [&](Vec2 q) { return skin(q, -.045f); },
                    [&](Vec2 q) { return -r(q) - .008f; });
        }
        for (Vec3 u : units) {
            float k = u.z;
            auto b = f.local(mount({u.x, u.y}, -.03f));
            auto turn = [](float a, float r) { return Vec3{0, r * std::cos(a * kTwoPi), r * std::sin(a * kTwoPi)}; };
            b.patch(40, 8, chrome, [&](float a, float v) {
                return turn(a, k * lerpf(1, .62f, v)) - X * (.034f * std::sin(v * kHalfPi));
            });
            b.trim(40, k * .07f, graphite, [&](float a) { return turn(a, k * 1.03f) + X * .002f; });
            b.rod({-.05f, 0, 0}, {-.02f, 0, 0}, k * .64f, graphite, 32);
            b.oval({-.02f, 0, 0}, {k * .42f, k * .59f, k * .59f}, chrome, 1, 32);
            b.oval({-.016f, 0, 0}, {k * .45f, k * .61f, k * .61f}, clear, 1, 32);
        }
        auto ring = inset(r, .013f);
        f.trim(70, .0062f, white, [&](float t) { return skin(ring.along(lerpf(from, to, t)), -.02f); }, 10);
        auto swell = crowned(r);
        f.sheet(r.lo, r.hi, .013f, clear, [&](Vec2 q) { return skin(q, swell(q)); }, [&](Vec2 q) { return -r(q); });
        f.as(trim).bead(r, .0028f, black, [&](Vec2 q) { return skin(q, -.001f); }, .016f, 6);
    }
    // Recess behind an aperture filled by a bar or mesh screen.
    enum class Screen { Bars, Mesh, Hex, Vanes };
    void intake(Assembly f, const Region& r, Screen kind, float pitch, Mat bar, float depth = .05f) const {
        wall(f, r, plastic, depth);
        Vec2 hi{std::min(r.hi.x, shell.limit(0)), r.hi.y};
        f.sheet(r.lo, hi, .025f, black, [&](Vec2 q) { return skin(q, -depth); }, [&](Vec2 q) { return -r(q) + .002f; });
        auto cell = [](float v) { return std::abs(v - std::round(v)); };
        float mid = shell.limit(0);
        auto web = [&](Vec2 q) {
            float a = (q.y - r.lo.y) / pitch, b = (q.x - mid) / pitch;
            if (kind == Screen::Bars) return pitch * (cell(a + .5f) - .3f);
            if (kind == Screen::Vanes) return pitch * (cell(b + .5f) - .37f);
            if (kind == Screen::Mesh) return pitch * (std::max(cell(a + .5f * b), cell(a - .5f * b)) - .36f);
            float row = std::floor(a), best = 9;
            for (float k : {row, row + 1}) {
                float dx = 1.155f * cell(b / 1.155f + .5f * (int(std::abs(k)) % 2)), dy = std::abs(a - k);
                best = std::min(best, std::max(dx, .5f * dx + .866f * dy));
            }
            return pitch * (best - .46f);
        };
        bool bars = kind == Screen::Bars || kind == Screen::Vanes;
        f.sheet(r.lo, hi, bars ? .009f : pitch * .27f, bar, [&](Vec2 q) {
            return skin(q, -.012f - (kind == Screen::Bars   ? .006f * std::cos((q.y - r.lo.y) / pitch * kTwoPi)
                                     : kind == Screen::Vanes ? .006f * std::cos((q.x - mid) / pitch * kTwoPi)
                                                             : 0));
        }, [&](Vec2 q) { return std::min(-r(q) + .002f, web(q)); }, kind == Screen::Bars ? .02f : .007f);
    }
    // Finger recess behind a bow handle. The recess is one of the body holes.
    Region cup(Vec2 q) const { return ellipse(q, {.068f, .029f}); }
    void handle(Assembly f, Vec2 q, Mat grip) const {
        auto r = cup(q);
        f.as(body).sheet(r.lo - Vec2(.004f), r.hi + Vec2(.004f), .005f, paint, [&](Vec2 p) {
            float k = 1 - sq((p.x - q.x) / .068f) - sq((p.y - q.y) / .029f);
            return skin(p, -.001f - .021f * std::max(0.f, k));
        }, [&](Vec2 p) { return .002f - r(p); });
        auto h = f.as(trim).local(mount(q));
        h.trim(30, .0125f, grip, [](float t) {
            float k = 2 * t - 1;
            return Vec3{-.004f + .037f * std::pow(std::max(0.f, 1 - std::pow(std::abs(k), 6.f)), .5f), -.106f * k, .003f};
        }, 12, .62f);
    }
    void fin(float r, Mat mat) {
        auto a = group("Antenna fin", trim);
        a.patch(30, 12, mat, [&](float u, float v) {
            float t = u * kTwoPi, k = std::pow(1 - v, .75f);
            return canopy.loft({r - std::cos(t) * .085f * k + .06f * v, std::sin(t) * .033f * k}, .064f * std::pow(v, .8f) - .003f);
        });
    }
    void mirrors(float x, Mat cap, Vec3 size = {.07f, .112f, .072f}) {
        auto a = group("Door mirrors", trim);
        for (float s : sides) {
            auto f = a.mirrored(s);
            Vec3 base = canopy.side({x, canopy.belt(x) + .02f}), c = base + Vec3{0, size.y + .075f, .085f};
            f.patch(20, 10, plastic, [&](float u, float v) {
                float t = u * kTwoPi, w = lerpf(1, .55f, v);
                Vec3 p = lerp(base - Y * .02f, c + Vec3{.015f, -size.y * .55f, -size.z * .5f}, v);
                return p + Vec3{std::cos(t) * .058f * w, 0, std::sin(t) * .024f * w};
            });
            // Bluff outer face, drawn-in edge and glass set into the rear.
            auto dome = [&](float u, float v) {
                auto soft = [](float k) { return std::copysign(std::pow(std::abs(k), .72f), k); };
                float t = u * kTwoPi, r = std::pow(v, .6f), y = soft(std::cos(t)) * r, z = soft(std::sin(t)) * r;
                return c + Vec3{size.x * (1.5f * std::sqrt(std::max(0.f, 1 - v * v)) - .45f) - .02f * y, y * size.y,
                                z * size.z * (1 - .12f * y)};
            };
            f.patch(48, 16, cap, dome);
            auto seam = [&](float u, float v) {
                Vec3 e = dome(u, 1);
                return lerp(e, c + (e - c) * Vec3{1, .91f, .88f} + X * .012f, v);
            };
            f.patch(48, 3, plastic, seam);
            f.patch(48, 6, chrome, [&](float u, float v) {
                Vec3 e = seam(u, 1);
                return lerp(e, Vec3{e.x, c.y, c.z}, v);
            });
            f.trim(14, .004f, white, [&](float t) {
                float k = lerpf(-.1f, .16f, t);
                return dome(k < 0 ? 1 + k : k, .82f) + X * .001f;
            }, 6);
        }
    }

    void seat(Assembly a, Vec3 hip, Mat hide, Mat stitch, float width = .5f, bool bench = false) const {
        // Cushion and backrest share a padded section with raised bolsters.
        auto pad = [&](Vec3 from, Vec3 to, Vec3 out, float w, float thick) {
            a.patch(24, 16, hide, [&](float u, float v) {
                auto soft = [](float k) { return std::copysign(std::pow(std::abs(k), .6f), k); };
                float t = u * kTwoPi, y = soft(std::cos(t)), d = soft(std::sin(t));
                float end = std::pow(std::max(0.f, 1 - std::pow(std::abs(2 * v - 1), 7.f)), .4f);
                float side = smoothstep(.55f, .86f, std::abs(y)) * float(d > 0);
                float groove = .006f * std::pow(std::abs(std::sin(v * 5 * kPi)), .25f) * (1 - side);
                return lerp(from, to, v) + Y * (y * w * .5f * (.9f + .1f * end)) +
                       out * (d * thick * .5f * end + (bench ? .012f : .04f) * side * end + groove);
            });
        };
        pad(hip + Vec3{-.02f, 0, -.02f}, hip + Vec3{.46f, 0, .055f}, Z, width, .15f);
        pad(hip + Vec3{0, 0, .02f}, hip + Vec3{-.17f, 0, .62f}, normalize(Vec3{.96f, 0, .28f}), width * .96f, .13f);
        for (float y : bench ? std::vector<float>{-.3f * width, .3f * width} : std::vector<float>{0}) {
            Vec3 top = hip + Vec3{-.175f, y, .72f};
            for (float d : sides) a.rod(top + Vec3{0, d * .06f, -.16f}, top + Y * (d * .06f), .006f, chrome, 8);
            a.oval(top, {.05f, .13f, .085f}, hide, .62f, 24);
        }
        for (float d : sides)
            a.trim(20, .0025f, stitch, [&](float t) {
                return lerp(hip + Vec3{.07f, 0, .06f}, hip + Vec3{-.095f, 0, .6f}, t) + Y * (d * width * .3f);
            }, 5);
    }
    void interior(Mat hide, Mat stitch, Mat soft, bool secondRow = true) {
        auto a = group("Cabin", cabin);
        float cowl = canopy.trace(0).x, end = std::max(canopy.trace(canopy.total).x, cutaway), belt = canopy.belt(hip.x);
        float w = canopy.side({hip.x, belt}).y;
        a.box({(cowl + end) / 2 + .1f, 0, floor}, {cowl - end - .4f, 2 * w - .3f, .04f}, soft, .01f);
        for (float s : sides) {
            auto f = a.mirrored(s).around({0, 5, .6f});
            f.sheet({end + .05f, floor}, {cowl - .06f, belt + .1f}, .05f, soft, [&](Vec2 q) {
                float top = canopy.belt(q.x), z = std::min(q.y, top + .002f), y = canopy.side({q.x, top}).y - .035f;
                float rest = .05f * smoothstep(top - .3f, top - .22f, z) * (1 - smoothstep(top - .21f, top - .16f, z));
                return Vec3{q.x, y - .05f - rest + .05f * smoothstep(top - .12f, top, z), z};
            });
            f.box({hip.x + .28f, w - .15f, belt - .2f}, {.1f, .012f, .02f}, chrome, .004f);
        }
        // Dash top rolls over into the instrument face.
        float face = cowl - .56f, high = belt + .02f;
        a.patch(48, 26, soft, [&](float u, float v) {
            float y = (2 * u - 1) * (w - .045f);
            Vec3 k[5]{{cowl - .02f, y, high - .05f}, {cowl - .3f, y, high + .015f}, {face + .04f, y, high + .005f},
                      {face, y, high - .07f}, {face + .16f, y, high - .36f}};
            int i = std::min(3, int(v * 4));
            float cowling = bell((y - .37f) / .2f) * bell((v - .45f) / .16f);
            return lerp(k[i], k[i + 1], smoothstep(0, 1, v * 4 - i)) + Vec3{-.03f, 0, .05f} * cowling;
        });
        a.box({face - .004f, 0, high - .13f}, {.02f, 1.5f * w, .012f}, chrome, .003f);
        a.box({face - .012f, 0, high + .035f}, {.018f, .27f, .155f}, gloss, .006f);
        a.box({face - .03f, .37f, high + .012f}, {.02f, .3f, .1f}, gloss, .006f);
        for (float y : {-.17f, .17f, .66f, -.66f})
            a.box({face - .004f, y * w / .78f, high - .085f}, {.024f, .13f, .045f}, graphite, .008f);
        a.box({hip.x + .16f, 0, floor + .19f}, {1.02f, .2f, .3f}, soft, .04f);
        a.rod({hip.x + .36f, 0, floor + .33f}, {hip.x + .39f, 0, floor + .45f}, .017f, gloss, 14, .024f);
        a.box({hip.x - .1f, 0, floor + .36f}, {.34f, .19f, .06f}, hide, .025f);
        auto steer = a.local(at({face - .13f, .37f, high - .055f}) * Mat4::rotation_y(-.42f));
        steer.trim(56, .0155f, plastic, [](float u) {
            return Vec3{0, .182f * std::cos(kTwoPi * u), .178f * std::sin(kTwoPi * u)};
        }, 12);
        steer.rod({.02f, 0, 0}, {.17f, 0, 0}, .036f, plastic);
        steer.oval({.012f, 0, -.006f}, {.03f, .078f, .062f}, plastic, .6f);
        for (Vec3 p : {Y, -Y, -Z})
            steer.trim(8, .014f, graphite, [&](float t) { return p * lerpf(.05f, .176f, t) + X * (.012f * (1 - t)); }, 8);
        for (float s : sides) {
            seat(a, {hip.x, s * .37f, hip.y}, hide, stitch);
            a.trim(20, .012f, black, [&](float t) {
                return Vec3{hip.x - .24f + .02f * t, s * (w - .12f), lerpf(floor + .1f, hip.y + .7f, t)};
            }, 6, .15f);
            if (secondRow) seat(a, {rearSeat, s * .33f, hip.y + .015f}, hide, stitch, .64f, true);
        }
        if (secondRow) a.box({rearSeat - .5f, 0, hip.y + .36f}, {.46f, 2 * w - .2f, .03f}, soft, .012f);
        Vec3 m = canopy.loft({canopy.station(rail.front().x - .74f), 0}, -.05f);
        a.oval(m, {.02f, .125f, .036f}, plastic, .6f, 24);
        a.oval(m - X * .009f, {.014f, .115f, .029f}, chrome, .6f, 24);
        a.rod(m, m + Vec3{.03f, 0, .06f}, .009f, plastic);
    }
    // Pale headlining keeps daylight in the cabin.
    void headlining(float from, float to, float half) {
        Mat felt = finish("headlining", {.33f, .32f, .3f}, .4f, .92f);
        group("Headlining", cabin).sheet({canopy.station(from), -half}, {canopy.station(to), half}, .06f, felt,
                                         [&](Vec2 q) { return canopy.loft(q, -.035f); });
    }
    void underbody() {
        auto a = group("Floorpan, sump and exhaust", chassis);
        float z = shell.bottom(0) + .015f, inner = track - tyre.section * .72f;
        float tail = std::max(-shell.limit(1), cutaway);
        // Pan follows the plan of the lower edge and narrows between the wheels.
        a.around({0, 0, 5}).patch(180, 8, black, [&](float u, float v) {
            float s = lerpf(tail, shell.limit(0), u);
            Vec3 p = skin({s, shell.bottom(s) + .008f}, -.008f);
            if (arch({s, axle}) < .01f) p.y = inner;
            p.y *= 2 * v - 1;
            return p + Z * (.02f * (1 - std::pow(std::abs(2 * v - 1), 6.f)));
        });
        a.box({axleF - .1f, .1f, z + .02f}, {.5f, .5f, .08f}, graphite, .02f);
        a.trim(40, .026f, steel, [&](float t) {
            return Vec3{lerpf(axleF - .4f, std::max(tail, axleR - .55f), t), .16f + .22f * smoothstep(.55f, .8f, t), z + .02f};
        }, 12);
    }
    void wheels(WheelStyle style, float steer) {
        InstanceGroup g;
        g.prototype_index = wheelPrototype("Road wheel", tyre, style);
        float turn = deg_to_rad(clampf(params.get_float("wheel_turn_deg", steer), -28, 28));
        for (float hub : {axleF, axleR})
            for (float s : sides)
                g.add(at({hub, s * track, axle}) * Mat4::rotation_z((hub == axleF ? turn : 0) + (s < 0 ? kPi : 0)));
        asset.instances.push_back(std::move(g));
    }
};

// Medium-duty cab on a ladder frame, with a body built behind it.
struct Truck : Car {
    using Car::Car;
    void axles(uint32_t front, uint32_t rear, float frontTrack, std::array<float, 2> duals, float rearAxle, float steer) {
        InstanceGroup f, r;
        f.prototype_index = front;
        r.prototype_index = rear;
        float turn = deg_to_rad(clampf(params.get_float("wheel_turn_deg", steer), -28, 28));
        for (float s : sides) {
            float flip = s < 0 ? kPi : 0;
            f.add(at({axleF, s * frontTrack, axle}) * Mat4::rotation_z(turn + flip));
            // The inner tyre of each pair faces the frame.
            r.add(at({rearAxle, s * duals[0], axle}) * Mat4::rotation_z(flip));
            r.add(at({rearAxle, s * duals[1], axle}) * Mat4::rotation_y(.6f) * Mat4::rotation_z(flip + kPi));
        }
        asset.instances.push_back(std::move(f));
        asset.instances.push_back(std::move(r));
    }
    void frame(float from, float to, float z, float rearAxle) {
        auto a = group("Ladder frame and driveline", chassis);
        for (float s : sides) {
            a.box({(from + to) / 2, s * .42f, z}, {to - from, .07f, .2f}, graphite, .006f);
            a.trim(20, .035f, graphite, [&](float t) { return Vec3{rearAxle + (t - .5f) * 1.3f, s * .55f, z - .12f - .09f * std::sin(kPi * t)}; }, 6, 1.4f);
            a.rod({rearAxle, s * .3f, axle}, {rearAxle, s * .95f, axle}, .055f, graphite);
        }
        for (float x = from + .3f; x < to; x += .85f) a.box({x, 0, z}, {.07f, .84f, .12f}, graphite, .005f);
        a.oval({rearAxle, 0, axle}, {.19f, .2f, .17f}, graphite, .9f, 24);
        a.rod({rearAxle, 0, axle}, {axleF - .6f, 0, z - .05f}, .045f, steel, 16);
    }
    static void hoop(Assembly a, Vec3 c, Vec2 r, float tube, Mat mat) {
        a.trim(56, tube, mat, [=](float t) { return c + Vec3{r.x * std::cos(t * kTwoPi), 0, r.y * std::sin(t * kTwoPi)}; }, 8);
    }
};

// Moulded coach body: a side-view profile extruded across the vehicle with a
// constant rolled edge between the flat sides and the wrapped nose and roof.
struct Coach {
    Region profile;
    float half, roll, crown;
    Vec2 inward(float t) const {
        Vec2 a = profile.along(t - .0009f), b = profile.along(t + .0009f), d = b - a;
        Vec2 n{-d.y / length(d), d.x / length(d)};
        return profile(profile.along(t) + n * .01f) < 0 ? n : n * -1.f;
    }
    Vec3 edge(float t, float beta) const {
        Vec2 p = profile.along(t) + inward(t) * (roll * (1 - std::sin(beta)));
        return {p.x, half - roll * (1 - std::cos(beta)), p.y};
    }
    Vec3 skin(float t, float v) const {
        Vec2 n = inward(t), p = profile.along(t) - n * (crown * (1 - v * v) * float(n.y < -.3f));
        return {p.x, v * (half - roll), p.y};
    }
    Vec3 side(Vec2 q, float d = 0) const { return {q.x, half + d, q.y}; }
};

CarForm form() {
    CarForm f;
    f.shell.half = 1.0f;
    f.shell.roll = .06f;
    f.shell.power = 3.3f;
    f.shell.corner = {3.92f, 3.f};
    f.shell.top = Spline({{.2f, 1.47f}, {2.4f, 1.46f}, {3.2f, 1.45f}, {3.7f, 1.42f}, {4.1f, 1.36f}, {4.6f, 1.27f}, {5.4f, 1.235f}});
    f.shell.bottom = Spline({{.2f, .5f}, {2.4f, .5f}, {3.2f, .5f}, {4.2f, .47f}, {5.4f, .45f}});
    f.shell.face[0] = Spline({{.42f, 4.60f}, {.55f, 4.67f}, {.72f, 4.695f}, {.95f, 4.685f}, {1.12f, 4.65f}, {1.25f, 4.58f}});
    f.shell.face[1] = Spline({{.3f, 4.f}, {.8f, 4.02f}, {1.4f, 4.f}});
    f.axleF = 3.7f;
    f.axleR = -50;
    f.tyre = {.378f, .225f, .213f};
    f.opening = .445f;
    f.shell.relief = [](float s, float z) {
        float d = std::hypot(s - 3.7f, z - .366f) - .445f;
        return -.03f * sq(1 - saturate((z - .48f) / .25f)) - .03f * sq(saturate((z - 1.05f) / .35f)) -
               .012f * bell((z - .95f) / .16f) * (1 - smoothstep(3.1f, 3.4f, s)) + .025f * bell((d - .015f) / .1f) +
               .01f * bell((z - 1.24f) / .05f) * (1 - smoothstep(3.7f, 4.2f, s));
    };
    f.rail = {{3.50f, 0}, {3.30f, 1.72f}, {3.08f, 1.98f}, {2.84f, 2.1f}, {2.35f, 2.13f}, {1.6f, 2.1f}, {1.f, 1.9f}, {.6f, 0}};
    f.crown = {{0, .16f}, {.1f, .12f}, {.22f, .07f}, {.4f, .05f}, {1, .04f}};
    f.shelf = .018f;
    f.lean = .2f;
    f.curl = .16f;
    f.hoodCrown = .05f;
    f.deckCrown = 0;
    f.hip = {2.62f, 1.02f};
    f.rearSeat = 0;
    f.floor = .72f;
    f.cutaway = 2.34f;
    return f;
}

bool generate(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& asset) {
    asset = {};
    asset.asset_name = "camper_rv_motorhome";
    asset.category = "vehicle.recreational";
    Vec3 gelcoat{params.get_float("paint_r", .65f), params.get_float("paint_g", .65f), params.get_float("paint_b", .63f)};
    Truck car(asset, seed, env, params, form(), clamp(gelcoat, 0, 1), 0);
    auto& shell = car.shell;
    auto& canopy = car.canopy;
    float nose = shell.limit(0);
    PartId coachPart = asset.register_part("Fibreglass coach body", "vehicle.body");
    PartId roofPart = asset.register_part("Roof equipment", "vehicle.roof_equipment");
    PartId cargo = asset.register_part("Ladder, rack and bicycle", "vehicle.cargo");
    Mat paint = car.paint;
    Mat navy = car.finish("navy_vinyl_graphic", {.012f, .025f, .07f}, .08f, .3f, 0, .6f);
    Mat warm = car.finish("warm_grey_vinyl_graphic", {.24f, .215f, .185f}, .28f, .32f, 0, .5f);
    Mat accent = car.finish("copper_vinyl_graphic", {.3f, .115f, .035f}, .4f, .32f, 0, .5f);
    Mat membrane = car.finish("roof_membrane", {.5f, .495f, .47f}, .5f, .72f);
    auto weathered = asset.custom_materials.get(membrane);
    weathered.micro_detail = MicroDetailType::MembraneRoof;
    weathered.bump_strength = .04f;
    weathered.bump_scale = 6;
    asset.custom_materials.set_material(weathered);
    Mat sealant = car.finish("lap_sealant", {.52f, .51f, .47f}, .5f, .6f);
    Mat shroud = car.finish("ac_shroud_abs", {.56f, .56f, .54f}, .55f, .48f, 0, .15f);
    Mat awningSkin = car.finish("awning_vinyl", {.06f, .068f, .08f}, .1f, .62f);
    Mat hatchMat = car.finish("moulded_hatch", {.55f, .55f, .53f}, .54f, .45f);

    auto cut = Region::filleted;
    auto headlamp = cut({{4.02f, 1.18f, .03f}, {nose - .52f, 1.20f, .03f}, {nose - .52f, .96f, .04f}, {4.12f, .97f, .05f}});
    auto grille = cut({{nose - .49f, 1.19f, .04f}, {nose + .49f, 1.19f, .04f}, {nose + .47f, .86f, .05f}, {nose - .47f, .86f, .05f}});
    auto lower = cut({{nose - .50f, .66f, .03f}, {nose + .50f, .66f, .03f}, {nose + .50f, .55f, .03f}, {nose - .50f, .55f, .03f}});
    auto door = cut({{3.24f, 1.7f, 0}, {3.24f, .98f, .1f}, {3.16f, .60f, .05f}, {2.45f, .60f, .04f}, {2.45f, 1.7f, 0}});
    auto bumper = cut({{4.13f, .3f, 0}, {4.13f, .82f, .03f}, {nose + .5f, .82f, 0}, {nose + .5f, .3f, 0}});
    Vec2 grip{2.60f, 1.29f};
    car.flanks({{door, paint, car.body}, {bumper, car.plastic, car.trim}}, {headlamp, grille, lower, car.cup(grip)});
    car.arches(car.black, paint, 0);
    car.lids(.06f, paint);
    auto dlo = car.daylight({3.40f, -.75f}, {2.44f, 0}, .06f, .016f, .035f);
    auto window = car.daylight({3.18f, -.2f}, {2.49f, 0}, .078f, .03f, .03f);
    car.glasshouse({window}, {car.glass}, dlo, {.04f, canopy.station(2.92f)}, {}, paint, paint);
    car.wipers(.075f, .7f);

    auto d = car.group("Cab fittings", car.trim);
    auto l = car.group("Lamp internals", car.lamp);
    for (float s : sides) {
        auto f = d.mirrored(s), g = l.mirrored(s);
        car.headlamp(g, headlamp, {{nose - .69f, 1.075f, .075f}}, .55f, .95f);
        car.intake(f, grille, Car::Screen::Bars, .062f, car.chrome, .06f);
        car.intake(f, lower, Car::Screen::Mesh, .03f, car.plastic);
        f.bead(grille, .012f, car.chrome, [&](Vec2 q) { return car.skin(q, .002f); }, .015f, 10);
        g.sheet({4.02f, .885f}, {4.02f + .2f, .945f}, .01f, car.amber, [&](Vec2 q) { return car.skin(q, .004f); });
        car.handle(f, grip, car.plastic);
        // Tall towing mirrors on two-bar arms.
        Vec3 root = canopy.side({3.14f, canopy.belt(3.14f) + .06f}), c = root + Vec3{.10f, .30f, .2f};
        for (float z : {-.02f, .24f}) f.rod(root + Z * z, c + Vec3{0, -.06f, z - .13f}, .013f, car.plastic);
        f.oval(c, {.05f, .11f, .2f}, car.plastic, .5f, 32);
        f.oval(c + Vec3{-.028f, 0, .04f}, {.028f, .097f, .125f}, car.chrome, .45f, 28);
        f.oval(c + Vec3{-.028f, 0, -.13f}, {.028f, .09f, .045f}, car.chrome, .5f, 24);
        f.box({2.85f, .93f, .47f}, {.62f, .2f, .035f}, car.plastic, .012f);
    }
    d.local(car.mount({nose, 1.03f}, .012f)).oval({}, {.013f, .095f, .04f}, car.chrome, .95f);
    d.local(car.mount({nose, 1.03f}, .02f)).oval({}, {.009f, .083f, .03f}, car.graphite, .95f);
    auto number = car.registration("plate");
    car.plate(d, car.mount({nose, .745f}, .012f), number, {.6f, .6f, .57f}, {.02f, .06f, .03f});

    // Coach shell. The sleeper pod leans over the cab roof.
    Coach coach{cut({{-4.62f, .60f, .06f}, {-4.70f, 2.6f, .3f}, {-4.60f, 3.20f, .16f}, {2.2f, 3.21f, 1.f}, {3.42f, 3.10f, .34f},
                     {3.70f, 2.62f, .26f}, {3.44f, 2.23f, .16f}, {2.36f, 2.185f, .17f}, {2.33f, .56f, .05f}}), 1.275f, .062f, .035f};
    auto b = car.group("Coach shell", coachPart).around({-.5f, 0, 1.8f});
    float rearAxle = -2.35f, wheelCut = .50f;
    auto well = [&](Vec2 q) { return q.y > car.axle ? std::hypot(q.x - rearAxle, (q.y - car.axle) * 1.08f) - wheelCut : std::abs(q.x - rearAxle) - wheelCut; };
    auto opening = [&](float x0, float x1, float z0, float z1, float r = .07f) { return cut({{x0, z0, r}, {x1, z0, r}, {x1, z1, r}, {x0, z1, r}}); };
    struct Side { std::vector<Region> windows, hatches; };
    Side left, right;
    left.windows = {opening(2.62f, 3.22f, 2.52f, 2.88f, .1f), opening(.62f, 1.72f, 1.72f, 2.5f), opening(-1.35f, -.72f, 1.95f, 2.5f), opening(-4.05f, -3.05f, 1.75f, 2.45f)};
    left.hatches = {opening(1.45f, 2.15f, .72f, 1.18f, .03f), opening(.35f, 1.3f, .72f, 1.18f, .03f), opening(-.75f, .2f, .72f, 1.18f, .03f), opening(-1.62f, -.9f, .72f, 1.18f, .03f), opening(-3.75f, -3.05f, .72f, 1.18f, .03f), opening(-4.4f, -3.95f, .72f, 1.5f, .03f)};
    right.windows = {opening(2.62f, 3.22f, 2.52f, 2.88f, .1f), opening(-.15f, .9f, 1.72f, 2.5f), opening(-1.5f, -.75f, 1.95f, 2.5f), opening(-4.05f, -3.05f, 1.75f, 2.45f)};
    right.hatches = {opening(.2f, .98f, .72f, 1.18f, .03f), opening(-.75f, .05f, .72f, 1.18f, .03f), opening(-1.62f, -.9f, .72f, 1.18f, .03f), opening(-4.35f, -3.1f, .72f, 1.18f, .03f)};
    auto entry = opening(1.24f, 1.96f, .66f, 2.62f, .09f), slide = opening(-.35f, 2.05f, 1.32f, 2.72f, .05f);
    // Sweeping three-colour graphic, thickest over the rear wheels.
    auto wave = [](float x) { return 1.42f + .20f * std::sin((x + 1.1f) * .72f) + .055f * x; };
    auto stripe = [&](int k, Vec2 q) {
        float w = wave(q.x), swell = .5f + .5f * std::tanh((-q.x - .4f) * .8f);
        if (k == 0) return std::min(q.y - w, w + .05f + .23f * swell - q.y);
        if (k == 1) return std::min(q.y - (w + .075f + .23f * swell), w + .115f + .37f * swell - q.y);
        return std::min(q.y - (w - .055f), w - .022f - q.y);
    };
    Mat graphics[]{navy, warm, accent};
    float around = coach.profile.perimeter();
    for (float s : sides) {
        auto f = b.mirrored(s);
        auto& face = s > 0 ? left : right;
        auto body = [&](Vec2 q) {
            float k = std::min(-coach.profile(q) - coach.roll + .0005f, well(q));
            for (auto& w : face.windows) k = std::min(k, w(q));
            return k;
        };
        auto panels = [&](Vec2 q) {
            float k = body(q);
            for (auto& h : face.hatches) k = std::min(k, h(q) - .003f);
            return std::min(k, s > 0 ? std::abs(slide(q)) - .006f : entry(q) - .004f);
        };
        auto lift = [&](float proud) { return [&coach, proud](Vec2 q) { return coach.side(q, proud); }; };
        // Broad sheet, then finely cut borders lapping it at every hatch.
        f.sheet(coach.profile.lo, coach.profile.hi, .06f, paint, lift(0), [&](Vec2 q) {
            float k = panels(q);
            for (auto& h : face.hatches) k = std::min(k, h(q) - .034f);
            return k;
        }, .02f);
        for (auto& h : face.hatches)
            f.sheet(h.lo - Vec2(.09f), h.hi + Vec2(.09f), .018f, paint, lift(0), [&](Vec2 q) { return std::min(panels(q), .085f - h(q)); }, .02f);
        f.as(car.trim).sheet(coach.profile.lo, coach.profile.hi, .13f, car.black, lift(-.019f), [&](Vec2 q) { return body(q) - .002f; });
        f.sheet({0, 0}, {around, .1f}, .033f, paint, [&](Vec2 q) { return coach.edge(q.x / around, q.y / .1f * kHalfPi); },
                [&](Vec2 q) { return well(coach.profile.along(q.x / around)); });
        for (int k = 0; k < 3; k++)
            f.sheet({-4.62f, .9f}, {2.3f, 2.2f}, .032f, graphics[k], lift(.0014f), [&](Vec2 q) { return std::min(panels(q) - .001f, stripe(k, q)); });
        for (auto& h : face.hatches) {
            f.sheet(h.lo, h.hi, .021f, paint, lift(.002f), [&](Vec2 q) { return -h(q) - .003f; }, .015f);
            for (int k = 0; k < 3; k++)
                f.sheet(h.lo, h.hi, .03f, graphics[k], lift(.0034f), [&](Vec2 q) { return std::min(-h(q) - .004f, stripe(k, q)); });
            float wide = h.hi.x - h.lo.x;
            for (float k : wide > .75f ? std::vector<float>{.22f, .78f} : std::vector<float>{.5f}) {
                Vec3 p = coach.side({lerpf(h.lo.x, h.hi.x, k), h.lo.y + .075f}, .004f);
                f.as(car.trim).box(p, {.085f, .012f, .055f}, car.gloss, .004f);
                f.as(car.trim).box(p + Vec3{0, .008f, .006f}, {.05f, .006f, .022f}, car.chrome, .002f);
            }
            for (float k : {.2f, .8f}) f.as(car.trim).rod(coach.side({lerpf(h.lo.x, h.hi.x, k) - .04f, h.hi.y + .004f}, .005f), coach.side({lerpf(h.lo.x, h.hi.x, k) + .04f, h.hi.y + .004f}, .005f), .006f, car.alloy, 8);
        }
        for (auto& w : face.windows) {
            Vec2 c = (w.lo + w.hi) * .5f;
            f.as(car.window).sheet(w.lo, w.hi, .1f, car.privacy, lift(-.012f), [&](Vec2 q) { return -w(q); });
            f.as(car.trim).sheet(w.lo - Vec2(.03f), w.hi + Vec2(.03f), .02f, car.gloss, [&](Vec2 q) { return coach.side(q, .007f - .3f * std::max(0.f, w(q) - .008f)); }, [&](Vec2 q) { return std::min(w(q) + .022f, .024f - w(q)); }, .015f);
            f.as(car.trim).box(coach.side(c, -.013f), {.022f, .012f, w.hi.y - w.lo.y - .02f}, car.gloss, .003f);
            // Pleated shade part way down behind the pane.
            f.as(car.cabin).patch(40, 2, hatchMat, [&](float u, float v) {
                return coach.side({lerpf(w.lo.x - .02f, w.hi.x + .02f, u), lerpf(w.hi.y + .02f, w.hi.y - .3f * (w.hi.y - w.lo.y), v)}, -.05f + .006f * std::cos(u * 40 * kPi));
            });
            f.as(car.cabin).box({c.x, coach.half - .5f, c.y}, {w.hi.x - w.lo.x + .3f, .02f, w.hi.y - w.lo.y + .3f}, car.black);
        }
        // Moulded wheel opening flare and splash liner.
        f.as(car.trim).patch(60, 6, paint, [&](float u, float v) {
            float a = lerpf(.47f, kPi - .47f, u), r = wheelCut + v * .055f;
            return Vec3{rearAxle - r * std::cos(a), coach.half + .016f * std::sin(kPi * std::min(1.f, .15f + v)), car.axle + r * std::sin(a) / 1.08f};
        });
        f.as(car.chassis).patch(60, 3, car.black, [&](float u, float v) {
            float a = lerpf(.45f, kPi - .45f, u);
            return Vec3{rearAxle - wheelCut * std::cos(a), lerpf(coach.half, .5f, v), car.axle + wheelCut * std::sin(a) / 1.08f};
        });
        f.as(car.chassis).box({rearAxle, .5f, .8f}, {1.02f, .02f, .7f}, car.black);
        f.as(car.trim).box({-1.05f, 1.245f, .575f}, {1.5f, .03f, .06f}, car.alloy, .008f);
        // Rub rail and awning-height drip channel.
        f.as(car.trim).trim(60, .009f, car.alloy, [&](float t) { return coach.side({lerpf(-4.55f, 2.28f, t), 3.05f}, .003f); }, 6);
        for (float x : {-4.45f, 2.2f}) f.as(car.lamp).box(coach.side({x, 1.26f}, .008f), {.1f, .014f, .035f}, x < 0 ? car.red : car.amber, .004f);
    }
    // Nose cap, roof, tail and floor wrap the profile.
    b.sheet({0, -1.2f}, {around, 1.2f}, .075f, paint, [&](Vec2 q) { return coach.skin(q.x / around, q.y / 1.2f); },
            [&](Vec2 q) { return std::max(well(coach.profile.along(q.x / around)), .5f - std::abs(q.y)); });
    float roofZ = 3.205f + coach.crown;
    b.as(roofPart).sheet({-4.38f, -1.13f}, {1.95f, 1.13f}, .11f, membrane, [&](Vec2 q) {
        return Vec3{q.x, q.y, roofZ + .004f - coach.crown * sq(q.y / 1.213f) + .0012f * gradient_noise(Vec3{q.x * 3, q.y * 3, 0})};
    });
    car.drift(b, {-4.4f, -1.18f}, {2.1f, 1.18f}, [&](Vec2 q) { return Vec3{q.x, q.y, roofZ - coach.crown * sq(q.y / 1.213f)}; },
              [](Vec2 q) { return std::min({q.x + 4.4f, 2.1f - q.x, 1.18f - std::abs(q.y)}); }, .16f);
    // Cab-over front window and clearance lamps.
    auto lampRow = [&](float t, Mat m) {
        for (int i = -2; i <= 2; i++) {
            Vec3 p = coach.skin(t, i * (std::abs(i) == 2 ? .43f : .13f));
            Vec2 in = coach.inward(t);
            l.box(p - Vec3{in.x, 0, in.y} * .012f, {.03f, .1f, .03f}, m, .008f);
        }
    };
    auto nearest = [&](Vec2 q) {
        float best = 9, at = 0;
        for (int i = 0; i < 4000; i++) {
            float k = length(coach.profile.along(i / 4000.f) - q);
            if (k < best) best = k, at = i / 4000.f;
        }
        return at;
    };
    float brow = nearest({3.45f, 3.05f}), tailTop = nearest({-4.66f, 3.02f});
    lampRow(brow, car.amber);
    lampRow(tailTop, car.red);
    float w0 = nearest({3.58f, 2.95f}), w1 = nearest({3.66f, 2.52f});
    auto pod = [&](Vec2 q, float out) {
        Vec2 p = coach.profile.along(q.x), in = coach.inward(q.x);
        return Vec3{p.x - in.x * out, q.y, p.y - in.y * out};
    };
    auto e = car.group("Coach fittings", car.trim).around({-.5f, 0, 1.8f});
    e.as(car.window).patch(24, 14, car.gloss, [&](float u, float v) { return pod({lerpf(w0, w1, v), .72f * (2 * u - 1) * (1 - .1f * std::pow(std::abs(2 * v - 1), 6.f))}, .006f); });
    for (float k : {0.f, 1.f}) {
        e.trim(30, .012f, car.gloss, [&](float t) { return pod({lerpf(w0, w1, k), .66f * (2 * t - 1)}, .007f); });
        e.trim(20, .012f, car.gloss, [&](float t) { return pod({lerpf(w0, w1, t), (k * 2 - 1) * .72f * (1 - .1f * std::pow(std::abs(2 * t - 1), 6.f))}, .007f); });
    }
    // The graphic carries onto the pod as a slim blade.
    for (float s : sides)
        b.mirrored(s).sheet({2.3f, 2.24f}, {3.6f, 2.5f}, .02f, navy, [&](Vec2 q) { return coach.side(q, .0014f); }, [&](Vec2 q) {
            float c = 2.33f + .07f * smoothstep(2.3f, 3.6f, q.x);
            return std::min(-coach.profile(q) - coach.roll, .032f * (1 - .6f * smoothstep(2.3f, 3.6f, q.x)) - std::abs(q.y - c));
        });
    // Driver-side slide-out seated flush in its rubber seal, with a topper roll.
    e.bead(slide, .016f, car.plastic, [&](Vec2 q) { return coach.side(q, .004f); }, .04f, 8);
    e.box({.85f, 1.31f, 2.78f}, {2.5f, .075f, .05f}, car.alloy, .01f);
    // Passenger entry with step, grab rail, window and porch lamp.
    auto r = e.mirrored(-1);
    r.sheet(entry.lo, entry.hi, .06f, paint, [&](Vec2 q) { return coach.side(q, .004f); }, [&](Vec2 q) { return -entry(q) - .004f; }, .02f);
    auto lite = opening(1.36f, 1.84f, 1.72f, 2.42f, .06f);
    r.sheet(lite.lo, lite.hi, .05f, car.gloss, [&](Vec2 q) { return coach.side(q, .009f); }, [&](Vec2 q) { return -lite(q); });
    r.bead(entry, .009f, car.alloy, [&](Vec2 q) { return coach.side(q, .005f); }, .04f, 6);
    r.box(coach.side({1.31f, 1.52f}, .012f), {.05f, .03f, .14f}, car.gloss, .008f);
    r.trim(24, .013f, car.chrome, [&](float t) { return coach.side({1.12f, lerpf(1.35f, 2.05f, t)}, .055f * std::pow(std::sin(kPi * clampf(t, .001f, .999f)), .3f)); }, 10);
    r.box({1.6f, 1.36f, .42f}, {.62f, .26f, .035f}, car.alloy, .006f);
    for (float x : {1.33f, 1.87f}) r.box({x, 1.24f, .5f}, {.02f, .3f, .17f}, car.graphite, .004f);
    r.as(car.lamp).box(coach.side({1.08f, 2.42f}, .022f), {.12f, .045f, .08f}, car.white, .012f);
    // Rolled awning tube on folding arms.
    auto roll = [&](float x0, float x1, float rad, Mat m) { r.rod({x0, coach.half + .075f, 2.93f}, {x1, coach.half + .075f, 2.93f}, rad, m, 28); };
    roll(-3.55f, 1.98f, .062f, awningSkin);
    roll(-3.62f, -3.5f, .068f, car.alloy);
    roll(1.93f, 2.05f, .068f, car.alloy);
    r.box({-.8f, coach.half + .018f, 3.0f}, {5.7f, .045f, .05f}, car.alloy, .008f);
    r.trim(60, .006f, warm, [&](float t) { return Vec3{lerpf(-3.5f, 1.93f, t), coach.half + .1f + .003f * std::sin(t * 90), 2.878f}; }, 5);
    for (float x : {-3.56f, 1.99f}) {
        r.box({x, coach.half + .035f, 2.02f}, {.055f, .045f, 1.78f}, car.alloy, .008f);
        r.box({x, coach.half + .062f, 2.02f}, {.032f, .02f, 1.7f}, car.graphite, .004f);
        r.rod({x, coach.half + .035f, 1.32f}, {x, coach.half + .085f, 1.32f}, .02f, car.graphite);
    }
    // Refrigerator, furnace and water heater louvres.
    auto louvre = [&](Assembly f, Region z, int bars) {
        f.sheet(z.lo, z.hi, .05f, hatchMat, [&](Vec2 q) { return coach.side(q, .012f); }, [&](Vec2 q) { return -z(q); }, .012f);
        for (int i = 0; i < bars; i++) {
            float h = lerpf(z.lo.y + .04f, z.hi.y - .04f, (i + .5f) / bars);
            f.box(coach.side({(z.lo.x + z.hi.x) / 2, h}, .015f), {z.hi.x - z.lo.x - .08f, .016f, .012f}, car.plastic, .002f);
        }
    };
    louvre(e, opening(-2.42f, -1.92f, 1.52f, 1.94f, .02f), 9);
    louvre(e, opening(-2.42f, -1.92f, 2.6f, 2.78f, .02f), 4);
    louvre(r, opening(-2.75f, -2.35f, 1.7f, 2.05f, .02f), 6);
    e.rod(coach.side({-.45f, .95f + .4f}, -.01f), coach.side({-.45f, 1.35f}, .03f), .045f, car.chrome, 24);
    e.box(coach.side({-4.18f, 1.62f}, .012f), {.2f, .026f, .2f}, hatchMat, .01f);

    // Rooftop: air conditioners, vents, skylight, solar, dish and vent pipes.
    auto top = car.group("Roof equipment", roofPart).around({-1, 0, 2.6f});
    auto deckZ = [&](float y) { return roofZ + .004f - coach.crown * sq(y / 1.213f); };
    for (float x : {.95f, -2.95f}) {
        auto a = top.local(at({x, 0, deckZ(0)}));
        a.patch(56, 22, shroud, [](float u, float v) {
            float t = u * kTwoPi, c = std::cos(t), k = std::sin(t), rr = std::pow(std::pow(std::abs(c), 4.5f) + std::pow(std::abs(k), 4.5f), -1 / 4.5f);
            float p = std::min(1.f, v * 1.0001f), wall = p < .5f ? 1 : std::pow(std::max(0.f, 1 - std::pow((p - .5f) * 2, 2.6f)), .62f);
            float z = p < .5f ? .15f * p * 2 : .15f + .09f * std::pow(std::max(0.f, std::sin((p - .5f) * kPi)), .8f);
            float lx = c * rr * wall, ly = k * rr * wall;
            z += (.012f * bell(ly / .16f) - .010f * bell((std::abs(ly) - .34f) / .04f)) * smoothstep(.55f, .8f, p);
            return Vec3{.5f * lx * (1 - .12f * z / .2f) - .06f * z, .345f * ly * (1 - .1f * z / .2f), z};
        });
        for (float s : sides)
            for (int i = 0; i < 9; i++) a.box({-.36f + i * .035f, s * .336f, .085f}, {.014f, .016f, .075f}, car.plastic, .003f);
        for (int i = 0; i < 12; i++) a.box({-.505f, -.24f + i * .0436f, .08f}, {.016f, .018f, .085f}, car.plastic, .003f);
        a.box({0, 0, .008f}, {1.06f, .74f, .014f}, sealant, .005f);
    }
    auto hatch = [&](float x, float y, float size, Mat lid, float lift) {
        auto a = top.local(at({x, y, deckZ(y)}));
        a.box({0, 0, .006f}, {size + .11f, size + .11f, .014f}, sealant, .005f);
        a.box({0, 0, .035f}, {size + .03f, size + .03f, .06f}, hatchMat, .01f);
        a.local(at({-size / 2, 0, .066f}) * Mat4::rotation_y(-lift)).patch(20, 20, lid, [&](float u, float v) {
            float p = 2 * u - 1, q = 2 * v - 1, e = std::max(std::abs(p), std::abs(q));
            return Vec3{(p + 1) * size * .53f, q * size * .53f, .045f * (1 - std::pow(e, 7.f)) + .008f * (1 - p * p) * (1 - q * q)};
        });
    };
    Mat smoke = car.finish("smoked_vent_lid", {.018f, .018f, .02f}, .06f, .2f, 0, .7f);
    Mat opal = car.finish("opal_skylight_dome", {.44f, .46f, .47f}, .5f, .16f, 0, .8f);
    hatch(-.35f, .25f, .36f, smoke, .0f);
    hatch(-3.85f, .1f, .36f, smoke, .32f);
    hatch(-.98f, -.52f, .55f, opal, 0);
    Mat cell = car.finish("monocrystalline_cell", {.007f, .010f, .024f}, .05f, .14f, 0, 1);
    Mat back = car.finish("module_backsheet", {.02f, .021f, .024f}, .05f, .2f, 0, 1);
    // Station, offset and length of each solar module
    for (Vec3 m : {Vec3{-1.72f, .6f, 1.5f}, Vec3{-1.95f, -.6f, .9f}}) {
        auto a = top.local(at({m.x, m.y, deckZ(m.y) + .055f}) * Mat4::rotation_x(-.033f * m.y));
        float lx = m.z;
        a.box({0, 0, 0}, {lx, .67f, .032f}, car.alloy, .003f);
        a.box({0, 0, .0165f}, {lx - .03f, .64f, .003f}, back, 0);
        int nx = int(lx / .163f), ny = 4;
        for (int i = 0; i < nx; i++)
            for (int j = 0; j < ny; j++) {
                Vec3 p{(i - (nx - 1) / 2.f) * .158f, (j - (ny - 1) / 2.f) * .158f, .0188f};
                a.box(p, {.153f, .153f, .001f}, cell, 0);
                for (float k : {-.038f, .038f}) a.box(p + Vec3{0, k, .0007f}, {.153f, .0018f, .0005f}, car.alloy, 0);
            }
        for (float sx : sides)
            for (float sy : sides) a.box({sx * lx * .38f, sy * .345f, -.028f}, {.06f, .035f, .055f}, car.alloy, .003f);
    }
    top.trim(40, .008f, car.black, [&](float t) { return Vec3{lerpf(-.95f, -.4f, t), .56f - .12f * std::sin(t * 6), deckZ(.5f) + .01f}; }, 6);
    top.patch(40, 14, shroud, [&](float u, float v) {
        float a = u * kTwoPi, rr = .23f * std::pow(std::max(0.f, std::cos(v * kHalfPi)), .55f);
        return Vec3{.02f + rr * std::cos(a), -.62f + rr * std::sin(a), deckZ(.6f) + .02f + .20f * std::sin(v * kHalfPi)};
    });
    for (Vec2 q : {Vec2{-2.25f, .1f}, Vec2{.15f, .72f}, Vec2{-4.1f, -.75f}}) {
        top.rod({q.x, q.y, deckZ(q.y) - .01f}, {q.x, q.y, deckZ(q.y) + .07f}, .032f, hatchMat, 20);
        top.rod({q.x, q.y, deckZ(q.y) + .07f}, {q.x, q.y, deckZ(q.y) + .085f}, .052f, hatchMat, 20, .044f);
        top.rod({q.x, q.y, deckZ(q.y) - .004f}, {q.x, q.y, deckZ(q.y) + .010f}, .085f, sealant, 20, .06f);
    }
    for (float s : sides) {
        top.trim(60, .014f, car.alloy, [&](float t) { return Vec3{lerpf(-4.3f, -2.4f, t), s * 1.03f, deckZ(1.03f) + .065f * std::pow(std::sin(kPi * clampf(t, .001f, .999f)), .15f)}; }, 8);
        for (float x : {-3.9f, -3.35f, -2.8f}) top.rod({x, s * 1.03f, deckZ(1.03f)}, {x, s * 1.03f, deckZ(1.03f) + .06f}, .011f, car.alloy);
    }
    top.sheet({-4.42f, -1.15f}, {-4.36f, 1.15f}, .03f, sealant, [&](Vec2 q) { return Vec3{q.x, q.y, deckZ(q.y) + .004f}; });
    top.sheet({1.9f, -1.15f}, {1.97f, 1.15f}, .03f, sealant, [&](Vec2 q) { return Vec3{q.x, q.y, deckZ(q.y) + .004f}; });

    // Tail: window, lamps, ladder, hitch rack and bicycle.
    auto z = car.group("Rear ladder, rack and bicycle", cargo).around({-4.3f, 0, 1.5f});
    auto tailX = [](float h) { return -4.62f - .08f * saturate((h - .6f) / 2.f); };
    auto rearWindow = opening(-.62f, .62f, 1.85f, 2.42f, .08f);
    e.sheet(rearWindow.lo, rearWindow.hi, .06f, car.gloss, [&](Vec2 q) { return Vec3{tailX(q.y) - .006f, q.x, q.y}; }, [&](Vec2 q) { return -rearWindow(q); });
    e.bead(rearWindow, .014f, car.plastic, [&](Vec2 q) { return Vec3{tailX(q.y) - .006f, q.x, q.y}; }, .03f);
    for (int k = 0; k < 2; k++)
        e.sheet({-1.2f, 1.f}, {1.2f, 1.75f}, .024f, graphics[k], [&](Vec2 q) { return Vec3{tailX(q.y) - .0016f, q.x, q.y}; }, [&](Vec2 q) { return stripe(k, {-4.62f, q.y}); });
    for (float s : sides) {
        auto g = l.mirrored(s);
        for (int i = 0; i < 3; i++) {
            float h = 1.02f + i * .135f;
            Mat m = i == 1 ? car.amber : i == 0 ? car.white : car.red;
            g.oval({tailX(h) - .006f, 1.09f, h}, {.022f, .062f, .062f}, m, .9f, 28);
            g.trim(40, .008f, car.chrome, [&](float t) { return Vec3{tailX(h) - .008f, 1.09f + .066f * std::cos(t * kTwoPi), h + .066f * std::sin(t * kTwoPi)}; });
        }
    }
    e.box({-4.72f, 0, .60f}, {.14f, 2.42f, .19f}, paint, .035f);
    e.box({-4.745f, 0, .60f}, {.12f, 2.1f, .05f}, car.plastic, .01f);
    car.plate(e, at({-4.80f, -.78f, .62f}) * Mat4::rotation_z(kPi), number, {.6f, .6f, .57f}, {.02f, .06f, .03f});
    for (float y : {-.52f, -.90f}) {
        z.trim(70, .0135f, car.chrome, [&](float t) {
            Vec3 k[]{{-4.80f, y, .98f}, {-4.83f, y, 1.1f}, {-4.86f, y, 2.95f}, {-4.80f, y, 3.36f}, {-4.55f, y, 3.44f}, {-4.25f, y, 3.40f}, {-4.18f, y, deckZ(.7f)}};
            float at = t * 6;
            int i = std::min(5, int(at));
            float u = at - i;
            Vec3 p0 = k[std::max(0, i - 1)], p1 = k[i], p2 = k[i + 1], p3 = k[std::min(6, i + 2)];
            return (p1 * 2 + (p2 - p0) * u + (p0 * 2 - p1 * 5 + p2 * 4 - p3) * (u * u) + (p1 * 3 - p0 - p2 * 3 + p3) * (u * u * u)) * .5f;
        }, 10);
        for (float h : {1.05f, 1.95f, 2.85f}) z.rod({tailX(h), y, h}, {-4.86f + .02f * float(h < 1.2f), y, h}, .011f, car.chrome);
    }
    for (int i = 0; i < 7; i++) {
        float h = 1.2f + i * .29f;
        z.box({-4.85f, -.71f, h}, {.036f, .37f, .02f}, car.alloy, .005f);
    }
    // Platform rack on the receiver carrying one touring bicycle.
    z.box({-4.95f, .28f, .56f}, {.62f, .055f, .055f}, car.graphite, .006f);
    z.rod({-5.1f, .28f, .56f}, {-5.1f, .28f, 1.38f}, .024f, car.graphite, 14);
    z.trim(14, .012f, car.graphite, [&](float t) { return Vec3{-5.1f + .02f * t, .28f + .3f * t, 1.36f - .12f * t}; });
    auto bike = z.local(at({-5.1f, .33f, .0f}) * Mat4::rotation_z(kHalfPi));
    Mat frameMat = car.basecoat("bicycle_frame_enamel", {.02f, .16f, .17f}, .2f);
    float wheelR = .345f, wb = 1.04f, hubZ = .62f + wheelR;
    bike.box({0, 0, .60f}, {1.62f, .1f, .03f}, car.graphite, .008f);
    for (float x : {-wb / 2, wb / 2}) {
        Truck::hoop(bike, {x, 0, hubZ}, Vec2(wheelR), .019f, car.tireWall);
        Truck::hoop(bike, {x, 0, hubZ}, Vec2(wheelR - .024f), .008f, car.alloy);
        for (int i = 0; i < 28; i++) {
            float a = kTwoPi * i / 28, o = a + (i % 2 ? .5f : -.5f);
            bike.rod({x + .02f * std::cos(o), i % 4 < 2 ? .022f : -.022f, hubZ + .02f * std::sin(o)}, {x + (wheelR - .026f) * std::cos(a), 0, hubZ + (wheelR - .026f) * std::sin(a)}, .0011f, car.chrome, 4);
        }
        bike.rod({x, -.05f, hubZ}, {x, .05f, hubZ}, .02f, car.graphite);
        bike.box({x, .06f, .70f}, {.05f, .03f, .2f}, car.plastic, .008f);
    }
    Vec3 rearHub{-wb / 2, 0, hubZ}, frontHub{wb / 2, 0, hubZ}, crank{-.09f, 0, hubZ - .06f}, saddle{-.22f, 0, hubZ + .40f}, head{.36f, 0, hubZ + .36f}, headLow{.40f, 0, hubZ + .25f};
    bike.rod(crank, saddle, .0165f, frameMat);
    bike.rod(saddle - Z * .03f, head, .0165f, frameMat);
    bike.rod(crank, headLow, .019f, frameMat);
    bike.rod(headLow, head + Vec3{-.02f, 0, .07f}, .019f, frameMat);
    for (float s : sides) {
        bike.rod(rearHub + Y * (.045f * s), saddle + Vec3{.01f, .012f * s, -.05f}, .008f, frameMat);
        bike.rod(rearHub + Y * (.045f * s), crank + Y * (.03f * s), .009f, frameMat);
        bike.trim(14, .012f, frameMat, [&](float t) { return lerp(headLow + Y * (.03f * s), frontHub + Y * (.045f * s), t) + X * (.025f * t * (t - 1)); });
        bike.trim(20, .011f, car.graphite, [&](float t) { return head + Vec3{-.02f - .07f * t * t, s * .31f * t, .10f + .035f * std::sin(t * kPi)}; });
        bike.rod(head + Vec3{-.075f, s * .23f, .104f}, head + Vec3{-.095f, s * .33f, .10f}, .016f, car.plastic);
        bike.rod(crank + Y * (.06f * s), crank + Vec3{.12f * s, .06f * s, -.11f}, .009f, car.alloy);
        bike.box(crank + Vec3{.12f * s, .105f * s, -.11f}, {.09f, .08f, .018f}, car.plastic, .005f);
    }
    bike.rod(saddle, saddle + Vec3{-.03f, 0, .13f}, .013f, car.alloy);
    bike.patch(20, 12, car.plastic, [&](float u, float v) {
        float t = lerpf(-.14f, .14f, v), w = lerpf(.075f, .02f, smoothstep(.2f, .75f, v)) * std::pow(std::sin(kPi * clampf(v, .01f, .99f)), .3f), a = u * kTwoPi;
        return saddle + Vec3{-.03f + t, w * std::cos(a), .15f + .022f * std::sin(a)};
    });
    bike.rod(crank - Y * .045f, crank - Y * .04f, .09f, car.graphite, 40);
    bike.trim(40, .004f, car.steel, [&](float t) { return lerp(rearHub, crank, t < .5f ? 2 * t : 2 - 2 * t) + Vec3{0, -.045f, t < .5f ? .085f * 2 * t + .035f * (1 - 2 * t) : -.085f * (2 - 2 * t) - .035f * (2 * t - 1)}; }, 5);

    // Under-floor tanks, generator exhaust and drains.
    car.frame(-4.55f, 3.9f, .66f, rearAxle);
    auto u = car.group("Tanks and skirts", car.chassis);
    u.box({.6f, 0, .62f}, {1.6f, 1.9f, .28f}, car.black, .04f);
    u.box({-3.6f, 0, .64f}, {1.3f, 1.9f, .26f}, car.black, .04f);
    u.box({-1.f, 0, .75f}, {6.6f, 2.44f, .05f}, car.black, .01f);
    u.trim(40, .034f, car.steel, [&](float t) { return Vec3{lerpf(2.6f, -4.4f, t), -.62f - .3f * smoothstep(.8f, 1.f, t), .50f}; }, 12);

    Mat cloth = car.finish("captain_chair_cloth", {.13f, .11f, .085f}, .3f, .85f);
    Mat stitch = car.finish("seat_piping", {.3f, .27f, .22f}, .4f, .8f);
    Mat soft = car.finish("cab_moulding", {.03f, .029f, .028f}, .1f, .74f);
    car.interior(cloth, stitch, soft, false);
    car.headlining(3.02f, 2.36f, .6f);
    car.group("Cab partition", car.cabin).box({2.36f, 0, 1.35f}, {.02f, 1.45f, 1.2f}, car.black);
    car.underbody();
    Mat silver = car.finish("wheel_simulator", {.5f, .51f, .52f}, .57f, .16f, .95f);
    uint32_t wheel = car.wheelPrototype("Light truck wheel", car.tyre, {.spokes = 8, .dish = .035f, .steelie = true, .face = silver, .side = car.graphite, .caliper = car.graphite});
    car.axles(wheel, wheel, car.track, {1.115f, .84f}, rearAxle, 5);
    car.parking({.half = {5.35f, 1.95f}, .drip = 3.5f, .stop = false});
    asset.terrain_hint.preferred_target_z = 1.6f;
    asset.terrain_hint.preferred_camera_dist = 8;
    car.settle({{car.axleF, car.axle}, {rearAxle, car.axle}}, .55f, .48f);
    asset.bounds = geom_ops::compute_asset_bounds(asset);
    asset.estimated_mass_kg = 6100;
    return true;
}
} // namespace
SIERRA_DEFINE_ASSET("camper_rv_motorhome", "vehicle.recreational",
                    "Class C motorhome with sleeper pod, swept graphics, awning, roof equipment, ladder and bike rack", generate)
