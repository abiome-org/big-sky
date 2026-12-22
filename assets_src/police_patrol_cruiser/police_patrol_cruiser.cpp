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
    // Moulding laid over the skin, trimmed by its own cut line and the arches.
    void overlay(Assembly f, const Region& r, Mat mat, float proud, float res = .011f) const {
        Vec2 lo{std::max(r.lo.x, -shell.limit(1)), r.lo.y}, hi{std::min(r.hi.x, shell.limit(0)), r.hi.y};
        f.sheet(lo, hi, res, mat, [&](Vec2 q) { return skin(q, proud * smoothstep(-.004f, .012f, -r(q))); }, [&](Vec2 q) {
            return std::min({-r(q), q.y - shell.bottom(q.x) + .012f, arch(q) - .001f});
        }, .014f);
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
    void taillamp(Assembly f, const Region& r, Field amberZone, Field whiteZone) const {
        wall(f, r, gloss, .05f, .95f);
        auto back = [&](Vec2 q) {
            return skin(q, -.034f + .003f * std::abs(std::sin(q.y * 190)));
        };
        auto inside = [&](Vec2 q) { return -r(q) - .004f; };
        f.sheet(r.lo, r.hi, .008f, red, back, [&](Vec2 q) { return std::min({inside(q), amberZone(q), whiteZone(q)}); });
        f.sheet(r.lo, r.hi, .0055f, amber, back, [&](Vec2 q) { return std::min(inside(q), -amberZone(q)); });
        f.sheet(r.lo, r.hi, .0055f, white, back, [&](Vec2 q) { return std::min(inside(q), -whiteZone(q)); });
        auto ring = inset(r, .016f);
        f.trim(110, .006f, red, [&](float t) { return skin(ring.along(t), -.013f); }, 8);
        auto stained = [&](Vec2 q) { return std::min(amberZone(q), whiteZone(q)); };
        auto swell = crowned(r);
        auto lift = [&](Vec2 q) { return skin(q, swell(q)); };
        f.sheet(r.lo, r.hi, .013f, redLens, lift, [&](Vec2 q) { return std::min(-r(q), stained(q)); });
        f.sheet(r.lo, r.hi, .013f, clear, lift, [&](Vec2 q) { return std::min(-r(q), -stained(q)); });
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
    // Cut vinyl on the skin. Side lettering reads towards the tail on the left flank.
    void decal(Assembly f, const std::vector<Vec4>& art, Vec2 origin, float dir, float weight, Mat mat) const {
        Vec2 hi;
        for (Vec4 s : art) hi = {std::max({hi.x, s.x, s.z}), std::max({hi.y, s.y, s.w})};
        f.sheet(Vec2(-weight), hi + Vec2(weight), .012f, mat, [&](Vec2 q) {
            return skin({origin.x + dir * q.x, origin.y + q.y}, .0012f);
        }, [&](Vec2 q) { return weight - vinyl(art, q); });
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
    void finalize(double mass) {
        settle({{axleF, axle}, {axleR, axle}}, shell.bottom(0), opening);
        asset.bounds = geom_ops::compute_asset_bounds(asset);
        asset.estimated_mass_kg = mass;
    }
};

CarForm form() {
    CarForm f;
    f.shell.half = .97f;
    f.shell.roll = .055f;
    f.shell.power = 3.2f;
    f.shell.corner = {1.42f, 1.72f};
    f.shell.top = Spline({{-3.2f, 1.2f}, {-2.2f, 1.205f}, {-1.2f, 1.19f}, {0, 1.165f}, {.8f, 1.142f},
                          {1.3f, 1.115f}, {1.9f, 1.068f}, {2.4f, 1.02f}, {3.1f, .995f}});
    f.shell.bottom = Spline({{-3.1f, .40f}, {-2.4f, .345f}, {-1.5f, .285f}, {0, .27f}, {1.6f, .275f}, {2.4f, .285f}, {3.1f, .295f}});
    f.shell.face[0] = Spline({{.27f, 2.36f}, {.4f, 2.45f}, {.58f, 2.49f}, {.78f, 2.488f}, {.92f, 2.45f}, {1.f, 2.385f}});
    f.shell.face[1] = Spline({{.3f, 2.41f}, {.45f, 2.485f}, {.6f, 2.5f}, {.78f, 2.475f}, {1.f, 2.435f}, {1.2f, 2.39f}});
    f.axleF = 1.6f;
    f.axleR = -1.425f;
    f.tyre = {.383f, .255f, .23f};
    f.opening = .432f;
    f.shell.relief = [](float s, float z) {
        float d = std::min(std::hypot(s - 1.6f, z - .371f), std::hypot(s + 1.425f, z - .371f)) - .432f;
        float mid = smoothstep(-1.05f, -.6f, s) * (1 - smoothstep(.8f, 1.2f, s));
        float along = smoothstep(-2.6f, -1.9f, s) * (1 - smoothstep(1.4f, 2.1f, s));
        float line = z - (1.03f - .02f * s);
        float crease = .015f * (std::exp(-std::sqrt(sq(line) + 1.6e-4f) / .055f) - .15f);
        return -.045f * sq(1 - saturate((z - .26f) / .28f)) - .03f * sq(saturate((z - .85f) / .32f)) + crease * along -
               .017f * bell((z - .62f) / .13f) * mid + .012f * bell((z - .43f) / .04f) * mid +
               .024f * bell((d - .02f) / .1f) - .014f * sq(clampf(s / 1.5f, -1, 1));
    };
    f.rail = {{1.05f, 0}, {.74f, 1.36f}, {.42f, 1.542f}, {.1f, 1.635f}, {-.6f, 1.672f}, {-1.4f, 1.658f},
              {-1.93f, 1.608f}, {-2.08f, 1.52f}, {-2.255f, 0}};
    f.crown = {{0, .15f}, {.12f, .125f}, {.28f, .07f}, {.42f, .052f}, {.75f, .045f}, {.86f, .04f}, {1, .035f}};
    f.shelf = .018f;
    f.lean = .25f;
    f.curl = .3f;
    f.hoodCrown = .036f;
    f.deckCrown = 0;
    f.hip = {-.1f, .68f};
    f.rearSeat = -1.02f;
    f.floor = .38f;
    return f;
}

bool generate(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& asset) {
    asset = {};
    asset.asset_name = "police_patrol_cruiser";
    asset.category = "vehicle.emergency";
    Car car(asset, seed, env, params, form(), Vec3{params.get_float("paint_r", .0065f), params.get_float("paint_g", .0067f), params.get_float("paint_b", .0072f)}, .02f);
    auto& shell = car.shell;
    auto& canopy = car.canopy;
    float nose = shell.limit(0), tail = -shell.limit(1);
    Mat white = car.basecoat("livery_white", {.66f, .665f, .655f}, 0);
    Mat ink = car.finish("reflective_navy_vinyl", {.008f, .014f, .05f}, .09f, .3f, 0, .5f);
    Mat gold = car.finish("reflective_gold_vinyl", {.42f, .26f, .05f}, .5f, .33f, 0, .5f);
    Mat frost = car.finish("reflective_white_vinyl", {.6f, .61f, .61f}, .6f, .33f, 0, .4f);
    Mat powder = car.finish("powder_coated_steel", {.011f, .011f, .012f}, .03f, .42f, 0, .25f);
    Mat blue = car.finish("blue_led_optic", {.006f, .03f, .52f}, .12f, .25f, 0, .6f);
    Mat redDome = car.pane("red_lightbar_dome", {.8f, .03f, .025f}, .75f);
    Mat blueDome = car.pane("blue_lightbar_dome", {.03f, .12f, .86f}, .5f);

    auto cut = Region::filleted;
    auto headlamp = cut({{1.98f, .945f, .02f}, {2.2f, .97f, .1f}, {nose - .52f, .915f, .03f}, {nose - .55f, .775f, .04f}, {nose - .85f, .775f, .06f}, {2.16f, .84f, .1f}});
    auto grille = cut({{nose - .47f, .90f, .04f}, {nose + .47f, .90f, .04f}, {nose + .50f, .77f, .05f}, {nose + .40f, .64f, .05f}, {nose - .40f, .64f, .05f}, {nose - .50f, .77f, .05f}});
    auto lower = cut({{nose - .52f, .535f, .04f}, {nose + .52f, .535f, .04f}, {nose + .56f, .38f, .03f}, {nose - .56f, .38f, .03f}});
    auto fog = cut({{nose - .95f, .62f, .03f}, {nose - .68f, .60f, .03f}, {nose - .68f, .47f, .03f}, {nose - .93f, .49f, .03f}});
    auto tailLamp = cut({{-2.0f, 1.09f, .03f}, {-2.3f, 1.12f, .1f}, {tail + .50f, 1.10f, .03f}, {tail + .53f, .89f, .04f}, {-2.3f, .88f, .1f}, {-2.12f, .96f, .1f}});
    auto frontDoor = cut({{1.10f, 1.4f, 0}, {1.10f, .72f, .12f}, {1.04f, .415f, .05f}, {-.145f, .415f, .035f}, {-.145f, 1.4f, 0}});
    auto rearDoor = cut({{-.145f, 1.4f, 0}, {-.145f, .415f, .035f}, {-.86f, .415f, .05f}, {-.99f, .68f, .2f}, {-1.22f, .92f, .2f}, {-1.27f, 1.4f, 0}});
    auto bumper = cut({{2.07f, .2f, 0}, {2.07f, .76f, .03f}, {2.2f, .76f, .03f}, {2.32f, 1.f, .03f}, {nose + .5f, 1.f, 0}, {nose + .5f, .2f, 0}});
    auto rearBumper = cut({{-1.90f, .2f, 0}, {-1.90f, .80f, .03f}, {tail + .62f, .80f, .06f}, {tail + .55f, .70f, .04f}, {tail - .5f, .70f, 0}, {tail - .5f, .2f, 0}});
    auto hatch = cut({{tail + .60f, 1.4f, 0}, {tail + .61f, .81f, .05f}, {tail + .54f, .71f, .04f}, {tail - .5f, .71f, 0}, {tail - .5f, 1.4f, 0}});
    auto flap = cut({{-1.60f, 1.03f, .04f}, {-1.77f, 1.03f, .04f}, {-1.77f, .87f, .04f}, {-1.60f, .87f, .04f}});
    auto sill = cut({{1.06f, .2f, 0}, {1.03f, .372f, .02f}, {-.90f, .372f, .02f}, {-.93f, .2f, 0}});
    auto skid = cut({{2.07f, .2f, 0}, {2.09f, .345f, .02f}, {nose + .5f, .355f, 0}, {nose + .5f, .2f, 0}});
    auto apron = cut({{-1.90f, .2f, 0}, {-1.91f, .46f, .02f}, {tail - .5f, .50f, 0}, {tail - .5f, .2f, 0}});
    Vec2 grips[]{{-.02f, 1.0f}, {-1.1f, 1.02f}};

    car.flanks({{frontDoor, white, car.body}, {rearDoor, white, car.body}, {bumper, car.paint, car.body},
                {rearBumper, car.paint, car.body}, {hatch, car.paint, car.body}, {flap, car.paint, car.body}, {sill, car.plastic, car.trim}},
               {headlamp, grille, lower, fog, tailLamp, car.cup(grips[0]), car.cup(grips[1])});
    car.arches(car.black, car.plastic, .05f);
    car.lids(.055f, car.paint);
    auto dlo = car.daylight({.96f, -1.f}, {-2.03f, .25f}, .058f, .014f, .035f);
    auto front = car.daylight({.66f, 0}, {-.095f, .02f}, .072f, .026f, .025f);
    auto rear = car.daylight({-.185f, .02f}, {-1.17f, .07f}, .072f, .026f, .025f);
    auto cargo = car.daylight({-1.235f, .07f}, {-1.97f, .25f}, .074f, .03f, .025f);
    float end = canopy.total;
    car.capStation = -1.975f;
    car.capMat = car.paint;
    car.glasshouse({front, rear, cargo}, {car.glass, car.privacy, car.privacy}, dlo, {.035f, canopy.station(.24f)},
                   {canopy.station(-2.03f), end - .06f}, white, car.paint);
    car.wipers(.075f, .66f);
    car.mirrors(.74f, car.plastic, {.075f, .118f, .088f});
    float finAt = canopy.station(-1.75f);
    car.fin(finAt, car.gloss);

    auto d = car.group("Exterior fittings", car.trim);
    auto l = car.group("Lamp internals", car.lamp);
    PartId duty = asset.register_part("Patrol equipment", "vehicle.emergency_equipment");
    PartId livery = asset.register_part("Livery graphics", "vehicle.marking");
    auto v = car.group("Livery graphics", livery);
    auto unit = std::to_string(100 + Rng(seed.child("unit")).range_int(11, 88));
    auto word = strokes(params.get_string("agency", "POLICE"), .205f, 1.5f);
    float wide = 0;
    for (Vec4 s : word) wide = std::max({wide, s.x, s.z});
    for (float s : sides) {
        auto f = d.mirrored(s), g = l.mirrored(s), m = v.mirrored(s);
        car.headlamp(g, headlamp, {{nose - .66f, .848f, .05f}, {nose - .85f, .862f, .045f}}, .05f, .45f);
        car.intake(f, grille, Car::Screen::Hex, .034f, car.gloss, .05f);
        car.intake(f, lower, Car::Screen::Bars, .05f, car.plastic);
        car.intake(f, fog, Car::Screen::Bars, .062f, car.plastic, .03f);
        car.taillamp(g, tailLamp, [&](Vec2 q) { return std::max(std::abs(q.y - .985f) - .02f, std::abs(q.x + 2.4f) - .15f); },
                     [&](Vec2 q) { return std::max(std::abs(q.y - .985f) - .02f, std::abs(q.x - tail - .60f) - .05f); });
        for (Vec2 q : grips) car.handle(f, q, car.plastic);
        car.overlay(f, skid, car.plastic, .005f);
        car.overlay(f, apron, car.plastic, .005f);
        // Lettering spans both doors over a tapering reflective band.
        float x0 = s > 0 ? wide / 2 + .02f : -wide / 2 + .02f;
        car.decal(m, word, {x0, .705f}, -s, .0225f, ink);
        auto band = cut({{1.085f, .665f, 0}, {1.085f, .625f, 0}, {-1.f, .585f, 0}, {-1.06f, .665f, 0}});
        m.sheet(band.lo, band.hi, .012f, ink, [&](Vec2 q) { return car.skin(q, .0012f); }, [&](Vec2 q) {
            float seam = std::abs(q.x + .145f) - .004f;
            return std::min({-band(q), seam, -std::max(frontDoor(q), -9.f) > -.004f ? 1.f : -rearDoor(q) - .004f});
        });
        auto tag = strokes(unit, .115f, 1.45f);
        car.decal(m, tag, {s > 0 ? -1.86f : -2.09f, .725f}, -s, .012f, frost);
        car.decal(m, tag, {s > 0 ? 1.44f : 1.20f, .94f}, -s, .011f, frost);
        // Seven-point shield on the front door.
        std::vector<Vec2> star;
        for (int i = 0; i < 14; i++) {
            float a = kPi * i / 7 + kHalfPi, k = i % 2 ? .052f : .095f;
            star.push_back(Vec2{.80f, 1.0f} + Vec2{std::cos(a), std::sin(a)} * k);
        }
        Region badge(star);
        m.sheet(badge.lo, badge.hi, .008f, gold, [&](Vec2 q) { return car.skin(q, .0012f); }, [&](Vec2 q) { return std::min(-badge(q), length(q - Vec2{.80f, 1.0f}) - .034f); });
        m.sheet(badge.lo, badge.hi, .006f, ink, [&](Vec2 q) { return car.skin(q, .0012f); }, [&](Vec2 q) { return .033f - length(q - Vec2{.80f, 1.0f}); });

        // Pillar spotlight: barrel lamp, clamp and handle shaft.
        auto e = f.as(duty);
        Vec3 root = canopy.side({.80f, canopy.belt(.80f) + .075f}), lampAt = root + Vec3{.075f, .125f, .05f};
        auto spot = e.local(at(lampAt) * Mat4::rotation_z(s > 0 ? .10f : .16f) * Mat4::rotation_y(-.08f));
        spot.patch(36, 14, powder, [](float u, float v) {
            float a = u * kTwoPi, r = .074f * std::pow(std::sin(kHalfPi * std::min(1.f, .02f + v * 1.05f)), .55f);
            return Vec3{-.1f + .13f * v, r * std::cos(a), r * std::sin(a)};
        });
        spot.trim(40, .006f, car.chrome, [](float u) { return Vec3{.031f, .074f * std::cos(u * kTwoPi), .074f * std::sin(u * kTwoPi)}; });
        spot.patch(36, 8, car.chrome, [](float u, float v) {
            float r = .071f * v;
            return Vec3{-.022f + .045f * v * v, r * std::cos(u * kTwoPi), r * std::sin(u * kTwoPi)};
        });
        spot.patch(36, 6, car.clear, [](float u, float v) {
            float r = .072f * v;
            return Vec3{.036f - .008f * v * v, r * std::cos(u * kTwoPi), r * std::sin(u * kTwoPi)};
        });
        e.rod(root - Y * .02f, lampAt - Vec3{.02f, .06f, .02f}, .013f, powder, 14);
        e.oval(root, {.034f, .014f, .03f}, powder);

        // Wrap-around push bumper wing, two rails joined at the corner.
        auto rail = [&](float z, float reach, float turn) {
            return [=, &car](float t) {
                float a = lerpf(nose, nose - reach, t);
                return car.skin({a, z}, .105f - turn * smoothstep(.75f, 1.f, t));
            };
        };
        auto low = rail(.60f, 1.02f, .045f), high = rail(.80f, 1.02f, .045f);
        e.trim(44, .021f, powder, low, 12);
        e.trim(44, .021f, powder, high, 12);
        e.trim(18, .021f, powder, [&](float t) {
            Vec3 a = low(1), b = high(1);
            return lerp(a, b, t) + normalize(Vec3{-.75f, .65f, 0}) * (.035f * std::sin(kPi * t));
        }, 12);
        Vec3 stand = car.skin({nose - .30f, .70f}, .10f);
        e.patch(6, 30, powder, [&](float u, float v) {
            float z = lerpf(.36f, .985f, v), k = 2 * u - 1;
            return Vec3{stand.x + .016f + .012f * (1 - k * k) - .05f * smoothstep(.8f, 1.f, v) - .06f * smoothstep(.25f, 0, v), stand.y + .042f * k, z};
        });
        e.box({stand.x - .005f, stand.y, .67f}, {.05f, .07f, .6f}, powder, .012f);
        e.box({stand.x - .10f, stand.y, .43f}, {.22f, .05f, .09f}, powder, .01f);
        e.box({stand.x + .024f, stand.y, .70f}, {.022f, .055f, .52f}, car.black, .009f);
        for (float z : {.52f, .74f, .9f}) e.rod({stand.x + .035f, stand.y, z}, {stand.x + .041f, stand.y, z}, .009f, car.steel, 6);
        // Warning modules on the bar, mirror and rear quarter.
        auto module = [&](Mat4 frame, Mat optic, Vec3 size) {
            auto b = g.as(duty).local(frame);
            b.box({}, {size.x, size.y + .012f, size.z + .012f}, car.gloss, .004f);
            for (int i = 0; i < 6; i++) b.oval({size.x * .5f, (i - 2.5f) * size.y / 6, 0}, {.006f, size.y / 13, size.z * .42f}, optic, .8f, 12);
        };
        module(at(Vec3{stand.x + .04f, .16f, .90f}), s > 0 ? car.red : blue, {.02f, .13f, .026f});
        module(car.mount({tail + .35f, 1.13f}, .008f), s > 0 ? car.red : blue, {.02f, .13f, .022f});
    }
    auto e = car.group("Push bumper cross members", duty);
    for (float z : {.60f, .80f, .93f}) {
        auto p = car.skin({nose - .3f, .7f}, .10f);
        e.rod({p.x + .012f, -p.y, z}, {p.x + .012f, p.y, z}, .019f, powder, 16);
    }
    for (int i = -3; i <= 3; i++) {
        float x = car.skin({nose - .3f, .7f}, .10f).x + .012f;
        e.rod({x, i * .08f, .60f}, {x, i * .08f, .80f}, .006f, powder, 8);
    }

    // Roof lightbar: extruded tray, coloured outer domes over LED heads.
    float barAt = canopy.station(-.12f);
    Vec3 seat = canopy.loft({barAt, 0});
    auto bar = car.group("Lightbar", duty).local(at(seat + Z * .062f));
    auto section = [](float a, float w, float h) {
        auto soft = [](float k) { return std::copysign(std::pow(std::abs(k), .55f), k); };
        return Vec2{w * soft(std::cos(a)), h * soft(std::sin(a))};
    };
    auto pod = [&](Mat mat, float y0, float y1, float w, float h, float z, bool top) {
        bar.patch(30, 26, mat, [&](float u, float t) {
            float y = lerpf(y0, y1, t), k = std::max(0.f, 1 - std::pow(std::abs(y) / .625f, 9.f));
            Vec2 c = section(top ? u * kPi : u * kTwoPi, w * std::pow(k, .4f), h * std::pow(k, .5f));
            return Vec3{c.x - .07f * sq(y / .625f), y, z + c.y};
        });
    };
    pod(powder, -.62f, .62f, .148f, .016f, 0, false);
    pod(blueDome, -.62f, -.165f, .14f, .062f, .012f, true);
    pod(redDome, .165f, .62f, .14f, .062f, .012f, true);
    pod(car.clear, -.16f, .16f, .14f, .062f, .012f, true);
    for (float y : {-.1625f, .1625f}) bar.box({-.005f, y, .036f}, {.285f, .006f, .076f}, car.gloss, .003f);
    for (int i = 0; i < 9; i++)
        for (float x : sides) {
            float y = (i - 4) * .128f, off = -.07f * sq(y / .625f);
            Mat optic = i < 3 ? blue : i > 5 ? car.red : car.white;
            bar.box({x * .088f + off, y, .038f}, {.03f, .112f, .036f}, car.gloss, .004f);
            for (int k = 0; k < 6; k++) bar.oval({x * .104f + off, y + (k - 2.5f) * .017f, .038f}, {.007f, .0072f, .013f}, optic, .8f, 10);
        }
    bar.box({0, 0, .02f}, {.1f, 1.1f, .012f}, car.alloy, .003f);
    for (float y : sides) {
        bar.box({0, y * .50f, -.040f}, {.16f, .05f, .062f}, powder, .01f);
        bar.trim(12, .008f, powder, [&](float t) { return lerp(Vec3{0, y * .56f, -.012f}, canopy.loft({barAt, y * .655f}) - seat - Z * .058f, t); }, 6, .4f);
    }
    bar.trim(14, .0055f, car.black, [&](float t) { return lerp(Vec3{-.13f, .1f, -.01f}, canopy.loft({barAt + .28f, .1f}) - seat - Z * .06f, t) - Z * (.01f * std::sin(kPi * t)); });

    // Fleet number across the white roof for aerial units.
    auto aerial = strokes(unit, .62f, 1.42f);
    float span = 0;
    for (Vec4 s : aerial) span = std::max({span, s.x, s.z});
    float r0 = canopy.station(-.62f);
    v.sheet({-.05f, -.05f}, {span + .05f, .67f}, .02f, ink, [&](Vec2 q) { return canopy.loft({r0 + .62f - q.y, span / 2 - q.x}, .0014f); },
            [&](Vec2 q) { return .044f - vinyl(aerial, q); });
    // Whip aerials on sprung bases.
    for (Vec2 q : {Vec2{canopy.station(-1.52f), .38f}, Vec2{canopy.station(-1.52f), -.38f}}) {
        Vec3 p = canopy.loft(q);
        e.rod(p - Z * .005f, p + Z * .018f, .021f, powder, 20, .014f);
        e.rod(p + Z * .018f, p + Z * .07f, .0065f, car.chrome, 12);
        float tall = q.y > 0 ? .5f : .3f;
        e.trim(18, .0021f, car.black, [&](float t) { return p + Vec3{-.07f * t * t * (1 + env.wind_damage), 0, .07f + tall * t}; }, 6);
    }
    e.oval(canopy.loft({canopy.station(-1.4f), 0}, .006f), {.055f, .055f, .022f}, car.gloss, .8f);

    d.local(car.mount({nose, .955f}, .002f)).oval({}, {.008f, .075f, .03f}, car.chrome, .95f);
    d.local(car.mount({nose, .955f}, .007f)).oval({}, {.006f, .066f, .023f}, car.finish("emblem_enamel", {.01f, .02f, .09f}, .1f, .2f, 0, .8f), .95f);
    car.plate(d, car.mount({tail, .90f}, .011f), "E" + unit + "47", {.6f, .61f, .58f}, {.01f, .03f, .09f});
    d.local(car.mount({tail, .995f}, .008f)).box({}, {.024f, .62f, .022f}, car.chrome, .006f);
    auto rearWord = strokes("POLICE", .085f, 1.5f);
    float rw = 0;
    for (Vec4 s : rearWord) rw = std::max({rw, s.x, s.z});
    v.sheet({-.01f, -.01f}, {rw + .01f, .095f}, .008f, frost, [&](Vec2 q) {
        float y = rw / 2 - q.x;
        Vec3 p = car.skin({tail + std::abs(y), 1.045f + q.y}, .0014f);
        return Vec3{p.x, std::copysign(p.y, y), p.z};
    }, [&](Vec2 q) { return .0095f - vinyl(rearWord, q); });
    for (float y : {.52f, .60f})
        geom_ops::append_mesh(d.mesh, geom_ops::make_hollow_cylinder(.026f, .03f, .18f, 28, 1, car.chrome, car.trim), at({-2.42f, y, .385f}) * Mat4::rotation_y(kHalfPi));

    Mat vinylSeat = car.finish("patrol_seat_cloth", {.019f, .02f, .023f}, .1f, .85f);
    Mat stitch = car.finish("seat_piping", {.03f, .03f, .034f}, .08f, .7f);
    Mat soft = car.finish("moulded_dash", {.016f, .016f, .018f}, .07f, .72f);
    car.interior(vinylSeat, stitch, soft);
    car.headlining(.2f, -2.f, .55f);
    // Prisoner screen, console and mobile terminal.
    auto c = car.group("Patrol cabin equipment", car.cabin);
    for (int i = -8; i <= 8; i++) c.rod({-.50f, i * .078f, .95f}, {-.44f, i * .078f, 1.56f}, .005f, powder, 6);
    for (float z : {.95f, 1.25f, 1.56f}) c.rod({-.50f + (z - .95f) * .1f, -.66f, z}, {-.50f + (z - .95f) * .1f, .66f, z}, .011f, powder);
    c.box({-.51f, 0, .72f}, {.02f, 1.36f, .46f}, powder, .006f);
    auto terminal = c.local(at({.33f, -.02f, 1.12f}) * Mat4::rotation_z(-.35f));
    terminal.box({}, {.24f, .30f, .02f}, car.plastic, .006f);
    terminal.local(at({.12f, 0, .1f}) * Mat4::rotation_y(.3f)).box({}, {.014f, .30f, .21f}, car.gloss, .005f);
    c.rod({.33f, -.02f, .75f}, {.33f, -.02f, 1.12f}, .022f, powder);

    car.underbody();
    Mat enamel = car.finish("caliper_iron", {.12f, .115f, .11f}, .2f, .5f, .5f);
    car.wheels({.spokes = 10, .dish = .03f, .steelie = true, .face = powder, .side = powder, .caliper = enamel}, 8);
    car.parking({.half = {3.f, 1.45f}, .drip = 1.6f, .stop = false});
    asset.terrain_hint.preferred_target_z = .85f;
    asset.terrain_hint.preferred_camera_dist = 5;
    car.finalize(2240);
    return true;
}
} // namespace
SIERRA_DEFINE_ASSET("police_patrol_cruiser", "vehicle.emergency",
                    "Black-and-white patrol interceptor with push bumper, roof lightbar, spotlights and pursuit wheels", generate)
