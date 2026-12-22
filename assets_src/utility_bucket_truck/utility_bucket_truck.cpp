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

CarForm form() {
    CarForm f;
    f.shell.half = 1.05f;
    f.shell.roll = .065f;
    f.shell.power = 3.5f;
    f.shell.corner = {3.32f, 3.f};
    f.shell.top = Spline({{-.5f, 1.72f}, {1.2f, 1.71f}, {2.1f, 1.70f}, {2.7f, 1.665f}, {3.3f, 1.60f}, {3.9f, 1.52f}, {4.9f, 1.49f}});
    f.shell.bottom = Spline({{-.5f, .66f}, {1.2f, .66f}, {2.2f, .66f}, {3.4f, .60f}, {4.9f, .56f}});
    f.shell.face[0] = Spline({{.5f, 4.02f}, {.65f, 4.08f}, {.85f, 4.1f}, {1.1f, 4.09f}, {1.35f, 4.06f}, {1.5f, 4.f}});
    f.shell.face[1] = Spline({{.3f, 4.f}, {.8f, 4.02f}, {1.6f, 4.f}});
    f.axleF = 3.02f;
    f.axleR = -50;
    f.tyre = {.425f, .25f, .25f};
    f.opening = .505f;
    f.shell.relief = [](float s, float z) {
        float d = std::hypot(s - 3.02f, z - .413f) - .505f, nose = smoothstep(2.3f, 2.8f, s);
        return -.03f * sq(1 - saturate((z - .62f) / .25f)) - .03f * sq(saturate((z - 1.3f) / .36f)) -
               .01f * bell((z - 1.12f) / .2f) * (1 - nose) + .04f * bell((d - .02f) / .13f) +
               .016f * bell((z - 1.44f) / .05f) * (1 - nose) - .05f * nose * smoothstep(1.15f, 1.35f, z);
    };
    f.rail = {{2.42f, 0}, {2.24f, 1.97f}, {2.06f, 2.27f}, {1.86f, 2.43f}, {1.5f, 2.48f}, {1.05f, 2.47f}, {.3f, 2.4f}, {-.2f, 0}};
    f.crown = {{0, .14f}, {.12f, .11f}, {.24f, .07f}, {.4f, .05f}, {1, .04f}};
    f.shelf = .02f;
    f.lean = .15f;
    f.curl = .13f;
    f.hoodCrown = .07f;
    f.deckCrown = 0;
    f.hip = {1.52f, 1.30f};
    f.rearSeat = 0;
    f.floor = .95f;
    f.cutaway = 1.02f;
    return f;
}

// Tapered rectangular boom with rolled corners between two pins.
void boom(Assembly a, Vec3 from, Vec3 to, Vec2 r0, Vec2 r1, Mat mat, float square = 5) {
    Vec3 d = normalize(to - from), side = normalize(cross(Z, d)), up = cross(d, side);
    a.around((from + to) * .5f).patch(36, 24, mat, [&](float u, float v) {
        float t = u * kTwoPi, c = std::cos(t), s = std::sin(t);
        float k = std::pow(std::pow(std::abs(c), square) + std::pow(std::abs(s), square), -1 / square);
        Vec2 r = r0 + (r1 - r0) * v;
        return lerp(from, to, v) + side * (r.x * c * k) + up * (r.y * s * k);
    });
}

bool generate(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& asset) {
    asset = {};
    asset.asset_name = "utility_bucket_truck";
    asset.category = "vehicle.utility";
    Vec3 fleet{params.get_float("paint_r", .64f), params.get_float("paint_g", .645f), params.get_float("paint_b", .63f)};
    Truck car(asset, seed, env, params, form(), clamp(fleet, 0, 1), 0);
    auto& shell = car.shell;
    auto& canopy = car.canopy;
    float nose = shell.limit(0);
    PartId service = asset.register_part("Utility service body", "vehicle.body");
    PartId aerial = asset.register_part("Aerial device", "vehicle.boom");
    PartId basket = asset.register_part("Insulated basket", "vehicle.bucket");
    PartId safety = asset.register_part("Outriggers, chocks and cones", "vehicle.safety_equipment");
    Mat paint = car.paint;
    Mat fibreglass = car.finish("filament_wound_fibreglass", {.5f, .49f, .42f}, .52f, .34f, 0, .55f);
    Mat boomSteel = car.basecoat("boom_enamel", {.6f, .605f, .59f}, 0);
    Mat tread = car.finish("aluminium_tread_plate", {.4f, .405f, .41f}, .46f, .36f, .85f);
    Mat deckMat = car.finish("anti_slip_deck", {.032f, .033f, .035f}, .06f, .9f);
    Mat rubberMat = car.finish("moulded_rubber", {.014f, .014f, .015f}, .04f, .82f);
    Mat hose = car.finish("hydraulic_hose", {.013f, .013f, .014f}, .04f, .55f);
    Mat orange = car.finish("safety_orange_pvc", {.62f, .10f, .008f}, .62f, .45f);
    Mat reflective = car.finish("retroreflective_white", {.6f, .61f, .6f}, .6f, .3f, 0, .4f);
    Mat yellow = car.finish("chrome_yellow", {.6f, .34f, .012f}, .56f, .4f, 0, .4f);
    Mat hiRed = car.finish("retroreflective_red", {.42f, .015f, .012f}, .5f, .3f, 0, .4f);
    Mat amberDome = car.pane("amber_beacon_dome", {.92f, .42f, .02f}, .8f);
    Mat mark = car.finish("fleet_marking", {.012f, .03f, .075f}, .1f, .3f, 0, .5f);
    Mat plank = asset.custom_materials.register_material([&] {
        auto m = asset.custom_materials.get(mat_id(B::WeatheredTimber));
        m.name = "outrigger_cribbing";
        return m;
    }());

    auto cut = Region::filleted;
    auto box = [&](float x0, float x1, float z0, float z1, float r) { return cut({{x0, z0, r}, {x1, z0, r}, {x1, z1, r}, {x0, z1, r}}); };
    auto headlamp = cut({{3.50f, 1.33f, .04f}, {nose - .56f, 1.35f, .03f}, {nose - .56f, 1.07f, .04f}, {3.58f, 1.08f, .05f}});
    auto grille = cut({{nose - .52f, 1.42f, .06f}, {nose + .52f, 1.42f, .06f}, {nose + .50f, 1.0f, .06f}, {nose - .50f, 1.0f, .06f}});
    auto lower = box(nose - .46f, nose + .46f, .66f, .78f, .03f);
    auto door = cut({{2.33f, 2.f, 0}, {2.33f, 1.25f, .1f}, {2.24f, .80f, .06f}, {1.16f, .80f, .05f}, {1.16f, 2.f, 0}});
    auto bumper = cut({{3.55f, .4f, 0}, {3.55f, .94f, .03f}, {nose + .5f, .94f, 0}, {nose + .5f, .4f, 0}});
    Vec2 grip{1.33f, 1.52f};
    car.flanks({{door, paint, car.body}, {bumper, car.chrome, car.trim}}, {headlamp, grille, lower, car.cup(grip)});
    car.arches(car.black, car.plastic, .06f);
    car.lids(.07f, paint);
    auto dlo = car.daylight({2.36f, -.6f}, {1.14f, 0}, .062f, .016f, .035f);
    auto window = car.daylight({2.19f, -.2f}, {1.20f, 0}, .08f, .03f, .035f);
    car.glasshouse({window}, {car.glass}, dlo, {.04f, canopy.station(1.92f)}, {}, paint, paint);
    car.wipers(.075f, .75f);

    auto d = car.group("Cab fittings", car.trim);
    auto l = car.group("Lamp internals", car.lamp);
    auto number = std::to_string(4000 + Rng(seed.child("fleet")).range_int(100, 988));
    for (float s : sides) {
        auto f = d.mirrored(s), g = l.mirrored(s);
        car.headlamp(g, headlamp, {{nose - .74f, 1.21f, .085f}}, .55f, .95f);
        car.intake(f, grille, Car::Screen::Bars, .075f, car.chrome, .07f);
        car.intake(f, lower, Car::Screen::Mesh, .035f, car.plastic);
        f.bead(grille, .016f, car.chrome, [&](Vec2 q) { return car.skin(q, .003f); }, .016f, 10);
        g.sheet({3.44f, 1.0f}, {3.62f, 1.05f}, .01f, car.amber, [&](Vec2 q) { return car.skin(q, .005f); });
        car.handle(f, grip, car.plastic);
        Vec3 root = canopy.side({2.13f, canopy.belt(2.13f) + .06f}), c = root + Vec3{.12f, .34f, .26f};
        for (float z : {-.02f, .42f}) f.rod(root + Z * z, c + Vec3{0, -.05f, z - .2f}, .014f, car.plastic);
        f.oval(c, {.055f, .115f, .25f}, car.plastic, .45f, 32);
        f.oval(c + Vec3{-.03f, 0, .05f}, {.03f, .1f, .16f}, car.chrome, .4f, 28);
        f.oval(c + Vec3{-.03f, 0, -.16f}, {.03f, .095f, .055f}, car.chrome, .5f, 24);
        // Tread-plate steps and a grab handle at the door.
        for (float z : {.42f, .66f}) f.box({1.72f, .98f, z}, {.78f, .24f, .035f}, tread, .008f);
        for (float x : {1.36f, 2.08f}) f.box({x, .93f, .54f}, {.03f, .1f, .28f}, car.graphite, .005f);
        f.trim(24, .014f, car.chrome, [&](float t) { return canopy.side({1.09f, lerpf(1.75f, 2.2f, t)}, .05f * std::pow(std::sin(kPi * clampf(t, .001f, .999f)), .3f)); });
        // Door roundel and fleet number.
        auto bolt = cut({{1.68f, 1.42f, 0}, {1.90f, 1.42f, 0}, {1.80f, 1.265f, 0}, {1.91f, 1.265f, 0}, {1.66f, 1.03f, 0}, {1.735f, 1.21f, 0}, {1.63f, 1.21f, 0}});
        auto disc = Car::ellipse({1.77f, 1.225f}, {.225f, .225f});
        f.sheet(disc.lo, disc.hi, .014f, mark, [&](Vec2 q) { return car.skin(q, .0014f); }, [&](Vec2 q) { return std::min(-disc(q), bolt(q)); });
        f.sheet(bolt.lo, bolt.hi, .014f, yellow, [&](Vec2 q) { return car.skin(q, .0014f); }, [&](Vec2 q) { return -bolt(q); });
        car.decal(f, strokes(number, .10f, 1.45f), {s > 0 ? 2.92f : 2.62f, 1.44f}, -s, .010f, mark);
    }
    car.plate(d, car.mount({nose, .86f}, .012f), car.registration("plate"), {.6f, .6f, .57f}, {.05f, .05f, .06f});
    d.local(car.mount({nose, 1.21f}, .014f)).oval({}, {.015f, .11f, .045f}, car.chrome, .95f);
    d.local(car.mount({nose, 1.21f}, .024f)).oval({}, {.009f, .096f, .034f}, car.graphite, .95f);
    for (int i = -2; i <= 2; i++) {
        Vec3 p = canopy.loft({canopy.station(1.72f), i * (std::abs(i) == 2 ? .37f : .16f)});
        l.oval(p + Z * .012f, {.04f, .05f, .024f}, car.amber, .8f, 20);
    }

    // Service body: side packs with hemmed doors and a raised rear deck.
    float front = .86f, tail = -3.6f, rearAxle = -1.92f, wide = 1.22f, low = .70f, high = 1.62f, wellR = .56f;
    auto b = car.group("Service body", service).around({-1.6f, 0, 1.1f});
    auto well = [&](Vec2 q) { return q.y > car.axle ? std::hypot(q.x - rearAxle, q.y - car.axle) - wellR : std::abs(q.x - rearAxle) - wellR; };
    auto pack = box(tail, front, low, high, .02f);
    std::vector<Region> doors{box(.17f, .80f, .76f, 1.55f, .04f), box(-.58f, .11f, .76f, 1.55f, .04f), box(-1.28f, -.64f, 1.05f, 1.55f, .04f),
                              box(-2.56f, -1.34f, 1.05f, 1.55f, .04f), box(-3.54f, -2.62f, .76f, 1.55f, .04f)};
    float inner = .73f;
    for (float s : sides) {
        auto f = b.mirrored(s);
        auto face = [&](float proud) { return [=](Vec2 q) { return Vec3{q.x, wide + proud, q.y}; }; };
        f.sheet(pack.lo, pack.hi, .045f, paint, face(0), [&](Vec2 q) {
            float k = std::min(-pack(q), well(q));
            for (auto& r : doors) k = std::min(k, r(q) - .02f);
            return k;
        }, .025f);
        for (auto& r : doors) // Finely cut jambs lap the broad sheet
            f.sheet(r.lo - Vec2(.035f), r.hi + Vec2(.035f), .012f, paint, face(0), [&](Vec2 q) {
                float k = std::min({-pack(q), well(q), .05f - r(q)});
                for (auto& o : doors) k = std::min(k, o(q) - .004f);
                return k;
            }, .025f);
        f.as(car.trim).sheet(pack.lo, pack.hi, .12f, car.black, face(-.02f), [&](Vec2 q) { return std::min(-pack(q), well(q)) - .004f; });
        for (auto& r : doors) {
            // Shallow pressed panel with a continuous hinge and paddle latch.
            f.sheet(r.lo, r.hi, .022f, paint, [&](Vec2 q) {
                return Vec3{q.x, wide + .007f - .006f * smoothstep(.055f, .075f, -r(q)), q.y};
            }, [&](Vec2 q) { return std::min(-r(q) - .003f, well(q) - .03f); }, .02f);
            Vec2 c = (r.lo + r.hi) * .5f;
            bool lateral = r.hi.x - r.lo.x > .9f;
            Vec3 latch = lateral ? Vec3{c.x, wide + .008f, r.lo.y + .1f} : Vec3{r.lo.x + .09f, wide + .008f, c.y};
            f.as(car.trim).box(latch, {.10f, .01f, .13f}, car.chrome, .012f);
            f.as(car.trim).box(latch + Vec3{0, .006f, -.01f}, {.07f, .008f, .075f}, car.graphite, .008f);
            f.as(car.trim).rod(latch + Vec3{0, .004f, .045f}, latch + Vec3{0, .011f, .045f}, .011f, car.chrome, 14);
            if (lateral) f.as(car.trim).rod({r.lo.x + .02f, wide + .006f, r.hi.y + .002f}, {r.hi.x - .02f, wide + .006f, r.hi.y + .002f}, .007f, car.steel, 8);
            else if (r.lo.y < 1) f.as(car.trim).rod({r.hi.x + .002f, wide + .006f, r.lo.y + .02f}, {r.hi.x + .002f, wide + .006f, r.hi.y - .02f}, .007f, car.steel, 8);
        }
        // Pack top in tread plate, inner wall, ends and wheel opening.
        f.sheet({tail, inner}, {front, wide + .008f}, .1f, tread, [&](Vec2 q) { return Vec3{q.x, q.y, high + .004f}; }, [](Vec2) { return 1.f; }, 0);
        f.box({(front + tail) / 2, wide - .004f, high - .004f}, {front - tail + .01f, .035f, .03f}, tread, .006f);
        f.box({(front + tail) / 2, inner - .01f, (high + 1.02f) / 2}, {front - tail, .02f, high - 1.02f}, paint, .003f);
        for (float x : {front - .005f, tail + .005f}) f.box({x, (inner + wide) / 2, (low + high) / 2}, {.02f, wide - inner, high - low - .004f}, paint, .004f);
        f.box({(rearAxle + wellR + front) / 2, (inner + wide) / 2 - .015f, low + .01f}, {front - rearAxle - wellR, wide - inner - .03f, .02f}, car.black);
        f.box({(tail + rearAxle - wellR) / 2, (inner + wide) / 2 - .015f, low + .01f}, {rearAxle - wellR - tail, wide - inner - .03f, .02f}, car.black);
        auto lip = [&](float u, float grow) { float a = lerpf(.53f, kPi - .53f, u), r = wellR - .012f + grow; return Vec3{rearAxle - r * std::cos(a), 0, car.axle + r * std::sin(a)}; };
        f.as(car.trim).patch(60, 6, rubberMat, [&](float u, float v) { return lip(u, .072f * v) + Y * (wide + .002f + .028f * std::sin(kPi * std::min(1.f, .2f + v))); });
        f.as(car.chassis).patch(60, 2, car.black, [&](float u, float v) { return lip(u, 0) + Y * lerpf(wide, .5f, v); });
        f.as(car.chassis).box({rearAxle, .48f, .85f}, {1.2f, .02f, .6f}, car.black);
        // Conspicuity tape, clearance lamps, mud flaps.
        for (int i = 0; i < 16; i++) {
            float x = lerpf(tail + .16f, front - .1f, i / 15.f);
            if (std::abs(x - rearAxle) < wellR + .13f) continue;
            f.as(car.trim).box({x, wide + .003f, low + .034f}, {.145f, .005f, .036f}, i % 2 ? hiRed : reflective, 0);
        }
        for (float x : {front - .06f, tail + .07f}) f.as(car.lamp).oval({x, wide + .008f, high - .032f}, {.035f, .016f, .018f}, x > 0 ? car.amber : car.red, .7f, 18);
        f.as(car.trim).box({rearAxle - .70f, .98f, .44f}, {.012f, .56f, .52f}, rubberMat, .004f);
    }
    // Deck with drainage ribs, headboard and tail shelf.
    b.box({(front + tail) / 2, 0, 1.0f}, {front - tail, 2 * inner, .05f}, deckMat, .004f);
    for (int i = -6; i <= 6; i++) b.box({(front + tail) / 2, i * .108f, 1.029f}, {front - tail - .06f, .03f, .01f}, tread, .003f);
    b.box({tail - .25f, 0, .96f}, {.52f, 2.44f, .06f}, tread, .008f);
    b.box({tail - .50f, 0, .88f}, {.06f, 2.44f, .20f}, paint, .012f);
    b.box({tail - .42f, 0, .56f}, {.12f, 1.9f, .12f}, car.graphite, .012f);
    auto rear = car.group("Rear markings and lamps", car.trim).around({0, 0, 1});
    rear.sheet({-1.2f, .79f}, {1.2f, .97f}, .03f, yellow, [&](Vec2 q) { return Vec3{tail - .532f, q.x, q.y}; }, [](Vec2 q) { float k = (std::abs(q.x) + q.y) / .3f; return .25f - std::abs(k - std::floor(k) - .5f); });
    rear.sheet({-1.2f, .79f}, {1.2f, .97f}, .03f, hiRed, [&](Vec2 q) { return Vec3{tail - .532f, q.x, q.y}; }, [](Vec2 q) { float k = (std::abs(q.x) + q.y) / .3f; return std::abs(k - std::floor(k) - .5f) - .25f; });
    for (float s : sides) {
        auto g = l.mirrored(s);
        for (int i = 0; i < 3; i++) {
            Vec3 p{tail - .012f, .98f, 1.22f + .13f * i};
            g.oval(p, {.022f, .055f, .055f}, i == 0 ? car.white : i == 1 ? car.amber : car.red, .95f, 26);
            g.trim(36, .008f, car.graphite, [&](float t) { return p + Vec3{-.003f, .06f * std::cos(t * kTwoPi), .06f * std::sin(t * kTwoPi)}; }, 6);
        }
    }
    car.plate(rear, at({tail - .54f, .62f, .70f}) * Mat4::rotation_z(kPi), car.registration("plate"), {.6f, .6f, .57f}, {.05f, .05f, .06f});
    rear.box({tail - .50f, 0, .52f}, {.2f, .13f, .13f}, car.graphite, .01f);
    rear.trim(30, .03f, car.graphite, [&](float t) { return Vec3{tail - .60f + .05f * std::cos(t * kTwoPi), .07f * std::sin(t * kTwoPi), .52f}; });

    // Cab guard carries the boom cradle and warning lightbar.
    auto h = car.group("Cab guard and lightbar", service);
    for (float s : sides) {
        h.box({.93f, s * .98f, 1.68f}, {.07f, .07f, 1.86f}, paint, .01f);
        h.box({.93f, s * .70f, .79f}, {.07f, .60f, .07f}, car.graphite, .01f);
        h.box({1.25f, s * .98f, 2.63f}, {.70f, .06f, .06f}, paint, .01f);
        h.trim(12, .02f, paint, [&](float t) { return lerp(Vec3{.93f, s * .98f, 2.32f}, Vec3{1.22f, s * .98f, 2.62f}, t); });
    }
    for (float x : {.93f, 1.58f}) h.box({x, 0, 2.63f}, {.07f, 2.02f, .06f}, paint, .01f);
    for (int i = -8; i <= 8; i++) h.rod({.96f, i * .11f, 2.64f}, {1.56f, i * .11f, 2.64f}, .007f, car.graphite, 6);
    for (int i = -8; i <= 8; i++) h.rod({.93f, i * .11f, 2.52f}, {.93f, i * .11f, 2.62f}, .007f, car.graphite, 6);
    auto lights = h.as(car.lamp).local(at({1.62f, 0, 2.70f}));
    lights.box({0, 0, 0}, {.20f, 1.34f, .035f}, car.plastic, .01f);
    for (float s : sides) {
        lights.patch(24, 22, amberDome, [&](float u, float v) {
            float a = u * kPi, k = std::pow(std::max(0.f, 1 - std::pow(std::abs(2 * v - 1), 9.f)), .4f);
            return Vec3{.098f * std::copysign(std::pow(std::abs(std::cos(a)), .6f), std::cos(a)) * k, s * lerpf(.18f, .66f, v), .016f + .075f * std::pow(std::abs(std::sin(a)), .6f) * k};
        });
        for (int i = 0; i < 4; i++)
            for (float x : sides) {
                lights.box({x * .055f, s * (.25f + .115f * i), .05f}, {.03f, .095f, .04f}, car.gloss, .004f);
                for (int k = 0; k < 4; k++) lights.oval({x * .073f, s * (.25f + .115f * i) + (k - 1.5f) * .022f, .05f}, {.006f, .009f, .014f}, car.amber, .8f, 10);
            }
    }
    lights.box({0, 0, .05f}, {.17f, .33f, .066f}, car.gloss, .012f);

    // Rear-mounted turntable, knuckle booms folded over the cab guard.
    auto m = car.group("Aerial device", aerial);
    Vec3 foot{-2.95f, .12f, 1.02f}, pin{-2.95f, .12f, 2.32f}, elbow{2.62f, .12f, 3.06f};
    m.box(foot + Z * .12f, {.92f, .92f, .26f}, car.graphite, .03f);
    m.rod(foot + Z * .24f, foot + Z * .62f, .27f, boomSteel, 48, .235f);
    m.rod(foot + Z * .62f, foot + Z * .70f, .37f, car.graphite, 60);
    m.rod(foot + Z * .70f, foot + Z * .76f, .345f, boomSteel, 60);
    for (int i = 0; i < 20; i++) {
        Vec3 r{.31f * std::cos(i * kTwoPi / 20), .31f * std::sin(i * kTwoPi / 20), .76f};
        m.rod(foot + r, foot + r + Z * .018f, .014f, car.steel, 6);
    }
    for (float s : sides) {
        // Turret cheeks taper to the lower boom pin.
        auto cheek = cut({{foot.x - .28f, 1.76f, .04f}, {foot.x + .30f, 1.76f, .04f}, {foot.x + .16f, 2.36f, .12f}, {foot.x - .15f, 2.44f, .12f}});
        for (float t : {0.f, .035f})
            m.around({foot.x, foot.y + s * .205f, 2.05f}).sheet(cheek.lo, cheek.hi, .05f, boomSteel, [&](Vec2 q) { return Vec3{q.x, foot.y + s * (.187f + t), q.y}; }, [&](Vec2 q) { return -cheek(q); }, .018f);
    }
    m.rod(pin - Y * .26f, pin + Y * .26f, .055f, car.steel, 28);
    boom(m, pin - normalize(elbow - pin) * .16f, elbow, {.145f, .185f}, {.12f, .145f}, boomSteel);
    Vec3 along = normalize(elbow - pin);
    for (float t : {.02f, .34f, .72f, .97f}) boom(m, lerp(pin, elbow, t) - along * .05f, lerp(pin, elbow, t) + along * .05f, {.158f - .02f * t, .198f - .035f * t}, {.158f - .02f * t, .198f - .035f * t}, boomSteel);
    // Main lift ram beneath the lower boom.
    Vec3 ram0{foot.x + .34f, foot.y, 1.86f}, ram1 = lerp(pin, elbow, .30f) - Z * .20f;
    m.rod(ram0, lerp(ram0, ram1, .6f), .062f, boomSteel, 26);
    m.rod(lerp(ram0, ram1, .6f), ram1, .036f, car.chrome, 24);
    m.rod(lerp(ram0, ram1, .57f), lerp(ram0, ram1, .61f), .07f, car.graphite, 26);
    for (Vec3 p : {ram0, ram1}) m.rod(p - Y * .13f, p + Y * .13f, .032f, car.steel, 18);
    m.box(ram1 + Z * .04f, {.2f, .2f, .16f}, boomSteel, .02f);
    // Elbow knuckle, with the upper boom folded back alongside.
    float shift = -.33f;
    Vec3 top = elbow + Vec3{.06f, 0, .29f}, upper = top + Vec3{0, shift, 0}, tip{-2.94f, foot.y + shift, 3.2f};
    m.rod(elbow - Y * .19f, elbow + Y * .19f, .10f, car.graphite, 32);
    for (float y : {-.155f, .155f}) boom(m, elbow + Y * y, top + Y * y, {.02f, .13f}, {.02f, .11f}, boomSteel, 3.f);
    m.rod(upper - Y * .15f, top + Y * .17f, .065f, car.steel, 28);
    m.rod(upper - Y * .16f, upper + Y * .16f, .125f, boomSteel, 36);
    Vec3 back = normalize(tip - upper), s0 = upper + back * 1.15f, s1 = tip - back * .62f;
    boom(m, upper, s0, {.105f, .125f}, {.10f, .12f}, boomSteel);
    boom(m, s0 - back * .12f, s1, {.092f, .112f}, {.08f, .095f}, fibreglass, 4.f);
    boom(m, s1 - back * .10f, tip, {.088f, .102f}, {.082f, .095f}, boomSteel);
    for (Vec3 p : {s0, s1}) boom(m, p - back * .03f, p + back * .03f, {.113f, .133f}, {.113f, .133f}, car.graphite);
    for (float t : {.36f, .40f}) boom(m, lerp(s0, s1, t) - back * .018f, lerp(s0, s1, t) + back * .018f, {.0915f, .1105f}, {.0915f, .1105f}, mark, 4.f);
    m.rod(lerp(pin, elbow, .60f) + Vec3{0, .0f, .16f}, lerp(pin, elbow, .86f) + Z * .19f, .052f, boomSteel, 24);
    m.rod(lerp(pin, elbow, .86f) + Z * .19f, elbow + Vec3{-.05f, 0, .17f}, .03f, car.chrome, 20);
    // Padded rests take the stowed booms.
    Vec3 rest = lerp(pin, elbow, (1.26f - pin.x) / (elbow.x - pin.x));
    m.box({1.26f, foot.y, 2.65f}, {.10f, .50f, .04f}, car.graphite, .006f);
    m.box({1.26f, foot.y, (2.66f + rest.z - .15f) / 2}, {.08f, .24f, std::max(.02f, rest.z - .16f - 2.66f)}, car.graphite, .006f);
    m.box({-1.35f, foot.y + shift, 3.085f}, {.09f, .23f, .05f}, rubberMat, .012f);
    m.box({-1.35f, foot.y + shift + .10f, 2.86f}, {.05f, .05f, .44f}, car.graphite, .006f);
    // Hose bundle leaves the turret and follows both booms.
    for (int i = 0; i < 5; i++) {
        float y = (i - 2) * .026f;
        std::vector<Vec3> knots{foot + Vec3{.27f - y, .165f, .72f}, pin + Vec3{.28f - y, .165f, -.22f}};
        for (float t : {.09f, .2f, .35f, .5f, .65f, .8f, .92f}) knots.push_back(lerp(pin, elbow, t) + Vec3{0, .162f - .02f * t, .02f + y - (t == .35f || t == .65f ? .012f : 0)});
        for (Vec3 p : {Vec3{.0f, .195f, .02f + y}, Vec3{.18f, .195f, .10f + y * .8f}, Vec3{.27f, .06f, .25f + y * .5f}, Vec3{.25f, shift + .12f + y, .37f}, Vec3{.08f, shift + y, .45f}}) knots.push_back(elbow + p);
        for (float t : {.3f, .6f, .9f}) knots.push_back(lerp(upper, s0, t) + Vec3{0, y, .142f});
        std::vector<Vec2> track[3];
        float run = 0;
        for (size_t j = 0; j < knots.size(); j++) {
            if (j) run += length(knots[j] - knots[j - 1]);
            for (int c = 0; c < 3; c++) track[c].push_back({run, (&knots[j].x)[c]});
        }
        Spline px(track[0]), py(track[1]), pz(track[2]);
        m.trim(130, .0095f, hose, [&](float t) { return Vec3{px(t * run), py(t * run), pz(t * run)}; }, 6);
    }
    m.box(lerp(upper, s0, .9f) + Z * .135f, {.07f, .17f, .05f}, car.graphite, .008f);
    for (float t : {.2f, .5f, .8f}) m.box(lerp(pin, elbow, t) + Vec3{0, .155f - .02f * t, .02f}, {.05f, .03f, .17f}, car.graphite, .006f);

    // Jib head, levelling pin and lined single-person basket.
    auto k = car.group("Basket", basket);
    Vec3 hang = tip + Vec3{-.06f, -.06f, -.02f};
    m.rod(tip - Y * .24f, tip + Y * .14f, .058f, car.steel, 26);
    boom(m, hang + Vec3{0, -.12f, .12f}, hang + Vec3{0, -.12f, -.62f}, {.05f, .075f}, {.045f, .065f}, boomSteel);
    m.rod(hang + Vec3{0, -.05f, .02f}, hang + Vec3{0, -.18f, .02f}, .10f, car.graphite, 30);
    Vec3 mid{hang.x, hang.y - .53f, 2.47f};
    m.box({mid.x, mid.y + .36f, 2.76f}, {.30f, .06f, .34f}, car.graphite, .012f);
    auto tub = [&](float inset, float z0, float z1, Mat mat, bool floor) {
        auto ring = [=](float u, float v) {
            float t = u * kTwoPi, c = std::cos(t), n = std::sin(t), r = std::pow(std::pow(std::abs(c), 6.f) + std::pow(std::abs(n), 6.f), -1 / 6.f);
            float w = .305f - .02f * (1 - v) - inset;
            return Vec3{mid.x + w * c * r, mid.y + w * n * r, lerpf(z0, z1, v)};
        };
        k.around(mid).patch(64, 14, mat, ring);
        if (floor) k.patch(64, 4, mat, [&](float u, float v) { return lerp(Vec3{mid.x, mid.y, z0}, ring(u, 0), v); });
        return ring;
    };
    float base = 1.98f, brim = 3.05f;
    auto outer = tub(0, base, brim, fibreglass, true);
    auto liner = tub(.022f, base + .03f, brim + .006f, car.white, true);
    k.trim(90, .024f, rubberMat, [&](float t) { return lerp(outer(t, 1), liner(t, 1), .5f); }, 10);
    for (float z : {.18f, .5f}) k.patch(64, 5, fibreglass, [&](float u, float v) { Vec3 p = outer(u, z + .05f * v), c{mid.x, mid.y, p.z}; return p + normalize(p - c) * (.012f * std::sin(kPi * v)); });
    k.box({mid.x - .30f, mid.y, 2.39f}, {.05f, .30f, .035f}, fibreglass, .01f);
    k.box({mid.x + .05f, mid.y + .335f, 3.11f}, {.30f, .10f, .10f}, car.graphite, .015f);
    for (int i = 0; i < 4; i++) {
        Vec3 p{mid.x - .05f + .06f * i, mid.y + .335f, 3.16f};
        k.rod(p, p + Vec3{.012f, 0, .09f}, .006f, car.chrome, 8);
        k.oval(p + Vec3{.012f, 0, .095f}, {.014f, .014f, .016f}, i == 0 ? car.red : car.plastic, 1, 14);
    }

    // Down-and-out outriggers braced on timber cribbing.
    auto o = car.group("Outriggers and chocks", safety);
    float set = saturate(params.get_float("outriggers_deployed", 1));
    for (float x : {.98f, -3.42f}) {
        o.box({x, 0, .60f}, {.17f, 2.06f, .15f}, car.graphite, .012f);
        for (float s : sides) {
            auto f = o.mirrored(s).around({x, 1.2f, .5f});
            float reach = 1.14f + .30f * set, pad = lerpf(.42f, .085f, set);
            f.box({x, reach - .1f, .60f}, {.125f, .72f, .105f}, boomSteel, .008f);
            f.box({x, reach + .16f, .76f}, {.15f, .15f, .78f}, boomSteel, .014f);
            f.box({x, reach + .16f, 1.16f}, {.17f, .17f, .035f}, car.graphite, .008f);
            f.rod({x, reach + .16f, pad + .03f}, {x, reach + .16f, .40f}, .042f, car.chrome, 24);
            f.box({x, reach + .16f, pad + .012f}, {.30f, .30f, .026f}, car.graphite, .008f);
            f.rod({x, reach + .16f, pad + .02f}, {x, reach + .16f, pad + .075f}, .075f, car.graphite, 24, .055f);
            for (int i = 0; i < 5; i++) f.box({x + .002f, reach + .236f, .47f + .13f * i}, {.152f, .004f, .05f}, i % 2 ? hiRed : yellow, 0);
            if (set > .5f) for (int i = -1; i <= 1; i++) f.box({x + i * .152f, reach + .16f, .034f}, {.145f, .46f, .072f}, plank, .006f);
            f.trim(18, .009f, hose, [&](float t) { return Vec3{x + .09f, lerpf(.95f, reach + .13f, t), .68f + .38f * std::sin(t * kHalfPi) + .02f * std::sin(t * 9)}; }, 6);
        }
    }
    // Rubber chocks at the rear duals.
    auto chock = [&](Assembly f, Vec3 p, float dir) {
        auto w = cut({{-.13f, 0, .012f}, {.13f, 0, .012f}, {.115f, .04f, .02f}, {-.05f, .175f, .03f}, {-.12f, .165f, .02f}});
        auto c = f.local(at(p) * Mat4::scale({dir, 1, 1})).around({0, 0, .07f});
        for (float s : sides) c.sheet(w.lo, w.hi, .012f, rubberMat, [&](Vec2 q) { return Vec3{q.x, s * .10f, q.y}; }, [&](Vec2 q) { return -w(q); });
        c.patch(70, 2, rubberMat, [&](float u, float v) { Vec2 q = w.along(u); return Vec3{q.x, .2f * v - .1f, q.y}; });
        c.patch(70, 2, yellow, [&](float u, float v) { Vec2 q = w.along(u); return Vec3{q.x * 1.012f, .03f * v - .015f, q.y * 1.012f + .0005f}; });
    };
    for (float s : sides) {
        auto f = o.mirrored(s);
        chock(f, {rearAxle + .425f, 1.08f, 0}, -1);
        chock(f, {rearAxle - .425f, 1.08f, 0}, 1);
        // Stowed pair in a pocket ahead of the wheel.
        f.box({-.96f, 1.16f, .78f}, {.36f, .16f, .10f}, car.graphite, .006f);
        chock(f, {-.96f, 1.16f, .80f}, 1);
    }
    // Traffic cones: a stack in the tail rack and a taper round the work zone.
    Prototype proto;
    proto.name = "Traffic cone";
    Assembly c{proto.meshes.emplace_back(), safety, {}, {0, 0, .2f}};
    auto cone = [&](float z) { return lerpf(.135f, .028f, (z - .035f) / .665f); };
    c.box({0, 0, .0175f}, {.36f, .36f, .035f}, rubberMat, .012f);
    auto shellOf = [&](float z0, float z1, float proud, Mat mat) {
        c.patch(40, 3, mat, [&](float u, float v) { float z = lerpf(z0, z1, v), r = cone(z) + proud; return Vec3{r * std::cos(u * kTwoPi), r * std::sin(u * kTwoPi), z}; });
    };
    shellOf(.033f, .70f, 0, orange);
    shellOf(.44f, .58f, .0015f, reflective);
    shellOf(.29f, .385f, .0015f, reflective);
    c.trim(30, .008f, orange, [](float t) { return Vec3{.026f * std::cos(t * kTwoPi), .026f * std::sin(t * kTwoPi), .70f}; }, 8);
    c.rod({0, 0, .60f}, {0, 0, .69f}, .02f, car.black, 16);
    for (size_t i = 0; i < c.mesh.positions.size(); i++) {
        c.mesh.attrs[i].height_above_ground = c.mesh.positions[i].z;
        c.mesh.attrs[i].wear = car.wear * (.1f + .4f * bell(c.mesh.positions[i].z / .2f));
    }
    InstanceGroup cones;
    cones.prototype_index = asset.add_prototype(std::move(proto));
    for (int i = 0; i < 6; i++) cones.add(at({tail - .27f, -.86f, .99f + .062f * i}) * Mat4::rotation_z(.05f * i));
    Rng rng(seed.child("cones"));
    for (Vec2 q : {Vec2{4.4f, 1.62f}, Vec2{1.9f, 1.98f}, Vec2{-1.4f, 2.02f}, Vec2{-4.4f, 1.55f}, Vec2{-4.7f, -1.1f}}) {
        float dx = rng.range(-.08f, .08f), dy = rng.range(-.06f, .06f), yaw = rng.range(0, kTwoPi);
        bool down = rng.uniform() < .6f * env.wind_damage;
        cones.add(at({q.x + dx, q.y + dy, down ? .17f : 0}) * Mat4::rotation_z(yaw) * Mat4::rotation_y(down ? 1.72f : 0));
    }
    asset.instances.push_back(std::move(cones));
    o.trim(24, .012f, car.graphite, [&](float t) { float a = t * 1.5f * kPi; return Vec3{tail - .27f + .235f * std::cos(a), -.86f + .24f * std::sin(a), 1.16f}; });

    // Working load on the deck: reel, crossarm, coil and tool chest.
    auto w = car.group("Deck load", service);
    for (float s : sides) {
        w.rod({-.05f, s * .27f - .12f, 1.42f}, {-.05f, s * .30f - .12f, 1.42f}, .37f, plank, 48);
        w.box({-.05f, s * .36f - .12f, 1.23f}, {.09f, .04f, .42f}, car.graphite, .006f);
    }
    w.rod({-.05f, -.40f, 1.42f}, {-.05f, .16f, 1.42f}, .17f, plank, 32);
    for (int i = 0; i < 13; i++) Truck::hoop(w, {-.05f, -.37f + .0405f * i, 1.42f}, Vec2(.285f - .012f * (i % 3 == 1)), .0195f, car.steel);
    w.box({-1.15f, .50f, 1.17f}, {.92f, .36f, .28f}, tread, .012f);
    w.box({-1.15f, .50f, 1.32f}, {.94f, .38f, .03f}, tread, .008f);
    w.box({-1.55f, -.45f, 1.09f}, {2.3f, .1f, .12f}, plank, .008f);
    w.box({-1.45f, -.32f, 1.09f}, {2.3f, .1f, .12f}, plank, .008f);
    for (int i = 0; i < 4; i++) w.trim(60, .014f, hose, [&](float t) { float a = t * kTwoPi; return Vec3{.42f + .19f * std::cos(a), .45f + .19f * std::sin(a), 1.05f + .026f * i}; }, 7);
    for (float s : sides) {
        // Extension ladder rail and hot-stick tube on the pack tops.
        w.rod({-2.4f, s * 1.12f, high + .075f}, {.62f, s * 1.12f, high + .075f}, .056f, s > 0 ? orange : car.white, 24);
        for (float x : {-2.4f, .62f}) w.rod({x - .02f, s * 1.12f, high + .075f}, {x + .02f, s * 1.12f, high + .075f}, .063f, car.plastic, 24);
        for (float x : {-1.9f, .1f}) w.box({x, s * 1.12f, high + .02f}, {.05f, .15f, .04f}, car.graphite, .005f);
    }

    car.frame(tail - .45f, 3.3f, .80f, rearAxle);
    auto u = car.group("Tanks and power take-off", car.chassis);
    u.box({.35f, 0, .72f}, {.9f, 1.4f, .3f}, car.black, .03f);
    u.rod({.2f, -.62f, .62f}, {.95f, -.62f, .62f}, .2f, tread, 32);
    u.trim(40, .042f, car.steel, [&](float t) { return Vec3{lerpf(2.f, -4.2f, t), .60f + .3f * smoothstep(.85f, 1.f, t), .62f}; }, 12);

    Mat cloth = car.finish("work_seat_vinyl", {.035f, .036f, .04f}, .12f, .6f);
    Mat stitch = car.finish("seat_piping", {.07f, .07f, .075f}, .12f, .8f);
    Mat soft = car.finish("cab_moulding", {.03f, .03f, .031f}, .1f, .74f);
    car.interior(cloth, stitch, soft, false);
    car.headlining(1.95f, 1.05f, .6f);
    auto wallOf = car.group("Cab rear wall", car.body);
    wallOf.around({1.6f, 0, 1.6f}).sheet({-.95f, .72f}, {.95f, 2.5f}, .06f, paint, [](Vec2 q) { return Vec3{1.025f, q.x, q.y}; }, [&](Vec2 q) {
        float top = canopy.rz(canopy.station(1.03f)), y = q.y < 1.7f ? .98f : canopy.side({1.03f, q.y}).y;
        return std::min({top - .012f - q.y, y - .01f - std::abs(q.x), std::max(std::abs(q.x) - .5f, std::max(1.82f - q.y, q.y - 2.25f))});
    });
    wallOf.as(car.window).box({1.03f, 0, 2.03f}, {.008f, 1.0f, .44f}, car.gloss, .002f);
    car.underbody();
    Mat white = car.finish("painted_disc_wheel", {.56f, .565f, .56f}, .52f, .36f, 0, .5f);
    uint32_t wheel = car.wheelPrototype("Commercial wheel", car.tyre, {.spokes = 10, .dish = .05f, .steelie = true, .face = white, .side = car.graphite, .caliper = car.graphite});
    car.axles(wheel, wheel, car.track, {1.06f, .77f}, rearAxle, 0);
    car.parking({.half = {4.85f, 2.15f}, .drip = 2.9f, .stop = false});
    asset.terrain_hint.preferred_target_z = 1.55f;
    asset.terrain_hint.preferred_camera_dist = 8;
    car.settle({{car.axleF, car.axle}, {rearAxle, car.axle}}, .68f, .54f);
    asset.bounds = geom_ops::compute_asset_bounds(asset);
    asset.estimated_mass_kg = 8850;
    return true;
}
} // namespace
SIERRA_DEFINE_ASSET("utility_bucket_truck", "vehicle.utility",
                    "Line-service bucket truck with knuckle boom, insulated basket, service body and outriggers", generate)
