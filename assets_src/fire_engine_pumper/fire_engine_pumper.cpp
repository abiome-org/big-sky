#include "sierra/geom_ops.hpp"
#include "sierra/plugin.hpp"

#include <algorithm>
#include <cmath>
#include <functional>
#include <string>
#include <string_view>
#include <vector>

namespace {
using namespace sierra;
using B = BuiltinMaterial;
using Mat = MaterialId;
constexpr Vec3 X{1, 0, 0}, Y{0, 1, 0}, Z{0, 0, 1};
constexpr float sides[]{-1, 1};

float sq(float x) { return x * x; }
float bell(float x) { return std::exp(-x * x); }
Mat4 at(Vec3 p) { return Mat4::translation(p); }

struct Rect {
    float l, r, b, t;
    Rect inset(float m) const { return {l + m, r - m, b + m, t - m}; }
    bool contains(float u, float v) const { return u > l && u < r && v > b && v < t; }
    Vec2 mid() const { return {(l + r) * .5f, (b + t) * .5f}; }
};
struct Opening {
    Rect rect;
    float radius;
};

// Maps two coordinates in metres and an outward offset to asset space.
using Surface = std::function<Vec3(float, float, float)>;
Surface plane(Vec3 origin, Vec3 u, Vec3 v) {
    Vec3 n = normalize(cross(u, v));
    return [=](float a, float b, float d) { return origin + u * a + v * b + n * d; };
}

// Perimeter samples pair up between any two rounded rectangles, so a ring can
// join a square panel cell to a radiused aperture without a T-junction.
constexpr int kArc = 5, kEdge = 7, kRing = 4 * (kArc + kEdge);
Vec2 perimeter(Rect r, float radius, int i) {
    auto arc = [&](int corner, float t) {
        corner %= 4;
        float a = kHalfPi * (corner + t);
        Vec2 o{corner == 0 || corner == 3 ? r.r - radius : r.l + radius,
               corner < 2 ? r.t - radius : r.b + radius};
        return o + Vec2{std::cos(a), std::sin(a)} * radius;
    };
    int corner = (i % kRing) / (kArc + kEdge), j = i % (kArc + kEdge);
    if (j <= kArc)
        return arc(corner, float(j) / kArc);
    Vec2 a = arc(corner, 1), b = arc(corner + 1, 0);
    return a + (b - a) * (float(j - kArc) / kEdge);
}

std::vector<float> stations(float lo, float hi, std::vector<float> marks, float step) {
    marks.push_back(lo);
    marks.push_back(hi);
    std::sort(marks.begin(), marks.end());
    std::vector<float> out{lo};
    for (float m : marks) {
        if (m <= out.back() + 1e-4f || m > hi + 1e-4f)
            continue;
        float a = out.back();
        int n = std::max(1, int(std::ceil((m - a) / step)));
        for (int i = 1; i <= n; i++)
            out.push_back(lerpf(a, m, float(i) / n));
    }
    return out;
}

// Single-stroke gothic capitals on a 4 by 6 grid. Digit pairs are x,y knots.
std::string_view glyph(char c) {
    switch (c) {
    case 'A':
        return "000516364540 0343";
    case 'B':
        return "00063645443303 3342413000";
    case 'C':
        return "4536160501103041";
    case 'D':
        return "00063645413000";
    case 'E':
        return "46060040 0333";
    case 'F':
        return "460600 0333";
    case 'G':
        return "45361605011030414323";
    case 'H':
        return "0006 4046 0343";
    case 'I':
        return "2026";
    case 'K':
        return "0006 4602 1340";
    case 'L':
        return "060040";
    case 'M':
        return "0006234640";
    case 'N':
        return "00064046";
    case 'O':
    case '0':
        return "100105163645413010";
    case 'P':
        return "00063645443303";
    case 'R':
        return "00063645443303 2340";
    case 'S':
        return "453616050413334241301001";
    case 'T':
        return "0646 2620";
    case 'U':
        return "060110304146";
    case 'V':
        return "062046";
    case 'W':
        return "0610243046";
    case 'X':
        return "0046 0640";
    case 'Y':
        return "062346 2320";
    case '1':
        return "152620";
    case '2':
        return "05163645440040";
    case '3':
        return "05163645443313 33424130 301001";
    case '4':
        return "30360242";
    case '5':
        return "46060333424130 3000";
    case '6':
        return "4536160501103041423303";
    case '7':
        return "064610";
    case '8':
        return "130405163645443313 1302011030414233";
    case '9':
        return "0110304145361605041343";
    case '.':
        return "2021";
    case '-':
        return "1333";
    }
    return {};
}

// Unit diagonals between square strokes stand for quarter turns.
std::vector<Vec2> rounded(const std::vector<Vec2> &in) {
    std::vector<Vec2> out{in.front()};
    int n = in.size();
    bool loop = length(in.front() - in.back()) < .1f;
    for (int i = 0; i + 1 < n; i++) {
        Vec2 a = in[i], e = in[i + 1] - a;
        auto straight = [&](int k) {
            if (loop)
                k = (k + n - 1) % (n - 1);
            if (k < 0 || k + 1 >= n)
                return Vec2{};
            Vec2 d = in[k + 1] - in[k];
            return std::abs(d.x * d.y) > .1f ? Vec2{} : d;
        };
        if (std::abs(e.x) == 1 && std::abs(e.y) == 1) {
            Vec2 p = straight(i - 1), q = straight(i + 1);
            bool upright = p.y != 0 || q.x != 0, level = p.x != 0 || q.y != 0;
            if (upright != level)
                for (int j = 1; j < 5; j++) {
                    float t = j * kHalfPi / 5, s = std::sin(t), c = 1 - std::cos(t);
                    out.push_back(a + (upright ? Vec2{e.x * c, e.y * s} : Vec2{e.x * s, e.y * c}));
                }
        }
        out.push_back(in[i + 1]);
    }
    return out;
}

struct Assembly {
    Mesh &mesh;
    PartId part;
    Mat4 frame{};
    Assembly local(Mat4 xf) const { return {mesh, part, frame * xf}; }
    Assembly as(PartId id) const { return {mesh, id, frame}; }
    void box(Vec3 p, Vec3 size, Mat mat, float bevel = .004f) const {
        geom_ops::append_mesh(mesh, geom_ops::make_beveled_box(size * .5f, bevel, mat, part), frame * at(p));
    }
    void rod(Vec3 p, Vec3 q, float r, Mat mat, int n = 10) const {
        auto b = Basis::from_normal(q - p);
        geom_ops::append_mesh(mesh, geom_ops::make_cylinder(r, r, length(q - p), n, 1, mat, part),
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
                if (i == cols || j == rows)
                    continue;
                if (flip)
                    std::swap(b, d);
                m.indices.insert(m.indices.end(), {a, b, c, a, c, d});
            }
        geom_ops::append_mesh(mesh, m, frame);
    }
    void dome(Vec3 p, Vec3 r, Mat mat, float shape = .78f, int n = 24) const {
        auto power = [=](float k) { return std::copysign(std::pow(std::abs(k), shape), k); };
        patch(n, n / 2, mat, [&](float u, float v) {
            float a = u * kTwoPi, b = (v - .5f) * 3.1414f, c = power(std::cos(b));
            return p + r * Vec3{power(std::cos(a)) * c, power(std::sin(a)) * c, power(std::sin(b))};
        });
    }
    // Filleted tube through a knot list. The end rows close at zero radius.
    void pipe(const std::vector<Vec3> &knots, float r, Mat mat, float bend = .05f, int n = 10) const {
        std::vector<Vec3> path{knots.front(), knots.front()};
        for (size_t i = 1; i + 1 < knots.size(); i++) {
            Vec3 a = knots[i - 1], b = knots[i], c = knots[i + 1];
            float k = std::min({bend, .48f * length(a - b), .48f * length(c - b)});
            Vec3 p = b + normalize(a - b) * k, q = b + normalize(c - b) * k;
            for (int j = 0; j <= 5; j++) {
                float t = j / 5.f;
                path.push_back(lerp(lerp(p, b, t), lerp(b, q, t), t));
            }
        }
        path.push_back(knots.back());
        path.push_back(knots.back());
        int last = path.size() - 1;
        Vec3 axis{};
        patch(n, last, mat, [&](float u, float v) {
            int i = std::lround(v * last);
            Vec3 dir =
                normalize(path[std::min(last, i + 1 + (i == 0))] - path[std::max(0, i - 1 - (i == last))]);
            if (!u)
                axis = i == 0 ? Basis::from_normal(dir).tangent : normalize(axis - dir * dot(axis, dir));
            float radius = i == 0 || i == last ? 0 : r, a = u * kTwoPi;
            return path[i] + radius * (axis * std::cos(a) + cross(dir, axis) * std::sin(a));
        });
    }
    void hoop(Vec3 c, Vec3 u, Vec3 v, float r, Mat mat, int n = 40, int around = 8) const {
        Vec3 axis = normalize(cross(u, v));
        patch(around, n, mat, [&](float a, float b) {
            Vec3 arm = u * std::cos(b * kTwoPi) + v * std::sin(b * kTwoPi);
            return c + arm + r * (normalize(arm) * std::cos(a * kTwoPi) - axis * std::sin(a * kTwoPi));
        });
    }

    static bool reversed(const Surface &f, Vec2 p) {
        constexpr float e = .003f;
        Vec3 o = f(p.x, p.y, 0), u = f(p.x + e, p.y, 0) - o, v = f(p.x, p.y + e, 0) - o;
        return dot(cross(u, v), f(p.x, p.y, .01f) - o) < 0;
    }
    void sheet(const Surface &f, Rect r, Mat mat, float d = 0, float step = .12f) const {
        int nu = std::max(1, int(std::ceil((r.r - r.l) / step))),
            nv = std::max(1, int(std::ceil((r.t - r.b) / step)));
        patch(
            nu, nv, mat, [&](float u, float v) { return f(lerpf(r.l, r.r, u), lerpf(r.b, r.t, v), d); },
            reversed(f, r.mid()));
    }
    void ring(const Surface &f, Rect a, float ra, Rect b, float rb, Mat mat, float da = 0, float db = 0,
              int rows = 1) const {
        patch(
            kRing, rows, mat,
            [&](float u, float v) {
                int i = std::lround(u * kRing);
                Vec2 p = perimeter(a, ra, i), q = perimeter(b, rb, i), m = p + (q - p) * v;
                return f(m.x, m.y, lerpf(da, db, v));
            },
            reversed(f, a.mid()));
    }
    void fill(const Surface &f, Rect r, float radius, Mat mat, float d = 0, float step = .16f) const {
        std::vector<float> rows;
        for (int i = 0; i < kArc; i++)
            rows.push_back(r.b + radius * (1 - std::cos(kHalfPi * i / kArc)));
        for (float v : stations(r.b + radius, r.t - radius, {}, step))
            rows.push_back(v);
        for (int i = kArc; i-- > 0;)
            rows.push_back(r.t - radius * (1 - std::cos(kHalfPi * i / kArc)));
        patch(
            std::max(2, int((r.r - r.l) / step)), rows.size() - 1, mat,
            [&](float u, float v) {
                float z = rows[std::lround(v * (rows.size() - 1))];
                float edge = std::max({0.f, radius - (z - r.b), radius - (r.t - z)});
                float cut = radius - std::sqrt(std::max(0.f, sq(radius) - sq(edge)));
                return f(lerpf(r.l + cut, r.r - cut, u), z, d);
            },
            reversed(f, r.mid()));
    }
    // Raised (or, with negative height, recessed) panel with a chamfered edge.
    void pad(const Surface &f, Rect r, float radius, float height, Mat mat, float bevel = .006f) const {
        Rect top = r.inset(bevel);
        float rt = std::max(.0005f, radius - bevel);
        ring(f, r, radius, r, radius, mat, 0, height * .8f);
        ring(f, r, radius, top, rt, mat, height * .8f, height);
        fill(f, top, rt, mat, height);
    }
    void outline(const Surface &f, Rect r, float radius, float thick, Mat mat, float d = 0) const {
        patch(6, kRing, mat, [&](float u, float v) {
            int i = std::lround(v * kRing);
            Vec2 a = perimeter(r, radius, i), q = perimeter(r, radius, i + 1),
                 p = perimeter(r, radius, i + kRing - 1);
            Vec2 t = q - p;
            float l = std::max(1e-5f, length(t)), c = std::cos(u * kTwoPi) * thick,
                  s = std::sin(u * kTwoPi) * thick;
            return f(a.x + t.y / l * c, a.y - t.x / l * c, d - s);
        });
    }
    void trace(const Surface &f, Vec2 a, Vec2 b, float thick, Mat mat, float d = 0, float step = .15f) const {
        int n = std::max(1, int(length(b - a) / step));
        std::vector<Vec3> path;
        for (int i = 0; i <= n; i++) {
            Vec2 p = a + (b - a) * (float(i) / n);
            path.push_back(f(p.x, p.y, d));
        }
        pipe(path, thick, mat, .001f, 6);
    }
    // One continuous stamping. Rows below `split` stretch down to `base(u)`,
    // which carries wheel arches without cutting the panel into pieces. Rows
    // above it can stretch to `crest(u)` where a wing meets a bonnet.
    void wall(const Surface &f, Rect r, const std::vector<Opening> &holes, Mat mat, float step = .1f,
              const std::function<float(float)> &base = {}, float split = 0, std::vector<float> us = {},
              const std::function<float(float)> &crest = {}) const {
        std::vector<float> vs;
        if (base)
            vs.push_back(split);
        for (auto &h : holes) {
            us.insert(us.end(), {h.rect.l, h.rect.r});
            vs.insert(vs.end(), {h.rect.b, h.rect.t});
        }
        us = stations(r.l, r.r, us, step);
        vs = stations(r.b, r.t, vs, step);
        Mesh m;
        m.default_part = part;
        m.default_material = mat;
        bool flip = reversed(f, r.mid());
        for (size_t j = 0; j < vs.size(); j++)
            for (size_t i = 0; i < us.size(); i++) {
                float u = us[i], v = vs[j];
                if (base && v < split)
                    v = lerpf(base(u), split, (v - r.b) / (split - r.b));
                if (crest && v > split)
                    v = lerpf(split, crest(u), (v - split) / (r.t - split));
                uint32_t a = m.positions.size(), b = a + 1, d = a + us.size(), c = d + 1;
                m.positions.push_back(f(u, v, 0));
                if (i + 1 == us.size() || j + 1 == vs.size())
                    continue;
                float mu = (u + us[i + 1]) * .5f, mv = (vs[j] + vs[j + 1]) * .5f;
                if (std::any_of(holes.begin(), holes.end(), [&](auto &h) { return h.rect.contains(mu, mv); }))
                    continue;
                if (flip)
                    std::swap(b, d);
                m.indices.insert(m.indices.end(), {a, b, c, a, c, d});
            }
        geom_ops::append_mesh(mesh, m, frame);
        for (auto &h : holes)
            ring(f, h.rect, .0002f, h.rect, h.radius, mat);
    }
    template <class Lo, class Hi> void band(const Surface &f, float u0, float u1, Lo lo, Hi hi, Mat mat,
                                            float d = .0018f, float step = .04f, int rows = 6) const {
        patch(
            std::max(1, int((u1 - u0) / step)), rows, mat,
            [&](float u, float v) {
                float s = lerpf(u0, u1, u);
                return f(s, lerpf(lo(s), hi(s), v), d);
            },
            reversed(f, {(u0 + u1) * .5f, lo((u0 + u1) * .5f)}));
    }
    // Diagonal reflective tape trimmed to a rectangle.
    void slash(const Surface &f, Rect r, float u0, float width, float slope, Mat mat,
               float d = .0018f) const {
        float reach = std::abs(slope) * (r.t - r.b);
        if (u0 + width + reach < r.l || u0 - reach > r.r)
            return;
        patch(
            3, std::max(2, int((r.t - r.b) / .012f)), mat,
            [&](float u, float v) {
                float a = u0 + slope * v * (r.t - r.b);
                return f(lerpf(clampf(a, r.l, r.r), clampf(a + width, r.l, r.r), u), lerpf(r.b, r.t, v), d);
            },
            reversed(f, r.mid()));
    }
    void text(const Surface &f, Vec2 center, float height, std::string_view s, Mat mat, float weight = .17f,
              float d = .0022f, float squeeze = 1, bool mirror = false) const {
        float unit = squeeze * height / 6, w = weight * height * .5f * std::sqrt(squeeze),
              pitch = 6.1f * unit;
        auto advance = [&](char c) {
            return c == 'I' ? .55f * pitch : c == ' ' || c == '1' ? .72f * pitch : pitch;
        };
        float span = -2.1f * unit;
        for (char c : s)
            span += advance(c);
        float cursor = center.x - span * .5f, low = center.y - height * .5f;
        for (char c : s) {
            auto g = glyph(c);
            std::vector<Vec2> line;
            float shift = (advance(c) - pitch) * .5f;
            auto stroke = [&] {
                if (line.size() < 2)
                    return;
                std::vector<Vec2> knots;
                std::swap(knots, line);
                // Short chords let long strokes drape over a crowned panel.
                for (Vec2 k : rounded(knots)) {
                    Vec2 p{cursor + shift + k.x * unit, low + w + k.y * (height - 2 * w) / 6};
                    Vec2 a = line.empty() ? p : line.back();
                    for (int j = 1, m = std::ceil(length(p - a) / .07f); j < m; j++)
                        line.push_back(a + (p - a) * (float(j) / m));
                    line.push_back(p);
                }
                int n = line.size();
                bool loop = length(line.front() - line.back()) < 1e-5f;
                patch(
                    n - 1, weight * height > .05f ? 3 : 1, mat,
                    [&](float u, float v) {
                        int i = std::lround(u * (n - 1));
                        auto dir = [&](int k) {
                            Vec2 e = line[k + 1] - line[k];
                            return e / length(e);
                        };
                        Vec2 a = i ? dir(i - 1) : loop ? dir(n - 2) : dir(0);
                        Vec2 b = i < n - 1 ? dir(i) : loop ? dir(0) : dir(n - 2);
                        Vec2 na{-a.y, a.x}, nb{-b.y, b.x}, m = na + nb;
                        m = m * (2 / std::max(1.35f, dot(m, m)));
                        Vec2 p = line[i] + m * (w * (2 * v - 1));
                        if (!loop && i == 0)
                            p = p - a * w;
                        if (!loop && i == n - 1)
                            p = p + a * w;
                        if (mirror)
                            p.x = 2 * center.x - p.x;
                        return f(p.x, p.y, d);
                    },
                    reversed(f, center) != mirror);
                line.clear();
            };
            for (size_t i = 0; i < g.size(); i++) {
                if (g[i] == ' ') {
                    stroke();
                    continue;
                }
                line.push_back({float(g[i] - '0'), float(g[i + 1] - '0')});
                i++;
            }
            stroke();
            cursor += advance(c);
        }
    }
    // Axis along +Y. Knots are axial position and radius, ordered so that the
    // exposed face lies left of travel (outboard for a falling radius).
    void lathe(const std::vector<Vec2> &profile, Mat mat, int n = 48,
               const std::function<Vec3(Vec3)> &load = {}) const {
        patch(n, profile.size() - 1, mat, [&](float u, float v) {
            Vec2 p = profile[std::lround(v * (profile.size() - 1))];
            float a = u == 1 ? 0 : u * kTwoPi;
            Vec3 q{std::cos(a) * p.y, p.x, -std::sin(a) * p.y};
            return load ? load(q) : q;
        });
    }
};

// Coachwork on a rounded plan. `s` runs along the outline from the front
// centreline, positive down the left side, so glass can wrap a corner.
struct Shell {
    float front, rear, half;
    float noseBow, tailBow, noseRadius, tailRadius;
    float low, cant, cove, crown;
    float lean = 0, ripple = .0011f;
    std::function<float(float)> rake{};
    float rakeFrom = 1e9f; // Station where the sides begin to follow the screen
    std::function<float(float, float)> deck{};
    std::vector<Vec2> pos{}, nrm{};
    std::vector<float> dist{};
    float length = 0, sideS = 0, sideX = 0;

    void init() {
        auto end = [&](float bow, float r, float tip, float dir, bool reverse) {
            std::vector<Vec2> p, n;
            float y = half - r, a = 0;
            for (int i = 0; i < 12; i++) {
                a = std::atan(2 * bow * y / sq(half));
                y = half - r + r * std::sin(a);
            }
            for (int i = 0; i < 40; i++) {
                float t = y * i / 40, b = std::atan(2 * bow * t / sq(half));
                p.push_back({tip - dir * bow * sq(t / half), t});
                n.push_back({dir * std::cos(b), std::sin(b)});
            }
            float c = tip - dir * bow * sq(y / half) - dir * r * std::cos(a);
            for (int i = 0; i <= 24; i++) {
                float b = lerpf(a, kHalfPi, i / 24.f);
                p.push_back({c + dir * r * std::cos(b), half - r + r * std::sin(b)});
                n.push_back({dir * std::cos(b), std::sin(b)});
            }
            if (reverse) {
                std::reverse(p.begin(), p.end());
                std::reverse(n.begin(), n.end());
            }
            pos.insert(pos.end(), p.begin(), p.end());
            nrm.insert(nrm.end(), n.begin(), n.end());
        };
        end(noseBow, noseRadius, front, 1, false);
        size_t k = pos.size() - 1;
        end(tailBow, tailRadius, rear, -1, true);
        dist = {0};
        for (size_t i = 1; i < pos.size(); i++)
            dist.push_back(dist.back() + sierra::length(pos[i] - pos[i - 1]));
        length = dist.back();
        sideS = dist[k];
        sideX = pos[k].x;
    }
    float s(float x) const { return sideS + sideX - x; }
    Rect side(float sign, float x0, float x1, float z0, float z1) const {
        return sign > 0 ? Rect{s(x1), s(x0), z0, z1} : Rect{-s(x0), -s(x1), z0, z1};
    }
    void plan(float u, Vec2 &p, Vec2 &n) const {
        u = std::remainder(u, 2 * length);
        float a = std::abs(u);
        size_t i = std::clamp<size_t>(std::upper_bound(dist.begin(), dist.end(), a) - dist.begin(), 1,
                                      dist.size() - 1);
        float t = saturate((a - dist[i - 1]) / std::max(1e-6f, dist[i] - dist[i - 1]));
        p = pos[i - 1] + (pos[i] - pos[i - 1]) * t;
        n = nrm[i - 1] + (nrm[i] - nrm[i - 1]) * t;
        if (u < 0)
            p.y = -p.y, n.y = -n.y;
    }
    float eave(float u) const {
        if (!deck)
            return cant;
        Vec2 p, n;
        plan(u, p, n);
        return deck(p.x - n.x * cove, p.y - n.y * cove) - cove;
    }
    Vec3 operator()(float u, float z, float d) const {
        Vec2 p, n;
        plan(u, p, n);
        float top = eave(u), a = clampf((z - top) / cove, 0, kHalfPi);
        float in = cove * (1 - std::cos(a)) + lean * std::max(0.f, z - low - 1);
        float h = std::min(z, top) + cove * std::sin(a);
        float buckle = ripple * gradient_noise({p.x * 2.1f, p.y * 2.1f, h * 2.7f});
        float out = d * std::cos(a) - in + buckle;
        float share =
            rakeFrom < front ? saturate((p.x - rakeFrom) / (front - rakeFrom)) : sq(std::max(0.f, n.x));
        float back = rake ? rake(h) * share : 0.f;
        return {p.x + n.x * out - back, p.y + n.y * out, h + d * std::sin(a)};
    }
    Vec3 roof(float u, float t, float d) const {
        Vec3 e = (*this)(u, eave(u) + cove * kHalfPi, 0);
        Vec3 p = lerp(e, {clampf(e.x, rear + half * .8f, front - half * .8f), 0, e.z}, t);
        p.z = deck ? deck(p.x, p.y) : p.z + camber(p.x, p.y) * saturate(t / .08f);
        p.z += d;
        return p;
    }
    // Flat chart in x and y for numerals, hatches and plant on the roof.
    Surface top() const {
        return [this](float x, float y, float d) { return Vec3{x, y, cant + cove + camber(x, y) + d}; };
    }
    float camber(float x, float y) const {
        float run = saturate(std::min(front - cove - x, x - rear - cove) / (.6f * half));
        return crown * (1 - sq(y / (half - cove))) * (1 - sq(1 - run));
    }
    Surface skin() const {
        return [this](float u, float z, float d) { return (*this)(u, z, d); };
    }
    void close(Assembly a, Mat mat, int rows = 12) const {
        int n = int(2 * length / .09f);
        a.patch(n, 7, mat, [&](float u, float v) {
            float s = (2 * u - 1) * length;
            return (*this)(s, eave(s) + cove * kHalfPi * v, 0);
        });
        a.patch(n, rows, mat, [&](float u, float t) { return roof((2 * u - 1) * length, t, 0); });
    }
};

struct WheelSpec {
    float radius, half, rim, axle;
    int lugs, vents;
    float bolt; // Lug circle radius
};

struct Rig {
    AssetGeometry &asset;
    Seed seed;
    const EnvState &env;
    const AssetParams &params;
    float wear = saturate(.7f * env.weathering + .3f * env.age * env.weathering),
          wet = saturate(env.moisture);
    float burn = saturate(env.burn_severity), snowfall = saturate(env.snow_load);
    PartId rubber = asset.register_part("Pneumatic tires", "vehicle.tire");
    PartId rolling = asset.register_part("Wheels and hubs", "vehicle.wheel");
    PartId ground = asset.register_part("Asphalt bay", "ground.asphalt");
    PartId debris = asset.register_part("Fallen leaves", "ground.litter");
    PartId cover = asset.register_part("Settled snow", "ground.snow");

    Assembly group(const char *name, PartId part) {
        auto &m = asset.meshes.emplace_back();
        m.name = name;
        return {m, part};
    }

    Mat finish(const char *name, Vec3 rgb, float nir, float rough, float metal = 0, float coat = 0) {
        auto m = asset.custom_materials.get(mat_id(metal > 0 ? B::GalvanizedSteel : B::DarkInterior));
        m.name = name;
        m.micro_detail = MicroDetailType::None;
        m.reflectance = Spectrum12::from_rgb_and_nir(lerp(rgb, {.018f, .015f, .013f}, .9f * burn),
                                                     lerpf(nir, .03f, .9f * burn));
        m.weathering_tint = lerp(rgb * .7f, {.12f, .1f, .078f}, .32f);
        m.roughness = lerpf(rough, .92f, burn);
        m.roughness_variation = .05f;
        m.moisture_darkening = .13f;
        m.metallic = metal * (1 - burn);
        m.coat_weight = coat * (1 - burn);
        m.coat_roughness = .09f;
        return asset.custom_materials.register_material(m);
    }
    // Sun chalks the binder and dulls the clear before it bleaches pigment.
    Mat enamel(const char *name, Vec3 rgb, float nir) {
        Vec3 c = lerp(rgb, Vec3(luminance(rgb) * .7f + .04f), .09f * wear);
        auto m = asset.custom_materials.get(finish(name, c, nir, .3f + .16f * wear, 0, .86f - .4f * wear));
        m.mat_class = MaterialClass::OpaqueDielectric;
        m.weathering_tint = lerp(c, {.165f, .134f, .098f}, .62f);
        m.coat_roughness = .045f + .11f * wear;
        m.thermal_emissivity = .9f;
        m.density_kg_m3 = 7800;
        return asset.custom_materials.set_material(m);
    }
    Mat glazing(const char *name, Vec3 tint) {
        auto m = asset.custom_materials.get(mat_id(B::ArchitecturalGlass));
        m.name = name;
        m.transmittance = Spectrum12::from_rgb_and_nir(tint * (1 - .8f * burn), luminance(tint) * .62f);
        return asset.custom_materials.register_material(m);
    }
    Mat lampGlass = glazing("lamp_cover", {.86f, .87f, .88f});
    Mat black = finish("shadow_black", {.004f, .004f, .004f}, .008f, .95f);
    Mat plastic = finish("moulded_abs", {.012f, .0125f, .0135f}, .035f, .52f);
    Mat seal = finish("epdm_seal", {.009f, .009f, .0095f}, .025f, .72f);
    Mat chrome = finish("bright_chromium", {.6f, .62f, .645f}, .66f, .11f, .97f);
    Mat steel = finish("brushed_stainless", {.44f, .445f, .45f}, .52f, .33f, .92f);
    Mat frameBlack = finish("chassis_black", {.014f, .014f, .015f}, .03f, .6f, 0, .1f);
    Mat ruby = finish("ruby_lens", {.33f, .006f, .008f}, .34f, .13f, 0, .9f);
    Mat amber = finish("amber_lens", {.62f, .15f, .006f}, .4f, .14f, 0, .9f);
    Mat opal = finish("clear_lens", {.6f, .62f, .64f}, .62f, .16f, 0, .9f);
    Mat tyre = finish("tyre_sidewall", Vec3(.017f - .006f * wet), .045f, .8f - .3f * wet);
    Mat tread = finish("tyre_tread", Vec3(.029f - .01f * wet), .055f, .86f - .3f * wet);
    Mat snowMat = finish("settled_snow", {.81f, .85f, .89f}, .74f, .9f);

    void headlamp(Assembly a, const Surface &f, Vec2 c, float r, Mat bezel) {
        auto polar = [&](float t, float k, float d) {
            return f(c.x + r * k * std::cos(t * kTwoPi), c.y + r * k * std::sin(t * kTwoPi), d);
        };
        bool flip = Assembly::reversed(f, c);
        a.patch(
            36, 8, chrome,
            [&](float t, float v) { return polar(t, 1 - .82f * v, .008f + .034f * sq(1 - .82f * v)); }, flip);
        a.patch(
            20, 4, opal, [&](float t, float v) { return polar(t, .34f * (1 - v), .013f + .016f * v); }, flip);
        a.patch(
            36, 6, lampGlass,
            [&](float t, float v) { return polar(t, 1 - v, .044f + .014f * (1 - sq(1 - v))); }, flip);
        a.patch(
            36, 6, bezel,
            [&](float t, float v) {
                float b = v * kPi;
                return polar(t, 1.1f - .1f * std::cos(b),
                             .046f * std::pow(std::sin(b * .5f), .5f) + .01f * std::sin(b));
            },
            !flip);
    }
    // Fluted rectangular lens in a black gasket.
    void lens(Assembly a, const Surface &f, Rect r, Mat mat, float height = .018f, Mat bezel = 0) {
        float w = std::min(r.r - r.l, r.t - r.b);
        a.pad(f, r.inset(-.008f), .16f * w + .004f, height * .45f, bezel ? bezel : seal, .003f);
        a.pad(f, r, .16f * w, height, mat, .15f * w);
        int n = std::clamp(int((r.r - r.l) / .03f), 0, 26);
        for (int i = 1; i < n; i++) {
            float u = lerpf(r.l + .1f * w, r.r - .1f * w, float(i) / n);
            a.trace(f, {u, r.b + .2f * w}, {u, r.t - .2f * w}, .0022f, mat, height, 1);
        }
    }
    void window(Assembly a, PartId glassPart, const Surface &f, Rect r, float radius, Mat pane,
                float seat = .024f, Mat gasket = 0) {
        Mat g = gasket ? gasket : seal;
        Rect in = r.inset(seat);
        float ri = std::max(.004f, radius - seat * .5f);
        a.ring(f, r, radius, r, radius, g, 0, .004f);
        a.ring(f, r, radius, in, ri, g, .004f, .002f, 2);
        a.ring(f, in, ri, in, ri, g, .002f, -.02f);
        a.as(glassPart).fill(f, in.inset(-.004f), ri, pane, -.009f, .25f);
    }

    uint32_t wheel(const WheelSpec &w, bool dual, Mat disc, Mat hub) {
        Prototype proto;
        proto.name = dual ? "Dual drive wheel" : "Steer wheel";
        Assembly a{proto.meshes.emplace_back(), rubber};
        float pitch = dual ? w.half * 2.24f : 0;
        auto loaded = [&](Vec3 p) {
            float bulge = 1 + .06f * bell((p.z + w.axle) / .07f);
            p.z = std::max(p.z, -w.axle);
            return Vec3{p.x, p.y * bulge, p.z};
        };
        for (int k = 0; k < (dual ? 2 : 1); k++) {
            auto t = a.local(at(Y * (-pitch * k)));
            float h = w.half, R = w.radius, m = (R + w.rim) * .5f, step = R - w.rim;
            for (float s : sides) {
                t.patch(
                    96, 11, tyre,
                    [&](float u, float v) {
                        const Vec2 pts[]{
                            {.70f, w.rim - .012f},    {.80f, w.rim + .004f},    {.86f, w.rim + .02f},
                            {.90f, w.rim + .036f},    {.965f, m - .22f * step}, {1.0f, m},
                            {.995f, m + .16f * step}, {.965f, m + .3f * step},  {.945f, m + .31f * step},
                            {.93f, R - .042f},        {.9f, R - .02f},          {.85f, R - .009f}};
                        Vec2 p = pts[std::lround(v * 11)];
                        float b = (u == 1 ? 0 : u) * kTwoPi;
                        return loaded({std::cos(b) * p.y, s * p.x * h, std::sin(b) * p.y});
                    },
                    s < 0);
                for (float r : {w.rim + .045f, m + .05f * step, m + .2f * step})
                    t.lathe(s > 0 ? std::vector<Vec2>{{.985f * h, r + .004f},
                                                      {1.006f * h, r},
                                                      {.985f * h, r - .004f}}
                                  : std::vector<Vec2>{{-.985f * h, r - .004f},
                                                      {-1.006f * h, r},
                                                      {-.985f * h, r + .004f}},
                            tyre, 96, loaded);
            }
            // Four circumferential grooves in a rib tread.
            constexpr int ribs = 5;
            float width = 1.7f * h / ribs, groove = .011f;
            for (int i = 0; i < ribs; i++) {
                float y0 = -.85f * h + i * width + (i ? groove * .5f : 0),
                      y1 = -.85f * h + (i + 1) * width - (i < ribs - 1 ? groove * .5f : 0);
                auto crown = [&](float y) { return R - .009f * sq(y / (.85f * h)); };
                t.lathe({{y0, crown(y0)}, {(y0 + y1) / 2, crown((y0 + y1) / 2)}, {y1, crown(y1)}}, tread, 96,
                        loaded);
                if (i < ribs - 1) {
                    t.lathe({{y1, crown(y1)}, {y1, crown(y1) - .013f}}, tyre, 96, loaded);
                    t.lathe({{y1, crown(y1) - .013f}, {y1 + groove, crown(y1) - .013f}}, black, 96, loaded);
                    t.lathe({{y1 + groove, crown(y1) - .013f}, {y1 + groove, crown(y1)}}, tyre, 96, loaded);
                }
            }
            // Shoulder lugs break the silhouette of the contact edge.
            for (int i = 0; i < 64; i++)
                for (float s : sides) {
                    float b = kTwoPi * i / 64;
                    t.patch(
                        2, 2, tread,
                        [&](float u, float v) {
                            float q = b + (u - .5f) * .052f, r = lerpf(R - .034f, R - .007f, v);
                            return loaded({std::cos(q) * r, s * h * lerpf(.952f, .875f, v), std::sin(q) * r});
                        },
                        s < 0);
                }
        }
        auto sidewall = [&](float u, float v, float d) {
            float r = (w.radius + w.rim) * .5f + v, b = kHalfPi - u / r;
            return Vec3{-std::cos(b) * r, w.half * 1.0f + d, std::sin(b) * r};
        };
        a.text(sidewall, {0, .035f * w.radius}, .032f, dual ? "TUBELESS" : "ALL STEEL RADIAL", tyre, .2f,
               .003f);
        a.text(sidewall, {3.05f * w.radius * .77f, .035f * w.radius}, .032f, "MUNICIPAL SERVICE", tyre, .2f,
               .003f);

        auto b = a.as(rolling);
        float h = w.half, rim = w.rim, face = dual ? -.42f * h : .66f * h,
              core = w.bolt + .055f * rim / .286f;
        b.lathe({{.80f * h, rim + .012f},
                 {.86f * h, rim + .012f},
                 {.875f * h, rim + .003f},
                 {.86f * h, rim - .009f},
                 {.74f * h, rim - .013f},
                 {.62f * h, rim - .028f},
                 {dual ? -.2f * h : .4f * h, rim - .034f}},
                disc, 72);
        // Hand holes lie on the cone joining the barrel to the bolting face.
        Vec2 outer{dual ? -.2f * h : .4f * h, rim - .034f}, inner{face, core};
        float slant = length(outer - inner), mean = (outer.y + inner.y) * .5f;
        Surface cone = [=](float u, float v, float d) {
            Vec2 p = inner + (outer - inner) * (v / slant), t = (outer - inner) / slant;
            float bow = .1f * slant * std::sin(kPi * saturate(v / slant));
            Vec2 q = p + Vec2{t.y, -t.x} * (d + bow);
            float g = u / mean;
            return Vec3{std::cos(g) * q.y, q.x, std::sin(g) * q.y};
        };
        std::vector<Opening> vents;
        float turn = kTwoPi * mean / w.vents, vent = std::min(.33f * slant, .3f * turn);
        for (int i = 0; i < w.vents; i++)
            vents.push_back({{(i + .5f) * turn - vent, (i + .5f) * turn + vent, .5f * slant - .62f * vent,
                              .5f * slant + .62f * vent},
                             .6f * vent});
        b.wall(cone, {0, kTwoPi * mean, 0, slant}, vents, disc, .03f);
        for (auto &v : vents)
            b.ring(cone, v.rect, v.radius, v.rect, v.radius, disc, 0, -.012f);
        b.lathe({{face, core + .002f}, {face + .002f, core * .5f}, {face + .002f, .02f}}, disc, 48);
        b.rod(Y * (-1.3f * h), Y * (std::min(face, outer.x) - .03f), rim - .045f, black, 40);
        float hubR = w.bolt * .68f, reach = dual ? face + .13f * rim / .286f + .02f : face + .05f;
        b.lathe({{face, hubR + .008f},
                 {face + .008f, hubR},
                 {reach - .012f, hubR * .94f},
                 {reach, hubR * .86f},
                 {reach + .004f, hubR * .4f},
                 {reach + .005f, .001f}},
                hub, 40);
        for (int i = 0; i < w.lugs; i++) {
            float g = kTwoPi * i / w.lugs;
            Vec3 p{std::cos(g) * w.bolt, face, std::sin(g) * w.bolt};
            float n = .11f * w.bolt + .001f;
            b.rod(p, p + Y * .007f, n * 1.35f, steel, 16);
            b.rod(p + Y * .007f, p + Y * .03f, n, dual ? steel : chrome, 6);
            b.rod(p + Y * .03f, p + Y * .042f, n * .55f, steel, 8);
            if (i >= 8)
                continue;
            float k = kTwoPi * (i + .5f) / 8;
            Vec3 q{std::cos(k) * hubR * .72f, reach, std::sin(k) * hubR * .72f};
            b.rod(q, q + Y * .011f, .0085f, steel, 6);
        }
        b.rod(Vec3{.62f * rim, face - .01f, .55f * rim}, Vec3{.72f * rim, face + .035f, .6f * rim}, .005f,
              steel, 6);
        return asset.add_prototype(std::move(proto));
    }
    void mount(uint32_t proto, const WheelSpec &w, float x, float track, float steer = 0) {
        InstanceGroup g;
        g.prototype_index = proto;
        Rng rng(seed.child("wheel", uint64_t((x + 20) * 100)));
        for (float s : sides) {
            // Sides are authored facing +Y. Only the disc may spin: the tire is
            // flattened in the prototype, so placements stay upright.
            float toe = steer + rng.range(-.006f, .006f);
            g.add(at({x, s * track, w.axle}) * Mat4::rotation_z(toe + (s < 0 ? kPi : 0)));
        }
        asset.instances.push_back(std::move(g));
    }
    // Lip, liner and mud flap round an aperture struck from the axle.
    void arch(Assembly a, const Surface &f, float u, float z, float r, float low, Mat lip,
              float depth = .42f) {
        auto path = [&](float t) {
            float straight = std::max(0.f, z - low), total = kPi * r + 2 * straight, k = t * total;
            if (k < straight)
                return Vec2{u - r, low + k};
            if (k > total - straight)
                return Vec2{u + r, low + total - k};
            float b = kPi - (k - straight) / r;
            return Vec2{u + r * std::cos(b), z + r * std::sin(b)};
        };
        bool flip = Assembly::reversed(f, {u, z + r});
        a.patch(
            64, 5, lip,
            [&](float t, float v) {
                Vec2 p = path(t), o = p - Vec2{u, std::min(z, p.y)};
                o = o / std::max(.01f, length(o));
                p = p + o * (.045f * (1 - v));
                return f(p.x, p.y, .003f + .016f * std::sin(kPi * (.12f + .8f * v)));
            },
            !flip);
        a.patch(
            64, 4, black,
            [&](float t, float v) {
                Vec2 p = path(t);
                Vec3 q = f(p.x, p.y, .01f);
                q.y -= std::copysign(depth * v, q.y);
                return q;
            },
            !flip);
    }
    void plate(Assembly a, const Surface &f, Vec2 c, std::string_view digits, Mat face, Mat ink) {
        a.pad(f, {c.x - .165f, c.x + .165f, c.y - .088f, c.y + .088f}, .012f, .012f, plastic, .004f);
        a.pad(f, {c.x - .152f, c.x + .152f, c.y - .076f, c.y + .076f}, .01f, .016f, face, .002f);
        a.text(f, {c.x, c.y - .006f}, .07f, digits, ink, .16f, .0168f, .72f);
        for (float s : sides)
            a.trace(f, {c.x + s * .09f, c.y + .058f}, {c.x + s * .09f + .001f, c.y + .058f}, .005f, steel,
                    .017f);
    }

    void bay(float x0, float x1, float wide, const std::vector<Vec2> &tracks, Vec2 drip, bool lines = true) {
        auto &hint = asset.terrain_hint;
        hint.ground_material = hint.accent_material = mat_id(B::AsphaltWeathered);
        hint.scatter_grass = false;
        hint.slope_deg = hint.relief_amplitude = hint.accent_radius = 0;
        hint.patch_radius = 28;
        hint.preferred_target_z = 1.35f;
        hint.preferred_camera_dist = 9;
        CutoutVolume pad;
        pad.half_extents = {std::max(x1, -x0) + 3, wide + 4, .1f};
        pad.target_z = -.003f;
        asset.cutouts.push_back(pad);
        auto a = group("Tire-polished asphalt", ground);
        a.patch(int((x1 - x0) / .08f), int(2 * wide / .08f), hint.ground_material,
                [&](float u, float v) { return Vec3{lerpf(x0, x1, u), (2 * v - 1) * wide, 0}; });
        if (lines) {
            auto worn = asset.custom_materials.get(hint.ground_material);
            worn.name = "worn_traffic_paint";
            worn.reflectance = Spectrum12::from_rgb_and_nir({.42f, .41f, .37f}, .41f);
            Mat line = asset.custom_materials.register_material(worn);
            for (float s : sides)
                a.patch(int((x1 - x0) * 40), 6, line, [&](float u, float v) {
                    Vec3 p{lerpf(x0 + .12f, x1 - .12f, u), s * (wide - .2f) + .1f * (v - .5f), 0};
                    p.z = .0014f + .0028f * gradient_noise(p * 41) + .0014f * gradient_noise(p * 7) -
                          .001f * wear;
                    return p;
                });
        }
        tyreTracks = tracks;
        oilSpot = drip;
        litter(x0, x1, wide);
        if (snowfall > 0) {
            auto w = group("Drifted snow on the bay", cover);
            w.patch(int((x1 - x0) / .06f), int(2 * wide / .06f), snowMat, [&](float u, float v) {
                Vec3 p{lerpf(x0, x1, u), (2 * v - 1) * wide, 0};
                float body = saturate((std::abs(p.y) - 1.0f) / .5f),
                      edge = saturate(20 * std::min({u, v, 1 - u, 1 - v}));
                float h = snowfall - .42f + .5f * fbm(p * 1.3f, 3) + .1f * gradient_noise(p * 9);
                p.z = clampf(.09f * h, -.02f, .1f) * body * edge - .004f * (1 - body * edge);
                return p;
            });
        }
    }
    std::vector<Vec2> tyreTracks{};
    Vec2 oilSpot{};

    void litter(float x0, float x1, float wide) {
        float autumn = smoothstep(.55f, .72f, env.season) * (1 - smoothstep(.88f, 1.f, env.season));
        int count = int(150 * autumn + 60 * env.wind_damage);
        if (!count)
            return;
        auto m = asset.custom_materials.get(mat_id(B::DryGrass));
        m.name = "maple_leaf_litter";
        m.mat_class = MaterialClass::ThinFoliage;
        m.reflectance = Spectrum12::from_rgb_and_nir({.17f, .075f, .022f}, .43f);
        m.transmittance = Spectrum12::from_rgb_and_nir({.08f, .025f, .006f}, .3f);
        Mat leaf = asset.custom_materials.register_material(m);
        Prototype proto;
        proto.name = "Fallen leaf";
        Assembly a{proto.meshes.emplace_back(), debris};
        a.patch(8, 4, leaf, [](float u, float v) {
            float w = .034f * std::sin(kPi * std::pow(u, .8f)) * (1 + .22f * std::cos(u * 30)),
                  y = (2 * v - 1) * w;
            return Vec3{(u - .5f) * .09f, y, .004f + .22f * std::abs(y) + .006f * std::sin(u * 5)};
        });
        InstanceGroup g;
        g.prototype_index = asset.add_prototype(std::move(proto));
        for (int i = 0; i < count; i++) {
            Rng rng(seed.child("leaf", i));
            float x = rng.range(x0 + .1f, x1 - .1f), y = rng.range(-wide + .1f, wide - .1f);
            float yaw = rng.range(0, kTwoPi), size = rng.range(.6f, 1.25f), tone = rng.range(.6f, 1.5f);
            InstanceState st;
            st.tint_scale = {tone, tone * rng.range(.7f, 1.5f), tone};
            g.add(at({x, y, .002f}) * Mat4::rotation_z(yaw) * Mat4::scale(size), st);
        }
        asset.instances.push_back(std::move(g));
    }

    void snowOn(const Shell &shell, float depth) {
        if (snowfall <= 0)
            return;
        auto a = group("Roof snow", cover);
        a.patch(int(2 * shell.length / .1f), 16, snowMat, [&](float u, float t) {
            Vec3 p = shell.roof((2 * u - 1) * shell.length, t, 0);
            float h = depth * snowfall * (1 + .3f * gradient_noise(p * 2.2f) + .12f * gradient_noise(p * 9));
            return p + Z * lerpf(-.004f, h, std::sqrt(smoothstep(0, .2f, t)));
        });
    }

    // Rays supply occlusion and rain exposure. Tires throw the road film.
    void weather(const std::vector<float> &axles, float axle, double mass) {
        AttrBakeOptions bake;
        bake.ao_samples = 28;
        geom_ops::populate_surface_attrs(asset, bake);
        Vec3 offset = Rng(seed.child("dust")).unit_sphere() * 17;
        for (auto &m : asset.meshes) {
            bool road = m.name.starts_with("Tire-polished");
            for (size_t i = 0; i < m.positions.size(); i++) {
                Vec3 p = m.positions[i];
                auto &t = m.attrs[i];
                if (road) {
                    float oil = bell((p.x - oilSpot.x) * 1.9f) * bell((p.y - oilSpot.y) * 3.1f), lane = 0;
                    for (Vec2 k : tyreTracks)
                        lane = std::max(lane, bell((std::abs(p.y) - k.x) / k.y));
                    t.moisture = saturate(
                        .3f * oil + .1f * lane +
                        wet * (.12f + .5f * smoothstep(-.1f, .3f, gradient_noise(p * .7f + offset))));
                    t.color_jitter = .5f * gradient_noise(p * 1.7f + offset) + .4f * gradient_noise(p * 12) -
                                     .3f * lane - .7f * oil;
                    continue;
                }
                float near = 9;
                for (float x : axles)
                    near = std::min(near, std::hypot(p.x - x, p.z - axle));
                float cast = bell((near - axle - .1f) / .3f),
                      film = std::exp(-2.3f * std::max(0.f, p.z - .35f));
                float back = p.x < axles.back() ? .5f * std::exp(-1.2f * std::max(0.f, p.z - .5f)) : 0;
                float n = .9f + .75f * gradient_noise(p * 5 + offset) + .45f * gradient_noise(p * 21);
                float splash = saturate((.75f * film + .6f * cast + back) * n);
                t.wear = wear * (.05f + .7f * splash);
                t.color_jitter = wear * (.3f * splash + .12f * gradient_noise(p * 1.4f + offset));
                t.drip_factor *= wear * .8f;
                t.moisture = .25f * wet * splash;
            }
        }
        for (auto &proto : asset.prototypes) {
            bool rolls = proto.name.ends_with("wheel");
            for (auto &m : proto.meshes)
                for (size_t i = 0; i < m.positions.size(); i++) {
                    Vec3 p = m.positions[i];
                    auto &t = m.attrs[i];
                    if (!rolls) {
                        t.height_above_ground = 1;
                        t.sky_exposure = .15f;
                        t.drip_factor = 0;
                        continue;
                    }
                    t.height_above_ground = p.z + axle;
                    t.sky_exposure = .1f;
                    t.drip_factor = 0;
                    t.wear =
                        wear * saturate(.3f + .5f * gradient_noise(p * 9) + .3f * gradient_noise(p * 31));
                    t.color_jitter = wear * (.4f * gradient_noise(p * 14) + .4f * gradient_noise(p * 47));
                }
        }
        asset.bounds = geom_ops::compute_asset_bounds(asset);
        asset.estimated_mass_kg = mass;
    }
};

// Custom-chassis pumper, cab toward +X, pump operator's panel on the left.
struct Pumper : Rig {
    static constexpr float kFrontAxle = 2.62f, kRearAxle = -2.1f, kBodyTop = 2.36f;
    static constexpr WheelSpec tireSpec{.53f, .152f, .286f, .515f, 10, 10, .143f};
    PartId body = asset.register_part("Cab and apparatus body", "vehicle.body");
    PartId trim = asset.register_part("Brightwork", "vehicle.trim");
    PartId glass = asset.register_part("Laminated glazing", "vehicle.glass");
    PartId locker = asset.register_part("Roll-up equipment lockers", "vehicle.compartment");
    PartId pump = asset.register_part("Midship pump panel", "vehicle.pump");
    PartId hoses = asset.register_part("Hose bed", "vehicle.hose");
    PartId ladder = asset.register_part("Extension ladder", "vehicle.ladder");
    PartId lamp = asset.register_part("Emergency lighting", "vehicle.lamp");
    PartId cabin = asset.register_part("Crew cab interior", "vehicle.interior");
    PartId chassis = asset.register_part("Chassis", "vehicle.chassis");

    Mat red = enamel("fire_engine_red",
                     {params.get_float("paint_r", .25f), params.get_float("paint_g", .0025f),
                      params.get_float("paint_b", .0035f)},
                     .42f);
    Mat stripe = finish("reflective_white_tape", {.62f, .63f, .62f}, .66f, .36f, 0, .3f);
    Mat gold = finish("gold_leaf", {.58f, .33f, .065f}, .6f, .3f, .75f, .3f);
    Mat slat = finish("satin_aluminium_slat", {.43f, .435f, .44f}, .5f, .42f, .82f);
    Mat polished = finish("polished_aluminium", {.56f, .565f, .57f}, .6f, .2f, .93f);
    Mat brass = finish("polished_brass", {.56f, .34f, .1f}, .62f, .22f, .94f);
    Mat checker = finish("diamond_plate", {.4f, .405f, .41f}, .48f, .36f, .85f);
    Mat lime = finish("fluorescent_lime_tape", {.42f, .5f, .03f}, .55f, .4f, 0, .25f);
    Mat redTape = finish("reflective_red_tape", {.33f, .008f, .012f}, .4f, .38f, 0, .3f);
    Mat hoseYellow = finish("double_jacket_hose_yellow", {.42f, .27f, .025f}, .42f, .9f);
    Mat hoseCream = finish("double_jacket_hose_natural", {.42f, .39f, .3f}, .48f, .92f);
    Mat hoseBlue = finish("attack_line_blue", {.03f, .09f, .24f}, .25f, .9f);
    Mat dial = finish("gauge_face", {.62f, .62f, .59f}, .6f, .5f);
    Mat vinyl = finish("crew_seat_vinyl", {.022f, .022f, .024f}, .08f, .62f);
    Mat screenGlass = glazing("laminated_windscreen", {.74f, .79f, .78f});
    Mat tint = glazing("crew_cab_tint", {.42f, .45f, .45f});
    Mat ruby2 = finish("led_red_dome", {.42f, .006f, .008f}, .4f, .1f, 0, 1);

    Shell cab{4.42f, 1.18f, 1.235f, .1f, .01f, .24f, .07f, .5f, 2.6f, .17f, .05f};
    Surface skin{};
    std::string unit = params.get_string("unit", "ENGINE 7"), roofId = params.get_string("roof_id", "E7");

    // Side faces of the slab-sided modules, read left to right by a bystander.
    Surface flank(float side, float y = 1.245f) const {
        return [=](float u, float z, float d) {
            float dent = .0012f * gradient_noise({u * 2.1f, side * 7, z * 2.4f});
            return Vec3{-side * u, side * (y + d + dent), z};
        };
    }
    static Rect at2(float side, float x0, float x1, float z0, float z1) {
        return side > 0 ? Rect{-x1, -x0, z0, z1} : Rect{x0, x1, z0, z1};
    }

    void build() {
        cab.rake = [](float z) { return .16f * sq(std::max(0.f, z - 1.3f) / 1.4f); };
        cab.init();
        skin = cab.skin();
        crewCab();
        nose();
        pumpHouse();
        apparatus();
        topside();
        tail();
        interior();
        running();
        weather({kFrontAxle, kRearAxle}, tireSpec.axle, 17200);
    }

    static float archLift(float dx, float low) {
        return std::abs(dx) < .63f ? std::max(low, tireSpec.axle + std::sqrt(.3969f - dx * dx)) : low;
    }

    void crewCab() {
        auto a = group("Cab-forward crew cab", body);
        std::vector<Opening> holes;
        std::vector<Rect> front, tinted;
        for (float s : sides) {
            front.push_back({s < 0 ? -1.2f : .03f, s < 0 ? -.03f : 1.2f, 1.42f, 2.42f});
            front.push_back(cab.side(s, 3.38f, 4.08f, 1.5f, 2.38f));
            tinted.push_back(cab.side(s, 2.12f, 3.16f, 1.58f, 2.36f));
            tinted.push_back(cab.side(s, 1.36f, 1.9f, 1.5f, 2.38f));
        }
        for (Rect r : front)
            holes.push_back({r, .08f});
        for (Rect r : tinted)
            holes.push_back({r, .07f});
        std::vector<float> cuts;
        for (float s : sides)
            for (float k : {-.631f, -.629f, -.59f, -.47f, .47f, .59f, .629f, .631f})
                cuts.push_back(s * cab.s(kFrontAxle + k));
        auto lift = [this](float u) {
            return archLift(cab.sideS + cab.sideX - std::abs(u) - kFrontAxle, cab.low);
        };
        a.wall(skin, {-cab.length, cab.length, cab.low, cab.cant}, holes, red, .075f, lift, 1.16f, cuts);
        cab.close(a, red, 12);
        for (Rect r : front)
            window(a.as(trim), glass, skin, r, .08f, screenGlass, .024f);
        for (Rect r : tinted)
            window(a.as(trim), glass, skin, r, .07f, tint, .022f);
        auto t = a.as(trim);
        for (float s : sides) {
            arch(t, skin, s * cab.s(kFrontAxle), tireSpec.axle, .63f, cab.low, polished, .46f);
            for (Rect r : {cab.side(s, 3.31f, 4.15f, .6f, 2.46f), cab.side(s, 1.29f, 1.97f, .6f, 2.46f)}) {
                t.outline(skin, r, .05f, .0055f, black, .001f);
                float hinge = s > 0 ? r.l : r.r;
                for (float z : {.85f, 1.45f, 2.2f})
                    t.rod(skin(hinge, z - .06f, .008f), skin(hinge, z + .06f, .008f), .011f, polished, 12);
                float grip = s > 0 ? r.r - .13f : r.l + .13f;
                t.pad(skin, {grip - .07f, grip + .07f, 1.28f, 1.35f}, .02f, .01f, chrome, .006f);
                t.box(skin(grip, 1.315f, .024f), {.12f, .02f, .025f}, chrome, .007f);
                // Vertical grab rail behind each door shut.
                float g = s > 0 ? r.r + .045f : r.l - .045f;
                if (r.mid().x * s < cab.s(3))
                    g = s > 0 ? r.l - .05f : r.r + .05f;
                t.pipe({skin(g, 1.4f, 0), skin(g, 1.4f, .055f), skin(g, 2.2f, .055f), skin(g, 2.2f, 0)},
                       .0145f, steel);
                t.patch(8, 5, checker, [&](float u, float v) {
                    return skin(lerpf(r.l + .02f, r.r - .02f, u), .46f + .12f * v,
                                .06f * std::sin(kPi * v) + .004f);
                });
            }
            livery(a, [&](float x) { return s * cab.s(x); }, skin, s, 1.22f, 4.0f);
            a.text(skin, {s * cab.s(3.73f), .87f}, .13f, unit.substr(0, 6), gold, .19f, .003f, .8f);
            a.text(skin, {s * cab.s(1.63f), .87f}, .13f, unit.size() > 7 ? unit.substr(7) : "7", gold, .19f,
                   .003f);
            a.text(skin, {s * cab.s(2.62f), 2.5f}, .105f, "FIRE DEPARTMENT", gold, .18f, .003f, .8f);
            lens(a.as(lamp), skin, cab.side(s, 2.0f, 2.06f, .92f, 1.02f), amber, .016f);
            lens(a.as(lamp), skin, cab.side(s, 2.25f, 3.05f, 1.42f, 1.5f), ruby, .022f, chrome);
        }
        auto top = cab.top();
        a.text(top, {2.42f, 0}, .85f, roofId, stripe, .17f, .004f);
        // Low-profile light bar, alternating heads under a clear cover.
        auto l = group("Roof light bar", lamp);
        l.box(top(3.45f, 0, .045f), {.3f, 1.72f, .05f}, plastic, .02f);
        for (int i = 0; i < 12; i++) {
            float y = -.79f + i * .1436f;
            Mat m = i == 5 || i == 6 ? opal : (i % 3 == 2 ? opal : ruby2);
            l.box(top(3.45f, y, .115f), {.26f, .132f, .095f}, m, .022f);
            for (float d : sides)
                for (int k = 0; k < 3; k++)
                    l.dome(top(3.45f + d * .128f, y - .04f + .04f * k, .115f), {.012f, .015f, .026f}, m, .8f,
                           12);
        }
        for (float s : sides) {
            l.dome(top(3.45f, s * .885f, .1f), {.15f, .05f, .062f}, ruby2, .5f);
            l.box(top(3.45f, s * .6f, .01f), {.16f, .06f, .06f}, polished, .01f);
            // Trumpet air horns beside the bar.
            a.as(trim).rod(top(3.05f, s * .95f, .07f), top(3.42f, s * .95f, .07f), .016f, chrome, 14);
            a.as(trim).dome(top(2.99f, s * .95f, .07f), {.055f, .05f, .05f}, chrome, .8f);
        }
        l.box(top(3.45f, 0, .172f), {.24f, 1.7f, .012f}, polished, .005f);
        a.box(top(1.42f, .52f, .07f), {.32f, .62f, .14f}, stripe, .04f);
        a.pipe({top(1.35f, -.7f, 0), top(1.3f, -.7f, .4f)}, .005f, plastic);
        a.pipe({top(1.35f, -.95f, 0), top(1.3f, -.95f, .3f)}, .005f, plastic);
        snowOn(cab, .06f);
    }

    template <class Map> void livery(Assembly a, Map u, const Surface &f, float s, float x0, float x1) {
        auto run = [&](float z0, float z1, Mat m, float d) {
            float l = u(x0), r = u(x1);
            a.band(
                f, std::min(l, r), std::max(l, r), [=](float) { return z0; }, [=](float) { return z1; }, m, d,
                .08f, 1);
        };
        run(1.175f, 1.265f, stripe, .0024f);
        for (float z : {1.158f, 1.268f})
            run(z, z + .014f, gold, .0026f);
    }

    void nose() {
        auto a = group("Chrome bumper, grille and lamp bezels", trim);
        Rect g{-.5f, .5f, .74f, 1.24f};
        a.pad(skin, g.inset(-.04f), .05f, .03f, chrome, .014f);
        a.pad(skin, g, .03f, .032f, black, .004f);
        for (int i = 0; i < 9; i++) {
            float z = .775f + i * .05f;
            a.patch(30, 5, chrome, [&](float u, float v) {
                return skin(lerpf(g.l + .01f, g.r - .01f, u), z + .03f * v,
                            .034f + .018f * std::sin(kPi * v));
            });
        }
        a.as(body).text(skin, {0, 1.33f}, .1f, "PUMPER", gold, .18f, .004f, .9f);
        for (float s : sides) {
            Rect pod{s < 0 ? -1.23f : .6f, s < 0 ? -.6f : 1.23f, .78f, 1.17f};
            a.pad(skin, pod, .04f, .02f, chrome, .012f);
            Surface up = [this](float u, float v, float d) { return skin(u, v, d + .02f); };
            for (float x : {.71f, .905f})
                headlamp(a.as(lamp), up, {s * x, .88f}, .078f, chrome);
            lens(a.as(lamp), up,
                 {std::min(s * .63f, s * .985f), std::max(s * .63f, s * .985f), 1.005f, 1.12f}, ruby, .016f);
            lens(a.as(lamp), up, {std::min(s * 1.04f, s * 1.19f), std::max(s * 1.04f, s * 1.19f), .82f, .96f},
                 amber, .016f);
            lens(a.as(lamp), up,
                 {std::min(s * 1.04f, s * 1.19f), std::max(s * 1.04f, s * 1.19f), 1.005f, 1.12f}, opal,
                 .016f);
            Vec3 pivot = skin(s * .75f, 1.395f, .03f);
            a.dome(pivot, {.025f, .025f, .025f}, plastic);
            a.pipe({pivot, skin(s * .62f, 1.55f, .05f), skin(s * .36f, 1.96f, .035f)}, .009f, plastic);
            a.pipe({skin(s * .5f, 1.5f, .012f), skin(s * .36f, 1.95f, .018f), skin(s * .22f, 2.34f, .012f)},
                   .009f, seal);
            // Ramshorn mirrors.
            Vec3 root = skin(s * 1.32f, 2.36f, 0), head{4.47f, s * 1.5f, 1.86f};
            a.pipe({root, {4.5f, s * 1.36f, 2.42f}, {4.5f, s * 1.5f, 2.3f}, head}, .017f, chrome, .09f);
            a.pipe({skin(s * 1.32f, 1.46f, 0), {4.46f, s * 1.5f, 1.48f}, head}, .012f, chrome, .06f);
            a.dome(head, {.05f, .105f, .23f}, chrome, .35f);
            a.dome(head - X * .035f, {.02f, .093f, .215f}, polished, .35f);
        }
        for (float y : {-.36f, -.18f, 0.f, .18f, .36f})
            a.as(lamp).dome(skin(y, 2.62f, .012f), {.025f, .045f, .022f}, amber, .7f, 16);

        // Extended bumper carries the gravel shield, siren and trash line.
        constexpr float reach = 4.85f;
        auto wrap = [&](float u, float v) {
            float y = lerpf(-1.22f, 1.22f, u), k = std::abs(y) / 1.22f,
                  x = reach - .03f * k * k - .13f * std::pow(k, 9.f);
            float p = v * 2 - 1, d = .035f * (1 - std::pow(std::abs(p), 5.f)) - .016f * bell(p / .18f);
            return Vec3{x + d, y, .6f + .15f * p};
        };
        a.patch(96, 26, chrome, wrap);
        for (float s : sides)
            a.patch(
                20, 16, chrome,
                [&](float u, float v) {
                    Vec3 e = wrap(s < 0 ? 0 : 1, v);
                    return Vec3{lerpf(e.x, 4.25f, u), e.y + s * .012f * std::sin(kPi * v), e.z};
                },
                s < 0);
        a.patch(70, 24, checker, [&](float u, float v) {
            Vec3 e = wrap(u, 1);
            float x = lerpf(e.x, 4.2f, v);
            float tread = std::abs(std::sin((x + e.y) * 42) * std::sin((x - e.y) * 42));
            return Vec3{x, e.y, .752f + .003f * smoothstep(.55f, .8f, tread)};
        });
        a.box({4.6f, 0, .63f}, {.4f, 2.3f, .12f}, black, .02f);
        // Mechanical siren, trash line and swivel intake share the shelf.
        auto b = a.local(at({-.17f, 0, -.09f}));
        b.rod({4.72f, .82f, .98f}, {5.0f, .82f, .98f}, .115f, chrome, 32);
        b.dome({4.72f, .82f, .98f}, {.12f, .113f, .113f}, chrome, .9f);
        for (int i = 0; i < 9; i++) {
            float g0 = i * kTwoPi / 9;
            b.box({5.004f, .82f + .066f * std::cos(g0), .98f + .066f * std::sin(g0)}, {.01f, .024f, .024f},
                  black, .004f);
        }
        b.hoop({5.002f, .82f, .98f}, Y * .108f, Z * .108f, .012f, chrome);
        b.box({4.8f, .82f, .86f}, {.2f, .1f, .06f}, chrome, .01f);
        b.box({4.72f, -.1f, .9f}, {.38f, .82f, .12f}, polished, .02f);
        for (int i = 0; i < 6; i++)
            b.as(hoses).box({4.72f, -.4f + i * .12f, .968f}, {.33f, .1f, .05f},
                            i % 2 ? hoseYellow : hoseCream, .02f);
        b.pipe({{4.72f, -.62f, .84f}, {4.72f, -.72f, .92f}, {4.95f, -.78f, .92f}}, .03f, chrome, .06f, 14);
        b.rod({4.93f, -.775f, .92f}, {5.03f, -.8f, .92f}, .042f, brass, 24);
        plate(a, plane({4.882f, 0, .61f}, Y, Z), {0, 0}, "FD 107", opal, redTape);
        for (float s : sides)
            lens(a.as(lamp), plane({4.86f, 0, .61f}, Y, Z), {s * .62f - .11f, s * .62f + .11f, -.05f, .05f},
                 ruby, .03f, chrome);
    }

    void gauge(Assembly a, const Surface &f, Vec2 c, float r, float turn) {
        bool flip = Assembly::reversed(f, c);
        auto polar = [&](float t, float k, float d) {
            return f(c.x + r * k * std::cos(t * kTwoPi), c.y + r * k * std::sin(t * kTwoPi), d);
        };
        a.patch(32, 1, dial, [&](float t, float v) { return polar(t, 1 - v, .012f); }, flip);
        a.patch(
            32, 5, chrome,
            [&](float t, float v) {
                return polar(t, 1.16f - .2f * v, .022f * std::sin(kPi * (.05f + .8f * v)));
            },
            flip);
        for (int i = 0; i < 11; i++) {
            float g = -.7f + i * 4.55f / 10, k = std::cos(g), s = std::sin(g);
            a.trace(f, {c.x + r * .72f * k, c.y + r * .72f * s}, {c.x + r * .88f * k, c.y + r * .88f * s},
                    .0022f, black, .0125f);
        }
        a.trace(f, {c.x - .2f * r * std::cos(turn), c.y - .2f * r * std::sin(turn)},
                {c.x + .74f * r * std::cos(turn), c.y + .74f * r * std::sin(turn)}, .003f, redTape, .0145f);
    }

    void coupling(Assembly a, Vec3 p, Vec3 axis, float r, Mat body0, Mat cap) {
        Vec3 n = normalize(axis);
        a.rod(p, p + n * .05f, r * 1.35f, polished, 32);
        a.rod(p + n * .05f, p + n * .1f, r * 1.02f, body0, 32);
        a.rod(p + n * .1f, p + n * .16f, r * 1.16f, cap, 32);
        a.rod(p + n * .16f, p + n * .172f, r * .95f, cap, 32);
        Basis b = Basis::from_normal(n);
        // Rocker lugs grip the spanner.
        for (int i = 0; i < 4; i++) {
            Vec3 d = b.tangent * std::cos(i * kHalfPi + .5f) + b.bitangent * std::sin(i * kHalfPi + .5f);
            a.rod(p + n * .13f + d * r * 1.1f, p + n * .13f + d * r * 1.36f, .16f * r + .004f, cap, 8);
        }
    }

    void pumpHouse() {
        auto a = group("Midship pump module", pump);
        a.box({.76f, 0, 1.35f}, {.7f, 2.3f, 1.55f}, black, .02f);
        a.as(body).box({.76f, 0, 2.2f}, {.84f, 2.44f, .1f}, checker, .015f);
        a.as(body).box({1.15f, 0, 1.38f}, {.05f, 2.42f, 1.7f}, red, .01f);
        for (float s : sides) {
            Surface f = flank(s, 1.205f);
            Rect all = at2(s, .37f, 1.13f, .6f, 2.14f);
            a.pad(f, all, .02f, .022f, steel, .008f);
            Surface p = [f](float u, float z, float d) { return f(u, z, d + .022f); };
            for (float z : {1.13f, 1.66f})
                a.trace(p, {all.l + .02f, z}, {all.r - .02f, z}, .003f, black, 0);
            for (float u : {all.l + .03f, all.r - .03f})
                for (float z : {.64f, 1.09f, 1.17f, 1.62f, 1.7f, 2.1f})
                    a.dome(p(u, z, 0), {.009f, .006f, .009f}, steel, 1, 10);
            float c = all.mid().x;
            Rng rng(seed.child("gauges", s > 0));
            // Master intake and discharge gauges over individual line gauges.
            for (float d : sides) {
                float needle = rng.range(1.2f, 2.9f);
                gauge(a, p, {c + d * .13f, 1.93f}, .1f, needle);
            }
            for (int i = 0; i < 5; i++) {
                float needle = rng.range(.6f, 3.2f);
                gauge(a, p, {c - .27f + i * .135f, 1.735f}, .043f, needle);
            }
            const Mat tags[]{redTape, hoseYellow, hoseBlue, lime, opal};
            for (int i = 0; i < 5; i++) {
                float u = c - .27f + i * .135f, pull = rng.range(.03f, .1f);
                a.rod(p(u, 1.55f, 0), p(u, 1.55f, pull), .009f, chrome, 10);
                a.dome(p(u, 1.55f, pull + .012f), {.038f, .016f, .02f}, chrome, .7f, 18);
                a.pad(p, {u - .04f, u + .04f, 1.455f, 1.495f}, .006f, .004f, tags[i], .001f);
                a.pad(p, {u - .04f, u + .04f, 1.4f, 1.44f}, .006f, .003f, black, .001f);
            }
            Vec3 n{0, s, 0};
            coupling(a, p(c - s * .12f, .87f, -.01f), n, .088f, chrome, chrome);
            for (float u : {-.27f, .24f})
                coupling(a, p(c + u, 1.24f, -.01f), n + Z * -.35f, .042f, brass, u > 0 ? chrome : brass);
            for (float z : {.76f, .98f})
                coupling(a, p(c + s * .22f, z, -.01f), n, .042f, brass, brass);
            for (int i = 0; i < 4; i++)
                a.rod(p(c - .28f + i * .06f, .68f, 0), p(c - .28f + i * .06f, .68f, .025f), .013f,
                      i % 2 ? redTape : chrome, 6);
            lens(a.as(lamp), p, {c - .3f, c + .3f, 2.075f, 2.115f}, opal, .03f, chrome);
            // Running board below the operator.
            auto b = a.as(trim);
            b.patch(
                40, 14, checker,
                [&](float u, float v) {
                    float x = lerpf(.36f, 1.15f, u), y = lerpf(1.18f, 1.32f, v);
                    float tread = std::abs(std::sin((x + y) * 42) * std::sin((x - y) * 42));
                    return Vec3{x, s * y, .562f + .003f * smoothstep(.55f, .8f, tread)};
                },
                s < 0);
            b.box({.755f, s * 1.25f, .53f}, {.8f, .15f, .06f}, checker, .008f);
        }
        // Preconnected crosslays, folded flat over the pump.
        auto h = a.as(hoses);
        for (int k = 0; k < 3; k++)
            for (int j = 0; j < 4; j++) {
                Rng rng(seed.child("crosslay", k * 8 + j));
                float x = .5f + .2f * k, tilt = rng.range(-.02f, .02f), out = rng.range(1.06f, 1.16f);
                Mat m = k == 0 ? hoseYellow : k == 1 ? hoseCream : hoseBlue;
                h.local(at({x, 0, 2.275f + .036f * j}) * Mat4::rotation_x(tilt * .3f))
                    .box({}, {.15f, 2 * out, .032f}, m, .014f);
            }
        for (float x : {.4f, .6f, .8f, 1.0f})
            a.box({x, 0, 2.36f}, {.012f, 2.2f, .26f}, polished, .003f);
        // Deck monitor.
        Vec3 m{.72f, 0, 2.48f};
        a.rod(m - Z * .2f, m + Z * .05f, .06f, chrome, 24);
        a.hoop(m + Vec3{0, .12f, .14f}, X * .12f, Z * .12f, .045f, chrome, 36, 14);
        a.pipe({m + Vec3{0, 0, .05f}, m + Vec3{0, 0, .28f}, m + Vec3{-.25f, 0, .34f}}, .048f, chrome, .1f,
               16);
        a.rod(m + Vec3{-.2f, 0, .33f}, m + Vec3{-.72f, 0, .43f}, .036f, polished, 20);
        a.rod(m + Vec3{-.7f, 0, .426f}, m + Vec3{-.86f, 0, .457f}, .056f, redTape, 20);
        a.rod(m + Vec3{-.86f, 0, .457f}, m + Vec3{-.9f, 0, .464f}, .062f, black, 20);
    }

    void apparatus() {
        auto a = group("Apparatus body", body);
        for (float s : sides) {
            Surface f = flank(s);
            struct Door {
                float x0, x1, z0, z1;
            };
            const Door doors[]{
                {-1.36f, .24f, .68f, 2.12f}, {-2.84f, -1.5f, 1.4f, 2.12f}, {-4.42f, -2.98f, .68f, 2.12f}};
            std::vector<Opening> holes;
            for (Door d : doors)
                holes.push_back({at2(s, d.x0, d.x1, d.z0, d.z1), .015f});
            std::vector<float> cuts;
            for (float k : {-.631f, -.629f, -.59f, -.47f, .47f, .59f, .629f, .631f})
                cuts.push_back(-s * (kRearAxle + k));
            Rect side = at2(s, -4.55f, .33f, .52f, kBodyTop);
            a.wall(
                f, side, holes, red, .09f, [&](float u) { return archLift(-s * u - kRearAxle, .52f); }, 1.16f,
                cuts);
            arch(a.as(trim), f, -s * kRearAxle, tireSpec.axle, .63f, .52f, polished, .58f);
            livery(a, [&](float x) { return -s * x; }, f, s, -1.5f, -1.38f);
            livery(a, [&](float x) { return -s * x; }, f, s, -2.96f, -1.5f);
            for (auto &h : holes)
                shutter(f, h.rect);
            a.text(f, {s * 2.17f, 2.245f}, .11f, "FIRE RESCUE", gold, .19f, .003f);
            a.text(f, {s * .78f, 2.245f}, .11f, "CITY OF ALDER", gold, .19f, .003f, .75f);
            for (float x : {.02f, -4.3f, -2.17f})
                lens(a.as(lamp), f,
                     at2(s, x - .13f, x + .13f, x < -2 && x > -3 ? 1.28f : 2.19f,
                         x < -2 && x > -3 ? 1.36f : 2.3f),
                     x < -4  ? ruby
                     : x > 0 ? ruby
                             : amber,
                     .022f, chrome);
            for (float x : {-.1f, -1.2f, -3.2f, -4.2f})
                lens(a.as(lamp), f, at2(s, x - .06f, x + .06f, .575f, .625f), x < -4 ? ruby : amber, .012f);
            // SCBA bottle doors on the wheel well.
            gaugeDoor(a.as(trim), f, {-s * (kRearAxle - .765f), 1.0f});
            for (Vec2 x : {Vec2{-4.55f, -2.77f}, {-1.43f, .33f}})
                a.as(trim).box({(x.x + x.y) / 2, s * 1.262f, .545f}, {x.y - x.x, .03f, .05f}, checker, .008f);
        }
        a.as(chassis).box({-2.1f, 0, 1.0f}, {4.8f, 1.2f, .9f}, black, .02f);
        a.box({.3f, 0, 1.44f}, {.05f, 2.44f, 1.82f}, red, .01f);
        // Locker roofs either side of the open hose bed.
        for (float s : sides) {
            a.patch(
                80, 10, checker,
                [&](float u, float v) {
                    float x = lerpf(-4.56f, .33f, u), y = lerpf(.7f, 1.25f, v);
                    float tread = std::abs(std::sin((x + y) * 34) * std::sin((x - y) * 34));
                    return Vec3{x, s * y, kBodyTop + .003f * smoothstep(.55f, .8f, tread)};
                },
                s < 0);
            a.box({-2.11f, s * .7f, 2.2f}, {4.88f, .03f, .5f}, polished, .006f);
            a.as(trim).pipe({{.2f, s * 1.2f, kBodyTop},
                             {.2f, s * 1.2f, kBodyTop + .07f},
                             {-4.45f, s * 1.2f, kBodyTop + .07f},
                             {-4.45f, s * 1.2f, kBodyTop}},
                            .014f, polished, .04f);
        }
        a.box({-2.1f, 0, 1.83f}, {4.88f, 1.4f, .06f}, slat, .01f);
        a.box({.28f, 0, 2.22f}, {.03f, 1.4f, .5f}, polished, .006f);
    }

    void gaugeDoor(Assembly a, const Surface &f, Vec2 c) {
        a.patch(
            28, 2, polished,
            [&](float t, float v) {
                float r = .078f * (1 - v), g = t * kTwoPi;
                return f(c.x + r * std::cos(g), c.y + r * std::sin(g), .004f + .004f * (1 - sq(1 - v)));
            },
            Assembly::reversed(f, c));
        a.box(f(c.x, c.y, .013f), {.05f, .012f, .012f}, chrome, .003f);
    }

    void shutter(const Surface &f, Rect r) {
        auto a = group("Roll-up shutter", locker);
        a.ring(f, r.inset(-.028f), .02f, r.inset(-.028f), .02f, polished, 0, .012f);
        a.ring(f, r.inset(-.028f), .02f, r, .015f, polished, .012f, .012f);
        a.ring(f, r, .015f, r, .015f, polished, .012f, -.04f);
        int n = std::round((r.t - r.b) / .044f);
        // Interlocking slats: a shallow arc, then a tight hinge groove.
        int rows = n * 6;
        a.patch(6, rows, slat, [&](float u, float v) {
            float k = v * n, w = k - std::floor(k);
            float d = .009f * std::pow(std::sin(kPi * saturate(w * 1.1f)), .5f);
            float jam = .0012f * gradient_noise({u * 3, std::floor(k), r.l});
            return f(lerpf(r.l, r.r, u), lerpf(r.b, r.t, v), -.04f + d + jam);
        });
        float m = r.mid().x;
        a.pad(f, {r.l + .01f, r.r - .01f, r.b + .005f, r.b + .085f}, .008f, -.022f, polished, .004f);
        a.pipe({f(r.l + .06f, r.b + .055f, -.03f), f(r.l + .06f, r.b + .055f, .012f),
                f(r.r - .06f, r.b + .055f, .012f), f(r.r - .06f, r.b + .055f, -.03f)},
               .0115f, polished, .02f);
        a.box(f(m, r.b + .055f, .006f), {.09f, .02f, .04f}, chrome, .006f);
    }

    void topside() {
        auto h = group("Flat-loaded supply and attack hose", hoses);
        // Each column is an accordion of flattened hose with loose rear bights.
        const Mat kinds[]{hoseYellow, hoseYellow, hoseYellow, hoseYellow, hoseYellow,
                          hoseCream,  hoseCream,  hoseCream,  hoseBlue,   hoseBlue};
        for (int i = 0; i < 10; i++) {
            float y = -.6f + i * .134f;
            int layers = i < 5 ? 9 : i < 8 ? 8 : 6;
            for (int j = 0; j < layers; j++) {
                Rng rng(seed.child("hose", i * 16 + j));
                float back = -4.5f + rng.range(0, .1f), ahead = .12f - rng.range(0, .22f),
                      dy = rng.range(-.006f, .006f), sag = rng.range(-.006f, .006f);
                float z = 1.88f + .044f * j;
                h.patch(j + 1 == layers ? 48 : 2, 6, kinds[i], [&](float u, float v) {
                    float x = lerpf(back, ahead, u), k = 2 * v - 1;
                    float bow = std::sqrt(std::max(0.f, 1 - std::pow(std::abs(k), 5.f)));
                    float wave = j + 1 == layers ? .009f * gradient_noise({x * 2.3f, y * 9, 1}) +
                                                       .003f * std::sin(x * 9 + i)
                                                 : 0;
                    return Vec3{x, y + dy + .062f * k, z + sag + wave + .019f * bow};
                });
                h.patch(
                    4, 8, kinds[i],
                    [&](float u, float v) {
                        float g = kPi * (v - .5f), k = 2 * u - 1;
                        return Vec3{back - (.02f + .018f * (j % 2)) * std::cos(g), y + dy + .062f * k,
                                    z + sag + .021f * std::sin(g)};
                    },
                    true);
            }
        }
        for (float y : {.09f, .49f})
            h.as(trim).box({-2.1f, y - .025f, 2.13f}, {4.8f, .012f, .56f}, polished, .004f);

        // Two nested 14 ft sections bedded over the kerb-side lockers.
        auto l = group("Two-section extension ladder", ladder);
        for (int k = 0; k < 2; k++) {
            float half = k ? .185f : .235f, z = kBodyTop + .16f + .085f * k, x0 = -4.35f + .12f * k,
                  x1 = .1f + .05f * k;
            for (float s : sides) {
                float y = -.96f + s * half;
                l.box({(x0 + x1) / 2, y, z + .032f}, {x1 - x0, .032f, .012f}, polished, .003f);
                l.box({(x0 + x1) / 2, y, z - .032f}, {x1 - x0, .032f, .012f}, polished, .003f);
                l.box({(x0 + x1) / 2, y, z}, {x1 - x0, .009f, .06f}, polished, .001f);
                l.box({x1 + .01f, y, z}, {.05f, .04f, .085f}, redTape, .01f);
                l.box({x0 - .01f, y, z}, {.06f, .04f, .085f}, k ? redTape : steel, .01f);
            }
            for (float x = x0 + .18f; x < x1; x += .355f)
                l.rod({x, -.96f - half, z}, {x, -.96f + half, z}, .0165f, polished, 12);
        }
        l.pipe({{-4.3f, -.96f, kBodyTop + .2f}, {-.3f, -.96f, kBodyTop + .2f}}, .007f, hoseCream);
        for (float x : {-3.6f, -.6f}) {
            l.box({x, -.96f, kBodyTop + .06f}, {.06f, .62f, .05f}, polished, .008f);
            for (float s : sides)
                l.box({x, -.96f + s * .29f, kBodyTop + .16f}, {.05f, .02f, .24f}, polished, .005f);
        }
        // Hard suction in troughs above the left lockers.
        for (float y : {.86f, 1.05f}) {
            constexpr int rows = 315;
            l.as(hoses).patch(16, rows, seal, [&](float u, float v) {
                float g = -u * kTwoPi, x = lerpf(-3.7f, -.45f, v),
                      r = .068f + .006f * std::pow(std::abs(std::sin(v * 105 * kPi)), .6f);
                return Vec3{x, y + r * std::cos(g), kBodyTop + .1f + r * std::sin(g)};
            });
            for (float s : sides) {
                float x = s < 0 ? -3.7f : -.45f;
                l.rod({x, y, kBodyTop + .1f}, {x + s * .13f, y, kBodyTop + .1f}, .078f, chrome, 28);
                for (int i = 0; i < 4; i++) {
                    float g = i * kHalfPi + .6f;
                    l.rod({x + s * .09f, y + .076f * std::cos(g), kBodyTop + .1f + .076f * std::sin(g)},
                          {x + s * .09f, y + .11f * std::cos(g), kBodyTop + .1f + .11f * std::sin(g)}, .012f,
                          chrome, 8);
                }
            }
        }
        for (float x : {-3.2f, -2.05f, -.95f})
            l.box({x, .955f, kBodyTop + .1f}, {.05f, .4f, .17f}, polished, .012f);
        if (snowfall > 0) {
            auto w = group("Snow on lockers and hose", cover);
            w.patch(110, 56, snowMat, [&](float u, float v) {
                float x = lerpf(-4.5f, .3f, u), y = lerpf(-1.22f, 1.22f, v),
                      e = std::min({u * 4, (1 - u) * 4, v, 1 - v});
                float z = std::abs(y) < .68f ? 2.24f : kBodyTop,
                      h = .1f * snowfall * (1 + .5f * gradient_noise({x * 3, y * 3, 0}));
                return Vec3{x, y, z + lerpf(-.01f, h, smoothstep(0, .06f, e))};
            });
        }
    }

    void tail() {
        auto a = group("Tailboard and chevrons", body);
        Surface f = [](float y, float z, float d) { return Vec3{-4.55f - d, -y, z}; };
        Rect gate{-.62f, .62f, .74f, 1.62f};
        a.wall(f, {-1.25f, 1.25f, .52f, 1.86f}, {{gate, .015f}}, red, .12f);
        for (float s : sides)
            a.wall(f, {std::min(s * .7f, s * 1.25f), std::max(s * .7f, s * 1.25f), 1.86f, kBodyTop}, {}, red,
                   .12f);
        shutter(f, gate);
        // Inverted-V conspicuity markings rise toward the centreline.
        for (float s : sides) {
            Rect r{std::min(s * .68f, s * 1.235f), std::max(s * .68f, s * 1.235f), .56f, 1.98f};
            a.as(trim).sheet(f, r, lime, .0018f, .3f);
            for (int i = -14; i < 14; i++)
                a.as(trim).slash(f, r, i * .3f, .15f, -s, redTape, .0032f);
            const Mat stack[]{ruby, amber, opal};
            for (int i = 0; i < 3; i++)
                lens(a.as(lamp), f, {s * 1.12f - .075f, s * 1.12f + .075f, 1.3f - .17f * i, 1.44f - .17f * i},
                     stack[i], .024f, chrome);
            lens(a.as(lamp), f, {s * 1.05f - .13f, s * 1.05f + .13f, 2.1f, 2.28f}, ruby, .03f, chrome);
            a.as(trim).pipe({f(s * .69f, .95f, 0), f(s * .69f, .95f, .08f), f(s * .69f, 2.2f, .08f),
                             f(s * .69f, 2.2f, 0)},
                            .017f, steel);
            for (int i = 0; i < 3; i++)
                a.as(trim).box(f(s * .95f, .82f + i * .42f, .05f), {.13f, .26f, .025f}, checker, .008f);
            a.as(lamp).rod(Vec3{-4.42f, s * 1.1f, kBodyTop}, Vec3{-4.42f, s * 1.1f, kBodyTop + .05f}, .09f,
                           plastic, 24);
            a.as(lamp).dome({-4.42f, s * 1.1f, kBodyTop + .12f}, {.085f, .085f, .1f}, ruby2, .75f);
        }
        a.as(trim).pipe({f(-.6f, 1.76f, 0), f(-.6f, 1.76f, .07f), f(.6f, 1.76f, .07f), f(.6f, 1.76f, 0)},
                        .016f, steel);
        a.as(body).box({-4.56f, 0, 1.86f}, {.04f, 1.4f, .05f}, polished, .008f);
        a.as(trim).patch(26, 80, checker, [&](float u, float v) {
            float x = lerpf(-5.0f, -4.54f, u), y = lerpf(-1.22f, 1.22f, v);
            float tread = std::abs(std::sin((x + y) * 42) * std::sin((x - y) * 42));
            return Vec3{x, y, .562f + .003f * smoothstep(.55f, .8f, tread)};
        });
        a.as(trim).box({-4.77f, 0, .525f}, {.46f, 2.44f, .07f}, polished, .012f);
        Surface step = [](float y, float z, float d) { return Vec3{-5.0f - d, -y, z}; };
        Rect tape{-1.2f, 1.2f, .495f, .555f};
        a.sheet(step, tape, lime, .003f, .3f);
        for (int i = -8; i < 8; i++)
            a.slash(step, tape, i * .16f, .08f, 1, redTape, .0045f);
        plate(a.as(trim), f, {-.4f, .64f}, "FD 107", opal, redTape);
        coupling(a.as(pump), f(.35f, .64f, 0), -X, .045f, brass, brass);
        a.text(f, {0, 1.69f}, .075f, "KEEP BACK 300 FT", stripe, .18f, .003f, .8f);
    }

    void interior() {
        auto a = group("Crew cab interior", cabin);
        a.box({2.8f, 0, .98f}, {3.1f, 1.3f, .08f}, vinyl, .01f);
        a.box({2.9f, 0, 1.2f}, {1.7f, .86f, .46f}, vinyl, .12f);
        a.box({4.02f, 0, 1.33f}, {.5f, 2.2f, .26f}, plastic, .09f);
        a.box({1.24f, 0, 1.7f}, {.05f, 2.3f, 1.7f}, vinyl, .01f);
        for (float s : sides) {
            a.box({3.72f, s * 1.1f, 1.05f}, {.72f, .1f, .8f}, vinyl, .03f);
            for (float x : {3.18f, 1.5f}) {
                auto q = a.local(at({x, s * .78f, 1.02f}));
                q.box({.12f, 0, .26f}, {.5f, .5f, .15f}, vinyl, .05f);
                auto b = q.local(at({-.14f, 0, .3f}) * Mat4::rotation_y(-.12f));
                b.box({0, 0, .36f}, {.13f, .5f, .72f}, vinyl, .05f);
                b.box({0, 0, .8f}, {.1f, .28f, .18f}, vinyl, .04f);
                for (float d : sides)
                    b.trace(plane({.066f, 0, 0}, Y, Z), {d * .14f, .66f}, {d * .05f, .05f}, .012f, redTape,
                            0);
                // Air pack in the seat back.
                b.rod({-.12f, 0, .12f}, {-.12f, 0, .62f}, .075f, hoseYellow, 16);
            }
        }
        auto w = a.local(at({3.72f, .74f, 1.5f}) * Mat4::rotation_y(.55f));
        w.hoop({}, X * .22f, Y * .22f, .014f, plastic, 48);
        for (int i = 0; i < 4; i++)
            w.rod({}, {.215f * std::cos(i * kHalfPi), .215f * std::sin(i * kHalfPi), 0}, .012f, plastic, 8);
        w.rod({}, {0, 0, -.3f}, .035f, plastic);
        a.box({3.85f, -.1f, 1.52f}, {.12f, .34f, .2f}, plastic, .02f);
        a.box({3.7f, 0, 2.6f}, {.5f, 1.7f, .1f}, plastic, .03f);
    }

    void running() {
        auto a = group("Frame and drivetrain", chassis);
        for (float s : sides) {
            a.box({-.1f, s * .43f, .74f}, {8.6f, .09f, .26f}, frameBlack, .012f);
            for (float x : {kFrontAxle, kRearAxle}) {
                a.box({x, s * .55f, .66f}, {1.4f, .09f, .08f}, frameBlack, .02f);
                a.box({x - .74f, s * 1.03f, .34f}, {.012f, .4f, .42f}, seal, .003f);
            }
        }
        a.box({.76f, 0, .62f}, {.7f, 1.2f, .4f}, frameBlack, .05f);
        a.box({3.0f, 0, .82f}, {1.9f, .8f, .4f}, black, .08f);
        a.rod({2.0f, 0, .7f}, {kRearAxle, 0, tireSpec.axle}, .06f, frameBlack, 16);
        for (float x : {kFrontAxle, kRearAxle})
            a.rod({x, -.95f, tireSpec.axle}, {x, .95f, tireSpec.axle}, .075f, frameBlack, 16);
        a.dome({kRearAxle, 0, tireSpec.axle}, {.3f, .24f, .24f}, frameBlack);
        a.rod({-1.2f, -.9f, .5f}, {-1.2f, -1.3f, .47f}, .06f, polished, 20);
        Mat disc = finish("forged_polished_disc", {.56f, .565f, .575f}, .62f, .19f, .94f);
        mount(wheel(tireSpec, false, disc, chrome), tireSpec, kFrontAxle, 1.045f,
              deg_to_rad(params.get_float("wheel_turn_deg", 0)));
        mount(wheel(tireSpec, true, disc, chrome), tireSpec, kRearAxle, 1.06f);
        if (params.get_float("parking_pad", 1) > 0)
            bay(-5.4f, 5.5f, 1.9f, {{1.03f, .2f}}, {.8f, .1f});
        else
            asset.terrain_hint.enabled = false;
    }
};

bool generate(Seed seed, const AssetParams &params, const EnvState &env, AssetGeometry &asset) {
    asset = {};
    asset.meshes.reserve(64); // Assemblies hold references into this list.
    asset.asset_name = "fire_engine_pumper";
    asset.category = "vehicle.emergency";
    Pumper engine{{asset, seed, env, params}};
    engine.build();
    return true;
}
} // namespace
SIERRA_DEFINE_ASSET(
    "fire_engine_pumper", "vehicle.emergency",
    "Municipal Type 1 pumper with midship pump panel, roll-up lockers, open hose bed and bedded ladder",
    generate)
