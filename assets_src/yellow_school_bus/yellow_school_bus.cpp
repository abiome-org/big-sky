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
    void marker(Assembly a, const Surface &f, Vec2 c, float r, Mat lens, Mat bezel) {
        bool flip = Assembly::reversed(f, c);
        auto polar = [&](float t, float k, float d) {
            return f(c.x + r * k * std::cos(t * kTwoPi), c.y + r * k * std::sin(t * kTwoPi), d);
        };
        a.patch(
            28, 5, bezel,
            [&](float t, float v) {
                return polar(t, 1.18f - .2f * v, .02f * std::sin(kPi * (.05f + .75f * v)));
            },
            flip);
        a.patch(
            28, 6, lens,
            [&](float t, float v) {
                return polar(t, 1 - v,
                             .013f + .012f * (1 - sq(1 - v)) + (v < 1 ? .0012f * std::sin(t * 36 * kPi) : 0));
            },
            flip);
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

// Conventional school bus, bonnet toward +X, entrance door toward -Y.
struct SchoolBus : Rig {
    static constexpr float kFrontAxle = 4.42f, kRearAxle = -2.62f, kFloor = .98f, kSill = 1.63f,
                           kHead = 2.31f;
    static constexpr float kPitch = .685f, kFirst = 2.62f;
    static constexpr WheelSpec tireSpec{.49f, .135f, .286f, .476f, 10, 5, .143f};
    PartId body = asset.register_part("Passenger body", "vehicle.body");
    PartId hood = asset.register_part("Tilting bonnet and wings", "vehicle.hood");
    PartId trim = asset.register_part("Rub rails, bumpers and mirrors", "vehicle.trim");
    PartId glass = asset.register_part("Split sash windows", "vehicle.glass");
    PartId lamp = asset.register_part("Warning lamps", "vehicle.lamp");
    PartId safety = asset.register_part("Stop paddle and crossing arm", "vehicle.safety_arm");
    PartId hatch = asset.register_part("Roof hatches", "vehicle.roof_equipment");
    PartId cabin = asset.register_part("Bench seats and driver station", "vehicle.interior");
    PartId chassis = asset.register_part("Chassis", "vehicle.chassis");

    Mat yellow = enamel("national_school_bus_glossy_yellow",
                        {params.get_float("paint_r", .56f), params.get_float("paint_g", .222f),
                         params.get_float("paint_b", .0008f)},
                        .62f);
    Mat ink = finish("lettering_black", {.008f, .008f, .008f}, .02f, .45f);
    Mat rail = finish("rub_rail_black", {.012f, .012f, .0125f}, .025f, .45f, 0, .12f);
    Mat red = finish("stop_paddle_red", {.42f, .008f, .012f}, .42f, .4f, 0, .35f);
    Mat whiteTape = finish("retroreflective_white", {.62f, .63f, .62f}, .66f, .42f);
    Mat pane = glazing("side_sash_glass", {.62f, .66f, .655f});
    Mat screenGlass = glazing("laminated_windscreen", {.78f, .82f, .81f});
    Mat sash = finish("anodised_sash", {.06f, .062f, .065f}, .1f, .4f, .6f);
    Mat vinyl = finish("bench_vinyl", {.022f, .05f, .036f}, .25f, .5f, 0, .15f);
    Mat floorMat = finish("ribbed_rubber_floor", {.03f, .03f, .032f}, .05f, .7f);
    Mat lining = finish("painted_liner", {.4f, .43f, .4f}, .45f, .45f, 0, .2f);

    Shell shell{3.93f, -5.28f, 1.22f, .05f, .03f, .2f, .2f, .6f, 2.76f, .2f, .13f};
    Shell nose{5.36f, 3.6f, 1.15f, .13f, .01f, .24f, .06f, .56f, 1.2f, .09f, 0};
    Surface skin{}, mask{};
    std::string number = params.get_string("bus_number", "47"),
                district = params.get_string("district", "VALLEY UNIFIED SCHOOLS");

    void build() {
        shell.ripple = .0016f;
        shell.rake = [](float z) { return .1f * saturate((z - 1.7f) / .8f); };
        // Bonnet falls away to the wings through a soft shoulder.
        nose.deck = [](float x, float y) {
            float t = saturate((x - 3.85f) / 1.45f), half = lerpf(.84f, .6f, t);
            float centre = 1.76f - .27f * t - .1f * t * t - .05f * sq(y / half);
            float wing = 1.27f - .1f * sq(t) - .05f * sq(std::max(0.f, std::abs(y) - .7f) / .4f);
            float k = smoothstep(half - .09f, half + .15f, std::abs(y));
            return lerpf(std::max(centre, wing), wing, k) +
                   .012f * bell((std::abs(y) - half * .62f) / .05f) * std::sin(kPi * t);
        };
        shell.init();
        nose.init();
        skin = shell.skin();
        mask = nose.skin();
        coachwork();
        bonnet();
        front();
        rear();
        safetyArms();
        saloon();
        running();
        weather({kFrontAxle, kRearAxle}, tireSpec.axle, 7900);
    }

    float lift(const Shell &q, float axleX, float u) const {
        float dx = std::abs(q.sideS + q.sideX - std::abs(u) - axleX);
        return dx < .57f && std::abs(u) < q.length
                   ? std::max(q.low, tireSpec.axle + std::sqrt(.3249f - dx * dx))
                   : q.low;
    }

    void coachwork() {
        auto a = group("Riveted passenger body", body);
        std::vector<Opening> holes;
        std::vector<Rect> panes;
        for (float s : sides)
            for (int i = 0; i < 11; i++) {
                float x = kFirst - i * kPitch;
                panes.push_back(shell.side(s, x - kPitch + .045f, x - .045f, kSill, kHead));
                holes.push_back({panes.back(), .045f});
            }
        Rect driver = shell.side(1, 2.76f, 3.6f, 1.5f, kHead),
             entry = shell.side(-1, 2.78f, 3.62f, .61f, 2.42f);
        holes.push_back({driver, .05f});
        holes.push_back({entry, .05f});
        for (float s : sides)
            holes.push_back({{s < 0 ? -1.17f : .035f, s < 0 ? -.035f : 1.17f, 1.76f, 2.42f}, .06f});
        auto back = [&](float y0, float y1, float z0, float z1) {
            return Rect{shell.length + y0, shell.length + y1, z0, z1};
        };
        std::vector<Rect> tail{back(-.4f, .4f, 1.64f, 2.26f), back(-1.02f, -.56f, 1.64f, 2.26f),
                               back(.56f, 1.02f, 1.64f, 2.26f), back(-.4f, .4f, 1.12f, 1.44f)};
        // The rear wall straddles the seam, so it is stamped on its own.
        std::vector<Opening> rearHoles;
        for (Rect r : tail)
            rearHoles.push_back({r, .05f});
        std::vector<float> cuts;
        for (float s : sides)
            for (float k : {-.571f, -.569f, -.53f, -.42f, .42f, .53f, .569f, .571f})
                cuts.push_back(s * shell.s(kRearAxle + k));
        float edge = shell.length - 1.14f;
        a.wall(
            skin, {-edge, edge, shell.low, shell.cant}, holes, yellow, .085f,
            [this](float u) { return lift(shell, kRearAxle, u); }, 1.07f, cuts);
        a.wall(skin, {edge, shell.length + 1.14f, shell.low, shell.cant}, rearHoles, yellow, .085f);
        shell.close(a, yellow, 14);
        for (float s : sides)
            arch(a.as(trim), skin, s * shell.s(kRearAxle), tireSpec.axle, .57f, shell.low, rail);

        for (Rect r : panes) {
            // Upper sash drops behind the fixed lower light.
            a.as(trim).ring(skin, r, .045f, r, .045f, sash, .004f, -.028f);
            a.as(trim).ring(skin, r, .045f, r.inset(.022f), .03f, sash, .004f, 0);
            float m = r.b + .46f * (r.t - r.b);
            a.as(glass).fill(skin, {r.l + .015f, r.r - .015f, r.b + .015f, m + .01f}, .02f, pane, -.024f,
                             .3f);
            a.as(glass).fill(skin, {r.l + .015f, r.r - .015f, m, r.t - .015f}, .02f, pane, -.008f, .3f);
            a.as(trim).box(skin(r.mid().x, m, -.012f), {r.r - r.l - .03f, .02f, .03f}, sash, .004f);
            for (float d : sides)
                a.as(trim).box(skin(r.mid().x + d * .16f, m + .035f, -.002f), {.035f, .012f, .018f}, steel,
                               .003f);
        }
        window(a.as(trim), glass, skin, driver, .05f, pane, .025f, sash);
        a.as(trim).trace(skin, {driver.mid().x, driver.b + .02f}, {driver.mid().x, driver.t - .02f}, .011f,
                         sash, 0);
        for (size_t i = holes.size() - 2; i < holes.size(); i++)
            window(a.as(trim), glass, skin, holes[i].rect, .06f, screenGlass, .022f);
        for (Rect r : tail)
            window(a.as(trim), glass, skin, r, .05f, pane, .022f);
        entrance(entry);

        auto t = a.as(trim);
        for (float s : sides) {
            // Four snow rails, interrupted by the wheel, door and driver station.
            for (float z : {.74f, 1.03f, 1.3f, 1.555f}) {
                float gap = z < 1.08f ? std::sqrt(std::max(0.f, .41f - sq(z - tireSpec.axle))) : 0;
                std::vector<Vec2> runs{{-5.02f, s < 0 ? 2.72f : (z > 1.5f ? 2.7f : 3.62f)}};
                if (gap > 0)
                    runs = {{-5.02f, kRearAxle - gap}, {kRearAxle + gap, runs[0].y}};
                for (Vec2 x : runs)
                    rubRail(t, shell.side(s, x.x, x.y, z - .028f, z + .028f));
            }
            for (int i = 0; i <= 11; i++) {
                float u = s * shell.s(kFirst - i * kPitch);
                t.trace(skin, {u, 1.585f}, {u, 2.38f}, .003f, yellow, .001f);
            }
            for (float x : {1.93f, .56f, -.81f, -3.55f})
                t.trace(skin, {s * shell.s(x), .62f}, {s * shell.s(x), 1.52f}, .003f, ink, 0);
            rivets(a, s);
            a.text(skin, {s * shell.s(-1.1f), 2.55f}, .17f, district, ink, .16f, .003f);
            a.text(skin, {s * shell.s(1.25f), 1.165f}, .16f, number, ink, .19f, .003f);
            a.text(skin, {s * shell.s(-4.55f), 1.165f}, .16f, number, ink, .19f, .003f);
            for (float x : {3.7f, -5.0f})
                lens(a.as(lamp), skin, shell.side(s, x - .045f, x + .045f, 2.6f, 2.64f), x > 0 ? amber : ruby,
                     .016f);
            lens(a.as(lamp), skin, shell.side(s, .1f, .22f, .86f, .92f), amber, .012f);
            lens(a.as(lamp), skin, shell.side(s, -5.0f, -4.9f, .86f, .92f), ruby, .012f);
            t.outline(skin, shell.side(s, 1.02f, 1.62f, .78f, .985f), .02f, .003f, ink, .001f);
            t.outline(skin, shell.side(s, -4.4f, -3.75f, .78f, .985f), .02f, .003f, ink, .001f);
        }
        // Pressed roof bows every other pillar.
        auto top = shell.top();
        for (int i = 0; i < 13; i++) {
            float x = kFirst + .685f - i * kPitch;
            a.patch(44, 4, yellow, [&](float u, float v) {
                float s = lerpf(-1, 1, u), w = shell.half - shell.cove;
                float run = 1.18f, y = s * run, d = .009f * std::sin(kPi * v);
                float px = x + .055f * (v - .5f);
                if (std::abs(y) <= w)
                    return top(px, y, d);
                float arc = (std::abs(y) - w) / shell.cove;
                return Vec3{px, std::copysign(w + (shell.cove + d) * std::sin(arc), y),
                            shell.cant + (shell.cove + d) * std::cos(arc)};
            });
        }
        auto h = group("Escape hatches and strobe", hatch);
        Mat fibreglass = finish("hatch_gelcoat", {.5f, .5f, .47f}, .55f, .4f, 0, .4f);
        for (float x : {1.3f, -2.6f}) {
            Rect r{x - .31f, x + .31f, -.31f, .31f};
            h.pad(top, r.inset(-.04f), .05f, .035f, rail, .01f);
            h.pad(top, r, .06f, .07f, fibreglass, .03f);
            h.outline(top, r.inset(.1f), .05f, .005f, fibreglass, .07f);
            h.box(top(x + .33f, 0, .05f), {.04f, .2f, .025f}, steel, .005f);
            h.pad(top, {x - .14f, x + .14f, -.45f, -.39f}, .01f, .008f, red, .002f);
        }
        h.dome(top(-4.2f, 0, .02f), {.09f, .09f, .02f}, rail, .5f);
        h.dome(top(-4.2f, 0, .08f), {.062f, .062f, .07f}, opal, .6f);
        a.as(body).text(top, {-.62f, 0}, .75f, number, ink, .19f, .004f);
        snowOn(shell, .07f);
    }

    void rubRail(Assembly a, Rect r) {
        // Three raised beads in one rolled section.
        a.patch(std::max(4, int((r.r - r.l) / .1f)), 14, rail, [&](float u, float v) {
            float e = std::min(u, 1 - u) * (r.r - r.l);
            float d =
                .019f * std::pow(std::sin(kPi * (.01f + .98f * v)), .35f) + .005f * std::cos(v * 6 * kPi);
            return skin(lerpf(r.l, r.r, u), lerpf(r.b, r.t, v), d * smoothstep(0, .02f, e));
        });
    }

    void rivets(Assembly a, float s) {
        Prototype proto;
        proto.name = "Buck rivet";
        Assembly q{proto.meshes.emplace_back(), body};
        q.patch(8, 2, yellow, [](float u, float v) {
            float g = u * kTwoPi, r = .0062f * (1 - v);
            return Vec3{std::cos(g) * r, std::sin(g) * r, .0032f * (1 - sq(1 - v))};
        });
        InstanceGroup g;
        g.prototype_index = asset.add_prototype(std::move(proto));
        auto put = [&](float x, float z) {
            Vec3 p = skin(s * shell.s(x), z, .0002f);
            g.add(Mat4::from_basis(X * s, Z, -Y * s, p) * Mat4::scale({1, 1, -1}));
        };
        for (float z : {.655f, 1.355f, 2.45f, 2.68f})
            for (float x = -4.95f; x < 2.68f; x += .075f)
                if (z > 1.0f || std::abs(x - kRearAxle) > .61f)
                    put(x, z);
        for (float x : {1.93f, .56f, -.81f, -3.55f})
            for (float z = 1.09f; z < 1.5f; z += .06f)
                for (float d : {-.018f, .018f})
                    put(x + d, z);
        asset.instances.push_back(std::move(g));
    }

    void entrance(Rect r) {
        auto a = group("Outward-opening entrance door", trim);
        a.ring(skin, r, .05f, r, .05f, rail, .003f, -.06f);
        float m = r.mid().x;
        for (float s : sides) {
            Rect leaf{s < 0 ? r.l + .01f : m + .006f, s < 0 ? m - .006f : r.r - .01f, r.b + .015f,
                      r.t - .015f};
            Surface f = [this](float u, float z, float d) { return skin(u, z, d - .025f); };
            Rect up{leaf.l + .045f, leaf.r - .045f, 1.56f, leaf.t - .07f},
                low{leaf.l + .045f, leaf.r - .045f, .78f, 1.44f};
            a.as(body).wall(f, leaf, {{up, .05f}, {low, .05f}}, yellow, .3f);
            for (Rect p : {up, low})
                window(a, glass, f, p, .05f, pane, .016f);
        }
        a.trace(skin, {m, r.b}, {m, r.t}, .013f, seal, -.02f);
        for (int i = 0; i < 3; i++)
            a.box({3.2f, -1.0f + i * .24f, .5f + i * .17f}, {.84f, .26f, .05f}, floorMat, .01f);
    }

    void bonnet() {
        auto a = group("Fibreglass bonnet and wings", hood);
        std::vector<float> cuts;
        for (float s : sides)
            for (float k : {-.571f, -.569f, -.53f, -.42f, .42f, .53f, .569f, .571f})
                cuts.push_back(s * nose.s(kFrontAxle + k));
        a.wall(
            mask, {-nose.length, nose.length, nose.low, 1.4f}, {}, yellow, .05f,
            [this](float u) { return lift(nose, kFrontAxle, u); }, 1.06f, cuts,
            [this](float u) { return nose.eave(u); });
        int n = 180;
        a.patch(n, 6, yellow, [&](float u, float v) {
            float s = (2 * u - 1) * nose.length;
            return nose(s, nose.eave(s) + nose.cove * kHalfPi * v, 0);
        });
        // Rectangular chart keeps the shoulder crease aligned with travel.
        a.patch(48, 90, yellow, [&](float u, float v) {
            float x = lerpf(3.62f, 5.36f, u), q = 2 * v - 1;
            float y = q * (nose.half - nose.cove);
            float limit = nose.front - nose.cove - nose.noseBow * sq(y / nose.half);
            float corner =
                std::max(0.f, std::abs(y) - (nose.half - nose.noseRadius)) / (nose.noseRadius - nose.cove);
            limit -=
                (nose.noseRadius - nose.cove) * (1 - std::sqrt(std::max(0.f, 1 - sq(std::min(1.f, corner)))));
            x = lerpf(3.62f, limit, u);
            return Vec3{x, y, nose.deck(x, y)};
        });
        auto t = a.as(trim);
        for (float s : sides) {
            arch(t, mask, s * nose.s(kFrontAxle), tireSpec.axle, .57f, nose.low, rail);
            t.pipe({mask(s * nose.s(3.98f), 1.05f, .012f), mask(s * nose.s(3.98f), 1.05f, .03f),
                    mask(s * nose.s(3.98f), .95f, .03f), mask(s * nose.s(3.98f), .95f, .012f)},
                   .008f, rail, .01f);
            lens(a.as(lamp), mask, nose.side(s, 3.72f, 3.83f, .86f, .92f), amber, .014f);
            // Bonnet louvres and lift handles.
            for (int i = 0; i < 5; i++) {
                float x = 4.0f + i * .085f, y = s * .55f;
                a.patch(
                    8, 3, yellow,
                    [&](float u, float v) {
                        float px = x + .05f * v, py = y + s * .16f * (u - .5f);
                        return Vec3{px, py, nose.deck(px, py) + .016f * std::sin(kPi * u) * v};
                    },
                    s < 0);
            }
        }
        t.trace([this](float x, float y, float d) { return Vec3{x, y, nose.deck(x, y) + d}; }, {3.99f, -.8f},
                {3.99f, .8f}, .005f, seal, 0, .04f);
        if (snowfall > 0) {
            auto w = group("Bonnet snow", cover);
            w.patch(40, 50, snowMat, [&](float u, float v) {
                float x = lerpf(4.0f, 5.1f, u), y = (2 * v - 1) * .95f, e = std::min({u, v, 1 - u, 1 - v});
                return Vec3{x, y, nose.deck(x, y) + lerpf(-.01f, .06f * snowfall, smoothstep(0, .12f, e))};
            });
        }
    }

    void front() {
        auto a = group("Grille, lamps and bumper", trim);
        Rect g{-.45f, .45f, .84f, 1.24f};
        a.pad(mask, g.inset(-.035f), .07f, .02f, chrome, .012f);
        a.pad(mask, g, .05f, .022f, black, .004f);
        for (int i = 0; i < 8; i++) {
            float z = .875f + i * .047f;
            a.patch(30, 4, chrome, [&](float u, float v) {
                return mask(lerpf(g.l + .012f, g.r - .012f, u), z + .02f * v,
                            .026f + .014f * std::sin(kPi * v));
            });
        }
        a.trace(mask, {0, g.b + .01f}, {0, g.t - .01f}, .01f, chrome, .036f);
        for (float s : sides) {
            Rect pod{s < 0 ? -1.13f : .55f, s < 0 ? -.55f : 1.13f, .86f, 1.07f};
            a.pad(mask, pod, .04f, .014f, rail, .008f);
            Surface up = [this](float u, float v, float d) { return mask(u, v, d + .012f); };
            headlamp(a.as(lamp), up, {s * .69f, .965f}, .08f, chrome);
            lens(a.as(lamp), up, {s < 0 ? -1.07f : .82f, s < 0 ? -.82f : 1.07f, .905f, 1.025f}, amber, .014f);
        }
        // Channel bumper with returned ends.
        a.patch(80, 16, rail, [&](float u, float v) {
            float y = lerpf(-1.21f, 1.21f, u), k = std::abs(y) / 1.21f;
            float x = 5.52f - .05f * k * k - .1f * std::pow(k, 14.f);
            float z = .5f + .29f * v, face = std::pow(std::sin(kPi * (.01f + .98f * v)), .12f);
            return Vec3{x - .13f * (1 - face), y, z};
        });
        a.box({5.41f, 0, .645f}, {.08f, 2.36f, .26f}, frameBlack, .01f);
        for (float y : {-.42f, .42f})
            a.rod({5.5f, y, .62f}, {5.535f, y, .62f}, .02f, steel, 6);
        a.text(plane({5.519f, 0, .645f}, Y, Z), {0, 0}, .14f, number, yellow, .18f, .004f);

        // Header: legend flanked by the eight-lamp warning system.
        a.as(body).text(skin, {0, 2.605f}, .2f, "SCHOOL BUS", ink, .2f, .004f, .66f);
        warnings(a, 0, 2.6f);
        for (float y : {-.12f, 0.f, .12f})
            a.as(lamp).dome(skin(y, 2.8f, .01f), {.022f, .035f, .022f}, amber, .7f, 16);
        for (float s : sides) {
            // Tripod convex cross-view mirror ahead of each wing.
            Vec3 head{5.36f, s * 1.2f, 1.62f};
            for (Vec3 foot : {Vec3{5.0f, s * .98f, nose.deck(5.0f, .98f) - .01f},
                              Vec3{4.6f, s * .98f, nose.deck(4.6f, .98f) - .01f},
                              Vec3{5.05f, s * .55f, nose.deck(5.05f, .55f) - .01f}})
                a.pipe({foot, head + X * -.04f}, .0105f, rail);
            a.dome(head, {.055f, .085f, .15f}, rail, .85f);
            a.dome(head - X * .02f, {.052f, .082f, .146f}, chrome, .95f);
            // West-coast mirror on the body corner.
            Vec3 root = skin(s * 1.27f, 1.72f, 0), h{root.x + .28f, s * 1.47f, 2.02f};
            a.pipe({root, {h.x, h.y, 1.72f}, {h.x, h.y, 2.36f}, skin(s * 1.27f, 2.34f, 0)}, .011f, rail,
                   .05f);
            a.dome(h, {.045f, .095f, .2f}, rail, .35f);
            a.dome(h - X * .03f, {.02f, .083f, .185f}, chrome, .35f);
            a.dome(h + Z * -.27f, {.04f, .08f, .06f}, rail, .5f);
            Vec3 pivot = skin(s * .62f, 1.735f, .03f);
            a.pipe({pivot, skin(s * .55f, 1.86f, .05f), skin(s * .28f, 2.2f, .035f)}, .008f, rail);
            a.pipe({skin(s * .5f, 1.86f, .012f), skin(s * .28f, 2.18f, .018f), skin(s * .1f, 2.36f, .012f)},
                   .008f, seal);
        }
    }

    void warnings(Assembly a, float centre, float z) {
        for (float s : sides) {
            Rect r{centre + s * .96f - .16f, centre + s * .96f + .16f, z - .1f, z + .1f};
            Rect wide{r.l - (s > 0 ? .06f : 0), r.r + (s < 0 ? .06f : 0), r.b, r.t};
            a.pad(skin, wide, .03f, .007f, ink, .004f);
            Surface up = [this](float u, float v, float d) { return skin(u, v, d + .006f); };
            marker(a.as(lamp), up, {centre + s * 1.03f, z}, .07f, ruby, rail);
            marker(a.as(lamp), up, {centre + s * .845f, z}, .07f, amber, rail);
        }
    }

    void rear() {
        auto a = group("Rear emergency door", trim);
        float c = shell.length;
        a.outline(skin, {c - .47f, c + .47f, .92f, 2.4f}, .05f, .008f, ink, .002f);
        a.ring(skin, {c - .53f, c + .53f, .86f, 2.45f}, .05f, {c - .495f, c + .495f, .895f, 2.415f}, .05f,
               whiteTape, .0018f, .0018f);
        a.pipe({skin(c - .3f, 1.52f, 0), skin(c - .3f, 1.52f, .05f), skin(c - .05f, 1.52f, .05f),
                skin(c - .05f, 1.52f, 0)},
               .011f, rail, .02f);
        for (float z : {1.05f, 1.54f, 2.3f})
            a.rod(skin(c + .48f, z - .05f, .012f), skin(c + .48f, z + .05f, .012f), .013f, yellow, 12);
        a.as(body).text(skin, {c, 1.02f}, .065f, "EMERGENCY DOOR", red, .19f, .003f, .75f);
        a.as(body).text(skin, {c, 2.605f}, .2f, "SCHOOL BUS", ink, .2f, .004f, .66f);
        warnings(a, c, 2.6f);
        for (float s : sides) {
            for (float z : {.74f, 1.03f})
                rubRail(a, {c + std::min(s * .56f, s * 1.18f), c + std::max(s * .56f, s * 1.18f), z - .028f,
                            z + .028f});
            marker(a.as(lamp), skin, {c + s * .98f, 1.44f}, .085f, ruby, chrome);
            marker(a.as(lamp), skin, {c + s * .78f, 1.44f}, .085f, amber, chrome);
            marker(a.as(lamp), skin, {c + s * .98f, 1.22f}, .062f, ruby, chrome);
            marker(a.as(lamp), skin, {c + s * .81f, 1.22f}, .055f, opal, chrome);
            lens(a.as(lamp), skin, {c + s * .72f - .04f, c + s * .72f + .04f, .86f, .92f}, ruby, .012f);
        }
        for (float y : {-.12f, 0.f, .12f})
            a.as(lamp).dome(skin(c + y, 2.8f, .01f), {.022f, .035f, .022f}, ruby, .7f, 16);
        a.as(body).text(skin, {c - .84f, 2.36f}, .11f, number, ink, .19f, .003f);
        plate(a, skin, {c + .82f, 2.37f}, "SB 047", opal, ink);
        a.patch(90, 14, rail, [&](float u, float v) {
            float d = .13f * std::pow(std::sin(kPi * (.01f + .98f * v)), .15f);
            return skin(c + lerpf(-1.32f, 1.32f, u), lerpf(.5f, .76f, v), d);
        });
        a.rod({-5.1f, -.75f, .42f}, {-5.5f, -.75f, .4f}, .055f, frameBlack, 20);
    }

    void safetyArms() {
        auto a = group("Folded stop paddle", safety);
        float cx = 2.28f, cz = 1.33f, r = .235f;
        // Swung a few degrees off the body on its wind-guard spring.
        Vec3 base = skin(shell.s(cx), cz, .075f), across{-std::cos(.06f), std::sin(.06f), 0};
        Surface f = plane(base, across, Z);
        auto octagon = [&](float scale, float d, Mat mat) {
            a.patch(8, 1, mat, [&](float u, float v) {
                float g = kTwoPi * (u + .0625f), k = r * scale / std::cos(kPi / 8) * (1 - v);
                return f(k * std::cos(g), k * std::sin(g), d);
            });
        };
        a.patch(
            8, 1, red,
            [&](float u, float v) {
                float g = kTwoPi * (u + .0625f), k = r / std::cos(kPi / 8);
                return f(k * std::cos(g), k * std::sin(g), -.012f + .014f * v);
            },
            true);
        octagon(1, .002f, whiteTape);
        octagon(.93f, .0035f, red);
        a.text(f, {0, 0}, .155f, "STOP", whiteTape, .2f, .0055f, .62f);
        for (float s : sides)
            marker(a.as(lamp), f, {0, s * .165f}, .034f, ruby, rail);
        a.box(skin(shell.s(cx + .31f), cz, .045f), {.11f, .085f, .3f}, rail, .012f);
        for (float z : {-.1f, .1f})
            a.box(skin(shell.s(cx + .17f), cz + z, .045f), {.24f, .012f, .035f}, rail, .004f);

        // Pedestrian gate folded across the bumper from the kerb side.
        auto g = a.as(safety);
        g.box({5.55f, -1.02f, .66f}, {.09f, .16f, .2f}, rail, .012f);
        for (float z : {.6f, .72f})
            g.pipe({{5.6f, -1.02f, z}, {5.6f, .62f, z}}, .011f, yellow);
        g.pipe({{5.6f, .6f, .6f}, {5.6f, .72f, .6f}, {5.6f, .72f, .72f}, {5.6f, .6f, .72f}}, .011f, yellow,
               .05f);
        for (float y : {-.55f, 0.f, .45f})
            g.rod({5.6f, y, .6f}, {5.6f, y, .72f}, .009f, yellow, 8);
        g.box({5.565f, .5f, .66f}, {.05f, .05f, .05f}, rail, .008f);
    }

    void saloon() {
        auto a = group("Passenger compartment", cabin);
        a.box({-.95f, 0, kFloor}, {8.4f, 2.36f, .014f}, floorMat, .004f);
        a.box({3.4f, .35f, kFloor - .03f}, {.75f, 1.6f, .05f}, floorMat, .01f);
        a.patch(
            1, 20, lining,
            [&](float u, float v) {
                float y = (2 * v - 1) * 1.0f;
                return Vec3{lerpf(-5.1f, 3.6f, u), y, 2.9f - .1f * y * y};
            },
            true);
        for (float s : sides)
            a.sheet(skin, shell.side(s, -5.0f, 2.7f, 1.12f, kSill), lining, -.05f, .5f);

        Prototype proto;
        proto.name = "Compartmentalised bench";
        Assembly q{proto.meshes.emplace_back(), cabin};
        q.box({.13f, 0, .42f}, {.38f, .98f, .13f}, vinyl, .045f);
        auto back = q.local(at({-.1f, 0, .42f}) * Mat4::rotation_y(-.16f));
        back.box({0, 0, .29f}, {.095f, .98f, .68f}, vinyl, .042f);
        for (float s : sides)
            back.trace(plane({.0485f, 0, 0}, Y, Z), {s * .25f, 0}, {s * .25f, .58f}, .003f, black, 0);
        for (float s : sides)
            q.pipe({{.28f, s * .4f, 0}, {.28f, s * .4f, .34f}, {-.08f, s * .4f, .34f}, {-.08f, s * .4f, 0}},
                   .014f, frameBlack);
        InstanceGroup seats;
        seats.prototype_index = asset.add_prototype(std::move(proto));
        for (int i = 0; i < 11; i++)
            for (float s : sides)
                seats.add(at({2.12f - i * .67f, s * .68f, kFloor}));
        asset.instances.push_back(std::move(seats));

        auto d = a.local(at({2.98f, .55f, kFloor}));
        d.box({.12f, 0, .45f}, {.46f, .48f, .14f}, frameBlack, .05f);
        d.box({-.1f, 0, .85f}, {.12f, .46f, .75f}, frameBlack, .05f);
        d.rod({.1f, 0, 0}, {.1f, 0, .4f}, .08f, frameBlack, 16);
        a.box({3.72f, .1f, 1.62f}, {.3f, 2.1f, .2f}, plastic, .06f);
        a.box({3.7f, .1f, 1.3f}, {.12f, 2.1f, .6f}, lining, .03f);
        auto w = a.local(at({3.46f, .55f, 1.68f}) * Mat4::rotation_y(.52f));
        w.hoop({}, X * .22f, Y * .22f, .014f, plastic, 48);
        for (int i = 0; i < 4; i++)
            w.rod({}, {.215f * std::cos(i * kHalfPi), .215f * std::sin(i * kHalfPi), 0}, .011f, plastic, 8);
        w.rod({}, {.02f, 0, -.35f}, .03f, plastic);
        a.box({2.62f, -.62f, kFloor + .4f}, {.04f, .9f, .8f}, vinyl, .015f);
        a.pipe({{2.66f, -1.05f, kFloor}, {2.66f, -1.05f, 1.95f}, {2.66f, -.2f, 1.95f}, {2.66f, -.2f, kFloor}},
               .016f, steel, .08f);
        a.box({3.72f, 0, 2.38f}, {.05f, .7f, .15f}, plastic, .02f);
        a.box({3.69f, 0, 2.38f}, {.01f, .66f, .12f}, chrome, .003f);
    }

    void running() {
        auto a = group("Ladder chassis", chassis);
        for (float s : sides) {
            a.box({.1f, s * .42f, .72f}, {10.6f, .08f, .24f}, frameBlack, .01f);
            a.box({kRearAxle, s * .5f, .62f}, {1.5f, .08f, .07f}, frameBlack, .02f);
            for (float x : {kFrontAxle, kRearAxle})
                a.box({x - .72f - (x < 0 ? .08f : 0), s * 1.0f, .36f}, {.012f, .34f, .42f}, seal, .003f);
        }
        for (float x = -5; x < 3.6f; x += .72f)
            a.box({x, 0, .86f}, {.05f, 2.3f, .1f}, frameBlack, .008f);
        a.box({.9f, -.85f, .56f}, {1.3f, .55f, .38f}, frameBlack, .05f);
        a.box({-.9f, .85f, .58f}, {.8f, .5f, .3f}, frameBlack, .02f);
        a.rod({3.4f, .1f, .66f}, {kRearAxle, 0, tireSpec.axle}, .055f, frameBlack, 16);
        a.box({4.5f, 0, .8f}, {1.1f, .7f, .55f}, black, .08f);
        for (float x : {kFrontAxle, kRearAxle})
            a.rod({x, -.95f, tireSpec.axle - (x > 0 ? .05f : 0)},
                  {x, .95f, tireSpec.axle - (x > 0 ? .05f : 0)}, .065f, frameBlack, 14);
        a.dome({kRearAxle, 0, tireSpec.axle}, {.25f, .2f, .22f}, frameBlack);
        Mat disc = finish("black_steel_disc", {.016f, .016f, .017f}, .03f, .34f, 0, .5f);
        Mat hub = finish("hub_grease_cap", {.04f, .04f, .042f}, .07f, .35f, .5f);
        mount(wheel(tireSpec, false, disc, hub), tireSpec, kFrontAxle, .985f,
              deg_to_rad(params.get_float("wheel_turn_deg", 0)));
        mount(wheel(tireSpec, true, disc, hub), tireSpec, kRearAxle, 1.045f);
        if (params.get_float("parking_pad", 1) > 0)
            bay(-5.95f, 6.05f, 1.9f, {{1.0f, .2f}}, {4.3f, .1f});
        else
            asset.terrain_hint.enabled = false;
    }
};

bool generate(Seed seed, const AssetParams &params, const EnvState &env, AssetGeometry &asset) {
    asset = {};
    asset.meshes.reserve(64); // Assemblies hold references into this list.
    asset.asset_name = "yellow_school_bus";
    asset.category = "vehicle.transit";
    SchoolBus bus{{asset, seed, env, params}};
    bus.build();
    return true;
}
} // namespace
SIERRA_DEFINE_ASSET(
    "yellow_school_bus", "vehicle.transit",
    "Type C conventional school bus with split sash windows, stop paddle and folded crossing arm", generate)
