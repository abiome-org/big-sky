#include "sierra/geom_ops.hpp"
#include "sierra/plugin.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <initializer_list>
#include <string>
#include <unordered_map>
#include <vector>

namespace {
using namespace sierra;
using B = BuiltinMaterial;
using Mat = MaterialId;
constexpr Vec3 X{1, 0, 0}, Y{0, 1, 0}, Z{0, 0, 1};
constexpr float sides[]{1, -1};
constexpr float open_end = -1e9f;
constexpr Mat hole = ~0u;

float sq(float x) { return x * x; }
float bell(float x) { return std::exp(-x * x); }
Mat4 at(Vec3 p) { return Mat4::translation(p); }

// Monotone cubic through (x, value) knots: lofts never overshoot a station.
struct Curve {
    std::vector<Vec2> k;
    std::vector<float> m;
    bool linear = false;
    Curve() = default;
    Curve(std::vector<Vec2> knots, bool straight = false) : k(std::move(knots)), m(k.size()) {
        linear = straight;
        size_t n = k.size();
        std::vector<float> d(n);
        for (size_t i = 0; i + 1 < n; i++) d[i] = (k[i + 1].y - k[i].y) / (k[i + 1].x - k[i].x);
        for (size_t i = 1; i + 1 < n; i++) {
            float h0 = k[i].x - k[i - 1].x, h1 = k[i + 1].x - k[i].x;
            float a = 2 * h1 + h0, b = h1 + 2 * h0;
            m[i] = d[i - 1] * d[i] > 0 ? (a + b) / (a / d[i - 1] + b / d[i]) : 0;
        }
        m[0] = d[0];
        m[n - 1] = d[n - 2];
    }
    float operator()(float x) const {
        if (x <= k.front().x) return k.front().y;
        if (x >= k.back().x) return k.back().y;
        size_t i = 1;
        while (k[i].x < x) i++;
        float h = k[i].x - k[i - 1].x, t = (x - k[i - 1].x) / h, s = 1 - t;
        if (linear) return lerpf(k[i - 1].y, k[i].y, t);
        return k[i - 1].y * s * s * (1 + 2 * t) + k[i].y * t * t * (3 - 2 * t) +
               h * t * s * (m[i - 1] * s - m[i] * t);
    }
};

// Signed distance to a polygon whose corners are rounded outward by `round`.
struct Outline {
    std::vector<Vec2> v;
    float round = 0;
    float operator()(float x, float y) const {
        float best = 1e9f, sign = 1;
        for (size_t i = 0, j = v.size() - 1; i < v.size(); j = i++) {
            Vec2 e = v[j] - v[i], w = Vec2{x, y} - v[i];
            Vec2 b = w - e * saturate(dot(w, e) / dot(e, e));
            best = std::min(best, dot(b, b));
            bool above = y >= v[i].y, below = y < v[j].y, turn = e.x * w.y > e.y * w.x;
            if ((above && below && turn) || (!above && !below && !turn)) sign = -sign;
        }
        return sign * std::sqrt(best) - round;
    }
};

struct Sample {
    Vec3 p, n;
    Vec2 q;      // Surface coordinates: (station, angle) on lofts, (chord fraction, span) on foils
    float s = 1; // Foils: +1 on the suction side
};
using Field = std::function<float(const Sample&)>;

// Repaints or removes the part of a skin where lo < field < hi. Triangles are
// split on the contour, so stripes, seams and window cuts stay crisp at any grid density.
struct Zone {
    Field f;
    float lo, hi;
    Mat mat;
    PartId part = 0;
    float sink = 0; // Recess below the skin, closed by a wall around the cut
    Mat wall = 0;
};

struct SkinOptions {
    bool closed = true; // Wraps in u and encloses a volume, giving the outward direction
    bool flip = false;  // Winding of open sheets
    float offset = 0;
};

struct Rig {
    Mesh& mesh;
    PartId part;
    Mat4 frame{};
    Rig local(const Mat4& xf) const { return {mesh, part, frame * xf}; }
    Rig as(PartId id) const { return {mesh, id, frame}; }

    void box(Vec3 p, Vec3 size, Mat mat, float bevel = .004f) const {
        geom_ops::append_mesh(mesh, geom_ops::make_beveled_box(size * .5f, bevel, mat, part), frame * at(p));
    }
    void rod(Vec3 a, Vec3 b, float r0, float r1, Mat mat, int n = 14) const {
        auto f = Basis::from_normal(b - a);
        geom_ops::append_mesh(mesh, geom_ops::make_cylinder(r0, r1, length(b - a), n, 1, mat, part),
                              frame * Mat4::from_basis(f.tangent, f.bitangent, f.normal, a));
    }
    void rod(Vec3 a, Vec3 b, float r, Mat mat, int n = 14) const { rod(a, b, r, r, mat, n); }
    // Streamlined or round member. The section's long axis follows `up`.
    void tube(std::vector<Vec3> path, float half_thick, Mat mat, float half_chord = 0, Vec3 up = Z,
              float taper = 1, int n = 16, int steps = 5) const {
        if (half_chord <= 0) half_chord = half_thick;
        std::vector<Vec2> section;
        for (int i = 0; i < n; i++) {
            float a = kTwoPi * i / n;
            section.push_back({half_thick * std::cos(a), half_chord * std::sin(a)});
        }
        std::vector<SweepKnot> knots;
        for (size_t i = 0; i < path.size(); i++)
            knots.push_back({path[i], Vec2(lerpf(1, taper, float(i) / (path.size() - 1)))});
        SweepOptions o;
        o.up = up;
        o.steps_per_span = path.size() == 2 ? 1 : steps;
        o.cap_ends = true;
        o.material = mat;
        o.part = part;
        geom_ops::append_mesh(mesh, geom_ops::sweep_profile(section, knots, o), frame);
    }

    template <class F>
    void skin(int nu, int nv, F surface, Mat mat, const std::vector<Zone>& zones = {}, SkinOptions o = {}) const {
        const uint32_t row = nu + 1;
        std::vector<Sample> v;
        v.reserve(row * (nv + 1));
        for (int j = 0; j <= nv; j++)
            for (int i = 0; i <= nu; i++) v.push_back(surface(float(i) / nu, float(j) / nv));
        Vec3 middle{};
        for (auto& s : v) {
            middle += s.p / float(v.size());
            s.n = {};
        }
        std::vector<std::array<uint32_t, 3>> tris;
        tris.reserve(2 * nu * nv);
        float volume = 0;
        for (int j = 0; j < nv; j++)
            for (int i = 0; i < nu; i++) {
                uint32_t a = j * row + i, b = a + 1, d = a + row, c = d + 1;
                for (std::array<uint32_t, 3> t : {std::array{a, b, c}, std::array{a, c, d}}) {
                    Vec3 n = cross(v[t[1]].p - v[t[0]].p, v[t[2]].p - v[t[0]].p);
                    if (length_sq(n) < 1e-18f) continue;
                    for (auto k : t) v[k].n += n;
                    volume += dot(v[t[0]].p - middle, n);
                    tris.push_back(t);
                }
            }
        bool flip = o.closed ? volume < 0 : o.flip;
        auto merge = [&](auto index, int count) {
            Vec3 n{};
            for (int i = 0; i < count; i++) n += v[index(i)].n;
            for (int i = 0; i < count; i++) v[index(i)].n = n;
        };
        for (int j = 0; j <= nv; j++) {
            uint32_t a = j * row;
            if (length(v[a].p - v[a + nu].p) < 1e-5f && o.closed && length(v[a].p - v[a + nu / 2].p) > 1e-4f)
                merge([&](int i) { return a + i * nu; }, 2);
            if (length(v[a].p - v[a + nu / 2].p) < 1e-4f && length(v[a].p - v[a + nu / 4].p) < 1e-4f)
                merge([&](int i) { return a + i; }, row);
        }
        for (auto& s : v) {
            s.n = normalize(flip ? -s.n : s.n);
            s.p += s.n * o.offset;
        }
        if (flip)
            for (auto& t : tris) std::swap(t[1], t[2]);

        std::vector<float> value(zones.size() * v.size());
        for (size_t z = 0; z < zones.size(); z++)
            for (size_t i = 0; i < v.size(); i++) // Snap to 5 um so rounding cannot shave slivers off grid nodes
                value[z * v.size() + i] = std::round(clampf(zones[z].f(v[i]), -99, 99) * 2e5f) * 5e-6f;

        Mesh m;
        m.default_part = part;
        m.default_material = mat;
        std::vector<std::vector<uint32_t>> shared(zones.size() + 1);
        auto place = [&](const Sample& s, int tag) {
            m.positions.push_back(tag < 0 ? s.p : s.p - s.n * zones[tag].sink);
            m.normals.push_back(s.n);
            m.uvs.push_back(s.q);
            return uint32_t(m.positions.size() - 1);
        };
        auto emit = [&](uint32_t a, uint32_t b, uint32_t c, int tag) {
            m.indices.insert(m.indices.end(), {a, b, c});
            m.face_materials.push_back(tag < 0 ? mat : zones[tag].mat);
            m.face_parts.push_back(tag < 0 || !zones[tag].part ? part : zones[tag].part);
        };
        // Weld cut vertices per material so split triangles stay watertight and compact.
        std::unordered_map<uint64_t, uint32_t> welded;
        auto weld = [&](const Sample& s, int tag) {
            uint64_t key = tag + 2;
            for (float x : {s.p.x, s.p.y, s.p.z}) key = splitmix64(key ^ uint64_t(int64_t(std::lround(x * 4e4f))));
            auto [it, fresh] = welded.try_emplace(key, 0);
            if (fresh) it->second = place(s, tag);
            return it->second;
        };
        struct Piece {
            std::vector<Vec3> b;
            int tag;
        };
        for (auto& t : tris) {
            std::vector<Piece> pieces{{{X, Y, Z}, -1}};
            auto mix = [&](Vec3 b) {
                auto &p = v[t[0]], &q = v[t[1]], &r = v[t[2]];
                Sample s;
                s.p = p.p * b.x + q.p * b.y + r.p * b.z;
                s.n = normalize(p.n * b.x + q.n * b.y + r.n * b.z);
                s.q = p.q * b.x + q.q * b.y + r.q * b.z;
                return s;
            };
            for (size_t z = 0; z < zones.size(); z++) {
                auto& zone = zones[z];
                Vec3 f{value[z * v.size() + t[0]], value[z * v.size() + t[1]], value[z * v.size() + t[2]]};
                float lo = std::min({f.x, f.y, f.z}), hi = std::max({f.x, f.y, f.z});
                if (hi <= zone.lo || lo >= zone.hi) continue;
                if (lo >= zone.lo && hi <= zone.hi) {
                    for (auto& p : pieces) p.tag = z;
                    continue;
                }
                std::vector<Piece> next;
                for (auto& piece : pieces) {
                    auto cut = [&](const std::vector<Vec3>& poly, float level, float sign) {
                        std::array<std::vector<Vec3>, 2> out;
                        std::vector<Vec3> seam;
                        for (size_t i = 0; i < poly.size(); i++) {
                            Vec3 a = poly[i], b = poly[(i + 1) % poly.size()];
                            float fa = sign * (dot(a, f) - level), fb = sign * (dot(b, f) - level);
                            out[fa >= 0].push_back(a);
                            if ((fa < 0) != (fb < 0)) {
                                Vec3 c = lerp(a, b, fa / (fa - fb));
                                out[0].push_back(c);
                                out[1].push_back(c);
                                seam.push_back(c);
                            }
                        }
                        if (seam.size() == 2 && zone.sink > 0) {
                            Sample s[]{mix(seam[0]), mix(seam[1])};
                            Vec3 n = normalize(cross(s[1].p - s[0].p, s[0].n));
                            uint32_t base = m.positions.size();
                            for (int k = 0; k < 4; k++) {
                                auto& e = s[k & 1];
                                m.positions.push_back(e.p - e.n * (k > 1 ? zone.sink : 0));
                                m.normals.push_back(n);
                                m.uvs.push_back(e.q);
                            }
                            emit(base, base + 1, base + 3, -1);
                            emit(base, base + 3, base + 2, -1);
                            for (size_t k = 1; k <= 2; k++) {
                                m.face_materials[m.face_materials.size() - k] = zone.wall;
                                if (zone.part) m.face_parts[m.face_parts.size() - k] = zone.part;
                            }
                        }
                        return out;
                    };
                    auto upper = cut(piece.b, zone.hi, 1);
                    if (upper[1].size() > 2) next.push_back({upper[1], piece.tag});
                    if (upper[0].size() < 3) continue;
                    auto lower = cut(upper[0], zone.lo, -1);
                    if (lower[1].size() > 2) next.push_back({lower[1], piece.tag});
                    if (lower[0].size() > 2) next.push_back({lower[0], int(z)});
                }
                pieces = std::move(next);
            }
            bool whole = pieces.size() == 1 && pieces[0].b.size() == 3;
            for (auto& p : pieces) {
                if (p.tag >= 0 && zones[p.tag].mat == hole) continue;
                std::vector<uint32_t> id;
                if (whole) {
                    auto& map = shared[p.tag + 1];
                    if (map.empty()) map.assign(v.size(), ~0u);
                    for (auto k : t) {
                        if (map[k] == ~0u) map[k] = place(v[k], p.tag);
                        id.push_back(map[k]);
                    }
                } else {
                    for (auto b : p.b) id.push_back(weld(mix(b), p.tag));
                }
                for (size_t k = 2; k < id.size(); k++)
                    if (id[0] != id[k - 1] && id[k - 1] != id[k] && id[0] != id[k]) emit(id[0], id[k - 1], id[k], p.tag);
            }
        }
        geom_ops::append_mesh(mesh, m, frame);
    }

    // Revolved (axial, radius) profile about local +X; increasing axial faces outward. Folds sharper than 35 degrees keep hard edges.
    // `floor` flattens the section against a plane below the axle, bulging the sidewalls.
    void lathe(const std::vector<Vec2>& profile, Mat mat, int n = 48, float floor = 1e9f) const {
        auto point = [&](Vec2 k, float u) {
            float a = u * kTwoPi;
            Vec3 p{k.x, k.y * std::sin(a), k.y * std::cos(a)};
            if (floor < 1e8f) p.x *= 1 + .09f * bell((p.z + floor) / (.3f * floor));
            p.z = std::max(p.z, -floor);
            return p;
        };
        size_t begin = 0;
        for (size_t i = 1; i < profile.size(); i++) {
            bool last = i + 1 == profile.size();
            if (!last) {
                Vec2 a = profile[i] - profile[i - 1], b = profile[i + 1] - profile[i];
                if (dot(a, b) > .82f * length(a) * length(b)) continue;
            }
            int rows = i - begin;
            Mesh m;
            m.default_part = part;
            m.default_material = mat;
            for (int j = 0; j <= rows; j++)
                for (int k = 0; k <= n; k++) {
                    size_t at_row = begin + j;
                    Vec2 e = profile[std::min(at_row + 1, i)] - profile[at_row > begin ? at_row - 1 : begin];
                    float angle = kTwoPi * k / n;
                    m.positions.push_back(point(profile[at_row], float(k) / n));
                    m.normals.push_back(
                        normalize(Vec3{-e.y, e.x * std::sin(angle), e.x * std::cos(angle)}));
                    if (j == rows || k == n) continue;
                    uint32_t a = j * (n + 1) + k, b = a + 1, f = a + n + 1, c = f + 1;
                    m.indices.insert(m.indices.end(), {a, c, b, a, f, c});
                }
            geom_ops::append_mesh(mesh, m, frame);
            begin = i;
        }
    }
};

// Fuselage, pod or nacelle: superelliptic sections along X.
struct Ring {
    float x, w, top, bottom, mid, nt, nb;
};
struct Loft {
    Curve w, top, bottom, mid, nt, nb, station;
    float length = 0;
    explicit Loft(std::vector<Ring> r) {
        std::sort(r.begin(), r.end(), [](auto& a, auto& b) { return a.x < b.x; });
        auto pick = [&](float Ring::* f) {
            std::vector<Vec2> k;
            for (auto& s : r) k.push_back({s.x, s.*f});
            return Curve(std::move(k));
        };
        w = pick(&Ring::w), top = pick(&Ring::top), bottom = pick(&Ring::bottom);
        mid = pick(&Ring::mid), nt = pick(&Ring::nt), nb = pick(&Ring::nb);
        // Rows are spaced by travel along the hull so blunt ends keep their curvature.
        std::vector<Vec2> arc{{0, r.front().x}};
        float travel = 0, x0 = r.front().x;
        for (int i = 1; i <= 2000; i++) {
            float x = lerpf(r.front().x, r.back().x, i / 2000.f);
            travel += std::hypot(x - x0, w(x) - w(x0)) + std::abs(top(x) - top(x0)) * .4f +
                      std::abs(bottom(x) - bottom(x0)) * .4f;
            arc.push_back({travel, x});
            x0 = x;
        }
        for (auto& a : arc) a.x /= travel;
        station = Curve(std::move(arc));
        length = travel;
    }
    // Angle 0 is the crown, +pi/2 the +Y flank, +-pi the keel.
    Vec3 point(float x, float a) const {
        float s = std::sin(a), c = std::cos(a), z0 = mid(x);
        float h = std::max(1e-5f, c > 0 ? top(x) - z0 : z0 - bottom(x));
        float n = lerpf(nb(x), nt(x), smoothstep(-.35f, .35f, c)), half = std::max(1e-5f, w(x));
        float r = std::pow(std::pow(std::abs(s) / half, n) + std::pow(std::abs(c) / h, n), -1 / n);
        return {x, r * s, z0 + r * c};
    }
    Sample operator()(float u, float v) const {
        float x = station(v), a = (2 * u - 1) * kPi;
        return {point(x, a), {}, {x, a}};
    }
    // Skin point on the +Y flank at a given height.
    Vec3 flank(float x, float z) const {
        float lo = 0, hi = kPi;
        for (int i = 0; i < 26; i++) {
            float a = .5f * (lo + hi);
            (point(x, a).z > z ? lo : hi) = a;
        }
        return point(x, lo);
    }
    // Flank point on either side, lifted clear of the facets for decals.
    Vec3 decal(float x, float z, float side) const {
        Vec3 p = flank(x, z), out = normalize(Vec3{0, p.y, p.z - mid(x)});
        p += out * .0035f;
        p.y *= side;
        return p;
    }
    Vec3 crown(float x, float y) const {
        float lo = 0, hi = kHalfPi;
        for (int i = 0; i < 26; i++) {
            float a = .5f * (lo + hi);
            (point(x, a).y < std::abs(y) ? lo : hi) = a;
        }
        Vec3 p = point(x, lo);
        p.y = std::copysign(p.y, y);
        return p;
    }
};

// Wing, tail or blade: NACA four digit sections stacked along local +Y, leading edge toward +X.
struct Section {
    float y, x, z, chord, thick, camber = 0, twist = 0;
};
struct Foil {
    Curve x, z, chord, thick, camber, twist;
    float root, tip, round;
    float edge = .004f; // Trailing edge thickness as a fraction of chord
    Foil(std::vector<Section> s, float round_tip, bool straight = true) : root(s.front().y), tip(s.back().y), round(round_tip) {
        auto pick = [&](float Section::* f) {
            std::vector<Vec2> k;
            for (auto& a : s) k.push_back({a.y, a.*f});
            return Curve(std::move(k), straight);
        };
        x = pick(&Section::x), z = pick(&Section::z), chord = pick(&Section::chord);
        thick = pick(&Section::thick), camber = pick(&Section::camber), twist = pick(&Section::twist);
    }
    Sample point(float c, float y, float s) const {
        float k = round > 0 ? saturate((tip - y) / round) : 1, shrink = std::sqrt(std::max(0.f, 1 - sq(1 - k)));
        float full = chord(y), t = thick(y) * (round > 0 ? std::max(.02f, shrink) : 1), m = camber(y);
        float l = full * (round > 0 ? .8f + .2f * shrink : 1);
        float yt = 5 * t *
                       (.2969f * std::sqrt(c) - .126f * c - .3516f * c * c + .2843f * c * c * c -
                        .1036f * c * c * c * c) + edge * c;
        float yc = c < .4f ? m / .16f * (.8f * c - c * c) : m / .36f * (.2f + .8f * c - c * c);
        float px = (.25f - c) * l, pz = (yc + s * yt) * l, w = twist(y);
        Vec3 p{x(y) - .25f * full + px * std::cos(w) - pz * std::sin(w), y,
               z(y) + px * std::sin(w) + pz * std::cos(w)};
        return {p, {}, {c, y}, s};
    }
    Sample operator()(float u, float v) const {
        float s = u < .5f ? 1 : -1, t = std::abs(2 * u - 1);
        float c = sq(t) * (1.6f - .6f * t); // Crowd points round the nose radius
        float y = lerpf(root, tip, v);
        if (round > 0) {
            float cap = .22f;
            y = v < 1 - cap ? lerpf(root, tip - round, v / (1 - cap))
                            : tip - round * (1 - std::sin(kHalfPi * (v - 1 + cap) / cap));
        }
        return point(c, y, s);
    }
};

// Chamfered block capitals as polylines in a .6 x 1 cell.
std::vector<std::vector<Vec2>> glyph(char c) {
    constexpr float w = .6f, k = .15f;
    std::vector<Vec2> loop{{k, 0}, {w - k, 0}, {w, k}, {w, 1 - k}, {w - k, 1}, {k, 1}, {0, 1 - k}, {0, k}, {k, 0}};
    switch (c) {
    case '0': case 'O': return {loop};
    case '1': return {{{.12f, .82f}, {.3f, 1}, {.3f, 0}}};
    case '2': return {{{0, 1 - k}, {k, 1}, {w - k, 1}, {w, 1 - k}, {w, .62f}, {0, .1f}, {0, 0}, {w, 0}}};
    case '3': return {{{0, 1}, {w, 1}, {.28f, .58f}, {w - k, .58f}, {w, .43f}, {w, k}, {w - k, 0}, {k, 0}, {0, k}}};
    case '4': return {{{.44f, 0}, {.44f, 1}, {0, .3f}, {w, .3f}}};
    case '5': return {{{w, 1}, {0, 1}, {0, .58f}, {w - k, .58f}, {w, .43f}, {w, k}, {w - k, 0}, {0, 0}}};
    case '6': return {{{w, 1}, {k, 1}, {0, 1 - k}, {0, k}, {k, 0}, {w - k, 0}, {w, k}, {w, .4f}, {w - k, .55f}, {0, .55f}}};
    case '7': return {{{0, 1}, {w, 1}, {.18f, 0}}};
    case '8': return {loop, {{0, .54f}, {w, .54f}}};
    case '9': return {{{0, 0}, {w - k, 0}, {w, k}, {w, 1 - k}, {w - k, 1}, {k, 1}, {0, 1 - k}, {0, .6f}, {k, .45f}, {w, .45f}}};
    case 'A': return {{{0, 0}, {0, .8f}, {.18f, 1}, {.42f, 1}, {w, .8f}, {w, 0}}, {{0, .42f}, {w, .42f}}};
    case 'B': return {{{0, 0}, {0, 1}, {w - k, 1}, {w, 1 - k}, {w, .67f}, {w - k, .54f}, {w, .4f}, {w, k}, {w - k, 0}, {0, 0}}, {{0, .54f}, {w - k, .54f}}};
    case 'C': return {{{w, .8f}, {w, 1 - k}, {w - k, 1}, {k, 1}, {0, 1 - k}, {0, k}, {k, 0}, {w - k, 0}, {w, k}, {w, .2f}}};
    case 'E': return {{{w, 1}, {0, 1}, {0, 0}, {w, 0}}, {{0, .53f}, {.46f, .53f}}};
    case 'F': return {{{w, 1}, {0, 1}, {0, 0}}, {{0, .53f}, {.46f, .53f}}};
    case 'H': return {{{0, 0}, {0, 1}}, {{w, 0}, {w, 1}}, {{0, .52f}, {w, .52f}}};
    case 'I': return {{{.3f, 0}, {.3f, 1}}};
    case 'K': return {{{0, 0}, {0, 1}}, {{w, 1}, {0, .45f}}, {{.2f, .6f}, {w, 0}}};
    case 'L': return {{{0, 1}, {0, 0}, {w, 0}}};
    case 'N': return {{{0, 0}, {0, 1}, {w, 0}, {w, 1}}};
    case 'P': return {{{0, 0}, {0, 1}, {w - k, 1}, {w, 1 - k}, {w, .6f}, {w - k, .45f}, {0, .45f}}};
    case 'R': return {{{0, 0}, {0, 1}, {w - k, 1}, {w, 1 - k}, {w, .62f}, {w - k, .48f}, {0, .48f}}, {{.3f, .48f}, {w, 0}}};
    case 'S': return {{{w, .8f}, {w, 1 - k}, {w - k, 1}, {k, 1}, {0, 1 - k}, {0, .68f}, {k, .54f}, {w - k, .54f}, {w, .4f}, {w, k}, {w - k, 0}, {k, 0}, {0, k}, {0, .2f}}};
    case 'T': return {{{0, 1}, {w, 1}}, {{.3f, 1}, {.3f, 0}}};
    case 'U': return {{{0, 1}, {0, k}, {k, 0}, {w - k, 0}, {w, k}, {w, 1}}};
    case 'W': return {{{0, 1}, {.12f, 0}, {.3f, .6f}, {.48f, 0}, {w, 1}}};
    case 'X': return {{{0, 0}, {w, 1}}, {{0, 1}, {w, 0}}};
    default: return {};
    }
}

// Vinyl lettering draped on any surface: `drape` maps (advance, height) in metres to a skin point.
template <class F>
void lettering(const Rig& r, const std::string& text, float height, float stroke, Mat mat, F drape) {
    float advance = 0;
    for (char c : text) {
        float bearing = c == 'I' ? .22f * height : c == '1' ? .06f * height : 0;
        for (auto& line : glyph(c)) {
            bool loop = length(line.front() - line.back()) < 1e-4f;
            size_t n = line.size();
            auto mitre = [&](size_t i) {
                auto dir = [&](size_t a, size_t b) {
                    Vec2 d = line[b] - line[a];
                    return d / sierra::length(d);
                };
                Vec2 in = i ? dir(i - 1, i) : loop ? dir(n - 2, n - 1) : dir(0, 1);
                Vec2 out = i + 1 < n ? dir(i, i + 1) : loop ? dir(0, 1) : in;
                Vec2 a{-in.y, in.x}, b{-out.y, out.x}, m = a + b;
                m = m / std::max(1e-3f, sierra::length(m));
                return m * std::min(1.8f, 1 / std::max(.2f, dot(m, a)));
            };
            for (size_t i = 0; i + 1 < n; i++) {
                Vec2 m0 = mitre(i), m1 = mitre(i + 1);
                r.skin(2, 6,
                       [&](float u, float v) {
                           Vec2 k = line[i] * (1 - v) + line[i + 1] * v;
                           Vec2 m = m0 * (1 - v) + m1 * v;
                           Vec2 q = k * height + m * ((u - .5f) * stroke);
                           return Sample{drape(advance + q.x - bearing, q.y), {}, q};
                       },
                       mat, {}, {.closed = false});
            }
        }
        advance += height * (c == 'I' ? .4f : c == '1' ? .56f : .84f);
    }
}

Field band_x(Outline o) {
    return [o](const Sample& s) { return o(s.p.x, s.p.z); };
}

struct Airframe {
    AssetGeometry& asset;
    Seed seed;
    const EnvState& env;
    const AssetParams& params;
    Mat4 park; // Aircraft axes (nose +X, port +Y) to apron axes
    float wear = saturate(env.weathering), wet = saturate(env.moisture), burn = saturate(env.burn_severity);
    float age = saturate(env.age);
    PartId body = asset.register_part("Painted airframe skin", "vehicle.body");
    PartId trim = asset.register_part("Seals, seams and fittings", "vehicle.trim");
    PartId window = asset.register_part("Acrylic glazing", "vehicle.glass");
    PartId cabin = asset.register_part("Crew and cabin interior", "vehicle.interior");
    PartId lift = asset.register_part("Lifting and control surfaces", "vehicle.wing");
    PartId power = asset.register_part("Powerplant and propulsor", "vehicle.engine");
    PartId gear = asset.register_part("Landing gear", "vehicle.landing_gear");
    PartId tyre = asset.register_part("Tires", "vehicle.tire");
    PartId lamp = asset.register_part("Navigation and landing lights", "vehicle.lamp");
    PartId ground = asset.register_part("Apron pavement and markings", "ground.pavement");
    std::vector<std::pair<Vec3, Vec3>> rivets{};

    Rig group(const char* name, PartId part, bool aircraft = true) {
        if (asset.meshes.capacity() < 64) asset.meshes.reserve(64); // Rigs hold references into this array
        auto& m = asset.meshes.emplace_back();
        m.name = name;
        return {m, part, aircraft ? park : Mat4{}};
    }
    Mat finish(const char* name, Vec3 rgb, float nir, float rough, float metal = 0, float coat = 0) {
        auto m = asset.custom_materials.get(mat_id(metal > 0 ? B::GalvanizedSteel : B::DarkInterior));
        m.name = asset.asset_name + "/" + name;
        m.micro_detail = MicroDetailType::None;
        rgb = lerp(rgb, {.021f, .018f, .016f}, .9f * burn);
        m.reflectance = Spectrum12::from_rgb_and_nir(rgb, lerpf(nir, .03f, .9f * burn));
        m.weathering_tint = lerp(rgb * .6f, {.13f, .11f, .085f}, .5f);
        m.roughness = lerpf(rough, .9f, burn);
        m.roughness_variation = .05f;
        m.moisture_darkening = .1f;
        m.metallic = metal * (1 - burn);
        m.anisotropy = 0;
        m.coat_weight = coat * (1 - burn);
        m.coat_roughness = .09f;
        m.thermal_emissivity = metal > .5f ? .3f : .91f;
        return asset.custom_materials.register_material(m);
    }
    // Two-part polyurethane topcoat: chalks and dulls with exposure.
    Mat enamel(const char* name, Vec3 rgb, float nir, float gloss = 1) {
        float chalk = .5f * wear + .3f * age;
        Vec3 faded = lerp(rgb, Vec3(luminance(rgb)) * .9f + Vec3(.02f), .16f * chalk);
        Mat id = finish(name, faded, nir, lerpf(.62f, .3f, gloss) + .1f * chalk - .05f * wet, 0,
                        gloss * (.85f - .35f * chalk));
        auto m = asset.custom_materials.get(id);
        m.coat_roughness = .06f + .12f * chalk;
        m.weathering_tint = lerp(rgb * .5f, {.12f, .095f, .066f}, .62f);
        asset.custom_materials.set_material(m);
        return id;
    }
    Mat acrylic(const char* name, Vec3 tint) {
        auto m = asset.custom_materials.get(mat_id(B::ArchitecturalGlass));
        m.name = asset.asset_name + "/" + name;
        m.ior = 1.49f;
        m.transmittance = Spectrum12::from_rgb_and_nir(tint * (1 - .8f * burn), .9f * tint.y);
        m.density_kg_m3 = 1190;
        return asset.custom_materials.register_material(m);
    }
    Mat marking(const char* name, Vec3 rgb, float nir) { // The shader scuffs these named binders
        auto m = asset.custom_materials.get(mat_id(B::AsphaltWeathered));
        m.name = name;
        m.micro_detail = MicroDetailType::None;
        m.reflectance = Spectrum12::from_rgb_and_nir(rgb, nir);
        m.weathering_tint = {.075f, .07f, .062f};
        m.roughness = .72f;
        return asset.custom_materials.register_material(m);
    }

    Mat black = finish("cavity_black", {.006f, .006f, .006f}, .012f, .93f);
    Mat seam = finish("panel_gap", {.028f, .027f, .025f}, .04f, .8f);
    Mat rubber = finish("tire_rubber", {.021f, .02f, .019f}, .036f, .82f);
    Mat seal = finish("window_seal", {.03f, .03f, .031f}, .04f, .55f);
    Mat steel = finish("zinc_steel", {.34f, .345f, .35f}, .38f, .38f, .85f);
    Mat alloy = finish("machined_aluminum", {.6f, .61f, .62f}, .66f, .24f, .95f);
    Mat chrome = finish("oleo_chrome", {.62f, .63f, .65f}, .66f, .1f, .98f);
    Mat exhaust = finish("heat_tinted_exhaust", {.12f, .09f, .068f}, .16f, .52f, .7f);
    Mat red_lens = finish("red_nav_lens", {.42f, .008f, .007f}, .34f, .12f, 0, .9f);
    Mat green_lens = finish("green_nav_lens", {.008f, .23f, .07f}, .1f, .12f, 0, .9f);
    Mat clear_lens = finish("clear_lens", {.55f, .57f, .58f}, .58f, .1f, .5f, .9f);

    std::string registration(const char* suffixes) {
        Rng rng(seed.child("registration"));
        std::string s = "N";
        s += char('1' + rng.range_int(0, 8));
        s += char('0' + rng.range_int(0, 9));
        s += char('0' + rng.range_int(0, 9));
        std::string letters = suffixes;
        s += letters[rng.range_int(0, int(letters.size()) - 1)];
        s += letters[rng.range_int(0, int(letters.size()) - 1)];
        return params.get_string("registration", s);
    }

    // Tire, split rim, disc brake. The axle is aircraft Y; `out` is the exposed hub side.
    void wheel(Rig r, Vec3 hub, float radius, float width, float rim, float out, Mat hubs) {
        auto w = r.local(at(hub) * Mat4::rotation_z(out > 0 ? kHalfPi : -kHalfPi));
        float h = width * .5f, load = hub.z;
        std::vector<Vec2> tire{{-.7f * h, rim}, {-.86f * h, rim + .1f * (radius - rim)}};
        for (int i = 0; i <= 6; i++) {
            float a = kPi * (.04f + .30f * i / 6.f);
            tire.push_back({-h * std::cos(a) * 1.02f, lerpf(rim, radius, .42f + .56f * std::sin(a))});
        }
        for (float g : {-.34f, -.12f, .12f, .34f}) { // Ribbed aviation tread
            float c = radius - .02f * radius * sq(g / .5f);
            tire.push_back({(g - .035f) * h, c});
            tire.push_back({(g - .03f) * h, c - .03f * radius});
            tire.push_back({(g + .03f) * h, c - .03f * radius});
            tire.push_back({(g + .035f) * h, c});
        }
        for (int i = 6; i >= 0; i--) {
            float a = kPi * (.04f + .30f * i / 6.f);
            tire.push_back({h * std::cos(a) * 1.02f, lerpf(rim, radius, .42f + .56f * std::sin(a))});
        }
        tire.push_back({.86f * h, rim + .1f * (radius - rim)});
        tire.push_back({.7f * h, rim});
        w.as(tyre).lathe(tire, rubber, 72, load);
        w.lathe({{-.72f * h, rim}, {.5f * h, rim * .98f}, {.74f * h, rim * 1.05f}, {.76f * h, rim * .98f},
                 {.66f * h, rim * .9f}, {.3f * h, rim * .8f}, {.36f * h, rim * .42f}, {.62f * h, rim * .36f},
                 {.7f * h, rim * .3f}, {.72f * h, 0}},
                hubs, 40);
        w.lathe({{-.75f * h, 0}, {-.74f * h, rim * .82f}, {-.62f * h, rim * .84f}, {-.6f * h, 0}}, steel, 40);
        for (int i = 0; i < 6; i++) {
            float a = kTwoPi * i / 6 + .3f;
            Vec3 p{.3f * h, rim * .6f * std::sin(a), rim * .6f * std::cos(a)};
            w.rod(p, p + X * (.12f * h), rim * .055f, steel, 6);
        }
    }

    // Blades sweep about aircraft +X. Pitch runs from coarse at the shank to fine at the tip.
    void propeller(Rig r, Vec3 hub, float radius, int blades, float phase, float chord, Mat face, Mat back, Mat tip,
                   float hand = 1) {
        float k = radius;
        Foil blade({{.07f * k, .012f * k, 0, .05f * k, .6f, 0, 1.0f},
                    {.16f * k, .015f * k, 0, .62f * chord, .3f, .02f, .88f},
                    {.34f * k, .02f * k, 0, .97f * chord, .15f, .04f, .62f},
                    {.6f * k, .02f * k, 0, chord, .1f, .045f, .42f},
                    {.85f * k, .012f * k, 0, .84f * chord, .075f, .04f, .32f},
                    {k, 0, 0, .56f * chord, .06f, .03f, .27f}},
                   .05f * k, false);
        std::vector<Zone> paint{{[](const Sample& s) { return -s.s; }, 0, 2, back}};
        paint.push_back({[=](const Sample& s) { return k - s.q.y; }, open_end, .1f * k, tip});
        paint.push_back({[=](const Sample& s) { // Abrasion-polished leading edge
                             return s.q.x - .035f - .03f * gradient_noise(s.p * 31);
                         },
                         open_end, 0, alloy});
        for (int i = 0; i < blades; i++) {
            float a = phase + kTwoPi * i / blades;
            Vec3 radial{0, std::cos(a), std::sin(a)}, tangent = cross(radial, X) * -hand;
            r.local(Mat4::from_basis(tangent, radial, X, hub)).skin(44, 52, blade, face, paint);
        }
    }

    // Pavement patch under and around the aircraft with inlaid markings.
    void apron(Mat surface, float margin, std::vector<Zone> marks, const char* name, float slab = 0,
               B shoulder = B::AsphaltWeathered) {
        AABB box;
        for (auto& m : asset.meshes) box.expand(geom_ops::compute_mesh_bounds(m));
        for (auto& g : asset.instances)
            for (auto& m : asset.prototypes[g.prototype_index].meshes)
                for (auto& xf : g.transforms) box.expand(geom_ops::compute_mesh_bounds(m).transformed(xf));
        Vec3 lo = box.min - Vec3(margin), hi = box.max + Vec3(margin);
        Mat4 inv = park.inverse_affine();
        for (auto& m : marks) {
            Field f = m.f;
            m.f = [f, inv](const Sample& s) { // Markings are laid out in aircraft axes
                Sample q = s;
                q.p = inv.transform_point(s.p);
                return f(q);
            };
        }
        if (slab > 0) { // Sawn joints divide the pour into whole panels, running under the paint
            Mat sealant = finish("joint_sealant", {.035f, .034f, .032f}, .05f, .75f);
            for (int axis : {0, 1}) {
                float span = hi[axis] - lo[axis];
                int n = std::lround(span / slab);
                for (int i = 1; i < n; i++) {
                    float at = lo[axis] + span * i / n;
                    marks.insert(marks.begin(), {[=](const Sample& s) { return s.p[axis] - at; }, -.0075f, .0075f, sealant, ground});
                }
            }
        }
        float cell = std::max(.075f, max_component(hi - lo) / 170);
        int nx = std::ceil((hi.x - lo.x) / cell), ny = std::ceil((hi.y - lo.y) / cell);
        auto a = group(name, ground, false);
        a.skin(nx, ny,
               [&](float u, float v) {
                   Vec3 p{lerpf(lo.x, hi.x, u), lerpf(lo.y, hi.y, v), 0};
                   return Sample{p, {}, {p.x, 0}};
               },
               surface, marks, {.closed = false});
        litter(lo, hi);
        CutoutVolume pad;
        pad.center = {.5f * (lo.x + hi.x), .5f * (lo.y + hi.y), 0};
        pad.half_extents = {.5f * (hi.x - lo.x) + 9, .5f * (hi.y - lo.y) + 9, .3f};
        pad.target_z = -.008f;
        pad.blend_width = 5;
        pad.surface_material = mat_id(shoulder);
        asset.cutouts.push_back(pad);
        auto& hint = asset.terrain_hint;
        hint.ground_material = mat_id(B::MossLichen);
        hint.accent_material = mat_id(shoulder);
        hint.accent_radius = 0;
        hint.slope_deg = 0;
        hint.relief_amplitude = .12f;
        hint.scatter_grass = false;
        hint.patch_radius = std::max(28.f, .5f * max_component(box.extent()) + 16);
    }

    // Windthrown and autumn leaf litter lying on the pavement.
    void litter(Vec3 lo, Vec3 hi) {
        float fall = bell((env.season - .78f) / .11f) * (1 - saturate(env.snow_load));
        int count = int((hi.x - lo.x) * (hi.y - lo.y) * (1.1f * fall + 2.4f * saturate(env.wind_damage)));
        if (count < 8) return;
        Prototype leaf;
        leaf.name = "Fallen leaf";
        Rig r{leaf.meshes.emplace_back(), ground};
        r.skin(2, 6,
               [](float u, float v) {
                   float w = .024f * std::pow(std::sin(kPi * (.04f + .93f * v)), .8f), y = 2 * u - 1;
                   return Sample{{.075f * (v - .5f), w * y, .003f + .008f * std::abs(y) + .006f * sq(2 * v - 1)}, {}, {}};
               },
               finish("dry_leaf", {.16f, .082f, .026f}, .4f, .8f), {}, {.closed = false, .flip = true});
        InstanceGroup g;
        g.prototype_index = asset.add_prototype(std::move(leaf));
        for (int i = 0; i < count; i++) {
            Rng rng(seed.child("leaf", i));
            float x = rng.range(lo.x, hi.x), y = rng.range(lo.y, hi.y), yaw = rng.range(0, kTwoPi), size = rng.range(.6f, 1.3f);
            InstanceState st;
            st.tint_scale = Vec3(rng.range(.55f, 1.35f));
            g.add(at({x, y, .001f}) * Mat4::rotation_z(yaw) * Mat4::scale(size), st);
        }
        asset.instances.push_back(std::move(g));
    }

    void chock(Rig r, Vec3 p, float yaw, Mat paint) {
        auto c = r.local(at(p) * Mat4::rotation_z(yaw));
        for (float s : sides)
            c.tube({{s * .17f, -.14f, .045f}, {s * .17f, .14f, .045f}}, .058f, paint, .05f, Z, 1, 3);
        c.tube({{-.17f, .12f, .03f}, {0, .17f, .012f}, {.17f, .12f, .03f}}, .006f, seal);
    }

    void rivet(const std::vector<Vec3>& path, Vec3 out, float pitch) {
        for (size_t i = 1; i < path.size(); i++) {
            float l = length(path[i] - path[i - 1]);
            int n = std::max(1, int(l / pitch));
            for (int k = 0; k < n; k++) rivets.push_back({lerp(path[i - 1], path[i], float(k) / n), out});
        }
    }

    // `soil(p, n, attrs)` receives aircraft-frame positions.
    template <class F> void finalize(double mass, Mat rivet_mat, F soil) {
        if (!rivets.empty()) {
            Prototype head;
            head.name = "Brazier rivet head";
            Mesh& m = head.meshes.emplace_back();
            Rig{m, body, Mat4::rotation_y(-kHalfPi)}.lathe({{0, .0032f}, {.0006f, .0027f}, {.0011f, 0}}, rivet_mat, 7);
            InstanceGroup g;
            g.prototype_index = asset.add_prototype(std::move(head));
            for (auto& [p, n] : rivets) {
                auto b = Basis::from_normal(n);
                g.add(park * Mat4::from_basis(b.tangent, b.bitangent, b.normal, p));
            }
            asset.instances.push_back(std::move(g));
        }
        Mat4 inv = park.inverse_affine();
        geom_ops::populate_surface_attrs(asset, {.compute_curvature = false, .ao_samples = 16});
        Vec3 shift = Rng(seed.child("grime")).unit_sphere() * 23;
        for (auto& m : asset.meshes)
            for (size_t i = 0; i < m.positions.size(); i++) {
                Vec3 p = inv.transform_point(m.positions[i]), n = inv.transform_vector(m.normals[i]);
                auto& t = m.attrs[i];
                float blotch = gradient_noise(p * 1.7f + shift) + .5f * gradient_noise(p * 9 + shift);
                if (m.positions[i].z < .001f && n.z > .9f) {
                    t.color_jitter = .42f * blotch + .55f * gradient_noise(p * 23) + .35f * gradient_noise(p * 6.3f + shift);
                    t.sky_exposure = 1; // Swept pavement: no moss in the aircraft's own shade
                    t.ao = std::max(t.ao, .8f);
                    t.height_above_ground = 1; // Drained pavement stays free of the damp-soil wicking term
                } else {
                    t.color_jitter = .18f * blotch * (.4f + wear);
                    t.wear = wear * .12f * saturate(.6f + blotch);
                    t.height_above_ground = std::max(t.height_above_ground, .45f);
                }
                soil(p, n, t);
                t.wear = saturate(t.wear);
                t.color_jitter = clampf(t.color_jitter, -1, 1);
            }
        for (auto& m : asset.meshes) {
            m.positions.shrink_to_fit(), m.normals.shrink_to_fit(), m.tangents.shrink_to_fit();
            m.uvs.shrink_to_fit(), m.attrs.shrink_to_fit(), m.indices.shrink_to_fit();
            m.face_materials.shrink_to_fit(), m.face_parts.shrink_to_fit();
        }
        asset.bounds = geom_ops::compute_asset_bounds(asset);
        asset.estimated_mass_kg = mass;
    }
};

struct RotorSpec {
    Vec3 hub;
    float radius, root, chord, droop;
    int blades;
    float phase;
};
// Parked main rotor turning anticlockwise from above. Blades sag with span under their own weight.
void rotor_blades(const Rig& r, const RotorSpec& k, Mat skin, Mat cap, Mat band, Mat strip, PartId fittings, Mat metal) {
    float R = k.radius, c = k.chord;
    auto sag = [&](float y) { return -k.droop * std::pow(y / R, 2.1f); };
    std::vector<Section> s;
    auto add = [&](float y, float x, float chord, float thick, float camber, float twist) {
        s.push_back({y, x, sag(y), chord, thick, camber, twist});
    };
    add(k.root, .11f * c, .42f * c, .3f, 0, .16f); // Forged cuff
    add(k.root + .1f * R, .13f * c, .5f * c, .22f, 0, .16f);
    add(k.root + .15f * R, .25f * c, c, .125f, .012f, .15f);
    for (float t : {.4f, .5f, .6f, .7f, .8f, .87f, .94f}) add(t * R, .25f * c, c, .115f, .012f, .15f - .16f * t);
    add(R, .06f * c, .6f * c, .08f, .008f, -.01f); // Swept tip
    Foil blade(std::move(s), .04f * c);
    std::vector<Zone> z{{[=](const Sample& p) { return p.q.y - .955f * R; }, 0, 9, cap},
                        {[=](const Sample& p) { return p.q.y - .885f * R; }, 0, .035f * R, band},
                        {[](const Sample& p) { return p.q.x - .05f - .012f * gradient_noise(p.p * 9); }, open_end, 0, strip},
                        {[=, &blade](const Sample& p) { // Trim tabs outboard
                             return std::max((.93f - p.q.x) * blade.chord(p.q.y), std::abs(p.q.y - .74f * R) - .06f * R);
                         }, open_end, 0, strip}};
    for (int i = 0; i < k.blades; i++) {
        float a = k.phase + kTwoPi * i / k.blades;
        Vec3 radial{std::cos(a), std::sin(a), 0};
        auto b = r.local(Mat4::from_basis(cross(Z, radial), radial, Z, k.hub));
        b.skin(44, 130, blade, skin, z);
        auto f = b.as(fittings);
        for (float y : {k.root + .015f * R, k.root + .05f * R}) // Blade retention bolts
            for (float x : {-.05f, .05f}) {
                Vec3 p{x * c * 1.6f, y, sag(y) - .09f * c};
                f.rod(p, p + Z * (.2f * c), .035f * c, metal, 8);
            }
    }
}

// Stations in metres aft of the nose; the datum is the main rotor mast.
constexpr float datum = 6.6f;
float fs(float station) { return datum - station; }

struct Skycrane : Airframe {
    std::string scheme = params.get_string("livery", "red");
    Mat red = enamel("high_visibility_red", scheme == "orange" ? Vec3{.5f, .1f, .012f} : Vec3{.4f, .021f, .012f}, .5f);
    Mat white = enamel("fleet_white", {.655f, .65f, .63f}, .69f);
    Mat navy = enamel("stripe_black", {.016f, .017f, .02f}, .03f);
    Mat gel = enamel("fibreglass_gelcoat", {.6f, .59f, .56f}, .63f, .6f);
    Mat glass = acrylic("cockpit_acrylic", {.8f, .86f, .845f});
    Mat antiglare = finish("antiglare_black", {.014f, .014f, .014f}, .022f, .72f);
    Mat dark = finish("graphite_equipment", {.045f, .047f, .05f}, .065f, .5f);
    Mat grey = finish("gearbox_grey", {.21f, .215f, .21f}, .25f, .45f, 0, .15f);
    Mat primer = finish("zinc_chromate", {.16f, .19f, .07f}, .28f, .6f);
    Mat casing = finish("turbine_casing", {.3f, .28f, .25f}, .34f, .42f, .8f);
    Mat titanium = finish("titanium_shroud", {.24f, .22f, .2f}, .27f, .4f, .85f);
    Mat soot = finish("sooted_exhaust", {.03f, .026f, .022f}, .05f, .7f, .3f);
    Mat blade_skin = finish("rotor_blade_black", {.034f, .035f, .037f}, .05f, .6f);
    Mat erosion = finish("erosion_strip", {.42f, .42f, .42f}, .45f, .36f, .8f);
    Mat blade_white = finish("rotor_tip_white", {.56f, .55f, .52f}, .57f, .5f);
    Mat blade_yellow = finish("rotor_band_yellow", {.5f, .27f, .018f}, .53f, .5f);
    Mat liner = finish("cabin_liner", {.12f, .125f, .12f}, .16f, .82f);
    Mat fabric = finish("seat_fabric", {.05f, .046f, .04f}, .2f, .9f);
    Mat harness = finish("harness_webbing", {.15f, .026f, .018f}, .3f, .85f);
    Mat screen = finish("display_glass", {.008f, .012f, .016f}, .012f, .08f, 0, .9f);
    Mat hose = finish("snorkel_hose", {.032f, .034f, .036f}, .05f, .6f);
    Mat hubs = finish("wheel_enamel", {.5f, .5f, .48f}, .54f, .45f, 0, .2f);

    Loft pod{{
        {fs(0), .001f, 2.42f, 2.4f, 2.41f, 2, 2},
        {fs(.03f), .24f, 2.6f, 2.2f, 2.41f, 2, 2},
        {fs(.2f), .56f, 2.86f, 1.93f, 2.41f, 2.2f, 2.2f},
        {fs(.55f), .83f, 3.22f, 1.74f, 2.45f, 2.5f, 2.6f},
        {fs(1.0f), .97f, 3.6f, 1.63f, 2.55f, 2.8f, 3},
        {fs(1.5f), 1.02f, 3.84f, 1.58f, 2.65f, 3.2f, 3.5f},
        {fs(2.2f), 1.03f, 3.92f, 1.57f, 2.7f, 3.5f, 3.8f},
        {fs(3.1f), 1.02f, 3.92f, 1.6f, 2.7f, 3.5f, 3.8f},
        {fs(3.55f), .97f, 3.9f, 1.78f, 2.8f, 3.4f, 3.5f},
        {fs(3.85f), .84f, 3.85f, 2.12f, 2.95f, 3.2f, 3.2f},
        {fs(3.94f), .7f, 3.8f, 2.35f, 3.05f, 3, 3},
        {fs(3.96f), .001f, 3.11f, 3.09f, 3.1f, 2, 2},
    }};
    Loft spine{{
        {fs(2.7f), .001f, 3.56f, 3.54f, 3.55f, 2, 2},
        {fs(2.8f), .4f, 3.95f, 3.3f, 3.55f, 3, 3},
        {fs(3.3f), .7f, 4.12f, 3.08f, 3.55f, 4, 4},
        {fs(4.4f), .82f, 4.2f, 2.96f, 3.55f, 4.5f, 5},
        {fs(8.2f), .82f, 4.2f, 2.96f, 3.55f, 4.5f, 5},
        {fs(9.6f), .68f, 4.14f, 3.04f, 3.58f, 4, 4.5f},
        {fs(11.6f), .52f, 4.04f, 3.17f, 3.6f, 3.6f, 4},
        {fs(13.6f), .42f, 4.02f, 3.3f, 3.66f, 3.4f, 3.6f},
        {fs(15.2f), .35f, 4.12f, 3.44f, 3.78f, 3.2f, 3.2f},
        {fs(16.1f), .26f, 4.3f, 3.7f, 4.0f, 2.8f, 2.8f},
        {fs(16.5f), .12f, 4.3f, 3.95f, 4.12f, 2.2f, 2.2f},
        {fs(16.58f), .002f, 4.14f, 4.12f, 4.13f, 2, 2},
    }};
    Loft tank{{
        {fs(4.25f), .001f, 1.96f, 1.94f, 1.95f, 2, 2},
        {fs(4.27f), .55f, 2.45f, 1.45f, 1.95f, 2.6f, 2.6f},
        {fs(4.42f), .92f, 2.72f, 1.12f, 1.95f, 3, 3},
        {fs(4.8f), 1.14f, 2.9f, .94f, 1.95f, 3.8f, 3.4f},
        {fs(5.4f), 1.2f, 2.94f, .9f, 1.95f, 4.5f, 3.6f},
        {fs(8.1f), 1.2f, 2.94f, .9f, 1.95f, 4.5f, 3.6f},
        {fs(8.7f), 1.1f, 2.9f, .98f, 1.95f, 3.8f, 3.3f},
        {fs(9.05f), .84f, 2.7f, 1.25f, 1.97f, 3, 2.9f},
        {fs(9.18f), .45f, 2.35f, 1.6f, 2.0f, 2.4f, 2.4f},
        {fs(9.2f), .001f, 2.01f, 1.99f, 2.0f, 2, 2},
    }};

    Outline poly(std::vector<Vec2> v, float round) const {
        for (auto& p : v) p.x = fs(p.x);
        return {v, round};
    }
    Outline windshield = poly({{-.5f, 2.72f}, {.5f, 2.74f}, {.86f, 2.82f}, {1.22f, 3.34f}, {1.3f, 3.62f}, {1.12f, 4.4f}, {-.5f, 4.4f}}, .03f);
    Outline chin = poly({{.16f, 2.18f}, {.62f, 2.26f}, {.98f, 2.2f}, {1.0f, 1.86f}, {.62f, 1.84f}, {.3f, 1.95f}}, .04f);
    Outline door_glass = poly({{1.12f, 2.62f}, {1.42f, 3.38f}, {2.05f, 3.42f}, {2.05f, 2.5f}, {1.12f, 2.5f}}, .05f);
    Outline aft_glass = poly({{2.42f, 2.5f}, {2.42f, 3.4f}, {3.15f, 3.4f}, {3.32f, 2.5f}}, .06f);
    Outline door = poly({{1.02f, 1.85f}, {1.02f, 2.7f}, {1.36f, 3.5f}, {2.18f, 3.54f}, {2.18f, 1.85f}}, .05f);

    static bool hoist_glass_side(const Sample& s) { return s.p.x < fs(3.6f); }
    static float hoist_glass(const Sample& s) { // Aft-facing station overlooking the load
        if (!hoist_glass_side(s)) return .2f;
        return std::max({std::abs(s.p.y) - .56f, 2.42f - s.p.z, s.p.z - 3.02f});
    }

    void cockpit() {
        auto r = group("Cockpit pod", body);
        std::vector<Zone> z;
        auto band = [](const Sample& s) { return s.p.z - 2.12f + .22f * (s.p.x - fs(1.5f)) * (s.p.x < fs(1.5f) ? -.55f : .3f); };
        z.push_back({band, open_end, 0, white});
        z.push_back({band, .035f, .085f, white});
        z.push_back({[](const Sample& s) { return std::max({std::abs(s.p.y) - .5f, fs(.95f) - s.p.x, 2.45f - s.p.z}); }, open_end, 0, antiglare});
        auto line = [&](Field f, float half) { z.push_back({f, -half, half, seam, trim}); };
        line(band_x(door), .006f);
        line([](const Sample& s) { return s.p.x - fs(2.3f); }, .003f);
        line([](const Sample& s) { return s.p.x > fs(.6f) ? s.p.z - 1.98f : .1f; }, .003f);
        auto pane = [&](Field f) {
            z.push_back({f, -.001f, .026f, seal, trim});
            z.push_back({f, open_end, 0, glass, window, .009f, seal});
        };
        pane(band_x(windshield));
        pane([this](const Sample& s) { return std::max(chin(s.p.x, s.p.z), .14f - std::abs(s.p.y)); });
        pane(band_x(door_glass));
        pane(band_x(aft_glass));
        pane(hoist_glass);
        for (float y : {0.f, .5f}) // Windshield posts
            z.push_back({[y](const Sample& s) {
                             return s.p.x > fs(1.25f) && s.p.z > 2.7f ? std::abs(std::abs(s.p.y) - y) - .026f : .1f;
                         }, open_end, 0, red});
        r.skin(168, 230, pod, red, z);

        auto inner = group("Cockpit interior shell", cabin);
        std::vector<Zone> voids;
        for (auto* o : {&windshield, &door_glass, &aft_glass}) voids.push_back({band_x(*o), open_end, .008f, hole});
        voids.push_back({[this](const Sample& s) { return std::max(chin(s.p.x, s.p.z), .12f - std::abs(s.p.y)); }, open_end, .008f, hole});
        voids.push_back({hoist_glass, open_end, .008f, hole});
        inner.skin(112, 120, pod, liner, voids, {.offset = -.04f});
        inner.box({fs(2.2f), 0, 1.84f}, {2.9f, 1.8f, .05f}, dark);
        inner.box({fs(.98f), 0, 2.36f}, {.14f, 1.5f, .56f}, antiglare, .04f);
        inner.box({fs(.86f), 0, 2.66f}, {.42f, 1.5f, .04f}, antiglare, .015f);
        for (int i = 0; i < 8; i++) {
            Vec3 p{fs(1.052f), .6f - .17f * i, 2.5f - .16f * (i % 2)};
            inner.rod(p, p - X * .012f, .062f, seal, 22);
            inner.rod(p - X * .012f, p - X * .015f, .052f, screen, 22);
        }
        inner.box({fs(1.7f), 0, 2.1f}, {1.1f, .32f, .5f}, antiglare, .04f);
        auto seat = [&](Vec3 p, float yaw) {
            auto a = inner.local(at(p) * Mat4::rotation_z(yaw));
            a.box({0, 0, .38f}, {.5f, .5f, .13f}, fabric, .05f);
            a.box({0, 0, .18f}, {.34f, .4f, .32f}, dark, .03f);
            auto back = a.local(at({-.25f, 0, .42f}) * Mat4::rotation_y(-.17f));
            back.box({0, 0, .36f}, {.12f, .5f, .74f}, fabric, .05f);
            back.box({-.055f, 0, .36f}, {.05f, .55f, .78f}, dark, .02f);
            back.box({0, 0, .84f}, {.09f, .27f, .2f}, fabric, .04f);
            for (float d : sides) back.box({.066f, d * .1f, .4f}, {.006f, .045f, .64f}, harness, 0);
            a.tube({{.36f, 0, .02f}, {.33f, 0, .32f}, {.24f, 0, .46f}, {.25f, 0, .62f}}, .015f, dark);
            a.box({.25f, 0, .66f}, {.045f, .05f, .11f}, antiglare, .015f);
        };
        seat({fs(1.78f), .5f, 1.88f}, 0);
        seat({fs(1.78f), -.5f, 1.88f}, 0);
        seat({fs(3.0f), 0, 1.88f}, kPi); // Third pilot faces the load
        auto t = r.as(trim);
        for (float s : sides) {
            t.tube({pod.flank(fs(2.28f), 2.0f) * Vec3{1, s, 1}, pod.flank(fs(2.28f), 2.4f) * Vec3{1, s, 1} + Y * (s * .09f),
                    pod.flank(fs(2.28f), 3.1f) * Vec3{1, s, 1} + Y * (s * .09f), pod.flank(fs(2.28f), 3.4f) * Vec3{1, s, 1}}, .014f, alloy);
            for (float z0 : {1.35f, 1.08f}) t.box({fs(1.65f), s * 1.0f, z0}, {.36f, .13f, .022f}, dark, .004f); // Entry ladder
            for (float x : {1.5f, 1.8f}) t.rod({fs(x), s * .98f, 1.72f}, {fs(x), s * 1.0f, 1.07f}, .012f, dark);
            t.tube({{fs(.5f), s * .45f, 2.95f}, {fs(.4f), s * .47f, 3.14f}, {fs(.12f), s * .47f, 3.15f}}, .013f, alloy);
            // Convex mirrors for the sling load
            t.tube({{fs(.35f), s * .66f, 2.2f}, {fs(.1f), s * .95f, 2.05f}}, .012f, dark);
            t.rod({fs(.1f), s * .95f, 2.05f}, {fs(.13f), s * .955f, 2.05f}, .11f, dark, 24);
            t.rod({fs(.13f), s * .955f, 2.05f}, {fs(.135f), s * .955f, 2.05f}, .1f, chrome, 24);
        }
        r.as(lamp).rod({fs(.7f), .3f, 1.62f}, {fs(.58f), .3f, 1.56f}, .1f, .11f, dark, 24);
        r.as(lamp).rod({fs(.585f), .3f, 1.562f}, {fs(.575f), .3f, 1.558f}, .1f, clear_lens, 24);
    }

    void backbone() {
        auto r = group("Load-carrying spine and tail pylon", body);
        std::vector<Zone> z;
        auto stripe = [this](float lo, float hi, Mat m) { // Horizontal bands follow the tapering box
            return Zone{[this](const Sample& s) {
                            float a = spine.bottom(s.p.x), b = spine.top(s.p.x);
                            return std::abs(s.n.z) > .9f ? -9.f : (s.p.z - a) / (b - a);
                        }, lo, hi, m};
        };
        z.push_back(stripe(.36f, .64f, white));
        z.push_back(stripe(.685f, .72f, white));
        auto slash = [](const Sample& s) { return s.p.x - fs(12.6f) + .8f * (s.p.z - 3.6f); };
        z.push_back({slash, -1.5f, 0, white});
        z.push_back({slash, -1.75f, -1.6f, navy});
        z.push_back({slash, .1f, .25f, navy});
        for (float st : {4.3f, 5.6f, 7.0f, 8.3f, 9.7f, 11.0f, 12.3f, 13.6f, 14.9f})
            z.push_back({[st](const Sample& s) { return s.p.x - fs(st); }, -.0035f, .0035f, seam, trim});
        for (float st : {9.0f, 10.3f, 11.6f})
            z.push_back({band_x(poly({{st, 3.34f}, {st, 3.76f}, {st + .5f, 3.76f}, {st + .5f, 3.34f}}, .04f)), -.0035f, .0035f, seam, trim});
        z.push_back({[](const Sample& s) { return s.p.z < 4 ? .1f : std::max(std::abs(s.p.y) - .3f, fs(14.6f) - s.p.x); },
                     open_end, 0, antiglare}); // Non-skid catwalk
        r.skin(112, 330, spine, red, z);
        for (float st : {4.9f, 5.6f, 8.3f, 9.0f, 9.7f, 10.35f, 11.0f, 11.65f, 12.3f, 12.95f, 13.6f, 14.25f})
            for (float s : sides) {
                std::vector<Vec3> row;
                for (int i = 0; i <= 8; i++) row.push_back(spine.point(fs(st) + .03f, s * (.6f + .25f * i)));
                rivet(row, Y * s, .07f);
            }
        std::string n = registration("ACEFHKLNPRSTUW");
        float length = n.size() * .235f;
        for (float s : sides)
            lettering(r, n, .28f, .04f, navy, [&](float a, float h) {
                float x = s > 0 ? fs(12.72f) - a * .92f : fs(12.72f + length * .92f) + a * .92f;
                return spine.decal(x, 3.52f + h, s);
            });

        Foil fin({{0, .3f, 0, 1.75f, .16f}, {.5f, 0, 0, 1.35f, .17f}, {2.25f, -.85f, 0, .95f, .15f}}, .1f);
        auto slant = [](const Sample& s) { return s.q.y + .7f * s.q.x; };
        std::vector<Zone> f{{slant, .75f, 1.15f, white}, {slant, 1.21f, 1.28f, white}, {slant, 1.75f, 2.1f, white},
                            {[](const Sample& s) { return s.q.x - .7f; }, -.004f, .004f, seam, trim}};
        auto wing = r.as(lift);
        wing.local(at({fs(15.05f), 0, 4.05f}) * Mat4::from_basis(X, Z, -Y, {})).skin(72, 120, fin, red, f);
        Foil stab({{0, 0, 0, .95f, .13f, -.02f}, {2.2f, -.12f, 0, .75f, .12f, -.02f}}, .06f);
        wing.local(at({fs(15.95f), -.05f, 5.85f}) * Mat4::scale({1, -1, 1})).skin(64, 70, stab, red,
            {{[](const Sample& s) { return s.q.y; }, 1.6f, 9, white}, {[](const Sample& s) { return s.q.y; }, 1.5f, 1.55f, white}});
        wing.tube({{fs(16.2f), -.05f, 5.3f}, {fs(16.25f), -1.25f, 5.83f}}, .022f, red, .05f, X);

        auto p = r.as(power);
        Vec3 hub{fs(16.45f), .52f, 6.12f};
        p.rod({hub.x, 0, hub.z}, {hub.x, .32f, hub.z}, .22f, .17f, grey, 32);
        p.rod({hub.x, .3f, hub.z}, {hub.x, .64f, hub.z}, .07f, steel, 24);
        p.box({hub.x, .52f, hub.z}, {.24f, .1f, .24f}, steel, .03f);
        propeller(p.local(at(hub) * Mat4::rotation_z(kHalfPi)), {}, 1.75f, 4, deg_to_rad(params.get_float("tail_rotor_phase_deg", 24)), .24f,
                  blade_skin, blade_skin, blade_yellow);
        // Exposed drive shaft along the spine, up the pylon
        p.tube({{fs(8.8f), 0, 4.42f}, {fs(14.9f), 0, 4.38f}}, .05f, steel, 0, Z, 1, 20);
        for (float st : {9.6f, 10.7f, 11.8f, 12.9f, 14.0f}) {
            p.box({fs(st), 0, .5f * (4.4f + spine.top(fs(st)))}, {.1f, .16f, 4.46f - spine.top(fs(st))}, grey, .02f);
            p.rod({fs(st) - .06f, 0, 4.4f}, {fs(st) + .06f, 0, 4.4f}, .085f, grey, 24);
        }
        p.box({fs(15.0f), 0, 4.36f}, {.42f, .34f, .36f}, grey, .07f);
        auto t = r.as(trim);
        for (float s : sides) { // Handrails and hydraulic runs
            t.tube({{fs(8.7f), s * .34f, 4.16f}, {fs(8.8f), s * .34f, 4.62f}, {fs(9.0f), s * .34f, 4.68f}, {fs(11.6f), s * .32f, 4.62f}, {fs(11.8f), s * .32f, 4.58f}, {fs(11.9f), s * .32f, 4.04f}},
                   .015f, blade_yellow);
            for (int i = 0; i < 3; i++)
                t.tube({{fs(4.5f), s * (.834f), 3.08f + .045f * i}, {fs(6.4f), s * .836f, 3.08f + .045f * i}, {fs(8.1f), s * .834f, 3.08f + .045f * i}}, .011f, i ? steel : alloy);
        }
        t.tube({{fs(13.2f), 0, 3.32f}, {fs(13.4f), 0, 2.95f}}, .01f, white, .07f, X, .6f);
        r.as(lamp).rod({fs(16.8f), 0, 6.24f}, {fs(16.8f), 0, 6.35f}, .045f, .03f, red_lens, 18);
        t.tube({{fs(16.0f), 0, 3.72f}, {fs(16.25f), 0, 3.35f}, {fs(16.7f), 0, 3.25f}}, .032f, steel);
    }

    void powerplant() {
        auto r = group("Turbine pods, gearbox and rotor head", power);
        for (float s : sides) {
            float y = s * .62f, zc = 4.72f;
            // Particle-separator barrel feeding the exposed compressor and combustor
            auto a = r.local(at({fs(3.4f), y, zc}));
            a.lathe({{-1.05f, .3f}, {-1.0f, .38f}, {-.62f, .4f}, {-.55f, .47f}, {-.52f, .5f}, {.42f, .5f}, {.47f, .485f}, {.5f, .44f}, {.5f, .3f}}, white, 48);
            a.rod({.47f, 0, 0}, {.505f, 0, 0}, .44f, black, 40);
            a.lathe({{.44f, .5f}, {.47f, .515f}, {.52f, .5f}, {.53f, .46f}, {.5f, .44f}}, red, 48);
            for (int i = 0; i < 28; i++) { // Swirl-tube screen
                float t = kTwoPi * i / 28;
                Vec3 d{0, std::cos(t), std::sin(t)};
                a.rod(d * .505f + X * -.45f, d * .505f + X * .38f, .011f, dark, 6);
            }
            for (float q : {.1f, .19f, .28f, .37f})
                a.local(at({.508f, 0, 0})).lathe({{-.006f, q}, {0, q + .006f}, {.006f, q}}, steel, 36);
            for (int i = 0; i < 12; i++) {
                float t = kTwoPi * i / 12;
                a.rod({.508f, .04f * std::cos(t), .04f * std::sin(t)}, {.508f, .43f * std::cos(t), .43f * std::sin(t)}, .008f, steel, 5);
            }
            auto e = r.local(at({fs(5.1f), y, zc}));
            e.lathe({{-.95f, .2f}, {-.92f, .34f}, {-.5f, .36f}, {-.48f, .4f}, {-.42f, .4f}, {-.4f, .33f}, {.1f, .3f}, {.12f, .37f}, {.18f, .37f}, {.2f, .3f}, {.7f, .34f}}, casing, 44);
            for (float x : {-.7f, -.2f, .02f, .45f}) e.local(at({x, 0, 0})).lathe({{-.018f, .3f}, {-.018f, .375f}, {.018f, .375f}, {.018f, .3f}}, steel, 44);
            for (int i = 0; i < 9; i++) { // Fuel manifold, bleed and ignition lines
                float t = .35f + kTwoPi * i / 9, q = .39f;
                Vec3 d{0, std::cos(t), std::sin(t)};
                e.tube({d * .37f + X * .5f, d * q + X * .3f, d * (q + .02f) + X * (-.05f - .04f * (i % 3)), d * .37f + X * -.45f}, i % 3 ? .009f : .018f, i % 2 ? steel : exhaust);
            }
            e.box({.1f, 0, -.38f}, {.5f, .26f, .16f}, grey, .04f);
            for (float x : {-.6f, .35f}) e.tube({{x, -.1f * s, -.3f}, {x, -.2f * s, -.56f}}, .03f, primer);
            // Exhaust duct turned outboard clear of the mast
            Vec3 p0{fs(5.95f), y, zc}, p1{fs(6.35f), y + s * .1f, zc + .02f}, p2{fs(6.75f), y + s * .55f, zc + .08f};
            r.tube({p0, p1, p2}, .3f, titanium, .3f, Z, 1.05f, 36, 12);
            Vec3 dir = normalize(p2 - p1);
            auto f = Basis::from_normal(dir);
            auto lip = r.local(Mat4::from_basis(dir, f.bitangent, -f.tangent, p2));
            lip.lathe({{-.03f, .318f}, {.02f, .326f}}, titanium, 40);
            lip.skin(40, 12, [&](float u, float v) {
                float t = u * kTwoPi, q = lerpf(.326f, .24f, v);
                return Sample{{.02f - .5f * v, q * std::sin(t), q * std::cos(t)}, {}, {}};
            }, soot, {}, {.closed = false});
            lip.rod({-.4f, 0, 0}, {-.39f, 0, 0}, .28f, black, 32);
        }
        // Main gearbox, oil cooler and mast
        r.box({fs(6.6f), 0, 4.42f}, {1.5f, .7f, .5f}, grey, .08f);
        auto up = r.local(at({0, 0, 4.6f}) * Mat4::rotation_y(-kHalfPi));
        up.lathe({{0, .62f}, {.08f, .62f}, {.1f, .56f}, {.26f, .5f}, {.28f, .54f}, {.33f, .54f}, {.35f, .42f}, {.6f, .27f}, {.62f, .3f}, {.66f, .3f}, {.68f, .17f}}, grey, 56);
        for (int i = 0; i < 20; i++) {
            float t = kTwoPi * i / 20;
            Vec3 d{.585f * std::cos(t), .585f * std::sin(t), 4.68f};
            r.rod(d, d + Z * .035f, .018f, steel, 6);
        }
        std::vector<Zone> grille;
        for (int i = 0; i < 7; i++)
            grille.push_back({[i](const Sample& s) { return std::max(std::abs(s.p.x - fs(7.75f + .1f * i)) - .032f, std::abs(s.p.z - 4.5f) - .14f); },
                              open_end, 0, black, 0, .03f, dark});
        Loft cooler({{fs(7.4f), .3f, 4.62f, 4.1f, 4.35f, 3, 3}, {fs(7.6f), .46f, 4.78f, 4.1f, 4.4f, 3.4f, 3}, {fs(8.4f), .46f, 4.76f, 4.1f, 4.4f, 3.4f, 3},
                     {fs(8.8f), .34f, 4.6f, 4.1f, 4.35f, 3, 3}, {fs(8.86f), .01f, 4.36f, 4.34f, 4.35f, 2, 2}});
        r.skin(80, 60, cooler, red, grille);
        const float top = 5.46f;
        r.rod({0, 0, 5.2f}, {0, 0, top + .2f}, .12f, steel, 28);
        r.local(at({0, 0, 5.12f}) * Mat4::rotation_y(-kHalfPi)).lathe({{0, .12f}, {0, .43f}, {.06f, .43f}, {.07f, .12f}}, grey, 48);
        r.local(at({0, 0, 5.2f}) * Mat4::rotation_y(-kHalfPi)).lathe({{0, .12f}, {0, .39f}, {.055f, .4f}, {.07f, .12f}}, alloy, 48);
        r.local(at({0, 0, top}) * Mat4::rotation_y(-kHalfPi)).lathe({{-.12f, .1f}, {-.12f, .4f}, {-.06f, .43f}, {.06f, .43f}, {.12f, .4f}, {.12f, .1f}}, grey, 48);
        r.local(at({0, 0, top + .1f}) * Mat4::rotation_y(-kHalfPi)).lathe({{0, .3f}, {.05f, .3f}, {.12f, .22f}, {.15f, .08f}, {.155f, 0}}, white, 40);
        const int blades = 6;
        float phase = deg_to_rad(params.get_float("rotor_phase_deg", 22));
        for (int i = 0; i < blades; i++) {
            float a = phase + kTwoPi * i / blades;
            Vec3 d{std::cos(a), std::sin(a), 0}, t = cross(Z, d);
            auto arm = r.local(Mat4::from_basis(d, t, Z, Z * top));
            for (float s : sides) arm.box({.52f, 0, s * .075f}, {.42f, .26f, .04f}, grey, .012f);
            arm.rod({.55f, 0, -.13f}, {.55f, 0, .13f}, .055f, steel, 20); // Lag hinge
            arm.tube({{.6f, 0, 0}, {.8f, 0, -.004f}, {1.12f, 0, -.012f}}, .07f, grey, .1f, Y, .85f, 24);
            arm.tube({{.72f, .1f, -.01f}, {.66f, .3f, -.02f}}, .032f, steel, .055f, X);
            arm.tube({{.66f, .3f, -.03f}, {.34f, .2f, -.24f}}, .019f, steel);
            arm.rod({.34f, -.24f, 0}, {.72f, -.19f, -.005f}, .042f, chrome, 18); // Hydraulic lead-lag damper
            arm.rod({.3f, -.245f, 0}, {.58f, -.21f, -.003f}, .055f, dark, 18);
        }
        rotor_blades(group("Main rotor blades", lift), {{0, 0, top}, 9, 1.02f, .56f, .5f, blades, phase}, blade_skin, blade_yellow, blade_white, erosion, power, steel);
    }

    void water_tank() {
        auto r = group("Belly retardant tank", body);
        std::vector<Zone> z;
        auto diag = [](const Sample& s) { return s.p.x - fs(5.55f) - .45f * (s.p.z - 1.95f); };
        z.push_back({diag, 0, 9, red});
        z.push_back({diag, -.16f, -.07f, red});
        z.push_back({[](const Sample& s) { return s.p.x - fs(8.75f) - .45f * (s.p.z - 1.95f); }, -9, 0, red});
        z.push_back({[](const Sample& s) { return s.p.z - 1.27f; }, open_end, 0, red});
        z.push_back({[](const Sample& s) { return s.p.z - 1.27f; }, .035f, .07f, red});
        auto line = [&](Field f, float half) { z.push_back({f, -half, half, seam, trim}); };
        line([](const Sample& s) { return s.p.z - 2.0f; }, .003f); // Mould flange
        line([](const Sample& s) { return s.p.z < 1.1f ? std::max(std::abs(s.p.y) - .42f, std::abs(s.p.x - fs(6.75f)) - 1.35f) : .2f; }, .009f); // Drop doors
        line([](const Sample& s) { return s.p.z < 1.1f && std::abs(s.p.x - fs(6.75f)) < 1.35f ? s.p.y : .2f; }, .008f);
        r.skin(144, 190, tank, gel, z);
        for (float s : sides)
            lettering(r, "FIRE", .72f, .125f, red, [&](float a, float h) {
                float x = s > 0 ? fs(5.93f) - a : fs(5.93f + 4 * .72f * .84f - .2f) + a;
                return tank.decal(x, 1.66f + h, s);
            });
        auto t = r.as(trim);
        for (float s : sides)
            for (float st : {4.95f, 6.7f, 8.45f}) { // Quick-release hangers
                t.tube({{fs(st), s * .78f, 3.06f}, {fs(st), s * .98f, 2.86f}}, .035f, steel, .07f, X);
                t.box({fs(st), s * 1.02f, 2.84f}, {.2f, .12f, .1f}, dark, .02f);
            }
        for (float st : {5.6f, 7.9f}) t.rod({fs(st), .92f, 2.86f}, {fs(st), .92f, 3.02f}, .13f, dark, 28); // Vents
        for (int i = 0; i < 7; i++) t.box({fs(4.72f), -1.13f, 1.35f + .22f * i}, {.05f, .05f, .02f}, steel, 0);
        for (float x : {4.62f, 4.8f}) t.tube({{fs(x), -1.1f, 1.2f}, {fs(x), -1.2f, 1.7f}, {fs(x), -1.18f, 2.7f}}, .014f, steel);

        // Hover-fill snorkel: flexible ribbed suction hose ending in a hydraulic pump and strainer
        auto h = group("Hover-fill snorkel", trim);
        std::vector<Vec3> path{{fs(8.35f), 1.02f, 2.62f}, {fs(8.72f), 1.38f, 2.5f}, {fs(9.1f), 1.56f, 1.85f}, {fs(9.3f), 1.58f, 1.0f}, {fs(9.62f), 1.56f, .32f},
                               {fs(10.3f), 1.62f, .125f}, {fs(11.1f), 1.95f, .115f}, {fs(11.9f), 2.0f, .115f}, {fs(12.55f), 1.62f, .115f}, {fs(12.95f), 1.0f, .13f}};
        h.tube(path, .096f, hose, 0, Z, 1, 24, 10);
        h.tube({{fs(8.1f), .95f, 2.62f}, path[0] + Vec3{-.12f, .1f, -.01f}}, .125f, alloy, 0, Z, 1, 28);
        SweepOptions o;
        std::vector<SweepKnot> knots;
        for (auto p : path) knots.push_back({p});
        o.steps_per_span = 16; // Helical reinforcement ribs ride the same centreline
        auto guide = geom_ops::sweep_profile(std::vector<Vec2>{{.0f, .01f}, {-.01f, -.01f}, {.01f, -.01f}}, knots, o);
        std::vector<Vec3> centre;
        for (size_t i = 0; i + 3 < guide.positions.size(); i += 4)
            centre.push_back((guide.positions[i] + guide.positions[i + 1] + guide.positions[i + 2]) / 3);
        float carry = 0;
        for (size_t i = 1; i < centre.size(); i++) {
            Vec3 d = centre[i] - centre[i - 1];
            float l = length(d);
            for (; carry < l; carry += .062f) {
                auto b = Basis::from_normal(d);
                h.local(Mat4::from_basis(b.normal, b.tangent, b.bitangent, centre[i - 1] + d * (carry / l)))
                    .lathe({{-.014f, .093f}, {-.007f, .107f}, {.007f, .107f}, {.014f, .093f}}, hose, 20);
            }
            carry -= l;
        }
        Vec3 end = path.back(), dir = normalize(end - path[path.size() - 2]);
        auto b = Basis::from_normal(dir);
        auto pump = h.local(Mat4::from_basis(dir, b.bitangent, -b.tangent, {end.x, end.y, .17f}));
        pump.lathe({{-.12f, .1f}, {-.06f, .15f}, {.0f, .165f}, {.3f, .165f}, {.32f, .15f}, {.34f, .15f}}, blade_yellow, 40);
        pump.lathe({{.34f, .14f}, {.62f, .14f}, {.68f, .1f}, {.7f, 0}}, steel, 40);
        for (int i = 0; i < 18; i++) {
            float a = kTwoPi * i / 18;
            Vec3 d{0, .15f * std::cos(a), .15f * std::sin(a)};
            pump.rod(d + X * .34f, d + X * .63f, .008f, dark, 6);
        }
    }

    void undercarriage() {
        auto r = group("Tall wheeled landing gear", gear);
        for (float s : sides) {
            auto a = r.local(Mat4::scale({1, s, 1}));
            const float st = 7.15f, y = 2.62f;
            Vec3 hub{fs(st), y, .49f};
            wheel(a, hub, .52f, .36f, .235f, 1, hubs);
            // Streamlined outrigger, oleo and braces
            a.tube({{fs(st), .6f, 3.34f}, {fs(st), 1.55f, 3.2f}, {fs(st), 2.32f, 2.86f}}, .11f, red, .3f, X, .78f, 28, 8);
            a.box({fs(st), 1.6f, 3.31f}, {.36f, 1.2f, .02f}, antiglare, .006f);
            a.tube({{fs(st), 2.28f, 2.98f}, {fs(st), 2.3f, 1.62f}}, .1f, white, 0, X, 1, 28);
            a.tube({{fs(st), 2.3f, 1.66f}, {fs(st), 2.305f, .86f}}, .066f, chrome, 0, X, 1, 24);
            a.tube({{fs(st), 2.305f, .98f}, {fs(st), 2.31f, .42f}}, .095f, white, 0, X, 1, 28);
            a.rod({fs(st), 2.3f, .49f}, {fs(st), y, .49f}, .05f, steel, 24);
            a.tube({{fs(st) - .1f, 2.3f, 1.62f}, {fs(st) - .36f, 2.3f, 1.22f}, {fs(st) - .1f, 2.3f, .82f}}, .022f, steel, .055f, Y);
            a.tube({{fs(st), 2.28f, 1.86f}, {fs(st), .84f, 3.02f}}, .035f, white, .06f, X, 1, 20);
            a.tube({{fs(st) + .02f, 2.28f, 1.95f}, {fs(5.2f), .84f, 3.0f}}, .035f, white, .055f, X, 1, 20);
            a.tube({{fs(st) + .12f, 2.36f, 2.9f}, {fs(st) + .13f, 2.42f, 1.8f}, {fs(st) + .16f, 2.42f, 1.1f}, {fs(st) + .08f, 2.38f, .6f}}, .012f, black);
            a.box({fs(st), 2.3f, 1.62f}, {.22f, .22f, .05f}, steel, .012f);
            a.as(lamp).rod({fs(st) + .3f, 2.34f, 2.86f}, {fs(st) + .36f, 2.36f, 2.85f}, .04f, .026f, s > 0 ? red_lens : green_lens, 16);
            for (int i = 0; i < 6; i++) a.box({fs(st) + .1f, 2.3f, 1.75f + .19f * i}, {.12f, .05f, .02f}, dark, 0);
        }
        Vec3 nose{fs(1.85f), 0, .345f};
        for (float s : sides) wheel(r, nose + Y * (s * .17f), .365f, .22f, .16f, s, hubs);
        r.rod({nose.x, -.2f, nose.z}, {nose.x, .2f, nose.z}, .038f, steel);
        r.tube({{nose.x + .06f, 0, 1.66f}, {nose.x + .04f, 0, 1.02f}}, .082f, white, 0, X, 1, 24);
        r.tube({{nose.x + .04f, 0, 1.06f}, {nose.x + .01f, 0, .6f}}, .054f, chrome, 0, X, 1, 24);
        r.tube({{nose.x + .01f, 0, .68f}, {nose.x, 0, .32f}}, .072f, white, 0, X, 1, 24);
        r.tube({{nose.x - .06f, 0, 1.05f}, {nose.x - .27f, 0, .8f}, {nose.x - .06f, 0, .55f}}, .016f, steel, .045f, Y);
        for (float s : sides) r.tube({{nose.x + .02f, 0, 1.15f}, {nose.x - .75f, s * .4f, 1.68f}}, .026f, white);
    }

    void pavement() {
        Mat yellow = marking("edge_paint", {.42f, .24f, .022f}, .46f);
        Mat white_line = marking("road_paint", {.48f, .47f, .43f}, .48f);
        Mat tar = finish("crack_sealant", {.018f, .018f, .019f}, .03f, .55f);
        std::vector<Zone> marks;
        Vec3 o = Rng(seed.child("cracks")).unit_sphere() * 11;
        for (int i = 0; i < 4; i++)
            marks.push_back({[=](const Sample& s) {
                                 float a = i % 2 ? s.p.x + .3f * s.p.y : s.p.y - .25f * s.p.x;
                                 return a + (i - 1.5f) * 4.6f + .8f * fbm(s.p * .4f + o * float(i + 1), 4);
                             }, -.03f, .03f, tar, ground});
        marks.push_back({[](const Sample& s) { return std::max(std::abs(s.p.y) - .09f, fs(1.7f) - s.p.x) + .006f * gradient_noise(s.p * 19); }, open_end, 0, yellow, ground});
        marks.push_back({[](const Sample& s) { return std::max(std::abs(s.p.x - fs(1.85f)) - .09f, std::abs(s.p.y) - .95f); }, open_end, 0, yellow, ground});
        marks.push_back({[](const Sample& s) { return std::abs(length(s.p - Vec3{0, 0, 0}) - 8.4f) - .11f + .008f * gradient_noise(s.p * 15); }, open_end, 0, white_line, ground});
        apron(mat_id(B::AsphaltWeathered), .5f, marks, "Helibase staging pavement");
        auto r = group("Ramp equipment", trim);
        Mat chock_paint = enamel("chock_yellow", {.42f, .26f, .02f}, .47f, .3f);
        for (float s : sides)
            for (float d : sides) {
                auto c = r.local(at({fs(7.15f) + d * .44f, s * 2.62f, 0}));
                c.tube({{0, -.24f, .075f}, {0, .24f, .075f}}, .1f, chock_paint, .085f, Z, 1, 3);
            }
        Mat cone_orange = finish("cone_orange", {.52f, .075f, .012f}, .55f, .5f);
        Rng rng(seed.child("cones"));
        for (Vec2 c : {Vec2{fs(-.9f), 1.5f}, Vec2{fs(-.9f), -1.5f}, Vec2{fs(13.6f), 1.6f}, Vec2{fs(16.8f), -1.4f}}) {
            float dx = rng.range(-.25f, .25f), dy = rng.range(-.25f, .25f), yaw = rng.range(0, 1.5f);
            auto cone = r.local(at({c.x + dx, c.y + dy, 0}) * Mat4::rotation_z(yaw));
            cone.box({0, 0, .018f}, {.36f, .36f, .036f}, black, .012f);
            auto up = cone.local(at(Z * .036f) * Mat4::rotation_y(-kHalfPi));
            up.lathe({{0, .13f}, {.02f, .125f}, {.3f, .082f}}, cone_orange, 28);
            up.lathe({{.3f, .0825f}, {.44f, .061f}}, white, 28);
            up.lathe({{.44f, .061f}, {.68f, .025f}, {.685f, 0}}, cone_orange, 28);
        }
    }

    void build() {
        cockpit();
        backbone();
        powerplant();
        water_tank();
        undercarriage();
        if (params.get_float("apron", 1) > 0) pavement();
        auto& hint = asset.terrain_hint;
        hint.preferred_target_z = 2.7f;
        hint.preferred_camera_dist = 20;
        finalize(8720, white, [this](Vec3 p, Vec3 n, SurfaceAttrs& t) {
            if (p.z < .001f) {
                float spill = bell((p.x - fs(12.7f)) / .9f) * bell((p.y - .8f) / .8f) + .8f * bell((p.x - fs(6.8f)) / 1.5f) * bell(p.y / .7f);
                float wetted = smoothstep(.25f, .5f, spill + .3f * gradient_noise(p * 1.6f));
                t.color_jitter -= .35f * wetted;
                t.moisture += .55f * wetted; // Residual water below the doors and strainer
                return;
            }
            float smoke = smoothstep(fs(6.6f), fs(7.6f), p.x) * std::exp(.22f * std::min(0.f, p.x - fs(7.6f))) * smoothstep(3.5f, 4.1f, p.z) * saturate(.4f + n.z);
            float doors = saturate(-n.z) * smoothstep(1.4f, .9f, p.z);
            t.wear += wear * (.85f * smoke + .5f * doors) + .3f * wear * std::exp(-p.z * 2.5f);
            t.drip_factor = .3f * wear * saturate(1 - std::abs(n.z));
        });
    }
};

bool generate(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& asset) {
    asset = {};
    asset.asset_name = "heavy_lift_firefighting_heli";
    asset.category = "vehicle.aircraft";
    float scale = clampf(params.get_float("scale", 1), .5f, 2);
    Skycrane craft{{asset, seed, env, params,
                    Mat4::rotation_z(deg_to_rad(params.get_float("heading_deg", 124))) * Mat4::scale(scale)}};
    craft.build();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("heavy_lift_firefighting_heli", "vehicle.aircraft",
                    "Six-blade heavy-lift crane helicopter with belly retardant tank and hover-fill snorkel", generate)
