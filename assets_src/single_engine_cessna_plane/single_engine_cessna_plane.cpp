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

Field ellipse_yz(float y, float z, float ry, float rz, float x_min) {
    return [=](const Sample& s) {
        float d = (std::hypot((std::abs(s.p.y) - y) / ry, (s.p.z - z) / rz) - 1) * std::min(ry, rz);
        return std::max(d, x_min - s.p.x);
    };
}

// Signed distance in metres to a control surface or access panel laid out in wing coordinates.
Field panel(const Foil& f, float c0, float c1, float y0, float y1, float side = 0) {
    return [=](const Sample& s) {
        float l = f.chord(s.q.y), dx = std::max(c0 - s.q.x, s.q.x - c1) * l;
        float d = std::max(dx, std::max(y0 - s.q.y, s.q.y - y1));
        return side != 0 && side != s.s ? std::max(d, .05f) : d;
    };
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

// Stations are inches-free metres aft of the spinner tip; the reference datum sits at the wing quarter chord.
constexpr float datum = 2.6f;
float fs(float station) { return datum - station; }

struct Skyhawk : Airframe {
    Vec3 stripe_rgb = params.get_string("livery", "navy") == "burgundy" ? Vec3{.115f, .008f, .014f}
                                                                         : Vec3{.012f, .024f, .085f};
    Vec3 pin_rgb = params.get_string("livery", "navy") == "burgundy" ? Vec3{.012f, .024f, .085f}
                                                                      : Vec3{.17f, .009f, .016f};
    Mat white = enamel("matterhorn_white", {.655f, .65f, .625f}, .68f);
    Mat stripe = enamel("primary_stripe", stripe_rgb, .07f);
    Mat pin = enamel("accent_stripe", pin_rgb, .3f);
    Mat glass = acrylic("windshield_acrylic", {.86f, .9f, .885f});
    Mat headliner = finish("headliner_vinyl", {.29f, .27f, .235f}, .36f, .8f);
    Mat leather = finish("seat_leather", {.115f, .083f, .058f}, .24f, .55f, 0, .15f);
    Mat carpet = finish("cabin_carpet", {.03f, .029f, .031f}, .12f, .95f);
    Mat panel_grey = finish("instrument_panel", {.022f, .023f, .025f}, .035f, .6f);
    Mat dial = finish("instrument_glass", {.006f, .007f, .009f}, .01f, .1f, 0, .9f);
    Mat ink = finish("dial_markings", {.62f, .62f, .58f}, .62f, .5f);
    Mat prop_face = finish("prop_face_aluminum", {.5f, .51f, .52f}, .56f, .3f, .9f);
    Mat prop_back = finish("prop_antiglare_black", {.012f, .012f, .012f}, .018f, .72f);
    Mat spinner = finish("polished_spinner", {.72f, .73f, .74f}, .78f, .085f, 1);
    Mat prop_tip = finish("prop_tip_white", {.6f, .59f, .56f}, .6f, .5f);
    Mat ply = finish("wheel_enamel", {.55f, .55f, .53f}, .58f, .4f, 0, .3f);

    Loft hull{{
        {fs(.262f), .001f, 1.215f, 1.195f, 1.205f, 2, 2},
        {fs(.268f), .25f, 1.36f, 1.03f, 1.205f, 2.3f, 2.3f},
        {fs(.29f), .345f, 1.425f, .93f, 1.205f, 2.4f, 2.5f},
        {fs(.36f), .405f, 1.468f, .845f, 1.2f, 2.5f, 2.6f},
        {fs(.6f), .45f, 1.51f, .77f, 1.18f, 2.6f, 2.8f},
        {fs(1.05f), .492f, 1.555f, .68f, 1.15f, 2.7f, 3},
        {fs(1.5f), .525f, 1.605f, .625f, 1.15f, 2.8f, 3.4f},
        {fs(1.78f), .54f, 1.66f, .6f, 1.18f, 2.9f, 3.6f},
        {fs(2.1f), .549f, 1.915f, .59f, 1.24f, 3.2f, 3.8f},
        {fs(2.42f), .553f, 2.13f, .585f, 1.28f, 3.8f, 4},
        {fs(2.75f), .555f, 2.185f, .585f, 1.3f, 4.4f, 4},
        {fs(3.55f), .545f, 2.18f, .6f, 1.3f, 4.4f, 3.8f},
        {fs(3.85f), .525f, 2.11f, .625f, 1.28f, 3.8f, 3.6f},
        {fs(4.3f), .465f, 1.88f, .675f, 1.25f, 3.1f, 3.3f},
        {fs(4.75f), .4f, 1.71f, .74f, 1.23f, 2.8f, 3},
        {fs(5.5f), .305f, 1.6f, .85f, 1.24f, 2.7f, 2.8f},
        {fs(6.5f), .195f, 1.51f, .995f, 1.27f, 2.6f, 2.6f},
        {fs(7.4f), .108f, 1.43f, 1.12f, 1.29f, 2.4f, 2.4f},
        {fs(7.86f), .058f, 1.385f, 1.19f, 1.29f, 2.2f, 2.2f},
        {fs(7.94f), .002f, 1.3f, 1.28f, 1.29f, 2, 2},
    }};
    Foil wing{{{0, .055f, 2.195f, 1.63f, .12f, .02f, .026f},
               {2.55f, .055f, 2.272f, 1.63f, .12f, .02f, .026f},
               {5.5f, -.015f, 2.361f, 1.13f, .12f, .02f, -.022f}},
              .1f};
    float wing_x = fs(2.42f);

    Outline poly(std::vector<Vec2> v, float round) const {
        for (auto& p : v) p.x = fs(p.x);
        return {v, round};
    }
    Outline windshield = poly({{1.4f, 1.66f}, {1.9f, 1.662f}, {2.055f, 1.72f}, {2.36f, 2.04f}, {2.37f, 2.1f}, {2.35f, 2.5f}, {1.4f, 2.5f}}, .012f);
    Outline door_glass = poly({{2.16f, 1.545f}, {2.47f, 2.005f}, {2.9f, 2.015f}, {2.915f, 1.525f}}, .035f);
    Outline aft_glass = poly({{3.05f, 1.545f}, {3.035f, 2.01f}, {3.52f, 2}, {3.66f, 1.79f}, {3.6f, 1.57f}}, .035f);
    Outline rear_glass = poly({{3.93f, 2.5f}, {3.94f, 1.95f}, {4.12f, 1.79f}, {4.62f, 1.735f}, {4.9f, 1.76f}, {4.9f, 2.5f}}, .012f);
    Outline door = poly({{2.03f, 1.25f}, {2.03f, 1.55f}, {2.42f, 2.055f}, {2.95f, 2.065f}, {2.96f, 1.3f}, {2.9f, .74f}, {2.12f, .74f}}, .02f);

    float belt(float x) const { // Centreline of the side flash, rising toward the tail
        static const Curve c({{fs(8), 1.33f}, {fs(6.5f), 1.255f}, {fs(4.6f), 1.17f}, {fs(2), 1.16f}, {fs(.2f), 1.205f}});
        return c(x);
    }

    void fuselage() {
        auto r = group("Lofted fuselage and cowling", body);
        auto flash = [this](const Sample& s) { // Height above the flash centreline, tapering fore and aft
            float t = saturate((fs(.25f) - s.p.x) / 7.7f);
            return (s.p.z - belt(s.p.x)) / (.45f + .55f * std::sin(kPi * std::pow(t, .7f)));
        };
        auto line = [](Field f, float half) { return Zone{f, -half, half, 0}; };
        std::vector<Zone> z;
        auto mark = [&](Zone k, Mat m, PartId p = 0) {
            k.mat = m;
            k.part = p;
            z.push_back(k);
        };
        mark({flash, -.085f, .085f, 0}, stripe);
        mark({flash, -.135f, -.105f, 0}, pin);
        mark({flash, .105f, .127f, 0}, pin);
        // Anti-glare deck ahead of the windshield
        mark({[](const Sample& s) {
                  return std::max({std::abs(s.p.y) - .27f, s.p.x - fs(.55f), fs(1.9f) - s.p.x, 1.3f - s.p.z});
              },
              open_end, 0, 0},
             prop_back);
        for (float st : {.62f, 1.52f, 3.82f, 4.7f, 5.55f, 6.45f, 7.3f})
            mark(line([st](const Sample& s) { return s.p.x - fs(st); }, .0016f), seam, trim);
        mark(line([](const Sample& s) { // Cowl split line
                 return s.p.x > fs(1.52f) ? s.p.z - 1.16f - .02f * (s.p.x - fs(1.52f)) : .2f;
             }, .002f), seam, trim);
        mark(line(band_x(door), .0028f), seam, trim);
        mark(line(band_x(poly({{4.05f, .95f}, {4.05f, 1.42f}, {4.42f, 1.4f}, {4.42f, .98f}}, .02f)), .002f), seam, trim);
        // Cowl openings: twin cylinder inlets and the carburettor scoop
        z.push_back({ellipse_yz(.215f, 1.245f, .112f, .075f, fs(.34f)), open_end, 0, black, power, .11f, white});
        z.push_back({ellipse_yz(0, .985f, .115f, .052f, fs(.4f)), open_end, 0, black, power, .06f, white});
        z.push_back({[](const Sample& s) { // Lower cowl exit
                         return std::max({std::abs(s.p.y) - .23f, std::abs(s.p.x - fs(1.38f)) - .07f, s.p.z - .8f});
                     },
                     open_end, 0, black, power, .05f, white});
        for (auto* o : {&windshield, &door_glass, &aft_glass, &rear_glass}) {
            mark({band_x(*o), -.001f, .011f, 0}, seal, trim);
            z.push_back({band_x(*o), open_end, 0, glass, window, .005f, seal});
        }
        // Rear window centre post
        mark({[](const Sample& s) { return s.p.x < fs(3.8f) && s.p.z > 1.6f ? std::abs(s.p.y) - .012f : .1f; },
              open_end, 0, 0},
             white);
        r.skin(144, 360, hull, white, z);

        auto liner = group("Cabin shell", cabin);
        std::vector<Zone> voids;
        for (auto* o : {&windshield, &door_glass, &aft_glass, &rear_glass})
            voids.push_back({band_x(*o), open_end, .004f, hole});
        voids.push_back({[](const Sample& s) { return s.p.z - 1.48f; }, open_end, 0, panel_grey});
        Loft tub = hull;
        liner.skin(96, 110,
                   [&](float u, float v) {
                       float x = lerpf(fs(4.75f), fs(1.55f), v), a = (2 * u - 1) * kPi;
                       return Sample{tub.point(x, a), {}, {x, a}};
                   },
                   headliner, voids, {.offset = -.022f});
        for (float st : {1.6f, 4.74f}) { // Firewall and baggage bulkhead
            liner.skin(48, 6,
                       [&](float u, float v) {
                           Vec3 p = hull.point(fs(st), (2 * u - 1) * kPi), c{fs(st), 0, hull.mid(fs(st))};
                           return Sample{lerp(c, p, v * .97f), {}, {}};
                       },
                       st < 2 ? panel_grey : headliner, {}, {.closed = false});
        }
    }

    void cabin_fit() {
        auto r = group("Instrument panel and seats", cabin);
        r.box({fs(3.05f), 0, .7f}, {2.9f, .92f, .03f}, carpet);
        r.box({fs(1.93f), 0, 1.4f}, {.05f, .97f, .4f}, panel_grey, .012f);
        r.box({fs(1.84f), 0, 1.625f}, {.3f, 1.0f, .03f}, prop_back, .012f);
        for (float s : sides) { // Primary six, engine cluster and radio stack
            for (int i = 0; i < 6; i++) {
                Vec3 p{fs(1.957f), .4f - (i % 3) * .098f, 1.53f - (i / 3) * .098f};
                if (s < 0) p.y = -.17f - (i % 3) * .098f;
                if (s < 0 && i > 2) continue;
                r.rod(p, p - X * .006f, .044f, seal, 24);
                r.rod(p - X * .006f, p - X * .008f, .038f, dial, 24);
                float a = .7f + 1.1f * i;
                r.rod(p - X * .0095f, p - X * .0095f + Vec3{0, .03f * std::cos(a), .03f * std::sin(a)}, .0016f, ink, 5);
            }
        }
        for (int i = 0; i < 4; i++) r.box({fs(1.96f), .04f, 1.55f - i * .06f}, {.012f, .16f, .05f}, i % 2 ? dial : seal, .003f);
        r.box({fs(1.99f), 0, 1.24f}, {.1f, .16f, .18f}, panel_grey, .02f);
        for (int i = 0; i < 2; i++) r.rod({fs(1.95f), .03f - .06f * i, 1.28f}, {fs(2.05f), .03f - .06f * i, 1.28f}, .009f, i ? red_lens : black);
        for (float s : sides) {
            Vec3 c{fs(2.1f), s * .24f, 1.36f};
            r.rod(c, {fs(1.95f), s * .24f, 1.38f}, .013f, steel);
            r.tube({c + Vec3{0, .15f, .1f}, c + Vec3{0, .15f, -.02f}, c + Vec3{0, .1f, -.06f}, c + Vec3{0, 0, -.025f},
                    c + Vec3{0, -.1f, -.06f}, c + Vec3{0, -.15f, -.02f}, c + Vec3{0, -.15f, .1f}},
                   .0135f, black);
        }
        auto seat = [&](float st, float y, float w, float height) {
            auto a = r.local(at({fs(st), y, 0}));
            a.box({.0f, 0, 1.02f}, {.5f, w, .14f}, leather, .05f);
            auto back = a.local(at({-.25f, 0, 1.06f}) * Mat4::rotation_y(-.2f));
            back.box({0, 0, height * .5f}, {.11f, w, height}, leather, .045f);
            back.box({.055f, 0, height * .5f}, {.03f, w * .62f, height * .84f}, leather, .012f);
            a.box({0, 0, .83f}, {.4f, w * .8f, .24f}, black, .02f);
        };
        for (float s : sides) {
            seat(2.75f, s * .25f, .44f, .62f);
            r.rod({fs(3.06f), s * .32f, 1.62f}, {fs(3.08f), s * .32f, 1.74f}, .006f, steel);
            r.rod({fs(3.06f), s * .18f, 1.62f}, {fs(3.08f), s * .18f, 1.74f}, .006f, steel);
            r.box({fs(3.09f), s * .25f, 1.8f}, {.07f, .24f, .14f}, leather, .03f);
        }
        seat(3.72f, 0, .96f, .56f);
        for (float s : sides) r.box({fs(2.25f), s * .29f, 1.975f}, {.13f, .32f, .008f}, seal); // Sun visors
        r.tube({{fs(2.03f), 0, 1.68f}, {fs(2.2f), 0, 1.86f}, {fs(2.4f), 0, 2.06f}}, .008f, white); // Compass post
        r.box({fs(2.14f), 0, 1.84f}, {.05f, .06f, .055f}, black, .01f);
    }

    void wings() {
        auto r = group("Strut-braced wing", lift);
        const float hinge = .735f;
        auto corrugated = [&](float u, float v) {
            Sample s = wing(u, v);
            // Formed stiffening beads in the flap and aileron skins
            bool flap = s.q.y > .62f && s.q.y < 2.72f, aileron = s.q.y > 2.78f && s.q.y < 5.12f;
            float inside = smoothstep(hinge + .03f, hinge + .07f, s.q.x) * (1 - smoothstep(.94f, .985f, s.q.x));
            if (flap || aileron) s.p.z += s.s * .0042f * inside * std::pow(.5f + .5f * std::cos(kTwoPi * s.q.y / .105f), 3.f);
            return s;
        };
        std::vector<Zone> z;
        auto seamline = [&](Field f, float half) { z.push_back({f, -half, half, seam, trim}); };
        z.push_back({panel(wing, -.1f, .055f, 5.02f, 9), open_end, 0, stripe});
        z.push_back({panel(wing, -.1f, 2, 5.13f, 5.16f), open_end, 0, pin});
        z.push_back({panel(wing, -.1f, 2, 5.18f, 9), open_end, 0, stripe});
        seamline(panel(wing, hinge, 2, .6f, 2.74f), .005f);
        seamline(panel(wing, hinge, 2, 2.76f, 5.14f), .005f);
        seamline([this](const Sample& s) { return (s.q.x - .27f) * wing.chord(s.q.y); }, .0014f);
        seamline([this](const Sample& s) { return (s.q.x - .66f) * wing.chord(s.q.y); }, .0014f);
        for (float y : {.62f, 1.5f, 2.55f, 3.75f, 4.95f}) seamline([y](const Sample& s) { return s.q.y - y; }, .0013f);
        // Fuel filler, inspection covers and the landing light bay
        auto disc = [this](float c, float y, float radius, float side) {
            return Field([=, this](const Sample& s) {
                return s.s != side ? .1f : std::hypot((s.q.x - c) * wing.chord(s.q.y), s.q.y - y) - radius;
            });
        };
        z.push_back({disc(.3f, 1.95f, .062f, 1), open_end, 0, prop_back});
        z.push_back({disc(.3f, 1.95f, .04f, 1), open_end, 0, alloy, trim});
        for (float y : {1.1f, 2.1f, 3.2f, 4.3f}) seamline(disc(.5f, y, .07f, -1), .002f);
        for (float s : sides) {
            auto side = r.local(at({wing_x - .055f + .4075f, 0, 0}) * Mat4::scale({1, s, 1}));
            side.skin(88, 260, corrugated, white, z);
            auto a = r.local(Mat4::scale({1, s, 1}));
            Vec3 tip = {wing_x + .39f, 5.47f, 2.362f};
            a.as(lamp).skin(20, 12, [&](float u, float v) {
                float t = u * kTwoPi, b = kPi * (v - .5f);
                return Sample{tip + Vec3{.055f * std::sin(b), .035f * std::cos(b) * std::cos(t), .024f * std::cos(b) * std::sin(t)}, {}, {}};
            }, s > 0 ? red_lens : green_lens);
            // Lift strut with fairing cuffs
            Vec3 foot{fs(2.35f), .535f, .73f}, head{fs(2.42f), 2.52f, 2.2f};
            a.tube({foot, head}, .026f, white, .072f, X, .92f, 24);
            for (float t : {.018f, .975f}) {
                Vec3 p = lerp(foot, head, t);
                a.tube({p - normalize(head - foot) * .055f, p + normalize(head - foot) * .055f}, .036f, white, .085f, X, 1, 24);
            }
            a.as(trim).tube({{fs(2.45f), 2.35f, 2.19f}, {fs(2.45f), 2.35f, 2.115f}}, .008f, steel, .02f, X); // Tie-down ring
            for (float y : {2.9f, 3.85f, 4.8f}) { // Aileron hinges and static wicks
                Vec3 h = wing.point(.735f, y, -1).p;
                a.box({h.x + wing_x + .3525f, y, h.z - .006f}, {.09f, .014f, .03f}, white, .004f);
            }
            for (float y : {4.3f, 4.75f, 5.05f}) {
                Vec3 e = wing.point(1, y, 1).p + X * (wing_x + .3525f);
                a.as(trim).rod(e, e + Vec3{-.13f, .0f, -.004f}, .0022f, black, 5);
            }
            for (float y : {.62f, 1.06f, 1.5f, 2.02f, 2.55f, 3.15f, 3.75f, 4.35f, 4.95f}) { // Rib rivet rows
                std::vector<Vec3> row;
                for (float c = .05f; c < .72f; c += .06f) {
                    Vec3 p = wing.point(c, y + .012f, 1).p + X * (wing_x + .3525f);
                    p.y *= s;
                    row.push_back(p);
                }
                rivet(row, Z, .042f);
            }
        }
        // Stall-warning reed, pitot mast and cabin vents
        r.as(trim).tube({{fs(2.5f), 2.95f, 2.2f}, {fs(2.5f), 2.95f, 2.09f}, {fs(2.36f), 2.95f, 2.08f}}, .009f, alloy);
        r.as(trim).tube({{fs(3.4f), 0, 2.28f}, {fs(3.62f), 0, 2.56f}}, .007f, white, .03f, X, .6f); // VHF whip bases
        for (float s : sides) r.as(trim).tube({{fs(3.1f), s * .28f, 2.27f}, {fs(3.35f), s * .3f, 2.68f}}, .0045f, white);
        auto beacon = r.as(lamp).local(at({fs(3.0f), 0, 2.3f}));
        beacon.rod({}, Z * .05f, .035f, .022f, red_lens, 18);
    }

    void tail() {
        auto r = group("Empennage", lift);
        Foil plane({{0, 0, 0, 1.18f, .09f}, {.12f, 0, 0, 1.17f, .09f}, {1.7f, -.14f, 0, .8f, .08f}}, .09f);
        std::vector<Zone> z;
        z.push_back({panel(plane, .56f, 2, .1f, 1.66f), -.0045f, .0045f, seam, trim});
        z.push_back({panel(plane, -.1f, 2, 1.5f, 3), open_end, 0, stripe});
        z.push_back({panel(plane, .56f, 2, 1.47f, 1.485f), open_end, 0, pin});
        auto beads = [](const Foil& f, float from, float to) {
            return [&f, from, to](float u, float v) {
                Sample s = f(u, v);
                float in = smoothstep(.6f, .64f, s.q.x) * (1 - smoothstep(.93f, .98f, s.q.x));
                if (s.q.y > from && s.q.y < to)
                    s.p.z += s.s * .0036f * in * std::pow(.5f + .5f * std::cos(kTwoPi * s.q.y / .095f), 3.f);
                return s;
            };
        };
        for (float s : sides) {
            auto a = r.local(at({fs(6.98f), 0, 1.33f}) * Mat4::scale({1, s, 1}));
            a.skin(84, 130, beads(plane, .14f, 1.45f), white, z);
        }
        Foil fin({{0, .12f, 0, 1.3f, .09f}, {.3f, 0, 0, 1.12f, .09f}, {1.28f, -.66f, 0, .66f, .08f}}, .07f);
        std::vector<Zone> f;
        auto sweep = [&](float lo, float hi, Mat m) {
            f.push_back({[](const Sample& s) { return s.q.y + .55f * s.q.x; }, lo, hi, m});
        };
        sweep(.42f, .47f, pin);
        sweep(.52f, 1.02f, stripe);
        sweep(1.07f, 1.11f, pin);
        f.push_back({panel(fin, .6f, 2, .02f, 1.18f), -.005f, .005f, seam, trim});
        auto up = r.local(at({fs(6.92f), 0, 1.40f}) * Mat4::from_basis(X, Z, -Y, {}));
        up.skin(84, 110, beads(fin, .1f, 1.1f), white, f);
        // Dorsal fillet blends the fin root into the tailcone
        r.skin(28, 40,
               [&](float u, float v) {
                   float x = lerpf(fs(5.3f), fs(7.06f), v), a = (u - .5f) * kPi, rise = .26f * std::pow(v, 2.2f);
                   float base = hull.top(x) - .03f, w = lerpf(.02f, .046f, v);
                   return Sample{{x, w * std::sin(a), base + (rise + .032f) * std::pow(std::max(0.f, std::cos(a)), .8f)}, {}, {}};
               },
               white, {}, {.closed = false, .flip = true});
        r.as(lamp).rod({fs(8.0f), 0, 1.32f}, {fs(8.06f), 0, 1.32f}, .018f, .01f, clear_lens);
        r.as(lamp).rod({fs(7.85f), 0, 2.66f}, {fs(7.85f), 0, 2.735f}, .03f, .018f, red_lens, 18);
        r.as(trim).tube({{fs(7.55f), 0, 1.15f}, {fs(7.62f), 0, 1.06f}, {fs(7.7f), 0, 1.13f}}, .008f, steel); // Tail ring

        std::string n = registration("BCEFHKLPRSTUWX");
        for (float s : sides) {
            float length = n.size() * .139f;
            lettering(r, n, .165f, .026f, stripe, [&](float a, float h) {
                float x = s > 0 ? fs(4.95f) - a : fs(4.95f + length) + a;
                return hull.decal(x, 1.342f + .05f * (fs(4.95f) - x) + h, s);
            });
        }
    }

    void nose() {
        auto r = group("Propeller, spinner and exhaust", power);
        Vec3 hub{fs(.2f), 0, 1.205f};
        float phase = deg_to_rad(params.get_float("prop_angle_deg", 62));
        propeller(r, hub, .965f, 2, phase, .15f, prop_face, prop_back, prop_tip);
        std::vector<Vec2> shell;
        for (int i = 0; i <= 26; i++) {
            float t = i / 26.f;
            shell.push_back({-.055f + .27f * t, .163f * std::pow(std::max(0.f, 1 - std::pow(t, 1.8f)), .6f)});
        }
        r.local(at(hub)).lathe(shell, spinner, 64);
        r.local(at(hub)).lathe({{-.062f, 0}, {-.062f, .166f}, {-.05f, .166f}, {-.05f, .163f}}, alloy, 64);
        r.tube({{fs(1.2f), -.17f, .8f}, {fs(1.25f), -.175f, .66f}, {fs(1.36f), -.18f, .56f}}, .034f, exhaust, 0, X, 1, 20);
        r.as(trim).box({fs(1.0f), .47f, 1.4f}, {.12f, .05f, .003f}, seam);
        r.as(trim).tube({{fs(1.3f), .1f, .68f}, {fs(1.34f), .1f, .55f}}, .008f, steel);
        // Cylinder fins glimpsed through the inlets
        for (float s : sides)
            for (int i = 0; i < 6; i++)
                r.box({fs(.42f) - .012f * i, s * .22f, 1.245f}, {.003f, .2f, .13f}, steel, .001f);
        for (float s : sides) r.as(lamp).rod({fs(.36f), s * .055f, .895f}, {fs(.325f), s * .055f, .9f}, .042f, clear_lens, 24);
    }

    void fairing(Rig base, Vec3 hub, float length, float width, float height) {
        auto r = base.local(at(Y * hub.y));
        float f = hub.x + .42f * length, b = f - length;
        Loft pod({{f, .001f, hub.z + .02f, hub.z, hub.z + .01f, 2, 2},
                  {f - .02f * length, .3f * width, hub.z + .3f * height, hub.z - .25f * height, hub.z + .01f, 2, 2},
                  {f - .14f * length, .76f * width, hub.z + .75f * height, hub.z - .47f * height, hub.z + .02f, 2.2f, 2.4f},
                  {f - .36f * length, width, hub.z + height, hub.z - .52f * height, hub.z + .03f, 2.3f, 2.8f},
                  {f - .62f * length, .78f * width, hub.z + .92f * height, hub.z - .4f * height, hub.z + .06f, 2.2f, 2.5f},
                  {f - .86f * length, .32f * width, hub.z + .66f * height, hub.z + .02f * height, hub.z + .09f, 2, 2.1f},
                  {b, .004f, hub.z + .5f * height, hub.z + .42f * height, hub.z + .46f * height, 2, 2}});
        float cut = hub.z - .5f * height;
        std::vector<Zone> z{{[=](const Sample& s) { return s.p.z - hub.z - .1f * height; }, open_end, .0f, stripe},
                            {[=](const Sample& s) { return s.p.z - hub.z - .1f * height; }, .008f, .024f, pin},
                            {[=](const Sample& s) { return s.p.z - cut; }, open_end, .004f, black}};
        r.skin(64, 90, pod, white, z);
    }

    void undercarriage() {
        auto r = group("Tricycle landing gear", gear);
        for (float s : sides) {
            auto a = r.local(Mat4::scale({1, s, 1}));
            Vec3 hub{fs(2.98f), 1.27f, .208f};
            wheel(a, hub, .222f, .155f, .083f, 1, ply);
            a.tube({{fs(2.86f), .4f, .66f}, {fs(2.88f), .62f, .56f}, {fs(2.93f), .92f, .37f}, {fs(2.98f), 1.16f, .225f}},
                   .017f, white, .062f, X, .62f, 20);
            a.box({fs(2.98f), 1.17f, .215f}, {.1f, .03f, .1f}, steel, .01f);
            fairing(a, hub, .92f, .118f, .235f);
            a.as(trim).tube({{fs(3.0f), .7f, .54f}, {fs(3.04f), 1.1f, .3f}}, .005f, black); // Brake line
            a.box({fs(2.55f), .66f, .53f}, {.2f, .15f, .012f}, black); // Boarding step
            a.tube({{fs(2.55f), .5f, .68f}, {fs(2.55f), .64f, .535f}}, .009f, white, .02f, X);
        }
        Vec3 nose{fs(1.2f), 0, .168f};
        wheel(r, nose, .178f, .125f, .066f, 1, ply);
        fairing(r, nose, .78f, .1f, .205f);
        r.tube({{fs(1.24f), 0, .72f}, {fs(1.2f), 0, .4f}}, .03f, white, 0, X, 1, 20);
        r.tube({{fs(1.2f), 0, .42f}, {fs(1.19f), 0, .3f}}, .021f, chrome, 0, X, 1, 20);
        r.tube({{fs(1.27f), 0, .55f}, {fs(1.36f), 0, .45f}, {fs(1.26f), 0, .34f}}, .009f, steel, .02f, Y);
    }

    void pavement() {
        Mat yellow = marking("edge_paint", {.42f, .24f, .022f}, .46f);
        Mat tar = finish("crack_sealant", {.018f, .018f, .019f}, .03f, .55f);
        auto rect = [](float x0, float x1, float y0, float y1) {
            return Field([=](const Sample& s) {
                float rough = .006f * gradient_noise(s.p * 23);
                return std::max({x0 - s.p.x, s.p.x - x1, y0 - s.p.y, s.p.y - y1}) + rough;
            });
        };
        std::vector<Zone> marks;
        // Saw-cut utility patch in newer asphalt, sealed around its edge
        auto fresh = asset.custom_materials.get(mat_id(B::AsphaltWeathered));
        fresh.name = asset.asset_name + "/patch_asphalt";
        fresh.reflectance = Spectrum12::from_rgb_and_nir({.034f, .034f, .035f}, .05f);
        Mat patch = asset.custom_materials.register_material(fresh);
        Field repair = rect(fs(1.75f), fs(-.35f), 1.75f, 3.5f);
        marks.push_back({repair, open_end, 0, patch, ground});
        marks.push_back({repair, -.02f, .025f, tar, ground});
        marks.push_back({rect(-20, fs(1.0f), -.075f, .075f), open_end, 0, yellow, ground});
        marks.push_back({rect(fs(3.06f), fs(2.91f), -1.95f, 1.95f), open_end, 0, yellow, ground});
        marks.push_back({rect(fs(1.15f), fs(1.0f), -.55f, .55f), open_end, 0, yellow, ground});
        Vec3 o = Rng(seed.child("cracks")).unit_sphere() * 11;
        for (int i = 0; i < 2; i++)
            marks.push_back({[=](const Sample& s) {
                                 float a = i ? s.p.x + .4f * s.p.y : s.p.y - .3f * s.p.x;
                                 return a + (i ? 2.9f : -3.3f) + .5f * fbm(s.p * .5f + o * float(i + 1), 4);
                             },
                             -.022f, .022f, tar, ground});
        apron(mat_id(B::AsphaltWeathered), .55f, marks, "Tie-down apron");

        auto r = group("Tie-down gear", trim);
        Mat rope = finish("tie_down_rope", {.38f, .33f, .23f}, .46f, .9f);
        Mat cast = finish("cast_anchor", {.12f, .1f, .085f}, .16f, .7f, .5f);
        auto anchor = [&](Vec3 top, Vec3 foot) {
            r.rod(foot - Z * .05f, foot + Z * .006f, .085f, cast, 28);
            r.tube({foot + Vec3{-.045f, 0, 0}, foot + Vec3{-.03f, 0, .05f}, foot + Vec3{.03f, 0, .05f}, foot + Vec3{.045f, 0, 0}},
                   .008f, steel);
            Vec3 eye = foot + Z * .05f, mid = lerp(eye, top, .5f) - Z * .035f;
            r.tube({eye, mid, top}, .0075f, rope, 0, X, 1, 8, 6);
            r.tube({top, lerp(top, eye, .12f) + X * .025f, lerp(top, eye, .3f) + X * .012f}, .0085f, rope, 0, X, 1, 8);
            r.tube({eye, foot + Vec3{.12f, .05f, .012f}, foot + Vec3{.26f, -.02f, .009f}, foot + Vec3{.3f, .13f, .009f}, foot + Vec3{.17f, .2f, .009f}},
                   .0075f, rope, 0, Z, 1, 8, 6);
        };
        for (float s : sides) anchor({fs(2.45f), s * 2.35f, 2.115f}, {fs(2.7f), s * 2.75f, 0});
        anchor({fs(7.62f), 0, 1.06f}, {fs(7.95f), 0, 0});
        Mat chock_paint = enamel("chock_yellow", {.42f, .26f, .02f}, .47f, .3f);
        chock(r, {fs(2.98f), 1.27f, 0}, 0, chock_paint);
        chock(r, {fs(2.98f), -1.27f, 0}, 0, chock_paint);
    }

    void build() {
        fuselage();
        cabin_fit();
        wings();
        tail();
        nose();
        undercarriage();
        if (params.get_float("apron", 1) > 0) pavement();
        auto& hint = asset.terrain_hint;
        hint.preferred_target_z = 1.25f;
        hint.preferred_camera_dist = 12;
        finalize(767, white, [this](Vec3 p, Vec3 n, SurfaceAttrs& t) {
            if (p.z < .001f) {
                float oil = bell((p.x - fs(1.0f)) / .35f) * bell(p.y / .28f) * smoothstep(-.1f, .4f, gradient_noise(p * 5));
                float roll = (bell((std::abs(p.y) - 1.27f) / .09f) + bell(p.y / .07f)) * smoothstep(fs(2.6f), fs(3.2f), p.x);
                t.color_jitter -= .8f * oil + .5f * roll * smoothstep(-.3f, .4f, gradient_noise(p * Vec3{.7f, 6, 1}));
                t.moisture += .25f * oil;
                return;
            }
            // Exhaust and oil track aft along the belly, dust rises off the mains
            float belly = saturate(-n.z) * smoothstep(1.3f, .7f, p.z) * bell(p.y / .5f);
            float plume = bell((p.y + .15f) / .16f) * smoothstep(fs(1.3f), fs(1.7f), p.x) * std::exp((p.x - fs(1.4f)) * .4f);
            t.wear += wear * (.35f * belly + 1.1f * saturate(belly * plume)) + .4f * wear * std::exp(-p.z * 5);
            t.drip_factor = .25f * wear * saturate(1 - std::abs(n.z)) * smoothstep(1.7f, 1.4f, p.z);
        });
    }
};

bool generate(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& asset) {
    asset = {};
    asset.asset_name = "single_engine_cessna_plane";
    asset.category = "vehicle.aircraft";
    float scale = clampf(params.get_float("scale", 1), .5f, 2);
    Skyhawk plane{{asset, seed, env, params,
                   Mat4::rotation_z(deg_to_rad(params.get_float("heading_deg", 124))) * Mat4::scale(scale)}};
    plane.build();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("single_engine_cessna_plane", "vehicle.aircraft",
                    "High-wing four-seat piston aircraft tied down on an asphalt apron", generate)
