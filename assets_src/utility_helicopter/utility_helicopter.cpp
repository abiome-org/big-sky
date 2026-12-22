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
constexpr float datum = 5.05f;
float fs(float station) { return datum - station; }

struct UtilityHelicopter : Airframe {
    std::string scheme = params.get_string("livery", "blue");
    Vec3 main_rgb = scheme == "red" ? Vec3{.3f, .018f, .012f} : scheme == "green" ? Vec3{.02f, .075f, .035f} : Vec3{.012f, .046f, .15f};
    Mat upper = enamel("upper_livery", main_rgb, scheme == "red" ? .42f : .14f);
    Mat white = enamel("lower_white", {.65f, .645f, .625f}, .68f);
    Mat yellow = enamel("cheatline_yellow", {.56f, .31f, .02f}, .6f);
    Mat glass = acrylic("cockpit_acrylic", {.82f, .87f, .86f});
    Mat tinted = acrylic("cabin_acrylic", {.42f, .47f, .47f});
    Mat skylight = acrylic("green_skylight", {.13f, .36f, .24f});
    Mat antiglare = finish("antiglare_black", {.014f, .014f, .014f}, .022f, .72f);
    Mat dark = finish("graphite_equipment", {.045f, .047f, .05f}, .065f, .5f);
    Mat grey = finish("transmission_grey", {.2f, .205f, .205f}, .24f, .45f, 0, .15f);
    Mat blade_skin = finish("rotor_blade_grey", {.062f, .064f, .066f}, .085f, .6f);
    Mat erosion = finish("erosion_strip", {.42f, .42f, .42f}, .45f, .36f, .8f);
    Mat blade_white = finish("rotor_tip_white", {.56f, .55f, .52f}, .57f, .5f);
    Mat blade_yellow = finish("rotor_band_yellow", {.5f, .27f, .018f}, .53f, .5f);
    Mat liner = finish("cabin_liner", {.2f, .2f, .195f}, .25f, .82f);
    Mat fabric = finish("seat_fabric", {.036f, .042f, .05f}, .19f, .9f);
    Mat harness = finish("harness_webbing", {.15f, .026f, .018f}, .3f, .85f);
    Mat screen = finish("display_glass", {.008f, .012f, .016f}, .012f, .08f, 0, .9f);
    Mat symbology = finish("display_symbology", {.03f, .19f, .16f}, .1f, .3f);
    Mat exhaust_dark = finish("sooted_exhaust", {.035f, .029f, .025f}, .06f, .68f, .35f);

    Loft hull{{
        {fs(0), .001f, 1.255f, 1.245f, 1.25f, 2, 2},
        {fs(.03f), .15f, 1.36f, 1.12f, 1.25f, 2, 2},
        {fs(.2f), .42f, 1.52f, .93f, 1.24f, 2.1f, 2.2f},
        {fs(.55f), .72f, 1.68f, .78f, 1.22f, 2.2f, 2.5f},
        {fs(.95f), .93f, 1.82f, .7f, 1.22f, 2.3f, 2.8f},
        {fs(1.4f), 1.08f, 2.12f, .665f, 1.28f, 2.4f, 3.1f},
        {fs(1.9f), 1.19f, 2.42f, .655f, 1.38f, 2.6f, 3.4f},
        {fs(2.4f), 1.25f, 2.56f, .65f, 1.45f, 2.8f, 3.6f},
        {fs(3.2f), 1.28f, 2.6f, .65f, 1.5f, 3, 3.8f},
        {fs(5.4f), 1.28f, 2.6f, .65f, 1.5f, 3, 3.8f},
        {fs(6.3f), 1.18f, 2.58f, .74f, 1.6f, 2.9f, 3.4f},
        {fs(7.1f), .92f, 2.55f, 1.0f, 1.8f, 2.7f, 2.9f},
        {fs(7.9f), .62f, 2.52f, 1.36f, 1.98f, 2.4f, 2.5f},
        {fs(8.8f), .44f, 2.51f, 1.64f, 2.08f, 2.2f, 2.3f},
        {fs(10.5f), .34f, 2.53f, 1.86f, 2.19f, 2.1f, 2.2f},
        {fs(12.6f), .245f, 2.57f, 2.08f, 2.32f, 2.1f, 2.1f},
        {fs(14.1f), .18f, 2.6f, 2.21f, 2.4f, 2, 2},
        {fs(14.55f), .1f, 2.54f, 2.3f, 2.42f, 2, 2},
        {fs(14.66f), .002f, 2.43f, 2.41f, 2.42f, 2, 2},
    }};
    Loft cowl{{
        {fs(3.0f), .001f, 2.51f, 2.49f, 2.5f, 2, 2},
        {fs(3.06f), .32f, 2.68f, 2.35f, 2.5f, 2.3f, 2},
        {fs(3.3f), .56f, 2.88f, 2.3f, 2.5f, 2.6f, 2},
        {fs(3.8f), .76f, 3.1f, 2.3f, 2.5f, 3, 2},
        {fs(4.6f), .87f, 3.25f, 2.3f, 2.5f, 3.3f, 2},
        {fs(5.6f), .9f, 3.28f, 2.3f, 2.5f, 3.3f, 2},
        {fs(6.5f), .82f, 3.2f, 2.3f, 2.5f, 3, 2},
        {fs(7.3f), .62f, 3.02f, 2.3f, 2.5f, 2.6f, 2},
        {fs(8.1f), .38f, 2.8f, 2.3f, 2.5f, 2.3f, 2},
        {fs(8.9f), .16f, 2.61f, 2.35f, 2.47f, 2, 2},
        {fs(9.1f), .002f, 2.5f, 2.46f, 2.48f, 2, 2},
    }};

    Outline poly(std::vector<Vec2> v, float round) const {
        for (auto& p : v) p.x = fs(p.x);
        return {v, round};
    }
    Outline windshield = poly({{.4f, 1.785f}, {1.12f, 1.79f}, {1.36f, 1.86f}, {1.86f, 2.28f}, {1.98f, 2.44f}, {1.98f, 3}, {.4f, 3}}, .02f);
    Outline chin = poly({{.36f, 1.2f}, {.62f, 1.3f}, {1.02f, 1.29f}, {1.13f, 1.16f}, {1.0f, .93f}, {.62f, .92f}}, .05f);
    Outline crew_glass = poly({{1.5f, 1.45f}, {1.52f, 1.84f}, {1.96f, 2.21f}, {2.6f, 2.24f}, {2.62f, 1.44f}}, .05f);
    std::vector<Outline> cabin_glass{poly({{3.12f, 1.5f}, {3.12f, 2.16f}, {3.92f, 2.16f}, {3.92f, 1.5f}}, .08f),
                                     poly({{4.2f, 1.5f}, {4.2f, 2.16f}, {4.98f, 2.16f}, {4.98f, 1.5f}}, .08f),
                                     poly({{5.42f, 1.58f}, {5.42f, 2.12f}, {5.92f, 2.1f}, {5.98f, 1.6f}}, .07f)};
    Outline crew_door = poly({{1.4f, .95f}, {1.38f, 1.88f}, {1.9f, 2.33f}, {2.74f, 2.36f}, {2.74f, .86f}}, .04f);
    Outline cabin_door = poly({{2.9f, .84f}, {2.9f, 2.36f}, {5.14f, 2.36f}, {5.14f, .84f}}, .05f);

    float sweep(float x) const { // Livery break climbs from the chin to the boom
        static const Curve c({{fs(14.4f), 2.62f}, {fs(12), 2.38f}, {fs(9), 2.02f}, {fs(6.4f), 1.42f}, {fs(4), 1.19f}, {fs(1.5f), 1.2f}, {fs(0), 1.29f}});
        return c(x);
    }

    void fuselage() {
        auto r = group("Lofted hull and tailboom", body);
        Field rise = [this](const Sample& s) { return s.p.z - sweep(s.p.x); };
        std::vector<Zone> z{{rise, open_end, 0, white}, {rise, 0, .075f, yellow}, {rise, .1f, .118f, white}};
        auto line = [&](Field f, float half) { z.push_back({f, -half, half, seam, trim}); };
        z.push_back({[](const Sample& s) { return std::max({std::abs(s.p.y) - .42f, fs(1.2f) - s.p.x, 1.42f - s.p.z}); },
                     open_end, 0, antiglare});
        for (float st : {6.55f, 7.35f, 8.8f, 10.4f, 12.0f, 13.2f}) line([st](const Sample& s) { return s.p.x - fs(st); }, .0024f);
        line([](const Sample& s) { return s.p.x > fs(.62f) ? s.p.x - fs(.6f) : .1f; }, .0024f);
        line(band_x(crew_door), .005f);
        line(band_x(cabin_door), .006f);
        line(band_x(poly({{5.75f, .98f}, {5.75f, 1.4f}, {6.45f, 1.5f}, {6.45f, 1.1f}}, .04f)), .0035f);
        z.push_back({[](const Sample& s) { return std::max({std::abs(s.p.z - 2.42f) - .022f, fs(6.6f) - s.p.x, s.p.x - fs(2.9f)}); },
                     open_end, 0, alloy, trim, .012f, dark}); // Sliding door rail
        auto pane = [&](Field f, Mat m) {
            z.push_back({f, -.001f, .022f, seal, trim});
            z.push_back({f, open_end, 0, m, window, .008f, seal});
        };
        pane(band_x(windshield), glass);
        pane([this](const Sample& s) { return std::max(chin(s.p.x, s.p.z), .17f - std::abs(s.p.y)); }, glass);
        pane(band_x(crew_glass), glass);
        for (auto& o : cabin_glass) pane(band_x(o), tinted);
        pane([](const Sample& s) {
            return s.p.z < 2.2f ? .1f : std::max(std::abs(std::abs(s.p.y) - .55f) - .27f, std::abs(s.p.x - fs(2.5f)) - .22f);
        }, skylight);
        z.push_back({[](const Sample& s) { return s.p.x > fs(2.05f) && s.p.z > 1.75f ? std::abs(s.p.y) - .028f : .1f; },
                     open_end, 0, upper});
        r.skin(176, 420, hull, upper, z);

        auto inner = group("Cockpit and cabin shell", cabin);
        std::vector<Zone> voids{{band_x(windshield), open_end, .006f, hole}, {band_x(crew_glass), open_end, .006f, hole},
                                {[this](const Sample& s) { return std::max(chin(s.p.x, s.p.z), .15f - std::abs(s.p.y)); }, open_end, .006f, hole}};
        for (auto& o : cabin_glass) voids.push_back({band_x(o), open_end, .006f, hole});
        voids.push_back({[](const Sample& s) {
                             return s.p.z < 2.2f ? .1f : std::max(std::abs(std::abs(s.p.y) - .55f) - .27f, std::abs(s.p.x - fs(2.5f)) - .22f);
                         }, open_end, .004f, hole});
        inner.skin(112, 130,
                   [&](float u, float v) {
                       float x = lerpf(fs(6.1f), fs(.12f), v), a = (2 * u - 1) * kPi;
                       return Sample{hull.point(x, a), {}, {x, a}};
                   },
                   liner, voids, {.offset = -.035f});
        inner.skin(48, 6,
                   [&](float u, float v) {
                       Vec3 p = hull.point(fs(6.05f), (2 * u - 1) * kPi), c{fs(6.05f), 0, hull.mid(fs(6.05f))};
                       return Sample{lerp(c, p, v * .96f), {}, {}};
                   },
                   liner, {}, {.closed = false});

        std::string n = registration("ACEFHKLNPRSTUW");
        float height = .3f, length = n.size() * .252f;
        for (float s : sides) {
            lettering(r, n, height, .036f, white, [&](float a, float h) {
                float x = s > 0 ? fs(9.4f) - a : fs(9.4f + length) + a;
                return hull.decal(x, 2.13f + .035f * (fs(9.4f) - x) + h * .75f, s);
            });
            // Door handles, steps and hinges
            for (float st : {2.62f, 3.02f}) {
                Vec3 p = hull.flank(fs(st), 1.28f);
                p.y *= s;
                r.as(trim).box(p, {.14f, .03f, .035f}, dark, .008f);
            }
            for (float zc : {1.12f, 1.66f}) {
                Vec3 p = hull.flank(fs(1.4f), zc);
                p.y *= s;
                r.as(trim).box(p, {.1f, .035f, .06f}, upper, .008f);
            }
        }
        // Rivet rows on boom frames and roof edges
        for (float st : {8.8f, 9.6f, 10.4f, 11.2f, 12.0f, 12.8f})
            for (float s : sides) {
                std::vector<Vec3> row;
                for (int i = 0; i <= 10; i++) row.push_back(hull.point(fs(st) + .02f, s * (.25f + .22f * i)));
                rivet(row, Y * s, .055f);
            }
    }

    void cockpit() {
        auto r = group("Crew stations and cabin seating", cabin);
        r.box({fs(3.6f), 0, .84f}, {4.9f, 2.25f, .05f}, dark);
        r.box({fs(1.22f), 0, 1.5f}, {.12f, 1.5f, .5f}, antiglare, .03f);
        r.box({fs(1.12f), 0, 1.77f}, {.42f, 1.62f, .035f}, antiglare, .015f);
        for (int i = 0; i < 4; i++) {
            float y = .57f - i * .38f;
            r.box({fs(1.288f), y, 1.58f}, {.014f, .29f, .24f}, seal, .006f);
            r.box({fs(1.297f), y, 1.58f}, {.006f, .25f, .2f}, screen, .002f);
            for (int k = 0; k < 4; k++)
                r.box({fs(1.301f), y - .06f + .035f * k, 1.53f + .032f * ((k * 7 + i * 3) % 4)}, {.002f, .024f, .006f + .012f * (k % 3)}, symbology, 0);
        }
        r.box({fs(1.75f), 0, 1.16f}, {.95f, .3f, .55f}, antiglare, .04f);
        for (int i = 0; i < 6; i++) r.box({fs(1.42f + .12f * i), 0, 1.442f}, {.09f, .23f, .012f}, i % 2 ? seal : screen, .003f);
        for (float s : sides) {
            auto a = r.local(at({fs(2.12f), s * .52f, 0}));
            a.box({0, 0, 1.22f}, {.5f, .5f, .13f}, fabric, .05f);
            a.box({0, 0, 1.02f}, {.34f, .4f, .3f}, dark, .03f);
            for (float d : sides) a.box({-.05f, d * .28f, 1.32f}, {.4f, .05f, .16f}, dark, .02f);
            auto back = a.local(at({-.25f, 0, 1.26f}) * Mat4::rotation_y(-.17f));
            back.box({0, 0, .36f}, {.12f, .5f, .72f}, fabric, .05f);
            back.box({-.055f, 0, .36f}, {.05f, .54f, .76f}, dark, .02f);
            back.box({0, 0, .82f}, {.09f, .27f, .2f}, fabric, .04f);
            for (float d : sides) back.box({.066f, d * .1f, .4f}, {.006f, .045f, .64f}, harness, 0);
            // Cyclic, collective and pedals
            a.tube({{.36f, 0, .88f}, {.33f, 0, 1.16f}, {.24f, 0, 1.3f}, {.25f, 0, 1.44f}}, .014f, dark);
            a.box({.25f, 0, 1.48f}, {.045f, .05f, .11f}, antiglare, .015f);
            a.tube({{-.1f, .33f, .95f}, {.22f, .33f, 1.16f}}, .016f, dark);
            a.rod({.2f, .33f, 1.15f}, {.3f, .33f, 1.21f}, .024f, antiglare);
            for (float d : sides) a.box({.72f, d * .12f, 1.0f}, {.03f, .1f, .16f}, steel, .006f);
        }
        for (float st : {3.3f, 5.35f}) // Facing crashworthy benches
            for (int i = 0; i < 4; i++) {
                auto a = r.local(at({fs(st), -.81f + .54f * i, 0}) * Mat4::rotation_z(st < 4 ? kPi : 0));
                a.box({0, 0, 1.2f}, {.42f, .46f, .08f}, fabric, .03f);
                a.box({-.22f, 0, 1.6f}, {.07f, .44f, .76f}, fabric, .03f);
                for (float d : sides) {
                    a.rod({.16f, d * .2f, .86f}, {-.2f, d * .2f, 1.18f}, .012f, steel);
                    a.box({-.18f, d * .09f, 1.62f}, {.006f, .04f, .7f}, harness, 0);
                }
            }
    }

    void engines() {
        auto r = group("Transmission and engine cowling", power);
        std::vector<Zone> z;
        auto line = [&](Field f, float half) { z.push_back({f, -half, half, seam, trim}); };
        for (float st : {3.75f, 4.95f, 6.25f, 7.2f}) line([st](const Sample& s) { return s.p.x - fs(st); }, .003f);
        line([](const Sample& s) { return s.p.z - 2.72f; }, .003f);
        // Screened side intakes, oil cooler grilles and aft louvres
        Outline intake = poly({{3.98f, 2.8f}, {4.05f, 3.02f}, {4.72f, 3.06f}, {4.74f, 2.8f}}, .05f);
        Outline cooler = poly({{5.3f, 2.8f}, {5.3f, 3.02f}, {5.95f, 3.0f}, {5.95f, 2.8f}}, .03f);
        z.push_back({band_x(intake), 0, .025f, dark, trim});
        z.push_back({band_x(intake), open_end, 0, black, 0, .16f, dark});
        for (int i = 0; i < 6; i++)
            z.push_back({[cooler, i](const Sample& s) {
                             return std::max(cooler(s.p.x, s.p.z), std::abs(s.p.x - fs(5.36f + .11f * i)) - .036f);
                         }, open_end, 0, black, 0, .03f, dark});
        for (int i = 0; i < 5; i++)
            z.push_back({[i](const Sample& s) {
                             return std::max({std::abs(s.p.x - fs(7.45f + .085f * i)) - .022f, std::abs(std::abs(s.p.y) - .24f) - .13f, 2.7f - s.p.z});
                         }, open_end, 0, black, 0, .02f, dark});
        r.skin(112, 220, cowl, upper, z);
        for (float s : sides) {
            // Woven intake screens
            auto flank = [&](float st, float zc) {
                Vec3 p = cowl.flank(fs(st), zc);
                p.y = s * (p.y - .012f);
                return p;
            };
            for (int i = 0; i < 17; i++) {
                float st = 4.0f + .045f * i;
                r.tube({flank(st, 2.76f), flank(st, 2.9f), flank(st, 3.06f)}, .0035f, steel, 0, X, 1, 5, 2);
            }
            for (int i = 0; i < 7; i++) {
                float zc = 2.785f + .042f * i;
                r.tube({flank(3.97f, zc), flank(4.36f, zc), flank(4.76f, zc)}, .0035f, steel, 0, Z, 1, 5, 2);
            }
            // Upswept exhaust ejectors, sooted at the lip
            Vec3 a{fs(6.2f), s * .42f, 3.0f}, b{fs(6.75f), s * .5f, 3.2f}, c{fs(7.3f), s * .62f, 3.33f};
            Vec3 dir = normalize(c - b);
            r.tube({a, b, c}, .215f, exhaust, .19f, Z, 1, 36, 12);
            auto f = Basis::from_normal(dir);
            auto lip = r.local(Mat4::from_basis(dir, f.bitangent, -f.tangent, c));
            lip.lathe({{-.02f, .222f}, {.03f, .228f}}, exhaust, 40);
            lip.skin(40, 14, [&](float u, float v) {
                float t = u * kTwoPi, q = lerpf(.228f, .15f, v);
                return Sample{{.03f - .5f * v, q * std::sin(t), q * std::cos(t)}, {}, {}};
            }, exhaust_dark, {}, {.closed = false});
            lip.rod({-.4f, 0, 0}, {-.39f, 0, 0}, .19f, black, 32);
        }
        for (float st : {4.2f, 5.2f, 6.0f})
            for (float s : sides) {
                Vec3 p = cowl.crown(fs(st), s * .62f);
                r.as(trim).box(p, {.1f, .035f, .02f}, steel, .004f); // Cowl latches
            }
    }

    void rotor() {
        auto r = group("Main rotor mast and hub", power);
        float top = 3.86f;
        r.rod({0, 0, 3.2f}, {0, 0, 3.36f}, .3f, .2f, grey, 36);
        r.rod({0, 0, 3.3f}, {0, 0, top + .12f}, .078f, steel, 28);
        // Non-rotating and rotating swashplates with scissor links
        r.local(at({0, 0, 3.47f}) * Mat4::rotation_y(-kHalfPi)).lathe({{0, .1f}, {0, .27f}, {.045f, .27f}, {.05f, .1f}}, grey, 40);
        r.local(at({0, 0, 3.53f}) * Mat4::rotation_y(-kHalfPi)).lathe({{0, .09f}, {0, .23f}, {.04f, .24f}, {.055f, .09f}}, alloy, 40);
        for (int i = 0; i < 3; i++) {
            float a = kTwoPi * i / 3 + .4f;
            Vec3 d{std::cos(a), std::sin(a), 0};
            r.tube({d * .24f + Z * 3.24f, d * .245f + Z * 3.47f}, .017f, chrome);
        }
        const int blades = 4;
        float phase = deg_to_rad(params.get_float("rotor_phase_deg", 27));
        r.rod({0, 0, top - .07f}, {0, 0, top + .07f}, .2f, grey, 36);
        r.rod({0, 0, top + .07f}, {0, 0, top + .14f}, .13f, .1f, alloy, 28);
        for (int i = 0; i < blades; i++) {
            float a = phase + kTwoPi * i / blades;
            Vec3 d{std::cos(a), std::sin(a), 0}, t = cross(Z, d), c = Z * top;
            auto arm = r.local(Mat4::from_basis(d, t, Z, c));
            arm.tube({{.1f, 0, 0}, {.42f, 0, .0f}, {.78f, 0, -.006f}}, .042f, grey, .095f, Y, .8f, 20);
            arm.rod({.36f, 0, 0}, {.5f, 0, 0}, .1f, .085f, rubber, 24); // Elastomeric bearing
            for (float s : sides) arm.box({.72f, 0, s * .055f}, {.3f, .15f, .022f}, steel, .008f);
            arm.tube({{.44f, .1f, -.02f}, {.42f, .235f, -.03f}}, .022f, steel, .04f, X);
            arm.tube({{.42f, .235f, -.04f}, {.1f, .22f, -.33f}}, .013f, steel); // Pitch-change link
            arm.rod({.42f, -.13f, -.03f}, {.75f, -.13f, -.03f}, .028f, chrome); // Lead-lag damper
            arm.rod({.55f, -.13f, -.03f}, {.77f, -.13f, -.03f}, .036f, dark);
        }
        auto blades_rig = group("Main rotor blades", lift);
        rotor_blades(blades_rig, {{0, 0, top}, 7, .72f, .4f, .34f, blades, phase}, blade_skin, blade_yellow, blade_white, erosion, power, steel);
    }

    void tail() {
        auto r = group("Tail surfaces and tail rotor", lift);
        Foil fin({{0, .25f, 0, 1.4f, .13f}, {.35f, 0, 0, 1.15f, .14f}, {1.62f, -.78f, 0, .72f, .13f}}, .07f);
        auto slant = [](const Sample& s) { return s.q.y + .62f * s.q.x; };
        std::vector<Zone> f{{slant, .78f, .9f, yellow}, {slant, .94f, 1.5f, white},
                            {[](const Sample& s) { return s.q.x - .66f; }, -.004f, .004f, seam, trim}};
        r.local(at({fs(13.25f), 0, 2.48f}) * Mat4::from_basis(X, Z, -Y, {})).skin(72, 100, fin, upper, f);
        Foil stab({{0, 0, 0, .78f, .13f, -.02f}, {1.55f, -.08f, 0, .62f, .12f, -.02f}}, .04f);
        std::vector<Zone> z{{[](const Sample& s) { return s.q.y; }, 1.28f, 9, yellow}, {[](const Sample& s) { return s.q.y; }, 1.22f, 1.245f, white}};
        Foil plate({{-.32f, -.12f, 0, .42f, .07f}, {0, 0, 0, .66f, .07f}, {.42f, -.24f, 0, .4f, .07f}}, .04f);
        for (float s : sides) {
            r.local(at({fs(11.7f), 0, 2.26f}) * Mat4::scale({1, s, 1})).skin(64, 60, stab, upper, z);
            r.local(at({fs(11.72f), s * 1.545f, 2.26f}) * Mat4::from_basis(X, Z, -Y, {})).skin(48, 40, plate, white);
            r.as(lamp).rod({fs(11.95f), s * 1.56f, 2.3f}, {fs(11.95f), s * 1.605f, 2.3f}, .035f, .022f, s > 0 ? red_lens : green_lens, 16);
        }
        // Tractor tail rotor on the port side of the fin
        Vec3 hub{fs(14.35f), .34f, 3.72f};
        auto t = r.as(power);
        t.rod({hub.x, 0, hub.z}, {hub.x, .2f, hub.z}, .13f, .1f, grey, 28);
        t.rod({hub.x, .15f, hub.z}, {hub.x, .4f, hub.z}, .035f, steel, 20);
        t.box({hub.x, .34f, hub.z}, {.16f, .1f, .34f}, steel, .02f);
        propeller(t.local(at({hub.x, .34f, hub.z}) * Mat4::rotation_z(kHalfPi)), {}, 1.3f, 2, deg_to_rad(params.get_float("tail_rotor_phase_deg", 62)),
                  .24f, blade_skin, blade_skin, blade_yellow);
        t.tube({{fs(13.0f), .06f, 2.62f}, {fs(14.1f), .07f, 3.55f}}, .05f, grey, .08f, X); // Drive shaft cover
        for (float st : {9.6f, 10.6f, 11.6f, 12.5f}) t.box({fs(st), 0, hull.top(fs(st)) + .03f}, {.12f, .16f, .09f}, grey, .02f);
        t.skin(20, 60, [&](float u, float v) {
            float x = lerpf(fs(13.2f), fs(8.7f), v), a = (u - .5f) * kPi;
            return Sample{{x, .085f * std::sin(a), hull.top(x) - .02f + .1f * std::cos(a)}, {}, {}};
        }, upper, {}, {.closed = false, .flip = false});
        t.tube({{fs(13.9f), 0, 2.28f}, {fs(14.2f), 0, 1.98f}, {fs(14.6f), 0, 1.9f}}, .02f, steel); // Tail stinger
        r.as(lamp).rod({fs(14.2f), 0, 4.06f}, {fs(14.2f), 0, 4.15f}, .035f, .022f, red_lens, 18);
    }

    void skids() {
        auto r = group("Tubular skid gear", gear);
        for (float s : sides) {
            float y = s * 1.38f;
            r.tube({{fs(1.55f), y, .4f}, {fs(1.72f), y, .2f}, {fs(1.98f), y, .078f}, {fs(2.35f), y, .054f}, {fs(4.0f), y, .054f}, {fs(6.3f), y, .054f}},
                   .054f, dark, 0, Y, 1, 20, 6);
            for (float st : {2.75f, 5.55f}) {
                r.tube({{fs(st), s * .2f, .63f}, {fs(st), s * .72f, .6f}, {fs(st), s * 1.1f, .42f}, {fs(st), s * 1.32f, .17f}, {fs(st), y, .06f}},
                       .042f, dark, .06f, X, 1, 20, 6);
                r.rod({fs(st) - .13f, y, .054f}, {fs(st) + .13f, y, .054f}, .066f, steel, 20); // Saddle clamps
                r.box({fs(st), s * .72f, .62f}, {.22f, .2f, .07f}, grey, .015f);
            }
            r.box({fs(3.4f), y, .012f}, {1.9f, .07f, .022f}, steel, .006f); // Wear shoes
            r.box({fs(5.3f), y, .012f}, {1.3f, .07f, .022f}, steel, .006f);
            r.tube({{fs(2.78f), s * 1.13f, .4f}, {fs(3.3f), s * 1.42f, .46f}, {fs(4.9f), s * 1.42f, .46f}, {fs(5.52f), s * 1.13f, .4f}}, .026f, dark, .05f, X, 1, 16);
            for (int i = 0; i < 9; i++) r.box({fs(3.35f + .19f * i), s * 1.42f, .49f}, {.06f, .13f, .008f}, steel, 0);
        }
        auto t = r.as(trim);
        // Wire-strike cutters, pitot heads, searchlight, antennas and hoist
        t.box({fs(2.22f), 0, 2.68f}, {.3f, .012f, .26f}, dark, .003f);
        t.tube({{fs(2.35f), 0, 2.55f}, {fs(2.0f), 0, 2.86f}}, .016f, dark, .03f, X);
        t.tube({{fs(1.0f), 0, .7f}, {fs(.75f), 0, .43f}}, .014f, dark, .04f, X);
        for (float s : sides) t.tube({{fs(.72f), s * .5f, 1.6f}, {fs(.6f), s * .52f, 1.72f}, {fs(.36f), s * .52f, 1.73f}}, .012f, alloy);
        r.as(lamp).rod({fs(1.6f), .32f, .6f}, {fs(1.48f), .32f, .56f}, .1f, .115f, dark, 24);
        r.as(lamp).rod({fs(1.485f), .32f, .562f}, {fs(1.475f), .32f, .558f}, .104f, clear_lens, 24);
        t.tube({{fs(7.0f), 0, 1.02f}, {fs(7.22f), 0, .72f}}, .008f, white, .05f, X, .6f);
        t.tube({{fs(9.9f), 0, 1.8f}, {fs(10.05f), 0, 1.52f}}, .008f, white, .045f, X, .6f);
        t.tube({{fs(8.9f), .1f, 2.66f}, {fs(9.1f), .1f, 3.15f}}, .007f, white, .03f, X, .5f);
        t.tube({{fs(3.55f), -1.12f, 2.52f}, {fs(3.55f), -1.5f, 2.68f}, {fs(3.55f), -1.78f, 2.6f}}, .035f, grey, .05f, X);
        t.rod({fs(3.76f), -1.45f, 2.67f}, {fs(3.34f), -1.45f, 2.67f}, .105f, grey, 28);
        t.rod({fs(3.55f), -1.74f, 2.58f}, {fs(3.55f), -1.74f, 2.3f}, .004f, steel, 6);
        t.tube({{fs(3.55f), -1.74f, 2.31f}, {fs(3.6f), -1.74f, 2.25f}, {fs(3.55f), -1.74f, 2.19f}, {fs(3.51f), -1.74f, 2.24f}}, .009f, steel);
        for (float s : sides) t.tube({{fs(3.0f), s * .7f, 2.56f}, {fs(3.12f), s * .74f, 2.64f}, {fs(5.0f), s * .95f, 2.6f}, {fs(5.12f), s * .95f, 2.52f}}, .014f, steel);
    }

    void pavement() {
        Mat white_line = marking("road_paint", {.5f, .49f, .45f}, .5f);
        Mat yellow_line = marking("edge_paint", {.43f, .25f, .022f}, .47f);
        std::vector<Zone> marks;
        Vec3 c{-1.2f, 0, 0};
        Mat border = finish("marking_border", {.018f, .018f, .018f}, .027f, .75f);
        Field ring = [=](const Sample& s) { return std::abs(length(s.p - c) - 5.6f) - .2f; };
        Field letter = [=](const Sample& s) { // Pad identifier faces the approach
            float x = std::abs(s.p.x - c.x), y = std::abs(s.p.y);
            float legs = std::max(std::abs(y - 1.95f) - .28f, x - 2.6f), bar = std::max(x - .28f, y - 1.95f);
            return std::min(legs, bar) + .006f * gradient_noise(s.p * 17);
        };
        marks.push_back({ring, open_end, .09f, border, ground});
        marks.push_back({ring, open_end, 0, yellow_line, ground});
        marks.push_back({letter, open_end, .11f, border, ground});
        marks.push_back({letter, open_end, 0, white_line, ground});
        apron(mat_id(B::WeatheredConcrete), .5f, marks, "Concrete helipad", 4.5f);
    }

    void build() {
        fuselage();
        cockpit();
        engines();
        rotor();
        tail();
        skids();
        if (params.get_float("apron", 1) > 0) pavement();
        auto& hint = asset.terrain_hint;
        hint.preferred_target_z = 1.9f;
        hint.preferred_camera_dist = 16;
        finalize(3300, white, [this](Vec3 p, Vec3 n, SurfaceAttrs& t) {
            if (p.z < .001f) {
                float drip = bell((p.x + .8f) / 1.1f) * bell(p.y / .5f) * smoothstep(.05f, .5f, gradient_noise(p * 4));
                float scrape = bell((std::abs(p.y) - 1.38f) / .1f) * smoothstep(-2.f, -1.4f, p.x) * smoothstep(3.8f, 3.2f, p.x);
                t.color_jitter -= .8f * drip + .35f * scrape;
                t.moisture += .3f * drip;
                return;
            }
            // Turbine soot settles on the boom behind the ejectors
            float soot = smoothstep(fs(7.2f), fs(8.2f), p.x) * std::exp(.28f * (p.x - fs(8.2f)) * (p.x < fs(8.2f) ? 1 : 0)) *
                         saturate(.3f + .9f * n.z) * smoothstep(2.1f, 2.5f, p.z);
            float belly = saturate(-n.z) * smoothstep(1.2f, .66f, p.z);
            t.wear += wear * (.75f * soot + .4f * belly) + .3f * wear * std::exp(-p.z * 4);
            t.drip_factor = .2f * wear * saturate(1 - std::abs(n.z));
        });
    }
};

bool generate(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& asset) {
    asset = {};
    asset.asset_name = "utility_helicopter";
    asset.category = "vehicle.aircraft";
    float scale = clampf(params.get_float("scale", 1), .5f, 2);
    UtilityHelicopter craft{{asset, seed, env, params,
                             Mat4::rotation_z(deg_to_rad(params.get_float("heading_deg", 124))) * Mat4::scale(scale)}};
    craft.build();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("utility_helicopter", "vehicle.aircraft",
                    "Medium twin-turbine utility helicopter with a four-blade rotor on a concrete helipad", generate)
