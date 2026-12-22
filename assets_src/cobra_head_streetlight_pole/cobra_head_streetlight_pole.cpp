#include "sierra/geom_ops.hpp"
#include "sierra/plugin.hpp"

#include <algorithm>
#include <cmath>
#include <list>
#include <string>
#include <vector>

namespace {
using namespace sierra;
using B = BuiltinMaterial;
using D = MicroDetailType;
using Mat = MaterialId;
using Poly = std::vector<Vec2>;

constexpr Vec3 X{1, 0, 0}, Y{0, 1, 0}, Z{0, 0, 1};
constexpr float sides[] = {-1, 1};

float sq(float x) {
    return x * x;
}

// Placement with +Z on the axis. Level axes snap to exactly zero slope, since
// rounding there would flip the tangent frame from one compiler to another.
Mat4 stand(Vec3 p, Vec3 axis) {
    axis = normalize(axis);
    if (std::abs(axis.z) < 1e-5f) axis.z = 0;
    auto b = Basis::from_normal(axis);
    return Mat4::from_basis(b.tangent, b.bitangent, b.normal, p);
}

Vec3 radial(float a, float r = 1) {
    return {r * std::cos(a), r * std::sin(a), 0};
}

Poly rounded_rect(float w, float h, float r, int n = 6) {
    Poly p;
    for (int k = 0; k < 4; ++k) {
        Vec2 c{(k == 0 || k == 3 ? 1 : -1) * (w * .5f - r), (k < 2 ? 1 : -1) * (h * .5f - r)};
        for (int i = 0; i <= n; ++i) {
            float a = kHalfPi * (k + float(i) / n);
            p.push_back(c + Vec2{r * std::cos(a), r * std::sin(a)});
        }
    }
    return p;
}

// Single-stroke lettering on a 4 x 6 cell. Digit pairs are x, y; a space lifts
// the pen. Round-capped strokes approximate the FHWA Series D alphabet.
const char* glyph(char c) {
    switch (c) {
    case 'A': return "002640 1232";
    case 'B': return "00063645443303 3342413000";
    case 'C': return "4536160501103041";
    case 'D': return "00062644422000";
    case 'E': return "46060040 0333";
    case 'F': return "460600 0333";
    case 'G': return "45361605011030414323";
    case 'H': return "0006 4046 0343";
    case 'I': return "2026";
    case 'J': return "4641301001";
    case 'K': return "0006 4603 1440";
    case 'L': return "060040";
    case 'M': return "0006234640";
    case 'N': return "00064046";
    case 'O':
    case '0': return "100105163645413010";
    case 'P': return "00063645443303";
    case 'Q': return "100105163645413010 2240";
    case 'R': return "00063645443303 2340";
    case 'S': return "453616050413334241301001";
    case 'T': return "0646 2026";
    case 'U': return "060110304146";
    case 'V': return "062046";
    case 'W': return "0610243046";
    case 'X': return "0046 0640";
    case 'Y': return "062346 2320";
    case 'Z': return "06460040";
    case '1': return "152620";
    case '2': return "05163645430040";
    case '3': return "05163645443323 334241301001";
    case '4': return "30360242";
    case '5': return "460603334241301001";
    case '6': return "453616050110304142331302";
    case '7': return "064610";
    case '8': return "13040516364544331302011030414233";
    case '9': return "011030414536160504133344";
    case '-': return "1333";
    default: return "";
    }
}

// Shop floor for one mesh. All dimensions are metres in the current frame.
struct Frame {
    Mesh& m;
    PartId part;
    Mat4 xf{};

    Frame as(PartId id) const { return {m, id, xf}; }
    Frame with(const Mat4& t) const { return {m, part, xf * t}; }
    Frame at(Vec3 p) const { return with(Mat4::translation(p)); }
    // Sign-shop frame: +X reads left to right, +Y up, +Z toward the viewer.
    Frame facing(Vec3 p, Vec3 n) const {
        n = normalize(n);
        Vec3 right = normalize(cross(Z, n));
        return with(Mat4::from_basis(right, cross(n, right), n, p));
    }
    Frame aimed(Vec3 p, Vec3 axis) const { return with(stand(p, axis)); }

    void add(const Mesh& piece, float tint = 0) const { geom_ops::append_mesh(m, piece, xf, tint); }

    void box(Vec3 p, Vec3 size, Mat mat, float bevel = .002f, float tint = 0) const {
        at(p).add(geom_ops::make_beveled_box(size * .5f, bevel, mat, part), tint);
    }
    void rod(Vec3 a, Vec3 b, float r, Mat mat, int n = 18, float end = -1) const {
        aimed(a, b - a).add(geom_ops::make_cylinder(r, end < 0 ? r : end, length(b - a), n, 1, mat, part));
    }
    void ring(Vec3 a, Vec3 b, float inner, float outer, Mat mat, int n = 32) const {
        aimed(a, b - a).add(geom_ops::make_hollow_cylinder(inner, outer, length(b - a), n, 1, mat, part));
    }
    void bend(const std::vector<Vec3>& path, const std::vector<float>& r, Mat mat, int n = 16, int steps = 5) const {
        Poly section;
        for (int i = 0; i < n; ++i) {
            Vec3 d = radial(kTwoPi * i / n);
            section.push_back({d.x, d.y});
        }
        std::vector<SweepKnot> knots;
        for (size_t i = 0; i < path.size(); ++i) knots.push_back({path[i], Vec2(r[std::min(i, r.size() - 1)])});
        SweepOptions o;
        o.steps_per_span = steps;
        o.cap_ends = true;
        o.material = mat;
        o.part = part;
        if (std::abs(normalize(path[1] - path[0]).z) > .9f) o.up = Y;
        add(geom_ops::sweep_profile(section, knots, o));
    }

    // Rows of a surface, split wherever the section turns sharply so machined
    // edges stay crisp while rolled edges shade continuously.
    template <class Point>
    void skin(int rows, int columns, bool wrap, Mat mat, Point point, float crease = .82f) const {
        std::vector<std::vector<Vec3>> p(rows);
        for (int j = 0; j < rows; ++j)
            for (int i = 0; i < columns; ++i) p[j].push_back(point(j, i));
        Mesh piece;
        piece.default_material = mat;
        piece.default_part = part;
        int spans = wrap ? columns : columns - 1;
        auto emit = [&](int j) {
            piece.positions.insert(piece.positions.end(), p[j].begin(), p[j].end());
        };
        auto direction = [&](int j) {
            Vec3 best;
            for (int i = 0; i < columns; i += std::max(1, columns / 8))
                if (Vec3 d = p[j + 1][i] - p[j][i]; length_sq(d) > 1.0001f * length_sq(best)) best = d;
            return normalize(best);
        };
        emit(0);
        for (int j = 0; j + 1 < rows; ++j) {
            if (j && dot(direction(j - 1), direction(j)) < crease) emit(j);
            uint32_t base = piece.positions.size() - columns;
            emit(j + 1);
            for (int i = 0; i < spans; ++i) {
                uint32_t a = base + i, b = base + (i + 1) % columns, d = a + columns, c = b + columns;
                auto face = [&](uint32_t u, uint32_t v, uint32_t w) {
                    auto& q = piece.positions;
                    if (length_sq(cross(q[v] - q[u], q[w] - q[u])) > 1e-18f)
                        piece.indices.insert(piece.indices.end(), {u, v, w});
                };
                face(a, b, c);
                face(a, c, d);
            }
        }
        geom_ops::compute_tangents(piece);
        add(piece);
    }

    // Turned section, bottom to top, as (radius, height).
    void lathe(const Poly& section, Mat mat, int n = 48) const {
        lathe(section, mat, n, [](float, int) { return 1.f; });
    }
    template <class Shape> void lathe(const Poly& section, Mat mat, int n, Shape shape) const {
        skin(section.size(), n, true, mat, [&](int j, int i) {
            float a = kTwoPi * i / n;
            return radial(a, section[j].x * shape(a, j)) + Z * section[j].y;
        });
    }

    // Flat plate from an outline that is star-shaped about `hub`, back face at z = 0.
    void plate(const Poly& edge, float gauge, Mat mat, Vec2 hub = {}) const {
        Mesh piece;
        piece.default_material = mat;
        piece.default_part = part;
        uint32_t n = edge.size();
        for (float z : {gauge, 0.f}) {
            uint32_t base = piece.positions.size();
            piece.positions.push_back({hub.x, hub.y, z});
            for (Vec2 q : edge) piece.positions.push_back({q.x, q.y, z});
            for (uint32_t i = 0; i < n; ++i) {
                uint32_t a = base + 1 + i, b = base + 1 + (i + 1) % n;
                if (z == 0) std::swap(a, b);
                piece.indices.insert(piece.indices.end(), {base, a, b});
            }
            if (gauge <= 0) break;
        }
        for (uint32_t i = 0; gauge > 0 && i < n; ++i) {
            Vec2 a = edge[i], b = edge[(i + 1) % n];
            uint32_t k = piece.positions.size();
            piece.positions.insert(piece.positions.end(),
                                   {{a.x, a.y, 0}, {b.x, b.y, 0}, {b.x, b.y, gauge}, {a.x, a.y, gauge}});
            piece.indices.insert(piece.indices.end(), {k, k + 1, k + 2, k, k + 2, k + 3});
        }
        geom_ops::compute_tangents(piece);
        add(piece);
    }

    // Round-capped stripe of film lying on the z = 0 plane.
    void stroke(Vec2 a, Vec2 b, float half, Mat mat) const {
        Poly p;
        float heading = std::atan2(b.y - a.y, b.x - a.x);
        for (int k = 0; k < 2; ++k)
            for (int i = 0; i <= 6; ++i) {
                Vec3 d = radial(heading + (k ? kHalfPi : -kHalfPi) + kPi * i / 6, half);
                p.push_back((k ? a : b) + Vec2{d.x, d.y});
            }
        plate(p, 0, mat, (a + b) * .5f);
    }
    static float text_width(const std::string& s, float size) { return (s.size() * 5.7f - 1.7f) * size / 6; }
    // Hand each pen segment of a centered line of lettering to `draw`.
    template <class Draw> static void letters(const std::string& s, Vec2 center, float size, Draw draw) {
        float k = size / 6;
        Vec2 p = center - Vec2{text_width(s, size), size} * .5f;
        auto finish = [&](Poly line) {
            // Cut only the 45 degree elbows, so bowls turn round and stems stay square.
            for (int pass = 0; pass < 2 && line.size() > 2; ++pass) {
                bool loop = length(line.front() - line.back()) < 1e-6f;
                Poly next;
                if (!loop) next.push_back(line.front());
                for (size_t i = loop ? 0 : 1; i + 1 < line.size(); ++i) {
                    Vec2 a = i ? line[i - 1] : line[line.size() - 2], b = line[i], c = line[i + 1];
                    if (dot(b - a, c - b) > .65f * length(b - a) * length(c - b)) {
                        next.push_back(b + (a - b) * .27f);
                        next.push_back(b + (c - b) * .27f);
                    } else next.push_back(b);
                }
                next.push_back(loop ? next.front() : line.back());
                line.swap(next);
            }
            for (size_t i = 1; i < line.size(); ++i) draw(line[i - 1], line[i]);
        };
        for (char c : s) {
            Poly line;
            for (const char* q = glyph(c); *q;) {
                if (*q == ' ') {
                    finish(line);
                    line.clear();
                    ++q;
                    continue;
                }
                line.push_back(p + Vec2{(q[0] - '0') * k, (q[1] - '0') * k});
                q += 2;
            }
            finish(line);
            p.x += 5.7f * k;
        }
    }
    void text(const std::string& s, Vec2 center, float size, Mat mat, float weight = .085f) const {
        letters(s, center, size, [&](Vec2 a, Vec2 b) { stroke(a, b, weight * size, mat); });
    }
};

// Convex island plan with filleted corners, sampled counterclockwise by arc length.
struct Outline {
    struct Station {
        Vec2 p, inward;
        float s;
    };
    std::vector<Station> line;

    Outline(const Poly& corners, const std::vector<float>& fillet) {
        size_t n = corners.size();
        auto unit = [](Vec2 v) { return v / length(v); };
        for (size_t i = 0; i < n; ++i) {
            Vec2 c = corners[i], in = unit(c - corners[(i + n - 1) % n]), on = unit(corners[(i + 1) % n] - c);
            float turn = std::acos(clampf(dot(in, on), -1, 1)), r = fillet[i], t = r * std::tan(turn * .5f);
            Vec2 center = c - in * t + Vec2{-in.y, in.x} * r;
            int steps = std::max(2, int(turn * r / .11f));
            for (int k = 0; k <= steps; ++k) {
                float a = std::atan2(-in.x, in.y) + turn * k / steps;
                Vec2 d{std::cos(a), std::sin(a)};
                line.push_back({center + d * r, d * -1.f, 0});
            }
        }
        line.push_back(line.front());
        for (size_t i = 1; i < line.size(); ++i) line[i].s = line[i - 1].s + length(line[i].p - line[i - 1].p);
    }
    float span() const { return line.back().s; }
    Station sample(float s) const {
        auto it = std::lower_bound(line.begin() + 1, line.end() - 1, s, [](auto& a, float v) { return a.s < v; });
        auto a = it[-1], b = *it;
        float t = saturate((s - a.s) / std::max(1e-6f, b.s - a.s));
        Vec2 n = a.inward + (b.inward - a.inward) * t;
        return {a.p + (b.p - a.p) * t, n / length(n), s};
    }
    Poly inset(float d) const {
        Poly p;
        for (size_t i = 0; i + 1 < line.size(); ++i)
            if (Vec2 q = line[i].p + line[i].inward * d; p.empty() || length(q - p.back()) > 1e-4f) p.push_back(q);
        if (length(p.front() - p.back()) < 1e-4f) p.pop_back();
        return p;
    }
    // Signed distance in from the curb face.
    float depth(Vec2 q) const {
        float d = 1e9f;
        for (size_t i = 0; i + 1 < line.size(); ++i) d = std::min(d, dot(q - line[i].p, line[i].inward));
        return d;
    }
};

Poly clip(Poly in, const Poly& mask) {
    for (size_t k = 0; k < mask.size() && !in.empty(); ++k) {
        Vec2 a = mask[k], e = mask[(k + 1) % mask.size()] - a;
        auto side = [&](Vec2 p) { return e.x * (p.y - a.y) - e.y * (p.x - a.x); };
        Poly kept;
        for (size_t i = 0; i < in.size(); ++i) {
            Vec2 p = in[i], q = in[(i + 1) % in.size()];
            float u = side(p), v = side(q);
            if (u >= 0) kept.push_back(p);
            if ((u >= 0) != (v >= 0)) kept.push_back(p + (q - p) * (u / (u - v)));
        }
        in.swap(kept);
    }
    Poly clean;
    for (Vec2 p : in)
        if (clean.empty() || length(p - clean.back()) > 2e-4f) clean.push_back(p);
    while (clean.size() > 1 && length(clean.front() - clean.back()) < 2e-4f) clean.pop_back();
    return clean.size() < 3 ? Poly{} : clean;
}

struct Yard {
    AssetGeometry& out;
    Seed seed;
    EnvState env;
    const AssetParams& params;
    std::list<Mesh> shops;
    Vec3 grain;

    Yard(AssetGeometry& asset, Seed root, const EnvState& state, const AssetParams& p)
        : out(asset), seed(root), env(state), params(p), grain(Rng(root.child("grain")).unit_sphere() * 23) {}

    Frame shop(const char* name, PartId part) {
        auto& m = shops.emplace_back();
        m.name = name;
        m.default_part = part;
        return {m, part};
    }

    Mat finish(const char* name, B base, Vec3 rgb, float nir, float rough, float metal = 0, float coat = 0) {
        auto m = out.custom_materials.get(mat_id(base));
        m.name = name;
        m.reflectance = Spectrum12::from_rgb_and_nir(rgb, nir);
        m.roughness = rough;
        m.metallic = metal;
        m.coat_weight = coat;
        m.coat_roughness = rough * .5f;
        m.weathering_tint = rgb * .45f + Vec3{.034f, .029f, .022f};
        if (metal > .3f) {
            m.mat_class = MaterialClass::Conductor;
            m.thermal_emissivity = .45f;
        } else {
            m.mat_class = MaterialClass::OpaqueDielectric;
            m.anisotropy = 0;
        }
        if (base == B::DefaultNeutral) {
            m.roughness_variation = .06f;
            m.moisture_darkening = .12f;
        }
        return out.custom_materials.register_material(m);
    }

    uint32_t stock(Prototype p) {
        uint32_t id = out.instances.size();
        out.instances.emplace_back().prototype_index = out.add_prototype(std::move(p));
        return id;
    }
    template <class Build> uint32_t stock(const char* name, PartId part, Build build) {
        Prototype p;
        p.name = name;
        Mesh m;
        m.name = name;
        m.default_part = part;
        build(Frame{m, part});
        p.meshes.push_back(std::move(m));
        return stock(std::move(p));
    }
    void place(uint32_t id, const Mat4& xf, const InstanceState& st = {}) { out.instances[id].add(xf, st); }

    // Anchor stud with leveling nut, washer and hex nut; the origin sits on the plate.
    uint32_t anchor_stud(PartId part, Mat steel, float r) {
        return stock("Anchor rod, washer and hex nut", part, [&](Frame f) {
            f.rod({}, Z * (.18f * r), 2.1f * r, steel, 28);
            f.lathe({{1.72f * r, .18f * r}, {1.72f * r, 1.75f * r}, {1.45f * r, 1.98f * r}, {0, 1.98f * r}}, steel, 6);
            Poly thread{{r, 1.9f * r}};
            for (int i = 0; i < 9; ++i) {
                thread.push_back({r, (2.f + .21f * i) * r});
                thread.push_back({.88f * r, (2.1f + .21f * i) * r});
            }
            thread.push_back({.78f * r, 4.f * r});
            thread.push_back({0, 4.f * r});
            f.lathe(thread, steel, 14);
        });
    }
    uint32_t hex_bolt(PartId part, Mat steel) {
        return stock("Hex-head bolt", part, [&](Frame f) {
            f.rod({}, Z * .15f, 1.12f, steel, 18);
            f.lathe({{.98f, .15f}, {.98f, .62f}, {.82f, .76f}, {0, .76f}}, steel, 6);
        });
    }
    void bolt(uint32_t id, const Mat4& frame, Vec3 p, Vec3 n, float r) {
        InstanceState st;
        Vec3 w = frame.transform_point(p);
        float rust = smoothstep(.35f, .85f, value_noise(w * 11 + grain) * (.45f + env.weathering));
        st.tint_scale = lerp(Vec3(1), {.72f, .40f, .22f}, rust * env.age);
        place(id, frame * stand(p, n) * Mat4::scale(r), st);
    }

    // Barrier curb with an integral gutter pan, saw-cut every ten feet.
    template <class Height> void curb(Frame f, const Outline& plan, Mat mat, float gutter, float width, Height top) {
        float span = plan.span();
        int bays = std::max(2, int(std::round(span / 3.05f)));
        std::vector<std::pair<float, float>> cuts;
        for (int k = 0; k < bays; ++k) {
            float s0 = span * k / bays, s1 = span * (k + 1) / bays;
            for (auto [d, cut] : {std::pair{.0f, 1.f}, {.003f, 1.f}, {.0055f, 0.f}}) cuts.push_back({s0 + d, cut});
            int n = std::max(2, int((s1 - s0) / .14f));
            for (int i = 1; i < n; ++i) cuts.push_back({lerpf(s0, s1, float(i) / n), 0});
            for (auto [d, cut] : {std::pair{.0055f, 0.f}, {.003f, 1.f}}) cuts.push_back({s1 - d, cut});
        }
        const Poly section{{width, -.30f},   {width, -.012f}, {width - .008f, 0},   {.052f, 0},      {.036f, -.004f},
                           {.023f, -.014f},  {.016f, -.032f}, {0, -1},              {-.012f, -2},    {-gutter, -3},
                           {-gutter - .006f, -4}, {-gutter - .006f, -.30f}};
        f.skin(section.size(), cuts.size(), true, mat, [&](int j, int i) {
            auto [s, cut] = cuts[i];
            auto st = plan.sample(s);
            Vec2 q = section[j];
            Vec2 xy = st.p + st.inward * q.x;
            float h = top(st.p + st.inward * .05f), z;
            if (q.y == -1) z = .022f;
            else if (q.y == -2) z = .010f;
            else if (q.y == -3) z = .014f;
            else if (q.y == -4) z = .008f;
            else z = q.y < -.1f ? q.y : std::max(.013f, h + q.y);
            float chip = .0022f * gradient_noise(Vec3{xy.x, xy.y, z} * 9 + grain);
            bool face = j > 1 && j < 9;
            Vec2 at = xy + st.inward * (face ? cut * .006f + chip : 0);
            return Vec3{at.x, at.y, z - (q.y > -2.5f && q.y > -.1f ? .007f * cut : q.y <= -2 && q.y >= -3 ? .006f * cut : 0)};
        }, .9f);
    }

    struct Tone {
        Vec3 rgb;
        float nir;
    };

    // Convex infill following the graded surface.
    template <class Height> void bed(Frame f, const Poly& edge, float pitch, Mat mat, Height top) {
        Vec2 lo(1e9f), hi(-1e9f);
        for (Vec2 p : edge) {
            lo = {std::min(lo.x, p.x), std::min(lo.y, p.y)};
            hi = {std::max(hi.x, p.x), std::max(hi.y, p.y)};
        }
        Mesh m;
        m.default_material = mat;
        m.default_part = f.part;
        for (float y = lo.y; y < hi.y; y += pitch)
            for (float x = lo.x; x < hi.x; x += pitch) {
                auto cell = clip({{x, y}, {x + pitch, y}, {x + pitch, y + pitch}, {x, y + pitch}}, edge);
                uint32_t base = m.positions.size();
                for (Vec2 p : cell) {
                    m.positions.push_back({p.x, p.y, top(p)});
                    constexpr float e = .03f;
                    m.normals.push_back(normalize(Vec3{top(p - Vec2{e, 0}) - top(p + Vec2{e, 0}),
                                                       top(p - Vec2{0, e}) - top(p + Vec2{0, e}), 2 * e}));
                }
                for (uint32_t k = 2; k < cell.size(); ++k)
                    m.indices.insert(m.indices.end(), {base, base + k - 1, base + k});
            }
        geom_ops::compute_tangents(m);
        f.add(m);
    }

    // Thermoplastic marking. Tires expose the asphalt through the binder, so
    // the film is a reflectance blend rather than a hard-edged decal.
    void marking(Mesh& m, PartId part, Mat paint, Vec2 lo, Vec2 hi, Vec3 rgb, float nir, float z = .0045f) {
        constexpr float pitch = .022f;
        int nx = std::max(2, int((hi.x - lo.x) / pitch)), ny = std::max(2, int((hi.y - lo.y) / pitch));
        uint32_t base = m.positions.size();
        for (int j = 0; j <= ny; ++j)
            for (int i = 0; i <= nx; ++i) {
                Vec3 p{lerpf(lo.x, hi.x, float(i) / nx), lerpf(lo.y, hi.y, float(j) / ny), z};
                float edge = std::min({p.x - lo.x, hi.x - p.x, p.y - lo.y, hi.y - p.y});
                float patch = fbm(p * 1.7f + grain, 3), chip = gradient_noise(p * 19 + grain) + .6f * gradient_noise(p * 47);
                float loss = smoothstep(.62f, 1.05f, .55f * env.weathering + .75f * patch + .62f * chip + .24f * smoothstep(.03f, 0, edge));
                float dirt = 1 - .22f * env.weathering * (.6f + patch);
                m.positions.push_back(p + Vec3{.0025f * chip * (edge <= 1e-4f), .0025f * chip * (edge <= 1e-4f), 0});
                m.normals.push_back(Z);
                m.uvs.push_back({p.x, p.y});
                m.vertex_albedo.push_back(Vec4(lerp(rgb * dirt, Vec3(.062f), loss), lerpf(nir * dirt, .085f, loss)));
                if (i == nx || j == ny) continue;
                uint32_t a = base + j * (nx + 1) + i, b = a + 1, d = a + nx + 1, c = d + 1;
                m.indices.insert(m.indices.end(), {a, b, c, a, c, d});
                for (int k = 0; k < 2; ++k) {
                    m.face_materials.push_back(paint);
                    m.face_parts.push_back(part);
                }
            }
    }

    // Overbanded crack sealant wandering along a thermal split.
    void sealant(Frame f, Mat tar, Vec2 a, Vec2 b, int index) {
        Rng r(seed.child("sealant", index));
        float phase = r.range(0, 40), half = r.range(.024f, .038f);
        Vec2 d = b - a, n = Vec2{-d.y, d.x} / length(d);
        int count = std::max(8, int(length(d) / .05f));
        f.skin(4, count + 1, false, tar, [&](int j, int i) {
            float t = float(i) / count, s = t * length(d);
            float wander = .16f * gradient_noise({s * .9f, phase, 0}) + .05f * gradient_noise({s * 4.1f, phase, 3});
            float w = half * (1 + .45f * gradient_noise({s * 7, phase, j * 3.f})) * smoothstep(0, .06f, std::min(t, 1 - t));
            constexpr float across[] = {1, .72f, -.72f, -1};
            Vec2 p = a + d * t + n * (wander + across[3 - j] * w);
            return Vec3{p.x, p.y, j % 3 ? .0052f : .0012f};
        }, -1);
    }

    std::vector<uint32_t> tufts;
    void turf_stock(PartId part) {
        float dormant = saturate(std::abs(env.season - .42f) * 2.3f - .25f);
        for (int k = 0; k < 5; ++k) {
            Prototype p;
            p.name = "Turf tuft";
            CurveSet live, dry;
            live.part = dry.part = part;
            live.material = mat_id(B::LiveGrass);
            dry.material = mat_id(B::DryGrass);
            for (int i = 0; i < 46; ++i) {
                Rng r(seed.child("blade", k * 100 + i));
                Vec2 d = r.disk();
                Vec3 base{d.x * .055f, d.y * .055f, -.012f};
                float h = r.range(.035f, .085f), w = r.range(.0009f, .0019f), bow = r.range(.2f, .9f), a = r.uniform() * kTwoPi;
                Vec3 lean = radial(a, h * bow);
                float tint = r.range(-.7f, .7f);
                auto& set = r.chance(.12f + .7f * dormant) ? dry : live;
                set.add_strand({base, base + lean * .3f + Z * (h * .6f), base + lean + Z * h}, {w, w * .8f, .0001f}, tint);
            }
            if (!live.empty()) p.curves.push_back(std::move(live));
            if (!dry.empty()) p.curves.push_back(std::move(dry));
            tufts.push_back(stock(std::move(p)));
        }
    }
    void tuft(Vec3 p, Rng& r, float size, float gain = 1) {
        InstanceState st;
        float patch = gradient_noise(p * .9f + grain), yaw = r.uniform() * kTwoPi;
        st.tint_scale = Vec3{1 + .28f * patch, 1 + .08f * patch, 1} * (gain * r.range(.78f, 1.2f));
        int kind = r.range_int(0, int(tufts.size()) - 1);
        place(tufts[kind], Mat4::translation(p) * Mat4::rotation_z(yaw) * Mat4::scale(size), st);
    }

    std::vector<uint32_t> leaves, grit;

    void sweepings(PartId part, Mat leaf) {
        for (int i = 0; i < 3; ++i) {
            Rng r(seed.child("leaf shape", i));
            float curl = r.range(.15f, .55f), skew = r.range(-.25f, .25f);
            leaves.push_back(stock("Fallen leaf", part, [&](Frame f) {
                f.m.double_sided = true;
                f.skin(9, 7, false, leaf, [&](int j, int i) {
                    float v = j / 8.f, s = i / 3.f - 1;
                    float w = .034f * std::pow(std::max(0.f, std::sin(kPi * std::pow(v, .75f))), .8f) * (1 + .25f * std::sin(v * 17));
                    return Vec3{s * w + skew * .03f * v * v, .085f * (v - .5f), .003f + .016f * curl * (s * s + sq(2 * v - 1))};
                }, -1);
            }));
            RockOptions o;
            o.subdivisions = 1;
            o.material = mat_id(i ? B::SierraGranite : B::GravelRoad);
            o.part = part;
            Prototype p;
            p.name = "Street grit";
            p.meshes.push_back(geom_ops::make_displaced_rock(seed.child("grit", i), Vec3(1), o));
            grit.push_back(stock(std::move(p)));
        }
    }

    // Wind and runoff collect debris along the gutter flow line.
    void gutter_litter(const Outline& plan, int fines, int foliage) {
        float autumn = std::exp(-sq((env.season - .8f) / .13f));
        foliage = int(foliage * (.4f + 7 * autumn));
        for (int i = 0; i < fines + foliage; ++i) {
            Rng r(seed.child("sweepings", i));
            auto st = plan.sample(r.uniform() * plan.span());
            bool blade = i >= fines;
            float drift = std::abs(r.normal(0, blade ? .13f : .10f)), yaw = r.uniform() * kTwoPi;
            float bank = smoothstep(-.35f, .4f, gradient_noise(Vec3{st.p.x, st.p.y, 0} * .9f + grain));
            if (!r.chance(.25f + .75f * bank)) continue;
            Vec2 p = st.p - st.inward * (drift + .008f);
            InstanceState state;
            if (blade) {
                float tone = r.range(.5f, 1.3f), warm = r.range(.8f, 1.3f), roll = r.range(-.4f, .4f), k = r.range(.5f, 1.05f);
                state.tint_scale = {tone, tone * warm, tone};
                place(leaves[i % leaves.size()], Mat4::translation({p.x, p.y, .017f}) * Mat4::rotation_z(yaw) *
                                                     Mat4::rotation_x(roll) * Mat4::scale(k), state);
            } else {
                float k = .0016f + .0055f * std::pow(r.uniform(), 3.f);
                state.tint_scale = Vec3(r.range(.35f, 1.1f));
                place(grit[i % grit.size()], Mat4::translation({p.x, p.y, .013f}) * Mat4::rotation_z(yaw) *
                                                 Mat4::scale({k, k * .8f, k * .6f}), state);
            }
        }
    }

    void close(double mass, float ao_radius = 1.2f) {
        for (auto& m : shops)
            if (!m.empty()) out.meshes.push_back(std::move(m));
        std::erase_if(out.curves, [](auto& c) { return c.empty(); });
        AttrBakeOptions bake;
        bake.ao_samples = 16;
        bake.ao_radius = ao_radius;
        geom_ops::populate_surface_attrs(out, bake);
        // Paving sheds water to the gutter, so rising damp does not apply to it.
        for (auto& m : out.meshes)
            for (size_t i = 0; i < m.triangle_count(); ++i)
                if (auto& kind = out.parts[m.face_parts.empty() ? m.default_part : m.face_parts[i]].semantic_class; kind == "road.curb" || kind == "road.sidewalk" || kind == "road.pavement")
                    for (int k = 0; k < 3; ++k) m.attrs[m.indices[3 * i + k]].height_above_ground = 1;
        for (auto& m : out.meshes) {
            m.positions.shrink_to_fit();
            m.normals.shrink_to_fit();
            m.tangents.shrink_to_fit();
            m.uvs.shrink_to_fit();
            m.attrs.shrink_to_fit();
            m.indices.shrink_to_fit();
            m.face_materials.shrink_to_fit();
            m.face_parts.shrink_to_fit();
        }
        out.bounds = geom_ops::compute_asset_bounds(out);
        out.estimated_mass_kg = mass;
    }

    // The carriageway lies on +X. The pole stands in a turf median nose.
    static constexpr float curbX = 1.12f, backX = -1.35f, endY = 2.95f, walk = .15f, pedestal = .40f;
    float mount, reach, shaftZ;
    bool sodium;
    Mat skin_, cast, zinc, body, concrete, soil, joint, tar, iron, white, yellow, film, blue, leaf, snow, refractor, mirror, bulb, led, dark;
    PartId pole, davit, footing, head, optic, cell, tag, kerb, verge, stripe, drain, debris;
    uint32_t stud, hex;

    void palette() {
        float dull = env.weathering;
        bool steel = params.get_string("finish", "aluminum") == "galvanized";
        skin_ = steel ? finish("streetlight_galvanized_shaft", B::GalvanizedSteel, lerp({.40f, .41f, .41f}, {.27f, .28f, .28f}, dull), .27f, .48f, .6f)
                      : finish("streetlight_brushed_aluminum", B::GalvanizedSteel, lerp({.60f, .61f, .62f}, {.41f, .42f, .425f}, dull), .52f, .37f, .72f);
        cast = finish("streetlight_cast_aluminum", B::GalvanizedSteel, {.37f, .375f, .38f}, .40f, .5f, .5f);
        zinc = finish("streetlight_galvanized_hardware", B::GalvanizedSteel, {.29f, .30f, .30f}, .25f, .5f, .6f);
        body = finish("streetlight_gray_polyester", B::DefaultNeutral, lerp({.33f, .34f, .345f}, {.29f, .29f, .28f}, dull), .39f, .44f, 0, .22f);
        concrete = finish("streetlight_formed_concrete", B::LimeMortar, {.250f, .237f, .210f}, .275f, .83f);
        soil = finish("streetlight_verge_thatch", B::MossLichen, {.068f, .066f, .032f}, .24f, .95f);
        joint = finish("streetlight_joint_grit", B::SierraSoil, {.062f, .054f, .043f}, .10f, .95f);
        tar = finish("streetlight_crack_sealant", B::DefaultNeutral, {.018f, .018f, .019f}, .028f, .46f);
        iron = finish("streetlight_cast_iron", B::LimeMortar, {.066f, .054f, .046f}, .085f, .6f, .2f);
        white = finish("streetlight_label_white", B::DefaultNeutral, {.68f, .69f, .67f}, .7f, .4f, 0, .2f);
        yellow = finish("streetlight_label_yellow", B::DefaultNeutral, {.74f, .46f, .012f}, .66f, .4f, 0, .2f);
        film = finish("streetlight_label_black", B::DefaultNeutral, {.013f, .013f, .013f}, .03f, .45f);
        blue = finish("streetlight_photocontrol_shell", B::DefaultNeutral, lerp({.022f, .062f, .16f}, {.06f, .10f, .17f}, dull), .22f, .38f, 0, .3f);
        leaf = finish("streetlight_fallen_leaf", B::PineDuffLitter, {.17f, .088f, .032f}, .33f, .8f);
        snow = finish("streetlight_settled_snow", B::DefaultNeutral, {.83f, .86f, .91f}, .75f, .86f);
        mirror = finish("streetlight_specular_reflector", B::DefaultNeutral, {.76f, .77f, .77f}, .78f, .19f, .9f);
        bulb = finish("streetlight_lamp_envelope", B::DefaultNeutral, {.70f, .67f, .58f}, .7f, .22f, 0, .5f);
        led = finish("streetlight_led_array", B::DefaultNeutral, {.60f, .56f, .30f}, .6f, .25f, 0, .5f);
        dark = mat_id(B::DarkInterior);
        auto g = out.custom_materials.get(mat_id(B::ArchitecturalGlass));
        g.name = "streetlight_prismatic_borosilicate";
        g.roughness = .11f;
        g.transmittance = Spectrum12::from_rgb_and_nir(lerp({.86f, .87f, .84f}, {.70f, .68f, .58f}, env.age * dull), .78f);
        refractor = out.custom_materials.register_material(g);
    }

    void parts() {
        pole = out.register_part("Tapered shaft", "road.light_pole");
        davit = out.register_part("Elliptical davit arm", "road.light_arm");
        footing = out.register_part("Pedestal and anchorage", "road.foundation");
        head = out.register_part("Cobra-head housing", "road.streetlight");
        // Part 5 carries special pavement shading in the renderer.
        optic = out.register_part("Refractor and reflector", "road.luminaire_optic");
        cell = out.register_part("Photocontrol", "road.photocell");
        tag = out.register_part("Asset labels", "road.label");
        kerb = out.register_part("Barrier curb and gutter", "road.curb");
        verge = out.register_part("Turf median", "ground.grass");
        stripe = out.register_part("Pavement markings and repairs", "road.marking");
        drain = out.register_part("Drain grate and splice box", "road.drainage");
        debris = out.register_part("Gutter debris", "ground.litter");
    }

    static float crown(Vec2 p) {
        float t = saturate(1 - sq((p.x - .5f * (curbX + backX)) / (.5f * (curbX - backX))));
        float u = saturate((endY - std::abs(p.y)) / 1.1f);
        return walk - .022f + .062f * t * u;
    }

    void ground() {
        Outline plan({{curbX, -endY}, {curbX, endY}, {backX, endY}, {backX, -endY}}, {1.1f, 1.1f, 1.1f, 1.1f});
        curb(shop("Curb and gutter", kerb), plan, concrete, .34f, .152f, [](Vec2) { return walk; });
        auto edge = plan.inset(.148f);
        auto rough = [&](Vec2 p) { return crown(p) + .011f * fbm(Vec3{p.x, p.y, 0} * 4.f + grain, 3); };
        bed(shop("Verge soil", verge), edge, .06f, soil, rough);
        turf_stock(verge);
        auto seats = poisson_seats({backX, -endY}, {curbX, endY}, .064f);
        for (size_t i = 0; i < seats.size(); ++i) {
            Vec2 p = seats[i];
            Rng r(seed.child("turf", i));
            float inside = plan.depth(p) - .175f, bare = length(p) - .40f, lid = std::max(std::abs(p.x + .28f) - .27f, std::abs(p.y - 1.62f) - .37f);
            float margin = std::min({inside, bare, lid});
            if (margin < 0) continue;
            float cover = .97f - .62f * smoothstep(.20f, 0, bare) - .8f * smoothstep(.30f, .75f, gradient_noise(Vec3{p.x, p.y, 0} * 1.4f + grain));
            if (!r.chance(cover)) continue;
            // String trimming keeps blades short beside hard edges.
            tuft({p.x, p.y, rough(p)}, r, r.range(.72f, 1.18f) * (.66f + .34f * smoothstep(0, .12f, margin)));
        }
        for (int i = 0; i < 260; ++i) {
            Rng r(seed.child("spoil", i));
            float a = r.uniform() * kTwoPi, d = r.range(.31f, .52f), k = .003f + .013f * std::pow(r.uniform(), 3.f), yaw = r.uniform() * kTwoPi;
            Vec3 p = radial(a, d);
            InstanceState st;
            st.tint_scale = Vec3(r.range(.45f, 1.1f));
            place(grit[i % grit.size()], Mat4::translation({p.x, p.y, rough({p.x, p.y}) + .2f * k}) * Mat4::rotation_z(yaw) * Mat4::scale({k, .8f * k, .6f * k}), st);
        }

        auto& film_ = shops.emplace_back();
        film_.name = "Pavement edge line";
        marking(film_, stripe, finish("road_paint", B::DefaultNeutral, {.62f, .40f, .03f}, .6f, .62f), {1.66f, -endY}, {1.77f, endY}, {.58f, .335f, .022f}, .56f);
        auto road = shop("Crack sealing", stripe);
        sealant(road, tar, {1.95f, -2.7f}, {3.1f, 1.1f}, 0);
        sealant(road, tar, {2.35f, 2.85f}, {2.62f, -.2f}, 1);
        // Gutter inlet: bicycle-safe bars over a dark sump.
        auto g = shop("Gutter inlet", drain).at({curbX + .19f, -1.55f, .0105f});
        g.box({0, 0, -.012f}, {.355f, .66f, .030f}, iron, .002f);
        g.box({0, 0, .0035f}, {.300f, .60f, .002f}, dark, 0);
        for (int i = 0; i < 13; ++i) g.box({0, (i - 6) * .0475f, .0062f}, {.302f, .019f, .006f}, iron, .0015f);
        for (float s : sides) g.box({s * .075f, 0, .0055f}, {.016f, .60f, .005f}, iron, .001f);

        auto v = shop("Lighting splice box", drain).at({-.28f, 1.62f, rough({-.28f, 1.62f}) + .012f});
        v.box({0, 0, -.12f}, {.44f, .64f, .25f}, concrete, .010f);
        v.box({0, 0, -.004f}, {.375f, .575f, .022f}, concrete, .004f);
        auto lid = v.at(Z * .0076f).with(Mat4::rotation_z(kPi));
        lid.text("STREET", {0, .045f}, .042f, joint, .07f);
        lid.text("LIGHTING", {0, -.035f}, .042f, joint, .07f);
        for (float s : sides) bolt(hex, v.xf, {s * .15f, s * .24f, .007f}, Z, .009f);
        gutter_litter(plan, 1200, 60);
    }

    std::vector<Vec2> poisson_seats(Vec2 lo, Vec2 hi, float pitch) { return geom_ops::poisson_disk(seed.child("sward"), lo, hi, pitch); }

    float bore(float z) const { return lerpf(.112f, .0605f, saturate((z - pedestal) / (shaftZ - pedestal))); }

    void column() {
        auto b = shop("Concrete pedestal", footing);
        // Chamfered square plinth cast on a drilled shaft.
        auto block = [&](float half, float cut) {
            return Poly{{half, cut}, {cut, half}, {-cut, half}, {-half, cut}, {-half, -cut}, {-cut, -half}, {cut, -half}, {half, -cut}};
        };
        std::vector<std::pair<float, float>> lifts{{.300f, -1.2f}, {.300f, pedestal - .055f}, {.292f, pedestal - .028f}, {.268f, pedestal - .004f}, {.255f, pedestal}, {0, pedestal}};
        b.skin(lifts.size(), 8 * 8, true, concrete, [&](int j, int i) {
            auto ring = block(lifts[j].first, lifts[j].first * .72f);
            Vec2 p = ring[i / 8] + (ring[(i / 8 + 1) % 8] - ring[i / 8]) * ((i % 8) / 8.f);
            float bug = j && j < 5 ? .0016f * gradient_noise(Vec3{p.x, p.y, lifts[j].second} * 21 + grain) : 0;
            return Vec3{p.x + bug, p.y - bug, lifts[j].second};
        });
        b.lathe({{.158f, pedestal - .001f}, {.146f, pedestal + .022f}, {.10f, pedestal + .022f}}, joint, 36);
        // Cast shoe base with a welded collar.
        b.as(pole).at(Z * (pedestal + .022f)).plate(rounded_rect(.345f, .345f, .06f), .026f, cast);
        b.as(pole).lathe({{.150f, pedestal + .047f}, {.147f, pedestal + .062f}, {.128f, pedestal + .082f}, {.122f, pedestal + .165f}, {.118f, pedestal + .172f}, {.112f, pedestal + .173f}}, cast, 56);
        for (int k = 0; k < 4; ++k) {
            Vec3 p = radial(kHalfPi * k + kPi / 4, .186f) + Z * (pedestal + .048f);
            b.rod(p - Z * .055f, p, .0125f, zinc, 12);
            place(stud, Mat4::translation(p) * Mat4::rotation_z(k * .9f) * Mat4::scale(1.f));
        }

        auto f = shop("Tapered shaft", pole);
        Poly wall;
        for (int i = 0; i <= 64; ++i) {
            float z = lerpf(pedestal + .05f, shaftZ, i / 64.f);
            wall.push_back({bore(z), z});
        }
        f.lathe(wall, skin_, 64);
        Vec3 n = normalize(Vec3{-.32f, .94f, 0});
        auto hatch = f.facing(n * bore(1.02f) + Z * 1.02f, n);
        hatch.at(Z * -.020f).plate(rounded_rect(.112f, .208f, .046f), .027f, cast);
        hatch.at(Z * .007f).plate(rounded_rect(.088f, .182f, .036f), .006f, skin_);
        for (float s : sides) bolt(hex, hatch.xf, {0, s * .072f, .013f}, Z, .0062f);
        // Two-piece mid-pole vibration damper shows only as a banded collar.
        for (float z : {shaftZ - .30f, shaftZ - .10f}) f.lathe({{bore(z) - .001f, z - .012f}, {bore(z) + .0045f, z - .012f}, {bore(z) + .0045f, z + .012f}, {bore(z) - .001f, z + .012f}}, zinc, 48);

        // Stacked reflective digits, readable from the lane.
        auto id = f.as(tag).facing(n * bore(1.92f) + Z * 1.92f, n);
        id.box({0, 0, -.004f}, {.070f, .322f, .016f}, white, .002f);
        std::string number = params.get_string("pole_id", "4172");
        for (size_t i = 0; i < number.size() && i < 5; ++i) id.at({0, .118f - i * .0785f, .0046f}).text(std::string(1, number[i]), {}, .058f, film, .09f);
        for (float s : sides) id.rod({0, s * .152f, .003f}, {0, s * .152f, .0065f}, .004f, zinc, 10);
        for (float dz : {-.10f, .10f}) f.lathe({{bore(1.92f), 1.915f + dz}, {bore(1.92f) + .002f, 1.915f + dz}, {bore(1.92f) + .002f, 1.928f + dz}, {bore(1.92f), 1.928f + dz}}, zinc, 40);
    }

    // Quarter ellipse from the vertical slipfit to a five degree upsweep.
    Vec3 sweep(float t) const {
        float u = t * deg_to_rad(84);
        return {reach * (1 - std::cos(u)) / (1 - std::cos(deg_to_rad(84))), 0, shaftZ - .18f + (mount - shaftZ + .18f) * std::sin(u) / std::sin(deg_to_rad(84))};
    }

    void arm() {
        auto f = shop("Davit arm", davit);
        std::vector<Vec3> path;
        std::vector<float> r;
        constexpr int n = 18;
        path.push_back(Z * (shaftZ - .42f));
        r.push_back(.0665f);
        for (int i = 0; i <= n; ++i) {
            path.push_back(sweep(float(i) / n));
            r.push_back(lerpf(.0655f, .0302f, std::pow(float(i) / n, .8f)));
        }
        f.bend(path, r, skin_, 36, 3);
        f.lathe({{.0675f, shaftZ - .425f}, {.0705f, shaftZ - .42f}, {.0705f, shaftZ - .38f}, {.066f, shaftZ - .372f}}, cast, 48);
        for (int k = 0; k < 3; ++k) bolt(hex, {}, radial(k * kTwoPi / 3 + .5f, .070f) + Z * (shaftZ - .40f), radial(k * kTwoPi / 3 + .5f), .0085f);
    }

    void cobra() {
        Vec3 tip = sweep(1), dir = normalize(tip - sweep(.985f));
        float droop = env.wind_damage * .35f;
        dir = normalize(dir - Z * droop);
        // +X runs outboard along the luminaire, +Z is up.
        Vec3 up = normalize(cross(dir, Y));
        auto f = shop("Cobra-head luminaire", head).with(Mat4::from_basis(dir, Y, up, tip));
        constexpr float L = .80f;
        constexpr int rings = 34, around = 56;
        // Plan and elevation of the die casting, slipfitter to nose.
        auto width = [&](float t) { return lerpf(.052f, .182f, smoothstep(.02f, .56f, t)) * std::sqrt(std::max(0.f, 1 - std::pow(saturate((t - .62f) / .385f), 2.6f))); };
        auto rise = [&](float t) { return (.044f + .072f * smoothstep(.0f, .50f, t)) * std::pow(std::max(0.f, 1 - std::pow(saturate((t - .5f) / .505f), 2.4f)), .55f); };
        auto drop = [&](float t) { return .044f + .012f * smoothstep(.05f, .3f, t) - .012f * smoothstep(.8f, 1, t); };
        f.skin(rings + 1, around, true, body, [&](int j, int i) {
            float t = j / float(rings), a = kTwoPi * i / around, c = std::cos(a), s = std::sin(a);
            float y = width(t) * std::copysign(std::pow(std::abs(c), s > 0 ? .82f : .30f), c);
            float z = s > 0 ? rise(t) * std::pow(s, .88f) : -drop(t) * std::pow(-s, .28f);
            // Longitudinal crease either side of the ballast hump.
            z += .006f * smoothstep(.25f, .5f, t) * smoothstep(.95f, .7f, t) * std::exp(-sq((std::abs(c) - .55f) / .10f)) * (s > 0);
            return Vec3{-.05f + L * t, y, z};
        }, .2f);
        // Door parting line and shadow gap.
        std::vector<Vec3> seam;
        for (int i = 0; i <= 46; ++i) {
            float u = 2.f * i / 46 - 1, t = lerpf(.985f, .13f, std::pow(std::abs(u), 1.5f));
            seam.push_back({-.05f + L * t, std::copysign(width(t) + .0008f, u), .001f});
        }
        f.bend(seam, {.0030f}, dark, 8, 1);
        // Slipfitter clamp on the davit tip.
        f.box({-.012f, 0, -.040f}, {.105f, .088f, .028f}, body, .006f);
        for (float s : sides) bolt(hex, f.xf, {-.012f, s * .030f, -.054f}, Z * -1, .0085f);
        f.ring(X * -.062f, X * -.045f, .029f, .047f, body, 32);
        f.box({-.05f + L * .992f, 0, -.014f}, {.020f, .052f, .036f}, zinc, .004f);
        f.box({-.05f + L * .27f, 0, -.056f}, {.024f, .15f, .010f}, body, .003f);
        // NEMA wattage decal, legible from the ground.
        auto label = f.as(tag).with(Mat4::from_basis(Y, X, Z * -1, {.105f, 0, -.0572f}));
        label.plate(rounded_rect(.072f, .072f, .006f), .0006f, sodium ? yellow : white);
        label.at(Z * .0010f).text(sodium ? "25" : "13", {}, .044f, film, .09f);

        auto o = f.as(optic).at({.415f, 0, -.055f});
        constexpr float ax = .178f, ay = .143f;
        auto oval = [&](float a, float k, float z) { return Vec3{ax * k * std::cos(a), ay * k * std::sin(a), z}; };
        // Cast door ring, then a hydroformed reflector rising into the housing.
        constexpr Vec2 rim[] = {{1.06f, .012f}, {1.13f, .004f}, {1.13f, -.006f}, {1.07f, -.012f}, {1.0f, -.010f}, {.985f, .004f}};
        o.as(head).skin(std::size(rim), 64, true, body, [&](int j, int i) { return oval(-kTwoPi * i / 64, rim[j].x, rim[j].y); });
        if (sodium) {
            o.skin(12, 64, true, mirror, [&](int j, int i) {
                float t = j / 11.f;
                return oval(-kTwoPi * i / 64, .985f * std::cos(t * kHalfPi * .92f), -.002f + .078f * std::sin(t * kHalfPi));
            });
            o.bend({{.10f, 0, .010f}, {.05f, 0, .004f}, {-.02f, 0, .000f}, {-.075f, 0, .000f}, {-.11f, 0, .002f}}, {.016f, .024f, .036f, .034f, .012f}, bulb, 24);
            // Sagged refractor with vertical flutes outside and bull's-eye rings underneath.
            constexpr int cols = 192;
            o.skin(22, cols, true, refractor, [&](int j, int i) {
                float t = j / 21.f, a = kTwoPi * i / cols;
                float fall = std::sin(t * kHalfPi), k = std::pow(std::max(0.f, std::cos(t * kHalfPi)), .62f);
                float flute = .0022f * std::cos(48 * a) * smoothstep(1, .45f, t) + .0014f * std::sin(t * 58) * smoothstep(.3f, .7f, t);
                return oval(-a, k * (1 + flute / .15f), -.006f - .128f * fall - flute);
            }, -1);
        } else {
            o.skin(2, 64, true, dark, [&](int j, int i) { return oval(-kTwoPi * i / 64, j ? 0 : .99f, .002f); });
            for (int j = -3; j <= 3; ++j)
                for (int i = -4; i <= 4; ++i) {
                    Vec2 p{i * .0355f, j * .0355f};
                    if (sq(p.x / ax) + sq(p.y / ay) > .80f) continue;
                    auto die = o.at({p.x, p.y, -.001f}).with(Mat4::rotation_x(kPi));
                    die.box({}, {.007f, .007f, .003f}, led, 0);
                    die.lathe({{.0155f, 0}, {.0145f, .005f}, {.010f, .0098f}, {0, .0115f}}, refractor, 16);
                }
            o.skin(2, 64, true, refractor, [&](int j, int i) { return oval(-kTwoPi * i / 64, j ? 0 : 1.0f, -.0185f + .004f * j); });
        }
        // Twist-lock photocontrol with its sensor window facing north.
        auto c = f.as(cell).at({.215f, 0, rise(.33f) - .006f});
        c.lathe({{.052f, 0}, {.052f, .010f}, {.047f, .014f}, {.041f, .015f}}, body, 40);
        c.lathe({{.0405f, .013f}, {.0405f, .056f}, {.037f, .066f}, {.028f, .071f}, {0, .073f}}, blue, 40);
        c.box({0, -.0385f, .036f}, {.022f, .008f, .020f}, dark, .003f);
        if (env.snow_load > .05f)
            f.skin(9, 24, false, snow, [&](int j, int i) {
                float t = lerpf(.12f, .9f, j / 8.f), a = kPi * (.12f + .76f * i / 23.f);
                float puff = .05f * env.snow_load * std::sin(kPi * i / 23.f) * std::sin(kPi * j / 8.f);
                return Vec3{-.05f + L * t, width(t) * .97f * std::cos(a), rise(t) * std::pow(std::sin(a), .88f) + .002f + puff};
            }, -1);
    }

    void build() {
        mount = clampf(params.get_float("height", 10.5f), 7, 15);
        reach = clampf(params.get_float("arm_length", 2.75f), 1.2f, 4.5f);
        shaftZ = mount - clampf(.80f * reach, 1.2f, 2.9f);
        sodium = params.get_string("lamp", "hps") != "led";
        parts();
        palette();
        stud = anchor_stud(footing, zinc, .0125f);
        hex = hex_bolt(footing, zinc);
        sweepings(debris, leaf);
        ground();
        column();
        arm();
        cobra();

        CutoutVolume pad;
        pad.center = {.5f * (backX + reach), 0, 0};
        pad.half_extents = {.5f * (reach - backX) + 1.2f, endY + 1.2f, 1};
        pad.blend_width = 2;
        pad.surface_material = mat_id(B::AsphaltWeathered);
        out.cutouts.push_back(pad);
        auto& hint = out.terrain_hint;
        hint.patch_radius = 40;
        hint.slope_deg = 0;
        hint.relief_amplitude = .012f;
        hint.ground_material = hint.accent_material = mat_id(B::AsphaltWeathered);
        hint.accent_radius = 2;
        hint.scatter_grass = false;
        hint.preferred_camera_dist = 10;
        hint.preferred_target_z = .72f * mount;
        close(2400 * (.36 * 1.6 + plan_curb() * .045) + 9.5 * mount + 16);
    }
    static double plan_curb() { return 2 * (curbX - backX) + 4 * endY; }
};

bool generate_asset(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out = {};
    out.asset_name = "cobra_head_streetlight_pole";
    out.category = "structure.road";
    Yard(out, seed, env, params).build();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("cobra_head_streetlight_pole", "structure.road",
                    "Tapered aluminum street-light pole with elliptical davit, die-cast cobra-head luminaire and curbed turf median",
                    generate_asset)
