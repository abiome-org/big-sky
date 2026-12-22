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

constexpr Vec3 Y{0, 1, 0}, Z{0, 0, 1};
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

// Radius of a brake-formed polygonal tube relative to its corner circle.
float facet(float angle, int count) {
    return std::cos(kPi / count) / std::cos(std::remainder(angle, kTwoPi / count));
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

// Offset a small convex polygon inward by e.
Poly shrink(const Poly& p, float e) {
    Poly q;
    size_t n = p.size();
    for (size_t i = 0; i < n; ++i) {
        Vec2 a = p[i] - p[(i + n - 1) % n], b = p[(i + 1) % n] - p[i];
        a = a / length(a);
        b = b / length(b);
        Vec2 u{-a.y, a.x}, v{-b.y, b.x};
        q.push_back(p[i] + (u + v) * (e / std::max(.4f, 1 + dot(u, v))));
    }
    return q;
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

    // One cast slab. The top follows the graded surface, with tooled arrises.
    template <class Height, class Shade>
    void slab(Mesh& m, PartId part, Mat mat, const Poly& cell, float gap, float bevel, float pitch, Height top,
              Shade shade) {
        if (cell.empty()) return;
        Poly lip = shrink(cell, gap * .5f), face = shrink(lip, bevel);
        auto push = [&](Vec2 p, float dz, Vec3 n) {
            m.positions.push_back({p.x, p.y, top(p) + dz});
            m.normals.push_back(n);
            Tone t = shade(p);
            float edge = dz < 0 ? .8f : 1.f;
            m.vertex_albedo.push_back(Vec4(t.rgb * edge, t.nir * edge));
            m.uvs.push_back(p);
            return uint32_t(m.positions.size() - 1);
        };
        auto triangle = [&](uint32_t a, uint32_t b, uint32_t c) {
            m.indices.insert(m.indices.end(), {a, b, c});
            m.face_materials.push_back(mat);
            m.face_parts.push_back(part);
        };
        auto normal = [&](Vec2 p) {
            constexpr float e = .02f;
            return normalize(Vec3{top(p - Vec2{e, 0}) - top(p + Vec2{e, 0}), top(p - Vec2{0, e}) - top(p + Vec2{0, e}), 2 * e});
        };
        Vec2 lo(1e9f), hi(-1e9f);
        for (Vec2 p : face) {
            lo = {std::min(lo.x, p.x), std::min(lo.y, p.y)};
            hi = {std::max(hi.x, p.x), std::max(hi.y, p.y)};
        }
        int nx = std::max(1, int(std::ceil((hi.x - lo.x) / pitch))), ny = std::max(1, int(std::ceil((hi.y - lo.y) / pitch)));
        for (int j = 0; j < ny; ++j)
            for (int i = 0; i < nx; ++i) {
                Vec2 a{lerpf(lo.x, hi.x, float(i) / nx), lerpf(lo.y, hi.y, float(j) / ny)};
                Vec2 c{lerpf(lo.x, hi.x, float(i + 1) / nx), lerpf(lo.y, hi.y, float(j + 1) / ny)};
                auto piece = clip({a, {c.x, a.y}, c, {a.x, c.y}}, face);
                std::vector<uint32_t> id;
                for (Vec2 p : piece) id.push_back(push(p, 0, normal(p)));
                for (size_t k = 2; k < id.size(); ++k) triangle(id[0], id[k - 1], id[k]);
            }
        // Arris and side share the outline subdivision.
        for (size_t i = 0; i < lip.size(); ++i) {
            size_t e = (i + 1) % lip.size();
            Vec2 d = lip[e] - lip[i];
            int n = std::max(1, int(length(d) / pitch));
            Vec3 outward = normalize(Vec3{d.y, -d.x, 0});
            for (int k = 0; k < n; ++k) {
                float u = float(k) / n, v = float(k + 1) / n;
                Vec2 a = lip[i] + d * u, b = lip[i] + d * v;
                Vec2 c = face[i] + (face[e] - face[i]) * u, g = face[i] + (face[e] - face[i]) * v;
                Vec3 slope = normalize(outward + Z);
                uint32_t p0 = push(a, -bevel, slope), p1 = push(b, -bevel, slope), p2 = push(g, 0, slope),
                         p3 = push(c, 0, slope);
                triangle(p0, p1, p2);
                triangle(p0, p2, p3);
                uint32_t q0 = push(a, -.06f, outward), q1 = push(b, -.06f, outward), q2 = push(b, -bevel, outward),
                         q3 = push(a, -bevel, outward);
                triangle(q0, q1, q2);
                triangle(q0, q2, q3);
            }
        }
    }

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

    // Curb faces the street on +Y. The lantern arms run parallel to it.
    static constexpr float walk = .15f, curbY = 1.02f, backY = -1.32f, endX = 1.72f;
    static constexpr float armSpan = .56f;
    float height, seat;
    bool banner;
    Mat iron, bronze, frosted, core, granite, clay, sand, tar, cast, leaf, snow, dark, cloth, zinc;
    PartId base, shaft, arms, lantern, globe, flag, brick, kerb, stripe, cover, debris;
    uint32_t hex;

    void palette() {
        float fade = env.weathering * env.age;
        bool black = params.get_string("color", "green") == "black";
        Vec3 fresh = black ? Vec3{.014f, .014f, .015f} : Vec3{.0060f, .0200f, .0132f};
        Vec3 chalk = black ? Vec3{.036f, .036f, .036f} : Vec3{.0150f, .0345f, .0250f};
        iron = finish("lamppost_enamel", B::DefaultNeutral, lerp(fresh, chalk, fade), black ? .03f : .042f, .36f, 0, .32f);
        bronze = finish("lamppost_bronze_plaque", B::GalvanizedSteel, {.20f, .115f, .048f}, .30f, .42f, .7f);
        zinc = finish("lamppost_stainless_fastener", B::GalvanizedSteel, {.42f, .42f, .41f}, .42f, .36f, .8f);
        core = finish("lamppost_ballast_core", B::DefaultNeutral, {.42f, .42f, .40f}, .45f, .5f);
        granite = finish("lamppost_curb_granite", B::LimeMortar, {.275f, .268f, .258f}, .29f, .72f);
        clay = finish("lamppost_clay_paver", B::WeatheredRedBrick, {.165f, .072f, .044f}, .24f, .82f);
        sand = finish("lamppost_joint_sand", B::SierraSoil, {.105f, .086f, .062f}, .17f, .95f);
        tar = finish("lamppost_crack_sealant", B::DefaultNeutral, {.018f, .018f, .019f}, .028f, .46f);
        cast = finish("lamppost_cast_iron_cover", B::LimeMortar, {.072f, .060f, .052f}, .09f, .6f, .2f);
        leaf = finish("lamppost_fallen_leaf", B::PineDuffLitter, {.17f, .088f, .032f}, .33f, .8f);
        snow = finish("lamppost_settled_snow", B::DefaultNeutral, {.83f, .86f, .91f}, .75f, .86f);
        dark = mat_id(B::DarkInterior);
        cloth = finish("lamppost_acrylic_canvas", B::DefaultNeutral, {.3f, .3f, .3f}, .45f, .82f);
        // Frosted ribs scatter light through the wall, so the bowl is modeled as
        // a thin diffusing sheet under a glossy clear surface.
        auto g = out.custom_materials.get(mat_id(B::DefaultNeutral));
        g.name = "lamppost_frosted_glass";
        g.mat_class = MaterialClass::ThinFoliage;
        g.reflectance = Spectrum12::from_rgb_and_nir(lerp({.47f, .47f, .445f}, {.41f, .39f, .335f}, fade), .46f);
        g.transmittance = Spectrum12::from_rgb_and_nir({.40f, .395f, .365f}, .42f);
        g.roughness = .32f;
        g.roughness_variation = .03f;
        g.coat_weight = .55f;
        g.coat_roughness = .12f;
        g.moisture_darkening = 0;
        g.thermal_emissivity = .9f;
        frosted = out.custom_materials.register_material(g);
    }

    void parts() {
        base = out.register_part("Octagonal cast base", "road.foundation");
        shaft = out.register_part("Fluted shaft", "road.lamp_post");
        arms = out.register_part("Scroll brackets", "road.light_arm");
        lantern = out.register_part("Lantern fitters and finials", "road.streetlight");
        // Part 5 carries special pavement shading in the renderer.
        globe = out.register_part("Acorn globes", "road.luminaire_optic");
        flag = out.register_part("Street banner", "road.banner");
        brick = out.register_part("Herringbone pavers", "road.sidewalk");
        kerb = out.register_part("Granite curb", "road.curb");
        stripe = out.register_part("Pavement repairs", "road.marking");
        cover = out.register_part("Utility covers", "road.utility");
        debris = out.register_part("Gutter debris", "ground.litter");
    }

    void ground() {
        Outline plan({{endX, backY}, {endX, curbY}, {-endX, curbY}, {-endX, backY}}, {.42f, .42f, .42f, .42f});
        curb(shop("Granite curb", kerb), plan, granite, .030f, .150f, [](Vec2) { return walk; });
        auto field = plan.inset(.153f);
        auto level = [&](Vec2 p) { return walk - .004f + .0035f * fbm(Vec3{p.x, p.y, 0} * 1.3f + grain, 3); };
        bed(shop("Joint sand", brick), plan.inset(.14f), .12f, sand, [&](Vec2 p) { return level(p) - .0048f; });
        auto& m = shops.emplace_back();
        m.name = "Herringbone pavers";
        m.default_material = clay;
        m.default_part = brick;
        // 2:1 pavers on a 45 degree herringbone; the lattice repeats on (1,1), (-2,2).
        constexpr float w = .104f, c = .70710678f;
        auto turn = [&](Vec2 q) { return Vec2{(q.x - q.y) * c * w, (q.x + q.y) * c * w + .03f}; };
        for (int a = -40; a <= 40; ++a)
            for (int b = -20; b <= 20; ++b)
                for (int kind = 0; kind < 2; ++kind) {
                    Vec2 o{float(a - 2 * b), float(a + 2 * b)};
                    Vec2 lo = kind ? o + Vec2{2, -1} : o, size = kind ? Vec2{1, 2} : Vec2{2, 1};
                    Vec2 mid = turn(lo + size * .5f);
                    if (std::abs(mid.x) > endX + .1f || mid.y > curbY + .1f || mid.y < backY - .1f) continue;
                    auto cell = clip({turn(lo), turn(lo + Vec2{size.x, 0}), turn(lo + size), turn(lo + Vec2{0, size.y})}, field);
                    if (cell.empty()) continue;
                    Rng r(seed.child("paver", (a + 64) * 256 + (b + 64) * 2 + kind));
                    float tone = r.range(.66f, 1.34f), iron_spot = r.uniform(), flash = r.range(-.08f, .10f);
                    float lift = r.range(-.0016f, .0016f), rx = r.range(-.012f, .012f), ry = r.range(-.012f, .012f);
                    Vec3 rgb = lerp({.158f, .058f, .032f}, {.084f, .043f, .033f}, smoothstep(.55f, .95f, iron_spot)) * tone;
                    rgb = lerp(rgb, {.205f, .102f, .058f}, .5f * smoothstep(.86f, 1, r.uniform()));
                    slab(m, brick, clay, cell, .0042f, .0028f, .075f,
                         [&](Vec2 p) { return level(mid) + lift + rx * (p.x - mid.x) + ry * (p.y - mid.y); },
                         [&](Vec2 p) {
                             Vec3 q{p.x, p.y, 0};
                             float blot = fbm(q * 1.5f + grain, 3), d = length(p);
                             float damp = smoothstep(.62f, .30f, d) * .30f * env.weathering;
                             float bloom = .13f * env.weathering * smoothstep(.15f, .55f, fbm(q * 2.7f + grain * 2, 3));
                             float g = 1 + .22f * blot + .12f * gradient_noise(q * 31 + grain) - damp;
                             Vec3 k = lerp(rgb * Vec3{1, 1 + flash, 1 + flash} * g, {.27f, .235f, .20f}, bloom);
                             return Tone{k, .11f + .82f * k.x};
                         });
                }
        auto road = shop("Pavement repairs", stripe);
        sealant(road, tar, {-1.6f, 1.52f}, {1.65f, 1.34f}, 0);
        auto v = shop("Round valve cover", cover).at({-1.08f, .30f, walk - .002f});
        v.lathe({{.098f, -.06f}, {.098f, .001f}, {.095f, .004f}, {.081f, .004f}, {.080f, -.001f}, {.077f, -.001f}, {.076f, .003f}, {0, .003f}}, cast, 44);
        v.at(Z * .0036f).with(Mat4::rotation_z(kPi)).text("WATER", {}, .026f, dark, .10f);
        gutter_litter(plan, 900, 44);
    }

    Frame octagon(Frame f, const Poly& section, Mat mat) const {
        // Eight samples per face keep each broad flat planar.
        f.lathe(section, mat, 64, [](float a, int) { return facet(a, 8); });
        return f;
    }

    void pedestal() {
        auto f = shop("Cast pedestal", base).at(Z * (walk - .004f));
        // Two octagonal steps, a battered paneled die and an ogee cap.
        octagon(f, {{.275f, -.36f}, {.275f, .062f}, {.270f, .070f}, {.262f, .074f}, {.240f, .076f}, {.236f, .080f}, {.236f, .128f}, {.231f, .137f}, {.222f, .141f}, {.207f, .144f},
                    {.200f, .150f}, {.190f, .166f}, {.182f, .186f}, {.178f, .200f}}, iron);
        octagon(f, {{.178f, .199f}, {.176f, .215f}, {.148f, .600f}, {.148f, .612f}}, iron);
        octagon(f, {{.147f, .610f}, {.158f, .616f}, {.166f, .626f}, {.168f, .636f}, {.163f, .646f}, {.148f, .655f}, {.128f, .668f}, {.114f, .688f}, {.106f, .712f}, {.104f, .728f}}, iron);
        f.lathe({{.100f, .720f}, {.112f, .728f}, {.118f, .740f}, {.112f, .752f}, {.100f, .757f}, {.098f, .768f}, {.106f, .776f}, {.106f, .786f}, {.092f, .800f}}, iron, 64);
        // Raised moulding frames a recessed panel on each battered face.
        for (int k = 0; k < 8; ++k) {
            float a = kTwoPi * k / 8;
            auto normal = normalize(radial(a) + Z * .073f);
            float r = lerpf(.176f, .148f, .5f) * std::cos(kPi / 8);
            auto g = f.facing(radial(a, r) + Z * .407f, normal);
            for (float s : sides) {
                g.with(Mat4::translation({s * .0455f, 0, .0005f}) * Mat4::rotation_z(s * .030f)).box({}, {.0075f, .275f, .008f}, iron, .0028f);
                g.box({0, s * .1375f, .0005f}, {s > 0 ? .083f : .099f, .0075f, .008f}, iron, .0028f);
            }
            if (k == 2) {
                // Hinged service door with a cast date plate on the street side.
                g.at(Z * .001f).plate(rounded_rect(.074f, .245f, .010f), .0045f, iron);
                g.at({0, .055f, .0055f}).plate(rounded_rect(.056f, .040f, .004f), .002f, bronze);
                g.at({0, .055f, .0078f}).text("1926", {}, .017f, dark, .09f);
                for (float s : sides) bolt(hex, g.xf, {0, s * .105f, .0055f}, Z, .0052f);
            } else {
                // Applied acanthus boss.
                g.at({0, 0, .001f}).lathe({{.026f, 0}, {.025f, .004f}, {.019f, .0065f}, {.014f, .005f}, {.010f, .008f}, {0, .010f}}, iron, 32, [](float q, int j) { return j < 3 ? 1 + .16f * std::cos(8 * q) : 1.f; });
            }
        }
        for (int k = 0; k < 8; k += 2) {
            Vec3 p = radial(kTwoPi * (k + .5f) / 8, .258f) + Z * .0745f;
            bolt(hex, f.xf, p, Z, .0105f);
        }
        // Mortar bed where the casting meets the pavers.
        f.lathe({{.318f, .0005f}, {.300f, .006f}, {.262f, .012f}}, sand, 64, [&](float a, int j) { return 1 + (j ? .02f : .05f) * gradient_noise(radial(a, 4) + grain); });
    }

    void column() {
        auto f = shop("Fluted column", shaft);
        constexpr int flutes = 16;
        float z0 = walk + .79f, z1 = seat - .62f;
        Poly wall;
        auto taper = [&](float t) { return lerpf(.084f, .056f, t) + .0016f * std::sin(kPi * t); };
        constexpr float stops[] = {0, .010f, .022f, .034f, .046f, .30f, .55f, .80f, .955f, .966f, .978f, .990f, 1};
        for (float t : stops) wall.push_back({taper(t), lerpf(z0, z1, t)});
        // Concave channels separated by narrow fillets, run out to a round at each end.
        f.lathe(wall, iron, flutes * 12, [&](float a, int j) {
            float u = a * flutes / kTwoPi, q = 2 * (u - std::floor(u)) - 1;
            float channel = std::sqrt(std::max(0.f, 1 - sq(q / .84f)));
            float stop = smoothstep(.004f, .044f, std::min(stops[j], 1 - stops[j]));
            return 1 - .125f * channel * stop;
        });
        // Capital: astragal, bell with leaves, abacus.
        auto g = f.at(Z * z1);
        g.lathe({{.055f, -.004f}, {.064f, .002f}, {.068f, .012f}, {.064f, .022f}, {.056f, .027f}, {.054f, .040f}, {.058f, .085f}, {.072f, .130f}, {.084f, .146f}, {.088f, .156f}, {.086f, .168f}, {.076f, .174f}, {.060f, .180f}, {.050f, .196f}, {.047f, .30f},
                 {.049f, .52f}, {.060f, .528f}, {.064f, .540f}, {.058f, .552f}, {.047f, .560f}}, iron, 64);
        for (int row = 0; row < 2; ++row)
            for (int k = 0; k < 8; ++k) {
                float a = kTwoPi * (k + .5f * row) / 8;
                g.m.double_sided = true;
                g.with(Mat4::rotation_z(a)).skin(9, 7, false, iron, [&](int j, int i) {
                    float t = j / 8.f, s = i / 3.f - 1, tall = row ? .095f : .072f;
                    float w = .019f * std::pow(std::sin(kPi * lerpf(.22f, .97f, t)), .6f) * (1 - .16f * (std::sin(t * 26) > 0));
                    float r = .057f + .010f * t + .020f * smoothstep(.55f, 1, t) - .004f * s * s - .003f * std::abs(s) * (i % 2);
                    return Vec3{r + .002f, s * w, .040f + tall * std::sin(t * 1.9f) / std::sin(1.9f) - .010f * smoothstep(.75f, 1, t)};
                }, -1);
            }
    }

    void bracket() {
        auto f = shop("Scroll brackets", arms);
        f.m.double_sided = true;
        for (float s : sides) {
            auto g = f.with(s > 0 ? Mat4{} : Mat4::rotation_z(kPi));
            float y = seat;
            // Main arm springs from the hub, dips and rises under the fitter.
            g.bend({{.035f, 0, y - .30f}, {.13f, 0, y - .325f}, {.27f, 0, y - .315f}, {.41f, 0, y - .255f}, {.51f, 0, y - .165f}, {armSpan, 0, y - .070f}, {armSpan, 0, y - .010f}},
                   {.027f, .022f, .020f, .0195f, .020f, .022f, .024f}, iron, 24, 6);
            // Volutes taper as they coil.
            auto spiral = [&](Vec2 eye, float r0, float start, float turns, float dir, std::vector<Vec3> lead, float gauge) {
                std::vector<float> r;
                for (size_t i = 0; i < lead.size(); ++i) r.push_back(gauge);
                int n = int(turns * 12);
                for (int i = 0; i <= n; ++i) {
                    float t = float(i) / n, a = start + dir * kTwoPi * turns * t, q = r0 * std::pow(1 - .86f * t, 1.05f);
                    lead.push_back({eye.x + q * std::cos(a), 0, eye.y + q * std::sin(a)});
                    r.push_back(lerpf(gauge, gauge * .55f, t));
                }
                g.bend(lead, r, iron, 14, 3);
                Vec3 end = lead.back();
                g.with(Mat4::translation({end.x, -.016f, end.z}) * Mat4::rotation_x(-kHalfPi)).lathe({{0, 0}, {.010f, .002f}, {.015f, .009f}, {.015f, .023f}, {.010f, .030f}, {0, .032f}}, iron, 22);
            };
            spiral({.360f, y - .425f}, .088f, kPi * .32f, 1.45f, -1, {{.047f, 0, y - .62f}, {.10f, 0, y - .585f}, {.19f, 0, y - .470f}, {.285f, 0, y - .372f}}, .0125f);
            spiral({.165f, y - .222f}, .062f, -kPi * .5f, 1.35f, 1, {{.40f, 0, y - .246f}, {.31f, 0, y - .288f}}, .0105f);
            // Cast leaf sheathing on the arm.
            for (int k = 0; k < 3; ++k) {
                float t = .20f + .105f * k;
                g.with(Mat4::translation({t, 0, y - .322f + .33f * sq(std::max(0.f, t - .22f))}) * Mat4::rotation_y(-.12f - .28f * k)).skin(7, 9, false, iron, [&](int j, int i) {
                    float u = j / 6.f, a = lerpf(-1.9f, 1.9f, i / 8.f), r = .0225f + .006f * u + .006f * smoothstep(.6f, 1, u);
                    float w = std::pow(std::sin(kPi * lerpf(.25f, .98f, u)), .5f);
                    return Vec3{-.02f + .085f * u - .02f * std::abs(a / 1.9f), r * std::sin(a * w), -r * std::cos(a * w)};
                }, -1);
            }
        }
        // Central spire between the lanterns.
        auto c = f.at(Z * (seat - .070f));
        c.lathe({{.047f, 0}, {.052f, .008f}, {.052f, .022f}, {.040f, .034f}, {.030f, .060f}, {.026f, .12f}, {.030f, .150f}, {.038f, .158f}, {.036f, .168f}, {.024f, .180f}, {.030f, .200f}, {.041f, .226f}, {.040f, .250f}, {.028f, .272f}, {.014f, .285f}, {.011f, .300f}, {.013f, .318f}, {.006f, .380f}, {.0015f, .425f}, {0, .428f}}, iron, 48,
                [](float a, int j) { return j > 9 && j < 13 ? 1 + .035f * std::cos(12 * a) : 1.f; });
    }

    void acorn(float s) {
        Rng r(seed.child("lantern", s > 0));
        float rest = r.range(-.010f, .010f), lean = rest + env.wind_damage * r.range(-.16f, .16f), yaw = r.uniform();
        auto f = shop("Acorn lantern", lantern).with(Mat4::translation({s * armSpan, 0, seat - .012f}) * Mat4::rotation_x(lean) * Mat4::rotation_z(yaw));
        // Cast fitter with a scalloped gallery and set screws.
        f.lathe({{.026f, -.012f}, {.040f, 0}, {.044f, .010f}, {.040f, .024f}, {.046f, .040f}, {.066f, .058f}, {.088f, .068f}, {.106f, .074f}, {.110f, .082f}, {.110f, .112f}, {.106f, .118f}, {.099f, .118f}, {.098f, .080f}}, iron, 72,
                [](float a, int j) { return j >= 8 && j <= 10 ? 1 + .012f * std::cos(24 * a) : 1.f; });
        for (int k = 0; k < 3; ++k) {
            Vec3 d = radial(kTwoPi * k / 3 + .3f);
            f.rod(d * .10f + Z * .097f, d * .122f + Z * .097f, .0042f, zinc, 12);
            f.rod(d * .122f + Z * .097f, d * .128f + Z * .097f, .0085f, zinc, 14);
        }
        // Ribbed bowl: 32 vertical flutes fading toward the crown.
        auto bowl = [](float t) {
            constexpr Vec2 k[] = {{.093f, .078f}, {.100f, .104f}, {.132f, .150f}, {.172f, .205f}, {.197f, .265f}, {.205f, .325f}, {.200f, .385f}, {.184f, .440f}, {.160f, .490f}, {.132f, .532f}, {.108f, .562f}};
            float x = t * (std::size(k) - 1);
            int i = std::min(int(x), int(std::size(k)) - 2);
            float u = x - i;
            auto at = [&](int q) { return k[std::clamp(q, 0, int(std::size(k)) - 1)]; };
            Vec2 a = at(i - 1), b = at(i), c = at(i + 1), d = at(i + 2);
            return (b * 2 + (c - a) * u + (a * 2 - b * 5 + c * 4 - d) * (u * u) + (b * 3 - a - c * 3 + d) * (u * u * u)) * .5f;
        };
        Poly shell;
        for (int j = 0; j <= 44; ++j) shell.push_back(bowl(j / 44.f));
        f.m.double_sided = true;
        f.as(globe).lathe(shell, frosted, 32 * 8, [](float a, int j) {
            float t = j / 44.f, fade = smoothstep(.03f, .13f, t) * smoothstep(1, .90f, t);
            return 1 + fade * (.0135f * std::abs(std::cos(16 * a)) - .008f);
        });
        // Socket, ballast tray and lamp read faintly through the frosting.
        f.lathe({{.060f, .08f}, {.060f, .13f}, {.030f, .15f}, {.028f, .20f}}, core, 32);
        f.lathe({{.024f, .20f}, {.046f, .27f}, {.050f, .32f}, {.036f, .37f}, {.018f, .41f}, {0, .42f}}, core, 32);
        // Vented crown, roof and finial.
        f.lathe({{.116f, .550f}, {.128f, .553f}, {.130f, .562f}, {.122f, .570f}, {.112f, .574f}, {.110f, .592f}, {.120f, .598f}, {.121f, .606f}, {.106f, .618f}, {.078f, .640f}, {.050f, .660f}, {.034f, .672f}, {.026f, .682f}, {.030f, .690f}, {.036f, .702f}, {.036f, .714f}, {.026f, .728f}, {.013f, .740f}, {.009f, .752f}, {.012f, .762f}, {.007f, .792f}, {.0012f, .822f}, {0, .823f}}, iron, 64);
        for (int k = 0; k < 16; ++k) f.with(Mat4::rotation_z(kTwoPi * k / 16)).box({.1112f, 0, .583f}, {.003f, .020f, .010f}, dark, 0);
        if (env.snow_load > .05f) f.lathe({{.122f, .605f}, {.118f, .620f + .05f * env.snow_load}, {.070f, .655f + .06f * env.snow_load}, {.036f, .69f + .03f * env.snow_load}}, snow, 40);
    }

    void pennant() {
        // Twin rods clamp to the shaft and tension a printed canvas banner.
        constexpr float w = .60f, h = 1.32f, x0 = .115f;
        float top = seat - .80f, bottom = top - h;
        auto f = shop("Banner rods", flag);
        for (float z : {top, bottom}) {
            f.rod({.03f, 0, z}, {x0 + w + .035f, 0, z}, .0095f, iron, 18);
            f.at({x0 + w + .035f, 0, z}).with(Mat4::rotation_y(kHalfPi)).lathe({{.0095f, -.004f}, {.014f, 0}, {.018f, .010f}, {.016f, .022f}, {.008f, .030f}, {0, .032f}}, iron, 24);
            f.lathe({{.060f, z - .026f}, {.091f, z - .026f}, {.093f, z - .022f}, {.093f, z + .022f}, {.091f, z + .026f}, {.060f, z + .026f}}, iron, 56);
            f.box({.105f, 0, z}, {.046f, .034f, .040f}, iron, .006f);
            for (float s : sides) bolt(hex, {}, {.105f, s * .017f, z}, Y * s, .0065f);
        }
        if (!banner) return;
        // Printed art, sampled as cloth reflectance: a ridge line under a low sun.
        std::string line1 = params.get_string("banner_top", "OLD"), line2 = params.get_string("banner_bottom", "TOWN");
        std::vector<std::pair<Vec2, Vec2>> pen;
        auto pen_down = [&](Vec2 a, Vec2 b) { pen.push_back({a, b}); };
        Frame::letters(line1, {w * .5f, .335f}, .115f, pen_down);
        Frame::letters(line2, {w * .5f, .175f}, .115f, pen_down);
        auto ink = [&](Vec2 p) {
            constexpr Vec3 cream{.60f, .55f, .43f}, teal{.020f, .092f, .105f};
            Vec3 rgb = lerp({.50f, .235f, .070f}, {.62f, .44f, .20f}, smoothstep(1.28f, .60f, p.y));
            rgb = lerp(rgb, cream, smoothstep(.1335f, .1305f, length(p - Vec2{.37f, .93f})));
            constexpr Vec3 hill[] = {{.225f, .125f, .085f}, {.085f, .105f, .100f}, {.028f, .078f, .080f}};
            for (int k = 0; k < 3; ++k) {
                float crest = .86f - .115f * k + (.17f - .035f * k) * fbm({p.x * (3.2f + k), 4.7f * k, 1.3f}, 4);
                rgb = lerp(hill[k], rgb, smoothstep(-.0015f, .0015f, p.y - crest));
            }
            rgb = lerp(teal, rgb, smoothstep(-.0015f, .0015f, p.y - .445f));
            float d = 1;
            for (auto& [a, b] : pen) {
                Vec2 e = b - a;
                d = std::min(d, length(p - a - e * saturate(dot(p - a, e) / dot(e, e))));
            }
            rgb = lerp(cream, rgb, smoothstep(.0088f, .0112f, d));
            float hem = std::min(std::min(p.x, w - p.x), std::min(p.y, h - p.y));
            rgb = rgb * (1 - .25f * smoothstep(.0012f, 0, std::abs(hem - .020f)));
            float sun = env.age * env.weathering;
            return lerp(rgb, Vec3(luminance(rgb)) + Vec3{.05f, .05f, .05f}, .42f * sun);
        };
        constexpr int nx = 120, ny = 264;
        auto& m = shops.emplace_back();
        m.name = "Printed canvas";
        m.default_part = flag;
        m.default_material = cloth;
        float gust = .018f + .16f * env.wind_damage;
        auto drape = [&](float u, float v) {
            float belly = std::sin(kPi * v);
            float wave = std::sin(7.1f * u + 3.3f * v + grain.x) * .55f + std::sin(3.1f * v * kPi + 4 * u + grain.y) * .35f;
            float pull = .0045f * std::sin(26 * u + grain.z) * (smoothstep(.10f, 0, v) + smoothstep(.90f, 1, v));
            return Vec3{x0 + w * u - .010f * belly * u, gust * (1.1f * belly * (.35f + .9f * u) + .55f * wave * belly) + pull, bottom + h * v};
        };
        for (int side = 0; side < 2; ++side) {
            uint32_t k0 = m.positions.size();
            for (int j = 0; j <= ny; ++j)
                for (int i = 0; i <= nx; ++i) {
                    float u = float(i) / nx, v = float(j) / ny;
                    Vec3 n = normalize(cross(drape(u, v + .002f) - drape(u, v - .002f), drape(u + .002f, v) - drape(u - .002f, v))) * (side ? -1.f : 1.f);
                    m.positions.push_back(drape(u, v) + n * .0009f);
                    m.normals.push_back(n);
                    // A viewer on +Y sees +X at the left.
                    Vec3 c = ink({w * (side ? u : 1 - u), h * v});
                    m.vertex_albedo.push_back(Vec4(c, .30f + .5f * luminance(c)));
                    m.uvs.push_back({u, v});
                    if (i == nx || j == ny) continue;
                    uint32_t a = k0 + j * (nx + 1) + i, b = a + 1, d = a + nx + 1, e = d + 1;
                    if (side) m.indices.insert(m.indices.end(), {a, b, e, a, e, d});
                    else m.indices.insert(m.indices.end(), {a, e, b, a, d, e});
                }
        }
        // Hem pockets wrap the rods.
        for (float z : {top, bottom})
            f.ring({x0 + .002f, 0, z}, {x0 + w - .012f, 0, z}, .0100f, .0118f, z == top ? finish("lamppost_banner_hem_top", B::DefaultNeutral, {.47f, .235f, .075f}, .5f, .82f) : finish("lamppost_banner_hem_bottom", B::DefaultNeutral, {.022f, .090f, .102f}, .34f, .82f), 24);
    }

    void build() {
        height = clampf(params.get_float("height", 4.8f), 3.6f, 6.5f);
        // The seat carries lanterns whose finials set the overall height above the walk.
        seat = walk + height - .81f;
        banner = params.get_float("banner", 1) >= .5f;
        parts();
        palette();
        hex = hex_bolt(base, zinc);
        sweepings(debris, leaf);
        ground();
        pedestal();
        column();
        bracket();
        for (float s : sides) acorn(s);
        pennant();

        CutoutVolume pad;
        pad.center = {0, .5f * (curbY + backY), 0};
        pad.half_extents = {endX + 1, .5f * (curbY - backY) + 1, 1};
        pad.blend_width = 2;
        pad.surface_material = mat_id(B::AsphaltWeathered);
        out.cutouts.push_back(pad);
        auto& hint = out.terrain_hint;
        hint.patch_radius = 34;
        hint.slope_deg = 0;
        hint.relief_amplitude = .012f;
        hint.ground_material = hint.accent_material = mat_id(B::AsphaltWeathered);
        hint.accent_radius = 2;
        hint.scatter_grass = false;
        hint.preferred_camera_dist = 7;
        hint.preferred_target_z = .72f * height;
        close(2100 * 2 * endX * (curbY - backY) * .10 + 2650 * 11.2 * .15 * .4 + 265 + 2 * 17, .6f);
    }
};

bool generate_asset(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out = {};
    out.asset_name = "ornamental_downtown_lamp_post";
    out.category = "structure.road";
    Yard(out, seed, env, params).build();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("ornamental_downtown_lamp_post", "structure.road",
                    "Fluted cast-iron downtown lamp post with twin frosted acorn lanterns, scroll brackets, banner and herringbone brick walk",
                    generate_asset)
