#include "world_internal.hpp"

namespace sierra::tile {
namespace {
constexpr Vec3 up{0, 0, 1};

std::vector<Polygon> triangulate(Polygon p) {
    // Rotated, nearly collinear bays need consistent orientation tests
    // both when accepting an ear and when rejecting points on its diagonal.
    auto orient = [](Vec2 a, Vec2 b, Vec2 c) {
        return (double(b.x) - a.x) * (double(c.y) - a.y) - (double(b.y) - a.y) * (double(c.x) - a.x);
    };
    std::vector<Polygon> faces;
    while (p.size() >= 3) {
        size_t i = 0, count = p.size();
        for (; i < p.size(); ++i) {
            size_t prev = (i + p.size() - 1) % p.size(), next = (i + 1) % p.size();
            auto a = p[prev], b = p[i], c = p[next];
            double area = orient(a, b, c);
            if (area < 0) continue;
            bool ear = true;
            if (area > 1e-7f) {
                for (size_t j = 0; j < p.size(); ++j) {
                    if (j == i || j == next || j == prev) continue;
                    if (orient(a, b, p[j]) >= 0 && orient(b, c, p[j]) >= 0 && orient(c, a, p[j]) >= 0) {
                        ear = false;
                        break;
                    }
                }
                if (!ear) continue;
                faces.push_back({a, b, c});
            }
            p.erase(p.begin() + i);
            break;
        }
        if (i == count) throw std::runtime_error("Cannot triangulate building footprint");
    }
    return faces;
}

bool inside(const Polygon& p, Vec2 q) {
    bool hit = false;
    Vec2 a = p.back();
    for (auto b : p) {
        if ((a.y > q.y) != (b.y > q.y) && q.x < (b.x - a.x) * (q.y - a.y) / (b.y - a.y) + a.x) hit = !hit;
        a = b;
    }
    return hit;
}

// x and y are full edge vectors. The lower south-west corner is the origin.
void box(Mesh& m, Vec3 origin, Vec3 x, Vec3 y, Vec3 z, MaterialId mat, PartId part) {
    auto a = origin, b = a + x, c = b + y, d = a + y;
    quad(m, d, c, b, a, mat, part);
    quad(m, a + z, b + z, c + z, d + z, mat, part);
    quad(m, a, b, b + z, a + z, mat, part);
    quad(m, b, c, c + z, b + z, mat, part);
    quad(m, c, d, d + z, c + z, mat, part);
    quad(m, d, a, a + z, d + z, mat, part);
}

struct Plane {
    Vec2 gradient;
    float offset;
    float operator()(Vec2 p) const { return offset + dot(gradient, p); }

    // Subtract coefficients before evaluating the bisector. Subtracting
    // rounded heights can put the same vertex on both sides under fast-math.
    auto above(Plane b) const {
        double x = double(gradient.x) - b.gradient.x, y = double(gradient.y) - b.gradient.y;
        double z = double(offset) - b.offset;
        return [=](Vec2 q) { return float(x * q.x + y * q.y + z); };
    }
};

struct Wing {
    float x0, x1, y0, y1;
};

// Sweep between footprint vertices. Carry the intersection of each run with
// the previous runs, so a projecting bay continues back through the main roof.
// Only maximal rectangles contribute to the upper envelope at a common pitch.
std::vector<Wing> wings(const Polygon& uv) {
    std::vector<float> rows;
    for (auto q : uv) rows.push_back(q.y);
    std::sort(rows.begin(), rows.end());
    std::vector<Wing> result, active;
    for (size_t i = 1; i < rows.size(); ++i) {
        float y0 = rows[i - 1], y1 = rows[i];
        if (y1 <= y0) continue;
        std::vector<float> cuts;
        auto a = uv.back();
        for (auto b : uv) {
            if ((a.y <= y0) != (b.y <= y0)) {
                // Cover both ends of a skew edge. The actual roof is always
                // trimmed back to the survey polygon, including its notches.
                float dx = (b.x - a.x) / (b.y - a.y);
                float y = (b.y > a.y) == (dx > 0) ? y1 : y0;
                cuts.push_back(a.x + dx * (y - a.y));
            }
            a = b;
        }
        std::sort(cuts.begin(), cuts.end());
        std::vector<Wing> next;
        for (size_t j = 1; j < cuts.size(); j += 2) {
            float l = cuts[j - 1], r = cuts[j];
            auto extend = [&](Wing w) {
                if (w.x1 <= w.x0) return;
                for (auto& other : next)
                    if (other.x0 <= w.x0 && other.x1 >= w.x1 && other.y0 <= w.y0) return;
                next.push_back(w);
            };
            for (auto& w : active) extend({std::max(l, w.x0), std::min(r, w.x1), w.y0, y1});
            extend({l, r, y0, y1});
        }
        for (auto& w : active) {
            bool continued = std::any_of(next.begin(), next.end(), [&](Wing b) {
                return b.x0 <= w.x0 && b.x1 >= w.x1 && b.y0 <= w.y0;
            });
            if (!continued) result.push_back(w);
        }
        active = std::move(next);
    }
    result.insert(result.end(), active.begin(), active.end());
    return result;
}

struct Roof {
    std::vector<Plane> planes;
    std::vector<std::vector<size_t>> pitches;
    Vec2 u, v;
    float xmin = INFINITY, xmax = -INFINITY, ymin = INFINITY, ymax = -INFINITY;
    bool flat;

    Roof(const Polygon& p, const std::string& type, float azimuth, float eave, float ridge, float area) {
        u = {std::cos(azimuth), std::sin(azimuth)};
        v = left(u);
        bool concave = false;
        for (size_t i = 0; i < p.size(); ++i) {
            auto point = p[i];
            concave |= cross2(point - p[(i + p.size() - 1) % p.size()], p[(i + 1) % p.size()] - point) < -1e-5f;
            xmin = std::min(xmin, dot(point, u));
            xmax = std::max(xmax, dot(point, u));
            ymin = std::min(ymin, dot(point, v));
            ymax = std::max(ymax, dot(point, v));
        }
        float rise = ridge - eave;
        flat = type == "flat" || rise < .001f;
        if (flat)
            planes.push_back({{}, eave});
        else if (type == "shed") {
            float slope = rise / (ymax - ymin);
            planes.push_back({v * slope, eave - slope * ymin});
        } else if (concave && p.size() >= 6 && area < .88f * (xmax - xmin) * (ymax - ymin)) {
            fit_wings(p, type == "gable", eave, rise);
            if (!pitches.empty()) return;
        }
        if (planes.empty()) {
            float slope = 2 * rise / (ymax - ymin);
            planes.push_back({v * slope, eave - slope * ymin});
            planes.push_back({v * (-slope), eave + slope * ymax});
            if (type == "hip") {
                float hip = 2 * rise / std::min(xmax - xmin, ymax - ymin);
                planes.push_back({u * hip, eave - hip * xmin});
                planes.push_back({u * (-hip), eave + hip * xmax});
            }
        }
        pitches.emplace_back();
        for (size_t i = 0; i < planes.size(); ++i) pitches.back().push_back(i);
    }
    void fit_wings(const Polygon& p, bool gable, float eave, float rise) {
        Polygon uv;
        // Ignore redundant survey points in the fit only. Each extra row
        // through a skew wall would otherwise spawn narrow pitched strips.
        auto snap = [](float t) { return std::round(t * 1000) * .001f; };
        for (size_t i = 0; i < p.size(); ++i) {
            auto a = p[(i + p.size() - 1) % p.size()], b = p[i], c = p[(i + 1) % p.size()];
            if (dot(b - a, c - b) >= 0 && std::abs(cross2(b - a, c - a)) < .01f * length(c - a)) continue;
            uv.push_back({snap(dot(b, u)), snap(dot(b, v))});
        }
        auto parts = wings(uv);
        // Only complete, exposed ends are gables. At elbows and internal
        // ends the hip dies into the next wing.
        auto end = [&](Vec2 a, Vec2 b) {
            if (!gable) return false;
            for (size_t i = 0; i < uv.size(); ++i)
                if (length(uv[i] - a) < .03f && length(uv[(i + 1) % uv.size()] - b) < .03f) return true;
            return false;
        };
        float depth = 0;
        auto add = [&](Vec2 axis, float start) {
            Plane plane{axis, -start};
            auto same = [&](Plane other) {
                return other.gradient.x == plane.gradient.x && other.gradient.y == plane.gradient.y &&
                       other.offset == plane.offset;
            };
            size_t i = std::find_if(planes.begin(), planes.end(), same) - planes.begin();
            if (i == planes.size()) planes.push_back(plane);
            pitches.back().push_back(i);
        };
        for (auto w : parts) {
            pitches.emplace_back();
            Vec2 a{w.x0, w.y0}, b{w.x1, w.y0}, c{w.x1, w.y1}, d{w.x0, w.y1};
            float x = w.x1 - w.x0, y = w.y1 - w.y0;
            // A square garage may only have an exposed end across the main ridge.
            bool along = x > y || (x == y && (end(d, a) || end(b, c)));
            if (!along || !end(d, a)) add(u, w.x0);
            if (!along || !end(b, c)) add(u * -1, -w.x1);
            if (along || !end(a, b)) add(v, w.y0);
            if (along || !end(c, d)) add(v * -1, -w.y1);
            depth = std::max(depth, std::min(x, y));
        }
        // Scale the distance fields together to preserve a common pitch.
        for (auto& plane : planes) {
            plane.gradient *= 2 * rise / depth;
            plane.offset = eave + plane.offset * (2 * rise / depth);
        }
    }
    size_t face(Vec2 p) const {
        float z = -INFINITY;
        size_t best = 0;
        for (auto& wing : pitches) {
            size_t low = wing.front();
            for (auto i : wing)
                if (planes[i](p) < planes[low](p)) low = i;
            if (planes[low](p) > z) {
                z = planes[low](p);
                best = low;
            }
        }
        return best;
    }
    float height(Vec2 p) const { return planes[face(p)](p); }

    // Each wing is a lower envelope. Its part above the incumbent face
    // is convex. Peel off the losing half-planes, then split the winning
    // region into the new pitches. Shared planes belong to the first wing.
    void surface(Mesh& m, Polygon p, MaterialId mat, float offset = 0,
                 size_t wing = 0, size_t current = 0) const {
        if (p.size() < 3) return;
        if (wing == pitches.size()) {
            auto point = [&](Vec2 q) { return xyz(q, planes[current](q) + offset); };
            for (size_t i = 2; i < p.size(); ++i) {
                Vec2 a = p[i - 1] - p[0], b = p[i] - p[0];
                // Reject slivers whose winding is lost in the float mesh.
                float area = cross2(a, b), tolerance = 2e-7f * (dot(a, a) + dot(b, b));
                if (offset < 0 ? area < -tolerance : area > tolerance)
                    triangle(m, point(p[0]), point(p[i - 1]), point(p[i]), mat, 7);
            }
            return;
        }
        auto& ids = pitches[wing];
        if (wing) {
            for (auto i : ids) {
                auto diff = planes[i].above(planes[current]);
                auto hidden = [&](Vec2 q) { return diff(q) <= 0; };
                if (i == current || std::all_of(p.begin(), p.end(), hidden))
                    return surface(m, std::move(p), mat, offset, wing + 1, current);
            }
            for (auto i : ids) {
                auto diff = planes[i].above(planes[current]);
                surface(m, clip(p, [&](Vec2 q) { return -diff(q); }), mat, offset, wing + 1, current);
                p = clip(p, diff);
                if (p.size() < 3) return;
            }
        }
        for (auto i : ids) {
            auto patch = p;
            for (auto j : ids)
                if (i != j) patch = clip(patch, planes[j].above(planes[i]));
            surface(m, std::move(patch), mat, offset, wing + 1, i);
        }
    }
    void edge(Mesh& m, Vec2 a, Vec2 b, float bottom, MaterialId mat, bool fascia) const {
        std::vector<float> splits{0, 1};
        for (size_t i = 0; i < planes.size(); ++i)
            for (size_t j = 0; j < i; ++j) {
                auto diff = planes[i].above(planes[j]);
                float da = diff(a), db = diff(b);
                if (da * db < 0) splits.push_back(da / (da - db));
            }
        std::sort(splits.begin(), splits.end());
        for (size_t i = 1; i < splits.size(); ++i) {
            auto p = a + (b - a) * splits[i - 1], q = a + (b - a) * splits[i];
            float h = height(p), k = height(q);
            if (!fascia) {
                h = std::max(bottom, h);
                k = std::max(bottom, k);
            }
            quad(m, xyz(p, fascia ? h - .16f : bottom), xyz(q, fascia ? k - .16f : bottom), xyz(q, k), xyz(p, h),
                 mat, fascia ? 7 : 6);
        }
    }

    void seams(Mesh& mesh, const Polygon& eaves, MaterialId cap, bool micro) const {
        for (size_t i = 0; i < planes.size(); ++i)
            for (size_t j = 0; j < i; ++j) {
                auto a = planes[i], b = planes[j];
                Vec2 dg = a.gradient - b.gradient;
                if (dot(dg, dg) < 1e-10f) continue;
                Vec2 normal = unit(dg), dir = left(normal);
                Vec2 origin = dg * ((b.offset - a.offset) / dot(dg, dg));
                // The two faces can only change visibility at an eave or
                // a third plane crossing their common line.
                std::vector<float> cuts;
                auto prev = eaves.back();
                for (auto q : eaves) {
                    float l = dot(prev - origin, normal), r = dot(q - origin, normal);
                    if ((l < 0) != (r < 0))
                        cuts.push_back(dot(prev + (q - prev) * (l / (l - r)) - origin, dir));
                    prev = q;
                }
                if (cuts.empty()) continue;
                for (auto c : planes) {
                    float denom = dot(c.gradient - a.gradient, dir);
                    if (std::abs(denom) > 1e-6f) cuts.push_back((a(origin) - c(origin)) / denom);
                }
                std::sort(cuts.begin(), cuts.end());
                for (size_t k = 1; k < cuts.size(); ++k) {
                    float l = cuts[k - 1], r = cuts[k];
                    if (r - l < .001f) continue;
                    Vec2 mid = origin + dir * (.5f * (l + r));
                    if (!inside(eaves, mid)) continue;
                    Vec2 probe = normal * std::min(.001f, (r - l) * .1f);
                    auto pos = face(mid + probe), neg = face(mid - probe);
                    bool valley = pos == i && neg == j;
                    bool ridge = pos == j && neg == i;
                    if (!ridge && !(micro && valley)) continue;
                    Vec2 p = origin + dir * l, q = origin + dir * r;
                    auto mat = valley ? mat_id(B::GalvanizedSteel) : cap;
                    auto emit_cap = [&](Plane plane, float side) {
                        // Cap width is measured on the pitched face, not in plan.
                        float slope = dot(plane.gradient, normal);
                        Vec2 d = normal * (side * (valley ? .065f : .15f) / std::hypot(1.f, slope));
                        float lift = valley ? .008f : .046f;
                        auto x = xyz(p, a(p) + lift), y = xyz(q, a(q) + lift);
                        // Pull the outside corners of a hip cap back to the fascia.
                        auto lip = [&](Vec2 end, Vec2 inward) {
                            Vec2 edge = end + d;
                            if (!inside(eaves, edge + inward * .001f))
                                edge += inward * std::min(length(d), (r - l) * .5f);
                            return xyz(edge, plane(edge) + .004f);
                        };
                        auto s = lip(p, dir), t = lip(q, dir * -1);
                        if (side > 0) quad(mesh, s, t, y, x, mat, 7);
                        else quad(mesh, x, y, t, s, mat, 7);
                    };
                    emit_cap(planes[pos], 1);
                    emit_cap(planes[neg], -1);
                }
            }
    }
};

struct Facade {
    Mesh& mesh;
    Vec3 origin, x, y;
    MaterialId wall, trim, foundation;
    MicroDetailType detail;
    bool residential, shutters;
    int garage_side;
    Seed seed;
    float grade;
    Vec3 point(float u, float z, float depth = 0) const { return origin + x * u + y * depth + up * z; }
    void rect(float l, float r, float b, float t, MaterialId mat, float depth = 0, PartId part = 6) {
        quad(mesh, point(l, b, depth), point(r, b, depth), point(r, t, depth), point(l, t, depth), mat, part);
    }
    void block(float l, float r, float b, float t, float d, float depth, MaterialId mat) {
        box(mesh, point(l, b, d), x * (r - l), y * depth, up * (t - b), mat, 6);
    }
    void drain(Vec2 a, Vec2 b, float z, float grade) {
        auto metal = mat_id(B::GalvanizedSteel);
        auto along = unit(b - a);
        auto out = xyz(left(along) * -1);
        Vec3 start = xyz(a, z - .038f) + out * .069f, run = xyz(b - a);
        Vec3 prev = start - out * .07f;
        for (int k = 1; k <= 8; ++k) {
            float angle = k * kPi / 8;
            Vec3 next = start - (out * std::cos(angle) + up * std::sin(angle)) * .07f;
            quad(mesh, prev, next, next + run, prev + run, metal, 7);
            triangle(mesh, start, prev, next, metal, 7);
            triangle(mesh, start + run, next + run, prev + run, metal, 7);
            prev = next;
        }
        box(mesh, prev, run, out * -.014f, up * .013f, metal, 7);
        if (z < grade + 1.25f) return;
        float s = std::clamp(.115f - dot(start - origin, x), .12f, length(run) - .12f);
        auto outlet = start + xyz(along) * s - up * .065f;
        float l = .075f, d = dot(outlet - origin, y) - .04f;
        float neck = dot(outlet - origin, x) - .04f;
        block(neck, neck + .08f, z - .24f, outlet.z, d, .08f, metal);
        auto elbow = x * (neck - l) + y * (d + .124f) + up * .28f;
        box(mesh, point(l, z - .52f, -.124f), x * .08f, y * .08f, elbow, metal, 6);
        block(l, l + .08f, grade + .22f, z - .52f, -.124f, .08f, metal);
        for (float level : {grade + .38f, z - .72f})
            block(l - .007f, l + .087f, level, level + .029f, -.131f, .137f, trim);
        box(mesh, point(l, grade + .075f, -.31f), x * .08f, y * .08f, y * .186f + up * .145f, metal, 6);
    }
    void parapet(float span, float h, bool micro, MaterialId cap) {
        if (micro && span > 5) {
            float l = span - .91f, r = l + .24f;
            block(0, l, h - .02f, h + .36f, 0, .18f, wall);
            block(r, span, h - .02f, h + .36f, 0, .18f, wall);
            block(l, r, h + .14f, h + .36f, 0, .18f, wall);
            auto steel = mat_id(B::GalvanizedSteel);
            box(mesh, point(l, h, -.23f), x * .24f, y * .46f, up * .012f, steel, 7);
            for (float pos : {l, r - .012f})
                box(mesh, point(pos, h, -.23f), x * .012f, y * .42f, up * .08f, steel, 7);
        } else block(0, span, h - .02f, h + .36f, 0, .18f, wall);
        block(-.02f, span + .02f, h + .36f, h + .405f, -.023f, .227f, cap);
    }
    void skin(float l, float r, float b, float t) {
        using D = MicroDetailType;
        if (t <= b || r <= l) return;
        if (b < .24f) {
            float z = std::min(.24f, t);
            rect(l, r, b, z, foundation, -.012f);
            if (z == .24f) block(l, r, .205f, .254f, -.057f, .062f, trim);
            b = z;
        }
        if (t <= b) return;
        float pitch = detail == D::ClapboardSiding ? .147f : detail == D::CedarShake ? .196f : 0;
        if (pitch > 0) {
            // Clip each course to the actual opening. The visible underside
            // casts the shadow line, including underneath wide window sills.
            for (int row = int(std::floor(b / pitch)); row * pitch < t; ++row) {
                float z = pitch * row, lo = std::max(z, b), hi = std::min(z + pitch, t);
                auto face = [&](float q) { return -.029f + .016f * (q - z) / pitch; };
                float a = face(lo), c = face(hi);
                quad(mesh, point(l, lo, a), point(r, lo, a), point(r, hi, c), point(l, hi, c), wall, 6);
                quad(mesh, point(l, lo, -.012f), point(r, lo, -.012f), point(r, lo, a), point(l, lo, a), wall, 6);
            }
            return;
        }
        rect(l, r, b, t, wall);
        if (detail == D::BoardAndBatten) {
            float phase = dot(origin, x);
            for (int i = int(std::ceil((l + phase) / .31f)); i * .31f - phase < r; ++i) {
                float u = i * .31f - phase;
                block(std::max(l, u - .022f), std::min(r, u + .022f), b, t, -.018f, .02f, wall);
            }
        }
    }
    void sconce(float u, float z) {
        auto metal = mat_id(B::DarkPaintedWood);
        block(u - .053f, u + .053f, z - .13f, z + .13f, -.076f, .08f, metal);
        block(u - .065f, u + .065f, z - .11f, z + .11f, -.19f, .125f, mat_id(B::LimeMortar));
        for (float v : {z - .14f, z + .11f})
            block(u - .087f, u + .087f, v, v + .03f, -.21f, .164f, metal);
        for (float side : {u - .07f, u + .059f})
            block(side, side + .011f, z - .11f, z + .11f, -.196f, .012f, metal);
    }
    void entry(float l, float r, float z, float top, float pitch, float h) {
        auto metal = mat_id(B::GalvanizedSteel);
        block(r - .19f, r - .14f, z + .91f, z + 1.10f, .018f, .09f, metal);
        sconce(r + .26f, z + 1.74f);
        if (pitch < 2.25f || h < 2.7f || !residential) {
            block(l - .16f, r + .16f, z - .18f, z + .04f, -.72f, .74f, mat_id(B::CastConcrete));
            return;
        }
        float width = std::min(1.54f, pitch * .49f);
        float a = (l + r) * .5f - width, b = a + 2 * width;
        float base = std::min(z - .26f, grade - .26f);
        block(a, b, base, z - .07f, -1.52f, 1.54f, foundation);
        block(a - .025f, b + .025f, z - .07f, z + .012f, -1.56f, 1.58f, mat_id(B::WeatheredConcrete));
        int risers = std::clamp(int(std::ceil((z - grade) / .17f)), 1, 6);
        float rise = (z - grade) / risers;
        for (int j = 1; j < risers; ++j) {
            float tread = -1.52f - j * .305f;
            block(l - .23f, r + .23f, base - .42f, z - j * rise, tread, .31f, mat_id(B::CastConcrete));
        }
        float beam = top + .19f;
        for (float u : {a + .14f, b - .14f}) {
            block(u - .158f, u + .158f, z, z + .62f, -1.49f, .316f, foundation);
            block(u - .185f, u + .185f, z + .62f, z + .69f, -1.52f, .37f, mat_id(B::LimeMortar));
            block(u - .095f, u + .095f, z + .69f, beam, -1.43f, .19f, trim);
            block(u - .13f, u + .13f, beam - .22f, beam - .14f, -1.46f, .26f, trim);
            for (float rail : {z + .12f, z + .84f})
                block(u - .045f, u + .045f, rail, rail + .074f, -1.32f, 1.32f, trim);
            for (int k = 1; k < 10; ++k)
                block(u - .019f, u + .019f, z + .19f, z + .84f, -.13f * k, .038f, trim);
        }
        block(a, b, beam - .16f, beam, -1.46f, .26f, trim);
        auto slope = y * 1.8f + up * .21f;
        auto start = point(a - .16f, beam, -1.79f);
        auto run = x * (b - a + .32f);
        box(mesh, start, run, slope, up * .092f, trim, 6);
        box(mesh, start + up * .092f, run, slope, up * .039f, mat_id(B::AsphaltWeathered), 7);
        for (float u = a + .07f; u < b; u += .447f)
            box(mesh, point(u, beam - .094f, -1.75f), x * .055f, slope, up * .1f, trim, 6);
    }
    void glazing(float l, float r, float sill, float top, float frame, int bay) {
        float mid = (l + r) / 2, h = top - sill;
        auto glass = mat_id(B::ArchitecturalGlass);
        rect(l, r, sill, top, glass, .102f, 8);
        rect(l, r, sill, top, mat_id(B::DarkInterior), .81f);
        // Deep reveals close the light box even at acute viewing angles.
        for (float u : {l, r})
            quad(mesh, point(u, sill, .17f), point(u, top, .17f), point(u, top, .81f), point(u, sill, .81f), trim, 6);
        for (float z : {sill, top})
            quad(mesh, point(l, z, .17f), point(r, z, .17f), point(r, z, .81f), point(l, z, .81f), trim, 6);
        block(mid - .023f, mid + .023f, sill + frame, top - frame, .047f, .064f, trim);
        float bar = top - h * (residential ? .39f : .24f);
        block(l + frame, r - frame, bar, bar + .038f, .041f, .068f, trim);
        if (!residential) return;
        Rng rng(seed.child("window", bay));
        if (rng.chance(.48f)) {
            float drop = h * rng.range(.17f, .77f);
            for (float z = top - .052f; z > top - drop; z -= .052f)
                quad(mesh, point(l, z, .238f), point(r, z, .238f),
                     point(r, z + .034f, .27f), point(l, z + .034f, .27f), mat_id(B::LimeMortar), 6);
        } else {
            float folds = rng.range(.12f, .25f) * (r - l);
            for (float edge : {l, r - folds})
                for (int k = 0; k < 8; ++k) {
                    float a = edge + folds * k / 8, b = a + folds / 8;
                    float d = k % 2 ? .36f : .30f;
                    quad(mesh, point(a, sill, d), point(b, sill, .66f - d),
                         point(b, top, .66f - d), point(a, top, d), mat_id(B::LimeMortar), 6);
                }
        }
        for (float u : {(l + mid) * .5f, (mid + r) * .5f})
            block(u - .011f, u + .011f, bar, top - frame, .066f, .041f, trim);
    }
    void story(float span, float z, float h, float ratio, bool entrance, bool detail) {
        int bays = std::max(1, int(span / (residential ? 3.1f : 3.6f)));
        if (entrance && garage_side && span >= 8) bays = std::max(3, bays);
        float pitch = span / bays;
        if (!detail || pitch < 1.5f || h < 1.2f) {
            if (detail) skin(0, span, z, z + h);
            else rect(0, span, z, z + h, wall);
            return;
        }
        for (int j = 0; j < bays; ++j) {
            float a = j * pitch, b = (j + 1) * pitch;
            bool door = entrance && j == (garage_side < 0 ? bays - 1 : 0);
            bool garage = entrance && garage_side && j == (garage_side < 0 ? 0 : bays - 1) && span >= 8;
            if (!door && !garage && ratio <= 0) {
                skin(a, b, z, z + h);
                continue;
            }
            float factor = std::sqrt(clampf(ratio, 0, .72f));
            float w = garage ? pitch - .28f : door ? 1.05f : pitch * factor;
            float doorstep = door && residential ? std::min(.32f, .1f * h) : 0;
            float height = garage ? std::min(h - .27f, 2.38f) : door ? std::min(h - doorstep - .27f, 2.13f) : h * factor;
            float l = (a + b - w) / 2, r = l + w, sill = z + ((door || garage) ? doorstep : .53f * (h - height)),
                  top = sill + height;
            skin(a, l, z, z + h);
            skin(r, b, z, z + h);
            skin(l, r, z, sill);
            skin(l, r, top, z + h);
            float frame = std::min(.068f, .15f * std::min(w, height));
            block(l, l + frame, sill, top, -.057f, .26f, trim);
            block(r - frame, r, sill, top, -.057f, .26f, trim);
            block(l, r, top - frame, top, -.061f, .27f, trim);
            block(l, r, sill, sill + frame, -.056f, .25f, trim);
            if (door || garage) {
                auto timber = mat_id(B::WeatheredTimber);
                rect(l, r, sill, top, garage ? trim : timber, .10f);
                int rows = garage ? 5 : 3, cols = garage ? std::max(3, int(w / .72f)) : 2;
                float dx = (w - 2 * frame) / cols, dz = (height - 2 * frame) / rows;
                for (int row = 0; row < rows; ++row)
                    for (int col = 0; col < cols; ++col) {
                        float x0 = l + frame + dx * col, z0 = sill + frame + dz * row;
                        float gap = garage ? .012f : .048f;
                        bool pane = row == rows - 1;
                        block(x0 + gap, x0 + dx - gap, z0 + gap, z0 + dz - gap, .074f, .031f, timber);
                        if (pane) {
                            rect(x0 + .059f, x0 + dx - .059f, z0 + .066f, z0 + dz - .066f, mat_id(B::DarkInterior), .07f);
                            rect(x0 + .059f, x0 + dx - .059f, z0 + .066f, z0 + dz - .066f, mat_id(B::ArchitecturalGlass), .048f, 8);
                        } else {
                            block(x0 + .086f, x0 + dx - .086f, z0 + .076f, z0 + dz - .076f, .056f, .02f, timber);
                        }
                    }
                if (door) entry(l, r, sill, top, pitch, h);
                if (garage) {
                    sconce(l - .13f, sill + 1.78f);
                    for (float u : {l + .093f, r - .27f})
                        for (float v : {sill + .27f, top - .61f})
                            block(u, u + .18f, v, v + .032f, .024f, .06f, mat_id(B::DarkPaintedWood));
                }
            } else {
                float lip = std::min(.09f, (pitch - w) * .35f);
                block(l - lip, r + lip, sill - .058f, sill + .008f, -.125f, .14f, trim);
                block(l - lip, r + lip, top - .012f, top + .061f, -.069f, .085f, trim);
                glazing(l, r, sill, top, frame, j + int(z * 100));
                if (residential && shutters && pitch - w > .8f) {
                    for (float u : {l - .36f, r + .044f}) {
                        block(u, u + .315f, sill, top, -.066f, .046f, mat_id(B::DarkPaintedWood));
                        for (float v : {sill + .14f, top - .2f})
                            block(u, u + .315f, v, v + .06f, -.079f, .018f, trim);
                    }
                }
            }
        }
    }
};

// Rectangle half-axes are in plan view. Check the boundary too, since all
// four corners can be inside while a strip bridges a courtyard.
bool fits(const Polygon& p, Vec2 center, Vec2 a, Vec2 b) {
    if (!inside(p, center)) return false;
    Vec2 prev = p.back() - center;
    for (auto q : p) {
        Vec2 next = q - center;
        auto separated = [&](Vec2 n) {
            float extent = std::abs(dot(a, n)) + std::abs(dot(b, n));
            float l = dot(prev, n), r = dot(next, n);
            return std::min(l, r) > extent || std::max(l, r) < -extent;
        };
        if (!separated(a) && !separated(b) && !separated(left(next - prev))) return false;
        prev = next;
    }
    return true;
}

struct RoofUnit {
    Vec2 center, a, b;
    float extent(Vec2 dir) const { return std::abs(dot(a, dir)) + std::abs(dot(b, dir)); }
};

void services(Mesh& m, const Roof& roof, const Polygon& p, std::vector<RoofUnit>& units,
              MaterialId rubber, float area) {
    float h = roof.height({});
    size_t count = units.size();
    for (size_t i = 1; i < count; ++i) {
        auto a = units[i];
        float best = INFINITY;
        RoofUnit path;
        for (size_t j = 0; j < i; ++j) {
            auto b = units[j];
            Vec2 dir = unit(b.center - a.center);
            Vec2 start = a.center + dir * a.extent(dir), end = b.center - dir * b.extent(dir);
            float span = dot(end - start, dir);
            if (span < .2f || span >= best) continue;
            RoofUnit strip{(start + end) * .5f, (end - start) * .5f, left(dir) * .36f};
            if (!fits(p, strip.center, strip.a, strip.b)) continue;
            path = strip;
            best = span;
        }
        if (!std::isfinite(best)) continue;
        box(m, xyz(path.center - path.a - path.b, h), xyz(path.a * 2), xyz(path.b * 2), up * .018f, rubber, 7);
        units.push_back(path);
    }
    if (area <= 110) return;
    auto u = roof.u, v = roof.v;
    for (float t : {.25f, .75f}) {
        Vec2 q = u * lerpf(roof.xmin, roof.xmax, t) + v * lerpf(roof.ymin, roof.ymax, .27f);
        if (!fits(p, q, u * 1.35f, v * .95f)) continue;
        if (std::any_of(units.begin(), units.end(), [&](RoofUnit r) {
                return std::abs(dot(q - r.center, u)) < r.extent(u) + 1.15f &&
                       std::abs(dot(q - r.center, v)) < r.extent(v) + .78f;
            })) continue;
        auto a = xyz(u), b = xyz(v);
        auto metal = mat_id(B::GalvanizedSteel);
        Vec3 base = xyz(q, h) - a * .89f - b * .55f;
        box(m, base, a * 1.78f, b * 1.1f, up * .14f, rubber, 7);
        base += up * .14f;
        for (float x : {0.f, .86f, 1.72f})
            box(m, base + a * x, a * .06f, b * 1.1f, up * .072f, metal, 7);
        for (float y : {0.f, 1.04f})
            box(m, base + b * y, a * 1.78f, b * .06f, up * .07f, metal, 7);
        box(m, base + (a + b) * .03f + up * .025f, a * 1.72f, b * 1.04f, up * .022f,
            mat_id(B::ArchitecturalGlass), 8);
        units.push_back({q, u * .89f, v * .55f});
    }
}

void equipment(Mesh& mesh, const Roof& roof, const Polygon& p, Vec2 anchor, const Value& building,
               MaterialId silicon, MaterialId frame, MaterialId rubber, float area, bool micro) {
    auto metal = mat_id(B::GalvanizedSteel);
    bool chimney = building.get("has_chimney", false), solar = building.get("has_solar_panels", false);
    Vec2 u = roof.u, v = roof.v;
    if (roof.flat && !solar) {
        std::vector<RoofUnit> units;
        for (auto& unit : building.items("roof_units")) {
            Vec2 center{unit.at("x").number<float>(), unit.at("y").number<float>()};
            center = center - anchor;
            Vec2 w = u * positive(unit.at("width_m").number<float>(), "width_m");
            Vec2 d = v * positive(unit.at("depth_m").number<float>(), "depth_m");
            Vec3 z = up * positive(unit.at("height_m").number<float>(), "height_m");
            Vec2 corner = center - (w + d) * .5f;
            if (!fits(p, center, w * .5f, d * .5f)) continue;
            units.push_back({center, w * .5f, d * .5f});
            Vec3 origin = xyz(corner, roof.height(center)), a = xyz(w), b = xyz(d);
            // Keep the raised curb, enclosure, intake and grille inside
            // the measured envelope, including the top of the louvres.
            auto dark = mat_id(B::DarkInterior);
            box(mesh, origin + (a + b) * .05f, a * .9f, b * .9f, z * .12f, dark, 7);
            box(mesh, origin + z * .12f, a, b, z * .84f, metal, 7);
            Vec3 vent = origin + a * .1f + b * .12f + z * .96f;
            box(mesh, vent, a * .55f, b * .76f, z * .01f, dark, 7);
            if (micro) {
                int slats = std::clamp(int(length(d) * 10), 4, 32);
                for (int k = 0; k < slats; ++k)
                    box(mesh, vent + b * (.76f * k / slats) + z * .01f,
                        a * .55f, b * (.32f / slats), z * .03f, metal, 7);
            }
            box(mesh, origin + a * .69f + b * .07f + z * .96f, a * .25f, b * .86f, z * .04f, metal, 7);
        }
        if (micro) services(mesh, roof, p, units, rubber, area);
    }
    // Subtle residential roof exhaust vents break up bare pitched shingle planes.
    if (!roof.flat && !solar && micro) {
        auto seed = Seed::from_u64(building.at("instance_id").number<uint64_t>());
        Rng vrng(seed.child("vents"));
        float span_u = roof.xmax - roof.xmin, span_v = roof.ymax - roof.ymin;
        if (span_u > 6.f && span_v > 5.f) {
            int n_vents = vrng.range_int(2, 4);
            auto dark = mat_id(B::DarkInterior);
            auto a = xyz(u), b = xyz(v);
            bool skylight = !chimney && area > 150 && Rng(seed.child("skylight")).chance(.18f);
            for (int k = 0; k < n_vents; ++k) {
                float ux = lerpf(roof.xmin + 1.4f, roof.xmax - 1.4f, (k + vrng.range(.2f, .8f)) / n_vents);
                float side = (k % 2 == 0) ? vrng.range(.62f, .82f) : vrng.range(.18f, .38f);
                float vy = lerpf(roof.ymin + 1.1f, roof.ymax - 1.1f, side);
                Vec2 q = u * ux + v * vy;
                float rx = skylight ? .54f : .36f, ry = skylight ? .74f : .36f;
                if (!fits(p, q, u * rx, v * ry)) continue;
                auto plane = roof.planes[roof.face(q)];
                bool clear = true;
                for (float i : {-rx, rx})
                    for (float j : {-ry, ry}) {
                        auto corner = q + u * i + v * j;
                        clear &= std::abs(roof.height(corner) - plane(corner)) < .001f;
                    }
                if (!clear) continue;
                Vec3 base = xyz(q, roof.height(q));
                auto across = xyz(u, dot(plane.gradient, u));
                auto along = xyz(v, dot(plane.gradient, v));
                if (skylight) {
                    box(mesh, base - across * .46f - along * .66f, across * .92f, along * 1.32f, up * .12f, metal, 7);
                    box(mesh, base - across * .41f - along * .61f + up * .12f, across * .82f, along * 1.22f,
                        up * .01f, dark, 7);
                    box(mesh, base - across * .41f - along * .61f + up * .13f, across * .82f, along * 1.22f,
                        up * .01f, mat_id(B::ArchitecturalGlass), 8);
                    skylight = false;
                    continue;
                }
                box(mesh, base - across * .30f - along * .32f, across * .60f, along * .64f, up * .012f, rubber, 7);
                float rise = .20f * (std::abs(across.z) + std::abs(along.z));
                box(mesh, base - a * .20f - b * .20f - up * (rise + .02f), a * .40f, b * .40f,
                    up * (2 * rise + .10f), dark, 7);
                box(mesh, base - a * .23f - b * .23f + up * (rise + .08f), a * .46f, b * .46f,
                    up * .04f, metal, 7);
            }
        }
    }
    Vec2 chimney_xy;
    if (chimney) {
        float best = INFINITY;
        Vec2 target = u * lerpf(roof.xmin, roof.xmax, .22f) + v * lerpf(roof.ymin, roof.ymax, .65f);
        for (float x = roof.xmin + .5f; x < roof.xmax; x += .65f)
            for (float y = roof.ymin + .5f; y < roof.ymax; y += .65f) {
                auto q = u * x + v * y;
                if (length(q - target) >= best || !inside(p, q)) continue;
                bool fits = true;
                for (float i : {-.44f, .44f})
                    for (float j : {-.4f, .4f}) fits &= inside(p, q + u * i + v * j);
                if (fits) {
                    chimney_xy = q;
                    best = length(q - target);
                }
            }
        if (std::isfinite(best)) {
            Vec3 base = xyz(chimney_xy, roof.height(chimney_xy));
            auto a = xyz(u), b = xyz(v);
            box(mesh, base - a * .38f - b * .31f - up * .65f, a * .76f, b * .62f, up * 1.9f,
                mat_id(B::WeatheredRedBrick), 7);
            box(mesh, base - a * .44f - b * .37f + up * 1.25f, a * .88f, b * .74f, up * .10f,
                mat_id(B::CastConcrete), 7);
            box(mesh, base - a * .31f - b * .24f + up * 1.35f, a * .62f, b * .48f, up * .02f,
                mat_id(B::DarkInterior), 7);
        }
    }
    if (!solar) return;
    // Fit panels to a single roof plane. Choose the most sun-facing pitch
    // and tilt flat-roof racks south, leaving a perimeter service setback.
    auto sunny = *std::max_element(roof.planes.begin(), roof.planes.end(),
                                   [](Plane a, Plane b) { return a.gradient.y < b.gradient.y; });
    int count = 0;
    float tilt = roof.flat ? .22f * (v.y < 0 ? -1 : 1) : dot(sunny.gradient, v);
    float length_y = 1.68f / std::hypot(1.f, tilt);
    for (float y = roof.ymin + .36f; y + length_y < roof.ymax - .20f; y += length_y + (roof.flat ? .48f : .07f))
        for (float x = roof.xmin + .42f; x + 1 < roof.xmax - .22f; x += 1.08f) {
            Vec2 q = u * x + v * y;
            Vec2 center = q + u * .5f + v * (.5f * length_y);
            if (chimney && length(center - chimney_xy) < 1.55f) continue;
            auto plane = roof.planes[roof.face(center)];
            if (length(plane.gradient - sunny.gradient) > .001f ||
                !fits(p, center, u * .5f, v * (.5f * length_y))) continue;
            bool coplanar = true;
            for (float i : {0.f, 1.f})
                for (float j : {0.f, length_y}) {
                    auto corner = q + u * i + v * j;
                    coplanar &= std::abs(plane(corner) - roof.height(corner)) < .001f;
                }
            if (!coplanar) continue;
            auto origin = xyz(q, plane(q) + .09f - std::min(0.f, (tilt - dot(plane.gradient, v)) * length_y));
            auto a = xyz(u, dot(plane.gradient, u)), b = xyz(v, tilt) * length_y;
            for (float t : {.16f, .81f}) {
                Vec3 rail = origin + b * t;
                float gap = rail.z - plane({rail.x, rail.y});
                box(mesh, rail + a * .09f - up * (gap + .025f), a * .82f, b * .025f, up * (gap + .03f), metal, 9);
            }
            box(mesh, origin, a, b, up * .047f, frame, 9);
            // Keep the same 22 mm frame on both axes of the module.
            box(mesh, origin + a * .022f + b * .013f + up * .047f, a * .956f, b * .974f, up * .014f, silicon, 9);
            if (micro)
                for (int j = 1; j < 6; ++j) {
                    auto pos = origin + a * (float(j) / 6) + up * .062f + b * .013f;
                    quad(mesh, pos, pos + a * .003f, pos + a * .003f + b * .974f, pos + b * .974f, frame, 9);
                }
            if (++count == 20) return;
        }
}

} // namespace

void Builder::building(const Value& b, InstanceMeta& meta) {
    auto p = points(b, "footprint_xy");
    if (length(p.front() - p.back()) < 1e-4f) p.pop_back();
    Vec2 anchor = p.front(), center;
    float area = 0, low = INFINITY, longest = 0;
    for (auto& v : p) {
        center += v;
        v = v - anchor;
    }
    center *= 1.f / p.size();
    float ground = b.get("ground_z", tile.elevation(center));
    for (size_t i = 0; i < p.size(); ++i) area += cross2(p[i], p[(i + 1) % p.size()]) * .5f;
    if (std::abs(area) < 1e-5f) throw std::runtime_error("Degenerate building footprint");
    if (area < 0) std::reverse(p.begin(), p.end());
    size_t front = 0;
    for (size_t i = 0; i < p.size(); ++i) {
        Vec2 a = p[i], delta = p[(i + 1) % p.size()] - a;
        float span = length(delta);
        if (span > longest) {
            front = i;
            longest = span;
        }
        int n = int(std::ceil(span * 2));
        for (int j = 0; j < n; ++j) low = std::min(low, tile.elevation(anchor + a + delta * (float(j) / n)));
    }
    if (b.find("front_xy")) {
        const auto& xy = b.items("front_xy");
        if (xy.size() != 2) throw std::runtime_error("Expected frontage [x,y]");
        Vec2 target{xy[0].number<float>(), xy[1].number<float>()};
        float best = INFINITY;
        for (size_t i = 0; i < p.size(); ++i) {
            float score = length((p[i] + p[(i + 1) % p.size()]) * .5f + anchor - target);
            if (score < best) { front = i; best = score; }
        }
    }
    meta.group_id = b.get("group_id", 0);
    meta.area_m2 = std::abs(area);
    meta.roof_type = b.get("roof_type", "flat");
    bool flat = meta.roof_type == "flat";
    if (!flat && meta.roof_type != "gable" && meta.roof_type != "hip" && meta.roof_type != "shed")
        throw std::runtime_error("Unknown roof type " + meta.roof_type);
    float h = positive(b.get("eave_height_m", 3.4f), "eave_height_m");
    meta.height_m = flat ? h : std::max(h, b.get("ridge_height_m", h + 1.8f));
    Roof roof(p, meta.roof_type, deg_to_rad(b.get("roof_azimuth_deg", 0.f)), h, meta.height_m, meta.area_m2);
    auto& lib = tile.scene.materials;
    auto top =
        material(b.get("roof_material", flat ? "tpo_membrane" : "asphalt_shingle_charcoal"), B::AsphaltWeathered);
    auto wall = material(b.get("wall_material", "weathered_red_brick"), B::WeatheredRedBrick);
    auto trim = material(b.get("trim_material", "dark_painted_wood"), B::DarkPaintedWood);
    meta.roof_material = lib.get(top).name;
    meta.wall_material = lib.get(wall).name;
    meta.trim_material = lib.get(trim).name;
    if (tile.passes.materials) {
        top = tinted(top, b, "roof_tint", meta.instance_id, Vec3(1), b.get("roof_nir_scale", 1.f));
        wall = tinted(wall, b, "wall_tint", meta.instance_id);
    }
    auto& house = asset("building");
    auto& m = house.meshes.emplace_back();
    for (auto& ear : triangulate(p)) roof.surface(m, ear, top);
    int stories = std::clamp(b.get("stories", 1), 1, std::max(1, int(h / 1.5f)));
    bool detail = tile.passes.architectural_detail;
    bool micro = tile.passes.micro_detail;
    bool residential = b.get("building_use", meta.area_m2 <= 650 && stories <= 2 ? "house" : "commercial") == "house";
    if (micro && lib.get(wall).micro_detail == MicroDetailType::BrickMasonry) {
        auto brick = lib.get(wall);
        brick.name += "/bond";
        brick.micro_detail = MicroDetailType::RunningBondBrick;
        wall = lib.register_material(std::move(brick));
    }
    auto seed = Seed::from_u64(meta.instance_id);
    auto foundation = material(residential && seed.value % 3 ? "sandstone_veneer" : "weathered_concrete", B::CastConcrete);
    int garage = residential ? b.get("garage_side", b.find("front_xy") ? 0 : 1) : 0;
    Polygon eaves;
    if (detail && !roof.flat) {
        for (size_t i = 0; i < p.size(); ++i) {
            auto prev = p[(i + p.size() - 1) % p.size()], next = p[(i + 1) % p.size()];
            auto a = unit(p[i] - prev), c = unit(next - p[i]);
            float overhang = residential ? .46f : .39f;
            Vec2 miter = left(a + c) * (-overhang / std::max(.35f, 1 + dot(a, c)));
            // Bound the miter by the clearance across narrow courtyards
            // as well as by the two adjoining runs.
            float limit = .35f * std::min(length(p[i] - prev), length(next - p[i]));
            for (size_t j = 0; j < p.size(); ++j) {
                size_t k = (j + 1) % p.size();
                if (i == j || i == k) continue;
                Vec2 d = p[k] - p[j], r = p[i] - p[j];
                limit = std::min(limit, .35f * length(r - d * saturate(dot(r, d) / dot(d, d))));
            }
            eaves.push_back(p[i] + miter * std::min(1.f, limit / std::max(length(miter), 1e-6f)));
        }
        roof.seams(m, eaves, top, micro);
    }
    for (size_t i = 0; i < p.size(); ++i) {
        size_t j = (i + 1) % p.size();
        auto a = p[i], c = p[j], u = unit(c - a);
        float span = length(c - a);
        float pitch = span / std::max(1, int(span / 3.1f));
        Vec2 step = anchor + (garage < 0 ? c - u * (pitch * .5f) : a + u * (pitch * .5f)) - left(u) * 1.65f;
        Facade f{m, xyz(a), xyz(u), xyz(left(u)), wall, trim, foundation,
                 micro ? lib.get(wall).micro_detail : MicroDetailType::None, residential, seed.value % 4 == 1,
                 garage, seed.child("wall", i), tile.elevation(step) - ground};
        f.rect(0, span, std::min(0.f, low - ground) - .5f, 0, material("cast_concrete", B::CastConcrete));
        for (int k = 0; k < stories; ++k)
            f.story(span, h * k / stories, h / stories, b.get("window_ratio", .22f), i == front && k == 0, detail);
        if (!roof.flat) roof.edge(m, a, c, h, wall, false);
        if (!detail) continue;
        if (residential && span > .4f) {
            for (float end : {0.f, span - .119f})
                f.block(end - .021f, end + .14f, .24f, h, -.048f, .078f, trim);
            f.block(0, span, h - .139f, h, -.045f, .055f, trim);
            if (roof.flat) {
                f.block(-.08f, span + .08f, h - .076f, h + .049f, -.33f, .36f, trim);
                // The fascia is visible from the street. Flash the horizontal
                // lip in the same membrane as the main roof.
                f.block(-.08f, span + .08f, h + .049f, h + .078f, -.334f, .36f, top);
                for (float x = .28f; x < span; x += .68f)
                    f.block(x, x + .067f, h - .203f, h - .073f, -.29f, .31f, mat_id(B::WeatheredTimber));
            }
        }
        if (roof.flat) {
            f.parapet(span, h, micro, top);
        } else {
            auto d = eaves[i], e = eaves[j];
            roof.surface(m, {a, d, e, c}, top);
            roof.edge(m, d, e, 0, trim, true);
            roof.surface(m, {a, c, e, d}, trim, -.16f);
            if (micro && span > 1 && std::abs(roof.height((a + c) * .5f) - h) < .01f &&
                std::abs(roof.height(d) - roof.height(e)) < .01f && roof.height(d) <= h)
            {
                f.drain(d, e, roof.height(d), tile.elevation(anchor + a) - ground);
                if (residential)
                    for (float x = .24f; x < span - .1f; x += .61f)
                        f.block(x, x + .061f, roof.height(d) - .22f, roof.height(d) - .11f, -.35f, .39f, trim);
            }
        }
    }
    if (detail)
        equipment(m, roof, p, anchor, b, material("solar_panel", B::DarkInterior),
                  material("anodized_frame", B::GalvanizedSteel), material("epdm_membrane", B::AsphaltWeathered),
                  meta.area_m2, micro);
    tile.scene.assets.push_back(
        {&house, Mat4d::translation({anchor.x, anchor.y, ground}), {.instance_id = meta.instance_id}});
}
} // namespace sierra::tile
