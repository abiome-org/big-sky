#include "sierra/structure_gen.hpp"

#include "sierra/knowledge.hpp"

#include <algorithm>
#include <charconv>
#include <map>
#include <numeric>
#include <stdexcept>

namespace sierra::structgen {
namespace {
using B = BuiltinMaterial;
using D = MicroDetailType;
using M = MaterialId;
constexpr Vec3 X{1, 0, 0}, Y{0, 1, 0}, Z{0, 0, 1};

constexpr std::string_view kRoofNames[] = {"gable",   "hip",     "gambrel", "shed",    "flat",
                                           "parapet", "mansard", "arched",  "conical", "tent"};

float sq(float x) { return x * x; }
Mat4 at(Vec3 p) { return Mat4::translation(p); }
Vec3 radial(float a) { return {std::cos(a), std::sin(a), 0}; }
Vec3 lift(Vec2 p, float z = 0) { return {p.x, p.y, z}; }
Vec2 plan(Vec3 p) { return {p.x, p.y}; }
float cross2(Vec2 a, Vec2 b) { return a.x * b.y - a.y * b.x; }

// Drop repeated and collinear points so that a fan has no zero-area triangles.
Polygon2D simplified(const Polygon2D& p) {
    Polygon2D out;
    for (Vec2 v : p)
        if (out.empty() || length(v - out.back()) > 1e-4f) out.push_back(v);
    while (out.size() > 1 && length(out.front() - out.back()) <= 1e-4f) out.pop_back();
    for (size_t i = 0; out.size() > 2 && i < out.size();) {
        Vec2 a = out[(i + out.size() - 1) % out.size()], b = out[i], c = out[(i + 1) % out.size()];
        if (cross2(b - a, c - b) < 1e-6f * std::max(1e-3f, length(c - a))) {
            out.erase(out.begin() + i);
            i = i ? i - 1 : 0;
        } else
            ++i;
    }
    return out.size() > 2 && polygon_area(out) > 1e-6f ? out : Polygon2D{};
}

// Closed grids repeat their first column. Average its normals with the last so the joint does not show.
void weld_seam(Mesh& m, int nx) {
    for (size_t row = 0; row + nx < m.positions.size(); row += nx + 1) {
        Vec3 n = normalize(m.normals[row] + m.normals[row + nx]);
        m.normals[row] = m.normals[row + nx] = n;
    }
    geom_ops::compute_tangents(m);
}

void drop_degenerate(Mesh& m) {
    std::vector<uint32_t> kept;
    for (size_t i = 0; i + 2 < m.indices.size(); i += 3) {
        Vec3 a = m.positions[m.indices[i]], b = m.positions[m.indices[i + 1]], c = m.positions[m.indices[i + 2]];
        if (length_sq(cross(b - a, c - a)) > 1e-16f)
            kept.insert(kept.end(), m.indices.begin() + i, m.indices.begin() + i + 3);
    }
    m.indices = std::move(kept);
}
} // namespace

namespace detail {
void finish_grid(Mesh& m) {
    for (Vec3 p : m.positions)
        if (!std::isfinite(p.x + p.y + p.z)) throw std::domain_error("Non-finite grid position");
    geom_ops::compute_tangents(m);
}
} // namespace detail

// --- Parameters ---------------------------------------------------------------------------------------------

RoofType parse_roof_type(std::string_view name) {
    for (size_t i = 0; i < std::size(kRoofNames); ++i)
        if (name == kRoofNames[i]) return RoofType(i);
    throw std::invalid_argument("Unknown roof_type " + std::string(name));
}

std::string_view roof_type_name(RoofType type) { return kRoofNames[size_t(type)]; }

float StructureParams::roof_run() const {
    switch (roof_type) {
    case RoofType::Shed: return depth;
    case RoofType::Hip:
    case RoofType::Mansard:
    case RoofType::Conical: return .5f * std::min(width, depth);
    default: return .5f * depth;
    }
}

namespace {
std::vector<std::pair<std::string, float>> parse_panel_mix(std::string_view text) {
    std::vector<std::pair<std::string, float>> mix;
    while (true) {
        auto end = text.find(',');
        auto entry = text.substr(0, end);
        auto colon = entry.find(':');
        float weight = 0;
        if (colon != entry.npos) {
            auto number = entry.substr(colon + 1);
            auto [last, error] = std::from_chars(number.data(), number.data() + number.size(), weight);
            if (error != std::errc{} || last != number.data() + number.size()) weight = 0;
        }
        if (!colon || !(weight > 0 && std::isfinite(weight)))
            throw std::invalid_argument("panel_mix must list finishes with positive weights, such as zinc:3,rust:2");
        mix.emplace_back(entry.substr(0, colon), weight);
        if (end == text.npos) return mix;
        text.remove_prefix(end + 1);
    }
}
} // namespace

namespace {
bool mentions(std::string_view name, std::initializer_list<std::string_view> words) {
    return std::any_of(words.begin(), words.end(), [&](auto w) { return name.find(w) != name.npos; });
}

// One facade repaints what its owner could have repainted. Earth, stone, log and brick only vary in tone.
Vec3 facade_wall_tint(Rng& r, std::string_view material) {
    constexpr Vec3 paints[]{{1.04f, 1.03f, 1}, {.98f, .84f, .56f}, {.62f, .73f, .82f}, {.6f, .7f, .54f}, {.92f, .6f, .46f}, {.5f, .42f, .35f},
                            {.36f, .46f, .56f}, {.52f, .23f, .18f}, {.74f, .74f, .7f}, {.44f, .5f, .42f}, {.96f, .74f, .7f}, {.8f, .76f, .62f}};
    constexpr Vec3 plasters[]{{1, 1, 1}, {1.16f, 1.13f, 1.08f}, {1.06f, .82f, .62f}, {.86f, .9f, .93f}, {1.12f, .98f, .76f}, {1, .7f, .56f}, {.74f, .82f, .72f}};
    float tone = r.range(.9f, 1.1f), warm = r.range(-.05f, .05f);
    int pick = r.range_int(0, 1 << 20);
    Vec3 hue(1);
    if (mentions(material, {"stucco", "plaster"}) && !mentions(material, {"earth", "adobe"})) hue = plasters[pick % std::size(plasters)];
    else if (mentions(material, {"siding", "lap", "clapboard", "batten", "vinyl", "painted", "sage"})) hue = paints[pick % std::size(paints)];
    else tone = r.range(.78f, 1.2f);
    return hue * Vec3{tone * (1 + warm), tone, tone * (1 - warm)};
}

// Condition, wealth and the facade reach parameters that the caller left alone.
void settle_facade(StructureParams& p) {
    auto given = [&](std::string_view tint) {
        return p.has(std::string(tint) + "_r") || p.has(std::string(tint) + "_g") || p.has(std::string(tint) + "_b");
    };
    if (p.facade_seed) {
        Rng r(Seed::from_u64(*p.facade_seed).child("paint"));
        Vec3 wall = facade_wall_tint(r, p.wall_material);
        float roof = r.range(.72f, 1.32f), blush = r.range(-.09f, .09f), dark = r.range(.12f, .3f);
        bool contrast = r.chance(.28f);
        int pick = r.range_int(0, 3);
        constexpr Vec3 deep[]{{.5f, .9f, .65f}, {1, .62f, .42f}, {.55f, .75f, 1}, {.75f, .75f, .75f}};
        if (!given("wall") && !p.has("wall_material")) p.wall_tint = p.wall_tint * wall;
        if (!given("roof")) p.roof_tint = p.roof_tint * Vec3{roof * (1 + blush), roof, roof * (1 - blush)};
        if (!given("trim") && contrast) p.trim_tint = p.trim_tint * deep[pick] * (2.4f * dark);
    }
    auto raise = [&](const char* key, float& field, float level) {
        if (!p.has(key)) field = std::max(field, level);
    };
    if (p.condition) {
        raise("roof_tarp_patch", p.roof_tarp_patch, .8f * (1 - smoothstep(.08f, .42f, *p.condition)));
        raise("roof_debris", p.roof_debris, .4f * (1 - smoothstep(.05f, .4f, *p.condition)));
    }
    if (p.wealth) {
        raise("roof_antenna", p.roof_antenna, .15f + .55f * *p.wealth);
        raise("roof_solar", p.roof_solar, .45f * smoothstep(.6f, 1, *p.wealth));
    }
}
} // namespace

StructureParams StructureParams::from_asset_params(const AssetParams& in, const StructureParams& defaults,
                                                   const StructureLimits& limits) {
    StructureParams d = defaults;
    auto level = [](RoofType t) { return t == RoofType::Flat || t == RoofType::Parapet; };
    auto pitch_of = [](const StructureParams& s) {
        return rad_to_deg(std::atan2(s.ridge_height - s.eave_height, s.roof_run()));
    };
    if (d.ridge_height > 0 && !level(d.roof_type)) d.roof_pitch_deg = pitch_of(d);
    StructureParams p = d;
    p.overrides.clear();

    // The render CLI stores a numeric value under both maps, so only a lone entry of the wrong kind is an error.
    auto number = [&](const char* key, float& field, float lo, float hi) {
        auto it = in.scalars.find(key);
        if (it == in.scalars.end()) {
            if (in.strings.contains(key)) throw std::invalid_argument(std::string(key) + " must be a number");
            return;
        }
        if (!std::isfinite(it->second)) throw std::invalid_argument(std::string(key) + " must be finite");
        field = clampf(it->second, lo, hi);
        p.overrides.insert(key);
    };
    auto text = [&](const char* key, std::string& field) {
        auto it = in.strings.find(key);
        if (it == in.strings.end()) {
            if (in.scalars.contains(key)) throw std::invalid_argument(std::string(key) + " must be a string");
            return;
        }
        field = it->second;
        p.overrides.insert(key);
    };
    auto tint = [&](const std::string& key, Vec3& field) {
        number((key + "_r").c_str(), field.x, 0, 20);
        number((key + "_g").c_str(), field.y, 0, 20);
        number((key + "_b").c_str(), field.z, 0, 20);
    };
    number("width", p.width, limits.width.x, limits.width.y);
    number("depth", p.depth, limits.depth.x, limits.depth.y);
    number("stories", p.stories, limits.stories.x, limits.stories.y);
    number("foundation_height", p.foundation_height, 0, 20);
    number("eave_height", p.eave_height, limits.eave_height.x, limits.eave_height.y);
    number("ridge_height", p.ridge_height, 0, 1000);
    number("roof_pitch_deg", p.roof_pitch_deg, 0, 80);
    number("wing_ratio", p.wing_ratio, 0, 1);
    number("porch_depth", p.porch_depth, 0, 20);
    number("window_ratio", p.window_ratio, 0, .95f);
    number("site_context", p.site_context, 0, 1);
    for (auto [key, field] : {std::pair{"roof_debris", &p.roof_debris}, {"roof_weights", &p.roof_weights},
                              {"roof_tarp_patch", &p.roof_tarp_patch}, {"roof_solar", &p.roof_solar},
                              {"roof_hvac", &p.roof_hvac}, {"roof_chimney", &p.roof_chimney},
                              {"roof_antenna", &p.roof_antenna}, {"roof_water_tank", &p.roof_water_tank}})
        number(key, *field, 0, 1);
    tint("wall", p.wall_tint);
    tint("roof", p.roof_tint);
    tint("trim", p.trim_tint);
    text("wall_material", p.wall_material);
    text("roof_material", p.roof_material);
    text("trim_material", p.trim_material);
    text("style", p.style);
    auto flag = [&](const char* key, bool& field) {
        float x = field;
        number(key, x, 0, 1);
        field = x >= .5f;
    };
    auto unset = [&](const char* key, std::optional<float>& field, float lo, float hi) {
        float x = field.value_or(lo);
        number(key, x, lo, hi);
        if (p.has(key)) field = x;
    };
    auto whole = [&]<class T>(const char* key, std::optional<T>& field, float hi) {
        std::optional<float> x;
        unset(key, x, 0, hi);
        if (x && *x != std::floor(*x)) throw std::invalid_argument(std::string(key) + " must be a whole number");
        if (x) field = T(*x);
    };
    auto choice = [&]<class E>(const char* key, std::optional<E>& field, std::initializer_list<std::string_view> names) {
        std::string name;
        text(key, name);
        if (!p.has(key)) return;
        auto it = std::find(names.begin(), names.end(), name);
        if (it == names.end()) throw std::invalid_argument("Unknown " + std::string(key) + " " + name);
        field = E(it - names.begin());
    };
    whole("facade_seed", p.facade_seed, 0xffffff);
    unset("door_position", p.door_position, 0, 1);
    tint("door", p.door_tint);
    choice("door_kind", p.door_kind, {"plank", "sheet", "steel", "curtain", "roller", "none"});
    choice("shutter_kind", p.shutter_kind, {"none", "propped", "side_hung", "grille", "louvre"});
    whole("window_count", p.window_count, 4);
    std::string mix;
    text("panel_mix", mix);
    if (p.has("panel_mix")) SheetMix(p.panel_mix = parse_panel_mix(mix)); // rejects unknown finishes
    flag("party_left", p.party_left);
    flag("party_right", p.party_right);
    choice("stair_kind", p.stair_kind, {"none", "exterior_wood", "exterior_concrete", "ladder"});
    flag("roof_access", p.roof_access);
    choice("lean_to", p.lean_to, {"none", "left", "right", "rear", "front"});
    number("lean_to_depth", p.lean_to_depth, 0, 20);
    flag("shopfront", p.shopfront);
    text("sign_text", p.sign_text);
    choice("awning_kind", p.awning_kind, {"none", "corrugated_veranda", "tarp_poles", "striped_canvas", "concrete_canopy"});
    unset("condition", p.condition, 0, 1);
    unset("wealth", p.wealth, 0, 1);
    unset("yard_goods", p.yard_goods, 0, 1);
    std::string type(roof_type_name(p.roof_type));
    text("roof_type", type);
    p.roof_type = parse_roof_type(type);

    if (!p.has("eave_height") && (p.stories != d.stories || p.foundation_height != d.foundation_height))
        p.eave_height = clampf(p.foundation_height + p.stories * (d.eave_height - d.foundation_height) / d.stories,
                               limits.eave_height.x, limits.eave_height.y);
    if (p.roof_type == RoofType::Flat) {
        p.ridge_height = p.eave_height;
        p.roof_pitch_deg = 0;
    } else if (p.roof_type == RoofType::Parapet) {
        if (!p.has("ridge_height"))
            p.ridge_height = p.eave_height + (d.roof_type == p.roof_type && d.ridge_height > d.eave_height
                                                  ? d.ridge_height - d.eave_height : .6f);
        p.ridge_height = std::max(p.ridge_height, p.eave_height + .1f);
        p.roof_pitch_deg = 0;
    } else if (p.has("ridge_height")) {
        p.ridge_height = std::max(p.ridge_height, p.eave_height);
        p.roof_pitch_deg = pitch_of(p);
    } else if (d.ridge_height <= 0 || p.has("roof_pitch_deg") || p.width != d.width || p.depth != d.depth ||
               p.eave_height != d.eave_height || p.roof_type != d.roof_type)
        p.ridge_height = p.eave_height + p.roof_run() * std::tan(deg_to_rad(p.roof_pitch_deg));
    settle_facade(p);
    return p;
}

Vec3 apply_tint(Vec3 rgb, Vec3 tint) { return clamp(rgb * tint, 0, 1); }

Spectrum12 tint_spectrum(const Spectrum12& source, Vec3 tint) {
    // Offsetting by the change of two smooth fits preserves detail an RGB round trip would lose.
    Spectrum12 out = source;
    Vec3 rgb = source.to_linear_srgb();
    auto base = Spectrum12::from_rgb_and_nir(rgb, 0), target = Spectrum12::from_rgb_and_nir(rgb * tint, 0);
    for (int i = 0; i < Spectrum12::kBands && Spectrum12::kWavelengthsNm[i] <= 720; ++i)
        out.v[i] = saturate(out.v[i] + target.v[i] - base.v[i]);
    return out;
}

// --- Polygons -----------------------------------------------------------------------------------------------

Polygon2D rect_polygon(const Rect2D& r) { return {r.lo, {r.hi.x, r.lo.y}, r.hi, {r.lo.x, r.hi.y}}; }

Polygon2D clip_polygon(const Polygon2D& p, Vec2 n, float offset) {
    Polygon2D out;
    for (size_t i = 0; i < p.size(); ++i) {
        Vec2 a = p[i], b = p[(i + 1) % p.size()];
        float da = dot(n, a) - offset, db = dot(n, b) - offset;
        if (da <= 0) out.push_back(a);
        if ((da < 0 && db > 0) || (da > 0 && db < 0)) out.push_back(a + (b - a) * (da / (da - db)));
    }
    return out;
}

float polygon_area(std::span<const Vec2> p) {
    float twice = 0;
    for (size_t i = 2; i < p.size(); ++i) twice += cross2(p[i - 1] - p[0], p[i] - p[0]);
    return .5f * twice;
}

void sort_polygon_ccw(std::vector<Vec2>& points) {
    if (points.empty()) return;
    Vec2 center = std::accumulate(points.begin(), points.end(), Vec2{}) / float(points.size());
    std::vector<std::pair<float, Vec2>> keyed;
    for (Vec2 p : points) keyed.push_back({std::atan2(p.y - center.y, p.x - center.x), p});
    std::stable_sort(keyed.begin(), keyed.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
    for (size_t i = 0; i < points.size(); ++i) points[i] = keyed[i].second;
}

Rect2D WallArea::bounds() const {
    if (pieces.empty()) return {};
    Rect2D r{Vec2(INFINITY), Vec2(-INFINITY)};
    for (auto& p : pieces)
        for (Vec2 v : p) {
            r.lo = {std::min(r.lo.x, v.x), std::min(r.lo.y, v.y)};
            r.hi = {std::max(r.hi.x, v.x), std::max(r.hi.y, v.y)};
        }
    return r;
}

float WallArea::area() const {
    float sum = 0;
    for (auto& p : cut(rect_polygon(bounds()))) sum += polygon_area(p);
    return sum;
}

std::vector<Polygon2D> WallArea::cut(std::span<const Vec2> shape) const {
    std::vector<Polygon2D> parts;
    for (auto& piece : pieces) {
        Polygon2D q(shape.begin(), shape.end());
        for (size_t i = 0; i < piece.size() && q.size() > 2; ++i) {
            Vec2 e = piece[(i + 1) % piece.size()] - piece[i], n{e.y, -e.x};
            q = clip_polygon(q, n, dot(n, piece[i]));
        }
        if (q.size() > 2) parts.push_back(std::move(q));
    }
    for (auto& h : holes) {
        std::vector<Polygon2D> rest;
        for (auto& q : parts) {
            Rect2D r = WallArea{{q}, {}}.bounds();
            if (r.hi.x <= h.lo.x || r.lo.x >= h.hi.x || r.hi.y <= h.lo.y || r.lo.y >= h.hi.y) {
                rest.push_back(std::move(q));
                continue;
            }
            auto middle = clip_polygon(clip_polygon(q, {-1, 0}, -h.lo.x), {1, 0}, h.hi.x);
            for (auto& part : {clip_polygon(q, {1, 0}, h.lo.x), clip_polygon(q, {-1, 0}, -h.hi.x),
                               clip_polygon(middle, {0, 1}, h.lo.y), clip_polygon(middle, {0, -1}, -h.hi.y)})
                if (part.size() > 2) rest.push_back(part);
        }
        parts = std::move(rest);
    }
    for (auto& q : parts) q = simplified(q);
    std::erase_if(parts, [](const Polygon2D& q) { return q.empty(); });
    return parts;
}

// --- Frame --------------------------------------------------------------------------------------------------

Frame Frame::facing(Vec3 origin, Vec3 outward) const {
    return local(Mat4::from_basis(cross(Z, outward), Z, outward, origin));
}

Frame Frame::slope(Vec3 eave, Vec3 outward, float rise) const {
    Vec3 along = cross(Z, outward), up = normalize(Z * rise - outward);
    return local(Mat4::from_basis(along, up, cross(along, up), eave));
}

void Frame::add(const Mesh& source, float tint) const {
    size_t first = mesh.positions.size();
    geom_ops::append_mesh(mesh, source, xf, tint);
    for (size_t i = first; i < mesh.positions.size(); ++i) {
        mesh.attrs[i].sky_exposure *= sky_exposure;
        mesh.attrs[i].height_above_ground = std::max(0.f, mesh.positions[i].z) + height_lift;
    }
}

void Frame::box(Vec3 center, Vec3 size, M mat, float bevel, float tint) const {
    local(at(center)).add(geom_ops::make_beveled_box(size * .5f, bevel, mat, part), tint);
}

void Frame::rod(Vec3 a, Vec3 b, float radius, M mat, int sides, float tint, float taper) const {
    if (length_sq(b - a) < 1e-10f) return;
    Basis f = Basis::from_normal(b - a);
    local(Mat4::from_basis(f.tangent, f.bitangent, f.normal, a))
        .add(geom_ops::make_cylinder(radius, radius * taper, length(b - a), sides, 1, mat, part), tint);
}

void Frame::beam(Vec3 a, Vec3 b, float width, float height, M mat, Vec3 up, float bevel, float tint) const {
    if (length_sq(b - a) < 1e-10f) return;
    Vec3 u = normalize(b - a), side = cross(up, u);
    if (length_sq(side) < 1e-6f) side = cross(std::abs(u.x) < .9f ? X : Y, u);
    side = normalize(side);
    local(Mat4::from_basis(u, side, cross(u, side), (a + b) * .5f)).box({}, {length(b - a), width, height}, mat, bevel, tint);
}

void Frame::poly(std::span<const Vec3> points, M mat, float tint) const {
    if (points.size() < 3) return;
    Mesh m;
    m.default_material = mat;
    m.default_part = part;
    m.positions.assign(points.begin(), points.end());
    Vec3 n;
    for (uint32_t i = 2; i < points.size(); ++i) {
        Vec3 c = cross(points[i - 1] - points[0], points[i] - points[0]);
        n += c;
        if (length_sq(c) > 1e-14f) m.indices.insert(m.indices.end(), {0, i - 1, i});
    }
    if (m.indices.empty()) return;
    n = normalize(n);
    Vec3 u = normalize(points[1] - points[0]), v = cross(n, u);
    m.normals.assign(points.size(), n);
    m.tangents.assign(points.size(), u);
    for (Vec3 p : points) m.uvs.push_back({dot(u, p - points[0]), dot(v, p - points[0])});
    add(m, tint);
}

void Frame::pane(float width, float height, M glass) const {
    float x = width / 2, y = height / 2;
    poly({{-x, -y, 0}, {x, -y, 0}, {x, y, 0}, {-x, y, 0}}, glass);
}

void Frame::lathe(std::span<const Vec2> profile, M mat, int sides, float tint) const {
    // Each segment has its own normals, which keeps lids, rims and ribs crisp.
    for (size_t k = 1; k < profile.size(); ++k) {
        Vec2 a = profile[k - 1], b = profile[k];
        if (length(b - a) < 1e-5f || std::max(a.x, b.x) <= 0) continue;
        auto ring = make_grid(sides, 1, mat, part, [&](float u, float v) {
            return radial(kTwoPi * u) * lerpf(a.x, b.x, v) + Z * lerpf(a.y, b.y, v);
        });
        weld_seam(ring, sides);
        drop_degenerate(ring);
        add(ring, tint);
    }
}

void Frame::pipe(std::span<const Vec3> path, float radius, M mat, int sides, float tint) const {
    std::vector<Vec2> section;
    for (int i = 0; i < sides; ++i) section.push_back(plan(radial(kTwoPi * i / sides)) * radius);
    std::vector<SweepKnot> knots;
    for (Vec3 p : path) knots.push_back({p});
    add(geom_ops::sweep_profile(section, knots, {.steps_per_span = 4, .cap_ends = true, .material = mat, .part = part}),
        tint);
}

void Frame::corrugated_sheet(Seed key, float width, float length, M metal, M scale, const SheetSpec& s,
                             float tint) const {
    Rng r(key);
    Vec3 n = r.unit_sphere() * 41;
    float curl0 = r.range(-.3f, 1) * s.curl, curl1 = r.range(-.3f, 1) * s.curl;
    int nx = std::clamp(int(width / s.pitch * s.samples_per_wave), 4, 1200);
    int ny = std::clamp(int(length / .12f), 4, 400);
    std::vector<float> rust;
    auto g = make_grid(nx, ny, metal, part, [&](float u, float v, SurfaceAttrs& a) {
        Vec3 p{(u - .5f) * width, (v - .5f) * length, 0}, q = n + p;
        float wave = std::cos(kTwoPi * p.x / s.pitch), near = v * length, far = (1 - v) * length;
        p.z = s.amplitude * (1 + wave) + .35f * s.curl * fbm(q * 1.5f, 3) + .1f * s.curl * gradient_noise(q * 9) +
              curl0 * std::exp(-near / .16f) * (.5f + gradient_noise(q * 2.7f)) +
              curl1 * std::exp(-far / .16f) * (.5f - gradient_noise(q * 3.1f));
        // Oxide starts at cut ends and in the valleys, then runs down the sheet.
        float run = fbm(q * Vec3{15, 1.1f, 1}, 3), cloud = fbm(q * Vec3{2.6f, .9f, 1}, 4);
        float level = 1.6f * s.rust - .9f + .9f * cloud + .55f * run - .1f * wave +
                      .45f * std::exp(-std::min(near, far) / .11f);
        rust.push_back(s.rust > 0 ? smoothstep(.05f, .6f, level) : 0);
        a.color_jitter = clampf(.3f * gradient_noise(q * 5) + .3f * run, -1, 1);
        a.wear = .5f * rust.back();
        return p;
    });
    for (size_t i = 0; i < g.indices.size(); i += 3)
        g.face_materials.push_back(rust[g.indices[i]] + rust[g.indices[i + 1]] + rust[g.indices[i + 2]] > 1.4f ? scale
                                                                                                              : metal);
    add(g, tint);
}

void Frame::weathered_timber(Seed key, Vec3 a, Vec3 b, Vec2 half, M mat, bool round, float bow) const {
    float len = length(b - a);
    if (len < 1e-4f) return;
    Rng r(key);
    float tint = r.range(-.5f, .5f), twist = r.range(-.5f, .5f);
    Vec2 sag = r.disk() * bow;
    Vec3 n = r.unit_sphere() * 19;
    Basis e = Basis::from_normal(b - a);
    int sides = round ? 14 : 16;
    auto axis = [&](float v) { return sag * (std::sin(kPi * v) + .4f * std::sin(5 * v + twist)); };
    auto side = make_grid(sides, std::clamp(int(len * 9), 4, 90), mat, part, [&](float u, float v, SurfaceAttrs& t) {
        float th = u * kTwoPi + (round ? 0 : kPi / 4), c = std::cos(th), s = std::sin(th);
        float k = round ? 1 + .13f * gradient_noise(n + Vec3{c, s, v * len * 2})
                        : safe_pow(safe_pow(std::abs(c), 9) + safe_pow(std::abs(s), 9), -1.f / 9);
        Vec2 p = Vec2{c * k * half.x, s * k * half.y} + axis(v);
        t.color_jitter = .4f * gradient_noise(n + Vec3{c * 3, s * 3, v * len});
        return a + e.tangent * p.x + e.bitangent * p.y + e.normal * (v * len);
    });
    weld_seam(side, sides);
    add(side, tint);
    for (float end : {0.f, 1.f}) {
        Vec2 c = axis(end);
        float way = 2 * end - 1;
        std::vector<Vec3> cap;
        for (int i = 0; i < sides; ++i) {
            float th = way * kTwoPi * i / sides + (round ? 0 : kPi / 4), u = std::cos(th), v = std::sin(th);
            float k = round ? 1 : safe_pow(safe_pow(std::abs(u), 9) + safe_pow(std::abs(v), 9), -1.f / 9);
            cap.push_back(a + e.tangent * (u * k * half.x + c.x) + e.bitangent * (v * k * half.y + c.y) +
                          e.normal * (end * len));
        }
        poly(cap, mat, tint - .15f);
    }
}

void Frame::panel(const WallArea& area, std::span<const Vec2> shape, const std::function<float(Vec2)>& height, M mat,
                  float tint, int edges, float base, const std::function<Vec3(Vec2)>& normal) const {
    std::vector<Vec3> v;
    for (auto& q : area.cut(shape)) {
        v.clear();
        for (Vec2 p : q) v.push_back(lift(p, height(p)));
        size_t first = mesh.positions.size();
        poly(v, mat, tint);
        if (normal && mesh.positions.size() == first + v.size())
            for (size_t i = 0; i < v.size(); ++i) mesh.normals[first + i] = normalize(xf.transform_vector(normal(q[i])));
        for (size_t i = 0; edges && i < v.size(); ++i) {
            Vec3 a = v[i], b = v[(i + 1) % v.size()];
            float dx = b.x - a.x, dy = std::abs(b.y - a.y);
            int kind = dx > .25f * dy ? kButtEdge : dx < -.25f * dy ? kTopEdge : kSideEdges;
            if ((edges & kind) && std::max(a.z, b.z) > base + 1e-4f)
                poly({{a.x, a.y, base}, {b.x, b.y, base}, b, a}, mat, tint - .2f);
        }
    }
}

// --- Materials ----------------------------------------------------------------------------------------------

namespace {
using C = Covering;
constexpr MaterialPreset kPresets[] = {
    // Walls
    {"lap_siding", B::DarkPaintedWood, {.5f, .49f, .45f}, .56f, .6f, D::StuccoTrowel, .03f, 300, C::Lap},
    {"board_batten", B::DarkPaintedWood, {.42f, .4f, .36f}, .54f, .62f, D::StuccoTrowel, .04f, 240, C::BoardBatten},
    {"cedar_lap", B::WeatheredTimber, {.215f, .118f, .058f}, .39f, .74f, D::WoodGrain, .16f, 41, C::Lap},
    {"timber", B::WeatheredTimber, {.19f, .135f, .085f}, .31f, .8f, D::WoodGrain, .21f, 41, C::BoardBatten},
    {"stucco", B::LimeMortar, {.45f, .41f, .34f}, .54f, .9f, D::StuccoTrowel, .16f, 38, C::Smooth},
    {"adobe", B::LimeMortar, {.27f, .175f, .105f}, .36f, .94f, D::StuccoTrowel, .24f, 24, C::Smooth},
    {"plaster", B::LimeMortar, {.52f, .5f, .45f}, .6f, .88f, D::StuccoTrowel, .08f, 45, C::Smooth},
    {"brick", B::WeatheredRedBrick, {.19f, .068f, .044f}, .25f, .84f, D::LimeMortar, .18f, 90, C::Brick},
    {"concrete_block", B::WeatheredConcrete, {.2f, .19f, .165f}, .235f, .93f, D::LimeMortar, .24f, 90, C::Block},
    {"concrete", B::WeatheredConcrete, {.24f, .228f, .2f}, .265f, .86f, D::LimeMortar, .12f, 60, C::Smooth},
    {"vinyl_panel", B::DarkPaintedWood, {.52f, .515f, .49f}, .58f, .46f, D::None, 0, 1, C::Lap},
    // Metal, for walls or roofs
    {"corrugated_metal", B::GalvanizedSteel, {.25f, .255f, .248f}, .225f, .5f, D::CorrugatedMetal, .05f, 54, C::Corrugated},
    {"rusted_metal", B::RustedSteel, {.15f, .062f, .028f}, .18f, .86f, D::RustedMetal, .21f, 54, C::Corrugated},
    {"painted_metal", B::StandingSeamSteel, {.3f, .3f, .28f}, .36f, .46f, D::CorrugatedMetal, .04f, 54, C::Corrugated},
    {"standing_seam", B::StandingSeamSteel, {.081f, .094f, .1f}, .118f, .42f, D::CorrugatedMetal, .05f, 54, C::StandingSeam},
    // Roofs
    {"shingle", B::DarkInterior, {.071f, .065f, .061f}, .085f, .88f, D::ShingleRoof, .22f, 68, C::Shingle},
    {"shake", B::WeatheredTimber, {.165f, .125f, .086f}, .29f, .86f, D::CedarShake, .24f, 30, C::Shake},
    {"slate", B::DarkInterior, {.075f, .08f, .088f}, .1f, .62f, D::LimeMortar, .14f, 40, C::Slate},
    {"clay_tile", B::WeatheredRedBrick, {.3f, .115f, .056f}, .38f, .8f, D::LimeMortar, .14f, 70, C::BarrelTile},
    {"membrane", B::DarkInterior, {.42f, .41f, .385f}, .5f, .72f, D::MembraneRoof, .05f, 12, C::Membrane},
    {"tar_felt", B::DarkInterior, {.045f, .043f, .04f}, .058f, .93f, D::MembraneRoof, .16f, 12, C::Membrane},
    {"thatch", B::DryGrass, {.23f, .165f, .085f}, .36f, .95f, D::ForestDuff, .4f, 60, C::Shake},
    // Fabric
    {"canvas", B::DarkInterior, {.5f, .465f, .375f}, .59f, .88f, D::MembraneRoof, .045f, 85, C::Cloth},
    {"white_tarpaulin", B::DarkInterior, {.56f, .565f, .55f}, .6f, .7f, D::MembraneRoof, .045f, 85, C::Cloth},
    {"blue_tarpaulin", B::DarkInterior, {.018f, .082f, .27f}, .36f, .66f, D::MembraneRoof, .045f, 85, C::Cloth},
    {"olive_canvas", B::DarkInterior, {.088f, .092f, .052f}, .33f, .9f, D::MembraneRoof, .045f, 85, C::Cloth},
    // Trim
    {"painted_trim", B::DarkPaintedWood, {.61f, .6f, .565f}, .62f, .5f, D::StuccoTrowel, .03f, 300, C::Smooth},
    {"dark_trim", B::DarkPaintedWood, {.045f, .042f, .038f}, .075f, .5f, D::StuccoTrowel, .03f, 300, C::Smooth},
    {"raw_timber", B::WeatheredTimber, {.165f, .126f, .088f}, .3f, .86f, D::WoodGrain, .21f, 41, C::Smooth},
    {"aluminum", B::GalvanizedSteel, {.44f, .45f, .45f}, .4f, .42f, D::None, 0, 1, C::Smooth},
};

const MaterialPreset* find_preset(std::string_view name) {
    auto it = std::find_if(std::begin(kPresets), std::end(kPresets), [&](auto& p) { return p.name == name; });
    return it == std::end(kPresets) ? nullptr : it;
}

const PhysicalMaterial* find_catalog(std::string_view name) {
    static const KnowledgeLibrary catalog;
    for (auto& profile : catalog.materials())
        if (profile.material.name == name) return &profile.material;
    return nullptr;
}

const PhysicalMaterial* find_builtin(std::string_view name) {
    auto& lib = MaterialLibrary::default_library();
    for (M id = 0; id < lib.size(); ++id)
        if (lib.get(id).name == name) return &lib.get(id);
    return nullptr;
}
} // namespace

std::span<const MaterialPreset> material_presets() { return kPresets; }

Covering covering_of(std::string_view name) {
    if (auto p = find_preset(name)) return p->covering;
    auto m = find_catalog(name);
    if (!m) m = find_builtin(name);
    if (!m) return Covering::Smooth;
    if (name.starts_with("standing_seam")) return Covering::StandingSeam;
    if (name.starts_with("terracotta")) return Covering::BarrelTile;
    switch (m->micro_detail) {
    case D::ShingleRoof: return Covering::Shingle;
    case D::CedarShake: return Covering::Shake;
    case D::ClapboardSiding: return Covering::Lap;
    case D::BoardAndBatten: return Covering::BoardBatten;
    case D::BrickMasonry:
    case D::RunningBondBrick: return Covering::Brick;
    case D::CorrugatedMetal:
    case D::RustedMetal: return Covering::Corrugated;
    case D::MembraneRoof: return Covering::Membrane;
    default: return Covering::Smooth;
    }
}

M MaterialKit::add(PhysicalMaterial m) {
    if (m.mat_class != MaterialClass::ThinGlass && m.mat_class != MaterialClass::Water)
        m.coat_roughness = std::max(m.coat_roughness, .75f);
    if (m.micro_detail == D::ConcreteCast || m.micro_detail == D::GraniteMineral) m.micro_detail = D::LimeMortar;
    return library_.register_material(std::move(m));
}

M MaterialKit::finish(B base, std::string name, Vec3 rgb, float nir, float roughness, Vec3 tint) {
    auto m = library_.get(mat_id(base));
    m.name = std::move(name);
    rgb = apply_tint(rgb, tint);
    m.reflectance = Spectrum12::from_rgb_and_nir(rgb, nir);
    m.roughness = roughness;
    if (m.mat_class != MaterialClass::Conductor) m.weathering_tint = rgb * .4f + Vec3{.045f, .038f, .026f};
    return add(std::move(m));
}

M MaterialKit::tinted(M base, std::string name, Vec3 tint) {
    auto m = library_.get(base);
    m.name = std::move(name);
    m.reflectance = tint_spectrum(m.reflectance, tint);
    return add(std::move(m));
}

M MaterialKit::cloth(std::string name, Vec3 rgb, float nir, Vec3 through, float nir_through, Vec3 tint) {
    auto m = library_.get(mat_id(B::DarkInterior));
    m.name = std::move(name);
    m.mat_class = MaterialClass::ThinFoliage;
    m.micro_detail = D::MembraneRoof;
    m.reflectance = Spectrum12::from_rgb_and_nir(apply_tint(rgb, tint), nir);
    m.transmittance = Spectrum12::from_rgb_and_nir(apply_tint(through, tint), nir_through);
    m.roughness = .88f;
    m.coat_roughness = .8f;
    m.bump_strength = .045f;
    m.bump_scale = 85;
    m.weathering_tint = {.17f, .125f, .078f};
    m.density_kg_m3 = 620;
    m.combustibility = .5f;
    m.thermal_emissivity = .9f;
    return add(std::move(m));
}

M MaterialKit::paint(const std::string& name, Vec3 rgb, float nir, float roughness) {
    if (auto id = library_.find_by_name(name)) return id;
    auto id = finish(B::DarkInterior, name, rgb, nir, roughness);
    tune(id, [](PhysicalMaterial& m) { m.micro_detail = D::None; });
    return id;
}

M MaterialKit::sheet(const SheetFinish& s) {
    std::string label = "structure/sheet_" + std::string(s.name);
    if (auto id = library_.find_by_name(label)) return id;
    switch (s.stock) {
    case SheetFinish::Tarpaulin: return cloth(label, s.rgb, s.nir, s.rgb * .2f, s.nir * .22f);
    case SheetFinish::Plywood:
    case SheetFinish::Boards: return finish(B::WeatheredTimber, label, s.rgb, s.nir, .86f);
    case SheetFinish::Corrugated: break;
    }
    auto id = finish(B::GalvanizedSteel, label, s.rgb, s.nir, .55f);
    tune(id, [](PhysicalMaterial& m) {
        m.metallic = std::min(m.metallic, .42f);
        m.weathering_tint = {.115f, .06f, .034f};
    });
    return id;
}

std::span<const SheetFinish> sheet_finishes() {
    static constexpr SheetFinish finishes[]{
        {"zinc", {.27f, .275f, .268f}, .24f, .06f},     {"rust", {.21f, .165f, .125f}, .22f, .42f},
        {"oxide", {.16f, .05f, .032f}, .2f, .1f},       {"blue", {.055f, .125f, .19f}, .19f, .08f},
        {"green", {.07f, .135f, .095f}, .2f, .06f},     {"cream", {.36f, .32f, .235f}, .4f, .06f},
        {"teal", {.045f, .155f, .16f}, .2f, .08f},      {"white", {.43f, .435f, .42f}, .46f, .05f},
        {"yellow", {.4f, .26f, .045f}, .45f, .08f},     {"pink", {.4f, .19f, .165f}, .44f, .06f},
        {"plywood", {.25f, .175f, .1f}, .4f, 0, SheetFinish::Plywood},
        {"boards", {.19f, .135f, .086f}, .33f, 0, SheetFinish::Boards},
        {"tarp", {.03f, .1f, .27f}, .36f, 0, SheetFinish::Tarpaulin},
        {"tarp_white", {.5f, .5f, .47f}, .56f, 0, SheetFinish::Tarpaulin}};
    return finishes;
}

SheetMix::SheetMix(std::span<const std::pair<std::string, float>> mix) {
    auto known = sheet_finishes();
    for (auto& [name, weight] : mix) {
        auto it = std::find_if(known.begin(), known.end(), [&](auto& f) { return f.name == name; });
        if (it == known.end()) throw std::invalid_argument("Unknown finish " + name + " in panel_mix");
        entries_.push_back({&*it, weight});
        total_ += weight;
    }
    if (entries_.empty()) throw std::invalid_argument("panel_mix names no finish");
}

const SheetFinish& SheetMix::pick(Rng& r) const {
    float at = r.uniform() * total_;
    for (auto& [finish, weight] : entries_)
        if ((at -= weight) < 0) return *finish;
    return *entries_.back().first;
}

M MaterialKit::named(std::string_view name, Vec3 tint) {
    std::string label = "structure/" + std::string(name);
    if (auto p = find_preset(name)) {
        if (p->covering == Covering::Cloth) return cloth(label, p->rgb, p->nir, p->rgb * .17f, p->nir * .22f, tint);
        auto id = finish(p->base, label, p->rgb, p->nir, p->roughness, tint);
        tune(id, [&](PhysicalMaterial& m) {
            m.mat_class = m.mat_class == MaterialClass::Conductor ? m.mat_class : MaterialClass::OpaqueDielectric;
            m.transmittance = Spectrum12(0.f);
            m.micro_detail = p->detail;
            m.bump_strength = p->bump_strength;
            m.bump_scale = p->bump_scale;
        });
        return id;
    }
    const PhysicalMaterial* source = nullptr;
    if (auto id = library_.find_by_name(std::string(name))) source = &library_.get(id);
    if (!source) source = find_catalog(name);
    if (!source) throw std::invalid_argument("Unknown material " + std::string(name));
    auto m = *source;
    m.name = label;
    m.reflectance = tint_spectrum(m.reflectance, tint);
    // Modeled courses replace the joints these details paint on.
    if (m.micro_detail == D::BrickMasonry || m.micro_detail == D::RunningBondBrick) m.micro_detail = D::LimeMortar;
    if (m.micro_detail == D::ClapboardSiding || m.micro_detail == D::BoardAndBatten) m.micro_detail = D::StuccoTrowel;
    return add(std::move(m));
}

StructureMaterials::StructureMaterials(MaterialKit& kit, const StructureParams& p)
    : wall(kit.named(p.wall_material, p.wall_tint)), roof(kit.named(p.roof_material, p.roof_tint)),
      trim(kit.named(p.trim_material, p.trim_tint)), glass(mat_id(B::ArchitecturalGlass)),
      dark(mat_id(B::DarkInterior)) {
    auto make = [&](B base, const char* name, Vec3 rgb, float nir, float rough) {
        return kit.finish(base, std::string("structure/") + name, rgb, nir, rough);
    };
    plaster = make(B::LimeMortar, "inner_plaster", {.36f, .34f, .3f}, .5f, .9f);
    curtain = make(B::DarkInterior, "curtain", {.44f, .37f, .27f}, .58f, .95f);
    door = make(B::DarkPaintedWood, "door_paint", {.075f, .034f, .021f}, .17f, .5f);
    metal = make(B::GalvanizedSteel, "hardware", {.24f, .24f, .23f}, .23f, .5f);
    flashing = make(B::GalvanizedSteel, "flashing", {.15f, .155f, .16f}, .17f, .55f);
    rust = make(B::RustedSteel, "rust_scale", {.13f, .056f, .027f}, .175f, .87f);
    brick = make(B::WeatheredRedBrick, "attachment_brick", {.18f, .066f, .043f}, .245f, .85f);
    concrete = make(B::WeatheredConcrete, "poured_concrete", {.215f, .202f, .175f}, .245f, .9f);
    mortar = make(B::LimeMortar, "joint_mortar", {.29f, .265f, .22f}, .33f, .92f);
    timber = make(B::WeatheredTimber, "rough_timber", {.165f, .126f, .088f}, .3f, .86f);
    board = make(B::WeatheredTimber, "sawn_board", {.21f, .147f, .09f}, .35f, .84f);
    rubber = make(B::DarkInterior, "perished_rubber", {.024f, .0235f, .023f}, .034f, .94f);
    tarp_blue = kit.cloth("structure/tarp_blue", {.018f, .082f, .27f}, .36f, {.004f, .02f, .07f}, .08f);
    tarp_orange = kit.cloth("structure/tarp_orange", {.42f, .125f, .02f}, .55f, {.09f, .025f, .004f}, .12f);
    cord = make(B::DarkInterior, "bungee_cord", {.035f, .034f, .032f}, .06f, .8f);
    plastic = make(B::DarkInterior, "tank_polyethylene", {.03f, .032f, .035f}, .045f, .52f);
    // The shader recognizes this name and applies the textured anti-reflection layer.
    solar_cell = kit.finish(B::DarkInterior, "solar_panel", {.012f, .023f, .046f}, .027f, .16f);
    clay = make(B::WeatheredRedBrick, "flue_clay", {.3f, .12f, .062f}, .36f, .84f);
    soil = kit.finish(B::SierraSoil, "structure/yard", {.094f, .064f, .038f}, .149f, .93f);
    snow = make(B::DarkInterior, "settled_snow", {.83f, .865f, .91f}, .74f, .87f);
}

// --- Kit ----------------------------------------------------------------------------------------------------

StructureParts::StructureParts(AssetGeometry& a)
    : foundation(a.register_part("Foundation", "building.foundation")),
      wall(a.register_part("Exterior walls", "building.wall")),
      trim(a.register_part("Trim and sash", "building.window_frame")),
      glass(a.register_part("Window glass", "building.glass")),
      interior(a.register_part("Rooms and drapes", "building.interior")),
      door(a.register_part("Doors", "building.door")),
      roof(a.register_part("Roof covering", "building.roof")),
      drainage(a.register_part("Gutters and downspouts", "building.drainage")),
      chimney(a.register_part("Chimneys and flues", "building.chimney")),
      stairs(a.register_part("Stoops and steps", "building.stairs")),
      frame(a.register_part("Posts and rafters", "building.framing")),
      solar(a.register_part("Photovoltaic panels", "building.solar_panel")),
      hvac(a.register_part("Rooftop air conditioning", "building.hvac")),
      ballast(a.register_part("Roof ballast", "building.roof_ballast")),
      debris(a.register_part("Roof debris", "building.roof_debris")),
      tarpaulin(a.register_part("Repair tarpaulin", "building.tarpaulin")),
      antenna(a.register_part("Aerials", "building.antenna")),
      water_tank(a.register_part("Roof water tank", "building.water_tank")),
      ground(a.register_part("Yard surface", "ground.soil")),
      grass(a.register_part("Yard grass", "vegetation.grass")) {}

namespace {
Facade resolve_facade(MaterialKit& m, const StructureParams& p, Seed seed) {
    Facade f;
    f.varied = p.facade_seed.has_value();
    f.key = f.varied ? Seed::from_u64(*p.facade_seed) : seed.child("facade");
    f.condition = p.condition.value_or(f.condition);
    f.wealth = p.wealth.value_or(f.wealth);
    Rng r(f.key.child("style"));
    // The plan is turned over when that brings the entrance closer to where it is wanted.
    float want = p.door_position.value_or(f.varied && r.chance(.5f) ? 1 - p.native_door : p.native_door);
    f.handed = std::abs(1 - p.native_door - want) < std::abs(p.native_door - want) - 1e-3f;
    if (f.varied && !p.door_position && std::abs(p.native_door - .5f) < .02f) f.handed = r.chance(.5f);

    constexpr Vec3 doors[]{{.045f, .135f, .14f}, {.1f, .2f, .34f}, {.045f, .125f, .06f}, {.17f, .032f, .026f}, {.4f, .26f, .05f}, {.45f, .4f, .29f},
                           {.17f, .18f, .18f}, {.2f, .135f, .08f}, {.52f, .52f, .49f}, {.05f, .036f, .028f}, {.3f, .12f, .05f}, {.05f, .07f, .13f}};
    float dull = lerpf(.55f, .95f, 1 - f.condition);
    int first = r.range_int(0, int(std::size(doors)) - 1), step = r.range_int(1, 5);
    bool tinted = p.has("door_r") || p.has("door_g") || p.has("door_b");
    for (int i = 0; (f.varied || tinted) && i < 4; ++i) {
        Vec3 rgb = tinted ? apply_tint(Vec3(.32f) * (1 - .09f * i), p.door_tint) : doors[(first + i * step) % std::size(doors)];
        f.doors[i] = m.paint("structure/front_door_" + std::to_string(i), rgb, .16f + .55f * rgb.x, dull);
    }
    Vec3 leaf = doors[(first + 7) % std::size(doors)];
    if (f.varied || p.shutter_kind) f.shutter = m.paint("structure/shutter", tinted ? apply_tint(Vec3(.3f), p.door_tint) : leaf, .16f + .55f * leaf.x, dull);
    if (f.varied || p.door_kind == DoorKind::Curtain) {
        constexpr Vec3 cloth[]{{.32f, .06f, .05f}, {.07f, .1f, .24f}, {.42f, .33f, .19f}, {.09f, .19f, .11f}, {.44f, .4f, .33f}, {.3f, .13f, .24f}};
        Vec3 dye = cloth[r.range_int(0, 5)];
        f.drape = m.cloth("structure/doorway_curtain", dye, .5f, dye * .25f, .14f);
    }
    if (p.shopfront || p.door_kind == DoorKind::Roller) {
        constexpr Vec3 coats[]{{.24f, .245f, .24f}, {.06f, .13f, .26f}, {.05f, .17f, .1f}, {.38f, .36f, .3f}, {.2f, .05f, .035f}, {.4f, .27f, .05f}};
        Vec3 coat = coats[r.range_int(0, 5)];
        f.roller = m.paint("structure/roller_shutter", coat, .2f + .4f * coat.x, .52f);
    }
    if (p.shopfront || !p.sign_text.empty()) {
        // Ground and lettering of a painted fascia.
        constexpr std::pair<Vec3, Vec3> signs[]{
            {{.5f, .49f, .44f}, {.28f, .025f, .02f}}, {{.04f, .1f, .26f}, {.55f, .54f, .48f}}, {{.46f, .31f, .035f}, {.03f, .03f, .03f}},
            {{.28f, .03f, .025f}, {.55f, .5f, .36f}}, {{.035f, .14f, .07f}, {.52f, .5f, .42f}}, {{.46f, .45f, .4f}, {.03f, .07f, .2f}},
            {{.055f, .24f, .28f}, {.55f, .54f, .5f}}};
        auto [ground, ink] = signs[r.range_int(0, int(std::size(signs)) - 1)];
        f.sign = m.paint("structure/sign_ground", ground, .15f + .7f * ground.x, .7f);
        f.ink = m.paint("structure/sign_ink", ink, .1f + .8f * ink.x, .62f);
    }
    if (p.shopfront) {
        constexpr Vec3 packets[]{{.42f, .045f, .03f}, {.5f, .36f, .05f}, {.05f, .13f, .34f}, {.5f, .49f, .45f}, {.06f, .24f, .09f}};
        for (int i = 0; i < 5; ++i) f.packets[i] = m.paint("structure/packet_" + std::to_string(i), packets[i], .4f, .5f);
    }
    return f;
}

void clip_mesh(Mesh& m, float side, float limit) {
    std::vector<uint32_t> kept;
    std::vector<M> materials;
    std::vector<PartId> parts;
    auto depth = [&](uint32_t i) { return side * m.positions[i].x - limit; };
    std::map<std::pair<uint32_t, uint32_t>, uint32_t> cuts;
    auto cut = [&](uint32_t a, uint32_t b) {
        if (a > b) std::swap(a, b);
        auto [it, fresh] = cuts.try_emplace({a, b}, uint32_t(m.positions.size()));
        if (!fresh) return it->second;
        float da = depth(a), t = da / (da - depth(b));
        auto blend = [&](auto& list) {
            if (list.size() > b) list.push_back(list[a] * (1 - t) + list[b] * t);
        };
        blend(m.positions);
        blend(m.normals);
        blend(m.tangents);
        blend(m.uvs);
        blend(m.vertex_albedo);
        if (m.attrs.size() > b) m.attrs.push_back(m.attrs[da < 0 ? a : b]);
        return it->second;
    };
    for (size_t i = 0; i + 2 < m.indices.size(); i += 3) {
        uint32_t ring[4], count = 0;
        for (int k = 0; k < 3; ++k) {
            uint32_t a = m.indices[i + k], b = m.indices[i + (k + 1) % 3];
            float da = depth(a), db = depth(b);
            if (da <= 0) ring[count++] = a;
            if ((da < 0 && db > 0) || (da > 0 && db < 0)) ring[count++] = cut(a, b);
        }
        for (uint32_t k = 2; k < count; ++k) {
            Vec3 a = m.positions[ring[0]], b = m.positions[ring[k - 1]], c = m.positions[ring[k]];
            if (!(length_sq(cross(b - a, c - a)) > 1e-16f)) continue;
            kept.insert(kept.end(), {ring[0], ring[k - 1], ring[k]});
            if (!m.face_materials.empty()) materials.push_back(m.face_materials[i / 3]);
            if (!m.face_parts.empty()) parts.push_back(m.face_parts[i / 3]);
        }
    }
    m.indices = std::move(kept);
    m.face_materials = std::move(materials);
    m.face_parts = std::move(parts);
}

// Drop vertices that no triangle uses any more.
void compact(Mesh& m) {
    std::vector<uint32_t> to(m.positions.size(), UINT32_MAX);
    std::vector<uint32_t> from;
    for (auto& i : m.indices) {
        if (to[i] == UINT32_MAX) {
            to[i] = uint32_t(from.size());
            from.push_back(i);
        }
        i = to[i];
    }
    auto pack = [&](auto& list) {
        if (list.size() != to.size()) return;
        std::remove_reference_t<decltype(list)> out;
        out.reserve(from.size());
        for (auto i : from) out.push_back(list[i]);
        list = std::move(out);
    };
    pack(m.normals);
    pack(m.tangents);
    pack(m.uvs);
    pack(m.attrs);
    pack(m.vertex_albedo);
    pack(m.positions);
}

bool on_ground(const AssetGeometry& a, PartId part) {
    auto& c = a.parts[part].semantic_class;
    return c.starts_with("ground.") || c.starts_with("vegetation.");
}
} // namespace

StructureKit::StructureKit(AssetGeometry& a, const StructureParams& p, Seed s, const EnvState& e)
    : asset(a), params(p), seed(s), env(e),
      wear(p.condition ? lerpf(saturate(e.weathering * (.55f + .7f * e.age)), 1 - *p.condition, .65f)
                       : saturate(e.weathering * (.55f + .7f * e.age))),
      phase(Rng(s.child("phase")).unit_sphere() * 37), materials(a), mat(materials, params), parts(a),
      facade(resolve_facade(materials, params, s)), house{{-p.width / 2, -p.depth / 2}, {p.width / 2, p.depth / 2}} {}

bool StructureKit::owns(const Frame& f) const {
    return std::any_of(groups_.begin(), groups_.end(), [&](auto& m) { return &m == &f.mesh; });
}

bool StructureKit::shared(const Frame& f) const {
    if (!params.party_left && !params.party_right) return false;
    Vec3 out = f.xf.transform_vector(Z), at_wall = f.xf.transform_point({});
    // The left as seen from the street is +X, and a mirrored plan is still drawn the other way round.
    bool high = facade.handed ? params.party_right : params.party_left, low = facade.handed ? params.party_left : params.party_right;
    bool faces = (high && out.x > .9f && at_wall.x > house.hi.x - .4f) || (low && out.x < -.9f && at_wall.x < house.lo.x + .4f);
    return faces && owns(f);
}

bool StructureKit::street(const Frame& f) const { return f.xf.transform_vector(Z).y > .9f && owns(f); }

void StructureKit::keep_private(const Frame& f, std::vector<Opening>& openings) const {
    if (shared(f)) openings.clear();
}

void StructureKit::record(Fixture::Kind kind, const Frame& f, Vec2 size) const {
    if (owns(f)) fixtures.push_back({kind, f.xf.transform_point({}), f.xf.transform_vector(Z), size});
}

float StructureKit::entrance(float native, float lo, float hi) const {
    if (!params.door_position || hi <= lo) return clampf(native, lo, std::max(lo, hi));
    float t = facade.handed ? 1 - *params.door_position : *params.door_position;
    return lerpf(lo, hi, t);
}

DoorSpec StructureKit::street_door(const Frame& f, DoorSpec s) const {
    Vec3 threshold = f.xf.transform_point({});
    if (!street(f) || threshold.z > 2.3f) return s;
    if (params.door_kind) s.leaf = leaf_of(*params.door_kind);
    if (params.awning_kind) s.awning = 0;
    if (facade.doors[0]) s.material = facade.doors[size_t(std::floor((threshold.x + 200) * .8f)) % facade.doors.size()];
    return s;
}

void StructureKit::trim_at_party_walls() {
    for (int side : {1, -1}) {
        if (!((side > 0) != facade.handed ? params.party_left : params.party_right)) continue;
        // Eaves and pipes that reach into the neighbour go. Cladding stands only a little past the wall plane, and is
        // pressed back inside it, because the wall still shows above a lower neighbour.
        constexpr float proud = .12f, skin = .02f;
        const float limit = side > 0 ? house.hi.x : -house.lo.x;
        auto press = [&](float& x) {
            float over = side * x - limit + skin;
            if (over > 0) x = side * (limit - skin + over * skin / (skin + proud));
        };
        for (auto& m : asset.meshes)
            if (!on_ground(asset, m.default_part)) {
                clip_mesh(m, side, limit + proud);
                compact(m);
                for (Vec3& q : m.positions) press(q.x);
            }
        std::erase_if(asset.meshes, [](auto& m) { return m.empty(); });
        for (auto& g : asset.instances) {
            size_t n = 0;
            for (size_t i = 0; i < g.transforms.size(); ++i) {
                if (side * g.transforms[i].transform_point({}).x > limit + .02f) continue;
                g.transforms[n] = g.transforms[i];
                g.states[n++] = g.states[i];
            }
            g.transforms.resize(n);
            g.states.resize(n);
        }
        for (auto& c : asset.curves) {
            std::erase_if(c.indices, [&](uint32_t i) { return side * c.vertices[i].x > limit + proud; });
            for (Vec4& v : c.vertices) press(v.x);
        }
        std::erase_if(asset.curves, [](auto& c) { return c.empty(); });
    }
}

// Mirroring prototypes together with their transforms leaves every transform a rotation.
void StructureKit::mirror() {
    auto flip = [](Mesh& m) {
        for (auto* list : {&m.positions, &m.normals, &m.tangents})
            for (Vec3& v : *list) v.x = -v.x;
        for (size_t i = 0; i + 2 < m.indices.size(); i += 3) std::swap(m.indices[i + 1], m.indices[i + 2]);
    };
    auto curl = [](CurveSet& c) {
        for (Vec4& v : c.vertices) v.x = -v.x;
    };
    auto turn = [](InstanceGroup& g) {
        const Mat4 s = Mat4::scale({-1, 1, 1});
        for (Mat4& t : g.transforms) t = s * t * s;
    };
    for (auto& m : asset.meshes) flip(m);
    for (auto& c : asset.curves) curl(c);
    for (auto& g : asset.instances) turn(g);
    for (auto& p : asset.prototypes) {
        for (auto& m : p.meshes) flip(m);
        for (auto& c : p.curves) curl(c);
        for (auto& g : p.sub_instances) turn(g);
    }
    for (auto& c : asset.cutouts) c.center.x = -c.center.x, c.axis_x.y = -c.axis_x.y, c.axis_y.x = -c.axis_y.x;
}

Frame StructureKit::group(std::string name, PartId part) {
    auto& m = groups_.emplace_back();
    m.name = std::move(name);
    return {m, part};
}

void StructureKit::add_painted(const Frame& f, Mesh m) const {
    if (!owns(f)) {
        m.vertex_albedo.clear();
        return f.add(m);
    }
    auto& target = painted_[&f.mesh];
    if (!target) {
        target = &groups_.emplace_back();
        target->name = f.mesh.name + ", painted";
        painted_[target] = target;
    }
    Frame{*target, f.part, f.xf, f.sky_exposure, f.height_lift}.add(m);
}

size_t StructureKit::repeat(Prototype prototype) {
    uint32_t index = asset.add_prototype(std::move(prototype));
    asset.instances.push_back({index, {}, {}});
    return asset.instances.size() - 1;
}

bool StructureKit::finish(float mass_kg, const AttrBakeOptions& bake) {
    for (auto& m : groups_)
        if (!m.empty()) asset.meshes.push_back(std::move(m));
    groups_.clear();
    painted_.clear();
    trim_at_party_walls();
    if (facade.handed) mirror();
    geom_ops::populate_surface_attrs(asset, bake);
    // Rain shadows on open ground stay dusty. The shader would read the shelter as damp soil.
    for (auto& m : asset.meshes)
        if (m.default_part == parts.ground && !m.vertex_albedo.empty())
            for (auto& a : m.attrs) a.sky_exposure = std::max(a.sky_exposure, .9f);
    asset.bounds = geom_ops::compute_asset_bounds(asset);
    asset.estimated_mass_kg = mass_kg;
    return asset.bounds.valid();
}

// --- Walls --------------------------------------------------------------------------------------------------

namespace {
// Glass, rails, stiles and muntins of one sash, centered on its frame.
void sash(const StructureKit& kit, Frame f, Seed key, float w, float h, int cols, int rows, M mat) {
    auto t = f.as(kit.parts.trim);
    cols = std::max(1, cols);
    rows = std::max(1, rows);
    float stile = std::min(.048f, .16f * std::min(w, h));
    for (float s : {-1.f, 1.f}) {
        t.box({s * (w - stile) / 2, 0, 0}, {stile, h, .036f}, mat, .003f);
        t.box({0, s * (h - stile) / 2, 0}, {w - 2 * stile, stile, .036f}, mat, .003f);
    }
    float gw = w - 2 * stile, gh = h - 2 * stile;
    for (int i = 1; i < cols; ++i) t.box({gw * (float(i) / cols - .5f), 0, .002f}, {.02f, gh, .028f}, mat, .002f);
    for (int i = 1; i < rows; ++i) t.box({0, gh * (float(i) / rows - .5f), .002f}, {gw, .02f, .026f}, mat, .002f);
    // Each light sits slightly out of plane, which breaks up reflections.
    for (int i = 0; i < cols; ++i)
        for (int j = 0; j < rows; ++j) {
            Rng r(key.child("light", i).child(j));
            float a = r.range(-.004f, .004f), b = r.range(-.004f, .004f);
            f.as(kit.parts.glass)
                .offset(gw * ((i + .5f) / cols - .5f), gh * ((j + .5f) / rows - .5f), 0)
                .local(Mat4::rotation_x(a) * Mat4::rotation_y(b))
                .pane(gw / cols, gh / rows, kit.mat.glass);
        }
}

// Five dark faces behind an opening, wider than it so their edges stay out of sight.
void room(const StructureKit& kit, Frame f, float w, float h, float depth) {
    if (depth <= 0) return;
    auto g = f.as(kit.parts.interior);
    float x = w / 2 + .12f, y0 = -.12f, y1 = h + .12f, z0 = -.17f - depth, z1 = -.17f;
    M dark = kit.mat.dark;
    g.poly({{-x, y0, z0}, {x, y0, z0}, {x, y1, z0}, {-x, y1, z0}}, dark);
    g.poly({{-x, y0, z1}, {-x, y0, z0}, {-x, y1, z0}, {-x, y1, z1}}, dark);
    g.poly({{x, y0, z0}, {x, y0, z1}, {x, y1, z1}, {x, y1, z0}}, dark);
    g.poly({{-x, y0, z1}, {x, y0, z1}, {x, y0, z0}, {-x, y0, z0}}, dark);
    g.poly({{-x, y1, z0}, {x, y1, z0}, {x, y1, z1}, {-x, y1, z1}}, dark);
}

// Jamb and head returns that carry the reveal back past the sash.
void reveal(Frame f, float w, float h, float depth, M mat) {
    for (float s : {-1.f, 1.f}) f.box({s * (w / 2 - .012f), h / 2, .006f - depth / 2}, {.024f, h, depth + .012f}, mat);
    f.box({0, h - .012f, .006f - depth / 2}, {w - .048f, .024f, depth + .012f}, mat);
}

void header(const StructureKit& kit, Frame f, Seed key, Header kind, float w, float h, float casing, M paint) {
    auto t = f.as(kit.parts.trim);
    if (casing > 0)
        for (float s : {-1.f, 1.f}) t.box({s * (w + casing) / 2, h / 2, .022f}, {casing, h, .05f}, paint, .004f);
    if (kind == Header::Casing) {
        float board = std::max(.06f, casing * 1.2f);
        t.box({0, h + board / 2, .026f}, {w + 2 * casing + .03f, board, .058f}, paint, .004f);
        t.box({0, h + board + .01f, .042f}, {w + 2 * casing + .09f, .024f, .098f}, paint, .004f);
    } else if (kind == Header::Lintel) {
        t.box({0, h + .095f, .0f}, {w + .3f, .19f, .06f}, kit.mat.concrete, .008f);
    } else if (kind == Header::SoldierCourse) {
        float span = w + .13f;
        int n = std::max(2, int(std::lround(span / .0677f)));
        t.box({0, h + .1016f, -.002f}, {span, .2f, .02f}, kit.mat.mortar);
        for (int i = 0; i < n; ++i) {
            Rng r(key.child("soldier", i));
            float proud = r.range(.012f, .017f), tone = r.range(-1, 1);
            t.box({((i + .5f) / n - .5f) * span, h + .1016f, proud - .01f}, {span / n - .01f, .194f, .02f},
                  kit.mat.brick, .003f, tone);
        }
    }
}

void curtain(const StructureKit& kit, Frame f, float x0, float x1, float y0, float y1, float phase) {
    int n = std::max(6, int(std::abs(x1 - x0) / .018f));
    f.as(kit.parts.interior).add(make_grid(n, 4, kit.mat.curtain, kit.parts.interior, [&](float u, float v) {
        float x = lerpf(x0, x1, u);
        return Vec3{x, lerpf(y0, y1, v), .03f * std::sin(x * 58 + phase) + .012f * std::sin(x * 23 + 2 * phase + v)};
    }));
}

// Upright boards on ledges, hung from the frame origin at their top edge.
void boarded_leaf(const StructureKit& kit, Frame f, Seed key, float w, float h, M mat) {
    Rng r(key);
    int n = std::max(2, int(std::lround(w / .13f)));
    for (int i = 0; i < n; ++i) {
        float cut = r.range(0, .012f), depth = r.range(-.002f, .002f), tone = r.range(-.7f, .6f);
        f.box({((i + .5f) / n - .5f) * w, -h / 2 + cut / 2, depth}, {w / n - .004f, h - cut, .019f}, mat, .002f, tone);
    }
    for (float y : {-.16f * h, -.84f * h}) f.box({0, y, -.02f}, {w - .04f, .07f, .022f}, mat, .003f, .2f);
}

void louvre_pair(Frame t, Rng& r, float w, float h, float casing, float leaf, M louver, M dark) {
    for (float k : {-1.f, 1.f}) {
        float lean = r.range(-.006f, .006f);
        auto b = t.offset(k * (w / 2 + casing + leaf / 2 + .012f), h / 2, .05f).local(Mat4::rotation_z(lean));
        for (float e : {-1.f, 1.f}) b.box({e * (leaf - .05f) / 2, 0, 0}, {.05f, h, .034f}, louver, .003f);
        for (float y : {-h / 2 + .045f, 0.f, h / 2 - .03f})
            b.box({0, y, 0}, {leaf - .1f, y < -.1f ? .09f : .06f, .032f}, louver, .003f);
        for (float y = -h / 2 + .11f; y < h / 2 - .07f; y += .041f)
            if (std::abs(y) > .045f)
                b.offset(0, y, -.002f).local(Mat4::rotation_x(-.7f)).box({}, {leaf - .1f, .006f, .045f}, louver);
        b.box({0, 0, -.018f}, {leaf - .06f, h - .04f, .004f}, dark);
    }
}

// Welded bars over an opening. One building has one pattern.
void window_grille(const StructureKit& kit, Frame t, float w, float h) {
    int pattern = Rng(kit.facade.key.child("grille")).range_int(0, 2);
    M iron = kit.wear > .7f ? kit.mat.rust : kit.mat.metal;
    float x = w / 2 + .03f, y0 = -.02f, y1 = h + .03f, z = .062f;
    for (float s : {-1.f, 1.f}) t.box({s * x, (y0 + y1) / 2, z}, {.03f, y1 - y0, .012f}, iron);
    for (float y : {y0, y1}) t.box({0, y, z}, {2 * x + .03f, .03f, .012f}, iron);
    for (float s : {-1.f, 1.f})
        for (float y : {y0 + .08f, y1 - .08f}) t.rod({s * x, y, -.02f}, {s * x, y, z}, .007f, iron, 6);
    int across = std::max(2, int(std::lround(w / (pattern == 1 ? .2f : .12f)))), up = std::max(2, int(std::lround(h / .2f)));
    if (pattern < 2)
        for (int i = 1; i < across; ++i) {
            float u = lerpf(-x, x, float(i) / across);
            t.rod({u, y0, z}, {u, y1, z}, .006f, iron, 6);
        }
    else
        for (int i = 0; i < across / 2 + 1; ++i)
            for (int j = 0; j < up; ++j) {
                float a = lerpf(-x, x, float(i) / (across / 2 + 1)), b = lerpf(-x, x, float(i + 1) / (across / 2 + 1));
                float lo = lerpf(y0, y1, float(j) / up), hi = lerpf(y0, y1, float(j + 1) / up);
                t.rod({a, lo, z}, {b, hi, z}, .0055f, iron, 6);
                t.rod({a, hi, z + .006f}, {b, lo, z + .006f}, .0055f, iron, 6);
            }
    for (int j = 1; pattern == 1 && j < up; ++j) t.rod({-x, lerpf(y0, y1, float(j) / up), z}, {x, lerpf(y0, y1, float(j) / up), z}, .006f, iron, 6);
}

void cover_window(const StructureKit& kit, Frame t, Seed key, const WindowSpec& s, ShutterKind kind) {
    float w = s.width, h = s.height;
    Rng r(key.child("shutter"));
    M leaf = kit.facade.shutter ? kit.facade.shutter : kit.mat.door;
    float slack = 1 - kit.facade.condition;
    switch (kind) {
    case ShutterKind::None: break;
    case ShutterKind::Propped: {
        float drop = std::min(h + .02f, .95f), open = r.range(.55f, 1.05f), side = r.chance(.5f) ? 1.f : -1.f;
        auto flap = t.offset(0, h + .03f, .05f).local(Mat4::rotation_x(-open));
        boarded_leaf(kit, flap, key.child("flap"), w + .05f, drop, leaf);
        float at_y = h + .03f - .82f * drop * std::cos(open), at_z = .05f + .82f * drop * std::sin(open) - .02f;
        t.rod({side * (w / 2 - .06f), .02f, .02f}, {side * (w / 2 - .04f), at_y, at_z}, .011f, kit.mat.timber, 7);
        break;
    }
    case ShutterKind::SideHung:
        for (float k : {-1.f, 1.f}) {
            float angle = r.range(1.75f, 2.75f), sagging = r.range(-.03f, .03f) * slack;
            if (r.chance(.25f * slack)) continue; // lost to the weather
            boarded_leaf(kit, t.offset(k * (w / 2 + .01f), h + .01f, .04f).local(Mat4::rotation_y(k * angle) * Mat4::rotation_z(sagging)).offset(-k * w / 4, 0, 0),
                         key.child("leaf", int(k + 1)), w / 2 - .005f, h + .01f, leaf);
        }
        break;
    case ShutterKind::Grille: window_grille(kit, t, w, h); break;
    case ShutterKind::Louvre: louvre_pair(t, r, w, h, s.casing, std::min(.46f, w / 2), leaf, kit.mat.dark); break;
    }
}

// Ribbed curtain on its guides under a coil housing. `lowered` is the closed share of the opening.
void roller_shutter(const StructureKit& kit, Frame f, float w, float h, float lowered) {
    M steel = kit.facade.roller ? kit.facade.roller : kit.mat.metal;
    float drop = std::max(.1f, h * lowered);
    constexpr float rib = .078f;
    int rows = std::max(4, int(drop / rib) * 4);
    std::vector<Vec4> color;
    auto base = kit.materials.get(steel).reflectance;
    Vec4 coat{base.to_linear_srgb(), base.nir_850nm()};
    auto curtain = make_grid(std::max(2, int(w / .3f)), rows, steel, f.part, [&](float u, float v) {
        float x = lerpf(-w / 2, w / 2, u), y = h - drop * (1 - v), wave = std::sin(kTwoPi * (h - y) / rib);
        float grime = .5f + .5f * fbm(kit.phase + Vec3{x * 2.2f, y * 5, 0}, 3);
        color.push_back(coat * (1 - .3f * kit.wear * grime - .16f * float(wave < 0)));
        return Vec3{x, y, -.05f + .009f * wave};
    });
    curtain.vertex_albedo = std::move(color);
    kit.add_painted(f, std::move(curtain));
    f.box({0, h - drop - .02f, -.05f}, {w - .01f, .05f, .03f}, kit.mat.metal, .004f);
    for (float s : {-1.f, 1.f}) f.box({s * (w / 2 + .012f), h / 2, -.03f}, {.05f, h, .07f}, kit.mat.metal, .003f);
    f.box({0, h + .12f, .075f}, {w + .14f, .25f, .22f}, steel, .02f, -.2f);
}
} // namespace

void add_recessed_window(const StructureKit& kit, Frame f, Seed key, const WindowSpec& s) {
    if (kit.shared(f)) return;
    kit.record(StructureKit::Fixture::Kind::Window, f, {s.width, s.height});
    auto t = f.as(kit.parts.trim);
    float w = s.width, h = s.height, sill = std::max(.05f, s.casing);
    M paint = s.frame ? s.frame : kit.mat.trim;
    Rng r(key);
    reveal(t, w, h, std::max(.17f, s.recess + .1f), paint);
    header(kit, f, key, s.header, w, h, s.casing, paint);
    // The sill sheds water outward and overhangs the apron board.
    t.offset(0, -.018f, -.005f).local(Mat4::rotation_x(.1f))
        .box({}, {w + 2 * sill, .045f, .2f}, s.casing > 0 ? paint : kit.mat.concrete, .005f);
    if (s.casing > 0) t.box({0, -.09f, .02f}, {w + 2 * s.casing, .1f, .04f}, paint, .003f);

    float iw = w - .05f, ih = h - .035f, base = .012f + ih / 2, z = -s.recess;
    // Neglect ends in boards nailed across a broken light.
    bool boarded = kit.params.condition && Rng(key.child("boarded")).chance(.45f * (1 - smoothstep(.05f, .4f, *kit.params.condition)));
    if (boarded) {
        Rng b(key.child("boards"));
        for (float y = .07f; y < h - .05f;) {
            float wide = b.range(.1f, .17f), lean = b.range(-.05f, .05f), tone = b.range(-.7f, .5f), over = b.range(.02f, .12f);
            t.offset(0, y + wide / 2, .055f).local(Mat4::rotation_z(lean)).box({}, {w + over, wide, .02f}, kit.mat.board, .003f, tone);
            y += wide + b.range(.01f, .1f);
        }
    }
    if (s.glazed) switch (s.sash) {
    case Sash::DoubleHung:
        sash(kit, f.offset(0, .012f + ih / 4, z - .02f), key.child("lower"), iw, ih / 2 + .03f, s.columns, s.rows, paint);
        sash(kit, f.offset(0, .012f + .75f * ih, z + .02f), key.child("upper"), iw, ih / 2 + .02f, s.columns, s.rows, paint);
        t.box({0, .032f + ih / 2, z + .004f}, {.07f, .018f, .03f}, kit.mat.metal, .003f);
        break;
    case Sash::Casement:
    case Sash::Sliding:
        for (int i : {0, 1}) {
            float side = i ? .25f : -.25f, out = s.sash == Sash::Sliding ? (i ? .02f : -.02f) : 0;
            float lap = s.sash == Sash::Sliding ? .025f : -.002f;
            sash(kit, f.offset(side * iw, base, z + out), key.child("leaf", i), iw / 2 + lap, ih, s.columns, s.rows, paint);
        }
        break;
    case Sash::Fixed: sash(kit, f.offset(0, base, z), key, iw, ih, s.columns, s.rows, paint); break;
    }

    room(kit, f, w, h, s.room);
    float phase = r.range(0, 6), open = r.range(.17f, .3f), drawn = r.range(.12f, .55f);
    if (s.cover == WindowCover::Curtain) {
        for (float k : {-1.f, 1.f})
            curtain(kit, f.offset(0, 0, z - .17f), k * w * .54f, k * w * (.5f - open), -.08f, h + .06f, phase + k);
    } else if (s.cover == WindowCover::Blind) {
        for (float y = h - .05f; y > h * (1 - drawn); y -= .042f)
            f.as(kit.parts.interior).offset(0, y, z - .11f).local(Mat4::rotation_x(.6f))
                .box({}, {w - .06f, .003f, .05f}, kit.mat.curtain);
    }
    if (kit.params.shutter_kind) {
        if (!boarded) cover_window(kit, t, key, s, *kit.params.shutter_kind);
    } else if (s.shutter > 0)
        louvre_pair(t, r, w, h, s.casing, s.shutter, s.shutter_material ? s.shutter_material : kit.mat.door, kit.mat.dark);
}

DoorLeaf leaf_of(DoorKind kind) {
    switch (kind) {
    case DoorKind::Plank: return DoorLeaf::Plank;
    case DoorKind::Sheet: return DoorLeaf::Corrugated;
    case DoorKind::Steel: return DoorLeaf::Steel;
    case DoorKind::Curtain: return DoorLeaf::Curtain;
    case DoorKind::Roller: return DoorLeaf::Roller;
    case DoorKind::None: break;
    }
    return DoorLeaf::Open;
}

void add_door_assembly(const StructureKit& kit, Frame f, Seed key, const DoorSpec& spec) {
    if (kit.shared(f)) return;
    kit.record(StructureKit::Fixture::Kind::Door, f, {spec.width, spec.height});
    auto s = kit.street_door(f, spec);
    auto& coats = kit.facade.doors;
    bool painted = coats[0] && std::find(coats.begin(), coats.end(), s.material) != coats.end();
    auto t = f.as(kit.parts.trim);
    float w = s.width, h = s.height, z = -s.recess;
    M paint = s.material ? s.material : kit.mat.door, trim = kit.mat.trim, iron = kit.mat.metal;
    reveal(t, w, h, std::max(.17f, s.recess + .1f), trim);
    header(kit, f, key, s.header, w, h, s.casing, trim);
    room(kit, f, w, h, s.room);
    f.as(kit.parts.stairs).box({0, -.012f, -.03f}, {w + 2 * s.casing, .04f, .3f}, kit.mat.timber, .005f);

    // The leaf swings about the vertical axis at its hinge stile.
    float way = s.hinge_left ? 1.f : -1.f, lw = w - .056f, lh = h - .04f;
    auto d = f.as(kit.parts.door)
                 .local(at({-way * lw / 2, .012f, z}) * Mat4::rotation_y(way * s.ajar) * at({way * lw / 2, lh / 2, 0}));
    auto rails = [&](std::initializer_list<float> heights) {
        for (float e : {-1.f, 1.f}) d.box({e * (lw - .11f) / 2, 0, 0}, {.11f, lh, .042f}, paint, .003f);
        for (float y : heights) d.box({0, y, 0}, {lw - .22f, .12f, .04f}, paint, .003f);
    };
    switch (s.leaf) {
    case DoorLeaf::Paneled: {
        rails({-lh / 2 + .06f, -.12f, lh * .27f, lh / 2 - .06f});
        d.box({0, 0, 0}, {.09f, lh, .04f}, paint, .003f);
        d.box({0, 0, -.004f}, {lw - .02f, lh - .02f, .016f}, paint);
        float px = (lw - .22f - .09f) / 2;
        auto field = [&](float y0, float y1) {
            for (float e : {-1.f, 1.f})
                d.box({e * (px + .09f) / 2, (y0 + y1) / 2, .008f}, {px - .05f, y1 - y0 - .05f, .018f}, paint, .008f);
        };
        field(-lh / 2 + .12f, -.18f);
        field(-.06f, lh * .27f - .06f);
        field(lh * .27f + .06f, lh / 2 - .12f);
        break;
    }
    case DoorLeaf::Glazed:
        rails({-lh / 2 + .06f, -.12f, lh / 2 - .06f});
        d.box({0, -lh / 4 - .03f, 0}, {lw - .2f, lh / 2 - .2f, .02f}, paint);
        d.box({0, -lh / 4 - .03f, .008f}, {lw - .32f, lh / 2 - .3f, .018f}, paint, .008f);
        sash(kit, d.offset(0, lh / 4 - .06f, 0), key.child("lite"), lw - .2f, lh / 2 - .06f, 2, 2, paint);
        break;
    case DoorLeaf::Plank: {
        Rng r(key.child("planks"));
        int n = std::max(3, int(std::lround(lw / .15f)));
        for (int i = 0; i < n; ++i) {
            float trimmed = r.range(0, .014f), depth = r.range(-.002f, .003f), tone = r.range(-.8f, .7f);
            d.box({((i + .5f) / n - .5f) * lw, trimmed / 2, depth}, {lw / n - .004f, lh - trimmed, .024f}, paint, .003f, tone);
        }
        float reach = lh * .32f;
        for (float y : {-reach, reach}) d.box({0, y, .024f}, {lw - .06f, .11f, .024f}, paint, .004f, .2f);
        d.beam({-way * (lw / 2 - .08f), -reach + .05f, .024f}, {way * (lw / 2 - .08f), reach - .05f, .024f}, .1f, .022f,
               paint, Z, .004f, -.1f);
        break;
    }
    case DoorLeaf::Corrugated:
        d.offset(0, 0, .012f).corrugated_sheet(key.child("sheet"), lw, lh, painted ? paint : kit.mat.wall, kit.mat.rust,
                                               {.curl = .008f, .rust = .55f * kit.wear});
        for (float e : {-1.f, 1.f}) d.box({e * (lw / 2 - .03f), 0, -.012f}, {.055f, lh, .04f}, kit.mat.timber, .003f);
        for (float y : {-lh / 2 + .04f, 0.f, lh / 2 - .04f})
            d.box({0, y, -.012f}, {lw - .11f, .06f, .038f}, kit.mat.timber, .003f, .2f);
        break;
    case DoorLeaf::Flush: d.box({}, {lw, lh, .042f}, paint, .003f); break;
    case DoorLeaf::Steel: {
        // Folded sheet on an angle frame, with pressed fields and a vent over the lock rail.
        d.box({}, {lw, lh, .03f}, paint, .004f);
        for (float e : {-1.f, 1.f})
            for (Vec2 y : {Vec2{-lh / 2 + .1f, -.14f}, Vec2{.06f, lh * .27f}})
                d.box({e * lw * .235f, (y.x + y.y) / 2, .014f}, {lw * .36f, y.y - y.x, .016f}, paint, .007f, -.12f);
        d.box({0, -.04f, .018f}, {lw - .02f, .09f, .01f}, paint, .002f, .15f);
        float vent = lh * .39f;
        d.box({0, vent, .0165f}, {lw * .8f, .2f, .002f}, kit.mat.dark);
        for (int i = 0; i <= 8; ++i) d.rod({lw * (.1f * i - .4f), vent - .1f, .021f}, {lw * (.1f * i - .4f), vent + .1f, .021f}, .005f, iron, 6);
        d.box({way * (lw / 2 - .12f), .1f, .024f}, {.16f, .035f, .014f}, iron, .003f);
        break;
    }
    case DoorLeaf::Curtain: {
        // Drawn part of the way along its rod.
        Rng r(key.child("drape"));
        M drape = kit.facade.drape ? kit.facade.drape : kit.mat.curtain;
        float cover = r.range(.55f, 1), phase = r.range(0, 6), hem = r.range(.02f, .16f);
        f.rod({-w / 2, h - .05f, -.03f}, {w / 2, h - .05f, -.03f}, .008f, iron, 8);
        f.as(kit.parts.door).add(make_grid(std::max(16, int(w * cover / .018f)), 10, drape, kit.parts.door, [&](float u, float v) {
            float x = lerpf(-w / 2 + .01f, w * (cover - .5f), u), y = lerpf(hem, h - .04f, v);
            float fold = .028f * std::sin(u * 44 + phase) + .012f * std::sin(u * 91 + 2 * phase);
            return Vec3{-way * x, y, -.03f + fold * (1.15f - .5f * v) + .03f * (1 - v) * std::sin(phase + 2 * u)};
        }));
        break;
    }
    case DoorLeaf::Roller: roller_shutter(kit, f.as(kit.parts.door), w, h, Rng(key.child("lowered")).range(.2f, .97f)); break;
    case DoorLeaf::Open: break;
    }
    bool hung = s.leaf != DoorLeaf::Curtain && s.leaf != DoorLeaf::Roller && s.leaf != DoorLeaf::Open;
    if (hung) {
        float grip = way * (lw / 2 - .065f);
        d.box({grip, -.02f, .024f}, {.045f, .17f, .008f}, iron, .002f);
        constexpr Vec2 knob[]{{.011f, 0}, {.011f, .03f}, {.026f, .038f}, {.029f, .052f}, {.02f, .064f}, {0, .068f}};
        d.offset(grip, 0, .026f).lathe(knob, iron, 16);
        for (float y : {-lh * .38f, 0.f, lh * .38f}) d.rod({-way * lw / 2, y - .045f, .024f}, {-way * lw / 2, y + .045f, .024f}, .008f, iron, 8);
    }

    if (s.awning > 0) {
        float top = h + .42f, drop = .28f * s.awning, half = w / 2 + .28f;
        Vec3 high{0, top, .02f}, low{0, top - drop, s.awning};
        auto canopy = f.as(kit.parts.roof);
        Vec3 run = normalize(low - high);
        canopy.local(Mat4::from_basis(X, -run, cross(X, -run), (high + low) * .5f))
            .corrugated_sheet(key.child("awning"), 2 * half, length(low - high), kit.mat.roof, kit.mat.rust,
                              {.curl = .01f, .rust = .4f * kit.wear});
        for (float e : {-1.f, 1.f}) {
            Vec3 side = X * (e * (half - .06f)), under{0, -.03f, 0};
            canopy.beam(high + side + under, low + side + under, .035f, .045f, kit.mat.timber, Y);
            canopy.beam(side + Vec3{0, top - .55f, .03f}, side + lerp(high, low, .8f) + under * 1.6f, .035f, .035f,
                        kit.mat.timber, Y);
        }
    }
    if (s.stoop_drop > .05f) {
        auto g = f.as(kit.parts.stairs);
        int n = std::max(1, int(std::ceil(s.stoop_drop / .19f)));
        float rise = s.stoop_drop / n, wide = w + 2 * s.casing + .3f, landing = n > 1 ? .95f : .42f;
        for (int i = 0; i < n; ++i) {
            // Solid steps reach below grade.
            float top = -i * rise - .03f, z0 = i ? landing + (i - 1) * .29f : 0, deep = i ? .3f : landing;
            float foot = -s.stoop_drop - .6f;
            if (top <= -s.stoop_drop + .02f) break;
            g.box({0, (top + foot) / 2, z0 + deep / 2 + .02f}, {wide, top - foot, deep}, kit.mat.concrete, .012f,
                  .3f * gradient_noise(kit.phase + Vec3{float(i) * 1.7f, 0, 0}));
        }
    }
}

Opening window_opening(float x, float sill, const WindowSpec& s) {
    return {Opening::Kind::Window, Rect2D::at(x, sill, s.width, s.height), s};
}
Opening door_opening(float x, float threshold, const DoorSpec& s) {
    return {Opening::Kind::Door, Rect2D::at(x, threshold, s.width, s.height), {}, s};
}
Opening shop_opening(float x, float sill, const ShopSpec& s) {
    return {Opening::Kind::Shop, Rect2D::at(x, sill, s.width, s.height), {}, {}, s};
}

void add_shopfront(const StructureKit& kit, Frame f, Seed key, const ShopSpec& s) {
    if (kit.shared(f)) return;
    kit.record(StructureKit::Fixture::Kind::Shop, f, {s.width, s.height});
    float w = s.width, h = s.height;
    Rng r(key);
    auto t = f.as(kit.parts.trim), in = f.as(kit.parts.interior);
    reveal(t, w, h, .2f, kit.mat.trim);
    room(kit, f, w, h, 1.7f);
    // Stock stands in runs of one product, with gaps where it sold.
    auto shelf = [&](Seed id, float y, float z, float x0, float x1, float deep) {
        Rng q(id);
        in.box({(x0 + x1) / 2, y - .012f, z}, {x1 - x0, .024f, deep}, kit.mat.board, .002f, -.3f);
        for (float x = x0 + .04f; x < x1 - .12f;) {
            float size = q.range(.06f, .13f), tall = q.range(.08f, .23f), tone = q.range(-.5f, .5f);
            int run = q.range_int(1, 5), product = q.range_int(0, 4);
            bool round = q.chance(.35f);
            for (int i = 0; i < run && x + size < x1 - .03f; ++i, x += size + .008f) {
                float jog = q.range(-.012f, .012f);
                Vec3 c{x + size / 2, y + tall / 2, z + jog};
                M mat = kit.facade.packets[product] ? kit.facade.packets[product] : kit.mat.trim;
                if (round) in.rod(c - Y * (tall / 2), c + Y * (tall / 2), size * .46f, mat, 10, tone);
                else in.box(c, {size, tall, .09f}, mat, .002f, tone);
            }
            x += q.range(.02f, .16f);
        }
    };
    float back = s.counter ? -.95f : -1.45f;
    for (int i = 0; i < 4; ++i) {
        float y = (s.counter ? .12f : .35f) + .42f * i;
        if (y < h - .12f) shelf(key.child("shelf", i), y, back, -w / 2, w / 2, .28f);
    }
    if (s.counter) {
        f.as(kit.parts.stairs).box({0, .015f, .09f}, {w + .1f, .045f, .52f}, kit.mat.board, .005f);
        for (float e : {-1.f, 1.f}) t.beam({e * w * .4f, -.26f, .01f}, {e * w * .4f, -.02f, .28f}, .04f, .04f, kit.mat.timber, Y);
        shelf(key.child("counter"), .04f, -.05f, -w / 2 + .05f, w * r.range(.05f, .4f), .02f);
    } else {
        float side = r.chance(.5f) ? 1.f : -1.f, wide = w * r.range(.45f, .62f), x = side * (w - wide) / 2, tone = r.range(-.4f, .4f);
        in.box({x, .46f, -.55f}, {wide, .92f, .42f}, kit.facade.sign ? kit.facade.sign : kit.mat.board, .006f, tone);
        shelf(key.child("counter"), .945f, -.55f, x - wide / 2, x + wide / 2, .46f);
    }
    // Sachets hang in strips from the lintel.
    for (int i = 0, n = r.range_int(2, 7); i < n; ++i) {
        float x = r.range(-.46f, .46f) * w, len = r.range(.25f, .6f) * std::min(1.f, h), z = r.range(-.3f, -.1f), tone = r.range(-.4f, .4f);
        int product = r.range_int(0, 4);
        for (float y = h - .04f; y > h - .04f - len; y -= .085f)
            in.box({x, y - .04f, z}, {.075f, .078f, .008f}, kit.facade.packets[product] ? kit.facade.packets[product] : kit.mat.trim, 0, tone);
    }
    if (s.counter && kit.facade.wealth < .45f) {
        // A boarded hatch swings up and shades the customers.
        float open = r.range(1.15f, 1.45f), drop = std::min(h, 1.f);
        boarded_leaf(kit, t.offset(0, h + .03f, .04f).local(Mat4::rotation_x(-open)), key.child("hatch"), w + .06f, drop,
                     kit.facade.shutter ? kit.facade.shutter : kit.mat.door);
        for (float e : {-1.f, 1.f})
            t.rod({e * (w / 2 - .05f), h - .6f, .02f}, {e * (w / 2 - .05f), h + .03f - .85f * drop * std::cos(open), .02f + .85f * drop * std::sin(open)}, .01f,
                  kit.mat.timber, 7);
    } else
        roller_shutter(kit, t, w, h, s.lowered);
}

CourseSpec course_spec(Covering c) {
    switch (c) {
    case Covering::Lap: return {.exposure = .115f, .narrow = 2.2f, .wide = 4.6f, .thickness = .013f, .tone = .16f};
    case Covering::Shake:
        return {.exposure = .2f, .narrow = .09f, .wide = .24f, .thickness = .017f, .drop = .02f, .tone = .85f, .gap = .003f, .cant = .004f};
    case Covering::Slate:
        return {.exposure = .19f, .narrow = .2f, .wide = .3f, .thickness = .008f, .drop = .004f, .tone = .6f, .gap = .002f, .cant = .002f};
    default:
        return {.exposure = .143f, .narrow = .16f, .wide = .33f, .thickness = .006f, .tone = .6f, .gap = .0012f, .cant = .001f};
    }
}

void add_courses(Frame f, const WallArea& area, Seed key, const CourseSpec& c, M mat, M backing, float wind) {
    if (area.pieces.empty()) return;
    Rect2D r = area.bounds();
    f.panel(area, rect_polygon(r), [](Vec2) { return -.003f; }, backing);
    int rows = int(std::ceil((r.hi.y - r.lo.y) / c.exposure));
    float gale = .2f * wind * wind;
    for (int j = 0; j < rows; ++j) {
        Rng rng(key.child("course", j));
        float base = r.lo.y + j * c.exposure, u = r.lo.x - c.wide * rng.uniform();
        while (u < r.hi.x) {
            float w = rng.range(c.narrow, c.wide), tint = c.tone * rng.range(-1, 1);
            float slip = j ? c.drop * rng.uniform() : 0, thick = c.thickness * rng.range(.72f, 1.12f);
            bool lost = rng.uniform() < gale;
            float warp = c.cant * rng.range(-1, 1);
            float x0 = u + c.gap, x1 = u + w - c.gap, y0 = base - slip, y1 = base + c.exposure * 1.1f;
            u += w;
            if (lost || x1 < r.lo.x) continue;
            auto height = [&](Vec2 p) {
                return lerpf(thick, .0015f, saturate((p.y - y0) / (y1 - y0))) + warp * saturate((p.x - x0) / (x1 - x0));
            };
            // Long boards are split so that baked occlusion can vary along them.
            int n = std::max(1, int(std::ceil((x1 - x0) / .75f)));
            for (int k = 0; k < n; ++k)
                f.panel(area, rect_polygon({{lerpf(x0, x1, float(k) / n), y0}, {lerpf(x0, x1, float(k + 1) / n), y1}}),
                        height, mat, tint, c.gap > .002f ? kButtEdge | kSideEdges : kButtEdge, -.002f);
        }
    }
}

void add_masonry(Frame f, const WallArea& area, Seed key, M unit, M mortar, Vec2 module, float joint) {
    if (area.pieces.empty()) return;
    Rect2D r = area.bounds();
    f.panel(area, rect_polygon(r), [](Vec2) { return .001f; }, mortar);
    for (int j = 0; r.lo.y + j * module.y < r.hi.y; ++j)
        for (int i = -1; r.lo.x + i * module.x < r.hi.x; ++i) {
            Rng rng(key.child("unit", j).child(i + 1));
            float x = r.lo.x + (i + .5f * (j % 2)) * module.x, y = r.lo.y + j * module.y;
            float proud = rng.range(.0075f, .0115f), tint = rng.range(-1, 1);
            f.panel(area, rect_polygon({{x + joint / 2, y + joint / 2}, {x + module.x - joint / 2, y + module.y - joint / 2}}),
                    [&](Vec2) { return proud; }, unit, tint, kAllEdges);
        }
}

namespace {
// Tiles small enough for baked occlusion and staining to vary across a plain surface.
void sheathe(Frame f, const WallArea& area, float height, M mat, float cell, float tone, Vec3 phase) {
    Rect2D r = area.bounds();
    int nx = std::max(1, int(std::ceil(r.size().x / cell))), ny = std::max(1, int(std::ceil(r.size().y / cell)));
    Vec2 step{r.size().x / nx, r.size().y / ny};
    for (int j = 0; j < ny; ++j)
        for (int i = 0; i < nx; ++i) {
            Vec2 lo = r.lo + step * Vec2{float(i), float(j)};
            f.panel(area, rect_polygon({lo, lo + step}), [=](Vec2) { return height; }, mat,
                    tone * gradient_noise(phase + Vec3{lo.x, lo.y, 0} * .7f));
        }
}

struct Wave {
    float pitch, amplitude;
    bool round; // half-round barrels instead of a sine
    float height(float x) const {
        float s = std::cos(kTwoPi * x / pitch);
        return round ? amplitude * 2 * std::abs(std::cos(kPi * x / pitch)) : amplitude * (1 + s);
    }
    Vec3 normal(float x) const {
        float e = pitch * .02f;
        return normalize(Vec3{(height(x - e) - height(x + e)) / (2 * e), 0, 1});
    }
};

// Corrugated sheets with side laps, or courses of barrel tile. Ridges climb the surface.
void corrugate(const StructureKit& kit, Frame f, const WallArea& area, Seed key, Wave wave, float sheet, float course,
               float step, M mat, float rust) {
    Rect2D r = area.bounds();
    int sheets = std::max(1, int(std::ceil(r.size().x / sheet)));
    int rows = std::max(1, int(std::ceil(r.size().y / course)));
    constexpr int samples = 8;
    for (int j = 0; j < rows; ++j)
        for (int i = 0; i < sheets; ++i) {
            Rng rng(key.child("sheet", i).child(step > 0 ? j : j / 2));
            float tone = rng.range(-.45f, .45f), slip = step > 0 ? rng.range(-.004f, .004f) : 0;
            float lap = step > 0 ? 0 : .004f * (i % 2);
            bool scaled = rng.chance(rust);
            float y0 = r.lo.y + j * course, y1 = y0 + course * (step > 0 ? 1.08f : 1);
            auto height = [&](Vec2 p) { return wave.height(p.x) + lap + slip + step * saturate((y1 - p.y) / course); };
            auto normal = [&](Vec2 p) { return wave.normal(p.x); };
            int n = std::max(1, int(std::ceil(sheet / wave.pitch * samples)));
            for (int k = 0; k < n; ++k) {
                float x0 = r.lo.x + i * sheet + sheet * k / n, x1 = x0 + sheet / n;
                float streak = .3f * gradient_noise(kit.phase + Vec3{x0 * 9, y0 * .5f, 0});
                f.panel(area, rect_polygon({{x0, y0}, {x1, y1}}), height, scaled ? kit.mat.rust : mat,
                        clampf(tone + streak, -1, 1), step > 0 ? kButtEdge : kNoEdges, 0, normal);
            }
        }
}

float covering_thickness(Covering c) {
    switch (c) {
    case Covering::Corrugated: return .022f;
    case Covering::BarrelTile: return .085f;
    case Covering::Shake: return .018f;
    default: return .008f;
    }
}
} // namespace

void add_cladding(const StructureKit& kit, Frame f, const WallArea& area, Seed key, Covering covering, M mat) {
    if (area.pieces.empty()) return;
    Rect2D r = area.bounds();
    switch (covering) {
    case Covering::Lap:
    case Covering::Shingle:
    case Covering::Shake:
    case Covering::Slate:
        add_courses(f, area, key, course_spec(covering), mat, covering == Covering::Lap ? mat : kit.mat.rubber,
                    kit.env.wind_damage);
        break;
    case Covering::Brick: add_masonry(f, area, key, mat, kit.mat.mortar); break;
    case Covering::Block: add_masonry(f, area, key, mat, kit.mat.mortar, {.4f, .2f}, .012f); break;
    case Covering::BoardBatten:
        sheathe(f, area, 0, mat, .6f, .3f, kit.phase);
        for (float x = r.lo.x; x < r.hi.x + .02f; x += .305f)
            f.panel(area, rect_polygon({{x - .021f, r.lo.y}, {x + .021f, r.hi.y}}), [](Vec2) { return .019f; }, mat,
                    .5f * gradient_noise(kit.phase + X * (x * 3.7f)), kButtEdge | kSideEdges);
        break;
    case Covering::Corrugated:
        corrugate(kit, f, area, key, {.076f, .009f, false}, .76f, 1.1f, 0, mat, .3f * sq(kit.wear));
        break;
    case Covering::BarrelTile: corrugate(kit, f, area, key, {.22f, .031f, true}, .22f, .36f, .018f, mat, 0); break;
    case Covering::StandingSeam:
        sheathe(f, area, .002f, mat, .9f, .12f, kit.phase);
        for (float x = r.lo.x + .2f; x < r.hi.x; x += .42f)
            f.panel(area, rect_polygon({{x - .006f, r.lo.y}, {x + .006f, r.hi.y}}), [](Vec2) { return .034f; }, mat, 0,
                    kAllEdges);
        break;
    case Covering::Membrane:
        sheathe(f, area, .003f, mat, .9f, .25f, kit.phase);
        for (float x = r.lo.x + .9f; x < r.hi.x; x += 1.83f)
            f.panel(area, rect_polygon({{x - .05f, r.lo.y}, {x + .05f, r.hi.y}}), [](Vec2) { return .006f; }, mat, -.25f,
                    kSideEdges);
        break;
    case Covering::Cloth: sheathe(f, area, .001f, mat, .4f, .3f, kit.phase); break;
    case Covering::Smooth: sheathe(f, area, .001f, mat, .6f, .25f, kit.phase); break;
    }
}

namespace {
void build_wall(const StructureKit& kit, Frame f, Seed key, WallArea area, const WallSpec& s, std::span<const Opening> openings) {
    if (area.pieces.empty()) return;
    std::vector<bool> fits;
    for (auto& o : openings) {
        float inside = 0;
        for (auto& q : area.cut(rect_polygon(o.rect))) inside += polygon_area(q);
        fits.push_back(inside > .995f * polygon_area(rect_polygon(o.rect)));
    }
    for (size_t i = 0; i < openings.size(); ++i)
        if (fits[i]) area.holes.push_back(openings[i].rect);
    Rect2D r = area.bounds();
    if (s.thickness > 0)
        f.as(kit.parts.interior).panel(area, rect_polygon({r.lo, {r.hi.x, r.hi.y - area.inward_fall * s.thickness}}),
                                       [&](Vec2) { return -s.thickness; }, kit.mat.plaster);
    add_cladding(kit, f, area, key, s.material ? s.covering : covering_of(kit.params.wall_material),
                 s.material ? s.material : kit.mat.wall);
    if (s.corner_board > 0) {
        auto t = f.as(kit.parts.trim);
        constexpr float lap = .02f; // past the corner, to cover the edge of the adjoining board
        WallArea solid{area.pieces, {}};
        auto top_at = [&](float x) {
            float top = r.lo.y;
            for (auto& q : solid.cut(rect_polygon({{x - .001f, r.lo.y}, {x + .001f, r.hi.y}})))
                for (Vec2 v : q) top = std::max(top, v.y);
            return top;
        };
        for (float side : {-1.f, 1.f}) {
            float corner = side < 0 ? r.lo.x : r.hi.x, w = s.corner_board;
            float outer = top_at(corner - side * .002f), inner = top_at(corner - side * (w - lap));
            // The rake keeps falling past the corner, and a square board must stay under its lowest point.
            float top = std::min(inner, outer - std::max(0.f, inner - outer) * lap / (w - lap));
            if (top - r.lo.y > .05f)
                t.box({corner - side * (w / 2 - lap), (r.lo.y + top) / 2, .013f}, {w, top - r.lo.y, .04f}, kit.mat.trim, .003f);
        }
    }
    for (size_t i = 0; i < openings.size(); ++i) {
        if (!fits[i]) continue;
        auto& o = openings[i];
        auto origin = f.offset(o.rect.center().x, o.rect.lo.y, 0);
        if (o.kind == Opening::Kind::Window) add_recessed_window(kit, origin, key.child("window", i), o.window);
        if (o.kind == Opening::Kind::Door) add_door_assembly(kit, origin, key.child("door", i), o.door);
        if (o.kind == Opening::Kind::Shop) add_shopfront(kit, origin, key.child("shop", i), o.shop);
    }
}

using Spans = std::vector<Vec2>;
Spans clear_spans(float lo, float hi, std::span<const Opening> taken, Vec2 rows, float margin) {
    Spans out{{lo, hi}};
    for (auto& o : taken) {
        if (o.rect.lo.y > rows.y || o.rect.hi.y < rows.x) continue;
        Spans next;
        for (Vec2 s : out) {
            if (o.rect.lo.x - margin > s.x) next.push_back({s.x, std::min(s.y, o.rect.lo.x - margin)});
            if (o.rect.hi.x + margin < s.y) next.push_back({std::max(s.x, o.rect.hi.x + margin), s.y});
        }
        out = std::move(next);
    }
    return out;
}

} // namespace

std::vector<Opening> arrange_openings(const StructureKit& kit, Frame f, const WallArea& area, std::vector<Opening> openings) {
    if (kit.shared(f)) return {};
    if (!kit.street(f) || area.pieces.empty()) return openings;
    const Seed key = kit.facade.key.child("front");
    auto r = area.bounds();
    float grade = f.xf.transform_point({}).z;
    using Kind = Opening::Kind;
    bool trading = std::any_of(kit.fixtures.begin(), kit.fixtures.end(), [](auto& x) { return x.kind == StructureKit::Fixture::Kind::Shop; }) ||
                   std::any_of(openings.begin(), openings.end(), [](auto& o) { return o.kind == Kind::Shop; });
    if (kit.params.shopfront && !trading && grade + r.lo.y < 1.2f) {
        std::vector<Opening> doors;
        for (auto& o : openings)
            if (o.kind != Kind::Window && o.rect.lo.y + grade < 2.3f) doors.push_back(o); // a void is an entrance the plugin fits itself
        float floor = doors.empty() ? r.lo.y + .02f : doors[0].rect.lo.y;
        Vec2 best;
        for (Vec2 s : clear_spans(r.lo.x + .28f, r.hi.x - .28f, doors, {floor, floor + 2}, .2f))
            if (s.y - s.x > best.y - best.x) best = s;
        float room = best.y - best.x;
        if (room > .9f) {
            Rng q(key.child("shop"));
            ShopSpec shop;
            shop.counter = q.chance(room < 1.7f || kit.facade.wealth < .3f ? .8f : .25f);
            shop.width = std::min(room, q.range(shop.counter ? 1.2f : 1.9f, shop.counter ? 1.9f : 3.1f));
            float slack = room - shop.width, x = best.x + shop.width / 2 + slack * q.uniform();
            float sill = floor + (shop.counter ? .92f : 0), top = std::min(floor + q.range(2.05f, 2.35f), r.hi.y - .3f);
            shop.height = top - sill;
            shop.lowered = q.range(.06f, .24f);
            auto front = shop_opening(x, sill, shop);
            std::erase_if(openings, [&](auto& o) {
                return o.kind == Kind::Window && o.rect.lo.y < top + .1f && o.rect.lo.x < front.rect.hi.x + .1f && o.rect.hi.x > front.rect.lo.x - .1f;
            });
            openings.push_back(front);
        }
    }
    if (!kit.params.window_count) return openings;
    // Windows sharing a sill height form a storey. Sidelights belong to their door.
    std::vector<Opening> fixed, windows;
    for (auto& o : openings) (o.kind == Kind::Window && o.window.width > .36f ? windows : fixed).push_back(o);
    std::stable_sort(windows.begin(), windows.end(), [](auto& a, auto& b) { return a.rect.lo.y < b.rect.lo.y; });
    openings = fixed;
    for (size_t i = 0, row = 0; i < windows.size(); ++row) {
        auto pattern = windows[i];
        size_t last = i;
        while (last < windows.size() && windows[last].rect.lo.y < pattern.rect.lo.y + .5f) ++last;
        i = last;
        Rng q(key.child("rhythm", row));
        auto spans = clear_spans(r.lo.x + .22f, r.hi.x - .22f, fixed, {pattern.rect.lo.y, pattern.rect.hi.y}, .2f);
        std::vector<int> share(spans.size());
        for (int k = 0; k < *kit.params.window_count && !spans.empty(); ++k) {
            size_t widest = 0;
            for (size_t j = 1; j < spans.size(); ++j)
                if ((spans[j].y - spans[j].x) / (share[j] + 1) > (spans[widest].y - spans[widest].x) / (share[widest] + 1)) widest = j;
            ++share[widest];
        }
        for (size_t j = 0; j < spans.size(); ++j)
            for (int k = 0; k < share[j]; ++k) {
                float slot = (spans[j].y - spans[j].x) / share[j], wide = std::min(pattern.window.width, slot - .1f);
                float jog = q.range(-.5f, .5f);
                if (wide < .38f) continue;
                auto spec = pattern.window;
                spec.width = wide;
                if (spec.shutter > 0) spec.shutter = std::min(spec.shutter, (slot - wide) / 2 - spec.casing);
                float x = spans[j].x + slot * (k + .5f) + jog * std::min(.3f, slot - wide - .1f);
                openings.push_back(window_opening(x, pattern.rect.lo.y, spec));
            }
    }
    return openings;
}

void add_wall(const StructureKit& kit, Frame f, Seed key, WallArea area, const WallSpec& s, std::span<const Opening> openings) {
    if (area.pieces.empty()) return;
    auto own = arrange_openings(kit, f, area, {openings.begin(), openings.end()});
    build_wall(kit, f, key, std::move(area), s, own);
}

// --- Roofs --------------------------------------------------------------------------------------------------

namespace {
constexpr float kParapet = .2f; // wall thickness

struct Plane {
    Vec2 g;
    float c;
    float operator()(Vec2 p) const { return dot(g, p) + c; }
    Vec3 normal() const { return normalize(Vec3{-g.x, -g.y, 1}); }
};

bool curved(RoofType t) { return t == RoofType::Arched || t == RoofType::Conical || t == RoofType::Tent; }

// The weather surface of a flat-faced roof is the lower envelope of these planes.
std::vector<Plane> roof_planes(const RoofSpec& s) {
    float hx = s.width / 2, hy = s.depth / 2, rise = std::max(0.f, s.ridge_z - s.eave_z), run = std::min(hx, hy);
    // Climbs inward from the wall at the given outward direction, starting `inset` inside it at height z.
    auto from_wall = [&](Vec2 out, float slope, float z, float inset) {
        float reach = std::abs(out.x) * hx + std::abs(out.y) * hy - inset;
        return Plane{out * -slope, z + slope * reach};
    };
    constexpr Vec2 sides[]{{0, 1}, {0, -1}, {1, 0}, {-1, 0}};
    std::vector<Plane> p;
    auto each = [&](int count, float slope, float z, float inset) {
        for (int i = 0; i < count; ++i) p.push_back(from_wall(sides[i], slope, z, inset));
    };
    switch (s.type) {
    case RoofType::Hip: each(4, rise / run, s.eave_z, 0); break;
    case RoofType::Shed: p.push_back(from_wall({0, 1}, rise / s.depth, s.eave_z, 0)); break;
    case RoofType::Gambrel:
        each(2, .62f * rise / (.38f * hy), s.eave_z, 0);
        each(2, .38f * rise / (.62f * hy), s.eave_z + .62f * rise, .38f * hy);
        break;
    case RoofType::Mansard:
        each(4, .78f * rise / (.28f * run), s.eave_z, 0);
        each(4, .22f * rise / (.72f * run), s.eave_z + .78f * rise, .28f * run);
        break;
    // Drained level decks fall 1% toward the street.
    case RoofType::Flat:
    case RoofType::Parapet: p.push_back(from_wall({0, 1}, .01f, s.eave_z, 0)); break;
    default: each(2, rise / hy, s.eave_z, 0); break;
    }
    return p;
}

size_t lowest(const std::vector<Plane>& planes, Vec2 p) {
    size_t best = 0;
    for (size_t i = 1; i < planes.size(); ++i)
        if (planes[i](p) < planes[best](p)) best = i;
    return best;
}

float curved_height(const RoofSpec& s, float x, float y) {
    float hx = s.width / 2, hy = s.depth / 2, rise = s.ridge_z - s.eave_z, t = std::abs(y) / hy;
    switch (s.type) {
    case RoofType::Arched: return s.eave_z + rise * std::sqrt(std::max(0.f, 1 - t * t));
    case RoofType::Conical: return s.ridge_z - rise * length(Vec2{x / hx, y / hy});
    default: {
        // Poles carry the ridge at the center and both ends, and cloth hangs between them and the eaves.
        float bay = sq(std::sin(kPi * std::min(1.f, std::abs(x) / hx))) * (1 - .6f * std::min(1.f, t));
        return s.ridge_z - rise * t - s.sag * (std::sin(kPi * std::min(t, 1.f)) + .7f * bay);
    }
    }
}

// Plan half extents of the covering, overhangs included.
Vec2 roof_reach(const RoofSpec& s) {
    if (s.type == RoofType::Parapet) return {s.width / 2 - kParapet, s.depth / 2 - kParapet};
    bool gabled = s.type == RoofType::Gable || s.type == RoofType::Gambrel || s.type == RoofType::Shed ||
                  s.type == RoofType::Tent || s.type == RoofType::Arched;
    return {s.width / 2 + (gabled ? s.rake : s.overhang),
            s.depth / 2 + (s.type == RoofType::Arched ? 0 : s.overhang)};
}

Vec3 outward_of(WallSide side) {
    constexpr Vec3 out[]{{0, 1, 0}, {1, 0, 0}, {0, -1, 0}, {-1, 0, 0}};
    return out[size_t(side)];
}

// Origin on the drip edge. The soffit returns `depth` to the wall below the fascia board.
void eave_trim(const StructureKit& kit, Frame f, float len, float depth, const RoofSpec& s) {
    auto t = f.as(kit.parts.trim);
    M paint = kit.mat.trim;
    t.box({0, -s.fascia / 2 - .012f, -.014f}, {len, s.fascia, .028f}, paint, .003f);
    t.box({0, -.004f, -.01f}, {len, .01f, .075f}, kit.mat.flashing);
    if (!s.soffit) return;
    t.box({0, -s.fascia + .012f, -depth / 2 - .02f}, {len, .014f, depth}, paint);
    for (int i = 0; i < int(len / 2.4f); ++i)
        for (float z : {-.018f, 0.f, .018f})
            t.box({-len / 2 + 1.2f + 2.4f * i, -s.fascia + .004f, -depth * .5f + z}, {.38f, .004f, .008f}, kit.mat.dark);
}

void gutter_run(const StructureKit& kit, Frame f, Seed key, float len, const RoofSpec& s) {
    std::vector<Vec2> section; // (out, up)
    if (s.gutter == Gutter::KStyle)
        section = {{.004f, -.012f}, {.004f, -.105f}, {.07f, -.105f}, {.078f, -.085f}, {.103f, -.055f}, {.112f, -.035f},
                   {.112f, -.012f}, {.1f, -.012f}};
    else
        for (int i = 0; i <= 8; ++i) section.push_back({.064f - .06f * std::cos(kPi * i / 8), -.015f - .06f * std::sin(kPi * i / 8)});
    auto g = f.as(kit.parts.drainage);
    M metal = kit.mat.trim;
    int spans = std::max(1, int(std::ceil(len / 1.6f)));
    for (size_t i = 1; i < section.size(); ++i)
        for (int k = 0; k < spans; ++k) {
            Vec2 a = section[i - 1], b = section[i];
            float u = len * (float(k) / spans - .5f), v = u + len / spans;
            g.poly({{u, a.y, a.x}, {v, a.y, a.x}, {v, b.y, b.x}, {u, b.y, b.x}}, metal);
        }
    for (float u : {-len / 2, len / 2}) g.box({u, -.052f, .055f}, {.004f, .08f, .1f}, metal);
    for (float u = -len / 2 + .4f; u < len / 2; u += .76f) g.box({u, -.016f, .055f}, {.022f, .005f, .104f}, kit.mat.flashing);
    // Leaf litter collects behind the front lip.
    Rng r(key);
    for (int i = 0; i < int(len * 6 * kit.wear); ++i) {
        float u = r.range(-len / 2 + .03f, len / 2 - .03f), v = r.range(.02f, .09f), a = r.range(-1.5f, 1.5f);
        float size = r.range(.02f, .06f);
        g.offset(u, -.085f, v).local(Mat4::rotation_y(a)).box({}, {size, .01f, .014f}, mat_id(B::PineDuffLitter));
    }
}

// From a gutter outlet back to the wall and down to a splash block. The wall frame has its origin at grade.
void downspout(const StructureKit& kit, Frame wall, float x, float top, float reach) {
    auto g = wall.as(kit.parts.drainage);
    M metal = kit.mat.trim;
    Vec3 a{x, top - .1f, reach + .055f}, b{x, top - .2f, reach + .055f}, c{x, top - .3f - reach * .6f, .058f};
    if (c.y < .5f) return;
    auto run = [&](Vec3 p, Vec3 q) { g.beam(p, q, .058f, .078f, metal, X, .008f); };
    run(a, b);
    run(b, c);
    run(c, {x, .24f, .058f});
    run({x, .25f, .05f}, {x, .11f, .34f});
    for (float y : {c.y - .25f, c.y * .5f, .5f}) g.box({x, y, .046f}, {.12f, .035f, .09f}, metal, .002f);
    g.as(kit.parts.foundation).box({x, .0f, .52f}, {.3f, .1f, .66f}, kit.mat.concrete, .012f);
}

// Barge board and soffit under a gable overhang, following the slope.
void rake_trim(const StructureKit& kit, Frame site, Vec3 low, Vec3 high, Vec3 outward, float depth, const RoofSpec& s) {
    auto f = site.as(kit.parts.trim);
    Vec3 d = normalize(high - low), up = normalize(Z - d * d.z);
    M paint = kit.mat.trim;
    float board = s.fascia;
    f.beam(low - up * (board / 2 + .01f), high - up * (board / 2 + .01f), .03f, board, paint, up);
    f.beam(low + outward * .016f - up * .045f, high + outward * .016f - up * .045f, .035f, .07f, paint, up);
    f.beam(low - up * .004f, high - up * .004f, .06f, .01f, kit.mat.flashing, up);
    if (!s.soffit) return;
    Vec3 in = outward * (-depth / 2) - up * (board - .02f);
    f.beam(low + in, high + in, depth, .016f, paint, up);
}

// Cover a fold between two facets. `left` and `right` are unit vectors down each facet, square to the fold.
void fold_cap(Frame f, Seed key, Vec3 low, Vec3 high, Vec3 left, Vec3 right,
              const RoofSpec& s, M mat, float rise) {
    bool units = s.covering == Covering::Shingle || s.covering == Covering::Shake || s.covering == Covering::Slate ||
                 s.covering == Covering::BarrelTile;
    if (!units && s.covering != Covering::Corrugated && s.covering != Covering::StandingSeam) return;
    Vec3 d = high - low, along = normalize(d), up = normalize(Z - along * along.z), butt = up * .012f;
    float flap = units ? .14f : .17f, len = length(d);
    int n = std::max(1, int(len / (units ? .19f : 1.8f)));
    for (int i = 0; i < n; ++i) {
        Rng r(key.child("cap", i));
        float tint = r.range(-.45f, .35f) * (units ? 1 : .3f), lap = r.range(.021f, .027f);
        Vec3 p = low + d * (float(i) / n) + up * (rise + lap), q = low + d * (std::min(1.f, (i + 1.12f) / n)) + up * (rise + .012f);
        for (int k : {0, 1}) {
            Vec3 v = (k ? right : left) * flap;
            // Winding follows the side so that every flap faces the sky.
            auto face = [&](Vec3 a, Vec3 b, Vec3 c, Vec3 e, float tone) {
                if (dot(cross(b - a, c - a), up) < 0) f.poly({e, c, b, a}, mat, tone);
                else f.poly({a, b, c, e}, mat, tone);
            };
            face(p, q, q + v, p + v, tint);
            f.poly({p, p + v, p + v - butt, p - butt}, mat, tint - .3f);
            f.poly({p + v, q + v, q + v - butt, p + v - butt}, mat, tint - .3f);
        }
    }
}

void parapet(const StructureKit& kit, Frame site, const RoofSpec& s) {
    float hx = s.width / 2, hy = s.depth / 2, base = s.eave_z - .15f, top = s.ridge_z;
    auto f = site.as(kit.parts.wall), t = site.as(kit.parts.trim);
    for (auto side : kWallSides) {
        Vec3 out = outward_of(side);
        bool front = std::abs(out.y) > .5f;
        float half = front ? hx : hy - kParapet, away = front ? hy : hx;
        auto w = f.facing(out * (away - kParapet / 2), out);
        // The elevation cladding already covers the street face.
        w.box({0, (base + top) / 2, -.008f}, {2 * half, top - base, kParapet - .016f}, kit.mat.plaster);
        auto c = t.facing(out * (away - kParapet / 2), out);
        float reach = front ? hx + .03f : hy - kParapet - .03f;
        int n = std::max(1, int(std::ceil(2 * reach / 1.2f)));
        for (int i = 0; i < n; ++i)
            c.box({(2 * (i + .5f) / n - 1) * reach, top + .025f, 0}, {2 * reach / n - .006f, .05f, kParapet + .06f},
                  kit.mat.concrete, .008f, .3f * gradient_noise(kit.phase + Vec3{i * 1.3f, away, out.x}));
        // Roofing turns up the inner face.
        site.facing(out * (away - kParapet - .012f), -out)
            .box({0, s.eave_z + .1f, 0}, {2 * half - (front ? 2 * kParapet : 0), .24f, .012f}, s.material ? s.material : kit.mat.roof);
    }
    if (!s.downspouts) return;
    auto wall = site.facing({0, hy, 0}, Y);
    for (float e : {-1.f, 1.f}) {
        float x = e * (hx - .7f);
        wall.as(kit.parts.drainage).box({x, s.eave_z + .03f, .08f}, {.22f, .24f, .17f}, kit.mat.flashing, .006f);
        downspout(kit, wall, x, s.eave_z + .06f, .02f);
    }
}

void snow_blanket(const StructureKit& kit, Frame f, const WallArea& area, float rise) {
    if (kit.env.snow_load < .02f) return;
    Rect2D r = area.bounds();
    float depth = .3f * kit.env.snow_load;
    for (float u = r.lo.x; u < r.hi.x; u += .3f)
        for (float v = r.lo.y; v < r.hi.y; v += .3f)
            f.panel(area, rect_polygon({{u, v}, {u + .3f, v + .3f}}), [&](Vec2 p) {
                float edge = std::min({p.x - r.lo.x, r.hi.x - p.x, p.y - r.lo.y, r.hi.y - p.y});
                float drift = .5f + .35f * gradient_noise(f.xf.transform_point(lift(p)) * 1.1f);
                return rise + .012f + depth * drift * smoothstep(-.05f, .3f, edge);
            }, kit.mat.snow, 0, kButtEdge);
}

void curved_roof(const StructureKit& kit, Frame site, const RoofSpec& s, M mat) {
    Vec2 reach = roof_reach(s);
    Vec3 n = kit.phase;
    bool ribs = s.covering == Covering::Corrugated;
    auto roof = site.as(kit.parts.roof);
    if (s.type == RoofType::Conical) {
        // Quilted panels meet at radial seams.
        constexpr int seams = 16;
        float rim = 1 + s.overhang / (s.width / 2), crown = .1f;
        auto point = [&](float a, float t) {
            float x = t * std::cos(a) * s.width / 2, y = t * std::sin(a) * s.depth / 2;
            float seam = std::abs(std::sin(a * seams / 2));
            float z = curved_height(s, x, y) + .02f * t * safe_pow(seam, .6f) + .012f * t * fbm(n + Vec3{x, y, 0} * 1.7f, 3);
            return Vec3{x, y, z};
        };
        auto g = make_grid(seams * 10, 36, mat, roof.part, [&](float u, float v, SurfaceAttrs& a) {
            Vec3 p = point(kTwoPi * u, lerpf(rim, crown, v));
            a.color_jitter = .3f * gradient_noise(n + p * 2.3f);
            return p;
        });
        weld_seam(g, seams * 10);
        roof.add(g);
        auto hem = make_grid(seams * 10, 2, mat, roof.part, [&](float u, float v) {
            return point(kTwoPi * u, rim) - Z * (.12f * (1 - v));
        });
        weld_seam(hem, seams * 10);
        roof.add(hem, -.15f);
        float r = crown * std::min(s.width, s.depth) / 2, z = lerpf(s.ridge_z, s.eave_z, crown);
        const Vec2 ring[]{{r * 1.05f, z - .03f}, {r * 1.2f, z + .01f}, {r * 1.2f, z + .07f}, {r, z + .09f}, {r * .6f, z + .2f}, {0, z + .25f}};
        roof.lathe(ring, kit.mat.timber, 40);
        return;
    }
    bool arch = s.type == RoofType::Arched;
    float pitch = arch ? .18f : .076f, amplitude = arch ? .022f : .009f;
    int nx = std::clamp(int(2 * reach.x / (ribs ? pitch / 8 : .07f)), 8, 2400), ny = arch ? 48 : 72;
    auto point = [&](float u, float v) {
        float x = lerpf(-reach.x, reach.x, u), y, z;
        if (arch) {
            y = -s.depth / 2 * std::cos(kPi * v);
            z = s.eave_z + (s.ridge_z - s.eave_z) * std::sin(kPi * v);
        } else {
            y = lerpf(-reach.y, reach.y, v);
            z = curved_height(s, x, y);
        }
        return Vec3{x, y, z};
    };
    auto surface = make_grid(nx, ny, mat, roof.part, [&](float u, float v, SurfaceAttrs& a) {
        Vec3 p = point(u, v);
        // Push the profile out along the smooth normal.
        float e = 1e-3f, v0 = std::max(0.f, v - e), v1 = std::min(1.f, v + e);
        Vec3 out = normalize(cross(X, point(u, v1) - point(u, v0)));
        if (ribs) p += out * (amplitude * (1 + std::cos(kTwoPi * p.x / pitch)));
        else p += out * (.012f * fbm(n + p * 1.9f, 3) + .004f * gradient_noise(n + p * Vec3{9, 3, 3}));
        a.color_jitter = clampf(.3f * gradient_noise(n + p * Vec3{3, .8f, .8f}) + .25f * gradient_noise(n + Vec3{std::floor(p.x / .76f) * 7.3f, 0, 0}), -1, 1);
        return p;
    });
    roof.add(surface);
    if (arch) return;
    for (float e : {-1.f, 1.f})
        roof.add(make_grid(nx, 2, mat, roof.part, [&](float u, float v) {
            Vec3 p = point(e > 0 ? 1 - u : u, e > 0 ? 1 : 0);
            return p + Vec3{0, e * .01f * (1 - v), (v - 1) * (.11f + .012f * gradient_noise(n + p * 4))};
        }), -.2f);
    float top = s.ridge_z - .03f;
    site.as(kit.parts.frame).rod({-s.width / 2, 0, top - .02f}, {s.width / 2, 0, top - .02f}, .019f, kit.mat.metal);
    for (float x : {-s.width / 2 + .03f, 0.f, s.width / 2 - .03f})
        site.as(kit.parts.frame).rod({x, 0, -.05f}, {x, 0, top}, .021f, kit.mat.metal);
}
} // namespace

RoofSpec RoofSpec::from(const StructureParams& p) {
    RoofSpec s;
    s.type = p.roof_type;
    s.width = p.width;
    s.depth = p.depth;
    s.eave_z = p.eave_height;
    s.ridge_z = p.ridge_height > 0 ? p.ridge_height : p.eave_height + p.roof_run() * std::tan(deg_to_rad(p.roof_pitch_deg));
    s.covering = covering_of(p.roof_material);
    if (s.type == RoofType::Tent) s.overhang = s.rake = .16f;
    if (s.type == RoofType::Conical) s.overhang = .12f;
    if (s.type == RoofType::Arched) s.rake = .05f;
    return s;
}

RoofSurface roof_surface(const RoofSpec& s) {
    float rise = covering_thickness(s.covering);
    Vec2 half{s.width / 2, s.depth / 2};
    if (curved(s.type)) {
        if (s.type == RoofType::Arched) rise = s.covering == Covering::Corrugated ? .044f : .012f;
        auto z = [s, rise](float x, float y) { return curved_height(s, x, y) + rise; };
        auto n = [z](float x, float y) {
            constexpr float e = .01f;
            return normalize(Vec3{z(x - e, y) - z(x + e, y), z(x, y - e) - z(x, y + e), 2 * e});
        };
        if (s.type == RoofType::Conical) half *= .7f;
        return {z, n, {half * -1, half}};
    }
    auto planes = roof_planes(s);
    if (s.type == RoofType::Parapet) half = half - Vec2(kParapet + .05f);
    return {[planes, rise](float x, float y) {
                auto& p = planes[lowest(planes, {x, y})];
                return p({x, y}) + rise / p.normal().z;
            },
            [planes](float x, float y) { return planes[lowest(planes, {x, y})].normal(); }, {half * -1, half}};
}

Frame wall_frame(Frame site, const RoofSpec& s, WallSide side) {
    Vec3 out = outward_of(side);
    return site.facing({out.x * s.width / 2, out.y * s.depth / 2, 0}, out);
}

WallArea roof_wall_area(const RoofSpec& s, WallSide side, float base) {
    Vec3 out = outward_of(side);
    bool end = std::abs(out.x) > .5f;
    float half = (end ? s.depth : s.width) / 2;
    Vec2 origin = plan(out) * (end ? s.width : s.depth) * .5f, along = plan(cross(Z, out));
    auto column = [&](float top) { return WallArea::rectangle({{-half, base}, {half, top}}); };
    if (s.type == RoofType::Parapet) return column(s.ridge_z);
    if (s.type == RoofType::Conical || (curved(s.type) && !end)) return column(s.eave_z - .01f);
    if (s.type == RoofType::Arched) {
        Polygon2D q{{-half, base}, {half, base}};
        for (int i = 0; i <= 32; ++i) {
            float a = kPi * i / 32;
            q.push_back({half * std::cos(a), s.eave_z + (s.ridge_z - s.eave_z) * std::sin(a) - .01f});
        }
        return {{simplified(q)}, {}};
    }
    if (s.type == RoofType::Tent) {
        // Sagging cloth is concave, so the end wall is a row of strips.
        WallArea area;
        constexpr int n = 16;
        for (int i = 0; i < n; ++i) {
            float a = half * (2.f * i / n - 1), b = half * (2.f * (i + 1) / n - 1);
            auto top = [&](float u) { return curved_height(s, origin.x, along.y * u) - .01f; };
            area.pieces.push_back(simplified({{a, base}, {b, base}, {b, top(b)}, {a, top(a)}}));
        }
        std::erase_if(area.pieces, [](auto& q) { return q.empty(); });
        return area;
    }
    Polygon2D q = rect_polygon({{-half, base}, {half, s.ridge_z + 1}});
    // Siding stands up to 4 cm proud of the wall plane, where an eave is already lower.
    for (auto& p : roof_planes(s))
        q = clip_polygon(q, {-dot(p.g, along), 1}, std::min(p(origin), p(origin + plan(out) * .04f)) - .01f);
    q = simplified(q);
    if (q.empty()) return {};
    bool high_side = s.type == RoofType::Shed && side == WallSide::Rear;
    return {{q}, {}, high_side ? (s.ridge_z - s.eave_z) / s.depth : 0};
}

RoofSurface add_roof_envelope(const StructureKit& kit, Frame site, const RoofSpec& s, Seed key) {
    M mat = s.material ? s.material : kit.mat.roof;
    auto result = roof_surface(s);
    if (curved(s.type)) {
        curved_roof(kit, site, s, mat);
        return result;
    }
    auto planes = roof_planes(s);
    auto roof = site.as(kit.parts.roof);
    Vec2 reach = roof_reach(s);
    float rise = covering_thickness(s.covering);
    auto point = [&](Vec2 p, const Plane& plane) { return lift(p, plane(p)); };
    for (size_t i = 0; i < planes.size(); ++i) {
        auto& plane = planes[i];
        Polygon2D q = rect_polygon({reach * -1, reach});
        for (size_t j = 0; j < planes.size() && q.size() > 2; ++j)
            if (j != i) q = clip_polygon(q, plane.g - planes[j].g, planes[j].c - plane.c);
        q = simplified(q);
        if (q.empty()) continue;
        float slope = length(plane.g);
        Vec3 outward = slope > 1e-5f ? lift(plane.g * (-1 / slope)) : Y;
        Vec3 origin = point(q[0], plane), along = cross(Z, outward), n = plane.normal();
        auto f = roof.slope(origin, outward, slope);
        Polygon2D local;
        std::vector<Vec3> under;
        for (Vec2 p : q) {
            Vec2 d = p - q[0];
            local.push_back({dot(d, plan(along)), -dot(d, plan(outward)) * std::sqrt(1 + slope * slope)});
            under.insert(under.begin(), point(p, plane) - n * .024f);
        }
        WallArea area{{simplified(local)}, {}};
        add_cladding(kit, f, area, key.child("slope", i), s.covering, mat);
        if (slope < 1.2f) snow_blanket(kit, f, area, rise);
        // Sheathing seen from below, and the thickness of the deck along its rim.
        site.as(kit.parts.frame).poly(under, kit.mat.board);

        for (size_t k = 0; k < q.size(); ++k) {
            Vec2 a = q[k], b = q[(k + 1) % q.size()], mid = (a + b) * .5f;
            float len = length(b - a);
            if (len < .02f) continue;
            Vec2 out = Vec2{b.y - a.y, a.x - b.x} / len;
            Vec3 pa = point(a, plane), pb = point(b, plane);
            bool rim = std::abs(std::abs(mid.x) - reach.x) < 1e-3f || std::abs(std::abs(mid.y) - reach.y) < 1e-3f;
            if (!rim) {
                size_t other = i;
                float gap = INFINITY;
                for (size_t j = 0; j < planes.size(); ++j)
                    if (j != i && std::abs(planes[j](mid) - plane(mid)) < gap) {
                        gap = std::abs(planes[j](mid) - plane(mid));
                        other = j;
                    }
                if (other < i) continue;
                Vec3 low = pa.z <= pb.z ? pa : pb, high = pa.z <= pb.z ? pb : pa, dir = normalize(high - low);
                auto flap = [&](const Plane& p, float side) {
                    Vec3 v = normalize(cross(p.normal(), dir));
                    return dot(plan(v), out) * side < 0 ? -v : v;
                };
                fold_cap(roof, key.child("fold", 16 * i + k), low, high, flap(plane, -1), flap(planes[other], 1), s, mat, rise);
                continue;
            }
            site.as(kit.parts.frame).poly({pa - n * .024f, pb - n * .024f, pb, pa}, kit.mat.board, -.2f);
            if (s.type == RoofType::Parapet) continue;
            bool level = std::abs(pa.z - pb.z) < .02f * len || slope < .02f;
            float wall = std::abs(out.y) > .5f ? s.depth / 2 : s.width / 2, over = std::abs(dot(mid, out)) - wall;
            if (level) {
                auto e = site.facing(lift(mid, plane(mid)), lift(out));
                if (s.fascia > 0) eave_trim(kit, e, len, over, s);
                else if (over > .05f) {
                    // Open eaves show the rafter tails.
                    float climb = -dot(plane.g, out);
                    int tails = std::max(2, int(std::lround(len / .61f)));
                    for (int j = 0; j < tails; ++j) {
                        float x = len * ((j + .5f) / tails - .5f);
                        e.as(kit.parts.frame).beam({x, -.075f, -.03f}, {x, climb * (over + .12f) - .075f, -over - .12f}, .042f, .085f, kit.mat.timber, Y);
                    }
                }
                bool drains = dot(plane.g, out) < -1e-4f;
                if (s.gutter == Gutter::None || !drains) continue;
                gutter_run(kit, e, key.child("gutter", 16 * i + k), len, s);
                if (s.downspouts)
                    for (float side : {-1.f, 1.f})
                        downspout(kit, site.facing(lift(out * wall), lift(out)), side * (len / 2 - over - .22f), plane(mid) - .02f, over);
            } else if (s.fascia > 0) {
                Vec3 low = pa.z < pb.z ? pa : pb, high = pa.z < pb.z ? pb : pa;
                rake_trim(kit, site, low, high, lift(out), over, s);
                if (s.soffit && s.overhang > .02f && std::abs(low.y) > reach.y - 1e-3f) {
                    // Eave return: close the open end of the boxed eave.
                    Vec3 in = lift(plan(high - low) / length(plan(high - low))) * s.overhang, end = low - lift(out) * .012f;
                    site.as(kit.parts.trim).poly({end - Z * s.fascia, end + in - Z * s.fascia, end + in + Z * (slope * s.overhang), end}, kit.mat.trim);
                }
            }
        }
    }
    if (s.type == RoofType::Parapet) parapet(kit, site, s);
    return result;
}

// --- Roof attachments ---------------------------------------------------------------------------------------

void add_tire(const StructureKit& kit, Frame f, Seed key, float outer, float width) {
    float inner = outer * .61f;
    Vec3 n = Rng(key).unit_sphere() * 23;
    for (bool inside : {false, true}) {
        constexpr int around = 72;
        auto g = make_grid(around, 20, kit.mat.rubber, f.part, [&](float u, float v, SurfaceAttrs& a) {
            float th = u * kTwoPi, ph = (inside ? 1 - v : v) * kTwoPi * .82f + kPi * 1.18f;
            float c = std::cos(ph), s = std::sin(ph);
            float k = safe_pow(safe_pow(std::abs(c), 3.2f) + safe_pow(std::abs(s), 3.2f), -1 / 3.2f);
            float r = (outer + inner) / 2 + c * k * (outer - inner) / 2, z = s * k * width / 2;
            // Worn lugs. Two samples per lug keep the tread visible without a dense mesh.
            if (!inside && c > .72f) r -= .008f * float(int(std::lround(u * around)) % 2);
            if (inside) {
                r += c > 0 ? -.012f : .012f;
                z *= .88f;
            }
            a.color_jitter = .4f * gradient_noise(n + Vec3{r * 9, th * 2, z * 20});
            return Vec3{r * std::cos(th), r * std::sin(th), z + width / 2};
        });
        weld_seam(g, around);
        f.add(g);
    }
}

void add_concrete_block(const StructureKit& kit, Frame f, Seed key) {
    float tint = Rng(key).range(-.7f, .5f);
    M m = kit.mat.concrete;
    for (float s : {-1.f, 1.f}) f.box({0, s * .056f, .095f}, {.39f, .028f, .19f}, m, .005f, tint);
    for (float x : {-.181f, 0.f, .181f}) f.box({x, 0, .0945f}, {.028f, .088f, .189f}, m, .003f, tint - .1f);
}

void add_field_stone(Frame f, Seed key, float radius) {
    Rng r(key);
    Vec3 radii{radius, radius * r.range(.62f, .95f), radius * r.range(.42f, .68f)};
    RockOptions o;
    o.subdivisions = 2;
    o.fracture_planes = r.range_int(8, 15);
    o.fracture_strength = r.range(.24f, .42f);
    o.material = mat_id(r.chance(.7f) ? B::SierraGranite : B::GravelRoad);
    o.part = f.part;
    float tint = r.range(-.95f, .3f);
    f.offset(0, 0, radii.z * .8f).add(geom_ops::make_displaced_rock(key.child("rock"), radii, o), tint);
}

void add_stovepipe(const StructureKit& kit, Frame f, float height, float r) {
    auto g = f.as(kit.parts.chimney);
    M pipe = kit.mat.rust, lead = kit.mat.flashing;
    float neck = .5f * height;
    const Vec2 body[]{{r, -.15f}, {r, neck - .012f}, {r * 1.07f, neck - .012f}, {r * 1.07f, neck + .02f}, {r, neck + .02f}, {r, height}};
    g.lathe(body, pipe, 22);
    const Vec2 boot[]{{r * 2.4f, -.02f}, {r * 2.3f, .015f}, {r * 1.5f, .05f}, {r * 1.08f, .13f}};
    g.lathe(boot, lead, 22);
    g.rod({0, 0, height - .06f}, {0, 0, height - .05f}, r * .96f, kit.mat.dark, 18);
    const Vec2 cap[]{{0, height + .075f}, {r * 1.9f, height + .06f}, {r * 1.9f, height + .068f}, {0, height + .145f}};
    g.lathe(cap, pipe, 22);
    for (int i = 0; i < 3; ++i) {
        Vec3 o = radial(kTwoPi * i / 3) * (r * .96f);
        g.rod(o + Z * (height - .05f), o * 1.25f + Z * (height + .075f), .004f, kit.mat.metal, 6);
    }
}

void add_masonry_chimney(const StructureKit& kit, Frame f, Seed key, Vec2 size, float height, int flues) {
    auto g = f.as(kit.parts.chimney);
    constexpr float sink = .45f;
    float w = size.x, d = size.y, shaft = height - .2f;
    for (int i = 0; i < 4; ++i) {
        Vec3 out = outward_of(kWallSides[i]);
        float half = i % 2 ? d / 2 : w / 2, away = i % 2 ? w / 2 : d / 2;
        auto side = g.facing(out * away - Z * sink, out);
        add_masonry(side, WallArea::rectangle({{-half, 0}, {half, shaft + sink}}), key.child("side", i), kit.mat.brick, kit.mat.mortar);
        // Two corbelled courses under the crown.
        for (int k = 0; k < 2; ++k) {
            float proud = .02f + .02f * k;
            add_masonry(side.offset(0, shaft + sink + .0677f * k, proud),
                        WallArea::rectangle({{-half - proud, 0}, {half + proud, .0677f}}), key.child("corbel", 4 * k + i),
                        kit.mat.brick, kit.mat.mortar);
        }
    }
    for (int k = 0; k < 2; ++k)
        g.box({0, 0, shaft + .0677f * (k + .5f)}, {w + .036f + .04f * k, d + .036f + .04f * k, .066f}, kit.mat.mortar);
    g.box({0, 0, height - .035f}, {w + .13f, d + .13f, .07f}, kit.mat.concrete, .015f);
    // Step flashing hides the cut through the covering.
    g.box({0, 0, .02f}, {w + .035f, d + .035f, .3f}, kit.mat.flashing, .003f);
    for (int i = 0; i < flues; ++i) {
        auto pot = g.offset((i + .5f - flues * .5f) * w / flues, 0, height - .01f);
        pot.add(geom_ops::make_hollow_cylinder(.085f, .11f, .24f, 20, 1, kit.mat.clay, g.part));
        pot.rod({}, {0, 0, .15f}, .086f, kit.mat.dark, 16);
    }
}

void add_water_tank(const StructureKit& kit, Frame f, Seed key, float radius, float height) {
    auto g = f.as(kit.parts.water_tank);
    Rng r(key);
    float tint = r.range(-.4f, .4f), body = height * .8f;
    std::vector<Vec2> profile{{0, 0}, {radius * .96f, .001f}, {radius, .04f}};
    for (int i = 1; i <= 5; ++i) {
        float z = .04f + (body - .06f) * i / 6;
        for (Vec2 p : {Vec2{radius, z - .03f}, Vec2{radius * 1.035f, z - .012f}, Vec2{radius * 1.035f, z + .012f}, Vec2{radius, z + .03f}})
            profile.push_back(p);
    }
    for (int i = 0; i <= 5; ++i) {
        float a = kHalfPi * i / 5 * .82f;
        profile.push_back({radius * std::cos(a), body + (height - body - .05f) * std::sin(a)});
    }
    float neck = profile.back().x, shoulder = profile.back().y;
    for (Vec2 p : {Vec2{neck * 1.08f, shoulder}, Vec2{neck * 1.08f, shoulder + .045f}, Vec2{0, shoulder + .07f}}) profile.push_back(p);
    g.lathe(profile, kit.mat.plastic, 36, tint);
    float a = r.range(0, kTwoPi);
    Vec3 out = radial(a), foot = out * (radius + .12f);
    const Vec3 pipe[]{out * (radius - .02f) + Z * .09f, foot + Z * .09f, foot + Z * -.25f};
    g.pipe(pipe, .016f, kit.mat.metal);
}

void add_mini_split(const StructureKit& kit, Frame f, Seed key) {
    auto g = f.as(kit.parts.hvac);
    Rng r(key);
    M shell = kit.mat.trim, iron = kit.mat.metal, dark = kit.mat.dark;
    float w = r.range(.78f, .9f), h = r.range(.54f, .64f), d = .3f, tint = r.range(-.3f, .2f);
    for (float s : {-1.f, 1.f}) g.box({s * w * .33f, 0, -.035f}, {.09f, d + .16f, .17f}, kit.mat.timber, .006f);
    g.box({0, 0, .05f + h / 2}, {w, d, h}, shell, .012f, tint);
    // Fan grille on the front with rings and a recessed rotor.
    auto fan = g.facing({-w * .12f, d / 2, .05f + h / 2}, Y);
    float rad = h * .41f;
    fan.rod({0, 0, -.004f}, {0, 0, .003f}, rad, dark, 28);
    fan.rod({0, 0, .002f}, {0, 0, .008f}, rad * .2f, iron, 16);
    for (int i = 1; i <= 5; ++i) {
        float k = rad * i / 5;
        fan.offset(0, 0, .012f).add(geom_ops::make_hollow_cylinder(k - .004f, k, .005f, 28, 1, iron, g.part));
    }
    for (int i = 0; i < 6; ++i) {
        Vec3 o = radial(kPi * i / 6) * rad;
        fan.rod(o + Z * .014f, o * -1 + Z * .014f, .0025f, iron, 6);
    }
    for (int i = 0; i < 9; ++i) g.box({w / 2, 0, .13f + i * (h - .16f) / 9}, {.006f, d - .06f, .012f}, dark);
    float x = w / 2 + .02f;
    const Vec3 line[]{{x - .03f, -.08f, .16f}, {x + .07f, -.1f, .13f}, {x + .1f, -.24f, .02f}, {x + .1f, -.42f, -.05f}};
    g.pipe(line, .018f, kit.mat.rubber);
}

void add_evap_cooler(const StructureKit& kit, Frame f, Seed key) {
    auto g = f.as(kit.parts.hvac);
    Rng r(key);
    M shell = kit.mat.metal, dark = kit.mat.dark;
    float w = r.range(.8f, .98f), h = r.range(.78f, .92f), tint = r.range(-.1f, .4f), leg = .2f;
    for (float x : {-1.f, 1.f})
        for (float y : {-1.f, 1.f}) g.box({x * (w / 2 - .04f), y * (w / 2 - .04f), leg / 2 - .12f}, {.04f, .04f, leg + .24f}, kit.mat.metal);
    g.box({0, 0, leg + h / 2}, {w - .03f, w - .03f, h - .02f}, dark);
    for (float z : {leg + .05f, leg + h - .04f}) g.box({0, 0, z}, {w, w, .09f}, shell, .006f, tint);
    for (float x : {-1.f, 1.f})
        for (float y : {-1.f, 1.f}) g.box({x * (w / 2 - .025f), y * (w / 2 - .025f), leg + h / 2}, {.05f, .05f, h}, shell, .003f, tint);
    for (auto side : kWallSides) {
        Vec3 out = outward_of(side);
        auto face = g.facing(out * (w / 2 - .01f) + Z * leg, out);
        for (float y = .13f; y < h - .1f; y += .055f)
            face.offset(0, y, 0).local(Mat4::rotation_x(.7f)).box({}, {w - .1f, .05f, .004f}, shell, 0, tint - .1f);
    }
    g.box({-w / 2 - .16f, 0, leg + h * .4f}, {.34f, .46f, .46f}, shell, .006f, tint - .15f);
    g.box({-w / 2 - .32f, 0, leg * .5f + h * .1f - .1f}, {.44f, .5f, leg + h * .75f}, shell, .006f, tint - .2f);
}

void add_solar_panel(const StructureKit& kit, Frame f, float w, float l) {
    auto g = f.as(kit.parts.solar);
    M rail = kit.mat.metal, cell = kit.mat.solar_cell;
    for (float s : {-1.f, 1.f}) {
        g.box({0, s * l * .28f, .035f}, {w + .02f, .035f, .04f}, rail);
        for (float x : {-.4f, .4f}) g.box({x * w, s * l * .28f, .005f}, {.04f, .07f, .035f}, rail, .002f);
        g.box({s * (w / 2 - .016f), 0, .077f}, {.032f, l, .04f}, rail, .002f);
        g.box({0, s * (l / 2 - .016f), .077f}, {w - .064f, .032f, .04f}, rail, .002f);
    }
    g.box({0, 0, .083f}, {w - .05f, l - .05f, .014f}, cell);
    // White backsheet shows between cells and along the busbars.
    for (int i = 1; i < 6; ++i) g.box({w * (i / 6.f - .5f), 0, .0905f}, {.003f, l - .07f, .001f}, rail);
    for (int i = 1; i < 10; ++i) g.box({0, l * (i / 10.f - .5f), .0905f}, {w - .07f, .003f, .001f}, rail);
}

void add_tv_antenna(const StructureKit& kit, Frame f, Seed key, float height) {
    auto g = f.as(kit.parts.antenna);
    Rng r(key);
    M iron = kit.mat.metal;
    float yaw = r.range(0, kTwoPi), lean = r.range(-.03f, .03f);
    auto mast = g.local(Mat4::rotation_x(lean));
    mast.rod({0, 0, -.12f}, {0, 0, height}, .017f, iron, 10);
    auto boom = mast.offset(0, 0, height - .07f).local(Mat4::rotation_z(yaw));
    int elements = r.range_int(7, 11);
    float span = .11f * elements;
    boom.rod({-span / 2, 0, 0}, {span / 2, 0, 0}, .011f, iron, 8);
    for (int i = 0; i < elements; ++i) {
        float t = float(i) / (elements - 1), half = lerpf(.46f, .19f, t), droop = r.range(-.02f, .02f);
        if (r.chance(.08f)) half *= .45f; // snapped rod
        boom.rod({span * (t - .5f), -half, droop}, {span * (t - .5f), half, -droop}, .0045f, iron, 6);
    }
    for (int i = 0; i < 3; ++i) {
        Vec3 o = radial(kTwoPi * i / 3 + yaw) * (.32f * height);
        mast.rod({0, 0, height * .62f}, o - Z * .02f, .0022f, iron, 5);
    }
    const Vec3 cable[]{{.02f, 0, height - .12f}, {.028f, .01f, height * .5f}, {.024f, .02f, .02f}};
    mast.pipe(cable, .0035f, kit.mat.cord, 6);
}

void add_satellite_dish(const StructureKit& kit, Frame f, Seed key, float radius) {
    auto g = f.as(kit.parts.antenna);
    Rng r(key);
    M iron = kit.mat.metal;
    float yaw = r.range(0, kTwoPi), tilt = r.range(.65f, .95f), post = .34f + radius * .7f, tint = r.range(-.5f, .2f);
    g.rod({0, 0, -.12f}, {0, 0, post}, .022f, iron, 12);
    auto dish = g.offset(0, 0, post).local(Mat4::rotation_z(yaw) * Mat4::rotation_x(tilt)).offset(0, 0, .09f);
    float depth = radius * .24f;
    constexpr int around = 40;
    for (bool back : {false, true}) {
        auto bowl = make_grid(around, 7, kit.mat.trim, g.part, [&](float u, float v) {
            float t = back ? v : 1 - v;
            return radial(kTwoPi * u) * (radius * t) + Z * (depth * t * t - (back ? .006f : 0.f));
        });
        weld_seam(bowl, around);
        drop_degenerate(bowl);
        dish.add(bowl, tint);
    }
    dish.offset(0, 0, depth - .009f).add(geom_ops::make_hollow_cylinder(radius - .004f, radius + .005f, .012f, around, 1, kit.mat.trim, g.part), tint);
    dish.box({0, 0, -.05f}, {.1f, .1f, .1f}, iron, .006f);
    Vec3 feed{0, -radius * .35f, radius * 1.05f}, foot{0, -radius * .92f, depth * .7f};
    dish.rod(foot, feed, .011f, iron, 8);
    dish.rod(feed + Vec3{0, .01f, -.05f}, feed + Vec3{0, 0, .05f}, .03f, kit.mat.trim, 14);
}

void add_repair_tarp(const StructureKit& kit, Frame site, const RoofSurface& roof, Seed key, Vec2 c, Vec2 size, float yaw,
                     bool weighted) {
    auto f = site.as(kit.parts.tarpaulin);
    Rng r(key);
    M cloth = r.chance(.68f) ? kit.mat.tarp_blue : kit.mat.tarp_orange;
    Vec3 n = r.unit_sphere() * 29;
    Vec2 u{std::cos(yaw), std::sin(yaw)}, v{-u.y, u.x};
    float loose = .012f + .05f * kit.env.wind_damage;
    auto drape = [&](float a, float b) {
        Vec2 p = c + u * ((a - .5f) * size.x) + v * ((b - .5f) * size.y);
        float edge = std::min({a * size.x, (1 - a) * size.x, b * size.y, (1 - b) * size.y});
        Vec3 q = n + lift(p);
        // Folds pull toward the tied corners, and free edges flutter.
        float corner = std::min(length(Vec2{std::min(a, 1 - a) * size.x, std::min(b, 1 - b) * size.y}), 1.f);
        float fold = .012f * std::exp(-2.5f * corner) * (1 + std::sin(38 * std::atan2(std::min(b, 1 - b) + .05f, std::min(a, 1 - a) + .05f)));
        float wrinkle = .013f * (1 + fbm(q * 3.1f, 3)) + .005f * (1 + gradient_noise(q * 13));
        float flutter = loose * std::exp(-edge / .09f) * (1 + gradient_noise(q * 5));
        p += Vec2{gradient_noise(q * 2.3f), gradient_noise(q * 2.7f)} * .03f;
        return Vec3{p.x, p.y, roof.z(p.x, p.y)} + roof.n(p.x, p.y) * (.004f + fold + wrinkle + flutter);
    };
    f.add(make_grid(std::clamp(int(size.x / .05f), 8, 120), std::clamp(int(size.y / .05f), 8, 120), cloth, f.part,
                    [&](float a, float b, SurfaceAttrs& t) {
                        Vec3 p = drape(a, b);
                        t.color_jitter = clampf(.35f * gradient_noise(n + p * 2.1f) - .3f * float(a == 0 || a == 1 || b == 0 || b == 1), -1, 1);
                        t.wear = .25f * kit.wear;
                        return p;
                    }));
    const Vec2 grommets[]{{.02f, .02f}, {.5f, .015f}, {.98f, .02f}, {.985f, .5f}, {.98f, .98f}, {.5f, .985f}, {.02f, .98f}, {.015f, .5f}};
    for (int i = 0; i < 8; ++i) {
        Vec2 g = grommets[i];
        Vec3 from = drape(g.x, g.y) + Z * .004f;
        Vec2 away = u * (g.x - .5f) * size.x + v * (g.y - .5f) * size.y;
        if (weighted) {
            Rng w(key.child("pin", i));
            float radius = w.range(.06f, .11f);
            add_field_stone(site.as(kit.parts.ballast).offset(from.x - .07f * away.x / length(away), from.y - .07f * away.y / length(away), from.z),
                            key.child("pin stone", i), radius);
            continue;
        }
        // Elastic cord to the nearest roof edge, hooked under it.
        Vec2 d = away / std::max(1e-4f, length(away));
        float tx = std::abs(d.x) > 1e-4f ? ((d.x > 0 ? roof.bounds.hi.x : roof.bounds.lo.x) - from.x) / d.x : INFINITY;
        float ty = std::abs(d.y) > 1e-4f ? ((d.y > 0 ? roof.bounds.hi.y : roof.bounds.lo.y) - from.y) / d.y : INFINITY;
        Vec2 end = plan(from) + d * clampf(std::min(tx, ty), .06f, .9f);
        Vec2 mid = (plan(from) + end) * .5f;
        const Vec3 cord[]{from, {mid.x, mid.y, roof.z(mid.x, mid.y) + .02f}, {end.x, end.y, roof.z(end.x, end.y) + .012f}};
        f.pipe(cord, .004f, kit.mat.cord, 6);
        f.rod(from - Z * .003f, from + Z * .003f, .013f, kit.mat.metal, 12);
    }
}

namespace {
constexpr float kLooseSlope = .788f; // cosine of 38 degrees

struct RoofLayout {
    const RoofSurface& roof;
    std::vector<Vec3> taken{}; // x, y, radius

    bool free(Vec2 p, float radius) const {
        return std::none_of(taken.begin(), taken.end(), [&](Vec3 t) { return length(p - plan(t)) < t.z + radius; });
    }
    // `edge` is the share of attempts pushed to the rim, where wind lifts first.
    bool claim(Rng& r, float radius, float min_up, Vec2& out, float edge = 0) {
        Vec2 half = (roof.bounds.size() * .5f) - Vec2(radius), c = roof.bounds.center();
        if (std::min(half.x, half.y) < 0) return false;
        for (int attempt = 0; attempt < 40; ++attempt) {
            float u = r.range(-1, 1), v = r.range(-1, 1);
            bool push = r.chance(edge), across = r.chance(.5f);
            if (push) (across ? u : v) = (across ? u : v) < 0 ? -1.f : 1.f;
            Vec2 p = c + Vec2{u * half.x, v * half.y};
            if (roof.n(p.x, p.y).z < min_up || !free(p, radius)) continue;
            taken.push_back(lift(p, radius));
            out = p;
            return true;
        }
        return false;
    }
    // Resting on the covering, turned by `yaw` about the surface normal.
    Mat4 seat(Vec2 p, float yaw, float height = 0) const {
        Vec3 n = roof.n(p.x, p.y), t{std::cos(yaw), std::sin(yaw), 0};
        t = normalize(t - n * dot(t, n));
        return Mat4::from_basis(t, cross(n, t), n, Vec3{p.x, p.y, roof.z(p.x, p.y)} + n * height);
    }
    // Plumb, with its origin on the covering.
    Mat4 plumb(Vec2 p, float yaw) const { return at({p.x, p.y, roof.z(p.x, p.y)}) * Mat4::rotation_z(yaw); }
};

void scrap(const StructureKit& kit, Frame f, Seed key) {
    Rng r(key);
    auto& m = kit.mat;
    float tint = r.range(-.7f, .5f);
    switch (r.range_int(0, 5)) {
    case 0:
    case 1: {
        float w = r.range(.22f, .55f), l = r.range(.35f, .85f), rust = r.range(.2f, .9f);
        f.offset(0, 0, .006f).corrugated_sheet(key.child("offcut"), w, l, m.metal, m.rust, {.curl = .06f, .rust = rust}, tint);
        break;
    }
    case 2:
    case 3: {
        int n = r.range_int(1, 3);
        for (int i = 0; i < n; ++i) {
            float l = r.range(.4f, 1.15f), a = r.range(-.35f, .35f), w = r.range(.035f, .075f), y = (i - n * .5f) * .11f;
            Vec3 half{std::cos(a) * l / 2, std::sin(a) * l / 2, 0}, mid{0, y, .016f + .004f * i};
            f.weathered_timber(key.child("plank", i), mid - half, mid + half, {.011f, w}, r.chance(.5f) ? m.timber : m.board);
        }
        break;
    }
    case 4: {
        float l = r.range(.4f, 1.f), bend = r.range(-.12f, .12f);
        const Vec3 pipe[]{{-l / 2, 0, .02f}, {0, bend, .024f}, {l / 2, -bend * .4f, .02f}};
        float bore = r.range(.01f, .02f);
        f.pipe(pipe, bore, r.chance(.6f) ? m.rust : m.metal, 10, tint);
        break;
    }
    default: {
        // Crushed plastic jug
        Vec3 n = r.unit_sphere() * 17;
        float size = r.range(.07f, .13f);
        auto jug = make_grid(22, 14, r.chance(.5f) ? m.trim : m.plastic, f.part, [&](float u, float v) {
            Vec3 d = radial(kTwoPi * u) * std::sin(kPi * v) - Z * std::cos(kPi * v);
            d *= size * (1 + .5f * gradient_noise(n + d * 1.9f));
            return Vec3{d.x * 1.4f, d.y, .55f * d.z + .5f * size};
        });
        weld_seam(jug, 22);
        drop_degenerate(jug);
        f.add(jug, tint);
        break;
    }
    }
}
} // namespace

RoofClutterCount scatter_roof_clutter(const StructureKit& kit, Frame site, const RoofSurface& roof, Seed key) {
    auto& p = kit.params;
    RoofClutterCount count;
    RoofLayout layout{roof};
    Vec2 size = roof.bounds.size();
    float area = std::max(0.f, size.x) * std::max(0.f, size.y);
    if (area <= 0) return count;
    float peak = -INFINITY;
    for (int i = 0; i <= 12; ++i)
        for (int j = 0; j <= 12; ++j)
            peak = std::max(peak, roof.z(lerpf(roof.bounds.lo.x, roof.bounds.hi.x, i / 12.f), lerpf(roof.bounds.lo.y, roof.bounds.hi.y, j / 12.f)));
    auto carries = [&](const char* tag, float chance) { return Rng(key.child(tag)).chance(chance); };
    auto amount = [&](float density, float per_m2, int most) {
        return density > 0 ? std::clamp(int(std::lround(density * per_m2 * area)), 1, most) : 0;
    };
    Vec2 at_xy;

    if (carries("chimney?", p.roof_chimney)) {
        Rng r(key.child("chimney"));
        auto covering = covering_of(p.roof_material);
        bool stove = covering == Covering::Corrugated || covering == Covering::Cloth || covering == Covering::Membrane;
        if (layout.claim(r, stove ? .16f : .5f, 0, at_xy)) {
            float clear = peak - roof.z(at_xy.x, at_xy.y) + r.range(.55f, .85f);
            auto f = site.local(layout.plumb(at_xy, 0));
            if (stove) add_stovepipe(kit, f, clear, r.range(.05f, .068f));
            else {
                int flues = r.range_int(1, 2);
                add_masonry_chimney(kit, f, key.child("stack"), {.42f + .24f * flues, .62f}, clear + .25f, flues);
            }
            ++count.chimneys;
        }
    }
    if (carries("tank?", p.roof_water_tank)) {
        Rng r(key.child("tank"));
        float radius = std::min(r.range(.42f, .62f), .3f * std::min(size.x, size.y)), height = radius * r.range(1.9f, 2.4f);
        if (radius > .15f && layout.claim(r, radius * 1.25f, .88f, at_xy)) {
            // A braced stand keeps the tank level on a pitched roof.
            float reach = radius * .8f, top = -INFINITY;
            for (float x : {-reach, reach})
                for (float y : {-reach, reach}) top = std::max(top, roof.z(at_xy.x + x, at_xy.y + y));
            top += .14f;
            auto stand = site.as(kit.parts.frame);
            for (float x : {-reach, reach})
                for (float y : {-reach, reach}) {
                    Vec2 q = at_xy + Vec2{x, y};
                    stand.beam(lift(q, roof.z(q.x, q.y) - .03f), lift(q, top), .07f, .07f, kit.mat.timber, X);
                }
            for (int i = 0; i < 6; ++i)
                stand.box({at_xy.x, at_xy.y + reach * 1.15f * (i / 2.5f - 1), top + .015f}, {2.35f * reach, reach * .4f, .03f}, kit.mat.board,
                          .003f, .3f * gradient_noise(kit.phase + X * (i * 1.7f)));
            add_water_tank(kit, site.offset(at_xy.x, at_xy.y, top + .03f), key.child("vessel"), radius, height);
            ++count.water_tanks;
        }
    }
    if (carries("hvac?", p.roof_hvac)) {
        int n = std::clamp(int(std::lround(p.roof_hvac * area / 55)), 1, 10);
        for (int i = 0; i < n; ++i) {
            Rng r(key.child("hvac", i));
            if (!layout.claim(r, .68f, .88f, at_xy)) break;
            float yaw = kHalfPi * r.range_int(0, 3);
            auto f = site.local(layout.plumb(at_xy, yaw)).offset(0, 0, .1f);
            if (r.chance(.6f)) add_mini_split(kit, f, key.child("unit", i));
            else add_evap_cooler(kit, f, key.child("unit", i));
            ++count.hvac_units;
        }
    }
    if (carries("solar?", p.roof_solar)) {
        // One array on one slope, in rows that follow the ridge.
        Rng r(key.child("solar"));
        constexpr float w = 1.05f, l = 1.73f;
        int want = std::clamp(int(std::lround(p.roof_solar * .3f * area / (w * l))), 1, 60);
        float side = r.chance(.5f) ? 1.f : -1.f;
        Vec2 c = roof.bounds.center() + Vec2{0, side * .25f * size.y};
        Vec3 n = roof.n(c.x, c.y);
        bool level = n.z > .985f;
        if (level) c = roof.bounds.center();
        float run = l * n.z + .02f;
        int rows = std::max(1, int((level ? size.y : size.y / 2) / (level ? 1.4f * l : run)));
        int cols = std::max(1, int((size.x - .3f) / w));
        rows = std::min(rows, std::max(1, int(std::ceil(std::sqrt(want * .4f)))));
        cols = std::min(cols, int(std::ceil(float(want) / rows)));
        float shift = r.range(-.5f, .5f) * std::max(0.f, size.x - .3f - cols * w);
        for (int i = 0; i < rows * cols && count.solar_panels < want; ++i) {
            Vec2 q = c + Vec2{(i % cols + .5f - .5f * cols) * w + shift, (i / cols + .5f - .5f * rows) * (level ? 1.4f * l : run)};
            if (!roof.bounds.contains(q, -.35f) || !layout.free(q, .55f) || dot(roof.n(q.x, q.y), n) < .995f) continue;
            Mat4 seat = level ? layout.plumb(q, 0) * at({0, 0, .28f}) * Mat4::rotation_x(-.21f) : layout.seat(q, 0, .06f);
            if (level)
                for (float x : {-.4f, .4f})
                    for (float y : {-.6f, .6f})
                        site.as(kit.parts.solar).rod({q.x + x, q.y + y, roof.z(q.x, q.y) - .01f}, {q.x + x, q.y + y, roof.z(q.x, q.y) + .3f - .21f * y}, .014f, kit.mat.metal, 8);
            add_solar_panel(kit, site.local(seat), w - .02f, l - .03f);
            for (float y : {-.45f, .45f}) layout.taken.push_back({q.x, q.y + y, .58f});
            ++count.solar_panels;
        }
    }
    if (carries("antenna?", p.roof_antenna)) {
        Rng r(key.child("antenna"));
        if (layout.claim(r, .3f, .5f, at_xy, .4f)) {
            auto f = site.local(layout.plumb(at_xy, 0));
            if (r.chance(.5f)) add_satellite_dish(kit, f, key.child("aerial"), r.range(.3f, .45f));
            else add_tv_antenna(kit, f, key.child("aerial"), peak - roof.z(at_xy.x, at_xy.y) + r.range(1.1f, 1.9f));
            ++count.antennas;
        }
    }
    if (carries("tarp?", p.roof_tarp_patch)) {
        Rng r(key.child("tarp"));
        float reach = lerpf(.34f, .62f, p.roof_tarp_patch) * r.range(.85f, 1.15f);
        Vec2 sheet{clampf(size.x * reach, .5f, 6), clampf(size.y * reach, .5f, 4.5f)};
        for (int attempt = 0; attempt < 30; ++attempt) {
            Vec2 room = size - sheet;
            float u = r.range(-.5f, .5f), v = r.range(-.5f, .5f), yaw = r.range(-.16f, .16f);
            Vec2 c = roof.bounds.center() + Vec2{u * std::max(0.f, room.x), v * std::max(0.f, room.y)};
            bool open = std::none_of(layout.taken.begin(), layout.taken.end(), [&](Vec3 t) {
                return Rect2D{c - sheet * .5f, c + sheet * .5f}.contains(plan(t), t.z);
            });
            if (open) {
                add_repair_tarp(kit, site, roof, key.child("sheet"), c, sheet, yaw, p.roof_weights > 0);
                ++count.tarps;
                break;
            }
            sheet *= .94f;
        }
    }
    auto ballast = site.as(kit.parts.ballast);
    for (int i = 0, n = amount(p.roof_weights, .85f, 70); i < n; ++i) {
        Seed id = key.child("weight", i);
        Rng r(id);
        float kind = r.uniform(), yaw = r.range(0, kTwoPi);
        if (kind < .24f) {
            float outer = r.range(.27f, .34f);
            if (!layout.claim(r, outer, kLooseSlope, at_xy, .3f)) continue;
            add_tire(kit, ballast.local(layout.seat(at_xy, yaw)), id.child("tire"), outer, r.range(.155f, .205f));
            ++count.tires;
        } else if (kind < .5f) {
            if (!layout.claim(r, .22f, kLooseSlope, at_xy, .5f)) continue;
            Mat4 seat = layout.seat(at_xy, yaw);
            if (r.chance(.4f)) seat = seat * at({0, .095f, .07f}) * Mat4::rotation_x(kHalfPi); // on its side
            add_concrete_block(kit, ballast.local(seat), id.child("block"));
            ++count.blocks;
        } else {
            float radius = r.range(.07f, .16f);
            if (!layout.claim(r, radius, kLooseSlope, at_xy, .55f)) continue;
            add_field_stone(ballast.local(layout.seat(at_xy, yaw, -.01f)), id.child("stone"), radius);
            ++count.stones;
        }
    }
    auto loose = site.as(kit.parts.debris);
    for (int i = 0, n = amount(p.roof_debris, .7f, 70); i < n; ++i) {
        Seed id = key.child("debris", i);
        Rng r(id);
        float yaw = r.range(0, kTwoPi);
        if (!layout.claim(r, .26f, kLooseSlope, at_xy, .2f)) continue;
        scrap(kit, loose.local(layout.seat(at_xy, yaw)), id.child("item"));
        ++count.debris;
    }
    return count;
}

// --- Street front, extensions and belongings ----------------------------------------------------------------

std::string_view letter_strokes(char c) {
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
    case '6': return "36160501103041423303";
    case '7': return "064610";
    case '8': return "13040516364544331302011030414233 1333";
    case '9': return "10304145361605041343";
    case '-': return "1333";
    case '.': return "2021";
    case '\'': return "2625";
    case '&': return "40042536150230 3042";
    case '$': return "453616050413334241301001 2521";
    default: return "";
    }
}

void add_lettering(const StructureKit& kit, Frame f, Seed key, std::string_view text, Vec2 size, M ink) {
    if (text.empty()) return;
    // Set as if drawn on the finished house, whose plan may still be turned over.
    float sense = kit.facade.handed ? -1.f : 1.f;
    constexpr float advance = 5.7f, weight = .92f;
    float columns = advance * text.size() - 1.7f, k = std::min(size.x / columns, size.y / 6);
    float stretch = std::min(1.3f, size.x / (columns * k));
    Rng r(key);
    for (size_t i = 0; i < text.size(); ++i) {
        char c = text[i] >= 'a' && text[i] <= 'z' ? char(text[i] - 32) : text[i];
        float drop = r.range(-.16f, .16f), swell = r.range(.95f, 1.05f), lean = r.range(-.03f, .03f);
        auto grid = [&](std::string_view s, size_t at) {
            Vec2 g{float(s[at] - '0'), float(s[at + 1] - '0')};
            float x = (i * advance + g.x * swell + lean * g.y - columns / 2) * k * stretch;
            return Vec2{sense * x, ((g.y - 3) * swell + drop) * k};
        };
        auto pen = letter_strokes(c);
        Vec2 last;
        bool down = false;
        for (size_t at = 0; at + 1 < pen.size();) {
            if (pen[at] == ' ') {
                down = false;
                ++at;
                continue;
            }
            Vec2 now = grid(pen, at);
            if (down && length(now - last) > 1e-5f) {
                Vec2 along = (now - last) / length(now - last), wide = Vec2{-along.y, along.x} * (weight * k / 2), cap = along * (weight * k * .42f);
                f.poly({lift(last - cap - wide), lift(now + cap - wide), lift(now + cap + wide), lift(last - cap + wide)}, ink);
            }
            last = now;
            down = true;
            at += 2;
        }
    }
}

void add_sign_board(StructureKit& kit, Frame f, Seed key, std::string_view text, Vec2 size) {
    PartId part = kit.asset.register_part("Painted sign", "building.sign");
    Rng r(key);
    M ground = kit.facade.sign ? kit.facade.sign : kit.mat.trim, ink = kit.facade.ink ? kit.facade.ink : kit.mat.dark;
    float wear = 1 - kit.facade.condition, fade = r.range(-.2f, .2f), lean = r.range(-.012f, .012f) * (1 + wear);
    auto g = f.as(part).local(Mat4::rotation_z(lean));
    auto coat = kit.materials.get(ground).reflectance;
    std::vector<Vec4> color;
    Vec3 n = r.unit_sphere() * 23;
    auto face = make_grid(std::clamp(int(size.x / .05f), 4, 90), std::clamp(int(size.y / .05f), 4, 24), ground, part, [&](float u, float v) {
        Vec3 q{(u - .5f) * size.x, (v - .5f) * size.y, 0};
        float rim = std::min({u, 1 - u}) * size.x, run = fbm(n + q * Vec3{14, 1.6f, 1}, 3);
        float loss = smoothstep(.25f, .6f, fbm(n + q * 7, 4) + .55f * wear + .4f * std::exp(-std::min(rim, std::min(v, 1 - v) * size.y) / .03f) - .35f);
        Vec4 paint{coat.to_linear_srgb() * (1 + fade), coat.nir_850nm()};
        color.push_back((paint * (1 - loss) + Vec4{.17f, .1f, .06f, .24f} * loss) * (1 - .25f * wear * saturate(.5f + run)));
        return q + Z * .014f;
    });
    face.vertex_albedo = std::move(color);
    kit.add_painted(g, std::move(face));
    g.box({0, 0, 0}, {size.x, size.y, .024f}, kit.mat.board);
    for (float s : {-1.f, 1.f}) {
        g.box({s * size.x / 2, 0, .004f}, {.028f, size.y + .028f, .04f}, kit.mat.timber, .003f);
        g.box({0, s * size.y / 2, .004f}, {size.x, .028f, .04f}, kit.mat.timber, .003f);
    }
    add_lettering(kit, g.offset(0, 0, .0165f), key.child("lettering"), text, {size.x * .88f, size.y * .56f}, ink);
}

namespace {
// Whether the wall on the +X (high) or -X side of the plan as drawn is a party wall.
bool facade_side(const StructureKit& kit, bool high) { return high != kit.facade.handed ? kit.params.party_left : kit.params.party_right; }

SheetMix sheet_mix(const StructureKit& kit) {
    static const std::vector<std::pair<std::string, float>> salvage{{"zinc", 4}, {"rust", 3}, {"oxide", 1}, {"blue", 1}, {"green", 1}, {"cream", 1}};
    return SheetMix(kit.params.panel_mix.empty() ? salvage : kit.params.panel_mix);
}

const SheetFinish& metal_sheet(const StructureKit& kit, Rng& r) {
    auto mix = sheet_mix(kit);
    for (int i = 0; i < 8; ++i)
        if (auto& f = mix.pick(r); f.stock == SheetFinish::Corrugated) return f;
    return sheet_finishes()[0];
}

// Tarpaulin, shade net or canvas over a pitch, some of it bleached.
M shade_cloth(StructureKit& kit, Rng& r) {
    constexpr Vec4 cloths[]{{.018f, .082f, .27f, .36f}, {.03f, .1f, .27f, .36f}, {.12f, .19f, .29f, .4f}, {.42f, .125f, .02f, .55f}, {.03f, .13f, .07f, .3f},
                            {.5f, .5f, .47f, .56f}, {.36f, .28f, .17f, .5f}, {.27f, .27f, .26f, .4f}, {.34f, .05f, .04f, .45f}};
    int i = r.range_int(0, int(std::size(cloths)) - 1);
    Vec3 rgb{cloths[i].x, cloths[i].y, cloths[i].z};
    return kit.materials.cloth("structure/shade_" + std::to_string(i), rgb, cloths[i].w, rgb * .2f, cloths[i].w * .22f);
}

// Post with a poured foot that reaches below grade. `f` has Y up.
void sunk_post(const StructureKit& kit, Frame f, Seed key, float x, float z, float top, bool steel) {
    auto g = f.as(kit.parts.frame);
    if (steel) g.rod({x, -.5f, z}, {x, top, z}, .026f, kit.mat.metal, 10);
    else g.weathered_timber(key, {x, -.5f, z}, {x, top, z}, {.04f, .04f}, kit.mat.timber, Rng(key).chance(.45f), .012f);
}

void cloth_awning(StructureKit& kit, Frame f, Seed key, float w, float depth, float top) {
    Rng r(key);
    M cloth = shade_cloth(kit, r);
    int posts = w > 2.6f ? 3 : 2;
    std::vector<float> heights;
    for (int i = 0; i < posts; ++i) heights.push_back(std::max(1.75f, top - r.range(.12f, .5f)));
    float sag = r.range(.08f, .2f), phase = r.range(0, 6);
    Vec3 n = r.unit_sphere() * 17;
    auto edge = [&](float u) {
        float t = u * (posts - 1);
        int i = std::min(posts - 2, int(t));
        return lerpf(heights[i], heights[i + 1], t - i);
    };
    auto g = f.as(kit.parts.tarpaulin);
    g.add(make_grid(std::max(12, int(w / .09f)), std::max(8, int(depth / .09f)), cloth, g.part, [&](float u, float v, SurfaceAttrs& a) {
        // Belly between the supports, with folds that run to the tied corners.
        float span = u * (posts - 1), bay = span - std::floor(std::min(span, posts - 1.001f));
        float y = lerpf(top, edge(u), v) - sag * 4 * bay * (1 - bay) * (.35f + .65f * v) - .5f * sag * 4 * v * (1 - v);
        Vec3 p{(u - .5f) * w, y + .012f * std::sin(19 * v + 5 * u + phase) * (1 - v * .4f), v * depth};
        a.color_jitter = .3f * gradient_noise(n + p * 3);
        return p + Vec3{0, .02f, .02f} * gradient_noise(n + p * 4.f);
    }));
    for (int i = 0; i < posts; ++i) {
        float x = (float(i) / (posts - 1) - .5f) * w, lean = r.range(-.08f, .08f), out = r.range(.35f, .7f);
        f.as(kit.parts.frame).weathered_timber(key.child("pole", i), {x + lean, -.5f, depth + .02f}, {x, heights[i] + r.range(.03f, .16f), depth},
                                               {.026f, .026f}, kit.mat.timber, true, .02f);
        f.as(kit.parts.frame).rod({x, heights[i], depth}, {x + lean, -.05f, depth + out}, .004f, kit.mat.cord, 5);
    }
    f.as(kit.parts.frame).rod({-w / 2, top + .015f, .015f}, {w / 2, top + .015f, .015f}, .02f, kit.mat.timber, 8);
}

// Garments pegged along a line that sags between two points of an upright frame (Z up).
void hang_washing(StructureKit& kit, Frame f, Seed key, Vec3 a, Vec3 b) {
    Rng r(key);
    float len = length(b - a), dip = .05f * len;
    auto on = [&](float t) { return lerp(a, b, t) - Z * (dip * 4 * t * (1 - t)); };
    std::vector<Vec3> cord;
    for (int i = 0; i <= 10; ++i) cord.push_back(on(i / 10.f));
    f.pipe(cord, .003f, kit.mat.cord, 5);
    constexpr Vec3 dyes[]{{.5f, .5f, .48f}, {.05f, .08f, .22f}, {.36f, .05f, .05f}, {.4f, .3f, .08f}, {.08f, .2f, .16f}, {.3f, .16f, .28f}, {.035f, .035f, .04f}, {.3f, .38f, .48f}};
    Vec3 along = normalize(b - a), across = normalize(cross(Z, along));
    for (float x = r.range(.08f, .3f); x < len - .3f;) {
        float w = r.range(.28f, .85f), h = r.range(.4f, .95f), flutter = r.range(-.12f, .12f), phase = r.range(0, 6);
        int dye = r.range_int(0, 7);
        bool shirt = w < .6f && r.chance(.55f);
        w = std::min(w, len - x - .06f);
        M cloth = kit.materials.cloth("structure/washing_" + std::to_string(dye), dyes[dye], .5f, dyes[dye] * .25f, .15f);
        f.add(make_grid(10, 8, cloth, f.part, [&](float u, float v) {
            float at_line = (x + u * w) / len, narrow = shirt && v > .3f ? .74f : 1.f;
            Vec3 p = on(x / len + (at_line - x / len - .5f * w / len) * narrow + .5f * w / len);
            return p - Z * (h * v) + across * (v * flutter + .022f * v * std::sin(11 * u + phase));
        }));
        x += w + r.range(.03f, .3f);
    }
}
} // namespace

void add_awning(StructureKit& kit, Frame f, Seed key, AwningKind kind, float w, float depth, float top) {
    Rng r(key);
    auto roof = f.as(kit.parts.roof), frame = f.as(kit.parts.frame);
    switch (kind) {
    case AwningKind::None: return;
    case AwningKind::CorrugatedVeranda: {
        float low = std::max(1.8f, top - depth * r.range(.1f, .22f)), rise = (top - low) / depth;
        Vec3 up = normalize(Vec3{0, rise, -1}), n = cross(X, up);
        float len = depth * std::sqrt(1 + rise * rise) + .12f;
        int sheets = std::max(1, int(std::lround(w / .74f)));
        auto& main = metal_sheet(kit, r);
        bool matched = r.chance(.3f + .6f * kit.facade.wealth);
        for (int i = 0; i < sheets; ++i) {
            auto& finish = matched ? main : metal_sheet(kit, r);
            float jog = r.range(-.05f, .05f) * (1.3f - kit.facade.wealth), lap = .006f * (i % 2);
            Vec3 c = Vec3{((i + .5f) / sheets - .5f) * w, (top + low) / 2 + .06f + lap, depth / 2 + .03f + jog};
            roof.local(Mat4::from_basis(X, up, n, c))
                .corrugated_sheet(key.child("sheet", i), w / sheets + .07f, len, kit.materials.sheet(finish), kit.mat.rust,
                                  {.curl = .012f, .rust = saturate(finish.rust + .5f * (kit.wear - .5f)), .samples_per_wave = 6});
        }
        for (float t : {.03f, .5f, .95f}) {
            Vec3 c{0, lerpf(top, low, t) + .015f, t * depth};
            frame.beam(c - X * (w / 2), c + X * (w / 2), .045f, .06f, kit.mat.timber, Y);
        }
        bool steel = kit.facade.wealth > .6f;
        for (int i = 0, n_posts = std::max(2, int(std::lround(w / 2.3f)) + 1); i < n_posts; ++i)
            sunk_post(kit, f, key.child("post", i), (float(i) / (n_posts - 1) - .5f) * (w - .1f), depth * .95f, low + .02f, steel);
        return;
    }
    case AwningKind::TarpPoles: cloth_awning(kit, f, key, w, depth, top); return;
    case AwningKind::StripedCanvas: {
        constexpr Vec3 stripes[]{{.36f, .04f, .035f}, {.04f, .16f, .08f}, {.04f, .1f, .28f}, {.42f, .24f, .03f}, {.28f, .1f, .04f}};
        Vec3 dye = stripes[Rng(kit.facade.key.child("canvas")).range_int(0, 4)] * lerpf(.8f, 1.1f, kit.facade.condition), pale{.5f, .48f, .42f};
        M canvas = kit.materials.cloth("structure/awning_canvas", pale, .55f, pale * .22f, .16f);
        float low = std::max(1.9f, top - depth * r.range(.32f, .5f)), band = r.range(.1f, .19f), hem = .19f;
        int cells = std::max(2, int(std::lround(w / band)));
        std::vector<Vec4> color;
        // Each stripe owns its vertices, so the dye stops at the seam.
        for (int i = 0; i < cells; ++i) {
            Vec4 ink = i % 2 ? Vec4{pale, .55f} : Vec4{dye, .2f + .6f * dye.x};
            auto strip = make_grid(4, 14, canvas, kit.parts.roof, [&](float u, float v) {
                float x = ((i + u) / cells - .5f) * w, slope = std::min(1.f, v * 14 / 11), fall = std::max(0.f, v * 14 / 11 - 1) * 11 / 3;
                float scallop = hem * (.72f + .28f * std::sqrt(std::max(0.f, 1 - sq(2 * u - 1))));
                float y = lerpf(top, low, slope) - fall * scallop - .02f * std::sin(kPi * slope);
                float soil = saturate(.5f + .8f * fbm(kit.phase + Vec3{x * 2, slope * 2, 0}, 3)) * (1.1f - kit.facade.condition);
                color.push_back(ink * (1 - .45f * soil));
                return Vec3{x, y, .03f + slope * depth};
            });
            strip.vertex_albedo = std::move(color);
            color.clear();
            kit.add_painted(roof, std::move(strip));
        }
        for (float s : {-1.f, 1.f}) {
            frame.rod({s * w * .48f, top - .02f, .02f}, {s * w * .48f, low - .02f, depth}, .012f, kit.mat.metal, 8);
            frame.rod({s * w * .48f, low - .2f, .02f}, {s * w * .48f, low - .02f, depth}, .012f, kit.mat.metal, 8);
        }
        frame.rod({-w * .48f, low - .02f, depth}, {w * .48f, low - .02f, depth}, .012f, kit.mat.metal, 8);
        return;
    }
    case AwningKind::ConcreteCanopy: {
        float thick = r.range(.09f, .13f), tone = r.range(-.4f, .2f);
        roof.box({0, top - thick / 2, depth / 2 - .08f}, {w, thick, depth + .16f}, kit.mat.concrete, .012f, tone);
        roof.box({0, top - thick / 2 + .02f, depth - .03f}, {w + .03f, thick + .09f, .07f}, kit.mat.concrete, .01f, tone - .2f);
        if (depth > 1.3f)
            for (float s : {-1.f, 1.f}) sunk_post(kit, f, key.child("post", int(s + 1)), s * (w / 2 - .12f), depth - .14f, top - thick, true);
        else
            for (float s : {-1.f, 1.f}) roof.beam({s * w * .4f, top - .5f, -.02f}, {s * w * .4f, top - thick, depth * .72f}, .1f, .1f, kit.mat.concrete, Y);
        return;
    }
    }
}

void add_lean_to(StructureKit& kit, Frame wall, Seed key, const LeanToSpec& s) {
    Rng r(key);
    auto covering = covering_of(kit.params.wall_material);
    // Built from what was at hand, never from what the house is made of.
    M skin = 0;
    Covering clad = Covering::Corrugated;
    float pick = r.uniform() + .5f * (kit.facade.wealth - .4f);
    if (pick < .55f && covering != Covering::Corrugated) skin = kit.materials.sheet(metal_sheet(kit, r));
    else if (pick < .72f && covering != Covering::BoardBatten) {
        skin = kit.materials.sheet(sheet_finishes()[r.chance(.5f) ? 10 : 11]);
        clad = Covering::BoardBatten;
    } else if (covering != Covering::Block) {
        skin = kit.materials.finish(B::WeatheredConcrete, "structure/lean_to_block", {.24f, .232f, .212f}, .27f, .92f);
        clad = Covering::Block;
    } else {
        skin = kit.materials.sheet(metal_sheet(kit, r));
    }
    float fall = s.depth * r.range(.1f, .2f);
    RoofSpec roof{.type = RoofType::Shed, .width = s.length, .depth = s.depth, .eave_z = std::max(1.7f, s.top - fall), .ridge_z = s.top,
                  .overhang = .16f, .rake = .1f, .fascia = 0, .soffit = false, .gutter = Gutter::None,
                  .material = kit.materials.sheet(metal_sheet(kit, r)), .covering = Covering::Corrugated};
    // Upright frame with the low eave facing away from the house.
    const Mat4 stand = wall.xf * Mat4::from_basis(-X, Z, Y, {0, 0, s.depth / 2});
    auto open = [&](const char* name, PartId part) {
        auto g = kit.group(name, part);
        g.xf = stand;
        return g;
    };
    auto cover = open("Lean-to roof", kit.parts.roof), walls = open("Lean-to walls", kit.parts.wall), foot = open("Lean-to footing", kit.parts.foundation);
    add_roof_envelope(kit, cover, roof, key.child("roof"));
    constexpr float base = .1f;
    const DoorSpec leaf{.width = std::min(.8f, s.depth - .5f), .height = std::min(1.82f, roof.eave_z - base - .1f), .leaf = DoorLeaf::Plank,
                        .recess = .02f, .casing = .05f, .header = Header::None, .stoop_drop = base};
    // The upright frame reads its X backwards, so its right-hand end is the wall's left.
    WallSide street_end = s.street_left ? WallSide::Right : WallSide::Left, entry = s.street_left || s.street_right ? street_end : WallSide::Front;
    for (auto side : {WallSide::Front, WallSide::Left, WallSide::Right}) {
        auto f = wall_frame(walls, roof, side);
        bool end = side != WallSide::Front;
        float half = (end ? s.depth : s.length) / 2;
        std::vector<Opening> holes;
        if (side == entry && half > .55f) holes.push_back(door_opening(end ? 0 : -half + .8f, base, leaf));
        if (!end && s.length > 2.4f && r.chance(.7f))
            holes.push_back(window_opening(.2f * s.length, 1.05f, {.width = .55f, .height = .5f, .sash = Sash::Fixed, .columns = 1, .rows = 1,
                                                                  .recess = .03f, .casing = .05f, .cover = WindowCover::None}));
        auto area = roof_wall_area(roof, side, base);
        kit.keep_private(f, holes);
        build_wall(kit, f, key.child("wall", int(side)), area, {.material = skin, .covering = clad, .thickness = .07f}, holes);
        auto b = wall_frame(foot, roof, side);
        b.box({0, (base - .9f) / 2, -.075f}, {2 * half + (end ? 0 : .02f), base + .9f, .17f}, kit.mat.concrete);
    }
    for (float sx : {-1.f, 1.f})
        open("Lean-to posts", kit.parts.frame).weathered_timber(key.child("post", int(sx + 1)), {sx * s.length / 2, s.depth / 2, -.5f}, {sx * s.length / 2, s.depth / 2, roof.eave_z}, {.04f, .04f}, kit.mat.timber);
}

void add_exterior_stair(StructureKit& kit, Frame wall, Seed key, StairKind kind, float from, float rise, float width) {
    if (kind == StairKind::None || rise < .5f) return;
    auto g = kit.group("Exterior stairs", kit.parts.stairs);
    g.xf = wall.xf;
    Rng r(key);
    float gap = .04f, mid = gap + width / 2;
    if (kind == StairKind::Ladder) {
        float foot = r.range(.65f, .9f);
        for (float s : {-1.f, 1.f})
            g.weathered_timber(key.child("rail", int(s + 1)), {from + .5f + s * .2f, -.06f, foot}, {from + .5f + s * .17f, rise + .75f, .02f}, {.026f, .026f}, kit.mat.timber, true, .012f);
        for (float y = .22f; y < rise + .6f; y += .29f) {
            float z = lerpf(foot, .02f, (y + .06f) / (rise + .81f)), tilt = r.range(-.012f, .012f);
            g.rod({from + .29f, y - tilt, z + .01f}, {from + .71f, y + tilt, z + .01f}, .015f, kit.mat.timber, 8);
        }
        return;
    }
    int n = std::max(3, int(std::ceil(rise / .19f)));
    float step = rise / n;
    constexpr float going = .235f, landing = .95f;
    float top_x = from + going * (n - 1), end = top_x + landing;
    M iron = kit.facade.condition < .4f ? kit.mat.rust : kit.mat.metal;
    bool concrete = kind == StairKind::ExteriorConcrete;
    if (concrete) {
        // A solid flight on a buried footing. The landing is a slab on a pier.
        for (int i = 0; i + 1 < n; ++i) {
            float top = step * (i + 1), x = from + going * i, low = std::max(-.5f, top - step - .32f - .6f * going * float(i > 6));
            if (i <= 6) low = -.5f;
            g.box({x + going / 2 + .01f, (top + low) / 2, mid}, {going + .02f, top - low, width}, kit.mat.concrete, .008f, .35f * gradient_noise(kit.phase + X * (i * .8f)));
        }
        g.box({top_x + landing / 2, rise - .07f, mid}, {landing, .14f, width}, kit.mat.concrete, .008f);
        g.box({end - .14f, (rise - .64f) / 2, gap + width - .12f}, {.2f, rise - .14f + .5f, .2f}, kit.mat.concrete, .008f);
        if (n > 8) g.box({from + going * 7.4f, (step * 7 - .7f) / 2, mid}, {.22f, step * 7 + .5f, width - .04f}, kit.mat.concrete, .008f);
    } else {
        Vec3 low{from - .05f, -.2f, 0}, high{top_x + .02f, rise - .1f, 0};
        for (float z : {gap + .03f, gap + width - .03f}) g.beam(low + Z * z, high + Z * z, .045f, .23f, kit.mat.timber, Y);
        for (int i = 0; i + 1 < n; ++i) {
            float tone = r.range(-.6f, .5f), warp = r.range(-.006f, .006f);
            g.offset(from + going * (i + .5f), step * (i + 1) - .02f, mid).local(Mat4::rotation_x(warp)).box({}, {going + .03f, .036f, width}, kit.mat.board, .004f, tone);
        }
        for (int i = 0; i < 7; ++i) {
            float tone = r.range(-.6f, .5f);
            g.box({top_x + landing * (i + .5f) / 7, rise - .02f, mid}, {landing / 7 - .008f, .036f, width}, kit.mat.board, .003f, tone);
        }
        for (float x : {top_x + .05f, end - .05f}) sunk_post(kit, g, key.child("post", int(x * 100)), x, gap + width - .05f, rise - .04f, false);
        sunk_post(kit, g, key.child("wall post"), end - .05f, gap + .05f, rise - .04f, false);
        g.beam({top_x, rise - .09f, gap + width - .05f}, {end, rise - .09f, gap + width - .05f}, .05f, .1f, kit.mat.timber, Y);
    }
    // Rail on the open side, returned across the end of the landing.
    float z = gap + width - .035f;
    auto rail = [&](Vec3 a, Vec3 b) {
        if (concrete) g.rod(a, b, .018f, iron, 8);
        else g.beam(a, b, .05f, .06f, kit.mat.timber, Y);
    };
    for (float up : {.45f, .9f}) {
        rail({from + .1f, step + up, z}, {top_x, rise + up, z});
        rail({top_x, rise + up, z}, {end - .03f, rise + up, z});
        rail({end - .03f, rise + up, z}, {end - .03f, rise + up, gap + .03f});
    }
    for (int i = 0; i < n; i += 3) {
        float x = from + .1f + going * i, y = std::min(rise, step * (i + 1));
        if (x < top_x - .1f) rail({x, y - .06f, z}, {x, y + .9f, z});
    }
    for (float x : {top_x, end - .03f}) rail({x, rise - .06f, z}, {x, rise + .92f, z});
}

void add_roof_terrace(StructureKit& kit, const Rect2D& deck, float z, float parapet, Seed key) {
    PartId goods = kit.asset.register_part("Belongings", "object.household");
    auto g = kit.group("Roof terrace", goods), frame = kit.group("Column starters", kit.parts.frame);
    Vec2 size = deck.size();
    if (std::min(size.x, size.y) < 1) return;
    Rng r(key);
    // Bars left standing for a storey still to be paid for.
    int stubs = std::max(2, int(std::lround(size.x / 3.6f)) + 1);
    for (int i = 0; i < stubs; ++i)
        for (float side : {0.f, 1.f}) {
            Rng q(key.child("starter", 2 * i + int(side)));
            Vec2 c{lerpf(deck.lo.x + .12f, deck.hi.x - .12f, float(i) / (stubs - 1)), lerpf(deck.lo.y + .12f, deck.hi.y - .12f, side)};
            float foot = std::max(z, parapet) - .05f, stub = foot + q.range(.05f, .4f);
            if (q.chance(.2f)) continue;
            frame.box({c.x, c.y, (z + stub) / 2 - .02f}, {.24f, .24f, stub - z + .04f}, kit.mat.concrete, .01f, q.range(-.3f, .3f));
            for (float x : {-.075f, .075f})
                for (float y : {-.075f, .075f}) {
                    float top = stub + q.range(.35f, .85f), bx = q.range(-.07f, .07f), by = q.range(-.07f, .07f);
                    const Vec3 bar[]{{c.x + x, c.y + y, stub - .1f}, {c.x + x, c.y + y, (stub + top) / 2}, {c.x + x + bx, c.y + y + by, top}};
                    frame.pipe(bar, .0075f, kit.mat.rust, 6);
                }
        }
    // Tank on a block plinth in one corner, washing across the middle, and what is left of the last delivery.
    float sx = r.chance(.5f) ? 1.f : -1.f, sy = r.chance(.65f) ? -1.f : 1.f;
    Vec2 c = deck.center(), corner = c + Vec2{sx * (size.x / 2 - .95f), sy * (size.y / 2 - .95f)};
    bool own_tank = kit.params.roof_water_tank > 0;
    if (!own_tank && std::min(size.x, size.y) > 2.2f && r.chance(.75f)) {
        float radius = r.range(.42f, .58f), tall = radius * r.range(1.9f, 2.4f);
        auto plinth = kit.group("Tank plinth", kit.parts.foundation);
        plinth.box({corner.x, corner.y, z + .19f}, {2 * radius + .2f, 2 * radius + .2f, .42f}, kit.mat.concrete, .01f);
        add_water_tank(kit, kit.group("Roof tank", kit.parts.water_tank).offset(corner.x, corner.y, z + .4f), key.child("tank"), radius, tall);
    }
    if (size.x > 2.4f && r.chance(.8f)) {
        float y = c.y - sy * size.y * r.range(.08f, .25f), a = c.x - sx * size.x * .42f, b = c.x + sx * size.x * r.range(.1f, .3f), h = r.range(1.55f, 1.8f);
        for (float x : {a, b}) g.rod({x, y, z - .02f}, {x, y, z + h + .05f}, .02f, kit.mat.metal, 8);
        hang_washing(kit, g, key.child("washing"), {a, y, z + h}, {b, y, z + h});
    }
    for (int i = 0, n = r.range_int(4, 14); i < n; ++i) {
        float turn = r.range(-.12f, .12f);
        add_concrete_block(kit, g.offset(c.x - sx * (size.x / 2 - .5f) + sx * .42f * (i % 2), c.y + sy * (size.y / 2 - .45f), z + .19f * (i / 2 % 4)).local(Mat4::rotation_z(turn)), key.child("spare", i));
        if (i >= 7) break;
    }
}

void add_yard_goods(StructureKit& kit, Seed key, float amount, std::span<const Rect2D> keep_clear) {
    amount = saturate(amount);
    if (amount <= 0) return;
    PartId part = kit.asset.register_part("Belongings", "object.household");
    auto yard = kit.group("Belongings", part);
    Rect2D h = kit.house;
    std::vector<Rect2D> blocked(keep_clear.begin(), keep_clear.end());
    for (auto& x : kit.fixtures) {
        if (x.kind == StructureKit::Fixture::Kind::Window || x.at.z > 1.6f) continue;
        // Feet need the ground before every door and counter.
        Vec2 out = plan(x.outward), along{-out.y, out.x}, c = plan(x.at);
        float half = x.size.x / 2 + (x.kind == StructureKit::Fixture::Kind::Door ? .28f : .05f), reach = 1.7f;
        Vec2 a = c - along * half - out * .1f, b = c + along * half + out * reach;
        blocked.push_back({{std::min(a.x, b.x), std::min(a.y, b.y)}, {std::max(a.x, b.x), std::max(a.y, b.y)}});
    }
    auto plastic = [&](int i) {
        constexpr Vec3 dyes[]{{.03f, .09f, .23f}, {.45f, .29f, .035f}, {.36f, .035f, .03f}, {.05f, .2f, .09f}, {.5f, .5f, .47f}, {.035f, .035f, .036f}, {.36f, .1f, .2f}};
        return kit.materials.paint("structure/plastic_" + std::to_string(i % 7), dyes[i % 7], .3f + .4f * dyes[i % 7].x, .45f);
    };
    auto thing = [&](int kind, Frame f, Seed id) {
        // Origin at grade with Y pointing away from the wall, which is .3 m behind.
        Rng r(id);
        M board = kit.mat.board, timber = kit.mat.timber, iron = kit.mat.metal;
        switch (kind) {
        case 0: { // drum, upright
            float radius = .285f, tall = .88f, tone = r.range(-.4f, .4f);
            std::vector<Vec2> drum{{0, 0}, {radius * .94f, .001f}, {radius, .02f}};
            for (float z : {.29f, .58f})
                for (Vec2 q : {Vec2{radius, z - .022f}, Vec2{radius + .011f, z - .008f}, Vec2{radius + .011f, z + .008f}, Vec2{radius, z + .022f}}) drum.push_back(q);
            for (Vec2 q : {Vec2{radius * 1.03f, tall - .012f}, Vec2{radius * 1.03f, tall + .004f}, Vec2{radius * .95f, tall + .004f}, Vec2{radius * .95f, tall - .1f}, Vec2{0, tall - .1f}}) drum.push_back(q);
            int look = r.range_int(0, 3);
            f.lathe(drum, look == 0 ? kit.mat.rust : plastic(look == 1 ? 0 : look == 2 ? 5 : 3), 32, tone);
            break;
        }
        case 1: // jerrycans
            for (int i = 0, n = r.range_int(2, 5); i < n; ++i) {
                float yaw = r.range(-.7f, .7f), tone = r.range(-.4f, .4f), out = r.range(-.05f, .22f);
                auto g = f.offset((i - n / 2) * .24f, out, 0).local(Mat4::rotation_z(yaw));
                M hue = plastic(r.chance(.75f) ? 1 : 4);
                g.box({0, 0, .16f}, {.17f, .3f, .32f}, hue, .028f, tone);
                g.box({0, .02f, .345f}, {.03f, .17f, .025f}, hue, .009f, tone);
                for (float y : {-.055f, .1f}) g.box({0, y, .327f}, {.03f, .025f, .04f}, hue, .006f, tone);
                g.rod({0, -.105f, .31f}, {0, -.112f, .36f}, .026f, kit.mat.dark, 12);
            }
            break;
        case 2: { // plank bench on blocks
            float half = r.range(.45f, .7f), tone = r.range(-.5f, .5f);
            for (float s : {-1.f, 1.f}) add_concrete_block(kit, f.offset(s * (half - .15f), 0, -.01f).local(Mat4::rotation_z(kHalfPi + .08f * s)), id.child("leg", int(s + 1)));
            for (float y : {-.075f, .075f}) f.box({0, y, .205f}, {2 * half, .14f, .032f}, board, .004f, tone + y);
            break;
        }
        case 3: // stacked firewood
            for (int row = 0; row < 5; ++row)
                for (int i = 0; i < 9 - row; ++i) {
                    float radius = r.range(.032f, .055f), x = (i - (8 - row) / 2.f) * .105f, tone = r.range(-.8f, .6f), end = r.range(-.05f, .05f);
                    f.rod({x, -.22f + end, .05f + .09f * row}, {x, .2f + end, .05f + .09f * row}, radius, timber, 7, tone, .92f);
                }
            break;
        case 4: // plants in tins and buckets
            for (int i = 0, n = r.range_int(2, 5); i < n; ++i) {
                float size = r.range(.09f, .17f), x = (i - (n - 1) / 2.f) * .34f, y = r.range(-.08f, .12f), tall = r.range(.25f, .65f);
                const Vec2 pot[]{{0, 0}, {size * .8f, .001f}, {size, size * 1.7f}, {size * .9f, size * 1.7f}, {size * .88f, size * 1.45f}, {0, size * 1.45f}};
                auto g = f.offset(x, y, 0);
                g.lathe(pot, r.chance(.4f) ? kit.mat.clay : plastic(r.range_int(0, 6)), 16);
                PartId leaf = kit.asset.register_part("Potted plants", "vegetation.foliage");
                CurveSet stems;
                stems.name = "Potted plants";
                stems.material = mat_id(B::LiveGrass);
                stems.part = leaf;
                for (int k = 0; k < 46; ++k) {
                    Vec2 d = r.disk();
                    float up = tall * r.range(.45f, 1), w = r.range(.004f, .011f), tone = r.range(-.6f, .6f);
                    Vec3 b = g.xf.transform_point({d.x * size * .4f, d.y * size * .4f, size * 1.4f});
                    Vec3 out = g.xf.transform_vector({d.x, d.y, 0}) * (tall * .55f);
                    stems.add_strand({b, b + out * .4f + Z * (up * .7f), b + out + Z * (up * .82f)}, {w * .5f, w, .0005f}, tone);
                }
                kit.asset.curves.push_back(std::move(stems));
            }
            break;
        case 5: { // plastic chair
            M hue = plastic(r.range_int(0, 6));
            float yaw = r.range(-.8f, .8f), tone = r.range(-.4f, .3f);
            auto g = f.offset(0, .12f, 0).local(Mat4::rotation_z(yaw));
            g.box({0, 0, .42f}, {.44f, .42f, .022f}, hue, .008f, tone);
            for (float x : {-.19f, .19f})
                for (float y : {-.18f, .18f}) g.beam({x * 1.12f, y * 1.15f, -.01f}, {x, y, .42f}, .045f, .03f, hue, Y, .004f, tone);
            for (float x : {-.21f, .21f}) {
                g.beam({x, -.19f, .4f}, {x, -.26f, .84f}, .04f, .03f, hue, Y, .004f, tone);
                g.beam({x, .17f, .4f}, {x, .17f, .63f}, .035f, .03f, hue, Y, .004f, tone);
                g.beam({x, -.22f, .63f}, {x, .2f, .63f}, .05f, .025f, hue, Z, .005f, tone);
            }
            for (int i = 0; i < 6; ++i) g.beam({-.17f + .068f * i, -.195f, .43f}, {-.17f + .068f * i, -.255f, .8f}, .045f, .014f, hue, Y, .003f, tone);
            g.box({0, -.262f, .83f}, {.44f, .03f, .07f}, hue, .008f, tone);
            break;
        }
        case 6: // tyres
            for (int i = 0, n = r.range_int(1, 4); i < n; ++i) {
                float jog = r.range(-.03f, .03f);
                add_tire(kit, f.offset(jog, jog, .18f * i - .005f), id.child("tire", i));
            }
            break;
        case 7: // sheets and scantlings leaning on the wall
            for (int i = 0, n = r.range_int(2, 5); i < n; ++i) {
                float x = (i - n / 2.f) * .16f, top = r.range(1.2f, 2), drift = r.range(-.15f, .15f), foot = r.range(.05f, .2f);
                f.weathered_timber(id.child("lean", i), {x, foot, -.02f}, {x + drift, -.26f, top}, {.022f, .034f}, i % 2 ? board : timber, i == 2);
            }
            f.facing({.45f, .1f, .55f}, Y).local(Mat4::rotation_x(-.3f)).corrugated_sheet(id.child("sheet"), .72f, 1.2f, kit.materials.sheet(metal_sheet(kit, r)), kit.mat.rust, {.rust = .3f, .samples_per_wave = 6});
            break;
        case 8: { // basin and buckets
            for (int i = 0, n = r.range_int(2, 4); i < n; ++i) {
                float radius = i ? r.range(.12f, .16f) : r.range(.22f, .3f), tall = i ? radius * 1.9f : radius * .55f, y = r.range(-.05f, .15f);
                const Vec2 tub[]{{0, 0}, {radius * .78f, .001f}, {radius, tall}, {radius * 1.05f, tall}, {radius * .95f, tall - .006f}, {radius * .74f, .014f}, {0, .014f}};
                f.offset((i - .8f) * .4f, y, 0).lathe(tub, plastic(r.range_int(0, 6)), 24);
            }
            break;
        }
        case 9: // crates
            for (int i = 0, n = r.range_int(2, 6); i < n; ++i) {
                float yaw = r.range(-.1f, .1f), tone = r.range(-.4f, .4f);
                auto g = f.offset(.46f * (i % 2) - .23f, 0, .27f * (i / 2)).local(Mat4::rotation_z(yaw));
                M hue = r.chance(.5f) ? plastic(r.range_int(0, 3)) : board;
                for (float y : {-.15f, .15f})
                    for (float z : {.05f, .14f, .23f}) g.box({0, y, z}, {.42f, .014f, .065f}, hue, .002f, tone);
                for (float x : {-.205f, .205f})
                    for (float z : {.05f, .14f, .23f}) g.box({x, 0, z}, {.014f, .3f, .065f}, hue, .002f, tone);
                g.box({0, 0, .012f}, {.41f, .29f, .014f}, hue, 0, tone);
            }
            break;
        case 10: // blocks kept for the next wall
            for (int i = 0, n = r.range_int(5, 16); i < n; ++i) {
                float yaw = r.range(-.09f, .09f);
                add_concrete_block(kit, f.offset(.42f * (i % 3) - .42f, .05f * (i / 3 % 2), .19f * (i / 3)).local(Mat4::rotation_z(yaw)), id.child("block", i));
            }
            break;
        case 11: { // hearth with a pot
            for (int i = 0; i < 3; ++i) add_field_stone(f.offset(.2f * std::cos(2.1f * i), .12f + .2f * std::sin(2.1f * i), 0), id.child("stone", i), .1f);
            const Vec2 pot[]{{0, .12f}, {.1f, .125f}, {.17f, .2f}, {.18f, .29f}, {.165f, .37f}, {.18f, .385f}, {.15f, .38f}, {0, .37f}};
            f.offset(0, .12f, 0).lathe(pot, r.chance(.5f) ? iron : kit.mat.rubber, 24);
            for (int i = 0; i < 4; ++i) {
                float a = 1.05f + 2.1f * i, tone = r.range(-.9f, 0);
                f.rod({.08f * std::cos(a), .12f + .08f * std::sin(a), .05f}, {.42f * std::cos(a), .12f + .42f * std::sin(a), .03f}, .02f, timber, 7, tone);
            }
            break;
        }
        case 12: { // washing between two poles
            float half = r.range(.85f, 1.25f), tall = r.range(1.5f, 1.8f);
            for (float s : {-1.f, 1.f}) f.weathered_timber(id.child("pole", int(s + 1)), {s * half, .12f, -.45f}, {s * (half + .04f), .12f, tall + .06f}, {.022f, .022f}, timber, true);
            hang_washing(kit, f, id.child("line"), {-half, .12f, tall}, {half, .12f, tall});
            break;
        }
        case 13: { // gas bottle and stove table
            M shell = kit.materials.paint("structure/gas_bottle", {.33f, .05f, .03f}, .32f, .5f);
            const Vec2 bottle[]{{0, .02f}, {.13f, .02f}, {.15f, .07f}, {.15f, .42f}, {.1f, .52f}, {.035f, .55f}, {.03f, .61f}, {0, .61f}};
            f.offset(-.35f, 0, 0).lathe(bottle, shell, 22);
            f.box({.2f, 0, .7f}, {.72f, .46f, .035f}, board, .004f);
            for (float x : {-.1f, .5f})
                for (float y : {-.19f, .19f}) f.box({x, y, .34f}, {.045f, .045f, .72f}, timber, .003f);
            const Vec2 pan[]{{0, .72f}, {.12f, .722f}, {.14f, .82f}, {.13f, .82f}, {.115f, .735f}, {0, .735f}};
            f.offset(.12f, .02f, 0).lathe(pan, iron, 20);
            break;
        }
        case 14: { // handcart tipped on its nose
            auto g = f.offset(0, .25f, .02f).local(Mat4::rotation_z(r.range(-.4f, .4f)));
            for (float s : {-1.f, 1.f}) {
                g.beam({s * .24f, -.4f, .5f}, {s * .16f, .62f, .24f}, .045f, .045f, timber, Z);
                g.rod({s * .25f, -.12f, 0}, {s * .25f, -.12f, .44f}, .014f, iron, 8);
                g.poly({{s * .3f, -.18f, .62f}, {s * .22f, -.12f, .4f}, {s * .2f, .4f, .33f}, {s * .28f, .5f, .55f}}, kit.mat.metal);
                g.poly({{s * .28f, .5f, .55f}, {s * .2f, .4f, .33f}, {s * .22f, -.12f, .4f}, {s * .3f, -.18f, .62f}}, kit.mat.metal);
            }
            g.box({0, .14f, .37f}, {.44f, .54f, .012f}, kit.mat.metal);
            g.box({0, -.15f, .5f}, {.5f, .012f, .24f}, kit.mat.metal);
            g.box({0, .46f, .45f}, {.48f, .012f, .22f}, kit.mat.metal);
            g.rod({-.035f, .66f, .17f}, {.035f, .66f, .17f}, .19f, kit.mat.rubber, 24);
            break;
        }
        default: { // sacks
            M sack = kit.materials.cloth("structure/woven_sack", {.42f, .39f, .32f}, .5f, {.05f, .045f, .035f}, .07f);
            for (int i = 0, n = r.range_int(2, 6); i < n; ++i) {
                float yaw = r.range(-.25f, .25f), tone = r.range(-.4f, .3f), fat = r.range(.9f, 1.1f);
                Vec3 c{.62f * (i % 2) - .31f, 0, .085f + .15f * (i / 2)};
                auto bag = make_grid(20, 8, sack, f.part, [&](float u, float v) {
                    float a = kTwoPi * u, b = kPi * (v - .5f), flat = safe_pow(std::cos(b), .55f);
                    auto round = [](float x) { return std::copysign(safe_pow(std::abs(x), .6f), x); };
                    return Vec3{.32f * fat * flat * round(std::cos(a)), .2f * flat * round(std::sin(a)), .085f * round(std::sin(b))};
                });
                drop_degenerate(bag);
                f.offset(c.x, c.y, c.z).local(Mat4::rotation_z(yaw)).add(bag, tone);
            }
        }
        }
    };
    // Half length along the wall and reach away from it.
    constexpr Vec2 extents[]{{.33f, .35f}, {.6f, .42f}, {.75f, .22f}, {.55f, .28f}, {.8f, .3f}, {.36f, .5f}, {.36f, .36f}, {.95f, .3f},
                             {.75f, .36f}, {.5f, .24f}, {.68f, .22f}, {.5f, .55f}, {1.35f, .25f}, {.62f, .28f}, {.4f, .9f}, {.68f, .28f}};
    Rng r(key);
    std::vector<int> deck(std::size(extents));
    std::iota(deck.begin(), deck.end(), 0);
    for (size_t i = deck.size() - 1; i > 0; --i) std::swap(deck[i], deck[r.range_int(0, int(i))]);
    bool party_high = facade_side(kit, true), party_low = facade_side(kit, false);
    int wanted = 1 + int(std::lround(amount * 8)), placed = 0;
    for (int i = 0; i < 4 * wanted + 8 && placed < wanted; ++i) {
        int kind = deck[size_t(placed + i / 5) % deck.size()];
        Vec2 e = extents[kind];
        float pick = r.uniform(), t = r.uniform();
        WallSide side = pick < .52f ? WallSide::Front : pick < .68f ? WallSide::Right : pick < .84f ? WallSide::Left : WallSide::Rear;
        if ((side == WallSide::Right && party_high) || (side == WallSide::Left && party_low)) continue;
        Vec2 out = plan(outward_of(side)), along{-out.y, out.x}, half = h.size() * .5f;
        float room = std::abs(dot(half, Vec2{std::abs(along.x), std::abs(along.y)})) - e.x;
        if (room < 0) continue;
        float away = std::abs(out.x) * half.x + std::abs(out.y) * half.y + .36f + std::max(0.f, e.y - .3f) * .3f;
        Vec2 c = h.center() + along * lerpf(-room, room, t) + out * away;
        Vec2 box{std::abs(along.x) * e.x + std::abs(out.x) * e.y, std::abs(along.y) * e.x + std::abs(out.y) * e.y};
        Rect2D spot{c - box, c + box};
        if (std::any_of(blocked.begin(), blocked.end(), [&](auto& b) { return spot.lo.x < b.hi.x && spot.hi.x > b.lo.x && spot.lo.y < b.hi.y && spot.hi.y > b.lo.y; })) continue;
        blocked.push_back({spot.lo - Vec2(.06f), spot.hi + Vec2(.06f)});
        thing(kind, yard.local(Mat4::from_basis(lift(Vec2{out.y, -out.x}), lift(out), Z, lift(c))), key.child("item", placed));
        ++placed;
    }
}

namespace {
// A broken-edged blot, built of strips a third of a brick course high.
WallArea ragged_patch(Rng& r, Vec2 center, Vec2 size, float rough) {
    Vec3 n = r.unit_sphere() * 29;
    int rows = std::max(6, int(std::lround(size.y / .0226f)));
    auto edge = [&](int i, float side) {
        float t = 2.f * i / rows - 1, y = center.y + .5f * size.y * t;
        float reach = std::sqrt(std::max(0.f, 1 - std::pow(std::abs(t), 3.5f))), drift = .3f * gradient_noise(n + Vec3{0, y * 2.2f, 5});
        float torn = 1 + rough * (1.1f * gradient_noise(n + Vec3{side * 7, y * 5, 0}) + .5f * gradient_noise(n + Vec3{side * 7, y * 21, 3}) - .25f);
        float x = side * reach * std::clamp(torn, .3f, 1.f) + drift * reach;
        return Vec2{center.x + .5f * size.x * std::clamp(x, -1.f, 1.f), y};
    };
    WallArea out;
    for (int i = 0; i < rows; ++i) {
        Vec2 a = edge(i, -1), b = edge(i, 1), c = edge(i + 1, 1), d = edge(i + 1, -1);
        if (b.x - a.x + c.x - d.x > .01f) out.pieces.push_back({a, b, c, d});
    }
    return out;
}
} // namespace

void dress_facade(StructureKit& kit, const Dressing& d) {
    auto& p = kit.params;
    auto& look = kit.facade;
    using Kind = StructureKit::Fixture::Kind;
    Rng r(look.key.child("dressing"));
    const Rect2D h = kit.house;
    const float eave = d.eave > 0 ? d.eave : p.eave_height;
    const float front_eave = d.front_eave > 0 ? d.front_eave : eave;
    std::vector<Rect2D> clear = d.keep_clear;
    const bool party_high = facade_side(kit, true), party_low = facade_side(kit, false);

    std::optional<StructureKit::Fixture> entry;
    std::vector<StructureKit::Fixture> street; // openings of the ground floor that face it
    for (auto& x : kit.fixtures)
        if (x.outward.y > .9f && x.at.z < 1.9f) {
            street.push_back(x);
            if (x.kind == Kind::Door && (!entry || x.at.z < entry->at.z - .05f)) entry = x;
        }
    auto shop = std::find_if(street.begin(), street.end(), [](auto& x) { return x.kind == Kind::Shop; });
    const float front = d.front > 0 ? d.front : entry ? entry->at.y : h.hi.y;
    auto elevation = [&](const char* name, PartId part) { return kit.group(name, part).facing({h.center().x, front, 0}, Y); };
    // The wall frame looks at the street, so its X runs against the asset's.
    auto u_of = [&](float x) { return h.center().x - x; };
    const float half = h.size().x / 2;
    float ledge = 0; // underside of whatever already hangs over the openings

    auto clamp_span = [&](Vec2& s) {
        s.x = std::max(s.x, -half + .02f);
        s.y = std::min(s.y, half - .02f);
    };
    if (p.awning_kind && *p.awning_kind != AwningKind::None) {
        auto kind = *p.awning_kind;
        std::vector<Vec3> bays; // from, to, top of the openings
        for (auto& x : street) {
            bool wanted = d.sheltered ? x.kind == Kind::Window : x.kind != Kind::Window;
            if (!wanted || std::abs(x.at.y - front) > .5f) continue;
            float u = u_of(x.at.x), w = x.size.x / 2 + .28f;
            bays.push_back({u - w, u + w, x.at.z + x.size.y});
        }
        bool joined = kind == AwningKind::CorrugatedVeranda || kind == AwningKind::TarpPoles;
        if (joined && bays.size() > 1) {
            Vec3 all = bays[0];
            for (auto& b : bays) all = {std::min(all.x, b.x), std::max(all.y, b.y), std::max(all.z, b.z)};
            bays = {all};
        }
        for (size_t i = 0; i < bays.size() && i < 4; ++i) {
            Vec2 span{bays[i].x, bays[i].y};
            if (joined) {
                float grow = r.range(.1f, .9f), shift = r.range(-.35f, .35f), least = kind == AwningKind::TarpPoles ? 1.9f : 2.2f;
                span.x -= grow - shift + std::max(0.f, least - (span.y - span.x)) / 2;
                span.y += grow + shift + std::max(0.f, least - (span.y - span.x)) / 2;
                if (kind == AwningKind::CorrugatedVeranda && r.chance(.4f)) span = {-half, half};
            }
            clamp_span(span);
            float above = kind == AwningKind::StripedCanvas ? .42f : .16f, top = std::min(bays[i].z + above, front_eave - .1f);
            if (joined) top = std::min(std::max(top, 2.2f), front_eave - .1f);
            float depth = kind == AwningKind::ConcreteCanopy ? r.range(.6f, 1.05f) : kind == AwningKind::StripedCanvas ? r.range(.8f, 1.3f) : r.range(1.3f, 2.1f);
            if (span.y - span.x < .6f) continue;
            auto f = elevation("Awning", kit.parts.roof).offset((span.x + span.y) / 2, 0, 0);
            add_awning(kit, f, look.key.child("awning", i), kind, span.y - span.x, depth, top);
            ledge = std::max(ledge, top);
            if (joined) { // keep the posts clear of goods, not the shade between them
                float y = front + depth;
                for (float u : {span.x, span.y}) clear.push_back({{h.center().x - u - .12f, y - .15f}, {h.center().x - u + .12f, y + .15f}});
            }
        }
    }

    if (!p.sign_text.empty()) {
        auto anchor = shop != street.end() ? *shop : entry ? *entry : StructureKit::Fixture{Kind::Door, {h.center().x, front, .2f}, Y, {1, 2}};
        float opening_top = anchor.at.z + anchor.size.y, tall = r.range(.34f, .52f);
        float wide = clampf(tall * .58f * p.sign_text.size() + .3f, .9f, std::min(2 * half - .1f, 4.5f));
        float u = clampf(u_of(anchor.at.x), -half + wide / 2 + .04f, half - wide / 2 - .04f);
        float low = std::max(opening_top + (shop != street.end() ? .3f : .12f), ledge + .06f);
        bool fits = low + tall < front_eave - .06f;
        auto f = elevation("Shop sign", kit.parts.trim);
        if (d.canvas) {
            float x = half - wide / 2 - .1f, z = .9f;
            for (float s : {-1.f, 1.f}) sunk_post(kit, f, look.key.child("sign post", int(s + 1)), x + s * wide * .4f, z - .05f, 1.5f + tall, false);
            add_sign_board(kit, f.offset(x, 1.42f + tall / 2, z + .02f), look.key.child("sign"), p.sign_text, {wide, tall});
        } else if (fits) add_sign_board(kit, f.offset(u, low + tall / 2 + .02f, .06f), look.key.child("sign"), p.sign_text, {wide, tall});
        else {
            // No room under the front_eave: the board stands up over the roof edge on two struts.
            float y = front_eave + tall / 2 + .18f, z = .42f;
            for (float s : {-1.f, 1.f}) {
                f.as(kit.parts.frame).beam({u + s * wide * .36f, front_eave - .45f, .02f}, {u + s * wide * .36f, front_eave - .1f, z - .03f}, .04f, .05f, kit.mat.timber, Y);
                f.as(kit.parts.frame).beam({u + s * wide * .36f, front_eave - .16f, z - .03f}, {u + s * wide * .36f, y + tall * .4f, z - .03f}, .04f, .05f, kit.mat.timber, X);
            }
            add_sign_board(kit, f.offset(u, y, z), look.key.child("sign"), p.sign_text, {wide, tall});
        }
    }

    // Sides as drawn, which a mirrored plan swaps.
    auto side_face = [&](bool high, const char* name, PartId part) {
        return kit.group(name, part).facing({high ? h.hi.x : h.lo.x, h.center().y, 0}, X * (high ? 1.f : -1.f));
    };
    std::optional<bool> stair_side;
    if (p.lean_to && *p.lean_to != LeanToSide::None && (*p.lean_to == LeanToSide::Front ? d.plain_front : d.plain_sides)) {
        auto side = *p.lean_to;
        bool high = (side == LeanToSide::Left) != look.handed;
        if ((side == LeanToSide::Left || side == LeanToSide::Right) && (high ? party_high : party_low)) side = LeanToSide::Rear;
        LeanToSpec s;
        s.depth = p.lean_to_depth > 0 ? p.lean_to_depth : r.range(1.4f, 2.2f);
        s.top = std::min(eave - .12f, r.range(2.25f, 2.6f));
        float share = r.range(.5f, .85f), slide = r.range(-1, 1);
        if (side == LeanToSide::Front) {
            // Beside the entrance, on its roomier side.
            float u = entry ? u_of(entry->at.x) : 0, w = entry ? entry->size.x / 2 + .35f : .8f;
            bool right = half - (u + w) > (u - w) + half;
            Vec2 bay = right ? Vec2{u + w, half - .05f} : Vec2{-half + .05f, u - w};
            s.length = std::min(bay.y - bay.x, 3.6f);
            if (s.length > 1.2f) {
                float c = right ? bay.y - s.length / 2 : bay.x + s.length / 2;
                add_lean_to(kit, elevation("Lean-to", kit.parts.wall).offset(c, 0, 0), look.key.child("lean-to"), s);
                clear.push_back({{h.center().x - c - s.length / 2 - .1f, front - .1f}, {h.center().x - c + s.length / 2 + .1f, front + s.depth + 1}});
            }
        } else if (side == LeanToSide::Rear) {
            s.length = std::max(1.6f, 2 * half * share);
            float c = slide * (half - s.length / 2);
            add_lean_to(kit, kit.group("Lean-to", kit.parts.wall).facing({h.center().x + c, h.lo.y, 0}, -Y), look.key.child("lean-to"), s);
            clear.push_back({{h.center().x + c - s.length / 2 - .2f, h.lo.y - s.depth - .4f}, {h.center().x + c + s.length / 2 + .2f, h.lo.y}});
        } else {
            float deep = h.size().y;
            s.length = std::max(1.6f, deep * share);
            // +X of this frame points at the street on the +X side and away from it on the other.
            float toward = high ? 1.f : -1.f, c = toward * (deep / 2 - s.length / 2 - .25f * (slide + 1));
            (high ? s.street_right : s.street_left) = true;
            add_lean_to(kit, side_face(high, "Lean-to", kit.parts.wall).offset(c, 0, 0), look.key.child("lean-to"), s);
            float x = high ? h.hi.x : h.lo.x - s.depth, y = h.center().y + toward * c;
            clear.push_back({{x - .3f, y - s.length / 2 - .2f}, {x + s.depth + .3f, y + s.length / 2 + 1.3f}});
            stair_side = !high;
        }
    }

    auto deck = d.terrace;
    float deck_z = d.terrace_z, parapet_z = d.parapet_z;
    if (!deck && p.roof_access && (p.roof_type == RoofType::Flat || p.roof_type == RoofType::Parapet)) {
        auto surface = roof_surface(RoofSpec::from(p));
        deck = Rect2D{h.lo + Vec2(.32f), h.hi - Vec2(.32f)};
        deck_z = surface.z(0, 0);
        parapet_z = p.roof_type == RoofType::Parapet ? p.ridge_height : deck_z;
    }
    if (p.stair_kind && *p.stair_kind != StairKind::None && d.plain_sides) {
        auto kind = *p.stair_kind;
        bool upper = p.stories >= 1.5f;
        float rise = upper ? p.foundation_height + (p.eave_height - p.foundation_height) / std::max(1.f, std::round(p.stories)) : deck ? deck_z : 0;
        bool high = stair_side.value_or(r.chance(.5f)), free = !(high ? party_high : party_low);
        if (!free) free = !((high = !high) ? party_high : party_low);
        if (stair_side && high != *stair_side) free = false;
        float length = std::ceil(rise / .19f) * .235f + .75f, deep = h.size().y;
        if (rise > .8f) {
            bool rear = !free || (kind != StairKind::Ladder && length > deep + .8f);
            float reach = rear ? 2 * half : deep;
            if (kind != StairKind::Ladder && length > reach + .8f) kind = StairKind::Ladder;
            float from = std::max(-reach / 2 + .1f, reach / 2 - length);
            Frame wall = rear ? kit.group("Stair door", kit.parts.door).facing({h.center().x, h.lo.y, 0}, -Y) : side_face(high, "Stair door", kit.parts.door);
            Seed id = look.key.child("stair");
            add_exterior_stair(kit, wall, id, kind, kind == StairKind::Ladder ? reach / 2 - 1.4f : from, rise);
            if (upper && kind != StairKind::Ladder) {
                float x = from + .235f * (std::ceil(rise / .19f) - 1) + .47f;
                add_door_assembly(kit, wall.offset(x, rise, .05f), id.child("door"), {.width = .8f, .height = 1.95f, .leaf = DoorLeaf::Plank, .recess = .01f, .casing = .06f, .room = 0});
            }
            float x = high ? h.hi.x : h.lo.x - .95f;
            if (rear) clear.push_back({{h.lo.x, h.lo.y - 1}, {h.hi.x, h.lo.y}});
            else clear.push_back({{x, h.lo.y}, {x + .95f, h.hi.y + .6f}});
        }
    }
    if (p.roof_access && deck) add_roof_terrace(kit, *deck, deck_z, parapet_z, look.key.child("terrace"));

    // Openings by wall, as rectangles in the frame of each face, so that repairs and fittings miss them.
    struct Face {
        Frame f;
        Vec2 reach; // half length and usable height
        std::vector<Rect2D> taken;
        bool street;
    };
    std::vector<Face> faces;
    if (p.condition || p.wealth) {
        auto open = [&](Vec3 origin, Vec3 out, float run) {
            Face face{kit.group("Repairs and fittings", kit.parts.wall).facing(origin, out), {run, eave - .12f}, {}, out.y > .9f};
            Vec3 along = cross(Z, out);
            for (auto& x : kit.fixtures)
                if (dot(x.outward, out) > .9f && std::abs(dot(x.at - origin, out)) < .3f)
                    face.taken.push_back(Rect2D::at(dot(x.at - origin, along), x.at.z - .2f, x.size.x + .4f, x.size.y + .55f));
            faces.push_back(std::move(face));
        };
        if (d.plain_front) open({h.center().x, front, 0}, Y, half);
        if (d.plain_sides && !party_high && !(p.lean_to && *p.lean_to != LeanToSide::None)) open({h.hi.x, h.center().y, 0}, X, h.size().y / 2);
        if (d.plain_sides && !party_low && !(p.lean_to && *p.lean_to != LeanToSide::None)) open({h.lo.x, h.center().y, 0}, -X, h.size().y / 2);
    }
    auto claim = [&](Face& face, Rng& q, Vec2 size, Vec2 rows, Vec2& out) {
        for (int i = 0; i < 14; ++i) {
            float u = q.range(-1, 1), v = q.uniform(), room = face.reach.x - size.x / 2 - .08f;
            if (room <= 0 || rows.y - size.y < rows.x) return false;
            Vec2 c{u * room, lerpf(rows.x + size.y / 2, rows.y - size.y / 2, v)};
            Rect2D spot{c - size * .5f, c + size * .5f};
            if (std::any_of(face.taken.begin(), face.taken.end(), [&](auto& t) { return spot.lo.x < t.hi.x && spot.hi.x > t.lo.x && spot.lo.y < t.hi.y && spot.hi.y > t.lo.y; })) continue;
            face.taken.push_back(spot);
            out = c;
            return true;
        }
        return false;
    };
    auto covering = covering_of(p.wall_material);
    bool mineral = covering == Covering::Smooth || covering == Covering::Block || covering == Covering::Brick;
    M mend = p.condition && mineral ? kit.materials.finish(B::WeatheredConcrete, "structure/mortar_mend", {.25f, .238f, .21f}, .28f, .93f) : 0;
    if (p.condition)
        for (size_t k = 0; k < faces.size(); ++k) {
            auto& face = faces[k];
            float need = 1 - *p.condition;
            int n = int(std::lround(smoothstep(.35f, 1, need) * .5f * face.reach.x * 2));
            for (int i = 0; i < std::min(n, 7); ++i) {
                Seed id = look.key.child("repair", 16 * k + i);
                Rng q(id);
                Vec2 c, size{q.range(.35f, 1.1f), q.range(.3f, .95f)};
                if (!claim(face, q, size, {p.foundation_height + .02f, face.reach.y}, c)) continue;
                if (!mineral) {
                    auto& finish = q.chance(.6f) ? metal_sheet(kit, q) : sheet_finishes()[10];
                    float lean = q.range(-.05f, .05f), lift_off = covering == Covering::Corrugated ? .026f : .035f;
                    auto g = face.f.offset(c.x, c.y, lift_off).local(Mat4::rotation_z(lean));
                    if (finish.stock == SheetFinish::Corrugated)
                        g.corrugated_sheet(id, size.x, size.y, kit.materials.sheet(finish), kit.mat.rust, {.curl = .01f, .rust = finish.rust + .2f, .samples_per_wave = 6});
                    else g.box({}, {size.x, size.y, .012f}, kit.materials.sheet(finish), .001f, q.range(-.5f, .3f));
                    continue;
                }
                // Lost render, or a trowelled mend in fresh mortar.
                bool scar = covering == Covering::Smooth && q.chance(.55f);
                auto blot = ragged_patch(q, c, size, scar ? .5f : .36f);
                if (scar) add_masonry(face.f, blot, id.child("brick"), kit.mat.brick, kit.mat.mortar);
                else face.f.panel(blot, rect_polygon(blot.bounds()), [&](Vec2) { return covering == Covering::Smooth ? .005f : .014f; }, mend, q.range(-.3f, .3f));
            }
        }
    if (p.wealth && !faces.empty()) {
        float rich = *p.wealth;
        auto& face = faces[0]; // the street wall when it is plain
        auto g = face.f.as(kit.parts.hvac);
        Vec2 c;
        if (rich > .22f && claim(face, r, {.3f, .45f}, {1.25f, std::min(2.1f, face.reach.y)}, c)) {
            // Meter with its conduit up to the eave.
            g.box({c.x, c.y, .075f}, {.22f, .32f, .11f}, kit.mat.metal, .008f);
            g.box({c.x, c.y + .05f, .133f}, {.12f, .1f, .008f}, kit.mat.dark, .003f);
            g.rod({c.x, c.y + .16f, .05f}, {c.x, face.reach.y, .05f}, .013f, kit.mat.metal, 8);
        }
        if (entry && face.street && rich > .35f && !p.awning_kind) {
            float side = r.chance(.5f) ? 1.f : -1.f, u = u_of(entry->at.x) + side * (entry->size.x / 2 + .26f), y = entry->at.z + 1.85f;
            if (std::abs(u) < half - .15f && y < face.reach.y) {
                M glow = kit.materials.paint("structure/lamp_globe", {.62f, .6f, .53f}, .6f, .35f);
                g.box({u, y, .035f}, {.09f, .15f, .03f}, kit.mat.metal, .006f);
                g.rod({u, y + .05f, .05f}, {u, y + .06f, .13f}, .01f, kit.mat.metal, 8);
                g.rod({u, y - .1f, .13f}, {u, y + .03f, .13f}, .045f, glow, 14);
                g.rod({u, y + .03f, .13f}, {u, y + .06f, .13f}, .06f, kit.mat.metal, 14, 0, .4f);
            }
        }
        auto& other = faces[faces.size() > 1 ? size_t(r.range_int(1, int(faces.size()) - 1)) : 0];
        if (r.chance(1.1f * smoothstep(.4f, .9f, rich)) && claim(other, r, {1, .8f}, {1.5f, other.reach.y}, c)) {
            auto unit = other.f.as(kit.parts.hvac).offset(c.x, c.y - .3f, .24f).local(Mat4::from_basis(-X, Z, Y, {}));
            add_mini_split(kit, unit, look.key.child("condenser"));
            for (float s : {-1.f, 1.f}) unit.beam({s * .3f, -.24f, -.13f}, {s * .3f, .2f, -.13f}, .035f, .035f, kit.mat.metal);
        }
        if (r.chance(.65f * smoothstep(.2f, .5f, rich)) && claim(other, r, {.8f, .7f}, {std::max(1.9f, other.reach.y - 1), other.reach.y + .2f}, c)) {
            auto bracket = other.f.as(kit.parts.antenna).offset(c.x, c.y - .25f, 0);
            bracket.rod({0, 0, -.02f}, {0, 0, .3f}, .018f, kit.mat.metal, 8);
            add_satellite_dish(kit, bracket.offset(0, .1f, .3f).local(Mat4::from_basis(-X, Z, Y, {})), look.key.child("dish"), r.range(.27f, .36f));
        }
    }
    if (p.yard_goods) add_yard_goods(kit, look.key.child("goods"), *p.yard_goods, clear);
}

// --- Site ---------------------------------------------------------------------------------------------------

void add_foundation_skirt(StructureKit& kit, const Rect2D& footprint, float top, float embed, float projection, M mat) {
    auto f = kit.group("Foundation skirt", kit.parts.foundation);
    M m = mat ? mat : kit.mat.concrete;
    constexpr float thick = .2f;
    Vec2 c = footprint.center(), half = footprint.size() * .5f + Vec2(projection);
    for (auto side : kWallSides) {
        Vec3 out = outward_of(side);
        bool front = std::abs(out.y) > .5f;
        float along = front ? half.x : half.y, away = front ? half.y : half.x, inner = front ? along : along - thick;
        auto w = f.facing(lift(c) + out * away, out);
        w.box({0, (top - embed) / 2, -thick / 2 - .002f}, {2 * inner, top + embed, thick}, m);
        sheathe(w, WallArea::rectangle({{-along, -embed}, {along, top}}), 0, m, .4f, .35f, kit.phase + out * 5);
    }
}

void add_flatten_cutout(AssetGeometry& asset, const Rect2D& footprint, float target, float margin, float blend, M surface) {
    CutoutVolume v;
    v.kind = CutoutVolume::Kind::FlattenPad;
    v.center = lift(footprint.center(), target);
    v.half_extents = lift(footprint.size() * .5f + Vec2(margin), 2);
    v.target_z = target;
    v.blend_width = blend;
    v.surface_material = surface;
    asset.cutouts.push_back(v);
}

bool add_feathered_apron(StructureKit& kit, const Rect2D& footprint, const ApronSpec& s) {
    float extent = saturate(kit.params.site_context);
    if (extent <= .01f) return false;
    struct Ground { B base; Vec4 near, far; } looks[]{
        {B::SierraSoil, {.205f, .148f, .098f, .265f}, {.094f, .064f, .038f, .149f}},
        {B::GravelRoad, {.21f, .187f, .155f, .25f}, {.13f, .102f, .072f, .185f}},
        {B::SierraSoil, {.075f, .066f, .034f, .2f}, {.06f, .062f, .028f, .24f}}};
    auto look = looks[size_t(s.cover)];
    float reach = s.margin * extent;
    Vec2 c = footprint.center(), half = footprint.size() * .5f, outer = half + Vec2(reach);
    // Larger yards use larger cells rather than an unbounded mesh.
    float cell = std::max(s.cell, std::sqrt(4 * outer.x * outer.y / 250000));
    Vec3 n = kit.phase;
    std::vector<Vec4> color;
    M mat = kit.materials.finish(look.base, "structure/apron", {look.far.x, look.far.y, look.far.z}, look.far.w, .93f);
    auto rim_of = [&](Vec3 p) {
        // Distance to the rim as a fraction of the reach, broken up by noise.
        float gap = length(Vec2{std::max(0.f, std::abs(p.x - c.x) - half.x), std::max(0.f, std::abs(p.y - c.y) - half.y)});
        float edge = std::min(outer.x - std::abs(p.x - c.x), outer.y - std::abs(p.y - c.y));
        return std::min(1 - gap / reach + .45f * fbm(n + p * .8f, 4) + .08f * gradient_noise(n + p * 6) - .1f, 4 * edge / reach);
    };
    auto f = kit.group("Feathered apron", kit.parts.ground);
    auto g = make_grid(int(2 * outer.x / cell), int(2 * outer.y / cell), mat, kit.parts.ground, [&](float u, float v, SurfaceAttrs& a) {
        Vec3 p{c.x + (2 * u - 1) * outer.x, c.y + (2 * v - 1) * outer.y, 0};
        float gap = length(Vec2{std::max(0.f, std::abs(p.x - c.x) - half.x), std::max(0.f, std::abs(p.y - c.y) - half.y)});
        float rim = rim_of(p), foot = std::exp(-gap / .14f), drip = std::exp(-sq((gap - .38f) / .07f)) * float(gap > 0);
        float worn = saturate(.5f + .8f * fbm(n + p * 1.3f, 4) + .3f * foot) * smoothstep(.05f, .7f, rim);
        // Runoff from the eaves cuts a damp groove, and splash darkens the wall foot.
        color.push_back((look.far * (1 - worn) + look.near * worn) * (1 - .22f * drip - .2f * foot));
        a.moisture = saturate(kit.env.moisture * (.5f * drip + .4f * foot));
        a.color_jitter = clampf(.7f * gradient_noise(n + p * 2.37f), -1, 1);
        float z = .012f + .02f * foot - .014f * drip + .012f * fbm(n + p * 2.3f, 4) + .004f * gradient_noise(n + p * 17);
        p.z = lerpf(-.085f, z, smoothstep(-.12f, .45f, rim));
        return p;
    });
    g.vertex_albedo = std::move(color);
    f.add(g);
    f.mesh.default_material = mat;
    f.mesh.default_part = kit.parts.ground;

    float green = saturate(.12f + .6f * kit.env.moisture + .4f * std::exp(-30 * sq(kit.env.season - .3f)) + (s.cover == ApronCover::Turf ? .3f : 0));
    CurveSet live, dry;
    live.name = "Rim grass";
    dry.name = "Cured rim grass";
    live.material = mat_id(B::LiveGrass);
    dry.material = mat_id(B::DryGrass);
    live.part = dry.part = kit.parts.grass;
    float ring = 4 * (outer.x * outer.y - half.x * half.y);
    int tufts = std::min(6000, int(s.grass * extent * ring * (s.cover == ApronCover::Turf ? 60 : 14)));
    for (int i = 0; i < tufts; ++i) {
        Rng r(kit.seed.child("rim tuft", i));
        float u = r.range(-1, 1), v = r.range(-1, 1);
        Vec3 p{c.x + u * outer.x, c.y + v * outer.y, 0};
        if (footprint.contains(plan(p), .06f)) continue;
        float rim = rim_of(p);
        float vigor = s.cover == ApronCover::Turf ? smoothstep(-.1f, .1f, rim) : smoothstep(-.1f, .15f, rim) * (1 - smoothstep(.35f, .75f, rim));
        if (vigor < .1f) continue;
        float size = vigor * r.range(.05f, .19f);
        bool fresh = r.chance(green);
        for (int j = 0, blades = r.range_int(8, 20); j < blades; ++j) {
            Vec2 d = r.disk();
            Vec3 dir = lift(d), base = p + dir * (.025f + .12f * size) - Z * .02f;
            float h = size * r.range(.45f, 1.2f), w = r.range(.0009f, .0022f), bend = r.range(.3f, 1), tone = r.range(-.8f, .8f);
            Vec3 lean = dir * (h * bend);
            auto& set = r.chance(.85f) == fresh ? live : dry;
            set.add_strand({base, base + lean * .3f + Z * (h * .6f), base + lean + Z * (h * (1 - .3f * length(d)))}, {w, w * .8f, .0001f}, tone);
        }
    }
    for (auto* set : {&live, &dry})
        if (!set->empty()) kit.asset.curves.push_back(std::move(*set));
    return true;
}

} // namespace sierra::structgen
