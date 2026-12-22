#include "world_internal.hpp"

#include "sierra/structure_gen.hpp"

#include <charconv>
#include <sstream>

namespace sierra::tile {
void read_linears(Builder& b, const Value& root) {
    Fields tile(root, "");
    for (auto& v : tile.list("linears", {"instance_id", "kind", "points", "closed", "height_m", "condition", "seed", "style", "gaps"})) {
        auto& line = b.linears.emplace_back();
        line.instance_id = v.instance_id();
        line.kind = v.choice<LinearKind>("kind", kLinearKinds);
        line.closed = v.flag("closed", false);
        line.points = v.points("points", line.closed ? 3 : 2);
        if (line.closed && length(line.points.front() - line.points.back()) <= 1e-4f)
            invalid(v.field("points"), "must not repeat the first point of a closed line");
        line.height_m = v.positive_or("height_m", 0);
        line.condition = v.number_or("condition", line.condition, 0, 1);
        line.seed = v.number_or<uint64_t>("seed", line.instance_id, 0);
        if (v.has("style")) {
            auto style = v.child("style");
            for (auto& [key, value] : style.value().as<Value::Object>()) {
                if (auto text = std::get_if<std::string>(&value.data)) line.style.strings[key] = *text;
                else if (auto flag = std::get_if<bool>(&value.data)) line.style.scalars[key] = *flag;
                else if (std::holds_alternative<json::Number>(value.data)) line.style.scalars[key] = style.number(key);
                else invalid(style.field(key), "must be a number, a string or a boolean");
            }
        }
        line.gaps = read_intervals<LinearGap>(v, "gaps", run_length(line.points, line.closed), kGapKinds);
    }
}

namespace {
using structgen::Frame;
using structgen::make_grid;
using D = MicroDetailType;
using M = MaterialId;
constexpr PartId kFixture = 13;
constexpr Vec3 X{1, 0, 0}, Y{0, 1, 0}, Z{0, 0, 1};

struct Finish {
    std::string_view name;
    B base;
    Vec3 rgb;
    float nir, roughness;
    D detail;
    float bump, scale, metallic;
};
constexpr Finish kFinishes[] = {
    {"zinc", B::GalvanizedSteel, {.27f, .28f, .28f}, .29f, .47f, D::CorrugatedMetal, .03f, 54, .45f},
    {"aged_zinc", B::GalvanizedSteel, {.095f, .102f, .105f}, .12f, .63f, D::None, 0, 1, .38f},
    {"rust", B::RustedSteel, {.155f, .064f, .03f}, .2f, .88f, D::RustedMetal, .16f, 54, 0},
    {"dark_steel", B::GalvanizedSteel, {.055f, .055f, .052f}, .08f, .55f, D::CorrugatedMetal, .02f, 54, 0},
    {"post_green", B::DarkPaintedWood, {.035f, .062f, .035f}, .16f, .55f, D::CorrugatedMetal, .02f, 54, 0},
    {"white", B::DarkPaintedWood, {.52f, .51f, .47f}, .55f, .58f, D::StuccoTrowel, .03f, 120, 0},
    {"cream", B::DarkPaintedWood, {.46f, .39f, .26f}, .5f, .6f, D::StuccoTrowel, .03f, 120, 0},
    {"blue", B::DarkPaintedWood, {.045f, .125f, .27f}, .34f, .52f, D::StuccoTrowel, .02f, 120, 0},
    {"teal", B::DarkPaintedWood, {.05f, .2f, .19f}, .33f, .54f, D::StuccoTrowel, .02f, 120, 0},
    {"green", B::DarkPaintedWood, {.045f, .145f, .07f}, .32f, .54f, D::StuccoTrowel, .02f, 120, 0},
    {"red", B::DarkPaintedWood, {.24f, .04f, .028f}, .42f, .54f, D::StuccoTrowel, .02f, 120, 0},
    {"yellow", B::DarkPaintedWood, {.5f, .29f, .025f}, .55f, .55f, D::StuccoTrowel, .02f, 120, 0},
    {"pink", B::DarkPaintedWood, {.44f, .2f, .17f}, .5f, .6f, D::StuccoTrowel, .02f, 120, 0},
    {"timber", B::WeatheredTimber, {.15f, .115f, .08f}, .3f, .88f, D::WoodGrain, .2f, 41, 0},
    {"split_timber", B::WeatheredTimber, {.135f, .1f, .068f}, .28f, .92f, D::LimeMortar, .32f, 34, 0},
    {"new_timber", B::WeatheredTimber, {.33f, .215f, .115f}, .47f, .8f, D::WoodGrain, .15f, 41, 0},
    {"thorn", B::WeatheredTimber, {.2f, .155f, .115f}, .33f, .92f, D::None, 0, 1, 0},
    {"thorn_dark", B::WeatheredTimber, {.12f, .088f, .062f}, .25f, .93f, D::None, 0, 1, 0},
    {"adobe", B::LimeMortar, {.235f, .152f, .09f}, .34f, .96f, D::LimeMortar, .3f, 26, 0},
    {"mudbrick", B::LimeMortar, {.225f, .145f, .085f}, .32f, .96f, D::LimeMortar, .4f, 30, 0},
    {"cmu", B::WeatheredConcrete, {.23f, .22f, .195f}, .27f, .94f, D::LimeMortar, .24f, 90, 0},
    {"mortar", B::WeatheredConcrete, {.29f, .275f, .24f}, .32f, .95f, D::LimeMortar, .2f, 60, 0},
    {"concrete", B::WeatheredConcrete, {.31f, .298f, .265f}, .34f, .88f, D::LimeMortar, .1f, 60, 0},
    {"plaster", B::LimeMortar, {.45f, .41f, .34f}, .53f, .91f, D::StuccoTrowel, .13f, 38, 0},
    {"glass_shard", B::ArchitecturalGlass, {.07f, .16f, .09f}, .3f, .1f, D::None, 0, 1, 0},
    {"fieldstone", B::SierraGranite, {.165f, .152f, .128f}, .22f, .92f, D::LimeMortar, .42f, 26, 0},
    {"cobble", B::SierraGranite, {.175f, .163f, .143f}, .22f, .9f, D::LimeMortar, .36f, 34, 0},
    {"rubble_fill", B::GravelRoad, {.07f, .06f, .047f}, .11f, .96f, D::LimeMortar, .4f, 22, 0},
    {"sand_fill", B::SierraSoil, {.23f, .175f, .115f}, .31f, .97f, D::LimeMortar, .35f, 34, 0},
    {"geotextile", B::LimeMortar, {.25f, .19f, .115f}, .38f, .96f, D::StuccoTrowel, .1f, 95, 0},
    {"burlap", B::LimeMortar, {.3f, .235f, .145f}, .42f, .96f, D::StuccoTrowel, .16f, 130, 0},
    {"poly_bag", B::LimeMortar, {.36f, .325f, .25f}, .48f, .82f, D::StuccoTrowel, .08f, 150, 0},
    {"hdpe", B::DarkInterior, {.03f, .03f, .032f}, .04f, .42f, D::StuccoTrowel, .02f, 90, 0},
    {"rubber", B::DarkInterior, {.022f, .022f, .023f}, .03f, .68f, D::StuccoTrowel, .02f, 90, 0},
    {"canvas_hose", B::LimeMortar, {.42f, .385f, .3f}, .5f, .93f, D::StuccoTrowel, .1f, 160, 0},
    {"brass", B::GalvanizedSteel, {.33f, .2f, .07f}, .4f, .42f, D::CorrugatedMetal, .02f, 54, .6f},
    {"greywater", B::DarkInterior, {.052f, .05f, .036f}, .035f, .07f, D::None, 0, 1, 0},
    {"silt", B::DampSoil, {.095f, .074f, .05f}, .15f, .82f, D::LimeMortar, .25f, 30, 0},
};

struct Station {
    Vec2 p, m;       // position, and what one metre to the left adds to it. Corners are mitred
    float s = 0;     // chainage on the whole line
    bool corner = false;
};

// A run of a line divided into stations. Every unit of a wall or fence spans two neighbours, so units that share a
// station meet exactly whatever the angle between them. A closed track ends on a copy of its first station.
struct Track {
    std::vector<Station> st;
    bool closed = false;

    size_t bays() const { return st.empty() ? 0 : st.size() - 1; }
    float begin() const { return st.front().s; }
    float end() const { return st.back().s; }
    size_t bay(float s) const {
        size_t i = std::upper_bound(st.begin(), st.end(), s, [](float x, auto& q) { return x < q.s; }) - st.begin();
        return std::clamp<size_t>(i, 1, st.size() - 1) - 1;
    }
    Vec2 on(size_t i, float u, float lat = 0) const {
        Vec2 a = st[i].p + st[i].m * lat, b = st[i + 1].p + st[i + 1].m * lat;
        return a + (b - a) * u;
    }
    Vec2 at(float s, float lat = 0) const {
        size_t i = bay(s);
        return on(i, (s - st[i].s) / std::max(1e-6f, st[i + 1].s - st[i].s), lat);
    }
    Vec2 dir(size_t i) const { return unit(st[i + 1].p - st[i].p); }
    float run(size_t i) const { return length(st[i + 1].p - st[i].p); }
    // Both ends of the bay are cut square, so an affine map carries a unit onto it.
    bool square(size_t i) const {
        Vec2 n = left(dir(i));
        return length(st[i].m - n) < .02f && length(st[i + 1].m - n) < .02f;
    }
};

struct Post {
    Vec3 base, up;
    Vec2 along, side;
    float s = 0;
    bool corner = false, end = false;
    Vec3 at(float h, float lat = 0) const { return base + up * h + xyz(side) * lat; }
};

InstanceState vary(Rng& r, float spread) {
    float v = 1 + r.range(-spread, spread), warm = 1 + r.range(-spread, spread) * .22f;
    InstanceState s;
    s.tint_scale = {v * warm, v, v / warm};
    s.nir_scale = v;
    return s;
}

void weld_seam(Mesh& m, int nx) {
    for (size_t i = 0; i + nx < m.normals.size(); i += nx + 1)
        m.normals[i] = m.normals[i + nx] = normalize(m.normals[i] + m.normals[i + nx]);
}

// Copy a model through a map of space, for the few units that no affine map can fit.
template <class Map> Prototype deformed(const Prototype& source, Map map) {
    Prototype out = source;
    for (auto& m : out.meshes) {
        for (auto& p : m.positions) p = map(p);
        geom_ops::compute_normals(m);
        geom_ops::compute_tangents(m);
    }
    for (auto& c : out.curves)
        for (auto& v : c.vertices) v = Vec4(map(v.xyz()), v.w);
    return out;
}

class LineWork {
  public:
    LineWork(Builder& builder, const LinearSpec& line)
        : b(builder), spec(line), asset(builder.asset(std::string(kLinearKinds[size_t(line.kind)]))),
          seed(Seed::from_u64(line.seed).child(kLinearKinds[size_t(line.kind)])), age(1 - line.condition),
          origin(line.points.front()), datum(builder.tile.elevation(line.points.front())) {
        chain.push_back(0);
        for (size_t i = 1; i < spec.points.size(); ++i) chain.push_back(chain.back() + length(spec.points[i] - spec.points[i - 1]));
        total = run_length(spec.points, spec.closed);
        asset.category = "infrastructure.line";
    }

    void build() {
        switch (spec.kind) {
        case LinearKind::ChainLink: chain_link(); break;
        case LinearKind::BarbedWire: barbed_wire(); break;
        case LinearKind::SplitRail: split_rail(); break;
        case LinearKind::Picket: picket(); break;
        case LinearKind::PrivacyWood: privacy_wood(); break;
        case LinearKind::CorrugatedSheet: corrugated_sheet(); break;
        case LinearKind::ThornBrush: thorn_brush(); break;
        case LinearKind::MudWall: mud_wall(); break;
        case LinearKind::BlockWall: block_wall(); break;
        case LinearKind::StoneWall: stone_wall(); break;
        case LinearKind::Gabion: gabion(); break;
        case LinearKind::Hesco: hesco(); break;
        case LinearKind::TWall: t_wall(); break;
        case LinearKind::Jersey: jersey(); break;
        case LinearKind::Sandbag: sandbag(); break;
        case LinearKind::GuardRail: guard_rail(); break;
        case LinearKind::Pipe: pipe(); break;
        case LinearKind::Hose: hose(); break;
        case LinearKind::GroundCable: ground_cable(); break;
        case LinearKind::Drain: drain(); break;
        }
        finish();
    }

  private:
    Builder& b;
    const LinearSpec& spec;
    AssetGeometry& asset;
    const Seed seed;
    const float age; // 0 new .. 1 derelict
    const Vec2 origin;
    const float datum;
    float total = 0;
    std::vector<float> chain;
    std::map<PartId, Mesh> solids;
    std::vector<Mesh> skins; // with colours of their own
    std::map<std::tuple<M, int, PartId>, CurveSet> strands;
    float tall = 0; // highest point above grade, for the metadata

    // Style and materials ----------------------------------------------------------------------------------------

    float num(const char* key, float fallback) const { return spec.style.get_float(key, fallback); }
    bool on(const char* key, bool fallback = false) const { return num(key, fallback) > .5f; }
    std::string text(const char* key, const char* fallback) const { return spec.style.get_string(key, fallback); }
    float height(float fallback) const { return spec.height_m > 0 ? spec.height_m : fallback; }

    const Finish& look(std::string_view name) const {
        auto f = std::find_if(std::begin(kFinishes), std::end(kFinishes), [&](auto& x) { return x.name == name; });
        if (f == std::end(kFinishes))
            throw std::runtime_error("linears " + std::to_string(spec.instance_id) + " names an unknown finish " + std::string(name));
        return *f;
    }
    M finish(std::string_view name) const {
        if (!b.tile.passes.materials) return mat_id(B::DefaultNeutral);
        auto key = "line/" + std::string(name);
        if (auto it = b.materials.find(key); it != b.materials.end()) return it->second;
        auto f = &look(name);
        auto& lib = b.tile.scene.materials;
        auto m = lib.get(mat_id(f->base));
        m.name = key;
        m.reflectance = Spectrum12::from_rgb_and_nir(f->rgb, f->nir);
        m.roughness = f->roughness;
        m.metallic = f->metallic;
        m.micro_detail = f->detail;
        m.bump_strength = f->bump;
        m.bump_scale = f->scale;
        if (m.mat_class == MaterialClass::Conductor) m.mat_class = MaterialClass::OpaqueDielectric;
        if (m.mat_class == MaterialClass::OpaqueDielectric && f->roughness > .2f) {
            m.weathering_tint = f->rgb * .42f + Vec3{.045f, .037f, .026f};
            m.coat_roughness = std::max(.75f, m.coat_roughness);
        }
        return b.materials[key] = lib.register_material(std::move(m));
    }
    M metal(Rng& r, float rusting = 1) const { return finish(r.chance(rusting * smoothstep(.25f, .95f, age)) ? "rust" : "zinc"); }
    M one_of(Rng& r, std::initializer_list<std::string_view> names) const {
        return finish(names.begin()[r.range_int(0, int(names.size()) - 1)]);
    }

    // Colour a mesh of one finish by vertex. shade(position, base) returns the reflectance there.
    template <class Shade> void paint(Mesh& m, std::string_view name, Shade shade) const {
        if (!b.tile.passes.materials) return;
        auto& f = look(name);
        for (Vec3 p : m.positions) {
            Vec3 c = clamp(shade(p, f.rgb), .004f, .85f);
            m.vertex_albedo.push_back(Vec4(c, clampf(f.nir * luminance(c) / luminance(f.rgb), .004f, .85f)));
        }
    }
    // Weather on a standing face: blotches, runs from the top and mud splashed up from the ground.
    static Vec3 grime(Vec3 rgb, Vec3 p, float h, Vec3 q, float amount) {
        float blotch = fbm(q + p * 1.15f, 4), run = smoothstep(-.02f, .5f, fbm(q + p * Vec3{7.5f, 7.5f, .42f}, 3)), fine = gradient_noise(q + p * 9);
        float splash = std::exp(-std::max(0.f, h) / .17f) * (.75f + .5f * gradient_noise(q + p * Vec3{4, 4, 1}));
        float k = 1 + .5f * blotch + .1f * fine - amount * .62f * run;
        return lerp(rgb * std::max(.25f, k), Vec3{.15f, .105f, .068f}, saturate(splash * (.45f + .5f * amount)));
    }

    // Geometry sinks ---------------------------------------------------------------------------------------------

    Frame solid(PartId part = kFixture) {
        auto& m = solids[part];
        m.default_part = part;
        return {m, part};
    }
    CurveSet& wire(M material, CurveSet::CurveType type = CurveSet::CurveType::RoundBSpline, PartId part = kFixture) {
        auto& c = strands[{material, int(type), part}];
        c.type = type;
        c.material = material;
        c.part = part;
        return c;
    }
    CurveSet& ribbon(M material, PartId part = kFixture) { return wire(material, CurveSet::CurveType::FlatLinear, part); }
    static void strand(CurveSet& c, const std::vector<Vec3>& p, float radius, float tint = 0) {
        c.add_strand(p, std::vector<float>(p.size(), radius), tint);
    }
    // A model repeated along the line. The index is that of its group.
    size_t repeat(Prototype p) {
        auto& g = asset.instances.emplace_back();
        g.prototype_index = asset.add_prototype(std::move(p));
        return asset.instances.size() - 1;
    }
    void put(size_t group, const Mat4& xf, const InstanceState& state = {}) { asset.instances[group].add(xf, state); }
    // Fit a model that is `nominal` metres long and starts at x = 0 into a bay, with its foot at za and zb.
    void fit(size_t group, const Track& t, size_t i, float za, float zb, float nominal, const InstanceState& state = {}, float rise = 1) {
        Vec2 a = t.st[i].p, c = t.st[i + 1].p;
        if (t.square(i)) {
            put(group, Mat4::from_basis(xyz((c - a) / nominal, (zb - za) / nominal), xyz(left(t.dir(i))), Z * rise, xyz(a, za)), state);
            return;
        }
        auto unique = deformed(asset.prototypes[asset.instances[group].prototype_index], [&](Vec3 p) {
            float u = p.x / nominal;
            return xyz(t.on(i, u, p.y), lerpf(za, zb, u) + p.z * rise);
        });
        put(repeat(std::move(unique)), {}, state);
    }

    // Terrain and layout, in metres from the first point ------------------------------------------------------------

    float ground(Vec2 p) const { return b.tile.elevation(p + origin) - datum; }
    Vec3 seat(Vec2 p, float lift = 0) const { return xyz(p, ground(p) + lift); }
    Vec3 rest(Vec3 p, float clearance) const { return {p.x, p.y, std::max(p.z, ground({p.x, p.y}) + clearance)}; }
    std::pair<float, float> ground_range(const Track& t, size_t i, float half) const {
        float lo = INFINITY, hi = -INFINITY;
        int n = std::max(2, int(std::ceil(t.run(i) / .5f)));
        for (int k = 0; k <= n; ++k)
            for (float lat : {-half, 0.f, half}) {
                float z = ground(t.on(i, float(k) / n, lat));
                lo = std::min(lo, z);
                hi = std::max(hi, z);
            }
        return {lo, hi};
    }

    Vec2 position(float s) const {
        size_t n = spec.points.size();
        if (spec.closed) s = s - total * std::floor(s / total);
        size_t i = std::upper_bound(chain.begin(), chain.end(), s) - chain.begin();
        i = std::clamp<size_t>(i, 1, spec.closed ? n : n - 1);
        Vec2 a = spec.points[i - 1], c = spec.points[i % n];
        return a + unit(c - a) * std::min(s - chain[i - 1], length(c - a)) - origin;
    }

    struct Run {
        std::vector<std::pair<float, Vec2>> p; // chainage and position
        bool closed = false;
    };
    Run cut(float a, float c) const {
        Run r;
        r.p.push_back({a, position(a)});
        for (int lap : {0, 1})
            for (size_t i = 0; i < chain.size(); ++i) {
                float s = chain[i] + lap * total;
                if ((lap && !spec.closed) || s <= a + 1e-3f || s >= c - 1e-3f) continue;
                r.p.push_back({s, spec.points[i] - origin});
            }
        r.p.push_back({c, position(c)});
        return r;
    }
    // What stands between the gaps of the given kinds. Other gaps stay part of a run.
    std::vector<Run> runs(std::initializer_list<GapKind> split) const {
        return runs([&](const LinearGap& g) { return std::find(split.begin(), split.end(), g.kind) != split.end(); });
    }
    template <class Splits> std::vector<Run> runs(const Splits& splits) const {
        std::vector<std::pair<float, float>> holes;
        for (auto& g : spec.gaps)
            if (splits(g)) holes.push_back({g.s0, g.s1});
        std::vector<Run> out;
        if (holes.empty() && spec.closed) {
            Run r = cut(0, total);
            r.closed = true;
            return {r};
        }
        float from = spec.closed ? holes.back().second : 0;
        if (spec.closed) from -= total;
        for (auto& [a, c] : holes) {
            if (a - from > .05f) out.push_back(cut(from < 0 ? from + total : from, from < 0 ? a + total : a));
            from = c;
        }
        if (!spec.closed && total - from > .05f) out.push_back(cut(from, total));
        return out;
    }

    // Stations about `nominal` metres apart, with one on every corner. Gentle bends in a surveyed curve are not corners.
    static Track track(const Run& run, float nominal) {
        std::vector<std::pair<float, Vec2>> p = run.p;
        auto turn = [](Vec2 a, Vec2 c, Vec2 d) {
            Vec2 u = unit(c - a), v = unit(d - c);
            return std::abs(std::atan2(cross2(u, v), dot(u, v)));
        };
        constexpr float sharp = .21f;
        size_t n = p.size();
        if (run.closed) { // begin on a corner
            size_t first = 0;
            for (size_t i = 0; i + 1 < n && !first; ++i)
                if (turn(p[i ? i - 1 : n - 2].second, p[i].second, p[i + 1].second) > sharp) first = i + 1;
            if (first > 1) {
                float lap = p.back().first - p.front().first;
                std::vector<std::pair<float, Vec2>> q;
                for (size_t k = 0; k < n; ++k) {
                    size_t i = first - 1 + k;
                    q.push_back(i < n - 1 ? p[i] : std::pair{p[i - (n - 1)].first + lap, p[i - (n - 1)].second});
                }
                p = std::move(q);
            }
        }
        Track t{.st = {}, .closed = run.closed};
        for (size_t i = 0; i + 1 < n;) {
            size_t j = i + 1;
            while (j + 1 < n && turn(p[j - 1].second, p[j].second, p[j + 1].second) <= sharp) ++j;
            float s0 = p[i].first, span = p[j].first - s0;
            int count = std::max(1, int(std::lround(span / nominal)));
            for (int k = 0; k < count; ++k) {
                float s = s0 + span * k / count;
                size_t e = i;
                while (e + 1 < j && p[e + 1].first < s) ++e;
                float u = (s - p[e].first) / std::max(1e-6f, p[e + 1].first - p[e].first);
                t.st.push_back({.p = p[e].second + (p[e + 1].second - p[e].second) * u, .m = {}, .s = s, .corner = !k && (i || run.closed)});
            }
            i = j;
        }
        t.st.push_back({.p = p.back().second, .m = {}, .s = p.back().first, .corner = run.closed});
        size_t last = t.st.size() - 1;
        for (size_t i = 0; i <= last; ++i) {
            bool before = i || run.closed, after = i < last || run.closed;
            Vec2 d0, d1;
            if (before) d0 = unit(t.st[i].p - t.st[i ? i - 1 : last - 1].p);
            if (after) d1 = unit(t.st[i < last ? i + 1 : 1].p - t.st[i].p);
            if (!before) d0 = d1;
            if (!after) d1 = d0;
            Vec2 m = (left(d0) + left(d1)) / std::max(.35f, 1 + dot(d0, d1));
            t.st[i].m = length(m) > .3f ? m : left(d0);
        }
        return t;
    }

    // How much of a wall still stands, 1 away from a collapsed gap.
    float standing(float s) const {
        if (spec.closed) s -= total * std::floor(s / total);
        for (auto& g : spec.gaps) {
            if (g.kind != GapKind::Collapsed || s <= g.s0 || s >= g.s1) continue;
            float in = std::min(s - g.s0, g.s1 - s), ramp = std::min(.45f * (g.s1 - g.s0), 1.3f);
            float ragged = .16f * gradient_noise(Vec3{s * 2.3f, float(spec.instance_id % 97), 3});
            return clampf(1 - .93f * smoothstep(0, ramp, in) + ragged * smoothstep(0, .3f, in), .03f, 1);
        }
        return 1;
    }

    // 1 where the posts of a fence are down.
    float breached(float s) const {
        if (spec.closed) s -= total * std::floor(s / total);
        for (auto& g : spec.gaps)
            if (g.kind == GapKind::Collapsed && s > g.s0 && s < g.s1) return smoothstep(0, .3f, std::min(s - g.s0, g.s1 - s));
        return 0;
    }

    // Keep ground cover and trunks out of what the line occupies.
    void reserve_track(const Track& t, float half) {
        for (size_t i = 0; i < t.bays(); ++i) {
            Strip strip{t.st[i].p + origin, t.st[i + 1].p + origin, half, !t.closed && i == 0, !t.closed && i + 1 == t.bays()};
            reserve_strip(b, b.near.hard, strip);
            reserve_strip(b, b.paving, strip);
        }
    }

    void finish() {
        for (auto& [_, m] : solids) skins.push_back(std::move(m));
        for (auto& m : skins) {
            if (m.empty()) continue;
            for (size_t i = 0; i < m.positions.size(); ++i) {
                Vec3 p = m.positions[i];
                float h = p.z - ground({p.x, p.y});
                tall = std::max(tall, h);
                m.attrs[i].height_above_ground = std::max(0.f, h);
                m.attrs[i].wear = std::max(m.attrs[i].wear, .12f + .5f * age);
                m.attrs[i].drip_factor = std::max(m.attrs[i].drip_factor, .35f * (1 - std::abs(m.normals[i].z)));
            }
            asset.meshes.push_back(std::move(m));
        }
        for (auto& [_, c] : strands)
            if (!c.empty()) asset.curves.push_back(std::move(c));
        std::erase_if(asset.instances, [](auto& g) { return g.transforms.empty(); });
        auto& meta = b.tile.instances[spec.meta];
        meta.height_m = tall;
        if (asset.meshes.empty() && asset.curves.empty() && asset.instances.empty()) return;
        asset.bounds = geom_ops::compute_asset_bounds(asset);
        b.tile.scene.assets.push_back({&asset, Mat4d::translation(Vec3d(xyz(origin, datum))), {.instance_id = spec.instance_id}});
    }
    void covers(const Track& t, float width) { b.tile.instances[spec.meta].area_m2 += width * (t.end() - t.begin()); }

    // Shared construction ------------------------------------------------------------------------------------------

    Rng rng(std::string_view tag, uint64_t index = 0) const { return Rng(seed.child(tag, index)); }

    template <class Draw> static Prototype model(Draw draw) {
        Prototype p;
        auto& m = p.meshes.emplace_back();
        m.default_part = kFixture;
        draw(Frame{m, kFixture});
        return p;
    }
    // A cast or woven body with colours of its own, and the fittings on it.
    template <class Shade, class Draw> Prototype body(std::string_view name, Shade shade, Draw draw) const {
        Prototype p;
        p.meshes.resize(2);
        for (auto& m : p.meshes) m.default_part = kFixture;
        draw(Frame{p.meshes[0], kFixture}, Frame{p.meshes[1], kFixture});
        paint(p.meshes[0], name, shade);
        std::erase_if(p.meshes, [](auto& m) { return m.empty(); });
        return p;
    }
    // Prism along X. The section runs over (y, z) from the right foot across the top to the left foot.
    static void extrude(Frame f, const std::vector<Vec2>& section, float x0, float x1, M material, int cuts = 1) {
        for (size_t k = 1; k < section.size(); ++k) {
            Vec2 a = section[k - 1], c = section[k];
            f.add(make_grid(cuts, 1, material, f.part, [&](float u, float v) {
                Vec2 q = a + (c - a) * v;
                return Vec3{lerpf(x0, x1, u), q.x, q.y};
            }));
        }
        std::vector<Vec3> cap;
        for (Vec2 q : section) cap.push_back({x0, q.x, q.y});
        f.poly(cap, material);
        for (auto& p : cap) p.x = x1;
        std::reverse(cap.begin(), cap.end());
        f.poly(cap, material);
        Vec2 a = section.front(), c = section.back();
        f.poly({{x0, a.x, a.y}, {x0, c.x, c.y}, {x1, c.x, c.y}, {x1, a.x, a.y}}, material);
    }

    // Drop the stations that a wall this thick would fold over at a corner.
    static Track unfolded(Track t, float half) {
        std::vector<Station> out;
        for (size_t i = 0; i < t.st.size(); ++i) {
            bool keep = true;
            for (size_t c = 0; c < t.st.size() && !t.st[i].corner && keep; ++c) {
                if (!t.st[c].corner) continue;
                float m = length(t.st[c].m), reach = half * std::sqrt(std::max(0.f, m * m - 1));
                keep = length(t.st[i].p - t.st[c].p) > reach * 1.05f + .01f;
            }
            if (keep || i == 0 || i + 1 == t.st.size()) out.push_back(t.st[i]);
        }
        t.st = std::move(out);
        return t;
    }

    // A swept skin. `section` gives the lateral offset and the height above the datum at station i, for v from the right
    // foot over the top to the left foot. Triangles take the material `under` where two corners are marked in `worn`.
    template <class Section> static Mesh swept(const Track& t, int around, M material, Section section, const std::vector<char>* worn = nullptr, M under = {}) {
        int n = int(t.bays());
        auto m = make_grid(n, around, material, kFixture, [&](float u, float v, SurfaceAttrs& a) {
            size_t i = size_t(std::lround(u * n));
            Vec2 q = section(i, v, a);
            return xyz(t.st[i].p + t.st[i].m * q.x, q.y);
        });
        if (t.closed) weld_seam(m, n);
        if (worn)
            for (size_t k = 0; k < m.indices.size(); k += 3)
                m.face_materials.push_back((*worn)[m.indices[k]] + (*worn)[m.indices[k + 1]] + (*worn)[m.indices[k + 2]] > 1 ? under : material);
        return m;
    }
    void cap_ends(const Track& t, const Mesh& m, M material) {
        if (t.closed) return;
        for (size_t end : {size_t(0), t.bays()}) {
            std::vector<Vec3> ring;
            for (size_t j = end; j < m.positions.size(); j += t.st.size()) ring.push_back(m.positions[j]);
            if (end) std::reverse(ring.begin(), ring.end());
            solid().poly(ring, material);
        }
    }

    // Walk one side of a line. The offset line is longer around the outside of a corner than along the inside.
    // step(rng) is the length of the next unit, and place() gets its middle, its direction, its length and its chainage.
    template <class Step, class Place> void lay_side(const Track& t, float lat, float start, Rng& r, Step step, Place place) const {
        for (size_t i = 0; i < t.bays();) {
            size_t j = i + 1;
            while (j < t.bays() && !t.st[j].corner) ++j;
            float run = 0;
            std::vector<float> at{0};
            for (size_t k = i; k < j; ++k) at.push_back(run += length(t.on(k, 1, lat) - t.on(k, 0, lat)));
            float x = -start;
            while (x < run - .02f) {
                float w = step(r), lo = std::max(0.f, x), hi = std::min(run, x + w);
                x += w;
                if (run - hi < .3f * w) hi = run, x = run;
                if (hi - lo < .02f) continue;
                float mid = (lo + hi) / 2;
                size_t k = std::clamp<size_t>(std::upper_bound(at.begin(), at.end(), mid) - at.begin(), 1, at.size() - 1) - 1;
                float u = (mid - at[k]) / std::max(1e-5f, at[k + 1] - at[k]);
                place(t.on(i + k, u, lat), t.dir(i + k), hi - lo, lerpf(t.st[i + k].s, t.st[i + k + 1].s, u), r);
            }
            i = j;
        }
    }

    // Diamond mesh over a panel, each wire hooked into the next. at(x, z) places a point of the panel.
    template <class At> static void diamonds(CurveSet& c, float width, float height, float pitch, float radius, At at) {
        int nx = std::max(2, int(std::lround(width / pitch))), nz = std::max(2, int(std::lround(height / pitch)));
        std::vector<Vec3> p(nz + 1);
        for (int i = 0; i < nx; ++i) {
            for (int j = 0; j <= nz; ++j) p[j] = at(width * (i + ((i + j) & 1)) / nx, height * j / nz);
            strand(c, p, radius);
        }
    }

    // Concertina wire: two counter-wound coils of barbed tape. One metre repeats without a seam.
    size_t razor = SIZE_MAX;
    void razor_wire(const Track& t, const std::vector<float>& z, float diameter = .56f) {
        if (razor == SIZE_MAX) {
            Prototype p;
            CurveSet tape, barbs;
            tape.material = barbs.material = finish(age > .7f ? "rust" : "zinc");
            tape.part = barbs.part = kFixture;
            float rad = diameter / 2;
            constexpr int loops = 4, steps = 26;
            for (float way : {1.f, -1.f}) {
                auto point = [&](float k) {
                    float a = way * kTwoPi * k / steps;
                    return Vec3{k / (loops * steps) + .012f * std::sin(3 * a), std::cos(a) * rad, rad + std::sin(a) * rad};
                };
                std::vector<Vec3> line;
                for (int k = 0; k <= loops * steps; ++k) line.push_back(point(k));
                strand(tape, line, .0045f);
                for (int k = 0; k < 2 * loops * steps; ++k) {
                    Vec3 o = point(k * .5f), along = normalize(point(k * .5f + .2f) - o), out = normalize(o - Vec3{o.x, 0, rad});
                    float side = k & 1 ? 1.f : -1.f;
                    Vec3 spike = normalize(along * side + X * (.8f * way) + out * .5f) * .026f;
                    barbs.add_strand({o - spike * .8f, o, o + spike}, {.0006f, .0042f, .0006f});
                }
            }
            p.curves = {tape, barbs};
            razor = repeat(std::move(p));
        }
        for (size_t i = 0; i < t.bays(); ++i) {
            int n = std::max(1, int(std::lround(t.run(i))));
            Track part;
            part.closed = false;
            for (int k = 0; k <= n; ++k) {
                float u = float(k) / n;
                Station s{.p = t.on(i, u), .m = left(t.dir(i)), .s = 0};
                if (k == 0) s = t.st[i];
                if (k == n) s = t.st[i + 1];
                part.st.push_back(s);
            }
            for (int k = 0; k < n; ++k)
                fit(razor, part, k, lerpf(z[i], z[i + 1], float(k) / n), lerpf(z[i], z[i + 1], float(k + 1) / n), 1);
        }
        for (size_t i = 0; i < z.size(); ++i) tall = std::max(tall, z[i] + diameter - ground(t.st[i].p));
    }

    struct Fence {
        Track t;
        std::vector<Post> posts;
        size_t count() const { return posts.size() - t.closed; } // a closed fence repeats its first post
    };
    std::vector<Fence> fences(float bay) {
        std::vector<Fence> out;
        float fall = rng("fall").chance(.5f) ? 1.f : -1.f;
        size_t serial = 0;
        for (auto& run : runs({GapKind::Gate, GapKind::Missing})) {
            Fence f{.t = track(run, bay), .posts = {}};
            for (auto& g : spec.gaps) { // a breach takes at least one post with it
                if (g.kind != GapKind::Collapsed) continue;
                float mid = (g.s0 + g.s1) / 2, reach = .3f * (g.s1 - g.s0);
                for (float s : {mid, mid + total}) {
                    if (s <= f.t.begin() || s >= f.t.end() || std::any_of(f.t.st.begin(), f.t.st.end(), [&](auto& q) { return std::abs(q.s - s) < reach; })) continue;
                    size_t k = f.t.bay(s);
                    f.t.st.insert(f.t.st.begin() + k + 1, {.p = f.t.at(s), .m = left(f.t.dir(k)), .s = s, .corner = false});
                }
            }
            size_t n = f.t.st.size();
            for (size_t i = 0; i < n; ++i) {
                if (f.t.closed && i + 1 == n) {
                    f.posts.push_back(f.posts.front());
                    break;
                }
                auto r = rng("post", serial++);
                auto& s = f.t.st[i];
                Vec2 lean = r.disk() * (.008f + .085f * age * age), side = unit(s.m);
                float down = breached(s.s) * r.range(1.1f, 1.42f), sway = r.range(-.25f, .25f);
                Vec2 over = side * (fall * std::sin(down)) + f.t.dir(std::min(i, f.t.bays() - 1)) * (sway * std::sin(down));
                f.posts.push_back({.base = seat(s.p), .up = normalize(Vec3{over.x + lean.x, over.y + lean.y, std::cos(down)}),
                                   .along = f.t.dir(std::min(i, f.t.bays() - 1)), .side = s.m, .s = s.s, .corner = s.corner,
                                   .end = !f.t.closed && (i == 0 || i + 1 == n)});
            }
            covers(f.t, .1f);
            for (size_t i = 0; i < f.t.bays(); ++i)
                reserve_strip(b, b.paving, {f.t.st[i].p + origin, f.t.st[i + 1].p + origin, .06f});
            out.push_back(std::move(f));
        }
        return out;
    }
    // A point of the infill between two posts. Its foot follows the ground and its head runs straight.
    Vec3 infill(const Fence& f, size_t i, float u, float h, float H, float lat = 0, float clearance = .012f) const {
        auto &a = f.posts[i], &c = f.posts[i + 1];
        Vec3 p = lerp(a.at(h, lat), c.at(h, lat), u);
        float dip = ground(f.t.on(i, u)) - lerpf(a.base.z, c.base.z, u);
        p.z += dip * (1 - saturate(h / H));
        return rest(p, std::min(clearance, h));
    }

    void timber(Seed key, Vec3 a, Vec3 c, Vec2 half, M material, bool round, float bow = .012f) {
        solid().weathered_timber(key, a, c, half, material, round, bow);
    }

    // Loose pieces of a broken wall, heaped along the breach.
    void rubble(const std::vector<size_t>& models, float per_metre, float half, float size, float sink = .3f) {
        for (size_t g = 0; g < spec.gaps.size(); ++g) {
            auto& gap = spec.gaps[g];
            if (gap.kind != GapKind::Collapsed) continue;
            auto r = rng("rubble", g);
            for (int i = 0, n = int((gap.s1 - gap.s0) * per_metre); i < n; ++i) {
                float s = r.range(gap.s0 + .1f, gap.s1 - .1f), across = r.normal() * .55f;
                Vec2 a = position(s - .05f), c = position(s + .05f);
                float lat = across * (half + .75f);
                Vec2 p = (a + c) * .5f + left(unit(c - a)) * lat;
                float heap = std::exp(-across * across * 1.6f) * .32f * r.uniform();
                float k = size * r.range(.45f, 1.1f), yaw = r.range(0, kTwoPi), tip = r.range(-.7f, .7f), roll = r.range(-.7f, .7f);
                size_t pick = models[r.range_int(0, int(models.size()) - 1)];
                auto state = vary(r, .16f);
                put(pick, Mat4::translation(seat(p, heap + k * (1 - sink) * .4f)) * Mat4::rotation_z(yaw) * Mat4::rotation_y(tip) *
                              Mat4::rotation_x(roll) * Mat4::scale(k), state);
            }
        }
    }
    // Unit rocks for rubble, dry stone and gabions. They are about one metre across.
    std::vector<size_t> rocks(int count, M material, Vec3 shape, int detail = 2, float angular = .28f) {
        std::vector<size_t> out;
        for (int i = 0; i < count; ++i) {
            auto r = rng("rock", asset.prototypes.size());
            float kx = r.range(.88f, 1.12f), ky = r.range(.88f, 1.12f);
            auto m = geom_ops::make_displaced_rock(seed.child("rock_shape", asset.prototypes.size()), shape * Vec3{kx, ky, 1} * .5f,
                                                   {.subdivisions = detail, .fracture_planes = 16, .fracture_strength = angular, .ridge_strength = .1f,
                                                    .micro_roughness = .02f, .flatten_bottom = .1f, .material = material, .part = kFixture});
            Prototype p;
            p.meshes.push_back(std::move(m));
            out.push_back(repeat(std::move(p)));
        }
        return out;
    }

    // Gates --------------------------------------------------------------------------------------------------------

    enum class Leaf { Mesh, Sheet, Board, Picket, Bars, Brush, Boom };

    // Draw one leaf from its hinge along +X, standing on z = 0.
    void leaf(Frame f, Leaf kind, float w, float h, Rng& r, const Mat4& xf) {
        M steel = finish(age > .75f ? "rust" : kind == Leaf::Mesh ? "zinc" : "dark_steel"), wood = finish(age > .4f ? "timber" : "new_timber");
        auto tube_frame = [&](float radius) {
            f.rod({0, 0, 0}, {w, 0, 0}, radius, steel, 12);
            f.rod({0, 0, h}, {w, 0, h}, radius, steel, 12);
            for (float x : {0.f, w}) f.rod({x, 0, -radius}, {x, 0, h + radius}, radius, steel, 12);
        };
        auto latch = [&](float z) {
            f.box({w - .06f, 0, z}, {.16f, .09f, .05f}, steel, .004f);
            f.rod({w - .2f, -.05f, z}, {w + .05f, -.05f, z}, .009f, steel, 8);
        };
        switch (kind) {
        case Leaf::Mesh: {
            tube_frame(.024f);
            f.rod({0, 0, h * .5f}, {w, 0, h * .5f}, .017f, steel, 10);
            f.rod({0, 0, 0}, {w, 0, h * .5f}, .012f, steel, 8);
            diamonds(ribbon(finish("aged_zinc")), w, h, .058f, .0014f, [&](float x, float z) { return xf.transform_point({x, .02f, z}); });
            latch(h * .55f);
            break;
        }
        case Leaf::Sheet: {
            auto colour = text("gate_color", "");
            M paint = colour.empty() ? one_of(r, {"blue", "green", "red", "teal", "cream", "zinc"}) : finish(colour);
            f.box({w / 2, 0, h / 2}, {w - .02f, .006f, h - .02f}, paint, 0);
            for (float z : {.03f, h * .33f, h * .67f, h - .03f}) f.box({w / 2, 0, z}, {w, .045f, .045f}, paint, .003f);
            for (int i = 0, n = std::max(1, int(std::lround(w / .75f))); i <= n; ++i) f.box({w * i / n, 0, h / 2}, {.045f, .046f, h}, paint, .003f);
            for (int i = 0, n = int(w / .16f); i < n; ++i) {
                float x = w * (i + .5f) / n;
                f.rod({x, 0, h}, {x, 0, h + .11f}, .007f, paint, 6, 0, .15f);
            }
            latch(h * .48f);
            break;
        }
        case Leaf::Board: {
            int n = std::max(3, int(std::lround(w / .125f)));
            for (int i = 0; i < n; ++i) {
                float drop = r.range(-.012f, .012f), tint = r.range(-.6f, .6f);
                f.box({w * (i + .5f) / n, 0, h / 2 + drop}, {w / n - .006f, .021f, h}, wood, .002f, tint);
            }
            for (float z : {h * .16f, h * .84f}) f.box({w / 2, .03f, z}, {w, .036f, .1f}, wood, .003f);
            f.beam({.05f, .031f, h * .2f}, {w - .05f, .031f, h * .8f}, .036f, .09f, wood, Y);
            for (float z : {h * .16f, h * .84f}) f.box({w * .28f, .052f, z}, {w * .55f, .006f, .04f}, steel, .001f);
            latch(h * .55f);
            break;
        }
        case Leaf::Picket: {
            auto colour = text("color", "white");
            M paint = finish(colour);
            int n = std::max(3, int(std::lround(w / .12f)));
            for (int i = 0; i < n; ++i) {
                float x = w * (i + .5f) / n;
                f.box({x, 0, h * .47f}, {.07f, .019f, h * .94f}, paint, .002f);
                f.poly({{x - .035f, -.0095f, h * .94f}, {x + .035f, -.0095f, h * .94f}, {x, -.0095f, h}}, paint);
                f.poly({{x + .035f, .0095f, h * .94f}, {x - .035f, .0095f, h * .94f}, {x, .0095f, h}}, paint);
            }
            for (float z : {h * .18f, h * .78f}) f.box({w / 2, .028f, z}, {w, .036f, .085f}, paint, .003f);
            f.beam({.04f, .028f, h * .22f}, {w - .04f, .028f, h * .74f}, .034f, .07f, paint, Y);
            break;
        }
        case Leaf::Bars: {
            tube_frame(.022f);
            for (int i = 1; i < 5; ++i) {
                float z = h * std::pow(i / 5.f, 1.15f);
                f.rod({0, 0, z}, {w, 0, z}, .016f, steel, 10);
            }
            f.rod({0, .024f, 0}, {w * .5f, .024f, h}, .012f, steel, 8);
            f.rod({w * .5f, .024f, h}, {w, .024f, 0}, .012f, steel, 8);
            latch(h * .6f);
            break;
        }
        case Leaf::Brush: {
            auto key = seed.child("brush_gate");
            for (int i = 0; i < 7; ++i) {
                float z0 = r.range(.05f, h), z1 = r.range(.05f, h);
                f.weathered_timber(key.child(i), {-.1f, 0, z0}, {w + .15f, .05f, z1}, {.028f, .028f}, finish("split_timber"), true, .06f);
            }
            for (int i = 0; i < 4; ++i) {
                float x = w * (i + .5f) / 4;
                f.weathered_timber(key.child("upright", i), {x, .05f, .02f}, {x + .08f, .06f, h}, {.025f, .025f}, finish("split_timber"), true, .05f);
            }
            break;
        }
        case Leaf::Boom: break; // see boom()
        }
    }

    // Hang leaves in every gate. Walls bring no post of their own, so they ask for a pair that stands inside the gap.
    void gates(Leaf fallback, float h, std::string_view post = {}, float inset = .05f) {
        constexpr std::array<std::string_view, 7> names{"mesh", "sheet", "board", "picket", "bars", "brush", "boom"};
        auto kind = fallback;
        if (auto wanted = text("gate", ""); !wanted.empty()) {
            auto it = std::find(names.begin(), names.end(), wanted);
            if (it == names.end()) unknown("gate", wanted);
            kind = Leaf(it - names.begin());
        }
        for (size_t g = 0; g < spec.gaps.size(); ++g) {
            auto& gap = spec.gaps[g];
            if (gap.kind != GapKind::Gate) continue;
            auto r = rng("gate", g);
            Vec2 a = position(gap.s0), c = position(gap.s1), along = unit(c - a);
            float width = length(c - a);
            if (width < .3f) continue;
            auto state = text("gate_state", "");
            float roll = r.uniform();
            if (state.empty()) state = roll < .42f ? "open" : roll < .72f ? "ajar" : "closed";
            if (state != "open" && state != "ajar" && state != "closed") unknown("gate_state", state);
            float stand = inset;
            if (!post.empty()) {
                float half = post == "timber" ? .085f : .05f, top = kind == Leaf::Boom ? 1.05f : h + .16f;
                for (Vec2 p : {a + along * half, c - along * half}) {
                    Vec3 foot = seat(p);
                    if (post == "timber") timber(seed.child("gate_post", 2 * g + (p.x == c.x)), foot - Z * .6f, foot + Z * top, {half, half}, finish("split_timber"), true);
                    else {
                        solid().local(Mat4::from_basis(xyz(along), xyz(left(along)), Z, foot)).box({0, 0, top / 2 - .3f}, {2 * half, 2 * half, top + .6f}, finish(age > .75f ? "rust" : "dark_steel"), .006f);
                        solid().local(Mat4::from_basis(xyz(along), xyz(left(along)), Z, foot)).box({0, 0, top + .006f}, {2.3f * half, 2.3f * half, .012f}, finish("dark_steel"), .002f);
                    }
                }
                stand = 2 * half + .025f;
            }
            float clear = width - 2 * stand;
            if (clear < .2f) continue;
            if (kind == Leaf::Boom) {
                float lift = state == "open" ? 1.25f : 0;
                float z = std::max(ground(a), ground(c));
                Mat4 xf = Mat4::from_basis(xyz(along), xyz(left(along)), Z, xyz(a + along * (stand + .3f), z));
                boom(xf, clear - .5f, lift);
                continue;
            }
            int leaves = clear > 2.4f ? 2 : 1;
            float inward = num("gate_swing", 1) < 0 ? -1.f : 1.f;
            for (int k = 0; k < leaves; ++k) {
                Vec2 hinge = k ? c - along * stand : a + along * stand, reach = k ? along * -1.f : along;
                float w = clear / leaves - .012f;
                float swing = state == "closed" ? 0 : state == "ajar" ? r.range(.18f, .6f) : r.range(1.3f, 1.85f);
                if (state == "ajar" && k && r.chance(.6f)) swing = 0;
                swing *= k ? -inward : inward;
                Vec2 d = reach * std::cos(swing) + left(reach) * std::sin(swing);
                float foot = -INFINITY;
                for (int i = 0; i <= 8; ++i) foot = std::max(foot, ground(hinge + d * (w * i / 8)));
                float sag = age * r.range(0, .03f);
                Vec3 x = normalize(xyz(d, -sag));
                Mat4 xf = Mat4::from_basis(x, xyz(left(d)), Z, xyz(hinge, foot + .06f + sag * w));
                leaf(solid().local(xf), kind, w, h - .08f, r, xf);
                for (float z : {h * .2f, h * .75f}) solid().local(xf).rod({-stand * .6f, 0, z}, {.01f, 0, z}, .013f, finish("dark_steel"), 8);
            }
        }
    }
    void boom(const Mat4& xf, float w, float lift) {
        auto f = solid().local(xf);
        M steel = finish("dark_steel");
        float z = 1.02f;
        f.box({0, .16f, .15f}, {.26f, .1f, 1.9f}, steel, .008f);
        f.rod({0, .12f, z}, {0, -.07f, z}, .03f, steel, 12);
        auto arm = f.local(Mat4::translation({0, 0, z}) * Mat4::rotation_y(-lift));
        int bands = std::max(4, int(std::lround(w / .5f)));
        for (int i = 0; i < bands; ++i)
            arm.rod({w * i / bands, 0, 0}, {w * (i + 1) / bands, 0, 0}, .042f, finish(i & 1 ? "white" : "red"), 14);
        arm.rod({-1, 0, 0}, {0, 0, 0}, .046f, steel, 14);
        arm.box({-.88f, 0, 0}, {.3f, .24f, .34f}, finish("concrete"), .012f);
        f.box({w + .08f, .1f, .1f}, {.09f, .06f, 1.84f}, steel, .004f);
        f.box({w + .08f, 0, z - .07f}, {.09f, .16f, .04f}, steel, .004f);
    }
    [[noreturn]] void unknown(const char* key, const std::string& value) const {
        throw std::runtime_error("linears " + std::to_string(spec.instance_id) + " style." + key + " does not know " + value);
    }

    // Fences -------------------------------------------------------------------------------------------------------

    void chain_link() {
        float H = height(2.1f);
        M steel = finish(text("color", age > .82f ? "rust" : "zinc")), mesh = finish(text("color", age > .6f ? "rust" : "aged_zinc"));
        bool razor_top = on("razor_wire"), barbed_top = on("barbed_top");
        size_t serial = 0;
        for (auto& f : fences(num("bay_m", 2.7f))) {
            for (size_t i = 0; i < f.count(); ++i) {
                auto& p = f.posts[i];
                bool heavy = p.corner || p.end;
                float rad = heavy ? .038f : .026f;
                auto s = solid();
                s.rod(p.at(-.6f), p.at(H + .03f), rad, steel, 16);
                s.rod(p.at(H + .025f), p.at(H + .06f), rad * 1.12f, steel, 16, 0, .55f);
                Vec3 foot = seat({p.base.x, p.base.y}, -.05f);
                s.rod(foot, foot + Z * .075f, .12f, finish("concrete"), 14, 0, .82f);
                if (heavy)
                    for (int k = 0; k < 5; ++k) s.rod(p.at(H * (k + .5f) / 5 - .011f), p.at(H * (k + .5f) / 5 + .011f), rad + .005f, steel, 14);
                if (razor_top || barbed_top)
                    for (float way : {-1.f, 1.f})
                        if (razor_top || way > 0) s.beam(p.at(H), p.at(H + .32f, .3f * way), .03f, .006f, steel, xyz(p.along));
            }
            for (size_t i = 0; i < f.t.bays(); ++i) {
                auto r = rng("mesh", serial++);
                float w = f.t.run(i), slack = .012f + .07f * age * age;
                Vec3 q = r.unit_sphere() * 31;
                auto s = solid();
                for (int k = 0; k < 4; ++k) // the rail follows a fallen fence to the ground
                    s.rod(infill(f, i, k / 4.f, H, H), infill(f, i, (k + 1) / 4.f, H, H), .021f, steel, 12);
                auto fabric = [&](float x, float z) {
                    float u = x / w, belly = std::sin(kPi * u) * std::sin(kPi * std::min(1.f, z / H));
                    float bulge = slack * belly * (1 + gradient_noise(q + Vec3{x * 1.4f, z * 1.4f, 0}));
                    // Passing under a fence leaves its bottom edge curled.
                    float lift = age * .24f * std::exp(-z * 5) * smoothstep(.25f, .6f, gradient_noise(q + Vec3{x * .9f, 7, 0}));
                    return infill(f, i, u, .035f + z * (H - .05f) / H, H, .029f + bulge + lift) + Z * lift;
                };
                auto line = [&](float z, float radius) {
                    std::vector<Vec3> p;
                    for (int k = 0; k <= 8; ++k) p.push_back(fabric(w * k / 8, z));
                    strand(wire(steel), p, radius);
                };
                line(.02f, .0022f);
                line(H * .5f, .0016f);
                if (on("bottom_rail")) s.rod(infill(f, i, 0, .06f, H), infill(f, i, 1, .06f, H), .021f, steel, 12);
                diamonds(ribbon(mesh), w, H, num("mesh_m", .058f), .0014f, fabric);
                if (barbed_top)
                    for (int k = 0; k < 3; ++k) {
                        float up = .12f + .09f * k;
                        barbed(f.posts[i].at(H + up, up * .94f), f.posts[i + 1].at(H + up, up * .94f), .01f, r);
                    }
            }
            if (razor_top) {
                std::vector<float> z;
                for (auto& p : f.posts) z.push_back(p.at(H + .02f).z);
                razor_wire(f.t, z, .5f);
            }
        }
        gates(Leaf::Mesh, H);
    }

    // Two twisted strands with a four-point barb every hand's breadth.
    void barbed(Vec3 a, Vec3 c, float sag, Rng& r) {
        M steel = finish(age > .45f ? "rust" : "zinc");
        float span = length(c - a);
        auto at = [&](float t) {
            Vec3 p = lerp(a, c, t) - Z * (4 * sag * t * (1 - t));
            return rest(p, .015f);
        };
        std::vector<Vec3> line;
        int n = std::max(4, int(span / .4f));
        for (int i = 0; i <= n; ++i) line.push_back(at(float(i) / n));
        strand(wire(steel), line, .0019f);
        auto& spikes = ribbon(steel);
        for (float x = r.range(.03f, .12f); x < span; x += .127f) {
            Vec3 o = at(x / span), u = r.unit_sphere(), v = r.unit_sphere();
            spikes.add_strand({o - u * .017f, o, o + u * .017f}, {.0004f, .0019f, .0004f});
            spikes.add_strand({o - v * .017f, o, o + v * .017f}, {.0004f, .0019f, .0004f});
        }
    }

    void barbed_wire() {
        float H = height(1.25f);
        int count = std::clamp(int(num("strands", 5)), 2, 10);
        bool steel_posts = text("post", "timber") == "steel";
        size_t serial = 0;
        for (auto& f : fences(num("bay_m", 3.8f))) {
            for (size_t i = 0; i < f.count(); ++i) {
                auto& p = f.posts[i];
                auto r = rng("stake", serial);
                auto key = seed.child("stake_shape", serial++);
                bool heavy = p.corner || p.end;
                float top = H + r.range(.05f, .16f), rad = heavy ? .075f : r.range(.042f, .058f);
                if (steel_posts && !heavy) {
                    M green = finish(age > .6f ? "rust" : "post_green");
                    auto s = solid();
                    s.beam(p.at(-.5f), p.at(top), .035f, .005f, green, xyz(p.along));
                    s.beam(p.at(-.5f, -.016f), p.at(top, -.016f), .005f, .032f, green, xyz(p.along));
                    for (float z = .15f; z < top; z += .055f) s.box(p.at(z, .006f), {.012f, .012f, .012f}, green, .002f);
                } else timber(key, p.at(-.6f), p.at(top), {rad, rad}, finish("split_timber"), true, .018f);
                if (!heavy) continue;
                for (int way : {-1, 1}) { // braced against the pull of the wire
                    size_t j = way > 0 ? i : (i ? i - 1 : f.t.closed ? f.t.bays() - 1 : i);
                    if ((way < 0 && i == 0 && !f.t.closed) || j >= f.t.bays() || standing(p.s) < .9f) continue;
                    float reach = std::min(.45f, 1.5f / f.t.run(j)), u = way > 0 ? reach : 1 - reach;
                    Vec3 foot = infill(f, j, u, 0, H);
                    timber(key.child("brace", way + 1), foot - Z * .18f, p.at(H * .78f), {.036f, .036f}, finish("split_timber"), true, .02f);
                }
            }
            for (size_t i = 0; i < f.t.bays(); ++i) {
                auto r = rng("wires", serial++);
                auto &a = f.posts[i], &c = f.posts[i + 1];
                for (int k = 0; k < count; ++k) {
                    float h = lerpf(.2f, H - .03f, float(k) / (count - 1)), sag = r.range(.008f, .022f) + age * r.range(.01f, .13f);
                    float parted = r.uniform();
                    Vec3 from = a.at(h, .05f), to = c.at(h, .05f);
                    if (parted < .1f * age * age) { // hangs to the ground from one post
                        Vec3 end = rest(lerp(from, to, r.range(.35f, .7f)) - Z * 3, .02f);
                        barbed(from, end, .1f, r);
                        continue;
                    }
                    barbed(from, to, std::min(sag, h * .6f), r);
                    for (auto* p : {&a, &c}) solid().rod(p->at(h - .012f, .045f), p->at(h + .012f, .062f), .004f, finish("zinc"), 6);
                }
                for (int k = 1; k < 3; ++k) { // droppers keep the strands apart
                    if (!on("droppers", true)) break;
                    float u = k / 3.f + r.range(-.04f, .04f), tip = r.range(-.03f, .03f);
                    timber(seed.child("dropper", serial * 4 + k), infill(f, i, u, .07f, H, .055f), infill(f, i, u + tip, H - .02f, H, .055f), {.014f, .014f}, finish("split_timber"), true, .012f);
                }
            }
        }
        gates(Leaf::Bars, H);
    }

    void split_rail() {
        float H = height(1.2f);
        int rails = std::clamp(int(num("rails", H > 1.3f ? 4 : 3)), 1, 6);
        M wood = finish("split_timber");
        size_t serial = 0;
        for (auto& f : fences(num("bay_m", 2.8f))) {
            for (size_t i = 0; i < f.count(); ++i) {
                auto& p = f.posts[i];
                auto r = rng("size", serial);
                float w = r.range(.062f, .08f), top = H + r.range(.04f, .13f);
                timber(seed.child("post", serial++), p.at(-.65f), p.at(top), {w, w * .85f}, wood, false, .02f);
            }
            for (size_t i = 0; i < f.t.bays(); ++i) {
                float w = f.t.run(i);
                for (int k = 0; k < rails; ++k) {
                    auto r = rng("rail", serial);
                    auto key = seed.child("rail_shape", serial++);
                    if (r.chance(.12f * age)) continue;
                    float h = H * (k + .72f) / rails - .06f, over = .11f / w, lat = i & 1 ? .028f : -.028f;
                    float da = r.range(-.035f, .035f), dc = r.range(-.035f, .035f);
                    if (r.chance(.13f * age)) (r.chance(.5f) ? da : dc) = -h + .05f; // out of its mortise
                    float y = r.range(.045f, .066f), z = r.range(.034f, .05f);
                    auto &a = f.posts[i], &c = f.posts[i + 1];
                    Vec3 from = a.at(h + da, lat), to = c.at(h + dc, lat), d = (to - from) * over;
                    // Rails reach through the posts, but a corner post takes them only to its middle.
                    timber(key, rest(from - (a.corner || a.end ? Vec3{} : d), .04f), rest(to + (c.corner || c.end ? Vec3{} : d), .04f), {z, y}, wood, false, .045f);
                }
            }
        }
        gates(Leaf::Bars, H);
    }

    // Boards or pickets: one plank stands on z = 0 and is a metre tall.
    std::vector<size_t> planks(float w, float thick, std::string_view top, const std::vector<M>& materials) {
        std::vector<size_t> out;
        float peak = top == "pointed" ? .055f : top == "round" ? .045f : top == "dog_ear" ? .025f : 0;
        for (M material : materials)
            for (int v = 0; v < 3; ++v) {
                auto r = rng("plank", asset.prototypes.size());
                float warp = r.range(-.006f, .006f), tint = r.range(-.4f, .4f), half = w / 2, t = thick / 2;
                std::vector<Vec2> s{{-half, 0}, {half, 0}};
                if (top == "pointed") s.insert(s.end(), {{half, 1 - peak}, {0, 1}, {-half, 1 - peak}});
                else if (top == "dog_ear") s.insert(s.end(), {{half, 1 - peak}, {half * .62f, 1}, {-half * .62f, 1}, {-half, 1 - peak}});
                else if (top == "round") for (int k = 0; k <= 8; ++k) s.push_back({half * std::cos(kPi * k / 8), 1 - peak + peak * std::sin(kPi * k / 8)});
                else s.insert(s.end(), {{half, 1}, {-half, 1}});
                out.push_back(repeat(model([&](Frame f) {
                    float lift = 0;
                    for (float y : {-t, t}) {
                        std::vector<Vec3> face;
                        for (Vec2 q : s) face.push_back({q.x, y + warp * std::sin(kPi * q.y) + lift, q.y});
                        if (y > 0) std::reverse(face.begin(), face.end());
                        f.poly(face, material, tint);
                    }
                    for (size_t k = 1; k <= s.size(); ++k) {
                        Vec2 a = s[k - 1], c = s[k % s.size()];
                        float ya = warp * std::sin(kPi * a.y), yc = warp * std::sin(kPi * c.y);
                        f.poly({{a.x, -t + ya, a.y}, {a.x, t + ya, a.y}, {c.x, t + yc, c.y}, {c.x, -t + yc, c.y}}, material, tint - .1f);
                    }
                })));
            }
        return out;
    }
    void plank(size_t group, const Fence& f, size_t i, float u, float h0, float h1, float H, float lat, float tilt, const InstanceState& state) {
        Vec3 a = infill(f, i, u, h0, H, lat), c = infill(f, i, u, h1, H, lat), up = c - a;
        Vec3 x = normalize(xyz(f.t.dir(i))), y = normalize(cross(normalize(up), x));
        put(group, Mat4::from_basis(cross(y, normalize(up)), y, up, a) * Mat4::rotation_y(tilt), state);
        tall = std::max(tall, c.z - ground({c.x, c.y}));
    }

    void picket() {
        float H = height(1.05f), w = num("picket_m", .075f), gap = num("gap_m", .05f);
        M paint = finish(text("color", "white")), bare = finish("timber");
        auto top = text("top", "pointed");
        if (top != "pointed" && top != "dog_ear" && top != "round" && top != "flat") unknown("top", top);
        auto sound = planks(w, .019f, top, {paint}), worn = planks(w, .019f, top, {bare});
        size_t serial = 0;
        for (auto& f : fences(num("bay_m", 2.3f))) {
            for (size_t i = 0; i < f.count(); ++i) {
                auto& p = f.posts[i];
                auto s = solid();
                s.beam(p.at(-.55f), p.at(H + .07f), .095f, .095f, paint, xyz(p.along), .005f);
                s.beam(p.at(H + .07f), p.at(H + .09f), .125f, .125f, paint, xyz(p.along), .006f);
                Vec3 e = p.at(H + .09f), x = xyz(p.along) * .05f, y = xyz(left(p.along)) * .05f, tip = p.at(H + .135f);
                for (int k = 0; k < 4; ++k) {
                    Vec3 q[] = {e - x - y, e + x - y, e + x + y, e - x + y};
                    s.poly({q[k], q[(k + 1) % 4], tip}, paint);
                }
            }
            for (size_t i = 0; i < f.t.bays(); ++i) {
                auto r = rng("pickets", serial++);
                for (float h : {H * .2f, H * .76f}) solid().beam(infill(f, i, 0, h, H), infill(f, i, 1, h, H), .038f, .085f, paint, Z, .003f);
                float run = f.t.run(i);
                int n = std::max(2, int(std::lround((run - .1f) / (w + gap))));
                for (int k = 0; k < n; ++k) {
                    float x = .05f + (run - .1f) * (k + .5f) / n, tilt = r.normal() * (.004f + .035f * age), h = H + r.range(-.008f, .008f) - age * r.uniform() * .03f;
                    bool gone = r.chance(.16f * age * age), snapped = r.chance(.05f * age), peeled = r.chance(1.1f * (age - .35f));
                    size_t pick = r.range_int(0, 2);
                    auto state = vary(r, .03f + .1f * age);
                    if (gone) continue;
                    plank((peeled ? worn : sound)[pick], f, i, x / run, .05f, snapped ? h * .55f : h, H, .029f, tilt, state);
                }
            }
        }
        gates(Leaf::Picket, H);
    }

    void privacy_wood() {
        float H = height(1.85f);
        bool stepped = on("stepped"), capped = on("cap_rail", true);
        M wood = finish(text("color", age > .35f ? "timber" : "new_timber"));
        auto top = text("top", "flat");
        auto boards = planks(1, .018f, top, {wood}); // scaled to the width of each board
        size_t serial = 0;
        for (auto& f : fences(num("bay_m", 2.4f))) {
            for (size_t i = 0; i < f.count(); ++i) {
                auto& p = f.posts[i];
                float above = 0;
                if (stepped)
                    for (size_t j : {i ? i - 1 : i, std::min(i, f.t.bays() - 1)})
                        above = std::max(above, std::max(f.posts[j].base.z, f.posts[j + 1].base.z) - p.base.z);
                solid().beam(p.at(-.65f), p.at(H + above + (capped ? -.02f : .05f)), .092f, .092f, wood, xyz(p.along), .005f, -.2f);
            }
            for (size_t i = 0; i < f.t.bays(); ++i) {
                auto r = rng("boards", serial++);
                float run = f.t.run(i), za = f.posts[i].base.z, zc = f.posts[i + 1].base.z, high = std::max(za, zc);
                // A stepped bay is level, so its low end stands taller.
                auto head = [&](float u) { return stepped ? H + high - lerpf(za, zc, u) : H; };
                for (float h : {.25f, H * .5f, H - .2f})
                    solid().beam(infill(f, i, 0, stepped ? h + high - za : h, H, -.03f), infill(f, i, 1, stepped ? h + high - zc : h, H, -.03f), .038f, .088f, wood, Z, .003f, -.15f);
                if (capped) solid().beam(f.posts[i].at(head(0) + .012f), f.posts[i + 1].at(head(1) + .012f), .14f, .028f, wood, Z, .003f, .1f);
                for (float x = .004f; x < run - .03f;) {
                    float w = std::min(r.range(.125f, .148f), run - .004f - x), u = (x + w / 2) / run;
                    float tilt = r.normal() * .012f * age, drop = age * r.uniform() * .035f;
                    bool gone = r.chance(.09f * age * age);
                    size_t pick = r.range_int(0, int(boards.size()) - 1);
                    auto state = vary(r, .09f + .1f * age);
                    x += w + .004f;
                    if (gone) continue;
                    Vec3 a = infill(f, i, u, .045f, H, .001f), c = infill(f, i, u, head(u) - drop, H, .001f);
                    Vec3 up = c - a, d = xyz(f.t.dir(i)), y = normalize(cross(normalize(up), d));
                    put(boards[pick], Mat4::from_basis(cross(y, normalize(up)) * w, y, up, a) * Mat4::rotation_y(tilt), state);
                }
            }
        }
        gates(Leaf::Board, H);
    }

    // "zinc:3,rust:2,blue:1"
    std::vector<std::pair<std::string, float>> mix(const char* key, const char* fallback) const {
        std::vector<std::pair<std::string, float>> out;
        std::stringstream list(text(key, fallback));
        for (std::string item; std::getline(list, item, ',');) {
            auto colon = item.find(':');
            auto name = item.substr(0, colon);
            float weight = 1;
            if (colon != std::string::npos) {
                auto [end, error] = std::from_chars(item.data() + colon + 1, item.data() + item.size(), weight);
                if (error != std::errc{} || end != item.data() + item.size() || !(weight >= 0)) unknown(key, item);
            }
            out.push_back({name, weight});
        }
        float sum = 0;
        for (auto& [_, w] : out) sum += w;
        if (!(sum > 0)) unknown(key, text(key, fallback));
        return out;
    }

    void corrugated_sheet() {
        float H = height(2);
        auto palette = mix("panel_mix", "zinc:4,rust:3,blue:.7,green:.5,cream:.4,red:.4");
        struct Sheet { size_t group; float weight, width; };
        std::vector<Sheet> sheets;
        for (auto& [name, weight] : palette)
            for (int v = 0; v < 3; ++v) {
                auto key = seed.child("sheet", asset.prototypes.size());
                Rng r(key);
                float w = r.chance(.3f) ? .66f : .84f, rust = clampf(age * r.range(.35f, 1.15f), 0, 1);
                if (name == "rust") rust = 1;
                size_t g = repeat(model([&](Frame f) {
                    // Drawn lying down with its ridges along Y, then stood up so that they run up the fence.
                    f.local(Mat4::from_basis(X, Z, -Y, {0, 0, .5f * H})).corrugated_sheet(key.child("skin"), w, H, finish(name), finish("rust"), {.pitch = .076f, .amplitude = .0095f, .curl = .012f + .03f * age, .rust = rust});
                }));
                sheets.push_back({g, weight / 3, w});
            }
        float all = 0;
        for (auto& s : sheets) all += s.weight;
        M wood = finish("split_timber"), nail = finish("dark_steel");
        size_t serial = 0;
        for (auto& f : fences(num("bay_m", 2))) {
            for (size_t i = 0; i < f.count(); ++i) {
                auto& p = f.posts[i];
                auto r = rng("pole", serial);
                float rad = r.range(.036f, .055f), over = r.range(-.12f, .28f);
                bool sawn = r.chance(.35f);
                timber(seed.child("pole_shape", serial++), p.at(-.6f, -.055f), p.at(H + over, -.055f), {rad, rad * (sawn ? .7f : 1)}, wood, !sawn, .03f);
            }
            float fence_top = 0;
            for (size_t i = 0; i < f.t.bays(); ++i) {
                auto r = rng("sheets", serial++);
                float run = f.t.run(i);
                for (int k = 0; k < 3; ++k) {
                    float a = r.range(-.05f, .05f), c = r.range(-.05f, .05f), h = H * (.16f + .34f * k);
                    timber(seed.child("rail", serial * 4 + k), infill(f, i, 0, h + a, H, -.022f), infill(f, i, 1, h + c, H, -.022f), {.017f, .03f}, wood, false, .014f);
                }
                for (float x = -.03f; x < run - .06f;) {
                    float pick = r.range(0, all);
                    size_t n = 0;
                    while (n + 1 < sheets.size() && (pick -= sheets[n].weight) > 0) ++n;
                    auto& sheet = sheets[n];
                    float w = std::min(sheet.width, run + .03f - x), u = clampf((x + w / 2) / run, 0, 1);
                    float tilt = r.normal() * (.006f + .02f * age), rise = r.range(-.05f, .05f) - .05f * age * r.uniform(), stretch = r.range(.92f, 1.06f);
                    float lap = r.range(0, .008f), flip = r.chance(.5f) ? -1.f : 1.f;
                    bool gone = r.chance(.05f * age * age);
                    auto state = vary(r, .16f);
                    x += w - .07f;
                    if (gone) continue;
                    Vec3 a = infill(f, i, u, .02f, H, .008f + lap) - Z * .05f, c = infill(f, i, u, H, H, .008f + lap);
                    Vec3 up = (c - a) / H * stretch, d = xyz(f.t.dir(i)), y = normalize(cross(normalize(up), d));
                    Vec3 dx = cross(y, normalize(up));
                    if (standing(f.posts[i].s) > .98f && standing(f.posts[i + 1].s) > .98f) // rake along the slope
                        dx = normalize(dx + Z * dot(normalize(f.posts[i + 1].base - f.posts[i].base), Z) * .8f);
                    put(sheet.group, Mat4::from_basis(dx * (w / sheet.width), y * flip, up, a + Z * rise) * Mat4::rotation_y(tilt), state);
                    fence_top = std::max(fence_top, H + rise);
                    for (float h : {H * .17f, H * .5f, H * .83f})
                        for (float e : {-.3f, .1f, .38f}) {
                            Vec3 q = a + d * (e * w) + up * h + y * .022f + Z * rise;
                            solid().rod(q, q + y * .004f, .009f, nail, 6);
                        }
                }
            }
            tall = std::max(tall, fence_top);
        }
        gates(Leaf::Sheet, H - .1f);
    }

    void thorn_brush() {
        float H = height(1.5f), depth = num("depth_m", .95f);
        std::vector<size_t> clumps;
        for (int v = 0; v < 6; ++v) {
            auto r = rng("clump", v);
            Prototype p;
            CurveSet wood, twig, thorn;
            wood.type = twig.type = CurveSet::CurveType::RoundBSpline;
            wood.material = finish("thorn_dark");
            twig.material = thorn.material = finish("thorn");
            wood.part = twig.part = thorn.part = 12;
            for (int k = 0; k < 30; ++k) {
                // Cut branches lie butt outward in a heap, so they lean every way and arch over.
                float yaw = r.range(0, kTwoPi), out = r.range(.15f, .62f), up = r.range(.25f, 1), reach = r.range(.55f, 1);
                Vec2 d{std::cos(yaw), std::sin(yaw)};
                Vec3 a = xyz(d * -out * .8f, r.range(-.05f, .3f)), tip = xyz(d * reach * .72f, up), bend = r.unit_sphere() * .16f;
                std::vector<Vec3> line;
                std::vector<float> radius;
                float thick = r.range(.006f, .017f);
                for (int i = 0; i <= 7; ++i) {
                    float t = i / 7.f;
                    Vec3 crook = r.unit_sphere() * .028f;
                    line.push_back(lerp(a, tip, t) + bend * std::sin(kPi * t) + Z * (.2f * std::sin(kPi * t * .8f)) + crook);
                    radius.push_back(thick * (1 - .75f * t));
                }
                wood.add_strand(line, radius, r.range(-.5f, .5f));
                for (int j = 0; j < 8; ++j) {
                    int i = r.range_int(1, 6);
                    Vec3 o = lerp(line[i], line[i + 1], r.uniform()), along = normalize(line[i + 1] - line[i]), side = r.unit_sphere();
                    Vec3 dir = normalize(along * .7f + side);
                    float len = r.range(.14f, .42f);
                    std::vector<Vec3> branch{o};
                    for (int q = 1; q <= 4; ++q) {
                        Vec3 crook = r.unit_sphere() * .02f;
                        branch.push_back(o + dir * (len * q / 4) + Z * (-.03f * q * q / 16) + crook);
                    }
                    float tint = r.range(-.6f, .6f);
                    twig.add_strand(branch, {.0034f, .003f, .0024f, .0018f, .001f}, tint);
                    for (int q = 0; q < 9; ++q) {
                        int s = r.range_int(0, 3);
                        Vec3 base = lerp(branch[s], branch[s + 1], r.uniform()), spike = r.unit_sphere() * r.range(.025f, .06f);
                        thorn.add_strand({base, base + spike}, {.0016f, .0003f}, .7f);
                    }
                }
            }
            p.curves = {wood, twig, thorn};
            clumps.push_back(repeat(std::move(p)));
        }
        size_t serial = 0;
        for (auto& run : runs({GapKind::Gate, GapKind::Missing})) {
            auto t = track(run, 1);
            covers(t, depth);
            reserve_track(t, depth * .4f);
            for (int row = 0; row < 3; ++row) {
                auto r = rng("row", serial++);
                float lat = (row - 1) * depth * .27f;
                lay_side(t, lat, r.range(0, .3f), r, [&](Rng& q) { return q.range(.26f, .4f); },
                         [&](Vec2 p, Vec2, float, float s, Rng& q) {
                             float stand = .25f + .75f * standing(s), k = H * stand * q.range(.72f, 1.02f) * (row == 1 ? 1.f : .8f) * (1 - .25f * age * q.uniform());
                             float yaw = q.range(0, kTwoPi), wide = depth * q.range(.62f, .85f);
                             size_t pick = q.range_int(0, int(clumps.size()) - 1);
                             auto state = vary(q, .2f);
                             put(clumps[pick], Mat4::translation(seat(p, -.04f)) * Mat4::rotation_z(yaw) * Mat4::scale({wide, wide, k * .8f}), state);
                             tall = std::max(tall, k);
                         });
            }
            for (size_t i = 0; i < t.st.size() - t.closed; ++i) { // stakes pin the heap
                auto r = rng("stake", serial++);
                Vec2 p = t.st[i].p + t.st[i].m * (r.range(-.3f, .3f) * depth), lean = r.disk() * .2f;
                float h = H * r.range(.85f, 1.2f);
                if (standing(t.st[i].s) > .7f) timber(seed.child("stake_shape", serial), seat(p, -.4f), seat(p, h) + xyz(lean), {.024f, .024f}, finish("split_timber"), true, .04f);
            }
        }
        gates(Leaf::Brush, H * .9f, "timber");
    }

    // Walls --------------------------------------------------------------------------------------------------------

    // A bank of spoil where a wall has come down. It runs in under the ends that still stand.
    void spoil(float half, float h, std::string_view name) {
        for (size_t g = 0; g < spec.gaps.size(); ++g) {
            auto& gap = spec.gaps[g];
            if (gap.kind != GapKind::Collapsed) continue;
            Vec3 q = Rng(seed.child("spoil", g)).unit_sphere() * 23;
            float s0 = gap.s0 - .7f, s1 = gap.s1 + .7f, reach = half + 1.05f;
            if (!spec.closed) s0 = std::max(0.f, s0), s1 = std::min(total, s1);
            else if (s0 < 0) s0 += total, s1 += total;
            auto t = unfolded(track(cut(s0, s1), .1f), reach);
            auto m = swept(t, 34, finish(name), [&](size_t i, float v, SurfaceAttrs&) {
                auto& st = t.st[i];
                float lat = (2 * v - 1) * reach, across = std::abs(lat) / reach, ends = smoothstep(0, .75f, std::min(st.s - s0, s1 - st.s));
                float lump = gradient_noise(q + Vec3{st.s * 1.7f, lat * 1.7f, 0});
                float clod = .5f * gradient_noise(q + Vec3{st.s * 5, lat * 5, 3}) + .35f * gradient_noise(q + Vec3{st.s * 12, lat * 12, 6});
                float z = h * ends * (1 - smoothstep(.05f, .82f, across + .3f * lump)) * (1 + .5f * lump + .55f * clod);
                return Vec2{lat, ground(st.p + st.m * lat) + z - .03f};
            });
            paint(m, name, [&](Vec3 p, Vec3 rgb) { return rgb * std::max(.3f, .66f + .6f * fbm(q + p * 3, 4)); });
            skins.push_back(std::move(m));
        }
    }

    void mud_wall() {
        float H = height(2), foot = num("thickness_m", .42f) / 2, head = foot * .68f, round = head * .9f;
        M earth = finish(text("render", "adobe")), brick = finish("mudbrick");
        constexpr int side = 18, cope = 7, around = 2 * side + cope;
        std::vector<size_t> bricks;
        for (int v = 0; v < 4; ++v) bricks.push_back(repeat(model([&](Frame f) {
            auto r = rng("brick", v);
            auto m = geom_ops::make_beveled_box({.148f, .05f, .044f}, .009f, brick, kFixture);
            Vec3 q = r.unit_sphere() * 9;
            for (auto& p : m.positions) p += Vec3(gradient_noise(q + p * 14), gradient_noise(q + p * 14 + Vec3{5, 0, 0}), gradient_noise(q + p * 14 + Vec3{0, 5, 0})) * .007f;
            f.add(m, r.range(-.5f, .5f));
        })));
        Vec3 q = rng("relief").unit_sphere() * 37;
        // Render falls off the weather side first, low down and under the coping.
        auto spalled = [&](float s, float h, float way) {
            float low = std::exp(-h * h / .12f), high = std::exp(-(H - h) * (H - h) / .05f);
            return fbm(q + Vec3{s * .55f, h * .8f, way * 9}, 4) + .34f * low + .2f * high - lerpf(.8f, 0, age);
        };
        for (auto& run : runs({GapKind::Gate, GapKind::Missing})) {
            auto t = unfolded(track(run, std::clamp(total / 700, .1f, .3f)), foot);
            covers(t, 2 * foot);
            reserve_track(t, foot);
            auto crest = [&](size_t i) {
                auto& s = t.st[i];
                Vec2 a = t.st[i ? i - 1 : 0].p, c = t.st[std::min(i + 1, t.st.size() - 1)].p;
                float slump = .035f * gradient_noise(q + Vec3{s.s * .7f, 0, 4}) + .5f * age * std::min(0.f, fbm(q + Vec3{s.s * .4f, 0, 11}, 3)) + .1f * age * gradient_noise(q + Vec3{s.s * 2.6f, 0, 2});
                return (ground(a) + ground(c)) / 2 + std::max(.12f, (H + slump) * standing(s.s));
            };
            std::vector<char> bare;
            auto skin = swept(t, around, earth, [&](size_t i, float v, SurfaceAttrs& a) {
                auto& s = t.st[i];
                int j = int(std::lround(v * around));
                float top = crest(i), lat, z;
                if (j > side && j < side + cope) {
                    float th = kPi * (j - side) / cope;
                    lat = -head * std::cos(th);
                    z = top - round + round * std::sin(th);
                    bare.push_back(age > .8f);
                } else {
                    float way = j <= side ? -1.f : 1.f, k = j <= side ? float(j) / side : float(around - j) / side;
                    float base = ground(s.p + s.m * (way * foot)) - .3f, eaves = top - round;
                    z = lerpf(base, eaves, k);
                    float h = z - base - .3f, open = spalled(s.s, h, way), up = saturate(h / H);
                    float splash = (.02f + .085f * age) * std::exp(-(h - .16f) * (h - .16f) / .02f) * (.7f + gradient_noise(q + Vec3{s.s * 1.1f, 1, way}));
                    lat = lerpf(foot, head, up) - splash - .028f * smoothstep(-.02f, .05f, open) + .02f * gradient_noise(q + Vec3{s.s * 2.1f, h * 2.1f, way * 5}) +
                          .009f * gradient_noise(q + Vec3{s.s * 7, h * 7, way * 5});
                    lat *= way;
                    bare.push_back(open > .015f);
                    a.moisture = .25f * std::exp(-std::max(0.f, h) / .2f);
                    a.drip_factor = saturate(.5f + fbm(q + Vec3{s.s * 6, h * .4f, way}, 3)) * up;
                    a.ao = 1 - .5f * smoothstep(0, .06f, open);
                }
                a.color_jitter = clampf(.9f * fbm(q + Vec3{s.s * 1.2f, z * 1.6f, 8}, 3), -1, 1);
                return Vec2{lat, z};
            }, &bare, brick);
            cap_ends(t, skin, earth);
            auto name = text("render", "adobe");
            size_t k = 0;
            paint(skin, name, [&](Vec3 p, Vec3 rgb) {
                float h = p.z - ground({p.x, p.y}), old = .35f + .65f * age;
                Vec3 c = grime(rgb, p, h, q, .3f + .5f * age);
                float crack = 1 - smoothstep(0, .035f, std::abs(fbm(q + p * 1.7f + Vec3{31, 0, 0}, 4))); // shrinkage
                c = c * (1 - .4f * crack * old);
                if (bare[k++]) c = lerp(c, look("mudbrick").rgb * (.75f + .3f * gradient_noise(q + p * 6)), .8f);
                return c;
            });
            skins.push_back(std::move(skin));
            for (float way : {-1.f, 1.f}) { // exposed masonry
                for (int row = 0; row < int(H / .104f); ++row) {
                    auto r = rng("masonry", row * 2 + (way > 0));
                    float h = .04f + .104f * row;
                    lay_side(t, way * (lerpf(foot, head, h / H) - .066f), row & 1 ? .16f : 0, r, [](Rng&) { return .318f; }, [&](Vec2 p, Vec2 d, float w, float s, Rng& k) {
                        auto state = vary(k, .13f);
                        float yaw = k.range(-.03f, .03f), out = k.range(-.006f, .01f), open = spalled(s, h, way);
                        size_t pick = k.range_int(0, 3);
                        if (open < .05f || h > H * standing(s) - .3f - .4f * age || w < .2f) return;
                        put(bricks[pick], Mat4::from_basis(xyz(d), xyz(left(d)), Z, seat(p + left(d) * (way * out), h)) * Mat4::rotation_z(yaw), state);
                    });
                }
            }
        }
        spoil(foot, .5f, "adobe");
        rubble(bricks, 26, foot, 1);
        rubble(rocks(4, earth, {1, .8f, .55f}, 2, .5f), 34, foot, .17f);
        gates(Leaf::Sheet, H - .05f, "timber");
    }

    void block_wall() {
        constexpr float L = .4f, C = .2f, W = .19f;
        float H = height(2.1f);
        M cmu = finish("cmu"), mortar = finish("mortar");
        bool glass = on("glass"), coils = on("razor_wire"), coped = on("coping", age < .5f) || glass, starters = on("rebar", !coped && age > .3f);
        auto render = text("render", "");
        std::vector<size_t> full, halves, hollow, shards;
        for (int v = 0; v < 5; ++v) {
            auto r = rng("block", v);
            float tint = r.range(-.45f, .45f), chip = r.range(.004f, .009f);
            full.push_back(repeat(model([&](Frame f) { f.box({0, 0, .095f}, {L - .011f, W, C - .011f}, cmu, chip, tint); })));
            halves.push_back(repeat(model([&](Frame f) { f.box({0, 0, .095f}, {L / 2 - .011f, W, C - .011f}, cmu, chip, tint); })));
            hollow.push_back(repeat(model([&](Frame f) {
                float l = L - .011f, h = C - .011f;
                for (float y : {-1.f, 1.f}) f.box({0, y * (W / 2 - .016f), .095f}, {l, .032f, h}, cmu, .003f, tint);
                for (float x : {-l / 2 + .016f, 0.f, l / 2 - .016f}) f.box({x, 0, .095f}, {.032f, W - .06f, h}, cmu, .002f, tint);
                f.box({0, 0, .03f}, {l - .03f, W - .03f, .05f}, mortar, 0, -.8f);
            })));
        }
        size_t pier = repeat(model([&](Frame f) {
            f.box({0, 0, .095f}, {L - .004f, L - .004f, C - .011f}, cmu, .006f);
            f.box({0, 0, .1f}, {L - .02f, L - .02f, C}, mortar, 0);
        }));
        if (glass)
            for (int v = 0; v < 4; ++v) shards.push_back(repeat(model([&](Frame f) {
                auto r = rng("shard", v);
                float a = r.range(.012f, .03f), c = r.range(.012f, .03f), h = r.range(.035f, .085f), lean = r.range(-.02f, .02f), curl = r.range(.003f, .009f);
                M pane = finish("glass_shard");
                f.poly({{-a, 0, 0}, {c, curl, 0}, {lean + .006f, curl, h}, {lean - .006f, 0, h * .85f}}, pane);
                f.poly({{c, curl + .004f, 0}, {-a, .004f, 0}, {lean - .006f, .004f, h * .85f}, {lean + .006f, curl + .004f, h}}, pane);
            })));
        auto course = [&](float z) { return std::floor(z / C); };
        size_t serial = 0;
        for (auto& run : runs({GapKind::Gate, GapKind::Missing})) {
            auto t = track(run, num("bay_m", 2.4f));
            covers(t, W);
            reserve_track(t, W / 2);
            std::vector<float> base, top;
            for (size_t i = 0; i < t.bays(); ++i) {
                auto [lo, hi] = ground_range(t, i, W / 2);
                base.push_back(course(lo - .12f) * C);
                top.push_back(std::round(((lo + hi) / 2 + H) / C) * C);
            }
            for (size_t i = 0; i < t.bays(); ++i) {
                auto r = rng("bay", serial++);
                float len = t.run(i);
                Vec2 d = t.dir(i);
                int n = std::max(1, int(std::lround(len / L))), courses = int(std::lround((top[i] - base[i]) / C));
                float k = len / (n * L);
                Vec3 x = xyz(d), y = xyz(left(d));
                // Mortar shows in the joints, set back from the faces of the blocks.
                auto crown = [&](float along) {
                    float s = lerpf(t.st[i].s, t.st[i + 1].s, along / len), st = standing(s), g = ground(t.on(i, along / len));
                    if (st > .999f) return top[i];
                    return std::round((g + (top[i] - g) * st) / C) * C;
                };
                for (int j = 0; j < 2 * n; ++j) {
                    float a = len * j / (2 * n), h = crown(a + len / (4 * n)) - (coped ? 0 : C) - .012f - base[i];
                    if (h > 0) solid().local(Mat4::from_basis(x, y, Z, xyz(t.on(i, 0), base[i]))).box({a + len / (4 * n), 0, h / 2}, {len / (2 * n) + .001f, W - .016f, h}, mortar, 0);
                }
                for (int c = 0; c < courses; ++c) {
                    int row = int(std::lround(base[i] / C)) + c;
                    bool odd = row & 1;
                    float z = base[i] + c * C;
                    for (int j = 0; j <= n - !odd; ++j) {
                        bool half = odd && (j == 0 || j == n);
                        float mid = !odd ? (j + .5f) * L : j == 0 ? L / 4 : j == n ? n * L - L / 4 : j * L;
                        auto state = vary(r, .1f);
                        size_t pick = r.range_int(0, 4);
                        float out = r.range(-.003f, .003f), yaw = r.normal() * .003f, flip = r.chance(.5f) ? -1.f : 1.f;
                        float crest = crown(mid * k);
                        if (z + C > crest + .01f) continue;
                        bool open = !coped && !half && z + 2 * C > crest + .01f;
                        put((half ? halves : open ? hollow : full)[pick], Mat4::from_basis(x * (k * flip), y * flip, Z, xyz(t.on(i, mid * k / len, out), z)) * Mat4::rotation_z(yaw), state);
                    }
                }
                tall = std::max(tall, top[i] - ground(t.on(i, .5f)));
                bool whole = standing(t.st[i].s) > .999f && standing(t.st[i + 1].s) > .999f && standing((t.st[i].s + t.st[i + 1].s) / 2) > .999f;
                auto f = solid().local(Mat4::from_basis(x, y, Z, xyz(t.on(i, 0), top[i])));
                if (coped && whole) {
                    f.box({len / 2, 0, .022f}, {len + .012f, W + .07f, .044f}, finish("concrete"), .007f, r.range(-.3f, .3f));
                    if (glass) {
                        f.box({len / 2, 0, .05f}, {len, W - .03f, .024f}, mortar, .009f);
                        for (float a = .02f; a < len;) {
                            float lat = r.range(-.06f, .06f), yaw = r.range(0, kPi), lean = r.range(-.25f, .25f);
                            size_t pick = r.range_int(0, 3);
                            put(shards[pick], Mat4::translation(xyz(t.on(i, a / len, lat), top[i] + .054f)) * Mat4::rotation_z(yaw) * Mat4::rotation_x(lean));
                            a += r.range(.018f, .06f);
                        }
                    }
                }
                if (!render.empty()) plaster(t, i, base[i], W / 2 + .003f, render, crown);
            }
            for (size_t i = 0; i < t.st.size() - t.closed; ++i) {
                bool end = !t.closed && (i == 0 || i + 1 == t.st.size());
                if (!end && !t.st[i].corner && i % 2) continue;
                size_t before = i ? i - 1 : t.closed ? t.bays() - 1 : 0, after = std::min(i, t.bays() - 1);
                float lo = std::min(base[before], base[after]), st = standing(t.st[i].s), g = ground(t.st[i].p);
                float hi = std::max(top[before], top[after]) + (coped ? C / 2 : 0);
                if (st < .999f) hi = g + (hi - g) * st;
                Vec2 d = t.dir(after), p = t.st[i].p + d * (end ? (i ? -L / 2 : L / 2) : 0);
                auto r = rng("pier", serial * 64 + i);
                int n = std::max(1, int(std::ceil((hi - lo) / C - .01f)));
                for (int c = 0; c < n; ++c) {
                    auto state = vary(r, .08f);
                    put(pier, Mat4::from_basis(xyz(d), xyz(left(d)), Z, xyz(p, lo + c * C)) * Mat4::rotation_z(c & 1 ? kHalfPi : 0), state);
                }
                float crown = lo + n * C;
                auto f = solid().local(Mat4::from_basis(xyz(d), xyz(left(d)), Z, xyz(p, crown)));
                if (!render.empty()) f.box({0, 0, (lo - crown) / 2}, {L + .018f, L + .018f, crown - lo}, finish(render), .008f);
                if (coped && st > .999f) {
                    f.box({0, 0, .024f}, {L + .09f, L + .09f, .048f}, finish("concrete"), .008f);
                    Vec3 a{-.2f, -.2f, .048f}, tip{0, 0, .11f};
                    Vec3 q[] = {a, {.2f, -.2f, .048f}, {.2f, .2f, .048f}, {-.2f, .2f, .048f}};
                    for (int k = 0; k < 4; ++k) f.poly({q[k], q[(k + 1) % 4], tip}, finish("concrete"));
                }
                if (starters)
                    for (Vec2 q : {Vec2{-.12f, -.12f}, {.12f, -.12f}, {.12f, .12f}, {-.12f, .12f}}) {
                        Vec2 lean = r.disk() * .11f;
                        float h = r.range(.3f, .75f);
                        Vec3 a = xyz(p + d * q.x + left(d) * q.y, crown - .1f);
                        strand(wire(finish("rust")), {a, a + Z * (h * .5f), a + Z * h + xyz(lean)}, .006f);
                    }
                tall = std::max(tall, crown - g);
            }
            if (coils) {
                std::vector<float> z;
                for (size_t i = 0; i < t.st.size(); ++i) {
                    size_t before = i ? i - 1 : t.closed ? t.bays() - 1 : 0, after = std::min(i, t.bays() - 1);
                    z.push_back(std::max(top[before], top[after]) + .03f);
                }
                razor_wire(t, z, .46f);
            }
        }
        rubble(full, 5, W, 1);
        rubble(halves, 7, W, .8f);
        rubble(rocks(4, cmu, {1, .8f, .6f}), 26, W, .13f);
        gates(Leaf::Sheet, H - .08f, "steel");
    }

    // Render on both faces of a bay, broken away where it has blown.
    template <class Crown> void plaster(const Track& t, size_t i, float base, float half, std::string_view name, Crown crown) {
        float len = t.run(i), top = -INFINITY;
        for (int k = 0; k < 8; ++k) top = std::max(top, crown(len * (k + .5f) / 8));
        Vec3 q = rng("coat").unit_sphere() * 29;
        float over = age * .75f;
        int nx = std::max(2, int(len / .06f)), nz = std::max(2, int((top - base) / .06f));
        for (float way : {-1.f, 1.f}) {
            std::vector<char> lost;
            auto m = make_grid(nx, nz, finish(name), kFixture, [&](float u, float v, SurfaceAttrs& a) {
                float s = lerpf(t.st[i].s, t.st[i + 1].s, u), h = lerpf(base, top, v) - ground(t.on(i, u));
                Vec3 p{s, h, way * 4};
                float blown = fbm(q + p * Vec3{1.1f, 1.4f, 1}, 4) + .3f * std::exp(-std::max(0.f, h) / .22f) - lerpf(.85f, .02f, over);
                lost.push_back(blown > 0 || base + v * (top - base) > crown(u * len) + .02f);
                a.color_jitter = clampf(.8f * fbm(q + p * 1.9f, 3), -1, 1);
                a.drip_factor = saturate(.4f + fbm(q + p * Vec3{7, .5f, 1}, 3)) * saturate(h / 2);
                a.wear = saturate(.5f + 4 * blown) * .5f;
                a.moisture = .22f * std::exp(-std::max(0.f, h) / .25f);
                float lat = way * (half + .013f + .003f * gradient_noise(q + p * 3));
                return xyz(t.on(i, u, lat), lerpf(base, top, v));
            });
            std::vector<uint32_t> kept;
            for (size_t f = 0; f < m.indices.size(); f += 3) {
                uint32_t a = m.indices[f], b1 = m.indices[f + 1], c = m.indices[f + 2];
                if (lost[a] + lost[b1] + lost[c] >= 2) continue;
                if (way < 0) kept.insert(kept.end(), {a, b1, c});
                else kept.insert(kept.end(), {a, c, b1});
            }
            m.indices = std::move(kept);
            if (way > 0) for (auto& n : m.normals) n = -n;
            paint(m, name, [&](Vec3 p, Vec3 rgb) {
                float h = p.z - ground({p.x, p.y});
                // Paint chalks and scours off low down, where the render shows through.
                float bare = smoothstep(.12f, .17f, fbm(q + p * 2.4f, 5) + .5f * age - .42f + .25f * std::exp(-std::max(0.f, h) / .3f));
                return grime(lerp(rgb * (1 - .1f * age) + Vec3(.05f * age), look("plaster").rgb * .52f, bare * .85f), p, h, q, .3f + .55f * age);
            });
            if (!m.indices.empty()) skins.push_back(std::move(m));
        }
    }

    void stone_wall() {
        float H = height(1.15f), foot = num("thickness_m", .62f) / 2, head = foot * .68f;
        auto stones = rocks(14, finish("fieldstone"), {1, 1, 1}, 3, .62f);
        auto half = [&](float h) { return lerpf(foot, head, saturate(h / H)); };
        size_t serial = 0;
        for (auto& run : runs({GapKind::Gate, GapKind::Missing})) {
            auto t = track(run, 1);
            covers(t, 2 * foot);
            reserve_track(t, foot);
            auto core = unfolded(track(run, .5f), foot);
            auto heart = swept(core, 6, finish("rubble_fill"), [&](size_t i, float v, SurfaceAttrs& a) {
                auto& s = core.st[i];
                float g = ground(s.p), top = std::max(.05f, H * standing(s.s) - .1f);
                constexpr float lat[] = {-1, -1, -.9f, 0, .9f, 1, 1}, up[] = {0, .5f, 1, 1, 1, .5f, 0};
                int j = int(std::lround(v * 6));
                float h = up[j] * top;
                a.ao = .55f;
                return Vec2{lat[j] * (half(h) - .15f), g + (up[j] > 0 ? h : -.3f)};
            });
            cap_ends(core, heart, finish("rubble_fill"));
            solid().add(heart, -.6f);
            int courses = std::max(2, int(std::lround(H / .17f)));
            for (int c = -1; c < courses; ++c) {
                float rise = H / courses, h = (c + .5f) * rise;
                for (float way : {-1.f, 1.f}) {
                    auto r = rng("course", serial++);
                    float bond = r.range(0, .3f);
                    lay_side(t, way * (half(h) - .115f), bond, r, [&](Rng& q) { return q.range(.15f, .43f) * lerpf(1.12f, .82f, float(std::max(c, 0)) / courses); },
                             [&](Vec2 p, Vec2 d, float w, float s, Rng& q) {
                                 float up = q.range(1.3f, 1.62f) * rise, deep = q.range(.24f, .32f), yaw = q.range(-.12f, .12f), roll = q.range(-.1f, .1f), out = q.range(-.018f, .022f);
                                 size_t pick = q.range_int(0, 13);
                                 float slip = age * .05f * q.normal();
                                 auto state = vary(q, .24f);
                                 if (h > H * standing(s)) return;
                                 float spin = q.chance(.5f) ? kPi : 0;
                                 put(stones[pick], Mat4::translation(seat(p + left(d) * (way * (out + slip)), h)) * Mat4::rotation_z(std::atan2(d.y, d.x) + yaw + spin) * Mat4::rotation_x(roll) * Mat4::scale({w * 1.24f, deep, up}), state);
                             });
                }
            }
            auto r = rng("cap", serial++);
            lay_side(t, 0, 0, r, [](Rng& q) { return q.range(.32f, .66f); }, [&](Vec2 p, Vec2 d, float w, float s, Rng& q) {
                float thick = q.range(.1f, .15f), wide = 2 * head + q.range(.02f, .12f), yaw = q.range(-.07f, .07f), tip = q.range(-.05f, .05f);
                bool gone = q.chance(.3f * age * age);
                size_t pick = q.range_int(0, 11);
                auto state = vary(q, .2f);
                if (standing(s) < .97f || gone) return;
                float slope = std::atan2(ground(p + d * .2f) - ground(p - d * .2f), .4f);
                put(stones[pick], Mat4::translation(seat(p, H + .03f)) * Mat4::rotation_z(std::atan2(d.y, d.x) + yaw) * Mat4::rotation_y(-slope + tip) * Mat4::scale({w * 1.1f, wide, thick}), state);
            });
        }
        tall = H + .1f;
        spoil(foot * .7f, .22f, "rubble_fill");
        rubble(stones, 24, foot, .3f);
        gates(Leaf::Bars, std::min(H, 1.25f), "timber");
    }

    // Welded or woven wire over the faces of a cell. at(u, w) maps the unit square of the face.
    template <class At> static void lattice(CurveSet& c, int nu, int nw, float radius, int bends, At at) {
        for (int i = 0; i <= nu; ++i) {
            std::vector<Vec3> p;
            for (int k = 0; k <= bends; ++k) p.push_back(at(float(i) / nu, float(k) / bends));
            strand(c, p, radius);
        }
        for (int i = 0; i <= nw; ++i) {
            std::vector<Vec3> p;
            for (int k = 0; k <= bends; ++k) p.push_back(at(float(k) / bends, float(i) / nw));
            strand(c, p, radius);
        }
    }

    void gabion() {
        float H = height(1), W = num("width_m", 1);
        int courses = std::max(1, int(std::lround(num("courses", std::max(1.f, std::round(H))))));
        float h = H / courses;
        auto stones = rocks(12, finish("cobble"), {1, .85f, .8f}, 2, .5f);
        M galvanized = finish(age > .75f ? "rust" : "zinc");
        size_t serial = 0;
        for (auto& run : runs({GapKind::Gate, GapKind::Missing})) {
            auto t = track(run, 1);
            covers(t, W);
            reserve_track(t, W / 2);
            for (size_t i = 0; i < t.bays(); ++i) {
                float za = ground(t.st[i].p), zc = ground(t.st[i + 1].p), len = t.run(i), bed = .16f;
                for (float u : {0.f, .5f, 1.f}) // deep enough for the lower side of a slope
                    for (float lat : {-W / 2, W / 2}) bed = std::max(bed, lerpf(za, zc, u) - ground(t.on(i, u, lat)) + .1f);
                auto left_of = [&](size_t j) { return standing((t.st[j].s + t.st[j + 1].s) / 2); };
                float st = left_of(i);
                // A basket shows its end where the next one is missing or has burst.
                auto open = [&](int way) {
                    if (!t.closed && (way < 0 ? i == 0 : i + 1 == t.bays())) return true;
                    return left_of(way < 0 ? (i ? i - 1 : t.bays() - 1) : (i + 1) % t.bays()) < st - .12f;
                };
                bool ends[] = {open(-1), open(1)};
                for (int c = 0; c < courses; ++c) {
                    auto r = rng("basket", serial++);
                    if (st < (c + .35f) / courses && c) continue;
                    float squash = c ? 1 : std::max(.35f, st), half = W / 2 * (1 - .03f * c), belly = r.range(.015f, .035f) + .06f * age;
                    float foot = c ? c * h : -bed, head = (c + 1) * h * squash;
                    auto at = [&](float u, float lat, float v) { // the cell as a map of the unit cube
                        float bulge = 1 + belly * std::sin(kPi * u) * std::sin(kPi * v) / half;
                        return xyz(t.on(i, u, lat * half * bulge), lerpf(za, zc, u) + lerpf(foot, head, v));
                    };
                    int nu = std::max(2, int(std::lround(len / .135f))), nv = std::max(2, int(std::lround((head - foot) / .125f))), nw = std::max(2, int(std::lround(W / .15f)));
                    auto cobble = [&](float u, float lat, float v, Vec3 size) {
                        float a = r.range(0, kTwoPi), e = r.range(-.5f, .5f), g = r.range(.86f, 1.22f);
                        size_t pick = r.range_int(0, 11);
                        auto state = vary(r, .3f);
                        put(stones[pick], Mat4::translation(at(u, lat, v)) * Mat4::rotation_z(a) * Mat4::rotation_y(e) * Mat4::scale(size * g), state);
                    };
                    for (int j = 0; j < nv; ++j)
                        for (int k = 0; k < nu; ++k)
                            for (float way : {-1.f, 1.f}) {
                                float u = (k + .5f + r.range(-.18f, .18f)) / nu, v = (j + .5f + r.range(-.15f, .15f)) / nv, in = r.range(.075f, .1f);
                                cobble(u, way * (1 - in / half), v, {.165f, .15f, .145f});
                            }
                    bool crown = c + 1 == courses || st < 1;
                    if (crown)
                        for (int j = 0; j < nw; ++j)
                            for (int k = 0; k < nu; ++k) {
                                float u = (k + .5f + r.range(-.2f, .2f)) / nu, lat = 2 * (j + .5f + r.range(-.2f, .2f)) / nw - 1;
                                cobble(u, lat * .92f, 1 - .07f / (head - foot), {.17f, .16f, .14f});
                            }
                    for (int e : {0, 1})
                        if (ends[e])
                            for (int j = 0; j < nv; ++j)
                                for (int k = 0; k < nw; ++k) cobble(e ? 1 - .08f / len : .08f / len, 1.84f * (k + .5f) / nw - .92f, (j + .5f) / nv, {.165f, .15f, .145f});
                    // The dark heart of the fill, seen between the stones.
                    float inner = 1 - .15f / half, u0 = ends[0] ? .13f : 0, u1 = ends[1] ? .87f : 1;
                    auto face = [&](Vec3 a, Vec3 b1, Vec3 c1, Vec3 d) { solid().poly({a, b1, c1, d}, finish("rubble_fill"), -.7f); };
                    float lid = 1 - .14f / (head - foot);
                    face(at(u0, -inner, 0), at(u1, -inner, 0), at(u1, -inner, lid), at(u0, -inner, lid));
                    face(at(u1, inner, 0), at(u0, inner, 0), at(u0, inner, lid), at(u1, inner, lid));
                    face(at(u0, -inner, lid), at(u1, -inner, lid), at(u1, inner, lid), at(u0, inner, lid));
                    for (int e : {0, 1})
                        if (ends[e]) face(at(e ? u1 : u0, e ? -inner : inner, 0), at(e ? u1 : u0, e ? inner : -inner, 0), at(e ? u1 : u0, e ? inner : -inner, lid), at(e ? u1 : u0, e ? -inner : inner, lid));
                    auto& mesh = ribbon(galvanized);
                    float skin = 1 + .008f / half;
                    int mu = std::max(2, int(std::lround(len / .078f))), mv = std::max(2, int(std::lround((head - foot) / .078f))), mw = std::max(2, int(std::lround(W / .078f)));
                    auto loose = [&](Vec3 p) { return p + Vec3{gradient_noise(p * 6.f), gradient_noise(p * 6.f + Vec3{9, 0, 0}), gradient_noise(p * 6.f + Vec3{0, 9, 0})} * .011f; };
                    for (float way : {-1.f, 1.f}) lattice(mesh, mu, mv, .0016f, 8, [&](float u, float v) { return loose(at(u, way * skin, v)); });
                    if (crown) lattice(mesh, mu, mw, .0016f, 8, [&](float u, float w) { return loose(at(u, (2 * w - 1) * skin, 1) + Z * .012f); });
                    for (int e : {0, 1})
                        if (ends[e]) lattice(mesh, mw, mv, .0016f, 8, [&](float w, float v) { return loose(at(e, (2 * w - 1) * skin, v)); });
                    auto& selvedge = wire(galvanized);
                    for (float u : {0.f, 1.f})
                        for (float way : {-1.f, 1.f}) strand(selvedge, {at(u, way * skin, 0), at(u, way * skin, .5f), at(u, way * skin, 1)}, .0034f);
                    for (float way : {-1.f, 1.f})
                        for (float v : {0.f, 1.f}) strand(selvedge, {at(0, way * skin, v), at(.5f, way * skin, v), at(1, way * skin, v)}, .0034f);
                }
            }
            if (on("razor_wire")) razor_wire(t, heads(t, H));
        }
        tall = std::max(tall, H);
        rubble(stones, 60, W / 2, .17f);
        gates(Leaf::Mesh, std::max(H, 1.4f), "steel");
    }
    std::vector<float> heads(const Track& t, float h) const {
        std::vector<float> z;
        for (auto& s : t.st) z.push_back(ground(s.p) + h * standing(s.s));
        return z;
    }

    void hesco() {
        int courses = std::clamp(int(std::lround(num("courses", spec.height_m > 0 ? std::max(1.f, std::round(spec.height_m / 1.05f)) : 2))), 1, 5);
        float H = height(1.05f * courses), h = H / courses, W = num("width_m", 1.05f);
        constexpr float cell = 1.05f, bury = .4f;
        M cloth = finish("geotextile"), weld = finish(age > .7f ? "rust" : "zinc"), sand = finish("sand_fill");
        size_t serial = 0;
        std::vector<std::vector<size_t>> models(courses);
        for (int c = 0; c < courses; ++c)
            for (int v = 0; v < 4; ++v) {
                auto r = rng("cell", c * 4 + v);
                float half = W / 2 * (1 - .045f * c), z0 = c ? -.035f : -bury, fill = r.range(.015f, .04f) + .025f * age;
                Vec3 q = r.unit_sphere() * 17;
                float torn = age * r.range(.3f, 1);
                // Fabric bellies out through a panel that is hinged at its four edges, and quilts over each wire.
                auto skin = [&](float u, float w, float way) {
                    float z = lerpf(z0, h, w), belly = std::sin(kPi * u) * structgen::safe_pow(saturate(std::sin(kPi * w)), .65f);
                    float quilt = std::abs(std::sin(kPi * u * 14) * std::sin(kPi * z / .0765f));
                    float out = half + belly * (.085f + .035f * gradient_noise(q + Vec3{u * 3, z * 3, way}) +
                                                 .009f * quilt + .012f * gradient_noise(q + Vec3{u * 11, z * 11, way}));
                    return Vec3{u * cell, way * out, z};
                };
                auto p = body("geotextile", [&](Vec3 p, Vec3 rgb) { return grime(rgb, p, c ? 1 + p.z : p.z, q, .25f + .5f * age); }, [&](Frame f, Frame earth) {
                    for (float way : {-1.f, 1.f}) {
                        auto m = make_grid(56, 56, cloth, kFixture, [&](float u, float w, SurfaceAttrs& a) {
                            Vec3 s = skin(way < 0 ? u : 1 - u, w, way);
                            a.color_jitter = clampf(fbm(q + s * 2.6f, 3) * 1.2f, -1, 1);
                            a.drip_factor = saturate(.3f + fbm(q + s * Vec3{9, 9, .7f}, 3));
                            a.wear = .2f + .6f * torn * saturate(.5f + fbm(q + s * 5, 3));
                            s.y -= way * .004f * std::sin(kPi * u);
                            return s;
                        });
                        f.add(m);
                    }
                    for (float end : {-1.f, 1.f})
                        f.add(make_grid(14, 14, cloth, kFixture, [&](float u, float w, SurfaceAttrs& a) {
                            Vec3 s{end < 0 ? 0.f : cell, end * (2 * u - 1) * half, lerpf(z0, h, w)};
                            a.color_jitter = fbm(q + s * 3, 3);
                            return s;
                        }));
                    earth.add(make_grid(24, 24, sand, kFixture, [&](float u, float w, SurfaceAttrs& a) {
                        float mound = std::sin(kPi * u) * std::sin(kPi * w);
                        a.color_jitter = fbm(q + Vec3{u * 12, w * 12, 1}, 3);
                        float z = h - fill + mound * (.12f + .055f * a.color_jitter);
                        float width = std::abs(skin(u, saturate((z - z0) / (h - z0)), 1).y);
                        return Vec3{u * cell, (2 * w - 1) * width, z};
                    }));
                });
                CurveSet mesh, coil;
                coil.type = CurveSet::CurveType::RoundBSpline;
                mesh.material = coil.material = weld;
                mesh.part = coil.part = kFixture;
                int rows = int(std::lround((h - std::max(z0, -.08f)) / .0765f));
                for (float way : {-1.f, 1.f})
                    lattice(mesh, 14, rows, .0021f, 14, [&](float u, float w) { return skin(u, lerpf(z0 < -.08f ? (bury - .08f) / (h + bury) : 0, 1, w), way) + Y * (way * .002f); });
                for (float end : {-1.f, 1.f}) {
                    float x = end < 0 ? -.004f : cell + .004f;
                    lattice(mesh, 14, rows, .0022f, 1, [&](float u, float w) {
                        return Vec3{x, half * (2 * u - 1), lerpf(std::max(z0, -.08f), h, w)};
                    });
                    for (float way : {-1.f, 1.f}) {
                        Vec3 corner{x, way * (half + .004f), h};
                        strand(mesh, {corner, corner - Z * (h - z0)}, .006f);
                        strand(mesh, {corner, corner - Y * (way * 2 * (half + .004f))}, .004f);
                    }
                }
                for (float way : {-1.f, 1.f}) { // the helical pin that joins two panels
                    std::vector<Vec3> line;
                    for (int k = 0; k <= 260; ++k) {
                        float a = k * kTwoPi / 8, z = lerpf(std::max(z0, -.08f), h + .02f, k / 260.f);
                        line.push_back({.011f * std::cos(a), way * (half + .004f) + .011f * std::sin(a), z});
                    }
                    strand(coil, line, .0019f);
                }
                p.curves = {mesh, coil};
                models[c].push_back(repeat(std::move(p)));
            }
        for (auto& run : runs({GapKind::Gate, GapKind::Missing})) {
            auto t = unfolded(track(run, cell), W / 2);
            // Baskets sit on a prepared bench. A driveway climbing beside the gate
            // must not shear the end cell or lift its wire off the fill.
            std::vector<float> base, top;
            for (auto& s : t.st)
                base.push_back(std::min({ground(s.p), ground(s.p + s.m * (W / 2)), ground(s.p - s.m * (W / 2))}));
            // Limit the cut to neighbouring cells so a long hillside cannot
            // bury an entire course. A closed run shares its first and last bench.
            auto surveyed = base;
            for (size_t i = 0; i < t.bays() + !t.closed; ++i) {
                for (int j = -2; j <= 2; ++j) {
                    int k = int(i) + j;
                    if (t.closed) k = (k + 2 * int(t.bays())) % int(t.bays());
                    if (k < 0 || k >= int(base.size())) continue;
                    base[i] = std::min(base[i], surveyed[k] + .08f * length(t.st[k].p - t.st[i].p));
                }
            }
            if (t.closed) base.back() = base.front();
            for (size_t i = 0; i < base.size(); ++i) top.push_back(base[i] + H * standing(t.st[i].s) - .008f);
            covers(t, W);
            reserve_track(t, W / 2);
            for (size_t i = 0; i < t.bays(); ++i) {
                float za = base[i], zc = base[i + 1], st = standing((t.st[i].s + t.st[i + 1].s) / 2);
                for (int c = 0; c < courses; ++c) {
                    auto r = rng("basket", serial++);
                    auto state = vary(r, .14f);
                    size_t pick = r.range_int(0, 3);
                    if (c && st < (c + .45f) / courses) continue;
                    if (st < .16f) continue;
                    fit(models[c][pick], t, i, za + c * h, zc + c * h, cell, state, c ? 1 : lerpf(.3f, 1, smoothstep(.1f, .7f, st * courses)));
                }
            }
            if (on("razor_wire")) razor_wire(t, top, .62f);
        }
        tall = std::max(tall, H);
        spoil(W / 2, .3f * h + .25f, "sand_fill");
        rubble(rocks(4, sand, {1, .8f, .55f}, 2, .5f), 26, W / 2, .13f);
        // Baskets that burst leave their mesh hanging out of the breach.
        for (size_t g = 0; g < spec.gaps.size(); ++g) {
            auto& gap = spec.gaps[g];
            if (gap.kind != GapKind::Collapsed) continue;
            for (int k = 0; k < int(gap.s1 - gap.s0) + 1; ++k) {
                auto r = rng("torn", g * 64 + k);
                float s = r.range(gap.s0, gap.s1), lat = r.range(-1.1f, 1.1f), yaw = r.range(0, kTwoPi), tip = r.range(-.35f, .35f), curl = r.range(.4f, 1.6f);
                Vec2 a = position(s - .05f), c = position(s + .05f), p = (a + c) * .5f + left(unit(c - a)) * lat;
                Vec3 o = seat(p, .22f), u{std::cos(yaw), std::sin(yaw), tip}, v{-std::sin(yaw), std::cos(yaw), .2f};
                auto panel = [&](float x, float y) { return rest(o + u * ((x - .5f) * 1.05f) + v * ((y - .5f) * .9f) + Z * (curl * (y - .5f) * (y - .5f)), .02f); };
                lattice(ribbon(weld), 14, 11, .0021f, 10, panel);
                solid().add(make_grid(10, 10, cloth, kFixture, [&](float x, float y) { return panel(x * .9f, y * .8f) - Z * .008f; }));
            }
        }
        gates(Leaf::Mesh, 2.1f, "steel");
    }

    // Precast units --------------------------------------------------------------------------------------------------

    bool fallen(const Track& t, size_t i) const {
        float s = (t.st[i].s + t.st[i + 1].s) / 2;
        return std::any_of(spec.gaps.begin(), spec.gaps.end(), [&](auto& g) { return g.kind == GapKind::Collapsed && s > g.s0 && s < g.s1; });
    }
    // A unit pushed over about its foot, or slewed out of line. `half` is its half width there and `head` at the top.
    void topple(size_t group, const Track& t, size_t i, float nominal, float half, float head, float H, Rng& r) {
        float way = r.chance(.5f) ? 1.f : -1.f, yaw = r.range(-.3f, .3f), shift = r.range(0, .35f) * way, nudge = r.range(.02f, .1f);
        bool down = r.chance(.75f);
        auto state = vary(r, .08f);
        Vec2 d = t.dir(i), mid = t.on(i, .5f, shift), side = left(d);
        float slope = std::atan2(ground(t.on(i, 1)) - ground(t.on(i, 0)), t.run(i));
        Mat4 stand = Mat4::rotation_z(std::atan2(d.y, d.x) + yaw) * Mat4::rotation_y(-slope), centre = Mat4::translation({-nominal / 2, 0, 0});
        if (!down) {
            put(group, Mat4::translation(seat(mid, -.02f)) * stand * Mat4::rotation_x(way * nudge) * centre, state);
            return;
        }
        // It comes to rest on the edge of its foot and on its head, whatever the ground does between them.
        Vec2 fall = side * -way;
        float bank = std::atan2(ground(mid + fall * H) - ground(mid), H);
        Mat4 lie = stand * Mat4::rotation_x(way * (kHalfPi + std::atan2(half - head, H) - bank));
        float lift = -INFINITY;
        for (float x : {-.45f, 0.f, .45f})
            for (Vec2 e : {Vec2{-way * half, 0}, Vec2{-way * head, H}}) {
                Vec3 p = lie.transform_point({x * nominal, e.x, e.y});
                lift = std::max(lift, ground(mid + Vec2{p.x, p.y}) - p.z);
            }
        put(group, Mat4::translation(xyz(mid, lift - .03f)) * lie * centre, state);
    }

    void t_wall() {
        float H = height(3.7f), unit_m = num("unit_m", 1.5f), foot = std::min(.62f, H * .21f), stem = .15f, bury = .12f, sill = .3f;
        M concrete = finish("concrete"), steel = finish("rust"), dark = finish("dark_steel");
        std::vector<size_t> models;
        for (int v = 0; v < 4; ++v)
            models.push_back(repeat(body("concrete", [&, q = rng("cast", v).unit_sphere() * 21](Vec3 p, Vec3 rgb) {
                Vec3 c = grime(rgb, p, p.z, q, .25f + .55f * age);
                for (float x : {.27f, .73f}) { // rust weeps out of the lifting points
                    float off = std::abs(p.x - x * unit_m) + .03f * gradient_noise(q + p * 5), below = H * .8f - p.z;
                    if (below > 0) c = lerp(c, {.16f, .085f, .045f}, .5f * age * (1 - smoothstep(.02f, .09f, off)) * std::exp(-below / .7f));
                }
                return c;
            }, [&](Frame f, Frame fittings) {
                auto r = rng("unit", v);
                float x0 = .006f, x1 = unit_m - .006f, bevel = .022f, tint = r.range(-.25f, .25f), slot = .11f;
                Vec3 q = r.unit_sphere() * 21;
                float z1 = sill + .3f; // where the stem leaves the haunch
                // Two slots through the stem take the lifting straps.
                std::vector<structgen::Rect2D> slots;
                for (float x : {.27f, .73f}) slots.push_back(structgen::Rect2D::at(x * unit_m, H * .8f, .1f, slot));
                auto stain = [&](Vec3 p, SurfaceAttrs& a) {
                    a.color_jitter = clampf(tint + .7f * fbm(q + p * Vec3{1.3f, 2, 1.1f}, 4), -1, 1);
                    a.drip_factor = saturate(.35f + fbm(q + p * Vec3{8, 1, .45f}, 3)) * smoothstep(0, H, p.z + .4f);
                    a.wear = .15f + .5f * age * saturate(.5f + fbm(q + p * 3, 3));
                };
                auto inside = [&](float x, float z) { return std::any_of(slots.begin(), slots.end(), [&](auto& s) { return s.contains({x, z}); }); };
                for (float way : {-1.f, 1.f}) {
                    // Lines of the grid run along the edges of every slot, so the holes are cut clean.
                    std::vector<float> xs{x0 + bevel, x1 - bevel}, zs{z1, H - bevel};
                    for (auto& s : slots) xs.insert(xs.end(), {s.lo.x, s.hi.x}), zs.insert(zs.end(), {s.lo.y, s.hi.y});
                    for (float x = .12f; x < unit_m - .05f; x += .12f) xs.push_back(x);
                    for (float z = z1 + .15f; z < H - .06f; z += .15f) zs.push_back(z);
                    for (auto* e : {&xs, &zs}) {
                        std::sort(e->begin(), e->end());
                        e->erase(std::unique(e->begin(), e->end(), [](float a, float c) { return c - a < .004f; }), e->end());
                    }
                    int nx = int(xs.size()) - 1, nz = int(zs.size()) - 1;
                    auto m = make_grid(nx, nz, concrete, kFixture, [&](float u, float w, SurfaceAttrs& a) {
                        int i = int(std::lround(u * nx));
                        Vec3 p{xs[way < 0 ? i : nx - i], way * stem, zs[int(std::lround(w * nz))]};
                        stain(p, a);
                        return p;
                    });
                    std::vector<uint32_t> kept;
                    for (size_t k = 0; k < m.indices.size(); k += 3) {
                        Vec3 c = (m.positions[m.indices[k]] + m.positions[m.indices[k + 1]] + m.positions[m.indices[k + 2]]) / 3;
                        if (!inside(c.x, c.z)) kept.insert(kept.end(), m.indices.begin() + k, m.indices.begin() + k + 3);
                    }
                    m.indices = std::move(kept);
                    f.add(m);
                    for (float x : {x0, x1}) { // arrises
                        float in = x == x0 ? bevel : -bevel;
                        Vec3 e[] = {{x, way * (stem - bevel), z1}, {x + in, way * stem, z1}, {x + in, way * stem, H - bevel}, {x, way * (stem - bevel), H - bevel}};
                        if ((x == x0) == (way > 0)) std::reverse(std::begin(e), std::end(e));
                        f.poly(e, concrete, tint);
                    }
                    Vec3 top[] = {{x0 + bevel, way * stem, H - bevel}, {x1 - bevel, way * stem, H - bevel}, {x1 - bevel, way * (stem - bevel), H}, {x0 + bevel, way * (stem - bevel), H}};
                    if (way > 0) std::reverse(std::begin(top), std::end(top));
                    f.poly(top, concrete, tint);
                }
                f.poly({{x0 + bevel, -stem + bevel, H}, {x1 - bevel, -stem + bevel, H}, {x1 - bevel, stem - bevel, H}, {x0 + bevel, stem - bevel, H}}, concrete, tint);
                f.poly({{x0, stem - bevel, z1}, {x0, -stem + bevel, z1}, {x0, -stem + bevel, H - bevel}, {x0, stem - bevel, H - bevel}}, concrete, tint - .2f);
                f.poly({{x1, -stem + bevel, z1}, {x1, stem - bevel, z1}, {x1, stem - bevel, H - bevel}, {x1, -stem + bevel, H - bevel}}, concrete, tint - .2f);
                for (auto& s : slots) {
                    Vec2 a = s.lo, c = s.hi;
                    f.poly({{a.x, -stem, a.y}, {c.x, -stem, a.y}, {c.x, stem, a.y}, {a.x, stem, a.y}}, concrete, -.3f);
                    f.poly({{a.x, stem, c.y}, {c.x, stem, c.y}, {c.x, -stem, c.y}, {a.x, -stem, c.y}}, concrete, -.3f);
                    f.poly({{a.x, -stem, a.y}, {a.x, stem, a.y}, {a.x, stem, c.y}, {a.x, -stem, c.y}}, concrete, -.3f);
                    f.poly({{c.x, stem, a.y}, {c.x, -stem, a.y}, {c.x, -stem, c.y}, {c.x, stem, c.y}}, concrete, -.3f);
                }
                extrude(f, {{-foot, -bury}, {-foot, sill - .03f}, {-foot + .03f, sill}, {-stem, z1}, {stem, z1}, {foot - .03f, sill}, {foot, sill - .03f}, {foot, -bury}}, x0, x1, concrete, 6);
                for (float x : {.27f, .73f}) fittings.box({x * unit_m, 0, .07f}, {.2f, 2 * foot + .004f, .1f}, dark, 0, -1); // fork pockets
                for (float x : {.3f, .7f}) fittings.pipe(std::vector<Vec3>{{x * unit_m - .07f, 0, H - .03f}, {x * unit_m - .06f, 0, H + .06f}, {x * unit_m, 0, H + .1f}, {x * unit_m + .06f, 0, H + .06f}, {x * unit_m + .07f, 0, H - .03f}}, .009f, steel, 8);
            })));
        size_t serial = 0;
        for (auto& run : runs({GapKind::Gate, GapKind::Missing})) {
            auto t = track(run, unit_m);
            covers(t, 2 * foot);
            reserve_track(t, foot);
            std::vector<float> z;
            for (size_t i = 0; i < t.bays(); ++i) {
                auto r = rng("place", serial++);
                size_t pick = r.range_int(0, 3);
                auto state = vary(r, .06f);
                float lo = ground_range(t, i, foot).first;
                z.push_back(lo);
                if (fallen(t, i)) topple(models[pick], t, i, unit_m, foot, stem, H, r);
                else fit(models[pick], t, i, lo, lo, unit_m, state);
            }
            tall = H;
            if (on("razor_wire")) {
                std::vector<float> top;
                for (size_t i = 0; i < t.st.size(); ++i) {
                    size_t before = i ? i - 1 : t.closed ? t.bays() - 1 : 0, after = std::min(i, t.bays() - 1);
                    top.push_back(std::max(z[before], z[after]) + H);
                }
                razor_wire(t, top, .5f);
            }
        }
        rubble(rocks(4, concrete, {1, .8f, .6f}), 10, foot, .2f);
        gates(Leaf::Sheet, std::min(H, 3.2f), "steel");
    }

    void jersey() {
        float H = height(.81f), k = H / .81f, unit_m = num("unit_m", 3);
        M concrete = finish(text("color", "concrete")), dark = finish("dark_steel"), steel = finish("rust");
        std::vector<Vec2> right{{-.305f, -.12f}, {-.305f, .075f * k}, {-.18f, .33f * k}, {-.088f, H - .02f}, {-.07f, H}}, section = right;
        for (size_t i = right.size(); i--;) section.push_back({-right[i].x, right[i].y});
        std::vector<size_t> models;
        for (int v = 0; v < 4; ++v) models.push_back(repeat(body(text("color", "concrete"), [&, q = rng("cast", v).unit_sphere() * 13](Vec3 p, Vec3 rgb) {
            float scuff = smoothstep(.15f, .4f, fbm(q + p * Vec3{.7f, 1, 7}, 3)) * smoothstep(.1f, .3f, p.z) * (1 - smoothstep(.45f, .65f, p.z)); // tyres and bumpers
            return lerp(grime(rgb, p, p.z, q, .3f + .55f * age), {.05f, .048f, .045f}, .55f * scuff);
        }, [&](Frame f, Frame fittings) {
            auto r = rng("unit", v);
            Vec3 q = r.unit_sphere() * 13;
            Mesh m;
            m.default_part = kFixture;
            extrude({m, kFixture}, section, .012f, unit_m - .012f, concrete, 30);
            for (size_t i = 0; i < m.positions.size(); ++i) {
                Vec3 p = m.positions[i];
                float dent = std::max(0.f, gradient_noise(q + p * 4.2f) - .42f - .3f * (1 - age)) * .12f;
                m.positions[i] -= m.normals[i] * dent;
                m.attrs[i].color_jitter = clampf(.8f * fbm(q + p * 1.7f, 4), -1, 1);
                m.attrs[i].drip_factor = saturate(.3f + fbm(q + p * Vec3{8, 1, .7f}, 3));
                m.attrs[i].wear = .15f + .6f * age * saturate(.5f + fbm(q + p * Vec3{1, 1, 4}, 3));
            }
            f.add(m);
            for (float x : {unit_m * .28f, unit_m * .72f}) fittings.box({x, 0, .02f}, {.32f, .614f, .1f}, dark, 0, -1);
            for (float x : {0.f, unit_m})
                for (float z : {.24f * k, .56f * k}) {
                    float out = x > 0 ? 1.f : -1.f;
                    fittings.pipe(std::vector<Vec3>{{x - out * .02f, -.045f, z}, {x + out * .024f, -.03f, z}, {x + out * .034f, 0, z}, {x + out * .024f, .03f, z}, {x - out * .02f, .045f, z}}, .008f, steel, 8);
                }
            fittings.rod({unit_m, 0, .1f}, {unit_m, 0, .7f * k}, .014f, steel, 10);
        })));
        size_t serial = 0;
        for (auto& run : runs({GapKind::Gate, GapKind::Missing})) {
            auto t = track(run, unit_m);
            covers(t, .61f);
            reserve_track(t, .305f);
            for (size_t i = 0; i < t.bays(); ++i) {
                auto r = rng("place", serial++);
                size_t pick = r.range_int(0, 3);
                auto state = vary(r, .09f);
                if (fallen(t, i)) topple(models[pick], t, i, unit_m, .305f, .08f, H, r);
                else fit(models[pick], t, i, ground(t.st[i].p), ground(t.st[i + 1].p), unit_m, state);
            }
        }
        tall = H;
        rubble(rocks(3, concrete, {1, .8f, .6f}), 7, .3f, .12f);
        gates(Leaf::Boom, H, "steel");
    }

    void sandbag() {
        float H = height(1);
        constexpr float len = .46f, deep = .29f, thick = .125f;
        auto cloth = text("bag", "burlap");
        std::vector<size_t> bags;
        for (int v = 0; v < 7; ++v) bags.push_back(repeat(model([&](Frame f) {
            auto r = rng("bag", v);
            Vec3 q = r.unit_sphere() * 15;
            float flop = r.range(-.02f, .02f), tint = r.range(-.4f, .4f);
            auto m = make_grid(34, 26, finish(v == 6 ? "poly_bag" : cloth), kFixture, [&](float u, float w, SurfaceAttrs& a) {
                // The filled body, squeezed flat where the mouth is sewn and at the bottom seam.
                float x = 2 * u - 1, th = kTwoPi * w, c = std::cos(th), s = std::sin(th), end = std::abs(x);
                float body = std::pow(std::max(0.f, 1 - std::pow(end, 3.6f)), .42f), hem = smoothstep(.86f, .97f, end);
                float y = (c < 0 ? -1.f : 1.f) * std::pow(std::abs(c), .72f), z = (s < 0 ? -1.f : 1.f) * std::pow(std::abs(s), .8f);
                Vec3 p{x * len / 2, y * deep / 2 * lerpf(std::max(body, .02f), .74f, hem * (1 - body)), z * thick / 2 * std::max(body, .035f)};
                float crease = gradient_noise(q + p * Vec3{9, 26, 9}) * smoothstep(.45f, .9f, end);
                p.z += .008f * gradient_noise(q + p * 13) + .01f * crease + flop * x * x;
                p.y += .007f * gradient_noise(q + p * 11 + Vec3{7, 0, 0});
                a.color_jitter = clampf(tint + .6f * fbm(q + p * 7, 3), -1, 1);
                a.ao = 1 - .45f * smoothstep(.2f, -.9f, z);
                return p;
            });
            weld(m, 34, 26);
            f.add(m);
            for (float e : {-1.f, 1.f}) f.rod({e * len * .462f, -deep * .33f, flop}, {e * len * .462f, deep * .33f, flop}, .0035f, finish("canvas_hose"), 6);
        })));
        size_t serial = 0;
        int layers = std::max(1, int(std::lround(H / (thick * .86f))));
        constexpr float sunk = .045f; // the lowest course beds into the soil
        float rise = (H + sunk) / layers, lean = .02f;
        for (auto& run : runs({GapKind::Gate, GapKind::Missing})) {
            auto t = track(run, .9f);
            covers(t, 2 * deep);
            reserve_track(t, deep);
            for (int k = 0; k < layers; ++k) {
                float h = (k + .46f) * rise - sunk, out = deep * .52f + lean * (layers - 1 - k) * .5f;
                bool header = k % 4 == 3 || k + 1 == layers; // bags laid across bind the two leaves
                for (float way : {-1.f, 1.f}) {
                    if (header && way > 0) continue;
                    auto r = rng("layer", serial++);
                    float step = header ? deep * .97f : len * .94f;
                    lay_side(t, header ? 0 : way * out, k & 1 ? step / 2 : 0, r, [&](Rng& q) { return step * q.range(.95f, 1.05f); }, [&](Vec2 p, Vec2 d, float w, float s, Rng& q) {
                        float yaw = q.normal() * .05f, tip = q.normal() * .03f, slide = q.normal() * (.008f + .02f * age), sag = q.uniform() * .014f * (1 + age);
                        size_t pick = q.chance(.06f) ? 6 : q.range_int(0, 5);
                        auto state = vary(q, .12f);
                        if (h > H * standing(s)) return;
                        float slope = std::atan2(ground(p + d * .2f) - ground(p - d * .2f), .4f);
                        Mat4 turn = Mat4::rotation_z(std::atan2(d.y, d.x) + yaw) * Mat4::rotation_y(-slope + tip);
                        Vec3 size = header ? Vec3{(2 * out + deep) / len, w / deep * 1.05f, 1.12f} : Vec3{w / len * 1.05f, 1, 1.12f};
                        if (header) turn = Mat4::rotation_z(std::atan2(d.y, d.x) + yaw) * Mat4::rotation_y(-slope) * Mat4::rotation_z(kHalfPi);
                        put(bags[pick], Mat4::translation(seat(p + left(d) * slide, h - sag)) * turn * Mat4::scale(size), state);
                    });
                }
            }
        }
        tall = H;
        spoil(deep * .8f, .22f, "sand_fill");
        rubble(bags, 9, deep, 1, .8f);
        gates(Leaf::Boom, H, "timber");
    }
    static void weld(Mesh& m, int nx, int ny) { // first and last row of a tube
        for (int i = 0; i <= nx; ++i) m.normals[i] = m.normals[ny * (nx + 1) + i] = normalize(m.normals[i] + m.normals[ny * (nx + 1) + i]);
    }

    void guard_rail() {
        float H = height(.75f), way = text("side", "left") == "right" ? -1.f : 1.f;
        M steel = finish(age > .85f ? "rust" : "zinc"), block = finish("timber"), bolt = finish("dark_steel");
        // Two corrugations of the beam, as height and depth.
        constexpr Vec2 beam[] = {{-.156f, .004f}, {-.142f, .02f}, {-.128f, .067f}, {-.108f, .081f}, {-.088f, .081f}, {-.068f, .067f}, {-.03f, .007f}, {0, 0},
                                 {.03f, .007f}, {.068f, .067f}, {.088f, .081f}, {.108f, .081f}, {.128f, .067f}, {.142f, .02f}, {.156f, .004f}};
        constexpr int nb = std::size(beam) - 1;
        size_t serial = 0;
        for (auto& f : fences(1.905f)) {
            float z = H - .156f;
            for (size_t i = 0; i < f.count(); ++i) {
                auto& p = f.posts[i];
                auto r = rng("post_tint", serial++);
                Vec3 x = xyz(p.along);
                auto s = solid();
                float tint = r.range(-.3f, .3f);
                for (float e : {-.075f, .075f}) s.beam(p.at(-.9f, e), p.at(H + .02f, e), .1f, .006f, steel, xyz(p.side), .001f, tint);
                s.beam(p.at(-.9f), p.at(H + .02f), .006f, .15f, steel, xyz(p.side), .001f, tint);
                s.beam(p.at(z - .18f, way * .155f), p.at(z + .18f, way * .155f), .15f, .155f, block, xyz(p.side), .005f, tint);
                s.rod(p.at(z, way * .22f), p.at(z, way * .262f), .016f, bolt, 6);
                if (i % 4 == 0) {
                    s.beam(p.at(H + .02f, way * .155f), p.at(H + .1f, way * .155f), .09f, .004f, finish("white"), x);
                    s.beam(p.at(H + .035f, way * .155f), p.at(H + .09f, way * .155f), .07f, .009f, finish("yellow"), x);
                }
            }
            for (size_t i = 0; i < f.t.bays(); ++i) {
                auto r = rng("beam", serial++);
                Vec3 q = r.unit_sphere() * 7;
                float kink = (1 - std::min(standing(f.posts[i].s), standing(f.posts[i + 1].s))) * .22f + .012f * age;
                auto m = make_grid(16, nb, steel, kFixture, [&](float u, float v, SurfaceAttrs& a) {
                    Vec2 b0 = beam[int(std::lround(v * nb))];
                    float bend = kink * gradient_noise(q + Vec3{u * 2.6f, 0, 0}) * std::sin(kPi * u);
                    a.color_jitter = .4f * gradient_noise(q + Vec3{u * 6, v * 3, 2});
                    Vec3 p = lerp(f.posts[i].at(z + b0.x, way * (.235f + b0.y)), f.posts[i + 1].at(z + b0.x, way * (.235f + b0.y)), u);
                    return rest(p + xyz(left(f.t.dir(i))) * bend + Z * (bend * .3f), .02f);
                });
                solid().add(m);
                if (i % 2) continue; // lapped joint every second post
                for (float h : {-.1f, -.04f, .04f, .1f})
                    for (float u : {.015f, .055f}) {
                        Vec3 p = lerp(f.posts[i].at(z + h, way * .3f), f.posts[i + 1].at(z + h, way * .3f), u);
                        solid().rod(p, p + xyz(f.posts[i].side) * (way * .018f), .013f, bolt, 8);
                    }
            }
            if (!f.t.closed)
                for (int e : {0, 1}) { // rounded end shoe
                    auto& p = e ? f.posts.back() : f.posts.front();
                    Vec3 out = xyz(p.along) * (e ? 1.f : -1.f);
                    solid().add(make_grid(14, 6, steel, kFixture, [&](float u, float v) {
                        float th = kPi * u;
                        return p.at(z + lerpf(-.17f, .17f, v), way * (.235f + .04f - .13f + .13f * std::cos(th))) + out * (.05f + .16f * std::sin(th));
                    }));
                    if (p.end && standing(p.s) > .9f) solid().add(make_grid(4, 4, finish("yellow"), kFixture, [&](float u, float v) {
                        float th = kPi * lerpf(.3f, .7f, u);
                        return p.at(z + lerpf(-.12f, .12f, v), way * (.235f + .04f - .13f + .135f * std::cos(th))) + out * (.05f + .165f * std::sin(th));
                    }));
                }
        }
        gates(Leaf::Bars, H, "steel");
    }

    // Conduits -------------------------------------------------------------------------------------------------------

    // How far a chainage lies inside a crossing, in metres. Negative outside.
    float crossing(float s) const {
        float in = -INFINITY;
        for (auto& g : spec.gaps)
            if (g.kind == GapKind::Gate) in = std::max(in, std::min(s - g.s0, g.s1 - s));
        return in;
    }
    // A stiff line laid on the ground: corners are swept bends, and it bridges hollows narrower than its stiffness.
    std::vector<Vec3> laid(const Run& run, float step, int stiffness, float wander, std::string_view tag, uint64_t index, std::vector<float>* chain_out = nullptr) const {
        auto t = track(run, step);
        Vec3 q = rng(tag, index).unit_sphere() * 41;
        std::vector<Vec3> p;
        for (auto& s : t.st) {
            float free = t.closed ? 1 : smoothstep(0, 1, std::min(s.s - t.begin(), t.end() - s.s));
            p.push_back(xyz(s.p + unit(s.m) * (wander * free * (gradient_noise(q + Vec3{s.s * .55f, 0, 0}) + .4f * gradient_noise(q + Vec3{s.s * 1.7f, 4, 0})))));
        }
        for (int pass = 0; pass < 5; ++pass) {
            auto old = p;
            for (size_t i = 1; i + 1 < p.size(); ++i) p[i] = (old[i - 1] + old[i] * 2 + old[i + 1]) / 4;
        }
        std::vector<float> floor;
        for (auto& v : p) floor.push_back(v.z = ground({v.x, v.y}));
        for (int pass = 0; pass < stiffness; ++pass) {
            auto old = p;
            for (size_t i = 1; i + 1 < p.size(); ++i) p[i].z = std::max(floor[i], (old[i - 1].z + old[i].z * 2 + old[i + 1].z) / 4);
        }
        if (chain_out)
            for (auto& s : t.st) chain_out->push_back(s.s);
        return p;
    }

    void pipe() {
        float r0 = num("diameter_m", .11f) / 2;
        auto stock = text("material", "hdpe");
        bool steel = stock == "zinc" || stock == "rust" || stock == "dark_steel";
        M body = finish(stock), fitting = finish(steel ? "zinc" : "dark_steel"), bolt = finish("zinc"), wheel = finish("red");
        size_t serial = 0;
        for (auto& run : runs({GapKind::Missing, GapKind::Collapsed})) {
            std::vector<float> s;
            auto p = laid(run, .4f, steel ? 14 : 5, steel ? 0 : .07f, "lay", serial, &s);
            b.tile.instances[spec.meta].area_m2 += 2 * r0 * (s.back() - s.front());
            for (size_t i = 0; i < p.size(); ++i) {
                float in = crossing(s[i]);
                p[i].z = lerpf(p[i].z + r0 * .84f, ground({p[i].x, p[i].y}) - r0 - .05f, smoothstep(-.45f, .15f, in));
            }
            solid().pipe(p, r0, body, 18);
            float last = -INFINITY;
            for (size_t i = 1; i + 1 < p.size(); ++i) {
                Vec3 d = normalize(p[i + 1] - p[i - 1]);
                bool end = i == 1 || i + 2 == p.size();
                if (crossing(s[i]) > -.5f || (s[i] - last < 5.8f && !end)) continue;
                last = s[i];
                auto f = solid();
                if (steel) { // bolted flanges
                    for (float o : {-.013f, .013f}) f.rod(p[i] + d * (o - .009f), p[i] + d * (o + .009f), r0 * 1.62f, fitting, 24);
                    Basis e = Basis::from_normal(d);
                    for (int k = 0; k < 8; ++k) {
                        Vec3 o = p[i] + (e.tangent * std::cos(kTwoPi * k / 8) + e.bitangent * std::sin(kTwoPi * k / 8)) * (r0 * 1.36f);
                        f.rod(o - d * .036f, o + d * .036f, r0 * .1f + .003f, bolt, 6);
                    }
                } else { // compression coupling
                    f.rod(p[i] - d * r0 * 1.5f, p[i] + d * r0 * 1.5f, r0 * 1.24f, fitting, 20);
                    for (float o : {-1.f, 1.f}) f.rod(p[i] + d * (o * r0 * 1.5f - r0 * .4f), p[i] + d * (o * r0 * 1.5f + r0 * .4f), r0 * 1.42f, body, 12);
                }
                Vec3 side = normalize(cross(Z, d)); // a block keeps every joint off the ground
                float g = ground({p[i].x, p[i].y});
                f.local(Mat4::from_basis(normalize(xyz(Vec2{d.x, d.y})), side, Z, {p[i].x, p[i].y, g})).box({0, 0, (p[i].z - r0 - g - .12f) / 2}, {.16f, 3.4f * r0 + .08f, std::max(.02f, p[i].z - r0 * .9f - g + .12f)}, finish("concrete"), .008f);
            }
            float every = num("valve_m", 32), at = s.front() + std::min(3.f, (s.back() - s.front()) * .4f);
            for (; every > 0 && at < s.back() - .6f; at += every) {
                size_t i = std::clamp<size_t>(std::lower_bound(s.begin(), s.end(), at) - s.begin(), 1, p.size() - 2);
                if (crossing(s[i]) > -.7f) continue;
                Vec3 d = normalize(p[i + 1] - p[i - 1]), side = normalize(cross(Z, d)), up = cross(d, side), o = p[i];
                auto f = solid();
                f.rod(o - d * r0 * 2, o + d * r0 * 2, r0 * 1.35f, finish("blue"), 20);
                for (float e : {-2.f, 2.f}) f.rod(o + d * (e * r0 - .011f), o + d * (e * r0 + .011f), r0 * 1.85f, finish("blue"), 22);
                f.rod(o, o + up * r0 * 3, r0 * .8f, finish("blue"), 16, 0, .7f);
                f.rod(o + up * r0 * 3, o + up * (r0 * 3 + .1f), .011f, bolt, 8);
                Vec3 c = o + up * (r0 * 3 + .1f);
                std::vector<Vec3> rim;
                float rw = r0 * 1.5f + .03f;
                for (int k = 0; k <= 24; ++k) rim.push_back(c + (d * std::cos(kTwoPi * k / 24) + side * std::sin(kTwoPi * k / 24)) * rw);
                f.pipe(rim, .008f, wheel, 8);
                for (int k = 0; k < 4; ++k) f.rod(c, c + (d * std::cos(kHalfPi * k + .4f) + side * std::sin(kHalfPi * k + .4f)) * rw, .006f, wheel, 6);
                // Kerbs of a valve box stand round it.
                if (on("valve_box", true)) {
                    float g = ground({o.x, o.y}), bw = r0 * 2 + .28f;
                    auto box = f.local(Mat4::from_basis(normalize(xyz(Vec2{d.x, d.y})), side, Z, {o.x, o.y, g}));
                    for (float e : {-1.f, 1.f}) {
                        box.box({0, e * bw, -.02f}, {2 * bw + .1f, .1f, .3f}, finish("concrete"), .01f);
                        box.box({e * bw, r0 + .02f + (bw - r0) / 2, -.02f}, {.1f, bw - r0 - .04f, .3f}, finish("concrete"), .008f);
                        box.box({e * bw, -(r0 + .02f + (bw - r0) / 2), -.02f}, {.1f, bw - r0 - .04f, .3f}, finish("concrete"), .008f);
                    }
                }
            }
            ++serial;
        }
        for (auto& g : spec.gaps) { // a worn slab protects the pipe where people and carts cross
            if (g.kind != GapKind::Gate || !on("slab", false)) continue;
            Vec2 a = position(g.s0), c = position(g.s1), d = unit(c - a);
            Vec3 x = normalize(xyz(c - a, ground(c) - ground(a)));
            solid().local(Mat4::from_basis(x, xyz(left(d)), cross(x, xyz(left(d))), seat((a + c) * .5f))).box({0, 0, -.02f}, {length(c - a), .7f, .09f}, finish("concrete"), .012f);
        }
        tall = 2 * r0;
    }

    void hose() {
        float r0 = num("diameter_m", .064f) / 2;
        auto stock = text("material", "rubber");
        bool flat = on("flat", stock == "canvas_hose");
        M body = finish(stock), brass = finish("brass");
        size_t serial = 0;
        for (auto& run : runs({GapKind::Missing, GapKind::Collapsed})) {
            std::vector<float> s;
            auto coarse = laid(run, .22f, 2, .32f, "lay", serial, &s);
            b.tile.instances[spec.meta].area_m2 += 2 * r0 * (s.back() - s.front());
            float half_z = flat ? r0 * .34f : r0, half_y = flat ? r0 * 1.42f : r0;
            for (size_t i = 0; i < coarse.size(); ++i)
                coarse[i].z = lerpf(coarse[i].z + half_z * .85f, ground({coarse[i].x, coarse[i].y}) - half_z - .03f, smoothstep(-.35f, .12f, crossing(s[i])) * !flat);
            float ring = flat ? .05f : std::max(.011f, (s.back() - s.front()) / 6000);
            int per = std::max(2, 2 * int(std::ceil(.22f / ring / 2))), n = int(coarse.size() - 1) * per;
            auto at = [&](float k) {
                size_t i = std::min<size_t>(size_t(k), coarse.size() - 2);
                float u = k - i;
                Vec3 a = coarse[i ? i - 1 : 0], p = coarse[i], q = coarse[i + 1], c = coarse[std::min(i + 2, coarse.size() - 1)];
                return (p * 2 + (q - a) * u + (a * 2 - p * 5 + q * 4 - c) * (u * u) + (p * 3 - a - q * 3 + c) * (u * u * u)) * .5f;
            };
            constexpr int sides = 14;
            auto m = make_grid(sides, n, body, kFixture, [&](float u, float v, SurfaceAttrs& a) {
                float k = v * (coarse.size() - 1);
                Vec3 p = at(k), d = normalize(at(std::min(k + .05f, float(coarse.size() - 1))) - at(std::max(0.f, k - .05f))), side = normalize(cross(Z, d)), up = cross(d, side);
                float th = kTwoPi * u, rib = !flat && (int(std::lround(v * n)) & 1) ? .9f : 1.f;
                a.color_jitter = .5f * gradient_noise(p * 2.3f);
                float crimp = flat ? 1 + .1f * gradient_noise(p * 6) : 1;
                return p + side * (std::cos(th) * half_y * rib) + up * (std::sin(th) * half_z * rib * crimp);
            });
            weld_seam(m, sides);
            solid().add(m);
            float span = s.back() - s.front();
            int joints = std::max(1, int(std::lround(span / num("coupling_m", 15))));
            for (int j = 0; j <= joints; ++j) {
                float k = clampf(float(j) / joints * (coarse.size() - 1), .16f, coarse.size() - 1.16f);
                Vec3 o = at(k), d = normalize(at(k + .1f) - at(k - .1f)), up = Z * (r0 - half_z) * .8f;
                auto f = solid();
                f.rod(o + up - d * .055f, o + up + d * .055f, r0 * 1.1f, brass, 20);
                f.rod(o + up - d * .02f, o + up + d * .02f, r0 * 1.4f, brass, 6);
                for (float e : {-.052f, .052f}) f.rod(o + up + d * (e - .008f), o + up + d * (e + .008f), r0 * 1.24f, finish("zinc"), 18);
            }
            ++serial;
        }
        tall = 2 * r0;
    }

    void ground_cable() {
        float r0 = num("diameter_m", .034f) / 2;
        int count = std::clamp(int(num("cables", 3)), 1, 16);
        auto cover = text("ramp", "yellow");
        M jacket = finish(text("material", "rubber")), lug = finish("dark_steel");
        size_t serial = 0;
        for (auto& run : runs({GapKind::Missing, GapKind::Collapsed})) {
            float spread = .85f * r0 * count;
            for (int k = 0; k < count; ++k) {
                std::vector<float> s;
                auto trunk = laid(run, .2f, 1, .16f, "lay", serial, &s), own = trunk;
                auto r = rng("cable", serial * 32 + k);
                Vec3 q = r.unit_sphere() * 33;
                float rad = r0 * r.range(.88f, 1.08f);
                for (size_t i = 0; i < own.size(); ++i) {
                    Vec3 d = normalize(trunk[std::min(i + 1, own.size() - 1)] - trunk[i ? i - 1 : 0]);
                    float tied = .5f + .5f * std::cos(s[i] * kTwoPi / 2.6f), in = smoothstep(-.8f, 0, crossing(s[i])); // strapped into a bundle at intervals
                    float lane = (k - (count - 1) * .5f) * 2.1f * r0, roam = (.05f + spread) * gradient_noise(q + Vec3{s[i] * .5f, 0, 0}) * 2.2f * (1 - .8f * tied);
                    Vec2 p = Vec2{trunk[i].x, trunk[i].y} + left(Vec2{d.x, d.y}) * lerpf(lane * lerpf(1.5f, .8f, tied) + roam, lane * 1.35f, in);
                    float pile = (k % 3 == 2 ? 1.5f * r0 * tied : 0) * (1 - in);
                    own[i] = seat(p, rad * .92f + pile);
                }
                strand(wire(jacket), own, rad, r.range(-.6f, .6f));
                for (int e : {0, 1}) { // plug and lug
                    Vec3 o = e ? own.back() : own.front(), d = normalize(e ? o - own[own.size() - 2] : o - own[1]);
                    solid().rod(o - d * .09f, o + d * .02f, rad * 1.5f, finish(k % 3 == 0 ? "red" : k % 3 == 1 ? "dark_steel" : "blue"), 14);
                    solid().rod(o + d * .02f, o + d * .06f, rad * .9f, lug, 10);
                }
            }
            std::vector<float> s;
            auto trunk = laid(run, .2f, 1, .16f, "lay", serial, &s);
            for (size_t i = 6; i + 6 < trunk.size(); i += 13) { // straps
                if (crossing(s[i]) > -.6f) continue;
                Vec3 d = normalize(trunk[i + 1] - trunk[i - 1]), side = normalize(cross(Z, d)), up = cross(d, side);
                std::vector<Vec3> band;
                for (int k = 0; k <= 12; ++k) band.push_back(trunk[i] + side * ((spread + r0 * 1.6f) * std::cos(kPi * k / 12)) + up * (r0 * .2f + r0 * 3.1f * std::sin(kPi * k / 12)));
                strand(wire(finish("white")), band, .003f);
            }
            b.tile.instances[spec.meta].area_m2 += 2 * spread * (s.back() - s.front());
            for (size_t i = 0; i + 1 < s.size(); ++i) { // drive-over ramp, one moulding after the other
                if (crossing(s[i]) < 0 || (i && crossing(s[i - 1]) >= 0)) continue;
                float from = s[i], to = from;
                for (auto& g : spec.gaps)
                    if (g.kind == GapKind::Gate && s[i] >= g.s0 && s[i] <= g.s1) from = g.s0, to = g.s1;
                int n = std::max(1, int(std::lround((to - from) / .9f)));
                auto on_trunk = [&](float x) {
                    size_t k = std::clamp<size_t>(std::upper_bound(s.begin(), s.end(), x) - s.begin(), 1, s.size() - 1) - 1;
                    return lerp(trunk[k], trunk[k + 1], saturate((x - s[k]) / (s[k + 1] - s[k])));
                };
                for (int k = 0; k < n; ++k) {
                    Vec3 a = on_trunk(lerpf(from, to, float(k) / n)), c = on_trunk(lerpf(from, to, float(k + 1) / n));
                    a.z = ground({a.x, a.y}), c.z = ground({c.x, c.y});
                    Vec3 x = normalize(c - a), y = normalize(cross(Z, x));
                    float len = length(c - a), core = spread + r0 * 2, high = 2.4f * r0 + .02f, wide = core + .2f;
                    auto f = solid().local(Mat4::from_basis(x, y, cross(x, y), a));
                    extrude(f, {{-wide, -.03f}, {-wide, .012f}, {-core, high}, {core, high}, {wide, .012f}, {wide, -.03f}}, .004f, len - .004f, finish("rubber"));
                    f.box({len / 2, 0, high + .004f}, {len - .02f, 2 * core * .92f, .014f}, finish(cover), .004f);
                    for (int j = 0; j < 9; ++j)
                        for (float e : {-1.f, 1.f}) {
                            float px = len * (j + .5f) / 9;
                            f.beam({px, e * (wide - .02f), .021f}, {px, e * (core + .02f), high - .002f}, .022f, .008f, finish("rubber"), Z, .002f);
                        }
                }
            }
            ++serial;
        }
        tall = 3 * r0;
    }

    // Open drains ----------------------------------------------------------------------------------------------------

    // Open the terrain along a channel. The height field stays whole for everything that is placed on it, so the triangles
    // over the channel are collapsed and what is left of them is drawn beside it, bound to the same rasters.
    void open_terrain(const Track& t, float half) {
        auto& land = b.tile.scene.terrain;
        auto& tile = b.tile;
        Mesh whole;
        whole.positions = land.positions;
        whole.indices = land.indices;
        geom_ops::compute_normals(whole);
        struct Corner {
            Vec2 p;
            Vec3 w; // barycentric
            Corner operator+(const Corner& o) const { return {p + o.p, w + o.w}; }
            Corner operator-(const Corner& o) const { return {p - o.p, w - o.w}; }
            Corner operator*(float k) const { return {p * k, w * k}; }
        };
        std::map<size_t, std::vector<std::vector<Corner>>> left_over;
        for (size_t i = 0; i < t.bays(); ++i) {
            Vec2 q[] = {t.on(i, 0, -half) + origin, t.on(i, 1, -half) + origin, t.on(i, 1, half) + origin, t.on(i, 0, half) + origin};
            Vec2 lo = q[0], hi = q[0];
            for (Vec2 p : q) lo = {std::min(lo.x, p.x), std::min(lo.y, p.y)}, hi = {std::max(hi.x, p.x), std::max(hi.y, p.y)};
            if (hi.x < tile.min_xy.x || hi.y < tile.min_xy.y || lo.x > tile.max_xy.x || lo.y > tile.max_xy.y) continue;
            Vec2 nw = grid(tile, {lo.x, hi.y}), se = grid(tile, {hi.x, lo.y});
            for (int y = int(nw.y); y <= std::min(tile.rows - 2, int(se.y)); ++y)
                for (int x = int(nw.x); x <= std::min(tile.cols - 2, int(se.x)); ++x)
                    for (int k : {0, 1}) {
                        size_t f = 2 * (size_t(y) * (tile.cols - 1) + x) + k;
                        auto it = left_over.find(f);
                        std::vector<std::vector<Corner>> parts;
                        if (it != left_over.end()) parts = it->second;
                        else {
                            auto* v = &land.indices[3 * f];
                            if (v[0] == v[1]) continue; // opened by another drain
                            auto corner = [&](int j) { return Corner{{land.positions[v[j]].x, land.positions[v[j]].y}, {j == 0 ? 1.f : 0.f, j == 1 ? 1.f : 0.f, j == 2 ? 1.f : 0.f}}; };
                            parts = {{corner(0), corner(1), corner(2)}};
                        }
                        std::vector<std::vector<Corner>> rest;
                        bool touched = false;
                        for (auto& part : parts) {
                            auto inside = part;
                            std::vector<std::vector<Corner>> outside;
                            for (int e = 0; e < 4 && !inside.empty(); ++e) {
                                Vec2 a = q[e], d = unit(q[(e + 1) % 4] - a);
                                auto out = clip(inside, [&](const Corner& c) { return -cross2(d, c.p - a); });
                                if (out.size() > 2) outside.push_back(std::move(out));
                                inside = clip(inside, [&](const Corner& c) { return cross2(d, c.p - a); });
                            }
                            float area = 0;
                            for (size_t j = 2; j < inside.size(); ++j) area += cross2(inside[j - 1].p - inside[0].p, inside[j].p - inside[0].p);
                            if (area < 1e-6f) rest.push_back(part);
                            else {
                                touched = true;
                                rest.insert(rest.end(), outside.begin(), outside.end());
                            }
                        }
                        if (touched) left_over[f] = std::move(rest);
                    }
        }
        if (left_over.empty()) return;
        auto group = patch(tile, "drain_bank");
        auto& scene = tile.scene;
        Mesh m;
        m.name = "drain_bank";
        m.default_material = land.default_material;
        m.default_part = land.default_part;
        m.terrain_raster = land.terrain_raster;
        m.albedo_blend = land.albedo_blend;
        for (auto& [f, parts] : left_over) {
            auto* v = &land.indices[3 * f];
            for (auto& part : parts) {
                uint32_t first = m.positions.size();
                auto mean = [&](const std::vector<Vec3>& from, Vec3 w) { return from[v[0]] * w.x + from[v[1]] * w.y + from[v[2]] * w.z; };
                for (auto& c : part) {
                    Vec3 p = mean(land.positions, c.w);
                    m.positions.push_back({c.p.x, c.p.y, p.z});
                    m.normals.push_back(normalize(mean(whole.normals, c.w)));
                }
                for (uint32_t j = 2; j < part.size(); ++j) {
                    if (cross2(part[j - 1].p - part[0].p, part[j].p - part[0].p) < 1e-9f) continue;
                    m.indices.insert(m.indices.end(), {first, first + j - 1, first + j});
                    m.face_materials.push_back(land.face_materials[f]);
                    m.face_parts.push_back(land.face_parts[f]);
                }
            }
            v[1] = v[2] = v[0];
        }
        geom_ops::ensure_attrs(m);
        geom_ops::compute_tangents(m);
        scene.terrain_prototypes[scene.terrain_instances[group].prototype_index].meshes.push_back(std::move(m));
        scene.terrain_instances[group].add({}, {});
    }

    void drain() {
        float W = num("width_m", .45f) / 2, depth = spec.height_m > 0 ? spec.height_m : num("depth_m", .42f), flow = clampf(num("flow", .5f), 0, 1);
        auto lining = text("lining", "concrete");
        if (lining != "concrete" && lining != "stone" && lining != "earth") unknown("lining", lining);
        bool earth = lining == "earth", stone = lining == "stone";
        float wall = earth ? .22f : stone ? .16f : .085f, lip = earth ? 0 : .035f;
        auto lining_name = earth ? "silt" : stone ? "mortar" : "concrete";
        M lined = finish(lining_name), silt = finish("silt"), water = finish("greywater");
        auto cover = text("crossing", "");
        if (!cover.empty() && cover != "slab" && cover != "planks" && cover != "grate") unknown("crossing", cover);
        auto stones = stone ? rocks(8, finish("fieldstone"), {1, 1, 1}, 2, .55f) : std::vector<size_t>{};
        size_t serial = 0;
        // A slab bridges a doorway. Anything wider is a road, which the water passes in a culvert.
        auto culvert = [](const LinearGap& g) { return g.kind == GapKind::Gate && g.s1 - g.s0 > 2.4f; };
        // Grade the whole line, including buried crossings. A closed
        // ditch drains from a divide to a sump.
        int steps = std::max(2, int(std::ceil(total / .4f)));
        float pitch = total / steps;
        std::vector<float> grade(steps + 1);
        for (int i = 0; i <= steps; ++i) grade[i] = ground(position(i * pitch)) - depth;
        auto smooth = [&] {
            auto old = grade;
            for (int i = 1; i < steps; ++i) grade[i] = (old[i - 1] + 2 * old[i] + old[i + 1]) * .25f;
        };
        for (int pass = 0; pass < 24; ++pass) smooth();
        auto fall = [&](int first, int last) {
            int d = first < last ? 1 : -1;
            for (int i = first; i != last; i += d)
                grade[i + d] = std::min(grade[i + d], grade[i] - .003f * pitch);
        };
        if (spec.closed) {
            int divide = int(std::max_element(grade.begin(), grade.end() - 1) - grade.begin());
            int outlet = int(std::min_element(grade.begin(), grade.end() - 1) - grade.begin());
            if (divide == outlet) outlet = steps / 2;
            // Unroll at the divide, then join both falls at the lower outlet.
            std::rotate(grade.begin(), grade.begin() + divide, grade.begin() + steps);
            grade.back() = grade.front();
            outlet = (outlet + steps - divide) % steps;
            fall(0, outlet);
            fall(steps, outlet);
            std::rotate(grade.begin(), grade.begin() + steps - divide, grade.begin() + steps);
            grade.back() = grade.front();
        } else {
            // Balance cut and fill on a reverse slope. Average the downhill
            // envelopes from both ends, each with a 3 mm/m minimum fall.
            bool reverse = grade.front() < grade.back();
            if (reverse) std::reverse(grade.begin(), grade.end());
            auto fill = grade;
            fall(0, steps);
            for (int i = steps; i > 0; --i) fill[i - 1] = std::max(fill[i - 1], fill[i] + .003f * pitch);
            for (int i = 0; i <= steps; ++i) grade[i] = lerpf(grade[i], fill[i], .55f);
            for (int pass = 0; pass < 8; ++pass) smooth();
            if (reverse) std::reverse(grade.begin(), grade.end());
        }
        auto invert = [&](float s) {
            if (spec.closed) s -= total * std::floor(s / total);
            float k = clampf(s / pitch, 0, float(steps));
            int i = std::min(int(k), steps - 1);
            return lerpf(grade[i], grade[i + 1], k - i);
        };
        for (auto& run : runs([&](const LinearGap& g) { return g.kind == GapKind::Missing || culvert(g); })) {
            constexpr float shoulder = .22f;
            float outside = W + wall + shoulder;
            auto t = unfolded(track(run, .35f), outside);
            covers(t, 2 * W);
            reserve_track(t, outside);
            open_terrain(t, outside - .025f);
            Vec3 q = rng("relief", serial).unit_sphere() * 27;
            std::vector<float> bed;
            for (auto& s : t.st) bed.push_back(invert(s.s));
            auto edge = [&](size_t i, float up) { return bed[i] + depth + up; };
            // The shoulder returns to the cut DEM beyond the straight channel lip.
            for (float way : {-1.f, 1.f}) {
                skins.push_back(swept(t, 3, silt, [&](size_t i, float v, SurfaceAttrs&) {
                    float u = way < 0 ? v : 1 - v;
                    float x = way * (outside - shoulder * u);
                    float z = ground(t.st[i].p + t.st[i].m * x);
                    return Vec2{x, lerpf(z + .012f, edge(i, 0), u)};
                }));
                skins.push_back(swept(t, 1, silt, [&](size_t i, float v, SurfaceAttrs&) {
                    float x = way * outside;
                    return Vec2{x, ground(t.st[i].p + t.st[i].m * x) + .012f - .25f * (way < 0 ? 1 - v : v)};
                }));
            }
            auto rough = [&](size_t i, float a, float c) { return gradient_noise(q + Vec3{t.st[i].s * 1.9f, a * 5, c}); };
            float ruin = .02f * age, shape = earth ? .5f : stone ? .9f : 1.f;
            struct Edge { Vec2 a, c; bool deep_a, deep_c; }; // lateral and height, from the ground or from the bed
            std::vector<Edge> section;
            for (float way : {-1.f, 1.f}) {
                Edge outer{{way * (W + wall), -.12f}, {way * (W + wall), lip}, false, false}, rim{{way * (W + wall), lip}, {way * W, lip}, false, false},
                     bank{{way * W, lip}, {way * W * shape, 0}, false, true};
                if (way < 0) section.insert(section.end(), {outer, rim, bank, {{-W * shape, 0}, {W * shape, 0}, true, true}});
                else for (auto e : {bank, rim, outer}) section.push_back({e.c, e.a, e.deep_c, e.deep_a});
            }
            for (size_t k = 0; k < section.size(); ++k) {
                auto& e = section[k];
                int cuts = k == 2 || k == 4 ? 5 : k == 3 ? 4 : 1;
                auto side = swept(t, cuts, lined, [&](size_t i, float v, SurfaceAttrs& a) {
                    auto height_of = [&](Vec2 p, bool deep) { return deep ? bed[i] + p.y : edge(i, p.y); };
                    float za = height_of(e.a, e.deep_a), zc = height_of(e.c, e.deep_c), lat = lerpf(e.a.x, e.c.x, v), z = lerpf(za, zc, v);
                    float amp = earth ? .05f : stone ? .012f : ruin * .2f, fade = v * (1 - v) * 4; // edges stay joined
                    lat += amp * fade * rough(i, lat, z);
                    if (earth && k != 3) z += .035f * rough(i, lat * 2, 3) * (k == 1 || k == 5 ? 0 : fade);
                    float deep = saturate((edge(i, 0) - z) / depth);
                    a.color_jitter = clampf(.8f * rough(i, lat, z * 6) - .7f * deep, -1, 1);
                    a.moisture = 0;
                    a.wear = .2f + .5f * deep;
                    a.ao = 1 - .55f * deep;
                    a.drip_factor = deep;
                    return Vec2{lat, z};
                });
                paint(side, lining_name, [&](Vec3 p, Vec3 rgb) {
                    float deep = saturate((ground({p.x, p.y}) + lip - p.z) / depth), edge_noise = gradient_noise(q + p * 5);
                    Vec3 c = grime(rgb, p, 1, q, .45f + .4f * age);
                    // Algae and a black tide line mark how high the drain runs.
                    c = lerp(c, {.045f, .05f, .028f}, .8f * smoothstep(.3f, .75f, deep + .16f * edge_noise));
                    return lerp(c, {.13f, .095f, .062f}, .5f * (1 - smoothstep(0, .2f, deep)) * saturate(.6f + edge_noise));
                });
                skins.push_back(std::move(side));
            }
            for (size_t i : {size_t(0), t.st.size() - 1}) { // headwalls close the ends
                if (t.closed) break;
                float out = i ? -.02f : .02f;
                Vec2 d = t.dir(i ? t.bays() - 1 : 0);
                float top = edge(i, lip);
                solid().local(Mat4::from_basis(xyz(d), xyz(left(d)), Z, xyz(t.st[i].p, bed[i]))).box({out, 0, (top - bed[i]) / 2 - .02f}, {.05f, 2 * (W + wall) - .03f, top - bed[i] + .04f}, lined, .006f);
                float s = t.st[i].s;
                if (std::none_of(spec.gaps.begin(), spec.gaps.end(), [&](auto& g) { return culvert(g) && std::abs((i ? g.s0 : g.s1) - s) < .05f; })) continue;
                // The mouth of the culvert, under a kerb that keeps wheels out of the channel.
                float bore = std::min(.42f * (top - bed[i]), .8f * W * shape), in = i ? -1.f : 1.f;
                auto mouth = solid().local(Mat4::from_basis(xyz(d), xyz(left(d)), Z, xyz(t.st[i].p, bed[i])));
                mouth.rod({in * .02f, 0, bore + .02f}, {in * .1f, 0, bore + .02f}, bore + .035f, finish("concrete"), 28);
                mouth.rod({in * .05f, 0, bore + .02f}, {in * .103f, 0, bore + .02f}, bore, finish("rubber"), 28);
                mouth.box({-in * .06f, 0, top - bed[i] + .03f}, {.16f, 2 * (W + wall) + .16f, .2f}, finish("concrete"), .012f);
            }
            if (stone)
                for (float way : {-1.f, 1.f})
                    for (int row = 0; row < std::max(2, int(depth / .13f)) + 1; ++row) {
                        auto r = rng("stones", serial * 64 + row * 2 + (way > 0));
                        bool top = row == std::max(2, int(depth / .13f));
                        float up = top ? 0 : (row + .5f) / std::max(2, int(depth / .13f));
                        lay_side(t, way * (top ? W + wall * .5f : lerpf(W * shape, W, up) + .035f), r.range(0, .2f), r, [](Rng& k) { return k.range(.14f, .3f); }, [&](Vec2 p, Vec2 d, float w, float s, Rng& k) {
                            float yaw = k.range(-.15f, .15f), high = k.range(.13f, .17f), deep = top ? wall * 1.05f : k.range(.1f, .14f);
                            size_t pick = k.range_int(0, 7);
                            auto state = vary(k, .22f);
                            float g = invert(s) + depth;
                            put(stones[pick], Mat4::translation(xyz(p, top ? g + .005f : g - depth * (1 - up))) * Mat4::rotation_z(std::atan2(d.y, d.x) + yaw) * Mat4::scale({w * 1.05f, deep, top ? .1f : high}), state);
                        });
                    }
            // Silt in the corners and a skin of grey water between.
            float level = .02f + .05f * flow;
            auto deposit = [&](size_t i, float lat) {
                float side = std::abs(lat) / (W * shape);
                float ripple = .05f * smoothstep(.25f, .85f, side) * rough(i, lat * 3, 7);
                return bed[i] + level + .055f * (side * side - .45f) + ripple - (flow <= 0 ? -.05f : .015f);
            };
            solid().add(swept(t, 8, silt, [&](size_t i, float v, SurfaceAttrs& a) {
                float lat = (2 * v - 1) * W * (shape + .06f);
                a.color_jitter = rough(i, lat * 4, 1);
                a.ao = .6f;
                return Vec2{lat, deposit(i, lat)};
            }));
            if (flow > 0) {
                Mesh surface;
                Track& c = t;
                int n = int(c.bays());
                surface = make_grid(n, 2, water, 4, [&](float u, float v, SurfaceAttrs& a) {
                    size_t i = size_t(std::lround(u * n));
                    a.ao = .7f;
                    return xyz(c.st[i].p + c.st[i].m * ((2 * v - 1) * W * (shape + .05f)), bed[i] + level);
                });
                solid(4).add(surface);
            }
            litter(t, bed, W * shape, level, serial);
            // Crossings: where a gap asks for one, and wherever people have thrown something across.
            for (auto& g : spec.gaps)
                if (g.kind == GapKind::Gate && !culvert(g) && g.s1 > t.begin() && g.s0 < t.end()) bridge(t, bed, depth, (g.s0 + g.s1) / 2, g.s1 - g.s0, W + wall, lip, cover, serial++);
            float every = num("crossing_m", 13);
            auto r = rng("crossings", serial);
            if (every > 0)
                for (float s = t.begin() + every * r.range(.3f, .7f); s < t.end() - 1.2f; s += every * r.range(.7f, 1.3f)) {
                    if (crossing(s) > -1.4f) continue;
                    bridge(t, bed, depth, s, r.range(.55f, 1.3f), W + wall, lip, cover, serial++);
                }
            ++serial;
        }
        tall = std::max(tall, .02f);
    }

    void bridge(const Track& t, const std::vector<float>& bed, float depth, float s, float width, float half, float lip, std::string kind, uint64_t index) {
        auto r = rng("bridge", index);
        float roll = r.uniform();
        if (kind.empty()) kind = roll < .45f ? "slab" : roll < .8f ? "planks" : "grate";
        s = clampf(s, t.begin() + width / 2, t.end() - width / 2);
        float reach = half + .17f, span = 2 * reach;
        // Each piece rests on the highest points of the two lips under it.
        auto rest_at = [&](float along) {
            float at_s = s + along;
            size_t i = t.bay(at_s);
            Vec2 p = t.at(at_s), d = t.dir(i);
            float slope = (bed[i + 1] - bed[i]) / (t.st[i + 1].s - t.st[i].s);
            float z = bed[i] + slope * (at_s - t.st[i].s) + depth + lip;
            Vec3 across = xyz(left(d)), along_z = normalize(xyz(d, slope));
            return solid().local(Mat4::from_basis(across, -along_z, normalize(cross(along_z, across)), xyz(p, z)));
        };
        if (kind == "slab") {
            int count = std::max(1, int(std::lround(width / .6f)));
            for (int k = 0; k < count; ++k) {
                float y = width * ((k + .5f) / count - .5f), tilt = r.range(-.012f, .012f), tint = r.range(-.5f, .5f), thick = r.range(.065f, .09f), slide = r.range(-.03f, .03f);
                rest_at(y).local(Mat4::translation({slide, 0, thick / 2}) * Mat4::rotation_z(tilt)).box({}, {span, width / count - .012f, thick}, finish("concrete"), .009f, tint);
            }
        } else if (kind == "planks") {
            int count = std::max(2, int(std::lround(width / .19f)));
            for (int k = 0; k < count; ++k) {
                float y = width * ((k + .5f) / count - .5f), skew = r.range(-.03f, .03f), slide = r.range(-.08f, .08f), wide = r.range(.078f, .092f);
                rest_at(y).weathered_timber(seed.child("plank", index * 32 + k), {-reach + slide, -skew, .021f}, {reach + slide, skew, .021f}, {.019f, wide}, finish("split_timber"), false, .006f);
            }
        } else {
            M steel = finish(age > .4f ? "rust" : "dark_steel");
            int count = std::max(1, int(std::lround(width / .6f)));
            float w = width / count - .008f;
            for (int k = 0; k < count; ++k) {
                auto f = rest_at(width * ((k + .5f) / count - .5f));
                for (float y : {-w / 2, w / 2}) f.box({0, y, .018f}, {span * .86f, .012f, .05f}, steel, .001f);
                for (float x : {-span * .43f, span * .43f}) f.box({x, 0, .018f}, {.012f, w, .05f}, steel, .001f);
                for (int j = 1, m = int(w / .036f); j < m; ++j) f.box({0, w * (float(j) / m - .5f), .018f}, {span * .86f, .007f, .042f}, steel, 0);
                for (float x : {-.25f, 0.f, .25f}) f.rod({x * span, -w / 2, .032f}, {x * span, w / 2, .032f}, .005f, steel, 6);
            }
        }
    }

    // Bags, bottles and leaves that a drain collects.
    void litter(const Track& t, const std::vector<float>& bed, float half, float level, uint64_t index) {
        float amount = num("litter", .5f);
        auto r = rng("litter", index);
        int n = int((t.end() - t.begin()) * amount * 2.2f);
        for (int k = 0; k < n; ++k) {
            float s = r.range(t.begin() + .1f, t.end() - .1f), lat = r.range(-.8f, .8f) * half, yaw = r.range(0, kTwoPi), size = r.range(.05f, .13f);
            size_t i = t.bay(s);
            float u = (s - t.st[i].s) / (t.st[i + 1].s - t.st[i].s);
            Vec3 o = xyz(t.on(i, u, lat), lerpf(bed[i], bed[i + 1], u) + level + .008f), q = r.unit_sphere() * 9;
            Vec3 x{std::cos(yaw), std::sin(yaw), 0}, y{-std::sin(yaw), std::cos(yaw), 0};
            if (r.chance(.4f)) { // bottle
                M film = one_of(r, {"blue", "white", "green", "cream"});
                solid().rod(o + Z * .022f, o + x * .15f + Z * .024f, .03f, film, 12);
                solid().rod(o + x * .15f + Z * .024f, o + x * .19f + Z * .024f, .028f, film, 12, 0, .4f);
                solid().rod(o + x * .19f + Z * .024f, o + x * .215f + Z * .024f, .014f, finish("red"), 10);
                continue;
            }
            M film = one_of(r, {"white", "blue", "cream", "dark_steel", "pink", "white"});
            solid().add(make_grid(7, 7, film, kFixture, [&](float u1, float v1) {
                Vec3 p = x * ((u1 - .5f) * 2 * size) + y * ((v1 - .5f) * 1.5f * size);
                return o + p + Z * (.02f + .035f * std::abs(gradient_noise(q + p * 22)) + .02f * gradient_noise(q + p * 9));
            }));
        }
    }
};
} // namespace

void build_linears(Builder& b) {
    for (auto& line : b.linears) LineWork(b, line).build();
}
} // namespace sierra::tile
