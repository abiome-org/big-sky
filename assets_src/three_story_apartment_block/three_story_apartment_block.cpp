#include "sierra/structure_gen.hpp"

#include <map>

namespace {
using namespace sierra;
using namespace sierra::structgen;
using B = BuiltinMaterial;
using Id = MaterialId;
using Kind = Opening::Kind;
constexpr Vec3 X{1, 0, 0}, Y{0, 1, 0}, Z{0, 0, 1};

Mat4 at(float x, float y, float z) { return Mat4::translation({x, y, z}); }
int mm(float v) { return int(std::lround(v * 1000)); }

// Elevation frames stand upright, X across the wall and Y toward the viewer. This turns one into the surface frame of
// its wall, which runs the opposite way along X, and back again.
const Mat4 kWall = Mat4::from_basis({-1, 0, 0}, Z, Y, {});
// Part of an elevation, in wall coordinates.
Rect2D span(float x0, float x1, float z0, float z1) { return {{-std::max(x0, x1), z0}, {-std::min(x0, x1), z1}}; }
// Part of the ground plan.
Rect2D plot(float x0, float x1, float y0, float y1) { return {{std::min(x0, x1), y0}, {std::max(x0, x1), y1}}; }
Opening window_at(float x, float sill, const WindowSpec& s) { return window_opening(-x, sill, s); }
Opening door_at(float x, float threshold, const DoorSpec& s) { return door_opening(-x, threshold, s); }

// Opaque film without the grain and trowel marks of the built-in finishes
Id enamel_paint(MaterialKit& kit, const char* name, Vec3 rgb, float nir, float roughness) {
    Id id = kit.finish(B::DarkPaintedWood, name, rgb, nir, roughness);
    kit.tune(id, [](PhysicalMaterial& m) {
        m.micro_detail = MicroDetailType::None;
        m.bump_strength = 0;
    });
    return id;
}

Id float_stucco(MaterialKit& kit, const char* name, Vec3 rgb, float nir) {
    Id id = kit.finish(B::LimeMortar, name, rgb, nir, .88f);
    kit.tune(id, [](PhysicalMaterial& m) { m.micro_detail = MicroDetailType::StuccoTrowel, m.bump_strength = .13f, m.bump_scale = 34; });
    return id;
}

struct Skin {
    Id material;
    Covering covering;
};

struct Apartments {
    AssetGeometry& asset;
    const StructureParams p;
    StructureKit kit;
    const Seed seed;
    const EnvState& env;
    const bool context = p.site_context > .01f;
    std::map<std::string, size_t> stock{};

    static bool is_level(const StructureParams& s) { return s.roof_type == RoofType::Parapet || s.roof_type == RoofType::Flat; }
    bool level() const { return is_level(p); }
    // On a level roof the condenser banks below answer to roof_hvac, so the shared clutter must not add its own.
    static StructureParams for_clutter(StructureParams s) {
        if (is_level(s) || !s.has("roof_hvac")) s.roof_hvac = 0;
        return s;
    }
    // Number of units that this seed carries out of a full bank, on the same terms as the shared attachments.
    int plant_count(int full) const {
        bool carried = level() && Rng(seed.child("plant?")).chance(p.roof_hvac);
        return carried ? std::max(1, int(std::lround(p.roof_hvac * full))) : 0;
    }

    // Draw a component once in its own upright frame and return its instance group.
    template <class Draw> size_t component(const std::string& name, Draw draw) {
        if (auto it = stock.find(name); it != stock.end()) return it->second;
        Prototype prototype;
        prototype.name = name;
        draw(Frame{prototype.meshes.emplace_back(), kit.parts.wall, {}, 1, 2});
        return stock[name] = kit.repeat(std::move(prototype));
    }
    void put(size_t group, const Mat4& xf, Vec3 tint = Vec3(1), float weathering = 0) {
        InstanceState s;
        s.tint_scale = tint;
        s.nir_scale = (tint.x + tint.y + tint.z) / 3;
        s.weathering = weathering;
        asset.instances[group].add(xf, s);
    }
    // A shared window or door assembly, instanced by its specification.
    void seat(Frame wall, Seed key, const Opening& o) {
        if (o.kind == Kind::Void) return;
        auto &w = o.window;
        bool door = o.kind == Kind::Door;
        auto opening = wall.offset(o.rect.center().x, o.rect.lo.y, 0);
        auto d = kit.street_door(opening, o.door);
        kit.record(door ? StructureKit::Fixture::Kind::Door : StructureKit::Fixture::Kind::Window, opening, o.rect.size());
        int variant = Rng(key).range_int(0, 5);
        std::vector<int> traits{mm(w.width), mm(w.height), int(w.sash), w.columns, w.rows, int(w.header), mm(w.casing),
                                mm(w.recess), mm(w.room), int(w.frame), variant};
        if (door) traits = {mm(d.width), mm(d.height), int(d.leaf), int(d.header), mm(d.casing), int(d.material), d.hinge_left};
        std::string name = door ? "Door" : "Window";
        for (int t : traits) name += " " + std::to_string(t);
        size_t id = component(name, [&](Frame f) {
            if (door) return add_door_assembly(kit, f.local(kWall), seed.child(name), d);
            auto dressed = w;
            dressed.cover = variant < 3 ? WindowCover::Blind : variant < 5 ? WindowCover::Curtain : WindowCover::None;
            add_recessed_window(kit, f.local(kWall), seed.child(name), dressed);
        });
        put(id, wall.xf * at(o.rect.center().x, o.rect.lo.y, 0) * kWall);
    }
    // Clad one elevation and seat the openings that fit inside it.
    void facade(Frame f, Seed key, WallArea area, std::vector<Opening> openings, Skin skin) {
        auto wall = f.local(kWall);
        kit.keep_private(wall, openings);
        std::erase_if(openings, [&](const Opening& o) {
            float inside = 0, whole = polygon_area(rect_polygon(o.rect));
            for (auto& q : area.cut(rect_polygon(o.rect))) inside += polygon_area(q);
            return inside < .995f * whole;
        });
        if (skin.covering == Covering::Brick) {
            for (auto& o : openings) area.holes.push_back(o.rect);
            brickwork(wall, key, area, skin.material);
        } else {
            auto cuts = openings;
            for (auto& o : cuts) o.kind = Kind::Void;
            add_wall(kit, wall, key, area, {.material = skin.material, .covering = skin.covering}, cuts);
        }
        for (size_t i = 0; i < openings.size(); ++i) seat(wall, key.child("opening", i), openings[i]);
    }

    // Rain washes below sills and copings, splash rises from grade, and smoke marks the wall over a burnt opening.
    float soiling(Vec2 q, float top, const std::vector<Rect2D>& holes) const {
        float run = .6f * std::exp(-2.1f * std::max(0.f, top - q.y)), soot = 0;
        for (auto& h : holes) {
            if (q.x < h.lo.x - .1f || q.x > h.hi.x + .1f) continue;
            float edge = std::min(std::abs(q.x - h.lo.x), std::abs(q.x - h.hi.x));
            if (q.y < h.lo.y) run = std::max(run, std::exp(-1.15f * (h.lo.y - q.y)) * (.22f + .8f * std::exp(-13 * edge)));
            if (q.y > h.hi.y) soot = std::max(soot, std::exp(-.9f * (q.y - h.hi.y)));
        }
        float streak = fbm(kit.phase + Vec3{q.x * 9, 0, q.y * .8f}, 3), splash = .62f * std::exp(-3.4f * std::max(0.f, q.y));
        return saturate(kit.wear * (run * (.75f + 1.5f * streak) + splash + .22f * streak) +
                        env.burn_severity * soot * (.9f + streak));
    }
    // Running bond as instances. add_masonry would store tens of thousands of separate units on walls this large.
    void brickwork(Frame wall, Seed key, const WallArea& area, Id unit) {
        constexpr Vec2 module{.225f, .075f};
        constexpr float joint = .01f;
        size_t fired[4];
        for (int k = 0; k < 4; ++k)
            fired[k] = component("Brick " + std::to_string(unit) + "/" + std::to_string(k), [&](Frame f) {
                auto m = geom_ops::make_beveled_box({.1075f, .05f, .0325f}, .0032f, unit, kit.parts.wall);
                Vec3 n = Rng(seed.child("kiln", k)).unit_sphere() * 13;
                for (auto& q : m.positions) {
                    Vec3 s = q * 39 + n;
                    q += Vec3{gradient_noise(s), gradient_noise(s + Y), gradient_noise(s + Z)} * (.001f + .0026f * kit.wear);
                }
                f.add(m);
            });
        Rect2D r = area.bounds();
        wall.panel(area, rect_polygon(r), [](Vec2) { return 0.f; }, kit.mat.mortar);
        wall.as(kit.parts.interior).panel(area, rect_polygon(r), [](Vec2) { return -.2f; }, kit.mat.plaster);
        for (int j = 0; r.lo.y + j * module.y < r.hi.y; ++j)
            for (int i = -1; r.lo.x + i * module.x < r.hi.x; ++i) {
                Vec2 lo = r.lo + Vec2{(i + .5f * (j % 2)) * module.x, j * module.y};
                for (auto& piece : area.cut(rect_polygon({lo, lo + module}))) {
                    Rect2D b = WallArea{{piece}, {}}.bounds();
                    Vec2 size = b.size() - Vec2(joint), c = b.center();
                    if (std::min(size.x, size.y) < .012f) continue;
                    Rng q(key.child("course", j).child(i + 1).child(mm(b.lo.x - lo.x)));
                    float soil = soiling(c, r.hi.y, area.holes);
                    float batch = 1 + .3f * gradient_noise(kit.phase + wall.xf.transform_point({c.x, c.y, 0}) * .8f);
                    float tint = q.range(.74f, 1.2f) * batch * (1 - .42f * soil), green = q.range(.94f, 1.05f);
                    float blue = q.range(.9f, 1.09f), proud = q.range(-.0425f, -.0385f), tilt = q.range(-.01f, .01f);
                    if (q.chance(.05f)) tint *= .62f; // over-burnt headers
                    if (polygon_area(piece) < .97f * b.size().x * b.size().y) { // cut to a rake
                        wall.panel(area, piece, [](Vec2) { return .01f; }, unit, clampf(3 * (tint - 1), -1, 1));
                        continue;
                    }
                    put(fired[q.range_int(0, 3)],
                        wall.xf * at(c.x, c.y, proud) * kWall * Mat4::rotation_y(tilt) *
                            Mat4::scale({size.x / .215f, 1, size.y / .065f}),
                        {tint, tint * green, tint * blue}, .6f * soil);
                }
            }
    }

    // Jointed flags over a mortar bed. The lift keeps algae off the traffic surface.
    void paving(Frame base, Seed key, const Rect2D& r, float top, Vec2 flag, Id mat, float deep = .16f, float gap = .012f) {
        auto f = base.as(walk).lifted(.9f);
        Vec2 size = r.size(), c = r.center();
        if (std::min(size.x, size.y) < .2f) return;
        int nx = std::max(1, int(std::lround(size.x / flag.x))), ny = std::max(1, int(std::lround(size.y / flag.y)));
        Vec2 cell{size.x / nx, size.y / ny};
        f.box({c.x, c.y, top - deep / 2 - .008f}, {size.x - .03f, size.y - .03f, deep}, kit.mat.mortar, 0, -.9f);
        for (int j = 0; j < ny; ++j)
            for (int i = 0; i < nx; ++i) {
                Rng q(key.child("flag", j * 997 + i));
                float tint = q.range(-.32f, .28f), rise = q.range(-.003f, .003f);
                auto flagstone = f.offset(r.lo.x + (i + .5f) * cell.x, r.lo.y + (j + .5f) * cell.y, top + rise);
                flagstone.box({0, 0, -deep / 2 - .003f}, {cell.x - gap, cell.y - gap, deep}, mat, .006f, tint);
                flagstone.add(make_grid(int(cell.x / .2f), int(cell.y / .2f), mat, f.part, [&](float u, float v, SurfaceAttrs& a) {
                    Vec3 s{(u - .5f) * (cell.x - gap - .014f), (v - .5f) * (cell.y - gap - .014f), 0};
                    float stain = fbm(kit.phase + flagstone.xf.transform_point(s) * 1.7f, 4);
                    a.color_jitter = clampf(tint + .7f * stain, -1, 1);
                    a.wear = saturate(kit.wear * (.25f + stain));
                    a.moisture = .3f * env.moisture * saturate(stain);
                    return s;
                }));
            }
    }

    Id foliage(const char* name, Vec3 rgb, float nir, Vec3 through) {
        auto m = asset.custom_materials.get(mat_id(B::LiveGrass));
        float dry = .55f * saturate(.35f - env.moisture) + .5f * env.burn_severity;
        m.name = name;
        m.reflectance = Spectrum12::from_rgb_and_nir(lerp(rgb, {.16f, .11f, .05f}, dry), lerpf(nir, .3f, dry));
        m.transmittance = Spectrum12::from_rgb_and_nir(through, .72f * nir);
        return asset.custom_materials.register_material(m);
    }
    struct Bush {
        const char* name;
        Id leaf;
        float blade; // leaf length, metres
        int count;
        float shell; // share of the crown radius that stays bare inside
    };
    // Leaves face outward through a lumpy crown over a few woody stems.
    size_t shrub(const Bush& b, int k) {
        return component(b.name + std::to_string(k), [&](Frame base) {
            auto f = base.as(green);
            Seed key = seed.child(b.name, k);
            Vec3 n = Rng(key).unit_sphere() * 19;
            f.mesh.double_sided = true;
            for (int i = 0; i < b.count; ++i) {
                Rng r(key.child("leaf", i));
                Vec3 d = r.unit_sphere();
                d.z = std::abs(d.z) * 1.1f - .22f;
                float lump = (1 + .55f * fbm(n + d * 2.1f, 3)) * (b.shell + (1 - b.shell) * std::cbrt(r.uniform()));
                Vec3 c{.5f * d.x * lump, .5f * d.y * lump, std::max(.02f, .42f + .52f * d.z * lump)};
                Vec3 out = normalize(d + r.unit_sphere() * .8f + Z * .3f);
                float turn = r.uniform() * kTwoPi, size = b.blade * r.range(.65f, 1.25f), tint = r.range(-.7f, .7f);
                Basis e = Basis::from_normal(out);
                Vec3 u = (e.tangent * std::cos(turn) + e.bitangent * std::sin(turn)) * size, v = cross(out, u) * .36f;
                f.poly({c - u * .5f, c - v * .5f + out * size * .06f, c + u * .5f, c + v * .5f + out * size * .06f}, b.leaf, tint);
            }
            for (int i = 0; i < 7; ++i) {
                Vec2 d = Rng(key.child("stem", i)).disk();
                f.rod({d.x * .06f, d.y * .06f, -.08f}, {d.x * .34f, d.y * .34f, .55f}, .009f, mat_id(B::PonderosaBarkOuter), 5);
            }
        });
    }
    void plant(const Bush& b, Rng& r, Vec3 foot, float size, float high) {
        float yaw = r.uniform() * kTwoPi, k = size * r.range(.82f, 1.18f), h = high * r.range(.85f, 1.15f), t = r.range(.8f, 1.2f);
        int variant = r.range_int(0, 2);
        h *= 1 - .6f * env.burn_severity;
        put(shrub(b, variant), Mat4::translation(foot) * Mat4::rotation_z(yaw) * Mat4::scale({k, k, h}), Vec3(t));
    }
    // Shredded bark mounded inside a bed, tucked under its edging.
    void mulch(Frame f, const Rect2D& r, float z) {
        Vec2 size = r.size();
        f.as(kit.parts.ground).lifted(.5f).add(make_grid(int(size.x / .12f) + 2, int(size.y / .12f) + 2, mat_id(B::PineDuffLitter), kit.parts.ground,
            [&](float u, float v, SurfaceAttrs& a) {
                Vec3 q{r.lo.x + u * size.x, r.lo.y + v * size.y, 0};
                float rim = std::min(std::min(u, 1 - u) * size.x, std::min(v, 1 - v) * size.y), bump = fbm(kit.phase + q * 4.3f, 3);
                q.z = z + .05f * smoothstep(0, .3f, rim) + .035f * bump - .06f * (1 - smoothstep(0, .06f, rim));
                a.color_jitter = clampf(1.3f * bump - .2f, -1, 1);
                return q;
            }));
    }

    // Mown turf. The curves sit high above the prototype origin because their shading normals lean away from it.
    static constexpr float kSod = 3;
    size_t sward(int k) {
        std::string name = "Mown sward " + std::to_string(k);
        if (auto it = stock.find(name); it != stock.end()) return it->second;
        float brown = saturate(.5f * std::abs(env.season - .4f) + .5f * (.3f - env.moisture));
        Prototype turf;
        turf.name = name;
        for (Id id : {foliage("fescue_blade", lerp({.066f, .104f, .034f}, {.24f, .19f, .08f}, brown), .52f, {.05f, .1f, .025f}),
                      foliage("dead_thatch", {.17f, .135f, .062f}, .36f, {.07f, .05f, .02f})}) {
            kit.materials.tune(id, [](PhysicalMaterial& m) { m.coat_weight = .05f, m.roughness = .72f; }); // mown tips have no wax glint
            auto& c = turf.curves.emplace_back();
            c.material = id;
            c.part = kit.parts.grass;
        }
        for (int i = 0; i < 1500; ++i) {
            Rng r(seed.child("sward", k).child(i));
            float x = r.range(-.5f, .5f), y = r.range(-.5f, .5f), h = r.range(.035f, .085f), w = r.range(.0016f, .0032f);
            Vec2 lean = r.disk() * (.75f * h);
            bool dry = r.chance(.07f + .3f * brown);
            float tint = r.range(-.8f, .8f);
            turf.curves[dry].add_strand({{x, y, kSod - .01f}, {x + lean.x * .35f, y + lean.y * .35f, kSod + h * .62f},
                                         {x + lean.x, y + lean.y, kSod + h}}, {w, w * .8f, .0003f}, tint);
        }
        return stock[name] = kit.repeat(std::move(turf));
    }
    void lawn(Frame f, Seed key, const Rect2D& r, float z = .055f) {
        Vec2 size = r.size();
        if (std::min(size.x, size.y) < .25f) return;
        // Only a narrow rim turns down, so neighbouring panels meet without a trench between them.
        auto along = [](float t, int n, float lo, float hi) { return t == 0 ? lo : t == 1 ? hi : std::lerp(lo + .012f, hi - .012f, (t * n - 1) / (n - 2)); };
        int cols = int(size.x / .3f) + 3, rows = int(size.y / .3f) + 3;
        f.as(kit.parts.grass).lifted(1).add(make_grid(cols, rows, sod, kit.parts.grass,
            [&](float u, float v, SurfaceAttrs& a) {
                Vec3 q{along(u, cols, r.lo.x, r.hi.x), along(v, rows, r.lo.y, r.hi.y), 0};
                bool edge = u == 0 || v == 0 || u == 1 || v == 1;
                q.z = z + .015f * fbm(kit.phase + q * .8f, 3) - (edge ? .09f : 0);
                a.color_jitter = clampf(1.5f * fbm(kit.phase + q * .5f, 4), -1, 1);
                return q;
            }));
        int nx = std::max(1, int(std::lround(size.x))), ny = std::max(1, int(std::lround(size.y)));
        for (int j = 0; j < ny; ++j)
            for (int i = 0; i < nx; ++i) {
                Rng q(key.child("sod", j * 997 + i));
                Vec3 c{r.lo.x + (i + .5f) * size.x / nx, r.lo.y + (j + .5f) * size.y / ny, z};
                float t = 1 + .1f * gradient_noise(kit.phase + f.xf.transform_point(c) * .31f), k = q.range(.94f, 1.06f);
                float quarter = q.range_int(0, 3) * kHalfPi, warm = q.range(.99f, 1.02f);
                put(sward(q.range_int(0, 2)),
                    f.xf * Mat4::translation(c) * Mat4::scale({1.03f * size.x / nx, 1.03f * size.y / ny, k}) *
                        Mat4::rotation_z(quarter) * at(0, 0, -kSod), {t * warm, t, t});
            }
    }
    Id turf_ground() {
        float brown = saturate(.5f * std::abs(env.season - .4f) + .5f * (.3f - env.moisture));
        auto m = asset.custom_materials.get(mat_id(B::MossLichen));
        m.name = "turf_ground";
        m.reflectance = Spectrum12::from_rgb_and_nir(lerp({.06f, .087f, .031f}, {.15f, .125f, .06f}, brown), .4f);
        m.micro_detail = MicroDetailType::FoliageNeedle;
        m.roughness = .95f;
        return asset.custom_materials.register_material(m);
    }
    const Id sod = turf_ground();

    // Picket guard of any length, centered on its lower edge.
    void railing(Frame f, float len, float high, Id metal, float gap = .11f) {
        std::string name = "Picket rail " + std::to_string(mm(len)) + " " + std::to_string(mm(high)) + " " + std::to_string(metal);
        put(component(name, [&](Frame base) {
                auto g = base.as(rail);
                g.box({0, 0, high - .02f}, {len, .05f, .032f}, metal, .006f);
                g.box({0, 0, .1f}, {len, .032f, .028f}, metal);
                g.box({0, 0, high - .13f}, {len, .026f, .02f}, metal);
                int n = int(std::ceil(len / gap));
                for (int i = 0; i <= n; ++i) {
                    bool post = i == 0 || i == n || (n > 16 && i == n / 2);
                    float x = (float(i) / n - .5f) * (len - .04f);
                    if (post) g.box({x, 0, high / 2}, {.04f, .04f, high}, metal, .003f);
                    else g.box({x, 0, (high - .04f) / 2 + .05f}, {.013f, .013f, high - .14f}, metal);
                }
            }), f.xf);
    }
    // Raked guard over a flight, between two nosing points.
    void raked_rail(Frame base, Vec3 a, Vec3 b, float high, Id metal) {
        auto f = base.as(rail);
        f.beam(a + Z * high, b + Z * high, .045f, .032f, metal, Z, .006f);
        f.beam(a + Z * .12f, b + Z * .12f, .028f, .024f, metal);
        int n = std::max(2, int(length(b - a) / .125f));
        for (int i = 0; i <= n; ++i) {
            Vec3 q = lerp(a, b, float(i) / n);
            if (i == 0 || i == n) f.box(q + Z * (high / 2), {.042f, .042f, high + .02f}, metal);
            else f.box(q + Z * ((high + .12f) / 2), {.013f, .013f, high - .12f}, metal);
        }
    }

    // Top-discharge fan: a shroud, four pitched blades and a wire guard.
    void fan(Frame f, float r) {
        Id iron = mat_id(B::StandingSeamSteel), steel = kit.mat.metal;
        f.add(geom_ops::make_hollow_cylinder(r - .02f, r, .07f, 28, 1, iron, f.part));
        f.rod({0, 0, -.12f}, {0, 0, -.1f}, r - .01f, kit.mat.dark, 28);
        f.rod({0, 0, -.09f}, {0, 0, .02f}, .06f, steel);
        for (int i = 0; i < 4; ++i)
            f.local(Mat4::rotation_z(i * kHalfPi + .4f)).add(make_grid(5, 3, steel, f.part, [&](float u, float v) {
                return Vec3{.05f + (r - .09f) * u, (v - .5f) * (.12f + .5f * r * u), -.03f + (v - .5f) * .08f};
            }));
        for (int i = 1; i <= 7; ++i)
            f.offset(0, 0, .07f).add(geom_ops::make_hollow_cylinder(r * i / 7.2f - .003f, r * i / 7.2f + .003f, .005f, 24, 1, iron, f.part));
        for (int i = 0; i < 4; ++i) {
            Vec3 d{r * std::cos(i * kPi / 4), r * std::sin(i * kPi / 4), 0};
            f.rod(Z * .07f - d, Z * .07f + d, .005f, iron, 5);
        }
    }
    size_t condenser() {
        return component("Split-system condenser", [&](Frame base) {
            auto f = base.as(kit.parts.hvac);
            f.box({0, 0, .03f}, {.94f, .94f, .08f}, mat_id(B::WeatheredConcrete), .008f);
            f.box({0, 0, .45f}, {.7f, .7f, .72f}, kit.mat.dark);
            f.box({0, 0, .1f}, {.8f, .8f, .06f}, enamel, .006f);
            for (int s = 0; s < 4; ++s) {
                auto e = f.local(Mat4::rotation_z(s * kHalfPi));
                e.box({.375f, .375f, .47f}, {.06f, .06f, .76f}, enamel, .012f);
                for (int i = 0; i < 17; ++i)
                    e.offset(0, .384f, .16f + .039f * i).local(Mat4::rotation_x(-.5f)).box({}, {.7f, .03f, .005f}, enamel);
            }
            f.box({0, .388f, .47f}, {.5f, .03f, .74f}, enamel, .005f);
            f.box({0, 0, .85f}, {.82f, .82f, .04f}, enamel, .014f);
            fan(f.offset(0, 0, .87f), .31f);
            for (float y : {.1f, .17f}) {
                const Vec3 line[]{{-.4f, y, .2f}, {-.6f, y, .19f}, {-.67f, y, .1f}, {-.68f, y, -.02f}};
                f.pipe(line, y < .15f ? .012f : .022f, y < .15f ? kit.mat.metal : kit.mat.rubber, 8);
            }
        });
    }

    size_t rooftop_unit() {
        return component("Packaged rooftop unit", [&](Frame base) {
            auto f = base.as(kit.parts.hvac);
            Id iron = mat_id(B::StandingSeamSteel), zinc = kit.mat.metal;
            f.box({0, 0, .13f}, {2.1f, 1.22f, .3f}, zinc, .008f);
            f.box({0, 0, .3f}, {2.3f, 1.4f, .07f}, iron, .006f);
            f.box({0, 0, .78f}, {2.2f, 1.3f, .92f}, enamel, .012f);
            for (float s : {-1.f, 1.f}) {
                auto e = f.local(Mat4::rotation_z(s < 0 ? kPi : 0));
                e.box({-s * .52f, .652f, .78f}, {.98f, .02f, .78f}, kit.mat.dark);
                for (int i = 0; i < 15; ++i)
                    e.offset(-s * .52f, .67f, .42f + .052f * i).local(Mat4::rotation_x(-.45f)).box({}, {.96f, .042f, .006f}, enamel);
                for (float x : {.27f, .82f}) {
                    e.box({s * x, .66f, .78f}, {.5f, .022f, .82f}, enamel, .006f, -.12f);
                    e.box({s * x - .18f, .678f, .8f}, {.03f, .025f, .14f}, iron, .005f);
                }
            }
            // Outside-air hood, disconnect and gas train
            f.poly({{1.13f, -.45f, 1.1f}, {1.5f, -.45f, .8f}, {1.5f, .45f, .8f}, {1.13f, .45f, 1.1f}}, enamel);
            for (float y : {-.45f, .45f})
                f.poly({{1.13f, y, 1.1f}, {1.13f, y, .72f}, {1.5f, y, .72f}, {1.5f, y, .8f}}, enamel);
            f.box({-1.17f, .3f, .85f}, {.13f, .3f, .42f}, zinc, .008f);
            const Vec3 gas[]{{-1.1f, -.35f, .55f}, {-1.2f, -.35f, .5f}, {-1.22f, -.35f, .3f}, {-1.22f, -.35f, .02f}};
            f.pipe(gas, .028f, kit.mat.rust);
            f.box({0, 0, 1.255f}, {2.27f, 1.37f, .05f}, enamel, .012f);
            for (float x : {-.74f, .02f}) fan(f.offset(x, 0, 1.28f), .33f);
            f.box({.76f, 0, 1.285f}, {.62f, 1.2f, .02f}, enamel, .006f, -.15f);
        });
    }

    size_t vent_stack() {
        return component("Vent stack", [&](Frame f) {
            const Vec2 boot[]{{.2f, -.02f}, {.2f, .02f}, {.13f, .03f}, {.07f, .17f}, {.055f, .17f}};
            const Vec2 pipe[]{{.055f, 0}, {.055f, .5f}, {.045f, .5f}, {.045f, .3f}, {0, .3f}};
            f.as(kit.parts.roof).lathe(boot, kit.mat.rubber, 18);
            f.as(kit.parts.roof).lathe(pipe, kit.mat.metal, 18);
        });
    }

    size_t exhaust_cap() {
        return component("Mushroom exhaust", [&](Frame f) {
            const Vec2 hood[]{{.17f, .2f}, {.17f, .36f}, {.31f, .34f}, {.27f, .45f}, {.1f, .54f}, {0, .54f}};
            f.as(kit.parts.hvac).box({0, 0, .11f}, {.52f, .52f, .24f}, kit.mat.metal, .008f);
            f.as(kit.parts.hvac).lathe(hood, kit.mat.metal, 24);
        });
    }
    size_t roof_hatch() {
        return component("Roof hatch", [&](Frame base) {
            auto f = base.as(kit.parts.roof);
            f.box({0, 0, .16f}, {.92f, 1.05f, .34f}, kit.mat.metal, .008f);
            f.box({0, 0, .35f}, {1, 1.13f, .09f}, kit.mat.metal, .012f, -.25f);
            for (float x : {-.28f, .28f}) f.rod({x, -.6f, .33f}, {x, -.54f, .33f}, .02f, kit.mat.rubber);
            f.box({0, .575f, .3f}, {.12f, .04f, .1f}, kit.mat.rubber, .006f);
        });
    }

    // Shared attachments keep clear of the authored roof plant, which `busy` lists in plan.
    void clutter(Frame f, RoofSurface roof, std::vector<Rect2D> busy, float margin, Seed key) {
        auto normal = roof.n;
        roof.n = [=](float x, float y) {
            for (auto& b : busy)
                if (b.contains({x, y}, margin)) return X;
            return normal(x, y);
        };
        scatter_roof_clutter(kit, f, roof, key);
    }

    // Conductor head, strapped leader and splash block. The frame has its origin at grade.
    void leader(Frame base, float top, Id metal) {
        auto f = base.as(kit.parts.drainage);
        f.box({0, .11f, top}, {.28f, .2f, .26f}, metal, .012f);
        f.box({0, .06f, (top + .05f) / 2}, {.08f, .06f, top - .3f}, metal, .008f);
        for (float z = .6f; z < top - .4f; z += 1.7f) f.box({0, .06f, z}, {.11f, .072f, .03f}, metal);
        f.beam({0, .06f, .21f}, {0, .32f, .08f}, .08f, .06f, metal);
        f.box({0, .5f, .03f}, {.3f, .62f, .06f}, mat_id(B::WeatheredConcrete), .012f);
    }

    void lantern(Frame wall, float x, float z) {
        put(component("Coach lantern", [&](Frame base) {
                auto f = base.as(kit.parts.trim);
                f.box({0, .012f, 0}, {.11f, .026f, .2f}, iron, .006f);
                f.beam({0, .02f, .06f}, {0, .12f, .1f}, .018f, .018f, iron);
                f.box({0, .13f, .09f}, {.15f, .15f, .022f}, iron, .006f);
                f.box({0, .13f, .115f}, {.08f, .08f, .035f}, iron, .01f);
                f.box({0, .13f, -.15f}, {.12f, .12f, .018f}, iron, .004f);
                for (float s : {-1.f, 1.f})
                    for (float t : {-1.f, 1.f})
                        f.rod({s * .055f, .13f + t * .055f, -.15f}, {s * .062f, .13f + t * .062f, .09f}, .006f, iron, 5);
                f.rod({0, .13f, -.14f}, {0, .13f, .06f}, .032f, kit.mat.curtain);
            }), wall.xf * at(x, 0, z));
    }

    bool close(float mass, float target_z, float distance) {
        auto& t = asset.terrain_hint;
        t.ground_material = t.accent_material = mat_id(B::MossLichen);
        t.patch_radius = 48;
        t.accent_radius = 24;
        t.grass_density = 6;
        t.slope_deg = .7f;
        t.relief_amplitude = .3f;
        t.preferred_target_z = target_z;
        t.preferred_camera_dist = distance;
        // Frames already carry each surface's height, which instanced parts cannot recover from their own space.
        dress_facade(kit, {.sheltered = true, .front = y, .keep_clear = {plot(-kHall - .3f, kHall + .3f, -y - 2, y + 2)}, .plain_front = false});
        if (!kit.finish(mass, {.compute_height = false, .ao_samples = 24, .ao_radius = 1.1f})) return false;
        asset = AssetGeometry(asset); // a copy sheds the growth slack of every buffer
        return true;
    }

    static constexpr float kHall = 2.4f, kRelief = .3f, kBay = kHall + 2.85f; // breezeway half width, brick bay projection and end
    const RoofSpec roof = [this] {
        auto s = RoofSpec::from(p);
        if (level()) s.downspouts = false; // leaders beside the balconies drain the deck
        else s.overhang = .75f;            // covers the brick bays
        return s;
    }();
    const float x = p.width / 2, y = p.depth / 2, ground = p.foundation_height, deck = p.eave_height;
    const int floors = p.has("stories") || !p.has("eave_height") ? std::max(1, int(std::lround(p.stories)))
                                                                 : std::max(1, int(std::lround((deck - ground) / 3.04f)));
    const float storey = (deck - .12f - ground) / floors, head = std::min(2.25f, storey - .6f);
    const float brow = level() ? roof.ridge_z : deck - .1f; // top of the street walls
    // Each side repeats a stack of recessed balconies and a living-room wall.
    const int stacks = std::max(1, int(std::lround((x - kBay) / 8.75f)));
    const float stack = (x - kBay) / stacks, balcony = std::min(3.9f, .45f * stack), base = course(ground + storey - .3f);

    const PartId walk = asset.register_part("Paving", "ground.sidewalk"), rail = asset.register_part("Railings", "building.railing");
    const PartId green = asset.register_part("Shrubs", "vegetation.shrub");
    const Id umber = kit.materials.named("umber_float_stucco", p.wall_tint), brick = kit.materials.named("utility_brick", p.wall_tint);
    const Skin field{kit.mat.wall, p.has("wall_material") ? covering_of(p.wall_material) : Covering::Smooth};
    const Skin accent{umber, Covering::Smooth}, masonry{brick, Covering::Brick};
    const Id slab = kit.materials.finish(B::WeatheredConcrete, "topped_slab_edge", {.27f, .26f, .235f}, .29f, .82f);
    const Id bronze = enamel_paint(kit.materials, "bronze_enamel", {.046f, .037f, .03f}, .07f, .45f), iron = bronze;
    const Id coil = kit.materials.finish(B::StandingSeamSteel, "prefinished_coping", {.11f, .09f, .07f}, .15f, .46f);
    const Id enamel = kit.materials.finish(B::StandingSeamSteel, "condenser_enamel", {.42f, .405f, .35f}, .46f, .5f);
    const Id entry = enamel_paint(kit.materials, "unit_door_enamel", {.05f, .075f, .09f}, .1f, .42f);
    const Bush holly{"Clipped holly ", foliage("holly_leaf", {.028f, .058f, .017f}, .47f, {.022f, .048f, .01f}), .06f, 2600, .66f};
    const Bush abelia{"Abelia ", foliage("abelia_leaf", {.06f, .088f, .026f}, .5f, {.06f, .09f, .02f}), .055f, 1900, .5f};

    Apartments(AssetGeometry& out, const StructureParams& params, Seed s, const EnvState& e)
        : asset(out), p(params), kit(out, for_clutter(params), s, e), seed(s), env(e) {}

    // Snap a height to the brick coursing.
    static float course(float z) { return std::round((z + .3f) / .075f) * .075f - .3f; }
    float glazed(float width) const { return width * clampf(std::sqrt(p.window_ratio / .18f), .6f, 1.2f); }
    WindowSpec slider(float width, float z0, float z1, bool pair = true) const {
        return {.width = glazed(width), .height = z1 - z0, .sash = pair ? Sash::Sliding : Sash::DoubleHung, .columns = 1, .rows = 1, .recess = .09f,
                .casing = 0, .header = Header::None};
    }
    // Prefinished metal cap, jointed every couple of metres
    void coping(Frame f, float x0, float x1, float v, float z, float wide) {
        int n = std::max(1, int(std::ceil((x1 - x0) / 2.4f)));
        for (int i = 0; i < n; ++i)
            f.as(kit.parts.trim).box({lerpf(x0, x1, (i + .5f) / n), v, z + .02f}, {(x1 - x0) / n - .005f, wide, .07f}, coil, .006f, .12f * (i % 2));
    }

    // One private balcony: cheeks, sliding door, slab edge, guard and whatever the tenant keeps there.
    void recess(Frame f, Seed key, float a, float b, float z, int level) {
        constexpr float deep = 1.75f;
        float w = b - a, u = (a + b) / 2, k = w / 3.9f, high = storey - .2f;
        auto in = f.under(.3f).offset(0, -deep, z);
        facade(in, key.child("wall"), WallArea::rectangle(span(a, b, 0, high)),
               {window_at(a + 1.3f * k, .03f, slider(1.9f * k, .03f, head - .09f)), window_at(b - .65f * k, .95f, slider(.7f * k, .95f, head - .09f, false))}, accent);
        for (float e : {-1.f, 1.f})
            facade(f.under(.4f).local(at(e > 0 ? b : a, -deep / 2, z) * Mat4::rotation_z(e * kHalfPi)), key.child("cheek", e > 0),
                   WallArea::rectangle(span(-deep / 2, deep / 2, 0, high)), {}, accent);
        f.under(.15f).as(kit.parts.trim).box({u, -deep / 2, z + high - .02f}, {w, deep, .05f}, field.material);
        auto s = f.as(kit.parts.foundation).lifted(1);
        s.under(level == floors - 1 ? .6f : .3f).box({u, -deep / 2 + .03f, z - .09f}, {w, deep + .05f, .17f}, slab, .008f);
        if (level) s.box({u, .07f, z - .1f}, {w + .04f, .05f, .24f}, slab, .008f, .1f);
        railing(f.offset(u, -.03f, z), w - .02f, 1.07f, bronze, .115f);
        lantern(in, b - 1.3f * k, 1.95f);

        Rng r(key);
        auto c = in.as(rail);
        if (r.chance(.75f)) {
            Id cloth = r.chance(.5f) ? entry : kit.mat.curtain;
            for (float q : {-.42f, .42f}) {
                float yaw = r.range(-.35f, .35f), px = u + .35f + q + r.range(-.08f, .08f);
                auto chair = c.offset(px, .75f, 0).local(Mat4::rotation_z(yaw));
                chair.box({0, 0, .42f}, {.46f, .46f, .04f}, cloth, .012f);
                chair.beam({0, -.2f, .44f}, {0, -.3f, .88f}, .44f, .03f, cloth);
                for (float i : {-.2f, .2f})
                    for (float j : {-.2f, .2f}) chair.rod({i, j, 0}, {i, j, i > 0 ? .62f : .42f}, .012f, bronze, 5);
            }
        }
        if (r.chance(.6f)) {
            float size = r.range(.4f, .6f);
            Id pot = r.chance(.5f) ? brick : kit.mat.rubber;
            c.offset(a + .3f, deep - .35f, 0).add(geom_ops::make_cylinder(.12f, .17f, .3f, 16, 1, pot, rail));
            plant(abelia, r, in.xf.transform_point({a + .3f, deep - .35f, .26f}), size, size * 1.15f);
        }
        if (r.chance(.4f)) c.box({b - .3f, .5f, .5f}, {.36f, .55f, 1}, r.chance(.5f) ? kit.mat.metal : kit.mat.concrete, .02f);
    }

    // Brick up to the second floor and stucco above it, shared by the living-room and end walls.
    void two_part_wall(Frame f, Seed key, WallSide side, float a, float b, float shift, const std::vector<Opening>& open) {
        auto part = [&](float z0, float z1) {
            auto r = span(a, b, z0, z1);
            if (level()) return WallArea::rectangle(r);
            return WallArea{roof_wall_area(roof, side, z0).cut(rect_polygon({r.lo - Vec2{shift, 0}, r.hi - Vec2{shift, 0}})), {}};
        };
        auto high = part(base, level() ? brow : deck + 30);
        for (auto& q : high.pieces)
            for (Vec2& v : q) v.x += shift;
        facade(f, key.child("base"), WallArea::rectangle(span(a, b, -.3f, base)), open, masonry);
        facade(f, key.child("field"), high, open, field);
        float c = (a + b) / 2, w = std::abs(b - a);
        f.box({c, .015f, base + .05f}, {w, .14f, .12f}, kit.mat.concrete, .01f);
        for (int k = 2; k < floors; ++k) f.box({c, .006f, ground + k * storey - .1f}, {w, .012f, .02f}, umber, 0, -.8f); // control joint
        f.box({c, .03f, brow - .16f}, {w, .1f, .12f}, umber, .008f);
    }

    void elevation(bool rear) {
        auto f = kit.group(rear ? "Garden elevation" : "Parking elevation", kit.parts.trim).offset(0, rear ? -y : y, 0).local(Mat4::rotation_z(rear ? kPi : 0));
        for (float s : {-1.f, 1.f}) {
            auto key = seed.child("stack", int(rear) * 2 + (s > 0));
            // Brick bedroom bay beside the breezeway, standing proud of the stucco
            auto bay = f.offset(0, kRelief, 0);
            float cap = level() ? course(brow + .3f) : deck - .3f, mid = s * (kHall + kBay) / 2;
            std::vector<Opening> open;
            for (int k = 0; k < floors; ++k) {
                float z = ground + k * storey, z0 = course(z + .85f), z1 = course(z + head);
                auto w = slider(1.55f, z0, z1);
                w.header = Header::SoldierCourse;
                open.push_back(window_at(mid + s * .05f, z0, w));
                if (k) bay.box({mid, -.01f, course(z - .075f)}, {kBay - kHall + .02f, .14f, .15f}, slab, .008f);
            }
            facade(bay, key.child("bay"), WallArea::rectangle(span(s * kHall, s * kBay, -.3f, cap)), open, masonry);
            for (float q : {kHall, kBay})
                brickwork(f.local(at(s * q, .1f, 0) * Mat4::rotation_z((q == kBay) == (s > 0) ? -kHalfPi : kHalfPi) * kWall), key.child("return", q == kBay),
                          WallArea::rectangle({{-.16f, -.3f}, {.16f, cap}}), brick);
            if (level()) {
                f.as(kit.parts.wall).box({mid, .02f, (deck + cap) / 2}, {kBay - kHall - .06f, .4f, cap - deck - .02f}, umber);
                coping(f, mid - 1.47f, mid + 1.47f, .06f, cap, .58f);
            }
            for (int i = 0; i < stacks; ++i) {
                auto own = key.child("column", i);
                float b0 = kBay + i * stack, b1 = b0 + balcony, e = b0 + stack, m = (b1 + e) / 2, k = std::min(1.f, (e - b1) / 4.85f);
                float a = std::min(s * b0, s * b1), b = std::max(s * b0, s * b1);
                for (int j = 0; j < floors; ++j) {
                    recess(f, own.child("balcony", j), a, b, ground + j * storey, j);
                    if (j) f.box({(a + b) / 2, -.05f, ground + j * storey - .24f}, {b - a, .1f, .1f}, umber);
                }
                facade(f, own.child("spandrel"), WallArea::rectangle(span(a, b, deck - .32f, brow)), {}, accent);
                std::vector<Opening> lit;
                for (int j = 0; j < floors; ++j) {
                    float z = ground + j * storey, z0 = course(z + .8f), z1 = course(z + head);
                    for (bool pair : {true, false}) {
                        auto w = slider(pair ? 1.6f * k : .75f, z0, z1, pair);
                        float u = s * (pair ? m - .45f * k : e - .97f * k);
                        if (!j) w.header = Header::SoldierCourse;
                        lit.push_back(window_at(u, z0, w));
                        if (!j) continue;
                        for (float q : {-1.f, 1.f}) // raised stucco surround
                            f.box({u + q * (w.width / 2 + .06f), .015f, (z0 + z1) / 2}, {.12f, .06f, w.height + .24f}, umber, .008f);
                        f.box({u, .02f, z1 + .07f}, {w.width + .24f, .07f, .14f}, umber, .008f);
                    }
                }
                two_part_wall(f, own, rear ? WallSide::Rear : WallSide::Front, s * b1, s * e, 0, lit);
                if (level()) leader(f.offset(s * (b1 + .14f), 0, 0), brow - .52f, coil);
            }
        }
    }

    void end_wall(float s) {
        auto f = kit.group("End elevation", kit.parts.trim).offset(s * x, 0, 0).local(Mat4::rotation_z(-s * kHalfPi));
        std::vector<Opening> open;
        for (int k = 0; k < floors; ++k)
            for (float u : {-.55f, .12f, .62f}) {
                bool bath = u == .12f;
                float z = ground + k * storey, z0 = course(z + (bath ? 1.4f : .85f));
                auto w = slider(bath ? .7f : 1.2f, z0, course(z + head), !bath);
                if (!k) w.header = Header::SoldierCourse;
                open.push_back(window_at(u * y, z0, w));
            }
        two_part_wall(f, seed.child("end", s > 0), s > 0 ? WallSide::Right : WallSide::Left, -y, y, 0, open);
        // Meter bank behind the corner
        auto m = f.as(kit.parts.hvac).offset(-s * y * .33f, 0, 0);
        m.box({0, .06f, 1.35f}, {1.9f, .1f, 1.5f}, kit.mat.metal, .012f);
        for (int j = 0; j < 2; ++j)
            for (int i = 0; i < 6; ++i) {
                float u = (i - 2.5f) * .3f, z = 1.02f + j * .62f;
                m.box({u, .13f, z}, {.24f, .06f, .4f}, kit.mat.metal, .012f, -.2f);
                m.rod({u, .15f, z + .06f}, {u, .23f, z + .06f}, .075f, kit.mat.metal, 16);
            }
        m.rod({0, .08f, 2.1f}, {0, .08f, std::min(3.6f, deck - .3f)}, .045f, kit.mat.metal, 12);
    }

    // Open passage: slabs, a switchback stair, unit entries and guards.
    void breezeway() {
        auto f = kit.group("Breezeway", kit.parts.stairs).lifted(1);
        const float lip = y + kRelief - .06f, well = 1.22f, foot = y - 1.35f, turn = foot - 2.8f, half = storey / 2;
        f.under(.3f).box({0, 0, ground - .2f}, {2 * kHall, 2 * lip, .4f}, slab, .01f);
        for (int k = 0; k < floors; ++k) {
            float z = ground + k * storey;
            if (k) {
                auto g = f.under(.2f);
                g.box({0, (lip + foot) / 2, z - .1f}, {2 * kHall, lip - foot, .2f}, slab, .008f);
                g.box({0, (turn - 1.2f - lip) / 2, z - .1f}, {2 * kHall, turn - 1.2f + lip, .2f}, slab, .008f);
                for (float s : {-1.f, 1.f}) {
                    g.box({s * (kHall + well) / 2, (foot + turn - 1.2f) / 2, z - .1f}, {kHall - well, foot - turn + 1.2f, .2f}, slab, .008f);
                    f.box({0, s * (lip + .015f), z - .1f}, {2 * kHall - .02f, .05f, .26f}, slab, .008f, .1f);
                    railing(f.offset(0, s * (lip - .05f), z), 2 * kHall - .06f, 1.07f, bronze, .115f);
                    railing(f.offset(s * (well + .03f), (foot + turn - 1.2f) / 2 - .5f, z).local(Mat4::rotation_z(kHalfPi)), foot - turn + .2f, 1.07f, bronze, .115f);
                }
                railing(f.offset(0, turn - 1.25f, z), 2 * well, 1.07f, bronze, .115f);
            }
            if (k + 1 < floors) { // ten risers up to the half landing, ten back
                auto t = f.under(.4f);
                for (int flight : {0, 1}) {
                    float u = flight ? .62f : -.62f, z0 = z + flight * half, ya = flight ? turn : foot, yb = flight ? foot : turn;
                    for (int i = 0; i < 10; ++i)
                        t.box({u, lerpf(ya, yb, (i + .5f) / 10), z0 + (i + 1) * half / 10 - .03f}, {1.12f, .31f, .06f}, slab, .008f, .15f * std::sin(i * 4.f));
                    for (float e : {-1.f, 1.f}) {
                        t.beam({u + e * .58f, ya, z0 + .02f}, {u + e * .58f, yb, z0 + half - .02f}, .05f, .26f, bronze);
                        raked_rail(t, {u + e * .56f, lerpf(ya, yb, .03f), z0 + .14f}, {u + e * .56f, lerpf(ya, yb, .97f), z0 + half}, .95f, bronze);
                    }
                }
                t.box({0, turn - .6f, z + half - .08f}, {2 * well, 1.2f, .16f}, slab, .008f);
                railing(t.offset(0, turn - 1.17f, z + half), 2 * well - .05f, 1, bronze, .115f);
            }
            for (float s : {-1.f, 1.f}) { // two entries per side and floor
                auto w = f.under(.35f).as(kit.parts.trim).local(at(s * kHall, 0, z) * Mat4::rotation_z(s * kHalfPi));
                std::vector<Opening> doors;
                for (float v : {-.56f * y, .5f * y}) {
                    doors.push_back(door_at(s * v, .02f, {.width = 1.04f, .height = std::min(2.18f, storey - .4f), .casing = .07f, .hinge_left = s > 0, .material = entry}));
                    lantern(w, s * v + .82f, 1.95f);
                    w.box({s * v - .8f, .012f, 1.55f}, {.2f, .02f, .14f}, bronze, .004f);
                }
                facade(w, seed.child("passage", 2 * k + (s > 0)), WallArea::rectangle(span(-y + .1f, y - .1f, 0, storey - .15f)), doors, accent);
            }
            for (float v : {-.5f * y, 0.f, .8f * y}) f.as(kit.parts.trim).under(.2f).box({0, v, z + storey - .24f}, {.3f, .3f, .07f}, kit.mat.curtain, .02f);
        }
        f.as(kit.parts.trim).under(.2f).box({0, 0, deck - .22f}, {2 * kHall + .1f, 2 * (level() ? lip : y - .2f), .2f}, field.material);
        // Storage under the first flight
        if (floors > 1) f.under(.2f).box({0, turn - 1.2f, ground + .6f}, {2 * well, .08f, 1.2f}, umber);
        auto m = f.as(kit.parts.trim).under(.5f).local(at(kHall - .01f, y - 2.3f, ground) * Mat4::rotation_z(kHalfPi)); // mailboxes
        for (int j = 0; j < 4; ++j)
            for (int i = 0; i < 4; ++i) m.box({(i - 1.5f) * .3f, .05f, .75f + j * .17f}, {.285f, .1f, .16f}, kit.mat.metal, .005f, .1f * ((i + j) % 3));
        if (!level()) return;
        // Portal parapet with the building number in cast aluminum
        for (float e : {-1.f, 1.f}) {
            auto w = f.as(kit.parts.trim).local(at(0, e * (y + kRelief), 0) * Mat4::rotation_z(e > 0 ? 0 : kPi));
            float top = brow + .55f;
            facade(w, seed.child("portal", e > 0), WallArea::rectangle(span(-kHall, kHall, deck - .55f, top)), {}, accent);
            w.as(kit.parts.wall).box({0, -.26f, (deck + top) / 2}, {2 * kHall, .46f, top - deck - .02f}, umber);
            w.box({0, .05f, deck - .5f}, {2 * kHall, .14f, .14f}, field.material, .01f);
            coping(w, -kHall - .05f, kHall + .05f, -.24f, top, .62f);
            if (e < 0) continue;
            // Letters read from the street, which looks along the elevation's X axis from its far end.
            float sense = kit.facade.handed ? -1.f : 1.f; // a mirrored plan would mirror the number with it
            auto bar = [&](float u, float v, float wide, float high) { w.box({-u * sense, .03f, brow - .1f + v}, {wide, .035f, high}, kit.mat.metal, .004f); };
            for (float v : {-.24f, 0.f, .24f}) bar(-.19f, v, .3f, .06f);
            bar(-.31f, 0, .06f, .54f);
            bar(.24f, 0, .07f, .54f);
        }
    }

    void roofs() {
        auto site = kit.group("Roof", kit.parts.roof);
        auto surface = add_roof_envelope(kit, site, roof, seed.child("roof"));
        std::vector<Rect2D> busy;
        Rng r(seed.child("equipment"));
        auto place = [&](size_t id, float u, float v, Vec2 size, float yaw = 0, float scale = 1, float raise = 0) {
            put(id, at(u, v, surface.z(u, v) + raise) * Mat4::rotation_z(yaw) * Mat4::scale(scale));
            busy.push_back(Rect2D::at(u, v - size.y / 2, size.x, size.y));
        };
        for (int i = 0; i < 14; ++i) {
            float u = (i - 6.5f) * (p.width - 3) / 14 + r.range(-.4f, .4f), v = (i % 2 ? 1 : -1) * (y - r.range(1.3f, 2.4f)), k = r.range(.75f, 1);
            bool stack = i % 3 || !level();
            place(stack ? vent_stack() : exhaust_cap(), u, v, {.5f, .5f}, 0, k);
        }
        if (level()) {
            auto f = site.as(kit.parts.hvac).lifted(2);
            const int banks = plant_count(12);
            for (int i = 0; i < banks; ++i) {
                float side = i % 4 < 2 ? -1 : 1, row = i % 2 ? -1 : 1, dx = r.range(-.08f, .08f), dy = r.range(-.08f, .08f), yaw = r.range(-.06f, .06f);
                if (r.chance(.5f)) yaw += kPi;
                place(condenser(), side * (4.6f + i / 4 * 1.5f) + dx, row * 1.05f + dy, {1.4f, 1.2f}, yaw, 1, .13f);
            }
            for (float s : {-1.f, 1.f})
                for (float v : {-1.05f, 1.05f}) {
                    if (!banks) break;
                    float z = surface.z(0, v), lines = v * .28f;
                    for (float q : {-.3f, .3f}) f.box({s * 6.1f, v + q, z + .065f}, {4.5f, .1f, .13f}, kit.mat.timber, .004f);
                    f.box({s * 6.1f, lines, z + .13f}, {5, .12f, .07f}, kit.mat.metal, .004f);
                    for (int i = 0; i < 4; ++i) f.box({s * (4.5f + i * 1.1f), lines, z + .05f}, {.1f, .22f, .1f}, kit.mat.rubber);
                }
            for (float s : {-1.f, 1.f}) {
                float yaw = r.range(-.02f, .02f), v = r.range(-.3f, .3f);
                if (plant_count(2) > (s > 0)) place(rooftop_unit(), s * (x - 3.1f), v, {3, 1.6f}, yaw + (s > 0 ? kPi : 0));
            }
            place(roof_hatch(), -.2f, -1.6f, {1, 1.13f});
            auto deck_at = [&](float u, float v, Vec2 size, float thick, Id id, float tint) {
                site.box({u, v, surface.z(u, v) + thick / 2}, {size.x, size.y, thick}, id, thick > .01f ? .004f : 0, tint);
            };
            for (int i = 0; i < 13; ++i) deck_at((i - 6) * .95f, -2.65f, {.86f, .62f}, .024f, coil, r.range(-.3f, .3f)); // walkway to the plant
            for (float s : {-1.f, 1.f}) { // drains with strainers on the low side
                deck_at(s * x / 2, y - .9f, {.7f, .7f}, .008f, kit.mat.roof, -.6f);
                site.as(kit.parts.drainage).offset(s * x / 2, y - .9f, surface.z(x / 2, y - .9f) + .01f)
                    .add(geom_ops::make_cylinder(.13f, .07f, .11f, 14, 1, iron, kit.parts.drainage));
            }
            for (int i = 0; i < 9; ++i) { // patched seams
                float u = r.range(-x + 1, x - 1), v = r.range(-y + .9f, y - .9f), w = r.range(.4f, 1.3f), h = r.range(.3f, .8f);
                deck_at(u, v, {w, h}, .009f, kit.mat.roof, r.range(-.6f, .5f));
            }
        }
        clutter(site, surface, busy, .6f, seed.child("clutter"));
    }

    void grounds() {
        const float far = lerpf(2, 3.3f, saturate(p.site_context));
        auto key = seed.child("site");
        for (float e : {-1.f, 1.f}) {
            auto g = kit.group("Walks and beds", walk).offset(0, e * y, 0).local(Mat4::rotation_z(e > 0 ? 0 : kPi));
            auto own = key.child("face", e > 0);
            const float lawn_end = e > 0 ? far : far - .9f;
            paving(g, own.child("walk"), plot(-1.5f, 1.5f, kRelief, e > 0 ? far : 2), .1f, {1.5f, 1.5f}, slab, .2f);
            if (e > 0) paving(g, own.child("long walk"), plot(-x - .4f, x + .4f, far + .02f, far + 1.45f), .1f, {1.5f, 1.43f}, slab, .22f);
            for (float s : {-1.f, 1.f}) {
                mulch(g, plot(s * 1.6f, s * x, .03f, 1.35f), .05f);
                int n = int((x - 2.1f) / .7f);
                for (int i = 0; i < n; ++i) {
                    Rng r(own.child("bush", i * 2 + (s > 0)));
                    float u = 1.9f + (i + .5f) * (x - 2.1f) / n, size = r.range(.6f, .95f), v = (u < kBay ? .95f : .72f) + r.range(-.08f, .1f);
                    bool open = u > kBay && std::fmod(u - kBay, stack) < balcony; // stay low in front of a balcony
                    if (r.chance(.08f)) continue;
                    plant(i % 5 == 3 ? abelia : holly, r, g.xf.transform_point({s * u, v, .05f}), open ? size * .75f : size, size * (open ? .56f : .95f));
                }
                lawn(g, own.child("lawn", s > 0), plot(s * 1.52f, s * (x + .4f), 1.36f, lawn_end));
            }
            auto side = kit.group("End bed", walk).offset(e * x, 0, 0).local(Mat4::rotation_z(-e * kHalfPi));
            mulch(side, plot(-y, y, .02f, .9f), .05f);
            for (int i = 0; i < 8; ++i) {
                Rng r(key.child("end bush", i * 2 + (e > 0)));
                float u = (2 * (i + .5f) / 8 - 1) * y, size = r.range(.6f, .9f);
                if (std::abs(u + e * y * .33f) > 1.2f) plant(holly, r, side.xf.transform_point({u, .5f, .05f}), size, size);
            }
        }
        auto lot = plot(-x - .4f, x + .4f, -y - far + .9f, y + far + 1.45f);
        add_flatten_cutout(asset, lot, 0, 1.6f, 2.5f);
        add_feathered_apron(kit, lot, {.cover = ApronCover::Turf, .margin = .8f, .cell = .2f, .grass = .1f});
    }

    bool build() {
        // The shared sills, lintels and soldier courses follow this building's precast and brick.
        auto& m = kit.materials;
        m.tune(kit.mat.concrete, [](PhysicalMaterial& c) { c.reflectance = Spectrum12::from_rgb_and_nir({.36f, .335f, .28f}, .39f); });
        m.tune(kit.mat.mortar, [](PhysicalMaterial& c) { c.reflectance = Spectrum12::from_rgb_and_nir({.22f, .205f, .18f}, .27f); });
        m.tune(kit.mat.brick, [&](PhysicalMaterial& c) { c.reflectance = m.get(brick).reflectance; });
        auto f = kit.group("Floor plates", kit.parts.interior).under(.03f);
        for (float s : {-1.f, 1.f}) {
            add_foundation_skirt(kit, plot(s * kHall, s * x, -y, y), .08f, .9f, .01f);
            for (int k = 0; k < floors; ++k)
                f.box({s * (x + kHall) / 2, 0, ground + k * storey - .14f}, {x - kHall - .3f, 2 * (y - 1.95f), .2f}, kit.mat.plaster);
            end_wall(s);
        }
        elevation(false);
        elevation(true);
        breezeway();
        roofs();
        if (context) grounds();
        else add_flatten_cutout(asset, plot(-x, x, -y, y), 0, .4f, 2.5f);
        return close(780 * p.width * p.depth * floors, 5, 38);
    }
};

bool generate(Seed seed, const AssetParams& in, const EnvState& env, AssetGeometry& out) {
    out = {};
    out.asset_name = "three_story_apartment_block";
    out.category = "building.residential";
    MaterialKit m(out);
    float_stucco(m, "sand_float_stucco", {.43f, .355f, .255f}, .5f);
    float_stucco(m, "umber_float_stucco", {.215f, .165f, .12f}, .3f);
    m.finish(B::WeatheredRedBrick, "utility_brick", {.185f, .078f, .052f}, .25f, .82f);
    enamel_paint(m, "almond_vinyl", {.5f, .47f, .4f}, .56f, .46f);
    auto p = StructureParams::from_asset_params(
        in, {.width = 28, .depth = 13, .stories = 3, .eave_height = 9.27f, .ridge_height = 10.17f, .roof_type = RoofType::Parapet, .foundation_height = .15f,
             .wall_material = "sand_float_stucco", .roof_material = "membrane", .trim_material = "almond_vinyl", .roof_hvac = 1},
        {.width = {24, 90}, .depth = {10.5f, 26}, .stories = {1, 6}, .eave_height = {2.8f, 20}});
    return Apartments(out, p, seed, env).build();
}
} // namespace

SIERRA_DEFINE_ASSET("three_story_apartment_block", "building.residential",
                    "Garden apartment block with brick bays, recessed balconies and an open stair breezeway", generate)
