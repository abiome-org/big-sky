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

struct Skin {
    Id material;
    Covering covering;
};

struct Duplex {
    AssetGeometry& asset;
    const StructureParams p;
    StructureKit kit;
    const Seed seed;
    const EnvState& env;
    const bool context = p.site_context > .01f;
    std::map<std::string, size_t> stock{};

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
        auto cuts = openings;
        for (auto& o : cuts) o.kind = Kind::Void;
        add_wall(kit, wall, key, area, {.material = skin.material, .covering = skin.covering}, cuts);
        for (size_t i = 0; i < openings.size(); ++i) seat(wall, key.child("opening", i), openings[i]);
    }

    // Split-face veneer in random courses.
    void ledgestone(Frame wall, Seed key, const WallArea& area) {
        size_t cut[6];
        for (int i = 0; i < 6; ++i)
            cut[i] = component("Split-face ledgestone " + std::to_string(i), [&](Frame f) {
                auto m = geom_ops::make_box({.5f, .05f, .5f}, rock, kit.parts.wall, 5);
                Vec3 n = Rng(seed.child("ledge", i)).unit_sphere() * 17;
                for (size_t k = 0; k < m.positions.size(); ++k) {
                    Vec3& v = m.positions[k];
                    float edge = std::max(std::abs(v.x), std::abs(v.z)) * 2;
                    if (v.y > 0) v.y += .026f * fbm(n + v * 5, 3) - .013f * smoothstep(.72f, 1, edge);
                    m.attrs[k].color_jitter = .4f * gradient_noise(n + v * 6);
                }
                geom_ops::compute_normals(m);
                geom_ops::compute_tangents(m);
                f.add(m);
            });
        Rect2D r = area.bounds();
        wall.panel(area, rect_polygon(r), [](Vec2) { return 0.f; }, kit.mat.mortar, -.5f);
        Rng q(key);
        for (float z = r.lo.y; z < r.hi.y - .03f;) {
            float h = std::min(r.hi.y - z, .075f * q.range_int(1, 3));
            if (r.hi.y - z - h < .06f) h = r.hi.y - z;
            for (auto& course : area.cut(rect_polygon({{r.lo.x, z}, {r.hi.x, z + h}}))) {
                Rect2D b = WallArea{{course}, {}}.bounds();
                for (float u = b.lo.x; u < b.hi.x - .02f;) {
                    float w = std::min(q.range(.16f, .52f), b.hi.x - u);
                    if (b.hi.x - u - w < .1f) w = b.hi.x - u;
                    float tone = q.range(.6f, 1.32f), warm = q.range(.86f, 1.12f), proud = q.range(-.018f, .014f);
                    tone *= 1 - .3f * kit.wear * std::exp(-3.4f * std::max(0.f, z));
                    put(cut[q.range_int(0, 5)],
                        wall.xf * at(u + w / 2, b.center().y, proud) * kWall * Mat4::scale({w - .009f, 1, b.size().y - .009f}),
                        {tone * warm, tone, tone * (2 - warm)}, .3f * kit.wear);
                    u += w;
                }
            }
            z += h;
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

    size_t vent_stack() {
        return component("Vent stack", [&](Frame f) {
            const Vec2 boot[]{{.2f, -.02f}, {.2f, .02f}, {.13f, .03f}, {.07f, .17f}, {.055f, .17f}};
            const Vec2 pipe[]{{.055f, 0}, {.055f, .5f}, {.045f, .5f}, {.045f, .3f}, {0, .3f}};
            f.as(kit.parts.roof).lathe(boot, kit.mat.rubber, 18);
            f.as(kit.parts.roof).lathe(pipe, kit.mat.metal, 18);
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

    // Clad one roof slope given by its rim. `outward` points downhill, and the rise is per metre of run.
    void slope(Frame f, Seed key, const std::vector<Vec3>& rim, Vec3 outward, float rise) {
        Vec3 along = cross(Z, outward), up = normalize(Z * rise - outward);
        std::vector<Vec2> q;
        for (Vec3 v : rim) q.push_back({dot(v - rim[0], along), dot(v - rim[0], up)});
        sort_polygon_ccw(q);
        add_cladding(kit, f.as(kit.parts.roof).slope(rim[0], outward, rise), WallArea{{q}, {}}, key, roof.covering, kit.mat.roof);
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
        dress_facade(kit, {.sheltered = true, .front = front, .keep_clear = {plot(-x, x, recess, front + 3)}, .plain_front = false});
        if (!kit.finish(mass, {.compute_height = false, .ao_samples = 24, .ao_radius = 1.1f})) return false;
        asset = AssetGeometry(asset); // a copy sheds the growth slack of every buffer
        return true;
    }

    const float drive; // length of the driveway
    const float x = p.width / 2, back = -p.depth / 2, front = p.depth / 2, ground = clampf(p.foundation_height, .12f, .9f);
    // A low eave leaves room for fewer floors than the caller may have asked for.
    const int fitting = std::max(1, int((p.eave_height - ground) / 2.45f));
    const int floors = p.has("stories") ? std::clamp(int(std::lround(p.stories)), 1, fitting) : fitting;
    const float storey = (p.eave_height - ground) / floors;
    const float mid = floors > 1 ? ground + storey - .12f : p.eave_height; // top of the garage floor
    // Upper floors stand back from the garages, whose skirt roof also covers the porches.
    const float upper = floors > 1 ? front - 1.1f : front, recess = front - 2.1f, middle = (back + upper) / 2;
    const float jamb = .4375f * x, k = std::min(1.f, jamb / 3.5f), garage = (x + jamb) / 2;
    const float yard = saturate(p.site_context), edge = x + .85f + .75f * yard;
    static constexpr float kSkirt = .45f; // skirt roof pitch

    const RoofSpec roof = [this] {
        auto s = RoofSpec::from(p);
        s.depth = upper - back;
        s.overhang = .5f;
        s.downspouts = floors == 1; // the skirt roof is in the way of any others
        if (!p.has("roof_material")) s.covering = Covering::Shingle;
        return s;
    }();
    const Skin siding{kit.mat.wall, p.has("wall_material") ? covering_of(p.wall_material) : Covering::Lap};

    const PartId walk = asset.register_part("Paving", "ground.sidewalk"), rail = asset.register_part("Railings and fences", "building.railing");
    const PartId green = asset.register_part("Shrubs", "vegetation.shrub");
    const Id white = kit.mat.trim, iron = enamel_paint(kit.materials, "black_enamel_iron", {.021f, .021f, .022f}, .035f, .44f);
    const Id enamel = kit.materials.finish(B::StandingSeamSteel, "condenser_enamel", {.42f, .405f, .35f}, .46f, .5f);
    const Id shake = enamel_paint(kit.materials, "slate_batten", {.105f, .125f, .13f}, .17f, .6f);
    const Id teal = enamel_paint(kit.materials, "teal_enamel", {.022f, .075f, .078f}, .11f, .36f);
    const Id crimson = enamel_paint(kit.materials, "brick_red_enamel", {.105f, .019f, .015f}, .22f, .36f);
    const Id rock = kit.materials.finish(B::SierraGranite, "ledgestone_veneer", {.235f, .2f, .155f}, .28f, .82f);
    const Id broomed = kit.materials.finish(B::WeatheredConcrete, "broomed_concrete", {.29f, .275f, .24f}, .31f, .82f);
    const Id cedar = kit.materials.finish(B::WeatheredTimber, "cedar_fence", {.17f, .115f, .072f}, .31f, .82f);
    const Bush yew{"Clipped yew ", foliage("yew_leaf", {.03f, .06f, .018f}, .46f, {.025f, .05f, .01f}), .05f, 2800, .66f};
    const Bush spirea{"Spirea mound ", foliage("spirea_leaf", lerp({.07f, .1f, .024f}, {.2f, .07f, .022f}, smoothstep(.62f, .8f, env.season)),
                                              .5f, {.07f, .1f, .02f}), .055f, 2200, .55f};

    Duplex(AssetGeometry& out, const StructureParams& params, float driveway, Seed s, const EnvState& e)
        : asset(out), p(params), kit(out, params, s, e), seed(s), env(e), drive(driveway) {}

    // Upright frame of one wall, X across it and Y outward.
    Frame face(const char* name, float px, float py, float turn) {
        return kit.group(name, kit.parts.trim).offset(px, py, 0).local(Mat4::rotation_z(turn));
    }
    void corner(Frame f, float u, float z0, float z1) { f.box({u, .012f, (z0 + z1) / 2}, {.12f, .05f, z1 - z0}, white, .004f); }
    float glazed(float width) const { return width * clampf(std::sqrt(p.window_ratio / .18f), .6f, 1.2f); }
    WindowSpec sash(float width, float height, int columns = 2) const {
        return {.width = glazed(width), .height = height, .columns = columns, .rows = 1, .recess = .035f, .casing = .1f};
    }
    // Two double-hung units side by side, joined by their casings
    void pair(std::vector<Opening>& to, float u, float sill, float width, float height) const {
        auto s = sash(width / 2 - .1f, height);
        for (float e : {-1.f, 1.f}) to.push_back(window_at(u + e * (s.width / 2 + .1f), sill, s));
    }

    void garage_door(Frame wall, float u, float w, float h) {
        put(component("Garage door", [&](Frame f) {
                auto g = f.as(kit.parts.door).offset(0, -.12f, 0), t = f.as(kit.parts.trim);
                for (int j = 0; j < 4; ++j) {
                    float z = (j + .5f) * h / 4;
                    g.box({0, 0, z}, {w, .045f, h / 4 - .008f}, white, .006f);
                    for (int i = 0; i < 4; ++i) {
                        float c = (i - 1.5f) * w / 4;
                        if (j < 3) {
                            for (float s : {-.5f, .5f}) { // stamped panels
                                g.box({c + s * (w / 8), .026f, z}, {w / 8 - .05f, .012f, h / 4 - .14f}, white, .005f, -.35f);
                                g.box({c + s * (w / 8), .031f, z}, {w / 8 - .1f, .014f, h / 4 - .2f}, white, .006f, .1f);
                            }
                            continue;
                        }
                        g.box({c, .026f, z}, {w / 4 - .1f, .02f, h / 4 - .12f}, white, .005f);
                        g.box({c, .038f, z}, {w / 4 - .17f, .004f, h / 4 - .2f}, kit.mat.dark);
                        g.as(kit.parts.glass).offset(c, .043f, z).local(kWall).pane(w / 4 - .17f, h / 4 - .2f, kit.mat.glass);
                        for (int m = -1; m <= 1; ++m) g.box({c + m * w / 24, .048f, z}, {.014f, .012f, h / 4 - .2f}, white);
                    }
                }
                g.box({0, .035f, .012f}, {w, .05f, .03f}, kit.mat.rubber);
                for (float s : {-.3f, .3f}) g.box({s, .04f, .22f}, {.12f, .025f, .02f}, iron, .004f);
                for (float s : {-1.f, 1.f}) t.box({s * (w / 2 + .07f), .01f, h / 2 + .05f}, {.14f, .07f, h + .1f}, white, .004f);
                t.box({0, .015f, h + .12f}, {w + .42f, .08f, .24f}, white, .005f);
                t.box({0, .04f, h + .255f}, {w + .5f, .13f, .035f}, white, .004f);
                f.as(kit.parts.interior).box({0, -.16f, h + .2f}, {w + .3f, .1f, .5f}, kit.mat.dark);
            }), wall.xf * at(u, 0, 0));
    }

    // Garage front and recessed porch of the unit on side `s`.
    void entrance(float s, Id paint) {
        auto key = seed.child("unit", s > 0);
        auto f = face("Garage front", 0, front, 0);
        float gw = std::min(2.75f, x - jamb - .8f), top = mid - .08f, jambs = gw / 2 + .15f;
        // Stone wainscot under lap siding, both cut around the door
        auto stone = WallArea::rectangle(span(s * jamb, s * x, -.3f, 1.2f)), lap = WallArea::rectangle(span(s * jamb, s * x, 1.25f, top));
        for (auto* a : {&stone, &lap}) a->holes.push_back(span(s * garage - jambs, s * garage + jambs, -.3f, 2.5f));
        ledgestone(f.local(kWall), key.child("stone"), stone);
        facade(f, key.child("garage"), lap, {}, siding);
        for (auto [a, b] : {std::pair{jamb, garage - jambs}, {garage + jambs, x}})
            f.box({s * (a + b) / 2, .02f, 1.225f}, {b - a + .03f, .13f, .055f}, broomed, .012f);
        for (float e : {jamb + .05f, x - .05f}) corner(f, s * e, 1.25f, top);
        garage_door(f, s * garage, gw, 2.2f);
        for (float e : {-1.f, 1.f}) lantern(f, s * garage + e * (gw / 2 + .25f), 1.95f);

        // Porch side of the garage and the entry wall
        facade(face("Porch return", s * jamb, 0, s * kHalfPi), key.child("return"),
               WallArea::rectangle(span(s * recess, s * front, .2f, top)), {}, siding);
        auto entry = face("Entry wall", 0, recess, 0);
        std::vector<Opening> open{
            door_at(s * 1.1f * k, ground, {.width = 1.04f, .height = 2.05f, .casing = .11f, .hinge_left = s < 0, .material = paint}),
            window_at(s * 2.55f * k, ground + .75f, sash(1.2f * k, 1.45f))};
        facade(entry, key.child("entry"), WallArea::rectangle(span(0, s * jamb, ground - .15f, top)), open, siding);
        lantern(entry, s * .26f * k, ground + 1.75f);

        // Slab, step, beadboard ceiling with cans, a potted shrub and a bench
        auto porch = kit.group("Porch", kit.parts.stairs).lifted(.6f);
        float reach = front - .18f;
        porch.under(.35f).box({s * jamb / 2, (recess + reach) / 2, ground / 2 - .07f}, {jamb - .02f, reach - recess, ground + .12f}, broomed, .012f);
        porch.box({s * 1.25f * k, reach + .17f, ground / 2 - .15f}, {1.7f * k, .34f, ground}, broomed, .012f);
        auto ceiling = porch.as(kit.parts.trim).under(.1f);
        ceiling.box({s * jamb / 2, (recess + front) / 2, mid - .12f}, {jamb, front - recess + .3f, .05f}, white);
        for (float v : {recess + .5f, recess + 1.35f}) ceiling.rod({s * jamb / 2, v, mid - .165f}, {s * jamb / 2, v, mid - .14f}, .07f, kit.mat.curtain, 16);
        Rng r(key.child("porch"));
        porch.as(kit.parts.door).offset(s * 1.95f * k, recess + .38f, ground).add(geom_ops::make_cylinder(.13f, .19f, .36f, 18, 1, paint, kit.parts.door));
        plant(spirea, r, {s * 1.95f * k, recess + .38f, ground + .33f}, .42f, .5f);
        auto seat = porch.as(rail).offset(s * 2.75f * k, recess + .42f, ground);
        for (float u : {-.55f, .55f})
            for (float v : {-.18f, .18f}) seat.box({u, v, .21f}, {.06f, .06f, .42f}, cedar);
        for (int i = 0; i < 5; ++i) seat.box({0, -.2f + i * .1f, .44f}, {1.25f, .085f, .025f}, cedar, .003f, .1f * (i % 3));
        for (int i = 0; i < 3; ++i) seat.box({0, -.24f, .58f + i * .12f}, {1.25f, .025f, .09f}, cedar, .003f);
    }

    void columns() {
        auto f = kit.group("Porch columns", kit.parts.trim);
        float y = front - .3f, high = mid - .17f;
        for (float u : {-jamb + .17f, 0.f, jamb - .17f}) {
            for (int s = 0; s < 4; ++s) {
                auto e = f.offset(u, y, 0).local(Mat4::rotation_z(s * kHalfPi));
                ledgestone(e.offset(0, .21f, 0).local(kWall), seed.child("pier", s + mm(u + 99)), WallArea::rectangle(span(-.17f, .17f, .02f, 1.15f)));
                e.poly({{.13f, .13f, 1.21f}, {-.13f, .13f, 1.21f}, {-.095f, .095f, high - .07f}, {.095f, .095f, high - .07f}}, white);
            }
            f.box({u, y, 1.18f}, {.5f, .5f, .07f}, broomed, .012f);
            f.box({u, y, 1.27f}, {.31f, .31f, .12f}, white, .008f);
            f.box({u, y, high - .09f}, {.27f, .27f, .1f}, white, .008f);
        }
        f.under(.6f).box({0, y, high}, {2 * jamb, .22f, .16f}, white, .004f);
        f.as(kit.parts.wall).box({0, recess + .85f, mid / 2 - .05f}, {.12f, 1.7f, mid - .2f}, siding.material, .004f);
    }

    // Everything above the garages, and the garden wall
    void broad_walls() {
        auto f = face("Upper front", 0, upper, 0), g = face("Garden wall", 0, back, kPi);
        std::vector<Opening> open, rear;
        for (float s : {-1.f, 1.f}) {
            auto at_rear = [&](float u, float sill, WindowSpec w) { rear.push_back(window_at(-s * u, sill, w)); };
            auto patio = sash(1.8f, 2.1f, 1);
            patio.sash = Sash::Sliding;
            at_rear(1.9f * k, ground, patio);
            at_rear(.575f * x, ground + 1.05f, sash(1.2f, 1.05f));
            at_rear(.8375f * x, ground + .9f, sash(1, 1.3f));
            for (int i = 1; i < floors; ++i) {
                float sill = mid + .95f + (i - 1) * storey, high = std::min(1.35f, storey - 1.5f);
                pair(open, s * garage, sill, 1.9f, high);
                open.push_back(window_at(s * 2.45f * k, sill, sash(1, high)));
                auto bath = sash(.64f, high - .55f);
                bath.sash = Sash::Fixed;
                open.push_back(window_at(s * .9f * k, sill + .55f, bath));
                pair(rear, -s * 1.7f * k, sill, 1.6f, high);
                at_rear(.525f * x, sill + .45f, sash(.7f, high - .45f));
                pair(rear, -s * .8125f * x, sill, 1.4f, high);
            }
            if (floors > 1) corner(f, s * (x - .05f), mid, roof.eave_z - .15f);
            corner(g, s * (x - .05f), .05f, roof.eave_z - .15f);
            g.as(kit.parts.stairs).lifted(.6f).box({-s * 1.9f * k, .2f, ground / 2 - .03f}, {1.9f, .36f, ground - .08f}, broomed, .01f);
        }
        if (floors > 1) facade(f, seed.child("upper front"), roof_wall_area(roof, WallSide::Front, mid), open, siding);
        facade(g, seed.child("rear"), roof_wall_area(roof, WallSide::Rear, .05f), rear, siding);
    }

    void end_wall(float s) {
        auto key = seed.child("end wall", s > 0);
        auto f = face("Side wall", s * x, 0, -s * kHalfPi); // u = -s * y
        auto part = [&](float y0, float y1, float z0, float z1) { return span(-s * y0, -s * y1, z0, z1); };
        float stone = front - 1.05f;
        ledgestone(f.local(kWall), key.child("stone"), WallArea::rectangle(part(stone, front, -.3f, 1.2f)));
        // One surface up to the main roof, closing the end of the skirt roof on the way
        auto area = roof_wall_area(roof, s > 0 ? WallSide::Right : WallSide::Left, .05f);
        for (auto& q : area.pieces)
            for (Vec2& v : q) v.x += s * middle;
        if (floors > 1) {
            std::vector<Vec2> under{{s * upper, .05f}, {s * front, .05f}, {s * front, mid}, {s * upper, mid + kSkirt * (front - upper)}};
            sort_polygon_ccw(under);
            area.pieces.push_back(under);
        }
        area.holes.push_back(part(stone, front, -.3f, 1.25f));
        std::vector<Opening> open{window_at(-s * (back + 1.95f), ground + .9f, sash(1.1f, 1.35f))};
        for (int i = 1; i < floors; ++i)
            for (float v : {back + 2, front - 3.65f})
                open.push_back(window_at(-s * v, mid + .95f + (i - 1) * storey, sash(v < 0 ? 1 : .9f, std::min(1.35f, storey - 1.5f))));
        facade(f, key, area, open, siding);
        corner(f, -s * (back + .05f), .05f, roof.eave_z - .15f);
        if (floors > 1) corner(f, -s * (upper - .05f), mid + .55f, roof.eave_z - .15f);
        corner(f, -s * (front - .05f), 1.25f, mid - .1f);

        // Meter, dryer hood and hose bib
        auto m = f.as(kit.parts.hvac);
        Id zinc = kit.mat.metal;
        m.box({s * .6f, .09f, 1.45f}, {.3f, .17f, .46f}, zinc, .012f);
        m.rod({s * .6f, .17f, 1.5f}, {s * .6f, .24f, 1.5f}, .085f, zinc, 18);
        m.rod({s * .6f, .05f, 1.2f}, {s * .6f, .05f, -.05f}, .02f, zinc);
        m.box({-s * .7f, .05f, .75f}, {.17f, .11f, .15f}, white, .012f);
        m.rod({-s * 1.6f, 0, .55f}, {-s * 1.6f, .11f, .55f}, .012f, zinc);
        if (!context) return;
        put(condenser(), f.xf * at(s * 1.85f, .85f, .06f) * Mat4::rotation_z(-kHalfPi));
        mulch(f, part(back + .2f, back + 2.5f, .02f, .8f), .04f);
    }

    void patio(float s, Id paint) {
        auto key = seed.child("patio", s > 0);
        auto f = face("Patio", 0, back, kPi);
        float c = -s * std::max(2.3f * k, 1.85f);
        paving(f, key, plot(c - 1.7f, c + 1.7f, .05f, 2.75f), .08f, {1.7f, 1.35f}, broomed);
        auto t = f.as(rail).offset(c - s * .2f, 1.65f, .08f);
        t.offset(0, 0, .7f).add(geom_ops::make_cylinder(.52f, .52f, .025f, 30, 1, iron, rail));
        t.rod({}, {0, 0, .7f}, .035f, iron, 10);
        for (int i = 0; i < 3; ++i) {
            auto chair = t.local(Mat4::rotation_z(i * 2.1f + Rng(key.child("chair", i)).range(-.2f, .2f))).offset(.86f, 0, 0);
            chair.box({0, 0, .43f}, {.44f, .44f, .035f}, paint, .012f);
            chair.beam({.21f, 0, .45f}, {.29f, 0, .86f}, .42f, .025f, paint);
            for (float u : {-.18f, .18f})
                for (float v : {-.18f, .18f}) chair.rod({u, v, 0}, {u, v, .43f}, .012f, iron, 6);
        }
        auto grill = f.as(rail).offset(c - s * 1.35f, .5f, .08f); // under its cover
        grill.box({0, 0, .5f}, {.95f, .55f, .9f}, kit.mat.rubber, .05f);
        grill.box({0, 0, 1}, {.7f, .5f, .22f}, kit.mat.rubber, .09f);
    }

    void grounds(float s) {
        auto key = seed.child("yard", s > 0);
        auto f = kit.group("Driveway and walk", walk);
        const float w = std::min(3.3f, x - jamb), a = garage - w / 2, b = garage + w / 2, start = front + .02f, walkway = 1.95f * k;
        auto patch = [&](float x0, float x1, float y0, float y1) { return plot(s * x0, s * x1, y0, y1); };
        paving(f, key.child("drive"), patch(a, b, start, front + drive), .08f, {w / 2, 1.5f}, broomed);
        paving(f, key.child("path"), patch(.55f, walkway, front + .2f, front + 2.4f), .08f, {1.4f, 1.1f}, broomed);
        paving(f, key.child("link"), patch(.55f, a, front + 2.4f, front + 3.6f), .08f, {1.15f, 1.2f}, broomed);
        auto bed = patch(walkway + .05f, a - .04f, front + .02f, front + 2.36f);
        mulch(f, bed, .06f);
        for (int i = 0; i < 7; ++i) {
            Rng r(key.child("hedge", i));
            bool clipped = i < 4;
            float u = lerpf(bed.lo.x + .3f, bed.hi.x - .3f, (i % 4) / 3.f) + (clipped ? 0 : .3f), size = r.range(.62f, .82f) * k;
            plant(clipped ? yew : spirea, r, {u, front + (clipped ? .45f : 1.35f), .06f}, size, clipped ? size : size * .8f);
        }
        lawn(f, key.child("side lawn"), patch(b + .01f, edge, start, front + drive));
        lawn(f, key.child("verge"), patch(0, .53f, front + .2f, front + 3.6f));
        lawn(f, key.child("front lawn"), patch(0, a - .01f, front + 3.62f, front + drive));
        lawn(f, key.child("side strip"), patch(x + .85f, edge, back - 2.8f, front));
        lawn(f, key.child("rear corner"), patch(std::max(2.3f * k, 1.85f) + 1.72f, x + .85f, back - 2.8f, back - .02f));
        lawn(f, key.child("rear lawn"), patch(0, edge, back - 2.8f - 1.6f * yard, back - 2.8f));
    }

    void fence() {
        auto f = face("Privacy fence", 0, back, kHalfPi).as(rail);
        for (int i = 0; i < 20; ++i) {
            Rng r(seed.child("picket", i));
            float high = 1.8f + r.range(-.01f, .012f), tint = r.range(-.5f, .4f), tilt = r.range(-.006f, .006f), torn = r.range(-.03f, .03f);
            if (r.chance(.25f * env.wind_damage)) continue;
            f.offset(-.12f - i * .14f, i % 2 ? .03f : -.03f, high / 2)
                .local(Mat4::rotation_y(tilt + env.wind_damage * torn))
                .box({}, {.135f, .018f, high}, cedar, .003f, tint);
        }
        for (float z : {.35f, 1.5f}) f.box({-1.45f, 0, z}, {2.8f, .038f, .09f}, cedar);
        for (float u : {-.06f, -1.45f, -2.84f}) f.box({u, 0, .72f}, {.09f, .09f, 2.44f}, cedar, .006f, -.3f);
    }

    void roofs() {
        auto site = kit.group("Roof", kit.parts.roof).offset(0, middle, 0);
        auto surface = add_roof_envelope(kit, site, roof, seed.child("roof"));
        std::vector<Rect2D> busy;
        if (floors > 1) {
            RoofSpec skirt = roof;
            skirt.type = RoofType::Shed;
            skirt.soffit = false;
            skirt.depth = front - upper - skirt.overhang; // so that its back edge lies against the wall
            skirt.eave_z = mid;
            skirt.ridge_z = mid + kSkirt * skirt.depth;
            add_roof_envelope(kit, site.offset(0, front - skirt.depth / 2 - middle, 0), skirt, seed.child("skirt"));
            site.as(kit.parts.trim).under(.1f).box({0, front - middle + .24f, mid - .4f}, {2 * x + .5f, .5f, .02f}, white);
            site.box({0, upper - middle + .035f, mid + kSkirt * (front - upper) + .06f}, {2 * x, .02f, .16f}, kit.mat.flashing);
            for (float s : {-1.f, 1.f}) {
                auto spout = [&](Frame f, float top, float far) {
                    leader(f, top - .6f, white);
                    f.as(kit.parts.drainage).beam({0, far, top - .12f}, {0, .11f, top - .5f}, .08f, .06f, white);
                };
                spout(site.offset(s * (x - .16f), front - middle, 0), skirt.eave_z - .225f, .55f);
                if (roof.type == RoofType::Hip || roof.type == RoofType::Gable)
                    spout(site.offset(s * (x - .3f), back - middle, 0).local(Mat4::rotation_z(kPi)), roof.eave_z - .225f, .55f);
            }
        }
        if (roof.type == RoofType::Hip || roof.type == RoofType::Gable) bedroom_gables(site, busy);

        // Penetrations on the garden slope
        auto place = [&](size_t id, float u, float v, bool lean, float scale = 1) {
            u *= x / 8;
            Vec3 up = lean ? surface.n(u, v) : Z, along = normalize(cross(Y, up));
            put(id, Mat4::translation({0, middle, 0}) * Mat4::from_basis(along, cross(up, along), up, {u, v, surface.z(u, v)}) * Mat4::scale(scale));
            busy.push_back(Rect2D::at(u, v - .25f, .5f, .5f));
        };
        size_t louver = component("Slant-back roof vent", [&](Frame f) {
            auto v = f.as(kit.parts.roof);
            v.box({0, 0, .008f}, {.5f, .5f, .012f}, iron);
            v.local(Mat4::rotation_x(-.16f)).box({0, .02f, .06f}, {.36f, .36f, .09f}, iron, .015f);
            v.box({0, -.18f, .05f}, {.32f, .02f, .06f}, kit.mat.dark);
        });
        size_t flue = component("Furnace flue", [&](Frame f) {
            const Vec2 pipe[]{{.1f, -.1f}, {.09f, .74f}, {.17f, .76f}, {.1f, .87f}, {0, .87f}};
            f.as(kit.parts.hvac).lathe(pipe, kit.mat.flashing, 18);
        });
        for (float s : {-1.f, 1.f}) {
            for (float u : {2.6f, 4.1f}) place(louver, s * u, -.3f * roof.depth / 2, true);
            place(vent_stack(), s * 1.5f, -.57f * roof.depth / 2, false);
            place(vent_stack(), s * 5.2f, -.69f * roof.depth / 2, false, .85f);
            place(flue, s * 3.4f, -.48f * roof.depth / 2, false);
        }
        clutter(site, surface, busy, .3f, seed.child("clutter"));
    }

    // Front-facing gables over the garages die into the main slope along closed valleys.
    void bedroom_gables(Frame site, std::vector<Rect2D>& busy) {
        const bool hip = roof.type == RoofType::Hip;
        const float pitch = (roof.ridge_z - roof.eave_z) / (hip ? std::min(x, roof.depth / 2) : roof.depth / 2);
        const float edge_y = roof.depth / 2 + roof.overhang, low = roof.eave_z - roof.overhang * pitch, half = std::min(2.35f, x - garage + .1f);
        // The ridge has to meet the main roof before it runs out over a hip.
        const float headroom = hip ? (x + roof.overhang - garage) * pitch : .85f * edge_y * pitch, rise = std::min(half * .62f, .97f * headroom);
        const float steep = rise / half;
        if (rise < .35f) return;
        for (float s : {-1.f, 1.f}) {
            float c = s * garage, wall = upper - middle;
            Vec3 peak{c, edge_y + .12f, low + rise}, tail{c, edge_y - rise / pitch, low + rise};
            busy.push_back(plot(c - half, c + half, tail.y, edge_y));
            auto t = site.as(kit.parts.trim);
            for (float e : {-1.f, 1.f}) {
                Vec3 foot{c + e * half, edge_y + .12f, low}, heel{c + e * half, edge_y, low};
                slope(site, seed.child("gable", int(s * 2 + e + 8)), {foot, peak, tail, heel}, X * e, steep);
                t.beam(foot - Z * .11f, peak - Z * .11f, .03f, .2f, white, Z, .004f);
                std::vector<Vec3> soffit{foot - Z * .03f, peak - Z * .03f, {c, wall, low + rise - .03f}, {c + e * half, wall, low - .03f}};
                if (e > 0) std::reverse(soffit.begin(), soffit.end());
                t.under(.2f).poly(soffit, white);
            }
            t.box(peak - Z * .1f, {.12f, .034f, .19f}, white, .004f);
            for (float e : {-1.f, 1.f}) { // cap shingles fold over the ridge
                Vec3 leaf = normalize(Vec3{e, 0, -steep}) * .06f, up = normalize(Vec3{e * steep, 0, 1});
                site.beam(peak + leaf + up * .012f, tail + leaf + up * .012f, .13f, .016f, kit.mat.roof, up, .004f);
            }
            // Board and batten in the tympanum, with a louver
            auto g = site.as(kit.parts.wall).offset(c, wall, low);
            float w = half - .02f, h = w * steep;
            g.poly({{w, .03f, 0}, {0, .03f, h}, {-w, .03f, 0}}, shake);
            for (int i = -7; i <= 7; ++i) {
                float z = h * (1 - std::abs(i * .3f) / w) - .05f;
                if (z > .1f) g.box({i * .3f, .045f, z / 2}, {.045f, .03f, z}, shake, .004f);
            }
            auto v = g.as(kit.parts.trim).offset(0, 0, .3f * h);
            v.box({0, .05f, .2f * h}, {.62f, .05f, .36f * h}, white, .006f);
            for (int i = 0; i < 6; ++i) v.offset(0, .08f, (.07f + i * .052f) * h).local(Mat4::rotation_x(-.5f)).box({}, {.5f, .05f, .008f}, white);
        }
    }

    bool build() {
        kit.materials.tune(kit.mat.mortar, [](PhysicalMaterial& m) { m.reflectance = Spectrum12::from_rgb_and_nir({.2f, .185f, .16f}, .25f); });
        add_foundation_skirt(kit, plot(-x, x, back, recess), .08f, .9f, .02f);
        for (float s : {-1.f, 1.f}) add_foundation_skirt(kit, plot(s * jamb, s * x, recess, front), -.02f, .9f, 0);
        auto f = kit.group("Floor plates", kit.parts.interior).under(.03f);
        f.box({0, (back + recess) / 2, ground - .12f}, {2 * x - .4f, recess - back - .4f, .14f}, kit.mat.board);
        for (int i = 1; i < floors; ++i) f.box({0, middle, mid + .3f + (i - 1) * storey}, {2 * x - .4f, roof.depth - .4f, .14f}, kit.mat.board);
        for (float s : {-1.f, 1.f}) {
            entrance(s, s > 0 ? teal : crimson);
            end_wall(s);
            if (!context) continue;
            patio(s, s > 0 ? teal : crimson);
            grounds(s);
        }
        columns();
        broad_walls();
        roofs();
        auto lot = context ? plot(-edge, edge, back - 2.8f - 1.6f * yard, front + drive) : plot(-x, x, back, front);
        add_flatten_cutout(asset, lot, 0, context ? 1.6f : .3f, 2.5f);
        if (context) {
            fence();
            add_feathered_apron(kit, lot, {.cover = ApronCover::Turf, .margin = .8f, .cell = .2f, .grass = .1f});
        }
        return close(260 * p.width * p.depth * floors, 3, 26);
    }
};

bool generate(Seed seed, const AssetParams& in, const EnvState& env, AssetGeometry& out) {
    out = {};
    out.asset_name = "suburban_duplex_house";
    out.category = "building.residential";
    MaterialKit m(out);
    enamel_paint(m, "greige_lap_siding", {.335f, .325f, .28f}, .42f, .6f);
    enamel_paint(m, "exterior_white", {.56f, .55f, .505f}, .61f, .5f);
    m.finish(B::DarkInterior, "laminated_shingle", {.079f, .073f, .067f}, .095f, .92f);
    auto p = StructureParams::from_asset_params(
        in, {.width = 16, .depth = 10, .stories = 2, .eave_height = 5.95f, .ridge_height = 7.95f, .roof_type = RoofType::Hip, .foundation_height = .3f,
             .wall_material = "greige_lap_siding", .roof_material = "laminated_shingle", .trim_material = "exterior_white"},
        {.width = {12, 30}, .depth = {8, 20}, .stories = {1, 4}, .eave_height = {2.9f, 13}});
    return Duplex(out, p, clampf(in.get_float("driveway_length", 6), 4, 14), seed, env).build();
}
} // namespace

SIERRA_DEFINE_ASSET("suburban_duplex_house", "building.residential",
                    "Side-by-side duplex with twin garages, recessed porches, front gables and a shingle roof", generate)
