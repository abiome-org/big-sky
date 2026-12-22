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
Opening void_at(float x0, float x1, float z0, float z1) { return {Kind::Void, span(x0, x1, z0, z1)}; }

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

struct Townhouses {
    AssetGeometry& asset;
    const StructureParams p;
    StructureKit kit;
    const Seed seed;
    const EnvState& env;
    const bool context = p.site_context > .01f;
    std::map<std::string, size_t> stock{};

    static bool is_level(const StructureParams& s) { return s.roof_type == RoofType::Parapet || s.roof_type == RoofType::Flat; }
    bool level() const { return is_level(p); }
    // On a level roof the condensers below answer to roof_hvac, and the party-wall stacks always answer to roof_chimney.
    static StructureParams for_clutter(StructureParams s) {
        if (is_level(s) || !s.has("roof_hvac")) s.roof_hvac = 0;
        s.roof_chimney = 0;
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

    size_t skylight() {
        return component("Curb skylight", [&](Frame f) {
            Id acrylic = kit.materials.finish(B::ArchitecturalGlass, "skylight_acrylic", Vec3(.05f), .05f, .06f);
            f.as(kit.parts.roof).box({0, 0, .14f}, {1.1f, 1.5f, .3f}, kit.mat.metal, .008f);
            f.as(kit.parts.roof).box({0, 0, .3f}, {1.18f, 1.58f, .05f}, kit.mat.rubber, .006f);
            f.as(kit.parts.interior).box({0, 0, .327f}, {1, 1.4f, .01f}, kit.mat.curtain, 0, -.8f);
            f.as(kit.parts.glass).add(make_grid(14, 16, acrylic, kit.parts.glass, [](float u, float v) {
                float x = 2 * u - 1, y = 2 * v - 1;
                return Vec3{.52f * x, .72f * y, .335f + .17f * std::sqrt((1 - x * x) * (1 - y * y))};
            }));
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
        // Stoops and bays fill the street side.
        dress_facade(kit, {.sheltered = true, .front = y, .keep_clear = {plot(-x, x, y, y + 3)}, .plain_front = false});
        if (!kit.finish(mass, {.compute_height = false, .ao_samples = 24, .ao_radius = 1.1f})) return false;
        asset = AssetGeometry(asset); // a copy sheds the growth slack of every buffer
        return true;
    }

    const RoofSpec roof = [this] {
        auto s = RoofSpec::from(p);
        s.downspouts = !level(); // leaders between the houses drain the flat roofs
        return s;
    }();
    const int units = std::max(1, int(std::lround(p.width / 6)));
    const float w = p.width / units, x = p.width / 2, y = p.depth / 2, ground = p.foundation_height, deck = p.eave_height;
    const int floors = p.has("stories") || !p.has("eave_height") ? std::max(1, int(std::lround(p.stories)))
                                                                 : std::max(1, int(std::lround((deck - ground) / 3.1f)));
    const float storey = (deck - .15f - ground) / floors;

    const PartId walk = asset.register_part("Paving", "ground.sidewalk"), rail = asset.register_part("Railings and fences", "building.railing");
    const PartId green = asset.register_part("Shrubs", "vegetation.shrub");
    const Id iron = enamel_paint(kit.materials, "black_enamel_iron", {.021f, .021f, .022f}, .035f, .44f);
    const Id lead = kit.materials.finish(B::GalvanizedSteel, "lead_coated_copper", {.2f, .215f, .21f}, .22f, .5f);
    const Id enamel = kit.materials.finish(B::StandingSeamSteel, "condenser_enamel", {.42f, .405f, .35f}, .46f, .5f);
    const Id sidewalk = kit.materials.finish(B::WeatheredConcrete, "city_sidewalk", {.269f, .258f, .227f}, .286f, .76f);
    const Id slate = kit.materials.finish(B::WeatheredConcrete, "bluestone_flag", {.115f, .125f, .128f}, .14f, .78f);
    const Bush boxwood{"Clipped boxwood ", foliage("boxwood_leaf", {.036f, .068f, .02f}, .47f, {.03f, .06f, .012f}), .06f, 2600, .66f};

    enum class Bay { CantedLow, Oriel, CantedFull };
    struct Style {
        Id frame, door, stone, cornice;
        Skin skin;
        Bay bay;
        float rise; // street parapet above the roof deck
    };
    std::vector<Style> styles{};

    Townhouses(AssetGeometry& out, const StructureParams& params, Seed s, const EnvState& e)
        : asset(out), p(params), kit(out, for_clutter(params), s, e), seed(s), env(e) {}

    float middle(int i) const { return (i + .5f) * w - x; }
    const Style& style(int i) const { return styles[i % styles.size()]; }
    // Clip a rectangle to the wall under a pitched roof. Flat roofs stand behind parapets of their own height.
    WallArea under_roof(WallSide side, const Rect2D& r) const {
        return level() ? WallArea::rectangle(r) : WallArea{roof_wall_area(roof, side, r.lo.y).cut(rect_polygon(r)), {}};
    }
    // Nominal glass size at the default ratio, wider or narrower on request
    float glazed(float width) const { return width * clampf(std::sqrt(p.window_ratio / .18f), .6f, 1.35f); }

    // Panelled bay window over a plan polyline, local to its center on the wall.
    void bay(Frame f, Seed key, const Style& s, float half, float out, float cant, float lo, float hi, int stacked) {
        const Vec2 plan[]{{-half, 0}, {-half + cant, out}, {half - cant, out}, {half, 0}};
        auto ring = [&](float z0, float z1, float grow, Id id) {
            Vec3 c{0, out * .4f, 0}, low[4], top[4];
            for (int i = 0; i < 4; ++i) {
                Vec3 q = c + (Vec3{plan[i].x, plan[i].y, 0} - c) * (1 + grow);
                q.y = plan[i].y == 0 ? -.05f : plan[i].y + grow * out * 1.1f;
                low[i] = q + Z * z0;
                top[i] = q + Z * z1;
            }
            for (int i = 0; i < 3; ++i) f.poly({low[i + 1], low[i], top[i], top[i + 1]}, id, i == 1 ? 0 : -.06f);
            f.poly({top[3], top[2], top[1], top[0]}, id);
            f.poly({low[0], low[1], low[2], low[3]}, id, -.3f);
        };
        for (int k = 0; k < 3; ++k) {
            Vec2 a = plan[k], b = plan[k + 1];
            Vec3 along = normalize(Vec3{b.x - a.x, b.y - a.y, 0});
            float len = length(b - a), clear = len - (k == 1 ? .26f : .22f);
            int lights = k == 1 ? 2 : 1;
            auto side = f.local(Mat4::from_basis(along, cross(Z, along), Z, {(a.x + b.x) / 2, (a.y + b.y) / 2, 0}));
            std::vector<Opening> sash;
            for (int j = 0; j < stacked; ++j)
                for (int i = 0; i < lights; ++i) {
                    float u = (i + .5f - .5f * lights) * clear / lights, z = lo + j * storey;
                    sash.push_back(window_at(u, z + .87f, {.width = clear / lights - .1f, .height = storey - 1.25f, .columns = 1, .rows = 1,
                                                          .recess = .045f, .casing = .045f, .header = Header::None, .room = 0, .frame = s.frame}));
                    for (int t : {0, 1}) // recessed apron panel with a planted bead
                        side.box({u, .008f + .008f * t, z + .43f}, {clear / lights - .1f - .12f * t, .014f, .5f - .12f * t}, s.frame, .004f, t ? .1f : -.3f);
                }
            facade(side, key.child("face", k), WallArea::rectangle(span(-len / 2, len / 2, lo, hi)), sash, {s.frame, Covering::Smooth});
            for (float e : {-1.f, 1.f}) side.box({e * (len / 2 - .045f), .012f, (lo + hi) / 2}, {.09f, .03f, hi - lo}, s.frame, .005f);
            for (int j = 0; j < stacked; ++j) side.box({0, .03f, lo + (j + 1) * storey - .27f}, {len, .06f, .07f}, s.frame, .006f);
        }
        for (int j = 1; j < stacked; ++j) ring(lo + j * storey - .06f, lo + j * storey + .05f, .05f, s.frame);
        ring(hi - .22f, hi - .1f, .06f, s.frame);
        ring(hi - .1f, hi, .13f, s.frame);
        // Hipped sheet-metal lid, soldered at the arrises
        auto lid = f.as(kit.parts.roof);
        Vec3 eave[4], l{-half * .7f, 0, hi + .34f}, r{half * .7f, 0, hi + .34f};
        for (int i = 0; i < 4; ++i) eave[i] = {plan[i].x * 1.12f, plan[i].y * 1.14f, hi + .012f};
        lid.poly({eave[2], eave[1], l, r}, lead);
        lid.poly({eave[1], eave[0], l}, lead);
        lid.poly({eave[3], eave[2], r}, lead);
        lid.rod(eave[1], l, .012f, lead, 6);
        lid.rod(eave[2], r, .012f, lead, 6);
        lid.box({0, .03f, hi + .36f}, {half * 1.5f, .08f, .1f}, lead);
        if (s.bay != Bay::Oriel) return ring(-.35f, lo, .015f, s.stone);
        for (float e : {-.72f, .72f}) { // carved consoles
            f.box({e * half, .17f, lo - .16f}, {.17f, .36f, .3f}, s.stone, .03f);
            f.box({e * half, .09f, lo - .42f}, {.14f, .2f, .3f}, s.stone, .03f);
        }
        ring(lo - .03f, lo + .05f, .04f, s.frame);
    }

    void stoop(Frame f, const Style& s, float dir) {
        int risers = std::max(1, int(std::lround(ground / .15f)));
        float rise = ground / risers, landing = 1.05f, run = landing + (risers - 1) * .29f;
        constexpr float wide = 1.44f, tread = .29f;
        auto g = f.as(kit.parts.stairs).lifted(.5f);
        g.box({0, landing / 2, ground / 2 - .2f}, {wide, landing, ground + .3f}, s.stone, .008f);
        g.box({0, landing / 2 + .01f, ground - .02f}, {wide + .06f, landing + .04f, .06f}, s.stone, .012f, .12f);
        for (int i = 1; i < risers; ++i) {
            float z = ground - i * rise, v = landing + (i - .5f) * tread;
            g.box({0, v, z / 2 - .2f}, {wide, tread, z + .34f}, s.stone, .004f, -.12f);
            g.box({0, v + .012f, z - .012f}, {wide + .05f, tread + .03f, .05f}, s.stone, .012f, .1f * std::sin(i * 5.f + dir));
        }
        for (float e : {-1.f, 1.f}) {
            float u = e * (wide / 2 - .06f);
            if (risers < 3) break;
            railing(f.offset(u, landing / 2 + .06f, ground + .01f).local(Mat4::rotation_z(kHalfPi)), landing - .1f, .92f, iron);
            raked_rail(f, {u, landing + .02f, ground}, {u, run - .12f, rise * .55f}, .92f, iron);
            f.as(rail).box({u, run - .02f, .5f}, {.085f, .085f, 1.12f}, iron, .008f);
            f.as(rail).offset(u, run - .02f, 1.06f).add(geom_ops::make_cylinder(.03f, .05f, .09f, 14, 2, iron, rail));
        }
        // Door mat, mailbox and house number
        g.box({0, .34f, ground + .016f}, {.76f, .45f, .016f}, kit.mat.rubber, .004f);
        f.as(kit.parts.door).box({dir * .92f, .06f, ground + 1.45f}, {.2f, .1f, .3f}, iron, .012f);
        f.as(kit.parts.door).box({-dir * .92f, .02f, ground + 1.62f}, {.24f, .012f, .1f}, kit.mat.metal, .003f);
        lantern(f, dir * .92f, ground + 2.02f);
    }

    void front(int i) {
        auto& s = style(i);
        auto key = seed.child("street front", i);
        auto f = kit.group("Street facade", kit.parts.trim).offset(middle(i), y, 0);
        float e = i % 2 ? -1 : 1, half = w / 2; // the door side alternates along the row
        float dx = e * (half - 1.16f), bx = -e * (half - 1.95f), top = level() ? deck + s.rise : deck + 9;
        float sill = ground + .8f, high = storey - 1.28f;
        int columns = s.bay == Bay::CantedFull ? 2 : 1;
        auto sash = [&](float u, float z) {
            return window_at(u, z, {.width = glazed(1), .height = high, .columns = columns, .rows = 1, .recess = .1f, .casing = 0, .header = Header::Lintel, .frame = s.frame});
        };
        // A glazed transom fills the tall doorway above the leaf.
        std::vector<Opening> open{
            door_at(dx, ground, {.width = 1.1f, .height = 2.1f, .recess = .1f, .casing = 0, .header = Header::None, .material = s.door}),
            window_at(dx, ground + 2.1f, {.width = 1.1f, .height = .52f, .sash = Sash::Fixed, .columns = 1, .rows = 1, .recess = .1f, .casing = 0,
                                         .header = Header::None, .frame = s.frame})};
        int first = s.bay == Bay::Oriel ? 1 : 0, last = s.bay == Bay::CantedLow ? std::max(1, floors - 1) : floors; // storeys with the bay
        for (int k = 0; k < floors; ++k) {
            float z = sill + k * storey;
            if (k) open.push_back(sash(dx, z));
            if (k >= first && k < last) open.push_back(void_at(bx - 1.05f, bx + 1.05f, z - .75f, z + storey - 1.4f));
            else
                for (float u : {-.72f, .72f}) open.push_back(sash(bx + u, z));
        }
        if (ground > .6f) // cellar light
            open.push_back(window_at(s.bay == Bay::Oriel ? bx : bx + e * 1.75f,
                                     .14f, {.width = s.bay == Bay::Oriel ? 1.2f : .4f, .height = .3f, .sash = Sash::Fixed, .columns = 3, .rows = 1,
                                            .casing = 0, .header = Header::None, .frame = s.frame}));
        auto area = under_roof(WallSide::Front, span(middle(i) - half, middle(i) + half, .06f, top));
        for (auto& q : area.pieces)
            for (Vec2& v : q) v.x += middle(i);
        facade(f, key, area, open, s.skin);

        // Water table, and a belt course where the oriel starts
        float water = std::min(.675f, ground - .1f);
        for (auto [a, b] : {std::pair{-half, dx - .74f}, {dx + .74f, half}})
            if (b - a > .1f && water > .2f) f.box({(a + b) / 2, -.02f, water}, {b - a, .14f, .14f}, s.stone, .007f);
        if (s.bay == Bay::Oriel && floors > 1) f.box({0, -.02f, ground + storey - .22f}, {w - .01f, .14f, .14f}, s.stone, .007f);
        // Limestone door surround with pilasters and a bracketed hood
        for (float u : {-1.f, 1.f}) {
            f.box({dx + u * .64f, .03f, ground + 1.32f}, {.17f, .1f, 2.64f}, s.stone, .008f);
            f.box({dx + u * .64f, .045f, ground + .1f}, {.2f, .13f, .2f}, s.stone, .01f);
            f.box({dx + u * .64f, .11f, ground + 2.78f}, {.14f, .22f, .26f}, s.stone, .03f);
        }
        f.box({dx, .05f, ground + 2.73f}, {1.45f, .14f, .2f}, s.stone, .008f);
        f.box({dx, .17f, ground + 2.93f}, {1.66f, .4f, .09f}, s.stone, .02f);
        f.box({dx, .13f, ground + 3.0f}, {1.5f, .3f, .05f}, s.stone, .015f);

        auto b = f.offset(bx, 0, 0);
        float lo = ground - .15f;
        if (s.bay == Bay::Oriel) {
            if (last > first) bay(b, key, s, 1.32f, .62f, 0, lo + .3f + storey, lo + .45f + floors * storey, last - first);
        } else
            bay(b, key, s, 1.42f, .78f, .52f, lo, lo + last * storey + .15f, last);
        if (level()) cornice(f, s, half, top);
        stoop(f.offset(dx, 0, 0), s, e);
        if (i + 1 < units && level()) leader(f.offset(half - .06f, 0, 0), top - .95f, lead);
        if (!context) return;

        // Planted areaway behind a low iron fence
        float a0 = std::min(dx - e * .8f, -e * (half - .08f)), a1 = std::max(dx - e * .8f, -e * (half - .08f));
        mulch(f, plot(a0, a1, .02f, 1.95f), .03f);
        for (int k = 0; k < 6; ++k) {
            Rng r(key.child("bush", k));
            float u = lerpf(a0 + .3f, a1 - .3f, (k + .5f) / 6), v = r.range(1.28f, 1.5f), size = r.range(.8f, 1.05f);
            plant(boxwood, r, {middle(i) + u, y + v, .03f}, size, size * .92f);
        }
        int panels = std::max(1, int(std::lround((a1 - a0) / 1.9f)));
        for (int k = 0; k < panels; ++k)
            railing(f.offset(a0 + (k + .5f) * (a1 - a0) / panels, 2.02f, .06f), (a1 - a0) / panels, .88f, iron, .125f);
        f.as(kit.parts.foundation).box({(a0 + a1) / 2, 2.02f, -.09f}, {a1 - a0 + .08f, .2f, .32f}, s.stone, .012f);
        for (float u : {a0, a1})
            if (std::abs(u) < half - .2f || i == (u > 0 ? units - 1 : 0))
                railing(f.offset(u, 1, .06f).local(Mat4::rotation_z(kHalfPi)), 1.96f, .88f, iron, .125f);
    }

    void cornice(Frame f, const Style& s, float half, float top) {
        float z = top - .82f, wide = 2 * half - .04f;
        // The taller street wall needs a back of its own above the shared parapet.
        f.as(kit.parts.wall).box({0, -.11f, (top + roof.ridge_z) / 2}, {2 * half, .17f, top - roof.ridge_z + .1f}, kit.mat.plaster);
        for (int i = 0; i < 3; ++i)
            f.box({(i - 1) * 2 * half / 3, -.1f, top + .025f}, {2 * half / 3 - .005f, .3f, .05f}, s.bay == Bay::Oriel ? s.stone : lead, .008f);
        if (s.bay == Bay::Oriel) { // corbelled limestone parapet with a stepped center
            f.box({0, .05f, z + .1f}, {wide, .16f, .15f}, s.stone, .01f);
            for (float u = -half + .2f; u < half - .1f; u += .3f) f.box({u, .04f, z - .04f}, {.12f, .13f, .13f}, s.stone, .008f);
            f.box({0, -.03f, top + .16f}, {1.9f, .24f, .4f}, s.stone, .012f);
            f.box({0, -.02f, top + .4f}, {2.1f, .34f, .09f}, s.stone, .015f);
            return;
        }
        // Pressed-metal cornice: frieze, dentils, modillions, crown
        f.box({0, .04f, z + .18f}, {wide, .1f, .42f}, s.cornice, .006f);
        f.box({0, .09f, z}, {wide, .12f, .05f}, s.cornice, .008f);
        f.box({0, .1f, z + .42f}, {wide, .22f, .06f}, s.cornice, .008f);
        for (float u = -half + .1f; u < half - .06f; u += .14f) f.box({u, .12f, z + .345f}, {.075f, .09f, .08f}, s.cornice);
        int n = int(w / .62f);
        for (int k = 0; k <= n; ++k) {
            float u = (float(k) / n - .5f) * (wide - .18f);
            f.box({u, .24f, z + .49f}, {.13f, .42f, .1f}, s.cornice, .02f);
            f.box({u, .15f, z + .4f}, {.12f, .2f, .12f}, s.cornice, .02f);
        }
        f.box({0, .27f, z + .57f}, {wide, .56f, .07f}, s.cornice, .01f);
        f.box({0, .3f, z + .64f}, {wide, .62f, .07f}, s.cornice, .02f);
        f.box({0, .33f, z + .715f}, {wide, .7f, .08f}, s.cornice, .025f);
        f.as(kit.parts.roof).box({0, .2f, z + .77f}, {wide, .92f, .03f}, lead, .005f);
    }

    void back(int i) {
        auto key = seed.child("garden front", i);
        auto f = kit.group("Garden facade", kit.parts.trim).offset(middle(i), -y, 0).local(Mat4::rotation_z(kPi));
        float half = w / 2, step = .3f;
        std::vector<Opening> open{door_at(-1.4f, step, {.width = 1.1f, .height = 2.15f, .leaf = DoorLeaf::Glazed, .casing = 0,
                                                       .header = Header::SoldierCourse, .stoop_drop = step, .material = style(i).door})};
        for (int k = 0; k < floors; ++k)
            for (float u : {-1.4f, 1.35f}) {
                if (!k && u < 0) continue;
                open.push_back(window_at(u, k ? ground + .8f + k * storey : 1.1f,
                                         {.width = glazed(k ? .9f : 1.5f), .height = k ? storey - 1.58f : 1.35f, .sash = k ? Sash::DoubleHung : Sash::Casement,
                                          .columns = k ? 2 : 1, .rows = k ? 1 : 2, .recess = .1f, .casing = 0, .header = Header::SoldierCourse}));
            }
        auto area = under_roof(WallSide::Rear, span(-middle(i) - half, -middle(i) + half, .06f, level() ? roof.ridge_z : deck + 9));
        for (auto& q : area.pieces)
            for (Vec2& v : q) v.x -= middle(i);
        facade(f, key, area, open, {rear, styles[0].skin.covering});
        lantern(f, -.55f, 2.15f);
        // Gas and electric service, with conduit rising to the second floor
        auto m = f.as(kit.parts.hvac);
        Id zinc = kit.mat.metal;
        m.box({2.42f, .09f, 1.35f}, {.3f, .17f, .5f}, zinc, .012f);
        m.rod({2.42f, .17f, 1.42f}, {2.42f, .24f, 1.42f}, .085f, zinc, 18);
        m.rod({2.42f, .05f, -.05f}, {2.42f, .05f, std::min(4.3f, deck - .3f)}, .022f, zinc);
        m.box({2.05f, .14f, .55f}, {.24f, .18f, .3f}, zinc, .03f);
        m.rod({2.05f, .14f, .4f}, {2.05f, .14f, -.05f}, .02f, zinc);
        if (level()) leader(f.offset(half - .1f, 0, 0), deck - .1f, lead);
        if (!context) return;
        // Flagged yard with bins
        paving(f, key, plot(-half + .1f, half - .1f, .04f, 2.35f), .07f, {.74f, .77f}, slate);
        for (int j = 0; j < 2; ++j) {
            Rng r(key.child("bin", j));
            float yaw = kPi + r.range(-.12f, .12f);
            Id shell = j ? navy : kit.mat.rubber;
            auto b = m.offset(.45f + .72f * j, .6f, .07f).local(Mat4::rotation_z(yaw));
            b.offset(0, 0, .06f).local(Mat4::scale({1, 1.1f, 1}) * Mat4::rotation_z(kPi / 4)).add(geom_ops::make_cylinder(.34f, .41f, .88f, 4, 1, shell, m.part));
            b.box({0, -.02f, .97f}, {.61f, .7f, .06f}, shell, .025f);
            b.rod({-.3f, .33f, .1f}, {.3f, .33f, .1f}, .1f, kit.mat.rubber, 16);
        }
    }

    void flank(WallSide side) {
        float s = side == WallSide::Right ? 1 : -1;
        auto key = seed.child("flank", int(side));
        auto f = kit.group("Party end wall", kit.parts.trim).offset(s * x, 0, 0).local(Mat4::rotation_z(-s * kHalfPi));
        std::vector<Opening> open;
        WindowSpec sash{.width = glazed(.9f), .height = 1.4f, .columns = 1, .rows = 1, .recess = .1f, .casing = 0, .header = Header::SoldierCourse};
        for (int k = 0; k < floors; ++k) {
            float z = ground + 1.05f + k * storey;
            open.push_back(window_at(s * -.9f, z, sash));
            if (!k) continue;
            auto bath = sash;
            bath.width = .7f;
            bath.height = 1.1f;
            open.push_back(window_at(s * 2.35f, z + .3f, bath));
        }
        facade(f, key, under_roof(side, span(-y, y, .06f, level() ? roof.ridge_z : 1000)), open, {rear, styles[0].skin.covering});
        for (int k = 1; k <= floors; ++k) // star anchors of the tie rods at the floor lines
            for (float u : {-.31f * p.depth, .055f * p.depth, .31f * p.depth}) {
                auto a = f.as(rail).offset(u, .012f, ground + k * storey - .15f);
                for (int j = 0; j < 5; ++j) a.local(Mat4::rotation_y(j * kTwoPi / 5)).box({0, .012f, .07f}, {.045f, .024f, .15f}, kit.mat.rust, .008f);
                a.rod({}, {0, .05f, 0}, .025f, kit.mat.rust, 6);
            }
        if (!context) return;
        mulch(f, plot(-y, y, .01f, .7f), .02f);
        for (int k = 0; k < 9; ++k) {
            Rng r(key.child("bush", k));
            float u = -y + (k + .5f) * p.depth / 9 + r.range(-.2f, .2f), size = r.range(.45f, .75f);
            if (r.chance(.8f)) plant(boxwood, r, f.xf.transform_point({u, .4f, 0}), size, size);
        }
    }

    void roofs() {
        auto site = kit.group("Roof", kit.parts.roof);
        auto surface = add_roof_envelope(kit, site, roof, seed.child("roof"));
        int coolers = plant_count(2);
        bool stacks = Rng(seed.child("stacks?")).chance(p.roof_chimney);
        std::vector<Rect2D> busy;
        for (int i = 0; i < units; ++i) {
            auto key = seed.child("roof plant", i);
            Rng r(key);
            float c = middle(i), jog = r.range(-.35f, .35f);
            // Everything here keeps to the depth that the row has.
            auto place = [&](size_t id, float u, float v, Vec2 size, float yaw = 0, float scale = 1) {
                v *= p.depth / 10;
                put(id, at(c + u, v, surface.z(c + u, v)) * Mat4::rotation_z(yaw) * Mat4::scale(scale));
                busy.push_back(Rect2D::at(c + u, v - size.y / 2, size.x, size.y));
            };
            if (level()) {
                place(skylight(), 1.35f, 1.7f + jog, {1.18f, 1.58f});
                if (i != 1) place(skylight(), -1.3f, -2.9f, {1.18f, 1.58f});
                place(roof_hatch(), -1.3f, 1.2f - jog, {1, 1.13f});
                place(exhaust_cap(), -1.9f, -1.1f, {.6f, .6f}, 0, .72f);
                for (int k = 0; k < coolers; ++k) {
                    float u = .6f + 1.1f * k, v = -1.75f - jog + r.range(-.1f, .1f), yaw = kHalfPi * k + r.range(-.05f, .05f);
                    for (float q : {-.3f, .3f})
                        site.as(kit.parts.hvac).box({c + u + q, v * p.depth / 10, surface.z(c + u, v) + .05f}, {.1f, 1.1f, .12f}, kit.mat.timber, .004f);
                    put(condenser(), at(c + u, v * p.depth / 10, surface.z(c + u, v) + .1f) * Mat4::rotation_z(yaw));
                    busy.push_back(Rect2D::at(c + u, v * p.depth / 10 - .55f, 1, 1.1f));
                }
            }
            place(vent_stack(), -.55f, -3.7f, {.4f, .4f});
            place(vent_stack(), 2.1f, .1f + jog, {.4f, .4f}, 0, .85f);
            if (!level()) continue;
            RoofSurface own = surface; // party parapets split a flat roof
            own.bounds.lo.x = std::max(own.bounds.lo.x, c - w / 2 + .3f);
            own.bounds.hi.x = std::min(own.bounds.hi.x, c + w / 2 - .3f);
            clutter(site, own, busy, .3f, key.child("clutter"));
        }
        if (!level()) clutter(site, surface, busy, .3f, seed.child("clutter"));
        // Party walls rise between the houses under clay copings and carry the shared stacks.
        auto party = kit.group("Party parapet", kit.parts.wall);
        for (int i = 1; i <= units; ++i) {
            float u = i * w - x, top = roof.ridge_z;
            if (level() && i < units) {
                party.box({u, 0, (deck + top) / 2}, {.38f, p.depth - .4f, top - deck}, rear, 0, -.2f);
                int n = int(p.depth / .6f);
                for (int k = 0; k < n; ++k)
                    party.box({u, ((k + .5f) / n - .5f) * (p.depth - .5f), top + .03f}, {.5f, (p.depth - .5f) / n - .006f, .07f}, kit.mat.clay, .012f,
                              .4f * std::sin(k * 7.f + i));
            }
            if (stacks)
                for (float v : {-.19f * p.depth, .275f * p.depth}) {
                    float inset = i == units ? .45f : 0, foot = surface.z(u - inset, v);
                    float high = level() ? 1.95f : surface.z(0, 0) - foot + .9f;
                    size_t id = component("Chimney stack " + std::to_string(mm(high)),
                                          [&](Frame f) { add_masonry_chimney(kit, f, seed.child("stack"), {1.2f, .72f}, high, 2); });
                    put(id, at(u - inset, v, foot) * Mat4::rotation_z(kHalfPi));
                }
        }
    }

    void street() {
        auto key = seed.child("street");
        auto f = kit.group("Sidewalk and curb", walk).offset(0, y, 0);
        const float reach = x + .55f;
        paving(f, key.child("walk"), plot(-reach, reach, 2.16f, 4.3f), .05f, {1.5f, 1.06f}, sidewalk, .22f);
        for (int i = 0; i < units; ++i) // flags from the walk to each stoop
            f.box({middle(i) + (i % 2 ? -1 : 1) * (w / 2 - 1.16f), 2.1f, -.03f}, {1.5f, .5f, .14f}, sidewalk, .008f);
        auto edge = f.lifted(.8f);
        int n = int(2 * reach / 1.8f);
        for (int i = 0; i < n; ++i)
            edge.box({((i + .5f) / n - .5f) * 2 * reach, 4.39f, -.09f}, {2 * reach / n - .008f, .16f, .3f}, mat_id(B::SierraGranite), .018f, .3f * std::sin(i * 9.f));
        edge.add(make_grid(int(reach * 8), 18, mat_id(B::AsphaltWeathered), walk, [&](float u, float v, SurfaceAttrs& a) {
            Vec3 q{reach * (2 * u - 1), 4.46f + 2.3f * v, -.1f - .08f * smoothstep(.94f, 1, v)};
            a.color_jitter = clampf(fbm(kit.phase + q * 1.3f, 4) - .7f * std::exp(-9 * v), -1, 1);
            return q;
        }));
        // The carriageway sits a curb height below the walk.
        add_flatten_cutout(asset, plot(-reach, reach, y + 4.45f, y + 6.79f), -.14f, 0, 1);
    }

    Id rear = 0;
    const Id navy = enamel_paint(kit.materials, "navy_enamel", {.022f, .036f, .068f}, .06f, .36f);

    bool build() {
        auto& m = kit.materials;
        // Lintels, copings and splash stones of the shared assemblies follow the limestone dressings.
        Id limestone = m.finish(B::WeatheredConcrete, "indiana_limestone", {.43f, .385f, .3f}, .47f, .78f);
        Id brownstone = m.finish(B::WeatheredConcrete, "portland_brownstone", {.17f, .098f, .069f}, .24f, .82f);
        m.tune(kit.mat.concrete, [&](PhysicalMaterial& c) { c.reflectance = m.get(limestone).reflectance; });
        Id ivory = kit.mat.trim, bronze = enamel_paint(m, "bronze_green_joinery", {.032f, .047f, .037f}, .08f, .46f);
        Id oxblood = enamel_paint(m, "oxblood_enamel", {.09f, .014f, .013f}, .2f, .36f);
        Id verdigris = enamel_paint(m, "verdigris_cornice", {.115f, .175f, .145f}, .2f, .62f);
        // Each house has its own clay until the caller names one wall material for the row.
        bool authored = !p.has("wall_material");
        Covering covering = authored ? Covering::Brick : covering_of(p.wall_material);
        auto clay = [&](const char* name) { return Skin{authored ? m.named(name, p.wall_tint) : kit.mat.wall, covering}; };
        rear = clay("common_brick").material;
        styles = {{bronze, oxblood, limestone, verdigris, {kit.mat.wall, covering}, Bay::CantedLow, .975f},
                  {ivory, bronze, limestone, limestone, clay("buff_iron_spot_brick"), Bay::Oriel, .825f},
                  {ivory, navy, brownstone, ivory, clay("plum_brick"), Bay::CantedFull, 1.125f}};

        Rect2D footprint{{-x, -y}, {x, y}};
        add_foundation_skirt(kit, footprint, .1f, .9f, .02f);
        auto f = kit.group("Floor plates", kit.parts.interior);
        for (int k = 0; k < floors; ++k) f.box({0, 0, ground + k * storey - .2f}, {p.width - .5f, p.depth - .5f, .2f}, kit.mat.board);
        for (int i = 0; i < units; ++i) {
            front(i);
            back(i);
        }
        flank(WallSide::Left);
        flank(WallSide::Right);
        roofs();
        // Level ground reaches past every apron, and the carriageway is then cut into it.
        add_flatten_cutout(asset, context ? plot(-x - 1.6f, x + 1.6f, -y - 3.8f, y + 4.4f) : plot(-x, x, -y, y), 0, 0, 2.5f);
        if (context) {
            street();
            // The garden side feathers into the terrain. The street side ends at its own curb.
            add_feathered_apron(kit, plot(-x, x, -y - 2.3f, y - 1.5f), {.cover = ApronCover::Turf, .margin = 1.3f, .cell = .15f, .grass = .1f});
        }
        return close(950 * p.width * p.depth * floors, 5.2f, 34);
    }
};

bool generate(Seed seed, const AssetParams& in, const EnvState& env, AssetGeometry& out) {
    out = {};
    out.asset_name = "brick_townhouse_row";
    out.category = "building.residential";
    MaterialKit m(out);
    m.finish(B::WeatheredRedBrick, "pressed_red_brick", {.205f, .068f, .042f}, .25f, .8f);
    m.finish(B::WeatheredRedBrick, "buff_iron_spot_brick", {.31f, .215f, .13f}, .37f, .8f);
    m.finish(B::WeatheredRedBrick, "plum_brick", {.125f, .054f, .042f}, .18f, .78f);
    m.finish(B::WeatheredRedBrick, "common_brick", {.205f, .105f, .07f}, .27f, .86f);
    enamel_paint(m, "ivory_joinery", {.49f, .455f, .38f}, .54f, .52f);
    auto p = StructureParams::from_asset_params(
        in, {.width = 18, .depth = 10, .stories = 3, .eave_height = 10.275f, .ridge_height = 10.8f, .roof_type = RoofType::Parapet, .foundation_height = .9f,
             .wall_material = "pressed_red_brick", .roof_material = "membrane", .trim_material = "ivory_joinery", .roof_hvac = 1, .roof_chimney = 1},
        {.width = {5.4f, 90}, .depth = {7, 24}, .stories = {1, 6}, .eave_height = {3.6f, 24}});
    if (p.width < 9) p.native_door = 1.16f / p.width; // a single house has its stoop at one side
    return Townhouses(out, p, seed, env).build();
}
} // namespace

SIERRA_DEFINE_ASSET("brick_townhouse_row", "building.residential",
                    "Attached brick rowhouses with stoops, bay windows, limestone dressings and serviced flat roofs", generate)
