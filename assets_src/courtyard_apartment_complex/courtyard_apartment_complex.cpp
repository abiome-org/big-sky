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

struct Courtyard {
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

    // Multi-order ornamental tree: recursive limbs that carry leafy sprays.
    void tree(Seed key, Vec3 root, float high, Id bark, const Bush& spray, float leafy) {
        TubeGraph g;
        std::vector<std::pair<Vec3, float>> tips;
        Rng r(key);
        auto grow = [&](auto&& self, int parent, Vec3 q, Vec3 dir, float len, float rad, int order) -> void {
            for (int i = 0; i < 4; ++i) {
                Vec3 bend = r.unit_sphere() * (.13f + .05f * order);
                dir = normalize(dir + bend + Z * (order ? .05f : .12f));
                q += dir * (len / 4);
                float thick = rad * (1 - .11f * (i + 1));
                parent = g.add_node({q, thick, parent, bark, green, uint8_t(order), 1, 0});
                if (order >= 2 || (order == 1 && i > 1)) tips.push_back({q, .85f + .2f * order});
                if (order >= 3 || i <= (order ? 0 : 1)) continue;
                for (int k = 0; k < (order ? 1 : 2); ++k) {
                    Vec3 out = r.unit_sphere();
                    out.z = std::abs(out.z) * .5f;
                    float reach = len * r.range(.5f, .72f);
                    self(self, parent, q, normalize(dir * .55f + out), reach, thick * .6f, order + 1);
                }
            }
        };
        int foot = g.add_node({root - Z * .25f, high * .019f, -1, bark, green, 0, 1, .4f});
        foot = g.add_node({root + Z * .05f, high * .0165f, foot, bark, green, 0, 1, .25f});
        grow(grow, foot, root + Z * .05f, Z, high * .56f, high * .0155f, 0);
        kit.group("Tree limbs", green).lifted(1).add(geom_ops::mesh_tube_graph(
            g, {.radial_segments_base = 10, .radial_segments_min = 4, .subdivisions_per_segment = 1, .root_flare_height = .3f}, key.child("bark")));
        for (auto& [q, k] : tips) {
            if (!r.chance(leafy)) continue;
            float yaw = r.uniform() * kTwoPi, tip = r.range(-.7f, .7f), s = high * .1f * k * r.range(.75f, 1.2f), t = r.range(.78f, 1.22f);
            int variant = r.range_int(0, 2);
            put(shrub(spray, variant), Mat4::translation(q) * Mat4::rotation_z(yaw) * Mat4::rotation_x(tip) * at(0, 0, -.4f * s) *
                                           Mat4::scale({s * 1.25f, s * 1.25f, s * .85f}), Vec3(t));
        }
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

    // Clad one roof slope given by its rim. `outward` points downhill, and `rise` is per metre of run. Whole barrel tiles
    // are instances, because the shared covering would store every one of several thousand separately.
    void slope(Frame f, Seed key, const std::vector<Vec3>& rim, Vec3 outward, float rise) {
        constexpr Vec2 cell{.22f, .36f};
        const Id clay = kit.mat.roof;
        Vec3 along = cross(Z, outward), up = normalize(Z * rise - outward);
        std::vector<Vec2> q;
        for (Vec3 v : rim) q.push_back({dot(v - rim[0], along), dot(v - rim[0], up)});
        sort_polygon_ccw(q);
        Vec2 lo = WallArea{{q}, {}}.bounds().lo, hi = WallArea{{q}, {}}.bounds().hi;
        for (Vec2& v : q) v = v - lo;
        auto surface = f.as(kit.parts.roof).slope(rim[0], outward, rise).offset(lo.x, lo.y, 0);
        const WallArea whole{{q}, {}};
        if (covering != Covering::BarrelTile) return add_cladding(kit, surface, whole, key, covering, clay);
        size_t tile[3];
        for (int k = 0; k < 3; ++k)
            tile[k] = component("Mission tile " + std::to_string(k), [&](Frame g) {
                add_cladding(kit, g.as(kit.parts.roof), WallArea::rectangle({{}, cell}), seed.child("tile", k), covering, clay);
            });
        WallArea cut;
        for (int j = 0; j * cell.y < hi.y - lo.y; ++j)
            for (int i = 0; i * cell.x < hi.x - lo.x; ++i) {
                Vec2 corner{i * cell.x, j * cell.y};
                auto pieces = whole.cut(rect_polygon({corner, corner + cell}));
                float area = 0;
                for (auto& piece : pieces) area += polygon_area(piece);
                if (area < .999f * cell.x * cell.y) {
                    cut.pieces.insert(cut.pieces.end(), pieces.begin(), pieces.end());
                    continue;
                }
                Rng r(key.child("tile", j).child(i));
                float t = r.range(.72f, 1.22f) * (1 + .2f * gradient_noise(kit.phase + surface.xf.transform_point({corner.x, corner.y, 0}) * .7f));
                float green = r.range(.94f, 1.05f), blue = r.range(.9f, 1.06f);
                put(tile[r.range_int(0, 2)], surface.xf * at(corner.x, corner.y, 0), {t, t * green, t * blue}, .5f * kit.wear);
            }
        // The slope's own corners keep the clipped tiles on the same grid.
        cut.pieces.push_back({{0, 0}, {1e-3f, 0}, {0, 1e-3f}});
        add_cladding(kit, surface, cut, key, covering, clay);
    }
    // Ridge and hip barrels bedded in mortar
    void barrels(Frame f, Vec3 a, Vec3 b) {
        size_t cap = component("Ridge barrel", [&](Frame g) {
            for (bool butt : {false, true}) {
                auto shell = make_grid(9, 1, kit.mat.roof, kit.parts.roof, [&](float u, float v) {
                    float t = kPi * (butt ? 1 - u : u), r = butt ? (v > 0 ? .118f : .1f) : (v > 0 ? .098f : .118f);
                    return Vec3{butt ? -.22f : (v - .5f) * .44f, -r * std::cos(t), r * std::sin(t) - (butt || v == 0 ? .018f : .03f)};
                });
                g.as(kit.parts.roof).add(shell, butt ? -.6f : 0);
            }
        });
        Vec3 dir = normalize(b - a), side = normalize(cross(Z, dir));
        int n = std::max(1, int(length(b - a) / .37f));
        for (int i = 0; i < n; ++i) {
            Rng r(seed.child("barrel", mm(a.x * 7 + a.y * 3 + 900)).child(i + mm(b.x + 90)));
            float t = r.range(.7f, 1.2f), roll = r.range(-.03f, .03f);
            put(cap, f.xf * Mat4::from_basis(dir, side, cross(dir, side), lerp(a, b, (i + .5f) / n) + Z * .085f) * Mat4::rotation_x(roll),
                {t, t * .97f, t * .95f}, .4f * kit.wear);
        }
        f.beam(a + Z * .045f, b + Z * .045f, .15f, .09f, kit.mat.mortar);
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
        dress_facade(kit, {.sheltered = true, .front = y, .keep_clear = {plot(-ix, ix, iy, y + 3)}, .plain_front = false});
        if (!kit.finish(mass, {.compute_height = false, .ao_samples = 24, .ao_radius = 1.1f})) return false;
        asset = AssetGeometry(asset); // a copy sheds the growth slack of every buffer
        return true;
    }

    static constexpr float kBar = 6.4f, kDeep = 1.5f, kOver = .6f; // building depth, gallery width, eave overhang
    const float x = p.width / 2, y = p.depth / 2, ground = p.foundation_height, eave = p.eave_height;
    const int floors = p.has("stories") || !p.has("eave_height") ? std::max(1, int(std::lround(p.stories)))
                                                                 : std::max(1, int(std::lround((eave - ground) / 2.775f)));
    const float storey = (eave - ground) / floors;
    const float ix = x - kBar, iy = -y + kBar, gx = ix - kDeep, gy = iy + kDeep; // courtyard faces of the walls and of the galleries
    // Three bars share one ridge height. Their roofs reach over the galleries, with the inner wall line set for equal overhangs.
    const float bar_span = x - gx - .4f, ridge_x = x - bar_span / 2, ridge_y = -y + bar_span / 2;
    const RoofType type = p.roof_type;
    const float rise = type == RoofType::Flat ? 0 : p.has("roof_pitch_deg") && !p.has("ridge_height")
                                                  ? std::tan(deg_to_rad(p.roof_pitch_deg)) * bar_span / 2 : p.ridge_height - eave;
    const bool hipped = type == RoofType::Hip;
    const float pitch = level() ? 0 : rise / (bar_span / 2), drip = level() ? eave - .06f : eave - kOver * pitch; // eave edge
    const Covering covering = p.has("roof_material") ? covering_of(p.roof_material) : level() ? Covering::Membrane : Covering::BarrelTile;

    const PartId walk = asset.register_part("Paving", "ground.sidewalk"), rail = asset.register_part("Railings", "building.railing");
    const PartId green = asset.register_part("Shrubs and trees", "vegetation.shrub");
    const Skin stucco{kit.mat.wall, p.has("wall_material") ? covering_of(p.wall_material) : Covering::Smooth};
    const Skin dado{kit.materials.named("ochre_dado", p.wall_tint), Covering::Smooth};
    const Id timber = kit.mat.trim, iron = enamel_paint(kit.materials, "black_enamel_iron", {.021f, .021f, .022f}, .035f, .44f);
    const Id enamel = kit.materials.finish(B::StandingSeamSteel, "condenser_enamel", {.42f, .405f, .35f}, .46f, .5f);
    const Id azure = enamel_paint(kit.materials, "azure_door", {.035f, .105f, .135f}, .16f, .42f);
    const Id glazed = enamel_paint(kit.materials, "glazed_blue_tile", {.03f, .085f, .17f}, .14f, .22f);
    const Id stone = kit.materials.finish(B::WeatheredConcrete, "cast_stone", {.37f, .325f, .25f}, .41f, .8f);
    const Id saltillo = kit.materials.finish(B::WeatheredRedBrick, "saltillo_paver", {.255f, .125f, .072f}, .34f, .74f);
    const Id topping = kit.materials.finish(B::WeatheredConcrete, "gallery_topping", {.28f, .25f, .205f}, .31f, .8f);
    const Id bark = kit.materials.finish(B::PonderosaBarkOuter, "olive_bark", {.15f, .125f, .095f}, .26f, .9f);
    const Bush myrtle{"Dwarf myrtle ", foliage("myrtle_leaf", {.034f, .064f, .021f}, .47f, {.028f, .056f, .012f}), .05f, 2600, .66f};
    const Bush lantana{"Lantana ", foliage("lantana_leaf", {.062f, .088f, .03f}, .5f, {.05f, .08f, .02f}), .055f, 1900, .5f};
    const Bush olive{"Olive spray ", foliage("olive_leaf", {.075f, .092f, .052f}, .46f, {.04f, .06f, .022f}), .085f, 620, .15f};

    Courtyard(AssetGeometry& out, const StructureParams& params, Seed s, const EnvState& e)
        : asset(out), p(params), kit(out, params, s, e), seed(s), env(e) {}

    bool level() const { return p.roof_type == RoofType::Flat || p.roof_type == RoofType::Parapet; }
    float floor_z(int k) const { return ground + (k ? k * storey + .175f : 0); } // the street floor is taller
    float ceiling(int k) const { return k + 1 < floors ? floor_z(k + 1) : drip; }
    Frame side(const char* name, float px, float py, float turn) { return kit.group(name, kit.parts.trim).offset(px, py, 0).local(Mat4::rotation_z(turn)); }
    WindowSpec casement(float width, float height) const {
        return {.width = width * clampf(std::sqrt(p.window_ratio / .18f), .6f, 1.2f), .height = height, .sash = width > .7f ? Sash::Casement : Sash::Fixed,
                .columns = 1, .rows = 2, .recess = .13f, .casing = 0, .header = Header::None};
    }

    // Windows on a street or garden wall, over a painted dado
    void exterior(Frame f, Seed key, float half, int bays, bool street) {
        std::vector<Opening> open;
        for (int k = 0; k < floors; ++k)
            for (int i = 0; i < bays; ++i) {
                float u = (i + .5f - .5f * bays) * 2 * (half - .5f) / bays, z = floor_z(k), top = std::min(2.15f, ceiling(k) - z - .2f);
                bool bath = !street && i % 3 == 1, juliet = street && k;
                float sill = bath ? 1.4f : juliet ? .1f : .85f;
                auto s = casement(bath ? .6f : street ? 1.6f : 1.2f, top - sill);
                open.push_back(window_at(u, z + sill, s));
                f.box({u, .02f, z + top + .08f}, {s.width + .3f, .08f, .16f}, timber, .01f);
                if (!juliet) continue;
                railing(f.offset(u, .28f, z + .06f), s.width + .3f, .95f, iron);
                f.box({u, .15f, z}, {s.width + .4f, .34f, .12f}, stone, .02f);
                for (float e : {-1.f, 1.f}) {
                    railing(f.offset(u + e * (s.width / 2 + .15f), .14f, z + .06f).local(Mat4::rotation_z(kHalfPi)), .28f, .95f, iron);
                    f.box({u + e * s.width / 2, .1f, z - .15f}, {.12f, .2f, .22f}, stone, .03f);
                }
            }
        facade(f, key, WallArea::rectangle(span(-half, half, .75f, eave - .02f)), open, stucco);
        facade(f.offset(0, .025f, 0), key.child("dado"), WallArea::rectangle(span(-half, half, -.4f, .75f)), {}, dado);
        f.box({0, .03f, .765f}, {2 * half, .07f, .045f}, stone, .008f);
        for (int k = 1; k < floors; ++k) f.box({0, .02f, floor_z(k) - .08f}, {2 * half, .05f, .09f}, stucco.material, .012f, .15f);
    }

    // Unit doors and windows in the shade of the gallery
    void arcade(Frame f, Seed key, float half, int units) {
        for (int k = 0; k < floors; ++k) {
            auto g = f.under(k + 1 < floors ? .25f : .35f).offset(0, 0, floor_z(k));
            float high = ceiling(k) - floor_z(k), top = std::min(2.18f, high - .2f);
            std::vector<Opening> open;
            for (int i = 0; i < units; ++i) {
                float c = (i + .5f - .5f * units) * 2 * half / units, flip = i % 2 ? -1 : 1, door = c - flip * .95f, light = c + flip * .75f;
                open.push_back(door_at(door, .02f, {.width = 1, .height = top - .02f, .leaf = k ? DoorLeaf::Glazed : DoorLeaf::Paneled, .casing = .07f,
                                                    .hinge_left = flip > 0, .material = i % 2 ? timber : azure}));
                open.push_back(window_at(light, .85f, casement(1.4f, top - .85f)));
                lantern(g, door + .72f, 1.9f);
                Rng r(key.child("pot", i + 40 * k));
                if (!r.chance(.7f)) continue;
                float u = light + r.range(-.3f, .3f), size = r.range(.35f, .55f);
                Id pot = r.chance(.5f) ? kit.mat.clay : glazed;
                g.as(rail).offset(u, .28f, 0).add(geom_ops::make_cylinder(.11f, .16f, .28f, 16, 1, pot, rail));
                const Bush& filling = r.chance(.5f) ? lantana : myrtle;
                plant(filling, r, g.xf.transform_point({u, .28f, .25f}), size, size * 1.2f);
            }
            facade(g, key.child("floor", k), WallArea::rectangle(span(-half, half, 0, high)), open, stucco);
            for (float a = -half, b; a < half; a = b + 1) { // tiled skirting between the thresholds
                b = half;
                for (auto& o : open)
                    if (float u = -o.rect.hi.x; o.kind == Kind::Door && u > a) b = std::min(b, u);
                g.box({(a + b) / 2, .01f, .06f}, {b - a, .03f, .12f}, glazed);
            }
        }
    }

    // Gallery along local X at the wall. The guard stays open over the `gaps` where stairs arrive or leave.
    void gallery(Frame f, float a, float b, const std::vector<std::vector<Vec2>>& gaps) {
        const float len = b - a, c = (a + b) / 2, top = drip;
        auto s = f.as(kit.parts.stairs).lifted(1), wood = f.as(kit.parts.trim);
        s.under(.3f).box({c, kDeep / 2, ground - .13f}, {len, kDeep, .3f}, topping, .01f);
        wood.under(.5f).box({c, kDeep - .08f, top - .16f}, {len, .15f, .24f}, timber, .012f);
        wood.under(.12f).box({c, kDeep / 2 + .08f, top - .02f}, {len + .02f, kDeep + .24f, .03f}, timber);
        const int posts = std::max(1, int(std::lround(len / 2.75f)));
        auto post = [&](int i) { return a + .17f + i * (len - .34f) / posts; };
        for (int k = 1; k < floors; ++k) {
            float z = floor_z(k), over = ceiling(k);
            s.under(.5f).box({c, kDeep / 2, z - .07f}, {len, kDeep, .14f}, topping, .008f);
            wood.under(.5f).box({c, kDeep - .1f, z - .27f}, {len, .16f, .26f}, timber, .012f);
            int joists = int(len / .5f);
            for (int i = 0; i <= joists; ++i) wood.under(.12f).box({a + .06f + i * (len - .12f) / joists, kDeep / 2, z - .2f}, {.07f, kDeep + .22f, .12f}, timber);
            for (int i = 0; i <= posts; ++i) {
                float head = over - (k + 1 < floors ? .4f : .28f);
                wood.box({post(i), kDeep - .08f, (z + head) / 2}, {.13f, .13f, head - z}, timber, .012f);
                for (float e : {-1.f, 1.f}) // knee braces
                    if (i + e >= 0 && i + e <= posts) wood.beam({post(i), kDeep - .08f, head - .44f}, {post(i) + e * .42f, kDeep - .08f, head}, .08f, .09f, timber);
            }
            for (int i = 0; i < posts; ++i) { // guard panels between the posts
                float u = post(i) + .07f, end = post(i + 1) - .07f;
                for (Vec2 gap : gaps.empty() ? std::vector<Vec2>{} : gaps[k]) {
                    if (gap.y <= u || gap.x >= end) continue;
                    if (gap.x - u > .12f) railing(f.offset((u + gap.x) / 2, kDeep - .07f, z), gap.x - u, 1.05f, iron);
                    u = gap.y;
                }
                if (end - u > .12f) railing(f.offset((u + end) / 2, kDeep - .07f, z), end - u, 1.05f, iron);
            }
        }
        const float pier = (floors > 1 ? floor_z(1) : top) - .42f; // stucco piers carry the street floor
        for (int i = 0; i <= posts; ++i) {
            f.as(kit.parts.wall).box({post(i), kDeep - .1f, (pier + .12f) / 2}, {.34f, .34f, pier - .08f}, stucco.material, .02f);
            f.as(kit.parts.wall).box({post(i), kDeep - .1f, .32f}, {.42f, .42f, .36f}, dado.material, .02f);
            wood.box({post(i), kDeep - .1f, pier}, {.44f, .4f, .1f}, stone, .02f);
        }
    }

    // Straight flight in the court, up to gallery `k`
    static constexpr float kTread = .275f, kWide = 1.05f;
    int risers() const { return std::max(8, int(std::lround((floor_z(1) - ground) / .174f))); }
    void stair(float s, int k) {
        const int n = risers();
        const float low = floor_z(k - 1), high = floor_z(k), step = (high - low) / n, run = (n - 1) * kTread;
        auto f = kit.group("Courtyard stair", kit.parts.stairs).lifted(.8f).offset(s * (gx - kWide / 2 - .02f), gy + 1.55f, 0);
        auto w = f.as(kit.parts.wall);
        f.box({0, -.62f, high - .08f}, {kWide, 1.22f, .16f}, topping, .01f);
        for (int i = 1; i < n; ++i) {
            float z = high - i * step, v = (i - .5f) * kTread;
            f.box({0, v, z - .035f}, {kWide, kTread + .035f, .07f}, saltillo, .008f, .15f * std::sin(i * 3.f));
            w.box({0, v + kTread / 2 - .012f, z - .1f}, {kWide - .06f, .02f, .12f}, i % 2 ? glazed : stucco.material);
        }
        // Stucco stringers follow the flight down, to the ground under the first one.
        const float h0 = high + .06f, h1 = low + step + .1f, b0 = k > 1 ? h0 - .5f : -.2f, b1 = k > 1 ? low - .16f : -.2f;
        for (float e : {-1.f, 1.f}) {
            float a = e * (kWide / 2 + .045f) - .045f, b = a + .09f;
            w.poly({{a, 0, h0}, {a, run, h1}, {a, run, b1}, {a, 0, b0}}, stucco.material);
            w.poly({{b, 0, b0}, {b, run, b1}, {b, run, h1}, {b, 0, h0}}, stucco.material);
            w.poly({{b, 0, h0}, {b, run, h1}, {a, run, h1}, {a, 0, h0}}, stucco.material);
            w.poly({{b, run, h1}, {b, run, b1}, {a, run, b1}, {a, run, h1}}, stucco.material);
            raked_rail(f, {(a + b) / 2, .02f, h0}, {(a + b) / 2, run - .05f, h1}, .92f, iron);
        }
        if (k == 1) w.box({0, -1.18f, high / 2 - .15f}, {kWide + .16f, .14f, high}, stucco.material);
        else { // an upper flight starts from a landing beside the gallery
            f.box({0, run + .6f, low - .08f}, {kWide, 1.2f, .16f}, topping, .01f);
            railing(f.offset(0, run + 1.17f, low), kWide, 1.05f, iron);
            railing(f.offset(-s * (kWide / 2 + .03f), run + .6f, low).local(Mat4::rotation_z(kHalfPi)), 1.2f, 1.05f, iron);
        }
        railing(f.offset(0, -1.2f, high), kWide, 1.05f, iron);
        railing(f.offset(-s * (kWide / 2 + .03f), -.62f, high).local(Mat4::rotation_z(kHalfPi)), 1.2f, 1.05f, iron);
    }

    void roofs() {
        auto f = kit.group("Roof", kit.parts.roof);
        auto key = seed.child("roof");
        // One bar per side of the court, each with its ridge along local X
        struct Wing {
            Mat4 seat;
            float length;
        };
        const Wing wings[]{{at(ridge_x, 0, 0) * Mat4::rotation_z(kHalfPi), 2 * y},
                           {at(-ridge_x, 0, 0) * Mat4::rotation_z(-kHalfPi), 2 * y},
                           {at(0, ridge_y, 0), level() ? 2 * (gx + .4f) : 2 * (ridge_x - kOver)}}; // verges end on the other ridges
        if (hipped) mitered_roof(f, key);
        for (int i = 0; i < 3; ++i) {
            auto site = f.local(wings[i].seat);
            RoofSurface top;
            if (hipped) {
                // Height above the nearest eave of the U
                auto z = [=, this, seat = wings[i].seat](float u, float v) {
                    Vec3 q = seat.transform_point({u, v, 0});
                    float out = std::min(x + kOver - std::abs(q.x), y + kOver - std::abs(q.y));
                    float in = std::max(std::abs(q.x) - (gx - .2f), gy + .2f - q.y);
                    return drip + pitch * std::min(out, in) + .06f;
                };
                auto n = [z](float u, float v) { return normalize(Vec3{z(u - .01f, v) - z(u + .01f, v), z(u, v - .01f) - z(u, v + .01f), .02f}); };
                float half = i < 2 ? y : gx;
                top = {z, n, {{-half, -bar_span / 2}, {half, bar_span / 2}}};
            } else {
                RoofSpec spec = RoofSpec::from(p);
                spec.width = wings[i].length;
                spec.depth = bar_span;
                spec.ridge_z = eave + rise;
                spec.overhang = spec.rake = kOver;
                spec.gutter = Gutter::None;
                spec.fascia = level() ? .16f : 0;
                spec.downspouts = false;
                spec.covering = covering;
                top = add_roof_envelope(kit, site, spec, key.child("wing", i));
                for (auto s : kWallSides) // gable ends and parapets
                    facade(wall_frame(site, spec, s).local(kWall), key.child("top", 4 * i + int(s)), roof_wall_area(spec, s, eave - .03f), {}, stucco);
            }
            std::vector<Rect2D> busy;
            for (int k = 0; k < 4; ++k) { // plumbing and dryer terminations on the garden slopes
                Rng r(key.child("vent", 4 * i + k));
                float u = ((k + .5f) / 4 - .5f) * .8f * wings[i].length, v = -bar_span / 2 + r.range(.6f, 2.3f);
                put(vent_stack(), site.xf * at(u, v, top.z(u, v) - .02f) * Mat4::scale(.9f));
                busy.push_back(Rect2D::at(u, v - .2f, .4f, .4f));
            }
            clutter(site, top, busy, .3f, seed.child("clutter", i));
        }
    }

    // Hipped U: outer and court slopes meet over the middle of each bar.
    void mitered_roof(Frame f, Seed key) {
        const float ox = x + kOver, oy = y + kOver, ex = gx - .2f, ey = gy + .2f, top = eave + rise, fy = oy - (ox - ridge_x);
        for (float s : {-1.f, 1.f}) {
            Vec3 a{s * ox, oy, drip}, c{s * ox, -oy, drip}, e{s * ex, oy, drip}, v{s * ex, ey, drip}, front{s * ridge_x, fy, top}, rear{s * ridge_x, ridge_y, top};
            slope(f, key.child("outer", s > 0), {a, c, rear, front}, X * s, pitch);
            slope(f, key.child("inner", s > 0), {e, v, rear, front}, X * -s, pitch);
            slope(f, key.child("hip", s > 0), {a, e, front}, Y, pitch);
            for (auto [q, r] : {std::pair{a, front}, {e, front}, {front, rear}, {c, rear}}) barrels(f, q, r);
            f.beam(v + Z * .03f, rear + Z * .03f, .34f, .006f, kit.mat.flashing); // valley
        }
        slope(f, key.child("back"), {{-ox, -oy, drip}, {ox, -oy, drip}, {ridge_x, ridge_y, top}, {-ridge_x, ridge_y, top}}, -Y, pitch);
        slope(f, key.child("court"), {{-ex, ey, drip}, {ex, ey, drip}, {ridge_x, ridge_y, top}, {-ridge_x, ridge_y, top}}, Y, pitch);
        barrels(f, {-ridge_x, ridge_y, top}, {ridge_x, ridge_y, top});
        // Boarded eaves over exposed rafter tails
        auto eaves = [&](float px, float py, float turn, float run, float reach) {
            auto t = f.as(kit.parts.trim).local(at(px, py, drip) * Mat4::rotation_z(turn));
            t.under(.12f).box({0, -reach / 2, -.06f}, {run, reach, .025f}, timber);
            t.box({0, -.015f, -.035f}, {run, .03f, .1f}, timber, .004f);
            int n = reach > .3f ? int(run / .61f) : -1;
            for (int i = 0; i <= n; ++i)
                t.under(.3f).box({(float(i) / n - .5f) * (run - .2f), -reach / 2 - .02f, -.14f}, {.09f, reach - .06f, .14f}, timber, .01f);
        };
        for (float s : {-1.f, 1.f}) {
            eaves(s * ox, 0, -s * kHalfPi, 2 * oy, kOver);
            eaves(s * (ox + ex) / 2, oy, 0, ox - ex, kOver);
            eaves(s * ex, (oy + ey) / 2, s * kHalfPi, oy - ey, .2f);
        }
        for (float s : {-1.f, 1.f}) { // street leaders
            auto spout = f.offset(s * (ix + .3f), y, 0);
            leader(spout, drip - .6f, kit.mat.flashing);
            spout.as(kit.parts.drainage).beam({0, kOver - .05f, drip - .08f}, {0, .11f, drip - .5f}, .08f, .06f, kit.mat.flashing);
        }
        eaves(0, -oy, kPi, 2 * ox, kOver);
        eaves(0, ey, 0, 2 * ex, .2f);
    }

    void planter(Frame f, Seed key, const Rect2D& r) {
        constexpr float high = .48f;
        for (auto& e : {Rect2D{r.lo, {r.hi.x, r.lo.y + .2f}}, Rect2D{{r.lo.x, r.hi.y - .2f}, r.hi}, Rect2D{{r.lo.x, r.lo.y + .2f}, {r.lo.x + .2f, r.hi.y - .2f}},
                        Rect2D{{r.hi.x - .2f, r.lo.y + .2f}, {r.hi.x, r.hi.y - .2f}}}) {
            Vec2 c = e.center(), size = e.size();
            f.as(kit.parts.wall).box({c.x, c.y, high / 2 - .15f}, {size.x, size.y, high + .3f}, stucco.material, .015f);
            f.box({c.x, c.y, high + .03f}, {size.x + .06f, size.y + .06f, .06f}, saltillo, .012f);
        }
        mulch(f, {r.lo + Vec2{.19f, .19f}, r.hi - Vec2{.19f, .19f}}, high - .08f);
        int n = int(r.size().x * r.size().y * 2.6f);
        for (int i = 0; i < n; ++i) {
            Rng q(key.child("fill", i));
            float u = q.range(r.lo.x + .38f, r.hi.x - .38f), v = r.lo.y + .4f + (i + q.uniform()) / n * (r.size().y - .8f), size = q.range(.38f, .62f);
            plant(q.chance(.55f) ? lantana : myrtle, q, {u, v, high - .08f}, size, size * .9f);
        }
    }

    void fountain(Frame w) {
        const Id water = mat_id(B::ShallowWater);
        auto ring = [&](float z, float inner, float outer, float high, Id id) { w.offset(0, 0, z).add(geom_ops::make_hollow_cylinder(inner, outer, high, 40, 1, id, w.part)); };
        auto drum = [&](float z, float r0, float r1, float high, Id id) { w.offset(0, 0, z).add(geom_ops::make_cylinder(r0, r1, high, 32, 1, id, w.part)); };
        ring(0, .98f, 1.2f, .5f, glazed);
        ring(.49f, .94f, 1.27f, .07f, stone);
        drum(0, .98f, .98f, .16f, glazed);
        drum(.36f, .98f, .98f, .02f, water);
        drum(0, .2f, .13f, .95f, stone);
        drum(.9f, .14f, .52f, .16f, stone);
        drum(1.045f, .46f, .46f, .02f, water);
        drum(1, .07f, .05f, .34f, stone);
        drum(1.32f, .05f, .2f, .07f, stone);
    }

    void court(float street) {
        auto key = seed.child("garden");
        auto f = kit.group("Courtyard", walk);
        const float cy = (gy + y) / 2 + .3f, open = 2.05f, foot = gy + 1.55f + (risers() - 1) * kTread;
        auto pave = [&](const char* name, int i, const Rect2D& r) { paving(f, key.child(name, i), r, .09f, {.45f, .45f}, saltillo, .14f, .016f); };
        // Saltillo walk, widened to a square around the fountain
        pave("south", 0, plot(-1.1f, 1.1f, gy + .02f, cy - open));
        pave("round", 0, plot(-open, open, cy - open, cy + open));
        pave("north", 0, plot(-1.1f, 1.1f, cy + open, street));
        fountain(f.as(kit.parts.wall).lifted(1).offset(0, cy, 0));
        const float edge = gx - 1.4f;
        for (float s : {-1.f, 1.f}) {
            pave("link", s > 0, plot(s * open, s * gx, foot + .15f, foot + 1.25f)); // to the stair foot
            int which = s > 0;
            auto north = plot(s * 1.3f, s * (gx - .35f), cy + open + .25f, y - .75f), south = plot(s * 1.25f, s * edge, gy + .5f, gy + 2.5f);
            for (auto& [bed, high, name] : {std::tuple{north, 4.3f, "north"}, {south, 3.5f, "south"}}) {
                if (bed.size().y < 1 || bed.size().x < 1) continue;
                planter(f, key.child(name, which), bed);
                tree(key.child(name, which).child("tree"), {bed.center().x, bed.center().y, .4f}, high, bark, olive, .8f);
            }
            lawn(f, key.child("lawn", which), plot(s * (open + .03f), s * (gx - .03f), foot + 1.27f, cy + open + .2f));
            lawn(f, key.child("inner lawn", which), plot(s * 1.12f, s * edge, gy + 2.55f, foot + .13f));
            auto bench = f.as(rail).offset(s * 1.72f, cy + 1.35f, .09f).local(Mat4::rotation_z(s * kPi * .72f));
            for (float e : {-.55f, .55f}) bench.box({e, 0, .2f}, {.07f, .4f, .4f}, iron, .01f);
            for (int i = 0; i < 4; ++i) bench.box({0, -.18f + i * .12f, .42f}, {1.35f, .1f, .035f}, timber, .005f, .1f * i);
            for (int i = 0; i < 2; ++i) bench.box({0, -.24f, .6f + i * .14f}, {1.35f, .03f, .1f}, timber, .005f);

            // Street screen: garden wall, piers and an iron gate under a pergola
            auto g = f.as(kit.parts.wall).offset(0, y - .28f, 0);
            facade(g, key.child("screen", which), WallArea::rectangle(span(s * 1.45f, s * ix, -.3f, 1.55f)), {}, stucco);
            facade(g.offset(0, -.24f, 0).local(Mat4::rotation_z(kPi)), key.child("screen back", which),
                   WallArea::rectangle(span(-s * 1.45f, -s * ix, -.3f, 1.55f)), {}, stucco);
            barrels(f, {s * 1.45f, y - .4f, 1.5f}, {s * ix, y - .4f, 1.5f});
            g.box({s * 1.4f, -.12f, 1.3f}, {.52f, .52f, 3.2f}, stucco.material, .02f);
            g.box({s * 1.4f, -.12f, .28f}, {.6f, .6f, .6f}, dado.material, .02f);
            g.box({s * 1.4f, -.12f, 2.88f}, {.64f, .64f, .1f}, stone, .025f);
            lantern(g.offset(0, .14f, 0), s * 1.4f, 2.1f);
            auto leaf = f.offset(s * 1.13f, y - .4f, .11f).local(Mat4::rotation_z(-s * (s > 0 ? 1.12f : .2f)));
            railing(leaf.offset(-s * .55f, 0, 0), 1.08f, 1.95f, iron, .1f);
        }
        auto wood = f.as(kit.parts.trim);
        wood.box({0, y - .4f, 3.02f}, {3.5f, .3f, .26f}, timber, .02f);
        for (int i = 0; i < 7; ++i) wood.box({(i - 3) * .5f, y - .4f, 3.2f}, {.1f, 1.15f, .13f}, timber, .012f);
    }

    // Foundation beds, lawns and the public walk outside the U
    void grounds(float street) {
        auto key = seed.child("grounds");
        auto f = kit.group("Walks and beds", walk);
        const float yard = saturate(p.site_context), reach = 1.07f + 1.03f * yard;
        auto border = [&](Frame g, Seed k, float half, float clear) {
            mulch(g, plot(-half, half, .03f, 1.05f), .05f);
            int n = int(half * 1.5f);
            for (int i = 0; i < n; ++i) {
                Rng r(k.child("bush", i));
                float u = ((i + .5f) / n * 2 - 1) * half + r.range(-.15f, .15f), size = r.range(.6f, .95f);
                if (!r.chance(.1f) && std::abs(u) > clear) plant(i % 4 == 2 ? lantana : myrtle, r, g.xf.transform_point({u, .55f, .05f}), size, size * .9f);
            }
            lawn(g, k.child("lawn"), plot(-half - .3f, half + .3f, 1.07f, reach));
        };
        for (float s : {-1.f, 1.f}) {
            border(f.offset(s * x, 0, 0).local(Mat4::rotation_z(-s * kHalfPi)), key.child("flank", s > 0), y, 0);
            mulch(f, plot(s * ix, s * x, y + .03f, y + 1.2f), .05f);
            for (int i = 0; i < 7; ++i) {
                Rng r(key.child("street bush", i * 2 + (s > 0)));
                float size = r.range(.6f, .9f);
                plant(i % 3 == 1 ? lantana : myrtle, r, {s * (ix + (i + .5f) * kBar / 7), y + .6f, .05f}, size, size * .85f);
            }
            lawn(f, key.child("verge", s > 0), plot(s * 1.12f, s * ix, y - .15f, street));
            lawn(f, key.child("rear corner", s > 0), plot(s * (x + .3f), s * (x + reach), -y - reach, -y - .3f));
            lawn(f, key.child("front corner", s > 0), plot(s * (x + .02f), s * (x + reach), y + .3f, street));
            lawn(f, key.child("walk end", s > 0), plot(s * (x + .42f), s * (x + reach), street, street + 1.5f));
        }
        auto back = f.offset(0, -y, 0).local(Mat4::rotation_z(kPi));
        border(back, key.child("rear"), x, 4.6f);
        paving(f, key.child("public"), plot(-x - .4f, x + .4f, street + .02f, street + 1.5f), .1f, {1.5f, 1.5f}, topping, .2f);
        for (int i = 0; i < 6; ++i) {
            float yaw = Rng(key.child("condenser", i)).range(-.04f, .04f);
            put(condenser(), back.xf * at((i - 2.5f) * 1.45f, .62f, .05f) * Mat4::rotation_z(yaw - kHalfPi));
        }
        auto lot = plot(-x - reach, x + reach, -y - reach, street + 1.5f);
        add_flatten_cutout(asset, lot, 0, 1.6f, 2.5f);
        add_feathered_apron(kit, lot, {.cover = ApronCover::Turf, .margin = .8f, .cell = .2f, .grass = .1f});
    }

    bool build() {
        kit.materials.tune(kit.mat.concrete, [&](PhysicalMaterial& m) { m.reflectance = kit.materials.get(stone).reflectance; });
        auto f = kit.group("Floor plates", kit.parts.interior).under(.03f);
        auto plates = [&](float z, float high, float inset, Id id) {
            for (float s : {-1.f, 1.f}) f.box({s * (x + ix) / 2, 0, z}, {kBar - inset, 2 * y - inset, high}, id);
            f.box({0, (iy - y) / 2, z}, {2 * ix + inset, kBar - inset, high}, id);
        };
        plates(ground - .1f, .2f, .5f, kit.mat.board);
        for (int k = 1; k < floors; ++k) plates(floor_z(k) - .17f, .26f, .5f, kit.mat.plaster);
        plates(eave - .15f, .06f, .5f, kit.mat.plaster);
        add_foundation_skirt(kit, plot(-x, x, -y, iy), .1f, .9f, 0);

        auto key = seed.child("walls");
        const float mid = (y + iy) / 2, len = (y - iy) / 2, foot = gy + 1.55f + (risers() - 1) * kTread;
        for (float s : {-1.f, 1.f}) {
            add_foundation_skirt(kit, plot(s * ix, s * x, iy, y), .1f, .9f, 0);
            exterior(side("Garden wall", s * x, 0, -s * kHalfPi), key.child("flank", s > 0), y, std::max(3, int(std::lround(y / 1.43f))), false);
            exterior(side("Street end", s * (x + ix) / 2, y, 0), key.child("street", s > 0), kBar / 2, 2, true);
            arcade(side("Arcade wall", s * ix, mid, s * kHalfPi), key.child("arcade", s > 0), len, std::max(2, int(std::lround(len / 2.27f))));
            // Local X runs toward +Y on the +X wing and toward -Y on the other.
            std::vector<std::vector<Vec2>> gaps(floors);
            auto gap = [&](float y0, float y1) { return Vec2{std::min(s * (y0 - mid), s * (y1 - mid)), std::max(s * (y0 - mid), s * (y1 - mid))}; };
            for (int k = 1; k < floors; ++k) {
                gaps[k].push_back(gap(gy + .33f, gy + 1.55f));
                if (k + 1 < floors) gaps[k].push_back(gap(foot, foot + 1.2f));
                if (s < 0) std::reverse(gaps[k].begin(), gaps[k].end());
                stair(s, k);
                railing(side("Gallery end", s * (ix - kDeep / 2), y - .06f, 0).offset(0, 0, floor_z(k)), kDeep - .1f, 1.05f, iron);
            }
            gallery(side("Gallery", s * ix, mid, s * kHalfPi), -len, len, gaps);
        }
        exterior(side("Rear wall", 0, -y, kPi), key.child("rear"), x, std::max(3, int(std::lround(x / 1.33f))), false);
        arcade(side("Rear arcade", 0, iy, 0), key.child("rear arcade"), ix, std::max(1, int(std::lround(ix / 2.8f))));
        gallery(side("Rear gallery", 0, iy, 0), -gx, gx, {});
        roofs();
        const float street = y + (context ? 1.4f : .05f);
        court(street);
        if (context) grounds(street);
        else add_flatten_cutout(asset, plot(-x, x, -y, y), 0, .4f, 2.5f);
        return close((2 * kBar * 2 * y + 2 * ix * kBar) * floors * 820, 3, 34);
    }
};

bool generate(Seed seed, const AssetParams& in, const EnvState& env, AssetGeometry& out) {
    out = {};
    out.asset_name = "courtyard_apartment_complex";
    out.category = "building.residential";
    MaterialKit m(out);
    float_stucco(m, "warm_white_stucco", {.49f, .425f, .325f}, .55f);
    float_stucco(m, "ochre_dado", {.27f, .16f, .085f}, .36f);
    m.finish(B::WeatheredRedBrick, "mission_clay", {.29f, .118f, .06f}, .36f, .82f);
    enamel_paint(m, "walnut_stain", {.062f, .036f, .021f}, .14f, .62f);
    auto p = StructureParams::from_asset_params(
        in, {.width = 24, .depth = 20, .stories = 2, .eave_height = 5.7f, .ridge_height = 6.98f, .roof_type = RoofType::Hip, .foundation_height = .15f,
             .wall_material = "warm_white_stucco", .roof_material = "mission_clay", .trim_material = "walnut_stain"},
        {.width = {22, 48}, .depth = {18, 48}, .stories = {1, 4}, .eave_height = {2.8f, 13}});
    return Courtyard(out, p, seed, env).build();
}
} // namespace

SIERRA_DEFINE_ASSET("courtyard_apartment_complex", "building.residential",
                    "U-shaped courtyard apartments with galleries, a planted court and mission-tile roofs", generate)
