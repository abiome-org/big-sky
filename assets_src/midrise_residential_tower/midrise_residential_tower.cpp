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

struct Midrise {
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
        // Shop glazing wraps the podium.
        dress_facade(kit, {.sheltered = true, .front = y, .keep_clear = {plot(-x - 1, x + 1, y - 7, y + 4)}, .plain_front = false, .plain_sides = false});
        if (!kit.finish(mass, {.compute_height = false, .ao_samples = 24, .ao_radius = 1.1f})) return false;
        asset = AssetGeometry(asset); // a copy sheds the growth slack of every buffer
        return true;
    }

    static constexpr float kPodium = 4.35f, kClayBase = 4.65f, kRelief = .32f; // street floor, start of the brick, corner tower projection
    const RoofSpec roof = [this] {
        auto s = RoofSpec::from(p);
        if (level()) s.downspouts = false; // the deck drains inside the building
        else s.overhang = .6f;             // covers the corner towers
        return s;
    }();
    const float x = p.width / 2, y = p.depth / 2, ground = p.foundation_height, deck = p.eave_height;
    // Floors include the taller street floor.
    const int floors = std::max(2, p.has("stories") || !p.has("eave_height") ? int(std::lround(p.stories)) : int(std::lround((deck - kPodium) / 3.1f)) + 1);
    const float storey = (deck - kPodium) / (floors - 1), attic = deck - storey, clay_top = course(attic - .1f);
    const float brow = level() ? roof.ridge_z : deck - .12f, tower_top = level() ? brow + .35f : roof_surface(roof).z(0, y + kRelief) - .12f;
    const int street_bays = 2 * int(std::lround(x / 3.25f)), flank_bays = std::max(3, int(std::lround(y / 1.6f)));

    const PartId walk = asset.register_part("Paving", "ground.sidewalk"), rail = asset.register_part("Balconies and railings", "building.railing");
    const PartId green = asset.register_part("Shrubs and trees", "vegetation.shrub");
    const Skin field{kit.mat.wall, p.has("wall_material") ? covering_of(p.wall_material) : Covering::Brick};
    const Id precast = kit.mat.trim;
    const Id granite = kit.materials.finish(B::SierraGranite, "flamed_granite", {.115f, .112f, .108f}, .13f, .66f);
    const Id bronze = enamel_paint(kit.materials, "anodized_bronze", {.043f, .037f, .031f}, .07f, .36f), iron = bronze;
    const Id panel = enamel_paint(kit.materials, "graphite_panel", {.085f, .09f, .093f}, .12f, .42f);
    const Id enamel = kit.materials.finish(B::StandingSeamSteel, "condenser_enamel", {.42f, .405f, .35f}, .46f, .5f);
    const Id slab = kit.materials.finish(B::WeatheredConcrete, "balcony_slab", {.31f, .295f, .26f}, .33f, .8f);
    const Id steel = kit.materials.finish(B::GalvanizedSteel, "brushed_stainless", {.5f, .5f, .48f}, .5f, .3f);
    const Id paver = kit.materials.finish(B::WeatheredConcrete, "terrace_paver", {.33f, .285f, .22f}, .37f, .8f);
    const Id canvas = kit.materials.finish(B::DarkInterior, "shop_awning_canvas", {.03f, .065f, .06f}, .1f, .9f);
    const Id display = kit.materials.finish(B::DarkInterior, "shop_display", {.42f, .33f, .22f}, .5f, .7f);
    const Id oak = kit.materials.finish(B::WeatheredTimber, "oak_floor", {.21f, .125f, .066f}, .36f, .5f);
    const Id bark = kit.materials.finish(B::PonderosaBarkOuter, "honeylocust_bark", {.115f, .095f, .078f}, .24f, .9f);
    const Bush boxwood{"Terrace boxwood ", foliage("boxwood_leaf", {.034f, .065f, .02f}, .47f, {.03f, .06f, .012f}), .055f, 2400, .66f};
    const Bush nandina{"Nandina ", foliage("nandina_leaf", {.07f, .078f, .028f}, .49f, {.07f, .08f, .02f}), .07f, 1300, .4f};
    const Bush locust{"Honeylocust spray ", foliage("honeylocust_leaf", lerp({.062f, .102f, .026f}, {.32f, .22f, .03f}, smoothstep(.62f, .78f, env.season)),
                                                    .52f, {.07f, .12f, .02f}), .08f, 700, .15f};

    Midrise(AssetGeometry& out, const StructureParams& params, Seed s, const EnvState& e)
        : asset(out), p(params), kit(out, for_clutter(params), s, e), seed(s), env(e) {}

    // Snap a height to the brick coursing.
    static float course(float z) { return std::round((z - kClayBase) / .075f) * .075f + kClayBase; }
    // Upright frame of an elevation, counted clockwise from the street
    Frame face(const char* name, int side) { return kit.group(name, kit.parts.trim).local(Mat4::rotation_z(-side * kHalfPi) * at(0, side % 2 ? x : y, 0)); }
    WindowSpec light(float width, float height, Header header = Header::None) const {
        return {.width = width * clampf(std::sqrt(p.window_ratio / .18f), .6f, 1.2f), .height = height, .sash = Sash::Sliding, .columns = 1, .rows = 1,
                .recess = .12f, .casing = 0, .header = header, .frame = bronze};
    }
    void coping(Frame f, float x0, float x1, float v, float z, float wide) {
        int n = std::max(1, int(std::ceil((x1 - x0) / 2.4f)));
        for (int i = 0; i < n; ++i)
            f.as(kit.parts.trim).box({lerpf(x0, x1, (i + .5f) / n), v, z + .02f}, {(x1 - x0) / n - .005f, wide, .07f}, panel, .006f, .12f * (i % 2));
    }

    // Etched precast with open joints on the bay and storey lines
    void cladding(Frame f, Seed key, const Rect2D& r, const std::vector<Opening>& openings, const std::vector<float>& vertical, const std::vector<float>& level) {
        facade(f, key, WallArea::rectangle(r), openings, {precast, Covering::Smooth});
        WallArea solid = WallArea::rectangle(r);
        for (auto& o : openings) solid.holes.push_back(o.rect);
        auto joint = [&](const Rect2D& strip) {
            for (auto& q : solid.cut(rect_polygon(strip))) {
                Rect2D b = WallArea{{q}, {}}.bounds();
                f.box({-b.center().x, .001f, b.center().y}, {b.size().x, .008f, b.size().y}, kit.mat.rubber);
            }
        };
        for (float u : vertical) joint(span(u - .007f, u + .007f, r.lo.y, r.hi.y));
        for (float z : level) joint({{r.lo.x, z - .007f}, {r.hi.x, z + .007f}});
    }

    // Cantilevered slab with a laminated glass guard in shoe and cap rails, furnished differently on each floor
    void balcony(Frame f, Seed key, float u, float z) {
        constexpr float wide = 2.95f, deep = 1.45f;
        put(component("Glazed balcony", [&](Frame base) {
                auto g = base.as(rail);
                g.box({0, deep / 2, -.1f}, {wide, deep, .2f}, slab, .012f);
                g.box({0, deep / 2, -.21f}, {wide - .3f, deep - .3f, .03f}, precast);
                g.box({0, deep + .012f, -.1f}, {wide + .03f, .03f, .23f}, bronze, .005f);
                auto guard = [&](Frame e, float len) {
                    e.box({0, 0, .05f}, {len, .06f, .1f}, bronze, .006f);
                    e.box({0, 0, 1.09f}, {len, .055f, .035f}, steel, .008f);
                    int n = std::max(1, int(std::lround(len / 1.15f)));
                    for (int i = 0; i < n; ++i)
                        e.as(kit.parts.glass).offset((i + .5f - .5f * n) * len / n, 0, .585f).local(kWall).pane(len / n - .025f, .97f, kit.mat.glass);
                    for (int i = 0; i <= n; ++i) e.box({(float(i) / n - .5f) * (len - .04f), 0, .55f}, {.032f, .045f, 1.08f}, bronze, .004f);
                };
                guard(g.offset(0, deep - .05f, 0), wide - .04f);
                for (float e : {-1.f, 1.f}) guard(g.offset(e * (wide / 2 - .05f), deep / 2, 0).local(Mat4::rotation_z(kHalfPi)), deep - .1f);
            }), f.xf * at(u, 0, z));
        Rng r(key);
        auto c = f.as(rail).offset(u, 0, z);
        if (r.chance(.8f)) {
            float side = r.chance(.5f) ? 1.f : -1.f, yaw = r.range(-.4f, .4f);
            Id cloth = r.chance(.5f) ? canvas : kit.mat.curtain;
            auto chair = c.offset(side * wide * .27f, deep * .5f, 0).local(Mat4::rotation_z(yaw));
            chair.box({0, 0, .4f}, {.52f, .5f, .07f}, cloth, .02f);
            chair.box({0, -.24f, .64f}, {.52f, .06f, .46f}, cloth, .02f);
            for (float i : {-.22f, .22f})
                for (float j : {-.2f, .2f}) chair.rod({i, j, 0}, {i, j, .4f}, .014f, bronze, 5);
            c.rod({side * -.05f, deep * .55f, .42f}, {side * -.05f, deep * .55f, .44f}, .24f, bronze, 20);
            c.rod({side * -.05f, deep * .55f, 0}, {side * -.05f, deep * .55f, .42f}, .02f, bronze);
        }
        if (r.chance(.6f)) {
            float px = r.range(-.4f, .4f) * wide, size = r.range(.38f, .6f);
            Id pot = r.chance(.5f) ? panel : precast;
            c.offset(px, deep - .3f, 0).add(geom_ops::make_cylinder(.13f, .17f, .32f, 16, 1, pot, rail));
            const Bush& filling = r.chance(.5f) ? nandina : boxwood;
            plant(filling, r, c.xf.transform_point({px, deep - .3f, .28f}), size, size * 1.3f);
        }
    }

    // Upper floors between `a` and `b`: brick field, precast attic and balcony stacks
    void body(Frame f, Seed key, float half, int bays, const std::vector<int>& stacks, float a, float b) {
        const float pitch = 2 * half / bays, c = (a + b) / 2, top = std::min(2.48f, storey - .5f);
        std::vector<Opening> open;
        std::vector<float> joints;
        for (int k = 1, serial = 0; k < floors; ++k) {
            float z = kPodium + (k - 1) * storey;
            for (int i = 0; i < bays; ++i, ++serial) {
                float u = (i + .5f - .5f * bays) * pitch;
                if (u < a || u > b) continue;
                bool stack = std::find(stacks.begin(), stacks.end(), i) != stacks.end();
                float z0 = course(z + (stack ? .08f : .72f)), z1 = course(z + top);
                open.push_back(window_at(u, z0, light(stack ? 2.3f : 1.8f, z1 - z0, z + .5f < clay_top ? Header::Lintel : Header::None)));
                if (stack) balcony(f, key.child("balcony", k * 40 + i), u, z + .06f);
                else if (serial % 2) { // sleeve grille of a wall unit
                    auto g = f.as(kit.parts.hvac).offset(u, 0, z0 - .35f);
                    g.box({0, .002f, 0}, {.95f, .03f, .3f}, bronze, .004f);
                    for (int j = -2; j <= 2; ++j) g.offset(0, .024f, j * .054f).local(Mat4::rotation_x(-.5f)).box({}, {.9f, .035f, .005f}, bronze);
                }
            }
            if (k > 1 && z < clay_top) f.box({c, -.02f, course(z - .075f)}, {b - a, .12f, .15f}, precast, .008f);
        }
        for (int i = 1; i < bays; ++i)
            if (float u = (i - .5f * bays) * pitch; u > a + .2f && u < b - .2f) joints.push_back(u);
        facade(f, key, WallArea::rectangle(span(a, b, kClayBase, clay_top)), open, field);
        cladding(f, key.child("attic"), span(a, b, clay_top, brow), open, joints, {attic + .85f, deck - .15f});
        f.box({c, .06f, clay_top + .02f}, {b - a, .24f, .16f}, precast, .02f);
        f.box({c, .07f, brow - .22f}, {b - a, .22f, .14f}, precast, .02f);
    }

    void storefront(Frame f, Seed key, float u, float w, bool lobby) {
        constexpr float hi = 3.35f;
        const float lo = ground + (lobby ? 0 : .42f);
        const WindowSpec glazing{.width = w, .height = hi - lo, .sash = Sash::Fixed, .columns = lobby ? 4 : 3, .rows = 1, .recess = .3f, .casing = 0,
                                 .header = Header::None, .cover = WindowCover::None, .room = 0, .frame = bronze};
        put(component(std::string(lobby ? "Lobby" : "Shop") + " glazing " + std::to_string(mm(w)),
                      [&](Frame g) { add_recessed_window(kit, g.local(kWall), seed.child("shop glazing"), glazing); }), f.xf * at(u, 0, lo));
        f.box({u, -.27f, 2.55f}, {w - .06f, .12f, .07f}, bronze, .004f);
        if (!lobby) f.as(kit.parts.foundation).box({u, -.2f, .2f}, {w, .3f, .72f}, granite, .01f);
        f.box({u, -.1f, hi + .3f}, {w, .16f, .6f}, panel, .008f); // signage fascia
        auto in = f.as(kit.parts.interior).offset(u, -.55f, ground).under(.05f);
        const float side = w / 2 + .1f, back = -4.8f;
        Rng r(key);
        in.poly({{side, back, 0}, {-side, back, 0}, {-side, back, 3.4f}, {side, back, 3.4f}}, lobby ? oak : kit.mat.plaster);
        for (float s : {-1.f, 1.f}) in.poly({{s * side, 0, 0}, {s * side, back, 0}, {s * side, back, 3.4f}, {s * side, 0, 3.4f}}, kit.mat.plaster);
        in.poly({{-side, 0, .01f}, {side, 0, .01f}, {side, back, .01f}, {-side, back, .01f}}, lobby ? granite : oak);
        in.poly({{-side, 0, 3.4f}, {side, 0, 3.4f}, {side, back, 3.4f}, {-side, back, 3.4f}}, kit.mat.plaster);
        for (float q : {-.3f, .3f}) in.rod({q * w, -1.2f, 2.7f}, {q * w, -1.2f, 2.95f}, .1f, kit.mat.curtain, 14);
        if (lobby) {
            in.box({-.6f, back + .9f, .55f}, {2.1f, .65f, 1.1f}, granite, .02f); // reception desk and armchairs
            for (float q : {-.9f, .9f}) in.box({q, -1.6f, .33f}, {.75f, .8f, .62f}, canvas, .08f);
            for (float q : {-.13f, .13f}) f.as(kit.parts.door).rod({u + q, -.24f, 1}, {u + q, -.24f, 1.75f}, .016f, steel, 12);
            return;
        }
        for (int i = 0; i < 4; ++i) { // display plinths, stock and shelving
            float px = (i - 1.5f) * w * .23f, d = -r.range(.5f, 1.3f), high = r.range(.45f, 1.05f), q = r.range(.3f, .55f);
            in.box({px, d, high / 2}, {q, q, high}, r.chance(.5f) ? display : panel, .01f);
            in.box({px, d, high + .14f}, {q * .55f, q * .4f, .26f}, r.chance(.5f) ? canvas : display, .04f);
            in.box({px, back + .25f, 1.1f}, {w * .2f, .4f, 2.1f}, oak, .01f, r.range(-.5f, .3f));
        }
    }
    void awning(Frame f, float u, float w) {
        constexpr float z0 = 3.02f, z1 = 3.6f, d = 1.15f;
        auto a = f.offset(u, 0, 0);
        float h = w / 2;
        a.poly({{h, .02f, z1}, {-h, .02f, z1}, {-h, d, z0}, {h, d, z0}}, canvas);
        a.poly({{h, d, z0}, {-h, d, z0}, {-h, d + .01f, z0 - .22f}, {h, d + .01f, z0 - .22f}}, canvas, .3f);
        for (float e : {-h, h}) {
            a.poly({{e, .02f, z1}, {e, d, z0}, {e, .02f, z0}}, canvas, -.1f);
            a.rod({e, .02f, z0}, {e, d, z0}, .014f, bronze, 6);
        }
        a.rod({-h, d, z0}, {h, d, z0}, .014f, bronze, 6);
    }

    // Precast piers on granite plinths around the shopfronts of bays `from` to `to`
    void podium_wall(Frame f, Seed key, float half, int bays, int from, int to, int lobby) {
        const float pitch = 2 * half / bays, w = pitch - .72f;
        std::vector<Opening> open;
        std::vector<float> joints;
        for (int i = from; i < to; ++i) {
            float u = (i + .5f - .5f * bays) * pitch;
            open.push_back(void_at(u - w / 2, u + w / 2, .02f, 3.95f));
            joints.push_back(u - pitch / 2);
            storefront(f, key.child("shop", i), u, w, i == lobby);
            if (i != lobby && i % 2 == 0) awning(f, u, w + .1f);
        }
        WallArea wall = WallArea::rectangle(span(-half, half, -.4f, kClayBase));
        for (auto& o : open) wall.holes.push_back(o.rect);
        // The openings run through both materials, so each part is cut before it is clad.
        for (auto& q : wall.cut(rect_polygon(span(-half, half, -.4f, .7f)))) {
            Rect2D b = WallArea{{q}, {}}.bounds();
            f.as(kit.parts.foundation).box({-b.center().x, -.09f, b.center().y}, {b.size().x + .03f, .24f, b.size().y}, granite, .012f);
        }
        std::vector<Opening> upper = open;
        for (auto& o : upper) o.rect.lo.y = .7f;
        cladding(f, key.child("piers"), span(-half, half, .7f, kClayBase), upper, joints, {2.3f, 3.95f});
        f.box({0, .07f, kClayBase - .13f}, {2 * half + .1f, .26f, .24f}, precast, .025f);
        f.box({0, .1f, kClayBase - .002f}, {2 * half + .1f, .22f, .012f}, kit.mat.flashing);
    }

    void street_front() {
        auto f = face("Street elevation", 0);
        auto key = seed.child("street elevation");
        const float pitch = 2 * x / street_bays, inner = x - pitch;
        podium_wall(f, key, x, street_bays, 0, street_bays, street_bays / 2 - 1);
        std::vector<int> stacks;
        for (int i = 2; i < street_bays / 2; i += 4) stacks.insert(stacks.end(), {i, street_bays - 1 - i});
        body(f, key.child("field"), x, street_bays, stacks, -inner, inner);
        // Glazed corner towers in precast stand proud of the brick.
        for (float s : {-1.f, 1.f}) {
            auto t = f.offset(0, kRelief, 0);
            const float c = s * (inner + x) / 2, a = c - pitch / 2, b = c + pitch / 2, high = std::min(2.18f, storey - .7f);
            std::vector<Opening> open;
            std::vector<float> lines{deck};
            for (int k = 1; k < floors; ++k) {
                float z = kPodium + (k - 1) * storey;
                auto w = light(2.3f, high);
                open.push_back(window_at(c, z + .42f, w));
                lines.push_back(z);
                t.box({c, .03f, z + .22f}, {w.width + .2f, .08f, .34f}, panel, .008f);
                for (float e : {-1.f, 1.f}) t.box({c + e * (w.width / 2 + .05f), .05f, z + .32f + high / 2}, {.09f, .2f, high + .37f}, panel, .008f);
            }
            cladding(t, key.child("tower", s > 0), span(a, b, kClayBase, tower_top), open, {}, lines);
            for (float q : {a, b})
                cladding(f.offset(q, kRelief / 2, 0).local(Mat4::rotation_z(q == b ? -kHalfPi : kHalfPi)), key.child("return", 2 * (s > 0) + (q == b)),
                         span(-kRelief / 2, kRelief / 2, kClayBase, tower_top), {}, {}, lines);
            t.box({c, -kRelief / 2, kClayBase - .02f}, {pitch, kRelief, .1f}, precast);
            if (!level()) continue;
            t.as(kit.parts.wall).box({c, -.27f, (deck + tower_top) / 2}, {pitch - .02f, .48f, tower_top - deck - .02f}, precast);
            coping(t, a - .03f, b + .03f, -.25f, tower_top, .6f);
        }
        // Lobby canopy: steel plate on hangers, with downlights
        const float w = pitch + .3f;
        auto c = f.offset(-.5f * pitch, 0, 0);
        c.box({0, 1, 3.42f}, {w, 2, .14f}, panel, .01f);
        c.box({0, 2, 3.41f}, {w + .04f, .06f, .24f}, bronze, .008f);
        c.under(.2f).box({0, 1, 3.34f}, {w - .1f, 1.9f, .02f}, oak);
        for (float e : {-1.f, 1.f}) {
            float u = e * (w / 2 - .12f);
            c.box({e * w / 2, 1, 3.41f}, {.06f, 2, .24f}, bronze, .008f);
            c.rod({u, .02f, 4.55f}, {u, 1.75f, 3.5f}, .016f, steel, 8);
            c.box({u, .03f, 4.55f}, {.12f, .06f, .2f}, steel, .008f);
            c.rod({e * .8f, 1.1f, 3.325f}, {e * .8f, 1.1f, 3.34f}, .07f, kit.mat.curtain, 16);
        }
    }

    // Side walls. Shop glazing turns the corner for the two bays nearest the street.
    void flank(int side) {
        auto f = face("Side elevation", side);
        auto key = seed.child("flank", side);
        const bool east = side == 1;
        podium_wall(f, key, y, flank_bays, east ? 0 : flank_bays - 2, east ? 2 : flank_bays, -1);
        body(f, key.child("field"), y, flank_bays, {flank_bays / 2}, -y, y);
        auto l = f.as(kit.parts.hvac).offset((east ? 1 : -1) * (y - 2.4f), 0, 0); // intake louver
        l.box({0, .01f, 2.1f}, {2.6f, .06f, 1.7f}, bronze, .006f);
        for (int j = 0; j < 14; ++j) l.offset(0, .05f, 1.35f + j * .115f).local(Mat4::rotation_x(-.5f)).box({}, {2.45f, .08f, .01f}, bronze);
    }

    void alley_front() {
        auto f = face("Alley elevation", 2);
        auto key = seed.child("alley");
        const DoorSpec service{.width = 1.1f, .height = 2.25f, .leaf = DoorLeaf::Flush, .casing = 0, .header = Header::None, .material = panel};
        std::vector<Opening> open{void_at(-6.1f, -2.7f, .02f, 3.2f), door_at(1.65f, ground, service), door_at(6.85f, ground, service)};
        std::vector<float> joints;
        for (int i = 1; i < street_bays; ++i) joints.push_back((i - .5f * street_bays) * 2 * x / street_bays);
        cladding(f, key.child("base"), span(-x, x, -.4f, kClayBase), open, joints, {2.3f});
        f.box({0, .07f, kClayBase - .13f}, {2 * x + .1f, .26f, .24f}, precast, .025f);
        // Ribbed coiling door to the parking level, between bollards
        auto d = f.as(kit.parts.door).offset(-4.4f, 0, 0);
        for (int j = 0; j < 40; ++j) d.box({0, -.14f + .008f * (j % 2), .06f + j * .078f}, {3.4f, .03f, .076f}, kit.mat.metal, .004f, .08f * ((j * 7) % 3 - 1));
        d.box({0, .02f, 3.36f}, {3.7f, .3f, .36f}, panel, .02f);
        for (float e : {-1.f, 1.f}) {
            d.box({e * 1.76f, .02f, 1.6f}, {.12f, .1f, 3.2f}, panel, .006f);
            if (context) f.as(rail).rod({-4.4f + e * 2.1f, .5f, -.3f}, {-4.4f + e * 2.1f, .5f, 1.05f}, .08f, display, 14);
        }
        for (auto [u, z] : {std::pair{-4.4f, 3.82f}, {1.65f, 2.75f}, {6.85f, 2.75f}}) f.box({u, .08f, z}, {.3f, .16f, .16f}, bronze, .02f);
        body(f, key.child("field"), x, street_bays, {1, street_bays - 2}, -x, x);
        // Gas riser and meters
        auto m = f.as(kit.parts.hvac);
        m.rod({9.6f, .1f, 0}, {9.6f, .1f, 3.9f}, .05f, kit.mat.rust, 12);
        for (int i = 0; i < 6; ++i) {
            float u = 8.9f - (i % 3) * .42f, z = .8f + (i / 3) * .62f;
            m.box({u, .16f, z}, {.28f, .24f, .34f}, kit.mat.metal, .04f);
            m.rod({u, .29f, z + .05f}, {u, .31f, z + .05f}, .08f, kit.mat.curtain, 14);
        }
    }

    // Roof-top enclosure with a service door toward the street. The frame has its origin on the deck.
    void penthouse(Frame f, Seed key, Vec3 size, bool masonry) {
        const float top = masonry ? std::round(size.z / .075f) * .075f : size.z;
        for (int s = 0; s < 4; ++s) {
            float away = (s % 2 ? size.x : size.y) / 2, half = (s % 2 ? size.y : size.x) / 2;
            auto e = f.local(Mat4::rotation_z(-s * kHalfPi) * at(0, away, 0));
            std::vector<Opening> open;
            if (s == 0) open.push_back(door_at(0, .075f, {.width = 1.1f, .height = 2.2f, .leaf = DoorLeaf::Flush, .casing = .06f, .header = Header::None, .material = panel}));
            facade(e, key.child("side", s), WallArea::rectangle(span(-half, half, -.075f, top)), open, masonry ? field : Skin{panel, Covering::Smooth});
            for (float u = -half + .15f; !masonry && u < half; u += .3f)
                if (s || std::abs(u) > .7f) e.box({u, .012f, top / 2}, {.03f, .03f, top}, panel, .004f);
            coping(e, -half - .04f, half + .04f, -.08f, top, .3f);
        }
        add_cladding(kit, f.as(kit.parts.roof).offset(0, 0, top - .05f), WallArea::rectangle({{-size.x / 2 + .1f, -size.y / 2 + .1f}, {size.x / 2 - .1f, size.y / 2 - .1f}}),
                     key.child("cap"), Covering::Membrane, kit.mat.roof);
    }

    void roofs() {
        auto f = kit.group("Main roof", kit.parts.roof);
        auto key = seed.child("roof");
        auto surface = add_roof_envelope(kit, f, roof, key);
        std::vector<Rect2D> busy;
        if (level()) busy = serviced_deck(f, key, surface);
        else {
            for (auto s : kWallSides) // gables and the band behind the eaves
                facade(wall_frame(f, roof, s).local(kWall), key.child("gable", int(s)), roof_wall_area(roof, s, brow), {}, field);
            for (int i = 0; i < 8; ++i) {
                float u = ((i + .5f) / 4 - 1) * .8f * x, v = (i % 2 ? 1 : -1) * .5f * y;
                put(vent_stack(), at(u, v, surface.z(u, v)));
                busy.push_back(Rect2D::at(u, v - .2f, .4f, .4f));
            }
        }
        clutter(f, surface, busy, .6f, key.child("clutter"));
    }

    // Elevator overrun, stair, screened plant and a residents' terrace. Returns their plan and leaves `surface` with the
    // open part of the deck.
    std::vector<Rect2D> serviced_deck(Frame f, Seed key, RoofSurface& surface) {
        std::vector<Rect2D> busy;
        auto on = [&](float u, float v) { return f.offset(u, v, surface.z(u, v)); };
        auto house = [&](const char* name, Vec2 c, Vec3 size, bool masonry) {
            penthouse(on(c.x, c.y), key.child(name), size, masonry);
            busy.push_back(Rect2D::at(c.x, c.y - size.y / 2, size.x, size.y));
        };
        house("overrun", {-2.2f, -2.2f}, {5.4f, 4, 3}, true);
        house("stair", {-x + 3.4f, -y + 3.3f}, {4.4f, 2.7f, 2.5f}, false);
        auto top = on(-2.2f, -2.2f).as(kit.parts.hvac).offset(0, 0, 2.95f); // shaft vent and mast on the overrun
        const Vec2 vent[]{{.32f, 0}, {.32f, .5f}, {.46f, .5f}, {.1f, .66f}, {0, .66f}};
        top.offset(-1.1f, -.1f, 0).lathe(vent, kit.mat.metal, 20);
        top.rod({1.8f, -1.4f, 0}, {1.8f, -1.4f, 1.95f}, .025f, steel);
        for (float z : {.95f, 1.4f, 1.8f}) top.box({1.8f, -1.4f, z}, {.9f - (z - .95f) * .5f, .02f, .02f}, steel);

        plant_yard(on, key.child("plant"), plot(std::max(2.3f, x - 10.7f), x - 1.3f, -y + 1.3f, std::min(1.3f, 9.3f - y)), busy);
        const auto t = plot(-x + 1.2f, std::min(-2.6f, 10.4f - x), y - 6.4f, y - 1);
        terrace(f.offset(0, 0, surface.z(0, t.lo.y)), key.child("terrace"), t);
        busy.push_back(t);

        auto place = [&](size_t id, float u, float v, Vec2 size, float scale = 1) {
            put(id, on(u, v).xf * Mat4::scale(scale));
            busy.push_back(Rect2D::at(u, v - size.y / 2, size.x, size.y));
        };
        for (float u = t.hi.x + .3f; u < x - 1.5f; u += .74f) on(u, t.lo.y + .8f).as(walk).box({0, 0, .02f}, {.7f, .7f, .03f}, paver, .004f, .3f * std::sin(u * 9));
        for (float u : {3.6f, 5.7f}) place(skylight(), t.hi.x + u, y - 2.9f, {1.2f, 1.6f});
        place(roof_hatch(), x - 3.4f, y - 3.8f, {1, 1.13f});
        Rng r(key.child("vents"));
        for (int i = 0; i < 12; ++i) {
            float u = -x + 1.4f + i * (2 * x - 2.8f) / 11, v = i % 2 ? -y + .8f : u < t.hi.x + .5f ? -y + 1.4f : y - r.range(1.4f, 2.2f), k = r.range(.8f, 1.05f);
            auto taken = [&](const Rect2D& b) { return b.contains({u, v}, .45f); };
            if (std::any_of(busy.begin(), busy.end(), taken)) continue;
            place(i % 3 ? vent_stack() : exhaust_cap(), u, v, {.5f, .5f}, k);
        }
        for (float u : {-.45f * x, .1f * x, .6f * x}) { // internal drains along the low edge
            auto d = on(u, y - .7f);
            d.box({0, 0, .006f}, {.8f, .7f, .01f}, kit.mat.roof, 0, -.6f);
            d.as(kit.parts.drainage).offset(0, 0, .01f).add(geom_ops::make_cylinder(.14f, .08f, .12f, 14, 1, iron, kit.parts.drainage));
        }
        surface.bounds = plot(t.hi.x + .4f, x - .9f, t.lo.y - .1f, y - .9f);
        return busy;
    }

    // Condensers and packaged units behind a louvered screen on braced posts
    template <class Seat> void plant_yard(Seat on, Seed key, const Rect2D& yard, std::vector<Rect2D>& busy) {
        const int coolers = plant_count(8), units = plant_count(2);
        if (!coolers) return;
        busy.push_back(yard);
        const Vec2 c = yard.center(), size = yard.size();
        auto screen = [&](float u, float v, float turn, float len) {
            auto g = on(u, v).as(kit.parts.hvac).local(Mat4::rotation_z(turn));
            int n = std::max(1, int(std::lround(len / 1.6f)));
            for (int i = 0; i <= n; ++i) {
                float q = (float(i) / n - .5f) * len;
                g.box({q, -.05f, 1}, {.08f, .08f, 2.1f}, bronze);
                g.beam({q, -.08f, 1.5f}, {q, -.85f, .04f}, .05f, .05f, steel);
                g.box({q, -.85f, .03f}, {.24f, .24f, .1f}, kit.mat.rubber);
            }
            for (int j = 0; j < 13; ++j) g.offset(0, 0, .3f + j * .135f).local(Mat4::rotation_x(-.62f)).box({}, {len, .13f, .012f}, panel);
            for (float z : {.22f, 2.02f}) g.box({0, 0, z}, {len + .06f, .09f, .05f}, panel, .005f);
        };
        screen(c.x, yard.hi.y, 0, size.x);
        screen(c.x, yard.lo.y, kPi, size.x);
        for (float s : {-1.f, 1.f}) screen(s > 0 ? yard.hi.x : yard.lo.x, c.y, -s * kHalfPi, size.y);
        Rng r(key);
        const float first = c.x - 2.63f;
        for (int i = 0; i < units; ++i) {
            float dv = r.range(-.12f, .12f);
            put(rooftop_unit(), on(c.x + (i ? 1.85f : -1.85f), yard.hi.y - 1.75f + dv).xf * Mat4::rotation_z(i ? kPi : 0) * Mat4::scale(1.12f));
        }
        for (int i = 0; i < coolers; ++i) {
            float du = r.range(-.05f, .05f), yaw = r.range(-.05f, .05f);
            put(condenser(), on(first + (i % 4) * 1.75f + du, yard.lo.y + 1.35f + (i / 4) * 1.75f).xf * at(0, 0, .12f) * Mat4::rotation_z(yaw));
        }
        for (int j = 0; j < (coolers + 3) / 4; ++j)
            for (float q : {-.3f, .3f}) on(c.x, yard.lo.y + 1.35f + j * 1.75f + q).as(kit.parts.hvac).box({0, 0, .06f}, {6.6f, .1f, .12f}, kit.mat.metal);
        for (int j = 0; j < 3; ++j)
            on(c.x, yard.lo.y + 2.15f + j * .1f).as(kit.parts.hvac).rod({-size.x / 2 + .6f, 0, .16f}, {size.x / 2 - .6f, 0, .16f}, .03f, j == 1 ? kit.mat.rubber : kit.mat.metal);
    }

    // Pavers, planters, pergola and seating
    void terrace(Frame f, Seed key, const Rect2D& t) {
        paving(f, key, t, .09f, {.61f, .61f}, paver, .16f);
        Rng r(key.child("planting"));
        for (auto& b : {plot(t.lo.x, t.lo.x + .7f, t.lo.y, t.hi.y), plot(t.lo.x + .72f, t.hi.x, t.hi.y - .7f, t.hi.y)}) {
            Vec2 c = b.center(), size = b.size();
            f.as(kit.parts.trim).box({c.x, c.y, .33f}, {size.x, size.y, .56f}, panel, .02f);
            f.as(kit.parts.ground).box({c.x, c.y, .6f}, {size.x - .1f, size.y - .1f, .04f}, mat_id(B::DampSoil));
            bool along = size.x > size.y;
            int n = int(std::max(size.x, size.y) / .5f);
            for (int i = 0; i < n; ++i) {
                float q = (i + .5f) / n, high = r.range(.5f, .72f);
                Vec2 at_plan = along ? Vec2{lerpf(b.lo.x, b.hi.x, q), c.y} : Vec2{c.x, lerpf(b.lo.y, b.hi.y, q)};
                plant(i % 3 ? boxwood : nandina, r, f.xf.transform_point({at_plan.x, at_plan.y, .58f}), high, high);
            }
        }
        const Id linen = kit.mat.curtain, cedar = kit.mat.timber;
        auto g = f.as(kit.parts.frame).offset(t.lo.x + 2.8f, t.lo.y + 1.7f, .09f);
        for (float v : {-1.2f, 1.2f}) {
            for (float u : {-1.6f, 1.6f}) g.box({u, v, 1.2f}, {.1f, .1f, 2.4f}, bronze, .006f);
            g.box({0, v, 2.45f}, {3.6f, .08f, .16f}, bronze, .006f);
        }
        for (int i = 0; i < 11; ++i) g.box({(i - 5) * .34f, 0, 2.58f}, {.05f, 2.9f, .13f}, cedar, .004f, .2f * std::sin(i * 3.f));
        auto s = g.as(rail);
        s.box({0, .85f, .24f}, {2.3f, .75f, .4f}, linen, .06f);
        s.box({0, 1.16f, .56f}, {2.3f, .16f, .4f}, linen, .05f);
        s.box({0, -.15f, .2f}, {1.1f, .6f, .36f}, cedar, .02f);
        for (float u : {-1.3f, 0.f, 1.3f}) { // chaises along the parapet
            auto c = f.as(rail).offset(t.hi.x - 2.2f + u, t.hi.y - 2.1f, .09f);
            c.box({0, -.2f, .28f}, {.6f, 1.25f, .08f}, linen, .02f);
            c.beam({0, .42f, .3f}, {0, .92f, .68f}, .6f, .07f, linen);
            for (float q : {-.24f, .24f})
                for (float v : {-.7f, .5f}) c.rod({q, v, 0}, {q, v, .26f}, .018f, bronze, 6);
        }
    }

    void streetscape() {
        auto key = seed.child("site");
        auto f = kit.group("Streetscape", walk).offset(0, y, 0);
        const float reach = x + 1.2f, top = ground - .01f;
        paving(f, key.child("walk"), plot(-reach, reach, .04f, 3.6f), top, {1.62f, 1.78f}, slab, .3f);
        auto g = f.lifted(.8f);
        int n = int(2 * reach / 2.1f);
        for (int i = 0; i < n; ++i)
            g.box({-reach + (i + .5f) * 2 * reach / n, 3.7f, -.02f}, {2 * reach / n - .008f, .18f, .32f}, mat_id(B::SierraGranite), .02f, .3f * std::sin(i * 9.f));
        auto asphalt = [&](Frame at_curb, float width, float depth, float z, float fall) {
            at_curb.add(make_grid(int(width * 3.5f), 20, mat_id(B::AsphaltWeathered), walk, [&](float u, float v, SurfaceAttrs& a) {
                Vec3 q{width * (u - .5f), depth * v, z - fall * smoothstep(.93f, 1, v)};
                a.color_jitter = clampf(1.1f * fbm(kit.phase + q * 1.3f, 4) - .6f * std::exp(-9 * v), -1, 1);
                return q;
            }));
        };
        asphalt(g.offset(0, 3.78f, 0), 2 * reach, 2.5f, .012f, .08f);
        Id paint = kit.materials.finish(B::LimeMortar, "road_paint", {.5f, .49f, .44f}, .55f, .8f);
        for (float u = 0; u < reach; u += 6.1f) // parking stalls
            for (float s : {-1.f, 1.f})
                if (u > 0 || s > 0) g.box({s * u, 4.85f, .016f}, {.1f, 2, .008f}, paint);
        int trees = std::max(1, int(std::lround(2 * x / 8.7f)));
        for (int i = 0; i < trees; ++i) { // street trees in cast-iron grates, one shifted clear of the lobby
            float u = (i - .5f * (trees - 1)) * 8.4f;
            if (std::abs(u) < 2) u += 2.2f;
            f.box({u, 2.7f, top + .014f}, {1.25f, 1.25f, .025f}, bronze, .004f);
            for (int j = -4; j <= 4; ++j) f.box({u + j * .13f, 2.7f, top + .028f}, {.03f, 1.15f, .006f}, kit.mat.dark);
            tree(key.child("tree", i), {u, y + 2.7f, ground}, 5.6f, bark, locust, .8f * (1 - .9f * float(env.season < .12f)));
        }
        for (float u : {-4.2f, 9.8f}) // hoop bicycle racks
            for (int j = 0; j < 3; ++j) {
                auto h = f.as(rail).offset(u + j * .75f, 2.75f, 0);
                for (float v : {-.3f, .3f}) h.rod({0, v, top - .05f}, {0, v, 1}, .025f, steel, 10);
                h.rod({0, -.3f, 1}, {0, .3f, 1}, .025f, steel, 10);
            }
        for (float u : {-7.2f, 4.9f}) { // precast planters by the shopfronts
            f.as(kit.parts.trim).box({u, .75f, top + .28f}, {1.5f, .55f, .55f}, precast, .03f);
            f.as(kit.parts.ground).box({u, .75f, top + .55f}, {1.36f, .42f, .03f}, mat_id(B::DampSoil));
            for (int j = 0; j < 4; ++j) {
                Rng r(key.child("pot", j + mm(u + 9)));
                float size = r.range(.42f, .58f);
                plant(j % 2 ? boxwood : nandina, r, {u + (j - 1.5f) * .33f, y + .75f, top + .51f}, size, size);
            }
        }
        for (float s : {-1.f, 1.f})
            paving(f.offset(s * x, -y, 0).local(Mat4::rotation_z(-s * kHalfPi)), key.child("side walk", s > 0), plot(-y, y, .06f, 1.2f), .09f, {1.6f, 1.14f}, slab, .2f);
        // Alley apron with refuse containers
        auto a = f.offset(0, -2 * y, 0).local(Mat4::rotation_z(kPi)).lifted(.8f);
        asphalt(a.offset(0, .02f, 0), 2 * reach, 3, .075f, .15f);
        for (int i = 0; i < 2; ++i) {
            Id shell = i ? canvas : panel;
            auto b = a.as(rail).offset(3.7f + i * 1.95f, 1.15f, .08f).local(Mat4::rotation_z(Rng(key.child("bin", i)).range(-.08f, .08f)));
            b.box({0, 0, .72f}, {1.8f, 1.15f, 1.15f}, shell, .02f);
            for (int k = -3; k <= 3; ++k) b.box({k * .27f, .59f, .7f}, {.05f, .05f, 1.05f}, shell, .006f);
            for (float s : {-1.f, 1.f}) {
                b.local(Mat4::rotation_x(-.07f)).box({s * .45f, 0, 1.35f}, {.88f, 1.2f, .05f}, kit.mat.rubber, .015f);
                b.box({s * .96f, 0, .85f}, {.12f, .7f, .12f}, shell, .01f);
                for (float v : {-.42f, .42f}) b.rod({s * .72f - .04f, v, .08f}, {s * .72f + .04f, v, .08f}, .08f, kit.mat.rubber, 12);
            }
        }
        // The feathered edge stays behind the curb, because the carriageway lies at grade.
        add_feathered_apron(kit, plot(-reach, reach, -y - 3, y + 2.6f), {.cover = ApronCover::Turf, .margin = .8f, .cell = .2f, .grass = .1f});
    }

    bool build() {
        auto& m = kit.materials;
        m.tune(kit.mat.concrete, [&](PhysicalMaterial& c) { c.reflectance = m.get(precast).reflectance; });
        m.tune(kit.mat.mortar, [](PhysicalMaterial& c) { c.reflectance = Spectrum12::from_rgb_and_nir({.135f, .128f, .115f}, .17f); });
        add_foundation_skirt(kit, plot(-x, x, -y, y), .1f, .9f, 0);
        auto f = kit.group("Floor plates", kit.parts.interior).under(.03f);
        for (int k = 1; k < floors; ++k) f.box({0, 0, kPodium + (k - 1) * storey - .2f}, {2 * x - .5f, 2 * y - .5f, .24f}, kit.mat.plaster);
        street_front();
        flank(1);
        flank(3);
        alley_front();
        roofs();
        if (context) streetscape();
        add_flatten_cutout(asset, context ? plot(-x - 2, x + 2, -y - 4, y + 6.1f) : plot(-x, x, -y, y), 0, 0, 2.5f);
        return close(900 * p.width * p.depth * floors, .48f * deck, std::max(48.f, 2.4f * deck));
    }
};

bool generate(Seed seed, const AssetParams& in, const EnvState& env, AssetGeometry& out) {
    out = {};
    out.asset_name = "midrise_residential_tower";
    out.category = "building.residential";
    MaterialKit m(out);
    m.finish(B::WeatheredRedBrick, "umber_wirecut_brick", {.155f, .073f, .05f}, .22f, .8f);
    m.finish(B::LimeMortar, "acid_etched_precast", {.4f, .37f, .305f}, .43f, .78f);
    auto p = StructureParams::from_asset_params(
        in, {.width = 26, .depth = 16, .stories = 6, .eave_height = 19.85f, .ridge_height = 20.9f, .roof_type = RoofType::Parapet, .foundation_height = .15f,
             .wall_material = "umber_wirecut_brick", .roof_material = "membrane", .trim_material = "acid_etched_precast", .roof_hvac = 1},
        {.width = {23, 60}, .depth = {14, 40}, .stories = {3, 14}, .eave_height = {9.8f, 46}});
    return Midrise(out, p, seed, env).build();
}
} // namespace

SIERRA_DEFINE_ASSET("midrise_residential_tower", "building.residential",
                    "Brick and precast condominium midrise with shopfronts, glazed balconies and a serviced roof", generate)
