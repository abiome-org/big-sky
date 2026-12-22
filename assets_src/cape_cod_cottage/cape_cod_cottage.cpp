#include "sierra/structure_gen.hpp"

namespace {
using namespace sierra;
using namespace sierra::structgen;
using M = MaterialId;
using B = BuiltinMaterial;
using D = MicroDetailType;
constexpr Vec3 X{1, 0, 0}, Y{0, 1, 0}, Z{0, 0, 1};

Mat4 at(Vec3 p) { return Mat4::translation(p); }
Vec3 radial(float a) { return {std::cos(a), std::sin(a), 0}; }

// The house's own finishes. Registered by name, they can be the defaults of wall_material and roof_material.
void stock(AssetGeometry& a, B base, const char* name, Vec3 rgb, float nir, float rough, D detail, float bump, float scale) {
    MaterialKit kit(a);
    kit.tune(kit.finish(base, name, rgb, nir, rough), [&](PhysicalMaterial& m) {
        m.micro_detail = detail;
        m.bump_strength = bump;
        m.bump_scale = scale;
    });
}
// A stock finish does not imply a covering, so the house names its own.
Covering covering(const StructureParams& p, const char* key, const std::string& material, Covering own) {
    return p.has(key) ? covering_of(material) : own;
}
// Accent colours scale like wall_r/g/b.
Vec3 dyed(const AssetParams& in, const std::string& key, Vec3 rgb) {
    return apply_tint(rgb, {in.get_float(key + "_r", 1), in.get_float(key + "_g", 1), in.get_float(key + "_b", 1)});
}
M paint(StructureKit& kit, const char* name, Vec3 rgb, float nir, float rough) {
    M id = kit.materials.finish(B::DarkPaintedWood, name, rgb, nir, rough);
    kit.materials.tune(id, [](PhysicalMaterial& m) {
        m.micro_detail = D::StuccoTrowel;
        m.bump_strength = .03f;
        m.bump_scale = 300;
    });
    return id;
}
// Storey count, read from the measured height when only that is known.
float storeys(const StructureParams& p, float nominal) {
    if (p.has("stories") || !p.has("eave_height")) return std::max(1.f, p.stories);
    return std::max(1.f, std::round((p.eave_height - p.foundation_height) / nominal));
}
// The meshes grew by doubling, and a tile holds many houses.
bool seal(StructureKit& kit, float mass) {
    bool built = kit.finish(mass);
    for (auto fit = [](auto&... v) { (v.shrink_to_fit(), ...); }; auto& m : kit.asset.meshes)
        fit(m.positions, m.normals, m.uvs, m.tangents, m.attrs, m.indices, m.face_materials, m.face_parts);
    return built;
}
void recolor(StructureKit& kit, M id, Vec3 rgb, float nir) {
    kit.materials.tune(id, [&](PhysicalMaterial& m) { m.reflectance = Spectrum12::from_rgb_and_nir(rgb, nir); });
}

// Individually poured pads with tooled joints. The base reaches below grade.
void slabs(const StructureKit& kit, Frame f, Rect2D r, int cols, int rows, float top, Seed key) {
    Vec2 s = r.size(), c = r.center();
    f.box({c.x, c.y, top / 2 - .11f}, {s.x - .03f, s.y - .03f, top + .16f}, kit.mat.mortar);
    for (int j = 0; j < rows; ++j)
        for (int i = 0; i < cols; ++i) {
            Rng rng(key.child("slab", j).child(i));
            float dx = s.x / cols, dy = s.y / rows, tint = rng.range(-.35f, .3f), sink = rng.range(0, .006f);
            f.box({r.lo.x + (i + .5f) * dx, r.lo.y + (j + .5f) * dy, top - .1f - sink}, {dx - .012f, dy - .012f, .2f},
                  kit.mat.concrete, .006f, tint);
        }
}
// Level turf around the house in the preview scene, and a graded pad in any scene.
void settle(StructureKit& kit, const Rect2D& lot, float target) {
    auto& hint = kit.asset.terrain_hint;
    hint.relief_amplitude = 0;
    hint.slope_deg = .5f;
    hint.ground_material = hint.accent_material = mat_id(B::MossLichen);
    hint.accent_radius = 13;
    hint.patch_radius = 42;
    hint.preferred_target_z = target;
    hint.preferred_camera_dist = 20;
    add_flatten_cutout(kit.asset, lot, 0, .3f, 3);
}
void lantern(const StructureKit& kit, Frame wall, M iron) {
    auto a = wall.as(kit.parts.door);
    a.box({0, .1f, .01f}, {.1f, .2f, .02f}, iron, .004f);
    a.beam({0, .14f, .01f}, {0, .2f, .11f}, .014f, .014f, iron, X);
    for (auto [y, w, h] : {std::array{.165f, .15f, .018f}, {.19f, .09f, .04f}, {-.09f, .11f, .014f}})
        a.box({0, y, .12f}, {w, h, w}, iron, .003f);
    for (float x : {-.055f, .055f})
        for (float z : {.065f, .175f}) a.box({x, .035f, z}, {.012f, .25f, .012f}, iron);
    a.box({0, .03f, .12f}, {.04f, .13f, .04f}, kit.mat.curtain, .01f);
}
void vent(const StructureKit& kit, Vec3 p, float height, float radius, Frame f) {
    f.rod(p - Z * .15f, p + Z * height, radius, kit.mat.flashing, 14);
    f.rod(p - Z * .03f, p + Z * .09f, radius * 2.1f, kit.mat.flashing, 14, 0, .55f);
}
// Hides parts of a roof from the clutter layout. A zero normal passes none of its slope tests.
RoofSurface keep_clear(const RoofSurface& roof, std::vector<Rect2D> blocked) {
    auto open = roof;
    open.n = [n = roof.n, blocked = std::move(blocked)](float x, float y) {
        bool hit = std::any_of(blocked.begin(), blocked.end(), [&](const Rect2D& r) { return r.contains({x, y}); });
        return hit ? Vec3{} : n(x, y);
    };
    return open;
}

// Covered porch across the street face, for footprints that report a porch_depth.
void veranda(StructureKit& kit, float width, float x, float face, float limit, float door, Covering cover) {
    auto& p = kit.params;
    float floor = p.foundation_height - .03f, deep = p.porch_depth, edge = face + deep;
    float top = std::min(floor + 2.6f + .2f * deep, limit), head = std::max(floor + 2.12f, top - .2f * deep);
    auto f = kit.group("Porch", kit.parts.frame), site = f.offset(x, 0, 0);
    site.as(kit.parts.foundation).box({0, face + deep / 2, floor / 2 - .3f}, {width, deep, floor + .54f}, kit.mat.concrete);
    for (int i = 0, n = std::max(1, int(width / .14f)); i < n; ++i)
        site.box({width * ((i + .5f) / n - .5f), face + deep / 2, floor}, {width / n - .005f, deep + .04f, .03f}, kit.mat.board,
                 .003f, .4f * gradient_noise(kit.phase + X * (i * 1.7f)));
    int bays = std::max(2, int(std::lround(width / 2.6f)));
    auto blocks = [&] {
        for (int i = 0; i <= bays; ++i)
            if (std::abs(x + (width - .16f) * (float(i) / bays - .5f) - door) < .75f) return true;
        return false;
    };
    for (int i = 0; i < 3 && blocks(); ++i) ++bays; // no post in front of the door
    for (int i = 0; i <= bays; ++i) {
        float u = (width - .16f) * (float(i) / bays - .5f);
        site.box({u, edge - .1f, (floor + head) / 2}, {.13f, .13f, head - floor}, kit.mat.trim, .008f);
        for (float z : {floor + .08f, head - .22f}) site.box({u, edge - .1f, z}, {.18f, .18f, .09f}, kit.mat.trim, .01f);
    }
    site.box({0, edge - .1f, head - .08f}, {width, .12f, .18f}, kit.mat.trim, .005f);
    RoofSpec shed{.type = RoofType::Shed, .width = width, .depth = deep, .eave_z = head, .ridge_z = std::max(top, head + .05f)};
    shed.overhang = shed.rake = .2f;
    shed.fascia = .14f;
    shed.downspouts = false;
    shed.covering = cover;
    add_roof_envelope(kit, site.offset(0, face + deep / 2, 0), shed, kit.seed.child("porch"));
    for (int i = 0, n = int(std::ceil(floor / .19f)); i < n; ++i)
        slabs(kit, f.as(kit.parts.stairs), {{door - .9f, edge + .3f * i}, {door + .9f, edge + .3f * (i + 1)}}, 1, 1,
              floor * (1 - float(i + 1) / (n + 1)), kit.seed.child("porch step", i));
}

// Half-spaces (n, d) with dot(n, p) <= d inside.
using Solid = std::vector<Vec4>;
Solid block(Vec3 lo, Vec3 hi) {
    return {{-1, 0, 0, -lo.x}, {1, 0, 0, hi.x}, {0, -1, 0, -lo.y}, {0, 1, 0, hi.y}, {0, 0, -1, -lo.z}, {0, 0, 1, hi.z}};
}
// The space under a flat-faced roof, sampled face by face. `shift` moves each face along its normal.
Solid under_roof(Frame site, const RoofSurface& roof, const std::function<float(Vec3)>& shift) {
    Solid out;
    for (int i = 0; i < 81; ++i) {
        Vec2 q = roof.bounds.lo + roof.bounds.size() * Vec2{(i % 9 + .37f) / 9, (i / 9 + .41f) / 9};
        Vec3 n = site.xf.transform_vector(roof.n(q.x, q.y));
        float d = dot(n, site.xf.transform_point({q.x, q.y, roof.z(q.x, q.y)})) + shift(n);
        if (std::none_of(out.begin(), out.end(), [&](Vec4 h) { return length(Vec3{h.x, h.y, h.z} - n) < 1e-3f; }))
            out.push_back({n.x, n.y, n.z, d});
    }
    return out;
}
// Cut a convex solid out of a mesh, so that crossing roofs meet in clean valleys and windows see past them.
void carve(Mesh& m, const Solid& solid) {
    using Loop = std::vector<uint32_t>;
    auto split = [&](const Loop& loop, Vec4 h, float side) {
        Loop out;
        for (size_t i = 0; i < loop.size(); ++i) {
            uint32_t a = loop[i], b = loop[(i + 1) % loop.size()];
            float da = side * (dot({h.x, h.y, h.z}, m.positions[a]) - h.w), db = side * (dot({h.x, h.y, h.z}, m.positions[b]) - h.w);
            if (da <= 0) out.push_back(a);
            if (!(da < 0 && db > 0) && !(da > 0 && db < 0)) continue;
            float t = da / (da - db);
            out.push_back(m.positions.size());
            m.positions.push_back(lerp(m.positions[a], m.positions[b], t));
            m.normals.push_back(normalize(lerp(m.normals[a], m.normals[b], t)));
            m.tangents.push_back(Vec3(m.tangents[a]));
            m.uvs.push_back(m.uvs[a] + (m.uvs[b] - m.uvs[a]) * t);
            m.attrs.push_back(SurfaceAttrs(m.attrs[a]));
        }
        return out;
    };
    Mesh old;
    std::swap(old.indices, m.indices);
    std::swap(old.face_materials, m.face_materials);
    std::swap(old.face_parts, m.face_parts);
    for (size_t t = 0; t < old.triangle_count(); ++t) {
        Loop inside(old.indices.begin() + 3 * t, old.indices.begin() + 3 * t + 3);
        std::vector<Loop> kept{inside};
        bool apart = std::any_of(solid.begin(), solid.end(), [&](Vec4 h) {
            return std::all_of(inside.begin(), inside.end(), [&](uint32_t i) { return dot({h.x, h.y, h.z}, m.positions[i]) >= h.w; });
        });
        if (!apart) {
            std::vector<Loop> outside;
            for (size_t i = 0; i < solid.size() && inside.size() > 2; ++i) {
                outside.push_back(split(inside, solid[i], -1));
                inside = split(inside, solid[i], 1);
            }
            if (inside.size() > 2) kept = std::move(outside);
        }
        for (auto& q : kept)
            for (size_t i = 2; i < q.size(); ++i) {
                Vec3 o = m.positions[q[0]];
                if (length_sq(cross(m.positions[q[i - 1]] - o, m.positions[q[i]] - o)) < 1e-14f) continue;
                m.indices.insert(m.indices.end(), {q[0], q[i - 1], q[i]});
                m.face_materials.push_back(old.face_materials[t]);
                m.face_parts.push_back(old.face_parts[t]);
            }
    }
}

// Paving, beds, shrubs and turf on a lot that grows with site_context. Whatever falls outside the lot is clipped.
struct Yard {
    struct Foliage {
        M mat;
        float length, width, stem;
        int leaves;
        float droop = .25f, spread = .75f;
        M flower = 0;
        float bloom = 0;
    };
    StructureKit& kit;
    Rect2D lot;
    AssetGeometry& out = kit.asset;
    const Seed seed = kit.seed;
    const EnvState& env = kit.env;
    PartId paving = out.register_part("Drive and walks", "ground.paving");
    PartId litter = out.register_part("Mulch and gravel", "ground.litter");
    PartId shrubs = out.register_part("Shrubs and trees", "vegetation.shrub");
    Frame ground = kit.group("Yard", paving);
    std::vector<Rect2D> bare{}; // no turf here

    static Rect2D scaled(const Rect2D& house, const Rect2D& full, float extent) {
        return {house.lo + (full.lo - house.lo) * extent, house.hi + (full.hi - house.hi) * extent};
    }
    bool fit(Rect2D& r) const {
        r = {{std::max(r.lo.x, lot.lo.x), std::max(r.lo.y, lot.lo.y)}, {std::min(r.hi.x, lot.hi.x), std::min(r.hi.y, lot.hi.y)}};
        return std::min(r.size().x, r.size().y) > .3f;
    }
    void pave(Rect2D r, int cols, int rows, float top, Seed key) {
        if (!fit(r)) return;
        slabs(kit, ground, r, cols, rows, top, key);
        bare.push_back(r);
    }

    float leafage(bool evergreen) const {
        float held = evergreen ? 1.f : smoothstep(.1f, .24f, env.season) * (1 - smoothstep(.82f, .95f, env.season));
        return held * (1 - .9f * env.burn_severity) * (1 - .35f * env.wind_damage);
    }
    M look(const char* base, Vec3 rgb, float nir, float rough) {
        M id = kit.materials.named(base);
        kit.materials.tune(id, [&](PhysicalMaterial& m) {
            m.reflectance = Spectrum12::from_rgb_and_nir(rgb, nir);
            m.roughness = rough;
            m.weathering_tint = rgb * .45f + Vec3{.035f, .031f, .022f};
        });
        return id;
    }
    M leaf(Vec3 rgb, float nir, float coat = .24f) {
        M id = look("turfgrass", rgb, nir, .5f);
        kit.materials.tune(id, [&](PhysicalMaterial& m) {
            m.transmittance = Spectrum12::from_rgb_and_nir({rgb.x * .75f, rgb.y * .85f, rgb.z * .4f}, .36f);
            m.coat_weight = coat;
            m.coat_roughness = .15f;
            m.bump_scale = 60;
        });
        return id;
    }
    uint32_t sprig(Seed key, const Foliage& f) {
        Prototype p;
        p.name = "Leafy shoot";
        auto& stem = p.curves.emplace_back();
        stem.type = CurveSet::CurveType::RoundBSpline;
        stem.material = kit.mat.timber;
        stem.part = shrubs;
        float lean = Rng(key.child("stem")).range(-.2f, .2f);
        auto axis = [&](float t) { return Vec3{lean * t * t, .1f * t * t, t} * f.stem; };
        stem.add_strand({axis(0), axis(.35f), axis(.7f), axis(1)}, {.0035f, .0028f, .002f, .001f});
        auto& m = p.meshes.emplace_back();
        m.default_material = f.mat;
        m.default_part = shrubs;
        for (int i = 0; i < f.leaves; ++i) {
            Rng rng(key.child("leaf", i));
            float t = (i + .6f) / f.leaves, yaw = i * 2.39996f + rng.range(-.4f, .4f);
            float rise = rng.range(.1f, .8f) + .5f * t, size = f.length * rng.range(.7f, 1.15f);
            float half = f.width * size / f.length * .5f, cup = size * rng.range(.04f, .12f);
            Vec3 way = normalize(radial(yaw) * f.spread + Z * rise), side = normalize(cross(Z, way)), up = cross(way, side);
            Vec3 root = axis(t), mid = root + way * (size * .5f) + up * (size * .06f);
            uint32_t k = m.positions.size();
            for (Vec3 v : {root, mid - side * half + up * cup, mid, mid + side * half + up * cup,
                           root + way * size - Z * (f.droop * size)})
                m.positions.push_back(v);
            for (float v : {0.f, .5f, .5f, .5f, 1.f}) m.uvs.push_back({.5f, v});
            for (float s : {0.f, .3f, 0.f, -.3f, 0.f}) m.normals.push_back(normalize(up + side * s));
            SurfaceAttrs a;
            a.color_jitter = rng.range(-.7f, .5f) + .25f * t;
            m.attrs.resize(k + 5, a);
            m.indices.insert(m.indices.end(), {k, k + 2, k + 1, k, k + 3, k + 2, k + 1, k + 2, k + 4, k + 2, k + 3, k + 4});
        }
        Rng rng(key.child("head"));
        if (f.flower && rng.chance(f.bloom)) {
            // A rounded head of small four-petal florets.
            m.face_materials.assign(m.triangle_count(), f.mat);
            for (int i = 0; i < 46; ++i) {
                Vec3 n = rng.unit_sphere();
                n.z = std::abs(n.z) * 1.2f - .2f;
                Basis b = Basis::from_normal(n);
                Vec3 c = axis(1) + b.normal * (.058f + .01f * rng.uniform()) + Z * .02f;
                float size = rng.range(.013f, .019f), tint = rng.range(-.8f, .6f);
                uint32_t k = m.positions.size();
                for (Vec3 v : {b.tangent, b.bitangent, -b.tangent, -b.bitangent}) {
                    m.positions.push_back(c + v * size);
                    m.normals.push_back(b.normal);
                    m.uvs.push_back({.5f, .8f});
                }
                SurfaceAttrs a;
                a.color_jitter = tint;
                m.attrs.resize(k + 4, a);
                m.indices.insert(m.indices.end(), {k, k + 1, k + 2, k, k + 2, k + 3});
                m.face_materials.resize(m.face_materials.size() + 2, f.flower);
            }
        }
        return out.add_prototype(std::move(p));
    }
    // A domed shrub of unit radius: ribs from the crown, shoots on the shell.
    InstanceGroup shrub(Seed key, std::span<const uint32_t> shoots, int count, float ragged, float foliage, float scale) {
        Prototype p;
        p.name = "Garden shrub";
        auto& ribs = p.curves.emplace_back();
        ribs.type = CurveSet::CurveType::RoundBSpline;
        ribs.material = kit.mat.timber;
        ribs.part = shrubs;
        for (uint32_t s : shoots) p.sub_instances.push_back({s, {}, {}});
        for (int i = 0; i < count; ++i) {
            Rng rng(key.child("shoot", i));
            float z = 1 - 1.15f * (i + .5f) / count, reach = 1 - ragged * rng.uniform();
            float lump = 1 + .16f * gradient_noise(radial(i * 2.39996f) * 1.7f + Z * (z * 2 + 9));
            Vec3 dir = radial(i * 2.39996f) * std::sqrt(std::max(0.f, 1 - z * z)) + Z * z;
            Vec3 tip = Vec3{dir.x, dir.y, .52f + .5f * dir.z} * (reach * lump);
            tip.z = std::max(.04f, tip.z);
            float yaw = rng.range(0, kTwoPi), size = rng.range(.8f, 1.2f), shade = rng.range(.72f, 1.18f);
            if (i % 9 == 0) ribs.add_strand({{0, 0, -.05f}, tip * .3f + Z * .06f, tip * .75f, tip}, {.011f, .008f, .005f, .003f});
            if (rng.uniform() > foliage) continue;
            Basis b = Basis::from_normal(dir + Z * .55f);
            InstanceState st;
            st.tint_scale = Vec3(shade * (.7f + .3f * reach));
            p.sub_instances[i % shoots.size()].add(Mat4::from_basis(b.tangent, b.bitangent, b.normal, tip * .94f) *
                                                       Mat4::rotation_z(yaw) * Mat4::scale(size * scale), st);
        }
        return {out.add_prototype(std::move(p)), {}, {}};
    }
    void plant(InstanceGroup& group, Vec2 p, float radius, float height) {
        if (!lot.contains(p)) return;
        Rng rng(seed.child("plant", uint64_t((p.x + 60) * 1000 + (p.y + 60) * 7)));
        float yaw = rng.range(0, kTwoPi), size = rng.range(.92f, 1.08f), shade = rng.range(.85f, 1.12f);
        InstanceState st;
        st.tint_scale = Vec3(shade);
        group.add(at({p.x, p.y, .03f}) * Mat4::rotation_z(yaw) * Mat4::scale(Vec3{radius, radius, height} * size), st);
    }
    void place(std::span<InstanceGroup> groups) {
        for (auto& g : groups)
            if (g.count()) out.instances.push_back(std::move(g));
    }

    uint32_t scraps(Seed key, M mat, Vec3 size, int count) {
        Prototype p;
        p.name = "Loose ground cover";
        Frame f{p.meshes.emplace_back(), litter};
        for (int i = 0; i < count; ++i) {
            Rng rng(key.child("scrap", i));
            Vec2 d = rng.disk() * .17f;
            float z = rng.range(-.012f, .014f), yaw = rng.range(0, kPi), tilt = rng.range(-.45f, .45f);
            float l = size.x * rng.range(.5f, 1.4f), w = size.y * rng.range(.6f, 1.3f), tint = rng.range(-1, 1);
            f.local(at({d.x, d.y, z}) * Mat4::rotation_z(yaw) * Mat4::rotation_x(tilt)).box({}, {l, w, size.z}, mat, size.z * .3f, tint);
        }
        return out.add_prototype(std::move(p));
    }
    // Crowned planting bed with an irregular spade edge and loose cover on top.
    void bed(Rect2D r, Seed key, M mat, uint32_t chips) {
        if (!fit(r)) return;
        Vec2 s = r.size();
        ground.as(litter).add(make_grid(std::max(4, int(s.x / .1f)), std::max(4, int(s.y / .1f)), mat, litter, [&](float u, float v) {
            float x = r.lo.x + s.x * u, y = r.lo.y + s.y * v;
            float edge = std::min({u * s.x, (1 - u) * s.x, v * s.y, (1 - v) * s.y});
            float n = gradient_noise(Vec3{x, y, 3} * 2.3f), fine = gradient_noise(Vec3{x, y, 8} * 14.f);
            return Vec3{x + .05f * n, y + .05f * fine, -.07f + (.13f + .03f * n + .018f * fine) * smoothstep(0, .16f, edge)};
        }));
        InstanceGroup g{chips, {}, {}};
        for (int i = 0; i < int(s.x * s.y * 34); ++i) {
            Rng rng(key.child("chips", i));
            float x = rng.range(r.lo.x + .06f, r.hi.x - .06f), y = rng.range(r.lo.y + .06f, r.hi.y - .06f);
            float yaw = rng.range(0, kTwoPi), shade = rng.range(.6f, 1.25f);
            InstanceState st;
            st.tint_scale = Vec3(shade);
            g.add(at({x, y, .055f}) * Mat4::rotation_z(yaw), st);
        }
        out.instances.push_back(std::move(g));
        bare.push_back(r);
    }
    uint32_t turf(Seed key, float tall, int blades) {
        Prototype p;
        p.name = "Turf";
        p.curves.resize(2);
        for (auto& c : p.curves) c.part = kit.parts.grass;
        p.curves[0].material = green;
        p.curves[1].material = mat_id(B::DryGrass);
        float straw = .025f + .3f * smoothstep(.7f, .95f, env.season) + .5f * env.burn_severity;
        for (int i = 0; i < blades; ++i) {
            Rng rng(key.child("blade", i));
            Vec2 d = rng.disk() * .2f;
            float h = tall * rng.range(.55f, 1.15f), bow = rng.range(.15f, .8f), w = rng.range(.0014f, .0028f);
            float tint = rng.range(-.8f, .7f);
            bool dry = rng.chance(straw);
            Vec3 root{d.x, d.y, -.012f}, lean = radial(i * 2.39996f) * (h * bow);
            p.curves[dry].add_strand({root, root + Z * (h * .6f) + lean * .25f, root + Z * h + lean}, {w, w * .8f, .0002f}, tint);
        }
        return out.add_prototype(std::move(p));
    }
    M green = kit.materials.named("turfgrass");
    // Mown turf that thins out toward the edge of the lot.
    void lawn(float density) {
        M thatch = look("sierra_soil", lerp(Vec3{.055f, .083f, .027f}, Vec3{.095f, .092f, .036f}, smoothstep(.66f, .82f, env.season)), .43f, .95f);
        kit.materials.tune(thatch, [](PhysicalMaterial& m) { m.micro_detail = D::FoliageNeedle; });
        auto grade = [&](float x, float y) { return geom_ops::sample_terrain_height(x, y, out.terrain_hint, out.cutouts, seed); };
        auto inset = [&](Vec2 p) { return std::min({p.x - lot.lo.x, lot.hi.x - p.x, p.y - lot.lo.y, lot.hi.y - p.y}); };
        Vec2 s = lot.size();
        PartId part = kit.parts.grass;
        kit.group("Lawn", part).add(make_grid(int(s.x / .25f), int(s.y / .25f), thatch, part, [&](float u, float v) {
            Vec3 p{lot.lo.x + s.x * u, lot.lo.y + s.y * v, 0};
            float ragged = inset({p.x, p.y}) + .45f * gradient_noise(p * 1.9f) + .5f * gradient_noise(p * .6f);
            p.z = grade(p.x, p.y) + lerpf(-.05f, .014f, smoothstep(0, .9f, ragged));
            return p;
        }));
        std::array<InstanceGroup, 3> g;
        for (int i = 0; i < 3; ++i) g[i].prototype_index = turf(seed.child("turf", i), .062f, 110);
        for (int i = 0; i < int(s.x * s.y * density); ++i) {
            Rng rng(seed.child("sod", i));
            float x = rng.range(lot.lo.x, lot.hi.x), y = rng.range(lot.lo.y, lot.hi.y);
            float keep = rng.uniform(), yaw = rng.range(0, kTwoPi), size = rng.range(.85f, 1.2f), shade = rng.range(.8f, 1.15f);
            float patch = gradient_noise(Vec3{x, y, 0} * .7f);
            if (keep > smoothstep(0, 1.6f, inset({x, y}) + .6f * patch)) continue;
            if (std::any_of(bare.begin(), bare.end(), [&](const Rect2D& r) { return r.contains({x, y}, .13f); })) continue;
            InstanceState st;
            st.tint_scale = Vec3{.76f + .1f * patch, 1.12f, .82f} * shade;
            g[i % 3].add(at({x, y, grade(x, y)}) * Mat4::rotation_z(yaw) * Mat4::scale({size, size, size * (1 + .35f * patch)}), st);
        }
        place(g);
    }
};

// Shingled Cape Cod cottage, 10.5 x 7.5 m, facing +Y, with one gabled dormer per five metres of front.
struct Cape {
    StructureKit& kit;
    const AssetParams& in;
    const StructureParams& p = kit.params;
    const Seed seed = kit.seed;
    static constexpr float half = .78f, lap = .17f, pitch = .92f; // dormer half width, eave and slope
    const float x = p.width / 2, y = p.depth / 2, ground = p.foundation_height, front = y + p.porch_depth;
    const float levels = storeys(p, 2.86f), storey = (p.eave_height - ground) / levels, glass = p.window_ratio / .18f;
    const int floors = int(levels + .3f);
    const float side = p.width / 10.5f; // spacing along the rear
    const RoofSpec roof = covered();
    const RoofSurface top = roof_surface(roof);
    const float soffit = top.z(0, y + roof.overhang) - roof.fascia;
    const Covering siding = covering(p, "wall_material", p.wall_material, Covering::Shingle);
    // The dormers grow out of the front slope at `face` and stay below the ridge.
    const float face = y - 1.03f, foot = top.z(0, face), cornice = foot + 1.17f, crown = cornice + (half + lap) * pitch;
    const bool dormered = glass > .05f && face > 1 && top.z(0, .3f) > crown + .1f && foot > p.eave_height + .5f;
    const M white = kit.mat.trim;
    const M enamel = paint(kit, "cape/blue_enamel", dyed(in, "door", {.035f, .072f, .115f}), .17f, .42f);
    const M iron = paint(kit, "cape/black_iron", {.022f, .021f, .02f}, .04f, .42f);

    RoofSpec covered() const {
        auto r = RoofSpec::from(p);
        r.covering = covering(p, "roof_material", p.roof_material, Covering::Shake);
        r.overhang = .24f;
        r.rake = .16f;
        r.fascia = .15f;
        return r;
    }
    WindowSpec six(float w, float h, bool shutters = false) const {
        WindowSpec s{.width = clampf(w * glass, .5f, 1.15f), .height = std::min(h, storey - 1.3f), .columns = 3, .casing = .105f};
        s.shutter = shutters ? .3f : 0;
        s.shutter_material = enamel;
        return s;
    }
    void walls() {
        auto site = kit.group("Walls", kit.parts.wall);
        for (auto face_of : kWallSides) {
            bool street = face_of == WallSide::Front, rear = face_of == WallSide::Rear;
            auto f = wall_frame(site, roof, face_of);
            std::vector<Opening> o;
            std::vector<float> row;
            if (street) {
                for (float s : {-1.f, 1.f})
                    for (float u = 2.08f; u < x - .7f; u += 1.87f) row.push_back(s * u);
                o.push_back({Opening::Kind::Void, Rect2D::at(0, ground, 1.02f, 2.14f)});
            } else if (rear) {
                row = {-3.7f * side, 2.3f * side, 3.9f * side};
                o.push_back(door_opening(-1.55f * side, ground, {.width = .94f, .height = 2.1f, .leaf = DoorLeaf::Glazed, .casing = .13f, .hinge_left = false, .material = enamel}));
            } else {
                row = {-.247f * p.depth, .247f * p.depth};
                // Bedroom pair in the gable, where the slopes clear the rooms behind it.
                for (float u : {-.67f, .67f})
                    if (glass > .05f && top.z(x - .1f, 1.5f) > p.eave_height + 1.9f) o.push_back(window_opening(u, p.eave_height + .53f, six(.8f, 1.24f)));
            }
            for (int k = 0; glass > .05f && k < floors; ++k) {
                for (float u : row) o.push_back(window_opening(u, ground + k * storey + .7f, six(.88f, 1.44f, street)));
                if (!rear) continue;
                auto sink = six(.8f, .98f);
                sink.cover = WindowCover::Blind;
                o.push_back(window_opening(.35f * side, ground + k * storey + 1.14f, sink));
            }
            add_wall(kit, f, seed.child("wall", int(face_of)), roof_wall_area(roof, face_of, ground - .06f),
                     {.material = kit.mat.wall, .covering = siding, .corner_board = .13f}, o);
            if (street || rear) f.as(kit.parts.trim).box({0, soffit - .07f, .02f}, {p.width, .2f, .044f}, white, .004f);
            if (street) entry(f.offset(0, ground, 0));
        }
    }
    void entry(Frame f) {
        constexpr float w = 1.02f, h = 2.14f;
        auto t = f.as(kit.parts.trim);
        for (float s : {-1.f, 1.f}) {
            t.box({s * (w / 2 + .065f), h / 2, .026f}, {.14f, h, .06f}, white, .005f);
            t.box({s * (w / 2 - .01f), h / 2, -.07f}, {.03f, h, .2f}, white);
        }
        t.box({0, h - .01f, -.07f}, {w, .03f, .2f}, white);
        if (ground + h + .25f < soffit) {
            t.box({0, h + .1f, .03f}, {w + .3f, .2f, .07f}, white, .005f);
            t.box({0, h + .215f, .06f}, {w + .42f, .04f, .14f}, white, .01f);
        }
        t.box({0, 1.86f, -.05f}, {w, .05f, .1f}, white, .004f);
        t.box({0, .015f, -.01f}, {w, .03f, .24f}, kit.mat.timber, .004f);
        add_door_assembly(kit, f.offset(0, .02f, 0), seed.child("door"), {.width = .99f, .height = 1.82f, .casing = 0, .header = Header::None, .material = enamel});
        add_recessed_window(kit, f.offset(0, 1.88f, 0), seed.child("transom"),
                            {.width = .99f, .height = .25f, .sash = Sash::Fixed, .columns = 4, .rows = 1, .casing = .002f, .header = Header::None, .cover = WindowCover::None});
        lantern(kit, f.offset(-.86f, 1.62f, .02f), iron);
    }
    // Where the front slope reaches a height.
    float reach(float z) const {
        float low = 0, high = face;
        for (int i = 0; i < 24; ++i) (top.z(0, (low + high) / 2) > z ? low : high) = (low + high) / 2;
        return high;
    }
    // A gabled box run back into the front slope. Whatever lies under the main roof is cut away, and the slope is
    // opened inside the box so that the window looks into a room.
    void dormer(Mesh& slope, float cx, Seed key) {
        float back = reach(crown) - .3f, long_ = face - back;
        RoofSpec cap{.type = RoofType::Gable, .width = long_, .depth = 2 * half, .eave_z = cornice + lap * pitch, .ridge_z = cornice + (half + lap) * pitch};
        cap.overhang = lap;
        cap.rake = .2f;
        cap.fascia = .11f;
        cap.gutter = Gutter::None;
        cap.covering = roof.covering;
        auto f = kit.group("Dormer", kit.parts.wall);
        auto g = f.offset(cx, (face + back) / 2, 0).local(Mat4::rotation_z(-kHalfPi)); // local -X faces the street
        WindowSpec w{.width = .84f, .height = 1.02f, .columns = 3, .casing = .085f, .cover = cx > 0 ? WindowCover::Blind : WindowCover::Curtain};
        const Opening gap[]{{Opening::Kind::Void, Rect2D::at(0, foot + .18f, w.width, w.height)}};
        for (auto wall : {WallSide::Left, WallSide::Front, WallSide::Rear}) {
            bool street = wall == WallSide::Left;
            add_wall(kit, wall_frame(g, cap, wall), key.child("wall", int(wall)), roof_wall_area(cap, wall, foot - .1f),
                     {.material = kit.mat.wall, .covering = siding, .thickness = street ? .16f : 0, .corner_board = .09f},
                     street ? std::span<const Opening>(gap) : std::span<const Opening>());
        }
        add_roof_envelope(kit, g, cap, key.child("roof"));
        carve(f.mesh, under_roof(f, top, [](Vec3) { return -.02f; }));
        carve(slope, block({cx - half + .06f, back, foot + .02f}, {cx + half - .06f, face - .06f, cornice}));
        add_recessed_window(kit, wall_frame(kit.group("Dormer window", kit.parts.trim).offset(cx, 0, 0), {.width = 2, .depth = 2 * face}, WallSide::Front).offset(0, foot + .18f, 0),
                            key.child("window"), w);

        auto metal = kit.group("Dormer flashing", kit.parts.roof);
        float low = reach(cornice);
        auto on = [&](float u, float v) { return Vec3{u, v, top.z(u, v) + .012f}; };
        for (float s : {-1.f, 1.f}) {
            metal.beam(on(cx + s * (half + lap), low), on(cx, reach(crown)), .2f, .01f, kit.mat.flashing);
            for (int i = 0; i < 9; ++i) {
                // Step flashing woven into each course.
                float v = lerpf(face, low, (i + .5f) / 9), u = cx + s * (half + .05f);
                metal.beam(on(u, v + .08f) + Z * .018f, on(u, v - .08f) + Z * .018f, .11f, .008f, kit.mat.flashing, Z, 0);
            }
        }
        metal.beam(on(cx - half - .1f, face + .06f), on(cx + half + .1f, face + .06f), .24f, .01f, kit.mat.flashing, top.n(cx, face + .06f));
    }
    void cover(bool stack) {
        auto f = kit.group("Roof", kit.parts.roof);
        add_roof_envelope(kit, f, roof, seed.child("roof"));
        std::vector<Rect2D> taken;
        if (dormered) {
            int n = std::max(1, int(std::lround(p.width / 5.1f)));
            for (int i = 0; i < n; ++i) {
                float cx = .9714f * p.width * ((i + .5f) / n - .5f);
                dormer(f.mesh, cx, seed.child("dormer", i));
                taken.push_back({{cx - 1.1f, 0}, {cx + 1.1f, face + .3f}});
            }
        }
        auto r = kit.group("Roof fittings", kit.parts.chimney);
        auto z = [&](float u, float v) { return Vec3{u, v, top.z(u, v)}; };
        if (p.roof_type == RoofType::Gable) {
            // A ridge board saddles the last courses, traditional over cedar.
            float rise = (roof.ridge_z - roof.eave_z) / y, e = x + roof.rake;
            for (float s : {-1.f, 1.f}) {
                Vec3 down = normalize(Vec3{0, s, -rise}), up = normalize(Vec3{0, s * rise, 1}), at = z(0, 0) + down * .085f + up * .024f;
                r.as(kit.parts.roof).beam(at - X * e, at + X * e, .17f, .022f, kit.mat.wall, up, .003f);
            }
        }
        if (stack) {
            add_masonry_chimney(kit, r.local(at(z(0, 0))), seed.child("chimney"), {1.24f, .92f}, 1.02f, 2);
            taken.push_back({{-.9f, -.7f}, {.9f, .7f}});
        }
        vent(kit, z(-.61f * x, -.373f * y), .34f, .045f, r);
        scatter_roof_clutter(kit, kit.group("Roof attachments", kit.parts.roof), keep_clear(top, taken), seed.child("clutter"));
    }
    // Two brick steps with a rowlock edge.
    void stoop() {
        auto s = kit.group("Stoop", kit.parts.stairs);
        for (auto [d, w, height] : {std::array{1.12f, 1.9f, ground - .06f}, {1.48f, 2.1f, (ground - .07f) / 2}}) {
            Seed key = seed.child("stoop", int(d * 100));
            s.box({0, y + d / 2, height / 2 - .1f}, {w - .02f, d - .02f, height + .17f}, kit.mat.mortar);
            add_masonry(s.facing({0, y + d - .01f, -.06f}, Y), WallArea::rectangle({{-w / 2, 0}, {w / 2, height + .058f}}), key, kit.mat.brick, kit.mat.mortar);
            for (float t : {-1.f, 1.f})
                add_masonry(s.facing({t * (w / 2 - .01f), y + d / 2, -.06f}, X * t), WallArea::rectangle({{-d / 2, 0}, {d / 2, height + .058f}}),
                            key.child("cheek", t > 0), kit.mat.brick, kit.mat.mortar);
            int n = int(w / .1035f);
            for (int i = 0; i < n; ++i)
                for (int j = 0; j < int(d / .208f); ++j) {
                    Rng rng(key.child("paver", i).child(j));
                    float tint = rng.range(-1, 1), z = rng.range(0, .004f);
                    s.box({(i + .5f - n * .5f) * (w / n), y + d - .104f - .208f * j, height - .02f + z}, {w / n - .009f, .199f, .06f}, kit.mat.brick, .004f, tint);
                }
        }
        s.as(kit.parts.debris).box({0, y + .45f, ground - .045f}, {.72f, .44f, .02f}, mat_id(B::PineDuffLitter), .006f);
    }
    void rear() {
        auto f = kit.group("Rear step", kit.parts.stairs);
        float door = -1.55f * side;
        slabs(kit, f, {{door - .8f, -y - 1}, {door + .8f, -y}}, 1, 1, ground - .06f, seed.child("rear step"));
        slabs(kit, f, {{door - .8f, -y - 1.34f}, {door + .8f, -y - .98f}}, 1, 1, ground / 2 - .03f, seed.child("rear step", 1));
        // Cedar enclosure for the outdoor shower, a fixture of the region.
        auto g = kit.group("Outdoor shower", kit.parts.wall);
        for (int i = 0; i < 24; ++i) {
            Rng rng(seed.child("shower", i));
            float tint = rng.range(-.8f, .8f), h = 1.98f + rng.range(-.012f, .012f);
            bool turn = i >= 13;
            Vec3 at = turn ? Vec3{x - .3f, -y - 1.25f + (i - 13) * .113f, h / 2 + .16f} : Vec3{x - 1.75f + i * .113f, -y - 1.3f, h / 2 + .16f};
            g.box(at, turn ? Vec3{.02f, .107f, h} : Vec3{.107f, .02f, h}, kit.mat.wall, .002f, tint);
        }
        for (Vec2 q : {Vec2{-1.8f, 1.25f}, {-.35f, 1.25f}, {-.35f, .06f}}) g.box({x + q.x, -y - q.y, .98f}, {.09f, .09f, 2.36f}, kit.mat.wall, .005f);
    }
    void fence(const Yard& g, float from, float to, float py) {
        from = std::max(from, g.lot.lo.x);
        to = std::min(to, g.lot.hi.x);
        if (to - from < .5f || !g.lot.contains({0, py})) return;
        Prototype picket;
        picket.name = "Picket";
        Frame f{picket.meshes.emplace_back(), kit.parts.trim};
        std::array<Vec3, 5> near{{{-.036f, .011f, .08f}, {.036f, .011f, .08f}, {.036f, .011f, .9f}, {0, .011f, .98f}, {-.036f, .011f, .9f}}}, away = near;
        for (auto& v : away) v.y = -.011f;
        for (int i = 0; i < 5; ++i) f.poly({near[(i + 1) % 5], near[i], away[i], away[(i + 1) % 5]}, white);
        f.poly(away, white);
        std::reverse(near.begin(), near.end());
        f.poly(near, white);
        InstanceGroup row{kit.asset.add_prototype(std::move(picket)), {}, {}};
        int n = int((to - from) / .135f);
        for (int i = 0; i <= n; ++i) {
            Rng rng(seed.child("picket", from > 0).child(i));
            float lean = rng.range(-.018f, .018f), drop = rng.range(-.008f, .008f), shade = rng.range(.86f, 1.04f);
            InstanceState st;
            st.tint_scale = Vec3(shade);
            row.add(at({lerpf(from, to, float(i) / n), py + .03f, drop}) * Mat4::rotation_y(lean), st);
        }
        kit.asset.instances.push_back(std::move(row));
        auto r = g.ground.as(kit.parts.trim);
        for (float z : {.28f, .72f}) r.box({(from + to) / 2, py, z}, {to - from, .036f, .075f}, white, .004f);
        for (int i = 0; i <= 2; ++i) {
            float u = lerpf(from, to, i / 2.f);
            r.box({u, py - .05f, .42f}, {.1f, .1f, 1.3f}, white, .006f);
            r.box({u, py - .05f, 1.085f}, {.14f, .14f, .03f}, white, .008f);
        }
    }
    void garden(const Rect2D& house, const Rect2D& lot) {
        Yard g{kit, lot};
        g.bare = {house, {{-1.1f, y}, {1.1f, front + 1.5f}}, {{-1.55f * side - .85f, -y - 1.35f}, {-1.55f * side + .85f, -y}}, {{x - 1.85f, -y - 1.35f}, {x - .25f, -y}}};
        add_feathered_apron(kit, house, {.margin = .8f, .cell = .12f, .grass = 0});
        M gravel = g.look("decomposed_granite", {.24f, .215f, .175f}, .29f, .93f), mulch = g.look("forest_duff", {.052f, .036f, .025f}, .13f, .96f);
        uint32_t stones = g.scraps(seed.child("pebbles"), gravel, {.03f, .024f, .016f}, 60);
        uint32_t bark = g.scraps(seed.child("bark"), mat_id(B::PonderosaBarkFissure), {.055f, .02f, .01f}, 34);
        g.bed({{-.58f, front + 1.46f}, {.58f, front + 5.5f}}, seed.child("path"), gravel, stones);
        for (int i = 0; i < 38; ++i) {
            Rng rng(seed.child("edging", i));
            float yaw = rng.range(-.07f, .07f), tint = rng.range(-1, 1), z = rng.range(-.012f, .012f);
            Vec3 q{i % 2 ? .67f : -.67f, front + 1.58f + .21f * (i / 2), .02f + z};
            if (lot.contains({q.x, q.y})) g.ground.local(at(q) * Mat4::rotation_z(yaw)).box({}, {.095f, .2f, .12f}, kit.mat.brick, .006f, tint);
        }
        fence(g, -x - 1.6f, -.78f, front + 5.2f);
        fence(g, .78f, x + 1.6f, front + 5.2f);
        const Rect2D beds[]{{{1.1f, front + .03f}, {x + .7f, front + 1.3f}}, {{-x - .7f, front + .03f}, {-1.1f, front + 1.3f}},
                            {{x + .03f, -y + .3f}, {x + 1.05f, y - .02f}}, {{-x - 1.05f, -y + .3f}, {-x - .03f, y - .02f}},
                            {{.8f, front + 4.25f}, {x + 1.5f, front + 5.1f}}, {{-x - 1.5f, front + 4.25f}, {-.8f, front + 5.1f}}};
        for (size_t i = 0; i < std::size(beds); ++i) g.bed(beds[i], seed.child("bed", i), mulch, bark);

        M broad = g.leaf({.04f, .088f, .026f}, .5f), fine = g.leaf({.075f, .095f, .062f}, .46f, .1f);
        M rose = g.leaf({.032f, .07f, .02f}, .5f, .32f), juniper = g.leaf({.03f, .056f, .028f}, .43f);
        M blue = g.look("stucco_white", {.17f, .24f, .52f}, .62f, .8f), violet = g.look("stucco_white", {.2f, .13f, .34f}, .5f, .85f);
        M pink = g.look("stucco_white", {.47f, .13f, .2f}, .58f, .75f);
        float bloom = kit.env.season > .4f && kit.env.season < .72f ? 1.f : 0;
        const uint32_t mop[]{g.sprig(seed.child("mop", 0), {broad, .12f, .08f, .17f, 9, .35f, .95f, blue, bloom}),
                             g.sprig(seed.child("mop", 1), {broad, .115f, .08f, .19f, 10, .35f, .95f}),
                             g.sprig(seed.child("mop", 2), {broad, .11f, .075f, .16f, 10, .35f, .95f})};
        const uint32_t spike[]{g.sprig(seed.child("spike", 0), {fine, .05f, .007f, .26f, 22, .05f, .35f, violet, bloom * .6f}),
                               g.sprig(seed.child("spike", 1), {fine, .05f, .007f, .24f, 24, .05f, .35f})};
        const uint32_t thorn[]{g.sprig(seed.child("rose", 0), {rose, .05f, .032f, .17f, 18, .2f, .85f, pink, bloom}),
                               g.sprig(seed.child("rose", 1), {rose, .05f, .032f, .19f, 20, .2f, .85f}),
                               g.sprig(seed.child("rose", 2), {rose, .048f, .03f, .17f, 20, .2f, .85f}),
                               g.sprig(seed.child("rose", 3), {rose, .05f, .032f, .18f, 21, .2f, .85f}),
                               g.sprig(seed.child("rose", 4), {rose, .046f, .03f, .2f, 22, .2f, .85f})};
        const uint32_t low[]{g.sprig(seed.child("juniper", 0), {juniper, .035f, .008f, .2f, 40, .05f, .7f}),
                             g.sprig(seed.child("juniper", 1), {juniper, .033f, .008f, .22f, 42, .05f, .7f})};
        float full = g.leafage(true), live = g.leafage(false);
        InstanceGroup s[]{g.shrub(seed.child("shrub", 0), mop, 170, .24f, live, 1.55f), g.shrub(seed.child("shrub", 1), mop, 170, .3f, live, 1.5f),
                          g.shrub(seed.child("shrub", 2), spike, 210, .22f, full, 2), g.shrub(seed.child("shrub", 3), thorn, 300, .34f, live, 1.8f),
                          g.shrub(seed.child("shrub", 4), low, 380, .3f, full, 1.9f)};
        for (float t : {-1.f, 1.f}) {
            g.plant(s[4], {t * 1.6f, front + .66f}, .4f, .5f);
            for (int i = 1; 1.6f + 1.08f * i < x - .2f; ++i) g.plant(s[i == 1], {t * (1.6f + 1.08f * i), front + .66f}, .56f, .78f);
            g.plant(s[3], {t * (x + .35f), front + .75f}, .62f, .95f);
            for (int i = 0; -y + .9f + 1.1f * i < y - .7f; ++i) g.plant(s[i % 3 == 0 ? 3 : i % 2], {t * (x + .55f), -y + .9f + 1.1f * i}, .54f, .8f);
            for (int i = 0; 1.12f + .64f * i < x + 1.2f; ++i) {
                bool shrubby = i % 4 == 3;
                g.plant(s[shrubby ? 3 : 2], {t * (1.12f + .64f * i), front + 4.7f}, shrubby ? .42f : .31f, shrubby ? .62f : .46f);
            }
        }
        g.place(s);
        g.lawn(32);
    }
    void build(bool stack) {
        Rect2D house{{-x, -y}, {x, y}}, lot = Yard::scaled(house, {{-x - 2.3f, -y - 2.5f}, {x + 2.3f, front + 6}}, p.site_context);
        settle(kit, lot, 2.4f);
        recolor(kit, kit.mat.brick, dyed(in, "brick", {.175f, .082f, .06f}), .22f);
        add_foundation_skirt(kit, house, ground - .05f, .9f, 0);
        walls();
        cover(stack);
        if (p.porch_depth > 0) veranda(kit, p.width, 0, y, floors > 1 ? ground + storey + .3f : soffit - .05f, 0, roof.covering);
        else stoop();
        rear();
        if (p.site_context > .01f) garden(house, lot);
        dress_facade(kit, {.sheltered = p.porch_depth > 0, .eave = soffit, .front = y + p.porch_depth, .plain_front = p.porch_depth <= 0});
    }
};

bool generate(Seed seed, const AssetParams& in, const EnvState& env, AssetGeometry& asset) {
    asset = {};
    asset.asset_name = "cape_cod_cottage";
    asset.category = "building.residential";
    stock(asset, B::WeatheredTimber, "cape_silvered_shake", {.205f, .185f, .16f}, .3f, .9f, D::WoodGrain, .21f, 60);
    stock(asset, B::WeatheredTimber, "cape_roof_shingle", {.118f, .098f, .08f}, .22f, .92f, D::WoodGrain, .21f, 60);
    auto p = StructureParams::from_asset_params(
        in, {.width = 10.5f, .depth = 7.5f, .eave_height = 3.22f, .ridge_height = 6.97f, .foundation_height = .36f,
             .wall_material = "cape_silvered_shake", .roof_material = "cape_roof_shingle", .roof_chimney = 1},
        {.width = {7, 20}, .depth = {5.5f, 13}, .stories = {1, 2.5f}, .eave_height = {2.8f, 8.5f}});
    // The central stack is authored, so the clutter pass must not add another.
    bool stack = Rng(seed.child("chimney?")).chance(p.roof_chimney);
    p.roof_chimney = 0;
    StructureKit kit(asset, p, seed, env);
    Cape{kit, in}.build(stack);
    return seal(kit, 900 * p.width * p.depth);
}
} // namespace

SIERRA_DEFINE_ASSET("cape_cod_cottage", "building.residential",
                    "Shingled Cape Cod cottage with twin gabled dormers, central chimney, brick stoop and gravel path", generate)
