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
// The upper of two crossing roofs. `place` seats the annex, which counts only inside `reach`.
RoofSurface merged(const RoofSurface& main, const Mat4& place, const RoofSurface& annex, const Rect2D& reach) {
    auto over = [=, back = place.inverse_affine()](float x, float y, Vec3& q) {
        q = back.transform_point({x, y, 0});
        return reach.contains({x, y}) && annex.z(q.x, q.y) > main.z(x, y);
    };
    auto z = [=](float x, float y) {
        Vec3 q;
        return over(x, y, q) ? annex.z(q.x, q.y) : main.z(x, y);
    };
    auto n = [=](float x, float y) {
        Vec3 q;
        return over(x, y, q) ? place.transform_vector(annex.n(q.x, q.y)) : main.n(x, y);
    };
    return {z, n, main.bounds};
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
Solid operator+(Solid a, const Solid& b) {
    a.insert(a.end(), b.begin(), b.end());
    return a;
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

    Vec3 autumn(Vec3 live, Vec3 fall) const { return lerp(live, fall, smoothstep(.66f, .82f, env.season)); }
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

    struct TreeForm {
        float height, crown, trunk;
        int stems;
        float clear;
        int limbs, twigs;
        float leaf_scale;
        M bark;
    };
    void tree(Seed key, Vec3 foot, const TreeForm& form, std::span<const uint32_t> shoots) {
        if (!lot.contains({foot.x, foot.y})) return;
        CurveSet bark;
        bark.name = "Tree limbs";
        bark.type = CurveSet::CurveType::RoundBSpline;
        bark.material = form.bark;
        bark.part = shrubs;
        std::vector<InstanceGroup> leaves;
        for (uint32_t s : shoots) leaves.push_back({s, {}, {}});
        for (int s = 0; s < form.stems; ++s) {
            Seed stem = key.child("stem", s);
            Rng rng(stem);
            bool clump = form.stems > 1;
            float turn = s * kTwoPi / form.stems + rng.range(-.5f, .5f);
            Vec3 lean = radial(turn) * (clump ? form.crown * rng.range(.25f, .5f) : form.height * rng.range(.01f, .05f));
            float top = form.height * rng.range(.82f, .95f), girth = form.trunk / std::sqrt(float(form.stems));
            Vec3 base = foot + radial(turn) * (clump ? .1f : 0.f);
            auto spine = [&](float t) {
                Vec3 sway{.05f * std::sin(5 * t + turn), .05f * std::sin(4 * t + 2 * turn), 0};
                return base + lean * (t * t * .6f + t * .4f) + sway * (form.height * .35f * t) + Z * (top * t);
            };
            std::vector<Vec3> pts{base - Z * .25f, base + Z * .04f};
            std::vector<float> radii{girth * 1.7f, girth * 1.35f};
            for (int i = 1; i <= 9; ++i) {
                pts.push_back(spine(i / 9.f));
                radii.push_back(std::max(.006f, girth * safe_pow(1 - i / 9.4f, .8f)));
            }
            bark.add_strand(pts, radii);
            for (int i = 0; i < form.limbs; ++i) {
                Seed limb = stem.child("limb", i);
                Rng r(limb);
                float rel = (i + .5f) / form.limbs, bulge = 1.75f * rel - .62f;
                float len = form.crown * std::sqrt(std::max(.05f, 1 - bulge * bulge)) * r.range(.72f, 1.12f);
                float rise = len * lerpf(.3f, .95f, rel) * r.range(.7f, 1.3f);
                float yaw = turn + i * 2.39996f + r.range(-.35f, .35f), thick = girth * .42f * (1 - .7f * rel);
                Vec3 a = spine(lerpf(form.clear, 1, rel)), c = a + radial(yaw) * len + Z * rise, b = lerp(a, c, .5f) + Z * (.13f * len);
                bark.add_strand({a, lerp(a, b, .6f), b, c}, {thick, thick * .8f, thick * .55f, .005f});
                for (int j = 0; j < form.twigs; ++j) {
                    Rng q(limb.child("twig", j));
                    float u = .25f + .75f * (j + q.uniform()) / form.twigs;
                    Vec3 fork = u < .5f ? lerp(a, b, 2 * u) : lerp(b, c, 2 * u - 1);
                    Vec3 dir = normalize(q.unit_sphere() + radial(yaw) * .5f + Z * .45f);
                    float reach = len * q.range(.16f, .42f) + .12f;
                    Vec3 end = fork + dir * reach;
                    bark.add_strand({fork, lerp(fork, end, .5f) - Z * (.04f * reach), end}, {.011f, .007f, .003f});
                    for (int k = 0; k < 6; ++k) {
                        float v = q.range(.3f, 1.05f), spin = q.range(0, kTwoPi), size = q.range(.75f, 1.2f);
                        float tone = q.range(.72f, 1.2f), keep = q.uniform();
                        Basis f = Basis::from_normal(normalize(dir * .5f + q.unit_sphere() * .8f + Z * .35f));
                        if (keep > leafage(false)) continue;
                        InstanceState st;
                        st.tint_scale = Vec3(tone);
                        leaves[k % leaves.size()].add(Mat4::from_basis(f.tangent, f.bitangent, f.normal, lerp(fork, end, v)) *
                                                          Mat4::rotation_z(spin) * Mat4::scale(size * form.leaf_scale), st);
                    }
                }
            }
        }
        out.curves.push_back(std::move(bark));
        place(leaves);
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
        M thatch = look("sierra_soil", autumn({.055f, .083f, .027f}, {.095f, .092f, .036f}), .43f, .95f);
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

// 1960s ranch, 17 x 7.5 m, facing +Y. A garage wing takes wing_ratio of the width and steps out toward the street.
struct Ranch {
    StructureKit& kit;
    const AssetParams& in;
    const StructureParams& p = kit.params;
    const Seed seed = kit.seed;
    static constexpr float over = .7f, veneer = 1.02f; // eave depth and wainscot height
    const float x = p.width / 2, y = p.depth / 2, ground = p.foundation_height;
    const float levels = storeys(p, 2.8f), storey = (p.eave_height - ground) / levels, glass = p.window_ratio / .18f;
    const int floors = int(levels + .3f);
    // The garage is never wider than the main span, so its ridge stays below the main one.
    const float garage = std::min(p.wing_ratio * p.width, p.depth - .6f);
    const bool winged = garage > 2.4f;
    const float split = winged ? garage - x : -x, face = winged ? y + 1.5f : y; // inner side and front of the garage
    const float step = p.width / 17, door = split + 1.12f;
    // Level and hipped roofs share their outer planes with the wing. Ridged ones run into the main front slope.
    const bool shared = p.roof_type == RoofType::Hip || p.roof_type == RoofType::Flat || p.roof_type == RoofType::Parapet ||
                        p.roof_type == RoofType::Mansard || p.roof_type == RoofType::Shed;
    const RoofSpec roof = covered(), wing = annex();
    const RoofSurface top = roof_surface(roof);
    const float drip = top.z(0, y + over), soffit = drip - roof.fascia;
    const M white = kit.mat.trim;
    const M enamel = paint(kit, "ranch/door_teal", dyed(in, "door", {.045f, .115f, .115f}), .2f, .4f);
    const M steel = paint(kit, "ranch/steel", {.05f, .05f, .05f}, .06f, .45f);

    RoofSpec covered() const {
        auto r = RoofSpec::from(p);
        r.covering = covering(p, "roof_material", p.roof_material, Covering::Shingle);
        r.overhang = over;
        r.rake = .35f;
        r.fascia = .19f;
        return r;
    }
    RoofSpec annex() const {
        auto r = roof;
        float slope = (roof.ridge_z - roof.eave_z) / p.roof_run(), deep = shared ? face + y : face;
        if (p.roof_type == RoofType::Shed) {
            r.width = garage;
            r.depth = deep;
            r.eave_z -= (face - y) * (roof.ridge_z - roof.eave_z) / p.depth;
            return r;
        }
        r.width = deep; // the ridge points at the street
        r.depth = garage;
        r.ridge_z = p.roof_type == RoofType::Parapet ? roof.ridge_z : roof.eave_z + slope * garage / 2;
        return r;
    }
    Frame annexed(Frame f) const {
        auto g = f.offset(split - garage / 2, shared ? (face - y) / 2 : face / 2, 0);
        return p.roof_type == RoofType::Shed ? g : g.local(Mat4::rotation_z(-kHalfPi));
    }
    WallSide turned(WallSide side) const { return p.roof_type == RoofType::Shed ? side : WallSide((int(side) + 3) % 4); }

    // Brick veneer from u0 to u1 of an elevation, under a rowlock sill pitched to shed water.
    void wainscot(Frame f, float u0, float u1, std::span<const Opening> openings, Seed key) {
        WallArea brick = WallArea::rectangle({{u0, -.06f}, {u1, veneer}});
        for (auto& o : openings)
            if (o.rect.lo.y < .5f) brick.holes.push_back({{o.rect.lo.x - .11f, -1}, {o.rect.hi.x + .11f, o.rect.hi.y}});
        add_masonry(f.offset(0, 0, .085f), brick, key, kit.mat.brick, kit.mat.mortar);
        for (int i = 0, n = int((u1 - u0) / .072f); i < n; ++i) {
            float u = u0 + (i + .5f) * (u1 - u0) / n;
            if (std::any_of(brick.holes.begin(), brick.holes.end(), [&](auto& h) { return u > h.lo.x && u < h.hi.x; })) continue;
            Rng rng(key.child("rowlock", i));
            float tint = rng.range(-1, 1), tilt = .16f + rng.range(-.015f, .015f);
            f.offset(u, veneer + .012f, .05f).local(Mat4::rotation_x(tilt)).box({}, {.06f, .066f, .13f}, kit.mat.brick, .004f, tint);
            f.offset(u, veneer + .01f, .045f).local(Mat4::rotation_x(.16f)).box({}, {(u1 - u0) / n, .055f, .115f}, kit.mat.mortar);
        }
    }
    void walls() {
        auto site = kit.group("Walls", kit.parts.wall);
        WallSpec spec{.material = kit.mat.wall, .covering = covering(p, "wall_material", p.wall_material, Covering::Lap), .corner_board = .11f};
        // Sills are measured from the floor of each storey.
        auto light = [&](float u, float sill, float w, float h, Sash sash, int panes = 1) {
            WindowSpec s{.width = std::max(.5f, w * glass), .height = std::min(h, storey - sill - .29f), .sash = sash, .columns = panes, .rows = 1};
            s.casing = .1f;
            s.cover = sash == Sash::DoubleHung ? WindowCover::Blind : WindowCover::Curtain;
            return window_opening(u, sill, s);
        };
        auto build = [&](Frame f, WallArea area, std::vector<Opening> o, Seed key) {
            if (glass < .05f) std::erase_if(o, [](auto& e) { return e.kind == Opening::Kind::Window; });
            std::vector<Opening> all;
            for (int k = 0; k < floors; ++k)
                for (auto e : o) {
                    if (e.kind != Opening::Kind::Window) {
                        if (k == 0) all.push_back(e);
                        continue;
                    }
                    float lift = ground + k * storey;
                    e.rect.lo.y += lift;
                    e.rect.hi.y += lift;
                    all.push_back(e);
                }
            all = arrange_openings(kit, f, area, std::move(all)); // the wainscot stops at these
            add_wall(kit, f, key, area, spec, all);
            auto r = area.bounds();
            f.as(kit.parts.trim).box({r.center().x, soffit - .05f, .013f}, {r.size().x, .15f, .034f}, white, .003f);
            return all;
        };
        auto moved = [](WallArea area, float by, Vec2 keep, float limit) {
            for (auto& q : area.pieces) {
                for (auto& v : q) v.x += by;
                q = clip_polygon(q, keep, limit);
            }
            std::erase_if(area.pieces, [](auto& q) { return q.size() < 3; });
            return area;
        };
        float base = ground - .04f, span = x - split;

        // Street front of the living rooms.
        auto street = wall_frame(site, roof, WallSide::Front);
        auto o = build(street, moved(roof_wall_area(roof, WallSide::Front, base), 0, X2, -split),
                       {light(-split - .42f * span, .86f, clampf(.278f * span, .9f, 3.6f), 1.36f, Sash::Fixed, 3),
                        light(-split - .797f * span, 1, clampf(.193f * span, .7f, 2.6f), 1.2f, Sash::Sliding),
                        door_opening(-door, ground, {.width = 1.02f, .height = 2.13f, .casing = .11f, .material = enamel})},
                       seed.child("front"));
        wainscot(street, -x - .09f, -split, o, seed.child("front brick"));
        lantern(kit, street.offset(-door - .82f, ground + 1.68f, .02f), steel);

        auto east_side = wall_frame(site, roof, WallSide::Right);
        build(east_side, roof_wall_area(roof, WallSide::Right, base),
                  {light(-.22f * p.depth, 1, 1.7f, 1.15f, Sash::Sliding), light(.247f * p.depth, 1, 1.7f, 1.15f, Sash::Sliding)}, seed.child("east"));
        wainscot(east_side, y - .7f, y + .09f, {}, seed.child("east brick"));

        auto rear_side = wall_frame(site, roof, WallSide::Rear);
        auto sliding = light(2.6f * step, .02f, 2.4f, 2.08f, Sash::Sliding);
        build(rear_side, roof_wall_area(roof, WallSide::Rear, base),
                  {light(-5.6f * step, .6f, .92f, 1.5f, Sash::DoubleHung), light(-.7f * step, 1.05f, 1.25f, 1.05f, Sash::Sliding), sliding,
                   light(6.5f * step, 1, std::min(1.7f, 2.4f * step), 1.1f, Sash::DoubleHung)},
                  seed.child("rear"));
        meter(rear_side.as(kit.parts.drainage).offset(-5.6f * step - 1.1f, 0, 0));

        auto west_side = wall_frame(site, roof, WallSide::Left);
        auto west = roof_wall_area(roof, WallSide::Left, base);
        float centre = shared ? (face - y) / 2 : face / 2;
        if (winged)
            for (auto& q : moved(roof_wall_area(wing, turned(WallSide::Left), base), -centre, X2, -y).pieces) west.pieces.push_back(q);
        build(west_side, west, {light(.14f * p.depth, 1.1f, 1.1f, 1, Sash::Sliding)}, seed.child("west"));
        wainscot(west_side, -face - .09f, 1.1f - y, {}, seed.child("west brick"));
        if (!winged) return;

        auto g = annexed(site);
        auto inner = wall_frame(g, wing, turned(WallSide::Right));
        build(inner, moved(roof_wall_area(wing, turned(WallSide::Right), .08f), 0, X2 * -1, centre - y), {}, seed.child("return"));
        wainscot(inner, y - centre, face - centre + .09f, {}, seed.child("return brick"));
        auto bay_front = wall_frame(g, wing, turned(WallSide::Front));
        float w = std::min(4.88f, garage - 1.1f);
        std::vector<Opening> bay{{Opening::Kind::Void, Rect2D::at(0, .08f, w, 2.16f)}};
        build(bay_front, roof_wall_area(wing, turned(WallSide::Front), .08f), bay, seed.child("garage"));
        wainscot(bay_front, -garage / 2 - .09f, garage / 2 + .09f, bay, seed.child("garage brick"));
        overhead(bay_front.offset(0, .08f, 0), w, 2.16f);
    }
    static constexpr Vec2 X2{1, 0};

    void meter(Frame f) {
        M grey = kit.mat.flashing;
        f.box({0, 1.45f, .1f}, {.3f, .46f, .16f}, grey, .01f);
        f.rod({0, 1.52f, .17f}, {0, 1.52f, .26f}, .085f, grey, 20, 0, .92f);
        f.rod({0, 1.68f, .08f}, {0, soffit, .08f}, .024f, grey, 8);
        f.rod({.05f, -.1f, .08f}, {.05f, 1.22f, .08f}, .02f, grey, 8);
    }
    // Sectional garage door: four rows of raised panels, the top one glazed.
    void overhead(Frame f, float w, float h) {
        auto t = f.as(kit.parts.trim), d = f.as(kit.parts.door).offset(0, 0, -.11f);
        for (float s : {-1.f, 1.f}) {
            t.box({s * (w / 2 + .05f), h / 2, .024f}, {.11f, h, .054f}, white, .004f);
            t.box({s * (w / 2 - .01f), h / 2, -.07f}, {.03f, h, .2f}, white, .002f);
            if (garage > w + 1.2f) lantern(kit, f.offset(s * (w / 2 + .36f), 1.66f, .02f), steel);
        }
        t.box({0, h + .06f, .026f}, {w + .24f, .13f, .06f}, white, .004f);
        t.box({0, h - .01f, -.07f}, {w, .03f, .2f}, white);
        d.box({0, h / 2, -.03f}, {w, h, .03f}, white);
        int n = std::max(4, int(std::lround(w / .61f)));
        float dy = h / 4, dx = w / n;
        for (int j = 0; j < 4; ++j) {
            WallArea face = WallArea::rectangle({{-w / 2, j * dy + .004f}, {w / 2, (j + 1) * dy - .004f}});
            for (int i = 0; i < n; ++i) face.holes.push_back({{-w / 2 + i * dx + .07f, j * dy + .09f}, {-w / 2 + (i + 1) * dx - .07f, (j + 1) * dy - .09f}});
            d.panel(face, face.pieces[0], [](Vec2) { return .012f; }, white, 0, kAllEdges);
            for (auto& r : face.holes) {
                Vec2 c = r.center(), s = r.size();
                if (j < 3) {
                    d.box({c.x, c.y, -.006f}, {s.x - .05f, s.y - .05f, .022f}, white, .01f);
                    continue;
                }
                d.box({c.x, c.y, -.012f}, {s.x, s.y, .004f}, kit.mat.dark);
                d.as(kit.parts.glass).offset(c.x, c.y, .002f).pane(s.x, s.y, kit.mat.glass);
            }
        }
        d.box({0, .62f, .03f}, {.16f, .03f, .03f}, kit.mat.metal, .005f);
        d.box({0, .015f, .01f}, {w, .03f, .03f}, kit.mat.rubber);
    }
    // The two envelopes overlap, so each loses what lies under the other.
    void join(Mesh& main, Mesh& annex, Frame f) {
        const float low = drip - .16f, far = 60, lip = p.roof_type == RoofType::Shed ? wing.rake : over; // below the fascia, above the soffit
        // Outer planes in common go to the annex in front of the main ridge and to the main roof behind it.
        // The facets of a mansard break at different heights, so only what coincides may go.
        auto lifted = [&](Vec3 n) {
            if (!shared || (p.roof_type != RoofType::Shed && n.x > -.1f && n.z < .999f)) return 0.f;
            return p.roof_type == RoofType::Mansard ? .05f : 1.5f;
        };
        carve(main, under_roof(annexed(f), roof_surface(wing), lifted) + block({-far, 0, low}, {split + lip, far, far}));
        carve(main, block({-far, 0, -far}, {split, far, low}));
        if (shared) carve(annex, block({-far, -far, -far}, {far, 0, far}));
        carve(annex, under_roof(f, top, [](Vec3) { return -.05f; }) + block({shared ? .3f - x : -far, -far, low}, {far, y + over, far}));
        carve(annex, block({shared ? split : -far, -far, -far}, {far, shared ? y + over : y, low}));
        // Only the outer corner keeps its leader.
        carve(annex, block({split + .001f, -far, -1}, {far, far, soffit - .03f}));
        carve(annex, block({-far, face + .001f, -1}, {far, far, soffit - .03f}));
        float slope = (roof.ridge_z - roof.eave_z) / p.roof_run(), run = garage / 2 + over;
        if (slope < .05f || p.roof_type == RoofType::Shed) return;
        f.beam({split + over, y + over, drip + .012f}, {split + over - run, y + over - run, drip + run * slope + .012f}, .26f, .012f, kit.mat.flashing);
    }
    void cover(bool stack) {
        auto f = kit.group("Roof", kit.parts.roof);
        add_roof_envelope(kit, f, roof, seed.child("roof"));
        if (winged) {
            auto g = kit.group("Garage roof", kit.parts.roof);
            add_roof_envelope(kit, annexed(g), wing, seed.child("garage roof"));
            join(f.mesh, g.mesh, f);
        }
        auto r = kit.group("Roof fittings", kit.parts.chimney);
        auto z = [&](float u, float v) { return Vec3{u, v, top.z(u, v)}; };
        Vec3 shaft = z(3.4f * step, -.047f * p.depth);
        if (stack) add_masonry_chimney(kit, r.local(at(shaft)), seed.child("chimney"), {1.42f, .64f}, roof.ridge_z + .94f - shaft.z, 2);
        vent(kit, z(-2.6f * step, -.313f * p.depth), .34f, .045f, r);
        vent(kit, z(6.1f * step, -.273f * p.depth), .3f, .038f, r);
        for (float u : {-4.2f, -1.2f, 1.7f}) {
            // Low-profile box vents just below the ridge of the rear slope.
            Vec3 q = z(u * step, -.75f), n = top.n(q.x, q.y);
            auto v = r.slope(q, Y * -1.f, std::max(0.f, -n.y / n.z));
            v.box({0, 0, .008f}, {.46f, .46f, .014f}, kit.mat.flashing);
            v.box({0, .02f, .07f}, {.3f, .3f, .11f}, steel, .012f);
            v.box({0, .02f, .13f}, {.37f, .37f, .022f}, steel, .008f);
        }
        std::vector<Rect2D> taken{{{-4.6f * step, -1.1f}, {2.1f * step, -.4f}}};
        if (stack) taken.push_back({{shaft.x - 1, shaft.y - .7f}, {shaft.x + 1, shaft.y + .7f}});
        auto whole = winged ? merged(top, annexed(Frame{f.mesh}).xf, roof_surface(wing), {{-x, 0}, {split + over, y}}) : top;
        scatter_roof_clutter(kit, kit.group("Roof attachments", kit.parts.roof), keep_clear(whole, taken), seed.child("clutter"));
    }
    void stoop() {
        auto f = kit.group("Stoop", kit.parts.stairs);
        slabs(kit, f, {{door - 1.05f, y + .09f}, {door + 1.33f, y + 1.42f}}, 1, 1, ground / 2, seed.child("stoop"));
        slabs(kit, f, {{door - .72f, y + .09f}, {door + .72f, y + .75f}}, 1, 1, ground - .015f, seed.child("tread"));
        f.as(kit.parts.debris).box({door, y + .4f, ground - .005f}, {.78f, .46f, .02f}, mat_id(B::PineDuffLitter), .006f);
    }

    void condenser(Frame f) {
        M grey = kit.mat.flashing;
        f.box({0, 0, -.02f}, {1.05f, 1.05f, .18f}, kit.mat.concrete, .01f);
        f.box({0, 0, .45f}, {.7f, .7f, .7f}, kit.mat.dark);
        for (int i = 0; i < 4; ++i) {
            auto side = f.local(Mat4::rotation_z(i * kHalfPi));
            side.box({.385f, .385f, .46f}, {.05f, .05f, .78f}, grey, .008f);
            for (int k = 0; k < 19; ++k) side.offset(0, .385f, .13f + .036f * k).local(Mat4::rotation_x(.5f)).box({}, {.74f, .004f, .03f}, grey);
            f.local(Mat4::rotation_z(i * kPi / 4)).box({0, 0, .868f}, {.64f, .009f, .009f}, steel);
        }
        for (float z : {.1f, .84f}) f.box({0, 0, z}, {.82f, .82f, .04f}, grey, .006f);
        f.rod({0, 0, .85f}, {0, 0, .862f}, .31f, kit.mat.dark, 24);
        for (float r : {.1f, .17f, .24f, .31f})
            for (int i = 0; i < 20; ++i) f.beam(radial(i * .314159f) * r + Z * .874f, radial((i + 1) * .314159f) * r + Z * .874f, .007f, .007f, steel, Z, 0);
        f.beam({-.4f, 0, .22f}, {-.95f, 0, .22f}, .05f, .05f, steel);
    }
    // Table, canvas umbrella and four chairs.
    void dining(Frame f) {
        M canvas = kit.materials.cloth("ranch/canvas", {.13f, .2f, .13f}, .38f, {.03f, .05f, .03f}, .12f);
        constexpr Vec2 board[]{{0, .7f}, {.54f, .7f}, {.55f, .71f}, {.55f, .73f}, {.54f, .74f}, {0, .74f}};
        constexpr Vec2 shade[]{{1.42f, 1.92f}, {1.42f, 2}, {.75f, 2.27f}, {.14f, 2.45f}, {0, 2.47f}};
        f.lathe(board, kit.mat.flashing, 28);
        f.lathe(shade, canvas, 8);
        f.rod({}, Z * 2.42f, .021f, steel);
        f.rod({}, Z * .07f, .24f, steel, 20, 0, .92f);
        for (int i = 0; i < 8; ++i) f.rod(radial(i * kPi / 4) * 1.4f + Z * 1.985f, Z * 2.42f, .008f, steel, 6);
        for (int i = 0; i < 4; ++i) {
            Rng rng(seed.child("chair", i));
            float turn = i * kHalfPi + .6f + rng.range(-.25f, .25f), out = rng.range(.82f, 1);
            auto c = f.local(at(radial(turn) * out) * Mat4::rotation_z(turn - kHalfPi));
            for (float s : {-.23f, .23f}) {
                for (float t : {-.21f, .21f}) c.rod({s, t, 0}, {s, t * .92f, .43f}, .011f, white, 8);
                c.rod({s, .2f, .43f}, {s, .3f, .88f}, .011f, white, 8);
                c.rod({s, .24f, .64f}, {s, -.2f, .62f}, .012f, white, 8);
            }
            for (int k = 0; k < 7; ++k) c.box({0, -.2f + k * .066f, .435f}, {.46f, .055f, .008f}, canvas, .003f);
            for (int k = 0; k < 6; ++k) c.offset(0, .215f + k * .014f, .53f + k * .062f).local(Mat4::rotation_x(-.22f)).box({}, {.46f, .008f, .05f}, canvas, .003f);
        }
    }
    void grounds(const Rect2D& lot) {
        Yard g{kit, lot};
        float front = y + p.porch_depth, bay = split - garage / 2;
        g.bare = {{{-x, -y}, {x, y}}, {{split, y}, {door + 1.43f, front + 1.5f}}, {{x + .3f, -y - .4f}, {x + 1.6f, -y + 1.5f}}};
        add_feathered_apron(kit, {{-x, -y}, {x, y}}, {.margin = .8f, .cell = .12f, .grass = 0});
        if (winged) {
            g.bare.push_back({{-x, y}, {split, face}});
            float half = std::min(2.8f, garage / 2 - .1f);
            g.pave({{bay - half, face}, {bay + half, face + 5.4f}}, 2, 3, .055f, seed.child("drive"));
            g.pave({{split - .32f, front + 1.5f}, {door + .68f, front + 2.75f}}, 2, 1, .05f, seed.child("walk"));
            Rect2D curb{{bay - half - .5f, face + 5.44f}, {bay + half + .5f, face + 6.06f}};
            if (p.site_context > .97f) g.ground.box({bay, face + 5.75f, -.03f}, {2 * half + 1, .62f, .14f}, kit.mat.concrete, .02f);
            if (p.site_context > .97f) g.bare.push_back(curb);
        } else
            g.pave({{door - .7f, front + 1.4f}, {door + .7f, front + 6.8f}}, 1, 4, .05f, seed.child("walk"));
        g.pave({{2.75f * step - 2.85f, -y - 3.3f}, {2.75f * step + 2.85f, -y - .02f}}, 3, 2, .13f, seed.child("patio"));
        if (lot.contains({2.75f * step + 2, -y - 3})) dining(kit.group("Patio set", kit.asset.register_part("Patio set", "furniture")).offset(2.75f * step + .95f, -y - 1.75f, .13f));
        if (lot.contains({x + 1.5f, 0})) condenser(kit.group("Condenser", kit.parts.hvac).offset(x + .95f, -y + .9f, 0));

        uint32_t bark = g.scraps(seed.child("bark"), mat_id(B::PonderosaBarkFissure), {.06f, .022f, .011f}, 34);
        M mulch = g.look("forest_duff", {.052f, .034f, .023f}, .13f, .96f);
        float rear = 2.75f * step - 3.05f;
        const Rect2D beds[]{{{door + 1.4f, front + .06f}, {x + .75f, front + 1.45f}}, {{x + .06f, -y + 1.8f}, {x + 1.15f, y + .1f}},
                            {{-x + .3f, -y - 1.05f}, {rear, -y - .05f}}, {{-x - 1.1f, -.45f}, {-x - .06f, face - .1f}}};
        for (size_t i = 0; i < std::size(beds); ++i) g.bed(beds[i], seed.child("bed", i), mulch, bark);

        M yew = g.leaf({.022f, .048f, .016f}, .44f), azalea = g.leaf({.038f, .078f, .022f}, .48f);
        M maple = g.leaf(g.autumn({.042f, .085f, .022f}, {.24f, .075f, .02f}), .5f);
        M petal = g.look("stucco_white", {.5f, .1f, .16f}, .6f, .7f);
        float bloom = kit.env.season > .2f && kit.env.season < .5f ? 1.f : 0;
        const uint32_t needled[]{g.sprig(seed.child("yew", 0), {yew, .045f, .013f, .15f, 26, .1f, .9f}),
                                 g.sprig(seed.child("yew", 1), {yew, .042f, .013f, .17f, 28, .1f, .9f})};
        const uint32_t soft[]{g.sprig(seed.child("azalea", 0), {azalea, .058f, .025f, .15f, 17, .2f, .8f, petal, bloom}),
                              g.sprig(seed.child("azalea", 1), {azalea, .055f, .025f, .17f, 18, .2f, .8f})};
        const uint32_t crown[]{g.sprig(seed.child("maple", 0), {maple, .085f, .062f, .26f, 13, .35f, .9f}),
                               g.sprig(seed.child("maple", 1), {maple, .08f, .06f, .3f, 15, .35f, .9f})};
        float full = g.leafage(true);
        InstanceGroup s[]{g.shrub(seed.child("shrub", 0), needled, 420, .24f, full, 2), g.shrub(seed.child("shrub", 1), needled, 420, .3f, full, 1.9f),
                          g.shrub(seed.child("shrub", 2), soft, 330, .36f, full, 2), g.shrub(seed.child("shrub", 3), soft, 330, .4f, full, 2.1f)};
        // Yews under the picture window, azaleas beyond it.
        for (int i = 0; door + 2.23f + .96f * i < x - .5f; ++i) {
            float u = door + 2.23f + .96f * i;
            g.plant(s[u < split + .6f * (x - split) ? i % 2 : 2 + i % 2], {u, front + .75f}, .5f, .73f);
        }
        g.plant(s[1], {x + .55f, y - .4f}, .56f, 1.05f);
        for (int i = 0; y - 1.5f - i > -y + 2; ++i) g.plant(s[2 + i % 2], {x + .6f, y - 1.45f - i}, .47f, .66f);
        for (int i = 0; -x + 1 + 1.15f * i < rear - .4f; ++i) g.plant(s[i % 3], {-x + 1 + 1.15f * i, -y - .55f}, .5f, .7f + .1f * (i % 2));
        for (int i = 0; .15f + 1.08f * i < face - .4f; ++i) g.plant(s[i % 2 ? 3 : 0], {-x - .58f, .15f + 1.08f * i}, .47f, .72f);
        g.place(s);
        g.tree(seed.child("maple"), {x + 1.9f, -y - .9f, 0}, {5.2f, 1.9f, .075f, 1, .3f, 20, 9, 1.35f, kit.mat.timber}, crown);
        g.lawn(30);
    }
    void build(bool stack) {
        Rect2D house{{-x, -y}, {x, face}}, lot = Yard::scaled(house, {{-x - 2.2f, -y - 4.1f}, {x + 2.6f, face + 6.1f}}, p.site_context);
        settle(kit, lot, 1.7f);
        recolor(kit, kit.mat.brick, dyed(in, "brick", {.2f, .098f, .066f}), .24f);
        add_foundation_skirt(kit, {{-x, -y}, {x, y}}, ground - .04f, .9f, 0);
        if (winged) add_foundation_skirt(kit, {{-x, y}, {split, face}}, .07f, .9f, 0);
        walls();
        cover(stack);
        if (p.porch_depth > 0) veranda(kit, x - split, (x + split) / 2, y, soffit - .05f, door, roof.covering);
        else stoop();
        if (p.site_context > .01f) grounds(lot);
        std::vector<Rect2D> clear;
        if (winged) clear.push_back({{-x - .3f, y}, {split + .1f, face + 6}});
        dress_facade(kit, {.sheltered = p.porch_depth > 0, .eave = soffit, .front = y + p.porch_depth, .keep_clear = clear, .plain_front = !winged && p.porch_depth <= 0});
    }
};

bool generate(Seed seed, const AssetParams& in, const EnvState& env, AssetGeometry& asset) {
    asset = {};
    asset.asset_name = "ranch_house";
    asset.category = "building.residential";
    stock(asset, B::DarkPaintedWood, "ranch_clapboard", {.47f, .445f, .36f}, .52f, .56f, D::StuccoTrowel, .03f, 300);
    stock(asset, B::DarkInterior, "ranch_shingle", {.098f, .083f, .069f}, .11f, .9f, D::StuccoTrowel, .22f, 190);
    auto p = StructureParams::from_asset_params(
        in, {.width = 17, .depth = 7.5f, .eave_height = 3.113f, .ridge_height = 4.363f, .roof_type = RoofType::Hip, .wing_ratio = .3765f,
             .wall_material = "ranch_clapboard", .roof_material = "ranch_shingle", .roof_chimney = 1},
        {.width = {9, 32}, .depth = {5.5f, 15}, .stories = {1, 2}, .eave_height = {2.7f, 7}});
    p.wing_ratio = clampf(p.wing_ratio, 0, .45f);
    // The living-room chimney is authored, so the clutter pass must not add another.
    bool stack = Rng(seed.child("chimney?")).chance(p.roof_chimney);
    p.roof_chimney = 0;
    float garage = std::min(p.wing_ratio * p.width, p.depth - .6f);
    p.native_door = 1 - ((garage > 2.4f ? garage : 0) + 1.12f) / p.width;
    StructureKit kit(asset, p, seed, env);
    Ranch{kit, in}.build(stack);
    return seal(kit, 860 * p.width * p.depth);
}
} // namespace

SIERRA_DEFINE_ASSET("ranch_house", "building.residential",
                    "1960s hip-roof ranch house with brick wainscot, picture window, two-car garage and rear patio", generate)
