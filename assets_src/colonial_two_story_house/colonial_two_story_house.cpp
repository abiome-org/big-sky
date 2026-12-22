#include "sierra/structure_gen.hpp"

namespace {
using namespace sierra;
using namespace sierra::structgen;
using M = MaterialId;
using B = BuiltinMaterial;
using D = MicroDetailType;
constexpr Vec3 X{1, 0, 0}, Z{0, 0, 1};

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

// Five-bay New England Colonial, 12.5 x 8.5 m, facing +Y. An odd number of bays keeps the door on the axis at any width.
struct Colonial {
    StructureKit& kit;
    const AssetParams& in;
    const StructureParams& p = kit.params;
    const Seed seed = kit.seed;
    const float x = p.width / 2, y = p.depth / 2, ground = p.foundation_height, front = y + p.porch_depth;
    const float levels = storeys(p, 2.9f), storey = (p.eave_height - ground) / levels;
    const int floors = int(levels + .3f);
    const RoofSpec roof = covered();
    const RoofSurface top = roof_surface(roof);
    const float soffit = top.z(0, y + roof.overhang) - roof.fascia;
    const M white = kit.mat.trim;
    const M louver = paint(kit, "colonial/shutter_green", dyed(in, "shutter", {.018f, .036f, .027f}), .12f, .42f);
    const M enamel = paint(kit, "colonial/door_red", dyed(in, "door", {.16f, .013f, .011f}), .32f, .34f);
    const M iron = paint(kit, "colonial/black_iron", {.022f, .021f, .02f}, .04f, .42f);
    const M granite = kit.materials.finish(B::SierraGranite, "colonial/granite", {.235f, .23f, .22f}, .26f, .78f);

    RoofSpec covered() const {
        auto r = RoofSpec::from(p);
        r.covering = covering(p, "roof_material", p.roof_material, Covering::Shingle);
        r.overhang = .36f;
        r.rake = .24f;
        r.fascia = .21f;
        return r;
    }
    void walls() {
        auto cover = covering(p, "wall_material", p.wall_material, Covering::Lap);
        WallSpec spec{.material = kit.mat.wall, .covering = cover, .corner_board = .16f};
        int bays = std::max(3, 2 * int(std::lround((p.width / 2.5f - 1) / 2)) + 1);
        float step = (p.width - 3) / (bays - 1), glass = p.window_ratio / .18f;
        auto row = [&](std::vector<Opening>& o, std::initializer_list<float> at, bool shutters, bool ground_floor_axis) {
            for (int k = 0; glass > .05f && k < floors; ++k)
                for (float u : at) {
                    if (k == 0 && u == 0 && !ground_floor_axis) continue;
                    WindowSpec w{.width = clampf(.94f * glass, .5f, step - 1.3f), .height = std::min(k ? 1.42f : 1.62f, storey - 1.2f)};
                    w.columns = 3;
                    w.cover = int(std::lround(std::abs(u / step) + k)) % 3 == 2 ? WindowCover::Blind : WindowCover::Curtain;
                    w.shutter = shutters ? .37f : 0;
                    w.shutter_material = louver;
                    o.push_back(window_opening(u, ground + k * storey + (k ? .6f : .73f), w));
                }
        };
        auto site = kit.group("Walls", kit.parts.wall);
        for (auto side : kWallSides) {
            bool street = side == WallSide::Front, end = side == WallSide::Left || side == WallSide::Right;
            auto f = wall_frame(site, roof, side);
            std::vector<Opening> o;
            if (end) {
                int n = std::max(2, int(std::lround(p.depth / 4.2f)));
                for (int i = 0; i < n; ++i) row(o, {p.depth * ((i + .5f) / n - .5f)}, false, true);
                if (glass > .05f) o.push_back(window_opening(0, p.eave_height + .41f, {.width = .72f, .height = 1.05f, .columns = 3, .cover = WindowCover::None}));
            } else {
                for (int i = 0; i < bays; ++i) row(o, {step * (i - bays / 2)}, street, false);
                if (street) o.push_back({Opening::Kind::Void, Rect2D::at(0, ground, 1.86f, 2.5f)});
                else o.push_back(door_opening(0, ground, {.width = .96f, .height = 2.12f, .leaf = DoorLeaf::Glazed, .stoop_drop = ground, .material = white}));
            }
            add_wall(kit, f, seed.child("wall", int(side)), roof_wall_area(roof, side, ground - .11f), spec, o);

            float half = end ? y : x;
            auto t = f.as(kit.parts.trim);
            t.box({0, ground - .1f, .02f}, {2 * half + .06f, .16f, .05f}, white, .004f);
            if (end) continue;
            // Frieze, bed moulding and dentils under the eave.
            t.box({0, soffit - .16f, .02f}, {2 * half, .32f, .045f}, white, .003f);
            t.box({0, soffit - .04f, .05f}, {2 * half + .1f, .06f, .09f}, white, .006f);
            int dentils = int((2 * half - .2f) / .158f);
            for (int i = 0; i < dentils; ++i)
                t.box({(2 * half - .24f) * ((i + .5f) / dentils - .5f), soffit - .105f, .055f}, {.072f, .07f, .05f}, white);
        }
        entry(wall_frame(site, roof, WallSide::Front).offset(0, ground, 0));
        lantern(kit, wall_frame(site, roof, WallSide::Rear).offset(.88f, ground + 1.62f, .02f), iron);
        bulkhead(wall_frame(kit.group("Cellar hatch", kit.parts.foundation), roof, WallSide::Rear).offset(-.58f * x, 0, 0));
    }
    // Door, sidelights and transom between fluted pilasters, under a pediment.
    void entry(Frame f) {
        auto t = f.as(kit.parts.trim);
        constexpr float h = 2.5f, half = .93f;
        WindowSpec light{.width = .33f, .height = 1.5f, .sash = Sash::Fixed, .columns = 1, .rows = 4, .recess = .07f, .casing = .02f,
                         .header = Header::None, .cover = WindowCover::None};
        for (float s : {-1.f, 1.f}) {
            t.box({s * (half - .015f), h / 2, -.06f}, {.04f, h, .2f}, white);
            t.box({s * .545f, 1.09f, -.055f}, {.09f, 2.18f, .1f}, white, .004f);
            // Sidelight over a solid panel.
            t.box({s * .75f, .34f, -.07f}, {.33f, .68f, .06f}, white, .004f);
            t.box({s * .75f, .34f, -.035f}, {.2f, .48f, .024f}, white, .01f);
            add_recessed_window(kit, f.offset(s * .75f, .67f, 0), seed.child("sidelight", s > 0), light);
            // Pilaster: plinth, fluted shaft, capital.
            float u = s * (half + .15f);
            t.box({u, 1.34f, .035f}, {.25f, 2.68f, .07f}, white, .004f);
            for (int i = -2; i <= 2; ++i) t.box({u + i * .042f, 1.36f, .075f}, {.026f, 2.2f, .014f}, white, .006f);
            t.box({u, .11f, .055f}, {.3f, .24f, .12f}, white, .008f);
            t.box({u, 2.52f, .055f}, {.28f, .05f, .12f}, white, .012f);
            t.box({u, 2.63f, .065f}, {.32f, .09f, .15f}, white, .012f);
            lantern(kit, f.offset(s * 1.4f, 1.62f, .02f), iron);
        }
        t.box({0, 2.18f, -.055f}, {1.84f, .07f, .1f}, white, .004f);
        light.width = 1.8f;
        light.height = .28f;
        light.columns = 7;
        light.rows = 1;
        add_recessed_window(kit, f.offset(0, 2.2f, 0), seed.child("transom"), light);
        t.box({0, .02f, -.02f}, {1.86f, .04f, .26f}, granite, .006f);
        add_door_assembly(kit, f.offset(0, .04f, 0), seed.child("door"),
                          {.width = 1.02f, .height = 2.12f, .casing = 0, .header = Header::None, .material = enamel});

        // Entablature and triangular pediment, about 0.3 m proud of the wall.
        float w = 2.62f, base = 2.68f, rise = .56f;
        if (ground + base + .22f < soffit) t.box({0, base + .1f, .11f}, {w - .24f, .2f, .22f}, white, .006f);
        if (p.porch_depth > 0 || ground + base + .3f + rise > soffit) return; // a porch or the eave takes its place
        t.box({0, base + .235f, .16f}, {w, .08f, .34f}, white, .014f);
        Vec3 l{-w / 2, base + .27f, 0}, r{w / 2, base + .27f, 0}, peak{0, base + .27f + rise, 0};
        for (float z : {.07f, 0.f}) t.poly({l + Z * z, r + Z * z, peak + Z * z}, white);
        for (auto [a, tilt] : {std::pair{l, 1.f}, {r, -1.f}}) {
            Vec3 d = normalize(peak - a), n{-d.y * tilt, d.x * tilt, 0};
            t.beam(a + Z * .16f + n * .03f, peak + Z * .16f + n * .03f, .34f, .075f, white, n, .012f);
            t.beam(a + Z * .17f + n * .075f, peak + Z * .17f + n * .075f, .37f, .012f, kit.mat.flashing, n);
        }
    }
    // Steel cellar hatch over a sloped granite curb.
    void bulkhead(Frame c) {
        for (float s : {-1.f, 1.f})
            for (float in : {0.f, .14f}) {
                float u = s * (.72f - in);
                std::array<Vec3, 4> cheek{{{u, -.1f, 0}, {u, .62f, 0}, {u, .16f, 1.55f}, {u, -.1f, 1.55f}}};
                if ((s > 0) == (in > 0)) std::reverse(cheek.begin(), cheek.end());
                c.poly(cheek, granite);
            }
        c.box({0, .03f, 1.52f}, {1.44f, .26f, .1f}, granite, .008f);
        auto leaf = c.as(kit.parts.door).offset(0, .4f, .775f).local(Mat4::rotation_x(-std::atan2(1.55f, .46f)));
        leaf.box({}, {1.5f, 1.66f, .02f}, louver, .004f);
        for (float s : {-1.f, 1.f}) {
            leaf.box({s * .365f, 0, .014f}, {.66f, 1.54f, .02f}, louver, .008f);
            leaf.box({s * .08f, -.25f, .04f}, {.02f, .16f, .03f}, iron, .005f);
        }
    }
    void cover(bool stack) {
        auto f = kit.group("Roof", kit.parts.roof);
        add_roof_envelope(kit, f, roof, seed.child("roof"));
        auto z = [&](float u, float v) { return Vec3{u, v, top.z(u, v)}; };
        if (stack) add_masonry_chimney(kit, f.local(at(z(0, 0))), seed.child("chimney"), {1.6f, .95f}, 1.25f, 3);
        auto pipes = f.as(kit.parts.chimney);
        vent(kit, z(.5f * x, -.45f * y), .36f, .045f, pipes);
        vent(kit, z(-.43f * x, -.54f * y), .34f, .045f, pipes);
        scatter_roof_clutter(kit, f, stack ? keep_clear(top, {{{-1, -.7f}, {1, .7f}}}) : top, seed.child("clutter"));
    }
    // Granite treads run up to the sill between iron rails.
    void steps() {
        auto f = kit.group("Entry steps", kit.parts.stairs);
        int n = std::max(1, int(std::ceil(ground / .19f)));
        float sill = ground - .05f, rise = sill / n;
        for (int i = 0; i < n; ++i) {
            float z = sill - rise * i, depth = i ? .36f : 1.05f, from = i ? 1.05f + .34f * (i - 1) : 0.f;
            f.box({0, y + from + depth / 2, z / 2 - .08f}, {2.5f + .16f * i, depth, z + .16f}, granite, .014f, .15f * (i - 1));
        }
        for (float s : {-1.f, 1.f}) {
            Vec3 a{s * 1.14f, y + .1f, sill}, b{s * 1.14f, y + .95f, sill}, c{s * 1.14f, y + 1.17f + .34f * (n - 1), 0};
            for (Vec3 q : {a, b, c}) f.rod(q, q + Z * .9f, .014f, iron, 8);
            f.rod(a + Z * .9f, b + Z * .9f, .019f, iron, 8);
            f.rod(b + Z * .9f, c + Z * .9f, .019f, iron, 8);
            for (int i = 1; i < 8; ++i) {
                f.rod(lerp(a, b, i / 8.f), lerp(a, b, i / 8.f) + Z * .9f, .007f, iron, 6);
                f.rod(lerp(b, c, i / 8.f) + Z * .1f, lerp(b, c, i / 8.f) + Z * .9f, .007f, iron, 6);
            }
        }
    }
    void lamppost(Frame f) {
        constexpr Vec2 turned[]{{.1f, -.2f}, {.1f, .1f}, {.085f, .14f}, {.06f, .17f}, {.048f, .3f}, {.052f, .9f}, {.045f, 1.55f},
                                {.062f, 1.6f}, {.062f, 1.63f}, {.034f, 1.7f}, {.05f, 1.78f}, {0, 1.79f}};
        constexpr Vec2 cap[]{{.15f, 2.11f}, {.15f, 2.13f}, {.05f, 2.24f}, {.03f, 2.27f}, {.03f, 2.31f}, {0, 2.32f}};
        constexpr Vec2 tray[]{{.04f, 1.77f}, {.09f, 1.79f}, {.09f, 1.8f}, {0, 1.8f}};
        f.lathe(turned, white, 18);
        f.lathe(cap, iron, 12);
        f.lathe(tray, iron, 12);
        for (int i = 0; i < 4; ++i) f.rod(radial(i * kHalfPi + .785f) * .07f + Z * 1.79f, radial(i * kHalfPi + .785f) * .13f + Z * 2.12f, .007f, iron, 6);
        f.rod({0, 0, 1.8f}, {0, 0, 1.98f}, .02f, kit.mat.curtain, 10);
    }
    void garden(const Rect2D& house, const Rect2D& lot) {
        Yard g{kit, lot};
        g.bare = {house, {{-1.4f, y}, {1.4f, front + 1.75f}}, {{-.8f, -y - 1.9f}, {.8f, -y}},
                  {{-.58f * x - .8f, -y - 1.6f}, {-.58f * x + .8f, -y}}};
        add_feathered_apron(kit, house, {.margin = .8f, .cell = .12f, .grass = 0});
        g.pave({{-.72f, front + 1.7f}, {.72f, front + 6.6f}}, 1, 4, .05f, seed.child("walk"));
        if (lot.contains({1.55f, front + 5.4f})) lamppost(g.ground.offset(1.55f, front + 5.4f, 0));

        uint32_t bark = g.scraps(seed.child("bark"), mat_id(B::PonderosaBarkFissure), {.06f, .022f, .011f}, 34);
        M mulch = g.look("forest_duff", {.05f, .033f, .023f}, .13f, .96f);
        const Rect2D beds[]{{{1.34f, front + .04f}, {x + .5f, front + 1.35f}}, {{-x - .5f, front + .04f}, {-1.34f, front + 1.35f}},
                            {{x + .04f, -y + .4f}, {x + 1.05f, y - .1f}}, {{-x - 1.05f, -y + .4f}, {-x - .04f, y - .1f}},
                            {{1.3f, -y - 1.05f}, {x - .3f, -y - .04f}}};
        for (size_t i = 0; i < std::size(beds); ++i) g.bed(beds[i], seed.child("bed", i), mulch, bark);

        M box = g.leaf({.026f, .055f, .016f}, .46f, .3f), broad = g.leaf({.04f, .083f, .026f}, .5f);
        M maple = g.leaf(g.autumn({.036f, .074f, .02f}, {.3f, .06f, .018f}), .5f);
        M flower = g.look("stucco_white", {.5f, .52f, .46f}, .66f, .8f);
        float bloom = kit.env.season > .4f && kit.env.season < .72f ? 1.f : 0;
        const uint32_t tight[]{g.sprig(seed.child("box", 0), {box, .032f, .017f, .11f, 28, .1f, .85f}),
                               g.sprig(seed.child("box", 1), {box, .03f, .017f, .12f, 30, .1f, .85f})};
        const uint32_t loose[]{g.sprig(seed.child("hydrangea", 0), {broad, .115f, .075f, .17f, 9, .35f, .95f, flower, bloom}),
                               g.sprig(seed.child("hydrangea", 1), {broad, .11f, .075f, .19f, 10, .35f, .95f}),
                               g.sprig(seed.child("hydrangea", 2), {broad, .11f, .07f, .16f, 9, .35f, .95f})};
        const uint32_t crown[]{g.sprig(seed.child("maple", 0), {maple, .1f, .085f, .3f, 14, .35f, .9f}),
                               g.sprig(seed.child("maple", 1), {maple, .095f, .08f, .34f, 16, .35f, .9f})};
        InstanceGroup s[]{g.shrub(seed.child("shrub", 0), tight, 620, .07f, g.leafage(true), 2.f),
                          g.shrub(seed.child("shrub", 1), tight, 620, .1f, g.leafage(true), 2.f),
                          g.shrub(seed.child("shrub", 2), loose, 170, .28f, g.leafage(false), 1.5f)};
        for (float side : {-1.f, 1.f}) {
            g.plant(s[0], {side * 1.75f, front + .75f}, .42f, .82f);
            for (int i = 0; 2.65f + .86f * i < x - .7f; ++i) g.plant(s[i % 2], {side * (2.65f + .86f * i), front + .62f}, .46f, .68f);
            g.plant(s[2], {side * (x - .15f), front + .72f}, .6f, .95f);
            for (int i = 0; -y + 1 + 1.15f * i < y - .6f; ++i) g.plant(s[i % 3 == 1 ? 2 : i % 2], {side * (x + .55f), -y + 1 + 1.15f * i}, .5f, .74f);
        }
        for (int i = 0; 1.9f + 1.15f * i < x - .5f; ++i) g.plant(s[i % 2 ? 2 : 0], {1.9f + 1.15f * i, -y - .55f}, .5f, .75f);
        g.place(s);
        g.tree(seed.child("maple"), {-x - 2.9f, -1.6f, 0}, {8.6f, 2.5f, .14f, 1, .28f, 26, 10, 1.6f, kit.mat.timber}, crown);
        g.lawn(30);
    }
    void build(bool stack) {
        Rect2D house{{-x, -y}, {x, y}}, lot = Yard::scaled(house, {{-x - 3.4f, -y - 3.3f}, {x + 2.8f, front + 6.5f}}, p.site_context);
        settle(kit, lot, 3.6f);
        recolor(kit, kit.mat.brick, dyed(in, "brick", {.185f, .078f, .054f}), .22f);
        add_foundation_skirt(kit, house, ground - .06f, .9f, 0, granite);
        walls();
        cover(stack);
        if (p.porch_depth > 0) veranda(kit, p.width, 0, y, floors > 1 ? ground + storey + .45f : soffit - .05f, 0, roof.covering);
        else steps();
        if (p.site_context > .01f) garden(house, lot);
        // The pediment stands where an awning would hang.
        dress_facade(kit, {.sheltered = true, .eave = soffit, .front = y + p.porch_depth, .plain_front = p.porch_depth <= 0});
    }
};

bool generate(Seed seed, const AssetParams& in, const EnvState& env, AssetGeometry& asset) {
    asset = {};
    asset.asset_name = "colonial_two_story_house";
    asset.category = "building.residential";
    stock(asset, B::DarkPaintedWood, "colonial_clapboard", {.56f, .555f, .525f}, .6f, .54f, D::StuccoTrowel, .03f, 300);
    stock(asset, B::DarkInterior, "colonial_shingle", {.078f, .078f, .08f}, .085f, .9f, D::StuccoTrowel, .22f, 190);
    auto p = StructureParams::from_asset_params(
        in, {.width = 12.5f, .depth = 8.5f, .stories = 2, .eave_height = 6.34f, .ridge_height = 9.4f, .foundation_height = .55f,
             .wall_material = "colonial_clapboard", .roof_material = "colonial_shingle", .roof_chimney = 1},
        {.width = {7.5f, 24}, .depth = {6, 16}, .stories = {1, 4}, .eave_height = {3.4f, 14}});
    // The central stack is authored, so the clutter pass must not add another.
    bool stack = Rng(seed.child("chimney?")).chance(p.roof_chimney);
    p.roof_chimney = 0;
    StructureKit kit(asset, p, seed, env);
    Colonial{kit, in}.build(stack);
    return seal(kit, 1190 * p.width * p.depth);
}
} // namespace

SIERRA_DEFINE_ASSET("colonial_two_story_house", "building.residential",
                    "Five-bay New England Colonial with louvered shutters, pedimented entry and central chimney", generate)
