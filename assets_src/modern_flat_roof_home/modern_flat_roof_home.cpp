#include "sierra/structure_gen.hpp"

namespace {
using namespace sierra;
using namespace sierra::structgen;
using M = MaterialId;
using B = BuiltinMaterial;
using D = MicroDetailType;
constexpr Vec3 Y{0, 1, 0}, Z{0, 0, 1};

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

// Paving, beds, shrubs and turf on a lot that grows with site_context. Whatever falls outside the lot is clipped.
struct Yard {
    struct Foliage {
        M mat;
        float length, width, stem;
        int leaves;
        float droop = .25f, spread = .75f;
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

// Contemporary residence, 15 x 10 m, facing +Y. A cedar volume cantilevers porch_depth beyond a glazed ground floor.
// The garage reaches wing_ratio of the width past it under a lower roof, and a concrete fin runs through both storeys.
struct Modern {
    StructureKit& kit;
    const AssetParams& in;
    const StructureParams& p = kit.params;
    const Seed seed = kit.seed;
    static constexpr float over = .95f, thick = .38f; // roof slabs
    const float R = p.width / 2, L = -R, F = p.depth / 2, back = -F, ground = p.foundation_height, line = F - p.porch_depth;
    const float levels = storeys(p, 3.2f), storey = (p.eave_height + .17f - ground) / levels, glass = p.window_ratio / .3f;
    const int floors = int(levels + .3f);
    const bool raised = floors > 1;
    const float step = L + p.wing_ratio * p.width, fin = L + std::max(p.wing_ratio * p.width + 2, 4.6f), hall = fin + .45f, corner = R - .7f;
    const float soffit = ground + storey - .3f; // underside of the first slab
    const bool level = p.roof_type == RoofType::Flat || p.roof_type == RoofType::Parapet;
    const Vec2 centre{raised ? (step + R) / 2 : 0, 0};
    const RoofSpec roof = covered();
    const RoofSurface top = roof_surface(roof);
    const float under = level ? roof.eave_z - thick + .13f : top.z(0, F + roof.overhang) - roof.fascia;
    const Frame shell = kit.group("Walls", kit.parts.wall);
    const M cedar = kit.mat.wall, charcoal = kit.mat.trim;
    const M concrete = finish(B::CastConcrete, "modern/board_formed", dyed(in, "concrete", {.245f, .238f, .225f}), .27f, .82f, D::LimeMortar, 62);
    const M aluminum = paint(kit, "modern/dark_anodized", dyed(in, "frame", {.024f, .024f, .026f}), .05f, .36f);
    const M deckwood = finish(B::WeatheredTimber, "modern/deck", {.17f, .098f, .055f}, .36f, .68f, D::WoodGrain, 45);
    const M fabric = finish(B::WeatheredTimber, "modern/upholstery", {.16f, .155f, .145f}, .3f, .95f, D::StuccoTrowel, 200);
    const M linen = finish(B::WeatheredTimber, "modern/linen", {.55f, .53f, .48f}, .6f, .95f, D::StuccoTrowel, 200);

    M finish(B base, const char* name, Vec3 rgb, float nir, float rough, D detail, float scale) const {
        M id = kit.materials.finish(base, name, rgb, nir, rough);
        kit.materials.tune(id, [&](PhysicalMaterial& m) {
            m.micro_detail = detail;
            m.bump_scale = scale;
        });
        return id;
    }
    RoofSpec covered() const {
        auto r = RoofSpec::from(p);
        r.covering = covering(p, "roof_material", p.roof_material, Covering::Membrane);
        r.width = raised ? R - step : p.width;
        r.overhang = r.rake = over;
        r.fascia = .2f;
        if (level) r.gutter = Gutter::None;
        r.downspouts = !raised; // they would land on the garage front
        return r;
    }

    // --- Claddings and glazing
    // Vertical battens over a black membrane. Their sides carry the shadow gaps.
    void slats(Frame f, const WallArea& a, Seed key) {
        if (p.has("wall_material")) return add_cladding(kit, f, a, key, covering_of(p.wall_material), cedar);
        Rect2D r = a.bounds();
        f.panel(a, rect_polygon(r), [](Vec2) { return .002f; }, kit.mat.dark);
        int n = std::max(1, int(r.size().x / .088f));
        float dx = r.size().x / n;
        for (int i = 0; i < n; ++i) {
            Rng rng(key.child("slat", i));
            float u = r.lo.x + dx * i, tint = rng.range(-.75f, .7f), proud = rng.range(.036f, .04f), joint = lerpf(r.lo.y, r.hi.y, rng.range(.25f, .75f));
            for (auto [y0, y1, t] : {std::array{r.lo.y, joint - .0015f, tint}, {joint + .0015f, r.hi.y, -tint * .7f}})
                f.panel(a, rect_polygon({{u + .01f, y0}, {u + dx - .01f, y1}}), [&](Vec2) { return proud; }, cedar, t, kAllEdges);
        }
    }
    // The imprint of rough-sawn boards, with cone holes from the form ties.
    void board_formed(Frame f, const WallArea& a, Seed key) {
        Rect2D r = a.bounds();
        constexpr float h = .142f;
        for (int j = 0; r.lo.y + j * h < r.hi.y; ++j) {
            Rng rng(key.child("form", j));
            float u = r.lo.x - rng.range(0, 2.4f);
            while (u < r.hi.x) {
                float w = rng.range(2.1f, 3.4f), depth = .012f + rng.range(0, .0055f), tint = rng.range(-.42f, .38f);
                for (int k = 0; k < 4; ++k)
                    f.panel(a, rect_polygon({{u + w * k / 4, r.lo.y + j * h}, {u + w * (k + 1) / 4, r.lo.y + (j + 1) * h - .0025f}}),
                            [&](Vec2 q) { return depth + .0012f * gradient_noise(Vec3{q.x * 3, q.y * 40, float(j)}); }, concrete, tint, kButtEdge | kTopEdge);
                u += w;
            }
        }
        f.panel(a, rect_polygon(r), [](Vec2) { return .008f; }, concrete, -.6f);
        for (float u = r.lo.x + .45f; u < r.hi.x - .1f; u += 1.2f)
            for (float v = r.lo.y + .5f; v < r.hi.y - .1f; v += .994f)
                if (std::none_of(a.holes.begin(), a.holes.end(), [&](const Rect2D& q) { return q.contains({u, v}, .05f); }))
                    f.rod({u, v, .01f}, {u, v, .0195f}, .017f, kit.mat.dark, 12);
    }
    struct Glazing {
        Rect2D r;
        int bays = 1;
        bool curtain = true;
        float room = 0;
    };
    // Frameless-looking bays of fixed glass. Curtains are drawn back to the outer ones.
    void glaze(Frame f, const Glazing& g, Seed key) {
        float w = g.r.size().x / g.bays;
        for (int i = 0; i < g.bays; ++i) {
            bool end = i == 0 || i == g.bays - 1;
            add_recessed_window(kit, f.offset(g.r.lo.x + (i + .5f) * w, g.r.lo.y, 0), key.child("bay", i),
                                {.width = w, .height = g.r.size().y, .sash = Sash::Fixed, .columns = 1, .rows = 1, .recess = .11f, .casing = .002f,
                                 .header = Header::None, .cover = g.curtain && end ? WindowCover::Curtain : WindowCover::None, .room = g.room, .frame = aluminum});
        }
    }
    static Frame plane(Frame site, Vec2 a, Vec2 b) {
        Vec3 d{b.x - a.x, b.y - a.y, 0};
        return site.facing({(a.x + b.x) / 2, (a.y + b.y) / 2, 0}, cross(normalize(d), Z));
    }
    // Walls run left to right as seen from outside.
    void wall(Vec2 a, Vec2 b, float z0, float z1, bool timber, const char* tag, std::vector<Glazing> lights = {}, std::vector<Rect2D> bare = {}) {
        float half = length(b - a) / 2;
        if (half < .1f) return;
        auto f = plane(shell, a, b);
        Seed key = seed.child(tag);
        auto area = WallArea::rectangle({{-half, z0}, {half, z1}});
        if (kit.shared(f)) lights.clear();
        std::erase_if(lights, [&](auto& g) { return glass < .05f || g.r.lo.x < -half + .05f || g.r.hi.x > half - .05f || g.r.hi.y > z1; });
        for (auto& r : bare) area.holes.push_back(r);
        for (auto& g : lights) area.holes.push_back(g.r);
        f.as(kit.parts.interior).panel(area, area.pieces[0], [](Vec2) { return -.2f; }, kit.mat.plaster);
        timber ? slats(f, area, key) : board_formed(f, area, key);
        for (size_t i = 0; i < lights.size(); ++i) glaze(f, lights[i], key.child("glass", i));
    }
    Glazing light(float u, float y, float w, float h, int bays, bool curtain = true, float room = 0) const {
        return {Rect2D::at(u, y, w * clampf(glass, .4f, 1.2f), h), bays, curtain, room};
    }

    // --- Ground floor
    void base() {
        bool timber = !raised;
        float garage = fin - L, k = p.depth / 10, bay = std::min(4.5f, garage - .7f), high = std::min(2.42f, soffit - .5f), foot = ground - .32f;
        float tall = soffit - ground;
        wall({fin, line}, {L, line}, foot, soffit, false, "garage_front", {}, {Rect2D::at(.05f, .08f, bay, high)});
        wall({L, line}, {L, back}, foot, soffit, timber, "garage_side", {light(1.9f * k, ground + .63f * tall, 2.4f, .62f, 2, false, 1.1f)});
        float mid = (L + corner) / 2, open = std::min(4.6f, corner - hall - 1.4f), kitchen = hall + 1.15f - mid;
        wall({L, back}, {corner, back}, foot, soffit, timber, "rear", {light(corner - .65f - open / 2 - mid, ground, open, .89f * tall, 3), light(kitchen - .2f, ground + 1.03f, 1.2f, .45f * tall, 1, false)});
        wall({corner, back}, {corner, line - 4}, foot, soffit, timber, "east");
        // Living room corner: glass on two sides under the cantilever.
        float left = hall + 1.75f, span = corner - left;
        glaze(plane(shell, {corner, line}, {left, line}), {{{-span / 2 + .02f, ground}, {span / 2, soffit}}, std::max(2, int(std::lround(span / 1.7f)))}, seed.child("living_front"));
        glaze(plane(shell, {corner, line - 4}, {corner, line}), {{{-1.98f, ground}, {1.98f, soffit}}, 2}, seed.child("living_side"));
        shell.as(kit.parts.trim).box({corner - .06f, line - .06f, (ground + soffit) / 2}, {.13f, .13f, tall}, aluminum, .004f);
        entry(shell.facing({hall + .92f, line, ground}, Y), tall);
        garage_door(shell.facing({(fin + L) / 2 - .05f, line, .08f}, Y), bay, high);
        storey_deck({{hall, back + .22f}, {corner - .22f, line - .24f}}, ground, soffit - .06f);
        shell.as(kit.parts.interior).box({hall + .02f, (back + line) / 2, (ground + soffit) / 2}, {.04f, line - back - .5f, tall}, kit.mat.plaster);
        furnish();

        // Concrete fin, 0.45 m thick, through both storeys and the roof.
        float crown = (level ? roof.eave_z + .13f : roof.eave_z) + .84f, from = line - 4.2f, to = F + 1.5f;
        const Vec2 c[]{{hall, from}, {hall, to}, {fin, to}, {fin, from}};
        for (int i = 0; i < 4; ++i) {
            float h = length(c[(i + 1) % 4] - c[i]) / 2;
            board_formed(plane(shell, c[i], c[(i + 1) % 4]).offset(0, 0, .004f), WallArea::rectangle({{-h, -.4f}, {h, crown}}), seed.child("fin", i));
        }
        shell.box({(fin + hall) / 2, (from + to) / 2, crown}, {.49f, to - from + .04f, .035f}, charcoal, .004f);
    }
    // Floor and ceiling of an open storey. The walls bring their own inner leaves.
    void storey_deck(Rect2D r, float floor, float ceiling) {
        auto f = shell.as(kit.parts.interior);
        Vec2 c = r.center(), s = r.size();
        f.box({c.x, c.y, floor - .02f}, {s.x, s.y, .04f}, kit.mat.board);
        f.box({c.x, c.y, ceiling + .02f}, {s.x, s.y, .04f}, kit.mat.plaster);
        f.box({c.x, lerpf(r.lo.y, r.hi.y, .38f), (floor + ceiling) / 2}, {s.x, .1f, ceiling - floor}, kit.mat.plaster);
    }
    // Oversized pivot door in vertical-grain cedar with a full-height pull, beside a glazed strip.
    void entry(Frame f, float h) {
        kit.record(StructureKit::Fixture::Kind::Door, f.offset(-.1f, 0, 0), {1.33f, h});
        const M timber = kit.street_door(f, {.material = cedar}).material;
        auto d = f.as(kit.parts.door), t = f.as(kit.parts.trim);
        for (float u : {-.8f, .6f}) t.box({u, h / 2, -.07f}, {.05f, h, .18f}, aluminum, .003f);
        d.box({-.1f, h / 2, -.1f}, {1.33f, h - .03f, .05f}, aluminum);
        for (int i = 0; i < 9; ++i) {
            float tint = Rng(seed.child("door_board", i)).range(-.4f, .4f);
            d.box({-.1f + (i - 4) * .1455f, h / 2, -.066f}, {.1425f, h - .04f, .022f}, timber, .002f, tint);
        }
        d.rod({-.6f, .35f, .03f}, {-.6f, h - .55f, .03f}, .014f, aluminum, 10);
        for (float y : {.55f, h - .75f}) d.rod({-.6f, y, -.06f}, {-.6f, y, .03f}, .009f, aluminum, 8);
        glaze(f, {{{.61f, 0}, {.9f, h}}, 1, false, 1.1f}, seed.child("sidelight"));
        f.as(kit.parts.stairs).box({0, -.06f, .8f}, {1.75f, .12f, 1.75f}, kit.mat.concrete, .01f);
        f.as(kit.parts.foundation).box({0, -.3f, .75f}, {1.6f, .4f, 1.5f}, kit.mat.concrete);
    }
    void garage_door(Frame f, float w, float h) {
        auto d = f.as(kit.parts.door), t = f.as(kit.parts.trim);
        for (float k : {-1.f, 1.f}) t.box({k * (w / 2 - .015f), h / 2, -.07f}, {.03f, h, .2f}, aluminum, .003f);
        t.box({0, h - .015f, -.07f}, {w, .03f, .2f}, aluminum, .003f);
        d.box({0, h / 2, -.13f}, {w - .04f, h - .02f, .04f}, kit.mat.dark);
        int n = int(h / .1403f);
        for (int j = 0; j < n; ++j)
            for (int i = 0; i < 2; ++i) {
                Rng rng(seed.child("garage_board", j).child(i));
                float split = -.4f + 1.1f * ((j * 7) % 5) / 5, tint = rng.range(-.6f, .55f), edge = w / 2 - .035f;
                float a = i ? split + .001f : -edge, b = i ? edge : split - .001f;
                d.box({(a + b) / 2, .07f + .1403f * j, -.1f}, {b - a, .134f, .03f}, cedar, .003f, tint);
            }
    }
    // Seen through the living room glass: sofa, rug, island and pendants.
    void furnish() {
        auto f = shell.as(kit.parts.interior).offset(corner - 3.2f, line - 3.6f, ground);
        f.box({0, 1.1f, .015f}, {3.4f, 2.4f, .02f}, linen);
        f.box({0, .15f, .22f}, {2.5f, .95f, .32f}, fabric, .05f);
        f.box({0, -.24f, .5f}, {2.5f, .22f, .56f}, fabric, .06f);
        for (float s : {-1.f, 1.f}) f.box({s * 1.2f, .15f, .36f}, {.2f, .95f, .36f}, fabric, .05f);
        f.box({0, 1.5f, .32f}, {1.2f, .62f, .04f}, kit.mat.board, .008f);
        for (float s : {-.5f, .5f}) f.box({s, 1.5f, .16f}, {.04f, .5f, .3f}, aluminum);
        if (corner - hall < 7) return;
        f.box({-3, .1f, .45f}, {.95f, 2.5f, .9f}, kit.mat.plaster, .006f);
        f.box({-3, .1f, .92f}, {1.02f, 2.6f, .04f}, charcoal, .004f);
        for (float y : {-.6f, .1f, .8f}) {
            f.rod({-3, y, soffit - ground - .06f}, {-3, y, 1.78f}, .004f, aluminum, 6);
            f.rod({-3, y, 1.78f}, {-3, y, 1.58f}, .05f, aluminum, 18, 0, 3);
        }
    }

    // --- Cedar volume
    void upper() {
        float mid = (step + R) / 2, half = (R - step) / 2, k = half / 5.85f, d = p.depth / 10, deep = F - .85f;
        float x0 = hall + 2.45f, x1 = R - 1.05f;
        auto t = shell.as(kit.parts.trim);
        for (int n = 1; n < floors; ++n) {
            float floor = ground + n * storey, ceiling = n + 1 < floors ? floor + storey - .3f : under - .08f, tall = ceiling - floor;
            float z0 = floor - .02f, z1 = n + 1 < floors ? floor + storey - .02f : under + .02f;
            auto tag = [&, name = std::string()](const char* side) mutable { return (name = std::string(side) + std::to_string(n)).c_str(); };
            // The loggia is cut out of the front elevation, 0.85 m deep.
            Rect2D loggia{{mid - x1, floor + .02f}, {mid - x0, floor + .963f * tall}};
            wall({R, F}, {step, F}, z0, z1, true, tag("upper_front"), {light(half - 1.13f, floor + .167f * tall, .85f, .76f * tall, 1)}, {loggia});
            wall({step, F}, {step, back}, z0, z1, true, tag("upper_west"), {light(-2.6f * d, floor + .28f * tall, 1.5f, .65f * tall, 1), light(2.7f * d, floor + .59f * tall, 2.2f, .3f * tall, 2, false)});
            wall({step, back}, {R, back}, z0, z1, true, tag("upper_rear"),
                 {light(-3.4f * k, floor + .3f * tall, 1.9f * std::min(1.f, k), .63f * tall, 2), light(.4f * k, floor + .57f * tall, 1.3f * std::min(1.f, k), .31f * tall, 1, false),
                  light(3.7f * k, floor + .037f * tall, 2.6f * std::min(1.f, k), .87f * tall, 2)});
            wall({R, back}, {R, F}, z0, z1, true, tag("upper_east"), {light(2.2f * d, floor + .037f * tall, 2.5f * std::min(1.f, d), .89f * tall, 2), light(-2.5f * d, floor + .555f * tall, 1.9f * std::min(1.f, d), .31f * tall, 1, false)});
            storey_deck({{step + .22f, back + .22f}, {R - .22f, deep - .1f}}, floor, ceiling);

            float wide = x1 - x0, c = (x0 + x1) / 2, h = loggia.size().y, zc = loggia.center().y;
            glaze(shell.facing({0, deep, 0}, Y), {{{-x1 + .03f, loggia.lo.y}, {-x0 - .03f, loggia.hi.y}}, std::max(2, int(std::lround(wide / 1.9f)))}, seed.child("loggia", n));
            // Closes the plan between the recess and the side walls.
            for (float s : {-1.f, 1.f}) t.as(kit.parts.interior).box({s < 0 ? x0 - .05f : x1 + .05f, deep - .1f, zc}, {.1f, .3f, h}, kit.mat.plaster);
            for (float u : {x0 - .012f, x1 + .012f}) t.box({u, F - .4f, zc}, {.03f, .95f, h}, cedar);
            t.box({c, F - .4f, loggia.hi.y + .012f}, {wide, .95f, .03f}, cedar);
            for (int i = 0; i < 6; ++i) t.box({c, deep + .1f + .146f * i, loggia.lo.y - .012f}, {wide, .138f, .024f}, deckwood, .003f, .3f * std::sin(i * 9.f));
            // Reveal frame and a frameless glass balustrade.
            auto f = shell.facing({c, F, zc}, Y).as(kit.parts.trim);
            for (float s : {-1.f, 1.f}) {
                f.box({s * wide / 2, 0, .03f}, {.045f, h + .045f, .16f}, aluminum, .003f);
                f.box({0, s * h / 2, .03f}, {wide, .045f, .16f}, aluminum, .003f);
            }
            for (int i = 0; i < 4; ++i) f.as(kit.parts.glass).offset((i - 1.5f) * (wide - .08f) / 4, -h / 2 + .525f, .02f).pane((wide - .08f) / 4 - .02f, .95f, kit.mat.glass);
            f.box({0, -h / 2 + 1.015f, .02f}, {wide - .06f, .03f, .04f}, aluminum, .004f);
            f.box({0, -h / 2 + .05f, .02f}, {wide - .04f, .07f, .05f}, aluminum, .003f);
            for (float s : {-1.f, 1.f}) {
                t.box({mid, s * (F + .02f), floor - .15f}, {2 * half + .1f, .06f, .3f}, charcoal, .004f);
                t.box({s > 0 ? R + .02f : step - .02f, 0, floor - .15f}, {.06f, p.depth + .1f, .3f}, charcoal, .004f);
            }
        }
    }
    // Downlights recessed into the lining over the entrance terrace.
    void downlights(float z) {
        if (p.porch_depth < .6f) return;
        auto t = shell.as(kit.parts.trim);
        for (float x = hall + 1.15f, y = (line + F) / 2; x < R - .4f; x += 1.9f) {
            t.rod({x, y, z - .011f}, {x, y, z}, .055f, aluminum, 18);
            t.rod({x, y, z - .014f}, {x, y, z}, .036f, linen, 18);
        }
    }
    // Tongue-and-groove lining on the underside of an overhang.
    void boards(Frame f, Rect2D r, float z, Seed key) {
        int n = int(r.size().y / .128f);
        float dy = r.size().y / n;
        for (int i = 0; i < n; ++i) {
            Rng rng(key.child("board", i));
            float x = lerpf(r.lo.x, r.hi.x, rng.range(.25f, .75f)), tint = rng.range(-.6f, .6f), y = r.lo.y + dy * i;
            for (auto [a, b, t] : {std::array{r.lo.x, x, tint}, {x, r.hi.x, -.8f * tint}})
                f.poly({{a + .001f, y + dy - .003f, z}, {b - .001f, y + dy - .003f, z}, {b - .001f, y + .003f, z}, {a + .001f, y + .003f, z}}, cedar, t);
        }
        f.box({r.center().x, r.center().y, z + .02f}, {r.size().x, r.size().y, .03f}, kit.mat.dark);
    }

    // --- Roofs
    // Level slab: cedar lining, two-step fascia and metal coping around a membrane that drains toward the street.
    void slab(Frame f, const RoofSpec& s, Seed key) {
        Vec2 half{s.width / 2 + s.overhang, s.depth / 2 + s.overhang};
        float z = s.eave_z + .13f - thick;
        add_roof_envelope(kit, f, s, key);
        boards(f, {half * -1 + Vec2(.03f), half - Vec2(.03f)}, z + .004f, key.child("lining"));
        auto t = f.as(kit.parts.trim);
        for (float k : {-1.f, 1.f}) {
            for (auto [lift, h, out] : {std::array{thick * .36f, thick * .72f, .03f}, {thick * .86f, thick * .3f, .065f}}) {
                t.box({0, k * (half.y + out - .02f), z + lift}, {2 * (half.x + out), .04f, h}, charcoal, .004f);
                t.box({k * (half.x + out - .02f), 0, z + lift}, {.04f, 2 * (half.y + out) - .08f, h}, charcoal, .004f);
            }
            t.box({0, k * (half.y - .02f), z + thick + .012f}, {2 * half.x + .18f, .2f, .02f}, charcoal, .004f);
            t.box({k * (half.x - .02f), 0, z + thick + .012f}, {.2f, 2 * half.y - .24f, .02f}, charcoal, .004f);
            // The upstand behind the coping, with joints every 3 m.
            t.box({0, k * (half.y - .1f), z + thick - .08f}, {2 * half.x - .1f, .04f, .18f}, kit.mat.roof);
            t.box({k * (half.x - .1f), 0, z + thick - .08f}, {.04f, 2 * half.y - .1f, .18f}, kit.mat.roof);
            for (float x = 1.5f - half.x; x < half.x; x += 3) t.box({x, k * (half.y - .02f), z + thick + .018f}, {.09f, .21f, .018f}, kit.mat.flashing, .002f);
        }
    }
    void skylight(Frame f, float w, float d) {
        M rim = kit.mat.roof;
        for (float k : {-1.f, 1.f}) {
            f.box({0, k * (d / 2), .1f}, {w + .1f, .07f, .3f}, rim, .006f);
            f.box({k * (w / 2), 0, .1f}, {.07f, d - .06f, .3f}, rim, .006f);
            f.box({0, k * (d / 2), .265f}, {w + .16f, .1f, .04f}, aluminum, .005f);
            f.box({k * (w / 2), 0, .265f}, {.1f, d - .08f, .04f}, aluminum, .005f);
        }
        f.as(kit.parts.interior).box({0, 0, .02f}, {w, d, .06f}, kit.mat.plaster);
        int n = w > 2 ? 3 : 1;
        float pane = (w - .06f) / n;
        for (int i = 0; i < n; ++i) {
            f.as(kit.parts.glass).offset((i + .5f) * pane - (w - .06f) / 2, 0, .272f).local(Mat4::rotation_x(.02f)).pane(pane, d - .08f, kit.mat.glass);
            if (i) f.box({i * pane - (w - .06f) / 2, 0, .28f}, {.04f, d - .06f, .035f}, aluminum, .004f);
        }
    }
    void cover() {
        auto r = kit.group("Roof", kit.parts.roof), f = r.offset(centre.x, centre.y, 0), fittings = kit.group("Roof fittings", kit.parts.chimney);
        if (level && p.roof_type == RoofType::Flat) slab(f, roof, seed.child("upper"));
        else add_roof_envelope(kit, f, roof, seed.child("upper"));
        if (!level || p.roof_type == RoofType::Parapet)
            for (auto side : kWallSides) {
                auto area = roof_wall_area(roof, side, under - .02f);
                if (!area.pieces.empty()) slats(wall_frame(shell.offset(centre.x, centre.y, 0), roof, side), area, seed.child("attic", int(side)));
            }
        if (raised) {
            boards(r, {{step - .02f, back - .02f}, {R + .02f, F + .02f}}, soffit + .02f, seed.child("cantilever"));
            if (step - L > .6f) {
                // The garage roof stops against the cedar volume.
                RoofSpec low{.type = RoofType::Flat, .width = step - L - .8f, .depth = line - back, .eave_z = soffit + thick - .13f, .ridge_z = soffit + thick};
                low.overhang = low.rake = .85f;
                low.fascia = .2f;
                low.gutter = Gutter::None;
                low.covering = roof.covering;
                slab(r.offset((step + L - .8f) / 2, (line + back) / 2, 0), low, seed.child("lower"));
                float x = L + .37f * (step - L);
                vent(kit, {x, .56f * back, low.eave_z + .06f}, .34f, .05f, fittings);
            }
        }
        downlights(raised ? soffit + .02f : under + .004f);

        auto on = [&](float u, float v) { return Vec3{centre.x + u, v, top.z(u, v)}; };
        for (auto [x, y, h] : {std::array{.25f, .22f, .42f}, {-5.05f, -3.4f, .36f}, {.35f, -4.2f, .3f}}) vent(kit, on(x * roof.width / 11.7f, y * F / 5), h, .05f, fittings);
        std::vector<Rect2D> taken{{{fin - .65f - centre.x, line - 4.5f}, {hall + .65f - centre.x, F}}};
        if (level) {
            // Glazed skylights over the stair and the bath, unless solar arrays take their place.
            for (auto [x, y, w, d] : {std::array{hall + 1.4f - centre.x, line - 5, 2.2f, 1.15f}, {.19f * roof.width, -.52f * F, 1.2f, 1.2f}}) {
                if (p.roof_solar > 0) break;
                skylight(f.offset(x, y, top.z(x, y)), w, d);
                taken.push_back(Rect2D::at(x, y - d / 2 - .3f, w + .6f, d + .6f));
            }
            if (kit.params.roof_hvac > 0) {
                // Refrigerant lines on rubber sleepers.
                float x = .05f * roof.width;
                for (float y : {.22f, .3f}) fittings.rod(on(x, y) + Z * .1f, on(x + 3, y) + Z * .1f, .02f, y > .25f ? kit.mat.rubber : kit.mat.flashing, 8);
                for (float u : {.4f, 1.3f, 2.2f}) fittings.box(on(x + u, .26f) + Z * .04f, {.1f, .34f, .09f}, kit.mat.rubber, .008f);
                taken.push_back({{x - .2f, 0}, {x + 3.1f, .5f}});
            }
        }
        scatter_roof_clutter(kit, kit.group("Roof equipment", kit.parts.hvac).offset(centre.x, centre.y, 0), keep_clear(top, taken), seed.child("clutter"));
    }

    // --- Yard
    void terrace(Yard& g) {
        Rect2D r{{hall + 2.1f, line + .06f}, {R + 1.8f, F + 3.1f}};
        if (!g.fit(r)) return;
        g.bare.push_back(r);
        auto f = kit.group("Deck", g.paving);
        Vec2 c = r.center(), s = r.size();
        for (int i = 0; i < int(s.y / .146f); ++i) {
            Rng rng(seed.child("deck", i));
            float y = r.lo.y + (i + .5f) * .146f, x = r.lo.x - rng.range(0, 2);
            while (x < r.hi.x) {
                float w = rng.range(2.4f, 3.7f), tint = rng.range(-.7f, .7f), z = rng.range(-.0012f, .0012f);
                float a = std::max(x + .0015f, r.lo.x), b = std::min(x + w - .0015f, r.hi.x);
                x += w;
                if (b - a > .05f) f.box({(a + b) / 2, y, ground - .032f + z}, {b - a, .14f, .028f}, deckwood, .003f, tint);
            }
        }
        f.box({c.x, c.y, ground - .13f}, {s.x - .3f, s.y - .3f, .16f}, kit.mat.dark);
        f.box({c.x, r.hi.y - .01f, ground - .1f}, {s.x, .03f, .16f}, deckwood, .004f);
        for (float x : {r.lo.x + .01f, r.hi.x - .01f}) f.box({x, c.y, ground - .1f}, {.03f, s.y, .16f}, deckwood, .004f);
        for (float u : {.2f, .54f, .88f})
            for (float v : {.12f, .92f}) f.box({r.lo.x + u * s.x, r.lo.y + v * s.y, -.12f}, {.3f, .3f, .34f}, concrete, .01f);
        if (p.site_context < .97f) return;
        // Two loungers, a low table and a tall planter.
        for (float x : {R - 1.2f, R + .2f}) {
            auto l = f.local(at({x, F + 1.3f, ground - .018f}) * Mat4::rotation_z(.12f * (x - R + .5f)));
            for (float k : {-.3f, .3f}) {
                l.box({k, .1f, .24f}, {.045f, 1.85f, .05f}, deckwood, .006f);
                for (float v : {-.75f, .85f}) l.box({k, v, .12f}, {.045f, .05f, .24f}, deckwood, .004f);
            }
            for (int i = 0; i < 13; ++i) l.box({0, -.2f + .095f * i, .272f}, {.62f, .075f, .016f}, deckwood, .003f);
            l.box({0, .4f, .325f}, {.6f, 1.24f, .09f}, linen, .03f);
            l.offset(0, -.52f, .48f).local(Mat4::rotation_x(-.62f)).box({}, {.6f, .76f, .09f}, linen, .03f);
        }
        f.box({R - .5f, F + 1.75f, ground + .2f}, {.45f, .45f, .4f}, concrete, .012f);
        f.box({R - 4.5f, F + 2.2f, ground + .27f}, {1.7f, .5f, .56f}, charcoal, .008f);
        f.box({R - 4.5f, F + 2.2f, ground + .53f}, {1.62f, .42f, .06f}, kit.mat.soil);
    }
    void garden(const Rect2D& lot) {
        Yard g{kit, lot};
        g.bare = {{{L, back}, {corner, line}}, {{fin, line}, {hall + 1.85f, F + 1.7f}}};
        add_feathered_apron(kit, {{L, back}, {corner, line}}, {.margin = .8f, .cell = .12f, .grass = 0});
        float bay = (fin + L) / 2;
        g.pave({{bay - 2.4f, line}, {bay + 2.35f, F + 5.1f}}, 2, 3, .07f, seed.child("drive"));
        // Large-format pavers with planted joints lead past the fin wall.
        for (int i = 0; i < 5; ++i) g.pave({{hall + .3f, F + .4f + .98f * i}, {hall + 1.8f, F + 1.26f + .98f * i}}, 1, 1, .075f, seed.child("paver", i));
        g.pave({{R - 6.2f, back - 2.1f}, {R - 1.2f, back - .03f}}, 3, 1, .16f, seed.child("terrace"));
        terrace(g);

        M cobble = g.look("river_cobbles", {.2f, .195f, .185f}, .23f, .7f), stony = g.look("gravel_road", {.17f, .163f, .152f}, .2f, .9f);
        uint32_t gravel = g.scraps(seed.child("gravel"), cobble, {.055f, .042f, .03f}, 46);
        const Rect2D beds[]{{{hall - .7f, F + 1.6f}, {hall + .2f, F + 5.1f}}, {{hall + 2.15f, F + 3.2f}, {R + 1.8f, F + 4.3f}}, {{corner + .06f, back + .1f}, {corner + 1.4f, line - .1f}},
                            {{L - 1.1f, back + .2f}, {L - .06f, line - .1f}}, {{L + .2f, back - 1}, {R - 6.3f, back - .05f}}};
        for (size_t i = 0; i < std::size(beds); ++i) g.bed(beds[i], seed.child("bed", i), stony, gravel);

        InstanceGroup reeds[]{{g.turf(seed.child("plume", 0), .95f, 300), {}, {}}, {g.turf(seed.child("plume", 1), .48f, 260), {}, {}}};
        auto reed = [&](int kind, float x, float y, float s, float foot = .03f) {
            if (!lot.contains({x, y})) return;
            Rng rng(seed.child("reed", uint64_t((x + 60) * 1000 + (y + 60) * 7)));
            float yaw = rng.range(0, kTwoPi), size = s * rng.range(.85f, 1.15f), shade = rng.range(.85f, 1.15f);
            InstanceState st;
            st.tint_scale = Vec3{1.35f, 1.12f, .85f} * shade;
            reeds[kind].add(at({x, y, foot}) * Mat4::rotation_z(yaw) * Mat4::scale(size), st);
            reeds[kind].add(at({x, y, foot}) * Mat4::rotation_z(yaw + 2.1f) * Mat4::scale({size * .7f, size * .7f, size * 1.1f}), st);
        };
        for (int i = 0; hall + 2.6f + .72f * i < R + 1.5f; ++i) reed(i % 3 == 0, hall + 2.6f + .72f * i, F + 3.72f + .16f * std::sin(i * 2.7f), 1);
        for (int i = 0; i < 5; ++i) reed(1, hall - .25f + .1f * std::sin(i * 3.f), F + 2 + .66f * i, 1.05f);
        for (int i = 0; back + .7f + .9f * i < line - .3f; ++i) reed(i % 2 == 0, corner + .82f + .15f * std::sin(i * 2.f), back + .7f + .9f * i, .95f);
        for (int i = 0; p.site_context > .97f && i < 4; ++i) reed(0, R - 5.05f + .37f * i, F + 2.2f, .8f, ground + .55f);
        g.place(reeds);
        for (auto [x, y, r] : {std::array{hall + 5.85f, F + 3.95f, .36f}, {hall + 6.5f, F + 3.6f, .22f}, {corner + .5f, -1.1f, .33f}, {hall - .27f, F + 4.7f, .26f}, {R + 1.1f, F + 3.85f, .3f}}) {
            if (!lot.contains({x, y})) continue;
            RockOptions o;
            o.part = g.litter;
            g.ground.offset(x, y, r * .28f).add(geom_ops::make_displaced_rock(seed.child("boulder", uint64_t(100 * (x + 40))), {r * 1.25f, r, r * .7f}, o));
        }

        M box = g.leaf({.026f, .055f, .017f}, .46f, .3f), birch = g.leaf(g.autumn({.05f, .092f, .026f}, {.4f, .27f, .035f}), .5f);
        const uint32_t tight[]{g.sprig(seed.child("box", 0), {box, .034f, .018f, .11f, 28, .1f, .85f}), g.sprig(seed.child("box", 1), {box, .032f, .018f, .12f, 30, .1f, .85f})};
        const uint32_t crown[]{g.sprig(seed.child("birch", 0), {birch, .062f, .046f, .28f, 17, .4f, .85f}), g.sprig(seed.child("birch", 1), {birch, .058f, .043f, .32f, 19, .4f, .85f})};
        InstanceGroup hedge[]{g.shrub(seed.child("hedge"), tight, 560, .08f, g.leafage(true), 2)};
        for (int i = 0; back + .8f + .88f * i < line - .4f; ++i) g.plant(hedge[0], {L - .58f, back + .8f + .88f * i}, .52f, .8f);
        for (int i = 0; L + .8f + .86f * i < R - 6.6f; ++i) g.plant(hedge[0], {L + .8f + .86f * i, back - .54f}, .5f, .7f);
        g.place(hedge);
        M bark = finish(B::DarkPaintedWood, "modern/birch_bark", {.42f, .39f, .34f}, .48f, .8f, D::BarkFissure, 30);
        g.tree(seed.child("birch"), {L - 1.1f, F + 1.6f, 0}, {6.6f, 1.75f, .085f, 3, .24f, 15, 7, 1.5f, bark}, crown);
        g.tree(seed.child("birch", 1), {R + 1.2f, back + 1.4f, 0}, {5.6f, 1.5f, .08f, 3, .24f, 14, 7, 1.45f, bark}, crown);
        g.lawn(32);
    }
    void build() {
        Rect2D house{{L, back}, {R, F}}, lot = Yard::scaled(house, {{L - 2.7f, back - 3}, {R + 2.9f, F + 5.2f}}, p.site_context);
        settle(kit, lot, 3.3f);
        add_foundation_skirt(kit, {{L, back}, {corner, line}}, ground - .12f, .9f, 0, concrete);
        base();
        if (raised) upper();
        cover();
        if (p.site_context > .01f) garden(lot);
        Dressing dressing{.sheltered = true, .eave = soffit, .front = line, .keep_clear = {{{L - .3f, line}, {hall + 2, F + 6}}}, .plain_front = false, .plain_sides = false};
        if (level) {
            dressing.terrace = Rect2D{{(raised ? step : L) + .5f, back + .5f}, {R - .5f, F - .5f}};
            dressing.terrace_z = dressing.parapet_z = top.z(centre.x, 0);
        }
        dress_facade(kit, dressing);
    }
};

bool generate(Seed seed, const AssetParams& in, const EnvState& env, AssetGeometry& asset) {
    asset = {};
    asset.asset_name = "modern_flat_roof_home";
    asset.category = "building.residential";
    stock(asset, B::WeatheredTimber, "modern_cedar", {.205f, .098f, .043f}, .42f, .55f, D::WoodGrain, .12f, 55);
    stock(asset, B::DarkInterior, "modern_membrane", {.36f, .36f, .345f}, .37f, .72f, D::None, 0, 60);
    stock(asset, B::DarkPaintedWood, "modern_charcoal", {.036f, .037f, .04f}, .06f, .48f, D::StuccoTrowel, .03f, 300);
    auto p = StructureParams::from_asset_params(
        in, {.width = 15, .depth = 10, .stories = 2, .eave_height = 6.45f, .roof_pitch_deg = 14, .roof_type = RoofType::Flat, .wing_ratio = .22f, .porch_depth = 1.4f,
             .foundation_height = .22f, .wall_material = "modern_cedar", .roof_material = "modern_membrane", .trim_material = "modern_charcoal", .window_ratio = .3f, .roof_hvac = 1},
        {.width = {11, 28}, .depth = {8, 18}, .stories = {1, 4}, .eave_height = {2.8f, 14}});
    p.wing_ratio = clampf(p.wing_ratio, 0, .4f);
    p.porch_depth = clampf(p.porch_depth, 0, 2.5f);
    p.native_door = 1 - (std::max(p.wing_ratio * p.width + 2, 4.6f) + 1.37f) / p.width;
    StructureKit kit(asset, p, seed, env);
    Modern{kit, in}.build();
    return seal(kit, 1540 * p.width * p.depth);
}
} // namespace

SIERRA_DEFINE_ASSET("modern_flat_roof_home", "building.residential",
                    "Contemporary flat-roof residence with cantilevered cedar volume, board-formed concrete and full-height glazing", generate)
