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

// Slope outline given as (position along the eave, horizontal run).
WallArea outline(Polygon2D q, float pitch) {
    for (auto& v : q) v.y *= std::sqrt(1 + pitch * pitch);
    return {{std::move(q)}, {}};
}
// Round-butted shingles for gables and belts.
void fish_scales(const StructureKit& kit, Frame f, const WallArea& area, Seed key, M mat) {
    if (area.pieces.empty()) return;
    constexpr float exposure = .115f, pitch = .128f, r = pitch / 2;
    Rect2D b = area.bounds();
    f.panel(area, rect_polygon(b), [](Vec2) { return -.003f; }, kit.mat.timber);
    for (int j = 0; b.lo.y + j * exposure < b.hi.y; ++j) {
        Rng rng(key.child("scales", j));
        float y = b.lo.y + j * exposure;
        for (float u = b.lo.x - pitch * rng.uniform(); u < b.hi.x; u += pitch) {
            float tint = rng.range(-.5f, .5f), thick = .015f * rng.range(.72f, 1.12f);
            Polygon2D q;
            for (int k = 0; k <= 6; ++k) q.push_back(Vec2{u + r, y + r} + Vec2{std::cos(kPi * (1 + k / 6.f)), std::sin(kPi * (1 + k / 6.f))} * (r - .002f));
            q.push_back({u + pitch - .002f, y + exposure * 1.6f});
            q.push_back({u + .002f, y + exposure * 1.6f});
            f.panel(area, q, [&](Vec2 p) { return lerpf(thick, .0015f, saturate((p.y - y) / (exposure * 1.1f))); }, mat, tint, kButtEdge);
        }
    }
}

// Queen Anne house, main block 8.4 x 7.4 m, facing +Y. A gabled wing steps toward the street, canted bays stand on
// both flanks, an octagonal turret fills the right front corner and the porch wraps the left one.
struct Victorian {
    StructureKit& kit;
    const AssetParams& in;
    const StructureParams& p = kit.params;
    const Seed seed = kit.seed;
    static constexpr float over = .45f, arm = 1.8f, verge = .4f, apothem = 1.6f, spire = 2.15f, porch_pitch = .27f;
    const float R = p.width / 2, L = -R, F = p.depth / 2, B = -F, ground = p.foundation_height, sill = ground - .1f, deck = ground - .04f;
    const float levels = storeys(p, 3.3f), storey = (p.eave_height - ground - .338f) / levels, glass = p.window_ratio / .18f;
    const int floors = int(levels + .3f);
    const float tall = storey / 3.3f; // scales the porch posts and the entry with the storey
    const RoofSpec roof = covered();
    const RoofSurface top = roof_surface(roof);
    RoofSurface whole = top; // gables included
    const float slope = (roof.ridge_z - roof.eave_z) / p.roof_run(), drip = roof.eave_z - slope * over, head = drip - .18f;
    const bool gabled = slope > .35f;
    const float steep = std::min(1.5f, 1.21f * slope), crest = drip + steep * (arm + verge);
    const float wing = L + 2.6f, step = F + 1.4f, west = B + 3.1f, east = B + 2.8f, bay = .8f;
    const Vec3 turret{R - .5f, F - .3f, 0};
    const float drum = drip + 1.05f, door = (R - 1.98f + wing + arm) / 2;
    // The porch runs from the turret to the left flank and stops at the bay.
    const float reach = p.porch_depth, PL = L - reach - .1f, PR = R - 1.3f, PF = step + reach, PB = F - 2.53f;
    const float porch_eave = deck + 2.84f * tall, plate = deck + 2.81f * tall;
    const Frame shell_frame = kit.group("Walls", kit.parts.wall);
    const Covering siding = covering(p, "wall_material", p.wall_material, Covering::Lap);
    const M white = kit.mat.trim, lead = kit.mat.flashing;
    const M scales = paint(kit, "victorian/scales", dyed(in, "gable", {.33f, .335f, .235f}), .42f, .6f);
    const M accent = paint(kit, "victorian/oxblood", dyed(in, "accent", {.115f, .022f, .022f}), .24f, .46f);
    const M oak = paint(kit, "victorian/oak", dyed(in, "door", {.115f, .05f, .022f}), .32f, .4f);
    const M iron = paint(kit, "victorian/black_iron", {.022f, .021f, .02f}, .04f, .42f);
    const M sky = paint(kit, "victorian/porch_ceiling", {.33f, .45f, .46f}, .5f, .6f);
    const M stone = kit.materials.finish(BuiltinMaterial::SierraGranite, "victorian/sandstone", {.34f, .27f, .19f}, .4f, .85f);
    const M decking = kit.materials.finish(BuiltinMaterial::WeatheredTimber, "victorian/deck_grey", {.17f, .165f, .155f}, .25f, .62f);

    RoofSpec covered() const {
        auto r = RoofSpec::from(p);
        r.covering = covering(p, "roof_material", p.roof_material, Covering::Slate);
        r.overhang = r.rake = over;
        r.fascia = .15f;
        return r;
    }
    // --- Walls
    struct Light {
        int level;
        float u, w;
        WindowCover cover = WindowCover::Curtain;
        float room = 1.1f;
    };
    // Oxblood sash in a white surround.
    void surround(Frame f, float w, float h, float casing) const {
        auto t = f.as(kit.parts.trim);
        for (float s : {-1.f, 1.f}) t.box({s * (w + casing) / 2, h / 2, .024f}, {casing, h, .05f}, white, .004f);
        t.box({0, h + .06f, .026f}, {w + 2 * casing + .02f, .13f, .056f}, white, .004f);
        t.box({0, h + .14f, .05f}, {w + 2 * casing + .1f, .035f, .11f}, white, .008f);
        t.box({0, -.02f, .045f}, {w + 2 * casing + .06f, .05f, .12f}, white, .008f);
        t.box({0, -.1f, .02f}, {w + 2 * casing, .11f, .04f}, white, .003f);
    }
    WindowSpec sash(float w, float h, WindowCover cover, float room) const {
        return {.width = w, .height = h, .columns = 2, .rows = 1, .casing = .004f, .header = Header::None, .cover = cover, .room = room, .frame = accent};
    }
    // Walls run left to right as seen from outside. Trim bands are continuous.
    void wall(Vec2 a, Vec2 b, const char* tag, std::initializer_list<Light> lights, std::vector<Opening> o = {}, float widen = 0) {
        Vec3 d{b.x - a.x, b.y - a.y, 0};
        float len = length(d), h = len / 2;
        auto f = shell_frame.facing({(a.x + b.x) / 2, (a.y + b.y) / 2, 0}, cross(d / len, Z));
        bool portal = !o.empty();
        auto put = [&](Light l, float u) {
            for (int k = l.level; k < (l.level ? floors : 1); ++k) {
                auto s = sash(std::max(.45f, l.w * std::min(glass, 1.15f)), std::min(k ? 1.68f : 1.98f, storey - (k ? 1.42f : 1.12f)), l.cover, l.room);
                o.push_back(window_opening(u, ground + k * storey + (k ? .76f : .68f), s));
            }
        };
        if (glass > .05f)
            for (auto& l : lights) {
                put(l, l.u);
                for (float u = widen; widen > 0 && u + .7f < h; u += widen)
                    for (float s : {-1.f, 1.f}) {
                        put(l, l.u + s * u);
                        if (portal) put({0, 0, l.w}, l.u + s * u);
                    }
            }
        Seed key = seed.child(tag);
        auto area = WallArea::rectangle({{-h, sill}, {h, head}});
        o = arrange_openings(kit, f, area, std::move(o));
        add_wall(kit, f, key, area, {.material = kit.mat.wall, .covering = siding, .corner_board = .11f}, o);
        for (auto& e : o)
            if (e.kind == Opening::Kind::Window) surround(f.offset(e.rect.center().x, e.rect.lo.y, 0), e.window.width, e.window.height, .12f);
        bands(f, len, head, true);
        plinth(f, len, key);
    }
    void bands(Frame f, float len, float cornice, bool brackets) {
        auto t = f.as(kit.parts.trim);
        for (int k = 1; k < floors; ++k) {
            float z = ground + k * storey - .14f;
            t.box({0, z, .025f}, {len + .05f, .2f, .055f}, white, .004f);
            t.box({0, z + .115f, .05f}, {len + .1f, .035f, .11f}, accent, .006f);
        }
        if (!brackets) return;
        t.box({0, cornice - .16f, .025f}, {len + .05f, .32f, .055f}, white, .004f);
        t.box({0, cornice - .335f, .045f}, {len + .08f, .035f, .09f}, accent, .006f);
        for (float u = -len / 2 + .2f; u < len / 2 - .1f; u += .52f) {
            t.box({u, cornice - .1f, .14f}, {.07f, .16f, .24f}, white, .012f);
            t.box({u, cornice - .23f, .09f}, {.07f, .13f, .1f}, white, .02f);
        }
    }
    void plinth(Frame f, float len, Seed key) {
        auto g = f.as(kit.parts.foundation);
        add_masonry(g.offset(0, 0, .03f), WallArea::rectangle({{-len / 2 - .03f, -.08f}, {len / 2 + .03f, sill - .05f}}), key.child("plinth"), kit.mat.brick, kit.mat.mortar);
        g.box({0, -.5f, -.03f}, {len + .04f, .86f, .12f}, kit.mat.concrete);
        g.box({0, sill - .02f, .035f}, {len + .16f, .09f, .14f}, stone, .012f);
    }
    // Canted bay under a square gable, which oversails the corners on brackets.
    void cutaway(float s, float c, const char* tag) {
        std::string name(tag);
        const Light side{0, 0, .66f, WindowCover::Curtain, .5f}, above{1, 0, .66f, WindowCover::Curtain, .5f};
        const Light mid{0, 0, 1.12f, WindowCover::Curtain, .7f}, over_mid{1, 0, 1.12f, WindowCover::Curtain, .7f};
        float x0 = s * R, x1 = s * (R + bay);
        wall({x0, c - s * arm}, {x1, c - s * 1.f}, (name + "_a").c_str(), {side, above});
        wall({x1, c - s * 1.f}, {x1, c + s * 1.f}, (name + "_b").c_str(), {mid, over_mid});
        wall({x1, c + s * 1.f}, {x0, c + s * arm}, (name + "_c").c_str(), {side, above});
        auto t = shell_frame.as(kit.parts.trim);
        t.box({s * (R + .42f), c, head + .02f}, {.84f, 2 * arm + .1f, .04f}, white);
        for (float k : {-1.f, 1.f}) {
            Vec3 tip{x1 - s * .06f, c + k * (arm - .05f), head};
            t.beam(tip - X * (s * .62f) - Z * .72f - Vec3{0, k * .12f, 0}, tip - X * (s * .05f), .06f, .1f, white, X, .012f);
            t.rod(tip - Z * .22f, tip, .012f, accent, 10, 0, 4.5f);
        }
    }
    void shell() {
        float wl = wing - arm, wr = wing + arm, turn = R - 1.98f, flank = east + arm;
        Opening hall{Opening::Kind::Void, Rect2D::at(0, ground, 1.12f, 2.62f * tall)};
        wall({turn, F}, {wr, F}, "entry", {{1, 0, .8f}}, {hall}, 1.75f);
        wall({wr, F}, {wr, step}, "wing_return", {});
        wall({wr, step}, {wl, step}, "wing_front",
             {{0, -.95f, .82f}, {0, 0, .92f}, {0, .95f, .82f}, {1, -.62f, .84f, WindowCover::Blind}, {1, .62f, .84f}});
        wall({wl, step}, {wl, F}, "wing_side", {});
        wall({wl, F}, {L, F}, "notch", {});
        wall({L, F}, {L, west + arm}, "west_front", {{0, 0, .84f}, {1, 0, .84f, WindowCover::Blind}}, {}, 1.75f);
        cutaway(-1, west, "west_bay");
        wall({L, west - arm}, {L, B}, "west_rear", {});
        float k = R / 4.2f;
        constexpr auto blind = WindowCover::Blind;
        wall({L, B}, {R, B}, "rear", {{0, -2.9f * k, .84f, blind}, {0, -.4f * k, .84f, blind}, {1, -2.9f * k, .84f}, {1, 0, .84f, blind}, {1, 2.9f * k, .84f}},
             {door_opening(2.5f * k, ground, {.width = .96f, .height = std::min(2.3f, storey - .5f), .leaf = DoorLeaf::Glazed, .casing = .13f, .material = accent})});
        wall({R, B}, {R, east - arm}, "east_rear", {});
        cutaway(1, east, "east_bay");
        if (turret.y - 1.48f - flank > .2f) {
            if (turret.y - 1.48f - flank > 1.6f) wall({R, flank}, {R, turret.y - 1.48f}, "east_front", {{0, 0, .84f}, {1, 0, .84f}});
            else wall({R, flank}, {R, turret.y - 1.48f}, "east_front", {});
        }
        // Attic ends of roofs that rise above the eaves on a wall plane.
        for (auto side : kWallSides) {
            auto area = roof_wall_area(roof, side, head - .01f);
            if (!area.pieces.empty() && area.bounds().hi.y > roof.eave_z + .4f) fish_scales(kit, wall_frame(shell_frame, roof, side), area, seed.child("attic", int(side)), scales);
        }
        entry(shell_frame.facing({door, F, ground}, Y).local(Mat4::scale({1, tall, 1})));
        auto back = kit.group("Back steps", kit.parts.stairs);
        int n = std::max(2, int(std::lround(ground / .2f)));
        for (int i = 0; i < n; ++i)
            slabs(kit, back, {{2.5f * k - .8f, B - 1.05f - .3f * i}, {2.5f * k + .8f, B - (i ? .75f + .3f * i : 0)}}, 1, 1, (ground - .1f) * (1 - float(i) / n), seed.child("back step", i));
    }
    void entry(Frame f) {
        auto t = f.as(kit.parts.trim);
        for (float s : {-1.f, 1.f}) {
            t.box({s * .62f, 1.31f, .03f}, {.15f, 2.62f, .07f}, white, .006f);
            t.box({s * .55f, 1.31f, -.07f}, {.03f, 2.62f, .2f}, white);
        }
        t.box({0, 2.72f, .035f}, {1.5f, .2f, .08f}, white, .006f);
        t.box({0, 2.84f, .07f}, {1.62f, .045f, .16f}, accent, .01f);
        t.box({0, 2.16f, -.05f}, {1.08f, .07f, .12f}, white, .004f);
        add_door_assembly(kit, f, seed.child("door"), {.width = 1.08f, .height = 2.14f, .leaf = DoorLeaf::Glazed, .casing = 0, .header = Header::None, .material = oak});
        add_recessed_window(kit, f.offset(0, 2.19f, 0), seed.child("transom"),
                            {.width = 1.08f, .height = .42f, .sash = Sash::Fixed, .columns = 1, .rows = 1, .casing = .004f, .header = Header::None, .cover = WindowCover::None, .frame = accent});
        lantern(kit, f.offset(-.86f, 1.7f, .02f), iron);
    }
    void slates(Frame f, const WallArea& area, Seed key) {
        if (p.has("roof_material")) return add_cladding(kit, f, area, key, roof.covering, kit.mat.roof);
        add_courses(f, area, key, {.exposure = .15f, .narrow = .11f, .wide = .19f, .thickness = .0085f, .drop = .003f, .tone = .8f, .gap = .0022f, .cant = .008f},
                    kit.mat.roof, kit.mat.dark);
    }
    void tower() {
        auto site = kit.group("Turret", kit.parts.wall);
        auto r = kit.group("Turret roof", kit.parts.roof);
        const float k = std::tan(kPi / 8), half = apothem * k, frieze = drum - 1.39f;
        const float eave = apothem + .42f, foot = eave - .4f, neck = drum + .42f;
        for (int i = 0; i < 8; ++i) {
            float a = i * kPi / 4;
            Vec3 out = radial(a);
            auto f = site.facing(turret + out * apothem, out);
            auto t = f.as(kit.parts.trim);
            Seed key = seed.child("turret", i);
            bool exposed = i <= 3 || i == 7;
            fish_scales(kit, f, WallArea::rectangle({{-half, exposed ? frieze : drip + .2f}, {half, drum - .1f}}), key.child("frieze"), scales);
            t.box({0, drum - .2f, .03f}, {2 * half + .06f, .22f, .07f}, white, .005f);
            for (float u : {-.45f, -.15f, .15f, .45f}) t.box({u, drum - .2f, .16f}, {.065f, .2f, .26f}, white, .014f);
            if (exposed) {
                std::vector<Opening> o;
                for (int n = 0; glass > .05f && n < floors; ++n)
                    o.push_back(window_opening(0, ground + n * storey + (n ? .86f : .68f), sash(.8f, std::min(n ? 1.58f : 1.98f, storey - (n ? 1.52f : 1.12f)), (n + i) % 2 ? WindowCover::Blind : WindowCover::Curtain, .6f)));
                add_wall(kit, f, key, WallArea::rectangle({{-half, sill}, {half, frieze}}), {.material = kit.mat.wall, .covering = siding}, o);
                for (auto& e : o) surround(f.offset(0, e.rect.lo.y, 0), e.window.width, e.window.height, .095f);
                for (float u : {-half, half}) t.box({u, (sill + frieze) / 2, .005f}, {.13f, frieze - sill, .05f}, white, .004f);
                t.box({0, frieze + .02f, .03f}, {2 * half + .06f, .14f, .07f}, white, .005f);
                t.box({0, frieze + .105f, .055f}, {2 * half + .1f, .035f, .12f}, accent, .006f);
                for (int n = 1; n < floors; ++n) {
                    // Scalloped belt between the storeys.
                    float z = ground + n * storey;
                    f.box({0, z + .2f, .008f}, {2 * half, .72f, .02f}, kit.mat.timber);
                    fish_scales(kit, f.offset(0, 0, .022f), WallArea::rectangle({{-half, z - .14f}, {half, z + .54f}}), key.child("belt", n), scales);
                    t.box({0, z - .18f, .03f}, {2 * half + .06f, .16f, .075f}, white, .005f);
                    t.box({0, z + .6f, .035f}, {2 * half + .08f, .1f, .085f}, white, .006f);
                }
                plinth(f, 2 * half, key);
            }
            // The spire flares over a short, shallower skirt.
            slates(r.slope(turret + out * eave + Z * drum, out, 1.05f), outline({{-eave * k, 0}, {eave * k, 0}, {(eave - .42f) * k, .42f}, {-(eave - .42f) * k, .42f}}, 1.05f), key.child("skirt"));
            slates(r.slope(turret + out * foot + Z * neck, out, spire), outline({{-foot * k, 0}, {foot * k, 0}, {0, foot}}, spire), key.child("cone"));
            Vec3 corner = radial(a + kPi / 8) / std::cos(kPi / 8);
            r.rod(turret + corner * eave + Z * (drum + .01f), turret + corner * (eave - .42f) + Z * (drum + .45f), .03f, lead, 8);
            r.rod(turret + corner * foot + Z * neck, turret + Z * (neck + foot * spire), .03f, lead, 8);
            auto e = r.facing(turret + out * eave + Z * drum, out).as(kit.parts.trim);
            e.box({0, -.077f, -.014f}, {2 * eave * k + .01f, .13f, .028f}, white, .003f);
            e.box({0, -.118f, -.23f}, {2 * eave * k, .014f, .42f}, white);
            e.box({0, -.05f, .05f}, {2 * eave * k + .04f, .075f, .1f}, white, .02f);
        }
        constexpr Vec2 finial[]{{.13f, -.2f}, {.1f, 0}, {.05f, .1f}, {.045f, .22f}, {.1f, .28f}, {.13f, .37f}, {.1f, .46f}, {.035f, .52f}, {.028f, .7f}, {.012f, 1.05f}, {0, 1.15f}};
        r.local(at(turret + Z * (neck + foot * spire))).lathe(finial, lead, 16);
    }
    // --- Roofs
    // Cross gable over a wing. Its ridge runs along `out`, from inside the main roof to the face.
    void gable(Mesh& main, Vec3 out, float lateral, float wall_line, float face, const char* tag) {
        float back = wall_line - (gabled ? (crest - roof.eave_z) / slope + .3f : 0);
        Vec3 along = cross(Z, out);
        RoofSpec s{.type = gabled ? RoofType::Gable : RoofType::Flat, .width = face - back, .depth = 2 * arm,
                   .eave_z = gabled ? drip + steep * verge : roof.eave_z, .ridge_z = gabled ? crest : roof.eave_z};
        s.overhang = s.rake = verge;
        s.fascia = .15f;
        s.gutter = Gutter::None;
        s.covering = roof.covering;
        auto own = kit.group("Cross gable", kit.parts.roof);
        auto g = own.local(at(out * ((face + back) / 2) + along * lateral) * Mat4::rotation_z(std::atan2(out.y, out.x)));
        Seed key = seed.child(tag);
        auto gable_top = add_roof_envelope(kit, g, s, key.child("roof"));
        Vec3 near = out * back + along * (lateral - arm - verge), away = out * (face + verge) + along * (lateral + arm + verge);
        whole = merged(whole, g.xf, gable_top, {{std::min(near.x, away.x), std::min(near.y, away.y)}, {std::max(near.x, away.x), std::max(near.y, away.y)}});

        // Each roof gives way under the other. At the eaves the main soffit fills the inside corners.
        const float far = 60, low = drip - .12f;
        auto strip = [&](float width, float from, float to, float z0, float z1) {
            float c = dot(along, along * lateral);
            Vec3 o = out, n = along;
            return Solid{{-o.x, -o.y, 0, -from}, {o.x, o.y, 0, to}, {-n.x, -n.y, 0, width - c}, {n.x, n.y, 0, width + c}, {0, 0, -1, -z0}, {0, 0, 1, z1}};
        };
        carve(main, under_roof(g, roof_surface(s), [](Vec3) { return 0.f; }) + strip(arm + verge, wall_line, far, low, far));
        carve(main, strip(arm, wall_line, far, -far, low));
        carve(own.mesh, under_roof(own, top, [](Vec3) { return -.02f; }) + block({L - over, B - over, low}, {R + over, F + over, far}));
        carve(own.mesh, strip(far, -far, wall_line + over, -far, low));
        if (!gabled) return;

        auto f = wall_frame(kit.group("Gable front", kit.parts.wall).local(at(out * ((face + back) / 2) + along * lateral) * Mat4::rotation_z(std::atan2(out.y, out.x))), s, WallSide::Right);
        auto area = roof_wall_area(s, WallSide::Right, head + .02f);
        float w = .72f, h = 1.18f, z = drip + .32f;
        if (glass > .05f && crest - z > h + 1.4f) {
            area.holes.push_back(Rect2D::at(0, z, w, h));
            add_recessed_window(kit, f.offset(0, z, 0), key.child("window"), sash(w, h, WindowCover::None, .5f));
            surround(f.offset(0, z, 0), w, h, .1f);
        }
        fish_scales(kit, f, area, key, scales);
        auto t = f.as(kit.parts.trim);
        t.box({0, head + .06f, .04f}, {2 * arm + .1f, .16f, .09f}, white, .006f);
        t.box({0, head + .155f, .07f}, {2 * arm + .16f, .035f, .16f}, accent, .008f);
        // Barge boards, and a sunburst of stick work at the peak.
        for (float k : {-1.f, 1.f}) {
            Vec3 n = normalize(Vec3{k * steep, 1, 0});
            t.box({k * (arm + verge / 2), drip - .08f, verge / 2}, {verge, .14f, verge}, white, .004f);
            t.beam(Vec3{k * (arm + verge), drip, verge + .02f} - n * .125f, Vec3{0, crest, verge + .02f} - n * .125f, .04f, .24f, white, n, .004f);
        }
        auto q = t.offset(0, 0, verge - .05f);
        float y = crest - 1.12f, span = 1.12f / steep - .1f;
        q.box({0, y, 0}, {2 * span, .1f, .06f}, accent, .006f);
        q.box({0, crest - .75f, .01f}, {.1f, 1.3f, .08f}, accent, .01f);
        q.rod({0, crest - 1.5f, .01f}, {0, crest - 1.38f, .01f}, .012f, accent, 10, 0, 5);
        for (int i = 1; i < 6; ++i)
            for (float k : {-1.f, 1.f}) {
                float u = std::sin(i * .235f), v = std::cos(i * .235f), len = std::min(.92f, .93f / (steep * u + v));
                q.beam({k * u * .1f, y + .06f + v * .1f, 0}, {k * u * len, y + .06f + v * len, 0}, .022f, .035f, white);
            }
        constexpr Vec2 spike[]{{.05f, -.1f}, {.045f, .05f}, {.02f, .12f}, {.055f, .2f}, {.02f, .28f}, {.012f, .5f}, {0, .56f}};
        own.local(at(out * (face + verge - .06f) + along * lateral + Z * crest)).lathe(spike, lead, 10);
        // Lead valleys.
        float run = (crest - drip) / slope;
        for (float k : {-1.f, 1.f})
            own.beam(out * (wall_line + over) + along * (lateral + k * (arm + verge)) + Z * (drip + .02f), out * (wall_line + over - run) + along * lateral + Z * (crest + .02f), .2f, .012f, lead);
    }
    void cover(bool stack) {
        auto f = kit.group("Roof", kit.parts.roof);
        add_roof_envelope(kit, f, roof, seed.child("roof"));
        // Leaders run down the rear corners only. The turret stands clear of the eaves.
        carve(f.mesh, block({-60, 0, -1}, {60, 60, drip - .17f}));
        Solid drum_space = block({-60, -60, -1}, {60, 60, drip + .02f});
        for (int i = 0; i < 8; ++i) {
            Vec3 n = radial(i * kPi / 4);
            drum_space.push_back({n.x, n.y, 0, dot(n, turret) + apothem});
        }
        carve(f.mesh, drum_space);
        gable(f.mesh, Y, -wing, F, step, "front_gable");
        gable(f.mesh, X, east, R, R + bay, "east_gable");
        gable(f.mesh, X * -1.f, -west, R, R + bay, "west_gable");

        auto r = kit.group("Roof fittings", kit.parts.chimney);
        auto z = [&](float u, float v) { return Vec3{u, v, top.z(u, v)}; };
        if (p.roof_type == RoofType::Hip && R - F > .2f)
            for (int i = 0, n = std::max(4, int((R - F) / .125f)); i <= n; ++i) {
                // Iron cresting on the ridge.
                Vec3 a = z((R - F) * (2.f * i / n - 1), 0), b = z((R - F) * (2.f * (i + 1) / n - 1), 0);
                r.rod(a, a + Z * (i % 2 ? .22f : .3f), .008f, iron, 6);
                if (i < n) r.beam(a + Z * .14f, b + Z * .16f, .01f, .012f, iron);
            }
        Vec3 shaft = z(.44f * R, B + 1.85f);
        if (stack) add_masonry_chimney(kit, r.local(at(shaft)), seed.child("chimney"), {.92f, .64f}, roof.ridge_z + 1.35f - shaft.z, 2);
        vent(kit, z(-.476f * R, -.676f * F), .4f, .05f, r);
        std::vector<Rect2D> taken{{{turret.x - 2.2f, turret.y - 2.2f}, {R, F}}};
        if (stack) taken.push_back({{shaft.x - .7f, shaft.y - .6f}, {shaft.x + .7f, shaft.y + .6f}});
        scatter_roof_clutter(kit, kit.group("Roof attachments", kit.parts.roof), keep_clear(whole, taken), seed.child("clutter"));
    }
    // --- Porch
    void baluster(Frame f, float h, float r) const {
        constexpr Vec2 shape[]{{.5f, 0}, {.5f, .14f}, {.3f, .17f}, {.55f, .24f}, {1, .36f}, {.62f, .58f}, {.32f, .76f}, {.5f, .84f}, {.5f, 1}};
        std::array<Vec2, std::size(shape)> q;
        for (size_t i = 0; i < q.size(); ++i) q[i] = {shape[i].x * r, shape[i].y * h};
        f.lathe(q, white, 8);
    }
    void post(Frame site, Vec2 q) {
        auto t = site.as(kit.parts.trim).local(at({q.x, q.y, deck}) * Mat4::scale({1, 1, tall}));
        t.box({0, 0, .5f}, {.15f, .15f, 1}, white, .008f);
        t.box({0, 0, .06f}, {.19f, .19f, .12f}, white, .01f);
        t.box({0, 0, 2.5f}, {.15f, .15f, .62f}, white, .008f);
        constexpr Vec2 shaft[]{{.07f, 1}, {.07f, 1.03f}, {.045f, 1.06f}, {.074f, 1.12f}, {.074f, 1.15f}, {.05f, 1.2f}, {.066f, 1.36f},
                               {.07f, 1.5f}, {.058f, 1.8f}, {.045f, 2.02f}, {.07f, 2.07f}, {.07f, 2.1f}, {.045f, 2.14f}, {.07f, 2.2f}};
        t.lathe(shaft, white, 16);
        for (float z : {1.135f, 2.085f}) t.rod({0, 0, z - .012f}, {0, 0, z + .012f}, .078f, accent, 16);
        for (int i = 0; i < 4; ++i) {
            Vec3 out = radial(i * kHalfPi);
            add_masonry(site.as(kit.parts.foundation).facing(Vec3{q.x, q.y, 0} + out * .17f, out), WallArea::rectangle({{-.17f, -.15f}, {.17f, deck - .06f}}),
                        seed.child("pier", uint64_t((q.x + 40) * 100 + (q.y + 40) * 7)).child(i), kit.mat.brick, kit.mat.mortar);
        }
    }
    // Balustrade, spindle frieze and arched brackets between two posts. The stair bay has no balustrade.
    void rail(Frame site, Vec2 from, Vec2 to, InstanceGroup& balusters, InstanceGroup& beads, bool open = false) {
        auto t = site.as(kit.parts.trim);
        Vec3 a{from.x, from.y, deck}, b{to.x, to.y, deck}, d = normalize(b - a), m = (a + b) * .5f;
        float len = length(b - a) - .16f, high = 2.81f * (tall - 1);
        if (len < .15f) return;
        auto bar = [&](float z, float w, float h, M mat) { t.beam(m - d * (len / 2) + Z * z, m + d * (len / 2) + Z * z, w, h, mat, Z, .006f); };
        auto row = [&](InstanceGroup& g, float gap, float z) {
            for (int i = 0, n = std::max(1, int(len / gap)); i < n; ++i) g.add(at(m + d * (len * ((i + .5f) / n - .5f)) + Z * z));
        };
        if (!open) {
            bar(.13f, .07f, .06f, white);
            bar(.87f, .075f, .05f, white);
            bar(.915f, .115f, .035f, accent);
            row(balusters, .125f, .16f);
        }
        bar(2.3f + high, .05f, .045f, accent);
        row(beads, .1f, 2.32f + high);
        float r = std::min(.44f, .45f * len);
        for (float s : {-1.f, 1.f}) {
            Vec3 post = m + d * (s * len / 2) + Z * (2.28f + high), in = d * -s, prev = post - Z * r;
            for (int i = 1; i <= 6; ++i) {
                float g = i * kHalfPi / 6;
                Vec3 q = post + in * (r * (1 - std::cos(g))) - Z * (r * (1 - std::sin(g)));
                t.beam(prev, q, .035f, .045f, white, cross(d, normalize(q - prev)), .004f);
                prev = q;
            }
            t.beam(post - Z * .3f + in * .02f, post + in * std::min(.3f, r) - Z * .02f, .02f, .025f, accent, cross(d, Z));
        }
    }
    void lattice(Frame f, float u0, float u1) {
        if (u1 - u0 < .2f) return;
        auto area = WallArea::rectangle({{u0, -.12f}, {u1, deck - .2f}});
        auto t = f.as(kit.parts.trim);
        for (float c = u0 - 1; c < u1 + 1; c += .115f)
            for (float s : {-1.f, 1.f}) {
                const Vec2 lath[]{{c - .5f * s, -.15f}, {c - .5f * s + .045f, -.15f}, {c + .5f * s + .045f, .85f}, {c + .5f * s, .85f}};
                t.panel(area, lath, [s](Vec2) { return .008f + .008f * s; }, white, 0, kButtEdge | kSideEdges);
            }
        t.box({(u0 + u1) / 2, deck - .14f, .02f}, {u1 - u0, .16f, .04f}, white, .005f);
        f.as(kit.parts.foundation).box({(u0 + u1) / 2, -.1f, -.02f}, {u1 - u0, .1f, .05f}, white, .004f);
    }
    void porch() {
        auto site = kit.group("Porch", kit.parts.foundation);
        auto t = site.as(kit.parts.trim);
        float wl = wing - arm, wr = wing + arm;
        for (int i = 0; PL + .1f * i < PR; ++i) {
            float u = PL + .1f * (i + .5f), from = u < L ? PB + .05f : u > wl && u < wr ? step : F;
            Rng rng(seed.child("floorboard", i));
            float tint = rng.range(-.45f, .45f), z = rng.range(-.0015f, .0015f);
            site.box({u, (from + PF + .04f) / 2, deck - .015f + z}, {.0965f, PF + .04f - from, .03f}, decking, .002f, tint);
        }
        site.box({(PL + PR) / 2, PF - .08f, deck - .13f}, {PR - PL - .1f, .06f, .2f}, white, .004f);

        // Posts from the turret end past the stairs to the corner, then along the flank.
        float py = PF - .14f, px = PL + .14f, end = PR - .14f, back = PB + .17f;
        std::vector<Vec2> along{{end, py}}, around;
        if (end - door > 1.4f) along.push_back({door + 1.03f, py});
        else along[0].x = door + 1.03f;
        size_t stairs = along.size() - 1;
        int n = std::max(1, int(std::lround((door - 1.03f - px) / 1.5f))), m = std::max(1, int(std::lround((py - back) / 1.8f)));
        for (int i = 0; i <= n; ++i) along.push_back({lerpf(door - 1.03f, px, float(i) / n), py});
        for (int i = 1; i <= m; ++i) around.push_back({px, lerpf(py, back, float(i) / m)});
        for (Vec2 q : along) post(site, q);
        for (Vec2 q : around) post(site, q);
        auto turned = [&](const char* name, float h, float r) {
            Prototype q;
            q.name = name;
            baluster({q.meshes.emplace_back(), kit.parts.trim}, h, r);
            return InstanceGroup{kit.asset.add_prototype(std::move(q)), {}, {}};
        };
        auto balusters = turned("Porch baluster", .69f, .026f), beads = turned("Frieze spindle", .24f, .017f);
        for (size_t i = 0; i + 1 < along.size(); ++i) rail(site, along[i], along[i + 1], balusters, beads, i == stairs);
        for (size_t i = 0; i < around.size(); ++i) rail(site, i ? around[i - 1] : along.back(), around[i], balusters, beads);
        rail(site, {L, back}, around.back(), balusters, beads);
        rail(site, along[0], {along[0].x, F + 1.1f}, balusters, beads);
        for (auto* g : {&balusters, &beads}) kit.asset.instances.push_back(std::move(*g));
        auto front = site.facing({0, py + .06f, 0}, Y), side = site.facing({px - .06f, 0, 0}, X * -1.f);
        for (size_t i = 0; i + 1 < along.size(); ++i)
            if (i != stairs) lattice(front, -along[i].x + .18f, -along[i + 1].x - .18f);
        for (size_t i = 0; i < around.size(); ++i) lattice(side, -(i ? around[i - 1].y : py) + .18f, -around[i].y - .18f);

        // Plate and beadboard ceiling.
        float q = plate - .1f, right = along[0].x;
        t.box({(px + right) / 2, py, q}, {right - px + .2f, .16f, .24f}, white, .006f);
        t.box({px, (py + back) / 2, q}, {.16f, py - back + .2f, .24f}, white, .006f);
        t.box({right, (F + 1.1f + py) / 2, q}, {.16f, py - F - 1.1f, .24f}, white, .006f);
        for (Rect2D c : {Rect2D{{PL, step - .1f}, {PR, PF}}, {{wr, F}, {PR, step}}, {{PL, PB}, {L, step}}, {{L, F}, {wl, step}}})
            t.box({c.center().x, c.center().y, plate}, {c.size().x, c.size().y, .02f}, sky);

        // One hipped roof wraps the corner. It is laid out past the house and trimmed to the walls.
        constexpr float lip = .32f, past = 4;
        RoofSpec s{.type = RoofType::Hip, .width = PR + past - PL, .depth = PF - PB + 2, .eave_z = porch_eave + lip * porch_pitch};
        s.ridge_z = s.eave_z + porch_pitch * std::min(s.width, s.depth) / 2;
        s.overhang = lip;
        s.fascia = .15f;
        s.downspouts = false;
        s.covering = roof.covering;
        auto r = kit.group("Porch roof", kit.parts.roof);
        add_roof_envelope(kit, r.offset((PL + PR + past) / 2, (PF + PB - 2) / 2, 0), s, seed.child("porch roof"));
        constexpr float far = 60;
        carve(r.mesh, block({PR, -far, -1}, {far, far, far}));
        carve(r.mesh, block({-far, -far, -1}, {far, PB, far}));
        carve(r.mesh, block({L, -far, -1}, {far, F, far}));
        carve(r.mesh, block({wl, -far, -1}, {wr, step, far}));
        auto z = [&](float x, float y) { return porch_eave + porch_pitch * std::min(x - PL + lip, PF + lip - y) + .012f; };
        for (float gap : {0.f, .03f}) {
            // Closed ends against the canted bay and beside the turret.
            float y = PB + .02f - gap, x = PR - .02f + gap, in = F + 1.2f, ex = PL - lip, ey = PF + lip;
            t.poly({{ex, y, porch_eave - .1f}, {L, y, porch_eave - .1f}, {L, y, z(L, y)}, {ex, y, porch_eave}}, white);
            t.poly({{x, ey, porch_eave - .1f}, {x, in, porch_eave - .1f}, {x, in, z(x, in)}, {x, ey, porch_eave}}, white);
        }
        r.box({wing, step + .04f, z(wing, step) + .04f}, {2 * arm + .1f, .05f, .16f}, lead);
        r.box({(wr + PR) / 2, F + .04f, z(PR, F) + .04f}, {PR - wr, .05f, .16f}, lead);
        r.box({L - .04f, (PB + F) / 2, z(L, PB) + .04f}, {.05f, F - PB, .16f}, lead);
        stair(site);
        for (int i = 0; reach > 1.5f && i < 2; ++i) rocker(site.as(kit.parts.trim).local(at({wing - 2 + 1.5f * i, step + .75f, deck}) * Mat4::rotation_z(.25f - .5f * i)));
    }
    void stair(Frame d) {
        auto t = d.as(kit.parts.trim);
        int n = std::max(2, int(std::ceil(deck / .16f)));
        float rise = deck / n, run = .29f * n;
        for (int i = 0; i < n; ++i) {
            float z = deck - rise * (i + 1), y = PF + .04f + .29f * i;
            d.box({door, y + .15f, z - .015f}, {1.86f, .33f, .035f}, decking, .006f, .1f * (i % 3 - 1));
            d.box({door, y + .02f, z + rise / 2}, {1.8f, .025f, rise}, white);
        }
        for (float s : {-1.f, 1.f}) {
            Vec3 top{door + s * .94f, PF + .02f, deck}, foot{door + s * .94f, PF + run + .07f, 0};
            d.beam(top - Z * .12f, foot - Z * .06f, .05f, .3f, white, Z, .004f);
            t.box(foot + Z * .5f, {.13f, .13f, 1.2f}, white, .008f);
            t.box(foot + Z * 1.12f, {.18f, .18f, .04f}, accent, .01f);
            t.beam(top + Z * .9f, foot + Z * .98f, .1f, .05f, accent, Z, .008f);
            t.beam(top + Z * .2f, foot + Z * .24f, .06f, .05f, white, Z, .006f);
            for (int i = 1; i <= 2 * n; ++i) baluster(t.local(at(lerp(top, foot, i / (2.f * n + 1)) + Z * .22f)), .7f, .026f);
        }
    }
    void rocker(Frame c) {
        for (float s : {-.27f, .27f}) {
            Vec3 prev{s, -.42f, .07f};
            for (int j = 1; j <= 6; ++j) {
                float v = -.42f + .14f * j;
                Vec3 q{s, v, .012f + .33f * v * v};
                c.beam(prev, q, .025f, .035f, white);
                prev = q;
            }
            for (float v : {-.24f, .22f}) c.rod({s, v, .03f}, {s, v, .62f}, .016f, white, 8);
            c.box({s, 0, .63f}, {.07f, .56f, .022f}, white, .006f);
            c.rod({s * .85f, -.24f, .4f}, {s * .8f, -.42f, 1.12f}, .017f, white, 8, 0, .82f);
        }
        c.box({0, 0, .41f}, {.52f, .48f, .03f}, white, .008f);
        for (int j = -3; j <= 3; ++j) c.rod({j * .06f, -.24f, .42f}, {j * .058f, -.4f, 1.05f}, .009f, white, 6);
        c.box({0, -.415f, 1.09f}, {.5f, .03f, .11f}, white, .01f);
    }
    // Stone steps up to the front door of a house without a porch.
    void steps() {
        auto f = kit.group("Entry steps", kit.parts.stairs);
        for (int i = 0, n = std::max(2, int(std::ceil(ground / .19f))); i < n; ++i)
            f.box({door, F + .55f + .15f * i, ground * (1 - float(i) / n) / 2 - .1f}, {1.7f + .02f * i, 1.1f + .3f * i, ground * (1 - float(i) / n) + .16f}, stone, .012f);
    }
    // --- Yard
    void garden(const Rect2D& lot) {
        Yard g{kit, lot};
        bool wrapped = reach > 0;
        float pl = wrapped ? PL : L, pf = wrapped ? PF : step, foot = wrapped ? PF + .29f * std::ceil(deck / .16f) : F + 2.4f, k = R / 4.2f;
        g.bare = {{{L, B}, {R, F}}, {{pl, PB}, {PR, pf + .1f}}, {{door - 1.2f, F}, {door + 1.2f, foot + 1}}, {{L - bay, west - arm}, {L, F}},
                  {{R, east - arm}, {R + 1.1f, F + 1.3f}}, {{2.5f * k - .8f, B - 2}, {2.5f * k + .8f, B}}};
        add_feathered_apron(kit, {{L, B}, {R, F}}, {.margin = .8f, .cell = .12f, .grass = 0});
        g.pave({{door - 1.19f, foot}, {door + 1.19f, foot + .9f}}, 1, 1, .055f, seed.child("landing"));
        g.pave({{door - .64f, foot + .9f}, {door + .64f, foot + 2.65f}}, 1, 1, .05f, seed.child("walk"));
        uint32_t bark = g.scraps(seed.child("bark"), mat_id(BuiltinMaterial::PonderosaBarkFissure), {.06f, .022f, .011f}, 34);
        M mulch = g.look("forest_duff", {.05f, .033f, .023f}, .13f, .96f);
        const Rect2D beds[]{{{pl - .6f, pf + .04f}, {door - 1.07f, pf + 1.15f}}, {{pl - 1.1f, PB}, {pl - .04f, pf + 1.1f}},
                            {{PR + .1f, F + 1.35f}, {R + 1.8f, F + 2.5f}}, {{R + 1.15f, F - 2}, {R + 2.3f, F + 2.5f}},
                            {{R + .9f, B + .6f}, {R + 1.9f, F - 2.05f}}, {{L + .2f, B - 1}, {2.5f * k - 1, B - .05f}}};
        for (size_t i = 0; i < std::size(beds); ++i) g.bed(beds[i], seed.child("bed", i), mulch, bark);
        M box = g.leaf({.026f, .054f, .016f}, .46f, .3f), broad = g.leaf({.04f, .084f, .025f}, .5f), lilac = g.leaf({.036f, .074f, .024f}, .5f);
        M linden = g.leaf(g.autumn({.038f, .078f, .02f}, {.32f, .2f, .03f}), .5f), cream = g.look("stucco_white", {.5f, .47f, .4f}, .64f, .8f);
        float bloom = kit.env.season > .4f && kit.env.season < .72f ? 1.f : 0, live = g.leafage(false);
        const uint32_t tight[]{g.sprig(seed.child("box", 0), {box, .032f, .017f, .11f, 28, .1f, .85f}),
                               g.sprig(seed.child("box", 1), {box, .03f, .017f, .12f, 30, .1f, .85f})};
        const uint32_t mop[]{g.sprig(seed.child("mop", 0), {broad, .115f, .078f, .17f, 9, .35f, .95f, cream, bloom}),
                             g.sprig(seed.child("mop", 1), {broad, .115f, .08f, .19f, 10, .35f, .95f}),
                             g.sprig(seed.child("mop", 2), {broad, .11f, .075f, .16f, 10, .35f, .95f}),
                             g.sprig(seed.child("mop", 3), {broad, .11f, .075f, .18f, 10, .35f, .95f})};
        const uint32_t high[]{g.sprig(seed.child("lilac", 0), {lilac, .075f, .048f, .2f, 14, .25f, .85f}),
                              g.sprig(seed.child("lilac", 1), {lilac, .07f, .046f, .22f, 15, .25f, .85f})};
        const uint32_t crown[]{g.sprig(seed.child("linden", 0), {linden, .085f, .07f, .3f, 14, .35f, .9f}),
                               g.sprig(seed.child("linden", 1), {linden, .08f, .066f, .34f, 16, .35f, .9f})};
        InstanceGroup s[]{g.shrub(seed.child("shrub", 0), tight, 560, .08f, g.leafage(true), 2), g.shrub(seed.child("shrub", 1), mop, 180, .26f, live, 1.55f),
                          g.shrub(seed.child("shrub", 2), mop, 180, .32f, live, 1.5f), g.shrub(seed.child("shrub", 3), high, 380, .3f, live, 1.5f)};
        for (int i = 0; pl + .2f + 1.12f * i < door - 1.5f; ++i) g.plant(s[i % 3], {pl + .2f + 1.12f * i, pf + .62f}, .5f, .7f);
        for (int i = 0; PB + .53f + 1.08f * i < pf + .5f; ++i) g.plant(s[i % 3 == 1 ? 0 : 1 + i % 2], {pl - .58f, PB + .53f + 1.08f * i}, .5f, .74f);
        for (int i = 0; i < 4; ++i) {
            g.plant(s[i % 2 ? 0 : 1], {R - .78f + .72f * i, F + 1.92f}, .42f, .66f);
            g.plant(s[i % 2 ? 2 : 0], {R + 1.72f, F + 1.2f - .95f * i}, .5f, .74f);
            g.plant(s[i == 3 ? 3 : i], {R + 1.46f, F - 2.7f - 1.15f * i}, i == 3 ? .7f : .48f, i == 3 ? 1.9f : .7f);
            g.plant(s[i % 2 ? 3 : 0], {L + .8f + 1.3f * k * i, B - .52f}, .55f, i % 2 ? 1.6f : .75f);
        }
        g.place(s);
        g.tree(seed.child("linden"), {L - 3, B + .2f, 0}, {8.2f, 2.3f, .13f, 1, .24f, 26, 10, 1.6f, kit.mat.timber}, crown);
        g.lawn(32);
    }
    void build(bool stack) {
        float pl = reach > 0 ? PL : L - bay, pf = reach > 0 ? PF : step;
        Rect2D house{{std::min(pl, L - bay), B}, {R + 1.1f, pf}}, lot = Yard::scaled(house, {{pl - 2.2f, B - 2.8f}, {R + 3.3f, pf + 4.1f}}, p.site_context);
        settle(kit, lot, 4.6f);
        recolor(kit, kit.mat.brick, dyed(in, "brick", {.17f, .066f, .046f}), .22f);
        add_foundation_skirt(kit, {{L, B}, {R, F}}, sill - .06f, .9f, 0);
        shell();
        tower();
        cover(stack);
        if (reach > 0) porch();
        else steps();
        if (p.site_context > .01f) garden(lot);
        dress_facade(kit, {.sheltered = reach > 0, .eave = head, .front = reach > 0 ? PF : step, .keep_clear = {{{pl, B}, {R + 1.2f, pf}}},
                           .plain_front = false, .plain_sides = false});
    }
};

bool generate(Seed seed, const AssetParams& in, const EnvState& env, AssetGeometry& asset) {
    asset = {};
    asset.asset_name = "victorian_gable_house";
    asset.category = "building.residential";
    stock(asset, BuiltinMaterial::DarkPaintedWood, "victorian_sage", {.15f, .205f, .185f}, .26f, .56f, D::StuccoTrowel, .03f, 300);
    stock(asset, BuiltinMaterial::DarkInterior, "victorian_slate", {.055f, .058f, .066f}, .07f, .8f, D::StuccoTrowel, .22f, 120);
    auto p = StructureParams::from_asset_params(
        in, {.width = 8.4f, .depth = 7.4f, .stories = 2, .eave_height = 7.758f, .ridge_height = 12.346f, .roof_type = RoofType::Hip, .porch_depth = 1.8f,
             .foundation_height = .82f, .wall_material = "victorian_sage", .roof_material = "victorian_slate", .roof_chimney = 1},
        {.width = {8, 14}, .depth = {6.8f, 14}, .stories = {2, 4}, .eave_height = {7, 16}});
    // The cross gables and bays need flat facets to die into.
    if (p.roof_type == RoofType::Arched || p.roof_type == RoofType::Conical || p.roof_type == RoofType::Tent) p.roof_type = RoofType::Hip;
    p.porch_depth = p.porch_depth < .3f ? 0 : clampf(p.porch_depth, 1, 3);
    // The kitchen chimney is authored, so the clutter pass must not add another.
    bool stack = Rng(seed.child("chimney?")).chance(p.roof_chimney);
    p.roof_chimney = 0;
    p.native_door = .5f - 1.21f / p.width;
    StructureKit kit(asset, p, seed, env);
    Victorian{kit, in}.build(stack);
    return seal(kit, 2380 * p.width * p.depth);
}
} // namespace

SIERRA_DEFINE_ASSET("victorian_gable_house", "building.residential",
                    "Queen Anne house with an octagonal slate turret, scalloped cross gables and a wrap-around turned-post porch", generate)
