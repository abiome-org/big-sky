#include "sierra/structure_gen.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <vector>

namespace {
using namespace sierra;
using namespace sierra::structgen;
using B = BuiltinMaterial;
using D = MicroDetailType;
constexpr Vec3 X{1, 0, 0}, Y{0, 1, 0}, Z{0, 0, 1};
constexpr std::array<Vec3, 4> kOut{Y, X, -Y, -X}; // indexed by WallSide

Mat4 at(float x, float y, float z) { return Mat4::translation({x, y, z}); }

MaterialId finish(MaterialKit& kit, B base, const char* name, Vec3 rgb, float nir, float rough, D detail, float bump, float scale) {
    auto id = kit.finish(base, name, rgb, nir, rough);
    kit.tune(id, [&](PhysicalMaterial& m) { m.micro_detail = detail, m.bump_strength = bump, m.bump_scale = scale; });
    return id;
}

void repaint(MaterialKit& kit, MaterialId id, Vec3 rgb, float nir) {
    kit.tune(id, [&](PhysicalMaterial& m) { m.reflectance = Spectrum12::from_rgb_and_nir(rgb, nir); });
}

MaterialId leaf(MaterialKit& kit, const char* name, Vec3 rgb, float nir, Vec3 through) {
    auto id = kit.cloth(name, rgb, nir, through, .8f * nir);
    kit.tune(id, [&](PhysicalMaterial& m) {
        m.micro_detail = D::None, m.bump_strength = 0, m.roughness = .6f, m.coat_weight = .08f, m.weathering_tint = rgb * .7f;
    });
    return id;
}

// Two-piece mission tile, instanced over the slopes of a gable, hip or shed RoofSpec.
class MissionTile {
public:
    MissionTile(StructureKit& k, MaterialId bed) : kit(k), mortar(bed) {
        for (bool pan : {false, true}) {
            meshes[pan] = barrel(pan);
            Prototype p;
            p.name = pan ? "Barrel pan" : "Barrel cover";
            p.meshes.push_back(meshes[pan]);
            groups[pan] = kit.repeat(std::move(p));
        }
    }

    static bool covers(RoofType t) { return t == RoofType::Gable || t == RoofType::Hip || t == RoofType::Shed; }

    // Lifted lower lip, kiln variation and lichen for one tile.
    void place(const Mat4& xf, Seed key, bool pan = false) {
        Rng r(key);
        kit.asset.instances[groups[pan]].add(xf, fired(r, xf.transform_point({})));
    }

    void lay(Frame roof, const RoofSpec& s, Seed key) {
        auto plane = roof_surface(s);
        bool hip = s.type == RoofType::Hip, shed = s.type == RoofType::Shed;
        float hx = s.width / 2 + (hip ? s.overhang : s.rake), hy = s.depth / 2 + s.overhang;
        for (auto side : kWallSides) {
            Vec3 out = kOut[int(side)];
            bool end = std::abs(out.x) > .5f;
            if (shed ? side != WallSide::Front : end && !hip) continue;
            Vec3 eave = out * (end ? hx : hy), n = plane.n(eave.x, eave.y);
            eave.z = plane.z(eave.x, eave.y);
            float run = (hip ? std::min(hx, hy) : shed ? 2 * hy : hy) / n.z;
            Frame f = roof.slope(eave, out, std::sqrt(1 - n.z * n.z) / n.z);
            slope(f, end ? hy : hx, run, hip ? n.z : 0, key.child("slope", int(side)));
        }
        if (shed) return;
        float over = hip ? std::abs(hx - hy) : hx;
        Vec3 along = !hip || hx > hy ? X : Y, top = Z * (plane.z(0, 0) + .055f);
        if (hip)
            for (float sx : {-1.f, 1.f})
                for (float sy : {-1.f, 1.f})
                    cap(roof, {sx * (hx - .02f), sy * (hy - .02f), plane.z(hx, 0) + .055f}, top + along * (over * (hx > hy ? sx : sy)),
                        key.child("hip", int(sx + 1) * 2 + int(sy + 1)));
        cap(roof, top - along * (over + (hip ? .12f : .02f)), top + along * (over + (hip ? .12f : .02f)), key.child("ridge"));
    }

private:
    StructureKit& kit;
    MaterialId mortar;
    std::array<Mesh, 2> meshes;
    std::array<size_t, 2> groups{};

    // Half-round clay with a thick lower lip. Pans are the same shape turned over.
    Mesh barrel(bool pan) const {
        constexpr float len = .44f, thick = .015f;
        float r0 = pan ? .098f : .092f, r1 = pan ? .108f : .076f;
        Mesh m;
        auto strip = [&](Vec2 a, Vec2 b, bool outside) { // (radius, length) along both rims
            bool flip = outside == pan;
            geom_ops::append_mesh(m, make_grid(9, 1, kit.mat.roof, kit.parts.roof, [&](float u, float v) {
                float t = kPi * (flip ? u : 1 - u), r = lerpf(a.x, b.x, v), z = r * std::sin(t);
                return Vec3{r * std::cos(t), lerpf(a.y, b.y, v), pan ? r0 - z : z};
            }));
        };
        m.default_material = kit.mat.roof;
        m.default_part = kit.parts.roof;
        if (pan) strip({r0 - thick, 0}, {r1 - thick, len}, false);
        else {
            strip({r0, .004f}, {r1, len}, true);
            strip({r0 - thick, .15f}, {r0 - thick, 0}, true);
        }
        strip({r0 - thick, 0}, {r0, .004f}, true);
        geom_ops::ensure_attrs(m);
        return m;
    }

    InstanceState fired(Rng& r, Vec3 p) const {
        float kiln = r.range(-1, 1), patch = fbm(p * .7f, 3);
        float dark = r.chance(.07f + .12f * kit.wear) ? r.range(.45f, .7f) : 1, pale = r.chance(.1f) ? 1.35f : 1;
        float gain = (1 + .24f * kiln + .35f * patch) * dark * pale;
        InstanceState st;
        st.tint_scale = Vec3{1 + .06f * kiln, 1 - .1f * kiln + .1f * (pale - 1), 1 - .16f * kiln + .5f * (pale - 1)} * gain;
        st.nir_scale = gain;
        st.weathering = kit.wear * saturate(.25f + .7f * patch + r.range(-.1f, .25f));
        st.snow = saturate(2.5f * kit.env.snow_load);
        return st;
    }

    // `taper` narrows a hip slope per metre climbed. Tiles that cross the hip are cut to the line, as a roofer would.
    void slope(Frame f, float half, float run, float taper, Seed key) {
        constexpr float exposure = .345f;
        int cols = int(std::round(2 * half / .236f)), rows = int(std::ceil(run / exposure));
        float pitch = 2 * half / cols, norm = 1 / std::sqrt(1 + taper * taper);
        for (int j = 0; j < rows; ++j)
            for (int i = 0; i <= 2 * cols; ++i) {
                Rng r(key.child("tile", j).child(i));
                bool pan = i % 2;
                float u = -half + i * pitch * .5f + r.range(-.006f, .006f), v = j * exposure - (pan ? .055f : .067f) + r.range(-.013f, .013f);
                float yaw = r.range(-.022f, .022f), roll = r.range(-.05f, .05f), seat = (pan ? .012f : .056f) + r.range(-.003f, .005f);
                float slack = (half - taper * v - std::abs(u)) * norm;
                if (slack < -.13f || v > run - .04f || (!pan && r.chance(.02f * kit.env.wind_damage))) continue;
                Vec3 p = f.xf.transform_point({u, v, 0});
                Mat4 xf = at(u, v, seat + .018f * gradient_noise(p * .9f)) * Mat4::rotation_z(yaw) * Mat4::rotation_y(roll) * Mat4::rotation_x(-.074f);
                auto st = fired(r, p);
                if (taper > 0 && half - taper * (v + .44f) - std::abs(u) < .12f) {
                    Mesh m = clipped(meshes[pan], xf, {u < 0 ? 1.f : -1.f, -taper, 0}, half);
                    if (!m.empty()) f.add(m, clampf((st.tint_scale.x - 1) * 2.4f, -1, 1));
                } else
                    kit.asset.instances[groups[pan]].add(f.xf * xf * Mat4::scale({1, clampf((run - v) / .44f, .12f, 1), 1}), st);
            }
    }

    // The part of a mesh with dot(n, p) + d >= 0.
    static Mesh clipped(const Mesh& m, const Mat4& xf, Vec3 n, float d) {
        Mesh out;
        out.default_material = m.default_material;
        out.default_part = m.default_part;
        for (size_t i = 0; i < m.indices.size(); i += 3) {
            uint32_t base = out.positions.size();
            for (int k = 0; k < 3; ++k) {
                Vec3 p = xf.transform_point(m.positions[m.indices[i + k]]), q = xf.transform_point(m.positions[m.indices[i + (k + 1) % 3]]);
                float s = dot(n, p) + d, t = dot(n, q) + d;
                if (s >= 0) out.positions.push_back(p);
                if ((s < 0) != (t < 0)) out.positions.push_back(lerp(p, q, s / (s - t)));
            }
            for (uint32_t k = base + 2; k < out.positions.size(); ++k) out.indices.insert(out.indices.end(), {base, k - 1, k});
        }
        out.uvs.resize(out.positions.size());
        geom_ops::compute_tangents(out);
        return out;
    }

    // Caps lapped uphill over a rough mortar bed.
    void cap(Frame f, Vec3 lo, Vec3 hi, Seed key) {
        Vec3 v = normalize(hi - lo), n = normalize(Z - v * v.z), u = cross(v, n);
        float len = length(hi - lo);
        int count = std::max(1, int(std::ceil(len / .335f)));
        f.add(make_grid(8, count * 3, mortar, f.part, [&](float x, float y) {
            float a = kPi * (1.06f - 1.12f * x), r = .118f + .016f * gradient_noise(kit.phase + Vec3{x * 5, y * len * 7, 0});
            return lo + v * (y * len) + u * (r * std::cos(a)) + n * (r * std::sin(a) - .03f);
        }));
        for (int i = 0; i < count; ++i) {
            Rng r(key.child("cap", i));
            Vec3 p = lo + v * (len * i / count - .02f) + n * r.range(-.002f, .008f);
            float yaw = r.range(-.03f, .03f);
            place(f.xf * Mat4::from_basis(u, v, n, p) * Mat4::rotation_z(yaw) * Mat4::rotation_x(-.055f) * Mat4::scale({1.32f, 1.02f, 1.21f}),
                  key.child("cap tone", i));
        }
    }
};

struct Farmhouse {
    StructureKit& kit;
    bool rubble_walls, tiled, chimney;
    const StructureParams& p = kit.params;
    MaterialKit& m = kit.materials;

    MaterialId limestone(const char* name, Vec3 rgb) {
        return finish(m, B::CastConcrete, name, apply_tint(rgb, p.wall_tint), .06f + 1.05f * rgb.x, .88f, D::BrickMasonry, .2f, 24);
    }
    MaterialId buff = rubble_walls ? kit.mat.wall : limestone("buff_limestone_trim", {.345f, .275f, .178f});
    MaterialId grey = limestone("grey_limestone", {.265f, .245f, .20f}), honey = limestone("honey_limestone", {.36f, .245f, .125f});
    MaterialId ferrous = limestone("ferruginous_limestone", {.235f, .15f, .085f}), dressing = limestone("dressed_limestone", {.40f, .345f, .25f});
    MaterialId mortar = finish(m, B::LimeMortar, "sandy_lime_mortar", {.29f, .235f, .162f}, .37f, .93f, D::LimeMortar, .3f, 60);
    MaterialId faded = kit.mat.door, iron = finish(m, B::DarkPaintedWood, "wrought_iron", {.022f, .021f, .02f}, .035f, .52f, D::RustedMetal, .06f, 60);
    PartId ashlar = kit.asset.register_part("Quoins and dressings", "building.trim");
    PartId louvres = kit.asset.register_part("Louvred shutters", "building.shutter");
    PartId court = kit.asset.register_part("Stone terrace", "ground.paving");
    PartId plants = kit.asset.register_part("Lavender and climbers", "vegetation.shrub");
    MissionTile tiles{kit, mortar};

    // Plan: a two-storey range with a lower annex against its left end.
    float floor = p.foundation_height, storey = (p.eave_height - floor) / p.stories;
    int levels = std::max(1, int(std::lround(p.stories)));
    float hallW = p.wing_ratio * p.width > 1.2f ? p.width / (1 + p.wing_ratio) : p.width, annexW = p.width - hallW;
    Vec2 hallAt{annexW / 2, 0}, annexAt{-hallW / 2, -.05f * p.depth};
    RoofSpec hall = RoofSpec::from(p), annex{};
    Frame walls = kit.group("Rubble facing", kit.parts.wall), dress = kit.group("Dressings", ashlar), joinery = kit.group("Joinery", kit.parts.trim);

    // A squared block whose corners have been knocked slightly out of true.
    void dressed(Frame f, Seed key, Vec3 c, Vec3 size, MaterialId mat, float bevel = .012f, float rough = .008f) {
        Rng r(key);
        Vec3 shift = r.unit_sphere() * 31;
        Mesh b = geom_ops::make_beveled_box(size * .5f, bevel, mat, f.part);
        for (auto& q : b.positions) {
            Vec3 s = (c + q) * 5.3f + shift;
            q += Vec3{gradient_noise(s), gradient_noise(s + X * 7), gradient_noise(s + Y * 9)} * rough;
        }
        geom_ops::compute_normals(b);
        geom_ops::compute_tangents(b);
        f.offset(c.x, c.y, c.z).add(b, r.range(-.75f, .75f));
    }

    // Coursed rubble. Beds meet the sills and heads of openings, and stones fill the runs between them.
    void rubble(Frame f, const WallArea& area, Seed key, float course, float length, float proud = .026f) {
        Rect2D r = area.bounds();
        std::vector<float> keys{r.lo.y, r.hi.y}, beds{r.lo.y};
        for (auto& h : area.holes)
            for (float y : {h.lo.y, h.hi.y})
                if (y > r.lo.y && y < r.hi.y) keys.push_back(y);
        std::sort(keys.begin(), keys.end());
        Rng rng(key);
        for (float k : keys) {
            float gap = k - beds.back(), sum = 0;
            if (gap < .02f) continue;
            std::vector<float> size(std::max(1, int(std::lround(gap / course))));
            for (float& s : size) sum += s = rng.range(.65f, 1.35f);
            for (float s : size) beds.push_back(beds.back() + s * gap / sum);
        }
        for (size_t j = 0; j + 1 < beds.size(); ++j)
            for (auto& run : area.cut(rect_polygon({{r.lo.x, beds[j]}, {r.hi.x, beds[j + 1]}}))) {
                Rect2D span = WallArea{{run}, {}}.bounds();
                float len = span.size().x, scale = clampf((beds[j + 1] - beds[j]) / course, .75f, 1.3f), sum = 0, x = span.lo.x;
                if (len < .04f) continue;
                std::vector<float> size;
                do size.push_back(length * scale * rng.range(.5f, 1.55f)), sum += size.back();
                while (sum < len - .12f);
                for (float w : size) {
                    w *= len / sum;
                    stone(f, area, key.child("stone", j).child(uint64_t((x + 50) * 1000)), {{x, beds[j]}, {x + w, beds[j + 1]}}, proud);
                    x += w;
                }
            }
    }

    // One pillowed face, trimmed to the rake of a gable.
    void stone(Frame f, const WallArea& area, Seed key, Rect2D cell, float proud) {
        auto limit = [&](float x) {
            float top = 1e3f;
            for (size_t i = 0; i < area.pieces[0].size(); ++i) {
                Vec2 a = area.pieces[0][i], b = area.pieces[0][(i + 1) % area.pieces[0].size()];
                if (a.x - b.x > .01f) top = std::min(top, lerpf(a.y, b.y, (x - a.x) / (b.x - a.x)));
            }
            return top;
        };
        Rng r(key);
        Vec2 c = cell.center(), size = cell.size() - Vec2(.013f);
        if (limit(c.x) < cell.lo.y + .05f) return;
        const MaterialId mats[]{buff, buff, grey, honey, grey, buff, ferrous};
        MaterialId mat = mats[r.range_int(0, 6)];
        float skew = r.range(-.012f, .012f), face = proud * r.range(.55f, 1.35f), tip = r.range(-.012f, .012f), tint = r.range(-.85f, .85f);
        Vec3 shift = r.unit_sphere() * 23;
        constexpr std::array<float, 6> grid{-1, -.87f, -.4f, .4f, .87f, 1};
        f.add(make_grid(5, 5, mat, f.part, [&](float u, float v, SurfaceAttrs& a) {
            float s = grid[size_t(u * 5 + .5f)], t = grid[size_t(v * 5 + .5f)];
            bool corner = std::abs(s * t) == 1, rim = std::max(std::abs(s), std::abs(t)) == 1;
            Vec3 q{c.x + s * size.x * (corner ? .485f : .5f), c.y + t * size.y * (corner ? .47f : .5f) + skew * s, 0};
            Vec3 n = q * 7 + shift;
            q.x += .011f * gradient_noise(n);
            q.y = std::min(q.y + .01f * gradient_noise(n + Y * 5), limit(q.x) - .008f);
            q.z = rim ? -.03f : face + tip * t + .019f * gradient_noise(q * 6 + shift) + .009f * gradient_noise(q * 21 + shift);
            a.wear = kit.wear * saturate(.18f + .5f * gradient_noise(q * 1.1f + shift));
            return q;
        }), tint);
    }

    // `wall` is the elevation less its openings. `area` also leaves out the dressed stone.
    void facing(Frame f, const WallArea& wall, const WallArea& area, Seed key, float course, float length) {
        if (!rubble_walls) return add_cladding(kit, f, wall, key, covering_of(p.wall_material), kit.mat.wall);
        f.panel(wall, rect_polygon(wall.bounds()), [](Vec2) { return -.004f; }, mortar);
        rubble(f, area, key, course, length);
    }

    std::vector<float> bays(float ratio, float length, Vec2 size) const {
        int n = std::clamp(int(std::lround(ratio * length * storey / (size.x * size.y))), ratio > 0 ? 1 : 0, std::max(0, int(length / (2 * size.x + .5f))));
        std::vector<float> x;
        for (int i = 0; i < n; ++i) x.push_back(((i + .5f) / n - .5f) * length);
        return x;
    }

    void range(Frame site, const RoofSpec& s, bool main) {
        for (auto side : kWallSides) {
            bool front = side == WallSide::Front, rear = side == WallSide::Rear, shared = annexW > 0 && side == (main ? WallSide::Left : WallSide::Right);
            if (shared && !main) continue;
            Seed key = kit.seed.child(main ? "hall" : "annex", int(side));
            Frame f = wall_frame(site, s, side), trim = dress.local(f.xf);
            auto area = roof_wall_area(s, side, -.12f);
            float half = area.bounds().size().x / 2;
            std::vector<Rect2D> holes;
            auto open = [&](float x, float y, float w, float h) {
                float inside = 0;
                for (auto& q : area.cut(rect_polygon(Rect2D::at(x, y, w + .3f, h + .27f)))) inside += polygon_area(q);
                if (inside > .99f * (w + .3f) * (h + .27f)) holes.push_back(Rect2D::at(x, y, w, h));
            };
            for (int level = 0; level < (main ? levels : 1); ++level) {
                float sill = floor + level * storey + .84f, h = main ? std::min(level ? 1.3f : 1.45f, storey - 1.2f) : 1.15f;
                if (shared && sill < annex.ridge_z + .4f) continue;
                auto x = bays(p.window_ratio * (front || rear ? 1 : .5f), 2 * half, {.97f, h});
                bool doorway = main && !level && (front || rear);
                if (doorway && x.empty()) x = {0};
                for (size_t i = 0; i < x.size(); ++i)
                    if (doorway && i == x.size() / 2) open(x[i], floor, front ? 1.2f : 1, std::min(front ? 2.35f : 2.2f, storey - .3f));
                    else open(x[i], sill, std::min(.97f, 2 * half - .8f), h);
            }
            if (shared && s.ridge_z > s.eave_z + 1 && p.window_ratio > 0) open(0, s.eave_z - .5f, .7f, .5f); // attic light

            if (kit.shared(f)) holes.clear();
            auto wall = area;
            wall.holes = holes;
            for (size_t i = 0; i < holes.size(); ++i) {
                Vec2 size = holes[i].size();
                bool threshold = holes[i].lo.y < floor + .1f;
                auto o = f.offset(holes[i].center().x, holes[i].lo.y, 0);
                area.holes.push_back({holes[i].lo - Vec2{.17f, threshold ? 0 : .12f}, holes[i].hi + Vec2{.17f, .25f}});
                surround(dress.local(o.xf), key.child("surround", i), size.x, size.y, size.y < .75f ? .2f : .24f, !threshold);
                if (threshold) door(o, key.child("door", i), size.x, size.y);
                else window(o, key.child("window", i), size.x, size.y);
            }
            // Long and short quoins, turned round each corner.
            auto covering = covering_of(p.wall_material);
            if (rubble_walls || covering == Covering::Smooth || covering == Covering::Brick || covering == Covering::Block)
                for (int k = 0; -.12f + (k + 1) * .31f < s.eave_z - .1f; ++k)
                    for (float e : {-1.f, 1.f}) {
                        float w = (k + int(side)) % 2 ? .5f : .27f, y = -.12f + k * .31f;
                        dressed(trim, key.child("quoin", 2 * k + (e > 0)), {e * (half + .028f - w / 2), y + .155f, .028f - .1f}, {w, .3f, .2f}, k % 4 == 1 ? buff : dressing, .014f, .012f);
                        area.holes.push_back({{e > 0 ? half - w : -half - .2f, y}, {e > 0 ? half + .2f : -half + w, y + .31f}});
                    }
            facing(f, wall, area, key, .19f, .36f);
        }
    }

    // Dressed jambs, lintel and sill standing slightly proud of the rubble.
    void surround(Frame f, Seed key, float w, float h, float jamb, bool sill) {
        constexpr float depth = .24f, z = .034f - depth / 2;
        int n = std::max(2, int(std::lround(h / .34f)));
        for (int i = 0; i < 2 * n; ++i) {
            float e = i % 2 ? 1.f : -1.f, wide = jamb * ((i / 2 + i % 2) % 2 ? 1.f : .74f);
            dressed(f, key.child("jamb", i), {e * (w + wide) / 2, (i / 2 + .5f) * h / n, z}, {wide, h / n - .009f, depth}, dressing);
        }
        dressed(f, key.child("lintel"), {0, h + .125f, z + .004f}, {w + 1.7f * jamb, .25f, depth}, dressing);
        if (sill) dressed(f, key.child("sill"), {0, -.06f, z + .035f}, {w + 1.5f * jamb, .12f, depth + .08f}, dressing);
    }

    void window(Frame f, Seed key, float w, float h) {
        add_recessed_window(kit, joinery.local(f.xf).offset(0, 0, -.16f), key,
                            {.width = w, .height = h, .sash = w > .75f ? Sash::Casement : Sash::Fixed, .columns = w > .75f ? 1 : 2, .rows = h > 1.2f ? 3 : 2,
                             .recess = .03f, .casing = 0, .header = Header::None, .frame = paint});
        if (h < .75f) return;
        auto a = joinery.local(f.xf).as(louvres);
        for (float s : {-1.f, 1.f}) {
            Rng r(key.child("swing", s > 0));
            float open = r.range(.03f, .1f);
            if (r.chance(.2f)) open += .28f;
            shutter(a.offset(s * (w / 2 + .012f), .01f, .078f).local(Mat4::rotation_y(-s * open)), key.child("leaf", s > 0), s, w / 2, h - .02f);
            // Cast catch that holds the leaf back against the wall.
            a.rod({s * (w + .03f), .02f, 0}, {s * (w + .03f), .02f, .13f}, .008f, iron, 6);
            a.box({s * (w + .03f), .035f, .13f}, {.02f, .09f, .012f}, iron, .004f);
        }
    }

    // Louvred leaf hinged at x = 0 and hanging towards `s`. A few slats have worked loose.
    void shutter(Frame f, Seed key, float s, float w, float h) {
        Rng r(key);
        constexpr float stile = .058f;
        for (float x : {stile / 2, w - stile / 2}) f.box({s * x, h / 2, 0}, {stile, h, .034f}, faded, .004f, r.range(-.4f, .4f));
        for (float y : {.045f, h * .5f, h - .045f}) f.box({s * w / 2, y, 0}, {w - 2 * stile, .086f, .032f}, faded, .004f, r.range(-.4f, .4f));
        float span = h * .5f - .135f;
        int n = int(span / .037f);
        for (int i = 0; i < 2 * n; ++i) {
            float tilt = .72f + r.range(-.05f, .05f), tone = r.range(-.6f, .5f);
            if (r.chance(.012f * kit.wear)) tilt += r.range(-.5f, .5f);
            f.offset(s * w / 2, (i < n ? .09f : h * .5f + .045f) + (i % n + .5f) * span / n, 0).local(Mat4::rotation_x(tilt)).box({}, {w - 2 * stile + .004f, .008f, .043f}, faded, .002f, tone);
        }
        for (float y : {.16f, h - .16f}) {
            f.box({s * .13f, y, .021f}, {.27f, .03f, .006f}, iron, .002f);
            f.rod({-s * .005f, y - .035f, .012f}, {-s * .005f, y + .035f, .012f}, .011f, iron, 8);
        }
    }

    // Faded planks on iron straps under a three-light transom.
    void door(Frame f, Seed key, float w, float h) {
        auto d = joinery.local(f.xf).as(kit.parts.door);
        kit.record(StructureKit::Fixture::Kind::Door, f, {w, h});
        const MaterialId board = kit.street_door(f, {.material = faded}).material;
        for (float s : {-1.f, 1.f}) d.box({s * (w / 2 - .045f), h / 2, -.22f}, {.09f, h, .12f}, kit.mat.timber, .006f);
        d.box({0, h - .28f, -.22f}, {w - .18f, .08f, .11f}, kit.mat.timber, .006f);
        d.as(kit.parts.interior).box({0, h / 2, -.45f}, {w + .3f, h + .2f, .04f}, kit.mat.dark);
        add_recessed_window(kit, joinery.local(f.xf).offset(0, h - .24f, -.2f), key, {.width = w - .18f, .height = .24f, .sash = Sash::Fixed, .columns = 3, .rows = 1, .recess = .02f, .casing = 0, .header = Header::None, .cover = WindowCover::None, .room = 0, .frame = faded});
        for (int i = 0; i < 6; ++i) {
            float span = (w - .19f) / 6, tone = Rng(key.child("plank", i)).range(-.7f, .6f);
            d.box({(i - 2.5f) * span, h / 2 - .15f, -.235f}, {span - .004f, h - .34f, .045f}, board, .005f, tone);
        }
        for (float y : {.3f, h - .65f}) d.box({-.06f, y, -.205f}, {w * .66f, .05f, .014f}, iron, .004f);
        d.box({w * .3f, 1.02f, -.203f}, {.05f, .19f, .012f}, iron, .004f);
        d.rod({w * .3f, 1.05f, -.2f}, {w * .3f, 1.05f, -.13f}, .011f, iron, 8);
        d.rod({w * .3f, 1.05f, -.135f}, {w * .3f - .1f, 1.05f, -.135f}, .01f, iron, 8);
        dressed(dress.local(f.xf), key.child("threshold"), {0, -.035f, .02f}, {w + .35f, .11f, .52f}, dressing);
    }

    void roofs() {
        auto cover = [&](const char* name, Vec2 c, RoofSpec s, bool main) {
            auto f = kit.group(name, kit.parts.roof).offset(c.x, c.y, 0);
            Seed key = kit.seed.child(name);
            bool mission = tiled && MissionTile::covers(s.type);
            if (mission) s.covering = Covering::Smooth, s.material = mortar;
            auto surface = add_roof_envelope(kit, f, s, key);
            if (mission) {
                tiles.lay(f, s, key);
                genoise(f, s, key.child("genoise"));
                surface.z = [z = surface.z](float x, float y) { return z(x, y) + .13f; };
            }
            if (!main) return;
            float x = .36f * s.width;
            if (chimney) {
                surface.bounds.hi.x = std::max(surface.bounds.lo.x + 1, x - .8f);
                stack(kit.group("Chimney", kit.parts.chimney).offset(c.x + x, c.y, 0), surface.z(x, 0), s.ridge_z + .7f);
            }
            scatter_roof_clutter(kit, f, surface, kit.seed.child("clutter"));
        };
        cover("Main roof", hallAt, hall, true);
        if (annexW > 0) cover("Annex roof", annexAt, annex, false);
    }

    // Two corbelled courses of tile bedded in mortar carry the eave.
    void genoise(Frame site, const RoofSpec& s, Seed key) {
        for (auto side : {WallSide::Front, WallSide::Rear}) {
            if (s.type == RoofType::Shed && side == WallSide::Rear) continue;
            Frame f = wall_frame(site, s, side).as(ashlar);
            f.box({0, s.eave_z - .1f, .06f}, {s.width, .1f, .28f}, mortar, .01f);
            int n = int(s.width / .205f);
            for (int row = 0; row < 2; ++row) {
                float out = .1f + .12f * row, y = s.eave_z - .32f + .12f * row;
                f.box({0, y - .012f, out / 2 - .06f}, {s.width + .04f, .03f, out + .12f}, mortar, .006f);
                for (int i = 0; i + row < n; ++i) {
                    float jut = out + Rng(key.child("jut", 4 * i + 2 * row + int(side) / 2)).range(-.01f, .01f);
                    tiles.place(f.xf * Mat4::from_basis(-X, -Z, Y, {((i + .5f + .5f * row) / n - .5f) * s.width, y, jut}) * Mat4::scale({1, .8f, .92f}), key.child("tone", 4 * i + 2 * row + int(side) / 2));
                }
            }
        }
    }

    // Rubble stack with a slab cap on four stub piers.
    void stack(Frame f, float seat, float top) {
        RoofSpec shaft{.type = RoofType::Flat, .width = .88f, .depth = 1.04f, .eave_z = top, .ridge_z = top};
        for (auto side : kWallSides) {
            float half = (int(side) % 2 ? .52f : .44f) + .012f;
            auto face = WallArea::rectangle({{-half, seat - .7f}, {half, top}});
            facing(wall_frame(f, shaft, side), face, face, kit.seed.child("stack", int(side)), .16f, .3f);
        }
        auto t = f.offset(0, 0, top);
        t.offset(0, 0, seat - top + .02f).box({}, {.97f, 1.13f, .34f}, kit.mat.flashing, .004f);
        t.box({0, 0, .04f}, {1.08f, 1.24f, .08f}, dressing, .014f);
        t.box({0, 0, .1f}, {.6f, .76f, .06f}, kit.mat.dark);
        for (float x : {-.36f, .36f})
            for (float y : {-.42f, .42f}) t.box({x, y, .2f}, {.13f, .13f, .26f}, buff, .012f);
        dressed(t, kit.seed.child("cap"), {0, 0, .37f}, {1.02f, 1.18f, .085f}, grey, .016f, .02f);
    }

    // Crazy paving: Voronoi cells of a Poisson set, shrunk by the joint.
    void flagstones(Frame f, Seed key, Rect2D r, float size, float z, std::span<const MaterialId> mats, float joint) {
        auto sites = geom_ops::poisson_disk(key, r.lo, r.hi, size);
        for (size_t i = 0; i < sites.size(); ++i) {
            Rng rng(key.child("flag", i));
            Vec2 c = sites[i];
            auto cell = rect_polygon(r);
            for (size_t k = 0; k < sites.size(); ++k) {
                Vec2 d = sites[k] - c;
                float len = length(d);
                if (k != i && len < 3.2f * size) cell = clip_polygon(cell, d / len, dot(d / len, c) + len / 2 - joint / 2);
            }
            float top = z + rng.range(-.006f, .008f), tint = rng.range(-.8f, .8f), tx = rng.range(-.012f, .012f), ty = rng.range(-.012f, .012f);
            MaterialId mat = mats[size_t(rng.range_int(0, int(mats.size()) - 1))];
            f.panel(WallArea{{cell}, {}}, cell, [&](Vec2 q) { return top + tx * (q.x - c.x) + ty * (q.y - c.y); }, mat, tint, kAllEdges, z - .09f);
        }
    }

    Rect2D court_area() const {
        float y = p.depth / 2 - .04f;
        return {{hallAt.x - hallW / 2 + .2f, y}, {hallAt.x + hallW / 2 + .15f, y + std::max(1.4f, 3.14f * p.site_context)}};
    }

    void terrace() {
        auto a = kit.group("Terrace", court);
        Rect2D r = court_area();
        float step = r.hi.y + .42f;
        if (p.site_context > .01f) {
            const MaterialId flags[]{buff, grey, grey, dressing};
            a.box({r.center().x, r.center().y, floor - .37f}, {r.size().x, r.size().y, .68f}, mortar);
            flagstones(a, kit.seed.child("terrace"), r, .5f, floor, flags, .022f);
            auto kerb = [&](Vec3 from, Vec3 dir, float len, Seed key) {
                float t = 0;
                for (int i = 0; t < len - .05f; ++i) {
                    Rng q(key.child("kerb", i));
                    float w = std::min(len - t, q.range(.32f, .62f)), h = q.range(-.008f, .012f);
                    Vec3 size = dir.x > .5f ? Vec3{w - .012f, .3f, .4f} : Vec3{.3f, w - .012f, .4f};
                    dressed(a, key.child("stone", i), from + dir * (t + w / 2) + Z * (floor - .19f + h), size, q.chance(.4f) ? buff : grey, .018f, .02f);
                    t += w;
                }
            };
            kerb({r.lo.x - .1f, r.hi.y + .08f, 0}, X, r.size().x + .2f, kit.seed.child("front kerb"));
            kerb({r.lo.x - .1f, r.lo.y + .25f, 0}, Y, r.size().y - .3f, kit.seed.child("left kerb"));
            kerb({r.hi.x + .1f, r.lo.y + .05f, 0}, Y, r.size().y - .1f, kit.seed.child("right kerb"));
            // Plank bench on two stone blocks under the window.
            float x = hallAt.x + .31f * hallW, y = p.depth / 2 + .4f;
            for (float e : {-.77f, .77f}) dressed(a, kit.seed.child("bench", e > 0), {x + e, y - .02f, floor + .19f}, {.24f, .36f, .4f}, buff, .02f, .02f);
            dressed(a, kit.seed.child("bench top"), {x, y, floor + .44f}, {2, .42f, .1f}, dressing, .02f, .012f);
        } else
            step = p.depth / 2 + .4f;
        for (int i = 0; i < 3; ++i) dressed(a, kit.seed.child("step", i), {hallAt.x + .85f * (i - 1), step, floor / 2 - .15f}, {.83f, .42f, .3f}, i == 1 ? grey : buff, .02f, .022f);
    }

    // A leafy shoot reaching about `reach` along +z. Blossom crowds the tip.
    size_t shoot(const char* name, MaterialId foliage, MaterialId bloom, float share, int count, float reach, Vec2 blade) {
        Prototype proto;
        proto.name = name;
        Mesh& s = proto.meshes.emplace_back();
        s.default_part = plants;
        s.double_sided = true;
        Rng r(kit.seed.child(name));
        for (int i = 0; i < count; ++i) {
            float t = std::pow(r.uniform(), .75f), a = i * 2.39996f + r.range(-.4f, .4f), lift = r.range(-.15f, .85f), size = blade.y * r.range(.6f, 1.15f);
            float roll = r.range(-.7f, .7f), out = r.range(.05f, .32f) * reach;
            bool petal = r.chance(share * smoothstep(.25f, .8f, t));
            SurfaceAttrs tone;
            tone.color_jitter = r.range(-.8f, .8f);
            Vec3 d = normalize(Vec3{std::cos(a), std::sin(a), lift}), root = Z * (t * reach) + d * out, side = normalize(cross(d, Z)), up = cross(side, d);
            side = normalize(side * std::cos(roll) + up * std::sin(roll));
            up = cross(side, d);
            float w = blade.x * size / blade.y * (petal ? .75f : .5f);
            if (petal) size *= .8f;
            Vec3 mid = root + d * (size * .45f);
            uint32_t b = s.positions.size();
            s.positions.insert(s.positions.end(), {root, mid + side * w + up * (.25f * w), mid, mid - side * w + up * (.25f * w), root + d * size - up * (.12f * size)});
            s.uvs.insert(s.uvs.end(), {{.5f, 0}, {1, .5f}, {.5f, .5f}, {0, .5f}, {.5f, 1}});
            s.attrs.insert(s.attrs.end(), 5, tone);
            s.indices.insert(s.indices.end(), {b, b + 1, b + 2, b, b + 2, b + 3, b + 1, b + 4, b + 2, b + 2, b + 4, b + 3});
            s.face_materials.insert(s.face_materials.end(), 4, petal ? bloom : foliage);
        }
        return kit.repeat(std::move(proto));
    }

    void sprout(size_t group, Rng& r, Vec3 at_point, Vec3 way, float tone, float size) {
        float scale = size * r.range(.6f, 1.15f), spin = r.uniform() * kTwoPi;
        Basis f = Basis::from_normal(normalize(way));
        InstanceState st;
        st.tint_scale = Vec3(tone * r.range(.65f, 1.2f));
        kit.asset.instances[group].add(Mat4::from_basis(f.tangent, f.bitangent, f.normal, at_point) * Mat4::rotation_z(spin) * Mat4::scale(scale), st);
    }

    // Shoots over a lobed mound. Ones deeper inside close the gaps and stay darker.
    void mound(size_t group, Seed key, Vec3 c, Vec3 radii, int count, float size) {
        for (int i = 0; i < count; ++i) {
            Rng r(key.child("shoot", i));
            Vec3 d = r.unit_sphere(), jitter = r.unit_sphere() * .45f;
            d = normalize(Vec3{d.x, d.y, std::abs(d.z) * 1.1f - .12f});
            float shell = (1 + .3f * gradient_noise(d * 2.1f + c)) * (1 - .5f * std::pow(r.uniform(), 2.f));
            sprout(group, r, c + d * radii * shell, d + jitter + Z * .25f, .5f + .5f * saturate(2 * shell - 1), size);
        }
    }

    void planting() {
        if (kit.env.burn_severity > .6f) return;
        float season = kit.env.season;
        bool summer = season > .3f && season < .72f, bare = season < .15f || season > .9f;
        MaterialId green = leaf(m, "climbing_rose_leaf", {.038f, .078f, .024f}, .46f, {.035f, .085f, .015f});
        MaterialId rose = leaf(m, "rose_petal", {.56f, .30f, .28f}, .62f, {.3f, .13f, .12f});
        size_t climber = shoot("Rose shoot", green, rose, summer ? .2f : 0, bare ? 6 : 42, .34f, {.036f, .055f});
        // An old rose beside the door, spreading between the lintels and the upper sills.
        auto stems = kit.group("Rose stems", plants);
        float x = hallAt.x - 1.45f, y = p.depth / 2 + .1f, band = std::min(floor + storey + .4f, p.eave_height - .5f), top = std::min(band + 1.5f, p.eave_height - .5f);
        const std::vector<std::vector<Vec3>> canes{
            {{x, y + .1f, 0}, {x - .05f, y, .3f * band}, {x + .07f, y, .52f * band}, {x - .05f, y, .8f * band}, {x + .15f, y, band - .15f}, {x + .75f, y, band}, {x + 1.55f, y, band}, {x + 2.45f, y, band + .05f}},
            {{x - .05f, y, .8f * band}, {x - .5f, y, band - .2f}, {x - 1.25f, y, band - .06f}, {x - 2.05f, y, band - .08f}},
            {{x + .15f, y, band - .15f}, {x, y, lerpf(band, top, .5f)}, {x + .1f, y, top}}};
        for (size_t c = 0; c < canes.size(); ++c)
            for (size_t i = 0; i + 1 < canes[c].size(); ++i) {
                Vec3 a = canes[c][i], b = canes[c][i + 1];
                stems.rod(a, b, (c ? .018f : .032f) - .002f * i, mat_id(B::PonderosaBarkFissure), 7);
                bool foot = a.z < .5f * band;
                for (int k = 0; k < int(length(b - a) * (foot ? 14 : 72)); ++k) {
                    Rng r(kit.seed.child("rose leaf", c * 100 + i).child(k));
                    float t = r.uniform(), droop = r.range(-1.1f, .6f);
                    Vec3 d = r.unit_sphere();
                    d.y = .7f * std::abs(d.y);
                    sprout(climber, r, lerp(a, b, t) + d * (foot ? .13f : .27f), d + Y * .7f + Z * droop, 1, .87f);
                }
            }
        if (p.site_context <= .01f) return;
        MaterialId stalk = leaf(m, "lavender_leaf", {.115f, .14f, .1f}, .43f, {.03f, .04f, .025f});
        MaterialId spike = leaf(m, "lavender_flower", {.135f, .085f, .28f}, .5f, {.06f, .035f, .13f});
        MaterialId red = leaf(m, "geranium_petal", {.36f, .009f, .008f}, .5f, {.12f, .004f, .003f});
        size_t lavender = shoot("Lavender shoot", stalk, spike, summer ? .95f : 0, 60, .34f, {.008f, .034f});
        size_t geranium = shoot("Geranium shoot", green, red, summer ? .5f : .1f, 34, .2f, {.05f, .05f});
        Rect2D r = court_area();
        int id = 0;
        auto clump = [&](float cx, float cy) {
            Rng q(kit.seed.child("lavender row", id));
            float size = q.range(.3f, .4f), dy = q.range(-.05f, .05f);
            mound(lavender, kit.seed.child("lavender clump", id++), {cx, cy + dy, 0}, Vec3{1, 1, 1.05f} * size, 120, 1);
        };
        for (float cx = -p.width / 2 + .3f; annexW > 0 && cx < r.lo.x - .4f; cx += .66f) clump(cx, annexAt.y + annex.depth / 2 + .5f);
        for (float cy = r.lo.y + .1f; cy < r.hi.y - .3f; cy += .75f) clump(r.lo.x - .45f, cy);
        for (float cy : {.5f, 2.1f}) clump(r.hi.x + .5f, r.lo.y + cy);
        MaterialId terracotta = finish(m, B::WeatheredRedBrick, "terracotta", {.262f, .124f, .06f}, .33f, .87f, D::BrickMasonry, .17f, 26);
        auto jars = kit.group("Clay jars", plants);
        constexpr std::array<Vec2, 9> profile{{{.14f, 0}, {.19f, .07f}, {.25f, .24f}, {.26f, .38f}, {.215f, .52f}, {.18f, .57f}, {.225f, .59f}, {.225f, .63f}, {.18f, .63f}}};
        for (Vec4 q : {Vec4{hallAt.x + 1, r.lo.y + .45f, floor, .85f}, {r.hi.x - .4f, r.hi.y - .4f, floor, 1.1f}, {r.lo.x + .4f, r.hi.y - .4f, floor, 1}, {r.lo.x + .95f, r.hi.y - .28f, floor, .7f}}) {
            auto jar = jars.local(Mat4::translation(q.xyz()) * Mat4::scale(q.w));
            jar.lathe(profile, terracotta, 26);
            jar.rod({0, 0, .52f}, {0, 0, .58f}, .185f, mat_id(B::DampSoil), 18);
            mound(geranium, kit.seed.child("jar", id++), q.xyz() + Z * (.58f * q.w + .05f), Vec3{.26f, .26f, .3f} * q.w, 34, .95f);
        }
    }

    void ground() {
        Rect2D house{{-p.width / 2, -p.depth / 2}, {p.width / 2, p.depth / 2}};
        add_foundation_skirt(kit, house, -.08f, .9f, -.01f, dressing);
        add_flatten_cutout(kit.asset, house, 0, .5f, lerpf(1.2f, 3.5f, p.site_context));
        if (p.site_context > .01f) add_flatten_cutout(kit.asset, court_area(), 0, .5f, 3);
        add_feathered_apron(kit, house, {.margin = 1.5f, .cell = .09f, .grass = .4f});
        auto& t = kit.asset.terrain_hint;
        t.preferred_target_z = .53f * p.eave_height;
        t.preferred_camera_dist = 1.5f * p.width;
        t.patch_radius = 28 + 2 * p.width;
        t.accent_radius = 12 + p.width;
        t.accent_material = t.ground_material;
        t.grass_density = 20;
        t.slope_deg = 2;
        t.relief_amplitude = .55f;
    }

    MaterialId paint = p.has("trim_material") ? kit.mat.trim : m.finish(B::DarkPaintedWood, "chalky_white_oil_paint", {.50f, .47f, .39f}, .54f, .68f, p.trim_tint);

    bool build() {
        repaint(m, kit.mat.door, p.style == "green" ? Vec3{.13f, .2f, .135f} : Vec3{.145f, .20f, .205f}, .36f);
        m.tune(kit.mat.door, [](PhysicalMaterial& q) { q.roughness = .74f; });
        repaint(m, kit.mat.concrete, {.40f, .345f, .25f}, .48f);
        repaint(m, kit.mat.curtain, {.52f, .47f, .38f}, .6f);
        hall.width = hallW;
        hall.overhang = .36f;
        hall.rake = .14f;
        hall.fascia = .05f;
        hall.soffit = false;
        hall.gutter = Gutter::HalfRound;
        annex = hall;
        annex.width = annexW + .1f;
        annex.depth = .78f * p.depth;
        annex.eave_z = levels > 1 ? floor + 1.1f * storey : p.eave_height - .4f;
        annex.ridge_z = annex.eave_z + .78f * (hall.ridge_z - hall.eave_z);
        annex.downspouts = false;
        range(walls.offset(hallAt.x, hallAt.y, 0), hall, true);
        if (annexW > 0) range(walls.offset(annexAt.x, annexAt.y, 0), annex, false);
        roofs();
        terrace();
        planting();
        ground();
        dress_facade(kit, {.eave = annexW > 0 ? annex.eave_z : p.eave_height, .front_eave = p.eave_height, .front = p.depth / 2, .plain_front = annexW <= 0, .plain_sides = annexW <= 0});
        return kit.finish(1700 * p.width * p.depth * p.stories);
    }
};

bool generate(Seed seed, const AssetParams& in, const EnvState& env, AssetGeometry& out) {
    out = {};
    out.asset_name = "mediterranean_stone_house";
    out.category = "building.residential";
    auto p = StructureParams::from_asset_params(
        in, {.width = 12.1f, .depth = 7.8f, .stories = 2, .eave_height = 5.65f, .roof_pitch_deg = 21.8f, .wing_ratio = .315f, .foundation_height = .2f,
             .wall_material = "buff_limestone", .roof_material = "lichened_clay_tile", .trim_material = "dull_zinc", .window_ratio = .157f, .roof_chimney = 1},
        {.width = {4.5f, 40}, .depth = {4, 22}, .stories = {1, 4}, .eave_height = {2.5f, 15}});
    MaterialKit native(out);
    finish(native, B::CastConcrete, "buff_limestone", {.345f, .275f, .178f}, .42f, .88f, D::BrickMasonry, .2f, 24);
    finish(native, B::WeatheredRedBrick, "lichened_clay_tile", {.262f, .124f, .06f}, .33f, .87f, D::BrickMasonry, .17f, 26);
    finish(native, B::GalvanizedSteel, "dull_zinc", {.24f, .25f, .25f}, .2f, .5f, D::CorrugatedMetal, .05f, 40);
    // The house builds its own stone stack, so the shared clutter must not add a brick one.
    bool chimney = Rng(seed.child("chimney?")).chance(p.roof_chimney);
    p.roof_chimney = 0;
    float hall = p.wing_ratio * p.width > 1.2f ? p.width / (1 + p.wing_ratio) : p.width;
    p.native_door = .5f - (p.width - hall) / 2 / p.width;
    StructureKit kit(out, p, seed, env);
    return Farmhouse{.kit = kit, .rubble_walls = p.wall_material == "buff_limestone",
                     .tiled = p.roof_material == "lichened_clay_tile" || covering_of(p.roof_material) == Covering::BarrelTile, .chimney = chimney}.build();
}
} // namespace

SIERRA_DEFINE_ASSET("mediterranean_stone_house", "building.residential",
                    "Limestone farmhouse with quoined rubble walls, clay-tile gables, louvred shutters and a flagged terrace", generate)
