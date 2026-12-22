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

struct Arch {
    Rect2D rect;
    float rise = 0; // of an elliptical head, included in rect
    float head(float x) const {
        float t = clampf(2 * (x - rect.center().x) / rect.size().x, -1, 1);
        return rect.hi.y - rise + rise * std::sqrt(1 - t * t);
    }
};

struct Villa {
    StructureKit& kit;
    const StructureParams& p = kit.params;
    bool stucco, tiled, chimney;
    MaterialKit& m = kit.materials;

    MaterialId cast = finish(m, B::CastConcrete, "carved_limestone", {.36f, .30f, .215f}, .42f, .84f, D::LimeMortar, .2f, 60);
    MaterialId bedding = finish(m, B::LimeMortar, "tile_bedding", {.27f, .205f, .145f}, .32f, .93f, D::LimeMortar, .28f, 60);
    MaterialId iron = finish(m, B::DarkPaintedWood, "forged_iron", {.021f, .02f, .02f}, .035f, .5f, D::RustedMetal, .06f, 60);
    MaterialId saltillo = finish(m, B::WeatheredRedBrick, "saltillo_paver", {.27f, .118f, .056f}, .37f, .72f, D::BrickMasonry, .1f, 13);
    MaterialId glaze = finish(m, B::CastConcrete, "cobalt_tile", {.035f, .075f, .235f}, .22f, .2f, D::None, 0, 1);
    MaterialId cream = finish(m, B::CastConcrete, "cream_tile", {.55f, .49f, .36f}, .55f, .22f, D::None, 0, 1);
    PartId ironwork = kit.asset.register_part("Wrought iron", "building.railing");
    PartId court = kit.asset.register_part("Courtyard paving", "ground.paving");
    PartId plants = kit.asset.register_part("Bougainvillea and pots", "vegetation.shrub");
    MissionTile tiles{kit, bedding};
    CurveSet scrolls{};

    // Plan: the main range, a lower garden wing at its left end and an arcade across the entrance bays.
    float floor = p.foundation_height, storey = (p.eave_height - floor) / p.stories;
    int levels = std::max(1, int(std::lround(p.stories)));
    float hallW = p.wing_ratio * p.width > 1.2f ? p.width / (1 + p.wing_ratio) : p.width, wingW = p.width - hallW;
    Vec2 hallAt{wingW / 2, 0}, wingAt{-hallW / 2, 0};
    int arches = p.porch_depth > .8f ? std::max(1, int(.66f * hallW / 1.6f)) : 0;
    float arcadeW = arches * 1.6f + .2f;
    Vec2 arcadeAt{hallAt.x + (arcadeW - hallW) / 2, (p.depth + p.porch_depth) / 2 - .02f};
    RoofSpec hall = RoofSpec::from(p), wing{}, porch{};
    Frame walls = kit.group("Walls", kit.parts.wall), joinery = kit.group("Joinery", kit.parts.trim), masonry = kit.group("Dressed stone", kit.parts.trim);
    Frame smithy = kit.group("Ironwork", ironwork);
    std::vector<Vec3> drips{}; // sill ends that shed dirty water down the stucco

    void massing() {
        hall.width = hallW;
        hall.overhang = .55f;
        hall.fascia = 0;
        hall.soffit = false;
        hall.gutter = Gutter::None;
        wing = porch = hall;
        bool hipped = hall.type == RoofType::Hip || hall.type == RoofType::Mansard || hall.type == RoofType::Conical;
        wing.width = wingW + .2f;
        wing.depth = p.depth - .5f;
        wing.overhang = .45f;
        wing.eave_z = levels > 1 ? p.eave_height - .93f * storey : p.eave_height - .3f;
        wing.ridge_z = wing.eave_z + (hall.ridge_z - hall.eave_z) * (hipped ? std::min(1.f, std::min(wing.width, wing.depth) / std::min(hallW, p.depth)) : 1);
        porch.type = RoofType::Shed;
        porch.width = arcadeW;
        porch.depth = p.porch_depth + .04f;
        porch.overhang = .42f;
        porch.rake = .16f;
        // The lean-to stays below the upper sills, or below the main eave of a single-storey house.
        float roof_pitch = clampf(std::tan(deg_to_rad(p.roof_pitch_deg)), .12f, .5f);
        float limit = levels > 1 ? floor + storey + .95f : p.eave_height - .15f;
        porch.ridge_z = std::min(floor + 2.78f + porch.depth * roof_pitch, limit);
        porch.eave_z = std::min(floor + 2.78f, porch.ridge_z - .12f * porch.depth);
    }

    // Hand-floated unevenness that dies out at the arrises.
    float ripple(Vec3 q) const {
        q = q + kit.phase;
        return .0065f * (1.5f * gradient_noise(q * .8f) + .7f * gradient_noise(q * 2.7f) + .3f * gradient_noise(q * 8));
    }

    static bool fits(const WallArea& area, const Rect2D& r) {
        float inside = 0;
        for (auto& q : area.cut(rect_polygon(r))) inside += polygon_area(q);
        return inside > .995f * r.size().x * r.size().y;
    }

    // One elevation with arched openings, whose jambs return by `reveal`.
    void elevation(Frame f, Seed key, WallArea area, const std::vector<Arch>& holes, float reveal) {
        WallArea spandrels;
        for (auto& h : holes) {
            area.holes.push_back(h.rect);
            constexpr int n = 16;
            std::vector<Vec2> ring{h.rect.lo, {h.rect.hi.x, h.rect.lo.y}};
            for (int i = 0; i <= (h.rise > 0 ? n : 1); ++i) {
                float x = h.rect.center().x + h.rect.size().x / 2 * std::cos(kPi * i / (h.rise > 0 ? n : 1));
                ring.push_back({x, h.head(x)});
                if (!i || h.rise <= 0) continue;
                Vec2 a = ring.back(), b = ring[ring.size() - 2];
                spandrels.pieces.push_back({a, b, {b.x, h.rect.hi.y}, {a.x, h.rect.hi.y}});
            }
            for (size_t i = 0; i < ring.size() && reveal > 0; ++i) {
                Vec2 a = ring[i], b = ring[(i + 1) % ring.size()];
                f.poly({{a.x, a.y, .004f}, {b.x, b.y, .004f}, {b.x, b.y, -reveal}, {a.x, a.y, -reveal}}, kit.mat.wall);
            }
        }
        if (!stucco) {
            auto covering = covering_of(p.wall_material);
            add_cladding(kit, f, area, key, covering, kit.mat.wall);
            add_cladding(kit, f, spandrels, key.child("spandrel"), covering, kit.mat.wall);
            return;
        }
        Rect2D r = area.bounds();
        auto height = [&](Vec2 q) {
            float edge = std::min(q.x - r.lo.x, r.hi.x - q.x);
            return ripple(f.xf.transform_point({q.x, q.y, 0})) * smoothstep(0, .3f, edge);
        };
        auto normal = [&](Vec2 q) {
            constexpr float e = .01f;
            return Vec3{height(q - Vec2{e, 0}) - height(q + Vec2{e, 0}), height(q - Vec2{0, e}) - height(q + Vec2{0, e}), 2 * e};
        };
        int nx = std::max(1, int(std::ceil(r.size().x / .18f))), ny = std::max(1, int(std::ceil(r.size().y / .18f)));
        Vec2 cell{r.size().x / nx, r.size().y / ny};
        for (int j = 0; j < ny; ++j)
            for (int i = 0; i < nx; ++i) {
                Vec2 lo = r.lo + cell * Vec2{float(i), float(j)};
                for (auto* part : {&area, &spandrels}) f.panel(*part, rect_polygon({lo, lo + cell}), height, kit.mat.wall, 0, kNoEdges, 0, normal);
            }
    }

    // Stains and washed-out patches are larger than any texture detail, so they are painted per vertex.
    void limewash() {
        auto& mesh = walls.mesh;
        const auto& spectrum = m.get(kit.mat.wall).reflectance;
        Vec3 base = spectrum.to_linear_srgb();
        for (size_t i = 0; stucco && i < mesh.positions.size(); ++i) {
            Vec3 q = mesh.positions[i], n = kit.phase;
            float run = 0;
            for (Vec3 d : drips)
                if (d.z > q.z) run = std::max(run, (1 - smoothstep(.03f, .22f, std::hypot(q.x - d.x, q.y - d.y))) * std::exp(-1.3f * (d.z - q.z)));
            bool low = q.x < hallAt.x - hallW / 2 - .1f || q.y > p.depth / 2 + .1f;
            float top = low ? wing.eave_z : p.eave_height;
            float streak = smoothstep(-.35f, .4f, gradient_noise(q * Vec3{7, 7, .6f} + n));
            float splash = std::exp(-3.2f * std::max(0.f, q.z)) * (.75f + .5f * streak), dirt = .55f * std::exp(-1.7f * std::max(0.f, top - q.z)) * streak;
            Vec3 c = base * (1 + .3f * fbm(q * .75f + n, 4) + .2f * fbm(q * 2.6f + n, 3));
            c = lerp(c, base * Vec3{.3f, .27f, .25f}, saturate(kit.wear * (1.2f * run * (.4f + .8f * streak) + .95f * dirt)));
            c = lerp(c, Vec3{.135f, .098f, .064f}, saturate(1.05f * kit.wear * splash));
            mesh.vertex_albedo.push_back({c, spectrum.nir_850nm() * luminance(c) / luminance(base)});
            mesh.attrs[i].moisture = .25f * splash * kit.env.moisture;
        }
    }

    // Timber casement set back in the stucco reveal, with a stone sill that throws water clear.
    void casement(Frame wall, Seed key, const Arch& a) {
        float w = a.rect.size().x, h = a.rect.size().y;
        Frame f = wall.offset(a.rect.center().x, a.rect.lo.y, 0);
        add_recessed_window(kit, joinery.local(f.xf).offset(0, 0, -.14f), key,
                            {.width = w, .height = h, .sash = w > .75f ? Sash::Casement : Sash::Fixed, .columns = 1, .rows = h > 1.8f ? 4 : 3,
                             .recess = .03f, .casing = 0, .header = Header::None});
        if (a.rect.lo.y < floor + .5f) return;
        masonry.local(f.xf).offset(0, -.035f, -.01f).local(Mat4::rotation_x(.09f)).box({}, {w + .2f, .075f, .3f}, cast, .012f);
        for (float s : {-1.f, 1.f}) drips.push_back(f.xf.transform_point({s * (w / 2 + .1f), 0, 0}));
    }

    std::vector<float> bays(float length, Vec2 size) const {
        int n = std::clamp(int(std::lround(p.window_ratio * length * storey / (size.x * size.y))), p.window_ratio > 0 ? 1 : 0,
                           std::max(0, int((length - .5f) / (size.x + .7f))));
        std::vector<float> x;
        for (int i = 0; i < n; ++i) x.push_back(((i + .5f) / n - .5f) * length);
        return x;
    }

    void range(Frame site, const RoofSpec& s, bool main) {
        for (auto side : kWallSides) {
            Seed key = kit.seed.child(main ? "hall" : "wing", int(side));
            Frame f = wall_frame(site, s, side);
            auto area = roof_wall_area(s, side, -.12f);
            float len = area.bounds().size().x;
            std::vector<Arch> holes;
            auto open = [&](float x, float y, float w, float h, float rise = 0) {
                bool room = fits(area, Rect2D::at(x, y - .06f, w + .12f, h + .12f));
                if (room) holes.push_back({Rect2D::at(x, y, w, h), rise});
                return room;
            };
            bool front = side == WallSide::Front, shared = wingW > 0 && side == (main ? WallSide::Left : WallSide::Right);
            if (main && front) facade(f, open);
            else if (!main && front) open(0, floor + .63f, std::min(1.7f, len - 1), std::min(1.9f, s.eave_z - floor - 1), .5f);
            else
                for (int level = 0; level < (main ? levels : 1); ++level) {
                    float base = floor + level * storey, height = std::min(level ? 1.3f : 1.4f, storey - 1.4f);
                    if (shared && (!main || base + storey - .45f - height < wing.ridge_z + .3f)) continue;
                    auto x = bays(len, {1.05f, height});
                    for (size_t i = 0; i < x.size(); ++i) {
                        // A pair of garden doors opens at the back of the main range.
                        if (main && !level && side == WallSide::Rear && i == x.size() / 2) open(x[i], floor, 1.8f, std::min(2.43f, storey - .4f), .45f);
                        else open(x[i], level ? base + storey - .45f - height : base + .8f, 1.05f, height);
                    }
                }
            if (kit.shared(f)) holes.clear();
            elevation(f, key, area, holes, .2f);
            for (size_t i = 0; i < holes.size(); ++i)
                if (!(main && front && holes[i].rise > .55f)) casement(f, key.child("window", i), holes[i]);
        }
    }

    // Entrance range: arcade bays on the right of the elevation and a balcony over the end bay.
    template <class Open> void facade(Frame f, Open open) {
        float along = (hallW - arcadeW) / 2, end = -arcadeW / 2, bay = hallW - arcadeW;
        if (!arches) along = 0, bay = 0;
        float head = arches ? porch.eave_z - floor : storey;
        Vec2 door{std::min(1.56f, .3f * hallW), std::min(2.58f, head - .2f)}, view{1.24f, std::min(1.52f, storey - 1.2f)};
        if (open(along, floor, door.x, door.y, .6f)) entrance(f.offset(along, floor, 0), door.x, door.y);
        if (p.window_ratio > 0 && (arches ? arcadeW : hallW) > 4.5f)
            for (float s : {-1.f, 1.f}) open(along + s * 2.05f, floor + .83f, 1, std::min(1.4f, head - 1.3f));
        if (bay > 2 && p.window_ratio > 0 && open(end, floor + .78f, view.x, view.y))
            grille(smithy.local(f.xf).offset(end, floor + .78f, 0), view.x, view.y);
        for (int level = 1; level < levels; ++level) {
            float base = floor + level * storey, top = base + storey - .45f;
            for (float x : bays(arches ? arcadeW : hallW, {.95f, 1.15f})) open(along + x, top - 1.1f, .92f, 1.1f);
            if (bay > 2 && open(end, base + .3f, 1.12f, std::min(2.1f, storey - .75f), .3f) && bay > 2.6f && level == 1) balcony(f.offset(end, base + .23f, 0));
        }
    }

    // Plank leaves with strap hinges, studs and ring pulls, set deep in the arch.
    void entrance(Frame f, float w, float h) {
        auto d = joinery.local(f.xf).as(kit.parts.door), hinge = d.as(ironwork);
        kit.record(StructureKit::Fixture::Kind::Door, f, {w, h});
        const MaterialId plank = kit.street_door(f, {.material = kit.mat.door}).material;
        d.as(kit.parts.interior).box({0, h / 2, -.3f}, {w + .3f, h + .2f, .04f}, kit.mat.dark);
        for (int i = 0; i < 8; ++i) {
            float tone = Rng(kit.seed.child("door plank", i)).range(-.7f, .5f);
            d.box({(i - 3.5f) * w / 8, h / 2, -.2f}, {w / 8 - .003f, h, .05f}, plank, .005f, tone);
        }
        for (float s : {-1.f, 1.f}) {
            for (float y : {.3f, 1.15f, 2.f}) {
                if (y > h - .4f) continue;
                hinge.box({s * w * .27f, y, -.17f}, {w * .42f, .055f, .014f}, iron, .004f);
                for (int i = 0; i < 6; ++i) hinge.rod({s * w * (.09f + .07f * i), y, -.164f}, {s * w * (.09f + .07f * i), y, -.148f}, .017f, iron, 7, 0, .35f);
            }
            hinge.offset(s * .07f, 1.02f, -.135f).add(geom_ops::make_hollow_cylinder(.036f, .047f, .012f, 16, 1, iron, ironwork));
            lantern(smithy.local(f.xf).offset(s * 1.06f, 1.75f, 0));
        }
        d.box({0, h / 2, -.165f}, {.05f, h, .03f}, plank, .006f);
    }

    void lantern(Frame f) {
        f.box({0, .1f, .02f}, {.09f, .22f, .02f}, iron, .005f);
        f.rod({0, .17f, .02f}, {0, .2f, .17f}, .008f, iron, 6);
        for (float x : {-.055f, .055f})
            for (float z : {-.055f, .055f}) f.rod({x * .8f, -.16f, .17f + z * .8f}, {x, .1f, .17f + z}, .006f, iron, 5);
        f.rod({0, .1f, .17f}, {0, .19f, .17f}, .115f, iron, 6, 0, .1f);
        f.box({0, -.17f, .17f}, {.1f, .016f, .1f}, iron, .003f);
        f.rod({0, -.15f, .17f}, {0, -.03f, .17f}, .016f, cream, 8);
    }

    void grille(Frame f, float w, float h) {
        int n = int(w / .13f);
        for (int i = 0; i <= n; ++i) {
            float x = -w / 2 - .05f + (w + .1f) * i / n;
            f.rod({x, -.04f, .13f}, {x, h + .06f, .13f}, .0085f, iron, 6);
            f.rod({x, h + .06f, .13f}, {x, h + .15f, .13f}, .012f, iron, 5, 0, .1f);
        }
        for (float y : {.02f, h * .5f, h}) {
            f.box({0, y, .13f}, {w + .13f, .032f, .012f}, iron, .003f);
            for (float s : {-1.f, 1.f}) f.box({s * (w / 2 + .05f), y, .06f}, {.018f, .018f, .15f}, iron, .003f);
        }
    }

    // Bellied bars between flat rails, with a forged S-scroll in every gap of the top band.
    void guard(Frame f, float w, float h, float belly) {
        for (Vec2 rail : {Vec2{h, .042f}, {.07f, .03f}, {h - .15f, .026f}}) f.box({0, rail.x, 0}, {w, .013f, rail.y}, iron, .003f);
        int n = std::max(2, int(w / .115f));
        float gap = (w - .024f) / n;
        for (int i = 0; i <= n; ++i) {
            float x = -w / 2 + .012f + gap * i;
            const std::array<Vec3, 5> bar{Vec3{x, .07f, 0}, {x, .26f, .8f * belly}, {x, .45f, belly}, {x, h - .15f, .1f * belly}, {x, h, 0}};
            if (belly > 0) f.pipe(bar, .0065f, iron, 6);
            else f.rod({x, 0, 0}, {x, h, 0}, i % n ? .0065f : .011f, iron, 6);
            if (i == n) break;
            std::vector<Vec3> s;
            for (int k = 0; k <= 14; ++k) {
                float t = k / 7.f - 1, a = 4.4f * t, r = .029f * std::abs(t) + .006f;
                s.push_back(f.xf.transform_point({x + gap / 2 + r * std::sin(a) * (t < 0 ? -1 : 1), h - .075f + .038f * t + r * .5f * std::cos(a), 0}));
            }
            scrolls.add_strand(s, std::vector<float>(s.size(), .0042f));
        }
    }

    // Stone slab on scrolled corbels.
    void balcony(Frame f) {
        auto stone = masonry.local(f.xf);
        stone.box({0, -.07f, .4f}, {2.25f, .11f, .86f}, cast, .02f);
        stone.box({0, -.14f, .4f}, {2.12f, .05f, .78f}, cast, .015f);
        for (float x : {-.82f, 0.f, .82f})
            for (int i = 0; i < 4; ++i) stone.box({x, -.2f - i * .075f, .3f - i * .075f}, {.17f, .08f, .6f - i * .15f}, cast, .022f);
        auto rail = smithy.local(f.xf);
        guard(rail.offset(0, 0, .79f), 2.12f, 1, .11f);
        for (float s : {-1.f, 1.f}) guard(rail.offset(s * 1.06f, 0, .4f).local(Mat4::rotation_y(s * kHalfPi)), .78f, 1, .11f);
    }

    void loggia() {
        if (!arches) return;
        Frame site = walls.offset(arcadeAt.x, arcadeAt.y, 0), stone = masonry.offset(arcadeAt.x, arcadeAt.y, 0);
        float crown = porch.eave_z - .48f - floor, radius = std::min(.61f, crown - .6f), ceiling = porch.eave_z - .05f;
        for (auto side : {WallSide::Front, WallSide::Right, WallSide::Left}) {
            bool front = side == WallSide::Front;
            std::vector<Arch> open;
            float reach = std::min(1.5f, porch.depth - 1.2f);
            for (int i = 0; front && i < arches; ++i) open.push_back({Rect2D::at((i + .5f - .5f * arches) * 1.6f, floor, 1.22f, crown), radius});
            if (!front && reach > .5f) open.push_back({Rect2D::at(0, floor, reach, crown), radius});
            Frame f = wall_frame(site, porch, side);
            Seed key = kit.seed.child("arcade", int(side));
            elevation(f, key, roof_wall_area(porch, side, -.12f), open, .36f);
            // The room side of the arcade is a second skin.
            float half = (front ? arcadeW : porch.depth) / 2 - .36f;
            elevation(f.offset(0, 0, -.36f).local(Mat4::rotation_y(kPi)), key.child("lining"), WallArea::rectangle({{-half, floor - .05f}, {half, ceiling}}), open, 0);
            for (size_t i = 0; i < open.size(); ++i)
                if (!front || i == 0 || i + 1 == open.size()) guard(smithy.local(f.xf).offset(open[i].rect.center().x, floor, -.18f), open[i].rect.size().x, .92f, 0);
            // Impost blocks where the arches spring, and plinths under the piers.
            for (int i = 0; front && i <= arches; ++i) {
                float x = clampf((i - .5f * arches) * 1.6f, -arcadeW / 2 + .19f, arcadeW / 2 - .19f), w = i % arches ? .4f : .44f;
                auto pier = wall_frame(stone, porch, side).offset(x, 0, -.17f);
                pier.box({0, floor + crown - radius - .035f, 0}, {w, .075f, .46f}, cast, .014f);
                pier.box({0, floor + .11f, 0}, {w, .22f, .42f}, cast, .012f);
            }
        }
        stone.as(kit.parts.foundation).box({0, 0, floor / 2 - .3f}, {arcadeW - .1f, porch.depth - .06f, floor + .57f}, cast);
        auto carpentry = kit.group("Loggia ceiling", kit.parts.frame).offset(arcadeAt.x, arcadeAt.y, 0);
        int joists = std::max(2, int(arcadeW / .7f));
        for (int i = 0; i < joists; ++i) {
            float x = ((i + .5f) / joists - .5f) * (arcadeW - .5f);
            carpentry.weathered_timber(kit.seed.child("joist", i), {x, -porch.depth / 2, ceiling - .1f}, {x, porch.depth / 2 - .2f, ceiling - .1f}, {.06f, .08f}, kit.mat.timber);
        }
        carpentry.box({0, 0, ceiling + .01f}, {arcadeW - .1f, porch.depth - .1f, .04f}, kit.mat.board);
        pave({{arcadeAt.x - arcadeW / 2 + .3f, p.depth / 2}, {arcadeAt.x + arcadeW / 2 - .3f, p.depth / 2 + p.porch_depth - .3f}}, floor + .02f, kit.seed.child("porch paver"));

        // Steps with cobalt and cream risers.
        auto steps = kit.group("Entrance steps", kit.parts.stairs).offset(arcadeAt.x, p.depth / 2 + p.porch_depth, 0);
        int count = std::max(1, int(std::lround(floor / .16f)) - 1);
        for (int i = 0; i < count; ++i) {
            float h = floor * (count - i) / (count + 1), y = .02f + .36f * (i + .5f), w = std::min(3.3f, arcadeW - .4f) + .5f * i;
            steps.box({0, y - .02f, h / 2 - .1f}, {w - .04f, .36f, h + .15f}, cast, .008f);
            int n = int(w / .16f);
            for (int k = 0; k < n; ++k) {
                float x = ((k + .5f) / n - .5f) * w, tone = Rng(kit.seed.child("tread", i * 50 + k)).range(-.8f, .7f);
                steps.box({x, y + .165f, h - .1f}, {w / n - .004f, .012f, .1f}, (k + i) % 2 ? glaze : cream, .002f);
                if (k % 2) steps.box({x - w / n / 2, y, h - .02f}, {2 * w / n - .006f, .38f, .045f}, saltillo, .012f, tone);
            }
        }
    }

    void roofs() {
        auto cover = [&](const char* name, Vec2 c, const RoofSpec& s, bool clutter) {
            auto f = kit.group(name, kit.parts.roof).offset(c.x, c.y, 0);
            Seed key = kit.seed.child(name);
            RoofSpec deck = s;
            bool mission = tiled && MissionTile::covers(s.type);
            if (mission) deck.covering = Covering::Smooth, deck.material = bedding;
            auto surface = add_roof_envelope(kit, f, deck, key);
            if (mission) {
                tiles.lay(f, deck, key);
                surface.z = [z = surface.z](float x, float y) { return z(x, y) + .13f; };
            }
            if (!clutter) return;
            if (chimney) surface.bounds.hi.x = std::max(surface.bounds.lo.x + 1, .27f * s.width - .8f);
            scatter_roof_clutter(kit, f, surface, kit.seed.child("clutter"));
            if (chimney) flue(f.offset(.27f * s.width, -.16f * s.depth, 0), surface.z(.27f * s.width, -.16f * s.depth), s.ridge_z + 1.05f);
        };
        cover("Main roof", hallAt, hall, true);
        if (wingW > 0) cover("Wing roof", wingAt, wing, false);
        if (arches) cover("Arcade roof", arcadeAt, porch, false);
        // Bed mould where each soffit meets the wall.
        if (hall.type == RoofType::Hip)
            for (auto [c, s] : {std::pair{hallAt, &hall}, {wingAt, &wing}})
                for (auto side : kWallSides)
                    if (s == &hall || (wingW > 0 && side != WallSide::Right))
                        wall_frame(masonry.offset(c.x, c.y, 0), *s, side).box({0, s->eave_z - .2f, .03f}, {(int(side) % 2 ? s->depth : s->width) + .13f, .07f, .075f}, cast, .012f);
    }

    // Stuccoed stack with a vented cap under its own little tiled roof.
    void flue(Frame roof, float seat, float top) {
        RoofSpec shaft{.type = RoofType::Flat, .width = 1.04f, .depth = .72f, .eave_z = top, .ridge_z = top};
        auto f = walls.local(roof.xf).as(kit.parts.chimney);
        for (auto side : kWallSides) elevation(wall_frame(f, shaft, side), kit.seed.child("flue", int(side)), WallArea::rectangle({{int(side) % 2 ? -.36f : -.52f, seat - .8f}, {int(side) % 2 ? .36f : .52f, top}}), {}, 0);
        auto t = masonry.local(roof.xf).as(kit.parts.chimney).offset(0, 0, top);
        t.offset(0, 0, seat - top).box({}, {1.2f, .9f, .16f}, bedding, .03f);
        t.box({0, 0, .03f}, {1.2f, .88f, .09f}, cast, .02f);
        for (float x : {-.44f, 0.f, .44f})
            for (float y : {-.28f, .28f}) t.box({x, y, .22f}, {.15f, .15f, .3f}, kit.mat.wall, .012f);
        t.box({0, 0, .2f}, {.7f, .3f, .3f}, kit.mat.dark);
        t.box({0, 0, .4f}, {1.16f, .84f, .07f}, cast, .015f);
        RoofSpec hood{.type = RoofType::Gable, .width = 1.04f, .depth = .76f, .eave_z = .5f, .ridge_z = .69f, .overhang = .1f, .rake = .08f};
        hood.covering = Covering::Smooth;
        t.poly({{-.6f, .48f, .45f}, {-.6f, 0, .69f}, {-.6f, -.48f, .45f}}, bedding);
        t.poly({{.6f, -.48f, .45f}, {.6f, 0, .69f}, {.6f, .48f, .45f}}, bedding);
        tiles.lay(t.as(kit.parts.roof), hood, kit.seed.child("flue hood"));
    }

    void pave(Rect2D r, float z, Seed key) {
        Prototype paver;
        paver.name = "Saltillo paver";
        paver.meshes.push_back(geom_ops::make_beveled_box({.152f, .152f, .02f}, .007f, saltillo, court));
        auto& g = kit.asset.instances[kit.repeat(std::move(paver))];
        for (int i = 0; r.lo.x + .316f * (i + 1) <= r.hi.x + .01f; ++i)
            for (int j = 0; r.lo.y + .316f * (j + 1) <= r.hi.y + .01f; ++j) {
                Rng q(key.child("tile", i * 200 + j));
                float dz = q.range(-.005f, .005f), tone = q.range(.72f, 1.2f), yaw = q.range(-.01f, .01f), tilt = q.range(-.012f, .012f), green = q.range(.92f, 1.1f);
                Vec3 c{r.lo.x + .316f * (i + .5f), r.lo.y + .316f * (j + .5f), z - .02f + dz};
                InstanceState st;
                st.tint_scale = Vec3{tone, tone * green, tone * 1.02f} * (1 + .35f * fbm({c.x * .6f, c.y * .6f, 3}, 3));
                st.weathering = kit.wear * .5f;
                g.add(Mat4::translation(c) * Mat4::rotation_z(yaw) * Mat4::rotation_x(tilt), st);
            }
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
        bool flower = kit.env.season > .2f && kit.env.season < .9f;
        MaterialId vine = leaf(m, "bougainvillea_leaf", {.045f, .092f, .026f}, .47f, {.04f, .09f, .015f});
        if (arches) {
            // Trained up the left-hand pier and along the arcade eave.
            MaterialId bract = leaf(m, "bougainvillea_bract", {.46f, .028f, .16f}, .58f, {.3f, .02f, .1f});
            size_t climber = shoot("Bougainvillea shoot", vine, bract, flower ? .85f : .05f, 46, .4f, {.04f, .055f});
            auto stems = kit.group("Vine stems", plants);
            float x = arcadeAt.x + arcadeW / 2 + .15f, y = p.depth / 2 + p.porch_depth + .1f, top = porch.eave_z;
            const std::array<Vec3, 8> path{Vec3{x + .07f, y + .06f, -.1f}, {x, y, .22f * top}, {x + .05f, y, .47f * top}, {x - .05f, y + .02f, .72f * top}, {x - .25f, y + .15f, top - .25f}, {x - .95f, y + .26f, top - .04f}, {x - 1.65f, y + .3f, top}, {x - std::min(2.45f, arcadeW - .5f), y + .32f, top - .04f}};
            for (int i = 0; i < 7; ++i) {
                stems.rod(path[i], path[i + 1], .034f - .0035f * i, mat_id(B::PonderosaBarkFissure), 7);
                for (int k = 0; k < (i < 2 ? 6 : 74); ++k) {
                    Rng r(kit.seed.child("cane", i).child(k));
                    float t = r.uniform(), reach = (i < 3 ? .2f : .34f) * std::sqrt(r.uniform()), droop = r.range(-.8f, .6f);
                    Vec3 d = r.unit_sphere();
                    d.y = std::abs(d.y);
                    sprout(climber, r, lerp(path[i], path[i + 1], t) + d * reach + Z * (.03f * i), d + Y * .5f + Z * droop, 1, 1);
                }
            }
        }
        if (p.site_context <= .01f) return;
        MaterialId red = leaf(m, "geranium_petal", {.36f, .009f, .008f}, .5f, {.12f, .004f, .003f});
        MaterialId olive = leaf(m, "rosemary_leaf", {.075f, .1f, .062f}, .43f, {.02f, .03f, .012f});
        MaterialId terracotta = finish(m, B::WeatheredRedBrick, "terracotta", {.265f, .099f, .037f}, .36f, .84f, D::BrickMasonry, .16f, 26);
        size_t geranium = shoot("Geranium shoot", vine, red, flower ? .5f : 0, 34, .2f, {.05f, .05f});
        size_t rosemary = shoot("Rosemary shoot", olive, olive, 0, 60, .26f, {.009f, .035f});
        auto jars = kit.group("Terracotta jars", plants);
        constexpr std::array<Vec2, 9> profile{{{.13f, 0}, {.17f, .06f}, {.235f, .2f}, {.255f, .32f}, {.225f, .42f}, {.2f, .455f}, {.245f, .47f}, {.245f, .51f}, {.2f, .51f}}};
        float edge = p.depth / 2 + (arches ? p.porch_depth : 0) + .7f, half = arches ? std::min(2.1f, arcadeW / 2) : 1.3f, x = arches ? arcadeAt.x : hallAt.x;
        int id = 0;
        for (Vec4 q : {Vec4{x - half, edge, .02f, 1.15f}, {x + half, edge, .02f, 1.15f}, {x - half - .5f, edge + .5f, .02f, .8f}}) {
            auto jar = jars.local(Mat4::translation(q.xyz()) * Mat4::scale(q.w));
            jar.lathe(profile, terracotta, 28);
            jar.rod({0, 0, .42f}, {0, 0, .47f}, .2f, mat_id(B::DampSoil), 20);
            mound(geranium, kit.seed.child("pot", id++), q.xyz() + Z * (.47f * q.w + .06f), Vec3{.26f, .26f, .3f} * q.w, 34, .95f);
        }
        float hx = p.width / 2 + .45f, hy = p.depth / 2 + .45f;
        for (Vec3 q : {Vec3{hallAt.x + hallW / 2 - 1, hy, .55f}, {-hx + 1, hy - .2f, .5f}, {-hx + 2.1f, hy - .2f, .6f}, {-hx, 1, .5f}, {-hx, -.5f * hy, .55f}, {hx, .3f * hy, .5f}})
            mound(rosemary, kit.seed.child("shrub", id++), {q.x, q.y, .05f}, Vec3{1, .85f, 1.05f} * q.z, 210, 1.15f);
    }

    void ground() {
        Rect2D house{{-p.width / 2, -p.depth / 2}, {p.width / 2, p.depth / 2}}, front{{arcadeAt.x - arcadeW / 2, p.depth / 2 - .5f}, {arcadeAt.x + arcadeW / 2, p.depth / 2 + p.porch_depth}};
        add_foundation_skirt(kit, house, -.08f, .9f, -.01f, cast);
        add_flatten_cutout(kit.asset, house, 0, .5f, lerpf(1.2f, 3.4f, p.site_context));
        if (arches) add_flatten_cutout(kit.asset, front, 0, .5f, lerpf(1.2f, 3.4f, p.site_context));
        add_feathered_apron(kit, house, {.margin = 1.6f, .cell = .09f, .grass = .35f});
        if (p.site_context > .01f) {
            float y = front.hi.y + (arches ? .3f : .1f), deep = 3.2f * p.site_context;
            Rect2D yard{{front.lo.x - .2f, y}, {std::min(front.lo.x + 10.6f, p.width / 2 + .4f), y + deep}};
            if (!arches) yard = {{house.lo.x, house.hi.y + .1f}, {house.hi.x, house.hi.y + deep}};
            pave(yard, .03f, kit.seed.child("court"));
            kit.group("Mortar bed", court).box({yard.center().x, yard.center().y, -.075f}, {yard.size().x, yard.size().y, .15f}, bedding);
            if (arches) add_flatten_cutout(kit.asset, yard, 0, .2f, 2);
        }
        auto& t = kit.asset.terrain_hint;
        t.preferred_target_z = .5f * p.eave_height;
        t.preferred_camera_dist = 1.4f * p.width;
        t.patch_radius = 25 + 2 * p.width;
        t.accent_radius = 10 + p.width;
        t.accent_material = t.ground_material;
        t.grass_density = 16;
        t.slope_deg = 1.6f;
        t.relief_amplitude = .5f;
    }

    bool build() {
        // The regional palette replaces the neutral slots that the shared assemblies draw from.
        repaint(m, kit.mat.concrete, {.36f, .30f, .215f}, .42f);
        repaint(m, kit.mat.timber, {.082f, .046f, .027f}, .21f);
        repaint(m, kit.mat.board, {.095f, .055f, .033f}, .23f);
        repaint(m, kit.mat.door, {.105f, .052f, .026f}, .24f);
        scrolls.name = "Forged scrolls";
        scrolls.type = CurveSet::CurveType::RoundBSpline;
        scrolls.material = iron;
        scrolls.part = ironwork;
        massing();
        range(walls.offset(hallAt.x, hallAt.y, 0), hall, true);
        if (wingW > 0) range(walls.offset(wingAt.x, wingAt.y, 0), wing, false);
        loggia();
        roofs();
        limewash();
        planting();
        ground();
        if (!scrolls.empty()) kit.asset.curves.push_back(std::move(scrolls));
        Vec2 end{arcadeAt.x + arcadeW / 2, p.depth / 2 + p.porch_depth};
        std::vector<Rect2D> clear;
        if (arches) clear.push_back({{arcadeAt.x - arcadeW / 2 - .3f, p.depth / 2 - .2f}, end + Vec2(.3f, .8f)});
        dress_facade(kit, {.sheltered = arches > 0, .eave = wingW > 0 ? wing.eave_z : p.eave_height, .front = p.depth / 2, .keep_clear = clear,
                           .plain_front = false, .plain_sides = wingW <= 0});
        return kit.finish(950 * p.width * p.depth * p.stories);
    }
};

bool generate(Seed seed, const AssetParams& in, const EnvState& env, AssetGeometry& out) {
    out = {};
    out.asset_name = "spanish_stucco_villa";
    out.category = "building.residential";
    auto p = StructureParams::from_asset_params(
        in, {.width = 14.1f, .depth = 7.7f, .stories = 2, .eave_height = 6.25f, .roof_pitch_deg = 20.3f, .roof_type = RoofType::Hip, .wing_ratio = .39f,
             .porch_depth = 2.8f, .foundation_height = .42f, .wall_material = "ochre_lime_stucco", .roof_material = "mission_tile_clay",
             .trim_material = "oiled_walnut", .window_ratio = .15f, .roof_chimney = 1},
        {.width = {5, 45}, .depth = {4.5f, 25}, .stories = {1, 4}, .eave_height = {2.6f, 16}});
    Vec3 lime{.43f, .24f, .095f};
    if (p.style == "white") lime = {.63f, .59f, .51f};
    if (p.style == "rose") lime = {.45f, .235f, .16f};
    MaterialKit native(out);
    finish(native, B::LimeMortar, "ochre_lime_stucco", lime, .25f + .6f * lime.x, .9f, D::StuccoTrowel, .16f, 21);
    finish(native, B::WeatheredRedBrick, "mission_tile_clay", {.265f, .099f, .037f}, .36f, .84f, D::BrickMasonry, .16f, 26);
    finish(native, B::WeatheredTimber, "oiled_walnut", {.105f, .052f, .026f}, .24f, .55f, D::WoodGrain, .12f, 30);
    // The villa builds its own stack, so the shared clutter must not add a brick one.
    bool chimney = Rng(seed.child("chimney?")).chance(p.roof_chimney);
    p.roof_chimney = 0;
    // The entrance stands in the middle of the arcade.
    float hall = p.wing_ratio * p.width > 1.2f ? p.width / (1 + p.wing_ratio) : p.width;
    float arcade = p.porch_depth > .8f ? std::max(1, int(.66f * hall / 1.6f)) * 1.6f + .2f : hall;
    p.native_door = .5f - ((p.width - hall) / 2 + (arcade - hall) / 2) / p.width;
    StructureKit kit(out, p, seed, env);
    return Villa{.kit = kit, .stucco = covering_of(p.wall_material) == Covering::Smooth,
                 .tiled = p.roof_material == "mission_tile_clay" || covering_of(p.roof_material) == Covering::BarrelTile, .chimney = chimney}.build();
}
} // namespace

SIERRA_DEFINE_ASSET("spanish_stucco_villa", "building.residential",
                    "Spanish Revival villa with ochre stucco, barrel-tile roofs, an arched loggia and a tiled court", generate)
