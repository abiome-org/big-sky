#include "sierra/geom_ops.hpp"
#include "sierra/plugin.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <tuple>
#include <utility>
#include <vector>

namespace {
using namespace sierra;
using B = BuiltinMaterial;
using geom_ops::append_mesh;
constexpr Vec3 X{1, 0, 0}, Y{0, 1, 0}, Z{0, 0, 1};
constexpr std::array<float, 2> sides{-1.f, 1.f};

Mat4 at(float x, float y, float z) {
    return Mat4::translation({x, y, z});
}
Vec3 radial(float a) {
    return {std::cos(a), std::sin(a), 0};
}
Vec3 turned(Vec3 v, Vec3 axis, float a) {
    return Mat4::rotation_axis(axis, a).transform_vector(v);
}

// Shop floor for one mesh. Every member is placed in the local frame, so
// assemblies can be drawn upright and tilted or mirrored as a whole.
struct Fab {
    Mesh& mesh;
    PartId part;
    InstanceGroup& bolts;
    Mat4 frame{};

    Fab local(const Mat4& xf) const { return {mesh, part, bolts, frame * xf}; }
    Fab as(PartId id) const { return {mesh, id, bolts, frame}; }
    Fab facing(Vec3 p, Vec3 dir) const {
        auto f = Basis::from_normal(normalize(dir));
        return local(Mat4::from_basis(f.tangent, f.bitangent, f.normal, p));
    }
    // X runs from a to b, Z stays as close to `up` as the member allows.
    Fab along(Vec3 a, Vec3 b, Vec3 up = Z) const {
        Vec3 u = normalize(b - a);
        if (std::abs(dot(u, normalize(up))) > .999f) up = std::abs(u.x) < .9f ? X : Y;
        Vec3 v = normalize(cross(up, u));
        return local(Mat4::from_basis(u, v, cross(u, v), (a + b) * .5f));
    }
    void box(Vec3 p, Vec3 size, MaterialId mat, float bevel = 0, float tint = 0) const {
        append_mesh(mesh, geom_ops::make_beveled_box(size * .5f, bevel, mat, part), frame * Mat4::translation(p), tint);
    }
    void beam(Vec3 a, Vec3 b, float w, float h, MaterialId mat, Vec3 up = Z, float bevel = 0) const {
        along(a, b, up).box({}, {length(b - a), w, h}, mat, bevel);
    }
    void ibeam(Vec3 a, Vec3 b, float h, float w, MaterialId mat, Vec3 up = Z) const {
        auto s = along(a, b, up);
        float run = length(b - a), t = std::max(.008f, h * .055f);
        s.box({}, {run, t * .7f, h - t}, mat);
        for (float k : sides) s.box(Z * (k * (h - t) * .5f), {run, w, t}, mat, t * .22f);
    }
    void drum(float r0, float r1, float lo, float hi, MaterialId mat, int n = 24) const {
        append_mesh(mesh, geom_ops::make_cylinder(r0, r1, hi - lo, n, 1, mat, part), frame * at(0, 0, lo));
    }
    void tube(Vec3 a, Vec3 b, float r, MaterialId mat, int n = 10) const {
        facing(a, b - a).drum(r, r, 0, length(b - a), mat, n);
    }
    void sleeve(Vec3 a, Vec3 b, float inner, float outer, MaterialId mat, int n = 32) const {
        auto f = facing(a, b - a);
        append_mesh(mesh, geom_ops::make_hollow_cylinder(inner, outer, length(b - a), n, 1, mat, part), f.frame);
    }
    // Revolve (radius, height) stations about Z. Neighboring facets blend
    // unless the profile turns sharply, which keeps machined shoulders crisp.
    void lathe(const std::vector<Vec2>& p, MaterialId mat, int n = 32) const {
        Mesh m;
        m.default_material = mat;
        m.default_part = part;
        std::vector<Vec2> facet(p.size() - 1);
        for (size_t j = 0; j + 1 < p.size(); ++j) {
            Vec2 d = p[j + 1] - p[j];
            float l = std::max(1e-7f, length(d));
            facet[j] = {d.y / l, -d.x / l};
        }
        float run = 0;
        for (size_t j = 0; j + 1 < p.size(); ++j) {
            float step = length(p[j + 1] - p[j]);
            for (size_t e : {size_t(0), size_t(1)}) {
                Vec2 q = p[j + e], normal = facet[j];
                size_t other = e ? j + 1 : j - 1;
                if (other < facet.size() && dot(facet[other], normal) > .72f) normal = normal + facet[other];
                for (int i = 0; i <= n; ++i) {
                    Vec3 d = radial(i == n ? 0 : kTwoPi * i / n);
                    m.positions.push_back(d * q.x + Z * q.y);
                    m.normals.push_back(normalize(d * normal.x + Z * normal.y));
                    m.uvs.push_back({float(i) / n, run + e * step});
                }
            }
            run += step;
            uint32_t base = m.positions.size() - 2 * (n + 1);
            for (int i = 0; i < n; ++i) {
                uint32_t a = base + i, b = a + 1, d = a + n + 1, c = d + 1;
                if (p[j].x > 0) m.indices.insert(m.indices.end(), {a, b, c});
                if (p[j + 1].x > 0) m.indices.insert(m.indices.end(), {a, c, d});
            }
        }
        geom_ops::compute_tangents(m);
        append_mesh(mesh, m, frame);
    }
    void torus(float major, float minor, MaterialId mat, int n = 32, int k = 8) const {
        std::vector<Vec3> path;
        for (int i = 0; i <= n; ++i) path.push_back(radial(kTwoPi * i / n) * major);
        hose(path, minor, mat, k, false);
    }
    // Rings along a polyline whose stations are already smooth.
    void hose(const std::vector<Vec3>& path, float r, MaterialId mat, int n = 12, bool caps = true) const {
        Mesh m;
        m.default_material = mat;
        m.default_part = part;
        Vec3 u;
        float run = 0;
        for (size_t j = 0; j < path.size(); ++j) {
            Vec3 d = normalize(path[std::min(j + 1, path.size() - 1)] - path[j ? j - 1 : 0]);
            if (length(path.front() - path.back()) < 1e-5f && (j == 0 || j + 1 == path.size()))
                d = normalize(path[1] - path[path.size() - 2]);
            u = j ? normalize(u - d * dot(u, d)) : Basis::from_normal(d).tangent;
            Vec3 v = cross(d, u);
            if (j) run += length(path[j] - path[j - 1]);
            for (int i = 0; i <= n; ++i) {
                Vec3 q = radial(i == n ? 0 : kTwoPi * i / n);
                Vec3 out = u * q.x + v * q.y;
                m.positions.push_back(path[j] + out * r);
                m.normals.push_back(out);
                m.uvs.push_back({float(i) / n, run});
                if (!j || i == n) continue;
                uint32_t c = m.positions.size() - 1, a = c - n - 1;
                m.indices.insert(m.indices.end(), {a, a + 1, c + 1, a, c + 1, c});
            }
        }
        geom_ops::compute_tangents(m);
        append_mesh(mesh, m, frame);
        if (!caps) return;
        facing(path.front(), path.front() - path[1]).drum(r, r * .92f, -.001f, .003f, mat, n);
        facing(path.back(), path.back() - path[path.size() - 2]).drum(r, r * .92f, -.001f, .003f, mat, n);
    }
    // Straight runs joined by true circular bends of the given center radius.
    void pipe(const std::vector<Vec3>& p, float r, MaterialId mat, float bend = 0, int n = 16) const {
        if (bend <= 0) bend = r * 3;
        std::vector<Vec3> path{p.front()};
        for (size_t i = 1; i + 1 < p.size(); ++i) {
            Vec3 a = normalize(p[i] - p[i - 1]), b = normalize(p[i + 1] - p[i]);
            float turn = std::acos(clampf(dot(a, b), -1, 1));
            if (turn < .01f) continue;
            float room = .49f * std::min(length(p[i] - p[i - 1]), length(p[i + 1] - p[i]));
            float cut = std::min(bend * std::tan(turn * .5f), room);
            float radius = cut / std::tan(turn * .5f);
            Vec3 inward = normalize(b - a * dot(a, b)), axis = normalize(cross(a, b));
            Vec3 hub = p[i] - a * cut + inward * radius;
            int steps = std::max(3, int(std::ceil(turn / .2f)));
            for (int k = 0; k <= steps; ++k) path.push_back(hub + turned(-inward * radius, axis, turn * k / steps));
        }
        path.push_back(p.back());
        hose(path, r, mat, n);
    }
    void bolt(Vec3 p, Vec3 normal, float size = 1) const {
        auto f = Basis::from_normal(normalize(normal));
        InstanceState st;
        st.part_override = part;
        bolts.add(frame * Mat4::from_basis(f.tangent, f.bitangent, f.normal, p) * Mat4::scale(size), st);
    }
    // Mating pair of weld-neck flanges with a gasket gap and through studs.
    void flange(Vec3 p, Vec3 dir, float r, MaterialId mat, int studs = 8) const {
        auto f = facing(p, dir);
        float rim = r * 1.42f + .035f, t = .022f + r * .16f;
        f.lathe({{r, -t - r * .75f}, {r * 1.16f, -t}, {rim, -t}, {rim, -.003f}, {0, -.003f}}, mat, 28);
        f.lathe({{0, .003f}, {rim, .003f}, {rim, t}, {r * 1.16f, t}, {r, t + r * .75f}}, mat, 28);
        f.drum(r * 1.2f, r * 1.2f, -.003f, .003f, mat, 20);
        float hole = (rim + r * 1.16f) * .5f;
        for (int i = 0; i < studs; ++i) {
            Vec3 q = radial(kTwoPi * (i + .5f) / studs) * hole;
            float s = std::min(1.15f, (rim - r * 1.16f) * 17);
            f.bolt(q + Z * t, Z, s);
            f.bolt(q - Z * t, -Z, s);
        }
    }
    // Bolted blind closing off a nozzle.
    void blind(Vec3 p, Vec3 dir, float r, MaterialId mat, int studs) const {
        auto f = facing(p, dir);
        float rim = r * 1.42f + .035f, t = .022f + r * .16f;
        f.lathe({{r, -t - r * .5f}, {r * 1.16f, -t}, {rim, -t}, {rim, -.003f}, {0, -.003f}}, mat, 36);
        f.lathe({{0, .003f}, {rim, .003f}, {rim, t}, {0, t}}, mat, 36);
        for (int i = 0; i < studs; ++i) {
            Vec3 q = radial(kTwoPi * (i + .5f) / studs) * ((rim + r * 1.16f) * .5f);
            f.bolt(q + Z * t, Z, 1.15f);
            f.bolt(q - Z * t, -Z, 1.15f);
        }
    }
    void handwheel(Vec3 p, Vec3 dir, float r, MaterialId mat) const {
        auto f = facing(p, dir);
        f.torus(r, r * .075f, mat, 28, 8);
        f.drum(r * .2f, r * .17f, -r * .12f, r * .14f, mat, 14);
        for (int i = 0; i < 5; ++i) {
            Vec3 d = radial(kTwoPi * i / 5);
            f.tube(d * (r * .1f), d * r, r * .055f, mat, 6);
        }
    }
    // Flanged rising-stem gate valve centered at p with its bore along `axis`.
    void gate(Vec3 p, Vec3 axis, Vec3 up, float r, MaterialId body, MaterialId wheel, float reach = 1) const {
        axis = normalize(axis);
        up = normalize(up);
        float half = r * 2.1f + .05f;
        auto f = facing(p, axis);
        f.lathe({{r * 1.05f, -half}, {r * 1.2f, -half * .62f}, {r * 1.55f, -half * .4f}, {r * 1.6f, 0},
                 {r * 1.55f, half * .4f}, {r * 1.2f, half * .62f}, {r * 1.05f, half}}, body, 24);
        for (float s : sides) flange(p + axis * (s * half), axis, r, body);
        auto g = facing(p, up);
        float top = r * 2.5f;
        g.lathe({{r * 1.45f, 0}, {r * 1.38f, top * .72f}, {r * 1.75f, top * .74f}, {r * 1.75f, top}, {r * .9f, top + .004f},
                 {r * .62f, top + r * .8f}, {r * .74f, top + r * .82f}, {r * .74f, top + r * 1.05f}, {0, top + r * 1.05f}},
                body, 24);
        for (int i = 0; i < 6; ++i) g.bolt(radial(kTwoPi * i / 6) * (r * 1.4f) + Z * top, Z, std::min(1.f, r * 11));
        float yoke = top + r * (1.6f + 1.5f * reach);
        for (float s : sides) g.beam({s * r * .62f, 0, top + r * .8f}, {s * r * .36f, 0, yoke}, r * .32f, r * .2f, body, Y);
        g.drum(r * .55f, r * .5f, yoke - r * .15f, yoke + r * .25f, body, 14);
        g.drum(r * .16f, r * .16f, top, yoke + r * 1.5f, body, 10);
        g.handwheel(Z * (yoke + r * .42f), Z, r * 1.75f + .03f, wheel);
    }
    void gauge(Vec3 p, Vec3 up, Vec3 face, float r, MaterialId brass, MaterialId rim, MaterialId dial) const {
        Vec3 c = p + up * (r * 2.3f);
        tube(p, c, r * .16f, brass, 8);
        tube(p + up * (r * .4f), p + up * (r * .8f), r * .3f, brass, 6);
        auto f = facing(c, face);
        f.drum(r, r, -r * .42f, r * .3f, rim, 24);
        f.drum(r * .86f, r * .86f, r * .3f, r * .33f, dial, 24);
        f.sleeve(Z * (r * .28f), Z * (r * .42f), r * .86f, r * 1.05f, rim, 24);
        f.beam({-r * .15f, -r * .12f, r * .36f}, {r * .5f, r * .38f, r * .36f}, r * .08f, r * .03f, rim);
    }
    // Open bar grating framed by a channel, spanning local XY.
    void grating(Vec3 lo, Vec3 hi, MaterialId mat, float pitch = .055f) const {
        Vec3 size = hi - lo, c = (lo + hi) * .5f;
        int nx = std::max(2, int(size.x / pitch)), ny = std::max(2, int(size.y / .14f));
        for (int i = 0; i <= nx; ++i) box({lo.x + size.x * i / nx, c.y, hi.z - .016f}, {.006f, size.y, .032f}, mat);
        for (int i = 0; i <= ny; ++i) box({c.x, lo.y + size.y * i / ny, hi.z - .004f}, {size.x, .008f, .007f}, mat);
        for (float s : sides) {
            box({c.x + s * size.x * .5f, c.y, hi.z - .045f}, {.012f, size.y, .1f}, mat);
            box({c.x, c.y + s * size.y * .5f, hi.z - .045f}, {size.x, .012f, .1f}, mat);
        }
    }
};

struct Site {
    AssetGeometry& out;
    Seed seed;
    const AssetParams& params;
    const EnvState& env;
    float wear = saturate(.72f * env.weathering + .4f * env.age - .02f);
    PartId stonePart = out.register_part("Crushed stone surfacing", "ground.gravel");
    PartId weeds = out.register_part("Volunteer grasses", "vegetation.grass");
    InstanceGroup bolts;

    MaterialId finish(const char* name, Vec3 rgb, float nir, float rough, float metal = 0, Vec3 tint = {.105f, .052f, .026f}) {
        auto m = out.custom_materials.get(mat_id(B::GalvanizedSteel));
        m.name = name;
        m.reflectance = Spectrum12::from_rgb_and_nir(rgb, nir);
        m.roughness = rough;
        m.metallic = metal;
        m.mat_class = metal > .5f ? MaterialClass::Conductor : MaterialClass::OpaqueDielectric;
        m.anisotropy = metal > .5f ? .2f : 0;
        m.bump_strength = metal > .5f ? .05f : .03f;
        m.thermal_emissivity = metal > .5f ? .35f : .91f;
        m.weathering_tint = tint;
        return out.custom_materials.register_material(m);
    }
    MaterialId concrete(const char* name, Vec3 rgb, float nir) {
        // Traffic keeps slabs scoured, so use the aggregate and hairline
        // crack relief instead of the moss response of sheltered castings.
        auto m = out.custom_materials.get(mat_id(B::WeatheredConcrete));
        m.name = name;
        m.reflectance = Spectrum12::from_rgb_and_nir(rgb, nir);
        m.micro_detail = MicroDetailType::AsphaltPaving;
        m.bump_strength = .15f;
        m.weathering_tint = {.075f, .062f, .048f};
        return out.custom_materials.register_material(m);
    }
    MaterialId oxide = finish("mill_oxide", {.115f, .052f, .03f}, .16f, .78f, .12f);
    MaterialId zinc = finish("weathered_zinc", {.215f, .225f, .228f}, .23f, .5f, .68f, {.16f, .13f, .1f});
    MaterialId bright = finish("machined_steel", {.42f, .41f, .39f}, .46f, .27f, .93f);
    MaterialId black = finish("black_enamel", {.021f, .022f, .023f}, .03f, .46f, 0, {.043f, .031f, .022f});
    MaterialId yellow = finish("safety_yellow", {.49f, .235f, .008f}, .53f, .45f);
    MaterialId red = finish("valve_red", {.33f, .031f, .022f}, .46f, .43f);
    MaterialId white = finish("chalked_white", {.46f, .45f, .415f}, .52f, .5f);
    MaterialId slab = concrete("broomed_concrete", {.2f, .183f, .155f}, .235f);

    Site(AssetGeometry& asset, Seed s, const AssetParams& p, const EnvState& e) : out(asset), seed(s), params(p), env(e) {
        out.meshes.reserve(96); // Fab keeps references into this list.
        Prototype hex;
        hex.name = "Hex nut, washer and stud";
        Mesh& m = hex.meshes.emplace_back();
        m.default_material = zinc;
        append_mesh(m, geom_ops::make_cylinder(.021f, .021f, .004f, 10, 1, zinc), at(0, 0, -.001f));
        append_mesh(m, geom_ops::make_cylinder(.0165f, .0155f, .017f, 6, 1, oxide), at(0, 0, .003f));
        append_mesh(m, geom_ops::make_cylinder(.009f, .0085f, .013f, 6, 1, zinc), at(0, 0, .02f));
        bolts = repeated(std::move(hex));
    }
    InstanceGroup repeated(Prototype p) {
        InstanceGroup g;
        g.prototype_index = out.add_prototype(std::move(p));
        return g;
    }
    Fab group(const char* name, PartId part, Mat4 frame = {}) {
        auto& m = out.meshes.emplace_back();
        m.name = name;
        return {m, part, bolts, frame};
    }

    // Soaked-in leak over a level surface. The margin returns to the color of
    // the substrate, so the film feathers out instead of ending at a cut edge.
    void leak(Vec3 c, float size, MaterialId substrate, PartId part) {
        auto& m = out.meshes.emplace_back();
        m.name = "Leak stain";
        m.default_material = substrate;
        m.default_part = part;
        Vec3 shift = Rng(seed.child("leak", out.meshes.size())).unit_sphere() * 17;
        const auto& mat = out.custom_materials.get(substrate);
        Vec3 dry = mat.reflectance.to_linear_srgb();
        constexpr int n = 40;
        for (int j = 0; j <= n; ++j)
            for (int i = 0; i <= n; ++i) {
                Vec3 d{2.f * i / n - 1, 2.f * j / n - 1, 0}, p = c + d * (size * 1.7f);
                float ragged = length(d) * 1.7f + .75f * fbm(shift + p * 1.6f, 4) + .16f * gradient_noise(shift + p * 13);
                float edge = smoothstep(1.f, .8f, std::max(std::abs(d.x), std::abs(d.y)));
                float oil = edge * smoothstep(1.12f, .3f, ragged) * (.45f + .55f * wear);
                Vec3 rgb = lerp(dry, Vec3{.017f, .014f, .011f}, oil);
                m.positions.push_back(p);
                m.uvs.push_back({d.x, d.y});
                m.vertex_albedo.push_back({rgb.x, rgb.y, rgb.z, lerpf(mat.reflectance.nir_850nm(), .026f, oil)});
                SurfaceAttrs t;
                t.moisture = .3f * oil;
                m.attrs.push_back(t);
                if (!i || !j) continue;
                uint32_t e = m.positions.size() - 1, f = e - 1, b = e - n - 1, a = b - 1;
                m.indices.insert(m.indices.end(), {a, b, e, a, e, f});
            }
        geom_ops::compute_tangents(m);
    }

    Prototype tuft(Seed key, bool brush) {
        Prototype p;
        p.name = brush ? "Rabbitbrush" : "Bunchgrass";
        p.curves.resize(2);
        for (int i = 0; i < 2; ++i) {
            p.curves[i].part = weeds;
            p.curves[i].material = mat_id(i ? B::LiveGrass : B::DryGrass);
        }
        float growing = saturate(1 - 2.2f * std::abs(env.season - .4f)) * (.35f + .65f * env.moisture);
        for (int i = 0; i < (brush ? 150 : 90); ++i) {
            Rng r(key.child("blade", i));
            Vec2 bend = r.disk();
            Vec3 d{bend.x, bend.y, 0}, root = d * .05f - Z * .015f;
            float height = r.range(.12f, .38f), width = r.range(.0013f, .0031f);
            float lift = 1 - .6f * length_sq(d);
            Vec3 tip = root + height * (d * .75f + X * .12f + Z * lift);
            auto& c = p.curves[r.chance(.08f + .8f * growing)];
            float tint = r.range(-.85f, .7f);
            if (brush) {
                Vec3 fork = lerp(root, tip, .55f);
                c.add_strand({root, fork, tip * 1.2f}, {.0032f, .0022f, .0009f}, tint);
                for (int k = 0; k < 5; ++k) {
                    Vec3 leaf = r.unit_sphere() * .05f;
                    c.add_strand({fork, fork + leaf + Z * .06f}, {.003f, .0006f}, tint);
                }
            } else {
                c.add_strand({root, lerp(root, tip, .4f) + Z * .05f, tip}, {width, width * .8f, .00015f}, tint);
            }
        }
        return p;
    }

    // Surfacing course laid over the graded pad. Ragged toes sink into the
    // subgrade, so the lift never ends in a straight cut edge.
    void surfacing(Vec2 center, Vec2 half, Vec3 tone, const std::function<float(Vec3)>& spill,
                   const std::function<float(Vec3)>& ruts, const std::function<bool(Vec3)>& covered, int stones) {
        CutoutVolume cut;
        cut.center = {center.x, center.y, 0};
        cut.half_extents = {half.x + .25f, half.y + .25f, 1};
        cut.target_z = -.05f;
        cut.blend_width = 3;
        out.cutouts.push_back(cut);
        Vec3 shift = Rng(seed.child("soil")).unit_sphere() * 19;
        auto margin = [&](Vec3 p) {
            float edge = std::min(half.x - std::abs(p.x - center.x), half.y - std::abs(p.y - center.y));
            return edge + .95f * fbm(shift + p * .55f, 4) - .42f;
        };
        auto height = [&](Vec3 p) {
            float body = .014f * fbm(shift + p * .9f, 3) + .006f * gradient_noise(shift + p * 6) - .03f * ruts(p);
            return lerpf(-.17f, body - .006f, smoothstep(-.22f, .5f, margin(p))) + .05f * env.snow_load;
        };
        auto& m = out.meshes.emplace_back();
        m.name = "Compacted surfacing";
        m.default_part = stonePart;
        auto base = out.custom_materials.get(mat_id(B::GravelRoad));
        base.name = "caliche_surfacing";
        base.bump_strength = .55f;
        m.default_material = out.custom_materials.register_material(base);
        float step = std::max(.1f, std::sqrt(half.x * half.y * 4 / 30000));
        int nx = int(2 * half.x / step), ny = int(2 * half.y / step);
        for (int j = 0; j <= ny; ++j)
            for (int i = 0; i <= nx; ++i) {
                Vec3 p{center.x + half.x * (2.f * i / nx - 1), center.y + half.y * (2.f * j / ny - 1), 0};
                float broad = fbm(shift + p * .55f, 4), fine = gradient_noise(shift + p * 5.1f);
                float rut = ruts(p), oil = saturate(spill(p) * (1 + .9f * fine + .6f * broad)) * (.35f + .75f * wear);
                float fines = smoothstep(.1f, 1.3f, margin(p));
                Vec3 c = lerp(Vec3{.115f, .083f, .054f}, tone, .35f + .65f * fines) * (1 + .3f * broad + .13f * fine - .2f * rut);
                c = lerp(c, Vec3{.021f, .017f, .013f}, saturate(oil));
                m.vertex_albedo.push_back({c.x, c.y, c.z, lerpf(luminance(c) * 1.24f, .032f, saturate(oil))});
                SurfaceAttrs t;
                t.moisture = saturate(env.moisture * (.18f + .5f * rut) + .3f * saturate(oil));
                m.attrs.push_back(t);
                p.z = height(p);
                m.positions.push_back(p);
                m.uvs.push_back({p.x, p.y});
                if (!i || !j) continue;
                uint32_t d = m.positions.size() - 1, c0 = d - 1, b = d - nx - 1, a = b - 1;
                m.indices.insert(m.indices.end(), {a, b, d, a, d, c0});
            }
        geom_ops::compute_tangents(m);

        std::array<InstanceGroup, 6> rock;
        std::array<InstanceGroup, 5> grass;
        for (int i = 0; i < 6; ++i) {
            RockOptions o;
            o.part = stonePart;
            o.subdivisions = 1;
            o.material = mat_id(i % 3 ? B::GravelRoad : B::SierraGranite);
            Prototype p;
            p.name = "Crushed stone";
            p.meshes.push_back(geom_ops::make_displaced_rock(seed.child("stone", i), Vec3(1), o));
            rock[i] = repeated(std::move(p));
        }
        for (int i = 0; i < 5; ++i) grass[i] = repeated(tuft(seed.child("tuft", i), i > 2));
        for (int i = 0; i < stones; ++i) {
            Rng r(seed.child("scatter", i));
            float u = r.range(-1, 1), v = r.range(-1, 1);
            Vec3 p{center.x + u * half.x, center.y + v * half.y, 0};
            float size = .007f + .03f * std::pow(r.uniform(), 3.f), depth = r.range(-.3f, .35f);
            float tint = r.range(.5f, 1.25f), yaw = r.uniform() * kTwoPi, sy = r.range(.55f, .95f);
            int kind = r.range_int(0, 5);
            if (covered(p) || margin(p) < -.05f || !r.chance(.75f + gradient_noise(shift + p * 1.7f))) continue;
            InstanceState st;
            st.tint_scale = lerp(Vec3(tint), Vec3(.16f), saturate(spill(p)) * wear);
            p.z = height(p) + size * depth;
            rock[kind].add(Mat4::translation(p) * Mat4::rotation_z(yaw) * Mat4::scale({size, size * sy, size * .62f}), st);
        }
        float ring = 4 * (half.x + half.y);
        for (int i = 0; i < int(ring * 11); ++i) {
            Rng r(seed.child("verge", i));
            float s = r.uniform() * ring, in = std::abs(r.normal(0, .55f)) - .2f, yaw = r.uniform() * kTwoPi;
            float size = r.range(.45f, 1.25f), tint = r.range(.55f, 1.15f);
            int kind = r.range_int(0, 4);
            bool keep = r.chance((.36f + 1.1f * gradient_noise(shift + Vec3(s * .41f))) * (1 - .92f * env.burn_severity));
            Vec2 h = half;
            Vec3 p = s < 2 * h.x ? Vec3{s - h.x, h.y - in, 0}
                     : s < 4 * h.x ? Vec3{s - 3 * h.x, in - h.y, 0}
                     : s < 4 * h.x + 2 * h.y ? Vec3{h.x - in, s - 4 * h.x - h.y, 0}
                                             : Vec3{in - h.x, s - 4 * h.x - 3 * h.y, 0};
            p += Vec3{center.x, center.y, 0};
            if (!keep || covered(p)) continue;
            p.z = std::max(-.05f, height(p));
            InstanceState st;
            st.tint_scale = Vec3{tint, tint * .95f, tint * .82f};
            grass[kind].add(Mat4::translation(p) * Mat4::rotation_z(yaw) *
                            Mat4::scale({size, size, size * (1 - .6f * env.snow_load)}), st);
        }
        for (auto& g : rock)
            if (g.count()) out.instances.push_back(std::move(g));
        for (auto& g : grass)
            if (g.count()) out.instances.push_back(std::move(g));
        auto& hint = out.terrain_hint;
        hint.patch_radius = std::max(62.f, 4 * std::max(half.x, half.y));
        hint.ground_material = mat_id(B::SierraSoil);
        hint.accent_material = mat_id(B::SierraSoil);
        hint.accent_radius = std::max(half.x, half.y) + 3;
        hint.slope_deg = .9f;
        hint.relief_amplitude = .5f;
        hint.grass_density = 1.7f;
    }

    // Weathering follows exposure: splash near grade, sun and rain on open
    // steel, plus broad patches so long members never read as one flat tone.
    void complete(float mass) {
        if (bolts.count()) out.instances.push_back(std::move(bolts));
        geom_ops::populate_surface_attrs(out);
        Vec3 shift = Rng(seed.child("patina")).unit_sphere() * 23;
        for (auto& m : out.meshes) {
            for (size_t i = 0; i < m.positions.size() && m.default_part != stonePart; ++i) {
                Vec3 p = m.positions[i];
                auto& a = m.attrs[i];
                float patch = fbm(shift + p * 1.3f, 3) + .5f * gradient_noise(shift + p * 5);
                float splash = smoothstep(.7f, .02f, p.z);
                a.wear = saturate(a.wear + wear * (.42f + .75f * patch + .35f * splash + .3f * a.drip_factor));
                a.color_jitter = clampf(a.color_jitter + .3f * patch * (.4f + wear), -1, 1);
                a.moisture = saturate(a.moisture + env.moisture * (.12f + .3f * splash));
            }
            m.positions.shrink_to_fit();
            m.normals.shrink_to_fit();
            m.tangents.shrink_to_fit();
            m.uvs.shrink_to_fit();
            m.attrs.shrink_to_fit();
            m.indices.shrink_to_fit();
            m.face_materials.shrink_to_fit();
            m.face_parts.shrink_to_fit();
            m.vertex_albedo.shrink_to_fit();
        }
        for (auto& g : out.instances) {
            g.transforms.shrink_to_fit();
            g.states.shrink_to_fit();
        }
        out.bounds = geom_ops::compute_asset_bounds(out);
        out.estimated_mass_kg = mass;
    }
};

// Flowing gas well. Production leaves the tree toward +X through the wing and
// choke, is separated on the skid along -Y, metered, and buried at the fence.
struct WellPad : Site {
    using Site::Site;
    PartId tree = out.register_part("Christmas tree", "energy.wellhead");
    PartId valves = out.register_part("Tubing head and annulus valves", "energy.valve");
    PartId vessel = out.register_part("Two-phase separator", "energy.pressure_vessel");
    PartId line = out.register_part("Insulated flowlines", "energy.pipe");
    PartId skid = out.register_part("Separator skid and supports", "structure.frame");
    PartId tote = out.register_part("Chemical injection tote", "energy.chemical_tank");
    PartId tank = out.register_part("Produced liquids tank", "energy.tank");
    PartId berm = out.register_part("Steel containment", "infrastructure.containment");
    PartId fence = out.register_part("Chain-link fence and gate", "infrastructure.fence");
    PartId rtu = out.register_part("Telemetry mast and solar array", "energy.electrical");
    PartId base = out.register_part("Cellar and equipment slabs", "structure.foundation");
    PartId sign = out.register_part("Safety placards", "infrastructure.sign");

    MaterialId blue = finish("wellhead_blue", {params.get_float("color_r", .016f), params.get_float("color_g", .066f),
                                               params.get_float("color_b", .145f)}, .13f, .42f);
    MaterialId tan = finish("vessel_tan", {.265f, .225f, .165f}, .37f, .48f);
    MaterialId jacket = finish("aluminum_jacketing", {.37f, .38f, .385f}, .42f, .36f, .82f, {.2f, .18f, .15f});
    MaterialId grey = finish("instrument_grey", {.17f, .185f, .19f}, .22f, .47f);
    MaterialId green = finish("tank_green", {.026f, .052f, .036f}, .07f, .5f);
    MaterialId liner = finish("containment_liner", {.017f, .017f, .018f}, .025f, .5f);
    MaterialId crude = finish("oily_grime", {.021f, .017f, .013f}, .028f, .38f, 0, {.03f, .02f, .013f});
    MaterialId wire = finish("chain_link_wire", {.125f, .128f, .124f}, .15f, .58f, .3f);
    MaterialId poly = polymer();

    MaterialId polymer() {
        auto m = out.custom_materials.get(mat_id(B::DefaultNeutral));
        m.name = "translucent_hdpe";
        m.reflectance = Spectrum12::from_rgb_and_nir({.42f, .43f, .39f}, .47f);
        m.roughness = .42f;
        m.subsurface = .4f;
        m.density_kg_m3 = 950;
        m.combustibility = .4f;
        return out.custom_materials.register_material(m);
    }
    void insulated(Fab a, const std::vector<Vec3>& p, float r) const {
        a.pipe(p, r, jacket, r * 2.4f, 22);
        for (size_t i = 0; i + 1 < p.size(); ++i) {
            Vec3 u = normalize(p[i + 1] - p[i]);
            float run = length(p[i + 1] - p[i]), trim = r * 2.5f;
            for (float t = trim; t < run - trim * .8f; t += .62f) a.sleeve(p[i] + u * (t - .009f), p[i] + u * (t + .009f), r * .96f, r + .004f, bright, 24);
        }
    }

    void christmasTree() {
        auto a = group("Christmas tree", tree, at(-2.55f, .75f, 0));
        auto c = a.as(base);
        for (float s : sides) {
            c.box({s * .92f, 0, -.12f}, {.16f, 2.0f, .5f}, slab, .02f);
            c.box({0, s * .92f, -.12f}, {1.7f, .16f, .5f}, slab, .02f);
        }
        c.box({0, 0, -.3f}, {1.7f, 1.7f, .2f}, crude);
        for (float s : sides) c.grating({s < 0 ? -.84f : .2f, -.84f, .03f}, {s < 0 ? -.2f : .84f, .84f, .1f}, zinc, .05f);

        // Casing and tubing heads.
        auto v = a.as(valves);
        v.drum(.15f, .15f, -.2f, .22f, oxide, 32);
        v.lathe({{.155f, .16f}, {.2f, .2f}, {.2f, .38f}, {.16f, .42f}}, grey, 36);
        v.flange({0, 0, .47f}, Z, .15f, grey, 14);
        v.lathe({{.155f, .52f}, {.19f, .56f}, {.19f, .78f}, {.15f, .83f}}, blue, 36);
        v.flange({0, 0, .88f}, Z, .135f, blue, 14);
        for (float s : sides) {
            v.tube({0, 0, .3f}, {s * .3f, 0, .3f}, .042f, grey, 18);
            v.gate({s * .45f, 0, .3f}, X, Y, .042f, grey, red);
            v.tube({0, 0, .67f}, {0, s * .28f, .67f}, .042f, blue, 18);
            v.gate({0, s * .43f, .67f}, Y, Z, .042f, blue, red);
            v.tube({s * .6f, 0, .3f}, {s * .7f, 0, .3f}, .055f, oxide, 8);
        }
        v.tube({0, -.58f, .67f}, {0, -.67f, .67f}, .055f, oxide, 8);
        v.gauge({0, .62f, .7f}, Z, normalize(Vec3{.2f, 1, .15f}), .055f, oxide, black, white);

        // Paired masters, flow cross, wings, swab and cap with a tree gauge.
        constexpr float r = .062f;
        a.gate({0, 0, 1.16f}, Z, Y, r, blue, red, 1.15f);
        a.gate({0, 0, 1.55f}, Z, Y, r, blue, red, 1.15f);
        float cross = 1.89f;
        a.box({0, 0, cross}, {.27f, .27f, .27f}, blue, .035f);
        for (float s : sides) a.tube({0, 0, cross}, {s * .21f, 0, cross}, .08f, blue, 22);
        a.gate({.37f, 0, cross}, X, Y, .05f, blue, red);
        a.gate({-.37f, 0, cross}, X, Y, .05f, blue, red);
        a.lathe({{.09f, cross + .13f}, {.08f, cross + .2f}}, blue);
        a.gate({0, 0, cross + .37f}, Z, Y, r, blue, red);
        a.lathe({{.12f, cross + .57f}, {.135f, cross + .6f}, {.135f, cross + .69f}, {.075f, cross + .75f}, {.05f, cross + .85f}, {0, cross + .86f}},
                blue, 28);
        a.gauge({0, 0, cross + .85f}, Z, normalize(Vec3{.25f, 1, .12f}), .07f, oxide, black, white);
        a.tube({-.52f, 0, cross}, {-.62f, 0, cross}, .068f, oxide, 24);
        a.pipe({{-.62f, 0, cross}, {-.72f, 0, cross}, {-.72f, 0, cross + .1f}}, .014f, zinc);
        a.gauge({-.72f, 0, cross + .08f}, Z, Y, .05f, oxide, black, white);
        // Pneumatic surface safety actuator replaces the second wing wheel.
        a.flange({.62f, 0, cross}, X, .05f, blue, 8);
        a.box({.84f, 0, cross}, {.24f, .17f, .2f}, grey, .03f);
        auto s = a.local(at(.84f, 0, cross));
        s.lathe({{.07f, .09f}, {.05f, .14f}, {.05f, .26f}, {.15f, .28f}, {.165f, .3f}, {.165f, .5f}, {.15f, .53f}, {.03f, .54f}, {.03f, .64f}, {0, .64f}}, yellow, 36);
        // Adjustable choke turns the stream down to the flowline.
        a.flange({1.05f, 0, cross}, X, .05f, blue, 8);
        a.box({1.24f, 0, cross}, {.2f, .2f, .24f}, blue, .035f);
        a.tube({1.3f, 0, cross}, {1.56f, 0, cross}, .055f, blue, 20);
        a.handwheel({1.62f, 0, cross}, X, .1f, red);
        a.flange({1.24f, 0, cross - .22f}, Z, .05f, blue, 8);
        a.box({0, .143f, cross + .02f}, {.12f, .006f, .07f}, bright);
    }

    std::vector<Vec2> dished(float R, float L) const {
        std::vector<Vec2> p{{0, -L - R * .5f}};
        for (int i = 1; i <= 8; ++i) p.push_back({R * std::sin(kHalfPi * i / 8), -L - R * .5f * std::cos(kHalfPi * i / 8)});
        for (float t : {-.5f, 0.f, .5f}) p.push_back({R, L * t});
        for (int i = 8; i >= 0; --i) p.push_back({R * std::sin(kHalfPi * i / 8), L + R * .5f * std::cos(kHalfPi * i / 8)});
        return p;
    }

    void separator() {
        constexpr float R = .43f, L = 1.42f, zc = 1.32f;
        auto s = group("Separator skid", skid, at(1.55f, -1.85f, 0));
        for (float y : sides) {
            s.ibeam({-1.95f, y * .55f, .16f}, {1.95f, y * .55f, .16f}, .22f, .16f, tan);
            for (float x : sides) s.tube({x * 1.98f, y * .55f - .06f, .17f}, {x * 1.98f, y * .55f + .06f, .17f}, .05f, tan, 14);
        }
        for (float x : {-1.85f, -.95f, 0.f, .95f, 1.85f}) s.ibeam({x, -.55f, .16f}, {x, .55f, .16f}, .2f, .13f, tan);
        s.grating({-1.85f, -.5f, .2f}, {1.85f, .5f, .28f}, zinc, .06f);
        s.as(base).box({0, 0, -.06f}, {4.3f, 1.6f, .24f}, slab, .02f);
        for (float x : {-.95f, .95f}) {
            s.box({x, 0, .3f}, {.3f, .84f, .03f}, tan, .004f);
            s.box({x, 0, .62f}, {.028f, .66f, .64f}, tan);
            for (float y : {-.3f, .3f}) s.box({x, y, .6f}, {.26f, .022f, .6f}, tan);
            for (int i = -5; i < 5; ++i) {
                float t0 = i * .19f, t1 = (i + 1) * .19f;
                s.beam({x, R * std::sin(t0), zc - R * std::cos(t0)}, {x, R * std::sin(t1), zc - R * std::cos(t1)}, .24f, .022f, tan,
                       Vec3{0, std::sin(t0 + .09f), -std::cos(t0 + .09f)});
            }
        }
        auto a = s.as(vessel);
        a.local(at(0, 0, zc) * Mat4::rotation_y(kHalfPi)).lathe(dished(R, L), tan, 56);
        for (float x : {-L, 0.f, L}) a.sleeve({x - .008f, 0, zc}, {x + .008f, 0, zc}, R - .01f, R + .005f, tan, 56);
        // Nozzles: inlet at -X, gas outlet and relief on top, liquid dump below.
        for (auto [x, n] : {std::pair{-1.15f, .062f}, {1.1f, .062f}, {.35f, .036f}}) {
            a.tube({x, 0, zc + R - .03f}, {x, 0, zc + R + .13f}, n, tan, 22);
            a.flange({x, 0, zc + R + .18f}, Z, n, tan, 8);
        }
        // Relief valve with its spring bonnet and vent.
        auto v = s.as(valves).local(at(.35f, 0, zc + R + .24f));
        v.lathe({{.045f, 0}, {.075f, .03f}, {.075f, .13f}, {.045f, .15f}, {.045f, .34f}, {.03f, .37f}, {.03f, .42f}, {0, .42f}}, red, 22);
        v.pipe({{0, 0, .08f}, {0, -.2f, .08f}, {0, -.2f, .95f}}, .03f, grey, .07f);
        // Manway on the end head.
        a.tube({L + .15f, 0, zc}, {L + .33f, 0, zc}, .19f, tan, 30);
        a.blind({L + .37f, 0, zc}, X, .19f, tan, 14);
        // Level bridle, controller and gauges face the walkway.
        for (float z : {zc - .24f, zc + .26f}) {
            a.tube({-.35f, .3f, z}, {-.35f, .62f, z}, .017f, grey, 12);
            s.as(valves).gate({-.35f, .54f, z}, Y, -X, .015f, grey, black);
        }
        a.box({-.35f, .64f, zc}, {.055f, .05f, .66f}, grey, .008f);
        a.box({-.35f, .668f, zc}, {.022f, .008f, .54f}, white);
        a.box({.15f, .57f, zc - .1f}, {.2f, .22f, .27f}, grey, .035f);
        a.tube({.15f, .38f, zc - .1f}, {.15f, .5f, zc - .1f}, .04f, tan, 18);
        a.gauge({.72f, .36f, zc + .24f}, Z, Y, .07f, oxide, black, white);
        a.box({.75f, .445f, zc - .02f}, {.26f, .012f, .17f}, bright, .003f);
        // Indirect heater firetube box at the inlet end.
        a.tube({-L - .16f, 0, zc - .1f}, {-L - .42f, 0, zc - .1f}, .24f, grey, 32);
        for (int i = 0; i < 10; ++i) {
            Vec3 d = turned(Z, X, kTwoPi * i / 10) * .21f;
            a.bolt(Vec3{-L - .42f, 0, zc - .1f} + d, -X, 1);
        }
    }

    void flowlines() {
        auto a = group("Flowlines", line);
        float z = .62f, y = .75f, sy = -1.85f;
        insulated(a, {{-1.31f, y, 1.6f}, {-1.31f, y, z}, {-.6f, y, z}, {-.6f, sy, z}, {-.6f, sy + .02f, 2.45f}, {.4f, sy, 2.45f}, {.4f, sy, 1.99f}}, .085f);
        a.gate({-.6f, -.35f, z}, Y, Z, .055f, grey, red);
        // Gas outlet runs through the orifice meter and dives at the fence.
        insulated(a, {{2.65f, sy, 1.99f}, {2.65f, sy, 2.5f}, {2.65f, -3.15f, 2.5f}, {2.65f, -3.15f, .75f}, {1.5f, -3.15f, .75f}}, .085f);
        a.pipe({{1.5f, -3.15f, .75f}, {-2.6f, -3.15f, .75f}, {-2.6f, -3.15f, -.35f}}, .058f, grey, .2f, 22);
        a.flange({1.44f, -3.15f, .75f}, X, .058f, grey, 8);
        a.flange({-.2f, -3.15f, .75f}, X, .075f, grey, 12);
        a.box({-.2f, -3.15f, .93f}, {.1f, .24f, .22f}, grey, .015f);
        a.gate({.85f, -3.15f, .75f}, X, Z, .058f, blue, red);
        a.gate({-1.7f, -3.15f, .75f}, X, Z, .058f, blue, red);
        for (float s : sides) a.pipe({{-.2f + s * .06f, -3.15f, .83f}, {-.2f + s * .06f, -3.32f, 1.0f}, {-.2f + s * .06f, -3.32f, 1.3f}}, .008f, bright, .05f, 8);
        a.as(rtu).box({-.2f, -3.36f, 1.47f}, {.34f, .24f, .36f}, green, .03f);
        a.as(rtu).box({-.2f, -3.235f, 1.49f}, {.24f, .012f, .2f}, white);
        // Pipe stanchions on small pads.
        for (Vec3 p : {Vec3{-1.0f, y, z}, {-.6f, -.95f, z}, {-.6f, .15f, z}, {.35f, -3.15f, .75f}, {-1.15f, -3.15f, .75f}, {2.2f, -3.15f, .75f}}) {
            auto s = a.as(skid);
            s.box({p.x, p.y, (p.z - .1f) * .5f - .05f}, {.07f, .07f, p.z - .06f}, zinc, .004f);
            s.box({p.x, p.y, p.z - .1f}, {.17f, .17f, .025f}, zinc);
            s.as(base).box({p.x, p.y, -.04f}, {.36f, .36f, .24f}, slab, .02f);
        }
        // Liquid dump valve to the produced-water tank.
        a.pipe({{2.3f, sy, .92f}, {2.3f, sy, .5f}, {2.3f, -.55f, .5f}, {4.2f, -.55f, .5f}, {4.2f, .55f, .5f}}, .034f, zinc, .13f);
        a.gate({2.3f, -.95f, .5f}, Y, Z, .034f, grey, red);
        auto d = a.as(valves).local(at(3.1f, -.55f, .5f));
        d.lathe({{.05f, -.06f}, {.07f, 0}, {.05f, .08f}, {.025f, .12f}, {.025f, .24f}, {.14f, .27f}, {.14f, .3f}, {.09f, .36f}, {0, .37f}}, green, 28);
        // Supply gas tubing from the vessel to the controllers.
        a.pipe({{1.7f, -1.42f, 1.3f}, {1.7f, -1.1f, 1.3f}, {1.7f, -1.1f, .34f}, {2.9f, -1.1f, .34f}, {3.1f, -.6f, .82f}}, .008f, bright, .06f, 8);
    }

    void containment() {
        auto b = group("Containment berm", berm, at(3.35f, 1.95f, 0));
        // Interlocking corrugated wall sections with a rolled top edge.
        constexpr float hx = 1.35f, hy = 1.6f, h = .52f;
        for (float s : sides) {
            for (auto [run, off, turn] : {std::tuple{2 * hx, hy, s > 0 ? kPi : 0.f}, {2 * hy, hx, s * kHalfPi}}) {
                auto w = b.local(Mat4::rotation_z(turn) * at(0, -off, 0));
                Mesh m = geom_ops::make_corrugated_sheet(run, h + .1f, .016f, .155f, .003f, int(run * 48), 2, zinc, berm);
                // Turn the flutes so they run along the wall.
                append_mesh(b.mesh, m, w.frame * at(0, 0, h * .5f - .05f) * Mat4::rotation_x(kHalfPi));
                w.tube({-run * .5f, 0, h}, {run * .5f, 0, h}, .021f, zinc, 12);
                for (float t = -run * .5f; t <= run * .5f + .01f; t += run / 3) {
                    w.box({t, -.03f, h * .5f - .06f}, {.05f, .04f, h + .1f}, zinc, .004f);
                    w.bolt({t, -.05f, h * .72f}, -Y, .9f);
                }
            }
        }
        b.box({0, 0, .03f}, {2 * hx - .02f, 2 * hy - .02f, .06f}, liner);
        leak({3.0f, 2.35f, .064f}, .5f, liner, berm);
        chemicalTote(b.as(tote).local(at(-.42f, -.72f, .06f)));

        auto t = b.as(tank).local(at(.52f, .55f, .06f));
        t.drum(.68f, .68f, 0, 1.72f, green, 52);
        for (float z : {.02f, .58f, 1.15f, 1.7f}) t.sleeve(Z * (z - .012f), Z * (z + .012f), .67f, .69f, green, 52);
        t.lathe({{.71f, 1.71f}, {.71f, 1.735f}, {.12f, 1.9f}, {.12f, 2.0f}, {.17f, 2.0f}, {.17f, 2.05f}, {0, 2.06f}}, green, 52);
        t.pipe({{-.35f, .25f, 1.78f}, {-.35f, .25f, 2.15f}, {-.35f, .43f, 2.15f}, {-.35f, .43f, 2.05f}}, .03f, green, .06f);
        t.tube({0, -.64f, .28f}, {0, -.78f, .28f}, .045f, green, 16);
        t.gate({0, -.88f, .28f}, Y, Z, .036f, black, red);
        t.as(sign).local(Mat4::rotation_z(-.35f) * at(0, -.69f, 1.1f) * Mat4::rotation_y(kPi * .25f)).box({}, {.3f, .008f, .3f}, white, .002f);
    }

    void chemicalTote(Fab a) const {
        for (float x : {-.46f, 0.f, .46f}) a.box({x, 0, .06f}, {.12f, 1.0f, .1f}, zinc, .01f);
        a.box({0, 0, .125f}, {1.18f, .98f, .022f}, zinc, .004f);
        a.box({0, 0, .62f}, {1.1f, .9f, .94f}, poly, .09f);
        a.box({0, 0, .4f}, {1.108f, .908f, .5f}, finish_level, .09f);
        a.drum(.13f, .125f, 1.08f, 1.13f, black, 28);
        a.tube({0, -.44f, .2f}, {0, -.56f, .2f}, .04f, black, 16);
        a.box({0, -.57f, .26f}, {.03f, .05f, .12f}, red, .008f);
        for (float s : sides) {
            for (int i = 0; i <= 8; ++i) a.tube({-.57f + i * .1425f, s * .47f, .13f}, {-.57f + i * .1425f, s * .47f, 1.09f}, .008f, zinc, 8);
            for (int i = 0; i <= 6; ++i) a.tube({s * .575f, -.47f + i * .1567f, .13f}, {s * .575f, -.47f + i * .1567f, 1.09f}, .008f, zinc, 8);
            for (float z : {.2f, .42f, .64f, .86f, 1.09f}) {
                a.tube({-.58f, s * .478f, z}, {.58f, s * .478f, z}, .009f, zinc, 8);
                a.tube({s * .584f, -.478f, z}, {s * .584f, .478f, z}, .009f, zinc, 8);
            }
            a.box({s * .25f, 0, 1.1f}, {.04f, .96f, .018f}, zinc);
        }
        a.box({-.12f, .486f, .72f}, {.46f, .004f, .36f}, white);
        a.box({-.12f, .4885f, .82f}, {.42f, .003f, .1f}, yellow);
        // Positive displacement injection pump on the pallet corner.
        a.box({.85f, .1f, .28f}, {.3f, .4f, .5f}, grey, .02f);
        a.tube({.85f, -.02f, .6f}, {.85f, .3f, .6f}, .085f, blue, 24);
        a.box({.85f, .08f, .47f}, {.2f, .3f, .16f}, yellow, .03f);
        a.pipe({{.03f, -.6f, .2f}, {.85f, -.6f, .2f}, {.85f, -.2f, .5f}}, .011f, black, .1f, 8);
        a.pipe({{.85f, .05f, .7f}, {.85f, .05f, .95f}, {.85f, -.95f, .95f}, {.85f, -1.45f, .3f}}, .008f, bright, .08f, 8);
    }
    MaterialId finish_level = stained();
    MaterialId stained() {
        auto m = out.custom_materials.get(poly);
        m.name = "hdpe_below_fill";
        m.reflectance = Spectrum12::from_rgb_and_nir({.25f, .19f, .075f}, .33f);
        return out.custom_materials.register_material(m);
    }

    void telemetry() {
        auto a = group("Telemetry mast", rtu, at(-4.1f, -2.75f, 0));
        a.as(base).drum(.24f, .24f, -.4f, .08f, slab, 28);
        a.drum(.045f, .04f, 0, 4.7f, zinc, 18);
        a.box({0, .17f, 1.45f}, {.55f, .24f, .72f}, grey, .015f);
        a.box({0, .295f, 1.45f}, {.5f, .012f, .67f}, grey, .004f);
        a.box({.2f, .305f, 1.45f}, {.025f, .02f, .09f}, black);
        a.box({0, .15f, .82f}, {.6f, .3f, .36f}, white, .02f);
        auto s = a.local(at(0, 0, 2.95f) * Mat4::rotation_x(-.72f));
        s.box({0, 0, .06f}, {1.35f, .72f, .035f}, zinc, .004f);
        auto glass = out.custom_materials.get(mat_id(B::DefaultNeutral));
        glass.name = "solar_panel";
        glass.reflectance = Spectrum12::from_rgb_and_nir({.011f, .015f, .032f}, .06f);
        glass.roughness = .1f;
        glass.ior = 1.5f;
        MaterialId cell = out.custom_materials.register_material(glass);
        for (int i = 0; i < 9; ++i)
            for (int j = 0; j < 4; ++j) s.box({-.58f + i * .145f, -.255f + j * .17f, .079f}, {.139f, .163f, .004f}, cell);
        for (float x : {-.4f, .4f}) s.beam({x, 0, .03f}, {0, .05f, -.28f}, .03f, .03f, zinc);
        // Yagi antenna aimed at the field office.
        a.tube({-.12f, 0, 4.45f}, {.95f, 0, 4.45f}, .012f, zinc, 8);
        for (int i = 0; i < 7; ++i) a.tube({.0f + i * .145f, 0, 4.29f + .012f * i}, {.0f + i * .145f, 0, 4.61f - .012f * i}, .005f, zinc, 6);
        a.pipe({{.0f, .05f, 4.4f}, {.05f, .05f, 1.9f}}, .008f, black, .1f, 8);
        a.pipe({{-.18f, .17f, 1.1f}, {-.18f, .17f, -.2f}}, .022f, zinc, .1f, 10);
    }

    InstanceGroup fabric() {
        Prototype p;
        p.name = "Chain-link fabric, two metres";
        CurveSet c;
        c.part = fence;
        c.material = wire;
        constexpr float pitch = .0364f;
        constexpr int n = 55;
        for (int i = 0; i < n; ++i) {
            std::vector<Vec3> q;
            for (int k = 0; k <= n; ++k) q.push_back({-1 + (i + ((i + k) % 2)) * pitch, .0025f * ((k % 2) ? 1 : -1), .05f + k * pitch * .97f});
            c.add_strand(q, std::vector<float>(q.size(), .0018f), .2f * ((i * 7) % 5 - 2));
        }
        p.curves.push_back(std::move(c));
        return repeated(std::move(p));
    }

    void perimeter() {
        auto g = fabric();
        auto a = group("Fence framework", fence);
        constexpr float h = 2.02f;
        CurveSet barbs;
        barbs.name = "Barbed wire";
        barbs.part = fence;
        barbs.material = wire;
        auto post = [&](Vec3 p, Vec3 outward, float r) {
            a.tube(p - Z * .35f, p + Z * (h + .05f), r, zinc, 14);
            a.local(Mat4::translation(p + Z * (h + .05f))).lathe({{r + .004f, -.03f}, {r + .004f, 0}, {r * .6f, .03f}, {0, .035f}}, zinc, 14);
            a.tube(p + Z * h, p + Z * (h + .34f) + outward * .3f, .013f, wire, 10);
            a.as(base).local(Mat4::translation(p)).drum(r + .11f, r + .1f, -.3f, .02f, slab, 14);
        };
        auto bay = [&](Vec3 p, Vec3 q, Vec3 outward, bool strands) {
            Vec3 u = normalize(q - p), mid = (p + q) * .5f;
            float run = length(q - p);
            Rng r(seed.child("bay", g.count()));
            float sag = r.normal(0, .008f) + (r.chance(.5f * env.wind_damage) ? .26f * env.wind_damage : 0);
            g.add(Mat4::from_basis(u, cross(Z, u), Z, mid + outward * .035f) * Mat4::rotation_x(sag) * Mat4::scale({run * .5f, 1, 1}));
            a.tube(p + Z * h, q + Z * h, .021f, zinc, 10);
            a.tube(p + Z * .06f + outward * .035f, q + Z * .06f + outward * .035f, .003f, zinc, 6);
            if (!strands) return;
            for (int k = 1; k <= 3; ++k) {
                Vec3 lift = Z * (h + .113f * k) + outward * (.1f * k);
                Vec3 s0 = p + lift, s1 = q + lift, dip = (s0 + s1) * .5f - Z * .02f;
                barbs.add_strand({s0, dip, s1}, {.0022f, .0022f, .0022f});
                for (float t = .06f; t < 1; t += .064f) {
                    Vec3 b = lerp(s0, s1, t) - Z * (.08f * t * (1 - t)), d = turned(Z, u, t * 91) * .018f;
                    barbs.add_strand({b - d, b + d}, {.0016f, .0006f});
                }
            }
        };
        constexpr float X0 = 5, Y0 = 4;
        for (int i = 0; i < 5; ++i) {
            bay({-X0 + 2.f * i, -Y0, 0}, {-X0 + 2.f * (i + 1), -Y0, 0}, -Y, true);
            if (i == 2 || i == 3) continue; // gateway
            bay({X0 - 2.f * i, Y0, 0}, {X0 - 2.f * (i + 1), Y0, 0}, Y, true);
        }
        for (int i = 0; i < 4; ++i)
            for (float s : sides) bay({s * X0, -Y0 + 2.f * i, 0}, {s * X0, -Y0 + 2.f * (i + 1), 0}, X * s, true);
        for (int i = 0; i <= 5; ++i)
            for (float s : sides) {
                if (s > 0 && i == 2) continue; // gate clear opening
                bool strong = i == 0 || i == 5 || (s > 0 && (i == 1 || i == 3));
                post({-X0 + 2.f * i, s * Y0, 0}, normalize(Vec3{i == 0 ? -1.f : i == 5 ? 1.f : 0.f, s, 0}), strong ? .044f : .03f);
            }
        for (int i = 1; i < 4; ++i)
            for (float s : sides) post({s * X0, -Y0 + 2.f * i, 0}, X * s, .03f);
        // Twin swing leaves: one latched open, one closed.
        for (auto [hinge, turn] : {std::pair{Vec3{-2.94f, Y0, .06f}, -1.75f}, {Vec3{.94f, Y0, .06f}, kPi + .06f}}) {
            Vec3 u = turned(X, Z, turn), e = hinge + u * 1.88f;
            g.add(Mat4::from_basis(u, cross(Z, u), Z, (hinge + e) * .5f) * Mat4::scale({.94f, 1, .96f}));
            for (Vec3 p : {hinge, e}) a.tube(p, p + Z * 1.95f, .024f, zinc, 12);
            for (float z : {.02f, 1.0f, 1.95f}) a.tube(hinge + Z * z, e + Z * z, .02f, zinc, 10);
            a.tube(hinge + Z * .02f, e + Z * 1.95f, .008f, zinc, 8);
            a.tube(e - Z * .05f, e + Z * .8f, .011f, oxide, 8);
            Vec3 side = cross(Z, u);
            if (dot(side, Y) < 0) side = -side;
            auto s = a.as(sign);
            auto board = [&](float t, float z, float w, float t2, MaterialId face, MaterialId band) {
                Vec3 c = lerp(hinge, e, t) + Z * z;
                auto f = s.local(Mat4::from_basis(cross(side, Z), side, Z, c + side * .03f));
                f.box({}, {w, .004f, t2}, white, .001f);
                f.box({0, .0035f, t2 * .33f}, {w * .94f, .003f, t2 * .26f}, band);
                for (int i = 0; i < 4; ++i) f.box({0, .0035f, t2 * (.1f - .14f * i)}, {w * (.8f - .13f * (i % 3)), .003f, t2 * .055f}, face);
            };
            board(.33f, 1.32f, .5f, .36f, black, red);
            board(.72f, 1.36f, .36f, .5f, black, yellow);
        }
        out.instances.push_back(std::move(g));
        out.curves.push_back(std::move(barbs));
    }

    void build() {
        christmasTree();
        separator();
        flowlines();
        containment();
        telemetry();
        perimeter();
        leak({1.2f, -1.55f, .0635f}, .28f, slab, base);
        auto spill = [](Vec3 p) {
            float w = std::exp(-(std::pow((p.x + 2.3f) / 1.25f, 2.f) + std::pow((p.y - .6f) / 1.3f, 2.f)));
            float s = std::exp(-(std::pow((p.x - 2.2f) / 1.2f, 2.f) + std::pow((p.y + .8f) / .5f, 2.f)));
            return .72f * w + .6f * s;
        };
        auto ruts = [](Vec3 p) { return std::exp(-std::pow((std::abs(p.x + 1.0f + .1f * (p.y - 4)) - .8f) / .19f, 2.f)) * smoothstep(1.3f, 2.6f, p.y); };
        auto covered = [](Vec3 p) { return std::abs(p.x - 3.35f) < 1.4f && std::abs(p.y - 1.95f) < 1.65f; };
        surfacing({0, .1f}, {6.4f, 5.5f}, {.168f, .16f, .145f}, spill, ruts, covered, 17000);
        out.terrain_hint.preferred_camera_dist = 15;
        out.terrain_hint.preferred_target_z = 1.4f;
        complete(11800);
    }
};

bool generate(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out = {};
    out.asset_name = "wellhead_christmas_tree_pad";
    out.category = "structure.energy";
    WellPad(out, seed, params, env).build();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("wellhead_christmas_tree_pad", "structure.energy",
                    "Fenced production pad with Christmas tree, two-phase separator, chemical tote and steel berm", generate)
