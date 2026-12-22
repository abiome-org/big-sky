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
    // Ladder in the local XZ plane climbing +Z, with the climber on -Y.
    void ladder(float lo, float hi, MaterialId mat, MaterialId hoop, bool cage = true) const {
        for (float s : sides) box({s * .23f, 0, (lo + hi) * .5f + .5f}, {.014f, .065f, hi - lo + 1}, mat);
        int rungs = std::max(1, int((hi - lo) / .3f));
        for (int i = 0; i <= rungs; ++i) {
            float z = lerpf(lo + .15f, hi, float(i) / rungs);
            tube({-.23f, 0, z}, {.23f, 0, z}, .0115f, mat, 6);
        }
        for (float z = lo + .6f; z < hi; z += 2.4f)
            for (float s : sides) box({s * .23f, .11f, z}, {.05f, .22f, .012f}, mat);
        if (!cage || hi - lo < 3) return;
        float start = lo + 2.2f, end = hi + 1.05f;
        int hoops = std::max(1, int((end - start) / 1.15f));
        auto arc = [](int i) {
            float a = kPi * (i / 10.f);
            return Vec3{.37f * std::cos(a) * (1 - .12f * std::sin(a)), -.72f * std::sin(a), 0};
        };
        for (int j = 0; j <= hoops; ++j) {
            Vec3 lift = Z * lerpf(start, end, float(j) / hoops);
            for (int i = 0; i < 10; ++i) beam(arc(i) + lift, arc(i + 1) + lift, .006f, .05f, hoop);
            for (float s : sides) beam({s * .23f, 0, lift.z}, {s * .37f, 0, lift.z}, .006f, .05f, hoop);
        }
        for (int i : {1, 3, 5, 7, 9}) {
            Vec3 q = arc(i);
            beam(q + Z * start, q + Z * end, .036f, .006f, hoop, q);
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

// Engine-driven gathering compressor. Gas passes the scrubbers on +Y, is
// compressed in four opposed throws, cooled at -X and exported along -Y.
struct Compressor : Site {
    using Site::Site;
    PartId base = out.register_part("Concrete pad and skid", "structure.foundation");
    PartId canopy = out.register_part("Shelter roof sheets", "building.roof");
    PartId frame = out.register_part("Shelter frame", "building.framing");
    PartId engine = out.register_part("Gas engine", "machinery.engine");
    PartId comp = out.register_part("Reciprocating compressor", "machinery.compressor");
    PartId cooler = out.register_part("Fin-fan cooler", "machinery.heat_exchanger");
    PartId fan = out.register_part("Fans and shrouds", "machinery.fan");
    PartId scrub = out.register_part("Scrubber vessels", "energy.pressure_vessel");
    PartId piping = out.register_part("Manifold piping", "energy.pipe");
    PartId valves = out.register_part("Valves and gauges", "energy.valve");
    PartId exhaust = out.register_part("Exhaust silencer and stack", "machinery.exhaust");
    PartId control = out.register_part("Control panel and trays", "energy.electrical");
    PartId access = out.register_part("Ladder and walkways", "infrastructure.access");

    MaterialId tan = finish("station_tan", {params.get_float("color_r", .25f), params.get_float("color_g", .222f),
                                            params.get_float("color_b", .172f)}, .35f, .47f);
    MaterialId grey = finish("machine_grey", {.115f, .13f, .136f}, .17f, .45f);
    MaterialId engineGreen = finish("engine_enamel", {.024f, .072f, .062f}, .1f, .39f);
    MaterialId sheet = finish("galvalume_sheet", {.3f, .315f, .32f}, .34f, .4f, .7f, {.17f, .1f, .06f});
    MaterialId faded = finish("oxidized_sheet", {.24f, .235f, .222f}, .27f, .52f, .55f, {.16f, .07f, .035f});
    MaterialId fins = finish("aluminum_fins", {.2f, .205f, .205f}, .23f, .5f, .55f, {.1f, .08f, .055f});
    MaterialId hot = finish("exhaust_scale", {.088f, .057f, .041f}, .12f, .72f, .2f, {.05f, .032f, .023f});
    MaterialId lagging = finish("aluminum_jacketing", {.34f, .35f, .35f}, .4f, .38f, .8f, {.19f, .16f, .13f});
    MaterialId daylight = panelLight();

    MaterialId panelLight() {
        // Glass-fiber sheet scatters light through to the underside.
        auto m = out.custom_materials.get(mat_id(B::DefaultNeutral));
        m.name = "fiberglass_daylight";
        m.mat_class = MaterialClass::ThinFoliage;
        m.reflectance = Spectrum12::from_rgb_and_nir({.27f, .29f, .235f}, .32f);
        m.transmittance = Spectrum12::from_rgb_and_nir({.3f, .33f, .25f}, .33f);
        m.roughness = .4f;
        return out.custom_materials.register_material(m);
    }

    float eave = clampf(params.get_float("eave_height", 4.55f), 4, 6), rise = .62f;
    float x0 = -2.95f, x1 = 6.85f, y0 = -3.35f, y1 = 2.85f;
    float roof(float y) const {
        float mid = (y0 + y1) * .5f;
        return eave + rise * (1 - std::abs(y - mid) / ((y1 - y0) * .5f));
    }

    void foundation() {
        auto a = group("Pad and skid steel", base);
        for (int i = 0; i < 4; ++i)
            for (int j = 0; j < 2; ++j) {
                Rng r(seed.child("pour", i * 2 + j));
                float tint = r.range(-.45f, .45f);
                a.box({-5.25f + i * 3.5f, -2 + j * 4.f, -.12f}, {3.488f, 3.988f, .56f}, slab, .016f, tint);
            }
        for (float s : sides) a.ibeam({-2.75f, s * 1.15f, .31f}, {6.55f, s * 1.15f, .31f}, .3f, .22f, tan);
        for (float x = -2.7f; x < 6.6f; x += 1.15f) a.ibeam({x, -1.15f, .3f}, {x, 1.15f, .3f}, .26f, .16f, tan);
        a.box({1.9f, 0, .445f}, {9.2f, 2.2f, .012f}, grey);
        for (float s : sides)
            for (float x = -2.4f; x < 6.6f; x += 1.75f) {
                a.box({x, s * 1.32f, .19f}, {.2f, .16f, .06f}, tan, .005f);
                a.bolt({x, s * 1.33f, .22f}, Z, 1.6f);
            }
    }

    void shelter() {
        auto a = group("Shelter frame", frame);
        float mid = (y0 + y1) * .5f;
        for (float x : {x0 + .25f, (x0 + x1) * .5f, x1 - .25f}) {
            for (float y : {y0 + .25f, y1 - .2f}) {
                a.ibeam({x, y, .16f}, {x, y, roof(y) - .12f}, .24f, .2f, tan, Y);
                a.box({x, y, .18f}, {.42f, .42f, .035f}, tan, .004f);
                for (float u : sides)
                    for (float v : sides) a.bolt({x + u * .15f, y + v * .15f, .2f}, Z, 1.5f);
                float in = y < mid ? 1 : -1;
                a.beam({x, y, roof(y) - .95f}, {x, y + in * .75f, roof(y + in * .75f) - .26f}, .09f, .09f, tan);
            }
            a.ibeam({x, y0 + .08f, roof(y0) - .19f}, {x, mid, roof(mid) - .2f}, .24f, .16f, tan);
            a.ibeam({x, mid, roof(mid) - .2f}, {x, y1 - .08f, roof(y1) - .19f}, .24f, .16f, tan);
            a.tube({x, y0 + .3f, roof(y0) - .25f}, {x, y1 - .3f, roof(y1) - .25f}, .012f, zinc, 8);
        }
        for (int i = 0; i <= 8; ++i) {
            float y = lerpf(y0 + .1f, y1 - .1f, i / 8.f);
            a.box({(x0 + x1) * .5f, y, roof(y) - .035f}, {x1 - x0, .055f, .1f}, zinc);
        }
        for (float y : {y0 + .25f, y1 - .2f}) a.ibeam({x0 + .2f, y, roof(y) - .25f}, {x1 - .2f, y, roof(y) - .25f}, .2f, .14f, tan);
        for (float s : sides) {
            a.tube({x0 + .3f, y0 + .25f, s < 0 ? 1.0f : eave - .5f}, {(x0 + x1) * .5f, y0 + .25f, s < 0 ? eave - .5f : 1.0f}, .016f, zinc, 8);
            a.beam({s < 0 ? x0 : x1, y0 - .1f, roof(y0) + .005f}, {s < 0 ? x0 : x1, mid, roof(mid) + .04f}, .035f, .19f, tan);
            a.beam({s < 0 ? x0 : x1, y1 + .1f, roof(y1) + .005f}, {s < 0 ? x0 : x1, mid, roof(mid) + .04f}, .035f, .19f, tan);
        }

        // Lapped sheets with individual ageing, screw lines and daylight strips.
        auto c = group("Corrugated sheets", canopy);
        int n = 10;
        float pitch = (x1 - x0 + .2f) / n, span = (y1 - y0) * .5f + .16f, run = std::hypot(span, rise);
        for (float s : sides) {
            auto slope = c.local(at((x0 + x1) * .5f, mid, eave + rise + .035f) * Mat4::rotation_z(s > 0 ? 0 : kPi) *
                                 Mat4::rotation_x(-std::atan(rise / ((y1 - y0) * .5f))));
            for (int i = 0; i < n; ++i) {
                Rng r(seed.child("sheet", i + (s > 0 ? n : 0)));
                float tint = r.range(-.8f, .45f), lift = r.range(0, .006f), aged = r.uniform();
                float curl = r.chance(.5f * env.wind_damage) ? .4f * env.wind_damage : 0;
                bool light = (i == 2 || i == 7);
                MaterialId mat = light ? daylight : aged < .18f + .5f * wear * wear ? faded : sheet;
                Mesh m = geom_ops::make_corrugated_sheet(pitch + .05f, run, .0105f, .0762f, light ? 0 : .0012f, 104, 12, mat, canopy);
                for (size_t k = 0; k < m.positions.size(); ++k) {
                    Vec3& p = m.positions[k];
                    float v = p.y / run + .5f, stain = fbm(Vec3{p.x * 7 + i * 3.1f, p.y * .8f, s * 5}, 3);
                    m.attrs[k].wear = wear * saturate(.2f + 1.3f * stain + .5f * smoothstep(.75f, 1.f, v));
                    m.attrs[k].color_jitter = .7f * stain;
                    p.z += curl * std::pow(std::max(0.f, v - .55f), 2.f);
                }
                geom_ops::compute_normals(m);
                geom_ops::compute_tangents(m);
                float u = (i - (n - 1) * .5f) * pitch;
                append_mesh(c.mesh, m, slope.frame * at(u, run * .5f, lift), tint);
                for (float v : {.05f, .36f, .69f, .96f})
                    for (int k = 0; k < 5; ++k) slope.bolt({u + (k - 2) * .0762f * 2.5f, run * v, .014f}, Z, .65f);
            }
            slope.box({0, .12f, .022f}, {x1 - x0 + .24f, .26f, .012f}, sheet, .003f);
        }
        if (env.snow_load > .02f) {
            MaterialId snow = finish("settled_snow", {.78f, .82f, .87f}, .7f, .85f);
            for (float s : sides)
                c.local(at((x0 + x1) * .5f, mid, eave + rise + .05f) * Mat4::rotation_z(s > 0 ? 0 : kPi) *
                        Mat4::rotation_x(-std::atan(rise / ((y1 - y0) * .5f))))
                    .box({0, run * .49f, .07f * env.snow_load}, {x1 - x0, run * .94f, .17f * env.snow_load}, snow, .06f * env.snow_load);
        }
        // Fluorescent fixtures under the ridge.
        for (float x : {-.6f, 4.4f}) a.box({x, mid + .4f, eave - .15f}, {1.25f, .16f, .09f}, white, .02f);
    }

    void aerialCooler() {
        auto a = group("Cooler box and coils", cooler, at(-5.15f, -.35f, .16f));
        constexpr float hx = 1.62f, hy = 1.95f, lo = .75f, hi = 3.55f;
        for (float sx : sides)
            for (float sy : sides) {
                a.box({sx * hx, sy * hy, hi * .5f}, {.14f, .14f, hi}, tan, .008f);
                a.box({sx * hx, sy * hy, .02f}, {.32f, .32f, .035f}, tan, .004f);
                a.bolt({sx * (hx + .11f), sy * (hy + .11f), .04f}, Z, 1.3f);
            }
        for (float z : {.42f, lo, hi})
            for (float s : sides) {
                a.box({s * hx, 0, z}, {.12f, 2 * hy, .2f}, tan, .008f);
                a.box({0, s * hy, z}, {2 * hx, .12f, .2f}, tan, .008f);
            }
        // Coil bundles: finned tubes stacked in front of deeper, darker rows.
        auto bundle = [&](Fab f, float half) {
            f.box({0, .16f, (lo + hi) * .5f}, {2 * half - .16f, .08f, hi - lo - .2f}, black);
            int rows = 34;
            for (int i = 0; i < rows; ++i) {
                float z = lerpf(lo + .16f, hi - .16f, float(i) / (rows - 1));
                f.tube({-half + .2f, (i % 2) * .045f, z}, {half - .2f, (i % 2) * .045f, z}, .034f, fins, 10);
            }
            for (float s : sides) {
                f.box({s * (half - .15f), 0, (lo + hi) * .5f}, {.17f, .24f, hi - lo - .2f}, tan, .012f);
                for (int i = 0; i < 17; ++i)
                    for (float k : sides) f.bolt({s * (half - .15f) + k * .035f, -.12f, lo + .2f + i * .152f}, -Y, .9f);
            }
            for (float x : {-half * .33f, half * .33f}) f.box({x, -.045f, (lo + hi) * .5f}, {.05f, .02f, hi - lo - .2f}, tan);
        };
        bundle(a.local(at(0, -hy, 0)), hx);
        bundle(a.local(Mat4::rotation_z(kPi) * at(0, -hy, 0)), hx);
        bundle(a.local(Mat4::rotation_z(-kHalfPi) * at(0, -hx, 0)), hy);
        a.box({hx, 0, (lo + hi) * .5f}, {.03f, 2 * hy - .1f, hi - lo}, tan);
        a.box({0, 0, lo - .06f}, {2 * hx, 2 * hy, .02f}, grey);

        // Plenum lid with four induced-draft fans in rolled inlet rings.
        a.box({0, 0, hi + .13f}, {2 * hx + .12f, 2 * hy + .12f, .06f}, tan, .01f);
        auto f = a.as(fan);
        for (int k = 0; k < 4; ++k) {
            Rng r(seed.child("fan", k));
            float phase = r.uniform() * kTwoPi;
            auto g = f.local(at((k % 2 ? 1 : -1) * .8f, (k / 2 ? 1 : -1) * .96f, hi + .16f));
            constexpr float R = .72f;
            g.lathe({{R + .1f, 0}, {R + .06f, .06f}, {R + .03f, .16f}, {R + .03f, .46f}, {R + .055f, .5f}, {R + .055f, .52f}, {R, .52f}, {R, .0f}}, tan, 56);
            g.drum(R, R, .006f, .012f, black, 48);
            for (int i = 0; i < 6; ++i) {
                float t = phase + kTwoPi * i / 6;
                Mesh blade;
                blade.default_material = grey;
                blade.default_part = fan;
                blade.double_sided = true;
                for (int j = 0; j <= 6; ++j) {
                    float q = .13f + (R - .16f) * j / 6, twist = lerpf(.62f, .27f, j / 6.f), chord = lerpf(.13f, .1f, j / 6.f);
                    for (float e : sides)
                        blade.positions.push_back(turned(Vec3{q, e * chord * std::cos(twist), .24f + e * chord * std::sin(twist)}, Z, t));
                    if (!j) continue;
                    uint32_t b = blade.positions.size() - 4;
                    blade.indices.insert(blade.indices.end(), {b, b + 2, b + 3, b, b + 3, b + 1});
                }
                geom_ops::compute_tangents(blade);
                append_mesh(g.mesh, blade, g.frame);
            }
            g.drum(.14f, .11f, .16f, .33f, grey, 24);
            for (int i = 1; i <= 7; ++i) g.local(at(0, 0, .53f + .01f * std::cos(i * .22f))).torus(i * R / 7.2f, .0042f, zinc, 40, 5);
            for (int i = 0; i < 8; ++i) g.tube(radial(kPi * i / 8 * 2) * .1f + Z * .54f, radial(kPi * i / 8 * 2) * (R + .02f) + Z * .53f, .006f, zinc, 6);
        }
        // Surge tank and ladder.
        auto t = a.local(at(0, 0, hi + .52f) * Mat4::rotation_x(kHalfPi));
        t.lathe({{0, -.62f}, {.14f, -.58f}, {.19f, -.48f}, {.19f, .48f}, {.14f, .58f}, {0, .62f}}, tan, 28);
        a.as(access).local(at(-1.05f, hy + .3f, 0) * Mat4::rotation_z(kPi)).ladder(.1f, hi + .1f, zinc, yellow);
    }

    void gasEngine() {
        // V12 with overhead manifolds, crankshaft on X and flywheel toward -X.
        auto a = group("V12 gas engine", engine, at(4.45f, 0, .45f));
        a.box({0, 0, .12f}, {3.0f, 1.0f, .24f}, tan, .015f);
        a.box({0, 0, .47f}, {2.85f, .72f, .5f}, engineGreen, .06f);
        a.box({0, 0, .86f}, {2.75f, .92f, .4f}, engineGreen, .05f);
        for (float s : sides) {
            for (int i = 0; i < 6; ++i) {
                float x = -1.13f + i * .45f;
                auto h = a.local(at(x, s * .27f, 1.02f) * Mat4::rotation_x(-s * .48f));
                h.box({0, 0, .2f}, {.41f, .42f, .46f}, engineGreen, .03f);
                h.box({0, 0, .5f}, {.38f, .37f, .15f}, engineGreen, .035f);
                h.box({0, 0, .62f}, {.33f, .28f, .12f}, grey, .045f);
                h.drum(.035f, .03f, .68f, .76f, black, 14);
                for (float u : sides)
                    for (float v : sides) h.bolt({u * .15f, v * .15f, .575f}, Z, .8f);
                a.box({x, s * .47f, .82f}, {.3f, .03f, .22f}, grey, .02f);
                h.pipe({{0, s * .2f, .42f}, {0, s * .36f, .46f}, {0, s * .42f, .6f}}, .05f, hot, .07f, 14);
            }
            a.tube({-1.35f, s * .93f, 1.36f}, {1.4f, s * .93f, 1.36f}, .085f, hot, 24);
            for (int i = 0; i < 5; ++i) a.sleeve({-.92f + i * .45f, s * .93f, 1.36f}, {-.88f + i * .45f, s * .93f, 1.36f}, .08f, .102f, hot, 24);
            // Turbocharger and canister air filter at the free end.
            a.local(at(1.52f, s * .72f, 1.42f) * Mat4::rotation_x(kHalfPi)).lathe({{0, -.17f}, {.1f, -.16f}, {.19f, -.08f}, {.19f, .06f}, {.1f, .15f}, {0, .16f}}, hot, 28);
            a.pipe({{1.52f, s * .66f, 1.5f}, {1.62f, s * .55f, 1.95f}, {1.85f, s * .55f, 2.12f}}, .1f, grey, .16f, 20);
            auto f = a.local(at(1.82f, s * .55f, 2.12f) * Mat4::rotation_y(kHalfPi));
            f.drum(.29f, .29f, 0, .06f, black, 36);
            for (int i = 0; i < 36; ++i) {
                Vec3 d = radial(kTwoPi * i / 36);
                f.along(d * .265f + Z * .06f, d * .265f + Z * .44f, d).box({}, {.38f, .018f, .04f}, white);
            }
            f.drum(.25f, .25f, .06f, .44f, zinc, 28);
            f.drum(.29f, .28f, .44f, .5f, black, 36);
        }
        a.tube({-1.2f, 0, 1.62f}, {1.35f, 0, 1.62f}, .13f, grey, 28);
        for (int i = 0; i < 6; ++i)
            for (float s : sides) a.tube({-1.13f + i * .45f, 0, 1.6f}, {-1.13f + i * .45f, s * .3f, 1.5f}, .045f, grey, 14);
        a.tube({-1.44f, 0, .72f}, {-1.62f, 0, .72f}, .58f, grey, 56);
        a.tube({-1.62f, 0, .72f}, {-1.66f, 0, .72f}, .5f, oxide, 48);
        a.box({-1.53f, 0, .5f}, {.26f, 1.28f, .95f}, yellow, .05f);
        a.box({1.52f, 0, .75f}, {.22f, .8f, .85f}, engineGreen, .05f);
        for (auto [y, z, r] : {std::tuple{0.f, .5f, .17f}, {.25f, .85f, .11f}, {-.25f, .9f, .11f}}) a.tube({1.62f, y, z}, {1.7f, y, z}, r, black, 28);
        for (float s : sides) a.tube({-.5f, s * .56f, .5f}, {.35f, s * .56f, .5f}, .09f, white, 22);
        // Lubricating oil day tank strapped to the column.
        a.tube({1.75f, -1.7f, 2.6f}, {1.75f, -2.6f, 2.6f}, .28f, yellow, 32);
        a.pipe({{1.75f, -1.95f, 2.32f}, {1.75f, -1.95f, .6f}, {1.2f, -.5f, .5f}}, .015f, black, .1f, 8);
    }

    void compressorUnit() {
        auto a = group("Compressor frame and cylinders", comp, at(.35f, 0, .45f));
        a.box({0, 0, .14f}, {2.95f, 1.15f, .28f}, tan, .015f);
        a.box({0, 0, .72f}, {2.6f, .98f, .92f}, grey, .07f);
        a.box({0, 0, 1.22f}, {2.5f, .82f, .1f}, grey, .025f);
        for (int i = 0; i < 9; ++i)
            for (float s : sides) a.bolt({-1.12f + i * .28f, s * .36f, 1.27f}, Z, 1.1f);
        a.tube({1.3f, 0, .72f}, {2.45f, 0, .72f}, .1f, bright, 24);
        for (float x : {1.55f, 1.62f, 2.16f, 2.23f}) a.tube({x, 0, .72f}, {x + .045f, 0, .72f}, .26f, grey, 36);
        // Slatted coupling guard
        for (int i = -5; i <= 5; ++i) {
            Vec3 d = turned(Z, X, i * .29f) * .35f;
            a.box({1.9f, d.y, .72f + d.z}, {.82f, .05f, .012f}, yellow);
        }
        for (float x : {1.52f, 2.3f})
            for (int i = -6; i < 6; ++i) a.beam(Vec3{x, 0, .72f} + turned(Z, X, i * .27f) * .345f, Vec3{x, 0, .72f} + turned(Z, X, (i + 1) * .27f) * .345f, .04f, .01f, yellow, X);

        for (float s : sides) {
            for (int k = 0; k < 2; ++k) {
                float x = k ? .72f : -.72f, R = k ? .36f : .29f;
                auto c = a.local(at(x, s * .48f, .72f) * Mat4::rotation_x(-s * kHalfPi));
                // Crosshead guide, distance piece, finned cylinder and head.
                c.lathe({{.33f, 0}, {.33f, .05f}, {.27f, .07f}, {.27f, .36f}, {.33f, .38f}, {.33f, .43f}, {.22f, .45f}, {.22f, .6f}, {R + .04f, .62f}, {R + .04f, .68f}},
                        grey, 40);
                c.lathe({{R, .68f}, {R, 1.38f}, {R + .05f, 1.4f}, {R + .05f, 1.47f}, {R * .8f, 1.48f}, {R * .8f, 1.56f}, {.1f, 1.57f}, {.1f, 1.7f}, {0, 1.7f}}, grey, 44);
                c.box({0, 0, 1.03f}, {R * 1.5f, R * 2.3f, .5f}, grey, .04f);
                for (int i = 0; i < 12; ++i) {
                    Vec3 d = radial(kTwoPi * i / 12);
                    c.bolt(d * (R + .01f) + Z * 1.47f, Z, 1.4f);
                    c.bolt(d * .3f + Z * .43f, Z, 1.2f);
                    if (i % 3 == 1) c.facing(d * (R - .02f) + Z * 1.2f, d).drum(.085f, .08f, 0, .09f, oxide, 16);
                }
                c.box({.272f, 0, .21f}, {.02f, .26f, .2f}, tan, .008f);
                // Pulsation nozzles above and below each cylinder.
                float y = s * 1.51f;
                a.tube({x, y, .98f}, {x, y, 1.62f}, .1f, tan, 24);
                a.flange({x, y, 1.33f}, Z, .1f, tan, 10);
                a.tube({x, y, .42f}, {x, y, .12f}, .09f, tan, 24);
                a.box({x, s * 1.85f, .1f}, {.12f, .12f, .5f}, tan, .006f);
            }
            for (float z : {1.83f, .06f}) {
                auto b = a.local(at(0, s * 1.51f, z) * Mat4::rotation_y(kHalfPi));
                float R = z > 1 ? .25f : .19f, L = 1.12f;
                b.lathe({{0, -L - R * .55f}, {R * .5f, -L - R * .48f}, {R * .86f, -L - R * .27f}, {R, -L}, {R, 0}, {R, L}, {R * .86f, L + R * .27f},
                         {R * .5f, L + R * .48f}, {0, L + R * .55f}}, tan, 40);
                for (float q : {-L, L}) b.sleeve(Z * (q - .007f), Z * (q + .007f), R - .01f, R + .005f, tan, 40);
                b.box({R + .008f, 0, .3f}, {.01f, .16f, .22f}, bright);
            }
        }
        a.as(valves).gauge({-.2f, 1.51f, 2.08f}, Z, Y, .07f, oxide, black, white);
        a.as(valves).gauge({.25f, 1.51f, 2.08f}, Z, Y, .07f, oxide, black, white);
        a.box({-1.05f, .0f, 1.5f}, {.32f, .4f, .46f}, black, .04f);
    }

    void scrubbers() {
        for (int i = 0; i < 3; ++i) {
            float x = 2.55f + i * 1.42f, R = i == 0 ? .42f : i == 1 ? .37f : .32f, H = 3.35f - i * .22f;
            auto a = group("Scrubber", scrub, at(x, 3.42f, .16f));
            a.lathe({{R + .1f, 0}, {R + .1f, .025f}, {R - .01f, .025f}, {R - .01f, .5f}}, tan, 44);
            for (int k = 0; k < 8; ++k) a.bolt(radial(kTwoPi * (k + .5f) / 8) * (R + .055f) + Z * .025f, Z, 1.3f);
            std::vector<Vec2> p;
            for (int k = 1; k <= 7; ++k) p.push_back({R * std::sin(kHalfPi * k / 7), .55f - R * .5f * std::cos(kHalfPi * k / 7)});
            for (float t : {.3f, .6f}) p.push_back({R, lerpf(.55f, H, t)});
            for (int k = 7; k >= 0; --k) p.push_back({R * std::sin(kHalfPi * k / 7), H + R * .5f * std::cos(kHalfPi * k / 7)});
            a.lathe(p, tan, 48);
            for (float z : {.55f, H * .55f, H}) a.sleeve(Z * (z - .007f), Z * (z + .007f), R - .01f, R + .005f, tan, 48);
            a.box({0, R + .003f, 1.5f}, {.13f, .018f, .1f}, bright, .002f);
            // Sight glass column, level switch and automatic dump.
            for (float z : {.85f, 1.45f}) {
                a.tube({R * .6f, R * .7f, z}, {R * .6f, R + .17f, z}, .014f, grey, 10);
                a.as(valves).gate({R * .6f, R + .13f, z}, Y, X, .012f, grey, red);
            }
            a.box({R * .6f, R + .19f, 1.15f}, {.045f, .04f, .7f}, grey, .006f);
            a.box({R * .6f, R + .213f, 1.15f}, {.018f, .006f, .56f}, white);
            a.tube({-R * .5f, R * .75f, 1.05f}, {-R * .5f, R + .12f, 1.05f}, .05f, grey, 18);
            a.box({-R * .5f, R + .17f, 1.05f}, {.16f, .12f, .18f}, grey, .025f);
            a.tube({-.05f, R * .9f, 2.3f}, {-.05f, R + .07f, 2.3f}, .012f, oxide, 8);
            a.as(valves).gauge({-.05f, R + .06f, 2.3f}, Z, Y, .06f, oxide, black, white);
            a.as(piping).pipe({{0, 0, .35f}, {0, R + .16f, .22f}, {.72f, R + .16f, .22f}}, .025f, grey, .08f, 12);
            // Top outlet feeds the suction bottle; side inlet rises from grade.
            auto q = a.as(piping);
            q.tube(Z * (H + R * .42f), Z * (H + R * .5f + .1f), .1f, tan, 22);
            q.flange(Z * (H + R * .5f + .16f), Z, .1f, tan, 10);
            float tall = H + R * .5f + .55f;
            if (i == 0) q.pipe({Z * (tall - .33f), Z * tall, {-1.1f, 0, tall}, {-1.1f, 0, 2.95f}, {-1.1f, -1.91f, 2.95f}, {-1.1f, -1.91f, 2.45f}}, .1f, tan, .24f, 22);
            else q.pipe({Z * (tall - .33f), Z * tall, {-1.42f + (R - .3f) * .5f, 0, tall - .001f}, {-1.42f + (R - .3f) * .5f, -.03f, 2.3f + .3f * i}, {-1.42f, -.02f, 2.1f + .3f * i}},
                        .085f, tan, .2f, 22);
        }
    }

    void manifold() {
        auto a = group("Manifold piping", piping);
        // Suction and discharge headers with block valves behind the shelter.
        for (int k = 0; k < 2; ++k) {
            float y = k ? -3.72f : -3.12f, z = k ? .72f : 1.12f, r = k ? .13f : .155f;
            a.pipe({{6.72f, y, -.3f}, {6.72f, y, z}, {-6.72f, y, z}, {-6.72f, y, -.3f}}, r, k ? grey : tan, r * 2.6f, 28);
            for (float x : {5.3f, 1.9f, -2.6f}) a.flange({x, y, z}, X, r, k ? grey : tan, 12);
            for (float x : {4.55f, -4.6f}) a.as(valves).gate({x, y, z}, X, Z, r, grey, red, .8f);
            for (float x : {5.95f, 3.2f, .1f, -3.3f, -6.0f}) {
                a.as(frame).box({x, y, z * .5f + .04f}, {.1f, .1f, z - .16f}, zinc, .006f);
                a.as(frame).box({x, y, z - r - .02f}, {.2f, .22f, .03f}, zinc);
                a.sleeve({x - .025f, y, z}, {x + .025f, y, z}, r, r + .012f, zinc, 28);
            }
        }
        // Branches to the cylinders.
        for (float x : {-.6f, 1.2f}) {
            a.pipe({{x, -3.12f, 1.12f}, {x, -3.12f, 2.28f}, {x, -1.7f, 2.28f}}, .085f, tan, .2f, 22);
            a.as(valves).gate({x, -3.12f, 1.68f}, Z, -Y, .07f, grey, red, .7f);
            a.pipe({{x + .35f, -1.6f, .51f}, {x + .35f, -3.72f, .51f}, {x + .35f, -3.72f, .7f}}, .075f, tan, .18f, 20);
        }
        // Interstage lagged lines cross to the cooler headers.
        for (int i = 0; i < 3; ++i) {
            float y = -1.45f + i * .95f, z = 3.05f - i * .42f, r = .088f;
            a.pipe({{-3.52f, y, z}, {-2.45f, y, z}, {-2.45f, y, .95f - i * .1f}, {-1.05f, y * .55f + (i - 1) * .5f, .95f - i * .1f}}, r, lagging, .24f, 24);
            a.flange({-3.44f, y, z}, X, .08f, tan, 10);
            for (float d : {.3f, .75f, 1.2f, 1.65f})
                if (z - d > 1.2f - i * .1f) a.sleeve({-2.45f, y, z - d}, {-2.45f, y, z - d - .02f}, r, r + .004f, bright, 24);
        }
        // Relief line to a vent beyond the roof edge.
        a.pipe({{-2.95f, -3.72f, .8f}, {-2.95f, -3.72f, 5.9f}}, .045f, tan, .1f, 16);
        a.as(valves).local(at(-2.95f, -3.72f, 1.3f)).lathe({{.05f, 0}, {.1f, .03f}, {.1f, .18f}, {.055f, .2f}, {.055f, .44f}, {.046f, .46f}}, red, 24);
    }

    void exhaustSystem() {
        auto a = group("Exhaust", exhaust);
        float top = eave + rise + .72f;
        for (float s : sides) a.pipe({{5.3f, s * .93f, 1.81f}, {5.62f, s * .93f, 1.95f}, {5.62f, s * .5f, 2.7f}, {5.62f, -.25f, 3.1f}, {5.62f, -.25f, 3.6f}}, .11f, hot, .2f, 20);
        a.tube({5.62f, -.25f, 3.45f}, {5.62f, -.25f, top}, .19f, lagging, 32);
        a.local(at(5.62f, -.25f, eave + rise - .1f)).lathe({{.42f, 0}, {.3f, .16f}, {.21f, .22f}, {.21f, .3f}}, sheet, 32);
        // Horizontal hospital-grade silencer saddled over the ridge.
        auto m = a.local(at(4.05f, -.25f, top + .12f) * Mat4::rotation_y(kHalfPi));
        m.lathe({{0, -1.55f}, {.3f, -1.52f}, {.47f, -1.4f}, {.49f, -1.3f}, {.49f, 1.55f}, {.47f, 1.65f}, {.3f, 1.77f}, {0, 1.8f}}, hot, 48);
        for (float z : {-1.3f, -.4f, .6f, 1.55f}) m.sleeve(Z * (z - .02f), Z * (z + .02f), .48f, .505f, hot, 48);
        for (float x : {3.1f, 5.0f})
            for (float s : sides) {
                a.as(frame).beam({x, -.25f + s * .62f, roof(-.25f + s * .62f) + .02f}, {x, -.25f + s * .34f, top - .2f}, .07f, .07f, tan);
                a.as(frame).box({x, -.25f + s * .62f, roof(-.25f + s * .62f) + .05f}, {.22f, .2f, .03f}, tan);
            }
        a.pipe({{2.62f, -.25f, top + .12f}, {2.28f, -.25f, top + .12f}, {2.28f, -.25f, top + 1.75f}}, .17f, hot, .3f, 28);
        a.local(at(2.28f, -.25f, top + 1.75f)).lathe({{.17f, 0}, {.18f, 0}, {.18f, .02f}, {.155f, .02f}, {.155f, -.3f}, {0, -.3f}}, black, 28);
        auto cap = a.local(at(2.38f, -.25f, top + 1.79f) * Mat4::rotation_y(-.75f));
        cap.drum(.2f, .2f, 0, .012f, hot, 28);
    }

    void controls() {
        auto a = group("Control panel", control, at(1.45f, -2.55f, .16f) * Mat4::rotation_z(kPi));
        a.box({0, 0, 1.0f}, {1.25f, .42f, 1.7f}, grey, .015f);
        for (float s : sides) {
            a.box({s * .31f, .215f, 1.0f}, {.58f, .012f, 1.6f}, grey, .005f);
            a.box({s * .06f, .235f, 1.0f}, {.025f, .03f, .16f}, black, .005f);
        }
        a.box({-.31f, .224f, 1.4f}, {.36f, .008f, .26f}, black);
        for (int i = 0; i < 4; ++i) a.tube({.14f + i * .11f, .22f, 1.45f}, {.14f + i * .11f, .238f, 1.45f}, .022f, i % 2 ? red : yellow, 14);
        a.local(at(0, .02f, 1.93f) * Mat4::rotation_x(-.14f)).box({}, {1.45f, .75f, .025f}, sheet, .004f);
        auto t = a.as(control);
        t.pipe({{.4f, 0, 1.85f}, {.4f, 0, 4.0f}, {-1.8f, 0, 4.0f}, {-1.8f, -1.6f, 4.0f}}, .035f, zinc, .16f, 12);
        // Fire extinguisher cart and drum at the operator's side.
        auto d = group("Consumables", control, at(6.35f, 1.7f, .16f));
        for (float s : sides) {
            auto k = d.local(at(0, s * .33f, 0));
            k.lathe({{.285f, 0}, {.29f, .02f}, {.285f, .29f}, {.298f, .3f}, {.285f, .31f}, {.285f, .58f}, {.298f, .59f}, {.285f, .6f}, {.285f, .87f}, {.294f, .88f},
                     {.294f, .89f}, {.27f, .87f}, {0, .87f}}, s > 0 ? blueDrum : black, 40);
        }
        auto e = group("Extinguisher", control, at(x0 + .25f, y1 + .02f, .95f));
        e.lathe({{0, 0}, {.08f, .01f}, {.085f, .05f}, {.085f, .42f}, {.05f, .5f}, {.025f, .52f}, {.025f, .58f}, {0, .58f}}, red, 24);
        for (float z : {.1f, .36f}) e.box({0, -.07f, z}, {.2f, .14f, .025f}, black);
    }
    MaterialId blueDrum = finish("drum_blue", {.013f, .05f, .16f}, .12f, .42f);

    void build() {
        foundation();
        shelter();
        aerialCooler();
        gasEngine();
        compressorUnit();
        scrubbers();
        manifold();
        exhaustSystem();
        controls();
        int k = 0;
        for (Vec3 p : {Vec3{.2f, 2.35f, .7f}, {-.9f, 1.9f, .45f}, {3.8f, 1.7f, .55f}, {5.9f, -1.9f, .42f}, {4.4f, 2.75f, .35f}, {-3.0f, 1.9f, .4f}})
            leak({p.x, p.y, .1635f + .0006f * k++}, p.z, slab, base);
        auto spill = [](Vec3 p) { return .5f * std::exp(-(std::pow((p.x - 2.5f) / 3.5f, 2.f) + std::pow((p.y - 4.3f) / .5f, 2.f))); };
        auto ruts = [](Vec3 p) { return std::exp(-std::pow((std::abs(p.y - 5.75f) - .8f) / .2f, 2.f)) * (std::abs(p.x) < 8.4f ? 1 : 0); };
        auto covered = [](Vec3 p) { return std::abs(p.x) < 7.05f && std::abs(p.y) < 4.05f; };
        surfacing({0, .75f}, {8.7f, 6.1f}, {.162f, .153f, .137f}, spill, ruts, covered, 16000);
        out.terrain_hint.preferred_camera_dist = 22;
        out.terrain_hint.preferred_target_z = 2.6f;
        complete(96000);
    }
};

bool generate(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out = {};
    out.asset_name = "compressor_station_skid";
    out.category = "structure.energy";
    Compressor(out, seed, params, env).build();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("compressor_station_skid", "structure.energy",
                    "Sheltered engine-compressor skid with aerial cooler, scrubbers and flanged manifold piping", generate)
