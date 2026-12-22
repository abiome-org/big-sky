#include "sierra/geom_ops.hpp"
#include "sierra/plugin.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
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
    void angle(Vec3 a, Vec3 b, float leg, MaterialId mat, Vec3 up = Z) const {
        auto s = along(a, b, up);
        float run = length(b - a), t = std::max(.006f, leg * .1f);
        s.box({0, 0, -leg * .5f}, {run, t, leg}, mat);
        s.box({0, leg * .5f, -t * .5f}, {run, leg, t}, mat);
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

// Conventional crank-balanced unit. The well is toward -X and the prime mover
// toward +X. All moving parts are posed by solving the actual four-bar linkage.
struct Pumpjack : Site {
    using Site::Site;
    PartId base = out.register_part("Unit skid and concrete pad", "structure.foundation");
    PartId post = out.register_part("Samson post", "structure.frame");
    PartId walking = out.register_part("Walking beam", "machinery.beam");
    PartId head = out.register_part("Horsehead", "machinery.horsehead");
    PartId drive = out.register_part("Gear reducer and pitman linkage", "machinery.gearbox");
    PartId weight = out.register_part("Cranks and counterweights", "machinery.counterweight");
    PartId motor = out.register_part("Prime mover and belt guard", "machinery.motor");
    PartId well = out.register_part("Wellhead and flowline", "energy.wellhead");
    PartId rope = out.register_part("Bridle wire rope", "machinery.cable");
    PartId guard = out.register_part("Crank and belt guards", "infrastructure.barrier");
    PartId power = out.register_part("Controller and conduit", "energy.electrical");

    MaterialId paint = finish("unit_enamel",
                              clamp(Vec3{params.get_float("color_r", .02f), params.get_float("color_g", .057f),
                                         params.get_float("color_b", .036f)}, 0, 1), .085f, .44f);
    MaterialId trim = finish("counterweight_enamel", {.36f, .135f, .008f}, .46f, .5f);
    MaterialId grey = finish("motor_grey", {.085f, .098f, .104f}, .13f, .47f);
    MaterialId crude = finish("oily_grime", {.019f, .015f, .011f}, .027f, .36f, 0, {.03f, .02f, .013f});

    float front = 3.3f, tail = 2.75f, throwR = .95f;
    Vec3 saddle{0, 0, 5.35f}, shaft{2.75f, 0, 2.25f};
    float crank = 0, tilt = 0;
    Vec3 pin, equal;

    Vec3 beamPoint(float x, float z, float a) const {
        return saddle + Vec3{x * std::cos(a) + z * std::sin(a), 0, -x * std::sin(a) + z * std::cos(a)};
    }
    void pose() {
        float jitter = Rng(seed.child("crank")).range(-9, 9);
        crank = deg_to_rad(params.get_float("crank_deg", 322 + jitter));
        pin = shaft + Vec3{std::cos(crank), 0, std::sin(crank)} * throwR;
        float pitman = std::hypot(saddle.z - .52f - shaft.z, throwR), lo = -.6f, hi = .6f;
        for (int i = 0; i < 40; ++i) {
            tilt = (lo + hi) * .5f;
            (length(beamPoint(tail, -.52f, tilt) - pin) > pitman ? lo : hi) = tilt;
        }
        equal = beamPoint(tail, -.52f, tilt);
    }

    // Convex plate cut in the local XZ plane and extruded across Y.
    void plate(const Fab& a, const std::vector<Vec2>& p, float y0, float y1, MaterialId mat) const {
        Mesh m;
        m.default_material = mat;
        m.default_part = a.part;
        uint32_t n = p.size();
        for (float y : {y0, y1})
            for (auto q : p) m.positions.push_back({q.x, y, q.y});
        for (uint32_t i = 1; i + 1 < n; ++i) m.indices.insert(m.indices.end(), {0, i, i + 1, n, n + i + 1, n + i});
        for (uint32_t i = 0; i < n; ++i) {
            Vec2 u = p[i], v = p[(i + 1) % n];
            uint32_t b = m.positions.size();
            m.positions.insert(m.positions.end(), {{u.x, y0, u.y}, {u.x, y1, u.y}, {v.x, y1, v.y}, {v.x, y0, v.y}});
            m.indices.insert(m.indices.end(), {b, b + 1, b + 2, b, b + 2, b + 3});
        }
        geom_ops::compute_tangents(m);
        append_mesh(a.mesh, m, a.frame);
    }

    void foundation() {
        auto a = group("Slab and skid", base);
        a.box({2.35f, 0, -.09f}, {8.2f, 2.7f, .5f}, slab, .03f);
        a.box({-3.3f, 0, -.16f}, {1.9f, 1.9f, .4f}, slab, .025f);
        for (float s : sides) {
            a.ibeam({-1.45f, s * .72f, .31f}, {5.95f, s * .72f, .31f}, .3f, .24f, paint);
            for (float x : {-1.2f, .1f, 1.5f, 2.9f, 4.3f, 5.7f}) {
                a.box({x, s * .93f, .18f}, {.17f, .24f, .03f}, paint, .004f);
                a.box({x, s * .93f, .245f}, {.11f, .13f, .09f}, paint, .008f);
                a.tube({x, s * .98f, .1f}, {x, s * .98f, .36f}, .017f, oxide, 8);
                a.bolt({x, s * .98f, .3f}, Z, 1.5f);
            }
        }
        for (float x : {-1.35f, -.2f, 1.25f, 2.1f, 3.45f, 4.55f, 5.85f})
            a.ibeam({x, -.72f, .31f}, {x, .72f, .31f}, .24f, .18f, paint);
        a.grating({3.75f, -.6f, .4f}, {4.45f, .6f, .47f}, zinc);
    }

    void samson() {
        auto a = group("Samson post legs and ladder", post);
        Vec3 top = saddle - Z * .42f;
        std::array<Vec3, 4> foot{Vec3{-1.15f, -.86f, .46f}, {-1.15f, .86f, .46f}, {1.2f, .3f, .46f}, {1.2f, -.3f, .46f}};
        std::array<Vec3, 4> crown;
        for (int i = 0; i < 4; ++i) {
            crown[i] = top + Vec3{i < 2 ? -.17f : .17f, (foot[i].y > 0 ? 1 : -1) * .15f, 0};
            a.ibeam(foot[i], crown[i], .2f, .19f, paint, X);
            a.box(foot[i] + Z * .015f, {.42f, .36f, .03f}, paint, .004f);
            for (float u : sides)
                for (float v : sides) a.bolt(foot[i] + Vec3{u * .16f, v * .13f, .03f}, Z, 1.35f);
        }
        for (float t : {.16f, .43f, .69f}) {
            std::array<Vec3, 4> q;
            for (int i = 0; i < 4; ++i) q[i] = lerp(foot[i], crown[i], t);
            for (int i = 0; i < 4; ++i) a.angle(q[i], q[(i + 1) % 4], .1f, paint);
        }
        a.angle(lerp(foot[0], crown[0], .16f), lerp(foot[1], crown[1], .43f), .085f, paint);
        a.angle(lerp(foot[1], crown[1], .43f), lerp(foot[0], crown[0], .69f), .085f, paint);
        for (int i : {0, 1}) a.angle(lerp(foot[i], crown[i], .16f), lerp(foot[3 - i], crown[3 - i], .43f), .085f, paint);
        // Center bearing carries the rocking beam in a split pillow block.
        a.box(top + Z * .02f, {.74f, .62f, .05f}, paint, .006f);
        for (float s : sides) {
            a.box(top + Vec3{0, s * .235f, .17f}, {.42f, .13f, .3f}, paint, .03f);
            a.tube(saddle + Vec3{0, s * .16f, -.05f}, saddle + Vec3{0, s * .31f, -.05f}, .15f, paint, 28);
            for (float u : sides) a.bolt(top + Vec3{u * .28f, s * .24f, .045f}, Z, 1.6f);
        }
        a.tube(saddle + Vec3{0, -.35f, -.05f}, saddle + Vec3{0, .35f, -.05f}, .065f, bright, 20);

        Vec3 lo = (foot[0] + foot[1]) * .5f - X * .16f, hi = (crown[0] + crown[1]) * .5f - X * .16f;
        Vec3 up = normalize(hi - lo), back = normalize(cross(up, Y) * -1.f);
        if (back.x < 0) back = -back;
        a.local(Mat4::from_basis(cross(back, up), back, up, lo)).ladder(.1f, length(hi - lo) - .25f, zinc, yellow);
    }

    void beam() {
        auto a = group("Walking beam", walking, Mat4::translation(saddle) * Mat4::rotation_y(tilt));
        float h = .58f, lift = h * .5f + .06f;
        a.ibeam({-front + .42f, 0, lift}, {tail + .42f, 0, lift}, h, .3f, paint);
        a.box({0, 0, .035f}, {.6f, .34f, .07f}, paint, .008f);
        for (float x : {-2.55f, -1.75f, -.95f, -.24f, .24f, .95f, 1.75f, tail - .22f, tail + .22f})
            for (float s : sides) a.box({x, s * .08f, lift}, {.018f, .13f, h - .05f}, paint);
        for (float s : sides) {
            for (float u : {-.22f, .22f}) a.bolt({u, s * .12f, lift - h * .5f + .035f}, Z, 1.5f);
            a.box({tail, s * .13f, lift - h * .5f - .19f}, {.34f, .09f, .36f}, paint, .015f);
        }
        a.tube({tail, -.22f, -.52f}, {tail, .22f, -.52f}, .15f, paint, 28);
        a.tube({tail, -.34f, -.52f}, {tail, .34f, -.52f}, .06f, bright, 18);

        // The arc is struck from the center bearing, holding the polished rod
        // plumb through the full stroke. Tips are shallow and the throat deep.
        auto b = a.as(head);
        constexpr int n = 36;
        const float low = -.6f, high = .27f, w = .14f;
        Mesh m;
        m.default_material = paint;
        m.default_part = head;
        auto edge = [&](int i) { return lerpf(low, high, float(i) / n); };
        auto arc = [&](float t, float r) { return Vec3{-r * std::cos(t), 0, r * std::sin(t)}; };
        auto rear = [&](float t) {
            float throat = t > .1f ? std::exp(-std::pow((t - .1f) / .17f, 2.f)) : std::exp(-std::pow((t - .1f) / .36f, 2.f));
            return arc(t, front - .12f - .86f * throat);
        };
        auto quad = [&](Vec3 p, Vec3 q, Vec3 r, Vec3 s) {
            uint32_t k = m.positions.size();
            m.positions.insert(m.positions.end(), {p, q, r, s});
            m.indices.insert(m.indices.end(), {k, k + 1, k + 2, k, k + 2, k + 3});
        };
        for (int i = 0; i < n; ++i) {
            Vec3 f0 = arc(edge(i), front - .02f), f1 = arc(edge(i + 1), front - .02f), r0 = rear(edge(i)), r1 = rear(edge(i + 1));
            Vec3 y = Y * w;
            quad(f0 - y, r0 - y, r1 - y, f1 - y);
            quad(f0 + y, f1 + y, r1 + y, r0 + y);
            quad(r0 - y, r0 + y, r1 + y, r1 - y);
            Vec3 k = Y * .19f, g0 = arc(edge(i), front), g1 = arc(edge(i + 1), front);
            quad(g0 - k, g1 - k, g1 + k, g0 + k);
            quad(f0 - k, f0 + k, f1 + k, f1 - k);
            for (float s : sides) {
                // Raised lips keep both ropes on the face.
                Vec3 lip = Y * (s * .19f), u0 = arc(edge(i), front + .035f), u1 = arc(edge(i + 1), front + .035f);
                b.beam((f0 + u0) * .5f + lip, (f1 + u1) * .5f + lip, .012f, .058f, paint, u0 - f0);
                b.beam(r0 + Y * (s * w), r1 + Y * (s * w), .025f, .02f, paint, r1 - f1);
            }
        }
        for (float t : {low, high}) {
            Vec3 f = arc(t, front - .01f), r = rear(t);
            b.beam(f, r, 2 * w + .02f, .018f, paint, t < 0 ? -Z : Z);
        }
        geom_ops::compute_tangents(m);
        append_mesh(b.mesh, m, b.frame);
        for (float s : sides) {
            b.box({-front + .74f, s * .163f, lift}, {.62f, .02f, .5f}, paint, .004f);
            for (float x : {-.24f, 0.f, .24f})
                for (float z : {-.19f, .19f}) b.bolt({-front + .74f + x, s * .174f, lift + z}, Y * s, 1.4f);
            b.tube({-front + .34f, s * .14f, .74f}, {-front + .34f, s * .19f, .74f}, .06f, oxide, 16);
        }
        // Wire line clamps at the top of the head.
        b.box(arc(high - .035f, front + .03f), {.1f, .34f, .11f}, oxide, .012f);
    }

    void bridle() {
        CurveSet c;
        c.name = "Bridle strands";
        c.type = CurveSet::CurveType::RoundBSpline;
        c.material = finish("greased_wire_rope", {.052f, .047f, .042f}, .07f, .5f, .55f);
        c.part = rope;
        float level = 2.5f + front * tilt, x = saddle.x - front - .016f, top = tilt + .235f;
        for (float s : sides)
            for (int k = 0; k < 6; ++k) {
                std::vector<Vec3> p;
                auto lay = [&](Vec3 q, Vec3 n, float run) {
                    float a = kTwoPi * k / 6 + run * 15;
                    p.push_back(q + Y * (s * .1f + .0075f * std::cos(a)) + n * (.0075f * std::sin(a)));
                };
                float run = 0;
                for (float t = top; t > 0; t -= .018f, run += .06f)
                    lay(saddle + Vec3{-(front + .016f) * std::cos(t), 0, (front + .016f) * std::sin(t)},
                        {-std::cos(t), 0, std::sin(t)}, run);
                for (float z = saddle.z; z > level; z -= .06f, run += .06f) lay({x, 0, z}, -X, run);
                c.add_strand(p, std::vector<float>(p.size(), .0068f));
            }
        out.curves.push_back(std::move(c));

        auto a = group("Carrier bar and polished rod", well);
        for (float s : sides) {
            a.tube({x, s * .1f, level - .03f}, {x, s * .1f, level + .15f}, .026f, oxide, 14);
        }
        a.box({x, 0, level - .04f}, {.13f, .36f, .1f}, trim, .014f);
        a.box({x, 0, level + .06f}, {.09f, .085f, .1f}, oxide, .012f);
        for (float s : sides) a.bolt({x - .05f, s * .025f, level + .06f}, -X, .8f);
        a.tube({x, 0, 1.1f}, {x, 0, level + .42f}, .0175f, bright, 14);
        wellhead(a.local(at(x, 0, 0)));
    }

    void wellhead(Fab a) const {
        // Corrugated cellar ring, casing head, tubing head, pumping tee.
        for (int i = 0; i < 6; ++i)
            a.sleeve(Z * (-.32f + .07f * i), Z * (-.25f + .07f * i), .56f, .585f + .012f * (i % 2), zinc, 48);
        a.drum(.555f, .555f, -.2f, -.06f, crude, 36);
        a.drum(.122f, .122f, -.2f, .2f, oxide, 24);
        a.flange({0, 0, .22f}, Z, .115f, grey, 12);
        a.lathe({{.125f, .25f}, {.185f, .27f}, {.185f, .43f}, {.12f, .47f}}, grey);
        a.flange({0, 0, .51f}, Z, .1f, grey, 10);
        a.lathe({{.1f, .56f}, {.095f, .6f}, {.082f, .62f}, {.082f, .84f}, {.105f, .85f}, {.105f, .9f}, {.078f, .92f}}, grey);
        a.lathe({{.078f, .9f}, {.078f, .98f}, {.11f, .99f}, {.11f, 1.05f}, {.07f, 1.07f}, {.055f, 1.17f}, {.028f, 1.2f}, {.02f, 1.2f}},
                trim);
        a.lathe({{.084f, .845f}, {.088f, .86f}, {.02f, 1.215f}}, crude, 20);
        for (float s : sides) {
            a.tube({0, 0, 1.02f}, {0, s * .2f, 1.02f}, .02f, oxide, 10);
            a.tube({0, s * .2f, .97f}, {0, s * .2f, 1.07f}, .009f, oxide, 8);
            a.tube({0, 0, .35f}, {0, s * .3f, .35f}, .038f, grey, 14);
        }
        a.gate({0, .42f, .35f}, Y, Z, .034f, grey, red);
        a.gate({0, -.42f, .35f}, Y, Z, .034f, grey, red);
        a.tube({0, -.52f, .35f}, {0, -.62f, .35f}, .045f, oxide, 8);
        a.pipe({{0, 0, .73f}, {-.32f, 0, .73f}}, .038f, grey);
        a.gate({-.43f, 0, .73f}, X, Z, .036f, grey, red);
        a.pipe({{-.53f, 0, .73f}, {-.86f, 0, .73f}, {-.86f, 0, .28f}, {-.86f, 1.15f, .28f}, {-.86f, 1.42f, -.3f}}, .038f, zinc, .13f);
        a.pipe({{0, .54f, .35f}, {0, .72f, .35f}, {-.6f, .72f, .35f}, {-.6f, .72f, .28f}, {-.86f, .9f, .28f}}, .024f, zinc, .07f);
        a.gauge({-.72f, 0, .765f}, Z, normalize(Vec3{-.3f, 1, .1f}), .05f, oxide, black, white);
        a.box({-.86f, .75f, .08f}, {.11f, .1f, .36f}, zinc, .004f);
    }

    void reducer() {
        auto a = group("Gear reducer", drive);
        // Pedestal and double-reduction casing split at the shaft centerline.
        for (float s : sides) {
            for (float x : {1.95f, 3.35f}) a.ibeam({x, s * .27f, .46f}, {x, s * .24f, 1.6f}, .22f, .18f, paint, X);
            a.angle({1.95f, s * .27f, .55f}, {3.35f, s * .27f, 1.55f}, .09f, paint);
            a.ibeam({1.82f, s * .24f, 1.66f}, {3.72f, s * .24f, 1.66f}, .16f, .2f, paint);
        }
        auto g = a.local(Mat4::translation(shaft));
        plate(g, {{-.72f, 0}, {-.7f, -.46f}, {-.6f, -.51f}, {.92f, -.51f}, {1.0f, -.42f}, {1.02f, 0}}, -.25f, .25f, paint);
        plate(g, {{1.02f, 0}, {.98f, .22f}, {.82f, .33f}, {.5f, .42f}, {.25f, .56f}, {0, .6f}, {-.3f, .55f}, {-.55f, .38f}, {-.72f, 0}},
              -.25f, .25f, paint);
        g.box({.15f, 0, 0}, {1.86f, .6f, .055f}, paint, .006f);
        g.box({.1f, 0, -.52f}, {1.78f, .62f, .05f}, paint, .006f);
        for (float s : sides) {
            for (int i = 0; i < 9; ++i) g.bolt({-.7f + i * .21f, s * .28f, .028f}, Z, 1.1f);
            for (float x : {-.45f, .3f, .85f}) g.box({x, s * .262f, -.26f}, {.025f, .035f, .46f}, paint);
            for (auto [x, r] : {std::pair{0.f, .24f}, {.52f, .15f}, {.84f, .11f}}) {
                g.tube({x, s * .24f, 0}, {x, s * .3f, 0}, r, paint, 32);
                for (int i = 0; i < 6; ++i) {
                    Vec3 d = turned(Z, Y, kTwoPi * (i + .5f) / 6) * (r * .8f);
                    g.bolt(d + Vec3{x, s * .3f, 0}, Y * s, .8f);
                }
            }
        }
        g.box({.05f, 0, .6f}, {.3f, .24f, .03f}, paint, .006f);
        g.tube({.42f, 0, .4f}, {.42f, 0, .56f}, .03f, zinc, 12);
        g.tube({0, -.72f, 0}, {0, .72f, 0}, .115f, bright, 28);
        // Weeping shaft seals leave a tail of oil on the casing.
        for (float s : sides) g.box({0, s * .2535f, -.35f}, {.1f, .004f, .28f}, crude);

        for (float s : sides) {
            auto c = g.as(weight).local(Mat4::rotation_y(-crank));
            float y = s * .62f;
            plate(c, {{-.34f, -.14f}, {-.24f, -.3f}, {0, -.34f}, {1.82f, -.23f}, {1.86f, -.17f}, {1.86f, .17f}, {1.82f, .23f}, {0, .34f},
                      {-.24f, .3f}, {-.34f, .14f}},
                  y - .075f, y + .075f, paint);
            c.tube({0, y - .11f, 0}, {0, y + .11f, 0}, .23f, paint, 32);
            c.box({.17f, y + s * .1f, 0}, {.14f, .03f, .05f}, oxide, .004f);
            for (float k : sides) {
                std::vector<Vec2> shoe{{.58f, .3f}, {1.8f, .25f}, {1.98f, .32f}, {2.03f, .46f}, {1.97f, .62f}, {1.8f, .74f},
                                       {1.5f, .8f}, {1.1f, .76f}, {.78f, .62f}, {.62f, .45f}};
                std::vector<Vec2> inner{{.9f, .37f}, {1.75f, .33f}, {1.86f, .46f}, {1.72f, .62f}, {1.45f, .68f}, {1.12f, .64f}};
                // Round the cast corners by cutting them twice.
                for (auto* p : {&shoe, &inner})
                    for (int pass = 0; pass < 2; ++pass) {
                        std::vector<Vec2> soft;
                        for (size_t i = 0; i < p->size(); ++i) {
                            Vec2 u = (*p)[i], v = (*p)[(i + 1) % p->size()];
                            soft.push_back(u + (v - u) * .25f);
                            soft.push_back(u + (v - u) * .75f);
                        }
                        *p = std::move(soft);
                    }
                if (k < 0) {
                    for (auto* p : {&shoe, &inner}) {
                        for (auto& q : *p) q.y = -q.y;
                        std::reverse(p->begin(), p->end());
                    }
                }
                plate(c, shoe, y - .13f, y + .13f, trim);
                plate(c, inner, s > 0 ? y + .13f : y - .145f, s > 0 ? y + .145f : y - .13f, trim);
                for (float x : {.86f, 1.66f}) {
                    c.box({x, y + s * .11f, k * .27f}, {.15f, .09f, .13f}, oxide, .01f);
                    c.bolt({x, y + s * .156f, k * .27f}, Y * s, 2);
                }
            }
            for (float x : {throwR - .28f, throwR, throwR + .28f})
                c.tube({x, y + s * .07f, 0}, {x, y + s * .082f, 0}, .085f, x == throwR ? paint : oxide, 20);
            c.tube({throwR, y, 0}, {throwR, s * 1.02f, 0}, .06f, bright, 20);
            c.tube({throwR, s * .85f, 0}, {throwR, s * 1.0f, 0}, .135f, paint, 28);
            for (int i = 0; i < 4; ++i)
                c.bolt(Vec3{throwR, s * 1.0f, 0} + turned(Z, Y, kHalfPi * i) * .1f, Y * s);

            Vec3 q = pin + Y * (s * .925f), e = equal + Y * (s * .925f);
            Vec3 u = normalize(e - q);
            a.box(q + u * .16f, {.2f, .1f, .16f}, paint, .02f);
            a.tube(q + u * .15f, e - u * .12f, .062f, paint, 18);
            a.along(q + u * .1f, q + u * .5f, Y).box({}, {.4f, .16f, .1f}, paint, .014f);
            a.along(e - u * .4f, e - u * .02f, Y).box({}, {.38f, .16f, .1f}, paint, .014f);
            a.box(e, {.24f, .15f, .2f}, paint, .02f);
            for (float x : {-.07f, .07f}) a.bolt(e + Vec3{x, 0, .1f}, Z, 1.3f);
        }
        auto e = a.local(Mat4::translation(equal));
        e.box({}, {.22f, 1.72f, .26f}, paint, .015f);
        for (float s : sides) {
            e.box({0, s * .45f, .14f}, {.28f, .78f, .025f}, paint);
            e.box({0, s * .45f, -.14f}, {.28f, .78f, .025f}, paint);
        }
        // Brake drum, lever and pull rod on the far side of the high-speed shaft.
        g.tube({.84f, -.31f, 0}, {.84f, -.43f, 0}, .2f, oxide, 32);
        a.pipe({{shaft.x + .84f, -.4f, 2.05f}, {4.7f, -.4f, .72f}, {5.6f, -.58f, .55f}}, .009f, oxide, .1f, 8);
        a.beam({5.6f, -.58f, .42f}, {5.92f, -.58f, 1.35f}, .02f, .05f, red);
    }

    void primeMover() {
        auto a = group("Motor on slide rails", motor);
        Vec3 c{5.1f, -.03f, .99f};
        for (float s : sides) {
            a.ibeam({4.62f, s * .32f, .54f}, {5.72f, s * .32f, .54f}, .16f, .12f, paint);
            a.box({c.x + s * .19f, c.y, .67f}, {.1f, .54f, .09f}, grey, .008f);
        }
        a.box({5.17f, 0, .635f}, {.9f, .78f, .025f}, paint);
        auto m = a.local(Mat4::translation(c) * Mat4::rotation_x(-kHalfPi));
        m.lathe({{0, -.4f}, {.12f, -.4f}, {.23f, -.35f}, {.25f, -.27f}, {.225f, -.26f}, {.225f, .26f}, {.25f, .27f}, {.23f, .33f},
                 {.1f, .37f}, {0, .37f}}, grey, 40);
        for (int i = 0; i < 40; ++i) {
            Vec3 d = radial(kTwoPi * i / 40);
            m.along(d * .24f - Z * .25f, d * .24f + Z * .25f, d).box({}, {.5f, .007f, .05f}, grey);
        }
        a.box(c + Vec3{.02f, -.05f, .3f}, {.24f, .22f, .15f}, grey, .015f);
        a.tube(c + Y * .33f, c + Y * .47f, .03f, bright, 14);

        // Sheet guard wraps the sheaves and belts in one tangent envelope.
        Vec2 p{shaft.x + .84f, shaft.z}, q{c.x, c.z};
        float r0 = .56f, r1 = .23f, run = length(q - p), dir = std::atan2(q.y - p.y, q.x - p.x);
        float spread = std::acos((r0 - r1) / run);
        auto outline = [&](float grow) {
            std::vector<Vec2> loop;
            for (int i = 0; i <= 14; ++i) {
                float t = dir - spread + 2 * spread * i / 14;
                loop.push_back(q + Vec2{std::cos(t), std::sin(t)} * (r1 + grow));
            }
            for (int i = 0; i <= 26; ++i) {
                float t = dir + spread + (kTwoPi - 2 * spread) * i / 26;
                loop.push_back(p + Vec2{std::cos(t), std::sin(t)} * (r0 + grow));
            }
            return loop;
        };
        plate(a, outline(0), .315f, .47f, paint);
        auto loop = outline(.012f);
        for (size_t i = 0; i < loop.size(); ++i) {
            Vec2 u = loop[i], v = loop[(i + 1) % loop.size()];
            for (float y : {.318f, .467f}) a.beam({u.x, y, u.y}, {v.x, y, v.y}, .012f, .024f, yellow, Y);
        }
        // Louvered relief punched into the outer face.
        for (int i = -5; i <= 5; ++i) {
            float half = std::sqrt(std::max(0.f, .2f - .0068f * i * i));
            a.box({p.x, .472f, p.y + i * .078f}, {2 * half * .8f, .012f, .02f}, black);
        }
        for (float t : {.35f, .8f}) {
            Vec2 s = p + (q - p) * t;
            a.beam({s.x, .39f, .46f}, {s.x, .39f, s.y - .2f}, .05f, .05f, paint);
        }
    }

    // Welded-wire guard panel, one metre by one and a half.
    InstanceGroup panel() {
        Prototype p;
        p.name = "Expanded mesh guard panel";
        Fab a{p.meshes.emplace_back(), guard, bolts};
        for (float s : sides) a.tube({s * .49f, 0, .08f}, {s * .49f, 0, 1.4f}, .019f, yellow, 8);
        for (float z : {.1f, .74f, 1.38f}) a.tube({-.49f, 0, z}, {.49f, 0, z}, .017f, yellow, 8);
        CurveSet c;
        c.material = finish("dull_guard_mesh", {.1f, .1f, .094f}, .12f, .6f, .3f);
        c.part = guard;
        for (int i = 1; i < 20; ++i) c.add_strand({{-.49f + i * .049f, 0, .1f}, {-.49f + i * .049f, 0, 1.38f}}, {.0016f, .0016f});
        for (int i = 1; i < 26; ++i) c.add_strand({{-.49f, .002f, .1f + i * .049f}, {.49f, .002f, .1f + i * .049f}}, {.0016f, .0016f});
        p.curves.push_back(std::move(c));
        return repeated(std::move(p));
    }
    void guards() {
        auto fence = panel();
        auto a = group("Guard posts and rails", guard);
        auto run = [&](Vec3 from, Vec3 to) {
            int n = std::max(1, int(std::round(length(to - from))));
            Vec3 u = normalize(to - from);
            for (int i = 0; i <= n; ++i) {
                Vec3 q = lerp(from, to, float(i) / n);
                a.tube(q - Z * .08f, q + Z * 1.46f, .028f, yellow, 10);
                a.box(q + Z * .012f, {.15f, .15f, .018f}, yellow);
                if (i == n) break;
                Rng r(seed.child("panel", fence.count()));
                float lean = r.normal(0, .012f) + (r.chance(.4f * env.wind_damage) ? .32f * env.wind_damage : 0);
                Vec3 mid = lerp(from, to, (i + .5f) / n);
                fence.add(Mat4::from_basis(u, cross(Z, u), Z, mid) * Mat4::rotation_x(lean) *
                          Mat4::scale({length(to - from) / n * .96f, 1, 1}));
            }
        };
        float w = 1.27f, z = .16f;
        run({.55f, w, z}, {5.95f, w, z});
        run({5.95f, w, z}, {5.95f, -w, z});
        run({5.95f, -w, z}, {.55f, -w, z});
        out.instances.push_back(std::move(fence));
        // Low pipe bollards keep service trucks off the wellhead.
        for (float s : sides) {
            a.pipe({{-4.42f, s * 1.18f, -.4f}, {-4.42f, s * 1.18f, 1}, {-2.35f, s * 1.18f, 1}, {-2.35f, s * 1.18f, -.4f}}, .045f, yellow, .2f, 14);
        }
    }

    void controls() {
        auto a = group("Pump-off controller", power, at(4.7f, -2.45f, 0));
        for (float s : sides) {
            a.box({s * .5f, 0, .75f}, {.08f, .08f, 2.1f}, zinc, .006f);
        }
        for (float z : {.85f, 1.55f}) a.box({0, .03f, z}, {1.2f, .042f, .042f}, zinc);
        a.box({-.14f, -.13f, 1.22f}, {.62f, .28f, .88f}, grey, .015f);
        a.box({-.14f, -.275f, 1.22f}, {.57f, .015f, .82f}, grey, .006f);
        a.box({-.14f, -.13f, 1.69f}, {.7f, .36f, .025f}, grey);
        a.box({.12f, -.295f, 1.22f}, {.03f, .03f, .12f}, black, .006f);
        a.box({-.2f, -.285f, 1.4f}, {.2f, .006f, .13f}, black);
        a.box({.4f, -.09f, 1.28f}, {.26f, .18f, .42f}, grey, .01f);
        a.box({.4f, -.183f, 1.36f}, {.16f, .004f, .11f}, yellow);
        a.pipe({{-.1f, -.13f, .78f}, {-.1f, -.13f, -.25f}}, .032f, zinc);
        a.pipe({{.4f, -.09f, 1.07f}, {.4f, -.09f, -.25f}}, .026f, zinc);
        a.pipe({{.35f, 1.75f, -.25f}, {.35f, 1.75f, 1.1f}, {.4f, 2.28f, 1.24f}}, .022f, black, .12f, 10);
    }

    void build() {
        pose();
        foundation();
        samson();
        beam();
        bridle();
        reducer();
        primeMover();
        guards();
        controls();
        leak({-3.3f, .02f, .0445f}, .54f, slab, base);
        leak({-3.55f, -.42f, .046f}, .3f, slab, base);
        leak({2.7f, .48f, .1655f}, .5f, slab, base);
        leak({3.2f, -.76f, .1655f}, .33f, slab, base);
        auto spill = [&](Vec3 p) {
            float w = std::exp(-(std::pow((p.x + 3.45f) / .95f, 2.f) + std::pow((p.y - .15f) / .8f, 2.f)));
            float g = .75f * std::exp(-(std::pow((p.x - 2.9f) / 1.5f, 2.f) + std::pow(p.y / 1.6f, 2.f)));
            return .95f * w + g;
        };
        auto ruts = [](Vec3 p) {
            float path = p.y - 2.9f - .012f * (p.x - 1) * (p.x - 1);
            return std::exp(-std::pow((std::abs(path) - .85f) / .2f, 2.f)) * smoothstep(-5.6f, -4.4f, p.x);
        };
        auto covered = [](Vec3 p) {
            return (p.x > -1.8f && p.x < 6.5f && std::abs(p.y) < 1.38f) || (std::abs(p.x + 3.3f) < .98f && std::abs(p.y) < .98f);
        };
        surfacing({1.1f, .35f}, {6.6f, 4.5f}, {.215f, .186f, .146f}, spill, ruts, covered, 15000);
        out.terrain_hint.preferred_camera_dist = 17;
        out.terrain_hint.preferred_target_z = 3.1f;
        complete(14800);
    }
};

bool generate(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out = {};
    out.asset_name = "nodding_donkey_pumpjack";
    out.category = "structure.energy";
    Pumpjack(out, seed, params, env).build();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("nodding_donkey_pumpjack", "structure.energy",
                    "Conventional beam pumping unit with crank counterweights, belt drive and polished-rod wellhead", generate)
