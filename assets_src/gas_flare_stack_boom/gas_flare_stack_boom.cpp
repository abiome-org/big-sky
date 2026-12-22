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
    void rail(const std::vector<Vec3>& p, MaterialId mat, float height = 1.07f, bool toe = true, float gap = 1.5f) const {
        for (size_t i = 0; i + 1 < p.size(); ++i) {
            Vec3 a = p[i], b = p[i + 1];
            int n = std::max(1, int(std::ceil(length(b - a) / gap)));
            for (float h : {height * .52f, height}) tube(a + Z * h, b + Z * h, .0215f, mat, 8);
            for (int k = i ? 1 : 0; k <= n; ++k) {
                Vec3 q = lerp(a, b, float(k) / n);
                tube(q - Z * .05f, q + Z * height, .0215f, mat, 8);
                box(q + Z * .008f, {.11f, .11f, .014f}, mat);
            }
            if (toe) beam(a + Z * .055f, b + Z * .055f, .006f, .1f, mat);
        }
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

// Elevated flare. Gas enters from -X, drops liquids in the horizontal
// knockout drum, passes the liquid seal and rises through the riser.
struct Flare : Site {
    using Site::Site;
    PartId tower = out.register_part("Support derrick", "structure.derrick");
    PartId riser = out.register_part("Flare riser and seal", "energy.flare_stack");
    PartId tip = out.register_part("Flare tip and pilots", "energy.flare_tip");
    PartId drum = out.register_part("Knockout drum", "energy.pressure_vessel");
    PartId piping = out.register_part("Flare header and drains", "energy.pipe");
    PartId access = out.register_part("Ladder, platforms and rails", "infrastructure.access");
    PartId base = out.register_part("Piers and equipment slabs", "structure.foundation");
    PartId panel = out.register_part("Ignition panel and conduit", "energy.electrical");
    PartId guy = out.register_part("Guy wires", "structure.cable");
    PartId fire = out.register_part("Flame", "effect.flame");

    MaterialId steel = finish("aluminized_grey", {.225f, .235f, .235f}, .29f, .46f, .3f);
    MaterialId vessel = finish("vessel_silver", {.34f, .345f, .335f}, .41f, .46f, .1f);
    MaterialId stripe = finish("aviation_red", {.37f, .052f, .018f}, .5f, .47f);
    MaterialId stainless = finish("stainless_shell", {.3f, .285f, .26f}, .33f, .38f, .85f);
    MaterialId heat = finish("heat_tinted_alloy", {.15f, .098f, .067f}, .19f, .5f, .62f, {.05f, .03f, .025f});
    MaterialId soot = finish("soot_scale", {.027f, .023f, .021f}, .034f, .85f, .1f, {.018f, .016f, .015f});

    float height = clampf(params.get_float("height", 28), 18, 45);
    bool guyed = params.get_string("support", "derrick") == "guyed";
    float deckZ = height - 4.6f, r = .19f;
    float half(float z) const { return lerpf(1.95f, .62f, saturate((z - .45f) / (deckZ - .45f))); }
    Vec3 leg(int i, float z) const {
        float w = half(z);
        return {i == 1 || i == 2 ? w : -w, i > 1 ? w : -w, z};
    }

    void derrick() {
        auto a = group("Trussed derrick", tower);
        constexpr int bays = 11;
        std::vector<float> z{.45f};
        for (int i = 1; i <= bays; ++i) {
            float t = float(i) / bays;
            z.push_back(lerpf(.45f, deckZ, t * (1.3f - .3f * t)));
        }
        for (int i = 0; i < 4; ++i) {
            Vec3 p = leg(i, .45f);
            a.as(base).box({p.x, p.y, -.15f}, {.95f, .95f, 1.1f}, slab, .03f);
            a.box(p - Z * .03f, {.52f, .52f, .035f}, zinc, .004f);
            for (float u : sides)
                for (float v : sides) a.bolt(p + Vec3{u * .19f, v * .19f, -.01f}, Z, 1.9f);
            for (int k = 0; k < bays; ++k) {
                a.tube(leg(i, z[k]), leg(i, z[k + 1]), lerpf(.095f, .062f, k / 10.f), steel, 16);
                if (k) {
                    a.facing(leg(i, z[k]), leg(i, z[k + 1]) - leg(i, z[k])).drum(.145f, .145f, -.022f, .022f, steel, 20);
                    for (int b = 0; b < 6; ++b) {
                        Vec3 q = leg(i, z[k]) + radial(kTwoPi * b / 6) * .12f;
                        a.bolt(q + Z * .022f, Z, .9f);
                    }
                }
            }
        }
        for (int k = 0; k <= bays; ++k)
            for (int f = 0; f < 4; ++f) {
                int g = (f + 1) % 4;
                Vec3 p = leg(f, z[k]), q = leg(g, z[k]), n = f == 0 ? -Y : f == 1 ? X : f == 2 ? Y : -X;
                float w = lerpf(.09f, .06f, float(k) / bays);
                if (k) a.angle(p, q, w, steel, n);
                if (k == bays) continue;
                Vec3 u = leg(f, z[k + 1]), v = leg(g, z[k + 1]);
                a.angle(p, v, w * .85f, steel, n);
                a.angle(q + n * .02f, u + n * .02f, w * .85f, steel, n);
                a.along(lerp(p, v, .5f) - (q - p) * .001f, lerp(p, v, .5f) + (q - p) * .05f).box({}, {.16f, .02f, .16f}, steel);
            }
        // Sliding guides hold the riser at each second panel.
        for (int k = 2; k <= bays; k += 2) {
            for (int i = 0; i < 4; ++i) a.angle(leg(i, z[k]), normalize(leg(i, 0) * Vec3{1, 1, 0}) * (r + .05f) + Z * z[k], .06f, steel);
            a.sleeve(Z * (z[k] - .07f), Z * (z[k] + .07f), r + .02f, r + .055f, steel, 28);
        }
    }

    void guys() {
        auto a = group("Guy anchors", guy);
        CurveSet c;
        c.name = "Bridge strand";
        c.type = CurveSet::CurveType::RoundBSpline;
        c.material = zinc;
        c.part = guy;
        for (int i = 0; i < 3; ++i) {
            Vec3 d = radial(kTwoPi * i / 3 + .52f), foot = d * 7.4f;
            a.as(base).box(foot - Z * .1f, {1, 1, .75f}, slab, .03f);
            a.tube(foot + Z * .2f, foot + Z * .62f - d * .3f, .03f, zinc, 12);
            for (float h : {deckZ * .5f, deckZ - .4f}) {
                Vec3 hi = d * r + Z * h, lo = foot + Z * .6f - d * .29f;
                std::vector<Vec3> p;
                for (int k = 0; k <= 16; ++k) p.push_back(lerp(lo, hi, k / 16.f) - Z * (.012f * h * k / 16.f * (1 - k / 16.f)));
                c.add_strand(p, std::vector<float>(p.size(), .012f));
                a.sleeve(Z * (h - .08f), Z * (h + .08f), r, r + .05f, zinc, 24);
                a.tube(lerp(lo, hi, .012f), lerp(lo, hi, .035f), .024f, zinc, 10);
            }
        }
        out.curves.push_back(std::move(c));
    }

    void stack() {
        auto a = group("Riser", riser);
        // Liquid seal pot carries the riser on a skirt.
        a.as(base).drum(1.0f, 1.0f, -.5f, .3f, slab, 48);
        a.lathe({{.66f, .3f}, {.66f, .34f}, {.52f, .34f}, {.52f, .95f}}, vessel, 40);
        for (int i = 0; i < 12; ++i) {
            Vec3 d = radial(kTwoPi * i / 12);
            a.bolt(d * .6f + Z * .34f, Z, 1.4f);
            a.along(d * .52f + Z * .43f, d * .64f + Z * .43f).box({}, {.12f, .015f, .17f}, vessel);
        }
        a.lathe({{.52f, .95f}, {.54f, .97f}, {.54f, 2.55f}, {.5f, 2.72f}, {.38f, 2.9f}, {r + .04f, 3.05f}, {r, 3.15f}}, vessel, 44);
        float top = height - 3.6f;
        for (float z = 3.15f; z < top; z += 3.05f) {
            float end = std::min(top, z + 3.05f);
            bool band = params.get_float("aviation_bands", 1) > .5f && end > height * .55f && int((z - 3.15f) / 3.05f) % 2;
            a.drum(r, r, z, end, band ? stripe : steel, 36);
            a.sleeve(Z * (end - .011f), Z * (end + .011f), r - .01f, r + .006f, band ? stripe : steel, 36);
        }
        a.flange({0, 0, 3.3f}, Z, r, steel, 12);
        a.flange({0, 0, top}, Z, r, steel, 12);
        // Molecular seal: the double-walled bulge that keeps air out of the riser.
        a.lathe({{r, top + .06f}, {.24f, top + .12f}, {.37f, top + .24f}, {.39f, top + .32f}, {.39f, top + .92f}, {.36f, top + 1.02f},
                 {.24f, top + 1.14f}, {r, top + 1.2f}}, stainless, 44);
        a.flange({0, 0, top + 1.3f}, Z, r, stainless, 12);

        auto t = a.as(tip);
        float lo = top + 1.36f;
        t.lathe({{r, lo}, {r, height - 1.25f}}, stainless, 40);
        t.lathe({{r + .001f, height - 1.25f}, {r + .001f, height - .55f}}, heat, 40);
        t.lathe({{r + .002f, height - .55f}, {r + .012f, height - .5f}, {r + .012f, height - .24f}, {r - .02f, height - .2f}, {r - .02f, height - 1.2f}},
                soot, 40);
        for (int i = 0; i < 6; ++i) t.box(radial(kTwoPi * i / 6) * (r - .05f) + Z * (height - .3f), {.07f, .07f, .1f}, soot, .01f);
        // Wind fence plates overlap around the tip with open slots between.
        float shroud = .47f;
        for (int i = 0; i < 12; ++i) {
            float mid = kTwoPi * i / 12;
            Rng q(seed.child("petal", i));
            float warp = q.normal(0, .02f * (1 + wear)), burn = q.uniform();
            auto& m = out.meshes.emplace_back();
            m.name = "Wind fence petal";
            m.default_part = tip;
            m.default_material = heat;
            m.double_sided = true;
            constexpr int nu = 14, nv = 44;
            // Oxide colors creep down the plate in fingers below the soot.
            constexpr std::array<Vec4, 6> ramp{Vec4{.3f, .285f, .26f, .33f}, {.24f, .195f, .13f, .29f}, {.145f, .083f, .05f, .18f},
                                               {.066f, .06f, .063f, .1f}, {.032f, .027f, .024f, .04f}, {.024f, .021f, .019f, .03f}};
            for (int j = 0; j <= nv; ++j)
                for (int k = 0; k <= nu; ++k) {
                    float v = float(j) / nv, an = mid + (float(k) / nu - .5f) * .47f;
                    float rad = shroud + .05f * v * v + warp * v * v + .012f * std::sin(an * 9 + v * 4);
                    m.positions.push_back(radial(an) * rad + Z * (height - 1.32f + 1.25f * v));
                    m.uvs.push_back({float(k) / nu, v});
                    float level = 1.05f * v + .16f * burn + .35f * fbm(Vec3{an * 4, v * 1.7f, 3.7f * i}, 4) +
                                  .12f * gradient_noise(Vec3{an * 27, v * 3, 9}) - .22f;
                    float q = clampf(level * 6, 0, 4.99f);
                    Vec4 c0 = ramp[int(q)], c1 = ramp[int(q) + 1];
                    float f = q - int(q);
                    m.vertex_albedo.push_back({lerpf(c0.x, c1.x, f), lerpf(c0.y, c1.y, f), lerpf(c0.z, c1.z, f), lerpf(c0.w, c1.w, f)});
                    if (!j || !k) continue;
                    uint32_t d = m.positions.size() - 1, c = d - 1, b = d - nu - 1, a0 = b - 1;
                    m.indices.insert(m.indices.end(), {a0, b, d, a0, d, c});
                }
            geom_ops::compute_tangents(m);
            Vec3 d = radial(mid);
            t.beam(d * r + Z * (height - 1.18f), d * shroud + Z * (height - 1.18f), .03f, .008f, heat);
            t.beam(d * r + Z * (height - .72f), d * (shroud + .02f) + Z * (height - .72f), .03f, .008f, heat);
        }
        t.local(at(0, 0, height - 1.32f)).torus(shroud, .014f, stainless, 48, 8);

        // Three pilots with gas, ignition and thermocouple lines.
        for (int i = 0; i < 3; ++i) {
            Vec3 d = radial(kTwoPi * i / 3 + .3f), e = radial(kTwoPi * i / 3 + .47f);
            t.pipe({d * .3f + Z * (deckZ + .4f), d * .3f + Z * (height - 1.5f), d * .62f + Z * (height - 1.3f), d * .62f + Z * (height - .35f),
                    d * .5f + Z * (height - .1f)}, .019f, stainless, .12f, 10);
            t.facing(d * .57f + Z * (height - .24f), d * -.12f + Z * .25f).lathe({{.02f, 0}, {.045f, .03f}, {.045f, .2f}, {.036f, .21f}}, soot, 18);
            t.pipe({e * .3f + Z * (deckZ + .4f), e * .3f + Z * (height - 1.6f), e * .6f + Z * (height - 1.4f), e * .6f + Z * (height - .4f)}, .011f,
                   heat, .1f, 8);
            t.beam(d * r + Z * (height - 1.0f), d * .62f + Z * (height - 1.0f), .03f, .008f, heat);
            // Down the tower to the ignition panel.
            Vec3 w{.42f + .07f * i, -.5f, 0};
            auto l = a.as(piping);
            float z0 = 1.05f;
            Vec3 lower{half(4) - .3f - .07f * i, -half(4) - .07f, 0};
            l.pipe({d * .3f + Z * (deckZ + .42f), Vec3{w.x, -half(deckZ) - .07f, deckZ - .3f}, lower + Z * 4.f, lower + Z * z0,
                    Vec3{lower.x, -3.15f, z0}}, .017f, zinc, .16f, 8);
        }
    }

    void accessways() {
        auto a = group("Tip service platform", access);
        // Octagonal deck around the seal, with the ladder arriving on +Y.
        float w = 1.42f;
        for (float s : sides) {
            a.grating({s < 0 ? -w : .36f, -w, deckZ - .1f}, {s < 0 ? -.36f : w, w, deckZ}, zinc, .075f);
            a.grating({-.36f, s < 0 ? -w : .36f, deckZ - .1f}, {.36f, s < 0 ? -.36f : w - .55f, deckZ}, zinc, .075f);
            a.ibeam({s * .62f, -w, deckZ - .2f}, {s * .62f, w, deckZ - .2f}, .16f, .1f, steel);
            a.ibeam({-w, s * .62f, deckZ - .33f}, {w, s * .62f, deckZ - .33f}, .16f, .1f, steel);
            for (float t : sides) a.angle({s * w, t * .62f, deckZ - .3f}, {s * half(deckZ - 1.3f), t * half(deckZ - 1.3f), deckZ - 1.3f}, .06f, steel);
        }
        a.rail({{.4f, w, deckZ}, {w, w, deckZ}, {w, -w, deckZ}, {-w, -w, deckZ}, {-w, w, deckZ}, {-.4f, w, deckZ}}, yellow);

        float mid = deckZ * .5f;
        auto climb = [&](float z0, float z1, float x) {
            Vec3 lo{x, half(z0) + .2f, z0}, hi{x, half(z1) + .2f, z1};
            Vec3 up = normalize(hi - lo), back = normalize(-Y - up * dot(-Y, up));
            a.local(Mat4::from_basis(cross(back, up), back, up, lo)).ladder(.05f, length(hi - lo), zinc, yellow);
        };
        climb(.35f, mid, -.42f);
        climb(mid, deckZ, .12f);
        float y = half(mid);
        a.grating({-.95f, y - .02f, mid - .1f}, {.95f, y + 1.15f, mid}, zinc, .075f);
        a.rail({{-.95f, y + .05f, mid}, {-.95f, y + 1.13f, mid}, {.95f, y + 1.13f, mid}, {.95f, y + .05f, mid}}, yellow);
        for (float s : sides) a.angle({s * .9f, y + 1.1f, mid - .1f}, {s * .9f, half(mid - 1.2f), mid - 1.2f}, .07f, steel);
        a.box({-.42f, half(.4f) + .1f, .1f}, {1.1f, .9f, .32f}, slab, .02f);
    }

    void knockout() {
        auto a = group("Knockout drum", drum, at(-5.0f, 0, 1.95f) * Mat4::rotation_y(kHalfPi));
        constexpr float R = .82f, L = 2.05f;
        std::vector<Vec2> shell{{0, -L - .41f}};
        for (int i = 1; i <= 9; ++i) shell.push_back({R * std::sin(kHalfPi * i / 9), -L - .41f * std::cos(kHalfPi * i / 9)});
        for (float z : {-1.2f, -.35f, .5f, 1.35f}) shell.push_back({R, z});
        for (int i = 9; i >= 0; --i) shell.push_back({R * std::sin(kHalfPi * i / 9), L + .41f * std::cos(kHalfPi * i / 9)});
        a.lathe(shell, vessel, 64);
        for (float z : {-L, -.68f, .68f, L}) a.sleeve(Z * (z - .008f), Z * (z + .008f), R - .01f, R + .005f, vessel, 64);
        auto g = group("Drum supports and nozzles", drum, at(-5.0f, 0, 0));
        for (float x : {-1.35f, 1.35f}) {
            g.as(base).box({x, 0, .1f}, {.62f, 1.75f, 1.05f}, slab, .03f);
            g.box({x, 0, .645f}, {.42f, 1.5f, .035f}, vessel, .004f);
            // Saddle web follows the shell curvature.
            for (int i = -6; i < 6; ++i) {
                float t0 = i * .17f, t1 = (i + 1) * .17f;
                Vec3 p{x, R * std::sin(t0), 1.95f - R * std::cos(t0)}, q{x, R * std::sin(t1), 1.95f - R * std::cos(t1)};
                g.beam(p, q, .34f, .024f, vessel, Vec3{0, p.y, p.z - 1.95f});
                Vec3 c = (p + q) * .5f;
                g.box({x, c.y, (c.z + .66f) * .5f}, {.02f, .142f, c.z - .65f}, vessel);
            }
            for (float y : {-.6f, 0.f, .6f}) g.box({x, y, .8f + .3f * y * y}, {.32f, .02f, .32f + .6f * y * y}, vessel);
            for (float y : {-.68f, .68f})
                for (float u : sides) g.bolt({x + u * .13f, y, .665f}, Z, 1.5f);
        }
        // Manway with davit on the near head, level bridle and relief nozzle.
        g.tube({0, .7f, 1.95f}, {0, 1.05f, 1.95f}, .27f, vessel, 32);
        g.blind({0, 1.09f, 1.95f}, Y, .27f, vessel, 16);
        g.pipe({{.5f, 1.06f, 1.95f}, {.5f, 1.12f, 2.4f}, {0, 1.2f, 2.5f}, {0, 1.2f, 2.1f}}, .022f, steel, .12f, 10);
        for (float z : {1.45f, 2.4f}) g.pipe({{-1.0f, .6f, z}, {-1.0f, 1.04f, z}}, .025f, steel);
        g.box({-1.0f, 1.07f, 1.92f}, {.075f, .06f, 1.1f}, steel, .01f);
        g.box({-1.0f, 1.105f, 1.92f}, {.03f, .012f, .95f}, white);
        for (float z : {1.45f, 2.4f}) g.gate({-1.0f, .92f, z}, Y, X, .02f, black, red);
        g.box({-.35f, .845f, 2.17f}, {.4f, .02f, .24f}, stainless);
        g.gauge({.75f, .15f, 2.74f}, Z, Y, .075f, oxide, black, white);

        auto p = group("Flare header", piping);
        float inlet = -6.35f, outlet = -3.7f;
        for (float x : {inlet, outlet}) {
            p.tube({x, 0, 2.6f}, {x, 0, 2.92f}, .165f, vessel, 28);
            p.flange({x, 0, 2.98f}, Z, .165f, vessel, 12);
        }
        p.pipe({{inlet, 0, 3.05f}, {inlet, 0, 3.6f}, {inlet, -2.6f, 3.6f}, {inlet, -2.6f, .72f}, {-8.9f, -2.6f, .72f}}, .165f, steel, .34f, 28);
        p.pipe({{outlet, 0, 3.05f}, {outlet, 0, 3.6f}, {-1.95f, 0, 3.6f}, {-1.95f, 0, 1.75f}, {-.5f, 0, 1.75f}}, .165f, steel, .34f, 28);
        p.flange({-.82f, 0, 1.75f}, X, .165f, steel, 12);
        p.flange({inlet, -1.35f, 3.6f}, Y, .165f, steel, 12);
        p.flange({-7.6f, -2.6f, .72f}, X, .165f, steel, 12);
        for (float x : {-6.95f, -8.5f}) {
            p.as(base).box({x, -2.6f, .08f}, {.32f, 1.1f, .6f}, slab, .02f);
            p.box({x, -2.6f, .46f}, {.18f, .3f, .17f}, zinc);
            p.sleeve({x - .03f, -2.6f, .72f}, {x + .03f, -2.6f, .72f}, .165f, .18f, zinc, 28);
        }
        // Pipe support under the overhead crossover.
        for (float s : sides) p.ibeam({-1.95f, s * .42f, 0}, {-1.95f, s * .42f, 3.2f}, .15f, .15f, steel, X);
        p.ibeam({-1.95f, -.55f, 3.32f}, {-1.95f, .55f, 3.32f}, .16f, .14f, steel);
        // Liquid drain, transfer pump and return line.
        p.pipe({{-5, 0, 1.15f}, {-5, 0, .78f}, {-5, 1.9f, .78f}, {-4.2f, 1.9f, .78f}}, .042f, steel, .12f);
        p.gate({-5, 1.2f, .78f}, Y, Z, .042f, black, red);
        p.as(base).box({-3.55f, 1.95f, .06f}, {1.75f, .85f, .5f}, slab, .025f);
        p.box({-3.5f, 1.95f, .35f}, {1.45f, .5f, .07f}, black, .01f);
        auto m = p.local(at(-3.85f, 1.9f, .74f) * Mat4::rotation_y(kHalfPi));
        m.lathe({{0, -.32f}, {.06f, -.32f}, {.06f, -.18f}, {.17f, -.16f}, {.17f, -.02f}, {.08f, .02f}, {.08f, .3f}}, vessel, 28);
        m.lathe({{.12f, .34f}, {.155f, .36f}, {.155f, .82f}, {.12f, .87f}, {0, .88f}}, black, 28);
        p.pipe({{-3.92f, 1.9f, .88f}, {-3.92f, 1.9f, 1.35f}, {-3.92f, 3.1f, 1.35f}, {-3.92f, 3.1f, .35f}, {-8.6f, 3.1f, .35f}}, .034f, steel, .12f, 14);
        p.gate({-3.92f, 2.5f, 1.35f}, Y, Z, .034f, black, red);
        for (float x : {-5.4f, -7.0f, -8.4f}) p.box({x, 3.1f, .1f}, {.22f, .45f, .42f}, mat_id(B::WeatheredTimber), .015f);

        // Flame-front generator panel under a small rain hood.
        auto c = group("Ignition panel", panel, at(1.35f, -3.35f, 0));
        c.as(base).box({0, 0, 0}, {1.7f, .9f, .3f}, slab, .025f);
        for (float s : sides) c.box({s * .7f, 0, 1.05f}, {.07f, .07f, 1.9f}, zinc);
        c.box({-.1f, -.05f, 1.25f}, {.85f, .3f, .95f}, stainless, .015f);
        c.box({-.1f, -.21f, 1.25f}, {.77f, .015f, .87f}, stainless, .006f);
        c.box({-.1f, -.225f, 1.45f}, {.3f, .01f, .2f}, black);
        for (float x : {-.35f, .1f}) c.tube({x, -.215f, 1.05f}, {x, -.24f, 1.05f}, .025f, x > 0 ? red : yellow, 12);
        c.local(at(0, 0, 2.05f) * Mat4::rotation_x(.12f)).box({}, {1.75f, 1.0f, .03f}, zinc, .004f);
        c.pipe({{.1f, .1f, .8f}, {.1f, .1f, -.3f}}, .03f, zinc);
        for (float s : sides) {
            auto b = c.local(at(1.35f + s * .16f, .1f, .12f));
            b.lathe({{.11f, 0}, {.115f, .05f}, {.115f, 1.15f}, {.09f, 1.28f}, {.035f, 1.34f}, {.035f, 1.42f}, {0, 1.43f}}, s > 0 ? stripe : vessel, 24);
        }
    }

    // Optional visible flame. Thousands of fine luminous streaks shear downwind
    // and stay translucent; temperature drives the engine's blackbody emission.
    void flame(float level) {
        level = saturate(level);
        if (level <= 0) return;
        Prototype p;
        p.name = "Flame streaks";
        CurveSet c;
        c.name = "Incandescent soot";
        c.part = fire;
        auto glow = out.custom_materials.get(mat_id(B::DryGrass));
        glow.name = "flame_soot";
        glow.reflectance = Spectrum12::from_rgb_and_nir({.62f, .27f, .045f}, .62f);
        glow.transmittance = Spectrum12::from_rgb_and_nir({.36f, .15f, .02f}, .36f);
        glow.coat_weight = 0;
        glow.roughness = 1;
        c.material = out.custom_materials.register_material(glow);
        float tall = 3.4f * (.4f + .6f * level);
        Vec3 shift = Rng(seed.child("flame")).unit_sphere() * 11;
        for (int i = 0; i < int(5200 * level) + 900; ++i) {
            Rng q(seed.child("streak", i));
            Vec2 d = q.disk();
            float start = q.uniform();
            start *= .8f * q.uniform();
            float span = q.range(.06f, .2f), width = q.range(.0012f, .0042f);
            float tint = q.range(-1, 1);
            // Oxygen-starved pockets split the plume into separate tongues.
            float tongue = fbm(Vec3{d.x * 1.8f, d.y * 1.8f, start * 3.1f} + shift, 3);
            if (tongue < -.22f + .5f * start) continue;
            std::vector<Vec3> path;
            std::vector<float> radius;
            for (int k = 0; k <= 6; ++k) {
                float v = start + span * k / 6, body = (.17f + .5f * v) * (1.1f - .75f * v);
                Vec3 at{d.x * body, d.y * body, tall * v * (1 - .2f * v)};
                Vec3 eddy{fbm(at * 1.7f + shift, 3), fbm(at * 1.7f - shift, 3), 0};
                path.push_back(at + eddy * (.55f * v) + X * (tall * .5f * std::pow(v, 1.5f)) - Y * (tall * .14f * v * v));
                radius.push_back(width * std::sin(kPi * (k + .3f) / 6.6f));
            }
            c.add_strand(path, radius, tint);
        }
        p.curves.push_back(std::move(c));
        auto g = repeated(std::move(p));
        InstanceState hot;
        hot.char_temp_k = 1500 + 350 * level;
        g.add(at(0, 0, height - .3f), hot);
        out.instances.push_back(std::move(g));
    }

    void build() {
        guyed ? guys() : derrick();
        stack();
        if (!guyed) accessways();
        knockout();
        leak({-3.7f, 1.97f, .3115f}, .22f, slab, base);
        flame(params.get_float("flame", 0));
        auto spill = [](Vec3 p) {
            return .8f * std::exp(-(std::pow((p.x + 4.0f) / 1.5f, 2.f) + std::pow((p.y - 1.7f) / .8f, 2.f)));
        };
        auto ruts = [](Vec3 p) { return std::exp(-std::pow((std::abs(p.y - 4.35f) - .8f) / .2f, 2.f)) * smoothstep(3.4f, 1, p.x); };
        auto covered = [](Vec3 p) { return length(Vec2{p.x, p.y}) < 1.05f; };
        surfacing({guyed ? -1.f : -2.7f, .3f}, guyed ? Vec2{9.2f, 8.4f} : Vec2{7.0f, 5.6f}, {.118f, .112f, .1f}, spill, ruts, covered, 15000);
        out.terrain_hint.preferred_camera_dist = 38;
        out.terrain_hint.preferred_target_z = 99; // Clamped by the camera toward the flare tip.
        complete(guyed ? 15500 : 24500);
    }
};

bool generate(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out = {};
    out.asset_name = "gas_flare_stack_boom";
    out.category = "structure.energy";
    Flare(out, seed, params, env).build();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("gas_flare_stack_boom", "structure.energy",
                    "Derrick-supported elevated flare with knockout drum, molecular seal, pilots and shrouded tip", generate)
