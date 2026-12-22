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
    // Flight from the foot to the head with stringers, treads and handrails.
    void stairs(Vec3 foot, Vec3 head, float width, MaterialId steel, MaterialId tread, MaterialId hand) const {
        Vec3 flat = head - foot;
        flat.z = 0;
        Vec3 u = normalize(flat), v = cross(Z, u);
        int n = std::max(2, int(std::round((head.z - foot.z) / .2f)));
        for (float s : sides) {
            Vec3 k = v * (s * width * .5f);
            beam(foot + k, head + k, .045f, .23f, steel);
            for (float h : {.55f, 1.02f}) tube(foot + k + Z * h, head + k + Z * h, .021f, hand, 8);
            int posts = std::max(1, int(length(head - foot) / 1.6f));
            for (int i = 0; i <= posts; ++i) {
                Vec3 q = lerp(foot, head, float(i) / posts) + k;
                tube(q, q + Z * 1.02f, .021f, hand, 8);
            }
        }
        Mat4 turn = Mat4::from_basis(u, v, Z, {});
        for (int i = 1; i < n; ++i) {
            auto step = local(Mat4::translation(lerp(foot, head, float(i) / n)) * turn);
            for (float k : {-.11f, -.055f, 0.f, .055f, .11f}) step.box({k, 0, .06f}, {.03f, width - .05f, .03f}, tread);
            step.box({-.13f, 0, .055f}, {.012f, width - .05f, .045f}, tread);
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

// Self-contained land rig. The V-door, pipe ramp and catwalk run toward +Y,
// the drawworks sits at -Y, mud tanks lie along -X and the doghouse on +X.
struct Rig : Site {
    using Site::Site;
    PartId mast = out.register_part("Mast legs and lattice", "structure.derrick");
    PartId crown = out.register_part("Crown block and water table", "machinery.crown_block");
    PartId hoist = out.register_part("Traveling block, hook and kelly", "machinery.hoist");
    PartId line = out.register_part("Drilling line and hoses", "machinery.cable");
    PartId sub = out.register_part("Box substructure", "structure.substructure");
    PartId deck = out.register_part("Rig floor", "structure.deck");
    PartId shed = out.register_part("Doghouse and windwalls", "building.cabin");
    PartId tubulars = out.register_part("Drill pipe", "energy.tubular");
    PartId tanks = out.register_part("Mud tanks and shakers", "energy.tank");
    PartId engines = out.register_part("Generators and mud pump", "machinery.generator");
    PartId bop = out.register_part("Blowout preventer stack", "energy.wellhead");
    PartId access = out.register_part("Stairs, ladders and rails", "infrastructure.access");
    PartId mats = out.register_part("Timber rig mats", "ground.matting");

    MaterialId chalk = finish("mast_white", {.4f, .4f, .375f}, .47f, .48f);
    MaterialId blue = finish("substructure_blue", {params.get_float("color_r", .017f), params.get_float("color_g", .052f),
                                                    params.get_float("color_b", .105f)}, .11f, .46f);
    MaterialId grey = finish("tank_grey", {.115f, .13f, .137f}, .17f, .5f);
    MaterialId plate = finish("worn_deck_plate", {.075f, .07f, .063f}, .1f, .52f, .35f);
    MaterialId pipe = finish("drill_pipe_scale", {.082f, .062f, .048f}, .12f, .5f, .45f);
    MaterialId joint = finish("tool_joint_steel", {.2f, .19f, .175f}, .24f, .36f, .8f);
    MaterialId mud = finish("drilling_mud", {.062f, .049f, .036f}, .07f, .22f);
    MaterialId glass = finish("dark_glazing", {.012f, .016f, .019f}, .02f, .08f);
    MaterialId timber = mat_id(B::WeatheredTimber);

    float scale = clampf(params.get_float("height", 38) / 38, .7f, 1.3f);
    float floorZ = 7.2f, top = 36.1f * scale, board = floorZ + 16.9f * scale;
    float wide(float z) const { return lerpf(2.75f, 1.02f, std::pow((z - floorZ) / (top - floorZ), .92f)); }
    Vec3 leg(int i, float z) const {
        float w = wide(z);
        return {(i == 1 || i == 2 ? w : -w), (i > 1 ? w : -w), z};
    }

    void substructure() {
        auto a = group("Substructure boxes", sub);
        auto m = a.as(mats);
        for (int i = 0; i < 26; ++i) {
            Rng r(seed.child("mat", i));
            float lift = r.range(-.012f, .012f), tint = r.range(-.8f, .5f);
            m.box({0, -5.6f + i * .45f, .015f + lift}, {12.2f, .43f, .17f}, timber, .015f, tint);
        }
        constexpr std::array<float, 4> rows{-4.3f, -1.45f, 1.45f, 4.3f};
        float lo = .28f, hi = floorZ - .62f;
        for (float s : sides)
            for (float x : {2.55f, 4.65f}) {
                for (float z : {lo, 3.55f, hi}) a.ibeam({s * x, -4.6f, z}, {s * x, 4.6f, z}, z == 3.55f ? .26f : .4f, .28f, blue);
                for (float y : rows) a.ibeam({s * x, y, lo}, {s * x, y, hi}, .28f, .26f, blue, X);
                for (int k = 0; k < 3; ++k)
                    for (auto [z0, z1] : {std::pair{lo, 3.55f}, {3.55f, hi}}) {
                        a.tube({s * x, rows[k], z0}, {s * x, rows[k + 1], z1}, .06f, blue, 10);
                        a.tube({s * x, rows[k + 1], z0}, {s * x, rows[k], z1}, .06f, blue, 10);
                    }
            }
        for (float s : sides)
            for (float y : rows) {
                for (float z : {lo, 3.55f}) a.ibeam({s * 2.55f, y, z}, {s * 4.65f, y, z}, .24f, .2f, blue);
                a.tube({s * 2.55f, y, lo}, {s * 4.65f, y, 3.55f}, .05f, blue, 10);
                a.tube({s * 4.65f, y, 3.55f}, {s * 2.55f, y, hi}, .05f, blue, 10);
            }
        for (float y : {-4.3f, -2.6f, -1.1f, 1.1f, 2.6f, 4.3f}) a.ibeam({-4.85f, y, floorZ - .34f}, {4.85f, y, floorZ - .34f}, .5f, .26f, blue);
        for (float x : {-4.85f, 4.85f}) a.ibeam({x, -4.6f, floorZ - .34f}, {x, 4.6f, floorZ - .34f}, .5f, .24f, blue);
        for (float s : sides) a.ibeam({s * 2.75f, -4.6f, floorZ - .3f}, {s * 2.75f, 4.6f, floorZ - .3f}, .55f, .3f, blue);

        // Annular, double ram and spools standing on the wellhead in the cellar.
        auto b = a.as(bop);
        b.box({0, 0, -.18f}, {2.6f, 2.6f, .62f}, slab, .02f);
        b.drum(.3f, .3f, .1f, .45f, oxide, 32);
        b.flange({0, 0, .52f}, Z, .27f, red, 16);
        b.lathe({{.28f, .6f}, {.33f, .66f}, {.33f, .95f}, {.28f, 1.02f}}, red);
        b.flange({0, 0, 1.12f}, Z, .27f, red, 16);
        for (float z : {1.55f, 2.2f}) {
            b.box({0, 0, z}, {.95f, .82f, .5f}, red, .06f);
            for (float s : sides) {
                b.box({s * .72f, 0, z}, {.5f, .7f, .42f}, red, .05f);
                b.tube({s * .95f, 0, z}, {s * 1.42f, 0, z}, .15f, red, 24);
                b.tube({s * 1.42f, 0, z}, {s * 1.62f, 0, z}, .06f, oxide, 14);
                for (float y : {-.27f, .27f})
                    for (float k : {-.14f, .14f}) b.bolt({s * .975f, y, z + k}, X * s, 1.9f);
            }
        }
        b.flange({0, 0, 2.6f}, Z, .27f, red, 16);
        b.lathe({{.3f, 2.7f}, {.62f, 2.76f}, {.66f, 2.86f}, {.66f, 3.3f}, {.58f, 3.55f}, {.42f, 3.72f}, {.3f, 3.76f}}, red, 40);
        b.lathe({{.25f, 3.74f}, {.25f, 5.2f}, {.36f, 5.5f}, {.36f, 6.6f}}, grey, 32);
        b.pipe({{.3f, 0, .82f}, {1.9f, 0, .82f}, {1.9f, -5.9f, .82f}}, .055f, oxide, .3f);
        b.gate({.75f, 0, .82f}, X, Y, .055f, red, black);
        b.gate({1.25f, 0, .82f}, X, Y, .055f, red, black);
        b.pipe({{-.2f, 0, 5.0f}, {-3.4f, 0, 4.7f}, {-8.9f, 0, 3.15f}}, .19f, grey, 1.0f, 24);
        // Mouse and rat holes hang below the floor.
        for (Vec3 p : {Vec3{1.1f, 1.0f, 0}, {-1.25f, 1.15f, 0}}) b.tube(p + Z * 2.6f, p + Z * (floorZ + .35f), .12f, oxide, 18);
    }

    void rigFloor() {
        auto a = group("Rig floor", deck);
        a.box({0, 0, floorZ - .045f}, {9.95f, 9.4f, .07f}, plate, .006f);
        for (int i = 0; i < 6; ++i)
            for (int j = 0; j < 5; ++j) {
                Rng r(seed.child("plate", i * 7 + j));
                float tint = r.range(-.65f, .5f), lift = r.range(0, .004f);
                a.box({-4.12f + i * 1.65f, -3.72f + j * 1.86f, floorZ - .004f + lift}, {1.63f, 1.84f, .012f}, plate, .003f, tint);
            }
        a.drum(.72f, .7f, floorZ, floorZ + .16f, oxide, 40);
        a.drum(.52f, .5f, floorZ + .16f, floorZ + .2f, joint, 40);
        a.box({0, .95f, floorZ + .08f}, {.75f, .9f, .13f}, grey, .03f);
        for (float s : sides) a.box({s * 1.7f, 1.55f, floorZ + .1f}, {1.6f, 1.75f, .2f}, timber, .02f);

        // Drawworks: grooved drum, side housings, twin DC motors and brake linkage.
        auto d = a.as(hoist).local(at(0, -3.15f, floorZ));
        d.box({0, 0, .1f}, {4.4f, 1.6f, .2f}, blue, .02f);
        d.tube({-.95f, 0, .92f}, {.95f, 0, .92f}, .4f, oxide, 40);
        for (int i = 0; i < 30; ++i) d.local(at(-.87f + i * .06f, 0, .92f) * Mat4::rotation_y(kHalfPi)).torus(.41f, .029f, joint, 32, 6);
        for (float s : sides) {
            d.tube({s * .96f, 0, .92f}, {s * 1.06f, 0, .92f}, .74f, oxide, 44);
            d.box({s * 1.38f, 0, .95f}, {.5f, 1.45f, 1.5f}, blue, .09f);
            d.tube({s * 1.65f, 0, .7f}, {s * 2.35f, 0, .7f}, .34f, grey, 32);
            d.box({s * 2.0f, 0, 1.13f}, {.55f, .4f, .22f}, grey, .03f);
        }
        d.box({0, -.62f, 1.05f}, {2.2f, .14f, 1.3f}, blue, .04f);
        // Driller's console, iron roughneck and hanging tongs.
        a.box({2.35f, -1.35f, floorZ + .62f}, {.8f, .62f, 1.24f}, grey, .05f);
        a.box({2.2f, -1.1f, floorZ + 1.3f}, {.62f, .3f, .36f}, black, .03f);
        auto r = a.as(hoist).local(at(-1.75f, -.55f, floorZ) * Mat4::rotation_z(.4f));
        r.box({0, 0, .11f}, {.9f, .75f, .22f}, yellow, .03f);
        for (float s : sides) r.box({-.1f, s * .28f, .85f}, {.2f, .14f, 1.4f}, yellow, .02f);
        r.box({.35f, 0, .98f}, {.8f, .62f, .3f}, red, .05f);
        r.box({.35f, 0, 1.35f}, {.7f, .58f, .24f}, red, .05f);
        for (float s : sides) {
            Vec3 q{s * 1.15f, .1f, floorZ + 1.3f};
            a.as(hoist).box(q, {.95f, .16f, .24f}, red, .05f);
            a.as(hoist).tube(q + Z * .1f, Vec3{s * 1.8f, .3f, floorZ + 8.5f}, .008f, black, 6);
        }

        auto g = a.as(access);
        float e = 4.72f;
        g.rail({{1.05f, 4.6f, floorZ}, {3.6f, 4.6f, floorZ}}, yellow);
        g.rail({{4.72f, 4.6f, floorZ}, {4.72f, 3.2f, floorZ}}, yellow);
        g.rail({{-1.05f, 4.6f, floorZ}, {-e, 4.6f, floorZ}, {-e, -1.7f, floorZ}}, yellow);
        g.rail({{-e, -2.75f, floorZ}, {-e, -4.6f, floorZ}, {e, -4.6f, floorZ}, {e, -3.6f, floorZ}}, yellow);
        // Corrugated windwalls shield the crew from the prevailing side.
        auto w = a.as(shed);
        auto wall = [&](Vec3 p, float turn, float run) {
            auto s = w.local(Mat4::translation(p) * Mat4::rotation_z(turn));
            append_mesh(w.mesh, geom_ops::make_corrugated_sheet(run, 2.5f, .022f, .2f, .003f, int(run * 40), 5, blue, shed),
                        s.frame * at(0, 0, 1.3f) * Mat4::rotation_x(kHalfPi));
            for (float z : {.1f, 1.25f, 2.5f}) s.box({0, .06f, z}, {run, .06f, .08f}, chalk);
            int n = int(run / 1.8f) + 1;
            for (int i = 0; i <= n; ++i) s.box({run * (float(i) / n - .5f), .09f, 1.25f}, {.07f, .1f, 2.6f}, chalk);
        };
        wall({0, -4.68f, floorZ}, 0, 9.4f);
        wall({-4.84f, -3.7f, floorZ}, -kHalfPi, 1.7f);
        wall({-4.84f, 1.6f, floorZ}, -kHalfPi, 5.6f);
    }

    void derrick() {
        auto a = group("Mast lattice", mast);
        std::vector<float> z{floorZ};
        constexpr int bays = 14;
        for (int i = 1; i <= bays; ++i) {
            float t = float(i) / bays;
            z.push_back(lerpf(floorZ, top, t * (1.24f - .24f * t)));
        }
        for (int i = 0; i < 4; ++i) {
            a.box(leg(i, floorZ) + Z * .09f, {.62f, .62f, .18f}, blue, .02f);
            for (float u : sides)
                for (float v : sides) a.bolt(leg(i, floorZ) + Vec3{u * .24f, v * .24f, .18f}, Z, 2.2f);
            for (int k = 0; k < bays; ++k) a.ibeam(leg(i, z[k]), leg(i, z[k + 1]), lerpf(.3f, .19f, k / 13.f), lerpf(.26f, .17f, k / 13.f), chalk, X);
        }
        int door = 0;
        while (z[door] < floorZ + 8.6f * scale) ++door;
        for (int k = 0; k <= bays; ++k)
            for (int f = 0; f < 4; ++f) {
                if (f == 2 && k < door) continue; // V-door opening
                int g = (f + 1) % 4;
                Vec3 p = leg(f, z[k]), q = leg(g, z[k]);
                Vec3 out2 = f == 0 ? -Y : f == 1 ? X : f == 2 ? Y : -X;
                float legw = lerpf(.13f, .085f, float(k) / bays);
                if (k) a.angle(p, q, legw, chalk, out2);
                if (k == bays) continue;
                Vec3 u = leg(f, z[k + 1]), v = leg(g, z[k + 1]);
                a.angle(p, v, legw * .85f, chalk, out2);
                a.angle(q, u, legw * .85f, chalk, out2);
                // Bolted gusset at every panel point.
                for (Vec3 c : {p, q}) {
                    Vec3 in = normalize((p + q) * .5f - c);
                    auto s = a.along(c + in * .12f, c + in * .42f, Z);
                    s.box({0, 0, 0}, {.32f, .014f, .32f}, chalk);
                    for (float h : {-.09f, .09f}) s.bolt({h, .007f, h}, Y, 1.2f);
                    for (float h : {-.09f, .09f}) s.bolt({h, -.007f, -h}, -Y, 1.2f);
                }
            }
        for (int k = 2; k < bays; k += 3)
            for (int f = 0; f < 2; ++f) a.angle(leg(f, z[k]), leg(f + 2, z[k]), .075f, chalk);
        // Portal girder closes the V-door.
        for (float h : {0.f, .5f}) a.ibeam(leg(2, z[door] + h), leg(3, z[door] + h), .2f, .16f, chalk);

        // Raising A-frame struts behind the drawworks.
        for (float s : sides) {
            a.ibeam({s * 2.9f, -4.4f, floorZ}, {s * 2.5f, -2.35f, floorZ + 6.5f}, .3f, .22f, blue, X);
            a.tube({s * 3.6f, 3.9f, floorZ}, {s * 2.42f, 2.05f, floorZ + 6.5f}, .085f, chalk, 14);
        }
        // Floodlights
        for (float h : {floorZ + 6, floorZ + 13, board + 3})
            for (int i : {0, 2}) {
                Vec3 p = leg(i, h), d = normalize(Vec3{p.x, p.y, 0});
                auto l = a.facing(p + d * .35f, normalize(d - Z * .5f));
                l.box({}, {.46f, .34f, .14f}, black, .02f);
                l.box(Z * .072f, {.4f, .28f, .01f}, white);
                a.tube(p, p + d * .32f, .025f, zinc, 8);
            }
        // Ladder up the +X face.
        Vec3 lo = (leg(1, floorZ) + leg(2, floorZ)) * .5f, hi = (leg(1, top) + leg(2, top)) * .5f;
        lo.x += .17f, hi.x += .17f;
        Vec3 up = normalize(hi - lo), back = normalize(-X - up * dot(-X, up));
        a.as(access).local(Mat4::from_basis(cross(back, up), back, up, lo)).ladder(.1f, length(hi - lo), zinc, yellow);

        // Standpipe up one leg and flexible rotary hose to the swivel.
        Vec3 s0 = leg(0, floorZ) + Vec3{.35f, .35f, 0}, s1 = leg(0, floorZ + 14 * scale) + Vec3{.3f, .35f, 0};
        a.pipe({s0 - Z * 3, s0, s1, s1 + Vec3{.4f, .15f, .35f}, s1 + Vec3{.7f, .25f, -.3f}}, .062f, zinc, .25f);
    }

    void racking() {
        auto a = group("Racking board", mast);
        float w = wide(board);
        a.as(access).grating({-w - 1.15f, w - .1f, board - .1f}, {-.85f, w + 1.7f, board}, zinc, .09f);
        a.as(access).grating({.85f, w - .1f, board - .1f}, {w + 1.15f, w + 1.7f, board}, zinc, .09f);
        a.as(access).grating({-.45f, -w + .1f, board - .1f}, {.45f, .15f * w, board}, zinc, .09f);
        a.as(access).rail({{-.85f, w + 1.7f, board}, {-w - 1.15f, w + 1.7f, board}, {-w - 1.15f, w - .1f, board}}, yellow);
        a.as(access).rail({{.85f, w + 1.7f, board}, {w + 1.15f, w + 1.7f, board}, {w + 1.15f, w - .1f, board}}, yellow);
        for (float s : sides) {
            a.angle({s * (w + 1.1f), w + 1.6f, board - .1f}, {s * wide(board - 2.3f), wide(board - 2.3f), board - 2.3f}, .1f, chalk);
            a.angle({s * .9f, w + 1.6f, board - .1f}, {s * .9f, w, board - 1.9f}, .1f, chalk);
            for (int i = 0; i < 9; ++i) a.box({s * (.62f + .5f * (w - .5f)), .2f + i * .17f, board - .02f}, {w - .55f, .045f, .07f}, yellow);
        }
        // Racked doubles lean from the setback into the fingers.
        Prototype p;
        p.name = "Stand of drill pipe";
        Fab f{p.meshes.emplace_back(), tubulars, bolts};
        float run = 18.4f * scale;
        f.drum(.0635f, .0635f, 0, run, pipe, 12);
        for (float z : {0.f, run * .5f, run}) {
            f.lathe({{.0635f, z - .3f}, {.083f, z - .24f}, {.083f, z + .2f}, {.0635f, z + .27f}}, joint, 14);
            f.drum(.075f, .06f, z + (z == run ? .2f : 0), z + (z == run ? .32f : .01f), z == run ? pipe : joint, 12);
        }
        auto stands = repeated(std::move(p));
        for (float s : sides)
            for (int i = 0; i < 6; ++i)
                for (int j = 0; j < 8; ++j) {
                    Rng r(seed.child("stand", stands.count()));
                    float dx = r.normal(0, .012f), dy = r.normal(0, .012f), shade = r.range(.65f, 1.3f);
                    if (i == 5 && j > 3) continue;
                    Vec3 foot{s * (1.02f + i * .19f + dx), .82f + j * .19f + dy, floorZ + .45f};
                    Vec3 head{s * (.72f + i * .165f), .29f + j * .17f + dy, board};
                    Vec3 u = normalize(head - foot), v = normalize(cross(u, X));
                    InstanceState st;
                    st.tint_scale = Vec3(shade);
                    stands.add(Mat4::from_basis(cross(v, u), v, u, foot), st);
                }
        out.instances.push_back(std::move(stands));
    }

    void hoisting() {
        auto a = group("Crown block", crown);
        float w = wide(top);
        for (float s : sides) {
            a.ibeam({-w - .5f, s * .42f, top + .16f}, {w + .5f, s * .42f, top + .16f}, .34f, .2f, chalk);
            a.ibeam({s * (w + .1f), -w - .3f, top + .12f}, {s * (w + .1f), w + .3f, top + .12f}, .3f, .18f, chalk);
            a.box({s * .62f, 0, top + .55f}, {.12f, .66f, .5f}, red, .03f);
        }
        a.as(access).grating({-w - .75f, -w - .5f, top + .24f}, {w + .75f, -.6f, top + .34f}, zinc, .08f);
        a.as(access).grating({-w - .75f, .6f, top + .24f}, {w + .75f, w + .5f, top + .34f}, zinc, .08f);
        float e = w + .73f, f = w + .48f, d = top + .34f;
        a.as(access).rail({{-e, -f, d}, {e, -f, d}, {e, f, d}, {-e, f, d}, {-e, -f, d}}, yellow);
        auto sheave = [&](Fab g, Vec3 c, float r) {
            auto s = g.local(Mat4::translation(c) * Mat4::rotation_y(kHalfPi));
            s.lathe({{.1f, -.035f}, {r * .8f, -.03f}, {r * .84f, -.05f}, {r, -.05f}, {r - .06f, 0}, {r, .05f}, {r * .84f, .05f},
                     {r * .8f, .03f}, {.1f, .035f}}, red, 40);
        };
        float axle = top + .72f;
        for (int i = -2; i <= 2; ++i) sheave(a, {i * .17f, 0, axle}, .52f);
        a.tube({-.75f, 0, axle}, {.75f, 0, axle}, .08f, bright, 18);
        // Service gin pole and obstruction light finish the silhouette.
        for (float s : sides) a.angle({s * .7f, -.55f, d}, {0, -.1f, top + 1.7f}, .09f, chalk);
        a.angle({0, .7f, d}, {0, -.1f, top + 1.7f}, .09f, chalk);
        a.tube({0, -.1f, top + 1.65f}, {0, -.1f, top + 1.78f}, .06f, black, 14);
        a.local(at(0, -.1f, top + 1.76f)).lathe({{.055f, 0}, {.055f, .08f}, {.035f, .13f}, {0, .145f}}, red, 16);

        float travel = floorZ + clampf(params.get_float("block_height", 13.6f), 9, 18) * scale;
        auto h = group("Traveling assembly", hoist, at(0, 0, travel));
        for (int i = -1; i <= 2; ++i) sheave(h, {i * .17f - .085f, 0, .95f}, .5f);
        for (float x : {-.4f, .4f}) h.box({x, 0, .75f}, {.05f, .78f, 1.35f}, yellow, .02f);
        for (float s : sides) h.box({0, s * .46f, .72f}, {.72f, .05f, 1.0f}, yellow, .02f);
        h.box({0, 0, .1f}, {.62f, .5f, .22f}, yellow, .05f);
        h.drum(.12f, .12f, -.32f, .05f, oxide, 24);
        h.lathe({{0, -.95f}, {.2f, -.93f}, {.27f, -.84f}, {.27f, -.4f}, {.16f, -.3f}, {0, -.3f}}, yellow, 32);
        h.pipe({{0, 0, -.9f}, {0, 0, -1.2f}, {.02f, .2f, -1.36f}, {.02f, .34f, -1.18f}}, .075f, oxide, .1f, 14);
        for (float s : sides) h.pipe({{0, s * .06f, -1.22f}, {0, s * .3f, -1.35f}, {0, s * .34f, -2.2f}}, .04f, oxide, .12f, 12);
        h.lathe({{.09f, -3.0f}, {.26f, -2.9f}, {.33f, -2.6f}, {.33f, -2.2f}, {.2f, -2.0f}, {.1f, -1.95f}, {0, -1.95f}}, red, 32);
        // Square kelly through the rotary bushing.
        float bottom = floorZ - travel + .15f;
        h.box({0, 0, (-3.0f + bottom) * .5f}, {.135f, .135f, -3.0f - bottom}, joint, .016f);
        h.lathe({{.1f, bottom}, {.3f, bottom + .02f}, {.3f, bottom + .2f}, {.1f, bottom + .26f}}, oxide, 24);

        CurveSet c;
        c.name = "Drilling line";
        c.type = CurveSet::CurveType::RoundBSpline;
        c.material = finish("wire_rope", {.06f, .055f, .05f}, .08f, .5f, .5f);
        c.part = line;
        auto strand = [&](Vec3 p, Vec3 q, float sag, float r) {
            std::vector<Vec3> k;
            for (int i = 0; i <= 14; ++i) {
                float t = i / 14.f;
                k.push_back(lerp(p, q, t) - Z * (sag * 4 * t * (1 - t)));
            }
            c.add_strand(k, std::vector<float>(k.size(), r));
        };
        for (int i = 0; i < 4; ++i)
            for (float s : sides) strand({(i - 1.5f) * .17f, s * .48f, travel + .95f}, {(i - 2 + (s > 0)) * .17f, s * .5f, axle}, 0, .016f);
        strand({.34f, -.5f, axle}, {.4f, -2.75f, floorZ + 1.05f}, 0, .016f);
        strand({-.34f, .5f, axle}, {-2.35f, -2.2f, floorZ + 1.2f}, 0, .016f);
        Vec3 swivel{.12f, 0, travel - 2.1f}, stand = leg(0, floorZ + 14 * scale) + Vec3{1.0f, .6f, .05f};
        strand(stand, swivel, 4.4f, .055f);
        for (float s : sides) strand({s * 1.8f, wide(floorZ + 11), floorZ + 11}, {s * .55f, 4.4f, floorZ + 1.6f}, .3f, .009f);
        // Guys brace the crown to buried anchors beyond the substructure.
        for (float sx : sides)
            for (float sy : sides) strand({sx * w, sy * w, top - .3f}, {sx * 10.8f, sy > 0 ? 12.4f : -11.8f, .12f}, .55f, .011f);
        out.curves.push_back(std::move(c));
        for (float sx : sides)
            for (float sy : sides) a.as(sub).box({sx * 10.8f, sy > 0 ? 12.4f : -11.8f, 0}, {.5f, .5f, .3f}, slab, .03f);
    }

    void cabin(Fab a, Vec3 size, MaterialId wall, MaterialId roof, bool louvers) {
        float x = size.x * .5f, y = size.y * .5f;
        for (float s : sides) {
            append_mesh(a.mesh, geom_ops::make_corrugated_sheet(size.x, size.z, .018f, .28f, 0, int(size.x * 30), 6, wall, a.part),
                        a.frame * Mat4::rotation_z(s > 0 ? kPi : 0) * at(0, -y, size.z * .5f) * Mat4::rotation_x(kHalfPi));
            append_mesh(a.mesh, geom_ops::make_corrugated_sheet(size.y, size.z, .018f, .28f, 0, int(size.y * 30), 6, wall, a.part),
                        a.frame * Mat4::rotation_z(s * kHalfPi) * at(0, -x, size.z * .5f) * Mat4::rotation_x(kHalfPi));
            for (float t : sides) a.box({s * x, t * y, size.z * .5f}, {.13f, .13f, size.z}, wall, .012f);
            for (float z : {.07f, size.z - .06f}) {
                a.box({0, s * y, z}, {size.x, .11f, .15f}, wall, .01f);
                a.box({s * x, 0, z}, {.11f, size.y, .15f}, wall, .01f);
            }
        }
        a.box({0, 0, .06f}, {size.x - .05f, size.y - .05f, .1f}, blue);
        append_mesh(a.mesh, geom_ops::make_corrugated_sheet(size.x - .1f, size.y - .1f, .011f, .22f, .01f, int(size.x * 28), 6, roof, a.part),
                    a.frame * at(0, 0, size.z + .01f));
        if (!louvers) return;
        for (float s : sides) {
            a.box({0, s * (y + .02f), size.z * .56f}, {size.x * .42f, .06f, size.z * .5f}, black);
            for (int i = 0; i < 12; ++i)
                a.local(at(0, s * (y + .05f), size.z * (.34f + .038f * i)) * Mat4::rotation_x(s * .7f)).box({}, {size.x * .41f, .09f, .008f}, wall);
        }
    }

    void doghouse() {
        auto a = group("Doghouse", shed, at(6.35f, -.25f, floorZ - .1f) * Mat4::rotation_z(kHalfPi));
        cabin(a, {6.4f, 2.45f, 2.65f}, chalk, white, false);
        // Glazing faces the rotary table (+Y local) and the location (-Y local).
        for (float s : sides)
            for (float x : {-1.95f, -.35f, 2.2f}) {
                a.box({x, s * 1.235f, 1.62f}, {1.12f, .07f, .85f}, blue, .012f);
                a.box({x, s * 1.262f, 1.62f}, {1.0f, .03f, .73f}, glass, .004f);
                a.box({x, s * 1.28f, 1.62f}, {.035f, .02f, .73f}, blue);
            }
        a.box({.95f, 1.245f, 1.1f}, {.95f, .07f, 2.1f}, blue, .012f);
        a.box({1.28f, 1.29f, 1.1f}, {.03f, .05f, .16f}, zinc, .006f);
        a.box({-2.3f, -.3f, 2.95f}, {1.1f, .9f, .5f}, grey, .03f);
        a.local(at(-2.3f, -.3f, 3.2f)).torus(.33f, .02f, black, 28, 6);
        a.local(at(-2.3f, -.3f, 3.2f)).drum(.3f, .3f, 0, .012f, black, 28);
        a.tube({2.6f, .8f, 2.6f}, {2.6f, .8f, 5.4f}, .025f, zinc, 8);
        auto s = group("Doghouse support", sub);
        for (float y : {-3.2f, 2.7f}) {
            for (float x : {5.35f, 7.35f}) {
                s.ibeam({x, y, .1f}, {x, y, floorZ - .3f}, .24f, .22f, blue, X);
                s.box({x, y, .06f}, {.6f, .6f, .16f}, timber, .02f);
            }
            s.ibeam({4.85f, y, floorZ - .24f}, {7.6f, y, floorZ - .24f}, .26f, .2f, blue);
            s.tube({5.35f, y, .5f}, {7.35f, y, floorZ - .6f}, .05f, blue, 10);
            s.tube({7.35f, y, .5f}, {5.35f, y, floorZ - .6f}, .05f, blue, 10);
        }
        for (float x : {5.35f, 7.35f}) {
            s.tube({x, -3.2f, .5f}, {x, 2.7f, floorZ - .6f}, .05f, blue, 10);
            s.ibeam({x, -3.3f, floorZ - .24f}, {x, 2.9f, floorZ - .24f}, .24f, .2f, blue);
        }
    }

    void accessways() {
        auto a = group("Stairways", access);
        a.stairs({4.15f, 10.2f, .1f}, {4.15f, 7.75f, 2.35f}, .95f, blue, zinc, yellow);
        a.grating({3.65f, 6.7f, 2.27f}, {4.65f, 7.75f, 2.35f}, zinc);
        a.stairs({4.15f, 6.7f, 2.35f}, {4.15f, 4.7f, 4.2f}, .95f, blue, zinc, yellow);
        a.rail({{4.63f, 7.75f, 2.35f}, {4.63f, 6.7f, 2.35f}}, yellow);
        // Upper run doubles back above the landing beside the box.
        a.grating({3.65f, 4.62f, 4.12f}, {6.1f, 5.75f, 4.2f}, zinc);
        a.stairs({5.5f, 5.2f, 4.2f}, {5.5f, 3.35f, floorZ}, .95f, blue, zinc, yellow);
        a.grating({4.9f, 3.0f, floorZ - .1f}, {6.05f, 3.4f, floorZ - .01f}, zinc);
        a.rail({{4.7f, 5.73f, 4.2f}, {6.08f, 5.73f, 4.2f}, {6.08f, 5.25f, 4.2f}}, yellow);
        for (Vec3 p : {Vec3{3.7f, 7.7f, 2.27f}, {4.6f, 7.7f, 2.27f}, {6.05f, 5.7f, 4.12f}, {4.7f, 5.7f, 4.12f}})
            a.box({p.x, p.y, p.z * .5f}, {.1f, .1f, p.z}, blue);
        a.stairs({-5.4f, -9.9f, .1f}, {-5.4f, -2.8f, floorZ}, .95f, blue, zinc, yellow);
        a.grating({-5.95f, -2.8f, floorZ - .1f}, {-4.85f, -1.65f, floorZ - .01f}, zinc);
        a.rail({{-5.93f, -2.8f, floorZ}, {-5.93f, -1.67f, floorZ}, {-4.86f, -1.67f, floorZ}}, yellow);
        for (float s : sides) a.box({-5.4f + s * .42f, -6.3f, 1.8f}, {.1f, .1f, 3.6f}, blue);

        // Pipe ramp and raised catwalk.
        Vec3 hi{0, 4.6f, floorZ - .02f}, lo{0, 10.4f, 1.18f};
        auto r = a.as(deck);
        r.beam(hi, lo, 1.75f, .06f, plate);
        for (float s : sides) {
            Vec3 k = X * (s * .92f);
            r.ibeam(hi + k - Z * .1f, lo + k - Z * .1f, .34f, .18f, blue);
            r.tube(hi + k * .5f + Z * .05f, lo + k * .5f + Z * .05f, .03f, joint, 10);
        }
        for (int i = 1; i < 7; ++i) {
            Vec3 q = lerp(hi, lo, i / 7.f);
            r.box(q - Z * .2f, {1.75f, .14f, .16f}, blue);
        }
        for (float s : sides) {
            r.ibeam({s * .8f, 6.9f, 0}, {s * .8f, 6.9f, 4.6f}, .18f, .18f, blue, X);
            r.ibeam({s * 1.0f, 10.4f, 1.0f}, {s * 1.0f, 20.6f, 1.0f}, .3f, .2f, blue);
            for (float y = 10.6f; y < 20.7f; y += 1.96f) r.box({s * 1.0f, y, .46f}, {.18f, .18f, .92f}, blue);
            a.stairs({s * 1.05f + s * 1.35f, 20.05f, .05f}, {s * 1.05f, 20.05f, 1.15f}, .8f, blue, zinc, yellow);
        }
        r.box({0, 15.5f, 1.14f}, {2.1f, 10.2f, .05f}, plate, .004f);
        r.box({0, 15.5f, 1.12f}, {.3f, 9.9f, .11f}, joint, .02f);

        // Racks of single joints flank the walkway.
        Prototype p;
        p.name = "Drill pipe joint";
        Fab f{p.meshes.emplace_back(), tubulars, bolts, at(0, -4.75f, 0) * Mat4::rotation_x(-kHalfPi)};
        f.drum(.0635f, .0635f, 0, 9.5f, pipe, 12);
        f.lathe({{.0635f, 8.95f}, {.083f, 9.02f}, {.083f, 9.42f}, {.06f, 9.44f}, {0, 9.44f}}, joint, 14);
        f.lathe({{0, .02f}, {.06f, .02f}, {.083f, .05f}, {.083f, .4f}, {.0635f, .47f}}, joint, 14);
        f.drum(.088f, .088f, 9.36f, 9.54f, yellow, 14);
        f.drum(.086f, .086f, -.04f, .12f, red, 14);
        auto joints = repeated(std::move(p));
        for (float s : sides) {
            for (float y : {11.9f, 15.4f, 18.9f}) {
                for (float x : {1.75f, 5.3f}) {
                    r.beam({s * x - .32f, y, .02f}, {s * x, y, .8f}, .1f, .1f, blue, Y);
                    r.beam({s * x + .32f, y, .02f}, {s * x, y, .8f}, .1f, .1f, blue, Y);
                }
                r.box({s * 3.5f, y, .84f}, {4.1f, .15f, .15f}, blue, .01f);
                r.box({s * 5.52f, y, .98f}, {.05f, .12f, .28f}, blue);
            }
            for (int layer = 0; layer < 2; ++layer)
                for (int i = 0; i < (s > 0 ? 20 : 15) - layer * 7; ++i) {
                    Rng q(seed.child("joint", joints.count()));
                    float slide = q.normal(0, .07f), yaw = q.normal(0, .0025f), shade = q.range(.6f, 1.35f);
                    InstanceState st;
                    st.tint_scale = Vec3(shade);
                    joints.add(at(s * (5.38f - i * .177f - layer * .09f), 15.4f + slide, 1.0f + layer * .155f) * Mat4::rotation_z(yaw), st);
                }
        }
        out.instances.push_back(std::move(joints));
    }

    void mudSystem() {
        auto a = group("Mud tanks", tanks);
        for (int k = 0; k < 2; ++k) {
            auto t = a.local(at(-10.2f, -4.4f + k * 8.2f, 0));
            t.box({0, 0, .16f}, {2.9f, 7.7f, .3f}, blue, .02f);
            for (float s : sides) {
                t.box({s * 1.4f, 0, 1.3f}, {.02f, 7.6f, 2.05f}, grey);
                t.box({0, s * 3.8f, 1.3f}, {2.8f, .02f, 2.05f}, grey);
                for (int i = 0; i <= 9; ++i) t.box({s * 1.44f, -3.72f + i * .8267f, 1.3f}, {.09f, .07f, 2.05f}, grey, .008f);
                for (int i = 0; i < 4; ++i) t.box({-1.05f + i * .7f, s * 3.84f, 1.3f}, {.07f, .09f, 2.05f}, grey, .008f);
                t.box({s * 1.43f, 0, 2.33f}, {.12f, 7.75f, .09f}, grey, .01f);
                t.box({0, s * 3.83f, 2.33f}, {2.95f, .12f, .09f}, grey, .01f);
                for (float y : {-1.3f, 1.3f}) {
                    t.as(tanks).tube({s * 1.41f, y, .62f}, {s * 1.6f, y, .62f}, .1f, grey, 18);
                    t.gate({s * 1.72f, y, .62f}, X, Z, .055f, grey, red);
                }
            }
            t.box({0, 0, 2.02f}, {2.76f, 7.55f, .02f}, mud);
            for (float y : {-1.27f, 1.27f}) t.box({0, y, 1.3f}, {2.78f, .03f, 2.02f}, grey);
            // Walkways leave the compartments open between grated aisles.
            t.as(access).grating({-.45f, -3.8f, 2.3f}, {.45f, 3.8f, 2.4f}, zinc, .07f);
            for (float y : {-3.4f, -.45f, 2.0f}) t.as(access).grating({-1.38f, y, 2.31f}, {1.38f, y + .9f, 2.39f}, zinc, .07f);
            for (float y : {-1.9f, .9f, 3.3f}) {
                auto m = t.as(engines).local(at(.95f * (y > 0 ? 1 : -1), y, 2.3f));
                m.box({0, 0, .1f}, {.6f, .6f, .16f}, blue, .02f);
                m.drum(.17f, .17f, .18f, .3f, blue, 24);
                m.lathe({{.16f, .3f}, {.16f, .78f}, {.13f, .84f}, {0, .85f}}, grey, 24);
                m.tube({0, 0, -.9f}, {0, 0, .1f}, .035f, oxide, 10);
            }
            t.as(access).rail({{-1.42f, -3.82f, 2.37f}, {-1.42f, 3.82f, 2.37f}}, yellow);
            if (k == 0) t.as(access).rail({{-1.42f, -3.82f, 2.37f}, {1.42f, -3.82f, 2.37f}}, yellow);
            else t.as(access).rail({{-1.42f, 3.82f, 2.37f}, {1.42f, 3.82f, 2.37f}}, yellow);
        }
        a.as(access).stairs({-10.2f, 10.75f, .05f}, {-10.2f, 7.75f, 2.35f}, .85f, blue, zinc, yellow);
        // Shale shakers discharge over the edge of the first pit.
        for (float y : {-1.05f, .95f}) {
            auto s = a.local(at(-9.85f, y, 2.45f));
            s.box({.75f, 0, .32f}, {.6f, 1.5f, .75f}, blue, .03f);
            s.box({-.1f, 0, .16f}, {1.5f, 1.55f, .2f}, blue, .02f);
            auto t = s.local(at(-.1f, 0, .52f) * Mat4::rotation_y(-.07f));
            for (float k : sides) t.box({0, k * .72f, .08f}, {1.6f, .05f, .34f}, yellow, .01f);
            t.box({0, 0, 0}, {1.55f, 1.4f, .03f}, mud);
            for (int i = 0; i < 4; ++i) t.box({-.6f + i * .4f, 0, .03f}, {.03f, 1.4f, .03f}, joint);
            for (float k : {-.25f, .25f}) t.tube({.1f, k - .2f, .4f}, {.1f, k + .2f, .4f}, .12f, grey, 20);
            t.box({.1f, 0, .27f}, {.24f, 1.44f, .08f}, yellow, .01f);
        }

        auto e = group("Power and pumping", engines);
        for (int i = 0; i < 2; ++i) {
            auto g = e.local(at(1.6f + i * 5.1f, -8.5f, .14f) * Mat4::rotation_z(kHalfPi));
            cabin(g, {5.6f, 2.35f, 2.5f}, chalk, white, true);
            for (float x : {-1.0f, 1.0f}) {
                g.pipe({{x, .3f, 2.4f}, {x, .3f, 3.3f}, {x + .28f, .3f, 3.62f}}, .085f, oxide, .25f, 16);
                g.tube({x, .3f, 2.62f}, {x, .3f, 3.15f}, .15f, oxide, 22);
            }
            for (float x : {-2.1f, 2.15f}) {
                g.local(at(x, 0, 2.5f)).drum(.52f, .5f, 0, .14f, grey, 32);
                g.local(at(x, 0, 2.64f)).drum(.46f, .46f, 0, .008f, black, 32);
                for (int k = 1; k < 5; ++k) g.local(at(x, 0, 2.655f)).torus(k * .11f, .006f, zinc, 28, 5);
            }
        }
        // Triplex mud pump: fluid end, liners, power end and pulsation dampener.
        auto m = e.local(at(-2.4f, -8.6f, 0) * Mat4::rotation_z(kHalfPi));
        for (float s : sides) m.ibeam({-2.4f, s * .85f, .2f}, {2.4f, s * .85f, .2f}, .32f, .22f, blue);
        m.box({-1.0f, 0, 1.0f}, {1.9f, 1.75f, 1.25f}, blue, .12f);
        m.tube({-1.1f, -.95f, 1.15f}, {-1.1f, .95f, 1.15f}, .55f, blue, 40);
        m.box({.55f, 0, .85f}, {1.1f, 1.5f, .55f}, blue, .05f);
        for (float y : {-.5f, 0.f, .5f}) {
            m.tube({1.1f, y, .85f}, {1.75f, y, .85f}, .1f, joint, 18);
            m.box({1.95f, y, .85f}, {.62f, .44f, .8f}, grey, .05f);
            m.tube({1.95f, y, 1.25f}, {1.95f, y, 1.42f}, .13f, oxide, 20);
            m.tube({2.26f, y, .85f}, {2.4f, y, .85f}, .14f, oxide, 20);
        }
        m.local(at(1.95f, .85f, 1.6f)).lathe({{0, -.32f}, {.2f, -.28f}, {.31f, -.12f}, {.33f, 0}, {.31f, .12f}, {.2f, .28f}, {.08f, .33f}, {0, .34f}}, red, 32);
        m.box({-1.1f, -.2f, 1.95f}, {1.3f, 1.1f, .35f}, grey, .06f);
        m.tube({-1.75f, -.2f, 2.15f}, {-.5f, -.2f, 2.15f}, .42f, grey, 32);
        m.pipe({{1.95f, -.62f, 1.1f}, {1.95f, -1.4f, 1.1f}, {3.9f, -1.4f, 1.1f}, {4.4f, -1.0f, 4.0f}}, .06f, zinc, .3f);
        // Fuel tank on its own cradle.
        auto f = e.as(tanks).local(at(10.1f, -3.6f, 1.75f) * Mat4::rotation_x(-kHalfPi));
        f.lathe({{0, -2.6f}, {.5f, -2.55f}, {.88f, -2.36f}, {1.02f, -2.1f}, {1.02f, 2.1f}, {.88f, 2.36f}, {.5f, 2.55f}, {0, 2.6f}}, white, 48);
        for (float z : {-1.5f, 1.5f}) {
            f.drum(1.035f, 1.035f, z - .06f, z + .06f, grey, 48);
            e.box({10.1f, -3.6f + z, .42f}, {1.7f, .22f, .86f}, blue, .02f);
        }
        for (float s : sides) e.ibeam({10.1f + s * .7f, -6.0f, .14f}, {10.1f + s * .7f, -1.2f, .14f}, .22f, .16f, blue);
        e.tube({10.1f, -3.6f, 2.7f}, {10.1f, -3.6f, 2.95f}, .2f, grey, 24);
    }

    void build() {
        substructure();
        rigFloor();
        derrick();
        racking();
        hoisting();
        doghouse();
        accessways();
        mudSystem();
        leak({.2f, .5f, floorZ + .0085f}, 1.15f, plate, deck);
        leak({-1.9f, -1.0f, floorZ + .0085f}, .6f, plate, deck);
        leak({1.9f, -.3f, floorZ + .008f}, .5f, plate, deck);
        auto spill = [](Vec3 p) {
            float c = std::exp(-(p.x * p.x + p.y * p.y) / 14);
            float t = std::exp(-(std::pow((p.x + 8.1f) / 1.1f, 2.f) + std::pow((p.y + .5f) / 4.4f, 2.f)));
            float m = std::exp(-(std::pow((p.x + 2.4f) / 2.0f, 2.f) + std::pow((p.y + 8.6f) / 2.6f, 2.f)));
            return .5f * c + .75f * t + .7f * m;
        };
        auto ruts = [](Vec3 p) {
            float turn = std::hypot(p.x - 2.5f, p.y - 6.2f) - 9.9f, lane = p.x + 7.35f;
            float arc = std::exp(-std::pow((std::abs(turn) - .95f) / .24f, 2.f)) * smoothstep(5.5f, 8, p.x);
            return std::max(arc, std::exp(-std::pow((std::abs(lane) - .95f) / .24f, 2.f)) * smoothstep(6.4f, 9.5f, p.y));
        };
        auto covered = [](Vec3 p) { return std::abs(p.x) < 6 && p.y > -5.8f && p.y < 5.9f; };
        surfacing({0, 4.6f}, {13.9f, 17.6f}, {.205f, .178f, .142f}, spill, ruts, covered, 26000);
        out.terrain_hint.preferred_camera_dist = 62;
        out.terrain_hint.preferred_target_z = 16;
        complete(412000);
    }
};

bool generate(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out = {};
    out.asset_name = "oil_drilling_derrick_rig";
    out.category = "structure.energy";
    Rig(out, seed, params, env).build();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("oil_drilling_derrick_rig", "structure.energy",
                    "Onshore drilling rig with lattice mast, box substructure, racked pipe, mud tanks and catwalk", generate)
