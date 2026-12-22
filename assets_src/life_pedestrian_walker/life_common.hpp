#pragma once
// Keep seeded mesh coordinates identical with and without native fused multiply-add.
#if defined(__clang__)
#pragma clang fp contract(off)
#elif defined(__GNUC__)
#pragma GCC optimize("fp-contract=off")
#endif

#include "sierra/geom_ops.hpp"
#include "sierra/plugin.hpp"

namespace life {
using namespace sierra;
using M = MaterialId;
constexpr Vec3 X{1, 0, 0}, Y{0, 1, 0}, Z{0, 0, 1};
constexpr float sides[] = {-1, 1};

// Each individual faces +X. All sections are in metres, including the offsets of the joints.
struct Scene {
    AssetGeometry& out;
    const EnvState& env;
    Scene(AssetGeometry& a, const char* name, const char* category, const EnvState& state) : out(a), env(state) {
        out.asset_name = name;
        out.category = category;
    }

    M dye(const char* name, Vec3 color, float rough = .91f, float nir = .33f) {
        PhysicalMaterial m;
        m.name = out.asset_name + "." + name + std::to_string(out.custom_materials.size());
        m.reflectance = Spectrum12::from_rgb_and_nir(color, nir);
        m.roughness = rough;
        m.roughness_variation = .045f;
        m.ior = 1.31f;
        m.coat_roughness = .82f;
        m.bump_strength = .045f;
        m.bump_scale = 240;
        m.thermal_emissivity = .97f;
        m.subsurface = .08f;
        return out.custom_materials.register_material(m);
    }

    bool finish() {
        for (auto& m : out.meshes) {
            geom_ops::compute_normals(m);
            for (Vec3 p : m.positions) {
                SurfaceAttrs a;
                a.height_above_ground = p.z;
                float splash = 1 - smoothstep(.03f, .23f, p.z);
                a.moisture = env.moisture * splash;
                a.wear = env.weathering * splash;
                a.color_jitter = .44f * gradient_noise(p * 23) + .36f * gradient_noise(p * 75) - .48f * splash;
                a.ao = 1 - .22f * splash;
                m.attrs.push_back(a);
            }
        }
        out.bounds = geom_ops::compute_asset_bounds(out);
        auto& h = out.terrain_hint;
        h.ground_material = mat_id(BuiltinMaterial::GravelRoad);
        h.accent_material = mat_id(BuiltinMaterial::SierraSoil);
        h.scatter_grass = false;
        h.slope_deg = 0;
        h.relief_amplitude = 0;
        h.preferred_camera_dist = std::max(3.f, 2 * length(out.bounds.extent()));
        h.preferred_target_z = out.bounds.center().z;
        return out.bounds.valid();
    }
};

struct Section {
    Vec3 p;
    float width, depth = 0;
};

struct Body {
    Mesh& mesh;
    Mat4 frame;
    Body(Scene& scene, const char* name, Vec3 p, float yaw, float scale, float mass)
        : mesh(scene.out.meshes.emplace_back()), frame(Mat4::rotation_z(yaw)) {
        frame = Mat4::from_basis(frame.transform_vector(X) * scale, frame.transform_vector(Y) * scale, Z * scale, p);
        mesh.name = name;
        mesh.default_part = scene.out.register_part(name, scene.out.category);
        scene.out.estimated_mass_kg += mass * scale * scale * scale;
    }
    Body at(Vec3 p, float yaw = 0, float pitch = 0) const {
        Body b = *this;
        // Transform directions explicitly so a weak matrix multiply in the host
        // library cannot reintroduce fused operations across compiler boundaries.
        Vec3 forward = frame.transform_vector({std::cos(yaw), std::sin(yaw), 0});
        Vec3 left = frame.transform_vector({-std::sin(yaw), std::cos(yaw), 0});
        Vec3 up = frame.transform_vector(Z);
        b.frame = Mat4::from_basis(forward * std::cos(pitch) - up * std::sin(pitch), left,
                                   forward * std::sin(pitch) + up * std::cos(pitch), frame.transform_point(p));
        return b;
    }

    // Transport the transverse axis around bent joints. A Catmull-Rom half step rounds
    // the silhouette between measured sections while retaining narrow cuffs and hems.
    void sweep(M m, std::initializer_list<Section> path, int n = 10, float folds = 0, Vec3 transverse = Y, bool smooth = true,
               bool level = false) {
        auto triangle = [&](unsigned a, unsigned b, unsigned c) {
            mesh.indices.insert(mesh.indices.end(), {a, b, c});
            mesh.face_materials.push_back(m);
        };
        unsigned base = mesh.positions.size();
        auto sample = [&](int i) {
            Section k = path.begin()[std::clamp(i, 0, int(path.size()) - 1)];
            if (!k.depth) k.depth = k.width;
            return k;
        };
        int step = smooth ? 2 : 1, last = step * (int(path.size()) - 1);
        for (int row = 0; row <= last; row++) {
            int i = row / step;
            auto a = sample(i - 1), b = sample(i), c = sample(i + 1), d = sample(i + 2);
            Vec3 axis = c.p - a.p;
            if (row % step) {
                axis = c.p - b.p;
                b.p = ((b.p + c.p) * 9 - a.p - d.p) / 16;
                b.width = std::max(.0004f, ((b.width + c.width) * 9 - a.width - d.width) / 16);
                b.depth = std::max(.0004f, ((b.depth + c.depth) * 9 - a.depth - d.depth) / 16);
            }
            Vec3 t = level ? Z : normalize(axis);
            if (std::abs(dot(t, transverse)) > .98f) transverse = std::abs(t.z) < .9f ? Z : X;
            Vec3 v = normalize(cross(t, transverse));
            transverse = cross(v, t);
            unsigned start = mesh.positions.size();
            for (int j = 0; j < n; j++) {
                float theta = j * kTwoPi / n;
                float warp = folds * (.6f * std::sin(5 * theta + .29f * row) + .4f * std::sin(3 * theta - 1.3f * row));
                Vec3 q = transverse * (b.width * std::cos(theta)) + v * (b.depth * std::sin(theta));
                mesh.positions.push_back(frame.transform_point(b.p + q * (1 + warp)));
                if (row) {
                    unsigned k = start + j, l = start + (j + 1) % n;
                    triangle(k - n, l - n, k);
                    triangle(k, l - n, l);
                }
            }
        }
        unsigned end = base + n * last;
        for (int i = 1; i < n - 1; i++) {
            triangle(base, base + i + 1, base + i);
            triangle(end, end + i, end + i + 1);
        }
    }

    void oval(M m, Vec3 p, Vec3 r, int n = 10) {
        sweep(m,
              {{p - Z * r.z, .08f * r.y, .08f * r.x},
               {p - Z * (.79f * r.z), .62f * r.y, .62f * r.x},
               {p, .999f * r.y, r.x},
               {p + Z * (.79f * r.z), .62f * r.y, .62f * r.x},
               {p + Z * r.z, .08f * r.y, .08f * r.x}},
              n, 0, Y, false);
    }
    void line(M m, Vec3 a, Vec3 b, float radius, float tip = 0, int n = 7) {
        sweep(m, {{a, radius}, {b, tip ? tip : radius}}, n, 0, Y, false);
    }
};
} // namespace life
