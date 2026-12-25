#pragma once

#include "sierra/renderer.hpp"
#include <embree4/rtcore.h>

#include <memory>
#include <stdexcept>
#include <unordered_map>

namespace sierra::render {

struct Hit {
    Vec3 position, normal;
    EvaluatedSurface surface;
    float distance, offset;
    PartId part;
    uint32_t instance_id;
    bool inside;
};

inline InstanceState combine(InstanceState base, const InstanceState& child) {
    if (child.instance_id) base.instance_id = child.instance_id;
    if (child.part_override) base.part_override = child.part_override;
    if (child.material_override) base.material_override = child.material_override;
    base.tint_scale *= child.tint_scale;
    base.nir_scale *= child.nir_scale;
    base.weathering = saturate(base.weathering + child.weathering);
    base.moisture = saturate(base.moisture + child.moisture);
    base.scorch = saturate(base.scorch + child.scorch);
    base.snow = saturate(base.snow + child.snow);
    base.char_temp_k = std::max(base.char_temp_k, child.char_temp_k);
    return base;
}

inline float wheel_tracks(Vec2 uv, Vec3 world, float depth) {
    if (uv.y < .5f || depth <= 0 || depth >= .14f) return 0;
    float u = uv.x + .027f * gradient_noise(world * .37f);
    float distance = std::min(std::abs(u - .46f), std::abs(u - .74f));
    float grit = gradient_noise(world * 27);
    return (1 - smoothstep(.034f, .086f, distance + .033f * grit))
           * smoothstep(0, .01f, depth) * (1 - smoothstep(.085f, .14f, depth));
}

inline void deposits(EvaluatedSurface& s, const TerrainEventField& field, Vec2 xy, Vec3 world,
                     Vec2 uv, bool paving, float track, float burn, float snow) {
    if (s.mat_class == MaterialClass::Water || s.mat_class == MaterialClass::ThinGlass) return;
    auto cover = [&](float amount, Vec3 rgb, float nir, float roughness, float temperature) {
        float f = saturate(amount);
        s.albedo = lerp(s.albedo,rgb,f);
        s.nir_reflectance = lerpf(s.nir_reflectance,nir,f);
        s.roughness = lerpf(s.roughness,roughness,f);
        s.coat_weight *= 1-f;
        s.metallic *= 1-f;
        s.transmittance *= 1-f;
        s.nir_transmittance *= 1-f;
        s.emission *= 1-f;
        s.nir_emission *= 1-f;
        s.thermal_k = lerpf(s.thermal_k,temperature,f);
    };
    float ash = field.sample(field.ash_cover,xy);
    float debris = field.sample(field.debris_cover,xy);
    float hail = field.sample(field.hail_cover,xy);
    if (track > 0) {
        float salt = smoothstep(.32f, .56f, gradient_noise(world*55));
        cover(track*salt, {.36f,.33f,.28f}, .32f, .72f, 273);
    }
    if (paving && !field.burn_severity.empty()) {
        // Pavement interrupts the fire front. Wind carries deposits from
        // burning verges even where the solver records no fuel consumption.
        float edge = uv.y>.5f ? smoothstep(.68f,.99f,uv.x) : .5f;
        for (Vec2 offset : {Vec2{4,0},Vec2{-4,0},Vec2{0,4},Vec2{0,-4}})
            burn = std::max(burn,field.sample(field.burn_severity,xy+offset));
        float soot = smoothstep(.08f,.65f,burn)*(1-snow);
        cover(soot*(.48f+.46f*edge),{.023f,.021f,.019f},.026f,.94f,295);
        ash = std::max(ash,soot*(.05f+.34f*edge));
    } else if (burn > .04f) {
        float carbon = clampf(.024f+.024f*fbm(world*1.7f,3),.018f,.032f);
        float f = smoothstep(.04f,.42f,burn)*(1-snow);
        s.albedo = lerp(s.albedo,Vec3{1,.94f,.89f}*carbon,f);
        s.nir_reflectance = lerpf(s.nir_reflectance,carbon,f);
        s.roughness = lerpf(s.roughness,.95f,f);
        s.coat_weight *= 1-f;
        s.transmittance *= 1-f;
        s.nir_transmittance *= 1-f;
    }
    if (ash > 0 && snow < 1) {
        Vec3 wind{.8f*world.x+.6f*world.y,.8f*world.y-.6f*world.x,world.z};
        float eddy = fbm(world*.92f,3);
        float drift = fbm(wind*Vec3{.48f,2.3f,1}+Vec3(eddy),4) + .52f*eddy + .21f*gradient_noise(world*16);
        float powder = smoothstep(.3f,.73f,ash+drift)*saturate(ash*6);
        cover(powder*(1-snow),{.46f,.44f,.41f},.43f,.95f,295);
    }
    if (debris > 0)
        cover(debris*(1+2*fbm(world*Vec3{8,25,9},3)),{.088f,.052f,.026f},.12f,.88f,291);
    if (hail > 0) {
        float radius = .6f*std::sqrt(saturate(hail));
        float d = worley_noise(world*46).x;
        cover(1-smoothstep(radius,radius+.06f,d),{.77f,.82f,.87f},.65f,.28f,273);
    }
}

// The cofactor matrix is proportional to the inverse transpose, even under shear.
inline Vec3 transform_normal(const Mat4& m, Vec3 n) {
    Vec3 x = m.transform_vector({1,0,0}), y = m.transform_vector({0,1,0}), z = m.transform_vector({0,0,1});
    Vec3 c = cross(y,z);
    Vec3 result = c*n.x + cross(z,x)*n.y + cross(x,y)*n.z;
    return normalize(dot(x,c) < 0 ? -result : result);
}

struct Primitive {
    const Mesh* mesh = nullptr;
    const CurveSet* curves = nullptr;
    const TerrainEventField* field = nullptr;
};

struct PrototypeScene;
struct Placement {
    const PrototypeScene* model;
    Mat4 xf;
    InstanceState state;
    const MaterialLibrary* custom;
};

template<class T, auto release>
using Handle = std::unique_ptr<std::remove_pointer_t<T>, decltype(release)>;

struct Scene {
    Handle<RTCScene, rtcReleaseScene> handle;
    std::vector<Placement> placements;

    explicit Scene(RTCDevice device) : handle(device ? rtcNewScene(device) : nullptr, rtcReleaseScene) {
        if (!handle) throw std::runtime_error("Embree scene creation failed");
        rtcSetSceneFlags(handle.get(), RTC_SCENE_FLAG_ROBUST);
    }
    void attach(RTCGeometry geometry, size_t index) {
        rtcCommitGeometry(geometry);
        rtcAttachGeometryByID(handle.get(), geometry, index);
    }
    void commit(bool visibility) {
        if (visibility)
            rtcSetSceneFlags(handle.get(), RTC_SCENE_FLAG_ROBUST | RTC_SCENE_FLAG_FILTER_FUNCTION_IN_ARGUMENTS);
        rtcCommitScene(handle.get());
    }
};

struct PrototypeScene : Scene {
    using Scene::Scene;
    std::vector<Primitive> primitives;
    std::unique_ptr<Scene> children;
};

// The distributed Embree ABI has a one-entry instance stack. Re-enter the inner
// instance BVH with a fresh stack and keep its hit alongside the outer query.
// The proxy's geometry ID tells us whether a closer ordinary hit superseded it.
struct Query {
    RTCRayQueryContext context;
    RTCHit inner;
    const Scene* scene;
    std::vector<uint32_t>* ids;
    uint32_t parent_id;
};

// Reject every candidate to continue traversal through the full silhouette.
// A tree with many leaves still contributes at most once per pixel.
inline void silhouettes(const Scene& scene, RTCRayHit& ray, std::vector<uint32_t>& ids, uint32_t parent = 0) {
    Query q{};
    rtcInitRayQueryContext(&q.context);
    q.scene = &scene;
    q.ids = &ids;
    q.parent_id = parent;
    RTCIntersectArguments args;
    rtcInitIntersectArguments(&args);
    args.context = &q.context;
    args.flags = RTC_RAY_QUERY_FLAG_INVOKE_ARGUMENT_FILTER;
    args.filter = [](const RTCFilterFunctionNArguments* a) {
        auto& query = *reinterpret_cast<Query*>(a->context);
        uint32_t id = query.scene->placements[a->context->instID[0]].state.instance_id;
        if (!id) id = query.parent_id;
        auto& seen = *query.ids;
        if (id && std::find(seen.begin(), seen.end(), id) == seen.end()) seen.push_back(id);
        a->valid[0] = 0;
    };
    rtcIntersect1(scene.handle.get(), &ray, &args);
}

inline void intersect_children(const RTCIntersectFunctionNArguments* args) {
    auto& outer = *reinterpret_cast<RTCRayHit*>(args->rayhit); // rtcIntersect1 only
    RTCRayHit inner{};
    inner.ray = outer.ray;
    inner.hit.geomID = RTC_INVALID_GEOMETRY_ID;
    auto& q = *reinterpret_cast<Query*>(args->context);
    if (q.ids) {
        auto& parent = q.scene->placements[args->context->instID[0]];
        silhouettes(*parent.model->children, inner, *q.ids, parent.state.instance_id);
        return;
    }
    rtcIntersect1(static_cast<RTCScene>(args->geometryUserPtr), &inner);
    if (inner.hit.geomID == RTC_INVALID_GEOMETRY_ID) return;
    reinterpret_cast<Query*>(args->context)->inner = inner.hit;
    outer.ray.tfar = inner.ray.tfar;
    outer.hit.geomID = args->geomID;
    outer.hit.instID[0] = args->context->instID[0];
}

struct Interpolants {
    Vec3 local, normal, tangent;
    Vec2 uv;
    SurfaceAttrs attrs;
    MaterialId material;
    PartId part;
};

struct GroundEdge {
    MaterialId material = 0;
    float weight = 0;
};

// With `relief`, natural boundaries follow clumps and stones much smaller
// than a raster cell. Otherwise the raster alone determines the surface.
inline Vec4 sample_terrain(const TerrainRaster& r, Vec3 world, Interpolants& s, float blend, GroundEdge& edge,
                           bool relief) {
    float u = saturate((world.x-r.min_xy.x)/(r.max_xy.x-r.min_xy.x));
    float v = saturate((r.max_xy.y-world.y)/(r.max_xy.y-r.min_xy.y));
    PartId part = 0;
    float free = 1; // fades out toward pavement and water
    if (!r.landcover.empty()) {
        // Interpolate coverage, never the numeric class IDs. Aggregate repeated
        // corners first so a diagonal boundary passes through the cell interior.
        auto coverage = [&](float x, float y) {
            x = clampf(x,0,r.landcover_cols-1);
            y = clampf(y,0,r.landcover_rows-1);
            int i = int(x), j = int(y);
            int k = std::min(i+1,r.landcover_cols-1), l = std::min(j+1,r.landcover_rows-1);
            auto at = [&](int col, int row) { return r.landcover[size_t(row)*r.landcover_cols+col]; };
            std::array<float, std::tuple_size_v<decltype(r.materials)>> weights{};
            x -= i;
            y -= j;
            weights[at(i,j)] += (1-x)*(1-y);
            weights[at(k,j)] += x*(1-y);
            weights[at(i,l)] += (1-x)*y;
            weights[at(k,l)] += x*y;
            return weights;
        };
        float x = u*(r.landcover_cols-1), y = v*(r.landcover_rows-1);
        auto w = coverage(x,y);
        // Pavement and water retain the surveyed contour. Only natural
        // materials compete in the warped field, in world metres across tiles.
        if (w[4]+w[5]+w[14] >= .5f) {
            part = w[4] > w[5] ? 4 : 5;
            if (w[14] > w[part]) part = 14;
        }
        free = 1-smoothstep(.08f,.5f,w[4]+w[5]+w[14]);
        if (!part) {
            if (std::max({w[0],w[1],w[2],w[3]}) < 1) {
                Vec3 q{world.x,world.y,0};
                auto warp = [&](float z) {
                    return .53f*fbm(q*2.1f+Vec3(z),3) + .15f*gradient_noise(q*37+Vec3(z));
                };
                Vec2 offset{warp(7),warp(23)};
                if (relief) {
                    // Decimetre lobes with ragged centimetre margins. Bound
                    // them by the cell so a fine survey keeps its contours.
                    Vec2 span = r.max_xy-r.min_xy;
                    Vec2 cell{span.x/(r.landcover_cols-1),span.y/(r.landcover_rows-1)};
                    auto ragged = [&](float z, float size) {
                        float d = .15f*gradient_noise(q*2.5f+Vec3(z)) + .06f*gradient_noise(q*8.3f+Vec3(z))
                                  + .02f*gradient_noise(q*33+Vec3(z));
                        return clampf(d/size,-.2f,.2f);
                    };
                    offset += Vec2{ragged(41,cell.x),ragged(59,cell.y)};
                }
                w = coverage(x+free*offset.x,y+free*offset.y);
            }
            PartId next = 0;
            for (PartId id = 1; id <= 3; ++id) {
                if (w[id] > w[part]) {
                    next = part;
                    part = id;
                } else if (next == part || w[id] > w[next]) next = id;
            }
            if (part && next && w[next] > 0) {
                float lead = w[part]-w[next], width = .48f;
                if (relief) {
                    // Whichever material stands higher covers the other, as
                    // soil fills in around stones and between grass clumps.
                    Vec3 q{world.x,world.y,0};
                    float relative = .42f*gradient_noise(q*6.7f+Vec3(5)) + .34f*gradient_noise(q*19+Vec3(9))
                                     + .24f*gradient_noise(q*57);
                    lead += free*(part < next ? relative : -relative);
                    width = .11f;
                    if (lead < 0) {
                        std::swap(part,next);
                        lead = -lead;
                    }
                }
                edge.material = r.materials[next];
                edge.weight = .5f*(1-smoothstep(0,width,lead));
            }
        }
    }
    Vec4 albedo;
    if (!r.albedo_rgbnir.empty() && blend>0) {
        double x = double(u)*(r.albedo_cols-1), y = double(v)*(r.albedo_rows-1);
        if (relief && part <= 3 && s.part <= 3 && free > 0) {
            // Break up the bilinear lattice between texels. The offset has
            // zero mean, so it moves no reflectance across the survey.
            Vec3 q{world.x,world.y,0};
            auto jitter = [&](float z) {
                return free*(.42f*gradient_noise(q*2.3f+Vec3(z)) + .34f*gradient_noise(q*7.9f+Vec3(z))
                             + .26f*gradient_noise(q*29+Vec3(z)));
            };
            x = std::clamp(x+jitter(71),0.,double(r.albedo_cols-1));
            y = std::clamp(y+jitter(83),0.,double(r.albedo_rows-1));
        }
        int x0 = int(x), x1 = std::min(x0+1,r.albedo_cols-1);
        int y0 = int(y), y1 = std::min(y0+1,r.albedo_rows-1);
        auto mix = [](Vec4 a, Vec4 b, float t) {
            return Vec4(lerp(a.xyz(),b.xyz(),t),lerpf(a.w,b.w,t));
        };
        auto row = [&](int j) {
            auto p = r.albedo_rgbnir.data()+size_t(j)*r.albedo_cols;
            return mix(p[x0],p[x1],x-x0);
        };
        albedo = mix(row(y0),row(y1),y-y0);
        // Unclassified ground retains the slope and NDVI inference.
        if (!part && s.part==1 && albedo.w-albedo.x>.36f*(albedo.w+albedo.x)) part = 3;
    }
    if (part && part<r.materials.size()) {
        s.part = part;
        s.material = r.materials[part];
    }
    if (!r.moisture.empty()) {
        float x = u*(r.moisture_cols-1), y = v*(r.moisture_rows-1);
        int x0 = int(x), x1 = std::min(x0+1,r.moisture_cols-1);
        int y0 = int(y), y1 = std::min(y0+1,r.moisture_rows-1);
        auto row = [&](int j) {
            auto p = r.moisture.data()+size_t(j)*r.moisture_cols;
            return lerpf(p[x0],p[x1],x-x0);
        };
        s.attrs.moisture = std::max(s.attrs.moisture,lerpf(row(y0),row(y1),y-y0));
    }
    return albedo;
}

inline Interpolants triangle(const Mesh& m, const RTCHit& h, const Mat4& xf, Vec3 ng) {
    const unsigned f = h.primID;
    const auto* i = m.indices.data() + 3ull*f;
    const float a = 1-h.u-h.v, b = h.u, c = h.v;
    auto interpolate = [&](const auto& v) { return v[i[0]]*a + v[i[1]]*b + v[i[2]]*c; };
    Interpolants s{};
    s.material = m.face_materials.empty() ? m.default_material : m.face_materials[f];
    s.part = m.face_parts.empty() ? m.default_part : m.face_parts[f];
    s.local = interpolate(m.positions);
    s.normal = ng;
    if (!m.normals.empty()) {
        Vec3 n = interpolate(m.normals);
        if (length_sq(n) > 1e-12f) s.normal = transform_normal(xf, n);
    }
    if (!m.tangents.empty()) s.tangent = xf.transform_vector(interpolate(m.tangents));
    if (!m.uvs.empty()) s.uv = interpolate(m.uvs);
    if (!m.attrs.empty()) {
        auto attr = [&](float SurfaceAttrs::*p) {
            return m.attrs[i[0]].*p*a + m.attrs[i[1]].*p*b + m.attrs[i[2]].*p*c;
        };
        s.attrs = {attr(&SurfaceAttrs::curvature), attr(&SurfaceAttrs::ao),
                   attr(&SurfaceAttrs::height_above_ground), attr(&SurfaceAttrs::sky_exposure),
                   attr(&SurfaceAttrs::drip_factor), attr(&SurfaceAttrs::moisture),
                   attr(&SurfaceAttrs::color_jitter), attr(&SurfaceAttrs::wear)};
    }
    return s;
}

inline Interpolants curve(const CurveSet& set, const RTCHit& h, const Mat4& xf, Vec3 view, Vec3& ng) {
    const bool ribbon = set.type == CurveSet::CurveType::FlatLinear;
    const float u = saturate(h.u), v = 1-u;
    float w[4]{v,u}, dw[4]{-1,1};
    if (!ribbon) {
        w[0] = v*v*v/6; w[1] = (4-6*u*u+3*u*u*u)/6;
        w[2] = (4-6*v*v+3*v*v*v)/6; w[3] = u*u*u/6;
        dw[0] = -0.5f*v*v; dw[1] = 1.5f*u*u-2*u;
        dw[2] = 2*v-1.5f*v*v; dw[3] = 0.5f*u*u;
    }
    Interpolants s{};
    s.material = set.material;
    s.part = set.part;
    float radius = 0;
    for (unsigned j = 0; j < (ribbon ? 2u : 4u); ++j) {
        const auto i = set.indices[h.primID]+j;
        const Vec4 p = set.vertices[i];
        s.local += p.xyz()*w[j];
        s.tangent += p.xyz()*dw[j];
        radius += p.w*w[j];
        if (!set.vertex_tints.empty()) s.attrs.color_jitter += set.vertex_tints[i]*w[j];
        if (!set.vertex_v.empty()) s.uv.y += set.vertex_v[i]*w[j];
    }
    if (set.vertex_v.empty()) s.uv.y = u;
    Vec3 radial = normalize(Vec3{h.Ng_x,h.Ng_y,h.Ng_z});
    if (ribbon) {
        // Flat curves face the incident ray. Embree returns a tangent as Ng.
        Vec3 x = xf.transform_vector({1,0,0}), y = xf.transform_vector({0,1,0});
        Vec3 z = xf.transform_vector({0,0,1});
        Vec3 local_view{dot(cross(y,z),view),dot(cross(z,x),view),dot(cross(x,y),view)};
        if (dot(cross(x,y),z) < 0) local_view = -local_view;
        Vec3 side = normalize(cross(s.tangent,local_view));
        ng = transform_normal(xf,cross(side,s.tangent));
        s.local += side*(h.v*radius);
        s.uv.x = 0.5f*(h.v+1);
    } else {
        Basis frame = Basis::from_normal(s.tangent);
        s.uv.x = std::atan2(dot(radial,frame.bitangent),dot(radial,frame.tangent))/kTwoPi+0.5f;
        s.local += radial*radius;
    }
    s.tangent = xf.transform_vector(s.tangent);
    s.normal = ng;
    if (ribbon && length_sq(s.local) > 1e-8f) {
        // View-facing needle ribbons otherwise look like flat disks from nadir.
        // Tilt the shading normal gently toward the tuft's outward dome vector.
        Vec3 dome = normalize(xf.transform_vector(s.local) + Vec3{0, 0, .35f});
        if (dot(dome, ng) > -.3f) s.normal = normalize(ng + dome * .42f);
    }
    s.attrs.height_above_ground = s.local.z;
    return s;
}

// The part of a world that does not depend on the camera: a BVH for each prototype, by the address of its geometry.
struct Models {
    Handle<RTCDevice, rtcReleaseDevice> device{rtcNewDevice(nullptr), rtcReleaseDevice};
    std::unordered_map<const void*, std::unique_ptr<PrototypeScene>> built;
    bool visibility = false;
};

class World {
    RTCDevice device;
    std::unordered_map<const void*, std::unique_ptr<PrototypeScene>>& models;
    const MaterialLibrary& materials;
    Vec3d origin;
    Scene root;
    std::unique_ptr<Scene> backdrop; // apart from `root`, so that bounds, counts and silhouettes never see it
    size_t shared_children = 0;
    bool visibility;

    static void check(bool ok) {
        if (!ok) throw std::runtime_error("Invalid geometry or instance hierarchy");
    }
    auto geometry(RTCGeometryType type) {
        Handle<RTCGeometry, rtcReleaseGeometry> g(rtcNewGeometry(device, type), rtcReleaseGeometry);
        if (!g) throw std::runtime_error("Embree geometry creation failed");
        return g;
    }
    void add(PrototypeScene& scene, const Mesh& m, const TerrainEventField* road_field = nullptr) {
        if (m.empty()) return;
        size_t n = m.positions.size(), f = m.triangle_count();
        auto valid = [](size_t size, size_t count) { return !size || size == count; };
        check(m.indices.size() == 3*f && valid(m.normals.size(), n) && valid(m.tangents.size(), n)
            && valid(m.uvs.size(), n) && valid(m.attrs.size(), n) && valid(m.vertex_albedo.size(), n)
            && valid(m.face_materials.size(), f) && valid(m.face_parts.size(), f));
        if (m.terrain_raster) {
            const auto& r = *m.terrain_raster;
            auto grid = [](size_t count, int rows, int cols) {
                return !count || (rows>0 && cols>0 && count==size_t(rows)*cols);
            };
            check(m.vertex_albedo.empty() && r.max_xy.x>r.min_xy.x && r.max_xy.y>r.min_xy.y
                && grid(r.albedo_rgbnir.size(),r.albedo_rows,r.albedo_cols)
                && grid(r.landcover.size(),r.landcover_rows,r.landcover_cols)
                && grid(r.moisture.size(),r.moisture_rows,r.moisture_cols)
                && std::all_of(r.landcover.begin(),r.landcover.end(),
                               [&](uint8_t id) { return id < r.materials.size(); }));
        }
        for (auto i : m.indices) check(i < n);
        auto g = geometry(RTC_GEOMETRY_TYPE_TRIANGLE);
        // Embree may read 16 bytes at the last vertex. Give float3 data padded storage.
        auto* dst = static_cast<Vec4*>(rtcSetNewGeometryBuffer(g.get(), RTC_BUFFER_TYPE_VERTEX,
                                    0, RTC_FORMAT_FLOAT3, sizeof(Vec4), n));
        if (!dst) throw std::bad_alloc();
        for (size_t i = 0; i < n; ++i) dst[i] = Vec4(m.positions[i], 0);
        rtcSetSharedGeometryBuffer(g.get(), RTC_BUFFER_TYPE_INDEX, 0, RTC_FORMAT_UINT3,
                                   m.indices.data(), 0, 3*sizeof(uint32_t), f);
        scene.attach(g.get(), scene.primitives.size());
        scene.primitives.push_back({&m, nullptr, m.event_field ? m.event_field.get() : road_field});
    }
    void add(PrototypeScene& scene, const CurveSet& c, const TerrainEventField* field = nullptr) {
        if (c.empty()) return;
        const bool flat = c.type == CurveSet::CurveType::FlatLinear;
        size_t n = c.vertices.size();
        check((c.vertex_tints.empty() || c.vertex_tints.size() == n)
           && (c.vertex_v.empty() || c.vertex_v.size() == n));
        for (size_t i : c.indices) check(i + (flat ? 2 : 4) <= n);
        auto g = geometry(flat ? RTC_GEOMETRY_TYPE_FLAT_LINEAR_CURVE : RTC_GEOMETRY_TYPE_ROUND_BSPLINE_CURVE);
        rtcSetSharedGeometryBuffer(g.get(), RTC_BUFFER_TYPE_VERTEX, 0, RTC_FORMAT_FLOAT4,
                                   c.vertices.data(), 0, sizeof(Vec4), n);
        rtcSetSharedGeometryBuffer(g.get(), RTC_BUFFER_TYPE_INDEX, 0, RTC_FORMAT_UINT,
                                   c.indices.data(), 0, sizeof(uint32_t), c.indices.size());
        scene.attach(g.get(), scene.primitives.size());
        scene.primitives.push_back({nullptr, &c, field});
    }
    void place(Scene& scene, const PrototypeScene& model, Mat4 xf, InstanceState state,
               const MaterialLibrary* custom) {
        if (model.primitives.empty() && !model.children) return;
        auto g = geometry(RTC_GEOMETRY_TYPE_INSTANCE);
        rtcSetGeometryInstancedScene(g.get(), model.handle.get());
        rtcSetGeometryTransform(g.get(), 0, RTC_FORMAT_FLOAT3X4_ROW_MAJOR, xf.m);
        scene.attach(g.get(), scene.placements.size());
        scene.placements.push_back({&model,xf,state,custom});
    }
    void add_children(PrototypeScene& model, const std::vector<Prototype>& prototypes,
                      const std::vector<InstanceGroup>& instances) {
        if (instances.empty()) return;
        auto children = std::make_unique<Scene>(device);
        // Only local transforms and state belong in the shared BVH. The root
        // placement owns the material library and the individual tree's state.
        groups(*children, prototypes, instances, {}, {}, nullptr, true);
        if (children->placements.empty()) return;
        children->commit(visibility);
        auto proxy = geometry(RTC_GEOMETRY_TYPE_USER);
        rtcSetGeometryUserPrimitiveCount(proxy.get(), 1);
        rtcSetGeometryUserData(proxy.get(), children->handle.get());
        rtcSetGeometryBoundsFunction(proxy.get(), [](const RTCBoundsFunctionArguments* a) {
            rtcGetSceneBounds(static_cast<RTCScene>(a->geometryUserPtr), a->bounds_o);
        }, nullptr);
        rtcSetGeometryIntersectFunction(proxy.get(), intersect_children);
        model.attach(proxy.get(), model.primitives.size());
        model.children = std::move(children);
    }
    void groups(Scene& scene, const std::vector<Prototype>& prototypes,
                const std::vector<InstanceGroup>& instances, Mat4 xf, InstanceState state,
                const MaterialLibrary* custom, bool nested = false, const TerrainEventField* field = nullptr) {
        for (const auto& group : instances) {
            if (!group.count()) continue;
            check(group.prototype_index < prototypes.size());
            check(group.states.empty() || group.states.size() == group.count());
            const auto& p = prototypes[group.prototype_index];
            check(!nested || p.sub_instances.empty());
            auto& model = models[&p];
            if (!model) {
                model = std::make_unique<PrototypeScene>(device);
                for (const auto& m : p.meshes) add(*model, m, field);
                for (const auto& c : p.curves) add(*model, c, field);
                add_children(*model, prototypes, p.sub_instances);
                model->commit(visibility);
            }
            for (size_t i = 0; i < group.count(); ++i)
                place(scene, *model, xf*group.transforms[i],
                      group.states.empty() ? state : combine(state,group.states[i]), custom);
        }
    }
    void place(Scene& scene, const PlacedAsset& a, const TerrainEventField* field) {
        check(a.asset);
        const auto& asset = *a.asset;
        auto& model = models[a.asset];
        if (!model) {
            model = std::make_unique<PrototypeScene>(device);
            const auto* road_field = asset.asset_name == "road" ? field : nullptr;
            for (const auto& m : asset.meshes) add(*model, m, road_field);
            for (const auto& c : asset.curves) add(*model, c);
            // A referenced prototype with children already uses both levels.
            bool nested = std::any_of(asset.instances.begin(), asset.instances.end(),
                [&](const InstanceGroup& g) {
                    return g.count() && g.prototype_index < asset.prototypes.size()
                        && !asset.prototypes[g.prototype_index].sub_instances.empty();
                });
            if (!nested) add_children(*model, asset.prototypes, asset.instances);
            model->commit(visibility);
        }
        Mat4 xf = a.world_transform.relative_to(origin);
        place(scene, *model, xf, a.state, &asset.custom_materials);
        if (!model->children)
            groups(scene, asset.prototypes, asset.instances, xf, a.state, &asset.custom_materials);
    }
    static AABB bounds(const Scene& scene) {
        RTCBounds b;
        rtcGetSceneBounds(scene.handle.get(), &b);
        return {{b.lower_x,b.lower_y,b.lower_z}, {b.upper_x,b.upper_y,b.upper_z}};
    }
    // The scene that holds the nearest hit, or null. The backdrop only answers where it is closer.
    const Scene* trace(RTCRayHit& ray, Query& q) const {
        rtcInitRayQueryContext(&q.context);
        RTCIntersectArguments args;
        rtcInitIntersectArguments(&args);
        args.context = &q.context;
        rtcIntersect1(root.handle.get(), &ray, &args);
        const Scene* hit = ray.hit.geomID == RTC_INVALID_GEOMETRY_ID ? nullptr : &root;
        if (!backdrop) return hit;
        RTCHit near = ray.hit;
        Query far{};
        rtcInitRayQueryContext(&far.context);
        args.context = &far.context;
        ray.hit.geomID = RTC_INVALID_GEOMETRY_ID;
        rtcIntersect1(backdrop->handle.get(), &ray, &args);
        if (ray.hit.geomID != RTC_INVALID_GEOMETRY_ID) {
            q.inner = far.inner;
            return backdrop.get();
        }
        ray.hit = near;
        return hit;
    }
public:
    // Builds the models that `shared` does not hold yet.
    World(Models& shared, const RenderScene& input, Vec3d anchor)
        : device(shared.device.get()), models(shared.built), materials(input.materials), origin(anchor), root(device),
          visibility(shared.visibility) {
        for (const auto& a : input.assets) place(root, a, input.terrain.event_field.get());
        auto& terrain = models[&input.terrain];
        if (!terrain) {
            terrain = std::make_unique<PrototypeScene>(device);
            add(*terrain, input.terrain);
            for (const auto& c : input.terrain_curves) add(*terrain, c, input.terrain.event_field.get());
            terrain->commit(visibility);
        }
        Mat4 xf = Mat4d{}.relative_to(origin);
        place(root, *terrain, xf, {}, nullptr);
        groups(root, input.terrain_prototypes, input.terrain_instances, xf, {}, nullptr, false,
               input.terrain.event_field.get());
        root.commit(visibility);
        for (const auto& [key,model] : models)
            if (model->children) shared_children += model->children->placements.size();
        if (!input.backdrop.empty()) {
            backdrop = std::make_unique<Scene>(device);
            for (const auto& a : input.backdrop.assets) place(*backdrop, a, nullptr);
            groups(*backdrop, input.backdrop.prototypes, input.backdrop.instances, xf, {}, nullptr);
            backdrop->commit(false);
        }
        if (rtcGetDeviceError(device) != RTC_ERROR_NONE)
            throw std::runtime_error("Embree scene build failed");
    }

    AABB bounds() const { return bounds(root); }
    AABB backdrop_bounds() const { return backdrop ? bounds(*backdrop) : AABB{}; }

    size_t root_instances() const { return root.placements.size(); }
    size_t child_instances() const { return shared_children; }

    void projected_instances(Vec3 start, Vec3 dir, std::vector<uint32_t>& ids) const {
        ids.clear();
        RTCRayHit ray{};
        ray.ray = {start.x,start.y,start.z,0, dir.x,dir.y,dir.z,0,
                   std::numeric_limits<float>::infinity(),~0u,0,0};
        ray.hit.geomID = RTC_INVALID_GEOMETRY_ID;
        silhouettes(root, ray, ids);
    }

    // Whether anything lies within `far`, without evaluating its surface.
    bool occluded(Vec3 start, Vec3 dir, float far) const {
        Query q{};
        RTCRayHit ray{};
        ray.ray = {start.x,start.y,start.z,0, dir.x,dir.y,dir.z,0, far,~0u,0,0};
        ray.hit.geomID = RTC_INVALID_GEOMETRY_ID;
        return trace(ray, q);
    }

    bool intersect(Vec3 start, Vec3 dir, Hit& hit, float near = 0,
                   float far = std::numeric_limits<float>::infinity()) const {
        Query q{};
        RTCRayHit ray{};
        ray.ray = {start.x,start.y,start.z,near, dir.x,dir.y,dir.z,0, far,~0u,0,0};
        ray.hit.geomID = RTC_INVALID_GEOMETRY_ID;
        const Scene* scene = trace(ray, q);
        if (!scene) return false;
        Placement p = scene->placements[ray.hit.instID[0]];
        if (ray.hit.geomID == p.model->primitives.size()) {
            const auto& child = p.model->children->placements[q.inner.instID[0]];
            p.model = child.model;
            p.xf = p.xf * child.xf;
            p.state = combine(p.state, child.state);
            ray.hit = q.inner;
        }
        auto& h = ray.hit;
        auto& prim = p.model->primitives[h.geomID];
        hit.distance = ray.ray.tfar;
        hit.position = start + dir*hit.distance;
        Vec3 ng = transform_normal(p.xf,{h.Ng_x,h.Ng_y,h.Ng_z});
        auto s = prim.mesh ? triangle(*prim.mesh,h,p.xf,ng) : curve(*prim.curves,h,p.xf,-dir,ng);
        hit.inside = dot(ng,dir) > 0;
        hit.normal = hit.inside ? -ng : ng;
        // A ray spawned close to the camera can round straight back onto a
        // triangle when Embree transforms it into a high-elevation DEM. Bound
        // the rounding at both ends of the instance transform, along Ng.
        Vec3 translation{p.xf.m[3],p.xf.m[7],p.xf.m[11]};
        Vec3 magnitude = abs_v(hit.position)+abs_v(translation);
        hit.offset = std::max(2e-6f, std::numeric_limits<float>::epsilon() *
            (3*dot(abs_v(ng),magnitude)+hit.distance));
        if (dot(s.normal,hit.normal) < 0) s.normal = -s.normal;
        // The facets of the surrounding country are metres wide, and under a low sun whole ones would turn dark along
        // the terminator. Light it as the curved surface they stand for, with rays leaving from that surface.
        if (scene == backdrop.get() && prim.mesh && prim.mesh->terrain_raster && !prim.mesh->normals.empty()
            && dot(s.normal,dir) < 0) {
            const auto* i = prim.mesh->indices.data() + 3ull*h.primID;
            const float w[3]{1-h.u-h.v,h.u,h.v};
            for (int k = 0; k < 3; ++k)
                hit.offset += w[k]*std::max(0.f,dot(prim.mesh->positions[i[k]]-s.local,prim.mesh->normals[i[k]]));
            hit.normal = normalize(s.normal);
        }
        s.tangent -= s.normal*dot(s.normal,s.tangent);
        s.tangent = length_sq(s.tangent) < 1e-12f ? Basis::from_normal(s.normal).tangent : normalize(s.tangent);
        Vec3 world = (origin+Vec3d(hit.position)).to_float();
        Vec4 measured{};
        float blend = 0;
        GroundEdge edge;
        if (prim.mesh && prim.mesh->terrain_raster) {
            const auto& r = *prim.mesh->terrain_raster;
            if (!r.albedo_rgbnir.empty()) blend = saturate(prim.mesh->albedo_blend);
            bool relief = false;
            for (int i = 1; i <= 3; ++i)
                relief |= materials.get(r.materials[i]).micro_detail != MicroDetailType::None;
            measured = sample_terrain(r,world,s,blend,edge,relief);
        } else if (prim.mesh && !prim.mesh->vertex_albedo.empty()) {
            const auto& mesh = *prim.mesh;
            auto i = mesh.indices.data() + 3ull*h.primID;
            auto a = mesh.vertex_albedo[i[0]], b = mesh.vertex_albedo[i[1]], c = mesh.vertex_albedo[i[2]];
            float u = h.u, v = h.v, w = 1-u-v;
            measured = {a.xyz()*w+b.xyz()*u+c.xyz()*v, a.w*w+b.w*u+c.w*v};
            blend = saturate(mesh.albedo_blend);
        }
        // Nothing in the backdrop is an instance of the scene, whatever state its models carry.
        hit.instance_id = scene == backdrop.get() ? 0 : p.state.instance_id;
        hit.part = p.state.part_override ? p.state.part_override : s.part;
        auto id = p.state.material_override ? p.state.material_override : s.material;
        const auto& library = p.custom && id >= mat_id(BuiltinMaterial::BuiltinCount)
                              && id < p.custom->size() ? *p.custom : materials;
        const auto* field = prim.field;
        const auto& mat = library.get(id);
        // Aerial pavement tints measure the tops of exposed chips. At
        // grazing incidence the binder between chips dominates the return.
        if (s.part == 5 && mat.micro_detail == MicroDetailType::AsphaltPaving && s.uv.y > .5f) {
            float top = smoothstep(.64f,.98f,std::abs(dot(s.normal,dir)));
            Vec3 rgb = lerp(mat.reflectance.to_linear_srgb(),measured.xyz(),blend);
            float nir = lerpf(mat.reflectance.nir_850nm(),measured.w,blend);
            float grey = clampf(.047f + .052f*luminance(rgb),.048f,.072f);
            Vec3 binder = lerp(Vec3(grey),clamp(rgb,.048f,.072f),.16f);
            measured = Vec4(lerp(binder,rgb,top),lerpf(1.04f*grey,nir,top));
            blend = 1;
        }
        bool paving = false;
        float track = 0;
        Vec2 xy{world.x,world.y};
        if (field && !field->in_bounds(xy)) field = nullptr;
        if (field) {
            auto& state = p.state;
            Vec2 front = xy;
            if (!field->fireline_intensity_kw_m.empty() && field->sample(field->char_temp_k,xy) > 350) {
                // Resolve pockets of unburned fuel between the solver cells.
                // All ground primitives share the same world-space fire edge.
                float dx = (field->max_xy.x-field->min_xy.x)/(field->cols-1);
                float dy = (field->max_xy.y-field->min_xy.y)/(field->rows-1);
                Vec3 q{xy.x*2,xy.y*2,0};
                front += Vec2{fbm(q,4),fbm(q+Vec3(19),4)} * std::min(.85f,.62f*std::min(dx,dy));
            }
            state.scorch = std::max(state.scorch,field->sample(field->burn_severity,front));
            state.char_temp_k = std::max(state.char_temp_k,field->sample(field->char_temp_k,front));
            state.moisture = std::max(state.moisture,field->sample(field->wetness,xy));
            float depth = field->sample(field->snow_depth_m,xy);
            state.snow = std::max(state.snow,saturate(depth/.035f));
            paving = mat.micro_detail == MicroDetailType::AsphaltPaving ||
                     mat.micro_detail == MicroDetailType::ConcreteCast;
            // Noncombustible paving can collect soot, but a hot neighbouring
            // cell must not turn the whole road mesh into an emitter.
            if (paving) state.char_temp_k = 0;
            if (paving && depth > 0) {
                track = wheel_tracks(s.uv,world,depth);
                state.snow *= 1-.975f*track;
                state.moisture = std::max(state.moisture,.8f*track);
            }
        }
        hit.surface = evaluate_surface_material(mat, world,
                        s.local, hit.normal, s.normal, s.tangent, s.uv, s.attrs, p.state, measured, blend);
        if (edge.weight > 0 && !p.state.material_override) {
            auto other = evaluate_surface_material(library.get(edge.material),world,s.local,hit.normal,
                                                    s.normal,s.tangent,s.uv,s.attrs,p.state,measured,blend);
            auto& a = hit.surface;
            a.albedo = lerp(a.albedo,other.albedo,edge.weight);
            a.nir_reflectance = lerpf(a.nir_reflectance,other.nir_reflectance,edge.weight);
            a.bump_normal = normalize(lerp(a.bump_normal,other.bump_normal,edge.weight));
            a.roughness = lerpf(a.roughness,other.roughness,edge.weight);
            a.ior = lerpf(a.ior,other.ior,edge.weight);
        }
        if (field) deposits(hit.surface,*field,xy,world,s.uv,paving,track,p.state.scorch,p.state.snow);
        Vec3& n = hit.surface.bump_normal;
        if (dot(n,dir) >= -1e-5f || dot(n,hit.normal) <= 0) n = hit.normal;
        return true;
    }
};

} // namespace sierra::render
