#include "sierra/plugin.hpp"
#include "sierra/renderer.hpp"
#include "sierra/rng.hpp"
#include "../src/render/sky.hpp"

#include <charconv>
#include <filesystem>
#include <fstream>
#include <sys/resource.h>
#include <iostream>
#include <stdexcept>

#include "../src/cli/lens.hpp"

using namespace sierra;
namespace {

void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

MaterialId material(RenderScene& scene, const char* name, MaterialClass kind, Vec3 rgb, float nir,
                    float roughness, Vec3 through = {}, float transmitted_nir = 0) {
    PhysicalMaterial m;
    m.name = name;
    m.mat_class = kind;
    m.reflectance = Spectrum12::from_rgb_and_nir(rgb,nir);
    m.transmittance = Spectrum12::from_rgb_and_nir(through,transmitted_nir);
    m.roughness = roughness;
    m.roughness_variation = m.bump_strength = 0;
    if (kind == MaterialClass::Conductor) m.metallic = 1;
    if (kind == MaterialClass::ThinFoliage) m.coat_weight = 0.35f;
    if (kind == MaterialClass::Water) m.ior = 1.333f;
    return scene.materials.register_material(m);
}

Mesh panel(Vec3 origin, Vec3 u, Vec3 v, MaterialId id, PartId part) {
    Mesh m;
    m.positions = {origin,origin+u,origin+u+v,origin+v};
    m.indices = {0,1,2,0,2,3};
    m.uvs = {{0,0},{1,0},{1,1},{0,1}};
    m.normals.assign(4,normalize(cross(u,v)));
    m.tangents.assign(4,normalize(u));
    m.attrs.resize(4);
    m.default_material = id;
    m.default_part = part;
    return m;
}

Mesh sphere(MaterialId id) {
    Mesh m;
    m.default_material = id;
    m.default_part = 2;
    constexpr int steps = 64;
    for (int i=0; i<=steps; ++i) {
        float phi = kPi*i/steps;
        for (int j=0; j<2*steps; ++j) {
            float a = kPi*j/steps;
            Vec3 n{std::cos(a)*std::sin(phi),std::sin(a)*std::sin(phi),std::cos(phi)};
            m.positions.push_back(n);
            m.normals.push_back(n);
            if (i == steps) continue;
            uint32_t p = i*2*steps+j, q = i*2*steps+(j+1)%(2*steps);
            m.indices.insert(m.indices.end(),{p,p+2*steps,q,q,p+2*steps,q+2*steps});
        }
    }
    return m;
}

void garden(RenderScene& scene, AssetGeometry& asset) {
    auto stone = material(scene,"limestone",MaterialClass::OpaqueDielectric,{0.45f,0.39f,0.32f},0.42f,0.72f);
    auto clay = material(scene,"terracotta",MaterialClass::OpaqueDielectric,{0.55f,0.115f,0.045f},0.4f,0.48f);
    auto copper = material(scene,"copper",MaterialClass::Conductor,{0.93f,0.52f,0.3f},0.87f,0.24f);
    auto glaze = material(scene,"teal ceramic",MaterialClass::OpaqueDielectric,{0.027f,0.21f,0.24f},0.2f,0.18f);
    auto leaf = material(scene,"grass",MaterialClass::ThinFoliage,{0.055f,0.23f,0.026f},0.55f,0.45f,
                         {0.045f,0.13f,0.014f},0.38f);
    auto glass = material(scene,"low iron glass",MaterialClass::ThinGlass,Vec3(0.04f),0.04f,0,
                          {0.73f,0.94f,0.92f},0.87f);
    auto water = material(scene,"pool",MaterialClass::Water,{0.04f,0.09f,0.12f},0.01f,0);
    scene.sky.sun_elevation_deg = 17;
    scene.sky.sun_azimuth_deg = 154;
    scene.terrain = panel({-12000,-12000,0},{24000,0,0},{0,24000,0},stone,1);
    asset.meshes.push_back(panel({1.62f,-0.87f,0},{1.18f,0.31f,0},{0,0,1.8f},glass,5));
    asset.meshes.push_back(panel({-4,-3,0.018f},{8,0,0},{0,1.45f,0},water,6));

    Prototype ball;
    ball.meshes.push_back(sphere(clay));
    InstanceGroup child;
    child.prototype_index = asset.add_prototype(std::move(ball));
    child.add(Mat4::translation({0,0,0.8f})*Mat4::scale(0.8f));
    Prototype sculpture;
    sculpture.sub_instances.push_back(child);
    CurveSet hoop;
    hoop.type = CurveSet::CurveType::RoundBSpline;
    hoop.material = copper;
    hoop.part = 7;
    std::vector<Vec3> arc;
    for (int i=0; i<=24; ++i) {
        float a = kPi*i/24;
        arc.push_back({1.06f*std::cos(a),0.38f,1.97f*std::sin(a)});
    }
    hoop.add_strand(arc,std::vector<float>(arc.size(),0.034f));
    sculpture.curves.push_back(hoop);
    InstanceGroup row;
    row.prototype_index = asset.add_prototype(std::move(sculpture));
    row.add(Mat4::translation({-1.92f,0.16f,0})*Mat4::scale(0.91f));
    row.add(Mat4::rotation_z(-0.22f)*Mat4::scale({1,1,1.21f}),{.part_override=3,.material_override=copper});
    row.add(Mat4::translation({1.88f,0.27f,0})*Mat4::scale(0.82f),{.part_override=4,.material_override=glaze});
    asset.instances.push_back(row);

    auto grass = [&](Seed seed, int count) {
        CurveSet c;
        c.material = leaf;
        c.part = 8;
        for (int i=0; i<count; ++i) {
            Rng rng(seed.child(i));
            Vec2 d = rng.disk();
            Vec3 p{d.x*0.17f,d.y*0.17f,0};
            float height = rng.range(0.16f,0.55f);
            c.add_strand({p,p+Vec3{d.x*0.045f,d.y*0.045f,height*0.6f},
                          p+Vec3{d.x*0.22f,d.y*0.22f,height}}, {0.009f,0.006f,0.0003f},rng.range(-1,1));
        }
        return c;
    };
    Prototype patch;
    patch.curves.push_back(grass(Seed{1},135));
    scene.terrain_prototypes.push_back(std::move(patch));
    InstanceGroup border;
    for (int i=0; i<165; ++i) {
        Rng rng(Seed{2}.child(i));
        float x = rng.range(-4,4);
        float y = i < 120 ? rng.range(1.35f,3.f) : rng.range(-1.25f,-0.83f);
        if (y<0 && std::abs(x)<1.15f) continue;
        float yaw = rng.range(0,kTwoPi);
        float sc = rng.range(0.6f,1.3f);
        border.add(Mat4::translation({x,y,0})*Mat4::rotation_z(yaw)*Mat4::scale(sc));
    }
    scene.terrain_instances.push_back(std::move(border));
    scene.terrain_curves.push_back(grass(Seed{3},35));
    for (auto& p : scene.terrain_curves.front().vertices) p.x -= 0.96f;
    asset.curves.push_back(grass(Seed{4},20));
    for (auto& p : asset.curves.front().vertices) p.x += 0.96f;
    scene.assets.push_back({&asset});
}

void check_sky() {
    RenderScene scene;
    scene.sky.sun_azimuth_deg = 0;
    scene.sky.sun_elevation_deg = 30;
    scene.sky.sun_angular_radius_deg = 0.5f;
    CameraSpec camera;
    camera.position = {};
    camera.look_at = {std::sqrt(3.0),0,1};
    camera.width = camera.height = 64;
    camera.vfov_deg = 8;
    RenderOptions opts;
    opts.spp = 8;
    opts.denoise = false;
    auto sky = render_scene(scene,camera,opts);
    // The disk spans eight pixels at this field of view.
    auto center = 32*64+32;
    require(luminance(sky.beauty_hdr[center+2])>1000 && luminance(sky.beauty_hdr[center+5])<10,
            "solar disk radius or radiance");
    require(sky.depth[center]==0 && sky.nir_850.empty(),"empty sky channels");
    scene.terrain = panel({-1000,-1000,0},{2000,0,0},{0,2000,0},0,1);
    camera.position = {0,0,500};
    camera.look_at = {};
    scene.sky.sun_intensity = 0;
    opts.max_bounces = 0;
    scene.sky.haze_density = 0;
    auto clear = render_scene(scene,camera,opts);
    scene.sky.haze_density = 0.003f;
    auto hazy = render_scene(scene,camera,opts);
    require(luminance(clear.beauty_hdr[center])==0 && luminance(hazy.beauty_hdr[center])>0.01f,
            "atmospheric in-scattering");
}

void check_placement() {
    RenderScene scene;
    AssetGeometry asset;
    auto red = material(scene,"red",MaterialClass::OpaqueDielectric,{0.65f,0.1f,0.07f},0.4f,0.5f);
    Prototype plate;
    plate.meshes.push_back(panel({-1,-1,0},{2,0,0},{0,2,0},0,1));
    InstanceGroup inner;
    inner.prototype_index = asset.add_prototype(std::move(plate));
    inner.add(Mat4::translation({0,0,1})*Mat4::rotation_y(kPi/4),{.part_override=23});
    Prototype parent;
    parent.sub_instances.push_back(inner);
    InstanceGroup outer;
    outer.prototype_index = asset.add_prototype(std::move(parent));
    outer.add(Mat4::translation({1,0,0})*Mat4::scale({2,1,1}),{.part_override=12,.material_override=red});
    asset.instances.push_back(outer);
    Vec3d anchor{12345678.25,34567890.5,0.125};
    scene.assets.push_back({&asset,Mat4d::translation(anchor)});
    CameraSpec camera;
    camera.width = camera.height = 40;
    camera.position = anchor+Vec3d{1,0,4};
    camera.look_at = anchor+Vec3d{1,0,1};
    camera.up = {0,1,0};
    RenderOptions options;
    options.spp = 4;
    options.denoise = false;
    options.num_threads = 1;
    auto a = render_scene(scene,camera,options);
    size_t center = 20*40+20;
    require(a.part_id[center]==23 && std::abs(a.depth[center]-3)<0.04f,"nested placement or part ID");
    require(a.albedo[center].x > 4*a.albedo[center].y,"parent material override");
    require(dot(a.normal[center],normalize(Vec3{1,0,2}))>0.995f,"inverse-transpose normal");
    options.num_threads = 4;
    auto b = render_scene(scene,camera,options);
    require(a.total_rays==b.total_rays && a.depth==b.depth && a.part_id==b.part_id,"tile scheduling");
    for (size_t i=0; i<a.depth.size(); ++i)
        require(length(a.beauty_hdr[i]-b.denoised_hdr[i])==0,"non-deterministic HDR");
}

void check_orbital_projection() {
    RenderScene scene;
    Vec3d target{12345678.25,34567890.5,1634.125};
    Vec3 up{0,0.8f,0.6f}, eye{0,-0.6f,0.8f};
    AssetGeometry back, front;
    back.meshes.push_back(panel(Vec3{-0.6f,0,0}-up*0.3f,{1.2f,0,0},up*0.6f,0,1));
    front.meshes.push_back(panel(Vec3{-0.3f,0,0}-up*0.3f,{0.6f,0,0},up*0.6f,0,2));
    scene.assets.push_back({&back,Mat4d::translation(target)});
    scene.assets.push_back({&front,Mat4d::translation(target+Vec3d(eye)*0.0005)});
    CameraSpec c;
    c.look_at = target;
    c.position = target+Vec3d{0,-0.75,1}*(617000-target.z);
    c.width = 6;
    c.height = 4;
    c.orthographic = true;
    c.gsd_meters = 0.30f;
    c.sensor_altitude_m = 617000;
    RenderOptions opts{.spp=8,.max_bounces=0,.denoise=false};
    auto r = render_scene(scene,c,opts);
    for (int y=0; y<c.height; ++y) for (int x=0; x<c.width; ++x) {
        uint32_t expected = !x || x==5 || !y || y==3 ? 0 : x==1 || x==4 ? 1 : 2;
        require(r.part_id[y*c.width+x]==expected,"off-nadir swath or submillimetre depth ordering");
    }
    require(std::abs(r.depth[7]-r.depth[8]-0.0005f)<2e-6f,"orbital ground precision");
    require(std::abs(r.depth_offset_m+r.depth[7]-length(c.position-target))<1e-4,
            "orbital depth datum must recover the physical slant range");
    c.orthographic = false;
    c.vfov_deg = rad_to_deg(2*std::atan(0.6f/float(length(c.position-target))));
    auto perspective = render_scene(scene,c,opts);
    require(r.part_id==perspective.part_id && std::abs(perspective.depth[8]-length(c.position-target))<0.1,
            "distant pinhole ray shift or range");

    RenderScene chart;
    chart.terrain = panel({.5f,-2,0},{1.5f,0,0},{0,4,0},0,1);
    c.position = {0,0,1};
    c.look_at = {};
    c.up = {0,1,0};
    c.sensor_altitude_m = 0;
    c.vfov_deg = 90;
    c.width = c.height = 64;
    auto pinhole = render_scene(chart,c,opts);
    int row = 32*64;
    c.pixel_aspect = .8f; // fx = 40, fy = 32. The edge at x = 0.5 moves from pixel 48 to 52.
    auto anamorphic = render_scene(chart,c,opts);
    require(anamorphic.part_id[row+51]==0 && anamorphic.part_id[row+52]==1,
            "independent horizontal focal length");
    c.pixel_aspect = 1;
    // x = 0.5 is imaged at x' = 0.5875 on the horizontal optical axis.
    c.distortion = {.4f,0,0,.05f,0};
    auto calibrated = render_scene(chart,c,opts);
    require(pinhole.part_id[row+49]==1 && calibrated.part_id[row+49]==0 &&
            calibrated.depth[row+49]==0 && calibrated.part_id[row+52]==1,
            "calibrated projection must move depths and labels with the edge");
    c.vignette = true;
    auto shaded = render_scene(chart,c,opts);
    require(calibrated.part_id==shaded.part_id && calibrated.depth==shaded.depth &&
            luminance(shaded.beauty_hdr[row+61])<.7f*luminance(calibrated.beauty_hdr[row+61]),
            "natural lens falloff must affect light only");
    c.distortion = {-1.5f,0,0,0,0};
    bool rejected = false;
    try { render_scene(chart,c,opts); } catch (const std::invalid_argument&) { rejected = true; }
    require(rejected,"folded lens profile");
}

void check_shared_assets() {
    RenderScene scene;
    AssetGeometry asset;
    auto red = material(scene,"red",MaterialClass::OpaqueDielectric,{0.65f,0.04f,0.04f},0.3f,0.7f);
    auto green = material(scene,"green",MaterialClass::OpaqueDielectric,{0.04f,0.65f,0.04f},0.5f,0.7f);
    asset.custom_materials = scene.materials;
    scene.materials = MaterialLibrary::default_library();
    Prototype tile;
    tile.meshes.push_back(panel({-0.25f,-0.25f,0},{0.5f,0,0},{0,0.5f,0},0,1));
    InstanceGroup group;
    group.prototype_index = asset.add_prototype(std::move(tile));
    for (int i=0; i<3072; ++i) {
        InstanceState state;
        if (!i) state.part_override = 23;
        if (i==1) state.material_override = green;
        group.add(Mat4::translation({float(i/64),-float(i%64),0.2f})*Mat4::rotation_y(kPi/4),state);
    }
    asset.instances.push_back(std::move(group));
    asset.meshes.push_back(panel({-1,-2,-1},{2,0,0},{0,3,0},0,4));
    Vec3d target{12345678.25,34567890.5,1400};
    auto xf = Mat4d::from_mat4(Mat4::rotation_z(kHalfPi)*Mat4::scale({2,1,1}));
    for (int i=0; i<1536; ++i) {
        xf.m[3] = target.x+80*(i%48);
        xf.m[7] = target.y+110*(i/48);
        xf.m[11] = target.z;
        scene.assets.push_back({&asset,xf,{.part_override=12,.material_override=red,
            .tint_scale=Vec3(i ? 0.5f : 1.f)}});
    }
    CameraSpec c;
    c.width = c.height = 1;
    c.orthographic = true;
    c.gsd_meters = 0.001f;
    c.sensor_altitude_m = 617000;
    auto observe = [&](double x) {
        c.look_at = target+Vec3d{x,0,0};
        c.position = {c.look_at.x,c.look_at.y,617000};
        return render_scene(scene,c,{.spp=4,.max_bounces=0,.denoise=false});
    };
    rusage before{}, after{};
    getrusage(RUSAGE_SELF,&before);
    auto first = observe(0);
    getrusage(RUSAGE_SELF,&after);
    long peak_kib = after.ru_maxrss-before.ru_maxrss;
    std::cout << first.root_instances << " roots, " << first.child_instances << " children, "
              << first.build_ms << " ms build, peak RSS increase " << peak_kib << " KiB\n";
    require(first.root_instances==1536 && first.child_instances==3072,"shared assets flattened");
    // Generous bounds for a loaded host. A flattened 4.7M-placement array alone exceeds 500 MiB.
    require(first.build_ms<5000 && peak_kib<256*1024,"shared scene build cost");
    require(first.part_id[0]==23 && first.albedo[0].x>4*first.albedo[0].y,"inherited custom material");
    require(dot(first.normal[0],normalize(Vec3{0,1,2}))>0.995f,"composed child normal");
    auto second = observe(1);
    require(second.part_id[0]==12 && second.albedo[0].y>4*second.albedo[0].x,"child material override");
    auto other = observe(80);
    require(std::abs(other.albedo[0].x/first.albedo[0].x-0.5f)<1e-4f,"per-tree state lost");
}

void check_directional_materials() {
    RenderScene scene;
    scene.sky.sun_elevation_deg = 50;
    scene.sky.sun_azimuth_deg = 0;
    scene.sky.sky_intensity = 0;
    CameraSpec camera;
    camera.position = {0,0,1};
    camera.look_at = {};
    camera.up = {0,1,0};
    camera.width = camera.height = 1;
    camera.vfov_deg = .01f;
    RenderOptions opts{.spp=32,.max_bounces=0,.denoise=false,.render_nir=true};
    auto metal = material(scene,"brushed",MaterialClass::Conductor,Vec3(.7f),.7f,.44f);
    auto panel_mat = scene.materials.get(metal);
    panel_mat.anisotropy = .84f;
    scene.materials.set_material(panel_mat);
    scene.terrain = panel({-1,-1,0},{2,0,0},{0,2,0},metal,1);
    auto along = render_scene(scene,camera,opts);
    scene.terrain.tangents.assign(4,{0,1,0});
    auto across = render_scene(scene,camera,opts);
    require(along.beauty_hdr[0].x > 4*across.beauty_hdr[0].x && along.nir_850[0] > 4*across.nir_850[0],
            "Brushed highlight follows surface tangent in both visible and NIR bands");
    panel_mat.anisotropy = -.84f;
    scene.materials.set_material(panel_mat);
    auto reversed = render_scene(scene,camera,opts);
    require(std::abs(reversed.beauty_hdr[0].x/along.beauty_hdr[0].x-1)<.005f,
            "Negative anisotropy exchanges the two roughness axes");

    auto leaf = material(scene,"blade",MaterialClass::ThinFoliage,Vec3(.12f),.46f,.6f,Vec3(.21f),.33f);
    auto blade = scene.materials.get(leaf);
    blade.subsurface = 1;
    scene.materials.set_material(blade);
    scene.terrain = panel({0,-2,-2},{0,4,0},{0,0,4},leaf,3);
    camera.up = {0,0,1};
    scene.sky.sun_azimuth_deg = 135;
    camera.position = {1,-1,0};
    auto forward = render_scene(scene,camera,opts);
    camera.position = {1,1,0};
    auto off_axis = render_scene(scene,camera,opts);
    require(forward.beauty_hdr[0].y > 1.25f*off_axis.beauty_hdr[0].y &&
            forward.nir_850[0] > 1.25f*off_axis.nir_850[0] && off_axis.nir_850[0] > 0,
            "Backlit leaf redistributes its transmitted flux toward forward scattering");
}

void check_orbital_atmosphere() {
    RenderScene scene;
    auto grey = material(scene,"grey",MaterialClass::OpaqueDielectric,Vec3(0.3f),0.3f,0.8f);
    scene.sky.sun_elevation_deg = 50;
    scene.sky.turbidity = 2.6f;
    scene.sky.sky_intensity = 0;
    scene.sky.haze_density = 100;
    CameraSpec c;
    c.width = c.height = 1;
    c.orthographic = true;
    c.gsd_meters = 0.3f;
    RenderOptions opts{.spp=16,.max_bounces=0,.denoise=false,.render_nir=true};
    auto observe = [&](double altitude, double slope=0) {
        c.sensor_altitude_m = altitude;
        c.position = c.look_at+Vec3d{slope,0,1}*std::max(1.0,altitude-c.look_at.z);
        return render_scene(scene,c,opts);
    };
    for (float h : {0.f,1600.f}) {
        scene.terrain = panel({-1,-1,h},{2,0,0},{0,2,0},grey,1);
        c.look_at = {0,0,h};
        auto clear = observe(h+0.001);
        for (double sensor : {h+1000.0,617000.0}) {
            auto r = observe(sensor);
            // At nadir the spherical columns reduce to exact exponential integrals.
            auto column = [&](double scale) {
                return scale*(std::exp(-h/scale)-std::exp(-std::min(sensor,80000.0)/scale));
            };
            auto expected = [&](double rayleigh, double mie) {
                return std::exp(-rayleigh*column(8000)-mie*1.6e-5*(scene.sky.turbidity-1)*column(1200));
            };
            Vec3 trans = r.beauty_hdr[0]/clear.beauty_hdr[0];
            require(std::abs(trans.x-expected(5.8e-6,1))<0.001 &&
                    std::abs(trans.y-expected(13.5e-6,1.12))<0.001 &&
                    std::abs(trans.z-expected(33.1e-6,1.26))<0.001 &&
                    std::abs(r.nir_850[0]/clear.nir_850[0]-expected(1.8e-6,0.75))<0.001,
                    "integrated orbital optical depth");
        }
        auto oblique = observe(617000,1);
        auto local = observe(h+0.001,1);
        require(oblique.beauty_hdr[0].z/local.beauty_hdr[0].z <
                observe(617000).beauty_hdr[0].z/clear.beauty_hdr[0].z-0.05f,"slant column");
    }
    scene.sky.sky_intensity = 1;
    scene.sky.sun_intensity = 0;
    auto shadow = observe(617000);
    Vec3 path = shadow.beauty_hdr[0];
    require(path.z>path.y && path.y>path.x && path.x>shadow.nir_850[0] && shadow.nir_850[0]>0,
            "blue shadow lift and NIR separation");
    scene.sky.haze_density = 0;
    require(length(path-observe(80000).beauty_hdr[0])<1e-6f,"vacuum or flat haze applied above atmosphere");

    // At 45 degrees a metre of water displaces this ray by 0.63 m under
    // the surface. The narrow submerged strip is outside the pinhole ray.
    RenderScene pool;
    auto bed = material(pool,"bed",MaterialClass::OpaqueDielectric,Vec3(.5f),.5f,.9f);
    auto water = material(pool,"water",MaterialClass::Water,{},0,0,Vec3(.9f),.02f);
    pool.terrain = panel({-.76f,-2,-1},{.26f,0,0},{0,4,0},bed,1);
    AssetGeometry surface;
    surface.meshes.push_back(panel({-3,-3,0},{6,0,0},{0,6,0},water,4));
    pool.assets.push_back({&surface,{}});
    pool.sky.haze_density = pool.sky.sky_intensity = 0;
    pool.sky.sun_elevation_deg = 62;
    c.position = {2,0,2};
    c.look_at = {};
    c.sensor_altitude_m = 0;
    c.gsd_meters = .01f;
    opts.max_bounces = 1;
    opts.spp = 128;
    auto wet = render_scene(pool,c,opts);
    require(wet.part_id[0]==4 && wet.beauty_hdr[0].x>.04f && wet.nir_850[0]<wet.beauty_hdr[0].x*.01f,
            "refracted view and direct sun through absorbing water");
}

void check_spectral_atmosphere() {
    using render::Sky;
    using render::Light;
    SunSkySpec spec;
    spec.sun_elevation_deg = 40;
    auto& p = spec.atmosphere;
    p = AtmosphereSpec{};
    p.pbl_aod_550 = p.tropo_aod_550 = p.strato_aod_550 = 0;
    p.pwv_g_cm2 = p.ozone_du = 0;
    auto vertical = [&] { return Sky(spec,{},{}).transmittance(0,1); };
    Spectrum12 sea = vertical();
    auto tau = [&](int band) { return -std::log(sea.v[band]); };
    // Interpolate in log wavelength because 550 nm lies between samples.
    float alpha = std::log(tau(3)/tau(4))/std::log(560.f/520);
    float green = tau(4)*std::pow(560.f/550,alpha);
    require(green>0.095f && green<0.100f && tau(1)>2.2f*green &&
            tau(10)>0.015f && tau(10)<0.022f,"Rayleigh spectrum");
    p.site_elevation_m = 2000;
    auto high = vertical();
    for (int b=0; b<Spectrum12::kBands; ++b)
        require(std::abs(-std::log(high.v[b])/tau(b)-0.785f)<0.002f,"standard atmosphere pressure ratio");
    CameraSpec survey;
    survey.position = {0,0,4500};
    survey.look_at = {};
    survey.sensor_altitude_m = 6500;
    spec.atmosphere.pbl_aod_550 = .2f;
    Light site_path, site_weight(1), absolute_path, absolute_weight(1);
    Sky(spec,survey,{}).sensor_segment({},{0,0,-1},site_path,site_weight);
    survey.position.z += 2000;
    survey.look_at.z += 2000;
    p.datum_z_m = 2000;
    Sky(spec,survey,{},survey.look_at).sensor_segment({},{0,0,-1},absolute_path,absolute_weight);
    require(length(site_path.rgb-absolute_path.rgb)<1e-6f && std::abs(site_weight.nir-absolute_weight.nir)<1e-6f,
            "absolute and site-relative DEMs must see the same atmosphere");
    p.datum_z_m = p.pbl_aod_550 = 0;
    p.site_elevation_m = 0;
    p.ozone_du = 300;
    auto ozone = vertical();
    require(ozone.v[5]/sea.v[5]<0.965f && ozone.v[5]/sea.v[5]>0.955f &&
            ozone.v[1]/sea.v[1]>0.997f,"Chappuis absorption");
    p.pwv_g_cm2 = 4.5f;
    auto wet = vertical();
    require(wet.v[11]/ozone.v[11]<0.7f && wet.v[10]/ozone.v[10]<0.94f &&
            wet.v[9]<ozone.v[9] && wet.v[8]<ozone.v[8] &&
            std::abs(wet.v[4]-ozone.v[4])<1e-5f,"precipitable water bands");

    p = make_atmosphere_preset(AtmospherePreset::WildfireSmoke);
    CameraSpec camera;
    camera.orthographic = true;
    camera.sensor_altitude_m = 617000;
    camera.position = {0,0,617000};
    camera.look_at = {};
    Sky smoke(spec,camera,{});
    auto smoky = smoke.transmittance(0,1);
    p.lofted_aod_550 = p.pbl_aod_550 = 0;
    auto clean = vertical();
    float blue = -std::log(smoky.v[1]/clean.v[1]), nir = -std::log(smoky.v[10]/clean.v[10]);
    require(blue>1.65f && blue>3.3f*nir && nir<0.51f,"fine smoke spectral penetration");
    auto solar = smoke.direct({},smoke.sun)/smoke.source;
    auto expected = smoke.transmittance(0,smoke.sun.z);
    require(length(solar.rgb-expected.to_linear_srgb())<1e-5f &&
            std::abs(solar.nir-expected.nir_850nm())<1e-6f,"projection before solar attenuation");
    Light path, weight(1), local_path, local_weight(1);
    smoke.sensor_segment({},{0,0,-1},path,weight);
    smoke.segment({0,0,617000},{},{0,0,-1},local_path,local_weight);
    require(length(weight.rgb-smoky.to_linear_srgb())<1e-5f &&
            std::abs(weight.nir-smoky.nir_850nm())<1e-5f &&
            length(weight.rgb-local_weight.rgb)<1e-4f && length(path.rgb-local_path.rgb)<0.002f,
            "finite and orbital smoke columns disagree");

    p.lofted_aod_550 = 0.8f;
    p.lofted_thickness_m = 20;
    Sky thin(spec,camera,{});
    auto slab = thin.transmittance(0,1);
    require(std::abs(-std::log(slab.v[4]/clean.v[4])-0.8f*std::pow(560.f/550,-1.9f))<0.001f,
            "thin lofted layer lost its column density");

    p = make_atmosphere_preset(AtmospherePreset::SierraRural);
    p.surface_albedo = Spectrum12(0);
    Sky rural(spec,{},{});
    p.pbl_aod_550 = 0.48f;
    Sky hazy(spec,{},{});
    p.surface_albedo = Spectrum12(0.65f);
    Sky bright(spec,{},{});
    auto a = rural.multiple_scattering(0,0.6f), b = hazy.multiple_scattering(0,0.6f);
    auto c = bright.multiple_scattering(0,0.6f);
    require(b.v[4]>1.2f*a.v[4] && c.v[4]>1.5f*b.v[4] &&
            hazy.dome({},{0,0,1}).rgb.y>rural.dome({},{0,0,1}).rgb.y &&
            bright.dome({},{0,0,1}).rgb.y>hazy.dome({},{0,0,1}).rgb.y,"multiple scattering response");
    for (int i=0; i<100; ++i) {
        float z = i*150.f, mu = 0.1f+i*0.008f;
        auto m = bright.multiple_scattering(z,mu);
        auto nearby = bright.multiple_scattering(z+2,mu+0.001f);
        for (int band=0; band<Spectrum12::kBands; ++band)
            require(m.v[band]>0 && m.v[band]<0.5f && std::abs(m.v[band]-nearby.v[band])<0.002f,
                    "multiple scattering continuity or stability");
    }
}

void check_weather() {
    require(ensure_plugin("science"), "science plugin must load for cloud weather check");
    SunSkySpec spec;
    spec.sun_elevation_deg = 42;
    spec.atmosphere = make_atmosphere_preset(AtmospherePreset::PartlyCloudyCirrus);
    render::Sky cloudy(spec,{},{});
    float darkest = 1e6f, lightest = 0;
    bool dir_varies = false;
    Vec3 alt_dir = normalize(Vec3{-cloudy.sun.x, -cloudy.sun.y, cloudy.sun.z});
    for (int i=0; i<512; ++i) {
        Vec3 p{i*25.f,0,0};
        float direct = cloudy.direct(p,cloudy.sun).rgb.y;
        float other = cloudy.direct(p,alt_dir).rgb.y;
        if (std::abs(direct - other) > 0.05f * std::max(direct, other)) dir_varies = true;
        darkest = std::min(darkest,direct);
        lightest = std::max(lightest,direct);
    }
    auto fill = cloudy.dome({},normalize(Vec3{0,1,0.5f})).rgb;
    require(darkest < lightest * 0.85f && lightest > 1.f && fill.y > 0.03f,
            "broken cloud shadows and skylight via science plugin");
    require(dir_varies, "cloud_direct must depend on ray direction, not ignore dir");

    // Verify volumetric density-gradient guide normals and orbital 617 km cloud visibility & white balance.
    bool non_flat_normal = false;
    for (int i=0; i<64; ++i) {
        Vec3 d = normalize(Vec3{-0.7f + 1.4f * (i / 63.f), 0.2f, 0.7f});
        auto g = cloudy.cloud_guide({}, d, INFINITY);
        if (g.opacity > 0.1f && std::max(std::abs(g.normal.x), std::abs(g.normal.y)) > 0.03f)
            non_flat_normal = true;
    }
    require(non_flat_normal, "cloud_guide must compute non-flat 3D density-gradient normals");

    SunSkySpec overcast = spec;
    overcast.atmosphere.cumulus_coverage = 0.96f;
    overcast.atmosphere.cumulus_od = 38.f;
    overcast.atmosphere.cumulus_altitude_m = 1200.f;
    overcast.atmosphere.cumulus_thickness_m = 600.f;
    CameraSpec sat_cam;
    sat_cam.orthographic = true;
    sat_cam.sensor_altitude_m = 617000.0;
    sat_cam.position = {0, 0, 617000.0};
    sat_cam.look_at = {};
    render::Sky orb_clouds(overcast, sat_cam, {});
    render::Light sat_path, sat_weight;
    Rng cloud_rng(12345);
    for (int s = 0; s < 16; ++s) {
        render::Light p, w(1);
        orb_clouds.sensor_segment({}, {0, 0, -1}, p, w, &cloud_rng);
        sat_path += p * (1.f / 16.f);
        sat_weight += w * (1.f / 16.f);
    }
    float cmin = std::min({sat_path.rgb.x, sat_path.rgb.y, sat_path.rgb.z});
    float cmax = std::max({sat_path.rgb.x, sat_path.rgb.y, sat_path.rgb.z});
    require(sat_weight.rgb.y < 0.25f && sat_path.rgb.y > 0.35f && cmin > 0.75f * cmax,
            "orbital 617 km overcast cloud top must be visible, bright, and spectrally neutral");

    spec.atmosphere = make_atmosphere_preset(AtmospherePreset::MorningValleyFog);
    spec.haze_density = 100;
    render::Sky fog(spec,{},{});
    auto through = [&](float z) {
        render::Light path, weight(1);
        fog.segment({0,0,z},{200,0,z},{1,0,0},path,weight);
        require(path.rgb.y>0 && path.nir>0,"missing fog or aerosol in-scattering");
        return weight.rgb.y;
    };
    require(through(1)<0.3f && through(15)>0.97f,"mist must pool below the inversion");

    RenderScene scene;
    scene.terrain = panel({-5,-5,0},{10,0,0},{0,10,0},0,1);
    scene.sky.atmosphere = make_atmosphere_preset(AtmospherePreset::ValleyInversion);
    scene.sky.sun_intensity = 0;
    CameraSpec camera;
    camera.width = camera.height = 1;
    camera.orthographic = true;
    camera.gsd_meters = 0.3f;
    camera.position = {0,0,500};
    camera.look_at = {};
    RenderOptions opts{.spp=1,.max_bounces=0,.denoise=false,.render_nir=true};
    auto ground = render_scene(scene,camera,opts);
    camera.sensor_altitude_m = 500+scene.sky.atmosphere.site_elevation_m;
    auto aerial = render_scene(scene,camera,opts);
    require(ground.beauty_hdr[0].y>0.005f && length(ground.beauty_hdr[0]-aerial.beauty_hdr[0])<0.001f &&
            std::abs(ground.nir_850[0]-aerial.nir_850[0])<0.0005f,"physical camera column or datum");
}

void check_adjacency() {
    RenderScene scene;
    scene.sky.atmosphere = make_atmosphere_preset(AtmospherePreset::ValleyInversion);
    scene.sky.atmosphere.adjacency_radius_m = 4;
    scene.terrain = panel({-100,-10,0},{200,0,0},{0,20,0},0,1);
    CameraSpec c;
    c.width = 256;
    c.height = 1;
    c.position = {0,0,617000};
    c.look_at = {};
    c.up = {0,1,0};
    c.orthographic = true;
    c.sensor_altitude_m = 617000;
    c.gsd_meters = 0.3f;
    auto image = render_scene(scene,c,{.spp=1,.max_bounces=0,.denoise=false,.render_nir=true});
    require(image.adjacency_rgb.z>image.adjacency_nir && image.adjacency_nir>0 &&
            std::abs(image.adjacency_sigma_pixels-4/0.3f)<0.01f,"upward diffuse fraction or ground scale");
    image.rgb_to_reflectance = Vec3(1);
    image.nir_to_reflectance = 1;
    for (int x=0; x<c.width; ++x) {
        float level = x<128 ? 0.6f : 0.02f;
        image.denoised_hdr[x] = Vec3(level);
        image.nir_850[x] = level;
    }
    SatelliteSensorSpec sensor{.mtf_nyquist=1,.pansharpen_ratio=1,.snr_ref=0,.bit_depth=0};
    auto out = apply_satellite_sensor(image,sensor);
    require(out.rgb[128].z>0.06f && out.rgb[128].z>out.nir_850[128] &&
            std::abs(out.rgb[127].z+out.rgb[128].z-0.62f)<1e-5f &&
            std::abs(out.rgb.back().z-0.02f)<1e-5f,"adjacency contrast, conservation or support");
    image.adjacency_rgb = {};
    image.adjacency_nir = 0;
    require(apply_satellite_sensor(image,sensor).rgb[128].z==0.02f,"disabled adjacency");
}

void check_satellite_sensor() {
    RenderResult raw;
    int w = raw.width = 256, h = raw.height = 128;
    raw.denoised_hdr.resize(w*h);
    raw.nir_850.resize(w*h);
    // Alternating columns change pan brightness. Alternating rows are isoluminant in pan.
    for (int y=0; y<h; ++y) for (int x=0; x<w; ++x) {
        float level = x%2 ? 0.2f : 0.4f;
        float chroma = y%2 ? 0.1f : -0.1f;
        raw.denoised_hdr[y*w+x] = {level+chroma,level,level-chroma};
        raw.nir_850[y*w+x] = level;
    }
    SatelliteSensorSpec spec{.pansharpen_ratio=1,.snr_ref=0,.bit_depth=0};
    auto pan = apply_satellite_sensor(raw,spec);
    int k = 64*w+128;
    require(std::abs((pan.rgb[k].y-pan.rgb[k+1].y)/0.2f-spec.mtf_nyquist)<1e-4f,"sampled pan MTF");
    raw.pixel_integrated = true;
    auto integrated = apply_satellite_sensor(raw,spec);
    float contrast = (integrated.rgb[k].y-integrated.rgb[k+1].y)/.2f;
    require(std::abs(contrast*(2/kPi)-spec.mtf_nyquist)<1e-4f,"pixel footprint counted once");
    auto measured = spec;
    measured.profile = SensorProfile::Naip;
    measured.set_line_spread({.70f,.15f,0,0,0});
    auto response = apply_satellite_sensor(raw,measured);
    require(std::abs(response.rgb[k].y-.34f)<1e-5f && std::abs(response.nir_850[k+1]-.26f)<1e-5f,
            "line spread should conserve the mean and transmit 40% of Nyquist contrast");
    bool invalid = false;
    try { measured.set_line_spread({1,.15f,0,0,0}); } catch (const std::invalid_argument&) { invalid = true; }
    require(invalid,"line spread cannot create energy");
    raw.pixel_integrated = false;
    spec.pansharpen_ratio = 4;
    auto fused = apply_satellite_sensor(raw,spec);
    require(std::abs(fused.rgb[k].x-fused.rgb[k].z)<0.001f &&
            std::abs(fused.rgb[k].y-pan.rgb[k].y)<0.0001f &&
            std::abs(fused.nir_850[k]-pan.nir_850[k])<0.0001f,"pan detail or multispectral low pass");

    raw.path_rgb = {0.02f,0.04f,0.1f};
    for (auto& pixel : raw.denoised_hdr) pixel += raw.path_rgb;
    auto hazy = apply_satellite_sensor(raw,spec);
    for (int i : {k,k+1})
        require(length(hazy.rgb[i]-fused.rgb[i]-raw.path_rgb)<1e-5f,"pan detail imprinted on airlight");
    raw.path_rgb = {};
    raw.denoised_hdr.assign(w*h,Vec3(0.3f));
    raw.nir_850.assign(w*h,0.3f);
    spec = {};
    auto noisy = apply_satellite_sensor(raw,spec);
    require(noisy.nir_850==apply_satellite_sensor(raw,spec).nir_850,"unstable detector noise");
    double variance = 0;
    for (float v : noisy.nir_850) {
        require(std::abs(v*2047-std::round(v*2047))<0.0001f,"11-bit quantization");
        variance += (v-0.3)*(v-0.3);
    }
    require(std::abs(0.3/std::sqrt(variance/(w*h))-spec.snr_ref)<4,"reference SNR");
    raw.denoised_hdr.assign(w*h,{});
    raw.nir_850.assign(w*h,0);
    spec.bit_depth = 0;
    auto dark = apply_satellite_sensor(raw,spec);
    double power = 0;
    for (float v : dark.nir_850) power += v*v;
    require(power>0 && power<variance*0.01,"detector read noise or shadow instability");

    std::filesystem::create_directories("render_test");
    // The median of this frame lies a fifth of the way from its modelled path
    // to its brightest pixel. The adjustment displays it at 0.34.
    SatelliteImage ramp{3,1,{}, {0.4f,0.5f,0.6f}};
    for (float v : {0.f,0.1f,0.5f}) ramp.rgb.push_back(Vec3{0.125f,0.25f,0.375f}+Vec3(v));
    ramp.path_reflectance = {0.125f,0.25f,0.375f,0.4f};
    ramp.sensor.atcor_strength = 1;
    ramp.sensor.white_percentile = 100;
    require(save_satellite_rgb_png("render_test/stretch.png",ramp) &&
            save_satellite_cir_png("render_test/satellite_cir.png",ramp) &&
            save_ndvi_png("render_test/ndvi.png",ramp),"satellite PNG output");
    ramp.sensor.dra = false;
    ramp.rgb = {Vec3(0),Vec3(std::pow((0.34f+0.055f)/1.055f,2.4f)),Vec3(1)};
    require(save_satellite_rgb_png("render_test/reference.png",ramp),"linear display output");
    std::ifstream a("render_test/stretch.png",std::ios::binary), b("render_test/reference.png",std::ios::binary);
    using Bytes = std::istreambuf_iterator<char>;
    require(a && b && std::equal(Bytes(a),Bytes(),Bytes(b),Bytes()),"modelled path subtraction and display stretch");
    // A smoke-veiled tile whose darkest pixel sits well above path_reflectance
    // must keep its veil rather than subtracting the smoke as haze.
    SatelliteImage veiled{3,1,{},{0.3f,0.4f,0.5f}};
    veiled.path_reflectance = {0.02f,0.03f,0.06f,0.01f};
    for (float v : {0.20f,0.30f,0.50f}) veiled.rgb.push_back(veiled.path_reflectance.xyz()+Vec3(v));
    veiled.sensor.atcor_strength = 1;
    veiled.sensor.white_percentile = 100;
    require(save_satellite_rgb_png("render_test/veiled.png",veiled),"veiled satellite PNG");
    SatelliteImage crushed = veiled;
    crushed.path_reflectance = {0.22f,0.23f,0.26f,0.01f};
    require(save_satellite_rgb_png("render_test/crushed.png",crushed),"crushed satellite PNG");
    std::ifstream va("render_test/veiled.png",std::ios::binary), vb("render_test/crushed.png",std::ios::binary);
    require(va && vb && !std::equal(Bytes(va),Bytes(),Bytes(vb),Bytes()),"smoke veil preserved by physical path subtraction");
    // The graded looks show the surface, whatever the haze over it.
    for (auto profile : {ColorProfile::Maxar, ColorProfile::MaxarPan}) {
        veiled.sensor.color_profile = profile;
        SatelliteImage clear = veiled;
        for (auto& pixel : clear.rgb) pixel += veiled.path_reflectance.xyz()*-1;
        for (float& nir : clear.nir_850) nir -= veiled.path_reflectance.w;
        clear.path_reflectance = {};
        require(save_satellite_rgb_png("render_test/graded.png",veiled) &&
                save_satellite_rgb_png("render_test/clear.png",clear),"graded satellite PNG");
        std::ifstream ga("render_test/graded.png",std::ios::binary), gb("render_test/clear.png",std::ios::binary),
            natural("render_test/veiled.png",std::ios::binary);
        std::string graded{Bytes(ga),Bytes()};
        require(graded==std::string{Bytes(gb),Bytes()} && graded!=std::string{Bytes(natural),Bytes()},
                "color profile haze correction");
    }
}

bool require_gpu() {
    const char* v = std::getenv("SIERRA_REQUIRE_GPU");
    return v && (std::string_view(v) == "1" || std::string_view(v) == "true" || std::string_view(v) == "TRUE");
}

// A single patch of burning brush upwind of the middle of a flat field.
void check_smoke() {
    require(ensure_plugin("science"), "science plugin must load for smoke check");
    const auto* plug = active_plugin();
    if (!plug || !plug->smoke_available || !plug->smoke_available()) {
        require(!require_gpu(), "SIERRA_REQUIRE_GPU=1 set, but no Vulkan 1.3 compute device is available");
        std::cout << "Skipping GPU smoke check (no Vulkan 1.3 compute device; set SIERRA_REQUIRE_GPU=1 to require)\n";
        return;
    }
    RenderScene clear;
    clear.terrain = panel({-64,-64,0},{128,0,0},{0,128,0},0,1);
    clear.sky.sun_elevation_deg = 30;
    clear.sky.sun_azimuth_deg = 270; // South, counterclockwise from east
    clear.sky.atmosphere = make_atmosphere_preset(AtmospherePreset::SierraRural);

    SmokeSite site;
    site.view_min = site.min_xy = {-64,-64};
    site.view_max = {64,64};
    site.spacing = {8,8};
    site.cols = site.rows = 16;
    site.ground_m.assign(256,0);
    site.building_m.assign(256,0);
    site.canopy_m.assign(256,0);
    SmokeFire fire{.min_xy=site.min_xy,.spacing=site.spacing,.cols=16,.rows=16,.interval_s=60};
    auto release = smoke_release(FuelClass::Brush,.02f,.01f,.1f);
    release.cell = 8*16+2;
    release.depth_m = 4;
    fire.records = {{release}};
    auto simulate = [&] {
        std::shared_ptr<SmokePlume> plume = active_plugin()->create_smoke(site,{.wind_mps={6,0},.spacing_m=4});
        plume->advance(fire,40);
        return plume;
    };
    RenderScene smoky = clear;
    smoky.volumes.smoke = simulate();
    require(smoky.volumes.smoke->column({10,4}).optical_depth > 0.1f &&
            smoky.volumes.smoke->column({-60,4}).optical_depth < 0.01f,"smoke drifts downwind");

    CameraSpec cam;
    cam.width = cam.height = 64;
    cam.orthographic = true;
    cam.gsd_meters = 2;
    cam.position = {0,0,700};
    cam.look_at = {};
    cam.up = {0,1,0};
    RenderOptions opts{.spp=4,.max_bounces=2,.denoise=false,.render_nir=true};
    auto before = render_scene(clear,cam,opts), after = render_scene(smoky,cam,opts);
    require(before.smoke_optical_depth.empty() && after.smoke_optical_depth.size()==64*64,
            "smoke optical depth only with a plume");
    // The shadow falls north of the plume.
    float thickest = 0, darkest = 1;
    for (int i=0; i<64*64; ++i) {
        thickest = std::max(thickest,after.smoke_optical_depth[i]);
        if (after.smoke_optical_depth[i] < 0.02f)
            darkest = std::min(darkest,luminance(after.beauty_hdr[i])/luminance(before.beauty_hdr[i]));
    }
    std::cout << "Smoke optical depth up to " << thickest << ", darkest shadow " << darkest << '\n';
    require(thickest > 0.5f && darkest < 0.85f,"smoke veils the ground and shades the field beside it");
    smoky.volumes.smoke = simulate();
    auto again = render_scene(smoky,cam,opts);
    require(std::equal(again.beauty_hdr.begin(),again.beauty_hdr.end(),after.beauty_hdr.begin(),
                       [](Vec3 a, Vec3 b) { return length(a-b)==0; }),"smoke repeats for a seed");
}

void exposure() {
    // Forest, meadow and sand with the reflectance of each, a tenth of the frame in sky
    auto frame = [](float reflectance, float sun) {
        std::vector<Vec3> hdr;
        for (int i=0; i<4000; ++i) hdr.push_back(Vec3(i%10 ? sun*reflectance*std::exp2(((i*37)%200)/50.f-2) : sun*.9f));
        return hdr;
    };
    auto shown = [](std::vector<Vec3> hdr, float ev) {
        std::nth_element(hdr.begin(),hdr.begin()+hdr.size()/2,hdr.end(),[](Vec3 a, Vec3 b) { return a.x<b.x; });
        return hdr[hdr.size()/2].x*std::exp2(ev);
    };
    float forest = shown(frame(.02f,1),metered_exposure(frame(.02f,1),1));
    float meadow = shown(frame(.10f,1),metered_exposure(frame(.10f,1),1));
    float sand = shown(frame(.35f,1),metered_exposure(frame(.35f,1),1));
    require(.089f<forest && forest<meadow && meadow<sand && sand<.29f,"Metering keeps dark land darker than bright land");
    float dim = metered_exposure(frame(.10f,.1f),.1f)-metered_exposure(frame(.10f,1),1);
    require(std::abs(dim-std::log2(10.f))<1e-3f,"Metering follows the light");
}

} // namespace

int main() try {
    exposure();
    check_smoke();
    check_shared_assets();
    check_orbital_projection();
    check_directional_materials();
    check_orbital_atmosphere();
    check_satellite_sensor();
    check_spectral_atmosphere();
    check_weather();
    check_adjacency();
    check_sky();
    check_placement();
    RenderScene scene;
    AssetGeometry asset;
    garden(scene,asset);
    CameraSpec camera;
    camera.position = {2.95,-8.6,2.32};
    camera.look_at = {0,0,0.93};
    camera.vfov_deg = 25;
    int w = camera.width = 640, h = camera.height = 360;
    RenderOptions options;
    options.spp = 32;
    options.render_nir = options.render_aovs = true;
    auto r = render_scene(scene,camera,options);
    size_t count = size_t(w)*h;
    require(r.beauty_hdr.size()==count && r.denoised_hdr.size()==count && r.albedo.size()==count &&
            r.normal.size()==count && r.depth.size()==count && r.part_id.size()==count &&
            r.nir_850.size()==count && r.total_rays>count*options.spp,"missing channels or rays");
    size_t coverage[9]{};
    double green = 0, infrared = 0, change = 0;
    for (size_t i=0; i<count; ++i) {
        auto id = r.part_id[i];
        require(id<9 && std::isfinite(r.nir_850[i]) && std::isfinite(length(r.beauty_hdr[i])) &&
                std::isfinite(length(r.denoised_hdr[i])) && std::isfinite(r.depth[i]),"invalid pixel");
        ++coverage[id];
        change += length(r.beauty_hdr[i]-r.denoised_hdr[i]);
        if (id==8) {
            green += r.beauty_hdr[i].y;
            infrared += r.nir_850[i];
        }
    }
    for (auto pixels : coverage) require(pixels>50,"missing geometry or sky");
    require(change>1 && r.denoise_ms>0,"denoiser produced no change");
    require(green>0 && infrared>green,"foliage NIR contrast");
    std::filesystem::create_directories("render_test");
    require(save_beauty_png("render_test/beauty.png",r.denoised_hdr,w,h) &&
            save_beauty_png("render_test/raw.png",r.beauty_hdr,w,h) &&
            save_nir_falsecolor_png("render_test/cir.png",r.denoised_hdr,r.nir_850,w,h) &&
            save_normal_png("render_test/normal.png",r.normal,w,h) &&
            save_depth_png("render_test/depth.png",r.depth,w,h,16) &&
            save_part_id_png("render_test/parts.png",r.part_id,w,h),"image output");
    std::cout << r.total_rays << " rays in " << r.trace_ms << " ms, OIDN " << r.denoise_ms << " ms\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
