#include "plume.hpp"

#include "sierra/rng.hpp"
#include "spirv.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace sierra::smoke {
namespace {

// Red, green, blue and 850 nm, as the renderer's bands.
constexpr Vec4 wavelengths{.612f,.549f,.465f,.85f};
// Organic aerosol of young smoke by Mie theory: lognormal with a median
// diameter of .13 um and a spread of 1.65, density 1.3 g/cm3, refractive index
// 1.53 + .025 (387 nm / wavelength)^4 i. The absorption is that of brown carbon
// in fresh plumes of western US wildfires (Tirpitz et al. 2026).
constexpr Vec4 organic{3.49f,4.4f,6.03f,1.55f}, organic_albedo{.975f,.964f,.937f,.991f}, organic_g{.564f,.589f,.624f,.473f};
// Soot aggregates: 7.5 m2/g of absorption at 550 nm, inverse to wavelength.
constexpr Vec4 black{9.1f,10.4f,12.5f,6.1f}, black_albedo{.27f,.28f,.29f,.2f}, black_g{.55f,.58f,.62f,.42f};
constexpr float window_organic = .08f, window_black = .4f;

struct Scene {
    Vec4 sun, sunlight, flame, flame_rise;
    Vec4 organic, organic_albedo, organic_g, black, black_albedo, black_g, window;
    Vec4 blocks;
    std::array<int,4> block_count;
    std::array<Vec4,4> low, high;
    Vec4 field;
    std::array<int,4> field_size;
    Vec4 shade;
    std::array<int,4> shade_size, sky_size;
    Vec4 far;
};

// Radiance of a black body in units where sunlight above the atmosphere has
// the given irradiance.
Vec4 incandescence(float kelvin, Vec4 solar) {
    constexpr float sun_w_m2_nm[] = {1.72f,1.86f,2.02f,.96f};
    auto band = [&](float um, float sun, float unit) {
        double planck = 1.191e8/std::pow(double(um),5)/std::expm1(14387.8/(um*kelvin)); // W/m2/sr/um
        return float(planck*1e-3/sun*unit);
    };
    return {band(wavelengths.x,sun_w_m2_nm[0],solar.x),band(wavelengths.y,sun_w_m2_nm[1],solar.y),
            band(wavelengths.z,sun_w_m2_nm[2],solar.z),band(wavelengths.w,sun_w_m2_nm[3],solar.w)};
}

class Plume final : public SmokePlume {
    Solver solver;
    std::vector<Columns> columns;
    Pipeline bake, blocks, shade_volume, shade_plane, view, under;
    struct Baked { Image smoke, shade; };
    std::vector<Baked> baked;
    Image block_map, sky_map, albedo_map, relief_map, sunlit_map, none;
    Buffer scene;
    Scene constants{};
    Vec3d anchor{};
    bool lit = false;

    Vec3 turn(Vec3 d) const {
        return {d.x*solver.frame.ex.x+d.y*solver.frame.ex.y,d.x*solver.frame.ey.x+d.y*solver.frame.ey.y,d.z};
    }
    Vec3 local(Vec3 p) const {
        Vec2 q = solver.frame.local({float(p.x+anchor.x),float(p.y+anchor.y)});
        return {q.x,q.y,float(p.z+anchor.z-solver.frame.datum)};
    }
    Image& volume(size_t i) { return i<baked.size() ? baked[i].smoke : none; }
    Image& shade(size_t i) { return i<baked.size() ? baked[i].shade : none; }

public:
    Plume(const SmokeSite& site, const SmokeSpec& spec) : solver(Device::open(),site,spec) {
        auto& d = solver.device;
        bake = Pipeline(d,spirv::bake,"tib",68);
        blocks = Pipeline(d,spirv::blocks,"btttti",0);
        shade_volume = Pipeline(d,spirv::shade,"btttttib",4,{0});
        shade_plane = Pipeline(d,spirv::shade,"btttttib",4,{1});
        view = Pipeline(d,spirv::view,"bttttttttttttt""bb",28);
        under = Pipeline(d,spirv::under,"bttttttttttttt""b",12);
        none = Image(d,{1,1,1},VK_FORMAT_R16G16B16A16_SFLOAT);
        Commands c(d);
        c.clear(none);
        c.submit();
        scene = Buffer(d,sizeof(Scene));
    }

    void advance(const SmokeFire& fire, double time_s) override {
        // The volumes of the last image would otherwise compete for memory.
        baked.clear();
        lit = false;
        solver.advance(fire,time_s);
        columns.clear();
        for (auto& l : solver.levels) columns.push_back(solver.columns(l));
    }

    double time_s() const override { return solver.time(); }
    float spacing_m() const override { return solver.levels.empty() ? 0 : solver.levels.back().h; }

    AABB bounds() const override {
        AABB box;
        if (solver.levels.empty()) return box;
        const auto& base = solver.levels.front();
        for (int i=0; i<4; ++i) {
            Vec2 w = solver.frame.world({i&1 ? base.top().x : base.origin.x,i&2 ? base.top().y : base.origin.y});
            box.expand({w.x,w.y,solver.frame.datum+base.origin.z});
            box.expand({w.x,w.y,solver.frame.datum+base.top().z});
        }
        return box;
    }

    SmokeColumn column(Vec2 xy) const override {
        Vec2 q = solver.frame.local(xy);
        for (size_t k=columns.size(); k-->0;) {
            const auto& l = solver.levels[k];
            float x = (q.x-l.origin.x)/l.h-.5f, y = (q.y-l.origin.y)/l.h-.5f;
            if (x<0 || y<0 || x>=l.n[0]-1 || y>=l.n[1]-1) continue;
            int i = int(x), j = int(y);
            float u = x-i, v = y-j, w[] = {(1-u)*(1-v),u*(1-v),(1-u)*v,u*v};
            SmokeColumn out;
            for (int c=0; c<4; ++c) {
                const auto& m = columns[k].cells[size_t(j+(c>>1))*l.n[0]+i+(c&1)];
                float depth = w[c]*(m.organic*organic.y+m.black*black.y);
                out.optical_depth += depth;
                out.height_m += depth*m.height;
                out.velocity += depth*m.velocity;
            }
            if (!(out.optical_depth>0)) return {};
            out.height_m = out.height_m/out.optical_depth+solver.frame.datum;
            Vec3 w3 = out.velocity/out.optical_depth;
            Vec2 flat = solver.frame.ex*w3.x+solver.frame.ey*w3.y;
            out.velocity = {flat.x,flat.y,w3.z};
            return out;
        }
        return {};
    }

    SmokeShade light(const SmokeLighting& in) override {
        if (solver.levels.empty()) throw std::logic_error("Advance the smoke before lighting it");
        auto& d = solver.device;
        anchor = in.anchor;
        auto& levels = solver.levels;
        auto& s = constants;
        s = {};
        Vec3 sun = turn(normalize(in.sun));
        bool day = sun.z>.01f && max_component({in.sunlight.x,in.sunlight.y,in.sunlight.z})>0;
        s.sun = {sun,day ? 1.f : 0.f};
        s.sunlight = in.sunlight;
        s.flame = incandescence(1450,in.solar);
        constexpr float rise = 14387.8f/1450;
        s.flame_rise = {rise/wavelengths.x,rise/wavelengths.y,rise/wavelengths.z,rise/wavelengths.w};
        s.organic = organic;
        s.organic_albedo = organic_albedo;
        s.organic_g = organic_g;
        s.black = black;
        s.black_albedo = black_albedo;
        s.black_g = black_g;
        s.window = {window_organic,window_black,float(std::fmod(solver.time(),1e4)),0};
        const auto& base = levels.front();
        float finest = levels.back().h, block = 8*finest;
        s.blocks = {base.origin,block};
        Vec3 size = base.top()-base.origin;
        s.block_count = {int(std::ceil(size.x/block)),int(std::ceil(size.y/block)),int(std::ceil(size.z/block)),
                         int(levels.size())};
        for (size_t i=0; i<levels.size(); ++i) {
            s.low[i] = {levels[i].origin,levels[i].h};
            s.high[i] = {levels[i].top(),0};
        }

        // The ground as light in the smoke sees it.
        float texel = std::max(2.f,std::max(size.x,size.y)/512);
        int nx = int(std::ceil(size.x/texel)), ny = int(std::ceil(size.y/texel));
        s.field = {base.origin.x,base.origin.y,0,texel};
        s.field_size = {nx,ny,0,0};
        std::vector<Vec4> albedo(size_t(nx)*ny), relief(albedo.size());
        parallel(ny,[&](int y) {
            for (int x=0; x<nx; ++x) {
                Vec4 colour{0,0,0,0};
                float z = 0, sunlit = 0;
                for (int k=0; k<4; ++k) {
                    Vec2 w = solver.frame.world({base.origin.x+(x+(k&1 ? .75f : .25f))*texel,
                                                 base.origin.y+(y+(k&2 ? .75f : .25f))*texel});
                    auto g = in.ground({float(w.x-anchor.x),float(w.y-anchor.y)});
                    colour = colour+g.albedo*.25f;
                    z += float(g.z+anchor.z-solver.frame.datum)*.25f;
                    sunlit += g.sunlit*.25f;
                }
                albedo[size_t(y)*nx+x] = colour;
                relief[size_t(y)*nx+x] = {z,sunlit,0,0};
            }
        });
        Vec4 mean{0,0,0,0};
        float highest = 0;
        for (size_t i=0; i<albedo.size(); ++i) {
            mean = mean+albedo[i];
            highest = std::max(highest,relief[i].x);
        }
        s.far = mean*(1.f/albedo.size());

        // Rays through the plane z = 0 for every point up to the highest ground.
        Vec2 slope = day ? Vec2{sun.x,sun.y}/sun.z : Vec2{};
        Vec2 lo{base.origin.x,base.origin.y}, hi{base.top().x,base.top().y}, shift = slope*-highest;
        lo = lo+Vec2{std::min(0.f,shift.x),std::min(0.f,shift.y)};
        hi = hi+Vec2{std::max(0.f,shift.x),std::max(0.f,shift.y)};
        float pitch = std::max({finest,(hi.x-lo.x)/4096,(hi.y-lo.y)/4096});
        int px = int(std::ceil((hi.x-lo.x)/pitch)), py = int(std::ceil((hi.y-lo.y)/pitch));
        s.shade = {lo.x,lo.y,0,pitch};
        s.shade_size = {px,py,0,0};
        int sx = std::max(2,int(std::lround(size.x/8))), sy = std::max(2,int(std::lround(size.y/8)));
        s.sky_size = {sx,sy,0,0};

        constexpr int dome = 64;
        std::vector<Vec4> sky(dome*dome);
        parallel(dome*dome,[&](int i) {
            int x = i%dome, y = i/dome;
            float u = 2*x/(dome-1.f)-1, v = 2*y/(dome-1.f)-1;
            Vec3 q{.5f*(u+v),.5f*(u-v),0};
            q.z = std::max(1e-3f,1-std::abs(q.x)-std::abs(q.y));
            q = normalize(q);
            Vec2 w = solver.frame.ex*q.x+solver.frame.ey*q.y;
            sky[i] = in.sky({w.x,w.y,q.z});
        });
        constexpr auto colour = VK_FORMAT_R32G32B32A32_SFLOAT;
        sky_map = Image(d,{dome,dome,0},colour);
        albedo_map = Image(d,{uint32_t(nx),uint32_t(ny),0},colour);
        relief_map = Image(d,{uint32_t(nx),uint32_t(ny),0},colour);
        upload(d,sky,sky_map);
        upload(d,albedo,albedo_map);
        upload(d,relief,relief_map);
        upload(d,std::vector{s},scene);

        if (baked.empty()) {
            solver.release_scratch();
            for (auto& l : levels) {
                std::array<uint32_t,3> n{uint32_t(l.n[0]),uint32_t(l.n[1]),uint32_t(l.n[2])};
                auto& b = baked.emplace_back();
                b.smoke = Image(d,n,VK_FORMAT_R16G16B16A16_SFLOAT);
                b.shade = Image(d,n,VK_FORMAT_R16G16_SFLOAT);
                struct { std::array<int,3> n; float h; Vec3 origin; float enthalpy; float rest[9]; } push{
                    l.n,l.h,l.origin,3.5f*101.3f*std::exp(-std::max(0.f,solver.frame.datum)/8400),{}};
                Commands c(d);
                c.run(bake,{l.gas,b.smoke,l.surface},push,groups(l.n,{8,8,4}));
                c.submit();
            }
        }
        std::array<int,3> nb{s.block_count[0],s.block_count[1],s.block_count[2]};
        block_map = Image(d,{uint32_t(nb[0]),uint32_t(nb[1]),uint32_t(nb[2])},VK_FORMAT_R32_SFLOAT);
        Buffer plane(d,size_t(px)*py*sizeof(Vec2)), host(d,plane.bytes,true);
        {
            Commands c(d);
            c.dispatch(blocks,{scene,volume(0),volume(1),volume(2),volume(3),block_map},nullptr,groups(nb,{4,4,4}));
            c.submit();
        }
        Commands c(d);
        int which = 0;
        if (day) {
            for (size_t i=0; i<levels.size(); ++i) {
                which = int(i);
                c.run(shade_volume,{scene,volume(0),volume(1),volume(2),volume(3),block_map,shade(i),plane},which,
                      groups(levels[i].n,{8,8,4}));
            }
            c.run(shade_plane,{scene,volume(0),volume(1),volume(2),volume(3),block_map,shade(0),plane},which,
                  groups({px,py,1},{8,8,4}));
        } else c.fill(plane,0);
        c.copy(plane,host,plane.bytes);
        c.submit();

        SmokeShade out;
        out.ex = solver.frame.ex;
        out.sun = normalize(in.sun);
        out.datum = float(solver.frame.datum-anchor.z);
        auto corner = [&](Vec2 q) {
            Vec2 w = solver.frame.world(q);
            return Vec2{float(w.x-anchor.x),float(w.y-anchor.y)};
        };
        out.min_xy = corner(lo);
        out.spacing = pitch;
        out.cols = px;
        out.rows = py;
        out.direct.resize(size_t(px)*py);
        auto* column = host.as<Vec2>();
        auto pass = [](float a, float b, Vec2 m) { return std::exp(-m.x*a-m.y*b); };
        for (size_t i=0; i<out.direct.size(); ++i)
            out.direct[i] = {pass(organic.x,black.x,column[i]),pass(organic.y,black.y,column[i]),
                             pass(organic.z,black.z,column[i]),pass(organic.w,black.w,column[i])};
        sunlit_map = Image(d,{uint32_t(px),uint32_t(py),0},colour);
        upload(d,out.direct,sunlit_map);

        Buffer sums(d,size_t(sx)*sy*2*sizeof(Vec4)), read(d,sums.bytes,true);
        struct { int pass; uint32_t seed; int walks; } push{0,uint32_t(in.seed),32};
        // 4 passes x 32 cosine-stratified walks = 128 walks per 8 m cell in 1 submit.
        constexpr int under_passes = 4, under_batch = 4;
        for (int b=0; b<under_passes; b+=under_batch) {
            Commands run(d);
            if (b==0) run.fill(sums,0);
            for (int p=0; p<under_batch && b+p<under_passes; ++p) {
                push.pass = b+p;
                run.run(under,{scene,volume(0),volume(1),volume(2),volume(3),block_map,shade(0),shade(1),shade(2),shade(3),
                               sky_map,albedo_map,relief_map,sunlit_map,sums},push,groups({sx,sy,1},{8,8,1}));
            }
            if (b+under_batch>=under_passes) run.copy(sums,read,sums.bytes);
            run.submit();
        }
        out.sky_min = corner({base.origin.x,base.origin.y});
        out.sky_spacing = size.x/sx;
        out.sky_cols = sx;
        out.sky_rows = sy;
        auto* pair = read.as<Vec4>();
        for (int i=0; i<sx*sy; ++i) {
            Vec4 a = pair[2*i], b = pair[2*i+1];
            auto ratio = [](float x, float y) { return y>0 ? x/y : 1.f; };
            out.diffuse.push_back({ratio(a.x,b.x),ratio(a.y,b.y),ratio(a.z,b.z),ratio(a.w,b.w)});
        }
        lit = true;
        return out;
    }

    SmokeImage draw(const SmokeView& in) override {
        if (!lit) throw std::logic_error("Light the smoke before drawing it");
        size_t count = size_t(in.width)*in.height;
        if (in.width<=0 || in.height<=0 || in.spp<=0 || in.corners.size()!=size_t(in.width+1)*(in.height+1) ||
            in.reach.size()!=4*count)
            throw std::invalid_argument("Invalid smoke view");
        auto& d = solver.device;
        Buffer rays(d,in.corners.size()*24+in.reach.size()*4), staging(d,rays.bytes,true);
        auto* r = staging.as<float>();
        for (const auto& c : in.corners) {
            Vec3 o = local(c.origin), e = turn(c.dir);
            for (float v : {o.x,o.y,o.z,e.x,e.y,e.z}) *r++ = v;
        }
        std::copy(in.reach.begin(),in.reach.end(),r);
        Buffer sums(d,count*3*sizeof(Vec4)), read(d,sums.bytes,true);
        {
            Commands c(d);
            c.copy(staging,rays,rays.bytes);
            c.fill(sums,0);
            c.submit();
        }
        struct { std::array<int,2> size, base; int pass; uint32_t seed; int walks; } push{
            {in.width,in.height},{0,0},0,uint32_t(in.seed),std::min(16,in.spp)};
        int passes = (in.spp+push.walks-1)/push.walks;
        // Batch 4 passes per submission while keeping each submit short enough
        // for the display driver watchdog.
        constexpr int tile = 1024, view_batch = 4;
        for (int p0=0; p0<passes; p0+=view_batch)
            for (push.base[1]=0; push.base[1]<in.height; push.base[1]+=tile)
                for (push.base[0]=0; push.base[0]<in.width; push.base[0]+=tile) {
                    Commands c(d);
                    for (int dp=0; dp<view_batch && p0+dp<passes; ++dp) {
                        push.pass = p0+dp;
                        c.run(view,{scene,volume(0),volume(1),volume(2),volume(3),block_map,shade(0),shade(1),shade(2),
                                    shade(3),sky_map,albedo_map,relief_map,sunlit_map,rays,sums},push,
                              groups({std::min(tile,in.width-push.base[0]),std::min(tile,in.height-push.base[1]),1},{8,8,1}));
                    }
                    c.submit();
                }
        Commands c(d);
        c.copy(sums,read,sums.bytes);
        c.submit();
        SmokeImage out;
        out.radiance.resize(count);
        out.transmittance.resize(count);
        out.optical_depth.resize(count);
        out.distance.resize(count);
        out.thermal.resize(count);
        float inv = 1.f/passes;
        auto* v = read.as<Vec4>();
        for (size_t i=0; i<count; ++i) {
            out.radiance[i] = v[3*i]*inv;
            out.transmittance[i] = v[3*i+1]*inv;
            Vec4 e = v[3*i+2]*inv;
            out.optical_depth[i] = e.x;
            out.thermal[i] = {e.z,e.w};
            out.distance[i] = e.x>0 ? e.y/e.x : 0;
        }
        return out;
    }
};

} // namespace

std::unique_ptr<SmokePlume> create_plume(const SmokeSite& site, const SmokeSpec& spec) {
    return std::make_unique<Plume>(site,spec);
}

} // namespace sierra::smoke
