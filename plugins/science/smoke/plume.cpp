#include "plume.hpp"

#include "sierra/rng.hpp"
#include "spirv.hpp"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>

namespace sierra::smoke {
namespace {

constexpr int ghost = 2;

// Solenoidal turbulence of unit variance in a periodic box of n cells. `energy`
// gives its spectrum up to the wavenumber `highest`, in radians per cell.
template<class Energy>
std::vector<Vec4> turbulence(Rng rng, int n, float highest, Energy energy) {
    struct Mode { int k[3]; Vec3 amplitude; float phase; };
    std::vector<Mode> modes;
    float lowest = kTwoPi/n, peak = 0;
    for (int i=0; i<256; ++i) peak = std::max(peak,energy(lerpf(lowest,highest,i/255.f)));
    while (modes.size()<600) {
        float k = lerpf(lowest,highest,rng.uniform());
        if (rng.uniform()*peak>energy(k)) continue;
        Vec3 d = rng.unit_sphere()*(k/lowest);
        Mode m{{int(std::round(d.x)),int(std::round(d.y)),int(std::round(d.z))},{},kTwoPi*rng.uniform()};
        Vec3 wave{float(m.k[0]),float(m.k[1]),float(m.k[2])};
        Vec3 across = cross(wave,rng.unit_sphere());
        if (length_sq(wave)<.5f || length_sq(across)<1e-6f) continue;
        m.amplitude = normalize(across);
        modes.push_back(m);
    }
    std::vector<Vec4> out(size_t(n)*n*n);
    std::vector<float> wave(n);
    for (int i=0; i<n; ++i) wave[i] = std::cos(kTwoPi*i/n);
    auto cosine = [&](int i) { return wave[size_t(i%n+n)%n]; };
    float norm = std::sqrt(6.f/modes.size());
    parallel(n,[&](int z) {
        std::vector<float> shifted(n);
        for (const auto& m : modes) {
            float cp = std::cos(m.phase), sp = std::sin(m.phase);
            for (int i=0; i<n; ++i) shifted[i] = cosine(i)*cp-cosine(i-n/4)*sp;
            int step = (m.k[0]%n+n)%n;
            for (int y=0; y<n; ++y) {
                int turn = ((m.k[1]*y+m.k[2]*z)%n+n)%n;
                for (int x=0; x<n; ++x) {
                    float v = shifted[turn];
                    auto& o = out[(size_t(z)*n+y)*n+x];
                    o.x += m.amplitude.x*v;
                    o.y += m.amplitude.y*v;
                    o.z += m.amplitude.z*v;
                    turn += step;
                    if (turn>=n) turn -= n;
                }
            }
        }
    });
    for (auto& v : out) v = {v.x*norm,v.y*norm,v.z*norm,0};
    return out;
}

struct BurnPush {
    std::array<int,2> n, fire_size;
    Vec2 frame_orig, frame_ex, frame_ey;
    Vec2 fire_min, fire_inv, l_origin;
    float h, seconds, enthalpy;
    int split;
};

} // namespace

struct Solver::Push {
    std::array<int,3> n;
    float h;
    Vec3 origin;
    float dt, mixing, lapse;
    float friction, roughness, seconds, gust;
    int level;
};

namespace {

struct Multigrid {
    std::array<int,4> n, m;
    float h2, relax;
    int colour, base;
};

} // namespace

Solver::Solver(DevicePtr dev, const SmokeSite& s, const SmokeSpec& sp) : device(std::move(dev)), site(s), spec(sp) {
    if (site.cols<2 || site.rows<2 || size_t(site.cols)*site.rows!=site.ground_m.size() ||
        site.building_m.size()!=site.ground_m.size() || !(site.spacing.x>0 && site.spacing.y>0) || site.canopy_m.size()!=site.ground_m.size())
        throw std::invalid_argument("Smoke site rasters do not match its dimensions");
    if (!(spec.air_height_m>=50) || spec.spacing_m<0 || !(spec.roughness_m>0) || spec.turbulence<0)
        throw std::invalid_argument("Invalid smoke settings");
    float wind = length(spec.wind_mps);
    frame.ex = wind>.01f ? spec.wind_mps/wind : Vec2{1,0};
    frame.ey = {-frame.ex.y,frame.ex.x};
    frame.origin = (site.view_min+site.view_max)*.5f;
    Vec2 half = (site.view_max-site.view_min)*.5f;
    view_high = {std::abs(half.x*frame.ex.x)+std::abs(half.y*frame.ex.y),
                 std::abs(half.x*frame.ey.x)+std::abs(half.y*frame.ey.y)};
    view_low = view_high*-1;
    frame.datum = *std::min_element(site.ground_m.begin(),site.ground_m.end());

    using uint = uint32_t;
    auto make = [&](auto& code, const char* layout, std::initializer_list<uint> constants = {}) {
        return Pipeline(device,code,layout,sizeof(Push),constants);
    };
    for (uint s_idx=0; s_idx<4; ++s_idx)
        advect[s_idx] = make(spirv::advect_step,"tttttii""bbbb",{s_idx});
    mark = make(spirv::active,"tbbbbbbbb",{0});
    dilate = make(spirv::active,"tbbbbbbbb",{1});
    list_div = make(spirv::active,"tbbbbbbbb",{2});
    list_press = make(spirv::active,"tbbbbbbbb",{3});
    list_all = make(spirv::active,"tbbbbbbbb",{4});
    boundary = make(spirv::ghosts,"iirtbbbr",{0,0,0});
    nested_boundary = make(spirv::ghosts,"iittbbbr",{1,0,0});
    sparse_boundary = make(spirv::ghosts,"iirtbbbr",{0,0,1});
    sparse_nested_boundary = make(spirv::ghosts,"iittbbbr",{1,0,1});
    shell = make(spirv::shell,"iittbbbrb",{1});
    start = make(spirv::ghosts,"iirtbbbr",{0,1,0});
    nested_start = make(spirv::ghosts,"iittbbbr",{1,1,0});
    div_coarsen = make(spirv::divergence,"ttbbbbb",{0});
    openness_k1 = make(spirv::divergence,"ttbbbbb",{1});
    project = make(spirv::project,"ibbbb");
    gather = make(spirv::columns,"ttbbb");
    auto grid = [&](uint op) { return Pipeline(device,spirv::pressure,"bbb",sizeof(Multigrid),{op}); };
    smoothing = grid(0);
    coarsen = grid(1);
    refine = grid(2);
    openness = grid(3);
    coarsen_zero = grid(4);
    refine_set = grid(5);
    solve_coarse = Pipeline(device,spirv::pressure_coarse,"bbb",sizeof(Multigrid));
    refine_fine = Pipeline(device,spirv::pressure_fine,"bbbbb",sizeof(Multigrid));
    smooth_fine = Pipeline(device,spirv::smooth_fine,"bbbbb",sizeof(Multigrid));
    burn_pipe = Pipeline(device,spirv::burn,"bb",sizeof(BurnPush));

    constexpr int n = 128;
    eddies = Image(device,{n,n,n},VK_FORMAT_R32G32B32A32_SFLOAT);
    Seed seed = Seed::from_u64(spec.seed).child("eddies");
    // The wind has a von Karman spectrum with a length scale of 45 m in 4 m cells.
    upload(device,turbulence(Rng(seed),n,4*kPi/5,[](float k) {
        float x = k*45/4;
        return x*x*x*x/std::pow(1+x*x,17.f/6);
    }),eddies);
    // What a grid of twice the spacing lacks of an inertial range.
    fine_eddies = Image(device,{n,n,n},VK_FORMAT_R32G32B32A32_SFLOAT);
    upload(device,turbulence(Rng(seed.child("fine")),n,kTwoPi/2.5f,[](float k) {
        float coarse = std::pow(kTwoPi/(7*k),4.f);
        return std::pow(k,-5.f/3)/(1+coarse);
    }),fine_eddies);
    stats = Buffer(device,16,true);
    extent = Buffer(device,32,true);
}

Solver::Push Solver::constants(const Level& l, int level_idx) const {
    float friction = .4f*length(spec.wind_mps)/std::log((10+spec.roughness_m)/spec.roughness_m);
    return {l.n,l.h,l.origin,0,spec.mixing_height_m,.008f/293,friction,spec.roughness_m,float(l.time),
            spec.turbulence*length(spec.wind_mps),level_idx};
}

std::array<int,3> Solver::dimensions(float h, Vec3 low, Vec3 high) const {
    std::array<int,3> n;
    for (int d=0; d<3; ++d) {
        int cells = std::max(16,int(std::ceil((high[d]-low[d])/h-.01f)));
        int step = cells>=512 ? 64 : cells>=160 ? 32 : 16;
        n[d] = (cells+step-1)/step*step;
    }
    return n;
}

void Solver::ensure_scratch(const Level& l) {
    std::array<uint32_t,3> need{uint32_t(l.n[0]+2*ghost),uint32_t(l.n[1]+2*ghost),uint32_t(l.n[2]+2*ghost)};
    if (!scratch.flow_a || need[0]>scratch.img_size[0] || need[1]>scratch.img_size[1] || need[2]>scratch.img_size[2]) {
        for (int d=0; d<3; ++d) scratch.img_size[d] = std::max(scratch.img_size[d],need[d]);
        scratch.flow_a = Image(device,scratch.img_size,VK_FORMAT_R16G16B16A16_SFLOAT);
        scratch.gas_a = Image(device,scratch.img_size,VK_FORMAT_R16G16B16A16_SFLOAT);
        scratch.flow_b = Image(device,scratch.img_size,VK_FORMAT_R16G16B16A16_SFLOAT);
        scratch.gas_b = Image(device,scratch.img_size,VK_FORMAT_R16G16B16A16_SFLOAT);
    }
    size_t p_bytes = l.total_cells*4;
    size_t f0_bytes = (l.cells()/2)*4;
    size_t fc_bytes = std::max<size_t>(16,(l.total_cells-l.cells())*4);
    if (!scratch.p || scratch.p.bytes<p_bytes) scratch.p = Buffer(device,p_bytes);
    if (!scratch.f0 || scratch.f0.bytes<f0_bytes) scratch.f0 = Buffer(device,f0_bytes);
    if (!scratch.fc || scratch.fc.bytes<fc_bytes) scratch.fc = Buffer(device,fc_bytes);
}

void Solver::create(std::array<int,3> n, float h, Vec3 low, Level* parent, double time) {
    Level l;
    l.n = n;
    l.h = h;
    l.origin = low;
    l.time = time;
    l.fastest = parent ? parent->fastest*1.5f : std::max(5.f,3*length(spec.wind_mps));
    std::array<uint32_t,3> padded{uint32_t(n[0]+2*ghost),uint32_t(n[1]+2*ghost),uint32_t(n[2]+2*ghost)};
    l.flow = Image(device,padded,VK_FORMAT_R16G16B16A16_SFLOAT);
    l.gas = Image(device,padded,VK_FORMAT_R16G16B16A16_SFLOAT);

    size_t total = 0;
    for (auto m = n;; m = {m[0]/2,m[1]/2,m[2]/2}) {
        l.grids.push_back({m,int(total)});
        total += size_t(m[0])*m[1]*m[2];
        if (m[0]%2 || m[1]%2 || m[2]%2 || std::min({m[0],m[1],m[2]})<=2) break;
    }
    if (total>size_t(INT32_MAX)) throw std::runtime_error("Smoke grid is too large");
    l.total_cells = total;
    size_t coarse_cells = std::max<size_t>(4,total-l.cells());
    l.a_coarse = Buffer(device,coarse_cells*4);
    size_t columns = size_t(n[0])*n[1];
    l.fuel = Buffer(device,columns*sizeof(Vec4));
    size_t blocks = size_t(n[0]/8+1)*(n[1]/8+1)*(n[2]/4+1);
    l.marks = Buffer(device,blocks*4);
    l.marks_dil = Buffer(device,blocks*4);
    l.work = Buffer(device,(blocks+4)*4);
    l.work_div = Buffer(device,(blocks+4)*4);
    l.work_proj = Buffer(device,(blocks+4)*4);
    l.work_press = Buffer(device,(blocks+4)*4);

    // Walls, trees, ground and camera-visibility mask (`w`) below every column.
    // Outside the rotated view tile (beyond a shadow/upwind-drift margin),
    // `w == 0` lets `active.comp` skip blocks that cannot enter the frame.
    float upwind_margin = parent ? length(spec.wind_mps)*lead(h)+40.f : 1e6f;
    float side_margin = parent ? 56.f : 1e6f;
    std::vector<Vec4> columns_at(size_t(padded[0])*padded[1]);
    Vec2 cell = site.spacing;
    int across = std::max(1,int(std::ceil(h/std::min(cell.x,cell.y))));
    parallel(int(padded[1]),[&](int j) {
        for (int i=0; i<int(padded[0]); ++i) {
            float ground = 0, wall = 0, canopy = 0, cover = 0;
            for (int s=0; s<across*across; ++s) {
                Vec2 q{low.x+(i-ghost+(s%across+.5f)/across)*h,low.y+(j-ghost+(s/across+.5f)/across)*h};
                Vec2 p = (frame.world(q)-site.min_xy)*Vec2{1/cell.x,1/cell.y}-Vec2(.5f);
                float u = clampf(p.x,0,site.cols-1.001f), v = clampf(p.y,0,site.rows-1.001f);
                int x0 = int(u), y0 = int(v);
                auto* g = &site.ground_m[size_t(y0)*site.cols+x0];
                int right = site.cols>1, up = site.rows>1 ? site.cols : 0;
                ground += lerpf(lerpf(g[0],g[right],u-x0),lerpf(g[up],g[up+right],u-x0),v-y0);
                int x = int(std::lround(p.x)), y = int(std::lround(p.y));
                if (x<0 || y<0 || x>=site.cols || y>=site.rows) continue;
                size_t k = size_t(y)*site.cols+x;
                wall += site.building_m[k];
                canopy += site.canopy_m[k];
                cover += site.canopy_m[k]>0;
            }
            float samples = float(across*across);
            ground /= samples;
            float solid = std::round((ground+wall/samples-frame.datum-low.z)/h);
            Vec2 qc{low.x+(i-ghost+.5f)*h,low.y+(j-ghost+.5f)*h};
            Vec2 w0 = frame.world(qc);
            Vec2 w1 = frame.world({qc.x+upwind_margin,qc.y});
            bool inside_now = w0.x>=site.view_min.x-side_margin && w0.x<=site.view_max.x+side_margin &&
                              w0.y>=site.view_min.y-side_margin && w0.y<=site.view_max.y+side_margin;
            // Also keep columns that will drift into the view within `lead(h)`.
            bool drifts_in = false;
            if (!inside_now && parent) {
                for (int s=1; s<=4 && !drifts_in; ++s) {
                    Vec2 ws = w0+(w1-w0)*(s*.25f);
                    drifts_in = ws.x>=site.view_min.x-side_margin && ws.x<=site.view_max.x+side_margin &&
                                ws.y>=site.view_min.y-side_margin && ws.y<=site.view_max.y+side_margin;
                }
            }
            columns_at[size_t(j)*padded[0]+i] = {clampf(solid,1,float(n[2]-4)),cover ? canopy/cover : 0,
                                                 .07f*cover/samples,(inside_now || drifts_in) ? 1.f : 0.f};
        }
    });
    l.surface = Buffer(device,columns_at.size()*sizeof(Vec4));
    upload(device,columns_at,l.surface);

    struct { Vec4 parent; std::array<int,4> cells, base[6], size[6]; } nest{};
    if (parent) {
        nest.parent = {parent->origin,parent->h};
        nest.cells = {parent->n[0],parent->n[1],parent->n[2],0};
    }
    auto slab = [&](int side, std::array<int,3> base, std::array<int,3> size) {
        nest.base[side] = {base[0],base[1],base[2],0};
        nest.size[side] = {size[0],size[1],size[2],0};
    };
    int wide = n[0]+2*ghost, deep = n[1]+2*ghost;
    slab(0,{-ghost,0,0},{ghost,n[1],n[2]});
    slab(1,{n[0],0,0},{ghost,n[1],n[2]});
    slab(2,{-ghost,-ghost,0},{wide,ghost,n[2]});
    slab(3,{-ghost,n[1],0},{wide,ghost,n[2]});
    slab(4,{-ghost,-ghost,-ghost},{wide,deep,ghost});
    slab(5,{-ghost,-ghost,n[2]},{wide,deep,ghost});
    l.nest = Buffer(device,sizeof(nest));
    upload(device,std::vector{nest},l.nest);

    ensure_scratch(l);
    Commands c(device);
    auto push = constants(l,int(levels.size()));
    c.run(parent ? nested_start : start,{l.flow,l.gas,parent ? parent->flow : eddies,parent ? parent->gas : eddies,
                                        l.surface,l.nest,l.marks_dil,fine_eddies},push,
          groups({int(padded[0]),int(padded[1]),int(padded[2])},{8,8,1}));
    c.fill(l.fuel,0);
    c.run(openness_k1,{l.flow,l.gas,l.surface,scratch.f0,scratch.fc,l.work_div,l.a_coarse},push,
          groups(l.grids[1].n,{8,8,4}));
    int base = l.grids[1].offset;
    for (size_t k=2; k<l.grids.size(); ++k) {
        auto& up = l.grids[k-1];
        auto& down = l.grids[k];
        Multigrid m{{up.n[0],up.n[1],up.n[2],up.offset},{down.n[0],down.n[1],down.n[2],down.offset},0,1,0,base};
        c.run(openness,{scratch.p,scratch.fc,l.a_coarse},m,groups(down.n,{8,8,4}));
    }
    if (!parent) select(c,l,true);
    c.submit();
    if (!parent) l.select_drift = 0;
    levels.push_back(std::move(l));
}

void Solver::select(Commands& c, Level& l, bool all) {
    auto push = constants(l);
    std::array<int,3> blocks{l.n[0]/8+1,l.n[1]/8+1,l.n[2]/4+1};
    c.fill(l.work,0,0,16);
    c.fill(l.work_div,0,0,16);
    c.fill(l.work_proj,0,0,16);
    c.fill(l.work_press,0,0,16);
    if (all) {
        c.run(list_all,{l.gas,l.surface,l.fuel,l.marks,l.marks_dil,l.work,l.work_div,l.work_proj,l.work_press},
              push,groups(blocks,{8,8,4}));
        return;
    }
    c.run(mark,{l.gas,l.surface,l.fuel,l.marks,l.marks_dil,l.work,l.work_div,l.work_proj,l.work_press},push,
          {uint32_t(blocks[0]),uint32_t(blocks[1]),uint32_t(blocks[2])});
    c.run(dilate,{l.gas,l.surface,l.fuel,l.marks,l.marks_dil,l.work,l.work_div,l.work_proj,l.work_press},
          push,groups(blocks,{8,8,4}));
    c.run(list_div,{l.gas,l.surface,l.fuel,l.marks,l.marks_dil,l.work,l.work_div,l.work_proj,l.work_press},
          push,groups(blocks,{8,8,4}));
    c.run(list_press,{l.gas,l.surface,l.fuel,l.marks,l.marks_dil,l.work,l.work_div,l.work_proj,l.work_press},
          push,groups(blocks,{8,8,4}));
}

void Solver::solve(Commands& c, Level& l) {
    int base = l.grids[1].offset;
    constexpr int csweeps = 1, k1sweeps = 2, fsweeps = 2;
    auto smooth = [&](size_t k, int sweeps, float relax, bool backwards) {
        auto& g = l.grids[k];
        float h = l.h*float(1<<k);
        for (int s=0; s<2*sweeps; ++s) {
            Multigrid m{{g.n[0],g.n[1],g.n[2],g.offset},{},h*h,relax,(s+backwards)&1,base};
            c.run(smoothing,{scratch.p,scratch.fc,l.a_coarse},m,groups({(g.n[0]+1)/2,g.n[1],g.n[2]},{8,8,4}));
        }
    };
    auto coarsest = [&]() {
        auto& g = l.grids.back();
        size_t ncells = size_t(g.n[0])*g.n[1]*g.n[2];
        float h = l.h*float(1<<(l.grids.size()-1));
        if (ncells<=2048) {
            Multigrid m{{g.n[0],g.n[1],g.n[2],g.offset},{},h*h,1.6f,0,base};
            c.run(solve_coarse,{scratch.p,scratch.fc,l.a_coarse},m,{1,1,1});
        } else {
            smooth(l.grids.size()-1,24,1.6f,false);
        }
    };
    auto transfer = [&](const Pipeline& op, size_t k) {
        auto& g = l.grids[k];
        auto& d = l.grids[k+1];
        float h = l.h*float(1<<k);
        Multigrid m{{g.n[0],g.n[1],g.n[2],g.offset},{d.n[0],d.n[1],d.n[2],d.offset},h*h,1,0,base};
        c.run(op,{scratch.p,scratch.fc,l.a_coarse},m,groups((&op==&refine || &op==&refine_set) ? g.n : d.n,{8,8,4}));
    };
    size_t last = l.grids.size()-1;
    // Skip k=1 pre-smooth (p[1] == 0): direct 8-point restriction to k=2,
    // 1 pre+1 post V-cycle on k >= 2 (8x smaller), 1-dispatch shared-memory coarsest solve,
    // then direct refine_set + 2 post-sweeps on k=1.
    size_t k2_off = last>=2 ? size_t(l.grids[2].offset) : size_t(base);
    if (last>=2) {
        c.fill(scratch.p,0,k2_off*4,(l.total_cells-k2_off)*4);
        transfer(coarsen_zero,1);
        for (size_t k=2; k<last; ++k) {
            smooth(k,csweeps,1.15f,false);
            transfer(coarsen,k);
        }
        coarsest();
        for (size_t k=last; k-->2;) {
            transfer(refine,k);
            smooth(k,csweeps,1.15f,true);
        }
        transfer(refine_set,1);
        smooth(1,k1sweeps,1.15f,true);
    } else {
        coarsest();
    }
    auto& g0 = l.grids[0];
    auto& g1 = l.grids[1];
    Multigrid m0{{g0.n[0],g0.n[1],g0.n[2],0},{g1.n[0],g1.n[1],g1.n[2],g1.offset},l.h*l.h,1.15f,0,base};
    c.run(refine_fine,{scratch.p,scratch.f0,l.a_coarse,l.surface,l.work_press},m0,l.work_press);
    for (int s=0; s<2*fsweeps; ++s) {
        m0.colour = ((s+1)&1)|(&l==&levels.front() ? 0 : 2);
        c.run(smooth_fine,{scratch.p,scratch.f0,l.a_coarse,l.surface,l.work_div},m0,l.work_div);
    }
}

void Solver::enclose(Commands& c, Level& l, Level* parent, Image& flow_img, Image& gas_img, Push& push, bool sparse) {
    int wide = std::max(l.n[0]+2*ghost,l.n[1]), long_ = ghost*std::max(l.n[2],l.n[1]+2*ghost);
    auto n = groups({wide,long_,6},{8,8,1});
    const Pipeline& p = sparse ? (parent ? sparse_nested_boundary : sparse_boundary)
                               : (parent ? nested_boundary : boundary);
    c.run(p,{flow_img,gas_img,parent ? parent->flow : eddies,parent ? parent->gas : eddies,
             l.surface,l.nest,l.marks_dil,fine_eddies},push,n);
}

void Solver::burn(Commands& c, Level& l, const SmokeFire& fire, int record) {
    if (record==l.record) return;
    l.record = record;
    l.select_drift = 1e9f;
    if (record<0 || record>=int(fire.records.size()) || fire.records[record].empty() || fire.cols<=0 || fire.rows<=0) {
        c.fill(l.fuel,0);
        return;
    }
    size_t rcells = size_t(fire.cols)*fire.rows;
    size_t rbytes = rcells*sizeof(Vec4);
    if (fire_ptr!=&fire || fire_record!=record) {
        if (!fire_raster || fire_raster.bytes<rbytes) {
            fire_raster = Buffer(device,rbytes);
            fire_staging = Buffer(device,rbytes,true);
        }
        auto* out = fire_staging.as<Vec4>();
        std::fill_n(out,rcells,Vec4(0,0,0,0));
        for (const auto& r : fire.records[record])
            if (r.cell<rcells) out[r.cell] = {r.heat_kw_m2,r.organic_g_m2_s,r.black_g_m2_s,r.depth_m};
        c.copy(fire_staging,fire_raster,rbytes);
        fire_ptr = &fire;
        fire_record = record;
    }
    float enthalpy = 3.5f*101.3f*std::exp(-std::max(0.f,frame.datum)/8400);
    int split = std::clamp(int(std::ceil(2.f*l.h/std::min(fire.spacing.x,fire.spacing.y))),2,8);
    BurnPush bp{{l.n[0],l.n[1]},{fire.cols,fire.rows},frame.origin,frame.ex,frame.ey,
                fire.min_xy,{1.f/fire.spacing.x,1.f/fire.spacing.y},{l.origin.x,l.origin.y},
                l.h,record*fire.interval_s,enthalpy,split};
    c.run(burn_pipe,{fire_raster,l.fuel},bp,groups({l.n[0],l.n[1],1},{8,8,1}));
}

void Solver::record_step(Commands& c, Level& l, int level_idx, Level* parent, const SmokeFire& fire, float dt) {
    int record = l.time<fire.start_s ? -1 : int(std::floor((l.time-fire.start_s)/fire.interval_s+1e-6));
    burn(c,l,fire,record);
    auto push = constants(l,level_idx);
    push.dt = dt;

    if (parent && l.select_drift>=2.2f*l.h) {
        select(c,l,false);
        c.run(shell,{l.flow,l.gas,parent->flow,parent->gas,l.surface,l.nest,l.marks_dil,fine_eddies,l.work_press},
              push,l.work_press);
        l.select_drift = 0;
    }
    l.select_drift += dt*(0.4f*l.fastest+length(spec.wind_mps));

    c.run(advect[0],{l.flow,l.flow,l.gas,l.flow,l.gas,scratch.flow_a,scratch.gas_a,
                     l.surface,l.fuel,l.marks_dil,l.work},push,l.work);
    enclose(c,l,parent,scratch.flow_a,scratch.gas_a,push,parent!=nullptr);
    c.run(advect[1],{l.flow,scratch.flow_a,scratch.gas_a,l.flow,l.gas,scratch.flow_b,scratch.gas_b,
                     l.surface,l.fuel,l.marks_dil,l.work},push,l.work);
    enclose(c,l,parent,scratch.flow_b,scratch.gas_b,push,parent!=nullptr);
    c.run(advect[2],{l.flow,scratch.flow_b,scratch.gas_b,l.flow,l.gas,scratch.flow_a,scratch.gas_a,
                     l.surface,l.fuel,l.marks_dil,l.work},push,l.work);
    c.run(advect[3],{scratch.flow_b,scratch.flow_a,scratch.gas_a,scratch.flow_b,scratch.gas_b,l.flow,l.gas,
                     l.surface,l.fuel,l.marks_dil,l.work},push,l.work);
    enclose(c,l,parent,l.flow,l.gas,push,false);

    // Sparse divergence + fused k=1 restriction, multigrid Poisson solve, and sparse projection.
    size_t k1_cells = size_t(l.grids[1].n[0])*l.grids[1].n[1]*l.grids[1].n[2];
    if (parent) c.fill(scratch.fc,0,0,k1_cells*4);
    c.run(div_coarsen,{l.flow,l.gas,l.surface,scratch.f0,scratch.fc,l.work_div,l.a_coarse},push,l.work_div);
    solve(c,l);
    c.run(project,{l.flow,scratch.p,l.surface,stats,l.work_proj},push,l.work_proj);
    enclose(c,l,parent,l.flow,l.gas,push,false);

    l.time += dt;
}

Columns Solver::columns(Level& l) {
    size_t n = size_t(l.n[0])*l.n[1];
    Buffer local(device,n*sizeof(Columns::Cell)), host(device,local.bytes,true);
    auto* box = extent.as<int>();
    std::fill_n(box,4,INT32_MAX);
    std::fill_n(box+4,4,-1);
    Commands c(device);
    c.run(gather,{l.gas,l.flow,l.surface,local,extent},constants(l),groups({l.n[0],l.n[1],1},{8,8,1}));
    c.copy(local,host,host.bytes);
    c.submit();
    Columns out;
    out.cells.assign(host.as<Columns::Cell>(),host.as<Columns::Cell>()+n);
    for (int d=0; d<3; ++d) {
        out.low[d] = box[d];
        out.high[d] = box[4+d];
    }
    return out;
}

// How long a level runs before it is drawn. Eddies of its own size need a few
// turnovers to form, and the finest level takes nearly all of the time.
float Solver::lead(float h) const { return h*(h>finest()*1.01f ? 10 : 6); }

bool Solver::spawn(Level& parent) {
    float h = parent.h/2, wait = lead(h);
    auto smoke = columns(parent);
    if (smoke.high[0]<0) return false;
    Vec3 low, high;
    for (int d=0; d<3; ++d) {
        low[d] = parent.origin[d]+(smoke.low[d]-2)*parent.h;
        high[d] = parent.origin[d]+(smoke.high[d]+3)*parent.h;
    }
    float drift = length(spec.wind_mps)*wait;
    low.y -= .1f*drift+4;
    high.y += .1f*drift+4;
    high.x += drift;
    high.z += .1f*(high.z-low.z)+2*wait;
    low = vmax(low,Vec3{view_low.x-24,view_low.y-24,parent.origin.z});
    high = vmin(high,Vec3{view_high.x+24,view_high.y+24,high.z});
    low.z = parent.origin.z;
    for (int d=0; d<3; ++d) {
        low[d] = std::max(low[d],parent.origin[d]);
        high[d] = std::min(high[d],parent.top()[d]);
        if (high[d]-low[d]<16*h) return false;
    }
    auto n = dimensions(h,low,high);
    for (int d=0; d<3; ++d) {
        low[d] = parent.origin[d]+std::floor((low[d]-parent.origin[d])/parent.h)*parent.h;
        if (low[d]+n[d]*h>parent.top()[d]) low[d] = std::max(parent.origin[d],parent.top()[d]-n[d]*h);
        while (low[d]+n[d]*h>parent.top()[d]+.01f) n[d] -= 16;
    }
    // Flow and air stay, 16 bytes a cell. The scratch images and the pressure are shared.
    size_t cells = size_t(n[0])*n[1]*n[2];
    size_t padded = size_t(n[0]+2*ghost)*(n[1]+2*ghost)*(n[2]+2*ghost);
    size_t persist = padded*16+cells;
    size_t need_scratch = padded*32+cells*8;
    size_t have_scratch = size_t(scratch.img_size[0])*scratch.img_size[1]*scratch.img_size[2]*32
                        + scratch.p.bytes+scratch.f0.bytes+scratch.fc.bytes;
    size_t bytes = persist+(need_scratch>have_scratch ? need_scratch-have_scratch : 0);
    if (bytes>device->free_bytes()*.95) {
        std::string what = "A "+std::to_string(h)+" m smoke grid needs "+std::to_string(bytes>>20)+" MiB on "+
                           device->name+", which has "+std::to_string(device->free_bytes()>>20)+" MiB free";
        if (spec.spacing_m>0) throw std::runtime_error(what+". Raise the smoke spacing or free the GPU.");
        std::cerr << "smoke: " << what << ". Keeping " << parent.h << " m.\n";
        return false;
    }
    create(n,h,low,&parent,parent.time);
    return true;
}

void Solver::advance(const SmokeFire& fire, double time_s) {
    float finest = this->finest();
    if (!levels.empty() && time_s<levels.front().time-1e-6) levels.clear();
    fire_record = -2;
    Vec3 low{view_low.x-120,view_low.y-80,0}, high{view_high.x+60,view_high.y+80,0};
    if (levels.empty()) {
        float relief = 0;
        for (int i=0; i<64; ++i) for (int j=0; j<64; ++j) {
            Vec2 p = frame.world({lerpf(low.x,high.x,i/63.f),lerpf(low.y,high.y,j/63.f)})-site.min_xy;
            int x = std::clamp(int(p.x/site.spacing.x),0,site.cols-1), y = std::clamp(int(p.y/site.spacing.y),0,site.rows-1);
            relief = std::max(relief,site.ground_m[size_t(y)*site.cols+x]-frame.datum);
        }
        high.z = relief+spec.air_height_m;
        float h = finest;
        while ((high.x-low.x)*(high.y-low.y)*(high.z-low.z)/(h*h*h)>4e6f && h<7.9f*finest) h *= 2;
        low.z = -h;
        double crossing = 1.15*(high.x-low.x)/std::max(1.f,length(spec.wind_mps))+20;
        create(dimensions(h,low,high),h,low,nullptr,std::max(fire.start_s-5,time_s-crossing));
    }

    for (size_t k=1; k<levels.size(); ++k)
        if (time_s-levels[k].time>lead(levels[k].h)) {
            levels.erase(levels.begin()+long(k),levels.end());
            break;
        }
    ensure_scratch(levels.back());

    constexpr float cfl_limit = 2.8f;
    constexpr int batch_cap = 16;
    auto next_dt = [&](const Level& l, double until, int& rec_out) -> float {
        int rec = l.time<fire.start_s ? -1 : int(std::floor((l.time-fire.start_s)/fire.interval_s+1e-6));
        rec_out = rec;
        double cap = l.time<fire.start_s ? std::min(until,fire.start_s)
                                         : std::min(until,fire.start_s+(rec+1)*double(fire.interval_s));
        double left = cap-l.time;
        double limit = std::min(1.0,double(cfl_limit)*l.h/std::max(double(l.fastest),.5));
        return float(left/std::max(1.0,std::ceil(left/limit-1e-4)));
    };

    bool room = true;
    while (levels.front().time<time_s-1e-6 || (room && levels.back().h>finest*1.01f)) {
        double target = time_s;
        if (room && levels.back().h>finest*1.01f) target = std::max(levels.front().time,time_s-lead(levels.back().h/2));
        while (levels.front().time<target-1e-6) {
            std::memset(stats.mapped,0,16);
            Commands c(device);
            std::array<bool,4> ran{};
            int total_recorded = 0;
            while (levels.front().time<target-1e-6 && total_recorded<batch_cap) {
                int rec0 = 0;
                float dt0 = next_dt(levels[0],target,rec0);
                if (total_recorded>0 && rec0!=levels[0].record) break;
                record_step(c,levels[0],0,nullptr,fire,dt0);
                if (target-levels[0].time<1e-5) levels[0].time = target;
                ran[0] = true; ++total_recorded;
                bool flush = false;
                for (size_t k=1; k<levels.size(); ++k) {
                    while (levels[k].time<levels[k-1].time-1e-6) {
                        int reck = 0;
                        float dtk = next_dt(levels[k],levels[k-1].time,reck);
                        if (total_recorded>0 && reck!=levels[k].record && reck!=fire_record) { flush = true; break; }
                        record_step(c,levels[k],int(k),&levels[k-1],fire,dtk);
                        if (levels[k-1].time-levels[k].time<1e-5) levels[k].time = levels[k-1].time;
                        ran[k] = true; ++total_recorded;
                        if (total_recorded>=batch_cap+4) { flush = true; break; }
                    }
                    if (flush) break;
                }
                if (flush) break;
                if (levels.size()>1) {
                    bool caught = true;
                    for (size_t k=1; k<levels.size(); ++k)
                        if (levels[k].time<levels[k-1].time-1e-6) caught = false;
                    if (!caught) break;
                }
            }
            c.submit();
            for (size_t k=0; k<levels.size(); ++k) {
                if (!ran[k]) continue;
                float fastest;
                std::memcpy(&fastest,static_cast<char*>(stats.mapped)+4*k,4);
                if (!(fastest<400)) throw std::runtime_error("The smoke simulation became unstable");
                levels[k].fastest = fastest;
            }
            for (size_t k=1; k<levels.size(); ++k) {
                while (levels[k].time<levels[k-1].time-1e-6) {
                    std::memset(stats.mapped,0,16);
                    Commands c2(device);
                    int nsub = 0;
                    while (levels[k].time<levels[k-1].time-1e-6 && nsub<batch_cap) {
                        int reck = 0;
                        float dtk = next_dt(levels[k],levels[k-1].time,reck);
                        if (nsub>0 && reck!=levels[k].record && reck!=fire_record) break;
                        record_step(c2,levels[k],int(k),&levels[k-1],fire,dtk);
                        if (levels[k-1].time-levels[k].time<1e-5) levels[k].time = levels[k-1].time;
                        ++nsub;
                    }
                    c2.submit();
                    float fastest;
                    std::memcpy(&fastest,static_cast<char*>(stats.mapped)+4*k,4);
                    if (!(fastest<400)) throw std::runtime_error("The smoke simulation became unstable");
                    levels[k].fastest = fastest;
                }
            }
        }
        if (room && levels.back().h>finest*1.01f) {
            levels.reserve(levels.size()+1);
            room = spawn(levels.back());
        }
    }
}

} // namespace sierra::smoke
