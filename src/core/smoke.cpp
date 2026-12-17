#include "sierra/smoke.hpp"

#include <algorithm>
#include <cmath>

namespace sierra {
namespace {

Vec4 bilinear(const std::vector<Vec4>& grid, int cols, int rows, Vec2 at) {
    float x = at.x-.5f, y = at.y-.5f;
    if (!(x>-1 && y>-1 && x<cols && y<rows)) return {1,1,1,1};
    x = clampf(x,0,float(cols-1));
    y = clampf(y,0,float(rows-1));
    int i = std::min(int(x),std::max(0,cols-2)), j = std::min(int(y),std::max(0,rows-2));
    float u = x-i, v = y-j;
    auto* p = &grid[size_t(j)*cols+i];
    int right = cols>1, up = rows>1 ? cols : 0;
    return (p[0]*(1-u)+p[right]*u)*(1-v)+(p[up]*(1-u)+p[up+right]*u)*v;
}

} // namespace

void SmokeRelease::add(const SmokeRelease& r) {
    float heat = heat_kw_m2+r.heat_kw_m2;
    depth_m = heat>0 ? (depth_m*heat_kw_m2+r.depth_m*r.heat_kw_m2)/heat : std::max(depth_m,r.depth_m);
    heat_kw_m2 = heat;
    organic_g_m2_s += r.organic_g_m2_s;
    black_g_m2_s += r.black_g_m2_s;
}

SmokeRelease smoke_release(FuelClass fuel, float flaming, float smoldering, float moisture) {
    // Emission factors in g per kg of dry fuel. Over a whole fire the forest
    // gives the 26 g of organics and .35 g of soot that aircraft measured in
    // western US wildfires (Gkatzelis et al. 2024), and grass and brush follow
    // Andreae (2019). Full-scale house fires give 1 to 8 g of soot.
    struct Factors { float flame_organic, flame_black, smolder_organic, smolder_black; };
    constexpr Factors table[] = {{5,.5f,15,.1f},{9,.55f,28,.1f},{18,.48f,44,.08f},{14,5,35,.5f}};
    const auto& f = table[int(fuel)];
    SmokeRelease r;
    // Embers leave part of the fuel's energy in unburnt gas and char.
    r.heat_kw_m2 = 17500*(flaming+.7f*smoldering)-2260*moisture*(flaming+smoldering);
    r.organic_g_m2_s = f.flame_organic*flaming+f.smolder_organic*smoldering;
    r.black_g_m2_s = f.flame_black*flaming+f.smolder_black*smoldering;
    return r;
}

Vec4 SmokeShade::sun_at(Vec3 p) const {
    if (direct.empty() || sun.z<=0) return {1,1,1,1};
    float down = (p.z-datum)/sun.z;
    Vec2 d{p.x-sun.x*down-min_xy.x,p.y-sun.y*down-min_xy.y};
    return bilinear(direct,cols,rows,Vec2{dot(d,ex),ex.x*d.y-ex.y*d.x}/spacing);
}

Vec4 SmokeShade::sky_at(Vec3 p) const {
    if (diffuse.empty()) return {1,1,1,1};
    Vec2 d{p.x-sky_min.x,p.y-sky_min.y};
    return bilinear(diffuse,sky_cols,sky_rows,Vec2{dot(d,ex),ex.x*d.y-ex.y*d.x}/sky_spacing);
}

} // namespace sierra
