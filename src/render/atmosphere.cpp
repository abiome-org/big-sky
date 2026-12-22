#include "scene.hpp"
#include "parallel.hpp"
#include "sky.hpp"
#include "sierra/plugin.hpp"

#include <stdexcept>
#include <thread>

namespace sierra {

namespace render {
namespace {
constexpr double earth = 6371000;
constexpr float top_asl = 80000;
constexpr int bands = Spectrum12::kBands;
using Spectrum = Spectrum12;

void validate(const AtmosphereSpec& p) {
    auto check = [](bool ok) {
        if (!ok) throw std::invalid_argument("Atmosphere parameter out of range");
    };
    for (float v : {p.pbl_aod_550,p.tropo_aod_550,p.strato_aod_550,p.lofted_aod_550,p.ozone_du,
                    p.pwv_g_cm2,p.fog_extinction_550,p.cirrus_od,p.cumulus_od,p.adjacency_radius_m})
        check(std::isfinite(v) && v>=0);
    for (float v : {p.pbl_height_m,p.tropo_scale_height_m,p.lofted_thickness_m,p.fog_falloff_m,
                    p.fog_top_z_m,p.cumulus_scale_m,p.cirrus_scale_m,p.cirrus_altitude_m})
        check(std::isfinite(v) && v>0);
    for (float v : {p.g_forward,p.g_back,p.lofted_g_forward,p.fog_g_forward}) check(std::abs(v)<1);
    for (float v : {p.ssa_550,p.lofted_ssa_550,p.forward_weight,p.cirrus_coverage,p.cumulus_coverage,
                    p.fog_patchiness,p.adjacency_strength}) check(v>=0 && v<=1);
    check(std::isfinite(p.cumulus_altitude_m) && p.cumulus_altitude_m>=0);
    check(std::isfinite(p.cumulus_thickness_m) && p.cumulus_thickness_m>=0 &&
          std::isfinite(p.cloud_wind_x_m) && std::isfinite(p.cloud_wind_y_m));
    for (float v : p.surface_albedo.v) check(v>=0 && v<=1);
    check(p.site_elevation_m>=-500 && p.site_elevation_m<top_asl && std::isfinite(p.datum_z_m) &&
          std::isfinite(p.lofted_altitude_m) && p.lofted_altitude_m>=0 &&
          std::isfinite(p.ssa_spectral_slope) && std::abs(p.angstrom_alpha)<=6 && std::abs(p.lofted_angstrom)<=6);
}

// Hydrostatic pressure ratio at geometric altitude (U.S. Standard Atmosphere 1976).
double pressure(double altitude) {
    constexpr double base[] = {0,11000,20000,32000,47000,51000,71000};
    constexpr double kelvin[] = {288.15,216.65,216.65,228.65,270.65,270.65,214.65};
    constexpr double pascal[] = {101325,22632.06,5474.889,868.0187,110.9063,66.93887,3.95642};
    constexpr double lapse[] = {-0.0065,0,0.001,0.0028,0,-0.0028,-0.002};
    constexpr double g_over_r = 9.80665/287.05287;
    double h = altitude*6356766/(6356766+altitude);
    int i = 0;
    while (i<6 && h>=base[i+1]) ++i;
    double dh = (h-base[i])/kelvin[i];
    return pascal[i]/101325 * (lapse[i] ? std::pow(1+lapse[i]*dh,-g_over_r/lapse[i])
                                        : std::exp(-g_over_r*dh));
}

// Bodhaine et al. (1999), eq. 30, for a sea-level vertical column.
float rayleigh_depth(float nm) {
    float x = nm*nm*1e-6f;
    return 0.0021520f*(1.0455996f-341.29061f/x-0.90230850f*x)/(1+0.0027059889f/x-85.968563f*x);
}

// Mean SCIAMACHY FM v4.1 cross sections at 223 K (Chehade et al.,
// doi:10.5194/amt-6-3055-2013), in 10^-21 cm²/molecule, binned between band midpoints.
constexpr float ozone[bands] = {0.0121f,0.1369f,0.6475f,2.0810f,4.0933f,4.8436f,
                                3.1201f,1.4471f,0.5815f,0.2592f,0.0963f,0.0203f};

// Fit -log(mean transmission) to PWV^b over 0.5–4.5 cm using Bird & Riordan
// SPECTRL2 eq. 2-8 and wavelength-bin widths. Saturated lines grow sublinearly.
Spectrum water_depth(float pwv) {
    Spectrum t(0);
    constexpr float a[] = {0.00590f,0,0.00178f,0.03717f,0.01014f,0.03549f,0.20519f};
    constexpr float b[] = {0.69f,1,0.84f,0.56f,0.58f,0.54f,0.50f};
    for (int i=5; i<bands; ++i) t.v[i] = a[i-5]*std::pow(pwv,b[i-5]);
    return t;
}

double gaussian_column(double a, double b, double center, double sigma) {
    double scale = 1/(std::sqrt(2.0)*sigma);
    return 0.5*(std::erf((b-center)*scale)-std::erf((a-center)*scale));
}

// Integral of a well-mixed layer, with a symmetric smoothstep inversion.
double capped_column(double z, double height, double width) {
    double t = std::clamp((z-height+width)/(2*width),0.0,1.0);
    return std::min(z,height-width)+2*width*(t-t*t*t*(1-0.5*t));
}

struct Medium {
    Spectrum extinction, rayleigh, aerosol, lofted;
};

// Store exact vertical integrals per shell. Even a slab thinner than the
// nominal height spacing contributes its specified optical depth.
Medium medium(const SunSkySpec& sky, double a, double b) {
    const auto& p = sky.atmosphere;
    double h = p.site_elevation_m;
    auto exponential = [&](double scale) { return std::exp(-a/scale)-std::exp(-b/scale); };
    double dr = pressure(h+a)-pressure(h+b);
    double o3 = gaussian_column(h+a,h+b,24000,6370)*p.ozone_du*2.687e-5;
    auto water = water_depth(p.pwv_g_cm2);
    double cap = p.pbl_height_m;
    double pbl = (capped_column(b,cap,cap*0.12)-capped_column(a,cap,cap*0.12))/cap;
    double background = p.tropo_aod_550*exponential(p.tropo_scale_height_m)
                      + p.strato_aod_550*gaussian_column(h+a,h+b,20000,3200);
    double half = 0.5*p.lofted_thickness_m;
    double base = std::max(0.,p.lofted_altitude_m-half), top = p.lofted_altitude_m+half;
    double slab = std::max(0.,std::min(b,top)-std::max(a,base))/(top-base);
    Medium m;
    for (int i=0; i<bands; ++i) {
        float nm = Spectrum::kWavelengthsNm[i];
        double r = dr*rayleigh_depth(nm);
        double gas = o3*ozone[i]+water.v[i]*exponential(2100);
        double aerosol = (pbl*p.pbl_aod_550+background)*std::pow(nm/550,-p.angstrom_alpha);
        double lofted = slab*p.lofted_aod_550*std::pow(nm/550,-p.lofted_angstrom);
        // A power law in absorption/scattering ratio gives the requested
        // derivative at 550 nm while keeping SSA bounded across the NIR.
        auto albedo = [&](float w) {
            if (w==0 || w==1 || p.ssa_spectral_slope==0) return w;
            float exponent = -0.55f*p.ssa_spectral_slope/(w*(1-w));
            return w/(w+(1-w)*std::pow(nm/550,exponent));
        };
        float ssa = albedo(p.ssa_550);
        if (p.legacy_turbidity) {
            // Preserve the original four detector responses at 440/560/600/850 nm.
            float beta = rayleigh_depth(nm)/0.008f;
            float ratio = std::pow(nm/600,-0.8f);
            if (i==1)  { beta = 33.1f; ratio = 1.26f; }
            if (i==4)  { beta = 13.5f; ratio = 1.12f; }
            if (i==5)  { beta = 5.8f;  ratio = 1.f; }
            if (i==10) { beta = 1.8f;  ratio = 0.75f; }
            r = beta*0.008*exponential(8000);
            aerosol = ratio*0.0192*std::max(0.f,sky.turbidity-1)*exponential(1200);
            ssa = 0.9f;
            gas = lofted = 0;
        }
        m.extinction.v[i] = (r+gas+aerosol+lofted)/(b-a);
        m.rayleigh.v[i] = r/(b-a);
        m.aerosol.v[i] = ssa*aerosol/(b-a);
        m.lofted.v[i] = albedo(p.lofted_ssa_550)*lofted/(b-a);
    }
    return m;
}

float hg(float g, float mu) {
    float d = (1-g)*(1-g)+2*g*(1-mu);
    return (1-g*g)/(4*kPi*d*std::sqrt(d));
}

Vec3 phase(const AtmosphereSpec& p, float cosine) {
    float mu = clampf(cosine,-1,1);
    auto double_hg = [&](float g) { return lerpf(hg(p.g_back,mu),hg(g,mu),p.forward_weight); };
    return {3*(1+mu*mu)/(16*kPi),p.legacy_turbidity ? hg(0.76f,mu) : double_hg(p.g_forward),
            double_hg(p.lofted_g_forward)};
}

struct Interval {
    int i;
    float f;
};

Interval interval(float t, int last) {
    int i = std::min(int(t),last-1);
    return {i,t-i};
}

Spectrum mix(const Spectrum& a, const Spectrum& b, float t) {
    Spectrum s;
    for (int i=0; i<bands; ++i) s.v[i] = lerpf(a.v[i],b.v[i],t);
    return s;
}

// Formal solution for a constant source within one traversed shell. Keep
// metre-scale scattering accurate when 1-exp(-tau) would round to zero.
float path_length(float beta, float length, float& trans) {
    float tau = beta*length;
    if (tau<0.001f) {
        float fraction = 1-0.5f*tau;
        trans = 1-tau*fraction;
        return length*fraction;
    }
    trans = std::exp(-tau);
    return (1-trans)/beta;
}

constexpr int transmission_angles = 128;
constexpr int ms_angles = 32;
constexpr int rings = 16;

float solar_cosine(int j) {
    float u = (j-10.f)/(j<10 ? 10 : ms_angles-10);
    return u*std::abs(u)*(u<0 ? 0.25f : 1.f);
}

struct Node {
    float z, horizon;
    Medium above;
    std::array<Spectrum,transmission_angles+1> transmission;
    std::array<Spectrum,ms_angles+1> ms;
    Spectrum sunlight, diffuse;
    Light direct;

    Spectrum to_sun(float mu) const {
        if (mu<horizon) return Spectrum(0);
        float u = std::sqrt(saturate((mu-horizon)/(1-horizon)));
        auto [i,f] = interval(u*transmission_angles,transmission_angles);
        return mix(transmission[i],transmission[i+1],f);
    }
    Spectrum multiple(float mu) const {
        if (mu < -0.25f) return Spectrum(0);
        float u = mu<0 ? 10-20*std::sqrt(-mu) : 10+(ms_angles-10)*std::sqrt(saturate(mu));
        auto [i,f] = interval(std::max(0.f,u),ms_angles);
        return mix(ms[i],ms[i+1],f);
    }
};

// Phase factors are independent of wavelength. Keep their integrals separate
// so the angular resolution of the table never blurs the solar aureole.
struct Column {
    Light rayleigh, aerosol, lofted, multiple, transmission;
    Light radiance(Vec3 phase) const {
        return rayleigh*phase.x+aerosol*phase.y+lofted*phase.z+multiple;
    }
};

struct View {
    int angles = 0, azimuths = 1, rows = 0;
    std::vector<Column> data;

    int offset(int height, int angle, int az) const {
        return ((height*(angles+1)+angle)*azimuths+az);
    }
};

} // namespace

struct Sky::Transport {
    SunSkySpec spec;
    const AtmosphereSpec& p;
    Vec3d anchor;
    Vec3 sun;
    double radius;
    float top, sensor_z;
    std::vector<Node> grid;
    const PluginVTable* plugin = nullptr;
    void* cloud_handle = nullptr;
    View sky, sensor, below_cloud;
    float below_cloud_z = 0;
    Light source;
    float sky_scale;
    Basis sun_frame;
    float cone;

    ~Transport() {
        if (cloud_handle && plugin && plugin->destroy_clouds) plugin->destroy_clouds(cloud_handle);
    }

    Interval height(float z) const {
        auto it = std::upper_bound(grid.begin(),grid.end(),z,[](float h,const Node& n){ return h<n.z; });
        int i = std::clamp(int(it-grid.begin())-1,0,int(grid.size())-2);
        return {i,saturate((z-grid[i].z)/(grid[i+1].z-grid[i].z))};
    }

    Light project(const Spectrum& s) const {
        Vec3 rgb = p.legacy_turbidity ? Vec3{s.v[5],s.v[4],s.v[1]} : s.to_linear_srgb();
        return {rgb,s.nir_850nm()};
    }

    // In D65-relative units a flat visible spectrum projects to white.
    Light illuminate(const Spectrum& s) const {
        return project(s)*source;
    }

    void build_grid() {
        std::vector<float> heights{0,top};
        auto add = [&](float z) {
            if (z>0 && z<top) heights.push_back(z);
        };
        for (int j=1; j<64; ++j) add(top*j*j/(64*64));
        for (float f : {0.88f,0.94f,1.f,1.06f,1.12f}) add(p.pbl_height_m*f);
        if (p.lofted_aod_550>0)
            for (int i=-4; i<=4; ++i) add(p.lofted_altitude_m+p.lofted_thickness_m*i/8);
        if (p.fog_extinction_550>0) add(p.fog_top_z_m);
        add(sensor_z);
        std::sort(heights.begin(),heights.end());
        heights.erase(std::unique(heights.begin(),heights.end()),heights.end());
        grid.resize(heights.size());
        for (size_t i=0; i<grid.size(); ++i) {
            auto& n = grid[i];
            n.z = heights[i];
            double r = radius+n.z;
            n.horizon = -std::sqrt(n.z*(r+radius))/r;
            if (i+1<grid.size()) n.above = medium(spec,n.z,heights[i+1]);
        }
    }

    // Along a spherical chord the distance from the tangent point is
    // sqrt(r²-impact²). Visit both halves for rays grazing the limb.
    template<class F>
    double march(int start, double mu, F step) const {
        double r = radius+grid[start].z, x = r*mu, begin = x;
        double impact2 = r*r-x*x;
        int j = start;
        while (x<0 && j>0) {
            double lower = radius+grid[j-1].z;
            double d = lower*lower-impact2;
            if (j==1 && mu>=grid[start].horizon) d = -1;
            if (d<0) {
                step(j-1,float(-2*x),-begin);
                x = -x;
                break;
            }
            double y = -std::sqrt(d);
            step(--j,float(y-x),0.5*(x+y)-begin);
            x = y;
        }
        if (x<0) return x-begin; // Surface intersection
        for (; j+1<int(grid.size()); ++j) {
            double upper = radius+grid[j+1].z;
            double y = std::sqrt(upper*upper-impact2);
            step(j,float(y-x),0.5*(x+y)-begin);
            x = y;
        }
        return -1;
    }

    void build_transmission(int i) {
        auto& n = grid[i];
        for (int j=0; j<=transmission_angles; ++j) {
            double u = double(j)/transmission_angles;
            double mu = n.horizon+(1-n.horizon)*u*u;
            Spectrum depth(0);
            march(i,mu,[&](int k,float ds,double) {
                for (int b=0; b<bands; ++b) depth.v[b] += ds*grid[k].above.extinction.v[b];
            });
            for (int b=0; b<bands; ++b) n.transmission[j].v[b] = std::exp(-depth.v[b]);
        }
        n.sunlight = n.to_sun(sun.z);
        n.direct = illuminate(n.sunlight)*spec.sun_intensity;
    }

    // Hillaire (2020), doi:10.1111/cgf.14050. Integrate incoming first-order radiance
    // and the response to a unit isotropic field over the same 4π quadrature.
    // The latter is the fraction retained on each subsequent scattering order.
    void build_multiple(int i, int j) {
        float mu_s = solar_cosine(j);
        Spectrum second(0), retained(0);
        double r = radius+grid[i].z;
        for (int a=0; a<rings; ++a) {
            float mu = (2*a+1.f)/rings-1;
            float radial = std::sqrt((1-mu*mu)*(1-mu_s*mu_s));
            Vec3 ph;
            constexpr int azimuths = 24;
            for (int k=0; k<azimuths; ++k)
                ph += phase(p,mu*mu_s+radial*std::cos(kTwoPi*(k+0.5f)/azimuths));
            ph *= 1.f/azimuths;
            Spectrum throughput(1);
            // Ring-mean solar zenith at each shell, including Earth's curvature.
            auto cosine = [&](double distance, double z) {
                return float(mu_s*(r+distance*mu)/(radius+z));
            };
            double ground = march(i,mu,[&](int k,float ds,double midpoint) {
                const auto& m = grid[k].above;
                float local = cosine(midpoint,0.5*(grid[k].z+grid[k+1].z));
                Spectrum solar = mix(grid[k].to_sun(local),grid[k+1].to_sun(local),0.5f);
                for (int b=0; b<bands; ++b) {
                    float t;
                    float w = throughput.v[b]*path_length(m.extinction.v[b],ds,t);
                    float rs = m.rayleigh.v[b], as = m.aerosol.v[b], ls = m.lofted.v[b];
                    second.v[b] += w*solar.v[b]*(rs*ph.x+as*ph.y+ls*ph.z);
                    retained.v[b] += w*(rs+as+ls);
                    throughput.v[b] *= t;
                }
            });
            if (ground>=0) {
                float cosine_s = std::max(0.f,cosine(ground,0));
                Spectrum solar = grid.front().to_sun(cosine_s);
                for (int b=0; b<bands; ++b) {
                    float w = throughput.v[b]*p.surface_albedo.v[b];
                    second.v[b] += w*solar.v[b]*cosine_s*kInvPi;
                    retained.v[b] += w;
                }
            }
        }
        // Sum the geometric series L2 + f L2 + ... with escape/absorption
        // in the denominator. Guard only the lossless, optically thick limit.
        for (int b=0; b<bands; ++b)
            grid[i].ms[j].v[b] = second.v[b]/std::max(0.001f*rings,rings-retained.v[b]);
    }

    // Reverse the atmospheric shell order for elevated sensors.
    void build_column(Column* out, int start, float mu, float alignment, bool upward, double limit_z = -1) const {
        if (!upward && limit_z>0 && grid[start].z>=limit_z) {
            *out = {};
            out->transmission = Light(1);
            return;
        }
        Spectrum trans(1);
        int first = upward ? int(grid.size())-2 : start;
        while (upward && first>=start && grid[first].z>=sensor_z) --first;
        double base = radius+grid[start].z;
        double impact2 = base*base*(1-double(mu)*mu);
        auto distance = [&](int i) {
            if (i==start) return 0.;
            double r = radius+grid[i].z;
            return std::sqrt(r*r-impact2)-base*mu;
        };
        double t = first<start || !upward ? 0 : distance(first+1);
        int j = first;
        Spectrum ray(0), aerosol(0), lofted(0), ms(0);
        while (j>=start && j+1<int(grid.size())) {
            const auto& lo = grid[j];
            const auto& hi = grid[j+1];
            if (!upward && limit_z>0 && lo.z>=limit_z) break;
            bool clamp_top = !upward && limit_z>0 && hi.z>limit_z;
            double upper_z = clamp_top ? limit_z : hi.z;
            double end = clamp_top
                ? std::max(t,std::sqrt((radius+upper_z)*(radius+upper_z)-impact2)-base*mu)
                : distance(upward ? j : j+1);
            float ds = std::abs(end-t);
            float local = (base*sun.z+0.5*(t+end)*alignment)/(radius+0.5*(lo.z+upper_z));
            float mid_frac = clamp_top ? float(0.5*(upper_z-lo.z)/std::max(1e-3,double(hi.z-lo.z))) : 0.5f;
            Spectrum solar = mix(lo.to_sun(local),hi.to_sun(local),mid_frac);
            Spectrum diffuse = mix(lo.multiple(local),hi.multiple(local),mid_frac);
            const auto& m = lo.above;
            for (int b=0; b<bands; ++b) {
                float attenuation;
                float w = trans.v[b]*path_length(m.extinction.v[b],ds,attenuation);
                float direct = w*solar.v[b];
                ray.v[b] += direct*m.rayleigh.v[b];
                aerosol.v[b] += direct*m.aerosol.v[b];
                lofted.v[b] += direct*m.lofted.v[b];
                ms.v[b] += w*diffuse.v[b]*(m.rayleigh.v[b]+m.aerosol.v[b]+m.lofted.v[b]);
                trans.v[b] *= attenuation;
            }
            if (clamp_top) break;
            j += upward ? -1 : 1;
            t = end;
        }
        Column& col = *out;
        col.rayleigh = illuminate(ray)*sky_scale;
        col.aerosol = illuminate(aerosol)*sky_scale;
        col.lofted = illuminate(lofted)*sky_scale;
        col.multiple = illuminate(ms)*sky_scale;
        Light tr = project(trans);
        col.transmission = {clamp(tr.rgb,0,1),tr.nir};
    }

    void build_view(View& view, bool upward, Vec3 eye, int rows, int threads, double limit_z = -1) {
        view.rows = rows;
        view.data.resize(rows*(view.angles+1)*view.azimuths);
        parallel_for(rows*(view.angles+1)*view.azimuths,threads,[&](int index) {
            int az = index%view.azimuths;
            int i = index/view.azimuths/(view.angles+1), j = index/view.azimuths%(view.angles+1);
            float u = view.angles ? float(j)/view.angles : 0;
            float mu = view.angles ? u*u : saturate(eye.z);
            float alignment = upward ? dot(eye,sun) : mu*sun.z;
            if (view.azimuths>1)
                alignment += std::sqrt((1-mu*mu)*(1-sun.z*sun.z))*(2.f*az/(view.azimuths-1)-1);
            build_column(&view.data[view.offset(i,j,az)],i,mu,alignment,upward,limit_z);
        });
    }

    Transport(const SunSkySpec& s, const CameraSpec& camera, const AABB& bounds, Vec3d origin,
              Vec3 light, Light incident, int threads, const World*, bool, float disk_cone)
        : spec(s), p(spec.atmosphere), anchor(origin), sun(light), radius(earth+p.site_elevation_m),
          top(top_asl-p.site_elevation_m), sensor_z(std::min(top,float(camera.sensor_altitude_m-p.site_elevation_m))),
          source(incident), sky_scale(s.sky_intensity), sun_frame(Basis::from_normal(sun)), cone(disk_cone) {
        validate(p);
        anchor.z -= p.datum_z_m;
        build_grid();
        int n = grid.size();
        if (!threads) threads = std::max(1u,std::thread::hardware_concurrency());
        parallel_for(n,threads,[&](int i) { build_transmission(i); });
        parallel_for(n*(ms_angles+1),threads,[&](int i) { build_multiple(i/(ms_angles+1),i%(ms_angles+1)); });
        for (auto& node : grid) node.diffuse = node.multiple(sun.z);

        float z_max = float(anchor.z)+std::max(0.f,bounds.valid() ? bounds.max.z : 0);
        if (camera.sensor_altitude_m<=0) z_max = std::max(z_max,float(camera.position.z-p.datum_z_m));
        if (p.fog_extinction_550>0) z_max = std::max(z_max,p.fog_top_z_m);
        int rows = height(z_max).i+2;
        sky.angles = 96;
        if (sun.z<0.22f) sky.azimuths = 9;
        build_view(sky,false,{},rows,threads);
        if (camera.sensor_altitude_m>0) {
            sensor.angles = camera.orthographic ? 0 : 64;
            build_view(sensor,true,normalize(camera.position-camera.look_at).to_float(),rows,threads);
        }

        if (p.has_clouds()) {
            ensure_plugin("science");
            plugin = active_plugin();
            if (plugin && plugin->create_clouds) {
                bool has_cumulus = p.cumulus_coverage>0 && p.cumulus_od>0;
                float cum_base = p.cumulus_altitude_m>0 ? p.cumulus_altitude_m : 1600.f;
                float cum_thick = p.cumulus_thickness_m>0 ? p.cumulus_thickness_m : std::max(450.f,3.2f*p.cumulus_scale_m);
                below_cloud_z = has_cumulus ? cum_base : std::max(0.f,p.cirrus_altitude_m-250.f);
                if (below_cloud_z>0) {
                    below_cloud.angles = sky.angles;
                    below_cloud.azimuths = sky.azimuths;
                    build_view(below_cloud,false,{},rows,threads,below_cloud_z);
                }
                float mid_cloud_z = has_cumulus ? (cum_base+0.45f*cum_thick) : p.cirrus_altitude_m;
                Light sun_at_cloud = clear_direct({anchor.x,anchor.y,mid_cloud_z});
                // Integrate true hemispherical-mean sky radiance at cloud altitude
                // (not just the dark zenith pixel) so shaded cloud undersides get real sky fill.
                auto hc = height(below_cloud_z);
                Light sky_at_cloud;
                constexpr int kHemiSamples = 32;
                for (int k=0; k<kHemiSamples; ++k) {
                    float mu = (k+0.5f)/float(kHemiSamples);
                    float sin_t = std::sqrt(std::max(0.f,1-mu*mu));
                    float phi = k*2.39996323f;
                    Vec3 d{sin_t*std::cos(phi),sin_t*std::sin(phi),mu};
                    float align = dot(d,sun);
                    Vec3 ph = phase(p,align);
                    Column c0, c1;
                    build_column(&c0,hc.i,mu,align,false);
                    build_column(&c1,hc.i+1,mu,align,false);
                    Light r0 = c0.radiance(ph), r1 = c1.radiance(ph);
                    Light r = r0*(1-hc.f)+r1*hc.f;
                    sky_at_cloud += Light(vmax(r.rgb,Vec3(0)),std::max(0.f,r.nir))*(1.f/float(kHemiSamples));
                }
                cloud_handle = plugin->create_clouds(&p, anchor, sun, sun_at_cloud.rgb, sun_at_cloud.nir,
                                                     sky_at_cloud.rgb, sky_at_cloud.nir);
            }
        }
    }

    Vec3d local(Vec3d pos) const {
        return {pos.x-anchor.x,pos.y-anchor.y,pos.z};
    }

    // Evaluate the angular basis after interpolation. Sampling in sqrt(mu)
    // resolves the long paths near the horizon.
    void view_segment_table(const View& view, Vec3d pos, Vec3 dir, bool upward, Light& result, Light& weight) const {
        Vec3 outward = upward ? -dir : dir;
        float mu = saturate(outward.z);
        auto h = height(pos.z);
        if (h.i+1>=view.rows) h = {view.rows-2,1};
        auto a = view.angles ? interval(std::sqrt(mu)*view.angles,view.angles) : Interval{0,0};
        Interval az{0,0};
        if (view.azimuths>1) {
            float horizontal = std::sqrt(std::max(1e-12f,(1-mu*mu)*(1-sun.z*sun.z)));
            float cosine = (dot(dir,sun)-mu*sun.z)/horizontal;
            az = interval(saturate(0.5f+0.5f*cosine)*(view.azimuths-1),view.azimuths-1);
        }
        Vec3 ph = phase(p,dot(dir,sun));
        Light path, tr;
        for (int y=0; y<2; ++y) for (int x=0; x<=(view.angles>0); ++x)
            for (int k=0; k<=(view.azimuths>1); ++k) {
                float w = (y ? h.f : 1-h.f)*(x ? a.f : 1-a.f)*(k ? az.f : 1-az.f);
                const auto& col = view.data[view.offset(h.i+y,a.i+x,az.i+k)];
                path += col.radiance(ph)*w;
                tr += col.transmission*w;
            }
        result += weight*Light(vmax(path.rgb,Vec3(0)),path.nir);
        weight *= tr;
    }

    void view_segment(Vec3d pos, Vec3 dir, bool upward, Light& result, Light& weight) const {
        view_segment_table(upward ? sensor : sky,pos,dir,upward,result,weight);
    }

    float fog_patch(Vec3d pos) const {
        if (p.fog_patchiness<=0) return 1;
        float n = fbm({float(pos.x/65),float(pos.y/65),6.24f},3);
        float pool = saturate(float(-pos.z)/p.fog_falloff_m);
        return lerpf(1,clampf(1+2.8f*n+pool,0.08f,2.5f),p.fog_patchiness);
    }

    // A truncated exponential, continuous at the inversion and normalized
    // to the specified extinction at ground level.
    float fog_to_sun(Vec3d pos) const {
        if (p.fog_extinction_550<=0 || pos.z>=p.fog_top_z_m) return 1;
        float mu = std::max(0.005f,sun.z), h = p.fog_falloff_m;
        float z = std::max(0.,pos.z), cut = std::exp(-p.fog_top_z_m/h);
        float column = (h*(std::exp(-z/h)-cut)-(p.fog_top_z_m-z)*cut)/(1-cut)+std::max(0.,-pos.z);
        Vec3d mid = pos+Vec3d(sun)*(0.5*std::min(double(h),p.fog_top_z_m-pos.z)/mu);
        return std::exp(-p.fog_extinction_550*column*fog_patch(mid)/mu);
    }

    int fog_steps(double length, Vec3 dir) const {
        float density = std::abs(dir.z)*2/p.fog_falloff_m+(p.fog_patchiness>0 ? .05f : 0);
        return int(clampf(std::ceil(length*density),1,128));
    }

    float fog_density(Vec3d pos, float z) const {
        float cut = std::exp(-p.fog_top_z_m/p.fog_falloff_m);
        float rho = (std::exp(-std::max(0.f,z)/p.fog_falloff_m)-cut)/(1-cut);
        return p.fog_extinction_550*saturate(rho)*fog_patch(pos);
    }

    void finite(Vec3d from, Vec3 dir, float length, Light& result, Light& weight) const {
        if (length<=0) return;
        Spectrum tr(1), path(0);
        Vec3 ph = phase(p,dot(dir,sun));
        float fog_phase = hg(p.fog_g_forward,clampf(dot(dir,sun),-1,1));
        double end = length;
        if (dir.z<0) {
            if (from.z+end*dir.z>=top) return;
            if (from.z>top) {
                double skip = (top-from.z)/dir.z;
                from = from+Vec3d(dir)*skip;
                end -= skip;
            }
        } else if (from.z>=top) return;
        else if (dir.z>0) end = std::min(end,(top-from.z)/dir.z);

        double t = 0;
        int j = height(from.z).i;
        if (dir.z<0 && j>0 && from.z<=grid[j].z) --j;
        while (t<end) {
            double boundary = end;
            if (dir.z>0 && j+2<int(grid.size())) boundary = std::min(end,(grid[j+1].z-from.z)/dir.z);
            if (dir.z<0 && j>0) boundary = std::min(end,(grid[j].z-from.z)/dir.z);
            const auto& lo = grid[j];
            const auto& hi = grid[j+1];
            const auto& m = lo.above;
            bool fog = p.fog_extinction_550>0 && lo.z<p.fog_top_z_m;
            int steps = fog ? fog_steps(boundary-t,dir) : 1;
            float ds = (boundary-t)/steps;
            for (int i=0; i<steps && ds>0; ++i) {
                Vec3d pos = from+Vec3d(dir)*(t+(i+0.5)*ds);
                float f = saturate((pos.z-lo.z)/(hi.z-lo.z));
                float droplets = fog ? fog_density(pos,pos.z) : 0;
                float shadow = fog_to_sun(pos);
                for (int b=0; b<bands; ++b) {
                    float attenuation;
                    float w = tr.v[b]*path_length(m.extinction.v[b]+droplets,ds,attenuation);
                    float solar = lerpf(lo.sunlight.v[b],hi.sunlight.v[b],f)*shadow;
                    float diffuse = lerpf(lo.diffuse.v[b],hi.diffuse.v[b],f);
                    float r = m.rayleigh.v[b], a = m.aerosol.v[b], l = m.lofted.v[b];
                    path.v[b] += w*(solar*(r*ph.x+a*ph.y+l*ph.z+droplets*fog_phase)
                                   +diffuse*(r+a+l+droplets));
                    tr.v[b] *= attenuation;
                }
            }
            t = boundary;
            if (t>=end) break;
            j += dir.z>0 ? 1 : -1;
        }
        Light radiance = illuminate(path);
        result += weight*Light(vmax(radiance.rgb,Vec3(0)),radiance.nir)*sky_scale;
        Light transmission = project(tr);
        weight *= Light(clamp(transmission.rgb,0,1),transmission.nir);
    }

    Light clear_direct(Vec3d world) const {
        auto [i,f] = height(world.z);
        Light light = grid[i].direct*(1-f)+grid[i+1].direct*f;
        light.rgb = vmax(light.rgb,Vec3(0));
        light *= Light(fog_to_sun(world));
        return light;
    }

    Light clear_dome(Vec3d world, Vec3 dir) const {
        Light result, weight(1);
        if (p.fog_extinction_550>0 && world.z<p.fog_top_z_m) {
            double distance = (p.fog_top_z_m-world.z)/std::max(0.002f,dir.z);
            finite(world,dir,distance,result,weight);
            world = world+Vec3d(dir)*distance;
            world.z = p.fog_top_z_m;
        }
        view_segment(world,dir,false,result,weight);
        return result*lerpf(0.42f,1.f,smoothstep(-0.09f,0.02f,dir.z));
    }

    void below_cloud_dome(Vec3d world, Vec3 dir, Light& path, Light& tr) const {
        path = {};
        tr = Light(1);
        if (below_cloud.data.empty() || world.z>=below_cloud_z) return;
        if (p.fog_extinction_550>0 && world.z<p.fog_top_z_m) {
            double target = std::min(double(p.fog_top_z_m),double(below_cloud_z));
            double distance = (target-world.z)/std::max(0.002f,dir.z);
            finite(world,dir,distance,path,tr);
            world = world+Vec3d(dir)*distance;
            world.z = target;
            if (world.z>=below_cloud_z) {
                path = path*lerpf(0.42f,1.f,smoothstep(-0.09f,0.02f,dir.z));
                return;
            }
        }
        view_segment_table(below_cloud,world,dir,false,path,tr);
        path = path*lerpf(0.42f,1.f,smoothstep(-0.09f,0.02f,dir.z));
    }

    void clear_sensor_segment(Vec3d world, Vec3 dir, Light& result, Light& weight) const {
        double split = p.fog_extinction_550>0 ? p.fog_top_z_m : 0;
        double distance = std::max(0.,std::min(double(sensor_z),split)-world.z)/std::max(0.002f,-dir.z);
        Vec3d start = world-Vec3d(dir)*distance;
        if (start.z<sensor_z) view_segment(start,dir,true,result,weight);
        if (distance>0) finite(start,dir,distance,result,weight);
    }

    // Approximate hemispherical upward escape using the forward hemisphere
    // of each normalized HG lobe. Tdiff = exp(-tau_loss) - Tdir. The PSF
    // redistributes only Tdiff/(Tdir+Tdiff) of the acquired signal.
    Light adjacency(Vec3 dir) const {
        if (p.adjacency_strength==0 || sensor_z<=0) return {};
        auto forward = [&](float g) {
            auto hemisphere = [](float x) {
                if (std::abs(x)<1e-4f) return 0.5f;
                return (1+x)/(2*x)*(1-(1-x)/std::sqrt(1+x*x));
            };
            return lerpf(hemisphere(p.g_back),hemisphere(g),p.forward_weight);
        };
        float a = forward(p.g_forward), l = forward(p.lofted_g_forward);
        Spectrum depth(0), back(0);
        float z = std::max(0.,anchor.z);
        double r = radius+z, mu = saturate(-dir.z);
        double impact2 = r*r*(1-mu*mu), x = r*mu;
        for (size_t i=height(z).i; i+1<grid.size() && grid[i].z<sensor_z; ++i) {
            const auto& m = grid[i].above;
            double upper = radius+grid[i+1].z;
            double y = std::sqrt(upper*upper-impact2);
            for (int b=0; b<bands; ++b) {
                float forward_scatter = 0.5f*m.rayleigh.v[b]+a*m.aerosol.v[b]+l*m.lofted.v[b];
                depth.v[b] += (y-x)*forward_scatter;
                back.v[b] += (y-x)*(m.rayleigh.v[b]+m.aerosol.v[b]+m.lofted.v[b]-forward_scatter);
            }
            x = y;
        }
        for (int b=0; b<bands; ++b) {
            // Diffuse light returned by the atmosphere can reflect again
            // from the surrounding landscape, with geometric gain 1/(1-rho R).
            float returned = (1-std::exp(-back.v[b]))*p.surface_albedo.v[b];
            depth.v[b] = p.adjacency_strength*(1-std::exp(-depth.v[b])*(1-returned));
        }
        Light fraction = project(depth);
        return {clamp(fraction.rgb,0,1),fraction.nir};
    }
};

Sky::Sky(const SunSkySpec& spec, const CameraSpec& camera, const AABB& bounds, Vec3d anchor, int threads,
         const World* world, bool spectral_nir) {
    float el = deg_to_rad(spec.sun_elevation_deg), az = deg_to_rad(spec.sun_azimuth_deg);
    sun = {std::cos(el)*std::cos(az),std::cos(el)*std::sin(az),std::sin(el)};
    frame = Basis::from_normal(sun);
    float s = std::sin(0.5f*deg_to_rad(clampf(spec.sun_angular_radius_deg,0.001f,89.f)));
    cone = 2*s*s;
    pdf = 1/(kTwoPi*cone);
    source = {spec.atmosphere.legacy_turbidity ? Vec3{5.8f,5.75f,5.6f} : Vec3(5.75f),4.35f};
    transport = std::make_unique<Transport>(spec,camera,bounds,anchor,sun,source,threads,world,spectral_nir,cone);
    if (spec.atmosphere.legacy_turbidity && !transport->cloud_handle)
        air = dome({},normalize(Vec3{-sun.y,sun.x,0.08f}));
}

Sky::~Sky() = default;

Spectrum Sky::transmittance(float z, float mu) const {
    const auto& t = *transport;
    auto [i,f] = t.height(z);
    return mix(t.grid[i].to_sun(mu),t.grid[i+1].to_sun(mu),f);
}

Spectrum Sky::multiple_scattering(float z, float mu_s) const {
    const auto& t = *transport;
    auto [i,f] = t.height(z);
    return mix(t.grid[i].multiple(mu_s),t.grid[i+1].multiple(mu_s),f);
}

Light Sky::direct(Vec3 pos, Vec3 dir, bool, bool) const {
    const auto& t = *transport;
    Vec3d world = t.anchor+Vec3d(pos);
    Light light = t.clear_direct(world);
    if (t.cloud_handle && t.plugin && t.plugin->cloud_direct) {
        float tr = 1.f;
        t.plugin->cloud_direct(t.cloud_handle, {pos.x, pos.y, float(world.z)}, dir, &tr);
        light = light * tr;
    }
    return light;
}

Light Sky::dome(Vec3 pos, Vec3 dir, Rng* rng, bool) const {
    const auto& t = *transport;
    Vec3d world = t.anchor+Vec3d(pos);
    Light clear = t.clear_dome(world,dir);
    if (t.cloud_handle && t.plugin && t.plugin->cloud_volume) {
        Vec3 rgb{}, tr_rgb{1,1,1};
        float nir = 0, tr_nir = 1;
        t.plugin->cloud_volume(t.cloud_handle, {pos.x, pos.y, float(world.z)}, dir, INFINITY, rng,
                               &rgb, &nir, &tr_rgb, &tr_nir);
        if (!t.below_cloud.data.empty() && world.z<t.below_cloud_z && dir.z>-0.02f) {
            Light near_path, near_tr(1);
            t.below_cloud_dome(world,dir,near_path,near_tr);
            Light far_sky{vmax(clear.rgb-near_path.rgb,Vec3(0)),std::max(0.f,clear.nir-near_path.nir)};
            return Light{near_path.rgb+near_tr.rgb*rgb+far_sky.rgb*tr_rgb,
                         near_path.nir+near_tr.nir*nir+far_sky.nir*tr_nir};
        }
        return Light{rgb + clear.rgb * tr_rgb, nir + clear.nir * tr_nir};
    }
    return clear;
}

void Sky::segment(Vec3 from, Vec3 to, Vec3 dir, Light& result, Light& weight, Rng* rng) const {
    const auto& t = *transport;
    float distance = dot(to-from,dir);
    if (t.cloud_handle && t.plugin && t.plugin->cloud_volume && distance > 0) {
        Vec3 rgb{}, tr_rgb{1,1,1};
        float nir = 0, tr_nir = 1;
        t.plugin->cloud_volume(t.cloud_handle, {from.x, from.y, float(from.z + t.anchor.z)}, dir, distance, rng,
                               &rgb, &nir, &tr_rgb, &tr_nir);
        result += weight * Light{rgb, nir};
        weight *= Light{tr_rgb, tr_nir};
    }
    if (!t.p.legacy_turbidity) {
        t.finite(t.anchor+Vec3d(from),dir,distance,result,weight);
    } else if (t.spec.haze_density>0 && distance>0) {
        Light trans = attenuation(Light({0.86f,1,1.24f},0.65f)*(t.spec.haze_density*distance));
        result += weight*(Light(1)-trans)*(air*0.65f+dome(from,dir)*0.35f);
        weight *= trans;
    }
}

CloudGuide Sky::cloud_guide(Vec3 eye, Vec3 dir, float distance) const {
    const auto& t = *transport;
    if (!t.cloud_handle || !t.plugin || !t.plugin->cloud_guide) return {};
    eye.z += float(t.anchor.z);
    if (t.sensor_z>0 && dir.z<0 && std::isfinite(distance)) {
        float extra = (t.sensor_z-eye.z)/(-dir.z);
        distance += extra;
        eye -= dir*extra;
    }
    CloudGuide g{};
    t.plugin->cloud_guide(t.cloud_handle, eye, dir, distance, &g.albedo, &g.normal, &g.opacity);
    return g;
}

void Sky::sensor_segment(Vec3 hit, Vec3 dir, Light& result, Light& weight, Rng* rng) const {
    const auto& t = *transport;
    Vec3d world = t.anchor+Vec3d(hit);
    if (world.z>=t.sensor_z) return;
    if (t.cloud_handle && t.plugin && t.plugin->cloud_volume) {
        // Split clear-sky transfer at the cloud layer so Rayleigh airlight above
        // the cloud remains in front of the cloud rather than being occluded by it.
        float cloud_z = t.p.cumulus_coverage>0 && t.p.cumulus_od>0
            ? (t.p.cumulus_altitude_m>0 ? t.p.cumulus_altitude_m : 1600.f) +
              0.5f*(t.p.cumulus_thickness_m>0 ? t.p.cumulus_thickness_m : std::max(450.f,3.2f*t.p.cumulus_scale_m))
            : t.p.cirrus_altitude_m;
        cloud_z = clampf(cloud_z,float(world.z),t.sensor_z);
        double denom = std::max(.002f,-dir.z);
        double d_all = (t.sensor_z-world.z)/denom;
        double d_below = (cloud_z-world.z)/denom;
        Vec3d cloud_world = world-Vec3d(dir)*d_below;
        Light above_path, above_weight(1), below_path, below_weight(1);
        if (cloud_world.z<t.sensor_z) t.clear_sensor_segment(cloud_world,dir,above_path,above_weight);
        if (d_below>0) t.finite(cloud_world,dir,float(d_below),below_path,below_weight);
        Vec3 start = {float(hit.x - dir.x * d_all), float(hit.y - dir.y * d_all), t.sensor_z};
        Vec3 rgb{}, tr_rgb{1,1,1};
        float nir = 0, tr_nir = 1;
        t.plugin->cloud_volume(t.cloud_handle, start, dir, float(d_all), rng, &rgb, &nir, &tr_rgb, &tr_nir);
        Light cloud_tr{tr_rgb, tr_nir};
        result += weight*(above_path + above_weight*(Light{rgb, nir} + cloud_tr*below_path));
        weight *= above_weight*cloud_tr*below_weight;
        return;
    }
    t.clear_sensor_segment(world,dir,result,weight);
}

void Sky::sensor_metadata(Vec3 dir, float pitch, RenderResult& out) const {
    Light path, weight(1);
    // A cloud over the swath centre is part of the scene. Subtracting its
    // radiance as airlight would black out the entire calibrated mosaic.
    const auto& t = *transport;
    if (t.anchor.z<t.sensor_z) t.clear_sensor_segment(t.anchor,dir,path,weight);
    out.path_rgb = path.rgb;
    out.path_nir = path.nir;
    // Irradiance on a horizontal white reference, integrated independently
    // of the tile's land use. Equal-area samples on the projected sky disk
    // include the cosine and 1/pi factors of a Lambertian panel.
    Light panel = t.clear_direct(t.anchor)*(std::max(0.f,sun.z)*kInvPi);
    constexpr int samples = 128;
    for (int i=0; i<samples; ++i) {
        float r2 = (i+.5f)/samples, phi = i*2.39996323f;
        Vec3 d{std::sqrt(r2)*std::cos(phi),std::sqrt(r2)*std::sin(phi),std::sqrt(1-r2)};
        panel += t.clear_dome(t.anchor,d)*(1.f/samples);
    }
    panel *= weight;
    out.panel_radiance = {panel.rgb,panel.nir};
    Light fraction = transport->adjacency(dir);
    out.adjacency_rgb = fraction.rgb;
    out.adjacency_nir = fraction.nir;
    out.gsd_m = pitch;
    if (pitch>0) out.adjacency_sigma_pixels = transport->p.adjacency_radius_m/pitch;
}

Light Sky::incident(Vec3 pos) const {
    constexpr int samples = 128;
    constexpr float neighbourhood = 400; // wide enough that the shadow of one cloud does not set the reading
    Rng rng(uint64_t{7});
    Light card;
    for (int i=0; i<samples; ++i) {
        float r2 = (i+.5f)/samples, phi = i*2.39996323f;
        Vec3 spot = pos+Vec3{std::cos(phi*1.7f),std::sin(phi*1.7f),0}*(neighbourhood*std::sqrt(r2));
        Vec3 d{std::sqrt(r2)*std::cos(phi),std::sqrt(r2)*std::sin(phi),std::sqrt(1-r2)};
        card += dome(spot,d,&rng)*(1.f/samples);
        if (sun.z>0) card += direct(spot,sun)*(sun.z*kInvPi/samples);
    }
    return card;
}

} // namespace render
} // namespace sierra
