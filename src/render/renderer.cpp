#include "bsdf.hpp"
#include "output.hpp"
#include "smoke.hpp"
#include "volumes.hpp"
#include "sierra/dataset.hpp"

#include <OpenImageDenoise/oidn.hpp>
#define STBIW_ZLIB_COMPRESS sierra::render::deflate_blocks
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include <stb_image_write.h>

#include <atomic>
#include <chrono>
#include <fstream>
#include <thread>

namespace sierra {
namespace {
using namespace render;

inline float lwir_radiance(float kelvin) {
    float k = std::max(150.f, kelvin);
    return 1.f / std::max(1e-8f, std::exp(1308.f / k) - 1.f);
}

inline float lwir_kelvin(float radiance) {
    return 1308.f / std::log(1.f + 1.f / std::max(1e-8f, radiance));
}

float power_weight(float a, float b) {
    return square(a)/(square(a)+square(b));
}

float epsilon(Vec3 p) {
    return std::max(2e-6f, 6*std::numeric_limits<float>::epsilon()*max_component(abs_v(p)));
}

float radical_inverse(uint32_t index) {
    float result = 0;
    for (float place=0.5f; index; index>>=1, place*=0.5f)
        result += float(index&1)*place;
    return result;
}

struct Projection {
    Basis axes;
    Vec3d anchor;
    float focus;
    Vec2 center, scale;
    std::vector<Vec2> slopes;
    float standoff = 0, advance = 0, eye_offset = 0;

    // The calibration maps a ray to a detector location. Invert that map
    // before tracing so radiance, depth and object IDs see identical optics.
    static Vec2 undistort(Vec2 p, const std::array<float,5>& coefficients) {
        auto [k1,k2,p1,p2,k3] = coefficients;
        double x = p.x, y = p.y;
        for (int i=0; i<16; ++i) {
            double r2 = x*x+y*y;
            double f = 1+r2*(k1+r2*(k2+r2*k3));
            double u = x*f+2*p1*x*y+p2*(r2+2*x*x)-p.x;
            double v = y*f+2*p2*x*y+p1*(r2+2*y*y)-p.y;
            double df = 2*(k1+r2*(2*k2+3*r2*k3));
            double a = f+x*x*df+2*p1*y+6*p2*x;
            double b = x*y*df+2*(p1*x+p2*y);
            double c = f+y*y*df+2*p2*x+6*p1*y;
            double det = a*c-b*b;
            if (!(a>0 && det>1e-10)) break;
            if (std::abs(u)+std::abs(v)<1e-9) return {float(x),float(y)};
            x -= (c*u-b*v)/det;
            y -= (a*v-b*u)/det;
        }
        throw std::invalid_argument("Lens distortion is not invertible over this field of view");
    }

    explicit Projection(const CameraSpec& camera) {
        Vec3d delta = camera.look_at-camera.position;
        double distance = length(delta);
        axes.normal = normalize(delta).to_float();
        Vec3 right = cross(axes.normal,camera.up);
        axes.tangent = length_sq(right)>1e-10f ? normalize(right) : Basis::from_normal(axes.normal).tangent;
        axes.bitangent = cross(axes.tangent,axes.normal);
        focus = camera.focus_dist > 0 ? camera.focus_dist : float(distance);
        Vec2 dimensions{float(camera.width),float(camera.height)};
        center = dimensions*camera.principal_point;
        auto focal = camera.focal_length_px();
        if (camera.orthographic) {
            scale = Vec2(camera.gsd_meters > 0 ? camera.gsd_meters : float(distance / focal.y));
            center = dimensions*.5f;
        } else {
            scale = {1/focal.x,1/focal.y};
            if (!(scale.x>0 && scale.y>0 && std::isfinite(scale.x) && std::isfinite(scale.y)))
                throw std::invalid_argument("Invalid focal length");
        }
        if (!camera.orthographic && camera.distortion!=std::array<float,5>{}) {
            // Solve once at pixel boundaries, then integrate within each
            // curved footprint with the same subpixel sequence as a pinhole.
            slopes.reserve(size_t(camera.width+1)*(camera.height+1));
            for (int y=0; y<=camera.height; ++y) for (int x=0; x<=camera.width; ++x)
                slopes.push_back(undistort((Vec2(float(x),float(y))-center)*scale,camera.distortion));
        }
        bool distant = camera.orthographic || camera.sensor_altitude_m > 0 || distance > 1000;
        anchor = distant ? camera.look_at : camera.position;
    }

    struct Ray {
        Vec3 origin, dir, eye;
        float skipped = 0, falloff = 1;
    };

    // The ray through a point of a pixel and a point of the lens.
    Ray aim(const CameraSpec& camera, int x, int y, float u, float v, Vec2 lens = {}) const {
        Ray ray;
        Vec3 at = offset(x,y,u,v,camera.width);
        ray.falloff = camera.vignette && !camera.orthographic ? 1/square(1+length_sq(at)) : 1;
        ray.origin = -axes.normal*standoff;
        ray.dir = axes.normal;
        if (camera.orthographic) {
            ray.origin += at;
        } else {
            if (lens.x!=0 || lens.y!=0) {
                Vec3 shift = axes.tangent*lens.x+axes.bitangent*lens.y;
                ray.origin += shift;
                at -= shift/focus;
            }
            ray.origin += at*advance;
            ray.dir += at;
            ray.skipped = advance*length(ray.dir);
            ray.dir = normalize(ray.dir);
        }
        ray.eye = ray.origin-ray.dir*(ray.skipped+eye_offset);
        return ray;
    }

    Vec3 offset(int x, int y, float u, float v, int width) const {
        if (slopes.empty())
            return axes.tangent*((x+u-center.x)*scale.x)+axes.bitangent*((center.y-y-v)*scale.y);
        auto a = slopes.data()+size_t(y)*(width+1)+x;
        if (u==0 && v==0) return axes.tangent*a->x-axes.bitangent*a->y;
        auto b = a+width+1;
        auto slope = (a[0]*(1-u)+a[1]*u)*(1-v)+(b[0]*(1-u)+b[1]*u)*v;
        return axes.tangent*slope.x-axes.bitangent*slope.y;
    }

    void set_plane(const CameraSpec& camera, const AABB& bounds, bool physical) {
        // Project the entire BVH onto the optical axis. Construct ray origins
        // directly on its near plane so no float ray ever needs to span orbit.
        float near = bounds.valid() ? 0.5f*dot(abs_v(axes.normal),bounds.extent())
                                      -dot(axes.normal,bounds.center()) : 0;
        standoff = std::max(0.f,near)+1;
        if (!camera.orthographic) {
            double distance = length(camera.position-anchor);
            standoff = std::min(standoff,float(distance));
            advance = float(distance)-standoff;
        } else if (physical && camera.sensor_altitude_m<=0) {
            // Parallel rays launch beside the BVH for precision. Their air
            // column still starts at the physical camera plane.
            eye_offset = float(length(camera.position-anchor))-standoff;
        }
    }
};

// What the denoiser is told about a pixel. Water and glass have hardly any features of their own, so there it follows
// the light to the first surface that scatters it. The labels in RenderResult keep describing the interface.
struct Guide {
    Vec3 albedo, normal;
};

// A film of bubbles on water, which scatters light like wet paint.
void show_foam(EvaluatedSurface& s) {
    s.mat_class = MaterialClass::OpaqueDielectric;
    s.albedo = Vec3{1,.992f,.968f}*s.coat_roughness;
    s.nir_reflectance = .62f*s.coat_roughness;
    s.transmittance = {};
    s.nir_transmittance = 0;
    s.coat_weight = s.subsurface = 0;
    s.roughness = .42f; // wet bubbles glisten, far more softly than the water between them
}

struct Foreground {
    Light radiance;
    float transmittance = 0;
};

template<bool flood, bool particles>
struct Tracer {
    const World& world;
    const Sky& sky;
    const RenderOptions& opts;
    const DirectionalAlbedo& energy;
    bool sensor;
    const Media* media;
    const SmokeLayer* smoke;
    Foreground* foreground;
    CloudGuide* guides;
    std::vector<Guide>* seen;
    uint64_t rays = 0;
    std::vector<uint32_t> ids{};
    std::unordered_map<uint32_t, uint32_t> projected{};

    static constexpr float infinity = std::numeric_limits<float>::infinity();

    // What solid objects let through. Panes of glass filter.
    Light visibility(Vec3 origin, Vec3 dir, float limit = infinity) {
        Light throughput(1);
        for (int i=0; i<16; ++i) {
            Hit h;
            ++rays;
            if (!world.intersect(origin,dir,h,epsilon(origin),limit)) return throughput;
            limit -= h.distance;
            if (h.surface.mat_class != MaterialClass::ThinGlass) return {};
            auto pane = interface(h,-dir);
            throughput *= pane.filter*(1-pane.reflection);
            origin = h.position-h.normal*h.offset;
        }
        return {};
    }

    Light sunlight(Vec3 p, Vec3 dir, bool cached = false) {
        Light light = sky.direct(p,dir,cached)*visibility(p,dir);
        return smoke ? light*smoke->sun_at(p) : light;
    }

    Light skylight(Vec3 p, Vec3 dir, Rng& rng) {
        Light light = sky.dome(p,dir,&rng,true)*visibility(p,dir);
        return smoke ? light*smoke->sky_at(p) : light;
    }

    Light local_lighting(const Hit& hit, Vec3 view, Rng& rng) {
        return media->illuminate(hit.position,rng,[&](Vec3 dir, float distance, float radius) -> Light {
            // Broaden the GGX lobe by the source's angular radius. Evaluating
            // an infinitesimal point on a wet film produces singular glints.
            Hit lit = hit;
            float spread = std::sqrt(clampf(.5f*radius/distance,.001f,1));
            lit.surface.coat_roughness = std::max(lit.surface.coat_roughness,spread);
            lit.surface.roughness = std::max(lit.surface.roughness,spread);
            Light reflected = Bsdf(lit,view,energy).evaluate(dir).weight;
            if (reflected.peak()<=0) return {};
            float side = dot(dir,hit.normal)>0 ? 1 : -1;
            return reflected*visibility(hit.position+hit.normal*(side*hit.offset),dir,distance);
        });
    }

    Light downwelling(Vec3 p, Vec3 n, float ior, Rng& rng) {
        // Cosine sampling integrates sky irradiance divided by pi. Snell's
        // solid-angle Jacobian cancels the refracted cosine in irradiance.
        auto entry = [&](Vec3 d) {
            return 1 - dielectric(n,d,1/ior).reflection;
        };
        Vec3 diffuse = Basis::from_normal(n).to_world(rng.cosine_hemisphere());
        Light incident;
        if (diffuse.z>0)
            incident = skylight(p,diffuse,rng)*entry(diffuse);
        Vec3 sun = sky.sample(rng);
        float cosine = dot(n,sun);
        if (sun.z>0 && cosine>0)
            incident += sunlight(p,sun)*(cosine*kInvPi*entry(sun));
        return incident;
    }

    // Thermal is returned as window radiance.
    Light trace(Vec3 origin, Vec3 dir, Vec3 eye, float skipped, Rng& rng, Vec3& albedo, Vec3& normal,
                float& depth, uint32_t& part, uint32_t& instance, float& thermal, bool& mirror,
                Guide& guide, float stratum) {
        Light result, weight(1);
        Vec3 clarity(1); // share of the guide still to be found further along the path
        bool guided = false;
        // The samples of a pixel divide the first surface evenly between the light it mirrors and the light it passes.
        auto choose = [&](float p) {
            float u = stratum>=0 ? stratum : rng.uniform();
            bool yes = u<p;
            // What is left of the number is again uniform, for the next decision at the same surface.
            if (stratum>=0) stratum = yes ? u/p : (u-p)/std::max(1e-6f,1-p);
            return yes;
        };
        float previous_pdf = 0;
        bool underwater = false;
        int water_entry = -1;
        Light water_albedo, water_transmission, sediment;
        Vec3 water_surface, water_normal;
        float water_ior = 1, water_silt = 0;
        for (int bounce=0; bounce<=opts.max_bounces; ++bounce) {
            bool camera = bounce == 0;
            Hit hit;
            ++rays;
            bool found = world.intersect(origin,dir,hit,camera ? 0 : epsilon(origin));
            if (camera) {
                if (opts.render_thermal) thermal = lwir_radiance(found ? hit.surface.thermal_k : 270);
                if (found) {
                    const auto& s = hit.surface;
                    mirror |= s.mat_class==MaterialClass::Water || s.mat_class==MaterialClass::ThinGlass;
                    albedo += s.albedo;
                    normal += s.bump_normal;
                    depth = hit.distance+skipped;
                    part = hit.part;
                    instance = hit.instance_id;
                }
            }
            if (underwater) {
                if (!found) {
                    if (bounce != water_entry + 1) break;
                    Vec3 sun = sky.sample(rng), diffuse = rng.cosine_hemisphere();
                    Light light = skylight(water_surface,diffuse,rng);
                    if (sun.z>0) light += sunlight(water_surface,sun)*(sun.z*kInvPi);
                    result += weight*water_albedo*light*square(water_ior);
                    if (!guided) guide = {guide.albedo+clarity*water_albedo.rgb,guide.normal+water_normal};
                    break;
                }
                Light trans = transmission(water_transmission,hit.distance);
                if (flood || water_silt>0) {
                    if (bounce == water_entry + 1)
                        sediment = downwelling(water_surface,water_normal,water_ior,rng)
                                   * water_albedo * ((water_silt>0 ? 1 : .65f)*square(water_ior));
                    result += weight*(Light(1)-trans)*sediment;
                }
                if (!guided) {
                    guide.albedo += clarity*(Vec3(1)-trans.rgb)*water_albedo.rgb;
                    clarity *= trans.rgb;
                }
                weight *= trans;
            } else if (!found) {
                if (media && media->stormy()) {
                    weight = weight*media->storm(origin,dir,infinity,result,weight);
                    result += weight*media->flash(origin,dir);
                }
                if (!camera) eye = origin;
                Light dome = sky.dome(eye,dir,&rng,previous_pdf>0 && previous_pdf<50);
                if (!camera && smoke) dome *= smoke->sky_at(origin);
                result += weight*dome;
                if (sky.on_disk(dir)) {
                    float mis = previous_pdf > 0 ? power_weight(previous_pdf,sky.pdf) : 1;
                    Light disk = sky.direct(eye,dir,false,true)*(sky.pdf*mis);
                    if (!camera && smoke) disk *= smoke->sun_at(origin);
                    result += weight*disk;
                }
                break;
            } else {
                Light airlight, through(1);
                if (camera && sensor) sky.sensor_segment(hit.position,dir,airlight,through,&rng);
                else sky.segment(camera ? eye : origin,hit.position,dir,airlight,through,&rng);
                if (camera && !sensor && airlight.peak()>0)
                    airlight = airlight*air_exposure(origin,dir,hit.distance,rng);
                result += weight*airlight;
                if (media && media->stormy())
                    through = through*media->storm(origin,dir,hit.distance,result,weight*through);
                weight *= through;
            }
            auto& s = hit.surface;
            if (s.mat_class == MaterialClass::Water && s.coat_weight>0 && choose(s.coat_weight)) show_foam(s);
            if (!guided && s.mat_class != MaterialClass::Water && s.mat_class != MaterialClass::ThinGlass) {
                guide.albedo += clarity*s.albedo;
                guide.normal += s.bump_normal;
                guided = true;
            }
            result += weight*Light{s.emission,s.nir_emission};
            if (weight.peak()<=0) break;
            Vec3 view = -dir;
            origin = hit.position;
            if (s.mat_class == MaterialClass::ThinGlass || s.mat_class == MaterialClass::Water) {
                auto boundary = interface(hit,view);
                bool mirrored = choose(boundary.reflection);
                stratum = -1;
                if (mirrored) {
                    dir = boundary.reflected;
                    weight *= boundary.reflection_filter;
                    previous_pdf = 0;
                } else {
                    dir = boundary.transmitted;
                    weight *= boundary.filter;
                    if (s.mat_class == MaterialClass::Water) {
                        underwater = !hit.inside;
                        if (underwater) {
                            water_entry = bounce;
                            water_albedo = {s.albedo,s.nir_reflectance};
                            water_transmission = {s.transmittance,s.nir_transmittance};
                            water_silt = s.subsurface;
                            if (water_silt>0) {
                                // Silt scatters light out of the way and water absorbs it. Of the light that is lost,
                                // the share that silt took comes back with its colour. In the near infrared water
                                // takes nearly all of it, so even muddy water stays dark there.
                                float clear = std::exp(-water_silt);
                                auto share = [&](float t) { return water_silt/(water_silt-std::log(std::max(1e-9f,t))); };
                                for (int i=0; i<3; ++i) water_albedo.rgb[i] *= share(water_transmission.rgb[i]);
                                water_albedo.nir *= share(water_transmission.nir);
                                water_transmission *= Light(clear);
                            }
                            water_surface = origin+hit.normal*hit.offset;
                            water_normal = s.bump_normal;
                            water_ior = s.ior;
                            previous_pdf = 0;
                        } else {
                            previous_pdf *= std::abs(dot(dir,s.bump_normal)) /
                                (square(s.ior)*std::max(1e-6f,dot(view,s.bump_normal)));
                        }
                    }
                }
            } else {
                if (s.mat_class == MaterialClass::ThinFoliage) {
                    // Leaf spectra are measured in an integrating sphere and already contain the shine of the cuticle.
                    float shine = square((s.ior-1)/(s.ior+1))+.04f*s.coat_weight;
                    auto matte = [&](float reflectance) { return std::max(.5f*reflectance,reflectance-shine); };
                    s.albedo = {matte(s.albedo.x),matte(s.albedo.y),matte(s.albedo.z)};
                    s.nir_reflectance = matte(s.nir_reflectance);
                }
                if (media && !underwater)
                    result += weight*local_lighting(hit,view,rng);
                Bsdf bsdf(hit,view,energy);
                Vec3 sun = sky.sample(rng);
                if (sun.z > 0) {
                    Vec3 light_dir = sun;
                    float jacobian = 1;
                    Light irradiance;
                    if (underwater) {
                        auto entry_w = dielectric(water_normal,sun,1/water_ior);
                        light_dir = -entry_w.transmitted;
                        float ci = dot(sun,water_normal), ct = dot(light_dir,water_normal);
                        Hit top;
                        Vec3 start = origin+hit.normal*(dot(light_dir,hit.normal)>0 ? hit.offset : -hit.offset);
                        ++rays;
                        if (world.intersect(start,light_dir,top,epsilon(start)) && ci>0 && ct>0 &&
                            top.inside && top.surface.mat_class==MaterialClass::Water) {
                            jacobian = ci/(square(water_ior)*ct);
                            Vec3 exit = top.position-top.normal*top.offset;
                            irradiance = sunlight(exit,sun)
                                       * transmission(water_transmission,top.distance)*((1-entry_w.reflection)*ci/ct);
                        }
                    }
                    auto direct = bsdf.evaluate(light_dir);
                    if (direct.weight.peak() > 0) {
                        float mis = bounce == opts.max_bounces ? 1 : power_weight(sky.pdf,direct.pdf*jacobian);
                        if (!underwater) {
                            float side = dot(sun,hit.normal)>0 ? 1 : -1;
                            irradiance = sunlight(origin+hit.normal*(side*hit.offset),sun,!camera);
                        }
                        result += weight*irradiance*direct.weight*mis;
                    }
                }
                if (bounce == opts.max_bounces) break;
                auto next = bsdf.sample(rng);
                weight *= next.weight;
                previous_pdf = next.pdf;
                dir = next.dir;
            }
            if (weight.peak() <= 0) break;
            if (bounce >= 3) {
                float survive = clampf(weight.peak(),0.08f,0.95f);
                if (!rng.chance(survive)) break;
                weight = weight*(1/survive);
            }
            stratum = -1;
            float side = dot(dir,hit.normal) > 0 ? 1 : -1;
            origin += hit.normal*(side*hit.offset);
        }
        float peak = result.peak();
        if (depth > 0 && peak > 64)
            result = result*((64+32*std::log1p((peak-64)/32))/peak);
        return result;
    }

    // The sky solves for air in the open. Under trees and behind hills the haze gets no more light than the ground
    // does, and a closed forest would look full of fog without its shade. One point on the way stands for the rest.
    float air_exposure(Vec3 from, Vec3 dir, float distance, Rng& rng) {
        constexpr float solar = .75f; // share of the light in haze that comes straight from the sun
        Vec3 spot = from+dir*(distance*rng.uniform()), sun = sky.sample(rng);
        float z = rng.uniform(), phi = kTwoPi*rng.uniform(), r = std::sqrt(1-z*z);
        rays += 2;
        return (sun.z>0 && world.occluded(spot,sun,infinity) ? 0 : solar)
               + (world.occluded(spot,{r*std::cos(phi),r*std::sin(phi),z},infinity) ? 0 : 1-solar);
    }

    void pixel(int x, int y, const CameraSpec& camera, const Projection& projection, RenderResult& out,
               float* rse) {
        size_t i = size_t(y)*camera.width+x;
        Seed seed = Seed::from_u64(opts.seed).child("pixel",i);
        Rng jitter(seed);
        float shift_x = jitter.uniform(), shift_y = jitter.uniform(), shift = jitter.uniform();
        Light sum;
        float thermal_sum = 0;
        Vec3 albedo, normal;
        Guide guide;
        double lum_sum = 0, lum_sq = 0;
        bool mirror = false;
        float best = 2;
        Vec3 selected_origin, selected_dir, selected_eye;
        for (int j=0; j<opts.spp; ++j) {
            // Randomly shifted Hammersley sequence, independent of tile order.
            float u = shift_x+float(j)/opts.spp;
            float v = shift_y+radical_inverse(j);
            u -= std::floor(u); v -= std::floor(v);
            Rng rng(seed.child(j));
            Vec2 lens;
            if (camera.aperture_radius>0 && !camera.orthographic) lens = rng.disk()*camera.aperture_radius;
            auto [origin,dir,eye,skipped,falloff] = projection.aim(camera,x,y,u,v,lens);
            float depth = 0, thermal = 0;
            uint32_t part = 0, instance = 0;
            Light sample = trace(origin,dir,eye,skipped,rng,albedo,normal,depth,part,instance,thermal,mirror,
                                 guide,shift+.61803399f*j-std::floor(shift+.61803399f*j))*falloff;
            if constexpr (particles) {
                Light radiance;
                float trans = 1, reach = depth>0 ? depth-skipped : infinity;
                if (media->has_particles()) media->foreground(origin,dir,reach,luminance(sample.rgb),radiance,trans);
                foreground[i].radiance += radiance*falloff;
                foreground[i].transmittance += trans;
            }
            if (opts.render_thermal) thermal_sum += thermal;
            sum += sample;
            if (rse) {
                double l = 0.2126*sample.rgb.x+0.7152*sample.rgb.y+0.0722*sample.rgb.z;
                lum_sum += l;
                lum_sq += l*l;
            }
            // Never average categorical IDs or blend foreground and background depths.
            float d = square(u-0.5f)+square(v-0.5f);
            if (d < best) {
                selected_origin = origin;
                selected_eye = eye;
                selected_dir = dir;
                out.part_id[i] = part;
                out.instance_id[i] = instance;
                out.depth[i] = depth;
                best = d;
            }
        }
        bool clouded = false;
        if (guides) {
            float end = out.depth[i]>0 ? out.depth[i]+projection.eye_offset : infinity;
            auto& g = guides[i];
            g = sky.cloud_guide(selected_eye,selected_dir,end);
            clouded = g.opacity>.01f;
        }
        if (opts.measure_visibility) {
            world.projected_instances(selected_origin, selected_dir, ids);
            for (auto id : ids) ++projected[id];
            ++rays;
        }
        float inv = 1.f/opts.spp;
        out.beauty_hdr[i] = sum.rgb*inv;
        out.albedo[i] = albedo*inv;
        Vec3 n = normal*inv;
        out.normal[i] = length_sq(n) > 1e-8f ? normalize(n) : Vec3{};
        if (seen) (*seen)[i] = {guide.albedo*inv,guide.normal*inv};
        if (opts.render_nir) out.nir_850[i] = sum.nir*inv;
        if (opts.render_thermal) out.thermal_k[i] = lwir_kelvin(thermal_sum*inv);
        if (rse) {
            // A pixel can miss every reflected cloud path even with a very
            // small measured variance, especially at near-normal incidence.
            // Cloud itself is traced too sparsely to restore sample by sample.
            if (guides && (mirror || clouded)) {
                rse[i] = infinity;
                return;
            }
            double mean = lum_sum*inv;
            double var = std::max(0., lum_sq*inv - mean*mean);
            rse[i] = float(std::sqrt(var/std::max(1,opts.spp-1)));
        }
    }
};

// Filters a colour image, and an infrared one that shares its guides. The albedo holds noise of its own where leaves or
// ripples are finer than a pixel. Filtering it first lets the network trust its edges, or it would have to guess at
// foliage and draw it in strokes. The normals stay as traced: filtered as well, they lose the leaves of sunlit crowns.
// Only clouds, whose opacity `cloud` holds when there are any, have normals too noisy to trust.
void denoise(int width, int height, int threads, bool gpu, std::vector<Vec3>& color, std::vector<Vec3>& output,
             std::vector<float>& nir, std::vector<Vec3>& albedo, std::vector<Vec3>& normal,
             const std::vector<float>& cloud) {
    auto device = oidn::newDevice(gpu ? oidn::DeviceType::CUDA : oidn::DeviceType::CPU);
    auto check = [&] {
        const char* message = nullptr;
        if (device.getError(message) != oidn::Error::None)
            throw std::runtime_error(std::string(gpu ? "OIDN failure on the GPU: " : "OIDN failure: ")+
                                     (message ? message : "unknown"));
    };
    check();
    if (threads && !gpu) device.set("numThreads",threads);
    device.commit();
    check();
    static_assert(sizeof(Vec3) == 3*sizeof(float));
    // The CPU filters images where they are, a GPU copies of them in its own memory.
    auto upload = [&](auto& image) {
        size_t bytes = image.size()*sizeof(image[0]);
        auto buffer = gpu ? device.newBuffer(bytes,oidn::Storage::Device) : device.newBuffer(image.data(),bytes);
        check();
        if (gpu) buffer.write(0,bytes,image.data());
        return buffer;
    };
    auto download = [&](oidn::BufferRef& buffer, auto& image) {
        if (gpu) buffer.read(0,image.size()*sizeof(image[0]),image.data());
        check();
    };
    auto clean = [&](const char* name, oidn::BufferRef& buffer) {
        auto filter = device.newFilter("RT");
        for (auto image : {name,"output"}) filter.setImage(image,buffer,oidn::Format::Float3,width,height);
        filter.commit();
        filter.execute();
        check();
    };
    auto clean_albedo = upload(albedo);
    clean("albedo",clean_albedo);
    if (!cloud.empty()) {
        auto smooth = normal;
        auto buffer = upload(smooth);
        clean("normal",buffer);
        download(buffer,smooth);
        for (size_t i=0; i<normal.size(); ++i) normal[i] = lerp(normal[i],smooth[i],cloud[i]);
    }
    auto filter = device.newFilter("RT");
    check();
    auto noisy = upload(color), normals = upload(normal), filtered = upload(output);
    auto bind = [&](const char* name, oidn::BufferRef& buffer) {
        filter.setImage(name,buffer,oidn::Format::Float3,width,height);
    };
    bind("color",noisy);
    bind("albedo",clean_albedo);
    bind("normal",normals);
    bind("output",filtered);
    filter.set("hdr",true);
    filter.set("cleanAux",true);
    filter.commit();
    check();
    filter.execute();
    download(filtered,output);
    if (!nir.empty()) {
        auto band = upload(nir);
        for (auto name : {"color","output"}) filter.setImage(name,band,oidn::Format::Float,width,height);
        filter.commit();
        check();
        filter.execute();
        download(band,nir);
    }
}

float agx_curve(float x) {
    // AgX default contrast polynomial on normalized log2 exposure.
    float t = saturate((std::log2(std::max(1e-8f,x))+12.47393f)/16.5f);
    return saturate((((((15.5f*t-40.14f)*t+31.96f)*t-6.868f)*t+0.4298f)*t+0.1191f)*t-0.00232f);
}

Vec3 agx(Vec3 c) {
    Vec3 inset{
        dot(c,{0.842479f,0.0784336f,0.0792237f}),
        dot(c,{0.0423282f,0.878469f,0.0791661f}),
        dot(c,{0.0423757f,0.0784336f,0.879143f})};
    Vec3 t{agx_curve(inset.x),agx_curve(inset.y),agx_curve(inset.z)};
    Vec3 outset{
        dot(t,{1.196879f,-0.098021f,-0.099030f}),
        dot(t,{-0.0528969f,1.151903f,-0.098961f}),
        dot(t,{-0.0529716f,-0.0980435f,1.151073f})};
    return pow_v(outset,2.2f);
}

Vec3 srgb(Vec3 linear) {
    auto encode = [](float v) {
        return v <= 0.0031308f ? 12.92f*v : 1.055f*std::pow(v,1/2.4f)-0.055f;
    };
    return {encode(linear.x),encode(linear.y),encode(linear.z)};
}

template<class Pixel>
bool write_png(const std::string& path, int w, int h, size_t count, Pixel pixel) {
    if (w<=0 || h<=0 || size_t(w)*h != count || count > size_t(INT32_MAX)/4) return false;
    std::vector<uint8_t> data(count*3);
    parallel_rows(h,[&](int y) {
        for (size_t i=size_t(y)*w, end=i+w; i<end; ++i) {
            Vec3 c = clamp(pixel(i),0,1);
            for (int j=0; j<3; ++j) data[3*i+j] = uint8_t(c[j]*255+0.5f);
        }
    });
    return stbi_write_png(path.c_str(),w,h,3,data.data(),3*w) != 0;
}

bool valid_bands(const SatelliteImage& image) {
    return image.width>0 && image.height>0 && size_t(image.width)*image.height==image.rgb.size()
        && image.nir_850.size()==image.rgb.size();
}

// Contrast-limited adaptive histogram equalization of a band in 0..1. Every
// block of the frame has a curve, and each pixel blends those of the four
// nearest blocks. `limit` caps how common a level may count, over the average.
std::vector<float> equalize(const std::vector<float>& band, int w, int h, int across, int down, float limit) {
    constexpr int levels = 256;
    std::vector<std::array<float,levels+1>> curves(size_t(across)*down);
    auto level = [](float v) { return std::min(int(v*levels),levels-1); };
    for (int j=0; j<down; ++j) for (int i=0; i<across; ++i) {
        std::array<float,levels> share{};
        int x0 = int64_t(w)*i/across, x1 = int64_t(w)*(i+1)/across;
        int y0 = int64_t(h)*j/down, y1 = int64_t(h)*(j+1)/down;
        float pixel = 1/(float(x1-x0)*(y1-y0)), excess = 0;
        for (int y=y0; y<y1; ++y) for (int x=x0; x<x1; ++x) share[level(band[size_t(y)*w+x])] += pixel;
        for (float& s : share) {
            excess += std::max(s-limit/levels,0.f);
            s = std::min(s,limit/levels);
        }
        auto& curve = curves[size_t(j)*across+i];
        curve[0] = 0;
        for (int k=0; k<levels; ++k) curve[k+1] = curve[k]+share[k]+excess/levels;
    }
    std::vector<float> out(band.size());
    for (int y=0; y<h; ++y) for (int x=0; x<w; ++x) {
        size_t p = size_t(y)*w+x;
        float u = clampf((x+.5f)*across/w-.5f,0,across-1), v = clampf((y+.5f)*down/h-.5f,0,down-1);
        int i = int(u), j = int(v), right = std::min(i+1,across-1), below = std::min(j+1,down-1), k = level(band[p]);
        auto at = [&](int bx, int by) {
            auto& curve = curves[size_t(by)*across+bx];
            return lerpf(curve[k],curve[k+1],band[p]*levels-k);
        };
        out[p] = lerpf(lerpf(at(i,j),at(right,j),u-i),lerpf(at(i,below),at(right,below),u-i),v-j);
    }
    return out;
}

template<class Channels>
bool save_composite(const std::string& path, const SatelliteImage& image, Channels channels) {
    if (!valid_bands(image)) return false;
    const auto& s = image.sensor;
    size_t n = image.rgb.size();
    auto pixel = [&](size_t i) { return channels(Vec4(image.rgb[i],image.nir_850[i])); };
    if (s.dra && !(s.atcor_strength>=0 && s.atcor_strength<=1)) return false;
    if (s.dra && s.color_profile!=ColorProfile::Natural) {
        // Every picture that Maxar delivers is the same function of the surface
        // reflectance that comes with it: half encoded by a power and half
        // equalized in blocks of 1024 pixels, each band on its own, with a
        // shoulder that keeps the brightest levels just below white. The
        // constants fit 2020 to 2025 strips of WorldView-2, WorldView-3 and
        // GeoEye-1 to about 8 of 255 levels, and WorldView-1 without a change.
        // Blocks have the size that they have for WorldView-3.
        constexpr float block_m = 350;
        auto blocks = [&](int pixels) { return std::max(1,int(std::lround(pixels*image.gsd_m/block_m))); };
        Vec3 haze = channels(image.path_reflectance)*s.atcor_strength, panel = channels(image.panel_reflectance);
        panel = std::min({panel.x,panel.y,panel.z})>0 ? pow_v(panel,s.atcor_strength) : Vec3(1);
        std::vector<Vec3> picture(n);
        std::vector<float> encoded(n);
        for (int b=0; b<3; ++b) {
            for (size_t i=0; i<n; ++i)
                encoded[i] = std::pow(saturate(((pixel(i)[b]-haze[b])/panel[b]+.02f)/1.11f),.43f);
            auto equalized = equalize(encoded,image.width,image.height,blocks(image.width),blocks(image.height),3.4f);
            for (size_t i=0; i<n; ++i) {
                float v = .87f*encoded[i]+.536f*equalized[i]-.178f;
                picture[i][b] = v>.89f ? .99f-.1f*std::exp((.89f-v)/.1f) : v;
            }
        }
        return write_png(path,image.width,image.height,n,[&](size_t i) { return picture[i]; });
    }
    if (s.dra && s.profile!=SensorProfile::Satellite) {
        // A survey mosaic needs consistent exposure across neighboring tiles.
        // Use the modelled path and a horizontal diffuse reference panel.
        Vec3 offset = channels(image.path_reflectance)*s.atcor_strength;
        float ref = s.profile==SensorProfile::Naip ? .60f : .80f;
        Vec3 white = vmax(channels(image.panel_reflectance)*ref,Vec3(.15f));
        Vec3 black = channels(s.display_black_dn)/255.f;
        Vec3 gamma = channels(s.display_gamma);
        // Mosaics are printed with their shadows opened up, or a forest would be black between its lit crowns. A
        // display that was calibrated against a real mosaic already contains that. This curve is the same for every
        // frame, like the exposure. It follows the brightest band, which keeps the colours, black and white.
        const SatelliteSensorSpec standard;
        auto differs = [](Vec4 a, Vec4 b) { return a.x!=b.x || a.y!=b.y || a.z!=b.z || a.w!=b.w; };
        bool calibrated = differs(s.display_gamma,standard.display_gamma) ||
                          differs(s.display_black_dn,standard.display_black_dn);
        constexpr float toe = .3f;
        for (int b=0; b<3; ++b)
            if (!(black[b]>=0 && black[b]<1 && gamma[b]>0 && std::isfinite(gamma[b]))) return false;
        return write_png(path,image.width,image.height,n,[&](size_t i) {
            Vec3 c = clamp((pixel(i)-offset)/white,0,1);
            if (s.profile==SensorProfile::Naip) {
                if (!calibrated) c = vmin(c*((1+toe)/(max_component(c)+toe)),Vec3(1));
                // The delivered mosaic's black point belongs to its display
                // encoding. Linear detector values and NDVI stay untouched.
                Vec3 encoded{std::pow(c.x,1/gamma.x),std::pow(c.y,1/gamma.y),std::pow(c.z,1/gamma.z)};
                return black+(Vec3(1)-black)*encoded;
            }
            return srgb(lerp(c,c*c*(Vec3(3)-c*2),.15f));
        });
    }
    if (!s.dra)
        return write_png(path,image.width,image.height,n,[&](size_t i) { return srgb(clamp(pixel(i),0,1)); });
    if (!(s.black_percentile>=0 && s.black_percentile<s.white_percentile && s.white_percentile<=100)) return false;
    std::vector<float> values(n);
    auto percentile = [&](float p) {
        size_t k = size_t(p*0.01*(n-1));
        std::nth_element(values.begin(),values.begin()+k,values.end());
        return values[k];
    };
    // Remove only the requested fraction of what the atmosphere did: the
    // modelled clear-sky path radiance it added to each band, and the tint of
    // the light it passed to a white panel on the ground and back. Subtracting
    // the known path instead of a per-tile dark percentile prevents a plume or
    // overcast veil covering the tile from being removed as haze. A common
    // white point keeps the spectral ratios that the surfaces have.
    Vec3 black = channels(image.path_reflectance)*s.atcor_strength;
    Vec3 panel = channels(image.panel_reflectance), balance(1);
    if (std::min({panel.x,panel.y,panel.z})>0) balance = pow_v(Vec3(max_component(panel))/panel,s.atcor_strength);
    auto corrected = [&](size_t i) { return (pixel(i)-black)*balance; };
    for (size_t i=0; i<n; ++i) values[i] = max_component(corrected(i));
    float white = percentile(s.white_percentile);
    if (white<1e-5f) { black = {}; white = 1; }
    // Do not stretch a nearly uniform veil to display white. Use the
    // detector's reference reflectance as a floor for partial correction.
    else white = std::max(white,0.30f*(1-s.atcor_strength));
    // Standard satellite dynamic range adjustment (DRA): a power law that maps
    // the scene median to a fixed display brightness. Ground scenes come out
    // near a display gamma, while frames dominated by smoke, cloud or snow
    // stay near linear to preserve sunlit-side contrast without darkening an
    // overcast deck to grey.
    constexpr float median_brightness = .34f;
    // Linear all the way down, such a frame would show the ground in its
    // shadows black. A delivered strip is far wider than one plume and the
    // ground sets its adjustment, so those shadows keep a display gamma.
    // Below `knee` the curve bends from the power of the frame to that gamma.
    constexpr float shadow_gamma = .5f, knee = .2f;
    auto tone = [&](float x, float power) {
        float low = std::min(power,shadow_gamma);
        return std::pow(x,low)*std::pow((x*x+knee*knee)/(1+knee*knee),.5f*(power-low));
    };
    float median = 0;
    for (int b=0; b<3; ++b) {
        for (size_t i=0; i<n; ++i) values[i] = pixel(i)[b];
        median += saturate((percentile(50)-black[b])*balance[b]/white)*(1.f/3);
    }
    // The curve darkens as its power rises, so the power that puts the
    // median at its brightness is found by bisection.
    float least = .4f, most = 1;
    for (int i=0; i<24 && median>0 && median<1; ++i) {
        float power = .5f*(least+most);
        (tone(median,power)>median_brightness ? least : most) = power;
    }
    float power = median>0 && median<1 ? .5f*(least+most) : 1;
    return write_png(path,image.width,image.height,n,[&](size_t i) {
        Vec3 c = clamp(corrected(i)/white,0,1);
        return Vec3{tone(c.x,power),tone(c.y,power),tone(c.z,power)};
    });
}

} // namespace

SceneCache::SceneCache() = default;
SceneCache::~SceneCache() = default;
void SceneCache::clear() { models.reset(); }

RenderResult render_scene(const RenderScene& scene, const CameraSpec& camera, const RenderOptions& opts, SceneCache* cache) {
    using Clock = std::chrono::steady_clock;
    auto start = Clock::now();
    auto elapsed = [&] {
        auto now = Clock::now();
        double ms = std::chrono::duration<double,std::milli>(now-start).count();
        start = now;
        return ms;
    };
    int w = camera.width, h = camera.height;
    Vec3d delta = camera.look_at-camera.position;
    if (w<=0 || h<=0 || size_t(w)*h > size_t(INT32_MAX)/4 || opts.spp<=0 || opts.max_bounces<0 ||
        opts.num_threads<0 || !(camera.vfov_deg>0 && camera.vfov_deg<180) || !(length(delta)>0) ||
        !std::isfinite(camera.gsd_meters) || camera.gsd_meters<0 ||
        !std::isfinite(camera.principal_point.x) || !std::isfinite(camera.principal_point.y) ||
        !std::isfinite(camera.aperture_radius) || camera.aperture_radius<0 ||
        !std::isfinite(camera.focus_dist) || camera.focus_dist<0 ||
        !std::isfinite(camera.sensor_altitude_m) || camera.sensor_altitude_m<0)
        throw std::invalid_argument("Invalid camera or render options");
    // Asked before the trace, whose work would be lost without the GPU.
    if (opts.denoise && opts.gpu_denoise && !oidn::newDevice(oidn::DeviceType::CUDA))
        throw std::runtime_error("Denoising on the GPU needs an NVIDIA GPU that OpenImageDenoise supports");
    Projection projection(camera);

    RenderResult out;
    out.width = w;
    out.height = h;
    out.pixel_integrated = true;
    size_t count = size_t(w)*h;
    out.beauty_hdr.resize(count);
    out.albedo.resize(count);
    out.normal.resize(count);
    out.depth.resize(count);
    out.part_id.resize(count);
    out.instance_id.resize(count);
    if (opts.render_nir) out.nir_850.resize(count);
    if (opts.render_thermal) out.thermal_k.resize(count);
    std::vector<float> rse; // standard error of each pixel's luminance
    std::vector<Foreground> foreground;
    std::vector<CloudGuide> guides;
    std::vector<Guide> seen;
    std::vector<std::pair<Light,Light>> cover; // What the smoke adds, and what it leaves of the surface
    if (opts.denoise && scene.sky.atmosphere.has_clouds())
        guides.resize(count);
    if (opts.denoise) seen.resize(count);
    if (opts.denoise && opts.spp >= 24) rse.resize(count);

    {
        SceneCache single;
        auto& models = (cache ? cache : &single)->models;
        // Embree fixes at build time whether a scene can report the instances behind the first hit.
        if (!models || models->visibility != opts.measure_visibility) {
            models = std::make_unique<Models>();
            models->visibility = opts.measure_visibility;
        }
        World world(*models,scene,projection.anchor);
        AABB bounds = world.bounds();
        AABB land = bounds;
        land.expand(world.backdrop_bounds());
        Sky sky(scene.sky,camera,land,projection.anchor,opts.num_threads,&world,opts.render_nir);
        std::optional<Media> media;
        std::optional<SmokeLayer> smoke;
        if (!scene.volumes.empty()) {
            media.emplace(scene.volumes,projection.anchor,camera,projection.axes,sky);
            bounds.expand(media->bounds);
            if (media->has_particles()) foreground.resize(count);
            const auto& rain = scene.volumes.precipitation;
            if (camera.orthographic && rain.active() && rain.curtain_extinction>0) {
                float z = float(std::min(camera.position.z,double(rain.curtain_top_z_m))-projection.anchor.z);
                bounds.expand(Vec3{0,0,z});
            }
        }
        if (scene.volumes.smoke) {
            smoke.emplace(*scene.volumes.smoke,world,sky,projection.anchor,scene.sky.atmosphere.has_clouds(),
                          opts.seed);
            bounds.expand(smoke->bounds);
        }
        // Rays have to start in front of hills that stand taller than the scene.
        bounds.expand(world.backdrop_bounds());
        projection.set_plane(camera,bounds,!scene.sky.atmosphere.legacy_turbidity);
        if (camera.orthographic)
            out.depth_offset_m = length(camera.position-projection.anchor)-projection.standoff;
        out.root_instances = world.root_instances();
        out.child_instances = world.child_instances();
        bool sensor = camera.sensor_altitude_m>0;
        if (sensor) {
            float pitch = projection.scale.y;
            if (!camera.orthographic) pitch *= float(length(delta));
            sky.sensor_metadata(projection.axes.normal,pitch,out);
        } else {
            Light card = sky.incident((camera.position-projection.anchor).to_float());
            out.panel_radiance = {card.rgb,card.nir};
        }
        if (sky.sun.z > 0) {
            Light factor = Light(kPi/sky.sun.z)/sky.source;
            out.rgb_to_reflectance = factor.rgb;
            out.nir_to_reflectance = factor.nir;
        }
        static const DirectionalAlbedo energy;
        out.build_ms = elapsed();
        constexpr int tile = 16;
        int across = (w+tile-1)/tile, tiles = across*((h+tile-1)/tile);
        int threads = opts.num_threads ? opts.num_threads : std::max(1u,std::thread::hardware_concurrency());
        std::atomic<int> next{};
        std::atomic<uint64_t> rays{};
        std::vector<std::unordered_map<uint32_t, uint32_t>> counts(std::min(threads,tiles));
        std::vector<std::jthread> pool;
        auto worker = [&]<bool flood, bool particles>(int t, std::bool_constant<flood>, std::bool_constant<particles>) {
            Tracer<flood,particles> tracer{world,sky,opts,energy,sensor,media ? &*media : nullptr,
                                           smoke ? &*smoke : nullptr,foreground.data(),
                                           guides.empty() ? nullptr : guides.data(),seen.empty() ? nullptr : &seen};
            for (;;) {
                int index = next.fetch_add(1,std::memory_order_relaxed);
                if (index >= tiles) break;
                int left = (index%across)*tile, top = (index/across)*tile;
                for (int y=top; y<std::min(h,top+tile); ++y)
                    for (int x=left; x<std::min(w,left+tile); ++x)
                        tracer.pixel(x,y,camera,projection,out,rse.empty() ? nullptr : rse.data());
            }
            counts[t] = std::move(tracer.projected);
            rays.fetch_add(tracer.rays,std::memory_order_relaxed);
        };
        auto launch = [&](auto flood) {
            for (int t=0; t<std::min(threads,tiles); ++t) {
                if (foreground.empty()) pool.emplace_back(worker,t,flood,std::false_type{});
                else pool.emplace_back(worker,t,flood,std::true_type{});
            }
        };
        const auto& field = scene.terrain.event_field;
        if (field && !field->water_depth_m.empty()) launch(std::true_type{});
        else launch(std::false_type{});
        if (smoke) {
            // The GPU draws the smoke while the surfaces are traced, which takes
            // about as long at this ratio of samples.
            auto ray = [&](int x, int y, float u, float v) {
                auto [origin,dir,eye,skipped,falloff] = projection.aim(camera,x,y,u,v);
                return SmokeView::Ray{origin,dir};
            };
            smoke->draw(w,h,48*opts.spp,threads,opts.seed,ray);
        }
        pool.clear();
        if (smoke) {
            cover.resize(count);
            parallel_for(h,threads,[&](int y) {
                for (int x=0; x<w; ++x) {
                    size_t i = size_t(y)*w+x;
                    auto ray = projection.aim(camera,x,y,.5f,.5f);
                    auto air = [&](Vec3 p, Light& light, Light& through, Rng& rng) {
                        if (sensor) sky.sensor_segment(p,ray.dir,light,through,&rng);
                        else sky.segment(ray.eye,p,ray.dir,light,through,&rng);
                    };
                    cover[i] = smoke->over(i,ray.origin,ray.dir,opts.spp,opts.seed+i,air);
                    cover[i].first = cover[i].first*ray.falloff;
                }
            });
            if (opts.render_thermal) for (size_t i=0; i<count; ++i) {
                Vec2 veil = smoke->image.thermal[i];
                out.thermal_k[i] = lwir_kelvin(veil.x+veil.y*lwir_radiance(out.thermal_k[i]));
            }
            out.smoke_optical_depth = std::move(smoke->image.optical_depth);
        }
        for (auto& partial : counts)
            for (auto [id,pixels] : partial) out.projected_pixels[id] += pixels;
        out.total_rays = rays.load();
        out.trace_ms = elapsed();
    }
    if (opts.denoise) {
        start = Clock::now();
        out.denoised_hdr.resize(count);
        std::vector<float> raw_nir;
        if (!rse.empty() && !out.nir_850.empty()) raw_nir = out.nir_850;
        std::vector<Vec3> albedo(count), normal(count);
        for (size_t i=0; i<count; ++i) {
            albedo[i] = seen[i].albedo;
            normal[i] = seen[i].normal;
        }
        std::vector<float> cloud(guides.size());
        for (size_t i=0; i<guides.size(); ++i) {
            const auto& g = guides[i];
            cloud[i] = saturate(g.opacity);
            albedo[i] = albedo[i]*(1-g.opacity)+g.albedo;
            normal[i] = normal[i]*(1-g.opacity)+g.normal;
        }
        denoise(w,h,opts.num_threads,opts.gpu_denoise,out.beauty_hdr,out.denoised_hdr,out.nir_850,albedo,normal,cloud);
        if (!rse.empty()) {
            float weight = camera.orthographic
                               ? smoothstep(12.f,32.f,float(opts.spp))*.94f
                               : smoothstep(20.f,44.f,float(opts.spp))*.45f;
            float rse_lo = camera.orthographic ? .18f : .03f;
            float rse_hi = camera.orthographic ? .42f : .12f;
            // What counts as dark follows the light in the frame. Next to a value meant for open daylight, all the
            // noise under a closed canopy would look small and return as speckle.
            float level = 1;
            if (!camera.orthographic) {
                double sum = 0;
                for (auto color : out.denoised_hdr) sum += std::log(std::max(1e-5f,luminance(color)));
                level = std::min(1.f,float(std::exp(sum/double(count)))/.15f);
            }
            for (size_t i=0; i<count; ++i) {
                if (!guides.empty() && out.depth[i]==0) continue;
                float keep = weight*(1.f-smoothstep(rse_lo,rse_hi,rse[i]/(luminance(out.beauty_hdr[i])+.03f*level)));
                Vec3 raw = vmin(out.beauty_hdr[i],vmax(out.denoised_hdr[i]*2.5f,Vec3(.15f*level)));
                out.denoised_hdr[i] = lerp(out.denoised_hdr[i],raw,keep);
                if (!raw_nir.empty()) {
                    float rn = std::min(raw_nir[i],std::max(out.nir_850[i]*2.5f,.15f*level));
                    out.nir_850[i] = lerpf(out.nir_850[i],rn,keep);
                }
            }
        }
        out.denoise_ms = elapsed();
    } else {
        out.denoised_hdr = out.beauty_hdr;
    }
    auto composite = [&](size_t i, Light add, Light keep) {
        out.beauty_hdr[i] = out.beauty_hdr[i]*keep.rgb+add.rgb;
        out.denoised_hdr[i] = out.denoised_hdr[i]*keep.rgb+add.rgb;
        if (opts.render_nir) out.nir_850[i] = out.nir_850[i]*keep.nir+add.nir;
    };
    for (size_t i=0; i<cover.size(); ++i) composite(i,cover[i].first,cover[i].second);
    for (size_t i=0; i<foreground.size(); ++i) {
        const auto& layer = foreground[i];
        composite(i,layer.radiance*(1.f/opts.spp),Light(layer.transmittance/opts.spp));
    }
    return out;
}

bool save_beauty_png(const std::string& path, const std::vector<Vec3>& hdr, int w, int h, float ev) {
    float scale = std::exp2(ev);
    return write_png(path,w,h,hdr.size(),[&](size_t i) { return srgb(agx(hdr[i]*scale)); });
}

bool save_nir_falsecolor_png(const std::string& path, const std::vector<Vec3>& hdr,
                             const std::vector<float>& nir, int w, int h, float ev) {
    if (nir.size()!=hdr.size()) return false;
    float scale = std::exp2(ev);
    return write_png(path,w,h,hdr.size(),[&](size_t i) { return srgb(agx(Vec3{nir[i],hdr[i].x,hdr[i].y}*scale)); });
}

bool save_satellite_rgb_png(const std::string& path, const SatelliteImage& image) {
    if (image.sensor.color_profile==ColorProfile::MaxarPan)
        return save_composite(path,image,[](Vec4 b) { return Vec3(render::pan({b.xyz(),b.w})); });
    return save_composite(path,image,[](Vec4 b) { return b.xyz(); });
}

bool save_satellite_cir_png(const std::string& path, const SatelliteImage& image) {
    return save_composite(path,image,[](Vec4 b) { return Vec3{b.w,b.x,b.y}; });
}

bool save_ndvi_png(const std::string& path, const SatelliteImage& image) {
    if (!valid_bands(image)) return false;
    // The index describes the ground, so it is taken from surface reflectance. Haze adds the same light to both bands
    // and would pull dark water and shadows towards zero. Where hardly any light is left, `noise` keeps the grain of the
    // detector from swinging the ratio between its ends.
    constexpr float noise = .005f;
    Vec4 path_light = image.path_reflectance, panel = image.panel_reflectance;
    bool lit = panel.x>0 && panel.w>0;
    float red_gain = lit ? 1/panel.x : 1, nir_gain = lit ? 1/panel.w : 1;
    return write_png(path,image.width,image.height,image.rgb.size(),[&](size_t i) {
        float red = std::max(0.f,image.rgb[i].x-path_light.x)*red_gain;
        float nir = std::max(0.f,image.nir_850[i]-path_light.w)*nir_gain;
        return Vec3(.5f+.5f*(nir-red)/(nir+red+noise));
    });
}

bool render::save_albedo_png(const std::string& path, const RenderResult& image) {
    return write_png(path,image.width,image.height,image.albedo.size(),
                     [&](size_t i) { return srgb(image.albedo[i]); });
}

bool save_normal_png(const std::string& path, const std::vector<Vec3>& n, int w, int h) {
    return write_png(path,w,h,n.size(),[&](size_t i) { return n[i]*0.5f+Vec3(0.5f); });
}

bool save_part_id_png(const std::string& path, const std::vector<uint32_t>& ids, int w, int h) {
    return write_png(path,w,h,ids.size(),[&](size_t i) {
        uint32_t color = ids[i]*0x9e3779b1u;
        return Vec3{float(color>>24),float((color>>16)&255),float((color>>8)&255)}/255;
    });
}

template<class Sample>
static bool write_gray16(const std::string& path, int w, int h, size_t count, Sample sample) {
    if (w <= 0 || h <= 0 || size_t(w)*h != count || count > size_t(INT32_MAX)/4) return false;
    std::vector<uint8_t> data(count*2);
    for (size_t i = 0; i < count; ++i) {
        uint32_t value = sample(i);
        if (value > UINT16_MAX) return false;
        data[2*i] = uint8_t(value >> 8);
        data[2*i+1] = uint8_t(value);
    }
    // PNG filters operate on bytes. Gray+alpha8 and big-endian gray16 have
    // identical two-byte scanlines, differing only in IHDR and its CRC.
    int size = 0;
    auto png = stbi_write_png_to_mem(data.data(), 2*w, w, h, 2, &size);
    if (!png) return false;
    png[24] = 16;
    png[25] = 0;
    auto crc = png+29;
    stbiw__wpcrc(&crc, 13);
    std::ofstream file(path, std::ios::binary);
    file.write(reinterpret_cast<const char*>(png), size);
    STBIW_FREE(png);
    file.close();
    return bool(file);
}

bool save_mask_u16_png(const std::string& path, const std::vector<uint32_t>& ids, int w, int h) {
    return write_gray16(path,w,h,ids.size(),[&](size_t i) { return ids[i]; });
}

bool save_depth_png(const std::string& path, const std::vector<float>& depth, int w, int h, float far) {
    if (!(far>0 && std::isfinite(far))) return false;
    return write_gray16(path,w,h,depth.size(),[&](size_t i) -> uint32_t {
        if (!(depth[i]>0)) return 0;
        // Reserve zero for a miss, even for a hit at the clipping distance.
        return 1 + uint32_t(std::lround(saturate(1-depth[i]/far)*65534));
    });
}

bool save_instance_id_png(const std::string& path, const std::vector<uint32_t>& ids, int w, int h) {
    return save_part_id_png(path,ids,w,h);
}

bool save_thermal_png(const std::string& path, const std::vector<float>& thermal_k, int w, int h,
                      float min_k, float max_k) {
    if (!(max_k > min_k && std::isfinite(min_k) && std::isfinite(max_k))) return false;
    return write_png(path, w, h, thermal_k.size(), [&](size_t i) -> Vec3 {
        float t = saturate((thermal_k[i] - min_k) / (max_k - min_k));
        // Ironbow / inferno-inspired perceptual false-color thermal ramp
        constexpr Vec3 stops[5] = {
            {0.04f, 0.03f, 0.14f}, // ambient cool indigo
            {0.42f, 0.07f, 0.44f}, // warm magenta
            {0.82f, 0.22f, 0.16f}, // hot red-orange
            {0.98f, 0.64f, 0.08f}, // intense amber
            {1.00f, 0.98f, 0.85f}, // incandescent white-yellow
        };
        // Reserve contrast for near-ambient surfaces within a fire scene.
        float u = std::log1p(15*t) * (4/std::log(16.f));
        int idx = std::min(int(u), 3);
        return lerp(stops[idx], stops[idx + 1], u - float(idx));
    });
}

} // namespace sierra
