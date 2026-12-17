#pragma once

#include "sky.hpp"

#include <algorithm>
#include <cmath>
#include <vector>

namespace sierra::render {

struct EventLight {
    Vec3 position;
    Light power;
    float radius;

    Light irradiance(float d2) const { return power*(1/std::max(.0001f,d2+radius*radius)); }
};

class Media {
    struct Interval {
        float near, far;
        bool clip(float o, float d, float lo, float hi) {
            if (std::abs(d)<1e-8f) return o>=lo && o<=hi;
            float a = (lo-o)/d, b = (hi-o)/d;
            if (a>b) std::swap(a,b);
            near = std::max(near,a);
            far = std::min(far,b);
            return near<far;
        }
        bool clip(Vec3 o, Vec3 d, const AABB& box) {
            return clip(o.x,d.x,box.min.x,box.max.x) &&
                   clip(o.y,d.y,box.min.y,box.max.y) &&
                   clip(o.z,d.z,box.min.z,box.max.z);
        }
    };

    struct Bolt {
        AABB bounds;
        std::vector<LightningBolt::Segment> segments;
        Light color;
        float radiance;
        EventLight flash;
    };

    std::vector<Bolt> bolts;
    std::vector<EventLight> lights;
    PrecipitationVolume rain;
    Basis camera;
    Vec3 column_offset;
    bool perspective;
    size_t fire_lights = 0;
    Light ambient, sunlight;
    float daylight = 0; // Irradiance on level ground
    Vec3 sun;

    static float square(float x) { return x*x; }

    float curtain(Vec3 origin, Vec3 dir, float limit) const {
        Interval span{0,limit};
        if (rain.curtain_extinction<=0 ||
            !span.clip(origin.z,dir.z,rain.curtain_base_z_m,rain.curtain_top_z_m)) return 0;
        float distance = std::min(span.far-span.near,12/rain.curtain_extinction);
        float sum = 0;
        constexpr int steps = 6;
        for (int i=0; i<steps; ++i) {
            Vec3 p = origin+dir*(span.near+(i+.5f)*distance/steps);
            float patch = fbm(p*Vec3{.015f,.015f,.001f}+column_offset,3);
            sum += .22f+1.56f*smoothstep(-.32f,.32f,patch);
        }
        return distance*rain.curtain_extinction*sum/steps;
    }

    void particles(Vec3 origin, Vec3 dir, float limit, float background, Light& result, float& trans) const {
        using Type = PrecipitationVolume::Type;
        bool snow = rain.type==Type::Snow, hail = rain.type==Type::Hail;
        Vec3 local = camera.to_local(dir);
        if (local.z<=1e-5f) return;
        Vec3 velocity = camera.to_local({rain.wind_mps.x,rain.wind_mps.y,-rain.fall_speed_mps});
        Vec2 slope{local.x/local.z,local.y/local.z};
        Vec2 motion = Vec2{velocity.x,velocity.y}*rain.exposure_s;
        float streak = length(motion);
        Vec2 along = streak>1e-6f ? motion/streak : Vec2{0,1};
        Vec2 across{-along.y,along.x};
        float radius = std::max(.0001f,rain.drop_radius_m);
        float cell = snow ? 21*radius : std::max(6*radius,1.25f*streak+4*radius);
        float probability = saturate(rain.rate_mm_hr/(snow ? 15.f : 90.f));
        for (int i=0; i<8; ++i) {
            uint32_t seed = uint32_t(splitmix64(rain.seed+i));
            float z = 1.1f*std::pow(1.53f,i+.7f*hash_float(seed));
            float t = z/local.z;
            if (t>=limit) break;
            Vec3 p = origin+dir*t;
            if (p.z<rain.curtain_base_z_m || p.z>rain.curtain_top_z_m) continue;
            Vec2 xy = slope*z;
            float x = dot(xy,across)/cell+hash_float(seed+1);
            float y = dot(xy,along)/cell+hash_float(seed+2);
            float ix = std::floor(x), iy = std::floor(y);
            uint32_t h = seed+uint32_t(int(ix))*0x8da6b343u+uint32_t(int(iy))*0xd8163841u;
            if (hash_float(h)>probability) continue;
            float size = hash_float(h+1);
            float r = radius*(.65f+.65f*size);
            float half = streak*(.26f+.23f*hash_float(h+2));
            if (snow) {
                r = radius*(.48f+1.15f*size*size)*(1+.52f*(1-smoothstep(1,3,t)));
                half = std::min(r*1.8f,streak*.07f);
            }
            if (hail) half *= .11f;
            float margin = snow ? 2*(r+half) : 3*r;
            float dx = (x-ix-.5f)*cell-(cell-margin)*(hash_float(h+3)-.5f);
            float dy = (y-iy-.5f)*cell-(cell-(snow ? margin : 2*half+3*r))*(hash_float(h+4)-.5f);
            float d, coverage;
            if (snow) {
                if (dx*dx+dy*dy>square(r+half)) continue;
                Vec3 axis = camera.to_local(Rng(h+5).unit_sphere());
                float angle = std::atan2(axis.x,axis.y);
                float u = dx*std::cos(angle)-dy*std::sin(angle);
                float v = dx*std::sin(angle)+dy*std::cos(angle);
                d = length(Vec2{u/r,v/(r+half*(.18f+.32f*std::abs(axis.z)))});
                coverage = (.25f+.37f*hash_float(h+6))*std::exp(-2.8f*d*d)*(1-smoothstep(.75f,1,d));
            } else if (hail) {
                if (p.z-rain.curtain_base_z_m<.45f && hash_float(h+6)<.45f)
                    dx += dy*(hash_float(h+7)*2-1);
                d = length(Vec2{dx,std::max(0.f,std::abs(dy)-half)})/r;
                coverage = .82f*(1-smoothstep(.35f,1,d));
            } else {
                float tip = dy/std::max(r,half);
                if (std::abs(tip)>=1) continue;
                dx += tip*r*(hash_float(h+5)-.5f);
                d = std::abs(dx)/r;
                if (d>=1) continue;
                float grazing = 1-std::sqrt(std::max(0.f,1-d*d));
                float contrast = 1-smoothstep(0,.001f+luminance(ambient.rgb),background);
                float opacity = lerpf(.045f,.115f,.48f*hash_float(h+6)+.32f*contrast+.2f*grazing);
                coverage = opacity*std::exp(-4.5f*d*d)*(1-tip*tip)*smoothstep(.5f,1.8f,t);
            }
            if (d>=1) continue;
            float glint = snow ? .86f+.42f*hash_float(h+8) : .25f+.95f*hash_float(h+8);
            float cosine = std::sqrt(std::max(0.f,1-d*d));
            float fresnel = .02f+.98f*std::pow(1-cosine,5.f);
            Light light = ambient+sunlight*(.14f+.25f*std::abs(dot(sun,dir))+fresnel);
            for (const auto& b : bolts)
                light += b.flash.irradiance(length_sq(b.flash.position-p))*(.55f+2*d*d+fresnel);
            result += light*(trans*coverage*glint*(hail ? 1.6f : 1.f));
            trans *= 1-coverage;
        }
    }

    void embers(Vec3 origin, Vec3 dir, float limit, Light& result, float trans) const {
        Vec3 ray = camera.to_local(dir);
        if (ray.z<=0) return;
        for (uint32_t i=0; i<20; ++i) {
            float t = (.9f+1.35f*(i+hash_float(i)))/ray.z;
            if (t>=limit) break;
            constexpr float cell = .46f;
            Vec2 xy{ray.x*t/cell,ray.y*t/cell};
            float x = std::floor(xy.x), y = std::floor(xy.y);
            uint32_t h = i*0xcb1ab31fu+uint32_t(int64_t(x))*0x8da6b343u+uint32_t(int64_t(y))*0xd8163841u;
            Vec2 delta = Vec2{xy.x-x-.1f-.8f*hash_float(h),xy.y-y-.1f-.8f*hash_float(h+1)}*cell;
            if (dot(delta,delta)>.045f*.045f) continue;
            Vec3 p = origin+dir*t;
            float age = .1f+1.65f*hash_float(h+2);
            Vec3 velocity{0,0,1.6f+2*hash_float(h+3)};
            bool active = false;
            for (size_t j=0; !active && j<fire_lights; ++j)
                active = length_sq(p-velocity*age-lights[j].position)<square(lights[j].radius);
            if (!active) continue;
            Vec3 v = camera.to_local(velocity);
            Vec2 motion = Vec2{v.x,v.y}*.004f;
            float u = clampf(dot(delta,motion)/std::max(1e-9f,dot(motion,motion)),-1,1);
            float radius = .001f+.0015f*hash_float(h+4);
            float d = length(delta-motion*u)/radius;
            if (d>=1) continue;
            float glow = (1-d*d)*(1-.65f*std::abs(u))*std::exp(-.8f*age);
            result += Light({38,11,1.1f},65)*(trans*glow);
        }
    }

    void lightning(Vec3 origin, Vec3 dir, float limit, Light& result, Light weight) const {
        for (const auto& bolt : bolts) {
            Interval span{0,limit};
            if (!span.clip(origin,dir,bolt.bounds)) continue;
            float best = 0, distance = 0, core = 0, corona = 0, halo = 0;
            for (const auto& s : bolt.segments) {
                Vec3 a = s.a-origin, ab = s.b-s.a;
                float t0 = dot(a,dir), dt = dot(ab,dir);
                if (std::max(t0,t0+dt)<0 || std::min(t0,t0+dt)>limit) continue;
                Vec3 projected = ab-dir*dt;
                float u = saturate(-dot(a-dir*t0,projected)/std::max(1e-12f,length_sq(projected)));
                float t = t0+u*dt;
                if (t<0 || t>limit) {
                    t = clampf(t,0,limit);
                    u = saturate(dot(dir*t-a,ab)/std::max(1e-12f,length_sq(ab)));
                }
                float d2 = length_sq(a+ab*u-dir*t);
                if (d2>1225*s.radius_m*s.radius_m || s.radius_m<=0) continue;
                float d = std::sqrt(d2)/s.radius_m;
                float plasma = s.intensity*(1-smoothstep(.72f,1.12f,d));
                float inner = s.intensity*.105f*std::exp(-.44f*d);
                float outer = s.intensity*.012f*std::exp(-.1f*d)*(1-smoothstep(26,35,d));
                float value = plasma+inner+outer;
                if (value>best) {
                    best = value;
                    distance = t;
                    core = plasma;
                    corona = inner;
                    halo = outer;
                }
            }
            if (best>0) {
                float rain_depth = curtain(origin,dir,distance);
                Light discharge = Light(Vec3(core),core*.4f)*bolt.radiance;
                discharge += bolt.color*Light({.62f,.80f,1.45f},1)*corona;
                discharge += bolt.color*Light({.48f,.66f,1.25f},1)*(halo*(1+2*saturate(rain_depth)));
                result += weight*discharge*std::exp(-rain_depth);
            }
        }
    }

public:
    AABB bounds;

    Media(const EventVolumes& events, Vec3d anchor, const CameraSpec& spec, Basis axes, const Sky& sky)
        : rain(events.precipitation), camera(axes), perspective(!spec.orthographic), sun(sky.sun) {
        auto local = [&](Vec3 p) { return (Vec3d(p)-anchor).to_float(); };
        for (const auto& f : events.fire_lights) {
            Vec3 pos = local(f.position);
            lights.push_back({pos,Light(f.rgb_power,f.nir_power),f.radius_m});
        }
        fire_lights = lights.size();
        for (const auto& b : events.lightning) {
            Bolt bolt;
            Light color{b.color,luminance(b.color)*.4f};
            bolt.color = color*b.radiance;
            bolt.radiance = b.radiance;
            bolt.flash = {local(b.flash_center),color*b.point_light_power,5};
            if (b.point_light_power>0) lights.push_back(bolt.flash);
            for (auto s : b.segments) {
                s.a = local(s.a);
                s.b = local(s.b);
                Vec3 halo(35*s.radius_m);
                bolt.bounds.expand(vmin(s.a,s.b)-halo);
                bolt.bounds.expand(vmax(s.a,s.b)+halo);
                bolt.segments.push_back(s);
            }
            bounds.expand(bolt.bounds);
            bolts.push_back(std::move(bolt));
        }
        if (!rain.active()) rain = {};
        rain.curtain_base_z_m = float(rain.curtain_base_z_m-anchor.z);
        rain.curtain_top_z_m = float(rain.curtain_top_z_m-anchor.z);
        column_offset = anchor.to_float()*Vec3{.015f,.015f,.001f}+Rng(rain.seed).unit_sphere()*37;
        Vec3 center = bounds.valid() ? bounds.center() : Vec3{};
        if (sun.z>0) sunlight = sky.direct(center,sun);
        for (int i=0; i<8; ++i) {
            float a = kTwoPi*i/8;
            ambient += sky.dome(center,{.8f*std::cos(a),.8f*std::sin(a),.6f})*(1.f/8);
        }
        daylight = (ambient*kPi+sunlight*std::max(0.f,sun.z)).peak();
    }

    Media(const Media&) = delete;
    Media& operator=(const Media&) = delete;

    // Draws at most `budget` lights in proportion to what they give, and fewer
    // where the sun and the sky outshine them all.
    template<class Response>
    Light illuminate(Vec3 p, Rng& rng, Response response, int budget = 4) const {
        float total = 0;
        for (const auto& light : lights) total += light.irradiance(length_sq(light.position-p)).peak();
        if (total<=0) return {};
        float stride = std::max(total/budget,.04f*daylight), target = stride*rng.uniform();
        Light sum;
        for (const auto& light : lights) {
            Vec3 delta = light.position-p;
            float d2 = length_sq(delta);
            Light incident = light.irradiance(d2);
            float intensity = incident.peak();
            target -= intensity;
            if (intensity<=0 || target>=0) continue;
            int count = int(std::ceil(-target/stride));
            target += count*stride;
            if (d2<=1e-8f) continue;
            float distance = std::sqrt(d2);
            sum += incident*(count*stride/intensity)*response(delta/distance,distance,light.radius);
        }
        return sum;
    }

    bool has_particles() const { return perspective && (rain.rate_mm_hr>0 || fire_lights); }

    void foreground(Vec3 origin, Vec3 dir, float limit, float background, Light& result, float& trans) const {
        if (rain.rate_mm_hr>0) particles(origin,dir,limit,background,result,trans);
        if (fire_lights) embers(origin,dir,limit,result,trans);
    }

    bool stormy() const { return !bolts.empty() || rain.curtain_extinction>0; }

    float storm(Vec3 origin, Vec3 dir, float limit, Light& result, Light weight) const {
        if (!bolts.empty()) lightning(origin,dir,limit,result,weight);
        if (rain.curtain_extinction<=0) return 1;
        float trans = std::exp(-curtain(origin,dir,limit));
        Light veil = ambient+sunlight*(.25f*kInvPi);
        for (const auto& b : bolts)
            veil += b.flash.irradiance(length_sq(b.flash.position-origin))*.15f;
        result += weight*veil*(1-trans);
        return trans;
    }

    Light flash(Vec3 origin, Vec3 dir) const {
        Light glare;
        for (const auto& b : bolts) {
            Vec3 delta = b.flash.position-origin;
            float mu = saturate(dot(dir,normalize(delta)));
            glare += b.flash.irradiance(length_sq(delta))*(.04f+.46f*std::pow(mu,12.f));
        }
        return glare;
    }
};

} // namespace sierra::render
