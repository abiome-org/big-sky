#pragma once

#include "parallel.hpp"
#include "scene.hpp"
#include "sky.hpp"

#include <algorithm>
#include <cmath>
#include <utility>

namespace sierra::render {

// The plume of a scene. Surfaces are traced in the light that it leaves them,
// and its own image goes over theirs once they have been denoised.
class SmokeLayer {
    SmokePlume& plume;
    const World& world;
    const Sky& sky;
    Vec3d anchor;
    bool cloudy;
    SmokeShade shade;

    static Light light(Vec4 v) { return {v.xyz(),v.w}; }
    static Vec4 bands(Light v) { return {v.rgb,v.nir}; }

    // The surface that the sun and the sky see at a place.
    SmokeLighting::Ground ground(Vec2 p, float top) const {
        SmokeLighting::Ground g;
        Hit hit;
        if (!world.intersect({p.x,p.y,top},{0,0,-1},hit)) {
            g.z = bounds.min.z;
            g.sunlit = std::max(0.f,sky.sun.z);
            g.albedo = {.2f,.2f,.2f,.3f};
            return g;
        }
        g.z = hit.position.z;
        g.albedo = {hit.surface.albedo,hit.surface.nir_reflectance};
        Vec3 n = hit.surface.bump_normal;
        if (n.z<0) n = -n;
        g.sunlit = std::max(0.f,dot(n,sky.sun));
        Hit blocker;
        if (g.sunlit>0 && world.intersect(hit.position+hit.normal*hit.offset,sky.sun,blocker,1e-3f)) g.sunlit = 0;
        return g;
    }

public:
    AABB bounds;
    SmokeImage image;

    SmokeLayer(SmokePlume& smoke, const World& scene, const Sky& air, Vec3d origin, bool clouds, uint64_t seed)
        : plume(smoke), world(scene), sky(air), anchor(origin), cloudy(clouds) {
        AABB box = smoke.bounds();
        bounds = {(Vec3d(box.min)-anchor).to_float(),(Vec3d(box.max)-anchor).to_float()};
        Vec3 center = bounds.center();
        SmokeLighting in;
        in.anchor = anchor;
        in.sun = sky.sun;
        in.sunlight = sky.sun.z>0 ? bands(sky.direct(center,sky.sun)) : Vec4{0,0,0,0};
        in.solar = bands(sky.source);
        in.seed = seed;
        in.sky = [&](Vec3 dir) {
            int count = cloudy ? 16 : 1;
            Rng rng(uint64_t((dir.x+1)*1e4f)*20011+uint64_t((dir.y+1)*1e4f));
            Light sum;
            for (int i=0; i<count; ++i) sum += sky.dome(center,dir,&rng);
            return bands(sum*(1.f/count));
        };
        float top = std::max(world.bounds().max.z,bounds.max.z)+1;
        in.ground = [&,top](Vec2 p) { return ground(p,top); };
        shade = plume.light(in);
    }

    Light sun_at(Vec3 p) const { return light(shade.sun_at(p)); }
    Light sky_at(Vec3 p) const { return light(shade.sky_at(p)); }

    // `aim` gives the origin and the direction of the ray through a point of
    // the image, in pixels from its north-west corner.
    template<class Aim>
    void draw(int width, int height, int spp, int threads, uint64_t seed, Aim aim) {
        SmokeView view;
        view.width = width;
        view.height = height;
        view.spp = spp;
        view.seed = seed;
        view.corners.resize(size_t(width+1)*(height+1));
        view.reach.resize(size_t(width)*height*4);
        parallel_for(height+1,threads,[&](int y) {
            for (int x=0; x<=width; ++x) view.corners[size_t(y)*(width+1)+x] = aim(x,y,0,0);
            if (y==height) return;
            for (int x=0; x<width; ++x) for (int k=0; k<4; ++k) {
                SmokeView::Ray ray = aim(x,y,k&1 ? .75f : .25f,k&2 ? .75f : .25f);
                Hit hit;
                view.reach[(size_t(y)*width+x)*4+k] =
                    world.intersect(ray.origin,ray.dir,hit) ? hit.distance : 1e9f;
            }
        });
        image = plume.draw(view);
    }

    // Light that the smoke and the air before it add to a pixel of the
    // surfaces, and the share of its own that the pixel keeps. `air` adds what
    // lies between the camera and a point to a radiance and a transmittance.
    template<class Air>
    std::pair<Light,Light> over(size_t i, Vec3 origin, Vec3 dir, int spp, uint64_t seed, Air air) const {
        int count = cloudy ? spp : 1;
        Rng rng(seed);
        Light veil, through;
        for (int j=0; j<count; ++j) {
            Light a, w(1);
            air(origin+dir*image.distance[i],a,w,rng);
            veil += a;
            through += w;
        }
        Light passed = light(image.transmittance[i]);
        // The pixel already holds the veil once, in front of the surface.
        return {(veil*(Light(1)-passed)+through*light(image.radiance[i]))*(1.f/count),passed};
    }
};

} // namespace sierra::render
