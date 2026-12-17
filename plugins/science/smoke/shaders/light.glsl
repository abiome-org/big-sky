#include "volume.glsl"
// Random walks through the smoke. One band, drawn at random, steers each walk
// and the others are weighted by how likely they would have been to take it.
layout(binding=5) uniform sampler3D blocks;
layout(binding=6) uniform sampler3D t0;
layout(binding=7) uniform sampler3D t1;
layout(binding=8) uniform sampler3D t2;
layout(binding=9) uniform sampler3D t3;
layout(binding=10) uniform sampler2D sky;      // Octahedral map of radiance
layout(binding=11) uniform sampler2D albedo;
layout(binding=12) uniform sampler2D relief;   // Height, and sunlight before the smoke
layout(binding=13) uniform sampler2D sunlit;   // Transmittance at z = 0

uvec3 seed;
vec3 random() {
    ++seed.z;
    uvec3 v = seed*1664525u+1013904223u;
    v.x += v.y*v.z; v.y += v.z*v.x; v.z += v.x*v.y;
    v ^= v>>16u;
    v.x += v.y*v.z; v.y += v.z*v.x; v.z += v.x*v.y;
    return vec3(v>>8u)*(1./16777216.);
}

float lattice(ivec3 c) {
    uvec3 v = uvec3(c)*uvec3(0x8da6b343u,0xd8163841u,0xcb1ab31fu);
    uint h = v.x^v.y^v.z;
    h ^= h>>15; h *= 0x2c1b3c6du; h ^= h>>12; h *= 0x297a2d39u; h ^= h>>15;
    return float(h>>8)*(2./16777216.)-1;
}

// Smooth noise of unit variance.
float eddy(vec3 p) {
    vec3 c = floor(p), w = p-c;
    w = w*w*(3-2*w);
    ivec3 i = ivec3(c);
    vec4 a = vec4(lattice(i),lattice(i+ivec3(1,0,0)),lattice(i+ivec3(0,1,0)),lattice(i+ivec3(1,1,0)));
    vec4 b = vec4(lattice(i+ivec3(0,0,1)),lattice(i+ivec3(1,0,1)),lattice(i+ivec3(0,1,1)),lattice(i+ivec3(1,1,1)));
    a = mix(a,b,w.z);
    vec2 m = mix(a.xz,a.yw,w.x);
    return mix(m.x,m.y,w.y)*2.6;
}

// Radiance of the flames around a point. The grid holds their mean heat, but
// eddies below it spread the soot over some 300 K, and most of the visible
// light comes from its hottest shreds.
vec4 flames_at(vec3 p) {
    p = vec3(p.xy,.6*(p.z-6*s.window.z))*.45;
    float kelvin = 1450+150*clamp(.8*eddy(p)+.6*eddy(p*2.3+17),-2.2,2.2), ratio = 1450/kelvin;
    // Hotter soot radiates the same heat from less of it.
    return s.flame*exp(s.flame_rise*(1-ratio))*pow(ratio,4);
}

vec4 sky_light(vec3 d) {
    vec2 o = d.xy/(abs(d.x)+abs(d.y)+abs(d.z));
    if (d.z<0) return vec4(0);
    // The upper hemisphere alone, turned to fill the square.
    vec2 uv = .5+.5*vec2(o.x+o.y,o.x-o.y);
    return textureLod(sky,(uv*(vec2(textureSize(sky,0))-1)+.5)/vec2(textureSize(sky,0)),0);
}

vec3 turn(vec3 n, float mu, float phi) {
    float r = sqrt(max(0,1-mu*mu));
    float a = -1/((n.z>=0 ? 1. : -1.)+n.z), b = n.x*n.y*a, e = n.z>=0 ? 1. : -1.;
    vec3 x = vec3(1+e*n.x*n.x*a,e*b,-e*n.x), y = vec3(b,e+n.y*n.y*a,-n.y);
    return normalize(x*(r*cos(phi))+y*(r*sin(phi))+n*mu);
}

vec4 lobe(vec4 g, float mu) {
    vec4 d = 1+g*g-2*g*mu;
    return (1-g*g)/(4*pi*d*sqrt(d));
}

float lobe_cosine(float g, float u) {
    float q = (1-g*g)/(1-g+2*g*u);
    return clamp((1+g*g-q*q)/(2*g),-1,1);
}

// Light that the sun still has when it reaches a point in the smoke.
vec4 sunshine(vec3 p) {
    for (int i=s.block_count.w-1; i>=0; --i) {
        if (depth_in(i,p)<=0) continue;
        vec3 x = (p-s.low[i].xyz)/(s.high[i].xyz-s.low[i].xyz);
        vec2 m = (i==0 ? textureLod(t0,x,0) : i==1 ? textureLod(t1,x,0)
                : i==2 ? textureLod(t2,x,0) : textureLod(t3,x,0)).xy;
        return s.sunlight*exp(-m.x*s.organic-m.y*s.black);
    }
    return s.sunlight;
}

vec2 field_uv(vec2 p) { return (p-s.field.xy)/(vec2(s.field_size.xy)*s.field.w); }

// Scatters off the smoke at p, in direction d after the event.
void scatter(vec3 p, vec4 v, inout vec3 d, inout vec4 f, inout vec4 pdf, int band, inout vec4 sum) {
    vec4 a = v.x*s.organic*s.organic_albedo, b = v.y*s.black*s.black_albedo, all = a+b;
    vec4 share = a/max(all,vec4(1e-20));
    float lit = dot(d,s.sun.xyz);
    if (s.sun.w>0) {
        vec4 phase = share*lobe(s.organic_g,lit)+(1-share)*lobe(s.black_g,lit);
        sum += f*phase*sunshine(p)/dot(pdf,vec4(.25));
    }
    vec3 u = random();
    float mu = lobe_cosine(u.x<share[band] ? s.organic_g[band] : s.black_g[band],u.y);
    vec4 phase = share*lobe(s.organic_g,mu)+(1-share)*lobe(s.black_g,mu);
    f *= phase;
    pdf *= phase;
    d = turn(d,mu,2*pi*u.z);
    float scale = 1/pdf[band];
    f *= scale;
    pdf *= scale;
}

// Radiance that arrives at p from direction d.
vec4 walk(vec3 p, vec3 d, vec4 f, vec4 pdf, int band, bool flames) {
    vec4 sum = vec4(0);
    vec3 size = vec3(s.block_count.xyz)*s.blocks.w;
    int events = 0;
    for (int i=0; i<6000; ++i) {
        vec3 x = p-s.blocks.xyz;
        bool outside = any(lessThan(x,vec3(0))) || any(greaterThanEqual(x,size));
        if (outside) {
            if (d.z>0) return sum+f*sky_light(d)/dot(pdf,vec4(.25));
            // Open country lies beyond, in the clear.
            vec4 sky_up = sky_light(vec3(0,0,1))*pi;
            return sum+f*s.far*(s.sunlight*max(0,s.sun.z)*s.sun.w+sky_up)/(pi*dot(pdf,vec4(.25)));
        }
        ivec3 c = ivec3(x/s.blocks.w);
        float most = texelFetch(blocks,c,0).x;
        vec3 wall = (vec3(c)+step(0,d))*s.blocks.w;
        vec3 t = mix((wall-x)/d,vec3(1e9),equal(d,vec3(0)));
        float leave = max(0,min(min(t.x,t.y),t.z))+1e-4*s.blocks.w;
        vec3 u = random();
        float go = most>0 ? -log(1-u.x)/most : 1e9;
        bool event = go<leave;
        vec3 from = p;
        p += d*min(go,leave);

        vec2 at = field_uv(p.xy);
        if (p.z<textureLod(relief,at,0).x) {
            // Walks that start on the ground may graze it at first.
            float a = 0, b = 1;
            for (int k=0; k<6; ++k) {
                float m = .5*(a+b);
                vec3 q = mix(from,p,m);
                if (q.z<textureLod(relief,field_uv(q.xy),0).x) b = m; else a = m;
            }
            p = mix(from,p,a);
            at = field_uv(p.xy);
            vec4 land = textureLod(albedo,at,0);
            float direct = textureLod(relief,at,0).y*s.sun.w;
            if (direct>0) {
                vec2 ray = p.xy-s.sun.xy*(p.z/s.sun.z);
                vec4 through = textureLod(sunlit,(ray-s.shade.xy)/(vec2(s.shade_size.xy)*s.shade.w),0);
                sum += f*land*s.sunlight*through*(direct/(pi*dot(pdf,vec4(.25))));
            }
            f *= land;
            float keep = min(1,dot(f,vec4(.25))/dot(pdf,vec4(.25))*2);
            if (u.y>=keep || ++events>200) return sum;
            f /= keep;
            vec3 r = random();
            d = turn(vec3(0,0,1),sqrt(1-r.x),2*pi*r.y);
            p.z += .01;
            continue;
        }
        if (!event) continue;
        float h;
        vec4 v = smoke(p,h), all = min(extinction(v),vec4(most));
        if (flames) sum += f*v.z*flames_at(p)/(most*dot(pdf,vec4(.25)));
        if (u.y*most>=all[band]) {
            vec4 null = (most-all)/most;
            f *= null;
            pdf *= null;
            float scale = 1/pdf[band];
            f *= scale;
            pdf *= scale;
            continue;
        }
        f *= (v.x*s.organic*s.organic_albedo+v.y*s.black*s.black_albedo)/most;
        pdf *= all/most;
        float rest = dot(f,vec4(.25))/dot(pdf,vec4(.25));
        if (rest<=0) return sum;
        if (++events>3) {
            float keep = clamp(rest,.05,.98);
            if (u.z>=keep || events>1000) return sum;
            f /= keep;
        }
        scatter(p,v,d,f,pdf,band,sum);
    }
    return sum;
}
