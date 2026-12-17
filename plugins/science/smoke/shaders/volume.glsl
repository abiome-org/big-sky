// Smoke as light sees it. Each level of the simulation is one texture that
// holds organic aerosol and black carbon in g/m3, the absorption of flames in
// 1/m, and the temperature in thousands of kelvin. Finer levels take the place
// of coarser ones where they overlap. Colours are red, green, blue, 850 nm.
const float pi = 3.14159265;

layout(binding=0,std430) readonly buffer Scene {
    vec4 sun;             // Direction, and 1 if it is up
    vec4 sunlight;        // Irradiance normal to the sun
    vec4 flame;           // Radiance of a thick flame at 1450 K
    vec4 flame_rise;      // Its logarithmic growth with temperature there
    vec4 organic, organic_albedo, organic_g;   // Extinction m2/g, scattered share, asymmetry
    vec4 black, black_albedo, black_g;
    vec4 window;          // Absorption at 8-14 um by organics and black carbon, m2/g, and the time
    vec4 blocks;          // Low corner and size of the blocks
    ivec4 block_count;    // And the number of levels
    vec4 low[4], high[4]; // Boxes, coarse to fine, with the spacing in low.w
    vec4 field;           // Low corner and spacing of the ground rasters
    ivec4 field_size;
    vec4 shade;           // Low corner and spacing of the sunlight raster at z = 0
    ivec4 shade_size;
    ivec4 sky_size;       // Raster of light from the sky, over field
    vec4 far;             // Albedo of the ground beyond the rasters
} s;
layout(binding=1) uniform sampler3D v0;
layout(binding=2) uniform sampler3D v1;
layout(binding=3) uniform sampler3D v2;
layout(binding=4) uniform sampler3D v3;

vec4 level(int i, vec3 p) {
    vec3 x = (p-s.low[i].xyz)/(s.high[i].xyz-s.low[i].xyz);
    return i==0 ? textureLod(v0,x,0) : i==1 ? textureLod(v1,x,0) : i==2 ? textureLod(v2,x,0) : textureLod(v3,x,0);
}

// How far inside a level a point is, in cells.
float depth_in(int i, vec3 p) {
    vec3 d = min(p-s.low[i].xyz,s.high[i].xyz-p)/s.low[i].w;
    return min(min(d.x,d.y),d.z);
}

vec4 smoke(vec3 p, out float spacing) {
    for (int i=s.block_count.w-1; i>=0; --i) {
        float d = depth_in(i,p);
        if (d<=0) continue;
        spacing = s.low[i].w;
        vec4 v = level(i,p);
        // Levels differ in their eddies. Fade over a few cells.
        if (i>0 && d<8) {
            // The floor of a level is the ground, and its parent ends there too.
            vec3 side = min(p-s.low[i].xyz,s.high[i].xyz-p)/s.low[i].w;
            side.z = (s.high[i].z-p.z)/s.low[i].w;
            float edge = min(min(side.x,side.y),side.z);
            if (edge<8) v = mix(level(i-1,p),v,smoothstep(0,8,edge));
        }
        return v;
    }
    spacing = s.low[0].w;
    return vec4(0);
}

vec4 extinction(vec4 v) { return v.x*s.organic+v.y*s.black+v.z; }
