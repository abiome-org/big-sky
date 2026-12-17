// What surrounds a level: its parent, or the wind for the coarsest one.
layout(constant_id=0) const bool nested = false;
layout(binding=2) uniform sampler3D outer_flow;
layout(binding=3) uniform sampler3D outer_gas;
layout(binding=4,std430) readonly buffer Surface { vec4 surface[]; };
layout(binding=5,std430) readonly buffer Nest {
    vec4 parent;
    ivec4 cells;
    ivec4 base[6], extent[6];
} nest;
layout(binding=6,std430) readonly buffer MarksDil { uint marks_dil[]; };
layout(binding=7) uniform sampler3D fine_eddies;

vec3 parent_texel(vec3 p) { return (p-nest.parent.xyz)/nest.parent.w+ghost; }

float carry() { return g.friction/.4*log(60/g.roughness)*g.seconds; }

// Eddies that the parent is too coarse to hold, with unit variance.
vec3 unresolved(vec3 p) {
    p.x -= carry();
    p /= 128*g.h;
    return .7071*(textureLod(fine_eddies,p,0).xyz+textureLod(fine_eddies,p.yxz*vec3(.73,.73,-.73)+.41,0).yxz*vec3(1,1,-1));
}

// Their standard deviation, from the rate at which the parent's eddies lose
// energy to its grid and the wind feeds eddies near the ground.
float unresolved_speed(vec3 x, vec3 size, float above) {
    vec3 a = textureLod(outer_flow,(x+vec3(1,0,0))/size,0).xyz-textureLod(outer_flow,(x-vec3(1,0,0))/size,0).xyz;
    vec3 b = textureLod(outer_flow,(x+vec3(0,1,0))/size,0).xyz-textureLod(outer_flow,(x-vec3(0,1,0))/size,0).xyz;
    vec3 c = textureLod(outer_flow,(x+vec3(0,0,1))/size,0).xyz-textureLod(outer_flow,(x-vec3(0,0,1))/size,0).xyz;
    vec3 stretch = vec3(a.x,b.y,c.z), shear = vec3(a.y+b.x,a.z+c.x,b.z+c.y);
    float strain = sqrt(2*dot(stretch,stretch)+dot(shear,shear))/(2*nest.parent.w);
    float loss = .03*pow(nest.parent.w,2)*pow(strain,3)+pow(g.friction,3)/(.4*max(above,g.h));
    return 1.2*pow(loss*g.h,1/3.);
}

vec4 outer_velocity(vec3 p, bool inflow) {
    if (nested) {
        vec3 x = parent_texel(p), size = vec3(nest.cells.xyz+2*ghost);
        float half_child = .5*g.h/nest.parent.w;
        vec4 v = vec4(0);
        v.x = textureLod(outer_flow,(x+vec3(.5-half_child,0,0))/size,0).x;
        v.y = textureLod(outer_flow,(x+vec3(0,.5-half_child,0))/size,0).y;
        v.z = textureLod(outer_flow,(x+vec3(0,0,.5-half_child))/size,0).z;
        if (inflow) {
            float above = p.z-g.origin.z-surface[column(ivec2(floor((p.xy-g.origin.xy)/g.h)))].x*g.h;
            v.xyz += unresolved_speed(x,size,above)*unresolved(p);
        }
        return v;
    }
    ivec2 c = clamp(ivec2(floor((p.xy-g.origin.xy)/g.h)),ivec2(0),g.n.xy-1);
    float above = p.z-g.origin.z-surface[column(c)].x*g.h;
    if (above<=0) return vec4(0);
    float wind = g.friction/.4*log((min(above,300)+g.roughness)/g.roughness);
    vec3 a = vec3(p.x-carry(),p.yz)/512, b = vec3(p.y,p.x-carry(),-p.z)/397;
    vec3 eddy = textureLod(outer_flow,a,0).xyz+textureLod(outer_flow,b+.37,0).yxz*vec3(1,1,-1);
    return vec4(vec3(wind,0,0)+eddy*.7071*g.gust*vec3(1,1,smoothstep(0,20,above)),0);
}

vec4 outer_air(vec3 p) {
    // The same eddies have already folded the edges of the smoke.
    if (nested) return textureLod(outer_gas,parent_texel(p-.8*g.h*unresolved(p))/vec3(nest.cells.xyz+2*ghost),0);
    return vec4(ambient(p.z)-1.0,0,0,0);
}
