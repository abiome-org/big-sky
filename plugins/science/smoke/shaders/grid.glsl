// One level of the staggered grid. `flow` holds (u,v,w,0) in RGBA16F with each
// velocity on the low face of its cell. `gas` holds (dr,h,o,s) in RGBA16F:
// density anomaly r - 1 over cool air (zero in sea-level air for full FP16
// precision), heat still bound in fuel gas over the enthalpy of air, and
// organic and black carbon densities in g/m3. Images carry two ghost cells.
#extension GL_EXT_control_flow_attributes : require

const int ghost = 2;
const float gravity = 9.81;
const float chi = .35;         // Heat a flame radiates away
const float r_flame = .2;      // Density ratio of gas burnt in just enough air

layout(push_constant) uniform Push {
    ivec3 n;         // Cells without ghosts
    float h;         // Spacing
    vec3 origin;     // Low corner of cell zero
    float dt;
    float mixing;    // Height of the inversion
    float lapse;     // Relative rise of potential temperature per metre above it
    float friction;  // Friction velocity of the wind
    float roughness;
    float seconds;
    float gust;      // Standard deviation of the inflow turbulence
    int level;       // Level index in stats
} g;

// Blocks of 8 x 8 x 4 cells, with room for one more layer of faces.
const uint block_row = 256; // Dispatched per row
ivec3 block_grid() { return g.n/ivec3(8,8,4)+1; }

// Per column, ghosts included: solid cells, canopy height in metres, canopy
// drag area density, ground height.
int column(ivec2 c) {
    c = clamp(c,ivec2(-ghost),g.n.xy+ghost-1)+ghost;
    return c.y*(g.n.x+2*ghost)+c.x;
}

float ambient(float z) {
    return 1/(1+g.lapse*max(0,z-g.mixing));
}

// Fuel gas burns as fast as eddies of one cell mix air into it, until the
// cell has no air left.
float burning(float h, float r) {
    return h*sqrt(gravity/(2*g.h))*clamp((r-r_flame)*4,0,1);
}
