#include "sierra/geom_ops.hpp"
#include "sierra/plugin.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <unordered_map>

namespace {
using namespace sierra;
using B = BuiltinMaterial;
constexpr Vec3 up{0, 0, 1};
Vec3 radial(float a) {
    return {std::cos(a), std::sin(a), 0};
}

enum class Rock { Granite, Sandstone, Basalt, Limestone };

struct Plane {
    Vec3 n;
    float d;
    Plane(Vec3 normal, float offset) : n(normalize(normal)), d(offset / length(normal)) {}
    float distance(Vec3 p) const { return dot(n, p) - d; }
};

struct Block {
    std::vector<Plane> cuts;
    std::vector<Vec3> corners;
    std::vector<uint32_t> triangles;
    float area = 0;

    // Intersect triples of fracture planes. Adjacent faces share the same
    // corner indices, including where an oblique spall truncates a joint.
    bool close() {
        std::vector<std::vector<uint32_t>> faces(cuts.size());
        for (size_t i = 0; i < cuts.size(); ++i)
            for (size_t j = 0; j < i; ++j)
                for (size_t k = 0; k < j; ++k) {
                    auto a = cuts[i], b = cuts[j], c = cuts[k];
                    Vec3 bc = cross(b.n, c.n);
                    float det = dot(a.n, bc);
                    if (std::abs(det) < 1e-5f) continue;
                    Vec3 p = (bc * a.d + cross(c.n, a.n) * b.d + cross(a.n, b.n) * c.d) / det;
                    if (std::any_of(cuts.begin(), cuts.end(), [&](Plane q) { return q.distance(p) > .0001f; }))
                        continue;
                    if (std::any_of(corners.begin(), corners.end(), [&](Vec3 q) { return length_sq(q - p) < 1e-8f; }))
                        continue;
                    for (size_t f = 0; f < cuts.size(); ++f)
                        if (std::abs(cuts[f].distance(p)) < .0001f) faces[f].push_back(corners.size());
                    corners.push_back(p);
                }
        if (corners.size() < 4) return false;
        for (size_t i = 0; i < faces.size(); ++i) {
            auto& face = faces[i];
            if (face.size() < 3) continue;
            Vec3 center;
            for (auto j : face) center += corners[j];
            center *= 1.f / face.size();
            Basis basis = Basis::from_normal(cuts[i].n);
            auto angle = [&](uint32_t j) {
                Vec3 p = basis.to_local(corners[j] - center);
                return std::atan2(p.y, p.x);
            };
            std::sort(face.begin(), face.end(), [&](auto a, auto b) { return angle(a) < angle(b); });
            uint32_t mid = corners.size();
            corners.push_back(center);
            uint32_t a = face.back();
            for (auto b : face) {
                triangles.insert(triangles.end(), {a, b, mid});
                area += .5f * length(cross(corners[a] - center, corners[b] - center));
                a = b;
            }
        }
        return area > .004f;
    }

    // Bisect the longest edge until its samples resolve the weathering field.
    // Coarser sampling below grade reserves detail for exposed faces.
    Mesh tessellate(float spacing) const {
        Mesh m;
        m.positions = corners;
        std::unordered_map<uint64_t, uint32_t> edges;
        auto triangle = [&](auto&& self, uint32_t a, uint32_t b, uint32_t c) -> void {
            Vec3 x = m.positions[a], y = m.positions[b], z = m.positions[c];
            auto cost = [&](Vec3 p, Vec3 q) {
                float step = spacing * (1 + 4 * smoothstep(.04f, -.42f, (p.z + q.z) * .5f));
                return length_sq(p - q) / (step * step);
            };
            float ab = cost(x, y), bc = cost(y, z), ca = cost(z, x);
            if (bc > ab && bc >= ca) {
                std::swap(a, b);
                std::swap(b, c);
            } else if (ca > ab) {
                std::swap(a, c);
                std::swap(b, c);
            }
            Vec3 p = (m.positions[a] + m.positions[b]) * .5f;
            if (std::max({ab, bc, ca}) <= 1) {
                m.indices.insert(m.indices.end(), {a, b, c});
                return;
            }
            uint64_t key = (uint64_t(std::min(a, b)) << 32) | std::max(a, b);
            auto [it, added] = edges.try_emplace(key, m.positions.size());
            if (added) m.positions.push_back(p);
            uint32_t mid = it->second;
            self(self, a, mid, c);
            self(self, mid, b, c);
        };
        for (size_t i = 0; i < triangles.size(); i += 3)
            triangle(triangle, triangles[i], triangles[i + 1], triangles[i + 2]);
        return m;
    }
};

// Vertical projection of the actual broken surface. Use it for clast
// support, soil pockets and the boundary of wind-scoured snow.
struct Relief {
    static constexpr int size = 401;
    float pitch;
    std::vector<float> z;
    explicit Relief(float span) : pitch(span / (size - 1)), z(size * size, -10) {}
    int cell(float x) const { return std::clamp(int(std::round(x / pitch)) + size / 2, 0, size - 1); }
    float at(Vec3 p) const { return z[cell(p.y) * size + cell(p.x)]; }
    Vec3 point(int x, int y) const { return {(x - size / 2) * pitch, (y - size / 2) * pitch, z[y * size + x]}; }

    void project(const Mesh& m) {
        for (size_t i = 0; i < m.indices.size(); i += 3) {
            Vec3 a = m.positions[m.indices[i]], b = m.positions[m.indices[i + 1]], c = m.positions[m.indices[i + 2]];
            Vec3 u = b - a, v = c - a;
            float det = cross(u, v).z;
            if (det <= 1e-10f) continue;
            Vec3 lo = vmin(a, vmin(b, c)), hi = vmax(a, vmax(b, c));
            for (int y = cell(lo.y); y <= cell(hi.y); ++y)
                for (int x = cell(lo.x); x <= cell(hi.x); ++x) {
                    Vec3 d = point(x, y) - a;
                    float s = cross(d, v).z / det, t = cross(u, d).z / det;
                    if (s < 0 || t < 0 || s + t > 1) continue;
                    auto& h = z[y * size + x];
                    h = std::max(h, a.z + u.z * s + v.z * t);
                }
        }
    }
};

struct Outcrop {
    AssetGeometry& out;
    Seed seed;
    EnvState env;
    Rock rock;
    float width, depth, height, steepness, vegetation;
    Vec3 offset, bed, lean;
    Relief relief;
    MaterialId stone, grit, moss, snow;
    PartId ledge = out.register_part("Jointed bedrock", "geology.bedrock");
    PartId detached = out.register_part("Rockfall and exfoliation sheets", "geology.boulder");
    PartId scree = out.register_part("Talus and grus", "geology.talus");
    PartId crust = out.register_part("Crustose lichen", "vegetation.lichen");
    PartId mat = out.register_part("Cushion moss", "vegetation.moss");
    PartId grass = out.register_part("Mountain bunchgrass", "vegetation.grass");
    PartId brush = out.register_part("Crevice scrub", "vegetation.shrub");
    PartId litter = out.register_part("Needle cast", "ground.litter");
    PartId soil = out.register_part("Pocket soil", "terrain.soil");
    PartId drift = out.register_part("Ledge snow", "snow");

    Outcrop(AssetGeometry& asset, Seed key, const AssetParams& params, const EnvState& state, Rock type)
        : out(asset), seed(key), env(state), rock(type), width(clampf(params.get_float("width", 9), 2, 32)),
          depth(clampf(params.get_float("depth", 6.5f), 2, 24)),
          height(clampf(params.get_float("height", 4.2f), .75f, 18)),
          steepness(clampf(params.get_float("steepness", .75f), .3f, 1)),
          vegetation(saturate(params.get_float("vegetation", .7f))), relief(1.55f * std::max(width, depth)) {
        Rng r(seed.child("strike"));
        offset = r.unit_sphere() * 31;
        float dip = std::min(1.f, height / depth * 1.65f);
        bed = Vec3{r.range(-.09f, .09f), rock == Rock::Granite ? .21f : .082f, 0} * dip + up;
        lean = Vec3{-.24f, r.range(-.21f, 0), 0} * std::min(1.f, .72f * std::min(width, depth) / height);
        if (rock == Rock::Basalt) lean *= .47f;
        auto& hint = out.terrain_hint;
        hint.slope_deg = -3.2f;
        hint.relief_amplitude = 0;
        hint.preferred_target_z = height * .41f;
        hint.preferred_camera_dist = width * 1.53f;
        hint.accent_radius = width * .61f;
        hint.accent_material = mat_id(B::SierraSoil);
        hint.grass_density = vegetation;
        materials();
    }

    void materials() {
        auto mineral = out.custom_materials.get(mat_id(B::SierraGranite));
        if (rock == Rock::Sandstone) {
            // Fountain Formation, 400 through 950 nm.
            mineral.name = "fountain_sandstone";
            mineral.reflectance =
                Spectrum12({.057f, .066f, .076f, .091f, .119f, .183f, .224f, .239f, .246f, .251f, .243f, .237f});
            mineral.density_kg_m3 = 2260;
            mineral.bump_scale = 142;
        } else if (rock == Rock::Basalt) {
            mineral.name = "basalt_cliff";
            mineral.reflectance = Spectrum12::from_rgb_and_nir({.054f, .053f, .057f}, .074f);
            mineral.density_kg_m3 = 2940;
            mineral.bump_scale = 161;
        } else if (rock == Rock::Limestone) {
            mineral.name = "limestone_outcrop";
            mineral.reflectance = Spectrum12::from_rgb_and_nir({.39f, .337f, .243f}, .42f);
            mineral.density_kg_m3 = 2600;
            mineral.bump_scale = 108;
        } else {
            mineral.name = "Jointed Sierra granodiorite";
            mineral.bump_scale = 61;
        }
        mineral.bump_strength = .56f;
        mineral.roughness = .87f;
        mineral.coat_roughness = .5f;
        mineral.weathering_tint = mineral.reflectance.to_linear_srgb() * Vec3{.23f, .18f, .135f};
        stone = out.custom_materials.register_material(mineral);
        auto fines = out.custom_materials.get(mat_id(B::SierraSoil));
        fines.name = "decomposed_granite";
        fines.reflectance = Spectrum12({.11f, .133f, .149f, .171f, .2f, .231f, .25f, .267f, .277f, .29f, .3f, .32f});
        if (rock != Rock::Granite) {
            fines.name = mineral.name + " fines";
            fines.reflectance = mineral.reflectance;
        }
        grit = out.custom_materials.register_material(fines);
        auto pad = out.custom_materials.get(mat_id(B::MossLichen));
        pad.name = "Cushion moss";
        pad.reflectance = Spectrum12::from_rgb_and_nir({.042f, .069f, .012f}, .38f);
        pad.roughness = .98f;
        moss = out.custom_materials.register_material(pad);
        PhysicalMaterial ice;
        ice.name = "Wind packed snow";
        ice.reflectance = Spectrum12::from_rgb_and_nir({.85f, .89f, .94f}, .77f);
        ice.roughness = .92f;
        ice.density_kg_m3 = 310;
        ice.moisture_darkening = .08f;
        snow = out.custom_materials.register_material(ice);
    }

    float ground(Vec3 p) const {
        return geom_ops::sample_terrain_height(p.x, p.y, out.terrain_hint, out.cutouts, seed);
    }

    std::vector<Block> joints() const {
        bool columnar = rock == Rock::Basalt;
        bool layered = rock == Rock::Sandstone || rock == Rock::Limestone;
        int nx = columnar ? 11 : layered ? 4 : 5;
        int ny = columnar ? 8 : layered ? 3 : 4;
        float dx = width / nx, dy = depth / ny;
        struct Site {
            Vec3 pos;
            Seed key;
            bool interior;
        };
        std::vector<Site> sites;
        for (int j = -1; j <= ny; ++j)
            for (int i = -1; i <= nx; ++i) {
                Seed key = seed.child("joint", (j + 1) * 32 + i + 1);
                Rng r(key);
                float scatter = columnar ? .18f : .39f;
                float x = i + .5f - .5f * nx + r.range(-scatter, scatter);
                float y = j + .5f - .5f * ny + r.range(-scatter, scatter);
                x += columnar ? (j % 2 ? .25f : -.25f) : .16f * y;
                sites.push_back({{x * dx, y * dy, 0}, key, i >= 0 && j >= 0 && i < nx && j < ny});
            }

        // Throughgoing beds cross several joints. Granite unloads in much
        // thicker sheets than sandstone, with some joints terminating early.
        std::vector<float> beds;
        float step = columnar ? .55f : layered ? .115f : .32f;
        for (float t = step * .65f; t < 1.2f;) {
            beds.push_back(t * height);
            t += step * Rng(seed.child("bed", beds.size())).range(.46f, 1.52f);
        }
        std::vector<Block> blocks;
        for (auto& site : sites) {
            if (!site.interior) continue;
            Vec3 p = site.pos;
            float u = p.x / width, v = p.y / depth;
            float radius = std::hypot(u * 2, v * 2);
            Rng r(site.key.child("erosion"));
            if (radius > r.range(.94f, 1.22f)) continue;
            float dist = std::hypot((u + .10f) * 1.82f, (v + .12f) * 2.1f);
            float cap = 1 - std::pow(dist, 1.38f + 1.63f * steepness) * (1.19f - .6f * steepness);
            cap +=
                r.range(-.19f, .12f) - .39f * smoothstep(.03f, .49f, v + .46f * u) - .18f * smoothstep(.08f, .43f, u);
            if (cap < .04f) continue;
            float top = clampf(cap, .07f, 1.f) * height + dot(bed, p);
            std::vector<Plane> sides;
            // Anisotropic bisectors in the regional joint frame. Scaling
            // along strike broadens the ledges without changing their dip.
            for (auto& other : sites) {
                Vec3 delta = (other.pos - p) / Vec3{dx, dy, 1};
                if (length_sq(delta) > 7 || &other == &site) continue;
                Vec3 n = normalize(delta / Vec3{dx, dy, 1});
                float d = dot(n, (other.pos + p) * .5f);
                n.z = -dot(n, lean);
                sides.emplace_back(n, d);
            }
            float low = -height - depth;
            for (size_t k = 0; k <= beds.size(); ++k) {
                bool last = k == beds.size() || beds[k] >= top - .055f * height;
                Seed layer = site.key.child("sheet", k);
                Rng g(layer);
                if (!last && (beds[k] < dot(bed, p) + .09f || g.chance(columnar ? .73f : layered ? .08f : .36f)))
                    continue;
                float high = last ? top : beds[k];
                Block b;
                float gap = std::min(dx, dy) * g.range(.005f, columnar ? .024f : .026f);
                for (auto q : sides) {
                    float retreat = gap;
                    if (!columnar && g.chance(layered ? .48f : .19f))
                        retreat += std::min(dx, dy) * g.range(.016f, .112f);
                    b.cuts.emplace_back(q.n, q.d - retreat);
                }
                b.cuts.emplace_back(-up, .8f);
                if (low > -height) b.cuts.emplace_back(-bed, -low + .004f);
                Vec3 slope = last ? radial(g.uniform() * kTwoPi) * g.range(.04f, layered ? .13f : .39f) : Vec3{};
                b.cuts.emplace_back(bed + slope, high + dot(slope, p));
                // Oblique conjugate cuts truncate free corners and leave
                // wedges projecting beyond the more deeply recessed beds.
                int facets = columnar ? 2 : 6;
                for (int f = 0; f < facets; ++f) {
                    Vec3 n = radial(g.uniform() * kTwoPi);
                    float run = std::hypot(dx * n.x, dy * n.y) * g.range(.29f, .67f);
                    float tilt = g.range(.23f, 1.24f);
                    n.z = -dot(n, lean);
                    b.cuts.emplace_back(n + bed * tilt, dot(n, p) + run + tilt * high);
                }
                bool split = !columnar && g.chance(layered ? .26f : .67f);
                if (split) {
                    Vec3 dir = radial(g.range(-.28f, .28f) + (g.chance(.55f) ? .71f : 2.02f));
                    dir.z = g.range(-.6f, .44f);
                    float d =
                        dot(dir, p) + dir.z * (high - dot(bed, p) - .37f * step * height) + dx * g.range(-.21f, .21f);
                    Block wedge = b;
                    wedge.cuts.emplace_back(-dir, -d - .009f);
                    b.cuts.emplace_back(dir, d - .009f);
                    if (wedge.close()) blocks.push_back(std::move(wedge));
                }
                if (b.close()) blocks.push_back(std::move(b));
                low = high;
                if (last) break;
            }
        }
        return blocks;
    }

    void fracture(Mesh& m, const Block& block, float scale) const {
        // Recede around the intersections of planes, preserving flat
        // interiors. Broader erosion channels cut soluble limestone.
        for (Vec3& p : m.positions) {
            Vec3 q = p + offset;
            float chips = fbm(q * 8, 3);
            float bevel = scale * (.062f + .093f * env.weathering) * (1 + chips);
            Vec3 dir;
            float weight = 0;
            for (auto plane : block.cuts) {
                float f = smoothstep(-bevel, 0, plane.distance(p));
                dir += plane.n * f;
                weight += f;
            }
            float edge = saturate(weight - 1);
            float wear = edge * bevel * (.23f + .34f * std::max(0.f, chips));
            float rough = .073f * fbm(q * 2.3f, 4) + .028f * chips + .013f * gradient_noise(q * 23);
            if (rock == Rock::Basalt) rough *= .45f;
            if (rock == Rock::Sandstone) {
                float h = dot(p, bed) + .027f * fbm(q, 3);
                rough += .058f * fbm({q.x * .6f, q.y * .6f, h * 12}, 3);
            }
            if (rock == Rock::Limestone) rough -= .086f * smoothstep(.14f, .52f, fbm(q * Vec3{6, 6, 1.8f}, 3));
            p += normalize(dir) * (rough * scale - wear);
            // Both walls of a joint inherit the same long-wavelength bends.
            float shift = .176f * fbm(q * 1.24f, 3) + .028f * gradient_noise(q * 5);
            p += Vec3{shift, -.61f * shift, .43f * shift} * scale;
        }
        geom_ops::compute_normals(m);
        m.positions.shrink_to_fit();
        m.indices.shrink_to_fit();
    }

    // Cut the trace of a blind fracture through the face triangles. A central
    // recessed lip and two shoulders keep cracks narrow at coarse mesh scales.
    void fissure(Mesh& m, Seed key) const {
        Rng r(key);
        auto bounds = geom_ops::compute_mesh_bounds(m);
        Vec3 center = bounds.center();
        if (bounds.max.z < .15f || max_component(bounds.extent()) < .56f) return;
        Vec3 n = radial(r.chance(.5f) ? .53f : 2.26f);
        n.z = r.range(-.81f, .61f);
        if (r.chance(rock == Rock::Sandstone ? .83f : .35f)) n = bed + n * .087f;
        std::vector<float> field;
        float shift = r.range(-.21f, .21f);
        for (auto p : m.positions)
            field.push_back(dot(p - center, n) + shift + .048f * fbm(p * 4 + offset, 4) +
                            .015f * gradient_noise(p * 15));
        auto faces = std::move(m.indices);
        m.indices.clear();
        std::unordered_map<uint64_t, uint32_t> cuts;
        auto split = [&](uint32_t a, uint32_t b) {
            // Always index the three new vertices from the positive side.
            uint64_t edge = (uint64_t(a) << 32) | b;
            auto [it, fresh] = cuts.try_emplace(edge, m.positions.size());
            if (fresh) {
                float t = field[a] / (field[a] - field[b]);
                Vec3 p = lerp(m.positions[a], m.positions[b], t);
                Vec3 normal = normalize(lerp(m.normals[a], m.normals[b], t));
                float opening = smoothstep(-.41f, .17f, fbm(p * 1.58f + offset, 3));
                opening *= .012f + .008f * gradient_noise(p * 12);
                float w = clampf(.47f * opening / length(m.positions[a] - m.positions[b]), .021f, .31f);
                m.positions.push_back(lerp(m.positions[a], m.positions[b], std::max(.12f * t, t - w)));
                m.positions.push_back(p - normal * opening);
                m.positions.push_back(lerp(m.positions[a], m.positions[b], std::min(.88f + .12f * t, t + w)));
            }
            return it->second;
        };
        for (size_t i = 0; i < faces.size(); i += 3) {
            uint32_t a = faces[i], b = faces[i + 1], c = faces[i + 2];
            auto side = [&](uint32_t v) { return field[v] >= 0; };
            if (side(a) == side(b) && side(a) == side(c)) {
                m.indices.insert(m.indices.end(), {a, b, c});
                continue;
            }
            if (side(a) == side(b)) {
                std::swap(a, c);
                std::swap(b, c);
            } else if (side(a) == side(c)) {
                std::swap(a, b);
                std::swap(b, c);
            }
            uint32_t l = side(a) ? split(a, b) : split(b, a) + 2;
            uint32_t h = side(a) ? split(a, c) : split(c, a) + 2;
            int step = side(a) ? 1 : -1;
            m.indices.insert(m.indices.end(), {a, l, h});
            for (int j = 0; j < 2; ++j) {
                m.indices.insert(m.indices.end(), {l, l + step, h + step, l, h + step, h});
                l += step;
                h += step;
            }
            m.indices.insert(m.indices.end(), {l, b, c, l, c, h});
        }
        geom_ops::compute_normals(m);
        m.positions.shrink_to_fit();
        m.indices.shrink_to_fit();
    }

    void mass() {
        auto blocks = joints();
        float area = 0;
        for (auto& b : blocks) area += b.area;
        float spacing = std::sqrt(area / 143000);
        // The surface area estimate misses the cost of long, thin
        // wedges. Reserve room for the apron, vegetation and snow before
        // committing the blocks to the Embree bake.
        constexpr size_t budget = 478000;
        spacing *= std::max(1.f, std::sqrt(height / std::min(width, depth)));
        for (;;) {
            size_t vertices = 0;
            out.meshes.clear();
            for (auto& b : blocks) {
                Mesh m = b.tessellate(spacing);
                fracture(m, b, rock == Rock::Basalt ? .52f : 1.f);
                fissure(m, seed.child("crack", out.meshes.size()));
                vertices += m.positions.size();
                if (vertices > budget) break;
                m.name = "Fractured bed";
                m.default_material = stone;
                m.default_part = ledge;
                out.meshes.push_back(std::move(m));
            }
            if (vertices <= budget) break;
            spacing *= 1.21f;
        }
        for (const auto& m : out.meshes) relief.project(m);
        // Frame the bedrock independently of the surrounding meadow and apron.
        out.bounds = geom_ops::compute_asset_bounds(out);
    }

    Block spall(Seed key) const {
        Block b;
        Rng r(key);
        for (int i = 0; i < 3; ++i)
            for (float sign : {-1.f, 1.f}) {
                Vec3 n = r.unit_sphere() * .32f;
                n[i] = sign;
                b.cuts.emplace_back(n, r.range(.71f, 1.03f));
            }
        for (int i = 0; i < 10; ++i) b.cuts.emplace_back(r.unit_sphere(), r.range(.68f, 1.17f));
        b.close();
        return b;
    }

    // Map the cliff toe before adding fallen blocks. Each azimuth feeds a
    // different length of runout, with fines continuing beyond the cobbles.
    std::array<float, 256> toe{};
    float runout(Vec3 p) const {
        float u = std::atan2(p.y, p.x) * toe.size() / kTwoPi + toe.size();
        int i = int(u);
        float rim = lerpf(toe[i % toe.size()], toe[(i + 1) % toe.size()], u - i);
        return std::hypot(p.x, p.y) - rim;
    }

    float apron(Vec3 p) const {
        p.z = 0;
        float h = ground(p);
        float d = runout(p);
        if (d < -1 || d > 2.2f) return h;
        float debris = fbm(offset + p * 1.05f, 4);
        float bank = (.39f + .39f * debris + .06f * gradient_noise(p * 13)) * smoothstep(-1, -.21f, d) *
                     smoothstep(1.25f + 1.4f * debris, -.34f, d);
        return h + std::max(0.f, bank);
    }

    size_t apronIndex;
    static constexpr int grid = 310;

    float surface(Vec3 p) const {
        const auto& mesh = out.meshes[apronIndex];
        float x = grid * (.5f + p.x / (width * 1.35f + 5)), y = grid * (.5f + p.y / (depth * 1.35f + 5));
        float base = ground(p);
        if (x < 0 || x >= grid || y < 0 || y >= grid) return base;
        int a = int(y) * (grid + 1) + int(x);
        float u = x - int(x), v = y - int(y);
        auto z = [&](int i) { return mesh.positions[a + i].z; };
        float height =
            z(0) * (1 - std::max(u, v)) + z(grid + 2) * std::min(u, v) + z(u > v ? 1 : grid + 1) * std::abs(u - v);
        return std::max(height, base);
    }

    void colluvium() {
        std::array<float, 256> rim{};
        for (size_t i = 0; i < rim.size(); ++i) {
            Vec3 ray = radial(i * kTwoPi / rim.size());
            for (float t = 0; t < relief.pitch * Relief::size * .5f; t += relief.pitch)
                if (relief.at(ray * t) > ground(ray * t) + .08f) rim[i] = t;
        }
        for (size_t i = 0; i < toe.size(); ++i)
            for (int j = -4; j <= 4; ++j) toe[i] += rim[(i + j + toe.size()) % toe.size()] * (5 - std::abs(j)) * .04f;
        Mesh m;
        m.name = "Colluvial slope";
        m.default_material = grit;
        m.default_part = scree;
        apronIndex = out.meshes.size();
        constexpr int n = grid;
        auto earth = out.custom_materials.get(mat_id(B::SierraSoil)).reflectance;
        auto fines = out.custom_materials.get(grit).reflectance;
        m.vertex_albedo.reserve((n + 1) * (n + 1));
        for (int j = 0; j <= n; ++j)
            for (int i = 0; i <= n; ++i) {
                Vec3 p{(float(i) / n - .5f) * (width * 1.35f + 5), (float(j) / n - .5f) * (depth * 1.35f + 5), 0};
                float base = ground(p);
                p.z = apron(p) - .009f;
                float mix = smoothstep(.006f, .158f, p.z - base);
                m.vertex_albedo.emplace_back(lerp(earth.to_linear_srgb(), fines.to_linear_srgb(), mix),
                                             lerpf(earth.nir_850nm(), fines.nir_850nm(), mix));
                uint32_t k = m.positions.size();
                m.positions.push_back(p);
                SurfaceAttrs a;
                a.color_jitter = clampf(2 * fbm(p * 3, 3) - .61f, -1, 1);
                a.height_above_ground = 0;
                m.attrs.push_back(a);
                if (i && j) m.indices.insert(m.indices.end(), {k - n - 2, k - n - 1, k, k - n - 2, k, k - 1});
            }
        geom_ops::compute_normals(m);
        m.positions.shrink_to_fit();
        m.attrs.shrink_to_fit();
        m.indices.shrink_to_fit();
        out.meshes.push_back(std::move(m));
    }

    void rockfall() {
        float size = std::min({width / 9, depth / 6.5f, height / 4.2f, 1.55f});
        for (int i = 0; i < 166; ++i) {
            Seed key = seed.child("rockfall", i);
            Rng r(key);
            bool sheet = i < 36;
            float a = r.range(-.28f, kPi + .28f);
            float range = sheet ? r.range(.18f, .53f) : r.range(.365f, .71f);
            Vec3 foot = radial(a) * Vec3{width, depth, 0} * range;
            float support = std::max(surface(foot), relief.at(foot));
            if (support > height * .8f || (!sheet && support > surface(foot) + .21f)) continue;
            float radius = size * r.range(.164f, .74f);
            Vec3 radii{radius, radius * r.range(.44f, .87f),
                       radius * (sheet ? r.range(.13f, .33f) : r.range(.41f, .87f))};
            Mat4 rot = Mat4::rotation_z(a - kHalfPi + r.range(-.82f, .82f)) *
                       Mat4::rotation_x(r.range(sheet ? -.54f : -.97f, .19f)) *
                       Mat4::rotation_y(r.range(-.32f, .32f));
            auto b = spall(key.child("cleavage"));
            Mesh m = b.tessellate(.135f);
            fracture(m, b, 1);
            float rest = -100;
            for (auto& p : m.positions) {
                p = foot + rot.transform_vector(p * radii);
                rest = std::max(rest, std::max(surface(p), relief.at(p)) - p.z);
            }
            if (rest > support + radii.z + .14f * radius) continue;
            for (auto& p : m.positions) p.z += rest - radii.z * (sheet ? .31f : .63f);
            geom_ops::compute_normals(m);
            for (size_t j = 0; j < m.positions.size(); ++j) {
                Vec3& p = m.positions[j];
                p += m.normals[j] * (.058f * radius * fbm(p * 9 + offset, 3));
            }
            geom_ops::compute_normals(m);
            if (radius > .39f) fissure(m, key.child("crack"));
            m.name = sheet ? "Exfoliation slab" : "Detached joint block";
            m.default_material = stone;
            m.default_part = detached;
            relief.project(m);
            out.meshes.push_back(std::move(m));
        }
    }

    uint32_t prototype(Prototype p) {
        uint32_t id = out.add_prototype(std::move(p));
        out.instances.push_back({id, {}, {}});
        return id;
    }

    uint32_t cushion(MaterialId material, PartId part, Seed key) {
        Prototype p;
        p.name = part == mat ? "Moss pillow" : "Trapped humus";
        RockOptions opts;
        opts.subdivisions = 2;
        opts.fracture_strength = .07f;
        opts.material = material;
        opts.part = part;
        p.meshes.push_back(geom_ops::make_displaced_rock(key, {1, .82f, .36f}, opts));
        Mesh& lump = p.meshes.front();
        for (auto& v : lump.positions) v *= 1 + .51f * fbm(v * 3, 3);
        geom_ops::compute_normals(lump);
        if (part == mat) {
            CurveSet pile;
            pile.part = mat;
            pile.material = moss;
            for (size_t i = 0; i < lump.positions.size(); ++i) {
                Vec3 v = lump.positions[i];
                if (v.z < .05f) continue;
                Rng blade(key.child("shoot", i));
                for (int j = 0; j < 4; ++j) {
                    Vec3 tip = v + lump.normals[i] * blade.range(.05f, .14f) + blade.unit_sphere() * .071f;
                    pile.add_strand({v * .87f, v, tip}, {.022f, .016f, .004f}, blade.range(-.65f, .89f));
                }
            }
            p.curves.push_back(std::move(pile));
        }
        return prototype(std::move(p));
    }

    // Colonies spread in overlapping lobes, only a millimetre or two
    // proud of the rock. Fold their margins below the supporting face.
    uint32_t colony(bool orange) {
        auto pigment = out.custom_materials.get(mat_id(B::MossLichen));
        pigment.name = orange ? "Orange crust" : "Sulphur crust";
        pigment.reflectance =
            Spectrum12::from_rgb_and_nir(orange ? Vec3{.48f, .157f, .008f} : Vec3{.26f, .32f, .021f}, .39f);
        Prototype p;
        p.name = pigment.name;
        Mesh m;
        m.default_material = out.custom_materials.register_material(pigment);
        m.default_part = crust;
        for (int j = 0; j < 13; ++j) {
            Rng r(seed.child("areole", j));
            Vec3 center = radial(j * 2.4f) * std::sqrt(j / 13.f);
            uint32_t a = m.positions.size();
            m.positions.push_back(center + up * r.range(.055f, .14f));
            for (int k = 0; k < 8; ++k) {
                Vec3 dir = radial(k * kPi / 4);
                m.positions.push_back(center + dir * r.range(.16f, .42f) - up * .036f);
                m.indices.insert(m.indices.end(), {a, a + 1 + k, a + 1 + (k + 1) % 8});
            }
        }
        geom_ops::compute_normals(m);
        geom_ops::ensure_attrs(m);
        p.meshes.push_back(std::move(m));
        return prototype(std::move(p));
    }

    void patina() {
        AttrBakeOptions bake;
        bake.ao_samples = 12;
        bake.ao_radius = .89f;
        geom_ops::populate_surface_attrs(out, bake);
        uint32_t orange = colony(true), sulphur = colony(false);
        auto& mineral = out.custom_materials.get(stone);
        Vec3 base = mineral.reflectance.to_linear_srgb();
        float nir = mineral.reflectance.nir_850nm();
        uint32_t pillow = cushion(moss, mat, seed.child("cushion"));
        float age = env.weathering, wet = env.moisture;
        for (size_t k = 0; k < out.meshes.size(); ++k) {
            auto& m = out.meshes[k];
            if (m.default_part == scree) continue;
            Seed key = seed.child("surface", k);
            float shade = Rng(key).range(.78f, 1.15f);
            m.vertex_albedo.reserve(m.positions.size());
            std::vector<float> lichen;
            for (size_t j = 0; j < m.positions.size(); ++j) {
                Vec3 p = m.positions[j], n = m.normals[j], q = p + offset;
                auto& a = m.attrs[j];
                a.height_above_ground -= surface(p);
                float baseWet = smoothstep(.89f, .04f, a.height_above_ground);
                float aspect = saturate(.5f + .5f * n.y);
                float lee = .53f * (1 - a.sky_exposure) + .47f * (1 - a.ao);
                float edge = saturate(2.4f * a.curvature) * a.ao;
                float grain = fbm(q * 11, 3);
                float streak = fbm(q * Vec3{7, 7, .57f}, 3) + .21f * gradient_noise(q * Vec3{37, 37, 1.5f});
                float under = smoothstep(.01f, .38f, relief.at(p) - p.z) * (1 - std::abs(n.z));
                float rain = (.69f * a.drip_factor + .78f * under) * smoothstep(-.14f, .34f, streak);
                a.drip_factor = saturate(rain * (.63f + age));
                a.wear = saturate(age * (.34f + .77f * lee + .54f * rain));
                a.moisture = saturate(wet * (.11f + .32f * baseWet + .36f * lee + .16f * aspect) + .12f * rain);
                a.color_jitter = clampf(1.85f * grain + .94f * fbm(q * 2, 3) + edge - .65f * rain, -1, 1);

                float band = dot(bed, p) + .042f * fbm(q * .9f, 3);
                float vein = fbm({q.x * .51f, q.y * .51f, band * 9}, 3);
                float flake = gradient_noise(q * 23) + .6f * gradient_noise(q * 57);
                float value = shade * (1 + .32f * edge + .62f * grain + .45f * flake) *
                              (1 - .74f * saturate(-a.curvature * 1.8f));
                if (rock == Rock::Sandstone) value *= 1 + 1.07f * vein;
                Vec3 color = base * value;
                float ir = nir * value;
                float varnish = saturate(age * (rain * 1.72f + .41f * lee));
                color = lerp(color, Vec3{.041f, .023f, .015f}, varnish);
                if (rock == Rock::Granite) {
                    float feldspar = smoothstep(.23f, .48f, vein + .21f * flake);
                    color = lerp(color, {.49f, .42f, .35f}, feldspar);
                    ir = lerpf(ir, .51f, feldspar);
                }
                ir = lerpf(ir, .072f, varnish);

                float bloom = fbm(q * 4, 4) + .46f * gradient_noise(q * 17) + .31f * gradient_noise(q * 39);
                float sunny = saturate(a.sky_exposure + .21f * (1 - aspect) - .32f * baseWet);
                float cover = smoothstep(.51f, .615f, bloom + .48f * sunny + .29f * age - .26f);
                cover *= saturate(age * 2.2f) * smoothstep(.2f, .63f, sunny) * (1 - env.burn_severity);
                float gold = smoothstep(-.05f, .08f, gradient_noise(q * 1.8f));
                color = lerp(color, lerp({.29f, .343f, .047f}, {.58f, .218f, .012f}, gold), .56f * cover);
                ir = lerpf(ir, .395f, cover);
                lichen.push_back(cover);
                float damp = .29f * baseWet + .49f * lee + .18f * aspect + .51f * wet + .76f * grain;
                float growth = smoothstep(.68f, 1.07f, damp) * saturate(2 * age) * (1 - env.burn_severity);
                color = lerp(color, {.041f, .074f, .014f}, growth);
                ir = lerpf(ir, .36f, growth);
                m.vertex_albedo.emplace_back(color, ir);
                if (growth < .37f || n.z < -.21f || a.ao < .14f || p.z < -.36f) continue;
                Rng r(key.child("moss", j));
                if (!r.chance(.54f * growth)) continue;
                auto frame = Basis::from_normal(n);
                float s = r.range(.018f, .073f) * growth;
                InstanceState state;
                state.tint_scale = Vec3(r.range(.54f, 1.36f));
                out.instances[pillow].add(
                    Mat4::from_basis(frame.tangent * s, frame.bitangent * s, n * s, p - n * (.185f * s)), state);
            }
            m.face_parts.reserve(m.triangle_count());
            for (size_t i = 0; i < m.indices.size(); i += 3) {
                float total = lichen[m.indices[i]] + lichen[m.indices[i + 1]] + lichen[m.indices[i + 2]];
                m.face_parts.push_back(total > 1.5f ? crust : m.default_part);
                if (total < .43f) continue;
                Vec3 a = m.positions[m.indices[i]], b = m.positions[m.indices[i + 1]],
                     c = m.positions[m.indices[i + 2]];
                Vec3 normal = cross(b - a, c - a);
                Rng r(key.child("colony", i / 3));
                if (!r.chance(total * .44f) || length_sq(normal) < 1e-8f) continue;
                Basis frame = Basis::from_normal(normal);
                Vec3 axis = frame.to_world(radial(r.uniform() * kTwoPi));
                Vec3 p = lerp(a, lerp(b, c, r.uniform()), std::sqrt(r.uniform()));
                float size = r.range(.004f, .023f);
                InstanceState state;
                state.tint_scale = Vec3(r.range(.43f, 1.19f));
                auto xf = Mat4::from_basis(axis * size, cross(frame.normal, axis) * size, frame.normal * size, p);
                bool gold = gradient_noise((p + offset) * 1.8f) > 0;
                out.instances[gold ? orange : sulphur].add(xf, state);
            }
        }
    }

    void talus() {
        uint32_t first = out.instances.size();
        for (int i = 0; i < 32; ++i) {
            Seed key = seed.child("fragment", i);
            Prototype p;
            p.name = "Fracture chips";
            auto b = spall(key);
            Mesh m = b.tessellate(i < 12 ? .29f : 3.f);
            fracture(m, b, .59f);
            m.default_material = stone;
            m.default_part = scree;
            geom_ops::ensure_attrs(m);
            for (size_t j = 0; j < m.attrs.size(); ++j) {
                m.attrs[j].height_above_ground = .56f + .09f * m.positions[j].z;
                m.attrs[j].sky_exposure = .53f + .46f * m.normals[j].z;
                m.attrs[j].color_jitter = .89f * gradient_noise(m.positions[j] * 2);
            }
            p.meshes.push_back(std::move(m));
            prototype(std::move(p));
        }

        for (int i = 0; i < 52700; ++i) {
            Rng r(seed.child("talus", i));
            float a = r.range(-.59f, kPi + .59f);
            if (r.chance(.17f)) a += kPi;
            float t = r.uniform();
            float tongue = 3.19f + .71f * std::sin(a * 6) + .47f * std::sin(a * 11);
            Vec3 dir = radial(a);
            Vec3 pos = dir * (1 - runout(dir) - .37f + t * tongue);
            pos.z = surface(pos);
            if (relief.at(pos) > pos.z + .07f) continue;
            float patch = fbm(offset + pos * 1.12f, 3);
            if (!r.chance(.91f - .59f * t + 1.49f * patch)) continue;
            float maxRadius = lerpf(.205f, .018f, smoothstep(.06f, 1, t));
            float s = r.uniform();
            float radius = .014f + (maxRadius - .014f) * s * s * s * s;
            if (i > 13900) radius *= .39f;
            float h = radius * r.range(.32f, .97f);
            pos.z += h * r.range(.04f, .49f);
            Mat4 xf = Mat4::translation(pos) * Mat4::rotation_z(r.uniform() * kTwoPi) *
                      Mat4::rotation_y(r.range(-.53f, .53f)) * Mat4::scale({radius, radius * r.range(.4f, 1), h});
            InstanceState st;
            float tint = r.range(.45f, 1.48f);
            st.tint_scale = Vec3{tint, tint * r.range(.87f, 1.08f), tint * r.range(.77f, 1.17f)};
            st.nir_scale = tint;
            if (radius < .047f && r.chance(.68f)) st.material_override = grit;
            unsigned id = radius > .068f ? r.range_int(0, 11) : r.range_int(12, 31);
            out.instances[first + id].add(xf, st);
        }
    }

    Prototype tuft(Seed key, bool green) const {
        Prototype p;
        p.name = green ? "Live fescue" : "Cured fescue";
        CurveSet live, dry;
        live.material = mat_id(B::LiveGrass);
        dry.material = mat_id(B::DryGrass);
        live.part = dry.part = grass;
        for (int j = 0; j < 129; ++j) {
            Rng r(key.child("blade", j));
            Vec2 v = r.disk();
            Vec3 dir{v.x, v.y, 0};
            Vec3 root = dir * .057f;
            float h = r.range(.16f, .437f);
            float w = r.range(.00084f, .0023f);
            float curl = dot(v, v) * r.range(.62f, 1.46f);
            Vec3 lean = (dir + Vec3{.23f, 0, 0}) * h;
            auto blade = [&](float t) {
                return root + up * (h * (t - curl * t * t * t)) + lean * (t * (.22f + .75f * t));
            };
            auto& set = r.chance(green ? .14f + .4f * curl : .93f) ? dry : live;
            set.add_strand({root, blade(.31f), blade(.63f), blade(.86f), blade(1)},
                           {w, w, .79f * w, .52f * w, .00007f}, r.range(-1, .9f));
            if (j < 9) {
                Vec3 tip = root * 2.7f + up * r.range(.34f, .55f);
                dry.add_strand({root, tip * .6f, tip, tip + up * .046f, tip + up * .081f},
                               {.0011f, .001f, .00064f, .0031f, .00012f}, r.uniform());
            }
        }
        p.curves.push_back(std::move(live));
        p.curves.push_back(std::move(dry));
        return p;
    }

    Prototype shrub(Seed key) const {
        Prototype p;
        p.name = "Rock spiraea";
        CurveSet stems;
        stems.type = CurveSet::CurveType::RoundBSpline;
        stems.material = mat_id(B::PonderosaBarkOuter);
        stems.part = brush;
        Mesh leaves;
        leaves.double_sided = true;
        leaves.default_material = mat_id(B::LiveGrass);
        leaves.default_part = brush;
        for (int j = 0; j < 13; ++j) {
            Seed branch = key.child("stem", j);
            Rng r(branch);
            Vec3 dir = radial(j * 2.4f) * r.range(.17f, .54f);
            Vec3 joint = dir * .46f + up * r.range(.04f, .21f);
            Vec3 kink = joint + r.unit_sphere() * .118f + up * .105f;
            Vec3 end = dir + up * r.range(.35f, .69f);
            stems.add_strand({{}, joint, kink, end}, {.021f, .014f, .009f, .002f});
            for (int i = 0; i < 12; ++i) {
                Rng twig(branch.child("twig", i));
                Vec3 base = lerp(kink, end, i / 11.f);
                Vec3 lateral = radial(i * 2.4f) * twig.range(.09f, .235f) + up * twig.range(.035f, .17f);
                Vec3 tip = base + lateral, mid = lerp(base, tip, .5f) - up * .029f;
                stems.add_strand({base, mid, tip}, {.0038f, .0021f, .0007f});
                if (twig.chance(.11f + .83f * env.burn_severity)) continue;
                for (int k = 0; k < 21; ++k) {
                    float t = .23f + .038f * k;
                    Vec3 root = lerp(lerp(base, mid, t), lerp(mid, tip, t), t);
                    Vec3 axis = radial(k * 2.4f) + up * twig.range(-.47f, .83f) + lateral * 2;
                    Vec3 top = root + axis * twig.range(.026f, .055f);
                    Vec3 blade = lerp(root, top, .56f) + up * .008f;
                    Vec3 w = normalize(cross(axis, up + twig.unit_sphere() * .65f)) * twig.range(.008f, .016f);
                    uint32_t a = leaves.positions.size();
                    leaves.positions.insert(leaves.positions.end(), {root, blade - w, top, blade + w});
                    leaves.indices.insert(leaves.indices.end(), {a, a + 1, a + 2, a, a + 2, a + 3});
                    SurfaceAttrs attr;
                    attr.color_jitter = twig.range(-.9f, .94f);
                    leaves.attrs.insert(leaves.attrs.end(), 4, attr);
                }
            }
        }
        geom_ops::compute_normals(leaves);
        p.meshes.push_back(std::move(leaves));
        p.curves.push_back(std::move(stems));
        return p;
    }

    void ecology() {
        if (vegetation <= 0) return;
        uint32_t plants = out.instances.size();
        for (int i = 0; i < 12; ++i) prototype(tuft(seed.child("tuft", i), i < 6));
        uint32_t shrubs = out.instances.size();
        for (int i = 0; i < 4; ++i) prototype(shrub(seed.child("shrub", i)));
        uint32_t humus = cushion(mat_id(B::DampSoil), soil, seed.child("soil"));

        Prototype cast;
        cast.name = "Windblown pine litter";
        CurveSet needles;
        needles.part = litter;
        needles.material = mat_id(B::PonderosaNeedleDry);
        for (int j = 0; j < 49; ++j) {
            Rng r(seed.child("needle", j));
            Vec2 disk = r.disk() * .14f;
            Vec3 p{disk.x, disk.y, r.range(-.005f, .007f)};
            Vec3 d = radial(r.uniform() * kTwoPi) * r.range(.05f, .11f);
            needles.add_strand({p - d, p + up * r.range(.002f, .014f) + cross(d, up) * .13f, p + d},
                               {.0008f, .00093f, .00017f}, r.range(-1, .42f));
        }
        cast.curves.push_back(std::move(needles));
        uint32_t duff = prototype(std::move(cast));

        for (int i = 0; i < 20500; ++i) {
            Rng r(seed.child("root", i));
            bool crevice = i < 4200;
            float reach = crevice ? .54f : i < 11700 ? 1.36f : 2.12f;
            Vec3 p{width * r.range(-reach, reach), depth * r.range(-reach, reach), 0};
            float extent = std::max(std::abs(p.x / width), std::abs(p.y / depth));
            if (i >= 11700 && extent < 1.12f) continue;
            if (i >= 11700 && !Rng(seed.child("perimeter", i)).chance(smoothstep(2.12f, 1.51f, extent))) continue;
            p.z = surface(p);
            float z = relief.at(p);
            float patch = fbm(offset + p * .76f, 3) + .42f * gradient_noise(p * 2.76f);
            if (crevice) {
                if (z < p.z + .11f) continue;
                p.z = z;
                float lip = 0;
                int level = 0;
                for (int j = 0; j < 8; ++j) {
                    float delta = relief.at(p + radial(j * kPi / 4) * .128f) - z;
                    lip = std::max(lip, delta);
                    if (std::abs(delta) < .089f) ++level;
                }
                if (lip < .116f || level < 4 || !r.chance(.63f * vegetation)) continue;
                out.instances[humus].add(Mat4::translation(p - up * .054f) * Mat4::scale(Vec3(r.range(.11f, .168f))));
            } else {
                if (z > p.z + .08f) continue;
                if (r.chance(.14f + .35f * patch) && length(p) < width * .84f && runout(p) > 1.29f)
                    out.instances[duff].add(Mat4::translation(p) * Mat4::rotation_y(.0447f) *
                                            Mat4::rotation_x(-.0335f) * Mat4::rotation_z(r.uniform() * kTwoPi));
                if (!r.chance((.61f + 1.56f * patch) * vegetation * smoothstep(.34f, 2.2f, runout(p)))) continue;
            }
            if (r.chance(.93f * env.burn_severity)) continue;
            bool bush = r.chance(crevice ? .105f : .052f);
            bool live = r.chance(.16f + .82f * env.moisture + .3f * patch + (crevice ? .21f : 0));
            float size = r.range(.4f, 1.15f) * (crevice ? .81f : 1 + .62f * patch);
            if (i >= 11700) size *= 1.38f;
            float h = size * (1 - .53f * env.snow_load);
            auto xf = Mat4::translation(p - up * (.043f * size)) * Mat4::rotation_z(r.uniform() * kTwoPi) *
                      Mat4::scale({size, size, h});
            InstanceState state;
            state.tint_scale = (bush || live ? Vec3{.73f, .85f, .61f} : Vec3{1, .89f, .67f}) * r.range(.46f, 1.1f);
            uint32_t id = bush ? shrubs + r.range_int(0, 3) : plants + (live ? 0 : 6) + r.range_int(0, 5);
            out.instances[id].add(xf, state);
        }
    }

    void snowpack() {
        if (env.snow_load <= 0) return;
        Mesh m;
        m.name = "Ledge drifts";
        m.default_part = drift;
        m.default_material = snow;
        constexpr int n = Relief::size;
        std::vector<int> index(n * n, -1);
        // A discontinuity in the upper envelope marks a free edge. Roll
        // the snow back into the rock there, never bridging a cliff face.
        float radius = std::min(.21f * env.snow_load, relief.pitch * 10);
        float step = relief.pitch;
        for (int y = 1; y < n - 1; ++y)
            for (int x = 1; x < n - 1; ++x) {
                Vec3 p = relief.point(x, y);
                if (p.z < surface(p) + .025f) continue;
                float edge = radius;
                float level = 0;
                int count = 0;
                int range = std::max(2, int(std::ceil(radius / step)));
                for (int j = std::max(0, y - range); j <= std::min(n - 1, y + range); ++j)
                    for (int i = std::max(0, x - range); i <= std::min(n - 1, x + range); ++i) {
                        Vec3 delta = relief.point(i, j) - p;
                        float d = std::sqrt(delta.x * delta.x + delta.y * delta.y);
                        if (std::abs(delta.z) > .022f + .77f * d)
                            edge = std::min(edge, d - step);
                        else {
                            level += delta.z;
                            ++count;
                        }
                    }
                float cap = smoothstep(0, radius, edge);
                p.z += lerpf(-.029f, radius * (.89f + .62f * fbm(p * 2 + offset, 3)) + level / count, std::sqrt(cap));
                int id = y * n + x;
                index[id] = m.positions.size();
                m.positions.push_back(p);
                auto triangle = [&](int a, int b) {
                    if (index[a] < 0 || index[b] < 0) return;
                    float limit = .021f + 1.12f * step;
                    if (std::abs(relief.z[id] - relief.z[a]) > limit || std::abs(relief.z[id] - relief.z[b]) > limit)
                        return;
                    for (int j : {id, a, b}) m.indices.push_back(index[j]);
                };
                triangle(id - 1, id - n - 1);
                triangle(id - n - 1, id - n);
            }
        // Smooth the deposited layer along each connected shelf, retaining
        // the buried perimeter so the rolled edges stay closed.
        std::vector<float> z(m.positions.size());
        for (int pass = 0; pass < 3; ++pass) {
            for (size_t i = 0; i < index.size(); ++i) {
                int a = index[i];
                if (a < 0) continue;
                float h = m.positions[a].z;
                z[a] = h;
                if (h < relief.z[i]) continue;
                for (int d : {-1, 1, -n, n}) {
                    int b = index[i + d];
                    if (b >= 0 && std::abs(relief.z[i] - relief.z[i + d]) < .021f + step)
                        z[a] += .19f * (m.positions[b].z - h);
                }
            }
            for (size_t i = 0; i < z.size(); ++i) m.positions[i].z = z[i];
        }
        geom_ops::compute_normals(m);
        geom_ops::ensure_attrs(m);
        out.meshes.push_back(std::move(m));
    }

    void generate() {
        mass();
        colluvium();
        rockfall();
        patina();
        talus();
        ecology();
        snowpack();
        for (auto& group : out.instances) {
            group.transforms.shrink_to_fit();
            group.states.shrink_to_fit();
        }
    }
};

bool generate(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    std::string type = params.get_string("rock_type", "sierra_granite");
    Rock rock;
    if (type == "sierra_granite")
        rock = Rock::Granite;
    else if (type == "red_sandstone")
        rock = Rock::Sandstone;
    else if (type == "basalt_cliff")
        rock = Rock::Basalt;
    else if (type == "limestone")
        rock = Rock::Limestone;
    else
        return false;
    out = {};
    out.asset_name = "granite_outcrop";
    out.category = "geology";
    Outcrop(out, seed, params, env, rock).generate();
    return !out.meshes.empty();
}
} // namespace

SIERRA_DEFINE_ASSET("granite_outcrop", "geology", "Fractured bedrock, exfoliation sheets and graded talus", generate)
