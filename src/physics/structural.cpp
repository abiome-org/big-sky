#include "sierra/physics.hpp"
#include "sierra/geom_ops.hpp"

#include <stdexcept>

namespace sierra::physics {
namespace {
Mat4 rotate(Vec3 angle) {
    float a = length(angle);
    return a > 1e-9f ? Mat4::rotation_axis(angle, a) : Mat4{};
}
float section_radius(const Beam& b, int i) {
    auto& n = b.rest.nodes[i];
    auto& p = b.rest.nodes[n.parent];
    return std::max(.001f, p.order == n.order ? p.radius : std::min(p.radius, 1.14f * n.radius));
}
float ratio(const Beam& b, int i) {
    return b.stress_pa[i] / (b.material.rupture_pa * std::max(.001f, 1 - b.char_loss[i]));
}

void equilibrium(Beam& b, float dt, const std::vector<Vec3>& forces) {
    int count = int(b.rest.nodes.size());
    auto& nodes = b.rest.nodes;
    std::vector<Vec3> resultant = forces, moment(count);
    std::fill(b.stress_pa.begin(), b.stress_pa.end(), 0);
    for (int i = count - 1; i >= 0; --i) {
        int j = nodes[i].parent;
        if (j < 0 || b.detached[i] >= 0) continue;
        moment[j] += moment[i] + cross(nodes[i].pos - nodes[j].pos, resultant[i]);
        resultant[j] += resultant[i];
    }
    for (int i = 0; i < count; ++i) {
        int j = nodes[i].parent;
        if (j < 0 || b.detached[i] >= 0) continue;
        Vec3 d = nodes[i].pos - nodes[j].pos;
        float l = length(d), r = section_radius(b, i);
        Vec3 axis = normalize(d);
        Vec3 delta = cross(d, resultant[i]);
        Vec3 base = moment[i] - axis * dot(axis, moment[i]) + delta;
        float inertia = kPi * r * r * r * r * .25f;
        b.stress_pa[i] = length(base) * r / inertia;
        // Integrate the linear moment diagram twice. Rotations compose
        // along each path so large deflections preserve arc length.
        float factor = l / (b.material.young_pa * inertia);
        Vec3 target = (base - .5f * delta) * factor;
        Vec3 mean = (.5f * base - delta / 6) * factor;
        if (dt > 0) {
            float load = ratio(b, i);
            if (load > .75f) b.plastic[i] += target * (std::min(.25f, load - .75f) * dt * .18f);
            float response = 1 - std::exp(-dt * (nodes[i].order ? 7.f : 4.f));
            // Implicit damped flexural mode. The time constant increases
            // toward the trunk, whose effective modal mass includes the crown.
            float omega = nodes[i].order ? 12.f : 6.f;
            Vec3 error = target + b.plastic[i] - b.bend[i];
            b.angular_rate[i] =
                (b.angular_rate[i] + error * (dt * omega * omega)) / (1 + dt * omega * (.88f + dt * omega));
            b.bend[i] += dt * b.angular_rate[i];
            if (length(b.bend[i]) > .42f) b.bend[i] = normalize(b.bend[i]) * .42f;
            mean = .5f * b.bend[i] + delta * (factor * response / 12);
            if (length(mean) > .28f) mean = normalize(mean) * .28f;
        } else
            b.bend[i] = target;
        auto parent = b.frame[j];
        Vec3 pos = b.deformed.nodes[j].pos + parent.transform_vector(rotate(mean).transform_vector(d));
        if (dt > 0) b.velocity[i] = (pos - b.deformed.nodes[i].pos) / dt;
        b.deformed.nodes[i].pos = pos;
        auto orientation = parent * rotate(b.bend[i]);
        orientation.m[3] = orientation.m[7] = orientation.m[11] = 0;
        b.frame[i] = Mat4::translation(pos) * orientation * Mat4::translation(-nodes[i].pos);
    }
}

void detach(Beam& b, int root, RigidBodySolver& rigid) {
    auto& nodes = b.deformed.nodes;
    int parent = nodes[root].parent;
    Vec3 start = nodes[parent].pos, end = nodes[root].pos;
    std::vector<int> subtree;
    std::vector<bool> selected(nodes.size());
    float mass = 0;
    Vec3 momentum{};
    for (int i = root; i < int(nodes.size()); ++i) {
        int j = nodes[i].parent;
        if (b.detached[i] >= 0 || (i != root && (j < 0 || !selected[j]))) continue;
        selected[i] = true;
        subtree.push_back(i);
        Vec3 p = nodes[i].pos;
        if (nodes[i].order == nodes[root].order && length_sq(p - start) > length_sq(end - start)) end = p;
        float r = .5f * (section_radius(b, i) + nodes[i].radius);
        float m = kPi * r * r * length(p - nodes[j].pos) * b.material.density;
        mass += m;
        momentum += m * b.velocity[i];
    }
    Vec3 d = end - start;
    float l = std::max(.03f, length(d)), r = section_radius(b, root);
    auto basis = Basis::from_normal(d);
    RigidBody body;
    body.position = .5f * (start + end);
    body.half = {r, r, .5f * l};
    body.orientation = Mat4::from_basis(basis.tangent, basis.bitangent, basis.normal, {});
    body.mass = std::max(.05f, mass);
    body.velocity = momentum / body.mass;
    // Stored energy released at the cut gives the free end a transverse velocity.
    Vec3 impulse = cross(b.bend[root], basis.normal) * std::sqrt(gravity * l);
    body.velocity += impulse;
    body.angular_velocity = cross(d, body.velocity) * (1.5f / (l * l));
    int id = int(rigid.add(body));
    Mat4 inv = body.transform().inverse_affine();
    for (int i : subtree) {
        b.detached[i] = id;
        b.body_local[i] = inv * b.frame[i];
    }
}

Vec3 catenary(Vec3 a, Vec3 b, Vec3 load, float tension, float t) {
    Vec3 span = b - a;
    auto dir = normalize(span);
    load -= dir * dot(dir, load);
    float magnitude = length(load);
    if (magnitude < 1e-6f) return lerp(a, b, t);
    float c = tension / magnitude, u = std::min(4.f, length(span) / c);
    return lerp(a, b, t) + normalize(load) * (c * (std::cosh(.5f * u) - std::cosh((t - .5f) * u)));
}
} // namespace

// Build torn fibres in rest space so the split travels rigidly with each
// fragment. The skirt overlaps the bark ring even on a flared, ridged bole.
Mesh fracture_faces(const Beam& beam, const TubeGraph& rest, const Mat4& world, Seed seed) {
    Mesh mesh;
    auto inv = world.inverse_affine();
    constexpr int sides = 32;
    constexpr auto wood = mat_id(BuiltinMaterial::PonderosaSapwood);
    for (size_t i = 0; i < rest.nodes.size(); ++i) {
        const auto& node = rest.nodes[i];
        int j = node.parent;
        if (j < 0 || beam.detached[i] == beam.detached[j]) continue;
        const auto& parent = rest.nodes[j];
        float radius = std::min(parent.radius, 1.14f * node.radius);
        auto frame = Basis::from_normal(node.pos - parent.pos);
        for (size_t end : {size_t(j), i}) {
            Rng rng(seed.child("fracture", i).child(end));
            auto pose = inv * beam.frame[end] * world;
            Vec3 axis = end == i ? -frame.normal : frame.normal;
            auto point = [&](Vec3 p) { return pose.transform_point(parent.pos + p * radius); };
            auto face = [&](Vec3 a, Vec3 b, Vec3 c, MaterialId material) {
                uint32_t k = mesh.positions.size();
                mesh.positions.insert(mesh.positions.end(), {point(a), point(b), point(c)});
                mesh.indices.insert(mesh.indices.end(), {k, k + 1, k + 2});
                mesh.face_materials.push_back(material);
                mesh.face_parts.push_back(node.part);
            };
            Vec3 base[sides], rim[sides], core[sides];
            float phase = rng.range(0, kTwoPi);
            for (int k = 0; k < sides; ++k) {
                float a = kTwoPi * k / sides;
                Vec3 radial = frame.tangent * std::cos(a) + cross(axis, frame.tangent) * std::sin(a);
                float tear = .81f + .72f * std::cos(a + phase);
                float shard = rng.chance(.31f) ? rng.range(.56f, 2.15f) : 0;
                base[k] = radial * .93f - axis * .36f;
                float rim_r = rng.range(.94f, 1.06f);
                float rim_a = rng.range(.27f, .82f);
                rim[k] = radial * rim_r + axis * (tear * rim_a);
                core[k] = radial * rng.range(.69f, .92f) + axis * (tear + shard);
            }
            for (int k = 0; k < sides; ++k) {
                int l = (k + 1) % sides;
                face(base[k], base[l], rim[l], node.material);
                face(base[k], rim[l], rim[k], node.material);
                face(rim[k], rim[l], core[l], wood);
                face(rim[k], core[l], core[k], wood);
                face(core[k], core[l], axis * .16f, wood);
            }
        }
    }
    geom_ops::compute_normals(mesh);
    return mesh;
}

Beam::Beam(TubeGraph graph, BeamMaterial m) : rest(std::move(graph)), deformed(rest), material(m) {
    size_t n = rest.nodes.size();
    if (!(m.rupture_pa > 0 && m.young_pa > 0 && m.density > 0))
        throw std::invalid_argument("Invalid beam material");
    for (int i = 0; i < int(n); ++i)
        if (rest.nodes[i].parent >= i) throw std::invalid_argument("TubeGraph parents must precede children");
    loads.resize(n);
    velocity.resize(n);
    plastic.resize(n);
    bend.resize(n);
    angular_rate.resize(n);
    area.resize(n);
    char_loss.resize(n);
    stress_pa.resize(n);
    detached.assign(n, -1);
    frame.resize(n);
    body_local.resize(n);
}
void Beam::solve_static() {
    equilibrium(*this, 0, loads);
}
float Beam::peak_ratio() const {
    float r = 0;
    for (int i = 0; i < int(stress_pa.size()); ++i) r = std::max(r, ratio(*this, i));
    return r;
}

void Cable::step(float dt, Vec3 wind, const std::function<float(Vec2)>& ground) {
    constexpr int segments = 24;
    float l = length(b - a);
    if (!(l > 0 && tension_n > 0 && kg_per_m > 0 && axial_stiffness_n > 0 && dt > 0))
        throw std::invalid_argument("Invalid conductor");
    float r = radius + ice_m;
    float mass = kg_per_m + 917 * kPi * (r * r - radius * radius);
    wind -= normalize(b - a) * dot(wind, normalize(b - a));
    Vec3 load = wind * (1.2f * 1.1f * r * length(wind)) - Vec3{0, 0, gravity * mass};
    // Eliminate the horizontal reaction by matching loaded catenary arc
    // length to the stretched conductor. Use doubles for nearly taut spans.
    auto transverse = [&](Vec3 weight) { return length(cross(weight, normalize(b - a))); };
    auto slack = [&](double force, double weight) {
        double x = weight * l / (2 * force);
        double arc = x > 1e-8 ? l * std::sinh(std::min(30., x)) / x : l;
        return arc / (1 + force / axial_stiffness_n);
    };
    double natural = slack(tension_n, transverse({0, 0, -kg_per_m * gravity}));
    float weight = transverse(load);
    double lo = 1, hi = std::max(1e7f, tension_n * 4);
    for (int j = 0; j < 38; ++j) {
        double mid = .5 * (lo + hi);
        if (slack(mid, weight) > natural)
            lo = mid;
        else
            hi = mid;
    }
    float horizontal = float(hi);
    support_tension_n = horizontal * std::cosh(std::min(4.f, weight * l / (2 * horizontal)));
    auto equilibrium = [&](float t) { return catenary(a, b, load, horizontal, t); };
    if (points.empty()) {
        for (int i = 0; i <= segments; ++i)
            points.push_back(catenary(a, b, {0, 0, -kg_per_m * gravity}, tension_n, float(i) / segments));
        displacement = points[segments / 2] - (a + b) * .5f;
    }
    if (split < 0) {
        // First transverse mode around the distributed-load catenary.
        Vec3 target = equilibrium(.5f) - (a + b) * .5f;
        float omega = kPi / l * std::sqrt(horizontal / mass);
        int steps = std::max(1, int(std::ceil(dt * omega * 4)));
        float h = dt / steps;
        for (int j = 0; j < steps; ++j) {
            velocity += ((target - displacement) * (omega * omega) - velocity * (.55f * omega)) * h;
            displacement += velocity * h;
        }
        for (int i = 0; i <= segments; ++i) {
            float t = float(i) / segments;
            points[i] = equilibrium(t) + (displacement - target) * std::sin(kPi * t);
        }
        points.back() = b;
        if (support_tension_n <= break_n) return;
        split = segments / 2;
        previous = points;
    }
    int steps = std::max(1, int(std::ceil(dt * 90)));
    float h = dt / steps;
    for (int j = 0; j < steps; ++j) {
        for (int i = 1; i < segments; ++i) {
            Vec3 p = points[i];
            Vec3 speed = (p - previous[i]) / h;
            Vec3 slip = wind - speed;
            Vec3 acceleration = slip * (1.2f * 1.1f * r * length(slip) / mass) - Vec3{0, 0, gravity};
            points[i] += speed * (.997f * h) + acceleration * (h * h);
            previous[i] = p;
        }
        for (int iter = 0; iter < 12; ++iter)
            for (int i = 1; i <= segments; ++i) {
                if (i == split) continue;
                Vec3 d = points[i] - points[i - 1];
                Vec3 fix = d - normalize(d) * (l / segments);
                if (i > 1) points[i - 1] += fix * (i == segments ? 1.f : .5f);
                if (i < segments) points[i] -= fix * (i == 1 ? 1.f : .5f);
                if (ground && i < segments)
                    points[i].z = std::max(points[i].z, ground({points[i].x, points[i].y}) + r);
            }
    }
}

void StructuralSolver::step(float dt, RigidBodySolver& rigid, const EulerianFluid3D* air,
                            const HydroErosionSolver* ground) {
    if (!(dt > 0 && std::isfinite(dt))) throw std::invalid_argument("Invalid structure step");
    std::vector<int> peaks(beams.size(), -1);
    auto solve = [&](int begin, int end) {
        for (int k = begin; k < end; ++k) {
            auto& b = beams[k];
            auto loads = b.loads;
            for (size_t i = 0; i < loads.size(); ++i) {
                auto& n = b.deformed.nodes[i];
                if (n.parent < 0 || b.detached[i] >= 0) continue;
                Vec3 d = n.pos - b.deformed.nodes[n.parent].pos;
                if (air) {
                    auto flow = air->velocity(n.pos);
                    Vec3 v = flow - b.velocity[i] * .2f;
                    float projected = 2 * n.radius * length(cross(d, normalize(v))) + b.area[i];
                    loads[i] += v * (.6f * b.material.drag * projected * length(v));
                }
                loads[i].z -= snow_kg_m2 * gravity * b.area[i];
            }
            equilibrium(b, dt, loads);
            int peak = -1;
            float worst = 1;
            for (int i = 0; i < int(loads.size()); ++i) {
                auto& n = b.rest.nodes[i];
                if (n.parent < 0 || b.detached[i] >= 0 || n.order > 1 || section_radius(b, i) < .018f) continue;
                if (ratio(b, i) > worst) {
                    peak = i;
                    worst = ratio(b, i);
                }
            }
            peaks[k] = peak;
        }
    };
    if (air)
        air->parallel_for(int(beams.size()), 4, solve);
    else
        solve(0, int(beams.size()));
    // Fracture order determines persistent body IDs.
    for (size_t k = 0; k < beams.size(); ++k)
        if (peaks[k] >= 0) {
            detach(beams[k], peaks[k], rigid);
            ++fractures;
        }
    for (auto& cable : cables) {
        Vec3 wind = air ? air->velocity((cable.a + cable.b) * .5f) : Vec3{};
        cable.step(dt, wind, [&](Vec2 p) {
            int i = ground ? ground->locate(p) : -1;
            if (i >= 0) return ground->ground(i);
            float top = std::max(cable.a.z, cable.b.z) + 10;
            auto hit = rigid.ray({p.x, p.y, top}, {0, 0, -1}, 100, true);
            return hit ? hit->position.z : rigid.floor_z;
        });
    }
    update_detached(rigid);
}
void StructuralSolver::update_detached(const RigidBodySolver& rigid) {
    for (auto& b : beams)
        for (size_t i = 0; i < b.detached.size(); ++i)
            if (b.detached[i] >= 0) {
                auto& body = rigid.bodies[b.detached[i]];
                b.frame[i] = body.transform() * b.body_local[i];
                b.deformed.nodes[i].pos = b.frame[i].transform_point(b.rest.nodes[i].pos);
                b.velocity[i] = body.velocity_at(b.deformed.nodes[i].pos);
            }
}
} // namespace sierra::physics
