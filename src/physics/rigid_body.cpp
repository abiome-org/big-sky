#include "sierra/physics.hpp"
#include "workers.hpp"

#include <embree4/rtcore.h>
#include <numeric>
#include <stdexcept>

namespace sierra::physics {
struct RigidBodySolver::CollisionScene {
    RTCDevice device = rtcNewDevice(nullptr);
    RTCScene scene = nullptr;
    std::vector<uint32_t> ids;
    bool terrain = false;
    Workers workers;
    explicit CollisionScene(int threads) : workers(threads) {
        if (!device) throw std::runtime_error("Cannot initialize Embree for contacts");
    }
    ~CollisionScene() {
        if (scene) rtcReleaseScene(scene);
        rtcReleaseDevice(device);
    }
    void attach(const Mesh& mesh, Mat4 pose, uint32_t id, unsigned mask) {
        if (mesh.empty()) return;
        RTCGeometry geom = rtcNewGeometry(device, RTC_GEOMETRY_TYPE_TRIANGLE);
        auto vertices = static_cast<Vec3*>(rtcSetNewGeometryBuffer(
            geom, RTC_BUFFER_TYPE_VERTEX, 0, RTC_FORMAT_FLOAT3, sizeof(Vec3), mesh.positions.size()));
        auto indices = static_cast<uint32_t*>(
            rtcSetNewGeometryBuffer(geom, RTC_BUFFER_TYPE_INDEX, 0, RTC_FORMAT_UINT3, 12, mesh.triangle_count()));
        std::transform(mesh.positions.begin(), mesh.positions.end(), vertices,
                       [&](Vec3 v) { return pose.transform_point(v); });
        std::copy(mesh.indices.begin(), mesh.indices.end(), indices);
        rtcSetGeometryMask(geom, mask);
        rtcCommitGeometry(geom);
        unsigned handle = rtcAttachGeometry(scene, geom);
        rtcReleaseGeometry(geom);
        ids.resize(handle + 1);
        ids[handle] = id;
    }
};

RigidBodySolver::RigidBodySolver(int threads) : collision(std::make_unique<CollisionScene>(threads)) {}
RigidBodySolver::~RigidBodySolver() = default;
size_t RigidBodySolver::add(RigidBody body) {
    if (!(body.mass > 0 && body.half.x > 0 && body.half.y > 0 && body.half.z > 0))
        throw std::invalid_argument("Non-positive body mass or extent");
    bodies.push_back(body);
    return bodies.size() - 1;
}
void RigidBodySolver::build_static(const Mesh& terrain, std::span<const PlacedAsset> obstacles) {
    auto& c = *collision;
    if (c.scene) rtcReleaseScene(c.scene);
    c.scene = rtcNewScene(c.device);
    c.ids.clear();
    c.terrain = !terrain.empty();
    c.attach(terrain, {}, 0, 1);
    for (auto& p : obstacles)
        if (p.asset)
            for (auto& m : p.asset->meshes) c.attach(m, p.world_transform.relative_to({}), p.state.instance_id, 2);
    rtcCommitScene(c.scene);
}
void RigidBodySolver::remove_obstacle(uint32_t id) {
    if (!id || !collision->scene) return;
    for (unsigned i = 0; i < collision->ids.size(); ++i)
        if (collision->ids[i] == id) {
            rtcDetachGeometry(collision->scene, i);
            collision->ids[i] = 0;
        }
    rtcCommitScene(collision->scene);
}
std::optional<SurfaceHit> RigidBodySolver::ray(Vec3 p, Vec3 dir, float distance, bool terrain_only) const {
    if (!collision->scene || distance <= 0) return {};
    RTCRayHit h{};
    dir = normalize(dir);
    h.ray.org_x = p.x;
    h.ray.org_y = p.y;
    h.ray.org_z = p.z;
    h.ray.dir_x = dir.x;
    h.ray.dir_y = dir.y;
    h.ray.dir_z = dir.z;
    h.ray.tnear = .0001f;
    h.ray.tfar = distance;
    h.ray.mask = terrain_only ? 1 : 3;
    h.hit.geomID = RTC_INVALID_GEOMETRY_ID;
    rtcIntersect1(collision->scene, &h);
    if (h.hit.geomID == RTC_INVALID_GEOMETRY_ID) return {};
    Vec3 normal = normalize(Vec3{h.hit.Ng_x, h.hit.Ng_y, h.hit.Ng_z});
    if (dot(normal, dir) > 0) normal = -normal;
    return SurfaceHit{p + h.ray.tfar * dir, normal, collision->ids[h.hit.geomID]};
}

namespace {
Vec3 axis(const RigidBody& b, int k) {
    return {b.orientation.m[k], b.orientation.m[k + 4], b.orientation.m[k + 8]};
}
Vec3 inverse_inertia(const RigidBody& b, Vec3 torque) {
    Vec3 result;
    for (int k = 0; k < 3; ++k) {
        float h = b.half[(k + 1) % 3], w = b.half[(k + 2) % 3];
        Vec3 e = axis(b, k);
        result += e * (3 * dot(e, torque) / (b.mass * (h * h + w * w)));
    }
    return result;
}
Vec3 corner(const RigidBody& b, int mask) {
    Vec3 p = b.position;
    for (int k = 0; k < 3; ++k) p += axis(b, k) * ((mask & (1 << k)) ? b.half[k] : -b.half[k]);
    return p;
}
float radius(const RigidBody& b, Vec3 n) {
    float r = 0;
    for (int k = 0; k < 3; ++k) r += std::abs(dot(axis(b, k), n)) * b.half[k];
    return r;
}

struct Contact {
    RigidBody *a, *b;
    Vec3 point, normal;
    float depth, normal_sum = 0, target = 0;
    Vec3 tangent_sum{};
    Vec3 velocity() const { return a->velocity_at(point) - (b ? b->velocity_at(point) : Vec3{}); }
    float denom(Vec3 dir) const {
        float d = 0;
        for (auto body : {a, b})
            if (body) {
                Vec3 t = cross(point - body->position, dir);
                d += 1 / body->mass + dot(t, inverse_inertia(*body, t));
            }
        return d;
    }
    void impulse(Vec3 j) const {
        for (auto body : {a, b})
            if (body) {
                Vec3 f = body == a ? j : -j;
                body->velocity += f / body->mass;
                body->angular_velocity += inverse_inertia(*body, cross(point - body->position, f));
            }
    }
    void solve() {
        float delta = (target - dot(velocity(), normal)) / denom(normal);
        delta = std::max(-normal_sum, delta);
        normal_sum += delta;
        impulse(normal * delta);
        Vec3 v = velocity();
        v -= normal * dot(v, normal);
        if (length_sq(v) < 1e-12f) return;
        Vec3 trial = tangent_sum - v / denom(normalize(v));
        float limit = normal_sum * (b ? std::sqrt(a->friction * b->friction) : a->friction);
        if (length(trial) > limit) trial = normalize(trial) * limit;
        impulse(trial - tangent_sum);
        tangent_sum = trial;
    }
};

// Separating-axis test on both sets of face normals and nine edge pairs.
void pair_contacts(RigidBody& a, RigidBody& b, std::vector<Contact>& contacts) {
    Vec3 d = a.position - b.position;
    if (length(d) > length(a.half) + length(b.half) + .002f) return;
    float depth = INFINITY;
    Vec3 normal;
    auto test = [&](Vec3 axis) {
        if (length_sq(axis) < 1e-10f) return true;
        auto n = normalize(axis);
        float x = dot(n, d), overlap = radius(a, n) + radius(b, n) - std::abs(x);
        if (overlap < -.001f) return false;
        if (overlap < depth) {
            depth = overlap;
            normal = x < 0 ? -n : n;
        }
        return true;
    };
    for (int k = 0; k < 3; ++k) {
        if (!test(axis(a, k)) || !test(axis(b, k))) return;
        for (int j = 0; j < 3; ++j)
            if (!test(cross(axis(a, k), axis(b, j)))) return;
    }
    size_t start = contacts.size();
    for (auto body : {&a, &b}) {
        auto& other = body == &a ? b : a;
        for (int j = 0; j < 8; ++j) {
            Vec3 point = corner(*body, j), v = point - other.position;
            bool inside = true;
            for (int k = 0; k < 3; ++k) inside &= std::abs(dot(v, axis(other, k))) <= other.half[k] + .002f;
            if (inside) contacts.push_back({&a, &b, point, normal, depth});
        }
        if (contacts.size() > start) break;
    }
    if (contacts.size() == start) {
        Vec3 point = a.position;
        for (int k = 0; k < 3; ++k) {
            auto e = axis(a, k);
            point -= e * clampf(dot(e, d), -a.half[k], a.half[k]);
        }
        contacts.push_back({&a, &b, point, normal, depth});
    }
}

struct Wake {
    int cell = -1;
    Vec2 impulse{};
    float foam = 0;
};
Wake integrate(RigidBody& b, float dt, const EulerianFluid3D* air, const HydroErosionSolver* water) {
    Vec3 force{0, 0, -gravity * b.mass}, torque{};
    float volume = 8 * b.half.x * b.half.y * b.half.z;
    auto drag = [&](Vec3 relative, float rho, float fraction) {
        float speed = length(relative);
        if (speed < 1e-6f) return Vec3{};
        Vec3 u = relative / speed;
        float area = 0;
        for (int k = 0; k < 3; ++k) area += std::abs(dot(u, axis(b, k))) * volume / (2 * b.half[k]);
        float k = .5f * rho * b.drag * area * fraction * speed;
        return relative * (k / (1 + dt * k / b.mass));
    };
    Wake wake;
    float wet = 0;
    if (water) {
        int k = 0;
        for (int j = 1; j < 3; ++j)
            if (std::abs(axis(b, j).z) > std::abs(axis(b, k).z)) k = j;
        auto side = [&](int j) { return axis(b, j) * b.half[j]; };
        Vec3 up = side(k);
        if (up.z < 0) up = -up;
        // Nine oriented columns integrate displaced volume and centre of buoyancy.
        Vec3 center, flow;
        for (int x = -1; x <= 1; ++x)
            for (int y = -1; y <= 1; ++y) {
                Vec3 p = b.position + (side((k + 1) % 3) * float(x) + side((k + 2) % 3) * float(y)) * (2.f / 3);
                int i = water->locate({p.x, p.y});
                if (i < 0 || water->cells[i].depth <= 0) continue;
                auto& c = water->cells[i];
                float f = saturate(.5f + .5f * (water->ground(i) + c.depth - p.z) / up.z);
                wet += f / 9;
                center += (p + up * (f - 1)) * (f / 9);
                flow += Vec3{c.velocity().x, c.velocity().y, 0} * (f / 9);
            }
        if (wet > 0) {
            Vec3 arm = center / wet - b.position;
            Vec3 rel = flow / wet - b.velocity;
            Vec3 resistance = drag(rel, 1000, wet);
            // Linear heave radiation damping around the waterline. Unlike
            // quadratic form drag this dissipates small-amplitude bobbing.
            float stiffness = 1000 * gravity * volume / (2 * up.z);
            resistance.z -= .32f * std::sqrt(stiffness * b.mass) * b.velocity.z * (4 * wet * (1 - wet));
            Vec3 buoyancy{0, 0, 1000 * volume * wet * gravity};
            force += buoyancy + resistance;
            torque += cross(arm, buoyancy + resistance);
            b.angular_velocity *= std::exp(-dt * wet * 3);
            wake = {water->locate({b.position.x, b.position.y}), Vec2{-resistance.x, -resistance.y} * (dt / 1000),
                    dt * wet * length_sq(rel)};
        }
    }
    if (air) force += drag(air->velocity(b.position) - b.velocity, 1.2f, 1 - wet);
    Vec3 dv = force * (dt / b.mass);
    b.position += (b.velocity + .5f * dv) * dt;
    b.velocity += dv;
    b.angular_velocity += inverse_inertia(b, torque) * dt;
    float omega = length(b.angular_velocity);
    if (omega > 1e-7f) {
        b.orientation = Mat4::rotation_axis(b.angular_velocity, omega * dt) * b.orientation;
        Vec3 x = normalize(axis(b, 0)), z = normalize(cross(x, axis(b, 1)));
        b.orientation = Mat4::from_basis(x, cross(z, x), z, {});
    }
    return wake;
}
} // namespace

void RigidBodySolver::step(float duration, const EulerianFluid3D* air, HydroErosionSolver* water) {
    if (!(duration > 0 && std::isfinite(duration))) throw std::invalid_argument("Invalid rigid step");
    if (bodies.empty()) return;
    std::vector<Contact> contacts;
    std::vector<Wake> wakes(bodies.size());
    std::vector<std::vector<Contact>> static_contacts(bodies.size());
    std::vector<size_t> order(bodies.size());
    std::iota(order.begin(), order.end(), 0);
    for (double remaining = duration; remaining > 1e-9;) {
        float dt = std::min(1.f / 120, float(remaining));
        remaining -= dt;
        auto advance = [&](size_t first, size_t end) {
            for (size_t j = first; j < end; ++j) wakes[j] = integrate(bodies[j], dt, air, water);
        };
        if (air)
            air->parallel_for(int(bodies.size()), 128, advance);
        else
            collision->workers.run(int(bodies.size()), 128, advance);
        if (water)
            for (auto& wake : wakes)
                if (wake.cell >= 0) {
                    auto& c = water->cells[wake.cell];
                    if (c.depth > .01f) {
                        c.momentum += wake.impulse / (water->dx * water->dy);
                        c.foam = saturate(c.foam + wake.foam);
                    }
                }
        contacts.clear();
        auto collide = [&](int begin, int end) {
            for (int k = begin; k < end; ++k) {
                auto& b = bodies[k];
                auto& contacts = static_contacts[k];
                contacts.clear();
                for (int j = 0; j < 8; ++j) {
                    Vec3 p = corner(b, j);
                    float z = floor_z;
                    Vec3 n{0, 0, 1};
                    if (collision->terrain) {
                        auto hit = ray(p + Vec3{0, 0, 2}, {0, 0, -1}, 4, true);
                        z = hit ? hit->position.z : -INFINITY;
                        if (hit) n = hit->normal;
                    }
                    if (water) {
                        int id = water->locate({p.x, p.y});
                        if (id >= 0) z += water->cells[id].bed_change;
                    }
                    if (p.z < z + .001f) contacts.push_back({&b, nullptr, p, n, (z - p.z) * n.z});
                    Vec3 d = p - b.position;
                    auto hit = ray(b.position, d, length(d) + .001f);
                    if (hit && hit->instance_id)
                        contacts.push_back({&b, nullptr, p, hit->normal, dot(hit->position - p, hit->normal)});
                }
            }
        };
        if (air)
            air->parallel_for(int(bodies.size()), 16, collide);
        else
            collision->workers.run(int(bodies.size()), 16, collide);
        for (auto& batch : static_contacts) contacts.insert(contacts.end(), batch.begin(), batch.end());
        auto left = [&](size_t j) {
            auto& b = bodies[j];
            return b.position.x - radius(b, {1, 0, 0});
        };
        std::stable_sort(order.begin(), order.end(), [&](size_t i, size_t j) { return left(i) < left(j); });
        for (size_t i = 0; i < order.size(); ++i) {
            auto& a = bodies[order[i]];
            float xmax = a.position.x + radius(a, {1, 0, 0}) + .002f;
            for (size_t j = i + 1; j < order.size() && left(order[j]) <= xmax; ++j)
                pair_contacts(a, bodies[order[j]], contacts);
        }
        for (auto& c : contacts) {
            float v = dot(c.velocity(), c.normal);
            c.target = v < -.6f ? -v * c.a->restitution : 0;
        }
        for (int j = 0; j < 12; ++j)
            for (auto& c : contacts) c.solve();
        // Correct overlap separately. Putting a penetration bias into the
        // velocity constraint leaves resting objects with kinetic energy.
        std::vector<Vec3> correction(bodies.size());
        for (int iter = 0; iter < 5; ++iter)
            for (auto& c : contacts) {
                Vec3& x = correction[c.a - bodies.data()];
                Vec3* y = c.b ? &correction[c.b - bodies.data()] : nullptr;
                float separation = dot(x - (y ? *y : Vec3{}), c.normal);
                float offset = std::max(0.f, c.depth - .0005f - separation);
                float wa = y ? c.b->mass / (c.a->mass + c.b->mass) : 1;
                x += c.normal * (offset * wa);
                if (y) *y -= c.normal * (offset * (1 - wa));
            }
        for (size_t j = 0; j < bodies.size(); ++j) bodies[j].position += correction[j];
    }
}
} // namespace sierra::physics
