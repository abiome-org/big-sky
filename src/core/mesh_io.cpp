#include "sierra/mesh_io.hpp"
#include "sierra/texture.hpp"

#define CGLTF_IMPLEMENTATION
#include <cgltf.h>
#define TINYOBJLOADER_IMPLEMENTATION
#include <tiny_obj_loader.h>
#include <happly.h>
#include <nlohmann/json.hpp>

#include <bit>
#include <fstream>
#include <map>
#include <numeric>
#include <set>
#include <unordered_set>

namespace sierra {
namespace {
namespace fs = std::filesystem;
using Json = nlohmann::json;
using Image = std::shared_ptr<const ImageTexture>;
static_assert(std::endian::native == std::endian::little);
static_assert(sizeof(Vec3) == 12 && sizeof(Vec2) == 8 && sizeof(Vec4) == 16);

void require(bool ok, std::string_view reason) {
    if (!ok) throw std::runtime_error(std::string(reason));
}
std::string extension(const fs::path& path) {
    auto s = path.extension().string();
    for (auto& c : s)
        c = char(std::tolower(static_cast<unsigned char>(c)));
    return s;
}
Vec3 xyz(const float* p) {
    return {p[0], p[1], p[2]};
}
Vec4 reflectance(Vec3 color) {
    return {color, clampf(luminance(color) * 1.08f, .02f, .92f)};
}
Vec4 reflectance(const PhysicalMaterial& m) {
    return {clamp(m.reflectance.to_linear_srgb(), 0, 1), m.reflectance.nir_850nm()};
}
const Mat4 z_up = Mat4::from_basis({1, 0, 0}, {0, 0, 1}, {0, -1, 0}, {});
const Mat4 y_up = Mat4::from_basis({1, 0, 0}, {0, 0, -1}, {0, 1, 0}, {});
float determinant(const Mat4& m) {
    return dot(m.transform_vector({1, 0, 0}), cross(m.transform_vector({0, 1, 0}), m.transform_vector({0, 0, 1})));
}
void transform(Mesh& m, const Mat4& xf) {
    auto det = determinant(xf);
    require(std::isfinite(det) && det != 0, "Singular mesh transform");
    for (auto& p : m.positions) {
        p = xf.transform_point(p);
        require(std::isfinite(p.x) && std::isfinite(p.y) && std::isfinite(p.z), "Nonfinite vertex");
    }
    auto inv = xf.inverse_affine();
    for (auto& n : m.normals)
        n = normalize(Vec3{dot(n, inv.transform_vector({1, 0, 0})), dot(n, inv.transform_vector({0, 1, 0})),
                           dot(n, inv.transform_vector({0, 0, 1}))});
    for (auto& t : m.tangents)
        t = normalize(xf.transform_vector(t));
    if (det < 0)
        for (size_t k = 0; k < m.indices.size(); k += 3)
            std::swap(m.indices[k + 1], m.indices[k + 2]);
}
MaterialId material(AssetGeometry& a, std::string name, PbrMaterialTextures maps, float roughness, float metal,
                    float ior = 1.5f, std::optional<float> nir = {}) {
    PhysicalMaterial m;
    m.name = std::move(name);
    m.roughness = roughness;
    m.metallic = metal;
    m.ior = ior;
    m.reflectance =
        Spectrum12::from_rgb_and_nir(maps.base_factor.xyz(), nir.value_or(reflectance(maps.base_factor.xyz()).w));
    maps.roughness_factor = roughness;
    maps.metallic_factor = metal;
    if (maps.albedo || maps.normal || maps.roughness || maps.metallic || maps.ao || maps.opacity || maps.nir ||
        maps.emission || max_component(maps.emission_factor) > 0 || maps.base_factor.w < 1)
        m.textures = std::make_shared<PbrMaterialTextures>(std::move(maps));
    return a.custom_materials.register_material(std::move(m));
}
// Drops the vertices that no triangle uses and keeps the order of the others.
void drop_unused_vertices(Mesh& m) {
    constexpr uint32_t unused = UINT32_MAX;
    std::vector<uint32_t> id(m.positions.size(), unused);
    for (auto i : m.indices)
        id[i] = 0;
    uint32_t kept = 0;
    for (auto& i : id)
        if (i != unused) i = kept++;
    if (kept == id.size()) return;
    auto compact = [&](auto& values) {
        if (values.empty()) return;
        for (size_t i = 0; i < id.size(); ++i)
            if (id[i] != unused) values[id[i]] = values[i];
        values.resize(kept);
        values.shrink_to_fit();
    };
    compact(m.positions);
    compact(m.normals);
    compact(m.tangents);
    compact(m.uvs);
    compact(m.vertex_albedo);
    for (auto& i : m.indices)
        i = id[i];
}
void add_mesh(AssetGeometry& a, Mesh m, const Mat4& xf) {
    if (m.empty()) return;
    require(m.indices.size() % 3 == 0, "Incomplete triangle");
    for (auto i : m.indices)
        require(i < m.positions.size(), "Vertex index exceeds buffer");
    transform(m, xf);
    if (m.normals.size() != m.positions.size()) geom_ops::compute_normals(m);
    if (m.tangents.size() != m.positions.size()) geom_ops::compute_tangents(m);
    drop_unused_vertices(m); // glTF primitives often share the vertices of their mesh, one primitive per material
    if (!m.default_part) {
        require(a.parts.size() <= UINT16_MAX, "Too many mesh parts");
        m.default_part = a.register_part(m.name, "mesh.surface");
    }
    a.meshes.push_back(std::move(m));
}
struct GltfReader {
    AssetGeometry& asset;
    fs::path dir;
    cgltf_data& data;
    std::map<std::pair<const cgltf_image*, ColorSpace>, Image> images;
    std::map<std::pair<const cgltf_material*, int>, MaterialId> materials;

    Image load(const cgltf_image& im, ColorSpace space) {
        auto& result = images[{&im, space}];
        if (result) return result;
        if (auto view = im.buffer_view) {
            auto p = cgltf_buffer_view_data(view);
            require(p, "Missing glTF image buffer");
            result = std::make_shared<ImageTexture>(ImageTexture::decode({p, view->size}, space));
        } else {
            require(im.uri, "No image URI");
            std::string uri = im.uri;
            if (uri.starts_with("data:")) {
                auto cut = uri.find(";base64,");
                require(cut != std::string::npos, "Expected base64 image data URI");
                auto payload = std::string_view(uri).substr(cut + 8);
                while (payload.ends_with('='))
                    payload.remove_suffix(1);
                size_t n = payload.size() * 6 / 8;
                void* p = nullptr;
                cgltf_options options{};
                require(n && cgltf_load_buffer_base64(&options, n, payload.data(), &p) == cgltf_result_success,
                        "Invalid embedded image");
                std::unique_ptr<void, decltype(&std::free)> guard(p, std::free);
                result = std::make_shared<ImageTexture>(
                    ImageTexture::decode({static_cast<const uint8_t*>(p), n}, space));
            } else {
                uri.resize(cgltf_decode_uri(uri.data()));
                result = std::make_shared<ImageTexture>(ImageTexture::load(dir / uri, space));
            }
        }
        return result;
    }
    TextureMap map(const cgltf_texture_view& v, ColorSpace space = ColorSpace::Linear) {
        if (!v.texture) return {};
        require(v.texture->image, "Unsupported compressed glTF image");
        TextureMap t{load(*v.texture->image, space)};
        auto wrap = [](cgltf_wrap_mode mode) {
            return mode == cgltf_wrap_mode_clamp_to_edge     ? Wrap::Clamp
                   : mode == cgltf_wrap_mode_mirrored_repeat ? Wrap::Mirror
                                                             : Wrap::Repeat;
        };
        if (auto s = v.texture->sampler) {
            t.u = wrap(s->wrap_s);
            t.v = wrap(s->wrap_t);
        }
        int set = v.texcoord;
        if (v.has_transform) {
            auto& tr = v.transform;
            t.offset = {tr.offset[0], tr.offset[1]};
            t.scale = {tr.scale[0], tr.scale[1]};
            t.rotation = tr.rotation;
            if (tr.has_texcoord) set = tr.texcoord;
        }
        require(set == 0, "Mesh supports a single texture coordinate set (TEXCOORD_0)");
        return t;
    }
    MaterialId resolve(const cgltf_material& m, int sign) {
        auto& id = materials[{&m, m.normal_texture.texture ? sign : 1}];
        if (id) return id;
        auto& mr = m.pbr_metallic_roughness;
        PbrMaterialTextures t;
        t.base_factor = {xyz(mr.base_color_factor), mr.base_color_factor[3]};
        t.albedo = map(mr.base_color_texture, ColorSpace::SRGB);
        t.roughness = t.metallic = map(mr.metallic_roughness_texture);
        t.roughness.channel = 1;
        t.metallic.channel = 2;
        t.normal = map(m.normal_texture);
        t.normal_scale = m.normal_texture.scale;
        t.bitangent_sign = sign;
        t.ao = map(m.occlusion_texture);
        t.ao_strength = m.occlusion_texture.scale;
        t.emission = map(m.emissive_texture, ColorSpace::SRGB);
        t.emission_factor =
            xyz(m.emissive_factor) * (m.has_emissive_strength ? m.emissive_strength.emissive_strength : 1);
        std::optional<float> nir;
        if (m.extras.data) {
            auto extras = Json::parse(m.extras.data);
            if (extras.contains("sierra_nir")) nir = extras.at("sierra_nir").get<float>();
            if (extras.contains("sierra_nir_texture")) {
                auto index = extras.at("sierra_nir_texture").get<size_t>();
                require(index < data.textures_count, "Invalid NIR texture index");
                cgltf_texture_view v{};
                v.texture = data.textures + index;
                t.nir = map(v);
            }
        }
        return id = material(asset, m.name ? m.name : "glTF material", std::move(t), mr.roughness_factor,
                             mr.metallic_factor, m.has_ior ? m.ior.ior : 1.5f, nir);
    }
    void primitive(const cgltf_primitive& p, const Mat4& xf, const std::string& name) {
        require(!p.has_draco_mesh_compression, "Draco geometry requires decompression before import");
        auto pos = cgltf_find_accessor(&p, cgltf_attribute_type_position, 0);
        require(pos && pos->count, "glTF primitive has no positions");
        Mesh m;
        m.name = name;
        m.double_sided = p.material && p.material->double_sided;
        auto read = [&](const cgltf_accessor* a, int dims, auto consume) {
            if (!a) return;
            require(a->count == pos->count && cgltf_num_components(a->type) == size_t(dims),
                    "Invalid glTF attribute");
            std::vector<float> values(a->count * dims);
            require(cgltf_accessor_unpack_floats(a, values.data(), values.size()) == values.size(),
                    "Truncated attribute");
            for (float f : values)
                require(std::isfinite(f), "Nonfinite glTF attribute");
            for (size_t i = 0; i < a->count; ++i)
                consume(values.data() + i * dims, i);
        };
        read(pos, 3, [&](auto v, size_t) { m.positions.push_back(xyz(v)); });
        read(cgltf_find_accessor(&p, cgltf_attribute_type_normal, 0), 3,
             [&](auto v, size_t) { m.normals.push_back(xyz(v)); });
        std::vector<float> signs;
        read(cgltf_find_accessor(&p, cgltf_attribute_type_tangent, 0), 4, [&](auto v, size_t) {
            m.tangents.push_back(xyz(v));
            signs.push_back(v[3]);
        });
        read(cgltf_find_accessor(&p, cgltf_attribute_type_texcoord, 0), 2,
             [&](auto v, size_t) { m.uvs.emplace_back(v[0], v[1]); });
        if (auto color = cgltf_find_accessor(&p, cgltf_attribute_type_color, 0)) {
            read(color, color->type == cgltf_type_vec4 ? 4 : 3,
                 [&](auto v, size_t) { m.vertex_albedo.push_back(reflectance(xyz(v))); });
            for (size_t i = 0; i < p.attributes_count; ++i)
                if (std::string_view(p.attributes[i].name) == "_SIERRA_NIR")
                    read(p.attributes[i].data, 1, [&](auto v, size_t k) { m.vertex_albedo[k].w = v[0]; });
        }
        size_t count = p.indices ? p.indices->count : pos->count;
        auto index = [&](size_t i) -> uint32_t {
            size_t value = p.indices ? cgltf_accessor_read_index(p.indices, i) : i;
            require(value < pos->count, "Invalid triangle index");
            return value;
        };
        if (p.indices) require(!p.indices->is_sparse, "Sparse index buffers are unsupported");
        require(count >= 3, "Empty glTF primitive");
        auto tri = [&](uint32_t a, uint32_t b, uint32_t c) {
            m.indices.insert(m.indices.end(), {a, b, c});
            int sign = 1;
            if (!signs.empty())
                sign = signs[a] < 0 ? -1 : 1;
            else if (!m.uvs.empty()) {
                auto u = m.uvs[b] - m.uvs[a], v = m.uvs[c] - m.uvs[a];
                sign = u.x * v.y - u.y * v.x < 0 ? -1 : 1;
            }
            if (determinant(xf) < 0) sign = -sign;
            if (p.material) m.face_materials.push_back(resolve(*p.material, sign));
        };
        if (p.type == cgltf_primitive_type_triangles) {
            require(count % 3 == 0, "Incomplete glTF triangle");
            for (size_t i = 0; i < count; i += 3)
                tri(index(i), index(i + 1), index(i + 2));
        } else if (p.type == cgltf_primitive_type_triangle_strip) {
            for (size_t i = 2; i < count; ++i)
                tri(index(i - 2 + i % 2), index(i - 1 - i % 2), index(i));
        } else if (p.type == cgltf_primitive_type_triangle_fan) {
            for (size_t i = 2; i < count; ++i)
                tri(index(0), index(i - 1), index(i));
        } else
            throw std::runtime_error("glTF primitive must contain triangles");
        if (!m.face_materials.empty()) {
            m.default_material = m.face_materials.front();
            if (std::all_of(m.face_materials.begin(), m.face_materials.end(),
                            [&](auto id) { return id == m.default_material; }))
                m.face_materials.clear();
        } else {
            auto& id = materials[{nullptr, 1}];
            if (!id) id = material(asset, "glTF default", {}, 1, 1);
            m.default_material = id;
        }
        add_mesh(asset, std::move(m), xf);
    }
};
void read_gltf(const fs::path& path, AssetGeometry& asset, const MeshImportOptions& options) {
    cgltf_options opt{};
    cgltf_data* doc = nullptr;
    require(cgltf_parse_file(&opt, path.c_str(), &doc) == cgltf_result_success, "Invalid glTF header or JSON");
    std::unique_ptr<cgltf_data, decltype(&cgltf_free)> cleanup(doc, cgltf_free);
    require(doc->asset.version && std::string_view(doc->asset.version) == "2.0", "Expected glTF 2.0");
    for (size_t i = 0; i < doc->buffer_views_count; ++i) {
        auto& v = doc->buffer_views[i];
        require(v.buffer && v.offset <= v.buffer->size && v.size <= v.buffer->size - v.offset,
                "Invalid buffer view");
    }
    for (size_t i = 0; i < doc->accessors_count; ++i) {
        auto& a = doc->accessors[i];
        size_t size = cgltf_calc_size(a.type, a.component_type);
        size_t unit = cgltf_component_size(a.component_type);
        require(unit && a.stride % unit == 0 && (!a.buffer_view || (a.buffer_view->offset + a.offset) % unit == 0),
                "Misaligned glTF accessor");
        require(size && a.count && a.count <= UINT32_MAX && a.stride >= size && a.stride <= 252,
                "Invalid accessor layout");
        if (a.buffer_view)
            require(a.offset <= a.buffer_view->size &&
                        (a.count - 1) * a.stride + size <= a.buffer_view->size - a.offset,
                    "Invalid accessor span");
        if (a.is_sparse) {
            auto& s = a.sparse;
            require(s.indices_buffer_view && s.values_buffer_view && s.count <= a.count && a.stride == size &&
                        s.indices_byte_offset <= s.indices_buffer_view->size &&
                        s.values_byte_offset <= s.values_buffer_view->size,
                    "Invalid sparse accessor");
        }
    }
    require(cgltf_load_buffers(&opt, doc, path.c_str()) == cgltf_result_success, "Cannot load glTF buffers");
    require(cgltf_validate(doc) == cgltf_result_success, "Invalid glTF buffers or scene graph");
    GltfReader reader{asset, path.parent_path(), *doc, {}, {}};
    auto scene = doc->scene ? doc->scene : doc->scenes_count ? doc->scenes : nullptr;
    std::unordered_set<const cgltf_node*> roots;
    if (scene)
        for (size_t i = 0; i < scene->nodes_count; ++i)
            roots.insert(scene->nodes[i]);
    for (size_t i = 0; i < doc->nodes_count; ++i) {
        auto node = &doc->nodes[i];
        if (!node->mesh) continue;
        auto root = node;
        while (root->parent)
            root = root->parent;
        if (scene && !roots.contains(root)) continue;
        float columns[16];
        cgltf_node_transform_world(node, columns);
        Mat4 xf;
        for (int j = 0; j < 16; ++j)
            xf.m[j] = columns[4 * (j % 4) + j / 4];
        for (size_t j = 0; j < node->mesh->primitives_count; ++j)
            reader.primitive(node->mesh->primitives[j], options.transform * z_up * xf,
                             node->name         ? node->name
                             : node->mesh->name ? node->mesh->name
                                                : asset.asset_name);
    }
}

void read_obj(const fs::path& path, AssetGeometry& asset, const MeshImportOptions& options) {
    tinyobj::ObjReader reader;
    tinyobj::ObjReaderConfig config;
    config.vertex_color = false;
    if (!reader.ParseFromFile(path.string(), config)) throw std::runtime_error(reader.Error());
    auto& a = reader.GetAttrib();
    if (reader.Warning().find("not found in a path") != std::string::npos)
        throw std::runtime_error(reader.Warning());
    std::map<std::pair<std::string, ColorSpace>, Image> images;
    auto map = [&](const std::string& file, ColorSpace space = ColorSpace::Linear) {
        if (file.empty()) return TextureMap{};
        auto& image = images[{file, space}];
        if (!image) image = std::make_shared<ImageTexture>(ImageTexture::load(path.parent_path() / file, space));
        return TextureMap{image};
    };
    std::vector<MaterialId> ids;
    for (auto& src : reader.GetMaterials()) {
        PbrMaterialTextures t;
        t.base_factor = {xyz(src.diffuse), src.dissolve};
        t.albedo = map(src.diffuse_texname, ColorSpace::SRGB);
        t.normal = map(src.normal_texname.empty() ? src.bump_texname : src.normal_texname);
        t.roughness = map(src.roughness_texname);
        t.metallic = map(src.metallic_texname);
        t.emission = map(src.emissive_texname, ColorSpace::SRGB);
        t.emission_factor = xyz(src.emission);
        t.opacity = map(src.alpha_texname);
        t.ao = map(src.ambient_texname);
        if (auto it = src.unknown_parameter.find("map_NIR"); it != src.unknown_parameter.end())
            t.nir = map(it->second);
        float rough = src.roughness > 0 ? src.roughness
                      : t.roughness     ? 1.f
                                        : std::pow(2.f / (2.f + src.shininess), .25f);
        float metal = t.metallic && !src.metallic ? 1 : src.metallic;
        ids.push_back(material(asset, src.name, std::move(t), rough, metal, src.ior > 1 ? src.ior : 1.5f));
    }
    for (auto& shape : reader.GetShapes()) {
        Mesh m;
        m.name = shape.name.empty() ? asset.asset_name : shape.name;
        m.default_material = options.default_material;
        std::map<std::array<int, 3>, uint32_t> vertices;
        bool has_uv = false, all_normals = true;
        auto vec = [](const auto& v, int i) {
            return Vec3{v.at(3ull * i), v.at(3ull * i + 1), v.at(3ull * i + 2)};
        };
        for (auto i : shape.mesh.indices) {
            auto [entry, inserted] =
                vertices.try_emplace({i.vertex_index, i.normal_index, i.texcoord_index}, m.positions.size());
            if (inserted) {
                m.positions.push_back(vec(a.vertices, i.vertex_index));
                if (!a.colors.empty()) m.vertex_albedo.push_back(reflectance(vec(a.colors, i.vertex_index)));
                if (i.normal_index >= 0)
                    m.normals.push_back(vec(a.normals, i.normal_index));
                else
                    all_normals = false;
                if (i.texcoord_index >= 0) {
                    has_uv = true;
                    auto j = size_t(i.texcoord_index) * 2;
                    m.uvs.emplace_back(a.texcoords.at(j), 1 - a.texcoords.at(j + 1));
                } else
                    m.uvs.emplace_back();
            }
            m.indices.push_back(entry->second);
        }
        if (!all_normals) m.normals.clear();
        if (!has_uv) m.uvs.clear();
        for (int id : shape.mesh.material_ids)
            m.face_materials.push_back(id < 0 ? options.default_material : ids.at(id));
        if (!m.face_materials.empty()) m.default_material = m.face_materials.front();
        add_mesh(asset, std::move(m), options.transform);
    }
}

void read_ply(const fs::path& path, AssetGeometry& asset, const MeshImportOptions& options) {
    std::ifstream input(path, std::ios::binary);
    input.exceptions(std::ios::badbit | std::ios::failbit);
    happly::PLYData data(input);
    Mesh m;
    m.name = asset.asset_name;
    m.default_material = options.default_material;
    auto& v = data.getElement("vertex");
    auto channel = [&](const std::string& name) {
        if (v.hasPropertyType<uint8_t>(name)) {
            auto c = v.getProperty<uint8_t>(name);
            std::vector<double> values(c.begin(), c.end());
            for (auto& x : values)
                x /= 255.;
            return values;
        }
        return v.getProperty<double>(name);
    };
    for (auto p : data.getVertexPositions())
        m.positions.emplace_back(p[0], p[1], p[2]);
    if (v.hasProperty("nx")) {
        auto x = channel("nx"), y = channel("ny"), z = channel("nz");
        for (size_t i = 0; i < v.count; ++i)
            m.normals.emplace_back(x[i], y[i], z[i]);
    }
    for (auto [u, w] : {std::pair{"u", "v"}, {"s", "t"}, {"texture_u", "texture_v"}})
        if (v.hasProperty(u) && v.hasProperty(w)) {
            auto x = channel(u), y = channel(w);
            for (size_t i = 0; i < v.count; ++i)
                m.uvs.emplace_back(x[i], y[i]);
            break;
        }
    if (v.hasProperty("red")) {
        auto x = channel("red"), y = channel("green"), z = channel("blue");
        for (size_t i = 0; i < v.count; ++i)
            m.vertex_albedo.push_back(reflectance(Vec3(float(x[i]), float(y[i]), float(z[i]))));
        if (v.hasProperty("nir")) {
            auto n = channel("nir");
            for (size_t i = 0; i < v.count; ++i)
                m.vertex_albedo[i].w = n[i];
        }
    }
    auto faces = data.getFaceIndices<uint32_t>();
    for (auto& f : faces) {
        require(f.size() >= 3, "Invalid PLY face");
        for (size_t k = 2; k < f.size(); ++k)
            m.indices.insert(m.indices.end(), {f[0], f[k - 1], f[k]});
    }
    add_mesh(asset, std::move(m), options.transform);
}
} // namespace

AssetGeometry import_mesh(const fs::path& path, const MeshImportOptions& options) {
    AssetGeometry asset;
    asset.asset_name = path.stem().string();
    asset.category = "mesh";
    auto ext = extension(path);
    try {
        if (ext == ".gltf" || ext == ".glb")
            read_gltf(path, asset, options);
        else if (ext == ".obj")
            read_obj(path, asset, options);
        else if (ext == ".ply")
            read_ply(path, asset, options);
        else
            throw std::invalid_argument("Expected GLB, glTF, OBJ or PLY");
        require(!asset.meshes.empty(), "No triangles in mesh");
        geom_ops::populate_surface_attrs(asset, options.bake);
        asset.bounds = geom_ops::compute_asset_bounds(asset);
        return asset;
    } catch (const std::exception& e) {
        throw std::runtime_error(path.string() + ": " + e.what());
    }
}
} // namespace sierra

namespace sierra {
namespace {
std::ofstream output(const fs::path& path) {
    std::ofstream f(path, std::ios::binary);
    f.exceptions(std::ios::badbit | std::ios::failbit);
    f.precision(9);
    return f;
}
void write(std::ostream& out, const auto& v) {
    out.write(reinterpret_cast<const char*>(v.data()), v.size() * sizeof(v[0]));
}
MaterialId face_material(const Mesh& m, size_t i) {
    return m.face_materials.empty() ? m.default_material : m.face_materials.at(i);
}
struct Draw {
    const MaterialLibrary& library;
    const MaterialLibrary* custom = nullptr;
    InstanceState state{};
    const PhysicalMaterial& get(MaterialId id) const {
        if (state.material_override) id = state.material_override;
        if (custom && id >= mat_id(BuiltinMaterial::BuiltinCount) && id < custom->size()) return custom->get(id);
        return library.get(id);
    }
};
const PbrMaterialTextures* textures(const PhysicalMaterial& m) {
    return dynamic_cast<const PbrMaterialTextures*>(m.textures.get());
}
TextureMap packed(const TextureMap& a, const TextureMap& b, auto sample) {
    auto& ref = a ? a : b;
    if (!ref) return {};
    auto w = std::max(a ? a.image->width() : 0, b ? b.image->width() : 0);
    auto h = std::max(a ? a.image->height() : 0, b ? b.image->height() : 0);
    TextureMap t{std::make_shared<ImageTexture>(ImageTexture::generate(w, h, sample))};
    t.u = ref.u;
    t.v = ref.v;
    return t;
}
TextureMap scalar_map(const TextureMap& t) {
    return packed(t, {}, [&](Vec2 uv) { return Vec4(Vec3(t.scalar(uv)), 1); });
}
struct Glb {
    Json doc = {{"asset", {{"version", "2.0"}, {"generator", "Big Sky"}}}, {"scene", 0}};
    std::vector<uint8_t> bytes;
    std::map<std::tuple<const PhysicalMaterial*, bool, bool>, int> materials;
    std::map<std::tuple<const Mesh*, MaterialId, const MaterialLibrary*>, int> meshes;
    std::set<std::string> extensions;

    int add(const char* key, Json object) {
        auto& array = doc[key];
        array.push_back(std::move(object));
        return int(array.size() - 1);
    }
    int view(const auto& v) {
        size_t len = v.size() * sizeof(v[0]);
        require(len && len <= UINT32_MAX - bytes.size(), "Empty or oversized GLB buffer");
        auto offset = bytes.size();
        auto p = reinterpret_cast<const uint8_t*>(v.data());
        bytes.insert(bytes.end(), p, p + len);
        while (bytes.size() % 4)
            bytes.push_back(0);
        return add("bufferViews", {{"buffer", 0}, {"byteOffset", offset}, {"byteLength", len}});
    }
    int accessor(const auto& v, const char* type, int component = 5126) {
        auto buffer = view(v);
        doc["bufferViews"][buffer]["target"] = component == 5125 ? 34963 : 34962;
        return add("accessors",
                   {{"bufferView", buffer}, {"count", v.size()}, {"type", type}, {"componentType", component}});
    }
    Json texture(const TextureMap& t, ColorSpace space = ColorSpace::Linear) {
        auto mode = [](Wrap w) { return w == Wrap::Clamp ? 33071 : w == Wrap::Mirror ? 33648 : 10497; };
        int image = add("images", {{"mimeType", "image/png"}, {"bufferView", view(t.image->png(space))}});
        int sampler = add("samplers", {{"wrapS", mode(t.u)}, {"wrapT", mode(t.v)}});
        Json info = {{"index", add("textures", {{"source", image}, {"sampler", sampler}})}};
        if (t.rotation || t.offset.x || t.offset.y || t.scale.x != 1 || t.scale.y != 1) {
            extensions.insert("KHR_texture_transform");
            info["extensions"]["KHR_texture_transform"] = {
                {"offset", {t.offset.x, t.offset.y}}, {"scale", {t.scale.x, t.scale.y}}, {"rotation", t.rotation}};
        }
        return info;
    }
    int material_id(const PhysicalMaterial& m, bool two_sided, bool measured) {
        auto key = std::tuple{&m, two_sided, measured};
        if (auto it = materials.find(key); it != materials.end()) return it->second;
        auto base = reflectance(m);
        auto t = textures(m);
        auto color = t ? t->base_factor : Vec4(base.xyz(), 1);
        // COLOR_0 multiplies base colour in a glTF viewer. Big Sky's measured
        // values are already reflectances, so an untinted base is required.
        if (measured && !t) color = {1, 1, 1, 1};
        Json mr = {{"baseColorFactor", {color.x, color.y, color.z, color.w}},
                   {"roughnessFactor", t && t->roughness ? t->roughness_factor : m.roughness},
                   {"metallicFactor", t && t->metallic ? t->metallic_factor : m.metallic}};
        Json mat = {{"name", m.name}, {"doubleSided", two_sided}, {"extras", {{"sierra_nir", base.w}}}};
        if (t) {
            auto albedo = t->albedo;
            if (t->opacity)
                albedo = packed(t->albedo, t->opacity, [&](Vec2 uv) {
                    auto p = t->albedo ? t->albedo.sample(uv) : Vec4(1, 1, 1, 1);
                    return Vec4(p.xyz(), p.w * t->opacity.scalar(uv));
                });
            if (albedo) mr["baseColorTexture"] = texture(albedo, ColorSpace::SRGB);
            if (t->opacity || color.w < 1) mat["alphaMode"] = "BLEND";
            if (t->roughness || t->metallic) {
                auto orm = packed(t->roughness, t->metallic, [&](Vec2 uv) {
                    return Vec4(1, t->roughness ? t->roughness.scalar(uv) : 1,
                                t->metallic ? t->metallic.scalar(uv) : 1, 1);
                });
                mr["metallicRoughnessTexture"] = texture(orm);
            }
            if (t->normal) {
                mat["normalTexture"] = texture(t->normal);
                mat["normalTexture"]["scale"] = t->normal_scale;
            }
            if (t->ao) {
                mat["occlusionTexture"] = texture(scalar_map(t->ao));
                mat["occlusionTexture"]["strength"] = t->ao_strength;
            }
            if (t->emission) mat["emissiveTexture"] = texture(t->emission, ColorSpace::SRGB);
            auto e = t->emission_factor;
            float strength = std::max(1.f, max_component(e));
            if (strength > 1) {
                extensions.insert("KHR_materials_emissive_strength");
                mat["extensions"]["KHR_materials_emissive_strength"]["emissiveStrength"] = strength;
            }
            mat["emissiveFactor"] = {e.x / strength, e.y / strength, e.z / strength};
            if (t->nir) mat["extras"]["sierra_nir_texture"] = texture(scalar_map(t->nir))["index"];
        }
        mat["pbrMetallicRoughness"] = std::move(mr);
        return materials[key] = add("materials", std::move(mat));
    }
    int geometry(const Mesh& m, const Draw& draw) {
        Json attributes;
        auto positions = m.positions;
        AABB bounds;
        for (auto& v : positions) {
            v = y_up.transform_point(v);
            bounds.expand(v);
        }
        int pos = accessor(positions, "VEC3");
        doc["accessors"][pos]["min"] = {bounds.min.x, bounds.min.y, bounds.min.z};
        doc["accessors"][pos]["max"] = {bounds.max.x, bounds.max.y, bounds.max.z};
        attributes["POSITION"] = pos;
        if (!m.normals.empty()) {
            auto normals = m.normals;
            for (auto& v : normals)
                v = normalize(y_up.transform_vector(v));
            attributes["NORMAL"] = accessor(normals, "VEC3");
        }
        if (!m.uvs.empty()) attributes["TEXCOORD_0"] = accessor(m.uvs, "VEC2");
        if (!m.vertex_albedo.empty()) {
            std::vector<Vec3> rgb;
            std::vector<float> nir;
            for (auto p : m.vertex_albedo) {
                rgb.push_back(clamp(p.xyz(), 0, 1));
                nir.push_back(p.w);
            }
            attributes["COLOR_0"] = accessor(rgb, "VEC3");
            attributes["_SIERRA_NIR"] = accessor(nir, "SCALAR");
        }
        std::map<MaterialId, std::vector<uint32_t>> faces;
        std::vector<Vec4> tangents;
        if (!m.tangents.empty() && !m.normals.empty() && !m.uvs.empty())
            for (auto t : m.tangents)
                tangents.emplace_back(normalize(y_up.transform_vector(t)), 1);
        for (size_t i = 0; i < m.triangle_count(); ++i) {
            auto id = face_material(m, i);
            auto f = m.indices.data() + 3 * i;
            auto& list = faces[id];
            list.insert(list.end(), f, f + 3);
            if (!tangents.empty()) {
                Vec2 a = m.uvs[f[1]] - m.uvs[f[0]], b = m.uvs[f[2]] - m.uvs[f[0]];
                auto t = textures(draw.get(id));
                float sign = t && t->normal ? t->bitangent_sign : a.x * b.y - a.y * b.x < 0 ? -1.f : 1.f;
                for (int j = 0; j < 3; ++j)
                    tangents[f[j]].w = sign;
            }
        }
        if (!tangents.empty()) attributes["TANGENT"] = accessor(tangents, "VEC4");
        Json primitives = Json::array();
        for (auto& [id, list] : faces)
            primitives.push_back(
                {{"attributes", attributes},
                 {"indices", accessor(list, "SCALAR", 5125)},
                 {"material", material_id(draw.get(id), m.double_sided, !m.vertex_albedo.empty())}});
        return add("meshes", {{"name", m.name}, {"primitives", std::move(primitives)}});
    }
    void emit(const Mesh& m, const Mat4& xf, const Draw& draw, bool cacheable) {
        auto key = std::tuple{&m, draw.state.material_override, draw.custom};
        auto it = meshes.find(key);
        int index = it == meshes.end() ? geometry(m, draw) : it->second;
        if (cacheable) meshes[key] = index;
        auto transform = y_up * xf * z_up;
        std::array<float, 16> columns;
        for (int j = 0; j < 16; ++j)
            columns[j] = transform.m[4 * (j % 4) + j / 4];
        Json node = {{"mesh", index}, {"name", m.name}};
        if (!std::equal(columns.begin(), columns.end(), Mat4{}.m)) node["matrix"] = columns;
        if (draw.state.instance_id) node["extras"]["instance_id"] = draw.state.instance_id;
        int id = add("nodes", std::move(node));
        doc["scenes"][0]["nodes"].push_back(id);
    }
    void save(const fs::path& path) {
        if (!extensions.empty()) doc["extensionsUsed"] = extensions;
        doc["buffers"][0]["byteLength"] = bytes.size();
        auto out = output(path);
        if (extension(path) == ".gltf") {
            auto bin = fs::path(path).replace_extension(".bin");
            doc["buffers"][0]["uri"] = bin.filename().string();
            auto b = output(bin);
            write(b, bytes);
            b.close();
            out << doc.dump(2);
        } else {
            auto json = doc.dump();
            while (json.size() % 4)
                json += ' ';
            size_t total = json.size() + bytes.size() + 28;
            require(total <= UINT32_MAX, "GLB exceeds 4 GiB");
            write(out, std::array<uint32_t, 5>{0x46546c67, 2, uint32_t(total), uint32_t(json.size()), 0x4e4f534a});
            write(out, json);
            write(out, std::array<uint32_t, 2>{uint32_t(bytes.size()), 0x004e4942});
            write(out, bytes);
        }
        out.close();
    }
};

struct Obj {
    fs::path path;
    std::ofstream obj, mtl;
    std::map<const PhysicalMaterial*, std::string> names;
    size_t next = 1;
    explicit Obj(const fs::path& p) : path(p), obj(output(p)), mtl(output(fs::path(p).replace_extension(".mtl"))) {
        obj << "mtllib " << p.stem().string() << ".mtl\n";
    }
    std::string name(const PhysicalMaterial& m) {
        if (auto it = names.find(&m); it != names.end()) return it->second;
        auto id = "m" + std::to_string(names.size()) + "_" + m.name;
        for (auto& c : id)
            if (!std::isalnum(static_cast<unsigned char>(c)) && c != '-') c = '_';
        auto t = textures(m);
        auto color = t ? t->base_factor.xyz() : reflectance(m).xyz();
        mtl << "newmtl " << id << "\nKd " << color.x << " " << color.y << " " << color.z << "\nPr " << m.roughness
            << "\nPm " << m.metallic << "\nNi " << m.ior << "\n";
        if (t) {
            auto image = [&](const std::string& slot, const TextureMap& a, ColorSpace space = ColorSpace::Linear) {
                if (!a) return;
                auto file = path.stem().string() + "_" + id + "_" + slot + ".png";
                a.image->write_png(path.parent_path() / file, space);
                mtl << slot << " " << file << "\n";
            };
            image("map_Kd", t->albedo, ColorSpace::SRGB);
            image("norm", t->normal);
            image("map_Pr", scalar_map(t->roughness));
            image("map_Pm", scalar_map(t->metallic));
            image("map_Ka", packed(t->ao, {}, [&](Vec2 uv) {
                      return Vec4(Vec3(lerpf(1, t->ao.scalar(uv), t->ao_strength)), 1);
                  }));
            image("map_d", scalar_map(t->opacity));
            image("map_NIR", scalar_map(t->nir));
            image("map_Ke", t->emission, ColorSpace::SRGB);
            auto e = t->emission_factor;
            mtl << "Ke " << e.x << " " << e.y << " " << e.z << "\nd " << t->base_factor.w << "\n";
        }
        return names[&m] = id;
    }
    void emit(const Mesh& m, const Draw& draw) {
        obj << "o " << m.name << '\n';
        for (size_t i = 0; i < m.positions.size(); ++i) {
            auto p = m.positions[i];
            obj << "v " << p.x << " " << p.y << " " << p.z;
            if (!m.vertex_albedo.empty()) {
                auto c = m.vertex_albedo[i];
                obj << " " << c.x << " " << c.y << " " << c.z;
            }
            obj << '\n';
        }
        for (size_t i = 0; i < m.positions.size(); ++i) {
            auto uv = m.uvs.empty() ? Vec2{} : m.uvs[i];
            obj << "vt " << uv.x << " " << 1 - uv.y << '\n';
        }
        for (auto n : m.normals)
            obj << "vn " << n.x << " " << n.y << " " << n.z << '\n';
        const PhysicalMaterial* last = nullptr;
        for (size_t i = 0; i < m.triangle_count(); ++i) {
            auto& mat = draw.get(face_material(m, i));
            if (last != &mat) {
                obj << "usemtl " << name(mat) << '\n';
                last = &mat;
            }
            obj << "f";
            for (int j = 0; j < 3; ++j) {
                size_t k = next + m.indices[3 * i + j];
                obj << " " << k << "/" << k << "/" << k;
            }
            obj << '\n';
        }
        next += m.positions.size();
    }
};
struct Ply {
    std::vector<float> x, y, z, nx, ny, nz, u, v, r, g, b, nir;
    std::vector<std::vector<uint32_t>> faces;
    void emit(const Mesh& m, const Draw& draw) {
        auto offset = x.size();
        require(offset + m.positions.size() <= INT32_MAX, "Too many PLY vertices");
        std::vector<MaterialId> ids(m.positions.size(), m.default_material);
        for (size_t i = 0; i < m.triangle_count(); ++i) {
            auto& f = faces.emplace_back();
            for (int j = 0; j < 3; ++j) {
                auto k = m.indices[i * 3 + j];
                ids[k] = face_material(m, i);
                f.push_back(offset + k);
            }
        }
        for (size_t i = 0; i < m.positions.size(); ++i) {
            auto p = m.positions[i], n = m.normals[i];
            x.push_back(p.x);
            y.push_back(p.y);
            z.push_back(p.z);
            nx.push_back(n.x);
            ny.push_back(n.y);
            nz.push_back(n.z);
            auto uv = m.uvs.empty() ? Vec2{} : m.uvs[i];
            u.push_back(uv.x);
            v.push_back(uv.y);
            auto& mat = draw.get(ids[i]);
            auto c = reflectance(mat);
            if (mat.textures) {
                auto s = mat.textures->sample(uv);
                if (s.has_albedo) c = reflectance(s.albedo);
                if (s.has_nir) c.w = s.nir;
            }
            if (!m.vertex_albedo.empty()) c = m.vertex_albedo[i];
            r.push_back(c.x);
            g.push_back(c.y);
            b.push_back(c.z);
            nir.push_back(c.w);
        }
    }
    void save(const fs::path& path, bool binary) {
        happly::PLYData data;
        data.addElement("vertex", x.size());
        auto& vert = data.getElement("vertex");
        vert.addProperty("x", x);
        vert.addProperty("y", y);
        vert.addProperty("z", z);
        vert.addProperty("nx", nx);
        vert.addProperty("ny", ny);
        vert.addProperty("nz", nz);
        vert.addProperty("u", u);
        vert.addProperty("v", v);
        vert.addProperty("red", r);
        vert.addProperty("green", g);
        vert.addProperty("blue", b);
        vert.addProperty("nir", nir);
        data.addFaceIndices(faces);
        auto out = output(path);
        data.write(out, binary ? happly::DataFormat::Binary : happly::DataFormat::ASCII);
        out.close();
    }
};

// Clip crossing faces, retaining the source indices for every interior vertex.
// A duplicate rim is acceptable, disconnected triangles across the DEM are not.
Mesh clip(const Mesh& m, const MeshCrop& crop) {
    Mesh out;
    out.name = m.name;
    out.double_sided = m.double_sided;
    out.default_material = m.default_material;
    out.default_part = m.default_part;
    constexpr uint32_t none = UINT32_MAX;
    struct Vertex {
        Vec3 p, n;
        Vec2 uv;
        Vec4 color;
        uint32_t id;
    };
    std::vector<uint32_t> ids(m.positions.size(), none);
    auto append = [&](const Vertex& v) {
        if (v.id != none && ids[v.id] != none) return ids[v.id];
        uint32_t k = out.positions.size();
        if (v.id != none) ids[v.id] = k;
        out.positions.push_back(v.p);
        if (!m.normals.empty()) out.normals.push_back(normalize(v.n));
        if (!m.uvs.empty()) out.uvs.push_back(v.uv);
        if (!m.vertex_albedo.empty()) out.vertex_albedo.push_back(v.color);
        return k;
    };
    std::vector<Vertex> poly, next;
    for (size_t i = 0; i < m.triangle_count(); ++i) {
        poly.clear();
        for (int j = 0; j < 3; ++j) {
            auto k = m.indices[3 * i + j];
            poly.push_back({m.positions[k], m.normals.empty() ? Vec3{} : m.normals[k],
                            m.uvs.empty() ? Vec2{} : m.uvs[k],
                            m.vertex_albedo.empty() ? Vec4{} : m.vertex_albedo[k], k});
        }
        for (int side = 0; side < 4 && !poly.empty(); ++side) {
            int d = side / 2;
            float bound = std::array{crop.min_xy.x, crop.max_xy.x, crop.min_xy.y, crop.max_xy.y}[side];
            auto distance = [&](const Vertex& v) { return (v.p[d] - bound) * (side % 2 ? -1 : 1); };
            next.clear();
            Vertex a = poly.back();
            for (auto b : poly) {
                float da = distance(a), db = distance(b);
                if ((da < 0 && db > 0) || (da > 0 && db < 0)) {
                    float t = da / (da - db);
                    auto p = lerp(a.p, b.p, t);
                    p[d] = bound;
                    next.push_back({p,
                                    lerp(a.n, b.n, t),
                                    a.uv + (b.uv - a.uv) * t,
                                    {lerp(a.color.xyz(), b.color.xyz(), t), lerpf(a.color.w, b.color.w, t)},
                                    none});
                }
                if (db >= 0) next.push_back(b);
                a = b;
            }
            next.swap(poly);
        }
        for (size_t k = 2; k < poly.size(); ++k) {
            out.indices.insert(out.indices.end(), {append(poly.front()), append(poly[k - 1]), append(poly[k])});
            out.face_materials.push_back(face_material(m, i));
            if (!m.face_parts.empty()) out.face_parts.push_back(m.face_parts[i]);
        }
    }
    if (!out.empty()) geom_ops::compute_tangents(out);
    return out;
}
Mesh tessellate(const CurveSet& curves) {
    Mesh m;
    m.name = curves.name;
    m.default_material = curves.material;
    m.default_part = curves.part;
    bool flat = curves.type == CurveSet::CurveType::FlatLinear;
    m.double_sided = flat;
    int sides = flat ? 2 : 5;
    auto point = [&](size_t i) {
        auto a = curves.vertices.at(i);
        if (flat) return a;
        auto b = curves.vertices.at(i + 1), c = curves.vertices.at(i + 2);
        return Vec4((a.xyz() + b.xyz() * 4 + c.xyz()) / 6, (a.w + 4 * b.w + c.w) / 6);
    };
    for (auto i : curves.indices) {
        auto a = point(i), b = point(i + 1);
        auto frame = Basis::from_normal(b.xyz() - a.xyz());
        uint32_t base = m.positions.size();
        for (int j = 0; j < sides; ++j) {
            float angle = kTwoPi * j / sides;
            auto n = frame.tangent * std::cos(angle) + frame.bitangent * std::sin(angle);
            for (auto p : {a, b}) {
                m.positions.push_back(p.xyz() + n * p.w);
                m.normals.push_back(flat ? frame.bitangent : n);
                m.uvs.emplace_back(float(j) / (sides - 1), float((m.positions.size() - 1) % 2));
            }
            if (!flat || !j) {
                uint32_t l = base + 2 * j, r = base + 2 * ((j + 1) % sides);
                m.indices.insert(m.indices.end(), {l, r, l + 1, l + 1, r, r + 1});
            }
        }
    }
    return m;
}
Mesh terrain_mesh(const Mesh& terrain, const std::optional<MeshCrop>& crop) {
    Mesh m = crop ? clip(terrain, *crop) : terrain;
    m.name = "Terrain";
    if (m.empty()) return m;
    auto bounds = geom_ops::compute_mesh_bounds(m);
    auto r = terrain.terrain_raster;
    m.terrain_raster.reset();
    m.uvs.clear();
    for (auto p : m.positions) {
        m.uvs.emplace_back((p.x - bounds.min.x) / bounds.extent().x, (bounds.max.y - p.y) / bounds.extent().y);
        if (r && !r->albedo_rgbnir.empty()) {
            int x = std::lround(saturate((p.x - r->min_xy.x) / (r->max_xy.x - r->min_xy.x)) * (r->albedo_cols - 1));
            int y = std::lround(saturate((r->max_xy.y - p.y) / (r->max_xy.y - r->min_xy.y)) * (r->albedo_rows - 1));
            m.vertex_albedo.push_back(r->albedo_rgbnir.at(size_t(y) * r->albedo_cols + x));
        }
    }
    if (r && !r->landcover.empty()) {
        if (m.face_materials.empty()) m.face_materials.resize(m.triangle_count(), m.default_material);
        for (size_t i = 0; i < m.triangle_count(); ++i) {
            auto f = m.indices.data() + 3 * i;
            auto p = (m.positions[f[0]] + m.positions[f[1]] + m.positions[f[2]]) / 3;
            int x =
                std::lround(saturate((p.x - r->min_xy.x) / (r->max_xy.x - r->min_xy.x)) * (r->landcover_cols - 1));
            int y =
                std::lround(saturate((r->max_xy.y - p.y) / (r->max_xy.y - r->min_xy.y)) * (r->landcover_rows - 1));
            auto code = r->landcover.at(size_t(y) * r->landcover_cols + x);
            if (code) m.face_materials[i] = r->materials.at(code);
        }
    }
    geom_ops::compute_tangents(m);
    return m;
}
struct Exporter {
    const fs::path& path;
    const MeshExportOptions& options;
    std::optional<Glb> glb;
    std::optional<Obj> obj;
    std::optional<Ply> ply;
    std::map<const CurveSet*, Mesh> curves;
    std::map<const Mesh*, AABB> bounds;
    bool written = false;
    Exporter(const fs::path& file, const MeshExportOptions& opts) : path(file), options(opts) {
        if (auto c = opts.crop) require(c->min_xy.x < c->max_xy.x && c->min_xy.y < c->max_xy.y, "Invalid crop");
        auto ext = extension(path);
        if (ext == ".glb" || ext == ".gltf")
            glb.emplace();
        else if (ext == ".obj")
            obj.emplace(path);
        else if (ext == ".ply")
            ply.emplace();
        else
            throw std::invalid_argument("Expected GLB, glTF, OBJ or PLY");
    }
    void emit(const Mesh& src, Mat4 xf, Draw draw, bool terrain = false) {
        if (src.empty()) return;
        bool partial = false;
        if (options.crop && !terrain) {
            auto& box = bounds[&src];
            if (!box.valid()) box = geom_ops::compute_mesh_bounds(src);
            auto b = box.transformed(xf);
            auto [lo, hi] = *options.crop;
            if (b.max.x < lo.x || b.min.x > hi.x || b.max.y < lo.y || b.min.y > hi.y) return;
            partial = b.min.x < lo.x || b.max.x > hi.x || b.min.y < lo.y || b.max.y > hi.y;
        }
        if (glb && !partial)
            glb->emit(src, xf, draw, !terrain);
        else {
            auto m = src;
            transform(m, xf);
            if (partial) m = clip(m, *options.crop);
            if (m.empty()) return;
            if (m.normals.empty()) geom_ops::compute_normals(m);
            if (obj)
                obj->emit(m, draw);
            else if (ply)
                ply->emit(m, draw);
            else
                glb->emit(m, {}, draw, false);
        }
        written = true;
    }
    void group(const std::vector<Mesh>& meshes, const std::vector<CurveSet>& strands,
               const std::vector<InstanceGroup>& groups, const std::vector<Prototype>& protos, Mat4 xf, Draw draw,
               size_t depth = 0) {
        require(depth <= protos.size(), "Cyclic prototype references");
        for (auto& m : meshes)
            emit(m, xf, draw);
        if (options.include_curves)
            for (auto& c : strands) {
                auto [it, inserted] = curves.try_emplace(&c);
                if (inserted) it->second = tessellate(c);
                emit(it->second, xf, draw);
            }
        for (auto& g : groups) {
            auto& proto = protos.at(g.prototype_index);
            for (size_t i = 0; i < g.count(); ++i) {
                auto d = draw;
                if (!g.states.empty() && g.states.at(i).material_override)
                    d.state.material_override = g.states[i].material_override;
                group(proto.meshes, proto.curves, proto.sub_instances, protos, xf * g.transforms[i], d, depth + 1);
            }
        }
    }
    void save() {
        require(written, "No geometry inside export bounds");
        if (glb) glb->save(path);
        if (ply) ply->save(path, options.binary_ply);
        if (obj) {
            obj->obj.close();
            obj->mtl.close();
        }
    }
};
} // namespace
void export_mesh(const fs::path& path, const AssetGeometry& a, const MeshExportOptions& o) {
    Exporter out(path, o);
    out.group(a.meshes, a.curves, a.instances, a.prototypes, {}, Draw{a.custom_materials});
    out.save();
}
void export_mesh(const fs::path& path, const CompiledTile& tile, const MeshExportOptions& o) {
    Exporter out(path, o);
    auto& s = tile.scene;
    if (out.glb) {
        auto& geo = tile.georef;
        out.glb->doc["asset"]["extras"] = {{"crs", geo.crs},
                                           {"origin_lat", geo.origin_lat},
                                           {"origin_lon", geo.origin_lon},
                                           {"datum_elevation_m", geo.datum_elevation_m},
                                           {"tile_id", tile.tile_id}};
    }
    if (o.include_terrain && !s.terrain.empty()) {
        auto m = terrain_mesh(s.terrain, o.crop);
        out.emit(m, {}, Draw{s.materials}, true);
        if (o.include_assets)
            out.group({}, s.terrain_curves, s.terrain_instances, s.terrain_prototypes, {}, Draw{s.materials});
    }
    if (o.include_assets)
        for (auto& p : s.assets) {
            auto& a = *p.asset;
            auto xf = p.world_transform.relative_to({});
            if (o.crop && a.bounds.valid()) {
                auto b = a.bounds.transformed(xf);
                auto [lo, hi] = *o.crop;
                if (b.max.x < lo.x || b.min.x > hi.x || b.max.y < lo.y || b.min.y > hi.y) continue;
            }
            out.group(a.meshes, a.curves, a.instances, a.prototypes, xf,
                      Draw{s.materials, &a.custom_materials, p.state});
        }
    out.save();
}
} // namespace sierra
