"""Scene work that runs inside Blender for bigsky.blender_bridge.

Blender runs this file headless as ``blender -b [scene.blend] --python
blender_worker.py -- job.json``. The job names an action and a result file.
This module imports only Blender's own Python, never the bigsky package.

Scenes keep editable geometry in two collections and reference geometry in
a third. ``Terrain`` holds the DEM surface, ``SculptTarget`` holds a hero
asset or new placements, and ``Context`` holds unselectable surroundings.
"""

import hashlib
import json
import math
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

TERRAIN, TARGET, CONTEXT = "Terrain", "SculptTarget", "Context"


def collection(name):
    found = bpy.data.collections.get(name)
    if not found:
        found = bpy.data.collections.new(name)
        bpy.context.scene.collection.children.link(found)
    return found


def meshes(name):
    found = bpy.data.collections.get(name)
    return sorted((o for o in found.all_objects if o.type == "MESH"), key=lambda o: o.name) if found else []


def import_glb(path, into):
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=str(path))
    target = collection(into)
    added = [o for o in bpy.data.objects if o not in before]
    for o in added:
        for owner in list(o.users_collection):
            owner.objects.unlink(o)
        target.objects.link(o)
    return added


def world_mesh(o, depsgraph):
    """Evaluated vertices in world metres and triangle indices of one object."""
    evaluated = o.evaluated_get(depsgraph)
    mesh = evaluated.to_mesh()
    mesh.calc_loop_triangles()
    co = np.empty(len(mesh.vertices) * 3, np.float64)
    mesh.vertices.foreach_get("co", co)
    tris = np.empty(len(mesh.loop_triangles) * 3, np.int64)
    mesh.loop_triangles.foreach_get("vertices", tris)
    evaluated.to_mesh_clear()
    matrix = np.array(o.matrix_world, np.float64)
    co = co.reshape(-1, 3) @ matrix[:3, :3].T + matrix[:3, 3]
    return co, tris.reshape(-1, 3)


def fingerprint(name):
    """Digest of the evaluated world-space surface, so modifiers count as edits."""
    digest = hashlib.sha1()
    depsgraph = bpy.context.evaluated_depsgraph_get()
    for o in meshes(name):
        co, tris = world_mesh(o, depsgraph)
        digest.update(np.round(co, 4).astype(np.float32).tobytes())
        digest.update(tris.astype(np.int32).tobytes())
    return digest.hexdigest()


def bounds(objects):
    depsgraph = bpy.context.evaluated_depsgraph_get()
    lo, hi = np.full(3, np.inf), np.full(3, -np.inf)
    for o in objects:
        co, _ = world_mesh(o, depsgraph)
        if len(co):
            lo, hi = np.minimum(lo, co.min(0)), np.maximum(hi, co.max(0))
    return [lo.tolist(), hi.tolist()] if np.isfinite(lo).all() else None


def select_only(objects):
    for o in bpy.context.view_layer.objects:
        o.select_set(False)
    for o in objects:
        o.select_set(True)
    if objects:
        bpy.context.view_layer.objects.active = objects[0]


def export_glb(objects, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    select_only(objects)
    # Applying modifiers would duplicate shared meshes, so apply only when there are any.
    bpy.ops.export_scene.gltf(filepath=str(path), export_format="GLB", use_selection=True,
                              export_apply=any(o.modifiers for o in objects), export_yup=True,
                              export_extras=False)


def light_scene(sun, camera, resolution):
    scene = bpy.context.scene
    scene.unit_settings.system = "METRIC"
    scene.render.resolution_x, scene.render.resolution_y = resolution
    # Big Sky measures solar azimuth from +X toward +Y.
    elevation, azimuth = math.radians(sun["elevation_deg"]), math.radians(sun["azimuth_deg"])
    toward_sun = Vector((math.cos(elevation) * math.cos(azimuth), math.cos(elevation) * math.sin(azimuth),
                         math.sin(elevation)))
    light = bpy.data.lights.new("Sun", "SUN")
    light.energy, light.angle = 4.0, math.radians(0.53)
    lamp = bpy.data.objects.new("Sun", light)
    lamp.rotation_euler = (-toward_sun).to_track_quat("-Z", "Y").to_euler()
    scene.collection.objects.link(lamp)
    world = bpy.data.worlds.new("Sky")
    world.use_nodes = True
    nodes = world.node_tree.nodes
    sky = nodes.new("ShaderNodeTexSky")
    sky.sky_type, sky.sun_disc = "MULTIPLE_SCATTERING", False
    sky.sun_elevation, sky.sun_rotation = elevation, azimuth - math.pi / 2
    background = nodes["Background"]
    background.inputs["Strength"].default_value = 0.35
    world.node_tree.links.new(sky.outputs["Color"], background.inputs["Color"])
    scene.world = world
    eye, target = Vector(camera["position"]), Vector(camera["look_at"])
    lens = bpy.data.cameras.new("Camera")
    lens.sensor_fit, lens.angle = "VERTICAL", math.radians(camera["vfov_deg"])
    lens.clip_start, lens.clip_end = 0.05, max(1000.0, 4 * (eye - target).length)
    view = bpy.data.objects.new("Camera", lens)
    view.location = eye
    view.rotation_euler = (target - eye).to_track_quat("-Z", "Y").to_euler()
    scene.collection.objects.link(view)
    scene.camera = view


def build(job):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    for name in (TERRAIN, TARGET, CONTEXT):
        collection(name)
    for item in job["imports"]:
        added = import_glb(item["file"], item["collection"])
        if item["collection"] == CONTEXT:
            for o in added:
                o.hide_select = True
    light_scene(job["sun"], job["camera"], job["resolution"])
    editable = meshes(TERRAIN) or meshes(TARGET)
    select_only(editable[:1])
    bpy.ops.wm.save_as_mainfile(filepath=job["blend"])
    return {
        "blender": bpy.app.version_string,
        "fingerprints": {name: fingerprint(name) for name in (TERRAIN, TARGET) if meshes(name)},
        "bounds": {name: bounds(meshes(name)) for name in (TERRAIN, TARGET, CONTEXT) if meshes(name)},
    }


def bake(o, users):
    """Apply o's modifiers and give the result to every object sharing its mesh."""
    depsgraph = bpy.context.evaluated_depsgraph_get()
    mesh = bpy.data.meshes.new_from_object(o.evaluated_get(depsgraph), preserve_all_data_layers=True,
                                          depsgraph=depsgraph)
    old = o.data
    o.modifiers.clear()
    for user in users:
        user.data = mesh
    if old.users == 0:
        bpy.data.meshes.remove(old)


def falloff(distance, radius, hardness):
    # Big Sky's brush profile: full weight inside the hard core, smoothstep to the rim.
    t = np.clip((distance - hardness * radius) / max(radius * (1 - hardness), 1e-9), 0, 1)
    return np.where(distance < radius, 1 - t * t * (3 - 2 * t), 0.0)


def stroke(objects, op):
    center = np.array(op["center"], np.float64)
    for o in objects:
        mesh = o.data
        co = np.empty(len(mesh.vertices) * 3, np.float64)
        mesh.vertices.foreach_get("co", co)
        co = co.reshape(-1, 3)
        matrix = np.array(o.matrix_world, np.float64)
        world = co @ matrix[:3, :3].T + matrix[:3, 3]
        offset = world[:, : len(center)] - center
        weight = falloff(np.linalg.norm(offset, axis=1), op["radius"], op["hardness"]) * op["strength"]
        if not weight.any():
            continue
        if mesh.users > 1:
            # Only instances the brush touches stop sharing their mesh.
            mesh = o.data = mesh.copy()
        if op["along"] == "normal":
            normals = np.empty(len(mesh.vertices) * 3, np.float64)
            mesh.vertices.foreach_get("normal", normals)
            local = normals.reshape(-1, 3) * weight[:, None]
        else:
            # Convert a world-space Z displacement into the object's own frame.
            local = np.outer(weight, np.linalg.inv(matrix[:3, :3])[:, 2])
        mesh.vertices.foreach_set("co", (co + local).ravel())
        mesh.update()


def unwrap(o, angle_limit_deg):
    select_only([o])
    with bpy.context.temp_override(active_object=o, object=o, selected_objects=[o]):
        bpy.ops.object.mode_set(mode="EDIT")
        bpy.ops.mesh.select_all(action="SELECT")
        bpy.ops.uv.smart_project(angle_limit=math.radians(angle_limit_deg))
        bpy.ops.object.mode_set(mode="OBJECT")


def apply(objects, op):
    kind = op["op"]
    if kind == "stroke":
        return stroke(objects, op)
    if kind == "script":
        code = Path(op["path"]).read_text(encoding="utf8")
        return exec(compile(code, op["path"], "exec"), {"bpy": bpy, "np": np, "objects": objects})
    texture = None
    if kind == "displace":
        texture = bpy.data.textures.new("SierraDisplace", "CLOUDS")
        texture.noise_scale, texture.noise_depth = op["scale"], 4
    # Modifiers act in object space, so instances that share a mesh are edited once.
    shared = {}
    for o in objects:
        shared.setdefault(o.data, []).append(o)
    for users in shared.values():
        o = users[0]
        if kind == "uv_unwrap":
            unwrap(o, op["angle_limit_deg"])
            continue
        if kind == "subdivide":
            m = o.modifiers.new("Subdivide", "SUBSURF")
            m.levels = m.render_levels = op["levels"]
            m.subdivision_type = "SIMPLE" if op["simple"] else "CATMULL_CLARK"
            m.boundary_smooth = "PRESERVE_CORNERS"
        elif kind == "displace":
            m = o.modifiers.new("Displace", "DISPLACE")
            m.texture, m.texture_coords = texture, "LOCAL"
            m.strength, m.mid_level = op["strength"], 0.5
            m.direction = "Z" if op["along"] == "z" else "NORMAL"
        elif kind == "smooth":
            m = o.modifiers.new("Smooth", "SMOOTH")
            m.factor, m.iterations = op["factor"], op["iterations"]
        elif kind == "decimate":
            m = o.modifiers.new("Decimate", "DECIMATE")
            m.ratio = op["ratio"]
        else:
            raise ValueError(f"Unknown operation {kind}")
        bake(o, users)


def operate(job):
    if job.get("glb"):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        import_glb(job["glb"], job["collection"])
    name = job["collection"] or (TERRAIN if meshes(TERRAIN) else TARGET)
    objects = meshes(name)
    if not objects:
        raise ValueError(f"Collection {name} has no meshes to edit")
    for op in job["ops"]:
        apply(objects, op)
    if job.get("export"):
        export_glb(objects, job["export"])
    if not job.get("glb"):
        bpy.ops.wm.save_mainfile()
    return {"collection": name, "objects": len(objects), "bounds": bounds(objects)}


def surface_heights(objects, grid):
    """Highest surface elevation above each DEM site, NaN where the mesh is absent."""
    depsgraph = bpy.context.evaluated_depsgraph_get()
    parts = [world_mesh(o, depsgraph) for o in objects]
    offset, vertices, triangles = 0, [], []
    for co, tris in parts:
        vertices.append(co)
        triangles.append(tris + offset)
        offset += len(co)
    co, tris = np.concatenate(vertices), np.concatenate(triangles)
    tree = BVHTree.FromPolygons(co.tolist(), tris.tolist())
    top = co[:, 2].max() + 10.0
    rows, cols = grid["rows"], grid["cols"]
    (x0, y0), (x1, y1) = grid["min_xy"], grid["max_xy"]
    heights = np.full((rows, cols), np.nan, np.float64)
    down = Vector((0, 0, -1))
    # DEM rows run north to south, columns west to east.
    for r in range(rows):
        y = y1 - r * (y1 - y0) / (rows - 1)
        for c in range(cols):
            hit, *_ = tree.ray_cast(Vector((x0 + c * (x1 - x0) / (cols - 1), y, top)), down)
            if hit:
                heights[r, c] = hit.z
    return heights


def extract(job):
    if job.get("glb"):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        import_glb(job["glb"], job["glb_collection"])
    result = {}
    if terrain := job.get("terrain"):
        objects = meshes(TERRAIN)
        changed = bool(objects) and fingerprint(TERRAIN) != terrain["fingerprint"]
        result["terrain"] = {"changed": changed}
        if changed and terrain.get("grid"):
            edited = surface_heights(objects, terrain["grid"])
            baseline = import_glb(terrain["baseline"], "SierraBaseline")
            np.save(terrain["delta"], (edited - surface_heights(baseline, terrain["grid"])).astype(np.float32))
            result["terrain"]["delta"] = terrain["delta"]
        elif changed:
            export_glb(objects, terrain["export"])
            result["terrain"]["export"] = terrain["export"]
    if target := job.get("target"):
        objects = meshes(TARGET)
        changed = bool(objects) and fingerprint(TARGET) != target["fingerprint"]
        result["target"] = {"changed": changed}
        if changed:
            export_glb(objects, target["export"])
            result["target"]["export"] = target["export"]
    if placements := job.get("placements"):
        found = collection(TARGET)
        roots = sorted((o for o in found.all_objects if o.parent is None), key=lambda o: o.name)
        result["placements"] = []
        for i, o in enumerate(roots):
            members = [o, *o.children_recursive]
            if not any(m.type == "MESH" for m in members):
                continue
            location = o.location.copy()
            o.location = (0, 0, 0)
            bpy.context.view_layer.update()
            path = Path(placements["dir"]) / f"placement_{i:03d}.glb"
            export_glb([m for m in members if m.type == "MESH"], path)
            o.location = location
            result["placements"].append({"name": o.name, "file": str(path), "location": list(location)})
    return result


def main():
    # Saving in place should not leave .blend1 backups beside the scene.
    bpy.context.preferences.filepaths.save_version = 0
    job = json.loads(Path(sys.argv[sys.argv.index("--") + 1]).read_text(encoding="utf8"))
    action = {"build": build, "operate": operate, "extract": extract}[job["action"]]
    result = action(job)
    Path(job["result"]).write_text(json.dumps(result), encoding="utf8")


main()
