"""End-to-end checks of the native runner, the Blender bridge, the viewer and their CLI.

They run the real tools: sierra_* from SIERRA_PREFIX, PATH or the repo's
build/, and Blender from SIERRA_BLENDER or PATH. Missing tools skip.
"""

import http.client
import io
import json
import shutil
import subprocess
import threading
import time
import urllib.error
import urllib.request
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from bigsky import blender_bridge as bridge
from bigsky import native
from bigsky.cli import main
from bigsky.native import Camera, NativeError, RenderSettings, Source
from bigsky.project import save_json
from bigsky.studio import make_server


def _have_native():
    try:
        return all(native.tool(t) for t in ("sierra_render", "sierra_sculpt", "sierra_sim")) and \
            "ponderosa_pine" in native.plugins()
    except FileNotFoundError:
        return False


def _have_blender():
    try:
        return bridge.blender().is_file()
    except FileNotFoundError:
        return False


pytestmark = pytest.mark.skipif(not _have_native(), reason="Big Sky binaries and plugins are not built")
needs_blender = pytest.mark.skipif(not _have_blender(), reason="Blender is not installed")

FAST = RenderSettings(width=160, height=120, spp=4)


def _png(path):
    with Image.open(path) as image:
        assert image.format == "PNG"
        pixels = np.asarray(image.convert("RGB"))
    assert pixels.std() > 1, f"{path} is blank"
    return pixels


def _foliage(path):
    """Fraction of pixels that are needle green rather than bark, soil or grey-green sky.
    A pine replayed without its needles scores 0; with them, several per cent."""
    rgb = _png(path).astype(int)
    return float((rgb[..., 1] - np.maximum(rgb[..., 0], rgb[..., 2]) > 8).mean())


def _cli_json(argv):
    with redirect_stdout(io.StringIO()) as out:
        main(argv)
    return json.loads(out.getvalue())


def _cli_error(argv):
    with redirect_stdout(io.StringIO()) as out, pytest.raises(SystemExit) as done:
        main(argv)
    assert done.value.code != 0
    return json.loads(out.getvalue())["error"]


@pytest.fixture(scope="module")
def tile(tmp_path_factory):
    """A 64 m tile of rolling DEM with no placements, enough for native terrain capture."""
    folder = tmp_path_factory.mktemp("tile")
    rows = cols = 65
    y, x = np.mgrid[0:rows, 0:cols] / (rows - 1)
    (3 * np.sin(3.1 * x) * np.cos(2.3 * y) + 2 * x).astype("<f4").tofile(folder / "dem.f32")
    path = folder / "rolling.json"
    save_json(path, {"tile_id": "rolling", "seed": 7,
                     "bounds_xy": {"x_min": -32, "y_min": -32, "x_max": 32, "y_max": 32},
                     "terrain": {"rows": rows, "cols": cols, "dem_f32": "dem.f32"}})
    return path


@pytest.fixture(scope="module")
def sequence(tmp_path_factory):
    out = tmp_path_factory.mktemp("sequence")
    scenario = {"count": 2, "interval": 0.6, "dt": 0.2, "width": 160, "height": 96, "spp": 2,
                "thermal": True, "ignitions": [{"x": 1, "y": 0, "radius": 2}]}
    return native.simulate(scenario, out, "ponderosa_pine")


@pytest.fixture(scope="module")
def gallery(tmp_path_factory):
    out = tmp_path_factory.mktemp("gallery")
    images = native.render("ponderosa_pine", out, views=("hero", "nadir"), settings=FAST, aovs=True)
    return out, images


# Native runner ----------------------------------------------------------------

def test_sources_parse_and_reject_clearly(tile):
    assert Source.parse("ponderosa_pine").is_plugin
    assert Source.parse(tile).kind == "tile"
    terrain = Source.parse("terrain:40:65")
    assert (terrain.kind, terrain.span_m, terrain.resolution) == ("terrain", 40, 65)
    with pytest.raises(ValueError, match="ponderosa_pine"):
        Source.parse("no_such_asset")
    with pytest.raises(NativeError, match="Cannot read sculpt layer"):
        native.sculpt("terrain:20:33", layers=["/nonexistent.sierra_sculpt.json"])


def test_sculpt_reports_geometry_and_replays_height_patches(tmp_path):
    asset = native.sculpt("ponderosa_pine")
    assert asset.vertices > 1000 and asset.triangles > 1000
    assert asset.bounds.max[2] > 5

    flat = native.sculpt("terrain:40:65")
    assert (flat.terrain_rows, flat.terrain_cols) == (65, 65)
    layer = tmp_path / "raise.sierra_sculpt.json"
    save_json(layer, {"version": 1, "patches": [
        {"row": 0, "col": 0, "rows": 65, "cols": 65, "heights": [5.0] * 65 ** 2, "mask": [1.0] * 65 ** 2}]})
    raised = native.sculpt("terrain:40:65", layers=[layer], render=tmp_path / "raised.png", settings=FAST)
    assert raised.bounds.min[2] == pytest.approx(flat.bounds.min[2] + 5, abs=1e-3)
    assert raised.bounds.max[2] == pytest.approx(flat.bounds.max[2] + 5, abs=1e-3)
    assert _png(raised.render).shape == (120, 160, 3)


def test_render_writes_custom_pose_channels(tmp_path):
    camera = Camera((9, -11, 5), (0, 0, 4), 38)
    images = native.render("ponderosa_pine", tmp_path, settings=RenderSettings(160, 120, 4, camera),
                           aovs=True, nir=True)
    assert set(images) == {"custom", "custom_nir", "custom_albedo", "custom_normal", "custom_depth",
                           "custom_part_id"}
    for path in images.values():
        assert Image.open(path).size == (160, 120)
    with pytest.raises(ValueError, match="asset plugins"):
        native.render("terrain:20", tmp_path)


def test_simulate_writes_a_sequence(sequence):
    manifest = json.loads(sequence.sequence.read_text())
    assert [f["name"] for f in manifest["frames"]] == ["frame_0", "frame_1"]
    assert manifest["frames"][1]["time_s"] > manifest["frames"][0]["time_s"]
    for frame in sequence.frames:
        assert set(frame.images) >= {"beauty", "thermal"}
        _png(frame.images["beauty"])
    assert json.loads(sequence.telemetry.read_text())["scenario"]


def test_inspect_builds_a_contact_sheet(tmp_path):
    report = native.inspect("terrain:40:65", tmp_path, settings=FAST)
    assert len(report.panels) == 5
    assert all(p.path.is_file() for p in report.panels)
    _png(report.sheet)


def test_inspect_stretches_the_depth_panel(tmp_path):
    report = native.inspect("ponderosa_pine", tmp_path, settings=FAST)
    depth = next(p.path for p in report.panels if p.label == "depth")
    raw = np.asarray(Image.open(depth))
    assert raw.dtype == np.uint16
    shown = np.asarray(native._depth_display(Image.open(depth)))[..., 0]
    hits = shown[raw > 1]
    assert hits.std() > 25, "depth structure is flat"
    assert (hits == 255).mean() < 0.05 and (shown[raw == 0] == 0).all()


def test_capture_needs_both_paths():
    with pytest.raises(ValueError, match="both"):
        native.sculpt("terrain:20:9", capture_terrain=Path("terrain.glb"))


def test_sky_options_reach_every_renderer(tmp_path):
    clear = native.sculpt("terrain:30:49", render=tmp_path / "clear.png", settings=FAST)
    smoky = native.sculpt("terrain:30:49", render=tmp_path / "smoke.png", settings=FAST, atmo_preset="smoke",
                          cloud_args=["--clouds", "0.5"])
    assert np.abs(_png(clear.render).astype(int) - _png(smoky.render)).mean() > 2
    images = native.render("ponderosa_pine", tmp_path / "golden", views=("hero",), settings=FAST,
                           atmo_preset="golden")
    _png(images["hero"])
    with pytest.raises(NativeError, match="preset"):
        native.render("ponderosa_pine", tmp_path / "bad", settings=FAST, atmo_preset="no_such_sky")
    assert "preset" in _cli_error(["sculpt", "terrain:30:49", "--render", str(tmp_path / "x.png"),
                                   "--atmo-preset", "no_such_sky", "--json"])


# Blender bridge ---------------------------------------------------------------

@needs_blender
def test_terrain_roundtrip_raises_the_stroked_ground(tmp_path):
    stroke = bridge.Stroke(center=(5, -5), radius=8, strength=4)
    report = bridge.roundtrip("terrain:60:97", tmp_path, [stroke], settings=FAST)
    assert report.patch["max_raise_m"] == pytest.approx(4, abs=0.01)
    assert report.patch["max_lower_m"] >= -0.001
    assert not report.replaced_target and not report.placements
    assert report.changed_fraction > 0.01
    _png(report.after)
    assert json.loads(report.layer.read_text())["patches"][0]["rows"] == report.patch["rows"]


@needs_blender
def test_asset_roundtrip_replaces_the_sculpted_mesh_and_keeps_its_needles(tmp_path):
    settings = RenderSettings(width=240, height=320, spp=8)
    report = bridge.roundtrip("ponderosa_pine", tmp_path,
                              [bridge.Stroke(center=(0, 0, 3), radius=1.5, strength=0.6, along="normal")],
                              settings=settings)
    assert report.replaced_target
    instances = json.loads(report.layer.read_text())["instances"]
    assert instances == [{"op": "Replace", "id": 1, "source": "edited/target.glb", "seat": False,
                          "grade": False, "preserve_structure": True}]
    assert report.changed_fraction > 0.005
    manifest = bridge.BridgeManifest.load(tmp_path)
    assert manifest.editable == "SculptTarget" and manifest.blender.startswith("5.") and not manifest.curves
    # The procedural pine seen from the same camera: the edit must keep its crown.
    original = tmp_path / "original.png"
    camera = Camera.orbit(native.sculpt(tmp_path / "target.glb").bounds, 210, 28, aspect=240 / 320)
    native.sculpt("ponderosa_pine", render=original, settings=RenderSettings(240, 320, 8, camera))
    crown = _foliage(original)
    assert crown > 0.03
    assert _foliage(report.before) == pytest.approx(crown, rel=0.35)
    assert _foliage(report.after) == pytest.approx(crown, rel=0.35)


@needs_blender
def test_tile_roundtrip_captures_terrain_and_new_objects(tmp_path, tile):
    script = tmp_path / "monolith.py"
    script.write_text(
        "import bmesh, bpy\n"
        "mesh = bpy.data.meshes.new('Monolith')\n"
        "shape = bmesh.new()\n"
        "bmesh.ops.create_cube(shape, size=1.0)\n"
        "shape.to_mesh(mesh)\n"
        "monolith = bpy.data.objects.new('Monolith', mesh)\n"
        "monolith.scale = (2, 2, 6)\n"
        "monolith.location = (12, 10, 0)\n"
        "bpy.data.collections['SculptTarget'].objects.link(monolith)\n")
    out = tmp_path / "bridge"
    exported = bridge.export_to_blender(tile, out)
    assert exported.editable == "Terrain" and "context" not in exported.files
    bridge.headless_sculpt_op(out, [bridge.Stroke(center=(-10, -8), radius=6, strength=-2), bridge.Script(str(script))])
    imported = bridge.import_from_blender(out, out / "edit.sierra_sculpt.json")
    assert imported.patch["max_lower_m"] == pytest.approx(-2, abs=0.01)
    assert [p["id"] for p in imported.placements] == [bridge.PLACEMENT_IDS]
    added = json.loads(imported.layer.read_text())["instances"][0]
    assert added["op"] == "Add" and added["position"] == [pytest.approx(12), pytest.approx(10), 0.0]
    placed = tmp_path / "placed.glb"
    replay = native.sculpt(tile, layers=[imported.layer], export=placed, ground=False)
    assert replay.placed_assets == 1
    monolith = native.sculpt(placed).bounds
    assert monolith.min[:2] == (pytest.approx(11, abs=0.01), pytest.approx(9, abs=0.01))
    assert monolith.max[:2] == (pytest.approx(13, abs=0.01), pytest.approx(11, abs=0.01))
    assert monolith.max[2] - monolith.min[2] == pytest.approx(6, abs=0.01)
    u, v = (12 + 32) / 64, (32 - 10) / 64
    assert monolith.min[2] == pytest.approx(3 * np.sin(3.1 * u) * np.cos(2.3 * v) + 2 * u, abs=0.02)  # seated


@needs_blender
def test_skill_asset_roundtrip_command(tmp_path):
    """The one-shot example in .agents/skills/sculpt-and-blender/SKILL.md."""
    out = tmp_path / "work/pine_edit"
    report = _cli_json(["blender", "roundtrip", "ponderosa_pine", "--out", str(out),
                        "--op", '{"op":"stroke","center":[0,0,5],"radius":2.5,"strength":0.9,"along":"normal"}',
                        "--render", str(out / "after.png"), "--json"])
    assert report["after"] == str(out / "after.png") and report["replaced_target"]
    assert json.loads((out / "edit.sierra_sculpt.json").read_text())["instances"][0]["preserve_structure"]
    assert _foliage(out / "after.png") > 0.02
    assert report["changed_fraction"] > 0.002


@needs_blender
def test_skill_tile_script_commands(tmp_path, tile):
    """The multi-step tile example in .agents/skills/sculpt-and-blender/SKILL.md."""
    script = tmp_path / "scripts/carve_monument.py"
    script.parent.mkdir()
    script.write_text(
        "for o in objects:\n"
        "    to_world, to_local = o.matrix_world, o.matrix_world.inverted()\n"
        "    for v in o.data.vertices:\n"
        "        p = to_world @ v.co\n"
        "        d = (p.x ** 2 + p.y ** 2) ** 0.5\n"
        "        if d < 6:\n"
        "            p.z -= 1.5 * (1 - d / 6)\n"
        "            v.co = to_local @ p\n")
    work = tmp_path / "work/monument"
    exported = _cli_json(["blender", "export", str(tile), "--out", str(work), "--crop", "-20,-20,20,20", "--json"])
    assert exported["editable"] == "Terrain"
    edited = _cli_json(["blender", "edit", str(work), "--script", str(script), "--json"])
    assert edited["collection"] == "Terrain" and edited["operations"][0]["op"] == "script"
    imported = _cli_json(["blender", "import", str(work), "--out", str(work / "edit.sierra_sculpt.json"), "--json"])
    assert imported["patch"]["max_lower_m"] == pytest.approx(-1.5, abs=0.2)
    assert imported["layer"] == str(work / "edit.sierra_sculpt.json")


@needs_blender
def test_scripts_and_ops_run_in_command_line_order(tmp_path):
    glb = tmp_path / "terrain.glb"
    native.sculpt("terrain:20:33", export=glb, terrain_only=True)
    script = tmp_path / "count.py"
    script.write_text("assert len(objects[0].data.vertices) > 33 * 33, 'subdivide must run first'\n")
    report = _cli_json(["blender", "edit", str(glb), "--op", '{"op":"subdivide"}', "--script", str(script),
                        "--export", str(tmp_path / "out.glb"), "--json"])
    assert [op["op"] for op in report["operations"]] == ["subdivide", "script"]


@needs_blender
def test_headless_ops_edit_a_glb_and_validate_specs(tmp_path):
    glb = tmp_path / "terrain.glb"
    native.sculpt("terrain:20:33", export=glb, terrain_only=True)
    report = bridge.headless_sculpt_op(glb, [{"op": "subdivide", "levels": 1}, {"op": "decimate", "ratio": 0.5},
                                             {"op": "uv_unwrap"}], export=tmp_path / "out.glb")
    assert report.objects == 1 and report.export.read_bytes()[:4] == b"glTF"
    with pytest.raises(ValueError):
        bridge.operation({"op": "melt"})
    with pytest.raises(ValueError):
        bridge.operation({"op": "smooth", "strength": 1})


# Viewer -----------------------------------------------------------------------

class Viewer:
    def __init__(self, paths, cache):
        self.server = make_server(paths, port=0, cache=cache)
        self.base = f"http://127.0.0.1:{self.server.server_port}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def get(self, path):
        try:
            with urllib.request.urlopen(self.base + path) as r:
                return r.status, r.headers.get("Content-Type"), r.read()
        except urllib.error.HTTPError as error:
            return error.code, error.headers.get("Content-Type"), error.read()

    def post(self, path, body, raw=None, origin=None):
        data = raw if raw is not None else json.dumps(body).encode()
        headers = {"Content-Type": "application/json", **({"Origin": origin} if origin else {})}
        request = urllib.request.Request(self.base + path, data, headers)
        try:
            with urllib.request.urlopen(request) as r:
                return r.status, json.load(r)
        except urllib.error.HTTPError as error:
            return error.code, json.load(error)

    def job(self, path, body):
        status, reply = self.post(path, body)
        assert status == 202, reply
        deadline = time.monotonic() + 300
        while time.monotonic() < deadline:
            state = json.loads(self.get(f"/api/jobs/{reply['job']}")[2])
            if state["state"] in ("done", "failed"):
                assert state["state"] == "done", state.get("error")
                return state
            time.sleep(0.1)
        raise TimeoutError(path)

    def fetch(self, url):
        status, _, body = self.get(url)
        assert status == 200
        return body


@pytest.fixture(scope="module")
def viewer(tmp_path_factory, tile, sequence, gallery):
    viewer = Viewer([sequence.out, gallery[0], tile], tmp_path_factory.mktemp("cache"))
    yield viewer
    viewer.server.shutdown()
    viewer.server.server_close()


def _item(viewer, kind, title):
    items = json.loads(viewer.get("/api/workspace")[2])["items"]
    return next(i for i in items if i["kind"] == kind and i["title"] == title)


def test_viewer_serves_the_app(viewer):
    status, kind, page = viewer.get("/")
    assert status == 200 and kind.startswith("text/html") and b"studio.js" in page
    for name, mime in (("studio.js", "text/javascript"), ("studio.css", "text/css")):
        status, kind, _ = viewer.get(f"/static/{name}")
        assert status == 200 and kind.startswith(mime)
    if node := shutil.which("node"):
        script = Path(__file__).parents[1] / "python/bigsky/studio/static/studio.js"
        subprocess.run([node, "--check", str(script)], check=True)


def test_viewer_lists_outputs_and_guards_paths(viewer, sequence):
    seq = _item(viewer, "sequence", sequence.out.name)
    assert [f["name"] for f in seq["frames"]] == ["frame_0", "frame_1"]
    assert seq["frames"][0]["telemetry"]["time_s"] == pytest.approx(sequence.frames[0].time_s)
    assert _item(viewer, "asset", "ponderosa_pine")
    assert _item(viewer, "tile", "rolling")
    beauty = seq["frames"][0]["channels"]["beauty"]
    assert viewer.fetch(beauty)[:4] == b"\x89PNG"
    key = beauty.split("/")[2]
    for path in (f"/files/{key}/../../etc/passwd", f"/files/{key}/%2e%2e/%2e%2e/etc/passwd",
                 "/files/nope/x.png", "/static/../server.py", "/api/nothing"):
        assert viewer.get(path)[0] == 404, path


def test_viewer_rejects_bad_requests(viewer):
    plant = _item(viewer, "asset", "ponderosa_pine")
    camera = {"position": [9, -11, 5], "look_at": [0, 0, 4]}
    assert viewer.post("/api/trace", {"item": "missing", "camera": camera})[0] == 404
    assert viewer.post("/api/trace", {"item": plant["id"], "camera": {"position": [1, 2]}})[0] == 400
    assert viewer.post("/api/trace", {"item": plant["id"], "camera": camera, "spp": 0})[0] == 400
    assert viewer.post("/api/trace", None, raw=b"[1, 2]")[0] == 400
    assert viewer.post("/api/trace", None, raw=b"{not json")[0] == 400
    huge = http.client.HTTPConnection("127.0.0.1", viewer.server.server_port)
    huge.putrequest("POST", "/api/trace")
    huge.putheader("Content-Length", str(2 << 20))
    huge.endheaders()
    assert huge.getresponse().status == 413
    huge.close()
    assert viewer.get("/api/jobs/999999")[0] == 404
    camera_body = {"item": plant["id"], "camera": camera}
    assert viewer.post("/api/trace", {**camera_body, "atmo_preset": "no_such_sky"})[0] == 400


def test_viewer_refuses_cross_origin_jobs(viewer):
    plant = _item(viewer, "asset", "ponderosa_pine")
    for origin in ("https://evil.example", "http://evil.example:8765", "null", "http://127.0.0.1.evil.example"):
        status, reply = viewer.post("/api/preview", {"item": plant["id"]}, origin=origin)
        assert status == 403 and "error" in reply, origin
    for origin in ("http://127.0.0.1:9999", "http://localhost", "http://[::1]:8765"):
        assert viewer.post("/api/preview", {"item": plant["id"]}, origin=origin)[0] == 202, origin


def test_viewer_previews_and_path_traces_an_asset(viewer):
    plant = _item(viewer, "asset", "ponderosa_pine")
    glb = viewer.job("/api/preview", {"item": plant["id"]})["outputs"]["glb"]
    assert viewer.fetch(glb)[:4] == b"glTF"
    traced = viewer.job("/api/trace", {"item": plant["id"], "width": 160, "height": 120, "spp": 4,
                                       "camera": {"position": [9, -11, 5], "look_at": [0, 0, 4]}})
    assert traced["data"]["tool"] == "sierra_render"
    assert set(traced["outputs"]) == {"beauty", "nir", "albedo", "normal", "depth", "semantic"}
    with Image.open(io.BytesIO(viewer.fetch(traced["outputs"]["beauty"]))) as image:
        assert image.size == (160, 120)


def test_viewer_path_traces_a_tile_with_sierra_sculpt(viewer):
    tile = _item(viewer, "tile", "rolling")
    assert viewer.job("/api/preview", {"item": tile["id"]})["data"]["kind"] == "tile"
    body = {"item": tile["id"], "width": 160, "height": 120, "spp": 4,
            "camera": {"position": [40, -50, 35], "look_at": [0, 0, 0]}}
    traced = viewer.job("/api/trace", body)
    assert traced["data"]["tool"] == "sierra_sculpt"
    smoky = viewer.job("/api/trace", {**body, "atmo_preset": "smoke"})
    images = [np.asarray(Image.open(io.BytesIO(viewer.fetch(t["outputs"]["beauty"]))).convert("RGB")).astype(int)
              for t in (traced, smoky)]
    assert np.abs(images[0] - images[1]).mean() > 2


def test_viewer_retraces_a_sequence_frame_with_sierra_sim(viewer, sequence):
    seq = _item(viewer, "sequence", sequence.out.name)
    body = {"item": seq["id"], "width": 160, "height": 96, "spp": 2,
            "camera": {"position": [9, -11, 5], "look_at": [0, 0, 4]}}
    assert viewer.post("/api/trace", body)[0] == 400
    assert viewer.post("/api/trace", {**body, "frame": "frame_9"})[0] == 400
    traced = viewer.job("/api/trace", {**body, "frame": "frame_1"})
    assert traced["data"]["tool"] == "sierra_sim"
    assert {"beauty", "thermal"} <= set(traced["outputs"])
    retraced = np.asarray(Image.open(io.BytesIO(viewer.fetch(traced["outputs"]["beauty"]))).convert("RGB"))
    original = _png(sequence.frames[1].images["beauty"])
    assert retraced.shape == original.shape and np.abs(retraced.astype(int) - original).mean() > 1


def _write_png(path, shade):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.full((8, 8, 3), shade, np.uint8)).save(path)


def test_viewer_pairs_before_with_after_variants(tmp_path):
    for name, shade in (("terrain_before", 10), ("terrain_after_sculpt_erode", 200), ("before", 30),
                        ("after", 90), ("pine_before", 40), ("pine_after", 120), ("pine_after_nir", 60),
                        ("lonely_before", 70)):
        _write_png(tmp_path / "renders" / f"{name}.png", shade)
    viewer = Viewer([tmp_path / "renders"], tmp_path / "cache")
    try:
        gallery = _item(viewer, "gallery", "renders")
        assert sorted(map(tuple, gallery["pairs"])) == [
            ("before", "after"), ("pine_before", "pine_after"), ("terrain_before", "terrain_after_sculpt_erode")]
    finally:
        viewer.server.shutdown()
        viewer.server.server_close()


def test_viewer_loads_sequences_from_either_writer(tmp_path, sequence):
    """sequence.json from native.simulate, or a hand-written one naming sierra_sim's own outputs."""
    for name, source in (("procedural", None), ("relative", "../pine.glb")):
        folder = tmp_path / "runs" / name
        folder.mkdir(parents=True)
        for f in sequence.out.iterdir():
            if f.name != "sequence.json":
                shutil.copy(f, folder / f.name)
        save_json(folder / "sequence.json", {"schema_version": 1, "source": source})
    native.sculpt("ponderosa_pine", export=tmp_path / "runs/pine.glb", curves=False)
    viewer = Viewer([tmp_path / "runs"], tmp_path / "cache")
    try:
        for name, spatial in (("procedural", False), ("relative", True)):
            seq = _item(viewer, "sequence", name)
            assert seq["spatial"] is spatial
            assert [f["name"] for f in seq["frames"]] == ["frame_0", "frame_1"]
            assert {"beauty", "thermal"} <= set(seq["frames"][1]["channels"])
            assert seq["frames"][1]["telemetry"]["time_s"] == pytest.approx(sequence.frames[1].time_s)
        relative = _item(viewer, "sequence", "relative")
        assert viewer.job("/api/preview", {"item": relative["id"]})["data"]["kind"] == "asset"
    finally:
        viewer.server.shutdown()
        viewer.server.server_close()


ORBITAL_FRAMES = {
    "pre_fire": {"orbital_rgb": "pre_fire_orbital_rgb.png", "orbital_cir": "pre_fire_orbital_cir.png",
                 "orbital_ndvi": "pre_fire_orbital_ndvi.png"},
    "active_fire": {"orbital_rgb": "active_fire_orbital_rgb.png", "orbital_thermal": "active_fire_orbital_thermal.png",
                    "oblique": "active_fire_oblique.png", "street": "active_fire_street.png"},
    "post_fire": {"orbital_rgb": "post_fire_orbital_rgb.png", "orbital_cir": "post_fire_orbital_cir.png",
                  "orbital_ndvi": "post_fire_orbital_ndvi.png"},
}


def _orbital_run(folder, scenario):
    """The files sierra_sim writes for a pre/active/post orbital run with field export."""
    for i, images in enumerate(ORBITAL_FRAMES.values()):
        for path in images.values():
            _write_png(folder / path, 40 + 60 * i)
    np.full((8, 8), 900, "<f4").tofile(folder / "active_fire_orbital_thermal.f32")
    (folder / "post_fire_fields").mkdir()
    save_json(folder / "post_fire_fields/event_summary.json", {"rows": 1, "cols": 1, "time_s": 900,
                                                               "bounds_xy": {"x_min": 0, "y_min": 0, "x_max": 1, "y_max": 1}})
    frames = [{"frame": name, "time_s": 450.0 * i} for i, name in enumerate(ORBITAL_FRAMES)]
    save_json(folder / "telemetry.json", {"scenario": scenario, "frames": frames})
    save_json(folder / "sequence.json", {"schema_version": 1, "source": None, "frames": [
        {"name": name, "time_s": 450.0 * i,
         "images": {**images, "fields": "post_fire_fields" if name == "post_fire" else None, "dataset": None}}
        for i, (name, images) in enumerate(ORBITAL_FRAMES.items())]})


def test_simulate_reads_orbital_frames_and_field_exports(tmp_path, monkeypatch):
    scenario = {"render": True, "view": "orbital", "frames": [{"name": n} for n in ORBITAL_FRAMES]}
    seen = []

    def fake(name, args, *, stdin=None, timeout=None):
        argv = [str(a) for a in args]
        seen.append(argv)
        out = Path(argv[argv.index("--out") + 1])
        _orbital_run(out, scenario)
        if "--export-fields" not in argv:
            return native.ToolRun(name, tuple(argv), "", 0.1)
        fields = Path(argv[argv.index("--export-fields") + 1])
        save_json(fields / "event_summary.json", {"rows": 1, "cols": 1, "time_s": 900,
                                                   "bounds_xy": {"x_min": 0, "y_min": 0, "x_max": 1, "y_max": 1}})
        return native.ToolRun(name, tuple(argv), "", 0.1)

    monkeypatch.setattr(native, "run", fake)
    report = native.simulate(scenario, tmp_path / "run", export_fields=tmp_path / "fields")
    assert seen[0][seen[0].index("--export-fields") + 1] == str(tmp_path / "fields")
    assert report.fields == tmp_path / "fields"
    assert [f.name for f in report.frames] == list(ORBITAL_FRAMES)
    active = report.frames[1]
    assert list(active.images) == ["orbital_rgb", "orbital_thermal", "oblique", "street"]
    assert report.frames[2].fields == tmp_path / "run/post_fire_fields" and report.frames[0].fields is None
    manifest = json.loads(report.sequence.read_text())
    assert manifest["fields"] == "../fields"
    assert manifest["frames"][2] == {"name": "post_fire", "time_s": 900.0, "images": ORBITAL_FRAMES["post_fire"],
                                     "fields": "post_fire_fields", "dataset": None}
    # Nothing rendered: no camera framing of the source, which would need sierra_sculpt.
    monkeypatch.setattr(native, "scene_bounds", lambda *a, **k: pytest.fail("framed an unrendered run"))
    native.simulate({**scenario, "render": False}, tmp_path / "quiet", "ponderosa_pine")


def test_viewer_scrubs_orbital_views_and_pairs_real_with_sim(tmp_path):
    run = tmp_path / "runs/orbital_fire"
    run.mkdir(parents=True)
    _orbital_run(run, {"view": "orbital", "frames": [{"name": n} for n in ORBITAL_FRAMES]})
    for name in ("reference_rgb", "sim_rgb", "abs_rgb", "boulder_orbital_rgb", "boulder_orbital_cir", "orbital_rgb",
                 "s2_pre_rgb", "s2_pre_cir", "s2_post_rgb", "naip_pre_rgb", "naip_post_rgb"):
        _write_png(tmp_path / "runs/compare" / f"{name}.png", 100)
    viewer = Viewer([tmp_path / "runs"], tmp_path / "cache")
    try:
        seq = _item(viewer, "sequence", "orbital_fire")
        frames = {f["name"]: f for f in seq["frames"]}
        assert list(frames) == list(ORBITAL_FRAMES)
        for name, images in ORBITAL_FRAMES.items():
            assert set(frames[name]["channels"]) == set(images)
        assert set(frames["active_fire"]["values"]) == {"orbital_thermal"}
        assert frames["post_fire"]["fields"] == str(run / "post_fire_fields")
        assert "fields" not in frames["pre_fire"]
        # The frames' images belong to the sequence, not to a gallery beside it.
        assert not any(i["kind"] == "gallery" and i["title"] == "orbital_fire"
                       for i in json.loads(viewer.get("/api/workspace")[2])["items"])
        gallery = _item(viewer, "gallery", "compare")
        shots = {shot["name"]: shot for shot in gallery["shots"]}
        assert set(shots["boulder"]["channels"]) == {"orbital_rgb", "orbital_cir"}
        assert set(shots["orbital"]["channels"]) == {"beauty"}
        assert set(shots["s2_pre"]["channels"]) == {"beauty", "cir"}
        assert sorted(map(tuple, gallery["pairs"])) == [
            ("naip_pre", "naip_post"), ("reference", "boulder"), ("reference", "orbital"), ("reference", "sim"),
            ("s2_pre", "s2_post")]
    finally:
        viewer.server.shutdown()
        viewer.server.server_close()


def test_retrace_of_an_orbital_frame_uses_a_perspective_camera():
    from bigsky.studio.server import _retrace_scenario

    scenario = {"view": "orbital", "dataset": True, "export_fields": True, "count": 3,
                "frames": [{"name": "pre", "advance": 0, "raw_reflectance": True},
                           {"name": "active", "advance": 60, "views": ["orbital", "oblique"], "flow": "f"},
                           {"name": "post", "advance": 60, "post_fire": True, "view": "orbital"}]}
    retrace = _retrace_scenario(scenario, "post", RenderSettings(160, 96, 2, Camera((1, 2, 3), (0, 0, 0), 40)))
    assert retrace["view"] == "perspective"
    assert not {"dataset", "export_fields", "count", "views"} & set(retrace)
    pre, active, post = retrace["frames"]
    assert pre == {"name": "pre", "advance": 0, "render": False}
    assert active == {"name": "active", "advance": 60, "render": False}
    assert post == {"name": "post", "advance": 60, "post_fire": True, "render": True, "eye": [1, 2, 3],
                    "target": [0, 0, 0], "vfov": 40}
    plain = _retrace_scenario({"count": 2}, "frame_1", RenderSettings(160, 96, 2, Camera((1, 2, 3), (0, 0, 0))))
    assert "view" not in plain


def _orbital_sim():
    """Track 1's sierra_sim build when it supports orbital views and field export."""
    for folder in ("build-orb-sim", "build"):
        binary = Path(__file__).parents[1] / folder / "sierra_sim"
        if binary.is_file():
            done = subprocess.run([binary, "--help"], capture_output=True, text=True)
            if "export-fields" in done.stdout and "orbital" in done.stdout:
                return binary
    return None


@pytest.mark.skipif(_orbital_sim() is None, reason="sierra_sim without orbital views and --export-fields")
def test_live_orbital_run_and_fire_evaluation(tmp_path, monkeypatch, tile):
    from bigsky.plugins.science import calibration as cal

    binary, find = _orbital_sim(), native.tool
    monkeypatch.setattr(native, "tool", lambda name: binary if name == "sierra_sim" else find(name))
    scenario = {"seed": 7, "surface_spacing": 2, "dt": 1, "air": False, "water": False, "structures": False,
                "wind_speed_mps": 8, "wind_dir_from_deg": 270, "fine_fuel_moisture": 0.06, "gsd": 1.0, "spp": 2,
                "frames": [{"name": "pre_fire", "advance": 0, "view": "orbital", "export_fields": "fields_pre",
                            "raw_reflectance": True},
                           {"name": "post_fire", "advance": 300, "view": "orbital", "post_fire": True,
                            "ignitions": [{"x": -20, "y": 0, "radius": 4}],
                            "raw_reflectance": True}]}
    report = native.simulate(scenario, tmp_path / "run", tile, export_fields=tmp_path / "fields")
    _, _, pre_grids = cal.read_fields(tmp_path / "run/fields_pre")
    assert not (pre_grids["fire_arrival_s"] >= 0).any()
    seq = json.loads(report.sequence.read_text(encoding="utf8"))
    assert seq["frames"][-1]["raw"]["orbital_rgb"] == "post_fire_orbital_rgb.f32"
    post = report.frames[-1]
    assert {"orbital_rgb", "orbital_cir", "orbital_ndvi"} <= set(post.images)
    _png(post.images["orbital_rgb"])
    summary, bounds, grids = cal.read_fields(report.fields)
    assert bounds == (-32, -32, 32, 32) and grids["burn_severity"].shape == (summary["rows"], summary["cols"])
    burned = grids["fire_arrival_s"] >= 0
    assert burned.any() and not burned.all()
    truth = np.zeros((16, 16), bool)
    truth[:, :8] = True
    scores = cal.evaluate_sierra_sim(tile, scenario, truth, np.where(truth, 0.5, 0.0))
    assert 0 <= scores["iou"] <= 1 and scores["truth_pixels"] == [16, 16]


def test_viewer_hides_bridge_edited_intermediates(tmp_path):
    bridge_dir = tmp_path / "bridge_run"
    edited_dir = bridge_dir / "edited"
    edited_dir.mkdir(parents=True)
    (bridge_dir / "bridge_manifest.json").write_text(json.dumps({
        "schema_version": 1, "source": "terrain:20:9", "blend": "scene.blend",
        "blender": "5.2.3", "camera": {}, "sun": {}, "layers": [],
    }), encoding="utf8")
    (edited_dir / "target.glb").write_bytes(b"glTF")
    (edited_dir / "terrain.sierra_sculpt.json").write_text('{"schema_version": 1}', encoding="utf8")
    viewer = Viewer([tmp_path], tmp_path / "cache")
    try:
        items = json.loads(viewer.get("/api/workspace")[2])["items"]
        assert any(i["kind"] == "bridge" and i["title"] == "bridge_run" for i in items)
        assert not any("edited/" in i.get("path", "") for i in items)
    finally:
        viewer.server.shutdown()
        viewer.server.server_close()


# CLI --------------------------------------------------------------------------

@pytest.mark.parametrize("command", [["sculpt"], ["simulate"], ["inspect"], ["blender", "export"],
                                     ["blender", "edit"], ["blender", "import"], ["blender", "roundtrip"],
                                     ["view"], ["studio"]])
def test_cli_help(command):
    with redirect_stdout(io.StringIO()) as out, pytest.raises(SystemExit) as done:
        main([*command, "--help"])
    assert done.value.code == 0 and "usage: sierra" in out.getvalue()


@pytest.mark.parametrize("argv", [
    ["blender", "roundtrip", "ponderosa_pine", "--json"],
    ["blender", "edit", "work/none", "--json"],
    ["sculpt", "no_such_asset", "--json"],
    ["view", "--json"],
    ["simulate", "-", "--json"],
])
def test_cli_reports_argument_errors_as_json(argv):
    assert _cli_error(argv)


def test_cli_reports_runtime_errors_as_json(tmp_path):
    message = _cli_error(["sculpt", "terrain:20:9", "--layer", str(tmp_path / "missing.json"), "--json"])
    assert "Cannot read sculpt layer" in message


def test_cli_simulate_replays_layers(tmp_path, tile):
    layer = tmp_path / "mound.sierra_sculpt.json"
    save_json(layer, {"version": 1, "terrain": [{"op": "Raise", "center": [0, 0], "radius": 10, "strength": 6}]})
    scenario = tmp_path / "scenario.json"
    save_json(scenario, {"count": 1, "width": 96, "height": 64, "spp": 1, "eye": [40, -50, 35],
                         "target": [0, 0, 0]})
    common = ["simulate", str(scenario), "--source", str(tile), "--json"]
    plain = _cli_json([*common, "--out", str(tmp_path / "plain")])
    raised = _cli_json([*common, "--out", str(tmp_path / "raised"), "--layer", str(layer)])
    a, b = (_png(r["frames"][0]["images"]["beauty"]).astype(int) for r in (plain, raised))
    assert np.abs(a - b).mean() > 1
    assert json.loads((tmp_path / "raised/sequence.json").read_text())["layers"] == [str(layer.resolve())]


def test_cli_sculpt_prints_a_json_report(tmp_path):
    png = tmp_path / "terrain.png"
    with redirect_stdout(io.StringIO()) as out:
        main(["sculpt", "terrain:30:49", "--render", str(png), "--width", "96", "--height", "64",
              "--spp", "2", "--json"])
    report = json.loads(out.getvalue())
    assert report["terrain_rows"] == 49 and report["render"] == str(png)
    assert Image.open(png).size == (96, 64)
