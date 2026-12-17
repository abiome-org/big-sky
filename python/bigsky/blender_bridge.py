"""Headless round trips between Big Sky scenes and Blender.

``export_to_blender`` writes GLBs with sierra_sculpt and assembles a .blend a
person or agent can open and sculpt. ``headless_sculpt_op`` edits that scene
with typed Blender operations. ``import_from_blender`` turns the edits into a
sparse ``.sierra_sculpt.json`` layer that sierra_sculpt replays on the
original source:

* Terrain edits become height patches on the source DEM grid. Tiles use
  sierra_sculpt's own terrain capture; terrain patches are sampled in Blender.
* An edited hero asset becomes a ``Replace`` of instance 1 with the edited GLB.
  Exported without strands, the ``Replace`` preserves structure: the asset
  keeps its curves (needles, grass), instancing, skeletons and cutouts, and
  only its meshes come from the edit.
* New objects in a tile's or terrain's ``SculptTarget`` become ``Add`` edits,
  seated on the sculpted ground.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
import time
from dataclasses import asdict, dataclass, field, fields, replace
from pathlib import Path

import numpy as np

from . import native
from .native import Bounds, Camera, NativeError, RenderSettings, Source
from .project import load_json, save_json

WORKER = Path(__file__).with_name("blender_worker.py")
MANIFEST = "bridge_manifest.json"
TERRAIN, TARGET, CONTEXT = "Terrain", "SculptTarget", "Context"
# Instance IDs for Blender placements, clear of tile IDs and sierra_sim's bodies.
PLACEMENT_IDS = 0x40000000


# Operations ------------------------------------------------------------------

@dataclass(frozen=True)
class Subdivide:
    levels: int = 1
    simple: bool = False


@dataclass(frozen=True)
class Displace:
    """Procedural cloud-noise displacement in world space."""

    strength: float = 0.5
    scale: float = 1.0
    along: str = "normal"


@dataclass(frozen=True)
class Smooth:
    factor: float = 0.5
    iterations: int = 5


@dataclass(frozen=True)
class Decimate:
    ratio: float = 0.5


@dataclass(frozen=True)
class UVUnwrap:
    angle_limit_deg: float = 66.0


@dataclass(frozen=True)
class Stroke:
    """A sculpt brush dab with Big Sky's falloff. ``center`` is X,Y for a vertical
    column or X,Y,Z for a sphere; ``strength`` is metres along ``along``."""

    center: tuple[float, ...] = (0.0, 0.0)
    radius: float = 1.0
    strength: float = 1.0
    hardness: float = 0.0
    along: str = "z"


@dataclass(frozen=True)
class Script:
    """Run a bpy script with ``objects`` bound to the edited meshes."""

    path: str


OPERATIONS = {"subdivide": Subdivide, "displace": Displace, "smooth": Smooth, "decimate": Decimate,
              "uv_unwrap": UVUnwrap, "stroke": Stroke, "script": Script}
Operation = Subdivide | Displace | Smooth | Decimate | UVUnwrap | Stroke | Script


def operation(spec: dict | Operation) -> Operation:
    """An operation from JSON such as ``{"op": "stroke", "center": [0, 0], "radius": 8}``."""
    if not isinstance(spec, dict):
        return spec
    spec = dict(spec)
    kind = spec.pop("op", None)
    if kind not in OPERATIONS:
        raise ValueError(f"Unknown Blender operation {kind!r}. Choose from {', '.join(OPERATIONS)}")
    allowed = {f.name for f in fields(OPERATIONS[kind])}
    if unknown := set(spec) - allowed:
        raise ValueError(f"{kind} accepts {', '.join(sorted(allowed))}, not {', '.join(sorted(unknown))}")
    op = OPERATIONS[kind](**spec)
    if getattr(op, "along", "z") not in ("z", "normal"):
        raise ValueError("along must be z or normal")
    if isinstance(op, Stroke) and (len(op.center) not in (2, 3) or op.radius <= 0 or not 0 <= op.hardness <= 1):
        raise ValueError("A stroke needs a 2D or 3D center, a positive radius and hardness in [0, 1]")
    return op


def _op_job(op: Operation) -> dict:
    name = next(k for k, v in OPERATIONS.items() if isinstance(op, v))
    spec = {"op": name, **asdict(op)}
    if isinstance(op, Script):
        spec["path"] = str(Path(op.path).resolve())
    return spec


# Blender ---------------------------------------------------------------------

def blender() -> Path:
    """The Blender executable: SIERRA_BLENDER, then PATH, then ~/.local/bin."""
    for candidate in (os.environ.get("SIERRA_BLENDER"), shutil.which("blender"),
                      Path.home() / ".local/bin/blender"):
        if candidate and Path(candidate).is_file() and os.access(candidate, os.X_OK):
            return Path(candidate)
    raise NativeError("Cannot find Blender 4.2+ (tested with 5.2). Put blender on PATH or set SIERRA_BLENDER.")


def _worker(job: dict, *, blend: Path | None = None, timeout: float | None = None) -> dict:
    with tempfile.TemporaryDirectory(prefix="sierra-blender-") as folder:
        job_path, result = Path(folder) / "job.json", Path(folder) / "result.json"
        job_path.write_text(json.dumps({**job, "result": str(result)}), encoding="utf8")
        argv = [str(blender()), "-b", "--factory-startup", "--python-exit-code", "1",
                *([str(blend)] if blend else []), "--python", str(WORKER), "--", str(job_path)]
        try:
            done = subprocess.run(argv, capture_output=True, text=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            raise NativeError(f"Blender did not finish within {timeout:g} s") from None
        if done.returncode or not result.is_file():
            log = (done.stdout + done.stderr).splitlines()
            start = next((i for i, line in enumerate(log) if line.startswith("Traceback")), max(0, len(log) - 12))
            raise NativeError("Blender: " + "\n".join(log[start:start + 40]).strip())
        return json.loads(result.read_text(encoding="utf8"))


# Manifest --------------------------------------------------------------------

@dataclass
class BridgeManifest:
    """``bridge_manifest.json``: what was exported, so edits map back to the source.
    File names are relative to the bridge folder. ``curves`` records whether the
    asset's strand geometry went to Blender as meshes."""

    source: str
    blend: str
    blender: str
    camera: dict
    sun: dict
    layers: list[str] = field(default_factory=list)
    seed: int | None = None
    params: dict = field(default_factory=dict)
    crop: list[float] | None = None
    terrain: dict | None = None
    target: dict | None = None
    context: dict | None = None
    bounds: dict = field(default_factory=dict)
    curves: bool = False
    schema_version: int = 1

    @classmethod
    def load(cls, folder: Path) -> BridgeManifest:
        data = load_json(Path(folder) / MANIFEST)
        if data.get("schema_version") != 1:
            raise ValueError(f"Unsupported bridge manifest in {folder}")
        return cls(**data)

    def save(self, folder: Path):
        save_json(Path(folder) / MANIFEST, asdict(self))

    @property
    def editable(self) -> str:
        return TERRAIN if self.terrain else TARGET


@dataclass
class BridgeExport:
    folder: Path
    blend: Path
    manifest: Path
    editable: str
    files: dict[str, Path]
    bounds: Bounds
    seconds: float


def _bounds(pair) -> Bounds:
    return Bounds(tuple(pair[0]), tuple(pair[1]))


def export_to_blender(
    source: Source | str,
    out_dir: Path,
    *,
    layers=(),
    crop: tuple[float, float, float, float] | None = None,
    seed: int | None = None,
    params: dict | None = None,
    curves: bool = False,
    sun_elevation: float = 35.0,
    sun_azimuth: float = 135.0,
    resolution: tuple[int, int] = (1600, 900),
) -> BridgeExport:
    """Write ``scene.blend`` with Terrain, SculptTarget and Context collections.

    Tiles and terrain patches put the DEM surface in Terrain; tile placements
    inside the crop go to Context as reference. An asset goes to SculptTarget.
    Strand geometry (needles, grass, fibres) tessellates to tens of millions of
    triangles, so an asset's strands are left out unless ``curves`` is set. The
    edit then replaces only the asset's meshes and keeps its strands.
    """
    start = time.perf_counter()
    source = Source.parse(source)
    out = Path(out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    layers = [str(Path(p).resolve()) for p in layers]
    common = dict(layers=layers, seed=seed, params=params, crop=crop)
    imports, files = [], {}
    if source.kind == "asset":
        files["target"] = out / "target.glb"
        native.sculpt(source, export=files["target"], ground=False, curves=curves, **common)
        imports.append({"file": str(files["target"]), "collection": TARGET})
    else:
        files["terrain"] = out / "terrain.glb"
        report = native.sculpt(source, export=files["terrain"], terrain_only=True, **common)
        imports.append({"file": str(files["terrain"]), "collection": TERRAIN})
        if report.placed_assets:
            files["context"] = out / "context.glb"
            native.sculpt(source, export=files["context"], ground=False, curves=False, **common)
            imports.append({"file": str(files["context"]), "collection": CONTEXT})
    editable = TARGET if source.kind == "asset" else TERRAIN
    probe = native.sculpt(files.get("target") or files["terrain"])
    w, h = resolution
    camera = Camera.orbit(probe.bounds, 210, 28, aspect=w / h)
    sun = {"elevation_deg": sun_elevation, "azimuth_deg": sun_azimuth}
    blend = out / "scene.blend"
    built = _worker({"action": "build", "imports": imports, "blend": str(blend),
                     "sun": sun, "camera": native.jsonable(camera), "resolution": [w, h]})
    grid = None
    if source.kind == "terrain":
        half = source.span_m / 2
        grid = {"rows": source.resolution, "cols": source.resolution, "min_xy": [-half, -half],
                "max_xy": [half, half]}
    manifest = BridgeManifest(
        source=str(source), blend=blend.name, blender=built["blender"], camera=native.jsonable(camera),
        sun=sun, layers=layers, seed=seed, params=dict(params or {}), crop=list(crop) if crop else None,
        terrain={"file": "terrain.glb", "fingerprint": built["fingerprints"][TERRAIN], "grid": grid}
        if "terrain" in files else None,
        target={"file": "target.glb", "fingerprint": built["fingerprints"][TARGET]}
        if "target" in files else None,
        context={"file": "context.glb"} if "context" in files else None,
        bounds=built["bounds"], curves=curves,
    )
    manifest.save(out)
    return BridgeExport(out, blend, out / MANIFEST, editable, files, probe.bounds, time.perf_counter() - start)


@dataclass
class OperationReport:
    edited: Path
    collection: str
    operations: list[dict]
    objects: int
    bounds: Bounds | None
    export: Path | None
    seconds: float


def headless_sculpt_op(
    target: Path,
    operations,
    *,
    collection: str | None = None,
    export: Path | None = None,
    timeout: float | None = None,
) -> OperationReport:
    """Apply operations in order to every mesh in a collection, headless.

    ``target`` is a bridge folder, a .blend (saved in place) or a .glb/.gltf
    (written to ``export``). The bridge's editable collection is the default.
    """
    start = time.perf_counter()
    target = Path(target).resolve()
    ops = [operation(op) for op in operations]
    blend, job = None, {"action": "operate", "ops": [_op_job(op) for op in ops]}
    if target.is_dir():
        manifest = BridgeManifest.load(target)
        blend, collection = target / manifest.blend, collection or manifest.editable
    elif target.suffix == ".blend":
        blend = target
    elif target.suffix in (".glb", ".gltf"):
        if not export:
            raise ValueError("Editing a glTF file needs an export path")
        collection = collection or TARGET
        job["glb"] = str(target)
    else:
        raise ValueError(f"Expected a bridge folder, .blend or .glb, got {target}")
    if collection not in (None, TERRAIN, TARGET):
        raise ValueError(f"Edit the {TERRAIN} or {TARGET} collection, not {collection}")
    job.update(collection=collection, export=str(Path(export).resolve()) if export else None)
    done = _worker(job, blend=blend, timeout=timeout)
    return OperationReport(target, done["collection"], job["ops"], done["objects"],
                           _bounds(done["bounds"]) if done["bounds"] else None,
                           Path(job["export"]) if export else None, time.perf_counter() - start)


# Import ----------------------------------------------------------------------

@dataclass
class ImportReport:
    layer: Path
    patch: dict | None
    replaced_target: bool
    placements: list[dict]
    seconds: float

    @property
    def edits(self) -> int:
        return bool(self.patch) + self.replaced_target + len(self.placements)


def _height_patch(delta: np.ndarray, tolerance: float) -> dict | None:
    """The sparse window of changed DEM samples, as sierra_sculpt's capture writes it."""
    changed = np.isfinite(delta) & (np.abs(delta) > tolerance)
    if not changed.any():
        return None
    rows, cols = np.nonzero(changed)
    r0, r1, c0, c1 = rows.min(), rows.max() + 1, cols.min(), cols.max() + 1
    mask = changed[r0:r1, c0:c1]
    heights = np.where(mask, np.nan_to_num(delta[r0:r1, c0:c1]), 0)
    return {"row": int(r0), "col": int(c0), "rows": int(r1 - r0), "cols": int(c1 - c0),
            "heights": [round(float(h), 5) for h in heights.ravel()],
            "mask": [float(m) for m in mask.ravel()]}


def _replace_target(glb: str, manifest: BridgeManifest) -> dict:
    """The ``Replace`` of the hero asset with an exported or edited GLB."""
    edit = {"op": "Replace", "id": 1, "source": glb, "seat": False, "grade": False}
    if not manifest.curves:
        # The GLB holds meshes only; keep the asset's strands, instancing and skeletons.
        edit["preserve_structure"] = True
    return edit


def _next_instance_id(layers) -> int:
    used = [e["id"] for path in layers for e in load_json(Path(path)).get("instances", []) if e.get("op") == "Add"]
    return max([PLACEMENT_IDS - 1, *used]) + 1


def import_from_blender(
    folder: Path,
    out_layer: Path,
    *,
    edited: Path | None = None,
    tolerance_m: float = 0.0005,
    timeout: float | None = None,
) -> ImportReport:
    """Diff the edited scene against its export and write a sculpt layer.

    ``edited`` defaults to the bridge's own .blend. A .glb exported from
    Blender is read as the edited Terrain, or as the SculptTarget for assets.
    The layer is replayed with sierra_sculpt before returning, so a returned
    layer always loads and applies on the source.
    """
    start = time.perf_counter()
    folder = Path(folder).resolve()
    manifest = BridgeManifest.load(folder)
    out_layer = Path(out_layer).resolve()
    out_layer.parent.mkdir(parents=True, exist_ok=True)
    edited = Path(edited).resolve() if edited else folder / manifest.blend
    work = folder / "edited"
    if work.exists():
        shutil.rmtree(work)
    work.mkdir()
    job: dict = {"action": "extract"}
    blend = None
    if edited.suffix == ".blend":
        blend = edited
    elif edited.suffix in (".glb", ".gltf"):
        job.update(glb=str(edited), glb_collection=manifest.editable)
    else:
        raise ValueError(f"Expected an edited .blend or .glb, got {edited}")
    if manifest.terrain:
        job["terrain"] = {**manifest.terrain, "baseline": str(folder / manifest.terrain["file"]),
                          "delta": str(work / "terrain_delta.npy"), "export": str(work / "terrain.glb")}
        job["placements"] = {"dir": str(work)}
    if manifest.target:
        job["target"] = {**manifest.target, "export": str(work / "target.glb")}
    done = _worker(job, blend=blend, timeout=timeout)
    source = Source.parse(manifest.source)
    layer = {"version": 1, "seed": manifest.seed if manifest.seed is not None else 42}
    patch = None
    terrain = done.get("terrain", {})
    if "delta" in terrain:
        patch = _height_patch(np.load(terrain["delta"]), tolerance_m)
    elif "export" in terrain:
        captured = work / "terrain_capture.sierra_sculpt.json"
        native.sculpt(source, layers=manifest.layers, seed=manifest.seed, params=manifest.params,
                      capture_terrain=Path(terrain["export"]), save_layer=captured)
        patches = load_json(captured).get("patches", [])
        patch = patches[0] if patches else None
    if patch:
        layer["patches"] = [patch]
    instances = []
    replaced = done.get("target", {}).get("changed", False)
    if replaced:
        glb = os.path.relpath(done["target"]["export"], out_layer.parent)
        instances.append(_replace_target(glb, manifest))
    placements = done.get("placements", [])
    next_id = _next_instance_id(manifest.layers)
    for i, placed in enumerate(placements):
        placed["id"] = next_id + i
        x, y, _ = placed["location"]
        instances.append({"op": "Add", "id": placed["id"], "source": os.path.relpath(placed["file"], out_layer.parent),
                          "position": [x, y, 0.0]})
    if instances:
        layer["instances"] = instances
    save_json(out_layer, layer)
    native.sculpt(source, layers=[*manifest.layers, out_layer], seed=manifest.seed, params=manifest.params)
    summary = None
    if patch:
        heights = np.asarray(patch["heights"])
        summary = {k: patch[k] for k in ("row", "col", "rows", "cols")}
        summary.update(changed_samples=int(sum(patch["mask"])), max_raise_m=float(heights.max()),
                       max_lower_m=float(heights.min()))
    return ImportReport(out_layer, summary, replaced, placements, time.perf_counter() - start)


# One-shot round trip ---------------------------------------------------------

@dataclass
class RoundTripReport:
    folder: Path
    blend: Path
    layer: Path
    before: Path
    after: Path
    nir: Path | None
    edits: int
    mean_abs_diff: float
    changed_fraction: float
    patch: dict | None
    replaced_target: bool
    placements: list[dict]
    seconds: float


def image_difference(a: Path, b: Path, threshold: int = 8) -> tuple[float, float]:
    """Mean absolute 8-bit difference and the fraction of pixels that changed visibly."""
    from PIL import Image

    with Image.open(a) as x, Image.open(b) as y:
        diff = np.abs(np.asarray(x.convert("RGB"), np.int16) - np.asarray(y.convert("RGB"), np.int16))
    return float(diff.mean()), float((diff.max(axis=2) > threshold).mean())


def roundtrip(
    source: Source | str,
    out_dir: Path,
    operations,
    *,
    layers=(),
    crop: tuple[float, float, float, float] | None = None,
    seed: int | None = None,
    params: dict | None = None,
    curves: bool = False,
    settings: RenderSettings = RenderSettings(),
    render: Path | None = None,
    nir: Path | None = None,
    atmo_preset: str | None = None,
    cloud_args=(),
    timeout: float | None = None,
) -> RoundTripReport:
    """Export, edit headless, import, then path-trace before and after from one camera.

    The edited view goes to ``render`` (default ``out_dir/after.png``) and the
    unedited one to ``out_dir/before.png``; ``nir`` adds an 850 nm view of the
    edit. ``atmo_preset`` and ``cloud_args`` set the sky as in ``native.sculpt``.
    """
    start = time.perf_counter()
    out = Path(out_dir).resolve()
    before, after = out / "before.png", Path(render).resolve() if render else out / "after.png"
    nir = Path(nir).resolve() if nir else None
    exported = export_to_blender(source, out, layers=layers, crop=crop, seed=seed, params=params, curves=curves)
    headless_sculpt_op(out, operations, timeout=timeout)
    layer = out / "edit.sierra_sculpt.json"
    imported = import_from_blender(out, layer, timeout=timeout)
    manifest = BridgeManifest.load(out)
    base = list(manifest.layers)
    if manifest.target:
        # Render both sides through the same imported-mesh path so only the edit differs.
        baseline = out / "baseline.sierra_sculpt.json"
        save_json(baseline, {"version": 1, "instances": [_replace_target("target.glb", manifest)]})
        base.append(str(baseline))
    # Look down more steeply on terrain so canopy does not hide ground edits.
    elevation = 28 if manifest.target else 45
    camera = settings.camera or Camera.orbit(exported.bounds, 210, elevation, aspect=settings.width / settings.height)
    view = replace(settings, camera=camera)
    common = dict(seed=seed, params=params, settings=view, atmo_preset=atmo_preset, cloud_args=cloud_args)
    for path in (after, nir):
        if path:
            path.parent.mkdir(parents=True, exist_ok=True)
    native.sculpt(manifest.source, layers=base, render=before, **common)
    native.sculpt(manifest.source, layers=[*base, layer], render=after, nir=nir, **common)
    mean, fraction = image_difference(before, after)
    return RoundTripReport(out, exported.blend, layer, before, after, nir, imported.edits, mean, fraction,
                           imported.patch, imported.replaced_target, imported.placements,
                           time.perf_counter() - start)
