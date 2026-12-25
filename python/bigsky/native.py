"""Typed runs of Big Sky's native tools.

Agents author scenes through these functions instead of assembling command
lines. Each call returns a report parsed from the tool's own output, and
``jsonable`` turns any report into plain JSON for ``--json`` CLI output.
"""

from __future__ import annotations

import contextlib
import dataclasses
import json
import math
import os
import re
import shutil
import subprocess
import tempfile
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

from .project import _bins, _source_roots, find_binary, find_knowledge, save_json

TOOLS = ("sierra_sim", "sierra_render", "sierra_tile", "sierra_sat", "sierra_sculpt")
MESH_SUFFIXES = (".glb", ".gltf", ".obj", ".ply")
Vec3 = tuple[float, float, float]


class NativeError(RuntimeError):
    """A native tool is missing, rejected its input or failed."""


def jsonable(value):
    """Plain JSON data for dataclass reports, paths and tuples."""
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {f.name: jsonable(getattr(value, f.name)) for f in dataclasses.fields(value)}
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def tool(name: str) -> Path:
    """Path of a native executable from SIERRA_PREFIX, PATH or a source build."""
    if name not in TOOLS:
        raise ValueError(f"Unknown native tool {name}")
    try:
        return find_binary(name)
    except FileNotFoundError:
        hint = "Set SIERRA_PREFIX to an installed Big Sky SDK or add its bin directory to PATH."
        for root in _source_roots():
            build = root / "build"
            hint = f"Build the SDK with: cmake -S {root} -B {build} -G Ninja && cmake --build {build}"
            break
        raise NativeError(f"Cannot find {name}. {hint}") from None


def plugin_dirs() -> list[Path]:
    """Folders holding compiled asset plugins, in discovery order."""
    found = []
    for folder in _bins():
        for candidate in (folder / "assets", folder.parent / "lib/sierra/assets"):
            resolved = candidate.resolve()
            if resolved not in found and resolved.is_dir() and any(resolved.glob("*.so")):
                found.append(resolved)
    return found


def plugins() -> dict[str, Path]:
    """Compiled asset plugins by name. Earlier folders win."""
    found: dict[str, Path] = {}
    for folder in plugin_dirs():
        for library in sorted(folder.glob("*.so")):
            found.setdefault(library.stem, library)
    return found


@dataclass(frozen=True)
class ToolRun:
    tool: str
    argv: tuple[str, ...]
    stdout: str
    seconds: float


def _environment() -> dict[str, str]:
    env = os.environ.copy()
    # The tools otherwise read ./knowledge, so results would depend on the caller's folder.
    if not env.get("SIERRA_KNOWLEDGE_DIR") and (knowledge := find_knowledge()):
        env["SIERRA_KNOWLEDGE_DIR"] = str(knowledge)
    return env


def _failure(name: str, stderr: str, status: int) -> NativeError:
    lines = [line for line in stderr.splitlines() if line.strip()]
    return NativeError("\n".join(lines[-12:]) or f"{name} exited with status {status}")


def run(name: str, args, *, stdin: str | None = None, timeout: float | None = None) -> ToolRun:
    """Run a native tool. Failures raise NativeError with the tool's own message."""
    argv = (str(tool(name)), *map(str, args))
    env = _environment()
    start = time.perf_counter()
    try:
        done = subprocess.run(argv, input=stdin, capture_output=True, text=True, timeout=timeout, env=env)
    except subprocess.TimeoutExpired:
        raise NativeError(f"{name} did not finish within {timeout:g} s") from None
    if done.returncode:
        raise _failure(name, done.stderr, done.returncode)
    return ToolRun(name, argv, done.stdout, time.perf_counter() - start)


class SimBatch:
    """Several sierra_sim runs in one process, which compiles a tile once for consecutive runs on it.

    Use it in a ``with`` block and pass it to ``simulate``. The process keeps the compiled tile in memory
    until the block ends. A run that crashes or exceeds its timeout ends the process early, and the next
    run starts another.
    """

    def __enter__(self) -> SimBatch:
        self._process = None
        self._stderr = tempfile.TemporaryFile(buffering=0)
        return self

    def __exit__(self, *_):
        self._stop()
        self._stderr.close()

    def _stop(self) -> int | None:
        process, self._process = self._process, None
        if process is None:
            return None
        process.kill()
        process.communicate()
        return process.returncode

    def run(self, args, *, timeout: float | None = None) -> ToolRun:
        """What ``run("sierra_sim", args, timeout=timeout)`` does, in the shared process."""
        argv = (str(tool("sierra_sim")), *map(str, args))
        start = time.perf_counter()
        # The process shares the offset of this file, so rewinding it empties the log for the new run.
        self._stderr.seek(0)
        self._stderr.truncate()
        if self._process is None:
            self._process = subprocess.Popen([argv[0], "--batch"], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                             stderr=self._stderr, text=True, env=_environment())
        process, output, status = self._process, [], None
        timer = threading.Timer(timeout, process.kill)
        if timeout is not None:
            timer.start()
        try:
            with contextlib.suppress(BrokenPipeError):  # Reading finds that the process has ended.
                process.stdin.write(json.dumps(argv[1:]) + "\n")
                process.stdin.flush()
            for line in process.stdout:
                if line.startswith("\0"):
                    status = int(line[1:])
                    break
                output.append(line)
        finally:
            timer.cancel()
            if status is None:
                status = self._stop()
        seconds = time.perf_counter() - start
        if timeout is not None and seconds >= timeout:
            self._stop()
            raise NativeError(f"sierra_sim did not finish within {timeout:g} s")
        if status:
            self._stderr.seek(0)
            raise _failure("sierra_sim", self._stderr.read().decode(errors="replace"), status)
        return ToolRun("sierra_sim", argv, "".join(output), seconds)


@dataclass(frozen=True)
class Source:
    """The scene a native tool builds: an asset, a Real2Sim tile or a terrain patch.

    Text forms accepted by ``parse``: a plugin name such as ``ponderosa_pine``,
    a ``.so``/``.glb``/``.gltf``/``.obj``/``.ply`` path, a tile ``.json`` path,
    or ``terrain:SPAN_M[:RESOLUTION]`` for a square north-up terrain.
    """

    kind: str
    path: Path | None = None
    span_m: float = 0.0
    resolution: int = 257

    @classmethod
    def parse(cls, value: str | Path | Source) -> Source:
        if isinstance(value, Source):
            return value
        text = str(value)
        if text.startswith("terrain:"):
            span, _, resolution = text.removeprefix("terrain:").partition(":")
            try:
                source = cls("terrain", span_m=float(span), resolution=int(resolution or 257))
            except ValueError:
                raise ValueError(f"Expected terrain:SPAN_M[:RESOLUTION], got {text}") from None
            if not (source.span_m > 0 and 2 <= source.resolution <= 8192):
                raise ValueError("Terrain span must be positive and resolution within 2..8192")
            return source
        path = Path(text).expanduser()
        if path.suffix == ".json" and path.is_file():
            return cls("tile", path.resolve())
        if path.suffix in (".so", *MESH_SUFFIXES) and path.is_file():
            return cls("asset", path.resolve())
        if not path.suffix and (library := plugins().get(text)):
            return cls("asset", library)
        names = ", ".join(sorted(plugins())) or "none built"
        raise ValueError(
            f"No source {text}. Use an asset plugin ({names}), a .so/.glb/.gltf/.obj/.ply "
            "file, a tile .json, or terrain:SPAN_M[:RESOLUTION]"
        )

    @property
    def name(self) -> str:
        return self.path.stem if self.path else f"terrain_{self.span_m:g}m"

    @property
    def is_plugin(self) -> bool:
        return self.kind == "asset" and self.path.suffix == ".so"

    def sculpt_args(self) -> list[str]:
        if self.kind == "terrain":
            return ["--terrain", f"{self.span_m:g}", "--resolution", str(self.resolution)]
        return ["--tile" if self.kind == "tile" else "--asset", str(self.path)]

    def __str__(self) -> str:
        if self.kind == "terrain":
            return f"terrain:{self.span_m:g}:{self.resolution}"
        return str(self.path)


@dataclass(frozen=True)
class Bounds:
    min: Vec3
    max: Vec3

    @property
    def center(self) -> Vec3:
        return tuple((a + b) / 2 for a, b in zip(self.min, self.max))

    @property
    def diagonal(self) -> float:
        return math.dist(self.min, self.max)


@dataclass(frozen=True)
class Camera:
    """A pinhole camera in scene metres, Z up. ``vfov_deg`` is vertical."""

    position: Vec3
    look_at: Vec3
    vfov_deg: float = 38.0

    @classmethod
    def orbit(cls, bounds: Bounds, azimuth_deg: float, elevation_deg: float,
              vfov_deg: float = 38.0, aspect: float = 4 / 3, margin: float = 1.08) -> Camera:
        """Fit the box in frame, seen from a compass azimuth (0 = north, 90 = east)."""
        azimuth, elevation = math.radians(azimuth_deg), math.radians(min(elevation_deg, 89.0))
        eye = (math.sin(azimuth) * math.cos(elevation), math.cos(azimuth) * math.cos(elevation),
               math.sin(elevation))
        right = _normalize((eye[1], -eye[0], 0.0))
        up = (eye[1] * right[2] - eye[2] * right[1], eye[2] * right[0] - eye[0] * right[2],
              eye[0] * right[1] - eye[1] * right[0])
        tan_y = math.tan(math.radians(vfov_deg) / 2)
        tan_x = tan_y * aspect
        center = bounds.center
        distance = 0.0
        # The corner fit sierra_render uses for its automatic views.
        for i in range(8):
            corner = [bounds.max[k] if i >> k & 1 else bounds.min[k] for k in range(3)]
            offset = [c - m for c, m in zip(corner, center)]
            fit = max(abs(_dot(offset, right)) / tan_x, abs(_dot(offset, up)) / tan_y)
            distance = max(distance, _dot(offset, eye) + margin * fit)
        position = tuple(c + e * distance for c, e in zip(center, eye))
        return cls(position, center, vfov_deg)


@dataclass(frozen=True)
class RenderSettings:
    width: int = 640
    height: int = 480
    spp: int = 16
    camera: Camera | None = None
    sun_elevation: float | None = None
    sun_azimuth: float | None = None
    exposure_ev: float | None = None
    denoise: bool = True

    def sculpt_args(self) -> list[str]:
        args = ["--width", self.width, "--height", self.height, "--spp", self.spp]
        if self.camera:
            args += ["--cam-pos", _xyz(self.camera.position), "--cam-look", _xyz(self.camera.look_at),
                     "--vfov", f"{self.camera.vfov_deg:g}"]
        if self.sun_elevation is not None:
            args += ["--sun-elev", f"{self.sun_elevation:g}"]
        if self.sun_azimuth is not None:
            args += ["--sun-azim", f"{self.sun_azimuth:g}"]
        if self.exposure_ev is not None:
            args += ["--exposure", f"{self.exposure_ev:g}"]
        if not self.denoise:
            args.append("--no-denoise")
        return [str(a) for a in args]


def _dot(a, b) -> float:
    return sum(x * y for x, y in zip(a, b))


def _normalize(v) -> Vec3:
    length = math.sqrt(_dot(v, v))
    return tuple(x / length for x in v)


def _xyz(v) -> str:
    return ",".join(f"{float(x):.9g}" for x in v)


def _param_args(params: dict | None) -> list[str]:
    return [a for k, v in (params or {}).items() for a in ("--param", f"{k}={v}")]


def sky_args(atmo_preset: str | None = None, cloud_args=()) -> list[str]:
    """Atmosphere flags shared by every renderer: a preset, then overrides such as
    ``("--clouds", "0.4", "--cloud-od", "40")``. The tool validates names and values."""
    args = ["--atmo-preset", atmo_preset] if atmo_preset else []
    cloud_args = [str(a) for a in cloud_args]
    if cloud_args and not cloud_args[0].startswith("--"):
        raise ValueError(f"Cloud arguments start with an option name, not {cloud_args[0]}")
    return args + cloud_args


@dataclass
class SculptReport:
    source: str
    bounds: Bounds
    seconds: float
    asset_name: str | None = None
    vertices: int | None = None
    triangles: int | None = None
    tube_nodes: int | None = None
    instances: int | None = None
    terrain_rows: int | None = None
    terrain_cols: int | None = None
    placed_assets: int | None = None
    export: Path | None = None
    render: Path | None = None
    nir: Path | None = None
    captured_layer: Path | None = None
    rays: int | None = None
    trace_ms: float | None = None
    exposure_ev: float | None = None


_NUMBER = r"(-?[\d.]+(?:e[-+]?\d+)?|-?inf|nan)"
_ASSET_STATS = re.compile(
    r"^(\S+)  (\d+) vertices, (\d+) triangles, (\d+) tube nodes, (\d+) instances$", re.M
)
_TERRAIN_STATS = re.compile(r"^(\d+) x (\d+) terrain, (\d+) placed assets$", re.M)
_BOUNDS = re.compile(rf"^Bounds \[{_NUMBER}, {_NUMBER}, {_NUMBER}\] to \[{_NUMBER}, {_NUMBER}, {_NUMBER}\]$", re.M)
_TRACE = re.compile(rf"^(\d+) rays, {_NUMBER} ms, EV {_NUMBER}$", re.M)


def _printed_bounds(done: ToolRun) -> Bounds:
    bounds = _BOUNDS.search(done.stdout)
    if not bounds:
        raise NativeError(f"Unexpected {done.tool} output:\n{done.stdout}")
    b = [float(x) for x in bounds.groups()]
    return Bounds(tuple(b[:3]), tuple(b[3:]))


def sculpt(
    source: Source | str,
    *,
    layers=(),
    seed: int | None = None,
    params: dict | None = None,
    export: Path | None = None,
    crop: tuple[float, float, float, float] | None = None,
    terrain_only: bool = False,
    curves: bool = True,
    ground: bool = True,
    ascii_ply: bool = False,
    capture_terrain: Path | None = None,
    save_layer: Path | None = None,
    binary_patches: bool = False,
    render: Path | None = None,
    nir: Path | None = None,
    settings: RenderSettings = RenderSettings(),
    atmo_preset: str | None = None,
    cloud_args=(),
    timeout: float | None = None,
) -> SculptReport:
    """Build a source, replay sculpt layers, then export, capture or render it with sierra_sculpt.

    ``atmo_preset`` and ``cloud_args`` set the sky of a render; see ``sky_args``.
    """
    source = Source.parse(source)
    args = source.sculpt_args()
    for layer in layers:
        args += ["--layer", Path(layer)]
    if seed is not None:
        args += ["--seed", seed]
    args += _param_args(params)
    if export:
        args += ["--export", export]
    if crop:
        args += ["--crop", ",".join(f"{c:.9g}" for c in crop)]
    if terrain_only:
        args.append("--terrain-only")
    if not curves:
        args.append("--no-curves")
    if not ground:
        args.append("--no-ground")
    if ascii_ply:
        args.append("--ascii")
    if bool(capture_terrain) != bool(save_layer):
        raise ValueError("Terrain capture needs both capture_terrain and save_layer")
    if capture_terrain:
        args += ["--capture-terrain", capture_terrain, "--save-layer", save_layer]
    if binary_patches:
        args.append("--binary")
    if render:
        args += ["--render", render]
    if nir:
        args += ["--nir", nir]
    if render or nir:
        args += settings.sculpt_args() + sky_args(atmo_preset, cloud_args)
    done = run("sierra_sculpt", args, timeout=timeout)
    out = done.stdout
    report = SculptReport(str(source), _printed_bounds(done), done.seconds,
                          export=export, render=render, nir=nir, captured_layer=save_layer)
    if m := _ASSET_STATS.search(out):
        report.asset_name = m[1]
        report.vertices, report.triangles, report.tube_nodes, report.instances = map(int, m.groups()[1:])
    if m := _TERRAIN_STATS.search(out):
        report.terrain_cols, report.terrain_rows, report.placed_assets = map(int, m.groups())
    if m := _TRACE.search(out):
        report.rays, report.trace_ms, report.exposure_ev = int(m[1]), float(m[2]), float(m[3])
    return report


def scene_bounds(source: Source | str, *, layers=(), seed=None, params=None) -> Bounds:
    """Bounds of an asset, or of the terrain for tiles and terrain patches."""
    return sculpt(source, layers=layers, seed=seed, params=params).bounds


# Physics ------------------------------------------------------------------

# Image keys sierra_sim records per frame in sequence.json, in viewing order.
FRAME_IMAGES = ("beauty", "thermal", "cir", "flow", "orbital_rgb", "orbital_cir", "orbital_ndvi",
                "orbital_thermal", "orbital_flow", "oblique", "oblique_thermal", "oblique_cir", "oblique_flow",
                "street", "street_thermal", "street_cir", "street_flow")
# Folder entries a frame may also record: exported physical fields and a Sim2Data dataset.
FRAME_FOLDERS = ("fields", "dataset")


@dataclass
class SimFrame:
    name: str
    time_s: float
    telemetry: dict
    images: dict[str, Path] = field(default_factory=dict)
    fields: Path | None = None
    dataset: Path | None = None


@dataclass
class SimReport:
    out: Path
    sequence: Path
    scenario: Path
    telemetry: Path
    frames: list[SimFrame]
    seconds: float
    video: Path | None = None
    fields: Path | None = None


def frame_outputs(row: dict) -> tuple[dict[str, str], dict[str, str]]:
    """Split a sequence.json frame into its image files and its output folders.

    Images are the frame's ``images`` entries naming PNG or JPEG files. Folders
    (``fields``, ``dataset``) may sit in ``images`` or on the frame; null means none.
    """
    images, folders = {}, {}
    for key, value in (row.get("images") or {}).items():
        if not isinstance(value, str):
            continue
        if key in FRAME_FOLDERS:
            folders[key] = value
        elif Path(value).suffix.lower() in (".png", ".jpg"):
            images[key] = value
    for key in FRAME_FOLDERS:
        if isinstance(row.get(key), str):
            folders[key] = row[key]
    return images, folders


def _sim_source_args(source: Source | None) -> list[str]:
    if source is None:
        return []
    if source.kind == "tile":
        return ["--tile", str(source.path)]
    if source.is_plugin:
        return ["--asset", str(source.path)]
    raise ValueError("sierra_sim builds from a tile .json, an asset plugin .so or its own terrain patch")


def explicit_frames(scenario: dict) -> list[dict]:
    """The scenario's frames as sierra_sim resolves them, including ``count`` shorthand."""
    if scenario.get("frames"):
        return [dict(f) for f in scenario["frames"]]
    template = scenario.get("frame", {})
    return [{**template, "name": template.get("name", f"frame_{i}")} for i in range(scenario.get("count", 1))]


def renders(scenario: dict) -> bool:
    """Whether any frame of the scenario is path-traced."""
    default = scenario.get("render", True)
    return any(f.get("render", default) for f in explicit_frames(scenario))


def simulate(
    scenario: dict,
    out: Path,
    source: Source | str | None = None,
    *,
    layers=(),
    video: Path | None = None,
    fps: float = 12,
    export_fields: Path | None = None,
    timeout: float | None = None,
    batch: SimBatch | None = None,
) -> SimReport:
    """Run sierra_sim and record a ``sequence.json`` the viewer and agents can read.

    ``layers`` are sculpt layers replayed on the source before the run.
    ``export_fields`` receives the final state's north-up float32 physical
    fields and ``event_summary.json``. Without ``eye`` and ``target`` the
    camera frames the source from the south-east, so tiles with absolute
    elevations never render underground. ``batch`` runs it in a shared process.
    """
    source = Source.parse(source) if source is not None else None
    source_args = _sim_source_args(source)
    layers = [Path(layer).resolve() for layer in layers]
    for layer in layers:
        source_args += ["--layer", layer]
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    scenario = dict(scenario)
    scenario_path = out / "scenario.json"
    args = [*source_args, "--scenario", scenario_path, "--out", out]
    if export_fields is not None:
        export_fields = Path(export_fields)
        export_fields.mkdir(parents=True, exist_ok=True)
        args += ["--export-fields", export_fields]
    framed = "eye" in scenario or "target" in scenario
    frame = not framed and source is not None and renders(scenario)
    # Framing a tile needs its compiled terrain, which a batch keeps for the run.
    frame_tile = frame and source.kind == "tile"
    seconds = 0.0
    with SimBatch() if frame_tile and batch is None else contextlib.nullcontext(batch) as batch:
        if frame:
            if frame_tile:
                measured = batch.run([*source_args, "--bounds"])
                bounds, seconds = _printed_bounds(measured), measured.seconds
            else:
                bounds = scene_bounds(source, layers=layers, seed=scenario.get("seed"))
            aspect = scenario.get("width", 768) / scenario.get("height", 432)
            camera = Camera.orbit(bounds, 150, 28, scenario.get("vfov", 54), aspect)
            scenario.update(eye=list(camera.position), target=list(camera.look_at))
        save_json(scenario_path, scenario)
        done = batch.run(args, timeout=timeout) if batch else run("sierra_sim", args, timeout=timeout)
    telemetry_path = out / f"{scenario.get('telemetry', 'telemetry')}.json"
    telemetry = json.loads(telemetry_path.read_text(encoding="utf8"))
    # sierra_sim names every output of a frame in its own sequence.json.
    written = {row["name"]: row for row in json.loads((out / "sequence.json").read_text(encoding="utf8"))["frames"]}
    frames = []
    for row in telemetry["frames"]:
        name = row["frame"]
        images, folders = frame_outputs(written.get(name, {}))
        found = {k: out / v for k, v in images.items() if (out / v).is_file()}
        ordered = {k: found[k] for k in FRAME_IMAGES if k in found}
        ordered.update(sorted(found.items()))
        frames.append(SimFrame(name, row["time_s"], row, ordered,
                               *(out / folders[k] if k in folders else None for k in FRAME_FOLDERS)))
    report = SimReport(out, out / "sequence.json", scenario_path, telemetry_path, frames, seconds + done.seconds)
    if export_fields is not None:
        if not (export_fields / "event_summary.json").is_file():
            raise NativeError(f"sierra_sim wrote no event_summary.json in {export_fields}")
        report.fields = export_fields
    if video:
        report.video = encode_video([f.images["beauty"] for f in frames if "beauty" in f.images], video, fps)

    def relative(path):
        return os.path.relpath(path, out) if path else None

    save_json(report.sequence, {
        "schema_version": 1,
        "source": str(source) if source else None,
        "layers": [str(layer) for layer in layers],
        "scenario": scenario_path.name,
        "telemetry": telemetry_path.name,
        "video": relative(report.video),
        "fields": relative(report.fields),
        "frames": [
            {
                "name": f.name,
                "time_s": f.time_s,
                "images": {k: relative(v) for k, v in f.images.items()},
                **({"raw": written[f.name]["raw"]} if "raw" in written.get(f.name, {}) else {}),
                "fields": relative(f.fields),
                "dataset": relative(f.dataset),
                **({"datasets": written[f.name]["datasets"]} if "datasets" in written.get(f.name, {}) else {}),
            }
            for f in frames
        ],
    })
    return report


def encode_video(images: list[Path], path: Path, fps: float = 12) -> Path:
    """Encode PNG frames, in order, as an H.264 MP4 that plays everywhere."""
    if not images:
        raise ValueError("No rendered frames to encode")
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise NativeError("Video output needs ffmpeg on PATH")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as folder:
        for i, image in enumerate(images):
            os.symlink(Path(image).resolve(), Path(folder) / f"{i:06d}.png")
        done = subprocess.run(
            [ffmpeg, "-y", "-loglevel", "error", "-framerate", f"{fps:g}", "-i", f"{folder}/%06d.png",
             "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(path)],
            capture_output=True, text=True,
        )
    if done.returncode:
        raise NativeError(f"ffmpeg: {done.stderr.strip()}")
    return path


RENDER_VIEWS = ("hero", "closeup", "oblique", "nadir")


def render(
    source: Source | str,
    out: Path,
    *,
    views=("hero",),
    settings: RenderSettings = RenderSettings(),
    aovs: bool = False,
    nir: bool = False,
    seed: int | None = None,
    params: dict | None = None,
    atmo_preset: str | None = None,
    cloud_args=(),
    timeout: float | None = None,
) -> dict[str, Path]:
    """Path trace an asset plugin with sierra_render; returns every image written, by file stem.

    A camera in ``settings`` renders the single view ``custom`` and ignores
    ``views``. AOVs add ``<view>_albedo``, ``_normal``, ``_depth`` and
    ``_part_id``; NIR adds ``<view>_nir``.
    """
    source = Source.parse(source)
    if not source.is_plugin:
        raise ValueError(f"sierra_render renders asset plugins; {source} is not one")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    unknown = set(views) - set(RENDER_VIEWS)
    if unknown:
        raise ValueError(f"Unknown view {sorted(unknown)[0]}; choose from {', '.join(RENDER_VIEWS)}")
    args = ["--asset", source.path, "--out", out, *settings.sculpt_args(), *sky_args(atmo_preset, cloud_args)]
    if settings.camera is None:
        args += ["--views", ",".join(views)]
    if aovs:
        args.append("--aovs")
    if nir:
        args.append("--nir")
    if seed is not None:
        args += ["--seed", seed]
    run("sierra_render", [*args, *_param_args(params)], timeout=timeout)
    shots = ["custom"] if settings.camera else list(views)
    channels = [""] + (["_nir"] if nir else []) + (["_albedo", "_normal", "_depth", "_part_id"] if aovs else [])
    return {f"{shot}{c}": out / f"{shot}{c}.png" for shot in shots for c in channels
            if (out / f"{shot}{c}.png").is_file()}


# Visual audit ---------------------------------------------------------------

@dataclass
class Panel:
    label: str
    path: Path


@dataclass
class InspectReport:
    source: str
    sheet: Path
    panels: list[Panel]
    seconds: float
    bounds: Bounds | None = None


# Compass azimuth and elevation of each audit view around a sculpted scene.
AUDIT_VIEWS = (("hero", 210, 24), ("reverse", 30, 24), ("top", 180, 68), ("grazing", 300, 7))


def inspect(
    source: Source | str,
    out: Path,
    *,
    layers=(),
    seed: int | None = None,
    params: dict | None = None,
    settings: RenderSettings = RenderSettings(width=480, height=360, spp=16),
    atmo_preset: str | None = None,
    cloud_args=(),
) -> InspectReport:
    """Render several views and channels of a source, then tile them into one contact sheet.

    Plain plugins use sierra_render's hero, close-up, oblique and nadir views
    with NIR and AOVs. Plain tiles use sierra_tile's orbital, oblique and street
    views with CIR, NDVI and thermal. Sculpted scenes, meshes and terrain use
    sierra_sculpt from four directions with an 850 nm view.
    """
    source = Source.parse(source)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    size = ["--width", settings.width, "--height", settings.height, "--spp", settings.spp]
    sky = dict(atmo_preset=atmo_preset, cloud_args=cloud_args)
    bounds = None
    if source.is_plugin and not layers:
        render(source, out, views=RENDER_VIEWS, settings=dataclasses.replace(settings, camera=None),
               aovs=True, nir=True, seed=seed, params=params, **sky)
        names = [("hero", "hero"), ("closeup", "close-up"), ("oblique", "oblique"), ("nadir", "nadir"),
                 ("hero_nir", "850 nm false colour"), ("hero_albedo", "albedo"), ("hero_normal", "normal"),
                 ("hero_depth", "depth"), ("hero_part_id", "semantic parts")]
    elif source.kind == "tile" and not layers:
        args = ["--tile", source.path, "--out", out, "--views", "orbital,oblique,street", "--thermal", *size]
        if settings.sun_elevation is not None:
            args += ["--sun-elev", settings.sun_elevation]
        if settings.sun_azimuth is not None:
            args += ["--sun-azim", settings.sun_azimuth]
        run("sierra_tile", [*args, *sky_args(atmo_preset, cloud_args)])
        names = [("orbital_rgb", "orbital"), ("orbital_cir", "orbital CIR"), ("orbital_ndvi", "orbital NDVI"),
                 ("orbital_thermal", "orbital thermal"), ("oblique_rgb", "oblique"),
                 ("oblique_thermal", "oblique thermal"), ("street_rgb", "street"),
                 ("street_thermal", "street thermal")]
    else:
        bounds = scene_bounds(source, layers=layers, seed=seed, params=params)
        names = []
        for i, (view, azimuth, elevation) in enumerate(AUDIT_VIEWS):
            camera = Camera.orbit(bounds, azimuth, elevation, aspect=settings.width / settings.height)
            sculpt(source, layers=layers, seed=seed, params=params, render=out / f"{view}.png",
                   nir=out / f"{view}_nir.png" if i == 0 else None,
                   settings=dataclasses.replace(settings, camera=camera), **sky)
            names.append((view, view))
        names.insert(1, ("hero_nir", "850 nm"))
    panels = [Panel(label, out / f"{stem}.png") for stem, label in names if (out / f"{stem}.png").is_file()]
    sheet = contact_sheet(panels, out / "contact_sheet.png", title=source.name)
    return InspectReport(str(source), sheet, panels, time.perf_counter() - start, bounds)


def _depth_display(image):
    """A 16-bit depth AOV (0 = miss, larger = nearer) stretched over the hits it holds.

    The far plane leaves most hits in a narrow band of high DNs, which plain
    8-bit conversion clips to white. Misses and far-plane hits (DN 1) stay black.
    """
    from PIL import Image
    import numpy as np

    dn = np.asarray(image, dtype=np.float64)
    if dn.ndim == 3:
        dn = dn[..., 0]
    hits = dn > 1
    shown = np.zeros(dn.shape, np.uint8)
    if hits.any():
        near, far = np.percentile(dn[hits], [99.5, 0.5])
        scale = max(near - far, 1.0)
        shown[hits] = np.round(40 + 215 * np.clip((dn[hits] - far) / scale, 0, 1)).astype(np.uint8)
    return Image.fromarray(shown, "L").convert("RGB")


def contact_sheet(panels: list[Panel], path: Path, *, title: str = "", columns: int = 4,
                  cell_width: int = 480) -> Path:
    """Tile labelled images into one PNG for a single-glance visual audit."""
    from PIL import Image, ImageDraw, ImageFont

    if not panels:
        raise ValueError("No images to place on the contact sheet")
    images = []
    for panel in panels:
        with Image.open(panel.path) as image:
            image = _depth_display(image) if panel.path.stem.endswith("_depth") else image.convert("RGB")
            scale = cell_width / image.width
            images.append(image.resize((cell_width, max(1, round(image.height * scale))), Image.LANCZOS))
    columns = min(columns, len(images))
    rows = math.ceil(len(images) / columns)
    gap, label_h, title_h = 12, 26, 40 if title else 0
    cell_h = max(i.height for i in images)
    sheet = Image.new("RGB", (gap + columns * (cell_width + gap), title_h + gap + rows * (cell_h + label_h + gap)),
                      (14, 15, 17))
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default(size=15)
    if title:
        draw.text((gap, 12), title, fill=(236, 237, 239), font=ImageFont.load_default(size=19))
    for i, (panel, image) in enumerate(zip(panels, images)):
        x = gap + (i % columns) * (cell_width + gap)
        y = title_h + gap + (i // columns) * (cell_h + label_h + gap)
        sheet.paste(image, (x, y))
        draw.text((x, y + image.height + 5), panel.label, fill=(160, 163, 170), font=font)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(path, optimize=True)
    return path
