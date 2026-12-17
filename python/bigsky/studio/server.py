"""Local viewer for Big Sky outputs.

The server scans the folders it is given for renders and their AOV channels,
physics sequences, tiles, assets, sculpt layers and Blender bridges, and
serves only files inside those folders. Two kinds of job call native tools:
``preview`` exports a GLB for the 3D view, and ``trace`` path-traces the 3D
view's camera: sierra_render for a plain asset plugin (with AOVs), sierra_sim
for a sequence frame, and sierra_sculpt for everything else. Browsers may start
jobs only from a page served by a viewer's own host, so other web pages cannot
queue work on it.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import math
import os
import queue
import shutil
import socket
import tempfile
import threading
import time
import traceback
import webbrowser
from dataclasses import dataclass, field
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlsplit

from .. import native

STATIC = Path(__file__).with_name("static")
CONTENT_TYPES = {".html": "text/html; charset=utf-8", ".js": "text/javascript; charset=utf-8",
                 ".css": "text/css; charset=utf-8", ".json": "application/json", ".png": "image/png",
                 ".jpg": "image/jpeg", ".glb": "model/gltf-binary", ".f32": "application/octet-stream",
                 ".mp4": "video/mp4", ".svg": "image/svg+xml"}
# File-name tokens of the channels Big Sky's tools write, longest match first.
CHANNEL_TOKENS = (
    ("semantic_vis", "semantic"), ("instance_vis", "instance"), ("flow_vis", "flow"), ("sat_rgb", "satellite"),
    ("sat_cir", "cir"), ("part_id", "semantic"), ("thermal", "thermal"), ("albedo", "albedo"),
    ("normal", "normal"), ("depth", "depth"), ("ndvi", "ndvi"), ("flow", "flow"), ("rgb", "beauty"),
    ("nir", "nir"), ("cir", "cir"),
)
# Views sierra_sim writes per frame (``<frame>_orbital_rgb``, ``<frame>_oblique``). They
# are channels of the frame only after a frame prefix: sierra_tile's bare ``orbital_rgb``
# and ``oblique_rgb`` stay channels of the shots ``orbital`` and ``oblique``.
FRAME_VIEW_TOKENS = ("orbital_thermal", "oblique_thermal", "street_thermal", "orbital_flow", "oblique_flow",
                     "street_flow", "orbital_ndvi", "orbital_rgb", "orbital_cir", "oblique_cir", "street_cir",
                     "oblique", "street")
LABEL_MASKS = {"semantic_mask", "instance_mask"}  # 16-bit IDs, not images to look at
SKIP_DIRS = {"__pycache__", "node_modules", "third_party", "CMakeFiles", "site-packages", "build"}
MAX_FILES = 60000
MAX_BODY = 1 << 20
# Sky choices offered in the 3D view; an absent preset keeps each tool's own default.
ATMO_PRESETS = ("alpine", "rural", "golden", "humilis", "mediocris", "congestus", "incus", "sc", "wave",
                "uncinus", "smoke")
LOCAL_HOSTS = ("127.0.0.1", "localhost", "::1")


def channel_of(stem: str) -> tuple[str, str]:
    """Split ``hero_nir`` into the shot ``hero`` and the channel ``nir``."""
    for token in FRAME_VIEW_TOKENS:
        if stem.endswith("_" + token) and len(stem) > len(token) + 1:
            return stem[: -len(token) - 1], token
    for token, channel in CHANNEL_TOKENS:
        if stem == token:
            return "", channel
        if stem.endswith("_" + token):
            return stem[: -len(token) - 1], channel
    return stem, "beauty"


@dataclass
class Root:
    key: str
    path: Path
    single_file: bool = False
    only: Path | None = None

    def url(self, path: Path) -> str:
        return f"/files/{self.key}/{path.relative_to(self.path).as_posix()}"


@dataclass
class Item:
    id: str
    kind: str
    title: str
    group: str
    data: dict = field(default_factory=dict)
    source: str | None = None
    layers: list[str] = field(default_factory=list)
    scenario: dict | None = None

    def public(self) -> dict:
        return {"id": self.id, "kind": self.kind, "title": self.title, "group": self.group,
                "spatial": self.source is not None, **self.data}


def _peek(path: Path, size: int = 4096) -> str:
    with path.open("rb") as stream:
        return stream.read(size).decode("utf8", "replace")


def _numbers(row: dict) -> dict:
    return {k: v for k, v in row.items() if isinstance(v, (int, float)) and not isinstance(v, bool)}


class Workspace:
    """Everything viewable under the roots, rebuilt on each scan."""

    def __init__(self, paths, cache: Path):
        self.roots = []
        for i, path in enumerate(paths):
            path = Path(path).expanduser().resolve()
            if not path.exists():
                raise FileNotFoundError(f"No such file or folder: {path}")
            single = path.is_file()
            self.roots.append(Root(str(i), path.parent if single else path, single, path if single else None))
        self.cache = Root("cache", cache)
        self.items: dict[str, Item] = {}
        self.lock = threading.Lock()

    def resolve_file(self, key: str, relative: str) -> Path | None:
        """A served file, or None when the path leaves its root or does not exist."""
        root = self.cache if key == "cache" else next((r for r in self.roots if r.key == key), None)
        if root is None or "\0" in relative:
            return None
        base = root.path.resolve()
        path = (base / relative).resolve()
        if not path.is_relative_to(base) or not path.is_file():
            return None
        if root.single_file and path != root.only:
            return None
        return path

    def scan(self) -> list[Item]:
        items = [Item(f"plugin:{name}", "asset", name, "Asset plugins", {"path": str(path)}, source=str(path))
                 for name, path in native.plugins().items()]
        for root in self.roots:
            if root.single_file:
                items.extend(self._classify(root, root.only.parent, [root.only]))
                continue
            seen = 0
            for folder, dirs, files in os.walk(root.path):
                folder = Path(folder)
                depth = len(folder.relative_to(root.path).parts)
                is_bridge = "bridge_manifest.json" in files
                dirs[:] = sorted(d for d in dirs if not d.startswith((".", "build-")) and d not in SKIP_DIRS
                                 and not (is_bridge and d == "edited") and depth < 8)
                seen += len(files)
                if seen > MAX_FILES:
                    break
                items.extend(self._classify(root, folder, sorted(folder / f for f in files)))
        with self.lock:
            self.items = {item.id: item for item in items}
        return items

    def get(self, item_id: str) -> Item | None:
        with self.lock:
            found = self.items.get(item_id)
        if found is None:
            self.scan()
            with self.lock:
                found = self.items.get(item_id)
        return found

    def _classify(self, root: Root, folder: Path, files: list[Path]) -> list[Item]:
        items, claimed = [], set()
        group = folder.relative_to(root.path).as_posix()
        group = root.path.name if group == "." else f"{root.path.name}/{group}"

        def item_id(path):
            return f"{root.key}:{path.relative_to(root.path).as_posix()}"

        names = {f.name for f in files}
        for path in files:
            name, suffix = path.name, path.suffix.lower()
            try:
                if name.endswith(".sierra_sculpt.json"):
                    layer = json.loads(path.read_text(encoding="utf8"))
                    items.append(Item(item_id(path), "layer", name.removesuffix(".sierra_sculpt.json"), group,
                                      {"path": str(path), "url": root.url(path),
                                       "summary": _layer_summary(layer)}))
                elif name == "bridge_manifest.json":
                    items.append(self._bridge(root, path, item_id(path), group))
                elif name == "sequence.json":
                    item = self._sequence(root, path, item_id(path), group)
                    claimed.update(item.data.pop("claimed"))
                    items.append(item)
                elif suffix == ".json" and _peek(path, 16).startswith('{"scenario":'):
                    if "sequence.json" in names:
                        continue
                    item = self._telemetry(root, path, item_id(path), group)
                    claimed.update(item.data.pop("claimed"))
                    items.append(item)
                elif suffix == ".json" and '"tile_id"' in (head := _peek(path)) and '"bounds_xy"' in head:
                    items.append(Item(item_id(path), "tile", path.stem, group,
                                      {"path": str(path), "url": root.url(path)}, source=str(path)))
                elif suffix == ".so" or suffix in native.MESH_SUFFIXES:
                    items.append(Item(item_id(path), "asset", path.name, group, {"path": str(path)},
                                      source=str(path)))
            except (OSError, ValueError, KeyError, TypeError):
                continue
        gallery = self._gallery(root, folder, [f for f in files if f.suffix.lower() in (".png", ".jpg")
                                               and f.name not in claimed], item_id(folder), group)
        if gallery:
            items.insert(0, gallery)
        return items

    def _gallery(self, root, folder, images, gallery_id, group) -> Item | None:
        shots: dict[str, dict] = {}
        for path in images:
            if path.stem in LABEL_MASKS:
                continue
            shot, channel = channel_of(path.stem)
            entry = shots.setdefault(shot, {"name": shot, "channels": {}, "values": {}})
            entry["channels"].setdefault(channel, root.url(path))
            if (values := path.with_suffix(".f32")).is_file():
                entry["values"][channel] = root.url(values)
        orphans = shots.pop("", None)
        if orphans:
            # Dataset AOVs carry no view prefix; they belong to the folder's single view.
            if len(shots) == 1:
                only = next(iter(shots.values()))
                for key in ("channels", "values"):
                    for channel, url in orphans[key].items():
                        only[key].setdefault(channel, url)
            else:
                orphans["name"] = folder.name
                shots[folder.name] = orphans
        if not shots:
            return None
        ordered = sorted(shots.values(), key=lambda s: s["name"])
        title = folder.name if folder != root.path else root.path.name
        return Item(gallery_id, "gallery", title, group, {"shots": ordered, "pairs": _wipe_pairs(shots)})

    def _frames(self, root, folder, rows, plan, explicit=False):
        frames, claimed = [], set()
        for i, row in enumerate(rows):
            name = row.get("name") or row.get("frame")
            channels, values, outputs = {}, {}, {}
            if explicit:
                images, folders = native.frame_outputs(row)
                paths = {k: folder / v for k, v in images.items()}
                outputs = {k: str(_resolve(v, folder)) for k, v in folders.items() if _resolve(v, folder).is_dir()}
            else:
                flow = plan[i].get("flow") if i < len(plan) else None
                paths = {"beauty": folder / f"{name}.png", "thermal": folder / f"{name}_thermal.png",
                         "cir": folder / f"{name}_cir.png",
                         "flow": folder / f"{flow if isinstance(flow, str) else name + '_flow'}.png"}
            for channel, path in paths.items():
                if path.is_file():
                    channels[channel] = root.url(path)
                    claimed.add(path.name)
                    if (raw := path.with_suffix(".f32")).is_file():
                        values[channel] = root.url(raw)
            frames.append({"name": name, "time_s": row.get("time_s"), "channels": channels, "values": values,
                           **outputs})
        return frames, claimed

    def _attach_telemetry(self, frames, telemetry):
        rows = {row["frame"]: row for row in telemetry.get("frames", [])}
        metrics = []
        for frame in frames:
            numbers = _numbers(rows.get(frame["name"], {}))
            frame["telemetry"] = numbers
            metrics.extend(k for k in numbers if k not in metrics)
        return metrics

    def _sequence(self, root, path, item_id, group) -> Item:
        folder = path.parent
        sequence = json.loads(path.read_text(encoding="utf8"))
        telemetry = json.loads((folder / sequence.get("telemetry", "telemetry.json")).read_text(encoding="utf8"))
        scenario_file = folder / sequence.get("scenario", "scenario.json")
        scenario = (json.loads(scenario_file.read_text(encoding="utf8")) if scenario_file.is_file()
                    else telemetry.get("scenario", {}))
        rows = sequence.get("frames") or telemetry.get("frames", [])
        explicit = all("images" in row for row in rows)
        frames, claimed = self._frames(root, folder, rows, native.explicit_frames(scenario), explicit)
        metrics = self._attach_telemetry(frames, telemetry)
        video = sequence.get("video")
        source = _sequence_source(sequence.get("source"), folder)
        layers = [str(p) for p in (_resolve(layer, folder) for layer in sequence.get("layers", [])) if p.is_file()]
        data = {"frames": frames, "metrics": metrics, "scenario": scenario, "claimed": claimed,
                "video": root.url(folder / video) if video and (folder / video).is_file() else None,
                "source_name": sequence.get("source")}
        # A null source is sierra_sim's own terrain patch, which has no mesh to preview or retrace.
        return Item(item_id, "sequence", folder.name, group, data, source=source, layers=layers,
                    scenario=scenario)

    def _telemetry(self, root, path, item_id, group) -> Item:
        telemetry = json.loads(path.read_text(encoding="utf8"))
        scenario = telemetry.get("scenario", {})
        plan = native.explicit_frames(scenario)
        frames, claimed = self._frames(root, path.parent, telemetry["frames"], plan)
        metrics = self._attach_telemetry(frames, telemetry)
        data = {"frames": frames, "metrics": metrics, "scenario": scenario, "claimed": claimed, "video": None,
                "source_name": None}
        return Item(item_id, "sequence", path.stem, group, data)

    def _bridge(self, root, path, item_id, group) -> Item:
        manifest = json.loads(path.read_text(encoding="utf8"))
        layers = list(manifest.get("layers", []))
        if (edit := path.parent / "edit.sierra_sculpt.json").is_file():
            layers.append(str(edit))
        return Item(item_id, "bridge", path.parent.name, group, {"manifest": manifest, "layers": layers},
                    source=manifest["source"], layers=layers)


# Name parts swapped to find a shot's counterpart: pre- and post-event acquisitions,
# and observed against simulated images.
PAIRED_PARTS = (("pre", "post"), ("real", "sim"), ("reference", "sim"))


def _wipe_pairs(shots: dict) -> list[list[str]]:
    """Shots to wipe between: ``X_before`` with ``X_after`` and every ``X_after_*``, and any
    other name containing ``before`` with the same name saying ``after``; names whose
    ``_``-separated parts say ``pre``, ``real`` or ``reference`` with the ``post`` or ``sim``
    name; and a residual's ``reference`` with the orbital renders beside it."""
    names = sorted(shots)
    pairs = []
    for name in names:
        matches = []
        if "before" in name:
            matches.append(name.replace("before", "after"))
            if name == "before" or name.endswith("_before"):
                prefix = name.removesuffix("before") + "after_"
                matches += [n for n in names if n.startswith(prefix)]
        parts = name.split("_")
        for old, new in PAIRED_PARTS:
            if old in parts:
                matches.append("_".join(new if part == old else part for part in parts))
        if name == "reference":
            matches += [n for n in names if n == "orbital" or "orbital_rgb" in shots[n]["channels"]]
        pairs += [[name, m] for m in dict.fromkeys(matches) if m in shots and m != name]
    return pairs


def _resolve(path: str, folder: Path) -> Path:
    path = Path(path).expanduser()
    return path if path.is_absolute() else folder / path


def _sequence_source(source: str | None, folder: Path) -> str | None:
    """The traceable source a sequence names: a plugin, or a tile or asset path, absolute or
    relative to the sequence. None when it names nothing that still exists."""
    if not source:
        return None
    for candidate in (str(_resolve(source, folder)), source):
        try:
            return str(native.Source.parse(candidate))
        except ValueError:
            continue
    return None


def _layer_summary(layer: dict) -> dict:
    summary = {}
    for key in ("terrain", "meshes", "tubes", "instances"):
        ops = [entry.get("op") for entry in layer.get(key, [])]
        if ops:
            summary[key] = {op: ops.count(op) for op in dict.fromkeys(ops)}
    if layer.get("patches"):
        summary["patches"] = len(layer["patches"])
    return summary


class Jobs:
    """Native work runs one job at a time: each tool already uses every core."""

    def __init__(self):
        self.jobs: dict[str, dict] = {}
        self.queue: queue.Queue = queue.Queue()
        self.ids = itertools.count(1)
        self.lock = threading.Lock()
        threading.Thread(target=self._work, daemon=True).start()

    def submit(self, kind: str, work) -> str:
        job_id = str(next(self.ids))
        with self.lock:
            self.jobs[job_id] = {"id": job_id, "kind": kind, "state": "queued", "outputs": {}, "error": None,
                                 "seconds": None, "data": {}}
        self.queue.put((job_id, work))
        return job_id

    def status(self, job_id: str) -> dict | None:
        with self.lock:
            job = self.jobs.get(job_id)
            return dict(job) if job else None

    def _work(self):
        while True:
            job_id, work = self.queue.get()
            with self.lock:
                self.jobs[job_id]["state"] = "running"
            start = time.perf_counter()
            try:
                outputs, data = work()
                update = {"state": "done", "outputs": outputs, "data": data}
            except (native.NativeError, ValueError, OSError) as error:
                update = {"state": "failed", "error": str(error)}
            except Exception as error:  # A viewer job must never take the server down.
                traceback.print_exc()
                update = {"state": "failed", "error": f"{type(error).__name__}: {error}"}
            update["seconds"] = round(time.perf_counter() - start, 3)
            with self.lock:
                self.jobs[job_id].update(update)


def _bounded(value, low, high, name):
    if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(value):
        raise ValueError(f"{name} must be a number")
    if not low <= value <= high:
        raise ValueError(f"{name} must be within {low}..{high}")
    return value


def _vector(value, name):
    if not isinstance(value, list) or len(value) != 3:
        raise ValueError(f"{name} must be [x, y, z]")
    return tuple(float(_bounded(v, -1e7, 1e7, name)) for v in value)


class Studio:
    def __init__(self, paths, cache: Path):
        self.workspace = Workspace(paths, cache)
        self.cache = cache
        self.jobs = Jobs()

    def _spatial(self, item_id) -> Item:
        item = self.workspace.get(item_id) if isinstance(item_id, str) else None
        if item is None:
            raise LookupError("Unknown item")
        if item.source is None:
            raise ValueError(f"{item.title} has no 3D source")
        return item

    def preview(self, body: dict) -> str:
        item = self._spatial(body.get("item"))
        source = native.Source.parse(item.source)
        stamp = [str(source), *item.layers,
                 *(str(Path(p).stat().st_mtime_ns) for p in [*item.layers, source.path] if p)]
        target = self.cache / f"preview_{hashlib.sha1('|'.join(stamp).encode()).hexdigest()[:16]}.glb"

        def work():
            # A whole tile with every placement is too heavy for the browser; its terrain is not.
            if not target.is_file():
                partial = target.with_suffix(".part.glb")
                native.sculpt(source, layers=item.layers, export=partial, curves=False,
                              terrain_only=source.kind == "tile")
                partial.replace(target)
            return {"glb": self.workspace.cache.url(target)}, {"kind": source.kind}

        return self.jobs.submit("preview", work)

    def trace(self, body: dict) -> str:
        item = self._spatial(body.get("item"))
        camera = body.get("camera") or {}
        view = native.Camera(_vector(camera.get("position"), "camera.position"),
                             _vector(camera.get("look_at"), "camera.look_at"),
                             float(_bounded(camera.get("vfov_deg", 38), 1, 170, "camera.vfov_deg")))
        settings = native.RenderSettings(width=int(_bounded(body.get("width", 960), 16, 4096, "width")),
                                         height=int(_bounded(body.get("height", 540), 16, 4096, "height")),
                                         spp=int(_bounded(body.get("spp", 16), 1, 1024, "spp")), camera=view)
        preset = body.get("atmo_preset")
        if preset is not None and preset not in ATMO_PRESETS:
            raise ValueError(f"atmo_preset must be one of {', '.join(ATMO_PRESETS)}")
        scenario = None
        if item.kind == "sequence":
            frame = body.get("frame")
            if not isinstance(frame, str):
                raise ValueError("Tracing a sequence needs a frame name")
            scenario = _retrace_scenario(item.scenario, frame, settings)
            if preset:
                scenario["atmosphere"] = preset
        folder = Path(tempfile.mkdtemp(prefix="trace_", dir=self.cache))
        if scenario is not None:
            def work():
                report = native.simulate(scenario, folder, item.source, layers=item.layers)
                images = report.frames[-1].images
                return {k: self.workspace.cache.url(v) for k, v in images.items()}, {"tool": "sierra_sim"}
        elif native.Source.parse(item.source).is_plugin and not item.layers:
            def work():
                images = native.render(item.source, folder, settings=settings, aovs=True, nir=True,
                                       atmo_preset=preset)
                return ({channel_of(stem)[1]: self.workspace.cache.url(path) for stem, path in images.items()},
                        {"tool": "sierra_render"})
        else:
            def work():
                native.sculpt(item.source, layers=item.layers, render=folder / "beauty.png",
                              nir=folder / "nir.png", settings=settings, atmo_preset=preset)
                return ({"beauty": self.workspace.cache.url(folder / "beauty.png"),
                         "nir": self.workspace.cache.url(folder / "nir.png")}, {"tool": "sierra_sculpt"})

        return self.jobs.submit("trace", work)


def _retrace_scenario(scenario: dict, frame: str, settings: native.RenderSettings) -> dict:
    """The same deterministic run, rendering only ``frame`` from a new camera."""
    frames = native.explicit_frames(scenario)
    names = [f.get("name", f"frame_{i}") for i, f in enumerate(frames)]
    if frame not in names:
        raise ValueError(f"No frame {frame} in this sequence")
    frames = frames[: names.index(frame) + 1]
    # Outputs the viewer does not show are skipped; post_fire still shapes the scene.
    extras = ("flow", "dataset", "export_fields", "raw_reflectance")
    multiview = any("view" in f or "views" in f for f in [scenario, *frames])
    for f in frames:
        f["render"] = False
        for key in (*extras, "view", "views"):
            f.pop(key, None)
    camera = settings.camera
    frames[-1].update(render=True, eye=list(camera.position), target=list(camera.look_at),
                      vfov=camera.vfov_deg)
    retrace = {k: v for k, v in scenario.items() if k not in ("count", "frame", "views", *extras)}
    retrace.update(frames=frames, width=settings.width, height=settings.height, spp=settings.spp,
                   telemetry="trace")
    if multiview:
        retrace["view"] = "perspective"
    return retrace


class Handler(BaseHTTPRequestHandler):
    server_version = "BigSkyView"
    studio: Studio
    hosts: tuple[str, ...] = LOCAL_HOSTS

    def log_message(self, format, *args):
        pass

    def _send(self, status: int, body: bytes, content_type: str, cache: bool = False):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "max-age=3600" if cache else "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _json(self, data, status: int = 200):
        self._send(status, json.dumps(data, allow_nan=False, default=str).encode(), "application/json")

    def _error(self, status: int, message: str):
        self._json({"error": message}, status)

    def do_HEAD(self):
        self.do_GET()

    def do_GET(self):
        url = urlsplit(self.path)
        path = unquote(url.path)
        try:
            if path in ("/", "/index.html"):
                return self._file(STATIC / "index.html")
            if path.startswith("/static/"):
                name = path.removeprefix("/static/")
                file = (STATIC / name).resolve()
                if "/" in name or not file.is_relative_to(STATIC.resolve()) or not file.is_file():
                    return self._error(404, "Not found")
                return self._file(file)
            if path.startswith("/files/"):
                key, _, relative = path.removeprefix("/files/").partition("/")
                file = self.studio.workspace.resolve_file(key, relative)
                if file is None:
                    return self._error(404, "Not found")
                return self._file(file, cache=key != "cache")
            if path == "/api/workspace":
                items = self.studio.workspace.scan()
                return self._json({"roots": [str(r.path if not r.single_file else r.only)
                                             for r in self.studio.workspace.roots],
                                   "items": [item.public() for item in items]})
            if path.startswith("/api/jobs/"):
                job = self.studio.jobs.status(path.removeprefix("/api/jobs/"))
                return self._json(job) if job else self._error(404, "Unknown job")
            if path == "/api/item":
                item = self.studio.workspace.get(parse_qs(url.query).get("id", [""])[0])
                return self._json(item.public()) if item else self._error(404, "Unknown item")
            self._error(404, "Not found")
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception as error:
            traceback.print_exc()
            self._error(500, f"{type(error).__name__}: {error}")

    def _cross_origin(self) -> bool:
        """Whether a browser sent this from a page that is not a local viewer.

        Browsers name the page's origin on cross-site POSTs; command-line clients send none.
        """
        origin = self.headers.get("Origin")
        if origin is None:
            return False
        parts = urlsplit(origin)
        return parts.scheme != "http" or parts.hostname not in self.hosts

    def do_POST(self):
        path = urlsplit(self.path).path
        handlers = {"/api/preview": self.studio.preview, "/api/trace": self.studio.trace}
        if path not in handlers:
            return self._error(404, "Not found")
        if self._cross_origin():
            self.close_connection = True
            return self._error(403, "Cross-origin requests cannot start viewer jobs")
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            return self._error(400, "Invalid Content-Length")
        if length > MAX_BODY:
            # The unread body would otherwise be parsed as the next request.
            self.close_connection = True
            return self._error(413, "Request body too large")
        try:
            body = json.loads(self.rfile.read(length) or b"{}")
            if not isinstance(body, dict):
                raise ValueError("Expected a JSON object")
            job = handlers[path](body)
        except LookupError as error:
            return self._error(404, str(error.args[0]))
        except (ValueError, TypeError) as error:
            return self._error(400, str(error))
        except Exception as error:
            traceback.print_exc()
            return self._error(500, f"{type(error).__name__}: {error}")
        self._json({"job": job}, 202)

    def _file(self, path: Path, cache: bool = False):
        content_type = CONTENT_TYPES.get(path.suffix.lower(), "application/octet-stream")
        self._send(200, path.read_bytes(), content_type, cache)


def make_server(paths, host: str = "127.0.0.1", port: int = 8765, cache: Path | None = None):
    """A ready, unstarted viewer server. ``port=0`` picks a free port."""
    cache = Path(cache or tempfile.mkdtemp(prefix="sierra-view-"))
    cache.mkdir(parents=True, exist_ok=True)
    studio = Studio(paths, cache)
    # A viewer served on a LAN address also accepts pages loaded from that address.
    exposed = () if host in LOCAL_HOSTS else (socket.gethostname(),) if host in ("0.0.0.0", "::") else (host,)
    exposed = tuple(h.lower() for h in exposed)
    handler = type("StudioHandler", (Handler,), {"studio": studio, "hosts": LOCAL_HOSTS + exposed})
    server = ThreadingHTTPServer((host, port), handler)
    server.daemon_threads = True
    server.studio = studio
    return server


def serve(paths, host: str = "127.0.0.1", port: int = 8765, open_browser: bool = False):
    cache = Path(tempfile.mkdtemp(prefix="sierra-view-"))
    try:
        try:
            server = make_server(paths, host, port, cache)
        except OSError as error:
            if port != 8765 or error.errno not in (98, 48):
                raise
            # The default port is busy, often with another viewer: take any free one.
            server = make_server(paths, host, 0, cache)
        url = f"http://{host if host not in ('0.0.0.0', '::') else socket.gethostname()}:{server.server_port}/"
        print(f"Big Sky viewer  {url}", flush=True)
        if open_browser:
            webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()
    finally:
        shutil.rmtree(cache, ignore_errors=True)
