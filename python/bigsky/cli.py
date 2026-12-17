"""Command-line operations on a Big Sky project or asset."""

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

from . import native, plugins
from .ingest import SOURCES, ingest
from .native import NativeError, RenderSettings, Source
from .project import ProjectWorkspace, load_json


NEGATIVE_LIST = re.compile(r"^-[\d.][^,]*(,[^,]+)+$")


class UsageError(Exception):
    def __init__(self, parser, message):
        super().__init__(message)
        self.parser = parser


class _Parser(argparse.ArgumentParser):
    """Raises usage errors so ``main`` can report them as text or JSON."""

    def error(self, message):
        raise UsageError(self, message)


def _csv(value):
    values = [v.strip() for v in value.split(",") if v.strip()]
    if not values:
        raise argparse.ArgumentTypeError("Expected a comma-separated list")
    return list(dict.fromkeys(values))


def _bbox(value):
    parts = tuple(map(float, value.split(",")))
    if len(parts) != 4:
        raise argparse.ArgumentTypeError("Expected west,south,east,north")
    return parts


def _tile(value):
    parts = tuple(map(int, value.split(",")))
    if len(parts) != 2:
        raise argparse.ArgumentTypeError("Expected tx,ty")
    return parts


def _source(value):
    try:
        return Source.parse(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError(str(error)) from None


def _numbers(count, label):
    def parse(value):
        parts = tuple(map(float, value.split(",")))
        if len(parts) != count:
            raise argparse.ArgumentTypeError(f"Expected {label}")
        return parts

    return parse


def _assignment(value):
    key, _, setting = value.partition("=")
    if not key or not setting:
        raise argparse.ArgumentTypeError("Expected NAME=VALUE")
    return key, setting


def _operation(value):
    from .blender_bridge import operation

    try:
        return operation(json.loads(value))
    except (json.JSONDecodeError, ValueError, TypeError) as error:
        raise argparse.ArgumentTypeError(f"Invalid operation {value}: {error}") from None


def _script(value):
    from .blender_bridge import Script

    if not Path(value).is_file():
        raise argparse.ArgumentTypeError(f"No script {value}")
    return Script(str(Path(value).resolve()))


SOURCE_HELP = "Plugin name, .so/.glb/.gltf/.obj/.ply asset, tile .json, or terrain:SPAN_M[:RESOLUTION]"
OPERATION_HELP = (
    'Blender operation as JSON, applied in order, e.g. \'{"op":"stroke","center":[0,0],"radius":8,'
    '"strength":3}\'. Operations: subdivide (levels, simple), displace (strength, scale, along), '
    "smooth (factor, iterations), decimate (ratio), uv_unwrap (angle_limit_deg), "
    "stroke (center, radius, strength, hardness, along=z|normal), script (path)"
)
SCRIPT_HELP = "bpy script run with objects bound to the edited meshes; runs in order with --op (repeatable)"


def _blender_ops(sub):
    sub.add_argument("--op", type=_operation, action="append", help=OPERATION_HELP)
    sub.add_argument("--script", dest="op", type=_script, action="append", metavar="FILE.py", help=SCRIPT_HELP)


def _sky_options(sub):
    sub.add_argument("--atmo-preset", metavar="NAME", help="Atmosphere preset, e.g. alpine, rural, golden, cloudy")
    sub.add_argument("--clouds", type=float, metavar="COVER", help="Liquid cloud coverage, 0..1")
    sub.add_argument("--cirrus", type=float, metavar="TAU", help="Ice cloud optical depth")
    sub.add_argument("--cloud-od", type=float, metavar="TAU", help="Cumulus core optical depth")
    sub.add_argument("--cloud-base", type=float, metavar="M", help="Cloud base height in metres")


def _sky(args) -> dict:
    flags = (
        ("--clouds", args.clouds),
        ("--cirrus", args.cirrus),
        ("--cloud-od", args.cloud_od),
        ("--cloud-base", args.cloud_base),
    )
    return {
        "atmo_preset": args.atmo_preset,
        "cloud_args": [a for flag, v in flags if v is not None for a in (flag, f"{v:g}")],
    }


def _scene_options(sub, layers=True):
    if layers:
        sub.add_argument(
            "--layer",
            type=Path,
            action="append",
            default=[],
            metavar="FILE",
            help="Replay a .sierra_sculpt.json (repeatable, in order)",
        )
    sub.add_argument("--seed", type=int)
    sub.add_argument(
        "--param", type=_assignment, action="append", default=[], metavar="NAME=VALUE", help="Numeric asset parameter"
    )


def _render_options(sub, width=640, height=480, spp=16):
    sub.add_argument("--width", type=int, default=width)
    sub.add_argument("--height", type=int, default=height)
    sub.add_argument("--spp", type=int, default=spp)
    sub.add_argument("--sun-elev", type=float, metavar="DEG")
    sub.add_argument("--sun-azim", type=float, metavar="DEG", help="Degrees from +X toward +Y")


def _camera_options(sub):
    sub.add_argument("--cam-pos", type=_numbers(3, "X,Y,Z"), metavar="X,Y,Z")
    sub.add_argument("--cam-look", type=_numbers(3, "X,Y,Z"), metavar="X,Y,Z")
    sub.add_argument("--vfov", type=float, default=38, metavar="DEG")
    sub.add_argument("--exposure", type=float, metavar="EV")


def _json_option(sub):
    sub.add_argument("--json", action="store_true", help="Print a machine-readable report")


def build_parser():
    cli = _Parser(prog="sierra", description="Prepare, sculpt, simulate and render Big Sky scenes.")
    commands = cli.add_subparsers(dest="command", required=True)

    def command(name, help_text):
        sub = commands.add_parser(name, help=help_text, description=help_text)
        sub.add_argument("directory", type=Path, metavar="DIR")
        return sub

    init = command("init-project", "Create a project workspace for a WGS84 bounding box.")
    init.add_argument("--bbox", type=_bbox, required=True, metavar="WEST,SOUTH,EAST,NORTH")
    init.add_argument("--name")
    init.add_argument("--tile-size", type=float, default=512, metavar="METRES")

    fetch = command("ingest", "Download project observations or import a local photo folder.")
    fetch.add_argument(
        "--sources",
        type=_csv,
        default=SOURCES,
        help=", ".join(SOURCES) + ". Optional regional_dem or lidar (requires bigsky[lidar]).",
    )
    fetch.add_argument("--street-dir", type=Path, help="Use local photos or GeoJSON for the street source")
    fetch.add_argument("--lidar-dir", type=Path, help="Read georeferenced LAS or LAZ files for the lidar source")

    analyze_cmd = command("analyze", "Measure structures and vegetation from ingested survey data.")
    analyze_cmd.add_argument("--knowledge-dir", type=Path)

    apply = command("apply-observations", "Merge assignments by ID or replace surveyed power lines.")
    apply.add_argument("file", type=Path)

    compile_cmd = command("compile", "Write native tile JSON and little-endian rasters.")
    compile_cmd.add_argument(
        "--tile", type=lambda value: None if value == "all" else _tile(value), metavar="all|TX,TY"
    )
    compile_cmd.add_argument(
        "--pass",
        dest="detail_pass",
        choices=["massing", "materials", "detail", "micro"],
        default="micro",
    )

    dataset = command("dataset", "Render the project with sierra_tile and merge dataset annotations.")
    dataset.add_argument("--out", type=Path, required=True)
    dataset.add_argument("--views", type=_csv, default=["orbital", "oblique"])
    dataset.add_argument("--presets", type=_csv, default=["alpine", "inversion", "smoke", "cloudy"])
    dataset.add_argument("--gsd", type=float, default=0.30)
    dataset.add_argument("--spp", type=int, default=48)
    dataset.add_argument("--atcor", metavar="FRACTION|MIN..MAX", help="Haze correction fraction or range for orbital views")
    dataset.add_argument("--color-profile", choices=["natural", "maxar", "maxar-pan"], help="Look of orbital views")
    dataset.add_argument("--lens-profile", type=Path, help="Calibration JSON for perspective views")

    sculpt = commands.add_parser(
        "sculpt",
        help="Replay sculpt layers on a source, then export, capture or render it.",
    )
    sculpt.add_argument("source", type=_source, metavar="SOURCE", help=SOURCE_HELP)
    _scene_options(sculpt)
    sculpt.add_argument("--export", type=Path, metavar="FILE", help="GLB, glTF + BIN, OBJ + MTL or PLY")
    sculpt.add_argument("--crop", type=_numbers(4, "X0,Y0,X1,Y1"), metavar="X0,Y0,X1,Y1")
    sculpt.add_argument("--terrain-only", action="store_true", help="Export just the editable DEM surface")
    sculpt.add_argument("--no-curves", action="store_true", help="Omit strand geometry on export")
    sculpt.add_argument("--no-ground", action="store_true", help="Omit the inspection ground or tile terrain")
    sculpt.add_argument("--ascii", action="store_true", help="Write ASCII PLY")
    sculpt.add_argument("--capture-terrain", type=Path, metavar="MESH")
    sculpt.add_argument("--save-layer", type=Path, metavar="FILE")
    sculpt.add_argument("--binary", action="store_true")
    sculpt.add_argument("--render", type=Path, metavar="FILE.png")
    sculpt.add_argument("--nir", type=Path, metavar="FILE.png")
    _render_options(sculpt)
    _camera_options(sculpt)
    _sky_options(sculpt)
    _json_option(sculpt)

    simulate = commands.add_parser(
        "simulate",
        help="Run coupled air, water, fire and structure physics with sierra_sim.",
    )
    simulate.add_argument("scenario", metavar="SCENARIO", help="Scenario .json, or - for standard input")
    simulate.add_argument("--out", type=Path, required=True)
    simulate.add_argument("--source", type=_source, help="Tile .json or asset plugin (default: procedural terrain)")
    simulate.add_argument("--layer", type=Path, action="append", default=[], metavar="FILE")
    simulate.add_argument("--video", type=Path, metavar="FILE.mp4")
    simulate.add_argument("--fps", type=float, default=12)
    _json_option(simulate)

    inspect_cmd = commands.add_parser("inspect", help="Render views and channels of a source into one contact sheet.")
    inspect_cmd.add_argument("source", type=_source, metavar="SOURCE", help=SOURCE_HELP)
    inspect_cmd.add_argument("--out", type=Path, required=True)
    _scene_options(inspect_cmd)
    _render_options(inspect_cmd, 480, 360, 16)
    _sky_options(inspect_cmd)
    _json_option(inspect_cmd)

    bridge = commands.add_parser("blender", help="Round-trip scenes through Blender, headless.")
    steps = bridge.add_subparsers(dest="action", required=True)
    export = steps.add_parser("export", help="Write scene.blend, GLBs and bridge_manifest.json.")
    export.add_argument("source", type=_source, metavar="SOURCE", help=SOURCE_HELP)
    export.add_argument("--out", type=Path, required=True, help="Bridge folder")
    export.add_argument("--crop", type=_numbers(4, "X0,Y0,X1,Y1"), metavar="X0,Y0,X1,Y1")
    export.add_argument("--curves", action="store_true")
    _scene_options(export)
    _json_option(export)

    edit = steps.add_parser("edit", help="Apply Blender operations to a bridge, .blend or .glb.")
    edit.add_argument("target", type=Path, metavar="TARGET")
    _blender_ops(edit)
    edit.add_argument("--collection", choices=["Terrain", "SculptTarget"])
    edit.add_argument("--export", type=Path, metavar="FILE.glb")
    _json_option(edit)

    load = steps.add_parser("import", help="Turn Blender edits into a sculpt layer.")
    load.add_argument("folder", type=Path, metavar="DIR")
    load.add_argument("--out", type=Path, required=True, metavar="LAYER.json")
    load.add_argument("--edited", type=Path, metavar="FILE")
    _json_option(load)

    trip = steps.add_parser("roundtrip", help="Export, edit, import and render before and after.")
    trip.add_argument("source", type=_source, metavar="SOURCE", help=SOURCE_HELP)
    trip.add_argument("--out", type=Path, required=True, help="Bridge folder")
    _blender_ops(trip)
    trip.add_argument("--crop", type=_numbers(4, "X0,Y0,X1,Y1"), metavar="X0,Y0,X1,Y1")
    trip.add_argument("--curves", action="store_true")
    trip.add_argument("--render", type=Path, metavar="FILE.png")
    trip.add_argument("--nir", type=Path, metavar="FILE.png")
    _scene_options(trip)
    _render_options(trip)
    _camera_options(trip)
    _sky_options(trip)
    _json_option(trip)

    view = commands.add_parser(
        "view", aliases=["studio"], help="Open renders, sequences, tiles and assets in a local viewer."
    )
    view.add_argument("paths", type=Path, nargs="*", metavar="PATH")
    view.add_argument("--host", default="127.0.0.1")
    view.add_argument("--port", type=int, default=8765)
    view.add_argument("--open", action="store_true")

    plugin_handlers = plugins.register_cli(commands)
    return cli, plugin_handlers


def parser():
    cli, _ = build_parser()
    return cli


def _settings(args, **overrides):
    camera = None
    if args.cam_pos or args.cam_look:
        if not (args.cam_pos and args.cam_look):
            raise ValueError("Use --cam-pos and --cam-look together")
        camera = native.Camera(args.cam_pos, args.cam_look, args.vfov)
    return RenderSettings(
        width=args.width,
        height=args.height,
        spp=args.spp,
        camera=camera,
        sun_elevation=args.sun_elev,
        sun_azimuth=args.sun_azim,
        exposure_ev=getattr(args, "exposure", None),
        **overrides,
    )


def _plain_settings(args):
    return RenderSettings(
        width=args.width, height=args.height, spp=args.spp, sun_elevation=args.sun_elev, sun_azimuth=args.sun_azim
    )


def _emit(args, report, *lines):
    if args.json:
        print(json.dumps(native.jsonable(report), indent=2, allow_nan=False))
    else:
        for line in lines:
            if line:
                print(line)


def _sculpt(args):
    report = native.sculpt(
        args.source,
        layers=args.layer,
        seed=args.seed,
        params=dict(args.param),
        export=args.export,
        crop=args.crop,
        terrain_only=args.terrain_only,
        curves=not args.no_curves,
        ground=not args.no_ground,
        ascii_ply=args.ascii,
        capture_terrain=args.capture_terrain,
        save_layer=args.save_layer,
        binary_patches=args.binary,
        render=args.render,
        nir=args.nir,
        settings=_settings(args),
        **_sky(args),
    )
    lo, hi = report.bounds.min, report.bounds.max
    _emit(
        args,
        report,
        f"{report.asset_name or report.source}  bounds {lo} to {hi}",
        *(str(p) for p in (report.export, report.captured_layer, report.render, report.nir) if p),
    )


def _simulate(args):
    text = sys.stdin.read() if args.scenario == "-" else Path(args.scenario).read_text(encoding="utf8")
    report = native.simulate(
        json.loads(text), args.out, args.source, layers=args.layer, video=args.video, fps=args.fps
    )
    _emit(
        args,
        report,
        *(f"{f.name}  t={f.time_s:g} s" for f in report.frames),
        str(report.sequence),
        str(report.video) if report.video else None,
    )


def _inspect(args):
    report = native.inspect(
        args.source,
        args.out,
        layers=args.layer,
        seed=args.seed,
        params=dict(args.param),
        settings=_plain_settings(args),
        **_sky(args),
    )
    _emit(args, report, str(report.sheet))


def _blender(args):
    from . import blender_bridge as bridge

    if args.action == "export":
        report = bridge.export_to_blender(
            args.source,
            args.out,
            layers=args.layer,
            crop=args.crop,
            seed=args.seed,
            params=dict(args.param),
            curves=args.curves,
        )
        _emit(args, report, str(report.blend))
    elif args.action == "edit":
        report = bridge.headless_sculpt_op(args.target, args.op, collection=args.collection, export=args.export)
        _emit(
            args,
            report,
            f"{report.collection}: {report.objects} meshes edited",
            str(report.export) if report.export else None,
        )
    elif args.action == "import":
        report = bridge.import_from_blender(args.folder, args.out, edited=args.edited)
        _emit(args, report, f"{report.edits} edits", str(report.layer))
    else:
        report = bridge.roundtrip(
            args.source,
            args.out,
            args.op,
            layers=args.layer,
            crop=args.crop,
            seed=args.seed,
            params=dict(args.param),
            curves=args.curves,
            settings=_settings(args),
            render=args.render,
            nir=args.nir,
            **_sky(args),
        )
        _emit(
            args,
            report,
            f"{report.edits} edits, {report.changed_fraction:.1%} of pixels changed",
            str(report.layer),
            str(report.before),
            str(report.after),
            str(report.nir) if report.nir else None,
        )


def _view(args):
    from .studio.server import serve

    serve(args.paths or [Path.cwd()], host=args.host, port=args.port, open_browser=args.open)


SCENE_COMMANDS = {
    "sculpt": _sculpt,
    "simulate": _simulate,
    "inspect": _inspect,
    "blender": _blender,
    "view": _view,
    "studio": _view,
}


def run(args, plugin_handlers=None):
    if plugin_handlers and args.command in plugin_handlers:
        plugin_handlers[args.command](args)
        return
    if handler := SCENE_COMMANDS.get(args.command):
        handler(args)
        return
    if args.command == "init-project":
        p = ProjectWorkspace.create(args.directory, args.bbox, args.name, args.tile_size)
        print(f"{p.root}  |  {p.crs}  |  {p.grid.shape[0]} × {p.grid.shape[1]} tiles")
        return
    p = ProjectWorkspace(args.directory)
    if args.command == "ingest":
        ingest(p, args.sources, args.street_dir, args.lidar_dir)
    elif args.command == "analyze":
        from .analysis import analyze

        print(json.dumps(analyze(p, args.knowledge_dir), indent=2))
    elif args.command == "apply-observations":
        from .analysis.tiles import apply_observations

        apply_observations(p, load_json(args.file))
        print(p.observations / "assignments.json")
    elif args.command == "compile":
        from .analysis.tiles import compile_tiles

        for path in compile_tiles(p, args.tile, args.detail_pass):
            print(path)
    elif args.command == "dataset":
        from .sim2data.exporter import export

        print(
            export(
                p,
                args.out,
                args.views,
                args.presets,
                args.gsd,
                args.spp,
                args.lens_profile,
                args.atcor,
                args.color_profile,
            )
        )


def _fail(message: str, as_json: bool, status: int, parser=None):
    if as_json:
        print(json.dumps({"error": message}))
    else:
        usage = parser.format_usage() if parser else ""
        sys.stderr.write(f"{usage}{parser.prog if parser else 'sierra'}: error: {message}\n")
    sys.exit(status)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    for i in range(len(argv) - 2, -1, -1):
        if argv[i].startswith("--") and "=" not in argv[i] and NEGATIVE_LIST.match(argv[i + 1]):
            argv[i : i + 2] = [f"{argv[i]}={argv[i + 1]}"]
    as_json = "--json" in argv
    cli, plugin_handlers = build_parser()
    try:
        args = cli.parse_args(argv)
        if args.command == "blender" and args.action in ("edit", "roundtrip") and not args.op:
            raise UsageError(None, f"blender {args.action} needs at least one --op or --script")
    except UsageError as error:
        _fail(str(error), as_json, 2, error.parser)
    try:
        run(args, plugin_handlers)
    except (OSError, ValueError, TypeError, NativeError, subprocess.CalledProcessError) as error:
        _fail(str(error), as_json, 1)


if __name__ == "__main__":
    main()
