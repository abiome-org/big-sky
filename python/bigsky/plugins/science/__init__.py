"""Unified Big Sky science plugin:
  - Wildfire ground-truth ingestion, Rothermel/sim calibration, and evaluation
  - NAIP & Sentinel-2 residual / change comparison
  - Survey optics MTF calibration, footprint registration, and Ward building grouping
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from ... import native
from ...project import ProjectWorkspace, load_json, save_json

# Every command registers this plugin, so its numerical modules are imported where they are used.


def _tile(value):
    parts = tuple(map(int, value.split(",")))
    if len(parts) != 2:
        raise argparse.ArgumentTypeError("Expected tx,ty")
    return parts


def _emit(args, report, *lines):
    if getattr(args, "json", False):
        print(json.dumps(native.jsonable(report), indent=2, allow_nan=False))
    else:
        for line in lines:
            if line:
                print(line)


def _truth_dates(truth, source):
    dates = {}
    for stage in ("pre", "post"):
        if source == "sentinel2":
            scenes = truth.get(f"{stage}_scenes") or []
            first = scenes[0] if scenes and isinstance(scenes[0], dict) else {}
            dt = first.get("acquired") or first.get("datetime")
            if not dt and (window := truth.get(f"{stage}_window")):
                dt = window[-1] if stage == "pre" else window[0]
        else:
            info = (truth.get("naip") or {}).get(f"naip_{stage}") or {}
            scenes = info.get("scenes") or []
            first = scenes[0] if scenes and isinstance(scenes[0], dict) else {}
            dt = info.get("acquired") or info.get("datetime") or first.get("acquired") or first.get("datetime")
        dates[stage] = dt
    return dates


def _handle_residual(args):
    from . import residuals

    p = ProjectWorkspace(args.directory)
    report = residuals.residual(
        p, args.tile, args.sim, args.sim_cir, source=args.source, ref_tif=args.ref_tif, sim_raw=args.sim_raw
    )
    print(json.dumps({k: v for k, v in report.items() if k != "patches"}, indent=2))
    print(p.root / "residuals" / p.tile_path(*args.tile).stem / "metrics.json")


def _handle_event(args):
    from . import calibration, fire_truth, residuals

    project = ProjectWorkspace(args.directory)
    folder = project.root / "events"
    if args.action == "ingest-fire":
        result = fire_truth.ingest_fire_truth(
            project,
            args.fire,
            pre_window=args.pre_window,
            post_window=args.post_window,
            naip=args.naip,
            mtbs=not args.no_mtbs,
        )
        print(f"{result['incident']['acres']:,.1f} acres | {result['coverage']:.1%} paired coverage")
        print(folder / "fire_truth/fire_truth.json")
        return

    truth_path = getattr(args, "truth", None) or folder / "fire_truth/fire_truth.json"
    if args.action == "calibrate-sim":
        report = calibration.calibrate_sierra_sim(
            project,
            project.tile_path(*args.tile),
            truth_path,
            args.out,
            duration_s=args.duration,
            surface_spacing=args.surface_spacing,
            dt=args.dt,
            gsd=args.gsd,
            ignition=args.ignition,
        )
        m, p = report["metrics"], report["parameters"]
        _emit(
            args,
            report,
            f"IoU {m['iou']:.3f} | severity RMSE {m['rmse'] if m['rmse'] is not None else float('nan'):.3f} | "
            f"{report['runs']} sierra_sim runs | ignition {report['ignition']['mode']}",
            ", ".join(f"{k} {v:g}" for k, v in p.items()),
            str(args.out),
            str(args.out.parent / "calibration_metrics.json"),
            str(args.out.parent / report["comparison"]),
        )
        return

    if args.action == "evaluate-sim":
        report = calibration.evaluate_project_sim(
            project,
            args.tile,
            load_json(args.scenario),
            truth_path,
            sim_post_rgb=args.sim_post_rgb,
            sim_post_cir=args.sim_post_cir,
            sim_post_raw=args.sim_post_raw,
        )
        out_folder = project.root / "residuals" / f"{project.tile_path(*args.tile).stem}_sierra_sim"
        post = report.get("post_orbital")
        _emit(
            args,
            report,
            f"IoU {report['iou']:.3f} | Dice {report['dice']:.3f} | severity r "
            f"{report['pearson_r'] if report['pearson_r'] is not None else float('nan'):.3f}",
            f"Post-fire Sentinel-2 RGB MAE {post['rgb_mae']:.4f} | SSIM {post['ssim']:.3f}" if post else None,
            str(out_folder / "metrics.json"),
            str(out_folder / report["comparison"]),
        )
        return

    if args.action == "compare-change":
        truth = load_json(truth_path) if truth_path.is_file() else {}
        dates = _truth_dates(truth, args.source)
        real = {}
        for stage in ("pre", "post"):
            path = getattr(args, f"real_{stage}")
            if path is None:
                if args.source == "sentinel2":
                    name = truth.get(f"s2_{stage}_rgbn")
                else:
                    name = (truth.get("naip") or {}).get(f"naip_{stage}", {}).get("path")
                if not name:
                    raise ValueError(f"No {stage}-fire {args.source} mosaic in {truth_path}; pass --real-{stage}")
                path = truth_path.parent / name
            else:
                dates[stage] = None
            real[stage] = path
        report = residuals.compare_orbital_change(
            project,
            args.tile,
            args.sim_pre,
            args.sim_post,
            real["pre"],
            real["post"],
            source=args.source,
            sim_pre_cir=args.sim_pre_cir,
            sim_post_cir=args.sim_post_cir,
            sim_pre_raw=args.sim_pre_raw,
            sim_post_raw=args.sim_post_raw,
            pre_date=dates["pre"],
            post_date=dates["post"],
        )
        for warning in report.get("warnings", []):
            sys.stderr.write(f"warning: {warning}\n")
        out_folder = project.root / "residuals" / f"{project.tile_path(*args.tile).stem}_change"
        delta = report["delta_ndvi"]
        r = delta["pearson_r"]
        _emit(
            args,
            report,
            f"NDVI change r {r if r is not None else float('nan'):.3f} | MAE {delta['mae']:.3f} | "
            f"post RGB MAE {report['post_summary']['rgb_mae']:.4f} | post SSIM {report['post_summary']['ssim']:.3f}",
            str(out_folder / "change_metrics.json"),
            str(out_folder / report["sheet"]),
        )
        return

    options = {}
    if args.wind_speed is not None:
        options["wind_speed_mps"] = args.wind_speed
    if args.wind_dir is not None:
        options["wind_dir_from_deg"] = args.wind_dir
    if args.action == "calibrate-fire":
        out = args.out or folder / "event_config.json"
        metrics = calibration.calibrate_project(
            project,
            truth_path,
            out,
            ignition=args.ignition,
            elapsed_time_s=args.time,
            **options,
        )
        print(json.dumps(metrics, indent=2, allow_nan=False))
        print(out)
        return

    options.update(times_s=args.times, grid_spacing_m=args.grid_spacing, seed=args.seed)
    if args.time is not None:
        options["elapsed_time_s" if args.kind == "wildfire" else "duration_s"] = args.time
    if args.ignition:
        options["ignition_points"] = [args.ignition]
    if args.mode is not None:
        options["kind" if args.kind == "storm" else "mode"] = args.mode
    if args.rain is not None:
        options["precip_rate_mm_hr" if args.kind == "storm" else "rainfall_mm_hr"] = args.rain
    build = {
        "wildfire": calibration.make_wildfire_config,
        "flood": calibration.make_flood_config,
        "storm": calibration.make_storm_config,
    }
    save_json(args.out, build[args.kind](**options))
    print(args.out)


class SciencePlugin:
    name = "science"

    def register_cli(self, commands):
        compare = commands.add_parser(
            "residual",
            help="Compare a north-up tile render with aligned NAIP or Sentinel-2.",
            description="Compare a north-up tile render with aligned NAIP or Sentinel-2.",
        )
        compare.add_argument("directory", type=Path, metavar="DIR")
        compare.add_argument("--tile", type=_tile, required=True, metavar="TX,TY")
        compare.add_argument("--sim", type=Path, required=True, help="North-up orbital RGB PNG of the tile")
        compare.add_argument("--sim-cir", type=Path, help="Matching CIR PNG; its red channel is NIR")
        compare.add_argument(
            "--sim-raw",
            type=Path,
            metavar="RGB.f32",
            help="Raw <name>_orbital_rgb.f32 (and its _nir.f32) for linear reflectance; Sentinel-2 only",
        )
        compare.add_argument("--source", choices=["naip", "sentinel2"], default="naip")
        compare.add_argument("--ref-tif", type=Path, metavar="FILE.tif")

        event = commands.add_parser(
            "event", help="Ingest observations, fit wildfire parameters or build a scenario."
        )
        actions = event.add_subparsers(dest="action", required=True)

        truth = actions.add_parser("ingest-fire", help="Get NIFC and pre/post Sentinel-2 observations.")
        truth.add_argument("directory", type=Path, metavar="DIR")
        truth.add_argument("--fire", required=True, help="calwood_2020, marshall_2021, camp_2018 or incident name")
        truth.add_argument("--pre-window", nargs=2, metavar=("START", "END"))
        truth.add_argument("--post-window", nargs=2, metavar=("START", "END"))
        truth.add_argument("--naip", action="store_true")
        truth.add_argument("--no-mtbs", action="store_true")

        sim_fit = actions.add_parser("calibrate-sim", help="Calibrate sierra_sim fire on one tile.")
        sim_fit.add_argument("--duration", type=float, metavar="SECONDS")
        sim_fit.add_argument("--surface-spacing", type=float, default=4.0, metavar="M")
        sim_fit.add_argument("--dt", type=float, default=2.0, metavar="SECONDS")
        sim_fit.add_argument("--gsd", type=float, default=0.30, metavar="M")
        sim_fit.add_argument("--ignition", type=float, nargs=2, metavar=("X", "Y"))

        sim_eval = actions.add_parser("evaluate-sim", help="Score a sierra_sim scenario against fire truth.")
        sim_eval.add_argument("--scenario", type=Path, required=True, metavar="SCENARIO.json")
        sim_eval.add_argument("--sim-post-rgb", type=Path, metavar="PNG")
        sim_eval.add_argument("--sim-post-cir", type=Path, metavar="PNG")
        sim_eval.add_argument("--sim-post-raw", type=Path, metavar="RGB.f32")

        change = actions.add_parser("compare-change", help="Compare simulated and observed pre/post-fire change.")
        for stage in ("pre", "post"):
            change.add_argument(f"--sim-{stage}", type=Path, required=True, metavar="RGB.png")
            change.add_argument(f"--sim-{stage}-cir", type=Path, metavar="CIR.png")
            change.add_argument(f"--sim-{stage}-raw", type=Path, metavar="RGB.f32")
            change.add_argument(f"--real-{stage}", type=Path, metavar="FILE.tif")
        change.add_argument("--source", choices=["sentinel2", "naip"], default="sentinel2")

        for action in (sim_fit, sim_eval, change):
            action.add_argument("directory", type=Path, metavar="DIR")
            action.add_argument("--tile", type=_tile, required=True, metavar="TX,TY")
            action.add_argument("--truth", type=Path)
            action.add_argument("--json", action="store_true")
        sim_fit.add_argument("--out", type=Path, required=True, metavar="SCENARIO.json")

        fit = actions.add_parser("calibrate-fire", help="Fit spread and severity using the 3DEP DTM.")
        fit.add_argument("--truth", type=Path)

        make = actions.add_parser("make-config", help="Write a tile event scenario.")
        make.add_argument("--kind", required=True, choices=["wildfire", "flood", "storm"])
        make.add_argument("--mode")
        make.add_argument("--rain", type=float, metavar="MM_HR")
        make.add_argument("--times", type=lambda s: list(map(float, s.split(","))), metavar="S1,S2,...")
        make.add_argument("--grid-spacing", type=float, default=2, metavar="M")
        make.add_argument("--seed", type=int, default=42)
        for action in (fit, make):
            action.add_argument("directory", type=Path, metavar="DIR")
            action.add_argument("--out", type=Path, required=action is make)
            action.add_argument("--wind-speed", type=float, metavar="M_S")
            action.add_argument("--wind-dir", type=float, metavar="FROM_DEG")
            action.add_argument("--time", type=float, metavar="SECONDS")
            action.add_argument("--ignition", type=float, nargs=2, metavar=("X", "Y"))

        return {"residual": _handle_residual, "event": _handle_event}

    def pre_analyze(self, project, rasters, osm):
        from . import optics

        dark, sensor, edge_count = optics.calibrate(rasters.files["naip"])
        registration = optics.register_buildings(rasters, osm["buildings"])
        return {
            "dark_rgbnir": dark,
            "sensor": sensor,
            "edge_samples": edge_count,
            "footprint_registration": registration,
        }

    def post_analyze(self, project, rasters, buildings, photos, profile):
        from . import grouping

        groups = grouping.group_buildings(buildings, photos, project.root)
        grouping.contact_sheets(rasters, buildings, groups, photos)
        profile["groups"] = len(groups)


PLUGIN = SciencePlugin()

__all__ = ["PLUGIN", "SciencePlugin"]
