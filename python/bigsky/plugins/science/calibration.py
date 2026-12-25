"""North-up wildfire spread and severity validation, calibration and tile scenarios."""

import copy
import math
import os
import subprocess
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import pairwise
from multiprocessing import get_context, parent_process
from operator import itemgetter
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.vrt import WarpedVRT
from scipy import ndimage, sparse, stats

from ... import native
from ...project import find_binary, load_json, save_json
from .fire_truth import dnbr_classes
from .residuals import block_labels, block_mean, colorize_heat, panel_sheet


def _aligned(*arrays):
    if arrays[0].ndim != 2 or any(a.shape != arrays[0].shape for a in arrays):
        raise ValueError("Expected aligned two-dimensional rasters")


def spread_metrics(simulated, perimeter_mask, grid_spacing_m=1.0):
    """Pixel-centre boundaries in metres. Empty surfaces have no defined distance."""
    sim, truth = (np.asarray(a, bool) for a in (simulated, perimeter_mask))
    _aligned(sim, truth)
    spacing = np.broadcast_to(grid_spacing_m, (2,))
    if not (np.isfinite(spacing) & (spacing > 0)).all():
        raise ValueError("Grid spacing must be positive")
    a, b, both = int(sim.sum()), int(truth.sum()), int((sim & truth).sum())
    hausdorff = mean = None
    if a and b:
        x, y = (m ^ ndimage.binary_erosion(m) for m in (sim, truth))
        distances = np.concatenate(
            [
                ndimage.distance_transform_edt(~x, sampling=spacing)[y],
                ndimage.distance_transform_edt(~y, sampling=spacing)[x],
            ]
        )
        hausdorff, mean = float(distances.max()), float(distances.mean())
    elif a == b:
        hausdorff = mean = 0.0
    return {
        "iou": both / (a + b - both) if a + b else 1.0,
        "dice": 2 * both / (a + b) if a + b else 1.0,
        "precision": both / a if a else float(not b),
        "recall": both / b if b else float(not a),
        "burned_area_ratio": a / b if b else None,
        "hausdorff_m": hausdorff,
        "mean_symmetric_surface_distance_m": mean,
    }


def severity_classes(severity):
    """Four reporting classes merge moderate-low and moderate-high at 0.44."""
    classes = dnbr_classes(severity)
    return np.nan_to_num(classes - (classes >= 3), nan=-1).astype(int)


def severity_metrics(simulated, dnbr_severity, mask=None):
    """Compare finite pixel pairs. Confusion matrix rows are truth, columns simulation."""
    sim, truth = map(np.asarray, (simulated, dnbr_severity))
    _aligned(sim, truth)
    valid = np.isfinite(sim) & np.isfinite(truth)
    if mask is not None:
        mask = np.asarray(mask, bool)
        _aligned(valid, mask)
        valid &= mask
    x, y = sim[valid].astype(float), truth[valid].astype(float)
    matrix = np.zeros((4, 4), dtype=int)
    np.add.at(matrix, (severity_classes(truth[valid]), severity_classes(sim[valid])), 1)
    varied = x.size > 1 and np.ptp(x) > 0 and np.ptp(y) > 0
    return {
        "valid_pixels": int(x.size),
        "pearson_r": float(stats.pearsonr(x, y).statistic) if varied else None,
        "spearman_rho": float(stats.spearmanr(x, y).statistic) if varied else None,
        "mae": float(np.abs(x - y).mean()) if x.size else None,
        "rmse": float(np.sqrt(np.mean((x - y) ** 2))) if x.size else None,
        "confusion_matrix": matrix.tolist(),
        "accuracy": float(matrix.trace() / x.size) if x.size else None,
    }


def evaluate_fire_simulation(
    burn_severity, fire_arrival_s, perimeter_mask, dnbr_severity, grid_spacing_m=1.0
):
    """Evaluate aligned arrays or paths to little-endian native .f32 grids.

    Arrival zero is ignition. Include missed pixels inside the observed perimeter
    in severity errors, without rewarding agreement over the unburned background.
    """

    def raster(data):
        if isinstance(data, (str, Path)):
            return np.fromfile(data, dtype="<f4").reshape(perimeter_mask.shape)
        return np.asarray(data)

    severity, arrival = raster(burn_severity), raster(fire_arrival_s)
    _aligned(severity, arrival, perimeter_mask, dnbr_severity)
    burned = np.isfinite(arrival) & (arrival >= 0)
    return {
        **spread_metrics(burned, perimeter_mask, grid_spacing_m),
        **severity_metrics(severity, dnbr_severity, perimeter_mask),
    }


def _config(kind, settings, times_s, options):
    unknown = options.keys() - settings.keys()
    if unknown:
        raise ValueError(f"Unknown {kind} settings: {sorted(unknown)}")
    for key, value in options.items():
        if isinstance(settings[key], bool) != isinstance(value, bool):
            raise TypeError(f"Invalid type for {key}")
    settings.update(options)
    for key, value in settings.items():
        if key in ("ignition_points", "mode", "kind", "inflow_point") or isinstance(value, bool):
            continue
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"Invalid {key}")
        if (
            key
            in (
                "fine_fuel_moisture",
                "spot_probability",
                "sediment_load",
                "hail_fraction",
                "lightning_intensity",
            )
            and value > 1
        ):
            raise ValueError(f"{key} must be a fraction")
        if key in ("grid_spacing_m", "spread_scale") and value == 0:
            raise ValueError(f"{key} must be positive")
    if settings.get("wind_dir_from_deg", 0) >= 360 or settings.get("gust_factor", 1) < 1:
        raise ValueError("Expected wind azimuth in [0,360) and gust factor >= 1")
    if type(settings["seed"]) is not int or settings["seed"] >= 2**64:
        raise ValueError("Expected an unsigned 64-bit seed")
    config = {"kind": kind, kind: settings}
    if times_s is not None:
        times = list(map(float, times_s))
        if (
            not times
            or any(not math.isfinite(t) or t < 0 for t in times)
            or any(b <= a for a, b in pairwise(times))
        ):
            raise ValueError("Expected increasing nonnegative times in seconds")
        config["times_s"] = times
    return config


def _point(point):
    x, y = map(float, point)
    if not math.isfinite(x) or not math.isfinite(y):
        raise ValueError("Expected finite XY coordinates in project metres")
    return [x, y]


def make_wildfire_config(*, ignition_points=(), times_s=None, **options):
    """Ignitions use project XY metres, wind azimuth is clockwise FROM north."""
    settings = {
        "ignition_points": [_point(p) for p in ignition_points],
        "wind_speed_mps": 12.0,
        "wind_dir_from_deg": 285.0,
        "fine_fuel_moisture": 0.06,
        "live_fuel_moisture": 0.85,
        "elapsed_time_s": 1800.0,
        "spot_probability": 0.15,
        "spread_scale": 1.0,
        "severity_scale": 1.0,
        "grid_spacing_m": 2.0,
        "enable_spotting": True,
        "enable_crown_fire": True,
        "enable_structure_burn": True,
        "generate_plume": True,
        "smoke_spacing_m": 0.0,
        "mixing_height_m": 900.0,
        "seed": 42,
    }
    return _config("wildfire", settings, times_s, options)


def make_flood_config(*, mode="riverine", inflow_point=None, times_s=None, **options):
    if mode not in ("riverine", "pluvial", "debris_flow"):
        raise ValueError("Expected riverine, pluvial or debris_flow")
    settings = {
        "mode": mode,
        "rainfall_mm_hr": 75.0,
        "inflow_depth_m": 2.4,
        "duration_s": 900.0,
        "sediment_load": 0.65,
        "grid_spacing_m": 2.0,
        "buildings_block_flow": True,
        "generate_water_mesh": True,
        "seed": 42,
    }
    if inflow_point is not None:
        settings["inflow_point"] = _point(inflow_point)
    config = _config("flood", settings, times_s, options)
    config["flood"]["use_inflow_point"] = inflow_point is not None
    return config


def make_storm_config(*, kind="thunderstorm", times_s=None, **options):
    if kind not in ("thunderstorm", "windstorm", "hailstorm", "blizzard"):
        raise ValueError("Expected thunderstorm, windstorm, hailstorm or blizzard")
    settings = {
        "kind": kind,
        "wind_speed_mps": 24.0,
        "gust_factor": 1.45,
        "wind_dir_from_deg": 270.0,
        "precip_rate_mm_hr": 48.0,
        "duration_s": 1200.0,
        "lightning_intensity": 0.85,
        "hail_fraction": 0.0,
        "grid_spacing_m": 2.0,
        "enable_windthrow": True,
        "enable_puddles": True,
        "seed": 42,
    }
    return _config("storm", settings, times_s, options)


def _waves(dem, ndvi, cfg):
    """Rothermel surface fuels and Anderson ellipse from events_fire.cpp at unit spread.

    NDVI alone cannot resolve structures or crowns. Treat sparse cover as duff
    and vegetated cells as grass, without the native near-IR brightness correction.
    """
    spacing = cfg["grid_spacing_m"]
    south, east = np.gradient(dem, spacing)
    azimuth = math.radians(cfg["wind_dir_from_deg"])
    wx, wy = -math.sin(azimuth), -math.cos(azimuth)
    grass = ndvi > 0.36
    green = np.clip((ndvi - 0.32) / 0.46, 0, 1)
    green = green**2 * (3 - 2 * green)
    load = np.where(grass, 0.482 - 0.235 * green, 0.24)
    depth = np.where(grass, 0.61 - 0.305 * green, 0.085)
    moisture = cfg["fine_fuel_moisture"] + np.where(grass, 0.115, 0.035) * green
    m = np.clip(moisture / np.where(grass, 0.15, 0.25), 0, 1)
    sigma = np.where(grass, 6100, 4400) * 0.3048
    bulk = load / depth
    beta = bulk / 512
    packing = beta / (3.348 * sigma**-0.8189)
    a = 133 * sigma**-0.7913
    gamma = packing**a * np.exp(a * (1 - packing)) / (0.0594 + 495 / sigma**1.5)
    eta = 1 - m * (2.59 - m * (5.11 - 3.52 * m))
    heat = 18600 * load * (1 - 0.0555)
    reaction = gamma * heat * eta * 0.174 * 0.01**-0.19
    xi = np.exp((0.792 + 0.681 * np.sqrt(sigma)) * (beta + 0.1)) / (192 + 0.2595 * sigma)
    sink = bulk * np.exp(-138 / sigma) * (581 + 2594 * moisture)
    r0 = reaction * xi / (60 * sink)

    exponent = 0.02526 * sigma**0.54
    coeff = 7.47 * np.exp(-0.133 * sigma**0.55) * packing ** (-0.715 * np.exp(-0.000359 * sigma))
    midflame = cfg["wind_speed_mps"] * np.where(grass, 0.72, 0.5)
    wind = coeff * (midflame * 60 / 0.3048) ** exponent
    slope = 5.275 * beta**-0.3 * np.hypot(east, south)
    fx, fy = wx * wind + east * slope, wy * wind - south * slope
    phi = np.hypot(fx, fy)
    effective = (phi / coeff) ** (1 / exponent) * 0.3048 / 60
    lb = np.clip(
        0.936 * np.exp(0.2566 * np.minimum(effective, 10))
        + 0.461 * np.exp(-0.1548 * effective)
        - 0.397,
        1,
        8,
    )
    eccentricity = np.sqrt(1 - lb**-2)
    factor = eccentricity / np.maximum(phi, 1e-12)
    head = np.where((m < 1) & (ndvi >= 0), r0 * (1 + phi), 0)
    slow = np.divide(1, head * (1 - eccentricity), out=np.full_like(head, np.inf), where=head > 0)
    energy = heat * (1 - 0.55 * m)
    return slow, fx * factor, fy * factor, energy, head, 1 - m, wx, wy


def _ground(dem, ndvi, cfg):
    """Waves and their directed 16-neighbour travel graph, which spotting does not change."""
    waves = _waves(dem, ndvi, cfg)
    slow, ex, ey = waves[:3]
    rows, cols = dem.shape
    spacing = cfg["grid_spacing_m"]
    index = np.arange(dem.size, dtype=np.int32).reshape(dem.shape)
    sources, targets, costs = [], [], []
    for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1), (1, 2), (1, -2), (2, 1), (2, -1)):
        if dy >= rows or abs(dx) >= cols:
            continue
        i = index[: rows - dy, max(-dx, 0) : cols - max(dx, 0)].ravel()
        j = i + dy * cols + dx
        length = math.hypot(dx, dy)
        for sign in (1, -1):
            dt = (length - sign * (ex * dx - ey * dy)).ravel() * slow.ravel() * spacing
            cost = (dt[i] + dt[j]) / 2
            if dx and dy:
                step = cols if dy == 2 else (1 if dx > 0 else -1)
                middle = dt[i + step] + dt[j - step]
                if length > 2:
                    cost = 0.5 * cost + 0.25 * middle
                else:
                    cost[~np.isfinite(middle)] = np.inf
            valid = np.isfinite(cost)
            sources.append((i if sign == 1 else j)[valid])
            targets.append((j if sign == 1 else i)[valid])
            costs.append(cost[valid].astype("float32"))
    graph = sparse.csr_matrix(
        (np.concatenate(costs), (np.concatenate(sources), np.concatenate(targets))),
        shape=(dem.size, dem.size),
    )
    return waves, graph


def _travel(ground, ignition_rc, cfg):
    """Arrival times and intensities. Spot edges approximate unit-rate firebrands."""
    (slow, ex, ey, energy, head, receptivity, wx, wy), graph = ground
    rows, cols = head.shape
    row, col = ignition_rc
    if not (0 <= row < rows and 0 <= col < cols):
        raise ValueError("Ignition is outside the project grid")
    spacing = cfg["grid_spacing_m"]
    index = np.arange(head.size, dtype=np.int32).reshape(head.shape)
    if cfg["enable_spotting"] and cfg["spot_probability"] and cfg["wind_speed_mps"]:
        rng = np.random.default_rng(cfg["seed"])
        intensity = energy * head
        chance = cfg["spot_probability"] * np.minimum(intensity / 3500, 1) * 0.035 * spacing**2 / 4
        y, x = np.nonzero(rng.random(head.shape) < chance)
        flame = 0.0775 * intensity[y, x] ** 0.46
        flight = 4 * flame * rng.uniform(0.7, 1.8, y.size) / rng.uniform(1.6, 3.5, y.size)
        distance = np.minimum(300, 0.8 * cfg["wind_speed_mps"] * flight) / spacing
        cross = rng.normal(0, 0.11, y.size) * distance
        tx = x + np.rint(wx * distance - wy * cross).astype(int)
        ty = y - np.rint(wy * distance + wx * cross).astype(int)
        keep = (
            (tx >= 0)
            & (tx < cols)
            & (ty >= 0)
            & (ty < rows)
            & (np.maximum(abs(tx - x), abs(ty - y)) > 2)
        )
        i, j = index[y[keep], x[keep]], index[ty[keep], tx[keep]]
        accept = receptivity.ravel()[j]
        land = (rng.random(j.size) < accept) & np.isfinite(slow.ravel()[j])
        cost = flight[keep][land] + rng.uniform(5, 25, land.sum()) / accept[land]
        graph = graph + sparse.csr_matrix((cost, (i[land], j[land])), shape=graph.shape)

    times, parents = sparse.csgraph.dijkstra(
        graph, indices=row * cols + col, return_predecessors=True
    )
    parent = parents.reshape(head.shape)
    dx = index % cols - parent % cols
    dy = parent // cols - index // cols
    length = np.maximum(1, np.hypot(dx, dy))
    norm = np.hypot(dx / length - ex, dy / length - ey)
    rate = np.divide(1, slow * np.maximum(norm, 1e-8), out=np.zeros_like(head), where=parent >= 0)
    rate[row, col] = head[row, col]
    times = times.reshape(head.shape)
    if head[row, col] == 0:
        times[row, col] = np.inf
    return times, rate * energy


def _snapshot(times, intensity, cfg):
    arrival = times / cfg["spread_scale"]
    burned = arrival <= cfg["elapsed_time_s"]
    intensity = intensity * cfg["spread_scale"]
    severity = 0.2 + 0.25 * intensity / (intensity + 1200)
    return np.where(burned, np.minimum(1, severity * cfg["severity_scale"]), 0), np.where(
        burned, arrival, -1
    )


def _inputs(dem, ndvi):
    dem, ndvi = np.asarray(dem, float), np.asarray(ndvi, float)
    _aligned(dem, ndvi)
    if min(dem.shape) < 2 or not np.isfinite(dem).all() or not np.isfinite(ndvi).all():
        raise ValueError("Expected finite DEM and NDVI grids at least 2 by 2")
    return dem, ndvi


def simulate_fire(dem, ndvi, ignition_rc, config):
    """Surface-fire approximation returning severity and arrival seconds (-1 outside)."""
    dem, ndvi = _inputs(dem, ndvi)
    cfg = config["wildfire"]
    return _snapshot(*_travel(_ground(dem, ndvi, cfg), ignition_rc, cfg), cfg)


def _fit_scale(times, truth, elapsed):
    # For fixed fuel moisture and spot edges, all costs scale by 1/spread_scale.
    # Evaluate every distinct reachable perimeter with a single sorted sweep.
    valid = np.isfinite(times)
    arrivals, inside = times[valid], truth[valid]
    order = arrivals.argsort()
    values = arrivals[order]
    ends = np.flatnonzero(np.r_[np.diff(values) > 0, True])
    intersection = np.cumsum(inside[order])[ends]
    scores = intersection / (truth.sum() + ends + 1 - intersection)
    i = ends[scores.argmax()]
    limit = (values[i] + values[i + 1]) / 2 if i + 1 < len(values) else values[i]
    return float(limit / elapsed) if limit > 0 else 1.0


def _severity_gain(simulated, observed):
    """Least-squares multiplier refined on pixels the scaled simulation leaves below saturation."""
    x, y = np.asarray(simulated, float), np.asarray(observed, float)
    keep = np.isfinite(x) & np.isfinite(y)
    x, y = x[keep], y[keep]
    scale = 1.0
    for _ in range(8):
        active = x * scale < 1
        denom = np.sum(x[active] ** 2)
        if not denom:
            break
        scale = float(np.sum(x[active] * y[active]) / denom)
    return max(0.0, scale)


def _fit_spotting(dem, ndvi, ignition_rc, truth, observed, mask, spots, base):
    """Best loss, config, severity and arrival over the spotting choices for one wind and moisture."""
    ground = _ground(dem, ndvi, base)
    best = None
    for spot in spots:
        cfg = dict(base, spot_probability=spot)
        times, intensity = _travel(ground, ignition_rc, cfg)
        if not np.isfinite(times[truth]).any():
            continue
        cfg["spread_scale"] = _fit_scale(times, truth, cfg["elapsed_time_s"])
        raw, arrival = _snapshot(times, intensity, cfg)
        cfg["severity_scale"] = _severity_gain(raw[mask], observed[mask])
        severity = np.minimum(1, raw * cfg["severity_scale"])
        burned = arrival >= 0
        iou = (truth & burned).sum() / (truth | burned).sum()
        loss = 1 - iou + np.sqrt(np.mean((severity[mask] - observed[mask]) ** 2))
        if best is None or loss < best[0]:
            best = loss, cfg, severity, arrival
    return best


def _end_with_parent():
    """Pool workers whose parent is killed would wait for more work forever."""
    Thread(target=lambda: (parent_process().join(), os._exit(1)), daemon=True).start()


def calibrate_wildfire_params(
    dem,
    ndvi,
    ignition_rc,
    perimeter_mask,
    dnbr_severity,
    *,
    config=None,
    out=None,
    grid_spacing_m=20.0,
):
    """Search moisture and spotting, fitting spread by IoU and severity by masked RMSE.

    With no project config the first pixel centre is (0, 0) and Y increases north.
    """
    dem, ndvi = _inputs(dem, ndvi)
    truth, observed = np.asarray(perimeter_mask, bool), np.asarray(dnbr_severity)
    _aligned(dem, truth, observed)
    mask = truth & np.isfinite(observed)
    if not mask.any():
        raise ValueError("No valid severity observations inside the perimeter")
    if config is None:
        config = make_wildfire_config(grid_spacing_m=grid_spacing_m)
    base = config["wildfire"].copy()
    if len(base["ignition_points"]) > 1:
        raise ValueError("Surface calibration requires a single ignition")
    if not base["ignition_points"]:
        y, x = ignition_rc
        spacing = base["grid_spacing_m"]
        base["ignition_points"] = [[x * spacing, -y * spacing]]
    if base["elapsed_time_s"] <= 0:
        raise ValueError("Calibration requires positive elapsed time")
    moisture = dict.fromkeys([base["fine_fuel_moisture"], 0.03, 0.045, 0.06, 0.08, 0.1, 0.12])
    spots = (
        dict.fromkeys([base["spot_probability"], 0.0, 0.35]) if base["enable_spotting"] else [0.0]
    )
    # Sweep wind azimuth around the prior to capture unmodeled wind shifts on real fires.
    wind_dirs = (
        [(base["wind_dir_from_deg"] + delta) % 360.0 for delta in (0.0, -30.0, -15.0, 15.0, 30.0)]
        if base["wind_speed_mps"] > 0
        else [base["wind_dir_from_deg"]]
    )
    choices = [
        dict(base, wind_dir_from_deg=wdir, fine_fuel_moisture=water, severity_scale=1.0)
        for wdir in wind_dirs
        for water in moisture
    ]
    fit = partial(_fit_spotting, dem, ndvi, ignition_rc, truth, observed, mask, list(spots))
    # Processes, because dijkstra holds the GIL for half of the work. Forked, because importing
    # SciPy in each would take longer than a small fit.
    workers = min(len(choices), len(os.sched_getaffinity(0)), 8)
    with ProcessPoolExecutor(workers, get_context("fork"), initializer=_end_with_parent) as pool:
        best = min(filter(None, pool.map(fit, choices)), key=itemgetter(0), default=None)
    if best is None:
        raise ValueError("No observed pixels reachable from ignition with these fuels")
    _, cfg, severity, arrival = best
    fitted = make_wildfire_config(**cfg, times_s=config.get("times_s"))
    metrics = evaluate_fire_simulation(severity, arrival, truth, observed, cfg["grid_spacing_m"])
    if out is not None:
        save_json(Path(out), fitted)
    return fitted, metrics


def _fill_missing(data, name):
    missing = ~np.isfinite(data)
    if missing.all():
        raise ValueError(f"No {name} coverage over the truth grid")
    if missing.any():
        indices = ndimage.distance_transform_edt(
            missing, return_distances=False, return_indices=True
        )
        data = data[tuple(indices)]
    return data


def _project_inputs(workspace, truth_path, *, ignition=None, elapsed_time_s=None, **options):
    """Surrogate inputs on the truth grid: filled DTM and pre-fire NDVI, ignition cell and config."""
    path = Path(truth_path)
    truth = load_json(path)
    folder = path.parent
    if ignition is None:
        point = truth.get("ignition_lonlat")
        if not point or None in point:
            raise ValueError("Specify --ignition X Y in project metres")
        ignition = workspace.project(*point)
    preset = truth.get("preset") or {}
    for key in ("wind_speed_mps", "wind_dir_from_deg"):
        if key in preset:
            options.setdefault(key, preset[key])
    if elapsed_time_s is not None:
        options["elapsed_time_s"] = elapsed_time_s
    dtm = workspace.ingested / "dtm.tif"
    if not dtm.is_file():
        raise ValueError(f"Missing {dtm}. Run sierra ingest {workspace.root} --sources 3dep")
    with rasterio.open(folder / truth["dnbr"]) as src:
        if src.crs != workspace.crs or not math.isclose(*src.res) or src.transform.e >= 0:
            raise ValueError("Expected a north-up, square-pixel truth grid in the project CRS")
        rc = src.index(*(np.add(ignition, workspace.origin)))
        ndvi = src.read(src.descriptions.index("ndvi_pre") + 1)
        with (
            rasterio.open(dtm) as terrain,
            WarpedVRT(
                terrain,
                transform=src.transform,
                crs=src.crs,
                width=src.width,
                height=src.height,
                resampling=Resampling.bilinear,
                dtype="float32",
                nodata=np.nan,
            ) as view,
        ):
            dem = view.read(1)
        config = make_wildfire_config(
            ignition_points=[ignition], grid_spacing_m=src.res[0], **options
        )
    return {
        "dem": _fill_missing(dem, "DEM"),
        "ndvi": _fill_missing(ndvi, "NDVI"),
        "rc": rc,
        "config": config,
        "perimeter": np.load(folder / truth["perimeter_mask"]),
        "severity": np.load(folder / truth["severity"]),
    }


def calibrate_project(workspace, truth_path, out, *, ignition=None, elapsed_time_s=None, **options):
    """Warp the real project DTM to pre-fire NDVI. Fill input gaps only, never truth."""
    inputs = _project_inputs(
        workspace, truth_path, ignition=ignition, elapsed_time_s=elapsed_time_s, **options
    )
    _, metrics = calibrate_wildfire_params(
        inputs["dem"],
        inputs["ndvi"],
        inputs["rc"],
        inputs["perimeter"],
        inputs["severity"],
        config=inputs["config"],
        out=out,
    )
    return {
        "model": "Rothermel surface surrogate",
        "elapsed_time_s": inputs["config"]["wildfire"]["elapsed_time_s"],
        **metrics,
    }


def evaluate_native_fire(tile, config, perimeter_mask, dnbr_severity, *, binary=None):
    """Score one native snapshot against pixel-centred truth covering the same tile bounds."""
    _aligned(perimeter_mask, dnbr_severity)
    bounds = load_json(Path(tile))["bounds_xy"]
    span = np.array([bounds["y_max"] - bounds["y_min"], bounds["x_max"] - bounds["x_min"]])
    # TerrainEventField includes both tile edges and caps the longest axis at 600 samples.
    spacing = max(0.1, config["wildfire"]["grid_spacing_m"], span.max() / 599)
    shape = np.minimum(600, np.ceil(span / spacing).astype(int) + 1)
    indices = [
        np.rint((np.arange(n) + 0.5) * (m - 1) / n).astype(int)
        for m, n in zip(shape, perimeter_mask.shape, strict=True)
    ]
    with TemporaryDirectory() as folder:
        root = Path(folder)
        path = root / "event_config.json"
        save_json(path, make_wildfire_config(**config["wildfire"]))
        subprocess.run(
            [
                binary or find_binary(),
                "--tile",
                tile,
                "--out",
                root,
                "--width",
                "32",
                "--height",
                "32",
                "--spp",
                "1",
                "--no-denoise",
                "--event-config",
                path,
                "--event-export",
                root,
            ],
            check=True,
        )
        # Sample both arrays at the same node so the unburned -1 sentinel never
        # blends into a positive arrival on the other side of the front.
        severity, arrival = (
            np.fromfile(root / name, dtype="<f4").reshape(shape)[np.ix_(*indices)]
            for name in ("burn_severity.f32", "fire_arrival_s.f32")
        )
        return evaluate_fire_simulation(
            severity,
            arrival,
            perimeter_mask,
            dnbr_severity,
            span / perimeter_mask.shape,
        )


# Native sierra_sim ----------------------------------------------------------------

# Calibration runs advance only the surface fire: the fast, deterministic path the
# native solver drives with the scenario wind instead of a coupled air field.
SURFACE_FIRE = {"air": False, "water": False, "structures": False, "render": False}
SIM_FIELDS = ("burn_severity", "fire_arrival_s")
# Search bounds of the native calibration parameters.
MOISTURE_RANGE = (0.01, 0.35)
SCALE_RANGE = (0.02, 50.0)
# The probe run overshoots the prior spread so its arrival field covers the observed perimeter.
PROBE_SPREAD = 3.0


def _bounds(record):
    return (record["x_min"], record["y_min"], record["x_max"], record["y_max"])


def read_fields(folder, names=SIM_FIELDS):
    """``event_summary.json`` with its bounds as (west, south, east, north) and north-up grids by name."""
    folder = Path(folder)
    summary = load_json(folder / "event_summary.json")
    shape = int(summary["rows"]), int(summary["cols"])
    grids = {}
    for name in names:
        values = np.fromfile(folder / f"{name}.f32", dtype="<f4")
        if values.size != shape[0] * shape[1]:
            raise ValueError(f"{name}.f32 does not hold {shape[0]} x {shape[1]} values")
        grids[name] = values.reshape(shape)
    return summary, _bounds(summary["bounds_xy"]), grids


def _inside(bounds, shape, region):
    """Slices of the whole pixels of a north-up grid lying inside ``region``, and their bounds."""
    w, s, e, n = bounds
    rows, cols = shape
    dx, dy = (e - w) / cols, (n - s) / rows
    c0 = max(0, math.ceil((region[0] - w) / dx - 1e-6))
    c1 = min(cols, math.floor((region[2] - w) / dx + 1e-6))
    r0 = max(0, math.ceil((n - region[3]) / dy - 1e-6))
    r1 = min(rows, math.floor((n - region[1]) / dy + 1e-6))
    if c1 <= c0 or r1 <= r0:
        raise ValueError("The truth grid has no whole pixel inside the simulated area")
    return np.s_[r0:r1, c0:c1], (w + c0 * dx, n - r1 * dy, w + c1 * dx, n - r0 * dy)


def _to_truth(severity, arrival, sim_bounds, truth_bounds, shape):
    """Area-average native cells onto truth pixels.

    A pixel burned when at least half its cells did; its arrival is their mean.
    Severity averages every cell, so partly burned pixels read lower, like dNBR.
    Simulations coarser than the truth fall back to the cell at each pixel centre.
    """
    count = shape[0] * shape[1]
    labels = block_labels(severity.shape, sim_bounds, truth_bounds, shape)
    burned = np.isfinite(arrival) & (arrival >= 0)
    fraction = block_mean(burned.astype(float), labels, count)
    mean_severity = block_mean(np.where(np.isfinite(severity), severity, 0), labels, count)
    mean_arrival = block_mean(np.where(burned, arrival, np.nan), labels, count)
    empty = ~np.isfinite(fraction)
    if empty.any():
        w, s, e, n = truth_bounds
        sw, ss, se, sn = sim_bounds
        rows, cols = severity.shape
        index = np.flatnonzero(empty)
        x = w + (index % shape[1] + 0.5) * (e - w) / shape[1]
        y = n - (index // shape[1] + 0.5) * (n - s) / shape[0]
        c = np.clip(np.floor((x - sw) * cols / (se - sw)).astype(int), 0, cols - 1)
        r = np.clip(np.floor((sn - y) * rows / (sn - ss)).astype(int), 0, rows - 1)
        fraction[index] = burned[r, c]
        mean_severity[index] = np.nan_to_num(severity[r, c])
        mean_arrival[index] = np.where(burned[r, c], arrival[r, c], np.nan)
    result = np.where(fraction >= 0.5, np.nan_to_num(mean_arrival), -1)
    return mean_severity.reshape(shape), result.reshape(shape)


def _evaluation_scenario(scenario):
    """The same physics with nothing path-traced and no extra exports."""
    scenario = copy.deepcopy(scenario)
    scenario["render"] = False
    frames = scenario.get("frames") or []
    template = [scenario["frame"]] if isinstance(scenario.get("frame"), dict) else []
    for frame in [*frames, *template]:
        frame["render"] = False
        for key in ("dataset", "export_fields", "raw_reflectance", "flow"):
            frame.pop(key, None)
    for key in ("dataset", "export_fields", "raw_reflectance", "flow"):
        scenario.pop(key, None)
    return scenario


def _run_fields(tile, scenario, folder, timeout=None, batch=None):
    report = native.simulate(
        _evaluation_scenario(scenario), folder / "run", tile, export_fields=folder / "fields", timeout=timeout,
        batch=batch,
    )
    return read_fields(report.fields)


def _evaluate(tile, scenario, perimeter_mask, dnbr_severity, truth_bounds=None, timeout=None, batch=None):
    perimeter = np.asarray(perimeter_mask, bool)
    observed = np.asarray(dnbr_severity, float)
    _aligned(perimeter, observed)
    if truth_bounds is None:
        truth_bounds = _bounds(load_json(Path(tile))["bounds_xy"])
    with TemporaryDirectory(prefix="sierra_sim_eval_") as folder:
        summary, sim_bounds, grids = _run_fields(tile, scenario, Path(folder), timeout, batch)
    window, region = _inside(truth_bounds, perimeter.shape, sim_bounds)
    mask, truth = perimeter[window], observed[window]
    severity, arrival = _to_truth(
        grids["burn_severity"], grids["fire_arrival_s"], sim_bounds, region, mask.shape
    )
    spacing = ((region[3] - region[1]) / mask.shape[0], (region[2] - region[0]) / mask.shape[1])
    metrics = evaluate_fire_simulation(severity, arrival, mask, truth, spacing)
    metrics.update(
        time_s=summary.get("time_s"),
        truth_pixels=list(mask.shape),
        truth_bounds_xy=list(region),
        sim_cells=list(grids["burn_severity"].shape),
        sim_bounds_xy=list(sim_bounds),
    )
    arrays = {"severity": severity, "arrival": arrival, "perimeter": mask, "truth": truth,
              "region": region, "sim_bounds": sim_bounds, **grids}
    return metrics, arrays


def evaluate_sierra_sim(
    tile, scenario, perimeter_mask, dnbr_severity, *, truth_bounds=None, timeout=None
):
    """Run ``sierra_sim`` on a tile and score its final fire state against observations.

    The scenario runs as written but with nothing rendered; ``--export-fields``
    writes ``burn_severity.f32``, ``fire_arrival_s.f32`` and ``event_summary.json``.
    The truth arrays are north-up over ``truth_bounds`` (project XY west, south,
    east, north; default the tile bounds). Truth pixels wholly inside the simulated
    area are scored after area-averaging the native cells onto them.
    """
    metrics, _ = _evaluate(tile, scenario, perimeter_mask, dnbr_severity, truth_bounds, timeout)
    return metrics


def load_truth(workspace, truth_path):
    """Fire-truth record, perimeter mask, dNBR severity and their project-XY bounds."""
    path = Path(truth_path)
    truth = load_json(path)
    with rasterio.open(path.parent / truth["dnbr"]) as src:
        if src.crs != workspace.crs or src.transform.e >= 0 or src.transform.b or src.transform.d:
            raise ValueError("Expected a north-up truth grid in the project CRS")
        ox, oy = workspace.origin
        bounds = (src.bounds.left - ox, src.bounds.bottom - oy, src.bounds.right - ox, src.bounds.top - oy)
    perimeter = np.load(path.parent / truth["perimeter_mask"])
    severity = np.load(path.parent / truth["severity"])
    return truth, perimeter, severity, bounds


def _burn_sheet(path, arrays, title):
    """Observed perimeter and dNBR severity beside the simulated ones, plus their agreement."""
    truth, burned = arrays["perimeter"], arrays["arrival"] >= 0
    agreement = np.zeros((*truth.shape, 3))
    agreement[truth & burned] = (0.30, 0.80, 0.35)
    agreement[burned & ~truth] = (0.95, 0.45, 0.15)
    agreement[truth & ~burned] = (0.25, 0.45, 0.95)
    shown = np.where(burned, arrays["severity"], 0)
    return panel_sheet(
        [
            ("Observed perimeter (NIFC)", np.repeat(truth[..., None], 3, axis=2) * 0.9),
            ("Observed dNBR severity", colorize_heat(arrays["truth"])),
            ("Agreement: both, sim only, observed only", agreement),
            ("sierra_sim burned area", np.repeat(burned[..., None], 3, axis=2) * 0.9),
            ("sierra_sim burn severity", colorize_heat(shown)),
        ],
        path,
        columns=3,
        title=title,
    )


def evaluate_project_sim(
    workspace, tile, scenario, truth_path, *, sim_post_rgb=None, sim_post_cir=None, sim_post_raw=None,
    out=None, timeout=None,
):
    """Score a scenario on a project tile against ``fire_truth.json``.

    Writes ``metrics.json`` and ``sim_vs_truth_burn.png`` to ``out`` (default
    ``residuals/<tile>_sierra_sim``). A simulated post-fire orbital render is
    also compared with the post-fire Sentinel-2 RGB+NIR mosaic.
    """
    from .residuals import residual

    truth, perimeter, severity, bounds = load_truth(workspace, truth_path)
    tile_path = workspace.tile_path(*tile)
    if not tile_path.is_file():
        raise ValueError(f"Missing {tile_path}. Run sierra compile {workspace.root} --tile {tile[0]},{tile[1]}")
    out = Path(out) if out else workspace.root / "residuals" / f"{tile_path.stem}_sierra_sim"
    metrics, arrays = _evaluate(tile_path, scenario, perimeter, severity, bounds, timeout)
    out.mkdir(parents=True, exist_ok=True)
    _burn_sheet(out / "sim_vs_truth_burn.png", arrays, f"{tile_path.stem}: observed vs sierra_sim burn")
    report = {"tile": str(tile_path), "truth": str(truth_path), **metrics, "comparison": "sim_vs_truth_burn.png"}
    if sim_post_rgb:
        if "s2_post_rgbn" not in truth:
            raise ValueError("The fire truth has no post-fire Sentinel-2 mosaic. Rerun sierra event ingest-fire")
        post = residual(
            workspace, tile, sim_post_rgb, sim_post_cir, source="sentinel2",
            ref_tif=Path(truth_path).parent / truth["s2_post_rgbn"], sim_raw=sim_post_raw, out=out / "post_fire",
        )
        report["post_orbital"] = {k: v for k, v in post.items() if k != "patches"}
    save_json(out / "metrics.json", report)
    return report


def infer_ignition_lines(perimeter_mask, bounds, wind_dir_from_deg, *, arrival_s=None, radius=None):
    """Ignition polylines where an observed perimeter crosses the edges of its grid.

    With surrogate ``arrival_s`` (-1 unburned) the fire enters at the burned edge
    pixels it reached within the first fifth of its time on the grid. Otherwise it
    enters along every burned pixel of the edges facing upwind, or of the most
    upwind burned edge. Each contiguous run of entry pixels becomes one segment
    between its end pixel centres in project XY.
    """
    mask = np.asarray(perimeter_mask, bool)
    rows, cols = mask.shape
    w, s, e, n = bounds
    dx, dy = (e - w) / cols, (n - s) / rows
    xs = w + (np.arange(cols) + 0.5) * dx
    ys = n - (np.arange(rows) + 0.5) * dy
    arrival = None if arrival_s is None else np.asarray(arrival_s, float)
    edges = {
        "north": (np.s_[0, :], xs, np.full(cols, ys[0]), (0, 1)),
        "south": (np.s_[-1, :], xs, np.full(cols, ys[-1]), (0, -1)),
        "west": (np.s_[:, 0], np.full(rows, xs[0]), ys, (-1, 0)),
        "east": (np.s_[:, -1], np.full(rows, xs[-1]), ys, (1, 0)),
    }
    azimuth = math.radians(wind_dir_from_deg)
    upwind = (math.sin(azimuth), math.cos(azimuth))
    touched = {name: edge for name, edge in edges.items() if mask[edge[0]].any()}
    if not touched:
        return []
    entry = {}
    if arrival is not None and (reached := mask & (arrival >= 0)).any():
        border = np.zeros_like(reached)
        for index, *_ in touched.values():
            border[index] = reached[index]
        if border.any():
            start = arrival[border].min()
            limit = start + 0.2 * max(arrival[reached].max() - start, 1.0)
            early = reached & (arrival <= limit)
            entry = {name: early[edge[0]] for name, edge in touched.items() if early[edge[0]].any()}
    if not entry:
        facing = {name: edge[3][0] * upwind[0] + edge[3][1] * upwind[1] for name, edge in touched.items()}
        selected = [name for name, value in facing.items() if value > 0.25] or [max(facing, key=facing.get)]
        entry = {name: mask[touched[name][0]] for name in selected}
    radius = float(radius if radius is not None else 0.75 * max(dx, dy))
    lines = []
    for name, pixels in entry.items():
        _, x, y, _ = touched[name]
        burned = np.r_[False, pixels, False].astype(int)
        starts = np.flatnonzero(np.diff(burned) == 1)
        ends = np.flatnonzero(np.diff(burned) == -1) - 1
        for a, b in zip(starts, ends, strict=True):
            lines.append({"points": [[float(x[a]), float(y[a])], [float(x[b]), float(y[b])]], "radius": radius})
    return lines


def _surrogate_prior(workspace, truth_path, ignition):
    """Rothermel surrogate fit on the whole truth grid and its arrival field, or the reason it failed."""
    try:
        inputs = _project_inputs(workspace, truth_path, ignition=ignition)
        fitted, metrics = calibrate_wildfire_params(
            inputs["dem"], inputs["ndvi"], inputs["rc"], inputs["perimeter"], inputs["severity"],
            config=inputs["config"],
        )
        _, arrival = simulate_fire(inputs["dem"], inputs["ndvi"], inputs["rc"], fitted)
    except ValueError as error:
        return {"model": "Rothermel surface surrogate", "error": str(error)}, None, None
    keys = ("wind_speed_mps", "wind_dir_from_deg", "fine_fuel_moisture", "spread_scale", "severity_scale",
            "elapsed_time_s")
    prior = {"model": "Rothermel surface surrogate", **{k: fitted["wildfire"][k] for k in keys},
             "iou": metrics["iou"], "rmse": metrics["rmse"]}
    return prior, fitted["wildfire"], arrival


def _loss(metrics):
    return 1 - metrics["iou"] + 0.25 * (metrics["rmse"] if metrics["rmse"] is not None else 1.0)


def _post_gain_score(metrics, arrays, severity_scale):
    """Score a run after fitting its closed-form severity multiplier on observed burned pixels."""
    observed = arrays["perimeter"] & np.isfinite(arrays["truth"])
    if not observed.any():
        return _loss(metrics), float(severity_scale)
    gain = _severity_gain(arrays["severity"][observed], arrays["truth"][observed])
    scaled = float(np.clip(severity_scale * gain, *SCALE_RANGE))
    effective = scaled / severity_scale if severity_scale > 0 else 1.0
    rmse = math.sqrt(float(np.mean((np.minimum(1, arrays["severity"][observed] * effective) - arrays["truth"][observed]) ** 2)))
    return float(1 - metrics["iou"] + 0.25 * rmse), scaled


def _fit_probe(arrays, duration_s, probe_spread):
    """Spread and severity scales predicted from one overshooting run.

    Native arrival times scale with 1/spread_scale, so the observed perimeter fixes
    the arrival threshold at the final time. Returns None if nothing observed burned.
    """
    arrival = arrays["fire_arrival_s"]
    labels = block_labels(arrival.shape, arrays["sim_bounds"], arrays["region"], arrays["perimeter"].shape)
    inside = labels > 0
    times = np.where(arrival >= 0, arrival, np.inf)[inside]
    truth = arrays["perimeter"].ravel()[labels[inside] - 1]
    if not np.isfinite(times[truth]).any():
        return None
    ratio = _fit_scale(times, truth, duration_s)
    spread = float(np.clip(probe_spread * ratio, *SCALE_RANGE))
    burned = np.where(inside, np.where(arrival >= 0, arrival, np.inf) <= ratio * duration_s, False)
    count = arrays["perimeter"].size
    fraction = block_mean(burned.astype(float), labels, count).reshape(arrays["perimeter"].shape)
    predicted = fraction >= 0.5
    severity = block_mean(np.where(burned, arrays["burn_severity"], 0), labels, count)
    severity = severity.reshape(predicted.shape)
    mask = arrays["perimeter"] & np.isfinite(arrays["truth"])
    gain = _severity_gain(severity[mask], arrays["truth"][mask])
    union = (predicted | arrays["perimeter"]).sum()
    iou = (predicted & arrays["perimeter"]).sum() / union if union else 1.0
    rmse = math.sqrt(np.mean((np.minimum(1, severity[mask] * gain) - arrays["truth"][mask]) ** 2)) if mask.any() else 1.0
    return spread, float(np.clip(gain, *SCALE_RANGE)), float(1 - iou + 0.25 * rmse)


def _crossing_time(arrival, perimeter, entering):
    """Surrogate seconds for the fire to cross the tile, padded and bounded to 10 min..2 h."""
    if arrival is None or not (reached := perimeter & (arrival >= 0)).any():
        return None
    span = arrival[reached].max() - (arrival[reached].min() if entering else 0)
    return float(np.clip(1.1 * span, 600, 7200))


def calibrate_sierra_sim(
    workspace,
    tile_path,
    truth_path,
    out_scenario,
    *,
    duration_s=None,
    surface_spacing=4.0,
    dt=2.0,
    gsd=0.30,
    ignition=None,
    timeout=None,
):
    """Calibrate the compiled ``sierra_sim`` fire against an observed perimeter and dNBR on one tile.

    1. The Rothermel surrogate, fitted on the whole truth grid from the recorded
       ignition, gives wind direction and fuel moisture priors and arrival times.
       A fire starting outside the tile enters along inferred ``ignition_lines``.
    2. Surface-fire ``sierra_sim`` runs (no air, water, structures or rendering)
       refine wind direction, fine fuel moisture, spread and severity scale,
       minimising 1 - IoU + severity RMSE. Each wind and moisture pair runs once
       with overshooting spread; the predicted best pairs run again to confirm.
    3. ``out_scenario`` is written ready to render: a pre-fire orbital frame, the
       active fire with smoke, thermal and an oblique view, and a ``post_fire``
       orbital frame with raw reflectance for comparison with post-fire imagery.
       ``calibration_metrics.json`` and ``sim_vs_truth_burn.png`` go beside it.
    """
    tile_path, truth_path, out_scenario = Path(tile_path), Path(truth_path), Path(out_scenario)
    if not tile_path.is_file():
        raise ValueError(f"Missing tile {tile_path}")
    if not (surface_spacing > 0 and dt > 0 and gsd > 0):
        raise ValueError("Surface spacing, time step and GSD must be positive")
    truth, perimeter, severity, truth_bounds = load_truth(workspace, truth_path)
    tile_bounds = _bounds(load_json(tile_path)["bounds_xy"])
    window, region = _inside(truth_bounds, perimeter.shape, tile_bounds)
    if not perimeter[window].any():
        raise ValueError("The observed perimeter does not reach this tile")

    if ignition is None and (point := truth.get("ignition_lonlat")) and None not in point:
        ignition = workspace.project(*point)
    prior, surrogate, arrival = _surrogate_prior(workspace, truth_path, ignition)
    if surrogate is None:
        preset = {k: v for k, v in (truth.get("preset") or {}).items() if k in ("wind_speed_mps", "wind_dir_from_deg")}
        surrogate = make_wildfire_config(**preset)["wildfire"]
    arrival_tile = None if arrival is None else arrival[window]
    w, s, e, n = tile_bounds
    if ignition is not None and w <= ignition[0] <= e and s <= ignition[1] <= n:
        start = {"ignitions": [{"x": float(ignition[0]), "y": float(ignition[1]), "radius": 2 * surface_spacing}]}
        mode = "point"
    else:
        lines = infer_ignition_lines(
            perimeter[window], region, surrogate["wind_dir_from_deg"], arrival_s=arrival_tile,
            radius=max(surface_spacing, 0.5 * (region[2] - region[0]) / perimeter[window].shape[1]),
        )
        start = {"ignition_lines": lines}
        mode = "edge_lines"
    if duration_s is None:
        duration_s = _crossing_time(arrival_tile, perimeter[window], mode == "edge_lines") or 1800.0
    if not duration_s > 0:
        raise ValueError("Duration must be positive")
    base = {
        "seed": 42,
        "surface_spacing": surface_spacing,
        "dt": dt,
        **SURFACE_FIRE,
        "wind_speed_mps": float(surrogate["wind_speed_mps"]),
        **start,
        "frames": [{"name": "final", "advance": duration_s}],
    }
    history = []

    def trial(wind_dir_from_deg, fine_fuel_moisture, spread_scale, severity_scale):
        params = {
            "wind_dir_from_deg": round(float(wind_dir_from_deg) % 360, 3),
            "fine_fuel_moisture": round(float(np.clip(fine_fuel_moisture, *MOISTURE_RANGE)), 4),
            "spread_scale": round(float(np.clip(spread_scale, *SCALE_RANGE)), 4),
            "severity_scale": round(float(np.clip(severity_scale, *SCALE_RANGE)), 4),
        }
        metrics, arrays = _evaluate(
            tile_path, {**base, **params}, perimeter, severity, truth_bounds, timeout, batch
        )
        loss = _loss(metrics)
        history.append({**params, "loss": loss, "iou": metrics["iou"], "rmse": metrics["rmse"]})
        return loss, params, metrics, arrays

    winds = [surrogate["wind_dir_from_deg"] + d for d in (0, -15, 15, -30, 30)] if surrogate["wind_speed_mps"] else [
        surrogate["wind_dir_from_deg"]]
    moisture = surrogate["fine_fuel_moisture"]
    moistures = list(dict.fromkeys(round(float(np.clip(m, *MOISTURE_RANGE)), 4)
                                   for m in (moisture, 0.6 * moisture, 1.5 * moisture)))
    predictions = []
    probe_candidates = []
    with native.SimBatch() as batch:
        for wind in winds:
            for water in moistures:
                _, params, metrics, arrays = trial(wind, water, PROBE_SPREAD, 1.0)
                score, gain = _post_gain_score(metrics, arrays, params["severity_scale"])
                probe_candidates.append((score, params["wind_dir_from_deg"], water, params["spread_scale"], gain))
                if fit := _fit_probe(arrays, duration_s, PROBE_SPREAD):
                    spread, fit_gain, predicted = fit
                    predictions.append((predicted, params["wind_dir_from_deg"], water, spread, fit_gain))
        if not predictions:
            raise ValueError("sierra_sim burned none of the observed perimeter from this ignition")
        predictions.sort()
        probe_candidates.sort()
        shortlist = list(predictions[:3])
        top_probe = probe_candidates[0]
        if not any(
            abs(c[1] - top_probe[1]) < 1e-3 and abs(c[2] - top_probe[2]) < 1e-4 and abs(c[3] - top_probe[3]) < 0.05
            for c in shortlist
        ):
            shortlist.append(top_probe)
        best = min((trial(*candidate[1:]) for candidate in shortlist), key=lambda r: r[0])
        loss, params, metrics, arrays = best
        observed = arrays["perimeter"] & np.isfinite(arrays["truth"])
        gain = _severity_gain(arrays["severity"][observed], arrays["truth"][observed])
        if abs(gain - 1) > 0.02:
            refined = trial(**{**params, "severity_scale": params["severity_scale"] * gain})
            best = min(best, refined, key=lambda r: r[0])
    loss, params, metrics, arrays = best

    active = round(duration_s / 2, 3)
    scenario = {
        "schema_version": 1,
        "seed": base["seed"],
        "surface_spacing": surface_spacing,
        "dt": dt,
        # The rendered run couples air for the smoke plume. Spread was fitted without it.
        "air": True,
        "water": False,
        "structures": True,
        "wind_speed_mps": base["wind_speed_mps"],
        **params,
        "gsd": gsd,
        "spp": 16,
        "frames": [
            {"name": "pre_fire", "advance": 0, "view": "orbital", "raw_reflectance": True},
            {"name": "active_fire", "advance": active, **start, "views": ["orbital", "oblique"], "thermal": True},
            {"name": "post_fire", "advance": round(duration_s - active, 3), "view": "orbital",
             "post_fire": True, "raw_reflectance": True},
        ],
    }
    save_json(out_scenario, scenario)
    folder = out_scenario.parent
    _burn_sheet(folder / "sim_vs_truth_burn.png", arrays, f"{tile_path.stem}: observed vs calibrated sierra_sim")
    report = {
        "model": "sierra_sim surface fire",
        "tile": str(tile_path),
        "truth": str(truth_path),
        "scenario": str(out_scenario),
        "comparison": "sim_vs_truth_burn.png",
        "duration_s": duration_s,
        "surface_spacing_m": surface_spacing,
        "dt_s": dt,
        "physics": {k: v for k, v in SURFACE_FIRE.items() if k != "render"},
        "ignition": {"mode": mode, **start},
        "parameters": {"wind_speed_mps": base["wind_speed_mps"], **params},
        "loss": loss,
        "metrics": metrics,
        "prior": prior,
        "runs": len(history),
        "history": history,
    }
    save_json(folder / "calibration_metrics.json", report)
    return report
