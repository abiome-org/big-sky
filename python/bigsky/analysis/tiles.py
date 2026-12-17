"""Resolve reviewed observations and emit native Big Sky world tiles."""

import hashlib
import math
from pathlib import Path

import numpy as np
import rasterio
from rasterio.features import rasterize
from rasterio.windows import Window
from rasterio.windows import from_bounds as window_from_bounds
from scipy import ndimage as ndi
from shapely import LineString, Point, Polygon, STRtree, box, get_coordinates

from ..project import load_json, save_json
from . import material_spectra, number, roof_tint, solar, spectral
from .rasters import Patch, Rasters
from .streets import streetscape
from .utilities import Utilities, reviewed_network

PASSES = ("massing", "materials", "detail", "micro")
FIELDS = {
    "eave_height_m",
    "ridge_height_m",
    "roof_type",
    "roof_azimuth_deg",
    "roof_material",
    "roof_tint",
    "roof_nir_scale",
    "wall_material",
    "wall_tint",
    "trim_material",
    "has_solar_panels",
    "has_chimney",
    "window_ratio",
    "stories",
}
TREE_FIELDS = {
    "species_id", "height_m", "crown_radius_m", "crown_aspect", "crown_azimuth_deg",
    "health", "tint", "nir_scale",
}


def _validate(fields, allowed):
    if not isinstance(fields, dict) or not fields.keys() <= allowed:
        raise ValueError(f"Expected assignments from {sorted(allowed)}")
    for key, value in fields.items():
        if key == "roof_type":
            ok = value in ("gable", "flat", "hip", "shed")
        elif key.endswith("_material") or key == "species_id":
            ok = isinstance(value, str) and value.strip()
        elif key == "tint" or key.endswith("_tint"):
            ok = (
                isinstance(value, list)
                and len(value) == 3
                and all(type(v) in (int, float) and 0 <= v < math.inf for v in value)
            )
        elif key.startswith("has_"):
            ok = isinstance(value, bool)
        elif key == "stories":
            ok = type(value) is int and value > 0
        else:
            ok = type(value) in (int, float) and math.isfinite(value)
            if key in ("window_ratio", "health"):
                ok = ok and 0 <= value <= 1
            elif key.endswith("nir_scale"):
                ok = ok and value >= 0
            elif key == "crown_aspect":
                ok = ok and value >= 1
            elif not key.endswith("_azimuth_deg"):
                ok = ok and value > 0
        if not ok:
            raise ValueError(f"Invalid {key}: {value!r}")


def _resolve(buildings, trees, overrides, materials):
    targets = {
        "groups": {str(b["group_id"]) for b in buildings},
        "buildings": {str(b["instance_id"]) for b in buildings},
        "vegetation": {str(t["instance_id"]) for t in trees},
    }
    for scope, entries in overrides.items():
        if not isinstance(entries, dict) or not entries.keys() <= targets[scope]:
            raise ValueError(f"Unknown or invalid {scope} IDs")
        for fields in entries.values():
            _validate(fields, TREE_FIELDS if scope == "vegetation" else FIELDS)
    for b in buildings:
        for scope, key in (("groups", "group_id"), ("buildings", "instance_id")):
            fields = overrides.get(scope, {}).get(str(b[key]), {})
            if "roof_material" in fields:
                b["roof_tint"], b["roof_nir_scale"] = roof_tint(
                    b["roof_reflectance"], materials.get(fields["roof_material"])
                )
            if "wall_material" in fields:
                b["wall_material_source"] = "review"
            b.update(fields)
        if b["roof_type"] == "flat":
            b["ridge_height_m"] = b["eave_height_m"]
        elif b["ridge_height_m"] < b["eave_height_m"]:
            raise ValueError(f"Ridge below eave on building {b['instance_id']}")
    for t in trees:
        t.update(overrides.get("vegetation", {}).get(str(t["instance_id"]), {}))
        if ("crown_aspect" in t) != ("crown_azimuth_deg" in t):
            raise ValueError("Crown aspect and azimuth must be specified together")


def _observations(project):
    buildings = load_json(project.observations / "structures.json")
    trees = load_json(project.observations / "vegetation.json")
    # Never silently apply a group pass after reanalysis changes its membership.
    identities = [(b["instance_id"], b["group_id"], b["osm_id"]) for b in buildings]
    identities.extend((t["instance_id"], t["x"], t["y"]) for t in trees)
    fingerprint = hashlib.sha256(repr(identities).encode()).hexdigest()
    path = project.observations / "assignments.json"
    assignments = load_json(path) if path.exists() else {}
    profile = load_json(project.observations / "site_profile.json")
    materials = material_spectra(Path(profile["knowledge_dir"])) if profile["knowledge_dir"] else {}
    if profile["ground_rgbnir"] is None:
        profile["ground_rgbnir"] = materials.get("sierra_soil")
    return buildings, trees, fingerprint, assignments, profile, materials


def apply_observations(project, updates):
    buildings, trees, fingerprint, old, _, materials = _observations(project)
    if not isinstance(updates, dict) or not updates.keys() <= {"groups", "buildings", "vegetation", "power_lines"}:
        raise ValueError("Expected groups, buildings, vegetation or power_lines")
    assignments = old.get("overrides", {}) if old.get("fingerprint") == fingerprint else {}
    # Survey coordinates are independent of generated instance/group IDs.
    lines = updates.get("power_lines", old.get("power_lines", []))
    reviewed_network(lines)
    for scope, entries in updates.items():
        if scope == "power_lines":
            continue
        if not isinstance(entries, dict):
            raise TypeError(f"Expected a mapping of {scope} IDs")
        for i, fields in entries.items():
            _validate(fields, TREE_FIELDS if scope == "vegetation" else FIELDS)
            saved = assignments.setdefault(scope, {}).setdefault(i, {})
            if "roof_material" in fields:
                saved.pop("roof_tint", None)
                saved.pop("roof_nir_scale", None)
            saved.update(fields)
    _resolve(buildings, trees, assignments, materials)
    save_json(
        project.observations / "assignments.json",
        {"fingerprint": fingerprint, "overrides": assignments, "power_lines": lines},
    )


def _linear(feature, water):
    tags = feature["tags"]
    fields = {"instance_id": feature["instance_id"], "points_xy": feature["points_xy"]}
    if water:
        return dict(
            **fields, width_m=number(tags.get("width"), 3.5), depth_m=number(tags.get("depth"), 0.6)
        )
    highway = tags["highway"]
    pedestrian = highway in ("footway", "steps", "pedestrian", "sidewalk")
    narrow = pedestrian or highway in ("cycleway", "path")
    driveway = tags.get("service") == "driveway" or highway == "driveway"
    lanes = number(tags.get("lanes"), 1 if narrow or driveway or highway == "service" else 2)
    material = {
        "concrete": "driveway_concrete",
        "paving_stones": "driveway_concrete",
        "asphalt": "asphalt_weathered",
        "gravel": "gravel_road",
        "dirt": "sierra_soil",
        "unpaved": "gravel_road",
    }.get(tags.get("surface"), "driveway_concrete" if pedestrian or driveway else "asphalt_weathered")
    return dict(
        **fields,
        road_class=highway,
        **{k: tags[k] for k in ("name", "sidewalk", "curb", "parking") if k in tags},
        material=material,
        width_m=number(tags.get("width"), 1.8 if narrow else lanes * 3.5),
        has_centerline=lanes >= 2 and highway not in ("residential", "service", "unclassified"),
    )


def _road_tint(road, rasters, dark, materials):
    reference = materials.get(road["material"])
    if reference is None:
        return
    line = LineString(road["points_xy"]).intersection(box(*rasters.project.grid.bounds))
    if line.length == 0:
        return
    # One estimate per OSM way keeps roads crossing tile boundaries consistent.
    xy = get_coordinates(line.segmentize(max(rasters.naip_gsd, line.length / 256)))
    utm = xy + rasters.project.origin
    samples = spectral.reflectance(list(rasters.files["naip"].sample(utm)), dark)
    take = np.isfinite(samples).all(axis=1) & (spectral.luminance(samples) > 0.055)
    take &= spectral.ndvi(samples[:, 0], samples[:, 3]) < 0.14
    height = np.full(len(utm), np.nan)
    for layer in ("lidar_top", "dsm", "hag"):
        missing = ~np.isfinite(height)
        if layer in rasters.files and missing.any():
            z = np.array(list(rasters.files[layer].sample(utm[missing])))[:, 0]
            if layer != "hag":
                z -= np.array(list(rasters.files["dtm"].sample(utm[missing])))[:, 0]
            height[missing] = z
    take &= ~np.isfinite(height) | (height < 0.8)
    samples = samples[take]
    if len(samples) >= 3:
        samples = samples[spectral.sunlit(samples)]
        road["road_tint"], road["road_nir_scale"] = spectral.tint(
            np.median(samples, axis=0), reference, 0.6, 3.5
        )


def _surfaces(patch, roads, waterways, areas):
    def ribbon(feature):
        return LineString(feature["points_xy"]).buffer(feature["width_m"] / 2)

    def mask(shapes):
        if not shapes:
            return np.zeros(patch.shape, bool)
        return rasterize(shapes, out_shape=patch.shape, transform=patch.transform).astype(bool)

    channels = [ribbon(f) for f in waterways]
    water = []
    paving = []
    for feature in areas:
        tags = feature["tags"]
        shape = Polygon(feature["footprint_xy"], feature.get("holes_xy"))
        if tags.get("natural") == "water" or tags.get("leisure") == "swimming_pool":
            water.append(shape)
        elif (tags.get("amenity") == "parking" or tags.get("leisure") == "pitch") and tags.get(
            "surface"
        ) in ("concrete", "paving_stones", "concrete:plates"):
            paving.append(shape)
    return mask([ribbon(f) for f in roads]), mask(water), mask(paving), mask(channels)


def _vertex_grid(rasters, bounds, spacing):
    w, s, e, n = bounds
    cols, rows = math.ceil((e - w) / spacing) + 1, math.ceil((n - s) / spacing) + 1
    dx, dy = (e - w) / (cols - 1), (n - s) / (rows - 1)
    # Include both outer vertices and a physical rim for interpolation across tiles.
    rim = math.ceil(16 / spacing)
    extent = (
        w - (rim + 0.5) * dx,
        s - (rim + 0.5) * dy,
        e + (rim + 0.5) * dx,
        n + (rim + 0.5) * dy,
    )
    shape = (rows + 2 * rim, cols + 2 * rim)
    return Patch(rasters, extent, shape=shape), np.s_[rim:-rim, rim:-rim]


def _texture_grid(rasters, bounds):
    # Keep each native detector sample at its measured pixel centre. Adjacent
    # tiles share the two centres bracketing a seam, even at fractional GSD.
    src = rasters.files["naip"]
    window = window_from_bounds(*rasters.project.utm_bounds(bounds), transform=src.transform)
    dx, dy = src.res
    x0 = math.floor(window.col_off - 0.5)
    y0 = math.floor(window.row_off - 0.5)
    x1 = math.ceil(window.col_off + window.width - 0.5)
    y1 = math.ceil(window.row_off + window.height - 0.5)
    rim = math.ceil(16 / min(dx, dy))
    shape = y1 - y0 + 1 + 2 * rim, x1 - x0 + 1 + 2 * rim
    left, bottom, right, top = src.window_bounds(Window(x0 - rim, y0 - rim, *shape[::-1]))
    x, y = rasters.project.origin
    extent = left - x, bottom - y, right - x, top - y
    return Patch(rasters, extent, shape=shape), np.s_[rim:-rim, rim:-rim]


def _terrain(rasters, bounds, profile, path, content, areas):
    grid, core = _vertex_grid(rasters, bounds, 1)
    dem = grid.read("dtm")
    invalid = ~np.isfinite(dem)
    if invalid.all():
        raise ValueError(f"No DEM coverage for {path.stem}")
    if invalid.any():
        dem = dem[
            tuple(ndi.distance_transform_edt(invalid, return_distances=False, return_indices=True))
        ]
    dy_dem, dx_dem = -grid.transform.e, grid.transform.a
    dz_dy_south, dz_dx = np.gradient(dem, dy_dem, dx_dem)
    slope = np.hypot(dz_dy_south, dz_dx)[core]
    dz_dy = -dz_dy_south[core]
    dz_dx = dz_dx[core]
    topo = solar.slope_light(dz_dx, dz_dy, profile["atmosphere"])
    dem = dem[core]
    detail, core = _texture_grid(rasters, bounds)
    hag = detail.height(detail.read("dtm"))
    buildings = rasters.mask(detail.bounds, detail.shape)
    roads, water, paving, channels = _surfaces(detail, content["roads"], content["waterways"], areas)
    albedo = spectral.ground_prior(
        detail.read("naip", nearest=True),
        profile["dark_rgbnir"],
        buildings | (hag > 1.2) | channels,
        rasters.naip_gsd,
        water=water,
        background=profile["ground_rgbnir"],
        line_spread=profile["sensor"].get("line_spread"),
    )[core]
    rows, cols = albedo.shape[:2]
    x, y = detail.x[core[1]], detail.y[core[0]]
    coords = np.meshgrid((bounds[3] - y) / dy_dem, (x - bounds[0]) / dx_dem, indexing="ij")
    slope = ndi.map_coordinates(slope, coords, order=1, mode="nearest")
    topo_hr = ndi.map_coordinates(topo, coords, order=1, mode="nearest")[..., None]
    albedo = np.clip(albedo / topo_hr, 0.01, 0.95).astype("float32", copy=False)
    labels = spectral.landcover(
        albedo,
        hag[core],
        buildings[core],
        roads[core],
        np.degrees(np.arctan(slope)),
        water[core],
        paving[core],
    )
    # The ground prior fills occluded pixels from nearby *ground* samples.
    # Under a high canopy, allow a turf understory only where that evidence
    # survives the fill and no mapped surface competes for the same ground.
    understory = (hag[core] > 1.2) & ~(buildings | roads | water | paving)[core]
    labels[understory & (spectral.ndvi(albedo[..., 0], albedo[..., 3]) > 0.10)] = 3
    # The channel ribbon is the refracting surface. The lowered terrain
    # underneath is the bed, even where a lake polygon overlaps the stream.
    labels[channels[core]] = 1
    folder = path.with_suffix("")
    folder.mkdir(parents=True, exist_ok=True)
    dem.astype("<f4", copy=False).tofile(folder / "dem.f32")
    albedo.astype("<f4", copy=False).tofile(folder / "albedo_rgbnir.f32")
    labels.tofile(folder / "landcover.u8")
    return {
        "rows": dem.shape[0],
        "cols": dem.shape[1],
        "dem_f32": f"{path.stem}/dem.f32",
        "bounds_xy": {"x_min": x[0], "y_min": y[-1], "x_max": x[-1], "y_max": y[0]},
        "albedo_rgbnir_f32": f"{path.stem}/albedo_rgbnir.f32",
        "albedo_rows": rows,
        "albedo_cols": cols,
        "albedo_blend": 0.94,
        "landcover_u8": f"{path.stem}/landcover.u8",
        "landcover_rows": rows,
        "landcover_cols": cols,
        "default_ground_material": "sierra_soil",
        "cliff_rock_material": "sierra_granite",
        "cliff_slope_deg": 34,
    }


def _regional_dem(project):
    source = project.ingested / "regional_dem.tif"
    if not source.exists():
        return {}
    with rasterio.open(source) as src:
        t = src.transform
        if src.crs != project.crs or t.b or t.d or t.a <= 0 or t.e >= 0:
            raise ValueError("Regional DEM must be north-up in the project CRS")
        dem = src.read(1, masked=True).filled(np.nan)
        west, north = src.xy(0, 0)
        east, south = src.xy(src.height - 1, src.width - 1)
    invalid = ~np.isfinite(dem)
    if invalid.all():
        raise ValueError("Empty regional DEM")
    if invalid.any():
        dem = dem[tuple(ndi.distance_transform_edt(invalid, return_distances=False, return_indices=True))]
    x, y = project.origin
    project.tiles.mkdir(parents=True, exist_ok=True)
    dem.astype("<f4", copy=False).tofile(project.tiles / "regional_dem.f32")
    return {"regional_dem": {
        "dem_f32": "regional_dem.f32", "rows": dem.shape[0], "cols": dem.shape[1],
        "bounds_xy": dict(x_min=west - x, y_min=south - y, x_max=east - x, y_max=north - y),
    }}


def compile_tiles(project, tile=None, detail_pass="micro"):
    buildings, trees, fingerprint, saved, profile, materials = _observations(project)
    if saved and saved["fingerprint"] != fingerprint:
        raise ValueError("Analysis changed. Review IDs and reapply observations before compiling.")
    _resolve(buildings, trees, saved.get("overrides", {}), materials)
    osm = load_json(project.ingested / "osm.json")
    config = project.config
    georef = {k: config[k] for k in ("origin_lat", "origin_lon", "crs")}
    georef["datum_elevation_m"] = profile["datum_elevation_m"]
    records = {
        "buildings": [
            {
                k: b[k]
                for k in sorted(FIELDS | {
                    "ground_z", "group_id", "instance_id", "footprint_xy", "roof_units",
                    "building_use", "wall_material_source",
                })
            }
            for b in buildings
        ],
        "vegetation": trees,
        "roads": [_linear(f, False) for f in osm["roads"]],
        "waterways": [_linear(f, True) for f in osm["waterways"]],
    }
    indexes = {
        "buildings": STRtree([Polygon(b["footprint_xy"]) for b in buildings]),
        "vegetation": STRtree([Point(t["x"], t["y"]) for t in trees]),
    }
    for key in ("roads", "waterways"):
        indexes[key] = STRtree([LineString(f["points_xy"]) for f in records[key]])
    passes = {
        name: i <= PASSES.index(detail_pass)
        for i, name in enumerate(("massing", "materials", "architectural_detail", "micro_detail"))
    }
    areas = STRtree([Polygon(f["footprint_xy"]) for f in osm["landuse"]])
    paths = []
    regional = _regional_dem(project)
    with Rasters(project, buildings) as rasters:
        measured_roads = set()
        utilities = Utilities(rasters, osm, trees, saved.get("power_lines", []))
        props = streetscape(records, rasters, profile, utilities, buildings, osm["landuse"])
        for tx, ty in project.grid if tile is None else [tile]:
            bounds = project.grid.tile_bounds(tx, ty)
            path = project.tile_path(tx, ty)
            region = box(*bounds)
            content = {
                key: [records[key][i] for i in sorted(index.query(region, predicate="intersects"))]
                for key, index in indexes.items()
            }
            for road in content["roads"]:
                if road["instance_id"] not in measured_roads:
                    _road_tint(road, rasters, profile["dark_rgbnir"], materials)
                    measured_roads.add(road["instance_id"])
            save_json(
                path,
                dict(
                    schema_version=1,
                    tile_id=path.stem,
                    seed=42 + ty * project.grid.shape[0] + tx,
                    georef=georef,
                    bounds_xy=dict(zip(("x_min", "y_min", "x_max", "y_max"), bounds, strict=False)),
                    terrain=_terrain(
                        rasters,
                        bounds,
                        profile,
                        path,
                        content,
                        [osm["landuse"][i] for i in areas.query(region)],
                    ),
                    detail_passes=passes,
                    **regional,
                    **content,
                    props=[v for v in props if region.covers(Point(v["x"], v["y"]))],
                    **utilities.intersect(region),
                    atmosphere=profile["atmosphere"],
                    sensor={
                        "profile": "naip",
                        **{
                            k: v for k, v in (profile.get("sensor") or {}).items()
                            if k in ("display_black_dn", "display_gamma") and profile.get("edge_samples", 0) >= 64
                        },
                        "altitude_m": profile["datum_elevation_m"] + 4500.0,
                    },
                ),
            )
            paths.append(path)
    return paths
