"""Resolve reviewed observations and emit native Big Sky world tiles."""

import hashlib
import math
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import rasterio
import shapely
from rasterio.features import rasterize
from rasterio.transform import from_origin
from rasterio.warp import Resampling, reproject
from rasterio.windows import Window
from rasterio.windows import from_bounds as window_from_bounds
from scipy import ndimage as ndi
from shapely import LineString, Point, Polygon, STRtree, box, get_coordinates

from ..procgen.catalog import CATALOG
from ..procgen.contract import RegionContract, RegionLevel, RegionRoad, RegionStructure, TreeMix
from ..project import find_knowledge, load_json, save_json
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
    "health", "tint", "nir_scale", "form", "lean_deg", "lean_azimuth_deg",
}


def _validate(fields, allowed):
    if not isinstance(fields, dict) or not fields.keys() <= allowed:
        raise ValueError(f"Expected assignments from {sorted(allowed)}")
    for key, value in fields.items():
        if key == "roof_type":
            ok = value in ("gable", "flat", "hip", "shed")
        elif key == "form":
            ok = value in ("mature", "sapling")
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
            elif key == "lean_deg":
                ok = ok and 0 <= value <= 40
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
        if ("lean_deg" in t) != ("lean_azimuth_deg" in t):
            raise ValueError("Lean and its azimuth must be specified together")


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


class Surroundings:
    """What lies around each tile: the rest of the survey, and beyond it the coarse regional DEM.

    Where the survey ends, its colour, woodland and offset from the regional DEM fade into their averages.
    """

    NEAR_M, FAR_M = 720.0, 8000.0  # half extents of the two levels
    BLEND_M = 350.0

    def __init__(self, project, rasters, records, profile, landuse):
        self.rasters, self.records, self.profile = rasters, records, profile
        source = rasters.files["regional_dem"]
        t = source.transform
        if source.crs != project.crs or t.b or t.d or t.a <= 0 or t.e >= 0:
            raise ValueError("Regional DEM must be north-up in the project CRS")
        dem = source.read(1, masked=True).filled(np.nan)
        invalid = ~np.isfinite(dem)
        if invalid.all():
            raise ValueError("Empty regional DEM")
        if invalid.any():
            dem = dem[tuple(ndi.distance_transform_edt(invalid, return_distances=False, return_indices=True))]
        self.dem, self.cell = dem.astype(float), (t.a, -t.e)
        x, y = project.origin
        self.west, self.north = source.xy(0, 0)[0] - x, source.xy(0, 0)[1] - y
        self.east = self.west + (source.width - 1) * t.a
        self.south = self.north + (source.height - 1) * t.e
        self.water = [
            Polygon(f["footprint_xy"], f.get("holes_xy"))
            for f in landuse
            if f["tags"].get("natural") == "water"
        ]
        self.trees = np.array([(v["x"], v["y"]) for v in records["vegetation"] if v["height_m"] >= 4]).reshape(-1, 2)
        self.mix = self._species(records["vegetation"])
        self.footprints = [Polygon(b["footprint_xy"]) for b in records["buildings"]]
        self.buildings = STRtree(self.footprints)

    @staticmethod
    def _species(vegetation):
        """The commonest trees of the survey, as the asset closest to each."""
        folder = find_knowledge()
        plants = {p["species_id"]: p for p in load_json(folder / "plants/species_index.json")["species"]} if folder else {}
        assets = [name for name, asset in CATALOG.items() if asset.category == "tree"]
        heights = defaultdict(list)
        for tree in vegetation:
            if tree["height_m"] < 4:
                continue
            plant = plants.get(tree["species_id"], {})
            words = set(re.findall("[a-z]+", plant.get("common_name", "").lower().replace("-", " ")))
            named = [name for name in assets if set(name.split("_")) <= words]
            leaf = plant.get("foliage_type", "")
            fallback = "douglas_fir" if leaf.startswith(("needleleaf", "scaleleaf")) else "red_maple"
            heights[max(named, key=len, default=fallback)].append(tree["height_m"])
        common = sorted(heights.items(), key=lambda item: (-len(item[1]), item[0]))[:4]
        return [TreeMix(name, float(len(h)), float(np.median(h))) for name, h in common]

    def _measured(self, name, grid):
        """Averages of a project raster over the cells around the grid points, NaN where it does not reach."""
        source = self.rasters.files[name]
        x, y = self.rasters.project.origin
        out = np.full((source.count, *grid[0].shape), np.nan, "float32")
        step = grid[0][0, 1] - grid[0][0, 0]
        reproject(
            rasterio.band(source, list(range(1, source.count + 1))), out, dst_crs=source.crs, dst_nodata=np.nan,
            dst_transform=from_origin(grid[0][0, 0] - step / 2 + x, grid[1][0, 0] + step / 2 + y, step, step),
            resampling=Resampling.average if step > source.res[0] else Resampling.bilinear,
        )  # fmt: skip
        return out

    def _outward(self, field, known, beyond, step):
        """Continue a field past the points where it is known, turning into ``beyond`` with distance."""
        if known.all():
            return field
        if not known.any():
            return np.broadcast_to(np.asarray(beyond, dtype=float), field.shape).copy()
        distance, at = ndi.distance_transform_edt(~known, return_indices=True)
        weight = np.exp(-distance * step / self.BLEND_M)
        near = field[tuple(at)]
        # Without this the value at the edge would run outward in streaks.
        width = 1 + 60 / step
        smooth = ndi.gaussian_filter(near, (width, width) + (0,) * (field.ndim - 2), mode="nearest")
        shape = (...,) + (None,) * (field.ndim - 2)
        near = near + (smooth - near) * np.clip(distance / width, 0, 1)[shape]
        return near * weight[shape] + np.asarray(beyond) * (1 - weight[shape])

    def _level(self, center, half, spacing):
        count = 2 * math.ceil(half / spacing) + 1
        x = np.linspace(center[0] - half, center[0] + half, count)
        y = np.linspace(center[1] + half, center[1] - half, count)
        grid = np.meshgrid(x, y)
        step = 2 * half / (count - 1)
        at = (self.north - grid[1]) / self.cell[1], (grid[0] - self.west) / self.cell[0]
        dem = ndi.map_coordinates(self.dem, at, order=1, mode="nearest")
        if step <= 8:  # as the tiles read it, so that heights agree along their borders
            ground = self.rasters.sample("dtm", (x[0] - step / 2, y[-1] - step / 2, x[-1] + step / 2, y[0] + step / 2), dem.shape)
        else:
            ground = self._measured("dtm", grid)[0]
        known = np.isfinite(ground)
        dem += self._outward(np.where(known, ground - dem, 0), known, 0.0, step)

        image = self._measured("naip", grid)
        known = np.isfinite(image).all(axis=0)
        albedo = spectral.reflectance(np.where(known, image, 0).transpose(1, 2, 0), self.profile["dark_rgbnir"])
        usual = np.median(albedo[known], axis=0) if known.any() else self.profile["ground_rgbnir"] or (0.12, 0.11, 0.08, 0.24)
        albedo = np.clip(self._outward(albedo, known, usual, step), 0.01, 0.95)
        slope = np.degrees(np.arctan(np.hypot(*np.gradient(dem, step))))
        dry = np.zeros(dem.shape, bool)
        water = rasterize(
            self.water, out_shape=dem.shape, transform=from_origin(x[0] - step / 2, y[0] + step / 2, step, step)
        ).astype(bool) if self.water else dry
        # Without heights a dark crown would pass for water.
        cover = spectral.landcover(albedo, np.zeros(dem.shape), dry, dry, slope, water)
        cover[(cover == 4) & ~water] = 1

        edges = np.append(x - step / 2, x[-1] + step / 2), np.append(y[::-1] - step / 2, y[0] + step / 2)
        stems = np.histogram2d(self.trees[:, 1], self.trees[:, 0], (edges[1], edges[0]))[0][::-1]
        stems = ndi.gaussian_filter(stems, max(1.0, 15 / step)) / (step * step) * 1e4
        w, s, e, n = self.rasters.project.grid.bounds
        inside = (grid[0] >= w) & (grid[0] <= e) & (grid[1] >= s) & (grid[1] <= n)
        stems = np.maximum(self._outward(stems, inside, len(self.trees) / ((e - w) * (n - s)) * 1e4, step), 0)
        return RegionLevel(half, dem, albedo, cover, stems)

    def region(self, bounds):
        w, s, e, n = bounds
        center = (w + e) / 2, (s + n) / 2
        room = min(center[0] - self.west, self.east - center[0], center[1] - self.south, self.north - center[1])
        inner = max(e - w, n - s) / 2
        halves = [h for h in (min(inner + self.NEAR_M, room), min(self.FAR_M, room)) if h > inner + 60]
        if not halves:
            return None
        spacing = max(self.cell)
        levels = [self._level(center, halves[0], min(4.0, spacing))]
        if halves[-1] > halves[0]:
            levels.append(self._level(center, halves[-1], spacing))

        tile = box(*bounds)
        reach = box(center[0] - halves[0], center[1] - halves[0], center[0] + halves[0], center[1] + halves[0])
        roads = []
        for road in self.records["roads"]:
            if road["width_m"] < 2.5:
                continue
            for part in shapely.get_parts(LineString(road["points_xy"]).intersection(reach).difference(tile)):
                if part.geom_type == "LineString" and part.length > 1:
                    roads.append(RegionRoad(float(road["width_m"]), road["material"], [list(p) for p in part.coords]))
        structures = []
        for i in sorted(self.buildings.query(reach, predicate="contains")):
            building, outline = self.records["buildings"][i], self.footprints[i]
            if outline.intersects(tile):
                continue  # the tile holds it
            corners = np.array(outline.minimum_rotated_rectangle.exterior.coords)
            width, depth = corners[1] - corners[0], corners[2] - corners[1]
            size = [float(np.hypot(*width)), float(np.hypot(*depth)), float(max(building["ridge_height_m"], building["eave_height_m"]))]
            if min(size) < 1:
                continue
            middle = outline.minimum_rotated_rectangle.centroid
            tone = [float(np.clip(c, 0, 1)) for c in self._tone(building)]
            structures.append(RegionStructure(middle.x, middle.y, size, building["roof_type"], tone, math.degrees(math.atan2(width[1], width[0]))))
        return RegionContract(levels, self.mix, None, roads, structures)

    @staticmethod
    def _tone(building):
        tone = building.get("roof_reflectance")
        return tone if tone and np.isfinite(tone).all() else (0.22, 0.21, 0.19, 0.27)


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
    with Rasters(project, buildings) as rasters:
        surroundings = None
        if "regional_dem" in rasters.files:
            surroundings = Surroundings(project, rasters, records | {"buildings": buildings}, profile, osm["landuse"])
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
            around = {}
            if surroundings and (country := surroundings.region(bounds)):
                stem = f"{path.stem}/region"
                (project.tiles / path.stem).mkdir(parents=True, exist_ok=True)
                for name, plane in country.files(stem).items():
                    plane.tofile(project.tiles / name)
                around = {"region": country.to_json(stem)}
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
                    **around,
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
