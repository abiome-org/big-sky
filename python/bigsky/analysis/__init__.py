"""Project analysis and reviewed material assignments."""

import hashlib
import math
import re
import warnings
from datetime import datetime

import numpy as np
from rasterio.transform import rowcol
from shapely import contains_xy

from .. import plugins
from ..ingest.street_level import match_photos
from ..project import find_knowledge, load_json, save_json
from . import solar, spectral
from .rasters import Patch, Rasters, expanded
from .roof_fit import fit_roof, roof_light, roof_units


def number(text, default):
    match = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*(m|ft|')?\s*", str(text))
    if not match:
        return default
    return float(match[1]) * (0.3048 if match[2] in ("ft", "'") else 1)


def _facade(feature, area, fit):
    """Keep unsurveyed facade hypotheses stable across tile/group changes."""
    tags = feature["tags"]
    kind = tags.get("building", "yes")
    residential = kind in {"house", "detached", "residential", "bungalow", "semidetached_house"}
    if kind == "yes":
        residential = 45 <= area <= 650 and fit["eave_height_m"] < 9 and "shop" not in tags
    if residential:
        use = "house"
    elif kind in ("garage", "garages", "shed", "barn"):
        use = "outbuilding"
    else:
        use = "commercial"
    tag = tags.get("building:material", "").lower()
    observed = {
        "brick": "weathered_red_brick",
        "wood": "weathered_timber",
        "timber": "weathered_timber",
        "concrete": "cast_concrete",
        "stone": "sandstone_veneer",
        "sandstone": "sandstone_veneer",
        "stucco": "stucco_beige",
        "plaster": "stucco_white",
        "metal": "standing_seam_weathered_zinc",
        "steel": "standing_seam_steel",
        "vinyl": "wood_lap_siding_light_grey",
        "siding": "wood_lap_siding_cream",
        "wood_shingle": "cedar_shake_siding",
    }.get(tag)
    seed = hashlib.blake2s(str(feature["osm_id"]).encode()).digest()
    if use == "commercial":
        candidates = ("cast_concrete", "tan_brick", "painted_brick", "stucco_white")
    elif use == "outbuilding":
        candidates = ("cedar_siding", "painted_batten", "weathered_timber")
    else:
        # A flat membrane alone is weak evidence for a commercial building.
        accents = ("stucco_beige", "painted_batten") if fit["roof_type"] == "flat" else (
            "cedar_shake_siding", "wood_lap_siding_cream"
        )
        candidates = (
            "weathered_red_brick", "tan_brick", "stucco_white", "cedar_siding",
            "wood_lap_siding_light_grey", "wood_lap_siding_sage", "wood_lap_siding_cream",
            "weathered_red_brick", *accents,
        )
    wall = observed or candidates[seed[0] % len(candidates)]
    light_trim = residential and (seed[1] % 3 != 0 or wall in ("weathered_red_brick", "cedar_siding"))
    return dict(
        building_use=use,
        wall_material=wall,
        wall_material_source="osm" if observed else "inferred",
        trim_material="painted_trim" if light_trim else "dark_painted_wood",
        window_ratio={"house": 0.18 + 0.02 * (seed[2] % 5), "outbuilding": 0.06, "commercial": 0.34}[use],
    )


def _structure(rasters, feature, polygon, materials, all_materials, dark, sun):
    tags = feature["tags"]
    patch = Patch(rasters, expanded(polygon.bounds, 10))
    ground = patch.read("dtm")
    height = patch.height(ground)
    x, y = np.meshgrid(patch.x, patch.y)
    inside = contains_xy(polygon, x, y)
    ground_z = spectral.median(ground[inside])
    if ground_z is None:
        ground_z = spectral.median(ground)
    if ground_z is None:
        return None
    albedo = spectral.reflectance(patch.read("naip"), dark)
    overhang = spectral.ndvi(albedo[..., 0], albedo[..., 3]) > 0.27
    roof = inside & ~overhang
    # Direct height surveys are already relative. Absolute DSM samples need
    # one foundation datum so sloping terrain does not tilt a level roof.
    if "hag" in rasters.files and "lidar_top" not in rasters.files and not rasters.hag_is_envelope:
        above_base = patch.read("hag")
    else:
        above_base = height + ground - ground_z
    fit = fit_roof(polygon, x[roof], y[roof], above_base[roof])
    levels = number(tags.get("building:levels"), None)
    if fit is None:
        eave = number(tags.get("height"), (levels or 1) * 3.1)
        shape = tags.get("roof:shape", "flat")
        if shape not in ("gable", "gabled", "hip", "hipped", "shed", "skillion"):
            shape = "flat"
        shape = {"hipped": "hip", "gabled": "gable", "skillion": "shed"}.get(shape, shape)
        fit = {
            "roof_type": shape,
            "eave_height_m": eave,
            "ridge_height_m": eave + number(tags.get("roof:height"), 0 if shape == "flat" else 1.5),
            "roof_azimuth_deg": 0,
            "samples": 0,
        }
    detail = Patch(rasters, polygon.bounds, rasters.naip_gsd)
    naip = detail.read("naip", nearest=True)
    roof_albedo = spectral.reflectance(naip, dark)
    roof_mask = contains_xy(polygon.buffer(-0.45), detail.x[None, :], detail.y[:, None])
    roof_mask &= np.isfinite(naip).all(axis=2) & (spectral.ndvi(roof_albedo[..., 0], roof_albedo[..., 3]) < 0.27)
    panels = fit["roof_type"] != "flat" and spectral.solar_panels(
        naip, roof_mask, fit["roof_azimuth_deg"], rasters.naip_gsd
    )
    # Keep dark panels available to the geometric detector, but exclude
    # panels and tree shadows from the roof's color measurement.
    pixels = naip[roof_mask]
    measured = None
    if pixels.size:
        rows, cols = np.nonzero(roof_mask)
        light = roof_light(fit, polygon, detail.x[cols], detail.y[rows], sun)
        samples = roof_albedo[roof_mask] / light[:, None]
        exposed = spectral.sunlit(samples)
        pixels = pixels[exposed]
        if pixels.size:
            measured = np.median(samples[exposed], axis=0).tolist()
    rgbnir = np.median(pixels, axis=0).tolist() if pixels.size else None
    roof_material = "asphalt_weathered"
    if tags.get("roof:material") in ("metal", "steel", "tin", "zinc", "aluminum", "copper"):
        roof_material = "standing_seam_steel"
    elif measured and materials:
        roof_material = min(materials, key=lambda m: np.linalg.norm(materials[m] - measured))
    tint, nir_scale = roof_tint(measured, all_materials.get(roof_material))
    yard = contains_xy(polygon.buffer(9), x, y) & ~rasters.mask(patch.bounds, patch.shape)
    yard &= (np.isnan(height) | (height < 1.5)) & np.isfinite(ground)
    metrics = spectral.yard_metrics(
        albedo,
        yard,
        patch.read("summer"),
        patch.read("spring"),
    )
    return dict(
        **feature,
        **fit,
        ground_z=ground_z,
        roof_rgbnir=rgbnir,
        roof_reflectance=measured,
        roof_material=roof_material,
        roof_tint=tint,
        roof_nir_scale=nir_scale,
        roof_units=roof_units(fit, x, y, above_base, roof),
        **_facade(feature, polygon.area, fit),
        wall_tint=[1.0] * 3,
        has_chimney=False,
        has_solar_panels=panels,
        stories=max(1, round(levels or fit["eave_height_m"] / 3.1)),
        yard=metrics,
    )


def roof_tint(measured, reference):
    if measured is None or reference is None:
        return [1.0] * 3, 1.0
    return spectral.tint(measured, reference, 0.60, 1.50)


def material_spectra(knowledge, category=None, exclude_metallic=False):
    if not knowledge or not (path := knowledge / "materials/materials_index.json").exists():
        return {}
    return {
        m["name"]: spectral.spectrum_rgbnir(m["reflectance"])
        for m in load_json(path)["materials"]
        if (not category or m["category"] == category)
        and (not exclude_metallic or float(m.get("metallic", 0)) < 0.4)
    }


def _region(config):
    # Coarse CONUS priors for catalog filtering. A surveyed region takes
    # precedence, particularly near an ecotone or outside this coverage.
    if "region" in config:
        return config["region"]
    x, y = config["origin_lon"], config["origin_lat"]
    if not (-125 <= x <= -66 and 24 <= y <= 50):
        return None
    if -106 <= x <= -104 and 37 <= y <= 42:
        return "front_range"
    if x < -116:
        if y >= 42:
            return "pacific_northwest"
        if x < -121:
            return "california_coast"
        if y >= 35:
            return "sierra_nevada"
    if x < -104:
        return "southwest" if y < 37 else "rocky_mountains"
    if x < -94:
        return "great_plains"
    return "great_lakes" if y > 41 and x < -76 else "eastern"


def _crown_shape(profile, radius_ratio):
    """Signed evidence for a narrow spire (+1) or a broad dome (-1)."""
    if not profile:
        return 0.0
    fill = profile["crown_fill"]
    outer = profile["outer_height_ratio"]
    taper = profile["radial_taper"]
    # Require agreement. A thin crown alone can be an aspen, and low
    # perimeter returns alone can be gaps in a spreading canopy.
    spire = min(
        (0.72 - fill) / 0.10,
        (0.68 - outer) / 0.10,
        (taper - 0.14) / 0.12,
        (0.37 - radius_ratio) / 0.09,
    )
    dome = min(
        (fill - 0.68) / 0.10,
        (outer - 0.65) / 0.10,
        (0.26 - taper) / 0.12,
        (radius_ratio - 0.22) / 0.10,
    )
    return float(np.clip(spire, 0, 1) - np.clip(dome, 0, 1))


def _expected_taper(plant):
    profile = plant["architecture"]["crown_profile"]
    pointed = any(
        s in profile
        for s in ("spire", "steeple", "pyramid", "conic", "cone", "taper", "columnar", "narrow")
    )
    if plant["foliage_type"].startswith("broadleaf"):
        return 0.4 if pointed else 0.0
    # Some mature pines and junipers are rounded or flat-topped.
    return 1.0 if pointed else 0.4


def _species(tree, plants, elevation, crown, spring, summer):
    # At Sentinel resolution a crown can share a pixel with a yard. Use
    # seasonal greenness as a soft prior alongside local color and allometry.
    h = tree["height_m"]
    radius = tree["crown_radius_m"] / h
    shape = _crown_shape(tree.get("crown_profile"), radius)
    deciduous = 0.0
    if np.isfinite(spring) and np.isfinite(summer):
        deciduous += np.clip((summer - spring) / 0.2, 0, 1)
        if spring > 0.4 and abs(summer - spring) < 0.08:
            deciduous -= 0.6
        if deciduous > 0 and shape > 0:
            deciduous *= 1 - shape
    # Shade changes the magnitude of a crown return. Compare spectral
    # directions so a dark broadleaf is not automatically an evergreen.
    measured = crown / max(np.linalg.norm(crown), 1e-6) if crown is not None else None

    def blue_fraction(bands):
        return bands[2] / max(bands[1] + bands[2], 1e-6)

    def score(plant):
        ec = plant["ecology"]
        dims = plant["allometry"]
        dz = max(ec["elevation_min_m"] - elevation, elevation - ec["elevation_max_m"], 0)
        dh = max(dims["height_min_m"] - h, h - dims["height_max_m"], 0)
        mismatch = 0
        if measured is not None:
            live = spectral.spectrum_rgbnir(plant["spectra"]["foliage_live_reflectance"])
            mismatch = np.linalg.norm(measured - live / max(np.linalg.norm(live), 1e-6))
            # NIR dominates the four-band direction. Among spires, give the
            # blue-green contrast of glaucous needles an independent vote.
            if shape > 0:
                mismatch += 4 * shape * abs(blue_fraction(measured) - blue_fraction(live))
        return (
            dz / 300
            + dh / 3
            + abs(radius - dims["crown_radius_to_height"]) * 6
            + abs(math.log(h / dims["height_typical_m"])) * 0.35
            - 0.25 * ec["urban_prevalence"]
            + mismatch
            - (1.2 * shape * _expected_taper(plant) if shape else 0)
            + (deciduous if "evergreen" in plant["foliage_type"] else 0)
        )

    return min(plants, key=score)


def _trees(rasters, plants, start, dark, sun):
    trees = []
    if not {"hag", "dsm", "lidar_top"}.intersection(rasters.files):
        return trees
    for tile in rasters.project.grid:
        bounds = rasters.project.grid.tile_bounds(*tile)
        patch = Patch(rasters, expanded(bounds, 16))
        dtm = patch.read("dtm")
        hag = patch.height(dtm, canopy=True)
        albedo = spectral.reflectance(patch.read("naip"), dark)
        green = spectral.ndvi(albedo[..., 0], albedo[..., 3])
        seasons = []
        for name in ("spring", "summer"):
            bands = patch.read(name)
            seasons.append(spectral.ndvi(bands[..., 0], bands[..., 1]) if bands.ndim == 3 else bands)
        mask = rasters.mask(patch.bounds, patch.shape)
        if sun.get("shadow_correlation", 0) >= 0.1:
            sunlit = (hag < 0.8) & ~mask & (spectral.luminance(albedo) > 0.09) & (albedo[..., 3] > 0.09)
            hag = solar.canopy_ceiling(
                hag, dtm, sunlit, sun["sun_elevation_deg"], sun["sun_azimuth_deg"], patch.transform.a
            )
        w, s, e, n = bounds
        for tree in spectral.tree_crowns(hag, green, mask, patch.transform, albedo):
            if w <= tree["x"] < e and s <= tree["y"] < n:
                row, col = rowcol(patch.transform, tree["x"], tree["y"])
                elevation = float(dtm[int(row), int(col)])
                if not np.isfinite(elevation):
                    continue
                crown = tree.pop("crown_rgbnir", None)
                habit = "shrub" if tree["height_m"] < 2.2 else "tree"
                instance_id = start + len(trees)
                tree.update(instance_id=instance_id, seed=instance_id, species_id="")
                if plants[habit]:
                    species = _species(
                        tree, plants[habit], elevation, crown, *(a[row, col] for a in seasons)
                    )
                    tree["species_id"] = species["species_id"]
                    if crown is not None:
                        signal = spectral.crown_response(
                            species, tree["health"], sun["sun_elevation_deg"]
                        )
                        tree["tint"], tree["nir_scale"] = spectral.tint(
                            crown, signal, 0.50, 1.65, strength=0.78
                        )
                tree.pop("crown_profile", None)
                trees.append(tree)
    return trees


def _site(rasters, dark):
    config = rasters.project.config
    lat, lon = config["origin_lat"], config["origin_lon"]
    scenes = config["provenance"].get("naip", {}).get("scenes", [])
    scene = max(scenes, key=lambda s: s.get("pixels", 0), default={})
    # Bound the search cost independently of the project's total area.
    w, s, e, n = rasters.project.grid.bounds
    bounds = max(-256, w), max(-256, s), min(256, e), min(256, n)
    patch = Patch(rasters, bounds)
    albedo = spectral.reflectance(patch.read("naip"), dark)
    light = spectral.luminance(albedo)
    buildings = rasters.mask(bounds, patch.shape)
    valid = np.isfinite(light) & ~buildings
    dtm = patch.read("dtm")
    surface = patch.height(dtm)
    canopy = patch.height(dtm, canopy=True)
    ground = valid & (~np.isfinite(surface) | (surface < 0.8)) & (light >= 0.045)
    background = np.median(albedo[ground], axis=0).tolist() if ground.any() else None
    if not scene.get("acquired"):
        # Undated local surveys have no diurnal constraint. Report the
        # geometric equinox-noon assumption explicitly, without inventing a date.
        sun = {
            "sun_elevation_deg": 90 - abs(lat),
            "sun_azimuth_deg": -90 if lat >= 0 else 90,
            "assumption": "undated, equinox solar noon",
        }
    else:
        sun = solar.recover_sun(
            lat,
            lon,
            datetime.fromisoformat(scene["acquired"]),
            np.where(buildings, surface, canopy),
            light < 0.045,
            spacing=abs(patch.transform.a),
            valid=valid,
        )
    return sun, background


def vegetation_start(osm):
    # Reserve IDs for utility spans after the vegetation. Changes to line
    # coverage must not change the procedural seeds of an entire forest.
    layers = ("buildings", "roads", "waterways", "landuse")
    return 1 + max((item["instance_id"] for layer in layers for item in osm[layer]), default=0)


def analyze(project, knowledge_dir=None):
    knowledge = find_knowledge(knowledge_dir)

    region = _region(project.config)
    catalog = []
    if knowledge and (path := knowledge / "plants/species_index.json").exists():
        catalog = load_json(path)["species"]
    plants = {}
    for habit in ("tree", "shrub"):
        candidates = [p for p in catalog if p["growth_habit"] == habit]
        regional = [p for p in candidates if region in p["ecology"].get("regions", [])]
        plants[habit] = regional or candidates
    all_roofs = material_spectra(knowledge, "roofing")
    roofs = material_spectra(knowledge, "roofing", exclude_metallic=True) or all_roofs
    osm = load_json(project.ingested / "osm.json")
    with Rasters(project, osm["buildings"]) as rasters:
        if not {"naip", "dtm"} <= rasters.files.keys():
            raise ValueError("Analyze requires 3dep, naip and osm. Run sierra ingest first.")
        pre = plugins.run_pre_analyze(project, rasters, osm)
        dark = pre.get("dark_rgbnir", [0.0, 0.0, 0.0, 0.0])
        sensor = pre.get("sensor", {})
        edge_count = pre.get("edge_samples", 0)
        registration = pre.get("footprint_registration", {})
        datum = spectral.median(rasters.files["dtm"].read(1, out_shape=(256, 256)))
        sun, ground = _site(rasters, dark)
        buildings = []
        for f, polygon in zip(osm["buildings"], rasters.polygons, strict=False):
            b = _structure(rasters, f, polygon, roofs, all_roofs, dark, sun)
            if b:
                b.setdefault("group_id", 1)
                buildings.append(b)
        trees = _trees(rasters, plants, vegetation_start(osm), dark, sun)
        if any(not t["species_id"] for t in trees):
            warnings.warn(
                "No matching growth habit in the knowledge index. Species IDs left unassigned.",
                stacklevel=2,
            )
        photos = match_photos(project, buildings, trees)
        profile = {
            "datum_elevation_m": datum,
            "dark_rgbnir": dark,
            "sensor": sensor,
            "edge_samples": edge_count,
            "footprint_registration": registration,
            "ground_rgbnir": ground,
            "region": region,
            "solar_fit": sun,
            "atmosphere": {
                "preset": "alpine" if datum >= 2200 and project.config.get("turbidity", 2) < 3 else "rural",
                "sun_elevation_deg": sun["sun_elevation_deg"],
                "sun_azimuth_deg": sun["sun_azimuth_deg"],
            },
            "knowledge_dir": str(knowledge) if knowledge else None,
            "structures": len(buildings),
            "groups": 1 if buildings else 0,
            "trees": len(trees),
            "street_photos": len(photos),
        }
        plugins.run_post_analyze(project, rasters, buildings, photos, profile)
    save_json(project.observations / "structures.json", buildings)
    save_json(project.observations / "vegetation.json", trees)
    save_json(project.observations / "site_profile.json", profile)
    return profile
