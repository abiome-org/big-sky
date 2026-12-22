"""Site-scale features that determine where the surrounding stand can grow."""

import math
from collections import Counter

import numpy as np
from scipy import ndimage

from ..contract import Seat
from ..geometry import Box, CollisionIndex, smoothstep
from ..site import Placement, Site
from .channels import crossing, flood, margins
from .core import LIFE
from .presets import PRESETS


def _sites(site, rng, mask, score, attempts):
    """Sample promising ground without sorting an entire high-resolution DEM."""
    t = site.terrain
    cells = np.flatnonzero(mask & ~site.cleared & (t.inland() == 1))
    if not cells.size:
        return
    cells = rng.choice(cells, min(len(cells), 6 * attempts), replace=False)
    order = np.argsort(score.flat[cells] + rng.normal(0, 0.1, len(cells)))
    for k in cells[order[::-1][:attempts]]:
        i, j = np.unravel_index(k, t.dem.shape)
        yield float(t.x[j]), float(t.y[i]), float(t.aspect[i, j])


def _groves(site, rng):
    """Rhizomes spread laterally on damp, sheltered slopes. Maples favour their fringes."""
    t = site.terrain
    moisture = t.wetness if site.moisture is None else np.maximum(t.wetness, site.moisture)
    damp = (moisture > 0.3) & (t.water_distance > 2) & (t.slope < 26)
    shade = 1 - t.sun
    area = math.prod(t.size) / 1e4
    for name, density in (("bamboo_grove", 64), ("japanese_maple", 19)):
        bamboo = name == "bamboo_grove"
        count = rng.poisson(density * area)
        score = moisture + LIFE[name].shade * shade + (0.46 if bamboo else -0.25) * site.broad
        for x, y, _ in _sites(site, rng, damp, score, 20 * count):
            if not count:
                break
            scale = float(rng.uniform(0.52, 1.24))
            foot = (1.38 if bamboo else 0.45) * scale
            box = Box(x, y, foot, foot)
            if not site.inside(box, 2) or site.solids.blocked(box, 0.2) or site.stems.crowded(x, y, 2.4 * scale):
                continue
            variant = site.pool.draw(name, rng, lambda r, i: ({}, {"moisture": 0.79, "age": r.uniform(0.33, 0.9)}), size=4)
            yaw = rng.uniform(0, math.tau)
            site.placements.append(Placement(variant, x, y, yaw, scale, "understory", box, False, seat=Seat(0.09, 0.35), terrain=t))
            if bamboo:
                # The ecology solver adds tree shade separately. Culms count as shrubs in the catalog.
                radius = scale * variant.footprint[0] / 2
                view = t.window(x, y, radius)
                r = np.hypot(t.X[view] - x, t.Y[view] - y)
                site.canopy[view] = np.maximum(site.canopy[view], 0.85 * (1 - smoothstep(0.45 * radius, radius, r)))
            site.stems.add(x, y, 2.4 * scale)
            site.solids.add(box, 0.1)
            count -= 1


def _summit(site, rng, biome):
    """One installation at most. The tower needs an unobstructed view and room for its foundation."""
    t = site.terrain
    options = {
        "alpine_glacier_peaks": ("astronomical_observatory_dome", "microwave_relay_hut_tower", "fire_lookout_tower", "solar_wildfire_camera_mast"),
        "post_wildfire_burn": ("solar_wildfire_camera_mast", "fire_lookout_tower"),
        "montane_conifer": ("fire_lookout_tower", "microwave_relay_hut_tower"),
        "arid_chaparral": ("solar_wildfire_camera_mast",),
    }
    if biome not in options or (biome != "alpine_glacier_peaks" and rng.random() > 0.32):
        return
    name = str(rng.choice(options[biome]))
    dry = (t.height > 0.72) & (t.ridge > 0.62) & (t.wetness < 0.42) & (t.slope < 14)
    score = 2 * t.height + t.ridge - 0.035 * t.slope
    for x, y, angle in _sites(site, rng, dry, score, 120):
        v = site.pool.draw(name, rng, lambda r, k: ({}, {"weathering": r.uniform(0.25, 0.68)}), size=1)
        box = site.box(v, x, y, angle)
        if not site.inside(box, 5):
            continue
        if site.place(name, x, y, angle, role="summit", variant=v, max_slope=16):
            site.spread(box, 2.5, gravel=0.64, wear=0.45, clear=1.5)
            return


def _plane_fits(t, box):
    """Reject aprons that would flatten a bluff or fill a neighbouring arroyo."""
    u = np.linspace(-box.hx, box.hx, 9)[:, None]
    v = np.linspace(-box.hy, box.hy, 9)
    z = t.elevation(box.x + u * box.c - v * box.s, box.y + u * box.s + v * box.c)
    fit = z.mean() + u * (u * z).mean() / (u * u).mean() + v * (v * z).mean() / (v * v).mean()
    return np.abs(z - fit).max() < 1.5


def _relief(site, rng, alpine):
    t = site.terrain
    wind = site.rng("wind").uniform(0, math.tau)
    dry = t.water_distance > 3
    hectares = math.prod(t.size) / 1e4
    aprons = CollisionIndex()

    def deposit(name, mask, score, rate, *, turn=0, blown=False, size=(0.65, 1.12), sink=0.14):
        count = round(rate * hectares)
        dune = name == "desert_barchan_sand_dune"
        wash = name == "alluvial_dry_wash_gully"
        fan = name == "talus_scree_boulder_fan"
        own_ground = dune or wash or fan
        params = {"wind_deg": 0} if dune else {}
        for x, y, downhill in _sites(site, rng, mask & dry, score, 55 * count):
            if not count:
                break
            scale = float(rng.uniform(*size))
            angle = (wind if blown else downhill) + turn + rng.normal(0, 0.12)
            # The barchan includes a 34 m apron beyond the horns. Keep its entire mesh on land.
            if own_ground:
                hx, hy = (55, 55) if dune else (43, 29) if wash else (16, 13.25)
                apron = Box(x, y, hx * scale, hy * scale, math.cos(angle), math.sin(angle))
                if not site.inside(apron, 3) or site.solids.blocked(apron, 1) or aprons.blocked(apron, 2):
                    continue
                if t.sample(t.water_distance, x, y) < math.hypot(apron.hx, apron.hy) or not _plane_fits(t, apron):
                    continue
            variant = site.pool.draw(name, rng, lambda r, i: (params, {"weathering": r.uniform(0.18, 0.64)}), size=3)
            p = site.place(name, x, y, angle, variant=variant, scale=scale, gap=0.45, max_slope=46,
                           own_ground=own_ground, seat=Seat(round(sink * scale, 3), 0.45))
            if p is None:
                continue
            if dune:
                t.grade(apron, 5)
            if own_ground:
                # Keep other aprons apart, but let vegetation reclaim the flat sand beyond the horns.
                aprons.add(apron)
                site.platforms.append(apron)
            if name in ("columnar_basalt_cliff_face", "talus_scree_boulder_fan", "red_sandstone_hoodoo_butte"):
                site.spread(p.box, 3, gravel=0.63)
            count -= 1

    if alpine:
        cold = t.height + 0.65 * (1 - t.sun)
        # Fracture on shoulder breaks, deposition at the first flatter ground below a chute.
        headwall = ndimage.maximum_filter(t.slope, size=(max(1, round(26 / t.dy)), max(1, round(26 / t.dx))))
        toe = (headwall > 26) & (t.slope < 25) & (t.slope > 4)
        deposit("avalanche_debris_cone", toe & (t.curvature < 0), headwall / 40 - t.ridge, 1.3)
        # The loose scree sits on the plugin's inclined soil sheet. Retain it and bury
        # its upturned rim (2 degrees over a 13 m run) in the fitted slope.
        deposit("talus_scree_boulder_fan", toe, (headwall - t.slope) / 35, 1.6, turn=-math.pi / 2, sink=0.5)
        ice = (t.height > 0.45) & (t.slope > 12) & (t.slope < 39)
        deposit("alpine_ice_serac_block", ice, cold + site.broad * 0.35, 3.2, size=(0.45, 1.35), sink=0.6)
        lee = np.cos(t.aspect - wind)
        # Snow survives in the lee of breaks in slope. Local flow bends around the ridge,
        # and the plugin's cornice runs along X with wind blowing across it towards +Y.
        shelter = cold + 0.45 * lee + 0.38 * site.broad - 0.65 * t.ridge
        pockets = (t.height > 0.35) & (t.slope < 33) & (shelter > np.quantile(shelter, 0.87))
        remaining = round(4.5 * hectares)
        for x, y, aspect in _sites(site, rng, pockets & dry, shelter, 20 * remaining):
            yaw = wind - math.pi / 2 + 0.48 * math.sin(aspect - wind) + rng.normal(0, 0.22)
            scale = float(rng.uniform(0.38, 1.85))
            name = "wind_sculpted_snow_drift"
            variant = site.pool.draw(name, rng, lambda r, i: (
                {"length": r.uniform(8, 13), "width": r.uniform(4, 8), "height": r.uniform(0.65, 1.65)},
                {"weathering": r.uniform(0.35, 0.9)},
            ), size=5)
            if site.place(name, x, y, yaw, scale=scale, variant=variant, gap=0.2, seat=Seat(round(0.1 * scale, 3), 0.35)):
                remaining -= 1
                if not remaining:
                    break
    else:
        basin = (t.slope < 8) & (t.height < 0.68)
        deposit("desert_barchan_sand_dune", basin, 1 - t.wetness - t.slope / 12, 1.5, blown=True, size=(0.44, 0.83), sink=0.04)
        deposit("alluvial_dry_wash_gully", (t.slope < 11) & (t.curvature < 0), t.wetness - t.ridge, 0.6, size=(0.45, 0.74), sink=0.04)
        deposit("columnar_basalt_cliff_face", t.slope > 19, t.slope / 40 + t.ridge, 2.5, turn=-math.pi / 2, sink=0.65)
        deposit("red_sandstone_hoodoo_butte", (t.ridge > 0.55) & (t.slope < 28), t.ridge, 1.3, sink=0.36)


def place_wild_landmarks(site: Site, biome_name: str, rng: np.random.Generator) -> dict[str, int]:
    """Run after roads and before ecology.grow. Return counts of the added assets."""
    if biome_name not in PRESETS:
        raise ValueError(f"Unknown biome {biome_name}")
    start = len(site.placements)
    _summit(site, rng, biome_name)
    if biome_name in ("redwood_oldgrowth", "riparian_wetland"):
        crossing(site, rng)
    if biome_name in ("riparian_wetland", "southern_cypress_swamp"):
        swamp = biome_name == "southern_cypress_swamp"
        if swamp:
            flood(site, rng)
        margins(site, rng, swamp)
    if biome_name == "boreal_taiga":
        # Ice collects on low, level peat. Raised polygons occupy the drier rim.
        t = site.terrain
        bog = (t.slope < 4) & (t.water_distance > 10)
        for name, score in (("frozen_pond_ice_hummock", t.wetness - t.height), ("permafrost_patterned_mound", t.wetness + t.ridge)):
            for x, y, angle in _sites(site, rng, bog, score, 80):
                if not site.inside(Box(x, y, 11, 11)):
                    continue
                if p := site.place(
                    name, x, y, angle, role="geology", own_ground=True, gap=4, seat=Seat(0.08, 0.5),
                    make=lambda r, k: ({}, {"season": 0.17, "moisture": r.uniform(0.52, 0.9)}),
                ):
                    site.spread(p.box, 1.5, clear=1)
                    break
    if biome_name == "bamboo_cloud_forest":
        _groves(site, rng)
    if biome_name in ("alpine_glacier_peaks", "desert_dunes_canyon"):
        _relief(site, rng, biome_name == "alpine_glacier_peaks")
    added = site.placements[start:]
    if any(p.sheet or p.own_ground or p.role == "crossing" for p in added):
        site.terrain.analyze()
    return dict(Counter(p.variant.asset for p in added))
