"""Reflectance, landcover and surface masks of a finished site.

``surface`` hands the wear, gravel, canopy and burn that a ``Site`` has collected to the 3D ground in
``ground_gen.hpp``. ``paint`` turns the same state into the reflectance under it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy import ndimage

from .geometry import beyond, fractal_noise, polyline_nearest, resample, smoothstep
from .site import Site

GROUND, CLIFF, GRASS, WATER, ROAD, CONCRETE = 1, 2, 3, 4, 5, 14
CLIFF_SLOPE_DEG = 34.0
OPTIONAL_MASKS = ("moisture", "understory", "refuse")
# Linear reflectance in red, green, blue and at 850 nm.
SOIL = {
    "loam": (0.125, 0.098, 0.068, 0.235),
    "duff": (0.092, 0.066, 0.043, 0.225),
    "granitic": (0.172, 0.142, 0.106, 0.275),
    "sand": (0.262, 0.202, 0.138, 0.365),
    "clay": (0.196, 0.128, 0.080, 0.300),
    "peat": (0.068, 0.054, 0.038, 0.170),
}
GREEN_GRASS, DRY_GRASS = (0.060, 0.080, 0.034, 0.390), (0.182, 0.147, 0.083, 0.330)
MOSS = (0.054, 0.062, 0.030, 0.300)
TRODDEN, STONE = (0.160, 0.124, 0.086, 0.262), (0.158, 0.151, 0.137, 0.205)
CHAR, ASH = (0.030, 0.028, 0.026, 0.050), (0.135, 0.131, 0.125, 0.150)
BEDROCK, WET = (0.205, 0.193, 0.172, 0.236), (0.052, 0.060, 0.048, 0.060)
# What a current leaves behind, by the speed in m/s that starts to carry it off. The colours are those of dry grains:
# the renderer darkens wet ground, and the water adds its own tint.
BED = (
    (0.00, (0.112, 0.094, 0.067, 0.190)),  # silt
    (0.16, (0.232, 0.188, 0.134, 0.325)),  # sand
    (0.45, (0.178, 0.163, 0.139, 0.240)),  # gravel
    (0.95, (0.150, 0.144, 0.131, 0.200)),  # cobble
)
ALGAE = (0.066, 0.076, 0.038, 0.210)
# A paved surface returns no more near infrared than red, and wears toward the grey of its stone.
PAVING = {"asphalt": (0.092, 0.090, 0.087, 0.093), "concrete": (0.265, 0.256, 0.238, 0.272)}
CROPS = ("cornfield_stalk_patch", "wheat_crop_patch", "tomato_crop_row", "vineyard_trellis_row")
STILL_SPEED = {"stream": 0.6, "river": 0.45, "canal": 0.25, "sea": 0.3}  # where no flow is mapped


@dataclass(frozen=True)
class GroundCover:
    """What grows and lies between the plants of a biome."""

    soil: str = "loam"
    grass: float = 0.5  # share of open ground under turf
    cured: float = 0.3  # share of that turf that is dry
    litter: str = "duff"
    moss: float = 0.0
    relief: float = 0.10  # height of the hummocks on undisturbed ground, in metres


def _warped(rng, x, y, wavelength: float, octaves: int = 5, gain: float = 0.55) -> np.ndarray:
    """Fractal noise read through another one, which draws its patches out into tongues and breaks their round outlines."""
    shift = [0.42 * wavelength * fractal_noise(rng, x, y, 1.3 * wavelength, 4, 0.6) for _ in range(2)]
    return fractal_noise(rng, x + shift[0], y + shift[1], wavelength, octaves, gain)


def _feathered(site: Site, wet: np.ndarray) -> np.ndarray:
    """Wet ground with a ragged fringe: water creeps out through the soil further in one place than in the next."""
    t = site.terrain
    x, y = t.X, t.Y
    rng = site.rng("seep")
    shift = [0.55 * fractal_noise(rng, x, y, 1.7, 3, 0.6) for _ in range(2)]
    at = [(t.bounds[3] - y + shift[0]) / t.dy, (x + shift[1] - t.bounds[0]) / t.dx]
    moved = ndimage.map_coordinates(wet, at, order=1, mode="nearest")
    fringe = ndimage.gaussian_filter(moved, (0.7 / t.dy, 0.7 / t.dx))
    fringe *= np.clip(1.15 + 0.5 * fractal_noise(rng, x, y, 3.1, 3, 0.6), 0.2, 1.6)
    # The middle of a wide pool stays full. A thin line gives way to patches.
    core = ndimage.gaussian_filter(wet, (0.5 / t.dy, 0.5 / t.dx))
    return np.clip(np.maximum(wet * smoothstep(0.25, 0.7, core), fringe), 0, 1)


def _submerged(site: Site) -> np.ndarray:
    """Ground under a centimetre of mapped water or more, with a millimetre to spare for rounding."""
    t, hydro = site.terrain, site.hydro
    if hydro is None:
        return t.water_distance < 0
    level = np.asarray(hydro.surface, dtype=float)
    if level.shape != t.dem.shape:
        j, i = (np.round(np.linspace(0, n - 1, m)).astype(int) for n, m in zip(level.shape, t.dem.shape))
        level = level[np.ix_(j, i)]
    return np.nan_to_num(level, nan=-np.inf) - t.dem > 0.009


def surface(site: Site) -> dict[str, np.ndarray]:
    """The masks of the tile.json "ground" block, from 0 to 1 on the DEM grid."""
    t = site.terrain
    grain = 0.6 * site.fine + 0.4 * site.broad
    dry = smoothstep(-0.3, 0.6, t.water_distance)

    def frayed(state):
        # Strongest half way, so untouched ground stays untouched and bare ground stays bare.
        return np.clip(state + 0.7 * state * (1 - state) * grain, 0, 1)

    # Needles and leaves drift past the drip line and lie unevenly there.
    canopy = np.maximum(site.canopy, ndimage.gaussian_filter(site.canopy, (1.2 / t.dy, 1.2 / t.dx)))
    masks = {"wear": dry * site.wear, "gravel": dry * site.gravel, "canopy": canopy, "burn": dry * site.burn}
    masks = {name: frayed(mask) for name, mask in masks.items()}
    masks["wear"] = _tilled(site, masks["wear"])
    masks |= {name: np.clip(grid, 0, 1) for name in OPTIONAL_MASKS if (grid := getattr(site, name)) is not None}
    if "moisture" in masks:
        masks["moisture"] = _feathered(site, masks["moisture"])
    under = _submerged(site)
    for name in ("canopy", "understory"):  # neither litter nor undergrowth lies on open water
        if name in masks:
            masks[name] = np.where(under, 0, masks[name])
    if "moisture" in masks and t.moisture is None:
        # Local wet spots lie on ground that is already damp in its hollows. The index of ``wetness`` only ranks the
        # ground, and as a share of water in the soil its lower half would leave the whole tile muddy.
        masks["moisture"] = np.maximum(masks["moisture"], 0.55 * smoothstep(0.35, 0.95, t.wetness))
    return {name: mask.astype("<f4") for name, mask in masks.items()}


def bed(site: Site, cover: GroundCover) -> tuple[np.ndarray, np.ndarray]:
    """Reflectance of the bed under ``site.hydro`` and its share of the ground, which frays out over the shore."""
    t, hydro = site.terrain, site.hydro
    wet = np.isfinite(hydro.surface)
    if hydro.flow is not None:
        speed = np.hypot(hydro.flow[..., 0], hydro.flow[..., 1])
    else:
        speed = np.zeros(t.dem.shape)
        for body in hydro.bodies:
            speed[hydro.body == body.code] = STILL_SPEED.get(body.kind, 0.0)
    depth = np.where(wet, np.maximum(hydro.surface - t.dem, 0), 0)
    # Shores have the grains of the water beside them, which slows down as it shoals.
    nearest = ndimage.distance_transform_edt(~wet, (t.dy, t.dx), return_distances=False, return_indices=True)
    speed, depth = speed[tuple(nearest)], depth[tuple(nearest)]
    speed = ndimage.gaussian_filter(np.nan_to_num(speed.astype(float)), (0.6 / t.dy, 0.6 / t.dx))
    # Bars and pools sort the grains into patches that are longer than the noise of the banks.
    bars = fractal_noise(site.rng("bed"), t.X, t.Y, 7.0, 3, 0.55)
    speed = np.maximum(speed * (1 + 0.55 * bars + 0.25 * site.fine) * (1 - 0.35 * smoothstep(0.5, 1.6, depth)), 0)
    limits = np.array([limit for limit, _ in BED])
    grains = np.array([color for _, color in BED])
    color = np.stack([np.interp(speed, limits, grains[:, k]) for k in range(4)], axis=-1)
    color *= (1 + 0.10 * site.fine + 0.08 * bars)[..., None]
    slime = 0.5 * (1 - smoothstep(0.05, 0.5, speed)) * smoothstep(-0.2, 0.7, bars) * wet
    color += (np.asarray(ALGAE) - color) * slime[..., None]
    if cover.soil == "peat":  # rotting leaves settle on the grains where the water stands
        sunk = 0.92 * (1 - smoothstep(0.08, 0.35, speed))
        color += (0.5 * np.asarray(SOIL["peat"]) * (1 + 0.2 * bars)[..., None] - color) * sunk[..., None]
    share = 1 - smoothstep(0.2, 1.5, t.water_distance + 0.5 * site.fine + 0.35 * bars)
    return color, np.where(wet, 1.0, share)


def paint(site: Site, cover: GroundCover, state: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Reflectance (rows, cols, RGB + NIR) and landcover codes for the finished site.

    The reflectance is a prior over metres: geology, moisture, turf and traffic. Stones, litter and blades
    are geometry that the compiler lays on top, so nothing here imitates them.
    """
    t = site.terrain
    wear, gravel, burn = (state[k].astype(float) for k in ("wear", "gravel", "burn"))
    # The litter is geometry, so its colour only has to hold from grove to clearing and not from tree to tree.
    canopy = ndimage.gaussian_filter(state["canopy"].astype(float), (2.5 / t.dy, 2.5 / t.dx))
    fine = site.fine
    paving, held = _paving(site)
    # Soil and sward change along slopes and drains. They do not run on across a road, a yard or the edge of a field.
    broad = _warped(site.rng("sward"), t.X, t.Y, 27.0) * (1 - 0.85 * held)
    strata = _warped(site.rng("strata"), t.X, t.Y, 0.35 * min(t.size)) * (1 - 0.7 * held)

    def mix(base, color, amount):
        return base + (np.asarray(color) - base) * np.clip(amount, 0, 1)[..., None]

    # A mapped moisture reaches the shader, which darkens the ground itself.
    mapped = "moisture" in state
    moisture = np.maximum(t.wetness, state["moisture"]) if mapped else t.wetness
    # Soil thins and pales toward crests, and darkens where water gathers.
    earth = np.broadcast_to(np.asarray(SOIL[cover.soil]), (*t.dem.shape, 4)).astype(float)
    earth = mix(earth, BEDROCK, 0.45 * smoothstep(0.5, 1.0, t.ridge + 0.12 * strata))
    damp = 1 if mapped else 1 - 0.45 * smoothstep(0.35, 0.95, moisture)
    earth *= (np.clip(1 + 0.16 * strata + 0.07 * broad, 0.65, 1.4) * damp)[..., None]
    # Shrubs shed less than trees do, so the floor of a thicket is between the two.
    litter = canopy
    if "understory" in state:
        shrubs = ndimage.gaussian_filter(state["understory"].astype(float), (1.5 / t.dy, 1.5 / t.dx))
        litter = np.maximum(canopy, 0.45 * shrubs)
    albedo = mix(earth, SOIL[cover.litter], 0.95 * litter)
    vigour = cover.grass + 0.5 * (moisture - 0.35) + 0.2 * broad - 0.65 * canopy - 0.5 * smoothstep(20, 34, t.slope)
    turf = smoothstep(0.30, 0.68, vigour + 0.05 * fine)
    cured = np.clip(cover.cured + 0.35 * (t.sun - 0.5) - 0.7 * (moisture - 0.35) + 0.16 * broad, 0, 1)[..., None]
    grass = np.asarray(GREEN_GRASS) * (1 - cured) + np.asarray(DRY_GRASS) * cured
    albedo += (grass - albedo) * (0.86 * turf)[..., None]
    if "moisture" in state:
        # The shader darkens wet soil by what it holds. The colour here adds the silt and algae that a puddle leaves around it.
        soaked = 0.45 * smoothstep(0.35, 0.95, state["moisture"] - 0.6 * t.wetness) * (t.water_distance > 0)
        albedo *= 1 - soaked[..., None] * np.array((0.80, 0.78, 0.76, 0.86))
    albedo = mix(albedo, MOSS, cover.moss * smoothstep(0.2, 0.7, moisture + 0.2 * broad) * (1 - turf))
    albedo = mix(albedo, BEDROCK, smoothstep(CLIFF_SLOPE_DEG - 5, CLIFF_SLOPE_DEG + 2, site.natural_slope + broad))
    # Packed earth and the fines between spread stones keep the tone of the soil they came from.
    albedo = mix(albedo, 0.45 * np.asarray(TRODDEN) + 0.55 * earth, 0.88 * smoothstep(0.12, 0.8, wear))
    albedo = mix(albedo, 0.75 * np.asarray(STONE) + 0.25 * earth, 0.88 * smoothstep(0.1, 0.95, gravel))
    albedo = mix(albedo, CHAR, 0.92 * smoothstep(0.08, 0.65, burn))
    albedo = mix(albedo, ASH, 0.36 * smoothstep(0.8, 1.0, burn) * smoothstep(-0.9, 1.1, broad))
    bank = 1 - smoothstep(0.0, 1.8, t.water_distance + 0.35 * fine)
    if site.hydro is None:
        albedo = mix(albedo, WET, 0.8 * bank)
    else:
        grains, share = bed(site, cover)
        # Rock that breaks the bed stays rock.
        share = share * (1 - 0.8 * smoothstep(CLIFF_SLOPE_DEG - 5, CLIFF_SLOPE_DEG + 2, site.natural_slope))
        albedo += (grains - albedo) * share[..., None]
        bank = np.maximum(bank, share)

    albedo = _toward_country(site, albedo, 1 - held)
    for name, share in paving.items():
        tone = np.asarray(PAVING[name]) * (1 + 0.05 * fine)[..., None]
        albedo += (tone - albedo) * share[..., None]

    code = np.full(t.dem.shape, GROUND, np.uint8)
    code[(turf + 0.08 * fine > 0.5) & (wear < 0.4) & (gravel < 0.35) & (burn < 0.35) & (bank < 0.6)] = GRASS
    code[site.natural_slope > CLIFF_SLOPE_DEG] = CLIFF
    code[paving["asphalt"] > 0.5] = ROAD
    code[paving["concrete"] > 0.5] = CONCRETE
    if site.hydro is None:  # water that is a surface of its own leaves the bed its landcover
        code[t.water_distance < 0] = WATER
    hard = (code == ROAD) | (code == CONCRETE)
    albedo = np.clip(albedo, 0.01, 0.92)
    albedo[hard, 3] = np.minimum(albedo[hard, 3], 1.04 * albedo[hard, 0])
    return albedo.astype("<f4"), code


def _paving(site: Site) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """The share of every cell under a paved road, by its surface, and how much of the ground is laid out by people."""
    t = site.terrain
    paving = {name: np.zeros(t.dem.shape) for name in PAVING}
    held = smoothstep(2.5, 0.0, site.road_distance).astype(float)
    cell = max(t.dx, t.dy)
    for road in site.roads:
        if road.get("surface") == "ground" or road["material"] in ("gravel_road", "sierra_soil"):
            continue
        # Squares around points a metre apart hold every cell the road touches, and the rest of the tile needs no search.
        half, near = road["width_m"] / 2, np.zeros(t.dem.shape, bool)
        for x, y in resample(road["points_xy"], 1.0):
            near[t.window(x, y, half + 0.5 * cell + 0.5)] = True
        d, _, _ = polyline_nearest(road["points_xy"], t.X[near], t.Y[near])
        share = paving["concrete" if "concrete" in road["material"] else "asphalt"]
        share[near] = np.maximum(share[near], 1 - smoothstep(-0.5, 0.5, (d - half) / cell))
    paving["asphalt"] *= 1 - paving["concrete"]
    built = [p for p in site.placements if p.variant.asset not in CROPS and p.asset.structure]
    return paving, np.maximum.reduce([held, _footprints(site, built), _fields(site)])


def _footprints(site: Site, placements) -> np.ndarray:
    """The ground that objects stand on, which fades out over a metre and a half."""
    t, layer = site.terrain, np.zeros(site.terrain.dem.shape)
    for p in placements:
        view = t.window(p.box.x, p.box.y, math.hypot(p.box.hx, p.box.hy) + 2)
        layer[view] = np.maximum(layer[view], 1 - smoothstep(0.0, 1.5, beyond(p.box, t.X[view], t.Y[view])))
    return layer


def _fields(site: Site) -> np.ndarray:
    """Ground under crops. Their rows stand a little apart, but a field is one parcel."""
    t, layer = site.terrain, _footprints(site, [p for p in site.placements if p.variant.asset in CROPS])
    reach = max(1, round(2.0 / max(t.dx, t.dy)))
    return ndimage.grey_closing(layer, size=(2 * reach + 1, 2 * reach + 1)) if layer.any() else layer


def _tilled(site: Site, wear: np.ndarray) -> np.ndarray:
    """A parcel is worked evenly from hedge to hedge. Furrows stay, and broad patches where grass would come through go."""
    t, fields = site.terrain, _fields(site)
    parcels, count = ndimage.label(fields > 0.5)
    if not count:
        return wear
    inside = (parcels > 0).astype(float)
    sigma = (4 / t.dy, 4 / t.dx)
    local = ndimage.gaussian_filter(wear * inside, sigma) / np.maximum(ndimage.gaussian_filter(inside, sigma), 1e-3)
    typical = np.append(0, ndimage.median(wear, parcels, range(1, count + 1)))[parcels]
    return np.clip(wear + (typical - local) * fields * inside, 0, 1)


def _toward_country(site: Site, albedo: np.ndarray, free: np.ndarray, reach: float = 32.0) -> np.ndarray:
    """Lead open ground to the tone that the backdrop has beyond the border, where nobody has laid it out."""
    region, t = getattr(site, "region", None), site.terrain
    if region is None or region.levels[0].albedo is None:
        return albedo
    level = region.levels[0]
    cell = 2 * level.half_extent_m / (len(level.albedo) - 1)
    at = [(level.half_extent_m - t.Y) / cell, (t.X + level.half_extent_m) / cell]
    # A wood is dark from above, but its floor is not.
    open_ = 1 if level.tree_density is None else np.exp(-ndimage.map_coordinates(level.tree_density, at, order=1) / 90)
    inward = np.minimum(np.minimum(t.X - t.bounds[0], t.bounds[2] - t.X), np.minimum(t.Y - t.bounds[1], t.bounds[3] - t.Y))
    weight = 0.85 * (1 - smoothstep(0, reach * (1 + 0.35 * np.clip(site.broad, -1.5, 1.5)), inward)) * free * open_ * smoothstep(1, 4, t.water_distance)
    out = albedo.copy()
    for k in range(4):
        there = ndimage.map_coordinates(ndimage.gaussian_filter(level.albedo[..., k].astype(float), 6 / cell), at, order=1)
        here = ndimage.gaussian_filter(albedo[..., k], (6 / t.dy, 6 / t.dx))
        out[..., k] *= 1 + (np.clip(there / np.maximum(here, 1e-3), 0.6, 1.7) - 1) * weight
    return out


__all__ = ["OPTIONAL_MASKS", "GroundCover", "paint", "surface"]
