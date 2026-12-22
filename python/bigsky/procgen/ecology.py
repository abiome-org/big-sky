"""A forest that grew on its site.

``grow`` runs last, on a site that holds its terrain, water, roads and buildings. It steps a stand through decades:
seedlings land near their parents and on ground that suits them, crowns compete for light, the suppressed lean
toward gaps and die, and storms throw the exposed. What is alive at the end is planted, what died lies or stands as
deadwood of its age, and shrubs, ferns and saplings take the light and the moisture that is left.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from itertools import pairwise
from typing import NamedTuple

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

from .biomes import CONIFER, LIFE, BiomeSpec, Plant
from .catalog import asset, suitability
from .contract import Seat
from .geometry import FAR, Box, fractal_noise, lerp, rotate, smoothstep
from .region import join_country
from .site import Placement, Site

STEP_YEARS = 8.0
EXTINCTION = 0.5  # of light per unit of leaf area above
CROWN_LAI = 3.6  # leaf area over the ground of one crown
MAX_SLOPE_DEG = 42.0
MAX_STEMS_PER_HA = 3200
ADULT_M = 9.0  # below this a tree has its juvenile form
JUVENILE_M = (0.7, 1.7, 3.2, 5.4)  # heights at which young trees are modelled
SAPLING_M = 5.0
FORMS = 4  # models per species, turned and scaled at every use
_EDGES = np.array([0.0, 0.8, 1.6, 3.0, 5.0, 8.0, 12.0, 16.0, 20.0, 25.0, 31.0, 38.0, 999.0])  # height classes that shade each other
# Severity classes keep the number of charred models small. Above the last bound only snags stand.
_BURN_CLASSES = ((0.18, 0.0), (0.42, 0.3), (0.62, 0.6))
STRATA = ("floor", "herb", "low shrub", "tall shrub and sapling", "subcanopy", "canopy", "emergent and snag")


@dataclass
class StandSummary:
    """What grew, and how far it is from an even plantation."""

    biome: str
    density: float
    years: int
    trees: int = 0  # taller than a sapling
    trees_per_ha: float = 0.0
    saplings: int = 0
    canopy_cover: float = 0.0
    gap_share: float = 0.0  # of plantable ground without a crown above 5 m
    # Clark-Evans ratio of nearest-neighbour distances: 1 is random, less is clumped, more is regular.
    clark_evans: float | None = None
    clark_evans_saplings: float | None = None
    clark_evans_canopy: float | None = None
    height_percentiles_m: dict[str, float] = field(default_factory=dict)  # of the trees
    height_skewness: float | None = None  # of all living stems, positive when few tower over many
    strata: dict[str, int] = field(default_factory=dict)
    deadwood: dict[str, int] = field(default_factory=dict)
    placements: int = 0
    native_vegetation: int = 0
    species: dict[str, int] = field(default_factory=dict)

    def to_json(self) -> dict:
        return asdict(self)


def clark_evans(x, y, area: float) -> float | None:
    """Mean nearest-neighbour distance over the one expected of random points in ``area`` square metres."""
    if len(x) < 8:
        return None
    points = np.column_stack([x, y])
    near = cKDTree(points).query(points, k=2)[0][:, 1]
    return float(near.mean() / (0.5 * math.sqrt(area / len(points))))


class Dead(NamedTuple):
    x: float
    y: float
    height: float
    species: int
    kind: str  # snag, thrown or fallen
    years: float  # since it died


def _cell(t) -> int:
    """Samples of the DEM per cell of the light grid, which is about a metre wide."""
    return max(1, round(max(1.0, max(t.size) / 500) / max(t.dx, t.dy)))


def _noise(site: Site, tags: tuple, wavelength: float, octaves: int = 3, gain: float = 0.5) -> np.ndarray:
    """Fractal noise over the DEM, computed on the light grid, which is fine enough for patches of plants."""
    t, stride = site.terrain, _cell(site.terrain)
    rough = fractal_noise(site.rng(*tags), t.X[::stride, ::stride], t.Y[::stride, ::stride], wavelength, octaves, gain)
    return t._refine(rough, stride)


def _read(t, grid: np.ndarray, x: float, y: float) -> float:
    """The sample nearest to a point, which is far cheaper than interpolating for one plant at a time."""
    row, col = round((t.bounds[3] - y) / t.dy), round((x - t.bounds[0]) / t.dx)
    return float(grid[min(max(row, 0), grid.shape[0] - 1), min(max(col, 0), grid.shape[1] - 1)])


class _Ground:
    """What a seed finds: soil that may be planted, moisture, water below and light from the side."""

    def __init__(self, site: Site, spec: BiomeSpec, density: float, buffer: float):
        t = site.terrain
        self.site, self.buffer = site, buffer
        self.clear = site.clearance()
        self._water()
        solid = np.zeros(t.dem.shape, bool)
        for p in site.placements:
            if p.over or p.asset.category in ("tree", "shrub"):
                continue
            view = t.window(p.box.x, p.box.y, math.hypot(p.box.hx, p.box.hy) + 1)
            dx, dy = t.X[view] - p.box.x, t.Y[view] - p.box.y
            u, v = np.abs(dx * p.box.c + dy * p.box.s), np.abs(dy * p.box.c - dx * p.box.s)
            solid[view] |= (u < p.box.hx + 0.3) & (v < p.box.hy + 0.3)
        self.plantable = ~solid & (self.shore > 0.2) & (self.clear > 0) & (t.slope < MAX_SLOPE_DEG)
        soil = t.wetness if t.moisture is None else np.maximum(t.wetness, t.moisture)
        self.moisture = np.clip(np.maximum(soil, np.exp(-np.maximum(self.above, 0) / 2.2) * np.exp(-self.shore / 24)), 0, 1)
        self._toe()
        # Roads, yards and water let light in from the side. A wall gives it on the sunny side and takes it on the other.
        open_ground = (self.clear <= 0) | (self.shore <= 0)
        blur = (3.5 / t.dy, 3.5 / t.dx)
        self.side_light = np.clip(1.7 * ndimage.gaussian_filter(open_ground.astype(float), blur), 0, 0.75)
        walls = np.zeros(t.dem.shape)
        for p in site.placements:
            if p.asset.structure and p.asset.height > 2:
                view = t.window(p.box.x, p.box.y, max(p.box.hx, p.box.hy))
                walls[view] = 1
        if walls.any():
            hemisphere = -1 if t.georef.get("origin_lat", 45) < 0 else 1
            sunny = hemisphere * np.gradient(ndimage.gaussian_filter(walls, blur), t.dy, axis=0) * -4.0
            self.side_light = np.clip(self.side_light + sunny, 0, 0.8)
        grove = _noise(site, ("groves",), spec.grove_m, 4, 0.6)
        # Moist forests close early as density rises, open country keeps its gaps.
        share = lerp(0.97, spec.gaps, lerp(density**0.8, smoothstep(0, 0.75, density), min(1.0, spec.closure)))
        edge = np.quantile(grove, share)
        groves = smoothstep(edge - 0.35, edge + 0.45, grove)
        # Soil that washes down to the foot of a cliff holds trees where the slope above has none.
        self.capacity = np.clip(np.maximum(groves, 0.9 * self.toe) + 0.40 * density * smoothstep(0.55, 0.95, self.moisture), 0, 1)
        if buffer > 0:
            # Irregular pockets of regeneration along the cut edge.
            self.capacity *= 0.3 + 0.7 * smoothstep(buffer, buffer + 8, self.clear + 1.8 * grove)
        self.capacity *= 1 - 0.55 * smoothstep(0.7, 1.0, t.ridge) * smoothstep(8, 30, t.slope)
        self.glade = self._glades(spec)
        self.capacity[self.glade] = 0

    def _glades(self, spec: BiomeSpec) -> np.ndarray:
        """Winding aisles between the trunks, where the soil is too shallow or too often flooded for a tree."""
        t, rng = self.site.terrain, self.site.rng("glades")
        glade = np.zeros(t.dem.shape, bool)
        for _ in range(round(spec.glades * t.size[0] * t.size[1] / 1e4)):
            x, y = (rng.uniform(a + 0.25 * n, b - 0.25 * n) for a, b, n in zip(t.bounds[:2], t.bounds[2:], t.size))
            along = math.radians(_read(t, np.degrees(t.aspect), x, y)) + rng.choice([-1, 1]) * rng.uniform(1.2, 1.57)
            half, width = min(rng.uniform(24, 38), 0.3 * min(t.size)), rng.uniform(4.0, 6.0)
            u, v = rotate(t.X - x, t.Y - y, -along)
            v = v + 2.2 * np.sin(u / 11 + rng.uniform(0, 6.3)) + 0.9 * np.sin(u / 4.3 + rng.uniform(0, 6.3))
            taper = np.sqrt(np.clip(1 - (u / half) ** 2, 0, 1)) * (1 + 0.22 * np.sin(u / 6.1 + rng.uniform(0, 6.3)))
            glade |= np.abs(v) < width * taper
        return glade

    def _water(self):
        site, t = self.site, self.site.terrain
        hydro = t.hydro if site.hydro is None else site.hydro
        if hydro is not None:
            surface = np.asarray(hydro.surface, dtype=float)
            if surface.shape != t.dem.shape:
                at = np.meshgrid(*(np.linspace(0, n - 1, m) for n, m in zip(surface.shape, t.dem.shape)), indexing="ij")
                surface = ndimage.map_coordinates(np.nan_to_num(surface, nan=-1e6), at, order=0)
            wet = np.nan_to_num(surface, nan=-1e6) > t.dem
        else:
            wet = t.water_distance < 0
            surface = t.dem + max((0.7 * w.depth for w in t.waterways), default=0.0)
        self.has_water = bool(wet.any())
        if not self.has_water:
            self.shore, self.above = np.full(t.dem.shape, FAR), np.full(t.dem.shape, FAR)
            self.toward_water = np.zeros(t.dem.shape)
            return
        step = (t.dy, t.dx)
        out, near = ndimage.distance_transform_edt(~wet, sampling=step, return_indices=True)
        self.shore = out - ndimage.distance_transform_edt(wet, sampling=step)
        self.above = t.dem - surface[tuple(near)]
        self.toward_water = np.arctan2(t.Y[tuple(near)] - t.Y, t.X[tuple(near)] - t.X)

    def _toe(self):
        """Ground below cliffs and outcrops, where the soil and the water that they shed collect."""
        site, t = self.site, self.site.terrain
        rock = (site.natural_slope > 36).astype(float)
        for p in site.placements:
            if p.asset.category == "geology":
                view = t.window(p.x, p.y, 0.5 * max(p.box.hx, p.box.hy))
                rock[view] = 1
        self.toe = np.zeros(t.dem.shape)
        if rock.any():
            reach = (5.0 / t.dy, 5.0 / t.dx)
            weight = ndimage.gaussian_filter(rock, reach)
            height = ndimage.gaussian_filter(rock * t.dem, reach) / np.maximum(weight, 1e-6)
            self.toe = smoothstep(0.04, 0.20, weight) * smoothstep(0.3, 2.0, height - t.dem) * (rock < 1)
            self.moisture = np.clip(self.moisture + 0.22 * self.toe, 0, 1)


def _burn_field(site: Site, ground: _Ground) -> np.ndarray:
    """Severity that climbs dry sunlit slopes and crests and spares wet draws."""
    t = site.terrain
    rank = np.searchsorted(np.sort(t.wetness, axis=None), t.wetness) / t.wetness.size  # some tiles have no creek
    patch = _noise(site, ("burn",), 0.42 * min(t.size), 4, 0.55)
    severity = 0.62 + 0.30 * (t.sun - 0.5) + 0.22 * (t.ridge - 0.5) + 0.26 * patch - 1.0 * smoothstep(0.62, 0.95, rank)
    return np.clip(severity, 0, 1) * smoothstep(0, 6, ground.clear - ground.buffer) * (ground.shore > 0)


class _Stand:
    """The trees as arrays, stepped through the years."""

    def __init__(self, site: Site, spec: BiomeSpec, ground: _Ground, density: float, buffer: float):
        self.site, self.spec, self.ground = site, spec, ground
        self.density, self.buffer = density, buffer
        self.rng = site.rng("stand")
        t = site.terrain
        self.hectares = t.size[0] * t.size[1] / 1e4
        self.names = list(dict.fromkeys([*spec.canopy, *spec.floodplain]))
        self.cohort = np.exp(spec.ages * np.clip(_noise(site, ("cohorts",), 0.8 * spec.grove_m, 2), -2, 2))
        life = [LIFE[n] for n in self.names]
        self.shade, self.growth = np.array([k.shade for k in life]), np.array([k.growth for k in life])
        self.spread = np.array([k.spread for k in life])
        self.full = np.array([asset(n).height * spec.stature.get(n, 1.0) for n in self.names])
        # Crowns in a stand reach part of the width they have in the open.
        self.slender = np.array([asset(n).crown_radius / asset(n).height for n in self.names]) * spec.crown
        # Sparse stands and dry ground compete below ground over far more room than their crowns cover.
        self.pressure = lerp(3.0, 0.72, density**0.7) / spec.closure
        self.stride = _cell(t)
        self.cell = self.stride * (t.dx + t.dy) / 2
        self.shape = tuple(-(-n // self.stride) for n in t.dem.shape)
        self.side = ground.side_light[:: self.stride, :: self.stride]
        # Safe sites come in patches of a few metres: bare soil, moss, shelter from browsing.
        self.safe = np.exp(1.5 * _noise(site, ("safe sites",), 11.0, 3, 0.6) - 0.9)
        self.fit = np.stack([self._suit(n) for n in self.names])
        wind = site.rng("wind")
        self.downwind = float(wind.uniform(0, 2 * math.pi))
        self.dead: list[Dead] = []
        self.gaps: list[tuple[float, float, float]] = []
        n = 0
        self.x, self.y, self.h, self.vigour, self.top = (np.zeros(n) for _ in range(5))
        self.lean_x, self.lean_y, self.age = np.zeros(n), np.zeros(n), np.zeros(n)
        self.kind = np.zeros(n, int)

    def _suit(self, name: str) -> np.ndarray:
        t, g, spec = self.site.terrain, self.ground, self.spec
        niche = asset(name).niche
        fit = spec.canopy.get(name, 0.0) * suitability(niche, g.moisture, t.height, t.sun)
        if name in spec.floodplain and g.has_water:
            band = smoothstep(0.1, 0.5, g.above) * (1 - smoothstep(3.0, 6.5, g.above)) * (1 - smoothstep(16, 34, g.shore))
            fit = np.maximum(fit, 1.6 * spec.floodplain[name] * band)
        patch = _noise(self.site, ("patch", name), 1.4 * spec.grove_m, 2)
        return fit * np.exp(0.9 * patch)

    def _at(self, grid, x, y):
        return self.site.terrain.sample(grid, x, y)

    def _nearest(self, x, y):
        t = self.site.terrain
        row = np.clip(np.rint((t.bounds[3] - y) / t.dy).astype(int), 0, t.dem.shape[0] - 1)
        col = np.clip(np.rint((x - t.bounds[0]) / t.dx).astype(int), 0, t.dem.shape[1] - 1)
        return row, col

    def _coarse(self, x, y):
        t = self.site.terrain
        return np.array([(t.bounds[3] - y) / (self.stride * t.dy), (x - t.bounds[0]) / (self.stride * t.dx)])

    @property
    def crown(self) -> np.ndarray:
        """Crown radii in metres. The suppressed carry narrow ones."""
        return self.h * self.slender[self.kind] * (0.6 + 0.4 * np.clip(self.vigour, 0, 1))

    # Light -------------------------------------------------------------------------

    def _layers(self):
        """Leaf area over the ground by height class, and the width its crowns were smeared with."""
        layers, widths = np.zeros((len(_EDGES) - 1, *self.shape)), np.ones(len(_EDGES) - 1)
        if len(self.x):
            level = np.searchsorted(_EDGES, self.h, side="right") - 1
            row, col = np.rint(self._coarse(self.x, self.y)).astype(int)
            row, col = row.clip(0, self.shape[0] - 1), col.clip(0, self.shape[1] - 1)
            area = CROWN_LAI * math.pi * self.crown**2 / self.cell**2
            for k in np.unique(level):
                own = level == k
                widths[k] = max(0.5, 0.55 * float(self.crown[own].mean()))
                np.add.at(layers[k], (row[own], col[own]), area[own])
                layers[k] = ndimage.gaussian_filter(layers[k], widths[k] / self.cell, mode="nearest", truncate=2.5)
        return layers, widths

    def light(self):
        """Light on every crown, from 0 to 1, and the direction in which it grows brighter."""
        layers, widths = self._layers()
        above = np.cumsum(layers[::-1], axis=0)[::-1]  # leaf area in a class and all taller ones
        level = np.searchsorted(_EDGES, self.h, side="right") - 1
        at = self._coarse(self.x, self.y)
        own = CROWN_LAI * math.pi * self.crown**2 / (2 * math.pi * np.maximum(widths[level], 0.3 * self.cell) ** 2)
        leaf, gx, gy = np.zeros(len(self.x)), np.zeros(len(self.x)), np.zeros(len(self.x))
        for k in np.unique(level):
            mine = level == k
            taller = above[k + 1] if k + 1 < len(above) else np.zeros(self.shape)
            field_ = taller + 0.5 * layers[k]
            south, east = np.gradient(field_, self.cell)
            leaf[mine] = ndimage.map_coordinates(field_, at[:, mine], order=1, mode="nearest") - 0.5 * own[mine]
            gx[mine] = -ndimage.map_coordinates(east, at[:, mine], order=1, mode="nearest")
            gy[mine] = ndimage.map_coordinates(south, at[:, mine], order=1, mode="nearest")
        side = ndimage.map_coordinates(self.side, at, order=1, mode="nearest")
        light = np.exp(-EXTINCTION * self.pressure * np.maximum(0, leaf))
        return light + (1 - light) * side, gx, gy

    def floor_light(self, over: float = 2.5) -> np.ndarray:
        """Light under everything taller than ``over`` metres, on the DEM grid."""
        layers, _ = self._layers()
        leaf = layers[np.searchsorted(_EDGES, over, side="right") - 1 :].sum(0)
        light = np.exp(-EXTINCTION * leaf)
        light = light + (1 - light) * self.side
        t = self.site.terrain
        return np.clip(t._refine(light, self.stride), 0, 1)

    def _response(self, light, kind):
        """Growth relative to full light. The tolerant live on little, the others outrun them in the open."""
        shade = self.shade[kind]
        floor, half = 0.015 + 0.17 * (1 - shade), 0.09 + 0.30 * (1 - shade)
        return np.clip((light - floor) / (light - floor + half) * (1 - floor + half) / (1 - floor), -0.5, 1)

    # Life --------------------------------------------------------------------------

    def add(self, x, y, kind, h, age=0.0):
        t, rng = self.site.terrain, self.rng
        n = len(x)
        # Moist ground and shelter raise tall trees, crests and thin soil stunt them, and no two inherit the same.
        site_index = 0.80 + 0.26 * self._at(self.ground.moisture, x, y) - 0.20 * self._at(t.ridge, x, y) ** 2
        site_index *= 0.72 + 0.28 * self._at(self.ground.capacity, x, y)
        site_index *= self._at(self.cohort, x, y)
        top = self.full[kind] * site_index * np.clip(rng.normal(1.0, 0.15, n), 0.58, 1.36)
        for name, value in (
            ("x", x), ("y", y), ("kind", kind), ("h", np.minimum(h, 0.97 * top)), ("top", top), ("vigour", np.full(n, 0.7)),
            ("lean_x", np.zeros(n)), ("lean_y", np.zeros(n)), ("age", np.full(n, float(age))),
        ):  # fmt: skip
            setattr(self, name, np.concatenate([getattr(self, name), value]))

    def _keep(self, alive):
        for name in ("x", "y", "kind", "h", "top", "vigour", "lean_x", "lean_y", "age"):
            setattr(self, name, getattr(self, name)[alive])

    def _rooted(self, x, y, radius):
        """Whether a tree may stand at points, given how far its crown reaches."""
        x0, y0, x1, y1 = self.site.terrain.bounds
        inside = (x > x0 + 0.8) & (x < x1 - 0.8) & (y > y0 + 0.8) & (y < y1 - 0.8)
        row, col = self._nearest(x, y)
        g = self.ground
        return inside & g.plantable[row, col] & ~g.glade[row, col] & (g.clear[row, col] > self.buffer + 0.4 + 0.45 * radius) & (g.shore[row, col] > 1.0)

    def _species(self, x, y, weights=1.0):
        """A species for each point by how well it suits the ground, and how well that is."""
        row, col = self._nearest(x, y)
        fit = self.fit[:, row, col] * weights
        total = fit.sum(0)
        pick = (np.cumsum(fit / np.maximum(total, 1e-9), 0) < self.rng.random(len(x))).sum(0).clip(0, len(self.names) - 1)
        return pick, total

    def _scatter(self, count: int):
        x0, y0, x1, y1 = self.site.terrain.bounds
        return self.rng.uniform(x0, x1, count), self.rng.uniform(y0, y1, count)

    def survivors(self):
        """Groups of old trees that outlived whatever cleared the ground before this stand."""
        rng = self.rng
        count = rng.poisson(self.spec.veterans * self.hectares * lerp(0.5, 1.0, self.density))
        x, y = self._scatter(max(24, 4 * count))
        capacity = self._at(self.ground.capacity, x, y)
        kind, total = self._species(x, y)
        good = np.flatnonzero(self._rooted(x, y, 4.0) & (rng.random(len(x)) < capacity * np.minimum(1, 1.6 * total)))[: max(3, count // 2)]
        members = rng.integers(1, 4, len(good))
        at = np.repeat(good, members)[: max(3, count)]
        x, y = x[at] + rng.normal(0, 5.0, len(at)), y[at] + rng.normal(0, 5.0, len(at))
        fine = self._rooted(x, y, 4.0)
        first = len(self.x)
        self.add(x[fine], y[fine], kind[at][fine], np.full(fine.sum(), 0.0), 120.0)
        self.top[first:] *= rng.uniform(1.05, 1.28, len(self.x) - first)
        self.h[first:] = self.top[first:] * rng.uniform(0.74, 0.94, len(self.x) - first)

    def recruit(self, years: float):
        """Seed falls around parents and in broods where the ground is safe, and light decides what takes."""
        rng, spec = self.rng, self.spec
        broods = rng.poisson(1.5 * spec.recruits * self.hectares * years / 10 * lerp(0.10, 1.0, self.density**0.9))
        x, y = self._scatter(broods)
        kind, _ = self._species(x, y)
        parents = np.flatnonzero(self.h > 0.3 * self.full[self.kind]) if len(self.x) else np.array([], int)
        if len(parents):
            seeded = rng.random(broods) < 0.72  # the rest blew in from outside the tile
            odds = self.crown[parents] ** 2
            tree = rng.choice(parents, broods, p=odds / odds.sum())
            reach = self.spread[self.kind[tree]] * rng.gamma(1.6, 0.62, broods)
            angle = rng.uniform(0, 2 * math.pi, broods)
            x = np.where(seeded, self.x[tree] + reach * np.cos(angle), x)
            y = np.where(seeded, self.y[tree] + reach * np.sin(angle), y)
            kind = np.where(seeded, self.kind[tree], kind)
        inside = self._rooted(x, y, 0.5)
        x, y, kind = x[inside], y[inside], kind[inside]
        if not len(x):
            return
        row, col = self._nearest(x, y)
        fit = np.minimum(1, 1.8 * self.fit[kind, row, col]) * np.clip(self.safe[row, col], 0, 2.5)
        takes = rng.random(len(x)) < 0.4 * fit * (0.08 + 0.92 * self.ground.capacity[row, col])
        x, y, kind = x[takes], y[takes], kind[takes]
        size = 1 + rng.geometric(0.30, len(x)).clip(0, 10)
        at = np.repeat(np.arange(len(x)), size)
        width = rng.gamma(2.0, 0.55, len(x))[at]
        x, y, kind = x[at] + rng.normal(0, 1, len(at)) * width, y[at] + rng.normal(0, 1, len(at)) * width, kind[at]
        fine = self._rooted(x, y, 0.3)
        self.add(x[fine], y[fine], kind[fine], rng.uniform(0.15, 0.7, fine.sum()))

    def step(self, years: float, remaining: float):
        """One period of growth, competition and death."""
        if not len(self.x):
            return
        rng = self.rng
        light, gx, gy = self.light()
        response = self._response(light, self.kind)
        self.vigour = 0.45 * self.vigour + 0.55 * response
        self.h += years * self.growth[self.kind] * np.maximum(0.02, response) ** 0.7 * np.maximum(0, 1 - (self.h / self.top) ** 2.2)
        self.age += years
        # Side light bends a stem while it is slender, and it keeps the bend.
        pull = np.hypot(gx, gy)
        bend = np.minimum(1, 3.0 * pull) * (1 - light) * (0.2 + 0.8 * np.exp(-self.h / 14)) * years / 8
        self.lean_x += 5.5 * bend * gx / np.maximum(pull, 1e-6)
        self.lean_y += 5.5 * bend * gy / np.maximum(pull, 1e-6)
        starved = np.clip((0.34 - self.vigour) / 0.5, 0, 1)
        rate = 0.0035 + 0.16 * starved + 0.030 * np.exp(-self.h / 0.9) + 0.012 * (self.h > 0.96 * self.top)
        dies = rng.random(len(self.x)) < 1 - np.exp(-years * rate)
        if (over := len(self.x) - int(MAX_STEMS_PER_HA * self.hectares)) > 0:
            dies[np.argsort(self.vigour + 0.05 * self.h)[:over]] = True
        for k in np.flatnonzero(dies & (self.h > 6.5)):
            since = remaining + rng.uniform(0, years)
            # A snag stands for some decades and then lies for some more.
            stood = rng.gamma(4.0, 3.0 + 0.45 * self.h[k])
            self._dies(k, "snag" if since < stood else "fallen", since)
        self._keep(~dies)

    def _dies(self, k: int, kind: str, years: float):
        self.dead.append(Dead(float(self.x[k]), float(self.y[k]), float(self.h[k]), int(self.kind[k]), kind, float(years)))

    def storm(self, share: float, years: float):
        """Wind opens ragged gaps where tall crowns stand exposed or their roots sit in wet soil."""
        if len(self.x) < 5:
            return
        t, rng = self.site.terrain, self.rng
        windward = -(np.cos(t.aspect - self.downwind)) * smoothstep(3, 20, t.slope)
        exposure = np.clip(0.30 + 0.9 * (t.ridge - 0.5) + 0.30 * windward, 0.05, 1.2)
        tall = smoothstep(9, 24, self.h)
        hazard = tall * (self._at(exposure, self.x, self.y) + 0.75 * smoothstep(0.55, 0.95, self._at(self.ground.moisture, self.x, self.y)))
        count = int(self.spec.storms * share * self.hectares * lerp(0.3, 1.0, self.density) + rng.random())
        if not hazard.sum() > 0:
            return
        alive = np.ones(len(self.x), bool)
        for _ in range(count):
            k = int(rng.choice(len(self.x), p=hazard / hazard.sum()))
            radius = float(np.clip(rng.lognormal(math.log(7.0), 0.38), 4, 15))
            u, v = rotate(self.x - self.x[k], self.y - self.y[k], -self.downwind)
            ragged = 0.35 * np.sin(3 * np.arctan2(v, u) + rng.uniform(0, 6.3)) + 0.2 * np.sin(5 * np.arctan2(v, u) + rng.uniform(0, 6.3))
            inside = np.hypot(u / 1.45, v) < radius * (1 + ragged)
            falls = inside & alive & (rng.random(len(self.x)) < np.where(self.h > 6.5, 0.45 + 0.5 * tall, 0.30))
            alive &= ~falls
            self.gaps.append((float(self.x[k]), float(self.y[k]), radius))
            for j in np.flatnonzero(falls & (self.h > 6.5)):
                self._dies(j, str(rng.choice(["thrown", "fallen", "snag"], p=[0.58, 0.24, 0.18])), years)
        self._keep(alive)

    def run(self, years: int):
        """Grow the stand and leave its last seedlings standing."""
        steps = int(np.clip(round(years / STEP_YEARS), 1, 24))
        length = years / steps
        storms = {max(1, round(f * steps)): s for f, s in ((0.45, 0.25), (0.72, 0.4), (0.86, 0.35))}
        self.survivors()
        for k in range(steps):
            remaining = years - (k + 1) * length
            self.recruit(length * (1.6 if k == 0 else 1.0))
            self.step(length, remaining)
            if k in storms:
                self.storm(storms[k], remaining + float(self.rng.uniform(0, length)))
        self.recruit(1.3 * length)

    def burnt(self):
        """Fire takes the small and the thin-barked first. Returns the severity at each living tree."""
        severity = self._at(self.site.burn, self.x, self.y)
        killed = severity * np.exp(-self.h / 30) > self.rng.uniform(0.12, 0.5, len(self.x))
        gone = killed & (self.h < 4)  # nothing is left of a sapling
        self._keep(~gone)
        return severity[~gone]


class _Planter:
    """Puts what the stand holds on the site."""

    def __init__(self, site: Site, spec: BiomeSpec, stand: _Stand, native: float, buffer: float):
        self.site, self.spec, self.stand, self.native, self.buffer = site, spec, stand, native, buffer
        self.ground, self.rng = stand.ground, site.rng("planting")
        self.names: dict[str, int] = {}
        self.strata = dict.fromkeys(STRATA, 0)
        self.deadwood: dict[str, int] = {}
        self.logs: list[tuple[Placement, float, float, float, float]] = []  # start, end, radius and top along +X
        self.thickets: list[tuple[float, float, float]] = []

    # One object ---------------------------------------------------------------------

    def _stand_up(self, variant, x, y, yaw, scale, role, *, foot: float, gap=0.3, align=False, lift=0.0, seat=None, over=False) -> bool:
        """Plant something by its foot. Crowns may meet, stems may not stand in another object."""
        site = self.site
        t = site.terrain
        box = Box(x, y, foot, foot, math.cos(yaw), math.sin(yaw))
        if not site.inside(box, 0.3) or (not over and site.solids.blocked(box, gap)):
            return False
        # The uphill side of the foot is buried far enough for the downhill side to stay in the ground.
        sink = 0.0 if align else 0.8 * foot * math.tan(math.radians(min(38.0, _read(t, t.slope, x, y))))
        site.placements.append(Placement(variant, x, y, yaw, scale, role, box, align, lift=lift - sink, over=over, seat=seat, terrain=t))
        self._count(variant.asset)
        return True

    def _count(self, name: str):
        self.names[name] = self.names.get(name, 0) + 1

    def _lay(self, name: str, variant, x, y, yaw, scale, start: float, end: float, *, role="deadwood", half: float, sink: float, collar: float):
        """Lay a long object where the ground under it is even, turning it a little to find that. Coordinates run along +X."""
        site, t, best = self.site, self.site.terrain, None
        for turn in (0.0, 0.14, -0.14, 0.3, -0.3, 0.5, -0.5):
            a = yaw + turn
            c, s = math.cos(a), math.sin(a)
            middle, reach = 0.5 * (start + end) * scale, 0.5 * (end - start) * scale
            box = Box(x + middle * c, y + middle * s, reach, half * scale, c, s)
            if not site.inside(box) or site.solids.blocked(box, 0.15):
                continue
            along = np.linspace(start, end, 9) * scale
            px, py = x + along * c, y + along * s
            if t.sample(self.ground.shore, px, py).min() < -0.4 or t.sample(self.ground.clear, px, py).min() < 0.8 + min(self.buffer, 2.0):
                continue
            # Cover the full trunk between samples, including its ends on a bend in the bank.
            margin = (1.0 if name == "fallen_nurse_log" else 0.1) + math.hypot(box.hy, reach / (len(along) - 1))
            if min(t.sample(t.water_distance, px, py).min(), t.sample(self.ground.shore, px, py).min()) < margin:
                continue
            probe = Placement(variant, x, y, a, scale, role, box, True, terrain=t)
            u = probe._axes()[:, 0]
            line = t.elevation(x, y) + along * u[2] / math.hypot(u[0], u[1])
            error = t.elevation(px, py) - line  # positive where the ground rises above the axis
            miss = max(0.0, float(error.max()) - 0.12) + 0.6 * max(0.0, -float(error.min()) - 0.15)
            if best is None or miss < best[0]:
                best = (miss, probe, float(np.median(error)))
        if best is None or best[0] > 0.6 * scale + 0.15:
            return None
        _, p, offset = best
        # The compiler lowers whatever has no lift until its highest end touches the ground. A log bridges the
        # hollows instead, and the seedlings on its back rely on its height.
        height = float(np.clip(offset, -0.15, 0.15)) - sink * scale
        p.lift = max(height, 0.01)
        p.seat = Seat(sink_m=round(p.lift - height, 3), collar=collar)
        site.solids.add(p.box, 0.1)
        site.placements.append(p)
        self._count(name)
        return p

    # Rocks and deadwood ----------------------------------------------------------------

    def rocks(self):
        site, spec, g, rng = self.site, self.spec, self.ground, self.rng
        t = site.terrain
        already = sum(p.asset.category == "geology" for p in site.placements)
        target = round(spec.rocks_per_ha * self.stand.hectares) - already
        names, odds = list(spec.rocks), np.array(list(spec.rocks.values()))
        # Rock shows where soil is thin: on crests and steep convex ground.
        bare = smoothstep(0.35, 0.9, t.ridge) * 0.7 + smoothstep(8, 26, t.slope) * 0.6 + 0.12
        done = 0
        for _ in range(40 * max(0, target)):
            if done >= target:
                break
            x, y = rng.uniform(t.bounds[0], t.bounds[2]), rng.uniform(t.bounds[1], t.bounds[3])
            if rng.random() > t.sample(bare, x, y):
                continue
            name = str(rng.choice(names, p=odds / odds.sum()))
            entry, scale = asset(name), float(np.clip(rng.lognormal(-0.35, 0.35), 0.35, 1.25))
            reach = 0.5 * scale * max(entry.footprint[:2])
            if t.sample(g.shore, x, y) < reach + 1.0 or t.sample(g.clear, x, y) < self.buffer + reach + 1:
                continue
            variant = site.pool.draw(name, rng, lambda r, i: ({}, {"moisture": r.uniform(0.2, 0.5), "weathering": r.uniform(0.3, 0.8)}), size=3)
            yaw = rng.uniform(0, 2 * math.pi)
            box = site.box(variant, x, y, yaw, scale)
            if not site.inside(box) or site.solids.blocked(box, 2.0):
                continue
            seat = Seat(round(0.06 * scale * entry.height, 3), 0.6)
            site.placements.append(Placement(variant, x, y, yaw, scale, "geology", box, entry.align, seat=seat, terrain=t))
            site.solids.add(box, 0.3)
            site.spread(box, 3.0, gravel=0.45)
            self._count(name)
            done += 1

    def dead(self):
        """Lay the thrown and the fallen, and stand the snags, up to what the biome keeps."""
        site, spec, rng, stand = self.site, self.spec, self.rng, self.stand
        t = site.terrain
        room = lerp(0.35, 1.0, stand.density) * stand.hectares
        dead = [d for d in stand.dead if d.years < 70 and t.sample(self.ground.clear, d.x, d.y) > 1.5 + self.buffer]
        # Recent and big wood is what lasts.
        dead.sort(key=lambda d: (d.kind != "thrown", -d.height * (1 - d.years / 90) * rng.uniform(0.6, 1.4)))
        left = {"thrown": 0.45 * spec.logs * room, "fallen": 0.55 * spec.logs * room, "snag": spec.snags * room}
        wet = float(np.clip(self.ground.moisture.mean() + 0.2, 0.2, 0.9))
        burnt = 0.8 if spec.burn else 0.0
        for d in dead:
            if left[d.kind] < 1:
                continue
            decay = "old" if d.years > 24 else "fresh"
            if d.kind == "thrown":
                placed = self._throw(d, decay, wet, burnt)
            elif d.kind == "snag":
                placed = self._snag(d, decay)
            else:
                placed = self._log(d.x, d.y, stand.downwind + rng.normal(0, 0.9), d.height, d.years, wet, burnt)
            left[d.kind] -= bool(placed)
        for _ in range(rng.poisson(0.16 * spec.logs * room)):
            self._stump(burnt)

    def _throw(self, d: Dead, decay: str, wet: float, burnt: float):
        rng, name = self.rng, "windthrow_rootwad_log"
        old = decay == "old"

        def make(r, k):
            return {"decay": r.uniform(0.55, 0.9) if old else r.uniform(0.05, 0.35)}, {
                "moisture": wet, "age": 0.8 if old else 0.2, **_burnt(burnt if old else 0.0)}  # fmt: skip

        variant = self.site.pool.draw(name, rng, make, group=decay, size=4)
        scale = float(np.clip(d.height / 21, 0.55, 1.45))
        yaw = self.stand.downwind + rng.normal(0, 0.26)
        p = self._lay(name, variant, d.x, d.y, yaw, scale, -0.8, 11.3, half=0.55, sink=0.06, collar=0.35)
        if p is None:
            return None
        self._tally("windthrow_rootwad_log")
        # The roots left a hollow behind the plate, which the plate slowly fills again.
        t, c, s = self.site.terrain, math.cos(p.yaw), math.sin(p.yaw)
        px, py, reach = p.x - 1.25 * scale * c, p.y - 1.25 * scale * s, 1.35 * scale
        view = t.window(px, py, 2 * reach)
        r = np.hypot(t.X[view] - px, t.Y[view] - py) / reach
        hollow = (0.10 if old else 0.22) * min(1.0, scale) * (1 - smoothstep(0.2, 1.15, r))
        t.dem[view] -= hollow * smoothstep(0.5, 2.0, self.ground.shore[view]) * t.inland(view)
        if old:
            self.logs.append((p, 3.0, 10.4, 0.21 * scale, 0.42 * scale))
        return p

    def _log(self, x, y, yaw, height: float, years: float, wet: float, burnt: float):
        rng, name = self.rng, "fallen_nurse_log"
        old = years > 24

        def make(r, k):
            return {"diameter": r.uniform(0.75, 1.0)}, {"age": r.uniform(0.6, 0.95) if old else r.uniform(0.1, 0.4), "moisture": wet,
                                                        "weathering": r.uniform(0.2, 0.7), **_burnt(burnt)}  # fmt: skip

        variant = self.site.pool.draw(name, rng, make, group="old" if old else "fresh", size=4)
        if old and rng.random() < 0.4:  # left by the forest that stood here before
            height = rng.uniform(0.7, 1.0) * float(np.median(self.stand.full))
        scale = float(np.clip(height / 26, 0.32, 1.15))
        # The model lies half bedded already.
        p = self._lay(name, variant, x, y, yaw, scale, -5.2, 5.2, half=0.7, sink=-0.04 if old else -0.16, collar=0.45 if old else 0.2)
        if p is None:
            return None
        self._tally(name)
        if old:
            self.logs.append((p, -4.4, 4.4, 0.4 * scale, 0.5 * scale))
        return p

    def _snag(self, d: Dead, decay: str):
        rng, burn = self.rng, _read(self.site.terrain, self.site.burn, d.x, d.y)
        if burn > 0.45:
            name, variant = "wildfire_burned_snag", self.site.pool.draw("wildfire_burned_snag", rng, _charred, size=6)
            scale = float(np.clip(d.height / 20, 0.4, 1.4))
            lift = asset(name).lift * scale
        else:
            old, name, lift = decay == "old", "forest_standing_snag", 0.0

            def make(r, k):
                level = r.uniform(0.6, 0.95) if old else r.uniform(0.1, 0.45)
                height = (r.uniform(6.5, 10.5) if old else r.uniform(11, 16.5))
                return {"decay": level, "height": height, "dbh": 0.055 * height + 0.04 if old else 0.042 * height, "lean_deg": abs(r.normal(0, 3.5))}, {
                    "moisture": r.uniform(0.3, 0.7), "weathering": level}  # fmt: skip

            variant = self.site.pool.draw(name, rng, make, group=decay, size=5)
            scale = float(np.clip(d.height / 20, 0.45, 1.5))
        if self.site.stems.crowded(d.x, d.y, 0.5) or not self._stand_up(variant, d.x, d.y, rng.uniform(0, 6.283), scale, "deadwood", foot=0.35 * scale, lift=lift):
            return None
        self.site.stems.add(d.x, d.y, 0.8)
        self.site.solids.add(self.site.placements[-1].box, 0.1)  # a trunk that falls later comes down beside it
        self.strata["emergent and snag"] += 1
        self._tally(name)
        return True

    def _stump(self, burnt: float):
        rng, t, name = self.rng, self.site.terrain, "weathered_tree_stump"
        x, y = (float(v[0]) for v in self.stand._scatter(1))
        if rng.random() > t.sample(self.ground.capacity, x, y) or not _read(t, self.ground.plantable, x, y):
            return
        make = lambda r, k: ({}, {"age": r.uniform(0.4, 0.95), "weathering": r.uniform(0.3, 0.9), "moisture": r.uniform(0.3, 0.7), **_burnt(burnt)})
        scale = float(rng.uniform(0.45, 0.95))
        sink = -asset(name).lift * scale
        if self._stand_up(self.site.pool.draw(name, rng, make, size=4), x, y, rng.uniform(0, 6.283), scale, "deadwood", foot=0.7 * scale,
                          align=asset(name).align, seat=Seat(round(sink, 3), 0.6)):
            self.site.solids.add(self.site.placements[-1].box, 0.1)
            self._tally(name)

    def _tally(self, name: str):
        self.deadwood[name] = self.deadwood.get(name, 0) + 1

    # Trees ---------------------------------------------------------------------------

    def trees(self, severity: np.ndarray | None):
        """Every living tree, the tallest first, so that a sapling gives way to a trunk."""
        s, rng, site = self.stand, self.rng, self.site
        light, _, _ = s.light()
        lean = np.minimum(np.hypot(s.lean_x, s.lean_y), 16.0)
        toward = np.arctan2(s.lean_y, s.lean_x)
        crown = s.crown
        tall = float(np.percentile(s.h[s.h > SAPLING_M], 60)) if (s.h > SAPLING_M).sum() > 8 else 12.0
        draw = rng.random((len(s.x), 3))
        planted = np.zeros(len(s.x), bool)
        for k in np.argsort(-s.h, kind="stable"):
            x, y, h, name = float(s.x[k]), float(s.y[k]), float(s.h[k]), s.names[s.kind[k]]
            girth = 0.012 * h + 0.05
            room = max(2.4 * girth + 0.12, self.spec.spacing * h if h > SAPLING_M else 0.0)
            if site.stems.crowded(x, y, room):
                continue
            burn = 0.0 if severity is None else float(severity[k])
            tilt = float(lean[k]) * (1.0 if h < ADULT_M else 0.8)
            if not self._tree(name, x, y, h, float(crown[k]), float(light[k]), tilt, float(toward[k]), burn, girth, draw[k]):
                continue
            site.stems.add(x, y, room)
            if burn >= _BURN_CLASSES[-1][0]:  # only its snag stands
                self.strata["emergent and snag"] += 1
                continue
            planted[k] = True
            stratum = "floor" if h < 0.5 else "low shrub" if h < 1.5 else "tall shrub and sapling" if h < SAPLING_M else (
                "subcanopy" if h < 0.72 * tall else "canopy" if h < 1.4 * tall else "emergent and snag")  # fmt: skip
            self.strata[stratum] += 1
        s._keep(planted)

    def _tree(self, name, x, y, h, crown, light, lean, toward, burn, girth, draw) -> bool:
        site, rng, entry, life = self.site, self.rng, asset(name), LIFE[name]
        level = next((char for bound, char in _BURN_CLASSES if burn < bound), 1.0)
        if level == 1.0:
            if h < 4:
                return False
            variant, scale = site.pool.draw("wildfire_burned_snag", rng, _charred, size=6), float(np.clip(h / 19, 0.3, 1.5))
            done = self._stand_up(variant, x, y, rng.uniform(0, 6.283), scale, "deadwood", foot=girth, lift=asset("wildfire_burned_snag").lift * scale)
            if done:
                self._tally("wildfire_burned_snag")
            return done
        species = entry.niche.species_id
        young = h < min(ADULT_M, 0.6 * entry.height)
        # The compiler can lean its own trees, which the models of grown ones cannot do, so those that lean the most are its.
        share = self.native * (1.0 if lean < 4 or young else 2.5)
        sapling = young and h <= 7
        if species and level == 0 and h > 1.0 and draw[0] < share and (sapling or not young) and self._open(x, y, girth):
            plant = {"x": round(x, 3), "y": round(y, 3), "species_id": species, "height_m": round(h, 2),
                     "crown_radius_m": round(max(0.25, (0.9 if sapling else 1.15) * crown), 2), "health": round(0.86 + 0.14 * float(draw[1]), 2)}  # fmt: skip
            if sapling:
                plant["form"] = "sapling"
            if lean > 1:
                plant |= {"lean_deg": round(lean, 1), "lean_azimuth_deg": round(math.degrees(toward), 1)}
            site.vegetation.append(plant)
            self._count(name)
            return True
        if young and life.juvenile:
            return self._sapling(life.juvenile, x, y, h, light, lean, toward, level, girth)
        group, size = (f"burn {level}", 2) if level else ("", FORMS)
        variant = site.pool.draw(name, rng, lambda r, i, s=level: _tree_state(r, s), group=group, size=size)
        role = "sapling" if h < SAPLING_M else "canopy"
        return self._stand_up(variant, x, y, rng.uniform(0, 6.283), h / entry.height, role, foot=0.12 + girth, lift=min(0.0, entry.lift))

    def _open(self, x, y, girth) -> bool:
        box = Box(x, y, girth, girth)
        return self.site.inside(box, 0.3) and not self.site.solids.blocked(box, 0.3)

    def _sapling(self, juvenile, x, y, h, light, lean, toward, burn, girth, *, lift=0.0, over=False) -> bool:
        """A young tree in the size, light and lean class nearest to its own."""
        rng, (plugin, species) = self.rng, juvenile
        size = int(np.argmin(np.abs(np.log(np.array(JUVENILE_M) / h))))
        bright, bent = light > 0.45, lean > 5
        height = JUVENILE_M[size]

        def make(r, k):
            return {"species": species, "height": height, "light": r.uniform(0.6, 1.0) if bright else r.uniform(0.05, 0.4),
                    "lean_deg": r.uniform(7, 13) if bent else r.uniform(0, 3)}, {"moisture": r.uniform(0.4, 0.7), **_burnt(burn)}  # fmt: skip

        variant = self.site.pool.draw(plugin, rng, make, group=f"{species} {height} {bright} {bent} {burn}", size=3 if size else 4)
        yaw = toward + rng.normal(0, 0.25) if bent else rng.uniform(0, 6.283)
        return self._stand_up(variant, x, y, yaw, h / height, "sapling", foot=0.04 + 0.6 * girth, gap=0.15, lift=lift, over=over)

    def nursery(self):
        """Seedlings in a line on every old log, with ferns along its shaded flanks."""
        rng, t = self.rng, self.site.terrain
        tolerant = [LIFE[n].juvenile for n in self.stand.names if LIFE[n].juvenile and LIFE[n].juvenile[0] == CONIFER and LIFE[n].shade > 0.45]
        firs = tolerant or [LIFE[n].juvenile for n in self.stand.names if LIFE[n].juvenile and LIFE[n].shade > 0.45]
        if not firs or self.spec.burn:
            return
        for p, start, end, radius, top in self.logs:
            axis, side = p._axes()[:, 0], (-math.sin(p.yaw), math.cos(p.yaw))
            length = (end - start) * p.scale
            for _ in range(rng.poisson(1.1 * length)):
                s = rng.uniform(start, end) * p.scale
                off = rng.normal(0, 0.28) * radius
                x, y = p.x + s * axis[0] + off * side[0], p.y + s * axis[1] + off * side[1]
                on = t.elevation(p.x, p.y) + p.lift - p.seat.sink_m + s * axis[2] + top - 0.5 * off * off / max(radius, 0.1)
                h = float(np.clip(rng.lognormal(math.log(0.42), 0.5), 0.18, 1.5))
                self._sapling(firs[int(rng.integers(len(firs)))], float(x), float(y), h, 0.3, 0.0, 0.0, 0.0, 0.02,
                              lift=float(on - t.elevation(x, y)) - 0.03, over=True)  # fmt: skip
                self.strata["floor" if h < 0.5 else "herb"] += 1
            for _ in range(rng.poisson(0.55 * length)):
                s, hand = rng.uniform(start, end) * p.scale, rng.choice([-1, 1])
                off = hand * (radius + rng.uniform(0.35, 1.0))
                self._fern(float(p.x + s * axis[0] + off * side[0]), float(p.y + s * axis[1] + off * side[1]), rng.uniform(0.4, 0.9))

    def _fern(self, x, y, scale):
        if _read(self.site.terrain, self.ground.plantable, x, y):
            variant = self.site.pool.draw("sword_fern_cluster", self.rng, _plant_state, size=6)
            if self._stand_up(variant, x, y, self.rng.uniform(0, 6.283), float(scale), "understory", foot=0.12, gap=0.0, align=True):
                self.strata["herb"] += 1
                return True
        return False

    # Below the trees --------------------------------------------------------------------

    def water_side(self):
        """Bands by height above the water: sedge at the edge, a thicket over the bank."""
        g = self.ground
        if not g.has_water:
            return
        lush = lerp(0.45, 1.0, self.stand.density)
        broken = _noise(self.site, ("bank",), 13.0, 2)
        for plant in self.spec.thicket:
            band = smoothstep(0.7, 1.5, g.shore) * (1 - smoothstep(4.5, 9.0, g.shore)) * smoothstep(-0.2, 0.15, g.above) * (1 - smoothstep(1.4, 3.0, g.above))
            self._sow(plant, lush * band * smoothstep(-1.0, 0.1, broken), "tall shrub and sapling", 0.52, water=0.6)
        for plant in self.spec.edge:
            band = smoothstep(-0.05, 0.25, g.shore) * (1 - smoothstep(1.4, 3.6, g.shore)) * (1 - smoothstep(0.5, 1.2, g.above))
            self._sow(plant, lush * band * smoothstep(-0.9, 0.5, -broken), "herb", 0.34, water=0.1)

    def plants(self, light: np.ndarray):
        g, spec = self.ground, self.spec
        burn = 1 - smoothstep(0.35, 0.8, self.site.burn)
        shrubby = lerp(0.35, 1.0, self.stand.density**0.7)
        inland = smoothstep(0.6, 2.5, g.shore)
        # Tall trunks on either side shade a narrow glade for most of the day, so the ferns of the forest carry it.
        light = np.where(g.glade, np.minimum(light, 0.3), light)
        for plant in sorted(spec.plants, key=lambda p: (p.herb, -asset(p.asset).height)):
            niche = asset(plant.asset).niche
            wants = niche.moisture if plant.moisture is None else plant.moisture
            fit = np.exp(-0.5 * (((g.moisture - wants) / (1.5 * niche.tolerance)) ** 2 + ((light - plant.light) / plant.spread) ** 2))
            patch = _noise(self.site, ("clump", plant.asset, *plant.params.values()), plant.clump_m, 3, 0.6)
            cover = fit * np.exp(1.1 * patch - 0.5) * burn * inland * shrubby
            if plant.herb and g.glade.any():
                cover = np.where(g.glade, np.maximum(cover, 0.9 * np.exp(0.7 * patch - 0.25) * inland), cover)
            if not plant.herb:
                # Edges of roads and clearings, and the foot of rocks, close with brush.
                cover = cover * (1 + 1.6 * g.side_light / 0.75 * (light > 0.3)) * (1 + 0.8 * g.toe)
            self._sow(plant, cover, "herb" if plant.herb else "low shrub", 0.36 if plant.herb else 0.50)

    def _sow(self, plant: Plant, cover: np.ndarray, stratum: str, room: float, *, water: float = 0.6):
        """Scatter a plant with a density in proportion to ``cover``. ``room`` is its spacing in crown diameters."""
        site, t, g, rng = self.site, self.site.terrain, self.ground, self.rng
        cover = np.where(g.plantable, np.clip(cover, 0, 2.2), 0.0)
        rate = plant.per_ha / 1e4 * t.dx * t.dy * cover
        total = float(rate.sum())
        if not total > 0:
            return
        entry = asset(plant.asset)
        count = rng.poisson(total)
        cells = np.searchsorted(np.cumsum(rate, axis=None), rng.random(count) * total).clip(0, rate.size - 1)
        row, col = np.unravel_index(cells, rate.shape)
        x = np.clip(t.x[col] + rng.uniform(-0.5, 0.5, count) * t.dx, t.bounds[0] + 0.5, t.bounds[2] - 0.5)
        y = np.clip(t.y[row] + rng.uniform(-0.5, 0.5, count) * t.dy, t.bounds[1] + 0.5, t.bounds[3] - 0.5)
        # Many small plants stand between a few big ones, and the best ground carries the biggest.
        size = lerp(*plant.size, np.clip(rng.beta(1.7, 2.0, count) + 0.25 * (cover[row, col] - 0.7), 0, 1))
        shore, clear, facing = t.sample(g.shore, x, y), t.sample(g.clear, x, y), g.toward_water[row, col]
        order = np.argsort(-size)
        bank = plant.asset == "riparian_alder_thicket"
        stems, group = self._lower(plant), " ".join(map(str, plant.params.values()))
        for k in order:
            crown = entry.crown_radius * size[k]
            if shore[k] < water or clear[k] < min(self.buffer, 2.0) + (0.45 if plant.herb else 0.75) * crown:
                continue
            px, py, spacing = float(x[k]), float(y[k]), 2 * room * crown
            if stems.crowded(px, py, spacing):
                continue
            yaw = float(facing[k] + rng.normal(0, 0.3)) if bank else rng.uniform(0, 6.283)
            variant = site.pool.draw(plant.asset, rng, lambda r, i: (plant.params, _plant_state(r, i)[1]), group=group, size=5 if plant.herb else FORMS)
            foot = min(0.6, (0.10 if plant.herb else 0.16) * crown)
            if self._stand_up(variant, px, py, yaw, float(size[k]), "understory", foot=foot, gap=0.05, align=entry.align, lift=min(0.0, entry.lift)):
                stems.add(px, py, spacing)
                height = entry.height * size[k]
                self.strata["tall shrub and sapling" if height > 2.2 and not plant.herb else stratum] += 1
                self.thickets.append((px, py, crown))

    def _lower(self, plant: Plant):
        """Shrubs keep apart from shrubs and herbs from herbs, while herbs do grow under shrubs."""
        name = "_herbs" if plant.herb else "_shrubs"
        if not hasattr(self, name):
            setattr(self, name, type(self.site.stems)(2.0))
        return getattr(self, name)

    # Masks ----------------------------------------------------------------------------

    def masks(self, light: np.ndarray):
        """Tell the ground what stands over it: crowns, and shrubs and saplings under them."""
        s, t = self.stand, self.site.terrain
        # Needles drift across a narrow glade.
        tall = np.maximum(1 - light, 0.7 * ndimage.gaussian_filter(self.ground.glade.astype(float), (2 / t.dy, 2 / t.dx)))
        self.site.canopy = np.maximum(self.site.canopy, tall * (self.ground.shore > -1))
        for p in self.site.placements:
            if p.asset.category == "tree":
                radius = max(0.6 * p.asset.crown_radius * p.scale, 1.5 * t.dx, 1.5 * t.dy)
                view = t.window(p.x, p.y, 1.3 * radius)
                shade = (1 - smoothstep(0.55, 1.25, np.hypot(t.X[view] - p.x, t.Y[view] - p.y) / radius)) * (1 - 0.6 * self.site.burn[view])
                self.site.canopy[view] = np.maximum(self.site.canopy[view], shade)
        low = np.zeros(t.dem.shape)
        small = s.h < SAPLING_M
        xs = np.concatenate([s.x[small], [p[0] for p in self.thickets]])
        ys = np.concatenate([s.y[small], [p[1] for p in self.thickets]])
        radius = np.concatenate([s.crown[small], [p[2] for p in self.thickets]])
        if len(xs):
            row, col = s._nearest(xs, ys)
            edges = [0.0, 0.5, 1.0, 1.8, 3.0, 99.0]
            for a, b in pairwise(edges):
                own = (radius >= a) & (radius < b)
                if own.any():
                    layer = np.zeros(t.dem.shape)
                    np.add.at(layer, (row[own], col[own]), 2.2 * math.pi * radius[own] ** 2 / (t.dx * t.dy))
                    width = 0.6 * float(radius[own].mean())
                    low += ndimage.gaussian_filter(layer, (width / t.dy, width / t.dx), truncate=2.5)
        low = 1 - np.exp(-0.6 * low)
        self.site.understory = low if self.site.understory is None else np.maximum(self.site.understory, low)


def _burnt(severity: float) -> dict:
    return {"burn_severity": severity} if severity else {}


def _tree_state(rng, burn):
    return {}, {"age": rng.uniform(0.3, 0.85), "moisture": rng.uniform(0.35, 0.7), "wind_damage": float(rng.choice([0.0, 0.0, 0.25, 0.45])), **_burnt(burn)}


def _plant_state(rng, k):
    return {}, {"age": rng.uniform(0.2, 0.8), "moisture": rng.uniform(0.4, 0.8)}


def _charred(rng, k):
    return {}, {"age": rng.uniform(0.2, 0.9), "burn_severity": rng.uniform(0.7, 1.0), "weathering": rng.uniform(0.2, 0.8)}


def grow(site: Site, biome: BiomeSpec, years: int = 80, *, density: float = 0.6, buffer: float = 0.0, native: float = 0.15) -> StandSummary:
    """Grow a stand for ``years`` around whatever the site already holds.

    ``density`` runs from open parkland at 0 to closed forest at 1. ``buffer`` widens the strip kept clear around roads and
    yards in metres. ``native`` is the share of trees written as ``vegetation`` entries, which the compiler grows from
    species_index.json and can lean.
    """
    if not 0 <= density <= 1 or not 0 <= native <= 1:
        raise ValueError("Density and the native share must lie between 0 and 1")
    if buffer < 0 or not 1 <= years <= 1000:
        raise ValueError("The buffer must not be negative, and a stand grows for 1 to 1000 years")
    first, planted = len(site.placements), len(site.vegetation)
    ground = _Ground(site, biome, density, buffer)
    stand = _Stand(site, biome, ground, density, buffer)
    planter = _Planter(site, biome, stand, native, buffer)
    planter.rocks()
    ground._toe()
    stand.run(years)
    severity = None
    if biome.burn:
        site.burn = np.maximum(site.burn, _burn_field(site, ground))
        severity = stand.burnt()
    planter.dead()
    planter.trees(severity)
    light = stand.floor_light()
    planter.nursery()
    planter.water_side()
    planter.plants(light)
    planter.masks(light)
    site.terrain.analyze()
    # Growth comes last, so the roads and the scrub at the border are the final ones.
    join_country(site)

    trees = stand.h > SAPLING_M
    area = float(ground.plantable.sum()) * site.terrain.dx * site.terrain.dy
    canopy = stand.h > 0.6 * np.percentile(stand.h[trees], 90) if trees.any() else trees

    def ratio(mask):
        value = clark_evans(stand.x[mask], stand.y[mask], area)
        return None if value is None else round(value, 3)

    h = stand.h
    skew = float(((h - h.mean()) ** 3).mean() / max(h.std(), 1e-9) ** 3) if len(h) > 8 else None
    crowns = stand.floor_light(5.0)
    return StandSummary(
        biome.name, density, years, int(trees.sum()), round(float(trees.sum()) / stand.hectares, 1), int((~trees).sum()),
        round(float((site.canopy > 0.3).mean()), 3), round(float((crowns[ground.plantable] > 0.62).mean()), 3) if area else 0.0,
        ratio(np.ones(len(h), bool)), ratio(~trees), ratio(canopy),
        {f"p{q}": round(float(np.percentile(h[trees], q)), 1) for q in (10, 25, 50, 75, 90, 99)} if trees.any() else {},
        None if skew is None else round(skew, 2),
        planter.strata, dict(sorted(planter.deadwood.items())), len(site.placements) - first, len(site.vegetation) - planted,
        dict(sorted(planter.names.items())),
    )  # fmt: skip


__all__ = ["StandSummary", "clark_evans", "grow"]
