"""Eight kilometres of country, and tiles cut out of it.

``Region.generate`` solves the land and its rivers once, then decides what covers it, where people settled and how
their roads run. ``pick_window`` finds a spot that suits a purpose, and ``window`` refines the land there into a
tile, the backdrop around it and its water. Tile and backdrop sample the same land and the same streams, and the
tile takes on the finest level of the backdrop toward its border, so the two meet without a step.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace

import numpy as np
from scipy import ndimage, sparse
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

from . import erosion, hydrology
from .contract import (
    HydroContract,
    RegionContract,
    RegionLevel,
    RegionRoad,
    RegionStructure,
    TreeMix,
)
from .earthwork import FOOT
from .erosion import CLIMATES, Drainage, Landscape, blur, cubic, edge, noise
from .geometry import (
    FAR,
    Point,
    at_once,
    fractal_noise,
    lerp,
    resample,
    rng_for,
    rotate,
    smooth_line,
    smoothstep,
)
from .hydrology import Stream
from .terrain import Terrain, Waterway

PURPOSES = ("settlement", "valley_bench", "camp", "harbour", "airfield", "forest", "ridge", "quarry", "rural", "wetland", "floodplain")
REACH = 0.2  # how far from the middle of a region a tile may lie, as a share of its extent
FADE_M = 60.0  # where the finest level of the backdrop gives way to the region
GROUND, CLIFF, GRASS, WATER = 1, 2, 3, 4
# Linear reflectance in red, green, blue and at 850 nm, averaged over the shade and gaps of a stand or a field.
_CONIFER, _BROADLEAF = (0.026, 0.038, 0.021, 0.21), (0.036, 0.056, 0.022, 0.34)
_MEADOW, _CURED = (0.070, 0.092, 0.038, 0.37), (0.185, 0.150, 0.085, 0.32)
_WATER, _SAND = (0.022, 0.034, 0.036, 0.012), (0.29, 0.245, 0.175, 0.39)
_CROPS = np.array([
    (0.050, 0.086, 0.028, 0.44), (0.066, 0.098, 0.034, 0.41), (0.215, 0.170, 0.090, 0.34), (0.150, 0.110, 0.072, 0.24),
    (0.108, 0.080, 0.054, 0.19), (0.092, 0.112, 0.044, 0.37), (0.176, 0.152, 0.080, 0.33),
])  # fmt: skip


@dataclass(frozen=True)
class Country:
    """What lives on the land of a climate."""

    datum: float  # elevation of its lowest ground
    soil: tuple[float, float, float, float]
    rock: tuple[float, float, float, float]
    forest: float  # share of the country under trees
    stems: float  # per hectare in a closed stand
    farmed: float  # share of the gentle ground under the plough
    cured: float
    conifer: float
    trees: tuple[tuple[str, float, float], ...]  # plugin, share and height
    roofs: tuple[str, ...]
    walls: tuple[tuple[float, float, float, float], ...]  # reflectance of roofs
    hamlets: int
    treeline: float = 1.0  # quantile of elevation above which no forest stands


_TILE, _SLATE, _TIN, _EARTH = (0.27, 0.12, 0.075, 0.33), (0.085, 0.085, 0.09, 0.11), (0.36, 0.36, 0.35, 0.40), (0.26, 0.19, 0.13, 0.33)
COUNTRIES = {
    "montane": Country(1650, (0.150, 0.122, 0.090, 0.255), (0.215, 0.205, 0.190, 0.245), 0.66, 420, 0.06, 0.35, 0.95,
                       (("white_fir", 0.35, 26), ("douglas_fir", 0.35, 28), ("lodgepole_pine", 0.3, 19)),
                       ("gable", "gable", "shed"), (_TIN, _SLATE, (0.16, 0.10, 0.07, 0.2)), 4, 0.86),
    "temperate": Country(140, (0.120, 0.092, 0.062, 0.235), (0.190, 0.182, 0.165, 0.225), 0.42, 330, 0.55, 0.18, 0.1,
                         (("white_oak", 0.4, 21), ("american_beech", 0.3, 23), ("sugar_maple", 0.3, 20)),
                         ("gable", "gable", "hip"), (_SLATE, _TILE, (0.13, 0.12, 0.11, 0.17)), 8),
    "arid": Country(760, (0.225, 0.172, 0.118, 0.315), (0.262, 0.182, 0.128, 0.325), 0.05, 40, 0.02, 0.92, 0.0,
                    (("mesquite_tree", 0.5, 5), ("tamarisk_saltcedar", 0.2, 5), ("western_juniper", 0.3, 6)),
                    ("flat", "flat", "shed"), (_EARTH, _TIN, (0.32, 0.27, 0.21, 0.38)), 3),
    "mediterranean": Country(0, (0.195, 0.142, 0.094, 0.300), (0.300, 0.285, 0.250, 0.345), 0.30, 210, 0.38, 0.72, 0.25,
                             (("live_oak", 0.45, 10), ("olive_tree", 0.35, 6), ("italian_cypress", 0.2, 13)),
                             ("hip", "gable", "flat"), (_TILE, _TILE, (0.42, 0.37, 0.29, 0.46)), 8),
    "boreal": Country(210, (0.078, 0.062, 0.045, 0.180), (0.200, 0.192, 0.178, 0.225), 0.68, 520, 0.02, 0.3, 0.85,
                      (("black_spruce", 0.55, 13), ("balsam_fir", 0.2, 14), ("paper_birch", 0.25, 15)),
                      ("gable", "gable"), (_TIN, _SLATE), 3),
    "coastal": Country(0, (0.128, 0.100, 0.070, 0.240), (0.205, 0.195, 0.178, 0.240), 0.46, 300, 0.34, 0.3, 0.55,
                       (("douglas_fir", 0.4, 25), ("red_alder", 0.3, 16), ("red_maple", 0.3, 17)),
                       ("gable", "gable", "hip"), (_SLATE, _TIN, (0.17, 0.14, 0.12, 0.2)), 8),
    "river_valley": Country(60, (0.116, 0.088, 0.060, 0.230), (0.190, 0.180, 0.160, 0.225), 0.24, 290, 0.78, 0.25, 0.05,
                            (("eastern_cottonwood", 0.4, 23), ("american_elm", 0.3, 21), ("tuliptree", 0.3, 25)),
                            ("gable", "hip", "gable"), (_SLATE, _TILE, _TIN), 11),
    "agricultural_plain": Country(260, (0.098, 0.075, 0.052, 0.210), (0.180, 0.170, 0.150, 0.215), 0.09, 250, 0.93, 0.3, 0.05,
                                  (("eastern_cottonwood", 0.5, 20), ("honeylocust", 0.25, 16), ("american_elm", 0.25, 18)),
                                  ("gable", "gable", "hip"), (_TIN, _SLATE, _TILE), 11),
}  # fmt: skip


class CountryLevel(RegionLevel):
    """A level that remembers which of its ground is ploughed. The contract has no word for that, so no tile writes it."""

    ploughed = None


@dataclass
class Region:
    """A solved landscape with its rivers, cover, roads and settlements. Elevations start at the datum of the country."""

    climate: str
    seed: int
    extent_m: float
    land: Landscape
    streams: list[Stream]
    towns: list[tuple[float, float, int]] = field(default_factory=list)  # x, y and the number of houses
    roads: list[RegionRoad] = field(default_factory=list)
    structures: list[RegionStructure] = field(default_factory=list)

    @classmethod
    def generate(cls, climate: str, seed: int, *, extent_m: float = 8000.0) -> Region:
        """The same climate and seed give the same region."""
        if climate not in CLIMATES:
            raise ValueError(f"Unknown climate {climate}; choose from {', '.join(CLIMATES)}")
        if not 3000 <= extent_m <= 20000:
            raise ValueError("A region must span between 3000 and 20000 m")
        # Tiles lie off centre and still see half the extent on every side, so the land runs on past it.
        land = erosion.landscape(CLIMATES[climate], seed, extent_m * (1 + 2 * REACH))
        self = cls(climate, seed, extent_m, land, [])
        self.streams, _ = at_once(lambda job: job(), (lambda: hydrology.trace(land, seed), self._measure))
        self._line_banks()
        self._settle()
        return self

    @property
    def country(self) -> Country:
        return COUNTRIES[self.climate]

    @property
    def axis(self) -> np.ndarray:
        """x of the columns of the region's grid. The rows run from its last value to its first."""
        half = self.land.cell * (self.land.z.shape[0] - 1) / 2
        return np.linspace(-half, half, self.land.z.shape[0])

    @property
    def dem(self) -> np.ndarray:
        """Elevation of the ground, the beds of lakes and sea included."""
        return self.land.z + self.country.datum

    # Measures --------------------------------------------------------------------

    def _measure(self):
        """Fields that cover, siting and roads read."""
        land, c = self.land, self.country
        cell, x = land.cell, self.axis
        rng = rng_for(self.seed, "cover", self.climate)
        soft = blur(land.z, 1.2)
        south, east = np.gradient(soft, cell)
        self.slope, self.aspect = np.hypot(south, east), np.arctan2(south, -east)
        index = np.log(land.area / cell / np.maximum(self.slope, 0.01))
        self.wetness = smoothstep(5.5, 14.0, blur(index, 1.0))
        rise = land.z - land.base
        patches = noise(rng, x, -x, 1500, 5, 0.6)
        flat = 1 - smoothstep(0.06, 0.2, self.slope)
        # Trees keep to steep, moist and shaded ground, and the plough takes the rest.
        shade = 0.5 * np.sin(self.aspect) * smoothstep(0.03, 0.3, self.slope)
        want = 0.8 * patches + 1.1 * shade + 0.8 * self.wetness - 1.7 * c.farmed * flat + 0.7 * smoothstep(0.1, 0.35, self.slope) * (c.farmed > 0.1)
        dry = ~land.water
        if c.treeline < 1:
            line = np.quantile(land.z, c.treeline)
            want -= 3.5 * smoothstep(-90, 70, land.z - line + 60 * patches)
        want -= 3 * smoothstep(0.8, 1.0, self.slope)
        self.woods = want - np.quantile(want[dry], 1 - c.forest)
        plough = 0.6 * noise(rng, x, -x, 900, 3) + 2.2 * flat - 1.5 * smoothstep(0.75, 1.0, self.wetness) - 0.05 * np.maximum(rise - 25, 0)
        self.tilled = plough - np.quantile(plough[dry], 1 - c.farmed)
        self.crags = smoothstep(0.7, 0.95, self.slope + 0.05 * patches)
        self.furrow = float(rng.uniform(0, math.pi))

    def _line_banks(self):
        """The banks of all streams, for siting to search."""
        nodes = [s for s in self.streams if s.order >= 1 and not s.still]
        self._bank = cKDTree(np.concatenate([s.xy for s in nodes])) if nodes else None
        self._bank_width = np.concatenate([s.width for s in nodes]) if nodes else np.zeros(0)
        self._bank_order = np.concatenate([np.full(len(s.xy), s.order) for s in nodes]) if nodes else np.zeros(0)
        self._bank_level = np.concatenate([s.level + s.bank for s in nodes]) if nodes else np.zeros(0)

    def at(self, values: np.ndarray, x, y) -> np.ndarray:
        """Bilinear samples of a raster of the region."""
        half, cell = -self.axis[0], self.land.cell
        rows, cols = (half - np.asarray(y, dtype=float)) / cell, (np.asarray(x, dtype=float) + half) / cell
        return ndimage.map_coordinates(values, [np.atleast_1d(rows), np.atleast_1d(cols)], order=1, mode="nearest")

    # People -----------------------------------------------------------------------

    def _settle(self):
        """Towns on flat dry ground near water, roads that join them and cross the region, and roofs beside both."""
        rng, land, c = rng_for(self.seed, "people", self.climate), self.land, self.country
        half = -self.axis[0]
        step = max(1, round(90 / land.cell))
        z = blur(np.where(np.isfinite(land.lakes), land.lakes, land.z), step / 2)[::step, ::step]
        wet = ndimage.maximum_filter(land.water, step)[::step, ::step]
        big = ndimage.maximum_filter(land.area, step)[::step, ::step]
        slope = blur(self.slope, step / 2)[::step, ::step]
        xs = self.axis[::step]
        X, Y = np.meshgrid(xs, -xs)
        n = len(xs)
        stream = self._bank.query(np.column_stack([X.ravel(), Y.ravel()]))[0].reshape(X.shape) if self._bank else np.full(X.shape, 500.0)
        coast = ndimage.distance_transform_edt(~wet) * step * land.cell if wet.any() else np.full(X.shape, 1e4)
        appeal = -14 * slope - 0.8 * smoothstep(250, 1500, stream) - 1.5 * smoothstep(60, 20, stream) + 0.7 * smoothstep(900, 200, coast)
        appeal += 0.5 * rng.normal(size=X.shape) - 9 * wet - 2 * smoothstep(0.8, 1.0, np.maximum(np.abs(X), np.abs(Y)) / half)
        ranked = np.argsort(-appeal, axis=None, kind="stable")
        for k in ranked:
            x, y = float(X.flat[k]), float(Y.flat[k])
            if len(self.towns) >= c.hamlets or appeal.flat[k] < -4:
                break
            if all(math.hypot(x - a, y - b) > 1300 for a, b, _ in self.towns):
                size = [int(rng.integers(55, 110)), int(rng.integers(26, 48))][min(1, len(self.towns))] if len(self.towns) < 2 else int(rng.integers(5, 18))
                self.towns.append((x, y, size))
        if not self.towns:
            return
        graph = _road_graph(z, 1 + 60 * wet + 5 * smoothstep(2e6, 3e7, big) + 8 * smoothstep(0.12, 0.45, slope), float(xs[1] - xs[0]))
        ids = np.arange(n * n).reshape(n, n)

        def node(x, y):
            return int(ids[np.abs(-xs - y).argmin(), np.abs(xs - x).argmin()])

        # The first road runs from edge to edge through the largest town.
        hub = node(*self.towns[0][:2])
        away, back = dijkstra(graph, directed=False, indices=hub, return_predecessors=True)
        rim = np.flatnonzero(edge((n, n)).ravel() & ~wet.ravel() & np.isfinite(away))
        lines, joined = [], {hub}
        if len(rim):
            first = rim[np.argmin(away[rim])]
            bearing = np.arctan2(Y.ravel()[rim] - self.towns[0][1], X.ravel()[rim] - self.towns[0][0])
            opposite = np.cos(bearing - math.atan2(Y.flat[first] - self.towns[0][1], X.flat[first] - self.towns[0][0])) < -0.3
            ends = [first] + ([rim[opposite][np.argmin(away[rim][opposite])]] if opposite.any() else [])
            for end in ends:
                chain = _chain(back, hub, int(end))
                joined.update(chain)
                lines.append((7.0 if c.farmed > 0.1 else 6.0, "asphalt_weathered", chain))
        for x, y, size in self.towns[1:]:
            goal = node(x, y)
            away, back = dijkstra(graph, directed=False, indices=goal, return_predecessors=True)
            reach = np.array(sorted(joined))
            target = int(reach[np.argmin(away[reach])])
            if not math.isfinite(away[target]):
                continue
            chain = _chain(back, goal, target)
            joined.update(chain)
            lines.append((5.5, "asphalt_weathered", chain) if size > 20 else (4.2, "gravel_road", chain))
        for width, material, chain in lines:
            if len(chain) > 1:
                line = [(float(X.flat[k]), float(Y.flat[k])) for k in chain]
                self.roads.append(RegionRoad(width, material, [list(p) for p in smooth_line(line, 30.0, 2.4)]))
        self._build(rng)

    def _build(self, rng):
        """Houses along the streets of each town, and farmsteads of a few buildings along the roads between them."""
        c, land = self.country, self.land
        for x, y, size in self.towns:
            self._lanes(x, y, size, rng)
        ways = [resample(road.points_xy, 12.0) for road in self.roads]
        nodes, half = np.concatenate(ways), np.repeat([road.width_m / 2 for road in self.roads], [len(way) for way in ways])
        along = np.concatenate([np.gradient(way, axis=0) for way in ways])
        heading = np.arctan2(along[:, 1], along[:, 0])
        tree, spots = cKDTree(nodes), []

        def beside(k, away):
            """A spot ``away`` from the edge of the road at a node, on either side."""
            off = rng.choice([-1, 1]) * (half[k] + away)
            return nodes[k, 0] - off * math.sin(heading[k]), nodes[k, 1] + off * math.cos(heading[k])

        for town, (x, y, size) in enumerate(self.towns):
            near = np.hypot(*(nodes - (x, y)).T)
            odds = np.exp(-((near / (45 + 20 * math.sqrt(size))) ** 2)) * (near < 420)
            if odds.sum() > 0:
                for k in rng.choice(len(nodes), size * 5, p=odds / odds.sum()):
                    spots.append((*beside(k, rng.uniform(8, 26)), town, size))
        for farm in range(int(130 * max(0.12, c.farmed))):
            x, y = beside(int(rng.integers(len(nodes))), rng.uniform(18, 55))
            for _ in range(int(rng.integers(3, 6))):
                spots.append((x + rng.normal(0, 14), y + rng.normal(0, 14), -1 - farm, 0))
        spots = np.array(spots)
        d, k = tree.query(spots[:, :2])
        level = np.where(np.isfinite(land.lakes), 1.0, land.water)
        steep, wet = self.at(self.slope, *spots[:, :2].T), self.at(level.astype(float), *spots[:, :2].T)
        # People build in the lee of a rise, not on the skyline.
        crest = land.z - blur(land.z, 220 / land.cell)
        bare = self.at(crest, *spots[:, :2].T) > max(3.0, float(np.quantile(crest, 0.86)))
        stream = self._bank.query(spots[:, :2]) if self._bank else (np.full(len(spots), 1e3), np.zeros(len(spots), int))
        clear = stream[0] - (self._bank_width[stream[1]] / 2 if self._bank else 0)
        fit = (steep < 0.16) & (wet <= 0) & (clear > 14) & (d > half[k] + 5) & ~bare
        # A lone shed far from anything reads as a mistake. A farm has two buildings or none.
        groups, count = np.unique(spots[fit, 2], return_counts=True)
        fit &= np.isin(spots[:, 2], groups[count > 1])
        placed: list[tuple[float, float, float]] = []
        built: dict[int, int] = {}
        for i in np.flatnonzero(fit):
            x, y, group, size = spots[i]
            if size and built.get(group, 0) >= size:
                continue
            house = _house(rng, c, x, y, float(heading[k[i]]), farm=not size)
            reach = 0.5 * math.hypot(*house.size_m[:2])
            if d[i] < half[k[i]] + reach + 1.5 or any(math.hypot(x - a, y - b) < reach + r + 1.5 for a, b, r in placed[-400:]):
                continue
            placed.append((x, y, reach))
            built[group] = built.get(group, 0) + 1
            self.structures.append(house)

    def _lanes(self, x, y, size, rng):
        """Short streets that leave the road through a town on level, dry ground."""
        ways = [resample(road.points_xy, 12.0) for road in self.roads]
        nodes, along = np.concatenate(ways), np.concatenate([np.gradient(way, axis=0) for way in ways])
        near = np.flatnonzero(np.hypot(*(nodes - (x, y)).T) < 30 + 16 * math.sqrt(size))
        if not len(near):
            return
        for k in rng.choice(near, min(len(near), 1 + round(math.sqrt(size) / 1.6)), replace=False):
            bearing = math.atan2(along[k, 1], along[k, 0]) + rng.choice([-1, 1]) * (math.pi / 2 + rng.normal(0, 0.15))
            run = np.arange(0, 50 + 14 * math.sqrt(size) * rng.uniform(0.7, 1.4), 10.0)
            bend = bearing + np.cumsum(np.full(len(run), rng.normal(0, 0.03)))
            line = nodes[k] + np.cumsum(np.column_stack([np.cos(bend), np.sin(bend)]) * np.diff(run, prepend=0)[:, None], axis=0)
            bad = (self.at(self.slope, *line.T) > 0.14) | (self.at(self.land.water.astype(float), *line.T) > 0)
            if self._bank:
                bad |= self._bank.query(line)[0] < 14
            stop = int(np.argmax(bad)) if bad.any() else len(line)
            if stop > 4:
                self.roads.append(RegionRoad(4.2, "gravel_road", [[float(v) for v in p] for p in line[:stop]]))

    # Windows ------------------------------------------------------------------------

    def pick_window(self, purpose: str, size: float, rng) -> Point:
        """The centre of a tile that suits a purpose. ``rng`` chooses among the best spots."""
        if purpose not in PURPOSES:
            raise ValueError(f"Unknown purpose {purpose}; choose from {', '.join(PURPOSES)}")
        land, reach = self.land, REACH * self.extent_m
        x, y = rng.uniform(-reach, reach, (2, 5000))
        if self._bank:  # half of the spots lie beside a stream worth the name
            nodes = np.flatnonzero((self._bank_order >= 2) & (np.abs(self._bank.data) < reach).all(1))
            if len(nodes):
                k = nodes[rng.integers(len(nodes), size=2500)]
                bearing, away = rng.uniform(0, 2 * math.pi, 2500), size * rng.uniform(0.1, 0.55, 2500)
                x[:2500] = np.clip(self._bank.data[k, 0] + away * np.cos(bearing), -reach, reach)
                y[:2500] = np.clip(self._bank.data[k, 1] + away * np.sin(bearing), -reach, reach)
        wide = max(0.3 * size / land.cell, 1.0)
        water = land.water.astype(float)
        read = lambda values: self.at(values, x, y)
        slope = read(blur(self.slope, wide))
        core = read(blur(self.slope, max(1.0, 0.45 * wide)))
        broad = blur(land.z, 400 / land.cell)
        crest = read(land.z - broad) / max(1.0, float(np.std(land.z - broad)))
        pooled, woods, crags = read(blur(water, wide)), read(blur((self.woods > 0).astype(float), wide)), read(blur(self.crags, wide))
        wetness, tilled = read(blur(self.wetness, wide)), read(blur((self.tilled > 0).astype(float), wide))
        if self._bank:
            d, k = self._bank.query(np.column_stack([x, y]))
            width, order = self._bank_width[k], self._bank_order[k]
            above = read(blur(land.z, 0.7 * wide)) - self._bank_level[k]
        else:
            d, width, order, above = np.full(len(x), 1e4), np.zeros(len(x)), np.zeros(len(x)), np.full(len(x), 10.0)
        d = d / size
        near = np.exp(-(((d - 0.33) / 0.12) ** 2)) * smoothstep(1.2, 2.5, width) * smoothstep(0.24 * size, 0.1 * size, width)
        dry_core = smoothstep(0.02, 0.2, d - 0.5 * width / size)
        bench = near * smoothstep(-0.5, 1.0, above) * smoothstep(14, 5, above)
        lively = 0.35 * (order >= 2) * (order <= 4)
        flat = 13 * slope + 20 * core
        score = {
            "settlement": lambda: 2.2 * bench + lively - 0.8 * flat - 4 * pooled,
            "valley_bench": lambda: 2.8 * bench + lively - 0.6 * flat - 4 * pooled,
            "camp": lambda: 1.5 * bench + lively - 1.2 * flat - 4 * pooled + 0.6 * dry_core,
            "rural": lambda: 1.2 * near - 0.8 * flat + 1.2 * tilled - 3 * pooled,
            "airfield": lambda: -2.2 * flat - 60 * read(blur(np.abs(land.z - broad), wide)) / 1e3 + 0.8 * dry_core - 6 * pooled,
            "harbour": lambda: self._harbour(x, y, size, pooled, slope),
            "forest": lambda: 1.2 * woods - 1.2 * tilled + 1.2 * near - 4 * np.maximum(slope - 0.3, 0) - 2 * pooled,
            "ridge": lambda: 0.9 * crest + 2 * slope - 3 * np.maximum(slope - 0.6, 0) - 2 * pooled,
            "quarry": lambda: 1.6 * np.exp(-(((slope - 0.3) / 0.12) ** 2)) + crags + 0.4 * smoothstep(0.3, 1.0, d) - 3 * pooled,
            "floodplain": lambda: 1.2 * np.exp(-((d / 0.45) ** 2)) + 0.8 * wetness - 40 * slope - 20 * core - 40 * pooled,
            "wetland": lambda: 2.2 * np.exp(-(((pooled - 0.3) / 0.18) ** 2)) + 1.2 * wetness + 0.6 * near - 5 * slope,
        }[purpose]()  # fmt: skip
        # A sea bed is flat too, but nothing stands on it.
        score = score - 30 * np.maximum(pooled - (0.6 if purpose in ("harbour", "wetland") else 0.2), 0)
        best = np.argsort(-score, kind="stable")
        chosen: list[int] = []
        for i in best:
            if score[i] < score[best[0]] - 0.6 or len(chosen) == 8:
                break
            if all(math.hypot(x[i] - x[j], y[i] - y[j]) > size for j in chosen):
                chosen.append(int(i))
        i = chosen[int(rng.integers(len(chosen)))]
        return round(float(x[i]), 2), round(float(y[i]), 2)

    def _harbour(self, x, y, size, pooled, slope):
        """Half land, half water, in the lee of a bay. A region without a sea offers its widest water."""
        land = self.land
        if land.sea_level is None:
            d, k = self._bank.query(np.column_stack([x, y]))
            return smoothstep(0, 40, self._bank_width[k]) * np.exp(-(((d / size - 0.3) / 0.15) ** 2)) - 6 * slope + pooled
        under = (land.z < land.sea_level).astype(float)
        here = self.at(blur(under, max(1.0, 0.3 * size / land.cell)), x, y)
        around = self.at(blur(under, 420 / land.cell), x, y)
        depth = self.at(blur(np.maximum(land.sea_level - land.z, 0), max(1.0, 0.3 * size / land.cell)), x, y)
        return 3 * np.exp(-(((here - 0.42) / 0.12) ** 2)) - 1.6 * np.abs(around - 0.4) + 0.12 * np.minimum(depth, 5) - 9 * slope

    def window(self, center: Point, size: float, *, resolution: float = 0.25) -> tuple[Terrain, RegionContract, HydroContract | None]:
        """A tile of ``size`` metres and the country around it, both in metres from ``center``.

        ``resolution`` holds for tiles up to 200 m. Larger ones take 0.5 to 1 m. Roads and roofs of the backdrop stop
        at the border of the tile.
        """
        if not 40 <= size <= 0.5 * self.extent_m:
            raise ValueError(f"Tile size must lie between 40 and {0.5 * self.extent_m:g} m")
        if max(map(abs, center)) > REACH * self.extent_m + 1e-6:
            raise ValueError(f"The centre of a tile must lie within {REACH * self.extent_m:g} m of the middle of the region")
        center, size = (float(center[0]), float(center[1])), float(size)
        spacing = resolution if size <= 200 else max(resolution, 0.5 if size <= 600 else min(1.0, size / 1000))
        half, seed = size / 2, self.seed
        tag = (round(center[0], 2), round(center[1], 2), round(size, 2))
        # The border of the tile falls on lines of the level around it, where the two can agree exactly.
        times = math.ceil(max(4 * size, 800) / half - 1e-9)
        parts = max(1, 400 // times)
        near = min(times * half, self.extent_m / 2)
        times = round(near / half)
        m = 2 * times * parts + 1
        x0 = np.linspace(-times * half, times * half, m)
        coarse = 2 * times * half / (m - 1)
        ground = self._refined(center, x0, coarse, rng_for(seed, "level", *tag))
        level0 = hydrology.carve(ground[0], x0, -x0, ground[1], self.land.climate, coarse, seed, lakes=ground[2], sea=self.land.sea_level)
        # Banks narrower than a cell would come out as stairs.
        level0.bed = np.where(ndimage.binary_dilation(level0.channel, iterations=2), ndimage.gaussian_filter(level0.bed, 0.7), level0.bed)
        level0 = hydrology.dry_out(hydrology.thread(level0, x0, -x0, self._near(center, near)))

        terrain, country = at_once(
            lambda job: job(),
            (lambda: self._tile(center, half, spacing, x0, coarse, ground[0], level0.bed), lambda: self._contract(center, half, x0, coarse, level0)),
        )
        return terrain, country, terrain.hydro

    def _tile(self, center, half, spacing, x0, coarse, ground, around) -> Terrain:
        """The tile itself, cut from ``ground`` on the axis ``x0``. ``around`` is the finished bed there, which the border has to meet."""
        size, tag = 2 * half, (round(center[0], 2), round(center[1], 2), round(2 * half, 2))
        n = 2 * round(half / spacing) + 1
        axis = np.linspace(-half, half, n)
        spacing = size / (n - 1)
        rows = cols = (axis - x0[0]) / coarse  # north first in both grids
        rim = _bilinear(around, rows, cols)
        z, courses, lakes = self._detailed(center, axis, spacing, cubic(ground, rows, cols), rng_for(self.seed, "tile", *tag))
        water = hydrology.carve(z, axis, -axis, courses, self.land.climate, spacing, self.seed, lakes=lakes, sea=self.land.sea_level)
        # Inward from the border the tile parts from the level around it.
        inward = np.minimum(*np.meshgrid(half - np.abs(axis), half - np.abs(axis)))
        weight = smoothstep(0, min(7.0, 0.1 * size), inward)
        depth = ndimage.maximum_filter(np.where(water.wet, water.surface - water.bed, 0), round(6 / spacing))
        water.bed = rim + (water.bed - rim) * weight
        water = _out_to_border(water, weight, 1.5 * coarse / spacing)
        # Where the bed falls to a lower channel outside, a stream runs down with it and does not stand above it.
        falling = (weight < 1) & np.isin(water.body, (hydrology.STREAM, hydrology.RIVER))
        water.surface = np.where(falling, np.minimum(water.surface, blur(water.bed, 0.8 / spacing) + depth), water.surface)
        water = hydrology.dry_out(water)
        flow = Drainage(water.bed, spacing, edge(water.bed.shape) | water.wet)
        water.bed = flow.fill(water.bed)
        south, east = np.gradient(blur(water.bed, 1.5 / spacing), spacing)
        damp = hydrology.moisture(water, spacing, flow.accumulate(spacing**2), np.hypot(south, east))
        datum = self.country.datum
        hydro = hydrology.contract(water, self.land.climate, datum)
        ways = [] if hydro is None else [w for s in courses if (w := _waterway(s.s, half)) is not None]
        return Terrain(
            water.bed + datum, (-half, -half, half, half), ways, self.climate, {"datum_elevation_m": datum},
            hydro=hydro, moisture=damp, region_origin=center,
        )  # fmt: skip

    def _land_at(self, center, axis) -> tuple[np.ndarray, np.ndarray]:
        """Rows and columns of the region's grid for the square spanned by ``axis`` around a point."""
        half, cell = -self.axis[0], self.land.cell
        return (half - center[1] + axis) / cell, (center[0] + axis + half) / cell

    def _near(self, center, reach: float) -> list[Stream]:
        """The streams that come within ``reach`` of a point, moved to its frame."""
        out = []
        for s in self.streams:
            inside = (np.abs(s.xy - center) < reach + 2 * s.width[:, None]).all(1)
            if inside.any():
                out.append(Stream(s.xy - center, *(getattr(s, k) for k in ("area", "width", "level", "bank", "bend", "order", "wet", "still", "joins"))))
        return out

    def _lakes(self, center, axis) -> np.ndarray | None:
        """Lake level on a grid, reaching a little past the shore so that the ground decides where it ends."""
        lakes, (rows, cols) = self.land.lakes, self._land_at(center, axis)
        r, q = (np.clip(np.round(v).astype(int), 0, len(lakes) - 1) for v in (rows, cols))
        view = np.s_[max(0, r.min() - 6) : r.max() + 7, max(0, q.min() - 6) : q.max() + 7]
        there = np.isfinite(lakes[view])
        if not there.any():
            return None
        _, nearest = ndimage.distance_transform_edt(~there, return_indices=True)
        spots = np.ix_(r - view[0].start, q - view[1].start)
        close = ndimage.binary_dilation(there, iterations=3)[spots]
        return np.where(close, lakes[view][nearest[0][spots], nearest[1][spots]], np.nan) if close.any() else None

    def _shored(self, z, center, axis, spacing, lakes, rng) -> np.ndarray:
        """Ground that passes through the level of a lake along a smooth shore, not along the cells of the region."""
        if lakes is None:
            return z
        inside = np.isfinite(self.land.lakes).astype(float)
        share = cubic(ndimage.gaussian_filter(inside, 1.3), *self._land_at(center, axis)) + 0.05 * noise(rng, axis, -axis, 38.0, 3, 0.55)
        level = np.nan_to_num(lakes, nan=0.0)
        # The rim itself still follows the cells of the region, in steps that show through shallow water.
        z = lerp(z, blur(z, self.land.cell / spacing), smoothstep(0.06, 0.4, share))
        # About 1 in 12 at the water line, and the old ground again some 15 m to either side.
        beach = level + (0.5 - share) * 3.4
        side = np.where(share > 0.5, np.minimum(z, beach), np.maximum(z, beach))
        weight = np.maximum(smoothstep(0.42, 0.12, np.abs(share - 0.5)), smoothstep(0.06, 0.4, share))
        return np.where(np.isfinite(lakes), lerp(z, lerp(side, beach, smoothstep(0.42, 0.12, np.abs(share - 0.5))), weight), z)

    def _refined(self, center, axis, spacing, rng):
        """The ground of the finest backdrop level before its channels are cut: hollows and gullies between fixed streams."""
        rows, cols = self._land_at(center, axis)
        base = cubic(self.land.z, rows, cols)
        streams = self._near(center, float(axis[-1]) + 40)
        lakes = self._lakes(center, axis)
        base = self._shored(base, center, axis, spacing, lakes, rng)
        z, between, courses = hydrology.shape_banks(base, axis, -axis, streams, spacing, self._drowned(base, lakes))
        fixed = edge(z.shape) | between
        fixed |= self._drowned(z, lakes)
        inward = float(axis[-1]) - np.maximum(*np.meshgrid(np.abs(axis), np.abs(axis)))
        c = self.land.climate
        z = erosion.refine(
            z, spacing, fixed, rng, rough=0.13, wavelength=max(30.0, 6 * spacing), strength=0.05 + 0.0018 * c.steepness, head=9.0, repose=c.repose + 0.1,
            steps=2, keep=max(32.0, 6 * spacing), creep=0.9 * spacing, fade=smoothstep(0, FADE_M, inward),
        )  # fmt: skip
        return z, courses, lakes

    def _drowned(self, z, lakes) -> np.ndarray:
        """Ground under a lake or the sea, which no stream shapes."""
        out = np.zeros(z.shape, bool) if lakes is None else z < np.nan_to_num(lakes, nan=-1e9) - 0.02
        return out if self.land.sea_level is None else out | (z < self.land.sea_level - 0.02)

    def _detailed(self, center, axis, spacing, z, rng):
        """The ground of the tile before its channels are cut, with rills and roughness finer than the backdrop has."""
        streams = self._near(center, float(axis[-1]) + 40)
        lakes = self._lakes(center, axis)
        z, between, courses = hydrology.shape_banks(z, axis, -axis, streams, spacing, self._drowned(z, lakes))
        fixed = edge(z.shape) | between | self._drowned(z, lakes)
        z = erosion.refine(
            z, spacing, fixed, rng, rough=0.10, wavelength=6.0, strength=0.05, head=2.0, repose=self.land.climate.repose + 0.15, steps=2, keep=5.0,
            creep=max(0.35, 1.2 * spacing),
        )  # fmt: skip
        z = z + np.where(between, 0, 0.022 * noise(rng, axis, -axis, 2.6, 3, 0.55))
        return z, courses, lakes

    # Backdrop -----------------------------------------------------------------------

    def _contract(self, center, half, axis, spacing, water) -> RegionContract:
        X, Y = np.meshgrid(axis, -axis)
        datum, sea = self.country.datum, self.land.sea_level
        outside = np.maximum(np.abs(X), np.abs(Y)) - half
        # Beyond the tile rivers and lakes show their surface. At its border the bed has to match.
        calm = np.where(water.wet & (water.body != hydrology.SEA), water.surface, water.bed)
        dem = lerp(water.bed, calm, smoothstep(0, 6, outside))
        grids = [(axis, spacing, dem, water.wet)]
        far = self.extent_m / 2
        if axis[-1] < 0.8 * far:
            wide = np.linspace(-far, far, 2 * min(400, max(200, round(far / self.land.cell))) + 1)
            step = float(wide[1] - wide[0])
            z = cubic(self.land.z, *self._land_at(center, wide))
            wet = np.zeros(z.shape, bool)
            for s in self._near(center, far):
                broad = s.width > 0.5 * step
                r, q = np.round((far - s.xy[broad, 1]) / step).astype(int), np.round((s.xy[broad, 0] + far) / step).astype(int)
                ok = (r >= 0) & (r < len(wide)) & (q >= 0) & (q < len(wide)) & s.wet
                wet[r[ok], q[ok]] = True
            lakes = self._lakes(center, wide)
            if lakes is not None:
                lie = np.isfinite(lakes) & (z < np.nan_to_num(lakes, nan=-1e9))
                z, wet = np.where(lie, lakes, z), wet | lie
            if sea is not None:
                wet |= z < sea
            grids.append((wide, step, z, wet))
        levels = at_once(lambda grid: self._level(center, *grid), grids)
        return RegionContract(
            levels, tree_mix=[TreeMix(*tree) for tree in self.country.trees], water_level_m=None if sea is None else sea + datum,
            roads=self._clipped_roads(center, half), structures=self._clipped_roofs(center, half),
        )  # fmt: skip

    def _level(self, center, axis, spacing, z, wet) -> RegionLevel:
        """Height, reflectance, landcover and trees of one level of the backdrop."""
        c, rows_cols = self.country, self._land_at(center, axis)
        rng = rng_for(self.seed, "grain", round(spacing, 3))
        read = lambda values: _bilinear(values, *rows_cols)
        south, east = np.gradient(z, spacing)
        slope = np.hypot(south, east)
        grain = noise(rng, axis, -axis, max(14.0, 4 * spacing), 2, 0.6)
        broad = noise(rng, axis, -axis, max(120.0, 8 * spacing), 3, 0.55)
        wetness = read(self.wetness)
        X, Y = np.meshgrid(axis + center[0], center[1] - axis)
        # Fields are long plots along one direction of the country, and their edges run a little crooked.
        u, v = rotate(X, Y, -self.furrow)
        long, wide = u / 210 + 0.35 * np.sin(v / 260), v / 120 + 0.4 * np.sin(u / 340)
        plot = np.floor(long).astype(np.int64) * 7919 + np.floor(wide).astype(np.int64) * 104729
        crop = (np.abs(plot) * 2654435761 >> 8) % len(_CROPS)
        # A plot is ploughed whole or not at all.
        number = np.floor(long).astype(int) + 200 + 400 * (np.floor(wide).astype(int) + 200)
        fit = read(self.tilled) - 3 * smoothstep(0.12, 0.25, slope)
        mean = np.bincount(number.ravel(), fit.ravel(), 160000) / np.maximum(np.bincount(number.ravel(), minlength=160000), 1)
        field_ = (mean[number] > 0) & (slope < 0.3) & ~wet
        hedge = np.minimum(np.abs(long - np.round(long)) * 210, np.abs(wide - np.round(wide)) * 120)
        cover = smoothstep(-0.12, 0.2, read(self.woods) + 0.10 * grain + 0.10 * broad)
        cover = np.where(field_, np.where((hedge < 6) & (grain > 0.1) & (c.forest > 0.06), 0.45, 0), cover)
        # Trees line the water even where the hills are bare.
        if self._bank and c.forest > 0.02:
            bank = ndimage.distance_transform_edt(~wet) * spacing if wet.any() else np.full(z.shape, 1e3)
            cover = np.maximum(cover, 0.55 * smoothstep(26, 5, bank + 9 * grain) * smoothstep(-0.6, 0.4, broad))
        crag = smoothstep(0.78, 1.02, slope + 0.05 * grain)
        cover = np.where(wet, 0, cover * (1 - crag))
        turf = smoothstep(-0.8, 0.6, 0.7 * broad + 2.2 * (wetness - 0.3) - (1.5 if self.climate == "arid" else 0)) * (1 - crag)
        cured = np.clip(c.cured + 0.12 * broad - 0.5 * (wetness - 0.4), 0, 1)[..., None]
        albedo = np.asarray(c.soil) * np.clip(1 + 0.14 * broad + 0.05 * grain, 0.6, 1.5)[..., None]
        albedo = _mix(albedo, np.asarray(_MEADOW) * (1 - cured) + np.asarray(_CURED) * cured, 0.85 * turf)
        albedo = np.where(field_[..., None], 0.15 * albedo + 0.85 * _CROPS[crop] * (1 + 0.08 * grain[..., None]), albedo)
        albedo = _mix(albedo, np.asarray(c.rock) * (1 + 0.12 * grain[..., None]), crag)
        beach = np.zeros(z.shape)
        if self.land.sea_level is not None:
            beach = smoothstep(4.5, 1.5, z - self.land.sea_level + 0.4 * grain) * smoothstep(0.3, 0.12, slope) * ~wet
            albedo, cover = _mix(albedo, _SAND, 0.9 * beach), cover * (1 - beach)
        crown = np.asarray(_CONIFER) * c.conifer + np.asarray(_BROADLEAF) * (1 - c.conifer)
        albedo = _mix(albedo, crown * (1 + 0.15 * broad[..., None]), 0.9 * cover)
        albedo[wet] = _WATER
        code = np.where((turf > 0.5) | field_ | (cover > 0.5), GRASS, GROUND).astype(np.uint8)
        code[beach > 0.5] = GROUND
        code[crag > 0.5] = CLIFF
        code[wet] = WATER
        stems = c.stems * cover * np.clip(1 + 0.25 * broad, 0.3, 1.6)
        yards = _yards(axis, [(s.x - center[0], s.y - center[1]) for s in self.structures], c)
        stems = np.maximum(stems, np.where(wet, 0, yards))
        level = CountryLevel(float(axis[-1]), z + self.country.datum, np.clip(albedo, 0.005, 0.95), code, stems)
        level.ploughed = field_
        return level

    def _clipped_roads(self, center, half) -> list[RegionRoad]:
        """Roads in the frame of the tile, cut where they enter it. A road through the tile leaves two ends on its border."""
        out, far = [], self.extent_m / 2
        for road in self.roads:
            line = resample(np.asarray(road.points_xy) - center, 5.0)
            reach = np.abs(line).max(1)
            keep = (reach >= half) & (reach <= far)
            starts = np.flatnonzero(keep & ~np.append(False, keep[:-1]))
            stops = np.flatnonzero(keep & ~np.append(keep[1:], False))
            for a, b in zip(starts, stops):
                piece = line[a : b + 1]
                for end, other in ((a, a - 1), (b, b + 1)):
                    if 0 <= other < len(line) and reach[other] < half:  # go on to the border itself
                        t = (reach[end] - half) / max(reach[end] - reach[other], 1e-9)
                        spot = line[end] + t * (line[other] - line[end])
                        piece = np.concatenate([spot[None], piece]) if other < end else np.concatenate([piece, spot[None]])
                run = float(np.hypot(*np.diff(piece, axis=0).T).sum())
                if len(piece) > 1 and run > 20:
                    ends = resample(piece, 15.0)
                    out.append(RegionRoad(road.width_m, road.material, [[round(float(v), 3) for v in p] for p in ends]))
        return out

    def _clipped_roofs(self, center, half) -> list[RegionStructure]:
        far, out = self.extent_m / 2, []
        for s in self.structures:
            x, y = s.x - center[0], s.y - center[1]
            away, reach = max(abs(x), abs(y)), 0.5 * math.hypot(*s.size_m[:2])
            if half + reach + 2 < away < far - reach:
                out.append(RegionStructure(round(x, 2), round(y, 2), s.size_m, s.roof, s.albedo_rgbnir, s.yaw_deg))
        return out


# Joining a tile to its country ------------------------------------------------------

TILE_CLEAR = 35.0  # width of the strip around a tile that only the roads leaving it may cross


def covered(region: RegionContract) -> bool:
    """Whether every level holds its reflectance, landcover and trees, which the contract leaves optional."""
    return all(grid is not None for level in region.levels for grid in (level.albedo, level.landcover, level.tree_density))


def join_country(site):
    """Carry the roads and the scrub of a finished tile on into the backdrop.

    A region knows nothing of the streets that are laid out on its tile. Each of them that reaches the border runs on
    with the same width and surface, along the contours, until it meets a road of the region or a hamlet of its own.
    Regional roads that a tile cut in two are led around it. A backdrop that does not say what covers it is left as it is.
    """
    region, t = site.region, site.terrain
    if region is None or not covered(region):
        return
    half = t.size[0] / 2
    exits = _exits(site, half, region.roads)
    roads, loose = _trimmed(region.roads, half)
    net = _Net(region.levels, half, roads, site.rng("country roads"))
    for a, b, *kind in loose:
        if b is not None:
            net.detour(a, b, *kind)
    ends = [end for way in exits if (end := net.leave(*way)) is not None]
    for a, b, *kind in loose:
        if b is None:
            net.detour(a, b, *kind)
    c = COUNTRIES[t.archetype]
    structures = _along_roads(region.structures, net.roads, half)
    fresh, rng = [], site.rng("country houses")
    for x, y, bearing in ends + net.stops(rng):
        for _ in range(int(rng.integers(3, 7))):
            off, run = rng.choice([-1, 1]) * rng.uniform(13, 34), rng.normal(0, 26)
            fresh.append(_house(rng, c, x + run * math.cos(bearing) - off * math.sin(bearing), y + run * math.sin(bearing) + off * math.cos(bearing),
                                bearing, farm=True))  # fmt: skip
    structures = _along_roads(structures + [h for h in fresh if net.buildable(h.x, h.y)], net.roads, half)
    levels = []
    for level in region.levels:
        axis = np.linspace(-level.half_extent_m, level.half_extent_m, len(level.dem))
        yards = np.where(level.landcover == WATER, 0, _yards(axis, [(h.x, h.y) for h in fresh], c))
        levels.append(replace(level, tree_density=np.maximum(level.tree_density, yards).astype("<f4")))
    levels[0] = _scrubbed(site, levels[0], half, c, getattr(region.levels[0], "ploughed", None))
    site.region = replace(region, levels=levels, roads=net.roads, structures=structures)


def _exits(site, half: float, taken) -> list[tuple]:
    """Where drivable roads of a tile end on its border: point, heading, width and material, the widest first."""
    joined = [np.asarray(road.points_xy[k]) for road in taken for k in (0, -1)]
    out = []
    for road in sorted(site.roads, key=lambda road: -road["width_m"]):
        if road.get("road_class") in FOOT:
            continue
        line = np.asarray(road["points_xy"], dtype=float)
        for p in (line, line[::-1]):
            side = int(np.argmax(np.abs(p[0])))
            if half - abs(p[0, side]) > 1.5:
                continue
            run = np.hypot(*(p - p[0]).T)
            back = p[int(np.argmax(run > 5))] if (run > 5).any() else p[-1]
            way = (p[0] - back) / max(1e-9, float(np.hypot(*(p[0] - back))))
            if way[side] * np.sign(p[0, side]) < 0.2:
                continue
            start = p[0].copy()
            start[side] = math.copysign(half, start[side])
            if all(math.dist(start, q) > 1.0 for q in joined) and all(math.dist(start, o[0]) > 0.5 * (o[2] + road["width_m"]) for o in out):
                out.append((start, way, float(road["width_m"]), road["material"]))
    return out


def _trimmed(roads, half: float) -> tuple[list[RegionRoad], list[tuple]]:
    """Regional roads without the stubs that end at the tile, and the loose ends that are left, in pairs where one road made both."""
    near = half + 110
    kept, loose, cut = [], [], None
    for road in roads:
        line = np.asarray(road.points_xy, dtype=float)
        first, last = (abs(np.abs(line[k]).max() - half) < 0.1 for k in (0, -1))
        out = np.flatnonzero(np.abs(line).max(1) > near)
        if first or last:
            if len(out) < 2:
                continue
            line = line[out[0] if first else 0 : out[-1] + 1 if last else len(line)]
        kept.append(RegionRoad(road.width_m, road.material, line.tolist()))
        # The two halves of a road that the tile cut follow each other in the list.
        if cut and not first:
            loose.append((cut[0], None, *cut[1:]))
        if first:
            loose.append((line[0], cut and cut[0], road.width_m, road.material))
        cut = (line[-1], road.width_m, road.material) if last else None
    if cut:
        loose.append((cut[0], None, *cut[1:]))
    return kept, loose


class _Net:
    """The roads around a tile as a graph on a grid of 20 m that new ones are routed through."""

    CELL = 20.0

    def __init__(self, levels, half: float, roads: list[RegionRoad], rng):
        self.levels, self.half, self.roads, self.rng = levels, half, list(roads), rng
        reach = min(half + 2700, levels[-1].half_extent_m)
        n = 2 * int(reach // self.CELL) + 1
        self.axis = np.linspace(-1, 1, n) * (n // 2) * self.CELL
        X, Y = np.meshgrid(self.axis, -self.axis)
        self.x, self.y = X.ravel(), Y.ravel()
        z = self.read("dem", self.x, self.y).reshape(X.shape)
        code = self.read("landcover", self.x, self.y, order=0).reshape(X.shape)
        self.wet = ndimage.binary_dilation(code == WATER)
        self.slope = np.hypot(*np.gradient(ndimage.gaussian_filter(z, 1.0), self.CELL))
        self.away = np.maximum(np.abs(X), np.abs(Y)) - half
        cost = 1 + 25 * self.wet + 8 * smoothstep(0.10, 0.4, self.slope)
        cost += 0.45 * np.clip(1 + fractal_noise(rng, X, Y, 420.0, 2, 0.5), 0, 3)
        # Close to the tile a second road beside the first would look like a mistake.
        cost += 2.5 * smoothstep(160, 40, self.away)
        self.graph = _road_graph(z, np.where(self.away < TILE_CLEAR, np.inf, cost), self.CELL)
        self._survey()

    def read(self, name: str, x, y, order: int = 1) -> np.ndarray:
        """Samples of the finest level at every point."""
        x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
        out, todo = np.zeros(x.shape), np.ones(x.shape, bool)
        for level in self.levels:
            grid, h = getattr(level, name), level.half_extent_m
            here = todo & (np.maximum(np.abs(x), np.abs(y)) <= h)
            cell = 2 * h / (len(grid) - 1)
            out[here] = ndimage.map_coordinates(grid.astype(float), [(h - y[here]) / cell, (x[here] + h) / cell], order=order, mode="nearest")
            todo &= ~here
        return out

    def _survey(self):
        lines = [resample(road.points_xy, 10.0) for road in self.roads]
        self.points = np.concatenate(lines) if lines else np.zeros((0, 2))
        self.owner = np.repeat(np.arange(len(lines)), [len(line) for line in lines])
        self.tree = cKDTree(self.points) if lines else None

    def _node(self, p) -> int:
        """The nearest point of the grid outside the strip around the tile."""
        d = np.hypot(self.x - p[0], self.y - p[1]) + np.where(self.away.ravel() < TILE_CLEAR, FAR, 0)
        return int(np.argmin(d))

    def _lay(self, points, width: float, material: str, heading=None):
        """Smooth a route and keep it. ``heading`` holds the first metres on the line of the road that it continues."""
        line = np.array(smooth_line(points, 10.0, 4.0))
        if heading is not None:
            s = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(line, axis=0).T))])
            line = lerp(line[0] + s[:, None] * heading, line, smoothstep(8, 60, s)[:, None])
        self.roads.append(RegionRoad(width, material, [[round(float(v), 3) for v in p] for p in line]))
        self._survey()

    def detour(self, a, b, width: float, material: str):
        """Join two loose ends around the tile, or one of them to the nearest other road."""
        away, back = dijkstra(self.graph, directed=False, indices=self._node(a), return_predecessors=True)
        if b is None:
            others = self.points[self.owner != self.owner[self.tree.query(a)[1]]][::4]
            others = others[np.abs(others).max(1) > self.half + TILE_CLEAR + self.CELL]
            if not len(others):
                return
            nodes = np.array([self._node(p) for p in others])
            pick = int(np.argmin(away[nodes]))
            if away[nodes[pick]] > 6000 or math.dist(others[pick], a) < 12:
                return
            b, goal = others[pick], int(nodes[pick])
        else:
            goal = self._node(b)
        if math.isfinite(away[goal]):
            chain = _chain(back, self._node(a), goal)
            self._lay([a, *[(self.x[k], self.y[k]) for k in chain[-2:0:-1]], b], width, material)

    def leave(self, start, heading, width: float, material: str):
        """Lead a road out of the tile. Returns the end of one that meets no other road, with its bearing."""
        rng, first = self.rng, start + heading * 45
        while np.abs(first).max() - self.half < 45:
            first = first + heading * 10
            if math.dist(first, start) > 160:
                break
        node = self._node(first)
        away, back = dijkstra(self.graph, directed=False, indices=node, return_predecessors=True)
        ring = self.half + rng.uniform(1300, 2200)
        rim = np.flatnonzero((np.abs(self.away.ravel() + self.half - min(ring, self.axis[-1] - 60)) < self.CELL) & ~self.wet.ravel() & (self.slope.ravel() < 0.12))
        bearing = np.column_stack([self.x[rim], self.y[rim]]) - start
        turn = 1 - bearing @ heading / np.maximum(np.hypot(*bearing.T), 1)
        best = float("inf")
        goal, end, met = None, None, False
        if len(rim):
            k = int(np.argmin(away[rim] + 900 * turn))
            best, goal, end = float(away[rim[k]] + 900 * turn[k]) + 500, int(rim[k]), (self.x[rim[k]], self.y[rim[k]])
        if self.tree is not None:
            spots = self.points[::3]
            col = np.round((spots[:, 0] - self.axis[0]) / self.CELL).astype(int)
            row = np.round((self.axis[-1] - spots[:, 1]) / self.CELL).astype(int)
            n = len(self.axis)
            ok = (col >= 0) & (col < n) & (row >= 0) & (row < n)
            ok[ok] = self.away[row[ok], col[ok]] > TILE_CLEAR + self.CELL
            if ok.any():
                nodes = row[ok] * n + col[ok]
                far = np.hypot(*(spots[ok] - start).T)
                price = away[nodes] + 0.9 * np.maximum(0, 700 - far) + 1100 * (1 - (spots[ok] - start) @ heading / np.maximum(far, 1))
                k = int(np.argmin(price))
                if price[k] < best:
                    best, goal, end, met = float(price[k]), int(nodes[k]), spots[ok][k], True
        if goal is None or not math.isfinite(best):
            return None
        chain = _chain(back, node, goal)[::-1]
        run = np.arange(0, math.dist(first, start), 15.0)[:, None]
        line = [*(start + run * heading), *[(self.x[k], self.y[k]) for k in chain[:-1]], end]
        self._lay(line, width, material, heading)
        if met:
            return None
        last = np.subtract(end, self.roads[-1].points_xy[-6])
        return float(end[0]), float(end[1]), math.atan2(last[1], last[0])

    def stops(self, rng) -> list[tuple[float, float, float]]:
        """Spots for a farm every kilometre or so along the roads near the tile."""
        out = []
        for road in self.roads:
            line = resample(road.points_xy, 20.0)
            near = np.abs(line).max(1) - self.half
            k = int(rng.integers(6, 30))
            while k < len(line) - 2:
                if 90 < near[k] < 1500 and self.buildable(*line[k]):
                    step = line[k + 1] - line[k - 1]
                    out.append((float(line[k, 0]), float(line[k, 1]), math.atan2(step[1], step[0])))
                k += int(rng.integers(30, 75))
        return out

    def buildable(self, x: float, y: float) -> bool:
        if np.abs([x, y]).max() > self.axis[-1]:
            return False
        k = int(np.argmin(np.abs(self.axis - x))) + len(self.axis) * int(np.argmin(np.abs(-self.axis - y)))
        return self.slope.flat[k] < 0.13 and not self.wet.flat[k] and self.away.flat[k] > 30


def _along_roads(structures, roads: list[RegionRoad], half: float) -> list[RegionStructure]:
    """The structures that stand beside a road and neither on one nor in each other."""
    lines = [resample(road.points_xy, 5.0) for road in roads]
    if not lines:
        return []
    tree = cKDTree(np.concatenate(lines))
    width = np.repeat([road.width_m / 2 for road in roads], [len(line) for line in lines])
    out: list[RegionStructure] = []
    for s in structures:
        reach = 0.5 * math.hypot(*s.size_m[:2])
        near = tree.query((s.x, s.y), k=min(12, len(width)))
        clear = float(np.min(near[0] - width[near[1]])) - reach
        if not 1.5 < clear < 75 or max(abs(s.x), abs(s.y)) < half + reach + 2:
            continue
        if all(math.hypot(s.x - o.x, s.y - o.y) > reach + 0.5 * math.hypot(*o.size_m[:2]) + 1.5 for o in out[-60:]):
            out.append(s)
    if len(out) < 2:
        return []
    # Nobody lives out of sight of a neighbour: what is left of a farm whose other half went goes as well.
    beside = cKDTree([(s.x, s.y) for s in out]).query([(s.x, s.y) for s in out], k=2)[0][:, 1]
    return [s for s, d in zip(out, beside) if d < 70]


def _house(rng, c: Country, x: float, y: float, bearing: float, *, farm: bool) -> RegionStructure:
    w, deep, tall = rng.uniform(8, 13), rng.uniform(6.5, 9.5), rng.uniform(3.6, 7.2)
    if rng.random() < (0.4 if farm else 0.12):  # a barn, a hall or a church
        w, deep, tall = rng.uniform(16, 30), rng.uniform(9, 14), rng.uniform(5, 9)
    yaw = math.degrees(bearing + (math.pi / 2 if rng.random() < 0.3 else 0) + rng.normal(0, 0.06))
    tone = np.array(c.walls[int(rng.integers(len(c.walls)))]) * rng.uniform(0.8, 1.2)
    return RegionStructure(
        round(float(x), 2), round(float(y), 2), [round(float(v), 2) for v in (w, deep, tall)], c.roofs[int(rng.integers(len(c.roofs)))],
        [round(float(v), 4) for v in np.clip(tone, 0, 1)], round(yaw % 360, 1),
    )  # fmt: skip


def _yards(axis: np.ndarray, spots, c: Country) -> np.ndarray:
    """Trees per hectare that people keep around their houses."""
    n, spacing = len(axis), float(axis[1] - axis[0])
    out = np.zeros((n, n))
    if len(spots):
        x, y = np.asarray(spots, dtype=float).T
        col, row = np.round((x - axis[0]) / spacing).astype(int), np.round((axis[-1] - y) / spacing).astype(int)
        ok = (col >= 0) & (col < n) & (row >= 0) & (row < n)
        out[row[ok], col[ok]] = 1
        sigma = 15 / spacing
        out = np.minimum(1, ndimage.gaussian_filter(out, sigma, truncate=2.5) * 2 * math.pi * sigma**2)
    return min(120.0, 25 + 0.35 * c.stems) * out


def _scrubbed(site, level: RegionLevel, half: float, c: Country, ploughed: np.ndarray | None) -> RegionLevel:
    """Bushes on the finest level, as thick at the border as they are in the tile. The compiler only carries trees across."""
    t, low = site.terrain, site.understory
    if low is None:
        return level
    open_ = (~site.cleared & (t.water_distance > 0)).astype(float)
    sigma = (9 / t.dy, 9 / t.dx)
    weight = ndimage.gaussian_filter(open_, sigma)
    bush = ndimage.gaussian_filter(np.clip(low, 0, 1) * open_, sigma) / np.maximum(weight, 0.05)
    n = len(level.dem)
    axis = np.linspace(-level.half_extent_m, level.half_extent_m, n)
    X, Y = np.meshgrid(axis, -axis)
    away = np.maximum(np.abs(X), np.abs(Y)) - half
    rim = np.maximum(np.abs(t.X), np.abs(t.Y)) > half - 25
    typical = float((bush * weight)[rim].sum() / max(weight[rim].sum(), 1e-9))
    beside = t.sample(bush, np.clip(X, -half, half), np.clip(Y, -half, half))
    share = lerp(beside, typical, smoothstep(0, 140, away)) * lerp(1, 0.3, smoothstep(200, level.half_extent_m - half, away))
    rng = site.rng("scrub")
    share = share * np.exp(0.9 * fractal_noise(rng, X, Y, 34.0, 3, 0.6) - 0.25)
    share *= np.exp(-level.tree_density / 220) * (level.landcover != WATER)
    if ploughed is not None:
        share = np.where(ploughed, 0, share)
    spots = (rng.random((n, n)) < np.clip(share / 0.8, 0, 0.9)) & (away > 0)
    tone = np.array((0.078, 0.084, 0.048, 0.25)) if c.cured > 0.6 else np.array((0.043, 0.058, 0.026, 0.29))
    albedo = level.albedo.copy()
    albedo[spots] += (tone * rng.uniform(0.75, 1.25, (int(spots.sum()), 1)) - albedo[spots]) * 0.8
    return replace(level, albedo=albedo.astype("<f4"))


def _road_graph(z, cost, step: float):
    """Costs of moving between points ``step`` apart: distance, grade, and ``cost`` for the ground itself, infinite where it is closed."""
    n = len(z)
    ids, src, dst, weight = np.arange(n * n).reshape(n, n), [], [], []
    for j, i in ((0, 1), (1, 0), (1, 1), (1, -1), (1, 2), (2, 1), (1, -2), (2, -1)):
        a = (slice(0, n - j), slice(max(0, -i), n - max(0, i)))
        b = (slice(j, n), slice(max(0, i), n - max(0, -i)))
        run = math.hypot(i, j) * step
        rise = np.abs(z[b] - z[a]) / run
        price = run * (cost[a] + cost[b]) / 2 * (1 + 12 * rise + 60 * np.maximum(0, rise - 0.08))
        open_ = np.isfinite(price)
        src.append(ids[a][open_])
        dst.append(ids[b][open_])
        weight.append(price[open_])
    joined = (np.concatenate(weight), (np.concatenate(src), np.concatenate(dst)))
    return sparse.coo_matrix(joined, shape=(n * n, n * n)).tocsr()


def _chain(back: np.ndarray, start: int, end: int) -> list[int]:
    chain = [end]
    while chain[-1] != start:
        chain.append(int(back[chain[-1]]))
    return chain


def _mix(base, color, amount):
    return base + (np.asarray(color) - base) * np.asarray(amount)[..., None]


def _bilinear(z: np.ndarray, rows: np.ndarray, cols: np.ndarray) -> np.ndarray:
    """Bilinear samples at every pair of a row and a column position, as a mesh of ``z`` would show them."""
    r = np.clip(np.floor(np.asarray(rows) + 1e-9).astype(int), 0, z.shape[0] - 2)
    q = np.clip(np.floor(np.asarray(cols) + 1e-9).astype(int), 0, z.shape[1] - 2)
    v, u = (np.asarray(rows) - r)[:, None], np.asarray(cols) - q
    lines = z[r] * (1 - v) + z[r + 1] * v
    return lines[:, q] * (1 - u) + lines[:, q + 1] * u


def _out_to_border(w, weight: np.ndarray, reach: float):
    """Spread the water of a tile over the wider and shallower channels that the backdrop has at the border."""
    if w.wet.any():
        away, nearest = ndimage.distance_transform_edt(~w.wet, return_indices=True)
        level = w.surface[tuple(nearest)]
        rise = (away > 0) & (away < reach) & (weight < 1) & (w.bed < level - 0.04)
        label, _ = ndimage.label(rise | w.wet)
        rise &= np.isin(label, np.unique(label[w.wet]))
        source = tuple(axis[rise] for axis in nearest)
        w.flow[rise], w.body[rise], w.surface[rise] = w.flow[source], w.body[source], level[rise]
    return w


def _waterway(s: Stream, half: float) -> Waterway | None:
    """The longest run of a stream inside the tile, for layouts that need its line."""
    inside = (np.abs(s.xy) <= half).all(1)
    if not s.wet or s.still or inside.sum() < 3:
        return None
    label, _ = ndimage.label(inside)
    run = np.flatnonzero(label == 1 + int(np.argmax(np.bincount(label)[1:])))
    points = [(round(float(x), 3), round(float(y), 3)) for x, y in s.xy[run]]
    return Waterway(points, round(float(s.width[run].mean()), 2), round(float(s.pool[run].mean()), 2))


__all__ = ["COUNTRIES", "PURPOSES", "Region", "join_country"]
