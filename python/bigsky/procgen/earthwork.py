"""Roads as earthworks: graded, drained, driven on, and carried over water.

``Earthwork.build`` takes the streets of a site and writes them into its terrain. Every road gets a longitudinal grade
that its class allows and a cross-section of crown, shoulder, ditch, cut and fill, baked into the DEM. Dirt and gravel
also get wheel ruts, potholes and the puddles that stand in them. Junctions get kerb radii, dead ends a place to turn,
and every road over water a ford, a culvert or a bridge.

``tile_roads.cpp`` builds the structures from the finished DEM. It finds the headwalls of a culvert where the
embankment stops, and the deck of a bridge between the road levels at both ends of the span.
"""

from __future__ import annotations

import heapq
import itertools
import math
from dataclasses import dataclass, field

import numpy as np
import shapely
from scipy import ndimage, sparse

from .contract import HydroBody, HydroContract, JunctionContract
from .geometry import (
    FAR,
    Box,
    Point,
    fractal_noise,
    lerp,
    polyline_nearest,
    resample,
    smoothstep,
)

GAUGE = 1.55  # metres between the wheel tracks of one vehicle
REACH = 18.0  # how far from its edge a road may move earth
FOOT = ("path", "footway", "steps", "stairway", "cycleway", "pedestrian", "sidewalk")
STEP = 0.5  # spacing of the stations of a grade line
RUN_ON = 25.0  # a road that gives out closer than this to the border was on its way across it
DEEP = 7.0  # cut or fill beyond which a road would rather climb steeper


@dataclass(frozen=True)
class RoadClass:
    """What a class of road is built to. Lengths are metres and slopes are rise over run."""

    rank: int
    grade: float  # steepest rise along the road
    sight: float  # length over which a vertical curve is eased
    radius: float  # of the kerb at a junction
    shoulder: float
    ditch: float  # depth
    head: str = "bulb"  # what a dead end turns into
    turning: float = 0.0  # radius of that head


CLASSES = {
    "primary": RoadClass(0, 0.08, 14, 11, 1.2, 0.45, "bulb", 11),
    "secondary": RoadClass(1, 0.08, 12, 10, 1.0, 0.45, "bulb", 10.5),
    "collector": RoadClass(2, 0.08, 11, 9, 0.9, 0.42, "bulb", 10),
    "tertiary": RoadClass(2, 0.08, 11, 9, 0.9, 0.42, "bulb", 10),
    "residential": RoadClass(3, 0.12, 8, 6.5, 0.6, 0.36, "bulb", 9),
    "local": RoadClass(3, 0.12, 8, 6.5, 0.6, 0.36, "bulb", 9),
    "service": RoadClass(4, 0.12, 7, 5, 0.55, 0.34, "hammerhead", 6.5),
    "driveway": RoadClass(5, 0.14, 5, 3.5, 0.4, 0.25, "none"),
    "track": RoadClass(6, 0.16, 5, 4.5, 0.45, 0.28, "bulb", 5.5),
}
WALK = RoadClass(9, 0.30, 3, 0, 0.25, 0.0, "none")


# What a build leaves behind -------------------------------------------------------


@dataclass
class Crossing:
    """A road over water, from ``s0`` to ``s1`` along the road."""

    road: int  # instance ID
    kind: str
    s0: float
    s1: float
    water_m: float  # elevation of the surface
    bed_m: float
    width_m: float  # of the water, square to the flow
    skew: float  # metres the channel moves along the road for every metre to the left of it
    center: float


@dataclass
class Puddle:
    x: float
    y: float
    surface_m: float
    depth_m: float
    area_m2: float
    road: int


@dataclass
class _Road:
    id: int
    points: list[Point]
    width: float
    name: str
    kind: RoadClass
    material: str
    surface: str
    curbed: bool
    extras: dict
    turning: str | None = None
    crossing: str | None = None  # asked for by the caller
    nodes: list[tuple[float, _Node]] = field(default_factory=list)  # by chainage
    crossings: list[Crossing] = field(default_factory=list)
    ground: np.ndarray | None = None  # natural elevation every STEP metres, and the banks where there is a channel
    aim: np.ndarray | None = None  # the nearest to it that suits the roads that meet this one
    grade: np.ndarray | None = None  # as built
    steep: float = 0.0

    def __post_init__(self):
        self.measure()

    def measure(self):
        self.p = np.asarray(self.points, dtype=float)
        self.s = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(self.p, axis=0).T))])

    @property
    def half(self) -> float:
        return self.width / 2

    @property
    def length(self) -> float:
        return float(self.s[-1])

    @property
    def paved(self) -> bool:
        return self.surface == "draped" and self.material not in ("gravel_road", "sierra_soil")

    @property
    def on_foot(self) -> bool:
        return self.kind is WALK

    @property
    def stations(self) -> np.ndarray:
        return np.linspace(0, self.length, max(2, math.ceil(self.length / STEP) + 1))

    def at(self, s) -> np.ndarray:
        return np.stack([np.interp(s, self.s, self.p[:, 0]), np.interp(s, self.s, self.p[:, 1])], axis=-1)

    def heading(self, s) -> np.ndarray:
        d = self.at(np.minimum(np.add(s, 0.6), self.length)) - self.at(np.maximum(np.subtract(s, 0.6), 0))
        return d / np.maximum(1e-9, np.hypot(d[..., 0], d[..., 1]))[..., None]

    def level(self, s):
        return np.interp(s, self.stations, self.grade)


@dataclass
class _Arm:
    road: _Road
    s: float
    way: int  # +1 where the arm leaves along the road, -1 against it
    room: float  # metres to the next junction or the end

    def at(self, d: float) -> np.ndarray:
        return self.road.at(self.s + self.way * d)

    def heading(self, d: float) -> np.ndarray:
        return self.way * self.road.heading(self.s + self.way * d)


@dataclass
class _Node:
    xy: Point
    kind: str = ""
    radius: float = 0.0
    z: float | None = None
    arms: list[_Arm] = field(default_factory=list)

    @property
    def drivable(self) -> list[_Arm]:
        return [a for a in self.arms if not a.road.on_foot]

    @property
    def smooth(self) -> bool:
        """Whether one road simply goes on as another here, or passes through."""
        arms = self.drivable
        if len(arms) != 2 or arms[0].road is arms[1].road:
            return len(arms) == 2
        return abs(arms[0].road.width - arms[1].road.width) < 0.5 and float(arms[0].heading(1.0) @ arms[1].heading(1.0)) < -0.75


def _left(v: np.ndarray) -> np.ndarray:
    return np.array([-v[1], v[0]])


# Lines --------------------------------------------------------------------------


def exit_line(points, bounds, run: float = 10.0) -> list[Point]:
    """The same line, leaving a tile once and for good.

    An end on the border keeps its place where the road walks up to the border and crosses it. Where it turns back or
    follows the border instead, the last ``run`` metres are laid again along the heading the road had before, turned to
    within 40 degrees of square.
    """
    x0, y0, x1, y1 = bounds
    p = np.asarray(points, dtype=float)

    def depth(q):
        return np.stack([q[..., 0] - x0, x1 - q[..., 0], q[..., 1] - y0, y1 - q[..., 1]], axis=-1)

    inside = depth(p).min(-1) > -1e-6
    if not inside.any():
        return [tuple(map(float, q)) for q in p]
    if not inside.all():  # keep the longest run within the tile, and end it where it crosses the border
        q = resample(p, 0.25)
        inside = depth(q).min(-1) > -1e-6
        runs = np.split(np.arange(len(q)), np.flatnonzero(np.diff(inside)) + 1)
        p = q[max((r for r in runs if inside[r[0]]), key=len)]
        if len(p) < 2:
            return [tuple(map(float, q)) for q in q[:2]]
    for _ in range(2):
        p = p[::-1]
        ahead = np.concatenate([np.cumsum(np.hypot(*np.diff(p, axis=0).T)[::-1])[::-1], [0]])
        if len(gone := np.flatnonzero((depth(p).min(-1) < 0.05) & (ahead < 2 * run) & (ahead[0] - ahead > run))):
            p = p[: gone[0] + 1]  # it was out already, and came back
        edge = depth(p[-1])
        side = int(edge.argmin())
        length = np.hypot(*np.diff(p, axis=0).T).sum()
        if edge[side] > 1.0 or length < 1.5 * run:
            continue
        normal = np.array([(-1, 0), (1, 0), (0, -1), (0, 1)][side], dtype=float)
        q = resample(p, 1.0)
        tail = q[-int(run) - 1 :]
        last = tail[-1] - tail[-4]
        approach = depth(tail)[:, side]
        if (np.diff(approach) < 0).all() and last @ normal > 0.6 * np.hypot(*last):
            on_border = np.array(p[-1])
            on_border[side // 2] = (x0, x1, y0, y1)[side]
            p = np.vstack([p[:-1], on_border])
            continue
        # The last point from which the road still had the room to turn toward the border.
        away = depth(q)[:, side]
        k = max(4, int(np.flatnonzero(away >= min(run, away.max()))[-1]))
        head = q[k] - q[k - 4]
        angle = math.atan2(normal[0] * head[1] - normal[1] * head[0], head @ normal)
        angle = float(np.clip(angle, -math.radians(40), math.radians(40)))
        c, s = math.cos(angle), math.sin(angle)
        way = np.array([c * normal[0] - s * normal[1], s * normal[0] + c * normal[1]])
        out = q[k] + way * away[k] / (way @ normal)
        out = np.clip(out, (x0, y0), (x1, y1))
        p = np.vstack([q[: k + 1], resample([q[k], out], 1.0)[1:]])
    return [tuple(map(float, q)) for q in p]


def _eased(piece: np.ndarray, sigma: float = 2.0) -> np.ndarray:
    """A polyline with its corners rounded, resampled about every metre, with both ends held."""
    p = resample(piece, 1.0)
    if len(p) < 5:
        return p
    n = min(len(p) - 1, int(4 * sigma))
    q = np.vstack([2 * p[0] - p[n:0:-1], p, 2 * p[-1] - p[-2 : -n - 2 : -1]])
    return ndimage.gaussian_filter1d(q, sigma, axis=0)[n : n + len(p)]


def _split(line: np.ndarray, s: np.ndarray, a: float, b: float) -> np.ndarray:
    """The part of a polyline between two chainages."""
    keep = (s > a + 1e-6) & (s < b - 1e-6)
    ends = [np.array([np.interp(c, s, line[:, k]) for k in (0, 1)]) for c in (a, b)]
    return np.vstack([ends[0], line[keep], ends[1]])


def _read(item) -> dict:
    """A road of a graph or a list as plain fields, whatever it is made of."""
    get = item.get if isinstance(item, dict) else lambda key, default=None: getattr(item, key, default)

    def first(*keys, default=None):
        return next((v for k in keys if (v := get(k)) is not None), default)

    points = first("points_xy", "points", "line")
    if points is None:
        raise ValueError("A road needs points_xy or points")
    material = first("material", default="gravel_road")
    out = {
        "points": [(float(x), float(y)) for x, y in (points.coords if hasattr(points, "coords") else points)],
        "width": float(first("width_m", "width", default=4.0)),
        "name": first("road_class", "klass", default="service"),
        "material": material,
        "surface": first("surface", default="ground" if material in ("gravel_road", "sierra_soil") else "draped"),
        "ends": (get("u"), get("v")),
    }
    for key in ("curb", "sidewalk", "has_centerline", "road_tint", "road_nir_scale", "drives", "turning", "crossing"):
        out[key] = get(key)
    for key in ("aprons", "walk_ranges"):
        out[key] = get(key) or []
    return out


# Water --------------------------------------------------------------------------


class _Water:
    """The water of a site on the grid of its DEM, before any earth is moved."""

    def __init__(self, site, hydro: HydroContract | None):
        t = self.terrain = site.terrain
        if hydro is None and t.waterways:
            hydro = self._from_waterways(site)
        self.contract = hydro
        self.surface = np.full(t.dem.shape, np.nan)
        self.flow = None
        if hydro is not None:
            standing = np.isin(hydro.body, [b.code for b in hydro.bodies if b.kind == "puddle"])
            self.surface = self._on_dem(np.where(standing, np.nan, hydro.surface))
            if hydro.flow is not None:
                self.flow = np.stack([self._on_dem(hydro.flow[..., k]) for k in (0, 1)], axis=-1)
        self.depth = np.nan_to_num(self.surface - t.dem, nan=-1.0)
        self.wet = self.depth > 0.01
        self.away = ndimage.distance_transform_edt(~self.wet, sampling=(t.dy, t.dx)) if self.wet.any() else np.full(t.dem.shape, FAR)

    def _on_dem(self, grid):
        rows, cols = self.terrain.dem.shape
        if grid.shape == (rows, cols):
            return np.asarray(grid, dtype=float)
        j = np.round(np.linspace(0, grid.shape[0] - 1, rows)).astype(int)
        i = np.round(np.linspace(0, grid.shape[1] - 1, cols)).astype(int)
        return np.asarray(grid[np.ix_(j, i)], dtype=float)

    def _from_waterways(self, site) -> HydroContract:
        """Carve the beds of terrain that only names its waterways, and lay a surface over them.

        A ribbon of water follows the DEM, so it would climb over an embankment. A surface stays level and passes under it.
        """
        t = self.terrain
        surface, body = np.full(t.dem.shape, np.nan), np.zeros(t.dem.shape, np.uint8)
        flow, bodies = np.zeros((*t.dem.shape, 2)), []
        for code, way in enumerate(t.waterways, 1):
            line = resample(way.points, 1.0)
            level = ndimage.gaussian_filter1d(t.elevation(line[:, 0], line[:, 1]), 4, mode="nearest")
            level = np.minimum.accumulate(level) if level[0] >= level[-1] else np.minimum.accumulate(level[::-1])[::-1]
            d, s, _ = polyline_nearest(line, t.X, t.Y)
            at = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(line, axis=0).T))])
            top = np.interp(s, at, level) - min(0.15, 0.25 * way.depth)
            half = way.width / 2
            t.dem -= way.depth * (1 - smoothstep(0.35 * half, 1.25 * half, d))
            here = (d < 1.6 * half + 0.5) & (top > t.dem)
            surface[here], body[here] = top[here], code
            ahead = np.gradient(line, axis=0) * (1 if level[0] >= level[-1] else -1)
            ahead /= np.maximum(1e-9, np.hypot(*ahead.T))[:, None]
            speed = 0.7 * (1 - smoothstep(0, 1.3 * half, d))
            for k in (0, 1):
                flow[..., k] = np.where(here, speed * np.interp(s, at, ahead[:, k]), flow[..., k])
            bodies.append(HydroBody(site.issue_id(), code, "stream"))
        t.analyze()
        return HydroContract(surface.astype("<f4"), body, bodies, flow.astype("<f4"))

    def spans(self, road: _Road) -> list[tuple[float, float]]:
        """Runs of a road that lie in water, with a bank on either side."""
        s = np.linspace(0, road.length, max(2, math.ceil(road.length / 0.2) + 1))
        p = road.at(s)
        wet = self.terrain.sample(self.wet.astype(float), p[:, 0], p[:, 1]) > 0.5
        runs = [r for r in np.split(np.arange(len(s)), np.flatnonzero(np.diff(wet)) + 1) if wet[r[0]]]
        merged: list[list[float]] = []
        for r in runs:
            if merged and s[r[0]] - merged[-1][1] < 2.0:
                merged[-1][1] = float(s[r[-1]])
            else:
                merged.append([float(s[r[0]]), float(s[r[-1]])])
        return [(a, b) for a, b in merged if a > 1.0 and b < road.length - 1.0]

    def direction(self, x: float, y: float, reach: float) -> np.ndarray:
        """Which way the channel runs near a point."""
        t = self.terrain
        view = t.window(x, y, reach)
        near = self.wet[view] & (np.hypot(t.X[view] - x, t.Y[view] - y) < reach)
        if self.flow is not None:
            f = self.flow[view][near].mean(0)
            if np.hypot(*f) > 1e-3:
                return f / np.hypot(*f)
        q = np.column_stack([t.X[view][near], t.Y[view][near]])
        return np.linalg.svd(q - q.mean(0), full_matrices=False)[2][0]


# Grade lines ----------------------------------------------------------------------


def _limited(z: np.ndarray, slope: float, step: float) -> np.ndarray:
    """The line half way between the highest one under ``z`` and the lowest one over it that keep within a slope."""
    ramp = slope * step * np.arange(len(z))

    def under(v):
        ahead = np.minimum.accumulate(v - ramp) + ramp
        return np.minimum(ahead, np.minimum.accumulate((v + ramp)[::-1])[::-1] - ramp)

    return 0.5 * (under(z) - under(-z))


def _reach(links, z: np.ndarray) -> np.ndarray:
    """The highest surface under ``z`` that climbs no more than its links allow, over a network. Infinite ``z`` is free."""
    known = np.flatnonzero(np.isfinite(z))
    if not len(known):
        return np.full(len(z), np.inf)
    n, low = len(z), z[known].min()
    source = sparse.coo_matrix((z[known] - low + 1.0, (np.full(len(known), n), known)), shape=(n + 1, n + 1))
    i, j, rise = links
    graph = sparse.coo_matrix((np.r_[rise, rise], (np.r_[i, j], np.r_[j, i])), shape=(n + 1, n + 1)) + source
    return sparse.csgraph.dijkstra(graph.tocsr(), indices=n)[:n] + low - 1.0


def _grade_line(ground, aim, step, kind: RoadClass, pins, floors, decks) -> tuple[np.ndarray, float]:
    """A grade line near ``aim`` over ``ground``, and the slope it was held to.

    ``pins`` are ``(from, to, z)`` in metres along the line that it must meet, ``floors`` runs it must clear, and
    ``decks`` runs that must be straight. The slope only gives way where the pins or too deep a cut demand it.
    """
    s = step * np.arange(len(ground))
    slope = kind.grade
    for i, (a0, a1, za) in enumerate(pins):
        for b0, b1, zb in pins[i + 1 :]:
            apart = max(b0 - a1, a0 - b1)
            if apart > 0.5:
                slope = max(slope, 1.02 * abs(za - zb) / apart)

    def beyond(a, b):
        return np.maximum(0, np.maximum(a - s, s - b))

    for _ in range(12):
        lo, hi = np.full(len(s), -np.inf), np.full(len(s), np.inf)
        for a, b, z in pins:
            lo, hi = np.maximum(lo, z - slope * beyond(a, b)), np.minimum(hi, z + slope * beyond(a, b))
        for a, b, z in floors:
            lo = np.maximum(lo, z - slope * beyond(a, b))
        hi = np.maximum(lo, hi)
        line = np.clip(_limited(ndimage.gaussian_filter1d(aim, kind.sight / 2 / step, mode="nearest"), 0.94 * slope, step), lo, hi)
        if np.abs(line - ground).max() < DEEP + max((z - ground.min() for *_, z in floors), default=0):
            break
        slope *= 1.12
    for ease in (kind.sight / 3, kind.sight / 4, 1.0):
        line = np.clip(ndimage.gaussian_filter1d(line, ease / step, mode="nearest"), lo, hi)
        line = np.clip(_limited(line, slope, step), lo, hi)
    for a, b in decks:
        on = (s >= a) & (s <= b)
        line[on] = np.interp(s[on], [a, b], np.interp([a, b], s, line))
    return line, slope


def _filled(z: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """The ground under ``mask`` raised to the level at which water would run off to the cells around it."""
    full = np.where(mask, np.inf, z)
    rows, cols = z.shape
    rim = ndimage.binary_dilation(mask) & ~mask
    border = np.zeros(mask.shape, bool)
    border[[0, -1]], border[:, [0, -1]] = True, True
    full[mask & border] = z[mask & border]
    queue = [(float(full[j, i]), int(j), int(i)) for j, i in zip(*np.nonzero(rim | (mask & border)))]
    heapq.heapify(queue)
    while queue:
        level, j, i = heapq.heappop(queue)
        for b, a in ((j - 1, i), (j + 1, i), (j, i - 1), (j, i + 1)):
            if 0 <= b < rows and 0 <= a < cols and full[b, a] == np.inf:
                full[b, a] = max(level, z[b, a])
                heapq.heappush(queue, (float(full[b, a]), b, a))
    return full


# Build ----------------------------------------------------------------------------


@dataclass
class Earthwork:
    """The roads of a site after they were built, with what they needed on the way."""

    roads: list[dict] = field(default_factory=list)
    junctions: list[JunctionContract] = field(default_factory=list)
    crossings: list[Crossing] = field(default_factory=list)
    puddles: list[Puddle] = field(default_factory=list)
    grades: dict[int, tuple[float, float]] = field(default_factory=dict)  # by road: steepest slope and what its class allows
    cut_m: float = 0.0
    fill_m: float = 0.0

    @classmethod
    def build(cls, site, graph, *, hydro: HydroContract | None = None, rain: float = 0.5) -> Earthwork:
        """Build the roads of ``graph`` into a site.

        ``graph`` is a ``StreetGraph`` or a list of roads, each a dict or an object with ``points_xy``, ``width_m``,
        ``material`` and ``road_class``. A dict may also carry ``turning`` ("bulb", "hammerhead" or "none", for an end
        that has a reason), ``crossing`` ("ford", "culvert" or "bridge"), and ``drives``, points that a driveway leads to.
        ``rain`` from 0 to 1 fills the puddles.
        """
        return _Builder(site, graph, hydro, rain).run()


class _Builder:
    def __init__(self, site, graph, hydro, rain):
        self.site, self.terrain, self.rain = site, site.terrain, rain
        self.out = Earthwork()
        self.water = _Water(site, hydro if hydro is not None else site.hydro)
        if self.water.contract is not None:
            site.hydro = self.water.contract
        self.natural = self.terrain.dem.copy()
        self.roads: list[_Road] = []
        self.nodes: list[_Node] = []
        self._read(graph)

    def run(self) -> Earthwork:
        for road in self.roads:
            self._cross_water(road)
        self._set_grades()
        self.shapes = []
        for nodes in sorted(self._meetings(), key=lambda nodes: sum(len(n.drivable) for n in nodes) == 1):  # heads take the room that is left
            if shape := self._outline(nodes):
                self.shapes.append(shape)
        self._move_earth()
        self._drive()
        self._stand_water()
        self._record()
        self.terrain.analyze()
        return self.out

    # Network ---------------------------------------------------------------------

    def _read(self, graph):
        specs = [_read(item) for item in getattr(graph, "edges", graph)]
        bounds, named = self.terrain.bounds, {}
        for node in getattr(graph, "nodes", ()):
            named[node.id] = _Node(tuple(node.xy), getattr(node, "kind", ""), getattr(node, "radius_m", 0.0))
        lines = [np.array(exit_line(spec["points"], bounds)) for spec in specs]
        feet = [spec["name"] in FOOT for spec in specs]
        if self.site.region is not None:
            self._run_on(specs, lines, feet)
        nodes: list[_Node] = []
        marks: list[list[tuple[float, _Node]]] = [[] for _ in specs]  # chainage and node, for every road

        def node_at(xy, reach):
            near = [n for n in nodes if math.dist(n.xy, xy) < reach]
            return min(near, key=lambda n: math.dist(n.xy, xy), default=None)

        chains = [np.concatenate([[0], np.cumsum(np.hypot(*np.diff(p, axis=0).T))]) for p in lines]
        shapes = [shapely.LineString(p) for p in lines]
        tree = shapely.STRtree(shapes)
        # Roads that cross in the open, then ends that meet the side of another road, then ends that meet each other.
        for i, shape in enumerate(shapes):
            for j in sorted(int(k) for k in tree.query(shape, predicate="intersects")):
                if j <= i:
                    continue
                hit = shapely.intersection(shape, shapes[j])
                for part in getattr(hit, "geoms", [hit]):
                    if part.geom_type != "Point":
                        continue
                    xy = (part.x, part.y)
                    node = node_at(xy, 0.8)
                    if node is None:
                        nodes.append(node := _Node(xy))
                    for k in (i, j):
                        s = shapes[k].project(part)
                        if all(n is not node for _, n in marks[k]):
                            marks[k].append((s, node))
        for i, spec in enumerate(specs):
            for end, s in ((0, 0.0), (-1, float(chains[i][-1]))):
                xy = tuple(map(float, lines[i][end]))
                if any(abs(s - m) < 0.8 for m, _ in marks[i]):
                    continue
                node = node_at(xy, 0.8)
                if node is None:
                    nodes.append(node := _Node(xy))
                    for j in sorted(int(k) for k in tree.query(shapely.Point(xy).buffer(spec["width"] / 2 + 8))):
                        reach = specs[j]["width"] / 2 + 0.6
                        at = shapes[j].project(shapely.Point(xy))
                        if j != i and shapes[j].distance(shapely.Point(xy)) < reach and 1 < at < chains[j][-1] - 1:
                            on = shapes[j].interpolate(at)
                            node.xy = (on.x, on.y)
                            marks[j].append((at, node))
                            break
                marks[i].append((s, node))
        for node in nodes:
            known = min(named.values(), key=lambda n: math.dist(n.xy, node.xy), default=None)
            if known and math.dist(known.xy, node.xy) < 0.8:
                node.kind, node.radius = known.kind, known.radius
        self.nodes = nodes
        for spec, line, chain, mark, foot in zip(specs, lines, chains, marks, feet):
            mark.sort(key=lambda m: m[0])
            pieces = []
            for (a, u), (b, v) in itertools.pairwise(mark):
                piece = _split(line, chain, a, b)
                piece[0], piece[-1] = u.xy, v.xy
                piece = resample(_eased(piece), 2.0)
                piece[0], piece[-1] = u.xy, v.xy  # tile_roads.cpp knows a joint by its very coordinates
                pieces.append(piece)
            if not pieces or sum(np.hypot(*np.diff(p, axis=0).T).sum() for p in pieces) < 1.0:
                continue
            points = np.vstack([pieces[0], *(p[1:] for p in pieces[1:])])
            points = [(round(float(x), 3), round(float(y), 3)) for x, y in points]
            kind = WALK if foot else CLASSES.get(spec["name"], CLASSES["service"])
            # The same rule as in tile_roads.cpp, which gives these roads a curb unless the tile says no.
            marked = spec["has_centerline"] if spec["has_centerline"] is not None else kind.rank <= 2
            curbed = spec["surface"] == "draped" and spec["material"] == "asphalt_weathered" and spec["curb"] != "no"
            curbed = curbed and (spec["name"] == "residential" and spec["width"] >= 5 or kind.rank <= 2 and spec["width"] >= 7 and marked)
            road = _Road(self.site.issue_id(), points, spec["width"], spec["name"], kind, spec["material"], spec["surface"], curbed, spec,
                         spec["turning"], spec["crossing"])  # fmt: skip
            stops = np.concatenate([[0], np.cumsum([len(p) - 1 for p in pieces])])
            road.nodes = [(float(road.s[k]), node) for k, (_, node) in zip(stops, mark)]
            self.roads.append(road)
        wheeled = {id(node) for road in self.roads if not road.on_foot for s, node in road.nodes if s < 0.5 or s > road.length - 0.5}
        for road in self.roads:
            # A path that joins a road does not end the run of its kerbs.
            stops = [s for s, node in road.nodes if road.on_foot or id(node) in wheeled or sum(
                any(n is node for _, n in r.nodes) for r in self.roads if not r.on_foot) > 1]
            for s, node in road.nodes:
                before = [m for m in stops if m < s - 0.5]
                after = [m for m in stops if m > s + 0.5]
                if before:
                    node.arms.append(_Arm(road, s, -1, s - before[-1]))
                if after:
                    node.arms.append(_Arm(road, s, 1, after[0] - s))

    def _run_on(self, specs, lines, feet):
        """Take dead ends that point at the border from close by out to it, where the country carries them on."""
        bounds, others = np.array(self.terrain.bounds), [shapely.LineString(line) for line in lines]
        for i, spec in enumerate(specs):
            if feet[i] or spec["name"] == "driveway" or spec["turning"]:
                continue
            for end in (0, -1):
                p = lines[i] if end == 0 else lines[i][::-1]
                run = np.hypot(*(p - p[0]).T)
                if run[-1] < 12:
                    continue
                way = p[0] - p[int(np.argmax(run > 8))]
                way = way / np.hypot(*way)
                gap = np.where(way > 0, bounds[2:] - p[0], p[0] - bounds[:2])
                reach = gap / np.maximum(np.abs(way), 1e-9)
                side = int(np.argmin(reach))
                if not 0.05 < gap[side] < RUN_ON or abs(way[side]) < 0.6:
                    continue
                tip = p[0] + way * reach[side]
                tail = shapely.LineString([p[0], tip])
                if any(other.distance(tail) < 0.5 * (spec["width"] + specs[j]["width"]) + 1 for j, other in enumerate(others) if j != i):
                    continue
                spots = resample([p[0], tip], 1.0)
                if self.terrain.sample(self.water.away, *spots.T).min() < 0.5 * spec["width"] + 1.5:
                    continue
                if any(self.site.solids.blocked(Box(float(x), float(y), 0.5 * spec["width"], 0.5 * spec["width"])) for x, y in spots[1:-1]):
                    continue
                p = np.vstack([tip, spots[-2:0:-4], p])
                lines[i] = p if end == 0 else p[::-1]
                others[i] = shapely.LineString(lines[i])

    def _on_border(self, xy: Point) -> bool:
        x0, y0, x1, y1 = self.terrain.bounds
        return min(xy[0] - x0, x1 - xy[0], xy[1] - y0, y1 - xy[1]) < 1.5

    # Water -----------------------------------------------------------------------

    def _cross_water(self, road: _Road):
        t, water = self.terrain, self.water
        for a, b in water.spans(road):
            middle = 0.5 * (a + b)
            x, y = road.at(middle)
            along = road.heading(middle)
            flow = water.direction(x, y, max(4.0, b - a))
            square = float(flow @ _left(along))
            skew = float(np.clip((flow @ along) / (square if abs(square) > 0.3 else math.copysign(0.3, square)), -1, 1))
            width = (b - a) * max(0.45, abs(square))
            s = np.linspace(a, b, 24)
            p = road.at(s)
            surface = float(np.nanmedian(t.sample(np.nan_to_num(water.surface, nan=np.nanmedian(water.surface)), p[:, 0], p[:, 1])))
            bed = float(t.sample(self.natural, p[:, 0], p[:, 1]).min())
            kind = road.crossing or self._choose(road, width, surface - bed)
            # Where the banks level out, or stand clear of the water
            ends, high = [], 2.0 if kind == "bridge" else 0.75
            for start, way in ((a, -1), (b, 1)):
                at = start
                while abs(at - start) < 7 and 1.0 < at < road.length - 1.0:
                    here, further = (t.sample(self.natural, *road.at(at + way * d)) for d in (0.0, 0.5))
                    if here > surface + high or (here > surface + 0.25 and further - here < 0.05):
                        break
                    at += way * 0.25
                ends.append(at)
            if kind == "bridge":
                s0, s1 = min(ends[0], a - 0.6), max(ends[1], b + 0.6)
            elif kind == "culvert":
                room = 0.5 * width + 0.55
                s0, s1 = middle - room, middle + room
            else:
                s0, s1 = a - 0.7, b + 0.7
            s0, s1 = max(0.6, s0), min(road.length - 0.6, s1)
            crossing = Crossing(road.id, kind, round(s0, 3), round(s1, 3), surface, bed, width, skew, middle)
            road.crossings.append(crossing)
            self.out.crossings.append(crossing)
        for crossing in road.crossings:
            if crossing.kind == "bridge":
                self._straighten(road, crossing)

    def _straighten(self, road: _Road, c: Crossing):
        """Lay a road straight over a bridge, whose beams cannot bend, and ease it back into its curve on either side."""
        stops = [s for s, _ in road.nodes] + [0.0, road.length]
        before, after = max(s for s in stops if s <= c.s0), min(s for s in stops if s >= c.s1)
        a, b = max(before, c.s0 - 2.5), min(after, c.s1 + 2.5)
        # Even steps: where a road bends, a kerb beside a very short one would run backward.
        steps = np.linspace(before, after, max(1, math.ceil((after - before) / 2.0)) + 1)
        old = np.concatenate([road.s[road.s < before - 1e-6], steps, road.s[road.s > after + 1e-6]])
        p, start = road.at(old), road.at(c.s0)
        way = road.at(c.s1) - start
        way /= np.hypot(*way)
        chord = start + (((p - start) @ way)[:, None]) * way
        reach = [max(0.01, min(12.0, a - before)), max(0.01, min(12.0, after - b))]
        held = (1 - smoothstep(0, reach[0], a - old)) * (1 - smoothstep(0, reach[1], old - b))
        held *= (old > before) & (old < after)  # a junction stays where it is
        road.points = [(round(float(x), 3), round(float(y), 3)) for x, y in lerp(p, chord, held[:, None])]
        road.measure()

        def moved(s):
            return float(np.interp(s, old, road.s))

        road.nodes = [(moved(s), node) for s, node in road.nodes]
        for _, node in road.nodes:
            for arm in node.arms:
                if arm.road is road:
                    far = moved(arm.s + arm.way * arm.room)
                    arm.s = moved(arm.s)
                    arm.room = abs(far - arm.s)
        for other in road.crossings:
            other.s0, other.s1 = round(moved(other.s0), 3), round(moved(other.s1), 3)
            other.center = moved(other.center)

    @staticmethod
    def _choose(road: _Road, width: float, depth: float) -> str:
        """A crossing in proportion to the road and the stream."""
        rank = road.kind.rank
        if road.on_foot:
            return "ford" if width < 1.5 and depth < 0.25 else "bridge"
        if rank == CLASSES["track"].rank and width <= 6 and depth <= 0.55:
            return "ford"
        if rank > 2 and width <= 4:
            return "culvert"
        return "bridge"

    def _clearance(self, road: _Road, c: Crossing) -> tuple[list, list, list]:
        """What a crossing asks of the grade line: runs to meet, runs to clear and runs to keep straight."""
        if c.kind == "ford":
            wet = 0.5 * c.width_m
            return [(c.center - wet, c.center + wet, c.water_m - 0.17)], [], []
        if c.kind == "culvert":
            bore = float(np.clip(0.5 * c.width_m + 0.3, 0.6, 1.4))
            return [], [(c.s0 - 0.4, c.s1 + 0.4, c.bed_m + bore + 0.55)], []
        run = c.s1 - c.s0
        beams = np.clip(run / 17, 0.26, 1) + 0.24 if road.paved else np.clip(run / 15, 0.26, 1) + 0.09
        return [], [(c.s0 - 0.6, c.s1 + 0.6, c.water_m + beams + (0.75 if road.paved else 0.5))], [(c.s0, c.s1)]

    # Grade -----------------------------------------------------------------------

    def _chains(self) -> list[list[tuple[_Road, bool]]]:
        """Roads joined end to end where one simply continues as the next, so that a grade line runs through."""
        partner: dict[tuple[int, bool], tuple[int, bool]] = {}  # (road, at its end) to the same of its neighbour
        order = {road.id: k for k, road in enumerate(self.roads)}
        for node in self.nodes:
            ends = [a for a in node.arms if a.s < 0.5 or a.s > a.road.length - 0.5]
            pairs = []
            for i, a in enumerate(ends):
                for b in ends[i + 1 :]:
                    bend = float(a.heading(0.5) @ b.heading(0.5))
                    if a.road is not b.road and a.road.kind is b.road.kind and bend < -0.75:
                        pairs.append((abs(a.road.width - b.road.width) + 1 + bend, order[a.road.id], order[b.road.id], a, b))
            for *_, a, b in sorted(pairs, key=lambda p: p[:3]):
                keys = [(order[arm.road.id], arm.s > 0.5) for arm in (a, b)]
                if not any(key in partner for key in keys):
                    partner[keys[0]], partner[keys[1]] = keys[1], keys[0]
        chains, seen = [], set()
        starts = [(k, end) for k in range(len(self.roads)) for end in (False, True) if (k, end) not in partner]
        for start in starts + [(k, False) for k in range(len(self.roads))]:
            k, entered = start
            chain = []
            while k not in seen:
                seen.add(k)
                chain.append((self.roads[k], entered))  # entered at its end, so it runs backward
                if (k, not entered) not in partner:
                    break
                k, entered = partner[k, not entered]
            if chain:
                chains.append(chain)
        return sorted(chains, key=lambda c: (c[0][0].kind.rank, -max(r.width for r, _ in c), -sum(r.length for r, _ in c)))

    def _agree(self, chains):
        """Set what every road aims for, so that no short one is left to climb between two others that ignored it.

        The stations of all roads form one network. The aim is half way between the highest surface under the ground and
        the lowest one over it that keep every road within its slope, and it meets the pins.
        """
        for road in self.roads:
            s, p = road.stations, road.at(road.stations)
            road.ground = self.terrain.sample(self.natural, p[:, 0], p[:, 1])
            for c in road.crossings:
                _, floors, decks = self._clearance(road, c)
                for a, b in decks + [(a, b) for a, b, _ in floors]:  # the ground a road sees at a channel is its banks
                    on = (s > a - 0.5) & (s < b + 0.5)
                    road.ground[on] = np.interp(s[on], [a - 0.5, b + 0.5], np.interp([a - 0.5, b + 0.5], s, road.ground))
            road.aim = road.ground
        roads = [road for road in self.roads if not road.on_foot]
        if not roads:
            return
        order = {road.id: k for k, chain in enumerate(chains) for road, _ in chain}
        first = dict(zip([r.id for r in roads], np.cumsum([0] + [len(r.stations) for r in roads])))
        total = sum(len(r.stations) for r in roads)
        natural = np.concatenate([r.ground for r in roads])
        wanted = np.concatenate([ndimage.gaussian_filter1d(r.ground, r.kind.sight / 2 / STEP, mode="nearest") for r in roads])
        pinned, floor = np.full(total, np.inf), np.full(total, np.inf)  # the floors with their sign turned

        def station(road, s):
            return first[road.id] + int(np.abs(road.stations - s).argmin())

        i, j, rise, owner = [], [], [], []
        for k, road in enumerate(roads):
            s = road.stations
            climb = np.diff(s) * 0.88 * road.kind.grade
            for at, node in road.nodes:
                greater = [a.road.half for a in node.drivable if order[a.road.id] < order[road.id]]
                if greater and len(node.drivable) > 2:  # the level landing where it meets them
                    climb[np.abs(0.5 * (s[1:] + s[:-1]) - at) < max(greater) + 1.5] = 1e-5
                if self._on_border(node.xy):
                    pinned[station(road, at)] = float(self.terrain.sample(self.natural, *node.xy))
            for c in road.crossings:
                pins, floors, _ = self._clearance(road, c)
                for a, b, z in pins:
                    pinned[station(road, a) : station(road, b) + 1] = z
                for a, b, z in floors:
                    floor[station(road, a) : station(road, b) + 1] = -z
            n = first[road.id] + np.arange(len(climb))
            i.append(n), j.append(n + 1), rise.append(climb), owner.append(np.full(len(climb), k))
        for node in self.nodes:
            meet = sorted({station(a.road, a.s) for a in node.drivable})
            i.append(np.array(meet[1:], int)), j.append(np.array(meet[:-1], int))
            rise.append(np.full(len(meet) - 1 if meet else 0, 1e-5)), owner.append(np.full(len(meet) - 1 if meet else 0, -1))
        i, j, rise, owner = (np.concatenate(v) for v in (i, j, rise, owner))
        whose = np.repeat(np.arange(len(roads)), [len(r.stations) for r in roads])
        for _ in range(12):
            links = (i, j, rise)
            aim = 0.5 * (_reach(links, wanted) - _reach(links, -wanted))
            low = np.maximum(-_reach(links, -pinned), -_reach(links, floor))
            aim = np.clip(aim, low, np.maximum(low, _reach(links, pinned)))
            deep = np.unique(whose[(np.abs(aim - natural) > DEEP) & (floor == np.inf)])
            if not len(deep):
                break
            rise = np.where(np.isin(owner, deep) & (rise > 1e-4), 1.12 * rise, rise)
        for road in roads:
            road.aim = aim[first[road.id] :][: len(road.stations)]

    def _set_grades(self):
        chains = self._chains()
        self._agree(chains)
        for chain in chains:
            pins, floors, decks, spots = [], [], [], []
            offset = 0.0
            total = sum(road.length for road, _ in chain)
            step = total / max(1, math.ceil(total / STEP))
            for road, back in chain:

                def place(s, road=road, back=back, offset=offset):
                    return offset + (road.length - s if back else s)

                for c in road.crossings:
                    p, f, d = self._clearance(road, c)
                    pins += [(*sorted((place(a), place(b))), z) for a, b, z in p]
                    floors += [(*sorted((place(a), place(b))), z) for a, b, z in f]
                    decks += [tuple(sorted((place(a), place(b)))) for a, b in d]
                for s, node in road.nodes:
                    spots.append((place(s), node))
                offset += road.length
            at = step * np.arange(round(total / step) + 1)
            ground, aim = np.zeros(len(at)), np.zeros(len(at))
            offset = 0.0
            for road, back in chain:
                here = (at >= offset - 1e-6) & (at <= offset + road.length + 1e-6)
                s = np.clip(at[here] - offset, 0, road.length)
                s = road.length - s if back else s
                ground[here], aim[here] = np.interp(s, road.stations, road.ground), np.interp(s, road.stations, road.aim)
                offset += road.length
            for s, node in spots:
                if node.z is not None:
                    # The lesser road meets the greater one at the edge of its crown, and level.
                    beyond = max((a.road.half for a in node.arms if a.road.grade is not None), default=0) + 1.5
                    level = beyond if len(node.arms if chain[0][0].on_foot else node.drivable) > 2 else 0
                    pins.append((s - level, s + level, node.z - 0.02 * level))
                elif self._on_border(node.xy):
                    pins.append((s, s, float(self.terrain.sample(self.natural, *node.xy))))
            line, _ = _grade_line(ground, aim, step, chain[0][0].kind, sorted(pins), floors, decks)
            for s, node in spots:
                if node.z is None:
                    node.z = float(np.interp(s, at, line))
            offset = 0.0
            for road, back in chain:
                s = road.stations
                road.grade = np.interp(offset + (road.length - s if back else s), at, line)
                road.steep = float(np.abs(np.diff(road.grade) / (s[1] - s[0])).max())
                self.out.grades[road.id] = (road.steep, road.kind.grade)
                offset += road.length

    # Junctions ----------------------------------------------------------------------

    def _meetings(self) -> list[list[_Node]]:
        """The nodes, with junctions that are too close to have kerbs of their own taken together."""
        busy = [n for n in self.nodes if len(n.drivable) >= 3]
        groups = {id(n): [n] for n in self.nodes}
        for road in self.roads:
            stops = [(s, n) for s, n in road.nodes if any(n is b for b in busy)]
            for (s, a), (e, b) in itertools.pairwise(stops):
                need = 5.0
                for node in (a, b):
                    others = [arm.road for arm in node.drivable if arm.road is not road]
                    need += max((r.half + min(r.kind.radius, road.kind.radius) for r in others), default=0)
                if e - s < need and groups[id(a)] is not groups[id(b)]:
                    joined = groups[id(a)] + groups[id(b)]
                    for node in joined:
                        groups[id(node)] = joined
        return list({id(g): g for g in groups.values()}.values())

    def _outline(self, nodes: list[_Node]) -> _Shape | None:
        arms = [a for node in nodes for a in node.drivable]
        if len(arms) >= 3 or len(arms) == 2 and not nodes[0].smooth:
            linked = {(a.road.id, round(a.s, 3)) for a in arms}
            parts, mouths = [], []
            for node in nodes:
                joined = {id(a) for a in node.drivable if (a.road.id, round(a.s + a.way * a.room, 3)) in linked}
                part, ends = self._flared(node, joined)
                parts.append(part)
                mouths += ends
            polygon = shapely.unary_union(parts)
        elif len(arms) == 1 and not self._on_border(nodes[0].xy) and nodes[0].kind not in ("exit", "plaza"):
            if (head := self._head(nodes[0], arms[0])) is None:
                return None
            polygon, mouth = head
            mouths = [mouth]
        else:
            return None
        # Slits too thin for a kerb are closed, or the outline could touch itself.
        polygon = polygon.buffer(0.05, join_style="mitre").buffer(-0.05, join_style="mitre")
        if polygon.geom_type != "Polygon":
            return None
        # tile_roads.cpp takes a single edge between two square corners for the mouth of a road, so the rest are split.
        ring = np.array(shapely.geometry.polygon.orient(polygon.simplify(0.004)).exterior.coords)
        points = []
        for a, b in itertools.pairwise(ring):
            points.append(a)
            middle = 0.5 * (a + b)
            if np.hypot(*(b - a)) > 1.0 and min(np.hypot(*(middle - m)) for m in mouths) > 0.1:
                points.append(middle)
        ring = [(round(float(x), 3), round(float(y), 3)) for x, y in points]
        ring = [p for k, p in enumerate(ring) if math.dist(p, ring[k - 1]) > 0.02]
        roads = []
        for a in sorted(arms, key=lambda a: (a.road.surface == "ground", a.road.kind.rank, -a.road.width, a.road.id)):
            if a.road not in roads:
                roads.append(a.road)
        return _Shape(nodes, arms, ring, shapely.Polygon(ring), roads)

    @staticmethod
    def _flared(node: _Node, joined) -> tuple[shapely.Polygon, list[np.ndarray]]:
        """The carriageways around a node, rounded at every corner that traffic turns, and the middle of every mouth.

        An arm in ``joined`` leads to a junction so close that both have one outline, and reaches all the way there.
        """
        center = np.asarray(node.xy)
        way = {}
        for a in node.drivable:
            v = a.at(min(max(2.5, a.road.half + 0.6 * a.road.kind.radius), a.room)) - center
            way[id(a)] = v / np.hypot(*v)
        arms = sorted(node.drivable, key=lambda a: math.atan2(*way[id(a)][::-1]))
        room = {id(a): (a.room - 0.5 if id(a) in joined else 0.46 * a.room) for a in arms}
        mouth = {id(a): 1.0 for a in arms}
        corners, wedges, tapers = [], [], []
        for a, b in zip(arms, arms[1:] + arms[:1]):
            u, v = way[id(a)], way[id(b)]
            gap = (math.atan2(v[1], v[0]) - math.atan2(u[1], u[0])) % (2 * math.pi)
            p, q = _left(u) * a.road.half, -_left(v) * b.road.half
            if gap < math.pi - 0.25:
                cross = u[0] * v[1] - u[1] * v[0]
                corner = p + u * ((q - p)[0] * v[1] - (q - p)[1] * v[0]) / cross
                da, db = corner @ u, corner @ v
                tangent = min(min(a.road.kind.radius, b.road.kind.radius) / math.tan(gap / 2), room[id(a)] - da, room[id(b)] - db)
                if tangent > 0.2:
                    corners.append((a, b, tangent * math.tan(gap / 2)))
                    mouth[id(a)], mouth[id(b)] = max(mouth[id(a)], da + tangent), max(mouth[id(b)], db + tangent)
            elif abs(gap - math.pi) < 0.5 and abs(a.road.half - b.road.half) > 0.05:  # a straight run that changes width
                narrow = b if a.road.half > b.road.half else a
                mouth[id(narrow)] = max(mouth[id(narrow)], 5 * abs(a.road.half - b.road.half))
                tapers.append((center + (p if narrow is b else q), narrow, -1 if narrow is b else 1))
            elif gap > math.pi:  # the outside of a bend
                start = math.atan2(p[1], p[0])
                share = np.linspace(0, 1, max(2, math.ceil((gap - math.pi) / 0.14)) + 1)
                radius, turn = lerp(a.road.half, b.road.half, share), start + (gap - math.pi) * share
                arc = center + radius[:, None] * np.stack([np.cos(turn), np.sin(turn)], axis=-1)
                wedges.append(shapely.Polygon([center, *arc]).buffer(0.005))
        strips, ends = {}, []
        for a in arms:
            m = a.room if id(a) in joined else min(mouth[id(a)] + 1.0, 0.48 * a.room)
            along = [(a.at(d), _left(a.heading(d)) * a.road.half) for d in np.linspace(0, m, max(1, math.ceil(m / 1.5)) + 1)]
            strips[id(a)] = shapely.Polygon([at - side for at, side in along] + [at + side for at, side in along[::-1]]).buffer(0)
            ends.append(along[-1][0])
            wedges += [shapely.Polygon([center, corner, along[-1][0] + side * along[-1][1]]).buffer(0.005) for corner, arm, side in tapers if arm is a]
        # Growing two strips and shrinking them again fills the corner between them with an arc.
        fillets = [
            shapely.union(strips[id(a)], strips[id(b)]).buffer(r, join_style="mitre").buffer(-r, quad_segs=max(3, round(math.pi / 2 / 0.14)))
            for a, b, r in corners
        ]
        return shapely.unary_union([*strips.values(), *wedges, *fillets]), ends

    def _head(self, node: _Node, arm: _Arm):
        """Room to turn round at the end of a road, as large as the ground allows."""
        road, back = arm.road, arm.heading(0.5)
        style = road.turning or ("bulb" if node.kind == "turning_head" else road.kind.head)
        if style == "none":
            return None
        half, full = road.half, max(node.radius or road.kind.turning, road.half + 1.5)

        def world(points):  # along the road up to its end, and straight on beyond
            return [arm.at(max(0, x)) + min(0, x) * back + y * _left(arm.heading(max(0, x))) for x, y in points]

        def bulb(radius):
            neck = 0.8 * radius
            x = math.sqrt((radius + neck) ** 2 - (half + neck) ** 2)
            touch = math.atan2(half + neck, x)
            upper = [(x + neck * math.cos(a), half + neck + neck * math.sin(a)) for a in np.linspace(-math.pi / 2, touch - math.pi, 11)]
            n = max(8, math.ceil((2 * math.pi - 2 * touch) / 0.11))
            around = [(radius * math.cos(a), radius * math.sin(a)) for a in np.linspace(touch, 2 * math.pi - touch, n + 1)[1:-1]]
            lower = [(px, -py) for px, py in upper[::-1]]
            m = x + 0.5
            return m, world([(m, -half), (m, half), *upper, *around, *lower])

        def hammerhead(reach):
            turn, soft = 2.8, min(1.0, 0.8 * half)
            x, y = half + turn, half + reach
            inner = [(x + turn * math.cos(a), half + turn + turn * math.sin(a)) for a in np.linspace(-math.pi / 2, -math.pi, 6)]
            corner = [(half - soft + soft * math.cos(a), y - soft + soft * math.sin(a)) for a in np.linspace(0, math.pi / 2, 5)]
            outer = [(-half + soft - soft * math.sin(a), y - soft + soft * math.cos(a)) for a in np.linspace(0, math.pi / 2, 5)]
            upper = [*inner, *corner, *outer]
            m = x + 0.5
            return m, world([(m, -half), (m, half), *upper, *((px, -py) for px, py in upper[::-1])])

        makers = [(hammerhead, 5.5), (hammerhead, 4.0)] if style == "hammerhead" else []
        makers += [(bulb, max(half + 1.0, share * full)) for share in (1.0, 0.85, 0.7, 0.55, 0.0)]
        for make, size in makers:
            m, ring = make(size)
            if m < 0.6 * arm.room and self._clear(ring, road):
                return shapely.Polygon(ring), arm.at(m)
        return None

    def _clear(self, ring, road: _Road) -> bool:
        x0, y0, x1, y1 = self.terrain.bounds
        shape = shapely.Polygon(ring).buffer(0.6)
        a, b, c, d = shape.bounds
        if a < x0 + 1 or b < y0 + 1 or c > x1 - 1 or d > y1 - 1:
            return False
        q = resample([*ring, ring[0]], 1.0)
        if self.terrain.sample(self.water.away, q[:, 0], q[:, 1]).min() < 1.5:
            return False
        if any(shape.intersects(other.polygon) for other in self.shapes):
            return False
        if any(shape.intersects(shapely.LineString(r.points).buffer(r.half)) for r in self.roads if r is not road and not r.on_foot):
            return False
        return not any(shape.intersects(shapely.Polygon(box.corners())) for box, _ in self.site.solids.boxes)

    # Earth -----------------------------------------------------------------------------

    def _view(self, points, reach: float):
        t, p = self.terrain, np.asarray(points, dtype=float)
        lo, hi = p.min(0) - reach, p.max(0) + reach
        rows, cols = t.dem.shape
        r0, r1 = math.floor((t.bounds[3] - hi[1]) / t.dy), math.ceil((t.bounds[3] - lo[1]) / t.dy)
        c0, c1 = math.floor((lo[0] - t.bounds[0]) / t.dx), math.ceil((hi[0] - t.bounds[0]) / t.dx)
        return slice(max(0, r0), max(1, min(rows, r1 + 1))), slice(max(0, c0), max(1, min(cols, c1 + 1)))

    def _section(self, road: _Road) -> _Section:
        """Where the cells around a road lie on it, and how high its bed is there."""
        t = self.terrain
        view = self._view(road.points, road.half + REACH)
        d, s, side = polyline_nearest(road.points, t.X[view], t.Y[view])
        stations = road.stations
        at, along = road.at(stations), road.heading(stations)
        across = np.stack([-along[:, 1], along[:, 0]], axis=-1)

        def offset(s, axis):
            x, y = t.X[view] - np.interp(s, stations, at[:, 0]), t.Y[view] - np.interp(s, stations, at[:, 1])
            return x * np.interp(s, stations, axis[:, 0]) + y * np.interp(s, stations, axis[:, 1])

        # The nearest point of a bend jumps from segment to segment, and a grade would turn every jump into a step.
        ahead = s + offset(s, along)
        s = np.clip(ahead, 0, road.length)
        reach = road.half + 5
        up, down = (t.sample(self.natural, *(at + k * reach * across).T) for k in (1, -1))
        tilt = ndimage.gaussian_filter1d((up - down) / (2 * reach), 5 / STEP, mode="nearest")  # positive where the hill is on the left
        # On a steep sidehill the whole bed leans to the ditch under the cut. Elsewhere it sheds water both ways.
        lean = np.zeros_like(tilt) if road.curbed or road.paved else smoothstep(0.10, 0.22, np.abs(tilt)) * np.sign(tilt)
        crown = 0.03 if not road.paved else 0.02
        if road.on_foot:
            crown = 0.01
        lean = np.interp(s, stations, lean)
        # Measured square to the road, so that the bed runs on evenly past an end.
        lateral = np.clip(offset(s, across), -road.half, road.half)
        off = np.abs(lateral)
        bed = np.interp(s, stations, road.grade)
        bed = bed - (1 - np.abs(lean)) * crown * (np.hypot(off, 0.4) - 0.4) - 0.03 * lean * lateral
        e = d - road.half
        for end, node in road.nodes:  # two roads share the ground at a joint along its bisector
            if node.smooth and not road.on_foot and node.drivable[0].road is not node.drivable[1].road:
                mine, other = sorted(node.drivable, key=lambda a: a.road is not road)
                split = mine.heading(0.5) - other.heading(0.5)
                past = (t.X[view] - node.xy[0]) * split[0] + (t.Y[view] - node.xy[1]) * split[1] < 0
                e = np.where(past & (np.abs(s - end) < road.half + 3), FAR, e)
        return _Section(road, view, d, s, side, e, bed, np.abs(ahead - s))

    def _slopes(self, e, edge, s, rng_noise, *, shoulder, ditch, curbed, foot):
        """The highest and lowest ground that a road leaves beside it, ``e`` metres from its edge."""
        if curbed:  # a level strip for the walk, then a graded bank
            x = np.maximum(0, e - 3.1)
            return edge + x / 2.2, edge - x / 2.2
        top = edge - 0.04 * np.clip(e, 0, shoulder)
        x = np.maximum(0, e - shoulder)
        if foot:
            return top + x / 0.9, top - x / 1.4
        run = 2 * ditch
        floor = 0.28 + 0.1 * rng_noise
        dug = -np.minimum(x, run) / 2 + np.maximum(0, x - run - floor) / (1.35 + 0.15 * rng_noise)
        return top + dug, top - x / (1.68 + 0.15 * rng_noise)

    def _move_earth(self):
        t, site, z0 = self.terrain, self.site, self.natural
        shape = z0.shape
        low, high = np.full(shape, -np.inf), np.full(shape, np.inf)
        design, weight = np.zeros(shape), np.zeros(shape)
        self.edge = np.full(shape, np.inf)  # to the nearest carriageway
        self.sections = [self._section(road) for road in self.roads]
        self.open = np.ones(shape)  # 0 inside a junction, which has a surface of its own
        built = np.zeros(shape, bool)  # steps that walls will hold, which must stay sharp
        ways = fractal_noise(site.rng("earthwork"), t.X, t.Y, 7.0, 2, 0.5).clip(-1.5, 1.5) / 1.5
        beside = smoothstep(0.4, 1.7, self.water.away)  # earth stays out of the channel
        by_road = {}
        self.wheeled = np.full(shape, np.inf)  # distance from the edge of the nearest road for vehicles
        for sec in self.sections:
            if not sec.road.on_foot:
                self.wheeled[sec.view] = np.minimum(self.wheeled[sec.view], sec.e)
        for junction in self.shapes:
            junction.view = self._view(junction.ring, REACH)
            X, Y = t.X[junction.view], t.Y[junction.view]
            d, _, _ = polyline_nearest([*junction.ring, junction.ring[0]], X, Y)
            junction.e = np.where(shapely.contains_xy(junction.polygon, X, Y), -d, d)
            self.open[junction.view] = np.minimum(self.open[junction.view], smoothstep(-1.5, 0, junction.e))
        for sec in self.sections:
            road, view = sec.road, sec.view
            by_road[road.id] = sec
            ditch = np.full(sec.e.shape, road.kind.ditch) * (1 + 0.15 * ways[view])
            for c in road.crossings:
                ditch *= smoothstep(0.3, 2.5, np.maximum(c.s0 - sec.s, sec.s - c.s1)) if c.kind == "ford" else 1
            upper, lower = self._slopes(
                sec.e, sec.bed, sec.s, ways[view], shoulder=road.kind.shoulder, ditch=ditch, curbed=road.curbed, foot=road.on_foot
            )
            fade = 1 - smoothstep(REACH - 6, REACH - 1, sec.e)
            keep = np.maximum(beside[view], sec.e < road.kind.shoulder) * fade
            on = np.clip((0.02 - sec.e) / 1.5, 0, 1) * np.maximum(self.open[view], 1e-3)
            for c in road.crossings:
                keep, on = self._make_way(sec, c, keep, on, built)
            if road.on_foot:  # a path stops at the edge of a road
                aside = smoothstep(-0.1, 0.8, self.wheeled[view])
                slack = 6 * (1 - aside)
                upper, lower, on = upper + slack, lower - slack, on * aside
            for junction in self.shapes:  # which grades its own verge, up to the mouth of the road
                if road in junction.roads:
                    p = road.at(road.stations)
                    within = road.stations[shapely.contains_xy(junction.polygon, p[:, 0], p[:, 1])]
                    if len(within):
                        first = -FAR if within[0] < 1 else within[0]
                        last = FAR if within[-1] > road.length - 1 else within[-1]
                        slack = 6 * smoothstep(0, 2, np.minimum(sec.s - first, last - sec.s))
                        upper, lower = upper + slack, lower - slack
            far = sec.e > REACH - 1
            upper, lower = np.where(far, np.inf, upper), np.where(far, -np.inf, lower)
            z = z0[view]
            low[view] = np.maximum(low[view], np.where(lower > z, z + keep * (np.maximum(lower, z) - z), lower))
            high[view] = np.minimum(high[view], np.where(upper < z, z + keep * (np.minimum(upper, z) - z), upper))
            design[view] += on * sec.bed
            weight[view] += on
            self.edge[view] = np.minimum(self.edge[view], sec.e)
        for junction in self.shapes:
            view, e = junction.view, junction.e
            top, share = np.zeros(e.shape), np.zeros(e.shape)
            through = {r.id: sum(a.road is r for a in junction.arms) for r in junction.roads}
            main = min(junction.roads, key=lambda r: (r.kind.rank, -through[r.id]))
            mains = {main.id}  # and what goes on from it straight across
            for node in junction.nodes:
                ahead = [a.heading(1.0) for a in node.drivable if a.road is main]
                mains |= {a.road.id for a in node.drivable if a.road.kind is main.kind and any(a.heading(1.0) @ v < -0.75 for v in ahead)}
            within = np.minimum.reduce([self._window(by_road[k].e, by_road[k].view, view, np.inf) for k in sorted(mains)])
            for road in junction.roads:
                sec = by_road[road.id]
                bed, off = self._window(sec.bed, sec.view, view, np.nan), self._window(sec.e, sec.view, view, np.inf)
                off = np.maximum(off, 0) + self._window(sec.past, sec.view, view, 0)
                w = np.where(np.isnan(bed), 0, 1 / (off + 0.35) ** 2)
                w *= 6 if road.id in mains else smoothstep(-0.5 * main.half, 0, within)  # which keeps its crown
                top, share = top + w * np.nan_to_num(bed), share + w
            bed = np.divide(top, share, out=np.zeros(e.shape), where=share > 0)
            if len(junction.arms) == 1:  # level across, where the nearest point of a road that bends would jump
                arm, (x, y) = junction.arms[0], junction.nodes[0].xy
                back = arm.at(arm.road.half + 4) - np.array([x, y])
                back /= np.hypot(*back)
                X, Y = t.X[view] - x, t.Y[view] - y
                ahead = np.maximum(0, X * back[0] + Y * back[1])
                across = np.minimum(np.abs(Y * back[0] - X * back[1]), arm.road.half)
                flat = arm.road.level(arm.s + arm.way * ahead) - 0.02 * (np.hypot(across, 0.4) - 0.4)
                mouth = max((np.asarray(p) - (x, y)) @ back for p in junction.ring)
                bed = lerp(flat, bed, smoothstep(mouth - 5, mouth - 1, ahead))
            minor = max(junction.roads, key=lambda r: r.kind.rank)
            curbed = any(r.curbed for r in junction.roads)
            upper, lower = self._slopes(
                e, bed, None, ways[view], shoulder=minor.kind.shoulder, ditch=0.6 * minor.kind.ditch, curbed=curbed, foot=False
            )
            near = (e < REACH - 1) & (share > 0)
            keep, z = np.maximum(beside[view], e < 0.3) * (1 - smoothstep(REACH - 6, REACH - 1, e)), z0[view]
            low[view] = np.maximum(low[view], np.where(near, np.where(lower > z, z + keep * (np.maximum(lower, z) - z), lower), -np.inf))
            high[view] = np.minimum(high[view], np.where(near, np.where(upper < z, z + keep * (np.minimum(upper, z) - z), upper), np.inf))
            on = 3 * np.clip((0.02 - e) / 1.5, 0, 1) * (share > 0)
            design[view] += on * bed
            weight[view] += on
            self.edge[view] = np.minimum(self.edge[view], e)
        # Where one road's bank meets another road's ditch the fill goes through.
        z = np.maximum(np.minimum(z0, high), low)
        moved = z - z0
        # Weather rounds the lip of a cut and the toe of a fill, and runs down the face in small gullies.
        sigma = (0.3 / t.dy, 0.3 / t.dx)
        # Smooth only the cut and fill on a survey, preserving measured relief outside the works.
        soft = z0 + ndimage.gaussian_filter(moved, sigma) if t.archetype == "survey" else ndimage.gaussian_filter(z, sigma)
        steep = smoothstep(0.25, 1.1, np.abs(moved))
        rough = fractal_noise(site.rng("cut face"), t.X, t.Y, 1.7, 3, 0.6)
        sharp = ndimage.binary_dilation(built, iterations=max(1, round(0.5 / t.dx)))
        z = np.where(sharp, z, soft + 0.03 * steep * rough.clip(-2, 2) * smoothstep(0.3, 1.2, self.edge))
        carriage = weight > 0
        z = np.where(carriage, design / np.maximum(weight, 1e-9), z)
        x0, y0, x1, y1 = t.bounds
        inner = np.minimum(np.minimum(t.X - x0, x1 - t.X), np.minimum(t.Y - y0, y1 - t.Y))
        self.inland = smoothstep(0, 4.5, inner)  # the land beyond the tile was not dug
        self.moved = self.inland * (z - z0)
        t.dem = z0 + self.moved
        self.out.cut_m, self.out.fill_m = float(max(0, -self.moved.min())), float(max(0, self.moved.max()))

    @staticmethod
    def _window(values, have, want, fill):
        """Values known on one window of the grid, read on another."""
        out = np.full(tuple(w.stop - w.start for w in want), fill)
        lo = [max(h.start, w.start) for h, w in zip(have, want)]
        hi = [min(h.stop, w.stop) for h, w in zip(have, want)]
        if lo[0] < hi[0] and lo[1] < hi[1]:
            into = tuple(slice(a - w.start, b - w.start) for a, b, w in zip(lo, hi, want))
            out[into] = values[tuple(slice(a - h.start, b - h.start) for a, b, h in zip(lo, hi, have))]
        return out

    def _make_way(self, sec: _Section, c: Crossing, keep, on, built):
        """Let the water through where a road crosses it."""
        road = sec.road
        offset = sec.side * sec.d
        close = (sec.s > c.s0 - 3) & (sec.s < c.s1 + 3)
        if c.kind == "bridge":
            # The ground goes a step past the end of the deck, so that a walk laid up to there does not dip with the grid.
            within = (sec.s > c.s0 + 0.4) & (sec.s < c.s1 - 0.4)
            keep, on = np.where(within, 0, keep), np.where(within, 0, on)
            built[sec.view] |= close & (sec.e < 6)
        elif c.kind == "culvert":
            wall = road.half + road.kind.shoulder + 0.15
            over = (np.abs(offset) <= wall) & (sec.s > c.s0 - 8) & (sec.s < c.s1 + 8)
            past = np.abs(offset) - wall
            room = 0.5 * (c.s1 - c.s0)
            drift = np.abs(sec.s - c.center - c.skew * offset) - room - 0.5 * np.maximum(0, past)
            keep = np.where(over, 1, np.where((past > 0) & (past < 5) & close, np.minimum(np.maximum(keep, smoothstep(-0.1, 0.35, drift)), 1), keep))
            keep = np.where((past > 0) & (drift < -0.05), 0, keep)
            # The channel meets the wall square on its opening.
            z = self.natural[sec.view]
            bed = c.bed_m + 0.25 * smoothstep(-0.5, 0, drift)
            ahead = (past > 0) & (past < 3.2) & (drift < 0)
            self.natural[sec.view] = np.where(ahead, np.minimum(z, lerp(bed, z, smoothstep(1.2, 3.2, past))), z)
            built[sec.view] |= close & (sec.e < road.kind.shoulder + 6)
        else:
            keep = np.where(close & (sec.e < 2.5), 1, keep)
        return keep, on

    # Traffic -----------------------------------------------------------------------------

    def _drive(self):
        """Ruts, potholes and spoil in the surface, and the wear that traffic leaves around them."""
        site, t = self.site, self.terrain
        if site.moisture is None:
            site.moisture = np.zeros(t.dem.shape)
        relief = np.zeros(t.dem.shape)
        clear = np.ones(t.dem.shape)  # of paving, and of junctions, where every wheel takes its own way
        for junction in self.shapes:
            sealed = junction.roads[0].surface == "draped"
            clear[junction.view] = np.minimum(clear[junction.view], smoothstep(0.2, 3, junction.e) if sealed else smoothstep(-1.5, 0, junction.e))
        for sec in self.sections:
            if sec.road.surface == "ground":
                aside = smoothstep(-0.1, 0.8, self.wheeled[sec.view]) if sec.road.on_foot else 1
                relief[sec.view] += self._ruts(sec, clear[sec.view] * aside)
            self._soil(sec)
        for junction in self.shapes:
            self._turn(junction, relief)
        t.dem += self.inland * relief

    def _ruts(self, sec: _Section, clear) -> np.ndarray:
        road, site = sec.road, self.site
        if road.on_foot or road.width < 2.3:
            return -0.03 * np.exp(-((sec.d / max(0.3, 0.6 * road.half)) ** 2)) * clear * (sec.e < 0)
        t = self.terrain
        rng = site.rng("ruts", *road.points[0], *road.points[-1])
        s = road.stations
        p, heading = road.at(s), road.heading(s)
        step = s[1] - s[0]
        slope = np.abs(np.gradient(road.grade, step))
        bend = np.abs(np.gradient(np.unwrap(np.arctan2(heading[:, 1], heading[:, 0])), step))
        wet = t.sample(t.wetness, p[:, 0], p[:, 1])
        stop = np.zeros(len(s))  # wheels brake and spin before a junction or a gate
        for at, node in road.nodes:
            if not node.smooth:
                stop = np.maximum(stop, 1 - smoothstep(4, 14, np.abs(s - at)))
        soft = 1.0 if road.material == "sierra_soil" else 0.72
        wander = fractal_noise(rng, s, np.zeros_like(s), 6.5, 3, 0.55)
        depth = 0.034 + 0.022 * smoothstep(0.05, 0.14, slope) + 0.020 * smoothstep(0.35, 0.8, wet) + 0.014 * smoothstep(0.02, 0.1, bend) + 0.012 * stop
        depth = np.clip(soft * depth * (1 + 0.38 * wander), 0.02, 0.09)
        firm = np.ones(len(s))  # no wheel sinks into a deck or an apron
        for c in road.crossings:
            margin = np.maximum(c.s0 - s, s - c.s1)
            firm *= smoothstep(0.4, 3.0, margin) if c.kind != "culvert" else 0.35 + 0.65 * smoothstep(0, 2.5, margin)
        depth = np.interp(sec.s, s, depth * firm)
        sway = np.interp(sec.s, s, 0.09 * fractal_noise(rng, s, np.zeros_like(s), 11.0, 2, 0.5))
        offset = sec.side * sec.d - sway
        lanes = (0.0,) if road.width < 5.2 else (-road.width / 4, road.width / 4)
        relief = np.zeros(sec.e.shape)
        for lane in lanes:
            for wheel in (-GAUGE / 2, GAUGE / 2):
                off = offset - lane - wheel
                relief -= depth * np.exp(-((off / 0.21) ** 2))
                relief += 0.22 * depth * np.exp(-(((np.abs(off) - 0.42) / 0.15) ** 2))
            relief += 0.024 * np.exp(-(((offset - lane) / 0.3) ** 2)) * np.interp(sec.s, s, firm)
        # A blade leaves a low ridge along the edge, which holds water on the road here and there.
        relief += np.interp(sec.s, s, firm * (0.022 + 0.014 * wander)) * np.exp(-(((sec.e + 0.12) / 0.17) ** 2))
        for _ in range(rng.poisson(road.length / 11)):
            at = float(rng.uniform(2, max(2.1, road.length - 2)))
            lane, wheel = lanes[rng.integers(len(lanes))], float(rng.choice([-1, 1])) * GAUGE / 2
            radius, deep = float(rng.uniform(0.28, 0.6)), float(rng.uniform(0.025, 0.065))
            r = np.hypot(sec.s - at, offset - lane - wheel - rng.normal(0, 0.12)) / radius
            relief -= deep * float(np.interp(at, s, firm)) * (1 - smoothstep(0.35, 1.0, r))
        relief *= clear * (1 - smoothstep(-0.02, 0.1, sec.e))
        # Spoil that the blade pushed over the edge of a fill
        fill = smoothstep(0.2, 0.7, self.moved[sec.view])
        heap = smoothstep(0.25, 0.9, site.broad[sec.view] + 0.35 * site.fine[sec.view])
        return relief + 0.17 * fill * heap * np.exp(-(((sec.e - road.kind.shoulder) / 0.33) ** 2)) * clear

    def _soil(self, sec: _Section):
        """Wear, spread stone and moisture on and beside a road."""
        site, road, view = self.site, sec.road, sec.view
        fine, broad = site.fine[view], site.broad[view]
        on, offset = sec.e < 0, np.abs(sec.d)
        stray = 0.5 if road.on_foot else 1.6
        frayed = np.where(on, sec.e, np.maximum(0, sec.e + 0.3 * stray * fine))
        beside = 1 - smoothstep(0, stray, frayed)
        if road.surface == "ground" and not road.on_foot and road.width >= 2.3:
            busy = {"track": 0.55, "driveway": 0.7}.get(road.name, 0.86)
            lanes = (0.0,) if road.width < 5.2 else (road.width / 4,)
            rut = sum(np.exp(-(((offset - abs(lane + w)) / 0.42) ** 2)) for lane in lanes for w in (-GAUGE / 2, GAUGE / 2)).clip(0, 1)
            spine = np.exp(-((offset / 0.36) ** 2)) if len(lanes) == 1 else 0
            wear = np.clip(busy + (1 - busy) * rut - (0.95 - busy) * spine + 0.06 * fine, 0.1, 1)
            wear = np.where(on, wear, 0.85 * busy * beside)
        else:
            wear = np.where(on, 0.92, (0.35 if road.curbed else 0.8) * beside)
        site._raise("wear", wear, view)
        if "gravel" in road.material:
            stones = np.where(on, 0.95 - 0.1 * np.abs(fine), 0.75 * (1 - smoothstep(0, 1.4, frayed)) * np.clip(0.8 + 0.25 * broad, 0.3, 1))
        elif road.paved and not road.curbed and not road.on_foot:
            stones = 0.7 * (1 - smoothstep(0.3, 1.1, frayed))
        else:
            stones = np.where(on, np.clip(0.12 + 0.1 * broad, 0, 0.3), 0.1 * beside)
        site._raise("gravel", stones, view)
        if road.on_foot:
            return
        # Earth that was cut or tipped stays bare for years. Ditches stay damp and green.
        moved = np.abs(self.moved[view])
        site._raise("wear", 0.72 * smoothstep(0.35, 1.2, moved) * np.clip(0.75 + 0.3 * broad, 0.25, 1) * (sec.e > 0.3) * (sec.e < REACH), view)
        if not road.curbed:
            x = sec.e - road.kind.shoulder - 2 * road.kind.ditch - 0.14
            dug = self.moved[view] < -0.5 * road.kind.ditch
            damp = np.exp(-((x / 0.4) ** 2)) * dug * (0.45 + 0.5 * self.terrain.wetness[view])
            site._raise("moisture", np.clip(damp, 0, 1), view)
        for c in road.crossings:
            if c.kind == "ford":  # wheels carry the stream up both banks
                wet = 1 - smoothstep(0, 5, np.maximum(c.s0 - sec.s, sec.s - c.s1))
                site._raise("moisture", 0.85 * wet * (sec.e < 0.2), view)

    def _turn(self, junction: _Shape, relief):
        """Arcs that wheels wear from one arm to the next, or around a turning head."""
        site, t, view = self.site, self.terrain, junction.view
        if any(road.surface != "ground" for road in junction.roads):
            return
        fine = site.fine[view]
        inside = 1 - smoothstep(-0.2, 0.8, junction.e + 0.25 * fine)
        site._raise("wear", 0.82 * inside, view)
        stone = 0.9 if all("gravel" in r.material for r in junction.roads) else 0.35 if any("gravel" in r.material for r in junction.roads) else 0.12
        site._raise("gravel", stone * inside, view)
        curves = []
        if len(junction.arms) == 1:
            inner = junction.polygon.buffer(-max(1.0, 0.8 * junction.arms[0].road.half))
            if not inner.is_empty:
                parts = list(inner.geoms) if hasattr(inner, "geoms") else [inner]
                largest = max(parts, key=lambda g: g.area)
                if hasattr(largest, "exterior"):
                    curves.append(np.asarray(largest.exterior.coords))
        for node in junction.nodes:
            center, arms = np.asarray(node.xy), node.drivable
            for i, a in enumerate(arms):
                for b in arms[i + 1 :]:
                    u = np.linspace(0, 1, 24)[:, None]
                    reach = [min(8.0, 0.48 * arm.room) for arm in (a, b)]
                    curves.append((1 - u) ** 2 * a.at(reach[0]) + 2 * u * (1 - u) * center + u**2 * b.at(reach[1]))
        # The arcs overlap where traffic meets, and there the ground is churned and no deeper.
        worn = np.zeros(junction.e.shape)
        for curve in curves:
            d, _, _ = polyline_nearest(curve, t.X[view], t.Y[view])
            worn = np.maximum(worn, np.exp(-(((d - GAUGE / 2) / 0.24) ** 2)))
        within = 1 - smoothstep(-0.9, -0.1, junction.e)
        relief[view] -= 0.032 * worn * within
        site._raise("wear", worn * within, view)

    # Puddles ------------------------------------------------------------------------------

    def _stand_water(self):
        """Water that cannot leave the surface of a dirt or gravel road."""
        t, site = self.terrain, self.site
        level, owner = np.full(t.dem.shape, np.nan), np.zeros(t.dem.shape, int)
        for sec in self.sections:
            road = sec.road
            if road.surface != "ground" or road.on_foot:
                continue
            on = sec.e < 0.05
            for c in road.crossings:
                on &= (sec.s < c.s0 - 2) | (sec.s > c.s1 + 2)
            owner[sec.view] = np.where(on, road.id, owner[sec.view])
        full = _filled(t.dem, owner > 0)
        depth = full - t.dem
        basins, count = ndimage.label(depth > 0.012)
        for k, view in enumerate(ndimage.find_objects(basins, count), 1):
            here = basins[view] == k
            z = t.dem[view]
            j, i = np.unravel_index(np.where(here, depth[view], -1).argmax(), here.shape)
            y, x = view[0].start + j, view[1].start + i
            # Rain fills a hollow part of the way. A puddle deeper than a hand would find another way out.
            soak = float(np.clip(self.rain * (0.55 + 0.9 * t.wetness[y, x]), 0, 1))
            top = z[j, i] + soak * min(depth[y, x], 0.1)
            here &= z < top - 0.002
            area = float(here.sum() * t.dx * t.dy)
            if top - z[j, i] < 0.014 or area < 0.3:
                continue
            level[view] = np.where(here, top, level[view])
            self.out.puddles.append(Puddle(float(t.x[x]), float(t.y[y]), float(top), float(top - z[j, i]), area, int(owner[y, x])))
        wet = np.isfinite(level)
        if not wet.any():
            return
        away = ndimage.distance_transform_edt(~wet, sampling=(t.dy, t.dx))
        site._raise("moisture", 1 - smoothstep(0, 0.9, away + 0.15 * site.fine))
        self._pour(level)

    def _pour(self, level):
        """Add the puddles to the water of the site as one body."""
        site, t = self.site, self.terrain
        # Water reaches one cell under its rim, so that the shoreline is where the surface meets the ground.
        near = ndimage.distance_transform_edt(np.isnan(level), sampling=(t.dy, t.dx), return_indices=True)
        full = np.where(near[0] < 1.5 * max(t.dx, t.dy), level[tuple(near[1])], np.nan)
        if site.hydro is None:
            none = np.full(t.dem.shape, np.nan, "<f4")
            surface, body, bodies, rest = none, np.zeros(t.dem.shape, np.uint8), [], {}
        else:
            h = site.hydro
            surface, body, bodies = h.surface.copy(), h.body.copy(), list(h.bodies)
            rest = {"flow": h.flow, "foam": h.foam}
        if surface.shape != level.shape:
            rows, cols = (np.round(np.linspace(0, n - 1, m)).astype(int) for n, m in zip(level.shape, surface.shape))
            full = full[np.ix_(rows, cols)]
        code = next(k for k in range(1, 256) if k not in {b.code for b in bodies})
        free = np.isfinite(full) & np.isnan(surface)
        if not free.any():
            return
        surface[free], body[free] = full[free], code
        bodies.append(HydroBody(site.issue_id(), code, "puddle", 0.7))
        site.hydro = HydroContract(surface.astype("<f4"), body, bodies, **rest)

    # Records ------------------------------------------------------------------------------

    def _record(self):
        site = self.site
        site.road_distance = np.minimum(site.road_distance, self.edge)
        for sec in self.sections:
            road = sec.road
            site.cleared[sec.view] |= sec.e < (0.3 if road.on_foot else 0.5 if road.curbed else road.kind.shoulder + 0.4)
            for (ax, ay), (bx, by) in zip(road.points[:-1], road.points[1:]):
                run = math.hypot(bx - ax, by - ay)
                if run > 1e-6:
                    c, s = (bx - ax) / run, (by - ay) / run
                    site.solids.add(Box((ax + bx) / 2, (ay + by) / 2, run / 2 + road.width / 4, road.half, c, s), 0.35)
            site.roads.append(self._contract(road))
            self.out.roads.append(site.roads[-1])
        for junction in self.shapes:
            site.cleared[junction.view] |= junction.e < 0.5
            x0, y0, x1, y1 = junction.polygon.bounds
            cell = 1.2
            xs, ys = np.meshgrid(np.arange(x0 + cell / 2, x1, cell), np.arange(y0 + cell / 2, y1, cell))
            for x, y in zip(xs.ravel(), ys.ravel()):
                if shapely.contains_xy(junction.polygon, x, y):
                    site.solids.add(Box(float(x), float(y), cell / 2, cell / 2), 0.35)
            x, y = np.mean([node.xy for node in junction.nodes], axis=0)
            contract = JunctionContract(round(float(x), 3), round(float(y), 3), [r.id for r in junction.roads], [list(p) for p in junction.ring])
            site.junctions.append(contract)
            self.out.junctions.append(contract)

    def _contract(self, road: _Road) -> dict:
        given = road.extras
        out = {
            "instance_id": road.id, "width_m": road.width, "material": road.material, "road_class": road.name,
            "points_xy": [list(p) for p in road.points], "surface": road.surface,
        }  # fmt: skip
        if road.crossings:
            out["spans"] = [{"s0": c.s0, "s1": c.s1, "kind": c.kind} for c in sorted(road.crossings, key=lambda c: c.s0)]
        if road.surface == "draped":
            out["curb"] = "yes" if road.curbed else "no"
            if road.kind.rank <= 2 and road.width >= 7:
                out["has_centerline"] = given["has_centerline"] is not False
            if road.curbed:
                out["sidewalk"] = given["sidewalk"] or "both"
                aprons = [[list(p) for p in line] for line in given["aprons"]]
                aprons += [apron for point in given["drives"] or () if (apron := self._apron(road, point))]
                if aprons:
                    out["aprons"] = aprons
                if boxes := self._footways(road):
                    out["crossings"] = boxes
        for key in ("road_tint", "road_nir_scale", "walk_ranges"):
            if given[key]:
                out[key] = given[key]
        return out

    def _apron(self, road: _Road, point) -> list | None:
        """The crossing of the walk that leads from the gutter toward a drive."""
        d, s, side = (float(v) for v in polyline_nearest(road.points, *point))
        gutter = road.at(s) + side * _left(road.heading(s)) * road.half
        if d < road.half + 3.0 or not 3 < s < road.length - 3 or any(j.polygon.distance(shapely.Point(gutter)) < 4 for j in self.shapes):
            return None
        way = side * _left(road.heading(s))
        start = gutter + way * min(5.5, d - road.half)
        return [[round(float(c), 3) for c in start], [round(float(c), 3) for c in gutter]]

    def _footways(self, road: _Road) -> list:
        """Where a path crosses the curb: the side, and a box around the opening."""
        out = []
        for s, node in road.nodes:
            for arm in node.arms:
                if not arm.road.on_foot:
                    continue
                across = _left(road.heading(s))
                side = 1 if arm.heading(0.5) @ across > 0 else -1
                x, y = (round(float(c), 3) for c in road.at(s) + side * across * (road.half + 0.7))
                if [side, x, y, x, y] not in out:
                    out.append([side, x, y, x, y])
        return out


@dataclass
class _Section:
    """The grid around a road in the road's own terms. ``e`` is the distance past its edge, negative on it."""

    road: _Road
    view: tuple[slice, slice]
    d: np.ndarray
    s: np.ndarray
    side: np.ndarray
    e: np.ndarray
    bed: np.ndarray
    past: np.ndarray  # metres beyond the end of the road


@dataclass
class _Shape:
    """The outline of a junction or a turning head, counterclockwise."""

    nodes: list[_Node]
    arms: list[_Arm]
    ring: list[Point]
    polygon: shapely.Polygon
    roads: list[_Road]  # the one that paves it first
    view: tuple[slice, slice] | None = None
    e: np.ndarray | None = None


__all__ = ["CLASSES", "Crossing", "Earthwork", "Puddle", "RoadClass", "exit_line"]
