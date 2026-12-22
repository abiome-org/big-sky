"""Street networks that grow the way a place did, and the blocks they enclose.

``Streets.grow`` lays one stroke after another in the order a settlement would have needed them. Density is a date in
that history: a lighter settlement is the same one, stopped earlier. No street is ever removed to make a place sparser.

Every stroke is planarized as it is laid, so streets meet only in shared nodes and an edge never crosses another.
Blocks are the faces of that graph, cut back to the edge of each street and clipped to dry ground that can be built on.
Lengths are metres. Angles are radians from +X toward +Y.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Iterable
from dataclasses import dataclass, field, replace

import numpy as np
import shapely
from rasterio import features
from rasterio.transform import Affine
from scipy import ndimage, sparse
from scipy.sparse.csgraph import dijkstra
from shapely.geometry import LineString, MultiPolygon, Polygon
from shapely.geometry import Point as Dot
from shapely.ops import polygonize, substring

from .geometry import (
    Point,
    lerp,
    resample,
    resolve_density,
    rotate,
    smooth_line,
    smoothstep,
)

MODES = ("organic_informal", "planned_camp", "ribbon_village", "town_grid", "industrial_yard")
ARTERIAL, COLLECTOR, LOCAL, FOOT = range(4)
GRADES = (0.12, 0.16, 0.22, 0.60)  # steepest rise per metre of each tier, once earthworks have smoothed it
SNAP = 0.75  # strokes that end this close to a node or street end on it
BANK = 2.0  # dry ground kept between water and any plot


# Structures --------------------------------------------------------------------


@dataclass
class StreetNode:
    """Where streets meet or end. ``kind`` is junction, exit, turning_head, plaza or dead_end_foot.

    ``radius_m`` is the room at a blind end, to turn a cart or to share as a court.
    """

    id: int
    xy: Point
    kind: str = "junction"
    radius_m: float = 0.0


@dataclass(frozen=True)
class Style:
    """What a street is made of. ``verge_m`` is the ground each side that belongs to the street."""

    road_class: str
    width_m: float
    material: str
    tier: int
    verge_m: float = 0.0
    surface: str = "ground"
    sidewalk: str = "none"
    curb: str = "no"
    has_centerline: bool = False


@dataclass
class StreetEdge:
    """A street between two nodes. ``points`` run from ``u`` to ``v`` and hold both ends exactly.

    ``tier`` is 0 for the main street, 1 for collectors, 2 for lanes and alleys and 3 for passages on foot.
    ``born`` is when it was laid, from 0 to 1 over the full history. ``near_m`` is how far ``u`` and ``v`` lie from
    the centre along the streets. ``crossings`` are chainages where the street spans water, square to the channel.
    """

    id: int
    u: int
    v: int
    points: list[Point]
    road_class: str
    width_m: float
    material: str
    surface: str = "ground"
    sidewalk: str = "none"
    curb: str = "no"
    has_centerline: bool = False
    tier: int = LOCAL
    verge_m: float = 0.0
    born: float = 0.0
    near_m: tuple[float, float] = (0.0, 0.0)
    crossings: list[tuple[float, float]] = field(default_factory=list)

    @property
    def line(self) -> LineString:
        return LineString(self.points)

    @property
    def length_m(self) -> float:
        return self.line.length

    @property
    def half_row_m(self) -> float:
        """From the middle of the street to the first plot."""
        return self.width_m / 2 + self.verge_m

    def distance_from_center(self, chainage: float) -> float:
        return min(self.near_m[0] + chainage, self.near_m[1] + self.length_m - chainage)


@dataclass
class Frontage:
    """A run of a block's boundary along one street, with the block on its left.

    Along a square, a court or a track, ``road_class`` says so and ``edge`` is the street that it opens on. ``near_m``
    holds the distances of both ends from the centre along the streets.
    """

    points: list[Point]
    edge: int
    road_class: str
    tier: int
    width_m: float
    near_m: tuple[float, float]
    born: float = 0.0

    @property
    def length_m(self) -> float:
        return LineString(self.points).length


@dataclass
class Block:
    """Ground enclosed by streets, or the strip of plots outside the outermost ones (``is_fringe``)."""

    id: int
    polygon: Polygon
    edges: list[int]
    frontages: list[Frontage]
    is_plaza: bool = False
    is_core: bool = False
    is_fringe: bool = False
    zone: str = "mixed"  # mixed, commercial, residential, civic, shelter, hub, wash, stores, apron, works or farmland


@dataclass
class StreetGraph:
    nodes: list[StreetNode]
    edges: list[StreetEdge]
    blocks: list[Block]
    exits: list[int]
    center: Point
    main_axis: float
    mode: str
    clock: float  # how far the history has run, 0 to 1
    reach_m: float  # how far along the streets the settlement extends from its centre
    population: int  # plots the streets were laid out for
    rails: list[list[Point]] = field(default_factory=list)  # railway centrelines, which are not streets

    def edge(self, edge_id: int) -> StreetEdge:
        return self.edges[edge_id]

    def node(self, node_id: int) -> StreetNode:
        return self.nodes[node_id]

    def corridor(self, tiers: Iterable[int] = range(4)):
        """The ground that belongs to the streets."""
        wanted = set(tiers)
        return _corridor([e for e in self.edges if e.tier in wanted], self.nodes)


@dataclass(frozen=True)
class StreetPlan:
    """What to grow. ``density`` sets how far the history runs and ``population`` or ``age`` override it.

    ``population`` counts plots. ``extent`` is the furthest the settlement may reach from its centre at full density.
    """

    mode: str = "organic_informal"
    density: float | str = "medium"
    population: int | None = None
    age: float | None = None
    extent: float | None = None
    center: Point | None = None
    heading: float | None = None
    paved: bool | None = None  # None leaves it to the mode

    def __post_init__(self):
        if self.mode not in MODES:
            raise ValueError(f"Unknown growth mode {self.mode}; choose from {', '.join(MODES)}")
        if self.age is not None and not 0 <= self.age <= 1:
            raise ValueError("The age must lie between 0 and 1")
        if self.population is not None and self.population < 1:
            raise ValueError("The population must be at least 1")
        if self.extent is not None and not self.extent > 0:
            raise ValueError("The extent must be positive")
        resolve_density(self.density)


# Ground ------------------------------------------------------------------------


def _unit(x: float, y: float) -> Point:
    n = math.hypot(x, y) or 1.0
    return x / n, y / n


def _turn(a: float, b: float) -> float:
    """The signed angle from direction b to direction a."""
    return (a - b + math.pi) % (2 * math.pi) - math.pi


def _polygons(shape) -> list[Polygon]:
    return [p for p in shapely.get_parts(shapely.make_valid(shape), return_index=False) if p.geom_type == "Polygon"] if not shape.is_empty else []


class _Land:
    """The terrain as a road builder reads it: contours, grades, water, and the cheapest way out."""

    def __init__(self, site, max_slope: float):
        self.site, self.t = site, site.terrain
        t = self.t
        self.span = min(t.size)
        spacing = (t.dx + t.dy) / 2
        self.broad = ndimage.gaussian_filter(t.dem, 7.0 / spacing, mode="nearest")
        south, east = np.gradient(self.broad, t.dy, t.dx)
        self.east, self.north = east, -south
        self.bounds = shapely.box(*t.bounds)
        slope = ndimage.gaussian_filter(t.slope, 2.0 / spacing, mode="nearest")
        fit = np.minimum(t.water_distance - BANK, (max_slope - slope) * 0.4)
        self.buildable = self._outline(fit)

    def _outline(self, fit: np.ndarray):
        """The ground where ``fit`` is positive, with specks and pinholes left out."""
        t = self.t
        stride = max(1, round(1.0 / t.dx))
        mask = (fit[::stride, ::stride] > 0).astype(np.uint8)
        dx, dy = t.dx * stride, t.dy * stride
        to_world = Affine(dx, 0, t.bounds[0] - dx / 2, 0, -dy, t.bounds[3] + dy / 2)
        parts = [shapely.geometry.shape(g) for g, v in features.shapes(mask, mask > 0, transform=to_world) if v]
        ground = shapely.union_all(parts).buffer(1.6).buffer(-3.2).buffer(1.6).simplify(0.4)
        ground = MultiPolygon([Polygon(p.exterior, [h for h in p.interiors if Polygon(h).area > 60]) for p in _polygons(ground) if p.area > 120])
        return ground.intersection(self.bounds.buffer(-1.0))

    def read(self, grid: np.ndarray, x: float, y: float) -> float:
        """``Terrain.sample`` for one point, which a lane asks for at every step."""
        t = self.t
        rows, cols = grid.shape
        r = min(max((t.bounds[3] - y) / t.dy, 0.0), rows - 1.0)
        c = min(max((x - t.bounds[0]) / t.dx, 0.0), cols - 1.0)
        i, j = min(int(r), rows - 2), min(int(c), cols - 2)
        f, g = r - i, c - j
        return float((grid[i, j] * (1 - g) + grid[i, j + 1] * g) * (1 - f) + (grid[i + 1, j] * (1 - g) + grid[i + 1, j + 1] * g) * f)

    def gradient(self, x: float, y: float) -> Point:
        return self.read(self.east, x, y), self.read(self.north, x, y)

    def wet(self, line, margin: float) -> bool:
        p = resample(line, 1.0)
        return bool(self.t.sample(self.t.water_distance, p[:, 0], p[:, 1]).min() < margin)

    def grade(self, line, spans: Iterable[tuple[Point, Point]] = ()) -> float:
        """The steepest metre of a line after cut and fill have smoothed its profile. Decks carry it level over ``spans``."""
        p = resample(line, 1.0)
        z = self.t.elevation(p[:, 0], p[:, 1])
        for pair in spans:
            a, b = sorted(int(np.hypot(*(p - q).T).argmin()) for q in pair)
            z[a : b + 1] = np.linspace(z[a], z[b], b - a + 1)
        z = ndimage.gaussian_filter1d(z, 4, mode="nearest")
        return float(np.abs(np.diff(z)).max()) if len(z) > 1 else 0.0

    def seat(self, reach: float) -> Point:
        """The gentlest dry ground near the middle of the tile."""
        t = self.t
        # A coarse grid is enough to choose a place, and a wide blur of the full one takes a second.
        k = max(1, round(2.0 / t.dx))
        X, Y, water = t.X[::k, ::k], t.Y[::k, ::k], t.water_distance[::k, ::k]
        slope = ndimage.gaussian_filter(t.slope[::k, ::k], (0.4 * reach / t.dy / k, 0.4 * reach / t.dx / k), mode="nearest")
        off = np.hypot(X - t.center[0], Y - t.center[1]) / self.span
        edge = np.minimum.reduce([X - t.bounds[0], t.bounds[2] - X, Y - t.bounds[1], t.bounds[3] - Y])
        cost = slope + 26 * off**2 + 14 * smoothstep(0.7 * reach, 0.15 * reach, water) + 8 * smoothstep(reach, 0.6 * reach, edge)
        cost += 100 * (water < 8)
        j, i = np.unravel_index(np.argmin(cost), cost.shape)
        return float(X[j, i]), float(Y[j, i])

    def axis(self, x: float, y: float, reach: float, fallback: float) -> float:
        """The direction of the contour through a point, read over ``reach`` metres."""
        t = self.t
        view = t.window(x, y, reach)
        gx, gy = self.east[view].mean(), self.north[view].mean()
        if math.hypot(gx, gy) < 0.012:
            return fallback
        return (math.atan2(gy, gx) + math.pi) % math.pi - math.pi / 2


class _Router:
    """Cheapest roads from one place to everywhere else. Water is only ever crossed square to its channel."""

    def __init__(self, land: _Land, start: Point, limit: float, keep_off=None):
        t = land.t
        self.land = land
        cell = max(3.0, land.span / 100)
        cols, rows = round(t.size[0] / cell) + 1, round(t.size[1] / cell) + 1
        self.xs, self.ys = np.linspace(t.bounds[0], t.bounds[2], cols), np.linspace(t.bounds[1], t.bounds[3], rows)
        X, Y = np.meshgrid(self.xs, self.ys)
        self.X, self.Y = X.ravel(), Y.ravel()
        z = t.sample(land.broad, X, Y)
        wet = t.sample(t.water_distance, X, Y)
        self.rim = np.minimum.reduce([X - t.bounds[0], t.bounds[2] - X, Y - t.bounds[1], t.bounds[3] - Y])
        # A road that runs along the border of the tile looks like a second road doubling back.
        cost = 1 + 4 * smoothstep(0.1 * land.span, 0, self.rim) + 2 * smoothstep(8, 3, wet) + 3 * smoothstep(12, 28, t.sample(t.slope, X, Y))
        if keep_off is not None:
            cost += 60 * shapely.contains_xy(keep_off, X, Y)
        ids = np.arange(rows * cols).reshape(rows, cols)
        src, dst, weight = [], [], []
        for j, i in ((0, 1), (1, 0), (1, 1), (1, -1), (1, 2), (2, 1), (1, -2), (2, -1)):
            a = (slice(0, rows - j), slice(max(0, -i), cols - max(0, i)))
            b = (slice(j, rows), slice(max(0, i), cols - max(0, -i)))
            run = math.hypot(i * (self.xs[1] - self.xs[0]), j * (self.ys[1] - self.ys[0]))
            rise = np.abs(z[b] - z[a]) / run
            dry = np.minimum.reduce([t.sample(t.water_distance, lerp(X[a], X[b], f), lerp(Y[a], Y[b], f)) for f in (0, 0.25, 0.5, 0.75, 1)]) > 2.5
            along = run * (cost[a] + cost[b]) / 2 * (1 + 9 * rise + 90 * np.maximum(0, rise - 0.8 * limit))
            for bag, value in ((src, ids[a]), (dst, ids[b]), (weight, along)):
                bag.append(value[dry])
        self.bridges: dict[tuple[int, int], tuple[Point, Point]] = {}
        dry_nodes = np.flatnonzero(wet.ravel() > 2.5)
        for creek in t.waterways:
            path = resample(creek.points, 6.0)
            tangent = np.gradient(path, axis=0)
            for (x, y), (tx, ty) in list(zip(path, tangent))[1:-1]:
                nx, ny = _unit(-ty, tx)
                ends = []
                for hand in (1, -1):
                    out = np.arange(creek.width / 2, creek.width / 2 + 16, 0.5)
                    depth = t.sample(t.water_distance, x + hand * nx * out, y + hand * ny * out)
                    if clear := np.flatnonzero(depth > 3.0).tolist():
                        ends.append((x + hand * nx * out[clear[0]], y + hand * ny * out[clear[0]]))
                if len(ends) < 2 or not all(land.bounds.buffer(-10).contains(Dot(e)) for e in ends) or not len(dry_nodes):
                    continue
                near = [int(dry_nodes[np.hypot(self.X[dry_nodes] - ex, self.Y[dry_nodes] - ey).argmin()]) for ex, ey in ends]
                if near[0] != near[1]:
                    self.bridges[near[0], near[1]] = ends[0], ends[1]
                    src.append(np.array([near[0]]))
                    dst.append(np.array([near[1]]))
                    weight.append(np.array([45 + 4 * math.dist(*ends)]))
        self.graph = sparse.coo_matrix((np.concatenate(weight), (np.concatenate(src), np.concatenate(dst))), shape=(ids.size, ids.size)).tocsr()
        self.start = start
        at = np.hypot(self.X - start[0], self.Y - start[1]) + 1e3 * (wet.ravel() < 2.5)
        self.source = int(at.argmin())
        self.cost, self.back = dijkstra(self.graph, directed=False, indices=self.source, return_predecessors=True)

    def exit(self, heading: float, spread: float = 1.1, avoid: Iterable[Point] = ()) -> Point | None:
        """Where on the border of the tile a road that sets out toward ``heading`` leaves most easily."""
        half = 0.5 * self.land.span
        at_rim = np.flatnonzero((self.rim.ravel() < 1e-6) & np.isfinite(self.cost))
        # Corners would let a road leave through two borders at once.
        b = self.land.t.bounds
        from_corner = np.maximum(np.minimum(self.X - b[0], b[2] - self.X), np.minimum(self.Y - b[1], b[3] - self.Y))
        at_rim = at_rim[from_corner[at_rim] > 0.18 * half]
        for p in avoid:
            at_rim = at_rim[np.hypot(self.X[at_rim] - p[0], self.Y[at_rim] - p[1]) > 0.45 * half]
        if not len(at_rim):
            return None
        dx, dy = self.X[at_rim] - self.start[0], self.Y[at_rim] - self.start[1]
        off = np.abs((np.arctan2(dy, dx) - heading + np.pi) % (2 * np.pi) - np.pi)
        price = self.cost[at_rim] / half + 1.4 * off**2 + 50 * (off > spread)
        best = at_rim[price.argmin()]
        return (float(self.X[best]), float(self.Y[best])) if price.min() < 50 else None

    def path(self, goal: Point, sigma: float = 1.5) -> tuple[list[Point], list[tuple[Point, Point]]]:
        """The road from the start to a goal, and the ends of every bridge on it."""
        k = int((np.hypot(self.X - goal[0], self.Y - goal[1]) + 1e6 * ~np.isfinite(self.cost)).argmin())
        chain = [k]
        while chain[-1] != self.source:
            chain.append(int(self.back[chain[-1]]))
        chain.reverse()
        runs, spans = [[self.start]], []
        for a, b in itertools.pairwise(chain):
            span = self.bridges.get((a, b)) or (self.bridges[b, a][::-1] if (b, a) in self.bridges else None)
            if span:
                runs[-1].append(span[0])
                runs.append([span[1]])
                spans.append(span)
            else:
                runs[-1].append((float(self.X[b]), float(self.Y[b])))
        if spans and spans[-1][1] == runs[-1][-1]:
            runs[-1].append(goal)
        else:
            runs[-1][-1] = goal
        line = []
        for run in runs:
            run = [run[0]] + [p for q, p in itertools.pairwise(run) if math.dist(p, q) > 0.5]
            line += smooth_line(run, 5.0, sigma) if len(run) > 1 else run
        return line, spans


# The planar network ------------------------------------------------------------


def _tangent(line, at: float) -> float:
    p = np.asarray(line, dtype=float)
    s = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(p, axis=0).T))])
    a, b = max(0.0, at - 1.0), min(s[-1], at + 1.0)
    return math.atan2(np.interp(b, s, p[:, 1]) - np.interp(a, s, p[:, 1]), np.interp(b, s, p[:, 0]) - np.interp(a, s, p[:, 0]))


class _Net:
    """Nodes and edges that stay planar while strokes are added."""

    def __init__(self):
        self.nodes: dict[int, StreetNode] = {}
        self.edges: dict[int, StreetEdge] = {}
        self.ends: dict[int, set[int]] = {}  # node → edges
        self.next_node = self.next_edge = 0
        self._samples = None

    # Building -----------------------------------------------------------------

    def _add_node(self, xy: Point) -> int:
        k = self.next_node
        self.next_node += 1
        self.nodes[k], self.ends[k] = StreetNode(k, (float(xy[0]), float(xy[1]))), set()
        return k

    def _add_edge(self, u: int, v: int, points, like: StreetEdge | Style, born: float, crossings=()) -> int | None:
        line = [self.nodes[u].xy, *(tuple(map(float, p)) for p in points[1:-1]), self.nodes[v].xy]
        line = [line[0]] + [p for q, p in itertools.pairwise(line) if math.dist(p, q) > 1e-6]
        if len(line) < 2 or LineString(line).length < 0.05:
            return None
        k = self.next_edge
        self.next_edge += 1
        style = {f: getattr(like, f) for f in Style.__dataclass_fields__}
        self.edges[k] = StreetEdge(k, u, v, line, born=born, crossings=list(crossings), **style)
        self.ends[u].add(k)
        self.ends[v].add(k)
        self._samples = None
        return k

    def _drop(self, k: int):
        e = self.edges.pop(k)
        self.ends[e.u].discard(k)
        self.ends[e.v].discard(k)
        self._samples = None

    def split(self, k: int, at: float) -> int:
        """Cut an edge at a chainage and return the node there. A bridge is never cut, so streets meet at its nearer end."""
        e = self.edges[k]
        for a, b in e.crossings:
            if a < at < b:
                at = a if at - a < b - at else b
        line, total = e.line, e.length_m
        if at < SNAP:
            return e.u
        if at > total - SNAP:
            return e.v
        p = line.interpolate(at)
        n = self._add_node((p.x, p.y))
        first, second = list(substring(line, 0, at).coords), list(substring(line, at, total).coords)
        inside = [c for c in e.crossings if c[1] <= at]
        beyond = [(a - at, b - at) for a, b in e.crossings if a >= at]
        self._drop(k)
        self._add_edge(e.u, n, first, e, e.born, inside)
        self._add_edge(n, e.v, second, e, e.born, beyond)
        return n

    def join(self, xy: Point, snap: float = SNAP) -> int:
        """The node at a point, made by splitting the street there if need be."""
        for n in self.nodes.values():
            if self.ends[n.id] and math.dist(n.xy, xy) <= snap:
                return n.id
        dot = Dot(xy)
        near = min(((e.line.distance(dot), k) for k, e in self.edges.items()), default=(math.inf, -1))
        if near[0] <= snap:
            return self.split(near[1], self.edges[near[1]].line.project(dot))
        return self._add_node(xy)

    def lay(self, points, style: Style, born: float, snap: float = SNAP, crossings: Iterable[tuple[Point, Point]] = ()) -> list[int]:
        """Add a stroke, joining it to every street it meets, and return its edges."""
        stroke = LineString(points)
        cuts = [(0.0, points[0]), (stroke.length, points[-1])]
        for e in list(self.edges.values()):
            meet = stroke.intersection(e.line)
            for part in shapely.get_parts(meet):
                if part.is_empty:
                    continue
                if part.geom_type != "Point":
                    part = part.interpolate(0.5, normalized=True)
                cuts.append((stroke.project(part), (part.x, part.y)))
        cuts.sort()
        stops: list[tuple[float, int]] = []
        for at, p in cuts:
            if stops and at - stops[-1][0] < snap and at < stroke.length - 1e-9:
                continue
            n = self.join(p, snap)
            if stops and stops[-1][1] == n:
                continue
            stops.append((at, n))
        spans = [tuple(sorted(stroke.project(Dot(p)) for p in pair)) for pair in crossings if all(stroke.distance(Dot(p)) < 0.5 for p in pair)]
        laid = []
        for (a, u), (b, v) in itertools.pairwise(stops):
            if any({u, v} == {self.edges[k].u, self.edges[k].v} and self.edges[k].line.hausdorff_distance(substring(stroke, a, b)) < 2 for k in self.ends[u]):
                continue
            k = self._add_edge(u, v, list(substring(stroke, a, b).coords), style, born, [(s0 - a, s1 - a) for s0, s1 in spans if a <= s0 and s1 <= b])
            if k is not None:
                laid.append(k)
        return laid

    # Reading ------------------------------------------------------------------

    def samples(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Points a metre apart along every street, their directions and their edges."""
        if self._samples is None:
            p, d, k = [], [], []
            for e in self.edges.values():
                q = resample(e.points, 1.0)
                g = np.gradient(q, axis=0)
                p.append(q)
                d.append(np.arctan2(g[:, 1], g[:, 0]))
                k.append(np.full(len(q), e.id))
            self._samples = np.concatenate(p), np.concatenate(d), np.concatenate(k)
        return self._samples

    def distances(self, sources: list[int]) -> dict[int, float]:
        """Metres along the streets from each node to the nearest source."""
        ids, graph = self._matrix()
        d = dijkstra(graph, directed=False, indices=[ids.index(s) for s in sources]).min(0)
        return {n: float(d[i]) for i, n in enumerate(ids)}

    def _matrix(self):
        ids = list(self.nodes)
        at = {n: i for i, n in enumerate(ids)}
        u = [at[e.u] for e in self.edges.values()]
        v = [at[e.v] for e in self.edges.values()]
        w = [e.length_m for e in self.edges.values()]
        # Parallel edges would add up in a sparse matrix, so the shorter one is kept.
        best: dict[tuple[int, int], float] = {}
        for a, b, d in zip(u, v, w):
            key = (min(a, b), max(a, b))
            best[key] = min(d, best.get(key, math.inf))
        rows, cols = zip(*best) if best else ((), ())
        return ids, sparse.coo_matrix((list(best.values()), (rows, cols)), shape=(len(ids), len(ids))).tocsr()

    def trim(self, least: float, keep: set[int]):
        """Take off the blind ends that stick out a few steps past a junction."""
        while True:
            short = [e.id for e in self.edges.values() if e.length_m < least and any(len(self.ends[n]) == 1 and n not in keep for n in (e.u, e.v))]
            if not short:
                break
            self._drop(short[0])
        self._sweep()

    def _sweep(self):
        for n in [n for n in self.nodes if not self.ends[n]]:
            del self.nodes[n], self.ends[n]

    def dissolve(self, radius):
        """Merge streets that only change direction at a node, and round the corner they make.

        ``radius`` gives the turning radius of an edge.
        """
        for n in list(self.nodes):
            pair = sorted(self.ends[n])
            if len(pair) != 2 or self.nodes[n].kind != "junction":
                continue
            a, b = (self.edges[k] for k in pair)
            if (a.tier, a.road_class, round(a.width_m, 3), a.material) != (b.tier, b.road_class, round(b.width_m, 3), b.material):
                continue
            p = a.points if a.v == n else a.points[::-1]
            q = b.points if b.u == n else b.points[::-1]
            u, v = (a.u if a.v == n else a.v), (b.v if b.u == n else b.u)
            if u == v or a.crossings or b.crossings:
                continue
            line = _round_corner(p, q, radius(a))
            for k in pair:
                self._drop(k)
            self._add_edge(u, v, line, a, min(a.born, b.born))
        self._sweep()


def _round_corner(p, q, radius: float) -> list[Point]:
    """Join two lines that meet end to start with an arc of about ``radius``."""
    turn = abs(_turn(_tangent(q, 0), _tangent(p, LineString(p).length)))
    a, b = LineString(p), LineString(q)
    if turn < 0.3:
        return [*p, *q[1:]]
    back = min(radius * math.tan(min(turn, 2.6) / 2), 0.45 * a.length, 0.45 * b.length)
    head, tail = list(substring(a, 0, a.length - back).coords), list(substring(b, back, b.length).coords)
    (x0, y0), (x1, y1), (x2, y2) = head[-1], p[-1], tail[0]
    # A quadratic between the tangent points stays inside the corner and leaves both lines without a kink.
    arc = [((1 - s) ** 2 * x0 + 2 * s * (1 - s) * x1 + s * s * x2, (1 - s) ** 2 * y0 + 2 * s * (1 - s) * y1 + s * s * y2) for s in np.linspace(0, 1, 10)[1:-1]]
    return [*head, *arc, *tail]


# Organic growth ------------------------------------------------------------------


@dataclass(frozen=True)
class _Habit:
    """How people of one kind of place lay out lanes. Pairs are ranges."""

    full: float  # plots per hectare within the extent once the place is full
    ground: tuple[float, float]  # square metres of settlement per plot, young and old
    frontage: float  # metres of street that one plot asks for
    gap: float  # least distance between branches on one side
    across: float  # least distance between lanes that climb the slope
    along: float  # least distance between lanes that follow the contour
    climb: tuple[float, float]  # length of a lane that climbs
    follow: tuple[float, float]  # length of a lane that follows the contour
    blind: float  # share of lanes that stay dead ends when they reach their length
    wander: float  # radians of drift
    depth: float  # depth of the plots, which sets how far the settlement spreads beyond its streets
    passages: float  # shortcuts on foot per plot
    square: tuple[float, float]  # sides of the market square
    main: tuple[float, float]  # width of the main street, young and old
    collector: tuple[float, float]
    lane: tuple[float, float]


HABITS = {
    "organic_informal": _Habit(
        150, (88, 62), 5.6, 8, 22.5, 20, (22, 60), (26, 74), 0.4, 0.30, 9.5, 0.055, (15, 12), (4.6, 6.0), (3.0, 3.9), (1.8, 2.8),
    ),
    "ribbon_village": _Habit(
        4.2, (2400, 1500), 24, 30, 58, 62, (55, 150), (60, 150), 0.7, 0.16, 34, 0.03, (26, 20), (5.6, 6.4), (3.4, 4.2), (2.4, 3.0),
    ),
}  # fmt: skip


PIERCED = 1.75  # plot depths from the street to the middle of a block that calls for an alley and not just a court


class _Growth:
    """Grows lanes from a through road, nearest the centre first."""

    def __init__(self, land: _Land, habit: _Habit, center: Point, axis: float, extent: float, rng):
        self.land, self.habit, self.center, self.axis, self.extent, self.rng = land, habit, center, axis, extent, rng
        self.net = _Net()
        self.tried: list[tuple[float, float, float]] = []
        self.square: Polygon | None = None
        self.phase = rng.uniform(0, 2 * math.pi, 4)

    def bearing(self, x: float, y: float, toward: float, tier: int, climbing: bool) -> float:
        """The way a lane heads at a point: along the contour or up the slope, no steeper than its class allows."""
        gx, gy = self.land.gradient(x, y)
        steep = math.hypot(gx, gy)
        # On level ground there is no contour to follow, and lanes keep to the direction of the main road.
        w = float(smoothstep(0.02, 0.09, steep))
        contour = math.atan2(gy, gx) - math.pi / 2
        c = lerp(math.cos(2 * self.axis), math.cos(2 * contour), w)
        s = lerp(math.sin(2 * self.axis), math.sin(2 * contour), w)
        level = 0.5 * math.atan2(s, c)
        p = self.phase
        drift = self.habit.wander * (math.sin(x / 17 + p[0]) * math.cos(y / 23 + p[1]) + 0.6 * math.sin((x - y) / 11 + p[2]))
        turn = math.pi / 2
        limit = 0.85 * GRADES[tier]
        if climbing and steep > limit:
            turn = math.asin(limit / steep)
        options = [level + o + drift for o in ((turn, -turn, math.pi - turn, math.pi + turn) if climbing else (0, math.pi))]
        return min(options, key=lambda a: abs(_turn(a, toward)))

    def trace(self, start: Point, toward: float, tier: int, climbing: bool, length: float, radius: float):
        """Follow the ground from a street until the lane meets another, runs out of room or is long enough.

        Returns the line and whether it ends on a street.
        """
        land, t = self.land, self.land.t
        pts, dirs, _ = self.net.samples()
        x0, y0, x1, y1 = land.bounds.buffer(-9).bounds
        x, y = start
        line, heading, run, step = [start], toward, 0.0, 2.0
        blind = self.rng.random() < self.habit.blind
        most = length * (1.0 if blind else 1.7)
        while run < most:
            want = self.bearing(x, y, heading, tier, climbing)
            heading += float(np.clip(_turn(want, heading), -0.28, 0.28)) * (0.4 if run < 5 else 1.0)
            nx, ny = x + step * math.cos(heading), y + step * math.sin(heading)
            if not (x0 < nx < x1 and y0 < ny < y1) or land.read(t.water_distance, nx, ny) < 4 or math.dist((nx, ny), self.center) > radius:
                break
            if abs(land.read(land.broad, nx, ny) - land.read(land.broad, x, y)) / step > 1.15 * GRADES[tier]:
                break
            d = np.hypot(pts[:, 0] - nx, pts[:, 1] - ny)
            if run > 8:
                k = int(d.argmin())
                if d[k] < 5.0:
                    if abs(math.cos(dirs[k] - heading)) > 0.8:
                        break
                    line.append((float(pts[k, 0]), float(pts[k, 1])))
                    return line, True
                # A lane that nearly reaches a street goes on to meet it. Nobody stops a few steps short.
                if run > 0.8 * length:
                    ahead = (pts[:, 0] - nx) * math.cos(heading) + (pts[:, 1] - ny) * math.sin(heading)
                    if ((d < 13) & (ahead > 0.75 * d)).any():
                        most = max(most, run + 16)
            x, y, run = nx, ny, run + step
            line.append((x, y))
        # A blind end keeps the depth of a plot between itself and the next street.
        spare = max(6.0, 0.8 * self.habit.depth)
        while len(line) > 4:
            d = np.hypot(pts[:, 0] - line[-1][0], pts[:, 1] - line[-1][1])
            if d.min() > spare:
                break
            line.pop()
        return line, False

    def fits(self, line, joined: bool, born: float) -> bool:
        """Whether a lane leaves room for plots between itself and its neighbours."""
        p = resample(line, 1.0)
        if len(p) < 11:
            return False
        # A lane may start across the street from the square, but none cuts into it or runs along its back.
        if self.square is not None and substring(LineString(line), 5, len(p)).distance(self.square) < 5 and math.dist(line[0], self.center) > 1:
            return False
        g = np.gradient(p, axis=0)
        way = np.arctan2(g[:, 1], g[:, 0])
        pts, dirs, _ = self.net.samples()
        d = np.hypot(pts[None, :, 0] - p[:, None, 0], pts[None, :, 1] - p[:, None, 1])
        s = np.arange(len(p), dtype=float)
        free = np.minimum(s, s[::-1]) if joined else s
        if (d.min(1) < np.minimum(0.55 * free, 0.75 * self.habit.depth) - 0.8).any():
            return False
        beside = np.where(np.abs(np.cos(way[:, None] - dirs[None, :])) > 0.8, d, np.inf).min(1)
        contour = abs(math.cos(_turn(self.land_axis(p[len(p) // 2]), way[len(p) // 2]))) > 0.7
        # The first lanes stand well apart. Later ones are squeezed in between them.
        room = (self.habit.along if contour else self.habit.across) * lerp(1.2, 0.95, born)
        return bool((beside < room).mean() < 0.3)

    def land_axis(self, at) -> float:
        gx, gy = self.land.gradient(*at)
        return math.atan2(gy, gx) - math.pi / 2 if math.hypot(gx, gy) > 0.05 else self.axis

    def branch(self, radius: float, main_reach: float, born: float) -> bool:
        """Lay the lane that people nearest the centre would open next."""
        net, habit = self.net, self.habit
        near = net.distances([self.hub])
        options = []
        for e in net.edges.values():
            if e.length_m < 2 * habit.gap or (e.tier == FOOT and e.road_class != "stairway"):
                continue
            for at in np.arange(habit.gap, e.length_m - habit.gap + 0.1, 3.0):
                x, y = resample_at(e.points, at)
                far = min(near[e.u] + at, near[e.v] + e.length_m - at)
                if math.dist((x, y), self.center) > (main_reach if e.tier == ARTERIAL else radius):
                    continue
                for hand in (1, -1):
                    lure = 9 * math.sin(0.21 * x + self.phase[3]) * math.cos(0.17 * y + hand)
                    options.append((far + 5 * e.tier + lure, x, y, hand, e.id, float(at)))
        for _, x, y, hand, k, at in sorted(options):
            out = _tangent(net.edges[k].points, at) + hand * math.pi / 2
            if any(math.dist((x, y), (a, b)) < 2.0 and abs(_turn(out, c)) < 0.6 for a, b, c in self.tried):
                continue
            if self.open_lane((x, y), out, net.edges[k].tier, radius, born):
                return True
            self.tried.append((x, y, out))
        return False

    def open_lane(self, start: Point, out: float, parent: int, radius: float, born: float, widen: bool = False) -> bool:
        habit, rng = self.habit, self.rng
        climbing = abs(math.sin(_turn(out, self.land_axis(start)))) > 0.6
        tier = COLLECTOR if parent == ARTERIAL and (widen or climbing) else LOCAL
        # Where the hill is too steep for a cart, people cut steps straight up it and hang the lanes on those.
        if climbing and not widen and math.hypot(*self.land.gradient(start[0] + 12 * math.cos(out), start[1] + 12 * math.sin(out))) > 1.1 * GRADES[tier]:
            if habit is HABITS["ribbon_village"]:
                return False  # farms need a way for carts
            tier = FOOT
        lo, hi = habit.climb if climbing else habit.follow
        toward = self.bearing(*start, out, tier, climbing)
        if abs(_turn(toward, out)) > 0.75:
            toward = out + math.copysign(0.75, _turn(toward, out))
        line, joined = self.trace(start, toward, tier, climbing, rng.uniform(lo, hi), radius)
        if LineString(line).length < (0.55 * lo if len(line) > 1 else math.inf) if len(line) > 1 else True:
            return False
        end = line[-1]
        line = smooth_line(line, 3.0, 1.1)
        line[-1] = end
        if not self.fits(line, joined, born) or self.land.grade(line) > GRADES[tier] or self.land.wet(line, 3.0):
            return False
        if not self.useful(line, 0.6 if tier == FOOT else 0.65):
            return False
        self.net.lay(line, self.style(tier, rng), born)
        return True

    def useful(self, line, share: float) -> bool:
        """Whether plots can line enough of a lane to give people a reason to open it."""
        p = resample(line, 2.0)
        g = np.gradient(p, axis=0)
        aside = 5 * np.column_stack([-g[:, 1], g[:, 0]]) / np.maximum(np.hypot(*g.T), 1e-9)[:, None]
        homes = [shapely.contains_xy(self.land.buildable, *(p + hand * aside).T) for hand in (1, -1)]
        return bool((homes[0] | homes[1]).mean() >= share)

    def pierce(self, radius: float, born: float) -> bool:
        """Open a blind alley into the deepest block, so that its middle can be lived in."""
        net, rng = self.net, self.rng
        deep = []
        for face in polygonize([e.line for e in net.edges.values()]):
            free = face if self.square is None else face.difference(self.square)
            free = free.intersection(self.land.buildable)
            if free.area < 200:
                continue
            circle = shapely.maximum_inscribed_circle(free, tolerance=0.5)
            heart = circle.coords[0]
            if circle.length > PIERCED * self.habit.depth and math.dist(heart, self.center) < radius:
                deep.append((math.dist(heart, self.center) - 2 * circle.length, heart))
        pts, dirs, owner = net.samples()
        for _, heart in sorted(deep):
            d = np.hypot(pts[:, 0] - heart[0], pts[:, 1] - heart[1])
            for k in np.argsort(d, kind="stable")[::4][:40]:
                e = net.edges[int(owner[k])]
                at = e.line.project(Dot(pts[k]))
                if e.tier == FOOT or min(at, e.length_m - at) < 6:
                    continue
                past = 1 + rng.uniform(0.1, 0.35)
                end = (pts[k, 0] + past * (heart[0] - pts[k, 0]), pts[k, 1] + past * (heart[1] - pts[k, 1]))
                bend = rng.uniform(-0.12, 0.12)
                middle = ((pts[k, 0] + end[0]) / 2 - bend * (end[1] - pts[k, 1]), (pts[k, 1] + end[1]) / 2 + bend * (end[0] - pts[k, 0]))
                line = smooth_line([tuple(map(float, pts[k])), middle, end], 2.0, 1.2)
                clear = np.hypot(*(np.asarray(end)[:, None] - pts.T)).min()
                leave = abs(math.sin(dirs[k] - _tangent(line, 1.0)))
                body = LineString(line)
                if clear < 0.8 * self.habit.depth or leave < 0.7 or body.length < 9 or self.land.wet(line, 3) or self.land.grade(line) > GRADES[FOOT]:
                    continue
                if self.square is not None and body.distance(self.square) < 3:
                    continue
                if substring(body, 3, body.length).distance(shapely.union_all([o.line for o in net.edges.values()])) < 2.2 or not self.useful(line, 0.6):
                    continue
                steep = self.land.grade(line) > GRADES[LOCAL]
                net.lay(line, self.style(FOOT if steep else LOCAL, rng), born)
                return True
        return False

    def style(self, tier: int, rng) -> Style:
        habit = self.habit
        rural = habit is HABITS["ribbon_village"]
        if tier == FOOT:
            return Style("stairway", round(rng.uniform(1.1, 1.6), 2), "sierra_soil", FOOT, 0.0)
        if tier == COLLECTOR:
            return Style("service", round(rng.uniform(*habit.collector), 2), "gravel_road" if rural else "sierra_soil", COLLECTOR, 0.8 if rural else 0.15)
        return Style("track" if rural else "service", round(rng.uniform(*habit.lane), 2), "sierra_soil", LOCAL, 0.6 if rural else 0.0)

    def shortcut(self, radius: float, born: float) -> bool:
        """Open the passage that saves the most walking."""
        net, rng = self.net, self.rng
        spots = []
        for e in net.edges.values():
            if e.tier == FOOT:
                continue
            for at in np.arange(6.0, e.length_m - 5.9, 4.0):
                x, y = resample_at(e.points, at)
                if math.dist((x, y), self.center) < radius:
                    spots.append((x, y, e.id, float(at)))
            for n, at in ((e.u, 0.0), (e.v, e.length_m)):
                # Only some blind alleys are ever broken through.
                if len(net.ends[n]) == 1 and n % 3 == 0 and math.dist(net.nodes[n].xy, self.center) < radius:
                    spots.append((*net.nodes[n].xy, e.id, at))
        if len(spots) < 2:
            return False
        ids, graph = net._matrix()
        at = {n: i for i, n in enumerate(ids)}
        matrix = dijkstra(graph, directed=False)
        xy = np.array([s[:2] for s in spots])
        ends = [((at[net.edges[k].u], s), (at[net.edges[k].v], net.edges[k].length_m - s)) for _, _, k, s in spots]
        depth = self.habit.depth
        gap = np.hypot(xy[:, None, 0] - xy[None, :, 0], xy[:, None, 1] - xy[None, :, 1])
        offers = []
        for i, j in zip(*np.nonzero(np.triu((gap > 0.9 * depth) & (gap < 3.6 * depth), 1))):
            if spots[i][2] == spots[j][2] and abs(spots[i][3] - spots[j][3]) < 1.5 * gap[i, j]:
                continue
            walk = min(matrix[a, b] + s + r for a, s in ends[i] for b, r in ends[j])
            if walk > 2.6 * gap[i, j] + 14:
                offers.append((-walk / (gap[i, j] + 8), i, j))
        others = shapely.union_all([e.line for e in net.edges.values()])
        for _, i, j in sorted(offers)[:60]:
            a, b = xy[i], xy[j]
            side = np.array([a[1] - b[1], b[0] - a[0]]) * rng.uniform(-0.10, 0.10)
            line = smooth_line([tuple(a), tuple((a + b) / 2 + side), tuple(b)], 2.0, 1.0)
            path = LineString(line)
            middle = substring(path, 2.2, path.length - 2.2)
            if middle.distance(others) < 1.2 or substring(path, 0.3 * path.length, 0.7 * path.length).distance(others) < 0.35 * depth:
                continue
            if self.square is not None and path.distance(self.square) < 3:
                continue
            grade = self.land.grade(line)
            if any(abs(math.sin(_turn(_tangent(net.edges[k].points, s), _tangent(line, end)))) < 0.5
                   for (_, _, k, s), end in ((spots[i], 0.0), (spots[j], path.length)) if 0 < s < net.edges[k].length_m):  # fmt: skip
                continue  # it would run alongside the street that it leaves
            if path.distance(self.land.bounds.boundary) < 9 or grade > GRADES[FOOT] or self.land.wet(line, 2.5):
                continue
            wide = round(rng.uniform(0.8, 1.4), 2)
            net.lay(line, Style("steps" if grade > 0.18 else "path", wide, "sierra_soil", FOOT), born)
            return True
        return False


def resample_at(points, at: float) -> Point:
    p = np.asarray(points, dtype=float)
    s = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(p, axis=0).T))])
    return float(np.interp(at, s, p[:, 0])), float(np.interp(at, s, p[:, 1]))


def _clock(share: float) -> float:
    """Settlements grow by compounding, so the last tenth of the history brings far more people than the first."""
    return share ** (1 / 1.5)


def _wanted(plan: StreetPlan, full: float, least: int) -> tuple[int, float]:
    """The plots a plan asks for, and the date that puts it at. A place that is full has reached date 1."""
    if plan.population is not None:
        share = min(1.0, plan.population / full)
    else:
        share = (plan.age if plan.age is not None else resolve_density(plan.density)) ** 1.5
    count = plan.population or max(least, round(full * share))
    age = plan.age if plan.age is not None else _clock(share)
    return count, age


def _part(one, two, apart: float = 3.0) -> list[Point] | None:
    """Join two ways that leave a point together at the place where they part, so that the road does not double back."""
    if min(len(one), len(two)) < 2:
        return None
    a, b = LineString(one), LineString(two)
    if a.interpolate(8).distance(b.interpolate(8)) > 8:
        return None
    at = next((d for d in np.arange(8.0, a.length, 1.0) if b.distance(a.interpolate(d)) > apart), None)
    if at is None or (along := b.project(a.interpolate(at))) > b.length - 1:
        return None if a.length < 8 else [tuple(p) for p in (a if a.length > b.length else b).coords]
    return [*(tuple(p) for p in substring(a, at, a.length).coords[::-1]), *(tuple(p) for p in substring(b, along, b.length).coords)]


def _through_road(land: _Land, router: _Router, axis: float, sigma: float) -> tuple[list[Point], list, list[Point]]:
    """The road past the centre and the two places where it leaves the tile."""
    one = router.exit(axis)
    two = router.exit(axis + math.pi, avoid=[one] if one else [])
    halves = [router.path(goal, sigma) if goal else ([router.start], []) for goal in (two, one)]
    line = _part(*(way for way, _ in halves)) or halves[0][0][::-1] + halves[1][0][1:]
    spans = [s[::-1] for s in halves[0][1]] + halves[1][1]
    if len(line) < 2:
        raise ValueError("No road can leave this terrain from the centre of the settlement")
    if not spans:
        # Straighten the kink that two separate routes make where they meet.
        for soft in (3.0, 1.5):
            smoothed = smooth_line(line, 5.0, soft)
            if not land.wet(smoothed, 3.0) and land.grade(smoothed) <= max(GRADES[ARTERIAL], land.grade(line)):
                line = smoothed
                break
    return line, spans, [p for p in (two, one) if p]


def _organic(land: _Land, plan: StreetPlan, rng) -> tuple:
    habit = HABITS[plan.mode]
    rural = plan.mode == "ribbon_village"
    extent = plan.extent or (0.46 if rural else 0.4) * land.span
    full = habit.full * math.pi * extent**2 / 1e4
    people, clock = _wanted(plan, full, 5)
    center = plan.center or land.seat(extent if not rural else 0.6 * extent)
    axis = plan.heading if plan.heading is not None else land.axis(*center, 0.6 * extent, rng.uniform(-0.35, 0.35))
    router = _Router(land, center, GRADES[ARTERIAL])
    line, spans, gates = _through_road(land, router, axis, 2.0)
    road = LineString(line)
    middle = road.interpolate(road.project(Dot(center)))
    center = (middle.x, middle.y)
    axis = _tangent(line, road.project(middle))
    axis = (axis + math.pi / 2) % math.pi - math.pi / 2
    grow = _Growth(land, habit, center, axis, extent, rng)
    net = grow.net
    paved = plan.paved if plan.paved is not None else rural
    wide = round(lerp(*habit.main, clock), 2)
    main = Style("tertiary" if rural else "service", wide, "asphalt_weathered" if paved else "sierra_soil", ARTERIAL, 1.6 if rural else 0.35,
                 "draped" if paved else "ground", has_centerline=False)  # fmt: skip
    net.lay(line, main, 0.0, crossings=spans)
    grow.hub = net.join(center)

    # The market opens where the first lane leaves the road, on the side with more room.
    def room(hand: int) -> float:
        x, y = center[0] - hand * 25 * math.sin(axis), center[1] + hand * 25 * math.cos(axis)
        return land.buildable.intersection(Dot(x, y).buffer(24)).area

    first = max((1, -1), key=room)
    grow.open_lane(center, axis + first * math.pi / 2, ARTERIAL, 0.55 * extent, 0.0, widen=True)
    side = rng.choice((-1, 1))
    grow.square = _square(net, line, grow.hub, habit.square, side, land, rng)
    # Across the road a second lane leaves a few steps off, as they do where nobody planned a crossroads.
    offset = resample_at(line, LineString(line).project(Dot(center)) - side * rng.uniform(0.6, 1.1) * habit.gap)
    grow.open_lane(offset, axis - first * math.pi / 2, ARTERIAL, 0.55 * extent, 0.0, widen=True)

    def reach(n: float) -> float:
        share = min(1.0, n / full)
        return min(extent, 1.12 * math.sqrt(n * lerp(*habit.ground, share) / math.pi) + (0 if not rural else 20))

    def served(n: float) -> float:
        """Metres of plot frontage the streets offer to ``n`` plots."""
        disc = Dot(center).buffer(1.25 * reach(n))
        both = 0.9 if rural else 1.5  # the two sides, less corners, mouths of lanes and ground nobody can build on
        return sum(
            both * (e.line.intersection(disc).length if e.tier == ARTERIAL else e.length_m)
            for e in net.edges.values()
            if e.road_class not in ("path", "steps", "track")
        )

    # The generations are the same for every density, so a small settlement is an early state of a large one.
    generation, extra = 12.0 if not rural else 5.0, None
    done = opened = 0
    while done < people:
        size = min(full, generation)
        goal = min(size, people)
        radius = reach(size)
        born = _clock(goal / full)
        while served(goal) < goal * habit.frontage and (
            (not rural and born > 0.3 and grow.pierce(0.9 * radius, born)) or grow.branch(1.12 * radius, 1.3 * radius, born)
        ):
            pass
        while opened < int(habit.passages * goal):
            if not grow.shortcut(1.1 * radius, born):
                break
            opened += 1
        if extra is None and goal > 0.3 * full:
            extra = _side_road(land, net, router, grow, axis, gates, born, rural, habit)
        done = goal
        if generation >= full:
            break
        generation *= 1.35
        grow.tried = []
    rim = land.bounds.boundary
    net.trim((1.6 if rural else 1.3) * habit.depth, {grow.hub, *(n for n, node in net.nodes.items() if rim.distance(Dot(node.xy)) < 0.5)})
    settled = min(1.0, people / full)
    return net, center, axis, clock, reach(people), people, grow, habit, settled


def _square(net: _Net, road, hub: int, size: tuple[float, float], side: int, land: _Land, rng) -> Polygon | None:
    """The market square, in the corner between the main road and the first lane that leaves it."""
    lane = next((net.edges[k] for k in net.ends[hub] if net.edges[k].tier != ARTERIAL), None)
    if lane is None:
        return None
    a, b = size
    lane_line = LineString(lane.points if lane.u == hub else lane.points[::-1])
    base = LineString(road)
    s0 = base.project(Dot(net.nodes[hub].xy))
    s1 = s0 + side * a
    curb = list(substring(base, min(s0, s1), max(s0, s1)).coords)[:: side]
    top = lane_line.interpolate(min(b, 0.6 * lane_line.length))
    up = _tangent(list(lane_line.coords), 5.0) + side * 0.12
    far = rng.uniform(0.75, 1.1) * b
    square = Polygon([*curb, (curb[-1][0] + far * math.cos(up), curb[-1][1] + far * math.sin(up)), (top.x, top.y)])
    if square.is_valid and square.area > 0.4 * a * b and square.intersection(land.buildable).area > 0.9 * square.area:
        return square
    return None


def _side_road(land, net: _Net, router: _Router, grow: _Growth, axis: float, gates, born: float, rural: bool, habit: _Habit) -> bool:
    """A second way out, opened once the place matters to its neighbours. It may cross the water."""
    for hand in (1, -1) if rural else (-1, 1):
        goal = router.exit(axis + hand * math.pi / 2, 0.9, gates)
        if goal is None:
            continue
        line, spans = router.path(goal)
        stroke = LineString(line)
        # It shares the streets that exist and leaves from the last one it touches.
        streets = shapely.union_all([e.line for e in net.edges.values() if e.tier < FOOT])
        s = np.arange(0, stroke.length, 1.0)
        off = shapely.distance(shapely.points([stroke.interpolate(d).coords[0] for d in s]), streets)
        if (off < 7).all():
            continue
        last = max(np.flatnonzero(off < 7).tolist(), default=0)
        rest = substring(stroke, s[last], stroke.length)
        root = streets.interpolate(streets.project(Dot(rest.coords[0]))) if streets.geom_type == "LineString" else shapely.ops.nearest_points(streets, Dot(rest.coords[0]))[0]
        points = [(root.x, root.y), *list(rest.coords)[2:]]
        if len(points) < 3 or LineString(points).length < 25:
            continue
        if not spans:
            points = smooth_line(points, 4.0, 1.2)
        used = [p for p in spans if rest.distance(Dot(p[0])) < 0.5 and rest.distance(Dot(p[1])) < 0.5]
        if grow.square is not None and LineString(points[1:]).distance(grow.square) < 4:
            continue
        if LineString(points[2:]).crosses(streets) or land.grade(points, used) > GRADES[COLLECTOR]:
            continue
        d = np.hypot(np.subtract.outer(resample(points, 2.0)[8:, 0], net.samples()[0][:, 0]), np.subtract.outer(resample(points, 2.0)[8:, 1], net.samples()[0][:, 1]))
        if d.size and d.min() < 0.7 * habit.depth:
            continue
        net.lay(points, grow.style(COLLECTOR, grow.rng), born, snap=2.0, crossings=used)
        gates.append(goal)
        return True
    return False


# Planned layouts -----------------------------------------------------------------


@dataclass(frozen=True)
class _Scheme:
    """A surveyed layout: how wide its cells are and what runs along their edges."""

    pitch_u: tuple[float, float]
    pitch_v: tuple[float, float]
    warp: float  # metres that corners stray from the survey
    per_cell: float  # plots that one cell holds
    grade: float
    fringe: float  # depth of plots outside the outermost streets
    radius: float  # of a corner
    elongated: float  # how much sooner cells beside the main street fill than those behind


SCHEMES = {
    "town_grid": _Scheme((58, 74), (62, 70), 2.6, 8, 0.17, 30, 7, 1.35),
    "planned_camp": _Scheme((52, 60), (31, 34), 0.7, 14, 0.20, 0, 6, 1.25),
    "industrial_yard": _Scheme((74, 92), (62, 72), 0.4, 2.2, 0.10, 0, 14, 1.0),
}

TOWN = {
    "main": Style("secondary", 10.0, "asphalt_weathered", ARTERIAL, 2.9, "draped", "both", "yes", True),
    "cross": Style("tertiary", 7.4, "asphalt_weathered", COLLECTOR, 2.2, "draped", "both", "yes", True),
    "local": Style("residential", 6.4, "asphalt_weathered", LOCAL, 2.0, "draped", "both", "yes"),
    "alley": Style("service", 3.4, "gravel_road", LOCAL, 0.4),
    "road": Style("secondary", 7.4, "asphalt_weathered", ARTERIAL, 1.8, "draped", "none", "no", True),
}
CAMP = {
    "main": Style("tertiary", 6.0, "gravel_road", ARTERIAL, 1.0),
    "cross": Style("service", 4.2, "gravel_road", COLLECTOR, 0.6),
    "local": Style("service", 3.0, "sierra_soil", LOCAL, 0.4),
    "break": Style("firebreak", 11.0, "sierra_soil", COLLECTOR, 0.5),
    "ring": Style("service", 4.6, "gravel_road", COLLECTOR, 1.0),
    "road": Style("tertiary", 6.0, "gravel_road", ARTERIAL, 1.0),
}
YARD = {
    "main": Style("service", 9.0, "asphalt_weathered", ARTERIAL, 1.5, "draped"),
    "cross": Style("service", 8.0, "asphalt_weathered", COLLECTOR, 1.2, "draped"),
    "local": Style("service", 7.0, "gravel_road", COLLECTOR, 1.0),
    "ring": Style("service", 8.0, "asphalt_weathered", COLLECTOR, 1.5, "draped"),
    "road": Style("tertiary", 8.0, "asphalt_weathered", ARTERIAL, 1.8, "draped", has_centerline=True),
}


class _Frame:
    """Coordinates along and beside a main street that need not be straight."""

    def __init__(self, line, center: Point, warp: float, rng):
        self.line = resample(line, 1.0)
        self.s0 = LineString(line).project(Dot(center))
        run = ndimage.gaussian_filter1d(self.line, 14, axis=0, mode="nearest")
        g = np.gradient(run, axis=0)
        self.way = np.unwrap(np.arctan2(g[:, 1], g[:, 0]))
        self.length = len(self.line) - 1
        self.scale = LineString(line).length / self.length
        self.warp = warp
        self.k = rng.uniform(0.012, 0.03, (2, 3, 2)) * rng.choice((-1, 1), (2, 3, 2))
        self.p = rng.uniform(0, 2 * math.pi, (2, 3))

    def __call__(self, u: float, v: float) -> Point:
        du, dv = (self.warp * np.sin(self.k[i] @ (u, v) + self.p[i]).sum() / 1.7 for i in range(2))
        fade = min(1.0, abs(v) / 25)  # the main street itself was there first and keeps its line
        u, v = u + du, v + dv * fade
        at = (self.s0 + u) / self.scale
        i = np.clip(at, 0, self.length)
        x, y = (np.interp(i, np.arange(self.length + 1), self.line[:, c]) for c in (0, 1))
        way = float(np.interp(i, np.arange(self.length + 1), self.way))
        over = (at - i) * self.scale
        return float(x + over * math.cos(way) - v * math.sin(way)), float(y + over * math.sin(way) + v * math.cos(way))

    def run(self, a: Point, b: Point) -> list[Point]:
        """The street between two corners of the survey."""
        n = max(2, int(math.dist(a, b) / 5) + 1)
        return [self(lerp(a[0], b[0], s), lerp(a[1], b[1], s)) for s in np.linspace(0, 1, n)]


@dataclass
class _Cell:
    i: int
    j: int
    outline: Polygon
    zone: str = "residential"
    born: float = 0.0


def _survey(mode: str, scheme: _Scheme, rng, extent: float) -> tuple[list[float], list[float], set[float]]:
    """The lines of the grid across and beside the main street, which is v = 0, and those that are fire breaks."""
    breaks: set[float] = set()

    def lines(pitch, first: float, every: int, shrink: float = 1.0) -> list[float]:
        """Lines to one side. Every ``every``-th is a fire break, for which the cells beside it move apart."""
        out, at = [first], first
        for k in range(1, 40):
            if at >= extent:
                break
            at += rng.uniform(*pitch) * (shrink if k > 1 else 1)
            wide = 8 * (k // every) if every else 0
            out.append(at + wide - (4 if every and k % every == 0 else 0))
            if every and k % every == 0:
                breaks.add(out[-1])
        return out

    camp, town = mode == "planned_camp", mode == "town_grid"
    # A town crosses its main street at the centre. Camps and yards put a block there.
    first = 0.0 if town else 0.5 * rng.uniform(*scheme.pitch_u)
    sides = []
    for hand in (1, -1):
        known = set(breaks)
        us = lines(scheme.pitch_u, first, 2 if camp else 0)
        vs = lines(scheme.pitch_v, 0.0, 3 if camp else 0, 0.86 if town else 1.0)  # blocks without an alley are shallower
        for v in breaks - known:
            breaks.discard(v)
            breaks.add(hand * v)
        sides.append(([hand * u for u in us], [hand * v for v in vs]))
    return *(sorted({*one, *two}) for one, two in zip(*sides)), breaks


@dataclass
class _Plat:
    """A survey laid over one piece of ground, with the cells of it that can be built on."""

    center: Point
    axis: float
    street: list[Point]  # the line of the main street, which in a town runs on to both borders of the tile
    spans: list[tuple[Point, Point]]  # its bridges
    frame: _Frame
    us: list[float]
    vs: list[float]
    breaks: set[float]
    cells: dict[tuple[int, int], _Cell]


def _beside(key: tuple[int, int]) -> list[tuple[int, int]]:
    i, j = key
    return [(i, j + 1), (i, j - 1), (i + 1, j), (i - 1, j)]


def _plat(land: _Land, plan: StreetPlan, center: Point, extent: float) -> _Plat:
    mode, scheme, rng = plan.mode, SCHEMES[plan.mode], land.site.rng("survey", plan.mode)
    axis = plan.heading if plan.heading is not None else land.axis(*center, 0.7 * extent, rng.uniform(-0.35, 0.35))
    # Crews level a yard or camp, so its streets run straight. A town grew along a road that was already there.
    street = [(center[0] + d * math.cos(axis), center[1] + d * math.sin(axis)) for d in (-1.6 * extent, 1.6 * extent)]
    spans: list[tuple[Point, Point]] = []
    if mode == "town_grid":
        street, spans, _ = _through_road(land, _Router(land, center, GRADES[ARTERIAL]), axis, 3.0)
        for sigma in (9.0, 5.0):
            smooth = smooth_line(street, 5.0, sigma)
            if not land.wet(smooth, 4.0) and land.grade(smooth) <= GRADES[ARTERIAL]:
                street = smooth
                break
        near = LineString(street).interpolate(LineString(street).project(Dot(center)))
        center = (near.x, near.y)
    frame = _Frame(street, center, scheme.warp, rng)
    us, vs, breaks = _survey(mode, scheme, rng, extent)
    corners = [rotate(u * 1.15 * extent, v * extent, axis) for u, v in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    room = Polygon([(center[0] + dx, center[1] + dy) for dx, dy in corners]).intersection(land.bounds.buffer(-12 - scheme.fringe * 0.4))
    cells = {}
    for i, (u0, u1) in enumerate(itertools.pairwise(us)):
        for j, (v0, v1) in enumerate(itertools.pairwise(vs)):
            ring = [(u0, v0), (u1, v0), (u1, v1), (u0, v1), (u0, v0)]
            runs = [frame.run(a, b) for a, b in itertools.pairwise(ring)]
            outline = Polygon([p for r in runs for p in r[:-1]])
            if not outline.is_valid or outline.intersection(room).area < 0.97 * outline.area or outline.intersection(land.buildable).area < 0.93 * outline.area:
                continue
            if max(land.grade(r) for r in runs) > scheme.grade or any(land.wet(r, 4.0) for r in runs):
                continue
            cells[i, j] = _Cell(i, j, outline)
    # Only blocks that hang together with the main street can ever be reached.
    zero = vs.index(0.0)
    best: set[tuple[int, int]] = set()
    for key in cells:
        if key in best or key[1] not in (zero, zero - 1):
            continue
        found, edge = {key}, [key]
        while edge:
            edge = [n for k in edge for n in _beside(k) if n in cells and n not in found]
            found.update(edge)
        best = max(best, found, key=len)
    return _Plat(center, axis, street, spans, frame, us, vs, breaks, {k: cells[k] for k in cells if k in best})


def _planned(land: _Land, plan: StreetPlan, rng) -> tuple:
    mode, scheme = plan.mode, SCHEMES[plan.mode]
    styles = {"town_grid": TOWN, "planned_camp": CAMP, "industrial_yard": YARD}[mode]
    if plan.paved is not None:
        styles = {k: replace(s, material="asphalt_weathered" if plan.paved else "gravel_road", surface="draped" if plan.paved else "ground",
                             curb=s.curb if plan.paved else "no", has_centerline=s.has_centerline and plan.paved) for k, s in styles.items()}  # fmt: skip
    extent = plan.extent or 0.42 * land.span
    seat = plan.center or land.seat(extent)
    plat = _plat(land, plan, seat, extent)
    if plan.center is None:
        # Surveyors look at other ground when half the grid would hang on a slope or stand in water.
        enough = 0.5 * math.pi * extent**2 / np.prod([np.mean(scheme.pitch_u), np.mean(scheme.pitch_v)])
        for dx, dy in ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (-1, -1), (1, -1), (-1, 1)):
            if len(plat.cells) >= enough:
                break
            x, y = land.t.center[0] + 0.3 * dx * extent, land.t.center[1] + 0.3 * dy * extent
            if land.read(land.t.water_distance, x, y) > 8:
                plat = max(plat, _plat(land, plan, (x, y), extent), key=lambda p: len(p.cells))
    if not plat.cells:
        raise ValueError(f"No ground within {extent:.0f} m of ({seat[0]:.0f}, {seat[1]:.0f}) takes a {mode} layout")
    center, axis, street, bridges, frame, us, vs, breaks, cells = (getattr(plat, f) for f in _Plat.__dataclass_fields__)

    # Every cell in the order the place would take them up.
    def far(key) -> float:
        i, j = key
        u, v = (us[i] + us[i + 1]) / 2, (vs[j] + vs[j + 1]) / 2
        beside = sum(k in taken for k in _beside(key))
        return max(abs(u) / scheme.elongated, abs(v)) + 0.25 * min(abs(u), abs(v)) + 0.02 * u - 14 * beside

    taken: set[tuple[int, int]] = set()
    zero = vs.index(0.0)
    rail_up = True
    if mode == "industrial_yard":
        # The railway came first. Aprons lie beside it and the yards spread away from it.
        rail_up = sum(j >= zero for _, j in cells) <= sum(j < zero for _, j in cells)
        cells = {k: c for k, c in cells.items() if (k[1] <= zero if rail_up else k[1] >= zero - 1)}

    order: list[_Cell] = []
    open_cells = [min((k for k in cells if k[1] in (zero, zero - 1)), key=far)]
    while open_cells:
        key = min(open_cells, key=far)
        order.append(cells[key])
        taken.add(key)
        open_cells = [k for k in cells if k not in taken and any(n in taken for n in _beside(k))]
    full = scheme.per_cell * len(order)
    people, clock = _wanted(plan, full, 1)
    least = {"town_grid": 2, "planned_camp": 4, "industrial_yard": 1}[mode]
    count = min(len(order), max(least, math.ceil(people / scheme.per_cell - 0.2)))
    for k, cell in enumerate(order):
        cell.born = _clock(max(0, k + 1 - least) / len(order))
        beside_main = vs[cell.j] == 0 or vs[cell.j + 1] == 0
        if mode == "town_grid":
            cell.zone = "commercial" if beside_main else "civic" if k % 7 == 6 else "residential"
        elif mode == "planned_camp":
            cell.zone = "hub" if k == 0 else "wash" if k % 6 == 3 else "shelter"
        elif mode == "industrial_yard":
            cell.zone = "apron" if cell.j == (zero if rail_up else zero - 1) else "works" if (cell.i + cell.j) % 3 == 0 else "stores"
    built = order[:count]
    taken = {(c.i, c.j) for c in built}

    net = _Net()

    def edge_style(a: tuple[int, int], b: tuple[int, int]) -> Style:
        level = a[1] == b[1]
        beside = [(a[0], a[1]), (a[0], a[1] - 1)] if level else [(a[0], a[1]), (a[0] - 1, a[1])]
        rim = sum(c in taken for c in beside) == 1
        if level and a[1] == zero:
            return styles["main"]
        if mode == "town_grid":
            return styles["cross" if not level and us[a[0]] == 0 else "local"]
        if mode == "planned_camp":
            if rim:
                return styles["ring"]
            if (vs[a[1]] if level else us[a[0]]) in breaks:
                return styles["break"]
            return styles["local" if level else "cross"]
        return styles["ring" if rim else "cross" if not level else "local"]

    strokes: dict = {}
    for cell in built:
        i, j = cell.i, cell.j
        for a, b in (((i, j), (i + 1, j)), ((i, j + 1), (i + 1, j + 1)), ((i, j), (i, j + 1)), ((i + 1, j), (i + 1, j + 1))):
            strokes.setdefault((a, b), cell.born)
    lined = [c.i for c in built if zero in (c.j, c.j + 1)]
    if lined:
        for i in range(min(lined), max(lined) + 1):
            strokes.setdefault(((i, zero), (i + 1, zero)), 0.0)
    for (a, b), born in sorted(strokes.items()):
        net.lay(frame.run((us[a[0]], vs[a[1]]), (us[b[0]], vs[b[1]])), edge_style(a, b), born)
    area = shapely.union_all([c.outline for c in built])

    # Alleys serve the backs of the shops, and quiet streets end in the outer blocks of an older town.
    heads: list[tuple[Point, float]] = []
    if mode == "town_grid":
        for cell in built:
            if cell.zone == "commercial":
                v = (vs[cell.j] + vs[cell.j + 1]) / 2
                net.lay(frame.run((us[cell.i], v), (us[cell.i + 1], v)), styles["alley"], cell.born)
        rims = []
        everything = {(c.i, c.j) for c in order}
        for cell in built:
            for side in (1, -1):
                if (cell.i, cell.j + side) not in everything and abs(cell.j + (side > 0) - zero) >= 1:
                    rims.append((cell, side))
        for n, (cell, side) in enumerate(rims if clock > 0.5 else []):
            v = vs[cell.j + (side > 0)]
            middle_u = lerp(us[cell.i], us[cell.i + 1], rng.uniform(0.42, 0.58))
            crescent = n % 3 == 2
            deep = rng.uniform(44, 58)
            if crescent:
                a, b = us[cell.i] + 14, us[cell.i + 1] - 14
                top = v + side * deep
                line = _round_corner(_round_corner(frame.run((a, v), (a, top)), frame.run((a, top), (b, top)), 11), frame.run((b, top), (b, v)), 11)
            else:
                line = frame.run((middle_u, v), (middle_u + rng.uniform(-9, 9), v + side * deep))
                line = smooth_line(line, 4.0, 1.0)
            pad = LineString(line).buffer(17)
            if not land.buildable.contains(pad.intersection(land.bounds.buffer(-1))) or not land.bounds.buffer(-20).contains(LineString(line)):
                continue
            if land.grade(line) > scheme.grade or land.wet(line, 5) or substring(LineString(line), 12, max(13, LineString(line).length - (12 if crescent else 0))).distance(area) < 6:
                continue
            others = [e.line for e in net.edges.values() if e.line.distance(LineString(line)) > 1]
            if others and substring(LineString(line), 20, LineString(line).length - 1).distance(shapely.union_all(others)) < 34 and not crescent:
                continue
            net.lay(line, styles["local"], clock)
            area = area.union(LineString(line).buffer(24))
            if not crescent:
                heads.append((line[-1], 9.0))

    # Roads to the outside leave from the ends of the main street.
    rails, keep_off = [], None
    if mode == "industrial_yard":
        v = vs[zero + 1] + 16 if rail_up else vs[zero - 1] - 16
        ends = [frame(u, v) for u in (-3 * land.span, 3 * land.span)]
        cut = LineString(ends).intersection(land.bounds)
        if cut.length > 0.5 * extent:
            rails.append([tuple(p) for p in resample(list(cut.coords), 10.0).tolist()])
            keep_off = LineString(ends).buffer(9)
    # The road was there before the blocks, so it takes the same way out however many of them have been built.
    planned = shapely.union_all([c.outline for c in order]).buffer(3)
    keep_off = planned.buffer(12) if keep_off is None else shapely.union_all([planned.buffer(12), keep_off])
    fronted = {i for i, j in cells if zero in (j, j + 1)}
    exits: list[Point] = []
    roads = []
    for hand in (1, -1):
        here = max(lined) + 1 if hand > 0 else min(lined)
        if mode == "town_grid":
            line = LineString(street)
            at = line.project(Dot(frame(us[here], 0.0)))
            way = list(substring(line, at, line.length if hand > 0 else 0.0).coords)
            if land.bounds.boundary.distance(Dot(way[-1])) < 0.5:
                net.lay(way, styles["road"], 0.0, crossings=bridges)
            continue
        there = here
        while (there if hand > 0 else there - 1) in fronted:
            there += hand
        router = _Router(land, frame(us[there], 0.0), GRADES[ARTERIAL], keep_off=keep_off)
        goal = router.exit(axis if hand > 0 else axis + math.pi, 1.3, exits)
        if goal is None:
            continue
        exits.append(goal)
        steep, way, spans = min((max(land.grade(way, spans), GRADES[ARTERIAL]), way, spans) for way, spans in (router.path(goal, sigma) for sigma in (2.0, 1.2, 3.5)))
        if there != here:
            way = [*frame.run((us[here], 0.0), (us[there], 0.0))[:-1], *way]
        roads.append((steep, way, spans))
    # One guarded gate on the gentler road serves a camp or yard. A second opens once there are people enough, if carts can climb to it.
    for k, (steep, way, spans) in enumerate(sorted(roads, key=lambda road: road[0])):
        if k == 0 or (clock > 0.5 and steep <= GRADES[ARTERIAL]):
            net.lay(way, styles["road"], 0.0, crossings=spans)
    net.dissolve(lambda e: scheme.radius if e.tier < FOOT else 1.0)
    hub = min(net.nodes, key=lambda n: math.dist(net.nodes[n].xy, center))
    return net, center, axis, clock, people, built, area, hub, heads, rails, scheme


# Blocks --------------------------------------------------------------------------


def _corridor(edges: Iterable[StreetEdge], nodes) -> Polygon | MultiPolygon:
    edges = list(edges)
    parts = [e.line.buffer(e.half_row_m, cap_style="flat", join_style="round") for e in edges]
    widest: dict[int, float] = {}
    count: dict[int, int] = {}
    for e in edges:
        for n in (e.u, e.v):
            widest[n] = max(widest.get(n, 0.0), e.half_row_m)
            count[n] = count.get(n, 0) + 1
    for n, half in widest.items():
        node = nodes[n]
        if node.radius_m:
            parts.append(Dot(node.xy).buffer(node.radius_m, quad_segs=12))
        elif count[n] > 1:
            parts.append(Dot(node.xy).buffer(half))
    return shapely.union_all(parts)


CORNER = math.radians(38)  # a boundary that turns this much within two metres has a corner


def _cut_bends(cut: np.ndarray, way: np.ndarray, length: np.ndarray, reach: float = 4.5, bend: float = math.radians(52)):
    """Mark the middle of each corner that a kerb rounds off, where the block turns away from one street to the next.

    Heads of blind streets bend the other way, and plots fan out around those unbroken.
    """
    total = length.sum()
    if total < 6 * reach:
        return
    end = np.cumsum(length)
    lap = np.concatenate([end - total, end, end + total])
    heading = np.unwrap(np.concatenate([way, way, way]))
    middle = end - length / 2
    turned = np.interp(middle + reach, lap - np.tile(length, 3) / 2, heading) - np.interp(middle - reach, lap - np.tile(length, 3) / 2, heading)
    for k in np.argsort(-turned, kind="stable"):
        if turned[k] < bend:
            return
        away = np.abs(end[cut] - end[k])
        if not cut.any() or np.minimum(away, total - away).min() > 1.6 * reach:
            cut[k] = True


def frontages_along(polygon: Polygon, streets: list[tuple], *, step: float = 0.7, touch: float = 0.06) -> list[Frontage]:
    """The runs of a polygon's boundary that lie on streets, cut at corners.

    ``streets`` holds pairs of a geometry whose edge the block touches and a function that makes a ``Frontage`` from
    the points of a run.
    """
    shapes = np.array([shape for shape, _ in streets], dtype=object)
    out = []
    for k, ring in enumerate([polygon.exterior, *polygon.interiors]):
        if not len(shapes):
            break
        coords = np.asarray(shapely.segmentize(ring, step).coords)
        # The land lies on the left of a counter-clockwise shell and of a clockwise hole.
        signed = 0.5 * np.sum(coords[:-1, 0] * coords[1:, 1] - coords[1:, 0] * coords[:-1, 1])
        if (signed > 0) != (k == 0):
            coords = coords[::-1]
        coords = coords[np.concatenate([[True], np.hypot(*np.diff(coords, axis=0).T) > 1e-6])]
        a, b = coords[:-1], coords[1:]
        if len(a) < 3:
            continue
        gaps = shapely.distance(shapely.points((a + b) / 2)[:, None], shapes[None, :])
        owner = np.where(gaps.min(1) < touch, gaps.argmin(1), -1)
        length = np.hypot(*(b - a).T)
        way = np.arctan2(*(b - a).T[::-1])
        turn = np.abs((np.roll(way, -1) - way + np.pi) % (2 * np.pi) - np.pi)
        cut = (owner != np.roll(owner, -1)) | (turn > CORNER)
        _cut_bends(cut, way, length)
        if not cut.any():
            cut[-1] = True
        first = int(np.flatnonzero(cut)[0]) + 1
        run: list[int] = []
        for i in (np.arange(len(a)) + first) % len(a):
            run.append(int(i))
            if cut[i]:
                if owner[run[0]] >= 0 and length[run].sum() > 0.3:
                    points = [tuple(map(float, a[j])) for j in run] + [tuple(map(float, b[run[-1]]))]
                    out.append(streets[owner[run[0]]][1](points))
                run = []
    return out


def _edge_frontage(e: StreetEdge):
    line = e.line

    def make(points) -> Frontage:
        ends = tuple(e.distance_from_center(line.project(Dot(p))) for p in (points[0], points[-1]))
        return Frontage(points, e.id, e.road_class, e.tier, e.width_m, ends, e.born)

    return make


def _blocks(land: _Land, graph: StreetGraph, envelope, square: Polygon | None, zones: list[tuple[Polygon, str]], blind_classes=()) -> list[Block]:
    """The ground between the streets, clipped to what can be built on."""
    corridor = graph.corridor()
    faces = shapely.union_all(list(polygonize([e.line for e in graph.edges])) or [Polygon()])
    ground = envelope.intersection(land.buildable).difference(corridor)
    for rail in graph.rails:
        ground = ground.difference(LineString(rail).buffer(5.0))
    streets = [(_corridor([e], graph.nodes), _edge_frontage(e)) for e in graph.edges]
    blocks: list[Block] = []

    def add(polygon: Polygon, ways, **fields):
        fronts = frontages_along(polygon, ways)
        if not fronts:
            return
        edges = sorted({f.edge for f in fronts if f.road_class != "square"})
        near = min(min(f.near_m) for f in fronts)
        blocks.append(Block(len(blocks), polygon, edges, fronts, is_core=near < 0.45 * graph.reach_m, **fields))

    if square is not None:
        plot = max(_polygons(square.difference(corridor)), key=lambda p: p.area)
        ground = ground.difference(plot.buffer(0.0))
        add(plot, streets, is_plaza=True)
        if blocks:
            near = math.dist(plot.centroid.coords[0], graph.center)
            curb = min(blocks[0].frontages, key=lambda f: (f.tier, -f.length_m)).edge
            streets.append((plot, lambda points: Frontage(points, curb, "square", ARTERIAL, 10.0, (near, near))))
    for part in sorted(_polygons(ground), key=lambda p: (round(p.centroid.x, 1), round(p.centroid.y, 1))):
        # Necks narrower than a wall are not land.
        for polygon in _polygons(part.buffer(-0.5).buffer(0.5, join_style="mitre", mitre_limit=2).intersection(part)):
            if polygon.area < 14:
                continue
            inner = polygon.representative_point()
            zone = next((z for shape, z in zones if shape.contains(inner)), "residential" if zones else "mixed")
            add(polygon, streets, is_fringe=polygon.intersection(faces).area < 0.6 * polygon.area, zone=zone)
    return blocks


def _finish(land: _Land, net: _Net, mode: str, center: Point, axis: float, clock: float, reach: float, people: int, hub: int, heads, rails) -> StreetGraph:
    """Number the graph, name its nodes and measure it from the centre."""
    near = net.distances([hub])
    number = {n: i for i, n in enumerate(sorted(net.nodes))}
    nodes = [replace(net.nodes[n], id=i) for n, i in number.items()]
    rim = land.bounds.boundary
    exits = []
    for n, i in number.items():
        node = nodes[i]
        ends = [net.edges[k] for k in net.ends[n]]
        if n == hub and mode in ("organic_informal", "ribbon_village"):
            node.kind = "plaza"
        elif len(ends) == 1:
            if rim.distance(Dot(node.xy)) < 0.5:
                node.kind = "exit"
                exits.append(i)
            elif ends[0].tier == FOOT or ends[0].width_m < 2.95:
                node.kind = "dead_end_foot"
                # The families at the end of an alley share a small court.
                node.radius_m = 0.0 if ends[0].tier == FOOT else 2.4 + 0.3 * (i % 4)
            else:
                node.kind = "turning_head"
                node.radius_m = next((r for p, r in heads if math.dist(p, node.xy) < 1), 7.0 if mode == "ribbon_village" else 1.15 * ends[0].width_m)
    edges = []
    for k in sorted(net.edges):
        e = net.edges[k]
        points = [(round(x, 3), round(y, 3)) for x, y in e.points]
        points[0], points[-1] = nodes[number[e.u]].xy, nodes[number[e.v]].xy
        edges.append(replace(e, id=len(edges), u=number[e.u], v=number[e.v], points=points, near_m=(near[e.u], near[e.v])))
    return StreetGraph(nodes, edges, [], exits, center, axis, mode, clock, reach, people, rails)


def _organic_blocks(land: _Land, graph: StreetGraph, habit: _Habit, square: Polygon | None, settled: float) -> list[Block]:
    """The blocks of a place without a plan, out to where its people have taken up land."""
    disc = Dot(graph.center).buffer(1.25 * graph.reach_m)
    near = 2.4 * graph.reach_m
    lived_in = [e.line.intersection(disc) if e.tier == ARTERIAL else e.line for e in graph.edges if min(e.near_m) < near]
    if graph.mode == "ribbon_village":
        # Fields fill the valley floor as far as anyone works it from here.
        envelope = shapely.union_all([part.buffer(lerp(95, 150, settled)) for part in lived_in]).intersection(land.bounds.buffer(-2))
    else:
        envelope = shapely.union_all([part.buffer(1.25 * habit.depth, cap_style="round") for part in lived_in if not part.is_empty])
        envelope = envelope.buffer(3).buffer(-3)
    return _blocks(land, graph, envelope, square, [])


def _idle(graph: StreetGraph, least: float) -> list[int]:
    """Blind lanes with no block along most of either side. ``least`` is the shortest run that counts."""
    fronted: dict[int, float] = {}
    for f in (f for b in graph.blocks for f in b.frontages if f.road_class != "square" and f.length_m >= least):
        fronted[f.edge] = fronted.get(f.edge, 0.0) + f.length_m
    ends = [n for e in graph.edges for n in (e.u, e.v)]
    # A road that ends at the square leads somewhere, whether plots front on it or not.
    blind = {n for n in ends if ends.count(n) == 1 and graph.nodes[n].kind not in ("exit", "plaza")}
    return [e.id for e in graph.edges if blind & {e.u, e.v} and fronted.get(e.id, 0.0) < 0.75 * e.length_m]


class Streets:
    """Entry point of the street generator."""

    @staticmethod
    def grow(site, plan: StreetPlan) -> StreetGraph:
        """Grow the streets of a settlement on the terrain of a site. Nothing is written to the site."""
        rng = site.rng("streets", plan.mode)
        if plan.mode in HABITS:
            rural = plan.mode == "ribbon_village"
            land = _Land(site, 17 if rural else 25)
            net, center, axis, clock, reach, people, grow, habit, settled = _organic(land, plan, rng)
            while True:
                graph = _finish(land, net, plan.mode, center, axis, clock, reach, people, grow.hub, [], [])
                graph.blocks = _organic_blocks(land, graph, habit, grow.square, settled)
                if not (idle := _idle(graph, 0.5 * habit.depth)):
                    return graph
                # Nobody opens a lane that no plot can front on, and this one leads nowhere else.
                for k in [sorted(net.edges)[i] for i in idle]:
                    net._drop(k)
                net._sweep()
        land = _Land(site, 14 if plan.mode == "industrial_yard" else 17)
        net, center, axis, clock, people, built, area, hub, heads, rails, scheme = _planned(land, plan, rng)
        reach = max(Dot(center).hausdorff_distance(area), 40.0)
        graph = _finish(land, net, plan.mode, center, axis, clock, reach, people, hub, heads, rails)
        envelope = shapely.union_all([c.outline for c in built])
        if scheme.fringe:
            streets = [e.line for e in graph.edges if e.road_class != TOWN["road"].road_class or e.sidewalk != "none"]
            envelope = shapely.union_all([envelope, *(s.buffer(scheme.fringe + 6, cap_style="flat") for s in streets), *(Dot(p).buffer(r + scheme.fringe) for p, r in heads)])
        graph.blocks = _blocks(land, graph, envelope, None, [(c.outline, c.zone) for c in built])
        return graph


__all__ = ["MODES", "Block", "Frontage", "StreetEdge", "StreetGraph", "StreetNode", "StreetPlan", "Streets", "Style", "frontages_along"]
