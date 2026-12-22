"""The spatial engine: parametric models, their placement, and a site being built on.

A ``Site`` owns the terrain and everything that stands on it. It keeps footprints apart, routes and benches roads,
collects the blocks of ``tile.json`` that ``composer.py`` writes, and records the wear, gravel, canopy and burn
that ``ground.py`` turns into rasters.
"""

from __future__ import annotations

import itertools
import json
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import NamedTuple

import numpy as np
from scipy import ndimage, sparse
from scipy.sparse.csgraph import dijkstra

from .catalog import Asset, asset
from .catalog.structures import HOUSES, fitted
from .contract import (
    AtmosphereContract,
    Gap,
    HydroContract,
    JunctionContract,
    LinearContract,
    LineEnd,
    PoleContract,
    PowerLineContract,
    RegionContract,
    RoadContract,
    RoadSpan,
    Seat,
)  # fmt: skip
from .geometry import (
    FAR,
    Box,
    CollisionIndex,
    Point,
    StemIndex,
    beyond,
    fractal_noise,
    lerp,
    overlaps,
    polyline_nearest,
    resample,
    rng_for,
    rotate,
    smooth_line,
    smoothstep,
)  # fmt: skip
from .terrain import Terrain

SHEET_LIFT = 0.03  # keeps the ground an asset draws just clear of the terrain graded under it


class Anchor(NamedTuple):
    """A point in the world, in metres, with ``z`` as absolute elevation."""

    x: float
    y: float
    z: float


# Prototypes and placement -------------------------------------------------------


@dataclass(frozen=True)
class Variant:
    """One model the compiler builds once and instances everywhere it is used."""

    asset: str
    seed: int
    params: dict
    env: dict
    footprint: tuple[float, float, float, float]  # width, depth and centre offset in metres
    anchors: dict[str, tuple[float, float, float]] = field(default_factory=dict)  # in the model's own frame

    @property
    def key(self) -> str:
        return json.dumps([self.asset, self.seed, self.params, self.env], sort_keys=True)


class VariantPool:
    """A bounded set of parametric models per asset.

    ``tile_props.cpp`` shares one model between props with equal plugin, seed, parameters and
    environment. Drawing from ``size`` variants keeps compile time and memory flat while a
    camp grows to hundreds of shelters. Buildings, which stand in rows where repeats show, may have ``homes`` instead.
    """

    def __init__(self, seed: int, size: int = 8, homes: int | None = None):
        homes = size if homes is None else homes
        if min(size, homes) < 1:
            raise ValueError("A variant pool needs at least one variant")
        self.seed, self.size, self.homes = seed, size, homes
        # Picks one of the candidates for a spot, for instance the one least like its neighbours.
        self.prefer: Callable[[Sequence[Variant], Point, np.random.Generator], Variant] | None = None
        self.groups: dict[tuple[str, str], list[Variant]] = {}

    def variants(self, name: str, make=None, *, group: str = "", size: int | None = None) -> list[Variant]:
        """All variants of an asset. ``make(rng, index)`` returns overriding ``params`` and ``env``."""
        key = (name, group)
        if key not in self.groups:
            entry = asset(name)
            made, most = [], self.homes if name in HOUSES else self.size
            for k in range(min(size or most, most)):
                rng = rng_for(self.seed, "variant", name, group, k)
                params, env = make(rng, k) if make else ({}, {})
                params = {k: _tidy(v) for k, v in {**entry.params, **params}.items()}
                env = {k: _tidy(v) for k, v in env.items()}
                made.append(fitted(Variant(name, int(rng.integers(1, 2**48)), params, env, entry.footprint_for(params))))
            self.groups[key] = made
        return self.groups[key]

    def draw(self, name: str, rng, make=None, *, near: Point | None = None, **options) -> Variant:
        """One variant at random, or the choice of ``prefer`` when it is set and the spot is known."""
        choices = self.variants(name, make, **options)
        if self.prefer and near is not None:
            return self.prefer(choices, near, rng)
        return choices[int(rng.integers(len(choices)))]


def _tidy(value):
    return round(float(value), 3) if isinstance(value, (float, np.floating)) else value


@dataclass
class Placement:
    variant: Variant
    x: float
    y: float
    yaw: float
    scale: float
    role: str
    box: Box
    align: bool
    pad: float | bool = False  # True levels the model's bounds, a number levels a disc
    lift: float = 0.0
    over: bool = False  # stands on top of another prop on purpose
    own_ground: bool = False  # keep the ground the model draws for itself
    seat: Seat | None = None
    terrain: Terrain | None = field(default=None, repr=False)

    @property
    def asset(self) -> Asset:
        return asset(self.variant.asset)

    @property
    def sheet(self) -> Box | None:
        """The patch of ground the asset draws for itself, which the DEM has to meet. The compiler strips all others."""
        if not self.asset.ground or not (self.own_ground or self.asset.recess):
            return None
        w, d, cx, cy = (v * self.scale for v in self.asset.ground)
        ox, oy = rotate(cx, cy, self.yaw)
        return Box(self.x + ox, self.y + oy, w / 2, d / 2, math.cos(self.yaw), math.sin(self.yaw))

    def anchor(self, name: str) -> Anchor:
        """Where something can be fastened: ``door``, ``meter``, ``roof_centre`` or ``eave_front_left`` and its kin.

        Left and right are as seen from the street, which a model faces with its +Y side. The variant's own
        anchors come first. The rest follow from the footprint and the height in the catalog, so they are rough.
        """
        w, d, cx, cy = self.variant.footprint
        eave = self.variant.params.get("eave_height", 0.75 * self.asset.height)
        points = {
            "door": (cx, cy + d / 2, 0.0),
            "meter": (cx + w / 2, cy + d / 2 - min(1.0, d / 4), 1.5),
            "roof_centre": (cx, cy, self.asset.height),
            **{
                f"eave_{end}_{side}": (cx + u * w / 2, cy + v * d / 2, eave)
                for end, v in (("front", 1), ("rear", -1))
                for side, u in (("left", 1), ("right", -1))
            },
            **self.variant.anchors,
        }
        if name not in points:
            raise ValueError(f"{self.variant.asset} has no anchor {name}; choose from {', '.join(points)}")
        if self.terrain is None:
            raise ValueError(f"{self.variant.asset} stands on no terrain, so its anchors have no elevation")
        local = self.scale * np.asarray(points[name], dtype=float)
        world = self._axes() @ local
        base = self.terrain.elevation(self.x, self.y) + self.lift
        return Anchor(float(self.x + world[0]), float(self.y + world[1]), float(base + world[2]))

    def _axes(self) -> np.ndarray:
        """The model's axes as columns. Mirrors ``grade_frame`` in ``src/core/tile_props.cpp``."""
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        if not self.align:
            return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])

        def along(dx, dy, reach):
            ahead, behind = (self.terrain.elevation(self.x + k * reach * dx, self.y + k * reach * dy) for k in (1, -1))
            return np.array([dx, dy, (ahead - behind) / (2 * reach)])

        radius = 1.55 if self.asset.category == "vehicle" else 1.0
        u = along(c, s, radius)
        u /= np.linalg.norm(u)
        n = np.cross(u, along(-s, c, 0.65 * radius))
        n /= np.linalg.norm(n)
        return np.column_stack([u, np.cross(n, u), n])

    def prop(self, instance_id: int) -> dict:
        v = self.variant
        out = {
            "instance_id": instance_id,
            "plugin": v.asset,
            "x": round(self.x, 3),
            "y": round(self.y, 3),
            "yaw_deg": round(math.degrees(self.yaw) % 360, 2),
            "scale": round(self.scale, 3),
            "seed": v.seed,
            "align_to_slope": self.align,
            "preserve_parts": True,
            "z_offset_m": round(self.lift, 3),
        }
        if self.pad:
            out["grade_pad"] = True
            if self.pad is not True:
                out["pad_radius_m"] = round(float(self.pad), 2)
        if v.params:
            out["params"] = v.params
        if v.env:
            out["env"] = v.env
        if self.own_ground:
            out["own_ground"] = True
        if self.seat:
            out["seat"] = self.seat.to_json()
        return out


class Site:
    """A terrain being built on: placements, roads, collision indexes and ground wear."""

    def __init__(self, terrain: Terrain, seed: int, pool: int = 8, homes: int | None = None):
        self.terrain, self.seed = terrain, seed
        self.pool = VariantPool(seed, pool, homes)
        self.placements: list[Placement] = []
        self.roads: list[dict] = []
        self.vegetation: list[dict] = []
        # The other blocks of tile.json, which the composer writes when they are filled.
        self.junctions: list[JunctionContract] = []
        self.linears: list[LinearContract] = []
        self.poles: list[PoleContract] = []
        self.power_lines: list[PowerLineContract] = []
        self.hydro: HydroContract | None = terrain.hydro  # replaces the waterways of the terrain
        self.region: RegionContract | None = None
        self.atmosphere_spec: AtmosphereContract | None = None  # None is the composer's own sky
        self.issued = 0  # instance IDs handed out so far
        self.solids, self.stems = CollisionIndex(), StemIndex()
        shape = terrain.dem.shape
        self.natural_slope = terrain.slope.copy()  # before cut and fill, which exposes earth and not rock
        # Surface state from 0 to 1: trampled earth, spread stone, crowns overhead and fire.
        self.wear, self.gravel = np.zeros(shape), np.zeros(shape)
        self.canopy, self.burn = np.zeros(shape), np.zeros(shape)
        # The same for soil moisture, cover of shrubs and saplings, and rubbish. A tile carries only those that are set.
        self.moisture: np.ndarray | None = None if terrain.moisture is None else terrain.moisture.astype(float)
        self.understory: np.ndarray | None = None
        self.refuse: np.ndarray | None = None
        # Noise in patches and at arm's length, which frays every edge people and vehicles leave.
        grain = self.rng("grain")
        self.broad = fractal_noise(grain, terrain.X, terrain.Y, 24, 4, 0.55)
        self.fine = fractal_noise(grain, terrain.X, terrain.Y, 3.2, 3, 0.6)
        self.road_distance = np.full(shape, np.inf)
        self.cleared = np.zeros(shape, bool)  # no vegetation grows here
        self.platforms: list[Box] = []  # ground graded for a whole camp, which rock must not disturb
        self.camp_center: Point | None = None
        self.bank: np.ndarray | None = None  # ground a camp may use, on its own side of the water

    def rng(self, *tags) -> np.random.Generator:
        return rng_for(self.seed, *tags)

    def issue_id(self) -> int:
        """The next free instance ID of the tile."""
        self.issued += 1
        return self.issued

    def inside(self, box: Box, margin: float = 0.5) -> bool:
        x0, y0, x1, y1 = self.terrain.bounds
        return all(x0 + margin < x < x1 - margin and y0 + margin < y < y1 - margin for x, y in box.corners())

    def box(self, variant: Variant, x: float, y: float, yaw: float, scale: float = 1.0) -> Box:
        w, d, cx, cy = (v * scale for v in variant.footprint)
        ox, oy = rotate(cx, cy, yaw)
        return Box(x + ox, y + oy, w / 2, d / 2, math.cos(yaw), math.sin(yaw))

    def place(
        self,
        name: str,
        x: float,
        y: float,
        yaw: float = 0.0,
        *,
        role: str = "",
        variant: Variant | None = None,
        scale: float = 1.0,
        gap: float | None = None,
        over: bool = False,
        max_slope: float | None = None,
        rng=None,
        make=None,
        own_ground: bool = False,
        seat: Seat | None = None,
    ) -> Placement | None:
        """Place an asset where it fits, or return None. ``over`` skips the collision test."""
        entry, terrain = asset(name), self.terrain
        if variant is None:
            variant = self.pool.draw(name, rng if rng is not None else self.rng(name, len(self.placements)), make, near=(x, y))
        box = self.box(variant, x, y, yaw, scale)
        clearance = entry.clearance if gap is None else gap
        if not self.inside(box):
            return None
        # Samples at most 1.5 m apart, so that no creek slips between them.
        u = np.linspace(-box.hx, box.hx, int(box.hx / 0.75) + 2)[:, None]
        v = np.linspace(-box.hy, box.hy, int(box.hy / 0.75) + 2)[None, :]
        xs, ys = (box.x + u * box.c - v * box.s).ravel(), (box.y + u * box.s + v * box.c).ravel()
        if not over:
            if terrain.sample(terrain.water_distance, xs, ys).min() < 0.8:
                return None
            if terrain.sample(terrain.slope, xs, ys).mean() > (entry.max_slope_deg if max_slope is None else max_slope):
                return None
            if self.bank is not None and terrain.sample(self.bank, box.x, box.y) < 0.5:
                return None
            if self.solids.blocked(box, clearance):
                return None
        lift = SHEET_LIFT if own_ground and entry.ground else entry.lift * (scale if entry.lift < 0 else 1)
        p = Placement(
            variant, x, y, yaw, scale, role or entry.category, box, entry.align,
            lift=lift, over=over, own_ground=own_ground, seat=seat, terrain=terrain,
        )  # fmt: skip
        if sheet := p.sheet:
            w, d = 2 * sheet.hx, 2 * sheet.hy
            terrain.grade(sheet, max(1.5, 0.18 * max(w, d)), math.inf if entry.align else 0.0)
            if entry.recess:
                view = terrain.window(x, y, w)
                r = np.hypot(terrain.X[view] - x, terrain.Y[view] - y)
                terrain.dem[view] -= entry.recess * (1 - smoothstep(0.36 * min(w, d), 0.44 * min(w, d), r)) * terrain.inland(view)
                p.lift += entry.recess
        if entry.structure and not (entry.ground and entry.align):
            p.pad = 0.5 * math.hypot(*entry.footprint[:2]) + 0.5 if entry.spreads else True
        if not over:
            self.solids.add(box, clearance)
        self.placements.append(p)
        return p

    # Roads ----------------------------------------------------------------------

    def route(
        self, start: Point, goal: Point, *, climb: float = 14.0, turn: float = 0.0, cell: float = 4.0, avoid: Box | None = None
    ) -> list[Point]:
        """The cheapest path over the terrain. ``climb`` weighs grade along the path against distance.

        Crossing water costs as much as a long detour, so a path fords a creek only where it must.
        ``turn`` adds seeded cost noise that keeps parallel lanes from running dead straight.
        ``avoid`` is ground to go around, on top of what already stands there.
        """
        t = self.terrain
        w, h = t.size
        cols, rows = max(3, round(w / cell) + 1), max(3, round(h / cell) + 1)
        xs, ys = np.linspace(t.bounds[0], t.bounds[2], cols), np.linspace(t.bounds[1], t.bounds[3], rows)
        X, Y = np.meshgrid(xs, ys)
        z = t.elevation(X, Y)
        cost = 1 + 40 * (t.sample(t.water_distance, X, Y) < 3.0) + 3 * smoothstep(14, 30, t.sample(t.slope, X, Y))
        for box in [p.box for p in self.placements if not p.over] + ([avoid] if avoid else []):
            u, v = rotate(X - box.x, Y - box.y, -math.atan2(box.s, box.c))
            cost += 30 * ((np.abs(u) < box.hx + 1.5) & (np.abs(v) < box.hy + 1.5))
        if turn:
            cost += turn * (1 + fractal_noise(self.rng("route", start, goal), X, Y, 30, 2)).clip(0, 3)
        ids = np.arange(rows * cols).reshape(rows, cols)
        src, dst, weight = [], [], []
        for j, i in ((0, 1), (1, 0), (1, 1), (1, -1), (1, 2), (2, 1), (1, -2), (2, -1)):
            a = (slice(0, rows - j), slice(max(0, -i), cols - max(0, i)))
            b = (slice(j, rows), slice(max(0, i), cols - max(0, -i)))
            run = math.hypot(i * (xs[1] - xs[0]), j * (ys[1] - ys[0]))
            rise = np.abs(z[b] - z[a]) / run
            src.append(ids[a].ravel())
            dst.append(ids[b].ravel())
            weight.append((run * (cost[a] + cost[b]) / 2 * (1 + climb * rise + 40 * np.maximum(0, rise - 0.15))).ravel())
        graph = sparse.coo_matrix(
            (np.concatenate(weight), (np.concatenate(src), np.concatenate(dst))), shape=(ids.size, ids.size)
        ).tocsr()

        def node(p):
            return int(ids[np.abs(ys - p[1]).argmin(), np.abs(xs - p[0]).argmin()])

        a, b = node(start), node(goal)
        _, back = dijkstra(graph, directed=False, indices=a, return_predecessors=True)
        chain = [b]
        while chain[-1] != a:
            chain.append(int(back[chain[-1]]))
        path = [(float(X.flat[k]), float(Y.flat[k])) for k in reversed(chain)]
        path = [start, *path[1:-1], goal] if len(path) > 2 else [start, goal]
        return smooth_line(path)

    def crosses(self, line, width: float) -> bool:
        """Whether a road of this width would run into something already placed."""
        built = [p.box for p in self.placements if not p.over]
        spots = [Box(float(x), float(y), width / 2, width / 2, 1.0, 0.0) for x, y in resample(line, 0.5)]
        return any(overlaps(spot, box) for spot in spots for box in built)

    def add_road(
        self, points, width: float, material: str = "gravel_road", road_class: str = "service", *, verge: float = 1.0,
        surface: str = "draped", spans: list | None = None,
    ) -> dict:  # fmt: skip
        """Bench a road into the terrain and keep every later footprint and plant off it.

        A ``ground`` surface leaves a gravel or dirt road to the terrain and its masks instead of a mesh of its own.
        ``spans`` are the stretches that a ``bridge``, ``culvert`` or ``ford`` carries, as in ``RoadContract``.
        """
        line = [(round(float(x), 3), round(float(y), 3)) for x, y in points]
        self.terrain.bench(line, width / 2 + 0.6, 2.5)
        for (ax, ay), (bx, by) in itertools.pairwise(line):
            run = math.hypot(bx - ax, by - ay)
            if run > 1e-6:
                c, s = (bx - ax) / run, (by - ay) / run
                self.solids.add(Box((ax + bx) / 2, (ay + by) / 2, run / 2 + width / 4, width / 2, c, s), 0.35)
        d, _, _ = polyline_nearest(line, self.terrain.X, self.terrain.Y)
        edge = d - width / 2
        self.road_distance = np.minimum(self.road_distance, edge)
        self.cleared |= edge < verge
        # Feet and tyres stray over the edge, further from a road than from a path, and tyres throw stone.
        stray = 0.7 if road_class == "path" else 2.0
        frayed = np.where(edge < 0, edge, np.maximum(0, edge + 0.3 * stray * self.fine))
        self._raise("wear", 0.92 * (1 - smoothstep(0, stray, frayed)))
        if "gravel" in material:
            spill = 0.75 * (1 - smoothstep(0, 1.8, frayed)) * np.clip(0.8 + 0.25 * self.broad, 0.3, 1)
            self._raise("gravel", np.where(edge < 0, 0.95, spill))
        road = {"instance_id": self.issue_id(), "width_m": width, "material": material, "road_class": road_class, "points_xy": [list(p) for p in line], "surface": surface}
        if spans:
            road["spans"] = [span.to_json() if isinstance(span, RoadSpan) else dict(span) for span in spans]
        RoadContract.from_json(road, "road")
        self.roads.append(road)
        return road

    # Lines ----------------------------------------------------------------------

    def linear(
        self, kind: str, points, *, gaps=(), closed: bool = False, height_m: float | None = None, condition: float = 1.0,
        seed: int | None = None, **style,
    ) -> int:  # fmt: skip
        """Run a fence, wall, pipe or drain along the ground and return its instance ID.

        ``gaps`` are ``(s0, s1, kind)`` in metres along the line. ``style`` holds free parameters of the kind.
        The line takes up no room in ``solids``.
        """
        line = [[round(float(x), 3), round(float(y), 3)] for x, y in points]
        gaps = [gap if isinstance(gap, Gap) else Gap(*gap) for gap in gaps]
        self.linears.append(LinearContract(self.issue_id(), kind, line, closed, height_m, condition, seed, style or None, gaps))
        return self.linears[-1].instance_id

    def pole(self, x: float, y: float, height_m: float, **fields) -> int:
        """Set a utility pole and return its instance ID. ``fields`` are those of ``PoleContract``."""
        self.poles.append(PoleContract(self.issue_id(), round(float(x), 3), round(float(y), 3), height_m, **fields))
        return self.poles[-1].instance_id

    def span(self, kind: str, a: Anchor | int, b: Anchor | int, **style) -> int:
        """Hang a line between two anchors, or poles given by instance ID, and return its own ID.

        ``style`` takes the other fields of ``PowerLineContract``, such as ``cables``, ``sag_m`` and ``hangs``.
        """
        ends = [
            LineEnd(pole=int(end)) if isinstance(end, (int, np.integer)) else LineEnd(xyz=[round(float(c), 3) for c in end])
            for end in (a, b)
        ]
        self.power_lines.append(PowerLineContract(self.issue_id(), kind, ends=ends, **style))
        return self.power_lines[-1].instance_id

    # Banks ----------------------------------------------------------------------

    def keep_to_bank(self, x: float, y: float):
        """Confine later placements and lanes to the dry ground connected to a point."""
        t = self.terrain
        parts, _ = ndimage.label(t.water_distance > 1.5)
        here = parts[round((t.bounds[3] - y) / t.dy), round((x - t.bounds[0]) / t.dx)]
        self.bank = (parts == here).astype(float) if here else None

    def dry_run(self, line) -> list[Point]:
        """The longest stretch of a line on the camp's side of the water."""
        path = resample(line, 2.0)
        if self.bank is None:
            return line
        wet = self.terrain.sample(self.bank, path[:, 0], path[:, 1]) < 0.9
        runs = np.split(np.arange(len(path)), np.flatnonzero(np.diff(wet)) + 1)
        best = max((r for r in runs if not wet[r[0]]), key=len, default=[])
        return [(float(x), float(y)) for x, y in path[best]] if len(best) else []

    # Ground ---------------------------------------------------------------------

    def _raise(self, field: str, amount, view=...):
        """Lift one of the surface fields to at least ``amount``."""
        grid = getattr(self, field)
        grid[view] = np.maximum(grid[view], amount)

    def tread(self, x: float, y: float, radius: float, amount: float = 1.0, *, gravel: float = 0.0):
        """Clear a round yard and wear it down to bare earth or spread gravel."""
        t = self.terrain
        view = t.window(x, y, 1.6 * radius)
        r = np.hypot(t.X[view] - x, t.Y[view] - y) / radius
        w = 1 - smoothstep(0.45, 1.35, r + 0.1 * self.fine[view])
        self._raise("wear", amount * w, view)
        self._raise("gravel", gravel * w, view)
        self.cleared[view] |= r < 1

    def spread(self, box: Box, reach: float, *, wear: float = 0.0, gravel: float = 0.0, clear: float = 0.0):
        """Wear the ground under and around a box, fading over ``reach`` metres. ``clear`` keeps plants that far off."""
        t = self.terrain
        view = t.window(box.x, box.y, math.hypot(box.hx, box.hy) + max(clear, 2 * reach))
        out = beyond(box, t.X[view], t.Y[view])
        w = 1 - smoothstep(0.2 * reach, 1.5 * reach, out + 0.35 * reach * self.fine[view])
        w *= np.clip(0.95 + 0.11 * self.broad[view] + 0.05 * self.fine[view], 0.7, 1.05)
        self._raise("wear", wear * w, view)
        self._raise("gravel", gravel * w, view)
        if clear:
            self.cleared[view] |= out < clear

    def path(self, line, width: float, wear: float = 0.8, *, gravel: float = 0.0):
        """Wear a footpath along a line. Unlike a road it is neither benched nor kept clear."""
        t, p = self.terrain, np.asarray(line, dtype=float)
        lo, hi = p.min(0), p.max(0)
        view = t.window(*(lo + hi) / 2, (hi - lo).max() / 2 + 2 * width)
        d, _, _ = polyline_nearest(line, t.X[view], t.Y[view])
        w = 1 - smoothstep(0.3 * width, width, d + 0.12 * width * self.fine[view])
        self._raise("wear", wear * w, view)
        self._raise("gravel", gravel * w, view)

    def scorch(self, x: float, y: float, radius: float, amount: float = 0.95):
        """Leave the ash and char of a fire on trodden ground."""
        self.tread(x, y, 2.2 * radius, 0.8)
        t = self.terrain
        view = t.window(x, y, 2 * radius)
        r = np.hypot(t.X[view] - x, t.Y[view] - y) / radius
        self._raise("burn", amount * (1 - smoothstep(0.5, 1.3, r + 0.08 * self.fine[view])), view)

    def roughen(self, relief: float):
        """Give undisturbed ground hummocks up to ``relief`` metres high, rills and uneven banks.

        Runs after everything is placed. Graded ground, roads and creek beds keep their shape.
        """
        t, rng = self.terrain, self.rng("relief")
        level = np.zeros(t.dem.shape, bool)
        solid = [p for p in self.placements if p.asset.category not in ("tree", "shrub")]
        built = [box for p in solid for box in (p.box, p.sheet) if box]
        for box in built + self.platforms:
            view = t.window(box.x, box.y, math.hypot(box.hx, box.hy) + 2)
            level[view] |= beyond(box, t.X[view], t.Y[view]) < 1
        away = ndimage.distance_transform_edt(~level, sampling=(t.dy, t.dx)) if level.any() else FAR
        still = smoothstep(0, 2.5, away) * smoothstep(0.8, 3.5, self.road_distance) * smoothstep(0.2, 1.8, t.water_distance)
        still *= (1 - 0.7 * self.wear) * t.inland()  # traffic flattens what it crosses
        spacing = max(t.dx, t.dy)
        groups = smoothstep(-1.2, 1.0, fractal_noise(rng, t.X, t.Y, 19, 2))
        mounds = 0.5 * np.tanh(fractal_noise(rng, t.X, t.Y, max(3.2, 5 * spacing), 2, 0.45))
        slumps = 0.05 * np.tanh(fractal_noise(rng, t.X, t.Y, max(4.5, 5 * spacing), 2)) * (1 - smoothstep(2, 7, t.water_distance))
        # Litter and roots hold the soil under a closed canopy.
        cut = 0.10 * t.rills(rng) * (1 - 0.6 * self.canopy)
        t.dem += still * (relief * lerp(0.4, 1.0, groups) * mounds + slumps - cut)

    def clearance(self) -> np.ndarray:
        """Metres from each cell to ground that must stay free of vegetation."""
        t = self.terrain
        if not self.cleared.any():
            return np.full(t.dem.shape, FAR)
        return ndimage.distance_transform_edt(~self.cleared, sampling=(t.dy, t.dx))


__all__ = ["Anchor", "Placement", "Site", "Variant", "VariantPool"]
