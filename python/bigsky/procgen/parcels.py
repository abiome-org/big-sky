"""Plots: how the ground between streets is divided, reached, used and built on.

Plots are cut from the street inward. Every point of a block belongs to the street it lies nearest, busier streets take
the corners, and lot lines run square to the frontage until they meet the plots behind. Ground too deep for the street
is opened by a passage and a court, so nothing is ever landlocked. Farmland beyond the houses is divided along the
contour, and a field that no road touches gets a track along the headland of its neighbour.

Neighbouring plots share their boundary exactly, so walls and fences can follow it.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field, replace

import numpy as np
import shapely
from scipy import ndimage
from scipy.spatial import Voronoi
from shapely.geometry import LineString, MultiPolygon, Polygon
from shapely.geometry import Point as Dot
from shapely.ops import split, substring

from .geometry import Box, Point, fractal_noise, lerp, smoothstep
from .streets import (
    ARTERIAL,
    COLLECTOR,
    FOOT,
    Block,
    Frontage,
    StreetGraph,
    frontages_along,
)

USES = (
    "shop", "dwelling", "workshop", "courtyard_compound", "civic", "market", "warehouse", "farmstead", "field", "orchard",
    "pasture", "yard", "plaza",
)  # fmt: skip
OPEN = ("field", "orchard", "pasture", "yard", "plaza")  # uses without a building
GRID = 1e-3  # plots are cut on a millimetre grid, so that neighbours keep the same corners


@dataclass
class Parcel:
    """A plot of land.

    ``frontage_edge`` is the street that ``access_point`` lies on or is reached from. ``access_path`` walks from that
    point to the middle of the street, through a court or along a headland where the plot has no street of its own.
    ``facing_yaw`` is the direction from the plot to its street, and ``yaw`` turns an asset's +Y front that way.
    ``party_left`` and ``party_right`` are seen from the street, as in ``StructureParams``. ``build_box`` is the largest
    building the plot takes, or None on open land. ``encroachment`` is how far goods, steps and awnings have taken over
    the edge of the street. ``age`` is 1 for what was there first. A ``common`` plot is a passage, court or track that
    other plots are reached by.
    """

    id: int
    block_id: int
    polygon: Polygon
    frontage_edge: int
    frontage_len_m: float
    depth_m: float
    facing_yaw: float
    access_point: Point
    road_class: str
    use: str
    wealth: float
    age: float
    encroachment: float
    party_left: bool
    party_right: bool
    yard_polygon: Polygon | None
    build_box: Box | None
    has_wall: bool
    wall_kind: str
    access_path: list[Point] = field(default_factory=list)
    rear_edge: int | None = None  # a service alley behind the plot
    zone: str = "mixed"
    common: bool = False

    @property
    def yaw(self) -> float:
        return self.facing_yaw - math.pi / 2


# Rules --------------------------------------------------------------------------


@dataclass(frozen=True)
class Plots:
    """One kind of plot. Pairs are ranges in metres and ``walls`` run from poor to rich."""

    width: tuple[float, float]
    depth: tuple[float, float]
    front: tuple[float, float] = (0.0, 0.4)  # from the street to the building
    side: tuple[float, float] = (0.3, 0.9)  # from a side line that no wall stands on
    back: float = 0.6
    cover: float = 0.7  # the most of a plot that is built on
    party: float = 0.0  # chance that neighbours build against each other
    house: tuple[float, float] = (99.0, 99.0)  # the largest building, across and deep
    walled: float = 0.0
    walls: tuple[str, ...] = ("corrugated_sheet",)


@dataclass(frozen=True)
class ParcelRule:
    """How one kind of place divides its land.

    ``infill`` is the chance that ground behind the plots is opened up. ``reach_m`` is the reach of the settlement along
    its streets, and beyond ``settled`` times that nobody lives. ``fields`` is the size of farmland plots in square metres.
    """

    mode: str
    main: Plots
    lane: Plots
    rear: Plots
    zones: dict[str, Plots] = field(default_factory=dict)
    skip: tuple[str, ...] = ()  # road classes that serve the backs of plots
    through: bool = True  # plots run to the middle of the block and leave no core
    infill: float = 1.0
    fields: tuple[float, float] | None = None
    clock: float = 1.0
    reach_m: float = 100.0
    settled: float = 9.0

    @classmethod
    def for_graph(cls, graph: StreetGraph) -> ParcelRule:
        """The customs of the place a street graph describes, at its age."""
        return cls.of(graph.mode, graph.clock, graph.reach_m)

    @classmethod
    def of(cls, mode: str, clock: float = 0.5, reach_m: float = 100.0) -> ParcelRule:
        if mode not in _RULES:
            raise ValueError(f"No plots are known for growth mode {mode}; choose from {', '.join(_RULES)}")
        rule = replace(_RULES[mode], clock=clock, reach_m=reach_m)
        if mode == "organic_informal":
            # Land is plentiful at first. Heirs and tenants split it later and build over the yards.
            young = lerp(1.35, 1.0, clock)

            def wider(p: Plots, cover: float) -> Plots:
                return replace(p, width=(p.width[0] * young, p.width[1] * young), cover=p.cover * cover)

            rule = replace(rule, main=wider(rule.main, 1.0), lane=wider(rule.lane, lerp(0.8, 1, clock)), rear=wider(rule.rear, lerp(0.75, 1, clock)))
        return rule


_SHANTY_WALLS = ("thorn_brush", "corrugated_sheet", "corrugated_sheet", "mud_wall", "block_wall", "block_wall")
_FARM_WALLS = ("barbed_wire", "split_rail", "split_rail", "stone_wall")
_RULES = {
    "organic_informal": ParcelRule(
        "organic_informal",
        main=Plots((3.4, 6.2), (8, 11), (0.0, 0.3), (0.1, 0.5), 0.5, 0.86, 0.9, (7.5, 10), 0.35, _SHANTY_WALLS),
        lane=Plots((3.8, 7.4), (7.5, 10), (0.0, 0.6), (0.2, 0.8), 0.5, 0.76, 0.72, (7.5, 8), 0.5, _SHANTY_WALLS),
        rear=Plots((4.2, 7.5), (5, 10), (0.2, 0.9), (0.3, 0.9), 0.4, 0.68, 0.45, (7, 7), 0.35, _SHANTY_WALLS),
        through=False,
        settled=1.5,
    ),
    "planned_camp": ParcelRule(
        "planned_camp",
        main=Plots((6.4, 7.6), (9, 14), (1.8, 2.6), (0.9, 1.3), 1.2, 0.45, 0, (5, 7)),
        lane=Plots((6.4, 7.6), (9, 14), (1.8, 2.6), (0.9, 1.3), 1.2, 0.45, 0, (5, 7), 0.12, ("thorn_brush", "corrugated_sheet")),
        rear=Plots((6.4, 7.6), (9, 14), (1.5, 2.2), (0.9, 1.3), 1.2, 0.45, 0, (5, 7)),
        zones={
            "hub": Plots((20, 27), (20, 40), (3, 5), (2.5, 4), 3, 0.45, 0, (18, 12), 0.9, ("chain_link",)),
            "wash": Plots((14, 20), (12, 20), (2.5, 4), (2, 3), 2, 0.4, 0, (12, 6)),
        },
    ),
    "ribbon_village": ParcelRule(
        "ribbon_village",
        main=Plots((18, 34), (32, 52), (4, 11), (2, 5), 6, 0.24, 0.06, (17, 13), 0.75, ("split_rail", "picket", "stone_wall")),
        lane=Plots((30, 52), (38, 60), (7, 18), (4, 9), 8, 0.16, 0, (20, 14), 0.8, _FARM_WALLS),
        rear=Plots((30, 50), (30, 60), (5, 12), (4, 8), 6, 0.16, 0, (20, 14), 0.8, _FARM_WALLS),
        through=False,
        fields=(1800, 6500),
        settled=0.95,
    ),
    "town_grid": ParcelRule(
        "town_grid",
        main=Plots((7, 13), (24, 40), (0.0, 0.2), (0.6, 1.5), 5, 0.72, 0.92, (14, 24)),
        lane=Plots((13.5, 19), (24, 40), (4.5, 8), (1.4, 3), 7, 0.36, 0.05, (15, 13), 0.7, ("privacy_wood", "privacy_wood", "picket")),
        rear=Plots((13, 20), (20, 40), (4, 7), (1.5, 3), 6, 0.35, 0, (14, 12), 0.6, ("privacy_wood",)),
        zones={"civic": Plots((46, 80), (40, 80), (9, 14), (6, 10), 9, 0.42, 0, (44, 34), 0.5, ("chain_link",))},
        skip=("service",),
    ),
    "industrial_yard": ParcelRule(
        "industrial_yard",
        main=Plots((34, 56), (25, 80), (9, 14), (5, 8), 5, 0.5, 0, (48, 34), 0.9, ("chain_link",)),
        lane=Plots((34, 60), (25, 80), (9, 14), (5, 8), 5, 0.5, 0, (52, 36), 0.9, ("chain_link",)),
        rear=Plots((30, 50), (25, 60), (8, 12), (5, 8), 5, 0.5, 0, (44, 30), 0.9, ("chain_link",)),
        zones={"apron": Plots((60, 100), (40, 80), (16, 20), (6, 9), 6, 0.42, 0, (70, 26), 0.9, ("chain_link",))},
    ),
}


# Cutting ------------------------------------------------------------------------


@dataclass
class _Lot:
    """A plot before anyone decides what it is for."""

    polygon: Polygon
    front: list[Point]  # its run of the street, with the plot on the left
    source: Frontage
    spec: Plots
    path: list[Point] = field(default_factory=list)  # through a court or along a track to the edge of the street
    kind: str = "plot"  # plot, common, land or square
    before: _Lot | None = None  # the neighbour in the order of the frontage
    after: _Lot | None = None
    corner: bool = False
    rear: bool = False


@dataclass
class _Side:
    front: Frontage
    spec: Plots
    line: LineString
    rank: tuple
    depth: float
    way: tuple[float, float]  # headings at the start and the end
    claim: Polygon | shapely.Geometry = field(default_factory=Polygon)
    gates: list[tuple[float, float]] = field(default_factory=list)  # chainage and width of each passage


def _parts(shape) -> list[Polygon]:
    return [p for p in shapely.get_parts(shape) if p.geom_type == "Polygon" and p.area > 1e-6]


def _despike(polygon: Polygon) -> Polygon:
    """Drop needles a few centimetres wide, which snapping to the grid can leave on a corner."""
    ring = np.asarray(polygon.exterior.coords)[:-1]
    while len(ring) > 3:
        a, c = np.roll(ring, 1, axis=0) - ring, np.roll(ring, -1, axis=0) - ring
        # Judged by width and not by angle alone, because the far corner of a long plot is sharp as well.
        cross, long = np.abs(a[:, 0] * c[:, 1] - a[:, 1] * c[:, 0]), np.maximum(np.hypot(*a.T), np.hypot(*c.T))
        needle = ((a * c).sum(1) > 0) & (cross < 0.012 * np.hypot(*a.T) * np.hypot(*c.T)) & (cross < 0.03 * long)
        if not needle.any():
            break
        ring = np.delete(ring, int(np.flatnonzero(needle)[0]), axis=0)
    return polygon if len(ring) == len(polygon.exterior.coords) - 1 else Polygon(ring, polygon.interiors)


def _land(shape):
    """A shape without the points, lines and needles that overlays leave where borders only touch."""
    # Where a needle tip touches another border, taking it off would tie a knot in the outline.
    parts = [q if (q := _despike(p)).is_valid else p for p in _parts(shape) if p.area > 1e-3]
    return parts[0] if len(parts) == 1 else MultiPolygon(parts)


def _meet(a, b):
    return _land(shapely.intersection(a, b, grid_size=GRID))


def _less(a, b):
    return _land(shapely.difference(a, b, grid_size=GRID))


def _union(shapes):
    return _land(shapely.union_all(list(shapes), grid_size=GRID))


def _fuse(a: Polygon, b: Polygon) -> Polygon | None:
    """Two neighbours as one plot, or None if they only touch in a point."""
    # Rounding can leave a hairline between two borders, and snapping one to the other closes it.
    for near in (b, shapely.make_valid(shapely.snap(b, a, 0.01))):
        both = max(_parts(_union([a, near])), key=lambda p: p.area)
        if both.area > a.area + 0.95 * b.area:
            return both
    return None


def _cells(points: np.ndarray) -> list[Polygon]:
    """The ground nearest to each point. The outer cells reach far past anything in a block."""
    middle, span = points.mean(0), 40 * (np.ptp(points, axis=0).max() + 50)
    ring = np.arange(12) * math.pi / 6 + 0.1
    guards = middle + span * np.column_stack([np.cos(ring), np.sin(ring)])
    grid = Voronoi(np.vstack([points, guards]), qhull_options="Qbb Qc Qz QJ1e-9" if len(points) < 3 else "Qbb Qc Qz")
    return [Polygon(grid.vertices[grid.regions[r]]).convex_hull for r in grid.point_region[: len(points)]]


def _headings(points, skip: float = 0.0) -> tuple[float, float]:
    """Directions of the first and last two metres of a line, measured ``skip`` metres in from its ends."""
    line = LineString(points)
    skip = min(skip, 0.3 * line.length)
    n = min(2.0, line.length - 2 * skip)
    a, b, c, d = (line.interpolate(s) for s in (skip, skip + n, line.length - skip - n, line.length - skip))
    return math.atan2(b.y - a.y, b.x - a.x), math.atan2(d.y - c.y, d.x - c.x)


def _stretch(points, before: float, after: float, way) -> LineString:
    """A line with straight pieces added at its ends."""
    (x0, y0), (x1, y1) = points[0], points[-1]
    head = [(x0 - before * math.cos(way[0]), y0 - before * math.sin(way[0]))] if before else []
    tail = [(x1 + after * math.cos(way[1]), y1 + after * math.sin(way[1]))] if after else []
    return LineString([*head, *points, *tail])


def _along(line: LineString, polygon) -> LineString | None:
    """The longest run of a line that lies on the edge of a polygon, in the direction of the line."""
    runs = [p for p in shapely.get_parts(shapely.line_merge(line.intersection(polygon.buffer(0.05)))) if p.geom_type == "LineString" and p.length > 0.1]
    if not runs:
        return None
    ends = sorted(line.project(Dot(p)) for p in (max(runs, key=lambda p: p.length).coords[k] for k in (0, -1)))
    return substring(line, *ends)


def _touching(shape, line: LineString):
    """The part of a shape that reaches a line, and what is cut off from it."""
    near = [(shapely.distance(p, line) < 0.05, p) for p in _parts(shape)]
    mine = [p for touches, p in near if touches]
    if not mine:
        return None, [p for _, p in near]
    main = max(mine, key=lambda p: p.area)
    return main, [p for _, p in near if p is not main]


def _deepest(shape, line: LineString) -> float:
    """How far the middle of a frontage's own ground runs back from the street."""
    middle = LineString([line.interpolate(f, normalized=True) for f in (0.35, 0.5, 0.65)])
    x, y, nx, ny = _normal(line, line.length / 2)
    ray = LineString([(x, y), (x + 200 * nx, y + 200 * ny)])
    inside = [p for p in shapely.get_parts(shape.intersection(ray)) if p.distance(middle) < 0.5]
    return max((p.length for p in inside), default=0.0)


def _widths(rng, run: float, span: tuple[float, float]) -> list[float]:
    """Plot widths that fill a run, uneven as real ones are."""
    lo, hi = span
    mean = (lo + hi) / 2
    n = max(1, round(run / mean))
    while n > 1 and run / n < lo * 0.95:
        n -= 1
    w = np.clip(rng.lognormal(0, 0.2, n), 0.72, 1.5)
    return list(w / w.sum() * run)


def _divide(polygon: Polygon, fronts: list[Frontage], specs: list[Plots], rng, *, through: bool, fringe: bool, infill: float,
            rear: Plots | None) -> tuple[list[_Lot], list[Polygon]]:  # fmt: skip
    """Cut a polygon into plots along its frontages. Returns them with the ground that no frontage reaches."""
    thick = shapely.maximum_inscribed_circle(polygon, tolerance=0.3).length
    sides: list[_Side] = []
    roomy = False
    for k, (f, spec) in enumerate(zip(fronts, specs)):
        line = LineString(f.points)
        deep = spec.depth[1]
        # A block with room for a court gets one, and any other is shared out to its middle.
        behind = rear.depth[0] if rear else 0.45 * deep
        if through or thick < 0.8 * spec.depth[0] + behind:
            deep = 4 * thick + 5
        elif rear:
            deep, roomy = min(deep, thick - behind), True
        # A wide kerb turns so slowly that the corner only shows some way back from it.
        sides.append(_Side(f, spec, line, (f.tier, -round(line.length, 2), k), deep, _headings(f.points, 0.5 * spec.width[0])))
    if not sides:
        return [], [polygon]

    # The nearest street to every point of the block.
    samples, owner = [], []
    for k, side in enumerate(sides):
        length = side.line.length
        inset = min(0.05, length / 4)
        at = np.linspace(inset, length - inset, max(2, int(length / 0.8) + 1))
        samples.append(shapely.get_coordinates(shapely.line_interpolate_point(side.line, at)))
        owner.append(np.full(len(at), k))
    cells, owner = _cells(np.concatenate(samples)), np.concatenate(owner)
    nearest = [_meet(_union(cells[i] for i in np.flatnonzero(owner == k)), polygon) for k in range(len(sides))]

    # Where two streets meet, the busier one keeps the corner to the full depth of its plots.
    taken = Polygon()
    for k in sorted(range(len(sides)), key=lambda k: sides[k].rank):
        side = sides[k]
        corners, stretch = [], [0.0, 0.0]
        for j, other in enumerate(sides):
            if j == k or other.rank < side.rank:
                continue
            for end, mine, theirs in ((0, side.line.coords[0], other.line.coords[-1]), (1, side.line.coords[-1], other.line.coords[0])):
                if math.dist(mine, theirs) < 1.0:
                    turn = ((other.way[0] - side.way[1] if end else side.way[0] - other.way[1]) + math.pi) % (2 * math.pi) - math.pi
                    if abs(turn) < 0.45:
                        continue  # one street that goes on past a junction
                    convex = turn > 0
                    corners.append(nearest[j])
                    stretch[end] = 0.7 * min(side.depth, 60) if convex else 0.45 * side.spec.width[0]
        grown = _stretch(side.front.points, *stretch, side.way)
        ground = [_meet(nearest[k], grown.buffer(side.depth, cap_style="flat"))]
        if corners:
            ground.append(_meet(_union(corners), grown.buffer(min(side.depth, side.spec.depth[1], _deepest(nearest[k], side.line) + 0.3), cap_style="flat")))
        claim, _ = _touching(_less(_union(ground), taken), side.line)
        side.claim = claim or Polygon()
        taken = _union([taken, side.claim])
    left = [p for p in _parts(_less(polygon, taken))]
    cores = [p for p in left if p.area > 1.6 * (rear.width[0] * rear.depth[0]) and p.buffer(-1.6).area > 0] if roomy else []
    scraps = [p for p in left if not any(p is c for c in cores)]
    for side in sides:
        # The corner plot of a busier street stands on the end of this one, so its own plots begin behind that.
        kept = _along(side.line, side.claim)
        if kept is None:
            scraps += _parts(side.claim)
            side.claim = Polygon()
        else:
            side.line, side.way = kept, _headings(kept.coords)

    # A passage between two plots opens each core. The quieter street gives up the ground for it.
    doors: list[tuple[Polygon, _Side, float]] = []
    for core in cores:
        offers = []
        for side in sides:
            if side.claim.is_empty or side.line.length < side.spec.width[0] + 2.5 or rng.random() > infill:
                continue
            for s in np.arange(1.5, side.line.length - 1.5, 1.5):
                x, y, nx, ny = _normal(side.line, s)
                reach = side.depth + 0.4
                if core.contains(Dot(x + nx * reach, y + ny * reach)) and all(abs(s - g[0]) > 6 for g in side.gates):
                    middle = abs(s / side.line.length - 0.5)
                    offers.append((-side.front.tier + 1.2 * middle + 0.8 * rng.random(), s, side))
        if offers:
            _, s, side = min(offers, key=lambda o: o[0])
            side.gates.append((float(s), float(rng.uniform(0.9, 1.5) if rear.width[0] < 12 else 3.4)))
            doors.append((core, side, float(s)))
        else:
            scraps.append(core)

    lots: list[_Lot] = []
    passages: dict[tuple[int, float], Polygon] = {}
    for k, side in enumerate(sides):
        if side.claim.is_empty:
            continue
        lots += _slice(side, rng, fringe, passages, scraps, k)
    for core, side, s in doors:
        k = next(i for i, o in enumerate(sides) if o is side)
        passage = passages.get((k, s))
        if passage is None:
            scraps.append(core)
            continue
        more, spare = _court(core, passage, side, s, rear, rng)
        lots += more
        scraps += spare
    return lots, scraps


def _normal(line: LineString, s: float) -> tuple[float, float, float, float]:
    """A point on a frontage and the direction from it into the block."""
    a, b = line.interpolate(max(0, s - 0.6)), line.interpolate(min(line.length, s + 0.6))
    p, n = line.interpolate(s), math.dist(a.coords[0], b.coords[0]) or 1.0
    return p.x, p.y, -(b.y - a.y) / n, (b.x - a.x) / n


def _slice(side: _Side, rng, fringe: bool, passages: dict, scraps: list, key: int) -> list[_Lot]:
    """Cut the ground of one frontage square to the street."""
    length = side.line.length
    marks: list[tuple[float, float, str]] = []  # from, to, kind
    at = 0.0
    for s, w in sorted(side.gates) + [(length, 0.0)]:
        a, b = (s - w / 2, s + w / 2) if w else (length, length)
        if a - at > 0.05:
            for width in _widths(rng, a - at, side.spec.width):
                marks.append((at, at + width, "plot"))
                at += width
        if w:
            marks.append((a, b, f"gate {s}"))
        at = b
    # Straight extensions let the plots at the ends run square to the street as well.
    way = side.way
    grown = _stretch(side.line.coords, 30.0, 30.0, way)
    count = max(8, int(length / 0.45))
    inner = np.linspace(length / count / 2, length - length / count / 2, count)
    # Cell borders fall half way between samples, so samples are placed to put them on the lot lines.
    edges = np.array([m[0] for m in marks[1:]])
    if len(edges):
        apart = np.min(np.abs(inner[:, None] - edges[None, :]), axis=1) > 0.14
        inner = np.sort(np.concatenate([inner[apart], edges - 0.1, edges + 0.1]))
    outer = np.arange(1.0, 30.0, 1.5)
    at = np.concatenate([30 - outer[::-1], 30 + inner, 30 + length + outer])
    where = np.concatenate([np.zeros(len(outer)), inner, np.full(len(outer), length)])
    points = shapely.get_coordinates(shapely.line_interpolate_point(grown, at))
    cells = _cells(points)
    group = np.searchsorted([m[1] for m in marks[:-1]], where, side="left") if len(marks) > 1 else np.zeros(len(where), int)
    lots: list[_Lot | None] = []
    for n, (a, b, kind) in enumerate(marks):
        ground = _meet(_union(cells[i] for i in np.flatnonzero(group == n)), side.claim)
        run = substring(side.line, a, b)
        mine, rest = _touching(ground, run)
        scraps += rest
        if mine is None:
            lots.append(None)
            continue
        if kind != "plot":
            passages[key, float(kind.split()[1])] = mine
            lots.append(None)
            continue
        if fringe:
            # Nothing stands behind the outermost plots, so each family fenced in what it wanted.
            deep = run.buffer(rng.uniform(0.74, 1.0) * min(side.spec.depth[1], 0.98 * shapely.hausdorff_distance(mine, run)) + 0.5 * (b - a) ** 2 / 60)
            mine, _ = _touching(_meet(mine, deep), run)
            if mine is None:
                lots.append(None)
                continue
        corner = (n == 0 or n == len(marks) - 1) and mine.area > 0
        lots.append(_Lot(mine, list(run.coords), side.front, side.spec, corner=corner))
    # What is too small to live on goes to the neighbour.
    least = 0.42 * side.spec.width[0] * min(side.spec.depth[0], 40)
    for n, lot in enumerate(lots):
        if lot is None:
            continue
        slim = lot.polygon.buffer(-0.24 * side.spec.width[0]).is_empty
        if not slim and lot.polygon.area >= least and LineString(lot.front).length > 0.45 * side.spec.width[0]:
            continue
        for m in (n - 1, n + 1):
            other = lots[m] if 0 <= m < len(lots) else None
            if other is None:
                continue
            if (both := _fuse(other.polygon, lot.polygon)) is not None:
                first, second = (other, lot) if m < n else (lot, other)
                other.front = [*first.front, *second.front[1:]]
                other.polygon, other.corner = both, other.corner or lot.corner
                lots[n] = None
                break
        else:
            if slim or lot.polygon.area < 0.5 * least:
                scraps.append(lot.polygon)
                lots[n] = None
    for a, b in itertools.pairwise(lots):
        if a is not None and b is not None:
            a.after, b.before = b, a
    return [lot for lot in lots if lot is not None]


def _court(core: Polygon, passage: Polygon, side: _Side, s: float, rear: Plots, rng) -> tuple[list[_Lot], list[Polygon]]:
    """Open the ground behind the plots with a passage and a court, and cut plots around it."""
    x, y, nx, ny = _normal(side.line, s)
    door = (x + nx * (side.depth + 0.2), y + ny * (side.depth + 0.2))
    circle = shapely.maximum_inscribed_circle(core, tolerance=0.3)
    heart, thick = circle.coords[0], circle.length
    rural = rear.width[0] > 12
    way = [(x, y), door]
    frame = shapely.minimum_rotated_rectangle(core)
    ring = list(frame.exterior.coords)
    long = max(range(2), key=lambda k: math.dist(ring[k], ring[k + 1]))
    span = math.dist(ring[long], ring[long + 1])
    reach = 0.55 * span - 0.8 * rear.depth[0]
    if reach > 1.5 and (span > 3.2 * thick or thick < 1.6 * rear.depth[0]):
        # A long or narrow core gets a yard along its length.
        ux, uy = (ring[long + 1][0] - ring[long][0]) / span, (ring[long + 1][1] - ring[long][1]) / span
        axis = LineString([(heart[0] - ux * reach, heart[1] - uy * reach), (heart[0] + ux * reach, heart[1] + uy * reach)]).intersection(core.buffer(-1.2))
        axis = max((p for p in shapely.get_parts(axis) if p.geom_type == "LineString"), key=lambda p: p.length, default=None)
    else:
        axis = None
    lines = [LineString([*way, heart])]
    if axis is not None:
        root = axis.interpolate(axis.project(Dot(door)))
        lines = [LineString([*way, root]), axis]
    half = 2.0 if rural else rng.uniform(0.7, 1.1)
    yard = [line.buffer(half) for line in lines]
    if axis is None:
        yard.append(Dot(heart).buffer(min(0.55 * thick, 6.0 if rural else rng.uniform(2.0, 3.2))))
    court, _ = _touching(_union([passage, _meet(_union(yard), core)]), LineString(side.front.points))
    if court is None or len(_parts(court.buffer(-0.35))) != 1:
        return [], [core, passage]  # nobody could squeeze through
    fronting = replace(side.front, near_m=(min(side.front.near_m) + side.depth,) * 2, tier=FOOT)
    common = _Lot(court, list(substring(side.line, max(0, s - 0.6), min(side.line.length, s + 0.6)).coords), side.front, rear, kind="common")
    lots, scraps = [common], []
    for part in _parts(_less(core, court)):
        fronts = frontages_along(part, [(court, lambda points: replace(fronting, points=points, edge=side.front.edge, road_class="court"))], touch=0.02)
        fronts = [f for f in fronts if f.length_m > 1.6]
        if part.area < 0.5 * rear.width[0] * rear.depth[0] or not fronts:
            scraps.append(part)
            continue
        inner, rest = _divide(part, fronts, [rear] * len(fronts), rng, through=True, fringe=False, infill=0, rear=None)
        for lot in inner:
            lot.rear = True
            at = LineString(lot.front).interpolate(0.5, normalized=True)
            network = shapely.union_all(lines)
            foot = shapely.ops.nearest_points(network, at)[0]
            walk = [(foot.x, foot.y)]
            if axis is not None and axis.distance(foot) < 1e-6 and foot.distance(lines[0]) > 1e-6:
                walk.append(lines[0].coords[-1])
            lot.path = [*walk, door, (x, y)] if foot.distance(LineString(way)) > 1e-6 else [(foot.x, foot.y), (x, y)]
        lots += inner
        scraps += rest
    # A passage that nobody lives on goes back to the plots beside it.
    return (lots, scraps) if len(lots) > 1 else ([], [core, passage])


def _absorb(lots: list[_Lot], scraps: list[Polygon], most: float = math.inf):
    """Give every scrap of up to ``most`` square metres to the plot it shares the longest border with."""
    waiting = [s for s in scraps if 0.01 < s.area < most]
    while waiting:
        left = []
        for scrap in sorted(waiting, key=lambda p: -p.area):
            best, share = None, 0.3
            for lot in lots:
                if lot.kind in ("common", "square") or lot.polygon.distance(scrap) > 0.01:
                    continue
                border = shapely.length(shapely.intersection(lot.polygon.boundary, scrap.boundary.buffer(0.01)))
                if border > share and (merged := _fuse(lot.polygon, scrap)) is not None:
                    best, share, shape = lot, border, merged
            if best is None:
                left.append(scrap)
            else:
                best.polygon = shape
        if len(left) == len(waiting):
            return
        waiting = left


# Farmland -----------------------------------------------------------------------


class _Slope:
    """The lie of the land over tens of metres, which ploughs and hedges follow."""

    def __init__(self, site):
        self.t = t = site.terrain
        spacing = (t.dx + t.dy) / 2
        broad = ndimage.gaussian_filter(t.dem, 9 / spacing, mode="nearest")
        south, self.east = np.gradient(broad, t.dy, t.dx)
        self.north = -south

    def contour(self, x: float, y: float) -> float | None:
        gx, gy = self.t.sample(self.east, x, y), self.t.sample(self.north, x, y)
        return math.atan2(gy, gx) - math.pi / 2 if math.hypot(gx, gy) > 0.015 else None

    def trace(self, start: Point, bearing: float, follow: bool, bounds) -> list[Point]:
        """A hedge line through a point: along the contour, or straight down the slope."""
        x0, y0, x1, y1 = bounds
        halves = []
        for hand in (0.0, math.pi):
            (x, y), way, line = start, bearing + hand, []
            for _ in range(200):
                level = self.contour(x, y)
                if level is not None:
                    want = level + (0 if follow else math.pi / 2)
                    off = (want - way + math.pi / 2) % math.pi - math.pi / 2
                    way += float(np.clip(off, -0.1, 0.1))
                x, y = x + 5 * math.cos(way), y + 5 * math.sin(way)
                line.append((x, y))
                if not (x0 - 6 < x < x1 + 6 and y0 - 6 < y < y1 + 6):
                    break
            halves.append(line)
        return [*halves[1][::-1], start, *halves[0]]


def _fields(land: Polygon, slope: _Slope, size: tuple[float, float], rng, depth: int = 0) -> list[Polygon]:
    """Divide farmland along the contour and down the slope until the fields are of a size to work."""
    target = rng.uniform(*size)
    if land.area < 1.35 * target or depth > 9:
        return [land]
    ring = np.asarray(land.exterior.coords)
    middle = land.centroid
    level = slope.contour(middle.x, middle.y)
    if level is None:
        frame = np.asarray(shapely.minimum_rotated_rectangle(land).exterior.coords)
        run = frame[1:3] - frame[0:2]
        long = run[np.hypot(*run.T).argmax()]
        level = math.atan2(long[1], long[0])
    along = np.ptp(ring @ (math.cos(level), math.sin(level)))
    across = np.ptp(ring @ (-math.sin(level), math.cos(level)))
    for attempt in range(6):
        # Fields are longer along the contour than across it, because that is how they are ploughed.
        follow = across * 1.5 > along
        if attempt >= 3:
            follow = not follow
        shift = rng.uniform(-0.13, 0.13) * (across if follow else along)
        way = level + (math.pi / 2 if follow else 0)
        at = (middle.x + shift * math.cos(way), middle.y + shift * math.sin(way))
        cut = LineString(slope.trace(at, level + (0 if follow else math.pi / 2), follow, land.bounds)).simplify(0.3)
        if not cut.is_simple:
            continue
        halves = _parts(split(land, cut))
        big = [h for h in halves if h.area > 0.3 * size[0]]
        if len(big) < 2:
            continue
        out = []
        for scrap in halves:
            if scrap.area > 0.3 * size[0]:
                continue
            # A corner cut off by the hedge stays with the field it borders.
            k = max(range(len(big)), key=lambda k: shapely.length(shapely.intersection(big[k].boundary, scrap.boundary)))
            big[k] = _fuse(big[k], scrap) or big[k]
        for half in big:
            out += _fields(half, slope, size, rng, depth + 1)
        return out
    return [land]


def _farm(lots: list[_Lot], land: list[Polygon], block: Block, rule: ParcelRule, slope: _Slope, rng) -> list[_Lot]:
    """Add the open land of a block to its plots as fields, and bring a track to each one that has no road."""
    pieces = [f for part in _parts(_union(land)) for f in _fields(part, slope, rule.fields, rng)]
    pieces = [Polygon(shapely.set_precision(p, GRID).exterior) if not p.interiors else shapely.set_precision(p, GRID) for p in pieces]
    pieces = [q for p in pieces for q in _parts(p)]
    least = 0.12 * rule.fields[0]  # what is too small to farm goes to a neighbour
    spare = [p for p in pieces if p.area < least]
    pieces = [p for p in pieces if p.area >= least]
    roads = [f for f in block.frontages if f.tier < FOOT] or block.frontages
    ways = [(LineString(f.points).buffer(0.02), lambda points, f=f: replace(f, points=points)) for f in roads]
    found: dict[int, _Lot] = {}
    served = {lot.source.edge for lot in lots}
    for k, piece in enumerate(pieces):
        fronts = frontages_along(piece, ways, step=1.5, touch=0.08)
        fronts = [f for f in fronts if f.length_m > 4]
        if fronts:
            # Nobody turns a tractor on the main road when there is a lane, and a lane without a gate was opened for this field.
            best = max(fronts, key=lambda f: (f.tier > ARTERIAL and f.length_m > 8, f.edge not in served, f.length_m))
            served.add(best.edge)
            found[k] = _Lot(piece, best.points, best, rule.lane, kind="land")
    tracks: list[_Lot] = []
    waiting = [k for k in range(len(pieces)) if k not in found]
    while waiting:
        offers = []
        for k in waiting:
            for j, host in found.items():
                border = shapely.intersection(pieces[k].boundary, host.polygon.boundary.buffer(0.03))
                if shapely.length(border) < 6:
                    continue
                for ahead, way in _headland(host, border):
                    offers.append((LineString(way).length, k, j, ahead, way))
        if not offers:
            break
        for _, k, j, ahead, way in sorted(offers, key=lambda o: o[:3]):
            host, line = found[j], LineString(way)
            track, _ = _touching(_meet(line.buffer(3.0, cap_style="square"), host.polygon), line)
            rest = _parts(_less(host.polygon, track)) if track is not None else []
            if not rest or max(p.area for p in rest) < 0.5 * host.polygon.area:
                continue
            body = max(rest, key=lambda p: p.area)
            track = max(_parts(_union([track, *(p for p in rest if p is not body)])), key=lambda p: p.area)
            # A track is only a way out if it opens on the road or track that the host is reached by.
            mouth, meets = _along(LineString(host.front), track), _along(line, track)
            if mouth is not None and mouth.length > 1.5 and meets is not None and meets.length > line.length - 1:
                break
        else:
            break
        host.polygon = body
        # The headland runs round the host with the field on one side, and people walk down the middle of it.
        middle = line.offset_curve(1.5 if ahead else -1.5)
        walk = list(max(shapely.get_parts(middle), key=lambda p: p.length).coords)[::-1]
        tracks.append(_Lot(track, list(mouth.coords), host.source, rule.lane, host.path, kind="common"))
        shared = shapely.intersection(pieces[k].boundary, track.buffer(0.03))
        edge = max((p for p in shapely.get_parts(shapely.line_merge(shared)) if p.geom_type == "LineString"), key=lambda p: p.length, default=None)
        if edge is None or edge.length < 1:
            edge = LineString([way[-1], (way[-1][0] + 0.5, way[-1][1])])
        points = _landward(list(edge.coords), pieces[k])
        found[k] = _Lot(pieces[k], points, replace(host.source, points=points, road_class="track"), rule.lane, _onward(walk, host.path), kind="land")
        waiting.remove(k)
        # The host may have lost the ground its own gate opened on.
        _regate(host)
    farm = [*found.values(), *tracks]
    _absorb(farm, [piece for k, piece in enumerate(pieces) if k not in found])
    _absorb(out := [*lots, *farm], spare)
    return out


def _landward(points, polygon: Polygon) -> list[Point]:
    """The points of a border, in the order that has the polygon on the left."""
    line = LineString(points)
    x, y, nx, ny = _normal(line, line.length / 2)
    return points if polygon.distance(Dot(x + 0.3 * nx, y + 0.3 * ny)) < 0.05 else points[::-1]


def _onward(walk: list[Point], path: list[Point]) -> list[Point]:
    """Go on from the end of a walk along a path, joining it where the two are closest and not at its far end."""
    if len(path) < 2:
        return [*walk, *path]
    line = LineString(path)
    return [*walk, *substring(line, line.project(Dot(walk[-1])), line.length).coords]


def _regate(lot: _Lot):
    """Keep the part of a frontage that a plot still has."""
    if (left := _along(LineString(lot.front), lot.polygon)) is not None:
        lot.front = list(left.coords)


def _headland(host: _Lot, border) -> list[tuple[bool, list[Point]]]:
    """The two ways round the edge of a field, from the ends of its frontage to a border, and whether the field is on their left."""
    ring = host.polygon.exterior
    total = ring.length
    ends = [ring.project(Dot(p)) for p in (host.front[0], host.front[-1])]
    spots = [ring.project(shapely.line_interpolate_point(p, 0.5, normalized=True)) for p in shapely.get_parts(border) if p.length > 3]
    ways = []
    ccw = ring.is_ccw
    for spot in spots:
        for k, at in enumerate(ends):
            # The frontage runs counter-clockwise, so the way on from its end does too.
            forward = (k == 1) == ccw
            run = (spot - at) % total if forward else (at - spot) % total
            if run < 2 or run > 0.7 * total:
                continue
            steps = np.linspace(0, run, max(2, int(run / 6) + 1))
            points = [ring.interpolate((at + (d if forward else -d)) % total) for d in steps]
            ways.append((k == 1, [(p.x, p.y) for p in points]))
    return ways


# Use -----------------------------------------------------------------------------


def _lots(block: Block, rule: ParcelRule, site, rng, slope: _Slope | None) -> list[_Lot]:
    """Divide one block."""
    if block.is_plaza:
        best = min(block.frontages, key=lambda f: (f.tier, -f.length_m))
        return [_Lot(block.polygon, best.points, best, rule.main, kind="square")]
    zone = rule.zones.get(block.zone)
    fronts = [f for f in block.frontages if f.road_class not in rule.skip]
    # Passages are too narrow to front a plot while the block has a real street.
    if any(f.tier < FOOT for f in fronts):
        fronts = [f for f in fronts if f.road_class not in ("path", "steps") or f.length_m > 14]
    fronts = fronts or block.frontages

    def spec(f: Frontage) -> Plots:
        return zone or (rule.main if f.tier == ARTERIAL else rule.lane)

    kept = [f for f in fronts if f.length_m > 0.62 * spec(f).width[0]] or [max(fronts, key=lambda f: f.length_m)]

    def cut(fronts: list[Frontage]):
        return _divide(
            block.polygon, fronts, [spec(f) for f in fronts], rng, through=rule.through, fringe=block.is_fringe and rule.fields is None,
            infill=rule.infill, rear=None if rule.fields or rule.through else rule.rear,
        )  # fmt: skip

    lots, scraps = cut(kept)
    if not lots and len(kept) > 1:
        # Plots from every side would be slivers, so the block is held from its busiest street alone.
        lots, scraps = cut([min(kept, key=lambda f: (f.tier, -f.length_m))])
    if rule.fields:
        homes, land = [], list(scraps)
        for lot in lots:
            # Houses gather round the crossroads and thin out along the road. Fields come up to the road between them.
            near = _near(lot)
            lone = smoothstep(0.25, 1.0, near / (rule.settled * rule.reach_m))
            if near < rule.settled * rule.reach_m and rng.random() < lerp(1.0, 0.3, lone):
                homes.append(lot)
            else:
                land.append(lot.polygon)
                for side, back in (("before", "after"), ("after", "before")):
                    if (other := getattr(lot, side)) is not None:
                        setattr(other, back, None)
        lots = _farm(homes, land, block, rule, slope, rng) if land else homes
    else:
        # Beyond the last houses the rest is open hillside that nobody holds. Surveyors left no such ground within a block.
        most = 0.5 if block.is_fringe else math.inf if rule.through else 2.5
        _absorb(lots, scraps, most * rule.lane.width[0] * rule.lane.depth[0])
    return lots


def _near(lot: _Lot) -> float:
    """Metres along the streets from the centre of the settlement to a plot."""
    f = lot.source
    line = LineString(f.points)
    at = line.project(LineString(lot.front).interpolate(0.5, normalized=True)) / max(line.length, 1e-6)
    return float(lerp(*f.near_m, at))


def _tidy(lots: list[_Lot]):
    """Straighten the shared lot lines without opening gaps between neighbours, and end each frontage where its plot does."""
    shapes = shapely.coverage_simplify([lot.polygon for lot in lots], 0.12, simplify_boundary=False)
    for lot, shape in zip(lots, shapes):
        if shape.geom_type == "Polygon" and shape.is_valid and not shape.is_empty:
            lot.polygon = shape
        if lot.kind != "square":
            _regate(lot)


def _fit(polygon: Polygon, origin: Point, way: float, gaps, most: tuple[float, float], cover: float, party) -> Box | None:
    """The largest building that stands on a plot, faces its street and keeps its distance from the lines.

    ``gaps`` are to the previous plot, the next plot, the street and the back.
    """
    c, s = math.cos(way), math.sin(way)
    ring = np.asarray(polygon.exterior.coords) - origin
    u, v = ring @ (c, s), ring @ (-s, c)
    n = 34
    us, vs = np.linspace(u.min(), u.max(), n), np.linspace(max(0.0, v.min()), v.max(), n)
    U, V = np.meshgrid(us, vs)
    body = polygon.buffer(0.02)
    shapely.prepare(body)

    def inside(du, dv):
        a, b = U + du, V + dv
        return shapely.contains_xy(body, origin[0] + a * c - b * s, origin[1] + a * s + b * c)

    before, after, front, back = gaps
    free = inside(-before, 0) & inside(after, 0) & inside(0, back) & inside(0, -front)
    du, dv = us[1] - us[0], vs[1] - vs[0]
    best, score = None, 0.0
    for r in np.flatnonzero(vs <= vs[0] + front + 0.4 * (vs[-1] - vs[0]))[:: 1 if n < 40 else 2]:
        run = np.minimum.accumulate(free[r:], axis=0).sum(0)
        if not run.any():
            continue
        for i in np.flatnonzero(run):
            deep = (np.minimum.accumulate(run[i:]) - 1) * dv
            wide = np.arange(len(deep)) * du
            w, d = np.minimum(wide, most[0]), np.minimum(deep, most[1])
            # People give up depth before they give up frontage, and nobody builds far back without a reason.
            worth = np.maximum(w, 0) ** 1.5 * np.maximum(d, 0) - 0.5 * (vs[r] - front) * w**1.5
            k = int(worth.argmax())
            if worth[k] > score:
                best, score = (us[i], us[i + k], vs[r], deep[k]), float(worth[k])
    if best is None:
        return None
    u0, u1, v0, deep = best
    if u1 - u0 > most[0]:
        spare = u1 - u0 - most[0]
        share = 0.0 if party[0] and not party[1] else 1.0 if party[1] and not party[0] else 0.5
        u0, u1 = u0 + share * spare, u1 - (1 - share) * spare
    wide = u1 - u0
    deep = min(deep, most[1], max(cover * polygon.area / max(wide, 0.1), 0.6 * wide if wide < 8 else 6.0))
    if wide < 1.7 or deep < 1.7:
        return None
    if any(party):
        # The search grid stops short of the lot line. A shared wall stands on it.
        def outside(a: float, b: float) -> float:
            corners = [(origin[0] + u * c - v * s, origin[1] + u * s + v * c) for u, v in ((a, v0), (b, v0), (b, v0 + deep), (a, v0 + deep))]
            return Polygon(corners).difference(polygon).area / ((b - a) * deep)

        for step in (2 * du, du, du / 2, du / 4, du / 8):
            if party[0] and outside(u0 - step, u1) < 0.012:
                u0 -= step
            if party[1] and outside(u0, u1 + step) < 0.012:
                u1 += step
        wide = u1 - u0
    x, y = (u0 + u1) / 2, v0 + deep / 2
    # The first axis of the box is the asset's +X, which runs against the frontage because its front is +Y.
    return Box(float(origin[0] + x * c - y * s), float(origin[1] + x * s + y * c), float(wide / 2), float(deep / 2), -c, -s)


def _neighbourhoods(site) -> tuple[np.ndarray, np.ndarray]:
    """Two broad fields over the tile that make wealth and building dates vary by quarter and not by plot."""
    t = site.terrain
    rng = site.rng("neighbourhoods")
    step = max(1, max(t.dem.shape) // 64)
    grids = [fractal_noise(rng, t.X[::step, ::step], t.Y[::step, ::step], 0.33 * min(t.size), 2) for _ in range(2)]
    shape = t.dem.shape
    r, c = np.meshgrid(*(np.arange(n) / step for n in shape), indexing="ij")
    return tuple(ndimage.map_coordinates(g, [r, c], order=1, mode="nearest") for g in grids)


def _choose_uses(plots: list[dict], rule: ParcelRule, rng):
    """Give each plot the use its place earns: trade where people pass, work at the edge, homes on the quiet lanes."""
    mode = rule.mode
    homes = [p for p in plots if p["lot"].kind == "plot"]
    if not homes:
        return
    area = float(np.median([p["area"] for p in homes]))
    for p in homes:
        lot, front = p["lot"], p["lot"].source
        busy = front.tier == ARTERIAL and not lot.rear
        square = front.road_class == "square"
        c, chance = p["centrality"], rng.random()
        use = "dwelling"
        if mode == "organic_informal":
            if square:
                use = "market" if chance < 0.35 else "shop"
            elif busy and c > 0.3:
                use = "shop" if chance < lerp(0.55, 0.95, c) else "dwelling"
            elif front.tier == COLLECTOR and c > 0.5 and chance < 0.3:
                use = "shop"
            elif front.tier <= COLLECTOR and not lot.rear and c < 0.45 and p["slope"] < 9 and p["area"] > 0.9 * area and chance < 0.3:
                use = "workshop"
            elif p["area"] > 1.55 * area:
                use = "courtyard_compound"
            elif c < 0.25 and p["block"].is_fringe and front.tier > ARTERIAL and chance < 0.3:
                use = "orchard" if chance < 0.12 else "field"
        elif mode == "town_grid":
            if p["block"].zone == "civic":
                use = "civic"
            elif busy:
                use = "shop" if chance < lerp(0.35, 1.1, c) else "workshop" if chance < 0.8 else "dwelling"
            elif lot.corner and front.tier == COLLECTOR and chance < 0.2:
                use = "shop"
        elif mode == "planned_camp":
            use = {"hub": "civic", "wash": "civic"}.get(p["block"].zone, "dwelling")
        elif mode == "industrial_yard":
            use = {"works": "workshop", "apron": "warehouse"}.get(p["block"].zone, "warehouse" if chance < 0.75 else "yard")
        else:
            use = "farmstead" if front.tier > ARTERIAL or c < 0.55 else "dwelling"
        p["use"] = use
    for p in plots:
        if p["lot"].kind == "land":
            # Steep and wet ground is grazed, warm middle slopes carry fruit and the rest is ploughed.
            p["use"] = "pasture" if p["slope"] > 11 or p["wet"] > 0.62 else "orchard" if p["sun"] > 0.52 and rng.random() < 0.3 else "field"
    if mode in ("planned_camp", "industrial_yard"):
        return
    # A place earns a school, a clinic or a church as it grows, on a good plot near the centre.
    wanted = max(1, round(len(homes) / 48)) if mode != "ribbon_village" else 1 + (len(homes) > 14)
    if mode == "town_grid":
        wanted = max(1, len(homes) // 60)
    ranked = sorted((p for p in homes if p["use"] != "civic"), key=lambda p: -(p["centrality"] + 0.4 * min(1.4, p["area"] / area) + 0.05 * p["wealth"]))
    chosen: list[dict] = []
    for p in ranked:
        if len(chosen) == wanted:
            break
        if all(p["block"].id != q["block"].id for q in chosen):
            p["use"] = "civic"
            chosen.append(p)
    if mode == "ribbon_village":
        trade = sorted((p for p in ranked if p["use"] in ("dwelling", "farmstead")), key=lambda p: -p["centrality"])
        for p in trade[: max(1, round(len(homes) / 9))]:
            p["use"] = "shop"


def _settle(lots: list[tuple[Block, _Lot]], rule: ParcelRule, site, rng, streets: dict[int, LineString]) -> list[Parcel]:
    """Decide who holds each plot, what it is for and how much of it is built on."""
    t = site.terrain
    quarter, dates = _neighbourhoods(site)
    plots = []
    for block, lot in lots:
        heart = lot.polygon.representative_point()
        near = _near(lot)
        centrality = math.exp(-near / (0.8 * rule.reach_m))
        # A street is built up outward from its older end, and the edge of the place is always its newest part.
        lag = lerp(0.25, 0.6, rule.clock) * smoothstep(0.2, 1.4, near / rule.reach_m)
        age = np.clip(rule.clock - lot.source.born - lag + 0.10 * t.sample(dates, heart.x, heart.y), 0.02, 1)
        risk = float(smoothstep(12, 3, t.sample(t.water_distance, heart.x, heart.y)) + smoothstep(12, 24, t.sample(t.slope, heart.x, heart.y)))
        wealth = 0.2 + 0.3 * centrality + 0.22 * age + 0.13 * t.sample(quarter, heart.x, heart.y) + 0.08 * (lot.source.tier == ARTERIAL)
        wealth += 0.05 * rng.normal() - 0.12 * risk - 0.08 * lot.rear + {"town_grid": 0.2, "industrial_yard": 0.25, "ribbon_village": 0.15, "planned_camp": -0.15}.get(rule.mode, 0)
        plots.append({
            "lot": lot, "block": block, "area": lot.polygon.area, "centrality": centrality, "age": float(age), "wealth": float(np.clip(wealth, 0.02, 0.98)),
            "slope": t.sample(t.slope, heart.x, heart.y), "wet": t.sample(t.wetness, heart.x, heart.y), "sun": t.sample(t.sun, heart.x, heart.y), "use": "yard",
        })  # fmt: skip
    _choose_uses(plots, rule, rng)
    of = {id(p["lot"]): p for p in plots}
    shared: set[int] = set()  # plots that share a wall with the one after them
    for p in plots:
        lot = p["lot"]
        after = of.get(id(lot.after)) if lot.after is not None else None
        if after is None or p["use"] in OPEN or after["use"] in OPEN or "civic" in (p["use"], after["use"]):
            continue
        bend = abs((_headings(lot.front)[1] - _headings(after["lot"].front)[0] + math.pi) % (2 * math.pi) - math.pi)
        if bend < 0.3 and rng.random() < lot.spec.party * lerp(0.75, 1.08, p["centrality"]):
            shared.add(id(lot))
    out = []
    squares = [block.polygon for block, lot in lots if lot.kind == "square"]
    for p in plots:
        block, lot, spec = p["block"], p["lot"], p["lot"].spec
        front = LineString(lot.front)
        a, b = lot.front[0], lot.front[-1]
        way = math.atan2(b[1] - a[1], b[0] - a[0])
        middle = front.interpolate(0.5, normalized=True)
        party = (lot.before is not None and id(lot.before) in shared, id(lot) in shared)
        box = None
        if p["use"] == "plaza" or lot.kind == "square":
            p["use"] = "plaza"
        elif p["use"] not in OPEN:
            side = [0.0 if shares else float(rng.uniform(*spec.side)) for shares in party]
            setback = float(rng.uniform(*spec.front)) * (0.3 if p["use"] == "shop" else 1.0)
            if rule.mode == "town_grid" and lot.source.tier == ARTERIAL and p["use"] == "dwelling":
                setback = 3.0
            # Small plots keep smaller distances, or no house would fit on them.
            deep, wide = p["area"] / max(front.length, 1.0), front.length
            gaps = (*(min(g, 0.16 * wide) for g in side), min(setback, 0.3 * deep), min(spec.back, 0.22 * deep))
            box = _fit(lot.polygon, a, way, gaps, spec.house, spec.cover, party)
            if box is None:
                p["use"] = "yard" if rule.fields is None else "pasture"
        walled = rng.random() < spec.walled * (1.25 if p["use"] in ("courtyard_compound", "farmstead") else 0.7 if p["use"] in ("shop", "market") else 1.0)
        walled |= p["use"] == "courtyard_compound" or lot.kind == "land"
        walled &= not (lot.kind in ("common", "square"))
        rung = p["wealth"] * len(spec.walls) + rng.normal(0, 0.7)
        kind = spec.walls[int(np.clip(rung, 0, len(spec.walls) - 1))] if walled else "none"
        door = middle
        if box is not None and lot.kind == "plot":
            at = front.project(Dot(box.x, box.y)) + rng.uniform(-0.18, 0.18) * min(2 * box.hx, front.length)
            clear = min(0.8, front.length / 2)  # a door needs its jambs, even next to a corner
            door = front.interpolate(float(np.clip(at, clear, front.length - clear)))
        gate = (round(door.x, 3), round(door.y, 3))
        path = _onward([gate], lot.path)
        if not lot.path and lot.source.road_class == "square" and squares:
            heart = min(squares, key=lambda q: q.distance(door)).centroid
            path.append((heart.x, heart.y))
        if lot.source.edge in streets:
            line = streets[lot.source.edge]
            foot = line.interpolate(line.project(Dot(path[-1])))
            path.append((foot.x, foot.y))
        rear = next((f.edge for f in block.frontages if f.road_class in rule.skip and LineString(f.points).distance(lot.polygon) < 0.05), None)
        yard = None
        if box is not None:
            open_ground = _parts(lot.polygon.difference(Polygon(box.corners()).buffer(0.15, join_style="mitre")))
            yard = max(open_ground, key=lambda q: q.area, default=None)
        elif p["use"] in ("yard", "field", "orchard", "pasture"):
            yard = lot.polygon
        reach = np.asarray(lot.polygon.exterior.coords) - a
        crowd = {"organic_informal": 0.75, "planned_camp": 0.35, "town_grid": 0.08, "ribbon_village": 0.1, "industrial_yard": 0.15}[rule.mode]
        spill = crowd * lerp(0.3, 1.0, p["centrality"]) * lerp(0.5, 1.2, rule.clock) * rng.uniform(0.4, 1.25) * (1.3 if p["use"] in ("shop", "market") else 1.0)
        out.append(Parcel(
            id=len(out), block_id=block.id, polygon=lot.polygon, frontage_edge=lot.source.edge, frontage_len_m=float(front.length),
            depth_m=float(max(0.0, (reach @ (-math.sin(way), math.cos(way))).max())),
            facing_yaw=(way - math.pi / 2 + math.pi) % (2 * math.pi) - math.pi, access_point=gate, road_class=lot.source.road_class,
            use=p["use"], wealth=p["wealth"], age=p["age"], encroachment=float(np.clip(spill, 0, 1)) if p["use"] not in OPEN else 0.0,
            party_left=party[0] and box is not None, party_right=party[1] and box is not None, yard_polygon=yard, build_box=box,
            has_wall=bool(walled), wall_kind=kind, access_path=path, rear_edge=rear, zone=block.zone, common=lot.kind == "common",
        ))  # fmt: skip
    # Where the lot line runs askew or one house is narrower, the walls stand apart and each needs its own.
    at = {id(p["lot"]): k for k, p in enumerate(plots)}
    for k, p in enumerate(plots):
        if id(p["lot"]) in shared:
            one, two = out[k], out[at[id(p["lot"].after)]]
            if one.build_box is None or two.build_box is None or max(_gap(one.build_box, -1, two.build_box), _gap(two.build_box, 1, one.build_box)) > 0.45:
                one.party_right = two.party_left = False
    return out


def _gap(box: Box, side: int, other: Box) -> float:
    """From the middle of a side wall, on the box's +X (1) or -X (-1) side, to another building."""
    return Dot(box.x + side * box.hx * box.c, box.y + side * box.hx * box.s).distance(Polygon(other.corners()))


def subdivide(block: Block, rule: ParcelRule, site, rng) -> list[Parcel]:
    """Divide one block into plots. Uses are chosen from this block alone, so a whole place wants ``subdivide_graph``.

    A block knows its streets only by their frontages, so ``access_path`` ends at the edge of the street.
    """
    lots = _lots(block, rule, site, rng, _Slope(site) if rule.fields else None)
    _tidy(lots)
    return _settle([(block, lot) for lot in lots], rule, site, rng, {})


def subdivide_graph(graph: StreetGraph, rule: ParcelRule | None, site, rng) -> list[Parcel]:
    """Divide every block of a settlement and settle it as one place. ``rule`` defaults to the customs of its mode."""
    rule = rule or ParcelRule.for_graph(graph)
    slope = _Slope(site) if rule.fields else None
    lots = []
    for block, own in zip(graph.blocks, rng.spawn(len(graph.blocks))):
        cut = _lots(block, rule, site, own, slope)
        _tidy(cut)
        lots += [(block, lot) for lot in cut]
    return _settle(lots, rule, site, rng, {e.id: e.line for e in graph.edges})


__all__ = ["USES", "Parcel", "ParcelRule", "Plots", "subdivide", "subdivide_graph"]
