"""Lines that join a place together: power, water, drains, enclosures and washing.

Each router reads what stands on a ``Site`` and adds poles, wires and linears to it. Buildings and roads come first,
because every line starts, ends or turns at one of them. Lengths are metres. Angles are radians from +X toward +Y.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from itertools import pairwise

import numpy as np
import shapely
import shapely.ops
from scipy import sparse
from scipy.sparse.csgraph import dijkstra
from shapely.geometry import LineString, Polygon
from shapely.geometry import Point as Dot

from .catalog.lines import CLOTHES_POST, DYES, LINEARS, OVERHEAD, WASHING, linear_style
from .contract import Hang
from .geometry import FAR, Box, Point, resample, rotate
from .site import Anchor, Placement, Site

BUILDINGS = ("shelter", "dwelling", "civic", "industrial")  # categories that ask for electricity
SPAN = (25.0, 42.0)
EAVE = 0.35  # how far a roof usually stands out past its walls
CORNER = math.radians(12)  # a turn that counts as a corner of a wall
VEHICLE_USES = ("warehouse", "workshop", "courtyard_compound", "farmstead", "yard", "field", "pasture", "orchard")


# Shared geometry ----------------------------------------------------------------


def _xy(thing) -> Point:
    if isinstance(thing, Placement):
        return thing.box.x, thing.box.y
    return float(thing[0]), float(thing[1])


def _street(street) -> tuple[list[Point], float, bool]:
    """Points, width and whether vehicles use it, of a ``StreetEdge``, a road of the site or a ``(points, width)`` pair."""
    if isinstance(street, dict):
        return [tuple(p) for p in street["points_xy"]], street["width_m"], street.get("road_class") != "path"
    if hasattr(street, "points"):
        return list(street.points), street.width_m, street.road_class not in ("path", "track") and street.width_m >= 2.2
    points, width = street
    return [tuple(p) for p in points], width, width >= 2.2


def _boxes(site: Site) -> list[tuple[Placement, Polygon]]:
    return [(p, Polygon(p.box.corners())) for p in site.placements if not p.over and p.asset.structure]


def _intervals(flags: np.ndarray, at: np.ndarray) -> list[tuple[float, float]]:
    """Runs of chainage over which a sampled condition holds."""
    edges = np.flatnonzero(np.diff(np.concatenate([[False], flags, [False]]).astype(int)))
    return [(float(at[a]), float(at[b - 1])) for a, b in zip(edges[::2], edges[1::2])]


def _road_distance(site: Site) -> np.ndarray:
    """With ``FAR`` in place of infinity, to interpolate. It copies the whole grid, so not for every point."""
    return np.minimum(site.road_distance, FAR)


def _crossings(site: Site, line, margin: float = 0.25, closed: bool = False) -> list[tuple[float, float]]:
    """Where a line runs over a road, as chainages."""
    path = resample([*line, line[0]] if closed else line, 0.2)
    at = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(path, axis=0).T))])
    over = site.terrain.sample(_road_distance(site), path[:, 0], path[:, 1]) < margin
    return _intervals(over, at)


def _gaps(intervals: Iterable[tuple[float, float, str]], length: float) -> list[tuple[float, float, str]]:
    """Clipped, sorted intervals. Where two overlap, the one listed first keeps its ground."""
    taken: list[tuple[float, float, str]] = []
    for s0, s1, kind in intervals:
        pieces = [(max(0.0, s0), min(length, s1))]
        for a, b, _ in taken:
            pieces = [q for p, r in pieces for q in ((p, min(r, a - 0.02)), (max(p, b + 0.02), r)) if q[1] - q[0] > 0.15]
        taken += [(round(a, 3), round(b, 3), kind) for a, b in pieces if b - a > 0.15]
    return sorted(taken)


def _standing(site: Site) -> list[tuple[LineString, float]]:
    """The stretches of fence and wall that can be walked into, without their gaps, and half their thickness."""
    out = []
    for line in site.linears:
        if LINEARS[line.kind].group == "conduit":
            continue
        ring = LineString([*line.points, line.points[0]] if line.closed else line.points)
        marks = [0.0, *(s for g in line.gaps for s in (g.s0, g.s1)), ring.length]
        out += [(shapely.ops.substring(ring, a, b), LINEARS[line.kind].half) for a, b in zip(marks[::2], marks[1::2]) if b - a > 0.05]
    return out


def _around(site: Site, a: Point, b: Point, *, clear: float = 0.6, skip: Sequence[Placement] = ()) -> list[Point]:
    """The shortest way from a to b past buildings and through the gaps of walls, turning at their corners."""
    direct = LineString([a, b])
    near = direct.buffer(25 + 0.3 * direct.length)
    houses = [q for p, q in _boxes(site) if not any(p is s for s in skip)]
    things = [(q, 0.0) for q in houses if q.intersects(near)] + [(w, half) for w, half in _standing(site) if w.intersects(near)]
    grown = [q.buffer(half + 0.6 * clear, join_style="mitre", cap_style="square") for q, half in things]
    blocked = shapely.union_all([g for g in grown if not g.contains(Dot(a)) and not g.contains(Dot(b))])
    if blocked.is_empty or not direct.intersects(blocked):
        return [a, b]
    turns = [c for q, half in things for g in [q.buffer(half + clear, join_style="mitre", cap_style="square")] for ring in (g.exterior, *g.interiors) for c in ring.coords[:-1]]
    x0, y0, x1, y1 = site.terrain.bounds
    nodes = np.array([a, b, *((x, y) for x, y in turns if x0 < x < x1 and y0 < y < y1 and not blocked.contains(Dot(x, y)))])
    i, j = np.triu_indices(len(nodes), 1)
    shapely.prepare(blocked)
    # Shapely uses a prepared geometry only as the first argument.
    seen = ~shapely.intersects(blocked, shapely.linestrings(np.stack([nodes[i], nodes[j]], axis=1)))
    run = np.hypot(*(nodes[i] - nodes[j]).T)[seen] + 0.4  # a bend costs a little
    graph = sparse.coo_matrix((run, (i[seen], j[seen])), shape=(len(nodes),) * 2).tocsr()
    cost, back = dijkstra(graph, directed=False, indices=0, return_predecessors=True)
    if not np.isfinite(cost[1]):
        return [a, b]
    chain = [1]
    while chain[-1]:
        chain.append(int(back[chain[-1]]))
    return [(float(x), float(y)) for x, y in nodes[chain[::-1]]]


def _port(p: Placement, toward: Point, out: float = 0.12) -> Point:
    """The point of a footprint's edge nearest to a target, just outside it."""
    b = p.box
    u, v = rotate(toward[0] - b.x, toward[1] - b.y, -math.atan2(b.s, b.c))
    if abs(u) / b.hx > abs(v) / b.hy:
        u, v = math.copysign(b.hx + out, u), float(np.clip(v, -0.7 * b.hy, 0.7 * b.hy))
    else:
        u, v = float(np.clip(u, -0.7 * b.hx, 0.7 * b.hx)), math.copysign(b.hy + out, v)
    return b.x + u * b.c - v * b.s, b.y + u * b.s + v * b.c


def _hold(site: Site, line, half: float, closed: bool = False):
    """Keep later footprints and plants off a wall or drain."""
    points = [*line, line[0]] if closed else list(line)
    for (ax, ay), (bx, by) in pairwise(points):
        run = math.hypot(bx - ax, by - ay)
        if run > 1e-6:
            site.solids.add(Box((ax + bx) / 2, (ay + by) / 2, run / 2, half, (bx - ax) / run, (by - ay) / run))
    path = resample(points, 0.4 * min(site.terrain.dx, site.terrain.dy))
    t = site.terrain
    rows = np.clip(np.rint((t.bounds[3] - path[:, 1]) / t.dy).astype(int), 0, t.dem.shape[0] - 1)
    cols = np.clip(np.rint((path[:, 0] - t.bounds[0]) / t.dx).astype(int), 0, t.dem.shape[1] - 1)
    site.cleared[rows, cols] = True


# Power ---------------------------------------------------------------------------


@dataclass
class PowerNetwork:
    """What was built, by instance ID. ``drops`` and ``unserved`` are indices into the placements that were given."""

    poles: list[int] = field(default_factory=list)
    spans: list[int] = field(default_factory=list)
    transformers: list[int] = field(default_factory=list)
    guys: list[int] = field(default_factory=list)
    drops: dict[int, int] = field(default_factory=dict)
    tapped: dict[int, int] = field(default_factory=dict)  # a building and the one its line comes from
    unserved: list[int] = field(default_factory=list)


@dataclass
class _Pole:
    x: float
    y: float
    street: int
    s: float
    heading: float
    height: float
    main: bool
    links: set[int] = field(default_factory=set)
    drops: int = 0
    id: int = 0

    def at(self, site: Site, kind: str) -> np.ndarray:
        return np.array([self.x, self.y, site.terrain.elevation(self.x, self.y) + self.height - OVERHEAD[kind].below_top_m])


class _Clearance:
    """Tells whether a wire passes over the roofs and roads under it."""

    def __init__(self, site: Site):
        self.site = site
        self.items = _boxes(site)
        self.tree = shapely.STRtree([q for _, q in self.items])
        self.roads = _road_distance(site)

    def roof(self, p: Placement) -> float:
        return p.terrain.elevation(p.x, p.y) + p.lift + p.scale * p.asset.height

    def ok(self, a, b, kind: str, own: Sequence[Placement] = (), roof_gap: float = 0.4) -> bool:
        a, b = np.asarray(a, float), np.asarray(b, float)
        span = math.hypot(*(b - a)[:2])
        t = np.linspace(0, 1, max(3, int(span / 0.5) + 2))
        path = a + t[:, None] * (b - a)
        path[:, 2] -= 4 * OVERHEAD[kind].sag * span * t * (1 - t)
        line = LineString(path[:, :2])
        for k in self.tree.query(line, predicate="intersects"):
            p, q = self.items[k]
            under = shapely.contains_xy(q.buffer(0.3), path[:, 0], path[:, 1])
            if any(p is o for o in own):  # it lands on this one, but does not lie across the roof
                under &= np.minimum(t, 1 - t) * span > 1.0
            if under.any() and path[under, 2].min() < self.roof(p) + roof_gap:
                return False
        over = self.site.terrain.sample(self.roads, path[:, 0], path[:, 1]) < 0
        height = path[:, 2] - self.site.terrain.elevation(path[:, 0], path[:, 1])
        return not (over.any() and height[over].min() < OVERHEAD[kind].over_road_m) and height[1:-1].min() > 1.9


def _free(site: Site, roads: np.ndarray, solids: shapely.STRtree, x: float, y: float) -> bool:
    x0, y0, x1, y1 = site.terrain.bounds
    if not (x0 + 1 < x < x1 - 1 and y0 + 1 < y < y1 - 1):
        return False
    if site.terrain.sample(roads, x, y) < 0.2 or site.terrain.sample(site.terrain.water_distance, x, y) < 0.8:
        return False
    return not len(solids.query(Dot(x, y).buffer(0.32), predicate="intersects"))


def _set_poles(site: Site, streets, rng, informal: bool) -> list[_Pole]:
    """Stand poles on the verge: at both ends of a street, at its bends, and evenly between them."""
    roads, solids = _road_distance(site), shapely.STRtree([q for _, q in _boxes(site)])
    poles: list[_Pole] = []
    for index, street in enumerate(streets):
        points, width, main = _street(street)
        line = LineString(points)
        if line.length < 8:
            continue
        # Bends of more than 25 degrees over twelve metres get a pole of their own.
        at = np.arange(0, line.length + 1e-6, 1.0)
        path = np.array([line.interpolate(s).coords[0] for s in at])
        ahead = np.array([line.interpolate(min(line.length, s + 6)).coords[0] for s in at]) - path
        behind = path - np.array([line.interpolate(max(0, s - 6)).coords[0] for s in at])
        turn = np.abs(np.arctan2(behind[:, 0] * ahead[:, 1] - behind[:, 1] * ahead[:, 0], (behind * ahead).sum(1)))
        stops = [min(1.5, line.length / 4)]
        for k in np.argsort(-turn):
            if turn[k] < math.radians(25):
                break
            if 10 < at[k] < line.length - 10 and all(abs(at[k] - s) > 14 for s in stops):
                stops.append(float(at[k]))
        stops = sorted([*stops, line.length - min(1.5, line.length / 4)])
        spacing = rng.uniform(26, 32) if informal else rng.uniform(31, 38)
        marks = [stops[0]]
        for a, b in pairwise(stops):
            n = max(1, round((b - a) / spacing))
            n = max(n, math.ceil((b - a) / (SPAN[1] - 2)))
            jitter = rng.uniform(-0.09, 0.09, n - 1) * (b - a) / n
            marks += [a + (b - a) * (k + 1) / n + (jitter[k] if k < n - 1 else 0) for k in range(n)]

        def spot(s: float, side: int, out: float, line=line, width=width):
            p, q = (np.array(line.interpolate(float(np.clip(v, 0, line.length))).coords[0]) for v in (s - 1, s + 1))
            d = (q - p) / max(1e-6, math.hypot(*(q - p)))
            x, y = (p + q) / 2 + side * (width / 2 + out) * np.array([-d[1], d[0]])
            return float(x), float(y), math.atan2(d[1], d[0])

        def nearest(s: float, side: int):
            for ds in (0, 1.5, -1.5, 3, -3, 4.5, -4.5, 6.5, -6.5):
                for out in (0.55, 0.9, 0.38):
                    x, y, heading = spot(s + ds, side, out)
                    if _free(site, roads, solids, x, y):
                        return x, y, heading, s + ds
            return None

        # The whole run keeps to one side, whichever has more room.
        runs = {side: [nearest(s, side) for s in marks] for side in (1, -1)}
        side = max(runs, key=lambda k: (sum(r is not None for r in runs[k]), k * (1 if rng.random() < 0.5 else -1)))
        height = float(rng.uniform(8.2, 9.2) if informal else rng.uniform(9.4, 10.6)) - (0 if main else 1.2)
        last = None
        for k, found in enumerate(runs[side]):
            found = found or runs[-side][k]
            if found is None or any(math.hypot(found[0] - p.x, found[1] - p.y) < 7 for p in poles):
                near = min((i for i in range(len(poles)) if found), key=lambda i: math.hypot(found[0] - poles[i].x, found[1] - poles[i].y), default=None)
                if near is not None and last is not None and near != last:  # share the pole of the street it meets
                    poles[near].links.add(last), poles[last].links.add(near)
                last = near if near is not None else last
                continue
            x, y, heading, s = found
            poles.append(_Pole(x, y, index, s, heading, round(height + float(rng.normal(0, 0.15)), 2), main))
            if last is not None and math.hypot(poles[last].x - x, poles[last].y - y) < SPAN[1] + 6:
                poles[last].links.add(len(poles) - 1), poles[-1].links.add(last)
            last = len(poles) - 1
    return poles


def _join(site: Site, poles: list[_Pole], clear: _Clearance):
    """Drop the spans that would hit a roof, then join what is left into one network with the shortest clear spans."""
    for i, p in enumerate(poles):
        for j in [j for j in p.links if j > i]:
            if not clear.ok(p.at(site, "lv"), poles[j].at(site, "lv"), "lv"):
                p.links.discard(j), poles[j].links.discard(i)
    group = list(range(len(poles)))

    def root(i):
        while group[i] != i:
            group[i] = group[group[i]]
            i = group[i]
        return i

    for i, p in enumerate(poles):
        for j in p.links:
            group[root(i)] = root(j)
    pairs = sorted(
        (math.hypot(p.x - q.x, p.y - q.y), i, j) for i, p in enumerate(poles) for j, q in enumerate(poles) if i < j and abs(p.x - q.x) < 50 and abs(p.y - q.y) < 50
    )
    for run, i, j in pairs:
        if run > SPAN[1] + 6 or root(i) == root(j):
            continue
        if clear.ok(poles[i].at(site, "lv"), poles[j].at(site, "lv"), "lv"):
            poles[i].links.add(j), poles[j].links.add(i)
            group[root(i)] = root(j)


def _eaves(p: Placement) -> list[Anchor]:
    """Where a drop can be made fast: a little in from each corner of the eaves, just above them."""
    out = []
    for end in ("front", "rear"):
        a, b = (np.array(p.anchor(f"eave_{end}_{side}")) for side in ("left", "right"))
        run = max(1e-6, math.hypot(*(b - a)[:2]))
        inward = np.array([p.box.x, p.box.y]) - (a + b)[:2] / 2
        inward = inward / max(1e-6, math.hypot(*inward)) * 0.12
        for u in (min(0.6, 0.2 * run) / run, 1 - min(0.6, 0.2 * run) / run):
            q = a + (b - a) * u
            out.append(Anchor(float(q[0] + inward[0]), float(q[1] + inward[1]), float(q[2] + 0.35)))
    return out


def route_power_network(
    site: Site, streets, placements: Sequence[Placement], *, wealth: float = 0.5, informal: bool = False, lights: bool | None = None
) -> PowerNetwork:
    """Bring electricity along the streets and into every building.

    Poles stand 25 to 42 m apart on the verge with their arms across the street. Three wires run at the top of vehicle
    streets, the low-voltage bundle and the telephone cable run below on all of them, and one drop leaves the nearest pole
    for each building. ``informal`` leans the poles, tangles them, and lets a house take its line from a neighbour.
    """
    rng = site.rng("power", len(site.poles))
    streets, clear = list(streets), _Clearance(site)
    net = PowerNetwork()
    poles = _set_poles(site, streets, rng, informal)
    if not poles:
        net.unserved = list(range(len(placements)))
        return net
    _join(site, poles, clear)

    # Drops, nearest buildings first, so that a neighbour further back can tap a house that is already served.
    ends: list[tuple[int, int | None, int | None, Anchor, Anchor | None]] = []  # building, pole, source, its end, source's end
    served: list[int] = []
    wanted = [i for i, p in enumerate(placements) if p.asset.category in BUILDINGS]
    spots = np.array([[p.x, p.y] for p in poles])
    wanted.sort(key=lambda i: float(np.hypot(*(spots - _xy(placements[i])).T).min()))
    reach = 34.0 if informal else 38.0
    for i in wanted:
        p = placements[i]
        eaves = _eaves(p)
        best = None
        for k in np.argsort(np.hypot(*(spots - _xy(p)).T))[:6]:
            top = poles[k].at(site, "service_drop")
            for a in eaves:
                run = math.hypot(a.x - top[0], a.y - top[1])
                if 1.5 < run < reach and (best is None or run + 2.5 * poles[k].drops / 4 < best[0]) and clear.ok(top, a, "service_drop", (p,)):
                    best = (run + 2.5 * poles[k].drops / 4, int(k), None, a, None)
        tap = informal and (best is None or (best[0] > 15 and rng.random() < 0.6))
        if tap:
            for j in served:
                q = placements[j]
                if math.hypot(q.x - p.x, q.y - p.y) > 26:
                    continue
                for a in eaves:
                    for b in _eaves(q):
                        run = math.hypot(a.x - b.x, a.y - b.y)
                        if 0.8 < run < 17 and (best is None or run < best[0]) and clear.ok(b, a, "service_drop", (p, q), 0.15):
                            best = (run, None, j, a, b)
        if best is None:
            net.unserved.append(i)
            continue
        _, k, j, a, b = best
        served.append(i)
        if k is not None:
            poles[k].drops += 1
        ends.append((i, k, j, a, b))

    # A transformer feeds a handful of poles. It goes where most houses hang.
    hosts, uncovered = set(), {i for i, p in enumerate(poles)}
    while uncovered:
        k = max(uncovered, key=lambda i: (poles[i].main, poles[i].drops + 2 * len(poles[i].links), -i))
        hosts.add(k)
        near = {k}
        for _ in range(3):
            near |= {j for i in near for j in poles[i].links}
        uncovered -= near
    lights = wealth > 0.55 if lights is None else lights
    for k, p in enumerate(poles):
        pull = np.zeros(2)
        ways = []
        for j in p.links:
            d = np.array([poles[j].x - p.x, poles[j].y - p.y])
            ways.append(d / math.hypot(*d))
            pull += ways[-1]
        # The arm splits the angle between the two spans.
        way = ways[0] - ways[1] if len(ways) == 2 and math.hypot(*(ways[0] - ways[1])) > 0.4 else np.array([math.cos(p.heading), math.sin(p.heading)])
        arm = math.degrees(math.atan2(way[1], way[0])) + (90 if rng.random() < 0.5 else -90)
        if lights and len(streets) > p.street:  # the lamp hangs over the street
            line = LineString(_street(streets[p.street])[0])
            q = line.interpolate(line.project(Dot(p.x, p.y)))
            if math.cos(math.radians(arm)) * (q.x - p.x) + math.sin(math.radians(arm)) * (q.y - p.y) < 0:
                arm += 180
        equipment = []
        if k in hosts:
            equipment += ["transformer", "cutout"]
            net.transformers.append(len(net.poles))
        if informal and (p.drops >= 3 or rng.random() < 0.45):
            equipment.append("cable_nest")
        if p.drops and rng.random() < (0.12 if informal else 0.25):
            equipment.append("meter")
        if p.main and rng.random() < (0.12 if informal else 0.05):
            equipment.append("loudspeaker")
        if k not in hosts and rng.random() < 0.08:
            equipment.append("dish")
        lean = abs(rng.normal(0, 3.4)) + 0.6 if informal else abs(rng.normal(0, 0.9))
        p.id = site.pole(
            p.x, p.y, p.height, cables=3 if p.main else 0, arm_azimuth_deg=round(arm % 360, 1), equipment=equipment,
            lean_deg=round(float(min(lean, 9.0)), 2), street_lamp=bool(lights and p.main and k % 2 == 0),
        )  # fmt: skip
        net.poles.append(p.id)
        site.solids.add(Box(p.x, p.y, 0.2, 0.2), 0.15)
        p.pull = pull
    net.transformers = [net.poles[k] for k in net.transformers]

    for i, p in enumerate(poles):
        for j in sorted(j for j in p.links if j > i):
            q = poles[j]
            if p.main and q.main:
                net.spans.append(site.span("hv", p.id, q.id, cables=3, cable_radius_m=0.006))
            net.spans.append(site.span("lv", p.id, q.id, cable_radius_m=0.0085))
            if (rng.random() < 0.8 if informal else True) and clear.ok(p.at(site, "telecom"), q.at(site, "telecom"), "telecom"):
                net.spans.append(site.span("telecom", p.id, q.id, cables=2 if informal and rng.random() < 0.5 else 1, cable_radius_m=0.007))
    for i, k, j, a, b in ends:
        net.drops[i] = site.span("service_drop", poles[k].id if k is not None else b, a, cable_radius_m=0.0065)
        if j is not None:
            net.tapped[i] = j

    solids = clear.tree
    for p in poles:  # stays hold a pole against an unbalanced pull
        if math.hypot(*p.pull) < 0.42 or not p.links:
            continue
        away = math.atan2(-p.pull[1], -p.pull[0])
        top = p.at(site, "guy")
        for turn in (0, 0.3, -0.3, 0.6, -0.6, 0.95, -0.95):
            for run in (0.5 * p.height, 0.38 * p.height, 0.28 * p.height):
                x, y = p.x + run * math.cos(away + turn), p.y + run * math.sin(away + turn)
                foot = (x, y, site.terrain.elevation(x, y) + 0.02)
                if _free(site, clear.roads, solids, x, y) and clear.ok(top, foot, "guy") | _over_verge(site, solids, (p.x, p.y), (x, y)):
                    net.guys.append(site.span("guy", p.id, Anchor(*foot)))
                    site.solids.add(Box(x, y, 0.2, 0.2), 0.1)
                    break
            else:
                continue
            break
    return net


def _over_verge(site: Site, solids: shapely.STRtree, a: Point, b: Point) -> bool:
    """Whether the ground from a to b is clear of roads and buildings."""
    return not _crossings(site, [a, b], 0.0) and not len(solids.query(LineString([a, b]), predicate="intersects"))


# Ground runs -----------------------------------------------------------------------


def _lay(site: Site, kind: str, line, **style) -> int:
    """Lay a conduit, with a protected crossing at every road."""
    length = LineString(line).length
    gaps = _gaps([(a - 0.2, b + 0.2, "gate") for a, b in _crossings(site, line)], length)
    return site.linear(kind, line, gaps=[g for g in gaps if g[1] - g[0] > 0.5], **style)


def _spread(line, by: float) -> list[Point]:
    """Shift the middle of a run sideways, so that several from one source do not lie on top of each other."""
    if len(line) < 2 or abs(by) < 1e-6:
        return list(line)
    shifted = LineString(line).offset_curve(by, join_style="mitre")
    if shifted.is_empty or shifted.geom_type != "LineString" or shifted.length < 1:
        return list(line)
    path = list(shifted.coords)
    return [line[0], *path[1:-1], line[-1]] if len(path) > 2 else [line[0], shifted.interpolate(0.3, normalized=True).coords[0], shifted.interpolate(0.7, normalized=True).coords[0], line[-1]]


def route_camp_cables(site: Site, generators: Sequence, consumers: Sequence, *, condition: float = 0.8) -> list[int]:
    """Run armoured cable from the nearest generator to every consumer, with a ramp wherever a road crosses it."""
    if not generators:
        raise ValueError("Camp cables need a generator")
    rng = site.rng("camp_cables", len(site.linears))
    out, leaving = [], {}
    for c in consumers:
        goal = _xy(c)
        k = min(range(len(generators)), key=lambda i: math.dist(_xy(generators[i]), goal))
        g = generators[k]
        ends = [p for p in (g, c) if isinstance(p, Placement)]
        a = _port(g, goal) if isinstance(g, Placement) else _xy(g)
        b = _port(c, a) if isinstance(c, Placement) else goal
        if math.dist(a, b) < 0.8:
            continue
        rank = leaving[k] = leaving.get(k, -1) + 1
        line = _spread(_around(site, a, b, clear=0.7, skip=ends), 0.28 * ((rank + 1) // 2) * (1 if rank % 2 else -1))
        heavy = isinstance(c, Placement) and c.asset.category in ("shelter", "civic", "industrial")
        out.append(_lay(site, "ground_cable", line, condition=condition, cables=int(rng.integers(3, 6) if heavy else rng.integers(1, 3)), diameter_m=0.036 if heavy else 0.024))
    return out


def route_water_pipes(site: Site, tanks: Sequence, taps: Sequence, buildings: Sequence = (), *, condition: float = 0.75) -> list[int]:
    """Lay pipe from the nearest tank to every tap and building that needs water. The last few metres are hose.

    Taps after the first join the pipe that already passes closest to them, so that mains branch.
    """
    if not tanks:
        raise ValueError("Water pipes need a tank")
    rng = site.rng("water", len(site.linears))
    out: list[int] = []
    mains: list[LineString] = []
    goals = sorted([*taps, *buildings], key=lambda g: min(math.dist(_xy(g), _xy(t)) for t in tanks))
    for g in goals:
        goal = _xy(g)
        tank = min(tanks, key=lambda t: math.dist(_xy(t), goal))
        start = _port(tank, goal) if isinstance(tank, Placement) else _xy(tank)
        branch = min(mains, key=lambda m: m.distance(Dot(goal)), default=None)
        if branch is not None and branch.distance(Dot(goal)) < 0.7 * math.dist(start, goal):
            q = branch.interpolate(branch.project(Dot(goal)))
            start = (q.x, q.y)
        end = _port(g, start) if isinstance(g, Placement) else goal
        if math.dist(start, end) < 0.6:
            continue
        line = _around(site, start, end, clear=0.55, skip=[p for p in (tank, g) if isinstance(p, Placement)])
        whole = LineString(line)
        hose = min(whole.length, float(rng.uniform(2.5, 6))) if isinstance(g, Placement) or whole.length < 8 else 0.0
        if whole.length - hose > 3:
            main = shapely.ops.substring(whole, 0, whole.length - hose)
            mains.append(main)
            out.append(_lay(site, "pipe", list(main.coords), condition=condition, diameter_m=0.063 if branch is not None else 0.09, material="blue" if rng.random() < 0.35 else "hdpe"))
        else:
            hose = whole.length
        if hose > 0.5:
            tail = shapely.ops.substring(whole, whole.length - hose, whole.length)
            out.append(_lay(site, "hose", list(tail.coords), condition=condition, diameter_m=0.05, material="blue" if rng.random() < 0.3 else "rubber"))
    return out


def route_drains(
    site: Site, streets, outlet_xy: Point | None = None, *, wealth: float = 0.4, lining: str | None = None, crossings: Sequence[Point] = ()
) -> list[int]:
    """Drain every street along its lower edge, downhill into the next drain and finally into a stream or the outlet.

    The channel lies beside the street where there is room, and otherwise takes a strip of its unpaved edge. A slab
    bridges it at every door and at each of ``crossings``, such as the gates of plots.
    """
    t = site.terrain
    width = 0.32 + 0.16 * wealth
    reach = width / 2 + 0.16
    solids = shapely.STRtree([*(q for _, q in _boxes(site)), *(Dot(p.x, p.y).buffer(0.15) for p in site.poles)])
    ways = [(LineString(points), road, street) for street in streets for points, road, _ in [_street(street)]]
    found = []
    for index, (line, road, street) in enumerate(ways):
        if line.length < 10:
            continue
        paved = getattr(street, "surface", "ground") != "ground" or isinstance(street, dict) and street.get("surface", "ground") != "ground"
        verges = [road / 2 + reach + 0.12] + ([] if paved else [road / 2 - reach])
        others = shapely.union_all([w.buffer(r / 2 + 0.2, cap_style="flat") for k, (w, r, _) in enumerate(ways) if k != index])
        options = []
        for preference, out in enumerate(verges):
            for side in (1, -1):
                edge = line.offset_curve(side * out, join_style="mitre", mitre_limit=2)
                if edge.is_empty:
                    continue
                edge = max(getattr(edge, "geoms", [edge]), key=lambda g: g.length).simplify(0.05)
                path = resample(edge.coords, 0.5)
                x0, y0, x1, y1 = t.bounds
                ok = (path[:, 0] > x0 + 0.5) & (path[:, 0] < x1 - 0.5) & (path[:, 1] > y0 + 0.5) & (path[:, 1] < y1 - 0.5)
                ok &= t.sample(t.water_distance, path[:, 0], path[:, 1]) > 0.6
                hit = solids.query(shapely.points(path), predicate="dwithin", distance=reach)
                ok[np.unique(hit[0])] = False
                runs = [r for r in _intervals(ok, np.arange(len(path))) if r[1] - r[0] >= 12]
                if runs:
                    z = float(np.mean(t.elevation(path[:, 0], path[:, 1])))
                    options.append((sum(b - a for a, b in runs) * 0.5, -preference, -z, path, runs))
        if not options:
            continue
        most = max(o[0] for o in options)
        path, runs = max((o for o in options if o[0] > 0.8 * most), key=lambda o: o[1:3])[3:]
        for a, b in runs:
            run = path[int(a) : int(b) + 1]
            if t.elevation(*run[0]) < t.elevation(*run[-1]):
                run = run[::-1]
            found.append((run, others))
    # The lowest drain finds the outlet, and the others the nearest drain below them.
    found.sort(key=lambda r: t.elevation(*r[0][-1]))
    corridors = shapely.union_all([w.buffer(r / 2 + 0.2, cap_style="flat") for w, r, _ in ways])
    doors = [Dot(p.anchor("door")[:2]) for p, _ in _boxes(site)] + [Dot(c) for c in crossings]
    laid: list[LineString] = []
    out = []
    for run, others in found:
        end = tuple(map(float, run[-1]))
        z = t.elevation(*end)
        goal = None
        for d in sorted(laid, key=lambda d: d.distance(Dot(end))):
            q = d.interpolate(d.project(Dot(end)))
            if math.dist((q.x, q.y), end) > 26:
                break
            if t.elevation(q.x, q.y) < z + 0.15:
                goal = (q.x, q.y)
                break
        if goal is None and outlet_xy is not None and math.dist(end, outlet_xy) < 80 and t.elevation(*outlet_xy) < z + 0.1:
            goal = _xy(outlet_xy)
        if goal is None and outlet_xy is None:
            bank = np.hypot(t.X - end[0], t.Y - end[1]) + 1e3 * ((t.water_distance > 1.6) | (t.water_distance < 0.7) | (t.dem > z))
            near = int(np.argmin(bank))
            if bank.flat[near] < 60:
                goal = float(t.X.flat[near]), float(t.Y.flat[near])
        street_run = LineString(run).simplify(0.06)
        line = [(float(x), float(y)) for x, y in street_run.coords]
        if goal and math.dist(goal, end) > 0.4:
            line += _around(site, line[-1], goal, clear=reach + 0.25)[1:]
        shape = LineString(line)
        laid.append(shape)
        path = resample(line, 0.2)
        at = np.linspace(0, shape.length, len(path))
        under = shapely.contains_xy(others, path[:, 0], path[:, 1]) | ((at > street_run.length + 0.3) & shapely.contains_xy(corridors, path[:, 0], path[:, 1]))
        spans = [(a - 0.2, b + 0.2, "gate") for a, b in _intervals(under, at)]
        steps = sorted(shape.project(d) for d in doors if shape.distance(d) < 2.2)
        spans += [(s - 0.5, s + 0.5, "gate") for s in steps if 0.8 < s < shape.length - 0.8]
        made = lining or ("concrete" if wealth > 0.35 else "stone" if wealth > 0.15 else "earth")
        gaps = [g for g in _gaps(spans, shape.length) if g[1] - g[0] > 0.6]
        out.append(site.linear("drain", line, gaps=gaps, condition=round(0.35 + 0.5 * wealth, 2), lining=made, width_m=round(width, 2),
                               depth_m=round(0.3 + 0.14 * wealth, 2), litter=round(1 - 0.8 * wealth, 2)))  # fmt: skip
        _hold(site, line, reach)
    return out


# Enclosures --------------------------------------------------------------------------


def _ring(polygon) -> list[Point]:
    if isinstance(polygon, Box):
        return polygon.corners()
    if hasattr(polygon, "exterior"):
        polygon = polygon.exterior.coords
    ring = [(float(p[0]), float(p[1])) for p in polygon]
    return ring[:-1] if math.dist(ring[0], ring[-1]) < 1e-3 else ring


def _corner_chainages(line, closed: bool) -> list[float]:
    p = np.array([*line, line[0]] if closed else line)
    s = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(p, axis=0).T))])
    out = [0.0, float(s[-1])]
    for i in range(1, len(p) - 1):
        a, b = p[i] - p[i - 1], p[i + 1] - p[i]
        if abs(math.atan2(a[0] * b[1] - a[1] * b[0], float(a @ b))) > CORNER:
            out.append(float(s[i]))
    return sorted(out)


def _gate(line, closed: bool, gate, width: float) -> tuple[float, float, str]:
    """An opening near a chainage or point, moved clear of the corners."""
    ring = LineString([*line, line[0]] if closed else line)
    if np.ndim(gate) == 0:
        s = float(gate)
    else:
        s = ring.project(Dot(gate[0], gate[1]))
        width = float(gate[2]) if len(gate) > 2 else width
    marks = _corner_chainages(line, closed)
    a, b = next(((a, b) for a, b in pairwise(marks) if a <= s <= b), (0.0, ring.length))
    margin = min(0.6, max(0.05, (b - a) / 6))
    width = min(width, b - a - 2 * margin)
    s = float(np.clip(s, a + margin + width / 2, b - margin - width / 2))
    return s - width / 2, s + width / 2, "gate"


def _fronted(box: Box, path: np.ndarray, reach: float) -> np.ndarray:
    """Which points lie inside a building or squarely in front of one of its sides, within ``reach``."""
    dx, dy = path[:, 0] - box.x, path[:, 1] - box.y
    u, v = np.abs(dx * box.c + dy * box.s), np.abs(dy * box.c - dx * box.s)
    return ((u < box.hx) & (v < box.hy + reach)) | ((u < box.hx + reach) & (v < box.hy))


def _tidy_stubs(gaps, length: float, closed: bool, least: float = 1.3) -> list[tuple[float, float, str]]:
    """Clear the scraps of wall, and the gates without a wall, that are left between two missing stretches."""
    out: list[tuple[float, float, str]] = []
    for gap in gaps:
        _, b, kind = gap
        k = max((i for i, g in enumerate(out) if g[2] == "missing"), default=None)
        if kind == "missing" and k is not None and all(q[0] - p[1] < least for p, q in pairwise([*out[k:], gap])):
            out[k:] = [(out[k][0], b, kind)]
        else:
            out.append(gap)
    if not out:
        return out
    before, after = out[0][0], length - out[-1][1]
    if out[0][2] == "missing" and (before < 0.6 if not closed else out[-1][2] == "missing" and before + after < least):
        out[0] = (0.0, *out[0][1:])
    if out[-1][2] == "missing" and (after < 0.6 if not closed else out[0][0] == 0.0 and before + after < least):
        out[-1] = (out[-1][0], length, "missing")
    return out


def _enclose(site: Site, line, closed: bool, kind: str, gates, gate_width: float, *, open_roads=True, breaches=(), abut=0.0, **fields) -> int:
    """Run a wall along a line. It stops at water and at buildings, which take its place if they come within ``abut``."""
    ring = LineString([*line, line[0]] if closed else line)
    path = resample(ring.coords, 0.2)
    at = np.linspace(0, ring.length, len(path))
    away = site.terrain.sample(site.terrain.water_distance, path[:, 0], path[:, 1]) < 0.3
    for p, footprint in _boxes(site):
        if footprint.distance(ring) <= abut:
            away |= _fronted(p.box, path, abut)
    openings = [(a, b, "missing") for a, b in _intervals(away, at) if b - a > 0.3]
    openings += [_gate(line, closed, g, gate_width) for g in gates]
    openings += [(a, b, "collapsed") for a, b in breaches]
    if open_roads:
        openings += [(a - 0.4, b + 0.4, "gate") for a, b in _crossings(site, ring.coords, 0.0) if b - a > 0.6]
    gaps = [g for g in _gaps(openings, ring.length) if g[2] != "gate" or g[1] - g[0] > 0.7]
    gaps = _tidy_stubs(gaps, ring.length, closed)
    if sum(b - a for a, b, why in gaps if why == "missing") > ring.length - 0.5:
        return 0
    _hold(site, line, LINEARS[kind].half, closed)
    return site.linear(kind, line, closed=closed, gaps=gaps, **fields)


def build_perimeter(
    site: Site, polygon, kind: str, *, gates: Sequence = (), gate_width: float | None = None, condition: float = 0.85,
    height_m: float | None = None, open_roads: bool = True, seed: int | None = None, breaches: Sequence[tuple[float, float]] = (), **style,
) -> int:  # fmt: skip
    """One continuous wall or fence round a compound, field or base, and its instance ID.

    ``polygon`` is a ring of points, a ``Box`` or a shapely polygon. A gate is a chainage, a point ``(x, y)`` or
    ``(x, y, width)``, and lands on the nearest stretch between corners. Roads that cross the line get gates unless
    ``open_roads`` is off. ``breaches`` are collapsed stretches in metres along the line.
    """
    if kind not in LINEARS:
        raise ValueError(f"No linear kind {kind}; choose from {', '.join(LINEARS)}")
    line = _ring(polygon)
    if not Polygon(line).exterior.is_ccw:
        line = line[::-1]
    return _enclose(site, line, True, kind, gates, gate_width or LINEARS[kind].gate_m, open_roads=open_roads, breaches=breaches,
                    condition=condition, height_m=height_m, seed=seed, **style)  # fmt: skip


def build_parcel_walls(site: Site, parcels: Sequence, *, wealth: float = 0.5) -> list[int]:
    """Wall every plot that has one. Neighbours share the wall on their common boundary, and every plot keeps its gate."""
    rng = site.rng("parcel_walls", len(site.linears))
    walled = sorted((p for p in parcels if p.has_wall and p.wall_kind), key=lambda p: -p.wealth)
    built = None
    out = []
    for p in walled:
        ring = shapely.set_precision(p.polygon.normalize().exterior, 1e-3)
        left = ring if built is None else shapely.difference(ring, built, grid_size=1e-3)
        built = ring if built is None else shapely.union(built, ring, grid_size=1e-3)
        merged = shapely.ops.linemerge(left) if left.geom_type == "MultiLineString" else left
        parts = [g for g in getattr(merged, "geoms", [merged]) if g.geom_type in ("LineString", "LinearRing") and g.length > 0.5]
        style = linear_style(p.wall_kind, rng, wealth=0.5 * (p.wealth + wealth), age=p.age)
        kind = LINEARS[p.wall_kind]
        wide = p.use in VEHICLE_USES or (p.wealth > 0.6 and p.frontage_len_m > 9)
        door = min(max(kind.gate_m, 3.2) if wide else min(kind.gate_m, 1.2), 0.5 * p.frontage_len_m)
        gate = Dot(p.access_point)
        for part in parts:
            line = [(float(x), float(y)) for x, y in part.simplify(0.02).coords]
            closed = len(line) > 3 and math.dist(line[0], line[-1]) < 1e-3
            if closed:
                line = line[:-1]
            here = [p.access_point] if part.distance(gate) < 1.5 else []
            made = _enclose(site, line, closed, p.wall_kind, here, door, open_roads=False, abut=0.7, **style)
            if made:
                out.append(made)
    return out


# Washing -----------------------------------------------------------------------------


def _load(rng, start: float, length: float, height) -> list[dict]:
    """Garments along a line, each clear of the next and of the ground. ``height(s)`` is that of the line above it."""
    names = list(WASHING)
    weights = np.array([1.6, 2.2, 1.6, 0.9, 1.5, 0.9, 0.9, 0.7, 0.5, 0.8, 0.7, 0.9])
    # A household's washing keeps to a few colours, with whites among them.
    wardrobe = [DYES[k] for k in rng.choice(len(DYES), 5, replace=False)] + [DYES[0]]
    out, s = [], start + float(rng.uniform(0.1, 0.4))
    while s < length - 0.3:
        name = names[int(rng.choice(len(names), p=weights / weights.sum()))]
        width, fall = WASHING[name]
        if s + width > length - 0.2:
            if width <= 0.5:
                break
            name = "socks"
            width, fall = WASHING[name]
            if s + width > length - 0.2:
                break
        if height(s + width / 2) - 1.06 * fall > 0.15:
            tint = np.clip(np.array(wardrobe[int(rng.integers(len(wardrobe)))]) * rng.uniform(0.85, 1.1), 0.02, 1.15)
            out.append({"s": round(s + width / 2, 3), "item": name, "tint": [round(float(c), 3) for c in tint]})
        s += width + float(rng.uniform(0.03, 0.16)) + (float(rng.uniform(0.3, 1.0)) if rng.random() < 0.15 else 0)
    return out


def add_clotheslines(site: Site, placements: Sequence[Placement], rng, *, chance: float = 0.45) -> list[int]:
    """Hang washing across alleys from eave to eave, and in yards from a wall to a post or between two posts."""
    items, roads = _boxes(site), _road_distance(site)
    tree = shapely.STRtree([q for _, q in items])
    homes = [p for p in placements if p.asset.category in ("dwelling", "shelter")]
    walls = shapely.union_all([wall.buffer(half + 0.3) for wall, half in _standing(site)])
    lines: list[LineString] = []
    out: list[int] = []
    terrain = site.terrain

    def hooks(p: Placement) -> list[np.ndarray]:
        """The corners of the walls. A model that does not give them has its eaves there, which stand out past the walls."""
        out = []
        turn = math.atan2(p.box.s, p.box.c)
        for end in ("front", "rear"):
            for side in ("left", "right"):
                a = p.anchor(f"eave_{end}_{side}")
                x, y = a.x, a.y
                if f"eave_{end}_{side}" not in p.variant.anchors:
                    u, v = rotate(x - p.box.x, y - p.box.y, -turn)
                    u, v = rotate(math.copysign(max(0.0, abs(u) - EAVE), u), math.copysign(max(0.0, abs(v) - EAVE), v), turn)
                    x, y = p.box.x + u, p.box.y + v
                out.append(np.array([x, y, min(a.z - 0.35, terrain.elevation(p.x, p.y) + 2.05)]))
        return out

    def clear(a, b, own=()) -> bool:
        line = LineString([a[:2], b[:2]])
        if walls.intersects(line) or any(line.distance(other) < 1.2 for other in lines):
            return False
        for k in tree.query(line.buffer(0.35), predicate="intersects"):
            p, q = items[k]
            mine = any(p is o for o in own)
            if line.intersection(q.buffer(0.12 if mine else 0.35)).length > (0.6 if mine else 0.0):
                return False
        return not _crossings(site, line.coords, 0.4)

    def hang(a, b, za: float, zb: float, posted: tuple[bool, bool]):
        length = math.dist(a[:2], b[:2])
        sag = OVERHEAD["clothesline"].sag * length

        def height(s):
            t = s / length
            x, y = a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t
            return za + (zb - za) * t - 4 * sag * t * (1 - t) - terrain.elevation(x, y)

        # Clear of a wall that an end is tied to.
        start, stop = (0.15 if on_post else 0.65 for on_post in posted)
        load = _load(rng, start, length - stop + 0.1, height)
        return load if len(load) >= 2 else None

    def post(x: float, y: float) -> int:
        site.solids.add(Box(x, y, 0.1, 0.1), 0.1)
        return site.pole(x, y, 2.2, material=CLOTHES_POST)

    for p in homes:
        if rng.random() >= chance:
            continue
        mine = hooks(p)
        choices = []
        for q in homes:  # over an alley
            if q is p or math.hypot(q.x - p.x, q.y - p.y) > 22:
                continue
            for b in hooks(q):
                for a in mine:
                    if 2.2 < math.dist(a[:2], b[:2]) < 8.5 and abs(a[2] - b[2]) < 0.7:
                        choices.append((rng.random() * 0.6, a, b, (p, q), 0))
        c, s = p.box.c, p.box.s
        for _ in range(10):  # in the yard, along or square to the house
            length, turn = rng.uniform(3.2, 7.5), rng.integers(4) * math.pi / 2 + rng.normal(0, 0.14)
            d = np.array([c * math.cos(turn) - s * math.sin(turn), s * math.cos(turn) + c * math.sin(turn)])
            a = mine[int(rng.integers(4))]
            b = np.array([*(a[:2] + d * length), 0])
            choices.append((0.25 + rng.random(), a, b, (p,), 1))
            u, v = rng.uniform(-1, 1) * (p.box.hx + 3), -(p.box.hy + rng.uniform(1.3, 4.5))
            mid = np.array([p.box.x + u * c - v * s, p.box.y + u * s + v * c])
            choices.append((0.5 + rng.random(), np.array([*(mid - d * length / 2), 0]), np.array([*(mid + d * length / 2), 0]), (), 2))
        for _, a, b, own, posts in sorted(choices, key=lambda choice: choice[0]):
            if posts and not _free(site, roads, tree, *b[:2]) or posts == 2 and not _free(site, roads, tree, *a[:2]) or not clear(a, b, own):
                continue
            # Tied two metres up a post, as OVERHEAD has it.
            za = a[2] if posts < 2 else terrain.elevation(*a[:2]) + 1.95
            zb = b[2] if not posts else terrain.elevation(*b[:2]) + 1.95
            load = hang(a, b, za, zb, (posts == 2, posts > 0))
            if load is None:
                continue
            start = post(*a[:2]) if posts == 2 else Anchor(*map(float, a))
            stop = post(*b[:2]) if posts else Anchor(*map(float, b))
            out.append(site.span("clothesline", start, stop, hangs=[Hang(**h) for h in load]))
            lines.append(LineString([a[:2], b[:2]]))
            break
    return out
