"""What people leave around the places they use: goods, wear, damp, soot and rubbish.

Every object is there for a reason, so the reason comes first. Water is kept in the shade, washing hangs in the sun, a
stove stands out of the wind, and rubbish ends up down the slope and down the wind in a corner nobody walks through.
``dress`` works out where those places are on the ground at hand and puts the goods of an activity there::

    home = site.place("corrugated_tin_shack", 12, 4, yaw)
    dress(site, Zone.around(home, entrance=(14, 9)), Household(people=6))

Goods are small and may touch a wall or stand under its eaves, so they keep clear of footprints and not of the
clearance around them.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, replace

import numpy as np
import shapely
from shapely.geometry import Point as Dot
from shapely.geometry import Polygon

from .catalog import asset
from .geometry import Box, Point, beyond, overlaps, rotate, smoothstep
from .site import Placement, Site

HALF_PI = math.pi / 2
SIDES = {"front": HALF_PI, "left": 0.0, "rear": -HALF_PI, "right": math.pi}  # headings from a model's own +X
_TOUCH = 0.03  # metres between a thing and the wall it stands against
_WATER = ("communal_tap_stand", "elevated_water_tank_stand", "plastic_water_tanks_pair")
_HOMES = ("shelter", "dwelling")


@dataclass
class Zone:
    """The ground an activity takes up.

    The second axis of ``ground`` points to the street, as the front of a model does. ``entrance`` is where people come
    in from outside, by default the middle of the street side. ``polygon`` narrows the ground to a plot.
    """

    ground: Box
    building: Placement | None = None
    entrance: Point | None = None
    polygon: Polygon | None = None

    @classmethod
    def open(cls, x: float, y: float, yaw: float, width: float, depth: float, **more) -> Zone:
        """Ground without a building, centred on a point."""
        return cls(Box(x, y, width / 2, depth / 2, math.cos(yaw), math.sin(yaw)), **more)

    @classmethod
    def around(cls, building: Placement, front: float = 4.0, side: float = 3.0, rear: float = 3.0, **more) -> Zone:
        """A building with the yard on each side of it, in metres."""
        b = building.box
        dx, dy = rotate(0, (front - rear) / 2, building.yaw)
        return cls(Box(b.x + dx, b.y + dy, b.hx + side, b.hy + (front + rear) / 2, b.c, b.s), building, **more)

    @classmethod
    def of(cls, parcel, building: Placement | None = None) -> Zone:
        """A ``Parcel`` and what was built on it."""
        c, s = math.cos(parcel.yaw), math.sin(parcel.yaw)
        ring = np.asarray(parcel.polygon.exterior.coords)
        u, v = ring @ (c, s), ring @ (-s, c)
        mu, mv = (u.min() + u.max()) / 2, (v.min() + v.max()) / 2
        ground = Box(c * mu - s * mv, s * mu + c * mv, float(np.ptp(u)) / 2, float(np.ptp(v)) / 2, c, s)
        return cls(ground, building, tuple(parcel.access_point), parcel.polygon)

    @property
    def yaw(self) -> float:
        return math.atan2(self.ground.s, self.ground.c)

    @property
    def way_in(self) -> Point:
        return self.entrance or self.at(0, self.ground.hy)

    def at(self, u: float, v: float) -> Point:
        """A point ``u`` metres along the front and ``v`` toward the street from the middle of the ground."""
        dx, dy = rotate(u, v, self.yaw)
        return self.ground.x + dx, self.ground.y + dy

    def holds(self, x: float, y: float) -> bool:
        return bool(beyond(self.ground, x, y) < 1e-6) and (self.polygon is None or shapely.dwithin(self.polygon, Dot(x, y), 0.05))


# Models -------------------------------------------------------------------------


def _pick(rng, *options):
    return options[int(rng.integers(len(options)))]


# What sets the variants of a model apart. Each takes ``(rng, index)`` and returns parameters. Sizes stay within the
# footprints of the catalog.
_MAKERS: dict[str, Callable[[np.random.Generator, int], dict]] = {
    "jerrycan_water_cluster": lambda r, k: {"count": 4 + 2 * (k % 3), "queue": 0},
    "plastic_bucket_basin_set": lambda r, k: {"buckets": 2 + k % 3, "basins": 1 + k % 3},
    "monobloc_chair_table_set": lambda r, k: {"chairs": 2 + k % 3, "table": 1},
    "laundry_tub_drying_rack": lambda r, k: {"load": r.uniform(0.6, 1), "tub": k % 2},
    "doorstep_shoes_sandals": lambda r, k: {"pairs": 2 + k % 4, "mat": k % 2},
    "communal_tap_stand": lambda r, k: {"style": _pick(r, "post", "wall"), "taps": 2 + k % 3},
    "elevated_water_tank_stand": lambda r, k: {"style": _pick(r, "steel", "timber"), "color": _pick(r, "black", "blue", "green")},
    "charcoal_brazier_pots": lambda r, k: {"hearth": 1, "firewood": 1, "lit": k % 2},
    "gas_cylinder_bottles": lambda r, k: {"count": 1 + k % 3},
    "commuter_bicycle_parked": lambda r, k: {"lean": 11, "basket": k % 2},
    "commuter_motorcycle_parked": lambda r, k: {"color": ("red", "black", "blue", "green", "white")[k % 5], "load": float(k % 4 == 3)},
    "wooden_handcart_barrow": lambda r, k: {"load": ("none", "sacks", "crates")[k % 3]},
    "stacked_produce_sacks": lambda r, k: {"count": 6 + 2 * (k % 3), "produce": ("potatoes", "onions", "maize")[k % 3]},
    "stacked_brick_block_pile": lambda r, k: {"kind": ("brick", "block")[k % 2], "left": r.uniform(0.45, 0.95)},
    "dumped_sand_gravel_heap": lambda r, k: {"kind": ("sand", "gravel")[k % 2], "volume": r.uniform(1.5, 2.6), "shovel": float(k < 2)},
    "steel_wheelbarrow_tools": lambda r, k: {"load": ("sand", "none", "bricks")[k % 3]},
    "stacked_wood_pallets": lambda r, k: {"count": 3 + 2 * (k % 4), "leaning": k % 2},
    "steel_fuel_drum_rack": lambda r, k: {"style": "rack", "drums": 2},
    "pit_latrine_privacy_booth": lambda r, k: {"walls": ("sheet", "plank", "tarp")[k % 3], "open": r.uniform(0, 0.45)},
    "coiled_water_hose_reel": lambda r, k: {"style": "coil" if k % 3 == 2 else "cart", "tail": r.uniform(0.6, 1.8)},
    "plastic_water_tanks_pair": lambda r, k: {"color": _pick(r, "black", "blue", "green", "white")},
    "hand_painted_shop_sign": lambda r, k: {"style": ("easel", "post")[k % 2]},
}
# The same models in other roles, each with the footprint it was measured at.
_ROLES: dict[tuple[str, str], tuple[tuple[float, float, float, float], Callable[[np.random.Generator, int], dict]]] = {
    ("communal_tap_stand", "laundry"): (asset("communal_tap_stand").footprint, lambda r, k: {"style": "wall", "taps": 2 + k % 3}),
    ("jerrycan_water_cluster", "queue"): (asset("jerrycan_water_cluster").footprint, lambda r, k: {"count": 4 + k % 2, "queue": 0}),
    ("plastic_bucket_basin_set", "wash"): (asset("plastic_bucket_basin_set").footprint, lambda r, k: {"buckets": 0, "basins": 2}),
    ("dumped_sand_gravel_heap", "small"): ((3.7, 3.7, 0.01, 0.02), lambda r, k: {"kind": ("sand", "gravel")[k % 2], "volume": r.uniform(0.8, 1.3), "shovel": float(k < 2)}),
    ("camouflage_net_canopy", "woodland"): ((8.52, 7.62, -0.01, 0.32), lambda r, k: {"scheme": "woodland"}),
    ("charcoal_brazier_pots", "bare"): ((1.43, 1.39, 0.07, 0.11), lambda r, k: {"hearth": 1, "firewood": 0, "lit": 1}),
    ("steel_fuel_drum_rack", "standing"): ((1.86, 1.24, 0, -0.02), lambda r, k: {"style": "standing", "drums": 3 + k % 3}),
    ("pit_latrine_privacy_booth", "row"): ((1.54, 2.26, 0, 0.3), lambda r, k: {"walls": ("sheet", "plank", "tarp")[k % 3], "open": r.uniform(0, 0.45), "tap": 0}),
    ("sandbag_bunker_revetment", "wall"): ((3.88, 1.51, 0, 0.32), lambda r, k: {"shape": "wall", "length": 3.2, "height": 1.1}),
    ("military_ammo_ration_cases", "loose"): ((1.41, 1.39, 0.05, 0.32), lambda r, k: {"stock": 0.5, "pallet": 0}),
    ("hand_painted_shop_sign", "tyres"): ((1.35, 0.44, -0.02, 0), lambda r, k: {"style": ("easel", "post")[k % 2], "text": "REPAIRS", "second": "BIKE - MOTO"}),
}  # fmt: skip


def _maker(name: str, group: str):
    _, make = _ROLES.get((name, group), (None, _MAKERS.get(name, lambda r, k: {})))

    def variant(rng, k):
        worn = {"age": rng.uniform(0.3, 0.9), "weathering": rng.uniform(0.3, 0.9), "moisture": rng.uniform(0.1, 0.4)}
        return {key: float(v) if isinstance(v, (int, np.floating)) else v for key, v in make(rng, k).items()}, worn

    return variant


def _footprint(name: str, group: str) -> tuple[float, float, float, float]:
    size, _ = _ROLES.get((name, group), (None, None))
    return size or asset(name).footprint


def _walls(p: Placement) -> Box:
    """The walls of a building, inside the eaves that its footprint takes in."""
    entry = p.asset
    if not entry.supports_structgen:
        return p.box
    # A model without width or depth would be nothing but overhang. Tents have ropes there as well.
    width, depth, *_ = entry.footprint_for({**p.variant.params, "width": 0.0, "depth": 0.0})
    fixed = (width, depth) == p.variant.footprint[:2]
    eaves = (0.3, 0.3) if fixed else (min(max(v / 2, 0), 0.45) for v in (width, depth))
    return p.box._replace(**{k: getattr(p.box, k) - p.scale * e for k, e in zip(("hx", "hy"), eaves)})


# Ground ---------------------------------------------------------------------------


def _raise(site: Site, name: str, x: float, y: float, radius: float, amount: float, along: Point | None = None, stretch: float = 1.0):
    """Lift the wetness, rubbish or soot of the ground around a point. ``along`` draws it out to one side."""
    t = site.terrain
    if getattr(site, name) is None:
        setattr(site, name, np.zeros(t.dem.shape))
    reach = radius * stretch
    view = t.window(x, y, 1.6 * reach)
    dx, dy = t.X[view] - x, t.Y[view] - y
    if along:
        u = dx * along[0] + dy * along[1]
        v = dy * along[0] - dx * along[1]
        r = np.hypot(np.where(u > 0, u / stretch, u), v) / radius
    else:
        r = np.hypot(dx, dy) / radius
    grid = getattr(site, name)
    grid[view] = np.maximum(grid[view], amount * (1 - smoothstep(0.35, 1.25, r + 0.14 * site.fine[view])))


class Dresser:
    """Finds the places an activity needs on one zone, and puts its goods there."""

    def __init__(self, site: Site, zone: Zone, rng: np.random.Generator):
        self.site, self.zone, self.rng = site, zone, rng
        self.placed: list[Placement] = []
        t = site.terrain
        north = -1 if t.georef.get("origin_lat", 45) < 0 else 1
        self.sunward = (-0.5, -0.866 * north)  # the afternoon sun, when shade is worth most
        down = float(site.rng("wind").uniform(0, 2 * math.pi))  # the wind that shaped the trees
        self.downwind = (math.cos(down), math.sin(down))
        g = zone.ground
        a = float(t.sample(t.aspect, g.x, g.y))
        self.downhill = (math.cos(a), math.sin(a))
        self.steep = float(smoothstep(0.5, 5, t.sample(t.slope, g.x, g.y)))

        reach = math.hypot(g.hx, g.hy) + 8
        near = [p for p in site.placements if not p.over and math.hypot(p.box.x - g.x, p.box.y - g.y) < reach + max(p.box.hx, p.box.hy)]
        walls = {p.box: _walls(p) for p in near if p.asset.supports_structgen}
        self.solids = [walls.get(b, b) for b, _ in site.solids.boxes if math.hypot(b.x - g.x, b.y - g.y) < reach + math.hypot(b.hx, b.hy)]
        tall = [walls.get(p.box, p.box) for p in near if p.asset.height > 1.8 and p.asset.category != "tree"]
        self.tall = Box(*np.reshape(tall, (-1, 6)).T[..., None])  # as columns, to measure from all of them at once
        self.crowns = [(p.x, p.y, p.asset.crown_radius * p.scale) for p in near if p.asset.category == "tree"]
        self.home = _walls(zone.building) if zone.building else None
        self.door: Point | None = None
        self.keep: list[Box] = []  # ground that stays open: the doorstep, a queue, the way in
        if zone.building:
            door = zone.building.anchor("door")
            u, _ = self._local(self.home, door.x, door.y)
            dx, dy = rotate(u, self.home.hy, zone.building.yaw)
            self.door = (self.home.x + dx, self.home.y + dy)
            ox, oy = self.toward("front")
            self.keep.append(Box(self.door[0] + 0.75 * ox, self.door[1] + 0.75 * oy, 0.55, 0.75, self.home.c, self.home.s))
            self._open(self.door, zone.way_in)

    def _open(self, a: Point, b: Point, width: float = 0.8):
        """Keep the straight way between two points free."""
        run = math.dist(a, b)
        if run > 0.1:
            self.keep.append(Box((a[0] + b[0]) / 2, (a[1] + b[1]) / 2, run / 2, width / 2, (b[0] - a[0]) / run, (b[1] - a[1]) / run))

    # Causes

    @staticmethod
    def _local(box: Box, x: float, y: float) -> Point:
        dx, dy = x - box.x, y - box.y
        return dx * box.c + dy * box.s, dy * box.c - dx * box.s

    def toward(self, side: str) -> Point:
        """The way out from one side of the building, or of the zone."""
        a = self.zone.yaw + SIDES[side]
        return math.cos(a), math.sin(a)

    def _screened(self, x: float, y: float, way: Point, reach: float) -> bool:
        """Whether something tall stands within reach in a direction."""
        steps = np.arange(0.4, reach, 0.6)
        xs, ys = x + steps * way[0], y + steps * way[1]
        return bool((beyond(self.tall, xs, ys) < 0.05).any())

    def shade(self, x: float, y: float) -> float:
        under = any(math.hypot(x - cx, y - cy) < 0.9 * r for cx, cy, r in self.crowns)
        return float(under or self._screened(x, y, self.sunward, 3.2))

    def lee(self, x: float, y: float) -> float:
        """Shelter from the prevailing wind."""
        return float(self._screened(x, y, (-self.downwind[0], -self.downwind[1]), 4.5))

    def corner(self, x: float, y: float) -> float:
        """How shut in a spot is, from open ground at 0 to a dead end at 1."""
        ways = [(math.cos(a), math.sin(a)) for a in np.arange(8) * math.pi / 4]
        return sum(self._screened(x, y, way, 3.0) for way in ways) / 8

    def fall(self, x: float, y: float, way: Point) -> float:
        """How far a spot lies in a direction across the zone, from -1 to 1."""
        g = self.zone.ground
        return ((x - g.x) * way[0] + (y - g.y) * way[1]) / math.hypot(g.hx, g.hy)

    def side(self, score: Callable[[Point], float], among=("front", "left", "rear", "right")) -> str:
        """The side of the building that suits something best, by the direction it faces."""
        return max(among, key=lambda name: score(self.toward(name)))

    def shady_side(self, among=("front", "left", "right", "rear")) -> str:
        return self.side(lambda o: -(o[0] * self.sunward[0] + o[1] * self.sunward[1]), among)

    # Placing

    def _fits(self, box: Box, gap: float) -> bool:
        t = self.site.terrain
        if not self.site.inside(box) or not all(self.zone.holds(*p) for p in (*box.corners(), (box.x, box.y))):
            return False
        if t.sample(t.water_distance, box.x, box.y) < 0.8 + math.hypot(box.hx, box.hy):
            return False
        return not any(overlaps(box, other, gap) for other in self.solids) and not any(overlaps(box, other) for other in self.keep)

    def _set(self, name: str, x: float, y: float, heading: float, group: str, role: str, use: float, *, gap: float = 0.05,
             over: bool = False, size: int = 5) -> Placement | None:  # fmt: skip
        """Put a model with the middle of its footprint at a point and its front toward ``heading``."""
        site = self.site
        variant = replace(site.pool.draw(name, self.rng, _maker(name, group), group=group, size=size), footprint=_footprint(name, group))
        yaw = heading - HALF_PI
        cx, cy = rotate(*variant.footprint[2:], yaw)
        ox, oy = x - cx, y - cy
        box = site.box(variant, ox, oy, yaw)
        t = site.terrain
        if not over and (not self._fits(box, gap) or t.sample(t.slope, x, y) > asset(name).max_slope_deg):
            return None
        # The clearance around buildings is for other buildings, so ``place`` must not look at it.
        p = site.place(name, ox, oy, yaw, role=role or "goods", variant=variant, over=True)
        if p is None:
            return None
        if not over:
            p.over = False
            site.solids.add(box, p.asset.clearance)
            self.solids.append(box)
        if use:
            site.spread(box, 0.7, wear=use, clear=0.25)
        self.placed.append(p)
        return p

    def against(self, name: str, side: str, near: Point | None = None, *, group: str = "", role: str = "", use: float = 0.6,
                off: float = 0.0) -> Placement | None:  # fmt: skip
        """Stand something with its back to a wall, as close to ``near`` as there is room. ``off`` leaves a gap behind it."""
        if self.home is None:
            return self.settle(name, lambda x, y: 0.0, near=near, group=group, role=role, use=use)
        w, d, *_ = _footprint(name, group)
        home, (ox, oy) = self.home, self.toward(side)
        tx, ty = -oy, ox
        face, half = (home.hy, home.hx) if side in ("front", "rear") else (home.hx, home.hy)
        want = 0.0 if near is None else (near[0] - home.x) * tx + (near[1] - home.y) * ty
        room = max(0.0, half - w / 2 + 0.15)
        spots = np.arange(-room, room + 0.01, 0.25)
        for s in sorted(spots, key=lambda s: abs(s - want)):
            lean = self.rng.uniform(-0.05, 0.05)
            out = face + d / 2 + abs(lean) * w / 2 + _TOUCH + off
            if p := self._set(name, home.x + ox * out + tx * s, home.y + oy * out + ty * s, math.atan2(oy, ox) + lean, group, role, use, gap=0.02):
                return p
        return None

    def settle(self, name: str, score: Callable[[float, float], float], *, near: Point | None = None, scale: float = 2.5,
               heading: float | None = None, group: str = "", role: str = "", use: float = 0.6, tries: int = 70, gap: float = 0.15,
               least: float = -math.inf) -> Placement | None:  # fmt: skip
        """Put something on the best open spot. ``near`` draws it to a point, by a score of 1 that fades over ``scale``."""
        g, rng = self.zone.ground, self.rng
        points = [self.zone.at(*p) for p in rng.uniform(-1, 1, (tries, 2)) * (g.hx, g.hy)]
        if near is not None:
            ring = rng.uniform(0, 1, (tries, 2))
            points += [(near[0] + 1.2 * scale * r * math.cos(a), near[1] + 1.2 * scale * r * math.sin(a)) for r, a in ring * (1, 2 * math.pi)]

        def worth(p):
            pull = 0 if near is None else 1.5 * math.exp(-math.dist(p, near) / scale)
            return pull + score(*p)

        ranked = sorted(((worth(p), p) for p in points if self.zone.holds(*p)), key=lambda q: -q[0])
        for value, (x, y) in ranked:
            if value < least:
                break
            a = heading if heading is not None else math.atan2(self.zone.way_in[1] - y, self.zone.way_in[0] - x)
            if p := self._set(name, x, y, a + rng.uniform(-0.12, 0.12), group, role, use, gap=gap):
                return p
        return None

    def at(self, name: str, u: float, v: float, turn: float = 0.0, **options) -> Placement | None:
        """Put something at a fixed place in the zone, shifted a little where that is taken."""
        for k in range(12):
            r, a = 0.12 * k, 2.4 * k
            x, y = self.zone.at(u + r * math.cos(a), v + r * math.sin(a))
            if p := self._set(name, x, y, self.zone.yaw + HALF_PI + turn, options.get("group", ""), options.get("role", ""), options.get("use", 0.6),
                              over=options.get("over", False), gap=options.get("gap", 0.05)):  # fmt: skip
                return p
        return None

    # Traces

    def walk(self, a: Point, b: Point, width: float = 0.55, wear: float = 0.85):
        """Wear the way people take between two points, around whatever stands in it."""
        line = np.linspace(a, b, max(3, int(math.dist(a, b) / 1.5)))
        run = math.dist(a, b)
        if run < 0.5:
            return
        side = self.rng.uniform(-0.06, 0.06) * run
        bow = side * np.sin(np.linspace(0, math.pi, len(line)))
        nx, ny = -(b[1] - a[1]) / run, (b[0] - a[0]) / run
        line = line + bow[:, None] * (nx, ny)
        inner = line[(np.hypot(*(line - a).T) > 0.8) & (np.hypot(*(line - b).T) > 0.8)]
        built = [p.box for p in self.site.placements if not p.over and p.asset.height > 0.7 and beyond(p.box, *np.mean([a, b], 0)) < run]
        if len(inner) and any((beyond(box, *inner.T) < 0.2).any() for box in built):
            line = self.site.route(a, b, cell=1.5 if max(self.site.terrain.size) < 200 else 3.0)
        self.site.path(line, width, wear)

    def soil(self, x: float, y: float, radius: float, amount: float = 0.45):
        """Oil and soot, which darken the ground alike."""
        self.site.tread(x, y, 1.3 * radius, 0.8)
        _raise(self.site, "burn", x, y, radius, amount)

    def wet(self, x: float, y: float, radius: float = 3.0, amount: float = 0.9):
        """Spilt water, which runs off down the slope."""
        _raise(self.site, "moisture", x, y, radius, amount, self.downhill, 1 + 0.8 * self.steep)

    def litter(self, x: float, y: float, radius: float, amount: float):
        _raise(self.site, "refuse", x, y, radius, amount, self.downwind, 1.4)

    def trail(self, p: Placement | None, goal: Point | None = None, **style):
        if p:
            self.walk((p.box.x, p.box.y), goal or self.door or self.zone.way_in, **style)


def _nearest(site: Site, at: Point, test: Callable[[Placement], bool], reach: float, count: int = 1) -> list[Placement]:
    found = sorted((math.dist(at, (p.x, p.y)), k) for k, p in enumerate(site.placements) if test(p))
    return [site.placements[k] for d, k in found[:count] if d < reach]


# Activities -----------------------------------------------------------------------


@dataclass(frozen=True)
class Household:
    """A home and its yard. ``wealth`` runs from 0 to 1 and buys a motorcycle, a tank and gas."""

    people: int = 5
    wealth: float = 0.35
    cooks_outside: bool = True

    def dress(self, d: Dresser):
        site, zone, rng = d.site, d.zone, d.rng
        door = d.door or zone.way_in
        out = d.toward("front")
        step = (door[0] + 1.1 * out[0], door[1] + 1.1 * out[1])
        # Swept earth in front of the door, and the way to the street and to water.
        site.tread(*step, 1.5 + 0.12 * self.people, 0.85)
        d.walk(step, zone.way_in, 0.7, 0.9)
        for tap in _nearest(site, door, lambda p: p.variant.asset in _WATER[:1], 60):
            d.walk(zone.way_in, (tap.box.x, tap.box.y), 0.5, 0.8)
        # Shoes come off at the threshold, on the side that stays dry and cool.
        cool = d.shady_side(("left", "right"))
        ox, oy = d.toward(cool)
        d.against("doorstep_shoes_sandals", "front", (door[0] + 0.9 * ox, door[1] + 0.9 * oy), role="doorstep", use=0.8)
        # Water keeps in the shade, and empties and basins stay beside it.
        shaded = d.shady_side()
        store = d.against("jerrycan_water_cluster", shaded, door, role="water") or d.settle("jerrycan_water_cluster", d.shade, near=door, role="water")
        spot = (store.box.x, store.box.y) if store else door
        d.against("plastic_bucket_basin_set", shaded, spot, role="water") or d.settle("plastic_bucket_basin_set", d.shade, near=spot, scale=1.8, role="water")
        if store:
            d.wet(*spot, 0.8, 0.45)
        # Cooking wants shelter from the wind, a few steps from the door and clear of the walls.
        if self.cooks_outside:
            stove = d.settle(
                "charcoal_brazier_pots", lambda x, y: 1.2 * d.lee(x, y) + 0.3 * d.shade(x, y), near=step, scale=3.5, role="kitchen", use=0.8, gap=0.45
            )
            if stove:
                d.trail(stove, step, width=0.45)
                d.soil(stove.box.x, stove.box.y, 0.55, 0.5)
        elif self.wealth > 0.3:
            d.against("gas_cylinder_bottles", d.shady_side(("left", "right", "rear")), door, role="kitchen")
        # People sit in the shade, near enough to hear the house.
        d.settle("monobloc_chair_table_set", lambda x, y: 1.3 * d.shade(x, y), near=step, scale=3.0, role="seating", use=0.75, gap=0.3)
        # Washing dries in sun and moving air.
        d.settle("laundry_tub_drying_rack", lambda x, y: 1.4 * (1 - d.shade(x, y)) + 0.4 * (1 - d.lee(x, y)) - 0.4 * d.corner(x, y),
                 near=step, scale=5.0, heading=zone.yaw + HALF_PI, role="laundry", use=0.4, gap=0.3)  # fmt: skip
        # Whatever they ride leans on the house where it can be seen from the door.
        if rng.random() < 0.35 + 0.4 * self.wealth:
            rides = rng.random() < self.wealth
            hot = "left" if cool == "right" else "right"
            ox, oy = d.toward(hot)
            beside = (door[0] + 1.8 * ox, door[1] + 1.8 * oy)
            if rides:
                d.against("commuter_motorcycle_parked", "front", beside, role="ride", off=0.25) or d.against(
                    "commuter_motorcycle_parked", hot, door, role="ride", off=0.25
                )
            else:
                d.against("commuter_bicycle_parked", "front", beside, role="ride") or d.against("commuter_bicycle_parked", hot, door, role="ride")
        if self.wealth > 0.55:
            d.against("elevated_water_tank_stand", d.shady_side(("left", "right", "rear")), role="water", off=0.3)
        # Sweepings go over the edge that the wind and the slope carry them to.
        far = max(((u, v) for u in (-1, 0, 1) for v in (-1, 0)), key=lambda q: _drift(d, *zone.at(0.9 * q[0] * zone.ground.hx, 0.9 * q[1] * zone.ground.hy)))
        x, y = zone.at(0.9 * far[0] * zone.ground.hx, 0.9 * far[1] * zone.ground.hy)
        d.litter(x, y, 1.4, 0.35 + 0.02 * self.people)


def _drift(d: Dresser, x: float, y: float) -> float:
    """How surely rubbish ends up at a spot: down the wind, down the slope, in a corner and away from the way in."""
    away = math.dist((x, y), d.zone.way_in) / (2 * math.hypot(d.zone.ground.hx, d.zone.ground.hy))
    return 0.7 * d.fall(x, y, d.downwind) + 0.9 * d.steep * d.fall(x, y, d.downhill) + 0.8 * d.corner(x, y) + 0.8 * away


@dataclass(frozen=True)
class TapStand:
    """A shared tap: people queue on the street side, wash where the water drains, and walk home with full cans."""

    homes: int = 7  # paths worn to the nearest homes

    def dress(self, d: Dresser):
        site, zone = d.site, d.zone
        # Where standpipes already supply drinking water, give the next court a laundry.
        laundry = any(p.role == "tap" for p in site.placements) and not any(p.role == "washing" for p in site.placements)
        tap = d.at("communal_tap_stand", 0, 0, group="laundry" if laundry else "", role="tap", use=1.0)
        if tap is None:
            return
        x, y = tap.box.x, tap.box.y
        out = d.toward("front")
        d.keep.append(Box(x + 1.3 * out[0], y + 1.3 * out[1], 1.1, 0.7, zone.ground.c, zone.ground.s))
        # Leave the working side open. Larger wall installations serve laundry,
        # while a standpipe drains into gravel beside the collection point.
        wash = tap.variant.params["style"] == "wall"
        side = 1 if d.fall(*zone.at(2, 0), d.downhill) < 0 else -1
        d.settle(
            "jerrycan_water_cluster" if wash else "plastic_bucket_basin_set",
            lambda px, py: 0.0,
            near=zone.at(side * 2.2, 1.6),
            heading=zone.yaw + d.rng.uniform(0, math.pi),
            group="queue" if wash else "wash",
            role="queue",
            use=0.9,
        )
        slab = None
        if wash:
            below = (x + 3.2 * d.downhill[0], y + 3.2 * d.downhill[1])
            slab = d.settle(
                "concrete_washing_slab", lambda px, py: 0.6 * d.fall(px, py, d.downhill), near=below, scale=2.2,
                heading=math.atan2(-d.downhill[1], -d.downhill[0]), role="washing", use=0.9,
            )
            if slab:
                d.walk((slab.box.x, slab.box.y), (x, y), 0.8, 0.95)
                if min(zone.ground.hx, zone.ground.hy) > 6:
                    # Large communal laundries also have room to rinse and dry.
                    for name in ("plastic_bucket_basin_set", "laundry_tub_drying_rack"):
                        item = d.settle(name, lambda x, y: 1 - d.shade(x, y), near=(slab.box.x, slab.box.y), scale=4, role="laundry")
                        d.trail(item, (slab.box.x, slab.box.y))
        else:
            site.tread(*zone.at(-1.35, 0), 1.4, 0.95, gravel=0.73)
            if d.rng.random() < 0.7:
                d.settle("wooden_handcart_barrow", lambda px, py: 0.0, near=zone.at(-side * 2.8, 3.5), role="queue")

        for fixture in (tap, slab):
            if fixture is None:
                continue
            fixture.align, fixture.pad = False, True
            site.terrain.grade(fixture.box, 1.5, 0)
            bx, by = fixture.box.x, fixture.box.y
            site.tread(bx, by, 3.5, 0.95)
            _raise(site, "moisture", bx, by, 3.45, 0.95)
            # Follow the outlet on the negative X side of the kerb, then the natural fall.
            ox, oy = bx - fixture.box.c, by - fixture.box.s
            for i in range(9):
                u, v = rotate(0.65 * i, 0.18 * math.sin(i), math.atan2(*d.downhill[::-1]))
                _raise(site, "moisture", ox + u, oy + v, 0.85 - 0.04 * i, 0.95 - 0.035 * i)
                site.tread(ox + u, oy + v, 0.85, 0.92)
        for home in _nearest(site, (x, y), lambda p: p.asset.category in _HOMES, 70, self.homes):
            door = home.anchor("door")
            d.walk((x, y), (door.x, door.y), 0.6, 0.85)
        d.walk((x, y), zone.way_in, 0.9, 0.95)


@dataclass(frozen=True)
class Shopfront:
    """A shop that spills its goods onto the street."""

    trade: str = "general"  # general, produce or drinks
    signs: bool = True
    handcart: bool = True

    def dress(self, d: Dresser):
        site, zone, rng = d.site, d.zone, d.rng
        door = d.door or zone.at(0, 0)
        out, left, right = d.toward("front"), d.toward("left"), d.toward("right")
        # Customers stand along the whole front, and the apron is worn from there to the street.
        front = d.home or zone.ground
        reach = max(1.2, math.dist(door, zone.way_in) / 2)
        apron = Box(door[0] + reach * out[0], door[1] + reach * out[1], front.hx + 0.6, reach, zone.ground.c, zone.ground.s)
        site.spread(apron, 0.9, wear=0.95, clear=0.3)
        d.walk(door, zone.way_in, 1.2, 1.0)
        # Goods flank the entrance: heavy sacks to one side, things to look at on the other.
        shady, sunny = (left, right) if d.shady_side(("left", "right")) == "left" else (right, left)

        def beside(way, far):
            return door[0] + far * way[0], door[1] + far * way[1]

        if self.trade in ("general", "produce"):
            pile = beside(sunny, 2.2)
            d.against("stacked_produce_sacks", "front", pile, role="stock", use=0.9) or d.settle(
                "stacked_produce_sacks", lambda x, y: 0.0, near=pile, scale=1.5, role="stock", use=0.9
            )
        if self.trade == "produce":
            d.against("wooden_market_crates", "front", beside(shady, 2.2), role="stock", use=0.9)
        else:
            # The gap leaves room for an awning or a shutter over the window.
            d.against("street_shop_goods_rack", "front", beside(shady, 1.7), role="stock", use=0.9, off=0.6)
            d.settle(
                "wooden_market_crates",
                lambda x, y: 0.6 * d.shade(x, y),
                near=beside(shady, 2.6),
                scale=2.0,
                heading=math.atan2(out[1], out[0]),
                role="stock",
                use=0.9,
            )
        if self.signs:
            sign = (door[0] + 2.4 * out[0] + 1.3 * sunny[0], door[1] + 2.4 * out[1] + 1.3 * sunny[1])
            d.settle(
                "hand_painted_shop_sign",
                lambda x, y: 0.0,
                near=sign,
                scale=1.2,
                heading=math.atan2(out[1], out[0]) + rng.uniform(-0.3, 0.3),
                role="sign",
                use=0.9,
            )
        # The owner sits in the shade and watches the street.
        d.settle(
            "monobloc_chair_table_set",
            lambda x, y: 1.1 * d.shade(x, y) + 0.4 * d.fall(x, y, out),
            near=beside(shady, 3.0),
            scale=2.5,
            role="seating",
            use=0.9,
            gap=0.25,
        )
        # Deliveries stop at the edge of the street, side on to it.
        kerb = zone.way_in
        along = zone.yaw
        if self.handcart:
            d.settle(
                "wooden_handcart_barrow",
                lambda x, y: 0.7 * d.fall(x, y, out),
                near=(kerb[0] + 2 * sunny[0], kerb[1] + 2 * sunny[1]),
                scale=2.2,
                heading=along + HALF_PI,
                role="delivery",
                use=0.9,
            )
        d.settle(
            "commuter_motorcycle_parked",
            lambda x, y: 0.7 * d.fall(x, y, out),
            near=(kerb[0] + 2.4 * shady[0], kerb[1] + 2.4 * shady[1]),
            scale=2.2,
            heading=along + HALF_PI,
            role="ride",
            use=0.9,
        )
        if d.home:
            d.against("gas_cylinder_bottles", d.shady_side(("left", "right")), door, role="stock")
        bin_ = d.settle("street_trash_bin_drum", lambda x, y: 0.8 * d.fall(x, y, d.downwind), near=kerb, scale=4.0, role="refuse", use=0.8)
        spot = (bin_.box.x, bin_.box.y) if bin_ else kerb
        d.litter(*spot, 2.2, 0.5)


@dataclass(frozen=True)
class Workshop:
    """Tyres, engines and sheet metal mended in the open."""

    tyres: bool = True

    def dress(self, d: Dresser):
        site, zone = d.site, d.zone
        door = d.door or zone.at(0, 0)
        out = d.toward("front")
        bay = (door[0] + 2.6 * out[0], door[1] + 2.6 * out[1])
        # Work happens on the ground in front of the door, which takes the oil.
        site.tread(*bay, 3.6, 0.95, gravel=0.25)
        d.soil(*bay, 1.5, 0.55)
        d.walk(bay, zone.way_in, 1.6, 0.95)
        if self.tyres:  # the rack is also the advertisement, so it faces the street
            rack = d.settle("roadside_tire_repair_rack", lambda x, y: 0.9 * d.fall(x, y, out), near=(zone.way_in[0] - 1.2 * out[0], zone.way_in[1] - 1.2 * out[1]), scale=3.0,
                            heading=math.atan2(out[1], out[0]), role="work", use=0.95)  # fmt: skip
            if rack:
                d.soil(rack.box.x, rack.box.y, 1.0, 0.35)
        d.settle("commuter_motorcycle_parked", lambda x, y: 0.0, near=bay, scale=1.4, role="work", use=0.95)
        d.settle("commuter_motorcycle_parked", lambda x, y: 0.4 * d.shade(x, y), near=bay, scale=3.0, role="work", use=0.9)
        d.settle(
            "hand_painted_shop_sign",
            lambda x, y: 0.5 * d.fall(x, y, out),
            near=zone.way_in,
            scale=2.0,
            heading=math.atan2(out[1], out[0]),
            group="tyres",
            role="sign",
            use=0.8,
        )
        # Stock leans on the walls, and what is worn out is thrown behind them.
        side = d.shady_side(("left", "right"))
        d.against("stacked_corrugated_sheets", side, door, role="stock")
        d.against("steel_fuel_drum_rack", "right" if side == "left" else "left", door, group="standing", role="stock")
        scrap = d.settle("scrap_tire_pile", lambda x, y: 1.2 * _drift(d, x, y), role="scrap", use=0.7)
        if scrap:
            d.trail(scrap, bay)
        d.settle("steel_wheelbarrow_tools", lambda x, y: 0.0, near=bay, scale=2.6, role="work", use=0.9)
        d.settle("wooden_handcart_barrow", lambda x, y: 0.3 * d.fall(x, y, out), near=bay, scale=4.0, role="work", use=0.8)
        if scrap:
            d.litter(scrap.box.x, scrap.box.y, 1.8, 0.4)


@dataclass(frozen=True)
class GuardPost:
    """A position that watches the way its zone faces, with its stores in cover behind it."""

    net: bool = True
    power: bool = True

    def dress(self, d: Dresser):
        site, zone, g = d.site, d.zone, d.zone.ground
        out = math.atan2(*reversed(d.toward("front")))
        nest = d.at("sandbag_bunker_revetment", 0, g.hy - 1.9, role="position", use=0.95)
        for u, turn in ((-3.9, 0.28), (3.9, -0.28)):  # wings cover the flanks
            d.at("sandbag_bunker_revetment", u, g.hy - 2.4, turn, group="wall", role="position", use=0.8)
        base = (nest.box.x, nest.box.y) if nest else zone.at(0, g.hy - 1.9)
        cover = zone.at(0, g.hy - 6.2)
        site.tread(*zone.at(0, g.hy - 3.6), 2.6, 0.95)
        # Ammunition is within reach of the gun, and rations and water further back, all under the net.
        d.settle(
            "military_ammo_ration_cases",
            lambda x, y: 0.0,
            near=zone.at(1.7, g.hy - 3.9),
            scale=1.0,
            heading=out + math.pi,
            group="loose",
            role="stores",
            use=0.9,
        )
        d.settle("military_ammo_ration_cases", lambda x, y: 0.0, near=zone.at(-1.5, g.hy - 6.4), scale=1.4, heading=out + math.pi, role="stores", use=0.9)
        d.settle("jerrycan_water_cluster", lambda x, y: 0.0, near=zone.at(1.6, g.hy - 7.0), scale=1.4, role="stores", use=0.9)
        d.settle("monobloc_chair_table_set", lambda x, y: 0.0, near=cover, scale=1.6, role="seating", use=0.9)
        if self.net:
            d.at("camouflage_net_canopy", 0, g.hy - 6.0, group="" if site.terrain.archetype == "arid_basin" else "woodland", over=True, role="cover", use=0.0)
        if self.power:
            # The set runs where the wind takes its noise and fumes away from the post.
            power = d.settle(
                "portable_field_generator", lambda x, y: 1.6 * d.fall(x, y, d.downwind) - 0.9 * math.exp(-math.dist((x, y), cover) / 3), role="power", use=0.9
            )
            if power:
                d.soil(power.box.x, power.box.y, 0.9, 0.4)
                d.trail(power, cover)
                site.linear("ground_cable", [(power.box.x, power.box.y), cover, base])
                fuel = d.settle(
                    "steel_fuel_drum_rack",
                    lambda x, y: -1.0 * math.exp(-math.dist((x, y), (power.box.x, power.box.y)) / 1.5),
                    near=(power.box.x, power.box.y),
                    scale=4.0,
                    group="standing",
                    role="fuel",
                    use=0.8,
                )
                d.trail(fuel, (power.box.x, power.box.y))
            d.settle("field_cable_drum_spool", lambda x, y: 0.0, near=(power.box.x, power.box.y) if power else cover, scale=3.0, role="power", use=0.7)
        d.settle("stacked_wood_pallets", lambda x, y: -0.6 * d.fall(x, y, d.toward("front")), role="stores", use=0.7)
        barrel = d.settle("steel_burn_barrel_drum", lambda x, y: 1.4 * d.fall(x, y, d.downwind) + 0.5 * d.corner(x, y), role="refuse", use=0.8)
        if barrel:
            site.scorch(barrel.box.x, barrel.box.y, 0.7, 0.8)
        d.walk(cover, base, 1.0, 0.95)
        d.walk(cover, zone.at(0, -g.hy), 0.9, 0.9)


@dataclass(frozen=True)
class GeneratorFarm:
    """Generator sets in a row, with their fuel held apart from them and cable run to what they feed."""

    units: int = 3
    load: Point | None = None  # where the cables go

    def dress(self, d: Dresser):
        site, zone, g = d.site, d.zone, d.zone.ground
        # Spread stone under the sets soaks up what they drip.
        pad = g._replace(hx=min(g.hx, 1.15 * self.units + 0.6), hy=min(g.hy, 1.8))
        site.spread(pad, 0.7, wear=0.9, gravel=0.85, clear=0.4)
        sets = [d.at("portable_field_generator", 2.3 * (k - (self.units - 1) / 2), 0, role="power", use=0.0) for k in range(self.units)]
        for p in filter(None, sets):
            d.soil(p.box.x, p.box.y, 0.8, 0.55)
            if self.load:
                site.linear("ground_cable", [(p.box.x, p.box.y), zone.at(0, g.hy), self.load])
        middle = zone.at(0, 0)
        far = max((-1, 1), key=lambda s: -d.fall(*zone.at(s * g.hx, 0), d.downwind))  # fuel upwind of hot exhausts
        fuel = d.settle(
            "steel_fuel_drum_rack",
            lambda x, y: 0.0,
            near=zone.at(far * (1.15 * self.units + 2.6), 0),
            scale=2.0,
            heading=zone.yaw + HALF_PI,
            role="fuel",
            use=0.9,
        )
        if fuel:
            d.soil(fuel.box.x, fuel.box.y, 1.0, 0.6)
            d.trail(fuel, middle, width=0.8)
        d.settle("field_cable_drum_spool", lambda x, y: 0.3 * d.fall(x, y, d.toward("front")), near=zone.at(0, 2.6), scale=2.5, role="power")
        for u in (-1.0, 1.0):
            d.at("sandbag_bunker_revetment", 1.8 * u, -2.2, math.pi, group="wall", role="blast", use=0.7)
        d.settle("stacked_wood_pallets", lambda x, y: 0.6 * _drift(d, x, y), role="stores")
        d.walk(middle, zone.way_in, 1.2, 0.9)


@dataclass(frozen=True)
class MotorPool:
    """Bays where vehicles are kept running."""

    def dress(self, d: Dresser):
        site, zone, g = d.site, d.zone, d.zone.ground
        site.spread(g, 1.2, wear=0.9, gravel=0.55, clear=0.3)
        # Oil drips where the vehicles stand.
        parked = [p for p in site.placements if p.asset.category in ("vehicle", "machine") and zone.holds(p.box.x, p.box.y)]
        spots = [(p.box.x, p.box.y) for p in parked] or [zone.at(u * g.hx, 0.2 * g.hy) for u in (-0.5, 0.0, 0.5)]
        for spot in spots:
            d.soil(*spot, d.rng.uniform(0.6, 1.2), d.rng.uniform(0.35, 0.6))
            d.walk(spot, zone.way_in, 2.2, 0.95)
        back = d.toward("rear")
        rear = zone.at(0, -g.hy + 1.6)
        fuel = d.settle("steel_fuel_drum_rack", lambda x, y: 0.9 * d.fall(x, y, back) - d.fall(x, y, d.downwind), role="fuel", use=0.9)
        if fuel:
            d.soil(fuel.box.x, fuel.box.y, 1.1, 0.6)
            d.trail(fuel, spots[0], width=1.0)
        d.settle("scrap_tire_pile", lambda x, y: 0.9 * d.fall(x, y, back) + 0.5 * d.corner(x, y), near=rear, scale=6, role="stock")
        d.settle("steel_wheelbarrow_tools", lambda x, y: 0.0, near=spots[0], scale=3, role="work")
        d.settle("stacked_wood_pallets", lambda x, y: 0.9 * d.fall(x, y, back), role="stock")
        d.settle("field_cable_drum_spool", lambda x, y: 0.7 * d.fall(x, y, back), role="stock")
        d.settle("portable_field_generator", lambda x, y: 0.8 * d.fall(x, y, d.downwind), role="power")
        d.settle("jerrycan_water_cluster", lambda x, y: 0.0, near=spots[-1], scale=3, role="fuel")


@dataclass(frozen=True)
class ConstructionYard:
    """Materials dropped where the lorry could reach, and a worn track from there to the work."""

    def dress(self, d: Dresser):
        site, zone, g = d.site, d.zone, d.zone.ground
        work = d.door or zone.at(0, -0.3 * g.hy)
        gate = zone.way_in
        way = (work[0] - gate[0], work[1] - gate[1])
        tip = (gate[0] + 0.3 * way[0], gate[1] + 0.3 * way[1])
        site.spread(g, 1.0, wear=0.8, clear=0.2)
        size = "" if g.hx * g.hy > 100 else "small"
        heaps = [d.settle("dumped_sand_gravel_heap", lambda x, y: 0.0, near=tip, scale=3.5, group=size, role="material", use=0.8) for _ in range(2)]
        d.settle("stacked_brick_block_pile", lambda x, y: 0.0, near=tip, scale=4.5, role="material", use=0.85)
        d.settle(
            "bundled_rebar_steel", lambda x, y: 0.3 * d.fall(x, y, d.toward("front")), near=tip, scale=6, heading=zone.yaw + HALF_PI, role="material", use=0.7
        )
        d.settle("stacked_corrugated_sheets", lambda x, y: 0.4 * d.fall(x, y, d.toward("rear")), role="material", use=0.7)
        mix = d.settle("steel_wheelbarrow_tools", lambda x, y: 0.0, near=((tip[0] + work[0]) / 2, (tip[1] + work[1]) / 2), scale=2.0, role="work", use=0.95)
        spot = (mix.box.x, mix.box.y) if mix else tip
        # Mortar is mixed between the sand and the wall, with water at hand.
        d.wet(*spot, 1.2, 0.7)
        d.settle("jerrycan_water_cluster", lambda x, y: 0.0, near=spot, scale=1.8, role="work")
        for p in filter(None, heaps):
            d.trail(p, spot, width=0.9, wear=0.95)
        d.walk(spot, work, 0.9, 0.95)
        d.walk(gate, tip, 2.0, 0.95)
        if d.home:
            d.against("timber_extension_ladder", d.shady_side(("front", "left", "right")), work, role="work")
        waste = d.settle("broken_concrete_rubble", lambda x, y: 1.2 * _drift(d, x, y), role="waste", use=0.6)
        if waste:
            d.litter(waste.box.x, waste.box.y, 1.5, 0.35)


@dataclass(frozen=True)
class RefusePoint:
    """Where rubbish ends up: the lee edge, the foot of the slope or the blind end of an alley."""

    burns: bool = True
    heaps: int = 1

    def dress(self, d: Dresser):
        site, zone = d.site, d.zone
        heap = None
        for _ in range(self.heaps):
            heap = d.settle("open_rubbish_heap", lambda x, y: 1.6 * _drift(d, x, y), role="refuse", use=0.6, tries=160) or heap
        spot = (heap.box.x, heap.box.y) if heap else zone.at(0, -0.6 * zone.ground.hy)
        d.litter(*spot, 3.4, 1.0)
        if self.burns:
            upwind = (spot[0] - 2.6 * d.downwind[0], spot[1] - 2.6 * d.downwind[1])
            barrel = d.settle("steel_burn_barrel_drum", lambda x, y: 0.0, near=upwind, scale=1.8, role="refuse", use=0.7)
            if barrel:
                site.scorch(barrel.box.x, barrel.box.y, 0.95, 0.9)
        # The wind picks the light pieces out and drops them against the next thing in their way.
        for k in range(3):
            beyond_ = (spot[0] + (2.2 + 1.5 * k) * d.downwind[0], spot[1] + (2.2 + 1.5 * k) * d.downwind[1])
            d.settle("plastic_refuse_scatter", lambda x, y: 0.5 * d.fall(x, y, d.downwind) + 0.4 * d.corner(x, y), near=beyond_, scale=2.4,
                     heading=math.atan2(-d.downwind[1], -d.downwind[0]), role="refuse", use=0.0)  # fmt: skip
        d.walk(zone.way_in, spot, 0.7, 0.85)


@dataclass(frozen=True)
class LatrineBlock:
    """A row of cubicles with somewhere to wash hands."""

    stalls: int = 4

    def dress(self, d: Dresser):
        zone = d.zone
        # Cubicles stand 1.7 m apart, and the one at each end has a tap beside it.
        for k in range(self.stalls):
            u = 1.7 * (k - (self.stalls - 1) / 2)
            end = k == self.stalls - 1
            p = d.at("pit_latrine_privacy_booth", u + (0.45 if end else 0), 0, group="" if end else "row", role="latrine", use=0.8, gap=0.0)
            if p:
                door = p.anchor("door")
                d.walk((door.x, door.y), zone.way_in, 0.6, 0.85)
                if end:
                    d.wet(door.x, door.y, 0.9, 0.7)
        x, y = zone.at(0, 1.6)
        d.site.tread(x, y, 0.9 * self.stalls, 0.85)
        d.settle("jerrycan_water_cluster", lambda px, py: 0.0, near=zone.at(0.85 * self.stalls + 1.2, 0.8), scale=1.5, role="water")
        d.settle("street_trash_bin_drum", lambda px, py: 0.0, near=zone.at(-0.85 * self.stalls - 1.0, 1.2), scale=1.5, role="refuse")


@dataclass(frozen=True)
class MarketBay:
    """Traders on both sides of a walk, with their stock behind them."""

    def dress(self, d: Dresser):
        zone, g, rng = d.zone, d.zone.ground, d.rng
        d.site.spread(g, 1.2, wear=1.0, clear=0.4)
        goods = ("wooden_market_crates", "stacked_produce_sacks", "wooden_market_crates", "street_shop_goods_rack", "plastic_bucket_basin_set")
        k = 0
        for v, turn in ((-0.62 * g.hy, 0.0), (0.62 * g.hy, math.pi)):  # both rows face the walk
            u = -g.hx + 1.6
            while u < g.hx - 1.2:
                d.at(goods[k % len(goods)], u, v, turn, role="stock", use=0.9)
                k += 1
                u += rng.uniform(2.9, 3.4)
        d.walk(zone.at(-g.hx, 0), zone.at(g.hx, 0), 2.0, 1.0)
        for name in ("monobloc_chair_table_set", "hand_painted_shop_sign"):
            d.settle(name, lambda x, y: 0.8 * d.shade(x, y) + 0.5 * abs(d.fall(x, y, d.toward("front"))), role="seating" if "chair" in name else "sign")
        d.settle("wooden_handcart_barrow", lambda x, y: 0.0, near=zone.way_in, scale=2.5, role="delivery")
        bin_ = d.settle("street_trash_bin_drum", lambda x, y: _drift(d, x, y), role="refuse")
        x, y = (bin_.box.x, bin_.box.y) if bin_ else zone.at(0, -g.hy)
        d.litter(x, y, 2.6, 0.65)
        d.settle("plastic_refuse_scatter", lambda px, py: 1.2 * _drift(d, px, py), near=(x, y), scale=3, role="refuse", use=0.0)


@dataclass(frozen=True)
class CampKitchen:
    """Cooking for many: hearths in a row out of the wind, stores to one side and washing-up down the slope."""

    hearths: int = 3

    def dress(self, d: Dresser):
        site, zone, g = d.site, d.zone, d.zone.ground
        site.spread(g, 1.2, wear=0.85, clear=0.3)
        for k in range(self.hearths):
            # Smoke from one hearth blows clear of the next where they stand across the wind.
            u = 2.3 * (k - (self.hearths - 1) / 2)
            p = d.at("charcoal_brazier_pots", u, 0, group="" if k == 0 else "bare", role="kitchen", use=0.95)
            if p:
                site.scorch(p.box.x, p.box.y, 0.5, 0.8)
        middle, out = zone.at(0, 0), d.toward("front")
        d.settle("monobloc_chair_table_set", lambda x, y: 0.9 * d.shade(x, y) + 0.4 * d.fall(x, y, out), role="seating", use=0.9)
        d.settle("monobloc_chair_table_set", lambda x, y: 0.9 * d.shade(x, y) + 0.4 * d.fall(x, y, out), role="seating", use=0.9)
        d.settle("stacked_produce_sacks", lambda x, y: 0.7 * d.shade(x, y) - 0.4 * d.fall(x, y, out), role="stores")
        d.settle("stacked_wood_pallets", lambda x, y: -0.5 * d.fall(x, y, out), role="stores")
        tank = d.settle("plastic_water_tanks_pair", lambda x, y: -0.6 * d.fall(x, y, d.downhill) - 0.3 * d.fall(x, y, out), role="water")
        if tank:
            d.wet(tank.box.x, tank.box.y, 1.4, 0.75)
            d.trail(tank, middle, width=0.8)
        wash = d.settle("plastic_bucket_basin_set", lambda x, y: 0.9 * d.fall(x, y, d.downhill), near=middle, scale=4, role="washing")
        if wash:
            d.wet(wash.box.x, wash.box.y, 1.6, 0.8)
            d.trail(wash, middle)
        bin_ = d.settle("street_trash_bin_drum", lambda x, y: 1.2 * _drift(d, x, y), role="refuse")
        if bin_:
            d.litter(bin_.box.x, bin_.box.y, 1.8, 0.5)
        d.walk(middle, zone.way_in, 1.2, 0.95)


@dataclass(frozen=True)
class FarmYard:
    """A working yard between a house or barn and its fields."""

    def dress(self, d: Dresser):
        site, zone = d.site, d.zone
        door = d.door or zone.at(0, 0)
        out = d.toward("front")
        yard = (door[0] + 3 * out[0], door[1] + 3 * out[1])
        site.tread(*yard, 3.8, 0.85)
        d.walk(door, zone.way_in, 1.4, 0.9)
        shaded = d.shady_side(("left", "right", "rear"))
        d.against("stacked_produce_sacks", d.shady_side(("front", "left", "right")), door, role="stock")
        tank = d.against("plastic_water_tanks_pair", shaded, door, role="water", off=0.65)
        if tank:
            site.spread(tank.box, 1.9, wear=0.88, gravel=0.45, clear=1.5)
            d.trail(tank, yard, width=1.1)
        d.against("timber_extension_ladder", "left" if shaded != "left" else "right", door, role="work")
        if d.rng.random() < 0.2:
            d.settle("wooden_handcart_barrow", lambda x, y: 0.0, near=yard, scale=2.5, role="work", use=0.8)
        d.settle("steel_wheelbarrow_tools", lambda x, y: 0.0, near=yard, scale=4, role="work")
        d.settle("wooden_market_crates", lambda x, y: 0.7 * d.shade(x, y), near=door, scale=4, role="stock")
        d.settle("stacked_wood_pallets", lambda x, y: 0.7 * _drift(d, x, y), role="stock")
        d.settle("steel_fuel_drum_rack", lambda x, y: 0.4 * d.shade(x, y) - 0.5 * math.exp(-math.dist((x, y), door) / 4), group="standing", role="fuel")
        d.settle(
            "laundry_tub_drying_rack",
            lambda x, y: 1.2 * (1 - d.shade(x, y)) - 0.4 * d.corner(x, y),
            near=door,
            scale=6,
            heading=zone.yaw + HALF_PI,
            role="laundry",
        )
        d.settle("coiled_water_hose_reel", lambda x, y: 0.0, near=yard, scale=4, role="water")


@dataclass(frozen=True)
class SuburbanPorch:
    """The front and side of a house on a paved street."""

    def dress(self, d: Dresser):
        zone, rng = d.zone, d.rng
        door = d.door or zone.way_in
        d.walk(door, zone.way_in, 0.8, 0.5)
        cool = d.shady_side(("left", "right"))
        ox, oy = d.toward(cool)
        d.against("doorstep_shoes_sandals", "front", (door[0] + ox, door[1] + oy), role="doorstep", use=0.0)
        # The hose hangs by the bed that dries out first.
        tap = d.against("coiled_water_hose_reel", "right" if cool == "left" else "left", door, role="garden", use=0.2)
        if tap:
            d.wet(tap.box.x, tap.box.y, 0.7, 0.5)
        d.against("street_trash_bin_drum", d.shady_side(("left", "right")), zone.at(0, -zone.ground.hy), role="refuse", use=0.3)
        if rng.random() < 0.7:
            # On its stand in the yard where the bins take up a short wall.
            bike = "commuter_bicycle_parked"
            d.against(bike, cool, door, role="ride", use=0.2) or d.settle(bike, lambda x, y: 0.0, near=door, role="ride", use=0.2)
        d.settle(
            "monobloc_chair_table_set", lambda x, y: 1.1 * d.shade(x, y) - 0.5 * d.fall(x, y, d.toward("front")), near=door, scale=6, role="seating", use=0.3
        )
        if rng.random() < 0.5:
            d.settle("steel_wheelbarrow_tools", lambda x, y: -0.8 * d.fall(x, y, d.toward("front")), role="garden", use=0.3)


ACTIVITIES = {
    kind.__name__: kind
    for kind in (
        Household, TapStand, Shopfront, Workshop, GuardPost, GeneratorFarm, MotorPool, ConstructionYard, RefusePoint,
        LatrineBlock, MarketBay, CampKitchen, FarmYard, SuburbanPorch,
    )
}  # fmt: skip


def dress(site: Site, zone: Zone, activity, *, rng: np.random.Generator | None = None) -> list[Placement]:
    """Put the goods and traces of an activity on a zone and return what was placed.

    ``activity`` is one of the classes in ``ACTIVITIES``, made with its own options, or the name of one. Without
    ``rng`` the draws follow from the seed of the site and the place.
    """
    if isinstance(activity, str):
        if activity not in ACTIVITIES:
            raise ValueError(f"Unknown activity {activity}; choose from {', '.join(ACTIVITIES)}")
        activity = ACTIVITIES[activity]()
    g = zone.ground
    d = Dresser(site, zone, rng or site.rng("dress", type(activity).__name__, round(g.x, 2), round(g.y, 2)))
    activity.dress(d)
    return d.placed


__all__ = ["ACTIVITIES", "Dresser", "Zone", "dress"] + list(ACTIVITIES)
