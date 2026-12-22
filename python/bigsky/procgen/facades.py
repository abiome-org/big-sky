"""Faces for buildings, so that no two neighbours share one.

``facade_params`` turns a household into the parameters of a ``sierra::structgen`` plugin: what it could afford to
build, how far it has got, and how well it is kept. ``Neighbours`` chooses among models that already exist, and
``stand_in`` seats one on its plot. To give a street a pool of its own::

    site.pool.prefer = Neighbours(site.placements)
    variant = site.pool.draw(name, rng, lambda r, k: facade_params(name, room, r, wealth=0.3), group="poor 5x6", near=(x, y))
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from .catalog import asset
from .catalog.structures import (
    House,
    anchors,
    candidates,
    door_x,
    fitted,
    footprint,
    house,
)
from .geometry import Box, Point, lerp, rotate, smoothstep
from .parcels import Parcel
from .site import Variant

STALL = "street_market_canopy_stall"

# Multipliers on the wall a plugin draws. Lime and paint start from near white, masonry and timber keep to their own hue.
_PALETTES = {
    "limewash": ((1, 1, 1), (0.62, 0.6, 0.62), (0.3, 0.78, 0.9), (0.95, 0.68, 0.32), (0.95, 0.55, 0.5), (1, 0.88, 0.64), (0.54, 0.8, 0.6),
                 (0.46, 0.64, 0.98), (0.86, 0.38, 0.24), (0.42, 0.42, 0.44)),
    "paint": ((1.04, 1.03, 1), (0.98, 0.84, 0.56), (0.62, 0.73, 0.82), (0.6, 0.7, 0.54), (0.92, 0.6, 0.46), (0.5, 0.42, 0.35), (0.36, 0.46, 0.56),
              (0.52, 0.23, 0.18), (0.74, 0.74, 0.7), (0.96, 0.74, 0.7)),
    "render": ((1, 1, 1), (1.16, 1.13, 1.08), (1.06, 0.82, 0.62), (0.86, 0.9, 0.93), (1.12, 0.98, 0.76), (1, 0.7, 0.56), (0.74, 0.82, 0.72)),
    "brick": ((1, 1, 1), (0.72, 0.68, 0.7), (1.28, 1.12, 0.96), (0.86, 1.02, 1.1), (1.1, 0.78, 0.7), (1.5, 1.7, 1.7)),
    "stone": ((1, 1, 1), (1.18, 1.08, 0.92), (0.8, 0.82, 0.86), (1.1, 0.92, 0.76)),
    "timber": ((1, 1, 1), (0.64, 0.62, 0.62), (1.2, 1, 0.8), (0.86, 0.92, 0.98), (1.1, 0.8, 0.62)),
    "earth": ((1, 1, 1), (1.2, 1.1, 0.98), (0.98, 0.82, 0.74), (1.3, 1.28, 1.22), (0.82, 0.8, 0.78)),
    "metal": ((1, 1, 1), (0.74, 0.84, 0.94), (0.84, 0.92, 0.78), (1.04, 0.92, 0.72), (0.96, 0.74, 0.64), (0.7, 0.7, 0.72)),
    "canvas": ((1, 1, 1), (0.93, 0.96, 1), (0.94, 0.87, 0.74), (0.78, 0.84, 0.78), (0.86, 0.8, 0.72)),
}  # fmt: skip

# Sheets by what the yard had to sell, the commonest first, and the least wealth that buys them.
_SHEETS = (
    (0.3, "zinc:6,rust:2,cream:1"), (0.0, "rust:5,zinc:2,oxide:2,boards:1"), (0.35, "blue:4,zinc:2,green:1,white:1"), (0.0, "plywood:4,boards:2,zinc:2,tarp:1"),
    (0.35, "green:4,cream:2,teal:2,rust:1"), (0.1, "oxide:4,rust:2,white:1,plywood:1"), (0.0, "boards:4,rust:3,tarp:1,tarp_white:1"),
    (0.25, "teal:4,zinc:2,rust:2"), (0.3, "cream:4,zinc:2,rust:1,blue:1"), (0.0, "tarp:2,plywood:1,boards:1,rust:1"), (0.4, "yellow:3,zinc:2,white:1"),
    (0.3, "pink:3,cream:2,zinc:2,rust:1"), (0.0, "tarp_white:2,boards:2,rust:1"), (0.4, "white:4,zinc:2,blue:1"),
)  # fmt: skip

_SIGNS = {
    "shop": ("GROCERY", "BAKERY", "PHARMACY", "BARBER", "TAILOR", "PHONE REPAIR", "HARDWARE", "BUTCHER", "TEA HOUSE", "SHOES", "FRUIT AND VEG",
             "HAIR SALON", "STATIONERY", "COLD DRINKS", "FABRICS", "SPICES", "KITCHENWARE", "BREAD", "ELECTRICAL", "CAFE"),
    "workshop": ("WELDING", "TYRES", "CARPENTRY", "MOTOR REPAIR", "PUMPS", "BICYCLE REPAIR", "UPHOLSTERY", "PLUMBING", "GLASS CUTTING", "STEEL DOORS"),
}  # fmt: skip


def _pick(rng: np.random.Generator, options: Sequence, weights: Sequence[float] | None = None):
    if weights is None:
        return options[int(rng.integers(len(options)))]
    total = np.cumsum(weights)
    return options[int(np.searchsorted(total, rng.random() * total[-1], side="right"))]


def _tint(rng: np.random.Generator, name: str, palette: Sequence[tuple[float, float, float]]) -> dict[str, float]:
    tone, warm = rng.uniform(0.94, 1.06), rng.uniform(-0.02, 0.02)
    r, g, b = _pick(rng, palette)
    return {f"{name}_r": r * tone * (1 + warm), f"{name}_g": g * tone, f"{name}_b": b * tone * (1 - warm)}


def _room(spot: Parcel | Mapping | None) -> tuple[float, float]:
    """Width and depth the building may take, eaves and porch included. Without a limit the default size fits."""
    if spot is None:
        return math.inf, math.inf
    if isinstance(spot, Parcel):
        if spot.build_box is None:
            raise ValueError(f"Parcel {spot.id} is open land and takes no building")
        return 2 * spot.build_box.hx, 2 * spot.build_box.hy
    return spot.get("width", math.inf), spot.get("depth", math.inf)


def _fit(rng: np.random.Generator, room: float, reach: float, span: tuple[float, float], usual: tuple[float, float]) -> float:
    """A size people build, cut to the room there is."""
    lo, hi = span
    return float(np.clip(min(rng.uniform(*usual), room - reach), lo, hi))


def facade_params(
    asset_name: str,
    parcel_or_spec: Parcel | Mapping | None,
    rng: np.random.Generator,
    *,
    wealth: float = 0.5,
    age: float = 0.5,
    role: str = "dwelling",
    party_left: bool = False,
    party_right: bool = False,
    street_facing: bool = True,
) -> tuple[dict, dict]:
    """``params`` and ``env`` for one building.

    The parcel, or a mapping with ``width`` and ``depth`` in metres, only limits the size. ``age`` is 1 for what was
    there first. Old plots in a poor quarter have had time to replace sheet with block and to add rooms and floors.
    ``role`` is ``dwelling``, ``shop``, ``workshop`` or any other use of a parcel, which then gets no sign.
    A plan never shrinks below what the design allows, so choose one with ``structures.candidates`` first.
    """
    wealth, age = float(np.clip(wealth, 0, 1)), float(np.clip(age, 0, 1))
    condition = float(np.clip(0.2 + 0.62 * wealth - 0.16 * (age - 0.5) + rng.normal(0, 0.15), 0.03, 0.98))
    room = _room(parcel_or_spec)
    params = {"facade_seed": int(rng.integers(1, 2**24)), "condition": condition, "wealth": wealth}
    if asset_name == STALL:
        most = max(1, min(4, int((room[0] + 0.4) / 3.1))) if math.isfinite(room[0]) else 4
        params |= {"style": "informal", "stalls": int(rng.integers(1, most + 1))}
    else:
        h = house(asset_name)
        params |= {"party_left": int(party_left), "party_right": int(party_right), "door_position": rng.uniform(0.04, 0.96)}
        params |= (_informal if h.cover == "sheet" else _formal)(asset_name, h, room, rng, params, age, role, street_facing)
    env = {
        "age": float(np.clip(0.3 + 0.5 * age - 0.2 * condition + rng.normal(0, 0.08), 0.05, 1)),
        "weathering": float(np.clip(0.95 - 0.75 * condition + rng.normal(0, 0.08), 0.05, 1)),
        "moisture": rng.uniform(0.1, 0.45),
    }
    # Baked into the model, so equal values are what lets two plots share one.
    tidy = lambda values: {k: round(float(v), 3) if isinstance(v, (float, np.floating)) else v for k, v in values.items()}
    return tidy({**asset(asset_name).params, **params}), tidy(env)


def _trade(rng, role: str, wealth: float, street_facing: bool) -> dict:
    """Shop windows, signs and shade over the street."""
    out: dict = {}
    trading = street_facing and role in _SIGNS
    if role == "shop" and street_facing:
        out["shopfront"] = 1
    if trading and rng.random() < 0.8:
        out["sign_text"] = _pick(rng, _SIGNS[role])
    if street_facing and rng.random() < (0.72 if trading else 0.34):
        kinds = ("corrugated_veranda", "tarp_poles", "striped_canvas", "concrete_canopy")
        out["awning_kind"] = _pick(rng, kinds, (0.9, 1.1 - 0.9 * wealth, 1.6 * wealth if trading else 0.2, 1.1 * smoothstep(0.25, 0.7, wealth)))
    return out


def _informal(name: str, h: House, room, rng, given: dict, age: float, role: str, street_facing: bool) -> dict:
    """A house that grows as money comes in: sheet, then block, then a slab with starters for the floor after."""
    wealth, party = given["wealth"], (given["party_left"], given["party_right"])
    row = all(party)
    out = _trade(rng, role, wealth, street_facing)
    masonry = rng.random() < np.clip(1.05 * wealth + 0.35 * (age - 0.4) + 0.12 * sum(party), 0.03, 0.92)
    reach = h.reach[0] * (2 - sum(party))
    if row and math.isfinite(room[0]):
        width = float(np.clip(room[0], *h.width))
    else:
        width = _fit(rng, room[0], reach, h.width, (3.2, lerp(5.4, 8.4, wealth)))
    depth = _fit(rng, room[1], h.reach[2] + h.reach[3], h.depth, (3, lerp(5.2, 7.6, wealth)))

    # A lean-to takes ground the plot still has, and never the neighbour's.
    spare = {"left": 0 if party[0] else room[0] - width - reach, "right": 0 if party[1] else room[0] - width - reach,
             "rear": room[1] - depth - h.reach[2] - h.reach[3], "front": room[1] - depth - h.reach[2] - h.reach[3]}  # fmt: skip
    sides = [s for s, free in spare.items() if free > 1.5 and not (s == "front" and (role in _SIGNS or width < 4.6 or not street_facing))]
    if sides and rng.random() < 0.3 + 0.35 * age:
        side = _pick(rng, sides)
        out |= {"lean_to": side, "lean_to_depth": min(rng.uniform(1.4, 2.4), spare[side] - 0.1)}

    storeys = 1
    if masonry and width > 3 and rng.random() < np.clip(0.16 + 0.5 * wealth + 0.25 * (age - 0.5) + 0.12 * sum(party), 0, 0.85):
        storeys = 3 if wealth > 0.55 and rng.random() < 0.22 else 2
    out |= {"width": width, "depth": depth, "stories": storeys}
    if masonry:
        out["wall_material"] = _pick(rng, ("concrete_block", "brick", "stucco"), (1.3 - 0.7 * wealth, 0.7, 0.15 + 0.9 * wealth))
        # Bare cement grey is what the first coat looks like before there is money for paint.
        out |= _tint(rng, "wall", _PALETTES["limewash"] if rng.random() < 0.35 + 0.6 * wealth else _PALETTES["limewash"][1::8])
        out["foundation_height"] = rng.uniform(0.15, 0.45)
    out["panel_mix"] = _pick(rng, [mix for least, mix in _SHEETS if least <= wealth + 0.05])

    slab = masonry and rng.random() < 0.3 + 0.5 * wealth
    base, floor = out.get("foundation_height", h.base), rng.uniform(2.45, 2.75) if masonry else rng.uniform(1.98, 2.38)
    out["eave_height"] = eave = base + floor * storeys
    if slab:
        out["roof_type"] = _pick(rng, ("parapet", "flat"))
        out["ridge_height"] = eave + (rng.uniform(0.45, 0.95) if out["roof_type"] == "parapet" else 0)
        out["roof_access"] = int(rng.random() < 0.6)
        out["roof_water_tank"] = float(rng.random() < 0.3 + 0.4 * wealth)
    else:
        gable = rng.random() < 0.2
        fall = "front" if gable or rng.random() < 0.45 else "rear" if any(party) or rng.random() < 0.5 else _pick(rng, ("left", "right"))
        run = depth / 2 if gable else width if fall in ("left", "right") else depth
        out |= {"roof_type": "gable" if gable else "shed", "shed_fall": fall, "ridge_height": eave + run * rng.uniform(0.1, 0.17) * (2.4 if gable else 1)}
        out |= {"roof_weights": rng.uniform(0.25, 1) * (1 - 0.6 * wealth), "roof_debris": rng.uniform(0, 0.8) * (1 - 0.7 * wealth)}
    if storeys > 1 or out.get("roof_access"):
        kinds = ("exterior_concrete", "exterior_wood", "ladder", "none")
        out["stair_kind"] = _pick(rng, kinds, (0.6 + wealth, 0.7 - 0.4 * wealth, 0.6 if storeys == 1 else 0, 0.6 if storeys > 1 else 0))
        # Outside stairs take their strip off the house, or stay indoors where it is too small to give any up.
        wide, deep, _, cy = footprint(name, {**given, **out, "awning_kind": "none"})
        narrow, shallow = width - max(0, wide - room[0]), depth - max(0, deep / 2 - cy + depth / 2 + h.reach[3] - room[1])
        if out["stair_kind"] != "none" and narrow >= max(h.width[0], 3) and shallow >= h.depth[0]:
            out |= {"width": narrow, "depth": shallow}
            width, depth = narrow, shallow
        else:
            out["stair_kind"] = "none"

    out["door_kind"] = _pick(rng, ("curtain", "sheet", "plank", "steel"), (0.42 - 0.4 * wealth, 0.8 - 0.6 * wealth, 0.8, 0.12 + 1.1 * wealth))
    if role == "workshop" and rng.random() < 0.7:
        out["door_kind"] = "roller"
    out["window_count"] = _pick(rng, (0, 1, 2, 3), (0.3 * (1 - wealth), 1, 0.8 if width > 3.8 else 0.1, 0.5 if width > 5.6 else 0))
    out["shutter_kind"] = _pick(rng, ("none", "propped", "side_hung", "grille", "louvre"), (0.4, 0.8 - 0.7 * wealth, 0.6, 0.1 + 1.1 * wealth, 0.3 * wealth))
    out["yard_goods"] = rng.uniform(0.25, 0.9) * lerp(1, 0.45, wealth) if street_facing else rng.uniform(0.5, 1)
    return out


def _formal(name: str, h: House, room, rng, given: dict, age: float, role: str, street_facing: bool) -> dict:
    """A house built to a design. Its owners paint, mend and add to it."""
    wealth, party = given["wealth"], (given["party_left"], given["party_right"])
    out = _trade(rng, role, wealth, street_facing)
    left, right, rear, front = h.reach
    if all(party) and math.isfinite(room[0]):
        out["width"] = float(np.clip(room[0], *h.width))
    else:
        out["width"] = _fit(rng, room[0], left * (1 - party[0]) + right * (1 - party[1]), h.width, h.width)
    if name != "yurt_camp_dwelling":
        out["depth"] = _fit(rng, room[1], rear + front, h.depth, h.depth)
    if name == "refugee_relief_tent_cluster":
        return out | {"count": 1, "roof_tarp_patch": _pick(rng, (0.0, 0.0, 0.5, 1.0)), "yard_goods": rng.uniform(0.2, 0.8)} | _tint(rng, "wall", _PALETTES["canvas"])
    if h.floors[0] != h.floors[1]:
        out["stories"] = int(rng.integers(h.floors[0], h.floors[1] + 1))
    out |= _tint(rng, "wall", _PALETTES[h.cover])
    if h.cover not in ("canvas", "metal"):
        out["shutter_kind"] = _pick(rng, ("none", "side_hung", "louvre", "grille"), (1.2, 0.8, 0.5, 0.7 - 0.4 * wealth))
        out["door_kind"] = _pick(rng, ("plank", "steel", "sheet"), (1, 0.4, 0.3 * (1 - given["condition"]) ** 2))
        if rng.random() < 0.6:
            out["window_count"] = int(rng.integers(2, 5))
    out["yard_goods"] = rng.uniform(0.05, 0.6) * lerp(1.2, 0.5, wealth)
    return out


# Variety along a street ---------------------------------------------------------


@dataclass(frozen=True)
class Look:
    """What someone walking past would recognise a house by."""

    asset: str
    seed: int
    door: int  # fifth of the front the entrance stands in, from the left
    leaf: str
    wall: str  # material, or the commonest sheet
    paint: tuple[float, float, float]
    openings: tuple  # windows per floor, their covers, a shopfront
    shape: tuple  # floors, roof and awning
    width: float

    @classmethod
    def of(cls, variant: Variant) -> Look:
        p, h = variant.params, house(variant.asset)
        w = p.get("width", h.walls[0])
        wall = p.get("wall_material", "")
        sheet = h.cover == "sheet" and not wall
        return cls(
            variant.asset, p.get("facade_seed", variant.seed), min(4, int(5 * (0.5 - door_x(variant.asset, p) / w))), p.get("door_kind", ""),
            p.get("panel_mix", "").split(":")[0] if sheet else wall or h.cover, (1, 1, 1) if sheet else tuple(p.get(f"wall_{c}", 1) for c in "rgb"),
            (p.get("window_count"), p.get("shutter_kind"), p.get("shopfront", 0)),
            (p.get("stories", h.storeys), p.get("roof_type"), p.get("shed_fall"), p.get("awning_kind")), w,
        )  # fmt: skip

    def finish(self, other: Look) -> bool:
        """Whether the walls look the same from across the street."""
        return self.wall == other.wall and all(abs(math.log(a / b)) < 0.15 for a, b in zip(self.paint, other.paint))

    def likeness(self, other: Look) -> float:
        """0 for houses with nothing in common, about 20 for twins."""
        if self.seed == other.seed and self.asset == other.asset:
            return 40.0
        door, leaf, finish = self.door == other.door, self.leaf == other.leaf, self.finish(other)
        score = 2.4 * door + 2 * leaf + 2.4 * finish + 1.2 * (self.openings == other.openings) + 0.8 * (self.shape == other.shape)
        if self.asset == other.asset:
            score += 0.4 + 0.5 * (abs(self.width - other.width) < 0.4)
        return score + 12 * (door and leaf and finish)


class Neighbours:
    """Chooses the model least like the houses around a spot. Fits ``VariantPool.prefer``.

    ``standing`` is the live list of placements, or of anything with ``x``, ``y`` and ``variant``, and only what is in it
    counts. Within ``reach`` metres no facade seed comes back while another is left, nor does the same door place, door
    and wall finish together. The nearer two houses stand, the less they may share at all. The choice comes back with
    its measured footprint and anchors, and still names the same model.
    """

    def __init__(self, standing: Sequence, reach: float = 30.0):
        self.standing, self.reach = standing, reach
        self.houses: list[tuple[float, float, Look]] = []
        self.uses: dict[tuple[str, int], int] = {}
        self._read = 0
        self._known: dict[int, tuple[Variant, Look, Variant]] = {}

    def _catch_up(self) -> None:
        for p in self.standing[self._read :]:
            if "facade_seed" in p.variant.params and p.variant.asset != STALL:
                look = Look.of(p.variant)
                self.houses.append((p.x, p.y, look))
                key = (look.asset, look.seed)
                self.uses[key] = self.uses.get(key, 0) + 1
        self._read = len(self.standing)

    def _look(self, variant: Variant) -> tuple[Variant, Look, Variant]:
        # The variant is kept with its entry, so its id stays its own.
        if id(variant) not in self._known:
            self._known[id(variant)] = (variant, Look.of(variant), fitted(variant))
        return self._known[id(variant)]

    def __call__(self, choices: Sequence[Variant], point: Point, rng: np.random.Generator) -> Variant:
        if not choices or "facade_seed" not in choices[0].params or choices[0].asset == STALL:
            return choices[int(rng.integers(len(choices)))]
        self._catch_up()
        near = [(math.hypot(x - point[0], y - point[1]), look) for x, y, look in self.houses]
        near = [(0.1 + 4 * math.exp(-d / 5), look) for d, look in near if d <= self.reach]
        best, least = choices[0], math.inf
        for variant, dice in zip(choices, rng.random(len(choices))):
            _, look, _ = self._look(variant)
            cost = 0.3 * dice + 1.5 * self.uses.get((look.asset, look.seed), 0) + sum(k * look.likeness(other) for k, other in near)
            if cost < least:
                best, least = variant, cost
        return self._look(best)[2]


def stand_in(box: Box, variant: Variant) -> Point:
    """Where to put a building so that it fills its build box from the street side, against the walls it shares.

    ``box`` is a parcel's ``build_box``, whose +Y side faces the street. Awnings may reach past it into the street.
    """
    w, _, cx, _ = footprint(variant.asset, variant.params)
    h, p = house(variant.asset), variant.params
    left, right = p.get("party_left", 0) >= 0.5, p.get("party_right", 0) >= 0.5
    x = box.hx - (cx + w / 2) if left else -box.hx - (cx - w / 2) if right else -cx
    front = p.get("depth", h.walls[1]) / 2 + (0.05 if h.cover == "sheet" else h.reach[3])
    dx, dy = rotate(x, box.hy - front, math.atan2(box.s, box.c))
    return box.x + dx, box.y + dy


__all__ = ["Look", "Neighbours", "anchors", "candidates", "facade_params", "footprint", "stand_in"]
