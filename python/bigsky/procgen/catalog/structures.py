"""Buildings, shops, stalls and their extensions.

``ASSETS`` maps each plugin in ``assets_src`` to its entry, and the package merges it into ``CATALOG``. ``define``
takes the name, the category, the width along the asset's X axis, the depth and the height in metres, then the offset
of the footprint's centre from the origin. Clearance and slope limits come from the category unless given::

    from . import Asset, define

    ASSETS = {
        "corner_kiosk": define("corner_kiosk", "civic", 3.2, 2.6, 2.9, supports_structgen=True, params={"site_context": 0}),
    }

A name must be new to the catalog and match its plugin.

``HOUSES`` describes the buildings of ``sierra::structgen`` closely enough to seat them. ``footprint`` and ``anchors``
give the ground one covers and the points where paths, wires and pipes meet it, for any parameters. Both use the
model's own frame, whose street is toward +Y, so the left side as seen from the street is at +X.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

from . import Asset

if TYPE_CHECKING:
    from ..site import Variant

ASSETS: dict[str, Asset] = {}

Vec3 = tuple[float, float, float]


@dataclass(frozen=True)
class House:
    """How a plugin draws its building, and where that building belongs. Metres."""

    walls: tuple[float, float]  # default width along the street, and depth
    base: float  # floor above grade
    eave: float
    ridge: float
    storeys: int
    reach: tuple[float, float, float, float]  # eaves, chimneys, porch and steps past the walls: left, right, rear, front
    door: tuple[float, float]  # offset from the middle toward the left side: a constant, and a share of the width
    recess: float  # of the door behind the street wall
    cover: str  # what the walls are clad with: sheet, paint, render, brick, stone, timber, earth, metal or canvas
    wealth: tuple[float, float]  # households that live in one
    width: tuple[float, float]  # sizes that keep the design intact. Equal ends keep the default
    depth: tuple[float, float]
    floors: tuple[int, int] = (1, 1)
    roles: tuple[str, ...] = ("dwelling",)
    row: bool = False  # goes up against its neighbours
    gabled: bool = False  # the ridge runs back from the street, so it rises with the width
    hook: tuple[float, float] | None = None  # share of half the width, and height, of a wire where no eave crosses the front


_TRADE = ("dwelling", "shop", "workshop")
HOUSES = {
    "corrugated_tin_shack": House((4.5, 3.8), 0.12, 2.26, 2.8, 1, (0.26, 0.26, 0.29, 0.47), (0, 0), 0, "sheet", (0, 0.7), (2.6, 9), (2.6, 9), (1, 3), _TRADE, True),
    "refugee_relief_tent_cluster": House((4, 6), 0, 1.38, 2.28, 1, (1.1, 1.1, 1.2, 1.2), (0, 0), 0, "canvas", (0, 0.2), (3.7, 4.2), (5.4, 6.4)),
    "construction_site_trailer": House((12, 3.2), 0.92, 3.47, 3.67, 1, (1.67, 0.21, 0.12, 2.78), (0.5, 0.0833), 0, "metal", (0.1, 0.6), (9, 13), (3, 3.4), roles=("workshop", "warehouse")),
    "quonset_hut": House((7.5, 12), 0.3, 0.52, 4.29, 1, (0.17, 0.17, 0.07, 0.27), (0, 0), 0.42, "metal", (0.1, 0.6), (6.6, 8.6), (9, 15), roles=("workshop", "warehouse"), gabled=True, hook=(0.69, 3.1)),
    "yurt_camp_dwelling": House((6.5, 6.5), 0.62, 2.77, 3.97, 1, (0.95, 0.95, 1, 2.18), (0, 0), 0, "canvas", (0.1, 0.6), (5.6, 7.4), (6.5, 6.5), hook=(0.7, 2.77)),
    "ranch_house": House((17, 7.5), 0.3, 3.11, 4.36, 1, (0.85, 0.85, 0.85, 2.35), (-0.98, 0), 0, "paint", (0.4, 0.9), (17, 17), (7.5, 9)),
    "cape_cod_cottage": House((10.5, 7.5), 0.36, 3.22, 6.97, 1, (0.2, 0.2, 1.34, 1.48), (0, 0), 0, "paint", (0.3, 0.8), (9, 12.5), (6.8, 8.6), roles=("dwelling", "shop")),
    "colonial_two_story_house": House((12.5, 8.5), 0.55, 6.34, 9.4, 2, (0.28, 0.28, 1.57, 1.86), (0, 0), 0, "paint", (0.55, 1), (10.8, 14.5), (7.6, 9.6)),
    "victorian_gable_house": House((8.4, 7.4), 0.82, 7.76, 12.35, 2, (3.13, 2.33, 1.94, 4.81), (1.21, 0), 0, "paint", (0.55, 1), (8.4, 10), (7.4, 8.5)),
    "modern_flat_roof_home": House((15, 10), 0.22, 6.45, 6.45, 2, (1.04, 0.94, 1.03, 1.52), (3.47, -0.28), 1.4, "timber", (0.75, 1), (12.8, 18), (8.8, 11.5)),
    "spanish_stucco_villa": House((14.1, 7.7), 0.42, 6.25, 7.67, 2, (0.67, 0.67, 0.67, 4.03), (0.21, 0), 0, "render", (0.6, 1), (14.1, 14.1), (6.8, 8.8)),
    "adobe_pueblo_house": House((12, 8.95), 0.1, 5.92, 6.27, 2, (0.75, 0.65, 0.65, 0.65), (1.157, -0.178), 2.55, "earth", (0.15, 0.7), (10.2, 14.4), (8, 10.2), roles=("dwelling", "shop"), row=True),
    "mediterranean_stone_house": House((12.1, 7.8), 0.2, 5.65, 7.21, 2, (0.3, 0.3, 0.85, 0.85), (0, 0.12), 0, "stone", (0.35, 0.95), (11.4, 14.5), (6.9, 9), roles=("dwelling", "shop"), row=True),
    "alpine_timber_chalet": House((9.6, 8.7), 0.06, 5.6, 7.76, 2, (1.27, 1.27, 1, 1.78), (0, 0), 0.18, "timber", (0.4, 0.95), (9.4, 11.5), (7.7, 10), gabled=True),
    "japanese_machiya_house": House((7, 10.45), 0.2, 5.46, 7.86, 2, (0.48, 0.48, 0.71, 0.95), (0, -0.043), 0, "timber", (0.3, 0.9), (6, 8.4), (9.2, 12), roles=("dwelling", "shop"), row=True),
    "log_cabin": House((8.4, 6.4), 0.55, 3.02, 5.64, 1, (0.8, 0.99, 0.51, 2.85), (0, 0.119), -0.11, "timber", (0.1, 0.6), (7.2, 10), (5.7, 7.3)),
    "a_frame_cabin": House((8.14, 7.5), 0.72, 0.46, 7.5, 1, (0.26, 0.26, 0.39, 3.65), (0, 0), 0, "timber", (0.3, 0.8), (8.14, 8.14), (6.7, 8.6), gabled=True, hook=(0.57, 3.5)),
    "manufactured_mobile_home": House((18, 4.6), 0.74, 3.14, 3.52, 1, (0.13, 0.13, 0.97, 2.64), (0, -0.097), 0, "metal", (0.1, 0.5), (15, 19), (4.1, 5.2)),
    "detached_two_car_garage": House((7.3, 7), 0.15, 2.75, 4.72, 1, (0.85, 0.85, 0.35, 0.58), (0, 0), 0, "paint", (0.3, 0.9), (6.4, 8.6), (6.2, 8), roles=("outbuilding", "workshop"), gabled=True),
    "backyard_garden_shed": House((3.6, 2.8), 0.2, 2.32, 3.27, 1, (0.2, 0.2, 0.23, 1.02), (0, 0.117), 0, "paint", (0.2, 0.9), (3.1, 4.3), (2.5, 3.2), roles=("outbuilding",)),
    "brick_townhouse_row": House((18, 10), 0.9, 10.27, 10.8, 3, (0.1, 0.1, 1.27, 2.53), (-1.16, 0.5), 0, "brick", (0.45, 1), (5.4, 8.9), (8.8, 11.5), (2, 4), ("dwelling", "shop"), True),
    "suburban_duplex_house": House((16, 10), 0.3, 5.95, 7.95, 2, (0.62, 0.62, 0.81, 0.81), (1.1, 0), 2.1, "paint", (0.4, 0.8), (15, 19), (8.8, 11.5)),
    "three_story_apartment_block": House((28, 13), 0.15, 9.27, 10.17, 3, (0.23, 0.23, 0.82, 0.82), (0, 0), 0, "render", (0.3, 0.7), (24, 34), (11.5, 15), (2, 5)),
    "courtyard_apartment_complex": House((24, 20), 0.15, 5.7, 6.98, 2, (0.72, 0.72, 0.73, 0.81), (0, 0), 0, "render", (0.35, 0.8), (22, 28), (18, 23), (2, 3)),
    "midrise_residential_tower": House((26, 16), 0.15, 19.85, 20.9, 6, (1.62, 1.62, 1.67, 2.03), (0, 0), 0, "brick", (0.45, 1), (23, 31), (14, 18.4), (4, 9)),
    "suburban_craftsman": House((12, 9.5), 0.54, 4.12, 6.86, 1, (0.71, 0.94, 0.95, 4.27), (2.21, -0.133), 0, "paint", (0.45, 0.95), (10.2, 14.4), (8.4, 10.9)),
    "weathered_brick_house": House((8.92, 6.68), 0.52, 3.69, 5.8, 1, (0.43, 0.43, 0.93, 2.54), (-0.34, 0), 0, "brick", (0.2, 0.7), (7.6, 10.7), (5.9, 7.7), roles=("dwelling", "shop")),
}  # fmt: skip

# How far awnings stand out from the street wall, and the belongings in front of a stair or lean-to.
_AWNING = {"corrugated_veranda": 2.4, "tarp_poles": 2.4, "striped_canvas": 1.5, "concrete_canopy": 1.25}
_STAIR = 1.05


def house(name: str) -> House:
    try:
        return HOUSES[name]
    except KeyError:
        raise ValueError(f"{name} is not a building of structgen; choose from {', '.join(HOUSES)}") from None


def candidates(width: float, depth: float, *, wealth: float = 0.5, role: str = "dwelling", row: bool = False) -> list[str]:
    """Buildings for a household or trade that fit ``width`` by ``depth`` metres, porch and eaves included."""
    found = []
    for name, h in HOUSES.items():
        left, right, rear, front = h.reach
        wide = h.width[0] + (0 if row else left + right)
        if role in h.roles and h.wealth[0] <= wealth <= h.wealth[1] and wide <= width and h.depth[0] + rear + front <= depth and (h.row or not row):
            found.append(name)
    return found


def _size(name: str, h: House, params: dict) -> tuple[float, float]:
    width = params.get("width", h.walls[0])
    return width, width if name == "yurt_camp_dwelling" else params.get("depth", h.walls[1])


def _eave(h: House, params: dict) -> float:
    base = params.get("foundation_height", h.base)
    return params.get("eave_height", base + params.get("stories", h.storeys) * (h.eave - h.base) / h.storeys)


def _party(params: dict) -> tuple[bool, bool]:
    return params.get("party_left", 0) >= 0.5, params.get("party_right", 0) >= 0.5


def _mirrored(name: str, h: House, params: dict) -> bool:
    """Whether the plan is drawn the other way round to bring the door nearer to ``door_position``."""
    wanted = params.get("door_position")
    if wanted is None or name == "corrugated_tin_shack":
        return False
    at = 0.597 if name == "manufactured_mobile_home" else 0.5 - (h.door[0] / params.get("width", h.walls[0]) + h.door[1])
    return abs(1 - at - wanted) < abs(at - wanted) - 1e-3


def door_x(name: str, params: dict) -> float:
    """Where the street door stands along the front. Positive is to the left as seen from the street."""
    h = house(name)
    w, _ = _size(name, h, params)
    wanted = params.get("door_position")
    if name in ("corrugated_tin_shack", "manufactured_mobile_home") and wanted is not None:
        # These two move the door itself. The others draw their plan the other way round.
        slack = w / 2 - 0.59 if name == "corrugated_tin_shack" else 0.36 * w
        return (1 - 2 * wanted) * slack
    x = h.door[0] + h.door[1] * w
    return -x if _mirrored(name, h, params) else x


def footprint(name: str, params: dict) -> tuple[float, float, float, float]:
    """Width, depth and centre offset of everything fixed to the building, including awnings, stairs and lean-tos.

    A side against a neighbour ends at the shared wall. Loose belongings are left out, and so are open shutters and
    other fittings on the walls, which stand out by up to half a metre.
    """
    h = house(name)
    w, d = _size(name, h, params)
    left, right, rear, front = h.reach
    if _mirrored(name, h, params):
        left, right = right, left
    party = _party(params)
    front = max(front, _AWNING.get(params.get("awning_kind", "none"), 0))
    side, out = params.get("lean_to", "none"), params.get("lean_to_depth", 0) or 2.2
    if (side == "left" and party[0]) or (side == "right" and party[1]):
        side = "rear"
    if side == "left":
        left = max(left, out + 0.3)
    elif side == "right":
        right = max(right, out + 0.3)
    elif side == "rear":
        rear = max(rear, out + 0.3)
    elif side == "front":
        front = max(front, out + 0.3)
    if params.get("stair_kind", "none") != "none":
        # The facade's own dice choose the side when both are free.
        if side != "left":
            left = max(left, _STAIR)
        if side != "right":
            right = max(right, _STAIR)
        rear = max(rear, _STAIR)
    if name == "corrugated_tin_shack" and params.get("stories", 1) > 1:
        front = max(front, 1.1)  # balcony
    left, right = (0.0 if shared else reach for shared, reach in zip(party, (left, right)))
    if name == "refugee_relief_tent_cluster":
        across, deep = {1: (1, 1), 2: (2, 1), 3: (2, 2), 4: (2, 2), 5: (2, 3), 6: (2, 3)}[int(params.get("count", 4))]
        w, d = w * across + 3.4 * (across - 1) + 0.6, d * deep + 2.5 * (deep - 1) + 0.6
    return round(w + left + right, 3), round(d + rear + front, 3), round((left - right) / 2, 3), round((front - rear) / 2, 3)


def anchors(name: str, params: dict) -> dict[str, Vec3]:
    """Points on the building: ``door``, ``meter``, ``eave_front_left``, ``eave_front_right`` and ``roof_centre``."""
    h = house(name)
    w, d = _size(name, h, params)
    eave = _eave(h, params)
    ridge = params.get("ridge_height", eave + (h.ridge - h.eave) * (w / h.walls[0] if h.gabled else d / h.walls[1] if h.ridge > h.eave + 0.6 else 1))
    left = right = eave
    share, y = 1.0, d / 2
    if name == "corrugated_tin_shack":
        fall, roof = params.get("shed_fall", "front"), params.get("roof_type", "shed")
        if roof == "shed":
            left = ridge if fall in ("rear", "right") else eave
            right = ridge if fall in ("rear", "left") else eave
        middle = (eave + ridge) / 2 if roof == "shed" else ridge if roof == "gable" else eave
    else:
        middle = ridge
    if h.hook:
        share, left = h.hook
        right = left
    if name == "yurt_camp_dwelling":
        y = 0.7 * w / 2
    x = door_x(name, params)
    side = -math.copysign(1, x)  # the roomier side of the door
    if params.get("lean_to") == "front":
        side = -side
    return {
        "door": (round(x, 3), round(d / 2 - h.recess, 3), 0.0),
        "meter": (round(side * (share * w / 2 - 0.35), 3), round(y, 3), round(params.get("foundation_height", h.base) + 1.4, 3)),
        "eave_front_left": (round(share * w / 2, 3), round(y, 3), round(left, 3)),
        "eave_front_right": (round(-share * w / 2, 3), round(y, 3), round(right, 3)),
        "roof_centre": (0.0, 0.0, round(middle, 3)),
    }


def fitted(variant: Variant) -> Variant:
    """The same model, with its measured footprint and anchors."""
    if variant.asset not in HOUSES:
        return variant
    return replace(variant, footprint=footprint(variant.asset, variant.params), anchors=anchors(variant.asset, variant.params))
