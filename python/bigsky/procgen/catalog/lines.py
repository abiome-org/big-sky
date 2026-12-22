"""Fences, walls, pipes and wires: what each kind is, how it is styled, and the fittings that stand on their own.

``LINEARS`` and ``OVERHEAD`` describe the kinds that ``tile_linears.cpp`` and ``utilities.cpp`` build. ``linear_style``
draws the style, height and condition of one for a neighbourhood.

``ASSETS`` maps each plugin in ``assets_src`` to its entry, and the package merges it into ``CATALOG``. ``define``
takes the name, the category, the width along the asset's X axis, the depth and the height in metres, then the offset
of the footprint's centre from the origin. Clearance and slope limits come from the category unless given::

    from . import Asset, define

    ASSETS = {
        "feeder_pillar": define("feeder_pillar", "utility", 0.9, 0.4, 1.3),
    }

A name must be new to the catalog and match its plugin.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from . import Asset

ASSETS: dict[str, Asset] = {}

LEAVES = ("mesh", "sheet", "board", "picket", "bars", "brush", "boom")  # values of ``style["gate"]``
GATE_STATES = ("open", "ajar", "closed")
SHEET_FINISHES = ("zinc", "rust", "blue", "teal", "green", "red", "cream", "white", "yellow", "pink")


@dataclass(frozen=True)
class LinearKind:
    """A line on the ground. Lengths are metres.

    ``half`` is how far it reaches to each side of its line. ``style`` names the parameters the kind reads, with an
    example or the choices of each. Every fence and wall also takes ``gate``, ``gate_state``, ``gate_color`` and
    ``gate_swing`` (-1 opens to the right of the line).
    """

    name: str
    group: str  # fence, wall, barrier or conduit
    height_m: float
    half: float
    style: dict = field(default_factory=dict)
    gate_m: float = 1.1  # a usual opening


_TIMBER = ("timber", "new_timber")


def _kinds(*kinds: LinearKind) -> dict[str, LinearKind]:
    return {k.name: k for k in kinds}


LINEARS = _kinds(
    LinearKind("chain_link", "fence", 2.1, 0.05, {
        "razor_wire": True, "barbed_top": True, "bottom_rail": True, "bay_m": 2.7, "mesh_m": 0.036,
        "color": ("zinc", "post_green", "dark_steel", "rust")}, 4.0),
    LinearKind("barbed_wire", "fence", 1.25, 0.08, {"strands": 5, "post": ("timber", "steel"), "droppers": True, "bay_m": 3.8}, 3.6),
    LinearKind("split_rail", "fence", 1.2, 0.1, {"rails": 3, "bay_m": 2.8}, 3.0),
    LinearKind("picket", "fence", 1.05, 0.06, {
        "color": ("white", "cream", "teal", *_TIMBER), "top": ("pointed", "round", "dog_ear", "flat"), "picket_m": 0.075, "gap_m": 0.05}),
    LinearKind("privacy_wood", "fence", 1.85, 0.08, {
        "color": _TIMBER, "stepped": True, "cap_rail": True, "top": ("flat", "dog_ear", "pointed"), "bay_m": 2.4}),
    LinearKind("corrugated_sheet", "fence", 2.0, 0.08, {"panel_mix": "zinc:4,rust:3,blue:1", "bay_m": 2.0}),
    LinearKind("thorn_brush", "fence", 1.5, 0.5, {"depth_m": 0.95}, 1.6),
    LinearKind("mud_wall", "wall", 2.0, 0.21, {"thickness_m": 0.42, "render": ("adobe", "plaster", "cream")}, 1.2),
    LinearKind("block_wall", "wall", 2.1, 0.1, {
        "coping": True, "glass": True, "rebar": True, "razor_wire": True, "bay_m": 2.4,
        "render": ("plaster", "cream", "blue", "teal", "green", "pink", "white")}, 1.2),
    LinearKind("stone_wall", "wall", 1.15, 0.31, {"thickness_m": 0.62}, 3.0),
    LinearKind("gabion", "barrier", 1.0, 0.5, {"courses": 1, "width_m": 1.0, "razor_wire": True}, 4.0),
    LinearKind("hesco", "barrier", 1.37, 0.53, {"courses": 1, "width_m": 1.06, "razor_wire": True}, 5.5),
    LinearKind("t_wall", "barrier", 3.7, 0.62, {"unit_m": 1.5, "razor_wire": True}, 5.5),
    LinearKind("jersey", "barrier", 0.81, 0.31, {"unit_m": 3.0, "color": ("concrete", "white", "yellow")}, 5.0),
    LinearKind("sandbag", "barrier", 1.0, 0.29, {"bag": ("burlap", "poly_bag")}, 1.4),
    LinearKind("guard_rail", "barrier", 0.75, 0.3, {"side": ("left", "right")}, 4.0),
    LinearKind("pipe", "conduit", 0.11, 0.06, {
        "diameter_m": 0.11, "material": ("hdpe", "blue", "zinc", "rust"), "valve_m": 32, "valve_box": True, "slab": True}, 4.0),
    LinearKind("hose", "conduit", 0.064, 0.05, {
        "diameter_m": 0.064, "material": ("rubber", "canvas_hose", "blue", "green"), "flat": True, "coupling_m": 15}, 4.0),
    LinearKind("ground_cable", "conduit", 0.05, 0.1, {
        "cables": 3, "diameter_m": 0.034, "material": ("rubber",), "ramp": ("yellow", "dark_steel")}, 4.0),
    LinearKind("drain", "conduit", 0.42, 0.31, {
        "width_m": 0.45, "depth_m": 0.42, "lining": ("concrete", "stone", "earth"), "flow": 0.5, "crossing_m": 13,
        "crossing": ("slab", "planks", "grate"), "litter": 0.5}, 1.4),
)  # fmt: skip


@dataclass(frozen=True)
class OverheadKind:
    """A line in the air. ``below_top_m`` is where it is tied to a pole, measured down the shaft."""

    name: str
    cables: int
    below_top_m: float | None  # None for lines tied about two metres above the ground
    sag: float  # as a share of the span
    over_road_m: float  # least height above a carriageway


OVERHEAD = {
    k.name: k
    for k in (
        OverheadKind("hv", 3, 0.12, 0.012, 6.0),
        OverheadKind("lv", 1, 1.25, 0.024, 5.0),
        OverheadKind("service_drop", 2, 1.25, 0.028, 3.6),
        OverheadKind("telecom", 1, 2.55, 0.018, 4.4),
        OverheadKind("guy", 1, 0.45, 0.0015, 0.0),
        OverheadKind("string_light", 1, 1.95, 0.05, 3.6),
        OverheadKind("clothesline", 1, None, 0.022, 0.0),
        OverheadKind("rope", 1, None, 0.012, 0.0),
    )
}
POLE_EQUIPMENT = ("transformer", "cutout", "meter", "dish", "loudspeaker", "cable_nest")
CLOTHES_POST = "timber_post"  # pole material of a slender post for washing

# What hangs on a line: its width along the line and how far it falls, in metres.
WASHING = {
    "shirt": (0.66, 1.26), "tshirt": (0.62, 0.92), "trousers": (0.5, 1.04), "shorts": (0.5, 0.52), "towel": (0.68, 0.76),
    "sheet": (1.66, 1.04), "dress": (0.82, 1.1), "skirt": (0.8, 0.74), "blanket": (1.42, 0.94), "socks": (0.4, 0.4),
    "vest": (0.5, 0.68), "wrap": (1.06, 1.14),
}  # fmt: skip
# Linear RGB multipliers of a near-white cloth.
DYES = (
    (1.05, 1.05, 1.04), (0.95, 0.9, 0.78), (0.72, 0.05, 0.045), (0.05, 0.1, 0.34), (0.16, 0.33, 0.62), (0.95, 0.55, 0.05),
    (0.05, 0.27, 0.13), (0.08, 0.36, 0.38), (0.6, 0.11, 0.28), (0.9, 0.42, 0.4), (0.06, 0.06, 0.065), (0.3, 0.29, 0.28),
    (0.34, 0.12, 0.42), (0.42, 0.25, 0.12),
)  # fmt: skip


def linear_style(kind: str, rng, *, wealth: float = 0.5, age: float = 0.5) -> dict:
    """The keywords ``Site.linear`` takes for one owner's fence or wall: condition, height and style."""
    if kind not in LINEARS:
        raise ValueError(f"No linear kind {kind}; choose from {', '.join(LINEARS)}")
    entry = LINEARS[kind]
    out = {"condition": round(float(min(1, max(0.05, 0.55 + 0.5 * wealth - 0.5 * age + rng.normal(0, 0.1)))), 3)}

    def one(*options):
        return options[int(rng.integers(len(options)))]

    if entry.group in ("fence", "wall"):
        out["height_m"] = round(entry.height_m * float(rng.uniform(0.9, 1.1)), 2)
    if kind == "corrugated_sheet":
        # Each household buys or finds its sheets together, so one fence keeps to a few colours.
        paints = rng.choice([f for f in SHEET_FINISHES if f not in ("zinc", "rust")], 2, replace=False)
        out["panel_mix"] = f"zinc:{2 + 3 * wealth:.1f},rust:{4 * (1 - wealth) + 0.3:.1f},{paints[0]}:{rng.uniform(0.4, 2.5):.1f},{paints[1]}:0.5"
    elif kind == "block_wall":
        out["coping"] = bool(rng.random() < 0.15 + 0.8 * wealth)
        out["rebar"] = not out["coping"] and bool(rng.random() < 0.7)
        out["glass"] = out["coping"] and bool(rng.random() < 0.25)
        if rng.random() < 0.25 + 0.55 * wealth:
            out["render"] = one("plaster", "cream", "cream", "blue", "teal", "green", "pink", "white")
    elif kind == "mud_wall":
        out["render"] = one("adobe", "adobe", "adobe", "plaster") if wealth > 0.4 else "adobe"
    elif kind == "picket":
        out["color"] = one("white", "white", "cream", "timber")
        out["top"] = one("pointed", "round", "dog_ear")
    elif kind == "privacy_wood":
        out["top"] = one("flat", "dog_ear")
        out["cap_rail"] = out["top"] == "flat"
    elif kind == "barbed_wire":
        out["post"] = one("timber", "timber", "steel")
        out["strands"] = int(rng.integers(3, 6))
    elif kind == "split_rail":
        out["rails"] = int(rng.integers(2, 4))
    return out
