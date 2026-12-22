"""The blocks of ``tile.json`` that procgen writes, checked before the compiler sees them.

Each block is a dataclass that validates itself when it is made, reads itself back with ``from_json`` and writes
itself with ``to_json``, which leaves out every field that still has its default. Rasters are held as north-up,
edge-inclusive arrays, and ``files`` names the little-endian files they go to. Bad input raises a ``ValueError``
that starts with the full path of the field, such as ``hydro.bodies[0].kind``. The rules are those of the
``read_*`` functions in ``src/core``.
"""

from __future__ import annotations

# _field, _plane, _block and _blocks construct dataclasses.Field descriptors with validation metadata.
# ruff: noqa: RUF009
import json
import math
import re
from dataclasses import MISSING, dataclass, field, fields
from pathlib import Path

import numpy as np

ATMOSPHERE_PRESETS = ("legacy", "alpine", "rural", "inversion", "smoke", "cloudy", "fog", "marine", "golden")
GROUND_BIOMES = (
    "default", "montane_conifer", "temperate_broadleaf", "mediterranean_savanna", "boreal_taiga", "arid_chaparral",
    "post_wildfire_burn", "camp_earth", "informal_settlement", "riparian_valley",
)  # fmt: skip
REGION_ROOFS = ("flat", "gable", "hip", "shed")
HYDRO_KINDS = ("stream", "river", "pond", "puddle", "canal", "sea")
LINEAR_KINDS = (
    "chain_link", "barbed_wire", "split_rail", "picket", "privacy_wood", "corrugated_sheet", "thorn_brush", "mud_wall",
    "block_wall", "stone_wall", "gabion", "hesco", "t_wall", "jersey", "sandbag", "guard_rail", "pipe", "hose",
    "ground_cable", "drain",
)  # fmt: skip
GAP_KINDS = ("gate", "missing", "collapsed")
ROAD_SURFACES = ("draped", "ground")
SPAN_KINDS = ("bridge", "culvert", "ford")
POLE_EQUIPMENT = ("transformer", "cutout", "meter", "dish", "loudspeaker", "cable_nest")
LINE_KINDS = ("hv", "lv", "service_drop", "telecom", "guy", "string_light", "clothesline", "rope")
LANDCOVER = (0, 1, 2, 3, 4, 5, 14)
SLACK = 0.01  # metres that rounding may add to a chainage


def _fail(where: str, problem: str):
    raise ValueError(f"{where} {problem}")


def _join(where: str, key: str) -> str:
    return f"{where}.{key}" if where else key


# Checks -------------------------------------------------------------------------
#
# A check takes a value and its path, and returns the value as plain JSON data.


def number(lo: float = -math.inf, hi: float = math.inf, *, whole: bool = False, positive: bool = False):
    def check(value, where):
        if value is None:
            _fail(where, "is missing")
        if isinstance(value, np.generic):
            value = value.item()
        if isinstance(value, bool) or not isinstance(value, (int, float)) or abs(value) > 3.4e38 or not math.isfinite(value):
            _fail(where, f"must be a finite number, not {value!r}")
        if whole:
            if value != int(value):
                _fail(where, f"must be a whole number, not {value}")
            value = int(value)
        if positive and value <= 0:
            _fail(where, f"must be positive, not {value}")
        if not lo <= value <= hi:
            _fail(where, f"must lie between {lo:g} and {hi:g}, not {value}" if hi < math.inf else f"must be at least {lo:g}, not {value}")
        return value

    return check


identifier = number(1, 2**32 - 1, whole=True)
seed_number = number(0, 2**53, whole=True)


def flag(value, where):
    if not isinstance(value, (bool, np.bool_)):
        _fail(where, f"must be true or false, not {value!r}")
    return bool(value)


def text(value, where):
    if not isinstance(value, str) or not value:
        _fail(where, f"must be a non-empty string, not {value!r}")
    return value


def name(value, where):
    if not isinstance(value, str) or not re.fullmatch("[a-z0-9_]+", value):
        _fail(where, f"must be a lowercase name, not {value!r}")
    return value


def one_of(*names: str):
    def check(value, where):
        if value not in names:
            _fail(where, f"must be one of {', '.join(names)}, not {value!r}")
        return value

    return check


def many(check):
    def every(value, where):
        if not isinstance(value, (list, tuple)):
            _fail(where, f"must be a list, not {value!r}")
        return [check(item, f"{where}[{i}]") for i, item in enumerate(value)]

    return every


def vector(size: int, lo: float = -math.inf, hi: float = math.inf):
    every = many(number(lo, hi))

    def check(value, where):
        value = every(value.tolist() if isinstance(value, np.ndarray) else value, where)
        if len(value) != size:
            _fail(where, f"must hold {size} numbers, not {len(value)}")
        return value

    return check


def line(least: int):
    """``[[x, y], ...]`` with at least ``least`` distinct consecutive points."""
    every = many(vector(2))

    def check(value, where):
        value = every(value.tolist() if isinstance(value, np.ndarray) else value, where)
        if len(_distinct(value)) < least:
            _fail(where, f"needs at least {least} distinct points")
        return value

    return check


def _distinct(points) -> list:
    out = []
    for p in points:
        if not out or math.dist(p, out[-1]) > 1e-4:
            out.append(p)
    return out


def _run(points, closed: bool = False) -> float:
    points = _distinct(points)
    return sum(map(math.dist, points[:-1], points[1:])) + (math.dist(points[-1], points[0]) if closed else 0)


def ids(least: int = 1):
    every = many(identifier)

    def check(value, where):
        value = every(value, where)
        if len(set(value)) < len(value):
            _fail(where, "must hold distinct instance IDs")
        if len(value) < least:
            _fail(where, f"must hold at least {least} instance IDs")
        return value

    return check


def mapping(value, where):
    if not isinstance(value, dict):
        _fail(where, f"must be an object, not {value!r}")
    return value


def entries(value, where):
    """Objects that the compiler reads field by field. Only their identity is checked here."""
    if not isinstance(value, list):
        _fail(where, "must be a list")
    for i, item in enumerate(value):
        identifier(mapping(item, f"{where}[{i}]").get("instance_id"), f"{where}[{i}].instance_id")
    return value


# Fields and blocks ----------------------------------------------------------------


def _field(check, default=MISSING, **metadata):
    metadata = {"check": check, **metadata}
    if isinstance(default, list):
        return field(default_factory=list, metadata=metadata)
    return field(default=default, metadata=metadata)


def _plane(key: str, file: str, dtype: str, *, channels: int = 0, lo=-np.inf, hi=np.inf, dry: bool = False, default=MISSING):
    """A raster named by ``key`` in tile.json. ``dry`` admits NaN."""

    def check(value, where):
        value = np.asarray(value)
        want = "rows, columns" + (f" and {channels} channels" if channels else "")
        if value.ndim != (3 if channels else 2) or (channels and value.shape[2] != channels) or min(value.shape[:2]) < 2:
            _fail(where, f"must be a grid of {want}, not of shape {value.shape}")
        if value.dtype.kind not in "iuf":
            _fail(where, f"must hold numbers, not {value.dtype}")
        with np.errstate(invalid="ignore"):
            bad = ~((value >= lo) & (value <= hi) & np.isfinite(value)) & ~(dry & np.isnan(value))
        if bad.any():
            limits = "" if hi == np.inf and lo == -np.inf else f" between {lo:g} and {hi:g}" if hi < np.inf else f" of at least {lo:g}"
            _fail(where, f"must hold finite values{limits}{', or NaN where dry' if dry else ''}, not {value[bad][0]}")
        return value.astype(dtype, copy=False)

    return _field(check, default, key=key, file=file, dtype=dtype, channels=channels)


def _block(cls, default=MISSING):
    def check(value, where):
        if not isinstance(value, cls):
            _fail(where, f"must be a {cls.__name__}, not {value!r}")
        value.validate(where)
        return value

    return _field(check, default, block=cls)


def _blocks(cls, default=MISSING):
    def check(value, where):
        if not isinstance(value, (list, tuple)):
            _fail(where, "must be a list")
        for i, item in enumerate(value):
            if not isinstance(item, cls):
                _fail(f"{where}[{i}]", f"must be a {cls.__name__}, not {item!r}")
            item.validate(f"{where}[{i}]")
        return list(value)

    return _field(check, default, blocks=cls)


class Block:
    WHERE = ""  # the path used until the block sits in a tile
    STEM = ""  # what the names of its raster files begin with

    def __post_init__(self):
        self.validate(self.WHERE)

    @staticmethod
    def _key(f) -> str:
        return f.metadata.get("key", f.name)

    def validate(self, where: str):
        for f in fields(self):
            value, path = getattr(self, f.name), _join(where, self._key(f))
            if value is None:
                if f.default is not None:
                    _fail(path, "is missing")
                continue
            object.__setattr__(self, f.name, f.metadata["check"](value, path))
        planes = [(self._key(f), getattr(self, f.name)) for f in fields(self) if "file" in f.metadata]
        for key, plane in planes:
            if plane is not None and plane.shape[:2] != planes[0][1].shape[:2]:
                _fail(_join(where, key), f"has {plane.shape[:2]} samples, not {planes[0][1].shape[:2]} like {planes[0][0]}")
        self.agree(where)

    def agree(self, where: str):
        """Rules that span several fields."""

    def _written(self):
        for f in fields(self):
            value = getattr(self, f.name)
            if value is None or (f.default is not MISSING and "file" not in f.metadata and value == f.default):
                continue
            if f.default_factory is not MISSING and not value:
                continue
            yield f, value

    def to_json(self, stem: str | None = None) -> dict:
        stem, out = self.STEM if stem is None else stem, {}
        for f, value in self._written():
            key = self._key(f)
            if "file" in f.metadata:
                if "rows" not in out:
                    out["rows"], out["cols"] = value.shape[:2]
                out[key] = stem + f.metadata["file"]
            elif "block" in f.metadata:
                out[key] = value.to_json()
            elif "blocks" in f.metadata:
                out[key] = [item.to_json(f"{stem}{i}_") for i, item in enumerate(value)]
            else:
                out[key] = value
        return out

    def files(self, stem: str | None = None) -> dict[str, np.ndarray]:
        """The rasters of the block and of those inside it, by file name."""
        stem, out = self.STEM if stem is None else stem, {}
        for f, value in self._written():
            if "file" in f.metadata:
                out[stem + f.metadata["file"]] = value
            elif "block" in f.metadata:
                out |= value.files()
            elif "blocks" in f.metadata:
                for i, item in enumerate(value):
                    out |= item.files(f"{stem}{i}_")
        return out

    @classmethod
    def from_json(cls, data, where: str | None = None, folder: Path | None = None):
        """Read a block of tile.json. ``folder`` holds the rasters it names."""
        where = cls.WHERE if where is None else where
        mapping(data, where or "tile")
        known = {cls._key(f): f for f in fields(cls)}
        gridded = any("file" in f.metadata for f in fields(cls))
        for key in data:
            if key not in known and not (gridded and key in ("rows", "cols")):
                _fail(_join(where, key), "is not a known field")
        shape = [number(2, whole=True)(data.get(key), _join(where, key)) for key in ("rows", "cols")] if gridded else []
        self = object.__new__(cls)
        for key, f in known.items():
            value, path = data.get(key), _join(where, key)
            if value is None:
                if f.default is MISSING and f.default_factory is MISSING:
                    _fail(path, "is missing")
                value = f.default if f.default is not MISSING else f.default_factory()
            elif "file" in f.metadata:
                value = _read(folder, text(value, path), path, shape, f.metadata)
            elif "block" in f.metadata:
                value = f.metadata["block"].from_json(value, path, folder)
            elif "blocks" in f.metadata:
                if not isinstance(value, list):
                    _fail(path, "must be a list")
                value = [f.metadata["blocks"].from_json(item, f"{path}[{i}]", folder) for i, item in enumerate(value)]
            object.__setattr__(self, f.name, value)
        self.validate(where)
        return self


def _read(folder: Path | None, file: str, where: str, shape, metadata) -> np.ndarray:
    if folder is None:
        _fail(where, "names a file, and no folder was given to read it from")
    try:
        data = np.fromfile(Path(folder) / file, metadata["dtype"])
    except OSError as error:
        _fail(where, f"cannot be read: {error}")
    shape = (*shape, metadata["channels"]) if metadata["channels"] else tuple(shape)
    if data.size != math.prod(shape):
        _fail(where, f"holds {data.size} values, not {' x '.join(map(str, shape))}")
    return data.reshape(shape)


def _in_order(items, run: float, where: str):
    end = 0.0
    for i, item in enumerate(items):
        if item.s1 <= item.s0:
            _fail(f"{where}[{i}].s1", "must lie past s0")
        if item.s1 > run + SLACK:
            _fail(f"{where}[{i}].s1", f"lies past the end of the line at {run:.3f} m")
        if item.s0 < end - SLACK:
            _fail(f"{where}[{i}].s0", "lies before the end of the previous entry")
        end = item.s1


# Sky ----------------------------------------------------------------------------


@dataclass
class Aerosol(Block):
    WHERE = "aerosol"
    aod_550: float = _field(number(0, 10))  # of the whole column above the site


@dataclass
class Cumulus(Block):
    WHERE = "cumulus"
    coverage: float = _field(number(0, 1))
    base_m: float | None = _field(number(positive=True), None)
    depth_m: float | None = _field(number(positive=True), None)
    scale_m: float | None = _field(number(positive=True), None)
    optical_depth: float | None = _field(number(0), None)


@dataclass
class Cirrus(Block):
    WHERE = "cirrus"
    optical_depth: float = _field(number(0))
    coverage: float | None = _field(number(0, 1), None)


@dataclass
class Clouds(Block):
    WHERE = "clouds"
    cumulus: Cumulus | None = _block(Cumulus, None)
    cirrus: Cirrus | None = _block(Cirrus, None)
    seed: int | None = _field(number(0, 2**32 - 1, whole=True), None)


@dataclass
class AtmosphereContract(Block):
    """A preset, and what differs from it. Orbital views leave clouds out unless ``clouds_in_orbital``."""

    WHERE = "atmosphere"
    preset: str = _field(one_of(*ATMOSPHERE_PRESETS))
    sun_elevation_deg: float = _field(number(-90, 90))
    sun_azimuth_deg: float = _field(number(-360, 360))  # from +X toward +Y
    aerosol: Aerosol | None = _block(Aerosol, None)
    clouds: Clouds | None = _block(Clouds, None)
    clouds_in_orbital: bool = _field(flag, False)

    def agree(self, where):
        for key in ("aerosol", "clouds"):
            if self.preset == "legacy" and getattr(self, key) is not None:
                _fail(_join(where, key), "needs a preset other than legacy")


# Region -------------------------------------------------------------------------


@dataclass
class RegionLevel(Block):
    """A square of land centred on the tile."""

    WHERE = "level"
    half_extent_m: float = _field(number(positive=True))
    dem: np.ndarray = _plane("dem_f32", "dem.f32", "<f4")
    albedo: np.ndarray | None = _plane("albedo_rgbnir_f32", "albedo.f32", "<f4", channels=4, lo=0, hi=1, default=None)
    landcover: np.ndarray | None = _plane("landcover_u8", "cover.u8", "u1", lo=0, hi=255, default=None)
    tree_density: np.ndarray | None = _plane("tree_density_f32", "trees.f32", "<f4", lo=0, default=None)  # stems per hectare

    def agree(self, where):
        if self.landcover is not None and (unknown := set(np.unique(self.landcover)) - set(LANDCOVER)):
            _fail(_join(where, "landcover_u8"), f"holds unsupported code {min(unknown)}")


@dataclass
class TreeMix(Block):
    WHERE = "tree_mix"
    plugin: str = _field(name)
    share: float = _field(number(positive=True))
    height_m: float = _field(number(positive=True))


@dataclass
class RegionRoad(Block):
    WHERE = "road"
    width_m: float = _field(number(positive=True))
    material: str = _field(name)
    points_xy: list = _field(line(2))


@dataclass
class RegionStructure(Block):
    WHERE = "structure"
    x: float = _field(number())
    y: float = _field(number())
    size_m: list = _field(vector(3, 0.01))  # width, depth and height
    roof: str = _field(one_of(*REGION_ROOFS))
    albedo_rgbnir: list = _field(vector(4, 0, 1))
    yaw_deg: float = _field(number(), 0.0)


@dataclass
class RegionContract(Block):
    """The land around the tile, from the finest level to the widest."""

    WHERE = STEM = "region"
    levels: list[RegionLevel] = _blocks(RegionLevel)
    tree_mix: list[TreeMix] = _blocks(TreeMix, [])
    water_level_m: float | None = _field(number(), None)
    roads: list[RegionRoad] = _blocks(RegionRoad, [])
    structures: list[RegionStructure] = _blocks(RegionStructure, [])

    def agree(self, where):
        if not self.levels:
            _fail(_join(where, "levels"), "must hold at least one level")
        for i in range(1, len(self.levels)):
            if self.levels[i].half_extent_m <= self.levels[i - 1].half_extent_m:
                _fail(_join(where, f"levels[{i}].half_extent_m"), "must exceed that of the level before it")


# Water --------------------------------------------------------------------------


@dataclass
class HydroBody(Block):
    WHERE = "body"
    instance_id: int = _field(identifier)
    code: int = _field(number(1, 255, whole=True))  # its value in HydroContract.body
    kind: str = _field(one_of(*HYDRO_KINDS))
    turbidity: float = _field(number(0, 1), 0.1)


@dataclass
class HydroContract(Block):
    """Water as a surface over the DEM. A shoreline is where the two meet, and the bed keeps its own landcover."""

    WHERE, STEM = "hydro", "water_"
    surface: np.ndarray = _plane("surface_f32", "surface.f32", "<f4", dry=True)  # absolute elevation
    body: np.ndarray = _plane("body_u8", "body.u8", "u1", lo=0, hi=255)
    bodies: list[HydroBody] = _blocks(HydroBody)
    flow: np.ndarray | None = _plane("flow_xy_f32", "flow.f32", "<f4", channels=2, default=None)  # m/s
    foam: np.ndarray | None = _plane("foam_f32", "foam.f32", "<f4", lo=0, hi=1, default=None)

    def agree(self, where):
        codes = [b.code for b in self.bodies]
        if not codes:
            _fail(_join(where, "bodies"), "must describe at least one body of water")
        for i, code in enumerate(codes):
            if code in codes[:i]:
                _fail(_join(where, f"bodies[{i}].code"), f"repeats {code}")
        if stray := set(np.unique(self.body[~np.isnan(self.surface)])) - set(codes):
            _fail(_join(where, "body_u8"), f"holds code {min(stray)} under water, which no body has")


# Roads and lines ------------------------------------------------------------------


@dataclass
class RoadSpan(Block):
    WHERE = "span"
    s0: float = _field(number(0))  # metres along the road
    s1: float = _field(number(0))
    kind: str = _field(one_of(*SPAN_KINDS))


@dataclass
class RoadContract(Block):
    """A road. ``surface`` is ``ground`` where the DEM and the masks are the road, and ``draped`` for paving."""

    WHERE = "road"
    instance_id: int = _field(identifier)
    width_m: float = _field(number(positive=True))
    material: str = _field(name)
    road_class: str = _field(name)
    points_xy: list = _field(line(2))
    surface: str = _field(one_of(*ROAD_SURFACES), "draped")
    spans: list[RoadSpan] = _blocks(RoadSpan, [])
    has_centerline: bool | None = _field(flag, None)
    curb: str | None = _field(one_of("yes", "no"), None)
    sidewalk: str | None = _field(one_of("both", "left", "right", "none", "inferred"), None)
    crossings: list = _field(many(vector(5)), [])  # side (+1 left), then x0, y0, x1, y1
    aprons: list = _field(many(line(2)), [])
    walk_ranges: list = _field(many(vector(3)), [])  # side, then chainage from and to
    road_tint: list | None = _field(vector(3, 0), None)
    road_nir_scale: float | None = _field(number(0), None)

    def agree(self, where):
        if self.surface == "ground" and self.material not in ("gravel_road", "sierra_soil"):
            _fail(_join(where, "surface"), f'can only be "ground" for gravel_road and sierra_soil, not {self.material}')
        _in_order(self.spans, _run(self.points_xy), _join(where, "spans"))


@dataclass
class JunctionContract(Block):
    """Where roads meet. A single road means a turning head."""

    WHERE = "junction"
    x: float = _field(number())
    y: float = _field(number())
    roads: list = _field(ids(1))
    polygon_xy: list = _field(line(3))


@dataclass
class Gap(Block):
    WHERE = "gap"
    s0: float = _field(number(0))  # metres along the line
    s1: float = _field(number(0))
    kind: str = _field(one_of(*GAP_KINDS))


def _style(value, where):
    out = {}
    for key, item in mapping(value, where).items():
        item = item.item() if isinstance(item, np.generic) else item
        if not isinstance(item, (str, bool)):
            item = number()(item, _join(where, key))
        out[key] = item
    return out


@dataclass
class LinearContract(Block):
    """A fence, wall, pipe or drain along the ground. ``style`` holds free parameters of its kind."""

    WHERE = "linear"
    instance_id: int = _field(identifier)
    kind: str = _field(one_of(*LINEAR_KINDS))
    points: list = _field(line(2))  # a closed line does not repeat its first point
    closed: bool = _field(flag, False)
    height_m: float | None = _field(number(positive=True), None)
    condition: float = _field(number(0, 1), 1.0)
    seed: int | None = _field(seed_number, None)
    style: dict | None = _field(_style, None)
    gaps: list[Gap] = _blocks(Gap, [])

    def agree(self, where):
        if self.closed:
            line(3)(self.points, _join(where, "points"))
            if math.dist(self.points[0], self.points[-1]) <= 1e-4:
                _fail(_join(where, "points"), "must not repeat the first point of a closed line")
        _in_order(self.gaps, _run(self.points, self.closed), _join(where, "gaps"))


@dataclass
class PoleContract(Block):
    WHERE = "pole"
    instance_id: int = _field(identifier)
    x: float = _field(number())
    y: float = _field(number())
    height_m: float = _field(number(positive=True))
    cables: int = _field(number(0, 6, whole=True), 0)
    material: str | None = _field(name, None)
    arm_azimuth_deg: float = _field(number(), 0.0)
    ground_z: float | None = _field(number(), None)
    street_lamp: bool = _field(flag, False)
    equipment: list = _field(many(one_of(*POLE_EQUIPMENT)), [])
    lean_deg: float = _field(number(0, 45), 0.0)  # toward the arm azimuth


@dataclass
class LineEnd(Block):
    WHERE = "end"
    pole: int | None = _field(identifier, None)
    xyz: list | None = _field(vector(3), None)  # absolute position

    def agree(self, where):
        if (self.pole is None) == (self.xyz is None):
            _fail(where, "must hold either pole or xyz")


@dataclass
class Hang(Block):
    WHERE = "hang"
    s: float = _field(number(0))  # metres from the first end
    item: str = _field(name)
    tint: list | None = _field(vector(3, 0), None)


@dataclass
class PowerLineContract(Block):
    """An overhead line between two crossarms, named as ``poles``, or between any two ``ends``."""

    WHERE = "power_line"
    instance_id: int = _field(identifier)
    kind: str = _field(one_of(*LINE_KINDS), "hv")
    poles: list | None = _field(ids(2), None)
    ends: list[LineEnd] = _blocks(LineEnd, [])
    cables: int | None = _field(number(1, 64, whole=True), None)
    sag_m: float | None = _field(number(0), None)
    cable_radius_m: float | None = _field(number(positive=True), None)
    hangs: list[Hang] = _blocks(Hang, [])

    def agree(self, where):
        if (self.poles is None) != bool(self.ends):
            _fail(_join(where, "ends"), "or poles must be given, and not both")
        if self.poles is not None and len(self.poles) != 2:
            _fail(_join(where, "poles"), "must name two poles")
        if self.ends and len(self.ends) != 2:
            _fail(_join(where, "ends"), "must hold two ends")
        if self.ends and self.ends[0].pole == self.ends[1].pole and (
            self.ends[0].pole or math.dist(self.ends[0].xyz, self.ends[1].xyz) <= 1e-3
        ):
            _fail(_join(where, "ends"), "must differ")
        if self.hangs and self.kind != "clothesline":
            _fail(_join(where, "hangs"), "need a line of kind clothesline")


# Ground, props and the tile ---------------------------------------------------------


@dataclass
class GroundContract(Block):
    """The 3D ground cover. Its masks are rasters over the tile that ``ground.surface`` computes, named here by file."""

    WHERE = "ground"
    biome: str = _field(one_of(*GROUND_BIOMES))
    detail_density: float = _field(number(0))
    wear_f32: str | None = _field(text, None)
    gravel_f32: str | None = _field(text, None)
    canopy_f32: str | None = _field(text, None)
    burn_f32: str | None = _field(text, None)
    moisture_f32: str | None = _field(text, None)
    understory_f32: str | None = _field(text, None)
    refuse_f32: str | None = _field(text, None)
    rows: int | None = _field(number(2, whole=True), None)
    cols: int | None = _field(number(2, whole=True), None)

    def agree(self, where):
        if (self.rows is None) != (self.cols is None):
            _fail(_join(where, "rows"), "and cols must be given together")


@dataclass
class Seat(Block):
    """The bed of a rock or a log: how deep it sits, and how much soil and litter is banked around it."""

    WHERE = "seat"
    sink_m: float = _field(number(0), 0.0)
    collar: float = _field(number(0, 1), 0.0)


def _props(value, where):
    for i, item in enumerate(entries(value, where)):
        if "own_ground" in item:
            flag(item["own_ground"], f"{where}[{i}].own_ground")
        if "seat" in item:
            Seat.from_json(item["seat"], f"{where}[{i}].seat")
    return value


@dataclass
class Bounds(Block):
    WHERE = "bounds_xy"
    x_min: float = _field(number())
    y_min: float = _field(number())
    x_max: float = _field(number())
    y_max: float = _field(number())

    def agree(self, where):
        if not (self.x_max > self.x_min and self.y_max > self.y_min):
            _fail(where, "must span a positive area")


@dataclass
class TileContract(Block):
    """A whole tile. Beyond the rules of its blocks, instance IDs are unique and every reference has a target."""

    tile_id: str = _field(text)
    seed: int = _field(seed_number)
    georef: dict = _field(mapping)
    bounds_xy: Bounds = _block(Bounds)
    terrain: dict = _field(mapping)
    ground: GroundContract = _block(GroundContract)
    atmosphere: AtmosphereContract = _block(AtmosphereContract)
    roads: list[RoadContract] = _blocks(RoadContract)
    waterways: list = _field(entries)
    vegetation: list = _field(entries)
    props: list = _field(_props)
    junctions: list[JunctionContract] = _blocks(JunctionContract, [])
    linears: list[LinearContract] = _blocks(LinearContract, [])
    poles: list[PoleContract] = _blocks(PoleContract, [])
    power_lines: list[PowerLineContract] = _blocks(PowerLineContract, [])
    hydro: HydroContract | None = _block(HydroContract, None)
    region: RegionContract | None = _block(RegionContract, None)
    buildings: list = _field(entries, [])
    sensor: dict | None = _field(mapping, None)
    detail_passes: dict | None = _field(mapping, None)

    def agree(self, where):
        for key in ("rows", "cols"):
            number(2, whole=True)(self.terrain.get(key), f"terrain.{key}")
        text(self.terrain.get("dem_f32"), "terrain.dem_f32")
        seen = set()
        named = {key: getattr(self, key) for key in ("roads", "waterways", "buildings", "poles", "power_lines", "linears", "vegetation", "props")}
        for key, items in (named | {"hydro.bodies": self.hydro.bodies if self.hydro else []}).items():
            for i, item in enumerate(items):
                number_ = item["instance_id"] if isinstance(item, dict) else item.instance_id
                if number_ in seen:
                    _fail(f"{key}[{i}].instance_id", f"repeats {number_}")
                seen.add(number_)
        roads = {road.instance_id for road in self.roads}
        for i, junction in enumerate(self.junctions):
            if missing := set(junction.roads) - roads:
                _fail(f"junctions[{i}].roads", f"names road {min(missing)}, which does not exist")
        self._lines()
        b = self.bounds_xy
        if self.region and 2 * self.region.levels[0].half_extent_m < max(b.x_max - b.x_min, b.y_max - b.y_min):
            _fail("region.levels[0].half_extent_m", "must reach the edges of the tile")

    def _lines(self):
        poles = {pole.instance_id: pole for pole in self.poles}
        for i, wire in enumerate(self.power_lines):
            where, ends = f"power_lines[{i}]", []
            for path, pole, xyz in (
                [(f"{where}.poles", pole, None) for pole in wire.poles]
                if wire.poles
                else [(f"{where}.ends[{k}].pole", end.pole, end.xyz) for k, end in enumerate(wire.ends)]
            ):
                if pole is not None and pole not in poles:
                    _fail(path, f"names pole {pole}, which does not exist")
                ends.append((poles[pole].x, poles[pole].y) if pole is not None else tuple(xyz[:2]))
            if wire.poles:
                room = min(poles[pole].cables for pole in wire.poles)
                if not 1 <= (room if wire.cables is None else wire.cables) <= room:
                    _fail(f"{where}.cables", f"must lie between 1 and the {room} that both poles carry")
            span = math.dist(*ends)
            for k, hang in enumerate(wire.hangs):
                if hang.s > span:
                    _fail(f"{where}.hangs[{k}].s", f"lies past the end of the line at {span:.3f} m")

    def write(self, folder: Path) -> Path:
        """Write ``tile.json`` and the rasters of its blocks. The terrain and ground rasters are the caller's."""
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        for file, plane in self.files().items():
            plane.tofile(folder / file)
        path = folder / "tile.json"
        path.write_text(json.dumps(self.to_json(), indent=1, allow_nan=False) + "\n", encoding="utf8")
        return path

    @classmethod
    def load(cls, path: Path) -> TileContract:
        """Read a written tile back with the rasters of its blocks."""
        path = Path(path)
        return cls.from_json(json.loads(path.read_text(encoding="utf8")), folder=path.parent)
