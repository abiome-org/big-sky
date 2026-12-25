"""Terrain synthesis and hydrology.

Grids are north-up: row 0 lies on ``y_max`` and samples sit on the bounds, as
``compile_tile`` reads them.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path

import numpy as np
from scipy import ndimage

from .contract import HydroContract
from .erosion import blur, cubic, edge, noise, refine
from .geometry import (
    FAR,
    Box,
    Point,
    at_once,
    catchment,
    fractal_noise,
    lerp,
    polyline_nearest,
    replace_half,
    resample,
    rng_for,
    rotate,
    smoothstep,
)

ARCHETYPES = ("valley_bench", "mountain_ridge", "rolling_hills", "arid_basin", "coastal_terrace", "flat_plain")


@dataclass
class Waterway:
    points: list[Point]
    width: float = 3.0
    depth: float = 0.6


@dataclass
class Terrain:
    """A north-up DEM with the measurements that placement and ecology read from it.

    A tile of a region also carries its water, the moisture of its soil and its place in the region.

    ``analyze`` fills ``slope`` (degrees), ``aspect`` (radians from +X toward +Y, downhill),
    ``curvature`` (positive on crests), ``ridge`` and ``height`` (0 to 1 within the tile),
    ``sun`` (0 on steep poleward slopes, 1 on steep equatorward ones), ``water_distance``
    (metres to the nearest bank) and ``wetness`` (0 to 1). The DEM often changes again before anything
    reads ``curvature``, ``ridge`` or ``wetness``, whose wide filters are slow, so those wait to be read.
    """

    dem: np.ndarray
    bounds: tuple[float, float, float, float]
    waterways: list[Waterway] = field(default_factory=list)
    archetype: str = "survey"
    georef: dict = field(default_factory=dict)
    hydro: HydroContract | None = None  # water with a surface of its own, on the grid of the DEM
    moisture: np.ndarray | None = None  # of the soil, 0 to 1
    region_origin: Point | None = None  # the centre of the tile in the region it was cut from

    def __post_init__(self):
        self.dem = np.array(self.dem, dtype=float)
        x0, y0, x1, y1 = self.bounds
        if self.dem.ndim != 2 or min(self.dem.shape) < 2 or not np.isfinite(self.dem).all():
            raise ValueError("Expected a finite 2D DEM")
        if not (x1 > x0 and y1 > y0):
            raise ValueError("Expected bounds as x_min, y_min, x_max, y_max")
        rows, cols = self.dem.shape
        self.x, self.y = np.linspace(x0, x1, cols), np.linspace(y1, y0, rows)
        self.dx, self.dy = (x1 - x0) / (cols - 1), (y1 - y0) / (rows - 1)
        self.X, self.Y = np.meshgrid(self.x, self.y)
        for name, grid in (("hydro", self.hydro and self.hydro.surface), ("moisture", self.moisture)):
            if grid is not None and grid.shape != self.dem.shape:
                raise ValueError(f"Expected {name} on the grid of the DEM")
        self.analyze()

    @property
    def spacing(self) -> float:
        return (self.dx + self.dy) / 2

    @property
    def size(self) -> tuple[float, float]:
        return self.bounds[2] - self.bounds[0], self.bounds[3] - self.bounds[1]

    @property
    def center(self) -> Point:
        return (self.bounds[0] + self.bounds[2]) / 2, (self.bounds[1] + self.bounds[3]) / 2

    def analyze(self):
        # The DEM goes on changing in place, so the measures that wait to be read need it as it is now.
        self.surveyed = self.dem.copy()
        for measure in ("curvature", "ridge", "wetness"):
            self.__dict__.pop(measure, None)
        # Slopes that matter to a building or a tree are those over a few metres.
        smooth = ndimage.gaussian_filter(self.dem, 1.5 / self.spacing, mode="nearest")
        south, east = np.gradient(smooth, self.dy, self.dx)
        north = -south
        grade = np.hypot(east, north)
        self.slope = np.degrees(np.arctan(grade))
        self.aspect = np.arctan2(-north, -east)
        self.water_distance = self._water_distance()
        lo, hi = np.percentile(self.dem, [1, 99])
        self.height = np.clip((self.dem - lo) / max(1.0, hi - lo), 0, 1)
        hemisphere = -1 if self.georef.get("origin_lat", 45) < 0 else 1
        self.sun = np.clip(0.5 - hemisphere * 0.5 * np.sin(self.aspect) * smoothstep(2, 22, self.slope), 0, 1)

    @cached_property
    def curvature(self) -> np.ndarray:
        broad = ndimage.gaussian_filter(self.surveyed, 6 / self.spacing, mode="nearest")
        return -(ndimage.laplace(broad, mode="nearest") / self.spacing**2)

    @cached_property
    def ridge(self) -> np.ndarray:
        # The widest Gaussian by far. It runs down the columns and then along the rows, so threads can share out the lines.
        sigma, regional = min(self.size) / 8 / self.spacing, self.surveyed
        for _ in range(2):
            strips = at_once(lambda z: ndimage.gaussian_filter1d(z, sigma, axis=0, mode="nearest"), np.array_split(regional, 8, axis=1))
            regional = np.concatenate(strips, axis=1).T
        landform = self.surveyed - regional
        return 0.5 + 0.5 * np.tanh(landform / max(0.5, 1.5 * landform.std()))

    @cached_property
    def wetness(self) -> np.ndarray:
        near = np.exp(-np.maximum(self.water_distance, 0) / (0.09 * min(self.size)))
        return np.clip(0.42 * self._flow_index() + 0.75 * near + 0.18 * (0.5 - self.ridge), 0, 1)

    def _water_distance(self) -> np.ndarray:
        """Metres to the shoreline of ``hydro``, or without one to the banks of the waterways. Negative in water."""
        if self.hydro is not None:
            wet = np.isfinite(self.hydro.surface)
            if not wet.all():
                spacing = (self.dy, self.dx)
                return ndimage.distance_transform_edt(~wet, spacing) - ndimage.distance_transform_edt(wet, spacing)
            return np.full(self.dem.shape, -FAR)
        distance = np.full(self.dem.shape, FAR)
        for w in self.waterways:
            d, _, _ = polyline_nearest(w.points, self.X, self.Y)
            distance = np.minimum(distance, d - w.width / 2)
        return distance

    def _flow_index(self) -> np.ndarray:
        """Topographic wetness, ln(catchment / slope), scaled to 0 to 1."""
        stride = max(1, max(self.dem.shape) // 128)
        z = ndimage.uniform_filter(self.surveyed, stride, mode="nearest")[::stride, ::stride]
        cell = stride * self.spacing
        area, drop = catchment(z)
        index = np.log(area * cell / np.maximum(drop / cell, 0.02))
        index = ndimage.gaussian_filter(index, 1.2, mode="nearest")
        lo, hi = np.percentile(index, [5, 98])
        index = np.clip((index - lo) / max(1e-6, hi - lo), 0, 1)
        return self._refine(index, stride)

    def _refine(self, coarse: np.ndarray, stride: int, shift=(0, 0)) -> np.ndarray:
        """Spread a grid of every ``stride``-th sample back over the whole DEM, ``shift`` samples away."""
        r, c = np.meshgrid(*(np.arange(n) for n in self.dem.shape), indexing="ij")
        return ndimage.map_coordinates(coarse, [(r + shift[0]) / stride, (c + shift[1]) / stride], order=1, mode="nearest")

    def rills(self, rng) -> np.ndarray:
        """Where runoff cuts into a slope, from 0 to 1. Narrow lines that join as they run downhill."""
        spacing = self.spacing
        stride = max(1, round(1 / spacing), math.ceil(max(self.dem.shape) / 400))
        # Steepest descent on a grid runs in eight directions. Roughness in proportion to the slope makes the
        # threads wander, and the shift bends what is still straight.
        rough = 0.45 * np.tan(np.radians(self.slope)) * fractal_noise(rng, self.X, self.Y, 6.0, 3, 0.6)
        area, _ = catchment((ndimage.gaussian_filter(self.dem, 0.8 / spacing, mode="nearest") + rough)[::stride, ::stride])
        channel = smoothstep(math.log(25), math.log(500), np.log(area * (stride * spacing) ** 2))
        bend = [1.4 / spacing * fractal_noise(rng, self.X, self.Y, 9.0, 2) for _ in range(2)]
        return self._refine(channel, stride, bend) * smoothstep(1, 6, self.slope)

    def sample(self, values: np.ndarray, x, y):
        """Bilinear samples of a grid at world positions. Positions outside read the edge."""
        rows = (self.bounds[3] - np.asarray(y, dtype=float)) / self.dy
        cols = (np.asarray(x, dtype=float) - self.bounds[0]) / self.dx
        shape = np.broadcast_shapes(rows.shape, cols.shape)
        at = [np.broadcast_to(rows, shape).ravel(), np.broadcast_to(cols, shape).ravel()]
        out = ndimage.map_coordinates(values, at, order=1, mode="nearest").reshape(shape)
        return out if shape else float(out)

    def elevation(self, x, y):
        return self.sample(self.dem, x, y)

    def window(self, x: float, y: float, reach: float) -> tuple[slice, slice]:
        """Grid slices covering a square around a point."""
        r0, r1 = (self.bounds[3] - y - reach) / self.dy, (self.bounds[3] - y + reach) / self.dy
        c0, c1 = (x - reach - self.bounds[0]) / self.dx, (x + reach - self.bounds[0]) / self.dx
        rows, cols = self.dem.shape
        return (
            slice(min(max(0, int(r0)), rows - 1), max(1, min(rows, int(r1) + 2))),
            slice(min(max(0, int(c0)), cols - 1), max(1, min(cols, int(c1) + 2))),
        )

    def inland(self, view=...) -> np.ndarray:
        """0 on the border and 1 from three metres inward. Earth moved by this share still meets the land beyond the tile."""
        x0, y0, x1, y1 = self.bounds
        X, Y = self.X[view], self.Y[view]
        return smoothstep(0.0, 3.0, np.minimum(np.minimum(X - x0, x1 - X), np.minimum(Y - y0, y1 - Y)))

    def grade(self, box: Box, blend: float, max_grade: float = math.inf):
        """Fit a plane under a box, no steeper than ``max_grade``, and blend it into the slope.

        The blend widens where the cut or fill is deep, so that banks stay below about 35 degrees.

        Assets that model their own patch of ground sit flush on it. Creek beds and the border are left alone.
        """
        box = replace_half(box, 1.5 * math.hypot(self.dx, self.dy))
        view = self.window(box.x, box.y, math.hypot(box.hx, box.hy) + 3 * blend)
        X, Y, z = self.X[view], self.Y[view], self.dem[view]
        u = (X - box.x) * box.c + (Y - box.y) * box.s
        v = -(X - box.x) * box.s + (Y - box.y) * box.c
        out = np.hypot(np.maximum(0, np.abs(u) - box.hx), np.maximum(0, np.abs(v) - box.hy))
        inside = out <= 0
        if inside.sum() < 3:
            return
        a = np.column_stack([u[inside], v[inside], np.ones(inside.sum())])
        gu, gv, base = np.linalg.lstsq(a, z[inside], rcond=None)[0]
        shrink = min(1.0, max_grade / max(1e-9, math.hypot(gu, gv)))
        plane = base + shrink * (gu * u + gv * v)
        cut = np.abs(z - plane)[inside].max()
        w = (1 - smoothstep(0, float(np.clip(2.2 * cut, blend, 3 * blend)), out)) * smoothstep(0.5, 3.0, self.water_distance[view])
        self.dem[view] = lerp(z, plane, w * self.inland(view))

    def bench(self, line, half: float, blend: float):
        """Cut and fill a road bed that is level across and follows a smoothed grade along the line."""
        path = resample(line, 1.0)
        profile = ndimage.gaussian_filter1d(self.elevation(path[:, 0], path[:, 1]), 7, mode="nearest")
        d, chainage, _ = polyline_nearest(line, self.X, self.Y)
        length = np.hypot(*np.diff(path, axis=0).T).sum()
        target = np.interp(chainage, np.linspace(0, length, len(path)), profile)
        relief = np.abs(target - self.dem)
        reach = np.maximum(blend, 1.6 * relief)
        w = (1 - smoothstep(0, 1, (d - half) / reach)) * smoothstep(0, 2.5, self.water_distance)
        self.dem = lerp(self.dem, target, w * self.inland())

    @classmethod
    def from_dem(cls, path, shape: tuple[int, int], bounds, *, waterways=(), georef=None) -> Terrain:
        """Read a little-endian float32 north-up DEM, such as one written by ``sierra compile``."""
        dem = np.fromfile(path, "<f4")
        if dem.size != shape[0] * shape[1]:
            raise ValueError(f"{path} holds {dem.size} samples, not {shape[0]} x {shape[1]}")
        return cls(dem.reshape(shape), tuple(map(float, bounds)), list(waterways), georef=dict(georef or {}))

    @classmethod
    def from_tile(cls, path) -> Terrain:
        """The DEM, bounds, georeference and waterways of a compiled Real2Sim tile."""
        path = Path(path)
        tile = json.loads(path.read_text(encoding="utf8"))
        t, b = tile["terrain"], tile["bounds_xy"]
        return cls.from_dem(
            path.parent / t["dem_f32"],
            (t["rows"], t["cols"]),
            (b["x_min"], b["y_min"], b["x_max"], b["y_max"]),
            waterways=[
                Waterway([tuple(p) for p in w["points_xy"]], w.get("width_m", 3.0), w.get("depth_m", 0.6))
                for w in tile.get("waterways", [])
            ],
            georef=tile.get("georef"),
        )


def _creek(rng, size: float, offset: float, swing: float, axis: float = 0.0) -> list[Point]:
    """A meandering line across the whole tile at a distance ``offset`` from its centre."""
    s = np.linspace(-0.75 * size, 0.75 * size, 60)
    bend = swing * fractal_noise(rng, s, np.zeros_like(s), 0.42 * size, 3, 0.45)
    x, y = rotate(s, offset + bend, axis)
    return [(float(a), float(b)) for a, b in zip(x, y)]


def _inside(line: list[Point], half: float) -> list[Point]:
    """The run of a line that crosses a square tile, with ends cut on its edge."""
    p = resample(line, 1.0)
    keep = np.flatnonzero((np.abs(p) <= half).all(1))
    p = resample(p[keep[0] : keep[-1] + 1], 5.0)
    for end, nxt in ((0, 1), (-1, -2)):
        d = p[end] - p[nxt]
        gap = [(half * np.sign(d[k]) - p[end][k]) / d[k] for k in (0, 1) if abs(d[k]) > 1e-6]
        p[end] = np.clip(p[end] + d * max(0.0, min(gap)), -half, half)
    return [(float(a), float(b)) for a, b in p]


def _ramp(x, soft: float):
    """max(0, x) with its corner rounded over ``soft`` metres."""
    return 0.5 * (x + np.sqrt(x * x + soft * soft)) - 0.5 * soft * np.exp(-np.maximum(x, 0) / soft)


def _erode(z: np.ndarray, spacing: float, size: float, creek: np.ndarray, rng, strength: float) -> np.ndarray:
    """Cut hollows and spurs into broad relief, then gullies into those. All of them grade to the creek or leave the grid."""
    stride = max(1, round(size / 110 / spacing))
    ends = edge(z.shape) | creek
    broad = blur(z, 0.4 * stride)[::stride, ::stride]
    kept = ndimage.maximum_filter(ends, stride)[::stride, ::stride] | edge(broad.shape)
    options = {"rng": rng, "repose": 0.75}
    cut = refine(broad, stride * spacing, kept, rough=0.3, wavelength=0.3 * size, strength=strength, head=0.06 * size, steps=4, keep=0.2 * size,
                 creep=1.1 * stride * spacing, **options)  # fmt: skip
    z = z + cubic(cut - broad, *(np.arange(n) / stride for n in z.shape))
    fine = max(1.2, 1.6 * spacing)
    return refine(z, spacing, ends, rough=0.12, wavelength=max(14.0, 8 * spacing), strength=0.5 * strength, head=max(5.0, 4 * spacing), steps=2,
                  keep=max(12.0, 7 * spacing), creep=fine, **options)  # fmt: skip


def synthesize(archetype: str, size: float = 160.0, seed: int = 42, *, datum: float = 600.0) -> Terrain:
    """A deterministic square terrain centred on the origin, 0.5 m between samples up to 600 m.

    The archetype sets the broad relief, and runoff cuts it down to its creek. For a tile that belongs to a wider
    country, with water that has a surface of its own, see ``Region``.
    """
    if archetype not in ARCHETYPES:
        raise ValueError(f"Unknown terrain {archetype}; choose from {', '.join(ARCHETYPES)}")
    if not 40 <= size <= 4000:
        raise ValueError("Tile size must lie between 40 and 4000 m")
    n = round(size / max(0.5, size / 1200)) + 1
    spacing = size / (n - 1)
    # Slopes run on past the border of the tile, so that no gully ends there.
    pad = round(0.12 * n)
    half = size / 2
    axis = np.arange(-pad, n + pad) * spacing - half
    X, Y = np.meshgrid(axis, -axis)
    rng = rng_for(seed, "terrain", archetype)
    hills = noise(rng, axis, -axis, 0.55 * size, 3, 0.42)
    micro = noise(rng, axis, -axis, 9.0, 3, 0.5)
    width, depth, bank, strength = 3.0, 0.6, 1.1, 0.07
    line = None

    def valley(line):
        """Distance from the creek with its side as the sign, along a course too smooth for creases to spread from its bends."""
        smooth = ndimage.gaussian_filter1d(resample(line, 0.02 * size), 11, axis=0, mode="nearest")
        ends = smooth[[0, -1]] + size * np.array([smooth[0] - smooth[1], smooth[-1] - smooth[-2]]) / (0.02 * size)
        d, _, side = polyline_nearest([ends[0], *smooth, ends[1]], X[::4, ::4], Y[::4, ::4])
        away = blur(side * d, 0.0075 * size / spacing)
        return cubic(away, *(np.arange(k) / 4 for k in X.shape))

    if archetype == "valley_bench":
        # Creek, floodplain, a broad alluvial bench to the north, then valley walls on both sides.
        axis_ = rng.uniform(-0.14, 0.14)
        line = _creek(rng, size, -0.295 * size, 0.05 * size, axis_)
        away = valley(line)
        d, bench = np.abs(away), 0.42 * size
        north = 1.3 * smoothstep(2, 10, d) + 0.035 * d + 0.09 * bench * smoothstep(1.1 * bench, 1.6 * bench, d)
        north += 0.24 * _ramp(d - bench, 0.05 * size)
        south = 1.0 * smoothstep(2, 8, d) + 0.05 * d + 0.3 * _ramp(d - 0.06 * size, 0.03 * size)
        z = np.where(away > 0, north, south) - 0.022 * rotate(X, Y, -axis_)[0]
        z += hills * 0.011 * size * smoothstep(0.3, 0.7, d / size)
    elif archetype == "mountain_ridge":
        u, v = rotate(X, Y, -rng.uniform(-0.5, 0.5))
        spine = 0.09 * size * fractal_noise(rng, u, np.zeros_like(u), 0.6 * size, 3)
        crest = np.sqrt((v - 0.08 * size - spine) ** 2 + (0.05 * size) ** 2)
        z = 0.36 * size * np.exp(-crest / (0.6 * size)) + 0.014 * size * hills
        strength = 0.2
    elif archetype == "rolling_hills":
        axis_ = rng.uniform(-0.5, 0.5)
        line = _creek(rng, size, -0.24 * size, 0.09 * size, axis_)
        d = np.abs(valley(line))
        z = 0.075 * size * smoothstep(0, 0.7, d / size) + 0.017 * size * hills * smoothstep(0, 0.25, d / size) - 0.012 * rotate(X, Y, -axis_)[0]
        width, depth = 2.2, 0.5
    elif archetype == "arid_basin":
        # An alluvial fan drained by shallow rills. The washes carry no water.
        z = 0.038 * (Y + half) + 0.009 * size * hills
        strength = 0.2
    elif archetype == "coastal_terrace":
        line = _creek(rng, size, -0.42 * size, 0.03 * size, rng.uniform(-0.08, 0.08))
        d = np.abs(valley(line))
        wander = 0.035 * size * noise(rng, axis, -axis, 0.5 * size, 3)
        z = 0.018 * d + 0.007 * size * hills - 0.002 * X
        for step, rise in ((0.2, 0.04), (0.66, 0.045)):
            z += rise * size * smoothstep(step * size, (step + 0.11) * size, d + wander)
        width, depth, bank = 14.0, 1.2, 0.8
    else:
        z = 0.004 * (X + Y) + 0.0035 * size * hills

    creek = np.zeros(z.shape, bool)
    if line:
        # Runoff grades to the floodplain. The channel is cut into that afterwards, so that it keeps its banks.
        d, s, _ = polyline_nearest(line, X, Y)
        path = resample(line, 1.0)
        at = [(-axis[0] - path[:, 1]) / spacing, (path[:, 0] - axis[0]) / spacing]
        fall = ndimage.gaussian_filter1d(ndimage.map_coordinates(z, at, order=1, mode="nearest"), 6)
        fall = np.minimum.accumulate(fall) if fall[0] > fall[-1] else np.minimum.accumulate(fall[::-1])[::-1]
        plain = np.interp(s, np.linspace(0, s.max(), len(fall)), fall)
        z = lerp(plain, z, smoothstep(width / 2 + 0.4, width / 2 + 2 + 3 * bank, d))
        creek = d < max(width / 2, 0.75 * spacing)
    z = _erode(z, spacing, size, creek, rng, strength) + 0.045 * micro
    if line:
        z = lerp(plain - bank, z, smoothstep(width / 2 + 0.4, width / 2 + 2 + 3 * bank, d))
    inner = np.s_[pad : pad + n, pad : pad + n]
    z, waterways = z[inner], []
    if line:
        line = _inside(line, half)
        waterways = [Waterway(line, width, depth)]
    return Terrain(z - z.min() + datum, (-half, -half, half, half), waterways, archetype, {"datum_elevation_m": datum})


__all__ = ["ARCHETYPES", "Terrain", "Waterway", "synthesize"]
