"""Random streams, noise, polylines, oriented boxes and the indexes that keep things apart."""

from __future__ import annotations

import math
import os
import zlib
from concurrent.futures import ThreadPoolExecutor
from typing import NamedTuple

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

FAR = 1e6  # stands for infinity in distance grids, which are interpolated
DENSITY_PRESETS = {"dense": 1.0, "medium": 0.5, "light": 0.2, "sparse": 0.05}
Point = tuple[float, float]


def resolve_density(value: float | str) -> float:
    """A preset name or number as a density between 0 and 1."""
    if isinstance(value, str) and value in DENSITY_PRESETS:
        return DENSITY_PRESETS[value]
    try:
        density = float(value)
    except ValueError:
        density = math.nan
    if not 0 <= density <= 1:
        raise ValueError(f"Density must be {', '.join(DENSITY_PRESETS)} or a number from 0 to 1, not {value}")
    return density


def rng_for(seed: int, *tags) -> np.random.Generator:
    """An independent generator per tag, so one stage never shifts the draws of another."""
    return np.random.default_rng([seed & 0xFFFFFFFF, seed >> 32, *(zlib.crc32(str(t).encode()) for t in tags)])


def at_once(job, parts) -> list:
    """``job`` of every part, on several threads. NumPy lets go of the interpreter in the loops that take the time."""
    parts = list(parts)
    # The threads end with the call, as a pool left open would hang a process forked from this one.
    with ThreadPoolExecutor(max(1, min(len(parts), os.process_cpu_count() or 1, 8))) as pool:
        return list(pool.map(job, parts))


def lerp(a, b, t):
    return a + (b - a) * t


def smoothstep(lo, hi, x):
    t = np.clip((np.asarray(x, dtype=float) - lo) / (hi - lo), 0, 1)
    return t * t * (3 - 2 * t)


def falloff(r, core: float = 0.35, edge: float = 1.0):
    """Occupancy that is full inside ``core`` and fades to nothing at ``edge``, in units of the radius."""
    return 1 - smoothstep(core, edge, r)


def rotate(x, y, yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    return c * x - s * y, s * x + c * y


def polyline_nearest(line, x, y):
    """Distance to a polyline, chainage of the nearest point, and the side it is seen from (+1 left)."""
    x, y = np.broadcast_arrays(np.asarray(x, dtype=float), np.asarray(y, dtype=float))
    p = np.asarray(line, dtype=float)
    s = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(p, axis=0).T))])
    at = np.unique(np.concatenate([np.arange(0, s[-1], 0.5), s]))
    path = np.column_stack([np.interp(at, s, p[:, 0]), np.interp(at, s, p[:, 1])])
    near = cKDTree(path).query(np.column_stack([x.ravel(), y.ravel()]))[1].reshape(x.shape)
    # The nearest point of the line lies on one of the two short segments that meet at the nearest vertex.
    best, chainage, side = np.full(x.shape, np.inf), np.zeros(x.shape), np.ones(x.shape)
    for first in (np.maximum(near - 1, 0), np.minimum(near, len(path) - 2)):
        ax, ay = path[first, 0], path[first, 1]
        dx, dy = path[first + 1, 0] - ax, path[first + 1, 1] - ay
        t = np.clip(((x - ax) * dx + (y - ay) * dy) / np.maximum(dx * dx + dy * dy, 1e-12), 0, 1)
        d = np.hypot(x - ax - t * dx, y - ay - t * dy)
        closer = d < best
        best = np.where(closer, d, best)
        chainage = np.where(closer, lerp(at[first], at[first + 1], t), chainage)
        side = np.where(closer, np.where(dx * (y - ay) - dy * (x - ax) >= 0, 1, -1), side)
    return best, chainage, side


def resample(line, step: float) -> np.ndarray:
    """Evenly spaced points along a polyline, both ends included."""
    p = np.asarray(line, dtype=float)
    s = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(p, axis=0).T))])
    at = np.linspace(0, s[-1], max(2, math.ceil(s[-1] / step) + 1))
    return np.column_stack([np.interp(at, s, p[:, 0]), np.interp(at, s, p[:, 1])])


def smooth_line(line, step: float = 6.0, sigma: float = 1.2) -> list[Point]:
    """Round the corners of a routed path without moving its ends."""
    p = resample(line, step)
    q = ndimage.gaussian_filter1d(p, sigma, axis=0, mode="nearest")
    q[0], q[-1] = p[0], p[-1]
    return [(float(a), float(b)) for a, b in q]


def fractal_noise(rng, x, y, wavelength: float, octaves: int = 4, gain: float = 0.5, ridged: bool = False):
    """Smooth random relief of roughly unit amplitude at arbitrary points."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    total, amplitude, power = np.zeros(x.shape), 1.0, 0.0
    x0, y0 = x.min(), y.min()
    lattices = []
    for _ in range(octaves):
        shift = rng.random(2)
        rows, cols = (y.max() - y0) / wavelength + 1 + shift[1], (x.max() - x0) / wavelength + 1 + shift[0]
        lattices.append((rng.normal(size=(int(rows) + 4, int(cols) + 4)), wavelength, shift))
        wavelength *= 0.5

    def sample(octave):
        lattice, wavelength, shift = octave
        at = [(y - y0) / wavelength + 1 + shift[1], (x - x0) / wavelength + 1 + shift[0]]
        return ndimage.map_coordinates(lattice, at, order=3, mode="mirror") * 1.35

    for layer in at_once(sample, lattices):
        if ridged:
            layer = 1.2 - 1.6 * np.sqrt(np.tanh(layer) ** 2 + 0.03)
        total += amplitude * layer
        power += amplitude**2
        amplitude *= gain
    return total / math.sqrt(power)


def catchment(z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Cells that drain through each cell along the steepest descent, and the fall per cell on that way."""
    rows, cols = z.shape
    padded = np.pad(z, 1, constant_values=np.inf)
    steps = [(j, i) for j in (-1, 0, 1) for i in (-1, 0, 1) if i or j]
    drop = np.stack([(z - padded[1 + j : 1 + j + rows, 1 + i : 1 + i + cols]) / math.hypot(i, j) for j, i in steps])
    way, fall = drop.argmax(0), drop.max(0)
    to = (np.arange(z.size).reshape(z.shape) + np.array([j * cols + i for j, i in steps])[way]).ravel()
    area, flows = np.ones(z.size), (fall > 0).ravel()
    for k in np.argsort(-z, axis=None, kind="stable"):
        if flows[k]:
            area[to[k]] += area[k]
    return area.reshape(z.shape), fall


# Collision --------------------------------------------------------------------


class Box(NamedTuple):
    """An oriented footprint: centre, half extents and the direction of its first axis."""

    x: float
    y: float
    hx: float
    hy: float
    c: float = 1.0
    s: float = 0.0

    def corners(self) -> list[Point]:
        return [
            (self.x + u * self.hx * self.c - v * self.hy * self.s, self.y + u * self.hx * self.s + v * self.hy * self.c)
            for u, v in ((-1, -1), (1, -1), (1, 1), (-1, 1))
        ]


def replace_half(box: Box, grow: float) -> Box:
    return box._replace(hx=box.hx + grow, hy=box.hy + grow)


def beyond(box: Box, x, y):
    """Distance from a box to points outside it, zero within."""
    u, v = (x - box.x) * box.c + (y - box.y) * box.s, (y - box.y) * box.c - (x - box.x) * box.s
    return np.hypot(np.maximum(0, np.abs(u) - box.hx), np.maximum(0, np.abs(v) - box.hy))


def overlaps(a: Box, b: Box, gap: float = 0.0) -> bool:
    """Whether two boxes come closer than ``gap`` along every separating axis."""
    dx, dy = b.x - a.x, b.y - a.y
    c, s = abs(a.c * b.c + a.s * b.s), abs(a.c * b.s - a.s * b.c)
    return (
        abs(dx * a.c + dy * a.s) < a.hx + gap + b.hx * c + b.hy * s
        and abs(dy * a.c - dx * a.s) < a.hy + gap + b.hx * s + b.hy * c
        and abs(dx * b.c + dy * b.s) < b.hx + gap + a.hx * c + a.hy * s
        and abs(dy * b.c - dx * b.s) < b.hy + gap + a.hx * s + a.hy * c
    )


class CollisionIndex:
    """Footprints hashed by grid cell. A query only visits the cells its box touches."""

    def __init__(self, cell: float = 8.0):
        self.cell = cell
        self.boxes: list[tuple[Box, float]] = []
        self.cells: dict[tuple[int, int], list[int]] = {}
        self.widest = 0.0

    def _span(self, box: Box, gap: float):
        ex = abs(box.c) * box.hx + abs(box.s) * box.hy + gap
        ey = abs(box.s) * box.hx + abs(box.c) * box.hy + gap
        for i in range(math.floor((box.x - ex) / self.cell), math.floor((box.x + ex) / self.cell) + 1):
            for j in range(math.floor((box.y - ey) / self.cell), math.floor((box.y + ey) / self.cell) + 1):
                yield i, j

    def add(self, box: Box, clearance: float = 0.0):
        for key in self._span(box, 0):
            self.cells.setdefault(key, []).append(len(self.boxes))
        self.boxes.append((box, clearance))
        self.widest = max(self.widest, clearance)

    def blocked(self, box: Box, clearance: float = 0.0) -> bool:
        """Whether anything lies closer than the larger of the two clearances."""
        seen = set()
        for key in self._span(box, max(clearance, self.widest)):
            for k in self.cells.get(key, ()):
                if k not in seen:
                    seen.add(k)
                    other, keep = self.boxes[k]
                    if overlaps(box, other, max(clearance, keep)):
                        return True
        return False


class StemIndex:
    """Tree positions with the spacing each one asks for."""

    def __init__(self, cell: float = 4.0):
        self.cell = cell
        self.cells: dict[tuple[int, int], list[tuple[float, float, float]]] = {}
        self.widest = 0.0

    def crowded(self, x: float, y: float, spacing: float) -> bool:
        reach = (spacing + self.widest) / 2
        for i in range(math.floor((x - reach) / self.cell), math.floor((x + reach) / self.cell) + 1):
            for j in range(math.floor((y - reach) / self.cell), math.floor((y + reach) / self.cell) + 1):
                for px, py, other in self.cells.get((i, j), ()):
                    if (px - x) ** 2 + (py - y) ** 2 < ((spacing + other) / 2) ** 2:
                        return True
        return False

    def add(self, x: float, y: float, spacing: float):
        self.cells.setdefault((math.floor(x / self.cell), math.floor(y / self.cell)), []).append((x, y, spacing))
        self.widest = max(self.widest, spacing)
